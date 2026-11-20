import copy
import logging
import time
import weakref
from collections import OrderedDict
from contextlib import nullcontext

import torch
import torch.nn as nn
from torch.optim import Optimizer

from overdrive.checkpoint import Checkpointer
from overdrive.config import instantiate
from overdrive.config import try_get_key
from overdrive.data.utils import compute_max_step_in_epoch
from overdrive.engine import backend
from overdrive.engine import hook
from overdrive.engine import loop
from overdrive.evaluation import DatasetEvaluator
from overdrive.evaluation import inference_on_dataset
from overdrive.evaluation import print_csv_format
from overdrive.utils import comm
from overdrive.utils.ema import apply_model_ema_and_restore
from overdrive.utils.events import EventStorage
from overdrive.utils.logger import setup_logger
from .base import Trainer

__all__ = ["DefaultTrainer"]


class DefaultTrainer(Trainer):
    """
    Standard single-optimizer training orchestrator.

    Owns: model, optimizer, dataloader, backend, loop, lr_scheduler, checkpointer.
    Override ``run_step`` for custom update logic (e.g. DML with multiple optimizers).
    Override ``build_evaluator`` to plug in dataset-specific evaluators.
    """

    def __init__(self, cfg):
        self.cfg = cfg

        logger = logging.getLogger("overdrive")
        if not logger.isEnabledFor(logging.INFO):
            setup_logger()

        self.hooks: list = []

        # Build backend first (pure config, no model yet)
        self.backend = self.build_backend(cfg)

        # Build raw model, then optimizer on it, then prepare (DDP wrap)
        raw_model = self.build_model(cfg)
        self.optimizer: Optimizer = self.build_optimizer(cfg, raw_model)
        self.gradient_accumulation_steps: int = try_get_key(cfg, "train.gradient_accumulation_steps", default=1)
        self.gradient_clipping = try_get_key(cfg, "train.gradient_clipping", default={})
        self.model: nn.Module = self.backend.prepare(raw_model)

        self.dataloader = self.build_train_dataloader(cfg)
        self._data_loader_iter_obj = None  # created lazily by _data_loader_iter

        self.loop = self.build_loop(cfg, self.dataloader, self.gradient_accumulation_steps)
        self.lr_scheduler = self.build_lr_scheduler(cfg)
        self.storage: EventStorage  # assigned by loop.run()

        self.checkpointer = Checkpointer(
            self.model,
            cfg.train.output_dir,
            trainer=weakref.proxy(self),
        )
        self.register_hooks(self.build_default_hooks(self.lr_scheduler))
        self.register_hooks(self.build_custom_hooks())

    @property
    def mode(self) -> str | None:
        return self.loop.mode

    def run_step(self):
        """
        Single optimizer update. Handles gradient accumulation internally.
        """
        if not self.model.training:
            raise RuntimeError("[DefaultTrainer] model was changed to eval mode!")

        accumulated_loss_dict = {}
        data_time = 0.0

        for _ in range(self.gradient_accumulation_steps):
            start = time.perf_counter()
            data = next(self._data_loader_iter)
            data_time += time.perf_counter() - start

            with self.backend.accumulate(self.model):
                with self.backend.autocast():
                    loss_dict = self.model(data)

                if isinstance(loss_dict, torch.Tensor):
                    losses = loss_dict
                    loss_dict = {"total_loss": loss_dict}
                else:
                    losses = sum(v for k, v in loss_dict.items() if "loss" in k and "[metric]" not in k)

                for key, value in loss_dict.items():
                    value = value.detach() if isinstance(value, torch.Tensor) else value
                    accumulated_loss_dict[key] = accumulated_loss_dict.get(key, 0) + value / self.gradient_accumulation_steps

                self.backend.backward(losses / self.gradient_accumulation_steps)

        loss_dict = accumulated_loss_dict
        loss_dict.update(self.backend.clip_grad(self.optimizer, self.gradient_clipping))
        self.backend.optimizer_step(self.optimizer)
        loss_dict.update(self.backend.update())
        self.optimizer.zero_grad(set_to_none=True)

        self.write_metrics(loss_dict, data_time, self.storage.iter)

    @property
    def _data_loader_iter(self):
        if self._data_loader_iter_obj is None:
            self._data_loader_iter_obj = iter(self.dataloader)
        return self._data_loader_iter_obj

    def reset_data_loader(self, data_loader_builder):
        """
        Replace the dataloader using a no-argument builder and reset its iterator.
        """
        del self.dataloader
        self.dataloader = data_loader_builder()
        self._data_loader_iter_obj = None

    def state_dict(self) -> dict:
        sd = {
            "loop": self.loop.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        backend_sd = self.backend.state_dict()
        if backend_sd:
            sd["backend"] = backend_sd
        hook_state = {}
        for h in self.hooks:
            hsd = h.state_dict()
            if hsd:
                hook_state[h.name] = hsd
        if hook_state:
            sd["hooks"] = hook_state
        return sd

    def load_state_dict(self, state_dict: dict):
        logger = logging.getLogger(__name__)
        if "loop" in state_dict:
            self.loop.load_state_dict(state_dict["loop"])
        if "optimizer" in state_dict:
            self.optimizer.load_state_dict(state_dict["optimizer"])
        if "backend" in state_dict:
            self.backend.load_state_dict(state_dict["backend"])
        for key, value in state_dict.get("hooks", {}).items():
            for h in self.hooks:
                if h.name == key:
                    h.load_state_dict(value)
                    break
            else:
                logger.warning(f"Cannot find hook '{key}', its state_dict is ignored.")

    @classmethod
    def build_backend(cls, cfg):
        backend_cfg = try_get_key(cfg, "train.backend", default="native")
        if backend_cfg == "native":
            return backend.NativeBackend(
                ddp=try_get_key(cfg, "train.ddp", default={}),
                amp=try_get_key(cfg, "train.amp", default={}),
                gradient_accumulation_steps=try_get_key(cfg, "train.gradient_accumulation_steps", default=1),
            )
        raise ValueError(f"Unsupported backend: {backend_cfg}")

    @classmethod
    def build_loop(cls, cfg, dataloader, gradient_accumulation_steps):
        mode = try_get_key(cfg, "train.mode", default="epoch")
        if mode == "epoch":
            return loop.EpochLoop(
                max_epoch=cfg.train.max_epoch,
                max_step_in_epoch=compute_max_step_in_epoch(dataloader, gradient_accumulation_steps),
            )
        elif mode == "iteration":
            return loop.IterationLoop(max_iter=cfg.train.max_iter)
        else:
            raise ValueError(f"Unsupported training mode: {mode}")

    @classmethod
    def build_model(cls, cfg):
        model = instantiate(cfg.model)
        model.to(torch.device(cfg.train.device))
        logger = logging.getLogger(__name__)
        logger.info(f"Model:\n{model}")
        return model

    @classmethod
    def build_optimizer(cls, cfg, model):
        cfg = copy.deepcopy(cfg)
        cfg.optimizer.params.model = model
        return instantiate(cfg.optimizer)

    @classmethod
    def build_lr_scheduler(cls, cfg):
        return instantiate(cfg.lr_multiplier)

    @classmethod
    def build_train_dataloader(cls, cfg):
        return instantiate(cfg.dataloader.train)

    @classmethod
    def build_test_dataloader(cls, cfg, dataset_name):
        origin = cfg.dataloader.test.dataset.names
        cfg.dataloader.test.dataset.names = dataset_name
        dl = instantiate(cfg.dataloader.test)
        cfg.dataloader.test.dataset.names = origin
        return dl

    def build_default_hooks(self, lr_scheduler):
        cfg = copy.deepcopy(self.cfg)
        ret = [hook.IterationTimeHook()]
        ema = try_get_key(cfg, "train.ema", default=None)
        if ema is not None:
            ret.append(hook.EMAHook(**ema))
        if lr_scheduler is not None:
            ret.append(hook.LRSchedulerHook(scheduler=lr_scheduler))

        if comm.is_main_process():
            ret.append(hook.CheckpointHook(self.checkpointer, **cfg.train.checkpointer))

        def test_and_save_results():
            self._last_eval_results = self.test(self.cfg, self.model)
            return self._last_eval_results

        ret.append(hook.EvalHook(self.cfg.train.eval_period, test_and_save_results))

        if comm.is_main_process():
            ret.append(hook.BestCheckpointHook(checkpointer=self.checkpointer, **cfg.train.best_checkpointer))
            ret.append(hook.CommonMetricPrinterHook(try_get_key(cfg, "train.log_period", default=10)))
            ret.append(hook.TensorboardXHook(try_get_key(cfg, "train.log_period", default=10), cfg.train.output_dir))
        return ret

    def build_custom_hooks(self):
        cfg = copy.deepcopy(self.cfg)

        hooks = []
        for hook_cfg in try_get_key(cfg, "train.custom_hooks", default=[]):
            hooks.append(instantiate(hook_cfg))
        return hooks

    @classmethod
    def test(cls, cfg, model, evaluators=None):
        logger = logging.getLogger(__name__)

        if isinstance(evaluators, DatasetEvaluator):
            evaluators = [evaluators]

        dataset_names = cfg.dataloader.test.dataset.names
        if isinstance(dataset_names, str):
            dataset_names = [dataset_names]

        if evaluators is not None and len(dataset_names) != len(evaluators):
            raise ValueError(f"{len(dataset_names)} != {len(evaluators)}")

        results = OrderedDict()
        with apply_model_ema_and_restore(model):
            for idx, dataset_name in enumerate(dataset_names):
                data_loader = cls.build_test_dataloader(cfg, dataset_name)
                if evaluators is not None:
                    evaluator = evaluators[idx]
                else:
                    try:
                        evaluator = cls.build_evaluator(cfg, dataset_name)
                    except NotImplementedError:
                        logger.warning("No evaluator found. Use `DefaultTrainer.test(evaluators=)`, or implement its `build_evaluator` method.")
                        results[dataset_name] = {}
                        continue

                with cls._build_eval_autocast_context(cfg):
                    results_i = inference_on_dataset(model, data_loader, evaluator)
                results[dataset_name] = results_i

                if comm.is_main_process():
                    if not isinstance(results_i, dict):
                        raise TypeError(f"Evaluator must return a dict on the main process. Got {results_i} instead.")
                    logger.info(f"Evaluation results for {dataset_name} in csv format:")
                    print_csv_format(results_i)

        if len(results) == 1:
            results = list(results.values())[0]
        return results

    @staticmethod
    def _build_eval_autocast_context(cfg):
        amp = try_get_key(cfg, "train.amp", default={})
        if not amp.get("enable", False):
            return nullcontext()

        mixed_precision = amp.get("mixed_precision", "fp16")
        if mixed_precision not in {"fp16", "bf16"}:
            raise ValueError(f"Unsupported mixed_precision for evaluation: {mixed_precision}")

        amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[mixed_precision]
        return torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)

    @classmethod
    def build_evaluator(cls, cfg, dataset_name):
        raise NotImplementedError(
            "If you want Trainer to automatically run evaluation, please implement `build_evaluator()` in subclasses (see train_net.py for example). "
            "Alternatively, you can call evaluation functions yourself."
        )
