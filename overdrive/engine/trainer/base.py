import bisect
import weakref

import numpy as np
import torch

from overdrive.utils import comm
from overdrive.utils.events import get_event_storage

__all__ = ["Trainer"]


class Trainer:
    """
    Base class for all training orchestrators.

    Provides the hook registration/dispatch protocol, the train/resume_or_load
    entry points, and the write_metrics utility. Subclasses must implement
    ``run_step()``, ``state_dict()``, ``load_state_dict()``, ``build_backend()``,
    and ``build_loop()``.

    Every subclass ``__init__`` must initialise these attributes before calling
    any method defined here::

        self.hooks = []          # register_hook reads this
        self.backend             # used by run_step implementations
        self.loop                # used by train()
        self.checkpointer        # used by resume_or_load()
    """

    def register_hook(self, hook):
        if hook is None:
            return
        hook.trainer = weakref.proxy(self)
        priorities = [h.priority for h in self.hooks]
        idx = bisect.bisect_right(priorities, hook.priority)
        self.hooks.insert(idx, hook)

    def register_hooks(self, hooks):
        for h in hooks:
            self.register_hook(h)

    def before_train(self):
        for h in self.hooks:
            h.before_train()

    def before_epoch(self):
        for h in self.hooks:
            h.before_epoch()

    def before_step(self):
        for h in self.hooks:
            h.before_step()

    def after_step(self):
        for h in self.hooks:
            h.after_step()

    def after_epoch(self):
        for h in self.hooks:
            h.after_epoch()

    def after_train(self):
        for h in self.hooks:
            h.after_train()

    def train(self):
        self.loop.run(self)

    def resume_or_load(self, resume: bool = True):
        self.checkpointer.resume_or_load(self.cfg.train.init_checkpoint, resume=resume)

    def run_step(self):
        raise NotImplementedError

    def state_dict(self) -> dict:
        raise NotImplementedError

    def load_state_dict(self, state_dict: dict):
        raise NotImplementedError

    @classmethod
    def build_backend(cls, cfg):
        raise NotImplementedError

    @classmethod
    def build_loop(cls, cfg, *args, **kwargs):
        raise NotImplementedError

    @staticmethod
    def write_metrics(
        loss_dict,
        data_time: float,
        cur_iter: int,
        prefix: str = "",
    ):
        """All-gather losses across ranks and write to EventStorage."""
        metrics_dict = {k: (v.detach().cpu().item() if isinstance(v, torch.Tensor) else v) for k, v in loss_dict.items()}
        metrics_dict["data_time"] = data_time

        storage = get_event_storage()
        all_metrics_dict = comm.all_gather(metrics_dict)

        if comm.is_main_process():
            data_time = np.max([x.pop("data_time") for x in all_metrics_dict])
            storage.put_scalar("data_time", data_time, cur_iter=cur_iter)

            metrics_dict = {k: np.mean([x[k] for x in all_metrics_dict]) for k in all_metrics_dict[0].keys()}
            total_losses_reduced = sum(v for k, v in metrics_dict.items() if "loss" in k and "[metric]" not in k)
            if not np.isfinite(total_losses_reduced):
                raise FloatingPointError(f"Loss became infinite or NaN at iteration={cur_iter}!\nloss_dict = {metrics_dict}")
            storage.put_scalar(f"{prefix}total_loss", total_losses_reduced, cur_iter=cur_iter)
            if len(metrics_dict) > 1:
                storage.put_scalars(cur_iter=cur_iter, **metrics_dict)
