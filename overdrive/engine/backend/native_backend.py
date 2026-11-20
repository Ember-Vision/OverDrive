from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Optimizer

from overdrive.config import try_get_key
from overdrive.utils import comm
from .base import Backend

__all__ = ["NativeBackend"]


class NativeBackend(Backend):
    """PyTorch backend for distributed and mixed-precision training.

    Wraps models in DDP when multiple processes are active and manages CUDA
    autocast, gradient accumulation, clipping, optimizer steps, and GradScaler
    state. The mixed-precision mode can be ``fp16`` or ``bf16``; gradient
    scaling is enabled only for ``fp16``.

    Args:
        ddp: Keyword arguments passed to ``DistributedDataParallel``. The
            optional ``fp16_compression`` entry enables its FP16 compression
            communication hook.
        amp: Mixed-precision settings. Supports ``enable``,
            ``mixed_precision``, and the GradScaler options ``init_scale``,
            ``growth_factor``, ``backoff_factor``, and ``growth_interval``.
        gradient_accumulation_steps: Number of micro-batches in one
            accumulation window. Must be a positive integer.
    """

    def __init__(
        self,
        ddp: Mapping[str, Any] | None = None,
        amp: Mapping[str, Any] | None = None,
        gradient_accumulation_steps: int = 1,
    ):
        ddp = ddp or {}
        amp = amp or {}

        self.ddp = dict(ddp)

        self.enable_amp = try_get_key(amp, "enable", default=False)
        self.amp_dtype = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[try_get_key(amp, "mixed_precision", default="fp16")]
        scaler_enabled = self.enable_amp and self.amp_dtype == torch.float16
        self.grad_scaler = torch.amp.GradScaler(
            device="cuda",
            enabled=scaler_enabled,
            init_scale=try_get_key(amp, "init_scale", default=65536),
            growth_factor=try_get_key(amp, "growth_factor", default=2.0),
            backoff_factor=try_get_key(amp, "backoff_factor", default=0.5),
            growth_interval=try_get_key(amp, "growth_interval", default=2000),
        )

        self.gradient_accumulation_steps = gradient_accumulation_steps
        self._accumulation_step: int = 0

    def prepare(self, model: nn.Module) -> nn.Module:
        """
        DDP-wrap model and configure the accumulation window.
        """
        return self.create_ddp_model(model, **self.ddp)

    def autocast(self):
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.enable_amp)

    def accumulate(self, model: nn.Module):
        self._accumulation_step = (self._accumulation_step + 1) % self.gradient_accumulation_steps
        sync = self._accumulation_step == 0
        if not sync and isinstance(model, DistributedDataParallel):
            return model.no_sync()
        return nullcontext()

    def backward(self, loss: torch.Tensor):
        self.grad_scaler.scale(loss).backward()

    def clip_grad(self, optimizer: Optimizer, clip_cfg) -> dict:
        """
        Unscale and clip gradients for ``optimizer``.

        Args:
            optimizer: Optimizer whose param-group parameters are clipped.
            clip_cfg: A mapping with keys ``enable``, ``type``, ``value``,
                ``norm``. Pass ``None`` or ``{"enable": False}`` to skip.
        """
        metrics: dict = {}
        if not clip_cfg:
            return metrics

        enable = try_get_key(clip_cfg, "enable", default=False)
        if not enable:
            return metrics

        self.grad_scaler.unscale_(optimizer)
        params = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad and p.grad is not None]
        clip_type = try_get_key(clip_cfg, "type", default="norm")
        clip_value = try_get_key(clip_cfg, "value", default=1.0)
        if clip_type == "norm":
            norm_type = try_get_key(clip_cfg, "norm", default=2.0)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, clip_value, norm_type=norm_type)
            metrics["[metric]grad_norm"] = grad_norm
        elif clip_type == "value":
            torch.nn.utils.clip_grad_value_(params, clip_value)
        else:
            raise ValueError(f"Unknown gradient clipping type: {clip_type}")
        return metrics

    def optimizer_step(self, optimizer: Optimizer):
        """
        Step the optimizer via GradScaler (skips on FP16 overflow).
        """
        self.grad_scaler.step(optimizer)

    def update(self) -> dict:
        """
        Finish the precision update; call once per step after all optimizer steps.
        """
        self.grad_scaler.update()
        if self.grad_scaler.is_enabled():
            return {"[metric]grad_scaler": self.grad_scaler.get_scale()}
        return {}

    def state_dict(self) -> dict:
        if self.grad_scaler.is_enabled():
            return {"grad_scaler": self.grad_scaler.state_dict()}
        return {}

    def load_state_dict(self, state_dict: dict):
        self._accumulation_step = 0
        if self.grad_scaler.is_enabled() and "grad_scaler" in state_dict:
            self.grad_scaler.load_state_dict(state_dict["grad_scaler"])

    @staticmethod
    def create_ddp_model(model, *, fp16_compression=False, **kwargs):
        if comm.get_world_size() == 1:
            return model

        if "device_ids" not in kwargs:
            first_param = next(iter(model.parameters()), None)
            if first_param is not None and first_param.is_cuda:
                kwargs["device_ids"] = [comm.get_local_rank()]

        ddp = DistributedDataParallel(model, **kwargs)
        if fp16_compression:
            from torch.distributed.algorithms.ddp_comm_hooks import default as comm_hooks

            ddp.register_comm_hook(state=None, hook=comm_hooks.fp16_compress_hook)

        return ddp
