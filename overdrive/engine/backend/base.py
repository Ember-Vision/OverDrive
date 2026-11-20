import torch
import torch.nn as nn
from torch.optim import Optimizer

__all__ = ["Backend"]


class Backend:
    """
    Distributed/AMP/gradient-accumulation/clipping primitives.
    """

    def prepare(self, model: nn.Module) -> nn.Module:
        """
        Wrap model for distributed training (e.g. DDP).
        """
        raise NotImplementedError

    def autocast(self):
        """
        Return a context manager for mixed-precision forward passes.
        """
        raise NotImplementedError

    def accumulate(self, model: nn.Module):
        """
        Context manager for one accumulation sub-step.
        """
        raise NotImplementedError

    def backward(self, loss: torch.Tensor):
        """
        Scale and backward the loss through the shared GradScaler.
        """
        raise NotImplementedError

    def clip_grad(self, optimizer: Optimizer, clip_cfg) -> dict:
        """
        Unscale and clip gradients for ``optimizer``.

        Args:
            optimizer: The optimizer whose parameters should be clipped.
            clip_cfg: Clipping configuration (``enable``, ``type``, ``value``,
                ``norm``). Pass ``None`` or a config with ``enable=False`` to
                skip clipping for this optimizer.
        """
        raise NotImplementedError

    def optimizer_step(self, optimizer: Optimizer):
        """
        Step the optimizer (handles GradScaler when AMP is on).

        Only calls ``scaler.step(optimizer)``; call :meth:`update` once after
        all optimizers have stepped to finish the precision update.
        """
        raise NotImplementedError

    def update(self) -> dict:
        """
        Finish the precision update (``scaler.update()``).

        Call this once per training step after all ``optimizer_step`` calls
        have completed. Returns scaler metrics (e.g. the current scale) or
        an empty dict when AMP is disabled.
        """
        raise NotImplementedError

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state_dict: dict):
        pass
