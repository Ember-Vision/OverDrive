import itertools
import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextlib import nullcontext

import torch
import torch.nn as nn

__all__ = [
    "EMAState",
    "EMAUpdater",
    "apply_model_ema_and_restore",
    "get_model_ema",
    "unwrap_model",
]

logger = logging.getLogger(__name__)


def unwrap_model(model: nn.Module) -> nn.Module:
    """
    Unwrap torch.compile and distributed-parallel wrappers to the base module.

    Strips ``_orig_mod`` (torch.compile) and ``.module`` of
    ``DistributedDataParallel`` / ``DataParallel`` until no more such wrappers
    remain.

    Args:
        model: A possibly-wrapped ``nn.Module``.

    Returns:
        The innermost base ``nn.Module``.
    """
    while True:
        if hasattr(model, "_orig_mod") and isinstance(model._orig_mod, nn.Module):
            model = model._orig_mod
        elif isinstance(model, (nn.parallel.DataParallel, nn.parallel.DistributedDataParallel)):
            model = model.module
        else:
            return model


def get_model_ema(model: nn.Module) -> "EMAState | None":
    """
    Return the :class:`EMAState` attached to *model*, or ``None``.

    Unwraps DDP / torch.compile wrappers before looking up ``ema_state``.
    Returns ``None`` when the model has no ``ema_state`` attribute or the
    state has not been initialised yet.

    Args:
        model: A possibly-wrapped ``nn.Module``.

    Returns:
        The attached :class:`EMAState` if present and initialised, else
        ``None``.
    """
    inner = unwrap_model(model)
    ema = getattr(inner, "ema_state", None)
    if isinstance(ema, EMAState) and ema.has_inited():
        return ema
    return None


@contextmanager
def apply_model_ema_and_restore(model: nn.Module):
    """
    Context manager that temporarily applies EMA weights to *model*.

    When the model has an attached and initialised :class:`EMAState` the EMA
    shadow weights are swapped into the live model on entry and the original
    weights are restored unconditionally on exit.  When no EMA is present the
    context manager is a no-op.

    Args:
        model: A possibly-wrapped ``nn.Module``.

    Yields:
        Nothing.

    Examples:

        >>> with apply_model_ema_and_restore(model):
        ...     results = evaluate(model, data_loader, evaluator)
    """
    ema = get_model_ema(model)
    if ema is None:
        with nullcontext():
            yield
        return
    inner = unwrap_model(model)
    with ema.apply_and_restore(inner):
        yield


class EMAState:
    """
    Shadow-weight store for exponential moving average of model parameters.

    Keeps a flat ``dict[str, Tensor]`` of detached, cloned tensors that
    mirror the tracked subset of the model's named parameters and/or
    registered buffers.  The store can live on a different device from the
    live model; ``apply_to`` uses ``Tensor.data.copy_()`` which handles
    cross-device transfers transparently.

    The class intentionally carries no decay logic; that lives in
    :class:`EMAUpdater` so the two concerns stay separate.

    Examples:

        >>> from overdrive.utils.ema import EMAState
        >>> # create a store and snapshot the model's current weights
        >>> state = EMAState(include_frozen=True, include_buffer=True)
        >>> state.save_from(model)
        >>> # install EMA weights into the model for evaluation
        >>> state.apply_to(model)
    """

    def __init__(
        self,
        include_frozen: bool = True,
        include_buffer: bool = True,
        device: str = "",
    ):
        """
        Args:
            include_frozen: Whether to track parameters whose
                ``requires_grad`` is ``False``.  Setting this to ``False``
                saves memory but omits frozen layers from the average.
            include_buffer: Whether to track registered buffers such as
                BatchNorm running statistics.  Excluding buffers can reduce
                accuracy (e.g. ~0.7 pp on EfficientNet), so the default is
                ``True``.
            device: Device string for the shadow tensors (e.g. ``"cpu"``
                to store EMA weights off the GPU).  An empty string keeps
                the shadow on the same device as the model tensors.
        """
        self.include_frozen = include_frozen
        self.include_buffer = include_buffer
        self.device = device
        self.state: dict[str, torch.Tensor] = {}

    @classmethod
    def from_model(cls, model: nn.Module, device: str = "", **kwargs) -> "EMAState":
        """
        Create an :class:`EMAState` pre-populated from *model*.

        Args:
            model: Source module (should be the unwrapped base module).
            device: Override the storage device for this instance.
            **kwargs: Forwarded to :meth:`__init__` (``include_frozen``,
                ``include_buffer``).

        Returns:
            A new :class:`EMAState` whose ``state`` dict is a snapshot of
            the model's current weights.
        """
        obj = cls(device=device, **kwargs)
        obj.save_from(model, device=device)
        return obj

    def save_from(self, model: nn.Module, device: str = ""):
        """
        Snapshot the tracked tensors from *model* into ``self.state``.

        Existing state is cleared before the new snapshot is taken.

        Args:
            model: Source module.
            device: Device to move the cloned tensors to.  An empty string
                uses ``self.device``; if that is also empty the tensors stay
                on their original device.
        """
        self.clear()
        target = device or self.device
        for name, val in self._iter_model_state(model):
            cloned = val.detach().clone()
            self.state[name] = cloned.to(target) if target else cloned

    def _iter_model_state(self, model: nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
        """
        Yield ``(name, tensor)`` pairs for all tracked model state.

        Respects ``include_frozen`` (for parameters) and
        ``include_buffer`` (for buffers).

        Args:
            model: The module to iterate over.

        Yields:
            Tuples of ``(fully_qualified_name, tensor)``.
        """
        params: Iterator[tuple[str, torch.Tensor]] = ((n, p) for n, p in model.named_parameters() if p.requires_grad or self.include_frozen)
        if self.include_buffer:
            params = itertools.chain(params, model.named_buffers())
        yield from params

    def apply_to(self, model: nn.Module):
        """
        Copy the shadow weights into *model* in-place.

        Uses ``Tensor.data.copy_()`` so cross-device transfers (e.g. CPU
        shadow into a GPU model) are handled transparently without touching
        the autograd graph.

        Args:
            model: Destination module (should be the unwrapped base module).
        """
        for name, val in self._iter_model_state(model):
            shadow = self.state.get(name)
            if shadow is not None:
                val.data.copy_(shadow)

    @contextmanager
    def apply_and_restore(self, model: nn.Module):
        """
        Context manager that swaps in EMA weights, then restores originals.

        On entry the current model weights are snapshotted and the shadow
        weights are written into the model.  On exit the original weights are
        restored regardless of any exception.

        Args:
            model: Module whose weights are temporarily replaced (should be
                the unwrapped base module).

        Yields:
            The temporary :class:`EMAState` holding the original live weights.

        Examples:

            >>> with ema_state.apply_and_restore(model):
            ...     results = evaluate(model)
        """
        original = EMAState.from_model(
            model,
            device=self.device,
            include_frozen=self.include_frozen,
            include_buffer=self.include_buffer,
        )
        self.apply_to(model)
        try:
            yield original
        finally:
            original.apply_to(model)

    def merged_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """
        Build a model ``state_dict`` with EMA weights substituted in.

        The base dict is taken from ``model.state_dict()`` (so all keys are
        present, including those not tracked by EMA such as frozen parameters
        when ``include_frozen=False`` or buffers when
        ``include_buffer=False``).  Every key whose underlying storage
        corresponds to a tracked tensor is then replaced with the shadow
        value.

        Tied weights (multiple ``state_dict`` keys sharing one storage) are
        handled correctly: all aliases pointing to a tracked parameter receive
        the same EMA shadow value.

        The model is never modified.

        Args:
            model: The unwrapped live module.

        Returns:
            A new ``dict`` suitable for use as ``data["model"]`` in a
            checkpoint.
        """
        # Map a model tensor's storage identity to the canonical EMA-tracked
        # name.  ``named_parameters``/``named_buffers`` yield ``nn.Parameter``
        # objects, while ``state_dict()`` yields detached tensors with the same
        # underlying storage, so we match by storage rather than by tensor id.
        storage_to_name: dict[int, str] = {}
        for name, val in model.named_parameters(remove_duplicate=False):
            if name in self.state:
                storage_to_name[id(val.untyped_storage())] = name
        if self.include_buffer:
            for name, val in model.named_buffers(remove_duplicate=False):
                if name in self.state:
                    storage_to_name[id(val.untyped_storage())] = name

        result: dict[str, torch.Tensor] = {}
        for key, val in model.state_dict().items():
            canon = storage_to_name.get(id(val.untyped_storage()))
            if canon is not None:
                result[key] = self.state[canon].detach().clone()
            else:
                result[key] = val
        return result

    def has_inited(self) -> bool:
        """
        Return ``True`` when the state dict has been populated.

        Returns:
            ``True`` if ``state`` is non-empty.
        """
        return len(self.state) > 0

    def clear(self):
        """
        Delete all stored shadow tensors.
        """
        self.state.clear()


class EMAUpdater:
    """
    Computes and applies the exponential moving average update step.

    Uses a smooth exponential ramp for the effective decay coefficient
    (borrowed from ultralytics):

    .. math::

        d(n) = \\text{decay} \\times \\bigl(1 - e^{-n / \\tau}\\bigr)

    where :math:`n` is the number of completed update steps passed by the
    caller.  This starts near zero so the shadow copy adapts quickly from the
    initial snapshot and then gradually approaches the configured *decay*
    ceiling.  Setting ``tau <= 0`` disables the ramp and uses a constant
    *decay* from step 1.

    The update formula applied to each tracked floating-point tensor is:

    .. math::

        x_{\\text{ema}} \\leftarrow d \\cdot x_{\\text{ema}}
        + (1 - d) \\cdot x_{\\text{model}}

    Floating-point tensors (fp32, fp16, bf16) are processed in a single fused
    kernel via ``torch._foreach_mul_`` + ``torch._foreach_add_`` (or
    ``torch._foreach_lerp_`` when ``use_lerp=True``).  Non-floating-point
    tensors (e.g. ``num_batches_tracked``) are copied directly from the live
    model without blending, so integer counters stay accurate.
    """

    def __init__(
        self,
        state: EMAState,
        decay: float = 0.9999,
        tau: float = 2000.0,
        use_lerp: bool = False,
        device: str = "",
    ):
        """
        Args:
            state: The :class:`EMAState` that this updater writes into.
            decay: Maximum EMA decay coefficient (asymptotic ceiling).
            tau: Decay-ramp time constant in update steps.  Larger values
                make the ramp slower.  Set ``<= 0`` to disable the ramp and
                use a constant *decay* from step 1.
            use_lerp: Use ``torch._foreach_lerp_`` for the fused update
                instead of ``_foreach_mul_`` + ``_foreach_add_``.  The two
                are mathematically equivalent; lerp may be numerically
                preferable when *decay* is very close to 1.
            device: Device to move model tensors to before blending.
                Required when the shadow lives on a different device (e.g.
                ``"cpu"``) because ``_foreach_*`` ops need same-device
                tensors.
        """
        self.state = state
        self.decay = decay
        self.tau = tau
        self.use_lerp = use_lerp
        self.device = device

    def init_state(self, model: nn.Module):
        """
        Take the initial snapshot of *model* into the linked :class:`EMAState`.

        Should be called once before the first :meth:`update`, typically in
        :meth:`~overdrive.engine.hook.EMAHook.before_train`.

        Args:
            model: The unwrapped base module to snapshot.
        """
        self.state.save_from(model, device=self.device)

    def _effective_decay(self, num_updates: int) -> float:
        """
        Compute the effective decay for a given update step count.

        Args:
            num_updates: The cumulative number of EMA updates completed so
                far (including the current one).

        Returns:
            The decay coefficient :math:`d(n)` after applying the
            exponential ramp, capped at :attr:`decay`.
        """
        if self.tau <= 0:
            return self.decay
        return self.decay * (1.0 - math.exp(-num_updates / self.tau))

    @torch.no_grad()
    def update(self, model: nn.Module, num_updates: int):
        """
        Perform one EMA update step.

        The caller is responsible for tracking the cumulative update count
        and passing it as *num_updates*.  This makes the updater stateless
        with respect to the step counter, so resume requires no extra
        serialisation beyond the loop's own iteration counter.

        All floating-point tensors (fp16, bf16, fp32, fp64, and any future
        floating-point dtype) are blended via the EMA formula.
        Non-floating-point tensors (e.g. ``num_batches_tracked``) are copied
        directly from the live model so integer counters remain accurate.

        The entire method runs inside ``torch.no_grad()`` so the shadow
        tensors never accumulate ``grad_fn`` nodes or autograd history.

        Args:
            model: The unwrapped live model whose current weights are blended
                into the shadow.
            num_updates: The cumulative EMA update count after this step
                (1-indexed).  Used to compute the effective decay via the
                exponential ramp.
        """
        d = self._effective_decay(num_updates)

        ema_floats: list[torch.Tensor] = []
        model_floats: list[torch.Tensor] = []

        for name, model_val in self.state._iter_model_state(model):
            shadow_val = self.state.state.get(name)
            if shadow_val is None:
                continue
            # Move model tensor to shadow device when they differ (e.g. CPU EMA).
            if self.device:
                model_val = model_val.to(self.device)
            if model_val.dtype.is_floating_point:
                ema_floats.append(shadow_val)
                model_floats.append(model_val)
            else:
                # Non-float tensors: copy the live value directly.
                shadow_val.data.copy_(model_val)

        if ema_floats:
            if self.use_lerp:
                torch._foreach_lerp_(ema_floats, model_floats, 1.0 - d)
            else:
                torch._foreach_mul_(ema_floats, d)
                torch._foreach_add_(ema_floats, model_floats, alpha=1.0 - d)
