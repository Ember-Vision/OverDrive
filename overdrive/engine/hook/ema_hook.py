import logging

from overdrive.utils.ema import EMAState
from overdrive.utils.ema import EMAUpdater
from overdrive.utils.ema import unwrap_model
from .base import Hook
from .priority import HookPriority

__all__ = ["EMAHook"]

logger = logging.getLogger(__name__)


class EMAHook(Hook):
    """
    Maintain an exponential moving average (EMA) of the training model weights.

    On every ``update_period`` optimizer steps the shadow weights are blended
    toward the live model weights using a smooth exponential decay ramp.  The
    EMA is attached to the unwrapped model as ``model.ema_state`` so that
    other framework components can discover it without being tightly coupled
    to this hook:

    - :meth:`~overdrive.checkpoint.Checkpointer.save` calls
      :func:`~overdrive.utils.ema.get_model_ema` and, when an EMA is present,
      substitutes EMA weights for ``data["model"]`` so every checkpoint
      (periodic, best, final) automatically stores the EMA.
    - :meth:`~overdrive.engine.trainer.Trainer.test` calls
      :func:`~overdrive.utils.ema.apply_model_ema_and_restore` so that
      evaluation always runs against the EMA weights.

    **Resume behaviour.**  Because the checkpoint's ``data["model"]`` holds
    EMA weights, the :class:`~overdrive.checkpoint.Checkpointer` loads them
    back into the live model before ``before_train`` is called.  At that
    point ``before_train`` takes a fresh snapshot from the live model, making
    both the live model and the shadow identical to the saved EMA.  No
    separate EMA state needs to be stored in the checkpoint; the hook's
    ``state_dict`` returns ``{}`` and the loop simply skips it.

    When an existing model is explicitly supplied, the trainer may restore
    this hook's EMAState before before_train. That initialized shadow is kept;
    persistence of a separate shadow is the trainer's responsibility.

    **Step-count continuity.**  The EMA updater receives the cumulative update
    count computed from the loop's own ``iter``/``epoch`` counter, which is
    saved and restored by the loop itself.  The decay ramp therefore continues
    smoothly across resumes without any extra bookkeeping in this hook.

    Examples:

        >>> from overdrive.config import LazyCall as L
        >>> from overdrive.engine.hook import EMAHook
        >>> # enable EMA by adding the hook to the custom hook list
        >>> train.custom_hooks = [
        ...     L(EMAHook)(decay=0.9999, tau=2000.0),
        ... ]
    """

    def __init__(
        self,
        decay: float = 0.9999,
        tau: float = 2000.0,
        update_period: int = 1,
        use_lerp: bool = False,
        include_frozen: bool = True,
        include_buffer: bool = True,
        device: str = "",
        priority: HookPriority = HookPriority.NORMAL,
        name: str | None = None,
        model=None,
    ):
        """
        Args:
            decay: Maximum EMA decay coefficient.  The effective decay ramps
                from near zero toward this ceiling over the first ``tau``
                update steps, preventing early poor-quality weights from
                dominating the average.
            tau: Decay-ramp time constant in update steps.  Set ``<= 0`` to
                use a constant *decay* from step 1 (no warm-up ramp).
            update_period: Update the shadow weights every this many
                optimizer steps.  Defaults to 1 (every step).
            use_lerp: Use ``torch._foreach_lerp_`` for the fused EMA step
                instead of ``_foreach_mul_`` + ``_foreach_add_``.  The two
                are mathematically equivalent; lerp may be numerically
                preferable when *decay* is very close to 1.
            include_frozen: Track parameters whose ``requires_grad`` is
                ``False``.  Disabling this saves memory when the model has
                large frozen layers but omits them from the average.
            include_buffer: Track registered buffers such as BatchNorm
                running statistics.  Excluding buffers can hurt accuracy
                (e.g. ~0.7 pp on EfficientNet), so the default is ``True``.
            device: Device string for the shadow tensors (e.g. ``"cpu"`` to
                keep EMA weights off the GPU).  An empty string keeps the
                shadow on the same device as the model.
            priority: Execution priority of the hook.  ``NORMAL`` (50)
                places the EMA update after ``LRSchedulerHook`` (HIGH=25)
                and before the eval / checkpoint hooks (LOW=75), ensuring
                that every checkpoint and evaluation run uses the freshest
                EMA weights.
            name: Hook name, defaulting to the class name (``"EMAHook"``).
            model: Optional existing model to track instead of trainer.model.
                An explicitly bound model keeps EMA state restored by its trainer.
        """
        super().__init__(priority=priority, name=name)

        if update_period <= 0:
            raise ValueError(f"update_period must be >= 1, got {update_period}")

        if decay < 0.0 or decay > 1.0:
            raise ValueError(f"decay must be in [0, 1], got {decay}")

        if tau < 0:
            raise ValueError(f"tau must be >= 0 (use 0 to disable the ramp), got {tau}")

        self.ema_state = EMAState(
            include_frozen=include_frozen,
            include_buffer=include_buffer,
            device=device,
        )
        self.updater = EMAUpdater(
            state=self.ema_state,
            decay=decay,
            tau=tau,
            use_lerp=use_lerp,
            device=device,
        )
        self.update_period = update_period
        self.model = model

    def before_train(self):
        """
        Initialise the EMA shadow from the current model weights.

        On a fresh run this snapshot captures the model's initial weights as
        the starting point of the moving average.  On resume the
        :class:`~overdrive.checkpoint.Checkpointer` has already loaded the
        saved EMA weights into the live model before this method is called, so
        snapshotting the live model gives ``live == shadow == saved EMA``.

        The EMA state is then attached to the unwrapped model as
        ``model.ema_state`` so that :meth:`Checkpointer.save
        <overdrive.checkpoint.Checkpointer.save>` and :meth:`Trainer.test
        <overdrive.engine.trainer.Trainer.test>` can discover it without
        coupling to this hook class.
        """
        model = unwrap_model(self.model if self.model is not None else self.trainer.model)
        if self.model is None or not self.ema_state.has_inited():
            self.updater.init_state(model)
        model.ema_state = self.ema_state

        global_step = self._global_step()
        num_updates = global_step // self.update_period
        effective_decay = self.updater._effective_decay(max(num_updates, 1))
        logger.info(f"EMAHook: initialised {len(self.ema_state.state)} shadow tensors (global_step={global_step}, num_updates={num_updates}, effective_decay={effective_decay:.6f}).")

    def after_step(self):
        """
        Update the EMA shadow weights once every ``update_period`` steps.

        The cumulative update count is derived from the loop's own step
        counter so the decay ramp is continuous across training resumes.
        """
        global_step = self._global_step()
        if global_step % self.update_period == 0:
            model = unwrap_model(self.model if self.model is not None else self.trainer.model)
            num_updates = global_step // self.update_period
            self.updater.update(model, num_updates)

    def _global_step(self) -> int:
        """
        Return the number of optimizer steps completed so far (1-indexed).
        """
        if self.trainer.loop.mode == "iteration":
            return self.trainer.loop.iter + 1
        else:
            return self.trainer.loop.epoch * self.trainer.loop.max_step_in_epoch + self.trainer.loop.step_in_epoch + 1
