import logging
from collections import Counter

from torch.optim.lr_scheduler import LRScheduler

from overdrive.solver import LRMultiplier
from overdrive.solver import ParamScheduler
from .base import Hook
from .priority import HookPriority

__all__ = ["LRSchedulerHook"]


class LRSchedulerHook(Hook):
    """
    Log the current learning rate and step the scheduler after each training step.

    The learning rate of a representative optimizer parameter group is
    recorded in ``self.trainer.storage`` before the scheduler is advanced.
    A :obj:`ParamScheduler` is wrapped into a :obj:`LRMultiplier` in
    :meth:`before_train`, using the counters from ``self.trainer.loop``.
    """

    def __init__(
        self,
        optimizer=None,
        scheduler=None,
        priority: HookPriority = HookPriority.HIGH,
        name: str | None = None,
        metric_name: str = "lr",
    ):
        """
        Args:
            optimizer (torch.optim.Optimizer, optional): Optimizer whose
                learning rate is scheduled. If ``None``, the optimizer is
                resolved from ``self.trainer.optimizer`` in
                :meth:`before_train`.
            scheduler (LRScheduler or ParamScheduler, optional): Learning rate
                scheduler. If ``None``, the scheduler is resolved from
                ``self.trainer.lr_scheduler``. A :obj:`ParamScheduler` is wrapped
                into a :obj:`LRMultiplier` in :meth:`before_train`.
            priority: Execution priority of the hook.
            name: Hook name, defaulting to the class name.
            metric_name: Event storage key for this optimizer's learning rate.
        """
        super().__init__(priority=priority, name=name)

        self._optimizer = optimizer
        self._scheduler = scheduler
        self.metric_name = metric_name

    def before_train(self):
        """
        Resolve the optimizer and finalize the scheduler before training.

        Use ``self.trainer.optimizer`` when no optimizer was provided and
        resolve the scheduler through :attr:`scheduler`. Wrap a
        :obj:`ParamScheduler` into a :obj:`LRMultiplier` using the counters
        from ``self.trainer.loop``:

        * In epoch mode, the total number of steps is
          ``max_epoch * max_step_in_epoch``, ``steps_per_epoch`` is
          ``max_step_in_epoch``, and ``last_iter`` is
          ``epoch * max_step_in_epoch + step_in_epoch - 1``.
        * In iteration mode, the total number of steps is ``max_iter``,
          ``steps_per_epoch`` is ``1``, and ``last_iter`` is ``iter - 1``.

        Select the parameter group used for learning-rate logging after
        initializing the scheduler.
        """
        self._optimizer = self._optimizer or self.trainer.optimizer
        if isinstance(self.scheduler, ParamScheduler):
            max_step = self.trainer.loop.max_epoch * self.trainer.loop.max_step_in_epoch if self.trainer.loop.mode == "epoch" else self.trainer.loop.max_iter
            last_step = self.trainer.loop.epoch * self.trainer.loop.max_step_in_epoch + self.trainer.loop.step_in_epoch - 1 if self.trainer.loop.mode == "epoch" else self.trainer.loop.iter - 1
            steps_per_epoch = self.trainer.loop.max_step_in_epoch if self.trainer.loop.mode == "epoch" else 1
            self._scheduler = LRMultiplier(
                self._optimizer,
                self.scheduler,
                max_step,
                steps_per_epoch=steps_per_epoch,
                last_iter=last_step,
            )
        self._best_param_group_id = LRSchedulerHook.get_best_param_group_id(self._optimizer)

    @staticmethod
    def get_best_param_group_id(optimizer):
        """
        Pick the param group that best represents the model's learning rate.

        When the largest group holds a single parameter tensor, choose the
        first group with the most common learning rate. Otherwise choose
        the first group with the most parameter tensors. Tensor sizes are
        not considered, and ties are resolved by first occurrence.

        Args:
            optimizer (torch.optim.Optimizer): Optimizer to inspect.

        Returns:
            int: Index of the selected param group in
            ``optimizer.param_groups``.
        """
        largest_group = max(len(g["params"]) for g in optimizer.param_groups)

        if largest_group == 1:
            lr_count = Counter([g["lr"] for g in optimizer.param_groups])
            lr = lr_count.most_common()[0][0]
            for i, g in enumerate(optimizer.param_groups):
                if g["lr"] == lr:
                    return i
        else:
            for i, g in enumerate(optimizer.param_groups):
                if len(g["params"]) == largest_group:
                    return i

    def after_step(self):
        """
        Log the current learning rate and advance the scheduler by one step.

        Record the selected parameter group's learning rate under ``metric_name``
        in ``self.trainer.storage`` with ``smoothing_hint=False``, then call
        ``self.scheduler.step()``.
        """
        lr = self._optimizer.param_groups[self._best_param_group_id]["lr"]
        self.trainer.storage.put_scalar(self.metric_name, lr, smoothing_hint=False)
        self.scheduler.step()

    @property
    def scheduler(self):
        """
        LRScheduler or ParamScheduler: The hook's scheduler, falling back to
        ``self.trainer.lr_scheduler`` when none was configured on the hook.
        After :meth:`before_train`, a :obj:`ParamScheduler` is exposed as
        its :obj:`LRMultiplier` wrapper.
        """
        return self._scheduler or self.trainer.lr_scheduler

    def state_dict(self):
        """
        Returns:
            dict: The scheduler's state when it is an :obj:`LRScheduler`
            (including an :obj:`LRMultiplier`), otherwise an empty dict.
        """
        if isinstance(self.scheduler, LRScheduler):
            return self.scheduler.state_dict()
        return {}

    def load_state_dict(self, state_dict):
        """
        Restore the scheduler state from a checkpoint.

        Args:
            state_dict (dict): State produced by :meth:`state_dict`. Ignored
                when the scheduler is not an :obj:`LRScheduler`. A
                :obj:`ParamScheduler` can receive state only after it has
                been wrapped into an :obj:`LRMultiplier`.
        """
        if isinstance(self.scheduler, LRScheduler):
            logger = logging.getLogger(__name__)
            logger.info("Loading scheduler from state_dict ...")
            self.scheduler.load_state_dict(state_dict)
