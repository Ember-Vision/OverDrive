from overdrive.checkpoint import Checkpointer
from .base import Hook
from .priority import HookPriority

__all__ = ["CheckpointHook"]


class CheckpointHook(Hook):
    """
    Save periodic training checkpoints and final model weights.

    The trainer's loop mode determines whether the period counts iterations
    or epochs. Periodic files are named ``{file_prefix}_{step:07d}.pth`` and
    contain model weights and any registered checkpointables. Final weights
    are saved separately as ``{file_prefix}_final.pth`` at the last
    iteration or epoch, regardless of the saving period.

    Both periodic and final saves use the checkpointer's EMA-aware weight selection, include
    ``__author__="overdrive"``, and update ``last_checkpoint`` after saving.
    Retention applies only to periodic files tracked by this hook instance.
    """

    def __init__(
        self,
        checkpointer: Checkpointer,
        period: int,
        max_to_keep: int | None = None,
        file_prefix: str = "model",
        priority: HookPriority = HookPriority.LOW,
        name: str | None = None,
    ):
        """
        Initialize the checkpoint schedule and retention policy.

        Args:
            checkpointer: Checkpointer used to save model weights and
                registered training state.
            period: Positive number of iterations or epochs between periodic
                saves, as determined by the trainer's loop mode.
            max_to_keep: Maximum number of tracked periodic checkpoints to
                retain. ``None`` disables periodic checkpoint deletion.
                The final checkpoint file is excluded from this limit.
            file_prefix: Prefix for periodic and final checkpoint filenames.
            priority: Execution priority of the hook.
            name: Hook name, defaulting to the class name.

        Raises:
            ValueError: If ``max_to_keep`` is set and is not positive.
        """
        super().__init__(priority=priority, name=name)

        if max_to_keep is not None and max_to_keep <= 0:
            raise ValueError(f"Expected max_to_keep > 0, but got max_to_keep={max_to_keep}")

        self.checkpointer = checkpointer
        self.period = period
        self.max_to_keep = max_to_keep
        self.recent_checkpoints: list[str] = []
        self.file_prefix = file_prefix
        self.path_manager = self.checkpointer.path_manager

    def after_step(self):
        """
        Save due periodic checkpoints and final weights in iteration mode.
        """
        if self.trainer.loop.mode == "iteration":
            iteration = self.trainer.loop.iter
            meta = {"__author__": "overdrive"}

            if (iteration + 1) % self.period == 0:
                self.checkpointer.save(f"{self.file_prefix}_{iteration + 1:07d}", **meta)

                if self.max_to_keep is not None:
                    self.recent_checkpoints.append(self.checkpointer.get_checkpoint_file())
                    if len(self.recent_checkpoints) > self.max_to_keep:
                        file_to_delete = self.recent_checkpoints.pop(0)
                        if self.path_manager.exists(file_to_delete) and not file_to_delete.endswith(f"{self.file_prefix}_final.pth"):
                            self.path_manager.rm(file_to_delete)

            # Save final checkpoint at the last step (iter +1 not yet executed)
            if iteration + 1 == self.trainer.loop.max_iter:
                self.checkpointer.save(f"{self.file_prefix}_final", **meta)

    def after_epoch(self):
        """
        Save due periodic checkpoints and final weights at an epoch boundary.
        """
        epoch = self.trainer.loop.epoch
        meta = {"__author__": "overdrive"}

        if (epoch + 1) % self.period == 0:
            self.checkpointer.save(f"{self.file_prefix}_{epoch + 1:07d}", **meta)

            if self.max_to_keep is not None:
                self.recent_checkpoints.append(self.checkpointer.get_checkpoint_file())
                if len(self.recent_checkpoints) > self.max_to_keep:
                    file_to_delete = self.recent_checkpoints.pop(0)
                    if self.path_manager.exists(file_to_delete) and not file_to_delete.endswith(f"{self.file_prefix}_final.pth"):
                        self.path_manager.rm(file_to_delete)

        # Save final checkpoint at the last epoch (epoch +1 not yet executed)
        if epoch + 1 == self.trainer.loop.max_epoch:
            self.checkpointer.save(f"{self.file_prefix}_final", **meta)
