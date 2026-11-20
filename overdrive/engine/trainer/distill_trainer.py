import logging

from overdrive.checkpoint import Checkpointer
from overdrive.utils.ema import unwrap_model
from .defaults import DefaultTrainer

__all__ = ["DistillTrainer"]

logger = logging.getLogger(__name__)


class DistillTrainer(DefaultTrainer):
    """
    Default training with separate student/teacher checkpoint initialization.

    Model construction and updates follow DefaultTrainer. A checkpoint mapping
    initializes submodels; a string initializes the complete distillation model.
    Mappings must contain student and teacher paths; extra fields are ignored.
    Resuming an existing checkpoint always takes precedence over initialization.
    """

    def resume_or_load(self, resume: bool = True):
        self.load_model_weights(
            self.model,
            self.checkpointer,
            self.cfg.train.init_checkpoint,
            resume=resume,
            restore_training_state=True,
        )

    @staticmethod
    def load_model_weights(model, checkpointer, init_checkpoint, *, resume=False, restore_training_state=False):
        """Shared training/evaluation loader; evaluation restores only weights."""
        if resume and checkpointer.has_checkpoint():
            return checkpointer.load(
                checkpointer.get_checkpoint_file(),
                checkpointables=None if restore_training_state else [],
            )

        if isinstance(init_checkpoint, str):
            if not init_checkpoint:
                logger.warning("Teacher has not been initialized from a checkpoint.")
            return checkpointer.load(init_checkpoint, checkpointables=[])

        model = unwrap_model(model)
        for name in ("student", "teacher"):
            Checkpointer(getattr(model, name)).load(init_checkpoint[name], checkpointables=[])
        return {}
