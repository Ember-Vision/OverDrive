import logging

from overdrive.utils.events import EventStorage
from .base import Loop

__all__ = ["EpochLoop"]


class EpochLoop(Loop):
    mode: str = "epoch"

    def __init__(self, max_epoch: int, max_step_in_epoch: int):
        self.max_epoch = max_epoch
        self.max_step_in_epoch = max_step_in_epoch
        self.start_epoch: int = 0
        self.epoch: int = 0
        self.step_in_epoch: int = 0

    def run(self, trainer):
        logger = logging.getLogger(__name__)
        logger.info(f"Starting training from epoch {self.start_epoch + 1}")

        start_step = self.start_epoch * self.max_step_in_epoch

        with EventStorage(start_step) as storage:
            trainer.storage = storage
            try:
                self.epoch = self.start_epoch
                self.step_in_epoch = 0
                trainer.before_train()
                for self.epoch in range(self.start_epoch, self.max_epoch):
                    trainer.before_epoch()
                    for self.step_in_epoch in range(self.max_step_in_epoch):
                        trainer.before_step()
                        trainer.run_step()
                        trainer.after_step()
                        trainer.storage.step()
                    trainer.after_epoch()
                self.epoch += 1
            except Exception:
                logger.exception("Exception during training:")
                raise
            finally:
                trainer.after_train()

    def state_dict(self) -> dict:
        return {"epoch": self.epoch}

    def load_state_dict(self, state_dict: dict):
        self.epoch = state_dict.get("epoch", 0)
        self.start_epoch = self.epoch + 1
