import logging

from overdrive.utils.events import EventStorage
from .base import Loop

__all__ = ["IterationLoop"]


class IterationLoop(Loop):
    mode: str = "iteration"

    def __init__(self, max_iter: int):
        self.max_iter = max_iter
        self.start_iter: int = 0
        self.iter: int = 0

    def run(self, trainer):
        logger = logging.getLogger(__name__)
        logger.info(f"Starting training from iteration {self.start_iter + 1}")

        with EventStorage(self.start_iter) as storage:
            trainer.storage = storage
            try:
                self.iter = self.start_iter
                trainer.before_train()
                for self.iter in range(self.start_iter, self.max_iter):
                    trainer.before_step()
                    trainer.run_step()
                    trainer.after_step()
                    trainer.storage.step()
                self.iter += 1
            except Exception:
                logger.exception("Exception during training:")
                raise
            finally:
                trainer.after_train()

    def state_dict(self) -> dict:
        return {"iteration": self.iter}

    def load_state_dict(self, state_dict: dict):
        self.iter = state_dict.get("iteration", 0)
        self.start_iter = self.iter + 1
