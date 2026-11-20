from typing import TYPE_CHECKING

from .priority import HookPriority

if TYPE_CHECKING:
    from overdrive.engine.trainer import Trainer

__all__ = ["Hook"]


class Hook:
    trainer: "Trainer | None" = None

    def __init__(self, priority: HookPriority, name: str | None):
        self.priority = priority
        self.name = name if name else type(self).__name__

    def before_train(self):
        pass

    def before_epoch(self):
        pass

    def before_step(self):
        pass

    def after_step(self):
        pass

    def after_epoch(self):
        pass

    def after_train(self):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        pass
