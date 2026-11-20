from collections.abc import Generator
from collections.abc import Mapping
from contextlib import ExitStack
from contextlib import contextmanager
from types import TracebackType

import torch.nn as nn

from .base import Recorder

__all__ = [
    "RecorderManager",
    "RecordingComplete",
]


class RecordingComplete(BaseException):
    """
    Completion signal that model-level ``except Exception`` cannot swallow.
    """


class RecorderManager:
    """
    Manage named recorder instances with exception-safe context cleanup.
    """

    def __init__(self, recorders: Mapping[str, Recorder] | None = None):
        self.recorders: dict[str, Recorder] = dict(recorders or {})
        self._stack: ExitStack | None = None

    def get_recorder(self, recorder: str) -> Recorder:
        return self.recorders[recorder]

    def initialize(self, model: nn.Module | None = None):
        for recorder in self.recorders.values():
            recorder.initialize(model)

    @contextmanager
    def record_until(self, requirements: Mapping[str, int]) -> Generator["RecorderManager", None, None]:
        """
        Stop the enclosed forward once all requested record counts are met.

        Unreferenced observations may be incomplete. Only the internal completion
        signal is suppressed; model errors propagate after context cleanup.
        """

        def check_complete():
            if all(len(self.recorders[name].data_buffer) >= count for name, count in requirements.items()):
                raise RecordingComplete

        callbacks = {name: recorder._on_record for name, recorder in self.recorders.items()}
        try:
            for name in requirements:
                self.recorders[name]._on_record = check_complete
            try:
                with self:
                    yield self
            except RecordingComplete:
                pass
        finally:
            for name, callback in callbacks.items():
                self.recorders[name]._on_record = callback

    def __enter__(self) -> "RecorderManager":
        with ExitStack() as stack:
            for recorder in self.recorders.values():
                stack.enter_context(recorder)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc: type[BaseException] | BaseException | TracebackType | None) -> bool | None:
        stack, self._stack = self._stack, None
        return stack.__exit__(*exc)
