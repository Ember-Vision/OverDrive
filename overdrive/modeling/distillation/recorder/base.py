from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from collections.abc import Mapping
from types import TracebackType
from typing import Any

import torch
import torch.nn as nn

__all__ = ["Recorder"]


def _clone_record(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, Mapping):
        return {key: _clone_record(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_clone_record(item) for item in value)
    if isinstance(value, list):
        return [_clone_record(item) for item in value]
    return value


class Recorder(ABC):
    """
    Record values from ``source`` while inside a context, without detaching them.

    Tensor leaves are cloned by default to preserve their values before later
    in-place operations. Set clone=False to retain references instead.
    ParameterRecorder keeps live parameter references regardless of this option.
    """

    def __init__(self, source: str, *, clone: bool = True):
        self.source: str = source
        self.clone = clone
        self.data_buffer: list[Any] = []
        self._initialized: bool = False
        self._recording = False
        self._on_record: Callable[[], None] | None = None

    @property
    def recording(self) -> bool:
        return self._recording

    @abstractmethod
    def prepare_from_model(self, model: nn.Module | None = None):
        """
        Resolve the source against an optional model.
        """
        raise NotImplementedError

    def initialize(self, model: nn.Module | None = None):
        self.prepare_from_model(model)
        self._initialized = True

    def _append_record(self, value: Any):
        self.data_buffer.append(_clone_record(value) if self.clone else value)
        if self._on_record is not None:
            self._on_record()

    def reset_data_buffer(self):
        self.data_buffer.clear()

    def get_record_data(self, record_idx: int = 0, data_idx: int | str | None = None) -> Any:
        """
        Select a sequence index or mapping key, or return the whole record.

        Mapping keys are used literally, including integer keys. Selection is
        single-level and preserves the recorded object and its gradients.
        """
        record = self.data_buffer[record_idx]
        if data_idx is None:
            return record
        if not isinstance(data_idx, (int, str)):
            raise TypeError("data_idx must be an integer index or an integer/string mapping key")
        if isinstance(record, (list, tuple)):
            if not isinstance(data_idx, int):
                raise TypeError("data_idx must be an integer for a list or tuple record")
        elif not isinstance(record, Mapping):
            raise TypeError("data_idx requires a list, tuple or Mapping record")

        return record[data_idx]

    def __enter__(self) -> "Recorder":
        if not self._initialized:
            raise RuntimeError("Initialize the recorder before entering its context")

        self.reset_data_buffer()
        self._recording = True
        return self

    def __exit__(self, *exc: type[BaseException] | BaseException | TracebackType | None):
        self._recording = False
