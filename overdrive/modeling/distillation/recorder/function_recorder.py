from collections.abc import Callable
from functools import wraps
from importlib import import_module
from inspect import signature
from types import ModuleType
from types import TracebackType
from typing import Any

import torch.nn as nn

from .base import Recorder

__all__ = [
    "FunctionInputsRecorder",
    "FunctionOutputsRecorder",
]


def _resolve_callable(path: str, method: bool = False) -> tuple[ModuleType | type, str, Callable[..., Any]]:
    parts = path.rsplit(".", 2 if method else 1)
    if len(parts) != (3 if method else 2):
        raise ValueError(f"Expected a fully qualified callable path, got {path!r}")

    owner = import_module(parts[0])
    if method:
        owner = getattr(owner, parts[1])
        if not isinstance(owner, type):
            raise TypeError(f"Expected a class in {path!r}")

    name = parts[-1]
    original = getattr(owner, name)
    if not callable(original):
        raise TypeError(f"{path!r} is not callable")

    return owner, name, original


class FunctionOutputsRecorder(Recorder):
    """
    Observe a function at its fully qualified call-site attribute path.
    """

    _method = False
    _inputs = False

    def __init__(self, source: str, *, clone: bool = True):
        super().__init__(source, clone=clone)

        if not isinstance(source, str):
            raise TypeError("source must be a string")

        if len(source.split(".")) <= (2 if self._method else 1):
            raise ValueError("Expected a fully qualified callable path")

    def prepare_from_model(self, model: nn.Module | None = None):
        pass

    def __enter__(self) -> "FunctionOutputsRecorder":
        super().__enter__()
        try:
            owner, name, original = _resolve_callable(self.source, self._method)
            params = signature(original).parameters if self._inputs else ()

            @wraps(original)
            def wrapped(*args, **kwargs):
                if self._inputs:
                    record = list(args[1:] if self._method else args)
                    record.extend(kwargs[key] for key in params if key in kwargs)
                    self._append_record(record)
                result = original(*args, **kwargs)
                if not self._inputs:
                    self._append_record(result)
                return result

            self._patch: tuple[ModuleType | type, str, bool, Any] = owner, name, name in vars(owner), vars(owner).get(name)
            setattr(owner, name, wrapped)
        except Exception:
            self._recording = False
            raise
        return self

    def __exit__(self, *exc: type[BaseException] | BaseException | TracebackType | None):
        owner, name, owned, original = self._patch
        if owned:
            setattr(owner, name, original)
        else:
            delattr(owner, name)
        del self._patch

        super().__exit__(*exc)


class FunctionInputsRecorder(FunctionOutputsRecorder):
    """
    Observe supplied inputs in signature order; omitted defaults are excluded.
    """

    _inputs = True
