from types import TracebackType
from typing import Any

import torch.nn as nn
from torch.utils.hooks import RemovableHandle

from .base import Recorder

__all__ = [
    "ModuleInputsRecorder",
    "ModuleOutputsRecorder",
]


class ModuleOutputsRecorder(Recorder):
    """
    Observe a named module's outputs during successful forward calls.
    """

    def prepare_from_model(self, model: nn.Module | None = None):
        if model is None:
            raise ValueError("Module recording requires a model")

        self._module: nn.Module = model.get_submodule(self.source)

    def forward_hook(self, module: nn.Module, inputs: tuple[Any, ...], outputs: Any):
        self._append_record(outputs)

    def _register_hook(self):
        return self._module.register_forward_hook(self.forward_hook)

    def __enter__(self) -> "ModuleOutputsRecorder":
        super().__enter__()

        try:
            self._handle: RemovableHandle = self._register_hook()
        except Exception:
            self._recording = False
            raise
        return self

    def __exit__(self, *exc: type[BaseException] | BaseException | TracebackType | None):
        self._handle.remove()
        del self._handle

        super().__exit__(*exc)


class ModuleInputsRecorder(ModuleOutputsRecorder):
    """
    Observe positional module inputs before forward, in their tuple form.
    """

    def forward_pre_hook(self, module: nn.Module, inputs: tuple[Any, ...]):
        self._append_record(inputs)

    def _register_hook(self):
        return self._module.register_forward_pre_hook(self.forward_pre_hook)
