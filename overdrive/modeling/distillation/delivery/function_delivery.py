from types import ModuleType
from types import TracebackType
from typing import Any

from ..recorder.function_recorder import _resolve_callable
from .base import Delivery

__all__ = ["FunctionOutputsDelivery"]


class FunctionOutputsDelivery(Delivery):
    """
    Replay outputs at the function's fully qualified call-site path.
    """

    _method = False

    def __init__(self, func_path: str, max_keep_data: int = 1):
        super().__init__(max_keep_data)

        self.func_path = func_path

    def __enter__(self) -> "FunctionOutputsDelivery":
        owner, name, original = _resolve_callable(self.func_path, self._method)
        self._patch: tuple[ModuleType | type, str, bool, Any] = owner, name, name in vars(owner), vars(owner).get(name)
        setattr(owner, name, self.deliver_wrapper(original))
        return self

    def __exit__(self, *exc: type[BaseException] | BaseException | TracebackType | None):
        owner, name, owned, original = self._patch
        if owned:
            setattr(owner, name, original)
        else:
            delattr(owner, name)
        del self._patch
