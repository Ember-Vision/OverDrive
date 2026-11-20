from collections.abc import Mapping
from contextlib import ExitStack
from types import TracebackType

from .base import Delivery

__all__ = ["DeliveryManager"]


class DeliveryManager:
    """
    Manage named delivery instances and their shared replay mode.
    """

    def __init__(self, deliveries: Mapping[str, Delivery] | None = None):
        self.deliveries: dict[str, Delivery] = dict(deliveries or {})
        self.override_data = False
        self._stack: ExitStack | None = None

    @property
    def override_data(self) -> bool:
        return self._override_data

    @override_data.setter
    def override_data(self, value: bool):
        for delivery in self.deliveries.values():
            delivery.override_data = value
        self._override_data = value

    def __enter__(self) -> "DeliveryManager":
        with ExitStack() as stack:
            for delivery in self.deliveries.values():
                stack.enter_context(delivery)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc: type[BaseException] | BaseException | TracebackType | None) -> bool | None:
        stack, self._stack = self._stack, None
        return stack.__exit__(*exc)
