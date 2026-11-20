from abc import ABC
from abc import abstractmethod
from collections import deque
from collections.abc import Callable
from functools import wraps
from types import TracebackType
from typing import Any

__all__ = ["Delivery"]


class Delivery(ABC):
    """
    Bounded FIFO storage shared by recording and replay contexts.
    """

    def __init__(self, max_keep_data: int = 1):
        self.max_keep_data = max_keep_data
        self.data_queue: deque[Any] = deque(maxlen=max_keep_data)
        self._override_data = False

    @property
    def override_data(self) -> bool:
        return self._override_data

    @override_data.setter
    def override_data(self, value: bool):
        self._override_data = value

    def deliver_wrapper(self, origin: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(origin)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if self.override_data:
                if not self.data_queue:
                    raise RuntimeError("Delivery queue is empty")
                return self.data_queue.popleft()
            if len(self.data_queue) == self.max_keep_data:
                raise RuntimeError("Delivery queue is full")
            result = origin(*args, **kwargs)
            self.data_queue.append(result)
            return result

        return wrapped

    @abstractmethod
    def __enter__(self) -> "Delivery":
        """
        Install the output wrapper.
        """
        raise NotImplementedError

    @abstractmethod
    def __exit__(self, *exc: type[BaseException] | BaseException | TracebackType | None):
        """
        Restore the original callable.
        """
        raise NotImplementedError
