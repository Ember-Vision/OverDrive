from collections.abc import Mapping
from typing import Any

import torch.nn as nn

from .recorder import RecordRef
from .recorder import RecorderManager
from .recorder.record_ref import _map_tree

__all__ = ["Edge"]


def _iter_refs(value):
    if isinstance(value, RecordRef):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_refs(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_refs(item)


class Edge(nn.Module):
    """
    Train one student from a detached teacher observation and extra loss inputs.

    Endpoints accept RecordRef or a (model, recorder) pair. Extra keyword
    arguments are passed to loss.forward after recursively resolving RecordRef
    values. Extra observations from other models are detached before their
    connectors. All trainable components belong to student.model.
    """

    def __init__(self, *, student, teacher, loss: nn.Module, name: str | None = None, **kwargs):
        super().__init__()

        self.student = RecordRef(*student) if isinstance(student, (list, tuple)) else student
        self.teacher = RecordRef(*teacher) if isinstance(teacher, (list, tuple)) else teacher
        self.loss = loss
        self.name = name
        self.kwargs = kwargs

        self._kwargs_refs = nn.ModuleList(ref for ref in dict.fromkeys(_iter_refs(kwargs)) if ref is not self.student and ref is not self.teacher)

    def references(self):
        """
        Yield every record dependency, including nested keyword arguments.
        """
        yield self.student
        yield self.teacher
        yield from _iter_refs(self.kwargs)

    def forward(self, recorders: Mapping[str, RecorderManager]) -> Any:
        student = self.student(recorders)
        teacher = self.teacher(recorders, detach=True)

        def resolve(value):
            if isinstance(value, RecordRef):
                return value(recorders, detach=value.model != self.student.model)
            return value

        kwargs = _map_tree(self.kwargs, resolve)
        return self.loss(student, teacher, **kwargs)
