from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from .recorder_manager import RecorderManager

__all__ = ["RecordRef"]


def _map_tree(value, transform):
    if isinstance(value, Mapping):
        return {key: _map_tree(item, transform) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_map_tree(item, transform) for item in value)
    if isinstance(value, list):
        return [_map_tree(item, transform) for item in value]

    return transform(value)


class RecordRef(nn.Module):
    """
    Read a model observation and optionally transform it with a connector.

    Detaching happens after record selection and before the connector, so the
    connector remains trainable even when its model observation is detached.
    """

    def __init__(
        self,
        model: str,
        recorder: str,
        record_idx: int = 0,
        data_idx: int | str | None = None,
        connector: nn.Module | list[nn.Module] | tuple[nn.Module, ...] | None = None,
        connector_idx: int | str | None = None,
    ):
        super().__init__()

        self.model = model
        self.recorder = recorder
        self.record_idx = record_idx
        self.data_idx = data_idx
        self.connector_idx = connector_idx
        self.connector = nn.Sequential(*connector) if isinstance(connector, (list, tuple)) else connector

    def forward(self, recorders: Mapping[str, RecorderManager], detach: bool = False) -> Any:
        recorder = recorders[self.model].get_recorder(self.recorder)
        value = recorder.get_record_data(self.record_idx, self.data_idx)

        if detach:
            value = _map_tree(value, lambda item: item.detach() if isinstance(item, torch.Tensor) else item)

        if self.connector is not None:
            value = self.connector(value)
        if self.connector_idx is not None:
            value = value[self.connector_idx]

        return value
