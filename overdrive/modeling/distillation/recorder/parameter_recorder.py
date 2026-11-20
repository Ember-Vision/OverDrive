import torch.nn as nn

from .base import Recorder

__all__ = ["ParameterRecorder"]


class ParameterRecorder(Recorder):
    """
    Keep a live reference to a named model parameter.
    """

    def prepare_from_model(self, model: nn.Module | None = None):
        if model is None:
            raise ValueError("Parameter recording requires a model")

        self.data_buffer[:] = [model.get_parameter(self.source)]

    def reset_data_buffer(self):
        pass
