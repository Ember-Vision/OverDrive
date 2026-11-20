from .function_recorder import FunctionOutputsRecorder

__all__ = [
    "MethodInputsRecorder",
    "MethodOutputsRecorder",
]


class MethodOutputsRecorder(FunctionOutputsRecorder):
    """
    Observe instance-method outputs at a module.Class.method path.
    """

    _method = True


class MethodInputsRecorder(MethodOutputsRecorder):
    """
    Observe supplied instance-method inputs, excluding the receiver.
    """

    _inputs = True
