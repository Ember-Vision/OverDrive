from .function_delivery import FunctionOutputsDelivery

__all__ = ["MethodOutputsDelivery"]


class MethodOutputsDelivery(FunctionOutputsDelivery):
    """
    Replay outputs of instance methods at module.Class.method paths.
    """

    _method = True

    def __init__(self, method_path: str, max_keep_data: int = 1):
        super().__init__(method_path, max_keep_data)

        self.method_path = method_path
