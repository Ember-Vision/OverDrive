from .base_segmentor import BaseSegmentor

__all__ = ["UPerNet"]


class UPerNet(BaseSegmentor):
    """
    support UPerNet (https://arxiv.org/abs/1807.10221).
    """
