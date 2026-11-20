from .base_segmentor import BaseSegmentor

__all__ = ["DeepLabV3"]


class DeepLabV3(BaseSegmentor):
    """
    support DeepLabV3 (https://arxiv.org/abs/1706.05587).
    """
