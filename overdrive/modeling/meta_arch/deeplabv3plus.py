from .base_segmentor import BaseSegmentor

__all__ = ["DeepLabV3Plus"]


class DeepLabV3Plus(BaseSegmentor):
    """
    support DeepLabV3Plus (https://arxiv.org/abs/1802.02611).
    """
