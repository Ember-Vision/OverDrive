from .two_stage_detector import TwoStageDetector

__all__ = ["CascadeMaskRCNN"]


class CascadeMaskRCNN(TwoStageDetector):
    """
    support Cascade Mask R-CNN (https://arxiv.org/abs/1906.09756).
    """
