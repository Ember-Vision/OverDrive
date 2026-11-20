from .two_stage_detector import TwoStageDetector

__all__ = ["FasterRCNN"]


class FasterRCNN(TwoStageDetector):
    """
    support Faster R-CNN (https://arxiv.org/abs/1506.01497).
    """
