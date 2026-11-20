from .two_stage_detector import TwoStageDetector

__all__ = ["MaskRCNN"]


class MaskRCNN(TwoStageDetector):
    """
    support Mask R-CNN (https://arxiv.org/abs/1703.06870).
    """
