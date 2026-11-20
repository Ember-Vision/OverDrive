from .two_stage_detector import TwoStageDetector

__all__ = ["CascadeRCNN"]


class CascadeRCNN(TwoStageDetector):
    """
    support Cascade R-CNN (https://arxiv.org/abs/1712.00726).
    """
