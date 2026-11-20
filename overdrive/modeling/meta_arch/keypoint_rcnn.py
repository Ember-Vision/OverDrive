from .two_stage_detector import TwoStageDetector

__all__ = ["KeypointRCNN"]


class KeypointRCNN(TwoStageDetector):
    """
    support Keypoint R-CNN (https://arxiv.org/abs/1703.06870).
    """
