from .one_stage_detector import OneStageDetector

__all__ = ["FCOS"]


class FCOS(OneStageDetector):
    """
    support FCOS (https://arxiv.org/abs/1904.01355).
    """
