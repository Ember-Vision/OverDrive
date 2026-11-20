from .one_stage_detector import OneStageDetector

__all__ = ["GFL"]


class GFL(OneStageDetector):
    """
    support GFL (https://arxiv.org/abs/2006.04388).
    """
