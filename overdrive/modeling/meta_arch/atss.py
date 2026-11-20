from .one_stage_detector import OneStageDetector

__all__ = ["ATSS"]


class ATSS(OneStageDetector):
    """
    support ATSS (https://arxiv.org/abs/1912.02424).
    """
