from .one_stage_detector import OneStageDetector

__all__ = ["AutoAssign"]


class AutoAssign(OneStageDetector):
    """
    support AutoAssign (https://arxiv.org/abs/2007.03496).
    """
