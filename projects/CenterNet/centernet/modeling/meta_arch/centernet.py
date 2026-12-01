from overdrive.modeling.meta_arch import OneStageDetector

__all__ = ["CenterNet"]


class CenterNet(OneStageDetector):
    """
    support CenterNet (https://arxiv.org/abs/1904.07850).
    """
