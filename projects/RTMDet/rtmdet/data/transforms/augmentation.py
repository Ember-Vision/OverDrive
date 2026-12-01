import numpy as np
from overdrive.data.transforms import Augmentation
from overdrive.data.transforms import Transform

from .transform import HSVTransform

__all__ = ["RandomHSV"]


class RandomHSV(Augmentation):
    """
    Sample additive HSV gains.

    Images use BGR channel order. Each HSV channel is independently enabled.
    """

    def __init__(self, hue_delta: int = 5, saturation_delta: int = 30, value_delta: int = 30):
        super().__init__()

        self.hue_delta = hue_delta
        self.saturation_delta = saturation_delta
        self.value_delta = value_delta

    def get_transform(self, image: np.ndarray) -> Transform:
        hsv_gains = np.random.uniform(-1, 1, 3) * [self.hue_delta, self.saturation_delta, self.value_delta]
        hsv_gains *= np.random.randint(0, 2, 3)
        return HSVTransform(hsv_gains.astype(np.int16))
