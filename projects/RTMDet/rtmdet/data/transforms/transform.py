import cv2
import numpy as np
from overdrive.data.transforms import NoOpTransform
from overdrive.data.transforms import Transform

__all__ = ["HSVTransform"]


class HSVTransform(Transform):
    """
    Apply fixed additive HSV gains to a BGR image, leaving annotations intact.
    """

    def __init__(self, hsv_gains: np.ndarray):
        super().__init__()

        self.hsv_gains = hsv_gains.copy()

    def apply_image(self, image: np.ndarray) -> np.ndarray:
        image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.int16)
        image_hsv[..., 0] = (image_hsv[..., 0] + self.hsv_gains[0]) % 180
        image_hsv[..., 1] = np.clip(image_hsv[..., 1] + self.hsv_gains[1], 0, 255)
        image_hsv[..., 2] = np.clip(image_hsv[..., 2] + self.hsv_gains[2], 0, 255)
        return cv2.cvtColor(image_hsv.astype(image.dtype), cv2.COLOR_HSV2BGR)

    def apply_coords(self, coords: np.ndarray) -> np.ndarray:
        return coords

    def apply_boxes(self, boxes: np.ndarray) -> np.ndarray:
        return boxes

    def apply_masks(self, masks: list[np.ndarray | list[np.ndarray]]) -> list[np.ndarray | list[np.ndarray]]:
        return masks

    def apply_keypoints(self, keypoints: np.ndarray) -> np.ndarray:
        return keypoints

    def apply_segmentation(self, segmentation: np.ndarray) -> np.ndarray:
        return segmentation

    def inverse(self) -> Transform:
        return NoOpTransform()
