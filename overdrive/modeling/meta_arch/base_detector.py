from abc import ABC
from abc import abstractmethod

import torch
import torch.nn as nn

from overdrive.structures import ImageList

__all__ = ["Detector"]


class Detector(nn.Module, ABC):
    def __init__(self):
        super().__init__()

    @property
    def with_neck(self) -> bool:
        return hasattr(self, "neck") and self.neck is not None

    @property
    def with_box(self) -> bool:
        return (hasattr(self, "box_head") and self.box_head is not None) or (hasattr(self, "roi_head") and self.roi_head.with_box)

    @property
    def with_mask(self) -> bool:
        return (hasattr(self, "mask_head") and self.mask_head is not None) or (hasattr(self, "roi_head") and self.roi_head.with_mask)

    @property
    def with_keypoint(self) -> bool:
        return (hasattr(self, "keypoint_head") and self.keypoint_head is not None) or (hasattr(self, "roi_head") and self.roi_head.with_keypoint)

    @property
    def device(self) -> torch.device:
        return self.pixel_mean.device

    @abstractmethod
    def forward(self, batched_inputs: list[dict[str, torch.Tensor]]):
        raise NotImplementedError

    def preprocess_image(self, batched_inputs: list[dict[str, torch.Tensor]]):
        """
        Normalize, pad and batch the input images.
        """
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        padding_constraints = self.backbone.padding_constraints
        if self.with_neck:
            padding_constraints.update(self.neck.padding_constraints)
        images = ImageList.from_tensors(images, padding_constraints)
        return images

    def export_onnx(self, tensors):
        raise NotImplementedError
