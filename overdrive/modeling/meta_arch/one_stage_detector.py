import torch

from overdrive.modeling.backbone import Backbone
from overdrive.modeling.dense_head import DenseHead
from overdrive.modeling.neck import Neck
from overdrive.modeling.postprocessing import detector_postprocess
from .base_detector import Detector

__all__ = ["OneStageDetector"]


class OneStageDetector(Detector):
    def __init__(
        self,
        *,
        backbone: Backbone,
        neck: Neck | None = None,
        box_head: DenseHead,
        pixel_mean: list[float],
        pixel_std: list[float],
    ):
        super().__init__()

        if not isinstance(backbone, Backbone):
            raise TypeError(f"backbone must be an instance of 'Backbone', got {type(backbone).__name__} instead.")

        if neck is not None and not isinstance(neck, Neck):
            raise TypeError(f"neck must be an instance of 'Neck', got {type(neck).__name__} instead.")

        if not isinstance(box_head, DenseHead):
            raise TypeError(f"box_head must be an instance of 'DenseHead', got {type(box_head).__name__} instead.")

        self.backbone = backbone
        self.neck = neck
        self.box_head = box_head

        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)

    def forward(self, batched_inputs: list[dict[str, torch.Tensor]]):
        images = self.preprocess_image(batched_inputs)

        features = self.backbone(images.tensor)
        if self.with_neck:
            features = self.neck(features)
        out = self.box_head(features)

        if self.training:
            if "instances" not in batched_inputs[0]:
                raise ValueError("Instance annotations are missing in training!")

            gt_instances = [x["instances"].to(self.device) for x in batched_inputs]

            losses = self.box_head.loss(*out, gt_instances)
            return losses
        else:
            results = self.box_head.inference(*out, images.image_sizes)

            processed_results = []
            for results_per_image, input_per_image, image_size in zip(results, batched_inputs, images.image_sizes, strict=True):
                height = input_per_image.get("height", image_size[0])
                width = input_per_image.get("width", image_size[1])
                transforms = input_per_image.get("transforms", None)
                r = detector_postprocess(results_per_image, height, width, transforms=transforms)
                processed_results.append({"instances": r})
            return processed_results

    def export_onnx(self, tensors):
        tensors = self.backbone(tensors)
        if self.with_neck:
            tensors = self.neck(tensors)
        tensors = self.box_head(tensors)
        return tensors
