import torch

from overdrive.modeling.backbone import Backbone
from overdrive.modeling.dense_head import DenseHead
from overdrive.modeling.neck import Neck
from overdrive.modeling.postprocessing import detector_postprocess
from overdrive.modeling.roi_head import ROIHead
from .base_detector import Detector

__all__ = ["TwoStageDetector"]


class TwoStageDetector(Detector):
    def __init__(
        self,
        *,
        backbone: Backbone,
        neck: Neck | None = None,
        rpn_head: DenseHead,
        roi_head: ROIHead,
        pixel_mean: list[float],
        pixel_std: list[float],
    ):
        super().__init__()

        if not isinstance(backbone, Backbone):
            raise TypeError(f"backbone must be an instance of 'Backbone', got {type(backbone).__name__} instead.")

        if neck is not None and not isinstance(neck, Neck):
            raise TypeError(f"neck must be an instance of 'Neck', got {type(neck).__name__} instead.")

        if not isinstance(rpn_head, DenseHead):
            raise TypeError(f"rpn_head must be an instance of 'DenseHead', got {type(rpn_head).__name__} instead.")

        if not isinstance(roi_head, ROIHead):
            raise TypeError(f"roi_head must be an instance of 'ROIHead', got {type(roi_head).__name__} instead.")

        self.backbone = backbone
        self.neck = neck
        self.rpn_head = rpn_head
        self.roi_head = roi_head

        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)

    def forward(self, batched_inputs: list[dict[str, torch.Tensor]]):
        images = self.preprocess_image(batched_inputs)

        features = self.backbone(images.tensor)
        if self.with_neck:
            features = self.neck(features)
        rpn_predictions = self.rpn_head(features)

        if self.training:
            gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
        else:
            gt_instances = None

        proposals, rpn_losses = self.rpn_head.loss_and_inference(images, *rpn_predictions, gt_instances)
        results, roi_losses = self.roi_head(images, features, proposals, gt_instances)

        if self.training:
            losses = {}
            losses.update(rpn_losses)
            losses.update(roi_losses)
            return losses
        else:
            processed_results = []
            for results_per_image, input_per_image, image_size in zip(results, batched_inputs, images.image_sizes, strict=True):
                height = input_per_image.get("height", image_size[0])
                width = input_per_image.get("width", image_size[1])
                transforms = input_per_image.get("transforms", None)
                r = detector_postprocess(results_per_image, height, width, transforms=transforms)
                processed_results.append({"instances": r})
            return processed_results

    def export_onnx(self, tensors):
        raise NotImplementedError
