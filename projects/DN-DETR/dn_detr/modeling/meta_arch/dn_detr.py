import torch
import torch.nn as nn
import torch.nn.functional as F
from overdrive.layers import inverse_sigmoid
from overdrive.modeling.backbone import Backbone
from overdrive.modeling.dense_head import DenseHead
from overdrive.modeling.meta_arch import Detector
from overdrive.modeling.neck import Neck
from overdrive.modeling.postprocessing import detector_postprocess
from overdrive.structures import BoxMode

from dn_detr.modeling.denoising import DNQueryGenerator

__all__ = ["DNDETR"]


class DNDETR(Detector):
    """
    support DN-DETR (https://arxiv.org/abs/2203.01305).
    """

    def __init__(
        self,
        *,
        backbone: Backbone,
        neck: Neck | None = None,
        position_embedding: nn.Module,
        transformer: nn.Module,
        box_head: DenseHead,
        denoising_generator: DNQueryGenerator,
        num_queries: int,
        freeze_anchor_box_center: bool = False,
        pixel_mean: list[float],
        pixel_std: list[float],
    ):
        super().__init__()

        if not isinstance(backbone, Backbone):
            raise TypeError(f"Expected backbone to be a Backbone instance, but got {type(backbone).__name__}.")

        if neck is not None and not isinstance(neck, Neck):
            raise TypeError(f"Expected neck to be a Neck instance, but got {type(neck).__name__}.")

        if not isinstance(box_head, DenseHead):
            raise TypeError(f"Expected box_head to be a DenseHead instance, but got {type(box_head).__name__}.")

        self.num_queries = num_queries
        self.backbone = backbone
        self.neck = neck
        self.position_embedding = position_embedding
        self.transformer = transformer
        self.box_head = box_head
        self.anchor_box_embed = nn.Embedding(num_queries, 4)
        self.denoising_generator = denoising_generator

        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)

        if freeze_anchor_box_center:
            self.anchor_box_embed.weight.data[:, :2].uniform_(0, 1)
            self.anchor_box_embed.weight.data[:, :2] = inverse_sigmoid(self.anchor_box_embed.weight.data[:, :2])
            self.anchor_box_embed.weight.data[:, :2].requires_grad = False

    def forward(self, batched_inputs: list[dict[str, torch.Tensor]]):
        images = self.preprocess_image(batched_inputs)

        features = self.backbone(images.tensor)
        if self.with_neck:
            features = self.neck(features)

        if len(features) != 1:
            raise ValueError(f"DN-DETR uses one feature level, got {len(features)}")

        N, _, H, W = images.tensor.size()
        image_masks = images.tensor.new_ones((N, H, W))
        for image_id, (h, w) in enumerate(images.image_sizes):
            image_masks[image_id, :h, :w] = 0

        image_masks = F.interpolate(image_masks.unsqueeze(1), size=features[self.transformer.in_features[-1]].shape[-2:], mode="nearest").to(torch.bool).squeeze(1)

        position_embedding = self.position_embedding(image_masks)

        matching_labels = self.denoising_generator.matching_label_queries(N)
        matching_boxes = self.anchor_box_embed.weight.unsqueeze(0).expand(N, -1, -1)

        if self.training:
            if "instances" not in batched_inputs[0]:
                raise KeyError("Instance annotations are missing in training!")

            gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
            gt_labels = [gt.gt_classes for gt in gt_instances]
            gt_boxes = []
            for gt in gt_instances:
                image_height, image_width = gt.image_size
                scale = gt.gt_boxes.tensor.new_tensor((image_width, image_height, image_width, image_height))
                normalized_xyxy = gt.gt_boxes.tensor / scale
                gt_boxes.append(BoxMode.convert(normalized_xyxy, BoxMode.XYXY_ABS, BoxMode.CXCYWH_ABS))

            noisy_labels, noisy_boxes, self_attn_mask, dn_metadata = self.denoising_generator(gt_labels, gt_boxes)
            input_labels = torch.cat((noisy_labels, matching_labels), dim=1)
            input_boxes = torch.cat((noisy_boxes, matching_boxes), dim=1)

            hidden_states, references = self.transformer(
                features,
                image_masks,
                input_boxes,
                position_embedding,
                target=input_labels,
                reg_branches=self.box_head.fc_reg,
                self_attn_mask=self_attn_mask,
            )
            cls_scores, bbox_preds = self.box_head(hidden_states, references)
            return self.box_head.loss(cls_scores, bbox_preds, gt_instances, dn_metadata)
        else:
            hidden_states, references = self.transformer(
                features,
                image_masks,
                matching_boxes,
                position_embedding,
                target=matching_labels,
                reg_branches=self.box_head.fc_reg,
            )
            cls_scores, bbox_preds = self.box_head(hidden_states, references)
            results = self.box_head.inference(cls_scores, bbox_preds, images.image_sizes)
            processed_results = []
            for results_per_image, input_per_image, image_size in zip(results, batched_inputs, images.image_sizes, strict=True):
                output_height = input_per_image.get("height", image_size[0])
                output_width = input_per_image.get("width", image_size[1])
                transforms = input_per_image.get("transforms", None)
                processed = detector_postprocess(results_per_image, output_height, output_width, transforms=transforms)
                processed_results.append({"instances": processed})
            return processed_results
