import math

import torch
import torch.nn as nn

from overdrive.layers import Conv2d
from overdrive.layers import Scale
from overdrive.layers import ShapeSpec
from overdrive.layers import batched_nms
from overdrive.layers import cat
from overdrive.layers import permute_to_N_HWA_K
from overdrive.layers import weight_init
from overdrive.modeling.anchor_generator import AnchorGenerator
from overdrive.modeling.box_coder import BoxCoder
from overdrive.modeling.matcher import Matcher
from overdrive.structures import Boxes
from overdrive.structures import Instances
from overdrive.structures import matched_pairwise_iou
from overdrive.utils.comm import reduce_mean
from .base import DenseHead

__all__ = ["GFLHead"]


class Integral(nn.Module):
    """
    Convert four discrete distance distributions to their expectations.
    """

    def __init__(self, reg_max: int = 16):
        super().__init__()

        self.reg_max = reg_max
        self.register_buffer("project", torch.arange(reg_max + 1, dtype=torch.float32))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        probabilities = inputs.reshape(-1, self.reg_max + 1).softmax(dim=-1)
        return (probabilities * self.project.to(probabilities)).sum(dim=-1).reshape(-1, 4)


class GFLHead(DenseHead):
    """
    support GFLHead proposed in GFL (https://arxiv.org/abs/2006.04388).
    """

    def __init__(
        self,
        input_shape: dict[str, ShapeSpec],
        in_features: list[str],
        *,
        num_classes: int,
        conv_dims: list[int],
        norm: str | dict = "GN",
        activation: str | dict = "ReLU",
        anchor_generator: AnchorGenerator,
        box_coder: BoxCoder,
        matcher: Matcher,
        loss_cls: nn.Module,
        loss_reg: nn.Module,
        loss_dfl: nn.Module,
        reg_max: int = 16,
        test_score_threshold: float = 0.05,
        test_topk_candidates: int = 1000,
        nms_cfg: dict | None = {
            "nms_threshold": 0.6,
            "class_agnostic": False,
        },
        max_detections_per_image: int = 100,
        prior_prob: float = 0.01,
    ):
        """
        Args:
            input_shape: Shapes of the input FPN features.
            in_features: Feature names in the anchor generator's level order.
            num_classes: Number of foreground classes.
            conv_dims: Output channels of each convolution in the shared towers.
            norm: Normalization of the tower convolutions.
            activation: Activation of the tower convolutions.
            anchor_generator: One anchor per spatial location on each level.
            box_coder: Coder for stride-normalized distances from anchor centers.
            matcher: label the anchors by matching them with ground truth.
            loss_cls: QualityFocalLoss with reduction="sum".
            loss_reg: GIoULoss with reduction="none".
            loss_dfl: DistributionFocalLoss with reduction="none".
            reg_max: Largest bin of each discrete distance distribution.
            test_score_threshold: Minimum sigmoid score retained at inference.
            test_topk_candidates: Maximum candidate/class pairs per level.
            nms_cfg: NMS options. Defaults to nms_threshold=0.6 and class_agnostic=False.
            max_detections_per_image: Maximum detections after NMS.
            prior_prob: Foreground probability used to initialize classifier bias.
        """
        super().__init__()

        if any(count != 1 for count in anchor_generator.num_anchors):
            raise ValueError("GFLHead requires one anchor per spatial location")

        self.in_features = in_features
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.anchor_generator = anchor_generator
        self.strides = anchor_generator.strides
        self.box_coder = box_coder
        self.matcher = matcher
        self.loss_cls = loss_cls
        self.loss_reg = loss_reg
        self.loss_dfl = loss_dfl
        self.test_score_threshold = test_score_threshold
        self.test_topk_candidates = test_topk_candidates
        self.nms_cfg = nms_cfg
        self.max_detections_per_image = max_detections_per_image

        cls_subnet = []
        bbox_subnet = []
        channels = input_shape[in_features[0]].channels
        for in_dim, out_dim in zip([channels] + list(conv_dims[:-1]), conv_dims, strict=True):
            cls_subnet.append(Conv2d(in_dim, out_dim, 3, bias=not bool(norm), norm=norm, activation=activation))
            bbox_subnet.append(Conv2d(in_dim, out_dim, 3, bias=not bool(norm), norm=norm, activation=activation))
        self.cls_subnet = nn.Sequential(*cls_subnet)
        self.bbox_subnet = nn.Sequential(*bbox_subnet)
        self.cls_score = Conv2d(conv_dims[-1], num_classes, 3)
        self.bbox_pred = Conv2d(conv_dims[-1], 4 * (reg_max + 1), 3)
        self.scales = nn.ModuleList([Scale(1.0) for _ in self.strides])
        self.integral = Integral(reg_max)

        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                weight_init.normal_fill(layer, mean=0, std=0.01)

        weight_init.bias_fill(self.cls_score, -math.log((1 - prior_prob) / prior_prob))

    def forward(self, features: dict[str, torch.Tensor]):
        """
        Return per-level class logits and FP32 distance-distribution logits.
        """
        cls_scores = []
        bbox_preds = []
        for name, scale in zip(self.in_features, self.scales, strict=True):
            cls_scores.append(self.cls_score(self.cls_subnet(features[name])))
            bbox_preds.append(scale(self.bbox_pred(self.bbox_subnet(features[name]))).float())
        return cls_scores, bbox_preds

    @torch.no_grad()
    def get_ground_truth(self, anchors: list[Boxes], gt_instances: list[Instances]):
        """
        Match all anchors, including batch padding locations, without sampling.
        """
        num_level_boxes = [len(level_anchors) for level_anchors in anchors]
        anchors = Boxes.cat(anchors)
        labels = []
        target_boxes = []
        for gt_per_image in gt_instances:
            matches, match_labels = self.matcher.match(anchors, gt_per_image.gt_boxes, num_level_boxes)
            classes = matches.new_full(matches.shape, self.num_classes)
            boxes = anchors.tensor.new_zeros((len(anchors), 4))
            positive = match_labels == 1
            classes[positive] = gt_per_image.gt_classes[matches[positive]]
            boxes[positive] = gt_per_image.gt_boxes.tensor[matches[positive]]
            classes[match_labels < 0] = -1
            labels.append(classes)
            target_boxes.append(boxes)
        return torch.stack(labels), torch.stack(target_boxes)

    def loss(self, cls_scores, bbox_preds, gt_instances):
        anchors = self.anchor_generator(cls_scores)
        labels, target_boxes = self.get_ground_truth(anchors, gt_instances)
        batch_size = len(gt_instances)
        centers = Boxes.cat(anchors).get_centers()
        strides = torch.cat([centers.new_full((len(boxes), 1), stride) for boxes, stride in zip(anchors, self.strides, strict=True)])
        centers = centers.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, 2)
        strides = strides.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, 1)

        cls_scores = torch.cat([permute_to_N_HWA_K(score, self.num_classes) for score in cls_scores], dim=1).reshape(-1, self.num_classes).float()
        bbox_preds = torch.cat([permute_to_N_HWA_K(pred, 4 * (self.reg_max + 1)) for pred in bbox_preds], dim=1).reshape(-1, 4 * (self.reg_max + 1)).float()
        positive = (labels >= 0) & (labels < self.num_classes)
        num_pos = reduce_mean(positive.sum(dim=1).clamp(min=1).sum().float())
        positive = positive.flatten()
        labels = labels.flatten()
        target_boxes = target_boxes.reshape(-1, 4)
        quality = cls_scores.new_zeros(labels.shape)
        weights = cls_scores.detach().sigmoid().amax(dim=1)[positive]
        # All ranks must participate even when there are no local positives.
        weight_sum = reduce_mean(weights.sum()).clamp(min=1)
        pos_bbox_preds = bbox_preds[positive]

        if positive.any():
            pos_centers = centers[positive] / strides[positive]
            pos_targets = target_boxes[positive] / strides[positive]
            unit_strides = torch.ones_like(pos_centers)
            decoded_boxes = self.box_coder.apply_deltas(self.integral(pos_bbox_preds), pos_centers, unit_strides)
            quality[positive] = matched_pairwise_iou(Boxes(decoded_boxes.detach()), Boxes(pos_targets))
            distance_targets = self.box_coder.get_deltas(pos_centers, pos_targets, unit_strides).clamp(min=0, max=self.reg_max - 0.1)

            loss_reg = (self.loss_reg(decoded_boxes, pos_targets) * weights).sum() / weight_sum
            loss_dfl = self.loss_dfl(pos_bbox_preds.reshape(-1, self.reg_max + 1), distance_targets.flatten())
            loss_dfl = (loss_dfl.reshape(-1, 4) * weights[:, None]).sum() / (4 * weight_sum)
        else:
            loss_reg = pos_bbox_preds.sum()
            loss_dfl = pos_bbox_preds.sum()

        valid = labels >= 0
        loss_cls = self.loss_cls(cls_scores[valid], labels[valid], quality[valid]) / num_pos
        return {
            "loss_cls": loss_cls,
            "loss_reg": loss_reg,
            "loss_dfl": loss_dfl,
        }

    def inference(self, cls_scores, bbox_preds, image_sizes):
        anchors = self.anchor_generator(cls_scores)

        cls_scores = [permute_to_N_HWA_K(score, self.num_classes) for score in cls_scores]
        bbox_preds = [permute_to_N_HWA_K(pred, 4 * (self.reg_max + 1)) for pred in bbox_preds]

        results = []

        for image_idx, image_size in enumerate(image_sizes):
            cls_scores_per_image = [score[image_idx] for score in cls_scores]
            bbox_preds_per_image = [pred[image_idx] for pred in bbox_preds]
            results_per_image = self.inference_single_image(anchors, cls_scores_per_image, bbox_preds_per_image, image_size)
            results.append(results_per_image)
        return results

    def inference_single_image(self, anchors, cls_scores, bbox_preds, image_size):
        boxes_all = []
        scores_all = []
        class_idxs_all = []
        for boxes, scores, distributions, stride in zip(anchors, cls_scores, bbox_preds, self.strides, strict=True):
            scores = scores.sigmoid().flatten()
            indices = (scores > self.test_score_threshold).nonzero(as_tuple=True)[0]
            scores, order = scores[indices].sort(descending=True)
            indices = indices[order[: self.test_topk_candidates]]
            scores = scores[: self.test_topk_candidates]
            anchor_indices = indices // self.num_classes
            centers = boxes[anchor_indices].get_centers()
            distances = self.integral(distributions[anchor_indices].float())
            decoded_boxes = Boxes(self.box_coder.apply_deltas(distances, centers, torch.full_like(centers, stride)))
            decoded_boxes.clip(image_size)
            boxes_all.append(decoded_boxes.tensor)
            scores_all.append(scores)
            class_idxs_all.append(indices % self.num_classes)

        boxes_all, scores_all, class_idxs_all = [cat(x) for x in [boxes_all, scores_all, class_idxs_all]]

        keep = batched_nms(boxes_all, scores_all, class_idxs_all, self.nms_cfg)
        keep = keep[: self.max_detections_per_image]

        result = Instances(image_size)
        result.pred_boxes = Boxes(boxes_all[keep])
        result.scores = scores_all[keep]
        result.pred_classes = class_idxs_all[keep]
        return result
