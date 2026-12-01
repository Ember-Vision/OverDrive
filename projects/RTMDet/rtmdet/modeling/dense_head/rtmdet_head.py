import math

import torch
import torch.nn as nn
from overdrive.layers import Conv2d
from overdrive.layers import ShapeSpec
from overdrive.layers import batched_nms
from overdrive.layers import permute_to_N_HWA_K
from overdrive.layers import weight_init
from overdrive.modeling.anchor_generator import PointGenerator
from overdrive.modeling.box_coder import BoxCoder
from overdrive.modeling.dense_head import DenseHead
from overdrive.modeling.matcher import Matcher
from overdrive.structures import Boxes
from overdrive.structures import Instances
from overdrive.utils.comm import reduce_mean

__all__ = ["RTMDetHead"]


def _aligned_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Elementwise FP32 IoU with pairwise_iou's zero-intersection behavior."""
    area1 = (boxes1[..., 2] - boxes1[..., 0]) * (boxes1[..., 3] - boxes1[..., 1])
    area2 = (boxes2[..., 2] - boxes2[..., 0]) * (boxes2[..., 3] - boxes2[..., 1])
    wh = (torch.min(boxes1[..., 2:], boxes2[..., 2:]) - torch.max(boxes1[..., :2], boxes2[..., :2])).clamp(min=0)
    inter = wh.prod(dim=-1)
    return torch.where(inter > 0, inter / (area1 + area2 - inter), torch.zeros_like(inter))


class RTMDetHead(DenseHead):
    """
    RTMDet detection head with shared convolutions and per-level normalization.
    """

    def __init__(
        self,
        input_shape: dict[str, ShapeSpec],
        in_features: list[str],
        *,
        num_classes: int,
        conv_dims: list[int],
        norm: str | dict = "BN",
        activation: str | dict = "SiLU",
        point_generator: PointGenerator,
        box_coder: BoxCoder,
        matcher: Matcher,
        loss_cls: nn.Module,
        loss_reg: nn.Module,
        share_conv: bool = True,
        pred_kernel_size: int = 1,
        test_score_threshold: float = 0.001,
        test_topk_candidates: int = 30000,
        nms_cfg: dict | None = {
            "nms_threshold": 0.65,
            "class_agnostic": False,
        },
        max_detections_per_image: int = 300,
        prior_prob: float = 0.01,
    ):
        """
        Args:
            input_shape: Shapes of the input pyramid features.
            in_features: Feature names in increasing stride order.
            num_classes: Number of foreground classes.
            conv_dims: Output channels of each convolution in the towers.
            norm: Normalization of the tower convolutions.
            activation: Activation of the tower convolutions.
            point_generator: PointGenerator configured with offset=0 for RTMDet.
            box_coder: DistancePointBoxCoder for stride-normalized LTRB distances.
            matcher: DynamicSoftLabelMatcher for single-image assignment.
            loss_cls: QualityFocalLoss with reduction="sum".
            loss_reg: GIoULoss with reduction="none"; the reference uses
                loss_weight=2.0 and eps=1e-6.
            share_conv: Share tower convolutions across levels, keeping each
                level's normalization and final prediction layers independent.
            pred_kernel_size: Kernel size of the final prediction convolutions.
            test_score_threshold: Minimum sigmoid score retained at inference.
            test_topk_candidates: Maximum candidate/class pairs across all levels.
            nms_cfg: NMS options. Defaults to nms_threshold=0.65 and class_agnostic=False.
            max_detections_per_image: Maximum detections after NMS.
            prior_prob: Foreground probability used to initialize classifier bias.
        """
        super().__init__()

        self.in_features = in_features
        self.strides = point_generator.strides
        self.num_classes = num_classes
        self.point_generator = point_generator
        self.box_coder = box_coder
        self.matcher = matcher
        self.loss_cls = loss_cls
        self.loss_reg = loss_reg
        self.test_score_threshold = test_score_threshold
        self.test_topk_candidates = test_topk_candidates
        self.nms_cfg = nms_cfg
        self.max_detections_per_image = max_detections_per_image

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.rtm_cls = nn.ModuleList()
        self.rtm_reg = nn.ModuleList()
        for name in in_features:
            cls_convs = nn.ModuleList()
            reg_convs = nn.ModuleList()
            channels = input_shape[name].channels
            for out_channels in conv_dims:
                cls_convs.append(Conv2d(channels, out_channels, kernel_size=3, norm=norm, activation=activation))
                reg_convs.append(Conv2d(channels, out_channels, kernel_size=3, norm=norm, activation=activation))
                channels = out_channels
            self.cls_convs.append(cls_convs)
            self.reg_convs.append(reg_convs)
            self.rtm_cls.append(nn.Conv2d(conv_dims[-1], num_classes, kernel_size=pred_kernel_size, padding=pred_kernel_size // 2))
            self.rtm_reg.append(nn.Conv2d(conv_dims[-1], 4, kernel_size=pred_kernel_size, padding=pred_kernel_size // 2))

        if share_conv:
            for level in range(1, len(in_features)):
                for index in range(len(conv_dims)):
                    self.cls_convs[level][index].conv = self.cls_convs[0][index].conv
                    self.reg_convs[level][index].conv = self.reg_convs[0][index].conv

        for modules in [self.cls_convs, self.reg_convs, self.rtm_cls, self.rtm_reg]:
            for layer in modules.modules():
                if isinstance(layer, nn.Conv2d):
                    weight_init.normal_fill(layer, mean=0, std=0.01)
                elif isinstance(layer, Conv2d) and layer.norm is not None:
                    weight_init.constant_fill(layer.norm, 1)

        bias_value = -math.log((1 - prior_prob) / prior_prob)
        for index, layer in enumerate(self.rtm_cls):
            weight_init.normal_fill(layer, std=0.01)
            weight_init.bias_fill(layer, bias_value)
            weight_init.normal_fill(self.rtm_reg[index], std=0.01)

    def forward(self, features: dict[str, torch.Tensor]):
        """
        Return per-level classification logits and raw LTRB distance predictions.
        """
        cls_scores = []
        bbox_preds = []
        for index, name in enumerate(self.in_features):
            cls_feat = features[name]
            reg_feat = features[name]
            for layer in self.cls_convs[index]:
                cls_feat = layer(cls_feat)
            cls_scores.append(self.rtm_cls[index](cls_feat))
            for layer in self.reg_convs[index]:
                reg_feat = layer(reg_feat)
            bbox_preds.append(self.rtm_reg[index](reg_feat))
        return cls_scores, bbox_preds

    def loss(self, cls_scores, bbox_preds, gt_instances):
        points = self.point_generator(cls_scores)
        priors = torch.cat(points, dim=0)
        strides = torch.cat([level_points.new_full(level_points.shape, self.strides[index]) for index, level_points in enumerate(points)], dim=0)
        pred_logits = torch.cat([permute_to_N_HWA_K(score, self.num_classes) for score in cls_scores], dim=1)
        distances = torch.cat([permute_to_N_HWA_K(pred, 4) for pred in bbox_preds], dim=1).float()
        batch_size = pred_logits.shape[0]
        pred_boxes = self.box_coder.apply_deltas(
            distances.reshape(-1, 4),
            priors.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, 2),
            strides.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, 2),
        ).reshape(batch_size, -1, 4)
        labels, target_boxes, quality = self.get_ground_truth(pred_logits, pred_boxes, priors, strides, gt_instances)

        # Every rank participates, including ranks without local positive weights.
        avg_factor = reduce_mean(quality.sum()).clamp(min=1)
        labels = labels.flatten()
        quality = quality.flatten()
        pred_boxes = pred_boxes.reshape(-1, 4)
        target_boxes = target_boxes.reshape(-1, 4)
        loss_cls = self.loss_cls(pred_logits.reshape(-1, self.num_classes), labels, quality) / avg_factor

        # Zero-IoU matches contribute no regression loss. Excluding them also
        # keeps raw inverted predictions out of the native GIoU implementation.
        positive_weight = quality > 0
        if positive_weight.any():
            loss_reg = (self.loss_reg(pred_boxes[positive_weight], target_boxes[positive_weight]) * quality[positive_weight]).sum() / avg_factor
        else:
            loss_reg = pred_boxes.sum() * 0
        return {"loss_cls": loss_cls, "loss_reg": loss_reg}

    @torch.no_grad()
    def get_ground_truth(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        priors: torch.Tensor,
        strides: torch.Tensor,
        gt_instances: list[Instances],
    ):
        """
        Return labels (B, N), target boxes (B, N, 4) and detached IoU quality (B, N).

        All locations participate in matching. Background labels are num_classes;
        background target boxes and quality are zero.
        """
        labels = []
        target_boxes = []
        for index, gt_per_image in enumerate(gt_instances):
            boxes_per_image = Boxes(pred_boxes[index])
            matches, match_labels = self.matcher.match(
                boxes_per_image,
                pred_logits[index],
                priors,
                strides,
                gt_per_image.gt_boxes,
                gt_per_image.gt_classes,
            )
            classes = matches.new_full(matches.shape, self.num_classes)
            boxes = gt_per_image.gt_boxes.tensor.new_zeros((len(matches), 4))
            if len(gt_per_image.gt_boxes) > 0:
                positive = match_labels == 1
                # Background indices need not be valid for an injected matcher.
                matched_idxs = torch.where(positive, matches, 0)
                classes = torch.where(positive, gt_per_image.gt_classes[matched_idxs].to(classes.dtype), classes)
                boxes = torch.where(positive[:, None], gt_per_image.gt_boxes.tensor[matched_idxs], boxes)
            labels.append(classes)
            target_boxes.append(boxes)

        target_boxes = torch.stack(target_boxes)
        # Zero background boxes have zero intersection. Compute IoU before
        # casting targets: Boxes uses FP32 even when predictions are FP16.
        quality = _aligned_iou(pred_boxes.float(), target_boxes)
        return torch.stack(labels), target_boxes.to(pred_boxes.dtype), quality.to(pred_boxes.dtype)

    def inference(self, cls_scores, bbox_preds, image_sizes):
        points = self.point_generator(cls_scores)
        cls_scores = [permute_to_N_HWA_K(score, self.num_classes) for score in cls_scores]
        bbox_preds = [permute_to_N_HWA_K(pred, 4) for pred in bbox_preds]
        results = []
        for index, image_size in enumerate(image_sizes):
            results.append(self.inference_single_image(points, [score[index] for score in cls_scores], [pred[index] for pred in bbox_preds], image_size))
        return results

    def inference_single_image(self, points, cls_scores, bbox_preds, image_size):
        scores = torch.cat(cls_scores, dim=0).sigmoid().flatten()
        idxs = (scores > self.test_score_threshold).nonzero(as_tuple=True)[0]
        scores, order = scores[idxs].sort(descending=True)
        idxs = idxs[order[: self.test_topk_candidates]]
        scores = scores[: self.test_topk_candidates]
        point_idxs = idxs // self.num_classes
        class_idxs = idxs % self.num_classes

        priors = torch.cat(points, dim=0)
        strides = torch.cat([level_points.new_full(level_points.shape, self.strides[index]) for index, level_points in enumerate(points)], dim=0)
        distances = torch.cat(bbox_preds, dim=0).float()
        boxes = self.box_coder.apply_deltas(distances[point_idxs], priors[point_idxs], strides[point_idxs])
        keep = batched_nms(boxes, scores, class_idxs, self.nms_cfg)[: self.max_detections_per_image]

        result = Instances(image_size)
        result.pred_boxes = Boxes(boxes[keep])
        result.pred_boxes.clip(image_size)
        result.scores = scores[keep]
        result.pred_classes = class_idxs[keep]
        return result
