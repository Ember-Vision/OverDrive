import math

import torch
import torch.nn as nn
import torch.nn.functional as F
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

__all__ = ["YOLOv8Head"]


class YOLOv8Head(DenseHead):
    def __init__(
        self,
        input_shape: dict[str, ShapeSpec],
        in_features: list[str],
        *,
        num_classes: int,
        reg_max: int = 16,
        norm: str | dict = {"name": "BN", "eps": 0.001, "momentum": 0.03},
        activation: str | dict = "SiLU",
        point_generator: PointGenerator,
        box_coder: BoxCoder,
        matcher: Matcher,
        loss_cls: nn.Module,
        loss_reg: nn.Module,
        loss_dfl: nn.Module,
        test_score_threshold: float = 0.001,
        test_topk_candidates: int = 30000,
        test_nms_threshold: float = 0.7,
        max_detections_per_image: int = 300,
    ):
        """
        Args:
            input_shape (dict[str, ShapeSpec]): Shapes of the neck output features.
            in_features (list[str]): Feature names in increasing stride order.
            num_classes (int): Number of foreground classes.
            reg_max (int): Number of distance bins per box edge for DFL (at least two).
            norm (str or dict): Normalization of the tower convolutions.
            activation (str or dict): Activation of the tower convolutions.
            point_generator (PointGenerator): Generates grid points for each feature level.
            box_coder (BoxCoder): Encodes box regression targets and decodes predicted boxes.
            matcher (Matcher): Assigns feature points to ground-truth boxes.
            loss_cls (nn.Module): Classification loss.
            loss_reg (nn.Module): Box regression loss.
            loss_dfl (nn.Module): Distribution loss for predicted box-edge distances.
            test_score_threshold (float): Minimum class probability retained for NMS.
            test_topk_candidates (int): Limit on point/class pairs across all levels before NMS.
            test_nms_threshold (float): IoU threshold for class-aware NMS.
            max_detections_per_image (int): Maximum detections retained after NMS.
        """
        super().__init__()

        in_channels = [input_shape[name].channels for name in in_features]
        cls_channels = max(in_channels[0], min(num_classes, 100))
        reg_channels = max(16, in_channels[0] // 4, 4 * reg_max)

        self.in_features = in_features
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.test_score_threshold = test_score_threshold
        self.test_topk_candidates = test_topk_candidates
        self.test_nms_threshold = test_nms_threshold
        self.max_detections_per_image = max_detections_per_image

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        for channels in in_channels:
            cls_pred = nn.Conv2d(cls_channels, num_classes, kernel_size=1)
            reg_pred = nn.Conv2d(reg_channels, 4 * reg_max, kernel_size=1)
            self.cls_convs.append(
                nn.Sequential(
                    Conv2d(channels, cls_channels, kernel_size=3, norm=norm, activation=activation),
                    Conv2d(cls_channels, cls_channels, kernel_size=3, norm=norm, activation=activation),
                    cls_pred,
                )
            )
            self.reg_convs.append(
                nn.Sequential(
                    Conv2d(channels, reg_channels, kernel_size=3, norm=norm, activation=activation),
                    Conv2d(reg_channels, reg_channels, kernel_size=3, norm=norm, activation=activation),
                    reg_pred,
                )
            )

        self.register_buffer("distance_bins", torch.arange(reg_max, dtype=torch.float32))

        self.point_generator = point_generator
        self.strides = point_generator.strides
        self.box_coder = box_coder
        self.matcher = matcher

        self.loss_cls = loss_cls
        self.loss_reg = loss_reg
        self.loss_dfl = loss_dfl

        for cls_conv, reg_conv, stride in zip(self.cls_convs, self.reg_convs, self.strides, strict=True):
            weight_init.bias_fill(cls_conv[-1], math.log(5 / num_classes / (640 / stride) ** 2))
            weight_init.bias_fill(reg_conv[-1], 2.0)

    def forward(self, features: dict[str, torch.Tensor]):
        cls_scores = []
        bbox_preds = []

        for name, cls_conv, reg_conv in zip(self.in_features, self.cls_convs, self.reg_convs, strict=True):
            feature = features[name]
            cls_scores.append(cls_conv(feature))
            bbox_preds.append(reg_conv(feature))

        return cls_scores, bbox_preds

    def loss(self, cls_scores, bbox_preds, gt_instances):
        """
        Compute classification, box and distribution losses for the local batch.
        """
        points = self.point_generator(cls_scores)
        priors = torch.cat(points)
        strides = torch.cat([torch.full_like(level_points, stride) for level_points, stride in zip(points, self.strides, strict=True)])
        pred_logits = torch.cat([score.flatten(2) for score in cls_scores], dim=2).transpose(1, 2).contiguous()
        batch_size = pred_logits.shape[0]
        pred_distributions = torch.cat([pred.flatten(2) for pred in bbox_preds], dim=2).transpose(1, 2).contiguous()
        pred_distributions = pred_distributions.view(batch_size, -1, 4, self.reg_max)
        distances = pred_distributions.softmax(dim=-1).matmul(self.distance_bins.to(pred_distributions))
        grid_points = (priors / strides).to(distances)
        unit_strides = torch.ones_like(grid_points)
        pred_boxes = self.box_coder.apply_deltas(
            distances.reshape(-1, 4),
            grid_points.expand(batch_size, -1, -1).reshape(-1, 2),
            unit_strides.expand(batch_size, -1, -1).reshape(-1, 2),
        ).reshape(batch_size, -1, 4)

        target_boxes, target_scores, foreground = self.get_ground_truth(pred_logits, pred_boxes.detach() * strides[:, :1].to(pred_boxes), priors, gt_instances)
        weights = target_scores.sum(dim=-1)
        normalizer = target_scores.sum().clamp_min(1)
        loss_cls = self.loss_cls(pred_logits, target_scores.to(pred_logits)) / normalizer * batch_size

        # Zero-weight matches retain their foreground label but contribute no box or DFL gradient.
        image_idxs, point_idxs = (foreground & (weights > 0)).nonzero(as_tuple=True)
        pos_weights = weights[image_idxs, point_idxs]
        pos_strides = strides[point_idxs]
        pos_targets = target_boxes[image_idxs, point_idxs]
        loss_reg = self.loss_reg(pred_boxes[image_idxs, point_idxs].float(), pos_targets / pos_strides[:, :1])
        loss_reg = (loss_reg * pos_weights).sum() / normalizer * batch_size

        image_idxs, point_idxs = foreground.nonzero(as_tuple=True)
        distance_targets = self.box_coder.get_deltas(grid_points[point_idxs], target_boxes[image_idxs, point_idxs] / strides[point_idxs, :1], unit_strides[point_idxs])
        loss_dfl = self.loss_dfl(pred_distributions[image_idxs, point_idxs], distance_targets, weight=weights[image_idxs, point_idxs]) / normalizer * batch_size
        return {
            "loss_cls": loss_cls,
            "loss_reg": loss_reg,
            "loss_dfl": loss_dfl,
        }

    @torch.no_grad()
    def get_ground_truth(self, pred_logits: torch.Tensor, pred_boxes: torch.Tensor, priors: torch.Tensor, gt_instances: list[Instances]):
        """
        Return pixel-space XYXY targets, soft class targets and a foreground mask for each image.
        """
        target_boxes = torch.zeros_like(pred_boxes, dtype=torch.float32)
        target_scores = target_boxes.new_zeros(pred_logits.shape)
        scores = pred_logits.sigmoid()
        matched_gt_idxs = torch.full(pred_logits.shape[:2], -1, device=pred_logits.device, dtype=torch.long)
        gt_image_idxs = []
        candidate_gt_idxs = []
        candidate_point_idxs = []
        gt_offset = 0
        for index, gt_per_image in enumerate(gt_instances):
            gt_boxes = gt_per_image.gt_boxes
            matches, match_labels = self.matcher.match(Boxes(pred_boxes[index]), scores[index], priors, gt_boxes, gt_per_image.gt_classes)
            matched_gt_idxs[index] = torch.where(match_labels == 1, matches + gt_offset, -1)
            gt_idxs, point_idxs = self.matcher.candidate_mask(priors, gt_boxes).nonzero(as_tuple=True)
            candidate_gt_idxs.append(gt_idxs + gt_offset)
            candidate_point_idxs.append(point_idxs)
            gt_image_idxs.append(matches.new_full((len(gt_boxes),), index))
            gt_offset += len(gt_boxes)

        foreground = matched_gt_idxs >= 0
        if gt_offset == 0:
            return target_boxes, target_scores, foreground

        gt_boxes = Boxes.cat([instances.gt_boxes for instances in gt_instances])
        gt_classes = torch.cat([instances.gt_classes for instances in gt_instances]).long()
        target_boxes[foreground] = gt_boxes.tensor[matched_gt_idxs[foreground]]

        # TAL computes powers on all candidate pairs in image/GT/point order, before selecting positives.
        gt_idxs = torch.cat(candidate_gt_idxs)
        point_idxs = torch.cat(candidate_point_idxs)
        image_idxs = torch.cat(gt_image_idxs)[gt_idxs]
        overlaps = self.matcher.iou_func(gt_boxes.tensor[gt_idxs], pred_boxes[image_idxs, point_idxs].float()).clamp_min(0)
        alignment = scores[image_idxs, point_idxs, gt_classes[gt_idxs]].pow(self.matcher.alpha) * overlaps.pow(self.matcher.beta)
        selected = matched_gt_idxs[image_idxs, point_idxs] == gt_idxs
        gt_idxs, point_idxs, image_idxs = gt_idxs[selected], point_idxs[selected], image_idxs[selected]
        overlaps, alignment = overlaps[selected], alignment[selected]
        max_overlap = overlaps.new_zeros(len(gt_boxes)).scatter_reduce_(0, gt_idxs, overlaps, reduce="amax")
        max_alignment = alignment.new_zeros(len(gt_boxes)).scatter_reduce_(0, gt_idxs, alignment, reduce="amax")
        quality = alignment * max_overlap[gt_idxs] / (max_alignment[gt_idxs] + 1e-9)
        target_scores[image_idxs, point_idxs, gt_classes[gt_idxs]] = quality.to(target_scores.dtype)
        return target_boxes, target_scores, foreground

    def inference(self, cls_scores, bbox_preds, image_sizes):
        points = self.point_generator(cls_scores)
        cls_scores = [permute_to_N_HWA_K(score, self.num_classes) for score in cls_scores]
        bbox_preds = [permute_to_N_HWA_K(pred, 4 * self.reg_max) for pred in bbox_preds]
        results = []
        for index, image_size in enumerate(image_sizes):
            results.append(self.inference_single_image(points, [score[index] for score in cls_scores], [pred[index] for pred in bbox_preds], image_size))
        return results

    def inference_single_image(self, points, cls_scores, bbox_preds, image_size):
        scores = torch.cat([score.T for score in cls_scores], dim=1).contiguous().sigmoid().T
        point_idxs, class_idxs = (scores > self.test_score_threshold).nonzero(as_tuple=True)
        scores = scores[point_idxs, class_idxs]
        if scores.numel() > self.test_topk_candidates:
            order = scores.argsort(descending=True)[: self.test_topk_candidates]
            scores, point_idxs, class_idxs = scores[order], point_idxs[order], class_idxs[order]

        priors = torch.cat(points)
        strides = torch.cat([torch.full_like(level_points, stride) for level_points, stride in zip(points, self.strides, strict=True)])
        pred_distributions = torch.cat(bbox_preds, dim=0).reshape(-1, 4, self.reg_max)
        distances = pred_distributions.softmax(dim=-1).matmul(self.distance_bins.to(pred_distributions))
        grid_points = (priors / strides).to(distances)
        boxes = self.box_coder.apply_deltas(distances, grid_points, torch.ones_like(grid_points))
        # Detect emits center/size in pixels; validation converts it back to corners before NMS.
        top_left, bottom_right = boxes.chunk(2, dim=-1)
        strides = strides.to(boxes)
        centers = (top_left + bottom_right) / 2 * strides
        half_sizes = (bottom_right - top_left) * strides / 2
        boxes = torch.cat((centers - half_sizes, centers + half_sizes), dim=-1)[point_idxs]
        keep = batched_nms(boxes, scores, class_idxs, self.test_nms_threshold)[: self.max_detections_per_image]

        result = Instances(image_size)
        result.pred_boxes = Boxes(boxes[keep])
        result.pred_boxes.clip(image_size)
        result.scores = scores[keep]
        result.pred_classes = class_idxs[keep]
        return result
