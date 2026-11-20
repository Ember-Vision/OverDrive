import math

import torch
import torch.nn as nn
import torch.nn.functional as F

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
from overdrive.utils.comm import reduce_mean
from .base import DenseHead

__all__ = ["ATSSHead"]


class ATSSHead(DenseHead):
    """
    Detection head of ATSS (https://arxiv.org/abs/1912.02424).

    Uses anchor-based delta regression with a centerness branch and adaptive
    training sample selection via ATSSMatcher.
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
        loss_centerness: nn.Module,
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
            box_coder: Coder for delta (dx, dy, dw, dh) offsets relative to full XYXY anchors.
            matcher: ATSSMatcher that adaptively labels anchors.
            loss_cls: SigmoidFocalLoss with reduction="sum".
            loss_reg: GIoULoss with reduction="none".
            loss_centerness: BCEWithLogitsLoss with reduction="sum".
            test_score_threshold: Minimum cls×centerness score retained at inference.
            test_topk_candidates: Maximum candidate/class pairs per level.
            nms_cfg: NMS options. Defaults to nms_threshold=0.6 and class_agnostic=False.
            max_detections_per_image: Maximum detections after NMS.
            prior_prob: Foreground probability used to initialize classifier bias.
        """
        super().__init__()

        self.in_features = in_features
        self.num_classes = num_classes
        self.anchor_generator = anchor_generator
        self.strides = anchor_generator.strides
        self.box_coder = box_coder
        self.matcher = matcher
        self.loss_cls = loss_cls
        self.loss_reg = loss_reg
        self.loss_centerness = loss_centerness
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
        self.bbox_pred = Conv2d(conv_dims[-1], 4, 3)
        self.centerness = Conv2d(conv_dims[-1], 1, 3)
        self.scales = nn.ModuleList([Scale(1.0) for _ in self.strides])

        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                weight_init.normal_fill(layer, mean=0, std=0.01)

        weight_init.bias_fill(self.cls_score, -math.log((1 - prior_prob) / prior_prob))

    def forward(self, features: dict[str, torch.Tensor]):
        """
        Return per-level class logits, box deltas and centerness logits.
        """
        cls_scores = []
        bbox_preds = []
        centernesses = []
        for name, scale in zip(self.in_features, self.scales, strict=True):
            cls_feat = self.cls_subnet(features[name])
            reg_feat = self.bbox_subnet(features[name])
            cls_scores.append(self.cls_score(cls_feat))
            bbox_preds.append(scale(self.bbox_pred(reg_feat)).float())
            centernesses.append(self.centerness(reg_feat))
        return cls_scores, bbox_preds, centernesses

    @torch.no_grad()
    def get_ground_truth(self, anchors: list[Boxes], gt_instances: list[Instances]):
        """
        Match all anchors to ground truth via ATSSMatcher.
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
            labels.append(classes)
            target_boxes.append(boxes)
        return torch.stack(labels), torch.stack(target_boxes)

    def loss(self, cls_scores, bbox_preds, centernesses, gt_instances):
        anchors = self.anchor_generator(cls_scores)
        labels, target_boxes = self.get_ground_truth(anchors, gt_instances)
        batch_size = len(gt_instances)

        all_anchors = Boxes.cat(anchors).tensor  # (A, 4)

        cls_scores = torch.cat([permute_to_N_HWA_K(s, self.num_classes) for s in cls_scores], dim=1)
        bbox_preds = torch.cat([permute_to_N_HWA_K(p, 4) for p in bbox_preds], dim=1).float()
        centernesses = torch.cat([permute_to_N_HWA_K(c, 1) for c in centernesses], dim=1)

        positive = (labels >= 0) & (labels < self.num_classes)
        num_pos = reduce_mean(positive.sum(dim=1).clamp(min=1).sum().float())

        # classification loss (one-hot; background targets are all-zero)
        cls_targets = F.one_hot(labels.clamp(min=0), num_classes=self.num_classes + 1)[..., : self.num_classes].float()
        valid = labels >= 0
        loss_cls = self.loss_cls(
            cls_scores[valid].reshape(-1, self.num_classes),
            cls_targets[valid].reshape(-1, self.num_classes),
        )
        if loss_cls.numel() > 1:
            loss_cls = loss_cls.sum()
        loss_cls = loss_cls / num_pos

        pos_mask = positive.flatten()
        pos_bbox_preds = bbox_preds.reshape(-1, 4)[pos_mask]
        pos_centernesses = centernesses.reshape(-1)[pos_mask]
        pos_targets = target_boxes.reshape(-1, 4)[pos_mask]

        # Align full anchors with the flattened predictions in batch-major order.
        pos_anchors = all_anchors.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, 4)[pos_mask]
        pos_centers = Boxes(pos_anchors).get_centers()

        # Centerness depends on anchor centers, but delta decoding needs full boxes.
        left = pos_centers[:, 0] - pos_targets[:, 0]
        right = pos_targets[:, 2] - pos_centers[:, 0]
        top = pos_centers[:, 1] - pos_targets[:, 1]
        bottom = pos_targets[:, 3] - pos_centers[:, 1]
        lr = torch.stack([left, right], dim=1)
        tb = torch.stack([top, bottom], dim=1)
        centerness_targets = torch.sqrt((lr.min(dim=1).values / lr.max(dim=1).values).clamp(min=0) * (tb.min(dim=1).values / tb.max(dim=1).values).clamp(min=0))
        # All ranks must participate even when there are no local positives.
        centerness_denorm = reduce_mean(centerness_targets.sum().detach()).clamp(min=1)

        if pos_targets.size(0) > 0:
            pos_decoded = self.box_coder.apply_deltas(pos_bbox_preds, pos_anchors)

            loss_reg = (self.loss_reg(pos_decoded, pos_targets) * centerness_targets).sum() / centerness_denorm
            loss_centerness = self.loss_centerness(pos_centernesses, centerness_targets)
            if loss_centerness.numel() > 1:
                loss_centerness = loss_centerness.sum()
            loss_centerness = loss_centerness / num_pos
        else:
            loss_reg = pos_bbox_preds.sum()
            loss_centerness = pos_centernesses.sum()

        return {
            "loss_cls": loss_cls,
            "loss_reg": loss_reg,
            "loss_centerness": loss_centerness,
        }

    def inference(self, cls_scores, bbox_preds, centernesses, image_sizes):
        anchors = self.anchor_generator(cls_scores)

        cls_scores = [permute_to_N_HWA_K(s, self.num_classes) for s in cls_scores]
        bbox_preds = [permute_to_N_HWA_K(p, 4) for p in bbox_preds]
        centernesses = [permute_to_N_HWA_K(c, 1) for c in centernesses]

        results = []
        for image_idx, image_size in enumerate(image_sizes):
            cls_scores_per_image = [s[image_idx] for s in cls_scores]
            bbox_preds_per_image = [p[image_idx] for p in bbox_preds]
            centernesses_per_image = [c[image_idx] for c in centernesses]
            results.append(self.inference_single_image(anchors, cls_scores_per_image, bbox_preds_per_image, centernesses_per_image, image_size))
        return results

    def inference_single_image(self, anchors, cls_scores, bbox_preds, centernesses, image_size):
        boxes_all = []
        scores_all = []
        class_idxs_all = []

        for level_anchors, cls_score, bbox_pred, centerness in zip(anchors, cls_scores, bbox_preds, centernesses, strict=True):
            # joint score: cls × centerness
            scores = (cls_score.sigmoid() * centerness.sigmoid()).flatten()

            keep_idxs = scores > self.test_score_threshold
            scores = scores[keep_idxs]
            topk_idxs = keep_idxs.nonzero(as_tuple=True)[0]

            num_topk = min(self.test_topk_candidates, topk_idxs.size(0))
            scores, order = scores.sort(descending=True)
            scores = scores[:num_topk]
            topk_idxs = topk_idxs[order[:num_topk]]

            anchor_idxs = topk_idxs // self.num_classes
            class_idxs = topk_idxs % self.num_classes

            predicted_boxes = Boxes(self.box_coder.apply_deltas(bbox_pred[anchor_idxs].float(), level_anchors.tensor[anchor_idxs]))
            predicted_boxes.clip(image_size)

            boxes_all.append(predicted_boxes.tensor)
            scores_all.append(scores)
            class_idxs_all.append(class_idxs)

        boxes_all, scores_all, class_idxs_all = [cat(x) for x in [boxes_all, scores_all, class_idxs_all]]

        keep = batched_nms(boxes_all, scores_all, class_idxs_all, self.nms_cfg)
        keep = keep[: self.max_detections_per_image]

        result = Instances(image_size)
        result.pred_boxes = Boxes(boxes_all[keep])
        result.scores = scores_all[keep]
        result.pred_classes = class_idxs_all[keep]
        return result
