import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from overdrive.layers import get_activation
from overdrive.layers import inverse_sigmoid
from overdrive.layers import weight_init
from overdrive.modeling.dense_head import DenseHead
from overdrive.modeling.matcher import Matcher
from overdrive.structures import BoxMode
from overdrive.structures import Boxes
from overdrive.structures import Instances
from overdrive.utils.comm import reduce_mean

from dino.modeling.denoising import CDNMetadata

__all__ = ["DINOHead"]


class FFN(nn.Module):
    """
    Three-layer box regression branch.
    """

    def __init__(self, embed_dim, activation):
        super().__init__()

        self.fc1 = nn.Linear(embed_dim, embed_dim)
        self.fc2 = nn.Linear(embed_dim, embed_dim)
        self.fc3 = nn.Linear(embed_dim, 4)
        self.activation = get_activation(activation)

    def forward(self, x):
        return self.fc3(self.activation(self.fc2(self.activation(self.fc1(x)))))


class DINOHead(DenseHead):
    """
    Independent matching, multiclass encoder and contrastive denoising head.
    """

    def __init__(
        self,
        *,
        num_classes: int,
        embed_dim: int = 256,
        num_decoder_layers: int = 6,
        activation: str | dict = "ReLU",
        matcher: Matcher,
        loss_cls: nn.Module,
        loss_iou: nn.Module,
        loss_reg: nn.Module,
        use_auxiliary_loss: bool = True,
        test_score_threshold: float = 0.0,
        max_detections_per_image: int = 300,
        prior_prob: float = 0.01,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.num_decoder_layers = num_decoder_layers
        self.use_auxiliary_loss = use_auxiliary_loss
        self.test_score_threshold = test_score_threshold
        self.max_detections_per_image = max_detections_per_image
        self.prior_prob = prior_prob

        # Each decoder layer and the encoder proposal stage have independent branches.
        self.cls_branches = nn.ModuleList([nn.Linear(embed_dim, num_classes) for _ in range(num_decoder_layers + 1)])
        self.reg_branches = nn.ModuleList([FFN(embed_dim, activation) for _ in range(num_decoder_layers + 1)])

        self.matcher = matcher
        self.loss_cls = loss_cls
        self.loss_iou = loss_iou
        self.loss_reg = loss_reg

        self.init_weights()

    def init_weights(self):
        for cls_branch, reg_branch in zip(self.cls_branches, self.reg_branches, strict=True):
            weight_init.bias_fill(cls_branch, -math.log((1 - self.prior_prob) / self.prior_prob))
            weight_init.constant_fill(reg_branch.fc3, val=0, bias=0)

    def forward(self, hidden_states, references):
        cls_scores = []
        bbox_preds = []
        for layer_id, state in enumerate(hidden_states):
            cls_scores.append(self.cls_branches[layer_id](state))
            bbox_preds.append((self.reg_branches[layer_id](state) + inverse_sigmoid(references[layer_id], eps=1e-3)).sigmoid())
        return torch.stack(cls_scores), torch.stack(bbox_preds)

    def loss(
        self,
        all_layers_cls_scores: torch.Tensor,
        all_layers_bbox_preds: torch.Tensor,
        gt_instances: list[Instances],
        enc_cls_scores: torch.Tensor | None = None,
        enc_bbox_preds: torch.Tensor | None = None,
        dn_metadata: CDNMetadata | None = None,
    ):
        pad_size = dn_metadata.pad_size if dn_metadata is not None else 0
        losses = {}

        cls_scores = all_layers_cls_scores[-1, :, pad_size:]
        bbox_preds = all_layers_bbox_preds[-1, :, pad_size:]
        gt_labels, bbox_targets = self.get_ground_truth(cls_scores, bbox_preds, gt_instances)
        loss_cls, loss_iou, loss_reg = self.calculate_loss(cls_scores, bbox_preds, gt_labels, bbox_targets)
        losses["loss_cls"] = loss_cls
        losses["loss_iou"] = loss_iou
        losses["loss_reg"] = loss_reg

        if self.use_auxiliary_loss:
            for idx in range(len(all_layers_cls_scores) - 1):
                cls_scores = all_layers_cls_scores[idx, :, pad_size:]
                bbox_preds = all_layers_bbox_preds[idx, :, pad_size:]
                gt_labels, bbox_targets = self.get_ground_truth(cls_scores, bbox_preds, gt_instances)
                loss_cls, loss_iou, loss_reg = self.calculate_loss(cls_scores, bbox_preds, gt_labels, bbox_targets)
                losses[f"aux.{idx}.loss_cls"] = loss_cls
                losses[f"aux.{idx}.loss_iou"] = loss_iou
                losses[f"aux.{idx}.loss_reg"] = loss_reg

        # Encoder supervision uses actual object classes and only top-k proposals.
        if enc_cls_scores is not None:
            gt_labels, bbox_targets = self.get_ground_truth(enc_cls_scores, enc_bbox_preds, gt_instances)
            loss_cls, loss_iou, loss_reg = self.calculate_loss(enc_cls_scores, enc_bbox_preds, gt_labels, bbox_targets)
            losses["enc_loss_cls"] = loss_cls
            losses["enc_loss_iou"] = loss_iou
            losses["enc_loss_reg"] = loss_reg

        if dn_metadata is not None:
            cls_scores = all_layers_cls_scores[-1, :, :pad_size]
            bbox_preds = all_layers_bbox_preds[-1, :, :pad_size]
            gt_labels, bbox_targets = self.get_dn_targets(cls_scores, gt_instances, dn_metadata)
            loss_cls, loss_iou, loss_reg = self.calculate_loss(cls_scores, bbox_preds, gt_labels, bbox_targets)
            losses["loss_cls_dn"] = loss_cls
            losses["loss_iou_dn"] = loss_iou
            losses["loss_reg_dn"] = loss_reg

            if self.use_auxiliary_loss:
                for idx in range(len(all_layers_cls_scores) - 1):
                    cls_scores = all_layers_cls_scores[idx, :, :pad_size]
                    bbox_preds = all_layers_bbox_preds[idx, :, :pad_size]
                    gt_labels, bbox_targets = self.get_dn_targets(cls_scores, gt_instances, dn_metadata)
                    loss_cls, loss_iou, loss_reg = self.calculate_loss(cls_scores, bbox_preds, gt_labels, bbox_targets)
                    losses[f"aux.{idx}.loss_cls_dn"] = loss_cls
                    losses[f"aux.{idx}.loss_iou_dn"] = loss_iou
                    losses[f"aux.{idx}.loss_reg_dn"] = loss_reg

        return losses

    @torch.no_grad()
    def get_dn_targets(self, scores: torch.Tensor, gt_instances: list[Instances], metadata: CDNMetadata):
        gt_labels = []
        bbox_targets = []
        for gt_per_image, pos_idxs, target_idxs in zip(gt_instances, metadata.positive_indices, metadata.target_indices, strict=True):
            # Negative queries and unassigned padding both contribute background focal loss.
            gt_labels_i = torch.full((metadata.pad_size,), self.num_classes, dtype=torch.long, device=scores.device)
            bbox_targets_i = torch.zeros((metadata.pad_size, 4), device=scores.device, dtype=torch.float32)
            gt_labels_i[pos_idxs] = gt_per_image.gt_classes[target_idxs]
            h, w = gt_per_image.image_size
            normalized_boxes = gt_per_image.gt_boxes.tensor.float() / bbox_targets_i.new_tensor([w, h, w, h])
            bbox_targets_i[pos_idxs] = BoxMode.convert(normalized_boxes[target_idxs], BoxMode.XYXY_REL, BoxMode.CXCYWH_REL)
            gt_labels.append(gt_labels_i)
            bbox_targets.append(bbox_targets_i)
        return gt_labels, bbox_targets

    def calculate_loss(self, cls_scores, bbox_preds, gt_labels, bbox_targets):
        gt_labels = torch.stack(gt_labels)

        pos_mask = (gt_labels >= 0) & (gt_labels < self.num_classes)
        valid_mask = gt_labels >= 0

        num_pos = reduce_mean(pos_mask.sum().to(dtype=cls_scores.dtype).reshape(1)).clamp(min=1).item()

        gt_labels_target = F.one_hot(gt_labels[valid_mask], num_classes=self.num_classes + 1)[..., : self.num_classes].to(cls_scores.dtype)
        loss_cls = self.loss_cls(cls_scores[valid_mask], gt_labels_target) / num_pos

        # Decode in FP32 while preserving gradients for GIoU (including empty selections).
        bbox_target = torch.stack(bbox_targets).float()[pos_mask]
        bbox_pred = bbox_preds[pos_mask].float()
        pred_boxes = BoxMode.convert(bbox_pred, BoxMode.CXCYWH_REL, BoxMode.XYXY_REL)
        gt_boxes = BoxMode.convert(bbox_target, BoxMode.CXCYWH_REL, BoxMode.XYXY_REL)
        loss_iou = self.loss_iou(pred_boxes, gt_boxes) / num_pos
        loss_reg = self.loss_reg(bbox_pred, bbox_target) / num_pos

        return loss_cls, loss_iou, loss_reg

    @torch.no_grad()
    def get_ground_truth(
        self,
        cls_scores: torch.Tensor,
        bbox_preds: torch.Tensor,
        gt_instances: list[Instances],
    ):
        gt_labels = []
        bbox_targets = []
        for cls_score, bbox_pred, gt_per_image in zip(cls_scores, bbox_preds, gt_instances, strict=True):
            height, width = gt_per_image.image_size
            scale = bbox_pred.new_tensor([width, height, width, height])
            pred_instances = Instances(gt_per_image.image_size)
            pred_instances.pred_scores = cls_score
            pred_instances.pred_boxes = Boxes(BoxMode.convert(bbox_pred, BoxMode.CXCYWH_REL, BoxMode.XYXY_REL) * scale)
            matched_idxs, matched_labels = self.matcher.match(pred_instances, gt_per_image)
            gt_labels_i = torch.full((len(bbox_pred),), self.num_classes, dtype=torch.long, device=bbox_pred.device)
            bbox_targets_i = torch.zeros_like(bbox_pred, dtype=torch.float32)
            pos_mask = matched_labels > 0
            if len(gt_per_image):
                gt_labels_i[pos_mask] = gt_per_image.gt_classes[matched_idxs[pos_mask]]
                target_xyxy = gt_per_image.gt_boxes.tensor[matched_idxs[pos_mask]].float() / scale
                bbox_targets_i[pos_mask] = BoxMode.convert(target_xyxy, BoxMode.XYXY_REL, BoxMode.CXCYWH_REL)
            gt_labels.append(gt_labels_i)
            bbox_targets.append(bbox_targets_i)
        return gt_labels, bbox_targets

    def inference(self, cls_scores, bbox_preds, image_sizes):
        results = []

        cls_scores = cls_scores[-1]
        bbox_preds = bbox_preds[-1]

        for cls_score, bbox_pred, image_size in zip(cls_scores, bbox_preds, image_sizes, strict=True):
            results_per_image = self.inference_single_image(cls_score, bbox_pred, image_size)
            results.append(results_per_image)

        return results

    def inference_single_image(self, cls_score, bbox_pred, image_size):
        cls_score = cls_score.sigmoid()
        scores, idxs = cls_score.flatten().topk(min(self.max_detections_per_image, cls_score.numel()))
        class_idxs = idxs % self.num_classes

        bbox_pred = bbox_pred[idxs // self.num_classes]
        bbox_pred = BoxMode.convert(bbox_pred, BoxMode.CXCYWH_REL, BoxMode.XYXY_REL)
        bbox_pred = bbox_pred * bbox_pred.new_tensor([image_size[1], image_size[0], image_size[1], image_size[0]])

        keep = scores > self.test_score_threshold
        bbox_pred = bbox_pred[keep]
        scores = scores[keep]
        class_idxs = class_idxs[keep]

        result = Instances(image_size)
        result.pred_boxes = Boxes(bbox_pred)
        result.scores = scores
        result.pred_classes = class_idxs
        return result
