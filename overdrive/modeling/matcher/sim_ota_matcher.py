import torch
import torch.nn.functional as F

from overdrive.structures import Boxes
from overdrive.structures import pairwise_iou
from .base import Matcher

__all__ = ["SimOTAMatcher"]


class SimOTAMatcher(Matcher):
    def __init__(
        self,
        center_radius: float = 2.5,
        candidate_topk: int = 10,
        iou_weight: float = 3.0,
        cls_weight: float = 1.0,
    ):
        self.center_radius = center_radius
        self.candidate_topk = candidate_topk
        self.iou_weight = iou_weight
        self.cls_weight = cls_weight

    def match(
        self,
        pred_boxes: Boxes,
        pred_scores: torch.Tensor,
        priors: torch.Tensor,
        strides: torch.Tensor,
        gt_boxes: Boxes,
        gt_classes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pred_boxes (Boxes): N decoded prediction boxes in XYXY format.
            pred_scores (Tensor): N x C probabilities used directly for BCE.
                The caller handles sigmoid, objectness fusion, and any square
                root transformation (as used by YOLOX).
            priors (Tensor): N x 2 prior centers (x, y), including any offset
                required by the caller. These are not decoded box centers.
            strides (Tensor): N x 2 strides (stride_x, stride_y) for the priors.
            gt_boxes (Boxes): M ground-truth boxes.
            gt_classes (Tensor): M zero-based ground-truth class indices.
                All inputs must be on the same device.

        Returns:
            matches (Tensor[int64]): N zero-based matched GT indices. Background
                entries are zero and must be interpreted using match_labels.
            match_labels (Tensor[int8]): N labels: 1 for positive, 0 for background.
                Both outputs are on the prediction device.
        """
        matches = pred_boxes.tensor.new_zeros((len(pred_boxes),), dtype=torch.int64)
        match_labels = pred_boxes.tensor.new_zeros((len(pred_boxes),), dtype=torch.int8)
        if len(gt_boxes) == 0 or len(pred_boxes) == 0:
            return matches, match_labels

        valid_mask, in_boxes_and_center = self.get_in_gt_and_in_center_info(priors, strides, gt_boxes.tensor)
        valid_boxes = pred_boxes[valid_mask]
        valid_scores = pred_scores[valid_mask]
        if len(valid_boxes) == 0:
            return matches, match_labels

        pairwise_ious = pairwise_iou(valid_boxes, gt_boxes)
        iou_cost = -(pairwise_ious + 1e-7).log()
        gt_onehot = F.one_hot(gt_classes.to(torch.int64), pred_scores.shape[-1]).float()
        gt_onehot = gt_onehot.unsqueeze(0).expand(len(valid_boxes), -1, -1)
        valid_scores = valid_scores.unsqueeze(1).expand(-1, len(gt_boxes), -1)
        # BCE must run in FP32 outside autocast, as in the reference implementation.
        with torch.autocast(device_type=pred_scores.device.type, enabled=False):
            cls_cost = F.binary_cross_entropy(valid_scores.float(), gt_onehot, reduction="none").sum(dim=-1).to(valid_scores.dtype)

        cost = self.cls_weight * cls_cost + self.iou_weight * iou_cost + (~in_boxes_and_center) * 1e5
        matched_gt_indices = self.dynamic_k_matching(cost, pairwise_ious, valid_mask)
        matches[valid_mask] = matched_gt_indices
        match_labels[valid_mask] = 1
        return matches, match_labels

    def get_in_gt_and_in_center_info(
        self,
        priors: torch.Tensor,
        strides: torch.Tensor,
        gt_boxes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the valid-prior mask and per-GT box/center intersection mask.
        """
        points = priors[:, None, :]
        box_deltas = torch.cat((points - gt_boxes[None, :, :2], gt_boxes[None, :, 2:] - points), dim=-1)
        in_boxes = box_deltas.amin(dim=-1) > 0

        gt_centers = (gt_boxes[:, :2] + gt_boxes[:, 2:]) / 2
        radii = self.center_radius * strides[:, None, :]
        center_left_top = gt_centers[None, :, :] - radii
        center_right_bottom = gt_centers[None, :, :] + radii
        center_deltas = torch.cat((points - center_left_top, center_right_bottom - points), dim=-1)
        in_centers = center_deltas.amin(dim=-1) > 0

        valid_mask = in_boxes.any(dim=1) | in_centers.any(dim=1)
        return valid_mask, in_boxes[valid_mask] & in_centers[valid_mask]

    def dynamic_k_matching(
        self,
        cost: torch.Tensor,
        pairwise_ious: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Select dynamic-k matches, updating the local valid mask to foreground.
        """
        matching_matrix = torch.zeros_like(cost, dtype=torch.uint8)
        candidate_topk = min(self.candidate_topk, pairwise_ious.size(0))
        topk_ious = pairwise_ious.topk(candidate_topk, dim=0).values
        dynamic_ks = topk_ious.sum(dim=0).int().clamp(min=1)
        for gt_idx in range(cost.size(1)):
            selected = cost[:, gt_idx].topk(k=dynamic_ks[gt_idx], largest=False).indices
            matching_matrix[selected, gt_idx] = 1

        conflicts = matching_matrix.sum(dim=1) > 1
        if conflicts.any():
            # The reference chooses across all GTs, including those that did
            # not initially select this prediction.
            best_gt = cost[conflicts].argmin(dim=1)
            matching_matrix[conflicts] = 0
            matching_matrix[conflicts, best_gt] = 1

        foreground = matching_matrix.sum(dim=1) > 0
        valid_mask[valid_mask.clone()] = foreground
        return matching_matrix[foreground].argmax(dim=1)
