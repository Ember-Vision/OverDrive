import torch
import torch.nn.functional as F

from overdrive.modeling.matcher import Matcher
from overdrive.structures import Boxes
from overdrive.structures import pairwise_iou
from overdrive.structures import pairwise_point_box_distance

__all__ = ["DynamicSoftLabelMatcher"]

INF = 100000000
EPS = 1e-7


class DynamicSoftLabelMatcher(Matcher):
    """
    Single-image dynamic soft label matching.
    """

    def __init__(
        self,
        soft_center_radius: float = 3.0,
        topk: int = 13,
        iou_weight: float = 3.0,
    ):
        self.soft_center_radius = soft_center_radius
        self.topk = topk
        self.iou_weight = iou_weight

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
            pred_scores (Tensor): N x C raw classification logits.
            priors (Tensor): N x 2 prior centers (x, y), including any offset
                required by the caller. These are not decoded box centers.
            strides (Tensor): N x 2 strides (stride_x, stride_y). Center distance
                is normalized by stride_x.
            gt_boxes (Boxes): M ground-truth boxes in XYXY format.
            gt_classes (Tensor): M zero-based ground-truth class indices.
                All inputs must be on the same device.

        Returns:
            matches (Tensor[int64]): N zero-based matched GT indices. Background
                entries are zero and must be interpreted using match_labels.
            match_labels (Tensor[int8]): N labels: 1 for positive, 0 for background.
                Both outputs are on the prediction device.

        All predictions participate in dynamic-k. Priors outside every GT get
        cost 1e8, but can still be selected, as in the batch reference.
        """
        if len(gt_boxes) == 0 or len(pred_boxes) == 0:
            return pred_boxes.tensor.new_zeros((len(pred_boxes),), dtype=torch.int64), pred_boxes.tensor.new_zeros((len(pred_boxes),), dtype=torch.int8)

        in_boxes = pairwise_point_box_distance(priors, gt_boxes).amin(dim=-1) > 0
        valid_mask = in_boxes.any(dim=1)

        distance = (priors[:, None, :] - gt_boxes.get_centers()[None, :, :]).pow(2).sum(dim=-1).sqrt() / strides[:, 0, None]
        distance = distance * valid_mask[:, None]
        soft_center_prior = torch.pow(10, distance - self.soft_center_radius)

        pairwise_ious = pairwise_iou(pred_boxes, gt_boxes)
        iou_cost = -(pairwise_ious + EPS).log() * self.iou_weight

        pairwise_pred_scores = pred_scores[:, gt_classes.to(torch.int64)]
        scale_factor = pairwise_ious - pairwise_pred_scores.sigmoid()
        cls_cost = F.binary_cross_entropy_with_logits(pairwise_pred_scores, pairwise_ious, reduction="none") * scale_factor.abs().pow(2.0)

        cost = cls_cost + iou_cost + soft_center_prior
        cost = torch.where(valid_mask[:, None], cost, torch.ones_like(cost) * INF)
        matches, foreground = self.dynamic_k_matching(cost, pairwise_ious)
        return matches, foreground.to(torch.int8)

    def dynamic_k_matching(
        self,
        cost: torch.Tensor,
        pairwise_ious: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return N GT indices (zero for background) and an N-element mask.
        """
        if cost.size(0) == 0 or cost.size(1) == 0:
            return cost.new_zeros((cost.size(0),), dtype=torch.int64), cost.new_zeros((cost.size(0),), dtype=torch.bool)

        matching_matrix = torch.zeros_like(cost, dtype=torch.uint8)
        candidate_topk = min(self.topk, pairwise_ious.size(0))
        topk_ious = pairwise_ious.topk(candidate_topk, dim=0).values
        dynamic_ks = topk_ious.sum(dim=0).int().clamp(min=1)
        sorted_indices = cost.sort(dim=0).indices
        # Keep sort's tie ordering while selecting dynamic-k entirely on GPU.
        ranks = torch.arange(cost.size(0), device=cost.device)[:, None]
        selected = ranks < dynamic_ks[None, :]
        matching_matrix.scatter_(0, sorted_indices, selected.to(matching_matrix.dtype))

        match_count = matching_matrix.sum(dim=1)
        foreground = match_count > 0
        # Conflicts choose the cheapest GT across all columns, as before.
        matches = torch.where(match_count > 1, cost.argmin(dim=1), matching_matrix.argmax(dim=1))
        return torch.where(foreground, matches, 0), foreground
