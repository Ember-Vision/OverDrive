import math
from collections.abc import Sequence

import torch
from overdrive.modeling.matcher import Matcher
from overdrive.structures import Boxes

__all__ = ["YOLOTaskAlignedMatcher"]

EPS = 1e-7


def aligned_iou(gt_boxes: torch.Tensor, pred_boxes: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU for aligned pairs of XYXY boxes.
    """
    gx1, gy1, gx2, gy2 = gt_boxes.unbind(dim=-1)
    px1, py1, px2, py2 = pred_boxes.unbind(dim=-1)
    gt_w, gt_h = gx2 - gx1, gy2 - gy1 + EPS
    pred_w, pred_h = px2 - px1, py2 - py1 + EPS

    inter_w = (gx2.minimum(px2) - gx1.maximum(px1)).clamp_min(0)
    inter_h = (gy2.minimum(py2) - gy1.maximum(py1)).clamp_min(0)
    intersection = inter_w * inter_h
    union = gt_w * gt_h + pred_w * pred_h - intersection + EPS
    return intersection / union


def aligned_giou(gt_boxes: torch.Tensor, pred_boxes: torch.Tensor) -> torch.Tensor:
    """
    Compute generalized IoU for aligned pairs of XYXY boxes.
    """
    gx1, gy1, gx2, gy2 = gt_boxes.unbind(dim=-1)
    px1, py1, px2, py2 = pred_boxes.unbind(dim=-1)
    gt_w, gt_h = gx2 - gx1, gy2 - gy1 + EPS
    pred_w, pred_h = px2 - px1, py2 - py1 + EPS

    inter_w = (gx2.minimum(px2) - gx1.maximum(px1)).clamp_min(0)
    inter_h = (gy2.minimum(py2) - gy1.maximum(py1)).clamp_min(0)
    intersection = inter_w * inter_h
    union = gt_w * gt_h + pred_w * pred_h - intersection + EPS
    iou = intersection / union

    enclosing_w = gx2.maximum(px2) - gx1.minimum(px1)
    enclosing_h = gy2.maximum(py2) - gy1.minimum(py1)
    enclosing_area = enclosing_w * enclosing_h + EPS
    return iou - (enclosing_area - union) / enclosing_area


def aligned_diou(gt_boxes: torch.Tensor, pred_boxes: torch.Tensor) -> torch.Tensor:
    """
    Compute distance IoU for aligned pairs of XYXY boxes.
    """
    gx1, gy1, gx2, gy2 = gt_boxes.unbind(dim=-1)
    px1, py1, px2, py2 = pred_boxes.unbind(dim=-1)
    gt_w, gt_h = gx2 - gx1, gy2 - gy1 + EPS
    pred_w, pred_h = px2 - px1, py2 - py1 + EPS

    inter_w = (gx2.minimum(px2) - gx1.maximum(px1)).clamp_min(0)
    inter_h = (gy2.minimum(py2) - gy1.maximum(py1)).clamp_min(0)
    intersection = inter_w * inter_h
    union = gt_w * gt_h + pred_w * pred_h - intersection + EPS
    iou = intersection / union

    enclosing_w = gx2.maximum(px2) - gx1.minimum(px1)
    enclosing_h = gy2.maximum(py2) - gy1.minimum(py1)
    diagonal_sq = enclosing_w.square() + enclosing_h.square() + EPS
    center_dist_sq = ((px1 + px2 - gx1 - gx2).square() + (py1 + py2 - gy1 - gy2).square()) / 4
    return iou - center_dist_sq / diagonal_sq


def aligned_ciou(gt_boxes: torch.Tensor, pred_boxes: torch.Tensor) -> torch.Tensor:
    """
    Compute complete IoU for aligned pairs of XYXY boxes.
    """
    gx1, gy1, gx2, gy2 = gt_boxes.unbind(dim=-1)
    px1, py1, px2, py2 = pred_boxes.unbind(dim=-1)
    gt_w, gt_h = gx2 - gx1, gy2 - gy1 + EPS
    pred_w, pred_h = px2 - px1, py2 - py1 + EPS

    inter_w = (gx2.minimum(px2) - gx1.maximum(px1)).clamp_min(0)
    inter_h = (gy2.minimum(py2) - gy1.maximum(py1)).clamp_min(0)
    intersection = inter_w * inter_h
    union = gt_w * gt_h + pred_w * pred_h - intersection + EPS
    iou = intersection / union

    enclosing_w = gx2.maximum(px2) - gx1.minimum(px1)
    enclosing_h = gy2.maximum(py2) - gy1.minimum(py1)
    diagonal_sq = enclosing_w.square() + enclosing_h.square() + EPS
    center_dist_sq = ((px1 + px2 - gx1 - gx2).square() + (py1 + py2 - gy1 - gy2).square()) / 4
    distance_penalty = center_dist_sq / diagonal_sq
    aspect = (4 / math.pi**2) * ((pred_w / pred_h).atan() - (gt_w / gt_h).atan()).square()
    aspect_weight = aspect / (1 - iou + aspect + EPS)
    return iou - (distance_penalty + aspect * aspect_weight)


class YOLOTaskAlignedMatcher(Matcher):
    """
    Assign one image's point priors to GTs using task-aligned matching.

    Each GT ranks priors by `class_probability ** alpha * overlap ** beta`, using the
    non-negative overlap with the original GT box. Pairs outside the expanded candidate
    region score zero. Each GT selects its top-k priors that fall inside the region.
    Conflicts go to the GT with the highest overlap, followed by an optional second top-k.
    """

    def __init__(
        self,
        topk: int = 10,
        alpha: float = 0.5,
        beta: float = 6.0,
        strides: Sequence[int] = (8, 16, 32),
        topk2: int | None = None,
        iou_mode: str = "ciou",
    ):
        """
        Args:
            topk (int): Number of highest-ranked priors selected per GT before conflict resolution.
            alpha (float): Exponent applied to the predicted probability of the GT class.
            beta (float): Exponent applied to the non-negative box overlap in the alignment metric.
            strides (Sequence[int]): Feature strides in pixels. The second stride, or the first
                for a single level, sets the minimum width and height of the candidate region.
            topk2 (int | None): Optional number of priors retained per GT after conflict resolution.
                Defaults to topk, which skips the second selection.
            iou_mode (str): Box overlap used for ranking and conflict resolution.
                One of "iou", "giou", "diou", or "ciou" (default).
        """
        iou_funcs = {"iou": aligned_iou, "giou": aligned_giou, "diou": aligned_diou, "ciou": aligned_ciou}

        if iou_mode not in iou_funcs:
            raise ValueError(f"Expected iou_mode to be 'iou', 'giou', 'diou', or 'ciou', got {iou_mode!r}.")

        self.iou_func = iou_funcs[iou_mode]
        self.topk = topk
        self.alpha = alpha
        self.beta = beta
        self.min_candidate_size = strides[1] if len(strides) > 1 else strides[0]
        self.topk2 = topk2 or topk

    def candidate_mask(self, priors: torch.Tensor, gt_boxes: Boxes) -> torch.Tensor:
        """
        Return an M x N mask of priors strictly inside each expanded GT.
        """
        centers = gt_boxes.get_centers()
        half_sizes = (gt_boxes.tensor[:, 2:] - gt_boxes.tensor[:, :2]).clamp_min(self.min_candidate_size) / 2
        left, top = (centers - half_sizes).unbind(dim=1)
        right, bottom = (centers + half_sizes).unbind(dim=1)
        x, y = priors.unbind(dim=1)
        eps = 1e-9
        inside = x - left[:, None] > eps
        inside &= y - top[:, None] > eps
        inside &= right[:, None] - x > eps
        inside &= bottom[:, None] - y > eps
        return inside

    def match(
        self,
        pred_boxes: Boxes,
        pred_scores: torch.Tensor,
        priors: torch.Tensor,
        gt_boxes: Boxes,
        gt_classes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pred_boxes (Boxes): N decoded XYXY boxes in image pixels.
            pred_scores (Tensor): N x C classification probabilities after sigmoid.
            priors (Tensor): N x 2 grid centers in image pixels, including the grid offset.
            gt_boxes (Boxes): M unpadded ground-truth XYXY boxes in image pixels.
            gt_classes (Tensor): M zero-based class indices. All inputs are on the same device.

        Returns:
            matches (Tensor[int64]): N zero-based GT indices, with zero at background positions.
            match_labels (Tensor[int8]): N foreground (1) or background (0) labels.
        """
        if len(gt_boxes) == 0:
            matches = pred_boxes.tensor.new_zeros((len(pred_boxes),), dtype=torch.int64)
            return matches, torch.zeros_like(matches, dtype=torch.int8)

        candidates = self.candidate_mask(priors, gt_boxes)
        gt_idx, prior_idx = candidates.nonzero(as_tuple=True)
        pair_ious = self.iou_func(gt_boxes.tensor[gt_idx], pred_boxes.tensor[prior_idx]).clamp_min_(0)
        pair_scores = pred_scores[prior_idx, gt_classes[gt_idx].long()]
        pair_alignment = pair_scores.pow(self.alpha) * pair_ious.pow(self.beta)
        overlaps = pair_ious.new_zeros(candidates.shape)
        alignment = pair_alignment.new_zeros(candidates.shape)
        overlaps[gt_idx, prior_idx] = pair_ious
        alignment[gt_idx, prior_idx] = pair_alignment

        # Rank all priors before applying the candidate mask, including ties at zero.
        top_indices = alignment.topk(self.topk, dim=1).indices
        positive = torch.zeros_like(candidates).scatter_(1, top_indices, True) & candidates

        # A conflict may go to a GT that did not originally select this prior.
        best_gt = overlaps.argmax(dim=0)
        gt_ids = torch.arange(len(gt_boxes), device=best_gt.device)
        positive = torch.where(positive.sum(dim=0) > 1, gt_ids[:, None] == best_gt, positive)

        if self.topk2 != self.topk:
            top_indices = (alignment * positive).topk(self.topk2, dim=1).indices
            positive &= torch.zeros_like(positive).scatter_(1, top_indices, True)

        foreground, matches = positive.max(dim=0)
        return matches, foreground.to(torch.int8)
