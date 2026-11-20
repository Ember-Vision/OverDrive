import torch

from overdrive.structures import Boxes
from overdrive.structures import pairwise_iou
from .base import Matcher

__all__ = ["ATSSMatcher"]


class ATSSMatcher(Matcher):
    """
    Adaptive Training Sample Selection.
    """

    def __init__(self, topk: int = 9):
        """
        Args:
            topk (int): Maximum number of nearest boxes selected per feature
                level for each ground-truth box.
        """
        self.topk = topk

    def match(
        self,
        boxes: Boxes,
        gt_boxes: Boxes,
        num_level_boxes: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            boxes (Boxes): N candidate boxes concatenated in feature-level order.
            gt_boxes (Boxes): M ground-truth boxes on the same device as boxes.
            num_level_boxes (list[int]): Number of candidates in each feature
                level, in concatenation order. Empty levels are allowed.

        Returns:
            matches (Tensor[int64]): N zero-based matched GT indices. Background
                entries are zero and must be interpreted using match_labels.
            match_labels (Tensor[int8]): N labels: 1 for positive, 0 for background.
                Both outputs are on the input device.

        The IoU threshold is the mean plus sample standard deviation over the
        selected candidates. Selecting only one candidate in
        total produces no positive matches. Candidate centers must be more than
        0.01 away from every GT boundary. No low-quality matches are forced.
        """
        matches = boxes.tensor.new_zeros((len(boxes),), dtype=torch.int64)
        match_labels = boxes.tensor.new_zeros((len(boxes),), dtype=torch.int8)
        if len(boxes) == 0 or len(gt_boxes) == 0:
            return matches, match_labels

        # Sample std is undefined for a singleton; preserve the reference's
        # all-background result without computing NaN or issuing a warning.
        if sum(min(self.topk, count) for count in num_level_boxes) == 1:
            return matches, match_labels

        overlaps = pairwise_iou(boxes, gt_boxes)
        centers = boxes.get_centers()
        distances = (centers[:, None, :] - gt_boxes.get_centers()[None, :, :]).square().sum(dim=-1).sqrt()

        candidate_indices = []
        start = 0
        for count in num_level_boxes:
            if count > 0:
                indices = distances[start : start + count].topk(min(self.topk, count), dim=0, largest=False).indices
                candidate_indices.append(indices + start)
            start += count
        candidate_indices = torch.cat(candidate_indices, dim=0)

        gt_indices = torch.arange(len(gt_boxes), device=boxes.device)
        candidate_overlaps = overlaps[candidate_indices, gt_indices]
        thresholds = candidate_overlaps.mean(dim=0) + candidate_overlaps.std(dim=0, correction=1)
        is_positive = candidate_overlaps >= thresholds[None, :]

        candidate_centers = centers[candidate_indices]
        distances_to_sides = torch.cat(
            (candidate_centers - gt_boxes.tensor[None, :, :2], gt_boxes.tensor[None, :, 2:] - candidate_centers),
            dim=-1,
        )
        is_positive &= distances_to_sides.amin(dim=-1) > 0.01

        # Resolve conflicts only among GTs for which the candidate is positive.
        positive_overlaps = torch.full_like(overlaps, -float("inf"))
        positive_overlaps[candidate_indices, gt_indices] = candidate_overlaps.masked_fill(~is_positive, -float("inf"))
        best_overlaps, best_gt_indices = positive_overlaps.max(dim=1)
        foreground = best_overlaps > -float("inf")
        matches[foreground] = best_gt_indices[foreground]
        match_labels[foreground] = 1
        return matches, match_labels
