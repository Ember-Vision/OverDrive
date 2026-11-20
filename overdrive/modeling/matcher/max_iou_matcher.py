import torch

from overdrive.structures import Instances
from overdrive.structures import pairwise_iou
from .base import Matcher

__all__ = ["MaxIoUMatcher"]


class MaxIoUMatcher(Matcher):
    def __init__(
        self,
        pos_iou_threshold: float,
        neg_iou_threshold: float,
        allow_low_quality_matches: bool = False,
    ):
        """
        Args:
            pos_iou_threshold (float): predictions with maximum IoU greater than
                or equal to this threshold are positive (1).
            neg_iou_threshold (float): predictions with maximum IoU below this
                threshold are negative (0). The remaining predictions are ignored
                (-1). Must be less than or equal to pos_iou_threshold; equal
                thresholds leave no ignored interval.
            allow_low_quality_matches (bool): if True, produce additional matches
                for predictions with maximum IoU below pos_iou_threshold.
                See set_low_quality_matches_ for more details.
        """
        if neg_iou_threshold > pos_iou_threshold:
            raise ValueError(f"Expected neg_iou_threshold <= pos_iou_threshold, but got neg_iou_threshold={neg_iou_threshold} and pos_iou_threshold={pos_iou_threshold}")

        self.pos_iou_threshold = pos_iou_threshold
        self.neg_iou_threshold = neg_iou_threshold
        self.allow_low_quality_matches = allow_low_quality_matches

    def match(self, candidates: Instances, gt_instances: Instances):
        """
        Args:
            candidates (Instances): N candidates with a ``boxes`` field of type
                Boxes, containing anchors, proposals, or predicted boxes.
            gt_instances (Instances): M ground-truth instances with a ``gt_boxes``
                field of type Boxes. Classes and scores are not required.

        Returns:
            matches (Tensor[int64]): a vector of length N, where matches[i] is a matched
                ground-truth index in [0, M), or 0 when M is zero.
            match_labels (Tensor[int8]): a vector of length N, indicating whether
                each candidate is positive (1), negative (0), or ignored (-1).
                When M is zero, all labels are negative (0).
        """
        match_quality_matrix = pairwise_iou(gt_instances.gt_boxes, candidates.boxes)

        if match_quality_matrix.numel() == 0:
            default_matches = match_quality_matrix.new_full((match_quality_matrix.size(1),), 0, dtype=torch.int64)
            default_match_labels = match_quality_matrix.new_full((match_quality_matrix.size(1),), 0, dtype=torch.int8)
            return default_matches, default_match_labels

        # match_quality_matrix is M (gt) x N (candidates)
        # Max over gt elements (dim 0) to find the best gt for each candidate
        matched_vals, matches = match_quality_matrix.max(dim=0)

        match_labels = matches.new_full(matches.size(), -1, dtype=torch.int8)
        match_labels[matched_vals >= self.pos_iou_threshold] = 1
        match_labels[matched_vals < self.neg_iou_threshold] = 0

        if self.allow_low_quality_matches:
            self.set_low_quality_matches_(match_labels, match_quality_matrix)

        return matches, match_labels

    def set_low_quality_matches_(self, match_labels, match_quality_matrix):
        """
        Produce additional matches for predictions that have only low-quality matches.
        Specifically, for each ground-truth G find the set of predictions that have
        maximum overlap with it (including ties); for each prediction in that set, if
        it is unmatched, then match it to the ground-truth G.
        """
        # For each gt, find the prediction with which it has highest quality
        highest_quality_foreach_gt, _ = match_quality_matrix.max(dim=1)
        # Find the highest quality match available, even if it is low, including ties.
        _, pred_inds_with_highest_quality = (match_quality_matrix == highest_quality_foreach_gt[:, None]).nonzero(as_tuple=True)
        # If an anchor was labeled positive only due to a low-quality match
        # with gt_A, but it has larger overlap with gt_B, it's matched index will still be gt_B.
        # This follows the implementation in Detectron, and is found to have no significant impact.
        match_labels[pred_inds_with_highest_quality] = 1
