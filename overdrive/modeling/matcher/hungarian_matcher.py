import torch
from scipy.optimize import linear_sum_assignment

from overdrive.structures import Instances
from .base import Matcher
from .match_cost import MatchCost

__all__ = ["HungarianMatcher"]


class HungarianMatcher(Matcher):
    """
    Find a minimum-cost one-to-one assignment between predictions and ground truth.

    Sum the configured matching costs and solve the assignment on the CPU with
    SciPy. The assignment is discrete and does not propagate gradients.
    """

    def __init__(self, match_costs: list[MatchCost] | MatchCost):
        """
        Args:
            match_costs (list[MatchCost] | MatchCost): A single cost or a nonempty
                list of costs. Each cost must return an N x M tensor for N
                predictions and M ground-truth instances, with any weighting
                applied by the cost itself. Lower costs indicate better matches.
        """
        super().__init__()

        if isinstance(match_costs, MatchCost):
            match_costs = [match_costs]

        self.match_costs = match_costs

    def match(self, pred_instances: Instances, gt_instances: Instances):
        """
        Args:
            pred_instances (Instances): N predictions containing the fields
                required by the configured costs, such as pred_boxes and
                pred_scores.
            gt_instances (Instances): M ground-truth instances containing
                gt_classes, even when empty, and any other fields required by
                the configured costs, such as gt_boxes.

        Returns:
            matches (Tensor[int64]): N zero-based matched GT indices. Background
                entries are zero and must be interpreted using match_labels.
            match_labels (Tensor[int8]): N labels: 1 for positive, 0 for background.
                Both outputs are on the device of gt_instances.gt_classes.

        For nonempty inputs, assign min(N, M) pairs without reusing a prediction
        or ground-truth instance. Unassigned predictions are background. If
        either input is empty, return zero-filled outputs of length N.
        """
        num_gt = len(gt_instances)
        num_pred = len(pred_instances)

        if num_gt == 0 or num_pred == 0:
            default_matches = gt_instances.gt_classes.new_full((num_pred,), 0, dtype=torch.int64)
            default_match_labels = gt_instances.gt_classes.new_full((num_pred,), 0, dtype=torch.int8)
            return default_matches, default_match_labels

        costs = []
        for match_cost in self.match_costs:
            cost = match_cost(pred_instances, gt_instances)
            costs.append(cost)

        costs = torch.stack(costs).sum(dim=0)

        costs = costs.detach().cpu()
        matched_row_inds, matched_col_inds = linear_sum_assignment(costs)
        matched_row_inds = torch.from_numpy(matched_row_inds).to(gt_instances.gt_classes.device)
        matched_col_inds = torch.from_numpy(matched_col_inds).to(gt_instances.gt_classes.device)

        match_labels = gt_instances.gt_classes.new_full((num_pred,), 0, dtype=torch.int8)
        match_labels[matched_row_inds] = 1
        matches = gt_instances.gt_classes.new_full((num_pred,), 0, dtype=torch.int64)
        matches[matched_row_inds] = matched_col_inds
        return matches, match_labels
