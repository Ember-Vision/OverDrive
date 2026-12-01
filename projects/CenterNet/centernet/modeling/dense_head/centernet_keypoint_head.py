import math

import torch
import torch.nn as nn
from overdrive.layers import Conv2d
from overdrive.layers import ShapeSpec
from overdrive.layers import weight_init
from overdrive.modeling.dense_head import DenseHead
from overdrive.structures import Boxes
from overdrive.structures import Instances

from .centernet_head import gaussian_radius
from .centernet_head import pseudo_nms

__all__ = ["CenterNetKeypointHead"]


class CenterNetKeypointHead(DenseHead):
    """
    support CenterNetKeypointHead proposed in https://arxiv.org/abs/1904.07850.
    """

    def __init__(
        self,
        input_shape: dict[str, ShapeSpec],
        in_features: list[str],
        *,
        num_classes: int = 1,
        num_keypoints: int = 17,
        channels: int = 256,
        norm: str | dict = "",
        activation: str | dict = "ReLU",
        loss_heatmap: nn.Module,
        loss_wh: nn.Module,
        loss_offset: nn.Module,
        loss_keypoint: nn.Module,
        loss_keypoint_heatmap: nn.Module,
        loss_keypoint_offset: nn.Module,
        supervise_boxes_without_keypoints: bool = True,
        test_local_maximum_kernel: int = 3,
        test_topk: int = 100,
        test_score_threshold: float = 0.05,
    ):
        super().__init__()

        if len(in_features) != 1:
            raise ValueError("CenterNetKeypointHead requires exactly one input feature.")

        self.in_features = list(in_features)
        self.stride = input_shape[in_features[0]].stride
        self.num_classes = num_classes
        self.num_keypoints = num_keypoints
        self.supervise_boxes_without_keypoints = supervise_boxes_without_keypoints
        self.test_local_maximum_kernel = test_local_maximum_kernel
        self.test_topk = test_topk
        self.test_score_threshold = test_score_threshold
        self.loss_heatmap = torch.compile(loss_heatmap)
        self.loss_wh = loss_wh
        self.loss_offset = loss_offset
        self.loss_keypoint = loss_keypoint
        self.loss_keypoint_heatmap = torch.compile(loss_keypoint_heatmap)
        self.loss_keypoint_offset = loss_keypoint_offset

        in_channels = input_shape[in_features[0]].channels
        self.heatmap = nn.Sequential(
            Conv2d(in_channels, channels, kernel_size=3, stride=1, norm=norm, activation=activation),
            nn.Conv2d(channels, num_classes, kernel_size=1),
        )
        self.wh = nn.Sequential(
            Conv2d(in_channels, channels, kernel_size=3, stride=1, norm=norm, activation=activation),
            nn.Conv2d(channels, 2, kernel_size=1),
        )
        self.offset = nn.Sequential(
            Conv2d(in_channels, channels, kernel_size=3, stride=1, norm=norm, activation=activation),
            nn.Conv2d(channels, 2, kernel_size=1),
        )
        self.keypoint = nn.Sequential(
            Conv2d(in_channels, channels, kernel_size=3, stride=1, norm=norm, activation=activation),
            nn.Conv2d(channels, 2 * num_keypoints, kernel_size=1),
        )
        self.keypoint_heatmap = nn.Sequential(
            Conv2d(in_channels, channels, kernel_size=3, stride=1, norm=norm, activation=activation),
            nn.Conv2d(channels, num_keypoints, kernel_size=1),
        )
        self.keypoint_offset = nn.Sequential(
            Conv2d(in_channels, channels, kernel_size=3, stride=1, norm=norm, activation=activation),
            nn.Conv2d(channels, 2, kernel_size=1),
        )

        bias_value = -math.log((1 - 0.1) / 0.1)
        weight_init.bias_fill(self.heatmap[-1], bias_value)
        weight_init.bias_fill(self.keypoint_heatmap[-1], bias_value)
        for head in [self.wh, self.offset, self.keypoint, self.keypoint_offset]:
            for module in head.modules():
                if isinstance(module, nn.Conv2d):
                    weight_init.normal_fill(module, std=0.001)
                    weight_init.bias_fill(module, 0)

    def forward(self, features: dict[str, torch.Tensor]):
        features = features[self.in_features[0]]
        heatmap = self.heatmap(features).sigmoid()
        wh = self.wh(features)
        offset = self.offset(features)
        keypoint = self.keypoint(features)
        keypoint_heatmap = self.keypoint_heatmap(features).sigmoid()
        keypoint_offset = self.keypoint_offset(features)
        return heatmap, wh, offset, keypoint, keypoint_heatmap, keypoint_offset

    def loss(self, heatmap, wh, offset, keypoint, keypoint_heatmap, keypoint_offset, gt_instances):
        targets, avg_factor = self.get_ground_truth(gt_instances, heatmap.shape)
        heatmap_target = targets["heatmap_target"]
        wh_target = targets["wh_target"]
        offset_target = targets["offset_target"]
        keypoint_target = targets["keypoint_target"]
        keypoint_heatmap_target = targets["keypoint_heatmap_target"]
        keypoint_offset_target = targets["keypoint_offset_target"]
        wh_offset_target_weight = targets["wh_offset_target_weight"]
        keypoint_target_weight = targets["keypoint_target_weight"]
        keypoint_offset_target_weight = targets["keypoint_offset_target_weight"]

        wh_offset_avg_factor = wh_offset_target_weight.sum().clamp(min=1)
        keypoint_avg_factor = keypoint_target_weight.sum().clamp(min=1)
        keypoint_heatmap_avg_factor = keypoint_heatmap_target.eq(1).sum().clamp(min=1)
        keypoint_offset_avg_factor = keypoint_offset_target_weight.sum().clamp(min=1)

        loss_heatmap = self.loss_heatmap(heatmap.float(), heatmap_target) / avg_factor
        loss_wh = self.loss_wh(wh.float() * wh_offset_target_weight, wh_target * wh_offset_target_weight) / wh_offset_avg_factor
        loss_offset = self.loss_offset(offset.float() * wh_offset_target_weight, offset_target * wh_offset_target_weight) / wh_offset_avg_factor
        loss_keypoint = self.loss_keypoint(keypoint.float() * keypoint_target_weight, keypoint_target) / keypoint_avg_factor
        loss_keypoint_heatmap = self.loss_keypoint_heatmap(keypoint_heatmap.float(), keypoint_heatmap_target) / keypoint_heatmap_avg_factor
        loss_keypoint_offset = self.loss_keypoint_offset(keypoint_offset.float() * keypoint_offset_target_weight, keypoint_offset_target) / keypoint_offset_avg_factor
        return {
            "loss_heatmap": loss_heatmap,
            "loss_wh": loss_wh,
            "loss_offset": loss_offset,
            "loss_keypoint": loss_keypoint,
            "loss_keypoint_heatmap": loss_keypoint_heatmap,
            "loss_keypoint_offset": loss_keypoint_offset,
        }

    @torch.no_grad()
    def get_ground_truth(self, gt_instances: list[Instances], feat_shape: tuple[int, ...]):
        """
        Draw heatmaps and fill regression targets for every person and joint.

        All people of the batch are processed at once on the device. The result is identical to
        drawing them one by one: heatmaps are merged by max and, when several people (or joints)
        share a cell, the last one in batch order owns its regression targets.
        """
        batch_size, _, feat_h, feat_w = feat_shape
        num_classes, num_keypoints, stride = self.num_classes, self.num_keypoints, self.stride
        device = gt_instances[0].gt_boxes.tensor.device

        def zeros(channels):
            return torch.zeros((batch_size, channels, feat_h, feat_w), dtype=torch.float32, device=device)

        heatmap_target = zeros(num_classes)
        wh_target = zeros(2)
        offset_target = zeros(2)
        wh_offset_target_weight = zeros(2)
        keypoint_target = zeros(2 * num_keypoints)
        keypoint_target_weight = zeros(2 * num_keypoints)
        keypoint_heatmap_target = zeros(num_keypoints)
        keypoint_offset_target = zeros(2)
        keypoint_offset_target_weight = zeros(2)
        # targets below are all filled in place.
        target_result = {
            "heatmap_target": heatmap_target,
            "wh_target": wh_target,
            "offset_target": offset_target,
            "wh_offset_target_weight": wh_offset_target_weight,
            "keypoint_target": keypoint_target,
            "keypoint_target_weight": keypoint_target_weight,
            "keypoint_heatmap_target": keypoint_heatmap_target,
            "keypoint_offset_target": keypoint_offset_target,
            "keypoint_offset_target_weight": keypoint_offset_target_weight,
        }

        # validation and per-image metadata only read host-side values.
        batch_ids, point_limits, non_empty = [], [], []
        for batch_id, instances in enumerate(gt_instances):
            if not len(instances):
                continue
            if not instances.has("gt_keypoints"):
                raise ValueError("Pose annotations require gt_keypoints.")
            if instances.gt_keypoints.tensor.shape[1] != num_keypoints:
                raise ValueError(f"Expected {num_keypoints} keypoints per instance, got {instances.gt_keypoints.tensor.shape[1]}.")
            img_h, img_w = instances.image_size
            batch_ids += [batch_id] * len(instances)
            point_limits += [[min(feat_w, img_w / stride), min(feat_h, img_h / stride)]] * len(instances)
            non_empty.append(instances)

        if not non_empty:
            return target_result, heatmap_target.eq(1).sum().clamp(min=1)

        gt_boxes = torch.cat([x.gt_boxes.tensor for x in non_empty])
        gt_classes = torch.cat([x.gt_classes for x in non_empty]).to(device=device, dtype=torch.long)
        gt_keypoints = torch.cat([x.gt_keypoints.tensor for x in non_empty])
        batch_ids = torch.tensor(batch_ids, device=device)
        point_limits = torch.tensor(point_limits, dtype=torch.float32, device=device)
        joint_ids = torch.arange(num_keypoints, device=device)

        # people, with the exact formulas of the per-object version.
        centers = (gt_boxes[:, :2] + gt_boxes[:, 2:]) / (2 * stride)
        centers_int = centers.long()
        box_wh = (gt_boxes[:, 2:] - gt_boxes[:, :2]).double() / stride
        radius = gaussian_radius(box_wh[:, 1], box_wh[:, 0], min_overlap=0.3).long().clamp(min=0)
        visible = gt_keypoints[..., 2] > 0
        box_enabled = visible.any(dim=1) | self.supervise_boxes_without_keypoints

        # joints, (G, K): labeled and inside the valid image area.
        points = gt_keypoints[..., :2] / stride
        valid = visible & (points >= 0).all(dim=-1) & (points < point_limits[:, None]).all(dim=-1)
        points_int = torch.where(valid[..., None], points, 0).long()

        # the only host sync: a common window size for every Gaussian.
        max_radius = min(int(radius.max()), max(feat_h, feat_w) - 1)
        draw_gaussian_targets(heatmap_target, batch_ids * num_classes + gt_classes, centers_int, radius, None, max_radius)
        joint_map_ids = (batch_ids[:, None] * num_keypoints + joint_ids).flatten()
        joint_radius = radius[:, None].expand(-1, num_keypoints).flatten()
        draw_gaussian_targets(keypoint_heatmap_target, joint_map_ids, points_int.flatten(0, 1), joint_radius, valid.flatten(), max_radius)

        # the last person owns all regression targets of a shared center cell, as a sequential loop would.
        num_cells = batch_size * feat_h * feat_w
        cells = (batch_ids * feat_h + centers_int[:, 1]) * feat_w + centers_int[:, 0]
        gt_ids = torch.arange(cells.shape[0], device=device)
        winner = torch.full([num_cells], -1, device=device).scatter_reduce_(0, cells, gt_ids, "amax")[cells]
        index = (batch_ids, slice(None), centers_int[:, 1], centers_int[:, 0])
        wh_target[index] = box_wh[winner].float()
        offset_target[index] = (centers - centers_int)[winner]
        wh_offset_target_weight[index] = box_enabled.float()[winner, None]
        keypoint_target[index] = torch.where(valid[..., None], points - centers_int[:, None], 0).flatten(1)[winner]
        keypoint_target_weight[index] = valid.float().repeat_interleave(2, dim=1)[winner]

        # joint types share one two-channel local-offset map; the last joint written to a cell owns it.
        # invalid joints go to an extra dummy cell, dropped at the end.
        point_cells = (batch_ids[:, None] * feat_h + points_int[..., 1]) * feat_w + points_int[..., 0]
        point_cells = torch.where(valid, point_cells, num_cells).flatten()
        point_ids = torch.arange(point_cells.shape[0], device=device)
        point_winner = torch.full([num_cells + 1], -1, device=device).scatter_reduce_(0, point_cells, point_ids, "amax")[point_cells]
        offset_buffer = torch.zeros([num_cells + 1, 2], device=device)
        offset_buffer[point_cells] = (points - points_int).flatten(0, 1)[point_winner]
        weight_buffer = torch.zeros([num_cells + 1], device=device)
        weight_buffer[point_cells] = 1
        keypoint_offset_target.copy_(offset_buffer[:-1].view(batch_size, feat_h, feat_w, 2).permute(0, 3, 1, 2))
        keypoint_offset_target_weight.copy_(weight_buffer[:-1].view(batch_size, 1, feat_h, feat_w).expand(-1, 2, -1, -1))

        avg_factor = heatmap_target.eq(1).sum().clamp(min=1)
        return target_result, avg_factor

    def inference(self, heatmap, wh, offset, keypoint, keypoint_heatmap, keypoint_offset, image_sizes):
        boxes, scores, labels, keypoints = self._decode_heatmap(heatmap, wh, offset, keypoint, keypoint_heatmap, keypoint_offset)
        results = []
        for batch_id, image_size in enumerate(image_sizes):
            keep = scores[batch_id] > self.test_score_threshold
            result = Instances(image_size)
            result.pred_boxes = Boxes(boxes[batch_id, keep])
            result.scores = scores[batch_id, keep]
            result.pred_classes = labels[batch_id, keep]
            result.pred_keypoints = keypoints[batch_id, keep]
            results.append(result)
        return results

    def _decode_heatmap(self, heatmap, wh, offset, keypoint, keypoint_heatmap, keypoint_offset):
        """
        Decode batched top-k centers, then refine joints with their heatmaps.
        """
        batch_size, _, feat_h, feat_w = heatmap.shape
        heatmap = pseudo_nms(heatmap.float(), kernel_size=self.test_local_maximum_kernel)
        topk = min(self.test_topk, self.num_classes * feat_h * feat_w)
        scores, indices, labels, ys, xs = get_topk_from_heatmap(heatmap, topk)
        wh = transpose_and_gather_feat(wh.float(), indices)
        offset = transpose_and_gather_feat(offset.float(), indices)
        keypoints = transpose_and_gather_feat(keypoint.float(), indices).reshape(batch_size, topk, self.num_keypoints, 2)

        # Keypoint regression is relative to the integer center, before box offsets.
        keypoints = keypoints + torch.stack((xs, ys), dim=-1).unsqueeze(2)
        xs = xs + offset[..., 0]
        ys = ys + offset[..., 1]
        tl_x = xs - wh[..., 0] / 2
        tl_y = ys - wh[..., 1] / 2
        br_x = xs + wh[..., 0] / 2
        br_y = ys + wh[..., 1] / 2
        boxes = torch.stack((tl_x, tl_y, br_x, br_y), dim=-1)

        keypoint_heatmap = pseudo_nms(keypoint_heatmap.float(), kernel_size=self.test_local_maximum_kernel)
        keypoints = self._refine_keypoints(keypoints, boxes, keypoint_heatmap, keypoint_offset.float())
        keypoints = torch.cat((keypoints * self.stride, torch.ones_like(keypoints[..., :1])), dim=-1)
        return boxes * self.stride, scores, labels, keypoints

    def _refine_keypoints(self, keypoints, boxes, heatmap, offset):
        batch_size, _, feat_h, feat_w = heatmap.shape
        topk = min(self.test_topk, feat_h * feat_w)
        peak_scores, indices = torch.topk(heatmap.flatten(2), topk, dim=2)
        peak_xs = (indices % feat_w).float()
        peak_ys = (indices // feat_w).float()
        peak_offsets = transpose_and_gather_feat(offset, indices.reshape(batch_size, -1)).reshape(batch_size, self.num_keypoints, topk, 2)
        candidates = torch.stack((peak_xs, peak_ys), dim=-1) + peak_offsets
        candidates = candidates.masked_fill((peak_scores <= 0.1).unsqueeze(-1), -10000)

        # For each regressed joint, select its nearest heatmap peak.
        regressed = keypoints.permute(0, 2, 1, 3)
        distances = (regressed.unsqueeze(3) - candidates.unsqueeze(2)).square().sum(dim=-1).sqrt()
        min_distance, nearest_indices = distances.min(dim=3)
        nearest = candidates.gather(2, nearest_indices.unsqueeze(-1).expand(-1, -1, -1, 2)).permute(0, 2, 1, 3)
        min_distance = min_distance.transpose(1, 2)

        inside_x = (nearest[..., 0] >= boxes[:, :, None, 0]) & (nearest[..., 0] <= boxes[:, :, None, 2])
        inside_y = (nearest[..., 1] >= boxes[:, :, None, 1]) & (nearest[..., 1] <= boxes[:, :, None, 3])
        max_size = (boxes[..., 2:] - boxes[..., :2]).amax(dim=-1)
        valid_peak = inside_x & inside_y & (min_distance <= max_size.unsqueeze(-1) * 0.3)
        return torch.where(valid_peak.unsqueeze(-1), nearest, keypoints)


def draw_gaussian_targets(
    heatmap: torch.Tensor,
    map_ids: torch.Tensor,
    centers: torch.Tensor,
    radius: torch.Tensor,
    mask: torch.Tensor | None,
    max_radius: int,
):
    """
    Merge one (2r+1)^2 Gaussian window per point into a (N, C, H, W) heatmap, in place, by max.

    Args:
        map_ids: (P,) flat index into the N * C maps.
        centers: (P, 2) integer (x, y) centers.
        radius: (P,) integer radius of each Gaussian.
        mask: (P,) points to draw, or None for all.
        max_radius: common window radius, at least ``radius.max()``.
    """
    _, _, height, width = heatmap.shape
    device = heatmap.device

    # (P, S, S) windows around every center, S = 2 * max_radius + 1.
    shifts = torch.arange(-max_radius, max_radius + 1, device=device)
    xs = centers[:, 0, None] + shifts
    ys = centers[:, 1, None] + shifts
    keep_x = (shifts.abs() <= radius[:, None]) & (xs >= 0) & (xs < width)
    keep_y = (shifts.abs() <= radius[:, None]) & (ys >= 0) & (ys < height)
    if mask is not None:
        keep_x &= mask[:, None]

    shifts = shifts.float()
    neg_dist = -(shifts.square()[None, :] + shifts.square()[:, None])
    # same rounding as dividing a float32 tensor by the Python float 2 * sigma^2: CUDA multiplies
    # by the reciprocal computed in double, CPU divides by the value cast to float32.
    denom = 2 * ((2 * radius + 1).double() / 6) * ((2 * radius + 1).double() / 6)
    if device.type == "cuda":
        gaussian = neg_dist * (1 / denom).float()[:, None, None]
    else:
        gaussian = neg_dist / denom.float()[:, None, None]
    gaussian = gaussian.exp_()
    keep = keep_y[:, :, None] & keep_x[:, None, :] & (gaussian >= torch.finfo(gaussian.dtype).eps)
    gaussian = gaussian.masked_fill_(~keep, 0)

    # dropped positions are clamped onto the map; they hold 0 and the heatmap is >= 0, so max ignores them.
    xs = xs.clamp(0, width - 1)
    ys = ys.clamp(0, height - 1)
    index = (map_ids[:, None, None] * height + ys[:, :, None]) * width + xs[:, None, :]
    heatmap.view(-1).scatter_reduce_(0, index.flatten(), gaussian.flatten(), "amax")
    return heatmap


def get_topk_from_heatmap(heatmap: torch.Tensor, topk: int):
    """
    Return scores, spatial indices, classes and coordinates for each image.
    """
    _, _, height, width = heatmap.shape
    scores, indices = torch.topk(heatmap.flatten(1), topk)
    labels = indices // (height * width)
    indices = indices % (height * width)
    ys = (indices // width).float()
    xs = (indices % width).float()
    return scores, indices, labels, ys, xs


def transpose_and_gather_feat(features: torch.Tensor, indices: torch.Tensor):
    """
    Select spatial features with indices of shape (batch_size, num_points).
    """
    batch_size, channels, _, _ = features.shape
    features = features.permute(0, 2, 3, 1).reshape(batch_size, -1, channels)
    return features.gather(1, indices.unsqueeze(-1).expand(-1, -1, channels))
