from collections.abc import Mapping
from typing import Any

import torch
from torchvision.ops import boxes as box_ops

__all__ = ["batched_nms"]


def batched_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    idxs: torch.Tensor | None = None,
    nms_cfg: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """
    Apply per-category or class-agnostic NMS with float32 inputs.

    Args:
        boxes (Tensor[N, 4]): boxes where NMS will be performed.
        scores (Tensor[N]): scores for each box.
        idxs (Tensor[N]): Group ID for each box, such as a class or feature level.
            May be omitted when class_agnostic is True.
        nms_cfg: NMS options. nms_threshold is the IoU threshold (default 0.5).
            class_agnostic=True suppresses across groups (default False). Other keys are ignored.

    Returns:
        Indices of the retained boxes in descending score order.
    """
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"Expected boxes to have shape (N, 4), got {tuple(boxes.shape)}")

    if nms_cfg is None:
        nms_cfg = {}
    elif not isinstance(nms_cfg, Mapping):
        raise TypeError("nms_cfg must be a mapping with NMS options")

    iou_threshold = nms_cfg.get("nms_threshold", 0.5)

    # FP16 lacks range for category offsets; NMS requires matching input dtypes.
    boxes = boxes.float()
    scores = scores.float()
    if nms_cfg.get("class_agnostic", False):
        return box_ops.nms(boxes, scores, iou_threshold)

    if idxs is None:
        raise ValueError("idxs is required when class_agnostic is False")

    return box_ops.batched_nms(boxes, scores, idxs, iou_threshold)
