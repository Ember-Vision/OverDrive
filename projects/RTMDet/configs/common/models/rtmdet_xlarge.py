from overdrive.config import LazyCall as L
from overdrive.layers import ShapeSpec
from overdrive.modeling.anchor_generator import PointGenerator
from overdrive.modeling.backbone import CSPNeXt
from overdrive.modeling.box_coder import DistancePointBoxCoder
from overdrive.modeling.loss import GIoULoss
from overdrive.modeling.loss import QualityFocalLoss
from overdrive.modeling.matcher import DynamicSoftLabelMatcher
from overdrive.modeling.neck import CSPNeXtPAFPN

from rtmdet.model_zoo import get_config
from rtmdet.modeling.dense_head.rtmdet_head import RTMDetHead
from rtmdet.modeling.meta_arch import RTMDet

constants = get_config("common/data/constants.py").constants

model = L(RTMDet)(
    backbone=L(CSPNeXt.build)(
        name="CSPNeXt-XLarge",
        out_features=["stage3", "stage4", "stage5"],
        norm="SyncBN",
        activation="SiLU",
    ),
    neck=L(CSPNeXtPAFPN.build)(
        name="CSPNeXtPAFPN-XLarge",
        input_shape={
            "stage3": ShapeSpec(channels=320, stride=8),
            "stage4": ShapeSpec(channels=640, stride=16),
            "stage5": ShapeSpec(channels=1280, stride=32),
        },
        in_features="${..backbone.out_features}",
        norm="${..backbone.norm}",
        activation="${..backbone.activation}",
    ),
    box_head=L(RTMDetHead)(
        input_shape={
            "p3": ShapeSpec(channels=320, stride=8),
            "p4": ShapeSpec(channels=320, stride=16),
            "p5": ShapeSpec(channels=320, stride=32),
        },
        in_features=["p3", "p4", "p5"],
        num_classes=80,
        conv_dims=[320, 320],
        norm="${..backbone.norm}",
        activation="${..backbone.activation}",
        point_generator=L(PointGenerator)(strides=[8, 16, 32], offset=0),
        box_coder=L(DistancePointBoxCoder)(),
        matcher=L(DynamicSoftLabelMatcher)(soft_center_radius=3.0, topk=13, iou_weight=3.0),
        loss_cls=L(QualityFocalLoss)(beta=2.0, reduction="sum", loss_weight=1.0),
        loss_reg=L(GIoULoss)(reduction="none", eps=1e-6, loss_weight=2.0),
        share_conv=True,
        pred_kernel_size=1,
        test_score_threshold=0.001,
        test_topk_candidates=30000,
        nms_cfg={
            "nms_threshold": 0.65,
            "class_agnostic": False,
        },
        max_detections_per_image=300,
        prior_prob=0.01,
    ),
    pixel_mean=constants.imagenet_bgr256_mean,
    pixel_std=constants.imagenet_bgr256_std,
)
