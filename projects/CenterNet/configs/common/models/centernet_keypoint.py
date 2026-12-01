from overdrive.config import LazyCall as L
from overdrive.layers import ShapeSpec
from overdrive.modeling.backbone import DLA
from overdrive.modeling.loss import GaussianFocalLoss
from overdrive.modeling.loss import L1Loss

from centernet.model_zoo import get_config
from centernet.modeling.dense_head import CenterNetKeypointHead
from centernet.modeling.meta_arch import CenterNetKeypoint
from centernet.modeling.neck import CenterNetDLANeck

constants = get_config("common/data/constants.py").constants

model = L(CenterNetKeypoint)(
    backbone=L(DLA.build)(
        name="DLA-34",
        out_features=["level2", "level3", "level4", "level5"],
    ),
    neck=L(CenterNetDLANeck)(
        input_shape={
            "level2": ShapeSpec(channels=64, stride=4),
            "level3": ShapeSpec(channels=128, stride=8),
            "level4": ShapeSpec(channels=256, stride=16),
            "level5": ShapeSpec(channels=512, stride=32),
        },
        in_features="${..backbone.out_features}",
        conv_op="Conv2d",
        norm="BN",
        activation="ReLU",
    ),
    keypoint_head=L(CenterNetKeypointHead)(
        input_shape={"p2": ShapeSpec(channels=64, stride=4)},
        in_features=["p2"],
        num_classes=1,
        num_keypoints=17,
        channels=256,
        norm="",
        activation="ReLU",
        loss_heatmap=L(GaussianFocalLoss)(
            reduction="sum",
            loss_weight=1.0,
        ),
        loss_wh=L(L1Loss)(
            reduction="sum",
            loss_weight=0.1,
        ),
        loss_offset=L(L1Loss)(
            reduction="sum",
            loss_weight=1.0,
        ),
        loss_keypoint=L(L1Loss)(
            reduction="sum",
            loss_weight=1.0,
        ),
        loss_keypoint_heatmap=L(GaussianFocalLoss)(
            reduction="sum",
            loss_weight=1.0,
        ),
        loss_keypoint_offset=L(L1Loss)(
            reduction="sum",
            loss_weight=1.0,
        ),
        supervise_boxes_without_keypoints=False,
        test_local_maximum_kernel=3,
        test_topk=100,
        test_score_threshold=0.0,
    ),
    pixel_mean=constants.imagenet_rgb256_mean,
    pixel_std=constants.imagenet_rgb256_std,
)
