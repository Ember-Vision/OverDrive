from overdrive.config import LazyCall as L
from overdrive.layers import ShapeSpec
from overdrive.modeling.anchor_generator import AnchorGenerator
from overdrive.modeling.box_coder import DeltaXYWHBoxCoder
from overdrive.modeling.dense_head import RPNHead
from overdrive.modeling.loss import BCEWithLogitsLoss
from overdrive.modeling.loss import CrossEntropyLoss
from overdrive.modeling.loss import SmoothL1Loss
from overdrive.modeling.matcher import MaxIoUMatcher
from overdrive.modeling.meta_arch import CascadeMaskRCNN
from overdrive.modeling.neck import SimpleFPN
from overdrive.modeling.neck.fpn import LastLevelMaxPool
from overdrive.modeling.pooler import ROIPooler
from overdrive.modeling.roi_head import CascadeROIHead
from overdrive.modeling.roi_head.box_head import ConvFCBoxHead
from overdrive.modeling.roi_head.mask_head import FCNMaskHead
from overdrive.modeling.sampler import RandomSampler

from vitdet.model_zoo import get_config
from vitdet.modeling.backbone.vit import ViT

constants = get_config("common/data/constants.py").constants

model = L(CascadeMaskRCNN)(
    backbone=L(ViT.build)(
        name="ViT-Base",
        img_size=1024,
        patch_size=16,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_path_rate=0.1,
        norm={"name": "LN", "eps": 1e-6},
        activation="GELU",
        use_abs_pos=True,
        use_rel_pos=True,
        rel_pos_zero_init=True,
        window_size=14,
        global_block_idxs=[2, 5, 8, 11],
        use_checkpoint=False,
        pretrain_img_size=224,
        pretrain_use_cls_token=True,
        out_features=["block11"],
        freeze_at=0,
        pad_size=1024,
    ),
    neck=L(SimpleFPN)(
        input_shape={"block11": ShapeSpec(channels=768, stride=16)},
        in_features="${..backbone.out_features}",
        out_channels=256,
        scale_factors=[4.0, 2.0, 1.0, 0.5],
        top_block=L(LastLevelMaxPool)(in_feature="p5"),
        norm={"name": "LN2d", "eps": 1e-6},
    ),
    rpn_head=L(RPNHead)(
        input_shape={
            "p2": ShapeSpec(channels=256, stride=4),
            "p3": ShapeSpec(channels=256, stride=8),
            "p4": ShapeSpec(channels=256, stride=16),
            "p5": ShapeSpec(channels=256, stride=32),
            "p6": ShapeSpec(channels=256, stride=64),
        },
        in_features=["p2", "p3", "p4", "p5", "p6"],
        conv_dims=[-1, -1],
        anchor_generator=L(AnchorGenerator)(
            sizes=[[32], [64], [128], [256], [512]],
            aspect_ratios=[0.5, 1.0, 2.0],
            strides=[4, 8, 16, 32, 64],
            offset=0.0,
        ),
        box_coder=L(DeltaXYWHBoxCoder)(weights=[1.0, 1.0, 1.0, 1.0]),
        matcher=L(MaxIoUMatcher)(
            pos_iou_threshold=0.7,
            neg_iou_threshold=0.3,
            allow_low_quality_matches=True,
        ),
        sampler=L(RandomSampler)(
            num_samples=256,
            positive_fraction=0.5,
        ),
        loss_cls=L(BCEWithLogitsLoss)(
            reduction="sum",
            loss_weight=1.0,
        ),
        loss_reg=L(SmoothL1Loss)(
            beta=0,
            reduction="sum",
            loss_weight=1.0,
        ),
        reg_decoded_box=False,
        pre_nms_topk=(2000, 1000),
        post_nms_topk=(1000, 1000),
        nms_cfg={
            "nms_threshold": 0.7,
            "class_agnostic": False,
        },
    ),
    roi_head=L(CascadeROIHead)(
        box_in_features=["p2", "p3", "p4", "p5"],
        box_pooler=L(ROIPooler)(
            output_size=7,
            scales=(1.0 / 4, 1.0 / 8, 1.0 / 16, 1.0 / 32),
            sampling_ratio=0,
            pooler_type="ROIAlignV2",
        ),
        box_heads=[
            L(ConvFCBoxHead)(
                input_shape=ShapeSpec(channels=256, height=7, width=7),
                conv_dims=[256, 256, 256, 256],
                fc_dims=[1024],
                norm={"name": "LN2d", "eps": 1e-6},
                num_classes="${...num_classes}",
                box_coder=L(DeltaXYWHBoxCoder)(weights=[10, 10, 5, 5]),
                loss_cls=L(CrossEntropyLoss)(
                    loss_weight=1.0,
                    reduction="mean",
                ),
                loss_reg=L(SmoothL1Loss)(
                    beta=0,
                    reduction="sum",
                    loss_weight=1.0,
                ),
                reg_decoded_box=False,
                cls_agnostic_box_reg=True,
                test_score_threshold=0.05,
                nms_cfg={
                    "nms_threshold": 0.5,
                    "class_agnostic": False,
                },
                max_detections_per_image=100,
            ),
            L(ConvFCBoxHead)(
                input_shape=ShapeSpec(channels=256, height=7, width=7),
                conv_dims=[256, 256, 256, 256],
                fc_dims=[1024],
                norm={"name": "LN2d", "eps": 1e-6},
                num_classes="${...num_classes}",
                box_coder=L(DeltaXYWHBoxCoder)(weights=[20, 20, 10, 10]),
                loss_cls=L(CrossEntropyLoss)(
                    loss_weight=1.0,
                    reduction="mean",
                ),
                loss_reg=L(SmoothL1Loss)(
                    beta=0,
                    reduction="sum",
                    loss_weight=1.0,
                ),
                reg_decoded_box=False,
                cls_agnostic_box_reg=True,
                test_score_threshold=0.05,
                nms_cfg={
                    "nms_threshold": 0.5,
                    "class_agnostic": False,
                },
                max_detections_per_image=100,
            ),
            L(ConvFCBoxHead)(
                input_shape=ShapeSpec(channels=256, height=7, width=7),
                conv_dims=[256, 256, 256, 256],
                fc_dims=[1024],
                norm={"name": "LN2d", "eps": 1e-6},
                num_classes="${...num_classes}",
                box_coder=L(DeltaXYWHBoxCoder)(weights=[30, 30, 15, 15]),
                loss_cls=L(CrossEntropyLoss)(
                    loss_weight=1.0,
                    reduction="mean",
                ),
                loss_reg=L(SmoothL1Loss)(
                    beta=0,
                    reduction="sum",
                    loss_weight=1.0,
                ),
                reg_decoded_box=False,
                cls_agnostic_box_reg=True,
                test_score_threshold=0.05,
                nms_cfg={
                    "nms_threshold": 0.5,
                    "class_agnostic": False,
                },
                max_detections_per_image=100,
            ),
        ],
        mask_in_features=["p2", "p3", "p4", "p5"],
        mask_pooler=L(ROIPooler)(
            output_size=14,
            scales=(1.0 / 4, 1.0 / 8, 1.0 / 16, 1.0 / 32),
            sampling_ratio=0,
            pooler_type="ROIAlignV2",
        ),
        mask_head=L(FCNMaskHead)(
            input_shape=ShapeSpec(channels=256, height=14, width=14),
            conv_dims=[256, 256, 256, 256, 256],
            norm={"name": "LN2d", "eps": 1e-6},
            num_classes="${..num_classes}",
            loss_mask=L(BCEWithLogitsLoss)(
                loss_weight=1.0,
                reduction="mean",
            ),
        ),
        num_classes=80,
        train_on_pred_boxes=False,
        matchers=[
            L(MaxIoUMatcher)(
                pos_iou_threshold=0.5,
                neg_iou_threshold=0.5,
                allow_low_quality_matches=False,
            ),
            L(MaxIoUMatcher)(
                pos_iou_threshold=0.6,
                neg_iou_threshold=0.6,
                allow_low_quality_matches=False,
            ),
            L(MaxIoUMatcher)(
                pos_iou_threshold=0.7,
                neg_iou_threshold=0.7,
                allow_low_quality_matches=False,
            ),
        ],
        sampler=L(RandomSampler)(
            num_samples=512,
            positive_fraction=0.25,
        ),
        proposal_append_gt=True,
    ),
    pixel_mean=constants.imagenet_rgb256_mean,
    pixel_std=constants.imagenet_rgb256_std,
)
