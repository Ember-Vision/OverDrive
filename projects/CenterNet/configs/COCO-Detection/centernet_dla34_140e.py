from overdrive.config import LazyCall as L
from overdrive.layers import ShapeSpec
from overdrive.modeling.backbone import DLA

from centernet.model_zoo import get_config
from centernet.modeling.neck import CenterNetDLANeck

model = get_config("common/models/centernet.py").model
model.backbone = L(DLA.build)(
    name="DLA-34",
    out_features=["level2", "level3", "level4", "level5"],
)
model.neck = L(CenterNetDLANeck)(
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
)
model.box_head.channels = 256

dataloader = get_config("common/data/coco_detection.py").dataloader

optimizer = get_config("common/optim.py").SGD

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_140e

train = get_config("common/train.py").train
train.init_checkpoint = "timm://ImageNet/DLA-34"
train.output_dir = "./output/centernet_dla34_140e_coco_detection"
