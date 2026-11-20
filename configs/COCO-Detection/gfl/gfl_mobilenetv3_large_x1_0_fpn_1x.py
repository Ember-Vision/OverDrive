from overdrive.config import LazyCall as L
from overdrive.layers import ShapeSpec
from overdrive.modeling.backbone import MobileNetV3
from .gfl_resnet50_fpn_1x import dataloader
from .gfl_resnet50_fpn_1x import lr_multiplier
from .gfl_resnet50_fpn_1x import model
from .gfl_resnet50_fpn_1x import optimizer
from .gfl_resnet50_fpn_1x import train

model.backbone = L(MobileNetV3.build)(
    name="MobileNet-V3-Large-x1.0",
    out_features=["stage3", "stage4", "stage5"],
    freeze_at=0,
)
model.neck.input_shape = {
    "stage3": ShapeSpec(channels=40, stride=8),
    "stage4": ShapeSpec(channels=112, stride=16),
    "stage5": ShapeSpec(channels=160, stride=32),
}
model.neck.out_channels = 128
model.box_head.input_shape = {
    "p3": ShapeSpec(channels=128, stride=8),
    "p4": ShapeSpec(channels=128, stride=16),
    "p5": ShapeSpec(channels=128, stride=32),
    "p6": ShapeSpec(channels=128, stride=64),
    "p7": ShapeSpec(channels=128, stride=128),
}
model.box_head.conv_dims = [128, 128]

train.init_checkpoint = "torchvision://ImageNet/MobileNet-V3-Large-x1.0"
train.output_dir = "./output/gfl_mobilenetv3_large_x1_0_fpn_1x_coco_detection"
