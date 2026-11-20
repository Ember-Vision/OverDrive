from overdrive.config import LazyCall as L
from overdrive.layers import ShapeSpec
from overdrive.modeling.backbone import MobileNetV2
from .fcos_resnet50_fpn_1x import dataloader
from .fcos_resnet50_fpn_1x import lr_multiplier
from .fcos_resnet50_fpn_1x import model
from .fcos_resnet50_fpn_1x import optimizer
from .fcos_resnet50_fpn_1x import train

model.backbone = L(MobileNetV2.build)(
    name="MobileNet-V2-x1.0",
    norm="BN",
    out_features=["stage3", "stage4", "stage5"],
    freeze_at=0,
)
model.neck.input_shape = {
    "stage3": ShapeSpec(channels=32, stride=8),
    "stage4": ShapeSpec(channels=96, stride=16),
    "stage5": ShapeSpec(channels=320, stride=32),
}
model.neck.out_channels = 96
model.box_head.input_shape = {
    "p3": ShapeSpec(channels=96, stride=8),
    "p4": ShapeSpec(channels=96, stride=16),
    "p5": ShapeSpec(channels=96, stride=32),
    "p6": ShapeSpec(channels=96, stride=64),
    "p7": ShapeSpec(channels=96, stride=128),
}
model.box_head.conv_dims = [96, 96]

train.init_checkpoint = "torchvision://ImageNet/MobileNet-V2-x1.0"
train.output_dir = "./output/fcos_mobilenetv2_x1_0_fpn_1x_coco_detection"
