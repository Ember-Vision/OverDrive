from overdrive.layers import ShapeSpec
from .retinanet_resnet50_fpn_1x import dataloader
from .retinanet_resnet50_fpn_1x import lr_multiplier
from .retinanet_resnet50_fpn_1x import model
from .retinanet_resnet50_fpn_1x import optimizer
from .retinanet_resnet50_fpn_1x import train

model.backbone.name = "ResNet-18"
model.neck.input_shape = {
    "res3": ShapeSpec(channels=128, stride=8),
    "res4": ShapeSpec(channels=256, stride=16),
    "res5": ShapeSpec(channels=512, stride=32),
}
model.neck.top_block.in_channels = 512

train.init_checkpoint = "torchvision://ImageNet/ResNet-18"
train.output_dir = "./output/retinanet_resnet18_fpn_1x_coco_detection"
