from overdrive.layers import ShapeSpec
from .cascade_mask_rcnn_resnet50_fpn_1x import dataloader
from .cascade_mask_rcnn_resnet50_fpn_1x import lr_multiplier
from .cascade_mask_rcnn_resnet50_fpn_1x import model
from .cascade_mask_rcnn_resnet50_fpn_1x import optimizer
from .cascade_mask_rcnn_resnet50_fpn_1x import train

model.backbone.name = "ResNet-18"
model.neck.input_shape = {
    "res2": ShapeSpec(channels=64, stride=4),
    "res3": ShapeSpec(channels=128, stride=8),
    "res4": ShapeSpec(channels=256, stride=16),
    "res5": ShapeSpec(channels=512, stride=32),
}

train.init_checkpoint = "torchvision://ImageNet/ResNet-18"
train.output_dir = "./output/cascade_mask_rcnn_resnet18_fpn_1x_coco_instance_segmentation"
