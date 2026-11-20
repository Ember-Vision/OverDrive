from .keypoint_rcnn_resnet50_fpn_1x import dataloader
from .keypoint_rcnn_resnet50_fpn_1x import lr_multiplier
from .keypoint_rcnn_resnet50_fpn_1x import model
from .keypoint_rcnn_resnet50_fpn_1x import optimizer
from .keypoint_rcnn_resnet50_fpn_1x import train

model.backbone.name = "ResNet-101"

train.init_checkpoint = "torchvision://ImageNet/ResNet-101"
train.output_dir = "./output/keypoint_rcnn_resnet101_fpn_1x_coco_keypoint"
