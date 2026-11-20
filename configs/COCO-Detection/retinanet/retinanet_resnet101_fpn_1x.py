from .retinanet_resnet50_fpn_1x import dataloader
from .retinanet_resnet50_fpn_1x import lr_multiplier
from .retinanet_resnet50_fpn_1x import model
from .retinanet_resnet50_fpn_1x import optimizer
from .retinanet_resnet50_fpn_1x import train

model.backbone.name = "ResNet-101"

train.init_checkpoint = "torchvision://ImageNet/ResNet-101"
train.output_dir = "./output/retinanet_resnet101_fpn_1x_coco_detection"
