from .cascade_mask_rcnn_resnet50_fpn_1x import dataloader
from .cascade_mask_rcnn_resnet50_fpn_1x import lr_multiplier
from .cascade_mask_rcnn_resnet50_fpn_1x import model
from .cascade_mask_rcnn_resnet50_fpn_1x import optimizer
from .cascade_mask_rcnn_resnet50_fpn_1x import train

model.backbone.name = "ResNet-101"

train.init_checkpoint = "torchvision://ImageNet/ResNet-101"
train.output_dir = "./output/cascade_mask_rcnn_resnet101_fpn_1x_coco_instance_segmentation"
