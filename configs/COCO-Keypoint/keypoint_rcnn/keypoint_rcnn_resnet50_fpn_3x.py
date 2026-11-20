from overdrive.model_zoo import get_config
from .keypoint_rcnn_resnet50_fpn_1x import dataloader
from .keypoint_rcnn_resnet50_fpn_1x import model
from .keypoint_rcnn_resnet50_fpn_1x import optimizer
from .keypoint_rcnn_resnet50_fpn_1x import train

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_3x_iteration

train.max_iter = 270000
train.output_dir = "./output/keypoint_rcnn_resnet50_fpn_3x_coco_keypoint"
