from overdrive.model_zoo import get_config
from .panoptic_fpn_resnet50_fpn_1x import dataloader
from .panoptic_fpn_resnet50_fpn_1x import model
from .panoptic_fpn_resnet50_fpn_1x import optimizer
from .panoptic_fpn_resnet50_fpn_1x import train

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_3x_iteration

train.max_iter = 270000
train.output_dir = "./output/panoptic_fpn_resnet50_fpn_3x_coco_panoptic_separated"
