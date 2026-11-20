from overdrive.model_zoo import get_config
from .cascade_mask_rcnn_resnet50_fpn_1x import dataloader
from .cascade_mask_rcnn_resnet50_fpn_1x import model
from .cascade_mask_rcnn_resnet50_fpn_1x import optimizer
from .cascade_mask_rcnn_resnet50_fpn_1x import train

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_3x_iteration

train.max_iter = 270000
train.output_dir = "./output/cascade_mask_rcnn_resnet50_fpn_3x_coco_instance_segmentation"
