from functools import partial

from overdrive.layers import ShapeSpec

from vitdet.model_zoo import get_config
from .cascade_mask_rcnn_vitdet_base_100e import dataloader
from .cascade_mask_rcnn_vitdet_base_100e import model
from .cascade_mask_rcnn_vitdet_base_100e import optimizer
from .cascade_mask_rcnn_vitdet_base_100e import train

model.backbone.name = "ViT-Huge"
model.backbone.drop_path_rate = 0.5
model.backbone.window_block_indexes = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 29, 30]
model.backbone.out_features = ["block31"]
model.neck.input_shape = {"block31": ShapeSpec(channels=1280, stride=16)}

optimizer.params.lr_factor_func = partial(optimizer.params.lr_factor_func, lr_decay_rate=0.9, num_layers=32)
optimizer.params.overrides = {}
optimizer.params.weight_decay_norm = None

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_75epoch

train.max_epoch = 75
train.init_checkpoint = "detectron2://ImageNet/MAE/ViT-Huge"
train.output_dir = "./output/cascade_mask_rcnn_vitdet_huge_75e_coco_instance_segmentation"
