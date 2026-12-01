from functools import partial

from overdrive.layers import ShapeSpec

from .cascade_mask_rcnn_vitdet_base_100e import dataloader
from .cascade_mask_rcnn_vitdet_base_100e import lr_multiplier
from .cascade_mask_rcnn_vitdet_base_100e import model
from .cascade_mask_rcnn_vitdet_base_100e import optimizer
from .cascade_mask_rcnn_vitdet_base_100e import train

model.backbone.name = "ViT-Large"
model.backbone.drop_path_rate = 0.4
model.backbone.window_block_indexes = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22]
model.backbone.out_features = ["block23"]
model.neck.input_shape = {"block23": ShapeSpec(channels=1024, stride=16)}

optimizer.params.lr_factor_func = partial(optimizer.params.lr_factor_func, lr_decay_rate=0.8, num_layers=24)

train.init_checkpoint = "detectron2://ImageNet/MAE/ViT-Large"
train.output_dir = "./output/cascade_mask_rcnn_vitdet_large_100e_coco_instance_segmentation"
