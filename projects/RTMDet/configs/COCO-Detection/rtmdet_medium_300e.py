from rtmdet.model_zoo import get_config
from .rtmdet_large_300e import dataloader
from .rtmdet_large_300e import lr_multiplier
from .rtmdet_large_300e import optimizer
from .rtmdet_large_300e import train

model = get_config("common/models/rtmdet_medium.py").model

train.output_dir = "./output/rtmdet_medium_300e_coco_detection"
