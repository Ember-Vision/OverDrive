from rtmdet.model_zoo import get_config
from .rtmdet_large_300e import dataloader
from .rtmdet_large_300e import lr_multiplier
from .rtmdet_large_300e import optimizer
from .rtmdet_large_300e import train

model = get_config("common/models/rtmdet_xlarge.py").model

train.output_dir = "./output/rtmdet_xlarge_300e_coco_detection"
