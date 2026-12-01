from functools import partial

from overdrive.config import LazyCall as L
from overdrive.config import instantiate
from overdrive.engine.hook import SwitchDataloaderHook

from rtmdet.model_zoo import get_config

model = get_config("common/models/rtmdet_large.py").model

dataloader = get_config("common/data/coco_detection.py").dataloader

optimizer = get_config("common/optim.py").AdamW

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_300e

train = get_config("common/train.py").train
train.output_dir = "./output/rtmdet_large_300e_coco_detection"
train.custom_hooks = [
    L(SwitchDataloaderHook)(
        switch_step=280,
        dataloader_builder=partial(instantiate, dataloader.train2),
        by="epoch",
    ),
]
