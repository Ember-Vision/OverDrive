from overdrive.config import LazyCall as L
from overdrive.solver import MultiStepParamScheduler
from .detr_resnet50_500e import dataloader
from .detr_resnet50_500e import model
from .detr_resnet50_500e import optimizer
from .detr_resnet50_500e import train

lr_multiplier = L(MultiStepParamScheduler)(
    values=[1.0, 0.1],
    milestones=[200],
    begin=0,
    end=300,
    by="epoch",
)

train.max_epoch = 300
train.output_dir = "./output/detr_resnet50_300e_coco_detection"
