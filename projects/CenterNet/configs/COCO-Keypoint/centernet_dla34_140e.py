from centernet.model_zoo import get_config

model = get_config("common/models/centernet_keypoint.py").model

dataloader = get_config("common/data/coco_keypoint.py").dataloader

optimizer = get_config("common/optim.py").SGD

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_140e

train = get_config("common/train.py").train
train.best_checkpointer.val_metric = "keypoints/AP"
train.init_checkpoint = "timm://ImageNet/DLA-34"
train.output_dir = "./output/centernet_dla34_140e_coco_keypoint"
