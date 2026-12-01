from vitdet.model_zoo import get_config

dataloader = get_config("common/data/coco_detection.py").dataloader

model = get_config("common/models/cascade_rcnn_vitdet_base.py").model

optimizer = get_config("common/optim.py").AdamW

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_100epoch

train = get_config("common/train.py").train
train.init_checkpoint = "detectron2://ImageNet/MAE/ViT-Base"
train.output_dir = "./output/cascade_rcnn_vitdet_base_100e_coco_detection"
