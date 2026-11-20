from overdrive.model_zoo import get_config

model = get_config("common/models/fcos.py").model

dataloader = get_config("common/data/coco_detection.py").dataloader

optimizer = get_config("common/optim.py").SGD
optimizer.lr = 0.01

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_1x_epoch

train = get_config("common/train.py").train_epoch
train.init_checkpoint = "torchvision://ImageNet/ResNet-50"
train.output_dir = "./output/fcos_resnet50_fpn_1x_coco_detection"
