from overdrive.model_zoo import get_config

model = get_config("common/models/keypoint_rcnn.py").model

dataloader = get_config("common/data/coco_keypoint.py").dataloader

optimizer = get_config("common/optim.py").SGD

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_1x_iteration

train = get_config("common/train.py").train_iteration
train.best_checkpointer.val_metric = "keypoints/AP"
train.init_checkpoint = "torchvision://ImageNet/ResNet-50"
train.output_dir = "./output/keypoint_rcnn_resnet50_fpn_1x_coco_keypoint"
