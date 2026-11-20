# FCOS

> [FCOS: Fully Convolutional One-Stage Object Detection](https://arxiv.org/abs/1904.01355)

FCOS is an anchor-free, fully convolutional detector that predicts class scores and distances to box edges at each feature-map location.

## Model Zoo

### COCO Detection

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV2-x1.0 | 1x |  |  |  |  |  |  | [config](fcos_mobilenetv2_x1_0_fpn_1x.py) | [overdrive://COCO-Detection/FCOS/FCOS-MobileNetV2-x1.0-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/FCOS/FCOS-MobileNetV2-x1.0-FPN-1x.pth) |
| ResNet-50 | 1x | 40.3786 | 59.5184 | 43.5103 | 27.5485 | 44.4223 | 50.3757 | [config](fcos_resnet50_fpn_1x.py) | [overdrive://COCO-Detection/FCOS/FCOS-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/FCOS/FCOS-ResNet-50-FPN-1x.pth) |
| ResNet-50 | 3x | 41.7122 | 60.5262 | 45.2485 | 25.3198 | 45.1836 | 52.4305 | [config](fcos_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/FCOS/FCOS-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/FCOS/FCOS-ResNet-50-FPN-3x.pth) |

### Distillation

We distill the FCOS-MobileNetV2-x1.0-FPN-1x student with PKD using a FCOS-ResNet-50-FPN-3x teacher.

| Role | Model | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Student (no distillation) | FCOS-MobileNetV2-x1.0-FPN-1x | 1x |  |  |  |  |  |  | [config](fcos_mobilenetv2_x1_0_fpn_1x.py) | [overdrive://COCO-Detection/FCOS/FCOS-MobileNetV2-x1.0-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/FCOS/FCOS-MobileNetV2-x1.0-FPN-1x.pth) |
| Teacher | FCOS-ResNet-50-FPN-3x | 3x | 41.7122 | 60.5262 | 45.2485 | 25.3198 | 45.1836 | 52.4305 | [config](fcos_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/FCOS/FCOS-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/FCOS/FCOS-ResNet-50-FPN-3x.pth) |
| Student (after PKD distillation) | FCOS-MobileNetV2-x1.0-FPN-1x-PKD | 1x |  |  |  |  |  |  | [config](distillation/fcos_mobilenetv2_x1_0_fpn_1x_fcos_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/FCOS/FCOS-MobileNetV2-x1.0-FPN-1x-Distillation](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/FCOS/FCOS-MobileNetV2-x1.0-FPN-1x-Distillation.pth) |
