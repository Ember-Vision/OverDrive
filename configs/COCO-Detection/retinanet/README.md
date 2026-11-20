# RetinaNet

> [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002)

RetinaNet is a dense one-stage detector that uses focal loss to downweight easy examples and address foreground–background imbalance.

## Model Zoo

### COCO Detection

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | 1x | 31.3966 | 49.3496 | 32.9431 | 17.6147 | 34.4776 | 40.5619 | [config](retinanet_resnet18_fpn_1x.py) | [overdrive://COCO-Detection/RetinaNet/RetinaNet-ResNet-18-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RetinaNet/RetinaNet-ResNet-18-FPN-1x.pth) |
| ResNet-50 | 1x | 38.1728 | 57.8208 | 40.7438 | 23.49 | 42.0579 | 48.2488 | [config](retinanet_resnet50_fpn_1x.py) | [overdrive://COCO-Detection/RetinaNet/RetinaNet-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RetinaNet/RetinaNet-ResNet-50-FPN-1x.pth) |
| ResNet-50 | 3x | 39.3286 | 59.0759 | 42.0472 | 23.9329 | 43.2365 | 50.0062 | [config](retinanet_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/RetinaNet/RetinaNet-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RetinaNet/RetinaNet-ResNet-50-FPN-3x.pth) |
| ResNet-101 | 1x | 41.2641 | 61.376 | 44.6635 | 27.7204 | 46.0552 | 52.3519 | [config](retinanet_resnet101_fpn_1x.py) | [overdrive://COCO-Detection/RetinaNet/RetinaNet-ResNet-101-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RetinaNet/RetinaNet-ResNet-101-FPN-1x.pth) |

### Distillation

We distill the RetinaNet-ResNet-18-FPN-1x student with PKD using a GFL-ResNet-50-FPN-3x teacher.

| Role | Model | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Student (no distillation) | RetinaNet-ResNet-18-FPN-1x | 1x | 31.3966 | 49.3496 | 32.9431 | 17.6147 | 34.4776 | 40.5619 | [config](retinanet_resnet18_fpn_1x.py) | [overdrive://COCO-Detection/RetinaNet/RetinaNet-ResNet-18-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RetinaNet/RetinaNet-ResNet-18-FPN-1x.pth) |
| Teacher | GFL-ResNet-50-FPN-3x | 3x | 43.6263 | 62.242 | 47.1645 | 26.8574 | 47.1404 | 55.772 | [config](../gfl/gfl_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/GFL/GFL-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/GFL/GFL-ResNet-50-FPN-3x.pth) |
| Student (after PKD distillation) | RetinaNet-ResNet-18-FPN-1x-PKD | 1x |  |  |  |  |  |  | [config](distillation/retinanet_resnet18_fpn_1x_gfl_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/RetinaNet/RetinaNet-ResNet-18-FPN-1x-Distillation](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RetinaNet/RetinaNet-ResNet-18-FPN-1x-Distillation.pth) |
