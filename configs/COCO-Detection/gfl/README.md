# GFL

> [Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection](https://arxiv.org/abs/2006.04388)

GFL encodes localization quality in class scores and predicts a distance distribution for each bounding-box edge.

## Model Zoo

### COCO Detection

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV3-Large-x1.0 | 1x |  |  |  |  |  |  | [config](gfl_mobilenetv3_large_x1_0_fpn_1x.py) | [overdrive://COCO-Detection/GFL/GFL-MobileNetV3-Large-x1.0-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/GFL/GFL-MobileNetV3-Large-x1.0-FPN-1x.pth) |
| ResNet-50 | 1x | 41.9729 | 60.3005 | 45.4819 | 25.7918 | 46.3899 | 53.9184 | [config](gfl_resnet50_fpn_1x.py) | [overdrive://COCO-Detection/GFL/GFL-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/GFL/GFL-ResNet-50-FPN-1x.pth) |
| ResNet-50 | 3x | 43.6263 | 62.242 | 47.1645 | 26.8574 | 47.1404 | 55.772 | [config](gfl_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/GFL/GFL-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/GFL/GFL-ResNet-50-FPN-3x.pth) |

### Distillation

**GFL-MobileNetV3-Large-x1.0-FPN-1x**

We distill the GFL-MobileNetV3-Large-x1.0-FPN-1x student with PKD, CWD, and KL using a GFL-ResNet-50-FPN-3x teacher.

| Role | Model | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Student (no distillation) | GFL-MobileNetV3-Large-x1.0-FPN-1x | 1x |  |  |  |  |  |  | [config](gfl_mobilenetv3_large_x1_0_fpn_1x.py) | [overdrive://COCO-Detection/GFL/GFL-MobileNetV3-Large-x1.0-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/GFL/GFL-MobileNetV3-Large-x1.0-FPN-1x.pth) |
| Teacher | GFL-ResNet-50-FPN-3x | 3x | 43.6263 | 62.242 | 47.1645 | 26.8574 | 47.1404 | 55.772 | [config](gfl_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/GFL/GFL-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/GFL/GFL-ResNet-50-FPN-3x.pth) |
| Student (after PKD, CWD, and KL distillation) | GFL-MobileNetV3-Large-x1.0-FPN-1x-PKD-CWD-KL | 1x |  |  |  |  |  |  | [config](distillation/gfl_mobilenetv3_large_x1_0_fpn_1x_gfl_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/GFL/GFL-MobileNetV3-Large-x1.0-FPN-1x-Distillation](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/GFL/GFL-MobileNetV3-Large-x1.0-FPN-1x-Distillation.pth) |

**GFL-ResNet-50-FPN-1x**

We distill the GFL-ResNet-50-FPN-1x student with PKD using a Cascade-R-CNN-ResNet-101-FPN-1x teacher.

| Role | Model | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Student (no distillation) | GFL-ResNet-50-FPN-1x | 1x | 41.9729 | 60.3005 | 45.4819 | 25.7918 | 46.3899 | 53.9184 | [config](gfl_resnet50_fpn_1x.py) | [overdrive://COCO-Detection/GFL/GFL-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/GFL/GFL-ResNet-50-FPN-1x.pth) |
| Teacher | Cascade-R-CNN-ResNet-101-FPN-1x | 1x | 44.3376 | 62.0596 | 48.1541 | 26.524 | 47.9495 | 57.3383 | [config](../cascade_rcnn/cascade_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-101-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-101-FPN-1x.pth) |
| Student (after PKD distillation) | GFL-ResNet-50-FPN-1x-PKD | 1x |  |  |  |  |  |  | [config](distillation/gfl_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-Detection/GFL/GFL-ResNet-50-FPN-1x-Distillation](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/GFL/GFL-ResNet-50-FPN-1x-Distillation.pth) |
