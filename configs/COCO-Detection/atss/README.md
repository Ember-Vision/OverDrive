# ATSS

> [Bridging the Gap Between Anchor-based and Anchor-free Detection via Adaptive Training Sample Selection](https://arxiv.org/abs/1912.02424)

ATSS selects positive training samples using an adaptive IoU threshold computed separately for each ground-truth object.

## Model Zoo

### COCO Detection

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 1x | 40.7627 | 59.1387 | 44.2211 | 26.2074 | 44.7752 | 51.1572 | [config](atss_resnet50_fpn_1x.py) | [overdrive://COCO-Detection/ATSS/ATSS-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ATSS/ATSS-ResNet-50-FPN-1x.pth) |
| ResNet-50 | 3x | 42.457 | 60.8828 | 46.0927 | 27.3587 | 46.1434 | 53.5676 | [config](atss_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/ATSS/ATSS-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ATSS/ATSS-ResNet-50-FPN-3x.pth) |

### Distillation

We distill the ATSS-ResNet-50-FPN-1x student with PKD using a Cascade-R-CNN-ResNet-101-FPN-1x teacher.

| Role | Model | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Student (no distillation) | ATSS-ResNet-50-FPN-1x | 1x | 40.7627 | 59.1387 | 44.2211 | 26.2074 | 44.7752 | 51.1572 | [config](atss_resnet50_fpn_1x.py) | [overdrive://COCO-Detection/ATSS/ATSS-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ATSS/ATSS-ResNet-50-FPN-1x.pth) |
| Teacher | Cascade-R-CNN-ResNet-101-FPN-1x | 1x | 44.3376 | 62.0596 | 48.1541 | 26.524 | 47.9495 | 57.3383 | [config](../cascade_rcnn/cascade_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-101-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-101-FPN-1x.pth) |
| Student (after PKD distillation) | ATSS-ResNet-50-FPN-1x-PKD | 1x |  |  |  |  |  |  | [config](distillation/atss_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-Detection/ATSS/ATSS-ResNet-50-FPN-1x-Distillation](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ATSS/ATSS-ResNet-50-FPN-1x-Distillation.pth) |
