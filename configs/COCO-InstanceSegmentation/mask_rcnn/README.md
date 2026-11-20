# Mask R-CNN

> [Mask R-CNN](https://arxiv.org/abs/1703.06870)

Mask R-CNN adds a parallel mask prediction branch to Faster R-CNN for instance segmentation.

## Model Zoo

### COCO Instance Segmentation

| Backbone | Schedule | $\mathrm{AP}^{\mathrm{bbox}}$ | $\mathrm{AP}_{50}^{\mathrm{bbox}}$ | $\mathrm{AP}_{75}^{\mathrm{bbox}}$ | $\mathrm{AP}^{\mathrm{mask}}$ | $\mathrm{AP}_{50}^{\mathrm{mask}}$ | $\mathrm{AP}_{75}^{\mathrm{mask}}$ | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | 1x | 33.9395 | 53.9963 | 36.5093 | 31.3577 | 50.9486 | 33.5345 | [config](mask_rcnn_resnet18_fpn_1x.py) | [overdrive://COCO-InstanceSegmentation/Mask-RCNN/Mask-RCNN-ResNet-18-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Mask-RCNN/Mask-RCNN-ResNet-18-FPN-1x.pth) |
| ResNet-50 | 1x | 38.9403 | 60.1465 | 42.3092 | 35.605 | 57.0825 | 38.1546 | [config](mask_rcnn_resnet50_fpn_1x.py) | [overdrive://COCO-InstanceSegmentation/Mask-RCNN/Mask-RCNN-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Mask-RCNN/Mask-RCNN-ResNet-50-FPN-1x.pth) |
| ResNet-50 | 3x | 40.2462 | 61.0618 | 43.7794 | 36.7747 | 58.2216 | 39.4114 | [config](mask_rcnn_resnet50_fpn_3x.py) | [overdrive://COCO-InstanceSegmentation/Mask-RCNN/Mask-RCNN-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Mask-RCNN/Mask-RCNN-ResNet-50-FPN-3x.pth) |
| ResNet-101 | 1x | 41.9219 | 63.1712 | 45.7628 | 38.0061 | 60.0499 | 40.7153 | [config](mask_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-InstanceSegmentation/Mask-RCNN/Mask-RCNN-ResNet-101-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Mask-RCNN/Mask-RCNN-ResNet-101-FPN-1x.pth) |

### Distillation

We distill the Mask-R-CNN-ResNet-50-FPN-1x student with PKD using a Cascade-Mask-R-CNN-ResNet-101-FPN-1x teacher.

| Role | Model | Schedule | $\mathrm{AP}^{\mathrm{bbox}}$ | $\mathrm{AP}_{50}^{\mathrm{bbox}}$ | $\mathrm{AP}_{75}^{\mathrm{bbox}}$ | $\mathrm{AP}^{\mathrm{mask}}$ | $\mathrm{AP}_{50}^{\mathrm{mask}}$ | $\mathrm{AP}_{75}^{\mathrm{mask}}$ | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Student (no distillation) | Mask-R-CNN-ResNet-50-FPN-1x | 1x | 38.9403 | 60.1465 | 42.3092 | 35.605 | 57.0825 | 38.1546 | [config](mask_rcnn_resnet50_fpn_1x.py) | [overdrive://COCO-InstanceSegmentation/Mask-RCNN/Mask-RCNN-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Mask-RCNN/Mask-RCNN-ResNet-50-FPN-1x.pth) |
| Teacher | Cascade-Mask-R-CNN-ResNet-101-FPN-1x | 1x | 45.1456 | 62.9265 | 49.215 | 39.036 | 60.2146 | 42.2782 | [config](../cascade_mask_rcnn/cascade_mask_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-101-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-101-FPN-1x.pth) |
| Student (after PKD distillation) | Mask-R-CNN-ResNet-50-FPN-1x-PKD | 1x |  |  |  |  |  |  | [config](distillation/mask_rcnn_resnet50_fpn_1x_cascade_mask_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-InstanceSegmentation/Mask-RCNN/Mask-RCNN-ResNet-50-FPN-1x-Distillation](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Mask-RCNN/Mask-RCNN-ResNet-50-FPN-1x-Distillation.pth) |
