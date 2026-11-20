# Cascade R-CNN

> [Cascade R-CNN: High Quality Object Detection and Instance Segmentation](https://arxiv.org/abs/1906.09756)

Cascade Mask R-CNN uses detection heads trained at increasing IoU thresholds to refine the boxes used for instance mask prediction.

## Model Zoo

### COCO Instance Segmentation

| Backbone | Schedule | $\mathrm{AP}^{\mathrm{bbox}}$ | $\mathrm{AP}_{50}^{\mathrm{bbox}}$ | $\mathrm{AP}_{75}^{\mathrm{bbox}}$ | $\mathrm{AP}^{\mathrm{mask}}$ | $\mathrm{AP}_{50}^{\mathrm{mask}}$ | $\mathrm{AP}_{75}^{\mathrm{mask}}$ | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | 1x | 37.5705 | 54.4281 | 40.9805 | 32.6387 | 51.7318 | 35.1213 | [config](cascade_mask_rcnn_resnet18_fpn_1x.py) | [overdrive://COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-18-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-18-FPN-1x.pth) |
| ResNet-50 | 1x | 42.72 | 60.4938 | 46.5038 | 37.0302 | 57.7844 | 40.0661 | [config](cascade_mask_rcnn_resnet50_fpn_1x.py) | [overdrive://COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-50-FPN-1x.pth) |
| ResNet-50 | 3x | 43.9496 | 61.6823 | 48.0927 | 38.2478 | 59.2203 | 41.6267 | [config](cascade_mask_rcnn_resnet50_fpn_3x.py) | [overdrive://COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-50-FPN-3x.pth) |
| ResNet-101 | 1x | 45.1456 | 62.9265 | 49.215 | 39.036 | 60.2146 | 42.2782 | [config](cascade_mask_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-101-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-101-FPN-1x.pth) |

### Distillation

We distill the Cascade-Mask-R-CNN-ResNet-18-FPN-1x student with PKD using a Cascade-Mask-R-CNN-ResNet-101-FPN-1x teacher.

| Role | Model | Schedule | $\mathrm{AP}^{\mathrm{bbox}}$ | $\mathrm{AP}_{50}^{\mathrm{bbox}}$ | $\mathrm{AP}_{75}^{\mathrm{bbox}}$ | $\mathrm{AP}^{\mathrm{mask}}$ | $\mathrm{AP}_{50}^{\mathrm{mask}}$ | $\mathrm{AP}_{75}^{\mathrm{mask}}$ | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Student (no distillation) | Cascade-Mask-R-CNN-ResNet-18-FPN-1x | 1x | 37.5705 | 54.4281 | 40.9805 | 32.6387 | 51.7318 | 35.1213 | [config](cascade_mask_rcnn_resnet18_fpn_1x.py) | [overdrive://COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-18-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-18-FPN-1x.pth) |
| Teacher | Cascade-Mask-R-CNN-ResNet-101-FPN-1x | 1x | 45.1456 | 62.9265 | 49.215 | 39.036 | 60.2146 | 42.2782 | [config](cascade_mask_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-101-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-101-FPN-1x.pth) |
| Student (after PKD distillation) | Cascade-Mask-R-CNN-ResNet-18-FPN-1x-PKD | 1x |  |  |  |  |  |  | [config](distillation/cascade_mask_rcnn_resnet18_fpn_1x_cascade_mask_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-18-FPN-1x-Distillation](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-18-FPN-1x-Distillation.pth) |
