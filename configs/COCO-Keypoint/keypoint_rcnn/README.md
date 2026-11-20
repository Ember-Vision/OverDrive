# Keypoint R-CNN

> [Mask R-CNN](https://arxiv.org/abs/1703.06870)

Keypoint R-CNN adds a head to Faster R-CNN that predicts a heatmap for each keypoint in a detected person region.

## Model Zoo

### COCO Keypoint Detection

| Backbone | Schedule | $\mathrm{AP}^{\mathrm{keypoint}}$ | $\mathrm{AP}_{50}^{\mathrm{keypoint}}$ | $\mathrm{AP}_{75}^{\mathrm{keypoint}}$ | $\mathrm{AP}_{m}^{\mathrm{keypoint}}$ | $\mathrm{AP}_{l}^{\mathrm{keypoint}}$ | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | 1x |  |  |  |  |  | [config](keypoint_rcnn_resnet18_fpn_1x.py) | [overdrive://COCO-Keypoint/Keypoint-RCNN/Keypoint-RCNN-ResNet-18-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Keypoint/Keypoint-RCNN/Keypoint-RCNN-ResNet-18-FPN-1x.pth) |
| ResNet-50 | 1x |  |  |  |  |  | [config](keypoint_rcnn_resnet50_fpn_1x.py) | [overdrive://COCO-Keypoint/Keypoint-RCNN/Keypoint-RCNN-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Keypoint/Keypoint-RCNN/Keypoint-RCNN-ResNet-50-FPN-1x.pth) |
| ResNet-50 | 3x |  |  |  |  |  | [config](keypoint_rcnn_resnet50_fpn_3x.py) | [overdrive://COCO-Keypoint/Keypoint-RCNN/Keypoint-RCNN-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Keypoint/Keypoint-RCNN/Keypoint-RCNN-ResNet-50-FPN-3x.pth) |
| ResNet-101 | 1x |  |  |  |  |  | [config](keypoint_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-Keypoint/Keypoint-RCNN/Keypoint-RCNN-ResNet-101-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Keypoint/Keypoint-RCNN/Keypoint-RCNN-ResNet-101-FPN-1x.pth) |
