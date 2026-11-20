# PanopticFpn

> [Panoptic Feature Pyramid Networks](https://arxiv.org/abs/1901.02446)

Panoptic FPN combines instance and semantic segmentation branches on a shared feature pyramid to produce panoptic predictions.

## Model Zoo

### COCO Panoptic Segmentation

| Backbone | Schedule | PQ | PQ_th | PQ_st | SQ | RQ | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 1x |  |  |  |  |  | [config](panoptic_fpn_resnet50_fpn_1x.py) | [overdrive://COCO-PanopticSegmentation/Panoptic-FPN/Panoptic-FPN-ResNet-50-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-PanopticSegmentation/Panoptic-FPN/Panoptic-FPN-ResNet-50-1x.pth) |
| ResNet-50 | 3x |  |  |  |  |  | [config](panoptic_fpn_resnet50_fpn_3x.py) | [overdrive://COCO-PanopticSegmentation/Panoptic-FPN/Panoptic-FPN-ResNet-50-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-PanopticSegmentation/Panoptic-FPN/Panoptic-FPN-ResNet-50-3x.pth) |
