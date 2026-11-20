# Deformable DETR

> [Deformable DETR: Deformable Transformers for End-to-End Object Detection](https://arxiv.org/abs/2010.04159)

Deformable DETR makes attention more efficient by sampling a small set of locations around reference points across feature scales.

## Model Zoo

### COCO Detection

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 50e |  |  |  |  |  |  | [config](deformable_detr_resnet50_50e.py) | [overdrive://COCO-Detection/Deformable-DETR/Deformable-DETR-ResNet-50-50e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Deformable-DETR/Deformable-DETR-ResNet-50-50e.pth) |
| ResNet-50 | 50e (refine) |  |  |  |  |  |  | [config](deformable_detr_refine_resnet50_50e.py) | [overdrive://COCO-Detection/Deformable-DETR/Deformable-DETR-ResNet-50-Refine-50e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Deformable-DETR/Deformable-DETR-ResNet-50-Refine-50e.pth) |
| ResNet-50 | 50e (refine, two-stage) |  |  |  |  |  |  | [config](deformable_detr_refine_twostage_resnet50_50e.py) | [overdrive://COCO-Detection/Deformable-DETR/Deformable-DETR-ResNet-50-Refine-Two-Stage-50e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Deformable-DETR/Deformable-DETR-ResNet-50-Refine-Two-Stage-50e.pth) |
