# DETR

> [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872)

DETR uses a transformer and bipartite matching to predict objects as an unordered set.

## Model Zoo

### COCO Detection

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 300e |  |  |  |  |  |  | [config](detr_resnet50_300e.py) | [overdrive://COCO-Detection/DETR/DETR-ResNet-50-300e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/DETR/DETR-ResNet-50-300e.pth) |
| ResNet-50 | 500e |  |  |  |  |  |  | [config](detr_resnet50_500e.py) | [overdrive://COCO-Detection/DETR/DETR-ResNet-50-500e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/DETR/DETR-ResNet-50-500e.pth) |
