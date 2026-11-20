# Conditional DETR

> [Conditional DETR for Fast Training Convergence](https://arxiv.org/abs/2108.06152)

Conditional DETR learns spatial queries from decoder features to focus cross-attention and speed up training convergence.

## Model Zoo

### COCO Detection

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 50e |  |  |  |  |  |  | [config](conditional_detr_resnet50_50e.py) | [overdrive://COCO-Detection/Conditional-DETR/Conditional-DETR-ResNet-50-50e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Conditional-DETR/Conditional-DETR-ResNet-50-50e.pth) |
