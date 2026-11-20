# DAB-DETR

> [DAB-DETR: Dynamic Anchor Boxes are Better Queries for DETR](https://arxiv.org/abs/2201.12329)

DAB-DETR represents object queries as anchor boxes and refines their coordinates at each decoder layer.

## Model Zoo

### COCO Detection

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 50e |  |  |  |  |  |  | [config](dab_detr_resnet50_50e.py) | [overdrive://COCO-Detection/DAB-DETR/DAB-DETR-ResNet-50-50e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/DAB-DETR/DAB-DETR-ResNet-50-50e.pth) |
| ResNet-50 | 50e (3-pattern) |  |  |  |  |  |  | [config](dab_detr_resnet50_3pattern_50e.py) | [overdrive://COCO-Detection/DAB-DETR/DAB-DETR-ResNet-50-3-Pattern-50e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/DAB-DETR/DAB-DETR-ResNet-50-3-Pattern-50e.pth) |
