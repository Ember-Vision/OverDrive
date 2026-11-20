# AutoAssign

> [AutoAssign: Differentiable Label Assignment for Dense Object Detection](https://arxiv.org/abs/2007.03496)

AutoAssign uses differentiable center and confidence weighting to assign training labels in an anchor-free detector.

## Model Zoo

### COCO Detection

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 1x | 41.6848 | 61.3006 | 45.3068 | 26.4232 | 45.5754 | 52.808 | [config](autoassign_resnet50_fpn_1x.py) | [overdrive://COCO-Detection/AutoAssign/AutoAssign-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/AutoAssign/AutoAssign-ResNet-50-FPN-1x.pth) |
| ResNet-50 | 3x | 42.8094 | 61.8815 | 46.6884 | 26.3464 | 46.2256 | 54.0353 | [config](autoassign_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/AutoAssign/AutoAssign-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/AutoAssign/AutoAssign-ResNet-50-FPN-3x.pth) |

### Distillation

We distill the AutoAssign-ResNet-50-FPN-1x student with CWD using a AutoAssign-ResNet-50-FPN-3x teacher.

| Role | Model | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Student (no distillation) | AutoAssign-ResNet-50-FPN-1x | 1x | 41.6848 | 61.3006 | 45.3068 | 26.4232 | 45.5754 | 52.808 | [config](autoassign_resnet50_fpn_1x.py) | [overdrive://COCO-Detection/AutoAssign/AutoAssign-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/AutoAssign/AutoAssign-ResNet-50-FPN-1x.pth) |
| Teacher | AutoAssign-ResNet-50-FPN-3x | 3x | 42.8094 | 61.8815 | 46.6884 | 26.3464 | 46.2256 | 54.0353 | [config](autoassign_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/AutoAssign/AutoAssign-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/AutoAssign/AutoAssign-ResNet-50-FPN-3x.pth) |
| Student (after CWD distillation) | AutoAssign-ResNet-50-FPN-1x-CWD | 1x |  |  |  |  |  |  | [config](distillation/autoassign_resnet50_fpn_1x_autoassign_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/AutoAssign/AutoAssign-ResNet-50-FPN-1x-Distillation](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/AutoAssign/AutoAssign-ResNet-50-FPN-1x-Distillation.pth) |
