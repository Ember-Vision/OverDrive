# Cascade R-CNN

> [Cascade R-CNN: Delving into High Quality Object Detection](https://arxiv.org/abs/1712.00726)

Cascade R-CNN progressively refines bounding boxes with detection heads trained at increasing IoU thresholds.

## Model Zoo

### COCO Detection

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | 1x | 36.949 | 53.7525 | 39.955 | 20.0803 | 38.9785 | 48.781 | [config](cascade_rcnn_resnet18_fpn_1x.py) | [overdrive://COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-18-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-18-FPN-1x.pth) |
| ResNet-50 | 1x | 41.8157 | 59.6201 | 45.535 | 25.1266 | 44.8519 | 54.2698 | [config](cascade_rcnn_resnet50_fpn_1x.py) | [overdrive://COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-50-FPN-1x.pth) |
| ResNet-50 | 3x | 42.9226 | 60.7918 | 46.4014 | 26.0934 | 45.7723 | 55.2162 | [config](cascade_rcnn_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-50-FPN-3x.pth) |
| ResNet-101 | 1x | 44.3376 | 62.0596 | 48.1541 | 26.524 | 47.9495 | 57.3383 | [config](cascade_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-101-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-101-FPN-1x.pth) |

### Distillation

We distill the Cascade-R-CNN-ResNet-18-FPN-1x student with PKD using a Cascade-R-CNN-ResNet-101-FPN-1x teacher.

| Role | Model | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Student (no distillation) | Cascade-R-CNN-ResNet-18-FPN-1x | 1x | 36.949 | 53.7525 | 39.955 | 20.0803 | 38.9785 | 48.781 | [config](cascade_rcnn_resnet18_fpn_1x.py) | [overdrive://COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-18-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-18-FPN-1x.pth) |
| Teacher | Cascade-R-CNN-ResNet-101-FPN-1x | 1x | 44.3376 | 62.0596 | 48.1541 | 26.524 | 47.9495 | 57.3383 | [config](cascade_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-101-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-101-FPN-1x.pth) |
| Student (after PKD distillation) | Cascade-R-CNN-ResNet-18-FPN-1x-PKD | 1x |  |  |  |  |  |  | [config](distillation/cascade_rcnn_resnet18_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-18-FPN-1x-Distillation](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-18-FPN-1x-Distillation.pth) |
