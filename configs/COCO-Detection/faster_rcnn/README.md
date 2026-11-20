# Faster R-CNN

> [Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks](https://arxiv.org/abs/1506.01497)

Faster R-CNN is a two-stage detector that shares image features between a region proposal network and a region-based detection head.

## Model Zoo

### COCO Detection

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | 1x | 33.2073 | 53.5366 | 35.4509 | 18.3205 | 35.9131 | 42.8737 | [config](faster_rcnn_resnet18_fpn_1x.py) | [overdrive://COCO-Detection/Faster-RCNN/Faster-RCNN-ResNet-18-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Faster-RCNN/Faster-RCNN-ResNet-18-FPN-1x.pth) |
| ResNet-50 | 1x | 38.2659 | 59.2892 | 41.3005 | 23.5277 | 41.5541 | 48.2372 | [config](faster_rcnn_resnet50_fpn_1x.py) | [overdrive://COCO-Detection/Faster-RCNN/Faster-RCNN-ResNet-50-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Faster-RCNN/Faster-RCNN-ResNet-50-FPN-1x.pth) |
| ResNet-50 | 3x | 39.2363 | 60.1288 | 42.6255 | 24.0398 | 42.5395 | 49.7563 | [config](faster_rcnn_resnet50_fpn_3x.py) | [overdrive://COCO-Detection/Faster-RCNN/Faster-RCNN-ResNet-50-FPN-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Faster-RCNN/Faster-RCNN-ResNet-50-FPN-3x.pth) |
| ResNet-101 | 1x | 40.8194 | 62.0798 | 44.5236 | 25.292 | 44.7093 | 52.115 | [config](faster_rcnn_resnet101_fpn_1x.py) | [overdrive://COCO-Detection/Faster-RCNN/Faster-RCNN-ResNet-101-FPN-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/Faster-RCNN/Faster-RCNN-ResNet-101-FPN-1x.pth) |
