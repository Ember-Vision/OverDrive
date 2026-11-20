# UPerNet

> [Unified Perceptual Parsing for Scene Understanding](https://arxiv.org/abs/1807.10221)

UPerNet combines pyramid pooling with a feature pyramid to fuse global context and spatial detail for scene parsing.

## Model Zoo

### ADE20K Semantic Segmentation

| Backbone | Schedule | mIoU | fwIoU | mACC | pACC | mDice | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 80k |  |  |  |  |  | [config](upernet_resnet50_80k.py) | [overdrive://ADE20K-SemanticSegmentation/UPerNet/UPerNet-ResNet-50-80k](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/ADE20K-SemanticSegmentation/UPerNet/UPerNet-ResNet-50-80k.pth) |
| ResNet-50 | 160k |  |  |  |  |  | [config](upernet_resnet50_160k.py) | [overdrive://ADE20K-SemanticSegmentation/UPerNet/UPerNet-ResNet-50-160k](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/ADE20K-SemanticSegmentation/UPerNet/UPerNet-ResNet-50-160k.pth) |
