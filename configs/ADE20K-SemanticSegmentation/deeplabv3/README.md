# DeepLab v3

> [Rethinking Atrous Convolution for Semantic Image Segmentation](https://arxiv.org/abs/1706.05587)

DeepLab v3 uses atrous spatial pyramid pooling and image-level features to capture context at multiple scales for semantic segmentation.

## Model Zoo

### ADE20K Semantic Segmentation

| Backbone | Schedule | mIoU | fwIoU | mACC | pACC | mDice | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 80k |  |  |  |  |  | [config](deeplabv3_resnet50_80k.py) | [overdrive://ADE20K-SemanticSegmentation/DeepLabV3/DeepLabV3-ResNet-50-80k](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/ADE20K-SemanticSegmentation/DeepLabV3/DeepLabV3-ResNet-50-80k.pth) |
| ResNet-50 | 160k |  |  |  |  |  | [config](deeplabv3_resnet50_160k.py) | [overdrive://ADE20K-SemanticSegmentation/DeepLabV3/DeepLabV3-ResNet-50-160k](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/ADE20K-SemanticSegmentation/DeepLabV3/DeepLabV3-ResNet-50-160k.pth) |
