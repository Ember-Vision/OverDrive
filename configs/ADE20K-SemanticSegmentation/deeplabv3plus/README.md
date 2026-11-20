# DeepLab v3+

> [Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation](https://arxiv.org/abs/1802.02611)

DeepLab v3+ adds a decoder that fuses low-level features with atrous pyramid features to refine segmentation boundaries.

## Model Zoo

### ADE20K Semantic Segmentation

| Backbone | Schedule | mIoU | fwIoU | mACC | pACC | mDice | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 80k |  |  |  |  |  | [config](deeplabv3plus_resnet50_80k.py) | [overdrive://ADE20K-SemanticSegmentation/DeepLabV3Plus/DeepLabV3Plus-ResNet-50-80k](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/ADE20K-SemanticSegmentation/DeepLabV3Plus/DeepLabV3Plus-ResNet-50-80k.pth) |
| ResNet-50 | 160k |  |  |  |  |  | [config](deeplabv3plus_resnet50_160k.py) | [overdrive://ADE20K-SemanticSegmentation/DeepLabV3Plus/DeepLabV3Plus-ResNet-50-160k](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/ADE20K-SemanticSegmentation/DeepLabV3Plus/DeepLabV3Plus-ResNet-50-160k.pth) |
