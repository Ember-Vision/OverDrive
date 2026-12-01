# CenterNet

[English](README.md) | 简体中文

> [Objects as Points](https://arxiv.org/abs/1904.07850)

CenterNet 将边界框中心作为关键点进行预测，并回归每个框的尺寸，从而检测图像中的目标。

## 最新动态

### v1.0.0

基于 OverDrive 的 CenterNet 目标检测与人体关键点检测项目首次发布。

- 实现 CenterNet 目标检测头和关键点检测头，支持高斯热图目标、边界框与关键点回归，以及基于热图的解码。
- 提供适配 ResNet 和 DLA 的 Neck、基于实例的裁剪及随机光照增强。
- 提供 6 个训练周期为 140 epoch 的 COCO 配置，涵盖 ResNet-18 和 DLA-34 目标检测，以及 DLA-34 人体关键点检测。每种组合均有普通卷积和 DCNv2 两种 Neck 配置。
- 提供共享的数据、优化器、学习率调度与训练配置，以及模型库 API、安装脚本和分布式训练入口。

## 安装

先在准备用于 CenterNet 的 Python 环境中安装 OverDrive 1.0.0 或更新版本，并构建其扩展。具体步骤见 [OverDrive 安装指南](../../docs/zh/get_started.md#安装)。

然后进入 CenterNet 项目目录，在同一个环境中以可编辑模式安装 CenterNet。

```bash
cd projects/CenterNet
python -m pip install -e . --no-build-isolation
```

## 快速开始

以下命令均在 CenterNet 项目目录下运行。默认数据路径为项目目录下的 `datasets/coco`。如果数据存放在其他目录，请在启动 Python 前运行 `export OVERDRIVE_DATASETS=/path/to/datasets`。目标检测使用 COCO 2017 的实例标注，人体关键点检测使用人体关键点标注。目录结构见 [COCO 2017 数据准备](../../docs/zh/get_started.md#coco-2017)。

### 训练

运行以下命令，使用 8 张 GPU 在 COCO 2017 上训练以 DLA-34 为骨干网络的 CenterNet 目标检测模型：

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/centernet_dla34_140e.py \
  --num-gpus 8
```

如需恢复训练，在训练命令末尾加上 `--resume`，并使用原来的输出目录。

### 评估

在 COCO 2017 验证集上评估训练生成的最终检查点。

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/centernet_dla34_140e.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/centernet_dla34_140e_coco_detection/model_final.pth
```

如需训练和评估人体关键点模型，在两条命令中使用 [DLA-34 关键点配置](configs/COCO-Keypoint/centernet_dla34_140e.py)。评估时加载 `./output/centernet_dla34_140e_coco_keypoint/model_final.pth`。

## 模型库

### COCO 目标检测

| 骨干网络 | DCNv2 | 训练周期 | AP | AP50 | AP75 | APs | APm | APl | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | No | 140e |  |  |  |  |  |  | [配置](configs/COCO-Detection/centernet_resnet18_140e.py) | [overdrive://COCO-Detection/CenterNet/CenterNet-ResNet-18-140e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNet/CenterNet-ResNet-18-140e.pth) |
| ResNet-18 | Yes | 140e |  |  |  |  |  |  | [配置](configs/COCO-Detection/centernet_resnet18_dcnv2_140e.py) | [overdrive://COCO-Detection/CenterNet/CenterNet-ResNet-18-DCNv2-140e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNet/CenterNet-ResNet-18-DCNv2-140e.pth) |
| DLA-34 | No | 140e |  |  |  |  |  |  | [配置](configs/COCO-Detection/centernet_dla34_140e.py) | [overdrive://COCO-Detection/CenterNet/CenterNet-DLA-34-140e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNet/CenterNet-DLA-34-140e.pth) |
| DLA-34 | Yes | 140e |  |  |  |  |  |  | [配置](configs/COCO-Detection/centernet_dla34_dcnv2_140e.py) | [overdrive://COCO-Detection/CenterNet/CenterNet-DLA-34-DCNv2-140e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNet/CenterNet-DLA-34-DCNv2-140e.pth) |

### COCO 人体关键点检测

| 骨干网络 | DCNv2 | 训练周期 | $\mathrm{AP}^{\mathrm{keypoint}}$ | $\mathrm{AP}_{50}^{\mathrm{keypoint}}$ | $\mathrm{AP}_{75}^{\mathrm{keypoint}}$ | $\mathrm{AP}_{m}^{\mathrm{keypoint}}$ | $\mathrm{AP}_{l}^{\mathrm{keypoint}}$ | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLA-34 | No | 140e |  |  |  |  |  | [配置](configs/COCO-Keypoint/centernet_dla34_140e.py) | [overdrive://COCO-Keypoint/CenterNet/CenterNet-DLA-34-140e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Keypoint/CenterNet/CenterNet-DLA-34-140e.pth) |
| DLA-34 | Yes | 140e |  |  |  |  |  | [配置](configs/COCO-Keypoint/centernet_dla34_dcnv2_140e.py) | [overdrive://COCO-Keypoint/CenterNet/CenterNet-DLA-34-DCNv2-140e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Keypoint/CenterNet/CenterNet-DLA-34-DCNv2-140e.pth) |
