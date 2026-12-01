# DINO

[English](README.md) | 简体中文

> [DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection](https://arxiv.org/abs/2203.03605)

DINO 通过对比式去噪、用于初始化锚框的混合查询选择，以及用于细化边界框的 Look Forward Twice 扩展了 DETR。

## 最新动态

### v1.0.0

基于 OverDrive 的 DINO 目标检测项目首次发布。

- 实现对比式去噪查询、混合查询选择、多尺度可变形注意力，以及 Look Forward Twice 边界框细化。
- 提供基于 ResNet-50 的 DINO 模型及 `1x` 和 `3x` COCO 目标检测配置。
- 提供 COCO 多尺度数据增强、优化器与训练配置、模型库 API 和分布式训练入口。

## 安装

先在准备用于 DINO 的 Python 环境中安装 OverDrive 1.0.0 或更新版本，并构建其扩展。具体步骤见 [OverDrive 安装指南](../../docs/zh/get_started.md#安装)。

然后进入 DINO 项目目录，在同一个环境中以可编辑模式安装 DINO。

```bash
cd projects/DINO
python -m pip install -e . --no-build-isolation
```

## 快速开始

以下命令均在 DINO 项目目录下运行。配置使用 COCO 2017 的训练集和验证集。默认数据路径为项目目录下的 `datasets/coco`。如果数据存放在其他目录，请在启动 Python 前运行 `export OVERDRIVE_DATASETS=/path/to/datasets`。目录结构见 [COCO 2017 数据准备](../../docs/zh/get_started.md#coco-2017)。

### 训练

运行以下命令，在 8 张 GPU 上训练以 ResNet-50 为骨干网络的四尺度 DINO：

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/dino_resnet50_1x.py \
  --num-gpus 8
```

如需恢复训练，在训练命令末尾加上 `--resume`，并使用原来的输出目录。

### 评估

在 COCO 2017 验证集上评估训练生成的最终检查点。

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/dino_resnet50_1x.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/dino_resnet50_1x_coco_detection/model_final.pth
```

## 模型库

### COCO 目标检测

| 骨干网络 | 特征层数 | 训练周期 | AP | AP50 | AP75 | APs | APm | APl | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 4 | 1x |  |  |  |  |  |  | [配置](configs/COCO-Detection/dino_resnet50_1x.py) | [overdrive://COCO-Detection/DINO/DINO-ResNet-50-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/DINO/DINO-ResNet-50-1x.pth) |
| ResNet-50 | 4 | 3x |  |  |  |  |  |  | [配置](configs/COCO-Detection/dino_resnet50_3x.py) | [overdrive://COCO-Detection/DINO/DINO-ResNet-50-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/DINO/DINO-ResNet-50-3x.pth) |
