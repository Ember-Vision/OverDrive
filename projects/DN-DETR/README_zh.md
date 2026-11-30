# DN-DETR

[English](README.md) | 简体中文

> [DN-DETR: Accelerate DETR Training by Introducing Query DeNoising](https://arxiv.org/abs/2203.01305)

DN-DETR 训练解码器从带噪查询中恢复真实类别标签和边界框，从而加快 DETR 的训练收敛。

## 最新动态

### v1.0.0

基于 OverDrive 的 DN-DETR 目标检测项目首次发布。

- 实现去噪查询生成、Transformer 编码与解码、匹配与去噪损失，以及边界框的迭代细化。
- 提供基于 ResNet-50 的 DN-DETR 模型及 50 epoch 的 COCO 目标检测配置。
- 提供 COCO 多尺度数据增强、优化器与训练配置、模型库 API 和分布式训练入口。

## 安装

先在准备用于 DN-DETR 的 Python 环境中安装 OverDrive 1.0.0 或更新版本，并构建其扩展。具体步骤见 [OverDrive 安装指南](../../docs/zh/get_started.md#安装)。

然后进入 DN-DETR 项目目录，在同一个环境中以可编辑模式安装 DN-DETR。

```bash
cd projects/DN-DETR
python -m pip install -e . --no-build-isolation
```

## 快速开始

以下命令均在 DN-DETR 项目目录下运行。ResNet-50 配置使用 COCO 2017 的训练集和验证集。默认数据路径为项目目录下的 `datasets/coco`。如果数据存放在其他目录，请在启动 Python 前运行 `export OVERDRIVE_DATASETS=/path/to/datasets`。目录结构见 [COCO 2017 数据准备](../../docs/zh/get_started.md#coco-2017)。

### 训练

运行以下命令，在 8 张 GPU 上训练以 ResNet-50 为骨干网络的 DN-DETR：

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/dn_detr_resnet50_50e.py \
  --num-gpus 8
```

训练器通过内置 Hook 保存最佳检查点。

如需恢复训练，在训练命令末尾加上 `--resume`，并使用原来的输出目录。

### 评估

在 COCO 2017 验证集上评估训练生成的最终检查点。

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/dn_detr_resnet50_50e.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/dn_detr_resnet50_50e_coco_detection/model_final.pth
```

## 模型库

### COCO 目标检测

| 骨干网络 | 训练周期 | AP | AP50 | AP75 | APs | APm | APl | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 50e |  |  |  |  |  |  | [配置](configs/COCO-Detection/dn_detr_resnet50_50e.py) | [overdrive://COCO-Detection/DN-DETR/DN-DETR-ResNet-50-50e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/DN-DETR/DN-DETR-ResNet-50-50e.pth) |
