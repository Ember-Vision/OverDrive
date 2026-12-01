# RTMDet

[English](README.md) | 简体中文

> [RTMDet: An Empirical Study of Designing Real-Time Object Detectors](https://arxiv.org/abs/2212.07784)

RTMDet 是一种实时目标检测器，结合大核深度卷积和动态软标签分配。

## 最新动态

### v1.0.0

基于 OverDrive 的 RTMDet 目标检测项目首次发布。

- 实现 CSPNeXt 骨干网络与 PAFPN Neck、RTMDet 检测头和动态软标签分配。
- 采用两阶段数据增强策略：前期使用 Mosaic 和 MixUp，最后 20 个 epoch 切换到常规增强流水线。
- 提供 5 个训练周期为 300 epoch 的 COCO 目标检测配置，涵盖 CSPNeXt-Tiny、Small、Medium、Large 和 Xlarge。
- 提供共享的数据、优化器、学习率调度与训练配置，以及模型库 API、安装脚本和分布式训练入口。

## 安装

先在准备用于 RTMDet 的 Python 环境中安装 OverDrive 1.0.0 或更新版本，并构建其扩展。具体步骤见 [OverDrive 安装指南](../../docs/zh/get_started.md#安装)。

然后进入 RTMDet 项目目录，在同一个环境中以可编辑模式安装 RTMDet。

```bash
cd projects/RTMDet
python -m pip install -e . --no-build-isolation
```

## 快速开始

以下命令均在 RTMDet 项目目录下运行。配置使用 COCO 2017 的训练集和验证集。默认数据路径为项目目录下的 `datasets/coco`。如果数据存放在其他目录，请在启动 Python 前运行 `export OVERDRIVE_DATASETS=/path/to/datasets`。目录结构见 [COCO 2017 数据准备](../../docs/zh/get_started.md#coco-2017)。

### 训练

运行以下命令，使用 8 张 GPU 在 COCO 2017 上训练 RTMDet-Tiny，共 300 个 epoch：

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/rtmdet_tiny_300e.py \
  --num-gpus 8
```

如需恢复训练，在训练命令末尾加上 `--resume`，并使用原来的输出目录。

### 评估

在 COCO 2017 验证集上评估训练生成的最终检查点。

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/rtmdet_tiny_300e.py \
  --num-gpus 8 --eval-only \
  train.init_checkpoint=./output/rtmdet_tiny_300e_coco_detection/model_final.pth
```

## 模型库

### COCO 目标检测

| 骨干网络 | 训练周期 | AP | AP50 | AP75 | APs | APm | APl | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CSPNeXt-Tiny | 300e |  |  |  |  |  |  | [配置](configs/COCO-Detection/rtmdet_tiny_300e.py) | [overdrive://COCO-Detection/RTMDet/RTMDet-Tiny-300e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RTMDet/RTMDet-Tiny-300e.pth) |
| CSPNeXt-Small | 300e |  |  |  |  |  |  | [配置](configs/COCO-Detection/rtmdet_small_300e.py) | [overdrive://COCO-Detection/RTMDet/RTMDet-Small-300e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RTMDet/RTMDet-Small-300e.pth) |
| CSPNeXt-Medium | 300e |  |  |  |  |  |  | [配置](configs/COCO-Detection/rtmdet_medium_300e.py) | [overdrive://COCO-Detection/RTMDet/RTMDet-Medium-300e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RTMDet/RTMDet-Medium-300e.pth) |
| CSPNeXt-Large | 300e |  |  |  |  |  |  | [配置](configs/COCO-Detection/rtmdet_large_300e.py) | [overdrive://COCO-Detection/RTMDet/RTMDet-Large-300e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RTMDet/RTMDet-Large-300e.pth) |
| CSPNeXt-Xlarge | 300e |  |  |  |  |  |  | [配置](configs/COCO-Detection/rtmdet_xlarge_300e.py) | [overdrive://COCO-Detection/RTMDet/RTMDet-Xlarge-300e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RTMDet/RTMDet-Xlarge-300e.pth) |
