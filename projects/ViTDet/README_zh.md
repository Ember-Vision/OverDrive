# ViTDet

[English](README.md) | 简体中文

> [Exploring Plain Vision Transformer Backbones for Object Detection](https://arxiv.org/abs/2203.16527)

ViTDet 从标准视觉 Transformer 的单尺度输出构建特征金字塔，使其可用于目标检测。

## 最新动态

### v1.0.0

基于 OverDrive 的 ViTDet 目标检测与实例分割项目首次发布。

- 实现标准 ViT 骨干网络，支持窗口注意力和全局注意力、绝对和相对位置嵌入、激活检查点以及骨干网络冻结。
- 提供 Faster R-CNN、Cascade R-CNN、Mask R-CNN 和 Cascade Mask R-CNN 配置，支持 ViT-Base、ViT-Large 和 ViT-Huge 骨干网络。
- 提供 COCO 数据增强、逐层学习率衰减、100 epoch 和 75 epoch 的训练计划，以及模型库 API、安装配置和分布式训练入口。

## 安装

先在准备用于 ViTDet 的 Python 环境中安装 OverDrive 1.0.0 或更新版本，并构建其扩展。具体步骤见 [OverDrive 安装指南](../../docs/zh/get_started.md#安装)。

然后进入 ViTDet 项目目录，在同一个环境中以可编辑模式安装 ViTDet。

```bash
cd projects/ViTDet
python -m pip install -e . --no-build-isolation
```

## 快速开始

以下命令均在 ViTDet 项目目录下运行。配置使用 COCO 2017 的训练集和验证集。默认数据路径为项目目录下的 `datasets/coco`。如果数据存放在其他目录，请在启动 Python 前运行 `export OVERDRIVE_DATASETS=/path/to/datasets`。目录结构见 [COCO 2017 数据准备](../../docs/zh/get_started.md#coco-2017)。

### 训练

运行以下命令，在 8 张 GPU 上训练以 ViT-Base 为骨干网络的 Faster R-CNN 模型：

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_vitdet_base_100e.py \
  --num-gpus 8
```

如需恢复训练，在训练命令末尾加上 `--resume`，并使用原来的输出目录。

### 评估

在 COCO 2017 验证集上评估训练生成的最终检查点。

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_vitdet_base_100e.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/faster_rcnn_vitdet_base_100e_coco_detection/model_final.pth
```

## 模型库

### Faster R-CNN

| 骨干网络 | 训练周期 | AP | AP50 | AP75 | APs | APm | APl | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ViT-Base | 100e |  |  |  |  |  |  | [配置](configs/COCO-Detection/faster_rcnn/faster_rcnn_vitdet_base_100e.py) | [overdrive://COCO-Detection/ViTDet/Faster-RCNN-ViTDet-Base-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ViTDet/Faster-RCNN-ViTDet-Base-100e.pth) |
| ViT-Large | 100e |  |  |  |  |  |  | [配置](configs/COCO-Detection/faster_rcnn/faster_rcnn_vitdet_large_100e.py) | [overdrive://COCO-Detection/ViTDet/Faster-RCNN-ViTDet-Large-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ViTDet/Faster-RCNN-ViTDet-Large-100e.pth) |
| ViT-Huge | 75e |  |  |  |  |  |  | [配置](configs/COCO-Detection/faster_rcnn/faster_rcnn_vitdet_huge_75e.py) | [overdrive://COCO-Detection/ViTDet/Faster-RCNN-ViTDet-Huge-75e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ViTDet/Faster-RCNN-ViTDet-Huge-75e.pth) |

### Cascade R-CNN

| 骨干网络 | 训练周期 | AP | AP50 | AP75 | APs | APm | APl | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ViT-Base | 100e |  |  |  |  |  |  | [配置](configs/COCO-Detection/cascade_rcnn/cascade_rcnn_vitdet_base_100e.py) | [overdrive://COCO-Detection/ViTDet/Cascade-RCNN-ViTDet-Base-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ViTDet/Cascade-RCNN-ViTDet-Base-100e.pth) |
| ViT-Large | 100e |  |  |  |  |  |  | [配置](configs/COCO-Detection/cascade_rcnn/cascade_rcnn_vitdet_large_100e.py) | [overdrive://COCO-Detection/ViTDet/Cascade-RCNN-ViTDet-Large-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ViTDet/Cascade-RCNN-ViTDet-Large-100e.pth) |
| ViT-Huge | 75e |  |  |  |  |  |  | [配置](configs/COCO-Detection/cascade_rcnn/cascade_rcnn_vitdet_huge_75e.py) | [overdrive://COCO-Detection/ViTDet/Cascade-RCNN-ViTDet-Huge-75e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ViTDet/Cascade-RCNN-ViTDet-Huge-75e.pth) |

### Mask R-CNN

| 骨干网络 | 训练周期 | $\mathrm{AP}^{\mathrm{bbox}}$ | $\mathrm{AP}_{50}^{\mathrm{bbox}}$ | $\mathrm{AP}_{75}^{\mathrm{bbox}}$ | $\mathrm{AP}^{\mathrm{mask}}$ | $\mathrm{AP}_{50}^{\mathrm{mask}}$ | $\mathrm{AP}_{75}^{\mathrm{mask}}$ | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ViT-Base | 100e |  |  |  |  |  |  | [配置](configs/COCO-InstanceSegmentation/mask_rcnn/mask_rcnn_vitdet_base_100e.py) | [overdrive://COCO-InstanceSegmentation/ViTDet/Mask-RCNN-ViTDet-Base-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/ViTDet/Mask-RCNN-ViTDet-Base-100e.pth) |
| ViT-Large | 100e |  |  |  |  |  |  | [配置](configs/COCO-InstanceSegmentation/mask_rcnn/mask_rcnn_vitdet_large_100e.py) | [overdrive://COCO-InstanceSegmentation/ViTDet/Mask-RCNN-ViTDet-Large-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/ViTDet/Mask-RCNN-ViTDet-Large-100e.pth) |
| ViT-Huge | 75e |  |  |  |  |  |  | [配置](configs/COCO-InstanceSegmentation/mask_rcnn/mask_rcnn_vitdet_huge_75e.py) | [overdrive://COCO-InstanceSegmentation/ViTDet/Mask-RCNN-ViTDet-Huge-75e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/ViTDet/Mask-RCNN-ViTDet-Huge-75e.pth) |

### Cascade Mask R-CNN

| 骨干网络 | 训练周期 | $\mathrm{AP}^{\mathrm{bbox}}$ | $\mathrm{AP}_{50}^{\mathrm{bbox}}$ | $\mathrm{AP}_{75}^{\mathrm{bbox}}$ | $\mathrm{AP}^{\mathrm{mask}}$ | $\mathrm{AP}_{50}^{\mathrm{mask}}$ | $\mathrm{AP}_{75}^{\mathrm{mask}}$ | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ViT-Base | 100e |  |  |  |  |  |  | [配置](configs/COCO-InstanceSegmentation/cascade_mask_rcnn/cascade_mask_rcnn_vitdet_base_100e.py) | [overdrive://COCO-InstanceSegmentation/ViTDet/Cascade-Mask-RCNN-ViTDet-Base-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/ViTDet/Cascade-Mask-RCNN-ViTDet-Base-100e.pth) |
| ViT-Large | 100e |  |  |  |  |  |  | [配置](configs/COCO-InstanceSegmentation/cascade_mask_rcnn/cascade_mask_rcnn_vitdet_large_100e.py) | [overdrive://COCO-InstanceSegmentation/ViTDet/Cascade-Mask-RCNN-ViTDet-Large-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/ViTDet/Cascade-Mask-RCNN-ViTDet-Large-100e.pth) |
| ViT-Huge | 75e |  |  |  |  |  |  | [配置](configs/COCO-InstanceSegmentation/cascade_mask_rcnn/cascade_mask_rcnn_vitdet_huge_75e.py) | [overdrive://COCO-InstanceSegmentation/ViTDet/Cascade-Mask-RCNN-ViTDet-Huge-75e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/ViTDet/Cascade-Mask-RCNN-ViTDet-Huge-75e.pth) |
