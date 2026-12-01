# ViTDet

English | [简体中文](README_zh.md)

> [Exploring Plain Vision Transformer Backbones for Object Detection](https://arxiv.org/abs/2203.16527)

ViTDet adapts a plain Vision Transformer for object detection by building a feature pyramid from its single-scale output.

## What's New

### v1.0.0

Initial release of the ViTDet object detection and instance segmentation project built on OverDrive.

- Implement a plain ViT backbone with window and global attention, absolute and relative positional embeddings, activation checkpointing, and backbone freezing.
- Provide Faster R-CNN, Cascade R-CNN, Mask R-CNN, and Cascade Mask R-CNN configurations with ViT-Base, ViT-Large, and ViT-Huge backbones.
- Include COCO data augmentation, layer-wise learning rate decay, 100-epoch and 75-epoch training schedules, model zoo APIs, package setup, and a distributed training entrypoint.

## Installation

First install OverDrive 1.0.0 or later, including its compiled extension, in the Python environment you will use for ViTDet. Follow the [OverDrive installation guide](../../docs/en/get_started.md#installation).

Then enter the ViTDet project directory and install ViTDet in editable mode in the same environment.

```bash
cd projects/ViTDet
python -m pip install -e . --no-build-isolation
```

## Getting Started

Run the commands below from the ViTDet project directory. The configurations use the COCO 2017 training and validation splits. The default dataset location is `datasets/coco` in the project directory. For an external dataset root, run `export OVERDRIVE_DATASETS=/path/to/datasets` before launching Python. See the [COCO 2017 dataset layout](../../docs/en/get_started.md#coco-2017).

### Training

To train Faster R-CNN with a ViT-Base backbone on eight GPUs, run:

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_vitdet_base_100e.py \
  --num-gpus 8
```

To resume training, append `--resume` to the training command and use the same output directory.

### Evaluation

Evaluate the final training checkpoint on the COCO 2017 validation split.

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_vitdet_base_100e.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/faster_rcnn_vitdet_base_100e_coco_detection/model_final.pth
```

## Model Zoo

### Faster R-CNN

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ViT-Base | 100e |  |  |  |  |  |  | [config](configs/COCO-Detection/faster_rcnn/faster_rcnn_vitdet_base_100e.py) | [overdrive://COCO-Detection/ViTDet/Faster-RCNN-ViTDet-Base-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ViTDet/Faster-RCNN-ViTDet-Base-100e.pth) |
| ViT-Large | 100e |  |  |  |  |  |  | [config](configs/COCO-Detection/faster_rcnn/faster_rcnn_vitdet_large_100e.py) | [overdrive://COCO-Detection/ViTDet/Faster-RCNN-ViTDet-Large-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ViTDet/Faster-RCNN-ViTDet-Large-100e.pth) |
| ViT-Huge | 75e |  |  |  |  |  |  | [config](configs/COCO-Detection/faster_rcnn/faster_rcnn_vitdet_huge_75e.py) | [overdrive://COCO-Detection/ViTDet/Faster-RCNN-ViTDet-Huge-75e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ViTDet/Faster-RCNN-ViTDet-Huge-75e.pth) |

### Cascade R-CNN

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ViT-Base | 100e |  |  |  |  |  |  | [config](configs/COCO-Detection/cascade_rcnn/cascade_rcnn_vitdet_base_100e.py) | [overdrive://COCO-Detection/ViTDet/Cascade-RCNN-ViTDet-Base-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ViTDet/Cascade-RCNN-ViTDet-Base-100e.pth) |
| ViT-Large | 100e |  |  |  |  |  |  | [config](configs/COCO-Detection/cascade_rcnn/cascade_rcnn_vitdet_large_100e.py) | [overdrive://COCO-Detection/ViTDet/Cascade-RCNN-ViTDet-Large-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ViTDet/Cascade-RCNN-ViTDet-Large-100e.pth) |
| ViT-Huge | 75e |  |  |  |  |  |  | [config](configs/COCO-Detection/cascade_rcnn/cascade_rcnn_vitdet_huge_75e.py) | [overdrive://COCO-Detection/ViTDet/Cascade-RCNN-ViTDet-Huge-75e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/ViTDet/Cascade-RCNN-ViTDet-Huge-75e.pth) |

### Mask R-CNN

| Backbone | Schedule | $\mathrm{AP}^{\mathrm{bbox}}$ | $\mathrm{AP}_{50}^{\mathrm{bbox}}$ | $\mathrm{AP}_{75}^{\mathrm{bbox}}$ | $\mathrm{AP}^{\mathrm{mask}}$ | $\mathrm{AP}_{50}^{\mathrm{mask}}$ | $\mathrm{AP}_{75}^{\mathrm{mask}}$ | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ViT-Base | 100e |  |  |  |  |  |  | [config](configs/COCO-InstanceSegmentation/mask_rcnn/mask_rcnn_vitdet_base_100e.py) | [overdrive://COCO-InstanceSegmentation/ViTDet/Mask-RCNN-ViTDet-Base-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/ViTDet/Mask-RCNN-ViTDet-Base-100e.pth) |
| ViT-Large | 100e |  |  |  |  |  |  | [config](configs/COCO-InstanceSegmentation/mask_rcnn/mask_rcnn_vitdet_large_100e.py) | [overdrive://COCO-InstanceSegmentation/ViTDet/Mask-RCNN-ViTDet-Large-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/ViTDet/Mask-RCNN-ViTDet-Large-100e.pth) |
| ViT-Huge | 75e |  |  |  |  |  |  | [config](configs/COCO-InstanceSegmentation/mask_rcnn/mask_rcnn_vitdet_huge_75e.py) | [overdrive://COCO-InstanceSegmentation/ViTDet/Mask-RCNN-ViTDet-Huge-75e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/ViTDet/Mask-RCNN-ViTDet-Huge-75e.pth) |

### Cascade Mask R-CNN

| Backbone | Schedule | $\mathrm{AP}^{\mathrm{bbox}}$ | $\mathrm{AP}_{50}^{\mathrm{bbox}}$ | $\mathrm{AP}_{75}^{\mathrm{bbox}}$ | $\mathrm{AP}^{\mathrm{mask}}$ | $\mathrm{AP}_{50}^{\mathrm{mask}}$ | $\mathrm{AP}_{75}^{\mathrm{mask}}$ | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ViT-Base | 100e |  |  |  |  |  |  | [config](configs/COCO-InstanceSegmentation/cascade_mask_rcnn/cascade_mask_rcnn_vitdet_base_100e.py) | [overdrive://COCO-InstanceSegmentation/ViTDet/Cascade-Mask-RCNN-ViTDet-Base-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/ViTDet/Cascade-Mask-RCNN-ViTDet-Base-100e.pth) |
| ViT-Large | 100e |  |  |  |  |  |  | [config](configs/COCO-InstanceSegmentation/cascade_mask_rcnn/cascade_mask_rcnn_vitdet_large_100e.py) | [overdrive://COCO-InstanceSegmentation/ViTDet/Cascade-Mask-RCNN-ViTDet-Large-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/ViTDet/Cascade-Mask-RCNN-ViTDet-Large-100e.pth) |
| ViT-Huge | 75e |  |  |  |  |  |  | [config](configs/COCO-InstanceSegmentation/cascade_mask_rcnn/cascade_mask_rcnn_vitdet_huge_75e.py) | [overdrive://COCO-InstanceSegmentation/ViTDet/Cascade-Mask-RCNN-ViTDet-Huge-75e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/ViTDet/Cascade-Mask-RCNN-ViTDet-Huge-75e.pth) |
