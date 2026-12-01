# DINO

English | [简体中文](README_zh.md)

> [DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection](https://arxiv.org/abs/2203.03605)

DINO extends DETR with contrastive denoising, mixed query selection for anchor initialization, and Look Forward Twice for box refinement.

## What's New

### v1.0.0

Initial release of the DINO object detection project built on OverDrive.

- Implement DINO with contrastive denoising queries, mixed query selection, multi-scale deformable attention, and Look Forward Twice box refinement.
- Provide a ResNet-50 DINO model with 1x and 3x COCO detection configurations.
- Include multi-scale COCO data augmentation, optimizer and training configurations, model zoo APIs, and a distributed training entrypoint.

## Installation

First install OverDrive 1.0.0 or later, including its compiled extension, in the Python environment you will use for DINO. Follow the [OverDrive installation guide](../../docs/en/get_started.md#installation).

Then enter the DINO project directory and install DINO in editable mode in the same environment.

```bash
cd projects/DINO
python -m pip install -e . --no-build-isolation
```

## Getting Started

Run the commands below from the DINO project directory. The configurations use the COCO 2017 training and validation splits. The default dataset location is `datasets/coco` in the project directory. For an external dataset root, run `export OVERDRIVE_DATASETS=/path/to/datasets` before launching Python. See the [COCO 2017 dataset layout](../../docs/en/get_started.md#coco-2017).

### Training

To train four-scale DINO with a ResNet-50 backbone on eight GPUs, run:

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/dino_resnet50_1x.py \
  --num-gpus 8
```

To resume training, append `--resume` to the training command and use the same output directory.

### Evaluation

Evaluate the final training checkpoint on the COCO 2017 validation split.

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/dino_resnet50_1x.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/dino_resnet50_1x_coco_detection/model_final.pth
```

## Model Zoo

### COCO Detection

| Backbone | Feature Levels | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 4 | 1x |  |  |  |  |  |  | [config](configs/COCO-Detection/dino_resnet50_1x.py) | [overdrive://COCO-Detection/DINO/DINO-ResNet-50-1x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/DINO/DINO-ResNet-50-1x.pth) |
| ResNet-50 | 4 | 3x |  |  |  |  |  |  | [config](configs/COCO-Detection/dino_resnet50_3x.py) | [overdrive://COCO-Detection/DINO/DINO-ResNet-50-3x](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/DINO/DINO-ResNet-50-3x.pth) |
