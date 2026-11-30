# DN-DETR

English | [简体中文](README_zh.md)

> [DN-DETR: Accelerate DETR Training by Introducing Query DeNoising](https://arxiv.org/abs/2203.01305)

DN-DETR speeds up DETR training by teaching the decoder to reconstruct ground-truth labels and boxes from noisy queries.

## What's New

### v1.0.0

Initial release of the DN-DETR object detection project built on OverDrive.

- Implement denoising query generation, transformer encoding and decoding, matching and denoising losses, and iterative box refinement.
- Provide a ResNet-50 DN-DETR model and a 50-epoch COCO detection configuration.
- Include multi-scale COCO data augmentation, optimizer and training configurations, model zoo APIs, and a distributed training entrypoint.

## Installation

First install OverDrive 1.0.0 or later, including its compiled extension, in the Python environment you will use for DN-DETR. Follow the [OverDrive installation guide](../../docs/en/get_started.md#installation).

Then enter the DN-DETR project directory and install DN-DETR in editable mode in the same environment.

```bash
cd projects/DN-DETR
python -m pip install -e . --no-build-isolation
```

## Getting Started

Run the commands below from the DN-DETR project directory. The ResNet-50 configuration uses the COCO 2017 training and validation splits. The default dataset location is `datasets/coco` in the project directory. For an external dataset root, run `export OVERDRIVE_DATASETS=/path/to/datasets` before launching Python. See the [COCO 2017 dataset layout](../../docs/en/get_started.md#coco-2017).

### Training

To train DN-DETR with a ResNet-50 backbone on eight GPUs, run:

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/dn_detr_resnet50_50e.py \
  --num-gpus 8
```

The trainer's built-in hook saves the best checkpoint.

To resume training, append `--resume` to the training command and use the same output directory.

### Evaluation

Evaluate the final training checkpoint on COCO 2017 val.

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/dn_detr_resnet50_50e.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/dn_detr_resnet50_50e_coco_detection/model_final.pth
```

## Model Zoo

### COCO Detection

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 50e |  |  |  |  |  |  | [config](configs/COCO-Detection/dn_detr_resnet50_50e.py) | [overdrive://COCO-Detection/DN-DETR/DN-DETR-ResNet-50-50e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/DN-DETR/DN-DETR-ResNet-50-50e.pth) |
