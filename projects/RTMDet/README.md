# RTMDet

English | [简体中文](README_zh.md)

> [RTMDet: An Empirical Study of Designing Real-Time Object Detectors](https://arxiv.org/abs/2212.07784)

RTMDet is a real-time object detector that combines large-kernel depthwise convolutions with dynamic soft-label assignment.

## What's New

### v1.0.0

Initial release of the RTMDet object detection project built on OverDrive.

- Implement CSPNeXt backbone and PAFPN neck, RTMDet detection head, and dynamic soft-label assignment.
- Use a two-stage augmentation strategy, switching from Mosaic and MixUp to a simpler pipeline for the final 20 epochs.
- Provide five 300-epoch COCO detection configurations for CSPNeXt-Tiny, Small, Medium, Large, and Xlarge.
- Include shared data, optimizer, schedule, and training configurations, a model zoo API, package setup, and a distributed training entrypoint.

## Installation

First install OverDrive 1.0.0 or later, including its compiled extension, in the Python environment you will use for RTMDet. Follow the [OverDrive installation guide](../../docs/en/get_started.md#installation).

Then enter the RTMDet project directory and install RTMDet in editable mode in the same environment.

```bash
cd projects/RTMDet
python -m pip install -e . --no-build-isolation
```

## Getting Started

Run the commands below from the RTMDet project directory. The configurations use the COCO 2017 training and validation splits. The default dataset location is `datasets/coco` in the project directory. For an external dataset root, run `export OVERDRIVE_DATASETS=/path/to/datasets` before launching Python. See the [COCO 2017 dataset layout](../../docs/en/get_started.md#coco-2017).

### Training

To train RTMDet-Tiny on COCO 2017 for 300 epochs with eight GPUs, run:

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/rtmdet_tiny_300e.py \
  --num-gpus 8
```

To resume training, append `--resume` to the training command and use the same output directory.

### Evaluation

Evaluate the final training checkpoint on the COCO 2017 validation split.

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/rtmdet_tiny_300e.py \
  --num-gpus 8 --eval-only \
  train.init_checkpoint=./output/rtmdet_tiny_300e_coco_detection/model_final.pth
```

## Model Zoo

### COCO Detection

| Backbone | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CSPNeXt-Tiny | 300e |  |  |  |  |  |  | [config](configs/COCO-Detection/rtmdet_tiny_300e.py) | [overdrive://COCO-Detection/RTMDet/RTMDet-Tiny-300e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RTMDet/RTMDet-Tiny-300e.pth) |
| CSPNeXt-Small | 300e |  |  |  |  |  |  | [config](configs/COCO-Detection/rtmdet_small_300e.py) | [overdrive://COCO-Detection/RTMDet/RTMDet-Small-300e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RTMDet/RTMDet-Small-300e.pth) |
| CSPNeXt-Medium | 300e |  |  |  |  |  |  | [config](configs/COCO-Detection/rtmdet_medium_300e.py) | [overdrive://COCO-Detection/RTMDet/RTMDet-Medium-300e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RTMDet/RTMDet-Medium-300e.pth) |
| CSPNeXt-Large | 300e |  |  |  |  |  |  | [config](configs/COCO-Detection/rtmdet_large_300e.py) | [overdrive://COCO-Detection/RTMDet/RTMDet-Large-300e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RTMDet/RTMDet-Large-300e.pth) |
| CSPNeXt-Xlarge | 300e |  |  |  |  |  |  | [config](configs/COCO-Detection/rtmdet_xlarge_300e.py) | [overdrive://COCO-Detection/RTMDet/RTMDet-Xlarge-300e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/RTMDet/RTMDet-Xlarge-300e.pth) |
