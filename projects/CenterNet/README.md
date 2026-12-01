# CenterNet

English | [简体中文](README_zh.md)

> [Objects as Points](https://arxiv.org/abs/1904.07850)

CenterNet detects objects by predicting their bounding box centers as keypoints and regressing the size of each box.

## What's New

### v1.0.0

Initial release of the CenterNet object detection and keypoint detection project built on OverDrive.

- Implement CenterNet detection and keypoint heads with Gaussian heatmap targets, box and keypoint regression, and heatmap-based decoding.
- Provide ResNet and DLA necks, instance-based cropping, and random lighting augmentation.
- Include six 140-epoch COCO training configurations: ResNet-18 and DLA-34 detection, and DLA-34 keypoint detection, each with standard and DCNv2 neck convolutions.
- Provide shared data, optimizer, learning rate, and training configurations, model zoo APIs, package setup, and a distributed training entrypoint.

## Installation

First install OverDrive 1.0.0 or later, including its compiled extension, in the Python environment you will use for CenterNet. Follow the [OverDrive installation guide](../../docs/en/get_started.md#installation).

Then enter the CenterNet project directory and install CenterNet in editable mode in the same environment.

```bash
cd projects/CenterNet
python -m pip install -e . --no-build-isolation
```

## Getting Started

Run the commands below from the CenterNet project directory. The default dataset location is `datasets/coco` in the project directory. For an external dataset root, run `export OVERDRIVE_DATASETS=/path/to/datasets` before launching Python. Use the COCO 2017 instance annotations for object detection and the person keypoint annotations for human keypoint detection. See the [COCO 2017 dataset layout](../../docs/en/get_started.md#coco-2017).

### Training

To train CenterNet with a DLA-34 backbone for object detection on COCO 2017 with eight GPUs, run:

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/centernet_dla34_140e.py \
  --num-gpus 8
```

To resume training, append `--resume` to the training command and use the same output directory.

### Evaluation

Evaluate the final training checkpoint on the COCO 2017 validation split.

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/centernet_dla34_140e.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/centernet_dla34_140e_coco_detection/model_final.pth
```

For human keypoint detection, use the [DLA-34 keypoint configuration](configs/COCO-Keypoint/centernet_dla34_140e.py) in both commands. For evaluation, load `./output/centernet_dla34_140e_coco_keypoint/model_final.pth`.

## Model Zoo

### COCO Detection

| Backbone | DCNv2 | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | No | 140e |  |  |  |  |  |  | [config](configs/COCO-Detection/centernet_resnet18_140e.py) | [overdrive://COCO-Detection/CenterNet/CenterNet-ResNet-18-140e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNet/CenterNet-ResNet-18-140e.pth) |
| ResNet-18 | Yes | 140e |  |  |  |  |  |  | [config](configs/COCO-Detection/centernet_resnet18_dcnv2_140e.py) | [overdrive://COCO-Detection/CenterNet/CenterNet-ResNet-18-DCNv2-140e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNet/CenterNet-ResNet-18-DCNv2-140e.pth) |
| DLA-34 | No | 140e |  |  |  |  |  |  | [config](configs/COCO-Detection/centernet_dla34_140e.py) | [overdrive://COCO-Detection/CenterNet/CenterNet-DLA-34-140e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNet/CenterNet-DLA-34-140e.pth) |
| DLA-34 | Yes | 140e |  |  |  |  |  |  | [config](configs/COCO-Detection/centernet_dla34_dcnv2_140e.py) | [overdrive://COCO-Detection/CenterNet/CenterNet-DLA-34-DCNv2-140e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNet/CenterNet-DLA-34-DCNv2-140e.pth) |

### COCO Keypoint Detection

| Backbone | DCNv2 | Schedule | $\mathrm{AP}^{\mathrm{keypoint}}$ | $\mathrm{AP}_{50}^{\mathrm{keypoint}}$ | $\mathrm{AP}_{75}^{\mathrm{keypoint}}$ | $\mathrm{AP}_{m}^{\mathrm{keypoint}}$ | $\mathrm{AP}_{l}^{\mathrm{keypoint}}$ | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLA-34 | No | 140e |  |  |  |  |  | [config](configs/COCO-Keypoint/centernet_dla34_140e.py) | [overdrive://COCO-Keypoint/CenterNet/CenterNet-DLA-34-140e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Keypoint/CenterNet/CenterNet-DLA-34-140e.pth) |
| DLA-34 | Yes | 140e |  |  |  |  |  | [config](configs/COCO-Keypoint/centernet_dla34_dcnv2_140e.py) | [overdrive://COCO-Keypoint/CenterNet/CenterNet-DLA-34-DCNv2-140e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Keypoint/CenterNet/CenterNet-DLA-34-DCNv2-140e.pth) |
