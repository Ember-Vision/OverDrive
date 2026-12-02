# Changelog

English | [简体中文](../zh/changelog.md)

**Contents**

- [v1.1.0](#v110)
- [v1.0.0](#v100)

## v1.1.0

This release adds five projects with COCO configurations and training entry points.

### Supported Algorithms

- **Object detection**: DN-DETR, DINO, ViTDet, CenterNet, and RTMDet.
- **Instance segmentation**: ViTDet configurations for Mask R-CNN and Cascade Mask R-CNN.
- **Keypoint detection**: CenterNet with a DLA-34 backbone.

### Model Components and Optimization

- PVTv2 and MobileViT backbones.
- GhostPAN neck for multi-scale feature fusion.
- MuSGD optimizer.

## v1.0.0

The first release of OverDrive provides a modular PyTorch framework for object detection, instance segmentation, keypoint detection, semantic segmentation, and panoptic segmentation.

### Supported Algorithms

- **Object detection**: Faster R-CNN, Cascade R-CNN, RetinaNet, FCOS, ATSS, GFL, AutoAssign, DETR, Conditional DETR, DAB-DETR, and Deformable DETR.
- **Instance segmentation**: Mask R-CNN and Cascade Mask R-CNN.
- **Keypoint detection**: Keypoint R-CNN.
- **Semantic segmentation**: DeepLab v3, DeepLab v3+, and UPerNet.
- **Panoptic segmentation**: PanopticFPN.

### Models and Configuration

- Modular backbones, necks, prediction heads, loss functions, and postprocessing components.
- Reusable recorders, connectors, and directed loss edges for feature and prediction matching.
- Python LazyConfig for experiment configuration, with configuration reuse, object instantiation, and command-line overrides.
- Shared configurations for models, data pipelines, optimizers, and learning rate schedules.
- Experiment configurations with different backbones and training schedules.

### Training and Evaluation

- Epoch-based and iteration-based training.
- Distributed training, mixed precision, and gradient accumulation.
- Knowledge distillation with a frozen teacher, configurable distillation losses, and student-only evaluation.
- Checkpoint resumption, checkpoint management, and TensorBoard logging.
- Evaluators for object detection, instance segmentation, keypoint detection, semantic segmentation, and panoptic segmentation.

### Data and Inference

- Dataset interfaces for COCO, LVIS, Cityscapes, ADE20K, PASCAL VOC, and VisDrone.
- Custom dataset registration and configurable data augmentation.
- Image, video, and webcam inference with result visualization.
- A Python inference API.

### Documentation

- English and Chinese READMEs, installation instructions, and user guides.
- Instructions for dataset preparation, training, evaluation, and inference.
- Advanced guides for configuration, custom datasets, and [knowledge distillation](distillation.md), along with troubleshooting FAQs.
