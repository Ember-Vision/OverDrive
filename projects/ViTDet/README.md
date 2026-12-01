# ViTDet

> [Exploring Plain Vision Transformer Backbones for Object Detection](https://arxiv.org/abs/2203.16527)

ViTDet adapts a plain Vision Transformer for object detection by building a feature pyramid from its single-scale output.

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
