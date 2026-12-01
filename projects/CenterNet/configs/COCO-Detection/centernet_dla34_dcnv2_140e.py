from .centernet_dla34_140e import dataloader
from .centernet_dla34_140e import lr_multiplier
from .centernet_dla34_140e import model
from .centernet_dla34_140e import optimizer
from .centernet_dla34_140e import train

model.neck.conv_op = "DCNv2"

train.output_dir = "./output/centernet_dla34_dcnv2_140e_coco_detection"
