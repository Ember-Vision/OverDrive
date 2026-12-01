from functools import partial

from omegaconf import OmegaConf
from overdrive.config import LazyCall as L
from overdrive.config import instantiate
from overdrive.data import DatasetMapper
from overdrive.data import build_detection_test_loader
from overdrive.data import build_detection_train_loader
from overdrive.data import get_detection_dataset_dicts
from overdrive.data import transforms as T
from overdrive.engine.hook import SwitchDataloaderHook

from rtmdet.data.transforms import RandomHSV
from rtmdet.model_zoo import get_config

model = get_config("common/models/rtmdet_small.py").model

dataloader = OmegaConf.create()

dataloader.train = L(build_detection_train_loader)(
    dataset=L(get_detection_dataset_dicts)(names=["coco_2017_train"]),
    mapper=L(DatasetMapper)(
        is_train=True,
        augmentations=[
            L(T.Mosaic)(
                img_scale=(1280, 1280),
                max_cached_images=40,
                pad_val=114.0,
            ),
            L(T.ResizeScale)(
                min_scale=0.5,
                max_scale=2.0,
                target_short_edge=1280,
                target_long_edge=1280,
            ),
            L(T.RandomCrop)(
                crop_type="absolute",
                crop_size=(640, 640),
                prob=1.0,
            ),
            L(RandomHSV)(
                hue_delta=5,
                saturation_delta=30,
                value_delta=30,
            ),
            L(T.RandomFlip)(
                prob=0.5,
                direction="horizontal",
            ),
            L(T.FixedSizeCrop)(
                crop_size=(640, 640),
                pad=True,
                pad_value=114,
            ),
            L(T.Mixup)(
                alpha=32.0,
                beta=32.0,
                max_cached_images=20,
            ),
        ],
        image_format="BGR",
    ),
    aspect_ratio_grouping=False,
    persistent_workers=True,
    pin_memory=True,
    total_batch_size=256,
    num_workers=10,
)

dataloader.train2 = L(build_detection_train_loader)(
    dataset=L(get_detection_dataset_dicts)(names=["coco_2017_train"]),
    mapper=L(DatasetMapper)(
        is_train=True,
        augmentations=[
            L(T.ResizeScale)(
                min_scale=0.5,
                max_scale=2.0,
                target_short_edge=640,
                target_long_edge=640,
            ),
            L(T.RandomCrop)(
                crop_type="absolute",
                crop_size=(640, 640),
                prob=1.0,
            ),
            L(RandomHSV)(
                hue_delta=5,
                saturation_delta=30,
                value_delta=30,
            ),
            L(T.RandomFlip)(
                prob=0.5,
                direction="horizontal",
            ),
            L(T.FixedSizeCrop)(
                crop_size=(640, 640),
                pad=True,
                pad_value=114,
            ),
        ],
        image_format="${...train.mapper.image_format}",
    ),
    aspect_ratio_grouping=False,
    persistent_workers=True,
    pin_memory=True,
    total_batch_size=256,
    num_workers=10,
)

dataloader.test = L(build_detection_test_loader)(
    dataset=L(get_detection_dataset_dicts)(
        names=["coco_2017_val"],
        filter_empty=False,
    ),
    mapper=L(DatasetMapper)(
        is_train=False,
        augmentations=[
            L(T.LetterBox)(
                shape=(640, 640),
                size_divisibility=32,
                pad_value=114,
            )
        ],
        image_format="${...train.mapper.image_format}",
    ),
    batch_size=32,
    num_workers=10,
)

optimizer = get_config("common/optim.py").AdamW

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_300e

train = get_config("common/train.py").train
train.output_dir = "./output/rtmdet_small_300e_coco_detection"
train.custom_hooks = [
    L(SwitchDataloaderHook)(
        switch_step=280,
        dataloader_builder=partial(instantiate, dataloader.train2),
        by="epoch",
    ),
]
train.init_checkpoint = "openmmlab://mmyolo/ImageNet/CSPNeXt-Small"
