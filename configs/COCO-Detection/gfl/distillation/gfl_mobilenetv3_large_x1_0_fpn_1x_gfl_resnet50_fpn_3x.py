from torch.nn import Flatten
from torch.nn import Unflatten
from torchvision.ops.misc import Permute

from overdrive.config import LazyCall as L
from overdrive.layers import Conv2d
from overdrive.model_zoo import get_config
from overdrive.modeling.distillation import Distiller
from overdrive.modeling.distillation import Edge
from overdrive.modeling.distillation import ModuleOutputsRecorder
from overdrive.modeling.distillation import RecordRef
from overdrive.modeling.loss import ChannelWiseDivergence
from overdrive.modeling.loss import KLDivergence
from overdrive.modeling.loss import PKDLoss
from overdrive.modeling.meta_arch import SingleTeacherDistillation

student = get_config("COCO-Detection/gfl/gfl_mobilenetv3_large_x1_0_fpn_1x.py").model

teacher = get_config("COCO-Detection/gfl/gfl_resnet50_fpn_3x.py").model

model = L(SingleTeacherDistillation)(
    student=student,
    teacher=teacher,
    teacher_early_stop=True,
    distiller=L(Distiller)(
        recorders=dict(
            student=dict(
                fpn=L(ModuleOutputsRecorder)(source="neck"),
                cls_scores=L(ModuleOutputsRecorder)(source="box_head.cls_score"),
                bbox_p3=L(ModuleOutputsRecorder)(source="box_head.scales.0"),
                bbox_p4=L(ModuleOutputsRecorder)(source="box_head.scales.1"),
                bbox_p5=L(ModuleOutputsRecorder)(source="box_head.scales.2"),
                bbox_p6=L(ModuleOutputsRecorder)(source="box_head.scales.3"),
                bbox_p7=L(ModuleOutputsRecorder)(source="box_head.scales.4"),
            ),
            teacher=dict(
                fpn=L(ModuleOutputsRecorder)(source="neck"),
                cls_scores=L(ModuleOutputsRecorder)(source="box_head.cls_score"),
                bbox_p3=L(ModuleOutputsRecorder)(source="box_head.scales.0"),
                bbox_p4=L(ModuleOutputsRecorder)(source="box_head.scales.1"),
                bbox_p5=L(ModuleOutputsRecorder)(source="box_head.scales.2"),
                bbox_p6=L(ModuleOutputsRecorder)(source="box_head.scales.3"),
                bbox_p7=L(ModuleOutputsRecorder)(source="box_head.scales.4"),
            ),
        ),
        edges=[
            L(Edge)(
                name="pkd_p3",
                student=L(RecordRef)(
                    model="student",
                    recorder="fpn",
                    data_idx="p3",
                    connector=L(Conv2d)(in_channels=128, out_channels=256, kernel_size=1, bias=False, norm="BN", activation=""),
                ),
                teacher=L(RecordRef)(model="teacher", recorder="fpn", data_idx="p3"),
                loss=L(PKDLoss)(loss_weight=6),
            ),
            L(Edge)(
                name="pkd_p4",
                student=L(RecordRef)(
                    model="student",
                    recorder="fpn",
                    data_idx="p4",
                    connector=L(Conv2d)(in_channels=128, out_channels=256, kernel_size=1, bias=False, norm="BN", activation=""),
                ),
                teacher=L(RecordRef)(model="teacher", recorder="fpn", data_idx="p4"),
                loss=L(PKDLoss)(loss_weight=6),
            ),
            L(Edge)(
                name="pkd_p5",
                student=L(RecordRef)(
                    model="student",
                    recorder="fpn",
                    data_idx="p5",
                    connector=L(Conv2d)(in_channels=128, out_channels=256, kernel_size=1, bias=False, norm="BN", activation=""),
                ),
                teacher=L(RecordRef)(model="teacher", recorder="fpn", data_idx="p5"),
                loss=L(PKDLoss)(loss_weight=6),
            ),
            L(Edge)(
                name="pkd_p6",
                student=L(RecordRef)(
                    model="student",
                    recorder="fpn",
                    data_idx="p6",
                    connector=L(Conv2d)(in_channels=128, out_channels=256, kernel_size=1, bias=False, norm="BN", activation=""),
                ),
                teacher=L(RecordRef)(model="teacher", recorder="fpn", data_idx="p6"),
                loss=L(PKDLoss)(loss_weight=6),
            ),
            L(Edge)(
                name="pkd_p7",
                student=L(RecordRef)(
                    model="student",
                    recorder="fpn",
                    data_idx="p7",
                    connector=L(Conv2d)(in_channels=128, out_channels=256, kernel_size=1, bias=False, norm="BN", activation=""),
                ),
                teacher=L(RecordRef)(model="teacher", recorder="fpn", data_idx="p7"),
                loss=L(PKDLoss)(loss_weight=6),
            ),
            L(Edge)(
                name="cwd_p3",
                student=L(RecordRef)(model="student", recorder="cls_scores", record_idx=0),
                teacher=L(RecordRef)(model="teacher", recorder="cls_scores", record_idx=0),
                loss=L(ChannelWiseDivergence)(loss_weight=1),
            ),
            L(Edge)(
                name="cwd_p4",
                student=L(RecordRef)(model="student", recorder="cls_scores", record_idx=1),
                teacher=L(RecordRef)(model="teacher", recorder="cls_scores", record_idx=1),
                loss=L(ChannelWiseDivergence)(loss_weight=1),
            ),
            L(Edge)(
                name="cwd_p5",
                student=L(RecordRef)(model="student", recorder="cls_scores", record_idx=2),
                teacher=L(RecordRef)(model="teacher", recorder="cls_scores", record_idx=2),
                loss=L(ChannelWiseDivergence)(loss_weight=1),
            ),
            L(Edge)(
                name="cwd_p6",
                student=L(RecordRef)(model="student", recorder="cls_scores", record_idx=3),
                teacher=L(RecordRef)(model="teacher", recorder="cls_scores", record_idx=3),
                loss=L(ChannelWiseDivergence)(loss_weight=1),
            ),
            L(Edge)(
                name="cwd_p7",
                student=L(RecordRef)(model="student", recorder="cls_scores", record_idx=4),
                teacher=L(RecordRef)(model="teacher", recorder="cls_scores", record_idx=4),
                loss=L(ChannelWiseDivergence)(loss_weight=1),
            ),
            L(Edge)(
                name="kl_p3",
                student=L(RecordRef)(
                    model="student",
                    recorder="bbox_p3",
                    connector=[
                        L(Permute)(dims=[0, 2, 3, 1]),
                        L(Unflatten)(dim=-1, unflattened_size=(4, 17)),
                        L(Flatten)(start_dim=0, end_dim=3),
                    ],
                ),
                teacher=L(RecordRef)(
                    model="teacher",
                    recorder="bbox_p3",
                    connector=[
                        L(Permute)(dims=[0, 2, 3, 1]),
                        L(Unflatten)(dim=-1, unflattened_size=(4, 17)),
                        L(Flatten)(start_dim=0, end_dim=3),
                    ],
                ),
                loss=L(KLDivergence)(tau=1.0, reduction="batchmean", loss_weight=1.0),
            ),
            L(Edge)(
                name="kl_p4",
                student=L(RecordRef)(
                    model="student",
                    recorder="bbox_p4",
                    connector=[
                        L(Permute)(dims=[0, 2, 3, 1]),
                        L(Unflatten)(dim=-1, unflattened_size=(4, 17)),
                        L(Flatten)(start_dim=0, end_dim=3),
                    ],
                ),
                teacher=L(RecordRef)(
                    model="teacher",
                    recorder="bbox_p4",
                    connector=[
                        L(Permute)(dims=[0, 2, 3, 1]),
                        L(Unflatten)(dim=-1, unflattened_size=(4, 17)),
                        L(Flatten)(start_dim=0, end_dim=3),
                    ],
                ),
                loss=L(KLDivergence)(tau=1.0, reduction="batchmean", loss_weight=1.0),
            ),
            L(Edge)(
                name="kl_p5",
                student=L(RecordRef)(
                    model="student",
                    recorder="bbox_p5",
                    connector=[
                        L(Permute)(dims=[0, 2, 3, 1]),
                        L(Unflatten)(dim=-1, unflattened_size=(4, 17)),
                        L(Flatten)(start_dim=0, end_dim=3),
                    ],
                ),
                teacher=L(RecordRef)(
                    model="teacher",
                    recorder="bbox_p5",
                    connector=[
                        L(Permute)(dims=[0, 2, 3, 1]),
                        L(Unflatten)(dim=-1, unflattened_size=(4, 17)),
                        L(Flatten)(start_dim=0, end_dim=3),
                    ],
                ),
                loss=L(KLDivergence)(tau=1.0, reduction="batchmean", loss_weight=1.0),
            ),
            L(Edge)(
                name="kl_p6",
                student=L(RecordRef)(
                    model="student",
                    recorder="bbox_p6",
                    connector=[
                        L(Permute)(dims=[0, 2, 3, 1]),
                        L(Unflatten)(dim=-1, unflattened_size=(4, 17)),
                        L(Flatten)(start_dim=0, end_dim=3),
                    ],
                ),
                teacher=L(RecordRef)(
                    model="teacher",
                    recorder="bbox_p6",
                    connector=[
                        L(Permute)(dims=[0, 2, 3, 1]),
                        L(Unflatten)(dim=-1, unflattened_size=(4, 17)),
                        L(Flatten)(start_dim=0, end_dim=3),
                    ],
                ),
                loss=L(KLDivergence)(tau=1.0, reduction="batchmean", loss_weight=1.0),
            ),
            L(Edge)(
                name="kl_p7",
                student=L(RecordRef)(
                    model="student",
                    recorder="bbox_p7",
                    connector=[
                        L(Permute)(dims=[0, 2, 3, 1]),
                        L(Unflatten)(dim=-1, unflattened_size=(4, 17)),
                        L(Flatten)(start_dim=0, end_dim=3),
                    ],
                ),
                teacher=L(RecordRef)(
                    model="teacher",
                    recorder="bbox_p7",
                    connector=[
                        L(Permute)(dims=[0, 2, 3, 1]),
                        L(Unflatten)(dim=-1, unflattened_size=(4, 17)),
                        L(Flatten)(start_dim=0, end_dim=3),
                    ],
                ),
                loss=L(KLDivergence)(tau=1.0, reduction="batchmean", loss_weight=1.0),
            ),
        ],
    ),
)

dataloader = get_config("COCO-Detection/gfl/gfl_mobilenetv3_large_x1_0_fpn_1x.py").dataloader

optimizer = get_config("COCO-Detection/gfl/gfl_mobilenetv3_large_x1_0_fpn_1x.py").optimizer

lr_multiplier = get_config("COCO-Detection/gfl/gfl_mobilenetv3_large_x1_0_fpn_1x.py").lr_multiplier

train = get_config("COCO-Detection/gfl/gfl_mobilenetv3_large_x1_0_fpn_1x.py").train
train.init_checkpoint = dict(
    student="torchvision://ImageNet/MobileNet-V3-Large-x1.0",
    teacher="overdrive://COCO-Detection/GFL/GFL-ResNet-50-FPN-3x",
)
train.output_dir = "./output/gfl_mobilenetv3_large_x1_0_fpn_1x_distillation"
