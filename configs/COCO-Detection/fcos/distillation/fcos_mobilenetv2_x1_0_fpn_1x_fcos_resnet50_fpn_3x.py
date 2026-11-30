from overdrive.config import LazyCall as L
from overdrive.layers import Conv2d
from overdrive.model_zoo import get_config
from overdrive.modeling.distillation import Distiller
from overdrive.modeling.distillation import Edge
from overdrive.modeling.distillation import ModuleOutputsRecorder
from overdrive.modeling.distillation import RecordRef
from overdrive.modeling.loss import PKDLoss
from overdrive.modeling.meta_arch import SingleTeacherDistillation

student = get_config("COCO-Detection/fcos/fcos_mobilenetv2_x1_0_fpn_1x.py").model
student.neck.top_block.in_channels = "${..out_channels}"

teacher = get_config("COCO-Detection/fcos/fcos_resnet50_fpn_3x.py").model

model = L(SingleTeacherDistillation)(
    student=student,
    teacher=teacher,
    teacher_early_stop=True,
    distiller=L(Distiller)(
        recorders=dict(
            student=dict(fpn=L(ModuleOutputsRecorder)(source="neck")),
            teacher=dict(fpn=L(ModuleOutputsRecorder)(source="neck")),
        ),
        edges=[
            L(Edge)(
                name="pkd_p3",
                student=L(RecordRef)(
                    model="student",
                    recorder="fpn",
                    data_idx="p3",
                    connector=L(Conv2d)(in_channels=96, out_channels=256, kernel_size=1, bias=False, norm="BN", activation=""),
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
                    connector=L(Conv2d)(in_channels=96, out_channels=256, kernel_size=1, bias=False, norm="BN", activation=""),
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
                    connector=L(Conv2d)(in_channels=96, out_channels=256, kernel_size=1, bias=False, norm="BN", activation=""),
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
                    connector=L(Conv2d)(in_channels=96, out_channels=256, kernel_size=1, bias=False, norm="BN", activation=""),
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
                    connector=L(Conv2d)(in_channels=96, out_channels=256, kernel_size=1, bias=False, norm="BN", activation=""),
                ),
                teacher=L(RecordRef)(model="teacher", recorder="fpn", data_idx="p7"),
                loss=L(PKDLoss)(loss_weight=6),
            ),
        ],
    ),
)

dataloader = get_config("COCO-Detection/fcos/fcos_mobilenetv2_x1_0_fpn_1x.py").dataloader

optimizer = get_config("COCO-Detection/fcos/fcos_mobilenetv2_x1_0_fpn_1x.py").optimizer

lr_multiplier = get_config("COCO-Detection/fcos/fcos_mobilenetv2_x1_0_fpn_1x.py").lr_multiplier

train = get_config("COCO-Detection/fcos/fcos_mobilenetv2_x1_0_fpn_1x.py").train
train.init_checkpoint = dict(
    student="torchvision://ImageNet/MobileNet-V2-x1.0",
    teacher="overdrive://COCO-Detection/FCOS/FCOS-ResNet-50-FPN-3x",
)
train.output_dir = "./output/fcos_mobilenetv2_x1_0_fpn_1x_distillation"
