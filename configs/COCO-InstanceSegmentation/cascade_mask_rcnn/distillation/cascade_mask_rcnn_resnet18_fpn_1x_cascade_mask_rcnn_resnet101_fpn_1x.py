from overdrive.config import LazyCall as L
from overdrive.model_zoo import get_config
from overdrive.modeling.distillation import Distiller
from overdrive.modeling.distillation import Edge
from overdrive.modeling.distillation import ModuleOutputsRecorder
from overdrive.modeling.distillation import RecordRef
from overdrive.modeling.loss import PKDLoss
from overdrive.modeling.meta_arch import SingleTeacherDistillation

student = get_config("COCO-InstanceSegmentation/cascade_mask_rcnn/cascade_mask_rcnn_resnet18_fpn_1x.py").model

teacher = get_config("COCO-InstanceSegmentation/cascade_mask_rcnn/cascade_mask_rcnn_resnet101_fpn_1x.py").model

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
                name="pkd_p2",
                student=L(RecordRef)(model="student", recorder="fpn", data_idx="p2"),
                teacher=L(RecordRef)(model="teacher", recorder="fpn", data_idx="p2"),
                loss=L(PKDLoss)(loss_weight=6),
            ),
            L(Edge)(
                name="pkd_p3",
                student=L(RecordRef)(model="student", recorder="fpn", data_idx="p3"),
                teacher=L(RecordRef)(model="teacher", recorder="fpn", data_idx="p3"),
                loss=L(PKDLoss)(loss_weight=6),
            ),
            L(Edge)(
                name="pkd_p4",
                student=L(RecordRef)(model="student", recorder="fpn", data_idx="p4"),
                teacher=L(RecordRef)(model="teacher", recorder="fpn", data_idx="p4"),
                loss=L(PKDLoss)(loss_weight=6),
            ),
            L(Edge)(
                name="pkd_p5",
                student=L(RecordRef)(model="student", recorder="fpn", data_idx="p5"),
                teacher=L(RecordRef)(model="teacher", recorder="fpn", data_idx="p5"),
                loss=L(PKDLoss)(loss_weight=6),
            ),
            L(Edge)(
                name="pkd_p6",
                student=L(RecordRef)(model="student", recorder="fpn", data_idx="p6"),
                teacher=L(RecordRef)(model="teacher", recorder="fpn", data_idx="p6"),
                loss=L(PKDLoss)(loss_weight=6),
            ),
        ],
    ),
)

dataloader = get_config("COCO-InstanceSegmentation/cascade_mask_rcnn/cascade_mask_rcnn_resnet18_fpn_1x.py").dataloader

optimizer = get_config("COCO-InstanceSegmentation/cascade_mask_rcnn/cascade_mask_rcnn_resnet18_fpn_1x.py").optimizer

lr_multiplier = get_config("COCO-InstanceSegmentation/cascade_mask_rcnn/cascade_mask_rcnn_resnet18_fpn_1x.py").lr_multiplier

train = get_config("COCO-InstanceSegmentation/cascade_mask_rcnn/cascade_mask_rcnn_resnet18_fpn_1x.py").train
train.init_checkpoint = dict(
    student="torchvision://ImageNet/ResNet-18",
    teacher="overdrive://COCO-InstanceSegmentation/Cascade-Mask-RCNN/Cascade-Mask-RCNN-ResNet-101-FPN-1x",
)
train.output_dir = "./output/cascade_mask_rcnn_resnet18_fpn_1x_distillation"
