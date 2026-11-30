from overdrive.config import LazyCall as L
from overdrive.model_zoo import get_config
from overdrive.modeling.distillation import Distiller
from overdrive.modeling.distillation import Edge
from overdrive.modeling.distillation import ModuleOutputsRecorder
from overdrive.modeling.distillation import RecordRef
from overdrive.modeling.loss import ChannelWiseDivergence
from overdrive.modeling.meta_arch import SingleTeacherDistillation

student = get_config("COCO-Detection/autoassign/autoassign_resnet50_fpn_1x.py").model

teacher = get_config("COCO-Detection/autoassign/autoassign_resnet50_fpn_3x.py").model

model = L(SingleTeacherDistillation)(
    student=student,
    teacher=teacher,
    teacher_early_stop=True,
    distiller=L(Distiller)(
        recorders=dict(
            student=dict(cls_scores=L(ModuleOutputsRecorder)(source="box_head.cls_score")),
            teacher=dict(cls_scores=L(ModuleOutputsRecorder)(source="box_head.cls_score")),
        ),
        edges=[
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
        ],
    ),
)

dataloader = get_config("COCO-Detection/autoassign/autoassign_resnet50_fpn_1x.py").dataloader

optimizer = get_config("COCO-Detection/autoassign/autoassign_resnet50_fpn_1x.py").optimizer

lr_multiplier = get_config("COCO-Detection/autoassign/autoassign_resnet50_fpn_1x.py").lr_multiplier

train = get_config("COCO-Detection/autoassign/autoassign_resnet50_fpn_1x.py").train
train.init_checkpoint = dict(
    student="torchvision://ImageNet/ResNet-50",
    teacher="overdrive://COCO-Detection/AutoAssign/AutoAssign-ResNet-50-FPN-3x",
)
train.output_dir = "./output/autoassign_resnet50_fpn_1x_distillation"
