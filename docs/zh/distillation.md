# 知识蒸馏

[返回 README](../../README_zh.md) | [English](../en/distillation.md) | 简体中文

知识蒸馏利用学生自身的任务损失和预训练教师的观测值训练学生。OverDrive 通过 `SingleTeacherDistillation` 和 `DistillTrainer` 实现这一流程：教师参数被冻结，评估时仅运行学生。

- [训练流程](#训练流程)
- [现有配置](#现有配置)
- [蒸馏组件](#蒸馏组件)
- [编写配置](#编写配置)
- [Recorder 与记录选择](#recorder-与记录选择)
- [Connector 与损失函数](#connector-与损失函数)
- [教师执行与 Delivery](#教师执行与-delivery)
- [恢复训练与评估](#恢复训练与评估)
- [导出学生模型](#导出学生模型)
- [常见问题](#常见问题)

## 训练流程

先完成[安装](get_started.md#安装)与 [COCO 数据准备](get_started.md#数据准备)，以下命令均在仓库根目录执行。示例使用 ATSS ResNet-50 FPN 作为学生、Faster R-CNN ResNet-50 FPN 作为教师。

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_faster_rcnn_resnet50_3x.py \
  --num-gpus 1 \
  train.output_dir=./output/atss_r50_distill \
  dataloader.train.total_batch_size=2 \
  optimizer.lr=0.00125
```

原配置使用全局 batch size `16`、学习率 `0.01`、训练 `12` 个 epoch。上例减小 batch size 并按比例缩放学习率，实际训练计划请根据实验调整。框架不会根据 GPU 数量自动缩放学习率。

单机 8 卡可沿用原始 batch size 与学习率：

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_faster_rcnn_resnet50_3x.py \
  --num-gpus 8 --dist-url auto \
  train.output_dir=./output/atss_r50_distill_8gpu
```

多机启动参数 `--num-machines`、`--machine-rank` 和 `--dist-url` 与[分布式训练指南](get_started.md#多卡与多机训练)相同。每个进程同时持有学生和教师，增加 GPU 数量不会将两个模型分别分配到不同 GPU。全局 batch size 必须能被总进程数整除。

`DistillTrainer` 继承通用训练器的 AMP、梯度累积、梯度裁剪、日志和 Hook 能力。例如可追加 `train.amp.enable=true train.amp.mixed_precision=fp16`；梯度累积由 `train.gradient_accumulation_steps` 控制。有效 batch size 为 `total_batch_size × gradient_accumulation_steps`。

### 初始化权重

蒸馏配置分别初始化两个模型：

```python
train.init_checkpoint = dict(
    student="torchvision://ImageNet/ResNet-50",
    teacher="overdrive://COCO-Detection/Faster-RCNN/Faster-RCNN-ResNet-50-FPN-3x",
)
```

字典形式必须同时提供 `student`、`teacher` 两个键。学生可以使用骨干网络预训练权重；教师应使用与其架构、任务及类别定义匹配的已训练权重。教师如果仅加载 ImageNet 骨干权重，其任务头仍未训练，冻结后也不会得到更新。对应路径为空时跳过该子模型的权重加载。

使用本地教师时，在训练命令末尾追加 `train.init_checkpoint.teacher=/path/to/teacher.pth`。将 `train.init_checkpoint` 整体设为**字符串**时，加载的是包含 `student.`、`teacher.` 和 `distiller.` 键的完整蒸馏封装权重。整体设为空字符串会跳过封装权重加载，并记录教师尚未初始化的警告。

## 现有配置

下表中的配置均位于 `configs/COCO-Detection/`。

| 学生 | 教师 | 蒸馏信号 | 配置 |
| --- | --- | --- | --- |
| ATSS R50 FPN | Faster R-CNN R50 FPN，3x | FPN `p3`–`p6` 上的 PKD | [ATSS 配置](../../configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_faster_rcnn_resnet50_3x.py) |
| GFL R50 FPN | Cascade R-CNN R101 FPN，1x | FPN `p3`–`p6` 上的 PKD | [GFL 配置](../../configs/COCO-Detection/gfl/distillation/gfl_resnet50_fpn_1x_cascade_rcnn_resnet101_1x.py) |
| RetinaNet R50 FPN | Faster R-CNN R50 FPN，3x | FPN `p3`–`p6` 上的 PKD | [RetinaNet R50 配置](../../configs/COCO-Detection/retinanet/distillation/retinanet_resnet50_fpn_1x_faster_rcnn_resnet50_3x.py) |
| RetinaNet R18 FPN | RetinaNet R50 FPN，3x | 分类输出 `p3`–`p7` 上的 Channel-wise Divergence | [RetinaNet R18 配置](../../configs/COCO-Detection/retinanet/distillation/retinanet_resnet18_fpn_1x_retinanet_resnet_50_fpn_3x.py) |

ATSS、GFL 示例继承按 epoch 训练的计划，RetinaNet 示例继承按 iteration 训练的计划；检查点与评估周期使用对应模式的单位。教师名称中的 `1x`、`3x` 表示其预训练实验设置，蒸馏训练计划由学生配置提供。

## 蒸馏组件

| 组件 | 职责 |
| --- | --- |
| `SingleTeacherDistillation` | 以固定别名 `student`、`teacher` 管理模型；先运行教师，返回学生任务损失与蒸馏损失 |
| `Distiller` | 将具名 Recorder 绑定到模型，校验观测值并计算配置的损失边 |
| `Recorder` | 记录模块、函数、方法或参数的观测值 |
| `RecordRef` | 选择某次调用及其内部数据，并按需应用 Connector |
| `Edge` | 将教师观测值 detach 后，调用 `loss(student_value, teacher_value, **kwargs)` |
| `DistillTrainer` | 复用通用训练循环，处理学生与教师的独立初始化 |

每个训练 microbatch 的执行顺序为：

1. 在 `torch.no_grad()` 下运行冻结教师，记录所需观测值。
2. 保留梯度运行学生，收集任务损失与观测值。
3. 解析各条边，对教师观测值执行 detach，加入蒸馏损失。
4. 前向结束后清理当前批次的记录；返回的损失张量仍保留反向传播所需的计算图。

训练目标为学生任务损失加上所有边的蒸馏损失。学生输出使用原始键名，例如任务损失 `loss_cls` 和仅用于日志的指标 `[metric]acc`。蒸馏损失的日志键名为 `distill/loss_<edge_name>`，未指定边名时使用 `edge_<index>`。同一个 Distiller 内的边名必须唯一。

## 编写配置

下面是完整的 LazyConfig 示例。保存为 `configs/my_distillation.py`，通过 `tools/train_distill.py --config-file configs/my_distillation.py` 启动。

```python
from overdrive.config import LazyCall as L
from overdrive.model_zoo import get_config
from overdrive.modeling.distillation import Distiller
from overdrive.modeling.distillation import Edge
from overdrive.modeling.distillation import ModuleOutputsRecorder
from overdrive.modeling.distillation import RecordRef
from overdrive.modeling.loss import PKDLoss
from overdrive.modeling.meta_arch import SingleTeacherDistillation

base = get_config("COCO-Detection/atss/atss_resnet50_fpn_1x.py")

model = L(SingleTeacherDistillation)(
    student=base.model,
    teacher=get_config("COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_3x.py").model,
    teacher_early_stop=True,
    distiller=L(Distiller)(
        recorders={name: dict(fpn=L(ModuleOutputsRecorder)(source="neck")) for name in ("student", "teacher")},
        edges=[
            L(Edge)(
                name=f"pkd_{level}",
                student=L(RecordRef)(model="student", recorder="fpn", data_idx=level),
                teacher=L(RecordRef)(model="teacher", recorder="fpn", data_idx=level),
                loss=L(PKDLoss)(loss_weight=6.0),
            )
            for level in ("p3", "p4", "p5", "p6")
        ],
    ),
)

dataloader = base.dataloader
optimizer = base.optimizer
lr_multiplier = base.lr_multiplier
train = base.train
train.init_checkpoint = dict(
    student="torchvision://ImageNet/ResNet-50",
    teacher="overdrive://COCO-Detection/Faster-RCNN/Faster-RCNN-ResNet-50-FPN-3x",
)
train.output_dir = "./output/my_distillation"
```

默认优化器参数构建器会跳过冻结的教师参数，并收集学生、Connector 与损失模块中的可训练参数。`SingleTeacherDistillation` 的每条边必须设置 `student.model="student"`。适配数据集或架构时，应同步调整两个模型的类别定义，并核对预处理、特征步长与观测值形状。

## Recorder 与记录选择

以下 Recorder 均从 `overdrive.modeling.distillation` 导出：

| Recorder | `source` 与记录内容 |
| --- | --- |
| `ModuleOutputsRecorder` | 相对于子模型的模块路径，例如 `neck`；记录每次前向输出 |
| `ModuleInputsRecorder` | 相对于子模型的模块路径；在前向前记录位置参数组成的 tuple |
| `FunctionOutputsRecorder` / `FunctionInputsRecorder` | 完整调用位置属性路径，例如 `package.module.function`；记录输出或实际传入的输入 |
| `MethodOutputsRecorder` / `MethodInputsRecorder` | 完整实例方法路径 `package.module.Class.method`；输入记录不包含 `self` |
| `ParameterRecorder` | 相对于子模型的参数路径；保留实时参数引用 |

函数、方法输入 Recorder 按签名顺序记录实际传入的参数，不补入省略的默认值。函数记录会临时替换指定属性，因此应填写模型实际调用该函数的位置。张量观测值默认 clone，但不切断梯度，以免后续原地操作改变已记录值；`clone=False` 保留引用，`ParameterRecorder` 始终保留实时参数引用。

`RecordRef` 按以下顺序选择数据：

| 字段 | 含义 |
| --- | --- |
| `model` | 模型别名；单教师蒸馏中为 `student` 或 `teacher` |
| `recorder` | 该模型 Recorder 字典中的名称 |
| `record_idx` | 当前前向中从 `0` 开始的调用序号，默认 `0`；负数从末尾选择 |
| `data_idx` | 在选中记录内取一层 list/tuple 索引或字典键，可省略 |
| `connector` | 可选模块；list/tuple 形式会组合为 `nn.Sequential` |
| `connector_idx` | 可选字段，从 Connector 结果中再取一次索引或键 |

在 `neck` 记录 FPN 输出时，通过 `data_idx="p3"` 选择输出字典中的特征。RetinaNet 的 `box_head.cls_score` 会被重复调用，`record_idx=0` 到 `4` 分别选择 `p3` 到 `p7` 的调用结果。`data_idx` 选择一次调用内部的数据，`record_idx` 选择调用本身。`data_idx` 不支持直接索引张量或遍历嵌套路径；更复杂的变换应使用 Connector。

## Connector 与损失函数

Connector 在计算损失前适配观测值。例如，某个配置的学生特征为 128 通道、教师特征为 256 通道时，可将学生端点配置为：

```python
from torch import nn

student_ref = L(RecordRef)(
    model="student",
    recorder="fpn",
    data_idx="p3",
    connector=L(nn.Conv2d)(in_channels=128, out_channels=256, kernel_size=1),
)
```

将其作为边的 `student` 值，并根据实际模型选择通道数；空间尺寸变换同样需要显式配置。教师观测值在进入 Connector **之前**执行 detach，因此教师侧的 Connector 仍可训练。Connector 与可训练损失模块归接收知识的学生所有。

| 损失函数 | 行为与要求 |
| --- | --- |
| `PKDLoss(loss_weight=...)` | 沿 batch 与空间位置对每个通道标准化，再计算 MSE 的一半；要求 `(N, C, H, W)` 完全一致 |
| `ChannelWiseDivergence(tau=..., loss_weight=...)` | 在每个通道内匹配经温度缩放的空间分布；使用对齐的 `(N, C, H, W)` 张量 |
| `KLDivergence(tau=..., reduction="batchmean", loss_weight=...)` | 沿类别/通道维 `1` 匹配概率分布 |
| `MSELoss(reduction="mean", loss_weight=...)` | 对齐观测值之间的逐元素回归 |

上述损失从 `overdrive.modeling.loss` 导出。每条边应返回标量损失，并根据任务损失量级调整权重。`Edge` 的额外关键字参数会传给损失函数的 `forward`，其中可以嵌套 `RecordRef`。来自其他模型的额外观测值在进入 Connector 前 detach，来自接收端学生自身的观测值保留梯度。自定义损失可通过 `LazyCall` 传入普通 `nn.Module`。

## 教师执行与 Delivery

`teacher_early_stop=True` 为默认值。Distiller 根据**全部**边引用推导所需调用次数，包括额外关键字参数中的引用，在观测值齐备后结束教师前向，从而跳过无用的检测头计算。需要完整教师前向时，可在命令行设置 `model.teacher_early_stop=false`。

配置了 Delivery、必要引用使用负数 `record_idx`，或依赖仅包含参数/没有记录依赖时，教师执行完整前向。启用提前停止时，未被损失引用的调试 Recorder 可能记录不全；学生始终执行完整前向。

封装会冻结教师参数，并将其 BatchNorm 转换为 `FrozenBatchNorm2d`，但不会强制整个教师进入评估模式。其他层跟随封装的训练模式，包括 Dropout 和训练专用分支，选择观测位置时应考虑这一点。

可选的 `Distiller.deliveries` 用于在学生前向中重放教师的函数或方法输出。配置为具名字典，值为 `FunctionOutputsDelivery(func_path=..., max_keep_data=...)` 或 `MethodOutputsDelivery(method_path=..., max_keep_data=...)`。教师填充 FIFO 队列，学生直接消费这些输出并跳过原实现。容量需容纳全部记录调用，并保证数据兼容、调用顺序与消费次数匹配；队列溢出或为空会报错。

## 恢复训练与评估

恢复时沿用原配置、输出目录和覆盖项：

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_faster_rcnn_resnet50_3x.py \
  --num-gpus 1 --resume \
  train.output_dir=./output/atss_r50_distill \
  dataloader.train.total_batch_size=2 \
  optimizer.lr=0.00125
```

输出目录存在 `last_checkpoint` 时，`--resume` 优先于初始化配置，恢复完整封装和已登记的训练状态，包括优化器、循环及 Hook 状态。找不到检查点时加载配置中的初始化权重。仅设置检查点路径而不加 `--resume` 时，只初始化模型权重，不恢复训练状态。

通过蒸馏封装评估学生：

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_faster_rcnn_resnet50_3x.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/atss_r50_distill/model_final.pth \
  train.output_dir=./output/atss_r50_distill_eval
```

`--eval-only` 只加载权重，不恢复训练状态。封装将预测直接交给学生，跳过教师前向和蒸馏损失，预测文件保存在评估输出目录的 `inference/` 下。此方式仍会构建两个模型，独立推理时可导出学生以减少模型构建开销。

## 导出学生模型

默认生成的 `model_final.pth` 等蒸馏检查点包含整个封装。提取 `student.` 权重并去掉前缀，即可使用普通学生配置：

```python
import torch

checkpoint = torch.load(
    "./output/atss_r50_distill/model_final.pth",
    map_location="cpu",
    weights_only=True,
)
student_weights = {key.removeprefix("student."): value for key, value in checkpoint["model"].items() if key.startswith("student.")}
torch.save(
    {"model": student_weights, "__author__": "overdrive"},
    "./output/atss_r50_distill/student_final.pth",
)
```

将导出文件与 `configs/COCO-Detection/atss/atss_resnet50_fpn_1x.py` 配合使用，可通过 `tools/train_net.py --eval-only`、[Demo](get_started.md#图片视频与摄像头推理) 或 `DefaultPredictor` 运行学生。导出文件仅包含用于推理或初始化的学生权重；恢复蒸馏训练仍需保留原始封装检查点。

## 常见问题

| 现象 | 排查方式 |
| --- | --- |
| 无法解析 Recorder 的 source | 在对应子模型上检查 `model.named_modules()` 或 `model.named_parameters()`；路径相对于该子模型 |
| 提示必要记录缺失 | 确认所选模块/函数会在训练分支执行，并核对 `record_idx` 与调用次数 |
| `data_idx` 选择失败 | 检查记录是 tuple、list 还是字典；字典使用 `p3` 等实际键 |
| 特征形状不匹配 | 核对层级、步长、通道、batch 预处理及类别定义，显式添加 Connector |
| 教师未初始化或训练不稳定 | 加载匹配的已训练教师，检查缺失参数警告、损失权重和温度 |
| 教师提前结束不符合预期 | 需要后续副作用或调试记录时，关闭 `teacher_early_stop` |
| 显存不足 | 减小 batch size 或分辨率，启用 AMP 与梯度累积，只保留必要观测值 |
| 独立学生加载时提示封装键 | 提取 `student.` 子状态，并使用普通学生配置 |

实现入口：[算法封装](../../overdrive/modeling/meta_arch/single_teacher_distillation.py)、[Distiller 与 Edge](../../overdrive/modeling/distillation)、[训练器](../../overdrive/engine/trainer/distill_trainer.py)和[启动脚本](../../tools/train_distill.py)。
