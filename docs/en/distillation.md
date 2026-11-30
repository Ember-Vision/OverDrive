# Knowledge Distillation

[Back to README](../../README.md) | English | [简体中文](../zh/distillation.md)

Knowledge distillation trains a student with its task losses and observations from a pretrained teacher. OverDrive implements this with `SingleTeacherDistillation` and `DistillTrainer`. The teacher's parameters are frozen, and evaluation runs only the student.

- [Training Workflow](#training-workflow)
- [Available Configurations](#available-configurations)
- [Distillation Components](#distillation-components)
- [Writing a Configuration](#writing-a-configuration)
- [Recorders and Record Selection](#recorders-and-record-selection)
- [Connectors and Losses](#connectors-and-losses)
- [Teacher Execution and Deliveries](#teacher-execution-and-deliveries)
- [Resuming and Evaluating](#resuming-and-evaluating)
- [Exporting the Student](#exporting-the-student)
- [Troubleshooting](#troubleshooting)

## Training Workflow

Complete [installation](get_started.md#installation) and [COCO preparation](get_started.md#dataset-preparation), then run commands from the repository root. The examples below use ATSS ResNet-50 FPN as the student and Faster R-CNN ResNet-50 FPN as the teacher.

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_faster_rcnn_resnet50_3x.py \
  --num-gpus 1 \
  train.output_dir=./output/atss_r50_distill \
  dataloader.train.total_batch_size=2 \
  optimizer.lr=0.00125
```

The original configuration uses global batch size `16`, learning rate `0.01`, and `12` epochs. This example reduces the batch size and scales the learning rate proportionally; tune the schedule for your experiment. Learning rates are not automatically scaled by GPU count.

For one machine with eight GPUs, keep the original batch size and learning rate:

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_faster_rcnn_resnet50_3x.py \
  --num-gpus 8 --dist-url auto \
  train.output_dir=./output/atss_r50_distill_8gpu
```

The launcher also supports `--num-machines`, `--machine-rank`, and `--dist-url` as described in the [distributed training guide](get_started.md#training-on-multiple-gpus-or-machines). Each process holds both the student and teacher; GPU count does not assign one model to each GPU. Global batch size must be divisible by the total process count.

`DistillTrainer` inherits the standard trainer's AMP, gradient accumulation, clipping, logging, and hook support. For example, append `train.amp.enable=true train.amp.mixed_precision=fp16`; gradient accumulation uses `train.gradient_accumulation_steps`. The effective batch size is `total_batch_size × gradient_accumulation_steps`.

### Initial Weights

Distillation configurations initialize the two models separately:

```python
train.init_checkpoint = dict(
    student="torchvision://ImageNet/ResNet-50",
    teacher="overdrive://COCO-Detection/Faster-RCNN/Faster-RCNN-ResNet-50-FPN-3x",
)
```

Both `student` and `teacher` keys are required for this mapping. The student may start from backbone weights; the teacher should load a trained checkpoint matching its architecture, task, and class definitions. Freezing a teacher initialized only from ImageNet leaves its task-specific layers untrained. Empty paths skip loading the corresponding model.

To use a local teacher, append `train.init_checkpoint.teacher=/path/to/teacher.pth` to the training command. A **string** assigned to `train.init_checkpoint` loads the complete distillation wrapper, including `student.`, `teacher.`, and `distiller.` keys, rather than loading a teacher alone. An empty string skips wrapper initialization and logs a warning about the teacher.

## Available Configurations

All paths below are relative to `configs/COCO-Detection/`.

| Student | Teacher | Distillation signal | Configuration |
| --- | --- | --- | --- |
| ATSS R50 FPN | Faster R-CNN R50 FPN, 3x | PKD on FPN `p3`–`p6` | [ATSS configuration](../../configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_faster_rcnn_resnet50_3x.py) |
| GFL R50 FPN | Cascade R-CNN R101 FPN, 1x | PKD on FPN `p3`–`p6` | [GFL configuration](../../configs/COCO-Detection/gfl/distillation/gfl_resnet50_fpn_1x_cascade_rcnn_resnet101_1x.py) |
| RetinaNet R50 FPN | Faster R-CNN R50 FPN, 3x | PKD on FPN `p3`–`p6` | [RetinaNet R50 configuration](../../configs/COCO-Detection/retinanet/distillation/retinanet_resnet50_fpn_1x_faster_rcnn_resnet50_3x.py) |
| RetinaNet R18 FPN | RetinaNet R50 FPN, 3x | Channel-wise divergence on classification outputs `p3`–`p7` | [RetinaNet R18 configuration](../../configs/COCO-Detection/retinanet/distillation/retinanet_resnet18_fpn_1x_retinanet_resnet_50_fpn_3x.py) |

The ATSS and GFL examples inherit an epoch-based schedule; the RetinaNet examples inherit an iteration-based schedule. Checkpoint and evaluation periods follow the selected mode. The teacher's `1x` or `3x` label describes its pretrained experiment, while the student configuration supplies the distillation training schedule.

## Distillation Components

| Component | Responsibility |
| --- | --- |
| `SingleTeacherDistillation` | Owns the models under the fixed aliases `student` and `teacher`; runs the teacher first and returns student task losses plus distillation losses |
| `Distiller` | Binds named recorders to models, validates observations, and computes the configured loss edges |
| `Recorder` | Captures a module, function, method, or parameter observation |
| `RecordRef` | Selects a recorded call and a value within it, optionally applying a connector |
| `Edge` | Calls `loss(student_value, teacher_value, **kwargs)` with a detached teacher observation |
| `DistillTrainer` | Uses the standard training loop and handles separate student/teacher initialization |

During each training microbatch:

1. Run the frozen teacher under `torch.no_grad()` and record the required observations.
2. Run the student with gradients and collect its task losses and observations.
3. Resolve each edge, detach its teacher observation, and add its distillation loss.
4. Clear batch observations after the forward; the returned loss tensors retain the graphs needed for backward.

The objective is the student task loss plus all configured edge losses. Student outputs use their original keys, such as `loss_cls` for a task loss and `[metric]acc` for a logged metric. Distillation losses are logged as `distill/loss_<edge_name>`. An unnamed edge uses `edge_<index>`. Edge names must be unique within a distiller.

## Writing a Configuration

The following is a complete LazyConfig example. Save it as `configs/my_distillation.py` and pass it to `tools/train_distill.py --config-file configs/my_distillation.py`.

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

The default optimizer parameter builder skips frozen teacher parameters and includes trainable student parameters, connectors, and loss modules. Every edge in `SingleTeacherDistillation` must have `student.model="student"`. When adapting datasets or architectures, update both models' class definitions and verify preprocessing, feature strides, and observation shapes.

## Recorders and Record Selection

Recorders are exported from `overdrive.modeling.distillation`:

| Recorder | `source` and recorded value |
| --- | --- |
| `ModuleOutputsRecorder` | Model-relative module path such as `neck`; records each forward output |
| `ModuleInputsRecorder` | Model-relative module path; records the tuple of positional inputs before forward |
| `FunctionOutputsRecorder` / `FunctionInputsRecorder` | Fully qualified call-site attribute such as `package.module.function`; records outputs or supplied inputs |
| `MethodOutputsRecorder` / `MethodInputsRecorder` | Fully qualified instance-method path `package.module.Class.method`; input records exclude `self` |
| `ParameterRecorder` | Model-relative parameter path; keeps a live parameter reference |

Function and method input recorders retain supplied arguments in signature order, excluding omitted defaults. Function recording patches the named attribute, so use the path through which the model actually calls the function. Tensor observations are cloned by default without detaching gradients, protecting them against later in-place changes. `clone=False` retains references; `ParameterRecorder` always retains its live reference.

`RecordRef` selects data in this order:

| Field | Meaning |
| --- | --- |
| `model` | Model alias: `student` or `teacher` for single-teacher distillation |
| `recorder` | Recorder name within that model's recorder dictionary |
| `record_idx` | Zero-based call index in the current forward, default `0`; negative indices count from the end |
| `data_idx` | Optional single-level list/tuple index or mapping key within the selected record |
| `connector` | Optional module, or list/tuple of modules composed as `nn.Sequential` |
| `connector_idx` | Optional index/key selected from the connector result |

For an FPN recorded at `neck`, use `data_idx="p3"` to select a feature from its output dictionary. For RetinaNet's reused `box_head.cls_score`, `record_idx=0` through `4` select the five calls for `p3` through `p7`. These are different operations: `data_idx` selects within one call, while `record_idx` selects the call itself. `data_idx` does not index a tensor directly or traverse a nested path; use a connector for further transformations.

## Connectors and Losses

A connector adapts an observation before loss computation. For example, in a configuration where the student feature has 128 channels and the teacher feature has 256 channels, the student's endpoint can be:

```python
from torch import nn

student_ref = L(RecordRef)(
    model="student",
    recorder="fpn",
    data_idx="p3",
    connector=L(nn.Conv2d)(in_channels=128, out_channels=256, kernel_size=1),
)
```

Use this as an edge's `student` value and choose channels to match the actual models. Spatial resizing must also be configured explicitly. Teacher observations are detached **before** their connectors, so a teacher-side connector remains trainable. Connectors and trainable loss modules belong to the receiving student.

| Loss | Behavior and requirements |
| --- | --- |
| `PKDLoss(loss_weight=...)` | Normalizes each channel across batch and spatial positions, then computes half the MSE; requires identical `(N, C, H, W)` shapes |
| `ChannelWiseDivergence(tau=..., loss_weight=...)` | Uses a temperature-scaled spatial distribution within each channel; use aligned `(N, C, H, W)` tensors |
| `KLDivergence(tau=..., reduction="batchmean", loss_weight=...)` | Uses the class/channel dimension `1` for probability matching |
| `MSELoss(reduction="mean", loss_weight=...)` | Direct elementwise regression for aligned observations |

These losses are exported from `overdrive.modeling.loss`. Configure each edge to return a scalar loss and tune its weight against task losses. Additional `Edge` keyword arguments are passed to the loss's `forward`; they may contain nested `RecordRef` values. Extra observations from another model are detached before their connectors, while observations from the receiving student keep gradients. Custom losses can be supplied as ordinary `nn.Module` instances through `LazyCall`.

## Teacher Execution and Deliveries

`teacher_early_stop=True` is the default. The distiller derives required call counts from **all** edge references, including extra keyword arguments, and stops the teacher when those observations are ready. This can skip unused detection heads. Set `model.teacher_early_stop=false` on the command line when a complete teacher forward is needed.

Early stopping falls back to a full teacher forward when deliveries are configured, a required `record_idx` is negative, or dependencies are parameter-only or empty. Unused debugging recorders may be incomplete when early stopping occurs. Student forwards always complete.

The wrapper freezes teacher parameters and converts its batch normalization layers to `FrozenBatchNorm2d`. It does **not** force the entire teacher into evaluation mode: other layers follow the wrapper's training mode, including dropout and training-specific branches. Account for this when choosing observations.

Optional `Distiller.deliveries` replay teacher function or method outputs during the student's forward. Configure a named mapping of `FunctionOutputsDelivery(func_path=..., max_keep_data=...)` or `MethodOutputsDelivery(method_path=..., max_keep_data=...)`. The teacher fills FIFO queues; the student consumes those outputs instead of calling the original implementation. Choose a capacity large enough for all recorded calls, and ensure compatible values, call order, and matching consumption counts. Queue overflow or underflow raises an error.

## Resuming and Evaluating

Resume with the same configuration, output directory, and overrides:

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_faster_rcnn_resnet50_3x.py \
  --num-gpus 1 --resume \
  train.output_dir=./output/atss_r50_distill \
  dataloader.train.total_batch_size=2 \
  optimizer.lr=0.00125
```

When `last_checkpoint` exists in the output directory, `--resume` takes precedence over initialization and restores the wrapper and registered training state, including optimizer, loop, and hook state. Otherwise, the configured initial weights are loaded. Passing a checkpoint path without `--resume` initializes model weights without restoring training state.

Evaluate the student through the distillation wrapper:

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_faster_rcnn_resnet50_3x.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/atss_r50_distill/model_final.pth \
  train.output_dir=./output/atss_r50_distill_eval
```

`--eval-only` loads weights without restoring training state. The wrapper delegates prediction directly to the student; teacher forwards and distillation losses are skipped. Predictions are saved under the evaluation output directory's `inference/`. The wrapper still constructs both models, so exporting the student is useful for standalone inference.

## Exporting the Student

Default distillation checkpoints such as `model_final.pth` contain the whole wrapper. Extract the `student.` weights and remove the prefix to use the ordinary student configuration:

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

Use `configs/COCO-Detection/atss/atss_resnet50_fpn_1x.py` with the exported file in `tools/train_net.py --eval-only`, the [Demo](get_started.md#image-video-and-webcam-inference), or `DefaultPredictor`. The exported checkpoint contains student weights for inference or initialization; keep the original wrapper checkpoint for resuming distillation training.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Recorder source cannot be resolved | Inspect `model.named_modules()` or `model.named_parameters()` on the corresponding submodel; paths are relative to that model |
| Required records are missing | Confirm the selected module/function runs in the training branch and `record_idx` matches its call count |
| `data_idx` fails | Inspect whether the record is a tuple, list, or dictionary; use a literal mapping key such as `p3` |
| Feature shapes do not match | Align feature levels, strides, channels, batch preprocessing, and class definitions; add explicit connectors |
| Teacher is uninitialized or distillation is unstable | Load a matching trained teacher, inspect missing-key warnings, and check loss weights and temperature |
| Teacher stops earlier than expected | Disable `teacher_early_stop` when later side effects or debugging observations are required |
| GPU memory is insufficient | Reduce batch size or resolution, enable AMP, use gradient accumulation, and retain only needed observations |
| Standalone student loading reports wrapper keys | Export the `student.` substate and use the ordinary student configuration |

Implementation references: [algorithm](../../overdrive/modeling/meta_arch/single_teacher_distillation.py), [distiller and edges](../../overdrive/modeling/distillation), [trainer](../../overdrive/engine/trainer/distill_trainer.py), and [entry point](../../tools/train_distill.py).
