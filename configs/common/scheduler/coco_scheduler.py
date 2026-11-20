from overdrive.config import LazyCall as L
from overdrive.solver.param_scheduler import MultiStepParamScheduler
from overdrive.solver.param_scheduler import WarmupParamScheduler

lr_multiplier_1x_epoch = L(WarmupParamScheduler)(
    scheduler=L(MultiStepParamScheduler)(
        values=[1.0, 0.1, 0.01],
        milestones=[8, 11],
        begin=(500, "iteration"),
        end=(12, "epoch"),
        by="epoch",
    ),
    warmup_length=500,
    warmup_by="iteration",
    warmup_factor=0.001,
    warmup_method="linear",
)

lr_multiplier_2x_epoch = L(WarmupParamScheduler)(
    scheduler=L(MultiStepParamScheduler)(
        values=[1.0, 0.1, 0.01],
        milestones=[16, 22],
        begin=(500, "iteration"),
        end=(24, "epoch"),
        by="epoch",
    ),
    warmup_length=500,
    warmup_by="iteration",
    warmup_factor=0.001,
    warmup_method="linear",
)

lr_multiplier_3x_epoch = L(WarmupParamScheduler)(
    scheduler=L(MultiStepParamScheduler)(
        values=[1.0, 0.1, 0.01],
        milestones=[28, 33],
        begin=(500, "iteration"),
        end=(36, "epoch"),
        by="epoch",
    ),
    warmup_length=500,
    warmup_by="iteration",
    warmup_factor=0.001,
    warmup_method="linear",
)

lr_multiplier_1x_iteration = L(WarmupParamScheduler)(
    scheduler=L(MultiStepParamScheduler)(
        values=[1.0, 0.1, 0.01],
        milestones=[60000, 80000],
        begin=(500, "iteration"),
        end=(90000, "iteration"),
        by="iteration",
    ),
    warmup_length=500,
    warmup_by="iteration",
    warmup_factor=0.001,
    warmup_method="linear",
)

lr_multiplier_2x_iteration = L(WarmupParamScheduler)(
    scheduler=L(MultiStepParamScheduler)(
        values=[1.0, 0.1, 0.01],
        milestones=[120000, 160000],
        begin=(500, "iteration"),
        end=(180000, "iteration"),
        by="iteration",
    ),
    warmup_length=500,
    warmup_by="iteration",
    warmup_factor=0.001,
    warmup_method="linear",
)

lr_multiplier_3x_iteration = L(WarmupParamScheduler)(
    scheduler=L(MultiStepParamScheduler)(
        values=[1.0, 0.1, 0.01],
        milestones=[210000, 250000],
        begin=(500, "iteration"),
        end=(270000, "iteration"),
        by="iteration",
    ),
    warmup_length=500,
    warmup_by="iteration",
    warmup_factor=0.001,
    warmup_method="linear",
)
