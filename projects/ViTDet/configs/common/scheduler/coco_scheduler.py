from overdrive.config import LazyCall as L
from overdrive.solver.param_scheduler import MultiStepParamScheduler
from overdrive.solver.param_scheduler import WarmupParamScheduler

lr_multiplier_100epoch = L(WarmupParamScheduler)(
    scheduler=L(MultiStepParamScheduler)(
        values=[1.0, 0.1, 0.01],
        milestones=[89, 96],
        begin=(250, "iteration"),
        end=(100, "epoch"),
        by="epoch",
    ),
    warmup_length=250,
    warmup_by="iteration",
    warmup_factor=0.001,
    warmup_method="linear",
)

lr_multiplier_75epoch = L(WarmupParamScheduler)(
    scheduler=L(MultiStepParamScheduler)(
        values=[1.0, 0.1, 0.01],
        milestones=[67, 72],
        begin=(188, "iteration"),
        end=(75, "epoch"),
        by="epoch",
    ),
    warmup_length=188,
    warmup_by="iteration",
    warmup_factor=0.001,
    warmup_method="linear",
)
