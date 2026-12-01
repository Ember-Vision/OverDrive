from overdrive.config import LazyCall as L
from overdrive.solver import CompositeParamScheduler
from overdrive.solver import ConstantParamScheduler
from overdrive.solver import CosineParamScheduler
from overdrive.solver import LinearParamScheduler

lr_multiplier_300e = L(CompositeParamScheduler)(
    schedulers=[
        L(LinearParamScheduler)(
            start_value=1e-5,
            end_value=1.0,
            begin=0,
            end=1000,
            by="iteration",
        ),
        L(ConstantParamScheduler)(
            value=1.0,
            begin=(1000, "iteration"),
            end=150,
            by="epoch",
        ),
        L(CosineParamScheduler)(
            start_value=1.0,
            end_value=0.05,
            begin=150,
            end=300,
            by="epoch",
        ),
    ],
)
