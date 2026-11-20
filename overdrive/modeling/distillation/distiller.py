import logging
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import contextmanager

import torch.nn as nn

from .delivery import Delivery
from .delivery import DeliveryManager
from .edge import Edge
from .recorder import ParameterRecorder
from .recorder import Recorder
from .recorder import RecorderManager

__all__ = ["Distiller"]

logger = logging.getLogger(__name__)


class Distiller(nn.Module):
    """
    Share named observations, directed loss edges and deliveries across models.

    Models are owned by the surrounding algorithm. Call prepare(models) before
    recording their forwards, then compute_losses while the graphs are alive.
    """

    def __init__(
        self,
        recorders: Mapping[str, Mapping[str, Recorder]] | None = None,
        edges: Sequence[Edge] = (),
        deliveries: Mapping[str, Delivery] | None = None,
    ):
        super().__init__()

        self.recorders = {name: RecorderManager(items) for name, items in (recorders or {}).items()}
        self.edges = nn.ModuleList(edges)
        self.deliveries = DeliveryManager(deliveries)
        self._warned: set[str] = set()

        keys = [(edge.student.model, edge.name if edge.name is not None else f"edge_{index}") for index, edge in enumerate(self.edges)]
        if len(keys) != len(set(keys)):
            raise ValueError("Edge names must be unique per student within a distiller")

    def prepare(self, models: Mapping[str, nn.Module]):
        """
        Bind recorders to models and resolve every edge's observation names.
        """
        for name in models:
            self.recorders.setdefault(name, RecorderManager())

        for name, manager in self.recorders.items():
            manager.initialize(models[name])

        for edge in self.edges:
            for ref in edge.references():
                self.recorders[ref.model].get_recorder(ref.recorder)

    def references(self, model: str):
        """
        Yield all edge inputs observed from a particular model.
        """
        for edge in self.edges:
            for ref in edge.references():
                if ref.model == model:
                    yield ref

    def edges_for(self, model: str):
        """
        Yield the edges whose parameters belong to this learner.
        """
        return (edge for edge in self.edges if edge.student.model == model)

    def get_record_requirements(self, model: str) -> dict[str, int] | None:
        """
        Return observation counts for early stopping, or None for a full forward.
        """
        requirements = {}
        for ref in self.references(model):
            if ref.record_idx < 0:
                return None

            requirements[ref.recorder] = max(requirements.get(ref.recorder, 0), ref.record_idx + 1)

        manager = self.recorders[model]
        if all(isinstance(manager.get_recorder(name), ParameterRecorder) for name in requirements):
            return None

        return requirements

    def validate_records(self, model: str):
        """
        Report missing observations before a dependent forward or loss runs.
        """
        requirements = {}
        for ref in self.references(model):
            count = ref.record_idx + 1 if ref.record_idx >= 0 else -ref.record_idx
            requirements[ref.recorder] = max(requirements.get(ref.recorder, 0), count)

        missing = []
        for name, count in requirements.items():
            actual = len(self.recorders[model].get_recorder(name).data_buffer)
            if actual < count:
                missing.append(f"{name!r}: required at least {count}, recorded {actual}")

        if missing:
            raise RuntimeError(f"Records required by distillation losses are missing for {model!r}: " + "; ".join(missing))

    def _warn_once(self, message: str):
        if message not in self._warned:
            logger.warning(message)
            self._warned.add(message)

    @contextmanager
    def record(self, model: str, early_stop: bool = False):
        """
        Observe one forward, optionally stopping when all dependencies are ready.

        Deliveries, negative record indices and parameter-only dependencies use
        a full forward. Unused debug recorders may be incomplete on early exit.
        """
        manager = self.recorders[model]
        context = manager

        if early_stop:
            refs = list(self.references(model))
            unused = sorted(manager.recorders.keys() - {ref.recorder for ref in refs})
            if unused:
                self._warn_once(f"Unused recorders for {model!r}: {unused}. Their records may be incomplete when early stopping is active.")

            requirements = self.get_record_requirements(model)
            if self.deliveries.deliveries:
                self._warn_once(f"Early stop disabled for {model!r}: deliveries require a full forward to fill replay queues.")
            elif any(ref.record_idx < 0 for ref in refs):
                self._warn_once(f"Early stop disabled for {model!r}: negative record_idx values require the final record buffer.")
            elif requirements:
                context = manager.record_until(requirements)

        with context:
            yield manager

    def compute_losses(self):
        """
        Compute directed losses keyed as distill/loss_<edge_name>.
        """
        losses = {}
        for index, edge in enumerate(self.edges):
            name = edge.name if edge.name is not None else f"edge_{index}"
            losses[f"distill/loss_{name}"] = edge(self.recorders)

        return losses

    def clear_records(self):
        """
        Release batch observations while keeping live parameter references.
        """
        for manager in self.recorders.values():
            for recorder in manager.recorders.values():
                recorder.reset_data_buffer()
