"""Bounded encoder graphs survive publication by alternating two model pairs."""

import torch

from .checkpoint import PairReader, actor_model
from .eval_acceleration import EncoderGraphs


class BufferedGraphReader(PairReader):
    """Populate the inactive pair completely before publishing its live weights."""

    def __init__(self, config, device, factory=actor_model, *, graph_shapes):
        super().__init__(config, device, factory)
        if type(graph_shapes) is not int or not 0 <= graph_shapes <= 16:
            raise ValueError(
                "actor_graph_shapes requires an integer from 0 to 16 per model"
            )
        if graph_shapes and torch.device(device).type != "cuda":
            raise ValueError("Actor encoder graphs require CUDA")
        self.graph_shapes = graph_shapes
        self._inactive = {}

    def _prepare_new_model(self, model):
        if self.graph_shapes:
            model.encoder.forward = EncoderGraphs(model.encoder, self.graph_shapes)

    def _load_models(self, roles):
        if self._inactive:
            pending = self._inactive
            # A failed strict load can partially write the inactive pair. It
            # stays inaccessible; the next good bundle overwrites every tensor.
            for role, model in pending.items():
                model.load_state_dict(roles[role.name]["state"], strict=True)
        else:
            pending = super()._load_models(roles)
            for model in pending.values():
                self._prepare_new_model(model)
        self._inactive = self.models
        return pending

    def graph_metrics(self):
        readers = [
            getattr(model, "_actor_graphs", model.encoder.forward)
            for models in (self.models, self._inactive)
            for model in models.values()
        ]
        readers = [reader for reader in readers if isinstance(reader, EncoderGraphs)]
        return dict(
            encoder_graphs=sum(len(reader.graphs) for reader in readers),
            encoder_graph_hits=sum(reader.hits for reader in readers),
            encoder_graph_fallbacks=sum(reader.fallbacks for reader in readers),
            cuda_allocated_mib=torch.cuda.memory_allocated(self.device) / 2**20,
            cuda_reserved_mib=torch.cuda.memory_reserved(self.device) / 2**20,
        )
