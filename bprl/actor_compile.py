"""Optional actor forward compilation with a bounded, per-device compilation queue."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time

import numpy as np
import torch
from sts2rl.features import Ragged
from sts2rl.model import PolicyValueNet

from .actor_graphs import BufferedGraphReader
from .actor_attention import with_actor_indices
from .batches import collate_role
from .routing import Role, action_rows, route_batch
from .training_io import transfer_actor_batch
from .eval_acceleration import EncoderGraphs


class ActorBackend:
    """Each rank can compile at most 32 graphs and shares one build slot per GPU."""

    def __init__(self, device, directory):
        # Only actor processes construct this backend, never the live learner.
        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
        from torch._inductor import config
        from torch._dynamo.backends.registry import lookup_backend

        config.compile_threads = 1
        self.inductor = lookup_backend("inductor")
        directory.mkdir(parents=True, exist_ok=True)
        index = torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
        visible = os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")
        physical = (
            visible[index] if index < len(visible) and visible[index] else str(index)
        )
        uuid = str(
            getattr(torch.cuda.get_device_properties(device), "uuid", None) or physical
        ).replace("/", "-")
        self.slot = directory / f"actor-{uuid}.lock"
        self.graphs = self.fallbacks = self.steady_policy_calls = (
            self.steady_compiled_policy_calls
        ) = 0
        self.executions = 0
        self.seconds = self.wait_seconds = self.warmup_seconds = 0.0
        self.warming = self.ready = False

    @contextmanager
    def warm_slot(self, stop):
        started = time.monotonic()
        with self.slot.open("a") as lock:
            while True:
                if stop is not None and stop.is_set():
                    raise InterruptedError("Actor compile warmup stopped")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() - started >= 420:
                        raise TimeoutError("Actor compile warmup slot timed out")
                    time.sleep(0.2)
            begin = time.monotonic()
            self.wait_seconds = begin - started
            self.warming = True
            try:
                yield begin
                self.ready = True
            finally:
                self.warming = False
                self.warmup_seconds = time.monotonic() - begin

    def __call__(self, graph, inputs):
        if not self.warming or self.graphs >= 32 or self.seconds >= 180:
            self.fallbacks += 1
            return graph.forward
        start = time.monotonic()
        implementation = self.inductor(graph, inputs)
        self.seconds += time.monotonic() - start
        self.graphs += 1

        def execute(*args, **kwargs):
            self.executions += 1
            return implementation(*args, **kwargs)

        return execute

    def metrics(self):
        return dict(
            compiled_graphs=self.graphs,
            compile_seconds=self.seconds,
            compile_wait_seconds=self.wait_seconds,
            compile_warmup_seconds=self.warmup_seconds,
            eager_budget_fallbacks=self.fallbacks,
            steady_policy_calls=self.steady_policy_calls,
            steady_compiled_policy_calls=self.steady_compiled_policy_calls,
        )


class CompiledActorReader(BufferedGraphReader):
    def __init__(
        self, config, device, factory, *, graph_shapes, run_dir, pack_inputs=False
    ):
        if torch.device(device).type != "cuda":
            raise ValueError("Actor compilation requires a CUDA device")
        super().__init__(config, device, factory, graph_shapes=graph_shapes)
        lock_dir = Path(
            os.environ.get(
                "BPRL_ACTOR_COMPILE_LOCK_DIR", Path(run_dir) / "actor-compile-locks"
            )
        )
        self.backend = ActorBackend(device, lock_dir)
        self.pack_inputs = pack_inputs

    @torch.inference_mode()
    def prewarm(self, stop=None):
        if self.backend.ready:
            return
        default_fixture = (
            Path(__file__).resolve().parents[2]
            / "tools/bipolicy/tests/fixtures/frames29.npz"
        )
        fixture = Path(os.getenv("BPRL_ACTOR_COMPILE_FIXTURE", default_fixture))
        with np.load(fixture) as data:
            raw = Ragged(**dict(data))
        indices = np.flatnonzero(action_rows(raw.header[:, 1], np.diff(raw.cand_off)))
        roles = route_batch(raw.modes(), raw.header[:, 1], raw.header[:, 11])
        # First warm one shape for each network, then all recorded mixed batches.
        batches = [
            np.resize(indices[roles[indices] == role], size)
            for role, size in ((Role.C, 8), (Role.P, 4))
        ]
        batches.extend(indices[i : i + 8] for i in range(0, len(indices), 8))
        dev = torch.device(self.device)
        index = torch.cuda.current_device() if dev.index is None else dev.index
        with (
            self.backend.warm_slot(stop) as begin,
            torch.random.fork_rng(devices=[index]),
        ):
            for number, ix in enumerate(batches):
                if number >= 2 and time.monotonic() - begin >= 180:
                    break
                if stop is not None and stop.is_set():
                    raise InterruptedError("Actor compile warmup stopped")
                for role in Role:
                    rows = ix[roles[ix] == role]
                    if not len(rows):
                        continue
                    model = self.models[role]
                    public, extra = collate_role(
                        raw.select(rows), role, attend=model.cfg.macro_attend
                    )
                    if getattr(model, "actor_indices", False):
                        public = with_actor_indices(public)
                    inputs = (
                        transfer_actor_batch(public, extra, self.device)
                        if self.pack_inputs
                        else (public.to(self.device), extra.to(self.device))
                    )
                    model.forward_infer(*inputs)
            torch.cuda.synchronize(dev)

    def _prepare_new_model(self, model):
        super()._prepare_new_model(model)
        original_encoder = model.encoder.forward
        if isinstance(original_encoder, EncoderGraphs):
            model._actor_graphs = original_encoder

        @torch.compiler.disable
        def encoder(x, *, src_key_padding_mask):
            # The native FP32 encoder has no fake kernel in older Torch. It can
            # also own CUDA graphs with stable weights, outside the Dynamo trace.
            return original_encoder(x, src_key_padding_mask=src_key_padding_mask)

        model.encoder.forward = encoder
        compiled = torch.compile(
            model.forward_infer, dynamic=True, backend=self.backend
        )

        def infer(public, private):
            # Resolve AD's immutable content-table cache outside Dynamo. The
            # weight version changes whenever this staging bank is refreshed.
            model._prepared_recycle_content = PolicyValueNet._content(model)
            torch._dynamo.mark_static(model._prepared_recycle_content, 0)
            try:
                if self.backend.warming:
                    return compiled(public, private)
                if not self.backend.ready:
                    raise RuntimeError(
                        "Compiled actor requires paired warmup before scoring"
                    )
                self.backend.steady_policy_calls += 1
                before = self.backend.executions
                with torch.compiler.set_stance("eager_on_recompile"):
                    output = compiled(public, private)
                if self.backend.executions > before:
                    self.backend.steady_compiled_policy_calls += 1
                return output
            finally:
                model._prepared_recycle_content = None

        model.forward_infer = infer

    def graph_metrics(self):
        return super().graph_metrics() | self.backend.metrics()
