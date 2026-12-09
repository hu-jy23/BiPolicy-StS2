"""Deterministic public-only evaluation of the two EMA policies."""
import hashlib
import os

import numpy as np

from .routing import Mode, Role, route


def deterministic(device, limit_mib=None):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    dev = torch.device(device)
    if dev.type == "cuda" and limit_mib is not None:
        total = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(limit_mib * (1 << 20) / total, dev)


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        data = value.detach().cpu().contiguous()
        digest.update(f"{name}|{data.dtype}|{tuple(data.shape)}\n".encode())
        digest.update(data.numpy().tobytes())
    return digest.hexdigest()


def contract_metadata(blob):
    return {
        "bundle_version": blob["bundle_version"],
        "c_revision": blob["roles"]["C"]["revision"],
        "p_revision": blob["roles"]["P"]["revision"],
        "c_ema_sha256": state_digest(blob["roles"]["C"]["ema"]),
        "p_ema_sha256": state_digest(blob["roles"]["P"]["ema"]),
    }


def checkpoint_metadata(path):
    from .checkpoint import check_checkpoint
    return contract_metadata(check_checkpoint(path, None))


def sample_rng(seed, trial=0):
    data = hashlib.sha256(f"bprl-eval-v1:{trial}:{seed}".encode()).digest()
    return np.random.default_rng(int.from_bytes(data[:16], "little"))


class BipolicyNet:
    def __init__(self, checkpoint, device="cpu", weights="ema", cuda_allocator_limit_mib=None):
        if weights != "ema":
            raise ValueError("Bipolicy evaluation requires both EMAs")
        deterministic(device, cuda_allocator_limit_mib)
        from .checkpoint import actor_model, check_checkpoint
        from .config import RunConfig

        data = check_checkpoint(checkpoint, None)
        cfg = RunConfig.from_dict(data["config"])
        self.models = {}
        self.device = device
        self.metadata = contract_metadata(data)
        for role in Role:
            model = actor_model(cfg, role)
            saved = data["roles"][role.name]
            model.load_state_dict({**saved["state"], **saved["ema"]}, strict=True)
            self.models[role] = model.eval().to(device)

    def logits(self, observations):
        import torch
        from sts2env.protocol import TokenKind
        from sts2rl.features import Ragged
        from .batches import collate_role

        roles = []
        for obs in observations:
            if int(obs.header[0]) != 29 or obs.num_actions == 0:
                raise ValueError("Bipolicy evaluation requires format 29 decision frames")
            if np.any(obs.tok_priv) or np.isin(obs.tok_ints[:, 0], (TokenKind.FUTURE_CONTENT, TokenKind.ORACLE)).any():
                raise ValueError("Bipolicy evaluation received a privileged frame")
            roles.append(route(Mode.RUN, int(obs.header[1]), obs.in_combat))
        output = [None] * len(roles)
        with torch.inference_mode():
            for role in Role:
                rows = [i for i, owner in enumerate(roles) if owner is role]
                if not rows:
                    continue
                model = self.models[role]
                frames = Ragged.from_obs([observations[i] for i in rows], np.full(len(rows), Mode.RUN))
                public, _ = collate_role(frames, role, attend=model.cfg.macro_attend)
                # Follow the policy path only, without calling the value-side encoder.
                b = public.to(self.device)
                rec = model._recycle(b) if model.cfg.recycle else None
                embedding, context, g = model._encode(b, rec)
                logits, _ = model._cand_logits(b, embedding, context, g, None if rec is None else rec["cand"])
                values = logits.float().cpu().numpy()
                for i, row in zip(rows, values, strict=True):
                    legal = row[:observations[i].num_actions].copy()
                    if not np.isfinite(legal).all():
                        raise ValueError("Bipolicy evaluation produced a nonfinite candidate logit")
                    output[i] = legal
        return output

    @staticmethod
    def choose(logits, generators=None):
        if generators is None:
            return [int(np.argmax(row)) for row in logits]
        actions = []
        for row, rng in zip(logits, generators, strict=True):
            weights = np.exp((row - row.max()).astype(np.float64))
            actions.append(int(rng.choice(len(row), p=weights / weights.sum())))
        return actions

    def act(self, observations):
        return self.choose(self.logits(observations))
