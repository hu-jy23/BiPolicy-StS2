"""Atomic pair publication and verified, complete learner checkpoints."""
from __future__ import annotations

from dataclasses import asdict
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from .config import RunConfig, TUNING_DEFAULTS
from .ironclad import fingerprint
from .model import RoutePolicyValueNet
from .routing import Role

SCHEMA = 1
BUNDLE_SCHEMA = 2


def atomic_write(path, writer, verify=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if verify is not None:
            verify(temp)
        os.replace(temp, path)
        if os.name == "posix":
            dir_fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    finally:
        Path(temp).unlink(missing_ok=True)


def save(path, data, verify=None):
    atomic_write(path, lambda stream: torch.save(data, stream), verify)


def read(path):
    if hasattr(path, "read"):
        return torch.load(path, map_location="cpu", weights_only=True)
    with open(path, "rb") as stream:
        return read(stream)


def finite(tree):
    if isinstance(tree, torch.Tensor) and (tree.is_floating_point() or tree.is_complex()):
        if not bool(torch.isfinite(tree).all()):
            raise ValueError("Nonfinite tensor in artifact")
    elif isinstance(tree, dict):
        for value in tree.values():
            finite(value)
    elif isinstance(tree, (tuple, list)):
        for value in tree:
            finite(value)
    elif isinstance(tree, float) and not math.isfinite(tree):
        raise ValueError("Nonfinite scalar in artifact")


def actor_bundle(learner):
    config = asdict(learner.config)
    # Keep the previous default artifact format, including learner_compile=False.
    for name, default in TUNING_DEFAULTS.items():
        if name != "learner_compile" and config[name] == default:
            del config[name]
    return {
        "schema": BUNDLE_SCHEMA,
        "config": config,
        "fingerprint": fingerprint(config),
        "bundle_version": learner.version,
        "collector_epoch": learner.collector_epoch,
        "progress": learner.progress,
        "roles": {role.name: {"revision": net.revision, "state": net.model.state_dict()}
                  for role, net in learner.networks.items()},
    }


def pair(learner):
    data = actor_bundle(learner)
    data["schema"] = SCHEMA
    for role, net in learner.networks.items():
        data["roles"][role.name]["ema"] = net.ema
    return data


def _validate_metadata(data, config, schema, role_fields):
    if data["schema"] != schema or data["fingerprint"] != fingerprint(data["config"]):
        raise ValueError("Bundle schema or fingerprint mismatch")
    if config is not None:
        saved, current = ({k: v for k, v in profile.items() if k not in TUNING_DEFAULTS}
                          for profile in (data["config"], asdict(config)))
        if saved != current:
            raise ValueError("Bundle configuration mismatch")
        RunConfig.from_dict(data["config"])
    for key in ("bundle_version", "collector_epoch"):
        if type(data[key]) is not int or data[key] < 0:
            raise ValueError(f"Invalid bundle {key}")
    if not 0 <= data["progress"] <= 1 or set(data["roles"]) != {"C", "P"}:
        raise ValueError("Invalid bundle metadata")
    for net in data["roles"].values():
        if set(net) != role_fields:
            raise ValueError("Unexpected network fields")
        if type(net["revision"]) is not int or not 0 <= net["revision"] <= data["bundle_version"]:
            raise ValueError("Invalid network revision")


def validate_bundle(data, config=None):
    _validate_metadata(data, config, BUNDLE_SCHEMA, {"revision", "state"})
    for net in data["roles"].values():
        for item in net["state"].values():
            if not isinstance(item, torch.Tensor) or (item.is_floating_point() and item.dtype != torch.float32):
                raise ValueError("Actor bundle requires fp32 floating weights")
    finite(data)
    return data


def validate_pair(data, config=None):
    """Validate the original T007 checkpoint format, including both EMAs."""
    _validate_metadata(data, config, SCHEMA, {"revision", "state", "ema"})
    for net in data["roles"].values():
        if set(net["ema"]) != {key for key, item in net["state"].items() if item.is_floating_point()}:
            raise ValueError("Missing EMA tensors")
        for key, item in net["ema"].items():
            if item.shape != net["state"][key].shape or item.dtype != torch.float32:
                raise ValueError(f"Invalid EMA tensor {key}")
    finite(data)
    return data


def actor_model(config, role):
    return RoutePolicyValueNet(config.model_config(role), role, seed=config.network(role).seed)


class PairReader:
    def __init__(self, config, device, factory=actor_model):
        self.config, self.device, self.factory = config, device, factory
        self.models = {}
        self.version = self.epoch = -1
        self.revisions = (0, 0)
        self.progress = 0.0
        self.load_errors = 0
        self._signature = None
        self.last_error = None

    def _load_models(self, roles):
        staging = {}
        for role in Role:
            model = self.factory(self.config, role)
            model.load_state_dict(roles[role.name]["state"], strict=True)
            staging[role] = model.eval().to(self.device)
        return staging

    def refresh(self, path):
        try:
            with open(path, "rb") as stream:
                stat = os.fstat(stream.fileno())
                signature = stat.st_ino, stat.st_size, stat.st_mtime_ns
                if signature == self._signature:
                    return False
                self._signature = signature
                data = validate_bundle(read(stream), self.config)
            version, epoch = data["bundle_version"], data["collector_epoch"]
            if epoch < self.epoch or (epoch == self.epoch and version <= self.version):
                raise ValueError("Bundle is older than the current pair")
            self.models = self._load_models(data["roles"])
            self.revisions = tuple(data["roles"][role.name]["revision"] for role in Role)
            self.version, self.epoch, self.progress = version, epoch, data["progress"]
            return True
        except FileNotFoundError:
            return False
        except Exception as exc:
            self.load_errors += 1
            self.last_error = str(exc)
            return False


def rng_state():
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, torch.from_numpy(keys.astype(np.int64)), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, keys.numpy().astype(np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def check_checkpoint(path, config):
    data = validate_pair(read(path), config)
    extra = data["learner"]
    if set(extra["networks"]) != {"C", "P"} or extra["total_steps"] < 0:
        raise ValueError("Invalid learner checkpoint")
    for role in ("C", "P"):
        opts = extra["networks"][role]
        if set(opts) != {"adam", "muon", "future", "optimizer_steps"} or (opts["future"] is None) != (role == "P"):
            raise ValueError(f"Incomplete optimizer state for {role}")
    if set(extra["rng"]) != {"python", "numpy", "torch", "cuda"} or extra["future_sd"].ndim != 1:
        raise ValueError("Incomplete learner checkpoint")
    return data


def save_checkpoint(path, learner):
    data = pair(learner)
    data["learner"] = learner.training_state()
    finite(data)
    save(path, data, lambda staged: check_checkpoint(staged, learner.config))
