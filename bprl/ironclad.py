"""Select the reviewed AD configuration without inheriting new features silently."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from sts2rl.config import TrainConfig
from sts2rl.model import ModelConfig

_CONFIG = Path(__file__).resolve().parents[2] / "tools/remote/ironclad/train_config.json"
# Canonical JSON digests of the reviewed Ironclad profile and its inherited defaults.
_PROFILE = "64fc618d6ed0d1ed604fa63bd4bc3638e7a2695763d0d16d9b2629243820938d"
_DEFAULTS = "285c4a93213e3394b6318c537068e58833d149dd6de69941e059c51c2c15e0f5"


def fingerprint(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load():
    data = json.loads(_CONFIG.read_text())
    if fingerprint(data) != _PROFILE or fingerprint(asdict(TrainConfig())) != _DEFAULTS:
        raise ValueError("AD's Ironclad options changed. Review the active bprl paths before training.")
    data["model"] = ModelConfig(**data["model"])
    return TrainConfig(**data)
