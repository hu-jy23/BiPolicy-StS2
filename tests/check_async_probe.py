"""Check one-shot profiling control and exactly-once fallback. Signed Codex/Infra."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
from bprl.async_probe import AsyncProbe, measured_update


class ProbeTests(unittest.TestCase):
    def test_environment_disabled_and_one_shot(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(AsyncProbe.from_env())
        with patch.dict("os.environ", {"BPRL_INFRA_PROBE_DIR": "/tmp/probe", "BPRL_INFRA_PROBE_AT": "7"}):
            probe = AsyncProbe.from_env()
        self.assertFalse(probe.matches(6))
        self.assertTrue(probe.matches(7))
        probe.done = True
        self.assertFalse(probe.matches(7))

    def test_capture_failure_does_not_repeat_optimizer_update(self):
        calls = []
        learner = SimpleNamespace(version=100, collector_epoch=9,
                                  update=lambda batch: calls.append(batch) or {"version": 101})
        with tempfile.TemporaryDirectory() as directory:
            probe = AsyncProbe(directory, 3)
            # Exercise the safe path before importing the heavy profiling dependencies.
            with patch("bprl.async_probe.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
                result = probe.run(learner, ["batch"], directory)
            self.assertEqual(calls, [["batch"]])
            self.assertEqual(result["infra_probe"]["state"], "capture_failed")
            self.assertFalse(probe.matches(3))

    def test_measured_update_preserves_result_rng_and_hooks(self):
        import json
        import random
        import torch
        from concurrent.futures import ThreadPoolExecutor
        from bprl import learner as module
        from bprl.routing import Role

        fake = SimpleNamespace(prepare_workers=1, transfer_overlap=True,
                               forwards={role: lambda x: x for role in Role},
                               select=lambda x: x, loss=lambda x: x.square().sum())

        def role_update(role, batch):
            with ThreadPoolExecutor(1) as pool:
                pool.submit(module.collate_role, batch, role).result()
            value = fake.forwards[role](torch.tensor([2.0], requires_grad=True))
            fake.loss(value).backward()
            return {"gradient": value.grad.item(), "draw": random.random()}

        fake._update_role = role_update
        fake.update = lambda batch: {role.name: fake._update_role(role, batch) for role in Role}
        with patch.object(module, "collate_role", lambda batch, role: batch):
            original_collate = module.collate_role
            random.seed(31)
            expected = fake.update([1])
            rng = random.getstate()
            random.seed(31)
            with tempfile.TemporaryDirectory() as directory:
                actual, timing = measured_update(fake, [1], Path(directory))
                saved = json.loads((Path(directory) / "async-phases.json").read_text())
                self.assertEqual(saved["prepare_workers"], 1)
                self.assertEqual(saved["seconds"]["C.collate"]["calls"], 1)
                self.assertEqual(saved["seconds"]["P.collate"]["calls"], 1)
                self.assertTrue((Path(directory) / "C.collate.pstats").is_file())
                self.assertTrue((Path(directory) / "P.collate.pstats").is_file())
            self.assertEqual(actual, expected)
            self.assertEqual(random.getstate(), rng)
            self.assertIs(module.collate_role, original_collate)
            self.assertTrue(timing["cpu_profiled_diagnostic_not_a_throughput_sample"])


if __name__ == "__main__":
    unittest.main()
