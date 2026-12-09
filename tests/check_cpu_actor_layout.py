"""Regress the cluster6 GPU and pinned CPU pilot layouts. Signed Codex/Infra."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import train_pilot
from diagnostics import generate_cpu_actor_layout as generator

STEP_C = TOOLS / "configs/cluster6-stepC.json"


class CpuActorLayout(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.plan = Path(temp.name) / "plan.json"
        self.book = Path(temp.name) / "hosts.json"
        host = dict(name="cluster6", local=True, status="active", ssh=[], repo_path="/fixture",
                    gpus=[{"index": i} for i in range(6)],
                    numa_nodes=[{"node": 0, "cpus": list(range(48))}, {"node": 1, "cpus": list(range(48, 96))}])
        remote = dict(host, name="remote", local=False, ssh=["ssh", "remote"],
                      numa_nodes=[{"node": 0, "cpus": [200, 201]}])
        self.book.write_text(json.dumps({"hosts": [host, remote]}))

    def resolve(self, data, allowed=range(96)):
        self.plan.write_text(json.dumps(data))
        with patch.object(os, "sched_getaffinity", return_value=set(allowed)):
            return train_pilot.load_plan(self.plan, self.book)

    def test_gpu_base_and_pinned_extensions(self):
        base = self.resolve(json.loads(STEP_C.read_text()))
        gpu = base[3]["groups"]
        self.assertEqual([(g["device"], g["actors"], g["envs_per_actor"]) for g in gpu],
                         [(f"cuda:{i}", 6, 8) for i in range(1, 6)])
        for count in (8, 12):
            with self.subTest(count=count):
                result = self.resolve(generator.generate(STEP_C, count))
                cpu = [dict(device="cpu", actors=1, envs_per_actor=4, threads=1, cpus=[k, k+1])
                       for k in range(24, 24 + 2*count, 2)]
                self.assertEqual(result[3]["groups"], gpu + cpu)
                self.assertEqual({**result[3], "groups": gpu}, base[3])
                self.assertEqual(result[2], base[2])  # includes the entire checkpoint RunConfig

    def test_reject_wrong_node_duplicate_and_narrow_masks(self):
        plan = generator.generate(STEP_C, 8)
        g = plan["layout"]["local_actor"]["groups"][-1]
        for cpus, allowed, message in (([48, 49], range(96), "NUMA"),
                                       ([38, 38], range(96), "unique"),
                                       ([38, 39], range(39), "allowed CPU set")):
            with self.subTest(cpus=cpus), self.assertRaisesRegex(ValueError, message):
                g["cpus"] = cpus
                self.resolve(plan, allowed)
        g["gpu"] = 1
        with self.assertRaisesRegex(ValueError, "device=cpu"):
            self.resolve(plan)

    def test_remote_affinity_uses_remote_inventory(self):
        plan = json.loads(STEP_C.read_text())
        plan["layout"]["remote_actor"] = dict(host="remote", device="cpu", numa=0, cpus=[200, 201],
                                             actors=1, envs_per_actor=4, threads=1)
        self.assertEqual(self.resolve(plan)[4]["groups"][0]["cpus"], [200, 201])
        plan["layout"]["remote_actor"]["cpus"] = [200, 202]
        with self.assertRaisesRegex(ValueError, "NUMA"):
            self.resolve(plan)


if __name__ == "__main__":
    unittest.main()
