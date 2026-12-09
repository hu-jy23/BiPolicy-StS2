"""Validate opt-in interpreter scheduling and legacy-plan resolution. Signed Codex/Infra."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

GAME=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(GAME/'python'),str(GAME/'tools/bipolicy')]
from bprl.training_io import configure_thread_scheduling
from bprl.config import RunConfig
from train_pilot import performance_settings


class SchedulingTests(unittest.TestCase):
    def test_legacy_does_not_change_interpreter_state(self):
        with patch('sys.setswitchinterval') as set_interval:
            self.assertEqual(configure_thread_scheduling({}),round(sys.getswitchinterval()*1e6))
            set_interval.assert_not_called()

    def test_only_learner_receives_switch_and_checkpoint_config_stays_identical(self):
        cfg=RunConfig();before=repr(cfg)
        actor,learner=performance_settings({'prepare_workers':1,'transfer_overlap':True,'learner_switch_interval_us':1000},cfg)
        self.assertNotIn('learner_switch_interval_us',actor)
        self.assertEqual(learner['learner_switch_interval_us'],1000)
        self.assertEqual(repr(cfg),before)
        old=sys.getswitchinterval()
        try:
            self.assertEqual(configure_thread_scheduling(learner),1000)
        finally:sys.setswitchinterval(old)

    def test_invalid_values_rejected_by_both_readers(self):
        for value in (-1,50001,True,1.5,'1000'):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):configure_thread_scheduling({'learner_switch_interval_us':value})
                with self.assertRaises(ValueError):performance_settings({'learner_switch_interval_us':value},RunConfig())


if __name__=='__main__':unittest.main()
