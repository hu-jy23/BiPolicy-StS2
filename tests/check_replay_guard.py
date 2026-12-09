"""Prevent offline GPU replays overlapping production. Signed Codex/Infra."""
import errno
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'diagnostics'))
from replay_infra_batch import require_exclusive_replay


class ReplayGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();root=Path(self.tmp.name)
        self.live=root/'run';self.live.mkdir()
        self.proc=root/'proc';self.proc.mkdir()
        self.marker=root/'MEASURING';self.marker.touch()
        (self.live/'PAUSED').touch()
        self.cmd=self.proc/'123'/'cmdline';self.cmd.parent.mkdir();self.cmd.write_bytes(b'python\0diagnostic.py\0')

    def tearDown(self):self.tmp.cleanup()

    def guard(self):return require_exclusive_replay(self.live,self.marker,self.proc)

    def test_quiet_paused_run_is_accepted(self):self.guard()

    def test_both_markers_required(self):
        for name in (self.marker,self.live/'PAUSED'):
            name.unlink()
            with self.assertRaisesRegex(RuntimeError,'paused run'):self.guard()
            name.touch()

    def test_stale_markers_do_not_allow_live_training(self):
        for args in (b'python\0-m\0bprl.train\0train\0',b'python\0-m\0bprl.train\0remote\0',
                     b'python\0/root/release/train_pilot.py\0--resume\0'):
            self.cmd.write_bytes(args)
            with self.assertRaisesRegex(RuntimeError,'still running'):self.guard()

    def test_exited_process_is_ignored(self):
        with patch.object(Path,'read_bytes',side_effect=FileNotFoundError(errno.ENOENT,'exited')):self.guard()

    def test_permission_errors_fail_closed(self):
        with patch.object(Path,'read_bytes',side_effect=PermissionError(errno.EACCES,'denied')):
            with self.assertRaisesRegex(RuntimeError,'Cannot verify'):self.guard()


if __name__=='__main__':unittest.main()
