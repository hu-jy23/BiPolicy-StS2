"""Require cached columns, packed storage offsets and values to match the reference. Codex/Infra."""
from dataclasses import fields
from pathlib import Path
import sys
import unittest

GAME=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(GAME/'python'),str(Path(__file__).parent)]
import numpy as np
import torch
from bprl.batches import collate_role
from bprl.feature_cache import RoleFeatureCache
from bprl.routing import Role
from bprl.training_io import transfer_actor_batch
from check_t007_learner import read_rollouts,role_batch


class CacheLayoutTest(unittest.TestCase):
    def test_both_roles_and_attention_modes_keep_canonical_layout(self):
        fixture=Path(__file__).parent/'fixtures'
        rollouts=read_rollouts(fixture/'t007-rollouts.bin')+read_rollouts(fixture/'t007-elite-rollouts.bin')
        for role in Role:
            frames,_=role_batch(rollouts,role,'cpu')
            ix=np.resize(np.arange(len(frames))[::-1],37)
            for attend in (False,True):
                with self.subTest(role=role.name,attend=attend):
                    ref,private=collate_role(frames.select(ix),role,attend=attend,packed=True)
                    cache=RoleFeatureCache(frames,role,attend=attend,shard_rows=31)
                    got,critic=cache.batch(ix,packed=True)
                    self.assertEqual(list(ref),list(got))
                    a,ap=transfer_actor_batch(ref,private,'cpu')
                    b,bp=transfer_actor_batch(got,critic,'cpu')
                    for key in a:
                        if isinstance(a[key],torch.Tensor):
                            self.assertTrue(torch.equal(a[key],b[key]),key)
                            self.assertEqual(a[key].storage_offset(),b[key].storage_offset(),key)
                            self.assertEqual(a[key].stride(),b[key].stride(),key)
                        elif key=='groups':
                            for (x,width),(y,width2) in zip(a[key],b[key],strict=True):
                                self.assertEqual(width,width2);self.assertTrue(torch.equal(x,y))
                                self.assertEqual(x.storage_offset(),y.storage_offset())
                        else:self.assertEqual(a[key],b[key])
                    for field in fields(ap):
                        x,y=getattr(ap,field.name),getattr(bp,field.name)
                        self.assertTrue(torch.equal(x,y),field.name)
                        self.assertEqual(x.storage_offset(),y.storage_offset(),field.name)


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
