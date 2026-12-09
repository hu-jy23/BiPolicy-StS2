"""Check every cached input column on a retained mature batch. Signed Codex/Infra."""
import argparse
from dataclasses import fields
import json
import os
from pathlib import Path
import time

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('replay',type=Path);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    local=json.loads((args.replay.parent/'local.json').read_text())
    os.sched_setaffinity(0,local['learner_cpus'])
    import numpy as np
    from replay_speed_batch import load_batch
    from bprl import checkpoint
    from bprl.config import RunConfig
    from bprl.routing import Role
    from bprl.batches import collate_role
    from bprl.feature_cache import RoleFeatureCache
    from sts2rl.features import Ragged
    meta,segments=load_batch(args.replay)
    cfg=RunConfig.from_dict(checkpoint.read(args.replay/'checkpoint.pt')['config'])
    random=np.random.default_rng(517)
    result={'signature':'Codex/Infra','version':meta['version'],'roles':{},'passed':False}
    began=time.perf_counter()
    def equal(a,b,label):
        if isinstance(a,np.ndarray):
            if a.dtype!=b.dtype or a.shape!=b.shape or not np.array_equal(a,b,equal_nan=True):
                mismatch=np.flatnonzero(a.reshape(-1)!=b.reshape(-1))[:8].tolist() if a.shape==b.shape else []
                raise AssertionError(f'{label}: {a.dtype}/{a.shape} vs {b.dtype}/{b.shape}, indices {mismatch}')
        elif isinstance(a,(list,tuple)):
            assert len(a)==len(b),label
            for k,(x,y) in enumerate(zip(a,b,strict=True)):equal(x,y,f'{label}/{k}')
        else:assert a==b,label
    for role in Role:
        chunks=[]
        for s in segments:
            ix=np.flatnonzero(s.routes==role)
            if len(ix):chunks.append(s.frames.select(ix))
        frames=Ragged.concat(chunks);nc=cfg.network(role)
        cache=RoleFeatureCache(frames,role,attend=nc.macro_attend)
        count=0
        # Cover every row twice, with the real production minibatch size and tails.
        for epoch in range(2):
            order=random.permutation(len(frames))
            for k in range(0,len(frames),nc.minibatch):
                ix=order[k:k+nc.minibatch]
                a,ap=collate_role(frames.select(ix),role,attend=nc.macro_attend,packed=cfg.learner_fast)
                b,bp=cache.batch(ix,packed=cfg.learner_fast)
                assert list(a)==list(b),(role.name,'key order',list(a),list(b))
                for key in a:equal(a[key],b[key],f'{role.name}/{epoch}/{k}/{key}')
                for f in fields(ap):equal(getattr(ap,f.name),getattr(bp,f.name),f'{role.name}/{epoch}/{k}/private/{f.name}')
                count+=1
        result['roles'][role.name]={'rows':len(frames),'minibatches_checked':count,'cache_bytes':cache.nbytes}
    result.update(passed=True,seconds=time.perf_counter()-began)
    args.out.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
