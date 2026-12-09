"""Interleaved same-process Python thread scheduling ablation. Signed Codex/Infra, 2026-12-09."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
import time
from unittest.mock import patch

from replay_infra_batch import digest, require_exclusive_replay
from replay_speed_batch import load_batch, rng_digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    require_exclusive_replay()
    local=json.loads((args.replay.parent/'local.json').read_text())
    os.sched_setaffinity(0,local['learner_cpus'])
    import torch
    from bprl import checkpoint
    from bprl.config import RunConfig
    from bprl.learner import Learner
    from bprl.routing import Role
    from sts2rl.model import use_tf32
    assert torch.cuda.device_count()==1
    torch.set_num_threads(local['learner_threads']);use_tf32()
    meta,segments=load_batch(args.replay)
    source=args.replay/'checkpoint.pt';saved=checkpoint.read(source)
    cfg=RunConfig.from_dict(saved['config'])
    expected=rng_digest({**saved['learner']['rng'],'cuda':saved['learner']['rng']['cuda'][:1]})
    del saved
    learner=Learner(cfg,prepare_workers=1,transfer_overlap=True)
    original_restore=checkpoint.restore_rng
    args.out.mkdir(parents=True,exist_ok=False)
    report=dict(signature='Codex/Infra',batch=meta,affinity=sorted(os.sched_getaffinity(0)),
                threads=torch.get_num_threads(),initial_switch_interval=sys.getswitchinterval(),
                cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),trials=[])
    def save():
        temp=args.out/'result.tmp';temp.write_text(json.dumps(report,indent=2));temp.replace(args.out/'result.json')
    def restore():
        with patch.object(checkpoint,'restore_rng',lambda state:original_restore({**state,'cuda':state['cuda'][:1]})):
            learner.restore(source)
        learner.collector_epoch=meta['collector_epoch']
        learner.consecutive_skips={r:0 for r in Role}
        assert rng_digest(checkpoint.rng_state())==expected
    cases={'base':(False,5000),'cache':(True,5000),'switch':(False,1000),'cache_switch':(True,1000)}
    def trial(case,*,warmup=False,deterministic=False):
        cache,interval=cases[case]
        restore();sys.setswitchinterval(interval/1e6);learner.feature_cache=cache
        torch.cuda.synchronize();begin=time.perf_counter();stats=learner.update(segments);torch.cuda.synchronize()
        seconds=time.perf_counter()-begin
        state=learner.training_state()
        result=dict(case=case,feature_cache=cache,interval_us=interval,warmup=warmup,deterministic=deterministic,seconds=seconds,
          model={r.name:digest(n.model.state_dict()) for r,n in learner.networks.items()},
          ema={r.name:digest(n.ema) for r,n in learner.networks.items()},
          optimizer={r:digest(s) for r,s in state['networks'].items()},future_sd=digest(state['future_sd']),
          post_rng=rng_digest(state['rng']),
          stats={r:{k:stats[r][k] for k in ('used','optimizer_steps','epochs_run','early_stop','nonfinite_skips','rows_per_step','kl','entropy')} for r in ('c','p')})
        report['trials'].append(result);save()
        print(json.dumps({k:result[k] for k in ('case','interval_us','warmup','deterministic','seconds')}),flush=True)
        return result
    trial('base',warmup=True);trial('cache',warmup=True)
    for case in ('base','cache','switch','cache_switch','base','cache_switch','switch','cache','base'):trial(case)
    measured=[r for r in report['trials'] if not r['warmup']]
    report['median_seconds']={name:median(r['seconds'] for r in measured if r['case']==name) for name in cases}
    selected=min(('cache','switch','cache_switch'),key=lambda name:report['median_seconds'][name])
    report['selected_case']=selected
    controls=[r for r in measured if r['case']=='base']
    keys=('model','ema','optimizer','future_sd','post_rng')
    report['control_bitwise_repeatable']=all(all(r[k]==controls[0][k] for k in keys) for r in controls)
    # Calibrate GPU arithmetic independently of scheduling. Deterministic mode is diagnostic-only.
    try:
        torch.use_deterministic_algorithms(True)
        a=trial('base',deterministic=True)
        report['deterministic_comparison']={}
        for case in ('cache','switch','cache_switch'):
            b=trial(case,deterministic=True)
            checks={k:a[k]==b[k] for k in keys}
            checks['same_step_schedule']=all(a['stats'][role][key]==b['stats'][role][key]
              for role in ('c','p') for key in ('used','optimizer_steps','epochs_run','early_stop','nonfinite_skips','rows_per_step'))
            report['deterministic_comparison'][case]=checks
    except (RuntimeError,ValueError) as exc:
        report['deterministic_error']=str(exc)
    finally:
        torch.use_deterministic_algorithms(False)
        sys.setswitchinterval(report['initial_switch_interval'])
    save()


if __name__=='__main__':main()
