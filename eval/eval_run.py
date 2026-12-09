"""Greedy whole-run evaluation with frozen inputs, replaceable policy and paired statistics.

Run from game-v0.114.0. One-process mode keeps inference in the coordinator,
so --processes 1 --engines-per-process 3 uses four persistent processes total.
Remote hosts need the same committed code, game build, checkpoint and Python deps.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from typing import Protocol

ACTIVE = Path(__file__).resolve().parents[3]
ROOT = ACTIVE.parent
sys.path.insert(0, str(ACTIVE/'python'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def read_rows(path, repair_tail=False):
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text()
    lines = text.splitlines()
    if lines and not text.endswith('\n'):
        # A torn final write is not a completed seed. Earlier records remain valid.
        print(f'Interrupted final JSONL record in {path}; ignoring trailing bytes', file=sys.stderr)
        if repair_tail:
            tail = lines[-1]
            backup = path.with_name(path.name+f'.partial-{time.time_ns()}')
            backup.write_text(tail, encoding='utf-8')
            path.write_text(''.join(line+'\n' for line in lines[:-1]), encoding='utf-8')
        lines = lines[:-1]
    return [json.loads(line) for line in lines if line.strip()]


def unique_rows(rows):
    seeds = [row['seed'] for row in rows]
    counts = Counter(seeds)
    duplicates = [seed for seed, count in counts.items() if count != 1]
    if duplicates:
        raise ValueError(f'Duplicate seed results: {duplicates}')
    return dict(zip(seeds, rows))


def exact_rows(rows, seeds):
    indexed = unique_rows(rows)
    missing, extra = set(seeds)-indexed.keys(), indexed.keys()-set(seeds)
    if missing or extra:
        raise ValueError(f'Result seed mismatch: missing={sorted(missing)}, extra={sorted(extra)}')
    return [indexed[seed] for seed in seeds]


def is_macro(obs):
    return not obs.in_combat and int(obs.decision) not in (0, 1, 12)


class Policy(Protocol):
    def act(self, observations: list) -> list[int]: ...


class ADSingleNet:
    """AD's original network, content alignment and candidate-wise greedy action."""
    def __init__(self, checkpoint, device='cpu', weights='ema', cuda_allocator_limit_mib=None):
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        import torch
        import sts2rl.features as features
        from sts2rl.model import ModelConfig, PolicyValueNet, load_state
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if device == 'cuda' and cuda_allocator_limit_mib is not None:
            total = torch.cuda.get_device_properties(0).total_memory
            fraction = cuda_allocator_limit_mib * 1024**2 / total
            torch.cuda.set_per_process_memory_fraction(fraction)
        blob = torch.load(checkpoint, map_location='cpu', weights_only=False)
        config = blob['config']['model']
        features.ATTEND = bool(config.get('macro_attend', False))
        self.net = PolicyValueNet(ModelConfig(**config)).eval()
        state_key = 'ema_state' if weights == 'ema' and blob.get('ema_state') else 'state'
        exported = blob.get('export', {}).get('weights')
        if exported and exported != weights:
            raise ValueError(f'Checkpoint exports {exported} weights; requested {weights}')
        load_state(self.net, blob[state_key], blob.get('content_names'))
        self.net.to(device)
        self.device = device
        self.metadata = {'state_key': state_key, 'requested_weights': weights, 'model': config,
                         'actual_weights': exported or ('ema' if state_key == 'ema_state' else 'raw'),
                         'torch_version': torch.__version__, 'cuda_version': torch.version.cuda,
                         'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                         'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
                         'tf32': False,
                         'checkpoint_version': blob.get('version'), 'export': blob.get('export'), 'parameters': sum(p.numel() for p in self.net.parameters())}
        print(json.dumps({'policy_loaded': self.metadata}, ensure_ascii=False), flush=True)

    def act(self, observations):
        import numpy as np
        import torch
        from sts2rl.features import Ragged, collate_ragged
        batch = collate_ragged(Ragged.from_obs(observations, np.ones(len(observations), dtype=np.int64))).to(self.device)
        with torch.inference_mode():
            logits, _ = self.net(batch)
        actions = logits.argmax(-1).tolist()
        if any(action < 0 or action >= obs.num_actions for obs, action in zip(observations, actions)):
            raise RuntimeError('Policy returned an invalid action')
        return actions


def runtime_hashes(dll=None, include_bipolicy=False):
    paths = [Path(__file__).with_name("card_metrics.py"),
             ACTIVE/"tools/bipolicy/dashboard/card_stats.py", *sorted((ACTIVE/'python/sts2env').glob('*.py')),
             *sorted((ACTIVE/'python/sts2rl').glob('*.py')),
             Path(__file__), ACTIVE/'engine/catalog/vocab.txt',
             ACTIVE/'engine/catalog/v0.114.0/catalog.json',
            ]
    if include_bipolicy:
        paths.extend(sorted((ACTIVE/'python/bprl').glob('*.py')))
    engine = dll or ACTIVE/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
    return {**{str(path.relative_to(ROOT)): sha256(path) for path in paths}, "engine_dll": sha256(engine)}


def validate_existing(rows, contract_hash):
    unique_rows(rows)
    if any(row.get('contract_sha256') != contract_hash for row in rows):
        raise ValueError('Existing result uses a different frozen contract')


def evaluate(seeds, contract, args, out, on_result=None):
    """One Python inference process drives asynchronous engine subprocesses."""
    from sts2env import EngineError, VecEnv
    from sts2env.protocol import TokenKind
    from card_metrics import EvalCardMetrics
    out.mkdir(parents=True, exist_ok=True)
    frozen = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    completed = read_rows(out/'runs.jsonl', repair_tail=True)
    validate_existing(completed, frozen)
    done = unique_rows(completed)
    if done.keys()-set(seeds):
        raise ValueError('Worker output contains seeds outside its assigned partition')
    remaining = iter(seed for seed in seeds if seed not in done)
    if len(done) == len(seeds):
        return completed
    is_bipolicy = contract.get("policy") == "BipolicyNet"
    sampled = contract.get("decision_mode") == "sample"
    tracing = contract.get("trace_actions", False)
    if is_bipolicy:
        from bprl.eval_adapter import BipolicyNet, sample_rng
        policy = BipolicyNet(args.checkpoint, args.device, args.weights, getattr(args, 'cuda_allocator_limit_mib', None))
        if policy.metadata != contract["networks"]:
            raise ValueError("Evaluation pair differs from the frozen contract")
    else:
        policy = ADSingleNet(args.checkpoint, args.device, args.weights, getattr(args,'cuda_allocator_limit_mib',None))
    write_json(out/'policy.json', policy.metadata)
    current, ready = {}, {}
    card_metrics = EvalCardMetrics() if contract.get('card_stats_version') == 1 else None
    log = (out/'engine.log').open('ab')
    reset_stream = (out/'resets.jsonl').open('a', encoding='utf-8')
    result_stream = (out/'runs.jsonl').open('a', encoding='utf-8')
    engine_args = {"dll": Path(args.dll)} if getattr(args, "dll", None) else {}
    env = VecEnv(min(args.engines_per_process, len(seeds)-len(done)), log=log, engine='csharp', **engine_args)

    def begin(index):
        seed = next(remaining, None)
        if seed is None:
            current.pop(index, None)
            return
        request = dict(contract['reset_flags'], op='reset', seed=seed, labels=False)
        reset_stream.write(json.dumps(request)+'\n'); reset_stream.flush()
        current[index] = {'seed': seed, 'started': time.monotonic(), 'decisions': 0,
                          'c_decisions': 0, 'p_decisions': 0, 'triples': Counter(),
                          'unknown_max': 0, 'last': None, 'encounter': None, 'room': None, 'combat_floor': None}
        if card_metrics:
            card_metrics.begin(index, seed)
        if sampled:
            current[index]["rng"] = sample_rng(seed, contract["sample_trial"])
        if tracing:
            current[index]["actions"] = []
            current[index]["logits_sha256"] = []
            current[index]["roles"] = []
        env.send(index, request)

    def finish(index, obs=None, error=None):
        run = current[index]
        last = obs or run['last']
        row = {key: run[key] for key in ('seed', 'decisions', 'c_decisions', 'p_decisions')}
        row.update(victory=bool(last and last.victory and not error), floor=last.floor if last else None,
                   act=last.act if last else None, final_hp=last.hp if last else None,
                   max_hp=last.max_hp if last else None, room_type=run['room'], encounter_id=run['encounter'],
                   wall_seconds=time.monotonic()-run['started'], error=error,
                   stuck=bool(last and (last.stuck or int(last.decision)==0)),
                   unknown_vocabulary_max=run['unknown_max'], triple_counts=dict(run['triples']),
                   contract_sha256=frozen)
        if is_bipolicy:
            row.update(contract["networks"], checkpoint_sha256=contract["checkpoint_sha256"], panel=contract["panel"])
        if tracing:
            row.update(actions=run["actions"], logits_sha256=run["logits_sha256"], roles=run["roles"])
        if card_metrics:
            card_metrics.finish(index, row)
        result_stream.write(json.dumps(row, ensure_ascii=False)+'\n'); result_stream.flush()
        completed.append(row)
        if on_result is not None:
            on_result(row)
        print(json.dumps({'completed': len(completed), 'seed': row['seed'], 'victory': row['victory'], 'error': error}), flush=True)
        begin(index)

    try:
        for i in range(len(env)):
            begin(i)
        while current:
            for index, obs in env.recv_ready(timeout=1.0):
                if isinstance(obs, EngineError):
                    finish(index, error=str(obs))
                    continue
                run = current[index]
                run['last'] = obs
                if card_metrics:
                    card_metrics.observe(index, obs)
                run['unknown_max'] = max(run['unknown_max'], int(obs.header[14]))
                key = f"run|{int(obs.decision)}|{int(obs.in_combat)}"
                run['triples'][key] += 1
                global_rows = [i for i, row in enumerate(obs.tok_ints) if int(row[0]) == int(TokenKind.GLOBAL)]
                if global_rows:
                    room = int(obs.tok_feats[global_rows[0],14])
                    if not obs.done or room:
                        run['room'] = room
                combat = (obs.extra or {}).get('combat')
                if combat:
                    run['encounter'] = combat.get('encounter')
                    run['combat_floor'] = combat.get('floor', obs.floor)
                if run['combat_floor'] != obs.floor or (not obs.in_combat and int(obs.decision) not in (5,12)):
                    run['encounter'] = None
                if run['unknown_max']:
                    finish(index, obs, 'unknown vocabulary keys')
                elif obs.done or obs.stuck or int(obs.decision)==0:
                    finish(index, obs)
                elif run['decisions'] >= args.max_decisions:
                    finish(index, obs, 'decision limit')
                else:
                    ready[index] = obs
            if ready and set(ready) == set(current):
                ids = sorted(ready) if is_bipolicy else list(ready)
                observations = [ready[index] for index in ids]
                if is_bipolicy and (sampled or tracing):
                    logits = policy.logits(observations)
                    actions = policy.choose(logits, [current[i]["rng"] for i in ids] if sampled else None)
                    if tracing:
                        for i, scores in zip(ids, logits, strict=True):
                            current[i]["logits_sha256"].append(hashlib.sha256(scores.tobytes()).hexdigest())
                else:
                    actions = policy.act(observations)
                for index, action in zip(ids, actions):
                    run = current[index]
                    if tracing:
                        run['actions'].append(action)
                        run['roles'].append('P' if is_macro(ready[index]) else 'C')
                    run['decisions'] += 1
                    run['p_decisions' if is_macro(ready[index]) else 'c_decisions'] += 1
                    if card_metrics:
                        card_metrics.before_step(index, ready[index], action)
                    env.send_step(index, action)
                ready.clear()
            for index in list(current):
                if time.monotonic()-current[index]['started'] > args.time_cap:
                    # Kill only this task's engine. VecEnv respawns after EOF.
                    env.envs[index]._proc.p.kill()
    finally:
        env.close()
        log.close(); reset_stream.close(); result_stream.close()
    if args.device == 'cuda':
        import torch
        write_json(out/'cuda_memory.json', {'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
                                          'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,
                                          'allocator_limit_mib':getattr(args,'cuda_allocator_limit_mib',None)})
    return exact_rows(completed, seeds)


def wilson(wins, total):
    z = 1.959963984540054
    p = wins/total
    den = 1+z*z/total
    center = (p+z*z/(2*total))/den
    half = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
    return [center-half, center+half]


def summarize(rows, elapsed):
    if not rows:
        raise ValueError('No completed results')
    unique_rows(rows)
    n = len(rows); wins = sum(row['victory'] for row in rows)
    triples = Counter(); deaths = Counter()
    for row in rows:
        triples.update(row['triple_counts'])
        if not row['victory'] and not row.get('error') and not row.get('stuck'):
            deaths[f"{row['act']}|{row['room_type']}"] += 1
    unexpected = {}
    for key, count in triples.items():
        mode, kind, combat = key.split('|'); kind, combat = int(kind), int(combat)
        if (kind == 1 and not combat) or (kind in (5,6,7,8,9,11) and combat):
            unexpected[key] = count
    return {'runs': n, 'wins': wins, 'win_rate': wins/n, 'wilson95': wilson(wins,n),
            'mean_floor': sum(row['floor'] or 0 for row in rows)/n,
            'reach_act2': sum(row['victory'] or (row['act'] is not None and row['act'] >= 1) for row in rows)/n,
            'reach_act3': sum(row['victory'] or (row['act'] is not None and row['act'] >= 2) for row in rows)/n,
            'deaths_by_act_room': dict(deaths), 'mean_c_decisions': sum(row['c_decisions'] for row in rows)/n,
            'mean_p_decisions': sum(row['p_decisions'] for row in rows)/n, 'wall_seconds': elapsed,
            'runs_per_second': n/elapsed if elapsed else None, 'triple_counts': dict(triples),
            'unexpected_triples': unexpected, 'engine_errors': sum(bool(row.get('error')) for row in rows),
            'stuck': sum(bool(row.get('stuck')) for row in rows),
            'unknown_vocabulary_max': max(row['unknown_vocabulary_max'] for row in rows)}


def compare(left, right, bootstrap=20000, seeds=None):
    import numpy as np
    a = unique_rows(read_rows(Path(left)/'runs.jsonl'))
    b = unique_rows(read_rows(Path(right)/'runs.jsonl'))
    if seeds is not None:
        if set(seeds)-a.keys() or set(seeds)-b.keys():
            raise ValueError('Explicit paired slice is incomplete')
        a = {seed:a[seed] for seed in seeds}
        b = {seed:b[seed] for seed in seeds}
    if not a or a.keys() != b.keys():
        raise ValueError('Paired comparison requires exactly the same nonempty seed set')
    if any(row.get('error') or row.get('stuck') for row in [*a.values(), *b.values()]):
        raise ValueError('Paired comparison contains engine errors or stuck runs')
    plus = sum(not a[seed]['victory'] and b[seed]['victory'] for seed in a)
    minus = sum(a[seed]['victory'] and not b[seed]['victory'] for seed in a)
    discordant = plus+minus
    if discordant:
        lower = min(plus,minus)
        logs = [math.lgamma(discordant+1)-math.lgamma(i+1)-math.lgamma(discordant-i+1)-discordant*math.log(2) for i in range(lower+1)]
        pvalue = min(1., 2*sum(math.exp(x) for x in logs))
    else:
        pvalue = 1.
    n = len(a)
    draws = np.random.default_rng(22).multinomial(n, [plus/n, minus/n, 1-discordant/n], size=bootstrap)
    delta = (draws[:,0]-draws[:,1])/n
    differing = {seed: {key:[a[seed].get(key), b[seed].get(key)] for key in ('victory','floor','decisions','final_hp')
                        if a[seed].get(key) != b[seed].get(key)} for seed in a}
    return {'pairs': n, 'difference_right_minus_left': (plus-minus)/n, 'left_only_wins': minus,
            'right_only_wins': plus, 'mcnemar_exact_p': pvalue, 'paired_bootstrap95': np.quantile(delta,[.025,.975]).tolist(),
            'bootstrap_repetitions': bootstrap, 'bootstrap_seed': 22,
            'differing_run_fields': {seed:value for seed,value in differing.items() if value}}


def configured_hosts(args):
    """Read new host inventory; retain legacy T002 remotes files for replay."""
    local={'name':'main','ssh':None,'python':sys.executable,'root':str(ROOT)}
    if not args.hosts:return [local]
    pool=json.loads(args.hosts.read_text())
    if 'hosts' not in pool:
        return [local]+[dict(h,root=args.remote_root,python=args.remote_python) for h in pool['remotes']]
    if pool.get('version')!=1:raise ValueError('Unsupported hosts inventory version')
    records=pool['hosts'];names=[h['name'] for h in records]
    if len(names)!=len(set(names)):raise ValueError('Duplicate host name')
    locals_=[h for h in records if h['local']]
    if len(locals_)!=1 or locals_[0]['status']!='active':raise ValueError('One active local host is required')
    local['name']=locals_[0]['name']
    hosts=[local]
    for h in records:
        if h['local'] or h['status']!='active':continue
        if not h['ssh'] or h['ssh'][0]!='ssh':raise ValueError('Remote needs an SSH argument list')
        hosts.append({'name':h['name'],'ssh':h['ssh'],'root':h['repo_path'],'python':h['venv_python']})
    return hosts



def panel_access(seeds, panel, milestone):
    frozen = ROOT / "seeds/bipolicy/BPTEST1.json"
    protected = set(json.loads(frozen.read_text())["seeds"])
    milestone_panel = panel.upper() == "BPTEST1" or bool(protected.intersection(seeds))
    if milestone_panel and not milestone:
        raise ValueError("BPTEST1 requires an explicit --milestone")
    return milestone_panel


def record_milestone(path, contract):
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": time.time(), "checkpoint_sha256": contract["checkpoint_sha256"],
           "seed_count": len(contract["seeds"]), "panel": contract["panel"],
           "seeds_sha256": contract["seeds_sha256"],
           "contract_sha256": hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())

def launch(args):
    source = json.loads(args.seeds.read_text(encoding='utf-8'))
    seeds = source['seeds'][args.start:args.stop]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Selected seed slice must be nonempty and unique')
    panel = str(source.get("name", args.seeds.stem))
    milestone = bool(getattr(args, "milestone", False))
    protected = panel_access(seeds, panel, milestone)
    if protected:
        panel = "BPTEST1"
    flags = json.loads(args.flags.read_text(encoding='utf-8'))
    if flags.get('mode') != 'run' or flags.get('privileged') or flags.get('future_content'):
        raise ValueError('Evaluation requires run mode and public observations')
    flags.update(character=args.character, ascension=args.ascension, obs_format=args.obs_format)
    bipolicy = args.policy == "BipolicyNet"
    decision_mode = getattr(args, "decision_mode", "greedy")
    dll = getattr(args, "dll", None)
    if bipolicy:
        raw_diagnostic = (args.weights == "raw" and decision_mode == "sample"
                          and getattr(args, "training_sample_diagnostic", False) and not protected)
        if (args.weights != "ema" and not raw_diagnostic) or flags.get("obs_format") != 29 or flags.get("auto_relics") is not False or flags.get("route_summary") is not True or flags.get("oracle"):
            raise ValueError("Bipolicy requires the public PLAN format-29 flags. Raw weights are for sampled diagnostics only.")
        from bprl.eval_adapter import checkpoint_metadata
    elif decision_mode != "greedy":
        raise ValueError("Sample diagnostics require BipolicyNet")
    contract = {'version': 4, 'policy': args.policy, 'checkpoint_sha256': sha256(args.checkpoint),
                'weights': args.weights, 'reset_flags': flags,
                'inference_backend': {'batching': 'synchronous_active_envs', 'deterministic_algorithms': True, 'cublas_workspace_config': ':4096:8',
                                      'tf32': False, 'cudnn_benchmark': False}, 'seeds_sha256': sha256(args.seeds),
                'seeds': seeds, 'device': args.device, 'max_decisions': args.max_decisions, 'time_cap': args.time_cap,
                'runtime_sha256': runtime_hashes(dll, bipolicy),
                'panel': panel, 'milestone': milestone,
                'decision_mode': decision_mode, 'sample_trial': getattr(args, 'sample_trial', 0),
                'trace_actions': getattr(args, 'trace_actions', False),
                'card_stats_version': 1 if bipolicy and getattr(args, 'card_stats', True) else 0,
                'processes': args.processes, 'engines_per_process': args.engines_per_process,
                'hosts_sha256': sha256(args.hosts) if args.hosts else None,
                'cuda_allocator_limit_mib':getattr(args,'cuda_allocator_limit_mib',None)}
    if bipolicy:
        contract["networks"] = checkpoint_metadata(args.checkpoint, args.weights)
    if protected:
        record_milestone(getattr(args, "milestone_ledger", Path("/root/bipolicy/BPTEST1-uses.jsonl")), contract)
    args.out.mkdir(parents=True, exist_ok=True)
    contract_file = args.out/'contract.json'
    if contract_file.exists() and json.loads(contract_file.read_text()) != contract:
        raise ValueError('Existing output contract differs; choose a new output directory')
    write_json(contract_file,contract)
    t0=time.monotonic()
    existing=read_rows(args.out/'runs.jsonl', repair_tail=True)
    root_done=unique_rows(existing)
    recovered=set()
    for partition in sorted(args.out.glob('partition-*.jsonl')):
        for row in read_rows(partition):
            if row['seed'] in recovered:
                raise ValueError('Duplicate seed in worker partitions')
            recovered.add(row['seed'])
            if row['seed'] in root_done:
                if row != root_done[row['seed']]:
                    raise ValueError('Conflicting completed partition result')
            else:
                root_done[row['seed']]=row
                existing.append(row)
    frozen=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    validate_existing(existing,frozen)
    done=unique_rows(existing)
    if done.keys()-set(seeds):
        raise ValueError('Existing output has unexpected seeds')
    todo=[seed for seed in seeds if seed not in done]
    if args.processes == 1 and not args.hosts:
        rows=evaluate(seeds,contract,args,args.out)
    elif todo:
        hosts=configured_hosts(args)
        assignments=[(host,rank) for host in hosts for rank in range(args.processes)]
        processes=[]
        attempt=time.time_ns()
        try:
            for number,(host,rank) in enumerate(assignments):
                part=todo[number::len(assignments)]
                if not part:continue
                name=f"{host['name']}-{rank}-{attempt}"
                job={'seeds':part,'contract':contract,'checkpoint':str(args.remote_checkpoint or args.checkpoint),
                     'device':args.device,'weights':args.weights,'engines_per_process':args.engines_per_process,
                     'time_cap':args.time_cap,'max_decisions':args.max_decisions,
                     'dll':str(dll) if dll else None,
                     'cuda_allocator_limit_mib':getattr(args,'cuda_allocator_limit_mib',None)}
                script=str(Path(host['root'])/'game-v0.114.0/tools/bipolicy/eval/eval_run.py')
                command=[host['python'],script,'worker']
                if host['ssh']:
                    command=host['ssh']+[shlex.join(command)]
                else:
                    job['checkpoint']=str(args.checkpoint)
                log=(args.out/(name+'.log')).open('wb')
                result=args.out/('partition-'+name+'.jsonl')
                stream=result.open('wb')
                proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=stream,stderr=log)
                processes.append((proc,stream,log,result,args.out/(name+'.log')))
                proc.stdin.write(json.dumps(job).encode());proc.stdin.close()
            rows=list(existing)
            for proc,stream,log,result,log_path in processes:
                code=proc.wait();stream.close();log.close()
                if code:raise RuntimeError(f'Worker failed exit={code}, see {log_path}')
                rows += read_rows(result)
        finally:
            for proc,stream,log,result,log_path in processes:
                if proc.poll() is None:
                    proc.terminate()
            for proc,stream,log,result,log_path in processes:
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                stream.close()
                log.close()
        rows=exact_rows(rows,seeds)
        (args.out/'runs.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    else:
        rows=existing
    rows=exact_rows(rows,seeds)
    temporary=args.out/'runs.jsonl.tmp'
    temporary.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    temporary.replace(args.out/'runs.jsonl')
    summary=summarize(rows,time.monotonic()-t0)
    summary['duplicate_count'] = len(rows) - len({r['seed'] for r in rows})
    summary['decision_mode'] = decision_mode
    summary['repeats_per_seed'] = 1
    summary['evaluated_this_invocation']=len(todo)
    summary['runs_per_second']=len(todo)/summary['wall_seconds'] if todo else None
    if contract.get("card_stats_version"):
        from card_metrics import save_study
        cards = save_study(args.out, rows, contract, args.checkpoint,
                           ACTIVE/"engine/catalog/v0.114.0/catalog.json", args.start)
        summary["card_stats_seconds"] = cards["card_stats_seconds"]
        summary["card_stats_valid_seeds"] = cards["valid_seeds"]
        summary["card_stats_version"] = cards["card_stats_version"]
    write_json(args.out/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return bool(summary['engine_errors'] or summary['stuck'] or summary['unknown_vocabulary_max'])


def worker():
    import contextlib
    job=json.load(sys.stdin)
    args=argparse.Namespace(**{k:v for k,v in job.items() if k not in ('seeds','contract')})
    contract = job["contract"]
    panel_access(job["seeds"], contract.get("panel", ""), contract.get("milestone", False))
    if sha256(args.checkpoint) != contract['checkpoint_sha256'] or runtime_hashes(getattr(args, "dll", None), contract.get("policy") == "BipolicyNet") != contract['runtime_sha256']:
        raise ValueError('Worker runtime or checkpoint differs from the frozen contract')
    # Keep task files on persistent storage. stdout transports only result rows.
    base=Path('/root/bipolicy/eval-workers');base.mkdir(exist_ok=True,parents=True)
    directory=base/f't002-{time.time_ns()}-{os.getpid()}'
    directory.mkdir()
    print(f'Worker artifacts: {directory}',file=sys.stderr,flush=True)
    write_json(directory/'contract.json',job['contract'])
    output=sys.stdout
    def emit(row):
        output.write(json.dumps(row,ensure_ascii=False)+'\n');output.flush()
    with contextlib.redirect_stdout(sys.stderr):
        evaluate(job['seeds'],job['contract'],args,directory,on_result=emit)


def main():
    def interrupted(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, interrupted)
    if hasattr(signal, 'SIGHUP'):
        signal.signal(signal.SIGHUP, interrupted)
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run')
    run.add_argument('--policy',choices=['ADSingleNet','BipolicyNet'],default='ADSingleNet')
    run.add_argument('--checkpoint',type=Path,required=True)
    run.add_argument('--weights',choices=['ema','raw'],default='ema')
    run.add_argument('--seeds',type=Path,required=True)
    run.add_argument('--start',type=int,default=0);run.add_argument('--stop',type=int)
    run.add_argument('--flags',type=Path,required=True)
    run.add_argument('--character',default='IRONCLAD');run.add_argument('--ascension',type=int,default=10)
    run.add_argument('--obs-format',type=int,choices=[28,29],default=28)
    run.add_argument('--processes',type=int,default=1);run.add_argument('--engines-per-process',type=int,default=3)
    run.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    run.add_argument('--cuda-allocator-limit-mib',type=int)
    run.add_argument('--hosts',type=Path)
    run.add_argument('--remote-root',default='/root/bipolicy/Sts2-Bipolicy-Alphadefect_base')
    run.add_argument('--remote-python',default='/root/bipolicy/venv/bin/python')
    run.add_argument('--remote-checkpoint',type=Path)
    run.add_argument('--max-decisions',type=int,default=20000);run.add_argument('--time-cap',type=float,default=1800)
    run.add_argument('--out',type=Path,required=True)
    run.add_argument('--milestone',action='store_true')
    run.add_argument('--milestone-ledger',type=Path,default=Path('/root/bipolicy/BPTEST1-uses.jsonl'))
    run.add_argument('--decision-mode',choices=['greedy','sample'],default='greedy')
    run.add_argument('--sample-trial',type=int,default=0)
    run.add_argument('--trace-actions',action='store_true')
    run.add_argument('--card-stats',action=argparse.BooleanOptionalAction,default=True,
                     help='record card rewards and deck ownership during Bipolicy evaluation')
    run.add_argument('--dll',type=Path)
    sub.add_parser('worker')
    pair=sub.add_parser('compare');pair.add_argument('--left',type=Path,required=True);pair.add_argument('--right',type=Path,required=True)
    pair.add_argument('--out',type=Path,required=True)
    pair.add_argument('--seeds',type=Path);pair.add_argument('--start',type=int,default=0);pair.add_argument('--stop',type=int)
    args=parser.parse_args()
    if args.command=='worker':worker();return
    if args.command=='compare':
        seeds=json.loads(args.seeds.read_text())['seeds'][args.start:args.stop] if args.seeds else None
        result=compare(args.left,args.right,seeds=seeds);write_json(args.out,result);print(json.dumps(result));return
    if min(args.processes,args.engines_per_process,args.max_decisions,args.time_cap)<=0:
        parser.error('Process/engine counts and run limits must be positive')
    raise SystemExit(launch(args))


if __name__=='__main__':
    main()
