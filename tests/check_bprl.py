"""T006 CPU checks, CUDA conformance/gradients and short CUDA diagnostics."""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields, replace
from itertools import product
import json
import os
from pathlib import Path
from statistics import median
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
from bprl.batches import CriticExtras, collate_role
from bprl.config import RunConfig, ironclad_model
from bprl.model import RoutePolicyValueNet
from bprl.optim import build_optimizers
from bprl.routing import Mode, Role, action_rows, route, route_batch
from bprl.trajectory import Segment, Step
from sts2env.protocol import ActionKind, DecisionKind, Obs, TokenKind, Zone
from sts2rl.features import Ragged, collate_ragged
from sts2rl.model import PolicyValueNet, packed_meta

FIXTURE = Path(__file__).parent / "fixtures" / "frames29.npz"


def raises(fn):
    try:
        fn()
    except (ValueError, RuntimeError, TypeError):
        return
    raise AssertionError("Invalid input was accepted")


def frames():
    with np.load(FIXTURE, allow_pickle=False) as data:
        r = Ragged(**{key: data[key] for key in data})
    assert (r.header[:, 0] == 29).all()
    assert r.tok_priv.any()
    assert TokenKind.FUTURE_CONTENT in r.tok_ints[:, 0]
    return r


def subset(r, role):
    rows = action_rows(r.header[:, 1], np.diff(r.cand_off))
    rows &= route_batch(r.modes(), r.header[:, 1], r.header[:, 11]) == role
    return r.select(np.flatnonzero(rows))


def inputs(r, role, *, device="cpu", attend=False, fast=False):
    p, e = collate_role(r, role, attend=attend, packed=fast)
    return p.to(device), e.to(device)


def routing_and_config(r):
    combinations = list(product(Mode, DecisionKind, (False, True)))
    expected = [Role.C if m is Mode.COMBAT or c or int(k) in (0, 1, 12) else Role.P
                for m, k, c in combinations]
    assert [route(m, k, c) for m, k, c in combinations] == expected
    assert np.array_equal(route_batch(*np.array(combinations).T), expected)
    # T001 report B3. Real triples are frozen independently of these runs.
    t001 = [(1, 1, 1, 0), (1, 2, 0, 1), (1, 2, 1, 0), (1, 3, 0, 1),
            (1, 4, 0, 1), (1, 5, 0, 1), (1, 6, 0, 1), (1, 7, 0, 1),
            (1, 8, 0, 1), (1, 9, 0, 1), (1, 11, 0, 1), (1, 12, 0, 0),
            (0, 1, 1, 0), (0, 12, 0, 0)]
    assert [int(route(*x[:3])) for x in t001] == [x[3] for x in t001]
    assert route("run", DecisionKind.CARD_SELECT, True) is Role.C
    roles = route_batch(r.modes(), r.header[:, 1], r.header[:, 11])
    potion_actions = np.isin(r.cand_ints[:, 0], [ActionKind.USE_POTION, ActionKind.DISCARD_POTION])
    potion_frames = np.unique(np.repeat(np.arange(len(r)), np.diff(r.cand_off))[potion_actions])
    in_combat = r.header[potion_frames, 11] == 1
    assert in_combat.any() and (~in_combat).any()
    assert (roles[potion_frames[in_combat]] == Role.C).all()
    assert (roles[potion_frames[~in_combat]] == Role.P).all()
    combat_select = (r.header[:, 1] == DecisionKind.CARD_SELECT) & (r.header[:, 11] == 1)
    assert combat_select.any() and (roles[combat_select] == Role.C).all()
    raises(lambda: route("run", 255, True))
    raises(lambda: route_batch([1], [255], [1]))
    raises(lambda: route_batch([2], [1], [1]))
    terminal = r.select(np.flatnonzero(r.header[:, 4] | r.header[:, 15]))
    assert len(terminal)
    assert not action_rows(terminal.header[:, 1], np.diff(terminal.cand_off)).any()
    assert (route_batch(terminal.modes(), terminal.header[:, 1], terminal.header[:, 11]) == Role.C).all()
    raises(lambda: collate_role(terminal, Role.C, attend=False))
    cfg = RunConfig()
    assert RunConfig.from_dict(asdict(cfg)) == cfg
    raises(lambda: RunConfig.from_dict({"extra": 9}))
    raises(lambda: RunConfig.from_dict({"combat": {"extra": 9}}))
    raises(lambda: RunConfig.from_dict({"combat": {"macro_attend": True}}))
    raises(lambda: RunConfig.from_dict({"planner": {"minibatch": False}}))
    assert RunConfig.from_dict({"combat": {"macro_attend": True}, "planner": {"macro_attend": True}})
    for role, values in ((Role.C, (3.75e-5, 7.5e-5, 0.01, 0.03, 4096, 4)),
                         (Role.P, (1.875e-5, 3.75e-5, 0.05, 0.02, 2048, 1))):
        n = cfg.network(role)
        assert (n.adam_lr, n.muon_lr, n.entropy_coef, n.target_kl, n.minibatch, n.grad_accum) == values
        assert n.epochs == 2 and n.ema_decay == 0.999
    assert not cfg.reset.auto_relics and cfg.reset.route_summary and cfg.reset.privileged and cfg.obs_format == 29
    raw = subset(r, Role.C)
    end = raw.tok_off[1]
    last_c = raw.cand_off[1]
    obs = Obs(raw.header[0], raw.tok_ints[:end], raw.tok_feats[:end], raw.tok_priv[:end],
              raw.cand_ints[:last_c], raw.cand_feats[:last_c])
    step = Step(obs, 0, 0.1, Role.C, 0.4, Role.C, -0.2, 3, 2, 1)
    Segment("g0", (step,), 0, None, None, True)
    Segment("g0", (step,), 0.4, Role.P, 4, False)
    raises(lambda: Segment("g0", (step,), 0, None, None, False))
    raises(lambda: Segment("g0", (step,), 0.4, Role.P, 2, False))
    raises(lambda: replace(step, value_owner=Role.P))
    invalid = obs.header.copy()
    invalid[1] = DecisionKind.STUCK
    raises(lambda: replace(step, obs=replace(obs, header=invalid)))
    print(json.dumps({"routing_combinations": len(combinations), "T001_triples": len(t001),
                      "combat_card_select_frames": int(combat_select.sum()),
                      "potion_candidate_frames": len(potion_frames),
                      "terminal_fixture_rows": len(terminal), "config_validated": True}))


def losses(logits, value, extra):
    # Weight candidates differently so the scorer terms are not invariant to
    # individual candidate scores. Include independent HL, auxiliary and FH losses.
    legal = torch.isfinite(logits)
    safe = logits.masked_fill(~legal, 0)
    targets = torch.arange(safe.shape[1], device=safe.device).float().sin()
    return (((safe.float() - targets) * legal).square().sum() / legal.sum()
            + (value.float() - .34).square().mean()
            + extra["hl_logits"].float().log_softmax(-1)[:, 3].neg().mean()
            + (extra["aux"].float() - .21).square().mean()
            + (extra["fh"].float() - .41).square().mean())


def step_optim(opt, device):
    opt.muon.step(torch.tensor(1.0, device=device))
    opt.adam.step()
    if opt.future_adam is not None:
        opt.future_adam.step()


def manifest_and_independence(r):
    cfg = ironclad_model(oracle=True)
    c, p = (RoutePolicyValueNet(cfg, role, seed=int(role)) for role in Role)
    assert not ({x.untyped_storage().data_ptr() for x in c.parameters()}
                & {x.untyped_storage().data_ptr() for x in p.parameters()})
    ref = PolicyValueNet(cfg)
    original_names = set(dict(ref.named_parameters()))
    drop_c = {"phi_mlp", "cand_mlp_m", "value_mlp_m", "value_hl_m", "fut_emb", "fut_slot",
              "fut_in", "fut_out", "orc_emb", "orc_slot", "orc_sub", "orc_in", "orc_out"}
    drop_p = {"phi_mlp", "cand_mlp", "value_mlp", "value_hl", "value_aux", "fh_pred", "fh_res",
              "rcy_a", "rcy_b", "rcy_c", "rcy_p", "move_in", "move_out"}
    optimizers = []
    for model, excluded in ((c, drop_c), (p, drop_p)):
        manifest = model.parameter_manifest()
        assert set(manifest["dropped"]) == {n for n in original_names if n.split(".")[0] in excluded}
        assert set(manifest["kept"]) == original_names - set(manifest["dropped"])
        assert set(manifest["kept"]) == set(dict(model.named_parameters()))
        opt = build_optimizers(model, RunConfig().network(model.role))
        seen = [x for g in opt.adam.param_groups for x in g["params"]] + opt.muon.params
        if opt.future_adam is not None:
            seen.extend(x for g in opt.future_adam.param_groups for x in g["params"])
        assert len({id(x) for x in seen}) == len(seen) == len(manifest["kept"])
        raises(lambda: model.load_state_dict(ref.state_dict()))
        raises(lambda: model.load_state_dict(model.state_dict(), strict=False))
        model.load_state_dict(model.state_dict())
        optimizers.append(opt)
        print(json.dumps({"manifest": {"role": model.role.name,
                                      "kept_parameters": manifest["kept_count"],
                                      "dropped_parameters": manifest["dropped_count"],
                                      "kept_tensors": len(manifest["kept"])}}))
    before = {n: v.clone() for n, v in p.named_parameters()}
    p_muon = {n: b.clone() for n, b in optimizers[1].muon.buf.items()}
    c_batch = subset(r, Role.C).select(np.arange(6))
    losses(*c.forward_all(*inputs(c_batch, Role.C))).backward()
    step_optim(optimizers[0], "cpu")
    assert all(v.grad is None and torch.equal(v, before[n]) for n, v in p.named_parameters())
    assert all(torch.equal(b, p_muon[n]) for n, b in optimizers[1].muon.buf.items())
    assert not optimizers[1].adam.state and optimizers[1].future_adam is None
    before = {n: v.clone() for n, v in c.named_parameters()}
    c_optim = optimizers[0]
    c_state = [value.clone() for opt in (c_optim.adam, c_optim.future_adam)
               for state in opt.state.values() for value in state.values()]
    c_state += [b.clone() for b in c_optim.muon.buf.values()]
    c.zero_grad(set_to_none=True)
    p_batch = subset(r, Role.P).select(np.arange(6))
    logits, value, extra = p.forward_all(*inputs(p_batch, Role.P))
    (logits[torch.isfinite(logits)].square().mean() + value.square().mean()
     + extra["hl_logits"].float().log_softmax(-1)[:, 3].neg().mean()).backward()
    step_optim(optimizers[1], "cpu")
    assert all(v.grad is None and torch.equal(v, before[n]) for n, v in c.named_parameters())
    current = [value for opt in (c_optim.adam, c_optim.future_adam)
               for state in opt.state.values() for value in state.values()]
    current += list(c_optim.muon.buf.values())
    assert len(current) == len(c_state)
    assert all(torch.equal(a, b) for a, b in zip(c_state, current))
    print(json.dumps({"independent_backward_directions": 2}))


def check_equivalence(r, device):
    tolerance = 0 if device == "cpu" else 2e-5
    max_diff = 0.0
    comparisons = 0
    for role in Role:
        for attend in (False, True):
            cfg = replace(ironclad_model(attend), recycle=(role is Role.C))
            reference = PolicyValueNet(cfg).to(device).eval().infer_ready()
            split = RoutePolicyValueNet(cfg, role, seed=7).to(device).eval()
            reference_state = reference.state_dict()
            split.load_state_dict({n: reference_state[n] for n in split.state_dict()})
            split.infer_ready()
            ragged = subset(r, role)
            for fast in (False, True):
                reference.fast = split.fast = fast
                batch = collate_ragged(ragged, attend=attend)
                raw = batch.to(device)
                if fast:
                    raw.update({k: torch.from_numpy(v).to(device) if isinstance(v, np.ndarray) else v
                                for k, v in packed_meta(batch.core_idx, batch.core_mask).items()})
                args = inputs(ragged, role, device=device, attend=attend, fast=fast)
                with torch.no_grad():
                    expected = reference.forward_infer(raw)
                    observed = split.forward_infer(*args)
                    expected_all = reference.forward_all(raw)
                    observed_all = split.forward_all(*args)
                checks = list(zip(expected, observed)) + list(zip(expected_all[:2], observed_all[:2]))
                checks += [(expected_all[3][k], v) for k, v in observed_all[2].items()]
                for a, b in checks:
                    finite = torch.isfinite(a)
                    diff = (a[finite] - b[finite]).abs().max().item()
                    max_diff = max(max_diff, diff)
                    assert torch.equal(torch.isfinite(a), torch.isfinite(b))
                    if tolerance == 0:
                        assert torch.equal(a, b), (role, attend, fast, diff)
                    else:
                        torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance)
                    comparisons += 1
    print(json.dumps({"ad_equivalence_device": device, "max_abs_diff": max_diff,
                      "tolerance": tolerance, "comparisons": comparisons}))


def private_variant(raw, variant):
    """Change hidden features and insertion positions while preserving public references."""
    observations = []
    for i in range(len(raw)):
        sl = slice(*raw.tok_off[i:i + 2])
        cs = slice(*raw.cand_off[i:i + 2])
        ti, tf, tp = raw.tok_ints[sl].copy(), raw.tok_feats[sl].copy(), raw.tok_priv[sl].copy()
        ci = raw.cand_ints[cs].copy()
        public = ~np.isin(ti[:, 0], [17, 20])
        old_to_real = np.cumsum(public) - 1
        ti = ti[public]
        tf, tp = tf[public], tp[public]
        owners = ti[:, 3]
        assert public[owners[owners >= 0]].all()
        owners[owners >= 0] = old_to_real[owners[owners >= 0]]
        refs = ci[:, 1:3]
        assert public[refs[refs >= 0]].all()
        refs[refs >= 0] = old_to_real[refs[refs >= 0]]
        glob = ti[:, 0] == TokenKind.GLOBAL
        draw = (ti[:, 0] == TokenKind.CARD) & (ti[:, 2] == Zone.DRAW)
        move = ti[:, 0] == TokenKind.MOVE
        tp[glob] = [17, 34] if variant == 0 else [58, 81]
        tp[draw, 0] = np.linspace(0, 1, int(draw.sum()))[::1 if variant == 0 else -1]
        tp[move] = (variant, variant)
        hidden = np.array([[17, 41, Zone.NONE, -1, 0], [20, 43, Zone.NONE, -1, 0],
                           [17, 47, Zone.NONE, -1, 0]], dtype=np.int32)
        if variant:
            hidden = hidden[::-1].copy()
            hidden[:, 1] += 15
            ti[:, 3] += (ti[:, 3] >= 0) * len(hidden)
            refs[refs >= 0] += len(hidden)
        else:
            hidden = hidden[:2]
        hf = np.zeros((len(hidden), tf.shape[1]), dtype=tf.dtype)
        hf[:, :4] = (variant, 2 + variant, 3 + variant, variant)
        hp = np.zeros((len(hidden), 2), dtype=tp.dtype)
        ti, tf, tp = (np.concatenate(parts) if variant == 0 else np.concatenate(parts[::-1])
                      for parts in ((ti, hidden), (tf, hf), (tp, hp)))
        head = raw.header[i].copy()
        head[2] = len(ti)
        observations.append(Obs(head, ti, tf, tp, ci, raw.cand_feats[cs]))
    return Ragged.from_obs(observations, raw.modes())


def isolation(r, device):
    prior_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    tests = 0
    try:
        for role in Role:
            raw = subset(r, role).select(np.arange(6))
            earlier, later = (private_variant(raw, i) for i in (0, 1))
            cfg = ironclad_model(True, oracle=True)
            bad = later.cand_ints.copy()
            bad[0, 1] = 0  # second variant places a private token first
            raises(lambda: collate_role(replace(later, cand_ints=bad), role, attend=True))
            for recycle in ((False, True) if role is Role.C else (False,)):
                model = RoutePolicyValueNet(replace(cfg, recycle=recycle), role, seed=55).to(device).eval()
                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        if name.startswith(("priv_", "fut_", "orc_", "rcy_")):
                            parameter.normal_(std=0.025)
                    model.hl_beta.fill_(0.25)
                for fast in (False, True):
                    model.fast = fast
                    a, b = [inputs(data, role, device=device, attend=True, fast=fast)
                            for data in (earlier, later)]
                    # The second variant inserts private records before every
                    # public record, moving the owner and candidate indices.
                    assert a[0].keys() == b[0].keys()
                    for key, first in a[0].items():
                        second = b[0][key]
                        if isinstance(first, torch.Tensor):
                            assert torch.equal(first, second), key
                        elif key == "groups":
                            assert len(first) == len(second)
                            for (idx_a, width_a), (idx_b, width_b) in zip(first, second):
                                assert width_a == width_b and torch.equal(idx_a, idx_b)
                        else:
                            assert first == second, key
                    b = b[0], replace(b[1], **{f.name: getattr(b[1], f.name).requires_grad_(True)
                                               for f in fields(CriticExtras)
                                               if getattr(b[1], f.name).is_floating_point()})
                    private = tuple(getattr(b[1], f.name) for f in fields(CriticExtras)
                                    if getattr(b[1], f.name).is_floating_point())
                    for forward in (model.forward_all, model.forward_infer):
                        old_logits, old_value = forward(*a)[:2]
                        logits, value = forward(*b)[:2]
                        assert torch.equal(old_logits, logits), (role, recycle, fast)
                        assert torch.any(old_value != value)
                        grads = torch.autograd.grad(logits[torch.isfinite(logits)].sum(),
                                                    private, allow_unused=True)
                        assert all(g is None for g in grads)
                        tests += 1
    finally:
        torch.use_deterministic_algorithms(prior_deterministic)
    print(json.dumps({"privileged_isolation_device": device, "forward_cases": tests}))


def gradient_check(r):
    device = "cuda"
    model = RoutePolicyValueNet(ironclad_model(), Role.C, seed=27).to(device)
    model.fast = True
    batch = inputs(subset(r, Role.C), Role.C, device=device, fast=True)
    # Some parameters have no fuel with the available roles/kinds, or are
    # behind deliberately zero-initialized projections. Establish eligibility
    # from the identical real-batch fp32 backward before entering autocast.
    losses(*model.forward_all(*batch)).backward()
    nonfinite = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not nonfinite, nonfinite
    expected = {n for n, p in model.named_parameters()
                if p.grad is not None and torch.count_nonzero(p.grad)}
    required = {"encoder.layers.0.linear1.weight", "encoder.layers.5.linear2.weight",
                "cand_mlp.0.weight", "cand_mlp.2.weight", "fh_pred.0.weight",
                "fh_pred.2.weight", "fh_res.2.weight", "rcy_c.weight"}
    assert required <= expected, sorted(required - expected)
    print(json.dumps({"fp32_expected": sorted(expected),
                      "fp32_excluded": sorted(set(dict(model.named_parameters())) - expected)}))
    model.zero_grad(set_to_none=True)
    opt = build_optimizers(model, RunConfig().combat)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if n in expected}
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
        logits, value, extra = model.forward_all(*batch)
    losses(logits, value, extra).backward()
    invalid = [n for n, p in model.named_parameters() if n in expected
               and (p.grad is None or not torch.isfinite(p.grad).all() or not torch.count_nonzero(p.grad))]
    assert not invalid, invalid
    step_optim(opt, device)
    unchanged = [n for n, p in model.named_parameters() if n in expected and torch.equal(before[n], p)]
    assert not unchanged, unchanged
    print(json.dumps({"bf16_gradient_expected": len(expected), "without_gradient": invalid,
                      "unchanged_after_step": unchanged}))


def performance(r):
    device = "cuda"
    print(json.dumps({"cuda_device": torch.cuda.get_device_name(), "torch": torch.__version__}))
    for role in Role:
        cfg = ironclad_model()
        split = RoutePolicyValueNet(cfg, role, seed=7).to(device)
        split.fast = True
        subset_rows = subset(r, role)
        n = RunConfig().network(role).minibatch
        batch = inputs(subset_rows.select(np.arange(n) % len(subset_rows)), role, device=device, fast=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            logits, value, extra = split.forward_all(*batch)
        loss = value.float().square().mean() + logits[torch.isfinite(logits)].float().square().mean()
        loss = loss + sum(extra[k].float().square().mean() for k in ("hl_logits", "aux", "fh") if k in extra)
        loss.backward()
        torch.cuda.synchronize()
        print(json.dumps({"role": role.name, "minibatch": n, "peak_bytes": torch.cuda.max_memory_allocated(),
                          "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                          "resident_before_bytes": before,
                          "parameters": split.parameter_manifest()["kept_count"]}))
        del batch, logits, loss, value, extra
        split.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        split.fast = False  # actor uses padded eager path
        split.eval().infer_ready()
        reference = PolicyValueNet(cfg).to(device).eval().infer_ready()
        for n in (1, 4, 8, 16):
            ragged = subset_rows.select(np.arange(n) % len(subset_rows))
            split_inputs = inputs(ragged, role, device=device)
            baseline_inputs = collate_ragged(ragged, attend=False).to(device)
            times = {}
            for name, fn in (("route", lambda: split.forward_infer(*split_inputs)),
                             ("ad", lambda: reference.forward_infer(baseline_inputs))):
                with torch.no_grad():
                    for _ in range(6):
                        fn()
                    elapsed = []
                    for _ in range(20):
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record()
                        fn()
                        end.record()
                        end.synchronize()
                        elapsed.append(start.elapsed_time(end))
                times[name] = median(elapsed)
            print(json.dumps({"inference_role": role.name, "actor_batch": n, "median_ms": times}))
        del reference, split, baseline_inputs, split_inputs
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=("cpu", "cuda", "grad", "perf"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(51)
    r = frames()
    if args.suite == "cpu":
        routing_and_config(r)
        manifest_and_independence(r)
        check_equivalence(r, "cpu")
        isolation(r, "cpu")
    elif args.suite == "cuda":
        check_equivalence(r, "cuda")
        isolation(r, "cuda")
    elif args.suite == "grad":
        gradient_check(r)
    elif args.suite == "perf":
        performance(r)
