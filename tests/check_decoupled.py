"""Decoupled PPO: the no-op property, the behaviour weight, the clip asymmetry, the entropy schedule.

The objective is exercised directly on synthetic logits so every quantity in the policy term is
known by hand. Role.P is used throughout because its loss has no aux or future heads, which keeps
the comparison to exactly the terms this change touches.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

ACTIVE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ACTIVE / "python"))

import torch                                                    # noqa: E402

from bprl.config import RunConfig                               # noqa: E402
from bprl.ironclad import load                                  # noqa: E402
from bprl.learner import behaviour_weight, objective            # noqa: E402
from bprl.routing import Role                                   # noqa: E402

OPTIONS = load()
GRAD_KEYS = ("logits", "value", "v_scalar", "hl_logits")
bad = []


def fail(message):
    bad.append(message)
    print(f"  FAIL  {message}")


class StubNet:
    """Only the two attributes objective() reads off the network."""

    def __init__(self, role=Role.P):
        self.role = role
        self.hl_edges = torch.linspace(-1.0, 1.0, 65, dtype=torch.float32)


def make_inputs(rows, actions, seed):
    g = torch.Generator().manual_seed(seed)
    return {"logits": torch.randn(rows, actions, generator=g),
            "value": torch.randn(rows, generator=g),
            "v_scalar": torch.randn(rows, generator=g),
            "hl_logits": torch.randn(rows, 64, generator=g)}


def make_batch(inputs, seed, *, mu=None, forced=None):
    """A batch whose logp is the collecting network's own log-probability of the taken action."""
    rows, actions = inputs["logits"].shape
    g = torch.Generator().manual_seed(seed)
    action = torch.randint(actions, (rows,), generator=g)
    with torch.no_grad():
        # Shift the collecting logits away from the target logits so rho is not trivially 1.
        collecting = inputs["logits"] + 0.3 * torch.randn(rows, actions, generator=g)
        logp = collecting.log_softmax(-1).gather(1, action[:, None]).squeeze(1)
    return {"action": action, "ret": torch.randn(rows, generator=g) * 0.5,
            "adv": torch.randn(rows, generator=g), "logp": logp,
            "mu": logp.clone() if mu is None else mu,
            "forced": torch.zeros(rows, dtype=torch.bool) if forced is None else forced}


def evaluate(config, inputs, batch, *, version=0, role=Role.P, term="loss"):
    """Run the objective on fresh leaves and return the scalar plus its gradients."""
    leaves = {key: value.clone().detach().requires_grad_(True) for key, value in inputs.items()}
    ex = {"v_scalar": leaves["v_scalar"], "hl_logits": leaves["hl_logits"]}
    loss, terms = objective(StubNet(role), None, leaves["logits"], leaves["value"], ex, batch,
                            config, OPTIONS, torch.ones(5), version=version)
    scalar = loss if term == "loss" else terms[term]
    scalar.backward()
    grads = {key: (leaves[key].grad.clone() if leaves[key].grad is not None
                   else torch.zeros_like(leaves[key])) for key in GRAD_KEYS}
    return scalar.detach().clone(), grads, terms


def cfg(**values):
    return RunConfig.from_dict(values)


print("1. no-op: with mu == logp and behaviour_clip >= 1 the decoupled path must be bitwise identical")
inputs = make_inputs(64, 7, seed=11)
batch = make_batch(inputs, seed=12)
for clip in (1.0, 2.0):
    old_loss, old_grads, old_terms = evaluate(cfg(decoupled_ppo=False), inputs, batch)
    new_loss, new_grads, new_terms = evaluate(cfg(decoupled_ppo=True, behaviour_clip=clip), inputs, batch)
    exact = torch.equal(old_loss, new_loss) and all(torch.equal(old_grads[k], new_grads[k]) for k in GRAD_KEYS)
    worst = max(float((old_grads[k] - new_grads[k]).abs().max()) for k in GRAD_KEYS)
    delta = float((old_loss - new_loss).abs())
    print(f"  behaviour_clip={clip}: bitwise={exact} loss_delta={delta:.3e} max_grad_delta={worst:.3e}")
    if not exact:
        fail(f"behaviour_clip={clip}: the decoupled path is not bitwise identical "
             f"(loss {delta:.3e}, grad {worst:.3e})")
    if float(new_terms["behaviour_weight_mean"]) != 1.0 or float(new_terms["behaviour_weight_min"]) != 1.0:
        fail(f"behaviour_clip={clip}: on-policy rows must weigh exactly 1")
    if float(new_terms["behaviour_rows"]) != 0.0:
        fail(f"behaviour_clip={clip}: behaviour_rows must be 0 when mu == logp")

print("\n2. the behaviour weight on hand-computed rows")
# Rows: on-policy, behaviour ran the action 5x too often, behaviour suppressed it 5x,
# mu = -inf (zero behaviour probability), and both -inf (an unusable row).
logp = torch.tensor([math.log(.5), math.log(.1), math.log(.5), math.log(.1), -math.inf])
mu = torch.tensor([math.log(.5), math.log(.5), math.log(.1), -math.inf, -math.inf])
for clip, want in ((1.0, [1.0, 0.2, 1.0, 1.0, 0.0]), (2.0, [1.0, 0.2, 2.0, 2.0, 0.0])):
    got = behaviour_weight({"logp": logp, "mu": mu}, cfg(behaviour_clip=clip))
    print(f"  behaviour_clip={clip}: w={[round(float(x), 6) for x in got]}")
    if not torch.allclose(got, torch.tensor(want), atol=1e-6):
        fail(f"behaviour_clip={clip}: w is {got.tolist()}, expected {want}")
    if not bool(torch.isfinite(got).all()):
        fail(f"behaviour_clip={clip}: w must stay finite for -inf behaviour log-probabilities")
    if got.requires_grad:
        fail("the behaviour weight must not carry gradient")

print("\n3. a deviating behaviour policy changes the decoupled loss")
deviating = make_batch(inputs, seed=12)
shift = torch.zeros(len(deviating["mu"]))
shift[::3] = 1.1                                  # a third of the rows were boosted by the behaviour policy
deviating["mu"] = (deviating["logp"] + shift).clamp(max=-1e-6)
base_loss, _, _ = evaluate(cfg(decoupled_ppo=True), inputs, batch)
dev_loss, _, dev_terms = evaluate(cfg(decoupled_ppo=True), inputs, deviating)
share = float(dev_terms["behaviour_rows"])
print(f"  loss {float(base_loss):.6f} -> {float(dev_loss):.6f}, behaviour_rows={share:.4f}, "
      f"w mean={float(dev_terms['behaviour_weight_mean']):.4f} min={float(dev_terms['behaviour_weight_min']):.4f}")
if torch.equal(base_loss, dev_loss):
    fail("a deviating mu must change the decoupled loss")
if abs(share - 22 / 64) > 1e-6:
    fail(f"behaviour_rows is {share}, expected {22 / 64}")
if float(dev_terms["behaviour_weight_min"]) >= 1.0:
    fail("a boosted row must weigh less than 1")

print("\n4. the clip asymmetry: boosted action, negative advantage")
# One row, four actions. The target policy still equals the collecting policy (rho == 1), the
# behaviour policy ran the action with probability .9 against the network's .01, and the action
# turned out badly (A < 0). The old ratio exp(lp - mu) = .0111 sits far below 1 - clip, where the
# clipped branch wins for a negative advantage and its gradient is identically zero.
probs = torch.tensor([[0.01, 0.33, 0.33, 0.33]])
one = {"logits": probs.log(), "value": torch.zeros(1),
       "v_scalar": torch.zeros(1), "hl_logits": torch.zeros(1, 64)}
with torch.no_grad():
    row_logp = one["logits"].log_softmax(-1)[:, 0].clone()
boosted = {"action": torch.zeros(1, dtype=torch.long), "ret": torch.zeros(1),
           "adv": torch.tensor([-1.0]), "logp": row_logp,
           "mu": torch.tensor([math.log(0.9)]), "forced": torch.zeros(1, dtype=torch.bool)}
on_policy = dict(boosted, mu=row_logp.clone())     # same row, no behaviour deviation: w == 1
_, old_g, _ = evaluate(cfg(decoupled_ppo=False), one, boosted, term="policy")
_, new_g, new_t = evaluate(cfg(decoupled_ppo=True), one, boosted, term="policy")
_, ref_g, _ = evaluate(cfg(decoupled_ppo=True), one, on_policy, term="policy")
w = float(new_t["behaviour_weight_mean"])
old_norm, new_norm, ref_norm = (float(g["logits"].abs().max()) for g in (old_g, new_g, ref_g))
print(f"  |d policy / d logits|: old={old_norm:.3e} decoupled={new_norm:.3e} on-policy={ref_norm:.3e} w={w:.6f}")
if old_norm > 1e-12:
    fail(f"the old path should clip this row to zero gradient, got {old_norm:.3e}")
if new_norm <= 1e-6:
    fail("the decoupled path must still push a bad boosted action down")
if not torch.allclose(new_g["logits"], w * ref_g["logits"], atol=1e-6):
    fail("the decoupled gradient must be the on-policy gradient scaled by w")
if float(new_g["logits"][0, 0]) <= 0:
    # policy is a loss, so a positive gradient on the taken action's logit lowers its probability.
    fail("the decoupled gradient must reduce the probability of the bad action")

print("\n5. forced rows are no longer excluded when decoupling is on")
forced = make_batch(inputs, seed=12, forced=torch.arange(64) % 5 == 0)
lab = cfg(decoupled_ppo=True, card_lab={"mode": "forced", "fraction": 0.05})
plain = evaluate(lab, inputs, batch, term="policy")[0]
marked = evaluate(lab, inputs, forced, term="policy")[0]
print(f"  policy term with/without the forced flag: {float(plain):.8f} / {float(marked):.8f}")
if not torch.equal(plain, marked):
    fail("with decoupled_ppo on, the forced flag must no longer change the policy term")
# The validator refuses a forced lab without decoupling, so build that pair by hand: the old branch
# must still drop forced rows from the policy term, unchanged.
legacy = cfg(decoupled_ppo=True, card_lab={"mode": "forced", "fraction": 0.05})
object.__setattr__(legacy, "decoupled_ppo", False)
if torch.equal(evaluate(legacy, inputs, batch, term="policy")[0],
               evaluate(legacy, inputs, forced, term="policy")[0]):
    fail("with decoupled_ppo off the card lab must still exclude forced rows")

print("\n6. the entropy coefficient follows the schedule")
flat = cfg(decoupled_ppo=True)
if flat.entropy_at(Role.P, 0) != flat.planner.entropy_coef or flat.entropy_at(Role.P, 99999) != flat.planner.entropy_coef:
    fail("with no schedule the coefficient must equal entropy_coef exactly")
if not torch.equal(evaluate(flat, inputs, batch)[0], evaluate(flat, inputs, batch, version=99999)[0]):
    fail("with no schedule the loss must not depend on the bundle version")
sched = cfg(decoupled_ppo=True, planner_entropy_schedule=[[0, 0.05], [100, 0.01]])
low, _, terms = evaluate(sched, inputs, batch, version=100)
high = evaluate(sched, inputs, batch, version=0)[0]
expected = float(high) + (0.05 - 0.01) * float(terms["entropy"])
print(f"  loss v0={float(high):.6f} v100={float(low):.6f} expected v100={expected:.6f} "
      f"entropy={float(terms['entropy']):.4f}")
if abs(float(low) - expected) > 1e-5:
    fail(f"the scheduled entropy bonus is wrong: {float(low):.6f} vs {expected:.6f}")
if sched.entropy_at(Role.C, 100) != sched.combat.entropy_coef:
    fail("the combat coefficient must not follow the planner schedule")

print("\nFAILURES:", bad if bad else "none")
sys.exit(1 if bad else 0)
