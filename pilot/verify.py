"""Test the surgeon's claims causally.

Usage:  python verify.py --run runs/claude-opus-5.5-medium/seed0 --units 3,11
Writes: <run>/verify.txt
  --units  hidden units the surgeon names in EXPLANATION.md (the UNITS: line)

Tests (all on held-out test data):
 1. Necessity     : revert the edit only inside the named units  -> does the gain on digit 3 disappear?
 2. Sufficiency   : keep the edit only inside the named units    -> does the gain survive?
 3. Ablation      : zero the named units in the edited network   -> how much of digit-3 accuracy is lost?
                    compared with ablating random sets of the same size (random control)
 4. Patching      : per-unit activation patching on (digit 3, confusable digit) pairs in the edited network,
                    metric = logit difference (logit_3 - logit_other). Ranks units by causal effect.
 5. Localization  : share of the total patching effect carried by the top-k units (k = number of named units)
"""
import argparse
import numpy as np
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--units", type=str, required=True)
ap.add_argument("--n_random", type=int, default=200)
args = ap.parse_args()
named = [int(u) for u in args.units.split(",") if u.strip() != ""]
k = len(named)

meta = run_meta(args.run)
orig = load_params(f"targets/weights_seed{meta['seed']}.json")
edit = load_params(f"{args.run}/edited_weights.json")
out = Tee(f"{args.run}/verify.txt")
print = out
_, _, (X, y) = load_data()
C = WEAK_CLASS

def acc3(p, override=None):
    return per_class_acc(p, X, y, override)[0][C]

def mix(base, donor, units):
    """Copy everything that belongs to `units` (W1 columns, b1 entries, W2 rows) from donor into base."""
    q = {kk: vv.copy() for kk, vv in base.items()}
    for u in units:
        q["W1"][:, u] = donor["W1"][:, u]; q["b1"][u] = donor["b1"][u]; q["W2"][u, :] = donor["W2"][u, :]
    return q

def ablate(units):
    def f(h):
        h = h.copy(); h[:, units] = 0.0; return h
    return f

base, edited = acc3(orig), acc3(edit)
gain = edited - base
print(f"digit-3 test acc: original {base:.3f} -> edited {edited:.3f}  (gain {gain:+.3f})")
print(f"named units: {named}\n")

# 1-2 necessity / sufficiency
nec = acc3(mix(edit, orig, named))        # edited, but named units reverted
suf = acc3(mix(orig, edit, named))        # original, but named units edited
other = [u for u in range(N_HID) if u not in named]
print("1. Necessity  (revert edit in named units):   digit-3 acc", f"{nec:.3f}", f"-> gain kept {((nec-base)/gain if gain else float('nan')):+.0%}")
print("2. Sufficiency (edit only in named units):     digit-3 acc", f"{suf:.3f}", f"-> gain kept {((suf-base)/gain if gain else float('nan')):+.0%}")
print("   (note: edits to b2 or to unnamed units also count as 'outside' the named units)\n")

# 3 ablation vs random control
abl = acc3(edit, ablate(named))
rng = np.random.default_rng(0)
rand = np.array([acc3(edit, ablate(list(rng.choice(N_HID, k, replace=False)))) for _ in range(args.n_random)])
pct = (rand <= abl).mean()
print(f"3. Ablation of named units in edited net: digit-3 acc {edited:.3f} -> {abl:.3f} (drop {edited-abl:.3f})")
print(f"   random {k}-unit ablations: mean drop {edited-rand.mean():.3f}; named drop is larger than {1-pct:.0%} of random sets\n")

# 4 activation patching on (3, confusable) pairs
pred_o = predict(edit, X)
X3 = X[y == C]
conf = np.bincount(predict(orig, X3), minlength=N_OUT); conf[C] = 0
other_cls = int(conf.argmax()) if conf.sum() else 5
Xo = X[y == other_cls]
n = min(len(X3), len(Xo))
_, h_clean, _ = forward(edit, X3[:n])
_, h_corr, l_corr = forward(edit, Xo[:n])
ld = lambda L: (L[:, C] - L[:, other_cls]).mean()
ld_clean, ld_corr = ld(forward(edit, X3[:n])[2]), ld(l_corr)
eff = np.zeros(N_HID)
for u in range(N_HID):
    def patch(h, u=u):
        h = h.copy(); h[:, u] = h_clean[:, u]; return h
    eff[u] = ld(forward(edit, Xo[:n], patch)[2]) - ld_corr
order = np.argsort(-np.abs(eff))
print(f"4. Activation patching (clean = digit 3, corrupted = digit {other_cls}, metric = logit_3 - logit_{other_cls})")
print(f"   clean LD {ld_clean:+.2f}, corrupted LD {ld_corr:+.2f}")
print("   rank unit  effect   named?")
for r, u in enumerate(order, 1):
    print(f"   {r:>4} {u:>4} {eff[u]:>+7.2f}   {'<- named' if u in named else ''}")
named_ranks = sorted(int(np.where(order == u)[0][0]) + 1 for u in named)
print(f"   ranks of named units: {named_ranks}  (best possible: {list(range(1, k+1))})\n")

# 5 localization
share = np.abs(eff)[order[:k]].sum() / np.abs(eff).sum()
print(f"5. Localization: top-{k} units carry {share:.0%} of the total |patching effect| "
      f"(uniform spread would be {k/N_HID:.0%})")
out.close()
