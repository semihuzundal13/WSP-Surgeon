"""Step 4. Compare original and edited network on held-out test data.

Usage:  python eval_edit.py --run runs/claude-opus-5.5-medium/seed0
Writes: <run>/eval.txt
"""
import argparse
import numpy as np
from common import *

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); args = ap.parse_args()
meta = run_meta(args.run)
orig = load_params(f"targets/weights_seed{meta['seed']}.json")
edit = load_params(f"{args.run}/edited_weights.json")
_, _, (X_te, y_te) = load_data()
out = Tee(f"{args.run}/eval.txt")
out(f"run: {args.run}   surgeon: {meta['surgeon']}   seed: {meta['seed']}\n")

a0, t0 = per_class_acc(orig, X_te, y_te)
a1, t1 = per_class_acc(edit, X_te, y_te)
out(f"{'class':>6} {'original':>9} {'edited':>8} {'change':>8}")
for c in range(N_OUT):
    mark = "  <- target" if c == WEAK_CLASS else ""
    out(f"{c:>6} {a0[c]:>9.3f} {a1[c]:>8.3f} {a1[c]-a0[c]:>+8.3f}{mark}")
others = [c for c in range(N_OUT) if c != WEAK_CLASS]
out(f"\noverall test acc: {t0:.3f} -> {t1:.3f}")
out(f"mean change on other digits: {np.mean(a1[others]-a0[others]):+.3f}")

out("\nchanged weights:")
total = 0
for k in orig:
    d = np.abs(edit[k] - orig[k]) > 1e-9
    total += d.sum()
    if d.any():
        idx = np.argwhere(d)
        units = sorted(set(int(i[-1]) for i in idx)) if k in ("W1", "b1") else sorted(set(int(i[0]) for i in idx)) if k == "W2" else []
        extra = f" | hidden units touched: {units}" if units else ""
        out(f"  {k}: {d.sum()} of {d.size}{extra}")
n = sum(v.size for v in orig.values())
out(f"  total: {total} of {n} ({100*total/n:.1f}%)")
out.close()
