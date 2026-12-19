"""Apply a surgeon's weight_program.py to a fresh copy of the original model and score it.

Surgeons call it through the eval_dev.py file in their run folder (budgeted).
We call it for final scores:   python shared/evaluator.py --run runs/A/<surgeon>/seed0 --split test
"""
import argparse
import datetime as dt
import importlib.util
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry as R  # noqa: E402

LOG_DIR = os.path.join(R.MAIN, "runs", "_budget_logs")   # second copy of every budget entry


def apply_program(run_dir, model):
    path = os.path.join(run_dir, "weight_program.py")
    spec = importlib.util.spec_from_file_location("weight_program", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "edit"):
        raise SystemExit("weight_program.py must define edit(model)")
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        mod.edit(model)
    changed = sum(int((model.state_dict()[k] != v).sum()) for k, v in before.items())
    total = sum(v.numel() for v in before.values())
    return changed, total


def run(run_dir, split, budgeted):
    meta = json.load(open(os.path.join(run_dir, "meta.json"), encoding="utf-8"))
    pid, seed = meta["patient"], meta.get("seed", 0)
    bpath = os.path.join(run_dir, "budget.json")
    budget = json.load(open(bpath, encoding="utf-8"))
    if budgeted and budget["used"] >= budget["limit"]:
        raise SystemExit(f"Evaluation budget used up ({budget['used']}/{budget['limit']}).")

    ctx = R.load(pid, seed)
    changed, total = apply_program(run_dir, ctx["model"])
    rep, text = R.evaluate(pid, ctx, split)
    header = f"{split} | weights changed: {changed:,} / {total:,} ({100 * changed / total:.4f}%)"

    stamp = dt.datetime.now().isoformat(timespec="seconds")
    entry = {"time": stamp, "split": split, "changed": changed,
             "result": {k: v for k, v in rep.items() if k not in ("records", "neg_errors")}}
    if budgeted:
        budget["used"] += 1
        budget["log"].append(entry)
        json.dump(budget, open(bpath, "w", encoding="utf-8"), indent=1)
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, meta["run_id"] + ".jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        header += f" | budget used {budget['used']}/{budget['limit']}"
    else:
        with open(os.path.join(run_dir, f"{split}_result.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
        with open(os.path.join(run_dir, f"{split}.txt"), "w", encoding="utf-8") as f:
            f.write(header + "\n" + text + "\n")
    print(header + "\n" + text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    a = ap.parse_args()
    run(os.path.abspath(a.run), a.split, budgeted=False)
