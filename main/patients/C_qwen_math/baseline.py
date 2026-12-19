"""Baseline of patient C on the dev and test splits (slow: about 30 min dev + 90 min test).

    cd main
    python patients/C_qwen_math/baseline.py                 # dev and test
    python patients/C_qwen_math/baseline.py --splits dev    # only dev

Writes original/baseline.txt and original/baseline_<split>.json (per problem: tokens, answer, correct,
and the last 1500 characters of the reasoning, to see the loops).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "shared"))
import patient as P  # noqa: E402
import registry as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    a = ap.parse_args()
    cfg = R.CONFIG["C"]
    tok, model = P.load_model()
    sp = P.load_splits()
    texts = [f"Patient C: {P.MODEL_ID}, greedy, thinking on, max {cfg['max_new_tokens']} new tokens"]
    for split in a.splits:
        print(f"\n== {split} ({len(sp[split])} problems) ==")
        recs = P.generate(tok, model, sp[split], max_new_tokens=cfg["max_new_tokens"], batch=cfg["batch"])
        for r in recs:
            r["tail"] = r.pop("text")[-1500:]
        json.dump(recs, open(os.path.join(P.ORIG_DIR, f"baseline_{split}.json"), "w", encoding="utf-8"), indent=1)
        texts.append(P.format_report(P.report(recs), split))
        print(texts[-1])
    with open(os.path.join(P.ORIG_DIR, "baseline.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(texts) + "\n")


if __name__ == "__main__":
    main()
