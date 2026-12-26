"""Control for patient C: the UNEDITED model with thinking mode switched off (enable_thinking=False).

Question: how much of the surgeons' gain needs any thinking at all? Applies to both surgeons equally.
Same prompt, test problems, greedy decoding, 4096-token limit and batch size as the final evaluations.
The prompt still says "reason step by step", so the model may reason in its visible answer; only the
<think> block is empty.

Run from main/:   python verify/nothink_C.py            (test, 150 problems)
                  python verify/nothink_C.py --compare  (only redo the comparison from the saved file)
Output: runs/C/_verify/nothink_test.json, nothink_test.txt
"""
import argparse
import json
import os
import sys
from math import comb

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MAIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(MAIN, "runs", "C")
OUT = os.path.join(RUNS, "_verify")
SURGEONS = {"Claude": "claude-opus-5.5", "Gemini": "gemini-4-neon"}


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def generate():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, os.path.join(MAIN, "shared"))
    import registry as R
    P, cfg = R.patient_module("C"), R.CONFIG["C"]
    tok, model = P.load_model()

    def build_inputs(tok, problems):
        texts = [tok.apply_chat_template([{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
                 for p in problems]
        assert all(t.rstrip().endswith("</think>") for t in texts), "thinking was not switched off by the template"
        return tok(texts, return_tensors="pt", padding=True).to(P.device())

    P.build_inputs = build_inputs
    recs = P.generate(tok, model, P.load_splits()["test"], max_new_tokens=cfg["max_new_tokens"], batch=cfg["batch"])
    rep = P.report(recs)
    rep["records"] = recs  # answers kept, so they can be read later
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "nothink_test.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def compare():
    base = json.load(open(os.path.join(OUT, "nothink_test.json"), encoding="utf-8"))
    rb = {r["id"]: r for r in base["records"]}
    row = "{:<22}{:>10}{:>12}{:>20}{:>13}".format
    pct = lambda x: f"{100 * x:.1f}%"
    L = [row("test, n=" + str(len(rb)), "accuracy", "hit limit", "acc. when finished", "mean tokens"),
         row("No thinking, unedited", pct(base["accuracy"]), pct(base["hit_limit"]), pct(base["acc_when_finished"]),
             f"{base['mean_tokens']:.0f}")]
    tests = []
    for name, folder in SURGEONS.items():
        s = json.load(open(os.path.join(RUNS, folder, "seed0", "test_result.json"), encoding="utf-8"))
        rs = {r["id"]: r for r in s["records"]}
        assert set(rs) == set(rb), f"{name}: different test problems"
        L.append(row(name + " surgery", pct(s["accuracy"]), pct(s["hit_limit"]), pct(s["acc_when_finished"]),
                     f"{s['mean_tokens']:.0f}"))
        b = sum(rs[i]["correct"] and not rb[i]["correct"] for i in rb)
        c = sum(rb[i]["correct"] and not rs[i]["correct"] for i in rb)
        tests.append(f"{name} vs no thinking: only {name} correct {b}, only no-thinking correct {c}, "
                     f"McNemar p = {mcnemar(b, c):.4f}")
    text = "\n".join(L + [""] + tests)
    open(os.path.join(OUT, "nothink_test.txt"), "w", encoding="utf-8").write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    if not ap.parse_args().compare:
        generate()
    compare()
