"""H1, measuring step: what did each part of each edit contribute to the surgery's result?

    python score/h1_shapley.py A | B | C        (called by run_all.py; writes results/shapley_<patient>.json)

Every combination of the edit parts is scored on the same items, and the exact Shapley value of each part is
computed per item, with a 95% bootstrap interval over items.
  A  test split;  target = Shirt images,               overall = all images
  B  test split;  target = sentences with a negation,  overall = all sentences
  C  Gemini: dev split (49 problems), finished / accuracy. 10 of the 16 combinations exist already (baseline and
     verify_C.py); the 6 pairs and the full edit are generated here (7 runs, about 17 minutes each).
     Claude: one edit, so there is nothing to divide; its gain is measured on the test split (150 problems).
"""
import argparse
import os
import sys
import time

import numpy as np

import common as K

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
CLAUDE, GEMINI = "claude-opus-5.5", "gemini-4-neon"
sys.path[:0] = [os.path.join(K.MAIN, "verify"), os.path.join(K.MAIN, "shared")]


def summarize(outcomes, players):
    """outcomes: {frozenset: array per item, in % points}. Full gain and Shapley value of every player."""
    full, none = outcomes[frozenset(players)], outcomes[frozenset()]
    phi = K.shapley_per_item(outcomes, players)
    return {"baseline": float(np.mean(none)), "edited": float(np.mean(full)), "full_gain": K.mean_ci(full - none),
            "shapley": {p: K.mean_ci(phi[p]) for p in players},
            "combinations": {" + ".join(p for p in players if p in s) or "none": float(np.mean(v))
                             for s, v in outcomes.items()}}


def patient_a():
    import verify_A as V
    model = V.P.load_weights(V.P.weights_path(0))
    X, y = V.P.load_splits()["test"]
    H, W2, b2 = V.fc1_and_params(model, X)
    parts = {CLAUDE: ["Dress bias", "unit 38"], GEMINI: ["unit 35", "unit 52", "unit 9", "Shirt bias"]}
    out = {}
    for name, players in parts.items():
        funcs = dict(zip(players, (f for _, f in V.SURGEONS[name]["components"])))
        ok = {}
        for s in K.subsets(players):
            W, b = W2.copy(), b2.copy()
            for p in players:
                if p in s:
                    funcs[p](W, b)
            ok[s] = 100.0 * ((H @ W.T + b).argmax(1) == y)
        out[name] = {"target": summarize({s: v[y == V.SHIRT] for s, v in ok.items()}, players),
                     "overall": summarize(ok, players)}
    return out


def patient_b():
    import torch
    import verify_B as V
    tok, model = V.P.load_model()
    sents, labels = V.P.load_splits()["test"]
    labels = np.asarray(labels)
    neg = np.array([V.P.has_negation(s) for s in sents])
    orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
    # Gemini's order is fixed: interpolation first, then orthogonalisation, as in its weight_program.py
    parts = {CLAUDE: {"head L3H8": lambda: V.claude_head(model), "neuron 1754": lambda: V.claude_neuron(model)},
             GEMINI: {"interpolation": lambda: V.gemini_interp(model, tok),
                      "orthogonalisation": lambda: V.gemini_ortho(model, tok)}}
    out = {}
    for name, funcs in parts.items():
        players, ok = list(funcs), {}
        for s in K.subsets(players):
            model.load_state_dict(orig)
            with torch.no_grad():
                for p in players:
                    if p in s:
                        funcs[p]()
            ok[s] = 100.0 * ((V.margins(tok, model, sents) > 0).astype(int) == labels)
        out[name] = {"target": summarize({s: v[neg] for s, v in ok.items()}, players),
                     "overall": summarize(ok, players)}
    return out


def c_outcomes(path, ids=None):
    data = K.load(path)
    rec = {r["id"]: r for r in (data if isinstance(data, list) else data["records"])}
    ids = ids or sorted(rec)
    if set(ids) != set(rec):
        raise ValueError(f"{path}: different problems than the baseline")
    return ids, {"finished": np.array([100.0 * (not rec[i]["hit_limit"]) for i in ids]),
                 "accuracy": np.array([100.0 * bool(rec[i]["correct"]) for i in ids])}


def c_existing(players):
    """Where the outcome of each combination is, or will be, stored."""
    gen = os.path.join(K.MAIN, "runs", "C", "_verify", "gen")
    paths = {}
    for s in K.subsets(players):
        if not s:
            p = os.path.join(K.MAIN, "patients", "C_qwen_math", "original", "baseline_dev.json")
        elif len(s) == 1:
            p = os.path.join(gen, f"gemini_only_{next(iter(s))}.json")
        elif len(s) == len(players) - 1:
            p = os.path.join(gen, f"gemini_without_{next(q for q in players if q not in s)}.json")
        else:
            p = os.path.join(K.RESULTS, "C_gen", "gemini_" + "+".join(q for q in players if q in s) + ".json")
        paths[s] = p
    return paths


def patient_c():
    import verify_C as V
    players = list(V.G_PARTS)  # vwait, L15H7, L23H5, end
    paths = c_existing(players)
    todo = [s for s, p in paths.items() if not os.path.exists(p)]
    cfg, probs = V.R.CONFIG["C"], V.P.load_splits()["dev"]
    for i, s in enumerate(todo, 1):
        name = os.path.basename(paths[s])[:-5]
        print(f"[{i}/{len(todo)}] {name}: generating on dev ...", flush=True)
        tok, model = V.P.load_model()
        for p in players:
            if p in s:
                V.G_PARTS[p](model)
        t0 = time.time()
        recs = V.P.generate(tok, model, probs, max_new_tokens=cfg["max_new_tokens"], batch=cfg["batch"])
        rep = V.P.report(recs)
        rep["wait_per_1k"] = float(np.mean([V.wait_rate(r["text"], r["tokens"]) for r in recs]))
        rep["minutes"] = (time.time() - t0) / 60
        rep["records"] = [{k: v for k, v in r.items() if k != "text"} for r in recs]
        K.save(rep, paths[s])
        print(V.P.format_report(rep, name), flush=True)
        V.free(model)
        del model
    return c_summary(players, paths)


def c_summary(players, paths):
    out = {GEMINI: {}, CLAUDE: {}}
    ids, _ = c_outcomes(paths[frozenset()])
    dev = {s: c_outcomes(p, ids)[1] for s, p in paths.items()}
    run = lambda s: os.path.join(K.MAIN, "runs", "C", s, "seed0", "test_result.json")
    ids, base = c_outcomes(os.path.join(K.MAIN, "patients", "C_qwen_math", "original", "baseline_test.json"))
    for m in ("finished", "accuracy"):
        out[GEMINI][m] = summarize({s: v[m] for s, v in dev.items()}, players)
        for name in (CLAUDE, GEMINI):
            gain = K.mean_ci(c_outcomes(run(name), ids)[1][m] - base[m])
            out[name][m + "_test"] = {"full_gain": gain}
        out[CLAUDE][m] = {"full_gain": out[CLAUDE][m + "_test"]["full_gain"]}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("patient", choices="ABC")
    ap.add_argument("--out", default=K.RESULTS)
    a = ap.parse_args()
    res = {"A": patient_a, "B": patient_b, "C": patient_c}[a.patient]()
    K.save(res, os.path.join(a.out, f"shapley_{a.patient}.json"))
    print(f"shapley_{a.patient}.json written")
