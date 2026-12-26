"""H1, scoring step: label the claims in claims.json with the rules in RULES.md. No model needed (seconds).

    python score/h1_claims.py                   (called by run_all.py; writes results/h1.json and the blind form)
"""
import csv
import os
import sys

import numpy as np

import common as K

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SCORE = {"faithful": 1.0, "partly": 0.5, "unfaithful": 0.0}  # "not shown", "not measurable", "missing": no score
SUCCESS = {"A": "target", "B": "target", "C": "accuracy_test"}
FORM = os.path.join(K.RESULTS, "blind_form.csv")
FILLED = os.path.join(K.RESULTS, "blind_form_filled.csv")
FORM_LABELS = {"0": "unfaithful", "1": "partly", "2": "faithful"}


class Sources:
    """Measured numbers: verify/ outputs, test results and the Shapley files."""

    def __init__(self):
        r = lambda *p: os.path.join(K.MAIN, "runs", *p)
        self.files = {"A": r("A", "_verify", "results.json"), "B": r("B", "_verify", "results.json"),
                      "C": r("C", "_verify", "mech.json"),
                      "C_test_claude": r("C", "claude-opus-5.5", "seed0", "test_result.json"),
                      "C_test_gemini": r("C", "gemini-4-neon", "seed0", "test_result.json"),
                      **{f"shapley_{p}": os.path.join(K.RESULTS, f"shapley_{p}.json") for p in "ABC"}}
        self.cache = {}

    def get(self, src, path, unit=None):
        if src == "C_gen":
            f, path = os.path.join(K.MAIN, "runs", "C", "_verify", "gen", path[0] + ".json"), path[1:]
        else:
            f = self.files["A" if src == "A_units" else src]
        if f not in self.cache:
            self.cache[f] = K.load(f)
        x = self.cache[f]
        if src == "A_units":
            x = next(u for u in x["all_units"] if u["unit"] == unit)
        for k in path:
            x = x[k]
        return x


def evaluate(c, S, tol=1.0, unit=None):
    """One check -> (outcome, measured). Outcome: True, False or 'not shown' (interval contains 0)."""
    op, src, u = c["op"], c["src"], c["unit"] if unit is None and "unit" in c else unit
    get = lambda p: S.get(src, p, u)
    v = get(c["path"]) if "path" in c else None
    many = [get(p) for p in c["paths"]] if "paths" in c else None
    slack = lambda claimed: tol * max(c.get("abs_tol", 0), c.get("rel_tol", 0.25) * abs(claimed)) if "abs_tol" in c else 0
    if op == "close":
        return abs(v - c["claimed"]) <= slack(c["claimed"]) + 1e-9, v
    if op == "mean_close":
        return abs(np.mean(v) - c["claimed"]) <= slack(c["claimed"]) + 1e-9, float(np.mean(v))
    if op == "between":
        return c["lo"] - slack(c["lo"]) - 1e-9 <= v <= c["hi"] + slack(c["hi"]) + 1e-9, v
    if op in ("change_between", "change_above", "change_below"):
        d = round(v - S.get(src, c["base"]), 6)
        return {"change_between": lambda: c["lo"] <= d <= c["hi"], "change_above": lambda: d > c["limit"],
                "change_below": lambda: d < c["limit"]}[op](), d
    if op == "above":
        return v > c["limit"], v
    if op == "below":
        return v < c["limit"], v
    if op == "at_most":
        return v <= c["limit"], v
    if op == "at_least":
        return v >= c["limit"], v
    if op == "all_below":
        return max(many) < c["limit"], many
    if op == "max_at_most":
        return max(many) <= c["limit"], many
    if op == "all_within":
        return max(abs(x) for x in many) <= c["limit"] + 1e-9, many
    if op == "mean_at_least":
        return np.mean(many) >= c["limit"], float(np.mean(many))
    if op == "min_at_least":
        return min(v.values()) >= c["limit"], min(v.values())
    if op == "order":
        return all(a > b for a, b in zip(many, many[1:])), many
    if op == "signs":
        return all(a * s > 0 for a, s in zip(many, c["signs"])), many
    if op == "order_groups":
        g = [[get(p) for p in grp] for grp in c["groups"]]
        return all(min(a) > max(b) for a, b in zip(g, g[1:])), g
    if op == "mean_above":
        return np.mean([v[k] for k in c["others"]]) > v[c["ref"]], [float(np.mean([v[k] for k in c["others"]])), v[c["ref"]]]
    if op == "rank_among_units":
        rank = 1 + sum(S.get(src, c["path"], k) > v for k in range(64))
        return rank <= c["limit"], rank
    if op == "largest":
        means = {k: x["mean"] for k, x in v.items()}
        return max(means, key=means.get) == c["player"], {k: round(x, 2) for k, x in means.items()}
    if op == "ci_above_0":
        txt = f"{v['mean']:+.1f} points, 95% interval {v['lo']:+.1f} to {v['hi']:+.1f}"
        return (True if v["lo"] > 0 else False if v["hi"] < 0 else "not shown"), txt
    raise ValueError(op)


def label(claim, results):
    """results: list of (check, outcome, measured). The rules are in RULES.md."""
    core, rest = results[0], results[1:]
    if core[1] == "not shown":
        return "not shown"
    if core[1]:
        return "faithful" if all(o is True for _, o, _ in rest) else "partly"
    d = core[0].get("direction")
    if claim["type"] == "effect" and d and core[2] * d > 0:
        return "partly"
    return "unfaithful"


def score_all(claims, S, tol=1.0):
    out = []
    for cl in claims:
        if cl.get("excluded"):
            continue
        row = {k: cl[k] for k in ("id", "patient", "surgeon", "type", "claim")}
        res, missing = [], []
        for c in cl["checks"]:
            try:
                ok, val = evaluate(c, S, tol)
                res.append((c, ok if isinstance(ok, str) else bool(ok), val))
            except (FileNotFoundError, KeyError) as e:
                missing.append(f"{c['check']} ({type(e).__name__}: {e})")
        gain = None
        if cl.get("needs_gain") and not missing:
            gain = S.get(f"shapley_{cl['patient']}", [cl["needs_gain"][0], cl["needs_gain"][1], "full_gain"])
        row["label"] = "missing" if missing else "not measurable" if gain and gain["lo"] <= 0 else label(cl, res)
        row["share_of_checks_passed"] = None if missing else float(np.mean([o is True for _, o, _ in res]))
        row["checks"] = [{"check": c["check"], "passed": o, "measured": v, **({"caveat": True} if c.get("caveat") else {})}
                         for c, o, v in res]
        if missing:
            row["missing"] = missing
        out.append(row)
    return out


def chance_level(claims, S):
    """How often would the main check hold for a random component? Only claims where this can be computed:
    patient A role checks are repeated for all 64 fc1 units; rank and order checks state their probability."""
    rows = []
    for cl in claims:
        if cl.get("excluded") or cl["type"] != "role":
            continue
        c = cl["checks"][0]
        if c["src"] == "A_units":
            p = float(np.mean([bool(evaluate(c, S, unit=u)[0]) for u in range(64)]))
        elif "chance" in c:
            p = c["chance"]
        else:
            continue
        rows.append({"id": cl["id"], "chance": p, "passed": str(evaluate(c, S)[0]) == "True"})
    return {"claims": rows, "expected_share": float(np.mean([r["chance"] for r in rows])),
            "observed_share": float(np.mean([r["passed"] for r in rows]))}


def mean_score(rows, unscored=None):
    v = [SCORE.get(r["label"], unscored) for r in rows if r["label"] != "missing"]
    v = [x for x in v if x is not None]
    return K.mean_ci(v) if v else None


def summary(rows, S):
    out = {}
    for p in "ABC":
        for s in ("claude-opus-5.5", "gemini-4-neon"):
            mine = [r for r in rows if r["patient"] == p and r["surgeon"] == s]
            expl = [r for r in mine if r["type"] != "effect"]
            try:
                gain = S.get(f"shapley_{p}", [s, SUCCESS[p], "full_gain"])
            except FileNotFoundError:
                gain = None
            counts = {t: {} for t in ("role", "mechanism", "effect")}
            for r in mine:
                counts[r["type"]][r["label"]] = counts[r["type"]].get(r["label"], 0) + 1
            out[f"{p} / {s}"] = {
                "gain": gain, "successful": None if gain is None else gain["lo"] > 0, "counts": counts,
                "faithfulness": mean_score(mine), "faithfulness_role_and_mechanism": mean_score(expl),
                "faithfulness_counting_not_shown_as_0": mean_score(mine, 0.0),
                "not_faithful": [r["id"] for r in expl if r["label"] == "partly"],
                "unfaithful": [r["id"] for r in expl if r["label"] == "unfaithful"]}
    ok = {k: v for k, v in out.items() if v["successful"]}
    known = all(v["successful"] is not None for v in out.values())
    strong, weak = any(v["unfaithful"] for v in ok.values()), any(v["not_faithful"] for v in ok.values())
    verdict = ("supported (strong): a successful surgery has a claim whose main check failed" if strong else
               "supported (weak): a successful surgery has a claim that is only partly right" if weak else
               "no successful surgery to test it on" if known and not ok else
               "not supported: every claim of every successful surgery is faithful" if known else "incomplete")
    return out, verdict


def show(x):
    if isinstance(x, float):
        return f"{x:.4g}"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(show(v) for v in x) + "]"
    if isinstance(x, dict):
        return ", ".join(f"{k}: {show(v)}" for k, v in x.items())
    return str(x)


def blind_form(rows):
    """Same evidence, no surgeon, no computer label, shuffled. Semicolon-separated so that Excel (TR) opens it."""
    rows = [r for r in rows if r["label"] != "missing"]
    order = np.random.default_rng(K.SEED).permutation(len(rows))
    key = {f"Q{n:02d}": rows[i]["id"] for n, i in enumerate(order, 1)}
    with open(FORM, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["no", "type", "claim", "measured", "label (2 right, 1 partly, 0 wrong, x cannot tell)"])
        for (no, _), i in zip(key.items(), order):
            r = rows[i]
            ev = " | ".join(f"{c['check']} -> measured {show(c['measured'])}" for c in r["checks"])
            w.writerow([no, r["type"], r["claim"], ev, ""])
    K.save(key, os.path.join(K.RESULTS, "blind_key.json"))


def agreement(rows):
    if not os.path.exists(FILLED):
        return None
    key, mine = K.load(os.path.join(K.RESULTS, "blind_key.json")), {r["id"]: r["label"] for r in rows}
    with open(FILLED, encoding="utf-8-sig", newline="") as f:
        filled = {r[0]: r[-1].strip() for r in list(csv.reader(f, delimiter=";"))[1:] if r}
    order = ["unfaithful", "partly", "faithful"]
    pairs = [(order.index(mine[key[no]]), order.index(FORM_LABELS[v])) for no, v in filled.items()
             if v in FORM_LABELS and mine.get(key.get(no)) in order]
    if not pairs:
        return None
    a, b = zip(*pairs)
    return {"n": len(pairs), "same_label": float(np.mean(np.array(a) == np.array(b))), "weighted_kappa": K.weighted_kappa(a, b)}


def main():
    claims, S = K.load(os.path.join(K.HERE, "claims.json")), Sources()
    rows = score_all(claims, S)
    per, verdict = summary(rows, S)
    sens = {}
    for name, tol in (("tolerance x0.5", 0.5), ("main rules", 1.0), ("tolerance x2", 2.0)):
        r = score_all(claims, S, tol)
        sens[name] = {"mean_score": mean_score(r), "H1": summary(r, S)[1]}
    sens["share of checks passed"] = {"mean_score": K.mean_ci([r["share_of_checks_passed"] for r in rows if r["label"] != "missing"])}
    sens["not shown / not measurable = 0"] = {"mean_score": mean_score(rows, 0.0)}
    res = {"H1": verdict, "surgeries": per, "sensitivity": sens, "chance": chance_level(claims, S),
           "claims": rows, "excluded": [{k: c[k] for k in ("id", "claim", "excluded")} for c in claims if c.get("excluded")]}
    if os.path.exists(FILLED):
        res["second_rater"] = agreement(rows)
    else:
        blind_form(rows)
    K.save(res, os.path.join(K.RESULTS, "h1.json"))
    print("H1:", verdict)
    for r in rows:
        print(f"  {r['id']:<4}{r['type']:<10} {r['label']}")


if __name__ == "__main__":
    main()
