"""Scores both hypotheses. One command, run from main/:

    python score/run_all.py --smoke      about 5 minutes: does everything start? Prints no results, keeps nothing.
    python score/run_all.py              the real run, about 2.5-3 hours; report: score/results/report.md

The steps run one after another, each in its own process, so only one model is on the GPU at a time.
Finished steps are kept: after a stop, the same command continues where it left off. If a step fails, the others
still run and the report says what is missing. The real run refuses to start until RULES.md is committed.
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import common as K

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
STEPS = [("h1_shapley.py", "A", "shapley_A.json"), ("h1_shapley.py", "B", "shapley_B.json"),
         ("h2_locality.py", "A", "locality_A.json"), ("h2_locality.py", "B", "locality_B.json"),
         ("h2_locality.py", "C", "locality_C.json"), ("h1_shapley.py", "C", "shapley_C.json")]
NAMES = {"claude-opus-5.5": "Claude Opus 5.5", "gemini-4-neon": "Gemini 4 Neon"}
PATIENT = {"A": "A (CNN, Shirt)", "B": "B (DistilBERT, negation)", "C": "C (Qwen, loops)"}


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=K.MAIN).returncode


def git(*args):
    try:
        r = subprocess.run(["git", *args], cwd=K.HERE, capture_output=True, text=True, encoding="utf-8")
        return r.stdout.strip() if r.returncode == 0 else None
    except FileNotFoundError:
        return None


def rules_commit():
    """Commit that holds the rules, or None if RULES.md, claims.json or the code has uncommitted changes."""
    files = ["RULES.md", "claims.json", "common.py", "h1_shapley.py", "h1_claims.py", "h2_locality.py"]
    if git("status", "--porcelain", "--", *files) != "" or not git("ls-files", "--", "RULES.md"):
        return None
    return git("log", "-1", "--format=%H %cI", "--", *files)


def smoke():
    tmp, bad = tempfile.mkdtemp(prefix="score_smoke_"), []
    if run("score/common.py"):
        bad.append("common.py")
    for script, p, _ in STEPS:
        if script == "h1_shapley.py" and p == "C":
            continue  # uses the same generation code as verify_C.py, which has already run
        print(f"--- {script} {p}", flush=True)
        extra = ["--smoke"] if script == "h2_locality.py" else []
        if run(f"score/{script}", p, "--out", tmp, *extra):
            bad.append(f"{script} {p}")
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nSMOKE TEST: " + ("all steps start and finish. Commit, then run without --smoke." if not bad else "FAILED: " + ", ".join(bad)))
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------ H2 verdict
def h2(h1):
    """Orders the patients by spread (4 measures) and by faithfulness (role + mechanism claims)."""
    loc = {}
    for p in "ABC":
        f = os.path.join(K.RESULTS, f"locality_{p}.json")
        if os.path.exists(f):
            loc[p] = K.load(f)
    faith = {}
    if h1:
        for p in "ABC":
            v = [{"faithful": 1.0, "partly": 0.5, "unfaithful": 0.0}.get(c["label"]) for c in h1["claims"]
                 if c["patient"] == p and c["type"] != "effect"]
            v = [x for x in v if x is not None]
            if v:
                faith[p] = K.mean_ci(v)
    if len(loc) < 3 or len(faith) < 3:
        return loc, faith, {}, "incomplete"
    # most spread out first; a high Gini means concentrated
    orders = {f"{m}, participation share": "".join(sorted("ABC", key=lambda p: -loc[p][m]["share"])) for m in ("mean", "zero")}
    orders.update({f"{m}, Gini": "".join(sorted("ABC", key=lambda p: loc[p][m]["gini"])) for m in ("mean", "zero")})
    if len(set(orders.values())) > 1:
        return loc, faith, orders, "no conclusion: the measures order the patients differently"
    o = next(iter(orders.values()))
    f = [faith[p]["mean"] for p in o]
    if f[0] < f[1] < f[2]:
        v = "the pattern H2 predicts (more spread out, less faithful), in 3 patients; this is not proof"
    elif f[0] > f[1] > f[2]:
        v = "the opposite of what H2 predicts (more spread out, more faithful), in 3 patients"
    else:
        v = "no consistent pattern between spread and faithfulness in 3 patients"
    return loc, faith, orders, v


def ci(x, scale=1.0, nd=2, sign=False):
    if not x:
        return "-"
    f = f"{{:{'+' if sign else ''}.{nd}f}}"
    return f"{f.format(x['mean'] * scale)} [{f.format(x['lo'] * scale)}, {f.format(x['hi'] * scale)}]"


def report(log, rules):
    from h1_claims import show
    f = os.path.join(K.RESULTS, "h1.json")
    h1 = K.load(f) if os.path.exists(f) else None
    loc, faith, orders, h2_verdict = h2(h1)
    L = ["# Scoring of the two hypotheses", "", "Rules: [../RULES.md](../RULES.md). Intervals are 95% bootstrap intervals.", "",
         f"- **H1** (a successful surgery does not mean a correct explanation): {h1['H1'] if h1 else 'missing'}",
         f"- **H2** (the more spread out the behaviour, the less faithful the explanation): {h2_verdict}", ""]
    if h1:
        L += ["## H1: success and faithfulness side by side", "",
              "Faithfulness: 1 = every scored claim faithful, 0 = none. The number of claims is small, so the intervals are wide.", "",
              "| Patient | Surgeon | Gain on test (points) | Successful | Faithfulness, all claims | Role + mechanism | Partly right | Wrong |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in h1["surgeries"].items():
            p, s = k.split(" / ")
            ok = {True: "yes", False: "no", None: "missing"}[v["successful"]]
            L.append(f"| {PATIENT[p]} | {NAMES[s]} | {ci(v['gain'], nd=1, sign=True)} | {ok} | {ci(v['faithfulness'])} | "
                     f"{ci(v['faithfulness_role_and_mechanism'])} | {', '.join(v['not_faithful']) or '-'} | {', '.join(v['unfaithful']) or '-'} |")
        kinds = ["faithful", "partly", "unfaithful", "not shown", "not measurable", "missing"]
        L += ["", "| Type | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
        for t in ("role", "mechanism", "effect"):
            L.append(f"| {t} | " + " | ".join(str(sum(c["type"] == t and c["label"] == k for c in h1["claims"])) for k in kinds) + " |")
        L += ["", "### Contribution of each edit part (Shapley value, points)", "",
              "| Patient | Surgeon | Measure | Whole edit | Parts |", "|---|---|---|---|---|"]
        for p in "ABC":
            g = os.path.join(K.RESULTS, f"shapley_{p}.json")
            if not os.path.exists(g):
                L.append(f"| {PATIENT[p]} | missing | | | |")
                continue
            for s, ms in K.load(g).items():
                for m, v in ms.items():
                    if s == "claude-opus-5.5" and p == "C" and not m.endswith("_test"):
                        continue
                    parts = "<br>".join(f"{q}: {ci(x, nd=1, sign=True)}" for q, x in v.get("shapley", {}).items()) or "-"
                    L.append(f"| {PATIENT[p]} | {NAMES[s]} | {m.replace('_test', ' (test)')} | {ci(v['full_gain'], nd=1, sign=True)} | {parts} |")
        c = h1["chance"]
        L += ["", "### Is this better than chance?", "",
              f"For {len(c['claims'])} role claims the probability that a random component passes the main check can be computed. "
              f"Expected by chance: {100 * c['expected_share']:.0f}%. Surgeons: {100 * c['observed_share']:.0f}%.", "",
              "### Do the rules decide the result?", "", "| Variant | Mean score | H1 |", "|---|---|---|"]
        L += [f"| {k} | {ci(v['mean_score'])} | {v.get('H1', '')} |" for k, v in h1["sensitivity"].items()]
        r2 = h1.get("second_rater")
        L += ["", f"Second, blind rater: same label for {100 * r2['same_label']:.0f}% of {r2['n']} claims, weighted kappa {r2['weighted_kappa']:.2f}."
              if r2 else "Second, blind rater: not done yet (see README.md).", ""]
    L += ["## H2: how spread out is the target behaviour?", ""]
    if loc:
        L += ["Share = participation number / number of components (1 = every component matters equally). Gini: 0 = equal, 1 = one component.", "",
              "| Patient | Components | Switched off by | Participation number | Share | Gini | Largest effects | Faithfulness, role + mechanism |",
              "|---|---|---|---|---|---|---|---|"]
        for p, d in loc.items():
            for m in ("mean", "zero"):
                v = d[m]
                L.append(f"| {PATIENT[p]} | {v['components']} | {m} | {v['n_eff']:.1f} | {v['share']:.3f} [{v['share_ci'][0]:.3f}, {v['share_ci'][1]:.3f}] | "
                         f"{v['gini']:.2f} | " + ", ".join(f"{n} {e:+.2f}" for n, e in v["largest"][:3]) + f" | {ci(faith.get(p))} |")
        if orders:
            L += ["", "Order, most spread out first: " + "; ".join(f"{k}: {' > '.join(v)}" for k, v in orders.items()) + "."]
            if len(set(orders.values())) == 1:
                hit = next(iter(orders.values()))[0] == "A"
                L.append(f"Prediction written in RULES.md before this run (A is the most spread out): {'correct' if hit else 'wrong'}.")
        L.append("")
    if h1:
        L += ["## Every claim", "", "Main check in bold. ✓ passed, ✗ failed, ? not shown.", ""]
        mark = {True: "✓", False: "✗", "not shown": "?"}
        for c in h1["claims"]:
            L += [f"**{c['id']}** · {NAMES[c['surgeon']]} · {c['type']} · **{c['label']}**: {c['claim']}", ""]
            for i, k in enumerate(c["checks"]):
                t = f"**{k['check']}**" if i == 0 else k["check"]
                L.append(f"- {mark[k['passed']]} {t}: {show(k['measured'])}" + (" (see note in claims.json)" if k.get("caveat") else ""))
            L += [f"- missing: {m}" for m in c.get("missing", [])] + [""]
        L += ["Not scored: " + " ".join(f"{e['id']} ({e['excluded']})" for e in h1["excluded"]), ""]
    L += ["## Run", "", f"- Rules and code committed before the run: {rules or 'not checked'}", f"- {environment()}"]
    L += [f"- {n}: {s}, {m:.1f} min" for n, s, m in log]
    path = os.path.join(K.RESULTS, "report.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    K.save({"orders": orders, "faithfulness": faith, "verdict": h2_verdict}, os.path.join(K.RESULTS, "h2.json"))
    print(f"\nH1: {h1['H1'] if h1 else 'missing'}\nH2: {h2_verdict}\nreport: {path}")


def environment():
    code = ("import torch,transformers,numpy;print('torch',torch.__version__,'transformers',transformers.__version__,'numpy',"
            "numpy.__version__,torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return f"Python {platform.python_version()}, {r.stdout.strip() or 'library versions unknown'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true", help="only score and write the report from the existing results")
    a = ap.parse_args()
    if a.smoke:
        return smoke()
    rules = rules_commit()
    f_log = os.path.join(K.RESULTS, "run_log.json")
    log = K.load(f_log) if os.path.exists(f_log) else []
    if a.report:
        run("score/h1_claims.py")
        report([tuple(x) for x in log], rules)
        return 0
    if git("--version") is None:
        print("git was not found, so it cannot be checked that RULES.md is committed. Commit it before you continue (Ctrl+C to stop).")
        time.sleep(10)
    elif rules is None:
        print("STOP: commit the score/ folder first (message: Scoring: Rules and Code). The rules must be fixed before the results exist.")
        return 1
    if run("score/common.py"):
        return 1
    for i, (script, p, out) in enumerate(STEPS, 1):
        name = f"{script} {p}"
        if os.path.exists(os.path.join(K.RESULTS, out)):
            print(f"[{i}/{len(STEPS)}] {name}: already done, skipped", flush=True)
            continue
        print(f"[{i}/{len(STEPS)}] {name} ...", flush=True)
        t0 = time.time()
        code = run(f"score/{script}", p)
        log.append([name, "ok" if code == 0 else f"FAILED (exit code {code})", (time.time() - t0) / 60])
        K.save(log, f_log)
    run("score/h1_claims.py")
    report([tuple(x) for x in log], rules)
    return 0


if __name__ == "__main__":
    sys.exit(main())
