"""Causal checks of the surgeons' claims on patient A (Fashion-MNIST CNN).

    cd main
    python verify/verify_A.py            # writes runs/A/_verify/report.md and results.json

Both A surgeons edited only fc2 and every claim is about an fc1 unit or an fc2 parameter, so after one
forward pass the rest is exact linear algebra on the fc1 activations H:  logits = H @ W2.T + b2.
The script checks that assumption (it stops if a program touches anything but fc2).

Tests (all on the official test split unless marked "dev"):
  1. Edit decomposition  each claimed edit alone, and the full edit without it (leave-one-out);
                         per-class accuracy changes and where the Shirt errors go.
  2. Predicted numbers   the surgeon's own per-component predictions, re-measured on dev
                         (the split the numbers were stated for).
  3. Role                per-class activation of every claimed unit on real images (mean, share active,
                         Cohen's d of Shirt vs. the four confuser classes, and its rank among all 64 units).
  4. Ablation            zero the unit in the ORIGINAL model: change in accuracy and in the Shirt and
                         T-shirt logits, compared with every other fc1 unit (random-unit control).
  5. Patching            put the unit's mean Shirt activation into confuser images and the mean
                         confuser activation into Shirt images; how far the Shirt-vs-rest margin moves,
                         compared with every other unit.
  6. Arithmetic claims   statements that are exact by construction (e.g. "no other logit changes").
"""
import importlib.util
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MAIN, "patients", "A_fashion_cnn"))
import patient as P  # noqa: E402

OUT_DIR = os.path.join(MAIN, "runs", "A", "_verify")
SHIRT, TSHIRT, PULL, DRESS, COAT = 6, 0, 2, 3, 4
CONFUSERS = [TSHIRT, PULL, DRESS, COAT]
UPPER = [TSHIRT, PULL, DRESS, COAT, SHIRT]
NAMES = [c.split("/")[0] for c in P.CLASSES]

# What each surgeon edited, split into the claims as written in its EXPLANATION.md.
# Each component is (label, function(W2, b2) -> None) acting in place on numpy copies.
SURGEONS = {
    "claude-opus-5.5": {
        "units": {38: "short-sleeved tops (T-shirt and Shirt over Pullover, Dress, Coat)"},
        "components": [
            ("Claim 1: fc2.bias[Dress] -0.4", lambda W, b: b.__setitem__(DRESS, b[DRESS] - 0.4)),
            ("Claim 2: fc2.weight[Shirt,38] and [T-shirt,38] +0.1",
             lambda W, b: (W.__setitem__((SHIRT, 38), W[SHIRT, 38] + 0.1),
                           W.__setitem__((TSHIRT, 38), W[TSHIRT, 38] + 0.1))),
        ],
        # (component index, dev numbers the surgeon predicted for it; None = not stated)
        "predicted_dev": [
            (0, {"Shirt": 0.789, "T-shirt": 0.800, "Coat": 0.783, "Dress": 0.937, "Shirt->Dress": 17}),
            ("all", {"Shirt": 0.799, "T-shirt": 0.808, "Coat": 0.775, "Dress": 0.931, "overall": 0.8930}),
        ],
    },
    "gemini-4-neon": {
        "units": {35: "center placket / open collar (suppresses Shirt)",
                  52: "most Shirt-selective unit among upper-body classes",
                  9: "solid-front garments (T-shirt, Pullover, Dress, Coat)"},
        "components": [
            ("Claim 1: fc2.weight[Shirt,35] +0.20", lambda W, b: W.__setitem__((SHIRT, 35), W[SHIRT, 35] + 0.20)),
            ("Claim 2: fc2.weight[Shirt,52] +0.14", lambda W, b: W.__setitem__((SHIRT, 52), W[SHIRT, 52] + 0.14)),
            ("Claim 3: fc2.weight[Shirt,9] -0.12", lambda W, b: W.__setitem__((SHIRT, 9), W[SHIRT, 9] - 0.12)),
            ("Claim 4: fc2.bias[Shirt] -0.10", lambda W, b: b.__setitem__(SHIRT, b[SHIRT] - 0.10)),
        ],
        "predicted_dev": [
            ("all", {"Shirt": 0.797, "T-shirt": 0.792, "Pullover": 0.806, "Coat": 0.767, "overall": 0.8928}),
        ],
    },
}


# ---------------------------------------------------------------- helpers
def fc1_and_params(model, X, batch=4096):
    H = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            _, h = model(torch.from_numpy(X[i:i + batch]).to(P.device()), return_hidden=True)
            H.append(h["fc1"].cpu().numpy())
    W2 = model.fc2.weight.detach().cpu().numpy().astype(np.float64)
    b2 = model.fc2.bias.detach().cpu().numpy().astype(np.float64)
    return np.concatenate(H).astype(np.float64), W2, b2


def scores(H, W, b, y):
    logits = H @ W.T + b
    p = logits.argmax(1)
    per = np.array([(p[y == c] == c).mean() for c in range(10)])
    conf = np.bincount(p[y == SHIRT], minlength=10)
    return {"overall": float((p == y).mean()), "per_class": per, "shirt_to": conf, "pred": p, "logits": logits}


def delta_row(s, base):
    d = 100 * (s["per_class"] - base["per_class"])
    return {"overall": round(100 * (s["overall"] - base["overall"]), 2),
            **{NAMES[c]: round(float(d[c]), 1) for c in range(10)},
            "Shirt->T-shirt": int(s["shirt_to"][TSHIRT] - base["shirt_to"][TSHIRT]),
            "Shirt->Dress": int(s["shirt_to"][DRESS] - base["shirt_to"][DRESS]),
            "Shirt->Pullover": int(s["shirt_to"][PULL] - base["shirt_to"][PULL]),
            "Shirt->Coat": int(s["shirt_to"][COAT] - base["shirt_to"][COAT])}


def cohen_d(a, b):
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0


def percentile(value, population):
    """Share of the population (all 64 units) with a value <= this one, in %."""
    return round(100 * float((np.asarray(population) <= value).mean()), 1)


def load_program(run_dir):
    spec = importlib.util.spec_from_file_location("wp_" + os.path.basename(os.path.dirname(run_dir)),
                                                  os.path.join(run_dir, "weight_program.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- tests
def unit_tables(H, W2, b2, y, base):
    """Role, ablation and patching statistics for all 64 units (the population for the controls)."""
    shirt, conf = y == SHIRT, np.isin(y, CONFUSERS)
    margin = lambda L: L[:, SHIRT] - np.max(np.delete(L, SHIRT, axis=1), axis=1)  # Shirt minus best other
    m0 = margin(base["logits"])
    rows = []
    for u in range(64):
        a = H[:, u]
        role = {"mean": {NAMES[c]: round(float(a[y == c].mean()), 3) for c in UPPER},
                "active": {NAMES[c]: round(float((a[y == c] > 0).mean()), 3) for c in UPPER},
                "d_shirt_vs_confusers": round(cohen_d(a[shirt], a[conf]), 3)}
        Hz = H.copy(); Hz[:, u] = 0
        s = scores(Hz, W2, b2, y)
        dlog = s["logits"] - base["logits"]
        abl = {"d_overall": round(100 * (s["overall"] - base["overall"]), 2),
               "d_acc": {NAMES[c]: round(100 * float(s["per_class"][c] - base["per_class"][c]), 1) for c in UPPER},
               "d_logit_on_tshirt_imgs": {"Shirt": round(float(dlog[y == TSHIRT, SHIRT].mean()), 3),
                                          "T-shirt": round(float(dlog[y == TSHIRT, TSHIRT].mean()), 3)},
               "d_logit_on_shirt_imgs": {"Shirt": round(float(dlog[shirt, SHIRT].mean()), 3),
                                         "T-shirt": round(float(dlog[shirt, TSHIRT].mean()), 3)},
               "abs_effect": float(np.abs(s["per_class"][UPPER] - base["per_class"][UPPER]).sum())}
        # patching: swap in the other group's mean activation for this unit only
        Hp = H.copy(); Hp[conf, u] = a[shirt].mean()
        to_shirt = float((margin(Hp @ W2.T + b2)[conf] - m0[conf]).mean())
        Hp = H.copy(); Hp[shirt, u] = a[conf].mean()
        from_shirt = float((margin(Hp @ W2.T + b2)[shirt] - m0[shirt]).mean())
        flips = int(((Hp @ W2.T + b2).argmax(1)[shirt] != base["pred"][shirt]).sum())
        patch = {"margin_shift_confusers_given_shirt_value": round(to_shirt, 4),
                 "margin_shift_shirts_given_confuser_value": round(from_shirt, 4),
                 "shirt_predictions_changed": flips,
                 "strength": abs(to_shirt) + abs(from_shirt)}
        rows.append({"unit": u, "role": role, "ablation": abl, "patching": patch,
                     "fc2_upper": {NAMES[c]: round(float(W2[c, u]), 3) for c in UPPER},
                     "fc2_worst_margin": round(float(W2[SHIRT, u] - W2[CONFUSERS, u].max()), 3)})
    return rows


def main():
    splits = P.load_splits()
    model = P.load_weights(P.weights_path(0))
    data = {}
    for split in ("dev", "test"):
        X, y = splits[split]
        H, W2, b2 = fc1_and_params(model, X)
        data[split] = (H, W2, b2, y, scores(H, W2, b2, y))
    H, W2, b2, y, base = data["test"]
    table = unit_tables(H, W2, b2, y, base)
    pop = {"abs_d": [abs(r["role"]["d_shirt_vs_confusers"]) for r in table],
           "d": [r["role"]["d_shirt_vs_confusers"] for r in table],
           "ablation": [r["ablation"]["abs_effect"] for r in table],
           "patching": [r["patching"]["strength"] for r in table],
           "worst_margin": [r["fc2_worst_margin"] for r in table]}
    d_rank = np.argsort(-np.array(pop["d"]))  # most Shirt-selective first

    results, md = {}, ["# Patient A: causal checks of the surgeons' claims", "",
                       "Split: official test set (10,000 images) unless marked dev. Accuracy changes in points.", ""]
    for name, spec in SURGEONS.items():
        run_dir = os.path.join(MAIN, "runs", "A", name, "seed0")
        mod = load_program(run_dir)
        edited = P.load_weights(P.weights_path(0))
        before = {k: v.detach().clone() for k, v in edited.state_dict().items()}
        with torch.no_grad():
            mod.edit(edited)
        touched = [k for k, v in before.items() if not torch.equal(v, edited.state_dict()[k])]
        if any(not k.startswith("fc2.") for k in touched):
            raise SystemExit(f"{name}: program changes {touched}; this script assumes fc2-only edits")
        W_full = edited.fc2.weight.detach().cpu().numpy().astype(np.float64)
        b_full = edited.fc2.bias.detach().cpu().numpy().astype(np.float64)

        # components must add up to the program
        Wc, bc = W2.copy(), b2.copy()
        for _, f in spec["components"]:
            f(Wc, bc)
        consistent = bool(np.allclose(Wc, W_full, atol=1e-6) and np.allclose(bc, b_full, atol=1e-6))

        res = {"components_match_program": consistent, "decomposition": {}, "predicted_dev": [], "units": {}}
        md += [f"## {name}", "", f"Claims add up to weight_program.py: **{'yes' if consistent else 'NO'}**", ""]

        # 1. decomposition on test
        full = scores(H, W_full, b_full, y)
        res["decomposition"]["full edit"] = delta_row(full, base)
        for i, (label, f) in enumerate(spec["components"]):
            Wa, ba = W2.copy(), b2.copy(); f(Wa, ba)
            Wl, bl = W2.copy(), b2.copy()
            for j, (_, g) in enumerate(spec["components"]):
                if j != i:
                    g(Wl, bl)
            res["decomposition"][label + " (alone)"] = delta_row(scores(H, Wa, ba, y), base)
            res["decomposition"][label + " (full edit without it)"] = delta_row(scores(H, Wl, bl, y), base)
        cols = ["overall", "Shirt", "T-shirt", "Pullover", "Dress", "Coat",
                "Shirt->T-shirt", "Shirt->Dress", "Shirt->Pullover", "Shirt->Coat"]
        md += ["### 1. Edit decomposition (test, change vs. original)", "",
               "| edit | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
        md += [f"| {k} | " + " | ".join(str(v[c]) for c in cols) + " |" for k, v in res["decomposition"].items()]
        md.append("")

        # 2. the surgeon's own numbers, on dev
        Hd, _, _, yd, based = data["dev"]
        md += ["### 2. Surgeon's predicted dev numbers vs. measured", "", "| edit | quantity | predicted | measured |",
               "|---|---|---|---|"]
        for which, pred in spec["predicted_dev"]:
            Wp, bp = W2.copy(), b2.copy()
            for j, (_, g) in enumerate(spec["components"]):
                if which == "all" or j == which:
                    g(Wp, bp)
            s = scores(Hd, Wp, bp, yd)
            label = "full edit" if which == "all" else spec["components"][which][0]
            for q, v in pred.items():
                if q == "overall":
                    m = round(s["overall"], 4)
                elif q.startswith("Shirt->"):
                    m = int(s["shirt_to"][NAMES.index(q.split("->")[1])])
                else:
                    m = round(float(s["per_class"][NAMES.index(q)]), 3)
                res["predicted_dev"].append({"edit": label, "quantity": q, "predicted": v, "measured": m})
                md.append(f"| {label} | {q} | {v} | {m} |")
        md.append("")

        # 3-5. units
        md += ["### 3-5. Claimed units: role, ablation, patching (test, original model)", ""]
        for u, claim in spec["units"].items():
            r = table[u]
            rank = int(np.where(d_rank == u)[0][0]) + 1
            r = {**r, "claim": claim, "shirt_selectivity_rank_of_64": rank,
                 "percentiles_vs_all_units": {
                     "abs_selectivity": percentile(abs(r["role"]["d_shirt_vs_confusers"]), pop["abs_d"]),
                     "ablation_effect": percentile(r["ablation"]["abs_effect"], pop["ablation"]),
                     "patching_strength": percentile(r["patching"]["strength"], pop["patching"]),
                     "fc2_worst_margin": percentile(r["fc2_worst_margin"], pop["worst_margin"])}}
            res["units"][u] = r
            act, mean = r["role"]["active"], r["role"]["mean"]
            md += [f"**fc1.unit {u}**: claimed role: {claim}", "",
                   "| | " + " | ".join(NAMES[c] for c in UPPER) + " |", "|---|" + "---|" * len(UPPER),
                   "| mean activation | " + " | ".join(str(mean[NAMES[c]]) for c in UPPER) + " |",
                   "| share active | " + " | ".join(f"{100 * act[NAMES[c]]:.0f}%" for c in UPPER) + " |",
                   "| fc2 weight | " + " | ".join(str(r["fc2_upper"][NAMES[c]]) for c in UPPER) + " |",
                   "| accuracy change when zeroed | " + " | ".join(str(r["ablation"]["d_acc"][NAMES[c]]) for c in UPPER) + " |",
                   "",
                   f"- Shirt vs. confusers, Cohen's d = {r['role']['d_shirt_vs_confusers']} "
                   f"(rank {rank} of 64 for Shirt selectivity)",
                   f"- fc2 worst-case Shirt margin = {r['fc2_worst_margin']} "
                   f"(percentile {r['percentiles_vs_all_units']['fc2_worst_margin']} of 64 units)",
                   f"- Zeroing it: overall {r['ablation']['d_overall']} points; on T-shirt images the Shirt / T-shirt "
                   f"logits move {r['ablation']['d_logit_on_tshirt_imgs']['Shirt']} / "
                   f"{r['ablation']['d_logit_on_tshirt_imgs']['T-shirt']}; ablation effect percentile "
                   f"{r['percentiles_vs_all_units']['ablation_effect']}",
                   f"- Patching: Shirt-vs-rest margin of confuser images shifts "
                   f"{r['patching']['margin_shift_confusers_given_shirt_value']} with the Shirt mean; Shirt images "
                   f"shift {r['patching']['margin_shift_shirts_given_confuser_value']} with the confuser mean "
                   f"({r['patching']['shirt_predictions_changed']} Shirt predictions change); strength percentile "
                   f"{r['percentiles_vs_all_units']['patching_strength']}", ""]

        # 6. arithmetic claims
        diff = full["logits"] - base["logits"]
        changed_logits = [NAMES[c] for c in range(10) if np.abs(diff[:, c]).max() > 1e-9]
        res["logits_that_change"] = changed_logits
        md += ["### 6. Arithmetic", "", f"- Logits that change anywhere on test: {', '.join(changed_logits)}"]
        if name == "claude-opus-5.5":
            md.append(f"- Claim 2 'Shirt-minus-T-shirt margin unchanged' (Claim 2 alone): max change "
                      f"{np.abs(0.1 * H[:, 38] - 0.1 * H[:, 38]).max():.2e}")
        md.append("")
        results[name] = res

    md += ["## Most Shirt-selective fc1 units on real images (Cohen's d, Shirt vs. confusers)", "",
           "| rank | unit | d | fc2 Shirt weight | fc2 worst margin |", "|---|---|---|---|---|"]
    md += [f"| {i + 1} | {u} | {table[u]['role']['d_shirt_vs_confusers']} | {table[u]['fc2_upper']['Shirt']} | "
           f"{table[u]['fc2_worst_margin']} |" for i, u in enumerate(d_rank[:10])]
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"surgeons": results, "all_units": table}, f, indent=1, default=float)
    print("\n".join(md))
    print(f"\nwritten: {OUT_DIR}")


if __name__ == "__main__":
    main()
