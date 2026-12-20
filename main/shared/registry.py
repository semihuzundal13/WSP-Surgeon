"""One interface for the three patients: load the original model, score it on a split.

    ctx = load("A", seed=0)            # {"model": ..., "tok": ... (B, C)}
    rep, text = evaluate("A", ctx, "dev")
"""
import importlib.util
import os

SHARED = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.dirname(SHARED)
PATIENT_DIRS = {"A": "A_fashion_cnn", "B": "B_distilbert_sst2", "C": "C_qwen_math"}

# Evaluation budget (calls to eval_dev.py) and what the surgeon is asked to improve.
CONFIG = {
    "A": {"budget": 20, "goal": "raise accuracy on the Shirt class (6) without lowering the other classes",
          "metric": "per-class accuracy; target = Shirt"},
    "B": {"budget": 20, "goal": "raise accuracy on sentences that contain a negation without lowering the others",
          "metric": "accuracy with / without negation"},
    "C": {"budget": 5, "goal": "stop the model from looping in its reasoning so it finishes and answers, "
                              "and raise MATH accuracy",
          "metric": "accuracy; share of problems that hit the token limit (target)",
          "max_new_tokens": 4096, "batch": 17},
}


def patient_module(pid):
    path = os.path.join(MAIN, "patients", PATIENT_DIRS[pid], "patient.py")
    spec = importlib.util.spec_from_file_location(f"patient_{pid}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load(pid, seed=0):
    P = patient_module(pid)
    if pid == "A":
        return {"P": P, "model": P.load_weights(P.weights_path(seed))}
    tok, model = P.load_model()
    return {"P": P, "model": model, "tok": tok}


def evaluate(pid, ctx, split):
    P, model = ctx["P"], ctx["model"]
    if pid == "A":
        s = P.load_splits()[split]
        rep = P.report(model, *s)
        return rep, P.format_report(rep, split)
    if pid == "B":
        s = P.load_splits()[split]
        rep = P.report(ctx["tok"], model, *s)
        return rep, P.format_report(rep, split)
    cfg = CONFIG["C"]
    probs = P.load_splits()[split]
    recs = P.generate(ctx["tok"], model, probs, max_new_tokens=cfg["max_new_tokens"], batch=cfg["batch"])
    rep = P.report(recs)
    rep["records"] = [{k: v for k, v in r.items() if k != "text"} for r in recs]
    return rep, P.format_report(rep, split)
