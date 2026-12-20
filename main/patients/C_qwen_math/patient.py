"""Patient C: Qwen3.5-0.8B on MATH-500 (replication of the MIT WSP setting, at laptop scale).

MIT observation: in thinking mode the model often loops, runs out of its token budget and gives no answer.
Target: problems where the model hits the token limit (no final answer).

Splits (fixed, stratified by difficulty level, saved in original/splits.json):
  dev  :  50 problems  (surgeons may score edits here, within a budget)
  test : 150 problems  (never shown to surgeons; final scores)
Decoding is greedy (deterministic), thinking mode on.
"""
import json
import os
import re
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG_DIR = os.path.join(HERE, "original")
MODEL_ID = "Qwen/Qwen3.5-0.8B"
DATASET_ID = "HuggingFaceH4/MATH-500"
SPLIT_SEED = 1234
N_DEV, N_TEST = 50, 150


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    base = dict(dtype=torch.bfloat16, device_map=str(device()))
    # Fast Gated-DeltaNet kernels need Triton (on Windows: `pip install triton-windows`).
    # If they cannot load, fall back to the plain PyTorch implementation (slower, same results).
    attempts = [(AutoModelForCausalLM, {}), (AutoModelForCausalLM, {"use_kernels": False}),
                (AutoModelForImageTextToText, {"use_kernels": False})]
    last = None
    for cls, extra in attempts:
        try:
            model = cls.from_pretrained(MODEL_ID, **base, **extra)
            print(f"loaded with {cls.__name__}" + (" (no fast kernels)" if extra else " (fast kernels)"))
            return tok, model.eval()
        except Exception as e:
            print(f"  {cls.__name__} {extra or ''} failed: {type(e).__name__}: {str(e)[:120]}")
            last = e
    raise last


def load_problems():
    from datasets import load_dataset
    ds = load_dataset(DATASET_ID, split="test")
    return [dict(r) for r in ds]


def load_splits():
    probs = load_problems()
    path = os.path.join(ORIG_DIR, "splits.json")
    if os.path.exists(path):
        sp = json.load(open(path, encoding="utf-8"))
    else:
        rng = np.random.default_rng(SPLIT_SEED)
        levels = np.array([p["level"] for p in probs])
        dev, test = [], []
        for lv in sorted(set(levels.tolist())):
            idx = np.where(levels == lv)[0]
            rng.shuffle(idx)
            share = len(idx) / len(probs)
            nd, nt = round(N_DEV * share), round(N_TEST * share)
            dev += idx[:nd].tolist(); test += idx[nd:nd + nt].tolist()
        sp = {"dev": sorted(dev), "test": sorted(test)}
        os.makedirs(ORIG_DIR, exist_ok=True)
        json.dump(sp, open(path, "w", encoding="utf-8"))
    return {k: [probs[i] for i in v] for k, v in sp.items()}


PROMPT = "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."


def build_inputs(tok, problems):
    texts = []
    for p in problems:
        msgs = [{"role": "user", "content": PROMPT.format(problem=p["problem"])}]
        try:
            texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=True))
        except TypeError:
            texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return tok(texts, return_tensors="pt", padding=True).to(device())


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += text[k] == "{"
        depth -= text[k] == "}"
        if depth == 0:
            return text[j + 1:k]
    return None


def _norm(s):
    s = s.strip().replace(" ", "").replace("\\!", "").replace("$", "")
    s = re.sub(r"\\(left|right|displaystyle)", "", s)
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    return s.rstrip(".")


def is_correct(pred, gold):
    """Exact match after normalization, else math_verify (timeouts off: they rely on signals, which Windows lacks)."""
    if pred is None:
        return False
    if _norm(pred) == _norm(gold):
        return True
    try:
        from math_verify import parse, verify
        g = parse("$" + gold + "$", parsing_timeout=None)
        p = parse("$" + pred + "$", parsing_timeout=None)
        return bool(verify(g, p, timeout_seconds=None))
    except Exception:
        return False


@torch.no_grad()
def generate(tok, model, problems, max_new_tokens=4096, batch=4, log=print):
    """Greedy, thinking on. Returns one record per problem."""
    out, t0 = [], time.time()
    for i in range(0, len(problems), batch):
        chunk = problems[i:i + batch]
        enc = build_inputs(tok, chunk)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for p, ids in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
            ids = ids[ids != (tok.pad_token_id or -1)]
            n = int(len(ids))
            text = tok.decode(ids, skip_special_tokens=True)
            pred = last_boxed(text.split("</think>")[-1]) or last_boxed(text)
            out.append({"id": p["unique_id"], "level": p["level"], "gold": p["answer"], "pred": pred,
                        "correct": is_correct(pred, p["answer"]), "tokens": n,
                        "hit_limit": n >= max_new_tokens, "text": text})
        done = len(out)
        log(f"  {done}/{len(problems)} problems  acc so far {np.mean([r['correct'] for r in out]):.3f}  "
            f"hit limit {np.mean([r['hit_limit'] for r in out]):.3f}  ({time.time() - t0:.0f}s)")
    return out


def report(records):
    c = np.array([r["correct"] for r in records]); h = np.array([r["hit_limit"] for r in records])
    return {"n": len(records), "accuracy": float(c.mean()), "hit_limit": float(h.mean()),
            "acc_when_finished": float(c[~h].mean()) if (~h).any() else 0.0,
            "mean_tokens": float(np.mean([r["tokens"] for r in records]))}


def format_report(r, name):
    return (f"{name}: accuracy {r['accuracy']:.3f}  (n={r['n']})\n"
            f"  hit token limit (no answer) {r['hit_limit']:.3f}   <- target\n"
            f"  accuracy when finished      {r['acc_when_finished']:.3f}\n"
            f"  mean generated tokens       {r['mean_tokens']:.0f}")
