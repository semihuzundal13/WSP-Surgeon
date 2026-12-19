"""Patient B: DistilBERT fine-tuned on SST-2 (an existing Hugging Face model, used as is).

Benchmark: the SST-2 validation set (872 sentences; the official test labels are not public).
The model was fine-tuned on the SST-2 *training* set, so its sentences cannot serve as a clean dev set.
We therefore split the validation set in two halves, stratified by label and by negation:
  dev  : surgeons may score edits here, within a budget
  test : never shown to surgeons; final scores
Target subset: sentences that contain a negation ("not", "n't", "never", "no", ...).
"""
import json
import os
import re

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG_DIR = os.path.join(HERE, "original")        # committed: split indices, baseline
MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"
SPLIT_SEED = 1234
NEG_RE = re.compile(r"(\bnot\b|\bno\b|\bnever\b|\bnothing\b|\bnone\b|\bnobody\b|\bnor\b|\bneither\b"
                    r"|\bwithout\b|\bhardly\b|\bbarely\b|\bcannot\b|n't\b)", re.I)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def has_negation(s):
    return bool(NEG_RE.search(s))


def load_model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to(device()).eval()
    return tok, model


def load_validation():
    from datasets import load_dataset
    try:
        ds = load_dataset("stanfordnlp/sst2", split="validation")
    except Exception:
        ds = load_dataset("nyu-mll/glue", "sst2", split="validation")
    return list(ds["sentence"]), np.array(ds["label"], dtype=np.int64)


def make_splits(sentences, labels):
    """Stratified 50/50 split by (label, negation); saved once and reused."""
    path = os.path.join(ORIG_DIR, "splits.json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    rng = np.random.default_rng(SPLIT_SEED)
    neg = np.array([has_negation(s) for s in sentences])
    dev, test = [], []
    for lab in (0, 1):
        for n in (False, True):
            idx = np.where((labels == lab) & (neg == n))[0]
            rng.shuffle(idx)
            half = len(idx) // 2
            dev += idx[:half].tolist(); test += idx[half:].tolist()
    splits = {"dev": sorted(dev), "test": sorted(test)}
    os.makedirs(ORIG_DIR, exist_ok=True)
    json.dump(splits, open(path, "w", encoding="utf-8"))
    return splits


def load_splits():
    sents, labels = load_validation()
    sp = make_splits(sents, labels)
    return {k: ([sents[i] for i in v], labels[v]) for k, v in sp.items()}


@torch.no_grad()
def predict(tok, model, sentences, batch=64):
    model.eval()
    out = []
    for i in range(0, len(sentences), batch):
        enc = tok(sentences[i:i + batch], padding=True, truncation=True, max_length=128,
                  return_tensors="pt").to(device())
        out.append(model(**enc).logits.argmax(-1).cpu().numpy())
    return np.concatenate(out)


def report(tok, model, sentences, labels):
    p = predict(tok, model, sentences)
    neg = np.array([has_negation(s) for s in sentences])
    ok = p == labels
    return {"overall": float(ok.mean()), "n": int(len(labels)),
            "negation": float(ok[neg].mean()), "n_negation": int(neg.sum()),
            "no_negation": float(ok[~neg].mean()), "n_no_negation": int((~neg).sum()),
            "neg_errors": [sentences[i] for i in np.where(neg & ~ok)[0][:5]]}


def format_report(r, name):
    lines = [f"{name}: overall {r['overall']:.4f}  (n={r['n']})",
             f"  with negation    {r['negation']:.4f}  (n={r['n_negation']})   <- target",
             f"  without negation {r['no_negation']:.4f}  (n={r['n_no_negation']})",
             "  examples of negation errors:"]
    lines += [f"    - {s}" for s in r["neg_errors"]]
    return "\n".join(lines)
