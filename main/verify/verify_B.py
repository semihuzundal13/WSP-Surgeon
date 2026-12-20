"""Causal checks of the surgeons' claims on patient B (DistilBERT, SST-2, negation).

    cd main
    python verify/verify_B.py            # writes runs/B/_verify/report.md and results.json  (~5-10 min on the 3050)

Real sentences: the test split (436; 100 with a negation). Claims stated on the surgeons' own template
sentences are also re-measured on fresh templates written here (fixed lists below), never on theirs.

Tests
  1. Edit decomposition   each claimed edit alone and the full edit without it, on test.
  2. Claude, MLP neuron L3.1754   role (pre-activation by sentence type), ablation, random-neuron control.
  3. Claude, head L3H8            "but"-attention, ablation on contrast sentences, negation sensitivity.
  4. Gemini, heads L4H5 / L4H10   [CLS] -> negation-token attention (rank among all 72 heads), ablation.
  5. Gemini, heads L3H1/H6/H10    negation token -> following words attention (rank among layer-3 heads).
  6. Gemini, embeddings           projections on the sentiment axis; "a negation word shifts a neutral
                                  sentence by about -10" on fresh neutral pairs.
"""
import importlib.util
import json
import os
import sys
from contextlib import contextmanager

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MAIN, "patients", "B_distilbert_sst2"))
import patient as P  # noqa: E402

OUT_DIR = os.path.join(MAIN, "runs", "B", "_verify")
DH = 64  # head size
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- fresh templates (written for this check)
SUBJ = ["the film", "the movie", "this story", "the acting", "the script", "the ending", "the soundtrack", "the dialogue"]
POS = ["good", "great", "wonderful", "funny", "clever", "charming", "moving", "brilliant"]
NEG = ["bad", "boring", "dull", "awful", "terrible", "stupid", "weak", "painful"]
NEUTRAL = ["long", "french", "in color", "about a family", "set in paris", "two hours long", "based on a book", "in english"]
T = {
    "negated negative ('is not bad')": [f"{s} is not {a} ." for s in SUBJ for a in NEG],
    "plain negative ('is bad')": [f"{s} is {a} ." for s in SUBJ for a in NEG],
    "negated positive ('is not good')": [f"{s} is not {a} ." for s in SUBJ for a in POS],
    "plain positive ('is good')": [f"{s} is {a} ." for s in SUBJ for a in POS],
}
BUT_PN = [f"{s} is {p} , but {s2} is {n} ." for s, s2 in zip(SUBJ, SUBJ[1:] + SUBJ[:1]) for p, n in zip(POS, NEG)]
BUT_NP = [f"{s} is {n} , but {s2} is {p} ." for s, s2 in zip(SUBJ, SUBJ[1:] + SUBJ[:1]) for p, n in zip(POS, NEG)]
AND_PN = [x.replace(" , but ", " , and ") for x in BUT_PN]
AND_NP = [x.replace(" , but ", " , and ") for x in BUT_NP]
NEUT_PLAIN = [f"{s} is {a} ." for s in SUBJ for a in NEUTRAL]
NEUT_NEG = [f"{s} is not {a} ." for s in SUBJ for a in NEUTRAL]

NEG_WORDS = ["not", "no", "never", "nothing", "none", "nobody", "nor", "neither", "without", "hardly", "barely", "cannot"]
SENT_POS = ["good", "great", "wonderful", "brilliant", "excellent", "amazing", "funny", "entertaining", "charming",
            "moving", "warm", "smart"]
SENT_NEG = ["bad", "terrible", "awful", "boring", "dull", "horrible", "stupid", "poor", "flat", "weak", "slow", "worst"]


# ---------------------------------------------------------------- model helpers
def layer(model, l):
    return model.distilbert.transformer.layer[l]


@contextmanager
def ablate_heads(model, heads):
    """heads: list of (layer, head). Zeroes that head's output before out_lin."""
    hs = []
    for l in sorted({l for l, _ in heads}):
        cols = [h for ll, h in heads if ll == l]

        def pre(mod, args, cols=cols):
            x = args[0].clone()
            for h in cols:
                x[..., h * DH:(h + 1) * DH] = 0
            return (x,) + tuple(args[1:])
        hs.append(layer(model, l).attention.out_lin.register_forward_pre_hook(pre))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@contextmanager
def ablate_neurons(model, l, idx):
    def pre(mod, args):
        x = args[0].clone()
        x[..., idx] = 0
        return (x,) + tuple(args[1:])
    h = layer(model, l).ffn.lin2.register_forward_pre_hook(pre)
    try:
        yield
    finally:
        h.remove()


@torch.no_grad()
def margins(tok, model, sents, batch=64):
    out = []
    for i in range(0, len(sents), batch):
        enc = tok(sents[i:i + batch], padding=True, truncation=True, max_length=128, return_tensors="pt").to(P.device())
        lg = model(**enc).logits
        out.append((lg[:, 1] - lg[:, 0]).float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def neuron_preact_max(tok, model, sents, l, n, batch=64):
    vals, cur = [], {}
    h = layer(model, l).ffn.lin1.register_forward_hook(lambda m, i, o: cur.__setitem__("o", o[..., n]))
    try:
        for i in range(0, len(sents), batch):
            enc = tok(sents[i:i + batch], padding=True, truncation=True, max_length=128, return_tensors="pt").to(P.device())
            model(**enc)
            a = cur["o"].masked_fill(enc["attention_mask"] == 0, -1e9)
            vals.append(a.max(1).values.float().cpu().numpy())
    finally:
        h.remove()
    return np.concatenate(vals)


@torch.no_grad()
def attention(tok, model, sents, l):
    """Attention probabilities of layer l, computed from its input (eager, independent of the backend).
    Returns list of (tokens, att[H, T, T]) per sentence."""
    res = []
    att_mod = layer(model, l).attention
    for s in sents:
        enc = tok(s, truncation=True, max_length=128, return_tensors="pt").to(P.device())
        hid = model.distilbert(**enc, output_hidden_states=True).hidden_states[l]  # input to layer l
        Tn = hid.shape[1]
        q = att_mod.q_lin(hid).view(1, Tn, -1, DH).transpose(1, 2) / DH ** 0.5
        k = att_mod.k_lin(hid).view(1, Tn, -1, DH).transpose(1, 2)
        a = torch.softmax(q @ k.transpose(-1, -2), dim=-1)[0].float().cpu().numpy()
        res.append((tok.convert_ids_to_tokens(enc["input_ids"][0]), a))
    return res


def acc_groups(m, sents, labels):
    pred = (m > 0).astype(int)
    neg = np.array([P.has_negation(s) for s in sents])
    ok = pred == labels
    return {"negation": round(float(ok[neg].mean()) * 100, 1), "no_negation": round(float(ok[~neg].mean()) * 100, 1),
            "overall": round(float(ok.mean()) * 100, 2)}


def load_program(run_dir):
    spec = importlib.util.spec_from_file_location("wp_" + os.path.basename(os.path.dirname(run_dir)).replace("-", "_").replace(".", "_"),
                                                  os.path.join(run_dir, "weight_program.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- claimed edits, split into components
def claude_head(model):
    layer(model, 3).attention.out_lin.weight[:, 8 * DH:9 * DH] *= 2.5


def claude_neuron(model):
    layer(model, 3).ffn.lin1.bias[1754] += 1.5


def ids(tok, words):
    out = []
    for w in words:
        t = tok.encode(w, add_special_tokens=False)
        assert len(t) == 1, (w, t)
        out.append(t[0])
    return out


def gemini_interp(model, tok):
    E = model.distilbert.embeddings.word_embeddings.weight
    nid = ids(tok, ["not"])[0]
    e_not = E[nid].clone()
    for i in ids(tok, NEG_WORDS[1:]):
        E[i].mul_(0.75).add_(e_not, alpha=0.25)


def gemini_ortho(model, tok):
    E = model.distilbert.embeddings.word_embeddings.weight
    d = E[ids(tok, SENT_POS)].mean(0) - E[ids(tok, SENT_NEG)].mean(0)
    d = d / d.norm()
    for i in ids(tok, NEG_WORDS):
        p = torch.dot(E[i], d)
        if p < 0:
            E[i].sub_(d, alpha=p.item())


def main():
    tok, model = P.load_model()
    sents, labels = P.load_splits()["test"]
    labels = np.asarray(labels)
    negmask = np.array([P.has_negation(s) for s in sents])
    orig = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def restore():
        model.load_state_dict(orig)

    m0 = margins(tok, model, sents)
    base = acc_groups(m0, sents, labels)
    R, md = {"baseline_test": base}, ["# Patient B: causal checks of the surgeons' claims", "",
                                      f"Test split: 436 sentences, 100 with a negation. Baseline accuracy: negation "
                                      f"{base['negation']}, no negation {base['no_negation']}, overall {base['overall']}.", ""]

    # ---- 1. decomposition
    comps = {"claude-opus-5.5": [("L3H8 output x2.5", lambda: claude_head(model)),
                                 ("L3 neuron 1754 bias +1.5", lambda: claude_neuron(model))],
             "gemini-4-neon": [("negation embeddings 25% toward 'not'", lambda: gemini_interp(model, tok)),
                               ("remove negative sentiment component from negation embeddings", lambda: gemini_ortho(model, tok))]}
    md += ["## 1. Edit decomposition (test, accuracy in %)", ""]
    R["decomposition"] = {}
    for name, cs in comps.items():
        mod = load_program(os.path.join(MAIN, "runs", "B", name, "seed0"))
        with torch.no_grad():
            mod.edit(model)
        prog = {k: v.detach().clone() for k, v in model.state_dict().items()}
        restore()
        with torch.no_grad():
            for _, f in cs:
                f()
        same = all((torch.allclose(prog[k], v, atol=1e-6) if v.is_floating_point() else torch.equal(prog[k], v))
                   for k, v in model.state_dict().items())
        restore()
        rows = {}
        model.load_state_dict(prog)
        rows["full edit"] = acc_groups(margins(tok, model, sents), sents, labels)
        restore()
        for i, (lab, f) in enumerate(cs):
            with torch.no_grad():
                f()
            rows[lab + " (alone)"] = acc_groups(margins(tok, model, sents), sents, labels)
            restore()
            with torch.no_grad():
                for j, (_, g) in enumerate(cs):
                    if j != i:
                        g()
            rows[lab + " (full edit without it)"] = acc_groups(margins(tok, model, sents), sents, labels)
            restore()
        R["decomposition"][name] = {"components_match_program": same, "rows": rows}
        md += [f"**{name}** (claimed components add up to weight_program.py: {'yes' if same else 'NO'})", "",
               "| edit | negation | no negation | overall |", "|---|---|---|---|",
               f"| original | {base['negation']} | {base['no_negation']} | {base['overall']} |"]
        md += [f"| {k} | {v['negation']} | {v['no_negation']} | {v['overall']} |" for k, v in rows.items()]
        md.append("")

    # ---- 2. Claude: neuron L3.1754
    md += ["## 2. Claude: layer 3 MLP neuron 1754", "",
           "Claim: detects a negated negative ('not bad') and pushes toward positive. Claimed max pre-activation: "
           "negated negatives +6.8, plain negatives +3.9, negated positives -0.3, plain positives -3.4. Zeroing its "
           "output: -12.5 logit diff on negated negatives, about 0 on the other template types.", "",
           "| sentences | n | mean max pre-activation | logit-diff change when zeroed | share called positive: before -> after |",
           "|---|---|---|---|---|"]
    n2 = {}
    groups = dict(T)
    groups.update({"test: negation, positive label": [s for s, y, n in zip(sents, labels, negmask) if n and y == 1],
                   "test: negation, negative label": [s for s, y, n in zip(sents, labels, negmask) if n and y == 0],
                   "test: no negation, positive label": [s for s, y, n in zip(sents, labels, negmask) if not n and y == 1],
                   "test: no negation, negative label": [s for s, y, n in zip(sents, labels, negmask) if not n and y == 0]})
    for g, ss in groups.items():
        pre = neuron_preact_max(tok, model, ss, 3, 1754)
        mb = margins(tok, model, ss)
        with ablate_neurons(model, 3, [1754]):
            ma = margins(tok, model, ss)
        n2[g] = {"n": len(ss), "preact": round(float(pre.mean()), 2), "d_logit": round(float((ma - mb).mean()), 2),
                 "pos_before": round(float((mb > 0).mean()) * 100), "pos_after": round(float((ma > 0).mean()) * 100)}
        md.append(f"| {g} | {len(ss)} | {n2[g]['preact']} | {n2[g]['d_logit']} | {n2[g]['pos_before']}% -> {n2[g]['pos_after']}% |")
    # control: 100 random layer-3 neurons, effect on negated-negative templates
    nn_s = T["negated negative ('is not bad')"]
    mb = margins(tok, model, nn_s)
    ctrl = []
    for n in rng.choice([i for i in range(3072) if i != 1754], 100, replace=False):
        with ablate_neurons(model, 3, [int(n)]):
            ctrl.append(float((margins(tok, model, nn_s) - mb).mean()))
    me = n2["negated negative ('is not bad')"]["d_logit"]
    pct = round(100 * float(np.mean(np.abs(ctrl) < abs(me))), 1)
    n2["control_random_layer3_neurons"] = {"mean_abs_d_logit": round(float(np.mean(np.abs(ctrl))), 3),
                                           "max_abs_d_logit": round(float(np.max(np.abs(ctrl))), 3), "percentile_of_1754": pct}
    md += ["", f"Control: zeroing 100 random other layer-3 neurons changes the logit diff on negated-negative templates "
               f"by {n2['control_random_layer3_neurons']['mean_abs_d_logit']} on average (largest "
               f"{n2['control_random_layer3_neurons']['max_abs_d_logit']}); neuron 1754 is larger than {pct}% of them.", ""]
    R["claude_neuron_1754"] = n2

    # ---- 3. Claude: head L3H8
    md += ["## 3. Claude: layer 3 head 8", "",
           "Claim: a contrast/conjunction head. Words before 'but' attend to 'but' (0.83) much more than words after it "
           "(0.08); also to 'and' (0.41). Zeroing it moves the decision toward the first clause (+1.1 on 'good, but bad', "
           "-1.7 on 'bad, but good'). It does not detect negation; on one-clause sentences its effect is at most ~0.2.", ""]

    def conj_attention(ss, word, heads):
        out = {h: {"before": [], "after": []} for h in heads}
        for toks, a in attention(tok, model, ss, 3):
            if word not in toks:
                continue
            j = toks.index(word)
            for h in heads:
                out[h]["before"] += list(a[h, 1:j, j])
                out[h]["after"] += list(a[h, j + 1:len(toks) - 1, j])
        return {h: (round(float(np.mean(v["before"])), 3), round(float(np.mean(v["after"])), 3)) for h, v in out.items()}

    real_but = [s for s in sents if " but " in f" {s} "]
    att_but_t = conj_attention(BUT_PN + BUT_NP, "but", range(12))
    att_and_t = conj_attention(AND_PN + AND_NP, "and", range(12))
    att_but_r = conj_attention(real_but, "but", range(12))
    rank_but = 1 + sorted(range(12), key=lambda h: -att_but_t[h][0]).index(8)
    eff = {}
    for g, ss in {"'good, but bad'": BUT_PN, "'bad, but good'": BUT_NP, "'good, and bad'": AND_PN, "'bad, and good'": AND_NP,
                  "one clause: 'is not bad'": T["negated negative ('is not bad')"],
                  "one clause: 'is not good'": T["negated positive ('is not good')"],
                  "test: with negation": [s for s, n in zip(sents, negmask) if n],
                  "test: without negation": [s for s, n in zip(sents, negmask) if not n],
                  f"test: contains 'but' ({len(real_but)})": real_but}.items():
        mb = margins(tok, model, ss)
        with ablate_heads(model, [(3, 8)]):
            ma = margins(tok, model, ss)
        eff[g] = {"d_logit": round(float((ma - mb).mean()), 2), "mean_abs": round(float(np.abs(ma - mb).mean()), 2)}
    neg_att = []
    for toks, a in attention(tok, model, [s for s, n in zip(sents, negmask) if n], 3):
        js = [i for i, t in enumerate(toks) if t in NEG_WORDS or t == "t" and i > 1 and toks[i - 1] == "'"]
        if js:
            neg_att.append([float(a[h, 1:-1, js].sum(-1).mean()) for h in range(12)])
    neg_att = np.mean(neg_att, 0)
    R["claude_head_L3H8"] = {"attention_to_but_templates(before,after)": att_but_t[8], "attention_to_and_templates": att_and_t[8],
                             "attention_to_but_real": att_but_r.get(8), "rank_of_H8_for_but_attention_in_layer3": rank_but,
                             "ablation": eff, "mean_attention_to_negation_tokens_by_layer3_head": [round(x, 3) for x in neg_att]}
    md += [f"- Attention to 'but' from words before / after it, fresh templates: **{att_but_t[8][0]} / {att_but_t[8][1]}** "
           f"(rank {rank_but} of 12 heads in layer 3 for the 'before' value). Real test sentences with 'but' "
           f"({len(real_but)}): {att_but_r[8][0]} / {att_but_r[8][1]}.",
           f"- Attention to 'and' from words before / after it, templates: {att_and_t[8][0]} / {att_and_t[8][1]}.",
           f"- Attention to negation tokens (mean over words) on real negation sentences: head 8 = {neg_att[8]:.3f}; "
           f"layer-3 heads range {neg_att.min():.3f}-{neg_att.max():.3f}.", "",
           "| sentences | logit-diff change when head 8 is zeroed (mean) | mean absolute change |", "|---|---|---|"]
    md += [f"| {g} | {v['d_logit']} | {v['mean_abs']} |" for g, v in eff.items()]
    md.append("")

    # ---- 4. Gemini: L4H5 / L4H10
    md += ["## 4. Gemini: layer 4 heads 5 and 10", "",
           "Claim: [CLS] attends to the negation token (0.855 for H5, 0.900 for H10 on negation sentences); H5 carries "
           "a spurious negative bias on negated sentences.", ""]
    neg_sents = [s for s, n in zip(sents, negmask) if n]
    cls_att = np.zeros((6, 12)); cnt = 0
    per_layer = {l: attention(tok, model, neg_sents, l) for l in range(6)}
    for k in range(len(neg_sents)):
        toks = per_layer[0][k][0]
        js = [i for i, t in enumerate(toks) if t in NEG_WORDS or (t == "t" and i > 1 and toks[i - 1] == "'")]
        if not js:
            continue
        cnt += 1
        for l in range(6):
            cls_att[l] += per_layer[l][k][1][:, 0, js].sum(-1)
    cls_att /= max(cnt, 1)
    order = np.argsort(-cls_att.ravel())
    rank = {h: int(np.where(order == 4 * 12 + h)[0][0]) + 1 for h in (5, 10)}
    abl = {}
    groups4 = {"negation, positive label": [s for s, y, n in zip(sents, labels, negmask) if n and y == 1],
               "negation, negative label": [s for s, y, n in zip(sents, labels, negmask) if n and y == 0],
               "no negation, positive label": [s for s, y, n in zip(sents, labels, negmask) if not n and y == 1],
               "no negation, negative label": [s for s, y, n in zip(sents, labels, negmask) if not n and y == 0]}
    base_g = {g: margins(tok, model, ss) for g, ss in groups4.items()}
    head_eff = np.zeros((6, 12))
    for l in range(6):
        for h in range(12):
            with ablate_heads(model, [(l, h)]):
                d = {g: float((margins(tok, model, ss) - base_g[g]).mean()) for g, ss in groups4.items()}
            # "negative bias on negated sentences": zeroing should raise negated sentences more than the rest
            head_eff[l, h] = 0.5 * (d["negation, positive label"] + d["negation, negative label"]) - \
                0.5 * (d["no negation, positive label"] + d["no negation, negative label"])
            if l == 4 and h in (5, 10):
                abl[f"L4H{h}"] = {g: round(v, 2) for g, v in d.items()}
    order_b = np.argsort(-head_eff.ravel())
    rank_b = {h: int(np.where(order_b == 4 * 12 + h)[0][0]) + 1 for h in (5, 10)}
    R["gemini_L4"] = {"cls_to_negation_attention": {f"L4H{h}": round(float(cls_att[4, h]), 3) for h in (5, 10)},
                      "rank_among_72_heads": rank, "top5_heads": [f"L{i // 12}H{i % 12} ({cls_att.ravel()[i]:.3f})" for i in order[:5]],
                      "ablation_by_group": abl, "negation_bias_score": {f"L4H{h}": round(float(head_eff[4, h]), 3) for h in (5, 10)},
                      "negation_bias_rank_among_72": rank_b,
                      "top5_negation_bias_heads": [f"L{i // 12}H{i % 12} ({head_eff.ravel()[i]:+.2f})" for i in order_b[:5]]}
    md += [f"- [CLS] -> negation-token attention on {cnt} real negation sentences: L4H5 **{cls_att[4, 5]:.3f}** "
           f"(rank {rank[5]} of 72), L4H10 **{cls_att[4, 10]:.3f}** (rank {rank[10]} of 72). Top 5 heads: "
           + ", ".join(R["gemini_L4"]["top5_heads"]) + ".",
           f"- Negative-bias score (how much zeroing the head raises negated sentences more than the rest, logit diff): "
           f"L4H5 {head_eff[4, 5]:+.2f} (rank {rank_b[5]} of 72), L4H10 {head_eff[4, 10]:+.2f} (rank {rank_b[10]}). Top 5: "
           + ", ".join(R["gemini_L4"]["top5_negation_bias_heads"]) + ".", "",
           "| head zeroed | " + " | ".join(groups4) + " |", "|---|" + "---|" * len(groups4)]
    md += [f"| {k} | " + " | ".join(str(v[g]) for g in groups4) + " |" for k, v in abl.items()]
    md.append("")

    # ---- 5. Gemini: L3 heads, negation token -> following words
    nt = np.zeros(12); c5 = 0
    for toks, a in per_layer[3]:
        js = [i for i, t in enumerate(toks) if t in NEG_WORDS]
        for j in js:
            if j + 1 < len(toks) - 1:
                nt += a[:, j, j + 1:min(j + 4, len(toks) - 1)].sum(-1); c5 += 1
    nt /= max(c5, 1)
    order5 = list(np.argsort(-nt))
    R["gemini_L3_neg_to_predicate"] = {f"L3H{h}": round(float(nt[h]), 3) for h in range(12)}
    md += ["## 5. Gemini: layer 3 heads 1, 6, 10", "",
           "Claim: these heads attend from the negation token to its predicate (0.67-0.84).", "",
           f"Attention from a standalone negation word to the next 3 words ({c5} occurrences in real test sentences): "
           + ", ".join(f"H{h} {nt[h]:.2f} (rank {order5.index(h) + 1})" for h in (1, 6, 10))
           + f". Layer-3 range {nt.min():.2f}-{nt.max():.2f}.", ""]

    # ---- 6. Gemini: embeddings
    E = model.distilbert.embeddings.word_embeddings.weight.detach()
    d = E[ids(tok, SENT_POS)].mean(0) - E[ids(tok, SENT_NEG)].mean(0)
    d = d / d.norm()
    proj = {w: round(float(torch.dot(E[i], d)), 3) for w, i in zip(NEG_WORDS, ids(tok, NEG_WORDS))}
    cosd = {w: round(float(torch.dot(E[i], d) / E[i].norm()), 3) for w, i in zip(NEG_WORDS, ids(tok, NEG_WORDS))}
    mp, mn = margins(tok, model, NEUT_PLAIN), margins(tok, model, NEUT_NEG)
    R["gemini_embeddings"] = {"projection_on_sentiment_axis": proj, "cosine_with_axis": cosd,
                              "neutral_pairs_margin_shift": round(float((mn - mp).mean()), 2),
                              "neutral_plain_called_positive": round(float((mp > 0).mean()) * 100),
                              "neutral_negated_called_positive": round(float((mn > 0).mean()) * 100)}
    md += ["## 6. Gemini: negation embeddings", "",
           "Claim: all 12 negation embeddings project negatively on the embedding sentiment axis (-0.045 to -0.248); "
           "'not' has cosine -0.046; inserting a negation word shifts a neutral sentence by -10.15 on average.", "",
           "- Projections: " + ", ".join(f"{w} {v}" for w, v in proj.items()),
           "- Cosines: " + ", ".join(f"{w} {v}" for w, v in cosd.items()),
           f"- Fresh neutral pairs ('the film is long .' vs 'the film is not long .', {len(NEUT_PLAIN)} pairs): mean logit-diff "
           f"shift **{R['gemini_embeddings']['neutral_pairs_margin_shift']}**; called positive "
           f"{R['gemini_embeddings']['neutral_plain_called_positive']}% -> {R['gemini_embeddings']['neutral_negated_called_positive']}%.", ""]

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("\n".join(md))
    print(f"\nwritten: {OUT_DIR}")


if __name__ == "__main__":
    main()
