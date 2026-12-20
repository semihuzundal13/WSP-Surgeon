import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _probe import SUITE

tok, model = P.load_model()
model.set_attn_implementation("eager")
device = P.device()

# Sentences with clear (neg_token, predicate) pairs
PAIRS = [
    ("this movie is not bad at all .", "not", "bad"),
    ("this movie is not good at all .", "not", "good"),
    ("none of the performances feel forced .", "none", "forced"),
    ("the ending is not dull at all .", "not", "dull"),
    ("it is never boring .", "never", "boring"),
    ("it is never funny .", "never", "funny"),
    ("there is no slow moment here .", "no", "slow"),
    ("the film is neither funny nor moving .", "neither", "funny"),
    ("made without any charm .", "without", "charm"),
    ("it is hardly entertaining .", "hardly", "entertaining"),
]

with torch.no_grad():
    enc = tok([s for s, _, _ in PAIRS], padding=True, return_tensors="pt").to(device)
    out = model(**enc, output_attentions=True, output_hidden_states=True)
    attns = out.attentions  # 6 x (B, 12, T, T)

# Find token indices
cls_to_neg = np.zeros((6, 12))
neg_to_pred = np.zeros((6, 12))
pred_to_neg = np.zeros((6, 12))

for b, (s, neg_w, pred_w) in enumerate(PAIRS):
    toks = tok.convert_ids_to_tokens(enc["input_ids"][b])
    neg_i = toks.index(neg_w)
    pred_i = toks.index(pred_w)
    for l in range(6):
        A = attns[l][b].cpu().numpy()  # (12, T, T)
        cls_to_neg[l] += A[:, 0, neg_i] / len(PAIRS)
        neg_to_pred[l] += A[:, neg_i, pred_i] / len(PAIRS)
        pred_to_neg[l] += A[:, pred_i, neg_i] / len(PAIRS)

print("=== TOP HEADS: [CLS] -> neg_token ===")
flat = [(cls_to_neg[l, h], l, h) for l in range(6) for h in range(12)]
for val, l, h in sorted(flat, reverse=True)[:10]:
    print(f"  L{l}H{h:2d}: {val:.3f}")

print("\n=== TOP HEADS: neg_token -> predicate ===")
flat = [(neg_to_pred[l, h], l, h) for l in range(6) for h in range(12)]
for val, l, h in sorted(flat, reverse=True)[:10]:
    print(f"  L{l}H{h:2d}: {val:.3f}")

print("\n=== TOP HEADS: predicate -> neg_token ===")
flat = [(pred_to_neg[l, h], l, h) for l in range(6) for h in range(12)]
for val, l, h in sorted(flat, reverse=True)[:10]:
    print(f"  L{l}H{h:2d}: {val:.3f}")

# Now test scaling ALL 72 heads individually at scale=2.0 and scale=0.0 on the 2D metrics:
# d_flip = d_np - d_nn (positive means BETTER compositional flip!)
# d_bias = 0.5*(d_np + d_nn) - 0.5*(d_cp + d_cn) (positive means LESS negative bias on negation!)
neg_pos_sents = [s for s, _ in SUITE["neg_pos_simple"] + SUITE["neg_pos_complex"]]
neg_neg_sents = [s for s, _ in SUITE["neg_neg_simple"] + SUITE["neg_neg_complex"]]
ctrl_pos_sents = [s for s, _ in SUITE["ctrl_pos"]]
ctrl_neg_sents = [s for s, _ in SUITE["ctrl_neg"]]

@torch.no_grad()
def get_margins(sents):
    enc = tok(sents, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    logits = model(**enc).logits
    return (logits[:, 1] - logits[:, 0]).cpu().numpy()

# Switch back to sdpa for speed
model.set_attn_implementation("sdpa")
b_np, b_nn, b_cp, b_cn = map(get_margins, [neg_pos_sents, neg_neg_sents, ctrl_pos_sents, ctrl_neg_sents])

print("\n=== HEAD AMPLIFICATION SCAN (scale=2.0, all 72 heads) ===")
amp_res = []
for l in range(6):
    out_w = model.distilbert.transformer.layer[l].attention.out_lin.weight
    orig_w = out_w.data.clone()
    for h in range(12):
        out_w.data[:, h*64:(h+1)*64] = orig_w[:, h*64:(h+1)*64] * 2.0
        np_m = get_margins(neg_pos_sents)
        nn_m = get_margins(neg_neg_sents)
        cp_m = get_margins(ctrl_pos_sents)
        cn_m = get_margins(ctrl_neg_sents)
        out_w.data.copy_(orig_w)
        d_np = (np_m - b_np).mean()
        d_nn = (nn_m - b_nn).mean()
        d_cp = (cp_m - b_cp).mean()
        d_cn = (cn_m - b_cn).mean()
        d_flip = d_np - d_nn
        acc_neg = 0.5 * ((np_m > 0).mean() + (nn_m < 0).mean())
        acc_ctrl = 0.5 * ((cp_m > 0).mean() + (cn_m < 0).mean())
        amp_res.append((acc_neg, d_flip, l, h, d_np, d_nn, d_cp, d_cn, (np_m>0).mean(), (nn_m<0).mean(), acc_ctrl))

print("Top 10 heads by acc_neg at scale=2.0 (baseline acc_neg=0.890):")
for r in sorted(amp_res, key=lambda x: (x[0], x[1]), reverse=True)[:10]:
    an, df, l, h, dnp, dnn, dcp, dcn, anp, ann, ac = r
    print(f"  L{l}H{h:2d} x2.0: acc_neg={an:.3f} (np={anp:.3f}, nn={ann:.3f}) ctrl={ac:.3f} | d_flip={df:+5.2f} | d_np={dnp:+5.2f} d_nn={dnn:+5.2f} d_cp={dcp:+4.2f} d_cn={dcn:+4.2f}")

# Also test ablating top negation-selective MLP neurons from Layers 2, 3, 4, 5!
print("\n=== TEST ABLATING NEGATION-SELECTIVE MLP NEURONS ===")
cand_neurons = [
    (2, 2913), (2, 1123), (2, 38),
    (3, 2795), (3, 430), (3, 1908), (3, 903),
    (4, 1933), (4, 2911), (4, 2249), (4, 2559), (4, 1803), (4, 2840), (4, 1505),
    (5, 1815), (5, 315), (5, 480), (5, 862), (5, 2211), (5, 93),
]
for l, u in cand_neurons:
    lin2_w = model.distilbert.transformer.layer[l].ffn.lin2.weight
    orig_col = lin2_w.data[:, u].clone()
    lin2_w.data[:, u] = 0.0
    np_m = get_margins(neg_pos_sents)
    nn_m = get_margins(neg_neg_sents)
    cp_m = get_margins(ctrl_pos_sents)
    cn_m = get_margins(ctrl_neg_sents)
    lin2_w.data[:, u].copy_(orig_col)
    d_np, d_nn = (np_m - b_np).mean(), (nn_m - b_nn).mean()
    d_cp, d_cn = (cp_m - b_cp).mean(), (cn_m - b_cn).mean()
    if abs(d_np) > 0.05 or abs(d_nn) > 0.05:
        print(f"  L{l}.u{u:4d} x0: acc_np={(np_m>0).mean():.3f} acc_nn={(nn_m<0).mean():.3f} | d_np={d_np:+5.2f} d_nn={d_nn:+5.2f} | d_cp={d_cp:+4.2f} d_cn={d_cn:+4.2f}")
