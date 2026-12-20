import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _probe import SUITE

tok, model = P.load_model()
device = P.device()

# 1. Test spurious negative bias on neutral sentences with negation words
NEUTRAL_PAIRS = [
    ("this is a film .", "this is not a film ."),
    ("there are answers here .", "there are no answers here ."),
    ("it happens in the city .", "it never happens in the city ."),
    ("there is something in the room .", "there is nothing in the room ."),
    ("all of them are related .", "none of them are related ."),
    ("someone is at the door .", "nobody is at the door ."),
    ("both the actor and the director arrived .", "neither the actor nor the director arrived ."),
    ("it was made with a script .", "it was made without a script ."),
    ("it is a sequel .", "it is hardly a sequel ."),
    ("it is a comedy .", "it is barely a comedy ."),
    ("you can see it .", "you cannot see it ."),
    ("you will see him .", "you wo n't see him ."),
    ("he does go there .", "he does n't go there ."),
]

@torch.no_grad()
def get_margins(m, sents):
    enc = tok(sents, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    logits = m(**enc).logits
    return (logits[:, 1] - logits[:, 0]).cpu().numpy()

print("=== NEUTRAL PAIRS (margin = pos - neg) ===")
m_pos = get_margins(model, [a for a, b in NEUTRAL_PAIRS])
m_neg = get_margins(model, [b for a, b in NEUTRAL_PAIRS])
for (a, b), mp, mn in zip(NEUTRAL_PAIRS, m_pos, m_neg):
    print(f"  {mp:+6.2f} -> {mn:+6.2f} (delta={mn-mp:+6.2f}) | {b}")
print(f"MEAN neutral: {m_pos.mean():+.2f} -> {m_neg.mean():+.2f} (mean delta={ (m_neg - m_pos).mean():+.2f})")

# 2. Check minimal pairs: pos_adj -> not pos_adj, neg_adj -> not neg_adj
POS_ADJS = ["good", "great", "funny", "entertaining", "moving", "clever", "engaging", "charming", "brilliant", "enjoyable", "interesting", "satisfying"]
NEG_ADJS = ["bad", "boring", "terrible", "dull", "cheesy", "predictable", "awful", "slow", "forced", "weak", "tedious", "forgettable"]

m_p = get_margins(model, [f"this movie is {w} ." for w in POS_ADJS])
m_np = get_margins(model, [f"this movie is not {w} ." for w in POS_ADJS])
m_n = get_margins(model, [f"this movie is {w} ." for w in NEG_ADJS])
m_nn = get_margins(model, [f"this movie is not {w} ." for w in NEG_ADJS])

print("\n=== ADJECTIVE FLIP ASYMMETRY ===")
print(f"pos adj:      {m_p.mean():+.2f}  ->  not pos adj: {m_np.mean():+.2f}  (flip delta = {(m_np - m_p).mean():+.2f})")
print(f"neg adj:      {m_n.mean():+.2f}  ->  not neg adj: {m_nn.mean():+.2f}  (flip delta = {(m_nn - m_n).mean():+.2f})")
for w, a, b in zip(NEG_ADJS, m_n, m_nn):
    print(f"  {w:12s}: {a:+6.2f} -> not {w:12s}: {b:+6.2f}")

# 3. Scan all 72 attention heads by zeroing each head's contribution to out_lin
# In DistilBERT, attention output before out_lin is (B, T, 768) split into 12 heads of 64 dims.
# Zeroing columns [h*64:(h+1)*64] of out_lin.weight cleanly ablates head h!
print("\n=== HEAD ABLATION SCAN (72 heads) ===")
neg_pos_sents = [s for s, _ in SUITE["neg_pos_simple"] + SUITE["neg_pos_complex"]]
neg_neg_sents = [s for s, _ in SUITE["neg_neg_simple"] + SUITE["neg_neg_complex"]]
ctrl_pos_sents = [s for s, _ in SUITE["ctrl_pos"]]
ctrl_neg_sents = [s for s, _ in SUITE["ctrl_neg"]]
neut_neg_sents = [b for _, b in NEUTRAL_PAIRS]
neut_base_sents = [a for a, _ in NEUTRAL_PAIRS]

base_np = get_margins(model, neg_pos_sents)
base_nn = get_margins(model, neg_neg_sents)
base_cp = get_margins(model, ctrl_pos_sents)
base_cn = get_margins(model, ctrl_neg_sents)
base_neut_delta = (get_margins(model, neut_neg_sents) - get_margins(model, neut_base_sents)).mean()

base_acc_np = (base_np > 0).mean()
base_acc_nn = (base_nn < 0).mean()
base_acc_cp = (base_cp > 0).mean()
base_acc_cn = (base_cn < 0).mean()
print(f"Baseline: neg_pos_acc={base_acc_np:.3f} (m={base_np.mean():+.2f}), neg_neg_acc={base_acc_nn:.3f} (m={base_nn.mean():+.2f}), "
      f"ctrl_pos_m={base_cp.mean():+.2f}, ctrl_neg_m={base_cn.mean():+.2f}, neut_neg_delta={base_neut_delta:+.2f}")

results = []
for layer_idx in range(6):
    out_w = model.distilbert.transformer.layer[layer_idx].attention.out_lin.weight
    orig_w = out_w.data.clone()
    for head_idx in range(12):
        out_w.data[:, head_idx*64:(head_idx+1)*64] = 0.0
        np_m = get_margins(model, neg_pos_sents)
        nn_m = get_margins(model, neg_neg_sents)
        cp_m = get_margins(model, ctrl_pos_sents)
        cn_m = get_margins(model, ctrl_neg_sents)
        nd = (get_margins(model, neut_neg_sents) - get_margins(model, neut_base_sents)).mean()
        # Restore
        out_w.data.copy_(orig_w)
        
        d_np = (np_m - base_np).mean()
        d_nn = (nn_m - base_nn).mean()
        d_cp = (cp_m - base_cp).mean()
        d_cn = (cn_m - base_cn).mean()
        d_nd = nd - base_neut_delta
        acc_np = (np_m > 0).mean()
        acc_nn = (nn_m < 0).mean()
        acc_ctrl = 0.5 * ((cp_m > 0).mean() + (cn_m < 0).mean())
        results.append((layer_idx, head_idx, d_np, d_nn, d_cp, d_cn, d_nd, acc_np, acc_nn, acc_ctrl))

print("\nTop heads where ablation REDUCES spurious neutral negation bias (d_nd > 0) or IMPROVES neg_pos:")
results.sort(key=lambda x: x[6], reverse=True)
for r in results[:15]:
    l, h, d_np, d_nn, d_cp, d_cn, d_nd, a_np, a_nn, a_c = r
    print(f"  L{l}H{h:2d}: d_neut_neg={d_nd:+5.2f} | d_np={d_np:+5.2f} d_nn={d_nn:+5.2f} d_cp={d_cp:+5.2f} d_cn={d_cn:+5.2f} | acc_np={a_np:.3f} acc_nn={a_nn:.3f} acc_ctrl={a_c:.3f}")

print("\nTop heads where ablation HURTS negation flip (most negative d_nd or big drop in acc_np/acc_nn):")
results.sort(key=lambda x: (x[7] + x[8]))
for r in results[:10]:
    l, h, d_np, d_nn, d_cp, d_cn, d_nd, a_np, a_nn, a_c = r
    print(f"  L{l}H{h:2d}: d_neut_neg={d_nd:+5.2f} | d_np={d_np:+5.2f} d_nn={d_nn:+5.2f} d_cp={d_cp:+5.2f} d_cn={d_cn:+5.2f} | acc_np={a_np:.3f} acc_nn={a_nn:.3f} acc_ctrl={a_c:.3f}")
