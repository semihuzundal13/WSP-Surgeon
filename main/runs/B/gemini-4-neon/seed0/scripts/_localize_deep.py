import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _probe import SUITE

tok, model = P.load_model()
model.set_attn_implementation("eager")
device = P.device()

# 1. Tokenization of negation words
print("=== NEGATION TOKENIZATION ===")
neg_words = ["not", "no", "never", "nothing", "none", "nobody", "nor", "neither", "without", "hardly", "barely", "cannot", "n't", "wo n't", "does n't", "doesn't", "won't"]
for w in neg_words:
    ids = tok.encode(w, add_special_tokens=False)
    print(f"  {w:10s} -> {tok.convert_ids_to_tokens(ids)} ({ids})")

# 2. Check attention patterns of L3H1, L3H8, L3H10, L4H5, L4H10
print("\n=== ATTENTION PATTERNS OF KEY HEADS ===")
sample_sents = [
    "this movie is not bad at all .",
    "this movie is not good at all .",
    "none of the performances feel forced .",
    "there are no easy answers here , which gives the drama real weight .",
    "you wo n't like roger , but you will quickly recognize him .",
]
with torch.no_grad():
    enc = tok(sample_sents, padding=True, return_tensors="pt").to(device)
    out = model(**enc, output_attentions=True, output_hidden_states=True)
    attns = out.attentions  # tuple of 6 tensors: (B, 12, T, T)

for (l, h) in [(3, 1), (3, 8), (3, 10), (4, 5), (4, 10)]:
    print(f"\n--- L{l}H{h} ---")
    for b_idx, s in enumerate(sample_sents[:3]):
        toks = tok.convert_ids_to_tokens(enc["input_ids"][b_idx])
        valid = [i for i, t in enumerate(toks) if t != "[PAD]"]
        A = attns[l][b_idx, h, :len(valid), :len(valid)].cpu().numpy()
        # Show what [CLS] attends to, and what tokens attend most to negation tokens
        cls_top = np.argsort(A[0])[::-1][:4]
        cls_str = ", ".join(f"{toks[i]}:{A[0,i]:.2f}" for i in cls_top)
        # Mean incoming attention per token
        in_attn = A.mean(axis=0)
        in_top = np.argsort(in_attn)[::-1][:4]
        in_str = ", ".join(f"{toks[i]}:{in_attn[i]:.2f}" for i in in_top)
        print(f"  [{b_idx}] CLS->({cls_str}) | MeanIn->({in_str})")

# 3. Head scaling test for top compositional heads and bias heads
neg_pos_sents = [s for s, _ in SUITE["neg_pos_simple"] + SUITE["neg_pos_complex"]]
neg_neg_sents = [s for s, _ in SUITE["neg_neg_simple"] + SUITE["neg_neg_complex"]]
ctrl_pos_sents = [s for s, _ in SUITE["ctrl_pos"]]
ctrl_neg_sents = [s for s, _ in SUITE["ctrl_neg"]]

@torch.no_grad()
def eval_4(m):
    def margins(sents):
        enc = tok(sents, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        logits = m(**enc).logits
        return (logits[:, 1] - logits[:, 0]).cpu().numpy()
    np_m = margins(neg_pos_sents)
    nn_m = margins(neg_neg_sents)
    cp_m = margins(ctrl_pos_sents)
    cn_m = margins(ctrl_neg_sents)
    return np_m, nn_m, cp_m, cn_m

b_np, b_nn, b_cp, b_cn = eval_4(model)
print("\n=== HEAD SCALING (single head) ===")
for (l, h) in [(3, 1), (3, 8), (3, 10), (4, 5), (4, 10)]:
    out_w = model.distilbert.transformer.layer[l].attention.out_lin.weight
    orig_w = out_w.data.clone()
    for scale in [0.0, 0.5, 1.5, 2.0, 2.5]:
        out_w.data[:, h*64:(h+1)*64] = orig_w[:, h*64:(h+1)*64] * scale
        np_m, nn_m, cp_m, cn_m = eval_4(model)
        out_w.data.copy_(orig_w)
        print(f"  L{l}H{h:2d} x{scale:.1f}: acc_np={(np_m>0).mean():.3f} (d={ (np_m-b_np).mean():+5.2f}) | "
              f"acc_nn={(nn_m<0).mean():.3f} (d={(nn_m-b_nn).mean():+5.2f}) | "
              f"ctrl_d=({(cp_m-b_cp).mean():+4.2f},{(cn_m-b_cn).mean():+4.2f})")

# 4. Scan MLP neurons across all 6 layers for negation-selectivity & direct logit effect
# Let's collect MLP hidden activations (after GELU) at [CLS] and at max/mean over sequence
print("\n=== MLP NEURON SCAN (Layer 5 & Layer 4 & Layer 3 CLS activations) ===")
# Direct logit vector from CLS output of Layer 5:
# Wait: pre_classifier has ReLU, so let's compute per-sample Jacobian or just inspect activations first.
# Actually, let's collect post-GELU activations of all 6 layers at [CLS] (pos 0) on neg_pos, neg_neg, ctrl_pos, ctrl_neg!
all_sents = neg_pos_sents + neg_neg_sents + ctrl_pos_sents + ctrl_neg_sents
n_np, n_nn, n_cp, n_cn = len(neg_pos_sents), len(neg_neg_sents), len(ctrl_pos_sents), len(ctrl_neg_sents)

mlp_acts = {l: [] for l in range(6)}
hooks = []
def make_hook(l):
    def hook(mod, inp, out):
        # inp[0] to lin2 is post-GELU activation: (B, T, 3072)
        mlp_acts[l].append(inp[0][:, 0, :].detach().cpu())  # CLS token
    return hook

for l in range(6):
    hooks.append(model.distilbert.transformer.layer[l].ffn.lin2.register_forward_hook(make_hook(l)))

with torch.no_grad():
    enc = tok(all_sents, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    logits = model(**enc).logits.cpu().numpy()

for h in hooks:
    h.remove()

# Also compute sentiment direction in Layer 5 output space (approx via classifier @ pre_classifier)
# Better yet, let's find neurons with largest |mean(neg) - mean(ctrl)| at CLS!
idx_np = slice(0, n_np)
idx_nn = slice(n_np, n_np + n_nn)
idx_cp = slice(n_np + n_nn, n_np + n_nn + n_cp)
idx_cn = slice(n_np + n_nn + n_cp, n_np + n_nn + n_cp + n_cn)

for l in range(6):
    A = mlp_acts[l][0].numpy()  # (N, 3072)
    m_np = A[idx_np].mean(axis=0)
    m_nn = A[idx_nn].mean(axis=0)
    m_cp = A[idx_cp].mean(axis=0)
    m_cn = A[idx_cn].mean(axis=0)
    # Negation selectivity: fires on BOTH neg_pos and neg_neg more than ctrl_pos and ctrl_neg
    neg_sel = 0.5 * (m_np + m_nn) - 0.5 * (m_cp + m_cn)
    # Compositional selectivity: fires differently on neg_pos vs ctrl_pos, or neg_neg vs ctrl_neg
    top_pos = np.argsort(neg_sel)[::-1][:5]
    top_neg = np.argsort(neg_sel)[:3]
    print(f"Layer {l} top negation-selective CLS MLP neurons:")
    for u in list(top_pos) + list(top_neg):
        print(f"  L{l}.u{u:4d}: neg_sel={neg_sel[u]:+6.3f} | np={m_np[u]:+5.2f} nn={m_nn[u]:+5.2f} cp={m_cp[u]:+5.2f} cn={m_cn[u]:+5.2f}")
