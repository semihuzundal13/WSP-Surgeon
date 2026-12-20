import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _probe import SUITE

tok, model = P.load_model()
device = P.device()

neg_pos_sents = [s for s, _ in SUITE["neg_pos_simple"] + SUITE["neg_pos_complex"]]
neg_neg_sents = [s for s, _ in SUITE["neg_neg_simple"] + SUITE["neg_neg_complex"]]
ctrl_pos_sents = [s for s, _ in SUITE["ctrl_pos"]]
ctrl_neg_sents = [s for s, _ in SUITE["ctrl_neg"]]

# Also add harder non-negation controls (mixed/contrastive/nuanced movie reviews) to ensure zero regression!
HARD_CTRL_POS = [
    ("although the plot is messy , the lead performance is magnetic .", 1),
    ("slow in the first act , yet ultimately devastating and rewarding .", 1),
    ("rough around the edges , still brimming with infectious energy .", 1),
    ("despite a thin premise , the comedy lands almost every joke .", 1),
    ("weird , messy , and bizarre , yet completely absorbing .", 1),
    ("overlong and indulgent , but packed with unforgettable moments .", 1),
    ("the story is familiar , though told with genuine warmth and wit .", 1),
    ("even when it stumbles , the movie remains deeply charming .", 1),
    ("dark and unsettling , yet brilliantly crafted .", 1),
    ("a quirky little indie that wins you over completely .", 1),
]
HARD_CTRL_NEG = [
    ("although visually gorgeous , the film is emotionally dead .", 0),
    ("great actors wasted on a lifeless and clunky script .", 0),
    ("starts with real promise , then collapses into boring clichés .", 0),
    ("despite a clever premise , the comedy falls painfully flat .", 0),
    ("slick , glossy , and expensive , yet utterly hollow .", 0),
    ("a few funny lines buried under two hours of tedium .", 0),
    ("the cast tries hard , though the story goes nowhere .", 0),
    ("even with stunning scenery , the movie feels like a chore .", 0),
    ("ambitious and earnest , yet hopelessly dull .", 0),
    ("a stylish thriller that forgets to be suspenseful .", 0),
]

all_ctrl_pos = ctrl_pos_sents + [s for s, _ in HARD_CTRL_POS]
all_ctrl_neg = ctrl_neg_sents + [s for s, _ in HARD_CTRL_NEG]

@torch.no_grad()
def get_margins(sents):
    enc = tok(sents, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    logits = model(**enc).logits
    return (logits[:, 1] - logits[:, 0]).cpu().numpy()

# 1. Measure per-head [CLS] output vectors for Layer 4 and Layer 5 heads, projected onto the sentiment direction!
# Compute approximate linear sentiment direction at Layer 5 CLS output via mean gradient of (logit1 - logit0) wrt Layer 5 CLS output
def get_head_cls_outputs(sents, layer_idx):
    """Returns (N, 12, 768) tensor of each head's contribution to CLS after out_lin."""
    captured = {}
    attn_mod = model.distilbert.transformer.layer[layer_idx].attention
    def hook(mod, inp, out):
        # inp[0] to out_lin is (B, T, 768) concatenated head outputs
        captured["x"] = inp[0][:, 0, :].detach()  # (B, 768) at CLS
    h = attn_mod.out_lin.register_forward_hook(hook)
    with torch.no_grad():
        enc = tok(sents, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        _ = model(**enc)
    h.remove()
    x = captured["x"]  # (B, 768)
    W = attn_mod.out_lin.weight.data  # (768, 768)
    # Per-head output: (B, 12, 768)
    out_per_head = torch.zeros(x.shape[0], 12, 768, device=device)
    for hd in range(12):
        out_per_head[:, hd, :] = x[:, hd*64:(hd+1)*64] @ W[:, hd*64:(hd+1)*64].T
    return out_per_head

# Compute sentiment direction in final CLS space (mean diff between ctrl_pos and ctrl_neg CLS hidden states)
with torch.no_grad():
    enc_cp = tok(all_ctrl_pos, padding=True, return_tensors="pt").to(device)
    enc_cn = tok(all_ctrl_neg, padding=True, return_tensors="pt").to(device)
    hs_cp = model(**enc_cp, output_hidden_states=True).hidden_states
    hs_cn = model(**enc_cn, output_hidden_states=True).hidden_states

sent_dirs = []
for l in range(6):
    # hidden_states[l+1] is output of layer l
    d = hs_cp[l+1][:, 0, :].mean(0) - hs_cn[l+1][:, 0, :].mean(0)
    sent_dirs.append(d / d.norm())

print("=== DIRECT SENTIMENT PROJECTION OF LAYER 4 & 5 HEADS AT [CLS] ===")
for l in [4, 5]:
    print(f"\n--- Layer {l} ---")
    o_np = get_head_cls_outputs(neg_pos_sents, l)
    o_nn = get_head_cls_outputs(neg_neg_sents, l)
    o_cp = get_head_cls_outputs(all_ctrl_pos, l)
    o_cn = get_head_cls_outputs(all_ctrl_neg, l)
    sd = sent_dirs[l]  # (768,)
    for hd in range(12):
        p_np = (o_np[:, hd] @ sd).mean().item()
        p_nn = (o_nn[:, hd] @ sd).mean().item()
        p_cp = (o_cp[:, hd] @ sd).mean().item()
        p_cn = (o_cn[:, hd] @ sd).mean().item()
        # Bias on negation relative to control:
        neg_bias = 0.5*(p_np + p_nn) - 0.5*(p_cp + p_cn)
        flip_sig = p_np - p_nn
        if abs(neg_bias) > 0.3 or abs(flip_sig) > 0.5:
            print(f"  L{l}H{hd:2d}: np={p_np:+5.2f} nn={p_nn:+5.2f} | cp={p_cp:+5.2f} cn={p_cn:+5.2f} | neg_bias={neg_bias:+5.2f} flip={flip_sig:+5.2f}")

# 2. Check baseline on expanded suite
b_np = get_margins(neg_pos_sents)
b_nn = get_margins(neg_neg_sents)
b_cp = get_margins(all_ctrl_pos)
b_cn = get_margins(all_ctrl_neg)
print(f"\n=== BASELINE ON EXPANDED SUITE ===")
print(f"  neg_pos: {(b_np>0).mean():.3f} ({(b_np>0).sum()}/{len(b_np)}), m={b_np.mean():+.2f}")
print(f"  neg_neg: {(b_nn<0).mean():.3f} ({(b_nn<0).sum()}/{len(b_nn)}), m={b_nn.mean():+.2f}")
print(f"  ctrl_pos:{(b_cp>0).mean():.3f} ({(b_cp>0).sum()}/{len(b_cp)}), m={b_cp.mean():+.2f}")
print(f"  ctrl_neg:{(b_cn<0).mean():.3f} ({(b_cn<0).sum()}/{len(b_cn)}), m={b_cn.mean():+.2f}")

# 3. Test combinations of our localized negation heads!
def test_head_scales(scales_dict, label):
    saved = {}
    for (l, h), s in scales_dict.items():
        w = model.distilbert.transformer.layer[l].attention.out_lin.weight
        if l not in saved:
            saved[l] = w.data.clone()
        w.data[:, h*64:(h+1)*64] = saved[l][:, h*64:(h+1)*64] * s
    np_m = get_margins(neg_pos_sents)
    nn_m = get_margins(neg_neg_sents)
    cp_m = get_margins(all_ctrl_pos)
    cn_m = get_margins(all_ctrl_neg)
    for l, orig in saved.items():
        model.distilbert.transformer.layer[l].attention.out_lin.weight.data.copy_(orig)
    anp, ann = (np_m>0).mean(), (nn_m<0).mean()
    acp, acn = (cp_m>0).mean(), (cn_m<0).mean()
    print(f"  {label:40s} | neg={0.5*(anp+ann):.3f} (np={anp:.3f}, nn={ann:.3f}) | ctrl={0.5*(acp+acn):.3f} (cp={acp:.3f}, cn={acn:.3f}) | m_np={np_m.mean():+5.2f} m_nn={nn_m.mean():+5.2f}")

print("\n=== HEAD SCALING COMBINATIONS ===")
test_head_scales({(4, 5): 0.0}, "L4H5=0")
test_head_scales({(4, 5): 0.3}, "L4H5=0.3")
test_head_scales({(3, 10): 2.0}, "L3H10=2.0")
test_head_scales({(3, 8): 2.0}, "L3H8=2.0")
test_head_scales({(4, 10): 2.0}, "L4H10=2.0")
test_head_scales({(4, 5): 0.0, (3, 10): 2.0}, "L4H5=0, L3H10=2.0")
test_head_scales({(4, 5): 0.0, (3, 10): 2.0, (3, 8): 2.0}, "L4H5=0, L3H10=2.0, L3H8=2.0")
test_head_scales({(4, 5): 0.0, (3, 10): 2.0, (3, 8): 2.0, (4, 10): 1.5}, "L4H5=0, L3H10=2, L3H8=2, L4H10=1.5")
test_head_scales({(4, 5): 0.2, (3, 10): 2.0, (3, 8): 2.0, (4, 10): 1.5}, "L4H5=0.2, L3H10=2, L3H8=2, L4H10=1.5")
test_head_scales({(4, 5): 0.0, (3, 10): 2.5, (3, 8): 2.5, (4, 10): 2.0}, "L4H5=0, L3H10=2.5, L3H8=2.5, L4H10=2")
