import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _probe import SUITE
from _analyze_ov import HARD_CTRL_POS, HARD_CTRL_NEG

tok, model = P.load_model()
device = P.device()

neg_pos_sents = [s for s, _ in SUITE["neg_pos_simple"] + SUITE["neg_pos_complex"]]
neg_neg_sents = [s for s, _ in SUITE["neg_neg_simple"] + SUITE["neg_neg_complex"]]
ctrl_pos_sents = [s for s, _ in SUITE["ctrl_pos"]] + [s for s, _ in HARD_CTRL_POS]
ctrl_neg_sents = [s for s, _ in SUITE["ctrl_neg"]] + [s for s, _ in HARD_CTRL_NEG]

NEG_TOK_SET = {"not", "no", "never", "nothing", "none", "nobody", "nor", "neither", "without", "hardly", "barely", "cannot", "n", "doesn", "won", "didn", "isn", "aren", "wasn", "weren", "couldn", "wouldn", "shouldn", "haven", "hasn", "hadn"}

# 1. Extract Layer 3 output hidden states (input to Layer 4) for negation tokens vs non-negation tokens
# Use a small clean set of neutral sentences to define d_neg (so d_neg has ZERO sentiment contamination!)
NEUT_NEG_SENTS = [
    "this is not a film .",
    "there are no answers here .",
    "it never happens in the city .",
    "there is nothing in the room .",
    "none of them are related .",
    "nobody is at the door .",
    "neither the actor nor the director arrived .",
    "it was made without a script .",
    "it is hardly a sequel .",
    "it is barely a comedy .",
    "you cannot see it .",
    "you wo n't see him .",
    "he does n't go there .",
    "she did n't say anything .",
    "they ca n't stay long .",
]
NEUT_BASE_SENTS = [
    "this is a film .",
    "there are answers here .",
    "it happens in the city .",
    "there is something in the room .",
    "all of them are related .",
    "someone is at the door .",
    "both the actor and the director arrived .",
    "it was made with a script .",
    "it is a sequel .",
    "it is a comedy .",
    "you can see it .",
    "you will see him .",
    "he does go there .",
    "she did say something .",
    "they can stay long .",
]

with torch.no_grad():
    enc_nn = tok(NEUT_NEG_SENTS, padding=True, return_tensors="pt").to(device)
    hs_nn = model(**enc_nn, output_hidden_states=True).hidden_states[4]  # output of layer 3 (input to layer 4)
    enc_nb = tok(NEUT_BASE_SENTS, padding=True, return_tensors="pt").to(device)
    hs_nb = model(**enc_nb, output_hidden_states=True).hidden_states[4]

    neg_vecs = []
    nonneg_vecs = []
    for b in range(len(NEUT_NEG_SENTS)):
        toks = tok.convert_ids_to_tokens(enc_nn["input_ids"][b])
        for i, t in enumerate(toks):
            if t in ("[CLS]", "[SEP]", "[PAD]"):
                continue
            if t in NEG_TOK_SET:
                neg_vecs.append(hs_nn[b, i])
            else:
                nonneg_vecs.append(hs_nn[b, i])
    for b in range(len(NEUT_BASE_SENTS)):
        toks = tok.convert_ids_to_tokens(enc_nb["input_ids"][b])
        for i, t in enumerate(toks):
            if t not in ("[CLS]", "[SEP]", "[PAD]"):
                nonneg_vecs.append(hs_nb[b, i])

    neg_mat = torch.stack(neg_vecs)       # (N_neg, 768)
    nonneg_mat = torch.stack(nonneg_vecs) # (N_non, 768)
    # Fisher-like or simple mean-diff direction:
    d_neg = neg_mat.mean(0) - nonneg_mat.mean(0)
    d_neg = d_neg / d_neg.norm()

    # Check separation on ctrl sentences too!
    enc_cp = tok(ctrl_pos_sents, padding=True, return_tensors="pt").to(device)
    hs_cp = model(**enc_cp, output_hidden_states=True).hidden_states[4]
    enc_cn = tok(ctrl_neg_sents, padding=True, return_tensors="pt").to(device)
    hs_cn = model(**enc_cn, output_hidden_states=True).hidden_states[4]

    # Projection of neg tokens vs nonneg tokens vs ctrl tokens onto d_neg
    p_neg = (neg_mat @ d_neg).cpu().numpy()
    p_non = (nonneg_mat @ d_neg).cpu().numpy()
    # Also check ctrl CLS and ctrl tokens
    p_cp_all = (hs_cp @ d_neg).cpu().numpy()
    p_cn_all = (hs_cn @ d_neg).cpu().numpy()
    print(f"=== d_neg SEPARATION AT LAYER 3 OUTPUT ===")
    print(f"  neg_tokens:    mean={p_neg.mean():+.2f}, min={p_neg.min():+.2f}, max={p_neg.max():+.2f}")
    print(f"  nonneg_tokens: mean={p_non.mean():+.2f}, std={p_non.std():.2f}, p95={np.percentile(p_non, 95):+.2f}")
    print(f"  ctrl_pos toks: mean={p_cp_all.mean():+.2f}, p95={np.percentile(p_cp_all, 95):+.2f}")
    print(f"  ctrl_neg toks: mean={p_cn_all.mean():+.2f}, p95={np.percentile(p_cn_all, 95):+.2f}")

    # Compute sentiment direction at Layer 4 output
    hs_cp4 = model(**enc_cp, output_hidden_states=True).hidden_states[5][:, 0, :]
    hs_cn4 = model(**enc_cn, output_hidden_states=True).hidden_states[5][:, 0, :]
    sent_dir4 = hs_cp4.mean(0) - hs_cn4.mean(0)
    sent_dir4 = sent_dir4 / sent_dir4.norm()

    # What does L4H5's OV matrix map d_neg to?
    attn4 = model.distilbert.transformer.layer[4].attention
    Wv5 = attn4.v_lin.weight.data[5*64:6*64, :]      # (64, 768)
    Wo5 = attn4.out_lin.weight.data[:, 5*64:6*64]    # (768, 64)
    ov_dneg = Wo5 @ (Wv5 @ d_neg)                    # (768,)
    print(f"\n  L4H5 OV(d_neg) norm={ov_dneg.norm():.2f}, dot(sent_dir4)={(ov_dneg @ sent_dir4).item():+.2f}")

    # Same for L4H10
    Wv10 = attn4.v_lin.weight.data[10*64:11*64, :]
    Wo10 = attn4.out_lin.weight.data[:, 10*64:11*64]
    ov10_dneg = Wo10 @ (Wv10 @ d_neg)
    print(f"  L4H10 OV(d_neg) norm={ov10_dneg.norm():.2f}, dot(sent_dir4)={(ov10_dneg @ sent_dir4).item():+.2f}")

    # What if we project OUT the d_neg input component from L4H5's Wv5?
    # i.e. Wv5_new = Wv5 - alpha * (Wv5 @ d_neg)[:, None] @ d_neg[None, :]
    # Wait: if we subtract alpha * (Wv5 @ d_neg) outer d_neg, when alpha=1.0, Wv5_new @ d_neg = 0!
    # That REMOVES the unconditional negation-token bias from L4H5 while preserving everything orthogonal to d_neg!

@torch.no_grad()
def get_margins(sents):
    enc = tok(sents, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    logits = model(**enc).logits
    return (logits[:, 1] - logits[:, 0]).cpu().numpy()

def eval_current(label):
    np_m = get_margins(neg_pos_sents)
    nn_m = get_margins(neg_neg_sents)
    cp_m = get_margins(ctrl_pos_sents)
    cn_m = get_margins(ctrl_neg_sents)
    nd = (get_margins(NEUT_NEG_SENTS) - get_margins(NEUT_BASE_SENTS)).mean()
    anp, ann = (np_m>0).mean(), (nn_m<0).mean()
    acp, acn = (cp_m>0).mean(), (cn_m<0).mean()
    print(f"  {label:42s} | neg={0.5*(anp+ann):.3f} (np={anp:.3f}, nn={ann:.3f}) | ctrl={0.5*(acp+acn):.3f} | m_np={np_m.mean():+5.2f} m_nn={nn_m.mean():+5.2f} | neut_d={nd:+5.2f}")

print("\n=== RANK-1 DEBIASING OF L4H5 (removing d_neg from W_V) ===")
eval_current("Baseline")
orig_v4 = model.distilbert.transformer.layer[4].attention.v_lin.weight.data.clone()
orig_o3 = model.distilbert.transformer.layer[3].attention.out_lin.weight.data.clone()
orig_o4 = model.distilbert.transformer.layer[4].attention.out_lin.weight.data.clone()

for alpha in [0.5, 1.0, 1.5, 2.0]:
    v4 = model.distilbert.transformer.layer[4].attention.v_lin.weight.data
    v4.copy_(orig_v4)
    w5 = orig_v4[5*64:6*64, :]
    v4[5*64:6*64, :] = w5 - alpha * torch.outer(w5 @ d_neg, d_neg)
    eval_current(f"L4H5 rank1-debias alpha={alpha:.1f}")

print("\n=== RANK-1 DEBIASING OF L4H5 + L4H10 ===")
for alpha in [0.5, 1.0, 1.5]:
    v4 = model.distilbert.transformer.layer[4].attention.v_lin.weight.data
    v4.copy_(orig_v4)
    for hd in [5, 10]:
        wh = orig_v4[hd*64:(hd+1)*64, :]
        v4[hd*64:(hd+1)*64, :] = wh - alpha * torch.outer(wh @ d_neg, d_neg)
    eval_current(f"L4H5+L4H10 rank1-debias alpha={alpha:.1f}")

print("\n=== COMBINING RANK-1 DEBIASING + COMPOSITIONAL HEAD AMPLIFICATION ===")
for a5 in [0.5, 1.0, 1.5]:
    for s310, s38 in [(2.0, 1.5), (2.0, 2.0), (2.5, 2.0)]:
        v4 = model.distilbert.transformer.layer[4].attention.v_lin.weight.data
        o3 = model.distilbert.transformer.layer[3].attention.out_lin.weight.data
        v4.copy_(orig_v4)
        o3.copy_(orig_o3)
        w5 = orig_v4[5*64:6*64, :]
        v4[5*64:6*64, :] = w5 - a5 * torch.outer(w5 @ d_neg, d_neg)
        o3[:, 10*64:11*64] = orig_o3[:, 10*64:11*64] * s310
        o3[:, 8*64:9*64] = orig_o3[:, 8*64:9*64] * s38
        eval_current(f"L4H5_r1({a5}) + L3H10({s310}) + L3H8({s38})")

# Restore
model.distilbert.transformer.layer[4].attention.v_lin.weight.data.copy_(orig_v4)
model.distilbert.transformer.layer[3].attention.out_lin.weight.data.copy_(orig_o3)
model.distilbert.transformer.layer[4].attention.out_lin.weight.data.copy_(orig_o4)
