import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _probe import SUITE

tok, model = P.load_model()
device = P.device()

HARD_CTRL_POS = [
    "although the plot is messy , the lead performance is magnetic .",
    "slow in the first act , yet ultimately devastating and rewarding .",
    "rough around the edges , still brimming with infectious energy .",
    "despite a thin premise , the comedy lands almost every joke .",
    "weird , messy , and bizarre , yet completely absorbing .",
    "overlong and indulgent , but packed with unforgettable moments .",
    "the story is familiar , though told with genuine warmth and wit .",
    "even when it stumbles , the movie remains deeply charming .",
    "dark and unsettling , yet brilliantly crafted .",
    "a quirky little indie that wins you over completely .",
]
HARD_CTRL_NEG = [
    "although visually gorgeous , the film is emotionally dead .",
    "great actors wasted on a lifeless and clunky script .",
    "starts with real promise , then collapses into boring clichés .",
    "despite a clever premise , the comedy falls painfully flat .",
    "slick , glossy , and expensive , yet utterly hollow .",
    "a few funny lines buried under two hours of tedium .",
    "the cast tries hard , though the story goes nowhere .",
    "even with stunning scenery , the movie feels like a chore .",
    "ambitious and earnest , yet hopelessly dull .",
    "a stylish thriller that forgets to be suspenseful .",
]

neg_pos_sents = [s for s, _ in SUITE["neg_pos_simple"] + SUITE["neg_pos_complex"]]
neg_neg_sents = [s for s, _ in SUITE["neg_neg_simple"] + SUITE["neg_neg_complex"]]
ctrl_pos_sents = [s for s, _ in SUITE["ctrl_pos"]] + HARD_CTRL_POS
ctrl_neg_sents = [s for s, _ in SUITE["ctrl_neg"]] + HARD_CTRL_NEG

NEG_TOK_SET = {"not", "no", "never", "nothing", "none", "nobody", "nor", "neither", "without", "hardly", "barely", "cannot", "n", "doesn", "won", "didn", "isn", "aren", "wasn", "weren", "couldn", "wouldn", "shouldn", "haven", "hasn", "hadn"}

NEUT_NEG_SENTS = [
    "this is not a film .", "there are no answers here .", "it never happens in the city .",
    "there is nothing in the room .", "none of them are related .", "nobody is at the door .",
    "neither the actor nor the director arrived .", "it was made without a script .",
    "it is hardly a sequel .", "it is barely a comedy .", "you cannot see it .",
    "you wo n't see him .", "he does n't go there .", "she did n't say anything .", "they ca n't stay long .",
]
NEUT_BASE_SENTS = [
    "this is a film .", "there are answers here .", "it happens in the city .",
    "there is something in the room .", "all of them are related .", "someone is at the door .",
    "both the actor and the director arrived .", "it was made with a script .",
    "it is a sequel .", "it is a comedy .", "you can see it .",
    "you will see him .", "he does go there .", "she did say something .", "they can stay long .",
]

with torch.no_grad():
    enc_nn = tok(NEUT_NEG_SENTS, padding=True, return_tensors="pt").to(device)
    hs_nn = model(**enc_nn, output_hidden_states=True).hidden_states[4]
    enc_nb = tok(NEUT_BASE_SENTS, padding=True, return_tensors="pt").to(device)
    hs_nb = model(**enc_nb, output_hidden_states=True).hidden_states[4]

    neg_vecs, nonneg_vecs = [], []
    for b in range(len(NEUT_NEG_SENTS)):
        toks = tok.convert_ids_to_tokens(enc_nn["input_ids"][b])
        for i, t in enumerate(toks):
            if t in ("[CLS]", "[SEP]", "[PAD]"): continue
            (neg_vecs if t in NEG_TOK_SET else nonneg_vecs).append(hs_nn[b, i])
    for b in range(len(NEUT_BASE_SENTS)):
        toks = tok.convert_ids_to_tokens(enc_nb["input_ids"][b])
        for i, t in enumerate(toks):
            if t not in ("[CLS]", "[SEP]", "[PAD]"): nonneg_vecs.append(hs_nb[b, i])

    d_neg_raw = torch.stack(neg_vecs).mean(0) - torch.stack(nonneg_vecs).mean(0)
    d_neg_raw = d_neg_raw / d_neg_raw.norm()

    # Compute sentiment direction at Layer 3 output across all non-pad tokens in ctrl_pos vs ctrl_neg
    enc_cp = tok(ctrl_pos_sents, padding=True, return_tensors="pt").to(device)
    hs_cp = model(**enc_cp, output_hidden_states=True).hidden_states[4]
    enc_cn = tok(ctrl_neg_sents, padding=True, return_tensors="pt").to(device)
    hs_cn = model(**enc_cn, output_hidden_states=True).hidden_states[4]

    # Mean over non-pad tokens
    m_cp = (hs_cp * enc_cp["attention_mask"].unsqueeze(-1)).sum((0, 1)) / enc_cp["attention_mask"].sum()
    m_cn = (hs_cn * enc_cn["attention_mask"].unsqueeze(-1)).sum((0, 1)) / enc_cn["attention_mask"].sum()
    sent_dir3 = m_cp - m_cn
    sent_dir3 = sent_dir3 / sent_dir3.norm()

    print(f"cos(d_neg_raw, sent_dir3) = {(d_neg_raw @ sent_dir3).item():+.4f}")

    # Orthogonalize d_neg against sent_dir3
    d_neg_ortho = d_neg_raw - (d_neg_raw @ sent_dir3) * sent_dir3
    d_neg_ortho = d_neg_ortho / d_neg_ortho.norm()

    # Check separation
    p_neg = (torch.stack(neg_vecs) @ d_neg_ortho).cpu().numpy()
    p_cp = (hs_cp @ d_neg_ortho).cpu().numpy()
    p_cn = (hs_cn @ d_neg_ortho).cpu().numpy()
    print(f"d_neg_ortho: neg_tok mean={p_neg.mean():+.2f}, ctrl_pos mean={p_cp.mean():+.2f} (p95={np.percentile(p_cp,95):+.2f}), ctrl_neg mean={p_cn.mean():+.2f} (p95={np.percentile(p_cn,95):+.2f})")

@torch.no_grad()
def get_margins(sents):
    enc = tok(sents, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    logits = model(**enc).logits
    return (logits[:, 1] - logits[:, 0]).cpu().numpy()

b_np, b_nn, b_cp, b_cn = map(get_margins, [neg_pos_sents, neg_neg_sents, ctrl_pos_sents, ctrl_neg_sents])

orig_v4 = model.distilbert.transformer.layer[4].attention.v_lin.weight.data.clone()
orig_o3 = model.distilbert.transformer.layer[3].attention.out_lin.weight.data.clone()

print("\n=== COMPARE d_neg_raw vs d_neg_ortho ON L4H5 ===")
for name, dvec in [("raw", d_neg_raw), ("ortho", d_neg_ortho)]:
    for alpha in [1.0, 1.5, 2.0]:
        v4 = model.distilbert.transformer.layer[4].attention.v_lin.weight.data
        v4.copy_(orig_v4)
        w5 = orig_v4[5*64:6*64, :]
        v4[5*64:6*64, :] = w5 - alpha * torch.outer(w5 @ dvec, dvec)
        np_m, nn_m, cp_m, cn_m = map(get_margins, [neg_pos_sents, neg_neg_sents, ctrl_pos_sents, ctrl_neg_sents])
        print(f"  {name:5s} a={alpha:.1f}: neg={0.5*((np_m>0).mean()+(nn_m<0).mean()):.3f} (np={(np_m>0).mean():.3f}, nn={(nn_m<0).mean():.3f}) | "
              f"d_cp={(cp_m-b_cp).mean():+5.2f} d_cn={(cn_m-b_cn).mean():+5.2f} | max|d_ctrl|={max(np.abs(cp_m-b_cp).max(), np.abs(cn_m-b_cn).max()):.2f}")

# Save d_neg_ortho to a temp file for inspection
torch.save({"d_neg_ortho": d_neg_ortho.cpu(), "d_neg_raw": d_neg_raw.cpu()}, "_d_neg.pt")
print("Saved _d_neg.pt")
