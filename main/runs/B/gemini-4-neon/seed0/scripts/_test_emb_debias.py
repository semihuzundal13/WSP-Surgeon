import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _v2_data import np_s, nn_s, cp_s, cn_s

tok, model = P.load_model()
device = P.device()

E = model.distilbert.embeddings.word_embeddings.weight.data
orig_E = E.clone()

NOT_ID = 2025
RARE_11 = [2053, 2196, 2498, 3904, 6343, 4496, 4445, 2302, 6684, 4510, 3685]
ALL_12 = [NOT_ID] + RARE_11

POS_WORDS = ["good", "great", "wonderful", "brilliant", "excellent", "amazing", "funny", "entertaining", "charming", "moving", "warm", "smart"]
NEG_SENT_WORDS = ["bad", "terrible", "awful", "boring", "dull", "horrible", "stupid", "poor", "flat", "weak", "slow", "worst"]

pos_e = torch.stack([orig_E[tok.encode(w, add_special_tokens=False)[0]] for w in POS_WORDS]).mean(0)
neg_e = torch.stack([orig_E[tok.encode(w, add_special_tokens=False)[0]] for w in NEG_SENT_WORDS]).mean(0)
sent_e = pos_e - neg_e
sent_e = sent_e / sent_e.norm()

enc_np = tok(np_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
enc_nn = tok(nn_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
enc_cp = tok(cp_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
enc_cn = tok(cn_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)

@torch.no_grad()
def eval_fast():
    m_np = (model(**enc_np).logits[:, 1] - model(**enc_np).logits[:, 0]).cpu().numpy()
    m_nn = (model(**enc_nn).logits[:, 1] - model(**enc_nn).logits[:, 0]).cpu().numpy()
    m_cp = (model(**enc_cp).logits[:, 1] - model(**enc_cp).logits[:, 0]).cpu().numpy()
    m_cn = (model(**enc_cn).logits[:, 1] - model(**enc_cn).logits[:, 0]).cpu().numpy()
    return m_np, m_nn, m_cp, m_cn

b_np, b_nn, b_cp, b_cn = eval_fast()
print(f"Baseline: neg={0.5*((b_np>0).mean()+(b_nn<0).mean()):.4f} (np={(b_np>0).mean():.3f} nn={(b_nn<0).mean():.3f})")

# 1. Exact projection-out of sent_e from all 12 negation embeddings (pure debiasing!)
print("\n=== PROJECT OUT sent_e FROM ALL 12 NEGATION EMBEDDINGS ===")
for gamma in [1.0, 1.5, 2.0, 2.5]:
    E.copy_(orig_E)
    for idx in ALL_12:
        proj = (orig_E[idx] @ sent_e)
        # Only remove negative projection (all 12 have negative proj!)
        E[idx] = orig_E[idx] - gamma * proj * sent_e
    m_np, m_nn, m_cp, m_cn = eval_fast()
    anp, ann = (m_np>0).mean(), (m_nn<0).mean()
    dnp, dnn = (m_np-b_np).mean(), (m_nn-b_nn).mean()
    print(f"  proj_out gamma={gamma:.1f}: neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) | dnp={dnp:+5.2f} dnn={dnn:+5.2f} dflip={dnp-dnn:+5.2f}")

# 2. Combine interp->not + proj_out sent_e + norm scale
print("\n=== INTERP->NOT + PROJ_OUT sent_e ===")
for t in [0.25, 0.35]:
    for gamma in [1.0, 1.5, 2.0]:
        E.copy_(orig_E)
        e_not = orig_E[NOT_ID]
        for idx in RARE_11:
            E[idx] = (1.0 - t) * orig_E[idx] + t * e_not
        for idx in ALL_12:
            proj = (E[idx] @ sent_e)
            E[idx] = E[idx] - gamma * proj * sent_e
        m_np, m_nn, m_cp, m_cn = eval_fast()
        anp, ann = (m_np>0).mean(), (m_nn<0).mean()
        dnp, dnn = (m_np-b_np).mean(), (m_nn-b_nn).mean()
        print(f"  t={t:.2f} gamma={gamma:.1f}: neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) | dnp={dnp:+5.2f} dnn={dnn:+5.2f} dflip={dnp-dnn:+5.2f}")

# 3. Gentle L3.u1754 scaling (1.10, 1.15, 1.25)
E.copy_(orig_E)
w3 = model.distilbert.transformer.layer[3].ffn.lin2.weight
orig_u1754 = w3.data[:, 1754].clone()
print("\n=== GENTLE L3.u1754 SCALING ===")
for s in [0.85, 0.90, 1.10, 1.15, 1.25]:
    w3.data[:, 1754] = orig_u1754 * s
    m_np, m_nn, m_cp, m_cn = eval_fast()
    anp, ann = (m_np>0).mean(), (m_nn<0).mean()
    dnp, dnn = (m_np-b_np).mean(), (m_nn-b_nn).mean()
    cd = 0.5*(np.abs(m_cp-b_cp).mean()+np.abs(m_cn-b_cn).mean())
    print(f"  L3.u1754 x{s:.2f}: neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) | dnp={dnp:+5.2f} dnn={dnn:+5.2f} | drift={cd:.3f}")
w3.data[:, 1754].copy_(orig_u1754)
