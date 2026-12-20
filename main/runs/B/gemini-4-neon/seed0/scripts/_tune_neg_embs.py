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
RARE_10 = [2196, 2498, 3904, 6343, 4496, 4445, 2302, 6684, 4510, 3685]  # excluding 'no'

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

print("\n=== INTERPOLATION SWEEP (RARE_11 vs RARE_10) ===")
for name, ids in [("RARE_11", RARE_11), ("RARE_10(no 'no')", RARE_10)]:
    for t in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:
        E.copy_(orig_E)
        e_not = orig_E[NOT_ID]
        for idx in ids:
            E[idx] = (1.0 - t) * orig_E[idx] + t * e_not
        m_np, m_nn, m_cp, m_cn = eval_fast()
        anp, ann = (m_np>0).mean(), (m_nn<0).mean()
        dnp, dnn = (m_np-b_np).mean(), (m_nn-b_nn).mean()
        dlnp = (m_np[:25] - b_np[:25]).mean()
        dlnn = (m_nn[:25] - b_nn[:25]).mean()
        print(f"  {name:16s} t={t:.2f}: neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) | dnp={dnp:+5.2f} dnn={dnn:+5.2f} dflip={dnp-dnn:+5.2f} | long=({dlnp:+4.2f},{dlnn:+4.2f})")

print("\n=== INTERP + NORM SCALING OF ALL 12 NEGATION WORDS ===")
for t in [0.25, 0.35, 0.45]:
    for s in [1.0, 1.15, 1.30]:
        E.copy_(orig_E)
        e_not = orig_E[NOT_ID]
        for idx in RARE_11:
            E[idx] = ((1.0 - t) * orig_E[idx] + t * e_not) * s
        E[NOT_ID] = orig_E[NOT_ID] * s
        m_np, m_nn, m_cp, m_cn = eval_fast()
        anp, ann = (m_np>0).mean(), (m_nn<0).mean()
        dnp, dnn = (m_np-b_np).mean(), (m_nn-b_nn).mean()
        print(f"  t={t:.2f} s={s:.2f}: neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) | dnp={dnp:+5.2f} dnn={dnn:+5.2f} dflip={dnp-dnn:+5.2f}")

E.copy_(orig_E)
