import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _v2_data import np_s, nn_s, cp_s, cn_s

tok, model = P.load_model()
device = P.device()

E = model.distilbert.embeddings.word_embeddings.weight.data  # (30522, 768)

NEG_WORDS = ["not", "no", "never", "nothing", "none", "nobody", "nor", "neither", "without", "hardly", "barely", "cannot"]
POS_WORDS = ["good", "great", "wonderful", "brilliant", "excellent", "amazing", "funny", "entertaining", "charming", "moving", "warm", "smart"]
NEG_SENT_WORDS = ["bad", "terrible", "awful", "boring", "dull", "horrible", "stupid", "poor", "flat", "weak", "slow", "worst"]

def wid(w):
    ids = tok.encode(w, add_special_tokens=False)
    assert len(ids) == 1, f"{w} -> {ids}"
    return ids[0]

pos_e = torch.stack([E[wid(w)] for w in POS_WORDS]).mean(0)
neg_e = torch.stack([E[wid(w)] for w in NEG_SENT_WORDS]).mean(0)
sent_e = pos_e - neg_e
sent_e = sent_e / sent_e.norm()

e_not = E[wid("not")]
e_not_hat = e_not / e_not.norm()

print("=== NEGATION WORD EMBEDDING GEOMETRY ===")
for w in NEG_WORDS:
    v = E[wid(w)]
    cos_not = ((v / v.norm()) @ e_not_hat).item()
    proj_sent = (v @ sent_e).item()
    cos_sent = ((v / v.norm()) @ sent_e).item()
    print(f"  {w:10s} (id={wid(w):4d}): norm={v.norm():.3f} | cos(not)={cos_not:+.3f} | dot(sent)={proj_sent:+.3f} (cos={cos_sent:+.3f})")

# Check if any negation words appear in our control sentences!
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
orig_E = E.clone()

print("\n=== TEST 1: REMOVE SENTIMENT COMPONENT FROM NEGATION EMBEDDINGS ===")
for alpha in [-2.0, -1.0, 0.5, 1.0, 2.0, 3.0]:
    E.copy_(orig_E)
    for w in NEG_WORDS:
        i = wid(w)
        # Subtract alpha * (v . sent_e) * sent_e, OR add alpha * sent_e
        E[i] = orig_E[i] + alpha * 0.1 * sent_e
    m_np, m_nn, m_cp, m_cn = eval_fast()
    anp, ann = (m_np>0).mean(), (m_nn<0).mean()
    dnp, dnn = (m_np-b_np).mean(), (m_nn-b_nn).mean()
    cd = 0.5*(np.abs(m_cp-b_cp).mean()+np.abs(m_cn-b_cn).mean())
    print(f"  + {alpha:+.1f}*0.1*sent_e: neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) | dnp={dnp:+5.2f} dnn={dnn:+5.2f} | ctrl_drift={cd:.5f}")

print("\n=== TEST 2: INTERPOLATE RARE NEGATION WORDS TOWARD 'not' ===")
RARE_NEG = ["no", "never", "nothing", "none", "nobody", "nor", "neither", "without", "hardly", "barely", "cannot"]
for t in [0.1, 0.2, 0.3, 0.5]:
    E.copy_(orig_E)
    for w in RARE_NEG:
        i = wid(w)
        E[i] = (1 - t) * orig_E[i] + t * orig_E[wid("not")]
    m_np, m_nn, m_cp, m_cn = eval_fast()
    anp, ann = (m_np>0).mean(), (m_nn<0).mean()
    dnp, dnn = (m_np-b_np).mean(), (m_nn-b_nn).mean()
    cd = 0.5*(np.abs(m_cp-b_cp).mean()+np.abs(m_cn-b_cn).mean())
    print(f"  interp->not t={t:.1f}: neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) | dnp={dnp:+5.2f} dnn={dnn:+5.2f} | ctrl_drift={cd:.5f}")

print("\n=== TEST 3: SCALE NEGATION WORD EMBEDDING NORMS ===")
for s in [0.7, 0.85, 1.15, 1.3, 1.5]:
    E.copy_(orig_E)
    for w in NEG_WORDS:
        E[wid(w)] = orig_E[wid(w)] * s
    m_np, m_nn, m_cp, m_cn = eval_fast()
    anp, ann = (m_np>0).mean(), (m_nn<0).mean()
    dnp, dnn = (m_np-b_np).mean(), (m_nn-b_nn).mean()
    cd = 0.5*(np.abs(m_cp-b_cp).mean()+np.abs(m_cn-b_cn).mean())
    print(f"  scale x{s:.2f}:      neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) | dnp={dnp:+5.2f} dnn={dnn:+5.2f} | ctrl_drift={cd:.5f}")

E.copy_(orig_E)
