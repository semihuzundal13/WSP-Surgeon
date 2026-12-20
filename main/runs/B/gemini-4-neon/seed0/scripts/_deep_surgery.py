import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _v2_data import np_s, nn_s, cp_s, cn_s

tok, model = P.load_model()
device = P.device()

d_data = torch.load("_d_neg.pt", weights_only=True)
d_o = d_data["d_neg_ortho"].to(device)
d_r = d_data["d_neg_raw"].to(device)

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
print(f"Baseline: neg={0.5*((b_np>0).mean()+(b_nn<0).mean()):.4f} (np={(b_np>0).mean():.3f} nn={(b_nn<0).mean():.3f}) ctrl=1.000")

def report(name):
    m_np, m_nn, m_cp, m_cn = eval_fast()
    anp, ann = (m_np>0).mean(), (m_nn<0).mean()
    ac = 0.5*((m_cp>0).mean()+(m_cn<0).mean())
    dnp, dnn = (m_np-b_np).mean(), (m_nn-b_nn).mean()
    cd = 0.5*(np.abs(m_cp-b_cp).mean()+np.abs(m_cn-b_cn).mean())
    print(f"  {name:42s} | neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) ctrl={ac:.3f} | dnp={dnp:+5.2f} dnn={dnn:+5.2f} | drift={cd:.3f}")

# 1. Inspect L4H11 scaling & rank-1 edit on v_lin along d_o
print("\n=== L4H11 SCALING & RANK-1 ===")
attn4 = model.distilbert.transformer.layer[4].attention
orig_o4 = attn4.out_lin.weight.data.clone()
orig_v4 = attn4.v_lin.weight.data.clone()
orig_k4 = attn4.k_lin.weight.data.clone()

for s in [0.0, 0.25, 0.5, 0.75]:
    attn4.out_lin.weight.data.copy_(orig_o4)
    attn4.out_lin.weight.data[:, 11*64:12*64] *= s
    report(f"L4H11 out_lin x{s:.2f}")
attn4.out_lin.weight.data.copy_(orig_o4)

for a in [1.0, 2.0, 3.0, -1.0, -2.0]:
    attn4.v_lin.weight.data.copy_(orig_v4)
    w11 = orig_v4[11*64:12*64, :]
    attn4.v_lin.weight.data[11*64:12*64, :] = w11 - a * torch.outer(w11 @ d_o, d_o)
    report(f"L4H11 v_lin rank1(d_o) a={a:+.1f}")
attn4.v_lin.weight.data.copy_(orig_v4)

# 2. QK Key-Boost surgery: boost/suppress [CLS] -> neg_tok attention in L4H10, L4H5, L4H7, L4H2, L4H11!
# Compute mean query vector of [CLS] at Layer 4 for each head using control sentences (neutral to negation)
with torch.no_grad():
    hs_cp3 = model(**enc_cp, output_hidden_states=True).hidden_states[4][:, 0, :]  # CLS input to L4
    hs_cn3 = model(**enc_cn, output_hidden_states=True).hidden_states[4][:, 0, :]
    cls_in4 = torch.cat([hs_cp3, hs_cn3], dim=0).mean(0)  # (768,)
    q_cls4 = attn4.q_lin(cls_in4)  # (768,)

print("\n=== QK KEY-BOOST ON LAYER 4 HEADS (Delta W_K = beta * q_CLS_hat * d_o^T) ===")
for hd in [10, 5, 7, 2, 11]:
    qh = q_cls4[hd*64:(hd+1)*64]
    qh = qh / qh.norm()
    for beta in [-0.3, -0.15, 0.15, 0.3, 0.5]:
        attn4.k_lin.weight.data.copy_(orig_k4)
        attn4.k_lin.weight.data[hd*64:(hd+1)*64, :] += beta * torch.outer(qh, d_o)
        report(f"L4H{hd:2d} k_lin boost beta={beta:+.2f}")
attn4.k_lin.weight.data.copy_(orig_k4)

# 3. Scan ALL 768 pre_classifier units (ablation x0 and amplification x2)
print("\n=== PRE_CLASSIFIER UNIT SCAN (768 units) ===")
# Fast: compute pre_classifier activations once, then test each unit analytically!
with torch.no_grad():
    def get_pre_acts(enc):
        h5 = model(**enc, output_hidden_states=True).hidden_states[6][:, 0, :]
        return torch.relu(model.pre_classifier(h5))
    a_np, a_nn, a_cp, a_cn = map(get_pre_acts, [enc_np, enc_nn, enc_cp, enc_cn])
    w_diff = (model.classifier.weight[1] - model.classifier.weight[0])  # (768,)
    b_diff = (model.classifier.bias[1] - model.classifier.bias[0]).item()

# Check exact reconstruction
err_max = (a_np @ w_diff + b_diff - torch.tensor(b_np, device=device)).abs().max().item()
print(f"  Exact pre_classifier margin reconstruction max_err={err_max:.6f}")

# Per-unit contribution to margin: c_i = a_i * w_diff[i]
c_np = (a_np * w_diff).cpu().numpy()  # (N_np, 768)
c_nn = (a_nn * w_diff).cpu().numpy()  # (N_nn, 768)
c_cp = (a_cp * w_diff).cpu().numpy()
c_cn = (a_cn * w_diff).cpu().numpy()

hits = []
for u in range(768):
    for scale in [0.0, 2.0, 3.0]:
        delta = scale - 1.0
        m_np = b_np + delta * c_np[:, u]
        m_nn = b_nn + delta * c_nn[:, u]
        m_cp = b_cp + delta * c_cp[:, u]
        m_cn = b_cn + delta * c_cn[:, u]
        acc_neg = 0.5 * ((m_np > 0).mean() + (m_nn < 0).mean())
        acc_ctrl = 0.5 * ((m_cp > 0).mean() + (m_cn < 0).mean())
        d_flip = delta * (c_np[:, u].mean() - c_nn[:, u].mean())
        cd = 0.5 * (np.abs(delta * c_cp[:, u]).mean() + np.abs(delta * c_cn[:, u]).mean())
        if acc_neg > 0.895 or abs(d_flip) > 0.15:
            hits.append((acc_neg, d_flip, cd, u, scale, (m_np>0).mean(), (m_nn<0).mean(), acc_ctrl))

print("Top pre_classifier single-unit edits:")
for r in sorted(hits, key=lambda x: (x[0], x[1] - x[2]), reverse=True)[:10]:
    an, df, cd, u, s, anp, ann, ac = r
    print(f"  pre_cls.u{u:3d} x{s:.1f}: neg={an:.4f} (np={anp:.3f} nn={ann:.3f}) ctrl={ac:.3f} | d_flip={df:+5.2f} | drift={cd:.3f}")
