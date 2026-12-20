import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _v2_data import np_s, nn_s, cp_s, cn_s

tok, model = P.load_model()
device = P.device()

d_data = torch.load("_d_neg.pt", weights_only=True)
d_o, d_r = d_data["d_neg_ortho"].to(device), d_data["d_neg_raw"].to(device)
q_cls4 = torch.load("_q_cls4.pt", weights_only=True)["q_cls4"].to(device)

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

# 1. Test balanced rank-1 combo: L4H10 k_lin boost (+beta) + L4H5 v_lin debias (+alpha)
print("\n=== BALANCED RANK-1 COMBO: L4H10 k_lin(+beta) + L4H5 v_lin(-alpha) ===")
attn4 = model.distilbert.transformer.layer[4].attention
orig_k4 = attn4.k_lin.weight.data.clone()
orig_v4 = attn4.v_lin.weight.data.clone()
q10 = q_cls4[10*64:11*64]; q10 = q10 / q10.norm()
q7 = q_cls4[7*64:8*64]; q7 = q7 / q7.norm()
q2 = q_cls4[2*64:3*64]; q2 = q2 / q2.norm()

for beta in [0.2, 0.3, 0.4, 0.5]:
    for alpha in [0.4, 0.7, 1.0, 1.3]:
        attn4.k_lin.weight.data.copy_(orig_k4)
        attn4.v_lin.weight.data.copy_(orig_v4)
        attn4.k_lin.weight.data[10*64:11*64, :].add_(beta * torch.outer(q10, d_o))
        w5 = orig_v4[5*64:6*64, :]
        attn4.v_lin.weight.data[5*64:6*64, :].sub_(alpha * torch.outer(w5 @ d_r, d_o))
        m_np, m_nn, m_cp, m_cn = eval_fast()
        anp, ann = (m_np>0).mean(), (m_nn<0).mean()
        dnp, dnn = (m_np-b_np).mean(), (m_nn-b_nn).mean()
        cd = 0.5*(np.abs(m_cp-b_cp).mean()+np.abs(m_cn-b_cn).mean())
        if 0.5*(anp+ann) >= 0.909:
            print(f"  b={beta:.1f} a={alpha:.1f}: neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) | dnp={dnp:+5.2f} dnn={dnn:+5.2f} dflip={dnp-dnn:+5.2f} | drift={cd:.3f}")

attn4.k_lin.weight.data.copy_(orig_k4)
attn4.v_lin.weight.data.copy_(orig_v4)

# 2. Attribution patching scan of ALL 18,432 MLP neurons (Layers 0..5) on v2 suite!
# For each neuron u in layer l, compute mean(act * grad_act) where grad_act = d(margin)/d(act)
# Note: zeroing neuron u changes margin by approx -sum_t (act_t * grad_act_t)
print("\n=== MLP ATTRIBUTION PATCHING SCAN (18,432 neurons) ===")
def get_mlp_attr(enc):
    # Returns dict l -> (N, 3072) tensor of sum_t (act_t * d(margin)/d(act_t))
    acts = {}
    grads = {}
    hooks = []
    for l in range(6):
        def make_fwd(ll):
            def fh(mod, inp, out):
                acts[ll] = inp[0]
                inp[0].retain_grad()
            return fh
        hooks.append(model.distilbert.transformer.layer[l].ffn.lin2.register_forward_hook(make_fwd(l)))
    model.zero_grad()
    logits = model(**enc).logits
    margin = (logits[:, 1] - logits[:, 0]).sum()
    margin.backward()
    res = {}
    for l in range(6):
        # Effect of ZEROING neuron u is -(act * grad).sum(dim=1)
        eff = -(acts[l].detach() * acts[l].grad.detach()).sum(dim=1).cpu().numpy()  # (N, 3072)
        res[l] = eff
    for h in hooks:
        h.remove()
    model.zero_grad()
    return res

att_np = get_mlp_attr(enc_np)
att_nn = get_mlp_attr(enc_nn)
att_cp = get_mlp_attr(enc_cp)
att_cn = get_mlp_attr(enc_cn)

# Find neurons where zeroing (or scaling) has HIGHEST d_flip = mean(eff_np) - mean(eff_nn) and LOW ctrl_drift
cands = []
for l in range(6):
    dnp = att_np[l].mean(0)
    dnn = att_nn[l].mean(0)
    dflip = dnp - dnn
    cd = 0.5 * (np.abs(att_cp[l]).mean(0) + np.abs(att_cn[l]).mean(0))
    # Look at both ablating (dflip > 0) and amplifying (dflip < 0 -> scale 2x gives -dflip > 0)
    for u in range(3072):
        score = abs(dflip[u]) / (cd[u] + 0.02)
        if abs(dflip[u]) > 0.08:
            cands.append((abs(dflip[u]) - 1.5*cd[u], dflip[u], cd[u], l, u, dnp[u], dnn[u]))

cands.sort(reverse=True)
print("Top 15 MLP neurons by |d_flip| - 1.5*ctrl_drift:")
for sc, df, cd, l, u, dnp, dnn in cands[:15]:
    action = "ABLATE(0)" if df > 0 else "AMPLIFY(2)"
    print(f"  L{l}.u{u:4d} {action:10s}: est_dflip={abs(df):+5.2f} (dnp={dnp:+5.2f} dnn={dnn:+5.2f}) | est_drift={cd:.3f}")

# Verify top 10 candidate MLP neurons with actual forward passes!
print("\nVerifying top 10 MLP neurons with exact forward passes:")
for sc, df, cd, l, u, dnp, dnn in cands[:10]:
    lin2_w = model.distilbert.transformer.layer[l].ffn.lin2.weight
    orig_col = lin2_w.data[:, u].clone()
    scale = 0.0 if df > 0 else 2.0
    lin2_w.data[:, u].mul_(scale)
    m_np, m_nn, m_cp, m_cn = eval_fast()
    lin2_w.data[:, u].copy_(orig_col)
    anp, ann = (m_np>0).mean(), (m_nn<0).mean()
    real_dnp, real_dnn = (m_np-b_np).mean(), (m_nn-b_nn).mean()
    real_cd = 0.5*(np.abs(m_cp-b_cp).mean()+np.abs(m_cn-b_cn).mean())
    print(f"  L{l}.u{u:4d} x{scale:.0f}: neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) | dnp={real_dnp:+5.2f} dnn={real_dnn:+5.2f} | drift={real_cd:.3f}")
