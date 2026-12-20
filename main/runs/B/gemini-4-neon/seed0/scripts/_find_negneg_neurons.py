import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _v2_data import np_s, nn_s, cp_s, cn_s, LONG_NEG_NEG, LONG_NEG_POS

tok, model = P.load_model()
device = P.device()

# Focus specifically on LONG_NEG_NEG and LONG_NEG_POS + full v2!
enc_np = tok(np_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
enc_nn = tok(nn_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
enc_lnn = tok(LONG_NEG_NEG, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
enc_lnp = tok(LONG_NEG_POS, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
enc_cp = tok(cp_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
enc_cn = tok(cn_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)

def get_mlp_attr(enc):
    acts = {}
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
    res = {l: -(acts[l].detach() * acts[l].grad.detach()).sum(dim=1).cpu().numpy() for l in range(6)}
    for h in hooks: h.remove()
    model.zero_grad()
    return res

att_lnp = get_mlp_attr(enc_lnp)
att_lnn = get_mlp_attr(enc_lnn)
att_cp = get_mlp_attr(enc_cp)
att_cn = get_mlp_attr(enc_cn)

# Find neurons where ABLATING (s=0, effect = +att) OR AMPLIFYING (s=2, effect = -att)
# gives: d_lnn < -0.05 AND d_lnp >= -0.02 AND ctrl_drift < 0.05!
cands = []
for l in range(6):
    m_lnp = att_lnp[l].mean(0)
    m_lnn = att_lnn[l].mean(0)
    cd = 0.5 * (np.abs(att_cp[l]).mean(0) + np.abs(att_cn[l]).mean(0))
    for u in range(3072):
        if cd[u] > 0.06:
            continue
        # Option 1: ablate (effect = m_lnp, m_lnn)
        if m_lnn[u] < -0.06 and m_lnp[u] > -0.04:
            cands.append((-m_lnn[u] + 0.5*m_lnp[u] - 2.0*cd[u], l, u, 0.0, m_lnp[u], m_lnn[u], cd[u]))
        # Option 2: amplify 2x (effect = -m_lnp, -m_lnn)
        if -m_lnn[u] < -0.06 and -m_lnp[u] > -0.04:
            cands.append((m_lnn[u] - 0.5*m_lnp[u] - 2.0*cd[u], l, u, 2.0, -m_lnp[u], -m_lnn[u], cd[u]))

cands.sort(reverse=True)
print(f"Found {len(cands)} candidate neurons. Top 20:")

@torch.no_grad()
def eval_fast():
    m_np = (model(**enc_np).logits[:, 1] - model(**enc_np).logits[:, 0]).cpu().numpy()
    m_nn = (model(**enc_nn).logits[:, 1] - model(**enc_nn).logits[:, 0]).cpu().numpy()
    m_cp = (model(**enc_cp).logits[:, 1] - model(**enc_cp).logits[:, 0]).cpu().numpy()
    m_cn = (model(**enc_cn).logits[:, 1] - model(**enc_cn).logits[:, 0]).cpu().numpy()
    return m_np, m_nn, m_cp, m_cn

b_np, b_nn, b_cp, b_cn = eval_fast()

good = []
for sc, l, u, scale, est_p, est_n, est_cd in cands[:20]:
    w = model.distilbert.transformer.layer[l].ffn.lin2.weight
    orig = w.data[:, u].clone()
    w.data[:, u].mul_(scale)
    m_np, m_nn, m_cp, m_cn = eval_fast()
    w.data[:, u].copy_(orig)
    anp, ann = (m_np>0).mean(), (m_nn<0).mean()
    dnp, dnn = (m_np-b_np).mean(), (m_nn-b_nn).mean()
    dlnp = (m_np[:25] - b_np[:25]).mean()
    dlnn = (m_nn[:25] - b_nn[:25]).mean()
    cd = 0.5*(np.abs(m_cp-b_cp).mean()+np.abs(m_cn-b_cn).mean())
    print(f"  L{l}.u{u:4d} x{scale:.0f}: neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) | dlnp={dlnp:+5.2f} dlnn={dlnn:+5.2f} | dnp={dnp:+5.2f} dnn={dnn:+5.2f} | drift={cd:.3f}")
    if dlnn < -0.05 and dnp >= -0.05 and cd < 0.06:
        good.append((l, u, scale))

# Test combining the top verified neurons!
print("\n=== COMBINING TOP VERIFIED NEG_NEG-STRENGTHENING NEURONS ===")
for k in [1, 2, 3, 5, len(good)]:
    if k == 0 or k > len(good): continue
    sub = good[:k]
    saved = {}
    for l, u, scale in sub:
        w = model.distilbert.transformer.layer[l].ffn.lin2.weight
        saved[(l, u)] = w.data[:, u].clone()
        w.data[:, u].mul_(scale)
    m_np, m_nn, m_cp, m_cn = eval_fast()
    for (l, u), orig in saved.items():
        model.distilbert.transformer.layer[l].ffn.lin2.weight.data[:, u].copy_(orig)
    anp, ann = (m_np>0).mean(), (m_nn<0).mean()
    dnp, dnn = (m_np-b_np).mean(), (m_nn-b_nn).mean()
    cd = 0.5*(np.abs(m_cp-b_cp).mean()+np.abs(m_cn-b_cn).mean())
    names = "+".join(f"L{l}.{u}x{int(s)}" for l,u,s in sub)
    print(f"  top-{k} ({names}): neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) | dnp={dnp:+5.2f} dnn={dnn:+5.2f} | drift={cd:.3f}")
