import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _v2_data import np_s, nn_s, cp_s, cn_s

tok, model = P.load_model()
model.set_attn_implementation("eager")
device = P.device()

# 1. Inspect attention patterns of L2H11 and L4H11 on example error sentences
samples = [
    "a heartfelt and earnest effort from gifted filmmakers that unfortunately does n't deliver on its promise .",
    "there are flashes of real brilliance here , though not enough to justify sitting through two dull hours .",
    "none of the performances feel forced or theatrical in this quietly devastating masterpiece .",
    "this movie is not bad at all .",
    "this movie is not good at all .",
]
with torch.no_grad():
    enc = tok(samples, padding=True, return_tensors="pt").to(device)
    attns = model(**enc, output_attentions=True).attentions

for (l, h) in [(2, 11), (4, 11)]:
    print(f"\n=== L{l}H{h} ATTENTION ===")
    for b, s in enumerate(samples[:4]):
        toks = tok.convert_ids_to_tokens(enc["input_ids"][b])
        valid = [i for i, t in enumerate(toks) if t != "[PAD]"]
        A = attns[l][b, h, :len(valid), :len(valid)].cpu().numpy()
        cls_top = np.argsort(A[0])[::-1][:5]
        cls_str = ", ".join(f"{toks[i]}:{A[0,i]:.2f}" for i in cls_top)
        in_mean = A.mean(0)
        in_top = np.argsort(in_mean)[::-1][:5]
        in_str = ", ".join(f"{toks[i]}:{in_mean[i]:.2f}" for i in in_top)
        print(f"  [{b}] CLS->({cls_str}) | MeanIn->({in_str})")

# 2. Test combinations of L2H11, L4H11, L4H10, L3H1 on v2 suite
model.set_attn_implementation("sdpa")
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

def test_cfg(ov_scales, qk_scales, name):
    saved_o, saved_q = {}, {}
    for (l, h), s in ov_scales.items():
        w = model.distilbert.transformer.layer[l].attention.out_lin.weight
        if l not in saved_o: saved_o[l] = w.data.clone()
        w.data[:, h*64:(h+1)*64] = saved_o[l][:, h*64:(h+1)*64] * s
    for (l, h), s in qk_scales.items():
        ql = model.distilbert.transformer.layer[l].attention.q_lin
        if l not in saved_q: saved_q[l] = (ql.weight.data.clone(), ql.bias.data.clone())
        ql.weight.data[h*64:(h+1)*64] = saved_q[l][0][h*64:(h+1)*64] * s
        ql.bias.data[h*64:(h+1)*64] = saved_q[l][1][h*64:(h+1)*64] * s
    m_np, m_nn, m_cp, m_cn = eval_fast()
    for l, orig in saved_o.items():
        model.distilbert.transformer.layer[l].attention.out_lin.weight.data.copy_(orig)
    for l, (ow, ob) in saved_q.items():
        ql = model.distilbert.transformer.layer[l].attention.q_lin
        ql.weight.data.copy_(ow); ql.bias.data.copy_(ob)
    anp, ann = (m_np>0).mean(), (m_nn<0).mean()
    ac = 0.5*((m_cp>0).mean()+(m_cn<0).mean())
    cd = 0.5*(np.abs(m_cp-b_cp).mean()+np.abs(m_cn-b_cn).mean())
    print(f"  {name:42s} | neg={0.5*(anp+ann):.4f} (np={anp:.3f} nn={ann:.3f}) ctrl={ac:.3f} drift={cd:.3f}")

print("\n=== COMBINATIONS ON V2 SUITE ===")
test_cfg({}, {}, "Baseline")
test_cfg({(4,11): 0.0}, {}, "L4H11=0")
test_cfg({(2,11): 0.0}, {}, "L2H11=0")
test_cfg({(2,11): 0.0, (4,11): 0.0}, {}, "L2H11=0 + L4H11=0")
test_cfg({(2,11): 0.0, (4,11): 0.0, (4,10): 1.5}, {}, "L2H11=0 + L4H11=0 + L4H10=1.5")
test_cfg({(4,11): 0.0, (4,10): 1.5}, {}, "L4H11=0 + L4H10=1.5")
test_cfg({(2,11): 0.0, (4,11): 0.0}, {(3,1): 2.0}, "L2H11=0 + L4H11=0 + L3H1_QK=2")
test_cfg({(2,11): 0.0, (4,11): 0.0, (3,1): 1.5}, {}, "L2H11=0 + L4H11=0 + L3H1=1.5")
