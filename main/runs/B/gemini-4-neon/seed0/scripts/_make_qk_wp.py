import sys, base64
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _v2_data import cp_s, cn_s

tok, model = P.load_model()
device = P.device()
d_o = torch.load("_d_neg.pt", weights_only=True)["d_neg_ortho"].to(device)

with torch.no_grad():
    enc_cp = tok(cp_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    enc_cn = tok(cn_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    hs_cp3 = model(**enc_cp, output_hidden_states=True).hidden_states[4][:, 0, :]
    hs_cn3 = model(**enc_cn, output_hidden_states=True).hidden_states[4][:, 0, :]
    cls_in4 = torch.cat([hs_cp3, hs_cn3], dim=0).mean(0)
    q_cls4 = model.distilbert.transformer.layer[4].attention.q_lin(cls_in4)

torch.save({"q_cls4": q_cls4.cpu(), "cls_in4": cls_in4.cpu()}, "_q_cls4.pt")

q10 = q_cls4[10*64:11*64].cpu()
q10 = (q10 / q10.norm()).numpy().astype(np.float32)
b_o = base64.b64encode(d_o.cpu().numpy().astype(np.float32).tobytes()).decode("ascii")
b_q10 = base64.b64encode(q10.tobytes()).decode("ascii")

code = f'''"""Rank-1 QK key-boost on L4H10 to prevent [CLS] -> negation-token attention dilution."""
import base64
import numpy as np
import torch

_D_NEG_ORTHO_B64 = "{b_o}"
_Q_CLS_L4H10_B64 = "{b_q10}"


def _decode(b64_str, device, dtype):
    arr = np.frombuffer(base64.b64decode(b64_str), dtype=np.float32).copy()
    return torch.from_numpy(arr).to(device=device, dtype=dtype)


def edit(model):
    k4 = model.distilbert.transformer.layer[4].attention.k_lin.weight
    d_o = _decode(_D_NEG_ORTHO_B64, k4.device, k4.dtype)
    q10 = _decode(_Q_CLS_L4H10_B64, k4.device, k4.dtype)
    k4[10 * 64 : 11 * 64, :].add_(0.30 * torch.outer(q10, d_o))
'''
with open("weight_program.py", "w", encoding="utf-8") as f:
    f.write(code)
print("Saved _q_cls4.pt and wrote weight_program.py")
