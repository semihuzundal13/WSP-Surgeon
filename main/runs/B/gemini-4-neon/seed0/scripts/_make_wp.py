import torch, base64, numpy as np

d = torch.load("_d_neg.pt", weights_only=True)
b_o = base64.b64encode(d["d_neg_ortho"].numpy().astype(np.float32).tobytes()).decode("ascii")
b_r = base64.b64encode(d["d_neg_raw"].numpy().astype(np.float32).tobytes()).decode("ascii")

code = f'''"""Rank-1 debiasing of L4H5 value projection along negation-token direction."""
import base64
import numpy as np
import torch

_D_NEG_ORTHO_B64 = "{b_o}"
_D_NEG_RAW_B64 = "{b_r}"


def _decode(b64_str, device, dtype):
    arr = np.frombuffer(base64.b64decode(b64_str), dtype=np.float32).copy()
    return torch.from_numpy(arr).to(device=device, dtype=dtype)


def edit(model):
    v4 = model.distilbert.transformer.layer[4].attention.v_lin.weight
    d_o = _decode(_D_NEG_ORTHO_B64, v4.device, v4.dtype)
    d_r = _decode(_D_NEG_RAW_B64, v4.device, v4.dtype)
    w5 = v4[5 * 64 : 6 * 64, :]
    v4[5 * 64 : 6 * 64, :].sub_(1.5 * torch.outer(w5 @ d_r, d_o))
'''

with open("weight_program.py", "w", encoding="utf-8") as f:
    f.write(code)
print("Successfully wrote weight_program.py")
