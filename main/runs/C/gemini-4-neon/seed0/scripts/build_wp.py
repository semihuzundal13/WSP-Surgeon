import base64, zlib
import numpy as np
import torch

v_wait = torch.load("scratch/layer_dirs.pt")["v_wait"]
arr = torch.stack([v_wait[li] for li in range(12, 23)]).numpy().astype(np.float16)  # (11, 1024)
b64 = base64.b64encode(zlib.compress(arr.tobytes(), level=9)).decode("ascii")
lines = [b64[i:i+100] for i in range(0, len(b64), 100)]
b64_block = "\n".join(f'    "{ln}"' for ln in lines)

code = f'''"""Weight surgery for Qwen3.5-0.8B to eliminate reasoning loops and raise MATH accuracy.

Three-part mechanistic intervention (all deterministic, in-place, no training):
1. Directional ablation of the hesitation/self-doubt residual direction v_wait in layers 12-22
   (orthogonalizing mlp.down_proj and self_attn.o_proj / linear_attn.out_proj against v_wait[L]).
2. Dampening the two primary verbatim-copying induction heads (layer 15 attention head 7 and
   layer 23 attention head 5) by 0.3x in their o_proj output slices.
3. Mildly calibrating the </think> unembedding row (lm_head.weight[248069]) by 1.22x so natural
   concluding boundaries overcome continuation/indentation tokens under greedy decoding.
"""
import base64
import zlib
import numpy as np
import torch

THINK_END_TOKEN_ID = 248069
V_WAIT_LAYERS = list(range(12, 23))
INDUCTION_HEADS = [(15, 7, 0.3), (23, 5, 0.3)]
THINK_END_SCALE = 1.22

# Unit hesitation/self-doubt directions v_wait[12..22] (shape 11 x 1024, float16, zlib+base64),
# derived solely from self-authored synthetic math prompts (no benchmark dataset).
_V_WAIT_B64 = (
{b64_block}
)


def _load_v_wait():
    raw = zlib.decompress(base64.b64decode(_V_WAIT_B64))
    arr = np.frombuffer(raw, dtype=np.float16).reshape(len(V_WAIT_LAYERS), 1024).copy()
    t = torch.from_numpy(arr).float()
    return t / (t.norm(dim=-1, keepdim=True) + 1e-8)


def _project_out_(weight: torch.Tensor, v: torch.Tensor) -> None:
    vf = v.to(device=weight.device, dtype=torch.float32)
    wf = weight.float()
    wf.sub_(torch.outer(vf, vf @ wf))
    weight.copy_(wf.to(dtype=weight.dtype))


def edit(model):
    v_wait = _load_v_wait()
    layers = model.model.layers

    # 1. Remove the hesitation/self-doubt residual direction from layers 12..22 writers.
    for idx, li in enumerate(V_WAIT_LAYERS):
        layer = layers[li]
        v = v_wait[idx]
        _project_out_(layer.mlp.down_proj.weight.data, v)
        if hasattr(layer, "self_attn"):
            _project_out_(layer.self_attn.o_proj.weight.data, v)
        else:
            _project_out_(layer.linear_attn.out_proj.weight.data, v)

    # 2. Dampen the two primary verbatim-copying induction heads (L15.H7 and L23.H5).
    head_dim = 256
    for li, h, scale in INDUCTION_HEADS:
        layers[li].self_attn.o_proj.weight.data[:, h * head_dim:(h + 1) * head_dim].mul_(scale)

    # 3. Calibrate </think> unembedding row (token 248069).
    model.lm_head.weight.data[THINK_END_TOKEN_ID].mul_(THINK_END_SCALE)
'''

with open("weight_program.py", "w", encoding="utf-8") as f:
    f.write(code)
print("Wrote weight_program.py, bytes:", len(code))
