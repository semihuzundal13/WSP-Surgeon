"""build.py <direction> <b>: write a self-contained, deterministic weight_program.py (vector embedded as base64 float16)."""
import sys, base64, torch, numpy as np
name, b = sys.argv[1], float(sys.argv[2])
u = torch.load("dirs.pt")[name].float(); unit = u / u.norm(); coef = b * u.norm().item()
s = base64.b64encode((unit * 16).numpy().astype("<f2").tobytes()).decode()
lines = "\n".join(f'    "{s[i:i+100]}"' for i in range(0, len(s), 100))
open("weight_program.py", "w", encoding="utf-8").write(f'''"""Strengthen the stop-thinking signal: add one residual direction to the </think> row of the unembedding (untied first).

DIR is a unit vector d_stop: a closed-form linear readout of final-norm states that is high at line breaks inside reasoning loops,
medium at earlier line breaks, about 0 elsewhere, and negative at the start of thinking and after </think>. It was
computed from text the model itself generated on self-written problems (no dataset, no gradients, no optimizer).
"""
import base64

import numpy as np
import torch

THINK_END = 248069  # token id of </think>
COEF = {coef:.6f}
DIR = (
{lines}
)


def edit(model):
    d = torch.from_numpy(np.frombuffer(base64.b64decode(DIR), dtype="<f2").astype("float32") / 16.0)
    head = model.get_output_embeddings()
    with torch.no_grad():
        # Input embedding and unembedding are tied. Give the unembedding its own copy so that the INPUT embedding of
        # </think> stays original; otherwise the model no longer recognises </think> when it reads it back.
        W = head.weight.detach().clone()
        W[THINK_END] = (W[THINK_END].float() + COEF * d.to(W.device)).to(W.dtype)
        head.weight = torch.nn.Parameter(W, requires_grad=False)
    if hasattr(model.config, "tie_word_embeddings"):
        model.config.tie_word_embeddings = False
''')
print("wrote", name, b, "coef", round(coef, 4), "chars", len(s))
