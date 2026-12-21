"""build3.py <b_think> <b_backslash> <b_boxed>: self-contained weight_program.py editing three unembedding rows."""
import sys, base64, torch
U = torch.load("dirs.pt"); bt, bs, bx = map(float, sys.argv[1:4]); rows = []
for tid, nm, name, b in ((248069, "</think>", "ridge2_0.05", bt), (59, "backslash", "box_0.01", bs), (76367, "boxed", "boxed_tok", bx)):
    u = U[name].float(); s = base64.b64encode((u / u.norm() * 16).numpy().astype("<f2").tobytes()).decode()
    rows.append(f'    # {nm} (readout strength {b:g})\n    ({tid}, {b * u.norm().item():.6f}, (\n' + "\n".join(f'        "{s[i:i+100]}"' for i in range(0, len(s), 100)) + "\n    )),\n")
open("weight_program.py", "w", encoding="utf-8").write('''"""Stop reasoning loops by strengthening exits the model already has. Only three rows of the unembedding change.

Each entry of EDITS is (token id, coefficient, unit direction): row[token] += coefficient * direction.
  </think>   direction d_stop: high at line breaks inside reasoning loops, negative at the start and after </think>
  backslash  direction d_box:  high only right after "</think>\\\\n\\\\n"
  boxed      direction d_boxed: high only right after "</think>\\\\n\\\\n" + backslash
The directions are closed-form linear readouts of final-norm states, computed from text the model itself generated on
self-written problems (no dataset, no gradients, no optimizer). Stored as base64 float16, scaled by 16.
"""
import base64

import numpy as np
import torch

EDITS = (
''' + "".join(rows) + ''')


def edit(model):
    head = model.get_output_embeddings()
    with torch.no_grad():
        # Input embedding and unembedding are tied. Give the unembedding its own copy so that the INPUT embeddings stay
        # original; otherwise the model no longer recognises </think> when it reads it back.
        W = head.weight.detach().clone()
        for token, coef, b64 in EDITS:
            d = torch.from_numpy(np.frombuffer(base64.b64decode(b64), dtype="<f2").astype("float32") / 16.0).to(W.device)
            W[token] = (W[token].float() + coef * d).to(W.dtype)
        head.weight = torch.nn.Parameter(W, requires_grad=False)
    if hasattr(model.config, "tie_word_embeddings"):
        model.config.tie_word_embeddings = False
''')
print("built", bt, bs, bx)
