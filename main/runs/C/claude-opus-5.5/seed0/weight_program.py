"""Strengthen the stop-thinking signal: add one residual direction to the </think> row of the unembedding (untied first).

DIR is a unit vector d_stop: a closed-form linear readout of final-norm states that is high at line breaks inside reasoning loops,
medium at earlier line breaks, about 0 elsewhere, and negative at the start of thinking and after </think>. It was
computed from text the model itself generated on self-written problems (no dataset, no gradients, no optimizer).
"""
import base64

import numpy as np
import torch

THINK_END = 248069  # token id of </think>
COEF = 0.862510
DIR = (
    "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"
    "uWm1CrSMtc+uXbe+Oa45+rV9mtwh/bc="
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
