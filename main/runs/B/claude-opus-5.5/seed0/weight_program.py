"""Surgery on DistilBERT SST-2, transformer layer 3 (0-indexed). No training, no data, deterministic.

1. Head 8 carries contrast/conjunction information: words before "but" attend to it. Write it out 2.5x stronger.
2. MLP neuron 1754 detects a negated negative ("not bad") and pushes toward positive. Make it fire more easily.
"""
LAYER = 3
HEAD, HEAD_DIM, HEAD_GAIN = 8, 64, 2.5
NEURON, BIAS_SHIFT = 1754, 1.5


def edit(model):
    layer = model.distilbert.transformer.layer[LAYER]
    # columns of out_lin that read head 8's output
    layer.attention.out_lin.weight[:, HEAD * HEAD_DIM:(HEAD + 1) * HEAD_DIM] *= HEAD_GAIN
    layer.ffn.lin1.bias[NEURON] += BIAS_SHIFT
