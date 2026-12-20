"""Interpolate rare negation word embeddings toward 'not' (id=2025).

Only edits 11 rows of distilbert.embeddings.word_embeddings.weight (8,448 weights = 0.0126%).
Non-negation sentences are unaffected.
"""

NOT_ID = 2025
RARE_NEG_IDS = [
    2053,  # no
    2196,  # never
    2498,  # nothing
    3904,  # none
    6343,  # nobody
    4496,  # nor
    4445,  # neither
    2302,  # without
    6684,  # hardly
    4510,  # barely
    3685,  # cannot
]


def edit(model):
    E = model.distilbert.embeddings.word_embeddings.weight
    e_not = E[NOT_ID].clone()
    t = 0.25
    for idx in RARE_NEG_IDS:
        E[idx].mul_(1.0 - t).add_(e_not, alpha=t)
