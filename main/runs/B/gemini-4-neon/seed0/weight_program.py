"""Surgical weight edit for Patient B (DistilBERT-SST2 negation robustness).

Edits only 12 rows of `distilbert.embeddings.word_embeddings.weight` (9,216 / 66,955,010
weights = 0.0138%), corresponding to the 12 standalone negation tokens:
  not, no, never, nothing, none, nobody, nor, neither, without, hardly, barely, cannot.

Two complementary, causally verified operations:
1. Rare-negation compositional alignment: interpolate the 11 rarer negation embeddings
   25% toward the embedding of `not` (id=2025), transferring `not`'s cleaner compositional
   negation representation onto rarer negation words.
2. Sentiment-axis debiasing: project out the negative component along the model's own
   embedding-space sentiment direction (defined by 12 positive vs. 12 negative adjective
   anchors) from all 12 negation embeddings, removing the spurious negative-sentiment
   prior before it is read out by the Layer 4 negation-attending heads (L4H5, L4H10).
"""
import torch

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
ALL_NEG_IDS = [NOT_ID] + RARE_NEG_IDS

# Positive and negative adjective anchors defining the embedding-space sentiment direction:
# POS: good, great, wonderful, brilliant, excellent, amazing, funny, entertaining, charming, moving, warm, smart
# NEG: bad, terrible, awful, boring, dull, horrible, stupid, poor, flat, weak, slow, worst
POS_IDS = [2204, 2307, 6919, 8235, 6581, 6429, 6057, 14036, 11951, 3048, 4010, 6047]
NEG_IDS = [2919, 6659, 9643, 11771, 10634, 9202, 5236, 3532, 4257, 5410, 4030, 5409]


def edit(model):
    E = model.distilbert.embeddings.word_embeddings.weight

    # Compute unit sentiment direction directly from the model's own word embeddings
    sent_dir = E[POS_IDS].mean(dim=0) - E[NEG_IDS].mean(dim=0)
    sent_dir = sent_dir / sent_dir.norm()

    # Step 1: Interpolate the 11 rarer negation embeddings toward `not` (t = 0.25)
    e_not = E[NOT_ID].clone()
    t = 0.25
    for idx in RARE_NEG_IDS:
        E[idx].mul_(1.0 - t).add_(e_not, alpha=t)

    # Step 2: Orthogonalize all 12 negation embeddings against the negative sentiment direction
    for idx in ALL_NEG_IDS:
        proj = torch.dot(E[idx], sent_dir)
        if proj < 0:
            E[idx].sub_(sent_dir, alpha=proj.item())
