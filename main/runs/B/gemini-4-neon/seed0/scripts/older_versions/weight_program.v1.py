"""Test 1: Amplify Layer 3 compositional negation heads L3H10 and L3H8."""


def edit(model):
    o3 = model.distilbert.transformer.layer[3].attention.out_lin.weight
    # L3H10 (neg_token -> predicate): scale 2.0x
    o3[:, 10 * 64 : 11 * 64].mul_(2.0)
    # L3H8 (compositional negation flip): scale 2.0x
    o3[:, 8 * 64 : 9 * 64].mul_(2.0)
