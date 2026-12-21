"""Causal scan on ORIGINAL model: zero each attention head / DeltaNet layer output; effect on logp of the actual next token
 in the first 300 loop tokens (copying) vs. before the loop (normal reasoning)."""
from common import *
import problems
from loops import onset
byid = {p["unique_id"]: p for p in problems.PROBLEMS}
tok, model = P.load_model(); S = []
for r in json.load(open("base_all.json", encoding="utf-8")):
    ids = tok(r["text"], add_special_tokens=False)["input_ids"]; o = onset(ids)
    if o is None or not 300 <= o <= 1500: continue
    enc = P.build_inputs(tok, [byid[r["id"]]])["input_ids"][0]; n = len(enc)
    S.append((r["id"], torch.cat([enc, torch.tensor(ids[:o + 300], device=enc.device)])[None], n, n + o))
    if len(S) == 10: break
print("traces", [(s[0], s[3] - s[2]) for s in S], flush=True)
@torch.no_grad()
def score():
    L, N = [], []
    for _, x, n, o in S:
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]; lp = []
        for i in range(n - 1, x.shape[1] - 1, 512):
            j = min(i + 512, x.shape[1] - 1); l = model.lm_head(h[i:j]).float().log_softmax(-1); lp.append(l.gather(1, x[0, i + 1:j + 1, None])[:, 0])
        lp = torch.cat(lp); c = o - n; N.append(lp[:c].mean().item()); L.append(lp[c:].mean().item())
    return sum(L) / len(L), sum(N) / len(N)
t = time.time(); b = score(); print("base logp loop %.4f normal %.4f  (%.1fs per pass)" % (*b, time.time() - t), flush=True)
res = []
for i, l in enumerate(model.model.layers):
    if hasattr(l, "self_attn"): W = l.self_attn.o_proj.weight; parts = [(f"L{i} attn H{h}", slice(h * 256, h * 256 + 256)) for h in range(8)]
    else: W = l.linear_attn.out_proj.weight; parts = [(f"L{i} deltanet (all)", slice(None))]
    for name, c in parts:
        sv = W.data[:, c].clone(); W.data[:, c] = 0; s = score(); W.data[:, c] = sv; res.append((name, s[0] - b[0], s[1] - b[1]))
assert score() == b or print("note: base not exactly restored", score())
json.dump(res, open("headscan.json", "w"))
print("sorted by selective damage to copying (dloop - dnormal):")
for nme, dl, dn in sorted(res, key=lambda r: r[1] - r[2])[:22]: print(f"  {nme:20s} dloop {dl:+.4f} dnormal {dn:+.4f} selective {dl - dn:+.4f}")
