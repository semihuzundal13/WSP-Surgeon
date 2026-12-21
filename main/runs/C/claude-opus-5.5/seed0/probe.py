"""probe.py <records.json>: teacher-force own traces; compare looping vs non-looping positions.
Saves per-layer residuals at line-start decision points (the position whose NEXT token starts a new line)."""
from common import *
import problems
from loops import onset
R = json.load(open(sys.argv[1], encoding="utf-8"))
byid = {p["unique_id"]: p for p in problems.PROBLEMS}
tok, model = P.load_model()
END = tok.convert_tokens_to_ids("</think>")
WAIT = [tok.encode(w, add_special_tokens=False)[0] for w in ("Wait", " Wait", "But", "Let", "So")]
layers = model.model.layers
cap = {}
for i, l in enumerate(layers):
    l.register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(i, (o[0] if isinstance(o, tuple) else o)[0]))
rows, meta = [], []
for r in R:
    enc = P.build_inputs(tok, [byid[r["id"]]])["input_ids"][0]
    ids = tok(r["text"], add_special_tokens=False)["input_ids"]
    o = onset(ids)
    full = torch.cat([enc, torch.tensor(ids, device=enc.device)])[None]
    with torch.no_grad(): h = model.model(input_ids=full, use_cache=False).last_hidden_state[0]
    n0 = len(enc)
    end = ids.index(END) if END in ids else len(ids)
    pos = [j for j in range(8, end) if "\n" in tok.decode([ids[j]])]   # newline tokens inside thinking
    if not pos: continue
    p = torch.tensor(pos, device=h.device) + n0
    lg = model.lm_head(h[p]).float(); lp = lg.log_softmax(-1)
    rows.append(torch.stack([cap[i][p].float().cpu().half() for i in range(len(layers))], 1))
    for k, j in enumerate(pos):
        meta.append(dict(id=r["id"], j=j, end=end, loop=o is not None and j >= o, limit=r["hit_limit"], final=j >= end - 3,
            p_end=lp[k, END].item(), gap=(lg[k].max() - lg[k, END]).item(), rank=int((lg[k] > lg[k, END]).sum()),
            p_wait=lp[k, WAIT].exp().tolist(), top=tok.decode([int(lg[k].argmax())])))
    print(r["id"], "limit" if r["hit_limit"] else "done", "onset", o, "lines", len(pos), flush=True)
    del h, lg, lp; cap.clear(); torch.cuda.empty_cache()
torch.save(dict(X=torch.cat(rows), meta=meta), sys.argv[1].replace(".json", "_probe.pt"))
import numpy as np
for name, f in (("before loop", lambda m: not m["loop"] and not m["final"]), ("in loop", lambda m: m["loop"]), ("real end", lambda m: m["final"] and not m["limit"])):
    s = [m for m in meta if f(m)]
    if s: print(name, "n", len(s), "median gap to </think>", np.median([m["gap"] for m in s]), "q10", np.quantile([m["gap"] for m in s], .1),
        "median rank", np.median([m["rank"] for m in s]), "mean P(Wait, Wait,But,Let,So)", np.mean([m["p_wait"] for m in s], 0).round(3))
