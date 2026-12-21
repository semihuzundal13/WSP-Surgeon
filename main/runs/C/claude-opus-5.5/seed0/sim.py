from common import *
import problems, numpy as np, re
R = json.load(open("base_all.json", encoding="utf-8")); byid = {p["unique_id"]: p for p in problems.PROBLEMS}
tok, model = P.load_model()
END = tok.convert_tokens_to_ids("</think>"); W = model.lm_head.weight
print("tied", W is model.model.embed_tokens.weight, "row norm", W[END].float().norm().item(), "mean norm", W[:200000:50].float().norm(dim=1).mean().item())
D = []
for r in R:
    enc = P.build_inputs(tok, [byid[r["id"]]])["input_ids"][0]; ids = tok(r["text"], add_special_tokens=False)["input_ids"]
    full = torch.cat([enc, torch.tensor(ids, device=enc.device)])[None]
    with torch.no_grad(): h = model.model(input_ids=full, use_cache=False).last_hidden_state[0, len(enc) - 1:-1]
    mx, e, am = [], [], []
    for c in h.split(512):
        l = model.lm_head(c).float(); e.append(l[:, END].clone()); l[:, END] = -99; m = l.max(-1); mx.append(m.values)
    s = [tok.decode([i]) for i in ids]; cum = np.cumsum([len(x) for x in s])
    t = "".join(s); pos = t.replace("dfrac", "frac").find(r["gold"]) 
    D.append(dict(id=r["id"], ids=ids, h=h.half().cpu(), top=torch.cat(mx).cpu(), end=torch.cat(e).cpu()))
    torch.cuda.empty_cache()
torch.save(D, "sim.pt")
top = torch.cat([d["top"] for d in D]); end = torch.cat([d["end"] for d in D])
nl = torch.tensor([("\n" in tok.decode([a])) for d in D for a in [0] + d["ids"][:-1]])
print("end logit quantiles newline", end[nl].quantile(torch.tensor([.05,.25,.5,.75,.95])).tolist(), "other", end[~nl][:500000].quantile(torch.tensor([.05,.5,.95,.999])).tolist(), "top@nl", top[nl].median().item())
def sim(name, f):
    first, ctx = [], []
    for d in D:
        k = (f(d) > d["top"]).nonzero()
        first.append(int(k[0]) if len(k) else 9999)
        if len(k): ctx.append(tok.decode(d["ids"][max(0, first[-1] - 22):first[-1]]))
    a = np.array(first); print(f"\n## {name}: fires {np.mean(a<9999):.2f} <150tok {np.mean(a<150):.2f} first-quartiles {np.quantile(a,[.1,.25,.5,.75])}")
    for c in ctx[:7]: print("   ", repr(c))
for s in (1.3, 1.5, 1.7, 2.0, 2.4): sim(f"scale {s}", lambda d: d["end"] * s)
for b in (5, 7, 9, 11): sim(f"bias {b}", lambda d: d["end"] + b)
