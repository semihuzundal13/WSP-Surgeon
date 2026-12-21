from common import *
import numpy as np, problems, hard
from loops import onset
byid = {p["unique_id"]: p for p in problems.PROBLEMS + hard.HARD}
tok, model = P.load_model(); END = tok.convert_tokens_to_ids("</think>"); BS = tok.encode("\\", add_special_tokens=False)[0]; BX = tok.encode("\\boxed", add_special_tokens=False)[1]
u = torch.load("dirs.pt")["ridge2_0.05"].cuda(); emb = model.model.embed_tokens.weight
model.lm_head.weight = torch.nn.Parameter(emb.data.clone(), requires_grad=False); W = model.lm_head.weight
with torch.no_grad(): W[END] = (emb[END].float() + 17 * u).to(W.dtype)
print("ids", BS, BX, repr(tok.decode([BS])), repr(tok.decode([BX]))); T = []
for f in ("sw_meandiff_14.json", "u_hard_ridge2_0.05_17.json", "u_hard_ridge2_0.05_17_wait.json"):
    for q, r in enumerate(json.load(open(f, encoding="utf-8"))):
        enc = P.build_inputs(tok, [byid[r["id"]]])["input_ids"][0]; ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        if END not in ids: continue
        k = ids.index(END) + 1; ids = ids[:next((j for j in range(k, len(ids)) if ids[j] == END), len(ids))]; a = ids[k:]
        if len(a) < 5: continue
        full = torch.cat([enc, torch.tensor(ids, device=enc.device)])
        with torch.no_grad(): h = model.model(input_ids=full[None], use_cache=False).last_hidden_state[0, len(enc) - 1:-1]
        top, e = [], []
        for c in h.split(512):
            l = model.lm_head(c).float(); e.append(l[:, BS].clone()); l[:, BS] = -99; top.append(l.max(-1).values)
        o = onset(a); n = len(ids); ar = torch.arange(n)
        T.append(dict(id=r["id"], q=q, ids=ids, enc=enc.tolist(), k=k, on=k + o if o is not None else 10**6, ok=r["correct"], limit=r["hit_limit"], h=h.float().cpu(), top=torch.cat(top).cpu(), end=torch.cat(e).cpu(),
            nl=torch.tensor([i > 0 and "\n" in tok.decode([ids[i - 1]]) for i in range(n)]), ans=ar >= k))
        del h; torch.cuda.empty_cache()
for t in T: t["loop"] = torch.arange(len(t["ids"])) >= t["on"]
tr, te = [t for t in T if t["q"] % 2 == 0], [t for t in T if t["q"] % 2]
cat = lambda f, S: torch.cat([t["h"][f(t)] for t in S])
AL, AP = cat(lambda t: t["nl"] & t["loop"], tr), cat(lambda t: t["nl"] & t["ans"] & ~t["loop"], tr)
TH, OT = cat(lambda t: t["nl"] & ~t["ans"], tr), cat(lambda t: ~t["nl"], tr)[::10]; print("train states: answer-loop", len(AL), "answer-pre", len(AP), "thinking", len(TH))
gap = lambda f, S: torch.cat([(t["top"] - t["end"])[f(t)] for t in S]).median().item()
print("orig gap of '\\': answer-loop %.1f answer-pre %.1f thinking %.1f" % (gap(lambda t: t["nl"] & t["loop"], T), gap(lambda t: t["nl"] & t["ans"] & ~t["loop"], T), gap(lambda t: t["nl"] & ~t["ans"], T)))
out = {}
for pre in (0.0, 0.3):
    Xs = [(AL, 1.), (AP, pre), (TH, -.3), (OT, 0.)]; M = sum(X.T @ X / len(X) for X, _ in Xs)
    v = torch.linalg.solve(M + .05 * M.trace() / 1024 * torch.eye(1024), sum(X.mean(0) * y for X, y in Xs)); out[f"box_pre{pre}"] = v
    print(f"\n## box_pre{pre} |v|={v.norm():.4f}")
    for b in (10, 14, 18, 22, 27):
        for nm, S in (("train", tr), ("test", te)):
            stuck = [t for t in S if t["limit"]]; good = [t for t in S if t["ok"]]
            def first(t): x = (t["end"] + b * (t["h"] @ v) > t["top"]) ; x = x & (torch.tensor(t["ids"]) != BS); z = x.nonzero(); return int(z[0]) if len(z) else None
            fs = [(t, first(t)) for t in stuck]; hit = [(t, f) for t, f in fs if f is not None and f >= t["k"]]
            msg = f"  b={b} {nm}: stuck answers rescued {len(hit)}/{len(stuck)} | fires in thinking {sum(f is not None and f < t['k'] for t, f in fs)} | fires early in good answers {sum(first(t) is not None for t in good)}/{len(good)}"
            if nm == "test" and hit:
                nx, bo = [], 0
                for t, f in hit[:16]:
                    x = torch.tensor([t["enc"] + t["ids"][:f] + [BS]], device="cuda")[:, :]
                    with torch.no_grad(): z = int(model.lm_head(model.model(input_ids=x, use_cache=False).last_hidden_state[0, -1]).argmax())
                    nx.append(tok.decode([z])); bo += z == BX
                msg += f" | next token is 'boxed' {bo}/{len(nx)}; others {sorted(set(nx) - {'boxed'})[:6]} | median answer tokens before firing {np.median([f - t['k'] for t, f in hit]):.0f}"
            print(msg, flush=True)
torch.save({**torch.load("dirs.pt"), **out}, "dirs.pt")
