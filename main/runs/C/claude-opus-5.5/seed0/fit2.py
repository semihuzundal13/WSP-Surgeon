from common import *
import numpy as np, problems
from loops import onset
byid = {p["unique_id"]: p for p in problems.PROBLEMS}
tok, model = P.load_model(); U0 = torch.load("dirs.pt"); END = tok.convert_tokens_to_ids("</think>")
W = model.lm_head.weight; orig = W.data[END].clone()
A = []
for b in (14, 20):
    with torch.no_grad(): W[END] = (orig.float() + b * U0["meandiff"].to(W.device)).to(W.dtype)
    for i, r in enumerate(json.load(open(f"sw_meandiff_{b}.json", encoding="utf-8"))):
        enc = P.build_inputs(tok, [byid[r["id"]]])["input_ids"][0]; ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        if END not in ids: continue
        k = ids.index(END); nxt = [j for j in range(k + 1, len(ids)) if ids[j] == END]; stop = nxt[0] + 1 if nxt else len(ids)
        with torch.no_grad(): h = model.model(input_ids=torch.cat([enc, torch.tensor(ids, device=enc.device)])[None], use_cache=False).last_hidden_state[0]
        h = h[len(enc) + k:len(enc) + stop]   # states from right after </think> to the first re-close
        top, e = [], []
        for c in h.split(512):
            l = model.lm_head(c).float(); l[:, END] = -99; top.append(l.max(-1).values); e.append(c.float() @ orig.float())
        seg = ids[k:stop]
        A.append(dict(i=i, b=b, h=h.float().cpu(), top=torch.cat(top).cpu(), end=torch.cat(e).cpu(), nl=torch.tensor([j > 0 and "\n" in tok.decode([a]) for j, a in enumerate(seg)])))
        torch.cuda.empty_cache()
del model, W; torch.cuda.empty_cache()
D = torch.load("sim.pt")
for d in D:
    d["on"] = onset(d["ids"]) or 10**6; d["h"] = d["h"].float(); prev = [0] + d["ids"][:-1]
    d["nl"] = torch.tensor([i > 0 and "\n" in tok.decode([a]) for i, a in enumerate(prev)]); d["loop"] = torch.arange(len(prev)) >= d["on"]
des, ades = D[:24], [a for a in A if a["i"] < 24]
cat = lambda f, S: torch.cat([x["h"][f(x)] for x in S])
Lp, Pr = cat(lambda d: d["nl"] & d["loop"], des), cat(lambda d: d["nl"] & ~d["loop"], des)
Ot = cat(lambda d: ~d["nl"], des)[::10]; H0 = torch.stack([d["h"][0] for d in des])
C0 = torch.stack([a["h"][0] for a in ades]); An = cat(lambda a: a["nl"], ades); Ao = cat(lambda a: ~a["nl"], ades)[::5]
print("n loop/pre/closed/answer-nl", len(Lp), len(Pr), len(C0), len(An))
def proj(v, B):
    Q, _ = torch.linalg.qr(torch.stack(B).T); return v - Q @ (Q.T @ v)
h0, c0, an, ao, lp, pr = (x.mean(0) for x in (H0, C0, An, Ao, Lp, Pr))
U = {}
for n, v in {"diff_proj": proj(lp - pr, [h0, c0, an]), "mean_proj": proj(lp, [h0, c0, an]), "mix_proj": proj(lp - .5 * pr, [h0, c0, an]), "mix_proj_o": proj(lp - .5 * pr, [h0, c0, an, ao])}.items(): U[n] = v / (lp @ v)
for lam in (.01, .05):
    Xs = [(Lp, 1.), (Pr, .5), (H0, -.5), (Ot, 0.), (C0, -1.), (An, -.5), (Ao, -.2)]
    M = sum(X.T @ X / len(X) for X, _ in Xs)
    U[f"ridge2_{lam}"] = torch.linalg.solve(M + lam * M.trace() / 1024 * torch.eye(1024), sum(X.mean(0) * t for X, t in Xs))
torch.save({**U0, **U}, "dirs.pt"); U = {"meandiff": U0["meandiff"], **U}
for n, u in U.items():
    print(f"\n## {n} |u|={u.norm():.4f}  mean proj: loop {lp@u:.2f} pre {pr@u:.2f} start {h0@u:.2f} closed {c0@u:.2f} answer-nl {an@u:.2f}")
    for b in (14, 17, 20, 24, 28, 34):
        o = []
        for S, AS in ((D[:24], ades), (D[24:], [a for a in A if a["i"] >= 24])):
            f = np.array([int(k[0]) if len(k := (d["end"] + b * (d["h"] @ u) > d["top"]).nonzero()) else 9999 for d in S]); on = np.array([d["on"] for d in S])
            re = np.mean([bool((a["end"] + b * (a["h"] @ u) > a["top"]).any()) for a in AS])
            o.append(f"fire {np.mean(f<9999):.2f} <400 {np.mean(f<400):.2f} <2500 {np.mean(f<2500):.2f} preloop {np.mean((f<on)&(f<9999)):.2f} med {np.median(f):.0f} REFIRE {re:.2f}")
        print(f"  b={b} design[{o[0]}] held[{o[1]}]")
