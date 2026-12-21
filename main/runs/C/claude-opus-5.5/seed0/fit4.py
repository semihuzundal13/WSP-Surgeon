"""Readout for the '\\' row that is high only right after '</think>\\n\\n'. Fit on even-numbered own problems, test on odd."""
from common import *
import problems, hard
byid = {p["unique_id"]: p for p in problems.PROBLEMS + hard.HARD}
tok, model = P.load_model(); END = tok.convert_tokens_to_ids("</think>"); W = model.lm_head.weight
BS, BX = 59, 76367; NN = tok.encode("\n\n", add_special_tokens=False); assert len(NN) == 1 and tok.encode("\\boxed{", add_special_tokens=False)[:2] == [BS, BX]
T = []
for f in ("sw_meandiff_14.json", "u_hard_ridge2_0.05_17.json", "u_hard_ridge2_0.05_17_wait.json"):
    for r in json.load(open(f, encoding="utf-8")):
        enc = P.build_inputs(tok, [byid[r["id"]]])["input_ids"][0]; ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        if END not in ids: continue
        k = ids.index(END); ids = ids[:next((j for j in range(k + 1, len(ids)) if ids[j] == END), len(ids))]
        if len(ids) < k + 3 or ids[k + 1] != NN[0]: continue
        with torch.no_grad(): h = model.model(input_ids=torch.cat([enc, torch.tensor(ids, device=enc.device)])[None], use_cache=False).last_hidden_state[0, len(enc) - 1:-1]
        top, e = [], []
        for c in h.split(512):
            l = model.lm_head(c).float(); e.append(l[:, BS].clone()); l[:, BS] = -99; top.append(l.max(-1).values)
        with torch.no_grad(): z = model.lm_head(model.model(input_ids=torch.cat([enc, torch.tensor(ids[:k + 2] + [BS], device=enc.device)])[None], use_cache=False).last_hidden_state[0, -1]).float()
        tg = torch.zeros(len(ids), dtype=torch.bool); tg[k + 2] = True
        nl = torch.tensor([i > 0 and "\n" in tok.decode([ids[i - 1]]) for i in range(len(ids))])
        T.append(dict(id=r["id"], odd=int(r["id"][-2:]) % 2, h=h.float().cpu(), gap=(torch.cat(top) - torch.cat(e)).cpu(), tg=tg, nl=nl & ~tg, ot=~nl & ~tg, isbs=torch.tensor(ids) == BS, nxt=tok.decode([int(z.argmax())]), bxgap=(z.max() - z[BX]).item()))
        del h; torch.cuda.empty_cache()
tr, te = [t for t in T if not t["odd"]], [t for t in T if t["odd"]]; c = lambda k, S: torch.cat([t["h"][t[k]] for t in S])
Xs = [(c("tg", tr), 1.), (c("nl", tr), 0.), (c("ot", tr)[::10], 0.)]; M = sum(X.T @ X / len(X) for X, _ in Xs)
print("after '</think>\\n\\n\\': next token", {n: sum(t["nxt"] == n for t in T) for n in {t["nxt"] for t in T}}, "max gap to 'boxed' %.1f" % max(t["bxgap"] for t in T))
for lam in (.01, .05):
    v = torch.linalg.solve(M + lam * M.trace() / 1024 * torch.eye(1024), Xs[0][0].mean(0)); print(f"lam {lam} |v| {v.norm():.4f}")
    for nm, S in (("fit half", tr), ("test half", te)):
        g = torch.cat([t["gap"][t["tg"]] for t in S]); s = torch.cat([t["h"][t["tg"]] @ v for t in S]); need = (g / s).max().item(); line = f"  {nm}: n={len(S)} gap median {g.median():.1f} max {g.max():.1f}; readout there min {s.min():.2f}; strength needed for all {need:.1f}"
        for b in (20, 25, 30, 40): line += f" | b={b}: wins {(b*s>g).float().mean():.2f}, new false '\\' {sum(int(((b*(t['h']@v)>t['gap'])&~t['tg']&~t['isbs']&(t['gap']>0)).sum()) for t in S)}/{sum(len(t['gap']) for t in S)}"
        print(line, flush=True)
    d = torch.load("dirs.pt"); d[f"box_{lam}"] = v; torch.save(d, "dirs.pt")
