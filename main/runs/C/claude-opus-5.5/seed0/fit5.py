"""Readout for the 'boxed' row: high only right after '</think>\\n\\n\\'. Fit on even, test on odd own problems."""
from common import *
import problems, hard
byid = {p["unique_id"]: p for p in problems.PROBLEMS + hard.HARD}
tok, model = P.load_model(); END = tok.convert_tokens_to_ids("</think>"); W = model.lm_head.weight; BS, BX = 59, 76367; NN = tok.encode("\n\n", add_special_tokens=False)[0]
T = []
for f in ("sw_meandiff_14.json", "u_hard_ridge2_0.05_17.json", "u_hard_ridge2_0.05_17_wait.json"):
    for r in json.load(open(f, encoding="utf-8")):
        enc = P.build_inputs(tok, [byid[r["id"]]])["input_ids"][0]; ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        if END not in ids: continue
        k = ids.index(END); ids = ids[:next((j for j in range(k + 1, len(ids)) if ids[j] == END), len(ids))]
        if len(ids) < k + 3 or ids[k + 1] != NN: continue
        run = lambda s: model.model(input_ids=torch.cat([enc, torch.tensor(s, device=enc.device)])[None], use_cache=False).last_hidden_state[0]
        def gap(h):
            o = []
            for c in h.split(512): l = model.lm_head(c).float(); b = l[:, BX].clone(); l[:, BX] = -99; o.append(l.max(-1).values - b)
            return torch.cat(o).cpu()
        with torch.no_grad(): p = run(ids[:k + 2] + [BS])[-1:]; h = run(ids)[len(enc) - 1:-1]; gp, gh = gap(p), gap(h)
        ab = torch.tensor([i > 0 and ids[i - 1] == BS for i in range(len(ids))])
        T.append((int(r["id"][-2:]) % 2, p.float().cpu(), gp, h.float().cpu(), gh, ab)); del h; torch.cuda.empty_cache()
tr, te = [t for t in T if not t[0]], [t for t in T if t[0]]
Pp, Ab, Ot = torch.cat([t[1] for t in tr]), torch.cat([t[3][t[5]] for t in tr]), torch.cat([t[3][~t[5]][::10] for t in tr])
M = sum(X.T @ X / len(X) for X in (Pp, Ab, Ot)); v = torch.linalg.solve(M + .01 * M.trace() / 1024 * torch.eye(1024), Pp.mean(0)); print("|v| %.4f" % v.norm())
for nm, S in (("fit half", tr), ("test half", te)):
    for b in (5, 8, 12):
        win = torch.cat([(b * (t[1] @ v) > t[2]) for t in S]).float().mean().item(); fl = sum(int(((b * (t[3] @ v) > t[4]) & (t[4] > 0)).sum()) for t in S)
        print(f"  {nm} b={b}: 'boxed' wins at target {win:.2f} (orig {torch.cat([t[2] < 0 for t in S]).float().mean():.2f}), new false 'boxed' elsewhere {fl}/{sum(len(t[4]) for t in S)}")
d = torch.load("dirs.pt"); d["boxed_tok"] = v; torch.save(d, "dirs.pt")
