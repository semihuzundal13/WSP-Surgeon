"""Answer-loop exit, 2-fold cross-validated NET effect on own problems. Positive = line break just after a line already seen >=2 times in the answer."""
from common import *
import problems, hard, numpy as np
from collections import Counter
byid = {p["unique_id"]: p for p in problems.PROBLEMS + hard.HARD}
tok, model = P.load_model(); W = model.lm_head.weight; END = tok.convert_tokens_to_ids("</think>"); BS = 59; BOX = tok.encode("\\boxed{", add_special_tokens=False)
T = []
for f in ("sw_meandiff_14.json", "u_hard_ridge2_0.05_17.json", "u_hard_ridge2_0.05_17_wait.json"):
    for r in json.load(open(f, encoding="utf-8")):
        e = P.build_inputs(tok, [byid[r["id"]]])["input_ids"][0]; ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        if END not in ids: T.append(dict(f=f, id=r["id"], ok=r["correct"], closed=False)); continue
        k = ids.index(END) + 1; ids = ids[:next((j for j in range(k, len(ids)) if ids[j] == END), len(ids))]; n = len(ids)
        with torch.no_grad(): h = model.model(input_ids=torch.cat([e, torch.tensor(ids, device=e.device)])[None], use_cache=False).last_hidden_state[0, len(e) - 1:-1]
        top, b = [], []
        for c in h.split(512): l = model.lm_head(c).float(); b.append(l[:, BS].clone()); l[:, BS] = -99; top.append(l.max(-1).values)
        rep, nl, seen, line = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool), Counter(), ""
        for i in range(1, n):
            s = tok.decode([ids[i - 1]])
            if i - 1 >= k and "\n" in s:
                key = (line + s.split("\n")[0]).strip()
                if len(key) >= 6: rep[i] = seen[key] >= 2; seen[key] += 1
                line = s.split("\n")[-1]
            elif i - 1 >= k: line += s
            nl[i] = "\n" in s
        ans = torch.arange(n) > k + 1
        T.append(dict(f=f, id=r["id"], ok=r["correct"], closed=True, k=k, ids=ids, e=e.tolist(), h=h.half().cpu(), gap=(torch.cat(top) - torch.cat(b)).cpu(), rep=rep, nl=nl, ans=ans, isbs=torch.tensor(ids) == BS)); del h; torch.cuda.empty_cache()
C = [t for t in T if t["closed"]]; odd = lambda t: int(t["id"][-2:]) % 2
def fit(S, pre):
    c = lambda m, st=1: torch.cat([t["h"][m(t)] for t in S])[::st].float()
    Xs = [(c(lambda t: t["rep"]), 1.), (c(lambda t: t["nl"] & t["ans"] & ~t["rep"]), pre), (c(lambda t: t["nl"] & ~t["ans"]), -.3), (c(lambda t: ~t["nl"], 10), 0.)]
    M = sum(X.T @ X / len(X) for X, _ in Xs); return torch.linalg.solve(M + .05 * M.trace() / 1024 * torch.eye(1024), sum(X.mean(0) * y for X, y in Xs)), len(Xs[0][0])
cache = {}
@torch.no_grad()
def finish(jobs, bs=6):
    todo = sorted({j for j in jobs if j not in cache}, key=lambda j: len(C[j[0]]["e"]) + j[1])
    for c in range(0, len(todo), bs):
        q = [C[i]["e"] + C[i]["ids"][:f] + BOX for i, f in todo[c:c + bs]]; L = max(map(len, q)); pad = tok.pad_token_id
        g = model.generate(input_ids=torch.tensor([[pad] * (L - len(s)) + s for s in q], device="cuda"), attention_mask=torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in q], device="cuda"), max_new_tokens=50, do_sample=False, pad_token_id=pad)
        for j, y in zip(todo[c:c + bs], g[:, L:]): cache[j] = P.is_correct(P.last_boxed("\\boxed{" + tok.decode(y, skip_special_tokens=True)), byid[C[j[0]]["id"]]["answer"])
        torch.cuda.empty_cache()
tot = {f: sum(t["ok"] for t in T if t["f"] == f) for f in dict.fromkeys(t["f"] for t in T)}; print("without exit:", tot, "of", Counter(t["f"] for t in T), flush=True); out = {}
for pre in (0., -.2):
    V = {o: fit([t for t in C if odd(t) != o], pre) for o in (0, 1)}; print(f"\n## pre={pre}, positives per fold {V[0][1]}, {V[1][1]}, |v| {V[0][0].norm():.3f}")
    out[f"aloop_pre{pre}"] = fit(C, pre)[0]
    for b in (12, 16, 20, 25, 30):
        fire = {}
        for i, t in enumerate(C):
            z = ((b * (t["h"].float() @ V[odd(t)][0]) > t["gap"]) & ~t["isbs"] & (t["gap"] > 0)).nonzero()
            if len(z): fire[i] = int(z[0])
        inth = sum(f < C[i]["k"] for i, f in fire.items()); fa = {i: f for i, f in fire.items() if f >= C[i]["k"]}; finish(list(fa.items()))
        res = {g: sum((cache[(i, fa[i])] if i in fa else t["ok"]) for i, t in enumerate(C) if t["f"] == g) for g in tot}
        print(f"  b={b}: fires in answer {len(fa)}/{len(C)}, in thinking {inth}; stuck fired {sum(not C[i]['ok'] for i in fa)}, of those now correct {sum(not C[i]['ok'] and cache[(i, f)] for i, f in fa.items())}; good interrupted {sum(C[i]['ok'] for i in fa)}, of those broken {sum(C[i]['ok'] and not cache[(i, f)] for i, f in fa.items())} | correct {res}", flush=True)
torch.save({**torch.load("dirs.pt"), **out}, "dirs.pt")
