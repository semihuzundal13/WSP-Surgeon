"""Make the model stop after its box: refit the '\\' readout with 'line break after a finished box' as a negative, and
 fit a small <|im_end|> readout for that state. Fit on even, test on odd own problems. GPU: run alone."""
from common import *
import problems, hard
byid = {p["unique_id"]: p for p in problems.PROBLEMS + hard.HARD}
tok, model = P.load_model(); W = model.lm_head.weight; END = tok.convert_tokens_to_ids("</think>"); EOT = tok.convert_tokens_to_ids("<|im_end|>"); BS = 59
enc1 = lambda s: tok.encode(s, add_special_tokens=False); NN = enc1("\n\n")[0]
print("generation eos:", model.generation_config.eos_token_id, "im_end:", EOT)
tgt, nl, ot, post = {0: [], 1: []}, {0: [], 1: []}, {0: [], 1: []}, {0: [], 1: []}; G = {0: [], 1: []}
for f in ("sw_meandiff_14.json", "u_hard_ridge2_0.05_17.json", "u_hard_ridge2_0.05_17_wait.json"):
    for r in json.load(open(f, encoding="utf-8")):
        p = byid[r["id"]]; o = int(r["id"][-2:]) % 2; e = P.build_inputs(tok, [p])["input_ids"][0]; ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        if END not in ids: continue
        k = ids.index(END); L = len(e)
        run = lambda s: model.model(input_ids=torch.cat([e, torch.tensor(s, device=e.device)])[None], use_cache=False).last_hidden_state[0, L - 1:]
        with torch.no_grad():
            h = run(ids[:k + 1] + [NN]); tgt[o].append(h[-1:].float().cpu())
            s = ids[:k + 1]; m = torch.tensor([i > 0 and "\n" in tok.decode([s[i - 1]]) for i in range(len(s))])
            nl[o].append(h[:len(s)][m].float().cpu()); ot[o].append(h[:len(s)][~m][::10].float().cpu())
            for tail in ("\n", "\n\n"):      # state after a finished box + line break(s); the box content is the model's own prediction or a dummy
                x = run(ids[:k + 1] + [NN] + enc1("\\boxed{" + (r["pred"] or "12") + "}" + tail))[-1:]; l = model.lm_head(x)[0].float()
                post[o].append(x.float().cpu()); G[o].append((tail, tok.decode([int(l.argmax())]), (l.max() - l[EOT]).item(), (l.max() - l[BS]).item()))
        del h; torch.cuda.empty_cache()
C = {k: {o: torch.cat(v[o]) for o in (0, 1)} for k, v in dict(tgt=tgt, nl=nl, ot=ot, post=post).items()}
old = torch.load("dirs.pt")["box_0.01"]
def ridge(pos, negs):
    X = [pos] + negs; M = sum(x.T @ x / len(x) for x in X); return torch.linalg.solve(M + .01 * M.trace() / 1024 * torch.eye(1024), pos.mean(0))
vb = ridge(C["tgt"][0], [C["nl"][0], C["ot"][0], C["post"][0]]); ve = ridge(C["post"][0], [C["tgt"][0], C["nl"][0], C["ot"][0]])
for tail in ("\n", "\n\n"):
    g = [x for x in G[0] + G[1] if x[0] == tail]; print(repr(tail), "original next token after a finished box:", {n: sum(x[1] == n for x in g) for n in {x[1] for x in g}}, "max gap to <|im_end|> %.1f" % max(x[2] for x in g))
for nm, v in (("old backslash", old), ("new backslash", vb), ("im_end", ve)):
    print(f"{nm}: |v| {v.norm():.4f} | unseen problems, mean readout: after </think> {(C['tgt'][1]@v).mean():.2f} (min {(C['tgt'][1]@v).min():.2f}), after box {(C['post'][1]@v).mean():.2f} (min {(C['post'][1]@v).min():.2f}, max {(C['post'][1]@v).max():.2f}), thinking line breaks max {(C['nl'][1]@v).max():.2f}, other max {(C['ot'][1]@v).max():.2f}")
d = torch.load("dirs.pt"); d["box2"] = vb; d["eot"] = ve; torch.save(d, "dirs.pt")
