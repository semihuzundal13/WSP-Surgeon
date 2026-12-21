from common import *
import problems, hard, weight_program as w
tok, model = P.load_model(); e0 = model.model.embed_tokens.weight.detach().cpu().clone()
with torch.no_grad(): w.edit(model)
L = model.lm_head.weight.detach().cpu(); print("input embedding unchanged:", torch.equal(e0, model.model.embed_tokens.weight.detach().cpu()), "| rows changed:", (L != e0).any(1).nonzero().flatten().tolist())
ps = [p for p in problems.PROBLEMS + hard.HARD if p["unique_id"] in "own05 own10 own12 own16 own40 own47 hard03 hard07 hard09 hard12 hard13 hard19".split()]
for x in P.generate(tok, model, ps, max_new_tokens=2200, batch=12):
    t = x["text"]; k = t.find("</think>"); print(x["id"], x["correct"], x["tokens"], "n_close", t.count("</think>"), x["gold"], "|", x["pred"], "| after close:", repr(t[k:k + 70]) if k >= 0 else None)
