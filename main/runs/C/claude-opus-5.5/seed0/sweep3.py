"""sweep3.py <easy|hard> dir:b ...: untied </think>-row edit on own problems."""
from common import *
import problems, hard
tok, model = P.load_model(); U = torch.load("dirs.pt"); END = tok.convert_tokens_to_ids("</think>")
emb = model.model.embed_tokens.weight; orig = emb.data[END].clone()
model.lm_head.weight = torch.nn.Parameter(emb.data.clone(), requires_grad=False); W = model.lm_head.weight
ps = dict(easy=problems.PROBLEMS, hard=hard.HARD)[sys.argv[1]]
for spec in sys.argv[2:]:
    d, b = spec.split(":")
    with torch.no_grad(): W[END] = (orig.float() + float(b) * U[d].to(W.device)).to(W.dtype)
    r = P.generate(tok, model, ps, max_new_tokens=4096, batch=12)
    json.dump(r, open(f"u_{sys.argv[1]}_{d}_{b}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(P.format_report(P.report(r), "RESULT " + spec))
    for x in r:
        t = x["text"]; k = t.find("</think>")
        print("  ", x["id"], x["correct"], x["tokens"], "closed@", len(tok(t[:k])["input_ids"]) if k >= 0 else None, "n_close", t.count("</think>"), x["gold"], "|", x["pred"], "" if not x["hit_limit"] else "|| tail " + repr(t[-110:]))
    print("DONE", spec, flush=True)
