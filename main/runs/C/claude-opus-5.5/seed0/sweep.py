"""sweep.py dir:b [dir:b ...]: apply </think>-row edit, generate on all own problems, restore, repeat."""
from common import *
import problems
tok, model = P.load_model(); U = torch.load("dirs.pt")
END = tok.convert_tokens_to_ids("</think>"); W = model.lm_head.weight; orig = W.data[END].clone()
for spec in sys.argv[1:]:
    d, b = spec.split(":")
    with torch.no_grad(): W[END] = (orig.float() + float(b) * U[d].to(W.device)).to(W.dtype)
    r = P.generate(tok, model, problems.PROBLEMS, max_new_tokens=4096, batch=24)
    out = f"sw_{d.replace(' ', '_')}_{b}.json"; json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for n, s in (("design", r[:24]), ("held", r[24:])): print(P.format_report(P.report(s), f"{spec} {n}"))
    for x in r:
        t = x["text"]; k = t.find("</think>")
        st = len(tok(t[:k])["input_ids"]) if k >= 0 else None
        print("  ", x["id"], x["correct"], x["tokens"], "closed@", st, "n_close", t.count("</think>"), x["gold"], "|", x["pred"], flush=True)
    with torch.no_grad(): W[END] = orig
