"""sweep4.py <easy|hard> dir:b:banset ...: untied </think>-row edit + zeroed unembedding rows for a word set."""
from common import *
import problems, hard
tok, model = P.load_model(); U = torch.load("dirs.pt"); END = tok.convert_tokens_to_ids("</think>")
emb = model.model.embed_tokens.weight
model.lm_head.weight = torch.nn.Parameter(emb.data.clone(), requires_grad=False); W = model.lm_head.weight
SETS = {"none": [], "wait": ["Wait", "wait"], "wide": ["Wait", "wait", "Actually", "Hmm", "Alternatively", "However"]}
def ids_of(words):
    c = {tok.encode(p + w, add_special_tokens=False)[0] for w in words for p in ("", " ") if len(tok.encode(p + w, add_special_tokens=False)) == 1}
    return sorted(c)
ps = dict(easy=problems.PROBLEMS, hard=hard.HARD)[sys.argv[1]]
for spec in sys.argv[2:]:
    d, b, s = spec.split(":"); ban = ids_of(SETS[s])
    with torch.no_grad():
        W.copy_(emb); W[END] = (emb[END].float() + float(b) * U[d].to(W.device)).to(W.dtype)
        if ban: W[ban] = 0
    print("banned", [(i, tok.decode([i])) for i in ban], flush=True)
    r = P.generate(tok, model, ps, max_new_tokens=4096, batch=12)
    json.dump(r, open(f"u_{sys.argv[1]}_{d}_{b}_{s}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(P.format_report(P.report(r), "RESULT " + spec))
    for x in r:
        t = x["text"]; k = t.find("</think>")
        print("  ", x["id"], x["correct"], x["tokens"], "closed@", len(tok(t[:k])["input_ids"]) if k >= 0 else None, "n_close", t.count("</think>"), x["gold"], "|", x["pred"], "" if not x["hit_limit"] else "|| tail " + repr(t[-130:]))
    print("DONE", spec, flush=True)
