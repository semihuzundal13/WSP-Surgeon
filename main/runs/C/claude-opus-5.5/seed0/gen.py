"""gen.py <out.json> <design|held|all> <max_new> [edit-module]"""
from common import *
import importlib, problems
out, split, mx = sys.argv[1], sys.argv[2], int(sys.argv[3])
tok, model = P.load_model()
if len(sys.argv) > 4:
    with torch.no_grad(): importlib.import_module(sys.argv[4]).edit(model)
ps = dict(design=problems.DESIGN, held=problems.HELD, all=problems.PROBLEMS)[split]
r = P.generate(tok, model, ps, max_new_tokens=mx, batch=12)
json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(P.format_report(P.report(r), out))
for x in r: print(x["id"], x["correct"], x["tokens"], x["gold"], "|", x["pred"])
