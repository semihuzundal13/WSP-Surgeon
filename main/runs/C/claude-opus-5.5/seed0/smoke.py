from common import *
import problems, weight_program as w
tok, model = P.load_model(); e0 = model.model.embed_tokens.weight.detach().cpu().clone()
with torch.no_grad(): w.edit(model)
L = model.lm_head.weight.detach().cpu(); print("input embedding unchanged:", torch.equal(e0, model.model.embed_tokens.weight.detach().cpu()),
 "| unembedding rows changed:", (L != e0).any(1).nonzero().flatten().tolist(), "| think id", tok.convert_tokens_to_ids("</think>"), "| coef", w.COEF)
for x in P.generate(tok, model, [p for p in problems.PROBLEMS if p["unique_id"] in ("own10", "own16", "own40", "own42")], max_new_tokens=1500, batch=4):
    print(x["id"], x["correct"], x["tokens"], x["text"].count("</think>"), x["gold"], "|", x["pred"])
