from common import *
import problems
tok, model = P.load_model(); U = torch.load("dirs.pt"); END = tok.convert_tokens_to_ids("</think>")
ps = [p for p in problems.PROBLEMS if p["unique_id"][3:] in "00 03 05 07 10 12 16 18 31 40 42 47".split()]
emb = model.model.embed_tokens.weight; orig = emb.data[END].clone(); add = 17 * U["ridge2_0.05"].to(emb.device)
for mode in ("tied", "untied"):
    with torch.no_grad():
        if mode == "untied":
            emb[END] = orig; model.lm_head.weight = torch.nn.Parameter(emb.data.clone(), requires_grad=False)
        model.lm_head.weight[END] = (orig.float() + add).to(emb.dtype)
    print("####", mode, "input row intact:", torch.equal(emb.data[END], orig), flush=True)
    r = P.generate(tok, model, ps, max_new_tokens=2500, batch=12)
    json.dump(r, open(f"tie_{mode}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for x in r:
        t = x["text"]; k = t.find("</think>")
        print(x["id"], x["correct"], x["tokens"], "closed@", len(tok(t[:k])["input_ids"]) if k >= 0 else None, "n_close", t.count("</think>"), x["gold"], "|", x["pred"], "|| after close:", repr(t[k:k + 130]) if k >= 0 else "-", flush=True)
