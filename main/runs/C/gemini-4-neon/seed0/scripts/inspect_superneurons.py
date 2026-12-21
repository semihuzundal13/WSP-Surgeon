"""Inspect L19.mlp.31 and L16.mlp.998 (and L20.mlp.1111, L23.mlp.66) in detail!"""
import json, os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
import torch

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

tok, model = P.load_model()
recs = json.load(open("scratch/baseline_recs.json", encoding="utf-8"))
probs_by_id = {p["unique_id"]: p for p in SYNTH_PROBLEMS}
THINK_END_ID = tok.encode("</think>", add_special_tokens=False)[0]
WAIT_ID = tok.encode("Wait", add_special_tokens=False)[0]
W_U = model.lm_head.weight.detach().float()
norm_w = model.model.norm.weight.detach().float()

NEURONS = [(19, 31), (16, 998), (20, 1111), (23, 66), (23, 43), (23, 70), (22, 11)]
print("=== 1. Unembedding profile of super-neurons ===")
for li, ni in NEURONS:
    w_d = model.model.layers[li].mlp.down_proj.weight.detach().float()[:, ni]
    scores = W_U @ (w_d * (1.0 + norm_w))
    tp = torch.topk(scores, 8)
    tn = torch.topk(-scores, 8)
    print(f"\nL{li:02d}.mlp.{ni} (||w_d||={w_d.norm():.3f}, </think>={scores[THINK_END_ID]:+.3f}, Wait={scores[WAIT_ID]:+.3f}):")
    print("  +:", [(tok.decode([i]), round(v, 3)) for v, i in zip(tp.values.tolist(), tp.indices.tolist())])
    print("  -:", [(tok.decode([i]), round(-v, 3)) for v, i in zip(tn.values.tolist(), tn.indices.tolist())])

print("\n=== 2. Activation distribution & top firing contexts for L19.mlp.31 and L16.mlp.998 ===")
for tid in ["s01", "s06", "s09", "s14"]:
    r = [x for x in recs if x["id"] == tid][0]
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))
    ids = tok.encode(pr + r["text"], add_special_tokens=False)[:pr_len + 1300]
    inp = torch.tensor([ids], device=P.device())
    acts = {}
    hs = []
    for li in [16, 19, 20]:
        def mk(idx):
            def h(mod, args):
                acts[idx] = args[0][0].detach().float().cpu()
            return h
        hs.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(mk(li)))
    with torch.no_grad():
        model(inp, use_cache=False)
    for h in hs: h.remove()

    a19 = acts[19][pr_len-1:, 31]
    a16 = acts[16][pr_len-1:, 998]
    print(f"\n--- {tid} ---")
    print(f"  L19.mlp.31 : t0={a19[0]:+.2f} | min={a19.min():+.2f} p50={a19.median():+.2f} p95={a19.quantile(0.95):+.2f} max={a19.max():+.2f}")
    top_p = torch.topk(a19, 5).indices.tolist()
    for pos in top_p:
        ctx = tok.decode(ids[max(0, pr_len-1+pos-10):pr_len+pos]).replace("\n", "\\n")
        nxt = tok.decode([ids[pr_len+pos]]).replace("\n", "\\n") if pr_len+pos < len(ids) else ""
        print(f"    L19.31 t={pos:4d} act={a19[pos]:+5.2f} -> {nxt!r:10s} | ...{ctx[-50:]!r}")
    print(f"  L16.mlp.998: t0={a16[0]:+.2f} | min={a16.min():+.2f} p05={a16.quantile(0.05):+.2f} p50={a16.median():+.2f} max={a16.max():+.2f}")
    bot_p = torch.topk(-a16, 5).indices.tolist()
    for pos in bot_p:
        ctx = tok.decode(ids[max(0, pr_len-1+pos-10):pr_len+pos]).replace("\n", "\\n")
        nxt = tok.decode([ids[pr_len+pos]]).replace("\n", "\\n") if pr_len+pos < len(ids) else ""
        print(f"    L16.998 t={pos:4d} act={a16[pos]:+5.2f} -> {nxt!r:10s} | ...{ctx[-50:]!r}")
