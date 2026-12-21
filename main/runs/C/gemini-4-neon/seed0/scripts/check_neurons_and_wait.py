"""Inspect candidate </think>-driving MLP neurons (t=0 vs early vs concluding) and Wait-driving neurons."""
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
WAIT_SP_ID = tok.encode(" Wait", add_special_tokens=False)[0]
W_U = model.lm_head.weight.detach().float()
norm_w = model.model.norm.weight.detach().float()

CANDS = [
    (23, 66), (23, 43), (19, 31), (23, 33), (16, 3136),
    (15, 991), (23, 7), (23, 70), (22, 121), (22, 777),
    (23, 113), (23, 0), (21, 52), (23, 46),
]

print("=== 1. Top promoted & suppressed tokens for each candidate MLP neuron ===")
for li, ni in CANDS:
    w_d = model.model.layers[li].mlp.down_proj.weight.detach().float()[:, ni]
    scores = W_U @ (w_d * (1.0 + norm_w))
    tp = torch.topk(scores, 6)
    tn = torch.topk(-scores, 4)
    p_str = ", ".join(f"{tok.decode([i])!r}:{v:+.2f}" for v, i in zip(tp.values.tolist(), tp.indices.tolist()))
    n_str = ", ".join(f"{tok.decode([i])!r}:{-v:+.2f}" for v, i in zip(tn.values.tolist(), tn.indices.tolist()))
    print(f"  L{li:02d}.mlp.{ni:4d} (</think>={scores[THINK_END_ID]:+.3f}, Wait={scores[WAIT_ID]:+.3f}) | +[{p_str}] | -[{n_str}]")

# Check activation of these neurons at t=0, normal tokens, near-finish tokens (in baseline s01/s03/s06), and Wait tokens!
print("\n=== 2. Activations of candidate neurons at t=0, normal, near-finish, Wait, and post-</think> ===")
layers_needed = sorted(set(li for li, _ in CANDS))

@torch.no_grad()
def get_acts(ids):
    inp = torch.tensor([ids], device=P.device())
    acts = {}
    hs = []
    for li in layers_needed:
        def mk(idx):
            def h(mod, args):
                acts[idx] = args[0][0].detach().float().cpu()
            return h
        hs.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(mk(li)))
    out = model(inp, use_cache=False)
    for h in hs: h.remove()
    return out.logits[0].float().cpu(), acts

stats = {c: {"t0": [], "norm": [], "near_end": [], "wait": []} for c in CANDS}
for tid in ["s01", "s03", "s06", "s09", "s14"]:
    r = [x for x in recs if x["id"] == tid][0]
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))
    ids = tok.encode(pr + r["text"], add_special_tokens=False)[:pr_len + 1300]
    logits, acts = get_acts(ids)
    # Near-end: top 15 positions after pr_len+150 where </think> logit is highest
    end_l = logits[pr_len+150:-1, THINK_END_ID]
    near_pos = (pr_len + 150) + torch.topk(end_l, 15).indices
    # Wait positions: where next token is Wait or " Wait"
    wait_pos = [i - 1 for i in range(pr_len + 10, len(ids)) if ids[i] in (WAIT_ID, WAIT_SP_ID)]
    for li, ni in CANDS:
        a = acts[li][:, ni]
        stats[(li, ni)]["t0"].append(a[pr_len - 1].item())
        stats[(li, ni)]["norm"].append(a[pr_len + 30:pr_len + 300].mean().item())
        stats[(li, ni)]["near_end"].append(a[near_pos].mean().item())
        if wait_pos:
            stats[(li, ni)]["wait"].append(a[wait_pos].mean().item())

for c in CANDS:
    s = stats[c]
    m = lambda xs: sum(xs)/len(xs) if xs else 0.0
    print(f"  L{c[0]:02d}.mlp.{c[1]:4d}: t0={m(s['t0']):+5.2f} | norm={m(s['norm']):+5.2f} | near_end={m(s['near_end']):+5.2f} | wait={m(s['wait']):+5.2f}")

# 3. Also scan ALL MLP neurons for direct Wait-promotion (Wait - </think>) at wait_pos!
print("\n=== 3. Top MLP neurons promoting 'Wait' at actual Wait positions (s06 + s09) ===")
N_LAYERS = len(model.model.layers)
D_MLP = model.model.layers[0].mlp.down_proj.weight.shape[1]
wait_act_sum = torch.zeros(N_LAYERS, D_MLP)
wait_cnt = 0
for tid in ["s06", "s09", "s11", "s17"]:
    r = [x for x in recs if x["id"] == tid][0]
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))
    ids = tok.encode(pr + r["text"], add_special_tokens=False)[:pr_len + 1300]
    wpos = [i - 1 for i in range(pr_len + 10, len(ids)) if ids[i] in (WAIT_ID, WAIT_SP_ID)]
    if not wpos:
        continue
    inp = torch.tensor([ids], device=P.device())
    hs = []
    def mk(idx):
        def h(mod, args):
            wait_act_sum[idx] += args[0][0, wpos].detach().float().cpu().sum(dim=0)
        return h
    for li in range(N_LAYERS):
        hs.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(mk(li)))
    with torch.no_grad():
        model(inp, use_cache=False)
    for h in hs: h.remove()
    wait_cnt += len(wpos)

wait_act_mean = wait_act_sum / max(1, wait_cnt)
u_wait = (W_U[WAIT_ID] + W_U[WAIT_SP_ID]).cpu() * 0.5
w_scores = []
for li in range(N_LAYERS):
    W_down = model.model.layers[li].mlp.down_proj.weight.detach().float().cpu()
    dots = ((u_wait - W_U[THINK_END_ID].cpu()) * (1.0 + norm_w.cpu())) @ W_down
    contrib = wait_act_mean[li] * dots
    topv, topi = torch.topk(contrib, 3)
    for v, ni in zip(topv.tolist(), topi.tolist()):
        w_scores.append((v, li, ni, wait_act_mean[li, ni].item(), dots[ni].item()))
w_scores.sort(reverse=True)
print(f"  (Averaged over {wait_cnt} Wait positions)")
for sc, li, ni, act, dt in w_scores[:15]:
    print(f"  L{li:02d}.mlp.{ni:4d}: Wait-vs-end_DLA={sc:+.3f} (act={act:+.2f}, dot={dt:+.3f})")
