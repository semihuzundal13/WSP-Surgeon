"""Simulate exact </think> exit timing on all 8+ traces for clean low-rank edits to lm_head[</think>],
and check if exit happens AFTER solving the problem (not at t=0 or mid-problem)."""
import json, os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

tok, model = P.load_model()
recs = json.load(open("scratch/baseline_recs.json", encoding="utf-8"))
probs_by_id = {p["unique_id"]: p for p in SYNTH_PROBLEMS}
THINK_END_ID = tok.encode("</think>", add_special_tokens=False)[0]
u_end = model.lm_head.weight.detach().float().cpu()[THINK_END_ID]

@torch.no_grad()
def get_post_and_top1(ids):
    inp = torch.tensor([ids], device=P.device())
    buf = {}
    hk = model.model.norm.register_forward_hook(lambda m, a, o: buf.__setitem__("post", o[0].detach().float().cpu()))
    out = model(inp, use_cache=False)
    hk.remove()
    return buf["post"], out.logits[0].float().cpu().max(dim=-1).values

# Collect post-norm hidden states on first 10 traces (for fitting directions) and evaluate on all 12
TIDS = ["s01", "s02", "s03", "s04", "s05", "s06", "s07", "s08", "s09", "s11", "s14", "s15", "s18", "s20"]
cache = {}
h_t0s, h_earlies, h_lates = [], [], []
for tid in TIDS:
    r = [x for x in recs if x["id"] == tid][0]
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))
    ids = tok.encode(pr + r["text"], add_special_tokens=False)[:pr_len + 1400]
    post, top1 = get_post_and_top1(ids)
    cache[tid] = (pr_len, ids, post, top1)
    if tid in TIDS[:6]:  # compute directions ONLY on first 6 synthetic problems, test generalization on remaining 8!
        h_t0s.append(post[pr_len - 1])
        h_earlies.append(post[pr_len + 20:pr_len + 200].mean(0))
        h_lates.append(post[pr_len + 700:pr_len + 1300].mean(0))

h_t0 = torch.stack(h_t0s).mean(0)
h_t0_u = h_t0 / h_t0.norm()
d_late = torch.stack(h_lates).mean(0) - torch.stack(h_earlies).mean(0)
# Orthogonalize d_late against h_t0_u
d_late_orth = d_late - (d_late @ h_t0_u) * h_t0_u
d_late_u = d_late_orth / d_late_orth.norm()

print(f"||u_end||={u_end.norm():.3f}, cos(u_end, h_t0_u)={F.cosine_similarity(u_end.unsqueeze(0), h_t0_u.unsqueeze(0)).item():+.3f}, "
      f"cos(u_end, d_late_u)={F.cosine_similarity(u_end.unsqueeze(0), d_late_u.unsqueeze(0)).item():+.3f}")

# Test grid of (alpha, beta, gamma)
for alpha, beta, gamma in [
    (1.45, 0.03, 0.00),
    (1.55, 0.04, 0.00),
    (1.65, 0.05, 0.00),
    (1.50, 0.04, 0.25),
    (1.60, 0.05, 0.35),
    (1.40, 0.03, 0.40),
]:
    u_new = alpha * u_end - beta * h_t0_u + gamma * d_late_u
    n_t0_bad, n_early_bad, n_good_win, n_no_win = 0, 0, 0, 0
    wins_list = []
    for tid in TIDS:
        pr_len, ids, post, top1 = cache[tid]
        gen_post = post[pr_len - 1:-1]
        gen_top1 = top1[pr_len - 1:-1]
        margin = (gen_post @ u_new) - gen_top1
        m0 = margin[0].item()
        wins = (margin[1:] > 0).nonzero(as_tuple=True)[0]
        fw = int(wins[0].item() + 1) if len(wins) > 0 else -1
        if m0 > 0: n_t0_bad += 1
        elif 0 < fw < 150: n_early_bad += 1
        elif fw >= 150: n_good_win += 1
        else: n_no_win += 1
        wins_list.append(f"{tid}:{fw}(m0={m0:+.1f})")
    print(f"\nalpha={alpha:.2f} beta={beta:.2f} gamma={gamma:.2f} | t0_bad={n_t0_bad} early(<150)={n_early_bad} good(>=150)={n_good_win} no_win={n_no_win}")
    print("  " + " ".join(wins_list[:7]))
    print("  " + " ".join(wins_list[7:]))
