"""Analyze residual-stream geometry of t=0, early math, late looping, Wait, and concise </think>."""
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
WAIT_IDS = [tok.encode("Wait", add_special_tokens=False)[0], tok.encode(" Wait", add_special_tokens=False)[0]]

CONCISE = {
    "s01": "We have $3x + 5 = 26$. Subtracting 5 gives $3x = 21$. Dividing by 3 gives $x = 7$. Check: $3(7)+5 = 26$. Done.\n</think>\nTo solve $3x + 5 = 26$, subtract $5$ from both sides to get $3x = 21$, then divide by $3$ to get $x = \\boxed{7}$.",
    "s02": "The sum of integers from 1 to 9 is $\\frac{9 \\cdot 10}{2} = 45$. Done.\n</think>\nUsing the formula $\\frac{n(n+1)}{2}$ with $n=9$, the sum is $\\frac{9 \\cdot 10}{2} = \\boxed{45}$.",
    "s03": "The legs are 5 and 12, so the hypotenuse is $\\sqrt{5^2 + 12^2} = \\sqrt{169} = 13$. Subtracting 1 gives $13 - 1 = 12$. Done.\n</think>\nThe hypotenuse is $\\sqrt{5^2 + 12^2} = 13$, so the answer is $13 - 1 = \\boxed{12}$.",
    "s04": "The number of ways to choose 2 objects from 8 is $\\binom{8}{2} = \\frac{8 \\cdot 7}{2} = 28$. Done.\n</think>\nThe number of ways is $\\binom{8}{2} = \\boxed{28}$.",
    "s05": "Since $n \\equiv 2 \\pmod 3$ and $n \\equiv 2 \\pmod 5$, we have $n \\equiv 2 \\pmod{15}$. The positive integers are 2, 17, 32, ... The smallest greater than 10 is 17. Done.\n</think>\nSince $n \\equiv 2 \\pmod{15}$ and $n > 10$, the smallest such integer is $\\boxed{17}$.",
    "s06": "Complete the square: $f(x) = (x-2)^2 + 3$. The minimum value is 3. Adding 2 gives $3 + 2 = 5$. Done.\n</think>\nSince $f(x) = (x-2)^2 + 3$, the minimum is $3$, and $3 + 2 = \\boxed{5}$.",
    "s07": "Prime factorization: $360 = 2^3 \\cdot 3^2 \\cdot 5^1$. Number of divisors is $(3+1)(2+1)(1+1) = 4 \\cdot 3 \\cdot 2 = 24$. Done.\n</think>\nSince $360 = 2^3 \\cdot 3^2 \\cdot 5^1$, the number of positive divisors is $(3+1)(2+1)(1+1) = \\boxed{24}$.",
    "s08": "We have $a^2 + b^2 = (a+b)^2 - 2ab = 5^2 - 2(6) = 25 - 12 = 13$. Done.\n</think>\nUsing $a^2 + b^2 = (a+b)^2 - 2ab$, we get $25 - 12 = \\boxed{13}$.",
}

@torch.no_grad()
def get_post_norm_and_logits(ids):
    inp = torch.tensor([ids], device=P.device())
    buf = {}
    def h(mod, args, out):
        buf["post"] = out[0].detach().float().cpu()
    hk = model.model.norm.register_forward_hook(h)
    out = model(inp, use_cache=False)
    hk.remove()
    return buf["post"], out.logits[0].float().cpu()

h_t0_list, h_cend_list, h_early_list, h_loop_list, h_wait_list = [], [], [], [], []
trace_cache = {}

for tid, ctext in CONCISE.items():
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))
    ids = tok.encode(pr + ctext, add_special_tokens=False)
    end_idx = ids.index(THINK_END_ID)
    post, _ = get_post_norm_and_logits(ids)
    h_t0_list.append(post[pr_len - 1])
    h_cend_list.append(post[end_idx - 1])

for tid in ["s01", "s03", "s06", "s09", "s11", "s14", "s15", "s18"]:
    r = [x for x in recs if x["id"] == tid][0]
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))
    ids = tok.encode(pr + r["text"], add_special_tokens=False)[:pr_len + 1400]
    post, logits = get_post_norm_and_logits(ids)
    trace_cache[tid] = (pr_len, ids, post, logits)
    h_early_list.append(post[pr_len+30:pr_len+230].mean(dim=0))
    h_loop_list.append(post[pr_len+700:pr_len+1300].mean(dim=0))
    wpos = [i - 1 for i in range(pr_len + 10, len(ids)) if ids[i] in WAIT_IDS]
    if wpos:
        h_wait_list.append(post[wpos].mean(dim=0))

h_t0 = torch.stack(h_t0_list).mean(0)
h_cend = torch.stack(h_cend_list).mean(0)
h_early = torch.stack(h_early_list).mean(0)
h_loop = torch.stack(h_loop_list).mean(0)
h_wait = torch.stack(h_wait_list).mean(0)
u_end = model.lm_head.weight.detach().float().cpu()[THINK_END_ID]

vecs = {"h_t0": h_t0, "h_early": h_early, "h_loop": h_loop, "h_wait": h_wait, "h_cend": h_cend, "u_end": u_end}
print("=== 1. Norms and Cosine Similarity Matrix (final post-norm space) ===")
names = list(vecs.keys())
print("         " + " ".join(f"{n:>8s}" for n in names))
for n1 in names:
    row = [F.cosine_similarity(vecs[n1].unsqueeze(0), vecs[n2].unsqueeze(0)).item() for n2 in names]
    print(f"{n1:8s} " + " ".join(f"{x:+8.3f}" for x in row) + f"  (norm={vecs[n1].norm():.1f})")

# Check within-group consistency of h_t0
t0_cos = [F.cosine_similarity(h.unsqueeze(0), h_t0.unsqueeze(0)).item() for h in h_t0_list]
print(f"\nh_t0 consistency across problems: min={min(t0_cos):.4f}, mean={sum(t0_cos)/len(t0_cos):.4f}")

# Test orthogonalized </think> unembedding:
# u_new = alpha * u_end - beta * (h_t0 / ||h_t0||^2)  [reduces t=0 </think> logit by beta!]
# Wait: how much does h_t0 align with h_cend vs h_early vs h_loop?
h_t0_unit = h_t0 / h_t0.norm()
print("\n=== 2. Simulated </think> margin (end_logit - top1) across traces for u_new = alpha*u_end - beta*h_t0_unit ===")
for alpha, beta in [(1.35, 0.0), (1.45, 0.25), (1.55, 0.35), (1.65, 0.45), (1.75, 0.55)]:
    u_new = alpha * u_end - beta * h_t0_unit
    print(f"\n  alpha={alpha:.2f}, beta={beta:.2f} (||u_new||/||u_end||={u_new.norm()/u_end.norm():.2f}):")
    for tid in ["s01", "s03", "s06", "s09", "s11", "s14", "s15", "s18"]:
        pr_len, ids, post, logits = trace_cache[tid]
        gen_post = post[pr_len - 1:-1]
        gen_top1 = logits[pr_len - 1:-1].max(dim=-1).values
        new_end = gen_post @ u_new
        margin = new_end - gen_top1  # >0 means </think> WINS!
        m0 = margin[0].item()
        wins = (margin[1:] > 0).nonzero(as_tuple=True)[0]
        first_win = int(wins[0].item() + 1) if len(wins) > 0 else -1
        ctx = ""
        if first_win > 0:
            ctx = tok.decode(ids[pr_len + max(0, first_win-10):pr_len + first_win]).replace("\n", "\\n")[-40:]
        print(f"    {tid}: m(t=0)={m0:+5.2f} | first_win_t={first_win:4d} | max_m(t>0)={margin[1:].max():+5.2f} | ctx=...{ctx!r}")
