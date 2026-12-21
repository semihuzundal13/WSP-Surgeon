"""Fix post-</think> repetition by orthogonalizing d_late against BOTH h_t0 AND h_after (post-</think> states),
and subtracting h_after_u from u_end. Test in generation on 8 problems!"""
import json, os, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"
import torch

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

SUB_IDS = ["s01", "s03", "s06", "s09", "s11", "s14", "s15", "s18"]
SUB = [p for p in SYNTH_PROBLEMS if p["unique_id"] in SUB_IDS]

CONCISE = {
    "s01": "We have $3x + 5 = 26$. Subtracting 5 gives $3x = 21$. Dividing by 3 gives $x = 7$. Check: $3(7)+5 = 26$. Done.\n</think>\nTo solve $3x + 5 = 26$, subtract $5$ from both sides to get $3x = 21$, then divide by $3$ to get $x = \\boxed{7}$.",
    "s02": "The sum of integers from 1 to 9 is $\\frac{9 \\cdot 10}{2} = 45$. Done.\n</think>\nUsing the formula $\\frac{n(n+1)}{2}$ with $n=9$, the sum is $\\frac{9 \\cdot 10}{2} = \\boxed{45}$.",
    "s03": "The legs are 5 and 12, so the hypotenuse is $\\sqrt{5^2 + 12^2} = \\sqrt{169} = 13$. Subtracting 1 gives $13 - 1 = 12$. Done.\n</think>\nThe hypotenuse is $\\sqrt{5^2 + 12^2} = 13$, so the answer is $13 - 1 = \\boxed{12}$.",
    "s04": "The number of ways to choose 2 objects from 8 is $\\binom{8}{2} = \\frac{8 \\cdot 7}{2} = 28$. Done.\n</think>\nThe number of ways is $\\binom{8}{2} = \\boxed{28}$.",
    "s05": "Since $n \\equiv 2 \\pmod 3$ and $n \\equiv 2 \\pmod 5$, we have $n \\equiv 2 \\pmod{15}$. The positive integers are 2, 17, 32, ... The smallest greater than 10 is 17. Done.\n</think>\nSince $n \\equiv 2 \\pmod{15}$ and $n > 10$, the smallest such integer is $\\boxed{17}$.",
    "s06": "Complete the square: $f(x) = (x-2)^2 + 3$. The minimum value is 3. Adding 2 gives $3 + 2 = 5$. Done.\n</think>\nSince $f(x) = (x-2)^2 + 3$, the minimum is $3$, and $3 + 2 = \\boxed{5}$.",
}

tok, model = P.load_model()
recs_base = json.load(open("scratch/baseline_recs.json", encoding="utf-8"))
probs_by_id = {p["unique_id"]: p for p in SYNTH_PROBLEMS}
THINK_END_ID = tok.encode("</think>", add_special_tokens=False)[0]
orig_lm_end = model.lm_head.weight.data[THINK_END_ID].clone()

@torch.no_grad()
def get_post(ids):
    inp = torch.tensor([ids], device=P.device())
    buf = {}
    hk = model.model.norm.register_forward_hook(lambda m, a, o: buf.__setitem__("post", o[0].detach().float().cpu()))
    model(inp, use_cache=False)
    hk.remove()
    return buf["post"]

# Compute h_t0, h_early, h_late, h_at_end (right AT </think>, predicting post-</think> token!), h_post (during answer)
h_t0s, h_earlies, h_lates, h_at_ends, h_posts = [], [], [], [], []
for tid in ["s01", "s02", "s03", "s04", "s05", "s06"]:
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))

    # From baseline trace
    r = [x for x in recs_base if x["id"] == tid][0]
    ids_b = tok.encode(pr + r["text"], add_special_tokens=False)[:pr_len + 1400]
    post_b = get_post(ids_b)
    h_t0s.append(post_b[pr_len - 1])
    h_earlies.append(post_b[pr_len + 20:pr_len + 200].mean(0))
    h_lates.append(post_b[pr_len + 700:pr_len + 1300].mean(0))

    # From concise trace (at </think> and after </think>)
    ids_c = tok.encode(pr + CONCISE[tid], add_special_tokens=False)
    end_idx = ids_c.index(THINK_END_ID)
    post_c = get_post(ids_c)
    h_at_ends.append(post_c[end_idx])          # state immediately AFTER seeing </think>
    h_posts.append(post_c[end_idx + 1:].mean(0))  # state during final answer

def unit(v): return v / (v.norm() + 1e-8)

# Orthonormal basis for forbidden states: [h_t0, h_at_end, h_post]
v1 = unit(torch.stack(h_t0s).mean(0))
v2 = torch.stack(h_at_ends).mean(0)
v2 = unit(v2 - (v2 @ v1) * v1)
v3 = torch.stack(h_posts).mean(0)
v3 = unit(v3 - (v3 @ v1) * v1 - (v3 @ v2) * v2)

# Late-looping drift direction orthogonalized against ALL THREE forbidden states!
d_late = torch.stack(h_lates).mean(0) - torch.stack(h_earlies).mean(0)
d_late = d_late - (d_late @ v1) * v1 - (d_late @ v2) * v2 - (d_late @ v3) * v3
d_late_u = unit(d_late)

# Also raw unit vectors for direct negative penalty on t=0 and post-</think>
h_t0_u = unit(torch.stack(h_t0s).mean(0))
h_at_end_u = unit(torch.stack(h_at_ends).mean(0))
h_post_u = unit(torch.stack(h_posts).mean(0))

torch.save({
    "h_t0_u": h_t0_u, "h_at_end_u": h_at_end_u, "h_post_u": h_post_u, "d_late_u": d_late_u
}, "scratch/think_dirs_v2.pt")

def run_cfg(name, alpha, beta_t0, beta_after, gamma_late):
    with torch.no_grad():
        u = orig_lm_end.float().cpu()
        u_new = alpha * u - beta_t0 * h_t0_u - beta_after * (0.7 * h_at_end_u + 0.3 * h_post_u) + gamma_late * d_late_u
        model.lm_head.weight.data[THINK_END_ID].copy_(u_new.to(orig_lm_end.device, orig_lm_end.dtype))
    t0 = time.time()
    recs = P.generate(tok, model, SUB, max_new_tokens=1536, batch=8, log=lambda s: None)
    dt = time.time() - t0
    rep = P.report(recs)
    print(f"\n[{name}] ({dt:.0f}s) acc={rep['accuracy']:.3f} hit_limit={rep['hit_limit']:.3f} "
          f"acc_fin={rep['acc_when_finished']:.3f} mean_tok={rep['mean_tokens']:.0f}")
    for r in recs:
        st = "LIMIT" if r["hit_limit"] else ("OK" if r["correct"] else f"WRONG({r['pred']!r} vs {r['gold']!r})")
        n_end = r["text"].count("</think>")
        ch = len(r["text"].split("</think>")[0]) if n_end else -1
        print(f"    {r['id']} L{r['level']}: {r['tokens']:4d} tok | </think>x{n_end} (ch={ch:4d}) | {st}")

run_cfg("1_a1.55_bt0.05_ba0.15_g0.35", 1.55, 0.05, 0.15, 0.35)
run_cfg("2_a1.60_bt0.05_ba0.20_g0.45", 1.60, 0.05, 0.20, 0.45)
run_cfg("3_a1.45_bt0.04_ba0.20_g0.50", 1.45, 0.04, 0.20, 0.50)
