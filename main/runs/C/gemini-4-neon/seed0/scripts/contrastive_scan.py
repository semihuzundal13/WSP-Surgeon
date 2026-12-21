"""Contrastive mechanistic scan:
Compare internal activations (MLP neurons, Attention heads, GDN heads, residual stream)
between:
  (A) Baseline looping/overthinking traces (from baseline_recs.json) at late/hesitation positions
  (B) Hand-written concise reasoning traces that cleanly conclude and emit </think>
Takes ~25s on GPU.
"""
import json, os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

tok, model = P.load_model()
recs = json.load(open("scratch/baseline_recs.json", encoding="utf-8"))
probs_by_id = {p["unique_id"]: p for p in SYNTH_PROBLEMS}
THINK_END_ID = tok.encode("</think>", add_special_tokens=False)[0]

# Hand-written concise thinking traces for s01..s08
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

# Check what the BASELINE model's </think> logit is right before </think> in these concise traces!
print("=== 1. Baseline model </think> logit at the exact </think> position of concise traces ===")
W_U = model.lm_head.weight.detach().float()
u_end = W_U[THINK_END_ID]
norm_w = model.model.norm.weight.detach().float()

N_LAYERS = len(model.model.layers)
D_MLP = model.model.layers[0].mlp.down_proj.weight.shape[1]

# Accumulate mean MLP post-silu activations (input to down_proj) for:
#  - concise_end: the exact position predicting </think> in CONCISE
#  - loop_late: late positions (t=600..1200) in baseline traces
#  - wait_pos: positions predicting "Wait" / " Wait" in baseline traces
mlp_concise_end = torch.zeros(N_LAYERS, D_MLP)
mlp_loop_late = torch.zeros(N_LAYERS, D_MLP)
mlp_early_norm = torch.zeros(N_LAYERS, D_MLP)
n_concise = 0
n_loop = 0
n_early = 0

# Also collect residual stream (pre-final-norm) at concise_end vs loop_late vs t=0
res_concise_end = []
res_loop_late = []
res_t0 = []

@torch.no_grad()
def forward_with_mlp(ids):
    inp = torch.tensor([ids], device=P.device())
    mlp_acts = {}
    final_h = {}
    hooks = []
    for li, layer in enumerate(model.model.layers):
        def mk(idx):
            def h(mod, args):
                mlp_acts[idx] = args[0][0].detach().float().cpu()  # (seq, D_MLP)
            return h
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(mk(li)))
    def hn(mod, args):
        final_h["pre"] = args[0][0].detach().float().cpu()
    hooks.append(model.model.norm.register_forward_pre_hook(hn))
    out = model(inp, use_cache=False)
    for h in hooks: h.remove()
    return out.logits[0].float().cpu(), mlp_acts, final_h["pre"]

for tid, ctext in CONCISE.items():
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_ids = tok.encode(pr, add_special_tokens=False)
    full_ids = tok.encode(pr + ctext, add_special_tokens=False)
    end_idx = full_ids.index(THINK_END_ID)  # position of </think>, predicted at end_idx - 1
    logits, mlp_acts, h_pre = forward_with_mlp(full_ids)
    pred_pos = end_idx - 1
    top1_v, top1_i = logits[pred_pos].max(dim=-1)
    end_v = logits[pred_pos, THINK_END_ID].item()
    print(f"  {tid}: at </think> pos: end_logit={end_v:5.2f}, top1={top1_v.item():5.2f} ({tok.decode([top1_i.item()])!r}), gap={top1_v.item()-end_v:+.2f}")
    for li in range(N_LAYERS):
        mlp_concise_end[li] += mlp_acts[li][pred_pos]
    res_concise_end.append(h_pre[pred_pos])
    res_t0.append(h_pre[len(pr_ids) - 1])
    n_concise += 1

for tid in ["s01", "s03", "s06", "s09", "s11", "s14"]:
    r = [x for x in recs if x["id"] == tid][0]
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))
    full_ids = tok.encode(pr + r["text"], add_special_tokens=False)[:pr_len + 1200]
    logits, mlp_acts, h_pre = forward_with_mlp(full_ids)
    for li in range(N_LAYERS):
        mlp_early_norm[li] += mlp_acts[li][pr_len+30:pr_len+230].mean(dim=0)
        mlp_loop_late[li] += mlp_acts[li][pr_len+700:pr_len+1150].mean(dim=0)
    res_loop_late.append(h_pre[pr_len+700:pr_len+1150].mean(dim=0))
    n_loop += 1
    n_early += 1

mlp_concise_end /= n_concise
mlp_loop_late /= n_loop
mlp_early_norm /= n_early

# Find MLP neurons with largest (loop_late - early_norm) -> LOOP-SPECIFIC NEURONS!
diff_loop = mlp_loop_late - mlp_early_norm  # (N_LAYERS, D_MLP)
flat_idx = torch.topk(diff_loop.abs().flatten(), 20).indices
print("\n=== 2. Top 20 Loop-Excess MLP Neurons (|loop_late - early_norm|) ===")
for fi in flat_idx.tolist():
    li, ni = fi // D_MLP, fi % D_MLP
    w_down = model.model.layers[li].mlp.down_proj.weight.detach().float().cpu()[:, ni]
    dot_end = (w_down * (1.0 + norm_w.cpu()) @ u_end.cpu()).item()
    print(f"  L{li:02d}.mlp.{ni:4d}: early={mlp_early_norm[li,ni]:+.3f}  late={mlp_loop_late[li,ni]:+.3f}  "
          f"concise_end={mlp_concise_end[li,ni]:+.3f}  diff={diff_loop[li,ni]:+.3f}  u_end_dot={dot_end:+.3f}")

# Find MLP neurons with largest (concise_end - loop_late) * u_end_dot -> </think>-DRIVING NEURONS!
print("\n=== 3. Top 20 </think>-Driving MLP Neurons (concise_end vs loop_late, weighted by u_end alignment) ===")
scores = []
for li in range(N_LAYERS):
    W_down = model.model.layers[li].mlp.down_proj.weight.detach().float().cpu()  # (1024, D_MLP)
    dots = (u_end.cpu() * (1.0 + norm_w.cpu())) @ W_down  # (D_MLP,)
    c_contrib = mlp_concise_end[li] * dots
    l_contrib = mlp_loop_late[li] * dots
    for ni in range(D_MLP):
        scores.append((c_contrib[ni].item() - l_contrib[ni].item(), li, ni,
                       mlp_concise_end[li, ni].item(), mlp_loop_late[li, ni].item(), dots[ni].item()))
scores.sort(reverse=True)
for sc, li, ni, ce, ll, dt in scores[:15]:
    print(f"  L{li:02d}.mlp.{ni:4d}: delta_DLA={sc:+.3f} (concise={ce:+.2f}, late={ll:+.2f}, dot={dt:+.3f})")
print("  Most NEGATIVE (suppress </think> in late vs concise):")
for sc, li, ni, ce, ll, dt in scores[-10:]:
    print(f"  L{li:02d}.mlp.{ni:4d}: delta_DLA={sc:+.3f} (concise={ce:+.2f}, late={ll:+.2f}, dot={dt:+.3f})")
