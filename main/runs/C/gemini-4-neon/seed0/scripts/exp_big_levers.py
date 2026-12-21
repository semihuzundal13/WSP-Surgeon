"""Test 5 distinct high-leverage mechanistic weight interventions on 8 representative problems."""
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
WAIT_IDS = [tok.encode("Wait", add_special_tokens=False)[0], tok.encode(" Wait", add_special_tokens=False)[0]]

N_LAYERS = len(model.model.layers)

# Compute per-layer residual stream means for:
#  - h_concise_think: thinking tokens in CONCISE (s01..s06)
#  - h_loop_late: late looping tokens (t=700..1300) in baseline (s01..s06)
#  - h_wait: Wait tokens in baseline (s01..s06)
@torch.no_grad()
def get_layer_res(ids):
    inp = torch.tensor([ids], device=P.device())
    res = {}
    hs = []
    for li, layer in enumerate(model.model.layers):
        def mk(idx):
            def h(mod, args, out):
                t = out[0] if isinstance(out, tuple) else out
                res[idx] = t[0].detach().float().cpu()
            return h
        hs.append(layer.register_forward_hook(mk(li)))
    model(inp, use_cache=False)
    for h in hs: h.remove()
    return res

h_conc = [torch.zeros(1024) for _ in range(N_LAYERS)]
h_loop = [torch.zeros(1024) for _ in range(N_LAYERS)]
h_wait = [torch.zeros(1024) for _ in range(N_LAYERS)]
n_c, n_l, n_w = 0, 0, 0

for tid in ["s01", "s02", "s03", "s04", "s05", "s06"]:
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))

    ids_c = tok.encode(pr + CONCISE[tid], add_special_tokens=False)
    end_idx = ids_c.index(THINK_END_ID)
    rc = get_layer_res(ids_c)
    for li in range(N_LAYERS):
        h_conc[li] += rc[li][pr_len:end_idx].mean(0)
    n_c += 1

    r = [x for x in recs_base if x["id"] == tid][0]
    ids_b = tok.encode(pr + r["text"], add_special_tokens=False)[:pr_len + 1400]
    rb = get_layer_res(ids_b)
    wpos = [i - 1 for i in range(pr_len + 10, len(ids_b)) if ids_b[i] in WAIT_IDS]
    for li in range(N_LAYERS):
        h_loop[li] += rb[li][pr_len + 700:pr_len + 1300].mean(0)
        if wpos:
            h_wait[li] += rb[li][wpos].mean(0)
    n_l += 1
    if wpos:
        n_w += 1

v_loop = [(h_loop[li]/n_l - h_conc[li]/n_c) for li in range(N_LAYERS)]
v_loop = [v / (v.norm() + 1e-8) for v in v_loop]
v_wait = [(h_wait[li]/n_w - h_conc[li]/n_c) for li in range(N_LAYERS)]
v_wait = [v / (v.norm() + 1e-8) for v in v_wait]

torch.save({"v_loop": v_loop, "v_wait": v_wait}, "scratch/layer_dirs.pt")

# Backup all weights we will touch (layers 8..23 output projections + all dt_bias + lm_head[THINK_END_ID])
orig_state = {}
for li, layer in enumerate(model.model.layers):
    orig_state[(li, "mlp")] = layer.mlp.down_proj.weight.data.clone().cpu()
    if hasattr(layer, "self_attn"):
        orig_state[(li, "attn")] = layer.self_attn.o_proj.weight.data.clone().cpu()
    else:
        orig_state[(li, "gdn")] = layer.linear_attn.out_proj.weight.data.clone().cpu()
        orig_state[(li, "dt")] = layer.linear_attn.dt_bias.data.clone().cpu()
orig_lm_end = model.lm_head.weight.data[THINK_END_ID].clone().cpu()

def reset():
    with torch.no_grad():
        for li, layer in enumerate(model.model.layers):
            layer.mlp.down_proj.weight.data.copy_(orig_state[(li, "mlp")].to(layer.mlp.down_proj.weight.device))
            if hasattr(layer, "self_attn"):
                layer.self_attn.o_proj.weight.data.copy_(orig_state[(li, "attn")].to(layer.self_attn.o_proj.weight.device))
            else:
                layer.linear_attn.out_proj.weight.data.copy_(orig_state[(li, "gdn")].to(layer.linear_attn.out_proj.weight.device))
                layer.linear_attn.dt_bias.data.copy_(orig_state[(li, "dt")].to(layer.linear_attn.dt_bias.device))
        model.lm_head.weight.data[THINK_END_ID].copy_(orig_lm_end.to(model.lm_head.weight.device))

def proj_out_dir(W, v, strength=1.0):
    # W: (1024, in_dim), v: (1024,) unit vector
    vf = v.to(W.device, torch.float32)
    Wf = W.float()
    Wf = Wf - strength * torch.outer(vf, vf @ Wf)
    W.copy_(Wf.to(W.dtype))

def ablate_direction(dirs, layers, strength=1.0):
    with torch.no_grad():
        for li in layers:
            layer = model.model.layers[li]
            proj_out_dir(layer.mlp.down_proj.weight.data, dirs[li], strength)
            if hasattr(layer, "self_attn"):
                proj_out_dir(layer.self_attn.o_proj.weight.data, dirs[li], strength)
            else:
                proj_out_dir(layer.linear_attn.out_proj.weight.data, dirs[li], strength)

def run_cfg(name, fn):
    reset()
    fn()
    t0 = time.time()
    recs = P.generate(tok, model, SUB, max_new_tokens=1536, batch=8, log=lambda s: None)
    dt = time.time() - t0
    rep = P.report(recs)
    print(f"\n[{name}] ({dt:.0f}s) acc={rep['accuracy']:.3f} hit_limit={rep['hit_limit']:.3f} "
          f"acc_fin={rep['acc_when_finished']:.3f} mean_tok={rep['mean_tokens']:.0f}")
    for r in recs:
        st = "LIMIT" if r["hit_limit"] else ("OK" if r["correct"] else f"WRONG({r['pred']!r} vs {r['gold']!r})")
        n_end = r["text"].count("</think>")
        print(f"    {r['id']} L{r['level']}: {r['tokens']:4d} tok | </think>x{n_end} | {st}")

# 1. Directional ablation of v_loop in layers 12..22
run_cfg("1_ablate_vloop_L12-22", lambda: ablate_direction(v_loop, range(12, 23), 1.0))
# 2. Directional ablation of v_wait in layers 12..22
run_cfg("2_ablate_vwait_L12-22", lambda: ablate_direction(v_wait, range(12, 23), 1.0))
# 3. Directional ablation of v_loop in ALL layers 6..23 + </think> x1.25
run_cfg("3_ablate_vloop_L6-23+end1.25", lambda: (
    ablate_direction(v_loop, range(6, 24), 1.0),
    model.lm_head.weight.data[THINK_END_ID].mul_(1.25)))
# 4. GDN dt_bias - 1.0 across ALL 18 GDN layers (slower forgetting -> better memory of already-checked steps?)
run_cfg("4_gdn_dt_minus1.0_all", lambda: [
    l.linear_attn.dt_bias.data.sub_(1.0) for l in model.model.layers if hasattr(l, "linear_attn")])
# 5. GDN dt_bias + 1.5 across ALL 18 GDN layers (faster forgetting -> break loop state?)
run_cfg("5_gdn_dt_plus1.5_all", lambda: [
    l.linear_attn.dt_bias.data.add_(1.5) for l in model.model.layers if hasattr(l, "linear_attn")])
