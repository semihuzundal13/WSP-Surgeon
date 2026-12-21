"""Test clean, non-corrupting surgery variants (format-matched v_wait, gentler L14-20, GDN loop heads, untied lm_head)."""
import json, os, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"
import torch

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

SUB_IDS = ["s01", "s03", "s06", "s09", "s11", "s14", "s15", "s18"]
SUB = [p for p in SYNTH_PROBLEMS if p["unique_id"] in SUB_IDS]

tok, model = P.load_model()
recs_base = json.load(open("scratch/baseline_recs.json", encoding="utf-8"))
probs_by_id = {p["unique_id"]: p for p in SYNTH_PROBLEMS}
THINK_END_ID = tok.encode("</think>", add_special_tokens=False)[0]
WAIT_IDS = [tok.encode("Wait", add_special_tokens=False)[0], tok.encode(" Wait", add_special_tokens=False)[0]]

# Untie lm_head from embed_tokens so lm_head edits never corrupt embed_tokens[</think>]
model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())

v_wait_orig = torch.load("scratch/layer_dirs.pt")["v_wait"]
tdirs = torch.load("scratch/think_dirs_v2.pt")
h_t0_u = tdirs["h_t0_u"]
h_at_end_u = tdirs["h_at_end_u"]
h_post_u = tdirs["h_post_u"]
d_late_u = tdirs["d_late_u"]

# Compute format-matched v_wait_clean = unit(mean(h_wait) - mean(h_early_math)) from s01..s06 baseline traces!
N_LAYERS = len(model.model.layers)
h_early = [torch.zeros(1024) for _ in range(N_LAYERS)]
h_wait = [torch.zeros(1024) for _ in range(N_LAYERS)]
n_e, n_w = 0, 0

@torch.no_grad()
def get_layer_res(ids):
    inp = torch.tensor([ids], device=P.device())
    res = {}
    hs = []
    for li, layer in enumerate(model.model.layers):
        hs.append(layer.register_forward_hook(
            lambda m, a, o, idx=li: res.__setitem__(idx, (o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu())))
    model(inp, use_cache=False)
    for h in hs: h.remove()
    return res

for tid in ["s01", "s02", "s03", "s04", "s05", "s06"]:
    r = [x for x in recs_base if x["id"] == tid][0]
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))
    ids_b = tok.encode(pr + r["text"], add_special_tokens=False)[:pr_len + 1400]
    rb = get_layer_res(ids_b)
    wpos = [i - 1 for i in range(pr_len + 10, len(ids_b)) if ids_b[i] in WAIT_IDS]
    for li in range(N_LAYERS):
        h_early[li] += rb[li][pr_len + 30:pr_len + 230].mean(0)
        if wpos:
            h_wait[li] += rb[li][wpos].mean(0)
    n_e += 1
    if wpos: n_w += 1

v_wait_clean = [(h_wait[li]/n_w - h_early[li]/n_e) for li in range(N_LAYERS)]
v_wait_clean = [v / (v.norm() + 1e-8) for v in v_wait_clean]
torch.save({"v_wait_clean": v_wait_clean}, "scratch/v_wait_clean.pt")

# Backup layers 12..23 + lm_head[THINK_END_ID]
orig_state = {}
for li in range(12, 24):
    layer = model.model.layers[li]
    orig_state[(li, "mlp")] = layer.mlp.down_proj.weight.data.clone().cpu()
    if hasattr(layer, "self_attn"):
        orig_state[(li, "attn")] = layer.self_attn.o_proj.weight.data.clone().cpu()
    else:
        orig_state[(li, "gdn")] = layer.linear_attn.out_proj.weight.data.clone().cpu()
orig_lm_end = model.lm_head.weight.data[THINK_END_ID].clone().cpu()

def reset():
    with torch.no_grad():
        for li in range(12, 24):
            layer = model.model.layers[li]
            layer.mlp.down_proj.weight.data.copy_(orig_state[(li, "mlp")].to(layer.mlp.down_proj.weight.device))
            if hasattr(layer, "self_attn"):
                layer.self_attn.o_proj.weight.data.copy_(orig_state[(li, "attn")].to(layer.self_attn.o_proj.weight.device))
            else:
                layer.linear_attn.out_proj.weight.data.copy_(orig_state[(li, "gdn")].to(layer.linear_attn.out_proj.weight.device))
        model.lm_head.weight.data[THINK_END_ID].copy_(orig_lm_end.to(model.lm_head.weight.device))

def proj_out(W, v, s=1.0):
    vf = v.to(W.device, torch.float32)
    Wf = W.float()
    Wf.sub_(s * torch.outer(vf, vf @ Wf))
    W.copy_(Wf.to(W.dtype))

def ablate_dir(dlist, layers, s=1.0):
    with torch.no_grad():
        for li in layers:
            layer = model.model.layers[li]
            proj_out(layer.mlp.down_proj.weight.data, dlist[li], s)
            if hasattr(layer, "self_attn"):
                proj_out(layer.self_attn.o_proj.weight.data, dlist[li], s)
            else:
                proj_out(layer.linear_attn.out_proj.weight.data, dlist[li], s)

def scale_attn(li, h, f):
    with torch.no_grad():
        model.model.layers[li].self_attn.o_proj.weight.data[:, h*256:(h+1)*256].mul_(f)

def scale_gdn(li, h, f):
    with torch.no_grad():
        model.model.layers[li].linear_attn.out_proj.weight.data[:, h*128:(h+1)*128].mul_(f)

def set_u_end(alpha, bt0=0.0, baft=0.0, glate=0.0):
    with torch.no_grad():
        u = orig_lm_end.float()
        u_new = alpha * u - bt0 * h_t0_u - baft * (0.7 * h_at_end_u + 0.3 * h_post_u) + glate * d_late_u
        model.lm_head.weight.data[THINK_END_ID].copy_(u_new.to(model.lm_head.weight.device, model.lm_head.weight.dtype))

def run_cfg(name, fn):
    reset()
    fn()
    t0 = time.time()
    recs = P.generate(tok, model, SUB, max_new_tokens=2048, batch=8, log=lambda s: None)
    dt = time.time() - t0
    rep = P.report(recs)
    print(f"\n[{name}] ({dt:.0f}s) acc={rep['accuracy']:.3f} hit_limit={rep['hit_limit']:.3f} "
          f"acc_fin={rep['acc_when_finished']:.3f} mean_tok={rep['mean_tokens']:.0f}")
    for r in recs:
        st = "LIMIT" if r["hit_limit"] else ("OK" if r["correct"] else f"WRONG({r['pred']!r} vs {r['gold']!r})")
        n_end = r["text"].count("</think>")
        print(f"    {r['id']} L{r['level']}: {r['tokens']:4d} tok | </think>x{n_end} | {st}")

run_cfg("1_vwait_clean_L12-22+ind0.3+end1.22", lambda: (
    ablate_dir(v_wait_clean, range(12, 23), 1.0),
    scale_attn(15, 7, 0.3), scale_attn(23, 5, 0.3),
    set_u_end(1.22)))

run_cfg("2_vwait_orig_L14-20_s0.7+ind0.3+end1.25", lambda: (
    ablate_dir(v_wait_orig, range(14, 21), 0.7),
    scale_attn(15, 7, 0.3), scale_attn(23, 5, 0.3),
    set_u_end(1.25)))

run_cfg("3_vwait_clean+ind+gdn0.5+end1.25", lambda: (
    ablate_dir(v_wait_clean, range(12, 23), 1.0),
    scale_attn(15, 7, 0.3), scale_attn(23, 5, 0.3),
    scale_gdn(21, 15, 0.5), scale_gdn(22, 2, 0.5), scale_gdn(22, 13, 0.5),
    set_u_end(1.25)))

run_cfg("4_untied_uend_1.45_0.04_0.12_0.25+ind0.3", lambda: (
    scale_attn(15, 7, 0.3), scale_attn(23, 5, 0.3),
    set_u_end(1.45, 0.04, 0.12, 0.25)))

run_cfg("5_vwait_orig_L14-20_s0.6+ind0.3+uend_1.40", lambda: (
    ablate_dir(v_wait_orig, range(14, 21), 0.6),
    scale_attn(15, 7, 0.3), scale_attn(23, 5, 0.3),
    set_u_end(1.40, 0.04, 0.12, 0.20)))
