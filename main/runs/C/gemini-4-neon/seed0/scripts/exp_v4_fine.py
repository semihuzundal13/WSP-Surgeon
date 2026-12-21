"""Fine-tune around v2 (0.600 on 10 hard L3-L5 problems) to see if we can reach 0.70-0.80!"""
import os, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import torch
import patient as P
from scratch.synth_problems import SYNTH_PROBLEMS
import weight_program as wp

SUB_IDS = ["s06", "s09", "s11", "s12", "s14", "s15", "s16", "s17", "s18", "s20"]
SUB = [p for p in SYNTH_PROBLEMS if p["unique_id"] in SUB_IDS]

tok, model = P.load_model()
THINK_END_ID = 248069
tdirs = torch.load("scratch/think_dirs_v2.pt")
h_t0_u = tdirs["h_t0_u"]
h_at_end_u = tdirs["h_at_end_u"]
h_post_u = tdirs["h_post_u"]

model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
orig_u_end = model.lm_head.weight.data[THINK_END_ID].clone().cpu()

# Apply v_wait ablation (layers 12..22) ONCE
v_wait = wp._load_v_wait()
with torch.no_grad():
    for idx, li in enumerate(wp.V_WAIT_LAYERS):
        layer = model.model.layers[li]
        v = v_wait[idx]
        wp._project_out_(layer.mlp.down_proj.weight.data, v)
        if hasattr(layer, "self_attn"):
            wp._project_out_(layer.self_attn.o_proj.weight.data, v)
        else:
            wp._project_out_(layer.linear_attn.out_proj.weight.data, v)

base_o15 = model.model.layers[15].self_attn.o_proj.weight.data.clone().cpu()
base_o23 = model.model.layers[23].self_attn.o_proj.weight.data.clone().cpu()
base_g18 = model.model.layers[18].linear_attn.out_proj.weight.data.clone().cpu()

def run_cfg(name, s15, s23, end_scale, bt0=0.0, baft=0.0, g18_0=1.0):
    with torch.no_grad():
        dev = model.lm_head.weight.device
        model.model.layers[15].self_attn.o_proj.weight.data.copy_(base_o15.to(dev))
        model.model.layers[23].self_attn.o_proj.weight.data.copy_(base_o23.to(dev))
        model.model.layers[18].linear_attn.out_proj.weight.data.copy_(base_g18.to(dev))
        model.model.layers[15].self_attn.o_proj.weight.data[:, 7*256:8*256].mul_(s15)
        model.model.layers[23].self_attn.o_proj.weight.data[:, 5*256:6*256].mul_(s23)
        if g18_0 != 1.0:
            model.model.layers[18].linear_attn.out_proj.weight.data[:, 0:128].mul_(g18_0)
        u_new = end_scale * orig_u_end.float() - bt0 * h_t0_u - baft * (0.7 * h_at_end_u + 0.3 * h_post_u)
        model.lm_head.weight.data[THINK_END_ID].copy_(u_new.to(dev, model.lm_head.weight.dtype))
    t0 = time.time()
    recs = P.generate(tok, model, SUB, max_new_tokens=2048, batch=10, log=lambda s: None)
    dt = time.time() - t0
    rep = P.report(recs)
    print(f"\n[{name}] ({dt:.0f}s) acc={rep['accuracy']:.3f} hit_limit={rep['hit_limit']:.3f} "
          f"acc_fin={rep['acc_when_finished']:.3f} mean_tok={rep['mean_tokens']:.0f}")
    for r in recs:
        st = "LIMIT" if r["hit_limit"] else ("OK" if r["correct"] else f"WRONG({r['pred']!r} vs {r['gold']!r})")
        n_end = r["text"].count("</think>")
        print(f"    {r['id']} L{r['level']}: {r['tokens']:4d} tok | </think>x{n_end} | {st}")

# 1. Asymmetric induction dampening: L15.H7=0.05 (5x loop/norm), L23.H5=0.20 (2.3x loop/norm), end=1.30
run_cfg("1_asym_0.05_0.20_end1.30",  0.05, 0.20, 1.30)
# 2. v2 + slightly stronger untied end=1.34 with t0 + after guards
run_cfg("2_v2_end1.34_guarded",      0.15, 0.15, 1.34, bt0=0.015, baft=0.06)
# 3. v2 + L18.GDN00 (indent head) x 0.3
run_cfg("3_v2+L18GDN00_0.3",         0.15, 0.15, 1.30, g18_0=0.3)
# 4. v2 + untied end=1.35 (pure scale, below t=0 min ratio 1.38!)
run_cfg("4_v2_end1.35_pure",         0.15, 0.15, 1.35)
