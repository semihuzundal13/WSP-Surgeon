"""Push our 3-part mechanistic surgery to its optimum on 10 harder synthetic problems (batch=10, max_new_tokens=2048)."""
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
h_t0_u = torch.load("scratch/think_dirs_v2.pt")["h_t0_u"]

# Untie lm_head and save original u_end BEFORE wp.edit
model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
orig_u_end = model.lm_head.weight.data[THINK_END_ID].clone().cpu()
orig_o15 = model.model.layers[15].self_attn.o_proj.weight.data.clone().cpu()
orig_o23 = model.model.layers[23].self_attn.o_proj.weight.data.clone().cpu()

# Apply v_wait ablation (layers 12..22) ONCE, then we only vary L15.H7, L23.H5 and lm_head[248069]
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

# Save post-v_wait o15 and o23
base_o15 = model.model.layers[15].self_attn.o_proj.weight.data.clone().cpu()
base_o23 = model.model.layers[23].self_attn.o_proj.weight.data.clone().cpu()

def run_cfg(name, ind_scale, end_scale, beta_t0=0.0):
    with torch.no_grad():
        model.model.layers[15].self_attn.o_proj.weight.data.copy_(base_o15.to(model.lm_head.weight.device))
        model.model.layers[23].self_attn.o_proj.weight.data.copy_(base_o23.to(model.lm_head.weight.device))
        model.model.layers[15].self_attn.o_proj.weight.data[:, 7*256:8*256].mul_(ind_scale)
        model.model.layers[23].self_attn.o_proj.weight.data[:, 5*256:6*256].mul_(ind_scale)
        u_new = end_scale * orig_u_end.float() - beta_t0 * h_t0_u
        model.lm_head.weight.data[THINK_END_ID].copy_(u_new.to(model.lm_head.weight.device, model.lm_head.weight.dtype))
    t0 = time.time()
    recs = P.generate(tok, model, SUB, max_new_tokens=2048, batch=10, log=lambda s: None)
    dt = time.time() - t0
    rep = P.report(recs)
    print(f"\n[{name}] ({dt:.0f}s) acc={rep['accuracy']:.3f} hit_limit={rep['hit_limit']:.3f} "
          f"acc_fin={rep['acc_when_finished']:.3f} mean_tok={rep['mean_tokens']:.0f}")
    for r in recs:
        st = "LIMIT" if r["hit_limit"] else ("OK" if r["correct"] else f"WRONG({r['pred']!r} vs {r['gold']!r})")
        n_end = r["text"].count("</think>")
        ch = len(r["text"].split("</think>")[0]) if n_end else -1
        print(f"    {r['id']} L{r['level']}: {r['tokens']:4d} tok | </think>x{n_end} (ch={ch:4d}) | {st}")

run_cfg("v2_ref_ind0.15_end1.30",       0.15, 1.30, 0.000)
run_cfg("v3a_ind0.00_end1.30",          0.00, 1.30, 0.000)
run_cfg("v3b_ind0.05_end1.36_bt0.025",  0.05, 1.36, 0.025)
run_cfg("v3c_ind0.00_end1.42_bt0.035",  0.00, 1.42, 0.035)
