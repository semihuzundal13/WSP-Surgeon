"""Refine the breakthrough v_wait directional ablation surgery on 8 problems (max_new_tokens=2048)."""
import json, os, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"
import torch

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

SUB_IDS = ["s01", "s03", "s06", "s09", "s11", "s14", "s15", "s18"]
SUB = [p for p in SYNTH_PROBLEMS if p["unique_id"] in SUB_IDS]

tok, model = P.load_model()
THINK_END_ID = tok.encode("</think>", add_special_tokens=False)[0]
dirs = torch.load("scratch/layer_dirs.pt")
v_loop = dirs["v_loop"]
v_wait = dirs["v_wait"]

# Orthogonalize v_loop against v_wait per layer for rank-2 test
v_loop_orth = []
for li in range(len(v_wait)):
    u = v_loop[li] - (v_loop[li] @ v_wait[li]) * v_wait[li]
    v_loop_orth.append(u / (u.norm() + 1e-8))

# Backup weights
orig_state = {}
for li, layer in enumerate(model.model.layers):
    orig_state[(li, "mlp")] = layer.mlp.down_proj.weight.data.clone().cpu()
    if hasattr(layer, "self_attn"):
        orig_state[(li, "attn")] = layer.self_attn.o_proj.weight.data.clone().cpu()
    else:
        orig_state[(li, "gdn")] = layer.linear_attn.out_proj.weight.data.clone().cpu()
orig_lm_end = model.lm_head.weight.data[THINK_END_ID].clone().cpu()

def reset():
    with torch.no_grad():
        for li, layer in enumerate(model.model.layers):
            layer.mlp.down_proj.weight.data.copy_(orig_state[(li, "mlp")].to(layer.mlp.down_proj.weight.device))
            if hasattr(layer, "self_attn"):
                layer.self_attn.o_proj.weight.data.copy_(orig_state[(li, "attn")].to(layer.self_attn.o_proj.weight.device))
            else:
                layer.linear_attn.out_proj.weight.data.copy_(orig_state[(li, "gdn")].to(layer.linear_attn.out_proj.weight.device))
        model.lm_head.weight.data[THINK_END_ID].copy_(orig_lm_end.to(model.lm_head.weight.device))

def proj_out_dir(W, v, strength=1.0):
    vf = v.to(W.device, torch.float32)
    Wf = W.float()
    Wf = Wf - strength * torch.outer(vf, vf @ Wf)
    W.copy_(Wf.to(W.dtype))

def ablate_direction(dlist, layers, strength=1.0):
    with torch.no_grad():
        for li in layers:
            layer = model.model.layers[li]
            proj_out_dir(layer.mlp.down_proj.weight.data, dlist[li], strength)
            if hasattr(layer, "self_attn"):
                proj_out_dir(layer.self_attn.o_proj.weight.data, dlist[li], strength)
            else:
                proj_out_dir(layer.linear_attn.out_proj.weight.data, dlist[li], strength)

def scale_attn_head(li, h, factor):
    with torch.no_grad():
        model.model.layers[li].self_attn.o_proj.weight.data[:, h*256:(h+1)*256].mul_(factor)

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

run_cfg("1_vwait_L12-22_s1.0", lambda: ablate_direction(v_wait, range(12, 23), 1.0))
run_cfg("2_vwait_L8-23_s1.0",  lambda: ablate_direction(v_wait, range(8, 24), 1.0))
run_cfg("3_vwait_L12-22_s1.3", lambda: ablate_direction(v_wait, range(12, 23), 1.3))
run_cfg("4_rank2_L12-22_s1.0", lambda: (
    ablate_direction(v_wait, range(12, 23), 1.0),
    ablate_direction(v_loop_orth, range(12, 23), 1.0)))
run_cfg("5_vwait_L12-22_s1.0+end1.18+ind0.3", lambda: (
    ablate_direction(v_wait, range(12, 23), 1.0),
    scale_attn_head(15, 7, 0.3), scale_attn_head(23, 5, 0.3),
    model.lm_head.weight.data[THINK_END_ID].mul_(1.18)))
