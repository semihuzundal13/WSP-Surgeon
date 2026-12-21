"""Test targeted upgrades directly ON TOP OF weight_program.py v1 (which already scored 5/8 = 0.625)."""
import os, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import torch
import patient as P
from scratch.synth_problems import SYNTH_PROBLEMS
import weight_program as wp

SUB_IDS = ["s01", "s03", "s06", "s09", "s11", "s14", "s15", "s18"]
SUB = [p for p in SYNTH_PROBLEMS if p["unique_id"] in SUB_IDS]

tok, model = P.load_model()
THINK_END_ID = 248069
# Untie lm_head so lm_head[248069] edits never touch embed_tokens[248069]
model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())

# Apply v1 base (v_wait L12-22 + L15.H7, L23.H5 x 0.3 + end x 1.22)
with torch.no_grad():
    wp.edit(model)

# Save v1 weights we will perturb
v1_lm_end = model.lm_head.weight.data[THINK_END_ID].clone().cpu()
v1_o15 = model.model.layers[15].self_attn.o_proj.weight.data.clone().cpu()
v1_o23 = model.model.layers[23].self_attn.o_proj.weight.data.clone().cpu()
v1_g21 = model.model.layers[21].linear_attn.out_proj.weight.data.clone().cpu()
v1_g22 = model.model.layers[22].linear_attn.out_proj.weight.data.clone().cpu()
HESIT = [(16, 998), (22, 573), (18, 881), (17, 1915), (16, 1699), (18, 1824), (21, 474), (20, 1111)]
v1_mlp = {li: model.model.layers[li].mlp.down_proj.weight.data.clone().cpu() for li in set(l for l, _ in HESIT)}

def reset_to_v1():
    with torch.no_grad():
        model.lm_head.weight.data[THINK_END_ID].copy_(v1_lm_end.to(model.lm_head.weight.device))
        model.model.layers[15].self_attn.o_proj.weight.data.copy_(v1_o15.to(model.lm_head.weight.device))
        model.model.layers[23].self_attn.o_proj.weight.data.copy_(v1_o23.to(model.lm_head.weight.device))
        model.model.layers[21].linear_attn.out_proj.weight.data.copy_(v1_g21.to(model.lm_head.weight.device))
        model.model.layers[22].linear_attn.out_proj.weight.data.copy_(v1_g22.to(model.lm_head.weight.device))
        for li, w in v1_mlp.items():
            model.model.layers[li].mlp.down_proj.weight.data.copy_(w.to(model.lm_head.weight.device))

def run_cfg(name, fn):
    reset_to_v1()
    with torch.no_grad():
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

# 1. v1 + untied end x1.30 (1.30 / 1.22 = 1.0656)
run_cfg("1_v1+untied_end1.30", lambda: model.lm_head.weight.data[THINK_END_ID].mul_(1.30 / 1.22))

# 2. v1 + GDN loop heads (L21.GDN15, L22.GDN02, L22.GDN13 x 0.4)
def cfg2():
    model.model.layers[21].linear_attn.out_proj.weight.data[:, 15*128:16*128].mul_(0.4)
    model.model.layers[22].linear_attn.out_proj.weight.data[:, 2*128:3*128].mul_(0.4)
    model.model.layers[22].linear_attn.out_proj.weight.data[:, 13*128:14*128].mul_(0.4)
run_cfg("2_v1+gdn_loop_x0.4", cfg2)

# 3. v1 + stronger induction dampening (L15.H7, L23.H5 from 0.3 -> 0.15) + end 1.30
def cfg3():
    model.model.layers[15].self_attn.o_proj.weight.data[:, 7*256:8*256].mul_(0.5)
    model.model.layers[23].self_attn.o_proj.weight.data[:, 5*256:6*256].mul_(0.5)
    model.lm_head.weight.data[THINK_END_ID].mul_(1.30 / 1.22)
run_cfg("3_v1+ind0.15+end1.30", cfg3)

# 4. v1 + hesitation MLP neuron ablation + GDN loop x0.5 + end 1.28
def cfg4():
    for li, ni in HESIT:
        model.model.layers[li].mlp.down_proj.weight.data[:, ni].zero_()
    model.model.layers[21].linear_attn.out_proj.weight.data[:, 15*128:16*128].mul_(0.5)
    model.model.layers[22].linear_attn.out_proj.weight.data[:, 2*128:3*128].mul_(0.5)
    model.lm_head.weight.data[THINK_END_ID].mul_(1.28 / 1.22)
run_cfg("4_v1+hesit0+gdn0.5+end1.28", cfg4)
