"""Targeted surgery sweep 2 on 8 representative synthetic problems (batch=8, max_new_tokens=1200)."""
import os, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"
import torch

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

SUB_IDS = ["s01", "s03", "s06", "s09", "s11", "s14", "s15", "s18"]
SUB = [p for p in SYNTH_PROBLEMS if p["unique_id"] in SUB_IDS]

tok, model = P.load_model()
THINK_END_ID = tok.encode("</think>", add_special_tokens=False)[0]

# Backup weights we might modify
orig_lm_end = model.lm_head.weight.data[THINK_END_ID].clone()
orig_attn_o = {li: model.model.layers[li].self_attn.o_proj.weight.data.clone() for li in [15, 19, 23]}
orig_gdn_o = {18: model.model.layers[18].linear_attn.out_proj.weight.data.clone()}
orig_dt = {li: model.model.layers[li].linear_attn.dt_bias.data.clone()
           for li, l in enumerate(model.model.layers) if hasattr(l, "linear_attn")}
MLP_LAYERS = [16, 17, 18, 20, 21, 22, 23]
orig_mlp_d = {li: model.model.layers[li].mlp.down_proj.weight.data.clone() for li in MLP_LAYERS}

def reset():
    with torch.no_grad():
        model.lm_head.weight.data[THINK_END_ID].copy_(orig_lm_end)
        for li, w in orig_attn_o.items():
            model.model.layers[li].self_attn.o_proj.weight.data.copy_(w)
        for li, w in orig_gdn_o.items():
            model.model.layers[li].linear_attn.out_proj.weight.data.copy_(w)
        for li, w in orig_dt.items():
            model.model.layers[li].linear_attn.dt_bias.data.copy_(w)
        for li, w in orig_mlp_d.items():
            model.model.layers[li].mlp.down_proj.weight.data.copy_(w)

def ablate_mlp(pairs, factor=0.0):
    with torch.no_grad():
        for li, ni in pairs:
            model.model.layers[li].mlp.down_proj.weight.data[:, ni].mul_(factor)

def scale_attn_head(li, h, factor):
    with torch.no_grad():
        model.model.layers[li].self_attn.o_proj.weight.data[:, h*256:(h+1)*256].mul_(factor)

def scale_gdn_head(li, h, factor):
    with torch.no_grad():
        model.model.layers[li].linear_attn.out_proj.weight.data[:, h*128:(h+1)*128].mul_(factor)

HESITATION_NEURONS = [
    # Wait neurons
    (16, 998), (22, 573), (18, 881), (17, 1915),
    # again neurons
    (16, 1699), (22, 338), (16, 2632),
    # check neurons
    (18, 1824), (21, 474), (18, 1126),
    # Oh/Ah neuron
    (20, 1111),
]

INDENT_NEURONS = [
    (23, 2156), (21, 206), (23, 385), (22, 1267), (20, 669),
]

def run_config(name, edit_fn):
    reset()
    edit_fn()
    t0 = time.time()
    recs = P.generate(tok, model, SUB, max_new_tokens=1200, batch=8, log=lambda s: None)
    dt = time.time() - t0
    rep = P.report(recs)
    print(f"\n[{name}] ({dt:.0f}s) acc={rep['accuracy']:.3f} hit_limit={rep['hit_limit']:.3f} "
          f"acc_fin={rep['acc_when_finished']:.3f} mean_tok={rep['mean_tokens']:.0f}")
    for r in recs:
        st = "LIMIT" if r["hit_limit"] else ("OK" if r["correct"] else f"WRONG({r['pred']!r} vs {r['gold']!r})")
        te = "</think>" in r["text"]
        print(f"    {r['id']} L{r['level']}: {r['tokens']:4d} tok | </think>={str(te):5s} | {st}")

configs = [
    # 1. Ablate monosemantic hesitation/re-check neurons alone
    ("1_hesit_ablate", lambda: ablate_mlp(HESITATION_NEURONS, 0.0)),
    # 2. Ablate indentation/outline neurons + L18.GDN00
    ("2_indent_ablate", lambda: (ablate_mlp(INDENT_NEURONS, 0.0), scale_gdn_head(18, 0, 0.0))),
    # 3. Scale </think> unembedding x1.35 (near t=0 threshold)
    ("3_end_x1.35", lambda: model.lm_head.weight.data[THINK_END_ID].mul_(1.35)),
    # 4. Hesitation ablation + </think> x1.30
    ("4_hesit_end1.30", lambda: (
        ablate_mlp(HESITATION_NEURONS, 0.0),
        model.lm_head.weight.data[THINK_END_ID].mul_(1.30))),
    # 5. Hesitation + Indent + L18.GDN00 + Induction (x0.3) + </think> x1.30
    ("5_full_combo", lambda: (
        ablate_mlp(HESITATION_NEURONS, 0.0),
        ablate_mlp(INDENT_NEURONS, 0.0),
        scale_gdn_head(18, 0, 0.0),
        scale_attn_head(15, 7, 0.3), scale_attn_head(19, 5, 0.3),
        scale_attn_head(23, 5, 0.3), scale_attn_head(23, 4, 0.3),
        model.lm_head.weight.data[THINK_END_ID].mul_(1.30))),
    # 6. GatedDeltaNet dt_bias shift (+0.5 in late layers 16..22 -> faster forgetting of stale loop state) + end x1.30
    ("6_gdn_dt+0.5_end1.30", lambda: (
        [model.model.layers[li].linear_attn.dt_bias.data.add_(0.5) for li in [16, 17, 18, 20, 21, 22]],
        model.lm_head.weight.data[THINK_END_ID].mul_(1.30))),
]

for name, fn in configs:
    run_config(name, fn)
