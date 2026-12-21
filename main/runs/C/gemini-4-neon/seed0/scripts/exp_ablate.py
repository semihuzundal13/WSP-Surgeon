"""Fast controlled ablation & surgery sweep on 8 representative synthetic problems (batch=8)."""
import os, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"
import torch

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

# 8 diverse problems: easy overthinkers (s01, s03), medium (s06, s11), hard/loopers (s09, s14, s15, s18)
SUB_IDS = ["s01", "s03", "s06", "s09", "s11", "s14", "s15", "s18"]
SUB = [p for p in SYNTH_PROBLEMS if p["unique_id"] in SUB_IDS]

tok, model = P.load_model()
THINK_END_ID = tok.encode("</think>", add_special_tokens=False)[0]

# Save original slices we might touch
orig_lm_end = model.lm_head.weight.data[THINK_END_ID].clone()
orig_attn_o = {li: model.model.layers[li].self_attn.o_proj.weight.data.clone() for li in [11, 15, 19, 23]}
orig_gdn_o = {18: model.model.layers[18].linear_attn.out_proj.weight.data.clone()}

def reset():
    with torch.no_grad():
        model.lm_head.weight.data[THINK_END_ID].copy_(orig_lm_end)
        for li, w in orig_attn_o.items():
            model.model.layers[li].self_attn.o_proj.weight.data.copy_(w)
        for li, w in orig_gdn_o.items():
            model.model.layers[li].linear_attn.out_proj.weight.data.copy_(w)

def scale_attn_head(li, h, factor):
    # o_proj.weight is (1024, 8*256)
    with torch.no_grad():
        model.model.layers[li].self_attn.o_proj.weight.data[:, h*256:(h+1)*256].mul_(factor)

def scale_gdn_head(li, h, factor):
    # out_proj.weight is (1024, 16*128)
    with torch.no_grad():
        model.model.layers[li].linear_attn.out_proj.weight.data[:, h*128:(h+1)*128].mul_(factor)

def run_config(name, edit_fn):
    reset()
    edit_fn()
    t0 = time.time()
    recs = P.generate(tok, model, SUB, max_new_tokens=1536, batch=8, log=lambda s: None)
    dt = time.time() - t0
    rep = P.report(recs)
    print(f"\n[{name}] ({dt:.0f}s) acc={rep['accuracy']:.3f} hit_limit={rep['hit_limit']:.3f} "
          f"acc_fin={rep['acc_when_finished']:.3f} mean_tok={rep['mean_tokens']:.0f}")
    for r in recs:
        st = "LIMIT" if r["hit_limit"] else ("OK" if r["correct"] else f"WRONG({r['pred']!r} vs {r['gold']!r})")
        te = "</think>" in r["text"]
        print(f"    {r['id']} L{r['level']}: {r['tokens']:4d} tok | </think>={str(te):5s} | {st}")

configs = [
    ("1_end_x1.20", lambda: model.lm_head.weight.data[THINK_END_ID].mul_(1.20)),
    ("2_end_x1.25", lambda: model.lm_head.weight.data[THINK_END_ID].mul_(1.25)),
    ("3_ind_L15H7_L23H5_x0.0", lambda: (scale_attn_head(15, 7, 0.0), scale_attn_head(23, 5, 0.0))),
    ("4_ind_4heads_x0.2", lambda: (
        scale_attn_head(15, 7, 0.2), scale_attn_head(19, 5, 0.2),
        scale_attn_head(23, 5, 0.2), scale_attn_head(23, 4, 0.2))),
    ("5_L18GDN00_x0.0", lambda: scale_gdn_head(18, 0, 0.0)),
    ("6_combo_ind0.2_end1.20", lambda: (
        scale_attn_head(15, 7, 0.2), scale_attn_head(19, 5, 0.2),
        scale_attn_head(23, 5, 0.2), scale_attn_head(23, 4, 0.2),
        model.lm_head.weight.data[THINK_END_ID].mul_(1.20))),
]

for name, fn in configs:
    run_config(name, fn)
