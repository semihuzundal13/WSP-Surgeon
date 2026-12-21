"""Test orthogonalized + late-loop-aware lm_head[</think>] edit in actual generation on 8 problems!"""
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

# Compute h_t0_u and d_late_u from s01..s06 ONLY
@torch.no_grad()
def get_post(ids):
    inp = torch.tensor([ids], device=P.device())
    buf = {}
    hk = model.model.norm.register_forward_hook(lambda m, a, o: buf.__setitem__("post", o[0].detach().float().cpu()))
    model(inp, use_cache=False)
    hk.remove()
    return buf["post"]

h_t0s, h_earlies, h_lates = [], [], []
for tid in ["s01", "s02", "s03", "s04", "s05", "s06"]:
    r = [x for x in recs_base if x["id"] == tid][0]
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))
    ids = tok.encode(pr + r["text"], add_special_tokens=False)[:pr_len + 1400]
    post = get_post(ids)
    h_t0s.append(post[pr_len - 1])
    h_earlies.append(post[pr_len + 20:pr_len + 200].mean(0))
    h_lates.append(post[pr_len + 700:pr_len + 1300].mean(0))

h_t0_u = torch.stack(h_t0s).mean(0)
h_t0_u = h_t0_u / h_t0_u.norm()
d_late = torch.stack(h_lates).mean(0) - torch.stack(h_earlies).mean(0)
d_late = d_late - (d_late @ h_t0_u) * h_t0_u
d_late_u = d_late / d_late.norm()

# Save these two unit vectors for reuse
torch.save({"h_t0_u": h_t0_u, "d_late_u": d_late_u}, "scratch/think_dirs.pt")

# Backup weights
orig_lm_end = model.lm_head.weight.data[THINK_END_ID].clone()
orig_attn_o = {li: model.model.layers[li].self_attn.o_proj.weight.data.clone() for li in [15, 19, 23]}
HESIT = [(16, 998), (22, 573), (18, 881), (17, 1915), (16, 1699), (20, 1111)]
orig_mlp_d = {li: model.model.layers[li].mlp.down_proj.weight.data.clone() for li in set(l for l, _ in HESIT)}

def reset():
    with torch.no_grad():
        model.lm_head.weight.data[THINK_END_ID].copy_(orig_lm_end)
        for li, w in orig_attn_o.items():
            model.model.layers[li].self_attn.o_proj.weight.data.copy_(w)
        for li, w in orig_mlp_d.items():
            model.model.layers[li].mlp.down_proj.weight.data.copy_(w)

def set_u_end(alpha, beta, gamma):
    with torch.no_grad():
        u = orig_lm_end.float().cpu()
        u_new = alpha * u - beta * h_t0_u + gamma * d_late_u
        model.lm_head.weight.data[THINK_END_ID].copy_(u_new.to(orig_lm_end.device, orig_lm_end.dtype))

def scale_attn_head(li, h, factor):
    with torch.no_grad():
        model.model.layers[li].self_attn.o_proj.weight.data[:, h*256:(h+1)*256].mul_(factor)

def ablate_hesit():
    with torch.no_grad():
        for li, ni in HESIT:
            model.model.layers[li].mlp.down_proj.weight.data[:, ni].zero_()

def run_config(name, fn):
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
        te = "</think>" in r["text"]
        think_len = len(r["text"].split("</think>")[0]) if te else -1
        print(f"    {r['id']} L{r['level']}: {r['tokens']:4d} tok | </think>={str(te):5s} (ch={think_len:4d}) | {st}")

run_config("1_uend_1.55_0.05_0.35", lambda: set_u_end(1.55, 0.05, 0.35))
run_config("2_uend_1.60_0.05_0.40", lambda: set_u_end(1.60, 0.05, 0.40))
run_config("3_uend_1.60_0.05_0.35+ind0.4", lambda: (
    set_u_end(1.60, 0.05, 0.35),
    scale_attn_head(15, 7, 0.4), scale_attn_head(19, 5, 0.4),
    scale_attn_head(23, 5, 0.4), scale_attn_head(23, 4, 0.4)))
run_config("4_uend_1.60_0.05_0.35+hesit0", lambda: (
    set_u_end(1.60, 0.05, 0.35),
    ablate_hesit()))
