"""Test causal steering ceiling at layers 14, 16, 18, 20 with d_concise and -v_wait (plus L15.H7/L23.H5 x 0.3),
and simultaneously identify always-on 'bias' MLP neurons in each layer so winning steering can be baked into weights!"""
import json, os, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"
import torch

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

SUB_IDS = ["s01", "s03", "s06", "s09", "s11", "s14", "s15", "s18"]
SUB = [p for p in SYNTH_PROBLEMS if p["unique_id"] in SUB_IDS]

tok, model = P.load_model()
dirs = torch.load("scratch/layer_dirs.pt")
v_loop = dirs["v_loop"]   # unit(h_loop - h_concise)
v_wait = dirs["v_wait"]   # unit(h_wait - h_concise)

# Also measure typical residual stream norms at layers 12..22 so we pick sensible steering alphas
recs_base = json.load(open("scratch/baseline_recs.json", encoding="utf-8"))
probs_by_id = {p["unique_id"]: p for p in SYNTH_PROBLEMS}
p0 = probs_by_id["s01"]
msgs = [{"role": "user", "content": P.PROMPT.format(problem=p0["problem"])}]
pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
ids0 = tok.encode(pr + recs_base[0]["text"], add_special_tokens=False)[:600]

norms = {}
bias_neurons = {}
hs = []
for li in [14, 16, 18, 20, 22]:
    hs.append(model.model.layers[li].register_forward_hook(
        lambda m, a, o, idx=li: norms.__setitem__(idx, (o[0] if isinstance(o, tuple) else o)[0, 50:].float().norm(dim=-1).mean().item())))
    def mk_b(idx):
        def h(m, a):
            x = a[0][0, 50:].detach().float()  # (T, 3584)
            mu = x.mean(0)
            sd = x.std(0)
            # Find neurons with largest |mu| and lowest cv = sd / |mu|
            cv = sd / (mu.abs() + 1e-6)
            mask = mu.abs() > 1.0
            if mask.any():
                cands = mask.nonzero(as_tuple=True)[0]
                best = cands[cv[cands].argsort()[:3]]
                bias_neurons[idx] = [(int(i), round(mu[i].item(), 2), round(sd[i].item(), 2), round(cv[i].item(), 2)) for i in best]
        return h
    hs.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(mk_b(li)))
with torch.no_grad():
    model(torch.tensor([ids0], device=P.device()), use_cache=False)
for h in hs: h.remove()

print("Residual norms and best always-on 'bias' MLP neurons (idx, mean, std, cv):")
for li in [14, 16, 18, 20, 22]:
    print(f"  L{li:02d}: ||h||={norms[li]:5.1f} | bias_neurons={bias_neurons.get(li, [])}")

# Apply L15.H7 and L23.H5 x 0.3
with torch.no_grad():
    model.model.layers[15].self_attn.o_proj.weight.data[:, 7*256:8*256].mul_(0.3)
    model.model.layers[23].self_attn.o_proj.weight.data[:, 5*256:6*256].mul_(0.3)

def run_steer(name, layer_vecs):
    # layer_vecs: list of (li, vec_1024_on_gpu)
    hooks = []
    for li, vec in layer_vecs:
        v_dev = vec.to(P.device(), dtype=torch.bfloat16)
        def mk(v):
            def h(mod, args, out):
                if isinstance(out, tuple):
                    return (out[0] + v,) + out[1:]
                return out + v
            return h
        hooks.append(model.model.layers[li].register_forward_hook(mk(v_dev)))
    t0 = time.time()
    recs = P.generate(tok, model, SUB, max_new_tokens=1536, batch=8, log=lambda s: None)
    dt = time.time() - t0
    for h in hooks: h.remove()
    rep = P.report(recs)
    print(f"\n[{name}] ({dt:.0f}s) acc={rep['accuracy']:.3f} hit_limit={rep['hit_limit']:.3f} "
          f"acc_fin={rep['acc_when_finished']:.3f} mean_tok={rep['mean_tokens']:.0f}")
    for r in recs:
        st = "LIMIT" if r["hit_limit"] else ("OK" if r["correct"] else f"WRONG({r['pred']!r} vs {r['gold']!r})")
        n_end = r["text"].count("</think>")
        print(f"    {r['id']} L{r['level']}: {r['tokens']:4d} tok | </think>x{n_end} | {st}")

# Test steering with -v_wait (pushing toward concise, away from Wait) and -v_loop (pushing away from looping)
run_steer("1_steer_-vwait_L16_a0.08*norm", [(16, -0.08 * norms[16] * v_wait[16])])
run_steer("2_steer_-vwait_L18_a0.08*norm", [(18, -0.08 * norms[18] * v_wait[18])])
run_steer("3_steer_-vwait_L16_18_20_a0.04", [(li, -0.04 * norms[li] * v_wait[li]) for li in [16, 18, 20]])
run_steer("4_steer_-vloop_L16_18_20_a0.05", [(li, -0.05 * norms[li] * v_loop[li]) for li in [16, 18, 20]])
run_steer("5_steer_-vwait_L16_18_20_a0.07", [(li, -0.07 * norms[li] * v_wait[li]) for li in [16, 18, 20]])
