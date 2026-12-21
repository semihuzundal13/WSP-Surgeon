"""Per-head exact Direct Logit Attribution (with final RMSNorm scaling) for:
1) Normal math reasoning tokens (early, non-looping)
2) Verbatim/cyclic loop tokens (late in s09, s14, s15)
3) </think> logit at near-finish positions (in s01, s03, s10)
Also checks attention weights of full-attention heads to detect induction/copying heads!
"""
import json, sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

tok, model = P.load_model()
recs = json.load(open("scratch/baseline_recs.json", encoding="utf-8"))
probs_by_id = {p["unique_id"]: p for p in SYNTH_PROBLEMS}
THINK_END_ID = tok.encode("</think>", add_special_tokens=False)[0]

W_U = model.lm_head.weight.detach().float()  # (vocab, d_model)
u_end = W_U[THINK_END_ID]
norm_w = model.model.norm.weight.detach().float()
# Check Qwen3_5RMSNorm forward implementation!
import inspect
print("RMSNorm forward:")
print(inspect.getsource(model.model.norm.forward))
print("embed tied to lm_head:", model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr())

# Inspect Qwen3_5Attention and GatedDeltaNet out_proj shapes
FULL_ATTN_LAYERS = [i for i, l in enumerate(model.model.layers) if hasattr(l, "self_attn")]
GDN_LAYERS = [i for i, l in enumerate(model.model.layers) if hasattr(l, "linear_attn")]
print("FULL_ATTN_LAYERS:", FULL_ATTN_LAYERS)
print("GDN_LAYERS:", GDN_LAYERS)

# Hook o_proj / out_proj inputs to decompose exact per-head outputs!
@torch.no_grad()
def probe_trace(rec, max_gen=1400):
    p = probs_by_id[rec["id"]]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    full_ids = tok.encode(prompt_str + rec["text"], add_special_tokens=False)
    full_ids = full_ids[:min(len(full_ids), len(prompt_ids) + max_gen)]
    inp = torch.tensor([full_ids], device=P.device())
    start = len(prompt_ids)

    attn_in = {}
    gdn_in = {}
    final_hidden = {}
    hooks = []
    for li in FULL_ATTN_LAYERS:
        def mk(idx):
            def h(mod, args):
                attn_in[idx] = args[0][0].detach().float()  # (seq, 2048) = (seq, 8*256)
            return h
        hooks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(mk(li)))
    for li in GDN_LAYERS:
        def mk(idx):
            def h(mod, args):
                gdn_in[idx] = args[0][0].detach().float()  # (seq, 2048) = (seq, 16*128)
            return h
        hooks.append(model.model.layers[li].linear_attn.out_proj.register_forward_pre_hook(mk(li)))
    def h_norm(mod, args):
        final_hidden["pre"] = args[0][0].detach().float()  # (seq, 1024)
    hooks.append(model.model.norm.register_forward_pre_hook(h_norm))

    out = model(inp, use_cache=False)
    for h in hooks:
        h.remove()

    logits = out.logits[0].float()
    h_pre = final_hidden["pre"]  # (seq, 1024)
    eps = model.model.norm.eps
    inv_rms = torch.rsqrt(h_pre.pow(2).mean(dim=-1, keepdim=True) + eps)  # (seq, 1)
    # Qwen3_5RMSNorm multiplies by (1 + weight)
    scale_vec = inv_rms * (1.0 + norm_w.unsqueeze(0))  # (seq, 1024)

    return full_ids, start, logits, attn_in, gdn_in, scale_vec

# Helper to compute exact per-head DLA onto target vectors V (T, 1024) at positions pos_idx
def head_dla(attn_in, gdn_in, scale_vec, pos_idx, target_u):
    # target_u: (T, 1024) unembedding vector(s)
    # Effective linear direction in pre-norm residual space: eff_u = target_u * scale_vec[pos_idx]
    eff_u = target_u * scale_vec[pos_idx]  # (T, 1024)
    attn_scores = {}
    for li in FULL_ATTN_LAYERS:
        W_o = model.model.layers[li].self_attn.o_proj.weight.detach().float()  # (1024, 2048)
        x = attn_in[li][pos_idx].view(-1, 8, 256)  # (T, 8, 256)
        W_h = W_o.view(1024, 8, 256)  # (1024, 8, 256)
        # Head h output: einsum('thk,dhk->thd', x, W_h), then dot with eff_u ('td')
        # Equivalently: proj = einsum('td,dhk->thk', eff_u, W_h); score = (x * proj).sum(-1).mean(0)
        proj = torch.einsum("td,dhk->thk", eff_u, W_h)
        sc = (x * proj).sum(dim=-1).mean(dim=0)  # (8,)
        for h in range(8):
            attn_scores[(li, h)] = sc[h].item()
    gdn_scores = {}
    for li in GDN_LAYERS:
        W_o = model.model.layers[li].linear_attn.out_proj.weight.detach().float()  # (1024, 2048)
        x = gdn_in[li][pos_idx].view(-1, 16, 128)
        W_h = W_o.view(1024, 16, 128)
        proj = torch.einsum("td,dhk->thk", eff_u, W_h)
        sc = (x * proj).sum(dim=-1).mean(dim=0)  # (16,)
        for h in range(16):
            gdn_scores[(li, h)] = sc[h].item()
    return attn_scores, gdn_scores

# Accumulate across traces
loop_attn = {}
norm_attn = {}
end_attn = {}
loop_gdn = {}
norm_gdn = {}
end_gdn = {}

def acc(dst, src):
    for k, v in src.items():
        dst[k] = dst.get(k, 0.0) + v

# 1) Loop traces: s09, s14, s15
for tid in ["s09", "s14", "s15"]:
    rec = [r for r in recs if r["id"] == tid][0]
    full_ids, start, logits, attn_in, gdn_in, scale_vec = probe_trace(rec)
    # Normal early tokens: t in [start+30, start+280]
    p_norm = torch.arange(start + 30, start + 280, device=P.device())
    toks_norm = torch.tensor(full_ids[start + 31:start + 281], device=P.device())
    a_n, g_n = head_dla(attn_in, gdn_in, scale_vec, p_norm, W_U[toks_norm])
    acc(norm_attn, a_n); acc(norm_gdn, g_n)

    # Looping late tokens: t in [start+900, start+1300]
    p_loop = torch.arange(start + 900, min(len(full_ids) - 1, start + 1300), device=P.device())
    toks_loop = torch.tensor(full_ids[start + 901:min(len(full_ids), start + 1301)], device=P.device())
    a_l, g_l = head_dla(attn_in, gdn_in, scale_vec, p_loop, W_U[toks_loop])
    acc(loop_attn, a_l); acc(loop_gdn, g_l)

# 2) Overthinking traces: s01, s03, s10 -> DLA on (</think> - top1) at top-30 closest-to-finish positions!
for tid in ["s01", "s03", "s10"]:
    rec = [r for r in recs if r["id"] == tid][0]
    full_ids, start, logits, attn_in, gdn_in, scale_vec = probe_trace(rec)
    gen_logits = logits[start - 1:-1]
    top1_val, top1_id = gen_logits.max(dim=-1)
    gap = top1_val - gen_logits[:, THINK_END_ID]
    # Top 30 positions after t=200 where </think> came closest
    gap[:200] = 1e9
    best_rel = torch.topk(-gap, 30).indices
    pos_abs = best_rel + (start - 1)
    # Target: u_end - u_top1 (negative means this head SUPPRESSES </think> relative to top1!)
    target = u_end.unsqueeze(0) - W_U[top1_id[best_rel]]
    a_e, g_e = head_dla(attn_in, gdn_in, scale_vec, pos_abs, target)
    acc(end_attn, a_e); acc(end_gdn, g_e)

# Normalize by 3
for d in (loop_attn, norm_attn, end_attn, loop_gdn, norm_gdn, end_gdn):
    for k in d:
        d[k] /= 3.0

print("\n=== FULL ATTENTION HEADS (48 total): Loop DLA vs Normal DLA vs (</think> - top1) DLA ===")
rows = []
for k in sorted(loop_attn.keys()):
    rows.append((loop_attn[k] - norm_attn[k], k, loop_attn[k], norm_attn[k], end_attn[k]))
rows.sort(reverse=True)
print("Top 15 Loop-Excess Full-Attention Heads (sorted by loop - normal):")
for diff, (li, h), lp, nm, ed in rows[:15]:
    print(f"  L{li:02d}.H{h}: loop={lp:+6.2f}  norm={nm:+6.2f}  excess={diff:+6.2f}  (</think>-top1)={ed:+6.2f}")

print("\nTop 10 </think>-Suppressing Full-Attention Heads (most negative </think>-top1):")
rows_e = sorted(rows, key=lambda x: x[4])
for diff, (li, h), lp, nm, ed in rows_e[:10]:
    print(f"  L{li:02d}.H{h}: (</think>-top1)={ed:+6.2f}  loop={lp:+6.2f}  norm={nm:+6.2f}  excess={diff:+6.2f}")

print("\n=== GATED DELTANET HEADS (288 total): Top 15 Loop-Excess Heads ===")
grows = []
for k in sorted(loop_gdn.keys()):
    grows.append((loop_gdn[k] - norm_gdn[k], k, loop_gdn[k], norm_gdn[k], end_gdn[k]))
grows.sort(reverse=True)
for diff, (li, h), lp, nm, ed in grows[:15]:
    print(f"  L{li:02d}.GDN{h:02d}: loop={lp:+6.2f}  norm={nm:+6.2f}  excess={diff:+6.2f}  (</think>-top1)={ed:+6.2f}")

print("\nTop 10 </think>-Suppressing GDN Heads:")
grows_e = sorted(grows, key=lambda x: x[4])
for diff, (li, h), lp, nm, ed in grows_e[:10]:
    print(f"  L{li:02d}.GDN{h:02d}: (</think>-top1)={ed:+6.2f}  loop={lp:+6.2f}  norm={nm:+6.2f}  excess={diff:+6.2f}")
