"""Fast forward-pass mechanistic probe on baseline traces (no generation, ~20s)."""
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
WAIT_IDS = [tok.encode(s, add_special_tokens=False)[0] for s in ["Wait", " Wait", "Actually", "Let", "\n\n"]]
print(f"THINK_END_ID = {THINK_END_ID}")

# Unembedding vector for </think>
W_U = model.lm_head.weight.detach().float()  # (vocab, d_model)
u_end = W_U[THINK_END_ID]  # (d_model,)
u_end_norm = u_end / u_end.norm()

# Inspect cosine similarity of </think> unembedding with other tokens
sims = (W_U @ u_end_norm) / (W_U.norm(dim=1) + 1e-8)
top_sim_vals, top_sim_ids = torch.topk(sims, 15)
print("\nTokens most similar to </think> in lm_head:")
for v, tid in zip(top_sim_vals.tolist(), top_sim_ids.tolist()):
    print(f"  {tid:6d} {tok.decode([tid])!r:20s} cos={v:.3f}")

# Check MLP down_proj neurons across all layers aligned with </think>
print("\nTop MLP neurons (down_proj) aligned (+ and -) with </think> unembedding:")
mlp_pos, mlp_neg = [], []
for li, layer in enumerate(model.model.layers):
    W_down = layer.mlp.down_proj.weight.detach().float()  # (d_model, d_mlp)
    dots = u_end @ W_down  # (d_mlp,)
    top_p = torch.topk(dots, 3)
    top_n = torch.topk(-dots, 3)
    for v, idx in zip(top_p.values.tolist(), top_p.indices.tolist()):
        mlp_pos.append((v, li, idx))
    for v, idx in zip(top_n.values.tolist(), top_n.indices.tolist()):
        mlp_neg.append((-v, li, idx))
mlp_pos.sort(reverse=True)
mlp_neg.sort()
print("  Most positive (promote </think>):")
for v, li, idx in mlp_pos[:12]:
    print(f"    L{li:02d} mlp.{idx:4d} dot={v:+.3f}")
print("  Most negative (suppress </think>):")
for v, li, idx in mlp_neg[:12]:
    print(f"    L{li:02d} mlp.{idx:4d} dot={v:+.3f}")

# Now run forward pass on s01 (overthinking), s03 (overthinking), s09 (cyclic loop), s14 (tight loop)
target_ids = ["s01", "s03", "s09", "s14"]

@torch.no_grad()
def analyze_trace(rec):
    p = probs_by_id[rec["id"]]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    full_str = prompt_str + rec["text"]
    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    full_ids = tok.encode(full_str, add_special_tokens=False)
    # Limit to first 1600 tokens for speed/memory
    full_ids = full_ids[:min(len(full_ids), len(prompt_ids) + 1400)]
    inp = torch.tensor([full_ids], device=P.device())
    start = len(prompt_ids)

    # Hook residual stream after each layer's attn and mlp
    layer_attn_out = {}
    layer_mlp_out = {}
    hooks = []
    for li, layer in enumerate(model.model.layers):
        attn_mod = layer.self_attn if hasattr(layer, "self_attn") else layer.linear_attn
        def make_hook(store, idx):
            def h(mod, inp, out):
                t = out[0] if isinstance(out, tuple) else out
                store[idx] = t[0].detach().float()  # (seq, d_model)
            return h
        hooks.append(attn_mod.register_forward_hook(make_hook(layer_attn_out, li)))
        hooks.append(layer.mlp.register_forward_hook(make_hook(layer_mlp_out, li)))

    out = model(inp, use_cache=False)
    for h in hooks:
        h.remove()

    logits = out.logits[0].float()  # (seq, vocab)
    gen_logits = logits[start - 1:-1]  # predicts token at [start:]
    gen_ids = full_ids[start:]

    top1_val, top1_id = gen_logits.max(dim=-1)
    end_logit = gen_logits[:, THINK_END_ID]
    gap = top1_val - end_logit  # positive means </think> lost by `gap`

    # Find positions where </think> came closest to winning
    best_pos = torch.topk(-gap, 10).indices.tolist()
    print(f"\n================ {rec['id']} (gen_len={len(gen_ids)}) ================")
    print(f"  </think> logit stats: min={end_logit.min():.2f}, median={end_logit.median():.2f}, max={end_logit.max():.2f}")
    print(f"  gap (top1 - </think>) stats: min={gap.min():.2f}, p10={gap.quantile(0.1):.2f}, median={gap.median():.2f}")
    print("  Closest positions to emitting </think>:")
    for pos in best_pos[:6]:
        ctx = tok.decode(gen_ids[max(0, pos-12):pos+1]).replace("\n", "\\n")
        nxt = tok.decode([top1_id[pos].item()]).replace("\n", "\\n")
        print(f"    t={pos:4d} gap={gap[pos]:5.2f} (end={end_logit[pos]:5.2f}, top1={top1_val[pos]:5.2f} {nxt!r}) | ctx=...{ctx[-60:]!r}")

    # Direct logit attribution at the closest-to-finish positions AND at late positions (t > 600)
    # Approximate final RMSNorm scale at those positions
    # Let's compute exact final rmsnorm scale from last hidden state? Even simpler: check layer contributions projected onto u_end!
    # Better: compute actual RMSNorm denominator using model.model.norm
    norm_w = model.model.norm.weight.detach().float()
    # We can get approximate DLA of each layer's attn and mlp on u_end * norm_w
    u_eff = u_end * (1.0 + norm_w)  # Qwen3.5 RMSNorm uses (1 + weight)! Let's verify later.

    # Average projection onto u_end across late tokens (t >= 500)
    late_slice = slice(start + 500, len(full_ids))
    if len(full_ids) > start + 600:
        print("  Layer-wise mean dot(output, u_end) on late tokens (t>=500):")
        attn_dots, mlp_dots = [], []
        for li in range(len(model.model.layers)):
            ad = (layer_attn_out[li][late_slice] @ u_end).mean().item()
            md = (layer_mlp_out[li][late_slice] @ u_end).mean().item()
            attn_dots.append((li, ad))
            mlp_dots.append((li, md))
        # Print top negative and positive layers
        all_c = [(ad, f"L{li:02d}.{'attn' if li%4==3 else 'gdn '}") for li, ad in attn_dots] + \
                [(md, f"L{li:02d}.mlp ") for li, md in mlp_dots]
        all_c.sort()
        print("    Most NEGATIVE (suppress </think>):", ", ".join(f"{n}:{v:+.1f}" for v, n in all_c[:8]))
        print("    Most POSITIVE (promote </think>): ", ", ".join(f"{n}:{v:+.1f}" for v, n in all_c[-8:][::-1]))

    # Also check: in s14/s09, at repeated tokens (late), which layers push the repeated token logit up most?
    if rec["id"] in ("s09", "s14"):
        # Compute DLA on the actual next token logit at t in [800, 1200]
        t0, t1 = start + 800, min(len(full_ids) - 1, start + 1100)
        if t1 > t0 + 20:
            next_toks = torch.tensor(full_ids[t0+1:t1+1], device=P.device())
            U_next = W_U[next_toks]  # (T, d_model)
            # Compare against mean U_next? Just raw dot(out, U_next)
            scores = []
            for li in range(len(model.model.layers)):
                a_s = (layer_attn_out[li][t0:t1] * U_next).sum(dim=-1).mean().item()
                m_s = (layer_mlp_out[li][t0:t1] * U_next).sum(dim=-1).mean().item()
                scores.append((a_s, f"L{li:02d}.{'attn' if li%4==3 else 'gdn '}"))
                scores.append((m_s, f"L{li:02d}.mlp "))
            scores.sort(reverse=True)
            print("  Top layers driving the REPEATED token logit (t=800..1100):")
            print("    ", ", ".join(f"{n}:{v:+.1f}" for v, n in scores[:10]))

for tid in target_ids:
    rec = [r for r in recs if r["id"] == tid][0]
    analyze_trace(rec)
