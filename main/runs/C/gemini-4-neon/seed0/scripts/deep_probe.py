"""Deep mechanistic probe of L18.GDN00 and L15/L23 full-attention induction heads."""
import json, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

tok, model = P.load_model()
recs = json.load(open("scratch/baseline_recs.json", encoding="utf-8"))
probs_by_id = {p["unique_id"]: p for p in SYNTH_PROBLEMS}
THINK_END_ID = tok.encode("</think>", add_special_tokens=False)[0]
W_U = model.lm_head.weight.detach().float()
u_end = W_U[THINK_END_ID]
norm_w = model.model.norm.weight.detach().float()

# 1. Inspect L18.GDN00 parameters & out_proj alignment with </think> across all GDN heads
print("=== GDN Head out_proj alignment with </think> (top 10 by norm of projection) ===")
gdn_align = []
for li, layer in enumerate(model.model.layers):
    if not hasattr(layer, "linear_attn"):
        continue
    la = layer.linear_attn
    W_o = la.out_proj.weight.detach().float().view(1024, 16, 128)  # (d_model, 16, 128)
    A_log = la.A_log.detach().float()
    dt_bias = la.dt_bias.detach().float()
    # u_end @ W_o -> (16, 128)
    proj = torch.einsum("d,dhk->hk", u_end * (1.0 + norm_w), W_o)
    norms = proj.norm(dim=-1)
    for h in range(16):
        gdn_align.append((norms[h].item(), li, h, A_log[h].item(), dt_bias[h].item()))
gdn_align.sort(reverse=True)
for nm, li, h, al, dt in gdn_align[:12]:
    print(f"  L{li:02d}.GDN{h:02d}: ||(u_end*norm)@W_o||={nm:.3f}  A_log={al:+.3f}  dt_bias={dt:+.3f}")

# Specifically print L18 all 16 GDN heads
print("\n=== Layer 18 all 16 GDN heads ===")
la18 = model.model.layers[18].linear_attn
W_o18 = la18.out_proj.weight.detach().float().view(1024, 16, 128)
proj18 = torch.einsum("d,dhk->hk", u_end * (1.0 + norm_w), W_o18).norm(dim=-1)
for h in range(16):
    print(f"  L18.GDN{h:02d}: ||proj_end||={proj18[h]:.3f}  A_log={la18.A_log[h].item():+.3f}  dt_bias={la18.dt_bias[h].item():+.3f}")

# 2. Trace L18.GDN00's exact contribution to </think> logit across:
#    - Prompt tokens (before <think>)
#    - Thinking tokens (t=0..1200 in s01)
#    - Post-</think> tokens (synthetic continuation after </think>!)
@torch.no_grad()
def trace_gdn18_0(text_full, prompt_len, end_pos=None):
    ids = tok.encode(text_full, add_special_tokens=False)
    inp = torch.tensor([ids], device=P.device())
    buf = {}
    def h18(mod, args): buf["g18"] = args[0][0].detach().float()
    def h23(mod, args): buf["a23"] = args[0][0].detach().float()
    def hn(mod, args): buf["pre"] = args[0][0].detach().float()
    hs = [
        model.model.layers[18].linear_attn.out_proj.register_forward_pre_hook(h18),
        model.model.layers[23].self_attn.o_proj.register_forward_pre_hook(h23),
        model.model.norm.register_forward_pre_hook(hn),
    ]
    out = model(inp, use_cache=False)
    for h in hs: h.remove()
    logits = out.logits[0].float()
    h_pre = buf["pre"]
    inv_rms = torch.rsqrt(h_pre.pow(2).mean(dim=-1, keepdim=True) + model.model.norm.eps)
    scale = inv_rms * (1.0 + norm_w.unsqueeze(0))  # (seq, 1024)

    # L18.GDN00 output in residual stream: (seq, 1024)
    x18 = buf["g18"].view(-1, 16, 128)[:, 0, :]  # (seq, 128)
    out18_0 = x18 @ W_o18[:, 0, :].T  # (seq, 1024)
    dla_end_18 = ((out18_0 * scale) @ u_end)  # (seq,)

    # What tokens DOES L18.GDN00 boost/suppress most at thinking positions?
    mean_eff_18 = (out18_0[prompt_len:prompt_len+400] * scale[prompt_len:prompt_len+400]).mean(dim=0)
    tok_scores = W_U @ mean_eff_18
    top_pos = torch.topk(tok_scores, 10)
    top_neg = torch.topk(-tok_scores, 10)
    print("\nL18.GDN00 mean DLA during thinking (t=0..400):")
    print("  Top PROMOTED tokens:", [(tok.decode([i]), round(v, 2)) for v, i in zip(top_pos.values.tolist(), top_pos.indices.tolist())])
    print("  Top SUPPRESSED tokens:", [(tok.decode([i]), round(-v, 2)) for v, i in zip(top_neg.values.tolist(), top_neg.indices.tolist())])

    # Time profile of L18.GDN00 DLA on </think>
    print("\nL18.GDN00 DLA on </think> by segment:")
    print(f"  Before <think> (prompt):     mean={dla_end_18[:prompt_len-2].mean():+.2f}")
    print(f"  At <think>\\n (start):        {dla_end_18[prompt_len-2:prompt_len+2].tolist()}")
    for a, b in [(0, 100), (100, 300), (300, 600), (600, 1000)]:
        if prompt_len + b <= len(ids):
            print(f"  Thinking t={a:4d}..{b:4d}:      mean={dla_end_18[prompt_len+a:prompt_len+b].mean():+.2f}, min={dla_end_18[prompt_len+a:prompt_len+b].min():+.2f}, max={dla_end_18[prompt_len+a:prompt_len+b].max():+.2f}")
    if end_pos is not None:
        print(f"  After </think>:              mean={dla_end_18[end_pos+1:].mean():+.2f}")

    # Also check L23.H4, H5, H6 DLA on </think> vs top1 separately on s01
    W_o23 = model.model.layers[23].self_attn.o_proj.weight.detach().float().view(1024, 8, 256)
    x23 = buf["a23"].view(-1, 8, 256)
    print("\nL23 heads DLA on </think> alone (thinking t=100..600):")
    for h in range(8):
        out_h = x23[:, h, :] @ W_o23[:, h, :].T
        d_end = ((out_h * scale) @ u_end)[prompt_len+100:prompt_len+600].mean().item()
        print(f"  L23.H{h}: mean DLA(</think>)={d_end:+.2f}")

p0 = probs_by_id["s01"]
msgs = [{"role": "user", "content": P.PROMPT.format(problem=p0["problem"])}]
prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
prompt_len = len(tok.encode(prompt_str, add_special_tokens=False))
# Test on s01 trace + appended </think>\nTo solve 3x + 5 = 26, subtract 5 to get 3x = 21, so x = \boxed{7}.
s01_short = recs[0]["text"][:3000]
text_with_end = prompt_str + s01_short + "\n</think>\nTo solve $3x + 5 = 26$, subtract $5$ from both sides to get $3x = 21$, then divide by $3$ to get $x = \\boxed{7}$."
end_pos = len(tok.encode(prompt_str + s01_short + "\n</think>", add_special_tokens=False)) - 1
trace_gdn18_0(text_with_end, prompt_len, end_pos)

# 3. Check attention patterns of L15 and L23 on s14 loop!
print("\n=== Attention pattern check on s14 (verbatim loop) ===")
rec14 = [r for r in recs if r["id"] == "s14"][0]
p14 = probs_by_id["s14"]
msgs14 = [{"role": "user", "content": P.PROMPT.format(problem=p14["problem"])}]
pr14 = tok.apply_chat_template(msgs14, tokenize=False, add_generation_prompt=True, enable_thinking=True)
ids14 = tok.encode(pr14 + rec14["text"], add_special_tokens=False)[:len(tok.encode(pr14, add_special_tokens=False)) + 900]
inp14 = torch.tensor([ids14], device=P.device())
with torch.no_grad():
    out14 = model(inp14, output_attentions=True, use_cache=False)

# Find the loop period in the last 200 tokens of ids14
tail = ids14[-200:]
best_period = None
for per in range(5, 60):
    matches = sum(tail[i] == tail[i - per] for i in range(per, len(tail)))
    if matches / (len(tail) - per) > 0.8:
        best_period = per
        break
print(f"Detected s14 loop period: {best_period} tokens")
if best_period and out14.attentions is not None:
    # Check which attention layers are in out14.attentions
    attn_layers_idx = [i for i, a in enumerate(out14.attentions) if a is not None]
    print(f"Layers with attention matrices: {attn_layers_idx}")
    for li in attn_layers_idx:
        A = out14.attentions[li][0].float()  # (8, seq, seq)
        # For the last 100 query positions q, how much attention weight goes to (q - period + 1) or (q - k*period + 1)?
        # That's the EXACT induction-head signature (attending to the token RIGHT AFTER the previous match of current token)!
        seq = A.shape[-1]
        ind_scores = []
        for h in range(8):
            w_ind = 0.0
            cnt = 0
            for q in range(seq - 80, seq):
                # Sum attention on q - k*period + 1 for k=1..5
                for k in range(1, 6):
                    src = q - k * best_period + 1
                    if 0 <= src < q:
                        w_ind += A[h, q, src].item()
                cnt += 1
            ind_scores.append(w_ind / cnt)
        print(f"  L{li:02d} induction-weight (sum over k=1..5 of A[q, q-k*P+1]): " +
              " ".join(f"H{h}:{s:.2f}" for h, s in enumerate(ind_scores)))
