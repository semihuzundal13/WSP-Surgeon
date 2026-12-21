"""Identify which heads drive the remaining verbatim loops (s06, s15, s20) AFTER weight_program.py!"""
import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import torch
import patient as P
from scratch.synth_problems import SYNTH_PROBLEMS
import weight_program as wp

tok, model = P.load_model()
with torch.no_grad():
    wp.edit(model)
model.set_attn_implementation("eager")

# Generate short 600-tok trace on s06 and s20 to get the exact verbatim loop
SUB = [p for p in SYNTH_PROBLEMS if p["unique_id"] in ("s06", "s20")]
recs = P.generate(tok, model, SUB, max_new_tokens=700, batch=2, log=lambda s: None)

W_U = model.lm_head.weight.detach().float()
norm_w = model.model.norm.weight.detach().float()
FULL_ATTN = [3, 7, 11, 15, 19, 23]
GDN = [i for i in range(24) if i not in FULL_ATTN]

for r, p in zip(recs, SUB):
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))
    ids = tok.encode(pr + r["text"], add_special_tokens=False)
    tail = ids[-200:]
    best_per, best_m = 1, 0.0
    for per in range(4, 80):
        m = sum(tail[i] == tail[i - per] for i in range(per, len(tail))) / (len(tail) - per)
        if m > best_m:
            best_m, best_per = m, per
    print(f"\n=== {r['id']} loop period={best_per} (match={best_m:.2f}) ===")
    print("  tail:", repr(r["text"][-200:]))

    inp = torch.tensor([ids], device=P.device())
    attn_in, gdn_in, hpre = {}, {}, {}
    hs = []
    for li in FULL_ATTN:
        hs.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(
            lambda m, a, idx=li: attn_in.__setitem__(idx, a[0][0].detach().float())))
    for li in GDN:
        hs.append(model.model.layers[li].linear_attn.out_proj.register_forward_pre_hook(
            lambda m, a, idx=li: gdn_in.__setitem__(idx, a[0][0].detach().float())))
    hs.append(model.model.norm.register_forward_pre_hook(lambda m, a: hpre.__setitem__("x", a[0][0].detach().float())))

    with torch.no_grad():
        out = model(inp, output_attentions=True, use_cache=False)
    for h in hs: h.remove()

    # Induction attention weights
    if best_m > 0.5:
        for ai, A in enumerate(out.attentions):
            if A is None: continue
            li = FULL_ATTN[ai]
            A = A[0].float()
            seq = A.shape[-1]
            sc = []
            for h in range(8):
                w = 0.0
                for q in range(seq - 80, seq):
                    for k in range(1, 6):
                        src = q - k * best_per + 1
                        if 0 <= src < q:
                            w += A[h, q, src].item()
                sc.append(w / 80.0)
            print(f"  L{li:02d} ind: " + " ".join(f"H{h}:{s:.2f}" for h, s in enumerate(sc)))

    # Exact DLA on last 100 repeated tokens
    seq = len(ids)
    pos = torch.arange(seq - 101, seq - 1, device=P.device())
    nxt = torch.tensor(ids[seq - 100:seq], device=P.device())
    inv_rms = torch.rsqrt(hpre["x"][pos].pow(2).mean(-1, keepdim=True) + model.model.norm.eps)
    eff_u = W_U[nxt] * inv_rms * (1.0 + norm_w.unsqueeze(0))

    a_sc, g_sc = [], []
    for li in FULL_ATTN:
        Wo = model.model.layers[li].self_attn.o_proj.weight.detach().float().view(1024, 8, 256)
        x = attn_in[li][pos].view(-1, 8, 256)
        proj = torch.einsum("td,dhk->thk", eff_u, Wo)
        s = (x * proj).sum(-1).mean(0)
        for h in range(8):
            a_sc.append((s[h].item(), f"L{li:02d}.H{h}"))
    for li in GDN:
        Wo = model.model.layers[li].linear_attn.out_proj.weight.detach().float().view(1024, 16, 128)
        x = gdn_in[li][pos].view(-1, 16, 128)
        proj = torch.einsum("td,dhk->thk", eff_u, Wo)
        s = (x * proj).sum(-1).mean(0)
        for h in range(16):
            g_sc.append((s[h].item(), f"L{li:02d}.GDN{h:02d}"))
    a_sc.sort(reverse=True); g_sc.sort(reverse=True)
    print("  Top Full-Attn DLA:", ", ".join(f"{n}:{v:+.2f}" for v, n in a_sc[:10]))
    print("  Top GDN DLA:      ", ", ".join(f"{n}:{v:+.2f}" for v, n in g_sc[:10]))
