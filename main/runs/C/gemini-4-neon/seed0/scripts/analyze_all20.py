"""Analyze all 20 saved baseline traces: when do they solve vs loop, and what is the </think> logit profile?"""
import json, os, re, sys
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

recs = json.load(open("scratch/baseline_recs.json", encoding="utf-8"))
probs_by_id = {p["unique_id"]: p for p in SYNTH_PROBLEMS}

print("=== 1. Textual diagnosis of all 20 baseline traces ===")
for r in recs:
    t = r["text"]
    gold = r["gold"]
    # Check if gold answer appears as a standalone number in first 1500 chars or anywhere
    m_first = re.search(rf"(?<!\d){re.escape(gold)}(?!\d)", t)
    first_pos = m_first.start() if m_first else -1
    # Check verbatim repetition in last 600 chars
    tail = t[-600:]
    # Count repeated 40-char substrings
    chunks = [tail[i:i+40] for i in range(0, len(tail)-40, 20)]
    uniq_ratio = len(set(chunks)) / max(1, len(chunks))
    # Count "Wait" / "check" / "Let's"
    n_wait = len(re.findall(r"\bWait\b", t))
    n_check = len(re.findall(r"\bcheck\b|\bverify\b|\brecheck\b", t, re.I))
    mode = "VERBATIM_LOOP" if uniq_ratio < 0.65 else ("OVERTHINK" if n_wait >= 3 or n_check >= 3 else "RAMBLE")
    print(f"  {r['id']} L{r['level']} gold={gold:>3s} | first_gold_char={first_pos:5d} | uniq={uniq_ratio:.2f} | Wait={n_wait:2d} check={n_check:2d} | {mode}")

# Now do fast forward pass on 8 diverse traces to check </think> logit & ratio top1/end at t=0 vs t>150
tok, model = P.load_model()
THINK_END_ID = tok.encode("</think>", add_special_tokens=False)[0]
print(f"\n=== 2. </think> logit profile (t=0 vs best t>=150) ===")
for tid in ["s01", "s03", "s06", "s09", "s11", "s14", "s15", "s18"]:
    r = [x for x in recs if x["id"] == tid][0]
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))
    ids = tok.encode(pr + r["text"], add_special_tokens=False)[:pr_len + 1500]
    inp = torch.tensor([ids], device=P.device())
    with torch.no_grad():
        logits = model(inp, use_cache=False).logits[0, pr_len-1:-1].float()
    top1_v, top1_i = logits.max(dim=-1)
    end_v = logits[:, THINK_END_ID]
    ratio = top1_v / (end_v.clamp(min=0.1))
    r0 = ratio[0].item()
    # Best (smallest) ratio for t in [150, len)
    best_t = 150 + ratio[150:].argmin().item()
    best_r = ratio[best_t].item()
    # Also best ratio for t in [1, 150)
    early_t = 1 + ratio[1:150].argmin().item()
    early_r = ratio[early_t].item()
    print(f"  {tid}: t=0 (end={end_v[0]:5.2f}, top1={top1_v[0]:5.2f}, ratio={r0:.3f}) | "
          f"early_min(t={early_t:3d}, ratio={early_r:.3f}) | "
          f"late_min(t={best_t:4d}, end={end_v[best_t]:5.2f}, top1={top1_v[best_t]:5.2f}, ratio={best_r:.3f})")
