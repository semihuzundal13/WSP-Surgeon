"""Measure exact induction/copying attention weights for all 48 full-attention heads on s14 and s09."""
import json, os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
import torch

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

tok, model = P.load_model()
model.set_attn_implementation("eager")
recs = json.load(open("scratch/baseline_recs.json", encoding="utf-8"))
probs_by_id = {p["unique_id"]: p for p in SYNTH_PROBLEMS}

for tid, max_gen in [("s14", 900), ("s09", 1100)]:
    rec = [r for r in recs if r["id"] == tid][0]
    p = probs_by_id[tid]
    msgs = [{"role": "user", "content": P.PROMPT.format(problem=p["problem"])}]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pr_len = len(tok.encode(pr, add_special_tokens=False))
    ids = tok.encode(pr + rec["text"], add_special_tokens=False)[:pr_len + max_gen]
    inp = torch.tensor([ids], device=P.device())

    # Detect loop period in last 250 tokens
    tail = ids[-250:]
    best_per, best_match = None, 0.0
    for per in range(5, 120):
        m = sum(tail[i] == tail[i - per] for i in range(per, len(tail))) / (len(tail) - per)
        if m > best_match:
            best_match, best_per = m, per
    print(f"\n=== {tid}: detected period={best_per} (match={best_match:.2f}) ===")

    with torch.no_grad():
        out = model(inp, output_attentions=True, use_cache=False)

    for li, A in enumerate(out.attentions):
        if A is None:
            continue
        A = A[0].float()  # (8, seq, seq)
        seq = A.shape[-1]
        # 1) Induction score: attention from q to q - k*P + 1 (exact next-token copy from earlier cycle!)
        # 2) Self-match score: attention from q to q - k*P (same token in earlier cycle)
        ind_scores = []
        for h in range(8):
            w_ind = 0.0
            for q in range(seq - 100, seq):
                for k in range(1, 6):
                    src = q - k * best_per + 1
                    if 0 <= src < q:
                        w_ind += A[h, q, src].item()
            ind_scores.append(w_ind / 100.0)
        print(f"  L{li:02d} induction: " + " ".join(f"H{h}:{s:.2f}" for h, s in enumerate(ind_scores)))
