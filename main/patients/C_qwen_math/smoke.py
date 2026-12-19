"""Quick check that patient C runs on this laptop, and how fast.

    cd main
    python patients/C_qwen_math/smoke.py               # 4 dev problems, 2048 new tokens
    python patients/C_qwen_math/smoke.py --n 8 --max-new 4096 --batch 4

Prints speed, GPU memory and the end of each answer, so we can see whether it loops.
"""
import argparse
import time

import torch

import patient as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()

    t0 = time.time()
    tok, model = P.load_model()
    print(f"loaded {P.MODEL_ID} in {time.time() - t0:.0f}s | weights: {sum(p.numel() for p in model.parameters()):,}"
          f" | class: {type(model).__name__}")
    probs = P.load_splits()["dev"][:a.n]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    recs = P.generate(tok, model, probs, max_new_tokens=a.max_new, batch=a.batch)
    dt = time.time() - t0
    toks = sum(r["tokens"] for r in recs)
    print(f"\n{toks} tokens in {dt:.0f}s -> {toks / dt:.1f} tokens/s total")
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    for r in recs:
        tail = r["text"][-300:].replace("\n", " ")
        print(f"\n[{r['id']}] level {r['level']} | tokens {r['tokens']} | hit limit {r['hit_limit']} | "
              f"pred {r['pred']!r} | gold {r['gold']!r} | correct {r['correct']}\n  ...{tail}")
    print("\n" + P.format_report(P.report(recs), "smoke"))


if __name__ == "__main__":
    main()
