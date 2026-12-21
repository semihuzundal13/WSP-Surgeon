"""Inspect what s06, s12, s15, s17, s18, s20 are STILL doing under current weight_program.py!"""
import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
import torch

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS
import weight_program as wp

SUB_IDS = ["s06", "s12", "s15", "s17", "s18", "s20"]
SUB = [p for p in SYNTH_PROBLEMS if p["unique_id"] in SUB_IDS]

tok, model = P.load_model()
with torch.no_grad():
    wp.edit(model)

recs = P.generate(tok, model, SUB, max_new_tokens=1536, batch=6, log=lambda s: None)
for r in recs:
    print("=" * 70)
    print(f"{r['id']} L{r['level']} | tok={r['tokens']} | </think>x{r['text'].count('</think>')} | ok={r['correct']} pred={r['pred']!r} gold={r['gold']!r}")
    print("--- TAIL (500 chars) ---")
    print(r["text"][-500:])
