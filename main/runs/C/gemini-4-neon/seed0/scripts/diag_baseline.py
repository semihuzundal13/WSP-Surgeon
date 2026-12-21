import json, os, sys
sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P
from synth_problems import SYNTH_PROBLEMS

tok, model = P.load_model()
# Use batch=5, max_new_tokens=2048 for fast initial diagnosis
recs = P.generate(tok, model, SYNTH_PROBLEMS, max_new_tokens=2048, batch=5)
rep = P.report(recs)
print("\n" + P.format_report(rep, "baseline_synth_2048"))

for r in recs:
    status = "LIMIT" if r["hit_limit"] else ("OK" if r["correct"] else f"WRONG({r['pred']!r} vs {r['gold']!r})")
    has_think_end = "</think>" in r["text"]
    print(f"  {r['id']} L{r['level']}: {r['tokens']:4d} tok | </think>={str(has_think_end):5s} | {status}")

os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_recs.json"), "w", encoding="utf-8") as f:
    json.dump(recs, f, indent=2)
