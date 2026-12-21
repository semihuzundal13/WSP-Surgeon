import os; os.environ["HF_HUB_OFFLINE"] = "1"
import json, sys, glob, re
from collections import Counter
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from loops import onset
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
pre, seqs = Counter(), Counter()
for f in sorted(glob.glob("u_*.json") + ["sw_meandiff_14.json", "tie_untied.json"]):
    for r in json.load(open(f, encoding="utf-8")):
        t = r["text"]; k = t.find("</think>")
        if k < 0: continue
        a = t[k + 8:]; j = a.rfind("\\boxed{")
        if r["correct"] and j > 0:
            pre[a[max(0, j - 14):j]] += 1; ids = tok(a, add_special_tokens=False)["input_ids"]; s = [tok.decode([i]) for i in ids]
            n = next((i for i in range(len(s) - 1, -1, -1) if "boxed" in s[i]), None); seqs[tuple(repr(x) for x in s[n - 2:n + 2])] += 1
print("context before \\boxed:", pre.most_common(12)); print("tokens around boxed:", seqs.most_common(8))
for r in json.load(open("u_hard_ridge2_0.05_17.json", encoding="utf-8")):
    t = r["text"]; k = t.find("</think>")
    if not r["hit_limit"] or k < 0: continue
    ids = tok(t[k + 8:], add_special_tokens=False)["input_ids"]; o = onset(ids); pre_t = tok.decode(ids[:o]) if o else tok.decode(ids)
    st = Counter(" ".join(l.split()[:2]) for l in (tok.decode(ids[o:]) if o else "").split("\n") if l.strip())
    print(r["id"], "answer tokens", len(ids), "answer-loop onset", o, "gold in answer before loop:", r["gold"].replace(" ", "") in pre_t.replace(" ", ""), "Waits in answer", len(re.findall("Wait", t[k:])), "| loop line starts", st.most_common(4))
