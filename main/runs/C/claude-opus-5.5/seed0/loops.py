"""Text-only loop statistics: loops.py <records.json> (CPU). Onset = first token from which the tail is mostly already-seen 12-grams."""
import os; os.environ["HF_HUB_OFFLINE"] = "1"
import sys, json, re
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from collections import Counter

def onset(ids, n=12):
    """First index i such that >=80% of the n-grams starting in ids[i:] have been seen earlier; None if no long tail."""
    seen, rep = set(), []
    for i in range(len(ids) - n + 1):
        g = tuple(ids[i:i + n]); rep.append(g in seen); seen.add(g)
    tot, best = 0, None
    for i in range(len(rep) - 1, -1, -1):
        tot += rep[i]
        if len(rep) - i >= 200 and rep[i] and tot / (len(rep) - i) >= 0.8: best = i
    return best

if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    R = json.load(open(sys.argv[1], encoding="utf-8"))
    starts_l, starts_n = Counter(), Counter()
    for r in R:
        ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        o = onset(ids)
        nw = len(re.findall(r"\bWait\b", r["text"]))
        gold_seen = r["gold"].replace(" ", "") in r["text"].replace(" ", "")
        print(r["id"], "ok" if r["correct"] else "--", "LIMIT" if r["hit_limit"] else "     ", "tok", r["tokens"],
              "onset", o, "Wait", nw, "think_closed", "</think>" in r["text"], "gold_in_text", gold_seen)
        pre = tok.decode(ids[:o]) if o else r["text"]
        for c, t in ((starts_n, pre), (starts_l, tok.decode(ids[o:]) if o else "")):
            c.update(" ".join(l.split()[:2]) for l in t.split("\n") if l.strip())
    print("\nline starts, before loop:", starts_n.most_common(25))
    print("line starts, in loop:", starts_l.most_common(25))
    for r in [r for r in R if r["hit_limit"]][:6]:
        ids = tok(r["text"], add_special_tokens=False)["input_ids"]; o = onset(ids) or len(ids) - 400
        print("\n=====", r["id"], "gold", r["gold"], "onset", o, "\n", tok.decode(ids[max(0, o - 250):o]), "\n  <<<ONSET>>>\n", tok.decode(ids[o:o + 250]))
