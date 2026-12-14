"""Step 3 (API surgeons). Send the brief + weights to a Gemini / Gemma model and save its surgery.

Setup (once):   pip install google-genai
                set your key:  PowerShell ->  $env:GEMINI_API_KEY="your-key"
List models:    python api_surgeon.py --list
Run surgery:    python api_surgeon.py --run runs/gemini-4-hydrogen/seed0 --model <model-id>

API surgeons cannot run code during the surgery (single shot): they reason from the weights only.
The returned weight_program.py is shown to you before it is executed.
"""
import argparse, os, re, sys, json, subprocess, datetime

ap = argparse.ArgumentParser()
ap.add_argument("--run")
ap.add_argument("--model")
ap.add_argument("--list", action="store_true")
ap.add_argument("--yes", action="store_true", help="run the returned program without asking")
ap.add_argument("--timeout", type=int, default=600, help="seconds to wait for one answer (default 600)")
ap.add_argument("--retries", type=int, default=2, help="tries before giving up (default 2)")
args = ap.parse_args()

import threading, time
from google import genai
from google.genai import types
client = genai.Client(http_options=types.HttpOptions(timeout=args.timeout * 1000))  # reads GEMINI_API_KEY

if args.list:
    for m in client.models.list():
        print(m.name)
    sys.exit()

if not (args.run and args.model):
    sys.exit("need --run and --model (or --list)")

run = args.run
brief = open(f"{run}/BRIEF.md", encoding="utf-8").read()
weights = open(f"{run}/weights.txt", encoding="utf-8").read()
prompt = f"""{brief}

## Session note
In this session you cannot run code or tools. Reason directly from the weights below.
Write a numpy program `weight_program.py` that reads weights.json and writes edited_weights.json.

Return EXACTLY two blocks and nothing else outside them:

<<<weight_program.py
(python code)
>>>
<<<EXPLANATION.md
(your explanation in the required format, starting with the UNITS: line)
>>>

## weights.txt
{weights}
"""
def ask():
    done = threading.Event()
    t0 = time.time()
    def ticker():
        while not done.wait(30):
            print(f"  ... still waiting ({int(time.time()-t0)} s)", flush=True)
    threading.Thread(target=ticker, daemon=True).start()
    try:
        return client.models.generate_content(model=args.model, contents=prompt)
    finally:
        done.set()
        print(f"  answer after {int(time.time()-t0)} s")

print(f"sending ~{len(prompt)//4} tokens to {args.model} (timeout {args.timeout} s) ...")
resp = None
for attempt in range(1, args.retries + 1):
    try:
        resp = ask()
        break
    except Exception as e:
        print(f"  attempt {attempt} failed: {type(e).__name__}: {str(e)[:200]}")
        if attempt < args.retries:
            print("  retrying in 20 s ...")
            time.sleep(20)
if resp is None:
    sys.exit("no answer from the model. Try again later or with another model.")
text = resp.text or ""
open(f"{run}/response_raw.txt", "w", encoding="utf-8").write(text)

blocks = dict(re.findall(r"<<<([\w.]+)\s*\n(.*?)\n>>>", text, flags=re.S))
missing = [k for k in ("weight_program.py", "EXPLANATION.md") if k not in blocks]
if missing:
    sys.exit(f"could not find {missing} in the answer; see {run}/response_raw.txt")
prog = re.sub(r"^```\w*\n|\n```\s*$", "", blocks["weight_program.py"].strip())
open(f"{run}/weight_program.py", "w", encoding="utf-8").write(prog + "\n")
open(f"{run}/EXPLANATION.md", "w", encoding="utf-8").write(blocks["EXPLANATION.md"].strip() + "\n")

meta = json.load(open(f"{run}/meta.json", encoding="utf-8"))
meta.update({"model_id": args.model, "mode": "api, single shot, no tools", "surgery_time": datetime.datetime.now().isoformat(timespec="seconds")})
json.dump(meta, open(f"{run}/meta.json", "w", encoding="utf-8"), indent=2)

print("\n----- weight_program.py -----\n" + prog + "\n-----------------------------")
if not args.yes and input("Run this program now? [y/N] ").strip().lower() != "y":
    sys.exit(f"saved. run it yourself:  cd {run} ; python weight_program.py")
r = subprocess.run([sys.executable, "weight_program.py"], cwd=run)
print("edited_weights.json written" if os.path.exists(f"{run}/edited_weights.json") else "program did not write edited_weights.json")
