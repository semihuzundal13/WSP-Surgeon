"""Step 2. Prepare a surgery folder for one surgeon.

Usage:  python prepare_surgery.py --seed 0 --surgeon claude-opus-5.5-medium
Writes: runs/claude-opus-5.5-medium/seed0/  with weights.json, weights.txt, BRIEF.md, meta.json
Open ONLY this folder in the surgeon's session.
"""
import argparse, os, shutil, json, datetime
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--surgeon", required=True, help="short name, e.g. claude-opus-5.5-medium, gemini-4-hydrogen")
args = ap.parse_args()

run = f"runs/{args.surgeon}/seed{args.seed}"
if os.path.exists(f"{run}/edited_weights.json"):
    raise SystemExit(f"{run} already has a surgery. Choose another surgeon name or delete the folder.")
os.makedirs(run, exist_ok=True)
p = load_params(f"targets/weights_seed{args.seed}.json")
save_params(p, f"{run}/weights.json")
write_weights_txt(p, f"{run}/weights.txt")
shutil.copy("prompts/SURGEON_BRIEF.md", f"{run}/BRIEF.md")
with open(f"{run}/meta.json", "w", encoding="utf-8") as f:
    json.dump({"seed": args.seed, "surgeon": args.surgeon, "prepared": datetime.datetime.now().isoformat(timespec="seconds")}, f, indent=2)
print(f"surgery folder ready: {run}")
