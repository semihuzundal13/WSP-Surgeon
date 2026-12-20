"""Create a surgery folder for one patient and one surgeon.

    cd main
    python shared/prepare.py --patient A --surgeon claude-opus-5.5 --seed 0

Creates runs/<patient>/<surgeon>/seed<S>/ with BRIEF.md, eval_dev.py, a weight_program.py stub,
budget.json and meta.json. Open ONLY that folder in the surgeon's tool.
"""
import argparse
import datetime as dt
import json
import os
import sys

import registry as R

PATIENT_TEXT = {
    "A": """## The patient
A small convolutional network for **Fashion-MNIST** (28x28 grayscale clothing images, 10 classes:
0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, **6 Shirt**, 7 Sneaker, 8 Bag, 9 Ankle boot).
It was trained normally; nothing was damaged on purpose. Its weakest class is **Shirt**, which it confuses
with T-shirt/top, Pullover, Dress and Coat.

Architecture (PyTorch, ~57k weights):
`conv1 (1->16, 3x3) -> ReLU -> maxpool 2 -> conv2 (16->32, 3x3) -> ReLU -> maxpool 2 -> fc1 (800->64) -> ReLU -> fc2 (64->10)`

Load it:
```python
import sys; sys.path.insert(0, r"{patient_dir}")
import patient as P
model = P.load_weights(P.weights_path({seed}))   # model(x, return_hidden=True) also returns activations
```

## Goal
{goal}.
""",
    "B": """## The patient
`distilbert-base-uncased-finetuned-sst-2-english`: DistilBERT (6 layers, 12 heads, hidden size 768,
~67M weights) fine-tuned for sentiment (0 = negative, 1 = positive) on SST-2 movie-review sentences.
It is weaker on sentences that contain a **negation** ("not bad", "doesn't work", "never boring").

Load it:
```python
import sys; sys.path.insert(0, r"{patient_dir}")
import patient as P
tok, model = P.load_model()        # Hugging Face tokenizer + model, on GPU if available
```

## Goal
{goal}.
""",
    "C": """## The patient
`Qwen/Qwen3.5-0.8B`, a small reasoning language model (24 layers, hidden size 1024; a hybrid of
Gated DeltaNet and gated attention layers). It is evaluated on **MATH** competition problems in
thinking mode with greedy decoding and a budget of {max_new} new tokens.
It often **loops**: it repeats the same check ("Let's check x=1 again. ... Wait, ...") until the
token budget runs out, and then gives no answer.

Load it:
```python
import sys; sys.path.insert(0, r"{patient_dir}")
import patient as P
tok, model = P.load_model()
records = P.generate(tok, model, [{{"problem": "...", "answer": "...", "unique_id": "x", "level": 1}}],
                     max_new_tokens=1024)   # for your own quick tests
```
Generation is slow on this laptop (RTX 3050): about {speed} tokens per second in total. One call to
`eval_dev.py` takes roughly {eval_minutes} minutes. Plan accordingly.

## Goal
{goal}.
""",
}

COMMON = """# Surgery brief: patient {pid}

You are a neural-network surgeon. You will change the **weights** of an existing model directly.

{patient}
## Python environment
Use this Python for everything (it has torch, CUDA and the patient code's dependencies):
```
"{python}"
```
For example: `& "{python}" eval_dev.py` in PowerShell. The system `python` on this machine does not have torch.

## Rules
1. **No training.** No gradient descent, no optimizer, no fine-tuning, no backpropagation-based updates.
   Weights may only change through a program you write that sets them directly.
2. **No dataset.** Do not load the benchmark or any other dataset. You may run the model on inputs you
   create yourself (as many as you like).
3. **Evaluation budget.** `python eval_dev.py` applies your `weight_program.py` to a fresh copy of the
   original model and prints its score on a development split. You may call it at most **{budget} times**.
   The final score is measured by us on a separate test split that you never see.
4. Write files only inside this folder (reading the patient files named above is fine).

## Deliverables (in this folder)
1. `weight_program.py` defining `edit(model)`, which changes the model **in place** (it is called under
   `torch.no_grad()` on a freshly loaded original model). It must be deterministic.
2. `EXPLANATION.md` with:
   - a line `COMPONENTS: ...` listing every component you rely on (e.g. `fc1.unit 12`,
     `layer 3 attention head 5`, `layer 15 MLP neuron 2041`, `layer 15 residual direction d1`)
   - one block per claim, in exactly this format:
     ```
     ### Claim N
     Component: <which part of the network>
     Role: <what this component computes in the ORIGINAL model>
     Edit: <what you changed>
     Predicted effect: <what the change does to the target and to everything else, with numbers if you can>
     ```
   - a short summary of what you expect on the test split.

Be precise: every claim will be tested causally (ablation, activation patching, and checks of each
component's role). Honest uncertainty is better than a confident wrong claim.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", required=True, choices=["A", "B", "C"])
    ap.add_argument("--surgeon", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", default="120", help="C only: measured tokens/s, shown in the brief")
    ap.add_argument("--eval-minutes", default="25", help="C only: minutes per eval_dev call")
    a = ap.parse_args()

    pid, cfg = a.patient, R.CONFIG[a.patient]
    run_dir = os.path.join(R.MAIN, "runs", pid, a.surgeon, f"seed{a.seed}")
    if os.path.exists(os.path.join(run_dir, "EXPLANATION.md")):
        raise SystemExit(f"{run_dir} already holds a finished surgery; refusing to overwrite.")
    os.makedirs(run_dir, exist_ok=True)
    patient_dir = os.path.join(R.MAIN, "patients", R.PATIENT_DIRS[pid])

    patient = PATIENT_TEXT[pid].format(patient_dir=patient_dir, seed=a.seed, goal=cfg["goal"][0].upper() + cfg["goal"][1:],
                                       max_new=cfg.get("max_new_tokens", ""), speed=a.speed,
                                       eval_minutes=a.eval_minutes)
    with open(os.path.join(run_dir, "BRIEF.md"), "w", encoding="utf-8") as f:
        f.write(COMMON.format(pid=pid, patient=patient, budget=cfg["budget"], python=sys.executable))
    with open(os.path.join(run_dir, "weight_program.py"), "w", encoding="utf-8") as f:
        f.write('"""Surgeon: replace this with your edit."""\n\n\ndef edit(model):\n    pass\n')
    with open(os.path.join(run_dir, "eval_dev.py"), "w", encoding="utf-8") as f:
        f.write("# Scores weight_program.py on the dev split. Each call uses one unit of the budget.\n"
                "import os, sys\n"
                "HERE = os.path.dirname(os.path.abspath(__file__))\n"
                "sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..', 'shared'))\n"
                "from evaluator import run\n"
                "run(HERE, 'dev', budgeted=True)\n")
    run_id = f"{pid}_{a.surgeon}_seed{a.seed}"
    json.dump({"limit": cfg["budget"], "used": 0, "log": []},
              open(os.path.join(run_dir, "budget.json"), "w", encoding="utf-8"), indent=1)
    json.dump({"run_id": run_id, "patient": pid, "surgeon": a.surgeon, "seed": a.seed,
               "prepared": dt.datetime.now().isoformat(timespec="seconds")},
              open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8"), indent=1)
    print(f"ready: {run_dir}\nOpen ONLY this folder in the surgeon's tool and give it the prompt in prompts/SURGEON_PROMPT.md")


if __name__ == "__main__":
    main()
