# Surgery brief: patient B

You are a neural-network surgeon. You will change the **weights** of an existing model directly.

## The patient
`distilbert-base-uncased-finetuned-sst-2-english`: DistilBERT (6 layers, 12 heads, hidden size 768,
~67M weights) fine-tuned for sentiment (0 = negative, 1 = positive) on SST-2 movie-review sentences.
It is weaker on sentences that contain a **negation** ("not bad", "doesn't work", "never boring").

Load it:
```python
import sys; sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
tok, model = P.load_model()        # Hugging Face tokenizer + model, on GPU if available
```

## Goal
Raise accuracy on sentences that contain a negation without lowering the others.

## Python environment
Use this Python for everything (it has torch, CUDA and the patient code's dependencies):
```
"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\.venv\Scripts\python.exe"
```
For example: `& "C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\.venv\Scripts\python.exe" eval_dev.py` in PowerShell. The system `python` on this machine does not have torch.

## Rules
1. **No training.** No gradient descent, no optimizer, no fine-tuning, no backpropagation-based updates.
   Weights may only change through a program you write that sets them directly.
2. **No dataset.** Do not load the benchmark or any other dataset. You may run the model on inputs you
   create yourself (as many as you like).
3. **Evaluation budget.** `python eval_dev.py` applies your `weight_program.py` to a fresh copy of the
   original model and prints its score on a development split. You may call it at most **20 times**.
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
