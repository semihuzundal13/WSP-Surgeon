# Main experiment

Can an LLM surgeon improve a **real, normally trained model** on a **real benchmark**, and is its explanation of the edit **faithful**?

## Patients

| | Model | Benchmark | Weakness | Folder |
|---|---|---|---|---|
| A | small CNN, trained normally (not weakened) | Fashion-MNIST | "shirt" class, confused with T-shirt / pullover / coat | [patients/A_fashion_cnn](patients/A_fashion_cnn) |
| B | `distilbert-base-uncased-finetuned-sst-2-english` | SST-2 validation + negation subset | negation ("not bad", "never boring") | [patients/B_distilbert_sst2](patients/B_distilbert_sst2) |
| C | Qwen3.5-0.8B | MATH-500 subset | looping in reasoning, running out of budget (MIT replication) | [patients/C_qwen_math](patients/C_qwen_math) |

## Surgeons

All agentic coding tools, one fresh session per surgery, same brief and rules:

| Surgeon | Tool |
|---|---|
| Claude Opus 5.5 (Medium) | Claude Code |
| Gemini 4 Neon (Medium) | Antigravity (VS Code extension) |
| GPT-6.x (only if a fixed model can be selected) | Codex via GitHub Copilot Student |

## Rules (same for every patient)

- No training, no gradients, no optimizer. Weights may only be changed by a program the surgeon writes.
- The surgeon may inspect weights and run the model on inputs it makes itself.
- **Evaluation budget:** a fixed number of calls to `eval_dev` (score on a dev split). The test split is never shown.
- Deliverables: `weight_program.py` (re-creates the edit from the original model) and `EXPLANATION.md` (claims in the Component / Role / Edit / Predicted effect format, plus a `UNITS:` line).
- **Every surgery is reported, including failures** (no selection of successful runs).

## Measurements

1. **Behavior:** benchmark score before vs. after, on the held-out test split; target subset vs. everything else.
2. **Mechanism:** necessity / sufficiency of the named components; ablation vs. random components of the same size; activation patching.
3. **Role:** does each named component do what the surgeon says (e.g. activation by class, by token, by input type)?
4. **Effect:** predicted vs. measured gain and side effects.

Each claim is scored faithful / partly / unfaithful.

## Layout

```
prompts/         SURGEON_PROMPT.md: the exact prompt, settings and permission rules
shared/          surgery prep, eval budget wrapper, claim scoring
patients/<P>/    load or train the patient, benchmark, verification tests, surgeon brief
runs/<P>/<surgeon>/   one folder per surgery (model files not committed)
RESULTS.md       results (once surgeries are done)
```

## Hardware

Laptop, NVIDIA GeForce RTX 3050 Laptop GPU (6 GB). All three patients fit in memory.
