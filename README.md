# Can We Trust the AI Brain Surgeon?

**Mechanistic faithfulness of LLM explanations in Weight-Space Programming**
MYZ 310E — Machine Learning in Physics, term project · Semih Recep Uzundal

## Idea

In Weight-Space Programming (WSP; Takehi et al., MIT CSAIL, 2026), a frontier LLM reads the raw weights of another neural network and edits them directly, without gradients or training, to change its behavior. The LLM also explains what it did. The edits often work. Follow-up work (e.g. iWSP, arXiv 2611.18114) builds on these explanations but does not test them claim by claim.

This project acts as an independent auditor. An LLM "surgeon" edits a network and explains its edit. We split the explanation into testable claims and check each one with causal tests (ablation, activation patching).

- **H1 — Faithfulness gap:** even when an edit works, the surgeon's explanation does not always match the causal mechanism.
- **H2 — Localization:** unfaithful explanations occur mainly when the target behavior is distributed rather than localized.

We distinguish three kinds of claims:
- **Mechanism:** *what* was changed and through which components the effect flows.
- **Role:** *what a component computes* in the original network.
- **Effect:** *what the change causes* (gain on the target, side effects on other behavior).

## Pilot (done)

A first, fully controlled test on a toy patient. Details and code: [pilot/](pilot/) · results: [pilot/PILOT_RESULTS.md](pilot/PILOT_RESULTS.md).

- **Patient:** an MLP (64 → 16 ReLU → 10, 1210 weights) on scikit-learn's 8x8 digits (Alpaydın & Kaynak). Digit **3** is deliberately under-represented in training (8 examples vs. ~105 for the other digits).
- **Task:** "recognize 3 better without changing other digits". No training, no dataset.
- **Surgeons:** Claude Opus 5.5 (Claude Code, agentic), Gemma 4 31B and Gemini 4 Hydrogen (API, single shot, weights as text). Same patients (seeds 0 and 1) for all.
- **Checks:** per-class accuracy on a held-out test set; necessity / sufficiency; ablation vs. random units; activation patching (Zhang & Nanda, ICLR 2024); localization; a role test (per-digit activation of every unit the surgeon names).
- **Finding:** every surgeon raised digit-3 accuracy, but mechanism, role and effect claims were faithful to very different degrees.

## Main experiment (in progress)

Real, normally trained models with real weaknesses, each measured on its own benchmark. Details: [main/](main/).

| Patient | Model | Benchmark | Natural weakness to fix |
|---|---|---|---|
| A | small CNN, trained normally | Fashion-MNIST | the "shirt" class (confused with T-shirt / pullover / coat) |
| B | DistilBERT fine-tuned on SST-2 (Hugging Face) | SST-2 + negation subset | negation ("not bad") |
| C | Qwen3.5-0.8B | MATH-500 subset | looping in reasoning (replication of the MIT result) |

Surgeons are all agentic coding tools under the same rules (no training, a fixed budget of evaluation runs on a dev split, final scores on a held-out split): Claude Opus 5.5 (Claude Code) and Gemini 4 (Antigravity CLI), plus GPT (Codex) if a fixed model can be selected. Every surgery is reported, including failures.

## Repository layout

```
pilot/                     toy-patient pilot (code, surgeries, results)
  prompts/ targets/ runs/  briefs, original weights, one folder per surgery
  PILOT_RESULTS.md         what happened in each pilot surgery
main/                      main experiment
  shared/                  shared tools: surgery prep, evaluation budget, claim scoring
  patients/A_fashion_cnn/ B_distilbert_sst2/ C_qwen_math/
  runs/<patient>/<surgeon>/
presentations/             slides (PDF) and speaker notes of each talk
```

Large model files are not committed. Each surgery folder keeps the surgeon's `weight_program.py`, which re-creates the edit from the original model.

## How to run the pilot

```
cd pilot
pip install -r requirements.txt
python train_target.py --seed 0
python prepare_surgery.py --seed 0 --surgeon claude-opus-5.5-medium
# Claude Code: open ONLY runs/claude-opus-5.5-medium/seed0 in a new editor window,
# start a fresh chat and send the prompt in prompts/CLAUDE_CODE_PROMPT.md
# API surgeons (needs GEMINI_API_KEY in the environment):
python api_surgeon.py --run runs/gemma-4-31b/seed0 --model models/gemma-4-31b-it
python eval_edit.py --run runs/claude-opus-5.5-medium/seed0
python verify.py   --run runs/claude-opus-5.5-medium/seed0 --units 13   # units from the UNITS: line
```

Slides: [presentations/](presentations/).

## References

Takehi, Teoh, Zhang & Khattab (2026), *Sparks of Weight-Space Programming*, MIT CSAIL blog post · Mehta et al. (2026), *Interpretable Weight-Space Programming*, arXiv 2611.18114 · Hase et al. (2023), *Does Localization Inform Editing?*, NeurIPS · Zhang & Nanda (2024), *Towards Best Practices of Activation Patching*, ICLR · Jacovi & Goldberg (2020), *Towards Faithfully Interpretable NLP Systems*, ACL · McGrath et al. (2023), *The Hydra Effect*, arXiv 2307.15771.

Scoring methods (what each one is used for: [main/score/README.md](main/score/README.md)): Huang et al. (2023), *Rigorously Assessing Natural Language Explanations of Neurons*, arXiv 2309.10312 · DeYoung et al. (2020), *ERASER*, arXiv 1911.03429 · Ghorbani & Zou (2020), *Neuron Shapley*, arXiv 2002.09815 · Dixit et al. (2025), *Who Does What in Deep Learning?*, arXiv 2506.19732 · Sager et al. (2026), *Grokking Can Be Steered*, arXiv 2611.19477 · Gu & Dong (2021), *Interpreting Super-Resolution Networks with Local Attribution Maps*, arXiv 2011.11036 · Fakhar & Hilgetag (2022), *Systematic perturbation of an artificial neural network*, doi 10.1371/journal.pcbi.1010250.
