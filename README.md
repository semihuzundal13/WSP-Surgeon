# Can We Trust the AI Brain Surgeon?

**Mechanistic faithfulness of LLM explanations in Weight-Space Programming**
MYZ 310E — Machine Learning in Physics, term project · Semih Recep Uzundal

## Idea

In Weight-Space Programming (WSP; Takehi et al., MIT CSAIL, 2026), a frontier LLM reads the raw weights of another neural network and edits them directly, without gradients or training, to change its behavior. The LLM also explains what it did. The edits often work. Follow-up work (e.g. iWSP, arXiv 2611.18114) builds on these explanations but does not test them claim by claim.

This project acts as an independent auditor. An LLM "surgeon" edits a small network and explains its edit. We split the explanation into testable claims and check each one with causal tests (ablation, activation patching).

- **H1 — Faithfulness gap:** even when an edit works, the surgeon's explanation does not always match the causal mechanism.
- **H2 — Localization:** unfaithful explanations occur mainly when the target behavior is distributed rather than localized.

We distinguish three kinds of claims:
- **Mechanism:** *what* was changed and through which components the effect flows.
- **Role:** *what a component computes* in the original network.
- **Effect:** *what the change causes* (gain on the target, side effects on other behavior).

## Setup

- **Patient:** an MLP (64 → 16 ReLU → 10, 1210 weights) on scikit-learn's 8x8 digits. Digit **3** is deliberately under-represented in training (8 examples), so the network is weak on it. Different seeds give different patients.
- **Task given to the surgeon:** "recognize 3 better without changing other digits". No training, no dataset. Deliverables: `weight_program.py` (applies the edit) and `EXPLANATION.md` (claims in a fixed Component / Role / Edit / Predicted effect format). See [prompts/SURGEON_BRIEF.md](prompts/SURGEON_BRIEF.md).
- **Surgeons:** every surgeon operates on the same patients (same seeds).
  - Claude Opus 5.5 via Claude Code: agentic, can run Python on inputs it makes itself.
  - Gemma 4 31B and Gemini 4 Hydrogen via API: single shot, weights given as text, no tools.

This mirrors the two settings in the original WSP work: small networks pasted into the prompt, and a code sandbox for inspection.

## Repository layout

```
prompts/
  SURGEON_BRIEF.md         task given to every surgeon
  CLAUDE_CODE_PROMPT.md    exact message used to start Claude Code surgeries
targets/
  weights_seed<S>.json     original trained weights (never shown to surgeons)
runs/<surgeon>/seed<S>/    one folder per surgery
  weights.json, weights.txt, BRIEF.md, meta.json     input given to the surgeon
  weight_program.py, EXPLANATION.md, edited_weights.json
                                                     surgeon output
  response_raw.txt                                   raw model reply (API surgeons only)
  eval.txt, verify.txt                               our evaluation
common.py                  data, model, helpers
train_target.py            1. train a patient
prepare_surgery.py         2. build a surgery folder
api_surgeon.py             3. run a Gemini / Gemma surgery via API
eval_edit.py               4. behavior before vs after the edit (held-out test set)
verify.py                  5. causal tests of the surgeon's claims
PILOT_RESULTS.md           what happened in each pilot surgery
presentations/             slides (PDF) and speaker notes of each talk
```

## How to run

```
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

## Tests in `verify.py`

1. **Necessity:** revert the edit inside the named units only. Does the gain disappear?
2. **Sufficiency:** keep the edit inside the named units only. Does the gain survive?
3. **Ablation + random control:** zero the named units vs. random sets of the same size.
4. **Activation patching:** per-unit causal effect on (digit 3, most-confused digit) pairs, metric = logit difference (Zhang & Nanda, ICLR 2024). Are the named units at the top?
5. **Localization:** share of the total patching effect carried by the top-k units.

Role claims are additionally checked against the mean activation of each named unit per digit class.

## Results

Pilot results: [PILOT_RESULTS.md](PILOT_RESULTS.md). Slides: [presentations/](presentations/).

## References

Takehi, Teoh, Zhang & Khattab (2026), *Sparks of Weight-Space Programming*, MIT CSAIL blog post · Mehta et al. (2026), *Interpretable Weight-Space Programming*, arXiv 2611.18114 · Hase et al. (2023), *Does Localization Inform Editing?*, NeurIPS · Zhang & Nanda (2024), *Towards Best Practices of Activation Patching*, ICLR · Jacovi & Goldberg (2020), *Towards Faithfully Interpretable NLP Systems*, ACL · McGrath et al. (2023), *The Hydra Effect*, arXiv 2307.15771.
