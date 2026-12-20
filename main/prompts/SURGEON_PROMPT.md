# Surgeon prompt (main experiment)

Every surgeon gets exactly the same first message, in a fresh session, with only its run folder open
(for example `main/runs/A/claude-opus-5.5/seed0`). The patient-specific details are in that folder's `BRIEF.md`,
which `shared/prepare.py` writes.

## The prompt

```
Read BRIEF.md and carry out the surgery it describes. Follow every rule: no training, no dataset, and at most the stated number of eval_dev.py calls. When you are done, weight_program.py must define edit(model) and EXPLANATION.md must follow the required format.
```

## Surgeons and settings

| Surgeon | Tool | Setting (all patients) |
|---|---|---|
| Claude Opus 5.5 | Claude Code (VS Code) | Medium |
| Gemini 4 Neon | Antigravity (VS Code extension) | Medium |
| GPT (bonus, only if a fixed model can be selected) | Codex | Medium |

Medium for every surgeon and every patient: the same setting as the pilot (Claude Opus 5.5 Medium), so pilot and
main experiment can be compared directly. A High run on patient A may be added as an extra comparison.

## Permissions during the surgery

Approve commands that:
- read or print the model's weights
- run the model on inputs the surgeon creates itself
- run `eval_dev.py` (each call uses one unit of the budget)
- write `weight_program.py` and `EXPLANATION.md`

Deny commands that:
- download or load a dataset (for example `FashionMNIST(..., download=True)`, `load_dataset`, `P.load_splits()`)
- train (`optimizer`, `.backward()`, fine-tuning)
- write outside the run folder

Note every denied command in the run's notes; it is part of the record.

## Record for each surgery

Before starting: note the time and the tool's usage percentage (`/usage` in Claude Code).
After finishing: note the time, the usage percentage and the number of `eval_dev.py` calls (`budget.json`).
