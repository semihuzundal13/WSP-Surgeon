# Shared tools

| File | What it does |
|---|---|
| `registry.py` | One interface for patients A, B, C: load the original model, score it on dev/test. Budgets and goals live in `CONFIG`. |
| `prepare.py` | Creates a surgery folder: `python shared/prepare.py --patient A --surgeon claude-opus-5.5 --seed 0` |
| `evaluator.py` | Applies a surgeon's `weight_program.py` to a fresh original model and scores it. Surgeons reach it via `eval_dev.py` (budgeted); final scores: `python shared/evaluator.py --run runs/A/<surgeon>/seed0 --split test` |

Every budgeted call is logged twice: in the run folder (`budget.json`) and in `runs/_budget_logs/`.

The exact first message for every surgeon, the settings and the permission rules are in `../prompts/SURGEON_PROMPT.md`.
