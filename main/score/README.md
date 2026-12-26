# Scoring

Turns the measurements of `verify/` into scores for the two hypotheses. The rules are in [RULES.md](RULES.md).

```
python score/run_all.py --smoke     # ~5 min: does everything start? Shows and keeps no results
git commit                          # rules and code must be committed first
python score/run_all.py             # ~2.5-3 h on an RTX 3050 (6 GB); safe to stop and restart
```

Run from `main/` with the venv active. The result is `results/report.md`.

| File | Purpose |
|---|---|
| `RULES.md` | labels, thresholds, decisions; fixed before the run |
| `claims.json` | the surgeons' claims, their numbers and the checks |
| `common.py` | Shapley value, participation number, Gini, bootstrap, kappa (with tests) |
| `h1_shapley.py` | contribution of each edit part |
| `h1_claims.py` | labels the claims |
| `h2_locality.py` | how spread out each target behaviour is |
| `run_all.py` | runs all steps one after another and writes the report |

**Blind second rating.** Open `results/blind_form.csv` without looking at `blind_key.json` or the report, write 2, 1, 0 or x in the last column, save it as `results/blind_form_filled.csv` (same format), then run `python score/run_all.py --report`.
