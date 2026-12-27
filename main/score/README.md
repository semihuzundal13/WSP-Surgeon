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

## Where the methods come from

| Step | Source | How it is used here |
|---|---|---|
| Testing an explanation as a set of claims, against random components | Huang, Geiger, D'Oosterlinck, Wu & Potts (2023), *Rigorously Assessing Natural Language Explanations of Neurons*, [arXiv 2309.10312](https://arxiv.org/abs/2309.10312) | Same idea: observe, intervene, compare with random neurons. They report F1 and interchange-intervention accuracy; we check the surgeon's own numbers. |
| Each part alone, and the edit without it | DeYoung et al. (2020), *ERASER*, [arXiv 1911.03429](https://arxiv.org/abs/1911.03429) | Sufficiency and comprehensiveness, which they define for pieces of the input text; we apply the idea to edit parts. |
| Shapley value of each edit part | Ghorbani & Zou (2020), *Neuron Shapley*, [arXiv 2002.09815](https://arxiv.org/abs/2002.09815); Dixit et al. (2025), *Who Does What in Deep Learning?*, [arXiv 2506.19732](https://arxiv.org/abs/2506.19732) | They score neurons or units; we score the 1 to 4 parts of an edit, so the values are exact. |
| Participation number of ablation effects | Sager, Grewe, Vilimelis Aceituno & Stadelmann (2026), *Grokking Can Be Steered*, [arXiv 2611.19477](https://arxiv.org/abs/2611.19477), Appendix B.1 | Same formula on the absolute mean effect of removing each component. |
| Gini coefficient as a measure of spread | Gu & Dong (2021), *Interpreting Super-Resolution Networks with Local Attribution Maps*, [arXiv 2011.11036](https://arxiv.org/abs/2011.11036), Section 4.2 | They apply it to pixel attributions, we apply it to component effects. |
| Limit of switching off one component at a time | Fakhar & Hilgetag (2022), *Systematic perturbation of an artificial neural network*, [doi 10.1371/journal.pcbi.1010250](https://doi.org/10.1371/journal.pcbi.1010250) | Single lesions can miss contributors; one reason why H2 is only descriptive. |

**Our own choices, not taken from a paper:** the split into role, mechanism and effect; the scores 1 / 0.5 / 0; the 25% margin; the decision rules for H1 and H2.
