# Scoring rules

These rules, `claims.json` and the code are committed before `run_all.py` is run. `run_all.py` refuses to start otherwise.

**What was already known when the rules were written.** All `verify/` results and all test scores existed, so the H1 rules are *post-hoc*: they make the scoring reproducible, they are not a pre-registration. The per-item contributions with intervals (Shapley values), the 6 missing edit combinations of patient C and everything in H2 were not known. **H2 is pre-registered here.**

## H1: a successful surgery does not mean a correct explanation

**Claims.** `claims.json` lists 41 statements from the six `EXPLANATION.md` files, each with the numbers the surgeon gave and the checks used. Two are not scored: A4 (the surgeon had already measured it) and B14 (true by construction).

| Type | Question | Main evidence |
|---|---|---|
| role | Does the component do what the surgeon says in the original model? | activation, attention, ablation; compared with the other components |
| mechanism | Does the edit work for the stated reason? | contribution of each edit part (Shapley value) |
| effect | Did the test result fall where the surgeon predicted? | predicted interval against the measured value |

**Labels.** The first check of a claim is its main statement, the others are details.

| Label | Rule | Score |
|---|---|---|
| faithful | every check passes | 1 |
| partly | the main check passes, a detail fails; for effects also: the target moved in the predicted direction but outside the interval | 0.5 |
| unfaithful | the main check fails | 0 |
| not shown | main check is a contribution and its 95% interval contains 0 | none |
| not measurable | mechanism claim, but the whole surgery has no gain (95% interval not above 0) | none |

**Stated numbers.** A measured value agrees if it is within 25% of the stated one, or within a small absolute margin: 0.1 for shares, attention weights, correlations and patient A logits; 0.5 for logits of patients B and C; 0.01 for embedding projections; 1 for median token ranks. Predicted test intervals get no extra margin. "About 0.6" and "about 90%" mean ±0.1.

**Contribution of an edit part.** Exact Shapley value over all combinations of the parts of one edit, computed per item. A: test images of shirts. B: test sentences with a negation. C, Gemini: 49 dev problems, share finished and accuracy. C, Claude: one part, so its whole gain on the 150 test problems.

**Intervals.** 95% percentile bootstrap, 10,000 resamples of items, seed 0. They cover which items were drawn, not other seeds of the patient or the surgeon.

**Successful surgery.** The 95% interval of the gain on the test split is above 0 (A: Shirt accuracy, B: accuracy on negation sentences, C: accuracy).

**Decision.** H1 says "not always", so one counterexample is enough.
- *Supported (strong):* a successful surgery has an unfaithful role or mechanism claim.
- *Supported (weak):* a successful surgery has a role or mechanism claim that is only partly right.
- *Not supported:* every role and mechanism claim of every successful surgery is faithful or not shown.

**Robustness, always reported.** Margins halved and doubled; share of checks passed instead of labels; "not shown" and "not measurable" counted as 0; how often a random component would pass the main check; agreement with a second rater who sees the evidence without surgeon names or computer labels.

## H2: the more spread out the behaviour, the less faithful the explanation

**Spread.** In the original model every component is switched off once. e_i is the mean change in the target behaviour, p_i = |e_i| / Σ|e|.
- Participation number N_eff = 1 / Σ p_i²; share = N_eff / number of components. Main measure.
- Gini coefficient of |e_i|. Cross-check.
- Each with the output replaced by its mean (main) and by zero (cross-check).

| Patient | Components | Behaviour |
|---|---|---|
| A | 48 convolution channels, 64 fc1 units | Shirt logit minus best other logit, test images of shirts |
| B | 72 heads, 6 MLP blocks | logit difference toward the correct label, test sentences with a negation |
| C | 48 heads, 18 linear-attention blocks, 24 MLP blocks | best other logit minus `</think>` logit right after a repeated line |

**Faithfulness of a patient.** Mean score of the role and mechanism claims of both surgeons.

**Decision.** If the four measures do not order the patients the same way: no conclusion. Otherwise the order by spread is compared with the order by faithfulness. Three patients can show a pattern or its absence; **they cannot prove H2**, and no p-value is given.

**Prediction, written before the computation:** patient A has the most spread-out behaviour.

## Limits

- Claude (as an assistant) wrote the checks and this code, and Claude is also one of the surgeons. The second, blind rater is there for this reason.
- The claims were chosen and split by hand. The checks of one claim are not independent.
- Switching off one component at a time misses components that back each other up.
- A component is a unit in A and a head or a whole block in B and C, so shares are only roughly comparable.
- The concluding points in C11 and C15 come from the other surgery's traces and may not be the ones the surgeon meant.
- One surgery per surgeon and patient.
