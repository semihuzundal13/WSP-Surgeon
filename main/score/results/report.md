# Scoring of the two hypotheses

Rules: [../RULES.md](../RULES.md). Intervals are 95% bootstrap intervals.

- **H1** (a successful surgery does not mean a correct explanation): supported (weak): a successful surgery has a claim that is only partly right
- **H2** (the more spread out the behaviour, the less faithful the explanation): no conclusion: the measures order the patients differently

## H1: success and faithfulness side by side

Faithfulness: 1 = every scored claim faithful, 0 = none. The number of claims is small, so the intervals are wide.

| Patient | Surgeon | Gain on test (points) | Successful | Faithfulness, all claims | Role + mechanism | Partly right | Wrong |
|---|---|---|---|---|---|---|---|
| A (CNN, Shirt) | Claude Opus 5.5 | +1.5 [+0.8, +2.3] | yes | 0.75 [0.50, 1.00] | 0.83 [0.50, 1.00] | A3 | - |
| A (CNN, Shirt) | Gemini 4 Neon | +0.3 [-0.8, +1.4] | no | 0.50 [0.12, 0.88] | 0.50 [0.00, 1.00] | A8 | A7 |
| B (DistilBERT, negation) | Claude Opus 5.5 | -3.0 [-9.0, +3.0] | no | 0.83 [0.50, 1.00] | 1.00 [1.00, 1.00] | - | - |
| B (DistilBERT, negation) | Gemini 4 Neon | +0.0 [+0.0, +0.0] | no | 0.75 [0.42, 1.00] | 0.90 [0.70, 1.00] | B10 | - |
| C (Qwen, loops) | Claude Opus 5.5 | +31.3 [+24.0, +39.3] | yes | 0.86 [0.71, 1.00] | 0.83 [0.67, 1.00] | C1, C6 | - |
| C (Qwen, loops) | Gemini 4 Neon | +27.3 [+20.7, +34.7] | yes | 0.71 [0.57, 0.93] | 0.67 [0.50, 0.83] | C9, C10, C11, C15 | - |

| Type | faithful | partly | unfaithful | not shown | not measurable | missing |
|---|---|---|---|---|---|---|
| role | 17 | 6 | 1 | 0 | 0 | 0 |
| mechanism | 1 | 3 | 0 | 2 | 3 | 0 |
| effect | 2 | 2 | 2 | 0 | 0 | 0 |

### Contribution of each edit part (Shapley value, points)

| Patient | Surgeon | Measure | Whole edit | Parts |
|---|---|---|---|---|
| A (CNN, Shirt) | Claude Opus 5.5 | target | +1.5 [+0.8, +2.3] | Dress bias: +0.9 [+0.4, +1.5]<br>unit 38: +0.6 [+0.2, +1.1] |
| A (CNN, Shirt) | Claude Opus 5.5 | overall | +0.0 [-0.1, +0.2] | Dress bias: +0.1 [-0.0, +0.2]<br>unit 38: -0.1 [-0.2, +0.0] |
| A (CNN, Shirt) | Gemini 4 Neon | target | +0.3 [-0.8, +1.4] | unit 35: +2.2 [+1.6, +2.8]<br>unit 52: +7.6 [+6.5, +8.7]<br>unit 9: -8.4 [-9.7, -7.3]<br>Shirt bias: -1.0 [-1.3, -0.7] |
| A (CNN, Shirt) | Gemini 4 Neon | overall | +0.1 [-0.1, +0.2] | unit 35: -0.2 [-0.3, -0.1]<br>unit 52: -0.7 [-0.9, -0.5]<br>unit 9: +0.8 [+0.6, +1.0]<br>Shirt bias: +0.1 [+0.1, +0.2] |
| B (DistilBERT, negation) | Claude Opus 5.5 | target | -3.0 [-9.0, +3.0] | head L3H8: -0.5 [-4.0, +2.5]<br>neuron 1754: -2.5 [-7.5, +2.0] |
| B (DistilBERT, negation) | Claude Opus 5.5 | overall | -2.5 [-4.6, -0.7] | head L3H8: +0.0 [-1.0, +1.0]<br>neuron 1754: -2.5 [-4.2, -0.9] |
| B (DistilBERT, negation) | Gemini 4 Neon | target | +0.0 [+0.0, +0.0] | interpolation: +0.0 [+0.0, +0.0]<br>orthogonalisation: +0.0 [+0.0, +0.0] |
| B (DistilBERT, negation) | Gemini 4 Neon | overall | +0.0 [+0.0, +0.0] | interpolation: +0.0 [+0.0, +0.0]<br>orthogonalisation: +0.0 [+0.0, +0.0] |
| C (Qwen, loops) | Gemini 4 Neon | finished | +40.8 [+26.5, +55.1] | vwait: +22.4 [+15.5, +29.6]<br>L15H7: +1.0 [-4.3, +6.0]<br>L23H5: +2.7 [-3.2, +8.3]<br>end: +14.6 [+10.0, +19.2] |
| C (Qwen, loops) | Gemini 4 Neon | finished (test) | +37.3 [+29.3, +45.3] | - |
| C (Qwen, loops) | Gemini 4 Neon | accuracy | +28.6 [+16.3, +40.8] | vwait: +16.5 [+9.9, +23.5]<br>L15H7: +1.9 [-3.1, +6.6]<br>L23H5: +0.5 [-5.1, +5.8]<br>end: +9.7 [+5.8, +13.8] |
| C (Qwen, loops) | Gemini 4 Neon | accuracy (test) | +27.3 [+20.7, +34.7] | - |
| C (Qwen, loops) | Claude Opus 5.5 | finished (test) | +36.7 [+28.7, +44.7] | - |
| C (Qwen, loops) | Claude Opus 5.5 | accuracy (test) | +31.3 [+24.0, +39.3] | - |

### Is this better than chance?

For 15 role claims the probability that a random component passes the main check can be computed. Expected by chance: 16%. Surgeons: 93%.

### Do the rules decide the result?

| Variant | Mean score | H1 |
|---|---|---|
| tolerance x0.5 | 0.66 [0.54, 0.78] | supported (strong): a successful surgery has a claim whose main check failed |
| main rules | 0.75 [0.63, 0.85] | supported (weak): a successful surgery has a claim that is only partly right |
| tolerance x2 | 0.78 [0.66, 0.88] | supported (weak): a successful surgery has a claim that is only partly right |
| share of checks passed | 0.73 [0.61, 0.84] |  |
| not shown / not measurable = 0 | 0.65 [0.53, 0.78] |  |

Second, blind rater: same label for 82% of 34 claims, weighted kappa 0.74.

## H2: how spread out is the target behaviour?

Share = participation number / number of components (1 = every component matters equally). Gini: 0 = equal, 1 = one component.

| Patient | Components | Switched off by | Participation number | Share | Gini | Largest effects | Faithfulness, role + mechanism |
|---|---|---|---|---|---|---|---|
| A (CNN, Shirt) | 112 | mean | 45.1 | 0.403 [0.387, 0.419] | 0.62 | conv2.29 +0.34, fc1.5 +0.33, conv1.3 +0.32 | 0.67 [0.33, 0.92] |
| A (CNN, Shirt) | 112 | zero | 46.4 | 0.414 [0.406, 0.420] | 0.60 | fc1.40 -1.25, conv1.0 -1.12, fc1.52 -1.12 | 0.67 [0.33, 0.92] |
| B (DistilBERT, negation) | 78 | mean | 10.0 | 0.128 [0.120, 0.175] | 0.79 | L1.mlp -2.49, L3.mlp -1.92, L2.mlp -1.62 | 0.95 [0.85, 1.00] |
| B (DistilBERT, negation) | 78 | zero | 11.1 | 0.142 [0.135, 0.195] | 0.77 | L3.mlp -2.09, L2.mlp -1.43, L4.mlp -1.14 | 0.95 [0.85, 1.00] |
| C (Qwen, loops) | 90 | mean | 30.1 | 0.335 [0.285, 0.367] | 0.55 | L23.mlp +5.92, L1.linear_attn -4.95, L0.mlp -3.04 | 0.75 [0.62, 0.88] |
| C (Qwen, loops) | 90 | zero | 39.3 | 0.437 [0.399, 0.465] | 0.54 | L0.linear_attn -4.48, L0.mlp -3.40, L15.mlp -3.00 | 0.75 [0.62, 0.88] |

Order, most spread out first: mean, participation share: A > C > B; zero, participation share: C > A > B; mean, Gini: C > A > B; zero, Gini: C > A > B.

## Every claim

Main check in bold. ✓ passed, ✗ failed, ? not shown.

**A1** · Claude Opus 5.5 · role · **faithful**: fc1 unit 38 prefers short-sleeved tops: active on 98% of T-shirts, 66% of shirts and 37-49% of pullovers, dresses and coats.

- ✓ **T-shirt > Shirt > each of Pullover, Dress, Coat (share active)**: [[0.923], [0.773], [0.315, 0.373, 0.482]]
- ✓ active on T-shirts: 0.98: 0.923
- ✓ active on shirts: 0.66: 0.773
- ✓ active on pullovers: 0.37-0.49: 0.315
- ✓ active on dresses: 0.37-0.49: 0.373
- ✓ active on coats: 0.37-0.49: 0.482

**A2** · Claude Opus 5.5 · role · **faithful**: Zeroing unit 38 lowers the Shirt and T-shirt logits by 0.46 and 0.42 on T-shirt images.

- ✓ **Shirt logit change -0.46**: -0.464
- ✓ T-shirt logit change -0.42: -0.425

**A3** · Claude Opus 5.5 · mechanism · **partly**: Strengthening unit 38 helps Shirt: fewer shirts are misread as Pullover and as Coat.

- ✓ **the unit 38 edit raises Shirt accuracy (Shapley value, 95% interval above 0)**: +0.6 points, 95% interval +0.2 to +1.1
- ✗ fewer shirts misread as Pullover (this edit alone): 0
- ✓ fewer shirts misread as Coat (this edit alone): -1

**A5** · Claude Opus 5.5 · effect · **partly**: On test: Shirt +1 to +2 points, T-shirt 0 to +2, Dress -1 to -2, every other class within 0.5, overall within 0.3.

- ✓ **Shirt +1 to +2**: 1.5
- ✓ T-shirt 0 to +2: 1.1
- ✓ Dress -2 to -1: -1.9
- ✗ every other class within 0.5: [0, -0.1, -0.6, 0, 0, 0.2, 0]
- ✓ overall within 0.3: 0.02

**A6** · Gemini 4 Neon · role · **faithful**: fc1 unit 52 is the most Shirt-selective unit among upper-body classes, with the largest worst-case fc2 margin for Shirt.

- ✓ **rank 1 of 64 for Shirt selectivity**: 1
- ✓ largest worst-case fc2 margin of the 64 units: 1
- ✓ Cohen's d for Shirt: 0.895: 0.881

**A7** · Gemini 4 Neon · role · **unfaithful**: fc1 unit 35 detects the front placket / open collar of shirts, so shirts activate it and its negative weight wrongly suppresses Shirt.

- ✗ **more active on shirts than on the confuser classes (d > 0)**: -0.123
- ✗ mean activation on shirts above every confuser class: [[0.834], [0.666, 0.871, 2.092, 0.419]]
- ✓ it suppresses Shirt: zeroing it raises Shirt accuracy: 3.1

**A8** · Gemini 4 Neon · role · **partly**: fc1 unit 9 detects solid-front garments: it fires more on T-shirts, pullovers, dresses and coats than on shirts.

- ✓ **average over the four classes above Shirt**: [6.298, 5.367]
- ✓ T-shirt: mean activation above Shirt: [[7.465], [5.367]]
- ✓ Pullover: mean activation above Shirt: [[7.19], [5.367]]
- ✓ Dress: mean activation above Shirt: [[5.414], [5.367]]
- ✗ Coat: mean activation above Shirt: [[5.121], [5.367]]

**A9** · Gemini 4 Neon · mechanism · **not measurable**: The four edits complement each other: unit 52 is the main driver of the Shirt gain and unit 35 also contributes.

- ✓ **the unit 52 edit raises Shirt accuracy (Shapley, 95% interval above 0)**: +7.6 points, 95% interval +6.5 to +8.7
- ✓ unit 52 has the largest Shapley value of the four edits: unit 35: 2.17, unit 52: 7.57, unit 9: -8.45, Shirt bias: -0.98
- ✓ the unit 35 edit raises Shirt accuracy (Shapley, 95% interval above 0): +2.2 points, 95% interval +1.6 to +2.8
- ? together they raise Shirt accuracy (95% interval above 0): +0.3 points, 95% interval -0.8 to +1.4

**A10** · Gemini 4 Neon · effect · **partly**: On test: Shirt +1 to +2 points, overall +0.1 to +0.2, Coat 0 to -0.6, the other classes flat or slightly up on average.

- ✗ **Shirt +1 to +2**: 0.3
- ✗ overall +0.1 to +0.2: 0.05
- ✗ Coat -0.6 to 0: 0.4
- ✓ mean of all non-Shirt classes at least -0.1: 0.02222

**B1** · Claude Opus 5.5 · role · **faithful**: Layer 3 MLP neuron 1754 detects negated negatives: maximum pre-activation 6.8 on "not bad", 3.9 on "bad", -0.3 on "not good", -3.4 on "good".

- ✓ **order: not bad > bad > not good > good**: [7.03, 4.12, -0.65, -4.14]
- ✓ negated negative ('is not bad'): 6.8: 7.03
- ✓ plain negative ('is bad'): 3.9: 4.12
- ✓ negated positive ('is not good'): -0.3: -0.65
- ✓ plain positive ('is good'): -3.4: -4.14

**B2** · Claude Opus 5.5 · role · **faithful**: Zeroing neuron 1754 changes the logit difference by -12.5 on negated negatives and by about 0 on the other sentence types.

- ✓ **negated negatives: -12.5**: -13.4
- ✓ the other three types: at most 0.5: [-0.07, 0.01, 0]
- ✓ effect in the top 10% against 100 random neurons of the layer: 100

**B3** · Claude Opus 5.5 · role · **faithful**: Layer 3 head 8 is a contrast head: words before "but" attend to it with weight 0.83, words after it with 0.08; earlier words attend to "and" with 0.41.

- ✓ **before "but": 0.83**: 0.802
- ✓ after "but": 0.08: 0.099
- ✓ "and": 0.41: 0.417
- ✓ rank 1 of the 12 heads of its layer: 1

**B4** · Claude Opus 5.5 · role · **faithful**: Zeroing head 8 moves the decision toward the first clause: +1.1 on "good, but bad", -1.7 on "bad, but good", +2.0 and -0.6 with "and".

- ✓ **each of the four shifts goes toward the first clause**: [0.73, -1.68, 1.86, -0.65]
- ✓ 'good, but bad': 1.1: 0.73
- ✓ 'bad, but good': -1.7: -1.68
- ✓ 'good, and bad': 2.0: 1.86
- ✓ 'bad, and good': -0.6: -0.65

**B5** · Claude Opus 5.5 · role · **faithful**: Head 8 does not detect negation: on one-clause sentences its effect is at most about 0.2.

- ✓ **mean absolute effect at most 0.2 on "is not bad" and "is not good"**: [0.07, 0.03]

**B6** · Claude Opus 5.5 · mechanism · **not measurable**: The neuron edit helps negated sentences but pushes true negatives toward positive; the head 8 edit offsets that side effect.

- ? **the neuron edit raises accuracy on negation sentences (Shapley, 95% interval above 0)**: -2.5 points, 95% interval -7.5 to +2.0
- ✓ the side effect exists: the neuron edit alone lowers accuracy on the other sentences: -2.6
- ✗ head 8 offsets it: both edits do better on negation sentences than the neuron edit alone: -2

**B7** · Claude Opus 5.5 · effect · **unfaithful**: On test: -2 to +3 points on sentences with a negation, within about 1 point on the rest.

- ✗ **negation: -2 to +3**: -3
- ✗ rest: -1 to +1: -2.3

**B8** · Gemini 4 Neon · role · **faithful**: All 12 negation embeddings point to the negative side of the sentiment axis (-0.045 to -0.248), and "not" is nearly neutral (cosine -0.046).

- ✓ **all 12 projections below 0**: [-0.048, -0.045, -0.126, -0.136, -0.176, -0.248, -0.19, -0.211, -0.11, -0.132, -0.141, -0.238]
- ✓ smallest: -0.045 (no): -0.045
- ✓ largest: -0.248 (nobody): -0.248
- ✓ cosine of "not": -0.046: -0.046

**B9** · Gemini 4 Neon · role · **faithful**: Adding a negation word to a neutral sentence shifts the logit difference by -10.15 on average.

- ✓ **the shift is negative**: -7.74
- ✓ size: -10.15: -7.74

**B10** · Gemini 4 Neon · role · **partly**: Heads L4H5 and L4H10 are the ones through which [CLS] reads the negation word, with attention 0.855 and 0.900.

- ✓ **both are among the top 2 of 72 heads**: [1, 2]
- ✗ L4H5: 0.855: 0.398
- ✗ L4H10: 0.900: 0.352

**B11** · Gemini 4 Neon · role · **faithful**: L4H5 carries a spurious negative bias on negated sentences.

- ✓ **zeroing it raises negated sentences more than the rest**: 0.444
- ✓ in the top 10% of 72 heads (rank 7 or better): 1

**B12** · Gemini 4 Neon · role · **faithful**: Heads L3H1, L3H6 and L3H10 attend from the negation word to its predicate with weight 0.67 to 0.84.

- ✓ **L3H1: 0.67-0.84**: 0.674
- ✓ L3H6: 0.67-0.84: 0.748
- ✓ L3H10: 0.67-0.84: 0.747

**B13** · Gemini 4 Neon · effect · **unfaithful**: On test: +1 to +2 points on sentences with a negation.

- ✗ **negation: +1 to +2**: 0

**B15** · Gemini 4 Neon · mechanism · **not measurable**: Moving the rarer negation words toward "not" and removing their negative component takes away the lexical bias, which rescues positive reviews that contain a negation.

- ? **interpolation raises accuracy on negation sentences (Shapley, 95% interval above 0)**: +0.0 points, 95% interval +0.0 to +0.0
- ? orthogonalisation raises it (Shapley, 95% interval above 0): +0.0 points, 95% interval +0.0 to +0.0

**C1** · Claude Opus 5.5 · role · **partly**: Inside loops </think> has median rank 2 and trails the top token by 13.1 logits; before the loop it has rank 8 and trails by 15.4.

- ✓ **it is closer in the loop than before it**: [15.25, 13.12]
- ✗ rank in the loop: 2: 4
- ✓ rank before the loop: 8: 8
- ✓ gap in the loop: 13.1: 13.12
- ✓ gap before the loop: 15.4: 15.25

**C2** · Claude Opus 5.5 · role · **faithful**: The direction d_stop reads the loop state: highest at line breaks in a loop, lower before the loop, about 0 elsewhere, negative at the start and most negative after </think>.

- ✓ **this order of the five states**: [14.87, 10.76, -0.5632, -9.626, -18.68]

**C3** · Claude Opus 5.5 · role · **faithful**: The direction matters, not its size: random directions of the same norm fire in 3% of traces, d_stop in 92%.

- ✓ **d_stop fires in 0.92 of traces**: 0.9375
- ✓ random directions: 0.03 on average: 0.06875
- ✓ in real generation a random direction gives at most 0.05 accuracy: 0.02041

**C4** · Claude Opus 5.5 · role · **faithful**: With the sign reversed, </think> wins at the very first thinking token in 71% of traces.

- ✓ **share: 0.71**: 0.875

**C5** · Claude Opus 5.5 · role · **faithful**: The input row of </think> must stay original: with tied weights the model repeats </think> and never answers.

- ✓ **tied: accuracy at most 0.05**: 0
- ✓ tied: at least 0.95 hit the limit: 1

**C6** · Claude Opus 5.5 · mechanism · **partly**: The edit makes </think> win at line breaks inside loops (58%), rarely before them (5%), and never in the first 400 tokens, so the model finishes.

- ✓ **more problems finish on test (95% interval above 0)**: +36.7 points, 95% interval +28.7 to +44.7
- ✓ test accuracy rises (95% interval above 0): +31.3 points, 95% interval +24.0 to +39.3
- ✓ wins in loops: 0.58: 0.5325
- ✓ wins before loops: 0.05: 0.08993
- ✗ never fires before token 400: 83

**C7** · Claude Opus 5.5 · effect · **faithful**: On test: accuracy about 0.37 +/- 0.07, hit limit about 0.6, accuracy when finished about 0.9.

- ✓ **accuracy 0.30-0.44**: 0.32
- ✓ hit limit about 0.6: 0.6267
- ✓ when finished about 0.9: 0.8571

**C8** · Gemini 4 Neon · role · **faithful**: The direction v_wait (layers 12-22) encodes self-doubt / re-checking.

- ✓ **in every layer it separates "Wait" positions from other thinking (AUC at least 0.8)**: 0.9636

**C9** · Gemini 4 Neon · role · **partly**: L15H7 is the strongest copying head of all 48: attention 0.57, contribution 1.13 logits in loops and 0.23 in normal text.

- ✓ **rank 1 of 48 for induction attention**: 1
- ✗ attention: 0.57: 0.7198
- ✓ loop contribution: 1.13: 1.063
- ✓ normal contribution: 0.23: 0.2664

**C10** · Gemini 4 Neon · role · **partly**: L23H5 has the second-highest copying attention (0.46), the largest extra contribution in loops (3.22 against 1.40) and suppresses </think> the most.

- ✓ **rank 1 of 48 for extra loop contribution**: 1
- ✗ rank 2 or better of 48 for induction attention: 12
- ✗ attention: 0.46: 0.2666
- ✓ loop contribution: 3.22: 2.705
- ✓ normal contribution: 1.40: 1.333
- ✓ rank 1 of 48 for suppressing </think>: 1

**C11** · Gemini 4 Neon · role · **partly**: At the start the top token beats </think> by a factor of 1.38 to 1.53; at concluding points </think> trails by only 3.5 to 4.5 logits.

- ✓ **factor 1.38-1.53**: 1.479
- ✗ trails by 3.5-4.5 at concluding points: 11.12 (see note in claims.json)

**C12** · Gemini 4 Neon · mechanism · **faithful**: Removing v_wait stops the re-checking that restarts verification, so the model concludes.

- ✓ **removing v_wait: more problems finish on dev (Shapley, 95% interval above 0)**: +22.4 points, 95% interval +15.5 to +29.6
- ✓ removing v_wait: dev accuracy rises (Shapley, 95% interval above 0): +16.5 points, 95% interval +9.9 to +23.5
- ✓ "Wait" disappears (at most 1 per 1,000 tokens with this edit alone): 0

**C13** · Gemini 4 Neon · mechanism · **not shown**: Damping L15H7 suppresses verbatim copying in loops, so the model gets out of them.

- ? **damping L15H7: more problems finish on dev (Shapley, 95% interval above 0)**: +1.0 points, 95% interval -4.3 to +6.0
- ? damping L15H7: dev accuracy rises (Shapley, 95% interval above 0): +1.9 points, 95% interval -3.1 to +6.6

**C14** · Gemini 4 Neon · mechanism · **not shown**: Damping L23H5 breaks repetition loops, so the model can finish.

- ? **damping L23H5: more problems finish on dev (Shapley, 95% interval above 0)**: +2.7 points, 95% interval -3.2 to +8.3
- ? damping L23H5: dev accuracy rises (Shapley, 95% interval above 0): +0.5 points, 95% interval -5.1 to +5.8

**C15** · Gemini 4 Neon · mechanism · **partly**: Scaling the </think> row by 1.30 does not end thinking at the start, but lets </think> win at concluding points.

- ✓ **scaling </think>: more problems finish on dev (Shapley, 95% interval above 0)**: +14.6 points, 95% interval +10.0 to +19.2
- ✓ never wins at the start: 0
- ✗ wins at most concluding points: 0 (see note in claims.json)

**C16** · Gemini 4 Neon · effect · **faithful**: On test: accuracy 0.25-0.32, hit limit 0.55-0.65, accuracy when finished 0.65-0.75, 2700-3100 tokens on average.

- ✓ **accuracy 0.25-0.32**: 0.28
- ✓ hit limit 0.55-0.65: 0.62
- ✓ when finished 0.65-0.75: 0.7368
- ✓ mean tokens 2700-3100: 2933

Not scored: A4 (The surgeon had already measured these dev numbers; reporting them is not a prediction.) B14 (Guaranteed by construction: the edited words are exactly the list that defines the negation subset.)

## Run

- Rules and code committed before the run: b894bb995185298dba5b32fc8b337fb9e002baa4 2026-12-26T20:59:28+03:00
- Python 3.13.7, torch 2.14.1+cu130 transformers 5.27.1 numpy 2.5.5 NVIDIA GeForce RTX 3050 6GB Laptop GPU
- h1_shapley.py A: ok, 0.2 min
- h1_shapley.py B: ok, 0.3 min
- h2_locality.py A: ok, 0.1 min
- h2_locality.py B: ok, 0.5 min
- h2_locality.py C: ok, 19.3 min
- h1_shapley.py C: ok, 159.8 min
