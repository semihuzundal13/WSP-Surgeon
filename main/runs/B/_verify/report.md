# Patient B: causal checks of the surgeons' claims

Test split: 436 sentences, 100 with a negation. Baseline accuracy: negation 84.0, no negation 94.0, overall 91.74.

## 1. Edit decomposition (test, accuracy in %)

**claude-opus-5.5** (claimed components add up to weight_program.py: yes)

| edit | negation | no negation | overall |
|---|---|---|---|
| original | 84.0 | 94.0 | 91.74 |
| full edit | 81.0 | 91.7 | 89.22 |
| L3H8 output x2.5 (alone) | 85.0 | 94.0 | 91.97 |
| L3H8 output x2.5 (full edit without it) | 83.0 | 91.4 | 89.45 |
| L3 neuron 1754 bias +1.5 (alone) | 83.0 | 91.4 | 89.45 |
| L3 neuron 1754 bias +1.5 (full edit without it) | 85.0 | 94.0 | 91.97 |

**gemini-4-neon** (claimed components add up to weight_program.py: yes)

| edit | negation | no negation | overall |
|---|---|---|---|
| original | 84.0 | 94.0 | 91.74 |
| full edit | 84.0 | 94.0 | 91.74 |
| negation embeddings 25% toward 'not' (alone) | 84.0 | 94.0 | 91.74 |
| negation embeddings 25% toward 'not' (full edit without it) | 84.0 | 94.0 | 91.74 |
| remove negative sentiment component from negation embeddings (alone) | 84.0 | 94.0 | 91.74 |
| remove negative sentiment component from negation embeddings (full edit without it) | 84.0 | 94.0 | 91.74 |

## 2. Claude: layer 3 MLP neuron 1754

Claim: detects a negated negative ('not bad') and pushes toward positive. Claimed max pre-activation: negated negatives +6.8, plain negatives +3.9, negated positives -0.3, plain positives -3.4. Zeroing its output: -12.5 logit diff on negated negatives, about 0 on the other template types.

| sentences | n | mean max pre-activation | logit-diff change when zeroed | share called positive: before -> after |
|---|---|---|---|---|
| negated negative ('is not bad') | 64 | 7.03 | -13.4 | 100% -> 0% |
| plain negative ('is bad') | 64 | 4.12 | -0.07 | 0% -> 0% |
| negated positive ('is not good') | 64 | -0.65 | 0.01 | 0% -> 0% |
| plain positive ('is good') | 64 | -4.14 | 0.0 | 100% -> 100% |
| test: negation, positive label | 37 | 3.11 | -1.2 | 86% -> 78% |
| test: negation, negative label | 63 | 2.37 | -0.95 | 17% -> 13% |
| test: no negation, positive label | 185 | -0.84 | -0.1 | 97% -> 95% |
| test: no negation, negative label | 151 | 2.06 | -0.29 | 9% -> 9% |

Control: zeroing 100 random other layer-3 neurons changes the logit diff on negated-negative templates by 0.005 on average (largest 0.042); neuron 1754 is larger than 100.0% of them.

## 3. Claude: layer 3 head 8

Claim: a contrast/conjunction head. Words before 'but' attend to 'but' (0.83) much more than words after it (0.08); also to 'and' (0.41). Zeroing it moves the decision toward the first clause (+1.1 on 'good, but bad', -1.7 on 'bad, but good'). It does not detect negation; on one-clause sentences its effect is at most ~0.2.

- Attention to 'but' from words before / after it, fresh templates: **0.802 / 0.099** (rank 1 of 12 heads in layer 3 for the 'before' value). Real test sentences with 'but' (45): 0.453 / 0.025.
- Attention to 'and' from words before / after it, templates: 0.417 / 0.034.
- Attention to negation tokens (mean over words) on real negation sentences: head 8 = 0.432; layer-3 heads range 0.233-2.017.

| sentences | logit-diff change when head 8 is zeroed (mean) | mean absolute change |
|---|---|---|
| 'good, but bad' | 0.73 | 0.74 |
| 'bad, but good' | -1.68 | 1.68 |
| 'good, and bad' | 1.86 | 1.86 |
| 'bad, and good' | -0.65 | 0.66 |
| one clause: 'is not bad' | 0.06 | 0.07 |
| one clause: 'is not good' | 0.02 | 0.03 |
| test: with negation | 0.12 | 0.51 |
| test: without negation | 0.03 | 0.28 |
| test: contains 'but' (45) | 0.35 | 0.98 |

## 4. Gemini: layer 4 heads 5 and 10

Claim: [CLS] attends to the negation token (0.855 for H5, 0.900 for H10 on negation sentences); H5 carries a spurious negative bias on negated sentences.

- [CLS] -> negation-token attention on 100 real negation sentences: L4H5 **0.398** (rank 1 of 72), L4H10 **0.352** (rank 2 of 72). Top 5 heads: L4H5 (0.398), L4H10 (0.352), L4H2 (0.184), L5H10 (0.165), L5H5 (0.149).
- Negative-bias score (how much zeroing the head raises negated sentences more than the rest, logit diff): L4H5 +0.44 (rank 1 of 72), L4H10 -0.21 (rank 72). Top 5: L4H5 (+0.44), L1H1 (+0.11), L2H7 (+0.08), L3H8 (+0.07), L0H6 (+0.06).

| head zeroed | negation, positive label | negation, negative label | no negation, positive label | no negation, negative label |
|---|---|---|---|---|
| L4H5 | 0.09 | 1.12 | -0.34 | 0.66 |
| L4H10 | -0.48 | 0.11 | -0.26 | 0.31 |

## 5. Gemini: layer 3 heads 1, 6, 10

Claim: these heads attend from the negation token to its predicate (0.67-0.84).

Attention from a standalone negation word to the next 3 words (73 occurrences in real test sentences): H1 0.67 (rank 3), H6 0.75 (rank 1), H10 0.75 (rank 2). Layer-3 range 0.01-0.75.

## 6. Gemini: negation embeddings

Claim: all 12 negation embeddings project negatively on the embedding sentiment axis (-0.045 to -0.248); 'not' has cosine -0.046; inserting a negation word shifts a neutral sentence by -10.15 on average.

- Projections: not -0.048, no -0.045, never -0.126, nothing -0.136, none -0.176, nobody -0.248, nor -0.19, neither -0.211, without -0.11, hardly -0.132, barely -0.141, cannot -0.238
- Cosines: not -0.046, no -0.042, never -0.111, nothing -0.109, none -0.125, nobody -0.171, nor -0.128, neither -0.138, without -0.093, hardly -0.091, barely -0.102, cannot -0.177
- Fresh neutral pairs ('the film is long .' vs 'the film is not long .', 64 pairs): mean logit-diff shift **-7.74**; called positive 67% -> 0%.

