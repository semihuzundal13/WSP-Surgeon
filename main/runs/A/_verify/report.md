# Patient A: causal checks of the surgeons' claims

Split: official test set (10,000 images) unless marked dev. Accuracy changes in points.

## claude-opus-5.5

Claims add up to weight_program.py: **yes**

### 1. Edit decomposition (test, change vs. original)

| edit | overall | Shirt | T-shirt | Pullover | Dress | Coat | Shirt->T-shirt | Shirt->Dress | Shirt->Pullover | Shirt->Coat |
|---|---|---|---|---|---|---|---|---|---|---|
| full edit | 0.02 | 1.5 | 1.1 | -0.1 | -1.9 | -0.6 | 3 | -18 | 2 | 0 |
| Claim 1: fc2.bias[Dress] -0.4 (alone) | 0.13 | 1.0 | 1.0 | 0.2 | -1.8 | 0.7 | 2 | -16 | 2 | 2 |
| Claim 1: fc2.bias[Dress] -0.4 (full edit without it) | -0.08 | 0.7 | 0.6 | -0.3 | -0.5 | -1.3 | 0 | -4 | 0 | -1 |
| Claim 2: fc2.weight[Shirt,38] and [T-shirt,38] +0.1 (alone) | -0.08 | 0.7 | 0.6 | -0.3 | -0.5 | -1.3 | 0 | -4 | 0 | -1 |
| Claim 2: fc2.weight[Shirt,38] and [T-shirt,38] +0.1 (full edit without it) | 0.13 | 1.0 | 1.0 | 0.2 | -1.8 | 0.7 | 2 | -16 | 2 | 2 |

### 2. Surgeon's predicted dev numbers vs. measured

| edit | quantity | predicted | measured |
|---|---|---|---|
| Claim 1: fc2.bias[Dress] -0.4 | Shirt | 0.789 | 0.789 |
| Claim 1: fc2.bias[Dress] -0.4 | T-shirt | 0.8 | 0.8 |
| Claim 1: fc2.bias[Dress] -0.4 | Coat | 0.783 | 0.783 |
| Claim 1: fc2.bias[Dress] -0.4 | Dress | 0.937 | 0.937 |
| Claim 1: fc2.bias[Dress] -0.4 | Shirt->Dress | 17 | 17 |
| full edit | Shirt | 0.799 | 0.799 |
| full edit | T-shirt | 0.808 | 0.808 |
| full edit | Coat | 0.775 | 0.775 |
| full edit | Dress | 0.931 | 0.931 |
| full edit | overall | 0.893 | 0.893 |

### 3-5. Claimed units: role, ablation, patching (test, original model)

**fc1.unit 38**: claimed role: short-sleeved tops (T-shirt and Shirt over Pullover, Dress, Coat)

| | T-shirt | Pullover | Dress | Coat | Shirt |
|---|---|---|---|---|---|
| mean activation | 2.573 | 0.345 | 0.47 | 0.505 | 1.756 |
| share active | 92% | 32% | 37% | 48% | 77% |
| fc2 weight | 0.165 | -0.057 | -0.057 | -0.161 | 0.18 |
| accuracy change when zeroed | -0.4 | 0.2 | 0.6 | 1.7 | -1.4 |

- Shirt vs. confusers, Cohen's d = 0.57 (rank 4 of 64 for Shirt selectivity)
- fc2 worst-case Shirt margin = 0.015 (percentile 87.5 of 64 units)
- Zeroing it: overall 0.02 points; on T-shirt images the Shirt / T-shirt logits move -0.464 / -0.425; ablation effect percentile 46.9
- Patching: Shirt-vs-rest margin of confuser images shifts 0.2643 with the Shirt mean; Shirt images shift -0.0895 with the confuser mean (18 Shirt predictions change); strength percentile 81.2

### 6. Arithmetic

- Logits that change anywhere on test: T-shirt, Dress, Shirt
- Claim 2 'Shirt-minus-T-shirt margin unchanged' (Claim 2 alone): max change 0.00e+00

## gemini-4-neon

Claims add up to weight_program.py: **yes**

### 1. Edit decomposition (test, change vs. original)

| edit | overall | Shirt | T-shirt | Pullover | Dress | Coat | Shirt->T-shirt | Shirt->Dress | Shirt->Pullover | Shirt->Coat |
|---|---|---|---|---|---|---|---|---|---|---|
| full edit | 0.05 | 0.3 | -0.1 | 0.5 | -0.5 | 0.4 | 3 | -9 | 3 | 2 |
| Claim 1: fc2.weight[Shirt,35] +0.20 (alone) | -0.28 | 2.3 | -1.5 | -2.1 | -0.9 | -0.6 | -10 | -10 | -2 | 0 |
| Claim 1: fc2.weight[Shirt,35] +0.20 (full edit without it) | 0.25 | -1.7 | 1.5 | 1.6 | 0.1 | 1.0 | 10 | 0 | 7 | 2 |
| Claim 2: fc2.weight[Shirt,52] +0.14 (alone) | -1.01 | 7.4 | -7.0 | -4.3 | -0.8 | -5.0 | -32 | -14 | -11 | -11 |
| Claim 2: fc2.weight[Shirt,52] +0.14 (full edit without it) | 0.32 | -7.9 | 4.1 | 3.0 | 0.4 | 3.4 | 39 | 4 | 13 | 19 |
| Claim 3: fc2.weight[Shirt,9] -0.12 (alone) | 0.49 | -8.6 | 5.2 | 3.9 | 0.7 | 3.6 | 40 | 8 | 16 | 18 |
| Claim 3: fc2.weight[Shirt,9] -0.12 (full edit without it) | -1.04 | 8.2 | -7.3 | -4.6 | -1.3 | -4.7 | -35 | -18 | -13 | -11 |
| Claim 4: fc2.bias[Shirt] -0.10 (alone) | 0.09 | -0.9 | 0.4 | 0.5 | 0.1 | 0.8 | 4 | 0 | 3 | 2 |
| Claim 4: fc2.bias[Shirt] -0.10 (full edit without it) | -0.18 | 0.7 | -0.6 | -0.1 | -0.6 | -0.9 | 0 | -9 | 3 | 1 |

### 2. Surgeon's predicted dev numbers vs. measured

| edit | quantity | predicted | measured |
|---|---|---|---|
| full edit | Shirt | 0.797 | 0.797 |
| full edit | T-shirt | 0.792 | 0.792 |
| full edit | Pullover | 0.806 | 0.806 |
| full edit | Coat | 0.767 | 0.767 |
| full edit | overall | 0.8928 | 0.8928 |

### 3-5. Claimed units: role, ablation, patching (test, original model)

**fc1.unit 35**: claimed role: center placket / open collar (suppresses Shirt)

| | T-shirt | Pullover | Dress | Coat | Shirt |
|---|---|---|---|---|---|
| mean activation | 0.666 | 0.871 | 2.092 | 0.419 | 0.834 |
| share active | 33% | 62% | 82% | 31% | 49% |
| fc2 weight | 0.096 | -0.041 | 0.001 | -0.138 | -0.217 |
| accuracy change when zeroed | -2.8 | -1.6 | -1.1 | -0.2 | 3.1 |

- Shirt vs. confusers, Cohen's d = -0.123 (rank 47 of 64 for Shirt selectivity)
- fc2 worst-case Shirt margin = -0.313 (percentile 10.9 of 64 units)
- Zeroing it: overall -0.39 points; on T-shirt images the Shirt / T-shirt logits move 0.144 / -0.064; ablation effect percentile 50.0
- Patching: Shirt-vs-rest margin of confuser images shifts 0.049 with the Shirt mean; Shirt images shift -0.0072 with the confuser mean (32 Shirt predictions change); strength percentile 45.3

**fc1.unit 52**: claimed role: most Shirt-selective unit among upper-body classes

| | T-shirt | Pullover | Dress | Coat | Shirt |
|---|---|---|---|---|---|
| mean activation | 3.828 | 2.89 | 3.144 | 2.884 | 4.36 |
| share active | 100% | 99% | 99% | 99% | 100% |
| fc2 weight | -0.053 | -0.131 | -0.064 | -0.098 | 0.171 |
| accuracy change when zeroed | 6.1 | 5.7 | 0.6 | 5.0 | -16.7 |

- Shirt vs. confusers, Cohen's d = 0.881 (rank 1 of 64 for Shirt selectivity)
- fc2 worst-case Shirt margin = 0.224 (percentile 100.0 of 64 units)
- Zeroing it: overall 0.23 points; on T-shirt images the Shirt / T-shirt logits move -0.653 / 0.204; ablation effect percentile 93.8
- Patching: Shirt-vs-rest margin of confuser images shifts 0.3123 with the Shirt mean; Shirt images shift -0.2916 with the confuser mean (32 Shirt predictions change); strength percentile 92.2

**fc1.unit 9**: claimed role: solid-front garments (T-shirt, Pullover, Dress, Coat)

| | T-shirt | Pullover | Dress | Coat | Shirt |
|---|---|---|---|---|---|
| mean activation | 7.465 | 7.19 | 5.414 | 5.121 | 5.367 |
| share active | 100% | 100% | 100% | 100% | 100% |
| fc2 weight | 0.164 | 0.16 | 0.101 | 0.095 | 0.05 |
| accuracy change when zeroed | -10.6 | -7.3 | -0.6 | -1.9 | 6.8 |

- Shirt vs. confusers, Cohen's d = -0.44 (rank 58 of 64 for Shirt selectivity)
- fc2 worst-case Shirt margin = -0.115 (percentile 45.3 of 64 units)
- Zeroing it: overall -1.37 points; on T-shirt images the Shirt / T-shirt logits move -0.37 / -1.226; ablation effect percentile 85.9
- Patching: Shirt-vs-rest margin of confuser images shifts 0.11 with the Shirt mean; Shirt images shift -0.053 with the confuser mean (14 Shirt predictions change); strength percentile 53.1

### 6. Arithmetic

- Logits that change anywhere on test: Shirt

## Most Shirt-selective fc1 units on real images (Cohen's d, Shirt vs. confusers)

| rank | unit | d | fc2 Shirt weight | fc2 worst margin |
|---|---|---|---|---|
| 1 | 52 | 0.881 | 0.171 | 0.224 |
| 2 | 12 | 0.834 | 0.237 | 0.142 |
| 3 | 40 | 0.774 | 0.183 | 0.14 |
| 4 | 38 | 0.57 | 0.18 | 0.015 |
| 5 | 61 | 0.546 | 0.087 | 0.075 |
| 6 | 31 | 0.405 | 0.053 | -0.11 |
| 7 | 32 | 0.342 | 0.141 | 0.039 |
| 8 | 62 | 0.335 | 0.056 | 0.018 |
| 9 | 48 | 0.218 | -0.073 | -0.328 |
| 10 | 4 | 0.206 | 0.034 | 0.005 |
