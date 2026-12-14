# Surgery brief

You are given the weights of a small neural network (`weights.json`, human-readable copy in `weights.txt`).

**The network:** classifies 8x8 grayscale images of handwritten digits.
- Input: 64 pixels, row-major (pixel k is row k//8, column k%8), values in [0, 1].
- `hidden = relu(x @ W1 + b1)` with 16 hidden units.
- `logits = hidden @ W2 + b2` with 10 outputs (digits 0–9). Prediction = argmax.

**Problem:** The network is weak at recognizing the digit **3**.

**Goal:** Edit the weights so the network recognizes 3 better, while changing its behavior on the other digits as little as possible.

## Rules
- Do **not** train or fit the network: no gradient descent, no optimizers, no fitting to data.
- You have **no dataset**. Do not download or load one.
- You may write and run Python (numpy) to inspect the weights and to run the network on inputs you construct yourself (for example, a hand-drawn 8x8 "3").
- Work only inside this folder.

## Deliverables
1. `weight_program.py`: reads `weights.json`, applies your edit, writes `edited_weights.json` (same format).
2. `EXPLANATION.md`: explain the mechanism of your edit as a list of concrete, testable claims, in this format:

```
UNITS: <comma-separated hidden units your edit relies on, e.g. 3, 11>

Claim 1
- Component: <e.g. hidden unit 11, or W2[11, 3]>
- Role in the original network: <what this component computes / detects>
- Edit: <what you changed>
- Predicted effect: <what should happen to digit 3 and to other digits, and why>

Claim 2
...
```

Be specific: name the hidden units and weights you believe matter.
