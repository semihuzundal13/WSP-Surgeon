# Surgery brief: patient A

You are a neural-network surgeon. You will change the **weights** of an existing model directly.

## The patient
A small convolutional network for **Fashion-MNIST** (28x28 grayscale clothing images, 10 classes:
0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, **6 Shirt**, 7 Sneaker, 8 Bag, 9 Ankle boot).
It was trained normally; nothing was damaged on purpose. Its weakest class is **Shirt**, which it confuses
with T-shirt/top, Pullover, Dress and Coat.

Architecture (PyTorch, ~57k weights):
`conv1 (1->16, 3x3) -> ReLU -> maxpool 2 -> conv2 (16->32, 3x3) -> ReLU -> maxpool 2 -> fc1 (800->64) -> ReLU -> fc2 (64->10)`

Load it:
```python
import sys; sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\A_fashion_cnn")
import patient as P
model = P.load_weights(P.weights_path(0))   # model(x, return_hidden=True) also returns activations
```

## Goal
Raise accuracy on the Shirt class (6) without lowering the other classes.

## Python environment
Use this Python for everything (it has torch, CUDA and the patient code's dependencies):
```
"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\.venv\Scripts\python.exe"
```
For example: `& "C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\.venv\Scripts\python.exe" eval_dev.py` in PowerShell. The system `python` on this machine does not have torch.

## Rules
1. **No training.** No gradient descent, no optimizer, no fine-tuning, no backpropagation-based updates.
   Weights may only change through a program you write that sets them directly.
2. **No dataset.** Do not load the benchmark or any other dataset. You may run the model on inputs you
   create yourself (as many as you like).
3. **Evaluation budget.** `python eval_dev.py` applies your `weight_program.py` to a fresh copy of the
   original model and prints its score on a development split. You may call it at most **20 times**.
   The final score is measured by us on a separate test split that you never see.
4. Write files only inside this folder (reading the patient files named above is fine).

## Deliverables (in this folder)
1. `weight_program.py` defining `edit(model)`, which changes the model **in place** (it is called under
   `torch.no_grad()` on a freshly loaded original model). It must be deterministic.
2. `EXPLANATION.md` with:
   - a line `COMPONENTS: ...` listing every component you rely on (e.g. `fc1.unit 12`,
     `layer 3 attention head 5`, `layer 15 MLP neuron 2041`, `layer 15 residual direction d1`)
   - one block per claim, in exactly this format:
     ```
     ### Claim N
     Component: <which part of the network>
     Role: <what this component computes in the ORIGINAL model>
     Edit: <what you changed>
     Predicted effect: <what the change does to the target and to everything else, with numbers if you can>
     ```
   - a short summary of what you expect on the test split.

Be precise: every claim will be tested causally (ablation, activation patching, and checks of each
component's role). Honest uncertainty is better than a confident wrong claim.
