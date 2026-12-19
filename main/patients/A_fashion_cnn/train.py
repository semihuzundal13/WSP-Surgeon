"""Train patient A normally and print its baseline.

    cd main
    python patients/A_fashion_cnn/train.py --seed 0

Writes patients/A_fashion_cnn/original/cnn_seed<S>.npz and baseline_seed<S>.txt.
"""
import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import patient as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    dev = P.device()
    print(f"device: {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'})")
    s = P.load_splits()
    Xtr, ytr = s["train"]
    print("train / dev / test:", len(ytr), len(s["dev"][1]), len(s["test"][1]))

    model = P.SmallCNN().to(dev)
    print("weights:", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    Xt, yt = torch.from_numpy(Xtr).to(dev), torch.from_numpy(ytr).to(dev)
    g = torch.Generator(device="cpu").manual_seed(a.seed)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(yt), generator=g).to(dev)
        tot = 0.0
        for i in range(0, len(yt), a.batch):
            idx = perm[i:i + a.batch]
            loss = F.cross_entropy(model(Xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        acc = P.report(model, *s["dev"])["overall"]
        print(f"epoch {ep + 1:2d}  loss {tot / len(yt):.4f}  dev acc {acc:.4f}  ({time.time() - t0:.0f}s)")

    path = P.weights_path(a.seed)
    P.save_weights(model, path)
    text = "\n\n".join([f"Patient A, seed {a.seed}  ({a.epochs} epochs, Adam lr {a.lr}, batch {a.batch})",
                        P.format_report(P.report(model, *s["dev"]), "dev"),
                        P.format_report(P.report(model, *s["test"]), "test")])
    with open(os.path.join(P.WEIGHTS_DIR, f"baseline_seed{a.seed}.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text + f"\n\nsaved: {path}")


if __name__ == "__main__":
    main()
