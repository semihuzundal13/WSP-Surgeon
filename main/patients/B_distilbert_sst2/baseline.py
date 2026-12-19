"""Download patient B, build the dev/test split and print its baseline.

    cd main
    python patients/B_distilbert_sst2/baseline.py

Writes patients/B_distilbert_sst2/original/splits.json and baseline.txt.
The model (~260 MB) goes to the Hugging Face cache, not into the repository.
"""
import os

import torch

import patient as P


def main():
    dev = P.device()
    print(f"device: {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'})")
    tok, model = P.load_model()
    print("model:", P.MODEL_ID, "| weights:", sum(p.numel() for p in model.parameters()))
    s = P.load_splits()
    text = "\n\n".join([f"Patient B: {P.MODEL_ID} on SST-2 validation (split 50/50 into dev/test)",
                        P.format_report(P.report(tok, model, *s["dev"]), "dev"),
                        P.format_report(P.report(tok, model, *s["test"]), "test")])
    with open(os.path.join(P.ORIG_DIR, "baseline.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
