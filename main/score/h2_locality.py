"""H2: how spread out is each target behaviour in the ORIGINAL model?

    python score/h2_locality.py A | B | C       (called by run_all.py; writes results/locality_<patient>.json)

Every component is switched off once and the change in the target behaviour is measured, item by item.
  A  112 components: 16 + 32 convolution channels, 64 fc1 units
     behaviour: Shirt logit minus best other logit, on the test images of shirts
  B   78 components: 72 attention heads, 6 MLP blocks
     behaviour: logit difference toward the correct label, on the test sentences with a negation
  C   90 components: 48 heads of the 6 full-attention layers, 18 linear-attention blocks, 24 MLP blocks
     behaviour: best other logit minus </think> logit (the model keeps looping) right after a repeated line,
     on 16 traces that the original model writes for the verifier's problems (2048 tokens, generated once)
Two ways to switch off: replace the output by its mean (main) and by zero (cross-check).
Nothing is printed about the result; run_all.py puts it in the report at the end.
"""
import argparse
import os
import sys
import time

import numpy as np

import common as K

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path[:0] = [os.path.join(K.MAIN, "verify"), os.path.join(K.MAIN, "shared")]
MODES = ("mean", "zero")


def spread(effects, n_boot=2000):
    """effects: array [components, items]. Participation number and Gini of |mean effect|, with intervals."""
    e = np.asarray(effects, float)
    n, items = e.shape
    rng = np.random.default_rng(K.SEED)
    boots = [e[:, rng.integers(0, items, items)].mean(1) for _ in range(n_boot)]
    ci = lambda f: [float(q) for q in np.percentile([f(b) for b in boots], [2.5, 97.5])]
    m = e.mean(1)
    return {"components": n, "items": items, "n_eff": K.n_eff(m), "share": K.n_eff(m) / n,
            "share_ci": [q / n for q in ci(K.n_eff)], "gini": K.gini(m), "gini_ci": ci(K.gini)}


def finish(names, effects, behaviour, out, extra=None):
    res = {"behaviour_in_original_model": behaviour, **(extra or {})}
    for mode in MODES:
        e = np.array([effects[mode][n] for n in names])
        order = np.argsort(-np.abs(e.mean(1)))
        res[mode] = {**spread(e), "largest": [[names[i], float(e[i].mean())] for i in order[:10]],
                     "effect": {n: float(v) for n, v in zip(names, e.mean(1))}}
    K.save(res, out)
    print(os.path.basename(out), "written")


def patient_a(out, smoke):
    import torch
    import torch.nn.functional as F
    import verify_A as V
    model = V.P.load_weights(V.P.weights_path(0))
    X, y = V.P.load_splits()["test"]
    X = torch.from_numpy(X[y == V.SHIRT]).to(V.P.device())
    stages = [("conv1", 16, lambda x: F.max_pool2d(F.relu(model.conv1(x)), 2)),
              ("conv2", 32, lambda x: F.max_pool2d(F.relu(model.conv2(x)), 2)),
              ("fc1", 64, lambda x: F.relu(model.fc1(x.flatten(1))))]

    def margin(h, start):
        for _, _, f in stages[start:]:
            h = f(h)
        lg = model.fc2(h)
        other = lg.clone()
        other[:, V.SHIRT] = -float("inf")
        return (lg[:, V.SHIRT] - other.max(1).values).double().cpu().numpy()

    with torch.no_grad():
        base = margin(X, 0)
        assert np.allclose(base, (lambda lg: (lg[:, V.SHIRT] - torch.cat([lg[:, :V.SHIRT], lg[:, V.SHIRT + 1:]], 1)
                                              .max(1).values).double().cpu().numpy())(model(X)), atol=1e-4)
        names, effects, h = [], {m: {} for m in MODES}, X
        for i, (name, n, f) in enumerate(stages):
            h = f(h)
            for c in range(n):
                names.append(f"{name}.{c}")
                for mode in MODES:
                    x = h.clone()
                    x[:, c] = h[:, c].mean(0, keepdim=True) if mode == "mean" else 0
                    effects[mode][names[-1]] = margin(x, i + 1) - base
    finish(names, effects, float(base.mean()), out)


class Switch:
    """Replaces the output of one component. A component is (module, where, slice):
    where = 'in'  : a slice of the input of an output projection = the output of one attention head
    where = 'out' : the whole output of a module (MLP block, linear-attention block)"""

    def __init__(self, components):
        self.components, self.mean, self.count, self.active = components, {}, 0, None
        self.mask, self.record, self.fired = None, False, set()
        by_module = {}
        for name, (mod, where, sl) in components.items():
            by_module.setdefault((mod, where), []).append((name, sl))
        self.hooks = [mod.register_forward_pre_hook(self._make(v, True)) if where == "in" else
                      mod.register_forward_hook(self._make(v, False)) for (mod, where), v in by_module.items()]

    def _make(self, group, is_input):
        def change(x):
            if self.record:
                keep = x[self.mask] if self.mask is not None else x.flatten(0, -2)
                total = keep.double().sum(0)
                for name, sl in group:
                    self.mean[name] = self.mean.get(name, 0) + (total[sl] if sl else total)
                    self.fired.add(name)
            for name, sl in group:
                if self.active and self.active[0] == name:
                    x = x.clone()
                    value = (self.mean[name] / self.count).to(x.dtype) if self.active[1] == "mean" else 0
                    x[..., sl if sl else slice(None)] = value
            return x

        def pre(mod, args):
            return (change(args[0]),) + tuple(args[1:])

        def post(mod, args, o):
            return (change(o[0]),) + tuple(o[1:]) if isinstance(o, tuple) else change(o)
        return pre if is_input else post

    def close(self):
        for h in self.hooks:
            h.remove()


def patient_b(out, smoke):
    import torch
    import verify_B as V
    tok, model = V.P.load_model()
    sents, labels = V.P.load_splits()["test"]
    keep = [i for i, s in enumerate(sents) if V.P.has_negation(s)][:8 if smoke else None]
    sents, sign = [sents[i] for i in keep], np.array([1.0 if labels[i] == 1 else -1.0 for i in keep])
    comp = {}
    for l in range(6):
        for h in range(12):
            comp[f"L{l}H{h}"] = (V.layer(model, l).attention.out_lin, "in", slice(h * V.DH, (h + 1) * V.DH))
        comp[f"L{l}.mlp"] = (V.layer(model, l).ffn.lin2, "out", None)
    enc = [tok(sents[i:i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt").to(V.P.device())
           for i in range(0, len(sents), 64)]
    sw = Switch(comp)

    def behaviour():
        res = []
        for e in enc:
            sw.mask = e["attention_mask"].bool()
            lg = model(**e).logits
            res.append((lg[:, 1] - lg[:, 0]).double().cpu().numpy())
        return np.concatenate(res) * sign

    with torch.no_grad():
        sw.record = True
        base = behaviour()
        sw.record, sw.count = False, int(sum(e["attention_mask"].sum() for e in enc))
        assert sw.fired == set(comp), "a component was not reached"
        names, effects = list(comp), {m: {} for m in MODES}
        for n in names[:3] if smoke else names:
            for mode in MODES:
                sw.active = (n, mode)
                effects[mode][n] = behaviour() - base
    sw.close()
    finish(list(effects["mean"]), effects, float(base.mean()), out)


def patient_c(out, smoke):
    import torch
    import verify_C as V
    folder = os.path.dirname(out)
    tok, model = V.P.load_model()
    # 1. traces of the original model, generated once
    f_tr = os.path.join(folder, "C_traces.json")
    if not os.path.exists(f_tr):
        print("generating 16 traces with the original model ...", flush=True)
        probs = V.FRESH[:2] if smoke else V.FRESH
        recs = V.P.generate(tok, model, probs, max_new_tokens=96 if smoke else 2048, batch=8)
        K.save([{"id": r["id"], "text": r["text"], "tokens": r["tokens"]} for r in recs], f_tr)
    text = {r["id"]: r["text"] for r in K.load(f_tr)}
    # 2. the positions right after a repeated line (at most 64 per trace, evenly spaced)
    traces = []
    for p in V.FRESH:
        if p["unique_id"] not in text:
            continue
        prompt = V.P.build_inputs(tok, [p])["input_ids"][0].tolist()
        gen = tok(text[p["unique_id"]], add_special_tokens=False)["input_ids"][:2048]
        _, nl, rep = V.token_lines(tok, gen)
        at = np.where(nl if smoke else rep)[0]
        at = at[at + 1 < len(gen)]
        if len(at):
            at = at[np.unique(np.linspace(0, len(at) - 1, min(64, len(at))).astype(int))]
            traces.append((torch.tensor([prompt + gen], device=V.P.device()), torch.tensor(at + len(prompt), device=V.P.device())))
    if len(traces) < (1 if smoke else 5):
        raise RuntimeError(f"only {len(traces)} traces contain a repeated line")
    # 3. components
    comp = {}
    for l, layer in enumerate(model.model.layers):
        if hasattr(layer, "self_attn"):
            proj = layer.self_attn.o_proj
            for h in range(proj.weight.shape[1] // V.HEAD_DIM):
                comp[f"L{l}H{h}"] = (proj, "in", slice(h * V.HEAD_DIM, (h + 1) * V.HEAD_DIM))
        else:
            comp[f"L{l}.linear_attn"] = (layer.linear_attn, "out", None)
        comp[f"L{l}.mlp"] = (layer.mlp, "out", None)
    sw = Switch(comp)
    Wu = model.get_output_embeddings().weight.detach()

    def behaviour():
        res = []
        for ids, pos in traces:
            H = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, pos]
            end, other, _, _ = V.chunked_logit_stats(Wu, H, None)
            res.append(float(np.mean(other - end)))
        return np.array(res)

    with torch.no_grad():
        sw.record = True
        base = behaviour()
        sw.record, sw.count = False, int(sum(ids.shape[1] for ids, _ in traces))
        if sw.fired != set(comp):
            raise RuntimeError(f"components not reached: {sorted(set(comp) - sw.fired)[:5]}")
        repeat = float(np.abs(base - behaviour()).max())  # the same forward pass twice: numerical noise floor
        f_part = os.path.join(folder, "C_locality_partial.json")
        part = K.load(f_part) if os.path.exists(f_part) else {m: {} for m in MODES}
        names, t0 = list(comp)[:3] if smoke else list(comp), time.time()
        for i, n in enumerate(names, 1):
            for mode in MODES:
                if n not in part[mode]:
                    sw.active = (n, mode)
                    part[mode][n] = (behaviour() - base).tolist()
            K.save(part, f_part)
            if i % 10 == 0 or i == len(names):
                print(f"  {i}/{len(names)} components  ({time.time() - t0:.0f}s)", flush=True)
    sw.close()
    finish(names, part, float(base.mean()), out, {"traces_with_loops": len(traces), "noise_floor": repeat})
    os.remove(f_part)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("patient", choices="ABC")
    ap.add_argument("--out", default=K.RESULTS)
    ap.add_argument("--smoke", action="store_true", help="a few components on a few items, only to see that it runs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"A": patient_a, "B": patient_b, "C": patient_c}[a.patient](os.path.join(a.out, f"locality_{a.patient}.json"), a.smoke)
