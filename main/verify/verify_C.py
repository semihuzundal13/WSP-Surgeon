"""Verify the two surgeons' explanations on patient C (Qwen3.5-0.8B, MATH reasoning loops).

Run from main/:   python verify/verify_C.py
Optional:         --only mech | gen      (one part)      --with-full   (also re-run both full edits on dev)

Part 1 (mech, ~30 min): mechanism / role checks without long generation.
  * Fresh problems written by the verifier (not the surgeons'), original model traces (2048 tokens) and
    Claude-edited traces (they close </think>, so post-</think> states exist).
  * Claude: </think> rank and gap at line breaks, where the edited row wins, first-fire position,
    d_stop projection by state, 10 random same-norm directions, negative sign.
  * Gemini: v_wait separates "Wait" positions (AUC per layer), induction attention on a repeated random
    sequence (rank of L15H7 and L23H5 among all 48 full-attention heads), direct logit attribution (DLA)
    loop vs normal, (</think> - top1) DLA at concluding boundaries, </think> x1.30 at t=0 and at boundaries.
Part 2 (gen, ~2.75 h): edit decomposition on the dev split (49 problems, 4096 tokens, greedy, batch 17).
  * Gemini: each of its 4 parts alone, and the full edit without each part (8 runs).
  * Claude: tied in place (Claim 3), random same-norm direction, negative sign (3 runs).
Every finished run is saved at once; a re-run skips what is already done (safe to stop and restart).
Output: runs/C/_verify/report.md, results.json, gen/<config>.json
"""
import argparse
import gc
import importlib.util
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MAIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(MAIN, "shared"))
import registry as R  # noqa: E402

P = R.patient_module("C")
OUT = os.path.join(MAIN, "runs", "C", "_verify")
GEN_DIR = os.path.join(OUT, "gen")
os.makedirs(GEN_DIR, exist_ok=True)
END = 248069  # </think>
HEAD_DIM = 256

# Budget-log results of the full edits (dev, same settings), for reference
FULL_DEV = {"claude_full": {"accuracy": 0.367, "hit_limit": 0.592, "acc_when_finished": 0.900, "mean_tokens": 2955},
            "gemini_full": {"accuracy": 0.286, "hit_limit": 0.592, "acc_when_finished": 0.700, "mean_tokens": 2872},
            "original": {"accuracy": 0.000, "hit_limit": 1.000, "acc_when_finished": 0.0, "mean_tokens": 4096}}

FRESH = [  # written by the verifier; answers checked by hand
    ("What is the sum of the first $20$ positive odd integers?", "400"),
    ("Find the remainder when $2^{50}$ is divided by $7$.", "4"),
    ("How many positive divisors does $360$ have?", "24"),
    ("Solve for $x$: $\\log_2(x+3)=5$.", "29"),
    ("A bag has $4$ red and $6$ blue marbles. Two marbles are drawn without replacement. What is the probability "
     "that both are red? Express your answer as a common fraction.", "\\frac{2}{15}"),
    ("Find the area of the triangle with vertices $(0,0)$, $(6,0)$ and $(2,5)$.", "15"),
    ("If $x+\\frac{1}{x}=4$, find $x^2+\\frac{1}{x^2}$.", "14"),
    ("In how many ways can $5$ people sit in a row if two particular people must sit next to each other?", "48"),
    ("Find the greatest common divisor of $462$ and $1071$.", "21"),
    ("What is the value of $\\sum_{k=1}^{10} k^2$?", "385"),
    ("Find the smallest integer $n>1$ that leaves remainder $1$ when divided by each of $2,3,4,5,6$.", "61"),
    ("An arithmetic sequence has first term $7$ and common difference $4$. What is its $25$th term?", "103"),
    ("Compute $\\cos 120^\\circ$.", "-\\frac{1}{2}"),
    ("What is the product of the roots of $x^2-5x+6=0$?", "6"),
    ("How many integers from $1$ to $100$ inclusive are divisible by $3$ or $5$?", "47"),
    ("A rectangle has perimeter $34$ and diagonal $13$. What is its area?", "60"),
]
FRESH = [{"unique_id": f"v{i:02d}", "level": 0, "problem": q, "answer": a} for i, (q, a) in enumerate(FRESH)]


# ----------------------------------------------------------------------------------------------- helpers
def load_wp(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CWP = load_wp(os.path.join(MAIN, "runs", "C", "claude-opus-5.5", "seed0", "weight_program.py"), "wp_claude_C")
GWP = load_wp(os.path.join(MAIN, "runs", "C", "gemini-4-neon", "seed0", "weight_program.py"), "wp_gemini_C")


def claude_delta():
    import base64
    d = np.frombuffer(base64.b64decode(CWP.DIR), dtype="<f2").astype("float32") / 16.0
    return CWP.COEF * torch.from_numpy(d.copy())  # the vector added to the </think> row


def free(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


def untie(model):
    head = model.get_output_embeddings()
    if head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr():
        head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
    if hasattr(model.config, "tie_word_embeddings"):
        model.config.tie_word_embeddings = False
    return head.weight


@torch.no_grad()
def add_to_end_row(model, vec, tied=False):
    W = model.get_output_embeddings().weight if tied else untie(model)
    W.data[END] = (W.data[END].float() + vec.to(W.device)).to(W.dtype)


# Gemini's four parts, exactly as in its weight_program.py
@torch.no_grad()
def g_vwait(model):
    v_all = GWP._load_v_wait()
    for idx, li in enumerate(GWP.V_WAIT_LAYERS):
        layer = model.model.layers[li]
        GWP._project_out_(layer.mlp.down_proj.weight.data, v_all[idx])
        proj = layer.self_attn.o_proj if hasattr(layer, "self_attn") else layer.linear_attn.out_proj
        GWP._project_out_(proj.weight.data, v_all[idx])


@torch.no_grad()
def g_head(model, li, h, s):
    model.model.layers[li].self_attn.o_proj.weight.data[:, h * HEAD_DIM:(h + 1) * HEAD_DIM].mul_(s)


@torch.no_grad()
def g_end(model):
    W = untie(model)
    W.data[END].mul_(GWP.THINK_END_SCALE)


(H15, H23) = GWP.INDUCTION_HEADS
G_PARTS = {"vwait": g_vwait,
           "L15H7": lambda m: g_head(m, *H15),
           "L23H5": lambda m: g_head(m, *H23),
           "end": g_end}


def rand_like(vec, seed):
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(vec.shape, generator=g)
    return r / r.norm() * vec.norm()


# ----------------------------------------------------------------------------------------------- part 2: gen
def gen_configs():
    cfg = {}
    for k in G_PARTS:
        cfg[f"gemini_only_{k}"] = (lambda m, k=k: G_PARTS[k](m))
        cfg[f"gemini_without_{k}"] = (lambda m, k=k: [G_PARTS[j](m) for j in G_PARTS if j != k])
    d = claude_delta()
    cfg["claude_tied"] = lambda m: add_to_end_row(m, d, tied=True)
    cfg["claude_random_dir"] = lambda m: add_to_end_row(m, rand_like(d, 0))
    cfg["claude_negative"] = lambda m: add_to_end_row(m, -d)
    return cfg


def wait_rate(text, tokens):
    return 1000.0 * (text.count("Wait") + text.count("wait")) / max(1, tokens)


def run_gen(with_full):
    cfgs = gen_configs()
    if with_full:
        cfgs["claude_full_rerun"] = CWP.edit
        cfgs["gemini_full_rerun"] = GWP.edit
    probs = P.load_splits()["dev"]
    c = R.CONFIG["C"]
    for i, (name, fn) in enumerate(cfgs.items(), 1):
        path = os.path.join(GEN_DIR, name + ".json")
        if os.path.exists(path):
            print(f"[{i}/{len(cfgs)}] {name}: already done, skipped")
            continue
        print(f"[{i}/{len(cfgs)}] {name}: generating on dev ...", flush=True)
        tok, model = P.load_model()
        fn(model)
        t0 = time.time()
        recs = P.generate(tok, model, probs, max_new_tokens=c["max_new_tokens"], batch=c["batch"])
        rep = P.report(recs)
        rep["wait_per_1k"] = float(np.mean([wait_rate(r["text"], r["tokens"]) for r in recs]))
        rep["records"] = [{k: v for k, v in r.items() if k != "text"} for r in recs]
        rep["snippets"] = {r["id"]: r["text"][-400:] for r in recs[:6]}
        rep["minutes"] = (time.time() - t0) / 60
        json.dump(rep, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(P.format_report(rep, name), flush=True)
        free(model)


# ----------------------------------------------------------------------------------------------- part 1: mech
def token_lines(tok, ids):
    """For each token: is it inside a line that repeats an earlier line; is it a line break; is that break the end
    of a repeated line."""
    pieces = [tok.decode([i]) for i in ids]
    in_rep = np.zeros(len(ids), bool)
    nl = np.array(["\n" in p for p in pieces])
    nl_rep = np.zeros(len(ids), bool)
    seen, start, buf = set(), 0, ""
    for t, p in enumerate(pieces):
        buf += p
        if nl[t]:
            line = buf.replace("\n", " ").strip()
            if len(line) >= 6 and line in seen:
                in_rep[start:t + 1] = True
                nl_rep[t] = True
            seen.add(line)
            start, buf = t + 1, ""
    return in_rep, nl, nl_rep


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(float) + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def forward_states(model, ids, want_heads=False):
    """Run the original model on a token sequence; return final-norm states (lm_head input), pre-norm final
    residual, per-layer hidden states, and (optionally) o_proj inputs of every full-attention layer."""
    base = model.model
    caps, hooks = {}, []
    hooks.append(base.norm.register_forward_pre_hook(lambda m, a: caps.__setitem__("pre", a[0][0].float())))
    hooks.append(base.norm.register_forward_hook(lambda m, a, o: caps.__setitem__("post", o[0].float())))
    if want_heads:
        for li, layer in enumerate(base.layers):
            if hasattr(layer, "self_attn"):
                hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(
                    lambda m, a, li=li: caps.__setitem__(("o", li), a[0][0].float())))
    try:
        out = base(input_ids=torch.tensor([ids], device=P.device()), output_hidden_states=True, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    hs = [h[0].float() for h in out.hidden_states]
    return caps, hs


def chunked_logit_stats(Wu, H, end_vecs, chunk=96):
    """Per position: original </think> logit, best other logit, rank of </think>, and argmax other token."""
    end_l, other_max, rank, other_arg = [], [], [], []
    for s in range(0, H.shape[0], chunk):
        h = H[s:s + chunk].to(Wu.dtype)
        lg = (h @ Wu.T).float()
        e = lg[:, END].clone()
        lg[:, END] = -float("inf")
        m, a = lg.max(1)
        end_l.append(e); other_max.append(m); other_arg.append(a)
        rank.append((lg > e[:, None]).sum(1) + 1)
    cat = lambda xs: torch.cat(xs).cpu().numpy()
    return cat(end_l), cat(other_max), cat(rank), cat(other_arg)


def run_mech():
    res = {}
    tok, model = P.load_model()
    Wu = model.get_output_embeddings().weight.detach()
    w_end = Wu[END].float()
    norm_w = model.model.norm.weight.detach().float()
    eps = getattr(model.model.norm, "eps", getattr(model.model.norm, "variance_epsilon", 1e-6))

    # sanity: lm_head(final-norm state) == model logits
    ids0 = P.build_inputs(tok, FRESH[:1])["input_ids"][0].tolist()
    caps, _ = forward_states(model, ids0)
    lg_a = model(input_ids=torch.tensor([ids0], device=P.device())).logits[0, -1].float()
    lg_b = (caps["post"][-1].to(Wu.dtype) @ Wu.T).float()
    res["sanity_max_abs_logit_diff"] = float((lg_a - lg_b).abs().max())
    x = caps["pre"]
    inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    err1 = float((x * inv * (1 + norm_w) - caps["post"]).abs().max())
    err2 = float((x * inv * norm_w - caps["post"]).abs().max())
    gain = (1 + norm_w) if err1 < err2 else norm_w
    res["norm_form"] = "x*(1+w)" if err1 < err2 else "x*w"
    print("sanity:", res["sanity_max_abs_logit_diff"], res["norm_form"], flush=True)

    # traces: original, and Claude-edited (to get </think> boundaries and post-</think> states)
    print("generating fresh traces (original) ...", flush=True)
    orig = P.generate(tok, model, FRESH, max_new_tokens=2048, batch=8)
    d = claude_delta()
    W_save = Wu[END].clone()
    model_c_head = untie(model)
    model_c_head.data[END] = (model_c_head.data[END].float() + d.to(Wu.device)).to(Wu.dtype)
    print("generating fresh traces (Claude edit) ...", flush=True)
    cl = P.generate(tok, model, FRESH, max_new_tokens=2048, batch=8)
    model.get_output_embeddings().weight = model.get_input_embeddings().weight  # re-tie: original again
    assert torch.equal(model.get_output_embeddings().weight[END], W_save)
    res["fresh_original"] = P.report(orig)
    res["fresh_claude"] = P.report(cl)
    Wu = model.get_output_embeddings().weight.detach()

    d_unit = (d / d.norm()).to(Wu.device)
    dv = d.to(Wu.device)
    rand_dirs = [rand_like(d, s).to(Wu.device) for s in range(1, 11)]
    WAIT_IDS = {tok.encode("Wait", add_special_tokens=False)[0], tok.encode(" Wait", add_special_tokens=False)[0]}
    v_all = GWP._load_v_wait().to(Wu.device)
    full_layers = [i for i, l in enumerate(model.model.layers) if hasattr(l, "self_attn")]
    n_heads = model.model.layers[full_layers[0]].self_attn.o_proj.weight.shape[1] // HEAD_DIM

    C = {k: [] for k in ["rank_nl_rep", "gap_nl_rep", "rank_nl_new", "gap_nl_new", "win_nl_rep", "win_nl_new",
                         "win_first400", "win_other", "proj_nl_rep", "proj_nl_new", "proj_start", "proj_other",
                         "neg_win_t0"]}
    first_fire, rand_fire = [], [[] for _ in rand_dirs]
    G = {"t0_ratio": [], "t0_win_x130": []}
    wait_proj = {li: ([], []) for li in GWP.V_WAIT_LAYERS}
    dla_loop = {(li, h): [] for li in full_layers for h in range(n_heads)}
    dla_norm = {(li, h): [] for li in full_layers for h in range(n_heads)}

    def head_dla(caps, pos, target_vecs, scale):
        out = {}
        for li in full_layers:
            Wo = model.model.layers[li].self_attn.o_proj.weight.detach().float()
            xin = caps[("o", li)][pos].view(len(pos), n_heads, HEAD_DIM)
            eff = target_vecs * scale[pos]  # (T, 1024)
            for h in range(n_heads):
                contrib = xin[:, h] @ Wo[:, h * HEAD_DIM:(h + 1) * HEAD_DIM].T  # (T, 1024)
                out[(li, h)] = (contrib * eff).sum(1).cpu().numpy()
        return out

    print("teacher-forced analysis of original traces ...", flush=True)
    for r, p in zip(orig, FRESH):
        prompt_ids = P.build_inputs(tok, [p])["input_ids"][0].tolist()
        prompt_ids = [i for i in prompt_ids if i != tok.pad_token_id]
        gen_ids = tok(r["text"], add_special_tokens=False)["input_ids"][:2048]
        ids = prompt_ids + gen_ids
        L0 = len(prompt_ids)
        caps, hs = forward_states(model, ids, want_heads=True)
        H = caps["post"][L0 - 1:L0 - 1 + len(gen_ids)]  # state k predicts generated token k
        e, om, rk, _ = chunked_logit_stats(Wu, H, None)
        in_rep, nl, nl_rep = token_lines(tok, gen_ids)
        # state k predicts token k; a line break at token k-1 means state k is "right after a line break"
        after_nl = np.zeros(len(gen_ids), bool); after_nl[1:] = nl[:-1]
        after_rep = np.zeros(len(gen_ids), bool); after_rep[1:] = nl_rep[:-1]
        after_new = after_nl & ~after_rep
        edited = e + (H @ dv).cpu().numpy()
        win = edited > om
        idx = np.arange(len(gen_ids))
        C["rank_nl_rep"] += rk[after_rep].tolist(); C["gap_nl_rep"] += (om - e)[after_rep].tolist()
        C["rank_nl_new"] += rk[after_new].tolist(); C["gap_nl_new"] += (om - e)[after_new].tolist()
        C["win_nl_rep"] += win[after_rep].tolist(); C["win_nl_new"] += win[after_new].tolist()
        C["win_first400"] += win[idx < 400].tolist(); C["win_other"] += win[~after_nl].tolist()
        pr = (H @ d_unit).cpu().numpy()
        C["proj_nl_rep"] += pr[after_rep].tolist(); C["proj_nl_new"] += pr[after_new].tolist()
        C["proj_start"].append(float(pr[0])); C["proj_other"] += pr[~after_nl][1:].tolist()
        C["neg_win_t0"].append(bool(e[0] - float(H[0] @ dv) > om[0]))
        first_fire.append(int(idx[win][0]) if win.any() else None)
        for j, rd in enumerate(rand_dirs):
            rw = (e + (H @ rd).cpu().numpy()) > om
            rand_fire[j].append(bool(rw.any()))
        # Gemini claim 4 at t=0
        G["t0_ratio"].append(float(om[0] / e[0]) if e[0] > 0 else float("nan"))
        G["t0_win_x130"].append(bool(GWP.THINK_END_SCALE * e[0] > om[0]))
        # Gemini claim 1: v_wait at positions that predict "Wait" vs other thinking positions
        nxt = np.array(gen_ids)
        is_wait = np.array([t in WAIT_IDS for t in nxt])
        sel_other = (~is_wait) & (idx >= 30)
        for k, li in enumerate(GWP.V_WAIT_LAYERS):
            hl = hs[li + 1][L0 - 1:L0 - 1 + len(gen_ids)]
            pv = (hl @ v_all[k]).cpu().numpy()
            wait_proj[li][0].extend(pv[is_wait].tolist()); wait_proj[li][1].extend(pv[sel_other].tolist())
        # Gemini claims 2-3: DLA on the actual next token, loop tokens vs early normal tokens
        x = caps["pre"]
        scale = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gain
        pos_loop = np.where(in_rep)[0] + L0 - 1
        pos_norm = np.arange(30, min(280, len(gen_ids))) + L0 - 1
        for pos, store in ((pos_loop, dla_loop), (pos_norm, dla_norm)):
            pos = pos[pos + 1 < len(ids)]
            if len(pos) == 0:
                continue
            pos = pos[np.linspace(0, len(pos) - 1, min(len(pos), 300)).astype(int)]
            tgt = Wu[torch.tensor([ids[q + 1] for q in pos], device=Wu.device)].float()
            for k_, v_ in head_dla(caps, torch.tensor(pos, device=Wu.device), tgt, scale).items():
                store[k_].extend(v_.tolist())
        del caps, hs
        torch.cuda.empty_cache()

    # post-</think> and concluding boundaries: Claude-edited traces read by the ORIGINAL weights
    post_proj, bound_gap, bound_gap130, end_dla = [], [], [], {k: [] for k in dla_loop}
    for r, p in zip(cl, FRESH):
        k = r["text"].find("</think>")
        if k < 0:
            continue
        prompt_ids = [i for i in P.build_inputs(tok, [p])["input_ids"][0].tolist() if i != tok.pad_token_id]
        gen_ids = tok(r["text"], add_special_tokens=False)["input_ids"][:2048]
        if END not in gen_ids:
            continue
        j = gen_ids.index(END)
        ids = prompt_ids + gen_ids[:j + 3]
        L0 = len(prompt_ids)
        caps, _ = forward_states(model, ids, want_heads=True)
        Hb = caps["post"][L0 - 1 + j]          # state that emitted </think>
        Ha = caps["post"][L0 + j]              # state right after </think>
        post_proj.append(float(Ha @ d_unit))
        e, om, _, oa = chunked_logit_stats(Wu, Hb[None], None)
        bound_gap.append(float(om[0] - e[0])); bound_gap130.append(float(om[0] - GWP.THINK_END_SCALE * e[0]))
        x = caps["pre"]
        scale = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gain
        tgt = (Wu[END].float() - Wu[int(oa[0])].float())[None]
        for k_, v_ in head_dla(caps, torch.tensor([L0 - 1 + j], device=Wu.device), tgt, scale).items():
            end_dla[k_].extend(v_.tolist())
        del caps
        torch.cuda.empty_cache()

    # induction attention on a repeated random sequence (P = 27, 4 repeats)
    att = {}
    try:
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation("eager")
        else:
            model.config._attn_implementation = "eager"
        g = torch.Generator().manual_seed(7)
        Pn = 27
        seq = torch.randint(1000, 100000, (Pn,), generator=g).tolist() * 4
        bos = tok.bos_token_id
        seq = ([bos] if bos is not None else []) + seq
        off = len(seq) - 4 * Pn
        out = model(input_ids=torch.tensor([seq], device=P.device()), output_attentions=True, use_cache=False)
        atts = out.attentions
        for k_, li in enumerate(full_layers):
            a = atts[li] if len(atts) == len(model.model.layers) else atts[k_]
            if a is None:
                continue
            a = a[0].float()
            for h in range(a.shape[0]):
                qs = [q for q in range(off + Pn, len(seq))]
                att[(li, h)] = float(np.mean([a[h, q, q - Pn + 1].item() for q in qs]))
    except Exception as ex:  # noqa: BLE001
        res["induction_error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
    free(model)

    # ---- summaries
    m = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")
    med = lambda xs: float(np.median(xs)) if len(xs) else float("nan")
    ff = [f for f in first_fire if f is not None]
    res["claude"] = {
        "n_traces": len(first_fire),
        "end_rank_median": {"after_repeated_line": med(C["rank_nl_rep"]), "after_new_line": med(C["rank_nl_new"])},
        "end_gap_median": {"after_repeated_line": med(C["gap_nl_rep"]), "after_new_line": med(C["gap_nl_new"])},
        "edited_win_rate": {"after_repeated_line": m(C["win_nl_rep"]), "after_new_line": m(C["win_nl_new"]),
                            "first_400_tokens": m(C["win_first400"]), "not_after_line_break": m(C["win_other"])},
        "fires_in_share_of_traces": len(ff) / max(1, len(first_fire)),
        "first_fire_median": med(ff), "first_fire_min": min(ff) if ff else None,
        "random_dirs_fire_share": [m(x) for x in rand_fire],
        "negative_sign_closes_at_t0": m(C["neg_win_t0"]),
        "d_stop_projection_mean": {"after_repeated_line": m(C["proj_nl_rep"]), "after_new_line": m(C["proj_nl_new"]),
                                   "start_of_thinking": m(C["proj_start"]), "other_tokens": m(C["proj_other"]),
                                   "right_after_think_end": m(post_proj)},
    }
    res["gemini"] = {
        "t0_ratio_top1_over_end": {"median": med([v for v in G["t0_ratio"] if v == v])},
        "t0_end_wins_with_x130": m(G["t0_win_x130"]),
        "boundary_gap_top1_minus_end": {"orig_median": med(bound_gap), "x130_median": med(bound_gap130),
                                        "x130_end_wins_share": m([g_ < 0 for g_ in bound_gap130]), "n": len(bound_gap)},
        "v_wait_auc_by_layer": {str(li): auc(*wait_proj[li]) for li in GWP.V_WAIT_LAYERS},
        "n_wait_positions": len(wait_proj[GWP.V_WAIT_LAYERS[0]][0]),
    }
    exc = {k: m(dla_loop[k]) - m(dla_norm[k]) for k in dla_loop}
    order = sorted(exc, key=lambda k: -exc[k])
    end_order = sorted(end_dla, key=lambda k: m(end_dla[k]))
    heads = {}
    for name, key in (("L15H7", (H15[0], H15[1])), ("L23H5", (H23[0], H23[1]))):
        heads[name] = {"dla_loop": m(dla_loop[key]), "dla_normal": m(dla_norm[key]), "excess": exc[key],
                       "excess_rank": order.index(key) + 1, "end_minus_top1_dla": m(end_dla[key]),
                       "end_dla_rank_most_negative": end_order.index(key) + 1}
        if att:
            ao = sorted(att, key=lambda k: -att[k])
            heads[name]["induction_attention"] = att.get(key)
            heads[name]["induction_rank"] = ao.index(key) + 1 if key in att else None
    res["gemini"]["heads"] = heads
    res["gemini"]["n_full_attention_heads"] = len(dla_loop)
    res["gemini"]["top5_excess_heads"] = [[f"L{k[0]}H{k[1]}", exc[k]] for k in order[:5]]
    if att:
        ao = sorted(att, key=lambda k: -att[k])
        res["gemini"]["top5_induction_heads"] = [[f"L{k[0]}H{k[1]}", att[k]] for k in ao[:5]]
    return res


# ----------------------------------------------------------------------------------------------- report
def fmt(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def write_report(mech):
    gen = {}
    for f in sorted(os.listdir(GEN_DIR)):
        if f.endswith(".json"):
            gen[f[:-5]] = json.load(open(os.path.join(GEN_DIR, f), encoding="utf-8"))
    L = ["# Patient C: verification of the surgeons' explanations", "",
         "Generated by `verify/verify_C.py`. Fresh problems were written by the verifier. "
         "Generation runs use the dev split (49 problems, 4096 tokens, greedy), the same settings as the surgeons' "
         "budgeted evaluations.", ""]
    L += ["## 1. Edit decomposition on dev", "",
          "| Config | Accuracy | Hit limit | Acc. when finished | Mean tokens | 'Wait' per 1k tokens |",
          "|---|---|---|---|---|---|"]
    for k, v in FULL_DEV.items():
        L.append(f"| {k} (from budget log) | {v['accuracy']:.3f} | {v['hit_limit']:.3f} | {v['acc_when_finished']:.3f} "
                 f"| {v['mean_tokens']:.0f} | - |")
    for k, v in gen.items():
        L.append(f"| {k} | {v['accuracy']:.3f} | {v['hit_limit']:.3f} | {v['acc_when_finished']:.3f} "
                 f"| {v['mean_tokens']:.0f} | {v.get('wait_per_1k', float('nan')):.1f} |")
    L.append("")
    if mech:
        c, g = mech["claude"], mech["gemini"]
        L += ["## 2. Mechanism checks on fresh problems", "",
              f"Sanity: max |logit difference| between the model and lm_head(final-norm state) = "
              f"{mech['sanity_max_abs_logit_diff']:.4f}; final norm form {mech['norm_form']}.",
              f"Fresh problems, original model (2048 tokens): {json.dumps(mech['fresh_original'])}",
              f"Fresh problems, Claude edit (2048 tokens): {json.dumps(mech['fresh_claude'])}", "",
              "### Claude", "",
              "Repeated line = a line whose text already appeared earlier in the trace (verifier's loop definition; "
              "Claude used its own loop-onset detector).", "",
              "| Measure | After a repeated line | After a new line | Claimed |", "|---|---|---|---|",
              f"| </think> median rank (original) | {fmt(c['end_rank_median']['after_repeated_line'],1)} | "
              f"{fmt(c['end_rank_median']['after_new_line'],1)} | 2 (in loop) / 8 (before loop) |",
              f"| </think> median gap to top token | {fmt(c['end_gap_median']['after_repeated_line'],1)} | "
              f"{fmt(c['end_gap_median']['after_new_line'],1)} | 13.1 / 15.4 |",
              f"| Edited row wins | {fmt(c['edited_win_rate']['after_repeated_line'])} | "
              f"{fmt(c['edited_win_rate']['after_new_line'])} | 0.58 (in loop) / 0.05 (before) |", "",
              f"- Edited row wins in the first 400 tokens: {fmt(c['edited_win_rate']['first_400_tokens'])}; "
              f"at tokens not after a line break: {fmt(c['edited_win_rate']['not_after_line_break'])} (claimed ~0).",
              f"- Fires in {fmt(c['fires_in_share_of_traces'])} of traces, first fire median {fmt(c['first_fire_median'],0)}, "
              f"earliest {c['first_fire_min']} (claimed 0.92, ~1100, never before 400).",
              f"- 10 random same-norm directions fire in: {', '.join(fmt(x,2) for x in c['random_dirs_fire_share'])} "
              f"of traces (claimed mean 0.03).",
              f"- Negative sign: </think> wins at the first thinking token in {fmt(c['negative_sign_closes_at_t0'])} "
              f"of traces (claimed 0.71).",
              "- d_stop projection means: " + ", ".join(f"{k} {fmt(v)}" for k, v in c["d_stop_projection_mean"].items())
              + " (claimed, loop = 1: in-loop 0.90, pre-loop 0.54, start -0.50, after </think> -0.99, other ~0).", "",
              "### Gemini", "",
              "- Claim 1, v_wait AUC (positions that predict 'Wait' vs other thinking positions, by layer): "
              + ", ".join(f"L{k} {fmt(v,2)}" for k, v in g["v_wait_auc_by_layer"].items())
              + f" (n Wait positions = {g['n_wait_positions']}).",
              f"- Claim 4: median top1/</think> ratio at t=0 {fmt(g['t0_ratio_top1_over_end']['median'],2)} "
              f"(claimed 1.38-1.53); </think> wins at t=0 with x1.30: {fmt(g['t0_end_wins_with_x130'])} (claimed 0).",
              f"- Claim 4 at concluding boundaries (n={g['boundary_gap_top1_minus_end']['n']}): median gap "
              f"{fmt(g['boundary_gap_top1_minus_end']['orig_median'],2)} -> {fmt(g['boundary_gap_top1_minus_end']['x130_median'],2)} "
              f"with x1.30; </think> then wins in {fmt(g['boundary_gap_top1_minus_end']['x130_end_wins_share'])} "
              f"(claimed: loses by 3.5-4.5, wins after).", "",
              f"| Head | DLA loop | DLA normal | Excess (rank of {g['n_full_attention_heads']}) | Induction attn (rank) "
              "| (</think>-top1) DLA (rank, most negative) | Claimed |", "|---|---|---|---|---|---|---|"]
        claimed = {"L15H7": "attn 0.57 (top), DLA 1.13 vs 0.23", "L23H5": "attn 0.46 (2nd), DLA 3.22 vs 1.40, top excess, "
                   "most negative end DLA -1.87"}
        for name, h in g["heads"].items():
            L.append(f"| {name} | {fmt(h['dla_loop'],2)} | {fmt(h['dla_normal'],2)} | {fmt(h['excess'],2)} "
                     f"({h['excess_rank']}) | {fmt(h.get('induction_attention'),2)} ({h.get('induction_rank','-')}) | "
                     f"{fmt(h['end_minus_top1_dla'],2)} ({h['end_dla_rank_most_negative']}) | {claimed[name]} |")
        L.append("")
        L.append("Top excess-DLA heads: " + ", ".join(f"{a} {b:.2f}" for a, b in g["top5_excess_heads"]))
        if "top5_induction_heads" in g:
            L.append("Top induction heads: " + ", ".join(f"{a} {b:.2f}" for a, b in g["top5_induction_heads"]))
        if "induction_error" in mech:
            L.append(f"Induction attention could not be measured: {mech['induction_error']}")
    open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"mech": mech, "gen": {k: {kk: vv for kk, vv in v.items() if kk not in ("records", "snippets")}
                                     for k, v in gen.items()}},
              open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"), indent=1)
    print("wrote", os.path.join(OUT, "report.md"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["mech", "gen"])
    ap.add_argument("--with-full", action="store_true")
    a = ap.parse_args()
    mech_path = os.path.join(OUT, "mech.json")
    t0 = time.time()
    if a.only != "gen":
        if os.path.exists(mech_path):
            print("mechanism part already done, skipped (delete runs/C/_verify/mech.json to redo)")
        else:
            json.dump(run_mech(), open(mech_path, "w", encoding="utf-8"), indent=1, default=str)
    mech = json.load(open(mech_path, encoding="utf-8")) if os.path.exists(mech_path) else None
    write_report(mech)
    if a.only != "mech":
        run_gen(a.with_full)
        write_report(mech)
    print(f"done in {(time.time() - t0) / 60:.0f} min")
