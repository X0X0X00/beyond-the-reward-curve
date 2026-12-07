"""Stage-wise cost model Y_s = alpha_s * W_s + beta_s, fitted on measured steps of smaller models,
frozen predictions for a larger one, and scoring once the larger model has run.

  # 1. fit on 0.6B (steps.csv from summarize_runs.py)
  python scripts/cost_model.py fit     --steps results/0.6b/steps.csv --out results/model_0.6b.json
  # 2. freeze predictions for every 1.7B configuration, BEFORE anyone looks at 1.7B results;
  #    keep both files unchanged
  python scripts/cost_model.py predict --model results/model_0.6b.json --runs results/0.6b/runs.csv --target 1.7b \
                                       --out results/predictions_1.7b.csv
  # 3. after the 1.7B runs: score the frozen predictions (and the conditional variant, with measured 1.7B tokens)
  python scripts/cost_model.py score   --model results/model_0.6b.json --pred results/predictions_1.7b.csv \
                                       --steps results/1.7b/steps.csv

Work W_s per stage, per step, from the architecture (Qwen3 config) and the step's token counts:
  forward FLOPs F(T, L) = (2 N_nonembed + 2 V d) T + 2 n_layer d_attn T L     (T tokens, L mean sequence length)
  gen            F(attempted prompt + response tokens)        vLLM rollout, all generation rounds of the step
  reward         number of generated responses                 math_verify on CPU; does not depend on the model
  old_log_prob   F(accepted tokens)                             actor forward
  values         F(accepted tokens)                             critic forward (PPO)
  update_actor   4 F(accepted tokens)                           forward + backward + recompute (grad checkpointing)
  update_critic  4 F(accepted tokens)                           (PPO)
  update_weights parameter bytes (bf16)                         actor -> vLLM weight sync
  adv, other     constant                                       other = step time - sum of the stages above
With a single fitting size the intercept cannot be told apart from per-step costs that grow with the model (CPU
offload of parameters and optimizer state, vLLM wake-up). `predict` therefore writes two variants: `const` keeps
beta_s as fitted, `scaled` multiplies beta_s by N_target / N_source for model-dependent stages. The primary prediction
is `scaled`; both are frozen, and `score` reports both, plus a linear-in-parameters baseline.
"""

import argparse
import csv
import datetime
import hashlib
import json
import math
import statistics as st

import numpy as np

# Qwen3-*-Base configs (config.json on Hugging Face); check against your downloaded config.json with --config.
ARCH = {
    "0.6b": dict(hidden=1024, inter=3072, layers=28, heads=16, kv_heads=8, head_dim=128, vocab=151936, tied=True),
    "1.7b": dict(hidden=2048, inter=6144, layers=28, heads=16, kv_heads=8, head_dim=128, vocab=151936, tied=True),
    "4b": dict(hidden=2560, inter=9728, layers=36, heads=32, kv_heads=8, head_dim=128, vocab=151936, tied=True),
    "8b": dict(hidden=4096, inter=12288, layers=36, heads=32, kv_heads=8, head_dim=128, vocab=151936, tied=False),
}
STAGES = ["gen", "reward", "old_log_prob", "values", "update_actor", "update_critic", "update_weights", "adv", "other"]
SIZE_DEPENDENT = {"gen", "old_log_prob", "values", "update_actor", "update_critic", "update_weights"}
CRITIC_STAGES = {"values", "update_critic"}


def arch_numbers(a):
    d, hd = a["hidden"], a["head_dim"]
    attn = d * a["heads"] * hd * 2 + d * a["kv_heads"] * hd * 2      # q, o + k, v
    mlp = 3 * d * a["inter"]
    nonembed = a["layers"] * (attn + mlp)
    embed = a["vocab"] * d * (1 if a["tied"] else 2)
    return {"n_nonembed": nonembed, "n_total": nonembed + embed, "d_attn": a["heads"] * hd,
            "layers": a["layers"], "vocab": a["vocab"], "hidden": d}


def fwd_flops(arch, tokens, mean_len):
    return (2 * arch["n_nonembed"] + 2 * arch["vocab"] * arch["hidden"]) * tokens \
        + 2 * arch["layers"] * arch["d_attn"] * tokens * mean_len


def fl(x):
    return float(x) if x not in (None, "") else None


def work(stage, row, arch):
    """W_s for one step (a dict with summarize_runs.py column names)."""
    p_len, r_len = fl(row.get("prompt_len_mean")) or 0.0, fl(row.get("resp_len_mean")) or 0.0
    L = p_len + r_len
    att = (fl(row.get("tok_att_prompt")) or 0.0) + (fl(row.get("tok_att_resp")) or 0.0)
    acc = (fl(row.get("tok_acc_prompt")) or 0.0) + (fl(row.get("tok_acc_resp")) or 0.0)
    if stage == "gen":
        return fwd_flops(arch, att, L) / 1e15
    if stage == "reward":
        return (fl(row.get("gen_responses")) or 0.0) / 1e3
    if stage in ("old_log_prob", "values"):
        return fwd_flops(arch, acc, L) / 1e15
    if stage in ("update_actor", "update_critic"):
        return 4 * fwd_flops(arch, acc, L) / 1e15
    if stage == "update_weights":
        return 2 * arch["n_total"] / 1e9
    return 0.0   # adv, other: intercept only


def measured(stage, row):
    if stage == "other":
        parts = sum(fl(row.get(f"t_{s}")) or 0.0 for s in STAGES if s != "other")
        return (fl(row["t_step_net"]) or 0.0) - parts
    return fl(row.get(f"t_{stage}")) or 0.0


def applies(stage, algo):
    return stage not in CRITIC_STAGES or algo == "ppo"


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def get_arch(size, config_paths):
    a = dict(ARCH[size])
    for spec in config_paths or []:
        s, path = spec.split("=", 1)
        if s == size:
            c = json.load(open(path))
            a.update(hidden=c["hidden_size"], inter=c["intermediate_size"], layers=c["num_hidden_layers"],
                     heads=c["num_attention_heads"], kv_heads=c["num_key_value_heads"],
                     head_dim=c.get("head_dim", c["hidden_size"] // c["num_attention_heads"]),
                     vocab=c["vocab_size"], tied=c.get("tie_word_embeddings", False))
    return arch_numbers(a)


def fit_stage(W, Y):
    """OLS with alpha >= 0; a stage without work variation (or a negative slope) gets alpha = 0, beta = mean."""
    W, Y = np.asarray(W, float), np.asarray(Y, float)
    if len(Y) == 0:
        return 0.0, 0.0
    if np.ptp(W) > 0:
        A = np.column_stack([W, np.ones_like(W)])
        (a, b), *_ = np.linalg.lstsq(A, Y, rcond=None)
        if a >= 0:
            return float(a), float(b)
    return 0.0, float(Y.mean())


def predict_step(model, row, arch, size_ratio, variant):
    out = {}
    for s in STAGES:
        if not applies(s, row["algo"]):
            continue
        c = model["stages"][s]
        beta = c["beta"] * (size_ratio if variant == "scaled" and s in SIZE_DEPENDENT else 1.0)
        out[s] = c["alpha"] * work(s, row, arch) + beta
    out["total"] = sum(out.values())
    return out


def cmd_fit(args):
    rows = [r for path in args.steps for r in read_csv(path) if r["steady"] == "1" and r["sched"] in args.sched]
    if not rows:
        raise SystemExit("no steady steps found")
    archs = {s: get_arch(s, args.config) for s in {r["size"] for r in rows}}
    model = {"created": datetime.datetime.now().isoformat(timespec="seconds"),
             "fit_sizes": sorted(archs), "sched": args.sched, "n_steps": len(rows),
             "n_total_params": {s: a["n_total"] for s, a in archs.items()}, "stages": {}}
    print(f"fit on {len(rows)} steady steps, sizes {sorted(archs)}, schedulers {args.sched}\n")
    print(f"{'stage':15s} {'alpha':>11s} {'beta (s)':>9s} {'mean Y (s)':>10s} {'R2':>6s} {'MAPE':>6s}")
    for s in STAGES:
        rs = [r for r in rows if applies(s, r["algo"])]
        W = [work(s, r, archs[r["size"]]) for r in rs]
        Y = [measured(s, r) for r in rs]
        a, b = fit_stage(W, Y)
        pred = [a * w + b for w in W]
        ybar = st.fmean(Y) if Y else 0.0
        ss_res = sum((y - p) ** 2 for y, p in zip(Y, pred))
        ss_tot = sum((y - ybar) ** 2 for y in Y)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        mape = st.fmean([abs(p - y) / y for y, p in zip(Y, pred) if y > 0.5]) if any(y > 0.5 for y in Y) else float("nan")
        model["stages"][s] = {"alpha": a, "beta": b, "n": len(rs), "mean_y": ybar, "r2": r2, "mape": mape}
        print(f"{s:15s} {a:11.4g} {b:9.3g} {ybar:10.3g} {r2:6.3f} {mape:6.1%}")

    # leave-one-run-out error of the predicted mean step time (in-size generalization across configs)
    runs = sorted({r["run"] for r in rows})
    errs = {}
    for held in runs:
        train = [r for r in rows if r["run"] != held]
        test = [r for r in rows if r["run"] == held]
        m = {"stages": {}}
        for s in STAGES:
            rs = [r for r in train if applies(s, r["algo"])]
            a, b = fit_stage([work(s, r, archs[r["size"]]) for r in rs], [measured(s, r) for r in rs])
            m["stages"][s] = {"alpha": a, "beta": b}
        pred = st.fmean([predict_step(m, r, archs[r["size"]], 1.0, "const")["total"] for r in test])
        act = st.fmean([fl(r["t_step_net"]) for r in test])
        errs[held] = (pred - act) / act
    model["loro_rel_err"] = errs
    print("\nleave-one-run-out relative error of mean s/step:")
    for k, e in errs.items():
        print(f"  {k:28s} {e:+.1%}")
    print(f"  mean |error| {st.fmean(abs(e) for e in errs.values()):.1%}")
    with open(args.out, "w") as f:
        json.dump(model, f, indent=1)
    print(f"\nwrote {args.out}")


def run_rows(path, sched):
    return [r for r in read_csv(path) if r["sched"] in sched]


def cmd_predict(args):
    model = json.load(open(args.model))
    src_size = model["fit_sizes"][-1]   # token counts and the baseline come from the largest fitted size
    tgt = get_arch(args.target, args.config)
    src_total = model["n_total_params"][src_size]
    ratio = tgt["n_total"] / src_total
    out = []
    for r in run_rows(args.runs, model["sched"]):
        if r["size"] != src_size:
            continue
        # pre-prediction: the target is assumed to generate the source size's token counts for the same config
        row = dict(r)
        row["t_step_net"] = r["s_per_step"]
        for k in ("tok_att_prompt", "tok_acc_prompt"):
            row.setdefault(k, "")
        # runs.csv keeps per-step means of response tokens; rebuild prompt tokens from lengths
        bsz = int(r["p"]) * int(r["n"])
        rounds = fl(r.get("gen_rounds")) or 1.0
        plen = fl(r.get("prompt_len_mean")) or 0.0
        row.update(tok_att_prompt=plen * bsz * rounds, tok_acc_prompt=plen * bsz,
                   gen_responses=bsz * rounds)
        steps = 100 if r["core"] == "1" else 50
        name = r["run"].replace(src_size, args.target, 1)
        rec = {"run": name, "size": args.target, "algo": r["algo"], "sched": r["sched"], "variant": r["variant"],
               "core": r["core"], "updates": steps}
        for variant in ("scaled", "const"):
            p = predict_step(model, row, tgt, ratio, variant)
            rec[f"pred_{variant}_s_per_step"] = p["total"]
            for s, v in p.items():
                if s != "total":
                    rec[f"pred_{variant}_{s}"] = v
            rec[f"pred_{variant}_train_hours"] = p["total"] * steps / 3600
        rec["baseline_linear_params_s_per_step"] = fl(r["s_per_step"]) * ratio
        rec["source_s_per_step"] = fl(r["s_per_step"])
        out.append(rec)
    cols = list(out[0].keys())
    for rec in out[1:]:
        cols += [k for k in rec if k not in cols]   # PPO rows add the critic stages
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(out)
    digest = hashlib.sha256(open(args.out, "rb").read() + open(args.model, "rb").read()).hexdigest()
    freeze = {"frozen_at": datetime.datetime.now().isoformat(timespec="seconds"), "target": args.target,
              "model_file": args.model, "predictions_file": args.out, "sha256(predictions+model)": digest}
    with open(args.out + ".freeze.json", "w") as f:
        json.dump(freeze, f, indent=1)
    print(f"{len(out)} predictions for {args.target} (N ratio {ratio:.2f}) -> {args.out}")
    print(f"freeze record -> {args.out}.freeze.json  (share both files before looking at {args.target} results)")
    for rec in out:
        if rec["core"] == "1" and rec["variant"] == "s1":
            print(f"  {rec['run']:28s} scaled {rec['pred_scaled_s_per_step']:7.1f}  const "
                  f"{rec['pred_const_s_per_step']:7.1f}  linear-N {rec['baseline_linear_params_s_per_step']:7.1f} s/step")


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = st.fmean(rx), st.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def cmd_score(args):
    model = json.load(open(args.model))
    preds = {r["run"]: r for r in read_csv(args.pred)}
    steps = [r for r in read_csv(args.steps) if r["steady"] == "1" and r["run"] in preds]
    if not steps:
        raise SystemExit("no steady steps of predicted runs found")
    size = steps[0]["size"]
    tgt = get_arch(size, args.config)
    ratio = tgt["n_total"] / model["n_total_params"][model["fit_sizes"][-1]]
    by_run = {}
    for r in steps:
        by_run.setdefault(r["run"], []).append(r)
    rows = []
    for run, rs in sorted(by_run.items()):
        p = preds[run]
        act = st.fmean([fl(r["t_step_net"]) for r in rs])
        cond = st.fmean([predict_step(model, r, tgt, ratio, "scaled")["total"] for r in rs])
        rows.append({"run": run, "algo": p["algo"], "sched": p["sched"], "actual": act,
                     "scaled": fl(p["pred_scaled_s_per_step"]), "const": fl(p["pred_const_s_per_step"]),
                     "linear_N": fl(p["baseline_linear_params_s_per_step"]), "conditional": cond})
    print(f"{'run':28s} {'actual':>7s} {'scaled':>7s} {'const':>7s} {'lin-N':>7s} {'cond':>7s}   (s/step)")
    for r in rows:
        print(f"{r['run']:28s} {r['actual']:7.1f} {r['scaled']:7.1f} {r['const']:7.1f} {r['linear_N']:7.1f} "
              f"{r['conditional']:7.1f}")
    act = [r["actual"] for r in rows]
    print(f"\n{'predictor':12s} {'mean |rel err|':>15s} {'max |rel err|':>14s} {'Spearman':>9s}")
    for k in ("scaled", "const", "linear_N", "conditional"):
        e = [abs(r[k] - r["actual"]) / r["actual"] for r in rows]
        print(f"{k:12s} {st.fmean(e):15.1%} {max(e):14.1%} {spearman([r[k] for r in rows], act):9.3f}")
    print("\nscaled/const/linear_N are the frozen pre-predictions; conditional re-uses the frozen model with the "
          "measured target token counts, so its error is the cost model's alone (no length prediction).")
    # scheduler speedup error: tail/sorted vs sync of the same algorithm and variant
    key = lambda r: (r["algo"], r["run"].split("-")[-1])
    sync = {key(r): r for r in rows if r["sched"] == "sync"}
    sp = [(r, sync[key(r)]) for r in rows if r["sched"] != "sync" and key(r) in sync]
    if sp:
        print("\nscheduler speedup (sync s/step / sched s/step):")
        for r, s in sp:
            a, pr = s["actual"] / r["actual"], s["scaled"] / r["scaled"]
            print(f"  {r['run']:28s} actual {a:5.2f}x  predicted {pr:5.2f}x  error {pr - a:+.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--steps", action="append", required=True, help="steps.csv (repeat to fit several sizes)")
    f.add_argument("--sched", nargs="+", default=["sync", "tail", "sorted"])
    f.add_argument("--out", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--runs", required=True, help="runs.csv of the largest fitted size (token counts, baseline)")
    p.add_argument("--target", required=True, choices=sorted(ARCH))
    p.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--pred", required=True)
    s.add_argument("--steps", required=True, help="steps.csv of the target size")
    for x in (f, p, s):
        x.add_argument("--config", action="append", help="SIZE=path/to/config.json to override the built-in arch")
    args = ap.parse_args()
    {"fit": cmd_fit, "predict": cmd_predict, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
