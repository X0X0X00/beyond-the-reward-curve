"""Summarize Scaling-RL run directories into per-step and per-run tables, plus the Q1 algorithm comparison.

Reads what scripts/run_0.6b.sh writes to $OUT_BASE/<GRPO|PPO|DAPO>/<run>/:
  metrics.<attempt>.jsonl   verl FileLogger, one {"step": N, "data": {...}} line per step
  eval_math500/summary.json MATH-500 accuracy (core runs)
  DONE / CAPHIT             run status

  python scripts/summarize_runs.py --out-base outputs --size 0.6b --outdir results/0.6b

Writes <outdir>/steps.csv (one row per logged training step, `steady` marks steady-state steps), <outdir>/runs.csv
(one row per run) and <outdir>/q1_table.md (core runs, mean +- std over seeds per algorithm x scheduler).

Steady state: the first 2 steps of every launch attempt are dropped (cold start, also after a resume), and so are
steps whose update_weights time exceeds max(10 s, 5 x median) (weight-sync stalls). Step time excludes checkpoint
saving (it is inside verl's step timer); validation is outside it already.
Only numpy and the standard library are needed.
"""

import argparse
import csv
import glob
import json
import os
import re
import statistics as st

STAGES = ["gen", "reward", "old_log_prob", "ref", "values", "adv", "update_critic", "update_actor",
          "update_weights", "save_checkpoint", "step"]
EXTRA_KEYS = {
    "tok_att_resp": "tokens/attempted_response",
    "tok_acc_resp": "tokens/accepted_response",
    "tok_att_prompt": "tokens/attempted_prompt",
    "tok_acc_prompt": "tokens/accepted_prompt",
    "gen_rounds": "dapo/gen_rounds",
    "gen_responses": "dapo/gen_responses",
    "acceptance_rate": "dapo/acceptance_rate",
    "resp_len_mean": "response_length/mean",
    "resp_clip_ratio": "response_length/clip_ratio",
    "prompt_len_mean": "prompt_length/mean",
    # verl 0.9.1 logs worker memory per role (actor/..., critic/...); older layouts used the bare perf/ keys
    "mem_alloc_gb": ("actor/perf/max_memory_allocated_gb", "perf/max_memory_allocated_gb"),
    "mem_reserved_gb": ("actor/perf/max_memory_reserved_gb", "perf/max_memory_reserved_gb"),
    "critic_mem_alloc_gb": ("critic/perf/max_memory_allocated_gb",),
    "cpu_mem_gb": ("actor/perf/cpu_memory_used_gb", "perf/cpu_memory_used_gb"),
    "mfu_actor": "perf/mfu/actor",
    "throughput": "perf/throughput",
    "reward_mean": "critic/score/mean",
    "entropy": "actor/entropy",
}
VARIANTS = {"s1": {}, "s2": {}, "s3": {}, "len1k": {"resp_limit": 1024}, "len4k": {"resp_limit": 4096},
            "n4": {"n": 4}, "n16": {"n": 16}, "p64": {"p": 64}, "p256": {"p": 256}}
RUN_RE = re.compile(r"^(0\.6b|1\.7b|4b|8b)-(grpo|ppo|dapo)-(sync|tail|sorted)-([a-z0-9]+)$")


def parse_name(run):
    m = RUN_RE.match(run)
    if not m or m.group(4) not in VARIANTS:
        return None
    size, algo, sched, var = m.groups()
    cfg = {"run": run, "size": size, "algo": algo, "sched": sched, "variant": var,
           "core": int(var in ("s1", "s2", "s3")), "seed": int(var[1]) if var in ("s1", "s2", "s3") else 1,
           "resp_limit": 2048, "n": 8, "p": 128}
    cfg.update(VARIANTS[var])
    return cfg


def load_steps(run_dir):
    """Merge the metrics files of all launch attempts: a later attempt replaces every step from its first step on."""
    merged = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "metrics.*.jsonl"))):   # attempt ids are timestamps
        attempt = os.path.basename(path)[len("metrics."):-len(".jsonl")]
        rows = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue   # a line cut off by a kill
                rows.append((int(rec["step"]), rec.get("data", {})))
        train_steps = [s for s, d in rows if "timing_s/step" in d]
        if train_steps:
            first = min(train_steps)
            merged = {s: v for s, v in merged.items() if s < first}
        for s, d in rows:
            if s in merged:
                merged[s][1].update(d)
            else:
                merged[s] = (attempt, dict(d))
    return merged


def val_acc(data):
    for k, v in data.items():
        if k.startswith("val-core/") and k.endswith("/acc/mean@1"):
            return v
    for k, v in data.items():
        if k.startswith("val-core/"):
            return v
    return None


def fnum(x):
    return "" if x is None else (f"{x:.6g}" if isinstance(x, float) else str(x))


def summarize_run(run_dir, cfg):
    merged = load_steps(run_dir)
    steps, vals = [], {}
    for s in sorted(merged):
        attempt, d = merged[s]
        v = val_acc(d)
        if v is not None:
            vals[s] = v
        if "timing_s/step" not in d:
            continue
        row = dict(cfg)
        row.update({"step": s, "attempt": attempt})
        for name in STAGES:
            row[f"t_{name}"] = float(d.get(f"timing_s/{name}", 0.0))
        row["t_step_net"] = row["t_step"] - row["t_save_checkpoint"]
        for col, keys in EXTRA_KEYS.items():
            keys = (keys,) if isinstance(keys, str) else keys
            row[col] = next((d[k] for k in keys if k in d), None)
        # Older logs without token accounting: fall back to the training batch (no filtered/discarded work).
        bsz = cfg["p"] * cfg["n"]
        if row["tok_acc_resp"] is None and row["resp_len_mean"] is not None:
            row["tok_acc_resp"] = row["resp_len_mean"] * bsz
        if row["tok_acc_prompt"] is None and row["prompt_len_mean"] is not None:
            row["tok_acc_prompt"] = row["prompt_len_mean"] * bsz
        if row["tok_att_resp"] is None:
            row["tok_att_resp"] = row["tok_acc_resp"]
        if row["tok_att_prompt"] is None:
            row["tok_att_prompt"] = row["tok_acc_prompt"]
        if row["gen_responses"] is None:
            row["gen_responses"] = bsz * (row["gen_rounds"] or 1)
        steps.append(row)

    # steady state: drop the first 2 steps of each attempt and weight-sync stalls
    by_att = {}
    for r in steps:
        by_att.setdefault(r["attempt"], []).append(r["step"])
    cold = {a: set(sorted(v)[:2]) for a, v in by_att.items()}
    uw = [r["t_update_weights"] for r in steps]
    uw_lim = max(10.0, 5 * st.median(uw)) if uw else 1e9
    for r in steps:
        r["steady"] = int(r["step"] not in cold[r["attempt"]] and r["t_update_weights"] <= uw_lim)

    status = "DONE" if os.path.exists(os.path.join(run_dir, "DONE")) else \
             "CAPHIT" if os.path.exists(os.path.join(run_dir, "CAPHIT")) else "INCOMPLETE"
    math500 = None
    p = os.path.join(run_dir, "eval_math500", "summary.json")
    if os.path.exists(p):
        with open(p) as f:
            math500 = json.load(f).get("accuracy")

    ss = [r for r in steps if r["steady"]]
    mean = lambda k: (st.fmean([r[k] for r in ss if r[k] is not None]) if any(r[k] is not None for r in ss) else None)
    run = dict(cfg)
    run.update({
        "status": status, "n_steps": len(steps), "n_steady": len(ss),
        "s_per_step": mean("t_step_net"),
        **{f"s_{name}": mean(f"t_{name}") for name in STAGES if name not in ("step", "save_checkpoint")},
        "tok_att_resp": mean("tok_att_resp"), "tok_acc_resp": mean("tok_acc_resp"),
        "gen_rounds": mean("gen_rounds"), "acceptance_rate": mean("acceptance_rate"),
        "resp_len_mean": mean("resp_len_mean"), "prompt_len_mean": mean("prompt_len_mean"),
        "resp_clip_ratio": mean("resp_clip_ratio"),
        "mem_alloc_gb_max": max((r["mem_alloc_gb"] for r in steps if r["mem_alloc_gb"] is not None), default=None),
        "mem_alloc_gb_median": (st.median([r["mem_alloc_gb"] for r in ss if r["mem_alloc_gb"] is not None])
                                if any(r["mem_alloc_gb"] is not None for r in ss) else None),
        "mem_reserved_gb_max": max((r["mem_reserved_gb"] for r in steps if r["mem_reserved_gb"] is not None),
                                   default=None),
        "cpu_mem_gb_max": max((r["cpu_mem_gb"] for r in steps if r["cpu_mem_gb"] is not None), default=None),
        "mfu_actor": mean("mfu_actor"),
        "train_hours": sum(r["t_step_net"] for r in steps) / 3600,
        "val_0": vals.get(0), "val_50": vals.get(50), "val_100": vals.get(100), "math500": math500,
    })
    return steps, run


def write_csv(path, rows):
    if not rows:
        return
    cols = list(rows[0].keys())
    for r in rows[1:]:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: fnum(r.get(k)) for k in cols})


def q1_table(runs):
    """Core runs: mean +- std over seeds for each algorithm x scheduler."""
    cols = [("s/step", "s_per_step", 1), ("gen s", "s_gen", 1), ("reward s", "s_reward", 1),
            ("old_logp s", "s_old_log_prob", 1), ("values s", "s_values", 1), ("upd_critic s", "s_update_critic", 1),
            ("upd_actor s", "s_update_actor", 1), ("upd_weights s", "s_update_weights", 1),
            ("attempted resp tok/step (k)", "tok_att_resp", 1e-3), ("accepted resp tok/step (k)", "tok_acc_resp", 1e-3),
            ("gen rounds", "gen_rounds", 1), ("peak alloc GB", "mem_alloc_gb_max", 1),
            ("val@100", "val_100", 1), ("MATH-500", "math500", 1)]
    lines = ["| algo | sched | seeds | " + " | ".join(c[0] for c in cols) + " |",
             "|" + "---|" * (3 + len(cols))]
    groups = {}
    for r in runs:
        if r["core"]:
            groups.setdefault((r["algo"], r["sched"]), []).append(r)
    order = {"grpo": 0, "ppo": 1, "dapo": 2, "sync": 0, "tail": 1, "sorted": 2}
    for (algo, sched), rs in sorted(groups.items(), key=lambda kv: (order[kv[0][1]], order[kv[0][0]])):
        cells = []
        for _, key, scale in cols:
            xs = [r[key] * scale for r in rs if r.get(key) is not None]
            if not xs:
                cells.append("–")
            elif len(xs) == 1:
                cells.append(f"{xs[0]:.3g}")
            else:
                cells.append(f"{st.fmean(xs):.3g} ± {st.stdev(xs):.2g}")
        lines.append(f"| {algo.upper()} | {sched} | {len(rs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-base", required=True, help="the OUT_BASE of run_0.6b.sh (contains GRPO/ PPO/ DAPO/)")
    ap.add_argument("--size", action="append", help="model size(s) to include, e.g. 0.6b (default: all found)")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    all_steps, runs = [], []
    for run_dir in sorted(glob.glob(os.path.join(args.out_base, "*", "*"))):
        cfg = parse_name(os.path.basename(run_dir))
        if cfg is None or not os.path.isdir(run_dir):
            continue   # smoke tests, -rerun copies, logs/
        if args.size and cfg["size"] not in args.size:
            continue
        steps, run = summarize_run(run_dir, cfg)
        all_steps += steps
        runs.append(run)
        print(f"{run['run']:28s} {run['status']:10s} steps={run['n_steps']:3d} steady={run['n_steady']:3d} "
              f"s/step={fnum(run['s_per_step'])}")
    write_csv(os.path.join(args.outdir, "steps.csv"), all_steps)
    write_csv(os.path.join(args.outdir, "runs.csv"), runs)
    table = q1_table(runs)
    with open(os.path.join(args.outdir, "q1_table.md"), "w") as f:
        f.write(table + "\n")
    print("\n" + table)
    print(f"\nwrote {len(all_steps)} steps / {len(runs)} runs to {args.outdir}")


if __name__ == "__main__":
    main()
