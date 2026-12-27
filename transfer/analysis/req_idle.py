"""Request idle and work/rate decomposition for the dedicated reruns (stdlib only).

Run on the machine that holds the run directories and keep only the printed aggregates:
    ssh <host> 'python3 - <root> [<root> ...]' < transfer/analysis/req_idle.py > <out>.json
Each <root> is searched for */GRPO/<run>/metrics.*.jsonl. Per step the owning attempt is the last
attempt that logged the step. Request idle follows Eq. (idle) of the paper,
    I_req = 1 - sum_r mean_i d_ri / sum_r max_i d_ri,
with d = return - submit from sched_ledger.jsonl for Tail and Sorted, and the per-call agent loop
summary (timing_s/agent_loop/generate_sequences mean and max) for Sync. Windows: updates 3-8
(node1 0.6B timing runs have 8 updates), 3-10 (registered prospective window) and 3-50 / 51-100
where a run reaches them. Rates: attempted response tokens per generation second and accepted
response tokens per training second, both as window sums.
"""
import glob, json, os, sys

TRAIN_KEYS = tuple("timing_s/" + k for k in ("old_log_prob", "ref", "values", "adv", "update_critic", "update_actor"))


def load_metrics(run_dir):
    by_step = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "metrics.*.jsonl"))):
        att = os.path.basename(path)[len("metrics."):-len(".jsonl")]
        with open(path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                step = rec.get("step")
                data = rec.get("data", rec)
                if step is None or "timing_s/step" not in data:
                    continue
                prev = by_step.get(step)
                if prev is None or att >= prev[0]:
                    by_step[step] = (att, data)
    return by_step


def load_ledger(run_dir):
    rounds = {}
    path = os.path.join(run_dir, "sched_ledger.jsonl")
    if not os.path.exists(path):
        return rounds
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            sub, ret = r.get("req_submit_s") or [], r.get("req_return_s") or []
            d = [b - a for a, b in zip(sub, ret) if a is not None and b is not None]
            if d:
                rounds.setdefault((r["step"], r["attempt"]), []).append((sum(d) / len(d), max(d), len(d)))
    return rounds


def summarise(run_dir, steps, by_step, ledger, sched):
    num = den = 0.0
    n_rounds = 0
    agg = dict(step_s=0.0, gen_s=0.0, train_s=0.0, attempted=0.0, accepted=0.0)
    used = []
    for s in steps:
        if s not in by_step:
            continue
        att, m = by_step[s]
        if sched == "sync":
            mean, mx = m.get("timing_s/agent_loop/generate_sequences/mean"), m.get("timing_s/agent_loop/generate_sequences/max")
            if mean is None or mx is None:
                continue
            num += mean; den += mx; n_rounds += 1
        else:
            rr = ledger.get((s, att))
            if not rr:
                continue
            for mean, mx, _ in rr:
                num += mean; den += mx; n_rounds += 1
        used.append(s)
        # Same phase split as anvil/score.py: generation includes reward; checkpoint saves and
        # rollout dumps are removed from the update time.
        agg["step_s"] += m["timing_s/step"] - m.get("timing_s/save_checkpoint", 0.0) - m.get("timing_s/dump_rollout_generations", 0.0)
        agg["gen_s"] += m["timing_s/gen"] + m.get("timing_s/reward", 0.0)
        agg["train_s"] += sum(m.get(k, 0.0) for k in TRAIN_KEYS)
        agg["attempted"] += m["tokens/attempted_response"]
        agg["accepted"] += m["tokens/accepted_response"]
    if not used:
        return None
    n = len(used)
    return dict(steps=[min(used), max(used)], n_steps=n, n_rounds=n_rounds,
                req_idle=(1 - num / den) if den else None,
                mean_step_s=agg["step_s"] / n, mean_gen_s=agg["gen_s"] / n, mean_train_s=agg["train_s"] / n,
                attempted_per_step=agg["attempted"] / n, accepted_per_step=agg["accepted"] / n,
                gen_tok_per_s=agg["attempted"] / agg["gen_s"] if agg["gen_s"] else None,
                train_tok_per_s=agg["accepted"] / agg["train_s"] if agg["train_s"] else None)


def main(roots):
    out = {}
    for root in roots:
        for run_dir in sorted(glob.glob(os.path.join(root, "**", "GRPO", "*"), recursive=True)):
            if not os.path.isdir(run_dir):
                continue
            name = os.path.basename(run_dir)
            sched = name.split("-")[2]
            by_step = load_metrics(run_dir)
            if not by_step:
                continue
            ledger = load_ledger(run_dir)
            last = max(by_step)
            windows = {"3-8": range(3, 9), "3-10": range(3, 11)}
            if last >= 50:
                windows["3-50"] = range(3, 51)
            if last >= 100:
                windows["51-100"] = range(51, 101)
            key = os.path.relpath(run_dir, root)
            out[os.path.basename(os.path.normpath(root)) + "/" + key] = dict(
                schedule=sched, last_step=last,
                windows={w: summarise(run_dir, list(r), by_step, ledger, sched) for w, r in windows.items()})
    json.dump(out, sys.stdout, indent=1, sort_keys=True)


if __name__ == "__main__":
    main(sys.argv[1:])
