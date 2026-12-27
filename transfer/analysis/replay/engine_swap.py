"""Same length pool on one or two vLLM engines, and on the other model (aggregates only). Run where the replay outputs live:
    python3 engine_swap.py <out dir> > engine_swap.json
Each port against Sync of the same seed, pool, model and engine count over whole schedule cycles.
"""
import json, os, sys
from statistics import mean

# pool: [(model, engines, setting, seeds)]
CELLS = {"0.6B": [("0.6B", 1, "0.6b-a100x80", (1, 2)), ("0.6B", 2, "0.6b-2eng", (1, 2)), ("1.7B", 1, "0.6b-on17b", (1,))],
         "1.7B": [("1.7B", 2, "1.7b-osu2", (1, 2)), ("1.7B", 1, "1.7b-1eng", (1, 2)), ("0.6B", 2, "1.7b-on06b", (1,))]}
WIN = {"0.6B": {"tail": (1, 5), "sorted": (1, 8)}, "1.7B": {"tail": (1, 10), "sorted": (1, 8)}}


def load(root, setting, sched, seed):
    d = json.load(open(os.path.join(root, f"{setting}-policy-{sched}-s{seed}-fresh.json")))
    return {int(k): v for k, v in d["steps"].items()}


def agg(st, a, b):
    rows = [st[i] for i in range(a, b + 1)]
    rounds = [r for v in rows for r in v["rounds"]]
    es = [e for v in rows for e in v["engine_stats"]]
    g = mean(v["gen_s"] for v in rows)
    return dict(gen_s=g, attempted=mean(v["attempted"] for v in rows), accepted=mean(v["accepted"] for v in rows),
                idle=1 - sum(r["mean_d"] for r in rounds) / sum(r["max_d"] for r in rounds),
                running=sum(e["running_sum"] for e in es) / sum(e["iters"] for e in es),
                kv_max=max(e["kv_max"] for e in es), preempted=sum(e["preempted"] for e in es),
                mismatch=sum(r["len_mismatch"] for r in rounds))


def main(root):
    out = {}
    for pool, by in CELLS.items():
        for model, n, setting, seeds in by:
            for sched, (a, b) in WIN[pool].items():
                for seed in seeds:
                    p, s = agg(load(root, setting, sched, seed), a, b), agg(load(root, setting, "sync", seed), a, b)
                    pc = lambda k: 100 * (p[k] / s[k] - 1)
                    out[f"{pool} pool, {model} model, {n} engine, {sched}, s{seed}"] = dict(
                        updates=[a, b], port=p, sync=s, gen_pct=pc("gen_s"), attempted_pct=pc("attempted"), accepted_pct=pc("accepted"),
                        rate_pct=100 * ((p["attempted"] / p["gen_s"]) / (s["attempted"] / s["gen_s"]) - 1), idle_pp=100 * (p["idle"] - s["idle"]))
    json.dump(out, sys.stdout, indent=1)


main(sys.argv[1])
