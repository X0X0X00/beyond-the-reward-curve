"""Matched-window summary of the replays added on 12/21 evening (0.6B default workload; 1.7B late-run lengths).

Runs on the host that holds the replay outputs and prints aggregates only:
    python3 round2_replay.py <out dir> > round2_replay.json
Each port is compared with Sync of the same seed over the same updates. Windows hold whole schedule cycles
(Tail: 5 updates, Sorted: 4): 0.6B Tail 1-5, 0.6B Sorted 1-8, 1.7B late 1-20.
"""
import glob, json, os, sys
from collections import defaultdict
from statistics import mean

WIN = {("0.6b-a100x80", "tail"): (1, 5), ("0.6b-a100x80", "sorted"): (1, 8), ("1.7b-late", "tail"): (1, 20), ("1.7b-late", "sorted"): (1, 20)}
WIN2 = {"0.6b-a100x80": {"tail": (1, 5), "sorted": (3, 8)}, "1.7b-late": {"tail": (3, 10), "sorted": (3, 10)}}


def load(path):
    d = json.load(open(path))
    d["steps"] = {int(k): v for k, v in d["steps"].items()}
    return d


def agg(d, a, b):
    rows = [d["steps"][s] for s in range(a, b + 1)]
    rounds = [r for v in rows for r in v["rounds"]]
    st = [e for v in rows for e in (v.get("engine_stats") or [])]
    g = mean(v["gen_s"] for v in rows)
    tok = mean(sum(r["tokens"] for r in v["rounds"]) for v in rows)
    out = dict(updates=[a, b], gen_s=g, tokens=tok, rate=tok / g, idle=1 - sum(r["mean_d"] for r in rounds) / sum(r["max_d"] for r in rounds),
               mismatch=sum(r.get("len_mismatch", 0) for r in rounds), preempted=sum(e.get("preempted", 0) for e in st),
               kv_max=max((e.get("kv_max", 0.0) for e in st), default=None))
    if "attempted" in rows[0]:
        out.update(attempted=mean(v["attempted"] for v in rows), accepted=mean(v["accepted"] for v in rows))
    return out


def gap(p, s):
    r = lambda k: 100 * (p[k] / s[k] - 1)
    return dict(gen_pct=r("gen_s"), attempted_pct=r("attempted"), accepted_pct=r("accepted"),
                rate_pct=100 * ((p["attempted"] / p["gen_s"]) / (s["attempted"] / s["gen_s"]) - 1), idle_pp=100 * (p["idle"] - s["idle"]))


def main(root):
    out = {"trace": {}, "policy": defaultdict(dict), "pool": {}}
    P = defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(root, "*.json"))):
        n = os.path.basename(f)[:-5]
        for setting in ("0.6b-a100x80", "1.7b-late"):
            if n.startswith(setting + "-"):
                d = load(f)
                if d["mode"] == "trace":
                    a = agg(d, 3, 8)
                    rows = [d["steps"][s] for s in range(3, 9)]
                    if d["schedule"] == "sync":
                        eng = [v["measured"]["timing_s/agent_loop/generate_sequences/max"] for v in rows]
                    else:
                        eng = [sum((r.get("recorded") or {}).get("engine_end_s") or 0 for r in v["rounds"]) for v in rows]
                    rec = mean(sum((r.get("recorded") or {}).get("tokens", r["tokens"]) for r in v["rounds"]) for v in rows)
                    a.update(training_engine_s=mean(eng), ratio=a["gen_s"] / mean(eng), tokens_over_recorded=a["tokens"] / rec)
                    out["trace"][f"{setting} {d['schedule']}"] = a
                else:
                    P[(setting, d["seed"])][(d["schedule"], d.get("relaunch"))] = d
                    out["pool"][setting] = dict(rho=d.get("rho"), keep_w=d.get("keep_w"), pool_prompts=d.get("pool_prompts"))
    for (setting, seed), arms in sorted(P.items()):
        sync = next(d for (s, _), d in arms.items() if s == "sync")
        cell = out["policy"][f"{setting} s{seed}"] = {"sync_all": agg(sync, min(sync["steps"]), max(sync["steps"]))}
        for (s, rel), d in arms.items():
            if s == "sync":
                continue
            a, b = WIN[(setting, s)]
            assert max(d["steps"]) >= b, (setting, seed, s, rel, max(d["steps"]))
            p, q = agg(d, a, b), agg(sync, a, b)
            e = dict(arm=p, sync=q, gap=gap(p, q))
            c, dd = WIN2[setting][s]
            e["gap_second_window"] = dict(updates=[c, dd], **gap(agg(d, c, dd), agg(sync, c, dd)))
            e["per_update_gen_ratio"] = [round(d["steps"][i]["gen_s"] / sync["steps"][i]["gen_s"], 3) for i in range(a, b + 1)]
            cell[f"{s}-{rel}"] = e
    json.dump(out, sys.stdout, indent=1, sort_keys=True)


main(sys.argv[1])
