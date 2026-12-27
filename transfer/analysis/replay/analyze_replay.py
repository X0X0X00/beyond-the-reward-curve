"""Summarise replay outputs (numbers only). Run where the replay outputs live:
    python3 analyze_replay.py <out dir> > replay_summary.json

trace:  steps 3-10 (whatever exists). Replay generation seconds per step against training's engine-side time:
        Sync = timing_s/agent_loop/generate_sequences/max (the slowest call), Tail/Sorted = sum over rounds of the
        ledger's last engine-side end (req_gen_end_s), also against timing_s/gen. Request idle (Eq. idle) for both.
policy: every simulated step (runs are sized to whole schedule cycles). Per schedule and seed: mean generation
        seconds, attempted and accepted response tokens per step, attempted tokens per generation second and
        request idle; Tail and Sorted against Sync of the same seed.
Engine counters are zeroed at each step, so per-step values are summed.
"""
import glob, json, os, sys
from statistics import mean


def idle(rounds):
    den = sum(r["max_d"] for r in rounds)
    return 1 - sum(r["mean_d"] for r in rounds) / den if den else None


def summary(d, win):
    rows = [d["steps"][s] for s in win]
    rounds = [r for v in rows for r in v["rounds"]]
    st = [e for v in rows for e in (v.get("engine_stats") or [])]
    gen_s = mean(v["gen_s"] for v in rows)
    tokens = mean(sum(r["tokens"] for r in v["rounds"]) for v in rows)
    return dict(steps=[win[0], win[-1]], n_steps=len(win), gen_s=gen_s, req_idle=idle(rounds), tokens=tokens,
                tok_per_gen_s=tokens / gen_s if gen_s else None,
                len_mismatch=sum(r.get("len_mismatch", 0) for r in rounds),
                preempted=sum(e.get("preempted", 0) for e in st),
                kv_max=max((e.get("kv_max", 0.0) for e in st), default=None),
                mean_running=(sum(e.get("running_sum", 0) for e in st) / max(1, sum(e.get("iters", 0) for e in st))),
                engines=d.get("engines"))


def main():
    root = sys.argv[1]
    out = {"trace": {}, "policy": {}}
    for path in sorted(glob.glob(os.path.join(root, "*.json"))):
        d = json.load(open(path))
        if "steps" not in d or "mode" not in d:
            continue
        d["steps"] = {int(k): v for k, v in d["steps"].items()}
        name = os.path.basename(path)[:-5]
        setting = name.split("-" + d["mode"] + "-")[0]
        if d["mode"] == "trace":
            win = [s for s in sorted(d["steps"]) if 3 <= s <= 10]
            if not win:
                continue
            b = summary(d, win)
            rows = [d["steps"][s] for s in win]
            meas = [v.get("measured", {}) for v in rows]
            if d["schedule"] == "sync":
                eng = [m.get("timing_s/agent_loop/generate_sequences/max") for m in meas]
            else:
                eng = [sum((r.get("recorded") or {}).get("engine_end_s") or 0 for r in v["rounds"]) for v in rows]
            eng = [x for x in eng if x]
            g = [m.get("timing_s/gen") for m in meas if m.get("timing_s/gen") is not None]
            rec_tok = mean(sum((r.get("recorded") or {}).get("tokens", r["tokens"]) for r in v["rounds"]) for v in rows)
            b.update(training_engine_s=mean(eng) if eng else None, training_gen_s=mean(g) if g else None,
                     replay_over_training_engine=(b["gen_s"] / mean(eng)) if eng else None,
                     replay_over_training_gen=(b["gen_s"] / mean(g)) if g else None,
                     recorded_tokens=rec_tok, tokens_over_recorded=b["tokens"] / rec_tok if rec_tok else None,
                     order_ok=all((r.get("recorded") or {}).get("order_ok", True) for v in rows for r in v["rounds"]))
            out["trace"].setdefault(setting, {})[f"{d['schedule']}-s{d['seed']}"] = b
        else:
            win = sorted(d["steps"])
            b = summary(d, win)
            rows = [d["steps"][s] for s in win]
            b.update(attempted=mean(v["attempted"] for v in rows), accepted=mean(v["accepted"] for v in rows),
                     relaunch=d.get("relaunch"), rho=d.get("rho"), keep_w=d.get("keep_w"),
                     pool_prompts=d.get("pool_prompts"),
                     fresh_prompts=sum(v.get("fresh_prompts", 0) for v in rows),
                     relaunched_prompts=sum(v.get("relaunched_prompts", 0) for v in rows))
            key = f"s{d['seed']}-{d.get('relaunch')}"
            out["policy"].setdefault(setting, {}).setdefault(key, {})[d["schedule"]] = b
    for setting, by_key in out["policy"].items():
        for key, rows in by_key.items():
            sy = rows.get("sync")
            if not sy:  # Sync has no relaunches: share the same-seed Sync row across relaunch variants
                sy = next((v.get("sync") for k, v in by_key.items() if k.split("-")[0] == key.split("-")[0]
                           and v.get("sync")), None)
            if not sy:
                continue
            for s in ("tail", "sorted"):
                r = rows.get(s)
                if r:
                    r["vs_sync"] = dict(gen_time_pct=100 * (r["gen_s"] / sy["gen_s"] - 1),
                                        attempted_pct=100 * (r["attempted"] / sy["attempted"] - 1),
                                        rate_pct=100 * (r["tok_per_gen_s"] / sy["tok_per_gen_s"] - 1),
                                        accepted_pct=100 * (r["accepted"] / sy["accepted"] - 1),
                                        idle_pp=100 * (r["req_idle"] - sy["req_idle"]))
    json.dump(out, sys.stdout, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
