"""Post-hoc analyses that need no GPU. Reads transfer/results and protocol.json only.

Every number here is diagnostic: it was computed after the target runs were seen,
so none of it may be reported as a prospective forecast.
Writes transfer/analysis/posthoc.json.
"""
import csv
import json
import statistics as st
from pathlib import Path

T = Path(__file__).resolve().parents[1]
R = T / "results"
OUT = T / "analysis" / "posthoc.json"
osu = json.loads((R / "osu.json").read_text())["attempts"]
proto = json.loads((T / "protocol.json").read_text())["targets"]
SCHED = ["tail", "sync", "sorted"]
PH = ["gen_s", "train_s", "other_s"]


def run(prefix):
    hits = [k for k, v in osu.items() if k.startswith(prefix) and v["complete"]]
    assert len(hits) == 1, (prefix, hits)
    return osu[hits[0]]


def series(r):
    return {int(k): v for k, v in r["series"].items()}


def mean_steps(r, a, b, key):
    s = series(r)
    return st.mean(s[i][key] for i in range(a, b + 1))


def early(r, key):
    return mean_steps(r, 3, 10, key)


def ape(pred, obs):
    return 100 * abs(pred / obs - 1)


out = {}

# 1. Same configuration, new machine: historical 4B two-GPU reference vs OSU 4B two-GPU.
hw = {}
for s in SCHED:
    r = run(f"4b-{s}-s1-2gpu")
    p = proto["4b-2gpu"]["predictions"][s]
    hw[s] = {k: early(r, k) / p[k] for k in PH + ["total_s"]}
out["hardware_ratio_osu_over_history_4b_2gpu"] = hw

# 2. Re-extrapolate 8B from OSU 4B on the same machine, keeping the frozen per-phase scale factors.
reextra = {}
for src in ["4b-2gpu", "4b-4gpu"]:
    rows = {}
    for s in SCHED:
        r4 = run(f"4b-{s}-s1-{src.split('-')[1]}")
        p8 = proto["8b-4gpu"]["predictions"][s]
        p4 = proto[src]["predictions"][s]
        pred = sum(early(r4, k) * p8[k] / p4[k] for k in ["gen_s", "train_s"]) + early(r4, "other_s")
        obs = early(run(f"8b-{s}-s1-1797") if s != "tail" else osu["8b-tail-s1-1797731342"], "total_s")
        rows[s] = dict(pred_s=pred, obs_s=obs, ape_pct=ape(pred, obs))
    reextra[src] = dict(rows=rows, mape_pct=st.mean(v["ape_pct"] for v in rows.values()),
                        choice=min(rows, key=lambda s: rows[s]["pred_s"]),
                        observed_winner=min(rows, key=lambda s: rows[s]["obs_s"]))
frozen = {s: proto["8b-4gpu"]["predictions"][s]["total_s"] for s in SCHED}
obs8 = {s: early(osu["8b-tail-s1-1797731342"] if s == "tail" else run(f"8b-{s}-s1-"), "total_s") for s in SCHED}
reextra["frozen_history"] = dict(mape_pct=st.mean(ape(frozen[s], obs8[s]) for s in SCHED))
out["reextrapolate_8b_s1_from_osu_4b"] = reextra

# 3. Equal-budget calibration on 8B s1: calibrate on steps 3-5, score on 6-10.
arms = {s: (osu["8b-tail-s1-1797731342"] if s == "tail" else run(f"8b-{s}-s1-")) for s in SCHED}
test = {s: mean_steps(arms[s], 6, 10, "total_s") for s in SCHED}
cal = {}
pred_f = dict(frozen)
ratio = {}
for k in PH:
    meas = sum(sum(series(arms[s])[i][k] for i in range(3, 6)) for s in SCHED)
    prd = sum(3 * proto["8b-4gpu"]["predictions"][s][k] for s in SCHED)
    ratio[k] = meas / prd
pred_c = {s: sum(proto["8b-4gpu"]["predictions"][s][k] * ratio[k] for k in PH) for s in SCHED}
pred_m = {s: st.median(series(arms[s])[i]["total_s"] for i in range(3, 6)) for s in SCHED}
for name, pred in [("frozen", pred_f), ("phase_calibrated", pred_c), ("direct_median", pred_m)]:
    cal[name] = dict(mape_pct=st.mean(ape(pred[s], test[s]) for s in SCHED),
                     choice=min(pred, key=pred.get), pred_s=pred)
cal["phase_ratio"] = ratio
cal["test_mean_s"] = test
cal["test_winner"] = min(test, key=test.get)
out["equal_budget_calibration_8b_s1"] = cal

# 4. Early window vs whole run for 8B pairs.
def bill(r):
    s = series(r)
    upd = sum(v["total_s"] for v in s.values())
    wall = r["end"] - r["start"]
    return dict(early_s=early(r, "total_s"), mean_step_s=upd / len(s), update_s=upd, wall_s=wall,
                non_update_s=wall - upd, gpu_h=r["gpu_h"])

pairs = {"8b-s1": (osu["8b-tail-s1-1797731342"], run("8b-sync-s1-"), osu["8b-tail-s1-1797730573"]["gpu_h"]),
         "8b-s1-sorted": (run("8b-sorted-s1-"), run("8b-sync-s1-"), 0.0),
         "8b-s2": (run("8b-tail-s2-"), run("8b-sync-s2-"), 0.0),
         "1.7b-s1": (run("1.7b-tail-s1-"), run("1.7b-sync-s1-"), 0.0),
         "1.7b-s1-sorted": (run("1.7b-sorted-s1-"), run("1.7b-sync-s1-"), 0.0),
         "1.7b-sync-repeat": (run("1.7b-sync-repeat1-"), run("1.7b-sync-s1-"), 0.0)}
ev = {}
for k, (a, b, fail) in pairs.items():
    A, B = bill(a), bill(b)
    sav = lambda x, y: 100 * (1 - x / y)
    ev[k] = dict(arm=A, sync=B, arm_accuracy=a["accuracy"], sync_accuracy=b["accuracy"],
                 early_saving_pct=sav(A["early_s"], B["early_s"]),
                 all_steps_saving_pct=sav(A["mean_step_s"], B["mean_step_s"]),
                 wall_saving_pct=sav(A["wall_s"], B["wall_s"]),
                 saving_with_failed_launch_pct=sav(A["gpu_h"] + fail, B["gpu_h"]),
                 failed_launch_gpu_h=fail)
out["early_vs_whole_run"] = ev

# 4b. Same 4B workload on two vs four GPUs of the same machine (early window).
lay = {}
for s in SCHED:
    r2, r4 = run(f"4b-{s}-s1-2gpu"), run(f"4b-{s}-s1-4gpu")
    t2, t4 = early(r2, "total_s"), early(r4, "total_s")
    lay[s] = dict(two_gpu_s=t2, four_gpu_s=t4, time_change_pct=100 * (t4 / t2 - 1),
                  gpu_seconds_change_pct=100 * (4 * t4 / (2 * t2) - 1),
                  gen_change_pct=100 * (early(r4, "gen_s") / early(r2, "gen_s") - 1),
                  train_change_pct=100 * (early(r4, "train_s") / early(r2, "train_s") - 1))
out["layout_4b_two_vs_four_gpu"] = lay

# 5. Drift over a long run: first vs second half of 1.7B.
drift = {}
for s in ["tail", "sync", "sorted"]:
    r = run(f"1.7b-{s}-s1-")
    sr = series(r)
    drift[s] = {h: {k: st.mean(sr[i][k] for i in rng) for k in PH + ["total_s", "attempted", "accepted"]}
                for h, rng in [("steps_1_50", range(1, 51)), ("steps_51_100", range(51, 101))]}
out["drift_1.7b"] = drift

# 6-8. Historical replay: joint quality-cost, bill weighting, excluding the len4k workload.
rows = list(csv.DictReader((R / "choices.csv").open()))
hist = {}
for m in ["transfer", "forecast", "oracle", "sync"]:
    g = [r for r in rows if r["method"] == m]
    f = lambda x: float(x)
    hist[m] = dict(
        n=len(g),
        hits=sum(r["choice"] == r["fastest"] for r in g),
        cheaper_and_val50_loss_le_1pp=sum(f(r["gpu_saving_pct"]) > 0 and f(r["val50_pp"]) >= -1 - 1e-9 for r in g),
        bill_weighted_saving_pct=100 * (1 - sum(f(r["gpu_h"]) for r in g) / sum(f(r["sync_gpu_h"]) for r in g)),
        hits_without_len4k=sum(r["choice"] == r["fastest"] for r in g if r["workload"] != "len4k"),
        n_without_len4k=sum(r["workload"] != "len4k" for r in g))
out["historical_replay"] = hist

# 8. Budget baselines for the 8B decision (seed 1, updates 3-10), beside the registered MAC proxy.
# Parameter ratio: scale the whole historical 4B two-GPU update time by total parameters per GPU
# (8.191B vs 4.023B weights, four vs two GPUs). Uniform scaling keeps the 4B ranking, so it picks
# Tail like reuse. Counts come from the safetensors headers of the weights used.
P4, P8 = 4.022795776, 8.19073536
base = {}
rows = {}
for s in SCHED:
    obs = early(run(f"8b-{s}-s1"), "total_s")
    rows[s] = dict(pred_s=proto["4b-2gpu"]["predictions"][s]["total_s"] * (P8 / P4) * (2 / 4), obs_s=obs)
    rows[s]["ape_pct"] = ape(rows[s]["pred_s"], obs)
base["parameter_ratio"] = dict(rows=rows, mape_pct=st.mean(r["ape_pct"] for r in rows.values()),
                               choice=min(rows, key=lambda s: rows[s]["pred_s"]), factor=(P8 / P4) / 2)
rows = {}
for s in SCHED:
    obs = early(run(f"8b-{s}-s1"), "total_s")
    rows[s] = dict(pred_s=proto["8b-4gpu"]["predictions"][s]["total_s"], obs_s=obs)
    rows[s]["ape_pct"] = ape(rows[s]["pred_s"], obs)
base["registered_mac"] = dict(rows=rows, mape_pct=st.mean(r["ape_pct"] for r in rows.values()),
                              choice=min(rows, key=lambda s: rows[s]["pred_s"]))
base["observed_winner"] = min(SCHED, key=lambda s: early(run(f"8b-{s}-s1"), "total_s"))
out["budget_baselines_8b_s1"] = base

# 9. Dedicated reruns: request idle (Eq. idle) and generation/training work and rate by schedule.
# Inputs are aggregates printed by req_idle.py on node1 and OSU (no per-request data leaves the hosts).
A = T / "analysis"
ded = {}
for fname in ["req_idle_node1.json", "req_idle_osu.json"]:
    p = A / fname
    if not p.exists():
        continue
    for key, v in json.loads(p.read_text()).items():
        ded[key] = v
groups = {
    "0.6b-1gpu-a100-40gb (node1, n=8, 2K)": ("timing-1797722155/", "0.6b-grpo-{s}-n4", "3-8"),
    "0.6b-1gpu-a100-80gb (node1, n=8, 2K)": ("timing-amp80-1797730823/", "0.6b-grpo-{s}-n4", "3-8"),
    "1.7b-2gpu (OSU, 4K)": ("results/1.7b-{s}-s1-2gpu", "1.7b-grpo-{s}-len4k", "3-10"),
    "4b-2gpu (OSU, 4K)": ("results/4b-{s}-s1-2gpu", "4b-grpo-{s}-len4k", "3-10"),
    "4b-4gpu (OSU, 4K)": ("results/4b-{s}-s1-4gpu", "4b-grpo-{s}-len4k", "3-10"),
    "8b-4gpu s1 (OSU, 4K)": ("results/8b-{s}-s1-", "8b-grpo-{s}-len4k", "3-10"),
}
table = {}
for g, (pre, run_name, win) in groups.items():
    row = {}
    for s in SCHED:
        hits = [k for k in ded if k.startswith(pre.format(s=s)) and k.endswith("/" + run_name.format(s=s))]
        assert len(hits) == 1, (g, s, hits)
        row[s] = ded[hits[0]]["windows"][win]
    sy = row["sync"]
    for s in ["tail", "sorted"]:
        r = row[s]
        r["vs_sync"] = dict(
            time_pct=100 * (r["mean_step_s"] / sy["mean_step_s"] - 1),
            idle_pp=100 * (r["req_idle"] - sy["req_idle"]),
            gen_time_pct=100 * (r["mean_gen_s"] / sy["mean_gen_s"] - 1),
            gen_work_pct=100 * (r["attempted_per_step"] / sy["attempted_per_step"] - 1),
            gen_rate_pct=100 * (r["gen_tok_per_s"] / sy["gen_tok_per_s"] - 1),
            train_time_pct=100 * (r["mean_train_s"] / sy["mean_train_s"] - 1),
            train_work_pct=100 * (r["accepted_per_step"] / sy["accepted_per_step"] - 1),
            train_rate_pct=100 * (r["train_tok_per_s"] / sy["train_tok_per_s"] - 1))
    table[g] = dict(window=win, rows=row,
                    lowest_idle=min(SCHED, key=lambda s: row[s]["req_idle"]),
                    fastest=min(SCHED, key=lambda s: row[s]["mean_step_s"]))
out["dedicated_idle_work_rate"] = table

OUT.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
