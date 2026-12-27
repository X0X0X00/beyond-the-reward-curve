"""Decision replay on original scores. Only source sizes and ex-ante times reach choose()."""
import csv
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from hashlib import sha256

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "paper" / "data"
SCHEDULES = ("sync", "tail", "sorted")
SIZES = ("1.7b", "4b")
TASKS = set(product(("grpo", "dapo", "ppo"), ("default", "len1k", "len4k", "n4", "n16", "p64", "p256")))


def choose(predicted, prior):
    """Stable tie-break. No target time, target acceptance or target accuracy here."""
    return {"sync": "sync", "transfer": min(SCHEDULES, key=prior.get),
            "forecast": min(SCHEDULES, key=predicted.get)}


def groups(rows, field):
    out = defaultdict(dict)
    for r in rows:
        pair, s = (r["algo"], r["variant"]), r["scheduler"]
        if s in out[pair] or not (0 < float(r[field]) < math.inf):
            raise ValueError((pair, s, field))
        out[pair][s] = float(r[field])
    if set(out) != TASKS or any(set(x) != set(SCHEDULES) for x in out.values()):
        raise ValueError("Missing or extra tasks or schedules")
    return out


def replay():
    prior = groups(csv.DictReader((DATA/"measured_06b_configs.csv").read_text().splitlines()), "sec_per_step")
    runs = defaultdict(list)
    for r in json.loads((DATA/"live_progress.json").read_text())["completed_larger_runs"]:
        variant = "default" if r["variant"] in ("s1", "s2", "s3") else r["variant"]
        runs[r["model"], r["algorithm"], variant, r["scheduler"]].append(r)
    decisions = []
    for z in SIZES:
        obj = json.loads((DATA/f"q3_scores_{z}.json").read_text())
        rows = obj["per_config"]
        pred = groups(rows, "sec_per_step_pred")
        choices = {k: choose(pred[k], prior[k]) for k in TASKS}
        observed = groups(rows, "sec_per_step_meas")
        mape = 100*mean(abs(pred[k][s] / observed[k][s] - 1) for k in TASKS for s in SCHEDULES)
        assert abs(mape-obj["table_row"]["cost_mape_pred_pct"]) < 1e-6
        for algo, v in sorted(TASKS):
            k = (algo, v)
            cell = {s: runs[z, algo, v, s] for s in SCHEDULES}
            for s, arr in cell.items():
                assert {r["variant"] for r in arr} == ({"s1","s2","s3"} if v == "default" else {v})
                assert len(arr) == (3 if v == "default" else 1)
                assert all(r["data_check_status"] == "OK" and r["first50_valid_steps"] > 0 for r in arr)
                assert abs(mean(r["sec_per_step"] for r in arr) - observed[k][s]) < .002
            def avg(s, field):
                return mean(r[field] for r in cell[s])
            def quality(s):
                return avg(s, "val2k50" if v in ("len1k","len4k") else "val50")
            t = observed[k]
            fastest = min(SCHEDULES, key=t.get)
            for method, s in {**choices[k], "oracle":fastest}.items():
                decisions.append(dict(size=z, algo=algo, workload=v, method=method, choice=s,
                    fastest=fastest, seeds=len(cell[s]), pred_s=pred[k][s], observed_s=t[s], sync_s=t["sync"],
                    best_s=t[fastest], regret_pct=100*(t[s]/t[fastest]-1), saving_pct=100*(1-t[s]/t["sync"]),
                    val50_pp=100*(quality(s)-quality("sync")),
                    gpu_h=avg(s,"gpu_h_total"), sync_gpu_h=avg("sync","gpu_h_total"),
                    gpu_saving_pct=100*(1-avg(s,"gpu_h_total")/avg("sync","gpu_h_total")),
                    math500_pp=100*(avg(s,"math500")-avg("sync","math500")) if v=="default" else ""))
        prior = observed
    return decisions


def summarize(rows):
    output = []
    for z in (*SIZES,"pooled"):
        for method in ("sync","transfer","forecast","oracle"):
            group = [r for r in rows if r["method"]==method and z in (r["size"],"pooled")]
            switches = [r for r in group if r["choice"] != "sync"]
            output.append(dict(size=z,method=method,n=len(group),
                hits=sum(r["choice"]==r["fastest"] for r in group),switches=len(switches),
                faster=sum(r["saving_pct"]>0 for r in group),slower=sum(r["saving_pct"]<0 for r in group),
                within5=sum(r["regret_pct"]<=5 for r in group),
                mean_regret_pct=mean(r["regret_pct"] for r in group),
                saving_pct=mean(r["saving_pct"] for r in group),
                realized_gpu_saving_pct=mean(r["gpu_saving_pct"] for r in group),
                val_loss_gt_1pp=sum(r["val50_pp"] < -1.0000001 for r in switches),
                val_loss_gt_2pp=sum(r["val50_pp"] < -2.0000001 for r in switches)))
    return output


def write_csv(out, records):
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    out = ROOT/"results"
    out.mkdir(exist_ok=True)
    decisions = replay()
    summary = summarize(decisions)
    write_csv(out/"choices.csv",decisions)
    write_csv(out/"summary.csv",summary)
    paths = ["measured_06b_configs.csv", "live_progress.json", "q3_scores_1.7b.json", "q3_scores_4b.json"]
    (out/"inputs.sha256").write_text("".join(f"{sha256((DATA/p).read_bytes()).hexdigest()}  {p}\n" for p in paths))
    print((out/"summary.csv").read_text())
