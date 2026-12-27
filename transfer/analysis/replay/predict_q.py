"""Freeze the simulator's prediction for every line of queue_1222.txt (CPU). Usage: predict_1222.py <python> <train> <repo> <model> <queue file> <output json>"""
import hashlib, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

PY, TRAIN, REPO, MODEL = sys.argv[1:5]
fit = json.load(open("simulator_fit.json"))[-1]
Q, OUT = sys.argv[5], sys.argv[6]
runs = [l.split(None, 5) for l in open(Q) if l.strip() and l[0] != "#"]
runs = [r for r in runs if os.path.exists(f"wl/{r[1]}-sync.json")]  # pools that exist now
# Tail-only lines (common w) are compared with the Sync run of the same pool and seed: simulate that Sync under the same name
runs += [[r[0], r[1], "sync"] + r[3:] for r in runs if "w732" in r[0] and r[2] == "tail"]
os.makedirs("sim", exist_ok=True)


def go(r):
    name, pool, sched, last, seed = r[:5]
    extra = (r[5].split() if len(r) > 5 else [])
    if "--mnbt" not in extra:
        extra += ["--mnbt", "5120"]
    o = f"sim/x-{name}-{sched}-s{seed}.json"
    subprocess.run([PY, "simulate.py", "--tau", ",".join(map(str, fit["tau"])), "--round-s", str(fit["round_s"]), "--", "--mode",
                    "policy", "--workload", f"wl/{pool}-sync.json", "--schedule", sched, "--steps", f"1-{last}", "--gpus", "0,1",
                    "--model", MODEL, "--train", TRAIN, "--repo", REPO, "--cap", "4096", "--seed", seed, "--out", o] + extra,
                   check=True, stdout=subprocess.DEVNULL)
    d = json.load(open(o))
    v = list(d["steps"].values())
    st = [e for x in v for e in x["engine_stats"]]
    return dict(name=name, schedule=sched, seed=int(seed), updates=int(last), gen_s=sum(x["gen_s"] for x in v) / len(v),
                attempted=sum(x["attempted"] for x in v) / len(v), running=sum(e["running_sum"] for e in st) / sum(e["iters"] for e in st),
                steps=sum(e["iters"] for e in st) / len(st), w=d["keep_w"], rho_replayed=d["rho_replayed"], mean=d["pool_mean"], at_max=d["pool_at_max"])


with ThreadPoolExecutor(10) as ex:
    rows = list(ex.map(go, runs))
by = {(r["name"], r["seed"], r["schedule"]): r for r in rows}
gaps = {f"{n} s{s}": 100 * (t["gen_s"] / by[n, s, "sync"]["gen_s"] - 1) for (n, s, k), t in by.items() if k == "tail" and (n, s, "sync") in by}
out = dict(tau=fit["tau"], round_s=fit["round_s"], runs=rows, tail_gap_pct=gaps)
json.dump(out, open(OUT, "w"), indent=1)
for k, g in gaps.items():
    n, s = k.rsplit(" s", 1); t = by[n, int(s), "tail"]
    print(f"{k:28s} {g:+6.1f}   mean {t['mean']:.0f} at max {100*t['at_max']:.1f}% rho {t['rho_replayed']:.3f} w {t['w']:.3f}")
for r in rows:
    if r["name"].startswith(("early", "late")):
        print(r["name"], r["seed"], r["gen_s"])
print("sha256", hashlib.sha256(open(OUT, "rb").read()).hexdigest())
