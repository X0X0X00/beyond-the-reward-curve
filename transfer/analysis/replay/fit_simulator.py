"""Estimate the simulator's step-time constants from finished replays with one serving model, then score it.

    python fit_simulator.py <python> <train.parquet> <repo> <model dir> [0.6b|4b]  (in the replay directory; CPU only;
                                                                                default serving model: 1.7B)

Time of an engine over one update = T0 * steps + TB * sum of running requests + TC * sum of context tokens. Steps and
running requests are recorded; the context tokens come from the simulated run of the same requests, so the fit is
repeated until the constants settle. Only Sync and Tail replays are used. Writes simulator_fit.json (0.6B:
simulator_fit_06b.json, 4B: simulator_fit_4b.json).
"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

PY, TRAIN, REPO, MODEL = sys.argv[1:5]
B06, B4 = sys.argv[5:] == ["0.6b"], sys.argv[5:] == ["4b"]
CELLS = [("1.7b-osu2", 2, 4096, 5120, "1-20", (1, 2)), ("1.7b-1eng", 1, 4096, 5120, "1-10", (1, 2)),
         ("1.7b-late", 2, 4096, 5120, "1-20", (1, 2)), ("0.6b-on17b", 1, 2048, 3072, None, (1,))]
if B06:
    CELLS = [("0.6b-a100x80", 1, 2048, 3072, None, (1, 2, 3)), ("0.6b-2eng", 2, 2048, 3072, None, (1, 2)),
             ("1.7b-on06b", 2, 4096, 5120, None, (1,))]
if B4:
    CELLS = [("4b-osu2", 2, 4096, 5120, None, (1, 2))]


def load(p):
    d = json.load(open(p))
    return {int(k): v for k, v in d["steps"].items()}


def sim(tau, round_s, setting, eng, cap, mnbt, sched, seed, last):
    o = f"sim/fit-{setting}-{sched}-s{seed}.json"
    subprocess.run([PY, "simulate.py", "--tau", ",".join(map(str, tau)), "--round-s", str(round_s), "--", "--mode", "policy",
                    "--workload", f"wl/{setting}-sync.json", "--schedule", sched, "--steps", f"1-{last}", "--gpus",
                    ",".join(map(str, range(eng))), "--model", MODEL, "--train", TRAIN, "--repo", REPO, "--cap", str(cap),
                    "--mnbt", str(mnbt), "--seed", str(seed), "--out", o], check=True, stdout=subprocess.DEVNULL)
    return load(o)


os.makedirs("sim", exist_ok=True)
runs = []
for setting, eng, cap, mnbt, _, seeds in CELLS:
    for seed in seeds:
        for sched in ("sync", "tail"):
            real = load(f"out/{setting}-policy-{sched}-s{seed}-fresh.json")
            runs.append((setting, eng, cap, mnbt, sched, seed, real))
tau, round_s, hist = (0.0073, 3.7e-5, 0.0), 0.2, []
for it in range(4):
    with ThreadPoolExecutor(8) as ex:
        sims = list(ex.map(lambda r: sim(tau, round_s, *r[:6], max(r[6])), runs))
    X, y, over = [], [], []
    for r, s in zip(runs, sims):
        for u, v in r[6].items():
            over.append((v["gen_s"] - max(e["t_last"] - e["t_first"] for e in v["engine_stats"])) / len(v["rounds"]))
            for e, f in zip(v["engine_stats"], s[u]["engine_stats"]):
                X.append((e["iters"], e["running_sum"], f["ctx_sum"] * e["gen_tokens"] / f["gen_tokens"]))
                y.append(e["t_last"] - e["t_first"])
    X, y = np.array(X), np.array(y)
    c = np.linalg.lstsq(X / y[:, None], np.ones(len(y)), rcond=None)[0]
    err = X @ c / y - 1
    score = []
    for (setting, eng, cap, mnbt, sched, seed, real), s in zip(runs, sims):
        if sched != "tail":
            continue
        n = max(real) // 5 * 5
        k = next(i for i, q in enumerate(runs) if q[0] == setting and q[5] == seed and q[4] == "sync")
        n = min(n, max(runs[k][6]) // 5 * 5)
        g = lambda d: sum(d[u]["gen_s"] for u in range(1, n + 1))
        score.append(dict(setting=setting, seed=seed, updates=n, real_pct=100 * (g(real) / g(runs[k][6]) - 1),
                          sim_pct=100 * (g(s) / g(sims[k]) - 1), sync_time_ratio=g(sims[k]) / g(runs[k][6]),
                          tail_time_ratio=g(s) / g(real)))
    hist.append(dict(tau=list(tau), round_s=round_s, refit=c.tolist(), engine_time_rms_pct=100 * float(np.sqrt((err ** 2).mean())),
                     overhead_s=float(np.mean(over)), tail=score))
    print(json.dumps(hist[-1]))
    tau, round_s = tuple(float(x) for x in c), float(np.mean(over))
json.dump(hist, open("simulator_fit_06b.json" if B06 else "simulator_fit_4b.json" if B4 else "simulator_fit.json", "w"), indent=1)
