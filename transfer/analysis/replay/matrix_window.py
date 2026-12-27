"""Tail against Sync over the first ten updates of every GRPO pair in the training matrix, measured and simulated.

    python matrix_window.py <python> <raw dir> <train.parquet> <repo> <models dir> <extract_workload.py>      (CPU only)

Simulated: simulate.py on the Sync run's own recorded lengths of updates 1-10, with the run's P, n, response limit and
number of engines, and the step-time constants fitted for its model. No Tail run enters the simulation.
Measured: timing_s/gen of the Tail run over the Sync run in the same updates. Writes matrix_window.json (aggregates).
"""
import glob, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

PY, RAW, TRAIN, REPO, MODELS, EXTRACT = sys.argv[1:7]
FIT = {"0.6b": "simulator_fit_06b.json", "1.7b": "simulator_fit.json", "4b": "simulator_fit_4b.json"}
NAME = {"0.6b": "Qwen3-0.6B-Base", "1.7b": "Qwen3-1.7B-Base", "4b": "Qwen3-4B-Base"}
V = ["s1", "s2", "s3", "len1k", "len4k", "p64", "p256", "n4", "n16"]
os.makedirs("wl", exist_ok=True); os.makedirs("sim", exist_ok=True)


def metrics(run):
    out = {}
    for p in sorted(glob.glob(run + "/metrics.*.jsonl")):
        for line in open(p):
            r = json.loads(line); d = r.get("data", r)
            if "timing_s/step" in d:
                out[r["step"]] = d
    return out


def engines(run):
    g = tp = nodes = None
    for p in sorted(glob.glob(run + "/meta/args.*")):
        for line in open(p):
            m = re.match(r"\+?trainer\.n_gpus_per_node=(\d+)", line.strip()); g = int(m[1]) if m else g
            m = re.match(r"\+?trainer\.nnodes=(\d+)", line.strip()); nodes = int(m[1]) if m else nodes
            m = re.match(r"actor_rollout_ref\.rollout\.tensor_model_parallel_size=(\d+)", line.strip()); tp = int(m[1]) if m else tp
    if g is None:  # no saved arguments: the matrix used one GPU at 0.6B and 1.7B and two at 4B
        return 2 if "/4b/" in run else 1
    return g * (nodes or 1) // (tp or 1)


def one(job):
    z, v = job
    S, T = (f"{RAW}/runs/{z}/GRPO/{z}-grpo-{s}-{v}" for s in ("sync", "tail"))
    ms, mt = metrics(S), metrics(T)
    if not ms or not mt:
        return dict(size=z, workload=v, error="no metrics")
    cap = {"len1k": 1024, "len4k": 4096}.get(v, 2048)
    P = {"p64": 64, "p256": 256}.get(v, 128); n = {"n4": 4, "n16": 16}.get(v, 8)
    e = engines(S)
    wl = f"wl/m-{z}-{v}-sync.json"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    model = f"{MODELS}/{NAME[z]}"
    if not os.path.exists(wl):
        subprocess.run([PY, "-I", EXTRACT, "--run", S, "--train", TRAIN, "--tokenizer", model, "--cap", str(cap), "--steps", "1-10",
                        "--out", wl], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    fit = json.load(open(FIT[z]))[-1]
    g = {}
    for sch in ("sync", "tail"):
        for seed in (1, 2, 3):
            o = f"sim/m-{z}-{v}-{sch}-s{seed}.json"
            subprocess.run([PY, "simulate.py", "--tau", ",".join(map(str, fit["refit"])), "--round-s", str(fit["overhead_s"]), "--",
                            "--mode", "policy", "--workload", wl, "--schedule", sch, "--steps", "1-10", "--gpus",
                            ",".join(map(str, range(e))), "--model", model, "--train", TRAIN, "--repo", REPO, "--cap", str(cap),
                            "--mnbt", str(cap + 1024), "--P", str(P), "--n", str(n), "--seed", str(seed), "--out", o],
                           check=True, stdout=subprocess.DEVNULL, env=env)
            d = json.load(open(o)); g[sch, seed] = sum(x["gen_s"] for x in d["steps"].values()); info = d
    a = lambda m, q, lo, hi: sum(m[i][q] for i in range(lo, hi + 1) if i in m) / max(1, sum(i in m for i in range(lo, hi + 1)))
    last = min(max(ms), max(mt)) // 5 * 5
    gap = lambda q, lo, hi: 100 * (a(mt, q, lo, hi) / a(ms, q, lo, hi) - 1)
    sims = [100 * (g["tail", s] / g["sync", s] - 1) for s in (1, 2, 3)]
    return dict(size=z, workload=v, limit=cap, P=P, n=n, engines=e, mean=info["pool_mean"], at_limit=info["pool_at_max"],
                rho=info["rho"], w=info["keep_w"], sim_pct=sum(sims) / 3, sim_seeds=sims, train_1_10=gap("timing_s/gen", 1, 10),
                train_all=gap("timing_s/gen", 1, last), updates=last, kept_1_10=gap("tokens/accepted_response", 1, 10),
                kept_all=gap("tokens/accepted_response", 1, last), step_1_10=gap("timing_s/step", 1, 10),
                step_all=gap("timing_s/step", 1, last))


jobs = [(z, v) for z in FIT for v in V if os.path.isdir(f"{RAW}/runs/{z}/GRPO/{z}-grpo-tail-{v}") and os.path.exists(FIT[z])]
def safe(j):
    try:
        return one(j)
    except Exception as ex:
        return dict(size=j[0], workload=j[1], error=repr(ex)[:300])
with ThreadPoolExecutor(8) as ex:
    rows = list(ex.map(safe, jobs))
json.dump(rows, open("matrix_window.json", "w"), indent=1)
for r in rows:
    print(r if "error" in r else "%s %-6s L%d e%d  mean %4.0f at limit %4.1f%% rho %.2f | sim %+6.1f  train 1-10 %+6.1f  all(%d) %+6.1f | kept 1-10 %+4.0f all %+4.0f" % (
        r["size"], r["workload"], r["limit"], r["engines"], r["mean"], 100 * r["at_limit"], r["rho"], r["sim_pct"], r["train_1_10"],
        r["updates"], r["train_all"], r["kept_1_10"], r["kept_all"]))
ok = [r for r in rows if "error" not in r]
if ok:
    print(len(ok), "pairs; sign agreement 1-10:", sum((r["sim_pct"] < 0) == (r["train_1_10"] < 0) for r in ok), " whole run:",
          sum((r["sim_pct"] < 0) == (r["train_all"] < 0) for r in ok), " mean |error| 1-10: %.1f" % (sum(abs(r["sim_pct"] - r["train_1_10"]) for r in ok) / len(ok)))
