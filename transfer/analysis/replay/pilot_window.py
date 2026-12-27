"""Does the schedule that is fastest in the first updates stay the fastest? All 189 matrix runs (CPU, reads timing logs).

    python pilot_window.py <raw dir>          raw/runs/<size>/<ALGO>/<run>/metrics.*.jsonl

Rule fixed before looking at PPO, DAPO or Sorted: choose the faster schedule by total seconds per update over a pilot window and
score it on the updates after the window. Tail and Sync use updates 1-10 (two Tail cycles), three-way choices updates 1-20 (whole
cycles of Tail and Sorted). Baselines: always Sync, always Tail, and the response limit alone (Sync up to 2K, Tail at 4K).
Exclusions follow the paper: an update whose weight synchronisation stalls (> max(10 s, 5 x run median)) is left out. The first two
updates stay in, because a Tail cycle needs whole windows; `--skip-warmup` moves the windows to 6-15 and 6-25.
"""
import glob, json, os, sys
from statistics import median

RAW = sys.argv[1]; SKIP = "--skip-warmup" in sys.argv
V = ["s1", "s2", "s3", "len1k", "len4k", "p64", "p256", "n4", "n16"]
S = ("sync", "tail", "sorted")


def load(run):
    out = {}
    for p in sorted(glob.glob(run + "/metrics.*.jsonl")):
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            d = r.get("data", r)
            if "timing_s/step" in d:
                out[r["step"]] = d
    if not out:
        return out
    w = [d.get("timing_s/update_weights", 0.0) for d in out.values()]
    lim = max(10.0, 5 * median(w))
    return {s: d for s, d in out.items() if d.get("timing_s/update_weights", 0.0) <= lim}


def mean(m, q, lo, hi):
    x = [m[i][q] for i in range(lo, hi + 1) if i in m and q in m[i]]
    return sum(x) / len(x) if x else None


rows, missing = [], []
for z in ("0.6b", "1.7b", "4b"):
    for a in ("grpo", "ppo", "dapo"):
        for v in V:
            M = {s: load(f"{RAW}/runs/{z}/{a.upper()}/{z}-{a}-{s}-{v}") for s in S}
            bad = [s for s in S if not M[s]]
            if bad:
                missing.append((z, a, v, bad)); continue
            last = min(max(M[s]) for s in S)
            r = dict(size=z, algo=a, workload=v, updates=last)
            for q, k in (("timing_s/step", "step"), ("timing_s/gen", "gen"), ("tokens/accepted_response", "kept")):
                p2, p3 = ((6, 15), (6, 25)) if SKIP else ((1, 10), (1, 20))
                for w, (lo, hi) in dict(pilot2=p2, rest2=(p2[1] + 1, last), pilot3=p3, rest3=(p3[1] + 1, last), all=(1, last), late=(last - 19, last)).items():
                    r[f"{k}_{w}"] = {s: mean(M[s], q, lo, hi) for s in S}
            rows.append(r)
out = dict(skip_warmup=SKIP, missing=missing, rows=rows)


def two(r, k, w):
    return 100 * (r[f"{k}_{w}"]["tail"] / r[f"{k}_{w}"]["sync"] - 1)


def report(sel, name):
    n = len(sel)
    if not n:
        return
    for k in ("step", "gen"):
        flips = [r for r in sel if (two(r, k, "pilot2") < 0) != (two(r, k, "rest2") < 0)]
        rules = {"pilot": lambda r: "tail" if two(r, k, "pilot2") < 0 else "sync", "always sync": lambda r: "sync", "always tail": lambda r: "tail",
                 "limit only": lambda r: "tail" if r["workload"] == "len4k" else "sync"}
        s = []
        for rn, f in rules.items():
            reg = [100 * (r[f"{k}_rest2"][f(r)] / min(r[f"{k}_rest2"]["tail"], r[f"{k}_rest2"]["sync"]) - 1) for r in sel]
            s.append(f"{rn}: right {sum(x == 0 for x in reg)}/{n}, mean loss {sum(reg)/n:.2f}%, worst {max(reg):.1f}%")
        drift = [two(r, k, "late") - two(r, k, "pilot2") for r in sel]
        print(f"[{name}] {k}: Tail-Sync sign changes after the pilot {len(flips)}/{n} (Tail wins pilot, loses rest: "
              f"{sum(two(r, k, 'pilot2') < 0 for r in flips)}); gap moves against Tail in {sum(d > 0 for d in drift)}/{n}, median {median(drift):+.1f} pp")
        print("     " + "; ".join(s))
    b = lambda r, w: min(S, key=lambda s: r[f"step_{w}"][s])
    hit = sum(b(r, "pilot3") == b(r, "rest3") for r in sel)
    reg = [100 * (r["step_rest3"][b(r, "pilot3")] / min(r["step_rest3"].values()) - 1) for r in sel]
    print(f"     three schedules, step: pilot winner is right {hit}/{n}, mean loss {sum(reg)/n:.2f}%, worst {max(reg):.1f}%")


print(len(rows), "groups of three runs; missing", missing)
report(rows, "all")
for a in ("grpo", "ppo", "dapo"):
    report([r for r in rows if r["algo"] == a], a)
for z in ("0.6b", "1.7b", "4b"):
    report([r for r in rows if r["size"] == z], z)
for w, f in (("1K", ["len1k"]), ("4K", ["len4k"]), ("2K", [v for v in V if not v.startswith("len")])):
    report([r for r in rows if r["workload"] in f], w)
json.dump(out, open("pilot_window%s.json" % ("_skip" if SKIP else ""), "w"), indent=1)
