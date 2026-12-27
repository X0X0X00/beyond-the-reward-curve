"""On the paper's 42 target tasks: a short pilot on the target itself against reusing the winner of the full smaller run.

    python pilot_vs_reuse.py pilot_raw.json    (made by --collect <raw dir> on the host with the logs)

Per run: mean seconds per update in windows of updates, with the paper's rule of leaving out weight-synchronisation stalls and the
first two updates of an attempt. Truth: the paper's measure, updates 3-50. Tasks at the default workload average three seeds.
The target pilot shares its window with the truth, which favours the pilot; "rest" scores it on the updates after the pilot only.
"""
import glob, json, sys
from statistics import median

S = ("sync", "tail", "sorted"); A = ("grpo", "ppo", "dapo"); Z = ("0.6b", "1.7b", "4b")
W = ("default", "len1k", "len4k", "p64", "p256", "n4", "n16")
if sys.argv[1] == "--collect":
    out = {}
    for run in sorted(glob.glob(sys.argv[2] + "/runs/*/*/*/")):
        d = {}
        for p in sorted(glob.glob(run + "metrics.*.jsonl")):
            for line in open(p):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                x = r.get("data", r)
                if "timing_s/step" in x:
                    d[r["step"]] = [round(x["timing_s/step"], 2), round(x.get("timing_s/gen", 0), 2), round(x.get("timing_s/update_weights", 0), 2), int(x.get("tokens/accepted_response", 0))]
        if d:
            out[run.rstrip("/").split("/")[-1]] = d
    json.dump(out, open("pilot_raw.json", "w")); print(len(out), "runs"); raise SystemExit
D = {k: {int(s): v for s, v in d.items()} for k, d in json.load(open(sys.argv[1])).items()}


def win(run, lo, hi):
    d = D[run]; lim = max(10.0, 5 * median(v[2] for v in d.values()))
    x = [v[0] for s, v in d.items() if lo <= s <= hi and s > 2 and v[2] <= lim]
    return sum(x) / len(x)


def t(z, a, w, s, lo, hi):
    runs = [f"{z}-{a}-{s}-s{k}" for k in (1, 2, 3)] if w == "default" else [f"{z}-{a}-{s}-{w}"]
    return sum(win(r, lo, hi) for r in runs) / len(runs)


tasks = [(lo, hi, a, w) for lo, hi in (("0.6b", "1.7b"), ("1.7b", "4b")) for a in A for w in W]
full = lambda z, a, w: {s: t(z, a, w, s, 3, 50) for s in S}
arg = lambda m: min(S, key=lambda s: m[s])
rules = {"reuse, small model, updates 3-50": lambda q: arg(full(q[0], *q[2:])), "always Sync": lambda q: "sync"}
for n in (10, 20, 30):
    rules[f"reuse, small model, updates 3-{n}"] = lambda q, n=n: arg({s: t(q[0], *q[2:], s, 3, n) for s in S})
    rules[f"pilot on target, updates 3-{n}"] = lambda q, n=n: arg({s: t(q[1], *q[2:], s, 3, n) for s in S})
res = {}
for name, f in rules.items():
    pick = [f(q) for q in tasks]; F = [full(q[1], *q[2:]) for q in tasks]
    hit = sum(p == arg(m) for p, m in zip(pick, F)); sav = [100 * (1 - m[p] / m["sync"]) for p, m in zip(pick, F)]; loss = [100 * (m[p] / min(m.values()) - 1) for p, m in zip(pick, F)]
    res[name] = dict(hits=hit, saving_vs_sync=sum(sav) / 42, loss_vs_best=sum(loss) / 42, worst_loss=max(loss), picks={s: pick.count(s) for s in S})
    print(f"{name:36s} hits {hit}/42  saving vs Sync {sum(sav)/42:+.2f}%  loss vs best {sum(loss)/42:.2f}%  worst {max(loss):.1f}%  picks {res[name]['picks']}")
F = [full(q[1], *q[2:]) for q in tasks]; print("winners", {s: sum(arg(m) == s for m in F) for s in S})
# Tail minus Sync by window, all 63 cells
print("\nTail against Sync, seconds per update, median over cells (negative: Tail faster)")
for a in A:
    print(a, "  ".join(f"{lo}-{hi} {median(100*(t(z,a,w,'tail',lo,hi)/t(z,a,w,'sync',lo,hi)-1) for z in Z for w in W):+.1f}" for lo, hi in ((3, 10), (11, 20), (21, 30), (31, 40), (41, 50))))
json.dump(res, open("pilot_vs_reuse.json", "w"), indent=1)
