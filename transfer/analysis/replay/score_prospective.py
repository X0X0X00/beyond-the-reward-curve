"""Score of the amendment-3 call: 100 (t_chosen / min(t_Tail, t_Sync) - 1), t = mean over updates 21-50 of
timing_s/step - timing_s/save_checkpoint (same definition as prospective_rule.py). Prints aggregates only."""
import glob, json, sys
T = "timing_s/step"
def rows(run):
    out = {}
    for p in sorted(glob.glob(run + "/metrics.*.jsonl")):
        for line in open(p):
            try: r = json.loads(line)
            except ValueError: continue
            s = r.get("step"); d = r.get("data", r)
            if isinstance(s, int) and T in d: out[s] = d
    return out
def t(run, lo, hi):
    x = [run[i][T] - run[i].get("timing_s/save_checkpoint", 0) for i in range(lo, hi + 1) if i in run]
    return sum(x) / len(x), len(x)
S, Tl, call = rows(sys.argv[1]), rows(sys.argv[2]), sys.argv[3]
res = {}
for w in [(1, 10), (11, 20), (21, 50), (31, 50), (21, 30), (31, 40), (41, 50)]:
    (a, na), (b, nb) = t(S, *w), t(Tl, *w)
    res[f"{w[0]}-{w[1]}"] = {"sync_s": round(a, 2), "tail_s": round(b, 2), "n": [na, nb], "tail_vs_sync_pct": round(100 * (b / a - 1), 2)}
a, b = t(S, 21, 50)[0], t(Tl, 21, 50)[0]
chosen = a if call == "sync" else b
res["score"] = {"call": call, "score": round(100 * (chosen / min(a, b) - 1), 3), "always_sync": round(100 * (a / min(a, b) - 1), 3),
                "always_tail": round(100 * (b / min(a, b) - 1), 3), "right": chosen <= min(a, b)}
print(json.dumps(res, indent=1))
