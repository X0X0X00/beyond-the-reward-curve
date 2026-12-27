"""Backtest of the two proposed prospective rules, and the target pilot on disjoint windows with its cost (CPU, raw logs)."""
import glob, json, math, sys
from statistics import median, mean
RAW = "raw"; S3 = ("sync", "tail", "sorted"); A = ("grpo", "ppo", "dapo"); Z = ("0.6b", "1.7b", "4b")
V = ["s1", "s2", "s3", "len1k", "len4k", "p64", "p256", "n4", "n16"]
def load(z, a, s, v):
    out = {}
    for p in sorted(glob.glob(f"{RAW}/runs/{z}/{a.upper()}/{z}-{a}-{s}-{v}/metrics.*.jsonl")):
        for line in open(p):
            try: r = json.loads(line)
            except ValueError: continue
            d = r.get("data", r)
            if "timing_s/step" in d: out[r["step"]] = d
    w = [d.get("timing_s/update_weights", 0.0) for d in out.values()]; lim = max(10.0, 5 * median(w))
    return {k: d for k, d in out.items() if d.get("timing_s/update_weights", 0.0) <= lim}
def m(run, q, lo, hi):
    x = [run[i][q] - (run[i].get("timing_s/save_checkpoint", 0) if q == "timing_s/step" else 0) for i in range(lo, hi + 1) if i in run and q in run[i]]
    return sum(x) / len(x) if x else float("nan")
T, AT, KT = "timing_s/step", "tokens/attempted_response", "tokens/accepted_response"
pairs = []
for z in Z:
    for a in A:
        for v in V:
            R = {s: load(z, a, s, v) for s in ("sync", "tail")}
            last = min(max(R["sync"]), max(R["tail"]))
            pairs.append(dict(z=z, a=a, v=v, R=R, last=last))
def rt(p, q, lo, hi): return m(p["R"]["tail"], q, lo, hi) / m(p["R"]["sync"], q, lo, hi)
def codex(p):
    rtB = rt(p, T, 11, 20); x = [rt(p, AT, 11, 20) / rt(p, AT, 1, 10), rt(p, KT, 11, 20) / rt(p, KT, 1, 10)]
    S = rtB * max(1.0, median(x)); return "tail" if S < 1 else "sync"
def gemini(p):
    g = lambda lo, hi: rt(p, T, lo, hi) - 1
    dt = (10 / 7.5) * (g(11, 20) - g(6, 10))
    dw = (10 / 7.5) * 0.5 * ((rt(p, AT, 11, 20) - rt(p, AT, 6, 10)) + (rt(p, KT, 11, 20) - rt(p, KT, 6, 10)))
    gh = g(11, 20) + 1.5 * median([dt, dw]); return "tail" if gh < -0.02 else "sync"
rules = {"always Sync": lambda p: "sync", "limit only": lambda p: "tail" if p["v"] == "len4k" else "sync",
         "pilot 1-10": lambda p: "tail" if rt(p, T, 1, 10) < 1 else "sync", "pilot 11-20": lambda p: "tail" if rt(p, T, 11, 20) < 1 else "sync",
         "pilot 1-20": lambda p: "tail" if rt(p, T, 1, 20) < 1 else "sync", "Codex rule": codex, "Gemini rule": gemini}
def score(sel, lo, hi_of, label):
    print(f"\n== target: mean seconds per update over updates {lo}-{label}, {len(sel)} pairs; Tail better in "
          f"{sum(m(p['R']['tail'], T, lo, hi_of(p)) < m(p['R']['sync'], T, lo, hi_of(p)) for p in sel)}")
    for name, f in rules.items():
        hit, reg, tp, fp, fn = 0, [], 0, 0, 0
        for p in sel:
            t = {s: m(p["R"][s], T, lo, hi_of(p)) for s in ("sync", "tail")}; best = min(t, key=t.get); c = f(p)
            hit += c == best; reg.append(100 * (t[c] / t[best] - 1))
            tp += c == "tail" and best == "tail"; fp += c == "tail" and best == "sync"; fn += c == "sync" and best == "tail"
        by = {a: sum(f(p) == min(("sync", "tail"), key=lambda s: m(p['R'][s], T, lo, hi_of(p))) for p in sel if p['a'] == a) for a in A}
        print(f"{name:12s} right {hit:2d}/{len(sel)}  mean loss {mean(reg):5.2f}%  worst {max(reg):5.1f}%  Tail calls right/wrong/missed {tp}/{fp}/{fn}  by algo {by}")
score(pairs, 21, lambda p: 50, "50")
score([p for p in pairs if p["last"] >= 100], 21, lambda p: 100, "100")
# target pilot over 3-20 on disjoint windows, with its cost, on the 42 tasks; truth and cost from the same logs
W = ("default", "len1k", "len4k", "p64", "p256", "n4", "n16")
runs = {}
def R(z, a, w, s):
    k = (z, a, w, s)
    if k not in runs: runs[k] = [load(z, a, s, f"s{i}") for i in (1, 2, 3)] if w == "default" else [load(z, a, s, w)]
    return runs[k]
def mt(z, a, w, s, lo, hi): return mean(m(r, T, lo, hi) for r in R(z, a, w, s))
print("\n== 42 tasks, three schedules: choose, then score on later updates only; pilot charged for the two schedules not kept")
for H in (50, 100):
    tasks = [(lo, hi, a, w) for lo, hi in (("0.6b", "1.7b"), ("1.7b", "4b")) for a in A for w in W if H == 50 or w == "default"]
    for n in (10, 20, 30):
        res = {"always Sync": [], "reuse full source run": [], f"target pilot 3-{n}": [], f"target pilot 3-{n}, cost charged": []}
        hits = {k: 0 for k in res}
        for lo, hi, a, w in tasks:
            later = {s: mt(hi, a, w, s, n + 1, H) for s in S3}; best = min(later, key=later.get)
            src = min(S3, key=lambda s: mt(lo, a, w, s, 3, 50)); pil = min(S3, key=lambda s: mt(hi, a, w, s, 3, n))
            tot = lambda c: later[c] * (H - n)
            base = later["sync"] * (H - n)
            cost = sum(mt(hi, a, w, s, 3, n) * (n - 2) for s in S3 if s != pil)
            for k, c, extra in (("always Sync", "sync", 0), ("reuse full source run", src, 0), (f"target pilot 3-{n}", pil, 0), (f"target pilot 3-{n}, cost charged", pil, cost)):
                res[k].append(100 * (1 - (tot(c) + extra) / base)); hits[k] += c == best
        print(f" horizon {H}, pilot {n}: " + "; ".join(f"{k}: right {hits[k]}/{len(tasks)}, saving vs Sync on updates {n+1}-{H} {mean(v):+.2f}%" for k, v in res.items()))
