"""Analyst A. Only read the paths explicitly indexed by the audited manifest."""

from collections import defaultdict
from hashlib import sha256
import json
from math import fsum, isfinite, log, sqrt
from pathlib import Path


UPDATES = (10, 20, 30, 40, 50)
WINDOWS = ((1, 10), (11, 20), (21, 50))
TIMING = ((3, 10), (11, 20), (21, 50), (41, 50))
LIMIT = 4064


def avg(series):
    vals = list(series)
    return fsum(vals) / len(vals) if vals else None


def ln(x):
    return log(x) if x is not None and x > 0 else None


def lines(path):
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream]


def lengths(tokenizer, rows):
    counts = []
    for i in range(0, len(rows), 128):
        enc = tokenizer(
            [row["output"] for row in rows[i:i + 128]],
            add_special_tokens=False, truncation=False, padding=False,
            return_token_type_ids=False, return_attention_mask=False,
        )
        counts.extend(map(len, enc["input_ids"]))
    if len(counts) != len(rows):
        raise ValueError("Tokenizer changed batch size")
    return counts


def signal(length, score):
    """C and its between-clipping-components term B. Each uid has weight 1."""
    n = len(length)
    z = avg(score)
    s = sqrt(fsum((x - z)**2 for x in score) / (n - 1))
    if s == 0:
        return 0., 0., 1
    a = [(x - z) / (s + 1e-6) for x in score]
    m = avg(length)
    c = avg((l - m) * v for l, v in zip(length, a))
    low = [j for j, l in enumerate(length) if l < LIMIT]
    high = [j for j, l in enumerate(length) if l >= LIMIT]
    b = 0.
    if low and high:
        q = len(high) / n
        def gap(values):
            return avg(values[j] for j in high) - avg(values[j] for j in low)
        b = q * (1 - q) * gap(length) * gap(a)
    return c, b, 0


def rollout(rows, tokenizer):
    """Never pool group IDs across updates, or align groups by row number."""
    groups = defaultdict(list)
    size = lengths(tokenizer, rows)
    for i, row in enumerate(rows):
        groups[row["uid"]].append(i)
    if len(groups) != 128 or any(len(ix) != 8 for ix in groups.values()):
        raise ValueError("Invalid rollout uid groups")
    out = []
    for ix in groups.values():
        rewards = [float(rows[i]["score"]) for i in ix]
        if not all(map(isfinite, rewards)):
            raise ValueError("Nonfinite rollout score")
        out.append(signal([size[i] for i in ix], rewards))
    c, b, zero = map(avg, zip(*out))
    return dict(C=c, B=b, zero=zero, retok=avg(size),
                retrunc=avg(x >= LIMIT for x in size))


def load_metrics(path):
    mf, = path.glob("metrics.*.jsonl")
    rows = lines(mf)
    metrics = {r["step"]: r["data"] for r in rows}
    if len(rows) != 50 or set(metrics) != set(range(1, 51)):
        raise ValueError("Unexpected metrics steps")
    return metrics


def timing(metrics, freq):
    """Unavailable steps exclude only their affected windows."""
    values, failures = {}, {}
    for first, last in TIMING:
        key = f"{first}-{last}"
        times = []
        for u in range(first, last + 1):
            data = metrics[u]
            t = data.get("timing_s/step")
            save_due = (freq > 0 and (u % freq == 0 or u == 50))
            save = data.get("timing_s/save_checkpoint", None if save_due else 0)
            if t is None or not isfinite(t):
                failures[key] = f"missing or nonfinite step time at {u}"
            elif save is None or not isfinite(save):
                failures[key] = f"missing or nonfinite checkpoint time at {u}"
            elif not (isfinite(t - save) and t > save):
                failures[key] = f"invalid corrected time at {u}"
            else:
                times.append(t - save)
        values[key] = avg(times) if key not in failures else None
    return values, failures


def trainings(metrics, first, last):
    steps = [metrics[u] for u in range(first, last + 1)]
    clips = fsum(x["dapo/clipped_responses_accepted"] for x in steps)
    sizes = [x["response_length/mean"] for x in steps]
    return dict(count=clips, share=clips / (1024 * len(steps)),
                logmean=avg(map(log, sizes)) if min(sizes) > 0 else None,
                pooled=ln(avg(sizes)))


def answers(path, tokenizer, u):
    rows = lines(path / "val_generations" / f"{u}.jsonl")
    counts = lengths(tokenizer, rows)
    prompts = {sha256(row["input"].encode()).digest(): n for row, n in zip(rows, counts)}
    if len(prompts) != 500 or len(rows) != 500:
        raise ValueError("Validation prompt set error")
    return prompts


def common_subset(runs):
    """Return the intersection size and one log mean per run, in input order."""
    keys = set.intersection(*(set(x["natural"]) for x in runs))
    if len(keys) < 50:
        return len(keys), [None] * len(runs)
    return len(keys), [ln(avg(x["natural"][k] for k in keys)) for x in runs]


def extract(row, phase, tokenizer):
    root = Path(row["path"])
    metrics = load_metrics(root)
    if phase == "timing":
        times, missing = timing(metrics, int(row.get("save_freq", 50)))
        return dict(time=times, time_missing=missing)
    hist = (phase == "history")
    train = {f"{a}-{b}": trainings(metrics, a, b) for a, b in (*WINDOWS, (41, 50))}
    greedy, clipped = {}, {}
    for u in (UPDATES if hist else ((30, 40, 50) if phase == "secondary" else (50,))):
        counts = answers(root, tokenizer, u)
        greedy[u] = avg(counts.values())
        clipped[u] = avg(n >= LIMIT for n in counts.values())
    z = dict(L50=greedy[50], y=ln(greedy[50]), L=greedy, gclip=clipped,
             E=train["1-10"]["share"], train=train, C=None)
    if hist or (phase == "primary" and row["design"] == "SK" and row["c_valid"]):
        end = 50 if hist else 10
        rolls = {u: rollout(lines(root / "rollouts" / f"{u}.jsonl"), tokenizer)
                 for u in range(1, end + 1)}
        z["C"] = avg(rolls[u]["C"] for u in range(1, 11))
        if hist:
            z["roll"] = rolls
    if hist or phase == "secondary":
        z["late"] = (avg(log(greedy[u]) for u in (30, 40, 50))
                     if all(greedy[u] > 0 for u in (30, 40, 50)) else None)
    if phase == "secondary":
        z["natural"] = {k: n for k, n in counts.items() if n < LIMIT}
        z["uncap"] = ln(avg(z["natural"].values()))
    return z
