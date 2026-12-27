"""Paired K/S estimates, screening, descriptive groups and missing-pair scenarios."""
import math
from statistics import mean
from fit import M, ci, pair_stats, test_sk, within, sign
from raw import positive

LABELS = {"equal": "相等", "small": "小但能测出", "material": "实质",
          "unresolved": "未定", None: None}
SETS = {"20": range(4, 24), "18": range(6, 24)}


def indexed(rows):
    pairs = {}
    for r in rows:
        by_arm = pairs.setdefault(r["seed"], {})
        if r["arm"] in by_arm:
            raise ValueError("Duplicate SK design position")
        by_arm[r["arm"]] = r
    if sorted(pairs) != list(SETS["20"]) or any(set(c) != {"K", "S"} for c in pairs.values()):
        raise ValueError("Missing SK position in design manifest")
    return pairs


def hardware(pair):
    cards = {r["hardware"] for r in pair.values()}
    return cards.pop() if len(cards) == 1 else "mixed"


def difference(pair, key, logged=False):
    k, s = [pair[a].get(key) for a in "KS"]
    if logged:
        return math.log(k/s) if positive(s) and positive(k) else None
    return k - s if s is not None and k is not None else None


def estimate(values, minimum=2):
    data = [y for y in values if y is not None]
    d, _, se, df = pair_stats(data)
    lim = ci(d, se, df) if len(data) >= minimum else None
    low, high = lim or (None, None)
    return dict(n=len(data), mean=d, lo=low, hi=high)


def screen(results, target_n, ratio):
    complete = results["n"] == target_n
    bounds = None
    if complete and results["lo"] is not None:
        bounds = results["lo"] > 0 or results["hi"] < 0
    magnitude = None if ratio is None else not .95 <= ratio <= 1.05
    if bounds is True or magnitude is True:
        shift = True
    elif bounds is None or magnitude is None:
        shift = None
    else:
        shift = False
    return dict(shift=shift, interval=bounds, magnitude=magnitude)


def checks(eligible):
    data, details = {}, {}
    for name, key in (("exposure", "early"), ("signal", "C")):
        differences = {seed: difference(pair, key, name == "exposure")
                       for seed, pair in eligible.items()}
        summary = estimate(differences.values())
        unavailable = [s for s, x in differences.items() if x is None]
        ratio = None
        if unavailable:
            # A partial-set contrast cannot certify absence of shift.
            summary.update(mean=None, lo=None, hi=None)
        elif eligible:
            if name == "exposure":
                ratio = math.exp(summary["mean"])
            else:
                k, s = [mean(p[a][key] for p in eligible.values()) for a in "KS"]
                if k*s > 0:
                    ratio = k/s
        flags = screen(summary, len(eligible), ratio)
        data[name] = summary
        data[name + "_ratio"] = ratio
        data[name + "_shift"] = flags["shift"]
        details[name] = dict(flags, missing=unavailable, differences=differences)
        if ratio is None:
            details[name]["reason"] = ("Missing or invalid early pairs" if unavailable or not eligible
                                       else "Signal means are zero or differ in sign")
        elif len(eligible) < 2:
            details[name]["reason"] = "Insufficient pairs for interval"
    no_shift = data["exposure_shift"] is False and data["signal_shift"] is False
    return no_shift, data, details


def classification(values, no_shift):
    point, sd, se, df = pair_stats(values)
    c90 = ci(point, se, df, .90)
    c95 = ci(point, se, df)
    lo, hi = c95 or (None, None)
    lo90, hi90 = c90 or (None, None)
    name = LABELS[test_sk(c90, c95, no_shift)]
    return dict(n=len(values), mean=point, sd=sd, lo=lo, hi=hi, lo90=lo90, hi90=hi90,
                label=name, equiv=within(c90), zero=None if c95 is None else sign(c95)==0)


def for_set(pairs, d, seeds):
    eligible = {s: pairs[s] for s in seeds if d[s] is not None}
    missing = [s for s in seeds if d[s] is None]
    ok, early, audit = checks(eligible)
    values = [d[s] for s in eligible]
    result = dict(classification(values, ok), **early)
    detail = dict(planned=len(seeds), valid=len(values), missing=missing, checks=audit)
    if len(values) < 2:
        detail["reason"] = "Fewer than two valid pairs"
    if missing:
        k = len(missing)
        scenarios = {str(j): classification(values + [M]*j + [-M]*(k-j), ok)
                     for j in range(k + 1)}
        detail["endpoints"] = scenarios
        detail["stable_endpoints_only"] = (None if result["label"] is None else
                                           all(t["label"] == result["label"]
                                               for t in scenarios.values()))
        # OOM convention does not assign signs to unrelated causes.
        directed, count24 = [], 0
        for seed in missing:
            oom = [arm for arm, r in pairs[seed].items() if r.get("oom") and not r["valid"]]
            if len(oom) == 1:
                directed.append(M if oom[0] == "K" else -M)
            if any("24GB" in pairs[seed][arm]["hardware"] for arm in oom):
                count24 += 1
        detail["directed_oom"] = (classification(values + directed, ok)
                                  if len(directed) == k else {"reason": "Some missing signs unspecified"})
        detail["oom_selection_warning"] = count24 >= 3
    return result, detail


def grouped(pairs, d, field, restrict=None, with_ci=False):
    groups = {}
    for seed, pair in pairs.items():
        if restrict is not None and not restrict(pair):
            continue
        key = field(pair)
        groups.setdefault(key, []).append(d[seed])
    if with_ci:
        return {g: estimate(series, 3) for g, series in groups.items()}
    return {g: estimate(series)["mean"] for g, series in groups.items()}


def primary(pairs):
    d = {seed: difference(pair, "L50", True) for seed, pair in pairs.items()}
    main = dict(d=d)
    notes = {}
    for label, seeds in SETS.items():
        main[label], notes[label] = for_set(pairs, d, seeds)
    main["source"] = grouped(pairs, d, lambda p: p["S"]["source"], with_ci=True)
    main["hw"] = grouped(pairs, d, hardware, lambda p: p["S"]["source"] == "new", True)
    main["wave"] = grouped(pairs, d, lambda p: p["S"]["wave"], lambda p: p["S"]["seed"] >= 6)
    main["A"] = {g: estimate((d[s] for s in seeds), 3)
                 for g, seeds in (("serial", [10, 15]), ("split", [11, 22, 16, 12]))}
    notes["wave_valid"] = {w: sum(d[s] is not None for s, p in pairs.items() if p["S"]["wave"] == w)
                           for w in main["wave"]}
    notes["subgroup_rule"] = "No interval below three eligible pairs. Waves are descriptive."
    notes["dependent_on_seeds45"] = any(main["20"][k] != main["18"][k] for k in ("label", "zero"))
    return main, notes


def secondary(pairs, key):
    d = {s: difference(pair, key) for s, pair in pairs.items()}
    return {name: estimate(d[s] for s in seeds) for name, seeds in SETS.items()}


def timing(pairs, key):
    d = {s: difference(pair, key, True) for s, pair in pairs.items()}
    return dict(sk=d, hw=grouped(pairs, d, hardware))
