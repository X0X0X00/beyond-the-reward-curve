"""A19 §§1, 4, 5 and 6.2. S/K pairs, measured on the unpatched path."""
from math import exp, log, sqrt

from estimates import LOWER, UPPER, M, SW, interval, variance
from extract import avg, common_subset

SETS = {"20":range(4,24), "18":range(6,24)}
SUBSETS = {"serial":(10,15), "split":(11,22,16,12)}


def describe(values, min_ci=2):
    n = len(values)
    d = avg(values)
    ci = [None,None]
    if n >= min_ci:
        ci = interval(d, sqrt(variance(values) / n), n-1)
    return dict(n=n,mean=d,lo=ci[0],hi=ci[1])


def difference(x, y):
    return x - y if x is not None and y is not None else None


def log_ratio(x, y):
    return log(x / y) if x and y and x > 0 and y > 0 else None


def classify(ci90, ci95, early_ok):
    equiv = ci90[0] >= LOWER and ci90[1] <= UPPER
    zero = ci95[0] <= 0 <= ci95[1]
    if equiv and zero and early_ok:
        label = "相等"
    elif equiv and not zero:
        label = "小但能测出"
    elif ci95[0] > UPPER or ci95[1] < LOWER:
        label = "实质"
    else:
        label = "未定"
    return dict(label=label,equiv=equiv,zero=zero)


def assessed(values, early_ok):
    obj = describe(values)
    n = len(values)
    if n < 2:
        return dict(**obj,sd=None,lo90=None,hi90=None,label=None,equiv=None,zero=None)
    sd = sqrt(variance(values))
    c90 = interval(obj["mean"],sd/sqrt(n),n-1,.90)
    flags = classify(c90,[obj["lo"],obj["hi"]],early_ok)
    return dict(**obj,sd=sd,lo90=c90[0],hi90=c90[1],**flags)


def pairs(rows):
    """Return a dictionary of K,S records at each planned seed, including exclusions."""
    by_key = {(r["seed"],r["arm"]):r for r in rows}
    return {s:(by_key[s,"K"],by_key[s,"S"]) for s in SETS["20"]}


def values_by_seed(records, values, op=difference):
    return {s:op(values.get(k["id"]),values.get(v["id"])) for s,(k,v) in records.items()}


def early(values, log_scale):
    fn = log_ratio if log_scale else difference
    diffs = {s:fn(*v) for s,v in values.items()}
    unavailable = [s for s,d in diffs.items() if d is None]
    details = {"unavailable_seeds":unavailable, "diffs":diffs}
    ratio = None
    if unavailable or not values:
        summary = dict(n=len(values)-len(unavailable),mean=None,lo=None,hi=None)
        details["reason"] = "missing or invalid contrast on required pairs" if values else "no valid pairs"
    else:
        summary = describe(list(diffs.values()))
        if log_scale:
            ratio = exp(summary["mean"])
        else:
            a,b = map(avg,zip(*values.values()))
            details.update(mean_K=a,mean_S=b)
            if (a>0 and b>0) or (a<0 and b<0):
                ratio = a / b
            else:
                details["ratio_reason"] = "C means zero or opposite signs"
        if len(diffs)<2:
            details["reason"] = "fewer than two pairs"
    shifted_ci = (not (summary["lo"] <= 0 <= summary["hi"])
                  if summary["lo"] is not None else None)
    shifted_size = None if ratio is None else not .95 <= ratio <= 1.05
    shift = (True if shifted_ci or shifted_size else
             None if shifted_ci is None or shifted_size is None else False)
    details.update(interval_shift=shifted_ci, magnitude_shift=shifted_size)
    return summary,ratio,shift,details


def sk_set(planned, records, d, data):
    valid = [s for s in planned if d[s] is not None]
    missing = [s for s in planned if d[s] is None]
    values = [d[s] for s in valid]
    details = dict(planned=len(planned),valid=valid,missing=missing,step_a_passed=True)
    out = {}
    for name,key in (("exposure","E"),("signal","C")):
        raw = {s:tuple(data[r["id"]][key] for r in records[s]) for s in valid}
        result,ratio,shift,details[name] = early(raw,key=="E")
        out.update({name:result,name+"_ratio":ratio,name+"_shift":shift})
    ok = out["signal_shift"] is False and out["exposure_shift"] is False
    out.update(assessed(values,ok))
    if len(valid)<2:
        details["reason"] = "fewer than two valid pairs"
    if missing:
        k = len(missing)
        scenarios = [dict(plus=j,**assessed(values+[M]*j+[-M]*(k-j),ok))
                     for j in range(k+1)]
        changes = [x["plus"] for x in scenarios if x["label"] != out["label"]]
        oom,oom24 = {},[]
        for s in missing:
            excluded = [r for r in records[s] if not r["valid"] and r.get("oom")]
            if any(r["hardware"]=="4090 24GB" for r in excluded):
                oom24.append(s)
            if len(excluded)==1:
                oom[s] = M if excluded[0]["arm"]=="K" else -M
        details.update(endpoints=scenarios,changed_at=changes,
                       endpoints_invariant=(not changes if out["label"] else None),
                       oom_assignment=oom, oom_24GB=oom24,oom_selection_warning=len(oom24)>=3)
        if oom:
            details["directional_oom"] = assessed(values+list(oom.values()),ok)
        details["unassigned_non_oom_or_ambiguous"] = [s for s in missing if s not in oom]
    return out,details


def strata(records, valid_seeds):
    groups = {}
    for s in valid_seeds:
        k,v = records[s]
        key = k["hardware"] if k["hardware"] == v["hardware"] else "mixed"
        groups.setdefault(key,[]).append(s)
    return groups


def primary_sk(rows, data):
    records = pairs(rows)
    d = values_by_seed(records,{k:z["L50"] for k,z in data.items()},log_ratio)
    out = dict(d=d)
    info = dict(path="unpatched",nominal_intervals=True,
                benchmark_b=dict(sw=SW,df=12,F=3.11,contrast=.0071,lo=-.111,hi=.125,
                                 s2=-.0057,s3=.0199,single_sd=sqrt(2)*SW))
    for key,seeds in SETS.items():
        out[key],info[key] = sk_set(seeds,records,d,data)
    info["depends_on_4_5"] = any(out["20"][k]!=out["18"][k] for k in ("label","zero"))
    info["reason_by_seed"] = {s:[r.get("reason") or "run not accepted" for r in records[s]
                                  if not r["valid"]] or ["nonpositive length"]
                              for s in info["20"]["missing"]}
    source = {src:[s for s,v in records.items() if v[0]["source"] == src]
              for src in ("old","archive","new")}
    hardware = strata(records,source["new"])
    waves = {w:[s for s,(k,v) in records.items() if k["wave"] == w] for w in range(1,10)}
    def usable(seeds):
        return [d[s] for s in seeds if d[s] is not None]
    info["wave_n"] = {w:len(usable(seeds)) for w,seeds in waves.items()}
    out["wave"] = {w:avg(usable(seeds)) for w,seeds in waves.items()}
    for key,groups in (("source",source),("hw",hardware),("A",SUBSETS)):
        out[key] = {name:describe(usable(seeds),3) for name,seeds in groups.items()}
        info[key+"_seeds"] = {name:list(seeds) for name,seeds in groups.items()}
        points = [obj["mean"] for obj in out[key].values() if obj["mean"] is not None]
        info[key+"_opposed"] = bool(points and min(points)<0<max(points))
    info["stratum_ci_rule"] = "points only below 3 valid pairs; waves always point only"
    return out,info


def secondary_sk(records, vals):
    diffs = values_by_seed(records,vals)
    return {name:describe([diffs[s] for s in seeds if diffs[s] is not None])
            for name,seeds in SETS.items()},diffs


def intersection_sk(records, data):
    vals,info = {},{}
    for s,pair in records.items():
        if any(r["id"] not in data for r in pair):
            info[s] = dict(n=None,reason="incomplete pair")
        else:
            count,means = common_subset([data[r["id"]] for r in pair])
            info[s] = dict(n=count)
            if count<50 or None in means:
                info[s]["reason"] = "intersection below 50" if count<50 else "nonpositive mean"
            vals.update({r["id"]:v for r,v in zip(pair,means)})
    return vals,info
