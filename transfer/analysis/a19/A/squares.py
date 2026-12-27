"""A19 §§3–6. R/S analysis. Physical GPU IDs never enter the design."""

from itertools import product
from math import log

from estimates import (
    ARMS, CELLS, SEEDS, SMALL_M, SQUARES, interval, latin, pooled, sd_ratio, within,
)
from extract import avg, common_subset

GROUPS = tuple(product(SQUARES, SEEDS))
HISTORY = {"h1344":log(1.344),"h151":log(1.51)}
TARGETS = {"all":SEEDS,"s2":(2,),"s3":(3,)}


def cell_id(k):
    q,s,a = k
    return f"q{q}s{s}{a}"


def cells_of(rows, values):
    cells = {k:[] for k in CELLS}
    for r in rows:
        value = values.get(r["id"])
        if value is not None:
            cells[r["square"],r["seed"],r["arm"]].append(value)
    return cells


def summarize(cells):
    return {cell_id(k):dict(n=len(v),mean=avg(v),ss=sum((z-avg(v))**2 for z in v))
            for k,v in cells.items()}


def fitted(raw, details, name):
    est,se,df,reason = raw
    if reason:
        details[name] = reason
    lo,hi = interval(est,se,df) or [None,None]
    return dict(mean=est,se=se,df=df,lo=lo,hi=hi)


def estimates(cells, info, unequal=False, intersection=False):
    missing = [cell_id(k) for k,v in cells.items() if not v]
    if missing:
        info["empty_cells"] = missing
    out = {}
    for target,seeds in TARGETS.items():
        raw = pooled(cells,seeds=seeds,unequal=unequal)
        if intersection and missing:
            raw = (None,None,None,"incomplete intersection in one or more square/seed groups")
        out[target] = fitted(raw,info,target)
    if unequal:
        return out
    for q in SQUARES:
        key = f"q{q}"
        raw = pooled(cells,squares=(q,))
        if intersection and missing:
            raw = (None,None,None,"only square-by-seed point estimates are reported")
        out[key] = fitted(raw,info,key)
        for s in SEEDS:
            k = f"q{q}s{s}"
            x,y = [cells[q,s,a] for a in ARMS]
            out[k] = avg(x)-avg(y) if x and y else None
    return out


def relation(estimate, benchmark):
    if estimate["lo"] is None:
        return None
    if estimate["lo"] > benchmark:
        return 1
    if estimate["hi"] < benchmark:
        return -1
    return 0


def reading(results):
    return {**{k:relation(results[k],0) for k in TARGETS},
            **{key:relation(results["s2"],h) for key,h in HISTORY.items()}}


def changes(reference, other):
    return {k:[v,other[k]] for k,v in reference.items() if v!=other[k]}


def opposing(first, second):
    a,b = first["mean"],second["mean"]
    return a*b<0 if a is not None and b is not None else None


def adjusted(rows, values, details):
    obj = {}
    for q in SQUARES:
        k = f"q{q}"
        subset = [r for r in rows if r["square"]==q and values.get(r["id"]) is not None]
        y = [values[r["id"]] for r in subset]
        results,rank,df,sd,_,_ = latin(subset,y)
        details[k] = dict(rank=rank,df=df,residual_sd=sd,n=len(subset))
        obj[k] = {name:fitted(raw,details[k],name) for name,raw in results.items()}
    return obj


def arm_sd(cells, arm):
    return within([cells[q,s,arm] for q,s in GROUPS])


def spread(cells, info):
    r,s = arm_sd(cells,"R"),arm_sd(cells,"S")
    ratio,bounds = sd_ratio(r,s)
    lo,hi = bounds or (None,None)
    if not bounds:
        info["ratio_reason"] = "insufficient df" if not r[1] or not s[1] else "S SD is zero"
    info["sd_relation_to_one"] = relation(dict(lo=lo,hi=hi),1)
    return dict(R=r[0],S=s[0],dfR=r[1],dfS=s[1],ratio=ratio,lo=lo,hi=hi)


def early_rs(rows, data, info):
    cells = cells_of(rows,{k:d["E"] for k,d in data.items()})
    out = {}
    for q,s in GROUPS:
        key = f"q{q}s{s}"
        r,t = [avg(cells[q,s,a]) for a in ARMS]
        ratio = r/t if t and r is not None else None
        if ratio is None:
            info[key] = "S early share is zero" if t==0 else "empty cell"
        out[key] = dict(R=r,S=t,ratio=ratio,flag=ratio is not None and ratio>.35)
    return out


def endpoint_cases(cells, reference):
    """One count of +m per incomplete cell, retaining the original equal weights."""
    needed = {k:4-len(v) for k,v in cells.items() if len(v)<4}
    if not needed:
        return dict(scenarios=[],reason="no missing runs")
    if 4 in needed.values():
        return dict(scenarios=[],reason="empty cell lacks reference mean")
    scenarios = []
    for nums in product(*(range(need+1) for need in needed.values())):
        filled = dict(cells)
        assigned = {}
        for (k,need),j in zip(needed.items(),nums):
            center = avg(cells[k])
            filled[k] = cells[k]+[center+SMALL_M]*j+[center-SMALL_M]*(need-j)
            assigned[cell_id(k)] = j
        result = estimates(filled,{})
        verdict = reading(result)
        scenarios.append(dict(plus=assigned,main=result,reading=verdict,
                              changes=changes(reference,verdict),sp=within(list(filled.values()))[0]))
    return dict(scenarios=scenarios)


def primary_rs(rows, data, bounded=False):
    y = {r["id"]:data[r["id"]]["y"] for r in rows}
    cells = cells_of(rows,y)
    sp,df = within(list(cells.values()))
    extra = dict(cells=summarize(cells),sp=sp,df=df,main={},latin={},early={},hetero={})
    main = estimates(cells,extra["main"])
    verdict = reading(main)
    welch = estimates(cells,extra["hetero"],unequal=True)
    adj = adjusted(rows,y,extra["latin"])
    comparisons = {"hetero":reading(welch),**{k:reading(w) for k,w in adj.items()}}
    extra.update(secondary_readings=comparisons,
                 changes={k:changes(verdict,v) for k,v in comparisons.items()},
                 square_opposed=opposing(main["q1"],main["q2"]),
                 seed_opposed=opposing(main["s2"],main["s3"]))
    if bounded:
        extra["bounded"] = endpoint_cases(cells,verdict)
    return dict(main=main,hetero=welch,latin=adj,sd=spread(cells,extra),
                early=early_rs(rows,data,extra["early"]),reading=verdict),extra


def intersection_rs(rows, data):
    vals,info = {},{}
    for q,s in GROUPS:
        subset = [r for r in rows if (r["square"],r["seed"])==(q,s)]
        key = f"q{q}s{s}"
        if len(subset)!=8:
            info[key] = dict(n=None,reason="fewer than eight complete runs")
        else:
            n,z = common_subset([data[r["id"]] for r in subset])
            info[key] = dict(n=n)
            if n<50 or None in z:
                info[key]["reason"] = "intersection below 50" if n<50 else "nonpositive mean"
            else:
                vals.update({r["id"]:v for r,v in zip(subset,z)})
    return vals,info
