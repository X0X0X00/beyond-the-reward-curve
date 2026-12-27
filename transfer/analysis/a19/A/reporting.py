"""A19 phase routing, structured results and estimability diagnostics."""
from math import log

from extract import TIMING, avg
import paired as sk
import squares as rs


def sk_rows(rows):
    return [r for r in rows if r["design"]=="SK"]


def eligible(r):
    return (r["valid"] and r["hardware"]=="4090 24GB" and
            r.get("cuda129",True) and not r.get("hardware_only_exclusion"))


def primary(rows, data):
    out,extra = {},{}
    out["sk"],extra["sk"] = sk.primary_sk(sk_rows(rows),data)
    full = [r for r in rows if r["design"]=="RS" and eligible(r)]
    dropped = [r for r in full if not r["a2"]]
    out["rs"],extra["rs"] = rs.primary_rs(full,data,bounded=True)
    out["rs_no_a2"],extra["rs_no_a2"] = rs.primary_rs(dropped,data)
    extra["rs"]["changes"]["drop_a2"] = rs.changes(out["rs"]["reading"],out["rs_no_a2"]["reading"])
    nonstandard = [r for r in rows if r["design"]=="RS" and not eligible(r) and r["id"] in data]
    if nonstandard:
        extra["hardware_sensitivity"], extra["hardware_sensitivity_notes"] = rs.primary_rs(
            full + nonstandard,data)
    extra["runs"] = {r["id"]:{k:data[r["id"]][k] for k in
                              (("L50","y","E","C") if r["design"]=="SK" else ("L50","y","E"))}
                     for r in rows if r["id"] in data}
    return out,extra


OUTCOMES = {
    "greedy_trunc":lambda d:d["gclip"][50],
    "untruncated":lambda d:d["uncap"],
    "lnL304050":lambda d:d["late"],
    "train_trunc":lambda d:d["train"]["41-50"]["share"],
    "train1_10":lambda d:d["train"]["1-10"]["logmean"],
    "train11_20":lambda d:d["train"]["11-20"]["logmean"],
    "train21_50":lambda d:d["train"]["21-50"]["logmean"],
}


def secondary(rows, data):
    out,extra = {},{}
    records = sk.pairs(sk_rows(rows))
    full = [r for r in rows if r["design"]=="RS" and eligible(r)]
    skvals,sknotes = sk.intersection_sk(records,data)
    rsvals,rsnotes = rs.intersection_rs(full,data)
    extra["intersection_sizes"] = {"sk":sknotes,"rs":rsnotes}
    values = {name:{k:get(d) for k,d in data.items()} for name,get in OUTCOMES.items()}
    values["intersection"] = {**skvals,**rsvals}
    for name,vals in values.items():
        a,diffs = sk.secondary_sk(records,vals)
        cells = rs.cells_of(full,vals)
        info = dict(sk_differences=diffs,cells=rs.summarize(cells))
        b = rs.estimates(cells,info,intersection=name=="intersection")
        info["missing_runs"] = [
            r["id"] for r in rows if vals.get(r["id"]) is None
        ]
        if info["missing_runs"]:
            info["reason"] = {
                "intersection":"see intersection_sizes",
                "untruncated":"excluded run, empty natural subset or nonpositive mean",
            }.get(name,"run excluded or log argument nonpositive")
        info["runs"] = vals
        out[name] = dict(sk=a,rs=b)
        extra[name] = info
    extra["sk_ci_rule"] = "requires at least two estimable pairs"
    return out,extra


def timing(rows,data):
    out,extra = {},dict(unblinded_speed=True,primary_rs_timing="rs_no_a2")
    records = sk.pairs(sk_rows(rows))
    hardware = sk.strata(records,sk.SETS["20"])
    full = [r for r in rows if r["design"]=="RS" and eligible(r)]
    extra["missing_windows"] = {k:z["time_missing"] for k,z in data.items() if z["time_missing"]}
    extra["excluded"] = [r["id"] for r in rows if not r["valid"]]
    extra["times"] = {k:z["time"] for k,z in data.items()}
    for a,b in TIMING:
        key = f"{a}_{b}"
        seconds = {k:z["time"][f"{a}-{b}"] for k,z in data.items()}
        diffs = sk.values_by_seed(records,seconds,sk.log_ratio)
        hardware_means = {name:avg(diffs[s] for s in seeds if diffs[s] is not None)
                          for name,seeds in hardware.items()}
        result = dict(sk=diffs,hw=hardware_means)
        info = dict(hw_n={name:sum(diffs[s] is not None for s in seeds)
                          for name,seeds in hardware.items()})
        logtimes = {k:log(t) for k,t in seconds.items() if t is not None}
        for name,group in (("rs",full),("rs_no_a2",[r for r in full if not r["a2"]])):
            info[name] = {}
            result[name] = rs.adjusted(group,logtimes,info[name])
            sd,df = rs.arm_sd(rs.cells_of(group,logtimes),"S")
            result[name]["sdS"] = sd
            info[name]["sdS_df"] = df
            if not df:
                info[name]["sdS_reason"] = "no residual df"
        out[key],extra[key] = result,info
    return out,extra


def analyze(rows,data,phase):
    if len(sk_rows(rows))!=40 or len([r for r in rows if r["design"]=="RS"])!=32:
        raise ValueError("Expected 40 S/K and 32 R/S positions")
    return {"primary":primary,"secondary":secondary,"timing":timing}[phase](rows,data)
