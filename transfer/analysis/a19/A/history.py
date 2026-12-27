"""Reproduce the 16 historical runs from manifest-indexed raw aggregates.

The original four calibration runs and C's file-integrity metadata are external
to this target. This module never opens a reference result or another analysis.
"""
from math import exp, log, sqrt
import numpy as np
from scipy.stats import t, f

from estimates import LOWER, UPPER, SEEDS, critical, interval, latin, variance, within
from extract import avg, UPDATES, WINDOWS


def by_cell(runs, y):
    return {key: [v for r, v in zip(runs, y) if r["arm"] + str(r["seed"]) == key]
            for key in ("S2", "S3", "K2", "K3")}


def means(cells):
    return {k: avg(y) for k, y in cells.items()}


def contains_zero(ci):
    return bool(ci[0] <= 0 <= ci[1])


def label(ci90, ci95, allow=True):
    inside = ci90[0] >= LOWER and ci90[1] <= UPPER
    outside = ci95[0] > UPPER or ci95[1] < LOWER
    zero = contains_zero(ci95)
    decision = "unresolved"
    if inside and zero and allow:
        decision = "equal within tolerance"
    elif inside and not zero:
        decision = "small detectable"
    elif outside:
        decision = "material"
    return dict(label=decision, ci90_inside_region=inside,
                ci95_includes_0=zero, ci95_entirely_beyond_one_boundary=outside,
                difference_from_0_detectable=not zero)


def both(d, se, df):
    return dict(se=se, df=df, ci90=interval(d, se, df, .9), ci95=interval(d, se, df))


def tested(d, se, df):
    result = both(d, se, df)
    result.update(label(result["ci90"], result["ci95"]))
    return result


def p2(d, se, df):
    return float(2 * t.sf(abs(d / se), df))


def table(r, z):
    length = {int(k): v for k, v in z["L"].items()}
    share = {int(k): v for k, v in z["gclip"].items()}
    rolls = {int(k): v for k, v in z["roll"].items()}
    row = dict(stamp=r["id"], cell=r["arm"] + str(r["seed"]), tag="r" + str(r["wave"]),
               wave=r["wave"], gpu=r["slot"], clip_count_1_10=z["train"]["1-10"]["count"],
               C_1_10=z["C"], B_1_10=avg(rolls[u]["B"] for u in range(1, 11)),
               trunc_retok_1_10=avg(rolls[u]["retrunc"] for u in range(1, 11)),
               mean_lnL30_50=z["late"], ln_L50_L20=log(length[50] / length[20]))
    for u in UPDATES:
        row[f"L{u}"] = length[u]
        row[f"lnL{u}"] = log(length[u])
        row[f"greedy_trunc{u}"] = share[u]
    row["growth"] = (row["lnL40"] + row["lnL50"] - row["lnL10"] - row["lnL20"]) / 2
    extra = {"zero_adv_1_10": avg(rolls[u]["zero"] for u in range(1, 11))}
    for a, b in WINDOWS:
        trainer = z["train"][f"{a}-{b}"]
        row[f"trunc_{a}_{b}"] = trainer["share"]
        row[f"loglen_{a}_{b}"] = trainer["logmean"]
        extra[f"loglen_pooled_{a}_{b}"] = trainer["pooled"]
        extra[f"loglen_retok_{a}_{b}"] = avg(log(rolls[u]["retok"]) for u in range(a, b+1))
    return row, extra


def spread(runs, y):
    cells = by_cell(runs, y)
    center = means(cells)
    s, df = within(list(cells.values()))
    sS, _ = within([cells["S2"], cells["S3"]])
    sK, _ = within([cells["K2"], cells["K3"]])
    return dict(s_w=s, df=df, s_S=sS, s_K=sK, F=(sK / sS)**2,
                cell_sd={k: sqrt(variance(v)) for k, v in cells.items()}, cell_mean=center,
                ss={k: variance(v) * (len(v)-1) for k, v in cells.items()})


def timepoint(runs, raw):
    y = list(map(log, raw))
    d = spread(runs, y)
    d.pop("ss")
    d.pop("df")
    m = d["cell_mean"]
    for arm in ("K", "S"):
        d["mean_" + arm] = avg([m[arm+"2"], m[arm+"3"]])
    d["diff"] = d["mean_K"] - d["mean_S"]
    d["D"] = d["diff"] / d["s_w"]
    d["F_p2_descriptive"] = float(2*min(f.sf(d["F"], 6, 6), f.cdf(d["F"], 6, 6)))
    d["seed2_diff"], d["seed3_diff"] = m["K2"] - m["S2"], m["K3"] - m["S3"]
    raw_sd = within(list(by_cell(runs, raw).values()))[0]
    raw_diff = avg(raw[8:]) - avg(raw[:8])
    d["raw_scale"] = dict(diff=raw_diff, s_w=raw_sd, D=raw_diff / raw_sd)
    sS, sK = sqrt(variance(y[:8])), sqrt(variance(y[8:]))
    d["alt_arm_sd_8_runs_7df"] = dict(s_S=sS, s_K=sK, F=(sK / sS)**2)
    return d


def trends(points):
    series = list(points.values())
    obj = dict(F=[v["F"] for v in series], F_p2=[v["F_p2_descriptive"] for v in series],
               sK_over_sS=[v["s_K"]/v["s_S"] for v in series])
    for name, seq in (("absD", [abs(v["D"]) for v in series]),
                      ("s_w", [v["s_w"] for v in series])):
        obj[name] = seq
        obj[name+"_strictly_increasing"] = all(x < y for x, y in zip(seq, seq[1:]))
        obj[name+"_last_gt_first"] = seq[-1] > seq[0]
        obj[name+"_slope"] = float(np.polyfit(UPDATES, seq, 1)[0])
    return obj


def secondary(runs, vals):
    contrasts, _, df, sw, beta, _ = latin(runs, vals)
    out = dict(residual_sd=sw, residual_df=df, cell_means=means(by_cell(runs, vals)),
               wave_effects_vs_wave1=beta[4:7].tolist(), gpu_effects_vs_gpu0=beta[7:].tolist())
    for group, name in (("all", "pooled"), ("s2", "seed2"), ("s3", "seed3")):
        est, se, _, _ = contrasts[group]
        ci = interval(est, se, df)
        out[name] = dict(est=est, se=se, ci95=ci, t=est/se, p2=p2(est,se,df),
                         ci95_includes_0=contains_zero(ci), abs_over_residual_sd=abs(est)/sw)
    return out


def shift(ls, simple=False):
    mu = ls["cell_means"]
    ratios = [mu["K"+s] / mu["S"+s] for s in "23"]
    effects = [ls["seed2"], ls["seed3"]]
    beyond = [not .95 <= x <= 1.05 for x in ratios]
    signs = [int(np.sign(d["est"])) for d in effects]
    excludes = [not d["ci95_includes_0"] for d in effects]
    out = dict(ratio_seed2=ratios[0], ratio_seed3=ratios[1],
               replicated_margin_reading=all(beyond) and signs[0] == signs[1],
               replicated_interval_reading=all(excludes) and signs[0] == signs[1])
    if not simple:
        out.update(beyond_5pct=beyond, ci95_excludes_0=excludes, sign=signs)
    return out


def primary(runs, y, spread50, sec, sens):
    sd = spread50["s_w"]
    cells = by_cell(runs, y)
    mu = means(cells)
    seeds = {}
    for seed in "23":
        a, b = cells["K"+seed], cells["S"+seed]
        delta = avg(a)-avg(b)
        s = sd / sqrt(2)
        own = within([a,b])[0]
        seeds["seed"+seed] = dict(
            contrast=delta, ratio=exp(delta), t=delta/s, p2=p2(delta,s,12),
            **tested(delta,s,12),
            own_seed_6df=dict(s=own,p2=p2(delta,own/sqrt(2),6),**tested(delta,own/sqrt(2),6)))
    d = avg(v["contrast"] for v in seeds.values())
    se = sd / 2
    obj = dict(cell_means=mu, d=d, ratio=exp(d), s_w=sd, t=d/se, p2=p2(d,se,12),
               region=[LOWER,UPPER], half_width_90=critical(12,.9)*se, seed_contrasts=seeds,
               t_crit={f"{nu}df_{p}":critical(nu,p) for nu in (5,6,8,12,14)
                       for p in (.9,.95) if p == .95 or nu in (6,12)}, **both(d,se,12))
    ci = (obj["ci90"],obj["ci95"])
    obj["interval_label"] = label(*ci)
    v = [variance(x) / 16 for x in cells.values()]
    df_w = sum(v)**2 / sum(a*a/3 for a in v)
    obj["alternative_readings"] = {
        "welch":dict(d=d, **tested(d,sqrt(sum(v)),df_w)),
        "eight_vs_eight_14df":dict(d=d, **tested(d,within([y[:8],y[8:]])[0]/2,14)),
        "latin_square_6df":dict(d=d, **tested(d,sec["i_lnL50"]["pooled"]["se"],6)),
    }
    checks = dict(exposure_exact_1_10=shift(sec["iii_trunc_1_10"]),
                  signal_C_1_10=shift(sec["iv_C_1_10"]),
                  exposure_retok_1_10_sens=shift(sens["trunc_retok_1_10"],True),
                  signal_B_1_10_sens=shift(sens["B_1_10"],True))
    side = {"step_a_passed":True, "shift":checks}
    for kind in ("interval","margin"):
        passed = not any(d[f"replicated_{kind}_reading"] for k,d in checks.items()
                         if not k.endswith("sens"))
        side[f"no_replicated_shift_{kind}_reading"] = passed
        obj[f"label_{kind}_reading"] = label(*ci,passed)["label"]
    obj["side"] = side
    obj["label"] = label(*ci,side["no_replicated_shift_margin_reading"] and
                         side["no_replicated_shift_interval_reading"])["label"]
    return obj


def partial(runs, x, y):
    _, rank, df, _, _, rx = latin(runs,x)
    ry = latin(runs,y)[-1]
    xx, xy, yy = float(rx@rx), float(rx@ry), float(ry@ry)
    beta = xy/xx
    resid = ry - beta*rx
    se = sqrt(resid@resid / (df-1) / xx)
    ci = interval(beta, se, df-1)
    # Independently check the projection against orthogonal marginal means.
    def check(z):
        grand = avg(z)
        out = []
        for r,v in zip(runs,z):
            block = [avg(val for rr,val in zip(runs,z)
                         if all(rr[k] == r[k] for k in keys))
                     for keys in (("arm","seed"),("wave",),("slot",))]
            out.append(v - sum(block) + 2*grand)
        return np.array(out)
    u,w = check(x),check(y)
    discrepancy = max(abs((a-b)/a) for a,b in zip((xx,xy,yy),(u@u,u@w,w@w)))
    return dict(rank_Z=rank, xMx=xx, xMy=xy, yMy=yy, anova_check_max_rel=discrepancy,
                b=beta, b_per_point=beta/100, se=se, ci95=ci,t=beta/se,
                p2=p2(beta,se,df-1), ci95_includes_0=contains_zero(ci),
                r_partial=xy/sqrt(xx*yy))


def drop(runs, y):
    cells = by_cell([r for r in runs if r["wave"] < 4],
                    [v for r,v in zip(runs,y) if r["wave"] < 4])
    sw,df = within(list(cells.values()))
    m = means(cells)
    a,b = m["K2"]-m["S2"],m["K3"]-m["S3"]
    d = (a+b)/2
    return dict(n=12,s_w=sw,d=d,seed2=a,seed3=b,**tested(d,sw/sqrt(3),df))


def reading(sec, pr, trend):
    a,b = "iii_trunc_1_10","ii_growth"
    x,y = [[sec[k][s]["est"] for s in ("seed2","seed3")] for k in (a,b)]
    above,below = min(x)>0,max(y)<0
    names = ("pooled","seed2","seed3")
    scales = {k:[sec[k][s]["abs_over_residual_sd"] for s in names] for k in (a,b)}
    small = all(max(vals)<1 for vals in scales.values())
    compatible = all(sec[k][s]["ci95_includes_0"] for k in (a,b) for s in names)
    zero = contains_zero(pr["ci95"])
    large = pr["s_w"]>=.08
    unequal = min(trend["F_p2"]) < .05
    out = dict(iii_seed=x,ii_seed=y,higher_early_K_trunc_both_seeds=above,
               smaller_K_growth_both_seeds=below,systematic_pattern=above and below,
               iii_directions_inconsistent=x[0]*x[1]<0,ii_directions_inconsistent=y[0]*y[1]<0,
               abs_contrast_over_residual_sd=scales,all_iii_ii_ci95_include_0=compatible,
               all_iii_ii_below_one_residual_sd=small,
               favours_stochastic_variation=small or x[0]*x[1]<0 or y[0]*y[1]<0,
               s_w=pr["s_w"],s_w_ge_0_08=large,null_arm_effect_primary_ci95_includes_0=zero,
               null_arm_effect_latin_square_ci95_includes_0=sec["i_lnL50"]["pooled"]["ci95_includes_0"],
               run_to_run_divergence_supported=large and zero,F_u50=trend["F"][-1],
               sK_over_sS_u50=trend["sK_over_sS"][-1],unequal_spread_F_two_sided_5pct_any_u=unequal)
    for prefix,series in (("growing_absD","absD"),("rising_s_w","s_w")):
        out[prefix+"_strict"] = trend[series+"_strictly_increasing"]
        out[prefix+"_loose"] = trend[series+"_last_gt_first"] and trend[series+"_slope"]>0
    out["drift_indicated"] = out["growing_absD_strict"] and not unequal
    out["bifurcation_indicated_via_rising_s_w"] = out["rising_s_w_strict"]
    return out


def historical(runs, data):
    runs = sorted(runs, key=lambda r:(r["arm"]=="K",r["seed"],r["wave"]))
    if len(runs)!=16 or set(data)!={r["id"] for r in runs}:
        raise ValueError("History cache and input manifest disagree")
    rows, extras = zip(*(table(r, data[r["id"]]) for r in runs))
    vals = lambda name: [r[name] for r in rows]
    y = vals("lnL50")
    keys = ["i_lnL50","ii_growth","iii_trunc_1_10","iv_loglen_1_10","iv_C_1_10",
            "v_mean_lnL30_50","v_ln_L50_L20","vi_trunc_21_50","vi_trunc_11_20",
            "vi_loglen_21_50","vi_loglen_11_20"]
    sec = {k:secondary(runs,vals(k.split("_",1)[1])) for k in keys}
    sens = {k:secondary(runs,[e[k] for e in extras]) for k in extras[0]}
    for k in ("trunc_retok_1_10","B_1_10"):
        sens[k] = secondary(runs,vals(k))
    by_u = {str(u):timepoint(runs,vals(f"L{u}")) for u in UPDATES}
    sd = spread(runs,y)
    trend = trends(by_u)
    pr = primary(runs,y,sd,sec,sens)
    return dict(primary=pr,secondary=sec,sensitivities_not_frozen=sens,
                spread_by_u=by_u,spread_lnL50=sd,trend=trend,
                partial_slope_vii=partial(runs,vals("trunc_1_10"),y),
                frozen_reading=reading(sec,pr,trend),not_frozen_drop_wave4=drop(runs,y),
                table_reruns=rows)
