"""Reconstruct the historical 16-run experiment from the B extraction cache."""
from collections import defaultdict
import json
from math import log, sqrt, exp, fsum
from statistics import mean, stdev
import numpy as np
from scipy.stats import f, t
from fit import LOW, HIGH, SEEDS, Square, ci, crit, sign, within, test_sk
from history_extract import populate, cache_dir
from raw import STEPS, WINDOWS

MAIN = ("i_lnL50", "ii_growth", "iii_trunc_1_10", "iv_loglen_1_10", "iv_C_1_10",
        "v_mean_lnL30_50", "v_ln_L50_L20", "vi_trunc_21_50", "vi_trunc_11_20",
        "vi_loglen_21_50", "vi_loglen_11_20")
EXTRA = tuple(f"loglen_{k}_{a}_{b}" for k in ("pooled", "retok") for a, b in WINDOWS) + (
    "trunc_retok_1_10", "B_1_10", "zero_adv_1_10")
NAMES = dict(pooled=SEEDS, seed2=(2,), seed3=(3,))


def summarize(record, cache):
    result = dict(record, stamp=record["id"], tag=f"r{record['wave']}",
                  cell=f"{record['arm']}{record['seed']}", gpu=record["slot"])
    for j in STEPS:
        metrics = cache["greedy"][str(j)]
        result[f"L{j}"] = metrics["length"]
        result[f"lnL{j}"] = log(metrics["length"])
        result[f"greedy_trunc{j}"] = metrics["clipped"]
    result["growth"] = (result["lnL40"] + result["lnL50"] - result["lnL10"] - result["lnL20"]) / 2
    result["ln_L50_L20"] = log(result["L50"] / result["L20"])
    result["mean_lnL30_50"] = mean(result[f"lnL{j}"] for j in STEPS[-3:])
    for first, last in WINDOWS:
        name = f"{first}_{last}"
        steps = [cache["training"][str(j)] for j in range(first, last + 1)]
        count = sum(x["exact_n"] for x in steps)
        result["trunc_" + name] = count / (1024 * len(steps))
        result["loglen_" + name] = mean(log(x["length"]) for x in steps)
        result["loglen_pooled_" + name] = log(mean(x["length"] for x in steps))
        result["loglen_retok_" + name] = mean(log(x["retok"]) for x in steps)
        if first == 1:
            result["clip_count_1_10"] = count
            for field, source in (("C", "c"), ("B", "b"), ("zero_adv", "zero"),
                                  ("trunc_retok", "clipped")):
                result[field + "_" + name] = mean(x[source] for x in steps)
    return result


def table(row):
    fields = ["stamp", "cell", "tag", "wave", "gpu", "clip_count_1_10", "B_1_10",
              "trunc_retok_1_10"]
    fields += [name.split("_", 1)[1] for name in MAIN]
    fields += [f"{prefix}{j}" for j in STEPS for prefix in ("L", "lnL", "greedy_trunc")]
    return {k: row[k] for k in fields}


def within_stats(rows, field):
    values = defaultdict(list)
    for row in rows:
        values[row["cell"]].append(row[field])
    means = {c: mean(v) for c, v in values.items()}
    ss = {c: fsum((y - means[c]) ** 2 for y in v) for c, v in values.items()}
    arms = {}
    for a in "SK":
        group = [c for c in values if c.startswith(a)]
        arms[a] = sqrt(sum(ss[c] for c in group) / sum(len(values[c]) - 1 for c in group))
    df = len(rows) - len(values)
    return dict(s_w=sqrt(sum(ss.values()) / df), df=df, s_S=arms["S"], s_K=arms["K"],
                F=(arms["K"] / arms["S"]) ** 2, cell_mean=means, ss=ss,
                cell_sd={c: stdev(v) for c, v in values.items()})


def contrast(means, seed):
    return means[f"K{seed}"] - means[f"S{seed}"]


def spread_at(rows, j):
    values = within_stats(rows, f"lnL{j}")
    raw = within_stats(rows, f"L{j}")
    raw_d = mean(contrast(raw["cell_mean"], seed) for seed in SEEDS)
    by_arm = {a: [r[f"lnL{j}"] for r in rows if r["arm"] == a] for a in "SK"}
    diff = mean(by_arm["K"]) - mean(by_arm["S"])
    s, k = [stdev(by_arm[a]) for a in "SK"]
    prob = 2 * min(f.sf(values["F"], 6, 6), f.cdf(values["F"], 6, 6))
    summary = {k: v for k, v in values.items() if k not in ("df", "ss")}
    summary.update(mean_K=mean(by_arm["K"]), mean_S=mean(by_arm["S"]), diff=diff,
                   D=diff / values["s_w"], F_p2_descriptive=float(prob),
                   raw_scale=dict(diff=raw_d, s_w=raw["s_w"], D=raw_d / raw["s_w"]),
                   alt_arm_sd_8_runs_7df=dict(s_S=s, s_K=k, F=(k/s)**2))
    for seed in SEEDS:
        summary[f"seed{seed}_diff"] = contrast(values["cell_mean"], seed)
    return summary


def trend(by_step):
    records = [by_step[str(i)] for i in STEPS]
    result = dict(F=[r["F"] for r in records],
                  F_p2=[r["F_p2_descriptive"] for r in records],
                  sK_over_sS=[r["s_K"] / r["s_S"] for r in records])
    for name, vals in (("s_w", [r["s_w"] for r in records]),
                       ("absD", [abs(r["D"]) for r in records])):
        result[name] = vals
        result[name + "_strictly_increasing"] = all(x < y for x, y in zip(vals, vals[1:]))
        result[name + "_last_gt_first"] = vals[-1] > vals[0]
        result[name + "_slope"] = fsum((j - 30) * v for j, v in zip(STEPS, vals)) / 1000.
    return result


def two_tail(z, df):
    return float(2 * t.sf(abs(z), df))


def latin(rows, key):
    fit = Square(rows, key)
    result = dict(residual_sd=fit.sd, residual_df=fit.df,
                  cell_means=within_stats(rows, key)["cell_mean"],
                  wave_effects_vs_wave1=[fit.block(i, 0) for i in range(1, 4)],
                  gpu_effects_vs_gpu0=[fit.block(i, 4) for i in range(5, 8)])
    for label, seeds in NAMES.items():
        d, se, df = fit.arms(seeds)
        limits = ci(d, se, df)
        result[label] = dict(est=d, se=se, ci95=limits, t=d/se, p2=two_tail(d/se, df),
                             ci95_includes_0=sign(limits)==0, abs_over_residual_sd=abs(d)/fit.sd)
    return result


def slope(rows):
    fit = Square(rows, "lnL50")
    x = fit.residual(np.array([r["trunc_1_10"] for r in fit.rows]))
    y = fit.res
    xx, xy, yy = map(float, (x @ x, x @ y, y @ y))
    b = xy / xx
    err = y - b*x
    df = fit.df - 1
    se = sqrt((err @ err) / (df * xx))
    limits = ci(b, se, df)
    return dict(rank_Z=fit.rank, xMx=xx, xMy=xy, yMy=yy, b=b, b_per_point=b/100.,
                se=se, ci95=limits, t=b/se, p2=two_tail(b/se, df),
                ci95_includes_0=sign(limits)==0, r_partial=xy/sqrt(xx*yy))


def side_conditions(secondary, extra):
    fields = {"exposure_exact_1_10": secondary["iii_trunc_1_10"],
              "signal_C_1_10": secondary["iv_C_1_10"],
              "exposure_retok_1_10_sens": extra["trunc_retok_1_10"],
              "signal_B_1_10_sens": extra["B_1_10"]}
    data = {}
    for name, analysis in fields.items():
        means = analysis["cell_means"]
        ratios = [means[f"K{s}"]/means[f"S{s}"] for s in SEEDS]
        signs = [int(np.sign(analysis[f"seed{s}"]["est"])) for s in SEEDS]
        excludes = [not analysis[f"seed{s}"]["ci95_includes_0"] for s in SEEDS]
        outside = [not (.95 <= r <= 1.05) for r in ratios]
        item = dict(ratio_seed2=ratios[0], ratio_seed3=ratios[1],
                    replicated_margin_reading=all(outside) and signs[0] == signs[1],
                    replicated_interval_reading=all(excludes) and signs[0] == signs[1])
        if not name.endswith("_sens"):
            item.update(beyond_5pct=outside, sign=signs, ci95_excludes_0=excludes)
        data[name] = item
    core = [v for k, v in data.items() if not k.endswith("_sens")]
    return dict(step_a_passed=True, shift=data,
                no_replicated_shift_margin_reading=not any(x["replicated_margin_reading"] for x in core),
                no_replicated_shift_interval_reading=not any(x["replicated_interval_reading"] for x in core))


def label(c90, c95):
    return dict(label=test_sk(c90, c95, True), ci90_inside_region=within(c90),
                ci95_includes_0=sign(c95)==0, ci95_entirely_beyond_one_boundary=(
                    c95[0] > HIGH or c95[1] < LOW), difference_from_0_detectable=sign(c95)!=0)


def alternative(d, se, df):
    c90, c95 = ci(d, se, df, .90), ci(d, se, df)
    return dict(d=d, se=se, df=df, ci90=c90, ci95=c95, **label(c90, c95))


def historical_primary(rows, base, side):
    means = base["cell_mean"]
    sd, df = base["s_w"], base["df"]
    se = sd/2
    d = mean(contrast(means, i) for i in SEEDS)
    c90, c95 = ci(d, se, df, .90), ci(d, se, df)
    interval = label(c90, c95)
    margin = side["no_replicated_shift_margin_reading"]
    no_interval = side["no_replicated_shift_interval_reading"]
    constants = {f"{i}df_{p}": crit(i, p) for i, p in
                 [(12, .9), (12, .95), (6, .95), (5, .95), (14, .95), (8, .95), (6, .9)]}
    seeds = {}
    for seed in SEEDS:
        di = contrast(means, seed)
        six_sd = sqrt(sum(base["ss"][f"{a}{seed}"] for a in "SK") / 6)
        six = alternative(di, six_sd / sqrt(2.), 6)
        six.update(s=six_sd, p2=two_tail(di/six["se"], 6))
        del six["d"]
        full = alternative(di, sd / sqrt(2.), df)
        full.update(contrast=full.pop("d"), ratio=exp(di), t=di/full["se"],
                    p2=two_tail(di/full["se"], df), own_seed_6df=six)
        seeds[f"seed{seed}"] = full
    terms = [v*v/16 for v in base["cell_sd"].values()]
    unequal_df = sum(terms) ** 2 / sum(x*x/3 for x in terms)
    arm_sd = [stdev(r["lnL50"] for r in rows if r["arm"] == a) for a in "SK"]
    alternatives = dict(welch=alternative(d, sqrt(sum(terms)), unequal_df),
                        eight_vs_eight_14df=alternative(d, sqrt(sum(x*x/8 for x in arm_sd)), 14),
                        latin_square_6df=alternative(*Square(rows, "lnL50").arms()))
    return dict(cell_means=means, d=d, ratio=exp(d), s_w=sd, df=df, se=se, t=d/se,
                p2=two_tail(d/se, df), ci90=c90, ci95=c95, region=[LOW, HIGH], t_crit=constants,
                interval_label=interval, half_width_90=crit(df, .90)*se,
                seed_contrasts=seeds, alternative_readings=alternatives, side=side,
                label=test_sk(c90, c95, margin and no_interval),
                label_margin_reading=test_sk(c90, c95, margin),
                label_interval_reading=test_sk(c90, c95, no_interval))


def drop_last(rows):
    earlier = [r for r in rows if r["wave"] != 4]
    data = within_stats(earlier, "lnL50")
    x, y = [contrast(data["cell_mean"], s) for s in SEEDS]
    result = alternative((x+y)/2., data["s_w"]/sqrt(3.), data["df"])
    return dict(result, n=len(earlier), s_w=data["s_w"], seed2=x, seed3=y)


def reading(secondary, primary, trends):
    clip, growth = "iii_trunc_1_10", "ii_growth"
    a, b = [[secondary[key][f"seed{s}"]["est"] for s in SEEDS] for key in (clip, growth)]
    ratios = {key: [secondary[key][k]["abs_over_residual_sd"] for k in NAMES]
              for key in (clip, growth)}
    below = all(v < 1 for group in ratios.values() for v in group)
    inc_zero = all(secondary[key][k]["ci95_includes_0"] for key in ratios for k in NAMES)
    sd = primary["s_w"]
    null = primary["interval_label"]["ci95_includes_0"]
    rise = trends["s_w_strictly_increasing"]
    grow = trends["absD_strictly_increasing"]
    unequal = any(p < .05 for p in trends["F_p2"])
    return dict(iii_seed=a, ii_seed=b, higher_early_K_trunc_both_seeds=min(a)>0,
                smaller_K_growth_both_seeds=max(b)<0, systematic_pattern=min(a)>0 and max(b)<0,
                iii_directions_inconsistent=a[0]*a[1]<0, ii_directions_inconsistent=b[0]*b[1]<0,
                abs_contrast_over_residual_sd=ratios, all_iii_ii_ci95_include_0=inc_zero,
                all_iii_ii_below_one_residual_sd=below,
                favours_stochastic_variation=below or a[0]*a[1]<0 or b[0]*b[1]<0,
                s_w=sd, s_w_ge_0_08=sd>=.08, null_arm_effect_primary_ci95_includes_0=null,
                null_arm_effect_latin_square_ci95_includes_0=secondary["i_lnL50"]["pooled"]["ci95_includes_0"],
                run_to_run_divergence_supported=sd>=.08 and null,
                growing_absD_strict=grow, growing_absD_loose=trends["absD_last_gt_first"] and trends["absD_slope"]>0,
                drift_indicated=grow and not unequal,
                rising_s_w_strict=rise, rising_s_w_loose=trends["s_w_last_gt_first"] and trends["s_w_slope"]>0,
                F_u50=trends["F"][-1], sK_over_sS_u50=trends["sK_over_sS"][-1],
                unequal_spread_F_two_sided_5pct_any_u=unequal, bifurcation_indicated_via_rising_s_w=rise)


def history(manifest, outdir):
    populate(manifest, outdir)
    rows = []
    for r in manifest["runs"]:
        frame = json.loads((cache_dir(outdir) / (r["id"] + ".json")).read_text())
        rows.append(summarize(r, frame))
    rows.sort(key=lambda r: ("SK".index(r["arm"]), r["seed"], r["wave"]))
    if len(rows) != 16 or Square(rows, "lnL50").rank != 10:
        raise ValueError("Historical square mismatch")
    secondary = {key: latin(rows, key.split("_", 1)[1]) for key in MAIN}
    extras = {key: latin(rows, key) for key in EXTRA}
    by_step = {str(j): spread_at(rows, j) for j in STEPS}
    base = within_stats(rows, "lnL50")
    primary = historical_primary(rows, base, side_conditions(secondary, extras))
    trends = trend(by_step)
    return dict(primary=primary, secondary=secondary, sensitivities_not_frozen=extras,
                spread_by_u=by_step, spread_lnL50=base, trend=trends, partial_slope_vii=slope(rows),
                frozen_reading=reading(secondary, primary, trends), not_frozen_drop_wave4=drop_last(rows),
                table_reruns=list(map(table, rows)))
