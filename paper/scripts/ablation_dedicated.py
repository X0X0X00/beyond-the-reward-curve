"""Exclusive-GPU ablation for the preprint: compare 12 Sync runs on a dedicated A100 with the
seed-matched shared-node runs, using the preprint's own window, work model and fitted functions.

  python -I scripts/ablation_dedicated.py --lead <this paper/ folder> --mine <OUT_BASE of the exclusive runs> --out <dir>

Reads (read only) from this paper/ folder: data/fit_first50_06b.csv, data/coefficients.csv and the
0.6B dims / variant mapping in data/frozen_1.7b/*_redacted.json. Writes ablation_dedicated.json (every number
quoted in the text), ablation_dedicated_pairs.csv and ablation_dedicated_concurrency.csv.
"""
import argparse, csv, glob, json, math, os, statistics as st

ALGOS = ["grpo", "ppo", "dapo"]
VARS = ["default", "len1k", "n4", "p64"]


def step_work(x, dims, pn):
    """Copy of build_results.step_work (preprint Appendix B.3), on run-level first-50 means."""
    P, n = pn[x["variant"]]
    L, da, Na = dims["L"], dims["d_att"], dims["N_actor"]
    lp = x["acc_prompt"] / (P * n); q = x["att_prompt"] / lp; lr = x["att_resp"] / q; qu = x["att_prompt_unique"] / lp
    wg = 2 * Na * (x["att_prompt_unique"] + x["att_resp"]) + 2 * da * L * qu * lp * lp + 4 * da * L * q * (lp * lr + lr * lr / 2)
    B = P * n; ell = lp + x["acc_resp"] / B; T = x["acc_prompt"] + x["acc_resp"]
    wt = 5 * (2 * Na * T + 2 * da * L * B * ell * ell)
    if x["algo"] == "ppo":
        wt += 5 * (2 * dims["N_critic"] * T + 2 * da * L * B * ell * ell)
    return wg, wt


def first50(path):
    """The preprint's window: updates 1-50, drop updates 1-2, drop weight-sync stalls > max(10 s, 5 x median)."""
    rows = [json.loads(l) for l in open(path)]
    med = st.median([r["data"].get("timing_s/update_weights", 0.0) for r in rows])
    keep = [r for r in rows if 3 <= r["step"] <= 50 and r["data"].get("timing_s/update_weights", 0.0) <= max(10.0, 5 * med)]
    def m(f):
        return st.mean(f(r["data"]) for r in keep)
    t = m(lambda d: d["timing_s/step"] - d.get("timing_s/save_checkpoint", 0) - d.get("timing_s/dump_rollout_generations", 0))
    gen = m(lambda d: d.get("timing_s/gen", 0) + d.get("timing_s/reward", 0))
    train = m(lambda d: sum(d.get("timing_s/" + k, 0) for k in ("old_log_prob", "ref", "values", "adv", "update_critic", "update_actor")))
    return dict(n_steps=len(keep), sec_per_step=t, gen_s=gen, train_s=train, other_s=t - gen - train,
                att_resp=m(lambda d: d["tokens/attempted_response"]), acc_resp=m(lambda d: d["tokens/accepted_response"]),
                att_prompt=m(lambda d: d["tokens/attempted_prompt"]), acc_prompt=m(lambda d: d["tokens/accepted_prompt"]),
                att_prompt_unique=m(lambda d: d["tokens/attempted_prompt_unique"]))


def wls_origin(xs, ys, ws):
    return sum(w * x * y for x, y, w in zip(xs, ys, ws)) / sum(w * x * x for x, w in zip(xs, ws))


def stats(v):
    return dict(min=min(v), max=max(v), mean=st.mean(v), mean_abs=st.mean(abs(x) for x in v),
                rms=math.sqrt(st.mean(x * x for x in v)), median=st.median(v))


def ols(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b * mx
    res = [y - a - b * x for x, y in zip(xs, ys)]
    se = math.sqrt(sum(r * r for r in res) / (len(xs) - 2) / sxx)
    r = sxy / math.sqrt(sxx * sum((y - my) ** 2 for y in ys))
    return dict(intercept=a, slope=b, slope_se=se, r=r, n=len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", required=True)
    ap.add_argument("--mine", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    frozen = json.load(open(glob.glob(os.path.join(a.lead, "data/frozen_1.7b/*_redacted.json"))[0]))
    dims, pn = frozen["dims"]["0.6b"], {k: tuple(v) for k, v in frozen["options"]["variant_pn"].items()}
    coef = {r["group"]: float(r["alpha"]) for r in csv.DictReader(open(os.path.join(a.lead, "data/coefficients.csv")))}
    W_O = 2 * dims["N_total"]
    lead = {r["run"]: r for r in csv.DictReader(open(os.path.join(a.lead, "data/fit_first50_06b.csv")))}
    for r in lead.values():
        for k in ("sec_per_step", "gen_s", "train_s", "other_s", "att_resp", "acc_resp", "att_prompt", "acc_prompt",
                  "att_prompt_unique", "W_gen", "W_train", "W_other", "our_concurrency_mean", "w"):
            r[k] = float(r[k])

    # 1. our copy of the work model reproduces the bundled features of all 81 shared-node runs
    err = 0.0
    for r in lead.values():
        wg, wt = step_work(r, dims, pn)
        err = max(err, abs(wg / r["W_gen"] - 1), abs(wt / r["W_train"] - 1))

    def hat(algo, wg, wt, sched="sync"):
        g = coef[f"{algo}|{sched}|gen"] * wg; t = coef[f"{algo}|{sched}|train"] * wt; o = coef[f"{algo}|{sched}|other"] * W_O
        return g, t, o, g + t + o

    # 2. the 12 exclusive runs in the same window, and their seed-matched shared-node originals
    pairs = []
    for algo in ALGOS:
        for v in VARS:
            mrun = f"0.6b-{algo}-sync-{'s1' if v == 'default' else v}"
            path = glob.glob(os.path.join(a.mine, algo.upper(), mrun, "metrics.*.jsonl"))[0]
            x = first50(path); x.update(algo=algo, variant=v)
            wg, wt = step_work(x, dims, pn)
            y = lead[mrun]
            gx, tx, ox, hx = hat(algo, wg, wt)
            gy, ty, oy, hy = hat(algo, y["W_gen"], y["W_train"])
            pairs.append(dict(run=mrun, algo=algo, variant=v, steps_excl=x["n_steps"], steps_shared=int(float(y["n_steps_used"])),
                              conc_shared=y["our_concurrency_mean"],
                              t_excl=x["sec_per_step"], t_shared=y["sec_per_step"],
                              gen_excl=x["gen_s"], gen_shared=y["gen_s"], train_excl=x["train_s"], train_shared=y["train_s"],
                              other_excl=x["other_s"], other_shared=y["other_s"],
                              att_excl=x["att_resp"], att_shared=y["att_resp"],
                              that_excl=hx, that_shared=hy, ghat_excl=gx, ghat_shared=gy, thatr_excl=tx, thatr_shared=ty,
                              W_gen=wg, W_train=wt, w=1.0 if v == "default" else 0.5))
    for p in pairs:
        p["d_time"] = p["t_excl"] / p["t_shared"] - 1
        p["d_tokens"] = p["att_excl"] / p["att_shared"] - 1
        p["d_work_pred"] = p["that_excl"] / p["that_shared"] - 1
        p["d_norm"] = (p["t_excl"] / p["that_excl"]) / (p["t_shared"] / p["that_shared"]) - 1
        p["d_norm_gen"] = (p["gen_excl"] / p["ghat_excl"]) / (p["gen_shared"] / p["ghat_shared"]) - 1
        p["d_norm_train"] = (p["train_excl"] / p["thatr_excl"]) / (p["train_shared"] / p["thatr_shared"]) - 1
        p["resid_excl"] = p["t_excl"] / p["that_excl"] - 1

    # 3. refit the preprint's one-size model (beta = 0, core weight 1, sweep weight 0.5) on the exclusive runs
    refit = {}
    for algo in ALGOS:
        q = [p for p in pairs if p["algo"] == algo]
        ws = [p["w"] for p in q]
        ag = wls_origin([p["W_gen"] for p in q], [p["gen_excl"] for p in q], ws)
        at = wls_origin([p["W_train"] for p in q], [p["train_excl"] for p in q], ws)
        ao = sum(w * p["other_excl"] for p, w in zip(q, ws)) / sum(ws) / W_O
        refit[algo] = dict(alpha_gen=ag, alpha_train=at, alpha_other=ao,
                           ratio_gen=ag / coef[f"{algo}|sync|gen"], ratio_train=at / coef[f"{algo}|sync|train"],
                           ratio_other=ao / coef[f"{algo}|sync|other"],
                           gen_tflops=1e-12 / ag, train_tflops=1e-12 / at,
                           gen_tflops_shared=1e-12 / coef[f"{algo}|sync|gen"], train_tflops_shared=1e-12 / coef[f"{algo}|sync|train"])

    # 3b. host correction: one multiplier per phase on the preprint's fitted functions,
    #     t_excl ~ kg*alpha_g*W_g + kt*alpha_t*W_t + ko*alpha_o*W_o, pooled over the 12 runs (weights 1 / 0.5)
    def kappa(q):
        ws = [p["w"] for p in q]
        return dict(gen=wls_origin([p["ghat_excl"] for p in q], [p["gen_excl"] for p in q], ws),
                    train=wls_origin([p["thatr_excl"] for p in q], [p["train_excl"] for p in q], ws),
                    other=sum(w * p["other_excl"] for p, w in zip(q, ws)) / sum(w * (p["that_excl"] - p["ghat_excl"] - p["thatr_excl"]) for p, w in zip(q, ws)))
    kap = kappa(pairs)
    def corrected(p, k):
        o = p["that_excl"] - p["ghat_excl"] - p["thatr_excl"]
        return k["gen"] * p["ghat_excl"] + k["train"] * p["thatr_excl"] + k["other"] * o
    ape_before = [abs(p["t_excl"] / p["that_excl"] - 1) for p in pairs]
    ape_after = [abs(corrected(p, kap) / p["t_excl"] - 1) for p in pairs]
    ape_loo = []
    for i, p in enumerate(pairs):
        k = kappa(pairs[:i] + pairs[i + 1:])
        ape_loo.append(abs(corrected(p, k) / p["t_excl"] - 1))
    kloo = [kappa(pairs[:i] + pairs[i + 1:]) for i in range(len(pairs))]
    host = dict(kappa=kap, kappa_loo_range={ph: [min(k[ph] for k in kloo), max(k[ph] for k in kloo)] for ph in ("gen", "train", "other")},
                mape_before=st.mean(ape_before), max_before=max(ape_before),
                mape_after_insample=st.mean(ape_after), max_after_insample=max(ape_after),
                mape_after_loo=st.mean(ape_loo), max_after_loo=max(ape_loo))

    # 4. within the shared node: does the work-normalized residual grow with the number of our co-located jobs?
    conc = []
    for r in lead.values():
        g, t, o, h = hat(r["algo"], r["W_gen"], r["W_train"], r["scheduler"])
        conc.append(dict(run=r["run"], conc=r["our_concurrency_mean"], resid=r["sec_per_step"] / h - 1,
                         resid_gen=r["gen_s"] / g - 1, resid_train=r["train_s"] / t - 1))
    cx = [c["conc"] for c in conc]
    co = dict(total=ols(cx, [c["resid"] for c in conc]), gen=ols(cx, [c["resid_gen"] for c in conc]),
              train=ols(cx, [c["resid_train"] for c in conc]),
              conc_min=min(cx), conc_max=max(cx), conc_median=st.median(cx))

    out = dict(work_model_max_rel_err=err,
               d_time=stats([p["d_time"] for p in pairs]), d_tokens=stats([p["d_tokens"] for p in pairs]),
               d_work_pred=stats([p["d_work_pred"] for p in pairs]), d_norm=stats([p["d_norm"] for p in pairs]),
               d_norm_gen=stats([p["d_norm_gen"] for p in pairs]), d_norm_train=stats([p["d_norm_train"] for p in pairs]),
               resid_excl=stats([p["resid_excl"] for p in pairs]),
               refit=refit, concurrency=co, host_correction=host,
               n_tokens_within_4pct=sum(abs(p["d_tokens"]) <= 0.04 for p in pairs),
               phase_means={k: st.mean(p[k] for p in pairs) for k in ("gen_excl", "gen_shared", "train_excl", "train_shared", "other_excl", "other_shared")})
    json.dump(out, open(os.path.join(a.out, "ablation_dedicated.json"), "w"), indent=1)
    keys = list(pairs[0].keys())
    with open(os.path.join(a.out, "ablation_dedicated_pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(pairs)
    with open(os.path.join(a.out, "ablation_dedicated_concurrency.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(conc[0].keys())); w.writeheader(); w.writerows(conc)

    pr = lambda z: " ".join(f"{k}={100*v:+.2f}%" for k, v in z.items())
    print("work model max rel err vs bundle:", err)
    for k in ("d_time", "d_tokens", "d_work_pred", "d_norm", "d_norm_gen", "d_norm_train", "resid_excl"):
        print(f"{k:13s}", pr(out[k]))
    print("tokens within 4%:", out["n_tokens_within_4pct"], "of", len(pairs))
    for algo, z in refit.items():
        print(algo, " ".join(f"{k}={v:.3f}" for k, v in z.items() if not k.startswith("alpha")))
    for k in ("total", "gen", "train"):
        z = co[k]; print(f"concurrency {k:5s} slope {100*z['slope']:+.2f}%/job (se {100*z['slope_se']:.2f}) r={z['r']:+.2f} n={z['n']}")
    print("host kappa", {k: round(v, 3) for k, v in host["kappa"].items()}, "loo range", host["kappa_loo_range"])
    print("MAPE of preprint functions on exclusive runs: before %.2f%% (max %.2f) | corrected in-sample %.2f%% (max %.2f) | LOO %.2f%% (max %.2f)" % (
        100*host["mape_before"], 100*host["max_before"], 100*host["mape_after_insample"], 100*host["max_after_insample"], 100*host["mape_after_loo"], 100*host["max_after_loo"]))
    print("concurrency range", co["conc_min"], co["conc_max"], "median", co["conc_median"])
    for p in pairs:
        print(f"{p['run']:22s} shared {p['t_shared']:6.1f} (conc {p['conc_shared']:.1f}) excl {p['t_excl']:6.1f} dt {100*p['d_time']:+6.1f}%"
              f" dtok {100*p['d_tokens']:+5.1f}% dnorm {100*p['d_norm']:+6.1f}% gen {100*p['d_norm_gen']:+6.1f}% train {100*p['d_norm_train']:+6.1f}%")


if __name__ == "__main__":
    main()
