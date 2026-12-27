"""Analyses added on 12/21 after checking the paper against the original plan. No GPU; reads existing results only.

Everything here was computed after the target runs were seen and is post hoc.
Writes transfer/analysis/plan_gaps.json.
"""
import csv, glob, json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parents[1]
ROOT = T.parent
sys.path.insert(0, str(ROOT / "scripts"))
import cost_model as cm  # architecture constants only

osu = json.loads((T / "results/osu.json").read_text())["attempts"]
proto = json.loads((T / "protocol.json").read_text())["targets"]
SCHED = ["sync", "tail", "sorted"]
PH = ["gen_s", "train_s", "other_s"]
mean = st.mean
P_TOT = {"0.6b": 0.596049920, "1.7b": 1.720574976, "4b": 4.022468096, "8b": 8.190735360}
out = {}


def run(prefix):
    h = [k for k, v in osu.items() if k.startswith(prefix) and v["complete"]]
    assert len(h) == 1, (prefix, h)
    return osu[h[0]]


def ser(r):
    return {int(k): v for k, v in r["series"].items()}


def win(r, a, b, key):
    s = ser(r)
    return mean(s[i][key] for i in range(a, b + 1))


def ape(p, o):
    return 100 * abs(p / o - 1)


def signed(p, o):
    return 100 * (p / o - 1)


ARMS = {"8b-4gpu": {s: run(f"8b-{s}-s1-") for s in SCHED},
        "4b-4gpu": {s: run(f"4b-{s}-s1-4gpu") for s in SCHED},
        "4b-2gpu": {s: run(f"4b-{s}-s1-2gpu") for s in SCHED},
        "1.7b-2gpu": {s: run(f"1.7b-{s}-s1-") for s in SCHED}}
GPUS = {"8b-4gpu": 4, "4b-4gpu": 4, "4b-2gpu": 2, "1.7b-2gpu": 2}

# ---------------------------------------------------------------- A. simple size baselines in the 243-run matrix
score = {z: {(r["algo"], r["scheduler"], r["variant"]): r
             for r in json.loads((ROOT / f"paper/data/q3_scores_{z}.json").read_text())["per_config"]}
         for z in ("1.7b", "4b")}
small = {}
for r in csv.DictReader(open(ROOT / "paper/data/measured_06b_configs.csv")):
    small[(r["algo"], r["scheduler"], r["variant"])] = r
key_t = next(k for k in next(iter(small.values())) if k.startswith("sec_per_step"))
meas = {"0.6b": {k: float(v[key_t]) for k, v in small.items()}}
for z in score:
    meas[z] = {k: v["sec_per_step_meas"] for k, v in score[z].items()}
assert all(len(v) == 63 for v in meas.values()), {k: len(v) for k, v in meas.items()}


def rank_corr(x, y):
    return cm.spearman(x, y)


def evaluate(pred, z):
    ks = sorted(meas[z])
    p, m = [pred[k] for k in ks], [meas[z][k] for k in ks]
    d = [k for k in ks if k[2] == "default"]
    w = [k for k in ks if k[2] != "default"]
    e = {k: signed(pred[k], meas[z][k]) for k in ks}
    hits = 0
    for a in {k[0] for k in ks}:
        for v in {k[2] for k in ks}:
            hits += min(SCHED, key=lambda s: pred[(a, s, v)]) == min(SCHED, key=lambda s: meas[z][(a, s, v)])
    return dict(mape=mean(abs(x) for x in e.values()), mape_default=mean(abs(e[k]) for k in d),
                mape_sweeps=mean(abs(e[k]) for k in w), worst_ape=max(abs(x) for x in e.values()),
                under_by_gt10=sum(x < -10 for x in e.values()), spearman=rank_corr(p, m), hits_of_21=hits)


A = {"1.7b": {}, "4b": {}}
fc = {z: {k: v["sec_per_step_pred"] for k, v in score[z].items()} for z in score}
A["1.7b"]["forecast"] = evaluate(fc["1.7b"], "1.7b")
A["1.7b"]["copy_smaller_time"] = evaluate(meas["0.6b"], "1.7b")
A["1.7b"]["parameter_ratio"] = evaluate({k: v * P_TOT["1.7b"] / P_TOT["0.6b"] for k, v in meas["0.6b"].items()}, "1.7b")
A["4b"]["forecast"] = evaluate(fc["4b"], "4b")
r4 = P_TOT["4b"] / P_TOT["1.7b"]
A["4b"]["copy_smaller_time"] = evaluate(meas["1.7b"], "4b")
A["4b"]["parameter_ratio_over_gpus"] = evaluate({k: v * r4 / 2 for k, v in meas["1.7b"].items()}, "4b")
A["4b"]["parameter_ratio_over_gpus_eff085"] = evaluate({k: v * r4 / 2 / 0.85 for k, v in meas["1.7b"].items()}, "4b")
A["4b"]["parameter_ratio_over_gpus_eff073"] = evaluate({k: v * r4 / 2 / 0.73 for k, v in meas["1.7b"].items()}, "4b")
A["4b"]["parameter_ratio_from_0.6b"] = evaluate({k: v * P_TOT["4b"] / P_TOT["0.6b"] / 2 for k, v in meas["0.6b"].items()}, "4b")
out["A_simple_baselines"] = A

# ---------------------------------------------------------------- B. reuse: one size step vs two, and where rules disagree
rows = list(csv.DictReader(open(T / "results/choices.csv")))
by = defaultdict(dict)
for r in rows:
    by[(r["size"], r["algo"], r["workload"])][r["method"]] = r
f = float
split = dict(n=0, same=0, reuse_better=0, forecast_better=0)
for k, d in by.items():
    split["n"] += 1
    a, b = d["transfer"], d["forecast"]
    if a["choice"] == b["choice"]:
        split["same"] += 1
    else:
        split["reuse_better" if f(a["observed_s"]) < f(b["observed_s"]) else "forecast_better"] += 1
B = {"rules_disagree": split}
two = 0
for a in ("grpo", "ppo", "dapo"):
    for v in {k[2] for k in meas["4b"]}:
        best = min(SCHED, key=lambda s: meas["4b"][(a, s, v)])
        two += best == min(SCHED, key=lambda s: meas["0.6b"][(a, s, v)])
B["hits_at_4b_of_21"] = {"reuse_1.7b": A["4b"]["copy_smaller_time"]["hits_of_21"], "reuse_0.6b": two,
                         "forecast": A["4b"]["forecast"]["hits_of_21"],
                         "always_sync": sum(min(SCHED, key=lambda s: meas["4b"][(a, s, v)]) == "sync"
                                            for a in ("grpo", "ppo", "dapo") for v in {k[2] for k in meas["4b"]})}
B["grpo_len4k_0.6b_s"] = {s: meas["0.6b"][("grpo", s, "len4k")] for s in SCHED}
B["by_algorithm"] = {}
for a in ("grpo", "ppo", "dapo"):
    g = [d for k, d in by.items() if k[1] == a]
    B["by_algorithm"][a] = dict(n=len(g), **{m: sum(d[m]["choice"] == d[m]["fastest"] for d in g)
                                             for m in ("transfer", "forecast", "sync")})
gh = defaultdict(list)
for r in json.loads((ROOT / "paper/data/live_progress.json").read_text())["completed_larger_runs"]:
    gh[(r["model"], r["algorithm"], "default" if r["variant"] in ("s1", "s2", "s3") else r["variant"], r["scheduler"])].append(r["gpu_h_total"])
B["tasks_where_gpu_hours_and_time_name_the_same_winner"] = sum(
    min(SCHED, key=lambda s: mean(gh[k + (s,)])) == d["transfer"]["fastest"] for k, d in by.items())
disc = defaultdict(list)
for r in csv.DictReader(open(ROOT / "paper/data/fit_first50_06b.csv")):
    if r["algo"] == "dapo" and r["scheduler"] == "sync" and r["variant"] == "default" and "rerun" not in r["run"]:
        disc["0.6b"].append(100 * (1 - float(r["acc_resp"]) / float(r["att_resp"])))
for r in json.loads((ROOT / "paper/data/live_progress.json").read_text())["completed_larger_runs"]:
    if r["algorithm"] == "dapo" and r["scheduler"] == "sync" and r["variant"] in ("s1", "s2", "s3"):
        disc[r["model"]].append(100 * r["discard"])
B["dapo_sync_discard_pct"] = {k: [len(v), mean(v)] for k, v in disc.items()}
out["B_reuse"] = B

# ---------------------------------------------------------------- C. what Tail's early saving consists of (updates 3-10)
C = {}
PAIRS = {"8b-4gpu s1": ("8b-tail-s1-", "8b-sync-s1-"), "8b-4gpu s2": ("8b-tail-s2-", "8b-sync-s2-"),
         "4b-4gpu": ("4b-tail-s1-4gpu", "4b-sync-s1-4gpu"), "4b-2gpu": ("4b-tail-s1-2gpu", "4b-sync-s1-2gpu"),
         "1.7b-2gpu s1": ("1.7b-tail-s1-", "1.7b-sync-s1-")}
for name, (a, b) in PAIRS.items():
    ta, sy = run(a), run(b)
    d = {k: win(sy, 3, 10, k) - win(ta, 3, 10, k) for k in PH + ["total_s"]}
    acc = win(ta, 3, 10, "accepted") / win(sy, 3, 10, "accepted")
    att = win(ta, 3, 10, "attempted") / win(sy, 3, 10, "attempted")
    C[name] = dict(saving_pct=100 * d["total_s"] / win(sy, 3, 10, "total_s"),
                   share_from_training_pct=100 * d["train_s"] / d["total_s"],
                   share_from_generation_pct=100 * d["gen_s"] / d["total_s"],
                   accepted_ratio=acc, attempted_ratio=att,
                   train_time_ratio=win(ta, 3, 10, "train_s") / win(sy, 3, 10, "train_s"),
                   train_s_per_accepted_ratio=win(ta, 3, 10, "train_s") / win(sy, 3, 10, "train_s") / acc,
                   saving_per_accepted_token_pct=100 * (1 - win(ta, 3, 10, "total_s") / win(sy, 3, 10, "total_s") / acc))
out["C_tail_saving_parts"] = C

# ---------------------------------------------------------------- D. whole-run budgets in GPU-hours, 8B
D = {}
for s in SCHED:
    r = ARMS["8b-4gpu"][s]
    n = r["n_steps"]
    upd = sum(v["total_s"] for v in ser(r).values())
    D[s] = dict(updates=n, forecast_gpu_h=proto["8b-4gpu"]["predictions"][s]["total_s"] * n * 4 / 3600,
                update_gpu_h=upd * 4 / 3600, allocated_gpu_h=r["gpu_h"])
    D[s]["forecast_over_update_pct"] = signed(D[s]["forecast_gpu_h"], D[s]["update_gpu_h"])
    D[s]["forecast_over_allocated_pct"] = signed(D[s]["forecast_gpu_h"], D[s]["allocated_gpu_h"])
out["D_8b_budget_gpu_h"] = D
out["D_8b_forecast_mape_by_window"] = {f"{a}-{b}": mean(ape(proto["8b-4gpu"]["predictions"][s]["total_s"], win(ARMS["8b-4gpu"][s], a, b, "total_s"))
                                                       for s in SCHED) for a, b in ((3, 10), (3, 50))}
out["D_sync_8b_update_s_1_2_3"] = {s: [ser(ARMS["8b-4gpu"][s])[i]["total_s"] for i in range(1, 8)] for s in SCHED}

# ---------------------------------------------------------------- E. target calibration: every setting, signed, pilot length
E = {}


def calib(name, steps_fit, steps_test, only=None):
    """phase: pooled phase ratios on the registered forecast; median / mean: each schedule's own pilot updates."""
    arms, pr = ARMS[name], proto[name]["predictions"]
    fit = only or SCHED
    rat = {k: sum(ser(arms[s])[i][k] for s in fit for i in steps_fit) / sum(len(steps_fit) * pr[s][k] for s in fit) for k in PH}
    pred = {"registered": {s: pr[s]["total_s"] for s in SCHED},
            "phase": {s: sum(pr[s][k] * rat[k] for k in PH) for s in SCHED}}
    if only is None:
        pred["median"] = {s: st.median(ser(arms[s])[i]["total_s"] for i in steps_fit) for s in SCHED}
        pred["mean"] = {s: mean(ser(arms[s])[i]["total_s"] for i in steps_fit) for s in SCHED}
    obs = {s: mean(ser(arms[s])[i]["total_s"] for i in steps_test) for s in SCHED}
    return {m: dict(mape=mean(ape(p[s], obs[s]) for s in SCHED), signed_pct={s: signed(p[s], obs[s]) for s in SCHED},
                    choice=min(SCHED, key=p.get), winner=min(SCHED, key=obs.get)) for m, p in pred.items()}


for name in ARMS:
    E[name] = {"fit_3_5_score_6_10": calib(name, range(3, 6), range(6, 11))}
    E[name]["fit_sync_3_5_score_6_10"] = {"phase": calib(name, range(3, 6), range(6, 11), only=["sync"])["phase"]}
E["pilot_length_8b"] = {}
for hi in (3, 5, 7, 9, 12, 14, 17, 22):   # 3-7, 3-12, ... contain whole Tail cycles of five updates
    E["pilot_length_8b"][f"3-{hi}"] = calib("8b-4gpu", range(3, hi + 1), range(23, 51))
E["pilot_length_1.7b"] = {f"3-{hi}": calib("1.7b-2gpu", range(3, hi + 1), range(23, 101)) for hi in (3, 5, 7, 12, 17, 22)}
E["charged_replay"] = {k: json.loads((T / "results/osu-decisions.json").read_text())[k]["pilot_replay"]["median"]
                       for k in ("8b-4gpu-s1", "1.7b-2gpu-s1")}
out["E_calibration"] = E

# ---------------------------------------------------------------- F. size at a fixed layout on the new machine
F = {}
for name, big, sm in (("4b->8b, 4 GPUs", "8b-4gpu", "4b-4gpu"), ("1.7b->4b, 2 GPUs", "4b-2gpu", "1.7b-2gpu")):
    zb, zs = big.split("-")[0], sm.split("-")[0]
    F[name] = {"parameter_ratio": P_TOT[zb] / P_TOT[zs]}
    for s in SCHED:
        a, b = ARMS[big][s], ARMS[sm][s]
        q = lambda k: win(a, 3, 10, k) / win(b, 3, 10, k)
        F[name][s] = dict(time=q("total_s"), gen_time=q("gen_s"), train_time=q("train_s"), attempted=q("attempted"),
                          accepted=q("accepted"), gen_per_attempted=q("gen_s") / q("attempted"),
                          train_per_accepted=q("train_s") / q("accepted"))
out["F_fixed_layout_size"] = F

# ---------------------------------------------------------------- G. phase errors of the registered forecasts
G = {}
for name in ARMS:
    pr = proto[name]["predictions"]
    G[name] = {k: dict(mape=mean(ape(pr[s][k], win(ARMS[name][s], 3, 10, k)) for s in SCHED),
                       signed_pct={s: signed(pr[s][k], win(ARMS[name][s], 3, 10, k)) for s in SCHED})
               for k in ("gen_s", "train_s", "total_s")}
out["G_phase_errors"] = G

# ---------------------------------------------------------------- H. 8B error split into work and rate, and a token-rate rule
H = {}
layers = {}


def proxy(z):
    a = cm.ARCH[z]
    return a["layers"] * (2 * a["hidden"] * (a["heads"] + a["kv_heads"]) * a["head_dim"] + 3 * a["hidden"] * a["inter"]) \
        + a["vocab"] * a["hidden"]


mac = proxy("8b") / proxy("4b")
res = defaultdict(dict)
for s in SCHED:
    src, tgt = ARMS["4b-4gpu"][s], ARMS["8b-4gpu"][s]
    g, t, o = (win(src, 3, 10, k) for k in PH)
    ga, ta = win(tgt, 3, 10, "attempted") / win(src, 3, 10, "attempted"), win(tgt, 3, 10, "accepted") / win(src, 3, 10, "accepted")
    res["same_machine_source_tokens"][s] = (g + t) * mac + o
    res["same_machine_realized_tokens"][s] = (g * ga + t * ta) * mac + o
    # token-rate rule: seconds per token at the source, no dependence on size; tokens from the source
    res["token_rate_same_machine"][s] = g + t + o
    h = proto["8b-4gpu"]["predictions"][s]                       # historical 4B on two GPUs, scaled by mac/2
    scale = mac * 2 / 4
    res["token_rate_from_history"][s] = (h["gen_s"] + h["train_s"]) / scale * 2 / 4 + h["other_s"]
    res["registered"][s] = h["total_s"]
for m, p in res.items():
    obs = {s: win(ARMS["8b-4gpu"][s], 3, 10, "total_s") for s in SCHED}
    H[m] = dict(pred_s=dict(p), mape=mean(ape(p[s], obs[s]) for s in SCHED),
                signed_pct={s: signed(p[s], obs[s]) for s in SCHED}, choice=min(SCHED, key=p.get))
H["mac_ratio_8b_4b"] = mac
out["H_8b_work_rate"] = H
# the same token-rate rule (tokens and GPU-seconds per token carried unchanged) in the matrix is copy_smaller_time / GPUs
ph17 = {k: v for k, v in score["1.7b"].items()}
out["A_simple_baselines"]["4b"]["token_rate"] = evaluate(
    {k: (v["gen_s_meas"] + v["train_s_meas"]) / 2 + v["sec_per_step_meas"] - v["gen_s_meas"] - v["train_s_meas"] for k, v in ph17.items()}, "4b")
# the stored "Linear" baseline (a line in parameter count through 0.6B and 1.7B, over two GPUs) extended to all configurations
out["A_simple_baselines"]["4b"]["linear_through_two_sizes"] = evaluate(
    {k: (meas["1.7b"][k] + (meas["1.7b"][k] - meas["0.6b"][k]) / (P_TOT["1.7b"] - P_TOT["0.6b"]) * (P_TOT["4b"] - P_TOT["1.7b"])) / 2 for k in meas["1.7b"]}, "4b")
out["A_simple_baselines"]["1.7b"]["token_rate"] = out["A_simple_baselines"]["1.7b"]["copy_smaller_time"]

# ---------------------------------------------------------------- I. the paper's fitted work/rate model carried to 8B
FT = glob.glob(str(ROOT / "paper/data/frozen_4b/*fit_table.csv"))[0]
fit_rows = [r for r in csv.DictReader(open(FT)) if r["fit_ok"] == "1" and r["rerun"] in ("", "0") and "rerun" not in r["run"]]
CORE = ("s1", "s2", "s3")
ntot = {z: cm.arch_numbers(cm.ARCH[z])["n_total"] for z in cm.ARCH}


def bounded_fit(W, Y, w, lo):
    """Weighted least squares with slope >= lo and intercept >= 0 (enumerate the active sets)."""
    W, Y, w = (np.asarray(x, float) for x in (W, Y, w))
    cands = []
    sw = np.sqrt(w)
    a, b = np.linalg.lstsq(np.column_stack([W, np.ones_like(W)]) * sw[:, None], Y * sw, rcond=None)[0]
    if a >= lo and b >= 0:
        return float(a), float(b)
    a0 = max(lo, float((w * W * Y).sum() / (w * W * W).sum()))
    cands.append((a0, 0.0))
    cands.append((lo, max(0.0, float((w * (Y - lo * W)).sum() / w.sum()))))
    return min(cands, key=lambda c: float((w * (Y - c[0] * W - c[1]) ** 2).sum()))


def flops(z, U, Ra, q, acc_tok, B, ppo=False):
    a = cm.arch_numbers(cm.ARCH[z])
    Na, da, L = a["n_nonembed"] + a["vocab"] * a["hidden"], a["d_attn"], a["layers"]
    Pp = 0.0
    return a, Na, da, L


def gen_work(z, U, Pa, Ra, q):
    a = cm.arch_numbers(cm.ARCH[z])
    Na, da, L = a["n_nonembed"] + a["vocab"] * a["hidden"], a["d_attn"], a["layers"]
    lp, lr = Pa / q, Ra / q
    return (2 * Na * (U + Ra) + 2 * da * L * (U / lp) * lp ** 2 + 4 * da * L * q * (lp * lr + lr ** 2 / 2)) / 1e12


def train_work(z, Tt, B):
    a = cm.arch_numbers(cm.ARCH[z])
    Na, da, L = a["n_nonembed"] + a["vocab"] * a["hidden"], a["d_attn"], a["layers"]
    return 5 * (2 * Na * Tt + 2 * da * L * B * (Tt / B) ** 2) / 1e12


chk = []
for r in fit_rows:
    if r["algo"] == "grpo" and r["variant"] in CORE + ("len4k", "len1k"):
        g = gen_work(r["model"], f(r["attempted_prompt_unique_tokens"]), f(r["attempted_prompt_tokens"]),
                     f(r["attempted_response_tokens"]), f(r["gen_responses"]))
        t = train_work(r["model"], f(r["accepted_response_tokens"]) + f(r["accepted_prompt_tokens"]), 1024)
        chk.append((abs(g / f(r["gen_tflop_per_step"]) - 1), abs(t / f(r["train_tflop_per_step"]) - 1)))
out["I_work_formula_check_max_rel_err"] = [max(c[0] for c in chk), max(c[1] for c in chk)]

SEQS = {"n4": 512, "p64": 512, "n16": 2048, "p256": 2048}


def gw(r):
    return gen_work(r["model"], f(r["attempted_prompt_unique_tokens"]), f(r["attempted_prompt_tokens"]), f(r["attempted_response_tokens"]), f(r["gen_responses"]))


def tw(r):
    return train_work(r["model"], f(r["accepted_response_tokens"]) + f(r["accepted_prompt_tokens"]), SEQS.get(r["variant"], 1024))


coef = {}
for s in SCHED:
    rs = [r for r in fit_rows if r["algo"] == "grpo" and r["scheduler"] == s]
    w = [1.0 if r["variant"] in CORE else 0.5 for r in rs]
    lo = 1 / 312.0
    coef[s] = dict(
        gen=bounded_fit([gw(r) for r in rs], [f(r["gen_reward_s"]) for r in rs], w, lo),
        train=bounded_fit([tw(r) for r in rs], [f(r["train_s"]) for r in rs], w, lo),
        other=bounded_fit([2 * ntot[r["model"]] / 1e9 for r in rs], [f(r["sec_per_step"]) - f(r["gen_reward_s"]) - f(r["train_s"]) for r in rs], w, 0.0), n=len(rs))


def loglin(v06, v17, z):
    b = np.log(v17 / v06) / np.log(ntot["1.7b"] / ntot["0.6b"])
    return v17 * (ntot[z] / ntot["1.7b"]) ** b


def model_pred(z, gpus, s, tokens, eff=0.85):
    U, Pa, Ra, q, Tt = tokens
    c = coef[s]
    g = c["gen"][0] * gen_work(z, U, Pa, Ra, q) / (gpus * eff) + c["gen"][1]
    t = c["train"][0] * train_work(z, Tt, 1024) / (gpus * eff) + c["train"][1]
    o = c["other"][0] * 2 * ntot[z] / 1e9 / gpus + c["other"][1]
    return dict(gen_s=g, train_s=t, other_s=o, total_s=g + t + o)


def tokens_for(z, s, variant="len4k"):
    src = {m: next(r for r in fit_rows if r["algo"] == "grpo" and r["scheduler"] == s and r["variant"] == variant and r["model"] == m)
           for m in ("0.6b", "1.7b")}
    v = lambda m, k: f(src[m][k])
    ex = lambda k: float(loglin(v("0.6b", k), v("1.7b", k), z))
    return ex("attempted_prompt_unique_tokens"), ex("attempted_prompt_tokens"), ex("attempted_response_tokens"), \
        v("1.7b", "gen_responses"), ex("accepted_response_tokens") + ex("accepted_prompt_tokens")


I = {"check_4b_len4k": {}, "8b": {}}
for s in SCHED:
    p = model_pred("4b", 2, s, tokens_for("4b", s))
    stored = score["4b"][("grpo", s, "len4k")]
    I["check_4b_len4k"][s] = dict(rebuilt=p["total_s"], stored=stored["sec_per_step_pred"], measured=stored["sec_per_step_meas"])
for tag, eff in (("eff_0.85", 0.85), ("eff_1.0", 1.0)):
    preds = {s: model_pred("8b", 4, s, tokens_for("8b", s), eff) for s in SCHED}
    obs = {s: {k: win(ARMS["8b-4gpu"][s], 3, 10, k) for k in PH + ["total_s"]} for s in SCHED}
    I["8b"][tag] = dict(pred=preds, mape=mean(ape(preds[s]["total_s"], obs[s]["total_s"]) for s in SCHED),
                        signed_pct={s: signed(preds[s]["total_s"], obs[s]["total_s"]) for s in SCHED},
                        gen_signed={s: signed(preds[s]["gen_s"], obs[s]["gen_s"]) for s in SCHED},
                        train_signed={s: signed(preds[s]["train_s"], obs[s]["train_s"]) for s in SCHED},
                        choice=min(SCHED, key=lambda s: preds[s]["total_s"]))
# conditional: attempted and accepted response tokens as realized at 8B (updates 3-10), prompt tokens and requests as extrapolated
cond = {}
for s in SCHED:
    U, Pa, Ra, q, Tt = tokens_for("8b", s)
    src = next(r for r in fit_rows if r["algo"] == "grpo" and r["scheduler"] == s and r["variant"] == "len4k" and r["model"] == "1.7b")
    Ra2, Acc2 = win(ARMS["8b-4gpu"][s], 3, 10, "attempted"), win(ARMS["8b-4gpu"][s], 3, 10, "accepted")
    cond[s] = dict(model_pred("8b", 4, s, (U, Pa, Ra2, q, Acc2 + f(src["accepted_prompt_tokens"]))), extrapolated_attempted=Ra, realized_attempted=Ra2)
I["8b"]["realized_tokens"] = dict(pred=cond, mape=mean(ape(cond[s]["total_s"], win(ARMS["8b-4gpu"][s], 3, 10, "total_s")) for s in SCHED),
                                  signed_pct={s: signed(cond[s]["total_s"], win(ARMS["8b-4gpu"][s], 3, 10, "total_s")) for s in SCHED},
                                  choice=min(SCHED, key=lambda s: cond[s]["total_s"]))
# the same model against the new machine at 4B, to see how much of the 8B miss is already there
for name, z, g in (("4b-2gpu", "4b", 2), ("4b-4gpu", "4b", 4), ("1.7b-2gpu", "1.7b", 2)):
    pr = {s: model_pred(z, g, s, tokens_for(z, s))["total_s"] for s in SCHED}
    ob = {s: win(ARMS[name][s], 3, 10, "total_s") for s in SCHED}
    I[name] = dict(mape=mean(ape(pr[s], ob[s]) for s in SCHED), signed_pct={s: signed(pr[s], ob[s]) for s in SCHED})
out["I_fitted_model_at_8b"] = I

live_all = json.loads((ROOT / "paper/data/live_progress.json").read_text())["completed_larger_runs"]
# ---------------------------------------------------------------- J. one extra reference at another batch size (4B calibration)
J = {}
SEQ = {"default": 1024, "len1k": 1024, "len4k": 1024, "n4": 512, "p64": 512, "n16": 2048, "p256": 2048}
for z in ("1.7b", "4b"):
    ks = sorted(meas[z])
    base_ref = ("grpo", "sync", "default")
    seed1 = next(f(r["sec_per_step"]) for r in live_all if r["model"] == z and r["algorithm"] == "grpo" and r["scheduler"] == "sync" and r["variant"] == "s1")
    for v in ("n4", "p64", "n16", "p256"):
        ref2 = ("grpo", "sync", v)
        r0 = np.log(seed1 / fc[z][base_ref])
        r1 = np.log(meas[z][ref2] / fc[z][ref2])
        g = (r1 - r0) / np.log(SEQ[v] / 1024)
        test = [k for k in ks if k[2] != "default" and k != ref2]
        two_ref = mean(ape(fc[z][k] * np.exp(r0 + g * np.log(SEQ[k[2]] / 1024)), meas[z][k]) for k in test)
        one_ref = mean(ape(fc[z][k] * np.exp(r0), meas[z][k]) for k in test)
        J[f"{z} default+{v}"] = dict(n_test=len(test), one_reference_mape=float(one_ref), two_reference_mape=float(two_ref),
                                     uncorrected_mape=mean(ape(fc[z][k], meas[z][k]) for k in test))
out["J_second_reference"] = J

# ---------------------------------------------------------------- K. late windows, naive projection, source-run cost
K = {}
for name, (a, b) in PAIRS.items():
    n = min(ARMS_n := run(a)["n_steps"], run(b)["n_steps"])
    if n >= 50:
        K[name] = {f"{lo}-{hi}": 100 * (1 - win(run(a), lo, hi, "total_s") / win(run(b), lo, hi, "total_s"))
                   for lo, hi in ((3, 10), (3, 25), (26, 50)) + (((51, 100),) if n >= 100 else ())}
        K[name]["attempted_ratio"] = {f"{lo}-{hi}": win(run(a), lo, hi, "attempted") / win(run(b), lo, hi, "attempted")
                                      for lo, hi in ((3, 10), (3, 25), (26, 50)) + (((51, 100),) if n >= 100 else ())}
naive = {}
for s in ("tail", "sync", "sorted"):
    r = run(f"1.7b-{s}-s1-")
    p = win(r, 3, 10, "total_s") * 100 * 2 / 3600
    p50 = win(r, 3, 50, "total_s") * 100 * 2 / 3600
    naive[s] = dict(from_3_10=p, from_3_50=p50, allocated=r["gpu_h"], short_pct_3_10=100 * (1 - p / r["gpu_h"]),
                    short_pct_3_50=100 * (1 - p50 / r["gpu_h"]))
K["1.7b_early_time_projection_gpu_h"] = naive
live = json.loads((ROOT / "paper/data/live_progress.json").read_text())["completed_larger_runs"]
src = {r["scheduler"]: r["gpu_h_total"] for r in live if r["model"] == "4b" and r["algorithm"] == "grpo" and r["variant"] == "len4k"}
save = {"s1_without_failure": run("8b-sync-s1-")["gpu_h"] - run("8b-tail-s1-")["gpu_h"],
        "s2": run("8b-sync-s2-")["gpu_h"] - run("8b-tail-s2-")["gpu_h"]}
fail = sum(v["gpu_h"] for k, v in osu.items() if k.startswith("8b-tail-s1") and not v["complete"])
K["source_runs_4b_gpu_h"] = dict(src, total=sum(src.values()))
K["saving_8b_gpu_h"] = dict(save, both_seeds_with_failure=save["s1_without_failure"] + save["s2"] - fail,
                            both_seeds_sync=run("8b-sync-s1-")["gpu_h"] + run("8b-sync-s2-")["gpu_h"])
K["saving_8b_gpu_h"]["both_seeds_with_failure_pct"] = 100 * K["saving_8b_gpu_h"]["both_seeds_with_failure"] / K["saving_8b_gpu_h"]["both_seeds_sync"]
out["K_long_run"] = K

# ---------------------------------------------------------------- L. the headline 0.6B GRPO case, one chain
core = {}
runs06 = list(csv.DictReader(open(ROOT / "paper/data/fit_first50_06b.csv")))
for s in SCHED:
    rs = [r for r in runs06 if r["algo"] == "grpo" and r["scheduler"] == s and r["variant"] == "default" and "rerun" not in r["run"]]
    assert len(rs) == 3, (s, len(rs))
    core[s] = {k: mean(f(r[c]) for r in rs) for k, c in
               (("total_s", "sec_per_step"), ("gen_s", "gen_s"), ("train_s", "train_s"), ("other_s", "other_s"),
                ("attempted", "att_resp"), ("accepted", "acc_resp"))}
L = {"runs": core}
for s in ("tail", "sorted"):
    a, b = core[s], core["sync"]
    d = a["total_s"] - b["total_s"]
    rate_b, rate_a = b["gen_s"] / b["attempted"], a["gen_s"] / a["attempted"]
    L[s] = dict(slowdown_s=d, attempted_ratio=a["attempted"] / b["attempted"], accepted_ratio=a["accepted"] / b["accepted"],
                gen_delta_s=a["gen_s"] - b["gen_s"], train_delta_s=a["train_s"] - b["train_s"],
                extra_work_at_sync_rate_s=(a["attempted"] - b["attempted"]) * rate_b,
                rate_term_s=(rate_a - rate_b) * a["attempted"])
    L[s]["extra_work_share_pct"] = 100 * L[s]["extra_work_at_sync_rate_s"] / d
out["L_headline_chain_0.6b"] = L

# ---------------------------------------------------------------- M. algorithm: cost per update vs accuracy (default, Sync)
M = {}
r06 = list(csv.DictReader(open(ROOT / "paper/data/runs_06b.csv")))
for a in ("grpo", "ppo", "dapo"):
    rs = [r for r in r06 if r["algo"] == a and r["scheduler"] == "sync" and r["variant"] in CORE and r["rerun"] in ("", "0", "False", "false")]
    M.setdefault("0.6b", {})[a] = dict(n=len(rs), s_per_update=meas["0.6b"][(a, "sync", "default")],
                                       val50=100 * mean(f(r["val_acc_step50"]) for r in rs), val100=100 * mean(f(r["val_acc_step100"]) for r in rs))
    for z in ("1.7b", "4b"):
        rs = [r for r in live if r["model"] == z and r["algorithm"] == a and r["scheduler"] == "sync" and r["variant"] in ("default",) + CORE]
        M.setdefault(z, {})[a] = dict(n=len(rs), s_per_update=meas[z][(a, "sync", "default")],
                                      val50=100 * mean(r["val50"] for r in rs), val100=100 * mean(r["val100"] for r in rs))
out["M_algorithm_cost_accuracy"] = M

(T / "analysis/plan_gaps.json").write_text(json.dumps(out, indent=1, default=float))


def show(x, d=0):
    if isinstance(x, dict):
        for k, v in x.items():
            if isinstance(v, dict) and any(isinstance(q, dict) for q in v.values()):
                print("  " * d + str(k)); show(v, d + 1)
            elif isinstance(v, dict):
                print("  " * d + f"{k}: " + ", ".join(f"{a}={b:.3f}" if isinstance(b, (float, np.floating)) else f"{a}={b}" for a, b in v.items()))
            else:
                print("  " * d + f"{k}: {v:.4f}" if isinstance(v, float) else "  " * d + f"{k}: {v}")


show(out)
