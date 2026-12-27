"""Write the prospective-result tables for the manuscript from analysis outputs.

Inputs: ../results/osu.json, ../protocol.json, posthoc.json, osu_paired_quality.txt,
req_idle_node1.json and round2_gpu_hours.json (1.7B seeds 2 and 3 on the follow-up cluster).
Outputs: ../manuscript/tables/prospective_outcomes.tex, prospective_budget.tex and prospective_arms.tex.
"""
import json
import statistics as st
from pathlib import Path

A = Path(__file__).resolve().parent
T = A.parent
osu = json.loads((T / "results" / "osu.json").read_text())["attempts"]
proto = json.loads((T / "protocol.json").read_text())["targets"]
ph = json.loads((A / "posthoc.json").read_text())
idle1 = json.loads((A / "req_idle_node1.json").read_text())
gh2 = json.loads((A / "round2_gpu_hours.json").read_text())["totals"]
pairs = {}
for line in (A / "osu_paired_quality.txt").read_text().splitlines():
    if line.startswith("PAIR "):
        d = json.loads(line[5:])
        pairs[(d["label"], d["step"])] = d

# 1.7B seeds 2 and 3 (follow-up cluster), Tail vs Sync at update 100. osu_paired_quality.py ran on that cluster and
# only its aggregates were exported; they are copied from README.md, Round 2, "1.7B seed 2" and "1.7B seed 3".
# McNemar p is kept at the two decimals the source gives.
pairs[("1.7B s2 Tail vs Sync", 100)] = {"a_correct": 357, "b_correct": 353, "diff_pp": 0.8, "boot95": [-2.6, 4.2], "mcnemar_p": "0.74"}
pairs[("1.7B s3 Tail vs Sync", 100)] = {"a_correct": 348, "b_correct": 351, "diff_pp": -0.6, "boot95": [-3.8, 2.6], "mcnemar_p": "0.81"}
# Seed 3 raw timing is confounded by GPU placement (README.md, "1.7B seed 3"). The table prints the placement-adjusted
# saving over updates 3-10 from the README's adjusted-window table ("+ sync, gen"); the per-launch placement data it
# needs stay on the cluster. The raw value is checked against req_idle_node1.json below.
S3_ADJ_EARLY = (14.3, 16.0)
S3_RAW_EARLY = 27.3


def run(prefix):
    hits = [k for k, v in osu.items() if k.startswith(prefix) and v["complete"]]
    assert len(hits) == 1, (prefix, hits)
    return osu[hits[0]]


def early(r):
    s = {int(k): v for k, v in r["series"].items()}
    return st.mean(s[i]["total_s"] for i in range(3, 11))


def mape(target, arms):
    p = proto[target]["predictions"]
    return st.mean(100 * abs(p[s]["total_s"] / early(r) - 1) for s, r in arms.items())


def q(label, step):
    d = pairs[(label, step)]
    lo, hi = d["boot95"]
    sign = "+" if d["diff_pp"] > 0 else ("$-$" if d["diff_pp"] < 0 else "")
    fmt = lambda x: ("$-$" if x < 0 else "") + f"{abs(x):.1f}"
    return f"{sign}{abs(d['diff_pp']):.1f} [{fmt(lo)}, {fmt(hi)}]", d["mcnemar_p"]


def pct(x):
    return ("$-$" if x < 0 else "") + f"{abs(x):.1f}"


ev = ph["early_vs_whole_run"]
arms8 = {s: (osu["8b-tail-s1-1797731342"] if s == "tail" else run(f"8b-{s}-s1-")) for s in ["tail", "sync", "sorted"]}
arms17 = {s: run(f"1.7b-{s}-s1-") for s in ["tail", "sync", "sorted"]}
arms4 = {g: {s: run(f"4b-{s}-s1-{g}") for s in ["tail", "sync", "sorted"]} for g in ["2gpu", "4gpu"]}

rows = []


def winner(arms):
    e = {s: early(r) for s, r in arms.items()}
    return min(e, key=e.get).capitalize()


def meets(label, step):
    d = pairs[(label, step)]
    return "Yes" if d["a_correct"] >= d["b_correct"] - 5 else "No"


qa, pa = q("8B s1 Tail vs Sync", 50)
rows.append(("8B, seed 1", "4", "50", f"{proto['8b-4gpu']['predictions']['tail']['total_s']:.0f} / {early(arms8['tail']):.0f}",
             f"{mape('8b-4gpu', arms8):.1f}", winner(arms8), pct(ev['8b-s1']['early_saving_pct']),
             f"{pct(ev['8b-s1']['saving_with_failed_launch_pct'])} ({pct(ev['8b-s1']['wall_saving_pct'])})", qa, f"{pa:.3f}",
             meets("8B s1 Tail vs Sync", 50)))
arms8s2 = {"tail": run("8b-tail-s2-"), "sync": run("8b-sync-s2-")}
qa, pa = q("8B s2 Tail vs Sync", 50)
rows.append(("8B, seed 2\\textsuperscript{a}", "4", "50", f"{proto['8b-4gpu']['predictions']['tail']['total_s']:.0f} / {early(arms8s2['tail']):.0f}",
             "--", winner(arms8s2), pct(ev['8b-s2']['early_saving_pct']), pct(ev['8b-s2']['saving_with_failed_launch_pct']), qa, f"{pa:.3f}",
             meets("8B s2 Tail vs Sync", 50)))
for g, n in [("2gpu", "2"), ("4gpu", "4")]:
    t = f"4b-{g}"
    e = {s: early(r) for s, r in arms4[g].items()}
    sav = 100 * (1 - e["tail"] / e["sync"])
    rows.append((f"4B", n, "10", f"{proto[t]['predictions']['tail']['total_s']:.0f} / {e['tail']:.0f}",
                 f"{mape(t, arms4[g]):.1f}", winner(arms4[g]), pct(sav), "--", "--", "--", "--"))
qa, pa = q("1.7B Tail vs Sync", 100)
rows.append(("1.7B, seed 1", "2", "100", f"{proto['1.7b-2gpu']['predictions']['tail']['total_s']:.0f} / {early(arms17['tail']):.0f}",
             f"{mape('1.7b-2gpu', arms17):.1f}", winner(arms17), pct(ev['1.7b-s1']['early_saving_pct']),
             pct(ev['1.7b-s1']['saving_with_failed_launch_pct']), qa, f"{pa:.3f}", meets("1.7B Tail vs Sync", 100)))


# Seeds 2 and 3 ran on another cluster: no forecast or MAPE (the forecast was made for the new machine), and
# early times from req_idle_node1.json (updates 3-10, same definition as the new-machine rows).
def node1(arm, seed):
    hits = [v for k, v in idle1.items() if f"1.7b-{arm}-s{seed}-2gpu" in k]
    assert len(hits) == 1, (arm, seed, hits)
    return hits[0]["windows"]["3-10"]["mean_step_s"]


e2 = {"tail": node1("tail", 2), "sync": node1("sync", 2)}
qa, pa = q("1.7B s2 Tail vs Sync", 100)
rows.append(("1.7B, seed 2\\textsuperscript{c}", "2", "100", "--", "--", min(e2, key=e2.get).capitalize(),
             pct(100 * (1 - e2["tail"] / e2["sync"])), pct(100 * (1 - gh2["s2_tail"] / gh2["s2_sync"])), qa, pa,
             meets("1.7B s2 Tail vs Sync", 100)))
e3 = {"tail": node1("tail", 3), "sync": node1("sync", 3)}
assert abs(100 * (1 - e3["tail"] / e3["sync"]) - S3_RAW_EARLY) < 0.06 and min(S3_ADJ_EARLY) > 0
qa, pa = q("1.7B s3 Tail vs Sync", 100)
rows.append(("1.7B, seed 3\\textsuperscript{c}", "2", "100", "--", "--", min(e3, key=e3.get).capitalize(),
             f"{S3_ADJ_EARLY[0]:.1f}--{S3_ADJ_EARLY[1]:.1f}\\textsuperscript{{d}}", "--", qa, pa,
             meets("1.7B s3 Tail vs Sync", 100)))

out = ["\\begin{tabular}{lrrrrlrrlrl}", "\\toprule",
       " & & & Tail s/update & 3-sched. & Early & \\multicolumn{2}{c}{Tail saving vs.\\ Sync (\\%)} & Tail $-$ Sync & & Meets quality \\\\",
       "\\cmidrule(lr){7-8}",
       "Target & GPUs & Updates & forecast / meas. & MAPE (\\%) & winner & Steps 3--10 & Whole run & accuracy (pp) [95\\% CI] & $p$ & criterion \\\\",
       "\\midrule"]
for r in rows:
    out.append(" & ".join(r) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(T / "manuscript" / "tables" / "prospective_outcomes.tex").write_text("\n".join(out) + "\n")

# Budget diagnostics for 8B seed 1.
re = ph["reextrapolate_8b_s1_from_osu_4b"]
cal = ph["equal_budget_calibration_8b_s1"]
hw = ph["hardware_ratio_osu_over_history_4b_2gpu"]
pr = ph["budget_baselines_8b_s1"]["parameter_ratio"]  # historical 4B time x (8.191B / 4.023B) x (2 / 4 GPUs)
b = ["\\begin{tabular}{lrl}", "\\toprule",
     "Budget for 8B on four GPUs (seed 1) & MAPE (\\%) & Choice \\\\", "\\midrule",
     f"Parameter ratio from historical 4B & {pr['mape_pct']:.1f} & {pr['choice'].capitalize()} \\\\",
     f"Registered forecast from historical 4B, steps 3--10 & {re['frozen_history']['mape_pct']:.1f} & Tail \\\\",
     f"Same scaling, source 4B re-measured on the new machine, two GPUs\\textsuperscript{{b}} & {re['4b-2gpu']['mape_pct']:.1f} & {re['4b-2gpu']['choice'].capitalize()} \\\\",
     f"Same scaling, source 4B re-measured on the new machine, four GPUs\\textsuperscript{{b}} & {re['4b-4gpu']['mape_pct']:.1f} & {re['4b-4gpu']['choice'].capitalize()} \\\\",
     "\\midrule",
     "\\multicolumn{3}{l}{Equal-budget pilots on the target: fit on steps 3--5 of each schedule, score on steps 6--10} \\\\",
     f"\\quad Registered forecast, uncorrected & {cal['frozen']['mape_pct']:.1f} & {cal['frozen']['choice'].capitalize()} \\\\",
     f"\\quad Pooled phase ratios applied to the forecast & {cal['phase_calibrated']['mape_pct']:.1f} & {cal['phase_calibrated']['choice'].capitalize()} \\\\",
     f"\\quad Median of the observed pilot steps & {cal['direct_median']['mape_pct']:.1f} & {cal['direct_median']['choice'].capitalize()} \\\\",
     "\\bottomrule", "\\end{tabular}"]
(T / "manuscript" / "tables" / "prospective_budget.tex").write_text("\n".join(b) + "\n")

macros = {
    "hwTail": hw["tail"]["total_s"], "hwSync": hw["sync"]["total_s"], "hwSorted": hw["sorted"]["total_s"],
}
print("\n".join(out))
print("\n".join(b))
print({k: round(v, 3) for k, v in macros.items()})
print("1.7B Sorted", q("1.7B Sorted vs Sync", 100), "repeat", q("1.7B Sync repeat vs Sync (same seed)", 100))

# Per-arm appendix table: registered forecast and measured phases (updates 3-10), bill, accuracy.
def em(r, k):
    s = {int(i): v for i, v in r["series"].items()}
    return st.mean(s[i][k] for i in range(3, 11))


order = [("8b-4gpu", "8b-tail-s1-1797731342", "1", "Tail"), ("8b-4gpu", "8b-sync-s1-", "1", "Sync"), ("8b-4gpu", "8b-sorted-s1-", "1", "Sorted"),
         ("8b-4gpu", "8b-sync-s2-", "2", "Sync"), ("8b-4gpu", "8b-tail-s2-", "2", "Tail"),
         ("4b-2gpu", "4b-tail-s1-2gpu", "1", "Tail"), ("4b-2gpu", "4b-sync-s1-2gpu", "1", "Sync"), ("4b-2gpu", "4b-sorted-s1-2gpu", "1", "Sorted"),
         ("4b-4gpu", "4b-tail-s1-4gpu", "1", "Tail"), ("4b-4gpu", "4b-sync-s1-4gpu", "1", "Sync"), ("4b-4gpu", "4b-sorted-s1-4gpu", "1", "Sorted"),
         ("1.7b-2gpu", "1.7b-tail-s1-", "1", "Tail"), ("1.7b-2gpu", "1.7b-sync-s1-", "1", "Sync"),
         ("1.7b-2gpu", "1.7b-sorted-s1-", "1", "Sorted"), ("1.7b-2gpu", "1.7b-sync-repeat1-", "1r", "Sync")]
lab = {"8b-4gpu": "8B, 4 GPUs", "4b-2gpu": "4B, 2 GPUs", "4b-4gpu": "4B, 4 GPUs", "1.7b-2gpu": "1.7B, 2 GPUs"}
arm = ["\\begin{tabular}{llrrrrrrrrrr}", "\\toprule",
       " & & & \\multicolumn{3}{c}{Forecast (s)} & \\multicolumn{3}{c}{Measured, updates 3--10 (s)} & & & \\\\",
       "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}",
       "Setting & Schedule & Seed & Gen. & Train & Other & Gen. & Train & Other & Updates & GPU-h & Acc. (\\%) \\\\", "\\midrule"]
prev = None
for tgt, pre, seed, name in order:
    r = osu[pre] if pre in osu else run(pre)
    p = proto[tgt]["predictions"][name.lower()]
    acc = f"{100 * r['accuracy']:.1f}" if r.get("accuracy") is not None else "--"
    if prev and prev != tgt:
        arm.append("\\addlinespace")
    prev = tgt
    arm.append(" & ".join([lab[tgt], name, seed, f"{p['gen_s']:.1f}", f"{p['train_s']:.1f}", f"{p['other_s']:.1f}",
                           f"{em(r, 'gen_s'):.1f}", f"{em(r, 'train_s'):.1f}", f"{em(r, 'other_s'):.1f}",
                           str(len(r["series"])), f"{r['gpu_h']:.2f}", acc]) + " \\\\")
fail = osu["8b-tail-s1-1797730573"]
arm.append("\\addlinespace")
arm.append(f"8B, 4 GPUs & Tail & 1 & \\multicolumn{{6}}{{l}}{{Failed launch, stopped during initialization}} & 0 & {fail['gpu_h']:.2f} & -- \\\\")
arm += ["\\bottomrule", "\\end{tabular}"]
(T / "manuscript" / "tables" / "prospective_arms.tex").write_text("\n".join(arm) + "\n")
print("\n".join(arm[-8:]))
