"""Write the tables that use plan_gaps.json (post hoc checks added on 12/21).

Outputs in ../manuscript/tables: size_baselines.tex, early_saving_parts.tex, pilot_all_settings.tex,
budget_8b_gpuh.tex, fixed_layout_size.tex, budget_8b_rules.tex.
"""
import json
from pathlib import Path

T = Path(__file__).resolve().parents[1]
g = json.loads((T / "analysis/plan_gaps.json").read_text())
OUT = T / "manuscript/tables"


def write(name, spec, head, body):
    out = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *head, "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]
    (OUT / name).write_text("\n".join(out) + "\n")
    print(name); print("\n".join(out)); print()


def sg(x, d=1):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        return s.lstrip("-")
    return f"$-${s[1:]}" if s[0] == "-" else "+" + s


a = g["A_simple_baselines"]
rows = [("Forecast (0.6B fit; 0.6B+1.7B fit)", a["1.7b"]["forecast"], a["4b"]["forecast"]),
        ("Smaller model's time, unchanged", a["1.7b"]["copy_smaller_time"], a["4b"]["copy_smaller_time"]),
        ("Smaller model's time $\\times$ parameter ratio / GPUs", a["1.7b"]["parameter_ratio"], a["4b"]["parameter_ratio_over_gpus"]),
        ("\\quad with the assumed 0.85 two-GPU efficiency", None, a["4b"]["parameter_ratio_over_gpus_eff085"]),
        ("\\quad with the 0.73 efficiency measured later", None, a["4b"]["parameter_ratio_over_gpus_eff073"]),
        ("\\quad from 0.6B, two sizes down", None, a["4b"]["parameter_ratio_from_0.6b"])]


def cell(e):
    return ["--"] * 4 if e is None else [f"{e['mape']:.1f}", f"{e['worst_ape']:.1f}", f"{e['spearman']:.3f}", str(e["hits_of_21"])]


write("size_baselines.tex", "lrrrrrrrr",
      [" & \\multicolumn{4}{c}{Target 1.7B, one GPU} & \\multicolumn{4}{c}{Target 4B, two GPUs} \\\\",
       "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
       "Prediction & MAPE (\\%) & Worst (\\%) & Rank corr. & Hits & MAPE (\\%) & Worst (\\%) & Rank corr. & Hits \\\\"],
      [" & ".join([n] + cell(x) + cell(y)) + " \\\\" for n, x, y in rows])

c = g["C_tail_saving_parts"]
names = [("8b-4gpu s1", "8B, 4 GPUs, seed 1"), ("8b-4gpu s2", "8B, 4 GPUs, seed 2"), ("4b-4gpu", "4B, 4 GPUs"),
         ("4b-2gpu", "4B, 2 GPUs"), ("1.7b-2gpu s1", "1.7B, 2 GPUs, seed 1")]
write("early_saving_parts.tex", "lrrrrrr",
      [" & Time & \\multicolumn{2}{c}{Share of the saving (\\%)} & \\multicolumn{2}{c}{Tail / Sync tokens} & Saving per \\\\",
       "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
       "Setting & saved (\\%) & Generation & Training & Attempted & Accepted & accepted token (\\%) \\\\"],
      [f"{n} & {c[k]['saving_pct']:.1f} & {c[k]['share_from_generation_pct']:.0f} & {c[k]['share_from_training_pct']:.0f} & "
       f"{c[k]['attempted_ratio']:.2f} & {c[k]['accepted_ratio']:.2f} & {sg(c[k]['saving_per_accepted_token_pct'])} \\\\" for k, n in names])

e = g["E_calibration"]
body = []
for k, n in (("8b-4gpu", "8B, 4 GPUs"), ("4b-4gpu", "4B, 4 GPUs"), ("4b-2gpu", "4B, 2 GPUs"), ("1.7b-2gpu", "1.7B, 2 GPUs")):
    for i, (m, lab) in enumerate((("registered", "Registered forecast"), ("phase", "Pooled phase ratios"), ("median", "Median pilot update"), ("mean", "Mean pilot update"))):
        x = e[k]["fit_3_5_score_6_10"][m]
        assert x["choice"] == x["winner"] == "tail"
        body.append(f"{n if i == 0 else ''} & {lab} & {x['mape']:.1f} & " + " & ".join(sg(x["signed_pct"][s]) for s in ("sync", "tail", "sorted")) + " \\\\")
    if k != "1.7b-2gpu":
        body.append("\\addlinespace")
write("pilot_all_settings.tex", "llrrrr",
      [" & & & \\multicolumn{3}{c}{Signed error (\\%)} \\\\", "\\cmidrule(lr){4-6}",
       "Target & Budget rule & MAPE (\\%) & Sync & Tail & Sorted \\\\"], body)

d = g["D_8b_budget_gpu_h"]
write("budget_8b_gpuh.tex", "lrrrr",
      ["Schedule & Forecast for 50 updates & Measured updates & Allocated run & Forecast over allocated (\\%) \\\\"],
      [f"{s.capitalize()} & {d[s]['forecast_gpu_h']:.1f} & {d[s]['update_gpu_h']:.2f} & {d[s]['allocated_gpu_h']:.2f} & {sg(d[s]['forecast_over_allocated_pct'])} \\\\"
       for s in ("sync", "tail", "sorted")])

f = g["F_fixed_layout_size"]
body = []
for k, n in (("4b->8b, 4 GPUs", "4B to 8B, four GPUs"), ("1.7b->4b, 2 GPUs", "1.7B to 4B, two GPUs")):
    for i, s in enumerate(("sync", "tail", "sorted")):
        x = f[k][s]
        body.append(f"{n if i == 0 else ''} & {x_r if i else format(f[k]['parameter_ratio'], '.2f')} & {s.capitalize()} & {x['time']:.2f} & {x['attempted']:.2f} & {x['accepted']:.2f} & "
                    f"{x['gen_per_attempted']:.2f} & {x['train_per_accepted']:.2f} \\\\" if (x_r := "") == "" else "")
write("fixed_layout_size.tex", "lrlrrrrr",
      [" & & & & \\multicolumn{2}{c}{Tokens} & \\multicolumn{2}{c}{Seconds per token} \\\\", "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
       "Size step & Parameters & Schedule & Time & Attempted & Accepted & Generation & Training \\\\"], body)

h, i8 = g["H_8b_work_rate"], g["I_fitted_model_at_8b"]["8b"]
rr = [("Registered scaling from historical 4B", h["registered"]), ("GPU-seconds per token unchanged from historical 4B", h["token_rate_from_history"]),
      ("Fitted model of Section~\\ref{sec:prospective}, extended to 8B", dict(i8["eff_0.85"])),
      ("Registered scaling from 4B on the new machine", h["same_machine_source_tokens"]),
      ("\\quad with the token counts realized at 8B", h["same_machine_realized_tokens"]),
      ("GPU-seconds per token unchanged from 4B on the new machine", h["token_rate_same_machine"])]
write("budget_8b_rules.tex", "lrrrrl",
      [" & & \\multicolumn{3}{c}{Signed error (\\%)} & \\\\", "\\cmidrule(lr){3-5}", "Rule & MAPE (\\%) & Sync & Tail & Sorted & Choice \\\\"],
      [f"{n} & {x['mape']:.1f} & " + " & ".join(sg(x["signed_pct"][s]) for s in ("sync", "tail", "sorted")) + f" & {x['choice'].capitalize()} \\\\" for n, x in rr])
