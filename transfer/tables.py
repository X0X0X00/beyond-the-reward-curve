"""Create both main-text tables from the machine-readable replay."""
from replay import ROOT
import csv

tables=ROOT/"manuscript"/"tables"
calib={(r["size"],r["default_runs"],r["method"]):r for r in csv.DictReader((ROOT/"results"/"calibration.csv").open())}
summary=list(csv.DictReader((ROOT/"results"/"summary.csv").open()))
lines=[r"\begin{tabular}{lrrrr}",r"\toprule",r" & \multicolumn{2}{c}{1.7B} & \multicolumn{2}{c}{4B}\\",
       r"Default runs & Scalar & Phase & Scalar & Phase \\",r"\midrule"]
for n,label in zip(("0","1","3","9"),("0 (frozen)","1 (GRPO Sync)","3 (all Sync)","9 (all defaults)")):
    values=[label]
    for size in ("1.7b","4b"):
        for method in ("scalar","phases"):
            r=calib[size,n,method if n!="0" else "frozen"]
            values.append(f"{float(r['mape']):.2f} / {r['under_by_gt10']}")
    lines.append(" & ".join(values)+r" \\")
(tables/"calibration.tex").write_text("\n".join(lines+[r"\bottomrule",r"\end{tabular}",""]))
lines=[r"\begin{tabular}{lrrrrr}",r"\toprule",r" & & & \multicolumn{3}{c}{Mean across 42 choices (\%)} \\",
       r"Rule & Hits & Within 5\% & Excess time & Time saved & GPU-hours saved \\",r"\midrule"]
for r in summary:
    if r["size"]!="pooled":continue
    lab={"sync":"Always Sync","forecast":"Frozen forecast","transfer":"Reuse winner","oracle":"Hindsight"}[r["method"]]
    lines.append(" & ".join([lab,r["hits"],r["within5"]]+[f"{float(r[k]):.2f}" for k in
        ("mean_regret_pct","saving_pct","realized_gpu_saving_pct")])+r" \\")
(tables/"decisions.tex").write_text("\n".join(lines+[r"\bottomrule",r"\end{tabular}",""]))
