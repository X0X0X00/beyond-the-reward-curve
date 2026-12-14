"""figures/ablation_dedicated.pdf and tables/ablation_*.tex for the dedicated-host ablation (Appendix C.8).

  python -I scripts/fig_ablation_dedicated.py --pairs data/ablation_dedicated_pairs.csv --summary data/ablation_dedicated.json --out .

Style follows the preprint's scripts/fig_style.py: DejaVu Sans 9 pt, no top/right spines, Type 42 fonts,
tight bounding box with 0.02 in padding, 6.5 in full width, in-figure text at least 7 pt, and the
encodings of figures/retiming.pdf (measured: filled black circle; work-predicted: hollow blue square;
work-normalized: orange diamond).
"""
import argparse, csv, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
                     "legend.frameon": False, "legend.fontsize": 8})
COLORS = {"grpo": "#2878B5", "ppo": "#D37228", "dapo": "#439A71"}
VN = {"default": "s1", "len1k": "L=1K", "n4": "n=4", "p64": "P=64"}
ORDER_A = ["grpo", "ppo", "dapo"]
ORDER_V = ["default", "len1k", "n4", "p64"]


def label(p):
    return f"{p['algo'].upper()} Sync {VN[p['variant']]}"


def signed(x, nd=1):
    if round(x, nd) == 0:
        return f"{0:.{nd}f}"
    return f"{x:+.{nd}f}".replace("-", r"\textminus{}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    rows = list(csv.DictReader(open(a.pairs)))
    for r in rows:
        for k, v in r.items():
            if k not in ("run", "algo", "variant"):
                r[k] = float(v)
    rows.sort(key=lambda r: (ORDER_A.index(r["algo"]), ORDER_V.index(r["variant"])))
    sm = json.load(open(a.summary))

    # ---------------- figure: (a) update time, as in figures/retiming.pdf; (b) work-normalized phase change
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.3), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    yy = list(range(len(rows)))
    for k, lab, col, mk, z, hollow in [("d_work_pred", "Work-predicted $\\Delta\\hat t$", "#5386B9", "s", 3, True),
                                       ("d_time", "Measured time $\\Delta t$", "#202020", "o", 4, False),
                                       ("d_norm", "Work-normalized $\\Delta(t/\\hat t)$", "#D37228", "D", 3, False)]:
        ax1.scatter([100 * r[k] for r in rows], yy, label=lab, marker=mk, s=34 if hollow else 16, zorder=z, linewidths=1.1,
                    facecolors="none" if hollow else col, edgecolors=col)
    for i, r in enumerate(rows):
        ax1.plot([100 * r["d_time"], 100 * r["d_work_pred"]], [i, i], color="#B0B0B0", lw=.8, zorder=1)
    rms = sm["d_norm"]["rms"]  # not used for the band; the band is the shared-node rerun RMS from Section 5.6
    ax1.axvline(0, color="gray", lw=.8)
    ax1.axvspan(-2.17, 2.17, color="#EDAD5D", alpha=.15, lw=0, label="$\\pm$ same-seed rerun RMS (2.17%)")
    ax1.set_yticks(yy, [label(r) for r in rows], fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Dedicated vs. shared node (%)")
    ax1.set_title("(a) Update time", fontsize=9, loc="left")
    ax1.grid(axis="x", alpha=.18)
    ax1.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(.62, 1.07), ncol=2, columnspacing=1.0, handletextpad=.4)
    for k, lab, mk in [("d_norm_gen", "Generation + reward", "o"), ("d_norm_train", "Training", "D")]:
        ax2.scatter([100 * r[k] for r in rows], yy, marker=mk, s=22, zorder=3, linewidths=1.0,
                    facecolors=[COLORS[r["algo"]] if mk == "D" else "none" for r in rows],
                    edgecolors=[COLORS[r["algo"]] for r in rows], label=lab)
    ax2.axvline(0, color="gray", lw=.8)
    ax2.axvspan(-2.17, 2.17, color="#EDAD5D", alpha=.15, lw=0)
    ax2.set_xlabel("Work-normalized phase time (%)")
    ax2.set_title("(b) By phase", fontsize=9, loc="left")
    ax2.grid(axis="x", alpha=.18)
    leg = ax2.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(.5, 1.07), ncol=2, handletextpad=.3)
    for h in leg.legend_handles:
        h.set_edgecolor("#505050")
        h.set_facecolor("none" if h.get_label() == "Generation + reward" else "#505050")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(a.out, "figures", "ablation_dedicated.pdf"), metadata={"CreationDate": None})
    fig.savefig(os.path.join(a.out, "figures", "ablation_dedicated.png"), dpi=180)
    w, h = fig.get_size_inches()
    plt.close(fig)

    # ---------------- table: summary in the format of tables/retiming_summary.tex
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Quantity (dedicated vs.\ shared node, \%) & Min & Max & Mean & Mean $|\cdot|$ & RMS \\", r"\midrule"]
    for key, name in [("d_tokens", r"Attempted response tokens, $\Delta R_{\mathrm{att}}$"),
                      ("d_time", r"Measured time, $\Delta t$"),
                      ("d_work_pred", r"Work-predicted time, $\Delta\hat t$"),
                      ("d_norm", r"Work-normalized time, $\Delta(t/\hat t)$"),
                      ("d_norm_gen", r"\quad Generation + reward"),
                      ("d_norm_train", r"\quad Training")]:
        z = sm[key]
        lines.append(f"{name} & {signed(100*z['min'],2)} & {signed(100*z['max'],2)} & {signed(100*z['mean'],2)} & {100*z['mean_abs']:.2f} & {100*z['rms']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.out, "tables", "ablation_summary.tex"), "w").write("\n".join(lines) + "\n")

    # ---------------- table: the 12 pairs (8 pt, no math in cells, as the appendix run tables)
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Seconds/update} & \multicolumn{5}{c}{Dedicated vs.\ shared (\%)} & \\ \cmidrule(lr){2-3}\cmidrule(lr){4-8}",
             r"Configuration & Shared & Dedicated & Tokens & Time & Norm. & Gen. & Train & Jobs on node \\", r"\midrule"]
    for r in rows:
        lines.append(f"{label(r)} & {r['t_shared']:.1f} & {r['t_excl']:.1f} & {signed(100*r['d_tokens'])} & {signed(100*r['d_time'])} & "
                     f"{signed(100*r['d_norm'])} & {signed(100*r['d_norm_gen'])} & {signed(100*r['d_norm_train'])} & {r['conc_shared']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.out, "tables", "ablation_pairs.tex"), "w").write("\n".join(lines) + "\n")
    print("figure size (in):", w, h)


if __name__ == "__main__":
    main()
