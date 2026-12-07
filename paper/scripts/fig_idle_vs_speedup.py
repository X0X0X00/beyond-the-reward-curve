#!/usr/bin/env python3
"""Figure idle_vs_speedup (Section 6.1): request-idle change versus matched speedup across sizes.

(a) Default workload: for each of the six scheduler ports (GRPO/PPO/DAPO x Tail/Sorted) and each size,
    the seed-matched request-idle change versus the Sync baseline (percentage points) against the
    seed-matched speedup t_Sync/t_schedule, with the three-seed SD of the speedup; a grey line joins the
    0.6B -> 1.7B -> 4B points of one port (marker fill = size).
(b) All workloads: the 42 matched speedups per size (Tail and Sorted x 7 workloads x 3 algorithms) as a
    strip per size (0.6B on top, 4B at the bottom, the reading order of the caption) with the min-max span
    and the count of speedups >= 1 written in full on every row.

Every plotted value comes from fig_style.matched_speedups(fig_style.config_table()), i.e. from data/ only
(0.6B: the reviewed snapshot, equal to data/scheduler_speedups.csv; 1.7B/4B: the hash-gated per-run records
in data/live_progress.json with the arithmetic of scripts/size_tables.py). The numbers are also written to
data/fig_values/idle_vs_speedup.csv. Run from the draft root:

    python -I -B scripts/fig_idle_vs_speedup.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import matplotlib.pyplot as plt         # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
import fig_style as fs                  # noqa: E402

NAME = 'idle_vs_speedup'
PORTS = [(a, s) for a in fs.A for s in ('tail', 'sorted')]
XLIM_A, YLIM_A = (-25, 0), (0.72, 1.22)      # (a): idle change in pp; speedup (top holds the largest SD bar)
XLIM_B = (0.65, 1.15)                        # (b): speedup
ROW = {'0.6b': 2, '1.7b': 1, '4b': 0}        # (b): 0.6B on top, 4B at the bottom
JITTER = 0.13
SPEEDUP_LABEL = r'Matched speedup $t_{\mathrm{Sync}}/t_{\mathrm{schedule}}$'


def port_name(a, s):
    return f'{fs.AN[a]} {fs.SN[s]}'


def panel_a(ax, d, values):
    """Default workload: idle change versus speedup, 18 points, SD bars, size polylines."""
    ax.axhspan(YLIM_A[0], 1.0, color='grey', alpha=.08, lw=0, zorder=0)
    ax.axhline(1.0, zorder=1, **fs.REF_LINE)
    ax.text(XLIM_A[1] - 0.4, 1.003, 'Sync', ha='right', va='bottom', fontsize=8, color=fs.MUTED)
    ax.text(XLIM_A[0] + 0.5, YLIM_A[0] + 0.012, 'slower than Sync despite less idle',
            ha='left', va='bottom', fontsize=7.5, color=fs.MUTED, style='italic')
    for a, s in PORTS:
        p = d[d.algo.eq(a) & d.scheduler.eq(s)].set_index('size').loc[fs.SIZES]
        ax.plot(p.idle_delta_pp, p.speedup, color=fs.RULE, lw=.7, zorder=1)
        for z, r in p.iterrows():
            ax.errorbar(r.idle_delta_pp, r.speedup, yerr=r.speedup_sd, ls='none', color=fs.COLORS[a],
                        lw=.7, capsize=0, zorder=2)
            ax.plot(r.idle_delta_pp, r.speedup, zorder=3, **fs.point_kwargs(a, s, z, ms=6.5))
            values.append(dict(panel='a', series=port_name(a, s), size=fs.ZN[z], algo=fs.AN[a], scheduler=fs.SN[s],
                               variant='default', x=r.idle_delta_pp, y=r.speedup, yerr=r.speedup_sd,
                               n_runs=int(r.n_runs), note='x = request-idle change vs Sync (pp); y = speedup; yerr = 3-seed SD'))
    # Direct labels: the only port never slower than Sync, and the lowest-idle, slowest port.
    r = d[d.algo.eq('ppo') & d.scheduler.eq('tail') & d['size'].eq('1.7b')].iloc[0]
    ax.text(r.idle_delta_pp + 1.0, r.speedup + 0.012, 'PPO Tail', ha='left', va='center', fontsize=7.5, color=fs.INK)
    r = d[d.algo.eq('grpo') & d.scheduler.eq('sorted') & d['size'].eq('4b')].iloc[0]
    ax.annotate('GRPO Sorted', xy=(r.idle_delta_pp, r.speedup), xytext=(-19.3, 0.888),
                ha='left', va='center', fontsize=7.5, color=fs.INK,
                arrowprops=dict(arrowstyle='-', color=fs.RULE, lw=.6, shrinkA=1, shrinkB=4))
    ax.set_xlim(*XLIM_A)
    ax.set_ylim(*YLIM_A)
    ax.set_xticks([-25, -20, -15, -10, -5, 0])
    ax.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2])
    ax.set_xlabel('Request-idle change vs Sync (percentage points)')
    ax.set_ylabel(SPEEDUP_LABEL)
    ax.grid(axis='y', **fs.GRID)
    ax.set_axisbelow(True)


def panel_b(ax, ms, values):
    """All workloads: 42 matched speedups per size as a jittered strip, min-max bracket and count >= 1."""
    rng = np.random.default_rng(0)
    ax.axvline(1.0, zorder=1, **fs.REF_LINE)
    for z in fs.SIZES:
        sub = ms[ms['size'].eq(z)].reset_index(drop=True)
        assert len(sub) == 42
        jit = rng.uniform(-JITTER, JITTER, len(sub))
        for (_, r), j in zip(sub.iterrows(), jit):
            ax.plot(r.speedup, ROW[z] + j, zorder=3, alpha=.85, **fs.point_kwargs(r.algo, r.scheduler, z, ms=4.5, lw=.9))
            values.append(dict(panel='b', series=f'{fs.ZN[z]} all workloads', size=fs.ZN[z], algo=fs.AN[r.algo],
                               scheduler=fs.SN[r.scheduler], variant=fs.VN[r.variant], x=r.speedup, y=ROW[z] + j,
                               yerr=np.nan, n_runs=int(r.n_runs), note='x = matched speedup; y = row + jitter (seed 0)'))
        lo, hi, n_ge = sub.speedup.min(), sub.speedup.max(), int((sub.speedup >= 1).sum())
        yb = ROW[z] - 0.32
        ax.plot([lo, hi], [yb, yb], color=fs.RULE, lw=.7, zorder=2)
        for x in (lo, hi):
            ax.plot([x, x], [yb - 0.05, yb + 0.05], color=fs.RULE, lw=.7, zorder=2)
        txt = f'{lo:.2f}–{hi:.2f}, {n_ge} of {len(sub)} ≥ 1'
        ax.text(XLIM_B[1], ROW[z] + 0.33, txt, ha='right', va='center', fontsize=7.5, color=fs.MUTED, zorder=4,
                bbox=dict(facecolor='white', edgecolor='none', pad=1.2))
        values.append(dict(panel='b', series=f'{fs.ZN[z]} summary', size=fs.ZN[z], algo='', scheduler='', variant='',
                           x=lo, y=hi, yerr=np.nan, n_runs=n_ge, note='x = min speedup; y = max speedup; n_runs = count >= 1 of 42'))
    ax.set_xlim(*XLIM_B)
    ax.set_ylim(-0.55, 2.55)
    ax.set_yticks([ROW[z] for z in fs.SIZES])
    ax.set_yticklabels([fs.ZN[z] for z in fs.SIZES])
    ax.set_xticks([0.7, 0.8, 0.9, 1.0, 1.1])
    ax.set_xlabel(SPEEDUP_LABEL)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', **fs.GRID)
    ax.set_axisbelow(True)


def main():
    cfg = fs.config_table()
    ms = fs.matched_speedups(cfg)
    ms = ms.assign(size=ms['size'].astype(str), algo=ms['algo'].astype(str), scheduler=ms['scheduler'].astype(str),
                   variant=ms['variant'].astype(str))
    d = ms[ms.variant.eq('default')]
    assert len(d) == 18 and d.n_runs.eq(3).all() and d.speedup_sd.notna().all()
    values = []

    fig = plt.figure(figsize=(fs.FULL_WIDTH, 2.3))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1], wspace=0.26, left=0.075, right=0.985, top=0.87, bottom=0.21)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    panel_a(ax_a, d, values)
    panel_b(ax_b, ms, values)
    for ax, t in ((ax_a, '(a) Default workload (3 seeds per point)'), (ax_b, '(b) All workloads (42 speedups per size)')):
        ax.text(0, 1.03, t, transform=ax.transAxes, ha='left', va='bottom', fontsize=8.5, color=fs.INK)

    # Grouped legend row: the group names say what colour, marker and fill encode, so the grey glyphs of
    # the schedule group are never read as size glyphs (and vice versa).
    fig.canvas.draw()
    groups = [('Algorithm', [(fs.algo_marker_kwargs(a), fs.AN[a]) for a in fs.A]),
              ('Schedule', [(fs.sched_marker_kwargs(sch), fs.SN[sch]) for sch in ('tail', 'sorted')]),
              ('Size', [(fs.size_marker_kwargs(z), fs.ZN[z]) for z in fs.SIZES])]
    fs.legend_row(fig, .975, groups, fontsize=7.5)

    out = fs.DATA / 'fig_values'
    out.mkdir(exist_ok=True)
    pd.DataFrame(values).to_csv(out / f'{NAME}.csv', index=False, float_format='%.6g')
    fs.save(fig, NAME)

    # Console summary of the numbers that the text quotes.
    print(f'default cells slower than Sync: {(d.speedup < 1).sum()} of {len(d)}; idle change '
          f'{d.idle_delta_pp.min():.1f} to {d.idle_delta_pp.max():.1f} pp')
    for z in fs.SIZES:
        x = ms.loc[ms['size'].eq(z), 'speedup']
        print(f'{fs.ZN[z]}: {x.min():.2f}-{x.max():.2f}, {(x >= 1).sum()} of {len(x)} >= 1')


if __name__ == '__main__':
    main()
