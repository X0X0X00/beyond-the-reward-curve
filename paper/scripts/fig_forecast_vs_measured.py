#!/usr/bin/env python3
"""Figure forecast_vs_measured (Section 6.2): ex ante forecasts against measured seconds per update.

(a) log-log scatter of forecast against measured seconds per update for the 126 larger-size
    configurations: 63 at 1.7B (forecast frozen at 0.6B before the first 1.7B run; left-half-filled
    markers) and 63 at 4B (forecast fitted on 0.6B+1.7B and fixed before any 4B measurement; full
    markers).  Colour = algorithm, marker = schedule; guides at y = x, 2x, 3x.
(b) signed 4B forecast error 100*(forecast/measured - 1) per workload column (V order), nine
    configurations per column, column mean as a black tick with its value printed under the column.

Data: fig_style.load_scores() (data/q3_scores_1.7b.json and data/q3_scores_4b.json, both hash-checked
against their forecast artifact; pred_sec cross-checked against the artifacts, meas_sec against the
per-run records).  Summary numbers come from sc.attrs['summary'].  Every plotted value is written to
data/fig_values/forecast_vs_measured.csv.  The 4B forecast is labelled "fit on 0.6B+1.7B", never
frozen or pre-registered.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as fs  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter, ScalarFormatter  # noqa: E402

NAME = 'forecast_vs_measured'
LIM = (80, 1600)                      # seconds per update, both axes of (a); holds all 126 points
YLIM_B = (-31, 59)                    # percent, panel (b)
ANNOT, SMALL = 8, 7.5                 # annotation font sizes (pt)
FIG_H = 2.5                           # figure height (in)
PANEL_H = 1.78                        # axes height (in); panel (a) is PANEL_H x PANEL_H (equal aspect)
MS = 5

# ------------------------------------------------------------------ data
sc = fs.load_scores()
summ = sc.attrs['summary']
sc = sc.copy()
sc['err_pct'] = 100 * (sc.ratio - 1)
d17 = sc[sc['size'].eq('1.7b')]
d4 = sc[sc['size'].eq('4b')].copy()
assert len(d17) == 63 and len(d4) == 63
assert sc.meas_sec.between(*LIM).all() and sc.pred_sec.between(*LIM).all(), 'axis limits must hold every point'
assert d4.err_pct.between(*YLIM_B).all()

mape17, mape4 = summ['1.7b']['cost_mape_pred_pct'], summ['4b']['cost_mape_pred_pct']
max17, max4 = summ['1.7b']['max_ape_pred_pct'], summ['4b']['max_ape_pred_pct']
mape4_default = 100 * d4.loc[d4.variant.eq('default'), 'ape'].mean()
r17_lo, r17_hi = d17.ratio.min(), d17.ratio.max()
assert r17_lo > 1, 'every 1.7B configuration is overestimated'
col_mean = d4.groupby('variant')['err_pct'].mean().reindex(fs.V)

# deterministic jitter in (b): algorithm groups, schedule within group
AX_OFF = {a: (i - 1) * 0.24 for i, a in enumerate(fs.A)}
SX_OFF = {s: (i - 1) * 0.08 for i, s in enumerate(fs.S)}
d4['x_pos'] = [fs.V.index(v) + AX_OFF[a] + SX_OFF[s] for v, a, s in zip(d4.variant, d4.algo, d4.scheduler)]
worst = d4.loc[d4.err_pct.idxmax()]
assert np.isclose(worst.err_pct, max4, atol=0.05)

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(fs.FULL_WIDTH, FIG_H))
W = fs.FULL_WIDTH
bottom = 0.38 / FIG_H
ax_a = fig.add_axes([0.52 / W, bottom, PANEL_H / W, PANEL_H / FIG_H])
ax_b = fig.add_axes([(0.52 + PANEL_H + 0.60) / W, bottom, 1 - (0.52 + PANEL_H + 0.60) / W - 0.02, PANEL_H / FIG_H])
TEXTBOX = dict(boxstyle='square,pad=0.12', fc='white', ec='none')
texts = []   # (axes, text) pairs checked against the markers after drawing

# ---- (a) forecast against measured, log-log, equal aspect
ax = ax_a
xs = np.array(LIM, dtype=float)
ax.plot(xs, xs, color=fs.RULE, lw=.9, ls='-', zorder=1)
for k in (2, 3):
    ax.plot(xs, k * xs, color=fs.RULE, lw=.8, ls=(0, (1, 2)), zorder=1)
    ax.text(LIM[1] / k, LIM[1] * 1.03, f'\u00d7{k}', fontsize=SMALL, color=fs.MUTED, ha='center', va='bottom',
            clip_on=False)
for z, d in (('1.7b', d17), ('4b', d4)):
    for a in fs.A:
        for s in fs.S:
            p = d[d.algo.eq(a) & d.scheduler.eq(s)]
            ax.plot(p.meas_sec, p.pred_sec, alpha=.9, zorder=3, **fs.point_kwargs(a, s, z, ms=MS, lw=1.0))
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(*LIM)
ax.set_ylim(*LIM)
ax.set_aspect('equal', adjustable='box')
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(ScalarFormatter())
    axis.set_minor_formatter(NullFormatter())
ax.set_xticks([100, 200, 500, 1000])
ax.set_yticks([100, 200, 500, 1000])
ax.tick_params(labelsize=8)
ax.set_xlabel('Measured seconds per update', fontsize=8.5)
ax.set_ylabel('Forecast seconds per update', fontsize=8.5)
ax.grid(True, which='major', **fs.GRID)

# text blocks double as the size legend: half-filled marker = 1.7B, full = 4B.  Each line is its own
# artist (own white backing, own collision check) so a short line does not reserve a long line's width.
def block(ax, x, y, lines, ha, va, fontsize=ANNOT, leading=1.05, indent_first=0.0):
    pitch = fontsize * leading / 72 / PANEL_H          # axes fraction per line
    out = []
    for i, line in enumerate(lines):
        yy = y - i * pitch if va == 'top' else y + (len(lines) - 1 - i) * pitch
        xx = x + indent_first if i == 0 else x
        out.append(ax.text(xx, yy, line, transform=ax.transAxes, fontsize=fontsize, ha=ha, va=va, color=fs.INK,
                           zorder=2, bbox=TEXTBOX))
    return out


txt17 = ['1.7B forecast,', 'frozen at 0.6B:', f'MAPE {mape17:.1f}%']
txt4 = ['4B forecast,', f'{fs.FORECAST_LABEL["4b"]}:', f'MAPE {mape4:.1f}%,', f'default {mape4_default:.1f}%']
texts += [(ax, t) for t in block(ax, 0.02, 0.995, txt17, 'left', 'top', indent_first=0.055)]
ax.plot([0.03], [0.963], ls='none', marker='o', ms=MS, mec=fs.MUTED, mfc=fs.MUTED, mfcalt='none', fillstyle='left',
        transform=ax.transAxes, clip_on=False, zorder=4)
texts += [(ax, t) for t in block(ax, 0.985, 0.015, txt4, 'right', 'bottom')]
ax.plot([0.60], [0.225], ls='none', marker='o', ms=MS, mec=fs.MUTED, mfc=fs.MUTED, fillstyle='full',
        transform=ax.transAxes, clip_on=False, zorder=4)
ax.text(-0.3, 1.03, '(a)', transform=ax.transAxes, fontsize=9, fontweight='bold', ha='left', va='bottom')

# ---- (b) 4B signed forecast error by workload
ax = ax_b
ax.axhline(0, color=fs.RULE, lw=.9, zorder=1)
for a in fs.A:
    for s in fs.S:
        p = d4[d4.algo.eq(a) & d4.scheduler.eq(s)]
        ax.plot(p.x_pos, p.err_pct, alpha=.9, zorder=3, **fs.point_kwargs(a, s, '4b', ms=MS, lw=1.0))
for i, v in enumerate(fs.V):
    m = col_mean[v]
    ax.plot([i - 0.36, i + 0.36], [m, m], color='black', lw=1.3, zorder=4, solid_capstyle='butt')
    ax.text(i, YLIM_B[0] + 1.5, f'{m:+.1f}', fontsize=SMALL, ha='center', va='bottom', color=fs.INK)
ax.text(-0.66, YLIM_B[0] + 1.5, 'mean', fontsize=SMALL, ha='right', va='bottom', color=fs.MUTED, style='italic',
        clip_on=False)
# brackets: workloads that halve or double the sequences per update relative to the default
yb, leg = 51.0, 1.8
for v, word in (('n4', 'half'), ('n16', 'double'), ('p64', 'half'), ('p256', 'double')):
    i = fs.V.index(v)
    ax.plot([i - 0.38, i - 0.38, i + 0.38, i + 0.38], [yb - leg, yb, yb, yb - leg], color=fs.INK, lw=.7, zorder=2)
    ax.text(i, yb + 1.0, word, fontsize=SMALL, ha='center', va='bottom', color=fs.INK)
ax.text(2.55, yb + 1.0, 'sequences per update:', fontsize=SMALL, ha='right', va='bottom', color=fs.MUTED)
# direct label of the largest error
t = ax.annotate(f'{fs.AN[worst.algo]} {fs.SN[worst.scheduler]} {fs.VN[worst.variant]}, {worst.err_pct:+.0f}%',
                xy=(worst.x_pos, worst.err_pct), xytext=(worst.x_pos - 0.17, worst.err_pct), fontsize=SMALL,
                ha='right', va='center', color=fs.INK)
texts.append((ax, t))
ax.set_xlim(-0.6, len(fs.V) - 0.4)
ax.set_ylim(*YLIM_B)
ax.set_xticks(range(len(fs.V)))
ax.set_xticklabels([fs.VN[v] for v in fs.V], fontsize=8)
ax.set_yticks([-20, 0, 20, 40])
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:+.0f}' if y else '0'))
ax.tick_params(labelsize=8)
ax.set_ylabel('4B forecast error (%)', fontsize=8.5)
ax.set_xlabel('Workload', fontsize=8.5)
ax.grid(True, axis='y', **fs.GRID)
ax.text(-0.105, 1.03, '(b)', transform=ax.transAxes, fontsize=9, fontweight='bold', ha='left', va='bottom')

# ---- shared legend row above both panels
fig.legend(handles=fs.legend_handles(algos=True, scheds=True), loc='upper center', ncol=6, bbox_to_anchor=(0.5, 1.0),
           handletextpad=0.3, columnspacing=1.4, borderaxespad=0)

# ---- collision check: no marker may sit under a text box (markers stay fully visible)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
r_px = (MS / 2 + 1.0) * fig.dpi / 72
hits = []
for ax, t in texts:
    bb = t.get_window_extent(renderer)
    frames = [(d17, 'meas_sec', 'pred_sec'), (d4, 'meas_sec', 'pred_sec')] if ax is ax_a else [(d4, 'x_pos', 'err_pct')]
    for dd, xc, yc in frames:
        pts = ax.transData.transform(np.c_[dd[xc].to_numpy(), dd[yc].to_numpy()])
        inside = (pts[:, 0] > bb.x0 - r_px) & (pts[:, 0] < bb.x1 + r_px) & (pts[:, 1] > bb.y0 - r_px) & (pts[:, 1] < bb.y1 + r_px)
        for _, row in dd[inside].iterrows():
            hits.append((t.get_text().split('\n')[0], row['size'], row.algo, row.scheduler, row.variant, row[xc], row[yc]))
for h in hits:
    print('TEXT/MARKER OVERLAP:', h)
assert not hits, 'text boxes cover data markers'

plt.rcParams['savefig.pad_inches'] = 0.03     # this figure only: less white margin, so it renders larger
fs.save(fig, NAME)

# ------------------------------------------------------------------ values
rows = []
for idx, r in sc.iterrows():
    rows.append(dict(panel='a' if r['size'] == '1.7b' else 'a,b', series='configuration', size=r['size'], algo=r.algo,
                     scheduler=r.scheduler, variant=r.variant, n_runs=int(r.n_runs), meas_sec=r.meas_sec,
                     pred_sec=r.pred_sec, ratio=r.ratio, err_pct=r.err_pct,
                     x_pos=d4.loc[idx, 'x_pos'] if r['size'] == '4b' else np.nan,
                     forecast=fs.FORECAST_LABEL[r['size']]))
for v in fs.V:
    rows.append(dict(panel='b', series='column_mean', size='4b', variant=v, n_runs=9, err_pct=col_mean[v],
                     forecast=fs.FORECAST_LABEL['4b']))
for z, (mape, mx) in (('1.7b', (mape17, max17)), ('4b', (mape4, max4))):
    rows.append(dict(panel='a', series='summary', size=z, stat='cost_mape_pred_pct', value=mape, forecast=fs.FORECAST_LABEL[z]))
    rows.append(dict(panel='a', series='summary', size=z, stat='max_ape_pred_pct', value=mx, forecast=fs.FORECAST_LABEL[z]))
rows.append(dict(panel='a', series='summary', size='4b', stat='mape_default_pct', value=mape4_default, forecast=fs.FORECAST_LABEL['4b']))
rows.append(dict(panel='a', series='summary', size='1.7b', stat='ratio_min', value=r17_lo, forecast=fs.FORECAST_LABEL['1.7b']))
rows.append(dict(panel='a', series='summary', size='1.7b', stat='ratio_max', value=r17_hi, forecast=fs.FORECAST_LABEL['1.7b']))
rows.append(dict(panel='b', series='direct_label', size='4b', algo=worst.algo, scheduler=worst.scheduler, variant=worst.variant,
                 n_runs=int(worst.n_runs), meas_sec=worst.meas_sec, pred_sec=worst.pred_sec, ratio=worst.ratio,
                 err_pct=worst.err_pct, x_pos=worst.x_pos, forecast=fs.FORECAST_LABEL['4b']))
cols = ['panel', 'series', 'size', 'algo', 'scheduler', 'variant', 'n_runs', 'meas_sec', 'pred_sec', 'ratio', 'err_pct',
        'x_pos', 'stat', 'value', 'forecast']
out = fs.DATA / 'fig_values'
out.mkdir(exist_ok=True)
pd.DataFrame(rows).reindex(columns=cols).to_csv(out / f'{NAME}.csv', index=False, float_format='%.6g')

print(f'1.7B: MAPE {mape17:.1f}%, max {max17:.1f}%, ratio {r17_lo:.3f}-{r17_hi:.3f}')
print(f'4B: MAPE {mape4:.1f}% (default {mape4_default:.1f}%), max {max4:.1f}% ({worst.algo} {worst.scheduler} {worst.variant})')
print('4B column means:', ', '.join(f'{fs.VN[v]} {col_mean[v]:+.1f}' for v in fs.V))
