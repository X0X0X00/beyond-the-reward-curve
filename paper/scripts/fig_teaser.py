#!/usr/bin/env python3
"""Figure 1 (teaser): one strip that shows the paper.

(a) Seconds per update for synchronous GRPO / PPO / DAPO at 0.6B, 1.7B and 4B (default workload,
    3-seed means with SD bars): the algorithm sets the cost and the order holds at every size; the
    bracket notes that from 0.6B to 1.7B a 2.89x larger model costs a median 1.23x per update over
    the 63 configurations.
(b) Seconds per update versus request idle for the 18 Sync and Sorted algorithm-size cells of the
    default workload, with an arrow from each Sync point to its Sorted point: the schedule with the
    lowest request idle is not the fastest. (Tail is left out here; Figure idle_vs_speedup has it.)
(c) Forecast versus measured seconds per update for the nine default configurations at 1.7B
    (forecast frozen at 0.6B only) and 4B (forecast fit on 0.6B+1.7B, fixed before any 4B measurement).

Reads only data/ through fig_style (hash-verified 0.6B snapshot, live 1.7B/4B records, forecast
artifacts, q3 scores). Writes figures/teaser.pdf, figures/teaser.png and data/fig_values/teaser.csv.
The figure is 6.5 in wide (printed at scale 1), so the nominal sizes below are printed sizes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as fs  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

NAME = 'teaser'
TXT = 7.0          # annotation text (minimum size in any figure)
TITLE = 8.5
TICK = 7.5
MS = 5             # marker size in (b) and (c)
MEW = 1.0

# ------------------------------------------------------------------ data
runs = fs.load_runs()
cfg = fs.config_table(runs)
sc = fs.load_scores(cfg)
params = fs.load_params()

d = cfg[cfg.variant.eq('default')].copy()
for k in ('size', 'algo', 'scheduler'):
    d[k] = d[k].astype(str)
assert len(d) == 27 and d.n_runs.eq(3).all()
D = d.set_index(['size', 'algo', 'scheduler'])

# Parameter ratio 1.7B/0.6B (frozen 1.7B artifact dims) and the median update-time ratio over the 63 configurations.
param_ratio = params['1.7b'] / params['0.6b']
t06 = cfg[cfg['size'].eq('0.6b')].set_index(['algo', 'scheduler', 'variant']).sec_per_step
t17 = cfg[cfg['size'].eq('1.7b')].set_index(['algo', 'scheduler', 'variant']).sec_per_step
time_ratio = t17 / t06.loc[t17.index]
assert len(time_ratio) == 63
median_ratio = float(time_ratio.median())

s = sc[sc.variant.eq('default')].copy()
s['size'] = s['size'].astype(str)
assert len(s) == 18
r17 = s[s['size'].eq('1.7b')].ratio
r4 = s[s['size'].eq('4b')].ratio
lo17, hi17 = float(r17.min()), float(r17.max())
max_ape4 = float((r4 - 1).abs().max())
mape4 = float((r4 - 1).abs().mean())

# ------------------------------------------------------------------ figure
H_IN = 2.0
W_IN = fs.FULL_WIDTH
fig = plt.figure(figsize=(W_IN, H_IN))
# Explicit axes boxes (figure fractions). Widths 1.62 / 1.70 / 1.70 in; the 0.45 in gaps hold the
# y-axis label and tick labels of the next panel; the left margin holds those of panel (a), and the
# 0.14 in right margin holds the half of the last x tick label of (c) that overhangs its axes, so the
# tight bounding box stays within the 6.5 in line width (fs.save checks this).
bot, top = .20, .845
gap = .45 / W_IN
wa, wb = 1.62 / W_IN, 1.70 / W_IN
la = .44 / W_IN
lb = la + wa + gap
lc = lb + wb + gap
rc = (W_IN - .14) / W_IN
axa = fig.add_axes([la, bot, wa, top - bot])
axb = fig.add_axes([lb, bot, wb, top - bot])
axc = fig.add_axes([lc, bot, rc - lc, top - bot])
for ax in (axa, axb, axc):
    ax.grid(**fs.GRID)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=TICK, length=2.5, pad=1.5)

rows = []   # every plotted value -> data/fig_values/teaser.csv

# (a) Sync update time per size ------------------------------------------------------------
xs = np.arange(3)
end_y = {}
for a in fs.A:
    y = np.array([D.loc[(z, a, 'sync'), 'sec_per_step'] for z in fs.SIZES])
    e = np.array([D.loc[(z, a, 'sync'), 'sec_per_step_sd'] for z in fs.SIZES])
    axa.errorbar(xs, y, yerr=e, color=fs.COLORS[a], marker='o', ms=3.6, lw=1.4, capsize=2, capthick=.8,
                 elinewidth=.8, zorder=3)
    end_y[a] = y[-1]
    for z, yy, ee in zip(fs.SIZES, y, e):
        rows.append(dict(panel='a', series=f'{fs.AN[a]} Sync', size=z, algo=a, scheduler='sync', variant='default',
                         x_name='size', x=z, y_name='sec_per_step', y=yy, y_sd=ee))
# Direct labels at the 4B end; PPO and DAPO are 12 s apart, so they are stacked around their points.
lab_y = {'grpo': end_y['grpo'], 'ppo': end_y['ppo'] - 20, 'dapo': end_y['dapo'] + 20}
for a in fs.A:
    axa.text(2.12, lab_y[a], f'{fs.AN[a]} {end_y[a]:.0f}', color=fs.COLORS[a], fontsize=TXT, va='center',
             ha='left', fontweight='bold')
axa.set_xlim(-.3, 3.15)
axa.set_ylim(0, 460)
axa.set_xticks(xs)
axa.set_xticklabels([fs.ZN[z] for z in fs.SIZES])
axa.set_yticks([0, 100, 200, 300, 400])
axa.set_ylabel('Seconds per update', fontsize=TICK, labelpad=2)
axa.set_xlabel('Model size', fontsize=TICK, labelpad=1.5)
axa.text(2, 10, 'two GPUs', fontsize=TXT, color=fs.MUTED, ha='center', va='bottom')
# Bracket 0.6B -> 1.7B in the empty lower band of the axes, with the size/cost ratios read top-down.
# The ratios are over the 63 configurations (Section 6.1), not over the three Sync lines drawn here.
by = 16
axa.plot([0, 0, 1, 1], [by + 10, by, by, by + 10], color=fs.INK, lw=.7, solid_capstyle='butt', clip_on=False)
axa.text(-.03, by + 92, f'×{param_ratio:.2f} parameters,', fontsize=TXT, ha='left', va='bottom', color=fs.INK)
axa.text(-.03, by + 60, f'median ×{median_ratio:.2f} update time', fontsize=TXT, ha='left', va='bottom',
         color=fs.INK)
axa.text(-.03, by + 28, '(63 configurations)', fontsize=TXT, ha='left', va='bottom', color=fs.MUTED)
axa.set_title('(a) Algorithm sets the cost', fontsize=TITLE, loc='left', pad=2.5)
rows.append(dict(panel='a', series='annotation', size='1.7b/0.6b', x_name='N_total ratio', x=param_ratio,
                 y_name='median sec_per_step ratio over 63 configurations', y=median_ratio))

# (b) Request idle vs update time, Sync and Sorted cells, Sync -> Sorted arrows -------------------
# Tail is left out of this panel (Figure idle_vs_speedup shows all three schedules): the message is
# that the schedule with the lowest request idle (Sorted) is slower than Sync for GRPO and PPO.
for z in fs.SIZES:
    for a in fs.A:
        for sch in ('sync', 'sorted'):
            r = D.loc[(z, a, sch)]
            axb.plot(100 * r.req_idle, r.sec_per_step, **fs.point_kwargs(a, sch, z, ms=MS, lw=MEW), zorder=4)
            rows.append(dict(panel='b', series=f'{fs.AN[a]} {fs.SN[sch]}', size=z, algo=a, scheduler=sch,
                             variant='default', x_name='req_idle_pct', x=100 * r.req_idle, y_name='sec_per_step',
                             y=r.sec_per_step, y_sd=r.sec_per_step_sd))
        p0, p1 = D.loc[(z, a, 'sync')], D.loc[(z, a, 'sorted')]
        axb.annotate('', xy=(100 * p1.req_idle, p1.sec_per_step), xytext=(100 * p0.req_idle, p0.sec_per_step),
                     arrowprops=dict(arrowstyle='-|>', color=fs.MUTED, lw=.8, shrinkA=3.5, shrinkB=3.5,
                                     mutation_scale=6), zorder=2)
b_pts = d[d.scheduler.isin(['sync', 'sorted'])]
assert len(b_pts) == 18
XLIM_B, YLIM_B = (25, 60), (150, 600)        # the top band (above 490 s) holds the three-line note
assert (100 * b_pts.req_idle).between(XLIM_B[0] + 2, XLIM_B[1] - 2).all()
assert b_pts.sec_per_step.between(YLIM_B[0] + 15, YLIM_B[1] - 15).all()
axb.set_xlim(*XLIM_B)
axb.set_ylim(*YLIM_B)
axb.set_xticks([30, 40, 50, 60])
axb.set_yticks([200, 300, 400, 500])
axb.set_xlabel('Request idle (%)', fontsize=TICK, labelpad=1.5)
axb.set_ylabel('Seconds per update', fontsize=TICK, labelpad=2)
note_b = axb.text(25.7, YLIM_B[1] - 4, 'Sorted: lowest idle, yet\nslower than Sync for\nGRPO and PPO', fontsize=TXT,
                  ha='left', va='top', color=fs.INK, linespacing=1.15)
axb.set_title('(b) Lower idle is not faster', fontsize=TITLE, loc='left', pad=2.5)

# (c) Forecast vs measured, default workload, 1.7B and 4B --------------------------------------
XLIM_C, YLIM_C = (150, 800), (150, 900)      # the top 1.7B marker (DAPO Tail, forecast 783 s) needs the head room
ref = dict(fs.REF_LINE)
ref['ls'] = '-'
axc.plot(XLIM_C, XLIM_C, zorder=1, **ref)
for k in (2, 3):
    x1 = min(XLIM_C[1], YLIM_C[1] / k)
    axc.plot([XLIM_C[0], x1], [k * XLIM_C[0], k * x1], color='gray', lw=.7, ls=':', zorder=1)
    axc.text(XLIM_C[0] * 1.03, k * XLIM_C[0] * 1.06, f'×{k}', fontsize=TXT, color=fs.MUTED, ha='left', va='bottom')
for _, r in s.iterrows():
    axc.plot(r.meas_sec, r.pred_sec, **fs.point_kwargs(r.algo, r.scheduler, r['size'], ms=MS, lw=MEW), zorder=4)
    rows.append(dict(panel='c', series=f'{fs.AN[r.algo]} {fs.SN[r.scheduler]}', size=r['size'], algo=r.algo,
                     scheduler=r.scheduler, variant='default', x_name='meas_sec', x=r.meas_sec, y_name='pred_sec',
                     y=r.pred_sec, ratio=r.ratio, forecast=fs.FORECAST_LABEL[r['size']]))
axc.set_xscale('log')
axc.set_yscale('log')
axc.set_xlim(*XLIM_C)
axc.set_ylim(*YLIM_C)
ticks = [150, 200, 300, 400, 600, 800]
for axis in (axc.xaxis, axc.yaxis):
    axis.set_major_locator(plt.FixedLocator(ticks))
    axis.set_major_formatter(plt.FixedFormatter([str(t) for t in ticks]))
    axis.set_minor_locator(plt.NullLocator())
axc.set_xlabel('Measured seconds per update', fontsize=TICK, labelpad=1.5)
axc.set_ylabel('Forecast seconds per update', fontsize=TICK, labelpad=2)
# Labels in the free corners: upper right (above the parity line, right of the 1.7B cloud) and lower right.
texts_c = [
    axc.text(785, 830, f'1.7B forecast\nfrozen at 0.6B:\n×{lo17:.1f}–{hi17:.1f} high', fontsize=TXT, ha='right',
             va='top', color=fs.INK, linespacing=1.15),
    axc.text(785, 155, f'4B: fit on 0.6B+1.7B\nwithin {100 * max_ape4:.0f}% on these nine', fontsize=TXT, ha='right',
             va='bottom', color=fs.INK, linespacing=1.15),
]
axc.set_title('(c) Forecast vs. measured', fontsize=TITLE, loc='left', pad=2.5)

# Grouped legend row above the panels: the group names say what colour, marker and fill encode.
fig.canvas.draw()
groups = [('Algorithm', [(fs.algo_marker_kwargs(a), fs.AN[a]) for a in fs.A]),
          ('Schedule', [(fs.sched_marker_kwargs(sch), fs.SN[sch]) for sch in fs.S]),
          ('Size', [(fs.size_marker_kwargs(z), fs.ZN[z]) for z in fs.SIZES])]
fs.legend_row(fig, .962, groups, fontsize=7.5)

# ------------------------------------------------------------------ layout checks
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
# (c): every marker lies fully inside the axes (no clipped points).
bb = axc.get_window_extent(renderer)
r_px = (MS / 2 + MEW) * fig.dpi / 72
pts = axc.transData.transform(np.c_[s.meas_sec.to_numpy(), s.pred_sec.to_numpy()])
assert (pts[:, 0] - r_px >= bb.x0).all() and (pts[:, 0] + r_px <= bb.x1).all(), 'a marker crosses the x limits of (c)'
assert (pts[:, 1] - r_px >= bb.y0).all() and (pts[:, 1] + r_px <= bb.y1).all(), 'a marker crosses the y limits of (c)'
# (b): likewise for the 18 points.
bb = axb.get_window_extent(renderer)
pts_b = axb.transData.transform(np.c_[100 * b_pts.req_idle.to_numpy(), b_pts.sec_per_step.to_numpy()])
assert (pts_b[:, 0] - r_px >= bb.x0).all() and (pts_b[:, 0] + r_px <= bb.x1).all()
assert (pts_b[:, 1] - r_px >= bb.y0).all() and (pts_b[:, 1] + r_px <= bb.y1).all()
# (c): no text box covers a marker, and the text stays inside the axes.
hits = []
for t in texts_c:
    tb = t.get_window_extent(renderer)
    ab = axc.get_window_extent(renderer)
    assert tb.x0 >= ab.x0 - 1 and tb.x1 <= ab.x1 + 1 and tb.y0 >= ab.y0 - 1 and tb.y1 <= ab.y1 + 1, t.get_text()
    inside = (pts[:, 0] > tb.x0 - r_px) & (pts[:, 0] < tb.x1 + r_px) & (pts[:, 1] > tb.y0 - r_px) & (pts[:, 1] < tb.y1 + r_px)
    hits += [(t.get_text().split('\n')[0], *row) for row in s[inside][['size', 'algo', 'scheduler']].to_numpy()]
assert not hits, f'text covers markers in (c): {hits}'
# (b): the corner note covers no marker (axb.texts also holds the arrow annotations, so the note is named).
tb = note_b.get_window_extent(renderer)
inside = (pts_b[:, 0] > tb.x0 - r_px) & (pts_b[:, 0] < tb.x1 + r_px) & (pts_b[:, 1] > tb.y0 - r_px) & (pts_b[:, 1] < tb.y1 + r_px)
assert not inside.any(), f'the note in (b) covers a marker: {b_pts[inside][["size", "algo", "scheduler"]].to_numpy().tolist()}'
# Titles do not run into the next panel.
for ax, nxt in ((axa, axb), (axb, axc)):
    assert ax.title.get_window_extent(renderer).x1 < nxt.get_window_extent(renderer).x0, ax.title.get_text()

fs.save(fig, NAME)

# ------------------------------------------------------------------ plotted values
out = pd.DataFrame(rows)
out.insert(0, 'figure', NAME)
(fs.DATA / 'fig_values').mkdir(exist_ok=True)
out.to_csv(fs.DATA / 'fig_values' / f'{NAME}.csv', index=False, float_format='%.6g')
print(f'{NAME}: {len(out)} rows; param ratio {param_ratio:.3f}, median time ratio {median_ratio:.3f}; '
      f'1.7B default pred/meas {lo17:.2f}-{hi17:.2f}; 4B default MAPE {100 * mape4:.1f}%, max {100 * max_ape4:.1f}%')
