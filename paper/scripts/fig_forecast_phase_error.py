#!/usr/bin/env python3
"""figures/forecast_phase_error: per-phase forecast error of the 1.7B and 4B forecasts.

Two panels with identical log-log axes (x 0.5-5, y 0.6-3; the y range is the data range, so
the flat 4B cloud keeps its vertical resolution). Each point is one of the 63 configurations
of a size: x = forecast / measured generation + reward time, y = forecast / measured training
time (first-50 window, seed means). Colour = algorithm, marker = schedule, marker fill = size
(left half 1.7B, full 4B, as in the other figures). A black 'x' marks the geometric mean of
the 63 ratios in each phase. The x>1, y<1 quadrant
of the 4B panel is shaded: generation overestimated and training underestimated offset in
the total update time, which is why the 12% headline MAPE hides a 1.37x / 0.90x phase split.

Data: fig_style.load_scores() (data/q3_scores_1.7b.json and data/q3_scores_4b.json, per_config
gen_s_pred / gen_s_meas / train_s_pred / train_s_meas). The forecast phases are cross-checked
against the hash-verified forecast artifacts (fig_style.load_forecasts(); for 1.7B also against
data/frozen_forecasts_17b.csv). Every plotted number is written to
data/fig_values/forecast_phase_error.csv.

Run:  cd <draft> && python -I -B scripts/fig_forecast_phase_error.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as fs  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

NAME = 'forecast_phase_error'
XLIM, YLIM = (0.5, 5.0), (0.6, 3.0)
XTICKS, YTICKS = [0.5, 1, 2, 5], [0.6, 1, 2, 3]
MS, MEW = 5, .9
FIG_H = 3.0
TITLES = {'1.7b': '1.7B forecast (frozen at 0.6B)',
          '4b': '4B forecast (fit on 0.6B+1.7B)'}     # 4B: never 'frozen' or 'pre-registered'
SHADE = '#E6E6E6'
CROSS = '#8C8C8C'


def phase_ratios():
    """63 rows per size with the forecast / measured ratio of each phase, plus a cross-check of the
    forecast phases against the forecast artifacts."""
    sc = fs.load_scores()
    fc = fs.load_forecasts().set_index(['size', 'algo', 'scheduler', 'variant'])
    idx = sc.set_index(['size', 'algo', 'scheduler', 'variant']).index
    for k in ('gen', 'train'):
        assert np.allclose(sc[f'pred_{k}'], fc.loc[idx, f'pred_{k}'], rtol=1e-6, atol=5e-3), k
    f17 = pd.read_csv(fs.DATA / 'frozen_forecasts_17b.csv').set_index(['algo', 'scheduler', 'variant'])
    s17 = sc[sc['size'].eq('1.7b')]
    i17 = s17.set_index(['algo', 'scheduler', 'variant']).index
    assert np.allclose(s17.pred_gen, f17.loc[i17, 'gen_s'], rtol=1e-6)
    assert np.allclose(s17.pred_train, f17.loc[i17, 'train_s'], rtol=1e-6)
    out = sc[['size', 'algo', 'scheduler', 'variant', 'n_runs', 'pred_gen', 'meas_gen', 'pred_train', 'meas_train']].copy()
    out['gen_ratio'] = out.pred_gen / out.meas_gen
    out['train_ratio'] = out.pred_train / out.meas_train
    assert out[['gen_ratio', 'train_ratio']].notna().all().all()
    assert out.gen_ratio.between(*XLIM).all() and out.train_ratio.between(*YLIM).all(), 'a point lies outside the axes'
    for z in fs.LARGER:
        assert out['size'].eq(z).sum() == 63
    out['label'] = [fs.label(a, s, v) for a, s, v in zip(out.algo, out.scheduler, out.variant)]
    return out


def gmean(x):
    return float(np.exp(np.log(np.asarray(x, dtype=float)).mean()))


def style_axes(ax):
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    for axis, ticks in ((ax.xaxis, XTICKS), (ax.yaxis, YTICKS)):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_minor_locator(NullLocator())
        axis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([f'{t:g}' for t in XTICKS])
    ax.set_yticklabels([f'{t:g}' for t in YTICKS])
    ax.grid(True, which='major', **fs.GRID)
    ax.axhline(1, color=CROSS, lw=.8, ls='-', zorder=1)
    ax.axvline(1, color=CROSS, lw=.8, ls='-', zorder=1)
    ax.tick_params(length=2.5, pad=2)


def main():
    pts = phase_ratios()
    gm = {z: (gmean(pts.loc[pts['size'].eq(z), 'gen_ratio']), gmean(pts.loc[pts['size'].eq(z), 'train_ratio']))
          for z in fs.LARGER}
    # The geometric means quoted in Section 6.2 and Appendix D.7 (two decimals).
    assert (round(gm['1.7b'][0], 2), round(gm['1.7b'][1], 2)) == (3.07, 1.80), gm
    assert (round(gm['4b'][0], 2), round(gm['4b'][1], 2)) == (1.37, 0.90), gm

    fig, axes = plt.subplots(1, 2, figsize=(fs.FULL_WIDTH, FIG_H))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.15, top=0.875, wspace=0.2)
    log_frac = lambda v: (np.log10(v) - np.log10(XLIM[0])) / (np.log10(XLIM[1]) - np.log10(XLIM[0]))  # noqa: E731
    texts = []                                   # (axes, text) pairs checked against the markers

    for ax, z in zip(axes, fs.LARGER):
        style_axes(ax)
        d = pts[pts['size'].eq(z)]
        if z == '4b':
            # Generation over, training under: the offsetting quadrant. The note sits in its empty right
            # part (no 4B point has a generation ratio above 1.53).
            ax.axhspan(YLIM[0], 1.0, xmin=log_frac(1.0), xmax=1.0, color=SHADE, lw=0, zorder=0)
            texts.append((ax, ax.text(4.85, 0.62, 'generation over,\ntraining under:\nerrors offset\nin the total',
                                      ha='right', va='bottom', fontsize=8, color=fs.INK, linespacing=1.15, zorder=2)))
        for a in fs.A:
            for s in fs.S:
                q = d[d.algo.eq(a) & d.scheduler.eq(s)]
                ax.plot(q.gen_ratio, q.train_ratio, alpha=.85, zorder=3, **fs.point_kwargs(a, s, size=z, ms=MS, lw=MEW))
        gx, gy = gm[z]
        ax.plot([gx], [gy], ls='none', marker='x', ms=7, mew=1.6, color='black', zorder=5)
        if z == '1.7b':
            # The band below the cloud (training ratio < 1.3) is empty: the GM label at the lower right,
            # the range note at the lower left.
            texts.append((ax, ax.annotate(f'GM {gx:.2f}, {gy:.2f}', xy=(gx, gy), xytext=(4.85, 0.95), ha='right',
                                          va='center', fontsize=8, color=fs.INK, zorder=6,
                                          arrowprops=dict(arrowstyle='-', color='black', lw=.7, shrinkA=1, shrinkB=5))))
            lo_g, hi_g = d.gen_ratio.min(), d.gen_ratio.max()
            lo_t, hi_t = d.train_ratio.min(), d.train_ratio.max()
            texts.append((ax, ax.text(0.53, 0.62, f'all 63 over in both phases\ngeneration {lo_g:.1f}–{hi_g:.1f}×, '
                                                  f'training {lo_t:.1f}–{hi_t:.1f}×',
                                      ha='left', va='bottom', fontsize=8, color=fs.INK, linespacing=1.15, zorder=2)))
        else:
            # Label above the cloud (no 4B point has a training ratio above 1.12); the connector comes
            # down steeply from the upper left, the one direction that is free of neighbouring points.
            texts.append((ax, ax.text(1.25, 1.45, f'GM {gx:.2f}, {gy:.2f}', ha='center', va='bottom', fontsize=8,
                                      color=fs.INK, zorder=6)))
            ax.annotate('', xy=(gx, gy), xytext=(1.25, 1.42), zorder=4,
                        arrowprops=dict(arrowstyle='-', color='black', lw=.7, shrinkA=0, shrinkB=5))
        ax.set_title(TITLES[z], fontsize=9, pad=3)
    # One x label for both panels: per-panel copies are wider than a panel and would overhang the figure.
    fig.text((0.085 + 0.985) / 2, 0.02, 'Forecast / measured generation + reward time (×)', ha='center', va='bottom')
    axes[0].set_ylabel('Forecast / measured training time (×)', labelpad=3)

    # Grouped legend row (group names say what colour, marker and fill encode). The black cross is
    # explained by the 'GM ...' label beside it in each panel and by the caption; a fourth legend
    # group would make the row wider than the line width.
    fig.canvas.draw()
    groups = [('Algorithm', [(fs.algo_marker_kwargs(a), fs.AN[a]) for a in fs.A]),
              ('Schedule', [(fs.sched_marker_kwargs(sch), fs.SN[sch]) for sch in fs.S]),
              ('Size', [(fs.size_marker_kwargs(z), fs.ZN[z]) for z in fs.LARGER])]
    fs.legend_row(fig, .965, groups, fontsize=7.5)

    # Collision check: no text (its bounding box, without the connector) may cover a marker.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    r_px = (MS / 2 + MEW) * fig.dpi / 72
    hits = []
    for ax, z in zip(axes, fs.LARGER):
        d = pts[pts['size'].eq(z)]
        xy = ax.transData.transform(np.c_[d.gen_ratio.to_numpy(), d.train_ratio.to_numpy()])
        for ax_t, t in texts:
            if ax_t is not ax:
                continue
            bb = matplotlib.text.Text.get_window_extent(t, renderer)
            inside = (xy[:, 0] > bb.x0 - r_px) & (xy[:, 0] < bb.x1 + r_px) & (xy[:, 1] > bb.y0 - r_px) & (xy[:, 1] < bb.y1 + r_px)
            hits += [(z, t.get_text().split('\n')[0], *row) for row in d[inside][['algo', 'scheduler', 'variant']].to_numpy()]
    assert not hits, f'text covers markers: {hits}'
    fs.save(fig, NAME)

    # Every plotted number with its labels.
    rows = pts.assign(series='configuration', panel=pts['size'].map(TITLES))
    rows = rows[['size', 'panel', 'series', 'algo', 'scheduler', 'variant', 'label', 'n_runs',
                 'pred_gen', 'meas_gen', 'gen_ratio', 'pred_train', 'meas_train', 'train_ratio']]
    extra = []
    for z in fs.LARGER:
        d = pts[pts['size'].eq(z)]
        extra.append(dict(size=z, panel=TITLES[z], series='geometric_mean', algo='all', scheduler='all', variant='all',
                          label=f'GM {gm[z][0]:.2f}, {gm[z][1]:.2f}', n_runs=int(d.n_runs.sum()),
                          gen_ratio=gm[z][0], train_ratio=gm[z][1]))
        extra.append(dict(size=z, panel=TITLES[z], series='range_min', algo='all', scheduler='all', variant='all',
                          label='min over 63 configurations', n_runs=int(d.n_runs.sum()),
                          gen_ratio=d.gen_ratio.min(), train_ratio=d.train_ratio.min()))
        extra.append(dict(size=z, panel=TITLES[z], series='range_max', algo='all', scheduler='all', variant='all',
                          label='max over 63 configurations', n_runs=int(d.n_runs.sum()),
                          gen_ratio=d.gen_ratio.max(), train_ratio=d.train_ratio.max()))
        for series, mask in (('n_gen_over', d.gen_ratio > 1), ('n_train_under', d.train_ratio < 1),
                             ('n_gen_over_and_train_under', (d.gen_ratio > 1) & (d.train_ratio < 1))):
            extra.append(dict(size=z, panel=TITLES[z], series=series, algo='all', scheduler='all', variant='all',
                              label=f'{series} of 63 configurations (shaded quadrant of the 4B panel)',
                              n_runs=int(d.n_runs.sum()), count=int(mask.sum())))
    rows = pd.concat([rows, pd.DataFrame(extra)], ignore_index=True)
    out = fs.DATA / 'fig_values'
    out.mkdir(exist_ok=True)
    rows.to_csv(out / f'{NAME}.csv', index=False, float_format='%.6g')
    for z in fs.LARGER:
        d = pts[pts['size'].eq(z)]
        print(f'{z}: GM gen {gm[z][0]:.3f}, train {gm[z][1]:.3f}; gen {d.gen_ratio.min():.2f}-{d.gen_ratio.max():.2f}, '
              f'train {d.train_ratio.min():.2f}-{d.train_ratio.max():.2f}; '
              f'gen>1 & train<1: {int(((d.gen_ratio > 1) & (d.train_ratio < 1)).sum())}/63')


if __name__ == '__main__':
    main()
