#!/usr/bin/env python3
"""figures/cross_size_cost: default-workload phase costs at 0.6B, 1.7B and 4B.

Three panels (one per model size) sharing the y axis; in each, nine stacked bars
(GRPO / PPO / DAPO x Sync / Tail / Sorted) of generation + reward, training and other
seconds per update, an error bar on the total (3-seed SD) and, above each Sync bar,
training's share of the update. A note in the 4B panel gives the two Sync totals behind
DAPO overtaking PPO.

Data: fig_style.config_table() rows with variant == 'default' (0.6B = data/core_summary.csv
via measured_06b_configs.csv; 1.7B / 4B = seed means of data/live_progress.json, the Meas.
columns of tables/size_phase.tex and size_cost.tex). Every plotted number is written to
data/fig_values/cross_size_cost.csv.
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
import matplotlib.transforms as mtransforms  # noqa: E402

NAME = 'cross_size_cost'
YMAX = 600                           # the band above the tallest bar (482 s) holds the 4B note
BAR_W = .72
GROUP_GAP = .8                       # extra space between algorithm groups (x units)
XPOS = np.array([i + GROUP_GAP * (i // 3) for i in range(9)])
TITLE = {z: f"{fs.ZN[z]} ({'one GPU' if fs.GPUS[z] == 1 else 'two GPUs'})" for z in fs.SIZES}


def default_rows(cfg):
    """9 (algo, schedule) rows per size in GRPO/PPO/DAPO x Sync/Tail/Sorted order."""
    d = cfg[cfg.variant.eq('default')].copy()
    d['algo'] = pd.Categorical(d['algo'].astype(str), fs.A, ordered=True)
    d['scheduler'] = pd.Categorical(d['scheduler'].astype(str), fs.S, ordered=True)
    d['size'] = d['size'].astype(str)
    d = d.sort_values(['size', 'algo', 'scheduler']).reset_index(drop=True)
    assert len(d) == 27 and d.n_runs.eq(3).all()
    stacked = d.gen_s + d.train_s + d.other_s
    assert np.allclose(stacked, d.sec_per_step, atol=.05), 'phases do not sum to the update time'
    # train_share is the seed mean of per-run shares; the ratio of seed means must agree within 1 pp.
    d['train_share_of_means'] = d.train_s / d.sec_per_step
    assert np.allclose(d.train_share, d.train_share_of_means, atol=.01)
    return d


def main():
    cfg = fs.config_table()
    d = default_rows(cfg)

    fig, axs = plt.subplots(1, 3, figsize=(fs.FULL_WIDTH, 2.4), sharey=True)
    fig.subplots_adjust(left=.078, right=.975, top=.80, bottom=.215, wspace=.07)
    values = []

    for ax, z in zip(axs, fs.SIZES):
        p = d[d['size'].eq(z)].reset_index(drop=True)
        assert list(p.algo.astype(str)) == [a for a in fs.A for _ in fs.S]
        assert list(p.scheduler.astype(str)) == fs.S * 3
        bottom = np.zeros(9)
        for key, lab, col in fs.PHASES:
            h = p[key].to_numpy()
            ax.bar(XPOS, h, bottom=bottom, width=BAR_W, color=col, lw=0, label=lab, zorder=2)
            bottom = bottom + h
        # 2 px white gap between the generation and training segments (the 'other' segment is
        # 2-6 s, thinner than a gap would be, so it sits directly on the training segment).
        ax.hlines(p.gen_s, XPOS - BAR_W / 2, XPOS + BAR_W / 2, color='white', lw=.8, zorder=3)
        tot, sd = p.sec_per_step.to_numpy(), p.sec_per_step_sd.to_numpy()
        ax.errorbar(XPOS, tot, yerr=sd, fmt='none', ecolor=fs.INK, elinewidth=1, capsize=3, capthick=1, zorder=4)
        # training share above each Sync bar
        for i in range(0, 9, 3):
            share = 100 * p.train_share[i]
            ax.text(XPOS[i], tot[i] + sd[i] + 9, f'{share:.0f}%', ha='center', va='bottom', fontsize=7.5,
                    color=fs.INK, zorder=5)
        # tick labels: schedule per bar (the middle 'Tail' label on a second row, because three
        # 7.5 pt labels do not fit side by side under bars 0.2 in apart), algorithm once per group
        ax.set_xticks(XPOS, [fs.SN[s] for _ in fs.A for s in fs.S], fontsize=7.5)
        ax.tick_params(axis='x', length=2, pad=1.5)
        for i, lab in enumerate(ax.get_xticklabels()):
            if i % 3 == 1:
                lab.set_transform(mtransforms.offset_copy(lab.get_transform(), fig, 0, -8.5, units='points'))
        trans = mtransforms.offset_copy(mtransforms.blended_transform_factory(ax.transData, ax.transAxes),
                                        fig, 0, -22, units='points')
        for j, a in enumerate(fs.A):
            # Group names in ink, not in the algorithm colours: the phase palette of the bars also uses a
            # blue and an orange, and two meanings for one hue would mislead.
            ax.text(XPOS[3 * j + 1], 0, fs.AN[a], ha='center', va='top', fontsize=8.5,
                    color=fs.INK, fontweight='bold', transform=trans)
        ax.set_title(TITLE[z], fontsize=9, pad=4)
        ax.set_xlim(XPOS[0] - .72, XPOS[-1] + .55)
        ax.set_ylim(0, YMAX)
        ax.set_yticks(range(0, YMAX + 1, 100))
        ax.grid(axis='y', **fs.GRID)
        ax.set_axisbelow(True)
        ax.spines['left'].set_color(fs.RULE)
        ax.spines['bottom'].set_color(fs.RULE)
        for i in range(9):
            base = dict(size=z, size_label=fs.ZN[z], n_gpus=fs.GPUS[z], algo=str(p.algo[i]),
                        scheduler=str(p.scheduler[i]), variant='default', n_runs=int(p.n_runs[i]))
            for key, lab, _ in fs.PHASES:
                values.append({**base, 'series': key, 'element': f'bar segment: {lab}', 'value': p[key][i]})
            values.append({**base, 'series': 'sec_per_step', 'element': 'bar total (seed mean)', 'value': tot[i]})
            values.append({**base, 'series': 'sec_per_step_sd', 'element': 'error bar (3-seed SD)', 'value': sd[i]})
            if i % 3 == 0:
                values.append({**base, 'series': 'train_share_pct', 'element': 'text above Sync bar (seed mean of per-run share)',
                               'value': 100 * p.train_share[i]})
                values.append({**base, 'series': 'train_share_of_means_pct', 'element': 'not plotted: train_s / sec_per_step of seed means',
                               'value': 100 * p.train_share_of_means[i]})

    axs[0].set_ylabel('Seconds per update')
    axs[0].text(XPOS[0] - .5, YMAX - 12, '%: training share of\nthe Sync update', ha='left', va='top', fontsize=7,
                color=fs.MUTED, linespacing=1.15)
    # Legend (phases) above the left panel, over the title row.
    axs[0].legend(handles=fs.legend_handles(algos=False, scheds=False, phases=True), ncol=3,
                  loc='lower left', bbox_to_anchor=(-.02, 1.12), borderaxespad=0, handlelength=1.1,
                  handleheight=.9, columnspacing=1.4, handletextpad=.5, fontsize=8)

    # 4B: DAPO overtakes PPO (Sync bars at positions 3 and 6).
    ax = axs[2]
    p4 = d[d['size'].eq('4b')].reset_index(drop=True)
    ppo, dapo = p4.loc[3], p4.loc[6]
    assert ppo.algo == 'ppo' and dapo.algo == 'dapo' and ppo.scheduler == 'sync' == dapo.scheduler
    assert dapo.sec_per_step > ppo.sec_per_step, '4B: DAPO Sync should exceed PPO Sync'
    # The two Sync totals, written in the free band above the bars (no arrows: the caption carries the
    # comparison, and the band above 500 s is empty in every panel).
    note = ax.text(XPOS[0] - .6, YMAX - 12, f'Sync: DAPO {dapo.sec_per_step:.1f} s\novertakes PPO {ppo.sec_per_step:.1f} s',
                   ha='left', va='top', fontsize=7.5, color=fs.INK, linespacing=1.15, zorder=6)
    values.append(dict(size='4b', size_label='4B', n_gpus=2, algo='dapo-vs-ppo', scheduler='sync', variant='default',
                       n_runs=3, series='sec_per_step_difference', element='note in the 4B panel (DAPO Sync - PPO Sync)',
                       value=dapo.sec_per_step - ppo.sec_per_step))
    fig.canvas.draw()
    bb = matplotlib.text.Text.get_window_extent(note, fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    cap = 15                                            # error-bar cap height, data units (3 pt)
    tallest = max(t + s_ + cap for t, s_, x in zip(p4.sec_per_step, p4.sec_per_step_sd, XPOS)
                  if x + BAR_W / 2 > bb.x0 and x - BAR_W / 2 < bb.x1)
    assert bb.y0 > tallest, 'the 4B note touches a bar or an error bar'

    # Layout check: no two text objects of a panel (tick labels, group names, share labels, the
    # annotation text, titles) may overlap. Text.get_window_extent excludes annotation arrows.
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in axs:
        texts = [t for t in ax.get_xticklabels() + ax.texts + [ax.title] if t.get_text()]
        boxes = [matplotlib.text.Text.get_window_extent(t, r) for t in texts]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                assert not boxes[i].overlaps(boxes[j]), (texts[i].get_text(), texts[j].get_text())

    fs.save(fig, NAME)
    out = fs.DATA / 'fig_values'
    out.mkdir(exist_ok=True)
    pd.DataFrame(values).to_csv(out / f'{NAME}.csv', index=False, float_format='%.6g')

    # Console summary of what the figure shows.
    s = d[d.scheduler.eq('sync')].pivot(index='algo', columns='size', values='train_share').mul(100).round(0)
    print('Training share of the Sync update (%):\n', s.to_string())
    t = d[d.scheduler.eq('sync')].pivot(index='algo', columns='size', values='sec_per_step').round(1)
    print('Sync seconds per update:\n', t.to_string())


if __name__ == '__main__':
    main()
