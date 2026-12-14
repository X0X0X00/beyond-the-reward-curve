"""Figure figures/idle_upper_bound.pdf and the LaTeX rows of the idle-removal-bound table.

Input: data/idle_bound_runs.json, one record per Sync run with its seed-matched Tail/Sorted pair,
built from the HF dataset ZHEN-04/Scaling-RL (analysis/monitor_20261119_031102_3080412/tables/).
Usage: python -I scripts/fig_idle_bound.py data/idle_bound_runs.json <outdir>
Default cells = seeds s1-s3; per-seed ratios first, then mean and sample SD (as the paper's matched speedups).
Style constants copied from the paper's scripts/fig_style.py (DejaVu Sans 9 pt, no top/right spines, Type 42).
"""
import json, statistics as st, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rows = json.load(open(sys.argv[1]))
outdir = Path(sys.argv[2]); outdir.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
SCHED_COLORS = {'sync': '#607D9F', 'tail': '#DC9B62', 'sorted': '#65A68B'}
INK, MUTED = '#202020', '#6E7781'
SIZES = ['0.6b', '1.7b', '4b']; SIZE_LAB = {'0.6b': '0.6B', '1.7b': '1.7B', '4b': '4B'}
ALGOS = ['grpo', 'ppo', 'dapo']; ALAB = {'grpo': 'GRPO', 'ppo': 'PPO', 'dapo': 'DAPO'}
SEEDS = ('s1', 's2', 's3')

def seeds(size, algo):
    return [r for r in rows if r['size'] == size and r['algo'] == algo and r['var'] in SEEDS]

def ms(xs):
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)

cells = {}
for size in SIZES:
    for algo in ALGOS:
        rr = seeds(size, algo); assert len(rr) == 3, (size, algo, len(rr))
        c = {k: ms([r[k] for r in rr]) for k in ['t_sync', 'I_sync', 'T_idle', 'T_oracle', 'S_max', 'S_gpu', 'idle_share']}
        for s in ['tail', 'sorted']:
            c[s + '_t'] = ms([r[s + '_t'] for r in rr])
            c[s + '_spd'] = ms([r[s + '_speedup'] for r in rr])
            c[s + '_Oc'] = ms([r[s + '_Oc'] for r in rr])
            c[s + '_att'] = ms([r[s + '_att_over_sync'] for r in rr])
            c[s + '_gap'] = ms([r[s + '_speedup'] / r['S_max'] for r in rr])
            for k in ['d_gen_work', 'd_gen_rate', 'd_train']:
                c[s + '_' + k] = ms([r[s + '_' + k] for r in rr])
        cells[(size, algo)] = c
json.dump({f'{k[0]}|{k[1]}': v for k, v in cells.items()}, open(outdir / 'idle_bound_cells.json', 'w'), indent=1)

# ---------- figure: speedup over Sync; bars = idle-removal bound, Tail, Sorted ----------
fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.35), sharey=True)
W = 0.26
for ax, algo in zip(axes, ALGOS):
    for i, size in enumerate(SIZES):
        c = cells[(size, algo)]
        bars = [('bound', c['S_max'], dict(facecolor='white', edgecolor=INK, hatch='////', lw=0.8)),
                ('tail', c['tail_spd'], dict(facecolor=SCHED_COLORS['tail'], edgecolor='none')),
                ('sorted', c['sorted_spd'], dict(facecolor=SCHED_COLORS['sorted'], edgecolor='none'))]
        for j, (name, (m, sd), kw) in enumerate(bars):
            x = i + (j - 1) * W
            ax.bar(x, m - 1, W * 0.92, bottom=1, **kw)
            ax.errorbar(x, m, yerr=sd, color=INK, lw=0.7, capsize=1.5)
            if name == 'bound':
                ax.text(x, m + sd + 0.012, f'{m:.2f}', ha='center', va='bottom', fontsize=7, color=INK)
    ax.axhline(1, color=SCHED_COLORS['sync'], lw=1.0)
    ax.set_xticks(range(3)); ax.set_xticklabels([SIZE_LAB[s] for s in SIZES])
    ax.set_title(ALAB[algo], fontsize=9, color=INK)
    ax.grid(axis='y', alpha=.18)
axes[0].set_ylabel('Speedup over Sync')
axes[0].set_ylim(0.7, 1.5)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
h = [Patch(facecolor='white', edgecolor=INK, hatch='////', lw=0.8, label='Idle-removal bound $S_{\\max}$'),
     Patch(facecolor=SCHED_COLORS['tail'], label='Tail'), Patch(facecolor=SCHED_COLORS['sorted'], label='Sorted'),
     Line2D([0], [0], color=SCHED_COLORS['sync'], lw=1.0, label='Sync')]
fig.legend(handles=h, loc='upper center', ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(w_pad=0.8)
fig.savefig(outdir / 'idle_upper_bound.pdf', metadata={'CreationDate': None})
fig.savefig(outdir / 'idle_upper_bound.png', dpi=180)

# ---------- table rows ----------
def f(x, d=1): return f'{x:.{d}f}'
lines = []
for size in SIZES:
    for algo in ALGOS:
        c = cells[(size, algo)]
        lines.append(' & '.join([
            SIZE_LAB[size], ALAB[algo],
            f(c['t_sync'][0]), f(100 * c['I_sync'][0]), f(c['T_idle'][0]), f(c['T_oracle'][0]), f(c['S_max'][0], 2),
            f(c['tail_t'][0]), f(c['tail_spd'][0], 2), f(c['tail_Oc'][0]),
            f(c['sorted_t'][0]), f(c['sorted_spd'][0], 2), f(c['sorted_Oc'][0]),
            f(c['tail_att'][0], 2) + '/' + f(c['sorted_att'][0], 2)]) + r' \\')
    if size != SIZES[-1]:
        lines.append(r'\midrule')
(outdir / 'idle_bound_rows.tex').write_text('\n'.join(lines) + '\n')

# summary numbers used in the text
allS = [r['S_max'] for r in rows]
summ = {
    'S_max_default_range': [min(cells[k]['S_max'][0] for k in cells), max(cells[k]['S_max'][0] for k in cells)],
    'S_gpu_default_max': max(cells[k]['S_gpu'][0] for k in cells),
    'S_max_all_range': [min(allS), max(allS)], 'n_sync_configs': len(allS),
    'idle_share_default_range': [min(cells[k]['idle_share'][0] for k in cells), max(cells[k]['idle_share'][0] for k in cells)],
    'port_speedup_default_range': [min(min(cells[k]['tail_spd'][0], cells[k]['sorted_spd'][0]) for k in cells),
                                   max(max(cells[k]['tail_spd'][0], cells[k]['sorted_spd'][0]) for k in cells)],
    'att_ratio_default_range': [min(min(cells[k]['tail_att'][0], cells[k]['sorted_att'][0]) for k in cells),
                                max(max(cells[k]['tail_att'][0], cells[k]['sorted_att'][0]) for k in cells)],
    'gen_work_cost_range_s': [min(min(cells[k]['tail_d_gen_work'][0], cells[k]['sorted_d_gen_work'][0]) for k in cells),
                              max(max(cells[k]['tail_d_gen_work'][0], cells[k]['sorted_d_gen_work'][0]) for k in cells)],
    'T_idle_default_range_s': [min(cells[k]['T_idle'][0] for k in cells), max(cells[k]['T_idle'][0] for k in cells)],
    'gap_frac_default_range': [min(min(cells[k]['tail_gap'][0], cells[k]['sorted_gap'][0]) for k in cells),
                               max(max(cells[k]['tail_gap'][0], cells[k]['sorted_gap'][0]) for k in cells)],
}
json.dump(summ, open(outdir / 'idle_bound_summary.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))
