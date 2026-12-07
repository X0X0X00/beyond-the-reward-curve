#!/usr/bin/env python3
"""Shared style, encodings and data loaders for the paper's figures.

Every new figure script imports this module. Python is started with -I (the script
directory is not on sys.path), so a script does

    import sys; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fig_style as fs

    runs = fs.load_runs()          # 243 rows: one per formal run (0.6B snapshot + hash-gated 1.7B/4B records)
    cfg = fs.config_table(runs)    # 189 rows: 63 configurations x 3 sizes; seed means, SDs, matched speedups
    fc = fs.load_forecasts()       # 126 rows: ex ante forecasts (1.7B frozen; 4B fit on 0.6B+1.7B)
    sc = fs.load_scores()          # 126 rows: scored per-configuration values from data/q3_scores_*.json
    fig, ax = plt.subplots(figsize=(fs.FULL_WIDTH, 2.4)); ...; fs.save(fig, 'my_figure')

Style: the rcParams of scripts/build_results.py (DejaVu Sans 9 pt, no top/right spines,
Type 42 fonts, tight bounding box) and its COLORS, MARKERS and LINES. save() writes
figures/<name>.pdf with no creation date (reproducible rebuilds) and figures/<name>.png
at 180 dpi, and refuses to overwrite the six figures of the reviewed 0.6B build.

Size: FULL_WIDTH is the 6.5 in line width of the arXiv template and the tight bounding box
is padded by 0.02 in, so a full-width figure is printed at scale 1 by
includegraphics[width=linewidth] and every nominal point size is the printed size.
save() measures the written PDF and refuses one wider than the line width (which would be
scaled down). Minimum nominal size for in-figure text: 7 pt.

Encodings shared by every figure, so a reader learns them once:
  colour      = algorithm, fixed order GRPO (blue), PPO (orange), DAPO (green) -- never cycled;
  marker      = schedule (o Sync, s Tail, ^ Sorted); line style likewise (solid, dashed, dotted);
  marker fill = model size (hollow 0.6B, left-half 1.7B, full 4B), or sizes sit on the x-axis.
Phase fills (generation + reward / training / other) reuse the appendix phase_cost colours.

Integrity: every number comes from data/; larger-size records are used only when the size's
forecast artifact in data/frozen_<size>/ hash-verifies (size_tables.frozen_manifest), as the
tables do. The 4B forecast is described by FORECAST_LABEL['4b'] ("fit on 0.6B+1.7B"); it is
never called frozen or pre-registered. The 4B parameter count is not in the bundle (PARAMS has
0.6B and 1.7B from the frozen 1.7B artifact), so size is a categorical axis, not a parameter axis.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT / 'data', ROOT / 'figures'
sys.path.insert(0, str(ROOT / 'scripts'))
import size_tables  # noqa: E402  (hash-verified forecast loading, labels)

# ------------------------------------------------------------------ style
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': 'tight',
                     'savefig.pad_inches': 0.02,
                     'legend.frameon': False, 'legend.fontsize': 8})

LINEWIDTH_IN = 6.5     # \linewidth of the template (US letter, 1 in margins)
FULL_WIDTH = 6.5       # inches; the tight bounding box (artists + 0.02 in pad) stays within \linewidth,
                       # so \includegraphics[width=\linewidth] prints the figure at scale 1
HALF_WIDTH = 3.2
A = ['grpo', 'ppo', 'dapo']
S = ['sync', 'tail', 'sorted']
V = ['default', 'len1k', 'len4k', 'n4', 'n16', 'p64', 'p256']
SIZES = ['0.6b', '1.7b', '4b']
LARGER = SIZES[1:]
SEEDS = ['s1', 's2', 's3']
SN = size_tables.SN                                  # 'sync' -> 'Sync'
VN = size_tables.VN                                  # 'len1k' -> 'L=1K'
AN = {a: a.upper() for a in A}
ZN = {'0.6b': '0.6B', '1.7b': '1.7B', '4b': '4B'}
GPUS = {'0.6b': 1, '1.7b': 1, '4b': 2}               # GPUs per run (Section 3.1, Section 6)
COLORS = {'grpo': '#2878B5', 'ppo': '#D37228', 'dapo': '#439A71'}
MARKERS = {'sync': 'o', 'tail': 's', 'sorted': '^'}
LINES = {'sync': '-', 'tail': '--', 'sorted': ':'}
# Model size as marker fill (ordinal, colour-blind safe): hollow 0.6B, left half 1.7B, full 4B.
SIZE_FILL = {'0.6b': 'none', '1.7b': 'left', '4b': 'full'}
PHASES = [('gen_s', 'Generation + reward', '#5386B9'),
          ('train_s', 'Training / log-probability', '#EDAD5D'),
          ('other_s', 'Other / weight transfer', '#A6ADB4')]
SCHED_COLORS = {'sync': '#607D9F', 'tail': '#DC9B62', 'sorted': '#65A68B'}   # as figures/idle_work
INK, MUTED, RULE = '#202020', '#6E7781', '#B0B0B0'
GRID = dict(alpha=.18)
REF_LINE = dict(color='gray', lw=.8, ls='--')        # y = x and other reference lines
FORECAST_LABEL = {'1.7b': 'frozen before the first 1.7B run',
                  '4b': 'fit on 0.6B+1.7B'}          # 4B: never 'frozen' or 'pre-registered'
PROTECTED = {'idle_work', 'scheduler_speedups', 'loo_fit', 'phase_cost', 'quality_cost', 'retiming'}


def save(fig, name, out_dir=None):
    """Write <out_dir or figures>/<name>.pdf (no creation date) and .png at 180 dpi, then close.
    Names of the reviewed 0.6B build (PROTECTED) are refused: new figures get new names."""
    out = Path(out_dir) if out_dir else FIG
    if out == FIG and name in PROTECTED:
        raise ValueError(f'{name} belongs to the reviewed 0.6B build; choose a new name')
    out.mkdir(exist_ok=True)
    fig.savefig(out / f'{name}.pdf', metadata={'CreationDate': None})
    fig.savefig(out / f'{name}.png', dpi=180)
    plt.close(fig)
    w_in, h_in = pdf_size_inches(out / f'{name}.pdf')
    assert w_in <= LINEWIDTH_IN + 0.01, f'{name}.pdf is {w_in:.3f} in wide: wider than \\linewidth, it would be scaled down'
    print(f'{name}.pdf: {w_in:.3f} x {h_in:.3f} in (printed at scale 1 within the {LINEWIDTH_IN} in line width)')


def pdf_size_inches(path):
    """(width, height) of the first page of a PDF, in inches."""
    try:
        import pymupdf as mupdf
    except ImportError:                       # older wheels expose the module as fitz only
        import fitz as mupdf
    doc = mupdf.open(str(path))
    rect = doc[0].rect
    doc.close()
    return rect.width / 72, rect.height / 72


def label(algo, sched, variant='default'):
    """'PPO Sync n=4' (same maps as the tables)."""
    return size_tables.label_run(algo, sched, variant)


def point_kwargs(algo, sched='sync', size='4b', ms=5.5, lw=1.1):
    """Keyword arguments for ax.plot(..., ls='none') that apply the shared encodings."""
    c = COLORS[algo]
    return dict(ls='none', marker=MARKERS[sched], ms=ms, mec=c, mew=lw, mfc=c, mfcalt='none',
                fillstyle=SIZE_FILL[size], color=c)


def legend_row(fig, y, groups, fontsize=7.5, ms=5.5, mew=1.1, item_gap=0.10, group_gap=0.30, marker_gap=0.05):
    """A grouped one-line legend drawn in figure coordinates and centred horizontally at height y
    (figure fraction): 'Algorithm  o GRPO  o PPO  o DAPO    Schedule  o Sync  s Tail  ^ Sorted    Size  ...'.
    Each entry of `groups` is (group label, [(marker kwargs, label), ...]); the group label states what
    the glyphs encode, so a filled grey circle under 'Schedule' (Sync) is never confused with the one
    under 'Size' (4B). Gaps are in inches. Needs a drawn canvas for text measurement; returns the artists."""
    from matplotlib.font_manager import FontProperties
    renderer = fig.canvas.get_renderer()
    W = fig.get_size_inches()[0]
    fp = FontProperties(family='DejaVu Sans', size=fontsize)

    def width(text):
        return renderer.get_text_width_height_descent(text, fp, ismath=False)[0] / fig.dpi

    marker_w = (ms + mew) / 72
    cells = []                                  # (kind, text, kwargs, width in inches)
    for gi, (gname, items) in enumerate(groups):
        if gi:
            cells.append(('gap', None, None, group_gap))
        cells.append(('text', gname, dict(color=MUTED), width(gname)))
        cells.append(('gap', None, None, item_gap))
        for ii, (kw, lab) in enumerate(items):
            if ii:
                cells.append(('gap', None, None, item_gap))
            cells.append(('marker', None, kw, marker_w))
            cells.append(('gap', None, None, marker_gap))
            cells.append(('text', lab, dict(color=INK), width(lab)))
    total = sum(c[3] for c in cells)
    x = (W - total) / 2
    artists = []
    for kind, text, kw, w in cells:
        if kind == 'text':
            artists.append(fig.text(x / W, y, text, fontsize=fontsize, ha='left', va='center', **kw))
        elif kind == 'marker':
            artists.append(fig.add_artist(Line2D([(x + w / 2) / W], [y], transform=fig.transFigure, **kw)))
        x += w
    return artists


def size_marker_kwargs(size, ms=5.5, mew=1.1, marker='o'):
    """Grey marker that shows a size fill (legend glyph)."""
    return dict(ls='none', marker=marker, ms=ms, mec=MUTED, mfc=MUTED, mfcalt='none', mew=mew,
                fillstyle=SIZE_FILL[size])


def sched_marker_kwargs(sched, ms=5.5, mew=1.1):
    """Grey filled marker that shows a schedule shape (legend glyph)."""
    return dict(ls='none', marker=MARKERS[sched], ms=ms, mec=MUTED, mfc=MUTED, mew=mew)


def algo_marker_kwargs(algo, ms=5.5, mew=1.1):
    """Filled circle in an algorithm colour (legend glyph)."""
    return dict(ls='none', marker='o', ms=ms, mec=COLORS[algo], mfc=COLORS[algo], mew=mew)


def legend_handles(algos=True, scheds=True, sizes=False, phases=False):
    """Line2D proxies for a shared legend: colour = algorithm, marker = schedule, fill = size."""
    h = []
    if algos:
        h += [Line2D([], [], ls='none', marker='o', ms=5.5, color=COLORS[a], label=AN[a]) for a in A]
    if scheds:
        h += [Line2D([], [], ls='none', marker=MARKERS[s], ms=5.5, color=MUTED, label=SN[s]) for s in S]
    if sizes:
        h += [Line2D([], [], ls='none', marker='o', ms=5.5, mec=MUTED, mfc=MUTED, mfcalt='none',
                     fillstyle=SIZE_FILL[z], label=ZN[z]) for z in SIZES]
    if phases:
        h += [plt.Rectangle((0, 0), 1, 1, color=c, label=lab) for _, lab, c in PHASES]
    return h


# ------------------------------------------------------------------ data
def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _manifest_check():
    """The reviewed 0.6B snapshot and both forecast artifacts must hash-verify before any figure is drawn."""
    manifest = json.loads((DATA / 'manifest.json').read_text())
    for name, digest in manifest['sha256'].items():
        assert _sha256(DATA / name) == digest, name
    frozen = {z: size_tables.frozen_manifest(ROOT, z) for z in LARGER}   # raises on a hash mismatch
    return manifest, frozen


def load_params():
    """Weight counts N_total per size from the hash-verified frozen 1.7B artifact; 4B is not in the bundle."""
    manifest = size_tables.frozen_manifest(ROOT, '1.7b')
    doc = json.loads((DATA / 'frozen_1.7b' / manifest['prediction_file']).read_text())
    params = {z: int(doc['dims'][z]['N_total']) for z in ('0.6b', '1.7b')}
    params['4b'] = None
    return params


def load_runs_06b():
    """One row per 0.6B formal run (81): first-50 time, phases, tokens, request idle; whole-run quality,
    GPU-hours and memory, with the column names of the live 1.7B/4B records."""
    f = pd.read_csv(DATA / 'fit_first50_06b.csv').set_index('run')
    b = pd.read_csv(DATA / 'idle_first50_06b.csv').set_index('run')
    r = pd.read_csv(DATA / 'runs_06b.csv').set_index('run').copy()
    assert len(f) == len(b) == len(r) == 81 and set(f.index) == set(b.index) == set(r.index)
    assert f.timing_condition.eq('shared_load').all() and r.done.eq(1).all()
    assert f.used_steps_sha1.eq(b.loc[f.index, 'fit50_used_steps_sha1']).all()
    assert b.idle_eligible.eq(1).all()
    b, r = b.loc[f.index], r.loc[f.index]
    is_len = f.variant.isin(['len1k', 'len4k'])
    out = pd.DataFrame({
        'run': f.index, 'size': '0.6b', 'algo': f.algo.to_numpy(), 'scheduler': f.scheduler.to_numpy(),
        'variant': f.variant.to_numpy(),
        'seed': f.index.str.extract(r'-(s[123])$', expand=False).to_numpy(),
        'n_gpus': 1, 'steps': r.steps.to_numpy(), 'steps_used': f.n_steps_used.to_numpy(),
        'sec_per_step': f.sec_per_step.to_numpy(), 'gen_s': f.gen_s.to_numpy(), 'train_s': f.train_s.to_numpy(),
        'other_s': f.other_s.to_numpy(),
        'att_resp': f.att_resp.to_numpy(), 'acc_resp': f.acc_resp.to_numpy(),
        'att_prompt': f.att_prompt.to_numpy(), 'acc_prompt': f.acc_prompt.to_numpy(),
        'W_gen': f.W_gen.to_numpy(), 'W_train': f.W_train.to_numpy(), 'W_other': f.W_other.to_numpy(),
        'req_idle': b.req_idle_fit50.to_numpy(), 'discard': (1 - f.acc_resp / f.att_resp).to_numpy(),
        'val50': r.val_acc_step50.to_numpy(), 'val2k50': r.val2k_step50.to_numpy(),
        'val100': r.val_acc_step100.to_numpy(), 'math500': r.math500_acc.to_numpy(),
        'gpu_h_total': r.gpu_h_total.to_numpy(),
        'train_alloc_peak_gib': r[['fsdp_actor_peak_allocated_gb', 'fsdp_critic_peak_allocated_gb']].max(axis=1).to_numpy(),
        'device_peak_gib': (r.device_mem_peak_mib / 1024).to_numpy(),
    }).reset_index(drop=True)
    out['val50_2k'] = np.where(is_len.to_numpy(), out.val2k50, out.val50)
    assert out.loc[out.variant.eq('default'), 'seed'].notna().all()
    return out


def load_runs_larger():
    """Completed, data-checked 1.7B and 4B original runs from data/live_progress.json (81 per size).
    A size is included only when data/frozen_<size>/ hash-verifies (freeze before measurement)."""
    _, frozen = _manifest_check()
    progress = json.loads((DATA / 'live_progress.json').read_text())
    assert progress['measured_before_freeze'] == [], 'runs measured before a freeze fill no cell'
    rows = []
    for x in progress['completed_larger_runs']:
        if frozen.get(x['model']) is None:
            continue
        assert x['data_check_status'] == 'OK', x['run']
        v = x['variant']
        rows.append({
            'run': x['run'], 'size': x['model'], 'algo': x['algorithm'], 'scheduler': x['scheduler'],
            'variant': 'default' if v in SEEDS else v, 'seed': v if v in SEEDS else None,
            'n_gpus': GPUS[x['model']], 'steps': x['steps'], 'steps_used': x['first50_valid_steps'],
            'sec_per_step': x['sec_per_step'], 'gen_s': x['gen_s'], 'train_s': x['train_s'], 'other_s': x['other_s'],
            'att_resp': np.nan, 'acc_resp': np.nan, 'att_prompt': np.nan, 'acc_prompt': np.nan,
            'W_gen': np.nan, 'W_train': np.nan, 'W_other': np.nan,
            'req_idle': x['req_idle'], 'discard': x['discard'],
            'val50': x['val50'], 'val2k50': x['val2k50'], 'val100': x['val100'], 'math500': x['math500'],
            'gpu_h_total': x['gpu_h_total'], 'train_alloc_peak_gib': x['train_alloc_peak_gib'],
            'device_peak_gib': x['device_peak_gib'],
        })
    out = pd.DataFrame(rows)
    for k in ('val50', 'val2k50', 'val100', 'math500'):
        out[k] = pd.to_numeric(out[k])
    out['val50_2k'] = np.where(out.variant.isin(['len1k', 'len4k']), out.val2k50, out.val50)
    for z in LARGER:
        assert (out['size'] == z).sum() == 81, f'{z}: expected 81 completed runs'
    return out


def load_runs():
    """Tidy table of all 243 formal runs (one row each). Time, phases, request idle and discarded work
    use the first-50 window; quality, GPU-hours and memory are whole-run values. Seconds per update are
    wall seconds (4B runs use two GPUs: multiply by n_gpus for GPU-seconds)."""
    runs = pd.concat([load_runs_06b(), load_runs_larger()], ignore_index=True)
    runs['size'] = pd.Categorical(runs['size'], SIZES, ordered=True)
    runs['algo'] = pd.Categorical(runs['algo'], A, ordered=True)
    runs['scheduler'] = pd.Categorical(runs['scheduler'], S, ordered=True)
    runs['variant'] = pd.Categorical(runs['variant'], V, ordered=True)
    runs['train_share'] = runs.train_s / runs.sec_per_step
    assert len(runs) == 243 and runs.run.is_unique
    return runs.sort_values(['size', 'algo', 'scheduler', 'variant', 'seed']).reset_index(drop=True)


_MEAN_COLS = ['sec_per_step', 'gen_s', 'train_s', 'other_s', 'req_idle', 'discard', 'val50', 'val50_2k', 'val100',
              'math500', 'gpu_h_total', 'train_alloc_peak_gib', 'device_peak_gib', 'train_share']


def config_table(runs=None):
    """Per-configuration values for 63 configurations x 3 sizes (189 rows): seed means (<col>), sample SDs
    (<col>_sd, NaN for single runs), n_runs, the matched speedup t_sync/t_schedule (seed-matched mean for
    the default workload, the single ratio for a sweep; 1 for Sync) and the request-idle change versus
    Sync in percentage points (idle_delta_pp). Checked against data/measured_06b_configs.csv at 0.6B."""
    runs = load_runs() if runs is None else runs
    key = ['size', 'algo', 'scheduler', 'variant']
    g = runs.groupby(key, observed=True)
    out = g[_MEAN_COLS].mean()
    sd = g[_MEAN_COLS].std(ddof=1).add_suffix('_sd')
    out = out.join(sd)
    out['n_runs'] = g.size()
    out = out.reset_index()
    # Seed-matched speedup and idle change: pair each run with the Sync run of the same size, algo,
    # workload and seed (sweeps are single runs and pair directly).
    pair = runs.seed.fillna('single')          # sweeps are single runs and pair directly
    ref = runs[runs.scheduler.eq('sync')].set_index([runs.loc[runs.scheduler.eq('sync'), 'size'].astype(str),
                                                     runs.loc[runs.scheduler.eq('sync'), 'algo'].astype(str),
                                                     runs.loc[runs.scheduler.eq('sync'), 'variant'].astype(str),
                                                     pair[runs.scheduler.eq('sync')]])
    assert ref.index.is_unique
    speed, idle_d = [], []
    for (_, row), p in zip(runs.iterrows(), pair):
        base = ref.loc[(str(row['size']), str(row['algo']), str(row['variant']), p)]
        speed.append(base.sec_per_step / row.sec_per_step)
        idle_d.append(100 * (row.req_idle - base.req_idle))
    tmp = runs[key].assign(speedup=speed, idle_delta_pp=idle_d)
    agg = tmp.groupby(key, observed=True).agg(speedup=('speedup', 'mean'), speedup_sd=('speedup', lambda x: x.std(ddof=1)),
                                              idle_delta_pp=('idle_delta_pp', 'mean')).reset_index()
    out = out.merge(agg, on=key)
    assert len(out) == 189
    # Agreement with the reviewed 0.6B per-configuration table (generated by build_results.py).
    m06 = pd.read_csv(DATA / 'measured_06b_configs.csv')
    chk = out[out['size'].eq('0.6b')].merge(m06, on=['algo', 'scheduler', 'variant'], suffixes=('', '_ref'))
    assert len(chk) == 63
    for k in ('sec_per_step', 'gen_s', 'train_s', 'other_s', 'req_idle', 'discard', 'speedup', 'math500', 'val100'):
        a, b = chk[k].to_numpy(dtype=float), chk[k + '_ref'].to_numpy(dtype=float)
        ok = np.isnan(a) & np.isnan(b) | np.isclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True)
        assert ok.all(), f'0.6B {k} disagrees with measured_06b_configs.csv'
    return out


def matched_speedups(cfg=None):
    """The 42 matched scheduler speedups per size (Tail and Sorted x 7 workloads x 3 algorithms), 126 rows."""
    cfg = config_table() if cfg is None else cfg
    out = cfg[cfg.scheduler.isin(['tail', 'sorted'])][['size', 'algo', 'scheduler', 'variant', 'speedup', 'speedup_sd', 'idle_delta_pp', 'n_runs']]
    assert len(out) == 126
    return out.reset_index(drop=True)


def load_forecasts():
    """Ex ante per-configuration forecasts, 126 rows: 1.7B from the frozen artifact (data/frozen_1.7b/) and
    4B from the forecast fitted on 0.6B+1.7B (data/frozen_4b/), both hash-verified by size_tables.load_frozen.
    Columns: pred_sec, pred_speedup, pred_gen, pred_train, pred_other, linear_sec, linear_speedup, pred_idle,
    pred_train_alloc, pred_device, label. NaN where the artifact holds no value (4B: Linear only for GRPO and
    DAPO Sync default, no idle)."""
    rows = []
    for z in LARGER:
        fz = size_tables.load_frozen(ROOT, z)
        assert fz is not None, f'no hash-verified forecast for {z}'
        for a in A:
            for s in S:
                for v in V:
                    p = fz[(a, s, v)]
                    rows.append(dict(size=z, algo=a, scheduler=s, variant=v, pred_sec=p['sec'], pred_speedup=p['speedup'],
                                     pred_gen=p['gen'], pred_train=p['train'], pred_other=p['other'],
                                     linear_sec=p['linear'], linear_speedup=p['linear_speedup'], pred_idle=p['idle'],
                                     pred_train_alloc=p['train_alloc'], pred_device=p['device'], label=FORECAST_LABEL[z]))
    out = pd.DataFrame(rows)
    out = out.astype({k: float for k in out.columns if k.startswith(('pred_', 'linear_'))})
    assert len(out) == 126 and out.pred_sec.notna().all()
    return out


def load_scores(cfg=None):
    """Per-configuration scored values from data/q3_scores_<size>.json (126 rows), each file checked against
    the SHA-256 of its forecast artifact. Columns meas_*/pred_*/cond_*/linear_* for sec, gen, train, speedup,
    idle (1.7B) and train_alloc; ratio = pred_sec/meas_sec and ape = |ratio-1|. Cross-checked: pred_sec equals
    the artifact (load_forecasts) and meas_sec the seed means of config_table."""
    cfg = config_table() if cfg is None else cfg
    fc = load_forecasts().set_index(['size', 'algo', 'scheduler', 'variant'])
    rows, summaries = [], {}
    for z in LARGER:
        doc = json.loads((DATA / f'q3_scores_{z}.json').read_text())
        manifest = size_tables.frozen_manifest(ROOT, z)
        assert doc['target'] == z and doc['frozen_sha256'] == manifest['original']['sha256'], f'q3_scores_{z}.json'
        assert doc['n_runs_scored'] == 81 and doc['excluded_target_rows'] == []
        summaries[z] = doc['table_row']
        for p in doc['per_config']:
            row = dict(size=z, algo=p['algo'], scheduler=p['scheduler'], variant=p['variant'], n_runs=p['n_runs'])
            for src, dst in (('sec_per_step', 'sec'), ('gen_s', 'gen'), ('train_s', 'train'), ('speedup', 'speedup'),
                             ('req_idle', 'idle'), ('train_alloc_peak_gib', 'train_alloc'), ('device_peak_gib', 'device')):
                for kind in ('meas', 'pred', 'cond', 'linear'):
                    row[f'{kind}_{dst}'] = p.get(f'{src}_{kind}')
            rows.append(row)
    out = pd.DataFrame(rows)
    for k in out.columns[5:]:
        out[k] = pd.to_numeric(out[k])
    out['ratio'] = out.pred_sec / out.meas_sec
    out['ape'] = (out.ratio - 1).abs()
    assert len(out) == 126
    # Consistency with the forecast artifact and with the live measurements.
    idx = out.set_index(['size', 'algo', 'scheduler', 'variant']).index
    assert np.allclose(out.pred_sec, fc.loc[idx, 'pred_sec'], rtol=1e-6, atol=5e-3)
    m = cfg.set_index(['size', 'algo', 'scheduler', 'variant']).loc[idx]
    assert np.allclose(out.meas_sec, m.sec_per_step, rtol=1e-6, atol=5e-3)
    for z in LARGER:
        mape = 100 * out.loc[out['size'].eq(z), 'ape'].mean()
        assert np.isclose(mape, summaries[z]['cost_mape_pred_pct'], atol=0.05), (z, mape)
    out.attrs['summary'] = summaries          # table_row of each file (MAPE, Spearman, speedup MAE, ...)
    return out


if __name__ == '__main__':
    runs = load_runs()
    cfg = config_table(runs)
    sc = load_scores(cfg)
    d = cfg[cfg.variant.eq('default') & cfg.scheduler.eq('sync')].pivot(index='algo', columns='size', values='sec_per_step')
    print('Sync default seconds per update:\n', d.round(1).to_string())
    for z, row in sc.attrs['summary'].items():
        print(f'{z}: forecast ({FORECAST_LABEL[z]}) cost MAPE {row["cost_mape_pred_pct"]:.1f}%')
    print('params:', load_params())
