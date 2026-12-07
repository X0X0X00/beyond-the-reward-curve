#!/usr/bin/env python3
"""Cross-size and live-progress tables: 0.6B measurements, frozen forecasts, larger-size measurements.

Standard library only, because the authors' live collection updater (not included) also calls build().
Cell sources:
  * 0.6B measured: data/measured_06b_configs.csv (written by build_results.py).
  * Forecasts for size X: data/frozen_X/ only, after its manifest SHA-256 check.
    Without a frozen artifact every forecast cell for X is '--'. 4B: a forecast fitted on 0.6B
    and 1.7B and fixed before any 4B measurement was available (manifest kind 'late_snapshot';
    cells it lacks stay '--'); tables label it LATE_LABEL ('fitted on 0.6B+1.7B'), never 'frozen'.
  * Larger-size measured: data/live_progress.json completed_larger_runs only
    (completed, data-checked original runs). A default-workload cell needs all
    three seeds; a sweep cell uses its single run. Otherwise '--'.
  * Freeze before measurement: measured cells of size X are also '--' while no
    hash-verified data/frozen_X/ exists, even if live_progress.json lists runs.
Quality is measured, never predicted. '--' always means "not available".
build() writes OUTPUTS. build_static() writes tables/q3_scores.tex,
which the live updater never touches: Q3 scores come only from a separate scoring analysis,
exported to data/q3_scores_<size>.json (a row stays '--' without that file).
Usage: python scripts/size_tables.py   (rebuilds OUTPUTS and q3_scores.tex offline)
"""
from pathlib import Path
import csv
import datetime
import hashlib
import json
import math

SIZES = ('0.6b', '1.7b', '4b')
LARGER = SIZES[1:]
A = ('grpo', 'ppo', 'dapo')
S = ('sync', 'tail', 'sorted')
V = ('default', 'len1k', 'len4k', 'n4', 'n16', 'p64', 'p256')
SEEDS = ('s1', 's2', 's3')
RUN_VARIANTS = SEEDS + V[1:]
SN = {'sync': 'Sync', 'tail': 'Tail', 'sorted': 'Sorted'}
VN = {'default': 'Default', 'len1k': 'L=1K', 'len4k': 'L=4K', 'n4': 'n=4', 'n16': 'n=16', 'p64': 'P=64', 'p256': 'P=256',
      's1': 's1', 's2': 's2', 's3': 's3'}
LENGTH = ('len1k', 'len4k')
DASH = '--'
OUTPUTS = ('live_coverage.tex', 'live_larger_runs.tex', 'live_macros.tex', 'size_cost.tex', 'size_quality.tex',
           'size_sweep_quality.tex', 'size_secondary.tex', 'size_phase.tex', 'size_configs.tex')
STATIC = ('q3_scores.tex',)


def label_run(algo, sched, variant):
    """Uniform configuration label, e.g. 'PPO Sync n=4' or 'GRPO Tail s2'."""
    return f'{algo.upper()} {SN[sched]} {VN[variant]}'


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def mean_sd(vals):
    vals = [num(v) for v in vals]
    if not vals or any(v is None for v in vals):
        return None
    m = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else None
    return (m, sd)


def fmt(cell, scale=1.0, digits=1, paren=False):
    """cell is None, a number, or (mean, sd). paren=True writes 'mean (SD)' without math,
    for footnotesize tables (the offline TeX cache lacks 8-pt math fonts)."""
    if cell is None:
        return DASH
    if isinstance(cell, tuple):
        m, sd = cell
        if sd is None:
            return f'{m * scale:.{digits}f}'
        if paren:
            return f'{m * scale:.{digits}f} ({sd * scale:.{digits}f})'
        return f'${m * scale:.{digits}f} \\pm {sd * scale:.{digits}f}$'
    return f'{cell * scale:.{digits}f}'


def mean_only(cell):
    return cell[0] if isinstance(cell, tuple) else cell


def load_measured_06b(root):
    rows = {}
    with (root / 'data/measured_06b_configs.csv').open(newline='') as handle:
        for r in csv.DictReader(handle):
            rows[(r['algo'], r['scheduler'], r['variant'])] = r
    assert len(rows) == 63
    return rows


def m06(rows, key, a, s, v):
    r = rows[(a, s, v)]
    m = num(r.get(key))
    if m is None:
        return None
    sd = num(r.get(key + '_sd'))
    return (m, sd) if int(r['n_runs']) > 1 else m


def frozen_manifest(root, size):
    """Manifest of data/frozen_<size>/ after verifying every listed SHA-256, or None if absent.
    A hash mismatch raises: a corrupted forecast must stop the pipeline, not be skipped."""
    base = Path(root) / 'data' / f'frozen_{size}'
    if not (base / 'manifest.json').exists():
        return None
    manifest = json.loads((base / 'manifest.json').read_text())
    for name, expected in manifest['sha256'].items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == expected, name
    assert manifest['prediction_file'] in manifest['sha256']
    return manifest


def load_frozen(root, size):
    """Hash-verified forecasts of data/frozen_<size>/ (bundled, path-redacted copy of the
    write-once artifact; the original's hash is recorded in the manifest), or None."""
    manifest = frozen_manifest(root, size)
    if manifest is None:
        return None
    base = Path(root) / 'data' / f'frozen_{size}'
    doc = json.loads((base / manifest['prediction_file']).read_text())
    if manifest.get('kind') == 'late_snapshot':
        return load_late_snapshot(doc, size, manifest)
    assert doc['target'] == size and doc['target_measurements_at_freeze'] == []
    layout = doc['layouts'][0]['name']
    idle_key = doc['options'].get('idle_primary', 'req_idle')

    def index(rows):
        return {(r['algo'], r['scheduler'], r['variant']): r for r in rows}
    exante = index(doc['exante'][layout])
    baseline = index(doc['baseline'][layout])
    idle = index(doc['secondary']['idle']['predictions'][layout])
    memory = index(doc['secondary']['memory']['predictions'][layout])
    out = {}
    for a in A:
        for s in S:
            for v in V:
                k = (a, s, v)
                out[k] = dict(sec=num(exante[k]['sec_per_step']), speedup=num(exante[k]['speedup_vs_sync']),
                              gen=num(exante[k].get('gen_s')), train=num(exante[k].get('train_s')), other=num(exante[k].get('other_s')),
                              linear=num(baseline[k]['sec_per_step']), linear_speedup=num(baseline[k]['speedup_vs_sync']),
                              idle=num(idle[k][idle_key]), train_alloc=num(memory[k]['mem_train_alloc_peak_gib']),
                              device=num(memory[k]['mem_device_peak_gib']))
    return out


def load_late_snapshot(doc, size, manifest):
    """4B forecast (labeled LATE_LABEL): computed with predict_q3's functions on 0.6B and 1.7B before any 4B update
    completed, not a predict_q3 freeze (manifest 'protocol_exception'). It has ex-ante time and phases for all 63
    configurations, the linear baseline and memory (AdamW foreach off, as deployed) only for its planned runs, and no
    idle forecast. Speedup = Sync s/step / schedule s/step of the snapshot (predict_q3 add_speedups arithmetic)."""
    assert doc['target'] == size and manifest['protocol_exception'] and doc['status'].startswith('LATE SNAPSHOT')
    matrix = doc['matrix_exante_headline_all_configs']
    planned = {(r['algo'], r['scheduler'], r['variant']): r for r in doc['runs'].values()}
    out = {}
    for a in A:
        for s in S:
            for v in V:
                p, sync = matrix[f'{a}|{s}|{v}'], matrix[f'{a}|sync|{v}']
                sec, sec0 = num(p['sec_per_step']), num(sync['sec_per_step'])
                r = planned.get((a, s, v), {})
                mem = r.get('memory_foreach_off') or {}
                out[(a, s, v)] = dict(sec=sec, speedup=sec0 / sec if s != 'sync' and sec and sec0 else None,
                                      gen=num(p.get('gen_s')), train=num(p.get('train_s')), other=num(p.get('other_s')),
                                      linear=num((r.get('baseline') or {}).get('sec_per_step')), linear_speedup=None,
                                      idle=None, train_alloc=num(mem.get('mem_train_alloc_peak_gib')),
                                      device=num(mem.get('mem_device_peak_gib')))
    return out


LATE_LABEL = 'fitted on 0.6B+1.7B'


def forecast_label(root, size):
    """'frozen', or LATE_LABEL for a forecast fitted on the smaller sizes (manifest kind 'late_snapshot'),
    which is not called frozen."""
    return LATE_LABEL if (frozen_manifest(root, size) or {}).get('kind') == 'late_snapshot' else 'frozen'


def load_progress(root):
    path = Path(root) / 'data/live_progress.json'
    return json.loads(path.read_text()) if path.exists() else {}


def load_measured_larger(progress, frozen):
    """Completed larger-size runs, keyed by (algo, scheduler, variant); a size without a
    hash-verified freeze contributes nothing (freeze before measurement)."""
    runs = {size: {} for size in LARGER}
    for r in progress.get('completed_larger_runs', []):
        if frozen.get(r['model']) is not None:
            runs[r['model']][(r['algorithm'], r['scheduler'], r['variant'])] = r
    return runs


def val50_2k(r):
    """Update-50 validation at the 2K budget: the offline re-validation for response-limit runs."""
    return num(r.get('val2k50')) if r.get('variant') in LENGTH else num(r.get('val50'))


def measured(runs, a, s, v, key):
    """Default workload: mean +- SD only when s1-s3 all completed; sweep: the single run."""
    get = (lambda r: val50_2k(r)) if key == 'val50_2k' else (lambda r: r.get(key))
    if v == 'default':
        got = [runs.get((a, s, seed)) for seed in SEEDS]
        if any(r is None for r in got):
            return None
        return mean_sd([get(r) for r in got])
    r = runs.get((a, s, v))
    return None if r is None else num(get(r))


def measured_speedup(runs, a, s, v):
    names = SEEDS if v == 'default' else (v,)
    ratios = []
    for name in names:
        ref, cur = runs.get((a, 'sync', name)), runs.get((a, s, name))
        t0, t1 = (num(ref.get('sec_per_step')) if ref else None), (num(cur.get('sec_per_step')) if cur else None)
        if t0 is None or t1 is None:
            return None
        ratios.append(t0 / t1)
    return mean_sd(ratios) if v == 'default' else ratios[0]


def pred(frozen, size, a, s, v, key):
    f = frozen[size]
    return None if f is None else f[(a, s, v)][key]


def header(groups, first=('Algorithm', 'Schedule')):
    """groups: [(label, [subcolumn, ...]), ...]"""
    n0 = len(first)
    top = ['' for _ in first]
    rules, sub, col = [], list(first), n0 + 1
    for label, cols in groups:
        top.append(label if len(cols) == 1 else f'\\multicolumn{{{len(cols)}}}{{c}}{{{label}}}')
        rules.append(f'\\cmidrule(lr){{{col}-{col + len(cols) - 1}}}')
        sub += cols
        col += len(cols)
    return [' & '.join(top) + r' \\', ''.join(rules), ' & '.join(sub) + r' \\']


def panel(ncol, text):
    return f'\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{text}}}}} \\\\'


def longtable(spec, caption, label, head, rows, size=r'\footnotesize', sep='3pt'):
    lines = [f'{{{size}\\setlength{{\\tabcolsep}}{{{sep}}}', f'\\begin{{longtable}}{{{spec}}}',
             f'\\caption{{{caption}}}\\label{{{label}}}\\\\', r'\toprule'] + head + [r'\midrule\endfirsthead', r'\toprule'] + head
    lines += [r'\midrule\endhead', r'\bottomrule\endfoot'] + rows + [r'\end{longtable}}']
    return lines


def write(path, lines):
    Path(path).write_text('\n'.join(lines) + '\n')


def date_text(iso):
    try:
        d = datetime.datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return r'\today'
    return f'{d:%B} {d.day}, {d.year}'


def build_live(root, progress, frozen, live):
    """Coverage table, prospective-run appendix, and the title-page status macros."""
    tables = Path(root) / 'tables'
    counts = progress.get('counts', {})
    lines = [r'\begin{tabular}{lllll}', r'\toprule Model & Forecasts & Completed formal runs & Core MATH-500 runs & Within-size MAPE \\', r'\midrule']
    status = []
    for size in SIZES:
        c = counts.get(size, {'completed': 0, 'math500': 0})
        n = f"{c['completed']}/81" if c['completed'] else DASH
        e = f"{c['math500']}/27" if c['math500'] else DASH
        if size == '0.6b':
            fz = 'fitted size'
        else:
            fz = forecast_label(root, size) if frozen[size] is not None else DASH
        err = r'3.45\%' if size == '0.6b' else DASH
        lines.append(f'{size.upper()} & {fz} & {n} & {e} & {err} ' + r'\\')
        status.append(f"{size.upper()} {c['completed']}/81")
    lines += [r'\bottomrule', r'\end{tabular}']
    write(tables / 'live_coverage.tex', lines)

    order = {(z, a, s, v): i for i, (z, a, s, v) in enumerate(
        (z, a, s, v) for z in LARGER for a in A for s in S for v in RUN_VARIANTS)}
    runs = sorted((r for r in progress.get('completed_larger_runs', []) if frozen.get(r['model']) is not None),
                  key=lambda r: order[(r['model'], r['algorithm'], r['scheduler'], r['variant'])])
    if not runs:
        write(tables / 'live_larger_runs.tex', ['% No completed prospective measurements yet; no empty appendix.'])
        appendix = 'a prospective-results appendix that appears once the first larger-size run completes'
    else:
        head = [r'Model & Configuration & s/update & Idle & Discarded & Val@50, 2K & Val@50, own limit & Val@100 & MATH-500 & GPU-h \\']
        rows = []
        for r in runs:
            own = fmt(num(r.get('val50')), 100) if r['variant'] in LENGTH else ''
            rows.append(' & '.join([r['model'].upper(), label_run(r['algorithm'], r['scheduler'], r['variant']), fmt(num(r.get('sec_per_step'))),
                                    fmt(num(r.get('req_idle')), 100), fmt(num(r.get('discard')), 100), fmt(val50_2k(r), 100), own,
                                    fmt(num(r.get('val100')), 100), fmt(num(r.get('math500')), 100), fmt(num(r.get('gpu_h_total'))),
                                    ]) + r' \\')
        caption = ('Completed 1.7B and 4B original runs that passed data checks. Seconds per update, request idle, and discarded '
                   'response work use the first-50 window; accuracies and idle are percentages. Val@50, 2K is greedy validation at update 50 with a '
                   '2,048-token budget (for response-limit runs, the offline re-validation); Val@50, own limit is the '
                   'online value at the run\\textquotesingle s training limit. GPU-h is recorded total GPU-hours. Sweeps stop at update 50 and have no '
                   'Val@100 or MATH-500 (dash).')
        lines = [r'\section{Formal-Run Results at 1.7B and 4B}\label{app:live}',
                 f'Table~\\ref{{tab:live}} lists the {len(runs)} completed 1.7B and 4B original runs that passed data checks; '
                 'cross-size scores are in Section~\\ref{sec:prospective} and Table~\\ref{tab:q3}.']
        lines += longtable('llrrrrrrrr', caption, 'tab:live', head, rows)
        write(tables / 'live_larger_runs.tex', lines)
        appendix = r'Appendix~\ref{app:live}'
    kinds = {z: forecast_label(root, z) for z in LARGER if frozen[z] is not None}
    forecasts = f"Frozen forecasts: {', '.join(z.upper() for z, k in kinds.items() if k == 'frozen') or 'none'}."
    late = [z.upper() for z, k in kinds.items() if k != 'frozen']
    if late:
        forecasts += f" Forecast fitted on the smaller sizes before any measurement at that size: {', '.join(late)}."
    write(tables / 'live_macros.tex', [
        '% Generated by scripts/size_tables.py from data/live_progress.json and data/frozen_*/.',
        f"\\newcommand{{\\livedate}}{{{date_text(progress.get('collected_at'))}}}",
        f"\\newcommand{{\\livestatus}}{{Working draft. Completed runs: {', '.join(status)}. {forecasts}}}",
        f'\\newcommand{{\\liveappendix}}{{{appendix}}}'])


def build(root):
    root = Path(root)
    m06b = load_measured_06b(root)
    frozen = {size: load_frozen(root, size) for size in LARGER}
    progress = load_progress(root)
    live = load_measured_larger(progress, frozen)
    tables = root / 'tables'
    build_live(root, progress, frozen, live)

    # (1) Cost and matched speedup, default workload. Larger-size Meas.: three-seed means
    # (SDs in the appendix table), so the table fits the text width when filled.
    groups = [('0.6B', ['Meas.'])] + [(z.upper(), ['Pred.', 'Linear', 'Meas.']) for z in LARGER]
    ncol = 2 + 1 + 3 * len(LARGER)
    lines = [r'\begin{tabular}{ll' + 'r' * (ncol - 2) + '}', r'\toprule'] + header(groups) + [r'\midrule',
             panel(ncol, '(a) Seconds per update, default workload (first-50 window)')]
    for a in A:
        for s in S:
            cells = [fmt(m06(m06b, 'sec_per_step', a, s, 'default'))]
            for z in LARGER:
                cells += [fmt(pred(frozen, z, a, s, 'default', 'sec')), fmt(pred(frozen, z, a, s, 'default', 'linear')),
                          fmt(mean_only(measured(live[z], a, s, 'default', 'sec_per_step')))]
            lines.append(' & '.join([a.upper(), SN[s]] + cells) + r' \\')
    lines += [r'\midrule', panel(ncol, r'(b) Matched speedup $t_{\mathrm{Sync}}/t_{\mathrm{schedule}}$, default workload')]
    for a in A:
        for s in S[1:]:
            cells = [fmt(m06(m06b, 'speedup', a, s, 'default'), digits=3)]
            for z in LARGER:
                cells += [fmt(pred(frozen, z, a, s, 'default', 'speedup'), digits=3),
                          fmt(pred(frozen, z, a, s, 'default', 'linear_speedup'), digits=3),
                          fmt(mean_only(measured_speedup(live[z], a, s, 'default')), digits=3)]
            lines.append(' & '.join([a.upper(), SN[s]] + cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    write(tables / 'size_cost.tex', lines)

    # (2) Quality: measured only.
    groups = [(z.upper(), ['Val@100', 'MATH-500']) for z in SIZES]
    ncol = 2 + 2 * len(SIZES)
    lines = [r'\begin{tabular}{ll' + 'r' * (ncol - 2) + '}', r'\toprule'] + header(groups) + [r'\midrule']
    for a in A:
        for s in S:
            cells = [fmt(m06(m06b, 'val100', a, s, 'default'), 100, paren=True), fmt(m06(m06b, 'math500', a, s, 'default'), 100, paren=True)]
            for z in LARGER:
                cells += [fmt(measured(live[z], a, s, 'default', 'val100'), 100, paren=True),
                          fmt(measured(live[z], a, s, 'default', 'math500'), 100, paren=True)]
            lines.append(' & '.join([a.upper(), SN[s]] + cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    write(tables / 'size_quality.tex', lines)

    # (2b) Update-50 sweep quality by size: mean [min, max] over the nine algorithm-schedule
    # pairs at the 2K budget; a larger-size cell needs all nine pairs.
    lines = [r'\begin{tabular}{l' + 'l' * len(SIZES) + '}', r'\toprule Workload & ' + ' & '.join(z.upper() for z in SIZES) + r' \\', r'\midrule']
    for v in V:
        cells = []
        for z in SIZES:
            if z == '0.6b':
                vals = [mean_only(m06(m06b, 'val50_2k', a, s, v)) for a in A for s in S]
            else:
                vals = [mean_only(measured(live[z], a, s, v, 'val50_2k')) for a in A for s in S]
            if any(x is None for x in vals):
                cells.append(DASH)
            else:
                cells.append(f'{100 * sum(vals) / len(vals):.1f} [{100 * min(vals):.1f}, {100 * max(vals):.1f}]')
        lines.append(' & '.join([VN[v]] + cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    write(tables / 'size_sweep_quality.tex', lines)

    # (3) Secondary forecasts: request idle and memory, default workload.
    groups = [('0.6B', ['Meas.'])] + [(z.upper(), ['Pred.', 'Meas.']) for z in LARGER]
    ncol = 2 + 1 + 2 * len(LARGER)
    lines = [r'\begin{tabular}{ll' + 'r' * (ncol - 2) + '}', r'\toprule'] + header(groups) + [r'\midrule']
    specs = [('(a) Request idle $I_{\\mathrm{req}}$ (\\%)', 'req_idle', 'idle', 100),
             ('(b) Training allocator peak (GiB; primary memory forecast)', 'train_alloc_peak_gib', 'train_alloc', 1),
             ('(c) Device memory peak (GiB)', 'device_peak_gib', 'device', 1)]
    for i, (title, mkey, pkey, scale) in enumerate(specs):
        if i:
            lines.append(r'\midrule')
        lines.append(panel(ncol, title))
        for a in A:
            for s in S:
                cells = [fmt(m06(m06b, mkey, a, s, 'default'), scale)]
                for z in LARGER:
                    cells += [fmt(pred(frozen, z, a, s, 'default', pkey), scale),
                              fmt(mean_only(measured(live[z], a, s, 'default', mkey)), scale)]
                lines.append(' & '.join([a.upper(), SN[s]] + cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    write(tables / 'size_secondary.tex', lines)

    # (3b) Phase times, default workload (Q1 phase composition by size).
    lines = [r'\begin{tabular}{ll' + 'r' * (ncol - 2) + '}', r'\toprule'] + header(groups) + [r'\midrule']
    for i, (title, mkey, pkey) in enumerate([('(a) Generation + reward (s/update)', 'gen_s', 'gen'),
                                             ('(b) Training (s/update)', 'train_s', 'train'),
                                             ('(c) Other (s/update)', 'other_s', 'other')]):
        if i:
            lines.append(r'\midrule')
        lines.append(panel(ncol, title))
        for a in A:
            for s in S:
                cells = [fmt(m06(m06b, mkey, a, s, 'default'))]
                for z in LARGER:
                    cells += [fmt(pred(frozen, z, a, s, 'default', pkey)), fmt(mean_only(measured(live[z], a, s, 'default', mkey)))]
                lines.append(' & '.join([a.upper(), SN[s]] + cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    write(tables / 'size_phase.tex', lines)

    # (4) Appendix: all 63 configurations, three longtables (time, request idle, memory).
    first = ('Alg.', 'Schedule', 'Workload')
    groups = [('0.6B', ['Meas.'])] + [(z.upper(), ['Pred.', 'Linear', 'Meas.']) for z in LARGER]
    rows = []
    for a in A:
        for s in S:
            for v in V:
                cells = [fmt(m06(m06b, 'sec_per_step', a, s, v), paren=True)]
                for z in LARGER:
                    cells += [fmt(pred(frozen, z, a, s, v, 'sec')), fmt(pred(frozen, z, a, s, v, 'linear')),
                              fmt(measured(live[z], a, s, v, 'sec_per_step'), paren=True)]
                rows.append(' & '.join([a.upper(), SN[s], VN[v]] + cells) + r' \\')
    lines = longtable('lll' + 'r' * (1 + 3 * len(LARGER)), 'Seconds per update for all 63 configurations (first-50 window). Default cells are mean (SD) over three seeds; '
                      'sweeps are single runs. Forecast cells come only from hash-verified forecast artifacts (1.7B: frozen before '
                      'measurement; 4B: fitted on 0.6B and 1.7B); default measured cells need all three seeds. '
                      'A dash means not forecast (4B Linear: GRPO and DAPO Sync only).',
                      'tab:sizeconfigs', header(groups, first), rows, sep='2pt') + ['']
    groups = [('0.6B', ['Meas.'])] + [(z.upper(), ['Pred.', 'Meas.']) for z in LARGER]
    for mkey, pkey, scale, caption, label in (
            ('req_idle', 'idle', 100, 'Request idle (\\%, Eq.~\\ref{eq:idle}, first-50 window) for all 63 configurations: the primary idle '
             'forecast (Pred.; frozen at 1.7B; none at 4B) beside measurements. Default cells are mean (SD) over three seeds; '
             'sweeps are single runs. A dash means not forecast (4B).',
             'tab:sizeconfigs2'),
            ('train_alloc_peak_gib', 'train_alloc', 1, 'Training allocator peak (GiB, whole run), the primary memory forecast (4B: fitted on 0.6B and 1.7B), for all 63 '
             'configurations. Default cells are mean (SD) over three seeds; sweeps are single runs. '
             'A dash means not forecast (4B: GRPO and DAPO Sync only).',
             'tab:sizeconfigs3')):
        rows = []
        for a in A:
            for s in S:
                for v in V:
                    cells = [fmt(m06(m06b, mkey, a, s, v), scale, paren=True)]
                    for z in LARGER:
                        cells += [fmt(pred(frozen, z, a, s, v, pkey), scale), fmt(measured(live[z], a, s, v, mkey), scale, paren=True)]
                    rows.append(' & '.join([a.upper(), SN[s], VN[v]] + cells) + r' \\')
        lines += longtable('lll' + 'r' * (1 + 2 * len(LARGER)), caption, label, header(groups, first), rows, sep='5pt') + ['']
    write(tables / 'size_configs.tex', lines[:-1])
    return {z: frozen[z] is not None for z in LARGER}


# Q3 table columns: (key in data/q3_scores_<size>.json 'table_row', format). Units: percent for cost MAPE,
# max APE and memory APE; percentage points for idle MAE; absolute for speedup MAE; Spearman over s/update.
Q3_COLUMNS = (('cost_mape_pred_pct', '{:.1f}'), ('cost_mape_linear_pct', '{:.1f}'), ('cost_mape_cond_pct', '{:.1f}'),
              ('max_ape_pred_pct', '{:.1f}'), ('speedup_mae_pred', '{:.3f}'), ('speedup_mae_linear', '{:.3f}'),
              ('spearman_pred', '{:.3f}'), ('spearman_linear', '{:.3f}'), ('idle_mae_pp', '{:.1f}'),
              ('mem_ape_pct', '{:.2f}'))


def load_q3_scores(root, size):
    """table_row of data/q3_scores_<size>.json (export of the score of that size's forecast: the
    pre-declared scorer at 1.7B, a script importing its functions at 4B), or None. The export must name
    the original forecast artifact of data/frozen_<size>/ (same SHA-256); a mismatch raises."""
    path = Path(root) / 'data' / f'q3_scores_{size}.json'
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    manifest = frozen_manifest(root, size)
    assert doc.get('target') == size and manifest is not None, path.name
    assert doc.get('frozen_sha256') == manifest['original']['sha256'], f'{path.name}: not the frozen artifact'
    return doc['table_row']


def build_static(root):
    """Q3 scoring table: a size's row comes only from data/q3_scores_<size>.json, written after all
    of its target runs completed by a separate scoring analysis; every other cell is '--'.
    Not part of OUTPUTS."""
    groups = [('Cost MAPE', ['Pred.', 'Linear', 'Cond.']), ('Max APE', ['Pred.']), ('Speedup MAE', ['Pred.', 'Linear']),
              ('Spearman', ['Pred.', 'Linear']), ('Idle MAE', ['Pred.']), ('Mem.\\ APE', ['Pred.'])]
    lines = [r'\begin{tabular}{l' + 'r' * 10 + '}', r'\toprule'] + header(groups, ('Target',)) + [r'\midrule']
    for z in LARGER:
        row = load_q3_scores(root, z) or {}
        cells = [DASH if num(row.get(k)) is None else f.format(num(row[k])) for k, f in Q3_COLUMNS]
        lines.append(' & '.join([z.upper()] + cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    write(Path(root) / 'tables/q3_scores.tex', lines)


if __name__ == '__main__':
    here = Path(__file__).resolve().parents[1]
    present = build(here)
    build_static(here)
    for z, ok in present.items():
        if ok:
            print(f'{z}: frozen forecast verified (bundled {frozen_manifest(here, z)["sha256"][frozen_manifest(here, z)["prediction_file"]][:16]}...)')
        else:
            print(f'{z}: no frozen forecast; forecast and measured cells stay "--"')
