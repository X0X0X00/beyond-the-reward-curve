# Paper data and scripts

This folder rebuilds the paper's generated tables (`tables/*.tex`) and figures (`figures/*.pdf`) from the measured per-run data in `data/`. It runs offline on a CPU; no GPU, network access or training outputs are needed. The paper's appendix (Table "Files") summarizes the main data files. The dedicated-GPU ablation (`tables/ablation_pairs.tex`, `tables/ablation_summary.tex`, `figures/ablation_dedicated.pdf`) is rebuilt from `data/ablation_dedicated_pairs.csv` and `data/ablation_dedicated.json`. These come from `scripts/ablation_dedicated.py`, which also needs the per-step logs of the 12 dedicated-GPU runs; those logs are not bundled. The idle-removal bound (`figures/idle_upper_bound.pdf` and its table) is rebuilt from `data/idle_bound_runs.json`.

## Environment

Python 3.14 with the pinned packages:

```bash
pip install -r scripts/requirements.txt   # matplotlib 3.11.2, numpy 2.5.4, pandas 3.0.6
pip install pymupdf                       # tested with 2.2; the fig_*.py scripts use it to check each figure's printed width
```

## Rebuild

Run from this folder:

```bash
python scripts/build_results.py            # 0.6B tables and figures, plus the other generated tables
python scripts/build_frozen_forecast.py    # 1.7B forecast CSV and cross-size tables
python scripts/size_tables.py              # live and cross-size tables (standard library only)

python -I -B scripts/fig_teaser.py                 # figures/teaser.pdf
python -I -B scripts/fig_idle_vs_speedup.py        # figures/idle_vs_speedup.pdf
python -I -B scripts/fig_forecast_vs_measured.py   # figures/forecast_vs_measured.pdf
python -I -B scripts/fig_cross_size_cost.py        # figures/cross_size_cost.pdf
python -I -B scripts/fig_forecast_phase_error.py   # figures/forecast_phase_error.pdf

python -I scripts/fig_ablation_dedicated.py --pairs data/ablation_dedicated_pairs.csv --summary data/ablation_dedicated.json --out .
                                                   # figures/ablation_dedicated.pdf, tables/ablation_*.tex
python -I scripts/fig_idle_bound.py data/idle_bound_runs.json figures
                                                   # figures/idle_upper_bound.pdf and the rows of the idle-bound table
```

The `fig_*.py` scripts share `scripts/fig_style.py` (style, colours and hash-checked loaders) and also write every plotted value to `data/fig_values/<name>.csv`. With the pinned versions, a rebuild reproduces the tables byte for byte and the figures visually (figure PDFs carry no creation date; their bytes can still differ across platforms).

## Checks

- `data/manifest.json` records the SHA-256 of the seven 0.6B inputs, and `data/frozen_1.7b/manifest.json` and `data/frozen_4b/manifest.json` those of the forecast files; the scripts check them before use. `data/live_progress.json` (1.7B and 4B runs) and `data/q3_scores_*.json` are not hash-listed; each `q3_scores` file is checked to name its forecast's original SHA-256.
- `data/frozen_1.7b/` is the 1.7B forecast, fitted on 0.6B before any 1.7B run. `data/frozen_4b/` is the 4B forecast, fitted on 0.6B and 1.7B before any 4B measurement was available. Server path prefixes and a few internal notes inside their strings are replaced (placeholders such as `<code>/` and `<out>/`); keys and numbers are unchanged. Each manifest records the SHA-256 of the original file, which the authors keep and can provide on request.
