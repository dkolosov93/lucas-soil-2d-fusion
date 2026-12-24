# Evaluation code

Run from the repository root after training (`results/raw/` filled by `training_code/run_all.py`).
`model_size.py` needs no results.

| Script | What it does | Output |
|---|---|---|
| `make_tables.py` | mean metrics over the test folds, corrected paired t-tests with Holm correction, table rows | `results/tables/`, `results/summary.csv`, `results/tests.csv` |
| `make_figure_spectra.py` | mean spectra of the 589 samples | `results/figures/fig_spectra_ab.png` |
| `model_size.py` | parameters, weight size and MACs of the networks | stdout |

## Paper tables and figures

All paths are relative to `results/`.

| Paper | File |
|---|---|
| Table 2 (soil parameters) | `tables/tab_descriptive_rows.tex` |
| Table 4 (R², 2D and 1D) | `tables/tab_2d1d_rows.tex` |
| Table 5 (RMSE) | `tables/tab_2d1d_rmse_rows.tex` |
| Table 6 (MAE) | `tables/tab_2d1d_mae_rows.tex` |
| Table A2 (single spectral ranges) | `tables/tab_r2_single_rows.tex` |
| Table A3 (paired differences) | `tables/tab_2d1d_tests_rows.tex` |
| Table A4 (GPR and BFN) | `tables/tab_bfn_rows.tex` |
| Table S1 (all metrics) | `summary.csv` |
| Figure 3 (spectra) | `figures/fig_spectra_ab.png` |

Tables 1, 3 and A1 are text, and Figures 1 and 2 are drawings.
