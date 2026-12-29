# Evaluation

Run these after training. Everything is saved in `results/`.

- `make_tables.py`: all result tables, the significance tests and Table S1 (`summary.csv`)
- `make_figure_spectra.py`: Figure 3
- `model_size.py`: parameters and MACs of the networks (needs no results)

| Article | File in `results/tables/` |
|---|---|
| Table 2 | `tab_descriptive_rows.tex` |
| Table 4 (R²) | `tab_2d1d_rows.tex` |
| Table 5 (RMSE) | `tab_2d1d_rmse_rows.tex` |
| Table 6 (MAE) | `tab_2d1d_mae_rows.tex` |
| Table A2 | `tab_2d1d_tests_rows.tex` |
| Table A3 (BFN) | `tab_bfn_rows.tex` |
| Table A4 | `tab_r2_single_rows.tex` |
