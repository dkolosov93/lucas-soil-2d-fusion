# 2D representation of vis–NIR and MIR soil spectra (LUCAS)

Code for the article "Two-Dimensional Representation of Visible–Near-Infrared and Mid-Infrared Spectra
for Soil Parameter Estimation with Convolutional Neural Networks".

The code predicts eight soil laboratory parameters (N, P, K, OC, pH, CEC, clay and CaCO3) from the
vis–NIR and MIR spectra of 589 LUCAS 2009 topsoil samples. The two spectra are combined in one image,
either by their outer product (OP) or by a sum of logarithms (LOG), and the image is the input of a
ResNet-18. The 2D representations are compared with 1D feature vectors (PLSR, SVR, RF, XGB, GPR, DNN
and 1D-CNN) and with a bilinear fusion network (BFN) on the same cross-validation folds.

## Install

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The spectra are not redistributed here. See [dataset/README.md](dataset/README.md)
for where to obtain them and where to put the files.

## Run

All commands run from the repository root.

```bash
# training (resumable)
python training_code/run_all.py merge       # merge the LUCAS tables
python training_code/run_all.py classical   # 1D regressors, CPU
python training_code/run_all.py deep        # ResNet-18 on OP and LOG, DNN, 1D-CNN
python training_code/run_all.py bfn         # bilinear fusion network

# evaluation
python eval_code/make_tables.py
python eval_code/make_figure_spectra.py
python eval_code/model_size.py
```

Add `--quick` to the `run_all.py` commands for a smoke test. All settings are in
`training_code/fusion/config.py`. The results in the article were produced with Python 3.11, seeds 42–44;
the deep models were trained on an NVIDIA A100 GPU.

## Layout

```
dataset/          data description (the CSV files go here)
training_code/
  run_all.py          steps: merge, classical, deep, bfn
  fusion/             data loading, 2D representations, networks, OSSL pretraining, regressors, statistics
eval_code/            tables, spectra figure and model size (see eval_code/README.md)
```

## Citation

Two-Dimensional Representation of Visible–Near-Infrared and Mid-Infrared Spectra for Soil Parameter
Estimation with Convolutional Neural Networks. Manuscript prepared for Electronics (MDPI).

## Licence

Apache License 2.0, see [LICENSE](LICENSE).
