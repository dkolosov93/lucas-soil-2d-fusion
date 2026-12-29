# Soil spectra as 2D images (LUCAS)

Code for our article "Two-Dimensional Representation of Visible–Near-Infrared and Mid-Infrared Spectra
for Soil Parameter Estimation with Convolutional Neural Networks".

We predict eight soil parameters from vis–NIR and MIR spectra. The two spectra are turned into one
image (OP or LOG) for a ResNet-18, and compared with the usual 1D models and a small fusion network (BFN).

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The spectra are not included. Download them as described in [dataset/README.md](dataset/README.md).

## Run

```bash
python training_code/run_all.py merge       # prepare the data
python training_code/run_all.py classical   # 1D models, CPU
python training_code/run_all.py deep        # ResNet-18, DNN and 1D-CNN
python training_code/run_all.py bfn         # fusion network

python eval_code/make_tables.py             # tables of the article
```

Add `--quick` to the training commands for a short test. If a run stops, start it again and it continues.
Settings are in `training_code/fusion/config.py`. We used seeds 42–44 and an NVIDIA A100 GPU.

## Licence

[Apache 2.0](LICENSE)
