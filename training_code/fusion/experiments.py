"""Repeated cross-validation of every model.

One deep job is one network x repeat x fold (the network predicts all parameters); one classical job
is one regressor x input x repeat x fold (one fit per parameter). Each job writes its own CSV files,
so a run can be stopped and started again: finished jobs are skipped."""
from __future__ import annotations

import json
import logging
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

from . import data as data_mod
from .config import CLASSICAL, CLASSICAL_INPUTS, DERIVATIVE_INPUTS, Config
from .metrics import regression_metrics

log = logging.getLogger(__name__)

SPEC_FIELDS = ["tag", "model", "input", "ossl", "prior", "cv_seed"]


# ------------------------------------------------------------------------- experiments
def make_spec(tag: str, model: str, rep: str, cfg: Config, ossl: bool = False, prior: bool = False,
              cv_seed: int | None = None, seed_offset: int = 0) -> dict:
    """cv_seed sets the splits and the training seeds; seed_offset shifts the training seeds only."""
    return {"tag": tag, "model": model, "input": rep, "ossl": ossl, "prior": prior,
            "cv_seed": cfg.seed if cv_seed is None else cv_seed, "seed_offset": seed_offset}


def deep_specs(cfg: Config) -> list[dict]:
    """ResNet-18 on the OP and LOG images, with and without OSSL pretraining; DNN and 1D-CNN on z."""
    return [make_spec("resnet18_op", "ResNet-18", "op", cfg), make_spec("resnet18_log", "ResNet-18", "log", cfg),
            make_spec("resnet18_op_ossl", "ResNet-18", "op", cfg, ossl=True),
            make_spec("resnet18_log_ossl", "ResNet-18", "log", cfg, ossl=True),
            make_spec("dnn_z", "DNN", "z", cfg), make_spec("cnn1d_z", "1D-CNN", "z", cfg)]


def bfn_specs(cfg: Config) -> list[dict]:
    """The bilinear fusion network and its variants."""
    return [make_spec("bfn", "BFN", "vm", cfg, ossl=True, prior=True),
            make_spec("bfn_no_prior", "BFN", "vm", cfg, ossl=True),
            make_spec("bfn_no_pretraining", "BFN", "vm", cfg, prior=True),
            make_spec("bfn_second_seed", "BFN", "vm", cfg, ossl=True, prior=True, seed_offset=1),
            make_spec("bfn_new_splits", "BFN", "vm", cfg, ossl=True, prior=True, cv_seed=cfg.new_split_seed)]


def classical_specs(cfg: Config) -> list[dict]:
    specs = [make_spec(f"{m.lower()}_{i}", m, i, cfg) for m in CLASSICAL for i in CLASSICAL_INPUTS]
    specs += [make_spec(f"gpr_{i}", "GPR", i, cfg) for i in DERIVATIVE_INPUTS]
    return specs + [make_spec("gpr_z_sg_new_splits", "GPR", "z_sg", cfg, cv_seed=cfg.new_split_seed)]


def outer_splits(n: int, cfg: Config, seed: int):
    """Outer folds of one repeat, identical for every model with the same seed."""
    return list(KFold(cfg.folds, shuffle=True, random_state=seed).split(np.arange(n)))


# -------------------------------------------------------------------------------- jobs
def _paths(cfg: Config, spec: dict, repeat: int, fold: int) -> tuple[Path, Path]:
    raw = Path(cfg.out_dir) / "raw"
    name = f"{spec['tag']}__r{repeat}__f{fold}.csv"
    return raw / f"metrics__{name}", raw / f"predictions__{name}.gz"


def _save(paths: tuple[Path, Path], rows: list[dict], preds: list[pd.DataFrame]) -> None:
    with data_mod.finished_file(paths[1]) as tmp:
        pd.concat(preds, ignore_index=True).to_csv(tmp, index=False)
    with data_mod.finished_file(paths[0]) as tmp:           # written last: marks the job as done
        pd.DataFrame(rows).to_csv(tmp, index=False)


def _row(spec: dict, repeat: int, fold: int, target: str, y: np.ndarray, p: np.ndarray, params: dict) -> dict:
    return {**{f: spec[f] for f in SPEC_FIELDS}, "repeat": repeat, "fold": fold, "target": target,
            "n_test": len(y), "params": json.dumps(params, default=str), **regression_metrics(y, p)}


def run_deep_job(cfg: Config, spec: dict, repeat: int, fold: int, threads: int, device_name: str) -> str:
    paths = _paths(cfg, spec, repeat, fold)
    if paths[0].exists():
        return f"{paths[0].stem}: already done"
    warnings.filterwarnings("ignore")
    import torch
    from .networks import build_model, with_derivatives
    from .pretrain import checkpoint_path
    from .prior import cross_fitted_prior
    from .training import TargetScaler, get_device, predict, seed_everything, train
    torch.set_num_threads(max(1, threads))
    ds = data_mod.load(cfg)
    v, m = data_mod.resampled(ds, cfg.img_size, log=spec["input"] == "log")
    Y, names = data_mod.target_matrix(ds, cfg), list(cfg.targets)
    tr, te = outer_splits(len(v), cfg, spec["cv_seed"] + repeat)[fold]
    seed = spec["cv_seed"] + 1000 * repeat + fold + spec["seed_offset"]
    scaler = TargetScaler([t[3] for t in cfg.targets.values()]).fit(Y[tr])
    S_tr, prior_te = scaler.transform(Y[tr]), 0.0
    device = get_device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True
    if spec["prior"]:                # GPR predictions enter the network as extra columns of m
        x = np.hstack([with_derivatives(v, cfg), with_derivatives(m, cfg)])
        B = np.zeros((len(v), len(names)), np.float32)
        B[tr], B[te] = cross_fitted_prior("gpr", x[tr], S_tr, x[te], cfg, seed)
        m = np.hstack([m, B]).astype(np.float32)
        alpha = np.isin(names, cfg.residual_targets).astype(np.float32)
        S_tr, prior_te = S_tr - B[tr] * alpha, B[te] * alpha
    best = None
    for lr in (cfg.bfn_lr_grid if spec["model"] == "BFN" else cfg.lr_grid):
        seed_everything(seed)        # the same initial weights and validation split for every rate
        model = build_model(spec, len(names), cfg)
        if spec["ossl"]:
            model.load_state_dict(torch.load(checkpoint_path(cfg, spec), map_location="cpu", weights_only=True))
        model, hist = train(model, v[tr], m[tr], S_tr, cfg, seed, device, lr)
        if best is None or hist["best_val_loss"] < best[1]["best_val_loss"]:
            best = (model, hist, lr)
    model, hist, lr = best
    P = scaler.inverse(predict(model, v[te], m[te], device) + prior_te)
    if hist["best_epoch"] < 1 or not np.isfinite(P).all():
        raise RuntimeError(f"{paths[0].stem}: training diverged")
    ids, rows, preds = ds["meta"]["id"].to_numpy(), [], []
    for k, t in enumerate(names):
        ok = ~np.isnan(Y[te, k])
        rows.append(_row(spec, repeat, fold, t, Y[te, k][ok], P[ok, k], {"lr": lr, "epochs": hist["epochs"]}))
        preds.append(pd.DataFrame({"id": ids[te][ok], "target": t, "y_true": Y[te, k][ok], "y_pred": P[ok, k]}))
    _save(paths, rows, preds)
    return f"{paths[0].stem}: done"


def run_classical_job(cfg: Config, spec: dict, repeat: int, fold: int, threads: int) -> str:
    paths = _paths(cfg, spec, repeat, fold)
    if paths[0].exists():
        return f"{paths[0].stem}: already done"
    warnings.filterwarnings("ignore")
    from threadpoolctl import threadpool_limits

    from . import classical
    ds = data_mod.load(cfg)
    X_all = data_mod.inputs_1d(ds, cfg)[spec["input"].removesuffix("_fs")]
    Y, ids = data_mod.target_matrix(ds, cfg), ds["meta"]["id"].to_numpy()
    tr, te = outer_splits(len(X_all), cfg, spec["cv_seed"] + repeat)[fold]
    seed = spec["cv_seed"] + 1000 * repeat + fold
    rows, preds = [], []
    with threadpool_limits(limits=max(1, threads)):
        for k, t in enumerate(cfg.targets):
            y = Y[:, k]
            tr_k, te_k = tr[~np.isnan(y[tr])], te[~np.isnan(y[te])]
            forward, inverse = data_mod.transform_pair(cfg.targets[t][3])
            X = X_all
            if spec["input"].endswith("_fs"):        # selected on the training fold only
                X = X_all[:, classical.lasso_support(X_all[tr_k], forward(y[tr_k]), cfg.fs_max, seed)]
            est, params = classical.fit(spec["model"], X[tr_k], forward(y[tr_k]), cfg, seed, threads)
            p = np.clip(inverse(est.predict(X[te_k])), np.min(y[tr_k]), np.max(y[tr_k]))
            rows.append(_row(spec, repeat, fold, t, y[te_k], p, {**params, "n_features": X.shape[1]}))
            preds.append(pd.DataFrame({"id": ids[te_k], "target": t, "y_true": y[te_k], "y_pred": p}))
    _save(paths, rows, preds)
    return f"{paths[0].stem}: done"


# ----------------------------------------------------------------------------- runners
def parallel_plan(cfg: Config, deep: bool) -> tuple[int, int, str, int]:
    """Parallel jobs, threads per job, device and number of GPUs."""
    cpus, device, n_gpu = os.cpu_count() or 1, "cpu", 0
    if deep:
        from .training import get_device
        device = get_device(cfg.device).type
        if device == "cuda":
            import torch
            n_gpu = torch.cuda.device_count()
    n_jobs = cfg.n_jobs or n_gpu or max(1, cpus // (cfg.threads or (8 if deep else 1)))
    return n_jobs, cfg.threads or max(1, cpus // n_jobs), device, n_gpu


def run_deep(cfg: Config, specs: list[dict]) -> None:
    from . import pretrain
    data_mod.load(cfg)
    if any(s["model"] == "ResNet-18" for s in specs):       # download once, before the parallel jobs
        from torchvision.models import ResNet18_Weights
        ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False)
    if any(s["ossl"] for s in specs):
        pretrain.run(cfg, specs)
    n_jobs, threads, device, n_gpu = parallel_plan(cfg, deep=True)
    work = [(s, r, f) for s in specs for r in range(cfg.repeats) for f in range(cfg.folds)]
    Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(run_deep_job)(cfg, s, r, f, threads, f"cuda:{i % n_gpu}" if n_gpu else device)
        for i, (s, r, f) in enumerate(work))


def run_classical(cfg: Config) -> None:
    data_mod.load(cfg)
    n_jobs, threads, _, _ = parallel_plan(cfg, deep=False)
    Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(run_classical_job)(cfg, s, r, f, threads)
        for s in classical_specs(cfg) for r in range(cfg.repeats) for f in range(cfg.folds))
