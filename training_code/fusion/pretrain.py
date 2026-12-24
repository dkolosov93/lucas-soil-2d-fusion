"""Supervised pretraining on the Open Soil Spectral Library (paired vis-NIR and MIR spectra, LUCAS excluded).

The spectra are interpolated to the LUCAS bands and processed exactly like the LUCAS spectra. The
networks are trained on the same eight parameters; the weights initialise the cross-validated models."""
from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import data as data_mod
from .config import Config

log = logging.getLogger(__name__)

KEYS = ("id.layer_uuid_txt", "id.layer_uuid_c", "id.layer_local_c")
# property name -> prefix of the OSSL column (the column with most values outside LUCAS is used)
PREFIX = {"N": "n.tot_", "P": "p.ext_", "K": "k.ext_", "OC": "oc_", "pH": "ph.h2o_", "CEC": "cec_",
          "clay": "clay.tot_", "CaCO3": "caco3_"}


def checkpoint_path(cfg: Config, spec: dict) -> Path:
    prior = "__prior" if spec["prior"] else ""
    return Path(cfg.out_dir) / "pretrained" / f"{spec['model']}__{spec['input']}{prior}__s{spec['cv_seed']}.pt"


def _read(path: Path, prefix: str | None) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in header if (prefix and c.startswith(prefix)) or c in KEYS
            or "dataset.code" in c]
    return pd.read_csv(path, usecols=cols, dtype={c: str for c in cols if c in KEYS or "dataset" in c},
                       low_memory=False)


def _on_grid(df: pd.DataFrame, prefix: str, pos_target: np.ndarray) -> np.ndarray:
    """Spectra interpolated to the LUCAS band positions (absorbance or reflectance as stored)."""
    cols = sorted([c for c in df.columns if c.startswith(prefix)], key=data_mod.band_position)
    pos = np.array([data_mod.band_position(c) for c in cols])
    X = df[cols].to_numpy(dtype=float)
    lo, hi = pos_target.min(), pos_target.max()
    if pos.min() > lo + 5 or pos.max() < hi - 5:
        log.warning("%s: external range %.0f-%.0f does not cover %.0f-%.0f", prefix, pos.min(), pos.max(), lo, hi)
    out = np.full((len(X), len(pos_target)), np.nan)
    for i, row in enumerate(X):
        ok = np.isfinite(row)
        if ok.sum() > 0.95 * len(row):
            out[i] = np.interp(pos_target, pos[ok], row[ok])
    return out


def prepare_external(cfg: Config, log_abs: bool) -> dict:
    """v, m (n x H) and the targets (n x 8, LUCAS units, NaN = missing) of the non-LUCAS OSSL pairs."""
    path = Path(cfg.out_dir) / "cache" / f"ossl_pairs{'_log' if log_abs else ''}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    ds = data_mod.load(cfg)
    pos_v, pos_m = ds["absorbance"]["VNIR"][1], ds["absorbance"]["MIR"][1]
    d = Path(cfg.data_dir)
    lab = _read(d / cfg.pretrain_files["lab"], None)
    lab_all = pd.read_csv(d / cfg.pretrain_files["lab"], nrows=0).columns
    key = next(k for k in KEYS if k in lab.columns)
    cols = {}
    for t, pre in PREFIX.items():
        unit = cfg.targets[t][0].rsplit("_", 1)[1]          # same unit as the LUCAS column
        cand = [c for c in lab_all if c.startswith(pre) and c.rsplit("_", 1)[1] == unit]
        if cand:
            cols[t] = cand
    lab = pd.read_csv(d / cfg.pretrain_files["lab"], usecols=[key] + [c for v in cols.values() for c in v]
                      + [c for c in lab_all if "dataset.code" in c], dtype={key: str}, low_memory=False)
    vis = _read(d / cfg.pretrain_files["visnir"], "scan_visnir.")
    mir = _read(d / cfg.pretrain_files["mir"], "scan_mir.")
    for name, df in (("lab", lab), ("visnir", vis), ("mir", mir)):
        log.info("OSSL %s: %d rows x %d columns", name, *df.shape)
    lucas = lambda df: df.filter(like="dataset.code").astype(str).apply(  # noqa: E731
        lambda s: s.str.contains("LUCAS", case=False, na=False)).any(axis=1)
    frames = [df.filter(like="dataset.code").iloc[:, :1].set_axis(["code"], axis=1).assign(k=df[key])
              for df in (vis, mir) if df.filter(like="dataset.code").shape[1]]
    codes = pd.concat(frames).drop_duplicates("k") if frames else pd.DataFrame(columns=["code", "k"])
    vis = vis[~lucas(vis)].groupby(key).mean(numeric_only=True)
    mir = mir[~lucas(mir)].groupby(key).mean(numeric_only=True)
    lab = lab.drop_duplicates(key).set_index(key)
    if not any("dataset.code" in c for df in (lab, vis, mir) for c in df.columns):
        raise KeyError("no dataset code column in the OSSL files: LUCAS rows cannot be excluded")
    lab = lab[~lucas(lab)]
    common = sorted(set(lab.index) & set(vis.index) & set(mir.index))
    log.info("non-LUCAS samples with vis-NIR, MIR and lab data: %d (%s)", len(common),
             codes.set_index("k").reindex(common)["code"].value_counts().to_dict() if len(codes) else "?")
    A_v = _on_grid(vis.loc[common], "scan_visnir.", pos_v)
    A_m = _on_grid(mir.loc[common], "scan_mir.", pos_m)
    pct = np.nanmax(A_v, axis=1) > 1.5               # rows with reflectance stored in percent
    log.info("vis-NIR rows in percent reflectance: %d", int(pct.sum()))
    A_v[pct] = A_v[pct] / 100.0
    A_v = np.log10(1.0 / np.clip(A_v, 1e-6, None))
    ok = np.isfinite(A_v).all(1) & np.isfinite(A_m).all(1)
    Y = np.full((len(common), len(cfg.targets)), np.nan)
    for k, (t, (_col, factor, _unit, _tf)) in enumerate(cfg.targets.items()):
        if t not in cols:
            log.warning("no OSSL column for %s", t)
            continue
        best = max(cols[t], key=lambda c: lab.loc[common, c].notna().sum())
        y = pd.to_numeric(lab.loc[common, best], errors="coerce").to_numpy() * factor
        Y[:, k] = np.where(y >= 0, y, np.nan) if t != "pH" else y
        log.info("pretraining target %s <- %s (%d values)", t, best, int(np.isfinite(Y[:, k]).sum()))
    keep = ok & np.isfinite(Y).any(1)
    ext = {"absorbance": {"VNIR": (A_v[keep], pos_v), "MIR": (A_m[keep], pos_m)}}
    v, m = data_mod.resampled(ext, cfg.img_size, log=log_abs)
    out = {"v": v, "m": m, "Y": Y[keep]}
    with data_mod.finished_file(path) as tmp:
        np.savez(tmp, **out)
    log.info("external pretraining set: %d samples", len(v))
    return out


def pretrain_job(cfg: Config, spec: dict, device_name: str, threads: int) -> str:
    path = checkpoint_path(cfg, spec)
    if path.exists():
        return f"{path.stem}: already done"
    import torch
    from .networks import build_model
    from .prior import cross_fitted_prior
    from .training import TargetScaler, get_device, seed_everything, train
    torch.set_num_threads(max(1, threads))
    ext = prepare_external(cfg, spec["input"] == "log")
    v, m, seed = ext["v"], ext["m"], spec["cv_seed"]
    scaler = TargetScaler([t[3] for t in cfg.targets.values()]).fit(ext["Y"])
    S = scaler.transform(ext["Y"])
    device = get_device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True
    pcfg = replace(cfg, epochs=cfg.pretrain_epochs, patience=cfg.pretrain_patience,
                   batch_size=cfg.pretrain_batch, val_fraction=cfg.pretrain_val_fraction)
    seed_everything(seed)
    model = build_model(spec, len(cfg.targets), cfg)
    if spec["prior"]:                # ridge instead of GPR: a GPR on this many samples is too expensive
        z = np.hstack([v, m])
        prior, _ = cross_fitted_prior("ridge", z, S, z[:1], cfg, seed)
        m = np.hstack([m, prior]).astype(np.float32)
        S = S - prior * np.isin(list(cfg.targets), cfg.residual_targets).astype(np.float32)
    model, hist = train(model, v, m, S, pcfg, seed, device, cfg.pretrain_lr)
    if hist["best_epoch"] < 1:
        raise RuntimeError(f"{path.stem}: pretraining diverged")
    with data_mod.finished_file(path) as tmp:
        torch.save({k: t.cpu() for k, t in model.state_dict().items()}, tmp)
    path.with_suffix(".json").write_text(json.dumps({**hist, "n": len(v)}, default=float))
    return f"{path.stem}: {hist}"


def run(cfg: Config, specs: list[dict]) -> None:
    """Pretrain every network that the given experiments start from (once each)."""
    from .experiments import parallel_plan
    specs = list({checkpoint_path(cfg, s): s for s in specs if s["ossl"]}.values())
    for log_abs in sorted({s["input"] == "log" for s in specs}):   # once, before the parallel jobs
        prepare_external(cfg, log_abs)
    _, threads, device, n_gpu = parallel_plan(cfg, deep=True)
    jobs = [delayed(pretrain_job)(cfg, s, f"cuda:{i % n_gpu}" if n_gpu else device, threads)
            for i, s in enumerate(specs)]
    for line in Parallel(n_jobs=max(1, min(len(specs), n_gpu or 1)))(jobs):
        log.info(line)
