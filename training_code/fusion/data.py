"""Merge the OSSL LUCAS tables on the sample ID and prepare the spectra and targets."""
from __future__ import annotations

import contextlib
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import Config
from .representations import area_resample_matrix, snv_np

KEY = "id.layer_local_c"      # sample ID shared by the four files
SCAN_KEY = "id.scan_local_c"  # scan ID in the spectra files
log = logging.getLogger(__name__)


@contextlib.contextmanager
def finished_file(path: Path):
    """Write to a temporary file and rename it, so that an interrupted run leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp_{path.name}")
    yield tmp
    os.replace(tmp, path)


# --------------------------------------------------------------------------- reading
def find_file(data_dir: Path, name: str) -> Path:
    """The file as named, or with .gz added."""
    for candidate in (Path(data_dir) / name, Path(data_dir) / f"{name}.gz"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{name} (or {name}.gz) not found in {Path(data_dir).resolve()}")


def read_ossl(path: Path) -> pd.DataFrame:
    """Read one OSSL table. IDs stay text: 2015.34043240 would lose its last zero as a number."""
    header = pd.read_csv(path, nrows=0).columns
    dtypes = {c: str for c in (KEY, SCAN_KEY) if c in header}
    df = pd.read_csv(path, dtype=dtypes, na_values=["NA"], low_memory=False)
    if KEY not in df.columns:
        raise ValueError(f"{path.name} has no column {KEY}")
    df[KEY] = df[KEY].astype(str).str.strip()
    return df


def one_row_per_sample(spec: pd.DataFrame, cols: list[str], name: str) -> tuple[pd.DataFrame, pd.Series]:
    """Average repeated scans of the same sample (same ID on several rows)."""
    values = spec[[KEY] + cols].copy()
    values[cols] = values[cols].apply(pd.to_numeric, errors="coerce")
    groups = values.groupby(KEY, sort=False)
    counts = groups.size()
    if (counts > 1).any():
        log.info("%s: %d samples have more than one scan (up to %d); their spectra are averaged",
                 name, int((counts > 1).sum()), int(counts.max()))
    return groups[cols].mean(), counts


# ---------------------------------------------------------------------------- merging
def merge_files(cfg: Config) -> pd.DataFrame:
    """Keep only the samples whose ID is in all four files, aligned row by row."""
    paths = {k: find_file(cfg.data_dir, v) for k, v in cfg.lucas_files.items()}
    tables = {k: read_ossl(p) for k, p in paths.items()}
    for k, df in tables.items():
        log.info("read %s: %d rows x %d columns", paths[k].name, *df.shape)

    for k in ("lab", "site"):
        repeated = int(tables[k][KEY].duplicated().sum())
        if repeated:
            raise ValueError(f"{paths[k].name} has {repeated} repeated {KEY} values")

    mir_cols = [c for c in tables["mir"].columns if c.startswith("scan_mir.")]
    vis_cols = [c for c in tables["visnir"].columns if c.startswith("scan_visnir.")]
    if not mir_cols or not vis_cols:
        raise ValueError("no spectral columns found (expected names like scan_mir.628_abs and "
                         "scan_visnir.400_ref)")
    mir, n_mir = one_row_per_sample(tables["mir"], mir_cols, "MIR")
    vis, n_vis = one_row_per_sample(tables["visnir"], vis_cols, "vis-NIR")
    lab = tables["lab"].set_index(KEY)
    site = tables["site"].set_index(KEY)

    common = sorted(set(mir.index) & set(vis.index) & set(lab.index) & set(site.index))
    log.info("IDs in all four files: %d (MIR %d, vis-NIR %d, lab %d, site %d)",
             len(common), len(mir), len(vis), len(lab), len(site))
    if not common:
        raise ValueError("no sample ID is present in all four files")

    lab_cols = [c for c in lab.columns if c not in site.columns]
    merged = pd.concat(
        [site.loc[common], lab.loc[common, lab_cols],
         n_mir.loc[common].rename("n_scans_mir"), n_vis.loc[common].rename("n_scans_visnir"),
         mir.loc[common], vis.loc[common]], axis=1)
    merged.index.name = KEY
    return merged.reset_index()


# ----------------------------------------------------------------------- spectra
def band_position(col: str) -> float:
    """scan_mir.628_abs -> 628; scan_visnir.400_ref -> 400."""
    return float(col.split(".")[1].split("_")[0])


def _fill_gaps(X: np.ndarray, positions: np.ndarray, block: str) -> np.ndarray:
    """Interpolate isolated missing values along the spectrum (rare; logged)."""
    missing = np.isnan(X)
    if not missing.any():
        return X
    log.warning("%s: %d missing spectral values in %d samples are interpolated",
                block, int(missing.sum()), int(missing.any(axis=1).sum()))
    X = X.copy()
    for i in np.flatnonzero(missing.any(axis=1)):
        ok = ~missing[i]
        if ok.sum() < 2:
            raise ValueError(f"{block}: sample {i} has almost no spectral values")
        X[i, ~ok] = np.interp(positions[~ok], positions[ok], X[i, ok])
    return X


def absorbance_block(df: pd.DataFrame, prefix: str, block: str):
    """Absorbance spectra in increasing wavelength / wavenumber order, and the band positions."""
    cols = sorted([c for c in df.columns if c.startswith(prefix)], key=band_position)
    empty = [c for c in cols if df[c].isna().all()]
    if empty:
        log.info("%s: %d bands without any value are dropped", block, len(empty))
        cols = [c for c in cols if c not in empty]
    positions = np.array([band_position(c) for c in cols])
    X = _fill_gaps(df[cols].to_numpy(dtype=float), positions, block)
    if block == "VNIR":                       # reflectance R -> absorbance log10(1/R)
        X = np.log10(1.0 / np.clip(X, 1e-6, None))
    return X, positions


def build_dataset(merged: pd.DataFrame, cfg: Config) -> dict:
    """Targets in LUCAS units, absorbance spectra and sample metadata."""
    missing = [col for col, *_ in cfg.targets.values() if col not in merged.columns]
    if missing:
        raise KeyError(f"target columns not found in the soillab file: {missing}")
    targets = pd.DataFrame(index=merged.index)
    for name, (col, factor, _unit, _tf) in cfg.targets.items():
        targets[name] = pd.to_numeric(merged[col], errors="coerce") * factor

    # Samples with clay, silt and sand all recorded as 0 have no texture measurement.
    tex = list(cfg.texture_columns)
    if all(c in merged.columns for c in tex):
        no_texture = merged[tex].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1) == 0
        for name, (col, *_rest) in cfg.targets.items():
            if col in tex:
                targets.loc[no_texture, name] = np.nan
        log.info("texture not measured (all fractions 0) for %d samples: set to missing",
                 int(no_texture.sum()))

    if "P" in targets:
        below = targets["P"] == 0
        targets.loc[below, "P"] = cfg.p_below_lod_value
        log.info("P below the detection limit (recorded 0) for %d samples: set to %g mg/kg",
                 int(below.sum()), cfg.p_below_lod_value)

    vnir, vnir_pos = absorbance_block(merged, "scan_visnir.", "VNIR")
    mir, mir_pos = absorbance_block(merged, "scan_mir.", "MIR")
    country = merged["loc.country_src_txt"] if "loc.country_src_txt" in merged.columns \
        else pd.Series(["unknown"] * len(merged))
    meta = pd.DataFrame({"id": merged[KEY].astype(str).to_numpy(),
                         "country": country.fillna("unknown").astype(str).to_numpy()})
    return {"targets": targets.reset_index(drop=True),
            "absorbance": {"VNIR": (vnir.astype(np.float64), vnir_pos),
                           "MIR": (mir.astype(np.float64), mir_pos)},
            "meta": meta}


# ------------------------------------------------------------------- model inputs
def resampled(ds: dict, size: int, log: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Area-resampled and SNV-transformed spectra v and m (n x size, float32).

    log=True takes the logarithm before SNV (LOG representation)."""
    A_v, A_m = ds["absorbance"]["VNIR"][0], ds["absorbance"]["MIR"][0]
    v = A_v @ area_resample_matrix(A_v.shape[1], size).T
    m = A_m @ area_resample_matrix(A_m.shape[1], size).T
    if log:
        v, m = np.log(np.clip(v, 1e-6, None)), np.log(np.clip(m, 1e-6, None))
    v, m = snv_np(v), snv_np(m)
    return v.astype(np.float32), m.astype(np.float32)


def inputs_1d(ds: dict, cfg: Config) -> dict:
    """Inputs of the per-parameter regressors: v, m, z = [v; m], full resolution, and with derivatives."""
    from .networks import with_derivatives
    v, m = resampled(ds, cfg.img_size)
    full = np.hstack([snv_np(ds["absorbance"]["VNIR"][0]), snv_np(ds["absorbance"]["MIR"][0])])
    v_sg, m_sg = with_derivatives(v, cfg), with_derivatives(m, cfg)
    return {"v": v, "m": m, "z": np.hstack([v, m]), "full": full.astype(np.float32),
            "v_sg": v_sg, "m_sg": m_sg, "z_sg": np.hstack([v_sg, m_sg])}


def target_matrix(ds: dict, cfg: Config) -> np.ndarray:
    """n x T matrix of the targets in LUCAS units (NaN where missing), in cfg.targets order."""
    return ds["targets"][list(cfg.targets)].to_numpy(dtype=float)


def transform_pair(kind: str | None):
    """Forward and inverse target transform."""
    if kind == "log1p":
        return np.log1p, lambda z: np.clip(np.expm1(np.minimum(z, 50.0)), 0.0, None)
    return (lambda y: np.asarray(y, dtype=float)), (lambda z: np.asarray(z, dtype=float))


# ---------------------------------------------------------------------------- caching
def dataset_path(cfg: Config) -> Path:
    return Path(cfg.out_dir) / "cache" / "dataset.joblib"


def prepare(cfg: Config) -> dict:
    """Merge the files, write the merged CSV and cache the prepared dataset."""
    merged = merge_files(cfg)
    (Path(cfg.out_dir) / "data").mkdir(parents=True, exist_ok=True)
    merged.to_csv(Path(cfg.out_dir) / "data" / "merged_common_ids.csv", index=False)
    ds = build_dataset(merged, cfg)
    with finished_file(dataset_path(cfg)) as tmp:
        joblib.dump(ds, tmp)
    log.info("prepared dataset: %d samples; vis-NIR %d bands, MIR %d bands", len(ds["meta"]),
             ds["absorbance"]["VNIR"][0].shape[1], ds["absorbance"]["MIR"][0].shape[1])
    return ds


def load(cfg: Config) -> dict:
    path = dataset_path(cfg)
    if not path.exists():
        return prepare(cfg)
    return joblib.load(path)
