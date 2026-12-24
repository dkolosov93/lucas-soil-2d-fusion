"""Prior predictions of the BFN: GPR when fine-tuning on LUCAS, ridge regression when pretraining on the OSSL."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import classical


def _fit(kind: str, X: np.ndarray, y: np.ndarray, cfg, seed: int):
    if kind == "gpr":
        return classical.fit("GPR", X, y, cfg, seed)[0]
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15))).fit(X, y)


def cross_fitted_prior(kind: str, X_tr: np.ndarray, S_tr: np.ndarray, X_te: np.ndarray, cfg,
                       seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fitted predictions for the training samples and predictions for the test samples.

    S_tr holds the standardised targets (NaN = missing). Test samples are predicted by a model
    fitted on the whole training set, so they are never used for fitting."""
    oof = np.zeros_like(S_tr, dtype=np.float32)
    test = np.zeros((len(X_te), S_tr.shape[1]), np.float32)
    splitter = KFold(cfg.prior_folds, shuffle=True, random_state=seed)
    for k in range(S_tr.shape[1]):
        ok = np.flatnonzero(~np.isnan(S_tr[:, k]))
        if len(ok) < 2 * cfg.prior_folds:
            continue
        full = _fit(kind, X_tr[ok], S_tr[ok, k], cfg, seed)
        test[:, k] = np.ravel(full.predict(X_te))
        for a, b in splitter.split(ok):
            oof[ok[b], k] = np.ravel(_fit(kind, X_tr[ok[a]], S_tr[ok[a], k], cfg, seed).predict(X_tr[ok[b]]))
        missing = np.flatnonzero(np.isnan(S_tr[:, k]))
        if len(missing):
            oof[missing, k] = np.ravel(full.predict(X_tr[missing]))
    return oof, test
