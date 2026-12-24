"""Per-parameter regressors (PLSR, SVR, RF, XGB, GPR) and the LASSO feature selection."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LassoCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor


class PLSR(RegressorMixin, BaseEstimator):
    """PLS regression (scaled inputs) returning 1-D predictions."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        self.model_ = PLSRegression(n_components=min(self.n_components, X.shape[1]), scale=True).fit(X, y)
        return self

    def predict(self, X):
        return np.ravel(self.model_.predict(X))


def lasso_support(X: np.ndarray, y: np.ndarray, n_max: int, seed: int) -> np.ndarray:
    """Bands with non-zero LASSO coefficients (30 penalties, 3-fold CV), at most the n_max largest."""
    Xs = StandardScaler().fit_transform(X)
    a_max = max(np.abs(Xs.T @ (y - y.mean())).max() / len(y), 1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        coef = np.abs(LassoCV(alphas=np.logspace(np.log10(a_max), np.log10(a_max * 1e-3), 30),
                              cv=KFold(3, shuffle=True, random_state=seed), max_iter=5000, tol=1e-3,
                              selection="random", random_state=seed).fit(Xs, y).coef_)
    if not coef.any():   # everything shrunk to zero: rank the bands by correlation instead
        coef = np.abs(Xs.T @ (y - y.mean()))
    top = np.argsort(-coef)[:n_max]
    return np.sort(top[coef[top] > 0])


def make_model(name: str, n_features: int, cfg, seed: int, threads: int = 1):
    """Return (estimator, parameter grid or None)."""
    if name == "PLSR":
        return PLSR(), {"n_components": list(range(1, min(cfg.pls_max_components, n_features) + 1))}
    if name == "SVR":
        return (Pipeline([("scale", StandardScaler()), ("svr", SVR(kernel="rbf", gamma="scale"))]),
                {"svr__C": [1, 10, 100], "svr__epsilon": [0.01, 0.1]})
    if name == "RF":
        return (RandomForestRegressor(n_estimators=cfg.rf_trees, random_state=seed, n_jobs=threads),
                {"max_features": ["sqrt", 0.33], "min_samples_leaf": [1, 3]})
    if name == "XGB":
        return (XGBRegressor(n_estimators=cfg.xgb_trees, subsample=0.8, colsample_bytree=0.5,
                             tree_method="hist", random_state=seed, n_jobs=threads, verbosity=0),
                {"learning_rate": [0.03, 0.1], "max_depth": [3, 6]})
    if name == "GPR":
        kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.sqrt(n_features), (1e-2, 1e5))
                  + WhiteKernel(0.1, (1e-6, 10.0)))
        return (Pipeline([("scale", StandardScaler()),
                          ("gpr", GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                                           n_restarts_optimizer=2, random_state=seed))]),
                None)
    raise ValueError(f"unknown model {name}")


def fit(name: str, X: np.ndarray, y: np.ndarray, cfg, seed: int, threads: int = 1):
    """Fit one regressor, tuning its grid (if any) by inner cross-validation."""
    est, grid = make_model(name, X.shape[1], cfg, seed, threads)
    if grid:
        search = GridSearchCV(est, grid, scoring="neg_root_mean_squared_error", n_jobs=1, refit=True,
                              cv=KFold(cfg.inner_folds, shuffle=True, random_state=seed))
        search.fit(X, y)
        return search.best_estimator_, search.best_params_
    return est.fit(X, y), {}
