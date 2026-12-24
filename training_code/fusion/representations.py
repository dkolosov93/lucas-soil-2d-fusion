"""Resampling, SNV, and the OP and LOG images built from the two spectra."""
from __future__ import annotations

import numpy as np
import torch


def area_resample_matrix(p: int, n: int) -> np.ndarray:
    """Area (bin-average) resampling operator (n x p): output point h averages the input points in
    [h p/n, (h+1) p/n), weighting partial overlaps by their length. Rows sum to 1."""
    edges = np.arange(n + 1, dtype=float) * (p / n)
    R = np.zeros((n, p))
    for h in range(n):
        lo, hi = edges[h], edges[h + 1]
        for q in range(int(np.floor(lo)), min(int(np.ceil(hi)), p)):
            overlap = min(hi, q + 1.0) - max(lo, float(q))
            if overlap > 0:
                R[h, q] = overlap
        R[h] /= hi - lo
    return R


def snv_np(X: np.ndarray) -> np.ndarray:
    """Standard normal variate with the population SD, row by row."""
    X = np.asarray(X, dtype=float)
    sd = X.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=1, keepdims=True)) / sd


def snv_t(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    sd = x.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-8)
    return (x - mean) / sd


def savgol_kernels(window: int, order: int) -> torch.Tensor:
    """Savitzky-Golay correlation kernels for the 1st and 2nd derivative (2 x window)."""
    from scipy.signal import savgol_coeffs
    k = [savgol_coeffs(window, order, deriv=d, use="dot") for d in (1, 2)]
    return torch.tensor(np.stack(k), dtype=torch.float32)


def build_image(v: torch.Tensor, m: torch.Tensor, rep: str) -> torch.Tensor:
    """Image (B, 1, H, W): rows are vis-NIR bands, columns are MIR bands.

    op:  product v_i m_j of the SNV spectra
    log: sum v_i + m_j, where v and m are the SNV-transformed logarithms of the absorbances"""
    if rep == "op":
        return (v.unsqueeze(2) * m.unsqueeze(1)).unsqueeze(1)
    if rep == "log":
        return (v[:, :, None] + m[:, None, :]).unsqueeze(1)
    raise ValueError(f"unknown representation {rep}")
