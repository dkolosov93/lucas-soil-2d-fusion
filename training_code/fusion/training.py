"""Multi-task training of the deep models."""
from __future__ import annotations

import contextlib
import copy
import math
import os
import time

import numpy as np
import torch
from torch import nn


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    """Seed all generators and use deterministic GPU operations, so that runs repeat exactly."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")     # read when CUDA starts
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- targets
class TargetScaler:
    """Per-target transform (log1p where configured) and standardisation with training statistics."""

    def __init__(self, kinds: list):
        self.kinds = kinds

    def _forward(self, Y: np.ndarray) -> np.ndarray:
        Z = np.array(Y, dtype=float, copy=True)
        for t, kind in enumerate(self.kinds):
            if kind == "log1p":
                Z[:, t] = np.log1p(Z[:, t])
        return Z

    def fit(self, Y: np.ndarray) -> "TargetScaler":
        Z = self._forward(Y)
        self.mean_ = np.nanmean(Z, axis=0)
        sd = np.nanstd(Z, axis=0)
        self.sd_ = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        self.lo_ = np.nanmin(Y, axis=0)            # training range in original units
        self.hi_ = np.nanmax(Y, axis=0)
        return self

    def transform(self, Y: np.ndarray) -> np.ndarray:
        return (self._forward(Y) - self.mean_) / self.sd_

    def inverse(self, S: np.ndarray) -> np.ndarray:
        """Standardised outputs -> original units, clipped to the training range."""
        Z = np.asarray(S, dtype=float) * self.sd_ + self.mean_
        Y = Z.copy()
        for t, kind in enumerate(self.kinds):
            if kind == "log1p":
                Y[:, t] = np.clip(np.expm1(np.minimum(Z[:, t], 50.0)), 0.0, None)
        return np.clip(Y, self.lo_, self.hi_)


# ------------------------------------------------------------------------ augmentation
def augment(x: torch.Tensor, scale: float, offset: float, slope: float, noise: float) -> torch.Tensor:
    """Random scale, offset, linear slope and Gaussian noise for each spectrum."""
    b, n = x.shape
    u = (torch.rand(b, 3, device=x.device, dtype=x.dtype) * 2 - 1)
    ramp = torch.linspace(-1.0, 1.0, n, device=x.device, dtype=x.dtype)
    out = (1 + scale * u[:, :1]) * x + offset * u[:, 1:2] + slope * u[:, 2:3] * ramp
    if noise > 0:
        out = out + noise * torch.randn_like(x)
    return out


def masked_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the observed (non-NaN) target values."""
    mask = ~torch.isnan(target)
    diff = torch.where(mask, pred.float() - torch.nan_to_num(target), torch.zeros_like(pred, dtype=torch.float32))
    return (diff ** 2).sum() / mask.sum().clamp_min(1)


def _autocast(device: torch.device, mixed: bool):
    """Mixed precision on the GPU, if selected."""
    if mixed and device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype), dtype
    return contextlib.nullcontext(), None


# ---------------------------------------------------------------------------- training
def train(model: nn.Module, v: np.ndarray, m: np.ndarray, Y: np.ndarray, cfg, seed: int,
          device: torch.device, lr: float) -> tuple[nn.Module, dict]:
    """Fit the model to standardised targets Y (NaN = missing) with early stopping on a random
    validation split of the training samples. Returns the model with the best weights."""
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    n = len(v)
    idx = rng.permutation(n)
    n_val = max(2, int(round(cfg.val_fraction * n)))
    val, fit = idx[:n_val], idx[n_val:]

    model = model.to(device)
    vt = torch.as_tensor(v, dtype=torch.float32, device=device)
    mt = torch.as_tensor(m, dtype=torch.float32, device=device)
    yt = torch.as_tensor(Y, dtype=torch.float32, device=device)

    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(fit) / cfg.batch_size))
    total = cfg.epochs * steps_per_epoch
    warm = min(total - 1, cfg.warmup_epochs * steps_per_epoch) if total > 1 else 0

    def lr_factor(step: int) -> float:              # linear warm-up, then cosine decay
        if step < warm:
            return (step + 1) / max(1, warm)
        progress = (step - warm) / max(1, total - warm)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    ctx_dtype = _autocast(device, cfg.mixed_precision)[1]
    scaler = torch.amp.GradScaler("cuda", enabled=(ctx_dtype == torch.float16))

    def evaluate(rows: np.ndarray) -> float:
        model.eval()
        losses, weights = [], []
        with torch.no_grad():
            for start in range(0, len(rows), 128):
                b = rows[start:start + 128]
                ctx, _ = _autocast(device, cfg.mixed_precision)
                with ctx:
                    out = model(vt[b], mt[b])
                obs = (~torch.isnan(yt[b])).sum().item()
                losses.append(masked_mse(out, yt[b]).item() * obs)
                weights.append(obs)
        return float(np.sum(losses) / max(1, np.sum(weights)))

    best, best_state, best_epoch, wait, epoch = np.inf, None, -1, 0, 0
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        order = fit[rng.permutation(len(fit))]
        for start in range(0, len(order), cfg.batch_size):
            b = order[start:start + cfg.batch_size]
            if len(b) < 2:              # batch normalisation needs at least two samples
                continue
            vb, mb = vt[b], mt[b]
            aug = (cfg.aug_scale, cfg.aug_offset, cfg.aug_slope, cfg.aug_noise)
            vb = augment(vb, *aug)
            bands = mb.shape[1] - getattr(model, "n_prior", 0)   # the prior columns are not augmented
            mb = torch.cat([augment(mb[:, :bands], *aug), mb[:, bands:]], 1)
            opt.zero_grad(set_to_none=True)
            ctx, _ = _autocast(device, cfg.mixed_precision)
            with ctx:
                out = model(vb, mb)
            loss = masked_mse(out, yt[b])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
        val_loss = evaluate(val)
        if val_loss < best - 1e-6:
            best, best_epoch, wait = val_loss, epoch, 0
            best_state = copy.deepcopy({k: t.detach().cpu() for k, t in model.state_dict().items()})
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    history = {"epochs": epoch + 1, "best_epoch": best_epoch + 1, "best_val_loss": best,
               "train_seconds": round(time.time() - t0, 2)}
    return model, history


def predict(model: nn.Module, v: np.ndarray, m: np.ndarray, device: torch.device,
            batch: int = 64) -> np.ndarray:
    """Model outputs (standardised scale), float32 inference."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(v), batch):
            vb = torch.as_tensor(v[start:start + batch], dtype=torch.float32, device=device)
            mb = torch.as_tensor(m[start:start + batch], dtype=torch.float32, device=device)
            out.append(model(vb, mb).float().cpu().numpy())
    return np.concatenate(out, axis=0)
