"""ResNet-18 on the OP and LOG images, the 1D baselines (DNN, 1D-CNN) and the bilinear fusion network.

Every network takes the two pre-processed spectra (v, m)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .representations import build_image, savgol_kernels, snv_t


class ImageNet18(nn.Module):
    """Spectra -> OP or LOG image, copied to three channels -> ImageNet-pretrained ResNet-18."""

    def __init__(self, rep: str, n_out: int, dropout: float):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        self.rep = rep
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        output = nn.Linear(self.backbone.fc.in_features, n_out)
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), output)

    def forward(self, v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return self.backbone(build_image(v, m, self.rep).expand(-1, 3, -1, -1))


class DNN(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden=(256, 128, 64), dropout: float = 0.2):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SGChannels(nn.Module):
    """Spectrum (B, L) -> [spectrum, 1st, 2nd Savitzky-Golay derivative] (B, 3, L), each with SNV."""

    def __init__(self, window: int, order: int):
        super().__init__()
        self.register_buffer("k", savgol_kernels(window, order).unsqueeze(1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        pad = self.k.shape[-1] // 2
        d = nn.functional.conv1d(nn.functional.pad(x, (pad, pad), mode="replicate"), self.k.to(x.dtype))
        return snv_t(torch.cat([x, d], 1))


def with_derivatives(x: np.ndarray, cfg) -> np.ndarray:
    """(n, L) spectra -> (n, 3L) [x, x', x''], the same channels as the input of the BFN."""
    with torch.no_grad():
        t = torch.from_numpy(np.ascontiguousarray(x, np.float32))
        return SGChannels(cfg.sg_window, cfg.sg_order)(t).flatten(1).numpy()


class DilatedConv1d(nn.Conv1d):
    """In deterministic mode, dilation is done by zeros in the kernel; PyTorch's own version is very slow there."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.are_deterministic_algorithms_enabled():
            return super().forward(x)
        d, k = self.dilation[0], self.kernel_size[0]
        w = self.weight.new_zeros(*self.weight.shape[:2], d * (k - 1) + 1)
        w[..., ::d] = self.weight
        return nn.functional.conv1d(x, w, self.bias, padding=self.padding)


class MultiScaleConv(nn.Module):
    """Parallel convolutions of width 7 with dilations 1, 2, 4 and 8, concatenated."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 7, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.convs = nn.ModuleList(
            DilatedConv1d(in_ch, out_ch // len(dilations), k, padding=d * (k // 2), dilation=d) for d in dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([c(x) for c in self.convs], 1)


class AvgPool(nn.Module):
    """Same bins as nn.AdaptiveAvgPool1d, whose gradient is not deterministic on the GPU."""

    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, s = x.shape[-1], self.size
        return torch.stack([x[..., i * n // s:-(-(i + 1) * n // s)].mean(-1) for i in range(s)], -1)


class CNN1D(nn.Module):
    """Three convolution blocks along the spectrum, then a small dense head."""

    def __init__(self, n_in: int, n_out: int, dropout: float = 0.2, in_ch: int = 1, multi_scale: bool = False):
        super().__init__()
        layers, length, channels = [], n_in, in_ch
        for i, (out_ch, k) in enumerate(((16, 7), (32, 5), (64, 3))):
            conv = (MultiScaleConv(channels, out_ch) if multi_scale and i == 0
                    else nn.Conv1d(channels, out_ch, k, padding=k // 2))
            layers += [conv, nn.BatchNorm1d(out_ch), nn.ReLU()]
            if length >= 16:            # pool only while the sequence is long enough
                layers.append(nn.MaxPool1d(2))
                length //= 2
            channels = out_ch
        layers.append(AvgPool(8))
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x.unsqueeze(1) if x.dim() == 2 else x))


class Net1D(nn.Module):
    """1D baseline: the network sees the concatenation z = [v; m]."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([v, m], dim=1))


class BFN(nn.Module):
    """Bilinear fusion network: outer product of learned vis-NIR and MIR features, each extended by a
    constant 1 so that the unimodal terms are kept.

    With n_prior > 0, the last n_prior columns of m are the prior predictions; they are added to the
    output through a trainable gain per parameter, initialised to zero."""

    def __init__(self, size: int, n_out: int, cfg, n_prior: int = 0):
        super().__init__()
        self.n_prior = n_prior
        self.gain = nn.Parameter(torch.zeros(n_out)) if n_prior else None
        d = cfg.bfn_dim

        def branch() -> nn.Sequential:
            return nn.Sequential(SGChannels(cfg.sg_window, cfg.sg_order),
                                 CNN1D(size, d, cfg.dropout, in_ch=3, multi_scale=True), nn.LayerNorm(d))

        self.fv, self.fm = branch(), branch()
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear((d + 1) ** 2, 128), nn.ReLU(),
                                  nn.Dropout(cfg.dropout), nn.Linear(128, n_out))

    def forward(self, v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        prior = None
        if self.n_prior:
            m, prior = m[:, :-self.n_prior], m[:, -self.n_prior:]
        a = nn.functional.pad(self.fv(v), (0, 1), value=1.0)
        b = nn.functional.pad(self.fm(m), (0, 1), value=1.0)
        out = self.head((a.unsqueeze(2) * b.unsqueeze(1)).flatten(1))
        return out if prior is None else out + self.gain * prior


def build_model(spec: dict, n_out: int, cfg) -> nn.Module:
    """Network of one experiment (see experiments.make_spec)."""
    size, name = cfg.img_size, spec["model"]
    if name == "ResNet-18":
        return ImageNet18(spec["input"], n_out, cfg.dropout)
    if name == "DNN":
        return Net1D(DNN(2 * size, n_out, dropout=cfg.dropout))
    if name == "1D-CNN":
        return Net1D(CNN1D(2 * size, n_out, dropout=cfg.dropout))
    if name == "BFN":
        return BFN(size, n_out, cfg, n_prior=n_out if spec["prior"] else 0)
    raise ValueError(f"unknown model {name}")
