"""Parameters, size of the 32-bit weights and multiply-accumulate operations (MACs) of the deep models."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training_code"))
from fusion.config import Config  # noqa: E402
from fusion.experiments import bfn_specs, deep_specs  # noqa: E402
from fusion.networks import build_model  # noqa: E402


def main() -> None:
    cfg = Config()
    n_out = len(cfg.targets)
    specs = {s["model"]: s for s in deep_specs(cfg) + bfn_specs(cfg)[1:2]}     # BFN: network only, without the GPR
    for name, spec in specs.items():
        model = build_model(spec, n_out, cfg).eval()
        x = torch.randn(1, cfg.img_size)
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model(x, x)
        n = sum(p.numel() for p in model.parameters())
        print(f"{name:10s} {n / 1e6:7.3f} M parameters  {4 * n / 1e6:6.2f} MB  "
              f"{counter.get_total_flops() / 2 / 1e6:9.2f} M MACs")


if __name__ == "__main__":
    main()
