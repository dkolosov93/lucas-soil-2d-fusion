"""Run the experiments of the article.

Steps (in this order, or all at once with "all"):
  merge      merge the four LUCAS tables and cache the 589 samples
  classical  PLSR, SVR, RF, XGB and GPR, with and without LASSO feature selection
  deep       ResNet-18 on the OP and LOG images (with and without OSSL pretraining), DNN, 1D-CNN
  bfn        bilinear fusion network and its variants
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from fusion import data, experiments
from fusion.config import Config

STEPS = {
    "merge": data.prepare,
    "classical": experiments.run_classical,
    "deep": lambda cfg: experiments.run_deep(cfg, experiments.deep_specs(cfg)),
    "bfn": lambda cfg: experiments.run_deep(cfg, experiments.bfn_specs(cfg)),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=[*STEPS, "all"])
    p.add_argument("--data-dir", type=Path, default=Path("dataset"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--n-jobs", type=int, default=0, help="parallel jobs (default: automatic)")
    p.add_argument("--threads", type=int, default=0, help="threads per job (default: automatic)")
    p.add_argument("--quick", action="store_true", help="tiny settings that only test the code")
    a = p.parse_args()
    cfg = Config(data_dir=a.data_dir, out_dir=a.out_dir, device=a.device, n_jobs=a.n_jobs, threads=a.threads)
    if a.quick:
        cfg = cfg.quick_version()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for step in (STEPS if a.step == "all" else [a.step]):
        logging.info("step %s", step)
        STEPS[step](cfg)


if __name__ == "__main__":
    main()
