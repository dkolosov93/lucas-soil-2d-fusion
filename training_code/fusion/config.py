"""Settings of all experiments."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

TARGET_ORDER = ["N", "P", "K", "OC", "pH", "CEC", "clay", "CaCO3"]
CLASSICAL = ["PLSR", "SVR", "RF", "XGB", "GPR"]
# v, m: resampled vis-NIR and MIR spectra; z = [v; m]; z_fs: z after LASSO selection; full: full resolution
CLASSICAL_INPUTS = ["v", "m", "z", "full", "z_fs"]
# spectra with their first and second derivatives (GPR only: the prior of the BFN)
DERIVATIVE_INPUTS = ["v_sg", "m_sg", "z_sg"]


@dataclass
class Config:
    # ------------------------------------------------------------------ files
    data_dir: Path = Path("dataset")
    out_dir: Path = Path("results")
    lucas_files: dict = field(default_factory=lambda: {
        "mir": "ossl_mir_v1.3.csv", "lab": "ossl_soillab_v1.3.csv",
        "site": "ossl_soilsite_v1.3.csv", "visnir": "ossl_visnir_v1.3.csv"})
    pretrain_files: dict = field(default_factory=lambda: {
        "visnir": "ossl_visnir_L0_v1.2.csv.gz", "mir": "ossl_mir_L0_v1.2.csv.gz",
        "lab": "ossl_soillab_L1_v1.2.csv.gz"})

    # ---------------------------------------------------------------- targets
    # name -> (OSSL column, factor to LUCAS units, unit, transform used for training)
    targets: dict = field(default_factory=lambda: {
        "N": ("n.tot_iso.11261_w.pct", 10.0, "g/kg", "log1p"),
        "P": ("p.ext_iso.11263_mg.kg", 1.0, "mg/kg", "log1p"),
        "K": ("k.ext_usda.a725_cmolc.kg", 390.98, "mg/kg", "log1p"),
        "OC": ("oc_iso.10694_w.pct", 10.0, "g/kg", "log1p"),
        "pH": ("ph.h2o_iso.10390_index", 1.0, "-", None),
        "CEC": ("cec_iso.11260_cmolc.kg", 1.0, "cmol(+)/kg", "log1p"),
        "clay": ("clay.tot_iso.11277_w.pct", 1.0, "%", None),
        "CaCO3": ("caco3_iso.10693_w.pct", 10.0, "g/kg", "log1p"),
    })
    texture_columns: tuple = ("clay.tot_iso.11277_w.pct", "silt.tot_iso.11277_w.pct",
                              "sand.tot_iso.11277_w.pct")
    p_below_lod_value: float = 5.0       # P below the 10 mg/kg detection limit is recorded as 0

    # ---------------------------------------------------------- representations
    img_size: int = 224                  # H = W: resampled points per spectrum
    sg_window: int = 11                  # Savitzky-Golay derivatives
    sg_order: int = 2

    # -------------------------------------------------------------- deep models
    epochs: int = 200
    warmup_epochs: int = 3
    patience: int = 15
    batch_size: int = 32
    lr_grid: tuple = (1e-4, 5e-4, 2e-3)  # ResNet-18, DNN and 1D-CNN: selected per outer fold
    bfn_lr_grid: tuple = (1e-4,)         # BFN: fixed
    weight_decay: float = 1e-4
    dropout: float = 0.2
    grad_clip: float = 5.0
    mixed_precision: bool = False        # GPU only; True as in the article, but ResNet-18 runs do not repeat exactly
    val_fraction: float = 0.15
    aug_scale: float = 0.05
    aug_offset: float = 0.05
    aug_slope: float = 0.05
    aug_noise: float = 0.01

    # ---------------------------------------------------- bilinear fusion network
    bfn_dim: int = 32                    # features per spectral range
    prior_folds: int = 5                 # cross-fitting of the prior within the training fold
    residual_targets: tuple = ("N", "P", "K", "OC", "pH", "CEC", "clay")  # alpha = 1; CaCO3: alpha = 0

    # ---------------------------------------------------------- OSSL pretraining
    pretrain_epochs: int = 60
    pretrain_patience: int = 8
    pretrain_batch: int = 64
    pretrain_lr: float = 5e-4
    pretrain_val_fraction: float = 0.05

    # --------------------------------------------------------- 1D regressors
    fs_max: int = 100                    # bands kept by the LASSO selection
    rf_trees: int = 300
    xgb_trees: int = 400
    pls_max_components: int = 20
    inner_folds: int = 3

    # ------------------------------------------------------------- validation
    folds: int = 5
    repeats: int = 3
    seed: int = 42                       # splits use seed, seed + 1, seed + 2
    new_split_seed: int = 142            # second set of splits (BFN and its prior)

    # --------------------------------------------------------------- hardware
    device: str = "auto"                 # auto | cpu | cuda
    n_jobs: int = 0                      # parallel jobs (0: automatic)
    threads: int = 0                     # threads per job (0: automatic)

    def quick_version(self) -> "Config":
        """Tiny settings that only test that the code runs."""
        return replace(self, out_dir=Path(self.out_dir) / "quick", folds=2, repeats=1, epochs=2,
                       warmup_epochs=1, pretrain_epochs=1, rf_trees=20, xgb_trees=20, pls_max_components=3)
