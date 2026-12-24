"""Figure 3 of the article: mean (+-1 SD) absorbance spectra of the 589 samples."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training_code"))
from fusion import data  # noqa: E402
from fusion.config import Config  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("dataset"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    a = p.parse_args()
    spectra = data.load(Config(data_dir=a.data_dir, out_dir=a.out_dir))["absorbance"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
    for ax, letter, block, xlabel, ylabel in (
            (axes[0], "a", "VNIR", "Wavelength (nm)", "Absorbance, log$_{10}$(1/R)"),
            (axes[1], "b", "MIR", "Wavenumber (cm$^{-1}$)", "Absorbance")):
        A, bands = spectra[block]
        mean, sd = A.mean(axis=0), A.std(axis=0)
        ax.fill_between(bands, mean - sd, mean + sd, color="#b6d5f8", linewidth=0, label="$\\pm$1 SD")
        ax.plot(bands, mean, color="#257de0", linewidth=1.0, label="Mean")
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.set_title(f"({letter})", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)
    axes[1].invert_xaxis()
    fig.tight_layout()
    path = a.out_dir / "figures" / "fig_spectra_ab.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
