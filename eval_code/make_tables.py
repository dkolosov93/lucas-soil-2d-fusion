"""Tables and significance tests of the article, from the fold metrics in results/raw.

Writes LaTeX rows to results/tables, and summary.csv (mean and SD of every metric over the test
folds) and tests.csv (all paired comparisons) to results."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training_code"))
from fusion import data  # noqa: E402
from fusion.config import CLASSICAL, TARGET_ORDER as T, Config  # noqa: E402
from fusion.metrics import METRICS  # noqa: E402
from fusion.stats import corrected_ttest, holm  # noqa: E402

TEST_TRAIN_RATIO = 118 / 471      # test and training samples of one fold
TWO_D = [("ResNet-18", "OP", "resnet18_op"), ("", "LOG", "resnet18_log"), ("", "OP, OSSL", "resnet18_op_ossl"),
         ("", "LOG, OSSL", "resnet18_log_ossl"), ("BFN", "learned product, OSSL", "bfn")]
ONE_D = [row for m in CLASSICAL for row in ((m, r"$\zb$", f"{m.lower()}_z"), ("", r"$\zb$, FS", f"{m.lower()}_z_fs"))]
ONE_D += [("", r"$\Phi$", "gpr_z_sg"), ("DNN", r"$\zb$", "dnn_z"), ("1D-CNN", r"$\zb$", "cnn1d_z")]
BFN_ROWS = [(r"GPR, $\zb$", "gpr_z"), (r"GPR, $\Phi(\vb)$", "gpr_v_sg"), (r"GPR, $\Phi(\mb)$", "gpr_m_sg"),
            (r"GPR, $[\Phi(\vb),\Phi(\mb)]$", "gpr_z_sg"), None,
            ("BFN, no prior", "bfn_no_prior"), ("BFN, no pretraining", "bfn_no_pretraining"), ("BFN", "bfn"),
            ("BFN, second seed", "bfn_second_seed"), None,
            (r"GPR, $[\Phi(\vb),\Phi(\mb)]$", "gpr_z_sg_new_splits"), ("BFN", "bfn_new_splits")]
REFERENCE = {   # parameter, reference method, LaTeX unit
    "N": ("N (total)", "Modified Kjeldahl (ISO 11261)", r"\gkg"),
    "P": ("P (Olsen)", "NaHCO$_3$ extraction (ISO 11263)", r"\mgkg"),
    "K": ("K (extractable)", "NH$_4$OAc extraction, AAS (USDA)", r"\mgkg"),
    "OC": ("OC", "Dry combustion (ISO 10694)", r"\gkg"),
    "pH": ("pH", "1:5 soil--water (ISO 10390)", "--"),
    "CEC": ("CEC", "BaCl$_2$ method (ISO 11260)", r"\cmolkg"),
    "clay": ("Clay", "Sieving, sedimentation (ISO 11277)", r"\%"),
    "CaCO3": ("CaCO$_3$", "Volumetric method (ISO 10693)", r"\gkg")}


def num(v: float, decimals: int) -> str:
    return f"{v:.{decimals}f}".replace("-", "$-$")


def sig3(v: float) -> str:
    """Three significant figures without exponent."""
    decimals = max(0, 2 - math.floor(math.log10(abs(float(f"{v:.3g}")))))
    return f"{v:.{decimals}f}"


def bold(s: str, on: bool) -> str:
    return rf"\textbf{{{s}}}" if on else s


class Results:
    def __init__(self, out_dir: Path):
        files = sorted((out_dir / "raw").glob("metrics__*.csv"))
        if not files:
            raise SystemExit(f"no results in {out_dir / 'raw'}: run training_code/run_all.py first")
        self.df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
        n = self.df.groupby("tag").size()
        if (n < n.max()).any():
            raise SystemExit(f"test folds are missing for {', '.join(n[n < n.max()].index)}: finish run_all.py first")

    def folds(self, tag: str, metric: str = "R2") -> pd.DataFrame:
        """Test folds x parameters."""
        d = self.df[self.df["tag"] == tag]
        if d.empty:
            raise SystemExit(f"no results for {tag}")
        return d.set_index(["repeat", "fold", "target"])[metric].unstack("target")[T]

    def seed_sd(self, tag: str) -> str:
        """SD over the repeats (split seeds) of the mean R2 over folds and parameters, as a table entry."""
        return rf" $\pm$ {self.folds(tag).mean(axis=1).groupby('repeat').mean().std():.3f}"


def comparison_rows(res: Results, metric: str) -> list[str]:
    """Rows of the R2, RMSE and MAE tables; best value per parameter and block in bold, before rounding."""
    lines = []
    for title, block in (("2D representations", TWO_D), ("1D feature vectors", ONE_D)):
        M = np.array([res.folds(tag, metric).mean().to_numpy() for *_, tag in block])
        if metric == "R2":           # only R2 can be averaged over the parameters
            M = np.column_stack([M, M.mean(axis=1)])
        best = M.max(axis=0) if metric == "R2" else M.min(axis=0)
        if lines:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{M.shape[1] + 2}}}{{@{{}}l}}{{\textit{{{title}}}}}\\")
        for (model, rep, tag), row in zip(block, M):
            cells = [bold(num(v, 3) if metric == "R2" else sig3(v), v == b) for v, b in zip(row, best)]
            sd = res.seed_sd(tag) if metric == "R2" else ""
            lines.append(f"{model} & {rep} & " + " & ".join(cells) + sd + r" \\")
    return lines


def single_range_rows(res: Results) -> list[str]:
    tags = [(m, x) for m in CLASSICAL for x in ("v", "m")]
    M = np.array([res.folds(f"{m.lower()}_{x}").mean().to_numpy() for m, x in tags])
    M = np.column_stack([M, M.mean(axis=1)])
    lines = []
    for i, ((m, x), row) in enumerate(zip(tags, M)):
        if i and x == "v":
            lines.append(r"\midrule")
        first = rf"\multirow[m]{{2}}{{*}}{{{m}}}" if x == "v" else ""
        second = r"$\mathbf{v}$ (vis--NIR)" if x == "v" else r"$\mathbf{m}$ (MIR)"
        cells = [bold(num(v, 2), v == b) for v, b in zip(row, M.max(axis=0))]
        lines.append(f"{first} & {second} & " + " & ".join(cells) + r" \\")
    return lines


def bfn_rows(res: Results) -> list[str]:
    lines = []
    for row in BFN_ROWS:
        if row is None:
            lines.append(r"\midrule")
            continue
        if row[1] == "gpr_z_sg_new_splits":
            lines.append(r"\multicolumn{10}{@{}l}{\textit{New splits (seeds 142--144)}}\\")
        m = res.folds(row[1]).mean()
        lines.append(f"{row[0]} & " + " & ".join(f"{v:.3f}" for v in m) + rf" & {m.mean():.3f}{res.seed_sd(row[1])}\\")
    return lines


def compare(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Mean difference, folds in favour of a, and p-values (Holm over the parameters)."""
    d = a - b
    p = np.array([corrected_ttest(d[t], TEST_TRAIN_RATIO) for t in T])
    return pd.DataFrame({"difference": d.mean(), "folds": (d > 0).sum(), "p": p, "p_holm": holm(p)}, index=T)


def tests(res: Results) -> tuple[list[str], pd.DataFrame]:
    f = res.folds
    on_z = {tag: f(tag) for *_, tag in ONE_D if tag != "gpr_z_sg"}
    means = pd.DataFrame({tag: x.mean() for tag, x in on_z.items()})
    best = pd.DataFrame({t: on_z[means.loc[t].idxmax()][t] for t in T})     # best 1D model of each parameter
    images = {rep: f(tag) for _, rep, tag in TWO_D[:4]}
    table = [("LOG $-$ OP", images["LOG"], images["OP"]),
             ("LOG, OSSL $-$ OP, OSSL", images["LOG, OSSL"], images["OP, OSSL"]),
             ("OP, OSSL $-$ GPR", images["OP, OSSL"], f("gpr_z")),
             ("LOG, OSSL $-$ GPR", images["LOG, OSSL"], f("gpr_z")),
             ("OP, OSSL $-$ best 1D", images["OP, OSSL"], best),
             ("LOG, OSSL $-$ best 1D", images["LOG, OSSL"], best),
             ("BFN $-$ LOG, OSSL", f("bfn"), images["LOG, OSSL"])]
    other = [(f"{r}, OSSL $-$ {r}", images[f"{r}, OSSL"], images[r]) for r in ("OP", "LOG")]
    other += [(f"{m}, FS $-$ {m}", f(f"{m.lower()}_z_fs"), f(f"{m.lower()}_z")) for m in CLASSICAL]
    other += [(f"BFN $-$ {r}", f("bfn"), images[r]) for r in ("OP", "LOG", "OP, OSSL")]
    other += [(f"{lab} $-$ GPR (derivatives)", f(tag), f("gpr_z_sg")) for lab, tag in BFN_ROWS[5:9]]
    other += [("BFN $-$ GPR (derivatives), new splits", f("bfn_new_splits"), f("gpr_z_sg_new_splits"))]
    signed = lambda v: ("$-$" if v < 0 else "$+$") + f"{abs(v):.3f}"
    p_text = lambda p: bold(f"{p:.3f}", True) if p < 0.05 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")
    lines, all_tests = [], []
    for i, (label, a, b) in enumerate(table + other):
        c = compare(a, b)
        all_tests.append(c.rename_axis("target").reset_index().assign(comparison=label.replace("$-$", "-")))
        if i < len(table):
            lines += [r"\midrule"] * (i > 0)
            lines += [f"{label} & $\\Delta R^2$ & " + " & ".join(map(signed, c["difference"]))
                      + rf" & {signed(c['difference'].mean())} \\",
                      " & folds & " + " & ".join(map(str, c["folds"])) + r" & \\",
                      " & $p$ & " + " & ".join(map(p_text, c["p_holm"])) + r" & \\"]
    return lines, pd.concat(all_tests)[["comparison", "target", "difference", "folds", "p", "p_holm"]]


def descriptive_rows(cfg: Config) -> list[str]:
    targets, lines = data.load(cfg)["targets"], []
    for t in T:
        y = targets[t].dropna()
        name, method, unit = REFERENCE[t]
        transform = r"$\log(1+y)$" if cfg.targets[t][3] else "none"
        lines.append(" & ".join([name, method, unit, transform, str(len(y)), sig3(y.mean()), sig3(y.std()),
                                 num(100 * y.std() / y.mean(), 1), num(y.skew(), 2)]) + r"\\")
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("dataset"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    a = p.parse_args()
    res = Results(a.out_dir)
    test_lines, all_tests = tests(res)
    tables = {"tab_descriptive_rows": descriptive_rows(Config(data_dir=a.data_dir, out_dir=a.out_dir)),
              "tab_2d1d_rows": comparison_rows(res, "R2"), "tab_2d1d_rmse_rows": comparison_rows(res, "RMSE"),
              "tab_2d1d_mae_rows": comparison_rows(res, "MAE"), "tab_r2_single_rows": single_range_rows(res),
              "tab_2d1d_tests_rows": test_lines, "tab_bfn_rows": bfn_rows(res)}
    (a.out_dir / "tables").mkdir(parents=True, exist_ok=True)
    for name, lines in tables.items():
        (a.out_dir / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    all_tests.to_csv(a.out_dir / "tests.csv", index=False)
    g = res.df.groupby(["tag", "model", "input", "ossl", "target"])[METRICS]
    pd.concat([g.mean(), g.std().add_suffix("_sd")], axis=1).to_csv(a.out_dir / "summary.csv")
    print(f"wrote {len(tables)} tables to {a.out_dir / 'tables'}")


if __name__ == "__main__":
    main()
