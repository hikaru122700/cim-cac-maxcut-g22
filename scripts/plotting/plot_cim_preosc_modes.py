"""plot_cim_preosc_modes.py — 検証6・7 のスライド用の図(cim_preosc_modes の summary.json から)。

  grown.png : 発振前の終わり(k_lin)の CIM の振幅のうち、J の上位 10 個の固有ベクトルが占める割合(中央値)
  best.png  : 最良解のうち、J の上位 10 個の固有ベクトルが占める割合

  python scripts/plotting/plot_cim_preosc_modes.py results/2026-12-06/cim_preosc_modes/v2_G22_runs64_R1500 ...
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 20, "axes.titlesize": 20, "legend.fontsize": 20,
    "xtick.labelsize": 20, "ytick.labelsize": 14, "font.size": 14,
})
ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_KIND = "plot_cim_preosc_modes"


def out_dir() -> Path:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    d = root / f"v{max(nums, default=0) + 1}_slide"
    d.mkdir()
    return d


def bar(names: list[str], vals: list[float], ylabel: str, path: Path, ymax: float = 1.0) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    x = np.arange(len(names))
    ax.bar(x, vals, width=0.6, color="#444444")
    for xi, v in zip(x, vals):
        ax.text(xi, v + ymax * 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=14)
    ax.set_xticks(x, names)
    ax.set_ylim(0, ymax * 1.12)
    ax.set_ylabel(ylabel)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    args = ap.parse_args()
    sums = [json.loads((ROOT / r / "summary.json").read_text(encoding="utf-8")) for r in args.runs]
    names = [s["graph"] for s in sums]
    grown = [s["at_k_lin"]["w_top10"]["median"] for s in sums]
    best = [s["spectral"]["best_in_top10"] for s in sums]
    d = out_dir()
    bar(names, grown, "上位 10 個が占める割合", d / "grown.png")
    bar(names, best, "上位 10 個が占める割合", d / "best.png")
    (d / "values.json").write_text(json.dumps({"problems": names, "w_top10_at_k_lin_median": grown,
                                               "best_in_top10": best, "random_vector_expectation": [10 / s["n"] for s in sums],
                                               "sources": [str(r) for r in args.runs]}, indent=1), encoding="utf-8")
    print(d, names, grown, best)


if __name__ == "__main__":
    main()
