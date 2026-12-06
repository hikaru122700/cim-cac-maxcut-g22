"""plot_cim_near_good.py — 検証4・5 のスライド用の図(cim_near_good の summary.json から)。

  near.png  : CIM の解が「最良解の近傍」「いずれかの良い解の近傍」に入る割合(問題ごと)
  pairs.png : CIM の解どうしの距離が近傍の大きさ以内の組の割合(問題ごと)

  python scripts/plotting/plot_cim_near_good.py results/2026-12-06/cim_near_good/v1_4graphs_R1500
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
EXPERIMENT_KIND = "plot_cim_near_good"


def out_dir() -> Path:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    d = root / f"v{max(nums, default=0) + 1}_slide"
    d.mkdir()
    return d


def bars(ax, names, series, colors, labels) -> None:
    x = np.arange(len(names))
    w = 0.8 / len(series)
    for i, (vals, c, lab) in enumerate(zip(series, colors, labels)):
        pos = x - 0.4 + w * (i + 0.5)
        ax.bar(pos, vals, width=w, color=c, label=lab)
        for xi, vi in zip(pos, vals):
            ax.text(xi, vi + 1.5, f"{vi:.0f}" if vi >= 10 or vi == 0 else f"{vi:.1f}",
                    ha="center", va="bottom", fontsize=13)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(direction="in", which="both", top=True, right=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    s = json.loads((ROOT / args.run / "summary.json").read_text(encoding="utf-8"))
    names = list(s)
    best = [s[g]["share_best_in_radius"] * 100 for g in names]
    good = [s[g]["share_near_good_in_radius"] * 100 for g in names]
    pairs = [s[g]["share_across_pool_in_radius"] * 100 for g in names]
    d = out_dir()

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    bars(ax, names, [best, good], ["#444444", "#bbbbbb"], ["最良解の近傍", "いずれかの良い解の近傍"])
    ax.set_ylabel("CIM の解の割合 (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(d / "near.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    bars(ax, names, [pairs], ["#444444"], ["CIM の解どうし"])
    ax.set_ylabel("近傍の大きさ以内の組の割合 (%)")
    fig.tight_layout()
    fig.savefig(d / "pairs.png", dpi=200)
    plt.close(fig)
    (d / "values.json").write_text(json.dumps({"problems": names, "best_pct": best, "near_good_pct": good,
                                               "pairs_in_radius_pct": pairs, "source": str(args.run)}, indent=1),
                                   encoding="utf-8")
    print(d)


if __name__ == "__main__":
    main()
