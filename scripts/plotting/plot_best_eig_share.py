"""plot_best_eig_share.py — 最良解の、固有値の大きい上位 k 本の割合(20 グラフ)と、でたらめな解の k / N。

入力:results/2026-12-14/best_eig_share_curve/v1_20graphs_k100/summary.json
出力:results/<今日>/plot_best_eig_share/v{N}_slide/eig_share.png

  python scripts/plotting/plot_best_eig_share.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_KIND = "plot_best_eig_share"
SRC = ROOT / "results" / "2026-12-14" / "best_eig_share_curve" / "v1_20graphs_k100" / "summary.json"
RED, GRAY, BLACK = "#FF0000", "#9a9a9a", "#000000"

plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 24, "xtick.labelsize": 22, "ytick.labelsize": 22, "font.size": 22,
})


def main() -> None:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    k = np.asarray(d["k"])
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_slide"
    out.mkdir()
    fig, ax = plt.subplots(figsize=(6, 4.6))
    n = None
    for g, v in d["graphs"].items():
        n = v["n"]
        if g != "G22":
            ax.plot(k, v["cum_share"], color=GRAY, lw=1.5)
    ax.plot(k, d["graphs"]["G22"]["cum_share"], color=BLACK, lw=3)
    ax.plot(k, k / n, "--", color=BLACK, lw=2.5)
    ax.text(1.15, 0.95, "最良解（灰：20 グラフ）", color="#555555", fontsize=22, va="top")
    ax.text(1.15, 0.80, "黒：G22", fontsize=22, va="top")
    ax.text(100, 0.085, "でたらめな解", ha="right", va="bottom", fontsize=22)
    ax.set_xscale("log")
    ax.set_xlim(1, 100)
    ax.set_ylim(0, 1)
    ax.set_xlabel("固有値の大きい順に $k$ 本")
    ax.set_ylabel("上位 $k$ 本の割合")
    ax.xaxis.set_major_locator(mt.FixedLocator([1, 3, 10, 30, 100]))
    ax.xaxis.set_major_formatter(mt.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(mt.NullFormatter())
    ax.yaxis.set_major_locator(mt.FixedLocator([0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    ax.yaxis.set_major_formatter(mt.FormatStrFormatter("%g"))
    ax.tick_params(direction="in", which="both", top=True, right=True)
    fig.tight_layout()
    fig.savefig(out / "eig_share.png", dpi=200)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
