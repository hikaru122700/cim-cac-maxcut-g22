"""plot_predict_new.py — 上位 3 本の割合と CIM の d:前の 20 グラフ(灰)、新しい 20 グラフ(黒)、前もって決めた予測の直線。

入力:predict_d_new_graphs の eval の summary.json
出力:results/<今日>/plot_predict_new/v{N}_slide/scatter.png

  python scripts/plotting/plot_predict_new.py results/2026-12-15/predict_d_new_graphs/v2_eval_20graphs/summary.json
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_KIND = "plot_predict_new"
GRAY, BLACK = "#9a9a9a", "#000000"

plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20, "font.size": 20,
})


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: plot_predict_new.py <eval summary.json>")
    s = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    train = json.loads((ROOT / s["rule"]["train"]).read_text(encoding="utf-8"))["rows"]
    a, b = s["rule"]["line"]["a"], s["rule"]["line"]["b"]
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_slide"
    out.mkdir()
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.scatter([r["proj_top3"] for r in train], [r["cim_d_median"] for r in train], s=70, color=GRAY)
    ax.scatter([r["p3"] for r in s["rows"]], [r["cim_d_median"] for r in s["rows"]], s=70, color=BLACK)
    x = np.linspace(0.08, 0.37, 2)
    ax.plot(x, a + b * x, "--", color=BLACK, lw=2)
    ax.text(0.09, 0.71, "灰：前の 20 個", color="#555555", ha="left", va="top")
    ax.text(0.09, 0.65, "黒：新しい 20 個", ha="left", va="top")
    ax.text(0.09, 0.59, "破線：前の 20 個の直線", ha="left", va="top")
    ax.set_xlim(0.08, 0.37)
    ax.set_ylim(0.1, 0.72)
    ax.set_xlabel("上位 3 本の割合")
    ax.set_ylabel("CIM の解の $d$")
    ax.tick_params(direction="in", which="both", top=True, right=True)
    fig.tight_layout()
    fig.savefig(out / "scatter.png", dpi=200)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
