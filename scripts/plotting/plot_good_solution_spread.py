"""plot_good_solution_spread.py — 最良解の近傍に入る割合を、CIM の上位の解と長い SA の解で並べる(スライド用)。

CIM：results/2026-12-01/neighborhood_radius の summary.json の cim.share_in_radius
長い SA：good_solution_spread の raw.npz の d_best(最良解そのものの 1 本を除く)

  python scripts/plotting/plot_good_solution_spread.py \
      --cim results/2026-12-01/neighborhood_radius/v2_G22_runs1600 ... \
      --sa results/2026-12-03/good_solution_spread/v2_G22_R960 ...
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


def sa_share(run: Path) -> tuple[str, float]:
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    z = np.load(run / "raw.npz")
    cut, d = z["cut"], z["d_best"]
    best = np.flatnonzero((d == 0) & (cut == cut.max()))
    if len(best) == 0:
        raise RuntimeError(f"{run}: best solution itself not found among runs")
    keep = np.ones(len(d), bool)
    keep[best[0]] = False  # 最良解そのものは数えない
    return s["graph"], float(np.mean(d[keep] <= s["radius"]) * 100)


def cim_share(run: Path) -> tuple[str, float]:
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    return run.name.split("_")[1], float(s["cim"]["share_in_radius"] * 100)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cim", nargs="+", type=Path, required=True)
    ap.add_argument("--sa", nargs="+", type=Path, required=True)
    args = ap.parse_args()
    cim = [cim_share(ROOT / p) for p in args.cim]
    sa = [sa_share(ROOT / p) for p in args.sa]
    if [g for g, _ in cim] != [g for g, _ in sa]:
        raise ValueError(f"problem order differs: {cim} vs {sa}")
    names = [g for g, _ in cim]

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    x = np.arange(len(names))
    w = 0.36
    for off, vals, color, label in ((-w / 2, cim, "#444444", "CIM"), (w / 2, sa, "#bbbbbb", "長い SA")):
        v = [s for _, s in vals]
        ax.bar(x + off, v, width=w, color=color, label=label)
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi + 1.5, f"{vi:.1f}", ha="center", va="bottom", fontsize=14)
    ax.set_xticks(x, names)
    ax.set_ylabel("近傍に入る割合 (%)")
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()

    plot_root = ROOT / "results" / date.today().isoformat() / "plot_good_solution_spread"
    plot_root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in plot_root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out_dir = plot_root / f"v{max(nums, default=0) + 1}_slide"
    out_dir.mkdir()
    fig.savefig(out_dir / "share.png", dpi=200)
    (out_dir / "values.json").write_text(json.dumps({"problems": names, "cim_pct": [s for _, s in cim],
                                                     "long_sa_pct": [s for _, s in sa]}, indent=1), encoding="utf-8")
    print(out_dir / "share.png", cim, sa)


if __name__ == "__main__":
    main()
