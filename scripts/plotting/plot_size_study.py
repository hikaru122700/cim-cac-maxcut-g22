"""plot_size_study.py — 頂点数（スピン数）の影響の図（12/14 進捗報告 Appendix）。

平均次数 20・重み 1 のランダムグラフ R20n800・R20n2000・R20n5000 で、
  size_d.png  : CIM の上位 16 本の d（箱ひげ、ひげは最小〜最大）と近傍の大きさ（破線）
  size_in.png : CIM の上位 16 本が近傍に入る割合
入力:各グラフの最新の valley_other_graphs（raw.npz の d_cim_start）と neighborhood_radius（summary.json の radius）
出力:results/<今日>/plot_size_study/v{N}_slide/

  python scripts/plotting/plot_size_study.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPERIMENT_KIND = "plot_size_study"
ROOT = Path(__file__).resolve().parents[2]
GRAPHS = ("R20n800", "R20n2000", "R20n5000")
TOL = 1e-6
GRAY = "#8c8c8c"

plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 26, "legend.fontsize": 22, "xtick.labelsize": 26, "ytick.labelsize": 22, "font.size": 22,
})


def newest(kind: str, pattern: str) -> Path:
    hits = sorted((p for p in (ROOT / "results").glob(f"*/{kind}/{pattern}") if p.is_dir()),
                  key=lambda p: p.stat().st_mtime)
    if not hits:
        raise FileNotFoundError(f"{kind}/{pattern}")
    return hits[-1]


def out_dir() -> Path:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    v = 1 + max([int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
                 if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()] or [0])
    out = root / f"v{v}_slide"
    out.mkdir()
    return out


def main() -> None:
    rows = {}
    for g in GRAPHS:
        v = newest("valley_other_graphs", f"v*_{g}_P100_*")
        r = newest("neighborhood_radius", f"v*_{g}_runs1600")
        d = np.load(v / "raw.npz")["d_cim_start"]
        radius = json.loads((r / "summary.json").read_text(encoding="utf-8"))["radius"]
        rows[g] = {"valley_run": str(v.relative_to(ROOT)), "radius_run": str(r.relative_to(ROOT)), "radius": radius,
                   "d_median": float(np.median(d)), "d_min": float(d.min()), "d_max": float(d.max()),
                   "in_pct": float(100 * np.mean(d <= radius + TOL)), "n_runs": int(d.size)}
    out = out_dir()
    labels = [g.split("n")[1] for g in GRAPHS]

    fig, ax = plt.subplots(figsize=(6, 4.6))
    data = [np.load(ROOT / rows[g]["valley_run"] / "raw.npz")["d_cim_start"] for g in GRAPHS]
    ax.boxplot(data, whis=(0, 100), widths=0.5, patch_artist=True,
               boxprops={"facecolor": GRAY, "linewidth": 1.5}, medianprops={"color": "black", "linewidth": 2},
               whiskerprops={"linewidth": 1.5}, capprops={"linewidth": 1.5})
    for i, g in enumerate(GRAPHS, 1):
        ax.plot([i - 0.4, i + 0.4], [rows[g]["radius"]] * 2, "k--", lw=2.5, label="近傍の大きさ" if i == 1 else None)
    ax.set_xticks(range(1, len(GRAPHS) + 1), labels)
    ax.set_xlabel("頂点数")
    ax.set_ylabel("最良解との距離 $d$")
    ax.set_ylim(0, 0.6)
    ax.legend(loc="lower right", frameon=False)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    fig.tight_layout()
    fig.savefig(out / "size_d.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.6))
    vals = [rows[g]["in_pct"] for g in GRAPHS]
    b = ax.bar(labels, vals, width=0.55, color=GRAY, edgecolor="black", linewidth=1.5)
    ax.bar_label(b, labels=[f"{x:.1f}%" for x in vals], padding=4, fontsize=24)
    ax.set_xlabel("頂点数")
    ax.set_ylabel("近傍に入る割合 [%]")
    ax.set_ylim(0, 118)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    fig.tight_layout()
    fig.savefig(out / "size_in.png", dpi=200)
    plt.close(fig)
    (out / "values.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out)
    print(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
