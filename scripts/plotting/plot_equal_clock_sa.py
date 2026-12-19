"""plot_equal_clock_sa.py — 回路のクロック数をそろえた CIM＋SA と SA だけの比較(検証9)の図と検定。

各 S で、両者とも平均が最も良い T0 の本数分の結果を使い、Mann–Whitney 両側検定(4 問題 × 6 点で Holm 補正)をする。

  python scripts/plotting/plot_equal_clock_sa.py results/2026-12-06/equal_clock_sa/v3_G22_runs128_R1500 ...
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

EXPERIMENT_KIND = "plot_equal_clock_sa"
plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 20, "axes.titlesize": 20, "legend.fontsize": 20,
    "xtick.labelsize": 16, "ytick.labelsize": 16, "font.size": 16,
})


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def load(run: Path) -> dict:
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    raw = np.load(run / "raw.npz")
    grid = [f"{t:g}" for t in s["t0_grid"]]
    rows = []
    for r in s["rows"]:
        S = r["S"]
        ic = grid.index(r["best_t0"]["cim_plus_sa"])
        ir = grid.index(r["best_t0"]["sa_only"])
        gc = raw[f"gap_cim_S{S}_T{ic}"]
        gr = raw[f"gap_rand_S{S}_T{ir}"]
        p = float(mannwhitneyu(gc, gr, alternative="two-sided").pvalue)
        rows.append({"S": S, "clocks_per_N": r["clocks_per_N"], "cim_mean": float(gc.mean()),
                     "cim_ci95": float(1.96 * gc.std(ddof=1) / np.sqrt(len(gc))), "sa_mean": float(gr.mean()),
                     "sa_ci95": float(1.96 * gr.std(ddof=1) / np.sqrt(len(gr))), "p": p,
                     "t0_cim": r["best_t0"]["cim_plus_sa"], "t0_sa": r["best_t0"]["sa_only"]})
    return {"graph": s["graph"], "runs": s["runs"], "rows": rows, "source": str(run)}


def main() -> None:
    runs = [Path(a) for a in sys.argv[1:]]
    if not runs:
        raise SystemExit("usage: plot_equal_clock_sa.py RUN_DIR ...")
    data = [load(r) for r in runs]
    flat = [row["p"] for d in data for row in d["rows"]]
    adj = holm(flat)
    k = 0
    for d in data:
        for row in d["rows"]:
            row["p_holm"] = adj[k]
            k += 1
    root = Path("results") / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(q.name.split("_", 1)[0][1:]) for q in root.iterdir()
            if q.is_dir() and q.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_slide"
    out.mkdir()
    fig, axes = plt.subplots(1, len(data), figsize=(5.2 * len(data), 5.2))
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, data):
        x = [r["clocks_per_N"] for r in d["rows"]]
        ax.errorbar(x, [r["cim_mean"] for r in d["rows"]], yerr=[r["cim_ci95"] for r in d["rows"]],
                    color="#d62728", marker="o", lw=2.5, ms=8, capsize=4, label="CIM＋SA")
        ax.errorbar(x, [r["sa_mean"] for r in d["rows"]], yerr=[r["sa_ci95"] for r in d["rows"]],
                    color="#444444", marker="s", lw=2.5, ms=8, capsize=4, label="SA だけ")
        ax.set_xscale("log")
        if min(x) >= 1000:                         # CIM 1 周 = N クロックの run(x は 1500〜11500)
            ax.set_xticks([1500, 3000, 10000])
            ax.set_xticklabels(["1500", "3000", "10000"])
        else:                                      # CIM 1 周 = 100 クロックの run(x は 15〜10075)
            ax.set_xlim(10, 15000)
            ax.set_xticks([100, 1000, 10000])
            ax.set_xticklabels(["100", "1000", "10000"])
        ax.minorticks_off()
        ax.set_title(d["graph"])
        ax.set_xlabel("クロック数 ／ N")
        ax.set_ylim(bottom=0)
        ax.tick_params(direction="in", which="both", top=True, right=True)
    axes[0].set_ylabel("gap [%]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(out / "equal_clock.png", dpi=200, bbox_inches="tight")
    (out / "values.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)
    for d in data:
        for r in d["rows"]:
            print(d["graph"], r["clocks_per_N"], f"{r['cim_mean']:.3f} vs {r['sa_mean']:.3f}",
                  f"p={r['p']:.2g} holm={r['p_holm']:.2g}")


if __name__ == "__main__":
    main()
