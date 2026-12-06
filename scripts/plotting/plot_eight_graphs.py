"""plot_eight_graphs.py — 8 問題で、CIM の解が良い解の近傍に入る割合と、最良解のうち J の上位 10 個の固有ベクトルが占める割合(検証8)。

問題は最良解の上位 10 個の割合が大きい順に並べる。2 枚の棒グラフ(near.png、best_top10.png)と values.json を出す。

  python scripts/plotting/plot_eight_graphs.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPERIMENT_KIND = "plot_eight_graphs"
NEAR = Path("results/2026-12-06/cim_near_good/v4_4graphs_R1500/summary.json")
PREOSC = {
    "G22": "v2_G22_runs64_R1500", "G55": "v3_G55_runs64_R1500", "G70": "v4_G70_runs64_R1500",
    "K2000": "v5_K2000_runs64_R1500", "G1": "v6_G1_runs64_R1500", "G14": "v7_G14_runs64_R1500",
    "G15": "v8_G15_runs64_R1500", "G23": "v9_G23_runs64_R1500",
}
PREOSC_ROOT = Path("results/2026-12-06/cim_preosc_modes")
DEGREE = {"G1": 47.9, "G14": 11.7, "G15": 11.7, "G22": 20.0, "G23": 20.0, "G55": 5.0, "G70": 2.0, "K2000": 1999}
DARK, RED = "#444444", "#d62728"
plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 20, "axes.titlesize": 20, "legend.fontsize": 20,
    "xtick.labelsize": 20, "ytick.labelsize": 16, "font.size": 16,
})


def bars(names, vals, ylabel, fmt, ymax, path, colors):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    b = ax.bar(range(len(names)), vals, 0.62, color=colors)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + ymax * 0.015, fmt(v), ha="center", fontsize=14)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    near = json.loads(NEAR.read_text(encoding="utf-8"))
    rows = []
    for g, run in PREOSC.items():
        pre = json.loads((PREOSC_ROOT / run / "summary.json").read_text(encoding="utf-8"))
        nr = near[g]
        rows.append({"graph": g, "best_top10": pre["spectral"]["best_in_top10"],
                     "w_top10_k_lin": pre["at_k_lin"]["w_top10"]["median"], "k_lin": pre["k_lin"]["median"],
                     "near_good": 100 * nr["share_near_good_in_radius"], "near_best": 100 * nr["share_best_in_radius"],
                     "radius": nr["radius"], "degree": DEGREE[g], "n": nr["n"]})
    rows.sort(key=lambda r: -r["best_top10"])
    names = [r["graph"] for r in rows]
    colors = [RED if r["best_top10"] >= 0.3 else DARK for r in rows]
    root = Path("results") / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(q.name.split("_", 1)[0][1:]) for q in root.iterdir()
            if q.is_dir() and q.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_slide"
    out.mkdir()
    bars(names, [r["near_good"] for r in rows], "良い解の近傍の割合 [%]", lambda v: f"{v:.0f}%" if v >= 1 else f"{v:.1f}%",
         115, out / "near.png", colors)
    bars(names, [r["best_top10"] for r in rows], "上位 10 個が占める割合", lambda v: f"{v:.2f}", 0.62,
         out / "best_top10.png", colors)
    (out / "values.json").write_text(json.dumps({"rows": rows, "near_source": str(NEAR)}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print(out)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
