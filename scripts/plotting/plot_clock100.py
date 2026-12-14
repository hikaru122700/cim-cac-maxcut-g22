"""plot_clock100.py — CIM 1 周 = 100 クロックで数えた、SA と GA(論文の設定)の gap(12/14 の指摘)。

クロック数(絶対値、対数):
  CIM 1 周 = 100 クロック(行列演算を 1 周 100 クロックで行う)。CIM 1 本 1500 周 = 15 万クロック。
  SA 1 スイープ = N クロック、TS(GA の局所探索)1 反復 = N クロック(1 スピンを 1 クロックで処理)。交叉は数えない。
線(問題ごとに 1 枚):
  SA(ランダムから)        :sa_short_random(1〜1000 スイープ)、検証9 の SA だけ、長い SA(最良解を集めた run)
  CIM 1 本 + SA           :検証9。15 万 + S × N(S = 0 は CIM の解そのもの)
  GA(ランダムから)        :ga_paper_setting。Wu & Hao の設定(集団 10、初期 2p、TS 10^6 反復)
  CIM 20 本 + GA          :同。初期集団の 2p = 20 個を CIM の解にしたもの
gap が 0(全 run が最良解)の点は対数軸に描けないので、GAP_FLOOR に置く。

  python scripts/plotting/plot_clock100.py <ga_paper_setting の summary.json> [<K2000 の summary.json>]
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
import matplotlib.ticker as mt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_KIND = "plot_clock100"
GRAPHS = ("G22", "G55", "G70", "K2000")
CIM_CLOCKS = 1500 * 100
SA_DIR = ROOT / "results" / "2026-12-06" / "equal_clock_sa"
SA_RUNS = {"G22": "v3_G22_runs128_R1500", "G55": "v4_G55_runs128_R1500", "G70": "v5_G70_runs128_R1500",
           "K2000": "v6_K2000_runs32_R1500"}
SA_SHORT = ROOT / "results" / "2026-12-14" / "sa_short_random" / "v1_4g_sweeps1to1000" / "summary.json"
SA_LONG = {"G22": "2026-11-30/valley_other_graphs/v6_G22_P100_ref960_B1600_T2_R1500",
           "G55": "2026-11-16/valley_other_graphs/v4_G55_P100_ref960_B1600_T0p5",
           "G70": "2026-11-16/valley_other_graphs/v6_G70_P100_ref960_B1600_T0p5",
           "K2000": "2026-11-30/valley_other_graphs/v4_K2000_P6_ref96_B400_T10"}
N = {"G22": 2000, "G55": 5000, "G70": 10000, "K2000": 2000}
GAP_FLOOR = 1e-4
RED, GRAY, BLACK = "#FF0000", "#9a9a9a", "#000000"

plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 19, "legend.fontsize": 18, "xtick.labelsize": 17, "ytick.labelsize": 17, "font.size": 18,
})


def ga_lines(cond: dict) -> tuple[list, list]:
    pre = [r for r in cond["pre_gen0"] if r["clocks"] > 0]
    gens = cond["generations"]
    keep = np.unique(np.r_[0, np.geomspace(1, len(gens) - 1, 60).astype(int)])
    rows = pre + [gens[g] for g in keep]
    rows = sorted(rows, key=lambda r: r["clocks"])
    return [r["clocks"] for r in rows], [max(r["gap_mean"], GAP_FLOOR) for r in rows]


def main() -> None:
    ga = {}
    for f in sys.argv[1:]:
        ga.update(json.loads(Path(f).read_text(encoding="utf-8"))["graphs"])
    missing = [g for g in GRAPHS if g not in ga]
    if missing:
        raise SystemExit(f"GA results missing: {missing}")
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_slide"
    out.mkdir()
    short = json.loads(SA_SHORT.read_text(encoding="utf-8"))["graphs"]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 4.5))
    values = {}
    for ax, g in zip(axes.ravel(), GRAPHS):
        n = N[g]
        rows = json.loads((SA_DIR / SA_RUNS[g] / "summary.json").read_text(encoding="utf-8"))["rows"]
        ref = json.loads((ROOT / "results" / SA_LONG[g] / "summary.json").read_text(encoding="utf-8"))["results"]["ref"]
        rs = [r for r in short[g]["rows"] if r["sweeps"] > 0]
        x_sa = [r["clocks_per_N"] * n for r in rs] + [r["clocks_per_N"] * n for r in rows] + [ref["sweeps"] * n]
        y_sa = [r["sa_only"]["mean"] for r in rs] + [r["sa_only"]["mean"] for r in rows] + [ref["final_gap"]["mean"]]
        x_cs = [CIM_CLOCKS + (r["clocks_per_N"] - 1500) * n for r in rows]
        y_cs = [r["cim_plus_sa"]["mean"] for r in rows]
        x_gr, y_gr = ga_lines(ga[g]["conds"]["random"])
        x_gc, y_gc = ga_lines(ga[g]["conds"]["cim"])
        ax.plot(x_sa, y_sa, "o--", color=GRAY, lw=2.5, ms=6, label="SA（ランダムから）")
        ax.plot(x_cs, y_cs, "o-", color=RED, lw=2.5, ms=6, label="CIM 1 本 + SA")
        ax.plot(x_gr, y_gr, "--", color=BLACK, lw=2.5, label="GA（ランダムから）")
        ax.plot(x_gc, y_gc, "-", color=RED, lw=3.5, alpha=0.6, label="CIM 20 本 + GA")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.text(0.97, 0.93, g, transform=ax.transAxes, ha="right", va="top", fontsize=21)
        lo, hi = ax.get_ylim()
        ax.set_ylim(max(lo, GAP_FLOOR * 0.7), hi)
        ticks = [t for t in (1e-4, 0.01, 0.1, 1, 10) if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]
        ax.yaxis.set_major_locator(mt.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: "0" if v == GAP_FLOOR else f"{v:g}"))
        ax.yaxis.set_minor_formatter(mt.NullFormatter())
        ax.xaxis.set_major_locator(mt.LogLocator(base=10, numticks=6))
        ax.set_xlim(1e3, 1e13)
        ax.tick_params(direction="in", which="both", top=True, right=True)
        values[g] = {"sa_random": [x_sa, y_sa], "cim_plus_sa": [x_cs, y_cs], "ga_random": [x_gr, y_gr],
                     "ga_cim": [x_gc, y_gc]}
    for ax in axes[1]:
        ax.set_xlabel("クロック数")
    for ax in axes[0]:
        ax.tick_params(labelbottom=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("gap [%]")
    fig.align_ylabels(axes[:, 0])
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, handlelength=2.0, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.83), h_pad=0.3)
    fig.savefig(out / "clock100.png", dpi=200)
    plt.close(fig)
    (out / "values.json").write_text(json.dumps(values, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
