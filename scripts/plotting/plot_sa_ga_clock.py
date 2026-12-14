"""plot_sa_ga_clock.py — SA と GA を、回路のクロック数を横軸にして 1 つのグラフにまとめる(12/7 MTG のアクション)。

横軸:クロック数 / N(N はスピン数、対数)。縦軸:gap = (BKS − カット値) / BKS × 100 [%] の平均。
クロックのモデル(検証9・11 と同じ。モデル A):
  CIM 1 周 = N クロック、SA 1 スイープ = N クロック、TS(GA の局所探索)の 1 反復 = N クロック。交叉は数えない。
線(問題ごとに 1 枚):
  SA(ランダムから)      :1〜1000 スイープ(sa_short_random)と検証9 の SA だけ(1500 + S スイープ)。
                          右端の点は最良解を集めた長い SA(42104 スイープ)
  CIM 1 本 + SA         :検証9。CIM 1500 周 + SA S スイープ
  GA(ランダムから)      :検証11。集団 10、g 世代 → (10 + g) × ts
  CIM 40 本 → 上位 10 + GA :検証11。40 × 1500 + (10 + g) × ts
  0 世代目より前(初期集団の各個体に TS を k 反復かけた途中)は ga_init_ts_curve:ランダム 10 k、CIM 40 × 1500 + 10 k。
入力:results/2026-12-06/equal_clock_sa/v3〜v6、results/2026-12-06/ga_equal_clock/v1_*
出力:results/<今日>/plot_sa_ga_clock/v{N}_slide/{sa_ga_clock.png, values.json}

  python scripts/plotting/plot_sa_ga_clock.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

EXPERIMENT_KIND = "plot_sa_ga_clock"
ROOT = Path(__file__).resolve().parents[2]
SA_RUNS = {"G22": "v3_G22_runs128_R1500", "G55": "v4_G55_runs128_R1500", "G70": "v5_G70_runs128_R1500",
           "K2000": "v6_K2000_runs32_R1500"}
SA_DIR = ROOT / "results" / "2026-12-06" / "equal_clock_sa"
GA_RUN = ROOT / "results" / "2026-12-06" / "ga_equal_clock" / "v1_G22_G55_G70_K2000_pop10_k40_R1500"
R_CIM, K_CIM = 1500, 40
# ランダムな解からの短い SA(1〜1000 スイープ、検証9 と同じ初期解・T0 の選び方)
# 初期集団に TS をかける途中(k 反復)の集団の最良値
GA_INIT = ROOT / "results" / "2026-12-14" / "ga_init_ts_curve" / "v2_G22_G55_G70_K2000_pop10_k40" / "summary.json"
SA_SHORT = ROOT / "results" / "2026-12-14" / "sa_short_random" / "v1_4g_sweeps1to1000" / "summary.json"
# ランダムな解からの長い SA(42104 スイープ、T0 = 検証9 の SA だけと同じ T_ref)。最良解を集めた run の ref の最終 gap。
SA_LONG = {"G22": "2026-11-30/valley_other_graphs/v6_G22_P100_ref960_B1600_T2_R1500",
           "G55": "2026-11-16/valley_other_graphs/v4_G55_P100_ref960_B1600_T0p5",
           "G70": "2026-11-16/valley_other_graphs/v6_G70_P100_ref960_B1600_T0p5",
           "K2000": "2026-11-30/valley_other_graphs/v4_K2000_P6_ref96_B400_T10"}
RED, GRAY, BLACK = "#FF0000", "#9a9a9a", "#000000"

plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 22, "axes.titlesize": 24, "legend.fontsize": 20,
    "xtick.labelsize": 18, "ytick.labelsize": 18, "font.size": 18,
})


def out_dir() -> Path:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    v = 1 + max([int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
                 if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()] or [0])
    out = root / f"v{v}_slide"
    out.mkdir()
    return out


def ga_curve(hist: np.ndarray, bks: float, pop: int, ts: int, offset: float, gmax: int) -> tuple[list, list]:
    """GA の g 世代目(0〜gmax、対数に近い間隔)の平均 gap と、そのクロック数 / N。"""
    gs = np.unique(np.r_[0, np.geomspace(1, gmax, 40).astype(int)])
    gap = 100 * (bks - hist[gs].astype(float)) / bks
    return [float(offset + (pop + g) * ts) for g in gs], [float(x) for x in gap.mean(axis=1)]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--compact", action="store_true", help="スライドの下半分(幅 5.75 インチ)に貼る小さい版")
    compact = ap.parse_args().compact
    meta = json.loads((GA_RUN / "meta.json").read_text(encoding="utf-8"))
    pop = meta["pop"]
    out = out_dir()
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 4.5) if compact else (13, 9.5))
    short = json.loads(SA_SHORT.read_text(encoding="utf-8"))["graphs"]
    ga_init = json.loads(GA_INIT.read_text(encoding="utf-8"))["graphs"]
    values = {}
    for ax, g in zip(axes.ravel(), SA_RUNS):
        sa = json.loads((SA_DIR / SA_RUNS[g] / "summary.json").read_text(encoding="utf-8"))
        rows = sa["rows"]
        x_sa = [r["clocks_per_N"] for r in rows]
        y_sa = [r["sa_only"]["mean"] for r in rows]
        y_cs = [r["cim_plus_sa"]["mean"] for r in rows]
        ref = json.loads((ROOT / "results" / SA_LONG[g] / "summary.json").read_text(encoding="utf-8"))["results"]["ref"]
        rs = [r for r in short[g]["rows"] if r["sweeps"] > 0]   # 0 スイープ(ランダムな解そのもの)は対数軸に描けない
        x_sa_long = [r["clocks_per_N"] for r in rs] + x_sa + [ref["sweeps"]]
        y_sa_long = [r["sa_only"]["mean"] for r in rs] + y_sa + [ref["final_gap"]["mean"]]
        info = meta["graphs"][g]
        z = np.load(GA_RUN / f"{g}.npz")
        ts, bks = info["ga_params"]["ts_iters"], info["bks"]
        gmax = meta["cim_gens"]
        x_gr, y_gr = ga_curve(z["random_history"], bks, pop, ts, 0.0, gmax)
        x_gc, y_gc = ga_curve(z["cim_cut_history"], bks, pop, ts, K_CIM * R_CIM, gmax)
        # 0 世代目より前を足す(k = ts は 0 世代目と同じ点。ランダムの k = 0 は対数軸に描けない)
        pre_r = [r for r in ga_init[g]["random"] if 0 < r["k"] < ts]
        pre_c = [r for r in ga_init[g]["cim_cut"] if r["k"] < ts]
        x_gr = [r["clocks_per_N"] for r in pre_r] + x_gr
        y_gr = [r["gap_mean"] for r in pre_r] + y_gr
        x_gc = [r["clocks_per_N"] for r in pre_c] + x_gc
        y_gc = [r["gap_mean"] for r in pre_c] + y_gc
        ax.plot(x_sa_long, y_sa_long, "o--", color=GRAY, lw=2.5, ms=8, label="SA（ランダムから）")
        ax.plot(x_sa, y_cs, "o-", color=RED, lw=2.5, ms=8, label="CIM 1 本 + SA")
        ax.plot(x_gr, y_gr, "--", color=BLACK, lw=2.5, label="GA（ランダムから）")
        ax.plot(x_gc, y_gc, "-", color=RED, lw=3.5, alpha=0.6, label="CIM 40 本 → 上位 10 + GA")
        ax.set_xscale("log")
        ax.set_yscale("log")
        if compact:
            ax.text(0.97, 0.93, g, transform=ax.transAxes, ha="right", va="top", fontsize=21)
            ax.tick_params(labelsize=17)  # 幅 5 インチに縮めても 9pt 以上
        else:
            ax.set_title(g)
        lo, hi = ax.get_ylim()
        cand = (0.01, 0.1, 1, 10) if compact else (0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50)
        ticks = [t for t in cand if lo <= t <= hi]
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(0.7, 1e8)
        ax.tick_params(direction="in", which="both", top=True, right=True)
        values[g] = {"sa_only": dict(zip(map(str, x_sa_long), y_sa_long)), "cim_plus_sa": dict(zip(map(str, x_sa), y_cs)),
                     "ga_random": {"x": x_gr, "y": y_gr}, "ga_cim40to10": {"x": x_gc, "y": y_gc}, "ts_iters": ts}
    for ax in axes[1]:
        ax.set_xlabel("クロック数 / N", fontsize=19 if compact else None)
    for ax in axes[:, 0]:
        ax.set_ylabel("gap [%]", fontsize=19 if compact else None)
    if compact:
        for ax in axes[0]:
            ax.tick_params(labelbottom=False)
    fig.align_ylabels(axes[:, 0])
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, fontsize=18 if compact else 20,
               handlelength=2.0, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.83 if compact else 0.88), h_pad=0.3 if compact else None)
    fig.savefig(out / ("sa_ga_clock_compact.png" if compact else "sa_ga_clock.png"), dpi=200)
    plt.close(fig)
    (out / "values.json").write_text(json.dumps(values, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
