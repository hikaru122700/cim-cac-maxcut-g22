"""plot_other_graphs_r1500.py — 1500 周でやり直した他の問題の結果を、スライド用の図(約 6×4.6 インチ)にする。

  python scripts/plotting/plot_other_graphs_r1500.py

入力:results/2026-11-30/valley_other_graphs/v6〜v9_*_R1500、cim_pump_valley/v4・v5_*_R1500_*、
      results/2026-12-01/neighborhood_radius/v2〜v5(問題ごとの近傍の半径)
出力:results/<今日>/plot_other_graphs_r1500/v{N}_slide/{valley,radius,sa_gap,slow}.png
  valley.png は問題ごとの半径で数えた近傍内の割合(G22 の 0.3 を流用しない)
"""

from __future__ import annotations

import json

import numpy as np
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPERIMENT_KIND = "plot_other_graphs_r1500"
ROOT = Path(__file__).resolve().parents[2]
VALLEY = ROOT / "results" / "2026-11-30" / "valley_other_graphs"
PUMP = ROOT / "results" / "2026-11-30" / "cim_pump_valley"
RUNS = {"G22": "v6_G22_P100_ref960_B1600_T2_R1500", "G55": "v7_G55_P100_ref960_B1600_T0p5_R1500",
        "G70": "v8_G70_P100_ref960_B1600_T0p5_R1500", "K2000": "v9_K2000_P6_ref96_B400_T10_R1500"}
RADIUS = ROOT / "results" / "2026-12-01" / "neighborhood_radius"
RADIUS_RUNS = {"G22": "v2_G22_runs1600", "G55": "v3_G55_runs1600", "G70": "v4_G70_runs1600",
               "K2000": "v5_K2000_runs400"}
FAIR = Path("results/2026-12-06/fair_random_start/v1_4graphs_S5000")
PUMP_RUNS = {"G55": "v4_G55_P10_R1500_slow1-2-4-8", "G70": "v5_G70_P10_R1500_slow1-2-4-8"}
RED, GRAY, BLACK = "#FF0000", "#9a9a9a", "#000000"
XCAT = 30   # 棒グラフの列名(問題名)の大きさ。スライドで縮めても読めるように(2026-12-07)

plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 22, "axes.titlesize": 22, "legend.fontsize": 20,
    "xtick.labelsize": 22, "ytick.labelsize": 22, "font.size": 22,   # 3.15 インチに縮めても 9pt 以上(2026-12-07)
})


def out_dir() -> Path:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    v = 1 + max([int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
                 if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()] or [0])
    out = root / f"v{v}_slide"
    out.mkdir(parents=True)
    return out


def load(path: Path) -> dict:
    return json.loads((path / "summary.json").read_text(encoding="utf-8"))


def style(ax) -> None:
    ax.tick_params(direction="in", which="both", top=True, right=True)


def plot_valley(out: Path) -> None:
    """CIM の上位の解のうち、その問題の近傍の半径より内側にある割合。"""
    # 2026-12-06 訂正:neighborhood_radius の share_in_radius は float32 の距離を d < r で比べており、
    # r ちょうど(K2000 で 6 本)の判定が丸めで揺れていた。半径は「その距離から始めても戻る」最大の d なので、
    # d ≤ r を近傍内とし、刻み(1/n)より十分小さい TOL を足して比べる。
    names = list(RADIUS_RUNS)
    vals = []
    for g in names:
        r = load(RADIUS / RADIUS_RUNS[g])["radius"]
        d = np.load(VALLEY / RUNS[g] / "raw.npz")["d_cim_start"].astype(np.float64)
        vals.append(100 * float(np.mean(d <= r + 1e-6)))
    fig, ax = plt.subplots(figsize=(6, 4.6))
    bars = ax.bar(names, vals, color=[RED if g == "G22" else GRAY for g in names], width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=22)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("近傍内の割合 [%]")
    ax.tick_params(axis="x", labelsize=XCAT)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "valley.png", dpi=200)
    plt.close(fig)


def plot_radius(out: Path) -> None:
    """最良解を d 崩して SA:最終解の距離の中央値(d = 0.05 のときを 1 とする)。1.1 倍までが近傍。"""
    fig, ax = plt.subplots(figsize=(6, 4.6))
    colors = {"G22": RED, "G55": GRAY, "G70": BLACK, "K2000": "#5a5a5a"}
    styles = {"G22": "o-", "G55": "s-", "G70": "^-", "K2000": "D--"}
    for g, run in RADIUS_RUNS.items():
        s = load(RADIUS / run)
        ds = [float(k) for k in s["b2"]]
        base = s["b2"]["0.050"]["final_d"]["median"]
        ratio = [v["final_d"]["median"] / base for v in s["b2"].values()]
        ax.plot(ds, ratio, styles[g], color=colors[g], lw=2, ms=6)
        i = max(k for k, r in enumerate(ratio) if r <= 4.2)      # 枠内の最後の点の横に名前を書く
        ax.text(ds[i] + 0.012, ratio[i], g, color=colors[g], fontsize=20, va="center")
    ax.axhline(1.1, color=RED, ls="--", lw=2)
    ax.text(0.05, 1.12, "1.1 倍", color=RED, fontsize=20, va="bottom")
    ax.set_xlim(0.03, 0.47)
    ax.set_ylim(0.8, 4.4)
    ax.set_xlabel("開始解の距離 d")
    ax.set_ylabel("最終解の距離の比")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "radius.png", dpi=200)
    plt.close(fig)


def plot_radius_d(out: Path) -> None:
    """最良解を d 崩して SA:最終解と最良解の距離 d の中央値そのもの。☆は近傍の大きさ(1.1 倍以内に収まる最大の d)。"""
    fig, ax = plt.subplots(figsize=(6, 4.6))
    colors = {"G22": RED, "G55": GRAY, "G70": BLACK, "K2000": "#5a5a5a"}
    styles = {"G22": "o-", "G55": "s-", "G70": "^-", "K2000": "D--"}
    label_dy = {"G22": 0.0, "G55": -0.012, "G70": 0.0, "K2000": 0.014}
    for g, run in RADIUS_RUNS.items():
        s = load(RADIUS / run)
        ds = [float(k) for k in s["b2"]]
        fd = [v["final_d"]["median"] for v in s["b2"].values()]
        ax.plot(ds, fd, styles[g], color=colors[g], lw=2, ms=6)
        r = s["radius"]
        k = min(range(len(ds)), key=lambda i: abs(ds[i] - r))
        ax.plot(ds[k], fd[k], "*", color=colors[g], ms=22, mec="white", mew=1.0, zorder=5)
        ax.text(ds[-1] + 0.012, fd[-1] + label_dy[g], g, color=colors[g], fontsize=22, va="center")
    ax.plot([], [], "*", color=BLACK, ms=18, label="近傍の大きさ")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.2)
    ax.set_xlim(0.03, 0.57)
    ax.set_xticks([0.1, 0.2, 0.3, 0.4])
    ax.set_ylim(0, 0.4)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("開始解の距離 d")
    ax.set_ylabel("最終解の距離 d")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "radius_d.png", dpi=200)
    plt.close(fig)


def plot_sa_gap(out: Path) -> None:
    names = list(RUNS)
    st = [load(VALLEY / RUNS[g])["results"]["starts"] for g in names]
    cim = [s["cim_final"]["gap"]["mean"] for s in st]
    # ランダムな解からの SA は、ランダムな解に合った T0(REF_T_START)で回し直した値を使う(2026-12-06 fair_random_start)。
    # valley_other_graphs はランダム側も CIM 側と同じ T0(G55・G70 0.5、K2000 10)で回していた。
    fair = load(FAIR)["results"]
    rnd = [fair[g]["random_fair_t0"]["mean"] for g in names]
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(6, 4.6))
    w = 0.38
    b1 = ax.bar([i - w / 2 for i in x], cim, w, color=RED, label="CIM の解から")
    b2 = ax.bar([i + w / 2 for i in x], rnd, w, color=GRAY, label="ランダムから")
    for c, r, bc, br in zip(cim, rnd, b1, b2):      # 高さが近い組は、右の数字を上にずらして重ねない
        ax.text(bc.get_x() + bc.get_width() / 2, c + 0.03, f"{c:.2f}", ha="center", fontsize=20)
        yr = max(r, c + 0.15) if abs(r - c) < 0.15 else r
        ax.text(br.get_x() + br.get_width() / 2, yr + 0.03, f"{r:.2f}", ha="center", fontsize=20)
    ax.set_xticks(list(x), names)
    ax.tick_params(axis="x", labelsize=XCAT)
    ax.set_ylim(0, 1.4)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("gap [%]")   # 「ずれ」と書かない(2026-12-07)
    ax.legend(loc="upper left", frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "sa_gap.png", dpi=200)
    plt.close(fig)


def plot_slow(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.6))
    for g, color in (("G55", RED), ("G70", BLACK)):
        res = load(PUMP / PUMP_RUNS[g])["results"]
        ks = sorted(res, key=lambda s: int(s[1:]))
        rounds = [res[k]["rounds"] for k in ks]
        d = [res[k]["top"]["d"]["median"] for k in ks]
        ax.plot(rounds, d, "o-", color=color, lw=2.5, ms=9)
        ax.text(rounds[-1] * 1.08, d[-1], g, color=color, fontsize=22, va="center")
    for g, color in (("G55", RED), ("G70", BLACK)):       # 問題ごとの近傍の半径
        r = load(RADIUS / RADIUS_RUNS[g])["radius"]
        ax.axhline(r, color=color, ls="--", lw=2)
        ax.text(1500, r + 0.005, f"{g} の近傍の大きさ {r:g}", color=color, fontsize=20, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1500, 3000, 6000, 12000], ["1500", "3000", "6000", "12000"])
    ax.minorticks_off()
    ax.set_xlim(1200, 20000)
    ax.set_ylim(0.1, 0.5)
    ax.set_xlabel("周回数")
    ax.set_ylabel("最良解との距離 d")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "slow.png", dpi=200)
    plt.close(fig)


def plot_d_hist(out: Path) -> None:
    """CIM の出力(各プールのカット値の上位 16 本)と最良解の距離 d の分布。問題ごとに 1 段、破線は近傍の大きさ。"""
    names = list(RUNS)
    bins = np.arange(0, 0.5 + 1e-9, 0.02)
    fig, axes = plt.subplots(len(names), 1, figsize=(6, 5.0), sharex=True)
    for ax, g in zip(axes, names):
        d = np.load(VALLEY / RUNS[g] / "raw.npz")["d_cim_start"].astype(np.float64)
        w = np.full(d.size, 100.0 / d.size)
        ax.hist(d, bins=bins, weights=w, color=GRAY, edgecolor="white", lw=0.5)   # 4 問題とも同じ灰色(2026-12-07)
        r = load(RADIUS / RADIUS_RUNS[g])["radius"]
        ax.axvline(r, ymax=0.3 if g == "G22" else 1.0, color=BLACK, ls="--", lw=2)   # G22 は凡例と重ねない
        ax.text(0.01, 0.95, g, transform=ax.transAxes, ha="left", va="top", fontsize=26)
        ax.set_ylim(0, 45)
        ax.set_yticks([0, 40])
        style(ax)
    axes[0].plot([], [], "--", color=BLACK, lw=2, label="近傍の大きさ")
    axes[0].legend(loc="upper right", bbox_to_anchor=(1.0, 1.04), frameon=False, handlelength=1.2, handletextpad=0.3,
                   fontsize=20, facecolor="white", framealpha=1)
    axes[-1].set_xlim(0, 0.5)
    axes[-1].set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    axes[-1].set_xlabel("最良解との距離 d")
    fig.supylabel("割合 [%]", fontsize=22)
    fig.tight_layout(h_pad=0.2)
    fig.savefig(out / "d_hist.png", dpi=200)
    plt.close(fig)


def plot_d_box(out: Path) -> None:
    """CIM の出力(各プールのカット値の上位 16 本)と最良解の距離 d の分布を、問題ごとの箱ひげで 1 枚に。
    箱は 25〜75%、中の線は中央値、ひげは 5〜95%。横線(黒の破線)は問題ごとの近傍の大きさ。4 問題とも灰色。"""
    names = list(RUNS)
    data = [np.load(VALLEY / RUNS[g] / "raw.npz")["d_cim_start"].astype(np.float64) for g in names]
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.boxplot(data, positions=range(len(names)), widths=0.55, whis=(5, 95), showfliers=False, patch_artist=True,
               boxprops={"facecolor": GRAY, "edgecolor": BLACK, "lw": 1.5},
               medianprops={"color": BLACK, "lw": 3}, whiskerprops={"lw": 1.5}, capprops={"lw": 1.5})
    for i, g in enumerate(names):
        r = load(RADIUS / RADIUS_RUNS[g])["radius"]
        ax.plot([i - 0.42, i + 0.42], [r, r], "--", color=BLACK, lw=2.5, label="近傍の大きさ" if i == 0 else None)
    ax.set_xticks(range(len(names)), names)
    ax.tick_params(axis="x", labelsize=XCAT)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 0.6)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylabel("最良解との距離 d")
    ax.legend(loc="upper left", frameon=False, handlelength=1.5)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "d_box.png", dpi=200)
    plt.close(fig)


def plot_d_box_raw(out: Path) -> None:
    """CIM の出力と最良解の距離 d:選抜なし(各 256 本の seed 順の先頭 16 本、白)と選抜あり(カット値の上位 16 本、灰)を
    問題ごとに並べた箱ひげ。箱は 25〜75%、中の線は中央値、ひげは最小値〜最大値(2026-12-07 に 5〜95% から変更)。黒の破線は問題ごとの近傍の大きさ。"""
    names = list(RUNS)
    fig, ax = plt.subplots(figsize=(6, 4.6))
    w = 0.34
    for key, dx, face, lab in (("d_cim_raw", -0.19, "white", "選抜なし"), ("d_cim_start", 0.19, GRAY, "選抜あり")):
        data = [np.load(VALLEY / RUNS[g] / "raw.npz")[key].astype(np.float64) for g in names]
        ax.boxplot(data, positions=[i + dx for i in range(len(names))], widths=w, whis=(0, 100), showfliers=False,
                   patch_artist=True, boxprops={"facecolor": face, "edgecolor": BLACK, "lw": 1.5},
                   medianprops={"color": BLACK, "lw": 3}, whiskerprops={"lw": 1.5}, capprops={"lw": 1.5})
        ax.bar([0], [0], color=face, edgecolor=BLACK, label=lab)          # 凡例用(高さ 0)
    for i, g in enumerate(names):
        r = load(RADIUS / RADIUS_RUNS[g])["radius"]
        ax.plot([i - 0.45, i + 0.45], [r, r], "--", color=BLACK, lw=2.5, label="近傍の大きさ" if i == 0 else None)
    ax.set_xticks(range(len(names)), names)
    ax.tick_params(axis="x", labelsize=26)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 0.78)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylabel("最良解との距離 d")
    h, l = ax.get_legend_handles_labels()
    order = [l.index(k) for k in ("選抜なし", "選抜あり", "近傍の大きさ")]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", frameon=False, ncol=2,
              handlelength=1.2, handletextpad=0.3, columnspacing=0.8, fontsize=20, borderaxespad=0.2)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "d_box_raw.png", dpi=200)
    plt.close(fig)


ALL_D = ROOT / "results" / "2026-12-07" / "cim_all_d"
ALL_D_RUNS = {"G22": "v2_G22_P20_R1500", "G55": "v3_G55_P20_R1500", "G70": "v4_G70_P20_R1500",
              "K2000": "v5_K2000_P2_R1500"}


def plot_d_box_all(out: Path) -> None:
    """CIM の出力と最良解の距離 d:選抜なし(各回 256 本すべて、白)と選抜あり(そのうちカット値の上位 16 本、灰)。
    同じ回(G22・G55・G70 は 20 回、K2000 は 2 回)から取るので、選抜ありは選抜なしの一部。
    箱は 25〜75%、中の線は中央値、ひげは最小値〜最大値。黒の破線は問題ごとの近傍の大きさ。"""
    names = list(ALL_D_RUNS)
    fig, ax = plt.subplots(figsize=(6, 4.6))
    w = 0.34
    for key, dx, face, lab in (("d_all", -0.19, "white", "選抜なし（256 本）"), ("d_top", 0.19, GRAY, "選抜あり（16 本）")):
        data = [np.load(ALL_D / ALL_D_RUNS[g] / "raw.npz")[key].ravel() for g in names]
        ax.boxplot(data, positions=[i + dx for i in range(len(names))], widths=w, whis=(0, 100), showfliers=False,
                   patch_artist=True, boxprops={"facecolor": face, "edgecolor": BLACK, "lw": 1.5},
                   medianprops={"color": BLACK, "lw": 3}, whiskerprops={"lw": 1.5}, capprops={"lw": 1.5})
        ax.bar([0], [0], color=face, edgecolor=BLACK, label=lab)          # 凡例用(高さ 0)
    for i, g in enumerate(names):
        r = load(RADIUS / RADIUS_RUNS[g])["radius"]
        ax.plot([i - 0.45, i + 0.45], [r, r], "--", color=BLACK, lw=2.5, label="近傍の大きさ" if i == 0 else None)
    ax.set_xticks(range(len(names)), names)
    ax.tick_params(axis="x", labelsize=26)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 0.68)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylabel("最良解との距離 d")
    h, l = ax.get_legend_handles_labels()
    order = [l.index(k) for k in ("選抜なし（256 本）", "選抜あり（16 本）", "近傍の大きさ")]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", frameon=False, ncol=2,
              handlelength=1.0, handletextpad=0.25, columnspacing=0.6, fontsize=18, borderaxespad=0.15, labelspacing=0.15)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "d_box_all.png", dpi=200)
    plt.close(fig)


PLOTS = {"d_box_all": plot_d_box_all, "d_box_raw": plot_d_box_raw, "d_box": plot_d_box, "d_hist": plot_d_hist, "valley": plot_valley, "radius": plot_radius, "radius_d": plot_radius_d, "sa_gap": plot_sa_gap,
         "slow": plot_slow}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=tuple(PLOTS), help="描く図(省略時は全部)")
    args = ap.parse_args()
    out = out_dir()
    for name in args.only or PLOTS:
        PLOTS[name](out)
    print(out)


if __name__ == "__main__":
    main()
