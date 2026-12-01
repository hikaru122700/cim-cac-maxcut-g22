"""plot_other_graphs_r1500.py — 1500 周でやり直した他の問題の結果を、スライド用の図(約 6×4.6 インチ)にする。

  python scripts/plotting/plot_other_graphs_r1500.py

入力:results/2026-11-30/valley_other_graphs/v6〜v9_*_R1500、cim_pump_valley/v4・v5_*_R1500_*
出力:results/<今日>/plot_other_graphs_r1500/v{N}_slide/{valley,sa_gap,slow}.png
"""

from __future__ import annotations

import json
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
PUMP_RUNS = {"G55": "v4_G55_P10_R1500_slow1-2-4-8", "G70": "v5_G70_P10_R1500_slow1-2-4-8"}
RED, GRAY, BLACK = "#FF0000", "#9a9a9a", "#000000"

plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 22, "axes.titlesize": 22, "legend.fontsize": 20,
    "xtick.labelsize": 20, "ytick.labelsize": 16, "font.size": 16,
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
    names = list(RUNS)
    vals = [100 * load(VALLEY / RUNS[g])["results"]["starts"]["cim_start"]["in_valley"]["0.3"] for g in names]
    fig, ax = plt.subplots(figsize=(6, 4.6))
    bars = ax.bar(names, vals, color=[RED if g == "G22" else GRAY for g in names], width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=18)
    ax.set_ylim(0, 115)
    ax.set_ylabel("近傍内の割合 [%]")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "valley.png", dpi=200)
    plt.close(fig)


def plot_sa_gap(out: Path) -> None:
    names = list(RUNS)
    st = [load(VALLEY / RUNS[g])["results"]["starts"] for g in names]
    cim = [s["cim_final"]["gap"]["mean"] for s in st]
    rnd = [s["random_final"]["gap"]["mean"] for s in st]
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(6, 4.6))
    w = 0.38
    b1 = ax.bar([i - w / 2 for i in x], cim, w, color=RED, label="CIM の解から")
    b2 = ax.bar([i + w / 2 for i in x], rnd, w, color=GRAY, label="ランダムから")
    for bs in (b1, b2):
        for b in bs:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{b.get_height():.2f}",
                    ha="center", fontsize=13)
    ax.set_xticks(list(x), names)
    ax.set_ylim(0, 2.4)
    ax.set_ylabel("BKS とのずれ [%]")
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
    ax.axhline(0.3, color=RED, ls="--", lw=2)
    ax.text(1500, 0.305, "d = 0.3", color=RED, fontsize=16, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1500, 3000, 6000, 12000], ["1500", "3000", "6000", "12000"])
    ax.minorticks_off()
    ax.set_xlim(1200, 20000)
    ax.set_ylim(0.25, 0.5)
    ax.set_xlabel("周回数")
    ax.set_ylabel("最良解との距離 d")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "slow.png", dpi=200)
    plt.close(fig)


def main() -> None:
    out = out_dir()
    plot_valley(out)
    plot_sa_gap(out)
    plot_slow(out)
    print(out)


if __name__ == "__main__":
    main()
