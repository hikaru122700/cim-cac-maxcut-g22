"""plot_size_check_1214.py — 12/14 進捗報告のスライド用の図(12/7 MTG の指摘への答え)。

  g22_g23_in.png   : CIM の上位 16 本が近傍に入る割合(G22 と G23)
  g22_g23_sa.png   : ランダムな解からの SA(5000 スイープ)の gap(G22 と G23)
  eig_vs_cim.png   : 8 問題の「u1 の符号の d」と「CIM の上位 16 本の d(中央値)」、近傍の大きさ(破線)
入力:results/2026-12-07/eigvec_sign_distance/v1_8graphs/summary.json、valley_other_graphs の summary.json
出力:results/<今日>/plot_size_check_1214/v{N}_slide/

  python scripts/plotting/plot_size_check_1214.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPERIMENT_KIND = "plot_size_check_1214"
ROOT = Path(__file__).resolve().parents[2]
EIG = ROOT / "results" / "2026-12-07" / "eigvec_sign_distance" / "v1_8graphs" / "summary.json"
VALLEY = {"G22": "2026-11-30/valley_other_graphs/v6_G22_P100_ref960_B1600_T2_R1500",
          "G23": "2026-12-06/valley_other_graphs/v4_G23_P100_ref960_B1600_T2_R1500"}
GRAY, LIGHT = "#8c8c8c", "#ffffff"

plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 26, "axes.titlesize": 26, "legend.fontsize": 22,
    "xtick.labelsize": 28, "ytick.labelsize": 22, "font.size": 22,
})


def out_dir() -> Path:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    v = 1 + max([int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
                 if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()] or [0])
    out = root / f"v{v}_slide"
    out.mkdir()
    return out


def style(ax) -> None:
    ax.tick_params(direction="in", which="both", top=True, right=True)


def bars(path: Path, labels: list[str], vals: list[float], ylabel: str, fmt: str, ymax: float) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.6))
    b = ax.bar(labels, vals, width=0.55, color=GRAY, edgecolor="black", linewidth=1.5)
    ax.bar_label(b, labels=[fmt.format(v) for v in vals], padding=4, fontsize=24)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    eig = json.loads(EIG.read_text(encoding="utf-8"))
    out = out_dir()
    gs = ["G22", "G23"]
    inn = [100 * eig[g]["in_neighborhood_top16"] for g in gs]
    bars(out / "g22_g23_in.png", gs, inn, "近傍に入る割合 [%]", "{:.1f}%", 118)
    sa = []
    for g in gs:
        st = json.loads((ROOT / "results" / VALLEY[g] / "summary.json").read_text(encoding="utf-8"))["results"]
        sa.append(st["starts"]["random_final"]["gap"]["mean"])
    bars(out / "g22_g23_sa.png", gs, sa, "gap [%]", "{:.2f}", 0.29)

    order = sorted(eig, key=lambda g: eig[g]["d_sign_u"][0])
    x = range(len(order))
    fig, ax = plt.subplots(figsize=(13, 5.0))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [eig[g]["d_sign_u"][0] for g in order], w, color=LIGHT, edgecolor="black",
           linewidth=1.5, label="$u_1$ を ±1 にした解")
    ax.bar([i + w / 2 for i in x], [eig[g]["d_cim_top16_median"] for g in order], w, color=GRAY,
           edgecolor="black", linewidth=1.5, label="CIM の上位 16 本")
    for i, g in zip(x, order):
        ax.plot([i - 0.45, i + 0.45], [eig[g]["radius"]] * 2, "k--", lw=2.5,
                label="近傍の大きさ" if i == 0 else None)
    ax.set_xticks(list(x), order, fontsize=24)
    ax.set_ylabel("最良解との距離 $d$")
    ax.set_ylim(0, 0.66)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=21, handlelength=1.4, columnspacing=0.8, handletextpad=0.4)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "eig_vs_cim.png", dpi=200)
    plt.close(fig)
    (out / "values.json").write_text(json.dumps({"in_pct": dict(zip(gs, inn)), "sa_gap": dict(zip(gs, sa)),
                                                 "order": order}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
