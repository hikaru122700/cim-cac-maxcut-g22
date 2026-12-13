"""20 グラフの調査（ensemble_features）を、進捗報告のスライド用に 2 枚の図にする。

python scripts/plotting/plot_ensemble_slide.py <ensemble_features の vN ディレクトリ>
- scatter.png : 横軸 最良解のうち、J の固有ベクトルを固有値の大きい順に並べた上位 3 本の向きにある成分の割合、縦軸 CIM の上位 16 本の d（中央値）
- rho.png     : 特徴ごとの、CIM の d との順位相関（スピアマン、20 グラフ）
出力は results/<今日>/plot_ensemble_slide/vN_slide/。
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

EXPERIMENT_KIND = "plot_ensemble_slide"
plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 26, "axes.titlesize": 26, "xtick.labelsize": 24, "ytick.labelsize": 24, "font.size": 24,
})
# 前もって決めていた特徴（k = 1・3・10・30 と、グラフの性質）。表示名は資料の言葉にそろえる
FEATURES = [
    ("proj_top3", "固有ベクトル上位 3 本の割合"),
    ("proj_top10", "固有ベクトル上位 10 本の割合"),
    ("proj_top30", "固有ベクトル上位 30 本の割合"),
    ("deg_sd", "次数のばらつき"),
    ("triangles", "三角形の数"),
    ("gap12", "固有値の間隔"),
    ("sa_from_d005_final_d", "SA で戻した後の $d$"),  # 解きやすさの目安（最良解を 5% 崩して SA で戻した後の d）
]


# 名前が重なる G23・G24・G26 は、点の左右に振り分ける
LABEL_OFFSET = {"G23": (-58, 8), "G26": (8, 6), "G24": (-58, -26)}


def out_dir() -> Path:
    root = Path("results") / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir() if p.is_dir() and p.name[1:].split("_", 1)[0].isdigit()]
    d = root / f"v{max(nums, default=0) + 1}_slide"
    d.mkdir()
    return d


def style(ax) -> None:
    ax.tick_params(direction="in", which="both", top=True, right=True)


def scatter(rows: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.4))  # 順位相関の図を外し、横に広げる
    for r in rows:
        g = r["graph"]
        color = "#000000" if g == "G22" else ("#1f4e9c" if g.startswith("G") else "#9a9a9a")
        ax.scatter(r["proj_top3"], r["cim_d_median"], s=110, color=color, zorder=3)
        if g in ("G22", "G25"):  # G23・G24・G26 は点が重なるので、名前は右下の注記にまとめる
            ax.annotate(g, (r["proj_top3"], r["cim_d_median"]), xytext=LABEL_OFFSET.get(g, (6, 4)), textcoords="offset points",
                        fontsize=24, color=color)
    ax.text(0.97, 0.96, "青：G23〜G26", transform=ax.transAxes, ha="right", va="top", fontsize=24, color="#1f4e9c")
    ax.text(0.97, 0.83, "灰：作った 15 個", transform=ax.transAxes, ha="right", va="top", fontsize=24, color="#7a7a7a")
    ax.set_ylim(0.12, 0.58)  # 上に注記の場所を空ける
    ax.set_xlabel("$J$ の固有ベクトル上位 3 本の割合")
    ax.set_ylabel("CIM の解の $d$")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def rho_bars(rows: list[dict], path: Path) -> list[dict]:
    y = [r["cim_d_median"] for r in rows]
    stats = []
    for key, label in FEATURES:
        rho, p = spearmanr([r[key] for r in rows], y)
        stats.append({"feature": key, "label": label, "rho": float(rho), "p": float(p)})
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    labels = [s["label"] for s in stats][::-1]
    vals = [s["rho"] for s in stats][::-1]
    colors = ["#1f4e9c" if s["feature"] == "proj_top3" else "#9a9a9a" for s in stats][::-1]
    bars = ax.barh(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        inside = abs(v) > 0.5  # 長い棒は数字を棒の中に書き、項目名と重ねない
        x = v / 2 if inside else v + (0.03 if v >= 0 else -0.03)
        ax.text(x, b.get_y() + b.get_height() / 2, f"{v:+.2f}", va="center", fontsize=22,
                ha="center" if inside else ("left" if v >= 0 else "right"), color="white" if inside else "black")
    ax.axvline(0, color="black", lw=1)
    ax.set_xlim(-1.3, 1.3)
    ax.set_xticks([-1, 0, 1])
    ax.set_xlabel("$d$ との順位相関")
    ax.tick_params(axis="y", labelsize=22)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return stats


def main() -> None:
    src = Path(sys.argv[1])
    rows = json.loads((src / "summary.json").read_text(encoding="utf-8"))["rows"]
    out = out_dir()
    scatter(rows, out / "scatter.png")
    stats = rho_bars(rows, out / "rho.png")
    (out / "rho.json").write_text(json.dumps({"source": str(src), "n": len(rows), "stats": stats},
                                             ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
