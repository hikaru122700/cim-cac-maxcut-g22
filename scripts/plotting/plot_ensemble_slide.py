"""20 グラフの調査（ensemble_features）を、進捗報告のスライド用に 2 枚の図にする。

python scripts/plotting/plot_ensemble_slide.py <ensemble_features の vN ディレクトリ>
- scatter.png : 横軸 最良解のうち上位 3 本の固有ベクトルの成分の割合、縦軸 CIM の上位 16 本の d（中央値）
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
    "axes.labelsize": 24, "axes.titlesize": 24, "xtick.labelsize": 20, "ytick.labelsize": 20, "font.size": 20,
})
# 前もって決めていた特徴（k = 1・3・10・30 と、グラフの性質）。表示名は資料の言葉にそろえる
FEATURES = [
    ("proj_top3", "上位 3 本の割合"),
    ("proj_top10", "上位 10 本の割合"),
    ("proj_top30", "上位 30 本の割合"),
    ("deg_sd", "次数のばらつき"),
    ("triangles", "三角形の数"),
    ("gap12", "固有値の間隔"),
]


# 名前が重なる G23・G24・G26 は、点の左右に振り分ける
LABEL_OFFSET = {"G23": (-46, 8), "G26": (8, 6), "G24": (-46, -22)}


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
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    for r in rows:
        g = r["graph"]
        color = "#FF0000" if g == "G22" else ("#1f4e9c" if g.startswith("G") else "#9a9a9a")
        ax.scatter(r["proj_top3"], r["cim_d_median"], s=110, color=color, zorder=3)
        if g.startswith("G"):
            ax.annotate(g, (r["proj_top3"], r["cim_d_median"]), xytext=LABEL_OFFSET.get(g, (6, 4)), textcoords="offset points",
                        fontsize=20, color=color)
    ax.set_xlabel("上位 3 本の成分の割合")
    ax.set_ylabel("CIM の解の $d$（中央値）")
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
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    labels = [s["label"] for s in stats][::-1]
    vals = [s["rho"] for s in stats][::-1]
    colors = ["#FF0000" if s["feature"] == "proj_top3" else "#9a9a9a" for s in stats][::-1]
    bars = ax.barh(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        inside = abs(v) > 0.5  # 長い棒は数字を棒の中に書き、項目名と重ねない
        x = v / 2 if inside else v + (0.03 if v >= 0 else -0.03)
        ax.text(x, b.get_y() + b.get_height() / 2, f"{v:+.2f}", va="center", fontsize=20,
                ha="center" if inside else ("left" if v >= 0 else "right"), color="white" if inside else "black")
    ax.axvline(0, color="black", lw=1)
    ax.set_xlim(-1, 1)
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
