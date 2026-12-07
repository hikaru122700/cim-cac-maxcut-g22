"""plot_degree_study_slide.py — 検証12 のスライド用の図（約 6×4.6 インチ、文字を大きく）。

plot_degree_study.py が書いた values.json の rank14（14 問題）から、CIM の解と最良解の距離（中央値）を
  rank_degree_slide.png  平均次数の小さい順
  rank_b10_slide.png     b10 の小さい順
に並べた棒グラフを描く。G-set・K2000 と自作の問題は色を分ける。

  python scripts/plotting/plot_degree_study_slide.py results/2026-12-07/plot_degree_study/v2_seven
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

EXPERIMENT_KIND = "plot_degree_study"
ROOT = Path(__file__).resolve().parents[2]
BUILT = {"R3", "R5", "R10", "R40", "G22pm", "B5"}
LABEL = {"G22pm": "G22±"}
PETROL, GRAY = "#4A8399", "#A8B0B8"
plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 20, "axes.titlesize": 20, "legend.fontsize": 20,
    "xtick.labelsize": 20, "ytick.labelsize": 16, "font.size": 16,
    "xtick.direction": "in", "ytick.direction": "in",
})


def panel(items: list[dict], key: str, xlabel: str, path: Path, legend: bool) -> None:
    items = sorted(items, key=lambda r: r[key])
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    cols = [GRAY if r["graph"] in BUILT else PETROL for r in items]
    ax.bar(range(len(items)), [r["d_cim"] for r in items], 0.7, color=cols)
    ax.set_xticks(range(len(items)), [LABEL.get(r["graph"], r["graph"]) for r in items], rotation=90)
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("最良解との距離 d")
    ax.set_xlabel(xlabel)
    if legend:
        hs = [Patch(color=PETROL, label="G-set・K2000"), Patch(color=GRAY, label="自作")]
        ax.legend(handles=hs, loc="upper left", frameon=False, ncol=2, handlelength=1.0, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def out_dir() -> Path:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_slide"
    out.mkdir()
    return out


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: plot_degree_study_slide.py <plot_degree_study の run>")
    src = ROOT / sys.argv[1] / "values.json"
    if not src.exists():
        raise SystemExit(f"values.json がない: {src}")
    v = json.loads(src.read_text(encoding="utf-8"))
    items = v["rank14"]
    if len(items) != 14:
        raise SystemExit(f"rank14 が 14 問題でない: {len(items)}")
    out = out_dir()
    panel(items, "degree", "平均次数の小さい順 →", out / "rank_degree_slide.png", legend=True)
    panel(items, "b10", "上位固有ベクトルの割合の小さい順 →", out / "rank_b10_slide.png", legend=False)
    (out / "source.json").write_text(json.dumps({"values": str(src.relative_to(ROOT)),
                                                 "spearman_d_cim": v["spearman_d_cim"]}, ensure_ascii=False,
                                                indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
