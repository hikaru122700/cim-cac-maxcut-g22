"""plot_equal_clock_select.py — 選別を含めて同じクロック数で比べた結果(検証10)の棒グラフ。

  python scripts/plotting/plot_equal_clock_select.py results/2026-12-06/equal_clock_select/v1_G22_P30 ...
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPERIMENT_KIND = "plot_equal_clock_select"
RED, GRAY = "#d62728", "#444444"
plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 20, "legend.fontsize": 20, "xtick.labelsize": 20, "ytick.labelsize": 16, "font.size": 16,
})


def main() -> None:
    runs = [Path(a) for a in sys.argv[1:]]
    if not runs:
        raise SystemExit("usage: plot_equal_clock_select.py RUN_DIR ...")
    rows = []
    for r in runs:
        s = json.loads((r / "summary.json").read_text(encoding="utf-8"))
        rows.append({"graph": s["graph"], "pools": s["pools"], "cim": s["cim_select_sa"]["mean"],
                     "cim_ci95": s["cim_select_sa"]["ci95"], "sa_only": s["sa_only"]["mean"],
                     "sa_ci95": s["sa_only"]["ci95"], "p": s["p"], "source": str(r)})
    root = Path("results") / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(q.name.split("_", 1)[0][1:]) for q in root.iterdir()
            if q.is_dir() and q.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_slide"
    out.mkdir()
    fig, ax = plt.subplots(figsize=(7, 4.8))
    w = 0.38
    x = range(len(rows))
    b1 = ax.bar([i - w / 2 for i in x], [r["cim"] for r in rows], w, yerr=[r["cim_ci95"] for r in rows],
                color=RED, capsize=4, label="CIM＋選別＋SA")
    b2 = ax.bar([i + w / 2 for i in x], [r["sa_only"] for r in rows], w, yerr=[r["sa_ci95"] for r in rows],
                color=GRAY, capsize=4, label="SA だけ")
    top = max(max(r["cim"] + r["cim_ci95"], r["sa_only"] + r["sa_ci95"]) for r in rows)
    for bs, key in ((b1, "cim_ci95"), (b2, "sa_ci95")):
        for b, r in zip(bs, rows):
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + r[key] + top * 0.02, f"{v:.3f}" if v < 0.1 else f"{v:.2f}",
                    ha="center", fontsize=12)
    ax.set_xticks(list(x), [r["graph"] for r in rows])
    ax.set_ylim(0, top * 1.35)
    ax.set_ylabel("BKS とのずれ [%]")
    ax.legend(loc="upper left", frameon=False)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    fig.tight_layout()
    fig.savefig(out / "select.png", dpi=200)
    (out / "values.json").write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
