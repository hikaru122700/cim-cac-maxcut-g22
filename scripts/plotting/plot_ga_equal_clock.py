"""plot_ga_equal_clock.py — GA の初期集団の比較(検証11)を回路のクロック数にそろえて図にする。

クロック数(N はスピン数、R は CIM の周回数、ts は TS 1 回の反復数、u は TS 1 反復のクロック数):
  CIM で始める条件:n_cim·R·N + (pop + g)·ts·u   (n_cim は cim_all 10 本、cim_cut 40 本)
  ランダム         :(pop + g_r)·ts·u
同じクロック数になるランダムの世代数 g_r = g + floor(n_cim·R·N / (ts·u))。
モデル A は u = N(TS の 1 反復で N 個の利得を 1 個ずつ見る)、モデル B は u = 1(並列の比較器で 1 クロック)。
モデル C は 12/14 の指摘の数え方:CIM 1 周 = 100 クロック、u = N。g_r = g + floor(n_cim·R·100 / (ts·N))。
モデル D は C で u = 1 としたもの(TS 1 反復のクロック数は決まっていないため)。
検定は Mann–Whitney U(両側)、モデルごとに Holm 補正。

  python scripts/plotting/plot_ga_equal_clock.py results/2026-12-06/ga_equal_clock/v1_...
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

EXPERIMENT_KIND = "plot_ga_equal_clock"
EVAL_GENS = (0, 100, 300, 1000)
CONDS = {"cim_all": 10, "cim_cut": 40}
MODELS = {                                         # モデル名 → N から (CIM 1 周のクロック数, TS 1 反復のクロック数)
    "A": lambda n: (n, n),
    "B": lambda n: (n, 1),
    "C": lambda n: (100, n),
    "D": lambda n: (100, 1),                       # C で TS 1 反復を 1 クロックとした場合
}
LABEL = {"random": "ランダム", "cim_all": "CIM 10 本", "cim_cut": "CIM 40 本→上位 10"}
COLOR = {"random": "#444444", "cim_all": "#d62728", "cim_cut": "#ff9896"}
plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False, "axes.labelsize": 20, "axes.titlesize": 20,
    "legend.fontsize": 20, "xtick.labelsize": 16, "ytick.labelsize": 14, "font.size": 14,
})


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj.tolist()


def gaps(hist: np.ndarray, g: int, bks: float) -> np.ndarray:
    return 100 * (bks - hist[g]) / bks


def compare(run: Path) -> list[dict]:
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    R = meta["cim_rounds"]
    rows = []
    for model in MODELS:
        part = []
        for gname, info in meta["graphs"].items():
            z = np.load(run / f"{gname}.npz")
            n, bks, ts = info["n"], info["bks"], info["ga_params"]["ts_iters"]
            cim_clk, u = MODELS[model](n)
            rand = z["random_history"]
            for cond, n_cim in CONDS.items():
                hist = z[f"{cond}_history"]
                for g in EVAL_GENS:
                    gr = g + (n_cim * R * cim_clk) // (ts * u)
                    if gr >= len(rand):
                        raise ValueError(f"{gname} {cond} g={g}: random needs {gr} gens, has {len(rand) - 1}")
                    a, b = gaps(hist, g, bks), gaps(rand, gr, bks)
                    p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
                    part.append({"model": model, "graph": gname, "cond": cond, "g": g, "g_random": int(gr),
                                 "clocks": int(n_cim * R * cim_clk + (meta["pop"] + g) * ts * u),
                                 "cim": float(a.mean()), "cim_ci95": float(1.96 * a.std(ddof=1) / np.sqrt(len(a))),
                                 "random": float(b.mean()), "random_ci95": float(1.96 * b.std(ddof=1) / np.sqrt(len(b))),
                                 "p": p})
        for r, q in zip(part, holm([r["p"] for r in part])):
            r["p_holm"] = q
            r["winner"] = "-" if q >= 0.05 else ("CIM" if r["cim"] < r["random"] else "random")
        rows += part
    return rows


def plot(rows: list[dict], model: str, g: int, path: Path) -> None:
    graphs = list(dict.fromkeys(r["graph"] for r in rows))
    fig, axes = plt.subplots(1, len(graphs), figsize=(4.2 * len(graphs), 4.6))
    for ax, gname in zip(np.atleast_1d(axes), graphs):
        sel = {r["cond"]: r for r in rows if r["model"] == model and r["graph"] == gname and r["g"] == g}
        vals = [("random", sel["cim_all"]["random"], sel["cim_all"]["random_ci95"]),
                ("cim_all", sel["cim_all"]["cim"], sel["cim_all"]["cim_ci95"]),
                ("random", sel["cim_cut"]["random"], sel["cim_cut"]["random_ci95"]),
                ("cim_cut", sel["cim_cut"]["cim"], sel["cim_cut"]["cim_ci95"])]
        xs = [0, 0.8, 2.0, 2.8]
        top = max(v + e for _, v, e in vals)
        for x, (c, v, e) in zip(xs, vals):
            ax.bar(x, v, 0.75, yerr=e, color=COLOR[c], capsize=4)
            ax.text(x, v + e + top * 0.03, f"{v:.3f}" if v < 0.1 else f"{v:.2f}", ha="center", fontsize=12)
        for k, cond in enumerate(("cim_all", "cim_cut")):
            if sel[cond]["winner"] != "-":
                ax.text(0.4 + 2.0 * k, top * 1.22, "*", ha="center", fontsize=20)
        ax.set_xticks([0.4, 2.4], ["10 本", "40→10"])
        ax.set_ylim(0, top * 1.35)
        ax.set_title(gname)
        ax.tick_params(direction="in", which="both", top=True, right=True)
    np.atleast_1d(axes)[0].set_ylabel("gap [%]")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[c]) for c in ("random", "cim_all", "cim_cut")]
    fig.legend(handles, [LABEL[c] for c in ("random", "cim_all", "cim_cut")], loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_slide(rows: list[dict], path: Path, cond: str = "cim_cut", g: int = EVAL_GENS[-1]) -> None:
    """スライド用:行がモデル A・B、列が問題。ランダムと 1 条件の 2 本だけを並べ、縦軸の数字は棒の上の値で示す。"""
    graphs = list(dict.fromkeys(r["graph"] for r in rows))
    fig, axes = plt.subplots(2, len(graphs), figsize=(2.1 * len(graphs), 5.8), squeeze=False)
    for i, model in enumerate(("A", "B")):
        for ax, gname in zip(axes[i], graphs):
            r = next(r for r in rows if r["model"] == model and r["graph"] == gname and r["cond"] == cond and r["g"] == g)
            vals = [("random", r["random"], r["random_ci95"]), (cond, r["cim"], r["cim_ci95"])]
            top = max(v + e for _, v, e in vals)
            for x, (c, v, e) in enumerate(vals):
                ax.bar(x, v, 0.7, yerr=e, color=COLOR[c], capsize=4)
                ax.text(x, v + e + top * 0.04, f"{v:.3f}" if v < 0.1 else f"{v:.2f}", ha="center", fontsize=14)
            if r["winner"] != "-":
                ax.text(0.5, top * 1.32, "*", ha="center", fontsize=22)
            ax.set_xlim(-0.6, 1.6)
            ax.set_ylim(0, top * 1.5)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(gname, fontsize=22)
        axes[i][0].set_ylabel(f"モデル {model}", fontsize=22)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[c]) for c in ("random", cond)]
    fig.legend(handles, [LABEL[c] for c in ("random", cond)], loc="upper center", ncol=2, frameon=False,
               fontsize=20, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: plot_ga_equal_clock.py RUN_DIR")
    run = Path(sys.argv[1])
    rows = compare(run)
    root = Path("results") / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(q.name.split("_", 1)[0][1:]) for q in root.iterdir()
            if q.is_dir() and q.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_slide"
    out.mkdir()
    for model in MODELS:
        for g in (0, EVAL_GENS[-1]):
            plot(rows, model, g, out / f"model{model}_g{g}.png")
    plot_slide(rows, out / "slide_cut.png")
    (out / "values.json").write_text(json.dumps({"source": str(run), "rows": rows}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print(out)
    for r in rows:
        print(f"{r['model']} {r['graph']:6s} {r['cond']:8s} g={r['g']:5d} gr={r['g_random']:6d} "
              f"CIM {r['cim']:.3f} rand {r['random']:.3f} p_holm {r['p_holm']:.2g} {r['winner']}")


if __name__ == "__main__":
    main()
