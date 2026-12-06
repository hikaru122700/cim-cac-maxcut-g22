"""plot_degree_study.py — 検証12(次数の調査)の図と表。

自作グラフ(R3・R5・R10・R40・G22pm・B5)と G22 を並べ、次の 4 つを棒グラフにする。
  b10.png      最良解のうち J の上位 10 個の固有ベクトルが占める割合(b10)
  near.png     CIM の解(各プールの上位 16 本 × 100)が、良い解の近傍に入る割合
  sa_gap.png   CIM の解から始めた SA と、ランダムな解から始めた SA の BKS とのずれ(%)
  base_d.png   最良解を 0.05 だけ崩して始めた SA が、終わりに最良解から離れる距離(中央値)
  rank14.png   8 問題と自作 6 問題の計 14 問題で、CIM の解と最良解の距離(中央値)を
               b10 の順と平均次数の順に並べた 2 枚。順位相関(Spearman)も values.json に書く
values.json に全部の数値を書く。入力は input/degree/study.json に書かれた run の summary.json。

  python scripts/plotting/plot_degree_study.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from scipy.stats import spearmanr

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPERIMENT_KIND = "plot_degree_study"
ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "input" / "degree" / "study.json"
# G22 は 8 問題のときの run(検証3〜8)を使う
G22 = {
    "kind": "G-set", "avg_degree": 20.0, "radius": 0.375,
    "valley_run": "results/2026-11-30/valley_other_graphs/v6_G22_P100_ref960_B1600_T2_R1500",
    "radius_run": "results/2026-12-01/neighborhood_radius/v2_G22_runs1600",
    "preosc_run": "results/2026-12-06/cim_preosc_modes/v2_G22_runs64_R1500",
    "near_run": "results/2026-12-06/cim_near_good/v4_4graphs_R1500",
}
# 8 問題(検証3〜8):valley の run と b10(plot_eight_graphs の values.json)
EIGHT_VALUES = "results/2026-12-06/plot_eight_graphs/v1_slide/values.json"
EIGHT_VALLEY = {
    "G22": "results/2026-11-30/valley_other_graphs/v6_G22_P100_ref960_B1600_T2_R1500",
    "G55": "results/2026-11-30/valley_other_graphs/v7_G55_P100_ref960_B1600_T0p5_R1500",
    "G70": "results/2026-11-30/valley_other_graphs/v8_G70_P100_ref960_B1600_T0p5_R1500",
    "K2000": "results/2026-11-30/valley_other_graphs/v9_K2000_P6_ref96_B400_T10_R1500",
    "G1": "results/2026-12-06/valley_other_graphs/v1_G1_P100_ref960_B1600_T2_R1500",
    "G14": "results/2026-12-06/valley_other_graphs/v2_G14_P100_ref960_B1600_T0p5_R1500",
    "G15": "results/2026-12-06/valley_other_graphs/v3_G15_P100_ref960_B1600_T0p5_R1500",
    "G23": "results/2026-12-06/valley_other_graphs/v4_G23_P100_ref960_B1600_T2_R1500",
}
ORDER = ["R3", "R5", "R10", "G22", "R40", "G22pm", "B5"]
LABEL = {"R3": "R3", "R5": "R5", "R10": "R10", "G22": "G22", "R40": "R40", "G22pm": "G22±", "B5": "B5"}
GRAY, BLUE, RED = "#888888", "#1f77b4", "#d62728"
plt.rcParams.update({
    "font.family": "Yu Gothic", "axes.unicode_minus": False,
    "axes.labelsize": 20, "axes.titlesize": 20, "legend.fontsize": 20,
    "xtick.labelsize": 20, "ytick.labelsize": 16, "font.size": 16,
    "xtick.direction": "in", "ytick.direction": "in",
})


def summary(run: str) -> dict:
    return json.loads((ROOT / run / "summary.json").read_text(encoding="utf-8"))


def row(graph: str, info: dict) -> dict:
    v = summary(info["valley_run"])["results"]["starts"]
    r = summary(info["radius_run"])
    p = summary(info["preosc_run"])
    n = summary(info["near_run"])[graph]
    return {
        "graph": graph, "kind": info["kind"], "degree": float(info["avg_degree"]), "radius": float(r["radius"]),
        "base_d": float(r["final_d_limit"]) / 1.1,
        "b10": float(p["spectral"]["best_in_top10"]), "w10": float(p["at_k_lin"]["w_top10"]["median"]),
        "near_best": 100 * float(n["share_best_in_radius"]), "near_good": 100 * float(n["share_near_good_in_radius"]),
        "d_cim": float(v["cim_start"]["d"]["median"]), "d_random_sa": float(v["random_final"]["d"]["median"]),
        "gap_cim": float(v["cim_final"]["gap"]["mean"]), "gap_random": float(v["random_final"]["gap"]["mean"]),
        "gap_ci95": float(v["cim_final"].get("gap_ci95", 0.0)), "p_cim_vs_random": v.get("sa_gap_cim_vs_random_p"),
        "valley_run": info["valley_run"], "near_run": info["near_run"], "preosc_run": info["preosc_run"],
    }


def rows() -> list[dict]:
    study = json.loads(STUDY.read_text(encoding="utf-8"))
    missing = [g for g in ORDER if g != "G22" and "near_run" not in study.get(g, {})]
    if missing:
        raise SystemExit(f"検証12 が終わっていないグラフ: {missing}")
    return [row(g, G22 if g == "G22" else study[g]) for g in ORDER]


def xlabels(rs: list[dict]) -> list[str]:
    return [f"{LABEL[r['graph']]}\n{r['degree']:g}" for r in rs]


def bars(rs, vals, ylabel, fmt, ymax, path, colors):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    b = ax.bar(range(len(rs)), vals, 0.62, color=colors)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + ymax * 0.015, fmt(v), ha="center", fontsize=14)
    ax.set_xticks(range(len(rs)), xlabels(rs))
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("問題と平均次数")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def pair(rs, path):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = range(len(rs))
    a = [r["gap_random"] for r in rs]
    c = [r["gap_cim"] for r in rs]
    ymax = max(a + c) * 1.25
    ax.bar([i - 0.18 for i in x], a, 0.36, color=GRAY, label="ランダムな解から")
    ax.bar([i + 0.18 for i in x], c, 0.36, color=BLUE, label="CIM の解から")
    for i, (u, v) in enumerate(zip(a, c)):
        ax.text(i - 0.18, u + ymax * 0.015, f"{u:.2f}", ha="center", fontsize=12)
        ax.text(i + 0.18, v + ymax * 0.015, f"{v:.2f}", ha="center", fontsize=12)
    ax.set_xticks(list(x), xlabels(rs))
    ax.set_ylabel("SA の BKS とのずれ (%)")
    ax.set_xlabel("問題と平均次数")
    ax.set_ylim(0, ymax)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def rank14(rs: list[dict]) -> list[dict]:
    eight = {r["graph"]: r for r in json.loads((ROOT / EIGHT_VALUES).read_text(encoding="utf-8"))["rows"]}
    out = {r["graph"]: {"graph": r["graph"], "degree": r["degree"], "b10": r["b10"], "d_cim": r["d_cim"],
                        "d_random_sa": r["d_random_sa"]} for r in rs}
    for g, run in EIGHT_VALLEY.items():
        if g in out:
            continue
        st = summary(run)["results"]["starts"]
        out[g] = {"graph": g, "degree": float(eight[g]["degree"]), "b10": float(eight[g]["best_top10"]),
                  "d_cim": float(st["cim_start"]["d"]["median"]), "d_random_sa": float(st["random_final"]["d"]["median"])}
    return list(out.values())


def rank_panel(ax, items, key, title, fmt):
    items = sorted(items, key=lambda r: r[key])
    ax.bar(range(len(items)), [r["d_cim"] for r in items], 0.65,
           color=[RED if r["graph"] in ORDER and r["graph"] != "G22" else BLUE for r in items])
    for i, r in enumerate(items):
        ax.text(i, r["d_cim"] + 0.008, f"{r['d_cim']:.2f}", ha="center", fontsize=12)
    ax.set_xticks(range(len(items)), [LABEL.get(r["graph"], r["graph"]) + "\n" + fmt(r[key]) for r in items],
                  fontsize=12)
    ax.set_title(title)
    ax.set_ylim(0, 0.5)
    ax.set_ylabel("CIM の解と最良解の距離")


def plot_rank14(items, path) -> dict:
    deg = spearmanr([r["degree"] for r in items], [r["d_cim"] for r in items])
    b10 = spearmanr([r["b10"] for r in items], [r["d_cim"] for r in items])
    fig, axs = plt.subplots(2, 1, figsize=(14, 9))
    rank_panel(axs[0], items, "degree", f"平均次数の順（順位相関 {deg.statistic:.2f}）", lambda v: f"{v:g}")
    rank_panel(axs[1], items, "b10", f"b10 の順（順位相関 {b10.statistic:.2f}）", lambda v: f"{v:.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return {"degree": {"rho": float(deg.statistic), "p": float(deg.pvalue)},
            "b10": {"rho": float(b10.statistic), "p": float(b10.pvalue)}}


def out_dir() -> Path:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_seven"
    out.mkdir()
    return out


def main() -> None:
    rs = rows()
    out = out_dir()
    col = [RED if r["graph"] == "G22" else BLUE for r in rs]
    bars(rs, [r["b10"] for r in rs], "最良解の b10", lambda v: f"{v:.2f}", 1.0, out / "b10.png", col)
    bars(rs, [r["near_good"] for r in rs], "良い解の近傍に\n入る割合 (%)", lambda v: f"{v:.0f}", 115,
         out / "near.png", col)
    bars(rs, [r["base_d"] for r in rs], "0.05 崩した SA の\n終わりの距離", lambda v: f"{v:.2f}", 0.5,
         out / "base_d.png", col)
    pair(rs, out / "sa_gap.png")
    items = rank14(rs)
    rho = plot_rank14(items, out / "rank14.png")
    print("spearman vs d_cim", rho)
    (out / "values.json").write_text(json.dumps({"rows": rs, "rank14": items, "spearman_d_cim": rho},
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rs:
        print(f"{r['graph']:6s} deg {r['degree']:5g} b10 {r['b10']:.3f} w10 {r['w10']:.3f} R {r['radius']:.3f} "
              f"base_d {r['base_d']:.3f} near_best {r['near_best']:5.1f} near_good {r['near_good']:5.1f} "
              f"d_cim {r['d_cim']:.3f} d_rndSA {r['d_random_sa']:.3f} gap cim {r['gap_cim']:.3f} rnd {r['gap_random']:.3f}")
    print(out)


if __name__ == "__main__":
    main()
