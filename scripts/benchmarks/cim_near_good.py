"""cim_near_good.py — CIM の解は、最良解ではないほかの良い解の近傍にあるか(検証4)、
CIM の解どうしはまとまっているか(検証5)。

12/7 の検証3 で、CIM の上位の解が最良解の近傍に入るのは G22 だけだった。
G55・G70・K2000 では良い解が 1 か所にまとまっていないので、
「CIM の解は最良解の近くではないが、ほかの良い解の近くにはある」のかを確かめる。

  良い解:参照解を集めた長い SA(42104 スイープ)の最終解すべて(good_solution_spread の raw.npz)。
  CIM の解:valley_other_graphs(1500 周)の各プールのカット上位 16 本。
  近傍:問題ごとの半径(results/2026-12-01/neighborhood_radius)。半径以下(d ≤ r)を近傍内とする。半径は「その距離から始めても戻る」最大の d なので、r ちょうども近傍に入れる。
  d は 1/n 刻みなので、float32 の丸めで r ちょうどの判定が揺れないよう TOL を足して比べる。

  python scripts/benchmarks/cim_near_good.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.algo_registry import DEGREE_STUDY, load_context  # noqa: E402
from scripts.benchmarks.bks_set_distance import canonical, dist_matrix  # noqa: E402

EXPERIMENT_KIND = "cim_near_good"
RADIUS = {"G22": 0.375, "G55": 0.175, "G70": 0.25, "K2000": 0.175,
          # 2026-12-06 に測った新しい 4 問題(results/2026-12-06/neighborhood_radius)
          "G1": 0.325, "G14": 0.1, "G15": 0.05, "G23": 0.275}
# 検証12(次数の調査)の自作グラフ:input/degree/study.json から足す
RADIUS.update({g: float(v["radius"]) for g, v in DEGREE_STUDY.items() if "radius" in v})
CIM_TOP = 16
TOL = 1e-6   # d の刻み(1/n ≥ 1e-4)より十分小さい
RUNS = {
    "G22": ("results/2026-11-30/valley_other_graphs/v6_G22_P100_ref960_B1600_T2_R1500",
            "results/2026-12-03/good_solution_spread/v2_G22_R960"),
    "G55": ("results/2026-11-30/valley_other_graphs/v7_G55_P100_ref960_B1600_T0p5_R1500",
            "results/2026-12-03/good_solution_spread/v3_G55_R960"),
    "G70": ("results/2026-11-30/valley_other_graphs/v8_G70_P100_ref960_B1600_T0p5_R1500",
            "results/2026-12-04/good_solution_spread/v1_G70_R960"),
    "K2000": ("results/2026-11-30/valley_other_graphs/v9_K2000_P6_ref96_B400_T10_R1500",
              "results/2026-12-04/good_solution_spread/v2_K2000_R96"),
    "G1": ("results/2026-12-06/valley_other_graphs/v1_G1_P100_ref960_B1600_T2_R1500",
            "results/2026-12-06/good_solution_spread/v1_G1_R960"),
    "G14": ("results/2026-12-06/valley_other_graphs/v2_G14_P100_ref960_B1600_T0p5_R1500",
            "results/2026-12-06/good_solution_spread/v2_G14_R960"),
    "G15": ("results/2026-12-06/valley_other_graphs/v3_G15_P100_ref960_B1600_T0p5_R1500",
            "results/2026-12-06/good_solution_spread/v3_G15_R960"),
    "G23": ("results/2026-12-06/valley_other_graphs/v4_G23_P100_ref960_B1600_T2_R1500",
            "results/2026-12-06/good_solution_spread/v4_G23_R960"),
}
# 検証12(次数の調査)の自作グラフ:input/degree/study.json から足す
RUNS.update({g: (v["valley_run"], v["good_run"]) for g, v in DEGREE_STUDY.items() if "good_run" in v})


def describe(x: np.ndarray) -> dict:
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(med), "q1": float(q1), "q3": float(q3),
            "min": float(x.min()), "max": float(x.max())}


def gap_pct(cut: np.ndarray, bks: float) -> np.ndarray:
    return (bks - cut) / bks * 100.0


def analyze(graph: str) -> tuple[dict, dict]:
    ctx = load_context(graph)
    valley_dir, good_dir = (ROOT / p for p in RUNS[graph])
    v = np.load(valley_dir / "raw.npz")
    g = np.load(good_dir / "raw.npz")
    r = RADIUS[graph]
    cim = canonical(v["cim_top"])
    good = canonical(g["signs"])
    good_cut = np.asarray(g["cut"], np.float64)
    best = canonical(v["refs"][:1])
    cim_cut = ctx.score(cim).astype(np.float64)
    if not np.array_equal(ctx.score(good).astype(np.float64), good_cut):
        raise RuntimeError(f"{graph}: good solutions do not rescore to the recorded cuts")

    # 検証4:CIM の解から最も近い良い解まで
    d_cg = dist_matrix(cim, good).astype(np.float64)
    near = d_cg.argmin(axis=1)
    d_near = d_cg[np.arange(len(cim)), near]
    d_best = dist_matrix(cim, best)[:, 0].astype(np.float64)
    # 良い解のうち、CIM の解の半径内に 1 本でも入る良い解の数
    hits_per_cim = (d_cg <= r + TOL).sum(axis=1)

    # 検証5:CIM の解どうし(同じプールの上位 16 本どうし/違うプールどうし)
    pools = len(cim) // CIM_TOP
    within, across = [], []
    d_cc = dist_matrix(cim, cim).astype(np.float64)
    pool_id = np.repeat(np.arange(pools), CIM_TOP)
    iu = np.triu_indices(len(cim), 1)
    same = pool_id[iu[0]] == pool_id[iu[1]]
    within = d_cc[iu][same]
    across = d_cc[iu][~same]

    res = {
        "graph": graph, "n": ctx.n, "bks": float(ctx.bks), "radius": r,
        "cim_count": int(len(cim)), "good_count": int(len(good)), "pools": int(pools),
        "cim_gap_pct": describe(gap_pct(cim_cut, ctx.bks)),
        "good_gap_pct": describe(gap_pct(good_cut, ctx.bks)),
        "d_cim_to_best": describe(d_best), "share_best_in_radius": float(np.mean(d_best <= r + TOL)),
        "d_cim_to_nearest_good": describe(d_near), "share_near_good_in_radius": float(np.mean(d_near <= r + TOL)),
        "nearest_good_gap_pct": describe(gap_pct(good_cut[near], ctx.bks)),
        "good_in_radius_per_cim": describe(hits_per_cim.astype(np.float64)),
        "d_cim_within_pool": describe(within), "share_within_pool_in_radius": float(np.mean(within <= r + TOL)),
        "d_cim_across_pool": describe(across), "share_across_pool_in_radius": float(np.mean(across <= r + TOL)),
        "valley_run": RUNS[graph][0], "good_run": RUNS[graph][1],
    }
    arrays = {f"{graph}_d_best": d_best, f"{graph}_d_near": d_near, f"{graph}_near_cut": good_cut[near],
              f"{graph}_cim_cut": cim_cut, f"{graph}_within": within, f"{graph}_across": across}
    return res, arrays


def main() -> None:
    kind_root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    kind_root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in kind_root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    only = sys.argv[1:] or list(RUNS)
    out = kind_root / f"v{max(nums, default=0) + 1}_{'_'.join(sys.argv[1:]) or '4graphs'}_R1500"
    out.mkdir()
    results, arrays = {}, {}
    for graph in only:
        res, arr = analyze(graph)
        results[graph] = res
        arrays.update(arr)
        print(f"{graph}: r={res['radius']} | best in r {res['share_best_in_radius']*100:.1f}% "
              f"| nearest good in r {res['share_near_good_in_radius']*100:.1f}% "
              f"(d med {res['d_cim_to_nearest_good']['median']:.3f}, good gap med {res['nearest_good_gap_pct']['median']:.3f}%) "
              f"| within-pool d med {res['d_cim_within_pool']['median']:.3f} in r {res['share_within_pool_in_radius']*100:.1f}% "
              f"| across d med {res['d_cim_across_pool']['median']:.3f} in r {res['share_across_pool_in_radius']*100:.1f}%",
              flush=True)
    (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(out / "raw.npz", **arrays)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
