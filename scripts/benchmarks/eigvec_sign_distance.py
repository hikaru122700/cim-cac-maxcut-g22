"""eigvec_sign_distance.py — 問題ごとに、J の上位固有ベクトルを ±1 にした解と最良解の距離 d、
CIM の上位 16 本が近傍に入る割合をまとめる(12/7 MTG の指摘:G22 は単に解きやすいだけか/最良解と最大固有ベクトルの近さ)。

入力(すでにある結果だけを読む。新しい計算は固有ベクトルの符号と距離だけ):
  valley_other_graphs の raw.npz(eigvals・eigvecs = J_cim の上位 3 本、refs = 長い SA の最良解、d_cim_start、d_cim_raw)
  neighborhood_radius の summary.json(radius = 近傍の大きさ)
出力:results/<今日>/eigvec_sign_distance/v{N}_<問題数>graphs/{summary.json, RESULTS 用の表}

  python scripts/benchmarks/eigvec_sign_distance.py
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

from scripts.benchmarks.algo_registry import load_context  # noqa: E402

EXPERIMENT_KIND = "eigvec_sign_distance"
R = ROOT / "results"
RUNS = {  # 問題: (valley の run, 近傍の大きさの run)
    "G22": ("2026-11-30/valley_other_graphs/v6_G22_P100_ref960_B1600_T2_R1500", "2026-12-01/neighborhood_radius/v2_G22_runs1600"),
    "G23": ("2026-12-06/valley_other_graphs/v4_G23_P100_ref960_B1600_T2_R1500", "2026-12-06/neighborhood_radius/v4_G23_runs1600"),
    "G55": ("2026-11-30/valley_other_graphs/v7_G55_P100_ref960_B1600_T0p5_R1500", "2026-12-01/neighborhood_radius/v3_G55_runs1600"),
    "G70": ("2026-11-30/valley_other_graphs/v8_G70_P100_ref960_B1600_T0p5_R1500", "2026-12-01/neighborhood_radius/v4_G70_runs1600"),
    "K2000": ("2026-11-30/valley_other_graphs/v9_K2000_P6_ref96_B400_T10_R1500", "2026-12-01/neighborhood_radius/v5_K2000_runs400"),
    "G1": ("2026-12-06/valley_other_graphs/v1_G1_P100_ref960_B1600_T2_R1500", "2026-12-06/neighborhood_radius/v1_G1_runs1600"),
    "G14": ("2026-12-06/valley_other_graphs/v2_G14_P100_ref960_B1600_T0p5_R1500", "2026-12-06/neighborhood_radius/v2_G14_runs1600"),
    "G15": ("2026-12-06/valley_other_graphs/v3_G15_P100_ref960_B1600_T0p5_R1500", "2026-12-06/neighborhood_radius/v3_G15_runs1600"),
}
TOL = 1e-6   # 近傍内 = d ≤ 近傍の大きさ(plot_other_graphs_r1500.plot_valley と同じ)


def dist_to_refs(s: np.ndarray, refs: np.ndarray) -> float:
    """±1 の解 s と参照解(複数あれば最も近いもの)の正規化ハミング距離。全反転は同じ解とみなす。"""
    h = (refs != s[None, :]).mean(axis=1)
    return float(np.minimum(h, 1 - h).min())


def main() -> None:
    rng = np.random.default_rng(20261207)
    rows = {}
    for g, (vrun, rrun) in RUNS.items():
        z = np.load(R / vrun / "raw.npz")
        radius = json.loads((R / rrun / "summary.json").read_text(encoding="utf-8"))["radius"]
        refs = z["refs"].astype(np.int8)
        vecs = z["eigvecs"]
        ctx = load_context(g)
        best = ctx.score(refs[:1]).astype(float)[0]
        d_eig, gap_eig = [], []
        for k in range(vecs.shape[1]):
            s = np.where(vecs[:, k] > 0, 1, -1).astype(np.int8)
            d_eig.append(dist_to_refs(s, refs))
            gap_eig.append(float((ctx.bks - ctx.score(s[None, :])[0]) / ctx.bks * 100))
        rnd = rng.choice(np.array([-1, 1], np.int8), (200, ctx.n))
        d_rnd = float(np.median([dist_to_refs(s, refs) for s in rnd]))
        dt, dr = z["d_cim_start"], z["d_cim_raw"]
        rows[g] = {
            "n": int(ctx.n), "edges": int(len(ctx.edges)), "radius": radius,
            "ref_cut": best, "bks": float(ctx.bks),
            "d_sign_u": d_eig, "gap_sign_u_pct": gap_eig, "eigvals": z["eigvals"].tolist(),
            "d_random_median": d_rnd,
            "d_cim_top16_median": float(np.median(dt)), "d_cim_raw16_median": float(np.median(dr)),
            "in_neighborhood_top16": float(np.mean(dt <= radius + TOL)),
            "in_neighborhood_raw16": float(np.mean(dr <= radius + TOL)),
        }
        print(f"{g}: n={ctx.n} radius {radius} | d(sign u1,u2,u3) {np.round(d_eig, 3).tolist()} "
              f"gap(sign u1) {gap_eig[0]:.2f}% | CIM top16 median d {np.median(dt):.3f}, in {rows[g]['in_neighborhood_top16']:.3f} "
              f"| raw16 median {np.median(dr):.3f}, in {rows[g]['in_neighborhood_raw16']:.3f}", flush=True)

    root = R / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_{len(rows)}graphs"
    out.mkdir()
    (out / "summary.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
