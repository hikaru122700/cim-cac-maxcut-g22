"""cim_preosc_modes.py — 発振前の CIM で育つ J の固有ベクトルの数(検証6)と、
発振前の終わりの CIM の状態(検証7)を 4 問題で比べる。

G22 の検証2 では、発振前の CIM は J の最大固有ベクトル u1 の向きが育ち、解が最良解の側を向いた。
G55・G70・K2000 では CIM の解が最良解の近傍に入らない(検証3〜5)。発振前の段階から違うのかを調べる。

検証6(J だけから計算、CIM の乱数によらない)
  振幅が小さい間、CIM の 1 周は c ← e^{g0/2}(√η c + J c) なので、固有ベクトル u_k の成分は
  毎周 (√η + μ_k) 倍される(μ_k:J の固有値)。発振前の周回数 k_lin のあいだに、
  u_k の成分は u1 に対して r_k = ((√η + μ_k)/(√η + μ_1))^{k_lin} 倍になる。
  - 間隔:(μ_1 − μ_2)/(√η + μ_1)、(μ_1 − μ_10)/(√η + μ_1)
  - 育つモードの数:r_k^2 の参加比 (Σ r_k^2)^2 / Σ r_k^4(上位 K_EIG 個の固有値で計算)
  - 最良解のうち上位の固有ベクトルが占める割合:Σ_{k≤K} (u_k·s)^2 / n(K = 1, 10, 100)
検証7(CIM を周回ごとに記録)
  k_lin:飽和度 γ·mean((√η c + Jc)^2) が初めて 0.01 以上になった周回(G22 の検証2 と同じ定義)
  k_lin での状態:上位 10 個の固有ベクトルが振幅に占める割合、sign(c) と最良解の距離 d、
  最後の解と最良解の距離 d、k_lin の sign(c) と最後の解の距離。

  python scripts/benchmarks/cim_preosc_modes.py --graph G55 --runs 64
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("CIM_PARAMS_FILE", "results/2026-11-30/cim_tune/v1_rounds1500/params.json")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import date  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.CIM import _simulate_cim_trajectory  # noqa: E402
from scripts.benchmarks.algo_registry import DEGREE_STUDY, PARAMS, load_context  # noqa: E402
from scripts.benchmarks.bks_set_distance import canonical, dist_matrix  # noqa: E402
from scripts.benchmarks.eigvec_valley import top_eigvecs  # noqa: E402

EXPERIMENT_KIND = "cim_preosc_modes"
CIM_ROUNDS = 1500
CIM_SEED_START = 1000          # valley_other_graphs の CIM と同じ seed から
SAT_LINEAR_END = 0.01          # G22 の検証2(cim_stage_valley)と同じ
K_EIG = 100
EARLY_END = 600
# 参照解(最良解)を持つ run:1500 周の valley_other_graphs
REF_RUNS = {
    "G22": "results/2026-11-30/valley_other_graphs/v6_G22_P100_ref960_B1600_T2_R1500",
    "G55": "results/2026-11-30/valley_other_graphs/v7_G55_P100_ref960_B1600_T0p5_R1500",
    "G70": "results/2026-11-30/valley_other_graphs/v8_G70_P100_ref960_B1600_T0p5_R1500",
    "K2000": "results/2026-11-30/valley_other_graphs/v9_K2000_P6_ref96_B400_T10_R1500",
    # 新しい 4 問題(CIM のパラメータは CIM_PARAMS_FILE=results/2026-12-06/cim_tune/v1_rounds1500_new4/params.json で回す)
    "G1": "results/2026-12-06/valley_other_graphs/v1_G1_P100_ref960_B1600_T2_R1500",
    "G14": "results/2026-12-06/valley_other_graphs/v2_G14_P100_ref960_B1600_T0p5_R1500",
    "G15": "results/2026-12-06/valley_other_graphs/v3_G15_P100_ref960_B1600_T0p5_R1500",
    "G23": "results/2026-12-06/valley_other_graphs/v4_G23_P100_ref960_B1600_T2_R1500",
}
# 検証12(次数の調査)の自作グラフ:input/degree/study.json から足す
REF_RUNS.update({g: v["valley_run"] for g, v in DEGREE_STUDY.items() if "valley_run" in v})


def describe(x: np.ndarray) -> dict:
    x = np.asarray(x, np.float64)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(med), "q1": float(q1), "q3": float(q3),
            "min": float(x.min()), "max": float(x.max())}


def sample_rounds() -> np.ndarray:
    early = np.arange(0, EARLY_END, 2)
    late = np.arange(EARLY_END, CIM_ROUNDS, 20)
    return np.unique(np.concatenate([early, late, [CIM_ROUNDS - 1]])).astype(np.int64)


def run_traj(ctx, p: dict, seed: int, rounds: np.ndarray):
    e = np.asarray(ctx.edges, dtype=np.int64)
    w = np.ones(len(e)) if ctx.weights is None else np.asarray(ctx.weights, np.float64)
    J = ctx.J_cim
    return _simulate_cim_trajectory(ctx.n, CIM_ROUNDS, J.data, J.indices, J.indptr,
                                    np.ascontiguousarray(e[:, 0]), np.ascontiguousarray(e[:, 1]), w,
                                    p["kappa"], p["L"], p["gamma"], p["eta"], p["bandwidth"], p["photon_energy"],
                                    p["dP_per_round"], np.int64(seed), rounds)


def spectral(vals: np.ndarray, vecs: np.ndarray, eta: float, k_lin: float, best: np.ndarray) -> dict:
    base = np.sqrt(eta) + vals
    ratio = np.abs(base / base[0]) ** k_lin
    w2 = ratio ** 2
    s = best[0].astype(np.float64)
    proj = (vecs.T @ s) ** 2 / len(s)
    return {"mu": vals[:10].tolist(), "sqrt_eta": float(np.sqrt(eta)),
            "gap12_rel": float((vals[0] - vals[1]) / base[0]), "gap1_10_rel": float((vals[0] - vals[9]) / base[0]),
            "growth_ratio_u2": float(ratio[1]), "growth_ratio_u10": float(ratio[9]),
            "modes_grown_pr": float(w2.sum() ** 2 / (w2 ** 2).sum()),
            "modes_ratio_gt_1e": int((ratio > np.exp(-1)).sum()),
            "best_in_top1": float(proj[:1].sum()), "best_in_top10": float(proj[:10].sum()),
            "best_in_top100": float(proj[:K_EIG].sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, choices=tuple(REF_RUNS))
    ap.add_argument("--runs", type=int, default=64)
    args = ap.parse_args()
    if not 1 <= args.runs <= 1024:
        ap.error("runs must be in [1, 1024]")
    ctx = load_context(args.graph)
    p = PARAMS[ctx.name]["CIM"]
    refs = canonical(np.load(ROOT / REF_RUNS[args.graph] / "raw.npz")["refs"])

    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(q.name.split("_", 1)[0][1:]) for q in root.iterdir()
            if q.is_dir() and q.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_{args.graph}_runs{args.runs}_R{CIM_ROUNDS}"
    out.mkdir()

    def log(msg: str) -> None:
        print(msg, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    t0 = time.perf_counter()
    vals, vecs = top_eigvecs(ctx.J_cim, k=K_EIG)
    log(f"{ctx.name}: n={ctx.n}, params {p} ({os.environ['CIM_PARAMS_FILE']}); top mu {np.round(vals[:5], 5).tolist()} "
        f"({time.perf_counter() - t0:.0f}s)")

    rounds = sample_rounds()
    m = len(rounds)
    sat = np.empty((args.runs, m))
    w10 = np.empty((args.runs, m))
    d_hist = np.empty((args.runs, m))
    k_lin = np.empty(args.runs)
    lin_signs = np.empty((args.runs, ctx.n), np.int8)
    fin_signs = np.empty((args.runs, ctx.n), np.int8)
    sq = np.sqrt(p["eta"])
    for r in range(args.runs):
        c_hist, _, best_cut, best_signs = run_traj(ctx, p, CIM_SEED_START + r, rounds)
        cin = sq * c_hist + (ctx.J_cim @ c_hist.T).T
        sat[r] = p["gamma"] * np.mean(cin ** 2, axis=1)
        norm2 = np.maximum((c_hist ** 2).sum(axis=1), 1e-300)
        w10[r] = ((c_hist @ vecs[:, :10]) ** 2).sum(axis=1) / norm2
        sg = np.where(c_hist > 0, 1, -1).astype(np.int8)
        d_hist[r] = dist_matrix(sg, refs).min(axis=1)
        hit = np.flatnonzero(sat[r] >= SAT_LINEAR_END)
        j = int(hit[0]) if hit.size else m - 1
        k_lin[r] = rounds[j]
        lin_signs[r] = sg[j]
        fin_signs[r] = np.where(best_signs, 1, -1)
        if ctx.score(fin_signs[r:r + 1])[0] != best_cut:
            raise RuntimeError(f"run {r}: CIM best cut does not rescore")
        if r % 16 == 15:
            log(f"run {r + 1}/{args.runs} ({time.perf_counter() - t0:.0f}s), k_lin {k_lin[r]:.0f}")

    j_lin = np.searchsorted(rounds, k_lin)
    rows = np.arange(args.runs)
    d_lin = d_hist[rows, j_lin]
    d_fin = dist_matrix(fin_signs, refs).min(axis=1).astype(np.float64)
    d_lin_fin = dist_matrix(lin_signs, fin_signs)[rows, rows].astype(np.float64)
    spec = spectral(vals, vecs, p["eta"], float(np.median(k_lin)), refs[:1])
    res = {"graph": ctx.name, "n": ctx.n, "runs": args.runs, "cim_rounds": CIM_ROUNDS, "cim_params": p,
           "cim_params_file": os.environ["CIM_PARAMS_FILE"], "ref_run": REF_RUNS[args.graph],
           "k_lin": describe(k_lin), "spectral": spec,
           "at_k_lin": {"w_top10": describe(w10[rows, j_lin]), "d_best": describe(d_lin)},
           "final": {"d_best": describe(d_fin)}, "d_lin_to_final": describe(d_lin_fin),
           "seconds": round(time.perf_counter() - t0, 1)}
    log(f"k_lin median {np.median(k_lin):.0f}; gap12 {spec['gap12_rel']:.4f}, modes grown (PR) {spec['modes_grown_pr']:.1f}; "
        f"best in top10 {spec['best_in_top10']:.3f}; at k_lin: w_top10 {np.median(w10[rows, j_lin]):.3f}, "
        f"d_best {np.median(d_lin):.3f}; final d_best {np.median(d_fin):.3f}; d(lin, final) {np.median(d_lin_fin):.3f}")
    (out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(out / "raw.npz", rounds=rounds, sat=sat, w10=w10, d_hist=d_hist, k_lin=k_lin,
                        d_lin=d_lin, d_fin=d_fin, d_lin_fin=d_lin_fin, eigvals=vals)
    log(f"saved: {out}")


if __name__ == "__main__":
    main()
