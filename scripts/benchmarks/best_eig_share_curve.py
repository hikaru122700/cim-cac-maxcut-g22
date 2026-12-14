"""best_eig_share_curve.py — 離散の最良解が、連続量の最適化で値が大きくなる向きをどれだけ含むか(12/14 の指摘)。

12/14 の指摘:「連続量の最適化と離散量の最適化が無相関でないことから説明を始める」。
MAX-CUT の目的関数は s^T(−A)s = Σ_m λ_m c_m²(c_m = u_m・s、u_m は −A の固有ベクトル、λ_1 ≥ λ_2 ≥ …)。
  連続量(|x|² = N だけを課す)の最適解は u_1 の向き。固有値の大きい向きほど目的関数を大きくする。
  離散の最良解(s_i = ±1)が、固有値の大きい上位 k 本にどれだけ入るかを、割合 Σ_{m≤k} c_m² / N で測る。
  でたらめな解なら平均 k / N。
入力:ensemble_features v1(20 グラフ)の参照解(長い SA 960 本で最良値に到達した解)。最良解が複数あれば平均する。

  python scripts/benchmarks/best_eig_share_curve.py
出力:results/<今日>/best_eig_share_curve/v{N}_20graphs_k{K}/summary.json
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.benchmarks.algo_registry import load_context  # noqa: E402

EXPERIMENT_KIND = "best_eig_share_curve"
SRC = ROOT / "results" / "2026-12-12" / "ensemble_features" / "v1_20graphs" / "summary.json"
K_MAX = 100


def shares(name: str, refs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ctx = load_context(name)
    e = np.asarray(ctx.edges)
    a = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(ctx.n, ctx.n))
    a = a + a.T
    vals, vecs = eigsh(-a.astype(np.float64), k=K_MAX, which="LA")
    order = np.argsort(-vals)
    vals, vecs = vals[order], vecs[:, order]
    c2 = (refs.astype(np.float64) @ vecs) ** 2 / ctx.n     # (refs, K)
    return np.cumsum(c2, axis=1).mean(axis=0), vals


def main() -> None:
    rows = json.loads(SRC.read_text(encoding="utf-8"))["rows"]
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_20graphs_k{K_MAX}"
    out.mkdir()
    res = {"k": list(range(1, K_MAX + 1)), "graphs": {}}
    for r in rows:
        refs = np.load(r["arrays"])["refs"].astype(np.int8)
        cum, vals = shares(r["graph"], refs)
        if not np.isclose(cum[2], r["proj_top3"], atol=1e-6):
            raise RuntimeError(f"{r['graph']}: top-3 share differs from ensemble_features")
        res["graphs"][r["graph"]] = {"n": int(refs.shape[1]), "n_refs": int(len(refs)), "cum_share": cum.tolist(),
                                     "eigvals": vals.tolist(), "cim_d_median": r["cim_d_median"]}
        print(r["graph"], f"top3 {cum[2]:.3f} top30 {cum[29]:.3f} top100 {cum[99]:.3f}", flush=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
