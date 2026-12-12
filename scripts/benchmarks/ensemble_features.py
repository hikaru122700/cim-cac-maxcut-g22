"""ensemble_features.py — G22 と同じ作り方のグラフで、CIM の解が近傍に入るかと、グラフの特徴の関係を調べる（12/11）。

問い:G22〜G26 と自作の G(2000, 19990)・重み 1 は同じ作り方なのに、G22 だけ CIM の解が最良解の近傍に入る。
     辺のつながり方のどの特徴が効いているか。

入力:input/degree/study.json の valley_run・radius_run(run_ensemble_study.py の結果)と、G22・G23 の既存の run。
各グラフで次を測る(すでにある raw.npz と、グラフから計算できる量だけ。新しい SA・CIM は回さない):
  CIM の解   :上位 16 本と最良解(参照解のうち最も近いもの)の距離 d の中央値、近傍に入る割合
  最良解の形 :参照解(長い SA 960 本で最良値に到達した解)の数、参照解ごとに最も近いほかの参照解までの d の最大値、960 本のうち最良値に到達した割合
  スペクトル :A を隣接行列として −A の上位 K 本の固有ベクトル u1..uK(CIM の発振前に育つ向き)。
              λ1 − λ2、u1 の IPR、sign(u1) と最良解の d、最良解 s* の上位 k 本への射影の割合 ||P_k s*||² / N(k = 1, 3, 10, 30)
  グラフ     :次数の標準偏差、三角形の数
最後に、CIM の d の中央値と各特徴の Spearman 順位相関を出す。

  python scripts/benchmarks/ensemble_features.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.algo_registry import load_context  # noqa: E402

EXPERIMENT_KIND = "ensemble_features"
R = ROOT / "results"
STUDY = ROOT / "input" / "degree" / "study.json"
KINDS = ("random, G22 ensemble", "G-set, G22 ensemble")
# study.json にない既存の run(G22・G23 は 8 問題の実験、R20n2000 は 12/11 の調整し直した run)
EXTRA = {
    "G22": ("2026-11-30/valley_other_graphs/v6_G22_P100_ref960_B1600_T2_R1500", "2026-12-01/neighborhood_radius/v2_G22_runs1600"),
    "G23": ("2026-12-06/valley_other_graphs/v4_G23_P100_ref960_B1600_T2_R1500", "2026-12-06/neighborhood_radius/v4_G23_runs1600"),
}
K_EIG = 30
PROJ_K = (1, 3, 10, 30)
TOL = 1e-6


def dist_to_refs(S: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """各行の ±1 の解と、最も近い参照解との正規化ハミング距離(全反転は同じ解)。"""
    n = refs.shape[1]
    ov = np.abs(S.astype(np.float64) @ refs.T.astype(np.float64)) / n   # |<s, r>| / n
    return ((1 - ov) / 2).min(axis=1)


def graph_features(ctx) -> dict:
    e = np.asarray(ctx.edges)
    n = ctx.n
    A = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = A + A.T
    deg = np.asarray(A.sum(axis=1)).ravel()
    tri = float((A @ A).multiply(A).sum() / 6)
    vals, vecs = eigsh(-A.astype(np.float64), k=K_EIG, which="LA")
    order = np.argsort(-vals)
    return {"deg_sd": float(deg.std()), "triangles": tri, "vals": vals[order], "vecs": vecs[:, order]}


def one(g: str, arrays: Path, radius_summary: Path) -> dict:
    z = np.load(arrays)
    rs = json.loads(radius_summary.read_text(encoding="utf-8"))
    radius = rs["radius"]
    b2 = rs.get("b2", {}).get("0.050", {}).get("final_d", {}).get("median")
    refs = z["refs"].astype(np.int8)
    d_cim = z["d_cim_start"]
    ctx = load_context(g)
    gf = graph_features(ctx)
    vals, vecs = gf["vals"], gf["vecs"]
    n = ctx.n
    best = refs.astype(np.float64)
    proj = {f"proj_top{k}": float(np.mean(np.sum((best @ vecs[:, :k]) ** 2, axis=1) / n)) for k in PROJ_K}
    u1s = np.where(vecs[:, 0] > 0, 1, -1).astype(np.int8)[None, :]
    ref_cut = z["ref_final_cut"]
    dref = np.array([dist_to_refs(refs[i:i + 1], np.delete(refs, i, axis=0))[0] for i in range(len(refs))]) \
        if len(refs) > 1 else np.array([0.0])
    return {
        "graph": g, "arrays": str(arrays), "radius_summary": str(radius_summary), "radius": radius,
        "sa_from_d005_final_d": None if b2 is None else float(b2),
        "cim_d_median": float(np.median(d_cim)), "cim_in_pct": float(100 * np.mean(d_cim <= radius + TOL)),
        "cim_d_lt_0p3_pct": float(100 * np.mean(d_cim < 0.3)),
        "n_refs": int(len(refs)), "refs_max_nn_d": float(dref.max()),
        "ref_hit_pct": float(100 * np.mean(ref_cut >= ref_cut.max())),
        "lambda1": float(vals[0]), "gap12": float(vals[0] - vals[1]),
        "ipr_u1": float(np.sum(vecs[:, 0] ** 4)),
        "d_sign_u1": float(dist_to_refs(u1s, refs)[0]),
        **proj, "deg_sd": gf["deg_sd"], "triangles": gf["triangles"],
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", default="", help="別の計算機の結果を写したフォルダ（input/degree/study.json、"
                                                 "results/<日付>/ensemble_slim/<問題>.npz、neighborhood_radius を含む）")
    a = ap.parse_args()
    runs = {g: (R / v / "raw.npz", R / r / "summary.json") for g, (v, r) in EXTRA.items()}
    base = Path(a.remote) if a.remote else ROOT
    study = json.loads((base / "input" / "degree" / "study.json").read_text(encoding="utf-8"))
    for g, v in study.items():
        if v.get("kind") in KINDS and "radius_run" in v:
            slim = next(iter(sorted(base.glob(f"results/*/ensemble_slim/{g}.npz"))), None)
            arrays = slim if slim is not None else base / v["valley_run"] / "raw.npz"
            runs[g] = (arrays, base / v["radius_run"].replace("\\", "/") / "summary.json")
    rows = []
    for g, (arrays, rsum) in runs.items():
        if not arrays.is_file() or not rsum.is_file():
            print(f"skip {g}: {arrays} / {rsum} not found", flush=True)
            continue
        r = one(g, arrays, rsum)
        rows.append(r)
        print(f"{g:9s} d_med {r['cim_d_median']:.3f} in {r['cim_in_pct']:5.1f}% | refs {r['n_refs']:3d} "
              f"hit {r['ref_hit_pct']:5.1f}% | SA(d.05) {r['sa_from_d005_final_d'] or float('nan'):.3f} | gap12 {r['gap12']:.3f} d(u1) {r['d_sign_u1']:.3f} "
              f"proj1 {r['proj_top1']:.3f} proj10 {r['proj_top10']:.3f} proj30 {r['proj_top30']:.3f}", flush=True)
    feats = [k for k in rows[0] if k not in ("graph", "arrays", "radius_summary", "cim_d_median", "cim_in_pct",
                                              "cim_d_lt_0p3_pct") and all(r[k] is not None for r in rows)]
    y = np.array([r["cim_d_median"] for r in rows])
    corr = {}
    for f in feats:
        rho, p = spearmanr([r[f] for r in rows], y)
        corr[f] = {"rho": float(rho), "p": float(p)}
    print("\nSpearman with CIM d median (n = %d)" % len(rows))
    for f, c in sorted(corr.items(), key=lambda kv: -abs(kv[1]["rho"])):
        print(f"  {f:16s} rho {c['rho']:+.2f}  p {c['p']:.3g}")
    root = R / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_{len(rows)}graphs"
    out.mkdir()
    (out / "summary.json").write_text(json.dumps({"rows": rows, "spearman_vs_cim_d_median": corr}, indent=1,
                                                 ensure_ascii=False), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
