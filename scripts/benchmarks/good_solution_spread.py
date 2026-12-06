"""good_solution_spread.py — 長い SA の良い解どうしは、最良解の近傍にまとまっているか(問題ごと)。

12/1 の検証で、CIM の上位の解が最良解の近傍(問題ごとの半径)に入るのは G22 だけだった。
近傍に入らないのが CIM の性質か、問題の性質(良い解が 1 か所にまとまっていない)かを分けるため、
CIM を使わずに、参照解を集めた長い SA と同じ設定(42104 スイープ)で解を集め、
(1) 最良解との距離、(2) 上位の解どうしの距離 を問題ごとに測る。

参照解の run と同じ初期解・seed を使うので、先頭 R 本のカット値は参照解の run の ref_final_cut と一致する(確かめる)。

  python -m scripts.benchmarks.good_solution_spread --graph G55 --runs 48 \
      --ref-run results/2026-11-30/valley_other_graphs/v7_G55_P100_ref960_B1600_T0p5_R1500
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "24")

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

from scripts.benchmarks.algo_registry import DEGREE_STUDY, load_context  # noqa: E402
from scripts.benchmarks.bks_set_distance import canonical, dist_matrix  # noqa: E402
from scripts.benchmarks.valley_other_graphs import (GRAPH_OFFSET, REF_SWEEPS, REF_T_START, SEED_BASE,  # noqa: E402
                                                    describe, gap_pct, run_batched)

EXPERIMENT_KIND = "good_solution_spread"
# 12/1 に問題ごとに測った近傍の半径(results/2026-12-01/neighborhood_radius/RESULTS.md)
RADIUS = {"G22": 0.375, "G55": 0.175, "G70": 0.25, "K2000": 0.175,
          # 2026-12-06 に測った新しい 4 問題(results/2026-12-06/neighborhood_radius)
          "G1": 0.325, "G14": 0.1, "G15": 0.05, "G23": 0.275}
# 検証12(次数の調査)の自作グラフ:input/degree/study.json から足す
RADIUS.update({g: float(v["radius"]) for g, v in DEGREE_STUDY.items() if "radius" in v})
TOP = 16


def pairwise(d: np.ndarray) -> np.ndarray:
    return d[np.triu_indices(len(d), 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, choices=tuple(RADIUS))
    ap.add_argument("--runs", type=int, default=48)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--ref-run", required=True, type=Path, help="参照解(最良解)を持つ valley_other_graphs の run")
    args = ap.parse_args()
    if args.runs < TOP:
        raise ValueError(f"--runs must be >= {TOP}")

    ctx = load_context(args.graph)
    z = np.load(ROOT / args.ref_run / "raw.npz")
    best = canonical(z["refs"][:1])
    if ctx.score(best)[0] != z["ref_final_cut"].max():
        raise RuntimeError("reference best solution does not rescore to the recorded best cut")

    kind_root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    kind_root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in kind_root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = kind_root / f"v{max(nums, default=0) + 1}_{args.graph}_R{args.runs}"
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "run.log", "w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")

    t0 = time.perf_counter()
    # 参照解の run と同じ初期解(rng の先頭 runs 行)と seed
    init = np.random.default_rng(SEED_BASE["ref"] + GRAPH_OFFSET[ctx.name]).choice(
        np.array([-1, 1], np.int8), (len(z["ref_final_cut"]), ctx.n))[:args.runs]
    cut, signs = run_batched(ctx, init, "ref", args.batch, REF_SWEEPS, REF_T_START[ctx.name])
    same = bool(np.array_equal(cut, z["ref_final_cut"][:args.runs]))
    log(f"{args.graph}: {args.runs} long SA ({REF_SWEEPS} sweeps, T0 {REF_T_START[ctx.name]}) "
        f"{time.perf_counter() - t0:.0f}s; cuts match reference run: {same}")

    gap = gap_pct(cut, ctx.bks)
    d_best = dist_matrix(signs, best)[:, 0].astype(np.float64)
    top = np.argsort(-cut, kind="stable")[:TOP]
    d_pair_top = pairwise(dist_matrix(signs[top], signs[top]).astype(np.float64))
    d_pair_all = pairwise(dist_matrix(signs, signs).astype(np.float64))
    r = RADIUS[args.graph]
    res = {
        "graph": args.graph, "n": ctx.n, "bks": float(ctx.bks), "radius": r, "runs": args.runs,
        "sweeps": REF_SWEEPS, "t_start": REF_T_START[ctx.name], "cuts_match_reference_run": same,
        "gap_pct": describe(gap), "gap_pct_top": describe(gap[top]),
        "d_to_best": describe(d_best), "d_to_best_in_radius_pct": float(np.mean(d_best <= r) * 100),
        "d_to_best_top": describe(d_best[top]), "d_to_best_top_in_radius_pct": float(np.mean(d_best[top] <= r) * 100),
        "d_pairwise_top": describe(d_pair_top), "d_pairwise_top_in_radius_pct": float(np.mean(d_pair_top <= r) * 100),
        "d_pairwise_all": describe(d_pair_all),
        "ref_run": str(args.ref_run), "seconds": time.perf_counter() - t0,
    }
    log(f"gap top{TOP} mean {res['gap_pct_top']['mean']:.3f}% | d to best: median {res['d_to_best']['median']:.3f}, "
        f"in radius {res['d_to_best_in_radius_pct']:.1f}% | top{TOP} pairwise d median {res['d_pairwise_top']['median']:.3f}, "
        f"in radius {res['d_pairwise_top_in_radius_pct']:.1f}%")
    np.savez_compressed(out / "raw.npz", cut=cut, signs=signs, d_best=d_best, top=top)
    (out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"saved: {out}")


if __name__ == "__main__":
    main()
