"""cim_all_d.py — CIM の出力 256 本すべて(選抜なし)と、そのうちカット値の上位 16 本(選抜あり)の、最良解との距離 d。

valley_other_graphs(1500 周)は上位 16 本と seed 順の先頭 16 本の解しか保存していない。
同じ seed で先頭 P プールの CIM を回し直し、256 本すべての d を求める。
回し直したカット値が valley の cim_all_cut と完全に一致することを確かめる(一致しなければ止める)。
参照解(最良解)は valley の raw.npz の refs をそのまま使う。

  python scripts/benchmarks/cim_all_d.py --graph G22 --pools 20
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "16")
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
os.chdir(ROOT)

from scripts.benchmarks.algo_registry import load_context, run_cim  # noqa: E402
from scripts.benchmarks.sa_matched_start import describe  # noqa: E402
from scripts.benchmarks.valley_other_graphs import CIM_K, CIM_SEED_START, CIM_TOP, nearest  # noqa: E402
from scripts.benchmarks.sa_matched_start_graphs import VALLEY  # noqa: E402

EXPERIMENT_KIND = "cim_all_d"
CIM_ROUNDS = 1500


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, choices=tuple(VALLEY))
    ap.add_argument("--pools", type=int, default=20)
    args = ap.parse_args()
    run = Path(VALLEY[args.graph])
    z = np.load(run / "raw.npz")
    if not 1 <= args.pools <= len(z["cim_all_cut"]):
        ap.error(f"pools must be in [1, {len(z['cim_all_cut'])}]")
    ctx = load_context(args.graph)
    refs = z["refs"].astype(np.int8)

    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_{args.graph}_P{args.pools}_R{CIM_ROUNDS}"
    out.mkdir()

    t0 = time.perf_counter()
    d_all = np.empty((args.pools, CIM_K))
    cut_all = np.empty((args.pools, CIM_K), np.int32)
    for p in range(args.pools):
        _, signs = run_cim(ctx, CIM_ROUNDS, CIM_K, CIM_SEED_START + p * CIM_K + np.arange(CIM_K, dtype=np.int64))
        pm = np.where(np.asarray(signs) > 0, 1, -1).astype(np.int8)
        cut = ctx.score(pm).astype(np.int32)
        if not np.array_equal(cut, z["cim_all_cut"][p]):
            raise RuntimeError(f"pool {p}: cut does not reproduce valley run {run}")
        cut_all[p] = cut
        d_all[p] = nearest(pm, refs)
        print(f"{args.graph} pool {p + 1}/{args.pools} ({time.perf_counter() - t0:.0f}s) reproduced", flush=True)

    order = np.argsort(-cut_all, axis=1, kind="stable")[:, :CIM_TOP]          # valley と同じ選び方
    d_top = np.take_along_axis(d_all, order, axis=1)
    d_top_valley = z["d_cim_start"][:args.pools * CIM_TOP].reshape(args.pools, CIM_TOP)
    if not np.allclose(d_top, d_top_valley, atol=1e-9):
        raise RuntimeError("top-16 d does not match valley d_cim_start")
    res = {"graph": args.graph, "pools": args.pools, "per_pool": CIM_K, "top": CIM_TOP, "rounds": CIM_ROUNDS,
           "valley_run": str(run), "d_all": describe(d_all.ravel()), "d_top": describe(d_top.ravel()),
           "seconds": round(time.perf_counter() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(out / "raw.npz", d_all=d_all, cut_all=cut_all, d_top=d_top)
    print(f"{args.graph}: all {d_all.size} d min {d_all.min():.3f} median {np.median(d_all):.3f}; "
          f"top16 min {d_top.min():.3f} median {np.median(d_top):.3f}; saved {out}", flush=True)


if __name__ == "__main__":
    main()
