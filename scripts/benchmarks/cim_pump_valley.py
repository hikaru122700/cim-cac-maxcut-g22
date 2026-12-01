"""cim_pump_valley.py — 大きい問題(G55・G70)で、CIM をゆっくり動かすと解が最良解の近傍(d < 0.3)に入るか。

11/30 進捗報告会のアクション「他の問題にも適用できるか(汎用性)」と、
results/2026-11-16/valley_other_graphs/v6 の次の課題「周回数を増やすと近傍に入るか」を確かめる。

CIM のポンプは 1 周回ごとに dP_per_round ずつ上がるので、周回数だけ増やしても発振後の周回が増えるだけになる。
そこで「周回数 × k、1 周回あたりのポンプの増え方 ÷ k」として、発振までの過程を k 倍ゆっくりにする(k = 1 が今までの設定)。
参照解(最良解)は valley_other_graphs の run の raw.npz から使う。

  python -m scripts.benchmarks.cim_pump_valley --graph G70 --reuse results/2026-11-16/valley_other_graphs/v6_... --slow 1 2 4 8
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

from modules.CIM import simulate_cim_batch  # noqa: E402
from scripts.benchmarks.algo_registry import PARAMS, load_context  # noqa: E402
from scripts.benchmarks.eigvec_valley import top_eigvecs  # noqa: E402
from scripts.benchmarks.valley_other_graphs import (  # noqa: E402
    CIM_K, CIM_ROUNDS, CIM_SEED_START, CIM_TOP, describe, gap_pct, nearest, overlap, valley_fracs)

EXPERIMENT_KIND = "cim_pump_valley"


def make_out_dir(args) -> Path:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    v = 1 + max([int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
                 if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()] or [0])
    desc = f"{args.graph}_P{args.pools}_R{args.base_rounds}_slow{'-'.join(str(k) for k in args.slow)}"
    if args.tag:
        desc += f"_{args.tag}"
    out = root / f"v{v}_{desc}"
    out.mkdir(parents=True)
    return out


def run_pools(ctx, k: int, pools: int, base_rounds: int, log) -> dict:
    p = PARAMS[ctx.name]["CIM"]
    rounds, dp = base_rounds * k, p["dP_per_round"] / k
    t0 = time.perf_counter()
    all_cut = np.empty((pools, CIM_K), np.int32)
    top = np.empty((pools * CIM_TOP, ctx.n), np.int8)
    raw = np.empty((pools * CIM_TOP, ctx.n), np.int8)
    for i in range(pools):
        seeds = CIM_SEED_START + i * CIM_K + np.arange(CIM_K, dtype=np.int64)
        _, signs = simulate_cim_batch(ctx.n, ctx.J_cim, ctx.edges, rounds, CIM_K, p["kappa"], p["L"], p["gamma"],
                                      p["eta"], p["bandwidth"], p["photon_energy"], dp, seeds, weights=ctx.weights)
        pm = np.where(np.asarray(signs) > 0, 1, -1).astype(np.int8)
        cut = ctx.score(pm).astype(np.int32)
        all_cut[i] = cut
        top[i * CIM_TOP:(i + 1) * CIM_TOP] = pm[np.argsort(-cut, kind="stable")[:CIM_TOP]]
        raw[i * CIM_TOP:(i + 1) * CIM_TOP] = pm[:CIM_TOP]
    log(f"slow x{k}: rounds {rounds}, dP {dp:.3e}, {pools} pools ({time.perf_counter() - t0:.0f}s)")
    return {"all_cut": all_cut, "top": top, "raw": raw, "rounds": rounds, "dp": dp}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, choices=("G22", "G55", "G70", "K2000"))
    ap.add_argument("--reuse", required=True, help="参照解を持つ valley_other_graphs の run フォルダ")
    ap.add_argument("--slow", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--pools", type=int, default=10)
    ap.add_argument("--base-rounds", type=int, default=CIM_ROUNDS,
                    help="k = 1 の周回数(パラメータを最適化したときの周回数にそろえる)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if not 100 <= args.base_rounds <= 100000:
        ap.error("base-rounds must be in [100, 100000]")
    if args.pools < 1 or any(k < 1 or k > 64 for k in args.slow):
        ap.error("pools >= 1, 1 <= slow <= 64")
    if args.tag and not args.tag.replace("_", "").isalnum():
        ap.error("tag must be alphanumeric/underscore")

    ctx = load_context(args.graph)
    z = np.load(Path(args.reuse) / "raw.npz")
    refs = z["refs"]
    ref_cut = ctx.score(refs).max()
    out_dir = make_out_dir(args)

    def log(msg: str) -> None:
        print(msg, flush=True)
        with (out_dir / "run.log").open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"{ctx.name}: n={ctx.n}, refs {len(refs)} (best cut {ref_cut}, BKS {ctx.bks}) from {args.reuse}")
    _, vecs = top_eigvecs(ctx.J_cim, k=2)
    res, arrays = {}, {}
    t_all = time.perf_counter()
    for k in args.slow:
        r = run_pools(ctx, k, args.pools, args.base_rounds, log)
        row = {"rounds": r["rounds"], "dP_per_round": r["dp"], "cut_all_mean": float(r["all_cut"].mean())}
        for name in ("top", "raw"):
            d = nearest(r[name], refs)
            row[name] = {"d": describe(d), "in_valley": valley_fracs(d),
                         "gap": describe(gap_pct(ctx.score(r[name]), ctx.bks)),
                         "ov_u1": describe(overlap(r[name], vecs[:, 0])), "ov_u2": describe(overlap(r[name], vecs[:, 1]))}
        res[f"x{k}"] = row
        arrays[f"top_x{k}"], arrays[f"cut_x{k}"] = r["top"], r["all_cut"]
        log(f"  top{CIM_TOP}: d median {row['top']['d']['median']:.3f}, d<0.3 {row['top']['in_valley']['0.3']:.1%}, "
            f"gap {row['top']['gap']['mean']:.3f}% | raw: d median {row['raw']['d']['median']:.3f}")
    summary = {"meta": {"graph": ctx.name, "n": ctx.n, "pools": args.pools, "cim_k": CIM_K, "cim_top": CIM_TOP,
                        "base_rounds": args.base_rounds, "base_dP": PARAMS[ctx.name]["CIM"]["dP_per_round"],
                        "cim_params": PARAMS[ctx.name]["CIM"],
                        "cim_params_file": os.environ.get("CIM_PARAMS_FILE", "results/anytime_tuned_params.json"),
                        "slow": args.slow, "refs_from": args.reuse, "ref_best_cut": int(ref_cut),
                        "literature_bks": float(ctx.bks), "seed_start": CIM_SEED_START,
                        "elapsed_s": round(time.perf_counter() - t_all, 1)},
               "ref_overlap": {"u1": overlap(refs, vecs[:, 0]).tolist(), "u2": overlap(refs, vecs[:, 1]).tolist()},
               "results": res}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(out_dir / "raw.npz", refs=refs, **arrays)
    log(f"saved: {out_dir}")


if __name__ == "__main__":
    main()
