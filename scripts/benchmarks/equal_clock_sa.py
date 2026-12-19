"""equal_clock_sa.py — 回路のクロック数をそろえて、CIM＋SA と SA だけを比べる(検証9)。

11/30 の指摘:比べる横軸を CPU 時間ではなく、回路にしたときのクロック数にする。

クロック数の見積もり(1 クロックにスピン 1 個を処理する回路を仮定)
  CIM:測定フィードバック型 CIM は N 個のパルスが 1 つの輪を順に通るので、1 周 = N クロック
       (結合の計算は、次のパルスが来るまでに終わる回路を仮定する)。
  SA :1 クロックに 1 回の反転の試行(局所場を保持し、反転したら隣の局所場を並列に更新する回路を仮定)。
       1 スイープ = N 回の試行 = N クロック。
  よって CIM 1 周と SA 1 スイープは同じ N クロック。CIM 1500 周 ＋ SA S スイープ ＝ SA (1500 + S) スイープ。

比べ方(1 本ずつ、選別なし)
  CIM＋SA:CIM(1500 周)を 1 本回し、その解から SA を S スイープ
  SA だけ:ランダムな初期解から SA を 1500 + S スイープ
  S = 0 の CIM＋SA は CIM の解そのもの。
  開始温度 T0 は、両者とも T_ref ×(1/16, 1/4, 1)の 3 通りを回し、S ごとに平均が最も良い T0 で比べる
  (T_ref はランダムな解からの長い SA の T0。短い SA では高い T0 で CIM の解が崩れるため)。
  T0 の選び方は両者に同じで、選んだ後の値は同じデータから出している。

  python scripts/benchmarks/equal_clock_sa.py --graph G55 --runs 128

12/14 の指摘で CIM 1 周を 100 クロックとする数え方を足した(--cim-clocks-per-round 100)。
  CIM 1500 周 = 1500 × 100 クロック = SA (1500 × 100 / N) スイープ分。SA だけは (1500 × 100 / N + S) スイープ。
  CIM＋SA の側は同じ種なので、N クロックの run と同じ値になる。
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "24")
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

from modules.SA import simulate_sa_warm  # noqa: E402
from scripts.benchmarks.algo_registry import PARAMS, load_context, run_cim  # noqa: E402
from scripts.benchmarks.valley_other_graphs import REF_T_START  # noqa: E402

EXPERIMENT_KIND = "equal_clock_sa"
CIM_ROUNDS = 1500
S_GRID = (0, 100, 300, 1000, 3000, 10000)
T_END = 0.001
T_FACTORS = (1 / 16, 1 / 4, 1.0)
GRAPHS = ("G22", "G55", "G70", "K2000")
CIM_SEED_START = 5_000_000     # valley_other_graphs の CIM(1000〜)と重ならない
SEED_BASE = {"cim_sa": 700_000_000, "random": 710_000_000, "init": 720_000_000}
GRAPH_OFFSET = {"G22": 0, "G55": 100_000, "G70": 200_000, "K2000": 300_000}


def gap_pct(cut: np.ndarray, bks: float) -> np.ndarray:
    return (bks - np.asarray(cut, np.float64)) / bks * 100.0


def sa(ctx, init: np.ndarray, sweeps: int, t0: float, seeds: np.ndarray, batch: int) -> np.ndarray:
    out = []
    for s in range(0, len(init), batch):
        cut, signs = simulate_sa_warm(ctx.n, ctx.edges, ctx.weights, np.ascontiguousarray(init[s:s + batch], np.int8),
                                      sweeps * ctx.n, t_start=t0, t_end=T_END, seeds=seeds[s:s + batch])
        cut = np.asarray(cut, np.float64)
        pm = np.where(np.asarray(signs) > 0, 1, -1).astype(np.int8)
        if not np.array_equal(ctx.score(pm).astype(np.float64), cut):
            raise RuntimeError("rescored SA cut differs")
        out.append(cut)
    return np.concatenate(out)


def stat(g: np.ndarray) -> dict:
    return {"mean": float(g.mean()), "ci95": float(1.96 * g.std(ddof=1) / np.sqrt(len(g))),
            "median": float(np.median(g)), "best": float(g.min())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, choices=GRAPHS)
    ap.add_argument("--runs", type=int, default=128)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--cim-clocks-per-round", type=int, default=0,
                    help="CIM 1 周のクロック数。0 なら N(SA 1 スイープと同じ)")
    args = ap.parse_args()
    if not 16 <= args.runs <= 4096:
        ap.error("runs must be in [16, 4096]")
    ctx = load_context(args.graph)
    clk = args.cim_clocks_per_round or ctx.n
    if clk < 1 or (CIM_ROUNDS * clk) % ctx.n:
        ap.error(f"CIM clocks {CIM_ROUNDS} x {clk} is not a whole number of SA sweeps (N = {ctx.n})")
    cim_sweeps = CIM_ROUNDS * clk // ctx.n          # CIM 1500 周と同じクロック数の SA スイープ数
    off = GRAPH_OFFSET[ctx.name]
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(q.name.split("_", 1)[0][1:]) for q in root.iterdir()
            if q.is_dir() and q.name.split("_", 1)[0][1:].isdigit()]
    tag = "" if clk == ctx.n else f"_clk{clk}"
    out = root / f"v{max(nums, default=0) + 1}_{ctx.name}_runs{args.runs}_R{CIM_ROUNDS}{tag}"
    out.mkdir()

    def log(msg: str) -> None:
        print(msg, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    t0 = time.perf_counter()
    seeds = CIM_SEED_START + off + np.arange(args.runs, dtype=np.int64)
    cim_signs = []
    for s in range(0, args.runs, args.batch):
        _, sg = run_cim(ctx, CIM_ROUNDS, len(seeds[s:s + args.batch]), seeds[s:s + args.batch])
        cim_signs.append(np.where(np.asarray(sg) > 0, 1, -1).astype(np.int8))
    cim = np.concatenate(cim_signs)
    cim_cut = ctx.score(cim).astype(np.float64)
    log(f"{ctx.name}: CIM {args.runs} x {CIM_ROUNDS} rounds, gap {gap_pct(cim_cut, ctx.bks).mean():.3f}% "
        f"({time.perf_counter() - t0:.0f}s); params {PARAMS[ctx.name]['CIM']}")
    rand_init = np.random.default_rng(SEED_BASE["init"] + off).choice(np.array([-1, 1], np.int8), (args.runs, ctx.n))
    t_rand = REF_T_START[ctx.name]
    rows, arrays = [], {"cim_cut": cim_cut}
    t_grid = [t_rand * f for f in T_FACTORS]
    for S in S_GRID:
        clocks = (cim_sweeps + S) * ctx.n
        by_t = {"cim_plus_sa": {}, "sa_only": {}}
        for ti, t in enumerate(t_grid):
            sd = S * 10_000 + ti * 1_000_000
            if S == 0:
                g_cim = gap_pct(cim_cut, ctx.bks)
            else:
                g_cim = gap_pct(sa(ctx, cim, S, t, SEED_BASE["cim_sa"] + off + sd + np.arange(args.runs), args.batch),
                                ctx.bks)
            g_rand = gap_pct(sa(ctx, rand_init, cim_sweeps + S, t, SEED_BASE["random"] + off + sd + np.arange(args.runs),
                                args.batch), ctx.bks)
            by_t["cim_plus_sa"][f"{t:g}"] = stat(g_cim)
            by_t["sa_only"][f"{t:g}"] = stat(g_rand)
            arrays[f"gap_cim_S{S}_T{ti}"] = g_cim
            arrays[f"gap_rand_S{S}_T{ti}"] = g_rand
            log(f"S={S} T0={t:g}: CIM+SA {g_cim.mean():.4f}% vs SA only {g_rand.mean():.4f}% "
                f"({time.perf_counter() - t0:.0f}s)")
        best = {k: min(v, key=lambda t: v[t]["mean"]) for k, v in by_t.items()}
        rows.append({"S": S, "clocks": clocks, "clocks_per_N": cim_sweeps + S, "best_t0": best,
                     "cim_plus_sa": by_t["cim_plus_sa"][best["cim_plus_sa"]],
                     "sa_only": by_t["sa_only"][best["sa_only"]], "by_t0": by_t})
        log(f"S={S}: clocks/N {cim_sweeps + S}: best CIM+SA {rows[-1]['cim_plus_sa']['mean']:.4f}% (T0 "
            f"{best['cim_plus_sa']}) vs SA only {rows[-1]['sa_only']['mean']:.4f}% (T0 {best['sa_only']})")
    res = {"graph": ctx.name, "n": ctx.n, "bks": float(ctx.bks), "runs": args.runs, "cim_rounds": CIM_ROUNDS,
           "cim_params": PARAMS[ctx.name]["CIM"], "cim_params_file": os.environ["CIM_PARAMS_FILE"],
           "t_ref": t_rand, "t0_grid": t_grid, "t_end": T_END,
           "clock_model": f"CIM 1 round = {clk} clocks, SA 1 sweep = N clocks", "cim_clocks_per_round": clk,
           "cim_sweeps_equiv": cim_sweeps, "rows": rows,
           "seconds": round(time.perf_counter() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(out / "raw.npz", **arrays)
    log(f"saved: {out}")


if __name__ == "__main__":
    main()
