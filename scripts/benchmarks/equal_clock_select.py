"""equal_clock_select.py — 選別（256 本から上位 16 本）を含めて、回路のクロック数をそろえて比べる(検証10)。

equal_clock_sa(検証9)は CIM を 1 本ずつ比べた。G22 では CIM の利点は上位を選ぶことから来ていた(第 4 章)ので、
選別に使う CIM 256 本分のクロックを含めて比べる。クロック数の見積もりは検証9 と同じ(CIM 1 周 = SA 1 スイープ = N クロック)。

  1 組(CIM＋選別＋SA):CIM 1500 周 × 256 本 → カット値の上位 16 本 → 各 SA 5000 スイープ → 16 本の最良値
       クロック数 = (256 × 1500 + 16 × 5000) N = 464000 N
  1 組(SA だけ):ランダムな初期解 16 本 → 各 SA (256 × 1500 / 16 + 5000) = 29000 スイープ → 16 本の最良値
       クロック数 = 16 × 29000 N = 464000 N

CIM＋選別＋SA は valley_other_graphs(2026-11-30 v6〜v9)の値をそのまま使う(1 組 256 本、上位 16 本、SA 5000 スイープ)。
SA だけの T0 は、ランダムな解に合う REF_T_START。組ごとの最良値を Mann–Whitney 両側で比べる。

  python scripts/benchmarks/equal_clock_select.py --graph G22 --pools 30

12/14 の指摘で CIM 1 周を 100 クロックとする数え方を足した(--cim-clocks-per-round 100)。
  SA だけ:各 (256 × 1500 × 100 / (16 N) + 5000) スイープ(G22・K2000 6200、G55 5480、G70 5240)。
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
from scipy.stats import mannwhitneyu  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.SA import simulate_sa_warm  # noqa: E402
from scripts.benchmarks.algo_registry import load_context  # noqa: E402
from scripts.benchmarks.valley_other_graphs import REF_T_START  # noqa: E402

EXPERIMENT_KIND = "equal_clock_select"
RUNS = {
    "G22": "results/2026-11-30/valley_other_graphs/v6_G22_P100_ref960_B1600_T2_R1500",
    "G55": "results/2026-11-30/valley_other_graphs/v7_G55_P100_ref960_B1600_T0p5_R1500",
    "G70": "results/2026-11-30/valley_other_graphs/v8_G70_P100_ref960_B1600_T0p5_R1500",
    "K2000": "results/2026-11-30/valley_other_graphs/v9_K2000_P6_ref96_B400_T10_R1500",
}
CIM_ROUNDS, CIM_K, TOP, SA_SWEEPS, T_END = 1500, 256, 16, 5000, 0.001
RANDOM_SWEEPS = CIM_K * CIM_ROUNDS // TOP + SA_SWEEPS      # 29000
SEED_BASE = 740_000_000
GRAPH_OFFSET = {"G22": 0, "G55": 1_000_000, "G70": 2_000_000, "K2000": 3_000_000}


def gap(cut: np.ndarray, bks: float) -> np.ndarray:
    return (bks - np.asarray(cut, np.float64)) / bks * 100.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, choices=tuple(RUNS))
    ap.add_argument("--pools", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--cim-clocks-per-round", type=int, default=0,
                    help="CIM 1 周のクロック数。0 なら N(SA 1 スイープと同じ)")
    args = ap.parse_args()
    ctx = load_context(args.graph)
    clk = args.cim_clocks_per_round or ctx.n
    if clk < 1 or (CIM_K * CIM_ROUNDS * clk) % (TOP * ctx.n):
        ap.error(f"CIM clocks are not a whole number of SA sweeps per run (N = {ctx.n})")
    random_sweeps = CIM_K * CIM_ROUNDS * clk // (TOP * ctx.n) + SA_SWEEPS
    z = np.load(ROOT / RUNS[args.graph] / "raw.npz")
    n_pools = z["cim_all_cut"].shape[0]
    if z["cim_all_cut"].shape[1] != CIM_K or len(z["sa_cim_final_cut"]) != n_pools * TOP:
        raise RuntimeError("valley run does not have 256 CIM runs and 16 SA per pool")
    pools = min(args.pools, n_pools)
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(q.name.split("_", 1)[0][1:]) for q in root.iterdir()
            if q.is_dir() and q.name.split("_", 1)[0][1:].isdigit()]
    tag = "" if clk == ctx.n else f"_clk{clk}"
    out = root / f"v{max(nums, default=0) + 1}_{ctx.name}_P{pools}{tag}"
    out.mkdir()

    def log(msg: str) -> None:
        print(msg, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    t0 = time.perf_counter()
    cim_best = gap(z["sa_cim_final_cut"].reshape(n_pools, TOP)[:pools].max(axis=1), ctx.bks)
    off = GRAPH_OFFSET[ctx.name]
    m = pools * TOP
    init = np.random.default_rng(SEED_BASE + off).choice(np.array([-1, 1], np.int8), (m, ctx.n))
    seeds = SEED_BASE + off + 100_000 + np.arange(m, dtype=np.int64)
    cuts = []
    for s in range(0, m, args.batch):
        c, sg = simulate_sa_warm(ctx.n, ctx.edges, ctx.weights, init[s:s + args.batch], random_sweeps * ctx.n,
                                 t_start=REF_T_START[ctx.name], t_end=T_END, seeds=seeds[s:s + args.batch])
        c = np.asarray(c, np.float64)
        pm = np.where(np.asarray(sg) > 0, 1, -1).astype(np.int8)
        if not np.array_equal(ctx.score(pm).astype(np.float64), c):
            raise RuntimeError("rescored SA cut differs")
        cuts.append(c)
        log(f"random SA {s + len(c)}/{m} ({time.perf_counter() - t0:.0f}s)")
    rnd = np.concatenate(cuts)
    rnd_best = gap(rnd.reshape(pools, TOP).max(axis=1), ctx.bks)
    p = float(mannwhitneyu(cim_best, rnd_best, alternative="two-sided").pvalue)

    def st(g: np.ndarray) -> dict:
        return {"mean": float(g.mean()), "ci95": float(1.96 * g.std(ddof=1) / np.sqrt(len(g))),
                "median": float(np.median(g)), "bks_reached": int((g <= 0).sum())}

    res = {"graph": ctx.name, "pools": pools, "cim_clocks_per_round": clk,
           "clocks_per_N": CIM_K * CIM_ROUNDS * clk // ctx.n + TOP * SA_SWEEPS,
           "cim_select_sa": st(cim_best), "sa_only": st(rnd_best), "p": p, "random_sweeps": random_sweeps,
           "random_t0": REF_T_START[ctx.name], "random_single_mean": float(gap(rnd, ctx.bks).mean()),
           "cim_single_mean": float(gap(z["sa_cim_final_cut"].reshape(n_pools, TOP)[:pools], ctx.bks).mean()),
           "source": RUNS[ctx.name], "seconds": round(time.perf_counter() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(out / "raw.npz", cim_best=cim_best, rnd_best=rnd_best, rnd_cut=rnd)
    log(f"{ctx.name}: per-pool best CIM+select+SA {cim_best.mean():.4f}% vs SA only {rnd_best.mean():.4f}% "
        f"(p {p:.2g}); saved {out}")


if __name__ == "__main__":
    main()
