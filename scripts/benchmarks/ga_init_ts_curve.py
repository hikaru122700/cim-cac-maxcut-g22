"""ga_init_ts_curve.py — GA の初期集団に TS をかける途中の gap を測る(クロック数の図を左へ伸ばす)。

検証11(ga_equal_clock.py)の履歴は、初期集団 10 個に TS(ts_iters 反復)をかけ終えた 0 世代目からしかない。
そのため、クロック数の図で GA の線が 10 × ts_iters(約 10^5.5 N)から始まっていた。
初期集団の各個体に TS を k 反復だけかけたときの集団の最良値を測り、0 世代目より前の線を描けるようにする。

  ランダム:検証11 と同じランダムな集団 10 個(同じ乱数)。k = 0 はランダムな解そのもの。
  CIM 40→10:検証11 と同じ種で CIM 40 本を回し直し、カット値の上位 10 本。k = 0 は CIM の解そのもの。
  クロック数 / N(モデル A、TS 1 反復 = N クロック):ランダム 10 k、CIM 40 × 1500 + 10 k。
TS は同じ種なら k 反復で止めた結果が長い TS の途中の最良値と一致する。k = ts_iters の値が検証11 の 0 世代目と
一致することを確かめる。

  python scripts/benchmarks/ga_init_ts_curve.py G22 G55 G70 K2000
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CIM_PARAMS_FILE", "results/2026-11-30/cim_tune/v1_rounds1500/params.json")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import date  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modules.GA import tabu_refine_batch  # noqa: E402
from scripts.benchmarks.algo_registry import load_context, run_cim  # noqa: E402

EXPERIMENT_KIND = "ga_init_ts_curve"
GA_RUN = ROOT / "results" / "2026-12-06" / "ga_equal_clock" / "v1_G22_G55_G70_K2000_pop10_k40_R1500"
K_GRID = (1, 3, 10, 30, 100, 300, 1000, 3000, 10000)
CIM_BATCH = 64


def random_population(seeds: np.ndarray, pop: int, n: int) -> np.ndarray:
    """simulate_ga_batch と同じ乱数で作るランダムな初期集団(0/1)。"""
    out = np.zeros((len(seeds), pop, n), np.int8)
    for t, s in enumerate(seeds):
        rng = np.random.default_rng(int(s))
        for j in range(pop):
            out[t, j] = (rng.random(n) < 0.5).astype(np.int8)
    return out


def cim_population(ctx, meta: dict, z, log) -> np.ndarray:
    """検証11 と同じ種で CIM を回し直し、cim_cut の 10 本(±1)を返す。カット値が保存値と一致するか確かめる。"""
    seeds = np.asarray(z["cim_seeds"])
    cuts, signs = [], []
    t0 = time.perf_counter()
    for s in range(0, len(seeds), CIM_BATCH):
        c, sg = run_cim(ctx, meta["cim_rounds"], len(seeds[s:s + CIM_BATCH]), seeds[s:s + CIM_BATCH])
        cuts.append(np.asarray(c))
        signs.append(np.asarray(sg))
    cuts = np.concatenate(cuts).reshape(z["cim_cuts"].shape)
    if not np.allclose(cuts, z["cim_cuts"], rtol=0, atol=1e-7):
        raise RuntimeError(f"{ctx.name}: CIM cuts differ from ga_equal_clock")
    signs = np.concatenate(signs).reshape(*cuts.shape, ctx.n)
    picks = np.asarray(z["cim_cut_picks"])
    log(f"{ctx.name}: CIM rerun matches ({time.perf_counter() - t0:.0f}s)")
    return np.stack([signs[t, picks[t]] for t in range(len(picks))])


def curve(ctx, gp: dict, init: np.ndarray, seeds: np.ndarray, ks: list[int]) -> dict:
    """各個体に TS を k 反復かけたときの、trial ごとの集団の最良カット。k = 0 は init そのもの。"""
    trials, pop, n = init.shape
    flat = init.reshape(trials * pop, n)
    init_seeds = ((seeds.repeat(pop) + np.arange(trials * pop)) % (2**31)).astype(np.int64)
    out = {0: ctx.score(np.where(flat > 0, 1, -1).astype(np.int8)).reshape(trials, pop).max(axis=1).astype(float)}
    for k in ks:
        cuts, _ = tabu_refine_batch(ctx.n, ctx.edges, ctx.weights, flat, ts_iters=k, cr=gp["cr"],
                                    alpha_tenure=gp["alpha_tenure"], seeds=init_seeds)
        out[k] = np.asarray(cuts, float).reshape(trials, pop).max(axis=1)
    return out


def main() -> None:
    graphs = sys.argv[1:] or ["G22", "G55", "G70", "K2000"]
    meta = json.loads((GA_RUN / "meta.json").read_text(encoding="utf-8"))
    bad = [g for g in graphs if g not in meta["graphs"]]
    if bad:
        raise SystemExit(f"unknown graphs: {bad}")
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_{'_'.join(graphs)}_pop{meta['pop']}_k{meta['K']}"
    out.mkdir()

    def log(msg: str) -> None:
        print(msg, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    summary = {"source": str(GA_RUN.relative_to(ROOT)), "k_grid": list(K_GRID),
               "clock_model": "A: TS 1 iteration = N clocks, CIM 1 round = N clocks", "graphs": {}}
    for g in graphs:
        info = meta["graphs"][g]
        gp, bks = info["ga_params"], info["bks"]
        ctx = load_context(g)
        z = np.load(GA_RUN / f"{g}.npz")
        seeds = np.asarray(z["ga_seeds"], np.int64)
        ks = [k for k in K_GRID if k < gp["ts_iters"]] + [gp["ts_iters"]]
        inits = {"random": random_population(seeds, meta["pop"], ctx.n),
                 "cim_cut": (cim_population(ctx, meta, z, log) > 0).astype(np.int8)}
        offsets = {"random": 0, "cim_cut": meta["K"] * meta["cim_rounds"]}
        res = {}
        for cond, init in inits.items():
            t0 = time.perf_counter()
            c = curve(ctx, gp, init, seeds, ks)
            gen0 = np.asarray(z[f"{cond}_history"])[0]
            if not np.allclose(c[gp["ts_iters"]], gen0, rtol=0, atol=1e-7):
                raise RuntimeError(f"{g} {cond}: k = ts_iters differs from generation 0 of ga_equal_clock")
            res[cond] = [{"k": k, "clocks_per_N": offsets[cond] + meta["pop"] * k,
                          "gap_mean": float((100 * (bks - c[k]) / bks).mean())} for k in [0] + ks]
            log(f"{g} {cond}: " + ", ".join(f"k={r['k']} {r['gap_mean']:.3f}%" for r in res[cond])
                + f" ({time.perf_counter() - t0:.0f}s, gen0 matches)")
        summary["graphs"][g] = {"n": ctx.n, "bks": bks, "ts_iters": gp["ts_iters"], **res}
        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"saved {out}")


if __name__ == "__main__":
    main()
