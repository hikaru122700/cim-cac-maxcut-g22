"""ga_paper_setting.py — Wu & Hao (PPSN 2012) MACUT の論文どおりの設定で GA を回し、CIM の初期集団と比べる。

論文の設定(Sec. 2.3〜2.6、3.1):
  集団 p = 10。初期集団はランダムな解 2p 個に TS をかけ、良い p 個を残す。
  交叉は親 m 個(m は {2, 3, 4} から毎回選ぶ)の grouping 交叉。
  子には TS を MaxIter = 10^6 反復かける。改善が Piter = 500 反復ないと、γ = 150 頂点を反転する。
  集団の更新は、子が集団のどれとも違い、最悪の個体より良ければ最悪の個体と入れ替える。
CIM の初期集団:2p 個のランダムな解の代わりに CIM 1500 周の解 2p 本を使う(ほかは同じ)。

クロック数(2026-12-14 の指摘):CIM 1 周 = 100 クロック。TS 1 反復 = N クロック(1 スピンを 1 クロックで処理)。
  ランダム:  (i + g) × MaxIter × N(i = 初期集団で TS を終えた本数、g = 世代)
  CIM:       2p × 1500 × 100 + 上と同じ
0 世代目より前の線は、1 本目の個体に TS を k 反復かけたときの値と、i 本目までの最良値で描く。

  python scripts/benchmarks/ga_paper_setting.py G22 --trials 14 --gens 1000
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "28")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CIM_PARAMS_FILE", "results/2026-11-30/cim_tune/v1_rounds1500/params.json")

import argparse  # noqa: E402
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

EXPERIMENT_KIND = "ga_paper_setting"
PAPER = {"pop": 10, "piter": 500, "gamma": 150, "max_iter": 1_000_000, "m_choices": (2, 3, 4)}
ALPHA_TENURE = 15  # modules/GA.py の既定(Galinier らの tenure の型)
CIM_ROUNDS = 1500
CIM_CLOCKS_PER_ROUND = 100
CIM_BATCH = 64
K_PREFIX = (1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000)
SEED_BASE = 1_214_000_000
BKS = {"G22": 13359, "G55": 10299, "G70": 9591, "K2000": 33337}


def multi_parent_crossover(parents: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Wu & Hao の grouping 交叉。parents は (m, n) の 0/1。子(0/1)を返す。

    各頂点の (s_1, ..., s_m) の並びを番号にすると、「親ごとに片側を 1 つ選んだ共通部分」は同じ番号の頂点の集合。
    いちばん多い番号の頂点を側 0、残りでいちばん多い番号の頂点を側 1 にし、残りはランダムに置く。
    """
    m, n = parents.shape
    code = (parents.astype(np.int64) << np.arange(m, dtype=np.int64)[:, None]).sum(axis=0)
    counts = np.bincount(code, minlength=2**m)
    first = int(np.argmax(counts))
    counts[first] = -1
    second = int(np.argmax(counts))
    child = (rng.random(n) < 0.5).astype(np.int8)
    child[code == first] = 0
    if counts[second] > 0:
        child[code == second] = 1
    return child


def is_duplicate(pop: np.ndarray, child: np.ndarray) -> bool:
    """child が集団のどれかと同じ解(全反転を含む)なら True。"""
    same = (pop == child[None, :]).all(axis=1) | (pop != child[None, :]).all(axis=1)
    return bool(same.any())


def update_population(pop: np.ndarray, fits: np.ndarray, child: np.ndarray, fit: float) -> bool:
    """子が集団のどれとも違い、最悪の個体より良ければ入れ替える(論文 Sec. 2.6)。"""
    worst = int(np.argmin(fits))
    if fit <= fits[worst] or is_duplicate(pop, child):
        return False
    pop[worst] = child
    fits[worst] = fit
    return True


def ts(ctx, signs01: np.ndarray, iters: int, seeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cuts, s = tabu_refine_batch(ctx.n, ctx.edges, ctx.weights, signs01, ts_iters=iters, cr=PAPER["piter"],
                                gamma_pert=PAPER["gamma"], alpha_tenure=ALPHA_TENURE,
                                seeds=(seeds % (2**31)).astype(np.int64))
    return np.asarray(cuts, float), np.asarray(s).astype(np.int8)


def cim_solutions(ctx, count: int, seed0: int) -> np.ndarray:
    seeds = np.arange(seed0, seed0 + count, dtype=np.int64)
    out = []
    for s in range(0, count, CIM_BATCH):
        _, sg = run_cim(ctx, CIM_ROUNDS, len(seeds[s:s + CIM_BATCH]), seeds[s:s + CIM_BATCH])
        out.append((np.asarray(sg) > 0).astype(np.int8))
    return np.concatenate(out)


def best_distinct(signs: np.ndarray, cuts: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """カットの良い順に、重複しない p 個を残す。"""
    pop, fits = [], []
    for i in np.argsort(-cuts, kind="stable"):
        if pop and is_duplicate(np.asarray(pop), signs[i]):
            continue
        pop.append(signs[i])
        fits.append(cuts[i])
        if len(pop) == p:
            break
    if len(pop) < p:
        raise RuntimeError("not enough distinct initial solutions")
    return np.asarray(pop), np.asarray(fits)


def run_graph(name: str, trials: int, gens: int, log) -> dict:
    ctx = load_context(name)
    n, p, it = ctx.n, PAPER["pop"], PAPER["max_iter"]
    bks = BKS[name]
    rng0 = np.random.default_rng(SEED_BASE)
    t0 = time.perf_counter()
    init = {"random": (rng0.random((trials * 2 * p, n)) < 0.5).astype(np.int8),
            "cim": cim_solutions(ctx, trials * 2 * p, SEED_BASE)}
    log(f"{name}: CIM {trials * 2 * p} runs ({time.perf_counter() - t0:.0f}s)")
    conds = list(init)
    flat = np.concatenate([init[c] for c in conds])  # (conds*trials*2p, n)
    seeds = SEED_BASE + np.arange(len(flat), dtype=np.int64)
    gap = lambda c: 100 * (bks - c) / bks  # noqa: E731

    # 0 世代目より前:各 trial の 1 本目に TS を k 反復
    firsts = flat.reshape(len(conds), trials, 2 * p, n)[:, :, 0].reshape(-1, n)
    first_seeds = seeds.reshape(len(conds), trials, 2 * p)[:, :, 0].reshape(-1)
    prefix = {0: ctx.score(np.where(firsts > 0, 1, -1).astype(np.int8)).astype(float)}
    for k in K_PREFIX:
        prefix[k], _ = ts(ctx, firsts, k, first_seeds)
    t0 = time.perf_counter()
    cuts0, signs0 = ts(ctx, flat, it, seeds)
    log(f"{name}: initial TS {len(flat)} x {it} ({time.perf_counter() - t0:.0f}s)")
    cuts0 = cuts0.reshape(len(conds), trials, 2 * p)
    signs0 = signs0.reshape(len(conds), trials, 2 * p, n)
    if not np.allclose(cuts0[:, :, 0].reshape(-1), ts(ctx, firsts, it, first_seeds)[0]):
        raise RuntimeError("TS is not reproducible with the same seed")

    pops = np.zeros((len(conds), trials, p, n), np.int8)
    fits = np.zeros((len(conds), trials, p))
    for c in range(len(conds)):
        for t in range(trials):
            pops[c, t], fits[c, t] = best_distinct(signs0[c, t], cuts0[c, t], p)
    hist = [fits.max(axis=2).copy()]
    accepted = np.zeros((len(conds), trials), np.int64)
    rngs = [np.random.default_rng(SEED_BASE + 7 + i) for i in range(len(conds) * trials)]
    t0 = time.perf_counter()
    for g in range(1, gens + 1):
        children = np.zeros((len(conds) * trials, n), np.int8)
        for i, r in enumerate(rngs):
            c, t = divmod(i, trials)
            m = int(r.choice(PAPER["m_choices"]))
            idx = r.choice(p, size=m, replace=False)
            children[i] = multi_parent_crossover(pops[c, t, idx], r)
        cc, cs = ts(ctx, children, it, SEED_BASE + 10_000_000 * g + np.arange(len(children)))
        for i in range(len(children)):
            c, t = divmod(i, trials)
            accepted[c, t] += update_population(pops[c, t], fits[c, t], cs[i], cc[i])
        hist.append(fits.max(axis=2).copy())
        if g % 10 == 0 or g == gens:
            h = hist[-1]
            log(f"{name}: gen {g} " + " ".join(f"{c} {gap(h[i]).mean():.4f}%" for i, c in enumerate(conds))
                + f" ({time.perf_counter() - t0:.0f}s)")
    hist = np.asarray(hist)  # (gens+1, conds, trials)

    clk_ts = it * n
    res = {"n": n, "bks": bks, "trials": trials, "gens": gens, "conds": {}}
    for ci, c in enumerate(conds):
        off = 2 * p * CIM_ROUNDS * CIM_CLOCKS_PER_ROUND if c == "cim" else 0
        sl = slice(ci * trials, (ci + 1) * trials)
        pre = [{"clocks": off + k * n, "gap_mean": float(gap(prefix[k][sl]).mean())} for k in [0, *K_PREFIX]]
        run_best = np.maximum.accumulate(cuts0[ci], axis=1)  # (trials, 2p)
        pre += [{"clocks": off + (i + 1) * clk_ts, "gap_mean": float(gap(run_best[:, i]).mean())}
                for i in range(2 * p)]
        gen_rows = [{"gen": g, "clocks": off + (2 * p + g) * clk_ts,
                     "gap_mean": float(gap(hist[g, ci]).mean()),
                     "gap_min": float(gap(hist[g, ci]).min()), "gap_max": float(gap(hist[g, ci]).max())}
                    for g in range(gens + 1)]
        res["conds"][c] = {"start_gap_mean": float(gap(ctx.score(np.where(init[c] > 0, 1, -1).astype(np.int8))).mean()),
                           "pre_gen0": pre, "generations": gen_rows,
                           "accepted_mean": float(accepted[ci].mean()),
                           "final_cuts": hist[-1, ci].tolist()}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("graphs", nargs="+")
    ap.add_argument("--trials", type=int, default=14)
    ap.add_argument("--gens", type=int, default=1000)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    bad = [g for g in a.graphs if g not in BKS]
    if bad:
        raise SystemExit(f"unknown graphs: {bad}")
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(q.name.split("_", 1)[0][1:]) for q in root.iterdir()
            if q.is_dir() and q.name.split("_", 1)[0][1:].isdigit()]
    desc = f"{'_'.join(a.graphs)}_R{a.trials}_gen{a.gens}" + (f"_{a.tag}" if a.tag else "")
    out = root / f"v{max(nums, default=0) + 1}_{desc}"
    out.mkdir()

    def log(msg: str) -> None:
        print(msg, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    summary = {"paper": {**PAPER, "m_choices": list(PAPER["m_choices"])}, "alpha_tenure": ALPHA_TENURE,
               "clock_model": "CIM 1 round = 100 clocks; TS 1 iteration = N clocks", "graphs": {}}
    for g in a.graphs:
        summary["graphs"][g] = run_graph(g, a.trials, a.gens, log)
        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"saved {out}")


if __name__ == "__main__":
    main()
