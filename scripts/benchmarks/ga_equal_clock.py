"""ga_equal_clock.py — GA の初期集団を CIM で作る方法を、回路のクロック数で比べる(検証11)。

各 trial で CIM(1500 周)を K = 40 本回し、集団サイズ 10 の GA(メメティック、Wu & Hao 2012)を 3 通りの初期集団で回す:
  random   一様ランダムな解 10 個
  cim_all  CIM の先頭 10 本(選別なし。CIM は 10 本分だけ数える)
  cim_cut  CIM 40 本からカット値の上位 10 本(CIM は 40 本分を数える)
世代ごとの各 trial の最良値を保存し、クロック数への換算は plot_ga_equal_clock.py で行う。
random は、CIM 40 本分のクロックを TS の反復に回した世代数(モデル B)まで回す。

クロックのモデル(N はスピン数):
  CIM 1 周 = N クロック。
  モデル A:TS の 1 反復 = N クロック(N 個のスピンの利得を 1 個ずつ見る。SA の「1 クロックにスピン 1 個」と同じ数え方)
  モデル B:TS の 1 反復 = 1 クロック(N 個の利得の最大を並列の比較器で 1 クロックで選ぶ)
  交叉(N クロック)は TS(1 世代あたり ts_iters 反復)に比べて小さいので数えない。

  python scripts/benchmarks/ga_equal_clock.py G22 G55 G70 K2000
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CIM_PARAMS_FILE", "results/2026-11-30/cim_tune/v1_rounds1500/params.json")

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import date  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modules.GA import simulate_ga_batch  # noqa: E402
from scripts.benchmarks.algo_registry import PARAMS, load_context, run_cim  # noqa: E402

EXPERIMENT_KIND = "ga_equal_clock"
CIM_ROUNDS = 1500
POP = 10
K = 40
TRIALS = 16
CIM_GENS = 1000          # CIM 条件で回す世代数
CIM_SEED_BASE = 750_000_000
GA_SEED_BASE = 760_000_000
CIM_BATCH = 64
GRAPHS = ("G22", "G55", "G70", "K2000")


def random_generations(n: int, ts_iters: int) -> int:
    """モデル B で cim_cut の CIM_GENS 世代目と同じクロック数になるランダム条件の世代数(5% の余裕)。"""
    return math.ceil((K * CIM_ROUNDS * n / ts_iters + CIM_GENS) * 1.05)


def out_dir(graphs) -> Path:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_{'_'.join(graphs)}_pop{POP}_k{K}_R{CIM_ROUNDS}"
    out.mkdir()
    return out


def run_graph(g: str, out: Path, log) -> dict:
    ctx = load_context(g)
    gp = dict(PARAMS[g]["GA"])
    gp["pop_size"] = POP
    cim_seeds = np.arange(TRIALS * K, dtype=np.int64) + CIM_SEED_BASE
    t0 = time.perf_counter()
    cuts_l, signs_l = [], []
    for s in range(0, len(cim_seeds), CIM_BATCH):
        c, sg = run_cim(ctx, CIM_ROUNDS, len(cim_seeds[s:s + CIM_BATCH]), cim_seeds[s:s + CIM_BATCH])
        cuts_l.append(np.asarray(c))
        signs_l.append(np.asarray(sg))
    cuts = np.concatenate(cuts_l)
    signs = np.concatenate(signs_l)
    np.testing.assert_allclose(ctx.score(signs), cuts, rtol=0, atol=1e-7)
    cuts, signs = cuts.reshape(TRIALS, K), signs.reshape(TRIALS, K, ctx.n)
    log(f"{g}: CIM {TRIALS * K} runs x {CIM_ROUNDS} rounds in {time.perf_counter() - t0:.0f}s; "
        f"mean gap {100 * (ctx.bks - cuts.mean()) / ctx.bks:.3f}%")
    picks = {"cim_all": np.tile(np.arange(POP), (TRIALS, 1)),
             "cim_cut": np.stack([np.argsort(-cuts[t], kind="stable")[:POP] for t in range(TRIALS)])}
    ga_seeds = np.arange(TRIALS, dtype=np.int64) + GA_SEED_BASE
    gens = {"random": random_generations(ctx.n, gp["ts_iters"]), "cim_all": CIM_GENS, "cim_cut": CIM_GENS}
    save = {"cim_cuts": cuts, "ga_seeds": ga_seeds, "cim_seeds": cim_seeds}
    for cond, G in gens.items():
        init = None
        if cond != "random":
            init = np.stack([signs[t, picks[cond][t]] for t in range(TRIALS)])
            save[f"{cond}_picks"] = picks[cond]
        t0 = time.perf_counter()
        best, best_signs, hist = simulate_ga_batch(
            ctx.n, ctx.edges, ctx.weights, TRIALS, **gp, seeds=ga_seeds, max_generations=G,
            init_population=init, return_history=True)
        np.testing.assert_allclose(ctx.score(best_signs), best, rtol=0, atol=1e-7)
        save[f"{cond}_history"] = np.asarray(hist)
        log(f"{g} {cond}: {G} gens, final gap {100 * (ctx.bks - best.mean()) / ctx.bks:.3f}%, "
            f"gen0 {100 * (ctx.bks - np.asarray(hist)[0].mean()) / ctx.bks:.3f}% ({time.perf_counter() - t0:.0f}s)")
    np.savez_compressed(out / f"{g}.npz", **save)
    return {"n": ctx.n, "bks": ctx.bks, "ga_params": gp, "generations": gens,
            "cim_params": PARAMS[g]["CIM"]}


def main() -> None:
    graphs = [a for a in sys.argv[1:]] or list(GRAPHS)
    bad = [g for g in graphs if g not in PARAMS]
    if bad:
        raise SystemExit(f"unknown graphs: {bad}")
    out = out_dir(graphs)

    def log(msg: str) -> None:
        print(msg, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    meta = {"experiment": EXPERIMENT_KIND, "pop": POP, "K": K, "trials": TRIALS, "cim_rounds": CIM_ROUNDS,
            "cim_gens": CIM_GENS, "cim_params_file": os.environ["CIM_PARAMS_FILE"],
            "seed_base": {"cim": CIM_SEED_BASE, "ga": GA_SEED_BASE}, "graphs": {}}
    for g in graphs:
        meta["graphs"][g] = run_graph(g, out, log)
        (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float),
                                       encoding="utf-8")
    log(f"saved {out}")


if __name__ == "__main__":
    main()
