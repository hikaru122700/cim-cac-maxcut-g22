"""sa_matched_start_graphs.py — カット値をそろえた SA の解から始めた SA と、CIM の解から始めた SA を、1500 周の CIM で比べる。

11/8 の sa_matched_start(G22、CIM 2400 周)を、valley_other_graphs(CIM 1500 周)の問題に広げる。
問い:CIM の解から始めた SA が良いのは「開始解のカット値が良いから」か、「CIM の解だから」か。

手順(問題ごと):
  1. CIM の解:valley_other_graphs の cim_top(各プールのカット値の上位 16 本)。CIM の解から始めた SA の結果は
     同じ run の sa_cim_final_cut(seed は valley の "sa_cim")をそのまま使う。
  2. SA の解のプール:ランダムな解から SA(5000 スイープ、開始温度は valley と同じ)を pool 本回し、最良解をためる。
  3. CIM の解 1 本ずつに、カット値がいちばん近い SA の解を重複なしで対応させる(カット値の良い CIM の解から順に)。
  4. 対応させた SA の解から、CIM の解と同じ開始温度・同じ seed・同じスイープ数で SA を回す。違うのは開始解だけ。
  5. 比べる:BKS とのずれ、対応のある差(16 本組の平均と 1 本ずつ)、Wilcoxon 符号順位検定。

  python scripts/benchmarks/sa_matched_start_graphs.py --graph G55 --pool-mult 12
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "16")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import date  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from scripts.benchmarks.algo_registry import load_context  # noqa: E402
from scripts.benchmarks.sa_matched_start import describe, distance, gap_pct, match_by_cut  # noqa: E402
from scripts.benchmarks.valley_other_graphs import SWEEPS, run_sa, seeds_for  # noqa: E402

EXPERIMENT_KIND = "sa_matched_start_graphs"
VALLEY = {
    "G22": "results/2026-11-30/valley_other_graphs/v6_G22_P100_ref960_B1600_T2_R1500",
    "G55": "results/2026-11-30/valley_other_graphs/v7_G55_P100_ref960_B1600_T0p5_R1500",
    "G70": "results/2026-11-30/valley_other_graphs/v8_G70_P100_ref960_B1600_T0p5_R1500",
    "K2000": "results/2026-11-30/valley_other_graphs/v9_K2000_P6_ref96_B400_T10_R1500",
}
GROUP = 16
POOL_SEED_BASE = 760_000_000          # 既存の seed(60M〜740M 台)と重ならない
POOL_GRAPH_OFFSET = {"G22": 0, "G55": 1_000_000, "G70": 2_000_000, "K2000": 3_000_000}
BOOTSTRAP, BOOTSTRAP_SEED = 10_000, 20261207


def batched_sa(ctx, init: np.ndarray, seeds: np.ndarray, t_start: float, batch: int) -> tuple[np.ndarray, np.ndarray]:
    cuts, signs = [], []
    for s in range(0, len(init), batch):
        c, g = run_sa(ctx, init[s:s + batch], seeds[s:s + batch], SWEEPS, t_start)
        cuts.append(c)
        signs.append(g)
    return np.concatenate(cuts), np.concatenate(signs)


def paired(a: np.ndarray, b: np.ndarray, group: int, rng: np.random.Generator) -> dict:
    """a − b(カット値、対応あり)。16 本組の平均と、1 本ずつの両方で検定する。"""
    d1 = a - b
    ga = a.reshape(-1, group).mean(axis=1) - b.reshape(-1, group).mean(axis=1)
    boot = rng.choice(ga, (BOOTSTRAP, ga.size)).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean_cut_diff": float(d1.mean()), "group_ci95": [float(lo), float(hi)], "groups": int(ga.size),
            "group_wilcoxon_p": float(wilcoxon(ga).pvalue),
            "run_wilcoxon_p": float(wilcoxon(d1).pvalue), "runs": int(d1.size),
            "frac_cim_better": float((d1 > 0).mean()), "frac_tie": float((d1 == 0).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, choices=tuple(VALLEY))
    ap.add_argument("--pool-mult", type=int, default=12, help="SA の解のプール = CIM の解の本数 × この倍数")
    ap.add_argument("--pool-t-start", type=float, default=None, help="プールを作る SA の開始温度(省略時は valley と同じ)")
    ap.add_argument("--batch", type=int, default=400)
    args = ap.parse_args()
    if not 1 <= args.pool_mult <= 50:
        ap.error("pool-mult must be in [1, 50]")
    if not 1 <= args.batch <= 4000:
        ap.error("batch must be in [1, 4000]")

    run = Path(VALLEY[args.graph])
    meta = json.loads((run / "summary.json").read_text(encoding="utf-8"))["meta"]
    t_start = float(meta["t_start"])
    pool_t = t_start if args.pool_t_start is None else args.pool_t_start
    z = np.load(run / "raw.npz")
    ctx = load_context(args.graph)
    bks = float(ctx.bks)
    cim_init = z["cim_top"].astype(np.int8)
    cim_cut = ctx.score(cim_init).astype(np.float64)
    cim_final = z["sa_cim_final_cut"].astype(np.float64)
    n = len(cim_cut)
    if n % GROUP:
        raise RuntimeError(f"CIM の解の本数 {n} が {GROUP} の倍数でない")

    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / (f"v{max(nums, default=0) + 1}_{args.graph}_pool{n * args.pool_mult}_T{pool_t:g}".replace(".", "p"))
    out.mkdir()

    def log(msg: str) -> None:
        print(msg, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    t0 = time.perf_counter()
    log(f"{args.graph}: n={ctx.n}, CIM starts {n} (gap mean {gap_pct(cim_cut, bks).mean():.4f}%), "
        f"SA T0 {t_start} (pool T0 {pool_t}), valley run {run}")
    pool_n = n * args.pool_mult
    base = POOL_SEED_BASE + POOL_GRAPH_OFFSET[args.graph]
    rnd = np.random.default_rng(base).choice(np.array([-1, 1], np.int8), (pool_n, ctx.n))
    pool_cut, pool_signs = batched_sa(ctx, rnd, base + np.arange(pool_n, dtype=np.int64), pool_t, args.batch)
    del rnd
    log(f"pool: {pool_n} SA from random, gap mean {gap_pct(pool_cut, bks).mean():.4f}% "
        f"(best {gap_pct(pool_cut.max(), bks):.4f}%) ({time.perf_counter() - t0:.0f}s)")

    idx = match_by_cut(cim_cut, pool_cut)
    sa_init, sa_cut = pool_signs[idx], pool_cut[idx]
    del pool_signs
    mis = sa_cut - cim_cut
    log(f"matched: |cut diff| mean {np.abs(mis).mean():.3f}, max {np.abs(mis).max():.0f}, "
        f"exact {np.mean(mis == 0):.3f}, signed mean (SA − CIM) {mis.mean():+.3f}")
    d_pair = distance(sa_init, cim_init)

    t1 = time.perf_counter()
    seeds = seeds_for(ctx, "sa_cim", n)       # CIM の解から始めた SA(valley)と同じ seed
    sa_final, sa_signs = batched_sa(ctx, sa_init, seeds, t_start, args.batch)
    log(f"SA from matched SA starts: gap mean {gap_pct(sa_final, bks).mean():.4f}% ({time.perf_counter() - t1:.0f}s)")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    cmp = paired(cim_final, sa_final, GROUP, rng)
    res = {
        "meta": {"graph": args.graph, "n": ctx.n, "bks": bks, "runs": n, "group": GROUP, "sweeps": SWEEPS,
                 "t_start": t_start, "pool": pool_n, "pool_t_start": pool_t, "valley_run": str(run),
                 "match_abs_cut_diff": describe(np.abs(mis)), "match_exact_frac": float(np.mean(mis == 0)),
                 "match_signed_sa_minus_cim": float(mis.mean()),
                 "distance_sa_start_vs_cim_start": describe(d_pair)},
        "start_gap": {"cim": describe(gap_pct(cim_cut, bks)), "sa": describe(gap_pct(sa_cut, bks))},
        "final_gap": {"cim_start": describe(gap_pct(cim_final, bks)), "sa_start": describe(gap_pct(sa_final, bks)),
                      "random_start_same_t0": describe(gap_pct(z["sa_random_final_cut"].astype(np.float64), bks))},
        "final_gap_ci95": {k: float(1.96 * gap_pct(v, bks).std(ddof=1) / np.sqrt(n))
                           for k, v in (("cim_start", cim_final), ("sa_start", sa_final))},
        "distance_from_start_sa": describe(distance(sa_init, sa_signs)),
        "cim_minus_sa": cmp,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(out / "raw.npz", pool_cut=pool_cut, match_idx=idx, sa_start_cut=sa_cut, cim_start_cut=cim_cut,
                        sa_final_cut=sa_final, cim_final_cut=cim_final)
    log(f"final gap: CIM start {res['final_gap']['cim_start']['mean']:.4f}% vs matched SA start "
        f"{res['final_gap']['sa_start']['mean']:.4f}%; CIM − SA {cmp['mean_cut_diff']:+.2f} cut "
        f"[{cmp['group_ci95'][0]:+.2f}, {cmp['group_ci95'][1]:+.2f}], group p {cmp['group_wilcoxon_p']:.2e}, "
        f"run p {cmp['run_wilcoxon_p']:.2e}")
    log(f"saved: {out}")


if __name__ == "__main__":
    main()
