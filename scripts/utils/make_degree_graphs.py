"""make_degree_graphs.py — 検証12(次数の調査)に使うグラフを作り、長い SA の開始温度と最良のカット値を決める。

8 問題では、平均次数と b10(最良解のうち J の上位 10 個の固有ベクトルが占める割合)が同じ順に並び、
どちらが CIM の解を近傍に入れるのかを分けられなかった。そこで次のグラフ(すべて 2000 頂点)を作る。

  R3・R5・R10・R40  一様ランダムグラフ(重み 1)。平均次数 3・5・10・40。G22(平均次数 20、重み 1)と並べて次数だけを変える
  G22pm             G22 と同じ辺に ±1 の重みを無作為に付けたもの。平均次数は G22 と同じ 20
  B5                頂点を 2 組に分け、辺の 90% を組の間、10% を組の中に置いたランダムグラフ(重み 1、平均次数 5)

開始温度は、ランダム解から 5000 スイープの SA を各 48 本回し、平均のカット値が一番高い温度(0.5・1・2)とした
(2026-11-16 の G55・G70 の下調べと同じ決め方)。最良のカット値は、その温度で 42104 スイープの SA を 96 本回した最大値で、
文献の BKS の代わりに「BKS とのずれ」の基準に使う(valley_other_graphs の 960 本で更新されることがある)。

  python scripts/utils/make_degree_graphs.py
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "24")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

N = 2000
SEED = 20261206
OUT = ROOT / "input" / "degree"
STUDY = OUT / "study.json"
T_CANDIDATES = (0.5, 1.0, 2.0)
PRE_RUNS, PRE_SWEEPS = 48, 5000
LONG_RUNS, LONG_SWEEPS = 96, 42104
T_END = 0.001


def random_graph(n: int, m: int, rng: np.random.Generator) -> np.ndarray:
    """重複と自己ループのない一様ランダムな m 本の辺(G(n, m))。"""
    chosen: set[tuple[int, int]] = set()
    while len(chosen) < m:
        a = rng.integers(0, n, size=2 * (m - len(chosen)))
        b = rng.integers(0, n, size=len(a))
        for i, j in zip(a.tolist(), b.tolist()):
            if i != j:
                chosen.add((min(i, j), max(i, j)))
            if len(chosen) == m:
                break
    return np.array(sorted(chosen), dtype=np.int64)


def planted_bipartite(n: int, m: int, cross: float, rng: np.random.Generator) -> np.ndarray:
    """頂点を半分ずつの 2 組に分け、辺の cross の割合を組の間、残りを組の中に置く。"""
    side = rng.permutation(n) < n // 2
    a_set, b_set = np.flatnonzero(side), np.flatnonzero(~side)
    m_cross = int(round(m * cross))
    chosen: set[tuple[int, int]] = set()
    while len(chosen) < m_cross:
        i, j = int(rng.choice(a_set)), int(rng.choice(b_set))
        chosen.add((min(i, j), max(i, j)))
    while len(chosen) < m:
        grp = a_set if rng.random() < 0.5 else b_set
        i, j = (int(x) for x in rng.choice(grp, 2, replace=False))
        chosen.add((min(i, j), max(i, j)))
    return np.array(sorted(chosen), dtype=np.int64)


def write_graph(path: Path, n: int, edges: np.ndarray, weights: np.ndarray) -> None:
    lines = [f"{n} {len(edges)}"] + [f"{i + 1} {j + 1} {int(w)}" for (i, j), w in zip(edges.tolist(), weights.tolist())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_g22_edges() -> np.ndarray:
    rows = (ROOT / "input" / "G22.txt").read_text(encoding="utf-8").split("\n")[1:]
    return np.array([[int(r.split()[0]) - 1, int(r.split()[1]) - 1] for r in rows if r.strip()], dtype=np.int64)


def build_graphs() -> dict:
    if STUDY.exists():
        raise SystemExit(f"{STUDY} は既にある(上書きしない)")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    study = {}
    for deg in (3, 5, 10, 40):
        e = random_graph(N, N * deg // 2, rng)
        name = f"R{deg}"
        write_graph(OUT / f"{name}.txt", N, e, np.ones(len(e)))
        study[name] = {"kind": "random", "avg_degree": deg, "weighted": False}
    e = read_g22_edges()
    w = rng.choice([-1, 1], size=len(e))
    write_graph(OUT / "G22pm.txt", N, e, w)
    study["G22pm"] = {"kind": "G22 edges, random ±1 weights", "avg_degree": 2 * len(e) / N, "weighted": True}
    e = planted_bipartite(N, N * 5 // 2, 0.9, rng)
    write_graph(OUT / "B5.txt", N, e, np.ones(len(e)))
    study["B5"] = {"kind": "planted 2 groups, 90% of edges between groups", "avg_degree": 5, "weighted": False}
    for name, info in study.items():
        info["path"] = f"input/degree/{name}.txt"
        info["n"] = N
        info["seed"] = SEED
    STUDY.write_text(json.dumps(study, ensure_ascii=False, indent=1), encoding="utf-8")
    return study


def sa(ctx, runs: int, sweeps: int, t0: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    from modules.SA import simulate_sa_warm

    init = np.random.default_rng(seed).choice(np.array([-1, 1], np.int8), (runs, ctx.n))
    cut, signs = simulate_sa_warm(ctx.n, ctx.edges, ctx.weights, init, sweeps * ctx.n, t_start=t0, t_end=T_END,
                                  seeds=seed + np.arange(runs, dtype=np.int64))
    signs = np.where(np.asarray(signs) > 0, 1, -1).astype(np.int8)
    cut = np.asarray(cut, dtype=np.float64)
    if not np.array_equal(ctx.score(signs).astype(np.float64), cut):
        raise RuntimeError("rescored cut differs from SA's best cut")
    return cut, signs


def main() -> None:
    study = build_graphs()
    import scripts.benchmarks.algo_registry as reg

    for name, info in study.items():
        reg.DATASETS[name] = {"path": info["path"], "bks": 0, "weighted": info["weighted"]}
        ctx = reg.load_context(name)
        t0 = time.perf_counter()
        means = {t: float(sa(ctx, PRE_RUNS, PRE_SWEEPS, t, SEED + 1000 * k)[0].mean())
                 for k, t in enumerate(T_CANDIDATES)}
        t_best = max(means, key=means.get)
        cut, _ = sa(ctx, LONG_RUNS, LONG_SWEEPS, t_best, SEED + 100_000)
        info.update({"t_start": t_best, "t_start_means": means, "bks": int(cut.max()),
                     "bks_source": f"max of {LONG_RUNS} SA runs x {LONG_SWEEPS} sweeps at T0={t_best:g}",
                     "edges": len(ctx.edges)})
        print(f"{name}: m={len(ctx.edges)} T0 means {means} -> {t_best:g}; best cut {int(cut.max())} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
        STUDY.write_text(json.dumps(study, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
