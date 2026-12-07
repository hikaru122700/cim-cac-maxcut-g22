"""make_size_graphs.py — 頂点数（スピン数）の影響を見るグラフを作る（12/7 MTG：効いているのはスピン数か）。

平均次数を G22 と同じ 20、重み 1 にそろえた一様ランダムグラフ G(n, m = 10n) を n = 800・2000・5000 で作り、
input/degree/ に置いて input/degree/study.json に書き足す（R20n800・R20n2000・R20n5000）。
開始温度と最良のカット値は make_degree_graphs.py と同じ決め方（5000 スイープ × 48 本で 0.5・1・2 から選び、
その温度で 42104 スイープ × 96 本の最大値）。CIM のパラメータは調整せず G22 の値を使う（同じ次数・重みのため）。

  python scripts/utils/make_size_graphs.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.utils.make_degree_graphs import (LONG_RUNS, LONG_SWEEPS, OUT, PRE_RUNS, PRE_SWEEPS,  # noqa: E402
                                              STUDY, T_CANDIDATES, random_graph, sa, write_graph)

SIZES = (800, 2000, 5000)
DEGREE = 20
SEED = 20261214


def main() -> None:
    study = json.loads(STUDY.read_text(encoding="utf-8"))
    names = [f"R{DEGREE}n{n}" for n in SIZES]
    if any(nm in study for nm in names):
        raise SystemExit(f"{names} のどれかは study.json に既にある（上書きしない）")
    import scripts.benchmarks.algo_registry as reg

    for k, (n, name) in enumerate(zip(SIZES, names)):
        rng = np.random.default_rng(SEED + k)
        e = random_graph(n, n * DEGREE // 2, rng)
        path = OUT / f"{name}.txt"
        if path.exists():
            raise SystemExit(f"{path} は既にある（上書きしない）")
        write_graph(path, n, e, np.ones(len(e)))
        info = {"kind": "random, size study", "avg_degree": DEGREE, "weighted": False,
                "path": f"input/degree/{name}.txt", "n": n, "seed": SEED + k}
        reg.DATASETS[name] = {"path": info["path"], "bks": 0, "weighted": False}
        ctx = reg.load_context(name)
        t0 = time.perf_counter()
        means = {t: float(sa(ctx, PRE_RUNS, PRE_SWEEPS, t, SEED + 1000 * j)[0].mean())
                 for j, t in enumerate(T_CANDIDATES)}
        t_best = max(means, key=means.get)
        cut, _ = sa(ctx, LONG_RUNS, LONG_SWEEPS, t_best, SEED + 100_000)
        info.update({"t_start": t_best, "t_start_means": means, "bks": int(cut.max()),
                     "bks_source": f"max of {LONG_RUNS} SA runs x {LONG_SWEEPS} sweeps at T0={t_best:g}",
                     "edges": len(ctx.edges)})
        study[name] = info
        STUDY.write_text(json.dumps(study, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{name}: n={n} m={len(ctx.edges)} T0 means {means} -> {t_best:g}; best cut {int(cut.max())} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
