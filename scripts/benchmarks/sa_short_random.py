"""sa_short_random.py — ランダムな解からの SA を、1500 スイープより短い長さでも回す(クロック数の図を左へ伸ばす)。

検証9(equal_clock_sa.py)の「SA だけ」は 1500 + S スイープ(S ≥ 0)しか回しておらず、
クロック数の図でランダムな解からの線が 1500 N から始まっていた。ランダムな解そのもの(0 スイープ)と
1〜1000 スイープの SA を足し、ランダムな解から線を描けるようにする。

条件は検証9 と同じ:ランダムな初期解(同じ乱数)、T0 は T_ref ×(1/16, 1/4, 1)から長さごとに平均が最も良いもの、
T_end = 0.001、本数は G22・G55・G70 128 本、K2000 32 本。

  python scripts/benchmarks/sa_short_random.py
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "24")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import date  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.algo_registry import load_context  # noqa: E402
from scripts.benchmarks.equal_clock_sa import GRAPH_OFFSET, SEED_BASE, T_END, T_FACTORS, gap_pct, sa, stat  # noqa: E402
from scripts.benchmarks.valley_other_graphs import REF_T_START  # noqa: E402

EXPERIMENT_KIND = "sa_short_random"
SWEEPS = (1, 3, 10, 30, 100, 300, 1000)
RUNS = {"G22": 128, "G55": 128, "G70": 128, "K2000": 32}   # 検証9 と同じ本数
SEED_SHORT = 730_000_000                                    # 検証9 の種(700M〜720M 台)と重ならない


def run_graph(name: str, runs: int, log) -> dict:
    ctx = load_context(name)
    off = GRAPH_OFFSET[name]
    # 検証9 と同じランダムな初期解
    init = np.random.default_rng(SEED_BASE["init"] + off).choice(np.array([-1, 1], np.int8), (runs, ctx.n))
    g0 = gap_pct(ctx.score(init).astype(np.float64), ctx.bks)
    rows = [{"sweeps": 0, "clocks_per_N": 0, "sa_only": stat(g0), "best_t0": None}]
    arrays = {"gap_S0": g0}
    log(f"{name}: random solutions gap {g0.mean():.3f}%")
    t_grid = [REF_T_START[name] * f for f in T_FACTORS]
    for s in SWEEPS:
        by_t = {}
        for ti, t in enumerate(t_grid):
            seeds = SEED_SHORT + off + s * 10_000 + ti * 1_000_000 + np.arange(runs, dtype=np.int64)
            g = gap_pct(sa(ctx, init, s, t, seeds, runs), ctx.bks)
            by_t[f"{t:g}"] = stat(g)
            arrays[f"gap_S{s}_T{ti}"] = g
        best = min(by_t, key=lambda k: by_t[k]["mean"])
        rows.append({"sweeps": s, "clocks_per_N": s, "sa_only": by_t[best], "best_t0": best, "by_t0": by_t})
        log(f"{name}: {s} sweeps: {by_t[best]['mean']:.4f}% (T0 {best})")
    return {"graph": name, "n": ctx.n, "bks": float(ctx.bks), "runs": runs, "t0_grid": t_grid, "t_end": T_END,
            "rows": rows, "arrays": arrays}


def main() -> None:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(q.name.split("_", 1)[0][1:]) for q in root.iterdir()
            if q.is_dir() and q.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_4g_sweeps1to1000"
    out.mkdir()

    def log(msg: str) -> None:
        print(msg, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    t0 = time.perf_counter()
    summary = {"sweeps": list(SWEEPS), "clock_model": "SA 1 sweep = N clocks", "graphs": {}}
    for name, runs in RUNS.items():
        r = run_graph(name, runs, log)
        np.savez_compressed(out / f"{name}.npz", **r.pop("arrays"))
        summary["graphs"][name] = r
    summary["seconds"] = round(time.perf_counter() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"saved: {out} ({summary['seconds']}s)")


if __name__ == "__main__":
    main()
