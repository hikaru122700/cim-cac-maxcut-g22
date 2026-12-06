"""fair_random_start.py — ランダムな解から始める SA を、ランダムな解に合った開始温度で回し直す。

valley_other_graphs(2026-11-30 v6〜v9)は、ランダムな解から始める SA も CIM の解から始める SA と同じ T0
(G22 2.0、G55・G70 0.5、K2000 10)で回していた。ランダムな解に合う T0 は REF_T_START
(11/16 の下調べで、ランダムな解から 5000 スイープで一番良かった温度:G22 2.0、G55・G70 1.0、K2000 50)なので、
同じ初期解・同じスイープ数(5000)で、T0 = REF_T_START として回し直し、CIM の解から始めた SA と比べる。

  python scripts/benchmarks/fair_random_start.py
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
from scipy.stats import mannwhitneyu  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.algo_registry import load_context  # noqa: E402
from scripts.benchmarks.valley_other_graphs import REF_T_START, SWEEPS, run_batched  # noqa: E402

EXPERIMENT_KIND = "fair_random_start"
RUNS = {
    "G22": "results/2026-11-30/valley_other_graphs/v6_G22_P100_ref960_B1600_T2_R1500",
    "G55": "results/2026-11-30/valley_other_graphs/v7_G55_P100_ref960_B1600_T0p5_R1500",
    "G70": "results/2026-11-30/valley_other_graphs/v8_G70_P100_ref960_B1600_T0p5_R1500",
    "K2000": "results/2026-11-30/valley_other_graphs/v9_K2000_P6_ref96_B400_T10_R1500",
    "G1": "results/2026-12-06/valley_other_graphs/v1_G1_P100_ref960_B1600_T2_R1500",
    "G14": "results/2026-12-06/valley_other_graphs/v2_G14_P100_ref960_B1600_T0p5_R1500",
    "G15": "results/2026-12-06/valley_other_graphs/v3_G15_P100_ref960_B1600_T0p5_R1500",
    "G23": "results/2026-12-06/valley_other_graphs/v4_G23_P100_ref960_B1600_T2_R1500",
}
SEED_KEY = "sa_random"   # 元のランダム開始 SA と同じ乱数。違うのは T0 だけ
BATCH = 64


def gap(cut: np.ndarray, bks: float) -> np.ndarray:
    return (bks - np.asarray(cut, np.float64)) / bks * 100.0


def stat(g: np.ndarray) -> dict:
    return {"mean": float(g.mean()), "ci95": float(1.96 * g.std(ddof=1) / np.sqrt(len(g))), "median": float(np.median(g))}


def main() -> None:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(q.name.split("_", 1)[0][1:]) for q in root.iterdir()
            if q.is_dir() and q.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_{'_'.join(sys.argv[1:]) or '4graphs'}_S{SWEEPS}"
    out.mkdir()
    res, arrays, t0 = {}, {}, time.perf_counter()
    only = sys.argv[1:] or list(RUNS)
    for g, run in ((g, RUNS[g]) for g in only):
        ctx = load_context(g)
        z = np.load(ROOT / run / "raw.npz")
        init = np.ascontiguousarray(z["random_init"], np.int8)
        cut, _ = run_batched(ctx, init, SEED_KEY, BATCH, SWEEPS, REF_T_START[g])
        g_fair = gap(cut, ctx.bks)
        g_old = gap(z["sa_random_final_cut"], ctx.bks)
        g_cim = gap(z["sa_cim_final_cut"], ctx.bks)
        p = float(mannwhitneyu(g_cim, g_fair, alternative="two-sided").pvalue)
        res[g] = {"t0_random_fair": REF_T_START[g], "runs": int(len(init)), "cim_start": stat(g_cim),
                  "random_old_t0": stat(g_old), "random_fair_t0": stat(g_fair), "p_cim_vs_fair": p, "source": run}
        arrays[f"{g}_gap_random_fair"] = g_fair
        msg = (f"{g}: CIM start {g_cim.mean():.3f}% | random (old T0) {g_old.mean():.3f}% | random (T0 {REF_T_START[g]:g}) "
               f"{g_fair.mean():.3f}% | p {p:.2g} ({time.perf_counter() - t0:.0f}s)")
        print(msg, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as f:
            f.write(msg + "\n")
    (out / "summary.json").write_text(json.dumps({"sweeps": SWEEPS, "results": res}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    np.savez_compressed(out / "raw.npz", **arrays)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
