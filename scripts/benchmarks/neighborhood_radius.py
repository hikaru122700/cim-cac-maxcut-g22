"""neighborhood_radius.py — 最良解の近傍の半径を問題ごとに決め、CIM の解が近傍に入る割合を数え直す。

G22 の近傍(d < 0.3)は「最良解を d だけ崩して SA に入れると、SA の最終解が最良解の近くに戻る範囲」として決めた
(results/2026-11-12/start_distance_causal)。他の問題でも同じ半径とは限らないので、問題ごとに測る。

半径の決め方(2026-12-01 ユーザーと決定):
  最良解を d だけ崩した開始解から SA を回し、SA の最終解と最良解との距離の中央値を測る。
  d = 0.05 から始めたときの中央値の 1.1 倍以内に収まる最大の d を、その問題の近傍の半径とする
  (d = 0.05 からその d まで、すべての刻みで収まっていること)。

SA の設定・参照解・CIM の解は valley_other_graphs の run(--reuse)と同じものを使う。

  python -m scripts.benchmarks.neighborhood_radius --reuse results/2026-11-30/valley_other_graphs/v7_G55_... --runs 1600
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.benchmarks.valley_other_graphs as vog  # noqa: E402
from scripts.benchmarks.algo_registry import load_context  # noqa: E402

EXPERIMENT_KIND = "neighborhood_radius"
BASE_D = 0.05
RATIO = 1.1
FINE_GRID = (BASE_D,) + tuple(round(0.10 + 0.025 * i, 3) for i in range(13))   # 0.05, 0.10〜0.40


def make_out_dir(graph: str, runs: int, tag: str) -> Path:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    v = 1 + max([int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
                 if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()] or [0])
    desc = f"{graph}_runs{runs}" + (f"_{tag}" if tag else "")
    out = root / f"v{v}_{desc}"
    out.mkdir(parents=True)
    return out


def radius_from(b2: dict) -> tuple[float, float]:
    """d = 0.05 の最終距離の中央値の RATIO 倍以内が続く最大の d。b2 のキーは f"{d:.3f}"。"""
    limit = RATIO * b2[f"{BASE_D:.3f}"]["final_d"]["median"]
    radius = BASE_D
    for d in FINE_GRID:
        if b2[f"{d:.3f}"]["final_d"]["median"] > limit:
            break
        radius = d
    return radius, limit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", required=True, help="valley_other_graphs の run フォルダ(参照解・CIM の解・SA の温度)")
    ap.add_argument("--runs", type=int, default=1600)
    ap.add_argument("--batch", type=int, default=400)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    run = Path(args.reuse)
    if not (run / "raw.npz").is_file() or not (run / "summary.json").is_file():
        ap.error(f"raw.npz / summary.json not found in {run}")
    if args.runs < 10 or args.batch < 1:
        ap.error("runs >= 10, batch >= 1")
    if args.tag and not args.tag.replace("_", "").isalnum():
        ap.error("tag must be alphanumeric/underscore")

    meta = json.loads((run / "summary.json").read_text(encoding="utf-8"))["meta"]
    ctx = load_context(meta["graph"])
    z = np.load(run / "raw.npz")
    refs, d_cim = z["refs"], z["d_cim_start"]
    vog.T_START = float(meta["t_start"])
    vog.D_GRID = FINE_GRID
    out = make_out_dir(ctx.name, args.runs, args.tag)

    def log(msg: str) -> None:
        print(msg, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"{ctx.name}: n={ctx.n}, refs {len(refs)}, SA T0={vog.T_START} sweeps={vog.SWEEPS}, from {run}")
    t0 = time.perf_counter()
    b2_raw, arrays = vog.part_b2(ctx, refs, args.runs, args.batch, log)
    b2 = {f"{d:.3f}": v for d, v in zip(FINE_GRID, b2_raw.values())}   # part_b2 のキーは 2 桁なので付け直す
    radius, limit = radius_from(b2)
    share = float((d_cim < radius).mean())
    log(f"radius {radius:.3f} (final d median <= {limit:.3f}); CIM top{len(d_cim)}: d < radius {share:.1%}, "
        f"d < 0.3 {(d_cim < 0.3).mean():.1%}")
    summary = {"meta": {"graph": ctx.name, "n": ctx.n, "runs": args.runs, "grid": list(FINE_GRID), "base_d": BASE_D,
                        "ratio": RATIO, "sa_t_start": vog.T_START, "sa_sweeps": vog.SWEEPS, "reuse": str(run),
                        "cim_rounds": meta.get("cim_rounds"), "elapsed_s": round(time.perf_counter() - t0, 1)},
               "b2": b2, "radius": radius, "final_d_limit": limit,
               "cim": {"n": int(len(d_cim)), "share_in_radius": share, "share_d_lt_0.3": float((d_cim < 0.3).mean()),
                       "d_median": float(np.median(d_cim))}}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(out / "raw.npz", **arrays)
    log(f"saved: {out}")


if __name__ == "__main__":
    main()
