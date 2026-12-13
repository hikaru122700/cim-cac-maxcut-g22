"""ref_sa_extend.py — 最良解（SA 960 本の最良値の解）が本当に最良かを、SA を 10 倍回して確かめる（2026-12-13）。

12/14 の資料で「最良解は SA 960 回で見つかった、カット値が最大の解」としたことへの確認。
960 本で最良値に届いたのが 2 本だけだったグラフ（E2000s2・s3・s13、G25）で、同じ設定の SA を
新しい初期解・seed で 9600 本回し、(1) 最良値が上がるか、(2) 同じ値の別の解が見つかるかを見る。
SA の設定は valley_other_graphs の参照解と同じ（42104 スイープ、開始温度は study.json、終了温度 0.001）。

  python scripts/benchmarks/ref_sa_extend.py --old-dir tmp/tsunoo_ens/results/2026-12-12/ensemble_slim [--runs 9600] GRAPH ...
出力：results/<今日>/ref_sa_extend/vN_runs<runs>_<グラフ数>g/<グラフ>.npz と summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks import valley_other_graphs as vog  # noqa: E402
from scripts.benchmarks.algo_registry import load_context  # noqa: E402
from scripts.benchmarks.bks_set_distance import canonical, dist_matrix  # noqa: E402

EXPERIMENT_KIND = "ref_sa_extend"
INIT_SEED = 20261213          # 追加分の初期解（960 本の初期解とは別の乱数）
SEED_START = 960              # SA の seed は参照解の 960 本の続きの番号（問題ごとに 100k 離れているので重ならない）


def out_dir(runs: int, n_graphs: int) -> Path:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name[1:].split("_", 1)[0].isdigit()]
    d = root / f"v{max(nums, default=0) + 1}_runs{runs}_{n_graphs}g"
    d.mkdir()
    return d


def one(g: str, old_npz: Path, runs: int, batch: int, out: Path) -> dict:
    old = np.load(old_npz)
    old_cut, old_refs = old["ref_final_cut"], old["refs"]
    ctx = load_context(g)
    if ctx.score(old_refs).max() != old_cut.max():
        raise RuntimeError(f"{g}: old refs do not rescore to the old best cut")
    t0 = time.perf_counter()
    init = np.random.default_rng(INIT_SEED + vog.GRAPH_OFFSET[g]).choice(np.array([-1, 1], np.int8), (runs, ctx.n))
    cuts, signs = [], []
    for s in range(0, runs, batch):
        c, x = vog.run_sa(ctx, init[s:s + batch], vog.seeds_for(ctx, "ref", len(init[s:s + batch]), SEED_START + s),
                          vog.REF_SWEEPS, vog.REF_T_START[g])
        cuts.append(c)
        signs.append(x)
        print(f"  {g}: {s + len(c)}/{runs} runs, best so far {max(cc.max() for cc in cuts):.0f} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
    cut, signs = np.concatenate(cuts), np.concatenate(signs)
    old_best, new_best = float(old_cut.max()), float(cut.max())
    best = max(old_best, new_best)
    pool = [canonical(signs[cut == best])] + ([old_refs] if old_best == best else [])
    refs = np.unique(np.concatenate(pool), axis=0)
    old_set = {r.tobytes() for r in old_refs} if old_best == best else set()
    new_only = np.array([r for r in refs if r.tobytes() not in old_set], dtype=np.int8).reshape(-1, ctx.n)
    res = {"graph": g, "old_runs": int(len(old_cut)), "old_best": old_best, "old_hits": int((old_cut == old_best).sum()),
           "old_distinct": int(len(old_refs)), "new_runs": runs, "new_best": new_best,
           "new_hits_at_best": int((cut == best).sum()), "new_hits_at_old_best": int((cut == old_best).sum()),
           "best": best, "improved": bool(new_best > old_best), "distinct_all": int(len(refs)),
           "distinct_new_only": int(len(new_only)), "seconds": round(time.perf_counter() - t0, 1)}
    if len(new_only) and old_best == best:
        res["new_to_old_min_d"] = float(dist_matrix(new_only, old_refs).min(axis=1).min())
        res["new_to_old_max_of_min_d"] = float(dist_matrix(new_only, old_refs).min(axis=1).max())
    np.savez_compressed(out / f"{g}.npz", new_final_cut=cut, refs_all=refs, refs_old=old_refs)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("graphs", nargs="+")
    ap.add_argument("--old-dir", required=True, help="前の参照解（ref_final_cut・refs）の npz があるフォルダ")
    ap.add_argument("--runs", type=int, default=9600)
    ap.add_argument("--batch", type=int, default=400)
    a = ap.parse_args()
    if not 1 <= a.runs <= 100_000 or not 1 <= a.batch <= a.runs:
        ap.error("runs must be in [1, 100000] and batch in [1, runs]")
    unknown = [g for g in a.graphs if g not in vog.GRAPH_OFFSET]
    if unknown:
        ap.error(f"unknown graphs: {unknown}")
    olds = {g: Path(a.old_dir) / f"{g}.npz" for g in a.graphs}
    missing = [str(p) for p in olds.values() if not p.is_file()]
    if missing:
        ap.error(f"not found: {missing}")
    out = out_dir(a.runs, len(a.graphs))
    print(out, flush=True)
    rows = [one(g, olds[g], a.runs, a.batch, out) for g in a.graphs]
    (out / "summary.json").write_text(json.dumps({"runs": a.runs, "sweeps": vog.REF_SWEEPS, "rows": rows},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
