"""ref_sa_extend_effect.py — SA を 10 倍回して増えた最良解で、CIM の解の d と上位 3 本の割合を測り直す（2026-12-13）。

ref_sa_extend の出力（refs_all）と、CIM の解（valley_other_graphs の raw.npz の cim_top）から、
  - CIM の解の d（cim_top 800 本それぞれの、一番近い最良解との d の中央値。ensemble_features と同じ式）
  - 最良解の、J の固有ベクトル上位 k 本の成分の割合（k = 1・3・10・30）
を前の最良解（960 本）と今回の最良解（960 + 追加分）の両方で計算する。前の最良解での値が
ensemble_features の summary.json と一致することを確かめてから、20 グラフの順位相関を出し直す。

  python scripts/benchmarks/ref_sa_extend_effect.py --extend <ref_sa_extend の vN> --raw-dir <グラフ>/raw.npz の親
      --summary <ensemble_features の summary.json>
出力：results/<今日>/ref_sa_extend_effect/vN_<extend の名前>/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.algo_registry import load_context  # noqa: E402
from scripts.benchmarks.ensemble_features import PROJ_K, dist_to_refs, graph_features  # noqa: E402

EXPERIMENT_KIND = "ref_sa_extend_effect"
TOL = 1e-9


def out_dir(tag: str) -> Path:
    root = ROOT / "results" / date.today().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name[1:].split("_", 1)[0].isdigit()]
    d = root / f"v{max(nums, default=0) + 1}_{tag}"
    d.mkdir()
    return d


def measures(cim_top: np.ndarray, refs: np.ndarray, vecs: np.ndarray) -> dict:
    n = refs.shape[1]
    best = refs.astype(np.float64)
    d = dist_to_refs(cim_top, refs)
    out = {"cim_d_median": float(np.median(d)), "n_refs": int(len(refs))}
    out.update({f"proj_top{k}": float(np.mean(np.sum((best @ vecs[:, :k]) ** 2, axis=1) / n)) for k in PROJ_K})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extend", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--summary", required=True)
    a = ap.parse_args()
    ext = Path(a.extend)
    ext_rows = {r["graph"]: r for r in json.loads((ext / "summary.json").read_text(encoding="utf-8"))["rows"]}
    rows = json.loads(Path(a.summary).read_text(encoding="utf-8"))["rows"]
    by_graph = {r["graph"]: r for r in rows}
    result = []
    for g, er in ext_rows.items():
        z = np.load(ext / f"{g}.npz")
        raw = np.load(Path(a.raw_dir) / g / "raw.npz")
        ctx = load_context(g)
        vecs = graph_features(ctx)["vecs"]
        old = measures(raw["cim_top"], z["refs_old"], vecs)
        new = measures(raw["cim_top"], z["refs_all"], vecs)
        ref = by_graph[g]
        for k in ("cim_d_median", "proj_top3"):
            if abs(old[k] - ref[k]) > 1e-6:
                raise RuntimeError(f"{g}: {k} with old refs {old[k]} differs from summary {ref[k]}")
        result.append({"graph": g, "best_old": er["old_best"], "best_new": er["best"], "improved": er["improved"],
                       "old": old, "new": new})
        print(f"{g:9s} best {er['old_best']:.0f}->{er['best']:.0f} refs {old['n_refs']}->{new['n_refs']} "
              f"d {old['cim_d_median']:.4f}->{new['cim_d_median']:.4f} "
              f"top3 {old['proj_top3']:.4f}->{new['proj_top3']:.4f}", flush=True)
    upd = {r["graph"]: r["new"] for r in result}
    rho = {}
    for key in [f"proj_top{k}" for k in PROJ_K]:
        x_old = [r[key] for r in rows]
        y_old = [r["cim_d_median"] for r in rows]
        x_new = [upd.get(r["graph"], {}).get(key, r[key]) for r in rows]
        y_new = [upd.get(r["graph"], {}).get("cim_d_median", r["cim_d_median"]) for r in rows]
        r0, p0 = spearmanr(x_old, y_old)
        r1, p1 = spearmanr(x_new, y_new)
        rho[key] = {"old": [float(r0), float(p0)], "new": [float(r1), float(p1)]}
        print(f"{key}: rho {r0:+.3f} (p {p0:.1e}) -> {r1:+.3f} (p {p1:.1e})", flush=True)
    out = out_dir(ext.name)
    (out / "summary.json").write_text(json.dumps({"extend": str(ext), "summary": a.summary, "graphs": result,
                                                  "spearman_vs_cim_d_median": rho}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
