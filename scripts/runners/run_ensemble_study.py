"""run_ensemble_study.py — G22 と同じ作り方のグラフで、CIM の解が近傍に入る割合を測る（12/11）。

前提:scripts/utils/make_ensemble_graphs.py で input/degree/study.json に E2000s* と G24〜G26 があること。
手順(グラフごと。途中で止まっても、study.json に記録した段は飛ばして続きから回す):
  1. valley_other_graphs(参照解 960 本、CIM 256 本 × pools 回、1500 周)。検証1・2 の部分(runs-per-d)は最小の 16 本
  2. study.json の bks を参照解の最良値にそろえる
  3. neighborhood_radius(近傍の大きさ、runs 本)
CIM のパラメータは全グラフ G22 の値(--params)。12/11 の再検証で、問題ごとに調整しても近傍に入る割合は 5 ポイント以内しか変わらなかったため。

  python scripts/runners/run_ensemble_study.py --params <params.json> [--pools 50] [--radius-runs 400] [--threads 10] [--skip-radius] [GRAPH ...]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "input" / "degree" / "study.json"
KINDS = ("random, G22 ensemble", "G-set, G22 ensemble")


def log(msg: str) -> None:
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def load() -> dict:
    return json.loads(STUDY.read_text(encoding="utf-8"))


def save_key(graph: str, **kv) -> None:
    s = load()
    s[graph] = {**s[graph], **kv}
    STUDY.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def run(args: list[str], env: dict) -> None:
    log("RUN " + " ".join(args))
    subprocess.run([sys.executable, "-u", *args], cwd=ROOT, env={**os.environ, **env}, check=True)


def newest(kind: str, pattern: str) -> str:
    hits = sorted((p for p in (ROOT / "results").glob(f"*/{kind}/{pattern}") if p.is_dir()),
                  key=lambda p: p.stat().st_mtime)
    if not hits:
        raise FileNotFoundError(f"{kind}/{pattern}")
    return hits[-1].relative_to(ROOT).as_posix()


def one_graph(g: str, a: argparse.Namespace, env: dict) -> None:
    info = load()[g]
    if "valley_run" not in info:
        run(["-m", "scripts.benchmarks.valley_other_graphs", "--graph", g, "--pools", str(a.pools),
             "--ref-runs", "960", "--runs-per-d", "16", "--batch", str(a.batch), "--t-start", "2.0",
             "--cim-rounds", "1500"], env)
        vrun = newest("valley_other_graphs", f"v*_{g}_P{a.pools}_*")
        best = int(json.loads((ROOT / vrun / "summary.json").read_text(encoding="utf-8"))["results"]["ref"]["best_cut"])
        save_key(g, valley_run=vrun, valley_best_cut=best, bks=best, bks_source="max of 960 long SA (valley_other_graphs)",
                 cim_params_file=a.params)
    if not a.skip_radius and "radius_run" not in load()[g]:
        run(["-m", "scripts.benchmarks.neighborhood_radius", "--reuse", load()[g]["valley_run"],
             "--runs", str(a.radius_runs), "--batch", str(a.batch)], env)
        nrun = newest("neighborhood_radius", f"v*_{g}_runs{a.radius_runs}")
        radius = json.loads((ROOT / nrun / "summary.json").read_text(encoding="utf-8"))["radius"]
        save_key(g, radius_run=nrun, radius=radius)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("graphs", nargs="*")
    ap.add_argument("--params", required=True)
    ap.add_argument("--pools", type=int, default=50)
    ap.add_argument("--radius-runs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=400)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--skip-radius", action="store_true", help="手順 3(近傍の大きさ)を回さない。d の予測だけなら不要")
    a = ap.parse_args()
    if not (ROOT / a.params).is_file():
        raise SystemExit(f"params not found: {a.params}")
    if min(a.pools, a.radius_runs, a.batch, a.threads) < 1:
        raise SystemExit("pools, radius-runs, batch, threads must be >= 1")
    study = load()
    graphs = a.graphs or [g for g, v in study.items() if v.get("kind") in KINDS]
    bad = [g for g in graphs if g not in study]
    if bad:
        raise SystemExit(f"unknown graphs: {bad}")
    no_params = [g for g in graphs if g not in json.loads((ROOT / a.params).read_text(encoding="utf-8"))]
    if no_params:                                     # 無いと CIM の coupling が既定の −0.03 になる(12/15 に一度起きた)
        raise SystemExit(f"graphs not in {a.params}: {no_params}")
    env = {"CIM_PARAMS_FILE": a.params, "NUMBA_NUM_THREADS": str(a.threads), "PYTHONIOENCODING": "utf-8"}
    log(f"graphs {graphs}")
    for g in graphs:
        t0 = time.perf_counter()
        one_graph(g, a, env)
        log(f"{g} done ({time.perf_counter() - t0:.0f}s)")
    log("ENSEMBLE STUDY DONE")


if __name__ == "__main__":
    main()
