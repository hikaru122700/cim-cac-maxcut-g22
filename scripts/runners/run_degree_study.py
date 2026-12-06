"""run_degree_study.py — 検証12(次数の調査)を、8 問題と同じ手順で自作グラフに回す。

前提:scripts/utils/make_degree_graphs.py で input/degree/study.json ができていること。
手順(グラフごと。8 問題のときの run_new4.sh・run_round3.sh と同じ):
  1. CIM のパラメータを 1500 周で調整(tune_anytime_params、300 試行、warm start)
  2. valley_other_graphs(参照解 960 本、CIM 256 本×100 回、1500 周)
  3. neighborhood_radius(近傍の大きさ)
  4. good_solution_spread(良い解 960 本)
  5. cim_preosc_modes(発振前の CIM と J の固有ベクトル、b10)
最後に cim_near_good で近傍に入る割合をまとめる。各段の出力先は study.json に書き足す。

  python scripts/runners/run_degree_study.py [GRAPH ...] [--params FILE] [--batch N]
  --params: 調整済みの params.json を使い、調整を飛ばす(途中から回し直すとき)
  --batch : valley_other_graphs で 1 回に回す SA の本数(メモリが足りないとき下げる)
  cim_near_good は、preosc_run まで終わったすべてのグラフでまとめる。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "input" / "degree" / "study.json"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load() -> dict:
    return json.loads(STUDY.read_text(encoding="utf-8"))


def save_key(graph: str, **kv) -> None:
    s = load()
    s[graph].update(kv)
    STUDY.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def run(args: list[str], env: dict | None = None) -> None:
    e = {**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})}
    log("RUN " + " ".join(args))
    subprocess.run([PY, "-u", *args], cwd=ROOT, env=e, check=True)


def newest(kind: str, pattern: str) -> str:
    hits = sorted((p for p in (ROOT / "results").glob(f"*/{kind}/{pattern}") if p.is_dir()),
                  key=lambda p: p.stat().st_mtime)
    if not hits:
        raise FileNotFoundError(f"{kind}/{pattern}")
    return hits[-1].relative_to(ROOT).as_posix()


def tune_dir() -> Path:
    root = ROOT / "results" / date.today().isoformat() / "cim_tune"
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_rounds1500_degree"
    out.mkdir()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("graphs", nargs="*")
    ap.add_argument("--params", default="")
    ap.add_argument("--batch", type=int, default=400)
    a = ap.parse_args()
    study = load()
    graphs = a.graphs or list(study)
    bad = [g for g in graphs if g not in study]
    if bad:
        raise SystemExit(f"unknown graphs: {bad}")
    if a.params:
        pfile = (ROOT / a.params).resolve()
        if not pfile.is_file():
            raise SystemExit(f"params not found: {pfile}")
    else:
        pfile = tune_dir() / "params.json"
    for g in ([] if a.params else graphs):
        run(["scripts/tuning/tune_anytime_params.py", "--dataset", g, "--algo", "CIM", "--trials", "300",
             "--budget", "1500", "--warm-start", "--out", str(pfile)])
    env = {"CIM_PARAMS_FILE": str(pfile)}
    for g in graphs:
        t0 = time.perf_counter()
        t = load()[g]["t_start"]
        run(["-m", "scripts.benchmarks.valley_other_graphs", "--graph", g, "--pools", "100", "--ref-runs", "960",
             "--runs-per-d", "1600", "--batch", str(a.batch), "--t-start", str(t), "--cim-rounds", "1500"], env)
        vrun = newest("valley_other_graphs", f"v*_{g}_P100_*")
        best = int(json.loads((ROOT / vrun / "summary.json").read_text(encoding="utf-8"))["results"]["ref"]["best_cut"])
        # 参照解(最良解)は valley の 960 本で決まる。以降の「BKS とのずれ」の基準もそれにそろえる
        save_key(g, valley_run=vrun, cim_params_file=pfile.relative_to(ROOT).as_posix(), valley_best_cut=best,
                 bks=max(best, int(load()[g]["bks"])))
        run(["-m", "scripts.benchmarks.neighborhood_radius", "--reuse", vrun, "--runs", "1600"], env)
        nrun = newest("neighborhood_radius", f"v*_{g}_runs1600")
        radius = json.loads((ROOT / nrun / "summary.json").read_text(encoding="utf-8"))["radius"]
        save_key(g, radius_run=nrun, radius=radius)
        run(["-m", "scripts.benchmarks.good_solution_spread", "--graph", g, "--runs", "960", "--batch", "48",
             "--ref-run", vrun], env)
        save_key(g, good_run=newest("good_solution_spread", f"v*_{g}_R960"))
        run(["scripts/benchmarks/cim_preosc_modes.py", "--graph", g, "--runs", "64"], env)
        save_key(g, preosc_run=newest("cim_preosc_modes", f"v*_{g}_runs64_*"))
        log(f"{g} done ({time.perf_counter() - t0:.0f}s)")
    done = [g for g, info in load().items() if "preosc_run" in info]
    run(["scripts/benchmarks/cim_near_good.py", *done], env)
    near = newest("cim_near_good", "v*_R1500")
    for g in done:
        save_key(g, near_run=near)
    log("DEGREE STUDY DONE")


if __name__ == "__main__":
    main()
