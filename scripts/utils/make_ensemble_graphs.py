"""make_ensemble_graphs.py — G22 と同じ作り方のグラフを並べ、G22 だけ CIM の解が近傍に入るのは何のためかを調べる。

12/11 の質問「辺のつながり方のどこが効いているのか」への検証。
G22〜G26（G-set）はどれも 2000 頂点・19990 辺・重み 1 の一様ランダムグラフで、乱数の種だけが違う。
そこで同じ G(n = 2000, m = 19990)・重み 1 のグラフを K 個作り、G24〜G26 と合わせて study.json に書き足す。
最良のカット値（bks）は、あとで valley_other_graphs の参照解（長い SA 960 本）の最良値で置き換える。

  python scripts/utils/make_ensemble_graphs.py [--k 15]
  python scripts/utils/make_ensemble_graphs.py --start 16 --k 20 --no-gset   # 12/15:予測用の新しい 20 個(E2000s16〜s35)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.utils.make_degree_graphs import OUT, STUDY, random_graph, write_graph  # noqa: E402

N, M = 2000, 19990
SEED = 20261211
GSET = ("G24", "G25", "G26")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--start", type=int, default=1, help="最初の番号(種は SEED + 番号)")
    ap.add_argument("--no-gset", action="store_true", help="G24〜G26 を足さない")
    a = ap.parse_args()
    k, start = a.k, a.start
    if not 1 <= k <= 100 or start < 1:
        raise SystemExit("--k must be in [1, 100], --start >= 1")
    gset = () if a.no_gset else GSET
    study = json.loads(STUDY.read_text(encoding="utf-8"))
    names = [f"E{N}s{i}" for i in range(start, start + k)]
    clash = [nm for nm in (*names, *gset) if nm in study]
    if clash:
        raise SystemExit(f"study.json に既にある（上書きしない）: {clash}")
    for i, name in enumerate(names, start=start):
        path = OUT / f"{name}.txt"
        if path.exists():
            raise SystemExit(f"{path} は既にある（上書きしない）")
        e = random_graph(N, M, np.random.default_rng(SEED + i))
        write_graph(path, N, e, np.ones(len(e)))
        study[name] = {"kind": "random, G22 ensemble", "avg_degree": 2 * M / N, "weighted": False,
                       "path": f"input/degree/{name}.txt", "n": N, "edges": M, "seed": SEED + i,
                       "t_start": 2.0, "bks": 1, "bks_source": "placeholder; replaced by valley best"}
    for g in gset:
        path = ROOT / "input" / f"{g}.txt"
        if not path.is_file():
            raise SystemExit(f"{path} がない（Stanford の G-set から取得する）")
        study[g] = {"kind": "G-set, G22 ensemble", "avg_degree": 2 * M / N, "weighted": False,
                    "path": f"input/{g}.txt", "n": N, "edges": M, "t_start": 2.0, "bks": 1,
                    "bks_source": "placeholder; replaced by valley best"}
    STUDY.write_text(json.dumps(study, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"added {names + list(gset)}")


if __name__ == "__main__":
    main()
