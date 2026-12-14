"""predict_d_new_graphs.py — 最良解の J の固有ベクトル上位 3 本の割合から、新しいグラフの CIM の d を予測する(12/21 の予定)。

12/12 の 20 グラフ(ensemble_features v1)で、上位 3 本の割合 P3 と CIM の d の中央値に ρ = −0.74 の相関があった。
これが、結果を見て選んだものでないかを、新しく作ったグラフ 20 個(E2000s16〜s35、乱数の種だけ違う)で確かめる。

手順は 2 段:
  prereg:新しいグラフを回す前に、予測の式と判定の基準を書いて保存する(k = 3 に固定)。
          予測の式は 12/12 の 20 グラフで当てはめた直線 d̂ = a + b・P3。
  eval  :新しいグラフの run(valley_other_graphs)から P3 と d を測り、prereg の基準で判定する。
          あわせて、大きさの違う G55・G70・K2000(1/11 の予定)で、同じ直線から d がどれだけ外れるかを見る。

P3 と d の測り方は ensemble_features.one と同じ(最良解ごとの ||P_3 s||² / N の平均、CIM の解の d_cim_start の中央値)。
eval の最初に G22 を測り直し、ensemble_features v1 の値と一致することを確かめる。

  python scripts/benchmarks/predict_d_new_graphs.py prereg
  python scripts/benchmarks/predict_d_new_graphs.py eval <prereg.json>
出力:results/<今日>/predict_d_new_graphs/v{N}_prereg_k3/prereg.json、v{N}_eval_<個数>graphs/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.algo_registry import load_context  # noqa: E402

EXPERIMENT_KIND = "predict_d_new_graphs"
R = ROOT / "results"
TRAIN = R / "2026-12-12" / "ensemble_features" / "v1_20graphs" / "summary.json"
STUDY = ROOT / "input" / "degree" / "study.json"
NEW_GRAPHS = tuple(f"E2000s{i}" for i in range(16, 36))
K = 3
K_EXPLORE = 4                                    # 12/12 に結果を見てから選んだ k。判定には使わない
ALPHA = 0.05
SIZE_RUNS = {                                    # 大きさの違う問題(1500 周の run)。CIM のパラメータは問題ごとに調整したもの
    "G55": "2026-11-30/valley_other_graphs/v7_G55_P100_ref960_B1600_T0p5_R1500",
    "G70": "2026-11-30/valley_other_graphs/v8_G70_P100_ref960_B1600_T0p5_R1500",
    "K2000": "2026-11-30/valley_other_graphs/v9_K2000_P6_ref96_B400_T10_R1500",
}
CHECK_GRAPH = "G22"
TOL = 1e-6


def out_dir(desc: str) -> Path:
    root = R / datetime.now().date().isoformat() / EXPERIMENT_KIND
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split("_", 1)[0][1:]) for p in root.iterdir()
            if p.is_dir() and p.name.split("_", 1)[0][1:].isdigit()]
    out = root / f"v{max(nums, default=0) + 1}_{desc}"
    out.mkdir()
    return out


def top_vecs(g: str, k: int) -> np.ndarray:
    ctx = load_context(g)
    e = np.asarray(ctx.edges)
    w = np.asarray(ctx.weights, dtype=np.float64) if getattr(ctx, "weights", None) is not None else np.ones(len(e))
    a = csr_matrix((w, (e[:, 0], e[:, 1])), shape=(ctx.n, ctx.n))
    a = a + a.T
    vals, vecs = eigsh(-a, k=max(k, 6), which="LA")
    return vecs[:, np.argsort(-vals)][:, :k]


def measure(g: str, arrays: Path, ks: tuple[int, ...]) -> dict:
    """ensemble_features.one と同じ P_k と d の中央値。"""
    z = np.load(arrays)
    refs = z["refs"].astype(np.float64)
    n = refs.shape[1]
    vecs = top_vecs(g, max(ks))
    share = {f"p{k}": float(np.mean(np.sum((refs @ vecs[:, :k]) ** 2, axis=1) / n)) for k in ks}
    return {"graph": g, "n": int(n), "arrays": str(arrays), "n_refs": int(len(refs)),
            "cim_d_median": float(np.median(z["d_cim_start"])), "n_cim": int(len(z["d_cim_start"])), **share}


def fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def prereg(_: argparse.Namespace) -> None:
    rows = json.loads(TRAIN.read_text(encoding="utf-8"))["rows"]
    x = np.array([r[f"proj_top{K}"] for r in rows])
    y = np.array([r["cim_d_median"] for r in rows])
    a, b = fit_line(x, y)
    resid = y - (a + b * x)
    rule = {
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "train": str(TRAIN.relative_to(ROOT)), "train_graphs": [r["graph"] for r in rows],
        "new_graphs": list(NEW_GRAPHS), "k": K,
        "predictor": "P3 = 最良解(SA 960 本の最良値の解、複数なら平均)の、-A の固有値の大きい上位 3 本への ||P s||^2 / N",
        "target": "CIM 1500 周の解(上位 16 本 × 50 プール)の、最良解からの d の中央値",
        "line": {"a": a, "b": b, "train_mae": float(np.mean(np.abs(resid))), "train_max_abs_resid": float(np.max(np.abs(resid)))},
        "baseline": {"train_mean_d": float(y.mean())},
        "criteria": {
            "primary": f"新しい 20 グラフで Spearman ρ(P3, d) < 0、片側 p < {ALPHA}",
            "secondary": "予測 d̂ = a + b・P3 の平均絶対誤差が、train の d の平均で当てた場合の平均絶対誤差より小さい",
            "explore_only": f"k = {K_EXPLORE} の値も出すが、判定には使わない",
        },
        "size_check": {"graphs": list(SIZE_RUNS), "note": "d は 11/30 に測り済み(予測ではない)。同じ直線から外れる量を、train の最大残差と比べる"},
    }
    out = out_dir(f"prereg_k{K}")
    (out / "prereg.json").write_text(json.dumps(rule, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rule["line"], ensure_ascii=False))
    print(out)


def check_source(train_rows: list[dict]) -> None:
    row = next(r for r in train_rows if r["graph"] == CHECK_GRAPH)
    m = measure(CHECK_GRAPH, Path(row["arrays"]), (K,))
    if abs(m[f"p{K}"] - row[f"proj_top{K}"]) > TOL or abs(m["cim_d_median"] - row["cim_d_median"]) > TOL:
        raise RuntimeError(f"{CHECK_GRAPH}: measure() differs from ensemble_features v1 ({m} vs {row})")


def evaluate(a: argparse.Namespace) -> None:
    rule = json.loads(Path(a.prereg).read_text(encoding="utf-8"))
    train_rows = json.loads((ROOT / rule["train"]).read_text(encoding="utf-8"))["rows"]
    check_source(train_rows)
    study = json.loads(STUDY.read_text(encoding="utf-8"))
    la, lb = rule["line"]["a"], rule["line"]["b"]
    rows, missing = [], []
    for g in rule["new_graphs"]:
        v = study.get(g, {}).get("valley_run")
        if v is None or not (ROOT / v / "raw.npz").is_file():
            missing.append(g)
            continue
        r = measure(g, ROOT / v / "raw.npz", (K, K_EXPLORE))
        rows.append({**r, "d_pred": la + lb * r[f"p{K}"]})
        print(f"{g:9s} P3 {r['p3']:.3f} d {r['cim_d_median']:.3f} pred {rows[-1]['d_pred']:.3f}", flush=True)
    if missing and not a.allow_missing:
        raise SystemExit(f"runs missing: {missing}")
    p3 = np.array([r[f"p{K}"] for r in rows])
    d = np.array([r["cim_d_median"] for r in rows])
    pred = np.array([r["d_pred"] for r in rows])
    rho, p_two = spearmanr(p3, d)
    p_one = p_two / 2 if rho < 0 else 1 - p_two / 2
    rho4, p4 = spearmanr([r[f"p{K_EXPLORE}"] for r in rows], d)
    mae = float(np.mean(np.abs(pred - d)))
    mae_base = float(np.mean(np.abs(rule["baseline"]["train_mean_d"] - d)))
    result = {"n": len(rows), "missing": missing,
              "primary": {"rho": float(rho), "p_one_sided": float(p_one), "pass": bool(rho < 0 and p_one < ALPHA)},
              "secondary": {"mae_line": mae, "mae_mean": mae_base, "pass": bool(mae < mae_base)},
              "explore_k4": {"rho": float(rho4), "p_two_sided": float(p4)}}
    size = []
    for g, run in SIZE_RUNS.items():
        n = load_context(g).n
        k_scaled = int(round(K * n / 2000))
        r = measure(g, R / run / "raw.npz", tuple(sorted({K, k_scaled})))
        r["k_scaled"] = k_scaled
        r["d_pred"] = la + lb * r[f"p{K}"]
        r["resid"] = r["cim_d_median"] - r["d_pred"]
        r["within_train_max_resid"] = bool(abs(r["resid"]) <= rule["line"]["train_max_abs_resid"])
        size.append(r)
        print(f"{g:9s} N {n} P3 {r['p3']:.3f} P{k_scaled} {r[f'p{k_scaled}']:.3f} d {r['cim_d_median']:.3f} "
              f"pred {r['d_pred']:.3f}", flush=True)
    out = out_dir(f"eval_{len(rows)}graphs")
    (out / "summary.json").write_text(json.dumps({"prereg": str(Path(a.prereg)), "rule": rule, "rows": rows,
                                                  "result": result, "size_check": size},
                                                 indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    print(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prereg").set_defaults(func=prereg)
    e = sub.add_parser("eval")
    e.add_argument("prereg")
    e.add_argument("--allow-missing", action="store_true", help="途中の確認用。回っていないグラフを飛ばす")
    e.set_defaults(func=evaluate)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
