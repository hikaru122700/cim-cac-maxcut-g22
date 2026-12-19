# CIM 1 周 = 100 クロックで、同じクロック数の SA と比べ直す（2026-12-19、卒論 7 章）

12/14 の指摘（CIM は 1 周 100 クロック程度の固定値）に合わせ、検証9・10 を数え直した。
前の数え方（CIM 1 周 = N クロック）は `results/2026-12-06/equal_clock_sa`・`equal_clock_select`。

```
bash tmp/run_clock100_1219.sh
python scripts/plotting/plot_equal_clock_sa.py results/2026-12-19/equal_clock_sa/v{2,3,4,5}_*
python scripts/plotting/plot_equal_clock_select.py results/2026-12-19/equal_clock_select/v{1,2,3,4}_*
python scripts/plotting/plot_ga_equal_clock.py results/2026-12-06/ga_equal_clock/v1_G22_G55_G70_K2000_pop10_k40_R1500
```

- v1_G22_..._interrupted は、セッションが切れて途中で止まった run（summary なし）。v2 で最初から回し直した。
- CIM＋SA の側は 12/6 の run と同じ種で、同じ値になった（例 G22 S = 1000：0.362%）。

## 検証9（CIM 1 本ずつ）：SA だけは (1.5×10^5 / N + S) スイープ

gap の平均 %（CIM＋SA／SA だけ）、* は Holm 補正後 p < 0.05 で良い方

| S | G22 | G55 | G70 | K2000 |
|---|---|---|---|---|
| 0 | 0.46*／1.87 | 1.22*／3.76 | 1.20*／5.23 | 1.04*／6.81 |
| 1000 | 0.36*／0.55 | 0.84*／1.05 | 1.10*／1.55 | 0.63*／1.81 |
| 3000 | 0.25*／0.31 | 0.57*／0.63 | 1.01／1.03 | 0.60*／1.21 |
| 10000 | 0.14／0.13 | 0.38／0.36 | 0.60／0.61 | 0.48*／0.63 |

SA だけが有意に良い点はない。図：`plot_equal_clock_sa/v2_slide/equal_clock.png`。

## 検証10（選別を含む）：SA だけは各 (256×1500×100 / (16N) + 5000) スイープ

| 問題 | CIM＋選別＋SA | SA だけ | p |
|---|---|---|---|
| G22 | 0.012% | 0.014% | 0.70 |
| G55 | 0.32% | 0.31% | 0.12 |
| G70 | 0.48% | 0.60% | 7e−9 |
| K2000 | 0.21% | 0.28% | 0.008 |

CIM 1 周 = N のときは 4 問題とも SA だけが良かった。100 クロックでは G70・K2000 で CIM が良く、G22・G55 は差がない。図：`plot_equal_clock_select/v1_slide/select.png`。

## 検証11（GA）：`plot_ga_equal_clock/v2_slide`（モデル C = CIM 100・TS N、D = CIM 100・TS 1）

- C：CIM 40 本分（6×10^6 クロック）は GA 1 世代より小さく、ランダムの世代数は増えない。1000 世代目は G70 の 2 条件だけ CIM が良い（p 0.0047、1.3e−4）。
- D：ランダムが 25〜175 世代多く進む。1000 世代目は同じく G70 の 2 条件だけ CIM が良い（p 0.0064、1.8e−4）。

## 注意
- CIM 1 周 = 100 クロックは、結合の和を並列の回路で計算する仮定。全結合では N²/100 程度の積和を 1 クロックで行う回路が要る。
