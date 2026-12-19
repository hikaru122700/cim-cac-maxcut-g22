#!/bin/bash
# 卒論 7 章：CIM 1 周 = 100 クロックで、同じクロック数の SA を回し直す(12/19)
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
for g in G22 G55 G70; do $PY scripts/benchmarks/equal_clock_sa.py --graph $g --runs 128 --cim-clocks-per-round 100; done
$PY scripts/benchmarks/equal_clock_sa.py --graph K2000 --runs 32 --batch 32 --cim-clocks-per-round 100
for g in G22 G55 G70; do $PY scripts/benchmarks/equal_clock_select.py --graph $g --pools 30 --cim-clocks-per-round 100; done
$PY scripts/benchmarks/equal_clock_select.py --graph K2000 --pools 6 --cim-clocks-per-round 100
echo ALL_DONE
