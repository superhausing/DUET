#!/bin/bash
# Main results: DUET (label-free single configuration) on all datasets, plus the two extra configurations of the
# 3-configuration grid used for the label-tuned convention.  Usage: DUET_DATA=... bash experiments/main.sh <results_root>
set -e
cd "$(dirname "$0")/.."
R=${1:-results}
ALL=$(cat experiments/datasets.txt)
python scripts/run_duet.py --data $ALL --out $R/main
python scripts/run_duet.py --data $ALL --geometries ru --out $R/grid/ru
python scripts/run_duet.py --data $ALL --geometries zs zu --out $R/grid/zs-zu
