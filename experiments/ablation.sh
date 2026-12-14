#!/bin/bash
# Ablation study on all datasets (Table 4).  Usage: DUET_DATA=... bash experiments/ablation.sh <results_root>
set -e
cd "$(dirname "$0")/.."
R=${1:-results}
ALL=$(cat experiments/datasets.txt)
python scripts/run_duet.py --data $ALL --weighting uniform   --out $R/ablation/uniform_weights
python scripts/run_duet.py --data $ALL --teachers self       --out $R/ablation/self_teacher_only
python scripts/run_duet.py --data $ALL --teachers cross      --out $R/ablation/cross_teacher_only
python scripts/run_duet.py --data $ALL --no-prior            --out $R/ablation/no_prior
python scripts/run_duet.py --data $ALL --no-smoothing        --out $R/ablation/no_smoothing
python scripts/run_duet.py --data $ALL --no-binary-raw --graph-hops 1 --out $R/ablation/no_binary_raw_1hop
