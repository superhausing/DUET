#!/bin/bash
# Supplementary experiments (all datasets): hard geometry selection; ensemble size (one anchor seed per budget); CVSP under both protocols;
# teacher-restart diagnostic; large-scale QMNIST-120k (build the data first with scripts/build_qmnist.py).
# Usage: DUET_DATA=... bash experiments/supplementary.sh <results_root>
set -e
cd "$(dirname "$0")/.."
R=${1:-results}
ALL=$(cat experiments/datasets.txt)
{
echo "python scripts/run_duet.py --data $ALL --weighting hard --out $R/ablation/hard_selection"
echo "python scripts/run_duet.py --data $ALL --seeds 1 --out $R/ensemble/seeds_1"
} | xargs -P 2 -I CMD bash -c "CMD > /dev/null 2>&1"
python baselines/cvsp/run_cvsp.py --data $ALL --out $R/baselines/cvsp
python scripts/teacher_restart.py --data $ALL --out $R/teacher_restart
python scripts/run_duet.py --data QMNIST-120k --out $R/large_scale/duet
python scripts/large_scale_baselines.py --data QMNIST-120k --out $R/large_scale/baselines.json
python scripts/supplementary_tables.py --raw $R --out $R
echo "supplementary done"
