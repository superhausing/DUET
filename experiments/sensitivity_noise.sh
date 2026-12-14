#!/bin/bash
# Parameter sensitivity (16 datasets) and noise-view robustness (6 datasets) for DUET; 3 jobs in parallel.
# Usage: DUET_DATA=/path/to/data bash experiments/sensitivity_noise.sh <results_root>
set -e
cd "$(dirname "$0")/.."
R=${1:-results}
S16="3Sources BBC BBCSport BDGP COIL20 Caltech101-7 CiteSeer Cora Handwritten MSRCv1 NGs ORL Twitter-olympics VOC2007 Wikipedia Yale"
S6="BBCSport COIL20 Handwritten MSRCv1 NGs Wikipedia"
{
for t in 0.03 0.3 1.0; do echo "python scripts/run_duet.py --data $S16 --tau $t --out $R/sensitivity/tau_$t"; done
for l in 0.1 10; do echo "python scripts/run_duet.py --data $S16 --lam $l --out $R/sensitivity/lam_$l"; done
for s in 5 20; do echo "python scripts/run_duet.py --data $S16 --s-nn $s --out $R/sensitivity/snn_$s"; done
echo "python scripts/run_duet.py --data $S16 --budgets 1 --out $R/sensitivity/budgets_1"
echo "python scripts/run_duet.py --data $S16 --budgets 1 2 5 10 --out $R/sensitivity/budgets_1-2-5-10"
for r in 1 2; do echo "python scripts/run_duet.py --data $S6 --noise-views $r --out $R/noise/noise_$r"; done
} | xargs -P 3 -I CMD bash -c "CMD > /dev/null 2>&1"
echo "sensitivity and noise done"
