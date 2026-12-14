#!/bin/bash
# Convergence curves, t-SNE, scalability (run the last one alone on the machine).
set -e
cd "$(dirname "$0")/.."
R=${1:-results}
python scripts/convergence.py --data MSRCv1 Handwritten Cora Caltech101-7 --out $R/convergence.json
python scripts/tsne.py --data Handwritten MSRCv1 BBCSport --out $R/tsne.npz
python scripts/scalability.py --out $R/scalability.json
