# DUET: Geometry-Aware Anchor Fusion for Multi-View Clustering

DUET combines multiple input geometries, neighborhood smoothing, aligned self/cross
anchor estimates and agreement-weighted fusion. One fixed configuration is used at
deployment, with no per-dataset label-based selection. The original 46-task benchmark
was available during method development; new frozen transfer tasks are reported separately.

On the historical default protocol, mean ACC/NMI/ARI are 66.08/63.03/53.31.
The revision adds identical-input competitors, weighting controls on shared embeddings,
graph-filter baselines, noise robustness, complete-pipeline seed variation and source diagnostics.
See `revision/REPORT.md`, the machine-readable tables.

The software preserves the historical model for exact reproduction. `duet.robust_prior`
also provides a tested prior utility that handles tied distances and a single anchor.

## Installation

```bash
# from the repository root
pip install -r requirements.txt        # or: pip install -e ".[experiments]"
```

A CUDA GPU is used automatically when available; the code also runs on the CPU.

## Data

A dataset is a list of views (n × d_p) plus integer labels. Put the files in a folder and point `DUET_DATA` at it.

- Accepted formats:
  - `<name>.mat`, a MATLAB file with a cell array of views (`X` / `data` / `fea`) and labels (`Y` / `gt` / `truth` /
    ...);
  - `<name>.npz`, with keys `V`, `y`, `X0` … `X{V-1}`.
- A `.mat` file is converted to `.npz` the first time it is used.
- The 46 benchmark datasets are listed in `experiments/datasets.txt`. They are the public multi-view benchmarks collected
  in, e.g., github.com/JethroJames/Awesome-Multi-View-Learning-Datasets and github.com/ChuanbinZhang/Multi-view-datasets.

```bash
export DUET_DATA=/path/to/datasets
```

## Quick start

```python
from duet import DUET, load, metrics

views, y = load("MSRCv1")                 # list of (n, d_p) arrays, labels (only for evaluation)
model = DUET()                            # defaults are used on every dataset
labels = model.fit_predict(views, k=int(y.max()) + 1)
print(metrics(y, labels))                 # (ACC, NMI, ARI)
print(model.info["weights"])              # agreement weights of the geometries
```

Command line, which writes one JSON per dataset (mean ± std over 5 k-means readouts):

```bash
python scripts/run_duet.py --data MSRCv1 Yale --out results/main
```

## Reproducing the paper

| What | Command |
|---|---|
| main results + 3-configuration grid | `bash experiments/main.sh results` |
| ablation study (Table 4) | `bash experiments/ablation.sh results` |
| sensitivity and noise-view robustness (Tables 7–8) | `bash experiments/sensitivity_noise.sh results` |
| convergence, t-SNE, scalability (Figures 6–8) | `bash experiments/extras.sh results` |
| supplementary experiments: CVSP under both protocols, hard selection, ensemble size, teacher restarts, QMNIST-120k (Tables S1–S5) | `python scripts/build_qmnist.py --raw <qmnist .gz dir> --out $DUET_DATA/QMNIST-120k.npz` then `bash experiments/supplementary.sh results` |
| all tables and figures | `python scripts/make_results.py --raw results --out results` |

Baselines: `baselines/README.md` lists the 18 competitors, their code sources, the protocols, and the calibration against
the published numbers.

## Repository layout

```
.
├── duet/                    # the method (pip-installable package)
│   ├── model.py             # DUET: pseudo-views, dual teachers, teacher graphs, agreement fusion
│   ├── ops.py               # metrics, k-means, simplex-QP (FISTA), anchor graphs, spectral embedding
│   ├── graph.py             # local prior, kNN / given-graph smoothing
│   ├── robust_prior.py      # prior utility handling tied distances and a single anchor
│   └── data.py              # .mat / .npz loading, standardisation
├── scripts/                 # run_duet.py, make_results.py, supplementary_tables.py, convergence.py, tsne.py, ...
├── experiments/             # shell scripts reproducing every experiment; datasets.txt
├── baselines/               # wrappers for the 18 competitors (README: sources, protocols); cvsp/ = CVSP-F port
├── revision/                # revision experiments: scripts/, tables/, figures/, REPORT.md
├── run_revision.py          # entry point for the revision pipeline (see below)
├── docs/                    # METHOD.md, THEORY.md, pipeline figure
├── tests/test_smoke.py      # synthetic sanity check
└── requirements.txt, pyproject.toml, LICENSE
```

## Revision experiments

`revision/` holds the scripts, summary tables (`revision/tables`), figures and the report (`revision/REPORT.md`) of the
additional experiments: identical-input competitors, graph-filter baselines, noise robustness, mechanism analyses,
transfer and efficiency. All summary tables are committed, so every reported number can be read without rerunning.

To rerun, place the datasets under `data/npz/` and the third-party baseline sources under `revision/external/`
(sources and revisions: `revision/docs/external_sources.json`), then:

```bash
python run_revision.py --help        # experiment groups: mechanisms, noise, transfer, compression, ...
python run_revision.py mechanisms    # run one group; completed outputs are reused
python run_revision.py summaries     # rebuild tables and figures from revision/raw
python run_revision.py verify        # recompute metrics from the stored predictions
```

Pinned dependency versions: `revision/requirements-lock.txt` (full environment: `revision/docs/environment-pip-freeze.txt`).
Octave baselines additionally need the `statistics` and `optim` packages. The baseline wrappers in `baselines/` locate
the workspace through the environment variable `DUET_WORKSPACE` (default: the repository root).

## Default hyper-parameters

τ = 0.1 (agreement temperature), λ = 1 (relative prior weight), s = 10 (prior neighbours), anchor budgets {1, 2, 5} × k,
and 10 anchor seeds per budget. Graph smoothing uses 2 steps with a given graph and 1 step with the kNN graph. The same
values are used on all datasets. The sensitivity analysis is in Table 7.

## Citation

```bibtex
@article{duet2026,
  title   = {DUET: Geometry-Aware Anchor Fusion for Multi-View Clustering without Per-Dataset Tuning},
  author  = {{DUET Authors}},
  journal = {Manuscript},
  year    = {2026}
}
```

## License

DUET code: MIT (see `LICENSE`). Third-party baseline sources needed by the revision are staged in `revision/external` (not included in this repository; see `revision/docs/external_sources.json` for sources and revisions), with their available license notices and recorded source revisions. See `baselines/README.md` and `revision/docs/external_sources.json` for provenance.
