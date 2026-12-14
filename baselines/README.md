# Baselines

Eighteen comparison methods: 17 multi-view clustering methods plus the best single view. All were run by us on the same
46 datasets.

| Key | Method | Venue | Code | How we run it |
|---|---|---|---|---|
| coem | co-EM multi-view (spherical) k-means, Bickel & Scheffer | ICDM 2004 | own GPU implementation (`py/coem.py`) | PyTorch |
| fastmice | FastMICE, Huang et al. | IEEE TKDE 2023 | github.com/huangdonghere/FastMICE | Octave (`octave/fastmice`) |
| emvgclg | EMVGC-LG, Wen et al. | ACM MM 2023 | github.com/Tracesource/EMVGC-LG | Octave (`octave/emvgclg`) |
| rcagl | RCAGL, Liu et al. | IEEE TKDE 2024 | github.com/Tracesource/RCAGL | Octave (`octave/rcagl`) |
| alpc | ALPC, Chen et al. | AAAI 2025 | github.com/whbdmu/ALPC | Octave (`octave/alpc`) |
| mflvc | MFLVC, Xu et al. | CVPR 2022 | github.com/SubmissionsIn/MFLVC | PyTorch (`py/deep_mvc.py`) |
| gcfagg | GCFAgg, Yan et al. | CVPR 2023 | github.com/Galaxy922/GCFAggMVC | PyTorch (`py/deep_mvc.py`) |
| scmvc | SCMVC, Wu et al. | IEEE TMM 2024 | github.com/SongwuJob/SCMVC | PyTorch (`py/deep_mvc.py`) |
| cvsp | CVSP (released AEVC code) | — | github.com/Tracesource/AEVC | Python port, ACC / NMI / ARI; 48-configuration grid |
| smvsc | SMVSC, Sun et al. | ACM MM 2021 | github.com/Jeaninezpp/SMVSC | Octave |
| fdagf | FDAGF | AAAI 2023 | github.com/Jeaninezpp/FDAGF | Octave |
| fmvacc | FMVACC, Wang et al. | NeurIPS 2022 | github.com/wangsiwei2010/NeurIPS22-FMVACC | Octave |
| lmvsc | LMVSC, Kang et al. | AAAI 2020 | github.com/sckangz/LMVSC | Python port (`py/lmvsc.py`) |
| fmgm | FMGM | IEEE TNNLS 2024 | github.com/moetayuko/FMGM | Octave |
| fpmvs | FPMVS-CAG, Wang et al. | IEEE TIP 2022 | github.com/wangsiwei2010/FPMVS-CAG | Octave |
| udbgl | UDBGL, Fang et al. | IEEE TNNLS 2023 | github.com/huangdonghere/UDBGL | Octave |
| fmcnof | FMCNOF, Yang et al. | IEEE TIP 2021 | github.com/benyangxjtu/FMCNOF | Octave |
| singleview | spectral clustering of every single view, best view | — | `py/singleview.py` | PyTorch |

## Protocols

- **Label-tuned (field convention).** Every configuration of the author grid is run at a fixed seed (5489), and the
  configuration with the best ACC is reported, together with its NMI and ARI. The grid sizes are listed in Table 3.
- **Label-free.** The author-default configuration is run with seeds 0–9, and the ten runs are combined by a consensus
  readout.
- **Deep methods.**
  - Protocol L uses raw features (the convention of the official loaders) and the default number of epochs.
  - Protocol O searches {raw, min-max} × the epoch values in the official scripts.
  - The calibration against the papers is in Table 10.
  - Published ACC is reproduced within 1 point for 6 of 10 comparable calibration pairs. Exceptions are the three Prokaryotic pairs and GCFAgg on BDGP (40.9 versus the quoted 98.7). Full evidence is retained in the calibration table.
- **Shallow methods.**
  - The final labels come from one k-means run. The official code instead averages over runs, or takes the best run
    scored against the labels.
  - Deviations from the official code are marked `[x]` in the Octave copies.

## Notes

This folder holds the research wrappers used to produce the baseline numbers. They are kept for transparency. Paths
inside the wrappers point to the original workspace and must be adapted before reuse. The revision includes the third-party source trees used by its new executable controls under `revision/external`, with source revision records. The legacy wrappers in this folder preserve their original paths; use `run_revision.py` for portable new experiments.
