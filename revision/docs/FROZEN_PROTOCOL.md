# Revision protocol frozen before new outcome inspection (2026-11-29 UTC)

The original 46 tasks are development-exposed. No historical dataset is renamed held-out.
Original files remain unchanged outside DUET_revision_v3. Existing results are distinguished
from new fits and retrospective analyses. Negative outcomes are retained.

- Mechanism controls: all 46 original tasks; budgets {1,2,5}k, ten seeds per budget,
  five readouts 777–781; same preprocessed inputs. Full default, DUET-lite without alignment,
  teachers, prior or agreement; exclude all geometries of the same original view from the
  cross estimator; exact pseudo-view deduplication (including reference alignment and unique
  geometry fusion); scale-relative initial ridge 1e-4.
- Weight controls reuse exactly the same full-default embeddings: uniform, hard, seed
  stability (other seeds of the same budget, same teacher), NMI with the within-run uniform
  fused partition, silhouette on a fixed sample of at most 512 rows, temperature .03/.3/1.
  Signals use no labels. Same .1 softmax temperature for the three alternative scores.
  Generic partition consensus uses concatenated one-hot encodings of the same base partitions.
- Same-pipeline competitor controls: FastMICE, co-EM, CVSP-F, SCMVC; four geometries,
  ten seeded fits per geometry, equal uniform consensus. Separate per-geometry outcomes.
  Additional preprocessing is not silently applied again inside the methods.
- Protocol audit: recompute available cached grids at seed 5489; default single-run,
  default ten-seed consensus, oracle single-run, oracle ten-seed consensus. Distinguish
  selecting after consensus from refitting the single-run winner. Missing grid cells remain
  missing. A symmetric global configuration is selected by mean ACC across the development
  benchmark, explicitly supervised at design time; compare only shared availability.
- Full-pipeline randomness: disjoint anchor blocks 0–9, 100–109, 200–209, identical budgets
  and readout policy. CPU/GPU timings must be measured separately and include readout.
- Sensitivity: expand original parameter sweep to all 46 tasks. Existing matching cells
  may be reused; newly rerun defaults are checked against historical values.
- Extra generalization data must have no known development usage; pre-existing AWA, ALOI,
  UCI and VGGFace2 are not automatically independent. SUNRGBD has unverified row alignment
  and overlaps NYU; it is excluded as definitive held-out evidence. ModelNet40 shares a
  feature pipeline with NTU2012 and is only an external transfer check.
- Correctness audits: simplex-prior equal-distance edge cases, majority rates, ACM
  partitions, within-family statistical dependence, theoretical regret/bound by task,
  feature provenance, time-limit asymmetry, consensus output provenance.
- New named baselines require verified official sources and faithful runnable algorithms;
  approximations are never reported under a published method's name.
- Every uncompleted request is explicitly identified in the coverage matrix; a prepared
  script or queued run is not counted as a completed experiment.

External transfer test list fixed before loading new labels or evaluating any model:
Wine and BreastCancer (scikit-learn/UCI, even/odd feature split), Fashion-MNIST
complete official test set (pixels, fixed HOG, row/column means), WikiCS complete
node set (official attributes + adjacency). These are constructed multiview
representations and do not establish performance on arbitrary native MVC tasks.
No configuration changes are allowed based on these results. Archive history is
checked for prior use; any discovered overlap must be disclosed.

2026-11-29 supplemental text-transfer registration (before downloading AG News):
add the complete AG News official test split (7,600 rows), with word unigram TF-IDF
and character 3–5 gram TF-IDF, each max_features=2000, min_df=2, default L2 norm;
word view uses the fixed sklearn English stop-word list. Evaluate frozen DUET,
same-pipeline coEM and CVSP. No hyperparameter or feature choice is changed after
outcome inspection. This adds the sparse-text domain missing from the first list.

History audit correction: archive/FINAL_REPORT.md documents MFLVC calibration on
Fashion. Therefore Fashion-MNIST is retained as an external representation-transfer
experiment but excluded from the strict development-unexposed aggregate. Its new
feature extraction and test split do not by themselves establish independence.

Noise-weighting mechanism follow-up (before these new weighting outcomes): reuse
exactly the six historical noise tasks, noise seed 31337 and 100 dimensions per
added Gaussian view, at one and two added views. Fit default DUET once per task
and condition and reuse its embeddings for uniform/hard/alternative scores.
No filtering by a dataset's noise gain or weighting gain is permitted.

Runtime backend intervention, registered before the new uniform-backend FastMICE
outcomes: Octave was linked to reference netlib BLAS. OpenBLAS 0.3.20 (two threads)
substantially accelerates the same matrix operations, but a paired Cora check also
shows different spectral/k-means trajectories. All prior FastMICE pipeline fits
are therefore preserved under implementation_history and every pipeline task is
rerun under the single OpenBLAS backend. No best-of-backends selection is allowed.
To separate input-pipeline gains from this runtime-backend change, also run native
raw-input FastMICE on all 46 tasks, seeds 0–9, with the same fixed configuration,
backend, per-fit timeout and common consensus. This adds a paired native reference.

Additional anchor-budget matching, fixed before these outcomes: extend CVSP's
same-pipeline comparison from its default m=2k to budgets {k,2k,5k}, ten seeds
per geometry and budget, with uniform concatenation of all 120 embeddings.
Reuse the exact m=2k checkpoints and fit only the two missing budgets. Gamma,
lambda, alignment and preprocessing remain fixed. This tests whether the DUET
comparison persists after sharing its anchor-resolution ensemble with CVSP.

MVCAN coverage extension, before inspecting outcomes on the added tasks: supplement
BDGP with MSRCv1 (multiple image-feature views) and BBCSport (sparse text views),
both already in the six-task Gaussian-noise suite. Keep the same official network
and training defaults used for BDGP, with automatic input dimensions and supplied
k, noise seed 31337, zero/one/two added 100-dimensional views, and ten training
seeds for each condition. These three tasks are reported separately as well as on
the two-task intersection with the original noise suite; no different task sets
are silently averaged against each other.

2026-11-29 UTC (2026-11-30 local) additional kernel-method control (registered before outcomes): use the
official SimpleMKKM code on the same eight tasks already registered for COMIC.
For each raw input view construct a linear Gram and an RBF Gram with the median
positive squared distance, followed by the official kernel centering/normalization.
Use demo optimization tolerances, uniform initial kernel weights and a fixed
eigensolver seed. Report the author evaluation's mean of 20 kmeans readouts,
each with 10 restarts, with no label-based selection. The source linked by the
hyperparameter-free localized paper actually contains standard SimpleMKKM; this
control is explicitly named SimpleMKKM and is not relabeled as the localized variant.

2026-11-29 UTC paired full-pipeline seed extension: keep the six-domain subset
already used for DUET global seeds (BBCSport, Cora, Wikipedia, Dermatology, CCV,
MSRCv1). Reuse the existing block 0 same-input co-EM/CVSP outputs, and add blocks
100 and 200 with identical settings and consensus. This follows the original
block-0 results and is registered before new block outcomes. Report every task
and block; bootstrap tasks after averaging paired blocks, with a supplementary
hierarchical task/block bootstrap. The exact registry is raw/paired_seed_blocks/REGISTERED.json.

Execution-only reuse: future SCMVC jobs may reuse an identical-seed checkpoint
when every smoothed input tensor is exactly equal to an earlier geometry. All
four geometries retain their original multiplicity in the final consensus.
Eighty independently trained duplicate-input pairs had exactly identical output
labels (docs/scmvc_geometry_reuse_validation.json); checkpoint metadata records
any reuse and its zero incremental training cost.

2026-11-29 UTC COMIC cluster-number follow-up: after observing the native
inferred counts, keep the original eight tasks and all official fit constants,
and add a known-k kmeans readout of row-normalized learned view representations.
Use five seeds 777–781 with ten restarts; retain the native vote from the same
fit, check it against the earlier native run, and preserve every task. This is
a readout control, not the published COMIC native algorithm. Registration and
all outcomes are in raw/comic_known_k.

Execution-only distance caching: compute the common Euclidean distance matrix
once for the fixed silhouette sample and reuse it for all candidate partitions.
All 24 checked real partitions give exactly the same silhouette as recomputing
distances for each partition (docs/silhouette_cache_validation.json). No scoring,
weighting, sample selection or readout setting changes.

Recovery infrastructure: main mechanism fits now write an atomic, source-hashed
checkpoint after each anchor budget/seed. A deliberate interruption on Dermatology
followed by restoration reproduced every prediction and all 11 metric variants
of a separate uninterrupted run. Completed graph checkpoints are deleted only
after the result JSON and predictions are persisted. Resumed wall time is labeled
as the current invocation; fit-time totals retain completed checkpoint work.

2026-11-29 UTC execution-only cache extension: the same exact-input and exact-seed reuse is also enabled for future FastMICE jobs after 170 independently trained geometry pairs produced bitwise-identical label arrays. See docs/fastmice_geometry_reuse_validation.json. This preserves all 40 partition slots and their original consensus weights. Elapsed times describe executed work; they do not estimate independent retraining of cached duplicates.

Execution scheduling update: the remaining full mechanism fits may run in two dataset workers, preserving all numerical settings and per-seed checkpoints. Separately, prefilled deterministic SCMVC/FastMICE checkpoints require exact post-smoothing equality, audited either during the mechanism run or by `audit_duplicate_inputs.py`. The first missing seed remains with the current worker; later slots are published atomically without overwriting completed files. Geometry multiplicity is retained. `audit_checkpoint_reuse.py` verifies every reused label array in completed tasks against its recorded source.

2026-11-29 UTC CVSP execution-only reuse: 480 independently trained exact-input
pairs across the standard and three-budget experiments gave bitwise-identical
embeddings and partitions. Future m=k and m=5k slots may therefore reuse the
same-seed fit from an exactly equal geometry. All 120 embeddings and their
original multiplicities remain in the final consensus. Both embeddings and
labels are rechecked by the release audit; copied fits record zero incremental
time and retain the source fit's duration. Registry: docs/cvsp_geometry_reuse_validation.json.

Additional FMCNOF numerical validation uses the author YaleA input and the
benchmark Dermatology input, ten seeds each. The native main script is wrapped
without changing optimization statements or helpers, then compared with the
functional port at identical random states. Saved anchors, F, objectives, view
weights and labels are checked. This is an implementation-equivalence check;
no original published FMCNOF accuracy target is inferred from another paper.

Execution scheduling: after the MVCAN extension releases its GPU slot, the
remaining CVSP three-budget tasks may run in two isolated dataset processes.
The serial worker is stopped and its completed per-seed NPZ files are checked
before resumption. A partial interrupted file is archived and that same seed is
rerun; valid fits remain unchanged. New writes are atomic and dataset locks
prevent simultaneous writers. No numerical setting, task or seed changes.

Global configuration identities use hyperparameter rules rather than derived
dimensions. For the single-view reference, the saved `m` is checked against
`min(m_mult*k,n-1)` and omitted from the identity; `view` and `m_mult` remain.
This gives six common settings on all 46 tasks for both single-fit and ten-seed
aggregation. The check is independent of scores; raw fits and metrics are unchanged.

Projection stability extension (2026-11-29 UTC): retain the three original compression tasks and their fitted tensors, and evaluate five randomized-SVD seeds 20261129--20261133 with fixed q=k+20 (dimension capped), four power iterations and rank k. Both US and U use the same five readout seeds 777--781. The existing first projection is reused; the remaining four are run without model refitting or selection by outcome. Report all per-seed predictions and variation across projection means. This extension measures final-projection randomness separately from full-model randomness.

Shared-input noise extension (2026-11-29 UTC): retain all six original noise-suite tasks, the existing Gaussian-noise input files, and the full DUET fits used for the weighting analysis. Give co-EM and CVSP the same four smoothed geometries and ten seeds as their primary pipeline controls, including the fixed m=2k CVSP configuration. Reuse clean controls and fit both noisy levels (24 new method/task/condition cells). Report matched complete clean/noisy triplets and all three metrics, with a fixed six-comparison Holm family within each metric. No configuration or task is selected using these results.

Post hoc descriptive noise interaction analysis (2026-11-29 UTC): use the completed, unchanged weighting outputs to measure how the DUET-minus-control difference changes from clean to noisy inputs within each task. Retain all seven controls, both noisy levels and all three metrics. Task-bootstrap intervals preserve clean/noisy pairing; the signed-rank Holm family contains all 14 control-by-level contrasts within each metric. This analysis performs no additional model selection or fitting.

Execution-only seed scheduling: after the last main mechanism worker exits, two processes may fit the future MNIST-10k SCMVC seeds 5--9 for geometries zu and ru. They invoke the identical existing training function, input construction, constants, seed initialization and 900-second limit. An independent Dermatology seed reproduces the existing checkpoint with zero label mismatches. Atomic publication never replaces an existing checkpoint and leaves the normal worker's current and next missing slots untouched. Unused extra fits remain in the execution record; no score-based selection is performed. Final verification checks every published checkpoint against its retained independent fit.

The same validated future-seed scheduler also covers ru seeds 0--4 in a third process as other dataset fits finish. The original worker continues its earlier geometry slots; all published outputs retain the identical source function, numerical settings and seeds.

Post hoc resource-completion follow-up: the low-load SCMVC/CIFAR10 retry completed three seeds under the original 900-second cap; zs seed 3 then exceeded that cap. A separately reported continuation uses a 1,800-second per-fit cap with identical inputs, training function, constants, seeds and consensus. Every successful primary checkpoint is reused without score selection; the original primary failure is retained and the 900-second comparison remains a 45-task result. The additional 46-task comparison combines these 45 primary results with this explicitly longer-cap CIFAR10 completion. Registration and source hashes are in raw/scmvc_budget_completion/CIFAR10/REGISTERED.json.

Execution scheduling for the extended-cap CIFAR10 control: with one fit using about 9.7 GiB of 32 GiB and sampled GPU utilization of 16%, add one independent helper for the distant ru seeds 0--9. It invokes the unchanged training function and the same 1,800-second supplementary cap. Atomic publication retains all existing outputs and avoids the main worker's current/next missing slots. Unused fits remain in the execution record; no fit is selected by its score. Both workers must exit before final regeneration and packaging.

The extended-cap future-seed helper may continue with zu seeds 8 and 9 after its ten ru seeds finish. The follow-up waits for that helper PID to exit, so at most two GPU fitting processes run concurrently. A seed already completed or within the main worker's current/next missing slots is skipped before fitting; completed fits are still published only beyond that guard. Settings and the registered 1,800-second cap remain unchanged.
