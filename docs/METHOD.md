> 历史版本记录。当前修订结论、理论表述和实验覆盖请以 `revision/REPORT.md` 与修订论文为准。

# DUET: Dual-Teacher Agreement Fusion for multi-view clustering

Code: `DUET/duet/model.py` (class `DUET`). Figure 1: `figures/F1_pipeline.png`.

## Problem

- **Input:** V views X_1, …, X_V of the same n samples (X_p ∈ R^{n×d_p}) and the number of clusters k.
- **Output:** a partition of the samples.
- **Constraint:** no labels are used anywhere, including for hyper-parameter or model selection. DUET runs one fixed
  configuration on every dataset.

## Idea

Anchor-graph multi-view clustering is sensitive to the *input geometry*: the scaling and normalisation of every view.
Which geometry is right depends on the dataset (sparse text, dense image features, graphs) and cannot be chosen without
labels.

DUET does not choose. It builds every view under several geometries and, for each geometry, two *teachers* that look at
the data from different evidence:
- the **self-teacher** summarises a view by its own anchor graph;
- the **cross-teacher** summarises the same view by the anchor graph of the other views.

How much the two teachers agree is an accuracy proxy that needs no labels (Theorem 1 in `THEORY.md`). DUET fuses the
geometries with weights that maximise this proxy (Corollary 3).

## Algorithm

1. **Pseudo-views.** For each geometry g ∈ {zs, zu, ru, auto}, transform every view:
   - zs: z-score / √d_p, so every view has the same energy;
   - zu: z-score, then unit-length rows;
   - ru: raw features, then unit-length rows;
   - auto: unit rows if the view is sparse (density < 0.05), else z-score / √d_p.
   
   Binary sparse views, such as bag-of-words or adjacency indicators, skip the z-score in every geometry.
2. **Smoothing.**
   - If the data come with a sparse n × n graph, X ← (X + S X)/2 is applied twice, with S the row-normalised,
     symmetrised graph with self-loops.
   - Otherwise one step is applied over the 10-NN graph of the geometry's concatenated pseudo-views.
3. **Dual teachers** (per anchor seed s and budget m ∈ {k, 2k, 5k}, capped at n/2):
   - Run k-means anchors per pseudo-view and on the concatenation, and solve an anchor graph Z_p for every pseudo-view.
   - Align the anchors of every view to the concatenation's anchors (Hungarian).
   - self-teacher dictionary: D_p^self = diag(Z_p 1)⁻¹ Z_p X_p;
   - cross-teacher dictionary: D_p^cross = diag(Z̄_{-p} 1)⁻¹ Z̄_{-p} X_p, with Z̄_{-p} the mean anchor graph of the
     other pseudo-views.
4. **Teacher graphs** (per geometry g and teacher t). Solve

   Z_{g,t} = argmin_{Z∈𝒵} Σ_{p∈P_g} ‖X_pᵀ − D_{p,t}ᵀ Z‖² / |P_g| + λ_g ‖Z − Ẑ_{g,t}‖²

   by FISTA over the simplex columns (Proposition 4).
   - Ẑ is the adaptive-neighbour graph from the samples to their s = 10 nearest dictionary atoms.
   - λ_g = λ × mean squared row norm of the dictionaries, with λ = 1.
5. **Agreement weights.**
   - Take U_{g,t} as the top-k left singular vectors of Z_{g,t}ᵀ, with rows normalised.
   - Run k-means on each U_{g,t} to get the partitions C_s^g and C_c^g.
   - Set A_g = NMI(C_s^g, C_c^g) and π = softmax(A / τ) with τ = 0.1.
6. **Fusion and readout.**
   - Concatenate √π_g · rownorm([U_{g,self}, U_{g,cross}]) over geometries.
   - Then concatenate over the 10 anchor seeds and the 3 budgets, and normalise the rows.
   - Final output: k-means with 10 restarts.

## Defaults (identical on all datasets)

| Parameter | Value | Sensitivity |
|---|---|---|
| τ (agreement temperature) | 0.1 | Table 7 / Figure 4 |
| λ (prior weight, relative) | 1 | Table 7 |
| s (prior neighbours) | 10 | Table 7 |
| anchor budgets | {1, 2, 5} × k | Table 7 |
| anchor seeds per budget | 10 | — |
| graph smoothing | 2 steps (given graph) / 1 step (kNN) | Table 4 |

## Label-tuned convention (only for comparison with the field convention)

The baselines are usually reported with the best configuration of a grid chosen with labels. For that convention, DUET
uses a grid of three configurations: all geometries (the default), ru only, and zs + zu. It reports the best of the three.
This grid is the same size as the co-EM grid (Table 3).

## Implementation map

| Step | Function |
|---|---|
| 1–2 | `DUET.pseudo_views`, `duet.model.make_geometry`, `duet.graph.knn_smooth`, `duet.graph.given_graph`, `duet.graph.graph_smooth` |
| 3 | `DUET.dual_teachers`, `duet.ops.anchor_graphs`, `duet.ops.align_hungarian`, `duet.ops.centroids` |
| 4 | `DUET.teacher_graph`, `duet.graph.local_prior`, `duet.ops.consensus_graph`, `duet.ops.qp_simplex` |
| 5–6 | `DUET.embed`, `duet.ops.spectral_embed`, `duet.ops.kmeans`, `duet.ops.nmi` |
