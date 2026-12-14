> 历史版本记录。当前修订结论、理论表述和实验覆盖请以 `revision/REPORT.md` 与修订论文为准。

# DUET: theoretical analysis

Notation follows `METHOD.md`. Empirical checks: Table 6 and Figure 3 (`figures/F3_agreement_theory.png`); convergence:
Figure 7.

## Setting

- Points carry latent labels Y ∈ {1..k}.
- For an input geometry g, DUET produces two partitions of the same points: C_s^g, from the self-teacher graph, and
  C_c^g, from the cross-teacher graph.
- R_g = ½ (ACC(C_s^g) + ACC(C_c^g)) is the mean teacher accuracy. It is unknown without labels.
- A_g = P(C_s^g = C_c^g) is the teacher agreement under a fixed alignment of the two partitions. It is observable
  without labels.

## Theorem 1 (agreement–accuracy identity)

Align both partitions with the labels and define the joint-error mass

  J_g = P(C_s^g ≠ Y, C_c^g ≠ Y, C_s^g = C_c^g) + ½ P(C_s^g ≠ Y, C_c^g ≠ Y, C_s^g ≠ C_c^g).

Then, for any data and any two partitions,

  R_g = (1 + A_g) / 2 − J_g.

**Proof.** Let p_rr, p_rw and p_wr be the probabilities of (self right, cross right), (self right, cross wrong) and
(self wrong, cross right). Let p_ws and p_wd be the probabilities of both being wrong with the same cluster and with
different clusters.

1. Two right answers coincide, and a right answer never equals a wrong one, so A = p_rr + p_ws.
2. By definition, R = p_rr + (p_rw + p_wr)/2.
3. The five cases are exhaustive, so 1 = p_rr + p_rw + p_wr + p_ws + p_wd.

Hence (1 + A)/2 − R = (1 − p_rr − p_rw − p_wr + p_ws)/2 = (p_ws + p_wd + p_ws)/2 = J. ∎

**Consequences for the design.**

1. **Agreement is an accuracy proxy.** It is exact up to the errors that both teachers make. Fusion cannot correct those
   errors, because nothing in the data disagrees about them.
2. **The teachers must be built from different evidence.** The self-teacher uses a view's own anchor graph; the
   cross-teacher uses the other views' graphs. The better the two teachers' errors are decorrelated, the smaller J
   becomes, and the more faithful the proxy.
3. **Two distinct teachers are necessary.** With one teacher, A is undefined. With two identical teachers, A ≡ 1 and
   J = 1 − R, so the proxy carries no information. The self-teacher-only ablation (Table 4) loses −1.78 ACC (p = 0.013).

## Corollary 2 (ranking guarantee)

For geometries g and h:

  |J_g − J_h| < |A_g − A_h| / 2  ⟹  sign(R_g − R_h) = sign(A_g − A_h).

**Proof.** R_g − R_h = (A_g − A_h)/2 − (J_g − J_h). ∎

## Corollary 3 (the fusion weights)

The entropy-regularised maximiser of the expected accuracy proxy over the geometry simplex is

  π* = argmax_{π∈Δ_G} Σ_g π_g (1 + A_g)/2 + τ H(π),  π*_g ∝ exp(A_g / (2τ)).

This follows from the KKT conditions of a strictly concave objective.

- If the joint-error mass does not depend on the geometry, the objective equals Σ_g π_g R_g + τH(π) + const. The weights
  then maximise the entropy-regularised expected teacher accuracy exactly.
- τ interpolates between selecting the most-agreeing geometry (τ → 0) and uniform fusion (τ → ∞). The τ → ∞ end is the
  ablation "uniform geometry weights" (Table 4), which loses −0.58 ACC (p = 0.03), −0.50 NMI (p = 0.015) and
  −0.83 ARI (p = 0.002).
- DUET measures agreement by the NMI between the two partitions, a smooth surrogate that needs no matching. The NMI gives
  the same order of geometries as the matched agreement in 88% of geometry pairs, and orders them by accuracy as often
  (Table 6).
- The constant 2 is absorbed in τ.

## Proposition 4 (the teacher-graph problems)

For geometry g and teacher t, DUET solves

  Z_{g,t} = argmin_{Z ∈ 𝒵} Σ_{p∈P_g} |P_g|⁻¹ ‖X_pᵀ − D_{p,t}ᵀ Z‖² + λ_g ‖Z − Ẑ_{g,t}‖²,

where 𝒵 is the set of anchor graphs whose columns lie on the probability simplex.

- The objective is 2λ_g-strongly convex on a compact convex set, so the minimiser exists and is unique. Hence the
  partitions C_s^g, C_c^g and the weights π are well defined, up to the seeded k-means.
- Projected FISTA reaches an ε-accurate objective in O(√(L/ε)) iterations, where L = λ_max(2 Σ_p |P_g|⁻¹ D_{p,t} D_{p,t}ᵀ + 2λ_g I).
- With adaptive restart, convergence is linear with rate 1 − √(2λ_g / L). λ_g is set relative to the curvature of the
  reconstruction term, so the condition number is bounded independently of the data scale.
- Figure 7 shows the relative objective gap, computed in float64. It decreases linearly and reaches machine precision (10⁻¹⁴) within 50 iterations for every geometry and
  teacher.

## Complexity

Per anchor seed and budget m:
- anchors: k-means, O(n m Σ_p d_p) per Lloyd iteration;
- 2G teacher problems: O(T n m²) with T FISTA iterations, plus forming D Dᵀ and D Xᵀ in O(m² Σd + n m Σd);
- spectral embedding: O(n m k + m³).

Everything is linear in n except the kNN smoothing, which is done once in O(n² Σd) on the GPU in blocks. When the data
come with a graph, that graph is used instead. Measured running times and scaling up to n = 2 × 10⁵: Table 9 and
Figure 6.

## Validation summary (46 datasets; labels used only for evaluation)

| Quantity | Value |
|---|---|
| Corollary 2 condition holds | 46.4% of within-run geometry pairs |
| agreement orders a pair correctly when the condition holds | 100% (as guaranteed) |
| agreement orders a pair correctly, all pairs (chance 50%) | 68.0% (NMI agreement: 69.7%) |
| Spearman(agreement, R), dataset × geometry means | 0.73 |
