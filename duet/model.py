"""DUET: Dual-Teacher Agreement Fusion for multi-view clustering.

Pipeline (one configuration, no labels, no model selection):
  1. pseudo-views: every view under G input geometries
     zs = z-score / sqrt(d), zu = z-score + unit rows, ru = raw + unit rows, auto = unit rows if the view is sparse else
     z-score / sqrt(d). Binary sparse views (density < 0.05) skip the z-score.
  2. smoothing: with a graph supplied with the data, X <- (X + S X) / 2 applied `graph_hops` times; otherwise one step
     over the kNN graph of the geometry's concatenated pseudo-views.
  3. dual teachers (per anchor seed): k-means anchors per pseudo-view, aligned to the anchors of the concatenation.
     self-teacher anchors  = centroids of the view under its own anchor graph;
     cross-teacher anchors = centroids of the view under the mean anchor graph of the other pseudo-views.
  4. per geometry and teacher, a consensus anchor graph with a local adaptive-neighbour prior:
     Z = argmin sum_p ||X_p' - D_p' Z||^2 / |P_g| + lam ||Z - Zhat||^2 over simplex columns.
  5. agreement weighting: pi_g = softmax(NMI(partition_self_g, partition_cross_g) / tau)  (THEORY.md, Thm. 1 / Cor. 3);
  6. fusion: concatenation of sqrt(pi_g) * rownorm([U_self_g, U_cross_g]) over geometries, anchor seeds and budgets
     m in {k, 2k, 5k}; final k-means.
"""
from dataclasses import dataclass, field
import time
import numpy as np
import torch
from . import ops
from .ops import DEV
from .data import standardize
from .graph import local_prior, knn_smooth, given_graph, graph_smooth

GEOMETRIES = ("zs", "zu", "ru", "auto")


def make_geometry(X0, Xraw, dens, g):
    un = lambda X: X / torch.linalg.norm(X, dim=1, keepdim=True).clamp_min(1e-12)
    if g == "zs":
        return [X / float(np.sqrt(X.shape[1])) for X in X0]
    if g == "zu":
        return [un(X) for X in X0]
    if g == "ru":
        return [un(ops.T(np.asarray(X, dtype=np.float64))) for X in Xraw]
    if g == "auto":
        return [un(X) if dens[p] < 0.05 else X / float(np.sqrt(X.shape[1])) for p, X in enumerate(X0)]
    raise ValueError(g)


@dataclass
class DUET:
    tau: float = 0.1                    # temperature of the agreement softmax
    lam: float = 1.0                    # prior weight, relative to the mean squared dictionary row norm
    s_nn: int = 10                      # neighbours of the local prior
    budgets: tuple = (1, 2, 5)          # anchor budgets m = b * k (capped at n / 2)
    seeds: int = 10                     # anchor seeds per budget
    geometries: tuple = GEOMETRIES
    graph_hops: int = 2                 # smoothing steps with a given graph
    binary_raw: bool = True             # binary sparse views skip the z-score
    # ablation switches
    teachers: str = "both"              # both | self | cross
    weighting: str = "agreement"        # agreement | uniform | hard
    prior: bool = True                  # local prior (False: uniform Zhat, lam x 1e-3)
    smoothing: bool = True
    qp_iter: int = 3000
    qp_tol: float = 1e-6
    info: dict = field(default_factory=dict)

    # ------------------------------------------------------------------------------------------ preprocessing
    def pseudo_views(self, views):
        dens = [float((np.asarray(X) != 0).mean()) for X in views]
        isbin = [bool(np.isin(np.asarray(X), [0, 1]).all()) for X in views]
        X0 = [ops.T(np.asarray(X, dtype=np.float64)) if (self.binary_raw and dens[p] < 0.05 and isbin[p]) else ops.T(standardize(X))
              for p, X in enumerate(views)]
        S = given_graph(views)
        PV, gid = [], []
        for gi, g in enumerate(self.geometries):
            pv = make_geometry(X0, views, dens, g)
            if self.smoothing:
                for _ in range(self.graph_hops if S is not None else 1):
                    pv = knn_smooth(pv) if S is None else graph_smooth(pv, S)
            PV += pv; gid += [gi] * len(pv)
        return PV, np.array(gid)

    # ------------------------------------------------------------------------------------------ dual teachers
    def dual_teachers(self, Xs, k, m, seed):
        """Self- and cross-teacher dictionaries (lists over pseudo-views) for one anchor seed."""
        kw = dict(max_iter=self.qp_iter, tol=self.qp_tol)
        gen = torch.Generator(device=DEV); A_km = []
        for X in Xs:  # the generator is reset before every view
            gen.manual_seed(int(seed))
            A_km.append(ops.kmeans(X, m, n_init=10, max_iter=100, gen=gen, return_centers=True)[1])
        XX = torch.cat(Xs, 1)
        A_cat = ops.kmeans(XX, m, n_init=10, max_iter=100, gen=gen, return_centers=True)[1]
        Zall = ops.anchor_graphs(Xs + [XX], A_km + [A_cat], **kw)
        Zref = Zall[-1]; Zs = []
        A_al = []
        for p in range(len(Xs)):
            perm = torch.as_tensor(ops.align_hungarian(Zref, Zall[p]), device=DEV)
            Zs.append(Zall[p][perm]); A_al.append(A_km[p][perm])
        V = len(Xs)
        selfA = [ops.centroids(Xs[p], Zs[p], fallback=A_al[p]) for p in range(V)]
        wq = 1.0 / max(V - 1, 1)
        crossA = [ops.centroids(Xs[p], sum(wq * Zs[q] for q in range(V) if q != p), fallback=A_al[p]) for p in range(V)]
        return selfA, crossA

    def teacher_graph(self, Xs, Ds, history=None):
        """Consensus anchor graph of one geometry under one teacher (step 4)."""
        Zhat = local_prior(torch.cat(Xs, 1), torch.cat(Ds, 1), self.s_nn).to(Xs[0].dtype)
        lam = self.lam
        if not self.prior:
            Zhat = torch.full_like(Zhat, 1.0 / Zhat.shape[0]); lam = lam * 1e-3
        w = np.ones(len(Xs)) / len(Xs)
        lam = lam * float(sum(2 * w[i] * (Ds[i] ** 2).sum(1).mean() for i in range(len(Xs))))
        return ops.consensus_graph(Xs, Ds, w, Zhat, lam, max_iter=self.qp_iter, tol=self.qp_tol, history=history)

    # ------------------------------------------------------------------------------------------ fit
    def embed(self, views, k):
        """Fused embedding (n x D) and per-run diagnostics."""
        t0 = time.time()
        PV, gid = self.pseudo_views(views)
        n = PV[0].shape[0]; G = len(self.geometries)
        blocks, AG, PI = [], [], []
        for b in self.budgets:
            Us = []
            for s in range(self.seeds):
                selfA, crossA = self.dual_teachers(PV, k, min(b * k, n // 2), s)
                agr, Ug = np.zeros(G), []
                for g in range(G):
                    idx = list(np.flatnonzero(gid == g)); Xg = [PV[q] for q in idx]
                    U1 = ops.rownorm(ops.spectral_embed(self.teacher_graph(Xg, [selfA[q] for q in idx]), k).float())
                    U2 = ops.rownorm(ops.spectral_embed(self.teacher_graph(Xg, [crossA[q] for q in idx]), k).float())
                    gen = torch.Generator(device=DEV)
                    l1 = ops.kmeans(U1, k, n_init=5, gen=gen.manual_seed(s)).cpu().numpy()
                    l2 = ops.kmeans(U2, k, n_init=5, gen=gen.manual_seed(s)).cpu().numpy()
                    agr[g] = ops.nmi(l1, l2)
                    Ug.append({"both": torch.cat([U1, U2], 1), "self": U1, "cross": U2}[self.teachers])
                if self.weighting == "uniform" or self.teachers != "both":  # no second teacher -> no agreement signal
                    pi = np.ones(G) / G
                elif self.weighting == "hard":  # tau -> 0: keep only the most-agreeing geometry of this run
                    pi = np.zeros(G); pi[int(np.argmax(agr))] = 1.0
                else:
                    pi = np.exp((agr - agr.max()) / self.tau); pi /= pi.sum()
                AG.append(agr); PI.append(pi)
                Us.append(torch.cat([float(np.sqrt(pi[g])) * ops.rownorm(Ug[g]) for g in range(G)], 1))
            blocks.append(torch.stack(Us).permute(1, 0, 2).reshape(n, -1))
        self.info = {"time": time.time() - t0, "agreement": np.mean(AG, 0).tolist(), "weights": np.mean(PI, 0).tolist(),
                     "geometries": list(self.geometries)}
        return ops.rownorm(torch.cat(blocks, 1))

    def fit_predict(self, views, k, readout_seed=777, n_init=10):
        """Cluster labels (numpy, n) of the fused embedding."""
        E = self.embed(views, k)
        gen = torch.Generator(device=DEV).manual_seed(int(readout_seed))
        return ops.kmeans(E, k, n_init=n_init, gen=gen).cpu().numpy()
