# Port of the released AEVC / CVSP-F code (github.com/Tracesource/AEVC), family "cvspR"; research toolkit, kept verbatim.
"""Core algorithms for the JADE experiments (rebuilt toolkit; torch, GPU-batched).

Conventions (rows = samples / anchors):
  X_p : (n, d_p) per-feature standardized data of view p
  A_p : (m, d_p) anchors (rows)
  Z   : (m, n)   anchor graph, every column on the probability simplex
  C(X, Z) = diag(Z 1)^{-1} Z X : (m, d) mass-normalized centroids under Z

Families (all share the seed's k-means centres):
  jade   : dual-teacher mixture  A_p(a) = (1-a) C(X_p, Z_p) + a C(X_p, mean_{q!=p} Z_q), uniform view weights
  cvspP  : CVSP rewritten from the paper's formulas (Hungarian alignment, eq.(3) view graph,
           eq.(6) convex refinement with the k-means anchor as self term, top-ceil(V/3) sources)
  cvspR  : port of the released AEVC/CVSP MATLAB code (mapstd'ed anchors, DSPFP alignment,
           Wasserstein view graph with its order-dependent normalisation, A*T anchor order)
"""
import math
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FDT = torch.float32

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
LAMBDAS = [1e-4, 1e-2, 1.0, 10.0, 100.0]
GAMMAS = [0.1, 1.0, 10.0, 100.0]


def T(x, dtype=None):
    return torch.as_tensor(np.asarray(x), dtype=dtype or FDT, device=DEV)


# ----------------------------------------------------------------------------- metrics
def _relabel(a):
    _, a = np.unique(np.asarray(a).ravel(), return_inverse=True)
    return a


def contingency(a, b):
    a = _relabel(a); b = _relabel(b)
    ka, kb = a.max() + 1, b.max() + 1
    return np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(np.float64)


def nmi(a, b):
    """NMI with arithmetic normalisation 2I/(H1+H2) (= official compute_nmi.m and sklearn default)."""
    C = contingency(a, b)
    n = C.sum()
    pa = C.sum(1) / n; pb = C.sum(0) / n
    ha = -np.sum(pa[pa > 0] * np.log(pa[pa > 0]))
    hb = -np.sum(pb[pb > 0] * np.log(pb[pb > 0]))
    nz = C > 0
    pij = C[nz] / n
    mi = np.sum(pij * (np.log(pij) - np.log(np.outer(pa, pb)[nz])))
    if ha + hb <= 0:
        return 1.0 if ha == hb else 0.0
    return float(max(0.0, 2 * mi / (ha + hb)))


def ari(a, b):
    C = contingency(a, b)
    n = C.sum()
    comb = lambda x: x * (x - 1) / 2
    sij = comb(C).sum(); si = comb(C.sum(1)).sum(); sj = comb(C.sum(0)).sum()
    tot = comb(n)
    exp = si * sj / tot
    mx = 0.5 * (si + sj)
    if mx == exp:
        return 0.0
    return float((sij - exp) / (mx - exp))


def acc(y, p):
    C = contingency(p, y)  # rows: predicted, cols: true
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].sum() / C.sum())


def metrics(y, p):
    return acc(y, p), nmi(y, p), ari(y, p)


def mean_pairwise_nmi(labels):
    """labels: (B, n) int array -> mean pairwise NMI over b < b'."""
    B = len(labels)
    vals = [nmi(labels[i], labels[j]) for i in range(B) for j in range(i + 1, B)]
    return float(np.mean(vals)) if vals else float("nan")


# ----------------------------------------------------------------------------- k-means
def kmeans(X, k, n_init=10, max_iter=100, gen=None, return_centers=False):
    """litekmeans-style Lloyd k-means ('sample' init, empty-cluster repair by farthest points),
    batched over a leading batch dim and over replicates. X: (n, d) or (B, n, d) tensor.
    Returns labels (B, n) [or (n,)] of the best replicate (lowest sumD) and optionally centres."""
    squeeze = X.dim() == 2
    if squeeze:
        X = X.unsqueeze(0)
    Bb, n, d = X.shape
    R = n_init
    k = int(k)
    if gen is None:
        gen = torch.Generator(device=DEV).manual_seed(0)
    xx = (X * X).sum(-1)  # (B, n)
    idx = torch.rand((Bb, R, n), generator=gen, device=DEV).topk(k, dim=-1).indices  # (B,R,k)
    C = torch.gather(X.unsqueeze(1).expand(Bb, R, n, d), 2, idx.unsqueeze(-1).expand(Bb, R, k, d)).clone()
    last = None
    for it in range(max_iter):
        cc = (C * C).sum(-1)  # (B,R,k)
        D = cc.unsqueeze(2) - 2 * torch.einsum("bnd,brkd->brnk", X, C)
        val, lab = D.min(-1)  # (B,R,n)
        cnt = torch.zeros((Bb, R, k), device=DEV, dtype=X.dtype).scatter_add_(2, lab, torch.ones_like(val))
        miss = cnt == 0
        if miss.any():
            for b, r in torch.nonzero(miss.any(-1)).tolist():
                mc = torch.nonzero(miss[b, r]).flatten()
                order = torch.argsort(val[b, r] + xx[b], descending=True)[: mc.numel()]
                lab[b, r, order] = mc
            cnt = torch.zeros((Bb, R, k), device=DEV, dtype=X.dtype).scatter_add_(2, lab, torch.ones_like(val))
        oh = torch.zeros((Bb, R, n, k), device=DEV, dtype=X.dtype).scatter_(3, lab.unsqueeze(-1), 1.0)
        S = torch.einsum("brnk,bnd->brkd", oh, X)
        del oh
        C = S / cnt.clamp_min(1).unsqueeze(-1)
        if last is not None and torch.equal(lab, last):
            break
        last = lab
    cc = (C * C).sum(-1)
    D = (cc.unsqueeze(2) - 2 * torch.einsum("bnd,brkd->brnk", X, C) + xx[:, None, :, None]).clamp_min(0)
    val, lab = D.min(-1)
    sumD = val.sum(-1)  # (B,R)
    best = sumD.argmin(-1)  # (B,)
    ar = torch.arange(Bb, device=DEV)
    labels = lab[ar, best]
    centers = C[ar, best]
    if squeeze:
        labels, centers = labels[0], centers[0]
    return (labels, centers) if return_centers else labels


# ----------------------------------------------------------------------------- simplex QP
def proj_simplex(V, dim):
    u, _ = torch.sort(V, dim=dim, descending=True)
    css = u.cumsum(dim) - 1
    m = V.shape[dim]
    shape = [1] * V.dim(); shape[dim] = m
    ind = torch.arange(1, m + 1, device=V.device, dtype=V.dtype).view(shape)
    cond = (u - css / ind) > 0
    rho = cond.sum(dim, keepdim=True).clamp_min(1)
    theta = torch.gather(css, dim, rho - 1) / rho.to(V.dtype)
    return torch.clamp(V - theta, min=0)


def qp_simplex(H, F, Z0=None, max_iter=5000, tol=1e-6, check=10):
    """Batched FISTA with per-column adaptive restart for
         min_z 0.5 z'Hz + f'z  s.t. z >= 0, 1'z = 1     (every column of F is one f)
    H: (B, m, m) symmetric PSD, F: (B, m, n). Returns Z (B, m, n) and number of iterations."""
    Bb, m, n = F.shape
    L = torch.linalg.eigvalsh(H.double())[..., -1].clamp_min(1e-12).to(F.dtype)
    step = (1.0 / L).view(Bb, 1, 1)
    Z = torch.full((Bb, m, n), 1.0 / m, device=F.device, dtype=F.dtype) if Z0 is None else Z0.clone()
    Y = Z.clone()
    t = torch.ones((Bb, 1, n), device=F.device, dtype=F.dtype)
    it = 0
    for it in range(1, max_iter + 1):
        G = torch.bmm(H, Y) + F
        Zn = proj_simplex(Y - step * G, dim=1)
        restart = ((Y - Zn) * (Zn - Z)).sum(1, keepdim=True) > 0
        tn = torch.where(restart, torch.ones_like(t), (1 + torch.sqrt(1 + 4 * t * t)) / 2)
        beta = torch.where(restart, torch.zeros_like(t), (t - 1) / tn)
        Y = Zn + beta * (Zn - Z)
        if it % check == 0:
            if (Zn - Z).abs().amax() < tol:
                Z = Zn
                break
        Z, t = Zn, tn
    return Z, it


def anchor_graphs(Xs, As, **kw):
    """Batch of anchor graphs: Z_p = argmin ||X_p' - A_p' Z||^2 over simplex columns."""
    H = torch.stack([2 * A @ A.T for A in As])
    F = torch.stack([-2 * A @ X.T for X, A in zip(Xs, As)])
    Z, _ = qp_simplex(H, F, **kw)
    return [Z[i] for i in range(len(As))]


def consensus_graphs(Xs, A_cfg, omega_cfg, Zhat, lams, **kw):
    """A_cfg: list over configs of list over views of (m, d_p) anchors; omega_cfg: (C, V);
    lams: (C,). Solves Z_c = argmin sum_p w_p ||X_p' - A_p' Z||^2 + lam ||Z - Zhat||^2 (simplex columns).
    Equivalent to official optZ.m: H = 2 lam I + sum 2 w A'A, f = -(2 lam Zhat + sum 2 w A X)."""
    C = len(A_cfg)
    m = Zhat.shape[0]
    I = torch.eye(m, device=DEV, dtype=Zhat.dtype)
    Hs, Fs = [], []
    for c in range(C):
        H = 2 * lams[c] * I
        F = -2 * lams[c] * Zhat
        for p, X in enumerate(Xs):
            A = A_cfg[c][p]
            w = float(omega_cfg[c][p])
            H = H + 2 * w * (A @ A.T)
            F = F - 2 * w * (A @ X.T)
        Hs.append(0.5 * (H + H.T)); Fs.append(F)
    Z, it = qp_simplex(torch.stack(Hs), torch.stack(Fs), **kw)
    return Z, it


def recon_error(Xs, A_list, omega, Z):
    """sum_p w_p ||X_p - Z'A_p||^2 / sum_p w_p ||X_p||^2 (via expansion, no n x d temporaries)."""
    ZZ = Z @ Z.T
    num = 0.0; den = 0.0
    for p, X in enumerate(Xs):
        A = A_list[p]
        xx = float((X * X).sum())
        val = xx - 2 * float((A * (Z @ X)).sum()) + float(((A @ A.T) * ZZ).sum())
        num += float(omega[p]) * val; den += float(omega[p]) * xx
    return num / max(den, 1e-12)


def recon_errors_batched(Xs, A_cfg, om_cfg, Zc):
    """Vectorised recon_error over configurations: Zc (C, m, n); A_cfg[c][p] (m, d_p); om_cfg (C, V)."""
    C = len(A_cfg)
    ZZ = torch.bmm(Zc, Zc.transpose(1, 2))
    num = torch.zeros(C, device=Zc.device, dtype=torch.float64); den = torch.zeros_like(num)
    for p, X in enumerate(Xs):
        A = torch.stack([A_cfg[c][p] for c in range(C)])
        xx = float((X * X).sum())
        t1 = (A * torch.matmul(Zc, X)).sum((1, 2)).double()
        t2 = (torch.bmm(A, A.transpose(1, 2)) * ZZ).sum((1, 2)).double()
        w = torch.as_tensor(np.asarray(om_cfg)[:, p], device=Zc.device, dtype=torch.float64)
        num += w * (xx - 2 * t1 + t2); den += w * xx
    return (num / den.clamp_min(1e-12)).cpu().numpy()


def consensus_objective(Xs, A_list, omega, Zhat, lam, Z):
    """Objective of the consensus-graph subproblem (for cross-checking against MATLAB/Octave)."""
    ZZ = Z @ Z.T
    val = 0.0
    for p, X in enumerate(Xs):
        A = A_list[p]
        val += float(omega[p]) * (float((X * X).sum()) - 2 * float((A * (Z @ X)).sum()) + float(((A @ A.T) * ZZ).sum()))
    val += lam * float(((Z - Zhat) ** 2).sum())
    return val


# ----------------------------------------------------------------------------- embeddings
def spectral_embed(Z, k):
    """Top-k left singular vectors of Z' (as official mySVD: eig of Z Z', tiny eigenvalues dropped
    -> here zero columns). Z: (B, m, n) -> U (B, n, k)."""
    squeeze = Z.dim() == 2
    if squeeze:
        Z = Z.unsqueeze(0)
    Zd = Z.double()
    G = torch.bmm(Zd, Zd.transpose(1, 2))
    G = 0.5 * (G + G.transpose(1, 2))
    ev, V = torch.linalg.eigh(G)
    ev = ev.flip(-1)[..., :k]; V = V.flip(-1)[..., :k]
    keep = ev > 1e-10 * ev[..., :1].clamp_min(1e-300)
    inv = torch.where(keep, 1.0 / torch.sqrt(ev.clamp_min(1e-300)), torch.zeros_like(ev))
    U = torch.bmm(Zd.transpose(1, 2), V) * inv.unsqueeze(1)
    if U.shape[-1] < k:  # m < k (should not happen with m >= k)
        U = torch.cat([U, U.new_zeros(U.shape[0], U.shape[1], k - U.shape[-1])], -1)
    U = U.to(Z.dtype)
    return U[0] if squeeze else U


def rownorm(U):
    nr = torch.linalg.norm(U, dim=-1, keepdim=True)
    return U / torch.where(nr > 0, nr, torch.ones_like(nr))


def partition(U, k, n_init=10, gen=None, max_iter=100):
    """k-means on row-normalised embeddings (official myNMIACCwithmean normalises rows)."""
    return kmeans(rownorm(U), k, n_init=n_init, max_iter=max_iter, gen=gen)


# ----------------------------------------------------------------------------- alignment
def align_hungarian(Zhat, Z):
    """Permutation P maximising tr(P Z Zhat'): returns perm with aligned row j = Z[perm[j]]."""
    K = (Zhat.double() @ Z.double().T).cpu().numpy()
    r, c = linear_sum_assignment(-K)
    perm = np.empty(len(r), dtype=np.int64)
    perm[r] = c
    return perm


def gm_dsn(X):
    n = max(X.shape)
    for _ in range(30):
        r = X.sum(1); c = X.sum(0); S = X.sum()
        X = X + 1.0 / n + S / n ** 2 - r[:, None] / n - c[None, :] / n
        X = (X + np.abs(X)) / 2
    return X


def dspfp(A1, A2, K, c):
    """Port of released DSPFP.m (graph matching, 50 iterations max); returns 0/1 matrix P with
    P[j, i] = 1 iff j = argmax_j X[:, i] (MATLAB max -> first maximiser)."""
    n1, n2 = A1.shape[0], A2.shape[0]
    X = np.ones((n1, n2)) / (n1 * n2)
    maxN = max(n1, n2)
    Y = np.zeros((maxN, maxN))
    a = 0.5
    ep = 100.0; index = 1
    while ep >= 1e-6 and index <= 50:
        x = X
        Y[:n1, :n2] = A1 @ X @ A2 + c * K
        Y = gm_dsn(Y)
        X = (1 - a) * X + a * Y[:n1, :n2]
        X = X / X.max()
        ep = np.abs(x - X).max()
        index += 1
    P = np.zeros_like(X)
    P[np.argmax(X, axis=0), np.arange(X.shape[1])] = 1
    return P


def ws_distance2(u, v):
    """Port of ws_distance.m with p = 2 (sorted-sample 2-Wasserstein distance)."""
    us = np.sort(u.ravel()); vs = np.sort(v.ravel())
    uN, vN = us.size, vs.size
    allp = np.unique(np.concatenate([np.arange(uN + 1) / uN, np.arange(vN + 1) / vN]))
    ui = us[np.fix(allp[:-1] * uN).astype(np.int64)]
    vi = vs[np.fix(allp[:-1] * vN).astype(np.int64)]
    return float(np.sqrt(np.sum((ui - vi) ** 2 * np.diff(allp))))


def view_graph_released(Zs):
    nv = len(Zs)
    G = np.zeros((nv, nv)); D = np.zeros((nv, nv))
    for i in range(nv):
        for j in range(nv):
            D[i, j] = ws_distance2(Zs[i], Zs[j])
            if D[i, j] != 0:
                G[i, j] = 1.0 / D[i, j]
        for j in range(nv):  # order-dependent row normalisation, exactly as computeViewGraph.m
            if G[i, j] != 0:
                G[i, j] = G[i, j] / np.abs(G[i, :]).sum()
    return G


def mapstd_anchor(A):
    """MATLAB mapstd(A_matlab, 0, 1) where A_matlab = A' (features x anchors): standardise every
    feature across anchors (std with N-1, zero-std rows -> gain 1)."""
    mu = A.mean(0, keepdim=True)
    sd = A.std(0, unbiased=True, keepdim=True)
    gain = torch.where(torch.isfinite(1.0 / sd) & (sd > 0), 1.0 / sd, torch.ones_like(sd))
    return (A - mu) * gain


def centroids(X, Z, fallback=None):
    mass = Z.sum(1, keepdim=True)
    Cn = (Z @ X) / mass.clamp_min(1e-12)
    if fallback is not None:
        bad = (mass <= 1e-10).expand_as(Cn)
        Cn = torch.where(bad, fallback, Cn)
    return Cn


def seed_anchors(X, m, init, gen):
    n = X.shape[0]
    if init == "random":
        idx = torch.randperm(n, generator=gen, device=DEV)[:m]
        return X[idx].clone()
    # k-means++ (D^2 sampling)
    idx = [int(torch.randint(n, (1,), generator=gen, device=DEV))]
    d2 = ((X - X[idx[0]]) ** 2).sum(1)
    for _ in range(1, m):
        pr = d2 / d2.sum().clamp_min(1e-300)
        j = int(torch.multinomial(pr, 1, generator=gen))
        idx.append(j)
        d2 = torch.minimum(d2, ((X - X[j]) ** 2).sum(1))
    return X[torch.as_tensor(idx, device=DEV)].clone()


# ----------------------------------------------------------------------------- per-seed pipeline
class SeedPrep:
    """Everything that is shared by all configurations of one anchor-initialisation seed."""

    def __init__(self, Xs, k, m, seed, qp_kw=None, km_reps=10, init="kmeans"):
        self.Xs, self.k, self.m, self.seed = Xs, k, m, seed
        self.V = len(Xs); self.n = Xs[0].shape[0]
        self.qp_kw = qp_kw or {}
        gen = torch.Generator(device=DEV)
        self.A_km = []
        self.XX = torch.cat(Xs, dim=1)
        if init == "kmeans":
            for p in range(self.V):  # official anchorAug.m resets rand('twister',seed) before each view
                gen.manual_seed(int(seed))
                _, Cc = kmeans(Xs[p], m, n_init=km_reps, max_iter=100, gen=gen, return_centers=True)
                self.A_km.append(Cc)
            _, self.A_cat = kmeans(self.XX, m, n_init=km_reps, max_iter=100, gen=gen, return_centers=True)
        else:  # E9: anchors = random samples, or k-means++ seeding points (no Lloyd iterations)
            for p in range(self.V):
                gen.manual_seed(int(seed))
                self.A_km.append(seed_anchors(Xs[p], m, init, gen))
            self.A_cat = seed_anchors(self.XX, m, init, gen)
        self._plain = None; self._rel = None; self._plain_std = None

    # ---- unstandardised anchors + Hungarian alignment (jade, cvspP, bridge)
    def plain(self, std=False):
        if std:  # released-style initial anchors (mapstd across anchors) but Hungarian alignment, A P' order
            if self._plain_std is None:
                A0 = [mapstd_anchor(A) for A in self.A_km]; Ac = mapstd_anchor(self.A_cat)
                Zall = anchor_graphs(self.Xs + [self.XX], A0 + [Ac], **self.qp_kw)
                Zhat = Zall[-1]
                Zs, As, perms = [], [], []
                for p in range(self.V):
                    perm = align_hungarian(Zhat, Zall[p])
                    pt = torch.as_tensor(perm, device=DEV)
                    Zs.append(Zall[p][pt]); As.append(A0[p][pt]); perms.append(perm)
                self._plain_std = dict(Zs=Zs, As=As, Zhat=Zhat, perms=perms)
            return self._plain_std
        if self._plain is None:
            Zall = anchor_graphs(self.Xs + [self.XX], self.A_km + [self.A_cat], **self.qp_kw)
            Zhat = Zall[-1]
            Zs, As, perms = [], [], []
            for p in range(self.V):
                perm = align_hungarian(Zhat, Zall[p])
                pt = torch.as_tensor(perm, device=DEV)
                Zs.append(Zall[p][pt]); As.append(self.A_km[p][pt]); perms.append(perm)
            self._plain = dict(Zs=Zs, As=As, Zhat=Zhat, perms=perms)
        return self._plain

    # ---- E12(b) ablation: the same graphs without anchor alignment (identity permutation)
    def plain_noalign(self):
        pl = self.plain()
        Zs, As = [], []
        for p in range(self.V):
            inv = torch.as_tensor(np.argsort(pl["perms"][p]), device=DEV)
            Zs.append(pl["Zs"][p][inv]); As.append(pl["As"][p][inv])
        return dict(Zs=Zs, As=As, Zhat=pl["Zhat"], perms=[np.arange(len(q)) for q in pl["perms"]])

    # ---- released-code preprocessing (cvspR)
    def released(self, alignPara=1e4, consistent_order=False):
        key = (alignPara, consistent_order)
        if self._rel is None or self._rel["key"] != key:
            A_std = [mapstd_anchor(A) for A in self.A_km]
            A_cat = mapstd_anchor(self.A_cat)
            Zall = anchor_graphs(self.Xs + [self.XX], A_std + [A_cat], **self.qp_kw)
            Zhat = Zall[-1]
            Zh = Zhat.double().cpu().numpy()
            S1 = Zh @ Zh.T
            Zs, As, Ts = [], [], []
            for p in range(self.V):
                Zp = Zall[p].double().cpu().numpy()
                Tm = dspfp(S1, Zp @ Zp.T, Zh @ Zp.T, alignPara)
                Tt = torch.as_tensor(Tm, device=DEV, dtype=Zall[p].dtype)
                Zs.append(Tt @ Zall[p])
                # MATLAB: AIni (d x m) * T  ->  rows: T' A ; consistent version AIni*T' -> T A
                As.append(Tt @ A_std[p] if consistent_order else Tt.T @ A_std[p])
                Ts.append(Tm)
            Zs_np = [Z.double().cpu().numpy() for Z in Zs]
            G = view_graph_released(Zs_np)
            nv = self.V
            NN = int(math.ceil(nv / 3))
            nb = np.argsort(-G, axis=0, kind="stable")[:NN, :]  # genarateNeighborhood (column-wise)
            GViewN = np.zeros((nv, NN)); gam = np.zeros(nv)
            for i in range(nv):
                gam[i] = G[:, i].sum() - G[i, i]
                for jj in range(NN):
                    GViewN[i, jj] = G[i, nb[jj, i]]
                s = np.abs(GViewN[i]).sum()
                if s > 0:
                    GViewN[i] /= s
            gam = gam / gam.sum()
            self._rel = dict(key=key, Zs=Zs, As=As, Zhat=Zhat, G=G, nb=nb, GViewN=GViewN, omega=gam, Ts=Ts)
        return self._rel


def released_anchors(prep, theta, rel):
    """anchorAug.m mix step: AMix_p = mapstd(A_p + theta sum_l w_pl mapstd(X_p Z_nb')) (mixIter = 1)."""
    out = []
    NN = rel["nb"].shape[0]
    for jj in range(prep.V):
        Am = rel["As"][jj].clone()
        for l in range(NN):
            q = int(rel["nb"][l, jj])
            Anew = mapstd_anchor(rel["Zs"][q] @ prep.Xs[jj])
            Am = Am + theta * float(rel["GViewN"][jj, l]) * Anew
        out.append(mapstd_anchor(Am))
    return out


def relT_anchor_sets(prep, opts):
    """Released pipeline with toggles (plan E12a, first half):
       init_std  : mapstd the k-means anchors before building the initial graphs (released: True)
       align     : 'dspfp' (released) | 'hungarian' (paper eq.1)
       order     : 'AT' (released A*T) | 'ATt' (consistent A*T', paper eq.2)
       viewgraph : 'ws' (released Wasserstein + order-dependent normalisation) | 'frob' (paper eq.3)
       refine    : 'released' (mapstd(A + g sum w mapstd(X Z'))) | 'paper' ((A + g sum w C(X,Z_q))/(1+g))"""
    init_std = opts.get("init_std", True); align = opts.get("align", "dspfp"); order = opts.get("order", "AT")
    vg = opts.get("viewgraph", "ws"); refine = opts.get("refine", "released"); alignPara = opts.get("alignPara", 1e4)
    key = ("relT", init_std, align, order)
    cache = prep.__dict__.setdefault("_relT", {})
    if key not in cache:
        if init_std:
            A0 = [mapstd_anchor(A) for A in prep.A_km]; Ac = mapstd_anchor(prep.A_cat)
        else:
            A0 = list(prep.A_km); Ac = prep.A_cat
        gkey = ("graphs", init_std)
        if gkey not in cache:
            cache[gkey] = anchor_graphs(prep.Xs + [prep.XX], A0 + [Ac], **prep.qp_kw)
        Zall = cache[gkey]
        Zhat = Zall[-1]
        Zh = Zhat.double().cpu().numpy(); S1 = Zh @ Zh.T
        Zs, As = [], []
        for p in range(prep.V):
            if align == "dspfp":
                Zp = Zall[p].double().cpu().numpy()
                Tm = dspfp(S1, Zp @ Zp.T, Zh @ Zp.T, alignPara)
            else:
                perm = align_hungarian(Zhat, Zall[p])
                Tm = np.zeros((prep.m, prep.m)); Tm[np.arange(prep.m), perm] = 1
            Tt = torch.as_tensor(Tm, device=DEV, dtype=Zall[p].dtype)
            Zs.append(Tt @ Zall[p])
            As.append(Tt.T @ A0[p] if order == "AT" else Tt @ A0[p])
        cache[key] = (Zs, As, Zhat)
    Zs, As, Zhat = cache[key]
    V = prep.V; NN = int(math.ceil(V / 3))
    Zs_np = [Z.double().cpu().numpy() for Z in Zs]
    if vg == "ws":
        G = view_graph_released(Zs_np)
        nb = np.argsort(-G, axis=0, kind="stable")[:NN, :]
        W = np.zeros((V, NN)); om = np.zeros(V)
        for i in range(V):
            om[i] = G[:, i].sum() - G[i, i]
            W[i] = [G[i, nb[jj, i]] for jj in range(NN)]
            if np.abs(W[i]).sum() > 0:
                W[i] /= np.abs(W[i]).sum()
        om = om / om.sum()
    else:
        S = paper_view_graph(Zs_np)
        nb = np.zeros((NN, V), dtype=np.int64); W = np.zeros((V, NN))
        for i in range(V):
            order_ = sorted([q for q in range(V) if q != i], key=lambda q: -S[i, q])[:NN]
            nb[:, i] = order_
            W[i] = [S[i, q] for q in order_]; W[i] /= W[i].sum()
        om = S.sum(0); om = om / om.sum()
    out = []
    for g in opts.get("gammas", GAMMAS):
        Am = []
        for p in range(V):
            if refine == "released":
                A = As[p].clone()
                for l in range(NN):
                    q = int(nb[l, p])
                    A = A + g * float(W[p, l]) * mapstd_anchor(Zs[q] @ prep.Xs[p])
                Am.append(mapstd_anchor(A))
            else:
                cr = sum(float(W[p, l]) * centroids(prep.Xs[p], Zs[int(nb[l, p])], fallback=As[p]) for l in range(NN))
                Am.append((As[p] + g * cr) / (1.0 + g))
        out.append((g, Am))
    return out, om, Zhat


def paper_view_graph(Zs):
    V = len(Zs)
    S = np.zeros((V, V))
    for p in range(V):
        for q in range(V):
            if p != q:
                d = float(((Zs[p] - Zs[q]) ** 2).sum())
                S[p, q] = 1.0 / max(d, 1e-12)
    return S


def family_anchor_sets(prep, family, opts=None):
    """Returns (configs, A_cfg, omega_cfg, lams, Zhat) for one family under one seed.
    configs: list of dicts describing the configuration."""
    opts = opts or {}
    V = prep.V
    lams_grid = opts.get("lambdas", LAMBDAS)
    configs, A_cfg, om_cfg, lams = [], [], [], []
    if family == "relT":
        sets, om, Zhat = relT_anchor_sets(prep, opts)
        for g, Am in sets:
            for lam in lams_grid:
                configs.append(dict(gamma=g, lam=lam)); A_cfg.append(Am); om_cfg.append(om); lams.append(lam)
        return configs, A_cfg, np.array(om_cfg), np.array(lams), Zhat
    if family == "cvspR":
        rel = prep.released(opts.get("alignPara", 1e4), opts.get("consistent_order", False))
        for g in opts.get("gammas", GAMMAS):
            Am = released_anchors(prep, g, rel)
            for lam in lams_grid:
                configs.append(dict(gamma=g, lam=lam)); A_cfg.append(Am); om_cfg.append(rel["omega"]); lams.append(lam)
        return configs, A_cfg, np.array(om_cfg), np.array(lams), rel["Zhat"]

    norm = opts.get("anchor_norm", "none")  # none | final | released | deshrink
    pl = prep.plain(std=(norm == "released"))
    if opts.get("align") == "none":  # E12(b): no alignment (only with unstandardised anchors)
        assert norm == "none"
        pl = prep.plain_noalign()
    Xs, Zs, As = prep.Xs, pl["Zs"], pl["As"]
    if family == "jade":
        opts = {**dict(src_set="all", src_w="uniform", view_w="uniform", self_term="centroid",
                       cross_term="centroid_of_avg", mix="alpha"), **opts}
    elif family == "cvspP":
        opts = {**dict(src_set="top", src_w="sim", view_w="sim", self_term="km",
                       cross_term="avg_centroids", mix="gamma"), **opts}
    # generic bridge family
    Zs_np = [Z.double().cpu().numpy() for Z in Zs]
    S = paper_view_graph(Zs_np)
    NN = int(math.ceil(V / 3))
    src = []
    for p in range(V):
        others = [q for q in range(V) if q != p]
        if opts["src_set"] == "top":
            order = sorted(others, key=lambda q: -S[p, q])  # most similar first (stable for ties)
            sel = order[:NN]
        else:
            sel = others
        if opts["src_w"] == "sim":
            w = np.array([S[p, q] for q in sel]); w = w / w.sum()
        elif opts["src_w"] == "given_matrix":
            w = np.array([opts["src_w_matrix"][p, q] for q in sel], dtype=float) + 1e-12; w = w / w.sum()
        elif opts["src_w"] == "given":
            w = np.array([opts["src_weights"][q] for q in sel], dtype=float); w = w / w.sum()
        else:
            w = np.ones(len(sel)) / len(sel)
        src.append((sel, w))
    if opts["view_w"] == "sim":
        om = S.sum(0); om = om / om.sum()
    elif opts["view_w"] == "given":
        om = np.asarray(opts["view_weights"], dtype=float); om = om / om.sum()
    else:
        om = np.ones(V) / V
    selfA, crossA = [], []
    for p in range(V):
        X = Xs[p]
        if opts["self_term"] == "km":
            selfA.append(As[p])
        else:
            selfA.append(centroids(X, Zs[p], fallback=As[p]))
        sel, w = src[p]
        if opts["cross_term"] == "avg_centroids":
            cr = sum(float(wq) * centroids(X, Zs[q], fallback=As[p]) for q, wq in zip(sel, w))
        elif opts["src_w"] == "entropy":  # per-sample source weights softmax(-H_qi / tau) (HAMC-style)
            tau = float(opts.get("tau", 1.0))
            H = torch.stack([-(Zs[q] * torch.log(Zs[q].clamp_min(1e-12))).sum(0) for q in sel])  # (|sel|, n)
            Wt = torch.softmax(-H / tau, dim=0)
            Zbar = sum(Wt[i].unsqueeze(0) * Zs[q] for i, q in enumerate(sel))
            cr = centroids(X, Zbar, fallback=As[p])
        else:
            Zbar = sum(float(wq) * Zs[q] for q, wq in zip(sel, w))
            cr = centroids(X, Zbar, fallback=As[p])
        crossA.append(cr)
    if opts["mix"] == "gamma":
        mixes = [(g, g / (1.0 + g)) for g in opts.get("gammas", GAMMAS)]
        key = "gamma"
    else:
        mixes = [(a, a) for a in opts.get("alphas", ALPHAS)]
        key = "alpha"
    if norm == "deshrink":  # rescale cross-teacher anchors feature-wise to the self-teacher spread
        for p in range(V):
            mu_c = crossA[p].mean(0, keepdim=True)
            sd_c = crossA[p].std(0, keepdim=True); sd_s = selfA[p].std(0, keepdim=True)
            g = torch.where(sd_c > 1e-12, sd_s / sd_c.clamp_min(1e-12), torch.ones_like(sd_c))
            crossA[p] = mu_c + (crossA[p] - mu_c) * g
    for val, a in mixes:
        Am = [(1 - a) * selfA[p] + a * crossA[p] for p in range(V)]
        if norm in ("final", "released"):
            Am = [mapstd_anchor(A) for A in Am]
        for lam in lams_grid:
            configs.append({key: val, "lam": lam}); A_cfg.append(Am); om_cfg.append(om); lams.append(lam)
    return configs, A_cfg, np.array(om_cfg), np.array(lams), pl["Zhat"]


# named variants of the dual-teacher family (anchor normalisation, plan E12 a')
FAMILY_ALIASES = {
    "jadeS": ("jade", {"anchor_norm": "released"}),   # mapstd'ed initial anchors + mapstd'ed mixed anchors
    "jadeF": ("jade", {"anchor_norm": "final"}),      # only the mixed anchors are mapstd'ed
    "jadeD": ("jade", {"anchor_norm": "deshrink"}),   # cross-teacher spread restored to the self-teacher level
    "jadeNA": ("jade", {"align": "none"}),            # E12(b): dual-teacher family without anchor alignment
    # bridge, second half (paper-formula CVSP -> dual-teacher family), one change at a time, cumulative
    "B0": ("cvspP", {}),
    "B1": ("cvspP", {"src_set": "all"}),
    "B2": ("cvspP", {"src_set": "all", "src_w": "uniform"}),
    "B3": ("cvspP", {"src_set": "all", "src_w": "uniform", "view_w": "uniform"}),
    "B4": ("cvspP", {"src_set": "all", "src_w": "uniform", "view_w": "uniform", "self_term": "centroid"}),
    "B5": ("jade", {}),
    # bridge, first half (released code -> paper formulas), each toggle individually from the released code
    "R0": ("relT", {}),
    "Ta": ("relT", {"align": "hungarian"}),
    "To": ("relT", {"order": "ATt"}),
    "Tr": ("relT", {"refine": "paper"}),
    "Tv": ("relT", {"viewgraph": "frob"}),
    "Ti": ("relT", {"init_std": False}),
    "Tall": ("relT", {"align": "hungarian", "order": "ATt", "refine": "paper", "viewgraph": "frob", "init_std": False}),
    "Tkeep_r": ("relT", {"align": "hungarian", "order": "ATt", "viewgraph": "frob", "init_std": False}),  # all but refinement
    # E3: alignment only, no refinement (gamma = 0), for the per-seed refinement gain
    "R_noref": ("relT", {"gammas": [0.0]}),
    "P_noref": ("cvspP", {"gammas": [0.0]}),
}


def run_family(prep, family, opts=None, n_init=10, want_U=True, gen_seed=None):
    if family in FAMILY_ALIASES:
        base, extra = FAMILY_ALIASES[family]
        family, opts = base, {**extra, **(opts or {})}
    configs, A_cfg, om_cfg, lams, Zhat = family_anchor_sets(prep, family, opts)
    Zc, it = consensus_graphs(prep.Xs, A_cfg, om_cfg, Zhat, lams, **prep.qp_kw)
    U = spectral_embed(Zc, prep.k)
    gen = torch.Generator(device=DEV).manual_seed(int(prep.seed if gen_seed is None else gen_seed) + 7919)
    L = partition(U, prep.k, n_init=n_init, gen=gen)
    R = recon_errors_batched(prep.Xs, A_cfg, om_cfg, Zc)
    return dict(configs=configs, L=L.cpu().numpy().astype(np.int16), U=U if want_U else None, R=R,
                iters=it, Z=Zc, A=A_cfg, omega=om_cfg, lams=lams, Zhat=Zhat)


def view_partitions(prep, n_init=10):
    pl = prep.plain()
    Zs = torch.stack(pl["Zs"] + [pl["Zhat"]])
    U = spectral_embed(Zs, prep.k)
    gen = torch.Generator(device=DEV).manual_seed(int(prep.seed) + 104729)
    L = partition(U, prep.k, n_init=n_init, gen=gen).cpu().numpy().astype(np.int16)
    return L[:-1], L[-1]


def paper_protocol_eval(U, y, k, runs=50, reps=3, seed=0):
    """Official myNMIACCwithmean: row-normalise U, 50 x litekmeans(3 replicates), mean/std of metrics."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    Un = rownorm(U)
    labs = kmeans(Un.unsqueeze(0).expand(runs, *Un.shape).contiguous(), k, n_init=reps, gen=gen)
    res = np.array([metrics(y, l) for l in labs.cpu().numpy()])
    return res.mean(0), res.std(0)
