"""Numerical primitives (PyTorch, GPU if available): clustering metrics, batched Lloyd k-means,
FISTA for simplex-constrained QPs, anchor graphs, spectral embedding, centroids, anchor alignment.

Conventions: rows are samples or anchors. X: (n, d); anchors A: (m, d); anchor graph Z: (m, n), every column on the
probability simplex."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FDT = torch.float32


def T(x, dtype=None):
    """numpy -> torch tensor on the default device (float32 unless given)."""
    return torch.as_tensor(np.asarray(x), dtype=dtype or FDT, device=DEV)


# ------------------------------------------------------------------------------------------------ metrics
def _relabel(a):
    _, a = np.unique(np.asarray(a).ravel(), return_inverse=True)
    return a


def contingency(a, b):
    a = _relabel(a); b = _relabel(b)
    ka, kb = a.max() + 1, b.max() + 1
    return np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(np.float64)


def nmi(a, b):
    """Normalised mutual information, arithmetic normalisation 2I / (H(a) + H(b))."""
    C = contingency(a, b); n = C.sum()
    pa = C.sum(1) / n; pb = C.sum(0) / n
    ha = -np.sum(pa[pa > 0] * np.log(pa[pa > 0])); hb = -np.sum(pb[pb > 0] * np.log(pb[pb > 0]))
    nz = C > 0; pij = C[nz] / n
    mi = np.sum(pij * (np.log(pij) - np.log(np.outer(pa, pb)[nz])))
    if ha + hb <= 0:
        return 1.0 if ha == hb else 0.0
    return float(max(0.0, 2 * mi / (ha + hb)))


def ari(a, b):
    C = contingency(a, b); n = C.sum()
    comb = lambda x: x * (x - 1) / 2
    sij = comb(C).sum(); si = comb(C.sum(1)).sum(); sj = comb(C.sum(0)).sum()
    exp = si * sj / comb(n); mx = 0.5 * (si + sj)
    return 0.0 if mx == exp else float((sij - exp) / (mx - exp))


def acc(y, p):
    """Clustering accuracy under the best one-to-one matching (Hungarian)."""
    C = contingency(p, y)
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].sum() / C.sum())


def metrics(y, p):
    """(ACC, NMI, ARI) in [0, 1]."""
    return acc(y, p), nmi(y, p), ari(y, p)


# ------------------------------------------------------------------------------------------------ k-means
def kmeans(X, k, n_init=10, max_iter=100, gen=None, return_centers=False):
    """Lloyd k-means with random-sample initialisation and empty-cluster repair (farthest points), batched over
    replicates; returns the labels (and centres) of the replicate with the lowest within-cluster sum of squares."""
    squeeze = X.dim() == 2
    if squeeze:
        X = X.unsqueeze(0)
    Bb, n, d = X.shape; R = n_init; k = int(k)
    if gen is None:
        gen = torch.Generator(device=DEV).manual_seed(0)
    xx = (X * X).sum(-1)
    idx = torch.rand((Bb, R, n), generator=gen, device=DEV).topk(k, dim=-1).indices
    C = torch.gather(X.unsqueeze(1).expand(Bb, R, n, d), 2, idx.unsqueeze(-1).expand(Bb, R, k, d)).clone()
    last = None
    for _ in range(max_iter):
        cc = (C * C).sum(-1)
        D = cc.unsqueeze(2) - 2 * torch.einsum("bnd,brkd->brnk", X, C)
        val, lab = D.min(-1)
        cnt = torch.zeros((Bb, R, k), device=DEV, dtype=X.dtype).scatter_add_(2, lab, torch.ones_like(val))
        miss = cnt == 0
        if miss.any():
            for b, r in torch.nonzero(miss.any(-1)).tolist():
                mc = torch.nonzero(miss[b, r]).flatten()
                order = torch.argsort(val[b, r] + xx[b], descending=True)[: mc.numel()]
                lab[b, r, order] = mc
            cnt = torch.zeros((Bb, R, k), device=DEV, dtype=X.dtype).scatter_add_(2, lab, torch.ones_like(val))
        oh = torch.zeros((Bb, R, n, k), device=DEV, dtype=X.dtype).scatter_(3, lab.unsqueeze(-1), 1.0)
        C = torch.einsum("brnk,bnd->brkd", oh, X) / cnt.clamp_min(1).unsqueeze(-1)
        del oh
        if last is not None and torch.equal(lab, last):
            break
        last = lab
    cc = (C * C).sum(-1)
    D = (cc.unsqueeze(2) - 2 * torch.einsum("bnd,brkd->brnk", X, C) + xx[:, None, :, None]).clamp_min(0)
    val, lab = D.min(-1)
    best = val.sum(-1).argmin(-1); ar = torch.arange(Bb, device=DEV)
    labels, centers = lab[ar, best], C[ar, best]
    if squeeze:
        labels, centers = labels[0], centers[0]
    return (labels, centers) if return_centers else labels


# ------------------------------------------------------------------------------------------------ simplex QP
def proj_simplex(V, dim):
    """Euclidean projection of every slice along `dim` onto the probability simplex."""
    u, _ = torch.sort(V, dim=dim, descending=True)
    css = u.cumsum(dim) - 1; m = V.shape[dim]
    shape = [1] * V.dim(); shape[dim] = m
    ind = torch.arange(1, m + 1, device=V.device, dtype=V.dtype).view(shape)
    rho = ((u - css / ind) > 0).sum(dim, keepdim=True).clamp_min(1)
    theta = torch.gather(css, dim, rho - 1) / rho.to(V.dtype)
    return torch.clamp(V - theta, min=0)


def qp_simplex(H, F, Z0=None, max_iter=3000, tol=1e-6, check=10, history=None):
    """Batched FISTA with per-column adaptive restart for  min_z 0.5 z'Hz + f'z  s.t. z >= 0, 1'z = 1  (one column of F
    per problem). H: (B, m, m) symmetric PSD, F: (B, m, n). If `history` is a list, the objective value (summed over
    columns) is appended every `check` iterations. Returns Z (B, m, n) and the number of iterations."""
    Bb, m, n = F.shape
    L = torch.linalg.eigvalsh(H.double())[..., -1].clamp_min(1e-12).to(F.dtype)
    step = (1.0 / L).view(Bb, 1, 1)
    Z = torch.full((Bb, m, n), 1.0 / m, device=F.device, dtype=F.dtype) if Z0 is None else Z0.clone()
    Y = Z.clone(); t = torch.ones((Bb, 1, n), device=F.device, dtype=F.dtype); it = 0
    for it in range(1, max_iter + 1):
        Zn = proj_simplex(Y - step * (torch.bmm(H, Y) + F), dim=1)
        restart = ((Y - Zn) * (Zn - Z)).sum(1, keepdim=True) > 0
        tn = torch.where(restart, torch.ones_like(t), (1 + torch.sqrt(1 + 4 * t * t)) / 2)
        beta = torch.where(restart, torch.zeros_like(t), (t - 1) / tn)
        Y = Zn + beta * (Zn - Z)
        if it % check == 0:
            if history is not None:
                history.append(float((0.5 * (Zn * torch.bmm(H, Zn)).sum() + (F * Zn).sum()).item()))
            if (Zn - Z).abs().amax() < tol:
                Z = Zn
                break
        Z, t = Zn, tn
    return Z, it


def anchor_graphs(Xs, As, **kw):
    """Z_p = argmin ||X_p' - A_p' Z||^2 over simplex columns, for every (X_p, A_p) pair (batched)."""
    H = torch.stack([2 * A @ A.T for A in As]); F = torch.stack([-2 * A @ X.T for X, A in zip(Xs, As)])
    Z, _ = qp_simplex(H, F, **kw)
    return [Z[i] for i in range(len(As))]


def consensus_graph(Xs, Ds, w, Zhat, lam, **kw):
    """Z = argmin sum_p w_p ||X_p' - D_p' Z||^2 + lam ||Z - Zhat||^2 over simplex columns."""
    m = Zhat.shape[0]
    H = 2 * lam * torch.eye(m, device=DEV, dtype=Zhat.dtype); F = -2 * lam * Zhat
    for X, D, wp in zip(Xs, Ds, w):
        H = H + 2 * float(wp) * (D @ D.T); F = F - 2 * float(wp) * (D @ X.T)
    Z, _ = qp_simplex((0.5 * (H + H.T)).unsqueeze(0), F.unsqueeze(0), **kw)
    return Z[0]


# ------------------------------------------------------------------------------------------------ embeddings
def spectral_embed(Z, k):
    """Top-k left singular vectors of Z' (via the eigen-decomposition of Z Z'). Z: (m, n) -> (n, k)."""
    Zd = Z.double(); G = Zd @ Zd.T; G = 0.5 * (G + G.T)
    ev, V = torch.linalg.eigh(G)
    ev = ev.flip(-1)[:k]; V = V.flip(-1)[:, :k]
    keep = ev > 1e-10 * ev[:1].clamp_min(1e-300)
    inv = torch.where(keep, 1.0 / torch.sqrt(ev.clamp_min(1e-300)), torch.zeros_like(ev))
    U = (Zd.T @ V) * inv.unsqueeze(0)
    if U.shape[-1] < k:
        U = torch.cat([U, U.new_zeros(U.shape[0], k - U.shape[-1])], -1)
    return U.to(Z.dtype)


def rownorm(U):
    nr = torch.linalg.norm(U, dim=-1, keepdim=True)
    return U / torch.where(nr > 0, nr, torch.ones_like(nr))


def centroids(X, Z, fallback=None):
    """Mass-normalised centroids diag(Z 1)^-1 Z X; anchors without mass keep `fallback`."""
    mass = Z.sum(1, keepdim=True)
    C = (Z @ X) / mass.clamp_min(1e-12)
    if fallback is not None:
        C = torch.where((mass <= 1e-10).expand_as(C), fallback, C)
    return C


def align_hungarian(Zref, Z):
    """Row permutation of Z that maximises tr(P Z Zref'): aligned row j = Z[perm[j]]."""
    K = (Zref.double() @ Z.double().T).cpu().numpy()
    r, c = linear_sum_assignment(-K)
    perm = np.empty(len(r), dtype=np.int64); perm[r] = c
    return perm
