"""Graph components: local (adaptive-neighbour) anchor prior, kNN feature smoothing, given-graph smoothing."""
import numpy as np
import torch
from .ops import DEV


def local_prior(X, A, s):
    """Adaptive-neighbour anchor graph (Nie et al.): every sample is linked to its s nearest anchors with weights
    (d_{s+1} - d_j) / (s d_{s+1} - sum_{j<=s} d_j). X (n, d), A (m, d) -> Zhat (m, n), columns on the simplex."""
    D = torch.cdist(X.float(), A.float()) ** 2
    s = min(s, A.shape[0] - 1)
    v, idx = torch.topk(D, s + 1, dim=1, largest=False)
    ds1 = v[:, s:s + 1]
    W = (ds1 - v[:, :s]).clamp_min(0) / (s * ds1 - v[:, :s].sum(1, keepdim=True)).clamp_min(1e-12)
    W = torch.where(torch.isfinite(W), W, torch.full_like(W, 1.0 / s))
    W = W / W.sum(1, keepdim=True).clamp_min(1e-12)
    Z = torch.zeros(X.shape[0], A.shape[0], device=X.device, dtype=torch.float32)
    Z.scatter_(1, idx[:, :s], W)
    return Z.T.contiguous()


def knn_smooth(Xs, knn=10):
    """X_p <- (X_p + S X_p) / 2, S = row-normalised kNN graph (self included) of the concatenated views."""
    XX = torch.cat(Xs, 1).float(); n = XX.shape[0]
    idx = torch.cat([torch.topk(torch.cdist(XX[i:i + 2048], XX), knn + 1, dim=1, largest=False)[1] for i in range(0, n, 2048)])
    return [0.5 * (X + X[idx].mean(1)) for X in Xs]


def given_graph(views):
    """Sparse graph supplied with the data: the mean of all n x n non-negative views of density < 0.1, binarised,
    symmetrised, with self-loops, row-normalised. None if the dataset has no such view."""
    gv = [np.asarray(X) for X in views if X.shape[0] == X.shape[1] and (np.asarray(X) >= 0).all() and (np.asarray(X) != 0).mean() < 0.1]
    if not gv:
        return None
    A = sum(torch.as_tensor(g, dtype=torch.float32, device=DEV) for g in gv) / len(gv)
    A = (A > 0).float(); A = ((A + A.T + torch.eye(A.shape[0], device=DEV)) > 0).float()
    return A / A.sum(1, keepdim=True)


def graph_smooth(Xs, S):
    """X_p <- (X_p + S X_p) / 2 with a given row-normalised graph S."""
    return [(0.5 * (X.float() + S @ X.float())).to(X.dtype) for X in Xs]
