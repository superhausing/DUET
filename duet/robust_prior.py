"""Numerically total adaptive-neighbour prior for new applications.

The historical DUET model remains available unchanged for exact reproduction.
This utility handles the one-anchor and equal-distance cases explicitly.
"""
import torch


def local_prior(X, A, s=10):
    if A.ndim != 2 or X.ndim != 2 or X.shape[1] != A.shape[1]:
        raise ValueError('X and A must be matrices with the same feature dimension')
    if len(A) < 1 or s < 1:
        raise ValueError('At least one anchor and a positive neighbour count are required')
    if len(A) == 1:
        return X.new_ones((1, len(X)), dtype=torch.float32)
    s = min(int(s), len(A) - 1)
    distances = torch.cdist(X.float(), A.float()).square()
    values, indices = torch.topk(distances, s + 1, dim=1, largest=False)
    numerator = (values[:, s:s+1] - values[:, :s]).clamp_min(0)
    denominator = numerator.sum(1, keepdim=True)
    weights = torch.where(denominator > 1e-12,
                          numerator / denominator.clamp_min(1e-12),
                          torch.full_like(numerator, 1.0 / s))
    graph = X.new_zeros((len(X), len(A)), dtype=torch.float32)
    graph.scatter_(1, indices[:, :s], weights)
    return graph.T.contiguous()
