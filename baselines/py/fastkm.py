"""Seed-batched version of core.kmeans (the user's litekmeans-style GPU k-means).

kmeans_init() is a copy of core.kmeans whose only change is that the initial samples are passed in
(init_idx) instead of being drawn inside, and that replicates can be grouped (best replicate per group).
init_for_seeds() draws, for every seed, exactly the indices core.kmeans would draw with a generator seeded
with that seed (torch.rand((B, R, n)).topk(k)), so batching several seeds gives the same result as calling
core.kmeans seed by seed (up to floating-point reduction order). Every seed's result therefore depends only
on its own seed, not on how seeds are chunked.
"""
import os
WS = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."]*2)))
import sys
sys.path.insert(0, os.path.join(WS, "baselines", "legacy"))
import torch
import core

DEV = core.DEV


def init_for_seeds(seeds, n, k, R=10, B=1, offset=0):
    """-> (len(seeds), B, R, k) long: per seed s the indices core.kmeans(gen.manual_seed(s + offset)) draws for a
    batch of B problems with R replicates."""
    out = []
    for s in seeds:
        gen = torch.Generator(device=DEV).manual_seed(int(s) + int(offset))
        out.append(torch.rand((B, R, n), generator=gen, device=DEV).topk(int(k), dim=-1).indices)
    return torch.stack(out)


def kmeans_init(X, k, init_idx, max_iter=100, groups=1):
    """X: (B, n, d); init_idx: (B, G*R, k) sample indices; returns labels (B, G, n) and centres (B, G, k, d) of
    the replicate with the lowest sumD inside each group of R consecutive replicates."""
    Bb, n, d = X.shape
    RR = init_idx.shape[1]
    R = RR // groups
    k = int(k)
    xx = (X * X).sum(-1)
    idx = init_idx
    C = torch.gather(X.unsqueeze(1).expand(Bb, RR, n, d), 2, idx.unsqueeze(-1).expand(Bb, RR, k, d)).clone()
    last = None
    for it in range(max_iter):
        cc = (C * C).sum(-1)
        D = cc.unsqueeze(2) - 2 * torch.einsum("bnd,brkd->brnk", X, C)
        val, lab = D.min(-1)
        cnt = torch.zeros((Bb, RR, k), device=DEV, dtype=X.dtype).scatter_add_(2, lab, torch.ones_like(val))
        miss = cnt == 0
        if miss.any():
            for b, r in torch.nonzero(miss.any(-1)).tolist():
                mc = torch.nonzero(miss[b, r]).flatten()
                order = torch.argsort(val[b, r] + xx[b], descending=True)[: mc.numel()]
                lab[b, r, order] = mc
            cnt = torch.zeros((Bb, RR, k), device=DEV, dtype=X.dtype).scatter_add_(2, lab, torch.ones_like(val))
        oh = torch.zeros((Bb, RR, n, k), device=DEV, dtype=X.dtype).scatter_(3, lab.unsqueeze(-1), 1.0)
        S = torch.einsum("brnk,bnd->brkd", oh, X)
        del oh
        C = S / cnt.clamp_min(1).unsqueeze(-1)
        if last is not None and torch.equal(lab, last):
            break
        last = lab
    cc = (C * C).sum(-1)
    D = (cc.unsqueeze(2) - 2 * torch.einsum("bnd,brkd->brnk", X, C) + xx[:, None, :, None]).clamp_min(0)
    val, lab = D.min(-1)
    sumD = val.sum(-1).view(Bb, groups, R)
    best = sumD.argmin(-1)  # (B, G)
    ar_b = torch.arange(Bb, device=DEV)[:, None]
    ar_g = torch.arange(groups, device=DEV)[None, :]
    labels = lab.view(Bb, groups, R, n)[ar_b, ar_g, best]
    centers = C.view(Bb, groups, R, k, d)[ar_b, ar_g, best]
    return labels, centers


def anchors_for_seeds(X, m, seeds, R=10, max_iter=100, mem_bytes=1.5e9):
    """k-means anchors of ONE view for several seeds at once: (S, m, d). Same as calling
    core.kmeans(X, m, n_init=R, gen=Generator().manual_seed(s), return_centers=True) for every seed s.
    Seeds are processed in groups so that the (R*S, m, d) centre / sum tensors stay below ~mem_bytes."""
    n, d = X.shape
    per_seed = R * max(m * d, n * m) * X.element_size() * 3
    g = int(max(1, min(len(seeds), mem_bytes // max(per_seed, 1))))
    out = []
    for i in range(0, len(seeds), g):
        sd = seeds[i:i + g]
        init = init_for_seeds(sd, n, m, R=R, B=1)[:, 0]  # (S, R, m)
        S = len(sd)
        _, C = kmeans_init(X.unsqueeze(0), m, init.reshape(1, S * R, m), max_iter=max_iter, groups=S)
        out.append(C[0])
    return torch.cat(out, 0)  # (S, m, d)


def kmeans_per_seed(Xb, k, seeds, offset, R=10, max_iter=100, B_per_seed=1):
    """Batched final k-means: Xb (S*B_per_seed, n, d), seed s owns rows [i*B, (i+1)*B). Equivalent to
    core.kmeans(Xb[i*B:(i+1)*B], k, n_init=R, gen=Generator().manual_seed(s + offset)) per seed."""
    n = Xb.shape[1]
    init = init_for_seeds(seeds, n, k, R=R, B=B_per_seed, offset=offset)  # (S, B, R, k)
    init = init.reshape(len(seeds) * B_per_seed, R, k)
    lab, _ = kmeans_init(Xb, k, init, max_iter=max_iter, groups=1)
    return lab[:, 0]  # (S*B, n)
