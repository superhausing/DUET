"""co-EM multi-view k-means (Bickel & Scheffer, "Multi-View Clustering", ICDM 2004), GPU implementation.

Algorithm (their multi-view EM / multi-view spherical k-means, generalised from 2 to V views by cycling):
  init : k random samples of the start view (= last view) as concept vectors; E-step in the start view.
  loop : for v = 1..V (cyclically): M-step in view v from the assignment of the PREVIOUS view's E-step,
         then E-step in view v (nearest concept vector in view v).  For V = 2 this is exactly the
         alternation "M-step in one view, E-step in the other".
  stop : after every full cycle the per-view objective (spherical: sum of cosines to the assigned concept
         vectors; Euclidean: minus the SSE) is recorded; stop when no view reached a new maximum for
         `nthresh` cycles (B&S terminate when the objective stops improving; R package `mvc`: nthresh),
         when the assignments of all views are unchanged over a full cycle (fixed point), or after max_cycles.
  final: B&S "consensus means": per cluster and view, the mean of the instances on which ALL views' last
         E-steps agree (fallback: the last E-step of the view, if a cluster has no agreeing instance);
         every instance goes to the cluster with the minimal sum over views of the angle (spherical) or of
         the squared distance / d_v (Euclidean; z-scored features so every view has total variance d_v).
  restarts: n_init random initialisations; the one with the best final consensus objective (label-free).
Variants (the "grid"; no other hyperparameters exist):
  sph_z  : per-feature z-score (data.standardize), unit-length rows, cosine        <- protocol-L default
  sph_raw: raw features, unit-length rows, cosine (B&S's text setting)
  euc_z  : per-feature z-score, Euclidean k-means
"""
import os
WS = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."]*2)))
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(WS, "baselines", "legacy")); sys.path.insert(0, (WS + "/baselines/py"))
import numpy as np
import torch
import core, data, common

VARIANTS = ["sph_z", "sph_raw", "euc_z"]


def prep(Xs_np, variant):
    out = []
    for X in Xs_np:
        Z = data.standardize(X) if variant in ("sph_z", "euc_z") else X.astype(np.float64)
        if variant.startswith("sph"):
            nr = np.linalg.norm(Z, axis=1, keepdims=True)
            Z = Z / np.where(nr > 0, nr, 1.0)
        out.append(torch.as_tensor(Z, dtype=torch.float32, device=core.DEV))
    return out


def _scores(X, C, spherical):
    """X (n,d), C (R,k,d) -> (R,n,k) similarity (higher = closer)."""
    if spherical:
        return torch.einsum("nd,rkd->rnk", X, C)
    cc = (C * C).sum(-1)  # (R,k)
    return -(cc.unsqueeze(1) - 2 * torch.einsum("nd,rkd->rnk", X, C) + (X * X).sum(-1)[None, :, None])


def _estep(X, C, spherical, k):
    S = _scores(X, C, spherical)
    val, lab = S.max(-1)  # (R,n)
    # empty-cluster repair (litekmeans style): worst-fitting points take the missing clusters
    R, n = lab.shape
    cnt = torch.zeros((R, k), device=X.device).scatter_add_(1, lab, torch.ones_like(val))
    miss = cnt == 0
    if miss.any():  # vectorised version of: for every restart r, miss = sorted missing ids,
        nm = miss.sum(1)  # order = argsort(val[r])[:len(miss)], lab[r, order] = miss
        rows_r = torch.nonzero(nm > 0).flatten()
        order = torch.argsort(val[rows_r], dim=1)[:, :k]  # worst-fitting points first
        miss_sorted = torch.argsort((~miss[rows_r]).to(torch.int8), dim=1, stable=True)  # missing ids first, ascending
        valid = torch.arange(k, device=X.device)[None, :] < nm[rows_r][:, None]
        rr = rows_r[:, None].expand(-1, k)[valid]
        cc = order[valid]
        vv = miss_sorted[valid]
        lab[rr, cc] = vv
        val[rr, cc] = S[rr, cc, vv]
    return lab, val


def _mstep(X, lab, k, spherical):
    R, n = lab.shape
    oh = torch.zeros((R, n, k), device=X.device).scatter_(2, lab.unsqueeze(-1), 1.0)
    Ssum = torch.einsum("rnk,nd->rkd", oh, X)
    cnt = oh.sum(1)  # (R,k)
    if spherical:
        nr = torch.linalg.norm(Ssum, dim=-1, keepdim=True)
        C = Ssum / torch.where(nr > 0, nr, torch.ones_like(nr))
    else:
        C = Ssum / cnt.clamp_min(1).unsqueeze(-1)
    return C


def init_indices(n, k, seeds, n_init):
    """Per-seed random initial concept vectors (indices of k distinct samples of the start view)."""
    out = []
    for s in seeds:
        gen = torch.Generator(device=core.DEV).manual_seed(int(s))
        out.append(torch.rand((n_init, n), generator=gen, device=core.DEV).topk(k, dim=-1).indices)
    return torch.stack(out)  # (S, R, k)


def coem(Xs, k, init_idx, spherical, max_cycles=100, nthresh=5):
    """Batched over seeds and restarts: init_idx (S, R, k). Returns labels (S, n) and info per seed.
    Every (seed, restart) evolves independently, so results do not depend on the batch composition."""
    V = len(Xs); n = Xs[0].shape[0]
    S_, R0, _ = init_idx.shape
    R = S_ * R0
    start = V - 1
    C0 = Xs[start][init_idx.reshape(R, k)]  # (R,k,d)
    lab, _ = _estep(Xs[start], C0, spherical, k)
    labs = [None] * V
    best = torch.full((R, V), -float("inf"), device=core.DEV)
    since = torch.zeros((R,), device=core.DEV)
    active = torch.ones((R,), dtype=torch.bool, device=core.DEV)
    ncyc = torch.zeros((R,), device=core.DEV)
    prev_cycle = None
    for cyc in range(max_cycles):
        objs = []
        ncyc = ncyc + active.float()
        for v in range(V):
            C = _mstep(Xs[v], lab, k, spherical)
            new_lab, val = _estep(Xs[v], C, spherical, k)
            if labs[v] is not None:  # frozen (terminated) restarts keep their state
                new_lab = torch.where(active.unsqueeze(1), new_lab, labs[v])
            lab = new_lab
            labs[v] = lab
            objs.append(val.sum(1))
        objs = torch.stack(objs, 1)  # (R,V)
        improved = (objs > best + 1e-6 * best.abs().clamp_min(1)).any(1)
        best = torch.maximum(best, objs)
        since = torch.where(improved, torch.zeros_like(since), since + 1)
        cur = torch.stack(labs, 0)  # (V,R,n)
        fixed = (cur == prev_cycle).all(0).all(-1) if prev_cycle is not None else torch.zeros_like(active)
        prev_cycle = cur.clone()
        active = active & ~(fixed | (since >= nthresh))
        if not active.any():
            break
    # consensus means (instances on which all views agree), final sum-of-angles / distances assignment
    cur = torch.stack(labs, 0)  # (V,R,n)
    agree = (cur == cur[0:1]).all(0)  # (R,n)
    oh_agree = torch.zeros((R, n, k), device=core.DEV).scatter_(2, cur[0].unsqueeze(-1), 1.0) * agree.unsqueeze(-1)
    cnt = oh_agree.sum(1)  # (R,k)
    use_fb = (cnt == 0).unsqueeze(1)
    final = 0
    for v in range(V):
        oh_fb = torch.zeros((R, n, k), device=core.DEV).scatter_(2, cur[v].unsqueeze(-1), 1.0)
        oh = torch.where(use_fb, oh_fb, oh_agree)
        Ssum = torch.einsum("rnk,nd->rkd", oh, Xs[v])
        if spherical:
            nr = torch.linalg.norm(Ssum, dim=-1, keepdim=True)
            Cv = Ssum / torch.where(nr > 0, nr, torch.ones_like(nr))
            cos = torch.einsum("nd,rkd->rnk", Xs[v], Cv).clamp(-1, 1)
            final = final - torch.arccos(cos)  # minus angle
        else:
            Cv = Ssum / oh.sum(1).clamp_min(1).unsqueeze(-1)
            final = final + _scores(Xs[v], Cv, False) / Xs[v].shape[1]
        del oh, oh_fb, Ssum
    val, flab = final.max(-1)  # (R,n)
    obj = val.sum(1).view(S_, R0)
    r = obj.argmax(1)  # (S,)
    ar = torch.arange(S_, device=core.DEV)
    labels = flab.view(S_, R0, n)[ar, r]
    info = dict(cycles=ncyc.view(S_, R0)[ar, r].cpu().numpy(), agree=agree.float().mean(1).view(S_, R0)[ar, r].cpu().numpy())
    return labels, info


def run_dataset(name, seeds, verbose=True, chunk=20, n_init=10):
    Xs_np, y = data.load(name)
    k = int(y.max()) + 1; n = len(y)
    chunk = int(max(1, min(chunk, 3e8 // (n * k * n_init * 4))))  # keep (seeds*restarts, n, k) tensors ~<= 300 MB
    configs = [dict(variant=v) for v in VARIANTS]
    L = np.zeros((len(seeds), len(configs), n), dtype=np.int16)
    T = np.zeros((len(seeds), len(configs)))
    CYC = np.zeros((len(seeds), len(configs)))
    for ci, cfg in enumerate(configs):
        Xs = prep(Xs_np, cfg["variant"])
        sph = cfg["variant"].startswith("sph")
        for c0 in range(0, len(seeds), chunk):
            idx = list(range(c0, min(len(seeds), c0 + chunk)))
            torch.cuda.synchronize(); t0 = time.time()
            init = init_indices(n, k, [seeds[i] for i in idx], n_init)
            lab, info = coem(Xs, k, init, sph)
            torch.cuda.synchronize()
            T[idx, ci] = (time.time() - t0) / len(idx)
            L[idx, ci] = lab.cpu().numpy()
            CYC[idx, ci] = info["cycles"]
        del Xs
    torch.cuda.empty_cache()
    if verbose:
        print(f"[coem] {name}: amortised time/run {T.mean():.3f}s, mean cycles {CYC.mean():.1f}", flush=True)
    return dict(L=L, T=T, configs=configs, k=k, n=n, cycles=CYC)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--O_seed", type=int, default=5489)
    ap.add_argument("--force", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(2)
    for name in args.data:
        common.check_dev(name)
        fn = f"{common.CACHE}/coem/{name}.npz"
        if os.path.exists(fn) and not args.force:
            print("skip", fn); continue
        seeds = list(range(args.seeds))
        r = run_dataset(name, seeds)
        common.save_cache("coem", name, r["L"], r["configs"], seeds, r["T"], default_config=0, k=r["k"],
                          note="co-EM multi-view k-means (Bickel & Scheffer 2004), own GPU implementation; "
                               "variants sph_z (default) / sph_raw / euc_z; 10 restarts chosen by consensus objective",
                          extra=dict(cycles=r["cycles"]))
        rO = run_dataset(name, [args.O_seed], verbose=False)
        common.save_cache("coem", name, rO["L"], rO["configs"], [args.O_seed], rO["T"], default_config=0, k=rO["k"],
                          suffix="_O", note="protocol O: fixed seed 5489, grid = the 3 variants")
        print("[coem] saved", fn, flush=True)
