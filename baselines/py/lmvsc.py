"""LMVSC (Kang et al., AAAI 2020) -- Python/GPU port of the official sckangz/LMVSC code (lmv.m, runlmv.m).

Official pipeline (no preprocessing: RAW features):
  for every view p: H_p = litekmeans(X_p, m, MaxIter 100, Replicates 10) centres, rand('twister',5489) reset per view
  for every view p and sample i: z_i = argmin 0.5 z'(2 alpha I + 2 H_p H_p') z - 2 x_i' H_p' z  s.t. z >= 0, 1'z = 1
                                    (quadprog; = ||x_i - H_p' z||^2 + alpha ||z||^2 up to a constant)
  Sbar = [S_1; ...; S_V] / sqrt(V)            ((V m) x n)
  U = top-k left singular vectors of Sbar' (mySVD), labels = litekmeans(U, k, MaxIter 100, Replicates 10),
      rand('twister',5489); NO row normalisation of U.
Port: anchors by core.kmeans (litekmeans-style, generator re-seeded with `seed` before every view),
QP by core.qp_simplex (batched over views), U by core.spectral_embed (= mySVD), k-means by core.kmeans on U.
All in float64 by default (raw features can be large, MATLAB runs in double).
"""
import os
WS = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."]*2)))
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(WS, "baselines", "legacy"))
sys.path.insert(0, (WS + "/baselines/py"))
import numpy as np
import torch
import core, data
import common, fastkm, qp_ipm

KM_OFFSET = 7919  # final k-means generator seed = seed + KM_OFFSET (independent of the anchor stream)


def grid_for(k, n):
    ms = []
    for m in (k, 50, 100):           # runlmv.m: numanchor = [ns 50 100]
        m = int(min(m, n - 1))
        if m not in ms:
            ms.append(m)
    return [dict(numanchor=m, alpha=a) for m in ms for a in (0.01, 1.0, 100.0)]  # alpha = [.01 1 100]


def anchors_kmeans(Xs, m, seed, n_init=10, max_iter=100):
    gen = torch.Generator(device=core.DEV)
    As = []
    for X in Xs:
        gen.manual_seed(int(seed))  # runlmv.m resets rand('twister',5489) before every view
        _, C = core.kmeans(X, m, n_init=n_init, max_iter=max_iter, gen=gen, return_centers=True)
        As.append(C)
    return As


def lmv_graphs(Xs, As, alpha, qp_kw):
    m = As[0].shape[0]
    I = torch.eye(m, device=core.DEV, dtype=As[0].dtype)
    H = torch.stack([2 * alpha * I + 2 * A @ A.T for A in As])
    H = 0.5 * (H + H.transpose(1, 2))
    F = torch.stack([-2 * A @ X.T for X, A in zip(Xs, As)])
    Z, it = core.qp_simplex(H, F, **qp_kw)
    return [Z[p] for p in range(len(As))], it


def lmv_embed_labels(Zs, k, km_seed, n_init=10):
    V = len(Zs)
    Sbar = torch.cat(Zs, 0) / np.sqrt(V)
    U = core.spectral_embed(Sbar, k)
    gen = torch.Generator(device=core.DEV).manual_seed(int(km_seed))
    labels = core.kmeans(U, k, n_init=n_init, max_iter=100, gen=gen)  # litekmeans on U, no row normalisation
    return U, labels


def lmv_from_anchors(Xs, As, alpha, k, km_seed, qp_kw):
    Zs, it = lmv_graphs(Xs, As, alpha, qp_kw)
    U, labels = lmv_embed_labels(Zs, k, km_seed)
    return Zs, U, labels, it


def run_dataset(name, seeds, dtype=torch.float64, qp="ipm", qp_kw=None, want_U=True, verbose=True, chunk=10):
    """All configs x seeds; seeds processed in chunks (batched QPs). Anchors: fastkm.anchors_for_seeds (= core.kmeans
    with a generator seeded by the seed, re-seeded for every view, as runlmv.m's rand('twister',5489) per view);
    QP: qp_ipm.qp_simplex_ipm (default; exact up to ~1e-12 relative objective, see verify_lmvsc.py) or
    core.qp_simplex (qp='fista'); U: core.spectral_embed; labels: k-means on U (10 replicates) per seed with
    generator seed + KM_OFFSET (fastkm.kmeans_per_seed = core.kmeans per seed).
    time[s, c] = amortised wall time of one run: anchors of (s, m) + (QP + SVD + k-means of the chunk) / |chunk|."""
    if qp_kw is None:
        qp_kw = dict(max_iter=100, tol=1e-15) if qp == "ipm" else dict(max_iter=20000, tol=1e-7)
    Xs_np, y = data.load(name)
    k = int(y.max()) + 1; n = len(y); V = len(Xs_np)
    Xs = [torch.as_tensor(X, dtype=dtype, device=core.DEV) for X in Xs_np]
    configs = grid_for(k, n)
    S = len(seeds)
    m_max = max(c["numanchor"] for c in configs)
    chunk = int(max(1, min(chunk, 6e8 // (V * m_max * n * 8))))  # (chunk*V, m, n) float64 tensors ~<= 600 MB
    L = np.zeros((S, len(configs), n), dtype=np.int16)
    U_all = np.zeros((S, len(configs), n, k), dtype=np.float16) if want_U else None
    T = np.zeros((S, len(configs)))
    ITS = np.zeros((S, len(configs)), dtype=np.int64)
    ms = sorted(set(c["numanchor"] for c in configs), key=[c["numanchor"] for c in configs].index)
    t_start = time.time()
    for c0 in range(0, S, chunk):
        idx = list(range(c0, min(S, c0 + chunk)))
        sd = [seeds[i] for i in idx]
        A = {}
        TA = {}
        for m in ms:
            torch.cuda.synchronize(); t0 = time.time()
            Am = [fastkm.anchors_for_seeds(X, m, sd) for X in Xs]  # V x (S_c, m, d_p)
            torch.cuda.synchronize(); TA[m] = (time.time() - t0) / len(idx)
            A[m] = Am
        for ci, cfg in enumerate(configs):
            m, alpha = cfg["numanchor"], cfg["alpha"]
            torch.cuda.synchronize(); t0 = time.time()
            I = torch.eye(m, device=core.DEV, dtype=dtype)
            H = torch.stack([2 * alpha * I + 2 * A[m][p][j] @ A[m][p][j].T for j in range(len(idx)) for p in range(V)])
            H = 0.5 * (H + H.transpose(1, 2))
            F = torch.stack([-2 * A[m][p][j] @ Xs[p].T for j in range(len(idx)) for p in range(V)])
            if qp == "ipm":
                Z, it = qp_ipm.qp_simplex_ipm(H, F, **qp_kw)
            else:
                Z, it = core.qp_simplex(H, F, **qp_kw)
            del H, F
            Sbar = Z.view(len(idx), V * m, n) / np.sqrt(V)
            U = core.spectral_embed(Sbar, k)  # (S_c, n, k)
            del Z, Sbar
            lab = fastkm.kmeans_per_seed(U, k, sd, offset=KM_OFFSET)  # litekmeans on U (no row normalisation)
            L[idx, ci] = lab.cpu().numpy()
            if want_U:
                U_all[idx, ci] = U.float().cpu().numpy()
            torch.cuda.synchronize()
            dt = (time.time() - t0) / len(idx)
            T[idx, ci] = TA[m] + dt
            ITS[idx, ci] = it
            del U
        if verbose:
            print(f"[lmvsc] {name} seeds {sd[0]}..{sd[-1]} done, elapsed {time.time() - t_start:.0f}s, "
                  f"QP iters {ITS[idx].max(0).tolist()}", flush=True)
    torch.cuda.empty_cache()
    return dict(L=L, U=U_all, T=T, configs=configs, k=k, n=n, iters=ITS)


DEFAULT = dict(numanchor="k", alpha=0.01)  # first entries of runlmv.m's grid (numanchor = ns, alpha = .01)


def default_index(configs, k):
    for i, c in enumerate(configs):
        if c["numanchor"] == configs[0]["numanchor"] and c["alpha"] == 0.01:
            return i
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--protocol", choices=["L", "O", "both"], default="both")
    ap.add_argument("--O_seed", type=int, default=5489)
    ap.add_argument("--force", type=int, default=0)
    ap.add_argument("--extend_to", type=int, default=0, help="extend an existing protocol-L cache to seeds 0..N-1")
    args = ap.parse_args()
    torch.set_num_threads(2)
    for name in args.data:
        common.check_dev(name)
        if args.extend_to:  # add seeds len(existing)..extend_to-1 to an existing protocol-L cache
            c = common.load_cache("lmvsc", name)
            have = list(c["seeds"])
            new_seeds = [s for s in range(args.extend_to) if s not in have]
            if not new_seeds:
                print("nothing to extend", name); continue
            t0 = time.time()
            r = run_dataset(name, new_seeds)
            assert r["configs"] == c["configs"]
            seeds = have + new_seeds
            common.save_cache("lmvsc", name, np.concatenate([c["L"], r["L"]]), r["configs"], seeds,
                              np.concatenate([c["time"], r["T"]]), U=np.concatenate([c["U"], r["U"]]),
                              default_config=int(c["default_config"]), k=r["k"], note=str(c["note"]),
                              extra=dict(qp_iters=np.concatenate([c["qp_iters"], r["iters"]])))
            print(f"[lmvsc] extended {name} to {len(seeds)} seeds in {time.time() - t0:.0f}s", flush=True)
            continue
        if args.protocol in ("L", "both"):
            fn = f"{common.CACHE}/lmvsc/{name}.npz"
            if os.path.exists(fn) and not args.force:
                print("skip", fn)
            else:
                t0 = time.time()
                r = run_dataset(name, list(range(args.seeds)))
                common.save_cache("lmvsc", name, r["L"], r["configs"], list(range(args.seeds)), r["T"], U=r["U"],
                                  default_config=default_index(r["configs"], r["k"]), k=r["k"],
                                  note="Python/GPU port of official LMVSC (float64, batched interior-point QP); raw features",
                                  extra=dict(qp_iters=r["iters"]))
                print(f"[lmvsc] saved {fn} in {time.time() - t0:.0f}s", flush=True)
        if args.protocol in ("O", "both"):
            fn = f"{common.CACHE}/lmvsc/{name}_O.npz"
            if os.path.exists(fn) and not args.force:
                print("skip", fn)
            else:
                r = run_dataset(name, [args.O_seed], verbose=False)
                common.save_cache("lmvsc", name, r["L"], r["configs"], [args.O_seed], r["T"], U=r["U"],
                                  default_config=default_index(r["configs"], r["k"]), k=r["k"], suffix="_O",
                                  note="protocol O: fixed seed 5489 (authors' demo seed; torch stream, not MATLAB's)",
                                  extra=dict(qp_iters=r["iters"]))
                print(f"[lmvsc] saved {fn}", flush=True)
