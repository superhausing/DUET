"""Single-view anchor-graph spectral clustering, every view separately (baseline "best single view").

Per seed s, budget m in {k, 2k, 5k} and view p (X_p z-scored per feature with data.standardize, as in JADE):
  anchors A_p = core.kmeans(X_p, m, n_init=10, max_iter=100) centres, generator re-seeded with s before
  every view (same convention as core.SeedPrep); Z_p = core.anchor_graphs (simplex QP);
  U_p = core.spectral_embed(Z_p, k); labels = core.partition(U_p, k) (row-normalised U, k-means 10 reps,
  generator seed s + 104729, batched over the views of one (s, m)).
configs = [{view: p, m_mult: r, m: r*k}], one per (view, budget).
Rows to report: every view; best view by labels (protocol O only); label-free "most stable view"
(highest mean pairwise NMI across seeds) -- computed in summarize.py, not here.
"""
import os
WS = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."]*2)))
import argparse, os, sys, time
sys.path.insert(0, os.path.join(WS, "baselines", "legacy")); sys.path.insert(0, (WS + "/baselines/py"))
import numpy as np
import torch
import core, data, common, fastkm

MULTS = (1, 2, 5)


def run_dataset(name, seeds, want_U=True, qp_kw=None, verbose=True, chunk=10):
    """Seeds are batched in chunks (anchors via fastkm = core.kmeans per seed; one QP call for all
    (seed, view) pairs; partition per seed with generator seed + 104729 over the V views of that seed).
    time[s, c] = amortised wall time of one (seed, view, m) run."""
    qp_kw = qp_kw or dict(max_iter=3000, tol=1e-6)  # same QP settings as the JADE dev cache (jury_worker.py)
    Xs_np, y = data.load(name)
    k = int(y.max()) + 1; n = len(y); V = len(Xs_np)
    Xs = [core.T(data.standardize(X)) for X in Xs_np]
    configs = [dict(view=p, m_mult=r, m=int(min(r * k, n - 1))) for r in MULTS for p in range(V)]
    S = len(seeds)
    m_max = max(c["m"] for c in configs)
    chunk = int(max(1, min(chunk, 4e8 // (V * m_max * n * 4))))  # (chunk*V, m, n) QP tensors ~<= 400 MB
    L = np.zeros((S, len(configs), n), dtype=np.int16)
    U_all = np.zeros((S, len(configs), n, k), dtype=np.float16) if want_U else None
    T = np.zeros((S, len(configs)))
    ITS = np.zeros((S, len(MULTS)), dtype=np.int64)
    t_start = time.time()
    for c0 in range(0, S, chunk):
        idx = list(range(c0, min(S, c0 + chunk)))
        sd = [seeds[i] for i in idx]
        for ri, r in enumerate(MULTS):
            m = int(min(r * k, n - 1))
            torch.cuda.synchronize(); t0 = time.time()
            As = [fastkm.anchors_for_seeds(Xs[p], m, sd) for p in range(V)]  # V x (S_c, m, d_p)
            H = torch.stack([2 * As[p][j] @ As[p][j].T for j in range(len(idx)) for p in range(V)])
            F = torch.stack([-2 * As[p][j] @ Xs[p].T for j in range(len(idx)) for p in range(V)])
            Z, it = core.qp_simplex(H, F, **qp_kw)
            del H, F
            U = core.spectral_embed(Z, k)  # (S_c*V, n, k)
            lab = fastkm.kmeans_per_seed(core.rownorm(U), k, sd, offset=104729, B_per_seed=V).cpu().numpy()
            torch.cuda.synchronize(); dt = (time.time() - t0) / (len(idx) * V)
            Uc = U.float().cpu().numpy() if want_U else None
            for j, si in enumerate(idx):
                ITS[si, ri] = it
                for p in range(V):
                    ci = ri * V + p
                    L[si, ci] = lab[j * V + p]
                    T[si, ci] = dt
                    if want_U:
                        U_all[si, ci] = Uc[j * V + p]
            del Z, U
        if verbose:
            print(f"[singleview] {name} seeds {sd[0]}..{sd[-1]} elapsed {time.time() - t_start:.0f}s", flush=True)
    torch.cuda.empty_cache()
    return dict(L=L, U=U_all, T=T, configs=configs, k=k, n=n, iters=ITS)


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
        fn = f"{common.CACHE}/singleview/{name}.npz"
        if os.path.exists(fn) and not args.force:
            print("skip", fn); continue
        seeds = list(range(args.seeds))
        r = run_dataset(name, seeds)
        common.save_cache("singleview", name, r["L"], r["configs"], seeds, r["T"], U=r["U"], default_config=-1,
                          k=r["k"], note="per-view anchor-graph spectral clustering (z-scored views; core.kmeans "
                          "anchors, core.anchor_graphs, core.spectral_embed, core.partition); no single default: "
                          "label-free rule = most stable view per budget", extra=dict(qp_iters=r["iters"]))
        rO = run_dataset(name, [args.O_seed], verbose=False)
        common.save_cache("singleview", name, rO["L"], rO["configs"], [args.O_seed], rO["T"], U=rO["U"],
                          default_config=-1, k=rO["k"], suffix="_O", note="protocol O: fixed seed 5489")
        print("[singleview] saved", fn, flush=True)
