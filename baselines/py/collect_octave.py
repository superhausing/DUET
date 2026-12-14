"""Collect raw per-(seed, unit) Octave outputs into the cache format (common.save_cache).
Protocol L: seeds 0..S-1 -> <method>/<dataset>.npz ; protocol O: seed 5489 -> <method>/<dataset>_O.npz.
Missing (seed, config) cells are L = -1, time = NaN and done = False (key `done`, bool S x C).
Usage: python -I collect_octave.py --methods udbgl fmvacc ... [--data ...] [--seeds 20]"""
import os
WS = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."]*2)))
import argparse, json, os, sys
sys.path.insert(0, os.path.join(WS, "baselines", "legacy")); sys.path.insert(0, (WS + "/baselines/py"))
import numpy as np, scipy.io as sio
import common, data
from octave_jobs import METHODS, raw_path, O_SEED, DEV_ORDER

NOTES = {
    "udbgl": "official UDBGL.m (Octave copy: seed param, vectorised exact Z-QP 'fista_dense' = quadprog path, "
             "vectorised co-clustering rows); labels = connected components (may differ from c)",
    "fmvacc": "official FMVACC ours_aligned/algo_qp.m (Octave copy: seed param, lambda shared loop, vectorised exact "
              "simplex projection); labels = litekmeans(rownorm(UU), k, Replicates 3); U = top-k columns of UU",
    "fastmice": "official FastMICE (Octave copy: seed param, clock re-seeding removed); labels from the consensus Tcut",
    "smvsc": "official SMVSC algo_qp.m (Octave copy: seed param, exact closed-form Z-step, init first|rand); labels = "
             "litekmeans(rownorm(UU all m cols), k, Replicates 10); U = top-k columns",
    "fpmvs": "FPMVS-CAG substitute: SMVSC code with lambda = 0, d = k (FPMVS-CAG's released core is P-code); labels as smvsc",
}


def collect(mname, d, seeds, suffix=""):
    M = METHODS[mname]
    configs = M.configs(); C = len(configs)
    Xs, y = data.load(d)
    n = len(y); k = int(y.max()) + 1
    S = len(seeds)
    L = np.full((S, C, n), -1, dtype=np.int16)
    T = np.full((S, C), np.nan)
    IT = np.full((S, C), -1, dtype=np.int64)
    NC = np.full((S, C), -1, dtype=np.int64)
    done = np.zeros((S, C), dtype=bool)
    U = None
    units = M.units()
    allidx = list(range(C))
    for si, s in enumerate(seeds):
        for u, (idx, _) in [("all", (allidx, None))] + list(enumerate(units)):
            fn = raw_path(mname, d, s, u)  # u = "all": whole-grid file of the former single-unit layout
            if not os.path.exists(fn):
                continue
            z = sio.loadmat(fn, squeeze_me=False)
            Lr = np.asarray(z["L"]).astype(np.int64)
            assert Lr.shape == (len(idx), n), (fn, Lr.shape)
            L[si, idx] = (Lr - 1).astype(np.int16)
            T[si, idx] = np.asarray(z["T"]).ravel()
            if "IT" in z:
                IT[si, idx] = np.asarray(z["IT"]).ravel()
            if "NC" in z:
                NC[si, idx] = np.asarray(z["NC"]).ravel()
            done[si, idx] = True
            if "U" in z:
                if U is None:
                    U = np.zeros((S, C, n, k), dtype=np.float16)
                cells = z["U"]
                for j, ci in enumerate(idx):
                    Ui = np.asarray(cells.flat[j], dtype=np.float64)
                    U[si, ci, :, :Ui.shape[1]] = Ui
    if not done.any():
        return None
    fn = common.save_cache(mname, d, L, configs, seeds, T, U=U, default_config=M.default, k=k, suffix=suffix,
                           note=NOTES.get(mname, ""), extra=dict(done=done, iters=IT, ncomp=NC))
    return fn, int(done.sum()), done.size


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--data", nargs="+", default=DEV_ORDER)
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    for m in args.methods:
        for d in args.data:
            common.check_dev(d)
            r1 = collect(m, d, list(range(args.seeds)))
            r2 = collect(m, d, [O_SEED], suffix="_O")
            print(m, d, "L:", r1 and f"{r1[1]}/{r1[2]}", "| O:", r2 and f"{r2[1]}/{r2[2]}", flush=True)
