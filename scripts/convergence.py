"""Convergence of the per-geometry teacher-graph problems (projected FISTA with restart, run in float64 so that the curve
is not cut by float32 round-off): relative objective gap (f_t - f*) / |f*| per iteration, for every geometry x teacher,
anchor seed 0, budget m = 2k; f* = objective after 2000 iterations.
Example: python scripts/convergence.py --data MSRCv1 Handwritten Cora Caltech101-7 --out results/convergence.json"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
from duet import DUET, load, ops
from duet.graph import local_prior


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=300)
    a = ap.parse_args(); res = {}
    for name in a.data:
        views, y = load(name); k = int(y.max()) + 1
        model = DUET()
        PV, gid = model.pseudo_views(views)
        selfA, crossA = model.dual_teachers(PV, k, min(2 * k, len(y) // 2), 0)
        res[name] = {}
        for g, gname in enumerate(model.geometries):
            idx = list(np.flatnonzero(gid == g)); Xg = [PV[q].double() for q in idx]
            for tname, D in (("self", selfA), ("cross", crossA)):
                Ds = [D[q].double() for q in idx]
                Zhat = local_prior(torch.cat(Xg, 1), torch.cat(Ds, 1), model.s_nn).double()
                w = np.ones(len(Xg)) / len(Xg)
                lam = model.lam * float(sum(2 * w[i] * (Ds[i] ** 2).sum(1).mean() for i in range(len(Xg))))
                h = []; ops.consensus_graph(Xg, Ds, w, Zhat, lam, max_iter=2000, tol=0.0, check=1, history=h)
                res[name][f"{gname}/{tname}"] = h[: a.iters] + [h[-1]]  # last entry = reference value f*
        print(name, "done", flush=True)
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
