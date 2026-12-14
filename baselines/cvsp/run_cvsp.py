"""CVSP-F baseline (port of the released AEVC code, family "cvspR" in cvsp_core.py) under both protocols.
  label-tuned: the official tunable grid m in {k, 2k, 5k} x gamma in {0.1, 1, 10, 100} x lambda in {1e-4, 1e-2, 10, 100}
               (48 configurations; alignPara fixed at its default 1e4), anchor seed 5489; best configuration by ACC.
  label-free : the official default (m = 2k, alignPara = 1e4, gamma = 100, lambda = 100), anchor seeds 0..9,
               consensus readout = k-means (10 restarts, seed 4242) on the concatenated row-normalised embeddings.
Output: one JSON per dataset with O / LR = [ACC, NMI, ARI] (%) and every grid cell.
Usage: DUET_DATA=... python baselines/cvsp/run_cvsp.py --data MSRCv1 --out results/cvsp"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import numpy as np
import torch
import cvsp_core as core
from duet import load, standardize

GAMMAS = [0.1, 1.0, 10.0, 100.0]; LAMBDAS = [1e-4, 1e-2, 10.0, 100.0]; MULTS = [1, 2, 5]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for name in a.data:
        fn = os.path.join(a.out, f"{name}.json")
        if os.path.exists(fn):
            continue
        t0 = time.time(); views, y = load(name); k = int(y.max()) + 1; n = len(y)
        Xs = [core.T(standardize(X)) for X in views]
        kw = dict(max_iter=3000, tol=1e-6); cells = []
        for mm in MULTS:
            prep = core.SeedPrep(Xs, k, min(mm * k, n // 2), 5489, qp_kw=kw)
            r = core.run_family(prep, "cvspR", dict(gammas=GAMMAS, lambdas=LAMBDAS, alignPara=1e4), want_U=False)
            for c, cfg in enumerate(r["configs"]):
                cells.append(dict(m_mult=mm, gamma=cfg["gamma"], lam=cfg["lam"], metrics=[100 * v for v in core.metrics(y, r["L"][c])]))
            del prep, r; torch.cuda.empty_cache()
        best = max(cells, key=lambda c: c["metrics"][0])
        Us = []
        for s in range(10):
            prep = core.SeedPrep(Xs, k, min(2 * k, n // 2), s, qp_kw=kw)
            r = core.run_family(prep, "cvspR", dict(gammas=[100.0], lambdas=[100.0], alignPara=1e4))
            Us.append(core.rownorm(r["U"][0].float())); del prep, r
        E = torch.cat(Us, 1); gen = torch.Generator(device=core.DEV).manual_seed(4242)
        lr = [100 * v for v in core.metrics(y, core.kmeans(E, k, n_init=10, gen=gen).cpu().numpy())]
        json.dump(dict(dataset=name, O=best["metrics"], O_config=best, LR=lr, grid=cells, time=time.time() - t0), open(fn, "w"), indent=1)
        print(f"{name}: O {np.round(best['metrics'], 1)} LR {np.round(lr, 1)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
