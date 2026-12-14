"""Running time of DUET versus the number of samples.
  real: stratified subsamples of a dataset (default CIFAR10: n = 5k, 10k, 20k, 50k);
  synthetic: 3-view Gaussian mixtures (k = 10, view dims 20 / 30 / 50) with n up to 200k.
Run alone on the machine for meaningful timings. Example: python scripts/scalability.py --out results/scalability.json"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
from duet import DUET, load
from duet.ops import metrics, kmeans, DEV


def synthetic(n, k=10, dims=(20, 30, 50), seed=0):
    rng = np.random.default_rng(seed); y = rng.integers(0, k, n)
    views = []
    for d in dims:
        C = rng.normal(0, 1.5, (k, d)); views.append(C[y] + rng.normal(0, 1.0, (n, d)))
    return views, y


def run(views, y, seeds):
    k = int(y.max()) + 1
    if torch.cuda.is_available():
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); m = DUET(seeds=seeds); E = m.embed(views, k)
    lab = kmeans(E, k, n_init=10, gen=torch.Generator(device=DEV).manual_seed(777)).cpu().numpy()
    t = time.time() - t0
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else float("nan")
    return dict(n=len(y), time=t, gpu_mem_gb=mem, acc=100 * metrics(y, lab)[0], seeds=seeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="CIFAR10"); ap.add_argument("--sizes", type=int, nargs="+", default=[5000, 10000, 20000, 50000])
    ap.add_argument("--synthetic", type=int, nargs="+", default=[10000, 50000, 100000, 200000])
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--out", required=True)
    a = ap.parse_args(); res = {"real": [], "synthetic": []}
    views, y = load(a.data); rng = np.random.default_rng(0)
    for n in a.sizes:
        idx = np.sort(rng.choice(len(y), n, replace=False)) if n < len(y) else np.arange(len(y))
        r = run([X[idx] for X in views], np.unique(y[idx], return_inverse=True)[1], a.seeds); r["dataset"] = a.data
        res["real"].append(r); print(r, flush=True); json.dump(res, open(a.out, "w"), indent=1)
    for n in a.synthetic:
        Xs, yy = synthetic(n); r = run(Xs, yy, a.seeds); res["synthetic"].append(r); print(r, flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
