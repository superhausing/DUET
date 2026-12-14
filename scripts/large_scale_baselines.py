"""Baselines on the large-scale dataset (QMNIST-120k): co-EM under both protocols (label-tuned: best of its 3 variants at
seed 5489; label-free: default variant, seeds 0..9, co-association consensus readout) and k-means on the concatenated
views (z-score / sqrt(d), 10 restarts) as a reference. Output: JSON.
Example: python scripts/large_scale_baselines.py --data QMNIST-120k --out results/large_scale/baselines.json"""
import argparse, importlib.util, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "baselines", "cvsp")); sys.path.insert(0, os.path.join(ROOT, "baselines", "py"))
import numpy as np
import torch
from sklearn.cluster import KMeans
import cvsp_core
import duet.data as ddata
sys.modules["core"] = cvsp_core; sys.modules["data"] = ddata  # the co-EM wrapper imports these research-toolkit names
spec = importlib.util.spec_from_file_location("coem", os.path.join(ROOT, "baselines", "py", "coem.py")); coem = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coem)
from duet import load, standardize
from duet.ops import metrics


def coassoc(L, k, seed):
    """Consensus of several partitions: top-k scaled left singular vectors of the stacked one-hot matrix, then k-means."""
    n = L.shape[1]; H = np.zeros((n, len(L) * k), dtype=np.float32)
    for b, l in enumerate(L):
        H[np.arange(n), b * k + l] = 1.0
    U, s, _ = np.linalg.svd(H, full_matrices=False); E = U[:, :k] * s[:k]
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    return KMeans(k, n_init=10, random_state=seed).fit_predict(E)


def run_coem(views, k, seeds, variant):
    Xs = coem.prep(views, variant); init = coem.init_indices(views[0].shape[0], k, seeds, 10)
    lab, _ = coem.coem(Xs, k, init, variant.startswith("sph"))
    return lab.cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    views, y = load(a.data); k = int(y.max()) + 1; res = {"dataset": a.data}
    t0 = time.time(); tuned = {v: [100 * x for x in metrics(y, run_coem(views, k, [5489], v)[0])] for v in coem.VARIANTS}
    res["coem_O"] = max(tuned.values(), key=lambda r: r[0]); res["coem_grid"] = tuned; res["coem_O_time"] = time.time() - t0
    t0 = time.time(); L = np.stack([run_coem(views, k, [s], "sph_z")[0] for s in range(10)])
    res["coem_LR"] = [100 * x for x in metrics(y, coassoc(L, k, 1000))]; res["coem_LR_time"] = time.time() - t0
    print("co-EM", res["coem_O"], res["coem_LR"], flush=True)
    t0 = time.time(); Xc = np.concatenate([standardize(X) / np.sqrt(X.shape[1]) for X in views], 1).astype(np.float32)
    res["kmeans_concat"] = [100 * x for x in metrics(y, KMeans(k, n_init=10, random_state=0).fit_predict(Xc))]; res["kmeans_time"] = time.time() - t0
    print("k-means", res["kmeans_concat"], flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
