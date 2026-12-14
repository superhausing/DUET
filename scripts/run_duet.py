"""Run DUET on datasets and write one JSON per dataset: mean / std of (ACC, NMI, ARI) over 5 readout seeds (777..781),
running time, agreement and geometry weights.
Example:  python scripts/run_duet.py --data MSRCv1 Yale --out results/duet
Ablations / sensitivity: --teachers self|cross, --weighting uniform, --no-prior, --no-smoothing, --graph-hops 1,
--no-binary-raw, --geometries ru, --tau 0.3, --lam 10, --s-nn 20, --noise-views 2"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from duet import DUET, load
from duet.ops import metrics


def noise_views(views, r, seed=31337, d=100):
    """Append r pure-noise views (standard Gaussian, d features) for the robustness experiment."""
    rng = np.random.default_rng(seed); n = views[0].shape[0]
    return list(views) + [rng.standard_normal((n, d)) for _ in range(r)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau", type=float, default=0.1); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--s-nn", type=int, default=10); ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budgets", type=int, nargs="+", default=[1, 2, 5])
    ap.add_argument("--geometries", nargs="+", default=["zs", "zu", "ru", "auto"])
    ap.add_argument("--graph-hops", type=int, default=2)
    ap.add_argument("--teachers", default="both"); ap.add_argument("--weighting", default="agreement")
    ap.add_argument("--no-prior", action="store_true"); ap.add_argument("--no-smoothing", action="store_true")
    ap.add_argument("--no-binary-raw", action="store_true"); ap.add_argument("--noise-views", type=int, default=0)
    ap.add_argument("--readouts", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in a.data:
        fn = os.path.join(a.out, f"{name}.json")
        if os.path.exists(fn):
            continue
        views, y = load(name); k = int(y.max()) + 1
        if a.noise_views:
            views = noise_views(views, a.noise_views)
        model = DUET(tau=a.tau, lam=a.lam, s_nn=a.s_nn, seeds=a.seeds, budgets=tuple(a.budgets), geometries=tuple(a.geometries),
                     graph_hops=a.graph_hops, teachers=a.teachers, weighting=a.weighting, prior=not a.no_prior,
                     smoothing=not a.no_smoothing, binary_raw=not a.no_binary_raw)
        E = model.embed(views, k)
        import torch
        from duet import ops
        M = []
        for r in range(a.readouts):
            gen = torch.Generator(device=ops.DEV).manual_seed(777 + r)
            M.append([100 * v for v in metrics(y, ops.kmeans(E, k, n_init=10, gen=gen).cpu().numpy())])
        M = np.array(M)
        res = {"dataset": name, "mean": M.mean(0).tolist(), "std": M.std(0).tolist(), "time": model.info["time"],
               "agreement": model.info["agreement"], "weights": model.info["weights"], "args": vars(a)}
        json.dump(res, open(fn, "w"), indent=1)
        print(f"{name}: ACC {res['mean'][0]:.2f}±{res['std'][0]:.2f} NMI {res['mean'][1]:.2f} ARI {res['mean'][2]:.2f} "
              f"({res['time']:.0f}s) weights {np.round(res['weights'], 3)}", flush=True)


if __name__ == "__main__":
    main()
