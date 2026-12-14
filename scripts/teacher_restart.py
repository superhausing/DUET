"""Remark 1 diagnostic: agreement between two DIFFERENT teachers (self vs cross, as in DUET) versus agreement between two
random restarts of the SAME teacher (self vs self, cross vs cross; anchor seeds s and s + 100).
Per dataset, geometry and seed (budget m = 2k): matched agreement A, mean teacher accuracy R and J = (1 + A)/2 - R for
each pair type. Labels are used only for R. Output: one JSON per dataset.
Example: python scripts/teacher_restart.py --data MSRCv1 --out results/teacher_restart"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
from duet import DUET, load, ops


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for name in a.data:
        fn = os.path.join(a.out, f"{name}.json")
        if os.path.exists(fn):
            continue
        views, y = load(name); k = int(y.max()) + 1; n = len(y)
        model = DUET(); PV, gid = model.pseudo_views(views); m = min(2 * k, n // 2); rows = []
        for s in range(a.seeds):
            T = {}
            for tag, seed in (("a", s), ("b", s + 100)):
                selfA, crossA = model.dual_teachers(PV, k, m, seed)
                for g in range(len(model.geometries)):
                    idx = list(np.flatnonzero(gid == g)); Xg = [PV[q] for q in idx]
                    for t, D in (("self", selfA), ("cross", crossA)):
                        U = ops.rownorm(ops.spectral_embed(model.teacher_graph(Xg, [D[q] for q in idx]), k).float())
                        T[(tag, g, t)] = ops.kmeans(U, k, n_init=5, gen=torch.Generator(device=ops.DEV).manual_seed(s)).cpu().numpy()
            for g in range(len(model.geometries)):
                for pair, (p1, p2) in {"self-cross": (("a", g, "self"), ("a", g, "cross")),
                                       "self-self": (("a", g, "self"), ("b", g, "self")),
                                       "cross-cross": (("a", g, "cross"), ("b", g, "cross"))}.items():
                    A = ops.acc(T[p1], T[p2]); R = 0.5 * (ops.acc(y, T[p1]) + ops.acc(y, T[p2]))
                    rows.append(dict(seed=s, geometry=model.geometries[g], pair=pair, A=A, R=R, J=(1 + A) / 2 - R, nmi=ops.nmi(T[p1], T[p2])))
        json.dump(dict(dataset=name, rows=rows), open(fn, "w"), indent=1)
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()
