"""Octave baselines added in NEW_BASELINES.md: EMVGC-LG (ACM MM 2023) and ALPC (AAAI 2025).

Raw outputs: <workspace>/cache/tmp/raw/<method>/<dataset>/<job>.mat ; caches via common.save_cache.
Jobs run sequentially (one octave-cli at a time, 4 BLAS threads).  Time-box: a job whose slowest config exceeds
15 min, or that is killed by its timeout, marks the (method, dataset) pair as skipped (skipped.tsv).
RCAGL (IEEE TKDE 2024) added as a third method.
Usage: python -I new_octave.py run --methods emvgclg alpc --data ...   |   python -I new_octave.py collect --data ...
"""
import os
WS = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."]*2)))
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, os.path.join(WS, "baselines", "legacy")); sys.path.insert(0, (WS + "/baselines/py"))
import numpy as np
import scipy.io as sio
import common, data

TMP = os.path.join(WS, "cache", "tmp") + ""
RAW = f"{TMP}/raw"
OCT = (WS + "/baselines/octave")
O_SEED = 5489
LIMIT = 900.0
O_UNIT_CAP = float(os.environ.get("O_UNIT_CAP", "7200"))  # 2 h for the first 20-25 datasets, 30 min afterwards (see NEW_BASELINES.md)
SEEDS_L = list(range(10))


def mvec(v):
    return "[" + " ".join(repr(float(x)) for x in v) + "]"


class EMVGCLG:
    name = "emvgclg"; path = f"{OCT}/emvgclg"
    MULTS = [1, 2, 5]; LAMBDAS = [1e-4, 1e-2, 1e-1, 1.0, 100.0]; MUS = [0.0, 1e-4, 1.0, 1e4]  # official run.m grid
    default = 0  # first grid entry (m = k, lambda = 1e-4, mu = 0): run.m gives no single default

    def configs(self):
        return [dict(m_mult=m, lambda_=l, mu=u) for m in self.MULTS for l in self.LAMBDAS for u in self.MUS]

    def jobs(self, d):
        C = self.configs()
        out = [(f"L_s{s}", [s], [0], f"emvgclg_run('{d}', {s}, '{{out}}', [1], [1e-4], [0])") for s in SEEDS_L]
        for m in self.MULTS:
            idx = [i for i, c in enumerate(C) if c["m_mult"] == m]
            out.append((f"O_m{m}", [O_SEED], idx,
                        f"emvgclg_run('{d}', {O_SEED}, '{{out}}', [{m}], {mvec(self.LAMBDAS)}, {mvec(self.MUS)})"))
        return out


class ALPC:
    name = "alpc"; path = f"{OCT}/alpc"
    DEMOS = [(8, 1e4, 0.1), (15, 90.0, 0.1)]  # demo_Wiki_fea.m (default) , demo_bbcsport.m
    MS = [3]; ALPHAS = [1e-2, 1e-1, 1.0, 10.0, 100.0]; BETAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]  # paper (lambda1, lambda2) grid at m = 3 (paper: best at 2c-3c anchors); m in {2,8} dropped for time
    default = 0

    def configs(self):
        g = self.DEMOS + [(m, a, b) for m in self.MS for a in self.ALPHAS for b in self.BETAS]
        return [dict(m=m, alpha=a, beta=b) for m, a, b in g]

    def jobs(self, d):
        C = self.configs()
        mat = lambda idx: "[" + "; ".join(f"{C[i]['m']} {C[i]['alpha']!r} {C[i]['beta']!r}" for i in idx) + "]"
        out = [("L", SEEDS_L, [0], f"alpc_run('{d}', {mvec(SEEDS_L)}, '{{out}}', {mat([0])})")]
        out.append(("O_demo", [O_SEED], [0, 1], f"alpc_run('{d}', [{O_SEED}], '{{out}}', {mat([0, 1])})"))
        for m in self.MS:
            idx = [i for i, c in enumerate(C) if c["m"] == m and i >= 2]
            out.append((f"O_m{m}", [O_SEED], idx, f"alpc_run('{d}', [{O_SEED}], '{{out}}', {mat(idx)})"))
        return out


class RCAGL:
    name = "rcagl"; path = f"{OCT}/rcagl"
    MULTS = [1, 2, 3]; LAMBDAS = [1.0, 100.0, 1000.0, 1e6]  # official demo_Dermatology.m grid
    default = 0  # first grid entry (anchor = k, lambda = 1): the demo gives no single default

    def configs(self):
        return [dict(m_mult=m, lambda_=l) for m in self.MULTS for l in self.LAMBDAS]

    def jobs(self, d):
        out = [(f"L_s{s}", [s], [0], f"rcagl_run('{d}', {s}, '{{out}}', [1], [1])") for s in SEEDS_L]
        out.append(("O", [O_SEED], list(range(len(self.configs()))),
                    f"rcagl_run('{d}', {O_SEED}, '{{out}}', {mvec(self.MULTS)}, {mvec(self.LAMBDAS)})"))
        return out


METHODS = {m.name: m for m in [EMVGCLG(), ALPC(), RCAGL()]}


def skipped():
    fn = f"{TMP}/octave_skipped.tsv"
    return {tuple(l.split("\t")[:2]) for l in open(fn)} if os.path.exists(fn) else set()


def run(methods, datasets):
    os.makedirs(f"{TMP}/logs", exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4")
    for d in datasets:
        common.check_dev(d)
        for mname in methods:
            M = METHODS[mname]
            for jname, seeds, idx, call in M.jobs(d):
                if (mname, d) in skipped():
                    break
                out = f"{RAW}/{mname}/{d}/{jname}.mat"
                if os.path.exists(out):
                    continue
                pf = f"{TMP}/octave_partial.tsv"
                if os.path.exists(pf) and any(l.startswith(f"{mname}\t{d}\tjob {jname} killed") for l in open(pf)):
                    continue  # O unit already lost to the budget once
                os.makedirs(os.path.dirname(out), exist_ok=True)
                cmd = ["octave-cli", "--no-gui", "-q", "--eval", f"addpath('{M.path}'); " + call.format(out=out + ".tmp.mat")]
                tlim = min(LIMIT * len(idx), O_UNIT_CAP) + 120  # O units: practical budget per unit
                log = open(f"{TMP}/logs/{mname}_{d}.log", "a")
                log.write(f"### {time.strftime('%H:%M:%S')} {cmd[-1]}\n"); log.flush()
                t0 = time.time()
                p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd="/tmp")
                reason = None
                while p.poll() is None:
                    time.sleep(2)
                    el = time.time() - t0
                    if el > tlim or (len(idx) == 1 and el > LIMIT + 60 and len(seeds) == 1):
                        p.kill(); p.wait(); reason = f"job {jname} killed after {el:.0f}s"
                ok = p.returncode == 0 and os.path.exists(out + ".tmp.mat")
                if ok:
                    T = np.asarray(sio.loadmat(out + ".tmp.mat")["T"], dtype=float)
                    per_run = T.max() if mname == "emvgclg" else T.max()
                    os.replace(out + ".tmp.mat", out)
                    if per_run > LIMIT:
                        reason = f"job {jname}: one run took {per_run:.0f}s"
                elif reason is None:
                    reason = f"job {jname} failed rc={p.returncode}"
                log.write(f"### exit {p.returncode} after {time.time() - t0:.1f}s ok={ok}\n"); log.close()
                print(f"{mname} {d} {jname} ok={ok} {time.time() - t0:.1f}s", flush=True)
                if reason:
                    if jname.startswith("L"):  # protocol-L job too slow / failed: skip the pair
                        with open(f"{TMP}/octave_skipped.tsv", "a") as f:
                            f.write(f"{mname}\t{d}\t{reason}\n")
                        print("SKIP", mname, d, reason, flush=True)
                        break
                    with open(f"{TMP}/octave_partial.tsv", "a") as f:  # O unit lost: grid incomplete
                        f.write(f"{mname}\t{d}\t{reason}\n")
                    print("PARTIAL", mname, d, reason, flush=True)


NOTES = {
    "emvgclg": "official EMVGC-LG my_algo.m/run.m (Octave copy: anchors litekmeans with rand('twister',seed); "
               "per-sample quadprog -> vectorised FISTA on the same simplex QP; official chaining of A across the "
               "(lambda, mu) grid within each m kept); labels = litekmeans(rownorm(H), k, Replicates 5); U = top-k cols of H",
    "rcagl": "official RCAGL rcagl.m (Octave copy: kmeans init seeded with rand('twister',seed) instead of 12; "
             "vectorised simplex projections; graphconncomp via dmperm shim); labels = official connected components "
             "(number may differ from k, see key ncomp)",
    "alpc": "official ALPC.m (Octave copy; raw features as demo_*.m; deterministic, seed = final k-means); "
            "labels = litekmeans(rownorm(Z'), k, Replicates 20)",
}


def collect(mname, d):
    M = METHODS[mname]
    C = M.configs()
    y = data.load(d)[1]; n = len(y); k = int(y.max()) + 1
    for suffix, seeds, pref in (("", SEEDS_L, "L"), ("_O", [O_SEED], "O")):
        L = np.full((len(seeds), len(C), n), -1, dtype=np.int16)
        T = np.full((len(seeds), len(C)), np.nan)
        U = None
        NC = np.full((len(seeds), len(C)), -1, dtype=np.int64)
        done = np.zeros((len(seeds), len(C)), dtype=bool)
        for jname, jseeds, idx, _ in M.jobs(d):
            if not jname.startswith(pref):
                continue
            fn = f"{RAW}/{mname}/{d}/{jname}.mat"
            if not os.path.exists(fn):
                continue
            z = sio.loadmat(fn)
            Lr = np.asarray(z["L"]).astype(np.int64) - 1
            Tr = np.asarray(z["T"], dtype=float)
            if mname == "alpc":  # (S, C, n)
                Lr = Lr.reshape(len(jseeds), len(idx), n); Tr = Tr.reshape(len(jseeds), len(idx))
            else:  # (C, n), one seed
                Lr = Lr.reshape(1, len(idx), n); Tr = Tr.reshape(1, len(idx))
            si = [seeds.index(s) for s in jseeds]
            for a, s in enumerate(si):
                L[s, idx] = Lr[a]; T[s, idx] = Tr[a]; done[s, idx] = Lr[a].min(axis=1) >= 0  # failed config: L = -1
                if "NC" in z:
                    NC[s, idx] = np.asarray(z["NC"]).ravel()
            if "U" in z and mname == "emvgclg":
                if U is None:
                    U = np.zeros((len(seeds), len(C), n, k), dtype=np.float16)
                for j, ci in enumerate(idx):
                    Ui = np.asarray(z["U"].flat[j], dtype=np.float64)
                    U[si[0], ci, :, :Ui.shape[1]] = Ui
        if not done.any():
            continue
        if suffix == "":  # protocol L: default config only
            L, T, done, NC = L[:, [M.default]], T[:, [M.default]], done[:, [M.default]], NC[:, [M.default]]
            U = None if U is None else U[:, [M.default]]
            cfgs = [C[M.default]]; dflt = 0
        else:
            cfgs = C; dflt = M.default
        note = NOTES[mname] + ("" if suffix == "" else " | protocol O: fixed seed 5489, full author grid")
        if not done.all():
            note += f" | INCOMPLETE: {int(done.sum())}/{done.size} cells"
        common.save_cache(mname, d, L, cfgs, seeds, T, U=U, default_config=dflt, k=k, suffix=suffix, note=note,
                          extra=dict(done=done))
        print(mname, d, pref, f"{int(done.sum())}/{done.size}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "collect"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--data", nargs="+", required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.methods, a.data)
    else:
        for m in a.methods:
            for d in a.data:
                common.check_dev(d)
                collect(m, d)
