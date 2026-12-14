"""Job queue for the Octave baselines: (method, dataset, seed, unit) -> one octave-cli process.

Every method defines its configuration grid (list of dicts, the order used in the caches) and "units" (subsets of
configs that one Octave call computes; e.g. FMVACC computes the 4 lambdas of one (m, beta) together because lambda
only enters the final alignment). Raw outputs: <workspace>/cache/baselines/_raw/<method>/<dataset>/s<seed>_u<unit>.mat
Priority order of the queue: P1 protocol O (seed 5489, every unit) | P2 the unit holding the default config, seeds 0..19
| P3 other units, seeds 0..9 | P4 other units, seeds 10..19.
Usage: python -I octave_jobs.py --methods udbgl fmvacc ... [--data ...] [--workers 5] [--dry]
"""
import os
WS = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."]*2)))
import argparse, itertools, json, os, subprocess, sys, time
sys.path.insert(0, os.path.join(WS, "baselines", "legacy")); sys.path.insert(0, (WS + "/baselines/py"))
import common

RAW = f"{common.CACHE}/_raw"
OCT = (WS + "/baselines/octave")
O_SEED = 5489
DEV_ORDER = ["Yale", "3Sources", "MSRCv1", "Dermatology", "BBCSport", "Prokaryotic", "CUB", "ProteinFold", "WebKB",
             "Caltech101-7", "MFeat", "Handwritten", "LandUse-21", "Caltech101-20", "NUS-WIDE", "OutdoorScene",
             "Wikipedia", "Scene-15"]


def mlist(v):
    return "[" + " ".join(repr(float(x)) if not float(x).is_integer() or abs(x) >= 1e5 else str(int(x)) if x == int(x) else repr(x) for x in v) + "]"


def num(x):
    return repr(float(x))


class Method:
    name = None
    path = None

    def configs(self):
        raise NotImplementedError

    def units(self):
        """list of (config indices, octave call format with {d} {seed} {out})"""
        raise NotImplementedError

    default = 0


def split_units(M, one_call, all_call):
    """unit 0: the default config alone (protocol-L default, 20 seeds); unit 1: the whole grid in one call."""
    C = len(M.configs())
    return [([M.default], one_call(M.configs()[M.default])), (list(range(C)), all_call)]


class UDBGL(Method):
    name = "udbgl"; path = f"{OCT}/udbgl"
    # one-at-a-time grid around the demo setting (m = c, alpha = 1e-3, beta = 1e-5); a full 3x3 grid did not fit
    GRID = [(1e-3, 1e-5), (1e-5, 1e-5), (1e-1, 1e-5), (1e-3, 1e-3), (1e-3, 1e-1)]

    def configs(self):
        return [dict(m_mult=1, alpha=a, beta=b) for a, b in self.GRID]

    @property
    def default(self):
        return self.configs().index(dict(m_mult=1, alpha=1e-3, beta=1e-5))  # demo_UDBGL.m

    def units(self):
        return [([i], f"udbgl_run('{{d}}', {{seed}}, '{{out}}', [1], {num(c['alpha'])}, {num(c['beta'])}, 'fista_dense')")
                for i, c in enumerate(self.configs())]


class FMVACC(Method):
    name = "fmvacc"; path = f"{OCT}/fmvacc"
    MULTS = [1, 2, 5]; BETAS = [0.01, 1.0, 100.0]; LAMBDAS = [0.0, 1e-4, 1.0, 1e4]  # ours_aligned/run.m

    def configs(self):
        return [dict(m_mult=m, beta=b, lam=l) for m in self.MULTS for b in self.BETAS for l in self.LAMBDAS]

    default = 0  # first entries of run.m's grid: m = k, beta = 0.01, lambda = 0

    def units(self):
        out = []
        for m, b in itertools.product(self.MULTS, self.BETAS):
            idx = [i for i, c in enumerate(self.configs()) if c["m_mult"] == m and c["beta"] == b]
            out.append((idx, f"fmvacc_run('{{d}}', {{seed}}, '{{out}}', [{m}], {num(b)}, [0 1e-4 1 1e4])"))
        return out


class FastMICE(Method):
    name = "fastmice"; path = f"{OCT}/fastmice"
    GRID = [(20, 1000, 5, "euclidean"), (20, 1000, 3, "euclidean"), (20, 1000, 10, "euclidean"),
            (20, 1000, 5, "cosine")]

    def configs(self):
        return [dict(M=M, p=p, K=K, distance=dd) for M, p, K, dd in self.GRID]

    default = 0  # runFastMICE.m defaults: M = 20, p = 1000, K = 5, euclidean

    def units(self):
        return [([i], f"fastmice_run('{{d}}', {{seed}}, '{{out}}', {c['M']}, {c['p']}, {c['K']}, {{{{'{c['distance']}'}}}})")
                for i, c in enumerate(self.configs())]


class SMVSC(Method):
    name = "smvsc"; path = f"{OCT}/smvsc"
    MULTS = [1, 2, 3]; LAMBDAS = [0.01, 1.0, 100.0]; INITS = ["first", "rand"]

    def configs(self):
        return [dict(m_mult=m, lam=l, init=i, d_mult=1) for m in self.MULTS for l in self.LAMBDAS for i in self.INITS]

    @property
    def default(self):
        return self.configs().index(dict(m_mult=1, lam=1.0, init="first", d_mult=1))  # demoqp.m: lambda=1, d=k, anchor k

    def units(self):
        return split_units(self, lambda c: "smvsc_run('{{d}}', {{seed}}, '{{out}}', [{}], [{}], {{{{'{}'}}}}, 1)".format(
            c["m_mult"], num(c["lam"]), c["init"]),
            "smvsc_run('{d}', {seed}, '{out}', [1 2 3], [0.01 1 100], {{'first','rand'}}, 1)")


class FPMVS(SMVSC):
    name = "fpmvs"
    LAMBDAS = [0.0]

    def configs(self):
        return [dict(m_mult=m, lam=0.0, init=i, d_mult=1) for m in self.MULTS for i in self.INITS]

    @property
    def default(self):
        return self.configs().index(dict(m_mult=1, lam=0.0, init="first", d_mult=1))  # demoqp_lmd0.m: anchor=k, d=k

    def units(self):
        return split_units(self, lambda c: "smvsc_run('{{d}}', {{seed}}, '{{out}}', [{}], [0], {{{{'{}'}}}}, 1)".format(
            c["m_mult"], c["init"]),
            "smvsc_run('{d}', {seed}, '{out}', [1 2 3], [0], {{'first','rand'}}, 1)")


class FMCNOF(Method):
    name = "fmcnof"; path = f"{OCT}/fmcnof"
    ADDS = [3, 7, 9]  # main.m: m = s+3 (default); comments: s+7 (Caltech7/20, AwA, Reuters), s+9 (NUS)

    def configs(self):
        return [dict(m_add=a) for a in self.ADDS]

    default = 0

    def units(self):
        return split_units(self, lambda c: "fmcnof_run('{{d}}', {{seed}}, '{{out}}', [{}])".format(c["m_add"]),
                           "fmcnof_run('{d}', {seed}, '{out}', [3 7 9])")


class FDAGF(Method):
    name = "fdagf"; path = f"{OCT}/fdagf"
    ALPHAS = [1e-5, 1e-1, 1e1, 1e3]; LMDS = [1e1, 1e3, 1e5]  # paper grid, R = 4 anchor sets {k, 2k, 3k, 4k}

    def configs(self):
        return [dict(alpha=a, lmd=l, R=4) for a in self.ALPHAS for l in self.LMDS]

    @property
    def default(self):
        return self.configs().index(dict(alpha=1e3, lmd=1e1, R=4))  # demo.m (yaleA): alpha = 1000, lmd = 10

    def units(self):
        return split_units(self, lambda c: "fdagf_run('{{d}}', {{seed}}, '{{out}}', [{}], [{}], 4)".format(
            num(c["alpha"]), num(c["lmd"])),
            "fdagf_run('{d}', {seed}, '{out}', [1e-5 1e-1 1e1 1e3], [1e1 1e3 1e5], 4)")


class FMGM(Method):
    name = "fmgm"; path = f"{OCT}/fmgm"
    AMULTS = [0.5, 1.0, 2.0]  # x the demo's numanchors = 2^round(log2(round(sqrt(n*5)))); knn = 5

    def configs(self):
        return [dict(anchor_mult=a, knn=5) for a in self.AMULTS]

    default = 1

    def units(self):
        return split_units(self, lambda c: "fmgm_run('{{d}}', {{seed}}, '{{out}}', [{}], 5)".format(c["anchor_mult"]),
                           "fmgm_run('{d}', {seed}, '{out}', [0.5 1 2], 5)")


METHODS = {m.name: m for m in [UDBGL(), FMVACC(), FastMICE(), SMVSC(), FPMVS(), FMCNOF(), FDAGF(), FMGM()]}


def raw_path(method, d, seed, u):
    return f"{RAW}/{method}/{d}/s{seed}_u{u}.mat"


def unit_done(method, d, seed, u):
    """a unit is done if its file exists, or if the whole-grid file exists (unit 'all' or the last unit of a
    split_units method, which contains every config)."""
    if os.path.exists(raw_path(method, d, seed, u)) or os.path.exists(f"{RAW}/{method}/{d}/s{seed}_uall.mat"):
        return True
    M = METHODS[method]
    units = M.units()
    full = [v for v, (idx, _) in enumerate(units) if len(idx) == len(M.configs())]
    return any(os.path.exists(raw_path(method, d, seed, v)) for v in full)


def build_queue(methods, datasets, seeds_L):
    jobs = []
    for prio in (1, 2, 3, 4):
        for mname in methods:
            M = METHODS[mname]
            units = M.units()
            dunit = [u for u, (idx, _) in enumerate(units) if M.default in idx][0]
            for d in datasets:
                if prio == 1:  # protocol O: every config once (skip units contained in a larger unit)
                    sel = [(O_SEED, u) for u in range(len(units))
                           if not any(set(units[u][0]) < set(units[v][0]) for v in range(len(units)))]
                elif prio == 2:
                    sel = [(s, dunit) for s in seeds_L]
                elif prio == 3:
                    sel = [(s, u) for s in seeds_L[:10] for u in range(len(units)) if u != dunit]
                else:
                    sel = [(s, u) for s in seeds_L[10:] for u in range(len(units)) if u != dunit]
                for s, u in sel:
                    jobs.append((prio, mname, d, s, u))
    return jobs


ITEM3 = ["fpmvs", "udbgl", "fmvacc", "fastmice"]
ITEM4 = ["smvsc", "fmcnof", "fdagf", "fmgm"]
# methods 1-3 of the task first ("prefer finishing methods 1-3 over breadth in item 4")
# protocol O + default x 20 seeds for item 3, then the same (cheap) for item 4, then the grids (seeds 0..9) of
# item 3 (FastMICE last: by far the most expensive), then seeds 10..19, then item-4 grids
DEFAULT_STAGES = [(1, ITEM3), (2, ITEM3), (1, ITEM4), (2, ITEM4), (3, ["fpmvs", "udbgl", "fmvacc"]), (3, ["fastmice"]),
                  (4, ["fpmvs", "udbgl", "fmvacc"]), (3, ITEM4), (4, ["fastmice"]), (4, ITEM4)]


def build_queue_staged(stages, datasets, seeds_L):
    jobs = []
    for prio, methods in stages:
        jobs += [j for j in build_queue(methods, datasets, seeds_L) if j[0] == prio]
    return jobs


def run_job(job, log_dir):
    prio, mname, d, s, u = job
    M = METHODS[mname]
    out = raw_path(mname, d, s, u)
    if unit_done(mname, d, s, u):
        return None
    os.makedirs(os.path.dirname(out), exist_ok=True)
    call = M.units()[u][1].format(d=d, seed=s, out=out + ".tmp.mat")
    cmd = ["octave-cli", "--no-gui", "-q", "--eval", f"addpath('{M.path}'); {call}"]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    log = open(f"{log_dir}/{mname}_{d}.log", "a")
    log.write(f"### {time.strftime('%H:%M:%S')} {' '.join(cmd[-1:])}\n"); log.flush()
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd="/tmp")
    return p, out, log, time.time(), job


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--data", nargs="+", default=DEV_ORDER)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--max_prio", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=7200)
    ap.add_argument("--timeout_per_config", type=float, default=0.0,
                    help="skip rule of the protocol (> 15 min per run): job timeout = this x configs in the unit; a "
                         "(method, dataset) pair whose job times out is dropped from the rest of the queue")
    ap.add_argument("--skip", nargs="*", default=[], help="method:dataset pairs already known to exceed the per-run limit")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--staged", action="store_true", help="item-3 methods before item-4 methods (DEFAULT_STAGES)")
    args = ap.parse_args()
    for d in args.data:
        common.check_dev(d)
    if args.staged:
        stages = [(p, [m for m in ms if m in args.methods]) for p, ms in DEFAULT_STAGES]
        jobs = [j for j in build_queue_staged(stages, args.data, list(range(args.seeds))) if j[0] <= args.max_prio]
    else:
        jobs = [j for j in build_queue(args.methods, args.data, list(range(args.seeds))) if j[0] <= args.max_prio]
    jobs = [j for j in jobs if not unit_done(j[1], j[2], j[3], j[4])]
    skipped = {tuple(x.split(":")) for x in args.skip}
    jobs = [j for j in jobs if (j[1], j[2]) not in skipped]
    print(f"{len(jobs)} jobs pending", flush=True)
    if args.dry:
        for j in jobs[:20]:
            print(j, METHODS[j[1]].units()[j[4]][1].format(d=j[2], seed=j[3], out="OUT"))
        return
    log_dir = (WS + "/baselines/logs/octave")
    os.makedirs(log_dir, exist_ok=True)
    running = []
    stats = open(f"{log_dir}/_jobs.tsv", "a")
    qi = 0
    wfile = f"{log_dir}/WORKERS"  # optional: number of concurrent workers, re-read every second
    while qi < len(jobs) or running:
        workers = args.workers
        try:
            workers = int(open(wfile).read().strip())
        except (OSError, ValueError):
            pass
        while len(running) < workers and qi < len(jobs):
            if (jobs[qi][1], jobs[qi][2]) in skipped:
                qi += 1
                continue
            r = run_job(jobs[qi], log_dir); qi += 1
            if r is not None:
                running.append(r)
        time.sleep(1.0)
        for r in list(running):
            p, out, log, t0, job = r
            rc = p.poll()
            lim = args.timeout
            if args.timeout_per_config > 0:
                lim = args.timeout_per_config * len(METHODS[job[1]].units()[job[4]][0])
            if rc is None and time.time() - t0 > lim:
                p.kill(); rc = -9
                if args.timeout_per_config > 0:
                    skipped.add((job[1], job[2]))
                    with open(f"{log_dir}/_skipped.tsv", "a") as fsk:
                        fsk.write(f"{job[1]}\t{job[2]}\t{job[3]}\t{job[4]}\t{time.time() - t0:.0f}s > {lim:.0f}s\n")
            if rc is not None:
                running.remove(r)
                ok = rc == 0 and os.path.exists(out + ".tmp.mat")
                if ok:
                    os.replace(out + ".tmp.mat", out)
                log.write(f"### exit {rc} after {time.time() - t0:.1f}s ok={ok}\n"); log.close()
                stats.write(f"{job[0]}\t{job[1]}\t{job[2]}\t{job[3]}\t{job[4]}\t{rc}\t{time.time() - t0:.1f}\t{int(ok)}\n")
                stats.flush()


if __name__ == "__main__":
    main()
