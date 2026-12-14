"""Shared helpers for the baseline runs (cache format, provenance, dataset access).

Cache format, one file per (method, dataset):
  <workspace>/cache/baselines/<method>/<dataset>.npz      protocol L (many seeds, own grid)
  <workspace>/cache/baselines/<method>/<dataset>_O.npz    protocol O (one fixed seed, author grid)
keys: L int16 (S, C, n) | configs JSON list of dicts | seeds int (S,) | time float (S, C) seconds per run |
      U float16 (S, C, n, k) [optional] | default_config int (index into configs, protocol-L default) |
      method, dataset, k, n, note (str), provenance (JSON str)
"""
import os
WS = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."]*2)))
import hashlib, json, os, sys, time
sys.path.insert(0, os.path.join(WS, "baselines", "legacy"))
import numpy as np

ROOT = WS
CACHE = f"{ROOT}/cache/baselines"
RESULTS = f"{ROOT}/results/baselines"
CONV = f"{ROOT}/data/conv"
U_LIMIT_BYTES = 300 * 1024 ** 2


def md5(path):
    try:
        return hashlib.md5(open(path, "rb").read()).hexdigest()
    except OSError:
        return None


def provenance(extra=None):
    p = dict(core_md5=md5(f"{ROOT}/baselines/legacy/core.py"), data_md5=md5(f"{ROOT}/baselines/legacy/data.py"),
             host=os.uname().nodename, date=time.strftime("%Y-%m-%d %H:%M:%S"))
    if extra:
        p.update(extra)
    return json.dumps(p)


def check_dev(name):
    import data
    split = data.REGISTRY[name][1]
    if split != "dev" and os.environ.get("BASELINES_ALLOW_HOLDOUT") != "1":
        raise SystemExit(f"{name} is a {split} dataset; set BASELINES_ALLOW_HOLDOUT=1 only when allowed")
    return split


def save_cache(method, dataset, L, configs, seeds, times, U=None, default_config=0, k=None, note="",
               suffix="", extra=None):
    os.makedirs(f"{CACHE}/{method}", exist_ok=True)
    fn = f"{CACHE}/{method}/{dataset}{suffix}.npz"
    L = np.asarray(L)
    assert L.ndim == 3 and L.shape[0] == len(seeds) and L.shape[1] == len(configs), L.shape
    save = dict(L=L.astype(np.int16), configs=json.dumps(configs), seeds=np.asarray(seeds, dtype=np.int64),
                time=np.asarray(times, dtype=np.float64), default_config=int(default_config),
                method=method, dataset=dataset, k=int(k if k is not None else L.max() + 1), n=int(L.shape[2]),
                note=note, provenance=provenance())
    if U is not None:
        U = np.asarray(U, dtype=np.float16)
        if U.nbytes > U_LIMIT_BYTES:
            save["note"] = (note + f" | U skipped ({U.nbytes / 1024 ** 2:.0f} MB > 300 MB)").strip(" |")
        else:
            save["U"] = U
    if extra:
        save.update(extra)
    tmp = fn + ".tmp.npz"
    np.savez(tmp, **save)
    os.replace(tmp, fn)
    return fn


def load_cache(method, dataset, suffix=""):
    z = np.load(f"{CACHE}/{method}/{dataset}{suffix}.npz", allow_pickle=False)
    out = {k: z[k] for k in z.files}
    out["configs"] = json.loads(str(out["configs"]))
    return out
