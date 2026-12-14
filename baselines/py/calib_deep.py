"""Calibration of the deep baselines (deep_mvc.py) against the papers, on the paper datasets we hold
(BDGP, Prokaryotic, Hdigit, CIFAR10 = the same feature sets as in the authors' loaders).
Variants per (method, dataset):
  official : the official script's per-dataset settings (epochs, fixed seed) and the official loader's scaling
             (raw for these four datasets); run at the official seed and seeds 0..S-1
  wrapper  : our 46-set protocol (min-max scaling, argparse-default epochs), same seeds
  raw_default / minmax_official : the two single-factor ablations between the two
For SCMVC the paper protocol (keep the epoch with the best ACC w.r.t. labels) is also recorded as a diagnostic.
Labels are used only to compute ACC.  Output: <workspace>/cache/tmp/calib/results.jsonl
Usage: python -I calib_deep.py --method mflvc --data BDGP Prokaryotic --seeds 5 --variants official wrapper"""
import os
WS = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."]*2)))
import argparse, json, os, sys, time, copy
sys.path.insert(0, os.path.join(WS, "baselines", "legacy")); sys.path.insert(0, (WS + "/baselines/py"))
import numpy as np
import torch
import deep_mvc as D
import data

OUT = os.path.join(WS, "cache", "tmp") + "/calib/results.jsonl"
# official per-dataset overrides (train.py of each repo) and official seeds; None = dataset not in the official script
OFFICIAL = {
    "mflvc": {"BDGP": (dict(con_epochs=10), 10)},
    "gcfagg": {"Hdigit": (dict(fine_tune_epochs=100), 10), "Prokaryotic": (dict(fine_tune_epochs=50), 10),
               "CIFAR10": (dict(fine_tune_epochs=10), 10)},
    "scmvc": {"BDGP": (dict(con_epochs=10), 30), "Prokaryotic": (dict(con_epochs=20), 10000),
              "CIFAR10": (dict(con_epochs=10), 10)},
}
DEFAULT_SEED = 10  # official scripts' seed for datasets without an entry (MFLVC/GCFAgg/SCMVC all use 10 mostly)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(D.RUN))
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--variants", nargs="+", default=["official", "wrapper"])
    a = ap.parse_args()
    torch.set_num_threads(4)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l); done.add((r["method"], r["dataset"], r["variant"], r["seed"]))
    for d in a.data:
        Xs_np, y = data.load(d)
        k = int(y.max()) + 1
        ov, oseed = OFFICIAL[a.method].get(d, ({}, DEFAULT_SEED))
        for var in a.variants:
            scale = "raw" if var in ("official", "raw_default") else "minmax"
            cfg = copy.deepcopy(D.DEFAULTS[a.method])
            if var in ("official", "minmax_official"):
                cfg.update(ov)
            Xs = D.prep(Xs_np, scale)
            for s in [oseed] + list(range(a.seeds)):
                if (a.method, d, var, s) in done:
                    continue
                best = []
                if a.method == "scmvc":
                    cfg["epoch_cb"] = lambda ep, lab: best.append(D.acc(y, lab))
                torch.cuda.synchronize(); t0 = time.time()
                try:
                    lab, _ = D.RUN[a.method](Xs, k, s, cfg)
                except torch.cuda.OutOfMemoryError:
                    print("OOM", a.method, d, var, s, flush=True); torch.cuda.empty_cache(); continue
                t = time.time() - t0
                r = dict(method=a.method, dataset=d, variant=var, seed=s, official_seed=(s == oseed),
                         acc=float(D.acc(y, lab)), time=t, overrides=ov if var in ("official", "minmax_official") else {}, scale=scale)
                if best:
                    r["acc_best_epoch"] = float(max(best))
                with open(OUT, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print(json.dumps(r), flush=True)
                torch.cuda.empty_cache()
            del Xs


if __name__ == "__main__":
    main()
