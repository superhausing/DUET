"""Calibration table: paper ACC vs our runs (calib_deep.py results). Usage: python -I calib_table.py"""
import os
WS = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import json, collections
import numpy as np

# ACC reported in the method's own paper (own = True) or in a later paper's comparison table (source given)
PAPER = {
    ("mflvc", "BDGP"): (0.989, "MFLVC paper Tab. 2"),
    ("mflvc", "Prokaryotic"): (0.472, "SCMVC paper Tab. III (GCFAgg paper: 0.430)"),
    ("mflvc", "CIFAR10"): (0.991, "SCMVC paper Tab. IV"),
    ("gcfagg", "Hdigit"): (0.9744, "GCFAgg paper Tab. 3"),
    ("gcfagg", "Prokaryotic"): (0.6225, "GCFAgg paper Tab. 2"),
    ("gcfagg", "CIFAR10"): (0.9923, "GCFAgg paper Tab. 3"),
    ("gcfagg", "BDGP"): (0.987, "SCMVC paper Tab. III"),
    ("scmvc", "BDGP"): (0.992, "SCMVC paper Tab. III"),
    ("scmvc", "Prokaryotic"): (0.742, "SCMVC paper Tab. III"),
    ("scmvc", "CIFAR10"): (0.995, "SCMVC paper Tab. IV"),
}
VARS = ["official", "raw_default", "minmax_official", "wrapper"]


def main():
    R = collections.defaultdict(list)
    for l in open(os.path.join(WS, "cache", "tmp") + "/calib/results.jsonl"):
        r = json.loads(l)
        R[(r["method"], r["dataset"], r["variant"])].append(r)
    keys = sorted({(m, d) for m, d, v in R})
    print("| method | dataset | paper ACC (source) | official settings @ official seed | official settings, mean seeds 0-4 |"
          " raw + default epochs | min-max + official epochs | our 46-set wrapper (min-max + default epochs) |"
          " SCMVC best-epoch (paper protocol, official settings) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m, d in keys:
        p = PAPER.get((m, d))
        row = [m, d, f"{100 * p[0]:.1f} ({p[1]})" if p else "-"]
        for v in VARS:
            rs = R.get((m, d, v), [])
            os_ = [r["acc"] for r in rs if r["official_seed"]]
            ms = [r["acc"] for r in rs if not r["official_seed"]]
            if v == "official":
                row.append(f"{100 * os_[0]:.1f}" if os_ else "-")
            row.append(f"{100 * np.mean(ms):.1f} ± {100 * np.std(ms):.1f} (n={len(ms)})" if ms else "-")
        be = [r["acc_best_epoch"] for r in R.get((m, d, "official"), []) if "acc_best_epoch" in r and not r["official_seed"]]
        row.append(f"{100 * np.mean(be):.1f}" if be else "-")
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
