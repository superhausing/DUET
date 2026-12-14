"""Build every table (Markdown + CSV) and figure (PNG + PDF) of the paper from the raw result files.
Usage: python scripts/make_results.py --raw <results>/raw --out <results>
Conventions
  label-free : DUET single configuration; baselines = author-default configuration, 10-seed consensus readout.
  label-tuned: DUET = best (by ACC) of its 3-configuration grid {all geometries, ru only, zs + zu}; baselines = best
               configuration of the author grid at a fixed seed (field convention).
All DUET numbers are means over 5 k-means readouts (seeds 777..781)."""
import argparse, csv, glob, json, os
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABEL = {"duet": "DUET", "coem": "co-EM", "fastmice": "FastMICE", "emvgclg": "EMVGC-LG", "rcagl": "RCAGL", "scmvc": "SCMVC",
         "gcfagg": "GCFAgg", "mflvc": "MFLVC", "alpc": "ALPC", "cvsp": "CVSP", "smvsc": "SMVSC", "fdagf": "FDAGF",
         "fmvacc": "FMVACC", "lmvsc": "LMVSC", "fmgm": "FMGM", "fpmvs": "FPMVS-CAG", "udbgl": "UDBGL", "fmcnof": "FMCNOF",
         "singleview": "Best single view"}
BASES = ["coem", "fastmice", "emvgclg", "rcagl", "scmvc", "gcfagg", "mflvc", "alpc", "cvsp", "smvsc", "fdagf", "fmvacc",
         "lmvsc", "fmgm", "fpmvs", "udbgl", "fmcnof", "singleview"]
MET = ["ACC", "NMI", "ARI"]
NEMENYI = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268,
           13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544}
BLUE, GREY, RED = "#1f6feb", "#9aa4b2", "#d1242f"


def ld(d):
    return {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(d, "*.json"))}


def mean_of(r):
    return r["mean"]


def wilcox(d):
    d = np.asarray(d)[np.isfinite(d)]
    return stats.wilcoxon(d).pvalue if len(d) > 5 and np.any(d != 0) else 1.0


class Results:
    def __init__(self, raw):
        self.raw = raw
        self.main = ld(f"{raw}/main"); self.names = sorted(self.main)
        self.grid = [self.main, ld(f"{raw}/grid/ru"), ld(f"{raw}/grid/zs-zu")]
        self.B = json.load(open(f"{raw}/baselines/baselines_metrics.json"))
        self.cvsp = json.load(open(f"{raw}/baselines/cvsp_acc.json"))
        self.ds = json.load(open(f"{raw}/datasets.json"))

    def duet(self, n, conv, i):
        if conv == "free":
            return self.main[n]["mean"][i]
        return max((G[n]["mean"] for G in self.grid if n in G), key=lambda r: r[0])[i]

    def base(self, m, n, conv, i):
        if m == "cvsp":
            if i:
                return np.nan
            v = self.cvsp.get(n, {}).get("O" if conv == "tuned" else "LR")
            return np.nan if v is None else v
        v = self.B.get(n, {}).get(m, {}).get("O" if conv == "tuned" else "LR")
        return v[i] if v else np.nan

    def matrix(self, conv, i):
        cols = ["duet"] + BASES
        M = np.array([[self.duet(n, conv, i)] + [self.base(m, n, conv, i) for m in BASES] for n in self.names], float)
        keep = [j for j in range(M.shape[1]) if np.isfinite(M[:, j]).sum() >= len(self.names) - 6]
        return M[:, keep], [cols[j] for j in keep]


def write_table(out, stem, header, rows, note=""):
    with open(f"{out}/tables/{stem}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    def fmt(v):
        if isinstance(v, str):
            return v
        if isinstance(v, (int, np.integer)):
            return str(v)
        return "—" if v is None or not np.isfinite(v) else f"{v:.2f}"
    md = ([note, ""] if note else []) + ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    return md


def cd_diagram(ranks, cols, title, fn):
    k, N = ranks.shape[1], ranks.shape[0]
    cd = NEMENYI[min(k, 20)] * np.sqrt(k * (k + 1) / (6 * N)); avg = ranks.mean(0); order = np.argsort(avg)
    fig, ax = plt.subplots(figsize=(8, 0.33 * k + 1.6))
    ax.set_xlim(1, k); ax.set_ylim(0, k + 1.5); ax.invert_xaxis(); ax.set_yticks([])
    for sp in ("left", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.xaxis.tick_top(); ax.set_xlabel("average rank (lower is better)"); ax.xaxis.set_label_position("top")
    for i, j in enumerate(order):
        yy = k - i; me = cols[j] == "duet"
        ax.plot([avg[j], avg[j]], [k + 1, yy], color="#555", lw=0.8); ax.plot(avg[j], yy, "o", color=BLUE if me else "#888", ms=5)
        ax.text(avg[j] - 0.08, yy, f"{LABEL[cols[j]]} ({avg[j]:.2f})", va="center", ha="left", fontsize=8, fontweight="bold" if me else "normal")
    ax.plot([k, k - cd], [k + 1.3, k + 1.3], color="k", lw=2); ax.text(k - cd / 2, k + 1.0, f"CD = {cd:.2f}", ha="center", va="top", fontsize=8)
    ax.set_title(title, fontsize=9, pad=28); fig.tight_layout(); fig.savefig(fn + ".png", dpi=200); fig.savefig(fn + ".pdf"); plt.close(fig)
    return cd


# ---------------------------------------------------------------------------------------------------------- sections
def sec_datasets(R, out):
    rows = [[n, R.ds[n]["n"], R.ds[n]["V"], R.ds[n]["k"], "/".join(map(str, R.ds[n]["dims"]))] for n in R.names]
    return ["## Table 1. Datasets", ""] + write_table(out, "T1_datasets", ["Dataset", "n", "views", "k", "view dims"], rows) + [""]


def sec_main(R, out):
    md = ["## Table 2. Main comparison (46 datasets, 19 methods)", "",
          "Per-dataset values: `tables/T2_main_<metric>_<convention>.csv`. Mean over datasets; average rank over datasets where",
          "every method has a value; W/T/L = DUET wins / ties (|diff| <= 0.05) / losses, Wilcoxon signed-rank p.", ""]
    summary = {}
    for conv, title in (("free", "label-free"), ("tuned", "label-tuned")):
        for i, met in enumerate(MET):
            M, cols = R.matrix(conv, i)
            hdr = ["Dataset"] + [LABEL[c] for c in cols]
            write_table(out, f"T2_main_{met}_{conv}", hdr, [[n] + list(M[r]) for r, n in enumerate(R.names)])
            comp = np.isfinite(M).all(1); ranks = np.array([stats.rankdata(-M[r]) for r in np.flatnonzero(comp)])
            rows = []
            for j, c in enumerate(cols):
                ok = np.isfinite(M[:, j]); d = M[ok, 0] - M[ok, j]
                wtl = "—" if j == 0 else f"{(d > 0.05).sum()}/{(np.abs(d) <= 0.05).sum()}/{(d < -0.05).sum()} (p={wilcox(d):.1e})"
                rows.append([LABEL[c], float(np.nanmean(M[:, j])), float(ranks.mean(0)[j]), wtl])
            fr = stats.friedmanchisquare(*[ranks[:, j] for j in range(ranks.shape[1])]).pvalue
            md += [f"### {met}, {title}", ""] + write_table(out, f"T2_summary_{met}_{conv}", ["Method", "Mean", f"Avg. rank ({comp.sum()} sets)", "DUET W/T/L"], rows)
            md += ["", f"Friedman p = {fr:.1e}.", ""]
            if i == 0:
                cd = cd_diagram(ranks, cols, f"ACC, {title} (Friedman p = {fr:.1e})", f"{out}/figures/F2_cd_{conv}")
                md += [f"Critical-difference diagram: `figures/F2_cd_{conv}.png` (Nemenyi CD = {cd:.2f}).", ""]
            summary[f"{met}_{conv}"] = {LABEL[c]: float(np.nanmean(M[:, j])) for j, c in enumerate(cols)}
    json.dump(summary, open(f"{out}/tables/summary.json", "w"), indent=1)
    return md


def grid_size(m, raw):
    f = os.path.join(raw, "baselines", "grid_sizes.json")
    return json.load(open(f)).get(m) if os.path.exists(f) else None


def sec_budget(R, out):
    rows = []
    for m in BASES:
        if m in ("cvsp", "singleview"):
            continue
        G = grid_size(m, R.raw)
        b = np.array([R.base(m, n, "tuned", 0) for n in R.names]); ok = np.isfinite(b)
        d1 = np.array([R.duet(n, "free", 0) for n in R.names])[ok] - b[ok]
        d3 = np.array([R.duet(n, "tuned", 0) for n in R.names])[ok] - b[ok]
        rows.append([LABEL[m], G if G else "—", float(b[ok].mean()), f"{d1.mean():+.2f} (p={wilcox(d1):.1e})", f"{d3.mean():+.2f} (p={wilcox(d3):.1e})"])
    note = ("Baselines: best of their author grid of G configurations (labels used). DUET with G = 1 uses no labels at all; "
            "DUET with G = 3 takes the label-best of its 3 configurations. ACC, 46 datasets.")
    return ["## Table 3. Search budget", ""] + write_table(out, "T3_budget", ["Baseline", "grid size G", "baseline ACC (best of G)", "DUET G = 1 (label-free) - baseline", "DUET G = 3 - baseline"], rows, note) + [""]


ABL = [("uniform_weights", "w/o agreement weighting (uniform geometry weights)"), ("self_teacher_only", "self-teacher only"),
       ("cross_teacher_only", "cross-teacher only"), ("no_prior", "w/o local prior"), ("no_smoothing", "w/o graph smoothing"),
       ("no_binary_raw_1hop", "w/o binary-sparse rule, one graph hop")]


def sec_ablation(R, out):
    full = np.array([R.main[n]["mean"] for n in R.names]); rows = [["DUET (full)"] + [f"{full[:, i].mean():.2f}" for i in range(3)]]
    for key, lab in ABL:
        A = ld(f"{R.raw}/ablation/{key}")
        x = np.array([A[n]["mean"] for n in R.names]); cells = []
        for i in range(3):
            d = x[:, i] - full[:, i]
            cells.append(f"{x[:, i].mean():.2f} ({d.mean():+.2f}, p={wilcox(d):.1e}, {(d > 0.05).sum()}/{(d < -0.05).sum()})")
        rows.append([lab] + cells)
    note = "Label-free single configuration, 46 datasets. Cells: mean (difference to full DUET, Wilcoxon p, wins/losses of the variant)."
    return ["## Table 4. Ablation study", ""] + write_table(out, "T4_ablation", ["Variant", "ACC", "NMI", "ARI"], rows, note) + [""]


def sec_alternative(R, out):
    S = json.load(open(f"{R.raw}/alternative/search90.json"))
    duet = np.array([R.main[n]["mean"] for n in R.names])
    lf = np.array([S[n]["search90_labelfree"]["mean"] for n in R.names]); lt = np.array([S[n]["search90_labeltuned"]["mean"] for n in R.names])
    rows = [["DUET: one fused configuration, no labels"] + [float(duet[:, i].mean()) for i in range(3)],
            ["search over 90 configurations + label-free selection (silhouette x centrality)"] + [float(lf[:, i].mean()) for i in range(3)],
            ["search over 90 configurations + label-tuned selection (uses labels; reference)"] + [float(lt[:, i].mean()) for i in range(3)]]
    d = duet[:, 0] - lf[:, 0]
    note = (f"Fusion versus selection (46 datasets). DUET vs label-free selection, ACC: {d.mean():+.2f}, W/L {(d > 0.05).sum()}/{(d < -0.05).sum()}, p={wilcox(d):.1e}. "
            "The 90 configurations: 5 input geometries x 3 cross-teacher weights x 3 prior weights x 2 anchor normalisations.")
    return ["## Table 5. Fusion versus configuration selection", ""] + write_table(out, "T5_fusion_vs_selection", ["Approach", "ACC", "NMI", "ARI"], rows, note) + [""]


def sec_theory(R, out):
    C = ld(f"{R.raw}/agreement_diagnostics"); pts, pairs, G = [], [], []
    for n, r in C.items():
        grp = defaultdict(list)
        for rec in r["cert"]:
            grp[(rec[0], rec[1])].append(rec)
        for recs in grp.values():
            recs = np.array(recs); Rb = (recs[:, 3] + recs[:, 4]) / 2; A = recs[:, 5]; N = recs[:, 6]; J = (1 + A) / 2 - Rb
            pts += [[a, rr, j] for a, rr, j in zip(A, Rb, J)]
            for i in range(len(recs)):
                for j in range(i + 1, len(recs)):
                    if abs(Rb[i] - Rb[j]) >= 0.01:
                        pairs.append([abs(J[i] - J[j]) < abs(A[i] - A[j]) / 2, np.sign(A[i] - A[j]) == np.sign(Rb[i] - Rb[j]),
                                      np.sign(N[i] - N[j]) == np.sign(Rb[i] - Rb[j]), np.sign(N[i] - N[j]) == np.sign(A[i] - A[j])])
        c = np.array(r["cert"])
        for g in np.unique(c[:, 2]):
            s = c[c[:, 2] == g]; G.append([s[:, 5].mean(), ((s[:, 3] + s[:, 4]) / 2).mean()])
    pts = np.array(pts); P = np.array(pairs, bool); G = np.array(G)
    rows = [["Corollary 2 condition |J_g - J_h| < |A_g - A_h| / 2 holds", f"{100 * P[:, 0].mean():.1f}% of geometry pairs"],
            ["agreement orders a pair by accuracy, condition met (guaranteed 100%)", f"{100 * P[P[:, 0], 1].mean():.1f}%"],
            ["agreement orders a pair by accuracy, all pairs (chance 50%)", f"{100 * P[:, 1].mean():.1f}%"],
            ["NMI agreement orders a pair by accuracy, all pairs", f"{100 * P[:, 2].mean():.1f}%"],
            ["NMI and matched agreement give the same order", f"{100 * P[:, 3].mean():.1f}%"],
            ["Spearman(agreement, mean teacher accuracy), dataset x geometry", f"{stats.spearmanr(G[:, 0], G[:, 1]).correlation:.3f}"],
            ["mean joint-error mass J", f"{pts[:, 2].mean():.3f}"]]
    note = f"{len(pts)} (dataset, budget, seed, geometry) cases, {len(P)} geometry pairs with |accuracy difference| >= 0.01. Labels are used only here."
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.6))
    sc = axs[0].scatter((1 + pts[:, 0]) / 2, pts[:, 1], c=pts[:, 2], s=3, cmap="viridis", alpha=0.5)
    axs[0].plot([0.5, 1], [0.5, 1], "k--", lw=0.8); axs[0].set_xlabel("(1 + A) / 2  (label-free)"); axs[0].set_ylabel("mean teacher accuracy R")
    fig.colorbar(sc, ax=axs[0], label="joint-error mass J"); axs[0].set_title("R = (1 + A)/2 - J (Theorem 1)", fontsize=9)
    axs[1].bar(["condition met", "all pairs"], [100 * P[P[:, 0], 1].mean(), 100 * P[:, 1].mean()], color=[BLUE, GREY])
    axs[1].axhline(50, color="k", lw=0.6, ls=":"); axs[1].set_ylim(0, 105); axs[1].set_ylabel("geometry pairs ordered correctly (%)")
    axs[1].set_title(f"Corollary 2 condition holds in {100 * P[:, 0].mean():.0f}% of pairs", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{out}/figures/F3_agreement_theory.png", dpi=200); fig.savefig(f"{out}/figures/F3_agreement_theory.pdf"); plt.close(fig)
    return ["## Table 6. Validation of the agreement-accuracy identity (figure `figures/F3_agreement_theory.png`)", ""] + \
        write_table(out, "T6_theory_validation", ["Quantity", "Value"], rows, note) + [""]


def sec_sensitivity(R, out):
    base = f"{R.raw}/sensitivity"
    if not os.path.isdir(base):
        return []
    PAR = [("tau", r"$\tau$", ["0.03", "0.1", "0.3", "1.0"], "0.1"), ("lam", r"$\lambda$", ["0.1", "1", "10"], "1"),
           ("snn", r"$s$ (prior neighbours)", ["5", "10", "20"], "10"), ("budgets", "anchor budgets", ["1", "1-2-5", "1-2-5-10"], "1-2-5")]
    some = ld(f"{base}/tau_0.03"); S16 = sorted(some)
    fig, axs = plt.subplots(1, 4, figsize=(12, 2.9)); rows = []
    for ax, (key, lab, vals, dflt) in zip(axs, PAR):
        acc, nmi = [], []
        for v in vals:
            D = R.main if v == dflt else ld(f"{base}/{key}_{v}")
            ok = [n for n in S16 if n in D]
            acc.append(np.mean([D[n]["mean"][0] for n in ok]) if len(ok) == len(S16) else np.nan)
            nmi.append(np.mean([D[n]["mean"][1] for n in ok]) if len(ok) == len(S16) else np.nan)
            rows.append([key, v + (" (default)" if v == dflt else ""), acc[-1], nmi[-1]])
        x = np.arange(len(vals)); ax.plot(x, acc, "o-", color=BLUE, label="ACC"); ax.plot(x, nmi, "s--", color=GREY, label="NMI")
        ax.set_xticks(x); ax.set_xticklabels(vals, fontsize=8); ax.set_xlabel(lab); ax.set_ylim(np.nanmin(nmi + acc) - 5, np.nanmax(nmi + acc) + 3)
        ax.axvline(vals.index(dflt), color="k", lw=0.5, ls=":")
    axs[0].set_ylabel("mean over 16 datasets"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{out}/figures/F4_sensitivity.png", dpi=200); fig.savefig(f"{out}/figures/F4_sensitivity.pdf"); plt.close(fig)
    note = "Mean over 16 datasets (" + ", ".join(S16) + "); one parameter changed at a time."
    return ["## Table 7. Parameter sensitivity (figure `figures/F4_sensitivity.png`)", ""] + write_table(out, "T7_sensitivity", ["Parameter", "Value", "ACC", "NMI"], rows, note) + [""]


def sec_noise(R, out):
    base = f"{R.raw}/noise"
    if not os.path.isdir(base):
        return []
    co = json.load(open(f"{R.raw}/baselines/noise_coem.json")); D = [R.main, ld(f"{base}/noise_1"), ld(f"{base}/noise_2")]
    S6 = sorted(n for n in D[1] if n in D[2] and n in co); rows = []
    for n in S6:
        rows.append([n] + [D[r][n]["mean"][0] for r in range(3)] + [co[n][str(r)] for r in range(3)])
    mean = ["Mean"] + [float(np.mean([r[j] for r in rows])) for j in range(1, 7)]; rows.append(mean)
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 1, 2], mean[1:4], "o-", color=BLUE, label="DUET"); ax.plot([0, 1, 2], mean[4:7], "s--", color=RED, label="co-EM")
    ax.set_xticks([0, 1, 2]); ax.set_xlabel("appended pure-noise views"); ax.set_ylabel(f"mean ACC ({len(S6)} datasets)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/figures/F5_noise_views.png", dpi=200); fig.savefig(f"{out}/figures/F5_noise_views.pdf"); plt.close(fig)
    note = "ACC with 0 / 1 / 2 appended Gaussian noise views (100-d, fixed seed). DUET: label-free single configuration; co-EM: default configuration."
    return ["## Table 8. Robustness to noise views (figure `figures/F5_noise_views.png`)", ""] + \
        write_table(out, "T8_noise_views", ["Dataset", "DUET 0", "DUET 1", "DUET 2", "co-EM 0", "co-EM 1", "co-EM 2"], rows, note) + [""]


def sec_time(R, out):
    tm = json.load(open(f"{R.raw}/baselines/time.json"))
    meth = ["coem", "fastmice", "emvgclg", "rcagl", "scmvc", "gcfagg", "mflvc", "alpc", "smvsc", "fdagf", "fmvacc", "lmvsc", "fmgm", "fpmvs", "udbgl", "fmcnof"]
    tD = {n: R.main[n].get("time", R.main[n].get("t")) for n in R.names}
    rows = [["DUET", float(np.median(list(tD.values()))), float(np.mean(list(tD.values()))), len(tD)]]
    for m in meth:
        v = [tm[n][m] for n in R.names if tm[n].get(m)]
        if v:
            rows.append([LABEL[m], float(np.median(v)), float(np.mean(v)), len(v)])
    fig, ax = plt.subplots(figsize=(5, 3.4)); nn = np.array([R.ds[n]["n"] for n in R.names])
    ax.loglog(nn, [tD[n] for n in R.names], "o", color=BLUE, ms=4, label="DUET")
    for m, c in (("coem", RED), ("fastmice", "#9a6700"), ("emvgclg", "#8250df"), ("scmvc", "#57606a")):
        v = [(R.ds[n]["n"], tm[n][m]) for n in R.names if tm[n].get(m)]
        ax.loglog([a for a, _ in v], [b for _, b in v], ".", color=c, ms=4, label=LABEL[m])
    sc = os.path.join(R.raw, "scalability.json")
    if os.path.exists(sc):
        S = json.load(open(sc))
        if S.get("synthetic"):
            ax.loglog([r["n"] for r in S["synthetic"]], [r["time"] for r in S["synthetic"]], "^-", color=BLUE, ms=5, label="DUET (synthetic, up to 200k)")
    ax.set_xlabel("n (samples)"); ax.set_ylabel("seconds (10 runs / full model)"); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(f"{out}/figures/F6_runtime.png", dpi=200); fig.savefig(f"{out}/figures/F6_runtime.pdf"); plt.close(fig)
    note = ("Wall-clock seconds. DUET: one full model (4 geometries x 2 teachers x 10 anchor seeds x 3 budgets, readout included). "
            "Baselines: sum over 10 seeds of the default configuration (deep methods and co-EM / LMVSC on GPU, the MATLAB methods in "
            "single-threaded Octave). Shared machine, so times are upper bounds.")
    md = ["## Table 9. Running time (figure `figures/F6_runtime.png`)", ""] + write_table(out, "T9_runtime", ["Method", "median s", "mean s", "#datasets"], rows, note) + [""]
    if os.path.exists(sc):
        S = json.load(open(sc)); r2 = [[r.get("dataset", "synthetic"), r["n"], r["time"], r["gpu_mem_gb"], r["acc"]] for r in S["real"] + S["synthetic"]]
        md += ["### Scalability", ""] + write_table(out, "T9b_scalability", ["Data", "n", "seconds", "peak GPU memory (GB)", "ACC"], r2) + [""]
    return md


def fig_convergence(R, out):
    f = os.path.join(R.raw, "convergence.json")
    if not os.path.exists(f):
        return []
    C = json.load(open(f)); fig, axs = plt.subplots(1, len(C), figsize=(3.2 * len(C), 2.8))
    for ax, (n, d) in zip(np.atleast_1d(axs), C.items()):
        for key, h in d.items():
            h = np.array(h); gap = (h[:-1] - h[-1]) / max(abs(h[-1]), 1e-300)
            ax.semilogy(np.arange(1, len(gap) + 1), np.maximum(gap, 1e-15), lw=0.9, ls="-" if key.endswith("self") else "--", label=key)
        ax.set_title(n, fontsize=9); ax.set_xlabel("FISTA iteration"); ax.tick_params(labelsize=7); ax.set_xlim(0, 60)
    np.atleast_1d(axs)[0].set_ylabel("relative objective gap"); np.atleast_1d(axs)[-1].legend(fontsize=5)
    fig.tight_layout(); fig.savefig(f"{out}/figures/F7_convergence.png", dpi=200); fig.savefig(f"{out}/figures/F7_convergence.pdf"); plt.close(fig)
    return ["## Figure 7. Convergence of the teacher-graph problems: `figures/F7_convergence.png`", ""]


def fig_tsne(R, out):
    f = os.path.join(R.raw, "tsne.npz")
    if not os.path.exists(f):
        return []
    z = np.load(f); names = sorted({k.split("/")[0] for k in z.files})
    fig, axs = plt.subplots(2, len(names), figsize=(3.2 * len(names), 6.2))
    for j, n in enumerate(names):
        for i, (tag, lab) in enumerate((("concat", "concatenated views"), ("duet", "DUET embedding"))):
            P = z[f"{n}/{tag}"]; axs[i, j].scatter(P[:, 0], P[:, 1], c=z[f"{n}/y"], s=2, cmap="tab20"); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
            axs[i, j].set_title(f"{n}: {lab}", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/figures/F8_tsne.png", dpi=200); fig.savefig(f"{out}/figures/F8_tsne.pdf"); plt.close(fig)
    return ["## Figure 8. t-SNE of the fused embedding: `figures/F8_tsne.png`", ""]


def sec_calibration(R, out):
    f = os.path.join(R.raw, "baselines", "calibration.md")
    return ["## Table 10. Calibration of the deep baselines against their papers", ""] + open(f).read().strip().splitlines() + [""] if os.path.exists(f) else []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/tables", exist_ok=True); os.makedirs(f"{a.out}/figures", exist_ok=True)
    R = Results(a.raw)
    md = ["# DUET: all result tables", "", "Generated by `DUET/scripts/make_results.py` from `raw/`. CSV versions are in `tables/`.", ""]
    for sec in (sec_datasets, sec_main, sec_budget, sec_ablation, sec_alternative, sec_theory,
                sec_sensitivity, sec_noise, sec_time, fig_convergence, fig_tsne, sec_calibration):
        md += sec(R, a.out)
    open(f"{a.out}/tables/ALL_TABLES.md", "w").write("\n".join(md) + "\n")
    print(f"wrote {a.out}/tables/ALL_TABLES.md")


if __name__ == "__main__":
    main()
