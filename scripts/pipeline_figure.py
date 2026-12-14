"""Schematic of the DUET pipeline (Figure 1).  python scripts/pipeline_figure.py --out results/figures/F1_pipeline"""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec="#444", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.8, color="#444"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    fig, ax = plt.subplots(figsize=(11.8, 3.6)); ax.set_xlim(0, 11.8); ax.set_ylim(0, 3.6); ax.axis("off")
    box(ax, 0.1, 1.4, 1.3, 0.8, "views\nX_1 ... X_V", "#eef2f7")
    geos = ["z-score / sqrt(d)", "z-score + unit rows", "raw + unit rows", "auto (sparsity)"]
    for i, g in enumerate(geos):
        y = 2.85 - i * 0.8
        box(ax, 1.9, y, 1.6, 0.55, f"geometry g{i + 1}\n{g}", "#dbe9fb"); arrow(ax, 1.4, 1.8, 1.9, y + 0.27)
        box(ax, 3.9, y, 1.3, 0.55, "graph smoothing\n(given / kNN)", "#e8f5e9"); arrow(ax, 3.5, y + 0.27, 3.9, y + 0.27)
        box(ax, 5.6, y + 0.02, 1.55, 0.24, "self-teacher graph", "#fff4d6"); box(ax, 5.6, y + 0.29, 1.55, 0.24, "cross-teacher graph", "#fde2d6")
        arrow(ax, 5.2, y + 0.27, 5.6, y + 0.27)
        box(ax, 7.5, y, 1.25, 0.55, "agreement A_g\n-> weight pi_g", "#ede7f6"); arrow(ax, 7.15, y + 0.27, 7.5, y + 0.27)
        arrow(ax, 8.75, y + 0.27, 9.2, 1.8)
    box(ax, 9.2, 1.35, 1.35, 0.9, "fusion\nsum sqrt(pi_g)\n[U_self, U_cross]", "#e3f2fd"); box(ax, 10.85, 1.45, 0.8, 0.7, "k-means\nlabels", "#eef2f7")
    arrow(ax, 10.55, 1.8, 10.85, 1.8)
    ax.text(6.2, 0.05, "dual teachers per pseudo-view: self = centroids under its own anchor graph, cross = centroids under the other views' graphs;\n"
                       "pi = softmax(A / tau): entropy-regularised maximiser of the accuracy proxy (1 + A)/2 (Theorem 1, Corollary 3)",
            ha="center", va="bottom", fontsize=7, color="#333")
    fig.savefig(a.out + ".png", dpi=200, bbox_inches="tight"); fig.savefig(a.out + ".pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
