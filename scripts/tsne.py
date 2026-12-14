"""2-D t-SNE of the DUET fused embedding vs the concatenated z-scored views, coloured by the ground truth.
Example: python scripts/tsne.py --data Handwritten MSRCv1 BBCSport --out results/tsne.npz"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from sklearn.manifold import TSNE
from duet import DUET, load, standardize


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = {}
    for name in a.data:
        views, y = load(name); k = int(y.max()) + 1
        E = DUET().embed(views, k).cpu().numpy()
        raw = np.concatenate([standardize(X) / np.sqrt(X.shape[1]) for X in views], 1)
        for tag, M in (("duet", E), ("concat", raw)):
            out[f"{name}/{tag}"] = TSNE(2, init="pca", random_state=0, perplexity=30).fit_transform(M.astype(np.float32))
        out[f"{name}/y"] = y
        print(name, "done", flush=True)
    np.savez(a.out, **out)


if __name__ == "__main__":
    main()
