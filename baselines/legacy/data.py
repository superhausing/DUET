"""Dataset registry and loader for the JADE experiments.

All loaders return (Xs, y): Xs is a list of float64 arrays of shape (n, d_p) (raw, NOT standardized),
y is an int64 array of labels mapped to 0..k-1. Converted copies are cached as .npz under
data/npz/ so that repeated loads are fast. Downloaded .mat files are treated as untrusted data and
only parsed with scipy.io / h5py (no code execution).
"""
import os
import numpy as np
import scipy.io as sio
import scipy.sparse as sp

import os
ROOT = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
EXT = f"{ROOT}/ext"
GD = f"{ROOT}/data/raw/gdrive_awesome"
NPZ_DIR = f"{ROOT}/data/npz"

CZ = f"{EXT}/ChuanbinZhang_Multi-view-datasets"
# name -> (path, split). split in {"dev", "holdout", "extra", "unused"}
REGISTRY = {
    # ---- development set (labels already inspected in the plan's phase-0) ----
    "Yale": (f"{CZ}/Yale.mat", "dev"),
    "3Sources": (f"{CZ}/3Sources.mat", "dev"),
    "MSRCv1": (f"{EXT}/chenjie20_CVCL/datasets/MSRCv1.mat", "dev"),
    "Dermatology": (f"{EXT}/Tracesource_AEVC/datasets/Dermatology.mat", "dev"),
    "BBCSport": (f"{CZ}/BBCSport.mat", "dev"),
    "Prokaryotic": (f"{CZ}/Prokaryotic.mat", "dev"),
    "CUB": (f"{EXT}/wangemm_HAMC-ICML-2026/Data/CUB.mat", "dev"),
    "ProteinFold": (f"{CZ}/ProteinFold.mat", "dev"),
    "WebKB": (f"{CZ}/WebKB.mat", "dev"),
    "Caltech101-7": (f"{CZ}/Caltech101-7.mat", "dev"),
    "MFeat": (f"{EXT}/Tracesource_EMVGC-LG/dataset/MFeat.mat", "dev"),
    "Handwritten": (f"{CZ}/Handwritten.mat", "dev"),
    "LandUse-21": (f"{EXT}/XLearning-SCU_2021-CVPR-Completer/data/LandUse-21.mat", "dev"),
    "Caltech101-20": (f"{EXT}/XLearning-SCU_2021-CVPR-Completer/data/Caltech101-20.mat", "dev"),
    "NUS-WIDE": (f"{CZ}/NUS-WIDE.mat", "dev"),
    "OutdoorScene": (f"{CZ}/OutdoorScene.mat", "dev"),
    "Wikipedia": (f"{CZ}/Wikipedia.mat", "dev"),
    "Scene-15": (f"{EXT}/XLearning-SCU_2021-CVPR-Completer/data/Scene-15.mat", "dev"),
    "UCI": (f"{CZ}/UCI.mat", "unused"),  # view subset of Handwritten
    # ---- holdout set (planned; never evaluated before FROZEN.md) ----
    "Reuters-1500": (f"{CZ}/Reuters-1500.mat", "holdout"),
    "100Leaves": (f"{CZ}/100Leaves.mat", "holdout"),
    "CCV": (f"{EXT}/longzhen520_S2MVTC/datasets/CCV.mat", "holdout"),
    "MNIST-10k": (f"{CZ}/MNIST-10k.mat", "holdout"),
    "ALOI": (f"{CZ}/ALOI.mat", "holdout"),
    # ---- holdout extension, fixed on 2026-11-14 BEFORE any evaluation (plan 9.3 B3: CVSP data
    #      unavailable except Hdigit; extend holdout to >= 10 independent public datasets) ----
    "Hdigit": (f"{GD}/Hdigit.mat", "holdout"),          # CVSP/AEVC Table 1 dataset (10000 x 784/256)
    "COIL20": (f"{GD}/COIL20.mat", "holdout"),
    "ORL": (f"{GD}/ORL.mat", "holdout"),
    "YaleB": (f"{GD}/YaleB.mat", "holdout"),
    "NGs": (f"{GD}/NGs.mat", "holdout"),
    "BBC": (f"{GD}/BBC.mat", "holdout"),
    "Movies": (f"{CZ}/Movies.mat", "holdout"),
    "NTU2012": (f"{GD}/NTU2012_mvcnn_gvcnn.mat", "holdout"),
    "Youtube": (f"{GD}/Youtube.mat", "holdout"),
    "AWA": (f"{GD}/AWA.mat", "holdout"),
    "ESP-Game": (f"{GD}/esp_game.mat", "holdout"),
    "VGGFace2-50": (f"{GD}/VGGFace2-50.mat", "holdout"),  # tier 3 (n >= 30k)
    # not used: CIFAR10 LLC (60000 x 26k dims, not CVSP's CIFAR100), Reuters.mat (= Reuters-1200),
    # MSRC-v5 (= MSRCv1), Wikipedia-test (subset of Wikipedia), 20newsgroups (= NGs), animal (AwA source)
}
# ---- v2 FRESH test set (IDEA_V2.md / FROZEN_V2.md): new sources, converted by fresh_convert.py into data/npz/<name>.npz
#      (label-free preprocessing fixed before any method was run on them); paths below are documentation only ----
FRESH_RAW = f"{ROOT}/data/raw/fresh"
for _n, _p in [("Cora", f"{CZ}/Cora.mat"), ("CiteSeer", f"{CZ}/CiteSeer.mat"), ("ACM", f"{CZ}/ACM.mat"),
               ("Flower17", f"{GD}/flower17.mat"), ("BDGP", f"{FRESH_RAW}/BDGP/BDGP.mat"),
               ("DBLP", f"{FRESH_RAW}/DBLP/DBLP4057_GAT_with_idx.mat"), ("CIFAR10", f"{FRESH_RAW}/CIFAR10/cifar10.mat"),
               ("VOC2007", f"{FRESH_RAW}/VOC2007/voc.npz"), ("RGBD_NYU", f"{FRESH_RAW}/RGBD_NYU/rgbd.npz"),
               ("PIE", f"{FRESH_RAW}/PIE/PIE_face_10.mat"),
               ("Twitter-football", f"{FRESH_RAW}/UCD_Twitter"), ("Twitter-olympics", f"{FRESH_RAW}/UCD_Twitter"),
               ("Twitter-politicsie", f"{FRESH_RAW}/UCD_Twitter"), ("Twitter-politicsuk", f"{FRESH_RAW}/UCD_Twitter")]:
    REGISTRY[_n] = (_p, "fresh")

# sources for cross-dataset statistics (same-source datasets count once, plan section 6.5)
SOURCE = {"MFeat": "UCI-digits", "Handwritten": "UCI-digits", "UCI": "UCI-digits",
          "Caltech101-7": "Caltech101", "Caltech101-20": "Caltech101",
          "MNIST-10k": "MNIST", "Hdigit": "MNIST",
          "Twitter-football": "UCD-Twitter", "Twitter-olympics": "UCD-Twitter", "Twitter-politicsie": "UCD-Twitter",
          "Twitter-politicsuk": "UCD-Twitter"}

DEV = [k for k, v in REGISTRY.items() if v[1] == "dev"]
HOLDOUT = [k for k, v in REGISTRY.items() if v[1] == "holdout"]
FRESH = [k for k, v in REGISTRY.items() if v[1] == "fresh"]


def register(name, path, split):
    REGISTRY[name] = (path, split)


def _h5_load(path):
    import h5py
    with h5py.File(path, "r") as f:
        keys = list(f.keys())
        xkey = next(k for k in ["X", "data", "fea"] if k in keys)
        ykey = next(k for k in ["Y", "y", "gt", "truth", "labels", "gnd"] if k in keys)
        refs = np.array(f[xkey]).ravel()
        Xs = []
        for r in refs:
            arr = f[r]
            if isinstance(arr, f.__class__.__mro__[1]) or hasattr(arr, "keys"):
                # sparse matrix stored as group (data, ir, jc)
                data = np.array(arr["data"]); ir = np.array(arr["ir"]); jc = np.array(arr["jc"])
                nrow = int(arr.attrs.get("MATLAB_sparse"))
                ncol = len(jc) - 1
                M = sp.csc_matrix((data, ir, jc), shape=(nrow, ncol)).toarray()
                Xs.append(M)
            else:
                Xs.append(np.array(arr).T)  # HDF5 stores MATLAB arrays transposed
        y = np.array(f[ykey]).ravel()
    return Xs, y


def _cell_views(c):
    return [c.flat[i] for i in range(c.size)]


def _mat_load(path):
    try:
        d = sio.loadmat(path)
    except NotImplementedError:
        return _h5_load(path)
    keys = [k for k in d if not k.startswith("__")]
    xkey = next(k for k in ["X", "data", "fea", "Xs"] if k in keys)
    ykey = next(k for k in ["Y", "y", "gt", "truth", "labels", "gnd", "label", "truelabel"] if k in keys)
    Xs = _cell_views(d[xkey])
    yv = d[ykey]
    if yv.dtype == object:  # e.g. Hdigit: truelabel is a cell with one (identical) copy per view
        copies = [np.asarray(c).ravel() for c in _cell_views(yv)]
        assert all(np.array_equal(copies[0], c) for c in copies), "label copies differ"
        yv = copies[0]
    y = np.asarray(yv).ravel()
    return Xs, y


def _orient(Xs, n):
    out = []
    for X in Xs:
        if sp.issparse(X):
            X = X.toarray()
        X = np.asarray(X, dtype=np.float64)
        if X.shape[0] != n and X.shape[1] == n:
            X = X.T
        assert X.shape[0] == n, (X.shape, n)
        out.append(np.ascontiguousarray(X))
    return out


def load(name, use_cache=True):
    path, _ = REGISTRY[name]
    os.makedirs(NPZ_DIR, exist_ok=True)
    cpath = f"{NPZ_DIR}/{name}.npz"
    if use_cache and os.path.exists(cpath):
        z = np.load(cpath, allow_pickle=False)
        V = int(z["V"])
        return [z[f"X{p}"] for p in range(V)], z["y"]
    Xs, y = _mat_load(path)
    y = np.asarray(y).ravel()
    n = y.size
    Xs = _orient(Xs, n)
    _, y = np.unique(y, return_inverse=True)
    y = y.astype(np.int64)
    np.savez(cpath, V=len(Xs), y=y, **{f"X{p}": X for p, X in enumerate(Xs)})
    return Xs, y


def standardize(X):
    """Per-feature standardization (mean 0, std 1 with N-1), constant features -> 0.
    Same as MATLAB mapstd(X', 0, 1) used in the official AEVC run.m."""
    mu = X.mean(0)
    sd = X.std(0, ddof=1)
    sd[~np.isfinite(sd) | (sd < 1e-12)] = 1.0
    Z = (X - mu) / sd
    const = X.std(0, ddof=1) < 1e-12
    Z[:, const] = 0.0
    return Z


def describe(name):
    Xs, y = load(name)
    k = int(y.max()) + 1
    counts = np.bincount(y)
    return dict(name=name, n=y.size, V=len(Xs), dims=[X.shape[1] for X in Xs], k=k,
                cmin=int(counts.min()), cmax=int(counts.max()))
