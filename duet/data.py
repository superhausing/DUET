"""Dataset I/O. A dataset is a list of views X_p (n x d_p, float64) and integer labels y in {0..k-1}.
Supported files: the cached `.npz` format (keys V, y, X0..X{V-1}) and MATLAB `.mat` files (v5 via scipy, v7.3 via h5py)
with a cell array of views (keys X / data / fea / Xs) and a label vector (Y / y / gt / truth / labels / gnd / ...).
The dataset root is `$DUET_DATA` (default ./data); `load(name)` looks for <root>/<name>.npz, then <root>/<name>.mat."""
import os
import numpy as np
import scipy.io as sio
import scipy.sparse as sp

ROOT = os.environ.get("DUET_DATA", os.path.join(os.getcwd(), "data"))


def _h5_load(path):
    import h5py
    with h5py.File(path, "r") as f:
        keys = list(f.keys())
        xkey = next(k for k in ["X", "data", "fea"] if k in keys)
        ykey = next(k for k in ["Y", "y", "gt", "truth", "labels", "gnd"] if k in keys)
        Xs = []
        for r in np.array(f[xkey]).ravel():
            arr = f[r]
            if hasattr(arr, "keys"):  # MATLAB sparse matrix stored as a group (data, ir, jc)
                data, ir, jc = np.array(arr["data"]), np.array(arr["ir"]), np.array(arr["jc"])
                Xs.append(sp.csc_matrix((data, ir, jc), shape=(int(arr.attrs.get("MATLAB_sparse")), len(jc) - 1)).toarray())
            else:
                Xs.append(np.array(arr).T)  # HDF5 stores MATLAB arrays transposed
        y = np.array(f[ykey]).ravel()
    return Xs, y


def _mat_load(path):
    try:
        d = sio.loadmat(path)
    except NotImplementedError:
        return _h5_load(path)
    keys = [k for k in d if not k.startswith("__")]
    xkey = next(k for k in ["X", "data", "fea", "Xs"] if k in keys)
    ykey = next(k for k in ["Y", "y", "gt", "truth", "labels", "gnd", "label", "truelabel"] if k in keys)
    Xs = [d[xkey].flat[i] for i in range(d[xkey].size)]
    yv = d[ykey]
    if yv.dtype == object:  # one identical label copy per view
        yv = np.asarray(yv.flat[0]).ravel()
    return Xs, np.asarray(yv).ravel()


def _orient(Xs, n):
    out = []
    for X in Xs:
        X = np.asarray(X.toarray() if sp.issparse(X) else X, dtype=np.float64)
        if X.shape[0] != n and X.shape[1] == n:
            X = X.T
        assert X.shape[0] == n, (X.shape, n)
        out.append(np.ascontiguousarray(X))
    return out


def load(name, root=None):
    """Returns (views, labels). Converts a .mat file to the .npz cache on first use."""
    root = root or ROOT
    npz = os.path.join(root, f"{name}.npz")
    if os.path.exists(npz):
        z = np.load(npz, allow_pickle=False)
        return [z[f"X{p}"] for p in range(int(z["V"]))], z["y"]
    mat = os.path.join(root, f"{name}.mat")
    if not os.path.exists(mat):
        raise FileNotFoundError(f"{name}: neither {npz} nor {mat} exists (set $DUET_DATA)")
    Xs, y = _mat_load(mat)
    y = np.unique(np.asarray(y).ravel(), return_inverse=True)[1].astype(np.int64)
    Xs = _orient(Xs, y.size)
    np.savez(npz, V=len(Xs), y=y, **{f"X{p}": X for p, X in enumerate(Xs)})
    return Xs, y


def standardize(X):
    """Per-feature z-score (std with N-1); constant features -> 0."""
    mu = X.mean(0); sd = X.std(0, ddof=1)
    const = ~np.isfinite(sd) | (sd < 1e-12)
    Z = (X - mu) / np.where(const, 1.0, sd)
    Z[:, const] = 0.0
    return Z
