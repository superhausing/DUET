"""Build the large-scale real dataset QMNIST-120k (train + test of QMNIST, Yadav & Bottou 2019; n = 120,000, k = 10)
with three hand-crafted views, in the style of classical multi-view digit benchmarks:
  V1 pixels (784-d, scaled to [0, 1]);
  V2 HOG: unsigned gradient orientation, 9 bins, 7 x 7-pixel cells, magnitude-weighted (144-d);
  V3 zoning + projection profiles: 7 x 7 block means (49-d) + row and column profiles (28 + 28) (105-d).
Input: the four files from github.com/facebookresearch/qmnist (qmnist-{train,test}-{images-idx3-ubyte,labels-idx2-int}.gz).
Usage: python scripts/build_qmnist.py --raw <dir with the .gz files> --out <DUET_DATA>/QMNIST-120k.npz"""
import argparse, gzip
import numpy as np


def read_idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = int.from_bytes(data[0:4], "big"); dtype = {0x08: np.uint8, 0x0C: np.dtype(">i4")}[(magic >> 8) & 0xFF]
    nd = magic & 0xFF; shape = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(nd)]
    return np.frombuffer(data, dtype=dtype, offset=4 + 4 * nd).reshape(shape)


def hog(I, cell=7, bins=9):
    gy, gx = np.gradient(I, axis=(1, 2))
    mag = np.hypot(gx, gy); ang = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)
    b = np.minimum((ang / (180.0 / bins)).astype(int), bins - 1)
    n, H, W = I.shape; c = H // cell; out = np.zeros((n, c, c, bins), dtype=np.float32)
    for i in range(c):
        for j in range(c):
            sl = (slice(None), slice(i * cell, (i + 1) * cell), slice(j * cell, (j + 1) * cell))
            mb, bb = mag[sl].reshape(n, -1), b[sl].reshape(n, -1)
            for t in range(bins):
                out[:, i, j, t] = (mb * (bb == t)).sum(1)
    return out.reshape(n, -1)


def zoning(I, block=4):
    n, H, W = I.shape
    z = I.reshape(n, H // block, block, W // block, block).mean((2, 4)).reshape(n, -1)
    return np.concatenate([z, I.mean(2), I.mean(1)], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    imgs, labs = [], []
    for split in ("train", "test"):
        imgs.append(read_idx(f"{a.raw}/qmnist-{split}-images-idx3-ubyte.gz")); labs.append(read_idx(f"{a.raw}/qmnist-{split}-labels-idx2-int.gz")[:, 0])
    I = np.concatenate(imgs).astype(np.float32) / 255.0; y = np.concatenate(labs).astype(np.int64)
    views = [I.reshape(len(I), -1), hog(I), zoning(I)]
    np.savez(a.out, V=3, y=y, **{f"X{p}": X for p, X in enumerate(views)})
    print(a.out, len(y), [v.shape[1] for v in views], np.bincount(y))


if __name__ == "__main__":
    main()
