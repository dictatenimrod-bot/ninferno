#!/usr/bin/env python3
# merge_rank_captures.py OUT RANK0 RANK1 ... [--d 6656 --o 512 --layers 52 --head-dim 128]
#
# Assembles the global capture file fit_maps.py reads from per-rank dumps
# (NINFER_MUSE_RIDGE_CAPTURE in ninferno): each rank accumulated xtx/xs
# (identical on every rank; taken from rank 0) and xty/ys only for its own
# KV heads, in kind-major order (all K heads, then all V heads). Ranks own
# contiguous KV heads in rank order.
import argparse, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("ranks", nargs="+")
ap.add_argument("--d", type=int, default=6656)
ap.add_argument("--o", type=int, default=512)
ap.add_argument("--layers", type=int, default=52)
ap.add_argument("--head-dim", type=int, default=128)
args = ap.parse_args()
d, o, L, hd = args.d, args.o, args.layers, args.head_dim
num_heads = o // (2 * hd)

rank_o = o // len(args.ranks)
assert o % len(args.ranks) == 0 and rank_o % (2 * hd) == 0, "rank slices must align to heads"
heads_per_rank = rank_o // (2 * hd)

def read_rank(path):
    with open(path, "rb") as f:
        n, ns = map(int, np.fromfile(f, np.int64, 2))
        sp = list(map(int, np.fromfile(f, np.int64, ns)))
        xtx = np.fromfile(f, np.float32, ns * d * d).reshape(ns, d, d).copy()
        xs = np.fromfile(f, np.float32, ns * d).reshape(ns, d).copy()
        pairs = sum(L - s for s in sp)
        xty = np.fromfile(f, np.float32, pairs * d * rank_o).reshape(pairs, rank_o, d).copy()
        ys = np.fromfile(f, np.float32, L * 2 * rank_o).reshape(L, 2, rank_o).copy()
    return n, ns, sp, xtx, xs, xty, ys

data = [read_rank(p) for p in args.ranks]
n, ns, sp = data[0][0], data[0][1], data[0][2]
assert all((x[0], x[1], x[2]) == (n, ns, sp) for x in data), "rank dumps disagree on header"
xty_g = np.zeros((data[0][5].shape[0], o, d), np.float32)
ys_g = np.zeros((L, 2, o), np.float32)
for r, (_, _, _, _, _, xty, ys) in enumerate(data):
    for h in range(heads_per_rank):
        g = r * heads_per_rank + h
        xty_g[:, g * hd:(g + 1) * hd, :] = xty[:, h * hd:(h + 1) * hd, :]
        xty_g[:, o // 2 + g * hd:o // 2 + (g + 1) * hd, :] = xty[:, rank_o // 2 + h * hd:rank_o // 2 + (h + 1) * hd, :]
        ys_g[:, :, g * hd:(g + 1) * hd] = ys[:, :, h * hd:(h + 1) * hd]
        ys_g[:, :, o // 2 + g * hd:o // 2 + (g + 1) * hd] = ys[:, :, rank_o // 2 + h * hd:rank_o // 2 + (h + 1) * hd]
with open(args.out, "wb") as f:
    np.array([n, ns], np.int64).tofile(f)
    np.array(sp, np.int64).tofile(f)
    data[0][3].tofile(f)
    data[0][4].tofile(f)
    xty_g.tofile(f)
    ys_g.tofile(f)
print(f"{args.out}: rows={n} splits={sp} pairs={xty_g.shape[0]}")
