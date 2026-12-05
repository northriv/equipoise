# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Baseline: a plain rejection-free O(1) ranking of SL(2, F_p), compared with `Versor`.

Index layout: the nonzero first column (a, c) has p^2 - 1 choices; given it, the
determinant condition ad - bc = 1 leaves exactly one free parameter t in F_p.

    idx = ((a * p + c) - 1) * p + t,   t = b if a != 0 else d

Both maps are bijections {0, ..., p(p^2 - 1) - 1} <-> SL(2, F_p); `Versor` differs
in its 13-bit-aligned index layout, not in being rejection-free or O(1).
"""

import time

import numpy as np

from equipoise import P_MERSENNE, VERSOR_ORDER, Versor


def inverse_table(p: int) -> np.ndarray:
    inv = np.zeros(p, dtype=np.int64)
    inv[1:] = [pow(x, p - 2, p) for x in range(1, p)]
    return inv


def naive_unrank(idx: np.ndarray, p: int, inv: np.ndarray) -> np.ndarray:
    r, t = idx // p + 1, idx % p
    a, c = r // p, r % p
    nz = a != 0
    b = np.where(nz, t, (-inv[c]) % p)  # a == 0  ->  -bc = 1  ->  b = -1/c, d free
    d = np.where(nz, ((1 + t * c) % p) * inv[a] % p, t)  # a != 0  ->  d = (1 + bc)/a, b free
    mats = np.empty(idx.shape + (2, 2), dtype=np.int64)
    mats[..., 0, 0], mats[..., 0, 1], mats[..., 1, 0], mats[..., 1, 1] = a, b, c, d
    return mats


def naive_rank(mats: np.ndarray, p: int) -> np.ndarray:
    a, b, c, d = mats[..., 0, 0], mats[..., 0, 1], mats[..., 1, 0], mats[..., 1, 1]
    return (a * p + c - 1) * p + np.where(a != 0, b, d)


def main() -> None:
    # Exhaustive bijection check at a small prime.
    q = 31
    all_idx = np.arange(q * (q * q - 1), dtype=np.int64)
    m = naive_unrank(all_idx, q, inverse_table(q))
    dets_ok = np.all((m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]) % q == 1)
    distinct = len(np.unique(m.reshape(len(all_idx), 4), axis=0)) == len(all_idx)
    print(f"p={q} exhaustive        : det=1 {dets_ok}, bijective {distinct and np.array_equal(naive_rank(m, q), all_idx)}")

    # Timing at p = 8191 against Versor (index <-> SL(2) matrix).
    p, inv = P_MERSENNE, inverse_table(P_MERSENNE)
    idx = np.random.default_rng(0).integers(0, VERSOR_ORDER, size=1_000_000, dtype=np.int64)

    t0 = time.perf_counter()
    mats = naive_unrank(idx, p, inv)
    t1 = time.perf_counter()
    back = naive_rank(mats, p)
    t2 = time.perf_counter()
    print(f"naive  (1e6, p={p})  : unrank {1e3 * (t1 - t0):7.1f} ms, rank {1e3 * (t2 - t1):7.1f} ms, roundtrip {np.array_equal(back, idx)}")

    t0 = time.perf_counter()
    vmats = Versor.index_to_sl2(idx)
    t1 = time.perf_counter()
    vback = Versor.sl2_to_index(vmats)
    t2 = time.perf_counter()
    print(f"Versor (1e6, p={p})  : unrank {1e3 * (t1 - t0):7.1f} ms, rank {1e3 * (t2 - t1):7.1f} ms, roundtrip {np.array_equal(vback, idx)}")


if __name__ == "__main__":
    main()
