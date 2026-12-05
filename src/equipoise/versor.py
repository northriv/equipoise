# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
versor.py — Rejection-Free O(1) Bijection onto SU(2, F_{8191^2}) ~= SL(2, F_8191)
and Exact Finite-Field U(2, F_{8191^2}) Optical Interferometer Mesh Simulation.
"""

from __future__ import annotations

import math
import struct
from typing import List, Tuple

import numpy as np

P_MERSENNE = 8191  # M_13 = 2^13 - 1 (prime, 8191 == 3 mod 4)
CIRCLE_ORDER = 8192  # |U(1, F_{8191^2})| = p + 1 = 2^13 (dyadic circle)
VERSOR_ORDER = P_MERSENNE * (P_MERSENNE * P_MERSENNE - 1)  # |SL(2, F_8191)| = 549,554,503,680
SL2_ORDER = VERSOR_ORDER


def _fp2_mul_scalar(a_re: int, a_im: int, b_re: int, b_im: int, p: int = P_MERSENNE) -> Tuple[int, int]:
    return ((a_re * b_re - a_im * b_im) % p, (a_re * b_im + a_im * b_re) % p)


def _fp2_pow_scalar(re: int, im: int, exp: int, p: int = P_MERSENNE) -> Tuple[int, int]:
    res_re, res_im = 1, 0
    b_re, b_im = re % p, im % p
    e = exp
    while e > 0:
        if e & 1:
            res_re, res_im = _fp2_mul_scalar(res_re, res_im, b_re, b_im, p)
        b_re, b_im = _fp2_mul_scalar(b_re, b_im, b_re, b_im, p)
        e >>= 1
    return res_re, res_im


def _fp2_vec_mul(
    a_re: np.ndarray, a_im: np.ndarray, b_re: np.ndarray, b_im: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    p = P_MERSENNE
    return ((a_re * b_re - a_im * b_im) % p, (a_re * b_im + a_im * b_re) % p)


def _build_fp2_tables():
    """
    Deterministically constructs canonical lookup tables for F_{8191^2}:
      - Standard dyadic circle generator: g = (1 + 4i)^{8190} == 5781 + 1445i (mod 8191), order 8192.
      - O(1) branchless discrete-log table `dlog_by_re[re, im > 4095]`.
      - Canonical norm-representative table `(rep_re, rep_im)` using larger square roots in (p/2, p-1].
    """
    p = P_MERSENNE
    gen_re, gen_im = 0, 0
    for a in range(1, p):
        found = False
        for b in range(1, p):
            g_re, g_im = _fp2_pow_scalar(a, b, p - 1, p)
            half_re, half_im = _fp2_pow_scalar(g_re, g_im, CIRCLE_ORDER // 2, p)
            if half_re == p - 1 and half_im == 0:
                gen_re, gen_im = g_re, g_im
                found = True
                break
        if found:
            break

    circle_re = np.empty(CIRCLE_ORDER, dtype=np.int64)
    circle_im = np.empty(CIRCLE_ORDER, dtype=np.int64)
    dlog_by_re = np.full((CIRCLE_ORDER, 2), -1, dtype=np.int64)
    cur_re, cur_im = 1, 0
    for k in range(CIRCLE_ORDER):
        circle_re[k] = cur_re
        circle_im[k] = cur_im
        dlog_by_re[cur_re, 1 if cur_im > (p // 2) else 0] = k
        cur_re, cur_im = _fp2_mul_scalar(cur_re, cur_im, gen_re, gen_im, p)

    sq_root = {(x * x) % p: x for x in range(p)}
    rep_re = np.zeros(p, dtype=np.int64)
    rep_im = np.zeros(p, dtype=np.int64)
    for t in range(1, p):
        for a in range(p):
            rem = (t - a * a) % p
            if rem in sq_root:
                rep_re[t] = a
                rep_im[t] = sq_root[rem]
                break

    norm_inv_re = np.zeros(p, dtype=np.int64)
    norm_inv_im = np.zeros(p, dtype=np.int64)
    rep_minv_re = np.zeros(p, dtype=np.int64)
    rep_minv_im = np.zeros(p, dtype=np.int64)
    for s in range(1, p):
        s_inv = pow(s, p - 2, p)
        norm_inv_re[s] = rep_re[s_inv]
        norm_inv_im[s] = rep_im[s_inv]
        rep_minv_re[s] = (int(rep_re[s]) * s_inv) % p
        rep_minv_im[s] = ((-int(rep_im[s])) * s_inv) % p

    return circle_re, circle_im, dlog_by_re, norm_inv_re, norm_inv_im, rep_re, rep_im, rep_minv_re, rep_minv_im


(
    _CIRCLE_RE,
    _CIRCLE_IM,
    _DLOG_BY_RE,
    _NORM_INV_RE,
    _NORM_INV_IM,
    _REP_RE,
    _REP_IM,
    _REP_MINV_RE,
    _REP_MINV_IM,
) = _build_fp2_tables()

_SPLIT_ALPHA = int(_REP_RE[P_MERSENNE - 1])
_SPLIT_BETA = int(_REP_IM[P_MERSENNE - 1])
_INV2_MOD_P = (P_MERSENNE + 1) // 2


def _circle_dlog_o1(re: np.ndarray, im: np.ndarray) -> np.ndarray:
    if len(re) == 0:
        return np.empty(0, dtype=np.int64)
    if np.any((re < 0) | (re >= P_MERSENNE) | (im < 0) | (im >= P_MERSENNE)):
        raise ValueError("Element out of F_8191 bounds")
    if not np.all((re * re + im * im) % P_MERSENNE == 1):
        raise ValueError("Element not on unit circle U(1, F_{8191^2})")
    return _DLOG_BY_RE[re, (im > (P_MERSENNE // 2)).astype(np.int64)]


def _pack_39bit_words(words: np.ndarray) -> bytes:
    m = len(words)
    g = (m + 7) // 8
    padded = np.zeros(g * 8, dtype=np.uint64)
    padded[:m] = words.astype(np.uint64)
    v = padded.reshape(g, 8)
    out_u64 = np.empty((g, 5), dtype="<u8")
    out_u64[:, 0] = v[:, 0] | (v[:, 1] << np.uint64(39))
    out_u64[:, 1] = (v[:, 1] >> np.uint64(25)) | (v[:, 2] << np.uint64(14)) | (v[:, 3] << np.uint64(53))
    out_u64[:, 2] = (v[:, 3] >> np.uint64(11)) | (v[:, 4] << np.uint64(28))
    out_u64[:, 3] = (v[:, 4] >> np.uint64(36)) | (v[:, 5] << np.uint64(3)) | (v[:, 6] << np.uint64(42))
    out_u64[:, 4] = (v[:, 6] >> np.uint64(22)) | (v[:, 7] << np.uint64(17))
    raw39 = out_u64.view(np.uint8).reshape(g, 40)[:, :39].reshape(-1)
    return raw39[: (m * 39 + 7) // 8].tobytes()


def _unpack_39bit_words(raw: bytes, m: int) -> np.ndarray:
    g = (m + 7) // 8
    buf = np.zeros((g, 40), dtype=np.uint8)
    flat = np.zeros(g * 39, dtype=np.uint8)
    flat[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    buf[:, :39] = flat.reshape(g, 39)
    w = buf.view("<u8").reshape(g, 5)
    mask39 = np.uint64((1 << 39) - 1)
    v = np.empty((g, 8), dtype=np.uint64)
    v[:, 0] = w[:, 0] & mask39
    v[:, 1] = ((w[:, 0] >> np.uint64(39)) | (w[:, 1] << np.uint64(25))) & mask39
    v[:, 2] = (w[:, 1] >> np.uint64(14)) & mask39
    v[:, 3] = ((w[:, 1] >> np.uint64(53)) | (w[:, 2] << np.uint64(11))) & mask39
    v[:, 4] = ((w[:, 2] >> np.uint64(28)) | (w[:, 3] << np.uint64(36))) & mask39
    v[:, 5] = (w[:, 3] >> np.uint64(3)) & mask39
    v[:, 6] = ((w[:, 3] >> np.uint64(42)) | (w[:, 4] << np.uint64(22))) & mask39
    v[:, 7] = (w[:, 4] >> np.uint64(17)) & mask39
    return v.reshape(-1)[:m].astype(np.int64)


def _bytes_to_38bit_words(framed: bytes) -> np.ndarray:
    m = (len(framed) * 8 + 37) // 38
    g = (m + 3) // 4
    buf = np.zeros((g, 24), dtype=np.uint8)
    flat = np.zeros(g * 19, dtype=np.uint8)
    flat[: len(framed)] = np.frombuffer(framed, dtype=np.uint8)
    buf[:, :19] = flat.reshape(g, 19)
    u = buf.view("<u8").reshape(g, 3)
    mask38 = np.uint64((1 << 38) - 1)
    x = np.empty((g, 4), dtype=np.uint64)
    x[:, 0] = u[:, 0] & mask38
    x[:, 1] = ((u[:, 0] >> np.uint64(38)) | (u[:, 1] << np.uint64(26))) & mask38
    x[:, 2] = (u[:, 1] >> np.uint64(12)) & mask38
    x[:, 3] = ((u[:, 1] >> np.uint64(50)) | (u[:, 2] << np.uint64(14))) & mask38
    return x.reshape(-1)[:m].astype(np.int64)


def _38bit_words_to_bytes(words: np.ndarray) -> bytes:
    m = len(words)
    g = (m + 3) // 4
    padded = np.zeros(g * 4, dtype=np.uint64)
    padded[:m] = words.astype(np.uint64)
    x = padded.reshape(g, 4)
    u = np.empty((g, 3), dtype="<u8")
    u[:, 0] = x[:, 0] | (x[:, 1] << np.uint64(38))
    u[:, 1] = (x[:, 1] >> np.uint64(26)) | (x[:, 2] << np.uint64(12)) | (x[:, 3] << np.uint64(50))
    u[:, 2] = x[:, 3] >> np.uint64(14)
    return u.view(np.uint8).reshape(g, 24)[:, :19].reshape(-1).tobytes()


class VersorGroupM13:
    """
    Versor (`Versor-M13`): Rejection-free O(1) bijection between `{0, ..., p(p^2 - 1) - 1}`
    and the non-abelian finite group `SU(2, F_{8191^2}) ~= SL(2, F_8191)` (`|G| = 549,554,503,680`).
    """

    @staticmethod
    def index_to_su2(indices: np.ndarray | int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = np.asarray(indices, dtype=np.int64)
        if np.any((idx < 0) | (idx >= VERSOR_ORDER)):
            raise ValueError(f"Versor index out of range [0, {VERSOR_ORDER})")
        q = idx >> 13
        r = idx & 0x1FFF
        u1_re = np.zeros_like(idx, dtype=np.int64)
        u1_im = np.zeros_like(idx, dtype=np.int64)
        u2_re = np.zeros_like(idx, dtype=np.int64)
        u2_im = np.zeros_like(idx, dtype=np.int64)

        m0 = q == 0
        if np.any(m0):
            rm0 = r[m0]
            u1_re[m0], u1_im[m0] = _CIRCLE_RE[rm0], _CIRCLE_IM[rm0]
        m1 = q == 1
        if np.any(m1):
            rm1 = r[m1]
            u2_re[m1], u2_im[m1] = _CIRCLE_RE[rm1], _CIRCLE_IM[rm1]
        m2 = q >= 2
        if np.any(m2):
            q2 = q[m2] - 2
            s = 2 + (q2 >> 13)
            k1 = q2 & 0x1FFF
            k2 = r[m2]
            t = (1 - s) % P_MERSENNE
            u1_re[m2], u1_im[m2] = _fp2_vec_mul(_REP_RE[s], _REP_IM[s], _CIRCLE_RE[k1], _CIRCLE_IM[k1])
            u2_re[m2], u2_im[m2] = _fp2_vec_mul(_REP_RE[t], _REP_IM[t], _CIRCLE_RE[k2], _CIRCLE_IM[k2])
        return u1_re, u1_im, u2_re, u2_im

    @staticmethod
    def su2_to_index(u1_re: np.ndarray, u1_im: np.ndarray, u2_re: np.ndarray, u2_im: np.ndarray) -> np.ndarray:
        u1r = np.asarray(u1_re, dtype=np.int64)
        u1i = np.asarray(u1_im, dtype=np.int64)
        u2r = np.asarray(u2_re, dtype=np.int64)
        u2i = np.asarray(u2_im, dtype=np.int64)
        s1 = (u1r * u1r + u1i * u1i) % P_MERSENNE
        s2 = (u2r * u2r + u2i * u2i) % P_MERSENNE
        if not np.all((s1 + s2) % P_MERSENNE == 1):
            raise ValueError("Input pair is not in SU(2, F_{8191^2})")

        out = np.empty_like(s1, dtype=np.int64)
        m0 = s1 == 1
        if np.any(m0):
            out[m0] = _circle_dlog_o1(u1r[m0], u1i[m0])
        m1 = s1 == 0
        if np.any(m1):
            out[m1] = CIRCLE_ORDER + _circle_dlog_o1(u2r[m1], u2i[m1])
        m2 = s1 >= 2
        if np.any(m2):
            sm = s1[m2]
            tm = (1 - sm) % P_MERSENNE
            c1_r, c1_i = _fp2_vec_mul(u1r[m2], u1i[m2], _REP_MINV_RE[sm], _REP_MINV_IM[sm])
            c2_r, c2_i = _fp2_vec_mul(u2r[m2], u2i[m2], _REP_MINV_RE[tm], _REP_MINV_IM[tm])
            k1 = _circle_dlog_o1(c1_r, c1_i)
            k2 = _circle_dlog_o1(c2_r, c2_i)
            q = (((sm - 2) << 13) | k1) + 2
            out[m2] = (q << 13) | k2
        return out

    @staticmethod
    def index_to_sl2(indices: np.ndarray | int) -> np.ndarray:
        arr = np.asarray(indices, dtype=np.int64)
        scalar = arr.ndim == 0
        a, b, c, d = VersorGroupM13.index_to_su2(arr.reshape(-1))
        p = P_MERSENNE
        x = (_SPLIT_ALPHA * b - _SPLIT_BETA * d) % p
        y = (_SPLIT_BETA * b + _SPLIT_ALPHA * d) % p
        mats = np.empty((a.size, 2, 2), dtype=np.int64)
        mats[:, 0, 0] = (a + x) % p
        mats[:, 0, 1] = (y - c) % p
        mats[:, 1, 0] = (y + c) % p
        mats[:, 1, 1] = (a - x) % p
        return mats[0] if scalar else mats.reshape(arr.shape + (2, 2))

    @staticmethod
    def sl2_to_index(mats: np.ndarray) -> np.ndarray | int:
        m_arr = np.asarray(mats, dtype=np.int64)
        if m_arr.ndim < 2 or m_arr.shape[-2:] != (2, 2):
            raise TypeError("mats must have trailing shape (2, 2)")
        scalar = m_arr.ndim == 2
        p = P_MERSENNE
        flat = m_arr.reshape(-1, 2, 2) % p
        m00, m01, m10, m11 = flat[:, 0, 0], flat[:, 0, 1], flat[:, 1, 0], flat[:, 1, 1]
        if not np.all((m00 * m11 - m01 * m10) % p == 1):
            raise ValueError("Matrix is not in SL(2, F_8191)")
        a = ((m00 + m11) * _INV2_MOD_P) % p
        c = ((m10 - m01) * _INV2_MOD_P) % p
        x = ((m00 - m11) * _INV2_MOD_P) % p
        y = ((m01 + m10) * _INV2_MOD_P) % p
        b = -(_SPLIT_ALPHA * x + _SPLIT_BETA * y) % p
        d = (_SPLIT_BETA * x - _SPLIT_ALPHA * y) % p
        idx = VersorGroupM13.su2_to_index(a, b, c, d)
        return int(idx[0]) if scalar else idx.reshape(m_arr.shape[:-2])

    @staticmethod
    def multiply_indices(idx_left: np.ndarray | int, idx_right: np.ndarray | int) -> np.ndarray | int:
        a_arr = np.asarray(idx_left, dtype=np.int64)
        b_arr = np.asarray(idx_right, dtype=np.int64)
        scalar = a_arr.ndim == 0 and b_arr.ndim == 0
        af, bf = np.broadcast_arrays(a_arr, b_arr)
        u1r, u1i, u2r, u2i = VersorGroupM13.index_to_su2(af.reshape(-1))
        v1r, v1i, v2r, v2i = VersorGroupM13.index_to_su2(bf.reshape(-1))
        p = P_MERSENNE
        t1r, t1i = _fp2_vec_mul(u1r, u1i, v1r, v1i)
        t2r, t2i = _fp2_vec_mul(u2r, (-u2i) % p, v2r, v2i)
        t3r, t3i = _fp2_vec_mul(u2r, u2i, v1r, v1i)
        t4r, t4i = _fp2_vec_mul(u1r, (-u1i) % p, v2r, v2i)
        out = VersorGroupM13.su2_to_index((t1r - t2r) % p, (t1i - t2i) % p, (t3r + t4r) % p, (t3i + t4i) % p)
        return int(out[0]) if scalar else out.reshape(af.shape)

    @staticmethod
    def inverse_index(indices: np.ndarray | int) -> np.ndarray | int:
        arr = np.asarray(indices, dtype=np.int64)
        scalar = arr.ndim == 0
        u1r, u1i, u2r, u2i = VersorGroupM13.index_to_su2(arr.reshape(-1))
        p = P_MERSENNE
        inv = VersorGroupM13.su2_to_index(u1r, (-u1i) % p, (-u2r) % p, (-u2i) % p)
        return int(inv[0]) if scalar else inv.reshape(arr.shape)

    @staticmethod
    def sample_uniform(rng: np.random.Generator, count: int) -> np.ndarray:
        return rng.integers(0, VERSOR_ORDER, size=count, dtype=np.int64)

    @staticmethod
    def pack_indices_39bit(indices: np.ndarray) -> bytes:
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1 or len(idx) < 1 or np.any((idx < 0) | (idx >= VERSOR_ORDER)):
            raise ValueError(f"indices must be 1D non-empty in [0, {VERSOR_ORDER})")
        return _pack_39bit_words(idx)

    @staticmethod
    def unpack_indices_39bit(packed: bytes) -> np.ndarray:
        if type(packed) is not bytes or len(packed) < 5:
            raise ValueError("Invalid 39-bit packed buffer")
        m_blocks = (len(packed) * 8) // 39
        if m_blocks < 1 or (m_blocks * 39 + 7) // 8 != len(packed):
            raise ValueError("Invalid 39-bit packed length")
        out = _unpack_39bit_words(packed, m_blocks)
        if np.any(out >= VERSOR_ORDER) or _pack_39bit_words(out) != packed:
            raise ValueError("Non-canonical 39-bit group representation")
        return out

    @staticmethod
    def bytes_to_versors(data: bytes) -> np.ndarray:
        """Maps arbitrary bytes (with a 4-byte length header) into 38-bit versor indices in `[0, 2^38)`."""
        if type(data) is not bytes:
            raise TypeError("data must be bytes")
        return _bytes_to_38bit_words(struct.pack("<I", len(data)) + data)

    @staticmethod
    def versors_to_bytes(indices: np.ndarray) -> bytes:
        """Recovers original bytes from 38-bit framed versor indices."""
        words = np.asarray(indices, dtype=np.int64)
        if words.ndim != 1 or len(words) < 1:
            raise ValueError("indices must be a non-empty 1D array")
        if np.any((words < 0) | (words >= (1 << 38))):
            raise ValueError("Indices out of 38-bit payload range")
        raw = _38bit_words_to_bytes(words)
        orig_len = struct.unpack("<I", raw[:4])[0]
        total_framed = 4 + orig_len
        if total_framed > len(raw) or ((total_framed * 8 + 37) // 38) != len(words):
            raise ValueError("Invalid framed length")
        if any(b != 0 for b in raw[total_framed:]):
            raise ValueError("Non-zero padding bits")
        return raw[4:total_framed]


Versor = VersorGroupM13


class FiniteUnitaryMeshM13:
    """
    Bit-exact multi-mode optical Mach-Zehnder Interferometer (MZI) Kac-walk simulator
    over `U(2, F_{8191^2})` with zero floating-point drift (`P_fail == 0`).
    """

    def __init__(self, num_modes: int = 8, dim_n: int = 64, depth: int = 4, compact_row0: bool = False):
        if num_modes < 2 or num_modes % 2 != 0:
            raise ValueError("num_modes must be an even integer >= 2")
        if dim_n < 4 or (dim_n & (dim_n - 1)) != 0:
            raise ValueError("dim_n must be a power of two >= 4")
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.P = int(num_modes)
        self.N = int(dim_n)
        self.depth = int(depth)
        self.compact_row0 = bool(compact_row0)
        self.lambda_display = 1.0 / (2.0 * math.sqrt(2.0) * (self.N - 1))

    @staticmethod
    def sample_haar_u2(
        rng: np.random.Generator, count: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Samples `count` strictly Haar-uniform matrices in `U(2, F_{8191^2})` (`TV == 0`)."""
        su2_idx = VersorGroupM13.sample_uniform(rng, count)
        u1_re, u1_im, u2_re, u2_im = VersorGroupM13.index_to_su2(su2_idx)
        det_idx = rng.integers(0, CIRCLE_ORDER, size=count, dtype=np.int64)
        return u1_re, u1_im, u2_re, u2_im, _CIRCLE_RE[det_idx], _CIRCLE_IM[det_idx]

    def sample_mesh(self, rng: np.random.Generator):
        m_pairs = (self.N - 1) if self.compact_row0 else (self.N * (self.N - 1) // 2)
        layers = []
        for _ in range(self.depth):
            perm = rng.permutation(self.P)
            matching = [(int(perm[2 * k]), int(perm[2 * k + 1])) for k in range(self.P // 2)]
            ops = [(a, b, *self.sample_haar_u2(rng, m_pairs)) for a, b in matching]
            layers.append(ops)
        return layers

    def forward_mesh(self, mode_phases: List[np.ndarray], layers) -> Tuple[np.ndarray, np.ndarray]:
        if len(mode_phases) != self.P:
            raise ValueError(f"Expected {self.P} mode phase vectors")
        if self.compact_row0:
            iu = np.zeros(self.N - 1, dtype=np.int64)
            ju = np.arange(1, self.N, dtype=np.int64)
        else:
            iu, ju = np.triu_indices(self.N, k=1)
        v_re = np.empty((self.P, len(iu)), dtype=np.int64)
        v_im = np.empty((self.P, len(iu)), dtype=np.int64)
        for p_idx, phases in enumerate(mode_phases):
            arr = np.asarray(phases, dtype=np.int64)
            if arr.shape != (self.N - 1,) or np.any((arr < 0) | (arr >= CIRCLE_ORDER)):
                raise ValueError(f"Expected shape ({self.N - 1},) in [0, {CIRCLE_ORDER})")
            x = np.zeros(self.N, dtype=np.int64)
            x[1:] = arr
            diff = (x[iu] - x[ju]) % CIRCLE_ORDER
            v_re[p_idx], v_im[p_idx] = _CIRCLE_RE[diff], _CIRCLE_IM[diff]

        for ops in layers:
            for a, b, u1_r, u1_i, u2_r, u2_i, d_r, d_i in ops:
                du2_r, du2_i = _fp2_vec_mul(d_r, d_i, u2_r, (-u2_i) % P_MERSENNE)
                e01_r, e01_i = (-du2_r) % P_MERSENNE, (-du2_i) % P_MERSENNE
                e11_r, e11_i = _fp2_vec_mul(d_r, d_i, u1_r, (-u1_i) % P_MERSENNE)
                va_r, va_i = v_re[a].copy(), v_im[a].copy()
                vb_r, vb_i = v_re[b].copy(), v_im[b].copy()
                t1_r, t1_i = _fp2_vec_mul(u1_r, u1_i, va_r, va_i)
                t2_r, t2_i = _fp2_vec_mul(e01_r, e01_i, vb_r, vb_i)
                t3_r, t3_i = _fp2_vec_mul(u2_r, u2_i, va_r, va_i)
                t4_r, t4_i = _fp2_vec_mul(e11_r, e11_i, vb_r, vb_i)
                v_re[a] = (t1_r + t2_r) % P_MERSENNE
                v_im[a] = (t1_i + t2_i) % P_MERSENNE
                v_re[b] = (t3_r + t4_r) % P_MERSENNE
                v_im[b] = (t3_i + t4_i) % P_MERSENNE
        return v_re, v_im

    def inverse_mesh(self, v_re_in: np.ndarray, v_im_in: np.ndarray, layers) -> List[np.ndarray]:
        v_re = np.asarray(v_re_in, dtype=np.int64).copy()
        v_im = np.asarray(v_im_in, dtype=np.int64).copy()
        for ops in reversed(layers):
            for a, b, u1_r, u1_i, u2_r, u2_i, d_r, d_i in reversed(ops):
                du2_r, du2_i = _fp2_vec_mul(d_r, d_i, u2_r, (-u2_i) % P_MERSENNE)
                e01_r, e01_i = (-du2_r) % P_MERSENNE, (-du2_i) % P_MERSENNE
                e11_r, e11_i = _fp2_vec_mul(d_r, d_i, u1_r, (-u1_i) % P_MERSENNE)
                wa_r, wa_i = v_re[a].copy(), v_im[a].copy()
                wb_r, wb_i = v_re[b].copy(), v_im[b].copy()
                t1_r, t1_i = _fp2_vec_mul(u1_r, (-u1_i) % P_MERSENNE, wa_r, wa_i)
                t2_r, t2_i = _fp2_vec_mul(u2_r, (-u2_i) % P_MERSENNE, wb_r, wb_i)
                t3_r, t3_i = _fp2_vec_mul(e01_r, (-e01_i) % P_MERSENNE, wa_r, wa_i)
                t4_r, t4_i = _fp2_vec_mul(e11_r, (-e11_i) % P_MERSENNE, wb_r, wb_i)
                v_re[a] = (t1_r + t2_r) % P_MERSENNE
                v_im[a] = (t1_i + t2_i) % P_MERSENNE
                v_re[b] = (t3_r + t4_r) % P_MERSENNE
                v_im[b] = (t3_i + t4_i) % P_MERSENNE

        recovered: List[np.ndarray] = []
        for p_idx in range(self.P):
            neg_x = _circle_dlog_o1(v_re[p_idx, : self.N - 1], v_im[p_idx, : self.N - 1])
            recovered.append((-neg_x) % CIRCLE_ORDER)
        return recovered

    def lift_to_density_matrices(self, v_re: np.ndarray, v_im: np.ndarray) -> List[np.ndarray]:
        """Lifts full-pair F_{8191^2} amplitudes into strictly positive-definite Hermitian density matrices."""
        if self.compact_row0:
            raise ValueError("Density matrix lift requires compact_row0=False")
        half = P_MERSENNE // 2
        re_c = np.where(v_re > half, v_re - P_MERSENNE, v_re) / half
        im_c = np.where(v_im > half, v_im - P_MERSENNE, v_im) / half
        iu, ju = np.triu_indices(self.N, k=1)
        mats: List[np.ndarray] = []
        for p_idx in range(self.P):
            off = (self.lambda_display / self.N) * (re_c[p_idx] + 1j * im_c[p_idx])
            st = np.zeros((self.N, self.N), dtype=np.complex128)
            np.fill_diagonal(st, 1.0 / self.N)
            st[iu, ju] = off
            st[ju, iu] = np.conj(off)
            out = st.copy()
            for axis in (0, 1):
                out = np.moveaxis(out, axis, 0)
                h = 1
                while h < self.N:
                    out = out.reshape(self.N // (2 * h), 2, h, self.N)
                    a, b = out[:, 0].copy(), out[:, 1].copy()
                    out[:, 0], out[:, 1] = a + b, a - b
                    out = out.reshape(self.N, self.N)
                    h *= 2
                out = np.moveaxis(out / math.sqrt(self.N), 0, axis)
            mats.append(0.5 * (out + out.conj().T))
        return mats
