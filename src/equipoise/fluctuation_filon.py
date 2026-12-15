# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Graded-panel higher-order Filon quadrature for the bosonic Matsubara transform

    X0(i Omega_m) = int_0^beta e^{i Omega_m tau} chi(tau) dtau  ~=  sum_nu w[m, nu] chi(tau_nu),
    Omega_m = 2 pi m / beta  (m integer),

used by `fluctuation_dynamic.matsubara_bare_susceptibility(method="filon")`.

`chi(tau)` of a band structure of width `W` is a superposition of `e^{-s tau}` and `e^{-s (beta - tau)}`
with `0 <= s <= W`; it varies on the scale `1/W` near both ends and is smooth in between. The interval
`[0, beta]` is cut into a few Legendre-Gauss-Lobatto (LGL) panels, graded geometrically towards both ends
and merged into one large panel in the middle, and `chi` is replaced by its piecewise polynomial
interpolant on the LGL nodes. The interpolant is integrated against `e^{i Omega tau}` exactly, from the
closed-form Legendre moments `int_{-1}^{1} e^{iwt} P_k(t) dt = 2 i^k j_k(w)` (spherical Bessel `j_k`), so
there is no oscillatory quadrature error at any frequency and the weights decay like `1/Omega^2`.

  * The nodes depend only on `(beta, W, tol)`, never on the frequency window, so frequency-chunked
    streaming uses one global rule.
  * `tau = 0` and `tau = beta` are nodes; `chi(0+)` and `chi(beta-)` are used separately (no periodicity
    is assumed, as required for pairs of different orbitals).
  * Breakpoints are integers in units of `beta / 2^32` and the phases `e^{2 pi i m c}` are reduced exactly
    in integer arithmetic, so each weight row depends only on its own `m` (bitwise identical whatever
    other rows are requested), and `w[m, n-1-nu] = conj(w[m, nu])`, `tau[n-1-nu] = beta - tau[nu]` hold
    exactly.
  * The panel degrees follow a closed-form error rule; the quadrature error relative to `max |X0(m)|` is
    below `tol` (default `1e-10`) for `beta * W` from `0.1` to `5000`, measured against the exact band sum.

NumPy only. The weights are computed here once and passed to the C++20 kernel, so the NumPy and C++
paths contract against the same array.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

import numpy as np

__all__ = [
    "filon_default_params",
    "filon_nodes",
    "filon_weights",
]

GRID_BITS = 32
_G = 1 << GRID_BITS  # breakpoint x = N / 2^32 (units of beta)
_G2 = 1 << (GRID_BITS + 1)  # panel centre / half-width numerators are in units of 2^-33
M_MAX = 1 << 20  # |m| * N < 2^53: exact int64 -> float64 conversion
_TWO_PI = 2.0 * math.pi

# --------------------------------------------------------------------------------------------------
# Panel rule
# --------------------------------------------------------------------------------------------------
_C_BL = 10.0
_C_GEO = 1.0
_C_MID = 1.0
_SAFETY = 2.0
# Lowest degree of the single global panel: the Debye estimate undercounts for beta * W below about 1
# (5 nodes gave 1.04e-8 at tol 1e-8, beta * W = 0.1); degree 6 is reached anyway for beta * W >~ 1.
_P_GLOBAL_MIN = 6


def _bl_estimate(nu: float, z: float) -> float:
    """`2 e^{-z} I_nu(z)` (Debye leading order): Legendre tail of `e^{-z(1+t)}` on one panel."""
    if z <= 0.0:
        return 0.0
    s = z / nu
    r = math.sqrt(1.0 + s * s)
    return 2.0 * math.exp(nu * (r + math.log(s / (1.0 + r)) - s)) / (math.sqrt(2.0 * math.pi * nu) * math.sqrt(r))


def _p_bl(a: float, tol: float, pmin: int = 2, pmax: int = 4000) -> int:
    """Smallest degree resolving `e^{-a (1 + t)/2}` on a panel to `tol` (boundary-layer panel)."""
    z = 0.5 * a
    if _bl_estimate(pmin + 1.0, z) * _C_BL <= tol:
        return pmin
    lo, hi = pmin, pmax
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _bl_estimate(mid + 1.0, z) * _C_BL <= tol:
            hi = mid
        else:
            lo = mid
    return hi


def _p_geo(r: float, tol: float) -> int:
    """Degree of a geometric panel of ratio `r` (Bernstein ellipse of the nearest end singularity)."""
    rho = (math.sqrt(r) + 1.0) / (math.sqrt(r) - 1.0)
    return max(2, int(math.ceil(math.log(_C_GEO / tol) / math.log(rho))))


def _p_mid(x: float, lam: float, tol: float) -> int:
    """Degree of the merged middle panel `[x, 1 - x]` (units of beta)."""
    pb = _p_bl(lam * (1.0 - 2.0 * x), tol)
    if x <= 0.0:
        return pb
    pe = int(math.ceil(math.log(_C_MID / tol) / math.acosh(1.0 / (1.0 - 2.0 * x))))
    return max(2, min(pe, pb))


@lru_cache(maxsize=256)
def _default_params_cached(lam: float, tol: float) -> Tuple[Tuple[int, ...], Tuple[int, ...], int, int]:
    t = tol / _SAFETY
    p0 = max(_P_GLOBAL_MIN, _p_mid(0.0, lam, t))
    best: Tuple[int, List[float], List[int], int] = (p0 + 1, [], [], p0)
    a_grid = [2.0 * 1.08**i for i in range(200) if 2.0 * 1.08**i < 0.45 * lam]
    r_grid = [2.0 + 0.5 * i for i in range(21)]
    prev_best_k = best[0]
    for k_side in range(1, 9):
        best_k = None
        for a in a_grid:
            pe = _p_bl(a, t)
            for r in r_grid if k_side >= 2 else [1.0]:
                x_k = a / lam * r ** (k_side - 1)
                if x_k >= 0.45:
                    continue
                pg = _p_geo(r, t) if k_side >= 2 else 0
                pm = _p_mid(x_k, lam, t)
                n = 2 * (pe + (k_side - 1) * pg) + pm + 1
                best_k = n if best_k is None else min(best_k, n)
                if n < best[0]:
                    best = (n, [a / lam * r**k for k in range(k_side)], [pe] + [pg] * (k_side - 1), pm)
        if best_k is None or best_k > prev_best_k:
            break
        prev_best_k = best_k
    n, xs, degs, pm = best
    breaks = tuple(int(math.floor(x * _G + 0.5)) for x in xs)
    return breaks, tuple(int(d) for d in degs), int(pm), int(n)


def filon_default_params(beta: float, width: float, tol: float = 1.0e-10) -> Dict:
    """
    Panel layout for `beta * width` and the relative tolerance `tol` (`0 < tol < 1`). `width` must bound
    the transition energies: use the full band width `max(xi) - min(xi)` over the whole `k` mesh.

    Returns `{"breaks": [int], "degrees": [int], "p_mid": int, "n_nodes": int, "beta_W": float, "tol": float}`,
    with the side breakpoints in units of `beta / 2^32` (the mirror images are implied).
    """
    tol = float(tol)
    if not (0.0 < tol < 1.0):
        raise ValueError("filon tolerance must satisfy 0 < tol < 1.")
    beta = float(beta)
    width = float(width)
    if not (beta > 0.0 and math.isfinite(beta)) or not (width >= 0.0 and math.isfinite(width)):
        raise ValueError("beta must be positive and width non-negative.")
    lam = max(beta * width, 1.0e-6)
    breaks, degs, pm, n = _default_params_cached(lam, tol)
    return {"breaks": list(breaks), "degrees": list(degs), "p_mid": pm, "n_nodes": n, "beta_W": lam, "tol": tol}


def _panel_table(params: Dict) -> List[Tuple[int, int, int, int]]:
    """`[(Na, Nb, p, offset)]` left to right; `Na`, `Nb` integer breakpoints in units of `beta / 2^32`."""
    br = [int(b) for b in params["breaks"]]
    dg = [int(d) for d in params["degrees"]]
    pm = int(params["p_mid"])
    if len(br) != len(dg) or pm < 1 or any(d < 1 for d in dg):
        raise ValueError("Invalid filon panel parameters.")
    left = [0] + br
    if any(b <= a for a, b in zip(left[:-1], left[1:])) or 2 * left[-1] >= _G:
        raise ValueError("Filon breakpoints must increase and stay below beta / 2.")
    spans = [(a, b, p) for a, b, p in zip(left[:-1], left[1:], dg)]
    spans.append((left[-1], _G - left[-1], pm))
    spans += [(_G - b, _G - a, p) for a, b, p in reversed(list(zip(left[:-1], left[1:], dg)))]
    out, off = [], 0
    for a, b, p in spans:
        out.append((a, b, p, off))
        off += p
    return out


def _n_nodes(params: Dict) -> int:
    return 2 * sum(int(d) for d in params["degrees"]) + int(params["p_mid"]) + 1


# --------------------------------------------------------------------------------------------------
# Reference panel: LGL nodes and Legendre coefficients of the Lagrange basis
# --------------------------------------------------------------------------------------------------


def _legendre_all(n: int, x: np.ndarray) -> np.ndarray:
    out = np.empty((x.size, n + 1))
    out[:, 0] = 1.0
    if n >= 1:
        out[:, 1] = x
    for k in range(1, n):
        out[:, k + 1] = ((2 * k + 1) * x * out[:, k] - k * out[:, k - 1]) / (k + 1)
    return out


@lru_cache(maxsize=None)
def _gauss_legendre(n: int) -> Tuple[np.ndarray, np.ndarray]:
    i = np.arange(1, n + 1, dtype=np.float64)
    x = np.cos(np.pi * (i - 0.25) / (n + 0.5))
    for _ in range(100):
        P = _legendre_all(n, x)
        dp = n * (x * P[:, n] - P[:, n - 1]) / (x * x - 1.0)
        dx = P[:, n] / dp
        x = x - dx
        if np.max(np.abs(dx)) < 1e-15:
            break
    P = _legendre_all(n, x)
    dp = n * (x * P[:, n] - P[:, n - 1]) / (x * x - 1.0)
    w = 2.0 / ((1.0 - x * x) * dp * dp)
    o = np.argsort(x)
    x, w = x[o], w[o]
    return 0.5 * (x - x[::-1]), 0.5 * (w + w[::-1])


@lru_cache(maxsize=None)
def _lgl_nodes(p: int) -> np.ndarray:
    """`p + 1` Legendre-Gauss-Lobatto points, ascending, exactly antisymmetric, `+-1` exact."""
    x = -np.cos(np.pi * np.arange(p + 1) / p)
    for _ in range(200):
        P = _legendre_all(p, x)
        x_old = x
        x = x_old - (x_old * P[:, p] - P[:, p - 1]) / ((p + 1) * P[:, p])
        if np.max(np.abs(x - x_old)) < 1e-16:
            break
    x[0], x[-1] = -1.0, 1.0
    return 0.5 * (x - x[::-1])


def _lagrange_barycentric(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    d = 2.0 * (t[:, None] - t[None, :])
    np.fill_diagonal(d, 1.0)
    b = 1.0 / np.prod(d, axis=1)
    diff = x[:, None] - t[None, :]
    hit = diff == 0.0
    q = b[None, :] / np.where(hit, 1.0, diff)
    out = q / np.sum(q, axis=1, keepdims=True)
    rows = np.any(hit, axis=1)
    if np.any(rows):
        out[rows] = hit[rows].astype(np.float64)
    return out


@lru_cache(maxsize=None)
def _legendre_coefficients(p: int) -> np.ndarray:
    """`C[k, j]` with `l_j(t) = sum_k C[k, j] P_k(t)` for the degree-`p` LGL basis (exact `(p+1)`-point Gauss rule)."""
    t = _lgl_nodes(p)
    xq, wq = _gauss_legendre(p + 1)
    ell = _lagrange_barycentric(t, xq)
    P = _legendre_all(p, xq)
    C = np.zeros((p + 1, p + 1))
    for q in range(p + 1):  # fixed ascending order
        C += (P[q, :] * wq[q])[:, None] * ell[q, :][None, :]
    C *= ((2.0 * np.arange(p + 1) + 1.0) / 2.0)[:, None]
    return C


# --------------------------------------------------------------------------------------------------
# Exact phases and spherical Bessel functions
# --------------------------------------------------------------------------------------------------


def _cos_sin_2pi(num: np.ndarray, den_bits: int) -> Tuple[np.ndarray, np.ndarray]:
    """`cos`, `sin` of `2 pi num / 2^den_bits` for integer `num >= 0`, by exact quadrant reduction."""
    den = 1 << den_bits
    r = np.asarray(num, dtype=np.int64) % den
    quarter = den >> 2
    q = r // quarter
    s = r - q * quarter
    flip = 2 * s > quarter
    s2 = np.where(flip, quarter - s, s)
    ang = (_TWO_PI / den) * s2.astype(np.float64)  # in [0, pi/4]
    c0, s0 = np.cos(ang), np.sin(ang)
    c1 = np.where(flip, s0, c0)
    s1 = np.where(flip, c0, s0)
    cq = np.select([q == 0, q == 1, q == 2, q == 3], [c1, -s1, -c1, s1])
    sq = np.select([q == 0, q == 1, q == 2, q == 3], [s1, c1, -s1, -c1])
    return cq, sq


_SERIES_TERMS = 16  # fixed term count (no data-dependent stop): row independence


def _sph_bessel(kmax: int, x: np.ndarray, sx: np.ndarray, cx: np.ndarray) -> np.ndarray:
    """`j_0 .. j_kmax` at `x >= 0` from exact `sin x`, `cos x`; shape `(len(x), kmax + 1)`; regime chosen per row."""
    n = x.size
    out = np.zeros((n, kmax + 1))
    out[x == 0.0, 0] = 1.0
    sm = (x > 0.0) & (x <= 1.0)
    if np.any(sm):  # power series
        xs = x[sm]
        y = -0.5 * xs * xs
        lead = np.ones_like(xs)
        for k in range(kmax + 1):
            if k > 0:
                lead = lead * xs / (2 * k + 1)
            term = np.ones_like(xs)
            acc = term.copy()
            for i in range(1, _SERIES_TERMS + 1):
                term = term * y / (i * (2 * k + 2 * i + 1))
                acc = acc + term
            out[sm, k] = lead * acc
    fw = (x > 1.0) & (x >= kmax + 8.0)
    if np.any(fw):  # forward recurrence (stable for k < x)
        xf = x[fw]
        j0 = sx[fw] / xf
        out[fw, 0] = j0
        if kmax >= 1:
            j1 = (j0 - cx[fw]) / xf
            out[fw, 1] = j1
            jm, jc = j0, j1
            for k in range(1, kmax):
                jn = (2 * k + 1) / xf * jc - jm
                out[fw, k + 1] = jn
                jm, jc = jc, jn
    bw = (x > 1.0) & ~fw
    if np.any(bw):  # Miller backward recurrence
        xb = x[bw]
        ks = max(kmax, 1)
        n_start = kmax + 68
        yk1 = np.zeros_like(xb)
        yk = np.full_like(xb, 1e-200)
        store = np.zeros((xb.size, ks + 1))
        for k in range(n_start, 0, -1):
            ykm1 = (2 * k + 1) / xb * yk - yk1
            yk1, yk = yk, ykm1
            if k - 1 <= ks:
                store[:, k - 1] = yk
            ovf = np.abs(yk) > 1e200
            if np.any(ovf):
                yk = np.where(ovf, yk * 1e-200, yk)
                yk1 = np.where(ovf, yk1 * 1e-200, yk1)
                store = np.where(ovf[:, None], store * 1e-200, store)
        j0 = sx[bw] / xb
        j1 = (j0 - cx[bw]) / xb
        use0 = np.abs(j0) >= np.abs(j1)
        scale = np.where(use0, j0, j1) / np.where(use0, store[:, 0], store[:, 1])
        out[bw] = store[:, : kmax + 1] * scale[:, None]
    return out


# --------------------------------------------------------------------------------------------------
# Nodes and weights
# --------------------------------------------------------------------------------------------------


def filon_nodes(beta: float, params: Dict) -> np.ndarray:
    """Ascending `tau` nodes in `[0, beta]`, `tau[0] = 0`, `tau[-1] = beta`, `tau[n-1-nu] = beta - tau[nu]` exactly."""
    beta = float(beta)
    panels = _panel_table(params)
    n = _n_nodes(params)
    x = np.empty(n)
    for na, nb, p, off in panels:
        c = float(na + nb) / _G2
        h = float(nb - na) / _G2
        x[off : off + p + 1] = c + h * _lgl_nodes(p)
        x[off] = na / _G
        x[off + p] = nb / _G
    tau = beta * x
    half = n // 2
    tau[n - half :] = beta - tau[:half][::-1]
    if n % 2 == 1:
        tau[half] = 0.5 * beta
    tau[0], tau[-1] = 0.0, beta
    return tau


def filon_weights(beta: float, params: Dict, m: Sequence[int]) -> np.ndarray:
    """
    Weights `w[i, nu]` (shape `(len(m), n_nodes)`, complex, C-contiguous) with
    `int_0^beta e^{2 pi i m_i tau / beta} chi(tau) dtau ~= sum_nu w[i, nu] chi(tau_nu)` for integer `|m_i| < 2^20`.
    Row `i` depends only on `m_i`.
    """
    beta = float(beta)
    m = np.asarray(m, dtype=np.int64).ravel()
    am = np.abs(m)
    if am.size and int(am.max()) >= M_MAX:
        raise ValueError("|m| must be < 2^20.")
    neg = m < 0
    n = _n_nodes(params)
    wre = np.zeros((m.size, n))
    wim = np.zeros((m.size, n))
    for na, nb, p, off in _panel_table(params):
        nc, nh = na + nb, nb - na
        cph, sph = _cos_sin_2pi(am * nc, GRID_BITS + 1)
        cw, sw = _cos_sin_2pi(am * nh, GRID_BITS + 1)
        wl = (_TWO_PI / _G2) * (am * nh).astype(np.float64)
        J = _sph_bessel(p, wl, sw, cw)
        C = _legendre_coefficients(p)
        mre = np.zeros((m.size, p + 1))
        mim = np.zeros((m.size, p + 1))
        for k in range(p + 1):  # i^k = 1, i, -1, -i
            a = 2.0 * J[:, k]
            if k % 4 == 0:
                mre += a[:, None] * C[k][None, :]
            elif k % 4 == 1:
                mim += a[:, None] * C[k][None, :]
            elif k % 4 == 2:
                mre -= a[:, None] * C[k][None, :]
            else:
                mim -= a[:, None] * C[k][None, :]
        mim = np.where(neg[:, None], -mim, mim)
        sp = np.where(neg, -sph, sph)
        scale = beta * (float(nh) / _G2)
        wre[:, off : off + p + 1] += scale * (cph[:, None] * mre - sp[:, None] * mim)
        wim[:, off : off + p + 1] += scale * (cph[:, None] * mim + sp[:, None] * mre)
    # exact mirror symmetry (bosonic: e^{i Omega beta} = 1)
    re = 0.5 * (wre + wre[:, ::-1])
    im = 0.5 * (wim - wim[:, ::-1])
    return np.ascontiguousarray(re + 1j * im)
