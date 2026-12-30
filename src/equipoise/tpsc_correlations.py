# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Two-Particle Self-Consistent (TPSC) Correlations, 3D Ordering, Spinor-SOC & Pairing
===================================================================================

Implements the Vilk–Tremblay Two-Particle Self-Consistent (`TPSC`) method, its 3D quasi-2D
magnetic ordering extension (Dare, Vilk & Tremblay, *Phys. Rev. B* **53**, 14236 (1996)), and
its SU(2)-broken spin-orbit-coupled (`SpinorTightBinding`) extension in pure Python + NumPy:

1. **Self-Consistent Pauli Local-Moment & Charge Sum Rules (`run_tpsc`)**:
   - Determines effective spin- and charge-channel vertices `U_sp(T)` and `U_ch(T)` without
     hand-tuned Stoner scaling by enforcing exact local Pauli sum rules:
       `D_a^spin(U_sp) = n_a / 2 - 2 < (S_a^z)^2 > == D_a^ansatz(U_sp)`,
       `D_a^charge(U_ch) = ( <delta n_a^2> + n_a^2 - n_a ) / 2 == D_a^*`,
     using the particle–hole-symmetric Vilk–Tremblay local ansatz (`n_a <= 1` and `n_a > 1`).
   - Closes the infinite bosonic Matsubara sum via an **exact resummed Bose-pole high-frequency
     tail** (`coth(omega / (2 kT)) / (2 omega)`) so strong-coupling `U_ch >> W` remains smooth,
     monotone, and cutoff-converged.
   - Strictly enforces the 2D Mermin–Wagner theorem (`alpha_spin_tpsc < 1` at all `T > 0`).

2. **3D Periodic Dispersion & Finite-Temperature 3D Magnetic Ordering
   (`quasi2d_periodic_wannier`, `run_tpsc(..., nk=(n1, n2, n3))`,
   `find_tpsc_3d_ordering_temperature`)**:
   - Supports 3D periodic `WannierTightBinding` models (`nk = (n1, n2, n3)`, `n3 >= 2`) via
     3D Filon–Legendre dynamic bare bubbles and exact Schwinger proper-time singular-cell
     integration at the zero-frequency Bragg peak, capturing the true 3D ordering transition
     `0 < T_SDW^TPSC(t_z) < T_SDW^RPA(t_z)` and the dimensional crossover `T_SDW(t_z -> 0) -> 0`.

3. **Spin-Anisotropic / SOC-Coupled Spinor TPSC (`run_spinor_tpsc`,
   `solve_spinor_tpsc_pairing_gap`)**:
   - Extends TPSC to `SpinorTightBinding` models (Ising SOC, Rashba SOC, atomic `L . S`,
     Zeeman/altermagnetic exchange fields, and uniaxial spin-exchange anisotropy) in the `4P x 4P`
     orthonormal Pauli channel basis (`tau^mu = sigma^mu / sqrt(2)`), enforcing the exact
     SU(2)-independent total-spin trace sum rule
       `D_a^spin = n_a / 2 - (2 / 3) ( <S_{a,x}^2> + <S_{a,y}^2> + <S_{a,z}^2> ) == D_a^ansatz`,
     and solving the antisymmetrized mixed singlet–triplet linearized Cooper gap equation.

4. **One-Loop TPSC Pseudogap Self-Energy, Galitskii–Migdal Audit & Pairing
   (`tpsc_to_flex_result`, `solve_tpsc_pairing_gap`, `scan_tpsc_temperature`)**:
   - Computes `Sigma^(1)(k, i w_n)` from the asymmetric bare x renormalized fluctuation vertex,
     audits `Tr[Sigma^(1) G^(0)] == sum_s U_s (D_s^* - n_s^2 / 4)`, and solves the full
     Matsubara + full-BZ linearized superconducting gap equation in 2D or 3D.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings
import math
from typing import Any, Dict, List, Literal, Sequence, Tuple

import numpy as np

from .abinitio import WannierTightBinding, build_kanamori_four_index_tensor
from .fluctuation_dynamic import (
    DynamicSusceptibility,
    _tail_sum,
    matsubara_bare_susceptibility,
)
from .fluctuation_filon import (
    _gauss_legendre,
    filon_default_params,
    filon_nodes,
    filon_weights,
)
from .fluctuation_flex import (
    FlexResult,
    FlexState,
    _Grid,
    _bloch_on_mesh,
    _boson_to_tau,
    _bubble_jump,
    _fermion_to_tau,
    _g_tau,
    _minus_spatial,
    _solve_mu,
    _tau_to_fermion,
    dressed_bubble,
)
from .fluctuation_flex_gap import _arnoldi_largest
from .fluctuation_pairing import (
    FluctuationPairingRefusal,
    InteractionKernel,
    PairBasis,
    _bilinear,
    _fermi,
    classify_pairing_symmetry,
    fermi_surface,
    local_interaction_kernel,
    normal_state,
    same_site_pairs,
)
from .spin_orbit_pairing import (
    SpinOrbitGapResult,
    SpinorTightBinding,
    _PAULI_TAU,
    _SIGMA_X,
    _SIGMA_Y,
    _SIGMA_Z,
    _decompose_singlet_triplet_weights,
    _hermitian_lanczos_top_k,
    _minus_k_2d,
    _pp_cooper_kernel,
    _solve_spinful_mu,
)

__all__ = [
    "TPSCResult",
    "TPSCPairingResult",
    "TPSC3DOrderingResult",
    "SpinorTPSCResult",
    "quasi2d_periodic_wannier",
    "run_tpsc",
    "tpsc_to_flex_result",
    "solve_tpsc_pairing_gap",
    "scan_tpsc_temperature",
    "find_tpsc_3d_ordering_temperature",
    "run_spinor_tpsc",
    "solve_spinor_tpsc_pairing_gap",
]


def _normalize_nk_2d_or_3d(nk: int | Sequence[int]) -> Tuple[int, ...]:
    if isinstance(nk, (int, np.integer)):
        n = int(nk)
        if n < 2:
            raise ValueError(f"nk must be >= 2, got {n}.")
        return (n, n)
    tup = tuple(int(x) for x in nk)
    if len(tup) == 2:
        if tup[0] < 2 or tup[1] < 2:
            raise ValueError(f"2D nk must have entries >= 2, got {nk!r}.")
        return tup
    if len(tup) == 3:
        if tup[0] < 2 or tup[1] < 2 or tup[2] < 1:
            raise ValueError(f"3D nk must have n1, n2 >= 2 and n3 >= 1, got {nk!r}.")
        return tup
    raise ValueError(f"nk must be int >= 2, 2-tuple, or 3-tuple, got {nk!r}.")


def quasi2d_periodic_wannier(
    *,
    t: float = 1.0,
    t_prime: float = 0.0,
    t_z: float = 0.2,
    n_sublayers: int = 1,
    t_perp_intra: float = 0.0,
) -> WannierTightBinding:
    """
    Constructs a spinless 3D periodic quasi-2D / cubic `WannierTightBinding` model with in-plane
    hoppings `(-t, -t_prime)`, optional intra-cell sublayer hopping `-t_perp_intra`, and periodic
    out-of-plane interlayer hopping `-t_z` along `R = (0, 0, +/- 1)`.
    """
    m = int(n_sublayers)
    if m < 1:
        raise ValueError(f"n_sublayers must be >= 1, got {n_sublayers}.")
    t_f = float(t)
    tp_f = float(t_prime)
    tz_f = float(t_z)
    tpi_f = float(t_perp_intra)

    blocks: Dict[Tuple[int, int, int], np.ndarray] = {}

    def _blk(r: Tuple[int, int, int]) -> np.ndarray:
        if r not in blocks:
            blocks[r] = np.zeros((m, m), dtype=np.complex128)
        return blocks[r]

    eye_m = np.eye(m, dtype=np.complex128)
    _blk((0, 0, 0))
    if m > 1 and abs(tpi_f) > 0.0:
        h0 = _blk((0, 0, 0))
        for l_idx in range(m - 1):
            h0[l_idx, l_idx + 1] -= tpi_f
            h0[l_idx + 1, l_idx] -= tpi_f

    if abs(t_f) > 0.0:
        for r_nn in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
            _blk(r_nn)[...] -= t_f * eye_m

    if abs(tp_f) > 0.0:
        for r_nnn in ((1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0)):
            _blk(r_nnn)[...] -= tp_f * eye_m

    if abs(tz_f) > 0.0:
        if m == 1:
            _blk((0, 0, 1))[0, 0] -= tz_f
            _blk((0, 0, -1))[0, 0] -= tz_f
        else:
            _blk((0, 0, 1))[m - 1, 0] -= tz_f
            _blk((0, 0, -1))[0, m - 1] -= tz_f

    r_list = sorted(blocks.keys())
    return WannierTightBinding(
        num_wann=m,
        r_vectors=np.array(r_list, dtype=np.int64),
        ndegen=np.ones(len(r_list), dtype=np.int64),
        h_r_meV=np.array([blocks[r] for r in r_list], dtype=np.complex128),
        orbital_site_indices=list(range(m)),
        orbital_labels=[f"layer_{i}" for i in range(m)],
        spinor=False,
        fermi_energy_meV=0.0,
    )


# -----------------------------------------------------------------------------
# Precomputed 5-panel graded Gauss-Legendre rule on [0, pi/2] for 3D Schwinger
# proper-time singular-cell integration
# -----------------------------------------------------------------------------
def _build_theta_quadrature() -> Tuple[np.ndarray, np.ndarray]:
    edges = (0.0, 0.015, 0.15, 0.25 * math.pi, 0.5 * math.pi - 0.15, 0.5 * math.pi - 0.015, 0.5 * math.pi)
    x_gl, w_gl = _gauss_legendre(16)
    nodes: List[np.ndarray] = []
    weights: List[np.ndarray] = []
    for a, b in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        nodes.append(mid + half * x_gl)
        weights.append(half * w_gl)
    return np.concatenate(nodes), np.concatenate(weights)


_THETA_NODES, _THETA_WEIGHTS = _build_theta_quadrature()
_SIN_THETA = np.sin(_THETA_NODES)
_COS_THETA = np.cos(_THETA_NODES)
_TAN_THETA = _SIN_THETA / _COS_THETA
_TAN2_THETA = _TAN_THETA * _TAN_THETA


def _erf_vec(x: np.ndarray) -> np.ndarray:
    return np.fromiter((math.erf(float(v)) for v in x), dtype=np.float64, count=x.size)


def _schwinger_3d_cell_integral(delta: float, a0: float, a1: float, a2: float) -> float:
    """
    Evaluates the 3D singular-cell continuum average
        `Phi(delta; a0, a1, a2) = int_{[-1/2, 1/2]^3} d^3u / (delta + a0 u0^2 + a1 u1^2 + a2 u2^2)`
    for `delta >= 0`, `a0, a1, a2 >= 0` using the exact factorized Schwinger proper-time map
    `s = s0 * tan^2(theta)` on `theta in (0, pi/2)`.
    Converges to a finite value at `delta = 0` iff `a0, a1, a2 > 0`; returns `+inf` if `delta == 0`
    and any `a_mu == 0` (2D / 1D Mermin-Wagner divergence).
    """
    d = max(0.0, float(delta))
    a_vals = (max(0.0, float(a0)), max(0.0, float(a1)), max(0.0, float(a2)))
    if d <= 0.0 and any(a <= 1.0e-30 for a in a_vals):
        return float("inf")
    if a_vals[0] + a_vals[1] + a_vals[2] <= 1.0e-30:
        return 1.0 / max(d, 1.0e-300)

    a_pos = [a for a in a_vals if a > 1.0e-30]
    geom_scale = (a_vals[0] * a_vals[1] * a_vals[2]) ** (1.0 / 3.0) if len(a_pos) == 3 else 0.0
    s0 = 1.0 / max(d, geom_scale, min(a_pos) if a_pos else 0.0, 1.0e-30)

    # Integral: int_0^{pi/2} 2 s0 sin(theta) exp(-d s0 tan^2(theta)) prod_mu g_tilde(s0 a_mu, theta) dtheta
    exp_arg = d * s0 * _TAN2_THETA
    integrand = np.where(exp_arg > 700.0, 0.0, 2.0 * s0 * _SIN_THETA * np.exp(-np.minimum(exp_arg, 700.0)))
    sqrt_pi = math.sqrt(math.pi)
    for a in a_vals:
        z0 = s0 * a
        if z0 <= 1.0e-30:
            # g(0) = 1 => g_tilde(0, theta) = 1 / cos(theta)
            integrand = integrand / _COS_THETA
            continue
        t = z0 * _TAN2_THETA
        small = t <= 1.0e-3
        g_tilde = np.empty_like(_THETA_NODES)
        if np.any(small):
            ts = t[small]
            g_tilde[small] = (1.0 - ts / 12.0 + (ts * ts) / 160.0 - (ts * ts * ts) / 2688.0) / _COS_THETA[small]
        if np.any(~small):
            mask = ~small
            sqrt_z0 = math.sqrt(z0)
            arg_erf = 0.5 * sqrt_z0 * _TAN_THETA[mask]
            erf_vals = np.where(arg_erf > 6.5, 1.0, _erf_vec(np.minimum(arg_erf, 6.5)))
            g_tilde[mask] = (sqrt_pi / (sqrt_z0 * _SIN_THETA[mask])) * erf_vals
        integrand = integrand * g_tilde
    return float(np.dot(_THETA_WEIGHTS, integrand))


def _scalar_boson_resummed_tail(lam: np.ndarray, n_m: int, kT: float, w4: float, w6: float) -> np.ndarray:
    """
    Computes `S_tail(lam) = 2 * kT * sum_{j = n_m}^{inf} [ -lam / (W_j^2 (W_j^2 + lam)) ]`
    with `W_j = 2 * pi * j * kT`. Exact for all `lam > 0` via the closed-form Bose identity
    `2 * kT * sum_{j=1}^{inf} [1/W_j^2 - 1/(W_j^2 + omega^2)] = 1/(12 kT) - [coth(omega/(2 kT))/(2 omega) - kT/omega^2]`.
    """
    arr = np.asarray(lam, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    w_cut = 2.0 * math.pi * float(n_m) * float(kT)
    w_cut2 = w_cut * w_cut

    small = np.abs(arr) <= 1.0e-4 * w_cut2
    if np.any(small):
        ls = arr[small]
        out[small] = -ls * w4 + (ls * ls) * w6

    pos = (~small) & (arr > 0.0)
    if np.any(pos):
        lp = arr[pos]
        om = np.sqrt(lp)
        x = om / (2.0 * float(kT))
        e2x = np.exp(-2.0 * np.minimum(x, 350.0))
        coth_x = np.where(x > 30.0, 1.0, (1.0 + e2x) / np.maximum(1.0 - e2x, 1.0e-300))
        full_sum = 1.0 / (12.0 * float(kT)) - (coth_x / (2.0 * om) - float(kT) / lp)
        if n_m > 1:
            js = np.arange(1, n_m, dtype=np.float64)
            wj2 = (2.0 * math.pi * float(kT) * js) ** 2
            prefix = 2.0 * float(kT) * np.sum(lp[:, None] / (wj2[None, :] * (wj2[None, :] + lp[:, None])), axis=1)
        else:
            prefix = 0.0
        out[pos] = -(full_sum - prefix)

    neg = (~small) & (arr < 0.0)
    if np.any(neg):
        ln = arr[neg]
        n_ext = 64
        js = np.arange(n_m, n_m + n_ext, dtype=np.float64)
        wj2 = (2.0 * math.pi * float(kT) * js) ** 2
        denom = np.maximum(wj2[None, :] + ln[:, None], 1.0e-30 * w_cut2)
        explicit = 2.0 * float(kT) * np.sum(-ln[:, None] / (wj2[None, :] * denom), axis=1)
        w4_rem = float(kT) * 2.0 * _tail_sum(n_m + n_ext, 4) / (2.0 * math.pi * float(kT)) ** 4
        w6_rem = float(kT) * 2.0 * _tail_sum(n_m + n_ext, 6) / (2.0 * math.pi * float(kT)) ** 6
        out[neg] = explicit - ln * w4_rem + (ln * ln) * w6_rem
    return out


def _band_fn_nd(evecs: np.ndarray, g: np.ndarray, conj_first: bool) -> np.ndarray:
    """Evaluates `sum_n conj(u_a) u_b g_n` (`conj_first`) or `sum_n u_a conj(u_b) g_n` on any 2D/3D mesh."""
    if conj_first:
        return (np.conj(evecs) * g[..., None, :]) @ np.swapaxes(evecs, -1, -2)
    return (evecs * g[..., None, :]) @ np.conj(np.swapaxes(evecs, -1, -2))


def _correlate_nd(a: np.ndarray, b: np.ndarray, pb: PairBasis, nk_t: Tuple[int, ...]) -> np.ndarray:
    sp_axes = tuple(range(len(nk_t)))
    n_k = int(np.prod(nk_t))
    ah = _minus_spatial(np.fft.fftn(a, axes=sp_axes), nk_t, 0)
    bh = np.fft.fftn(b, axes=sp_axes)
    f_idx, s_idx = np.asarray(pb.first), np.asarray(pb.second)
    prod = ah[..., f_idx[:, None], f_idx[None, :]] * bh[..., s_idx[:, None], s_idx[None, :]]
    return np.fft.ifftn(prod, axes=sp_axes) / float(n_k)


def _solve_spinless_mu_nd(evals: np.ndarray, density: float, kT: float) -> float:
    lo = float(np.min(evals)) - 20.0 * kT - 1.0
    hi = float(np.max(evals)) + 20.0 * kT + 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        fill = 2.0 * float(np.mean(np.sum(_fermi((evals - mid) / kT), axis=-1)))
        if fill < density:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-13 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


def _matsubara_bare_susceptibility_nd(
    wtb: WannierTightBinding,
    nk_t: Tuple[int, ...],
    *,
    kT: float,
    density: float,
    pairs: PairBasis,
    n_matsubara: int,
    filon_tol: float = 1.0e-10,
) -> Tuple[float, DynamicSusceptibility]:
    """2D or 3D Filon-Legendre dynamic bare susceptibility `X0(q, i Omega_j)` in pure NumPy."""
    h_k = _bloch_on_mesh(wtb, nk_t, shift_fermi=True)
    evals, evecs = np.linalg.eigh(h_k)
    mu = _solve_spinless_mu_nd(evals, density, kT)
    xi = evals - mu
    f = _fermi(xi / kT)
    beta = 1.0 / kT
    nm = int(n_matsubara)
    p = pairs.size
    m = int(wtb.num_wann)
    n_k = int(np.prod(nk_t))

    chi_tau0 = _correlate_nd(_band_fn_nd(evecs, f, True), _band_fn_nd(evecs, 1.0 - f, False), pairs, nk_t)
    chi_tau_beta = _correlate_nd(_band_fn_nd(evecs, 1.0 - f, True), _band_fn_nd(evecs, f, False), pairs, nk_t)
    one = np.ones_like(xi)
    tail = np.zeros(nk_t + (p, p), dtype=np.complex128)
    for gm, gn, sgn in ((xi, f, 1.0), (xi * f, one, -1.0), (one, xi * f, -1.0), (f, xi, 1.0)):
        tail = tail + sgn * _correlate_nd(_band_fn_nd(evecs, gm, True), _band_fn_nd(evecs, gn, False), pairs, nk_t)

    width = float(np.max(xi) - np.min(xi))
    prm = filon_default_params(beta, width, filon_tol)
    tau_f = filon_nodes(beta, prm)
    wts = filon_weights(beta, prm, np.arange(0, nm))
    n_f = int(tau_f.size)

    x0 = np.empty((nm,) + nk_t + (p, p), dtype=np.complex128)
    bcast = (slice(None),) + (None,) * (len(nk_t) + 2)
    x0[...] = wts[:, 0][bcast] * chi_tau0[None] + wts[:, -1][bcast] * chi_tau_beta[None]
    x0f = x0.reshape(nm, -1)
    log_f = -np.logaddexp(0.0, xi * beta)
    log_h = -np.logaddexp(0.0, -xi * beta)
    col = 65536
    for j0 in range(1, n_f - 1, 16):
        jb = min(16, n_f - 1 - j0)
        chib = np.stack(
            [
                _correlate_nd(
                    _band_fn_nd(evecs, np.exp(tau_f[j] * xi + log_f), True),
                    _band_fn_nd(evecs, np.exp(-tau_f[j] * xi + log_h), False),
                    pairs,
                    nk_t,
                ).reshape(-1)
                for j in range(j0, j0 + jb)
            ]
        )
        for c0 in range(0, chib.shape[1], col):
            x0f[:, c0 : c0 + col] += wts[:, j0 : j0 + jb] @ chib[:, c0 : c0 + col]

    occ = np.mean(np.sum((np.abs(evecs) ** 2) * f[..., None, :], axis=-1).reshape(n_k, m), axis=0)
    omegas = 2.0 * math.pi * kT * np.arange(0, nm, dtype=np.float64)
    dtw = float(np.max(np.diff(tau_f)) * width) if n_f > 1 else 0.0
    dyn = DynamicSusceptibility(
        x0=x0,
        omegas=omegas,
        tail=tail,
        chi_tau0=chi_tau0,
        pairs=pairs,
        kT=float(kT),
        method="filon",
        n_tau=n_f,
        dtau_times_bandwidth=dtw,
        orbital_occupations_per_spin=np.real(occ),
        chi_tau_beta=chi_tau_beta,
        tau_quadrature={
            "kind": "filon-lgl",
            "tol": float(filon_tol),
            "breaks": [b / float(1 << 32) for b in prm["breaks"]],
            "degrees": list(prm["degrees"]),
            "p_mid": int(prm["p_mid"]),
            "n_nodes": n_f,
            "backend": "numpy",
        },
    )
    return float(mu), dyn


def _build_resummed_tail_prep(
    x0: np.ndarray,
    tail: np.ndarray,
    chi_tau0: np.ndarray,
    chi_tau_beta: np.ndarray | None,
    *,
    n_matsubara: int,
    kT: float,
) -> Dict[str, Any]:
    """Precomputes `R2(q) = sqrt(C2(q))`, `R0(q) = sqrt(X0(q, 0))`, and tail weights once."""
    c2 = 0.5 * (tail + np.conj(np.swapaxes(tail, -1, -2)))
    evals, evecs = np.linalg.eigh(c2)
    r2 = (evecs * np.sqrt(np.maximum(evals, 0.0))[..., None, :]) @ np.conj(np.swapaxes(evecs, -1, -2))

    x_stat = 0.5 * (x0[0] + np.conj(np.swapaxes(x0[0], -1, -2)))
    ev_x, vec_x = np.linalg.eigh(x_stat)
    r0 = (vec_x * np.sqrt(np.maximum(ev_x, 0.0))[..., None, :]) @ np.conj(np.swapaxes(vec_x, -1, -2))

    nm = int(n_matsubara)
    kt = float(kT)
    w4 = kt * 2.0 * _tail_sum(nm, 4) / (2.0 * math.pi * kt) ** 4
    w6 = kt * 2.0 * _tail_sum(nm, 6) / (2.0 * math.pi * kt) ** 6
    c1 = None if chi_tau_beta is None else (chi_tau_beta - chi_tau0)
    w2 = kt * 2.0 * _tail_sum(nm, 2) / (2.0 * math.pi * kt) ** 2
    return {"r2": r2, "r0": r0, "w2": w2, "w4": w4, "w6": w6, "c1": c1}


def _check_tail_onset(x0: np.ndarray, tail: np.ndarray, kt: float) -> None:
    # Diagnostic only. For diagonal spin/density auto-correlations there is no 1/omega term.
    ref = np.diagonal(tail, axis1=-2, axis2=-1).real
    scale = float(np.max(np.abs(ref)))
    if scale > 0.:
        om = 2. * math.pi * (x0.shape[0] - 1) * kt
        last = np.diagonal(x0[-1], axis1=-2, axis2=-1).real * om ** 2
        mismatch = float(np.max(np.abs(last - ref))) / scale
        if mismatch > 0.1:
            warnings.warn(
                f"Last bosonic sample differs from its leading moment by {mismatch:.1%} of the peak. "
                "Repeat at larger n_freq before interpreting the vertices.",
                RuntimeWarning, stacklevel=3,
            )



def _refuse_unsampled_kz(r_vectors: np.ndarray, nk_t: Tuple[int, ...], where: str) -> None:
    """A model with `R_z != 0` hoppings on a mesh without `k_z` points would be solved at `k_z = 0` only."""
    if bool(np.any(np.asarray(r_vectors)[:, 2] != 0)) and (len(nk_t) == 2 or nk_t[2] < 2):
        raise FluctuationPairingRefusal(
            f"{where}: the model has R_z != 0 hoppings, but nk={nk_t!r} samples only k_z = 0; pass nk=(n1, n2, n3) with n3 >= 2.",
            {"reason": "kz_dispersion_not_sampled"},
        )


def _i0e(z: np.ndarray) -> np.ndarray:
    """`exp(-z) I0(z)` for `z >= 0`."""
    z = np.asarray(z, dtype=np.float64)
    big = z > 500.0
    zb = np.where(big, z, 1.0)
    asym = (1.0 + 1.0 / (8.0 * zb) + 9.0 / (128.0 * zb * zb)) / np.sqrt(2.0 * math.pi * zb)
    zs = np.where(big, 0.0, z)
    return np.where(big, asym, np.exp(-zs) * np.i0(zs))


def _lattice_green_origin(delta: float, b: Sequence[float]) -> float:
    """Brillouin-zone average of `1 / (delta + sum_i b_i (1 - cos k_i))` as `int_0^inf ds exp(-delta s) prod_i exp(-b_i s) I0(b_i s)`."""
    bv = [float(x) for x in b if float(x) > 0.0]
    d = max(0.0, float(delta))
    if d <= 0.0 and len(bv) < 3:
        return float("inf")
    if not bv:
        return 1.0 / d
    s_lo = 1.0e-3 / max(max(bv), d)
    s_alg = 1.0e12 / min(bv)
    s_hi = min(60.0 / d, s_alg) if d > 0.0 else s_alg
    s_hi = max(s_hi, 10.0 * s_lo)
    n_pan = max(8, int(math.ceil(4.0 * math.log10(s_hi / s_lo))))
    edges = np.concatenate([[0.0], np.geomspace(s_lo, s_hi, n_pan + 1)])
    x_gl, w_gl = _gauss_legendre(16)
    half = 0.5 * np.diff(edges)
    s = (0.5 * (edges[1:] + edges[:-1]))[:, None] + half[:, None] * x_gl[None, :]
    val = np.exp(-d * s)
    for x in bv:
        val = val * _i0e(x * s)
    out = float(np.sum(half[:, None] * w_gl[None, :] * val))
    if d * s_hi < 1.0 and len(bv) == 3:
        out += 2.0 / math.sqrt(s_hi) / math.sqrt((2.0 * math.pi) ** 3 * bv[0] * bv[1] * bv[2])
    return out


def _lattice_peak_weight(delta: float, b: Sequence[float], nk: Sequence[int]) -> float:
    """
    Weight of one mesh point that turns the mesh sum of `1 / (1 - lambda(q))` into its Brillouin-zone integral when
    `1 - lambda(q) = delta + sum_i b_i (1 - cos q_i)` near the peak: `N * (integral - mesh sum without the peak point)`.
    Axes with `b_i = 0` carry equal peaks at every mesh point and are left out.
    """
    ax = [(float(x), int(n)) for x, n in zip(b, nk) if float(x) > 0.0]
    full = _lattice_green_origin(delta, [x for x, _ in ax])
    if not math.isfinite(full):
        return float("inf")
    e = np.zeros((1,), dtype=np.float64)
    for x, n in ax:
        e = (e[:, None] + x * (1.0 - np.cos(2.0 * math.pi * np.arange(n) / float(n)))[None, :]).reshape(-1)
    rest = float(np.sum(1.0 / (max(0.0, float(delta)) + e[1:]))) if e.size > 1 else 0.0
    return full * float(e.size) - rest


def _apply_3d_peak_cell_schwinger(
    lams_st: np.ndarray,
    inv_weights: np.ndarray,
    alpha: float,
) -> None:
    """
    Replaces `1 / (1 - lambda)` at the maximum of every eigenvalue branch by the weight that turns the mesh sum into the
    Brillouin-zone integral (`_lattice_peak_weight`). Branches are treated alike, so symmetry-degenerate channels stay degenerate.
    """
    if alpha <= 0.0 or lams_st.ndim != 4 or lams_st.shape[2] < 2:
        return
    nk = tuple(int(v) for v in lams_st.shape[:3])
    tie = 1.0e-11
    for br in range(lams_st.shape[-1]):
        lam = lams_st[..., br]
        top = float(np.max(lam))
        if top <= 0.0:
            continue
        for idx in np.argwhere(lam >= top * (1.0 - tie)):
            pt = tuple(int(v) for v in idx)
            lh = float(lam[pt])
            b: List[float] = []
            for ax, n in enumerate(nk):
                up, dn = list(pt), list(pt)
                up[ax] = (pt[ax] + 1) % n
                dn[ax] = (pt[ax] - 1) % n
                drop = 1.0 - 0.5 * (float(lam[tuple(up)]) + float(lam[tuple(dn)])) / lh
                b.append(lh * drop / (1.0 - math.cos(2.0 * math.pi / float(n))) if drop > tie else 0.0)
            if min(b) > 0.0:
                inv_weights[pt + (br,)] = _lattice_peak_weight(max(0.0, 1.0 - lh), b, nk)


def _solve_charge_vertex(eval_fn: Any, u_start: float, tol: float) -> float:
    """
    First root of the charge sum rule: `eval_fn(u) -> (f, alpha)` with `f(0) >= 0`. The search stays below the
    charge/orbital instability (`alpha < 1`) and refuses when the sum rule has no solution there.
    """
    f0, _ = eval_fn(0.0)
    if f0 <= tol:
        return 0.0
    us, fs = [0.0], [f0]
    u, capped = float(u_start), float("inf")
    for _ in range(200):
        f, a = eval_fn(u)
        if not math.isfinite(f) or a >= 1.0:
            capped = u
            u = 0.5 * (us[-1] + u)
            if capped - us[-1] <= 1.0e-6 * capped:
                break
            continue
        us.append(u)
        fs.append(f)
        if f <= 0.0:
            break
        if len(fs) >= 3 and fs[-1] >= fs[-2]:
            break
        u = min(2.0 * u, 0.5 * (u + capped))
        if u > 1.0e8 * max(1.0, float(u_start)):
            break
    if fs[-1] > 0.0 and len(fs) >= 3:
        lo, hi = us[-3], us[-1]
        gr = 0.5 * (math.sqrt(5.0) - 1.0)
        c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
        fc, fd = eval_fn(c)[0], eval_fn(d)[0]
        for _ in range(60):
            if min(fc, fd) <= 0.0 or hi - lo <= 1.0e-9 * max(1.0, hi):
                break
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - gr * (hi - lo)
                fc = eval_fn(c)[0]
            else:
                lo, c, fc = c, d, fd
                d = lo + gr * (hi - lo)
                fd = eval_fn(d)[0]
        if min(fc, fd) <= 0.0:
            us.append(c if fc <= 0.0 else d)
            fs.append(min(fc, fd))
            keep = [k for k in range(len(us) - 1) if us[k] < us[-1] and fs[k] > 0.0]
            us, fs = [us[k] for k in keep] + [us[-1]], [fs[k] for k in keep] + [fs[-1]]
    if fs[-1] > 0.0:
        raise FluctuationPairingRefusal(
            "The local charge sum rule has no solution U_ch below the charge/orbital instability of this model "
            f"(smallest remaining <n_up n_dn> mismatch {min(fs):.3e}).",
            {"reason": "charge_sum_rule_no_solution", "min_residual": float(min(fs))},
        )
    lo, hi, f_lo, f_hi = us[-2], us[-1], fs[-2], fs[-1]
    mid = hi
    for it in range(120):
        mid = 0.5 * (lo + hi)
        if it % 3 != 2 and abs(f_hi - f_lo) > 1.0e-30:
            cand = hi - f_hi * (hi - lo) / (f_hi - f_lo)
            mid = cand if lo < cand < hi else mid
        fm = eval_fn(mid)[0]
        if abs(fm) <= tol or hi - lo <= 1.0e-14 * max(1.0, abs(mid)):
            break
        if fm > 0.0:
            lo, f_lo = mid, fm
        else:
            hi, f_hi = mid, fm
    return mid


def _resummed_equal_time_local_generic(
    x0: np.ndarray,
    chi_tau0: np.ndarray,
    tail_prep: Dict[str, Any],
    u_mat: np.ndarray,
    *,
    n_matsubara: int,
    kT: float,
    sign: float,
    diag_indices: Sequence[int],
    regularize_3d_peak: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Evaluates equal-time correlators for `chi = (I - sign * X0 @ u_mat)^{-1} X0` on any 2D/3D mesh
    and matrix size `D` (`P` for spinless, `4P` for spinor Pauli).
    Returns `(local_diag_real [len(diag_indices)], chi_static [sp_shape, D, D], alpha_max_static)`.
    """
    dim = int(u_mat.shape[-1])
    n_sp = int(x0.ndim) - 3
    sp_shape = tuple(int(x0.shape[1 + d]) for d in range(n_sp))
    sp_axes = tuple(range(n_sp))
    eye = np.eye(dim, dtype=np.complex128)
    u_b_st = u_mat.reshape((1,) * n_sp + (dim, dim))
    u_b_dyn = u_mat.reshape((1,) * (1 + n_sp) + (dim, dim))

    # Static j = 0 via exact Hermitian Stoner eigendecomposition (nonsingular at alpha == 1 in 3D!)
    r0 = tail_prep["r0"]
    h_st = sign * (r0 @ u_b_st @ r0)
    h_st = 0.5 * (h_st + np.conj(np.swapaxes(h_st, -1, -2)))
    lams_st, vecs_st = np.linalg.eigh(h_st)
    alpha = float(np.max(lams_st))
    inv_w = 1.0 / np.maximum(1.0 - lams_st, 1.0e-300)
    if regularize_3d_peak and n_sp == 3 and sp_shape[2] >= 2 and alpha > 0.0:
        _apply_3d_peak_cell_schwinger(lams_st, inv_w, alpha)
    if not np.all(np.isfinite(inv_w)):
        # Divergence (e.g., 2D t_z = 0 at alpha == 1)
        nan_diag = np.full(len(diag_indices), float("inf"), dtype=np.float64)
        return nan_diag, np.full(sp_shape + (dim, dim), np.nan, dtype=np.complex128), alpha

    chi_0 = r0 @ ((vecs_st * inv_w[..., None, :]) @ np.conj(np.swapaxes(vecs_st, -1, -2))) @ r0
    chi_0 = 0.5 * (chi_0 + np.conj(np.swapaxes(chi_0, -1, -2)))

    # Nonzero Matsubara frequencies j = 1 .. n_m - 1 (always strictly nonsingular)
    if x0.shape[0] > 1:
        x0_pos = x0[1:]
        chi_pos = np.linalg.solve(eye - sign * (x0_pos @ u_b_dyn), x0_pos)
        delta_pos = chi_pos - x0_pos
        part = (chi_0 - x0[0]) + np.sum(delta_pos + np.conj(np.swapaxes(delta_pos, -1, -2)), axis=0)
    else:
        part = chi_0 - x0[0]

    r2 = tail_prep["r2"]
    g_tail = -sign * (r2 @ u_b_st @ r2)
    g_tail = 0.5 * (g_tail + np.conj(np.swapaxes(g_tail, -1, -2)))
    lams, vecs = np.linalg.eigh(g_tail)
    s_lams = _scalar_boson_resummed_tail(lams, n_matsubara, kT, tail_prep["w4"], tail_prep["w6"])
    tail = r2 @ ((vecs * s_lams[..., None, :]) @ np.conj(np.swapaxes(vecs, -1, -2))) @ r2
    if tail_prep["c1"] is not None:
        c1 = tail_prep["c1"]
        tail = tail - sign * tail_prep["w2"] * (c1 @ u_b_st @ c1)

    s_tot = chi_tau0 + float(kT) * part + tail
    s_tot = 0.5 * (s_tot + np.conj(np.swapaxes(s_tot, -1, -2)))
    s_mean = np.mean(s_tot, axis=sp_axes)
    loc_diag = np.array([float(np.real(s_mean[int(d), int(d)])) for d in diag_indices], dtype=np.float64)
    return loc_diag, chi_0, alpha


def _ansatz_double_occupancy_general(
    u_sp_orb: np.ndarray,
    u_bare_orb: np.ndarray,
    n_orb: np.ndarray,
    d_uncorr_orb: np.ndarray,
) -> np.ndarray:
    """
    Particle–hole-symmetric Vilk–Tremblay local ansatz `D_a^ansatz(U_sp_a)` interpolating linearly
    between `D_min = max(0, n_a - 1)` at `U_sp = 0` and `D_uncorr` at `U_sp = U_bare`.
    Reduces identically to the standard Vilk–Tremblay formula when `<S_a>_0 == 0`.
    """
    d_out = np.zeros_like(n_orb, dtype=np.float64)
    for a in range(n_orb.size):
        na = float(n_orb[a])
        ub = float(u_bare_orb[a])
        us = float(u_sp_orb[a])
        d0 = float(d_uncorr_orb[a])
        d_min = max(0.0, na - 1.0)
        if ub <= 0.0:
            d_out[a] = d0
        else:
            d_out[a] = d_min + max(0.0, d0 - d_min) * (us / ub)
    return d_out


def _build_site_kanamori_kernel(
    orbital_site_indices: Sequence[int],
    site_ids: Sequence[int],
    u_sites: Sequence[float],
    j_ratio_sites: Sequence[float],
    pairs: PairBasis,
) -> InteractionKernel:
    counts: Dict[int, int] = {}
    for s in orbital_site_indices:
        counts[int(s)] = counts.get(int(s), 0) + 1
    tensors: Dict[int, np.ndarray] = {}
    for idx, sid in enumerate(site_ids):
        m_s = counts[int(sid)]
        u_v = float(u_sites[idx])
        j_v = float(j_ratio_sites[idx]) * u_v
        tensors[int(sid)] = build_kanamori_four_index_tensor(m_s, u_v, j_v)
    return local_interaction_kernel(orbital_site_indices, tensors, pairs=pairs, description="TPSC Kanamori")


def _extract_spin_correlation_length(
    chi_spin_static: np.ndarray,
    dens: Sequence[int],
) -> Tuple[Tuple[float, ...], float]:
    """Estimates leading spin wavevector `Q` and correlation length `xi_sp` [in lattice cells] in 2D or 3D."""
    sp_shape = tuple(int(s) for s in chi_spin_static.shape[:-2])
    chi_tr = np.zeros(sp_shape, dtype=np.float64)
    for d in dens:
        chi_tr += np.real(chi_spin_static[..., int(d), int(d)])
    flat = int(np.argmax(chi_tr))
    coords = tuple(int(x) for x in np.unravel_index(flat, sp_shape))
    q_lead = tuple(float(coords[a]) / float(sp_shape[a]) for a in range(len(sp_shape)))
    c_max = float(chi_tr[coords])
    if c_max <= 0.0:
        return q_lead, 0.0

    xi2_vals: List[float] = []
    for ax, n_ax in enumerate(sp_shape):
        if n_ax < 2:
            continue
        c_p = list(coords)
        c_m = list(coords)
        c_p[ax] = (coords[ax] + 1) % n_ax
        c_m[ax] = (coords[ax] - 1) % n_ax
        c_nb = 0.5 * (float(chi_tr[tuple(c_p)]) + float(chi_tr[tuple(c_m)]))
        dq = 2.0 * math.pi / float(n_ax)
        if 0.0 < c_nb < c_max:
            xi2_vals.append((c_max / c_nb - 1.0) / (dq * dq))
    xi_sp = math.sqrt(max(0.0, float(np.mean(xi2_vals)))) if xi2_vals else 0.0
    return q_lead, float(xi_sp)


@dataclass(frozen=True)
class TPSCResult:
    wtb: WannierTightBinding
    nk: Tuple[int, ...]
    kT: float
    n_freq: int
    mu0: float
    mu_dressed: float
    density: float
    orbital_densities: np.ndarray  # (M,) total electrons per orbital
    site_ids: Tuple[int, ...]
    u_bare_sites: np.ndarray
    j_hund_bare_sites: np.ndarray
    u_spin_sites: np.ndarray
    u_charge_sites: np.ndarray
    double_occupancy_orbitals: np.ndarray
    double_occupancy_uncorrelated_orbitals: np.ndarray
    double_occupancy_spin_check: np.ndarray
    double_occupancy_charge_check: np.ndarray
    pauli_sum_rule_residual: float
    ansatz_residual: float
    alpha_spin_tpsc: float
    alpha_charge_tpsc: float
    alpha_spin_bare_rpa: float
    leading_q_spin_frac: Tuple[float, ...]
    spin_correlation_length_cells: float
    chi_spin_static: np.ndarray  # (*nk, P, P)
    chi_charge_static: np.ndarray  # (*nk, P, P)
    pairs: PairBasis
    sigma_tpsc: np.ndarray | None  # (2*n_freq, *nk, M, M)
    green_bare: np.ndarray | None
    green_dressed: np.ndarray | None
    quasiparticle_z_band: np.ndarray | None  # (*nk, M)
    galitskii_migdal_potential_energy: float | None
    ansatz_potential_energy: float
    galitskii_migdal_consistency_error: float | None
    converged: bool
    periodic_dim: int = 2
    ordered_3d_sdw: bool = False
    sdw_order_parameter_moment: float = 0.0
    _flex_state: FlexState | None = None
    _x0_grid: np.ndarray | None = None
    _x0_jump: np.ndarray | None = None
    _kernel_bare: InteractionKernel | None = None
    _kernel_spin: InteractionKernel | None = None
    _kernel_charge: InteractionKernel | None = None


def run_tpsc(
    wtb: WannierTightBinding,
    *,
    U: float | Sequence[float],
    J_hund: float | Sequence[float] = 0.0,
    nk: int | Sequence[int] = 16,
    kT: float = 0.25,
    density: float = 0.85,
    n_freq: int = 96,
    compute_self_energy: bool = True,
    tol: float = 1.0e-11,
) -> TPSCResult:
    """
    Runs Two-Particle Self-Consistent (`TPSC`) theory on a 2D or 3D spin-degenerate
    `WannierTightBinding` model, solving the Pauli local-moment and local-charge sum rules for
    `(U_sp, U_ch)` and optionally computing the one-loop pseudogap self-energy `Sigma^(1)(k, i w_n)`.
    For 3D meshes (`nk = (n1, n2, n3)` with `n3 >= 2`), detects finite-temperature 3D magnetic
    ordering (`ordered_3d_sdw = True`, `alpha_spin_tpsc == 1.0`) when `T <= T_SDW^TPSC(t_z)`.

    Validity & convergence notes:
    - TPSC is a weak-to-intermediate-coupling paramagnetic theory (`T > T_SDW`); below 3D `T_SDW`,
      only the phase flag `ordered_3d_sdw=True` is returned (`converged=False`, `NaN` ordered
      observables, and `compute_self_energy=True` raises `FluctuationPairingRefusal`).
    - `converged` checks the Pauli and ansatz sum-rule residuals on correlated (`U > 0`) sites
      only; uncorrelated (`U == 0`) sites have no local TPSC vertex to adjust.
    """
    if bool(getattr(wtb, "spinor", False)):
        raise FluctuationPairingRefusal(
            "run_tpsc requires spin-rotationally invariant (spinor=False) WannierTightBinding models; "
            "use run_spinor_tpsc for SpinorTightBinding models.",
            {"reason": "spinor_not_supported"},
        )
    nk_t = _normalize_nk_2d_or_3d(nk)
    periodic_dim = 3 if (len(nk_t) == 3 and nk_t[2] >= 2) else 2
    kt = float(kT)
    if not (math.isfinite(kt) and kt > 0.0):
        raise ValueError(f"kT must be positive finite, got {kT!r}.")
    nf = int(n_freq)
    if nf < 8:
        raise ValueError(f"n_freq must be >= 8, got {nf}.")
    m = int(wtb.num_wann)
    dens_val = float(density)
    if not (math.isfinite(dens_val) and 0.0 < dens_val < 2.0 * float(m)):
        raise ValueError(f"density must lie strictly in (0, {2 * m}), got {density!r}.")

    site_ids = tuple(sorted({int(s) for s in wtb.orbital_site_indices}))
    n_sites = len(site_ids)
    site_to_idx = {sid: idx for idx, sid in enumerate(site_ids)}
    site_orbs = [[a for a, s in enumerate(wtb.orbital_site_indices) if int(s) == sid] for sid in site_ids]

    if isinstance(U, (int, float, np.integer, np.floating)):
        u_bare_sites = np.full(n_sites, float(U), dtype=np.float64)
    else:
        u_bare_sites = np.asarray(U, dtype=np.float64).reshape(n_sites)
    if isinstance(J_hund, (int, float, np.integer, np.floating)):
        j_bare_sites = np.full(n_sites, float(J_hund), dtype=np.float64)
    else:
        j_bare_sites = np.asarray(J_hund, dtype=np.float64).reshape(n_sites)
    if not (np.all(np.isfinite(u_bare_sites)) and np.all(np.isfinite(j_bare_sites))):
        raise ValueError("U and J_hund must be finite.")
    if np.any(u_bare_sites < 0.0) or np.any(j_bare_sites < 0.0):
        raise ValueError("TPSC requires non-negative repulsive U >= 0 and J_hund >= 0.")
    for idx in range(n_sites):
        if len(site_orbs[idx]) > 1 and u_bare_sites[idx] < 2.0 * j_bare_sites[idx] - 1.0e-12:
            raise ValueError(f"Site {site_ids[idx]} has U' = U - 2*J_hund < 0.")

    j_ratio_sites = np.where(u_bare_sites > 0.0, j_bare_sites / np.maximum(u_bare_sites, 1.0e-300), 0.0)
    pairs = same_site_pairs(wtb.orbital_site_indices)

    _refuse_unsampled_kz(wtb.r_vectors, nk_t, "run_tpsc")
    has_rz = bool(np.any(wtb.r_vectors[:, 2] != 0))
    ev_w = np.linalg.eigvalsh(_bloch_on_mesh(wtb, nk_t, shift_fermi=True))
    nb = max(nf + 1, int(math.ceil(3.0 * float(np.max(ev_w) - np.min(ev_w)) / (2.0 * math.pi * kt))) + 8)
    if len(nk_t) == 2 and not has_rz:
        ns = normal_state(wtb, nk=(nk_t[0], nk_t[1]), kT=kt, density=dens_val)
        mu0 = float(ns.mu)
        dyn = matsubara_bare_susceptibility(ns, pairs, n_matsubara=nb, method="filon")
    else:
        mu0, dyn = _matsubara_bare_susceptibility_nd(
            wtb, nk_t, kT=kt, density=dens_val, pairs=pairs, n_matsubara=nb, filon_tol=1.0e-10
        )

    _check_tail_onset(dyn.x0, dyn.tail, kt)
    tail_prep = _build_resummed_tail_prep(
        dyn.x0, dyn.tail, dyn.chi_tau0, dyn.chi_tau_beta, n_matsubara=dyn.n_matsubara, kT=kt
    )
    n_orb = 2.0 * np.asarray(dyn.orbital_occupations_per_spin, dtype=np.float64)
    d_uncorr = 0.25 * n_orb * n_orb
    u_bare_orb = np.array([u_bare_sites[site_to_idx[int(s)]] for s in wtb.orbital_site_indices], dtype=np.float64)
    dens_idx = pairs.density_indices()

    kern_bare = _build_site_kanamori_kernel(wtb.orbital_site_indices, site_ids, u_bare_sites, j_ratio_sites, pairs)

    # Bare RPA Stoner factor
    r0 = tail_prep["r0"]
    n_sp = len(nk_t)
    p = pairs.size
    u_sb_b = kern_bare.u_spin.reshape((1,) * n_sp + (p, p))
    h_bare = r0 @ u_sb_b @ r0
    h_bare = 0.5 * (h_bare + np.conj(np.swapaxes(h_bare, -1, -2)))
    alpha_bare_rpa = float(np.max(np.linalg.eigvalsh(h_bare)))

    corr_sites = [idx for idx in range(n_sites) if u_bare_sites[idx] > 0.0]
    u_sp_sites = np.zeros(n_sites, dtype=np.float64)
    u_ch_sites = np.zeros(n_sites, dtype=np.float64)
    ordered_3d_sdw = False
    sdw_moment = 0.0

    if len(corr_sites) == 0:
        d_spin = d_uncorr.copy()
        d_charge = d_uncorr.copy()
        chi_s_stat = dyn.x0[0].copy()
        chi_c_stat = dyn.x0[0].copy()
        alpha_s_tpsc = 0.0
        alpha_c_tpsc = 0.0
        converged = True
    else:
        reg_3d = periodic_dim == 3 and has_rz

        def _eval_spin_residual_vec(u_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            k_sp = _build_site_kanamori_kernel(wtb.orbital_site_indices, site_ids, u_vec, j_ratio_sites, pairs)
            loc_sp, chi_st, a_s = _resummed_equal_time_local_generic(
                dyn.x0,
                dyn.chi_tau0,
                tail_prep,
                k_sp.u_spin,
                n_matsubara=dyn.n_matsubara,
                kT=kt,
                sign=1.0,
                diag_indices=dens_idx,
                regularize_3d_peak=reg_3d,
            )
            d_sp = 0.5 * n_orb - loc_sp
            u_sp_orb = np.array([u_vec[site_to_idx[int(s)]] for s in wtb.orbital_site_indices], dtype=np.float64)
            d_ans = _ansatz_double_occupancy_general(u_sp_orb, u_bare_orb, n_orb, d_uncorr)
            return d_sp - d_ans, d_sp, chi_st, a_s

        def _eval_charge_residual_vec(u_vec: np.ndarray, d_target_orb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            k_ch = _build_site_kanamori_kernel(wtb.orbital_site_indices, site_ids, u_vec, j_ratio_sites, pairs)
            loc_ch, chi_st, a_c = _resummed_equal_time_local_generic(
                dyn.x0,
                dyn.chi_tau0,
                tail_prep,
                k_ch.u_charge,
                n_matsubara=dyn.n_matsubara,
                kT=kt,
                sign=-1.0,
                diag_indices=dens_idx,
                regularize_3d_peak=False,
            )
            d_ch = 0.5 * (2.0 * loc_ch + n_orb * n_orb - n_orb)
            return d_ch - d_target_orb, d_ch, chi_st, a_c

        # Stoner instability boundary u_crit along uniform direction
        u_unit = np.zeros(n_sites, dtype=np.float64)
        for idx in corr_sites:
            u_unit[idx] = 1.0
        k_unit = _build_site_kanamori_kernel(wtb.orbital_site_indices, site_ids, u_unit, j_ratio_sites, pairs)
        h_unit = r0 @ k_unit.u_spin.reshape((1,) * n_sp + (p, p)) @ r0
        h_unit = 0.5 * (h_unit + np.conj(np.swapaxes(h_unit, -1, -2)))
        lam_unit = float(np.max(np.linalg.eigvalsh(h_unit)))
        u_crit = 1.0 / max(lam_unit, 1.0e-300)

        corr_orbs = [a for idx in corr_sites for a in site_orbs[idx]]

        def _f_sp_1d(u_val: float) -> float:
            uv = np.zeros(n_sites, dtype=np.float64)
            for idx in corr_sites:
                uv[idx] = u_val
            res_o, _, _, _ = _eval_spin_residual_vec(uv)
            return float(np.mean(res_o[corr_orbs]))

        # Check 3D critical boundary at U_sp == u_crit (alpha_S == 1)
        f_crit = _f_sp_1d(u_crit) if reg_3d else -float("inf")
        if reg_3d and math.isfinite(f_crit) and f_crit >= 0.0:
            # 3D SDW ordered phase (T <= T_SDW^TPSC): Bragg condensate absorbs remaining local moment
            ordered_3d_sdw = True
            for idx in corr_sites:
                u_sp_sites[idx] = u_crit
            if compute_self_energy:
                raise FluctuationPairingRefusal(
                    f"kT={kt:g} lies below the 3D ordering temperature of TPSC. The one-loop self-energy (and U_ch, D, the "
                    "ordered moment) of the paramagnetic theory are not defined there; use compute_self_energy=False to get the phase flag.",
                    {"reason": "below_3d_ordering_temperature"},
                )
            _, _, chi_s_stat, _ = _eval_spin_residual_vec(u_sp_sites)
            alpha_s_tpsc = 1.0
            d_spin = np.full(m, float("nan"))
            sdw_moment = float("nan")
            res_sp_f = np.zeros_like(d_spin)
        else:
            lo_s = 0.0
            f_lo = _f_sp_1d(lo_s)
            hi_s = min(0.5 * u_crit, float(u_bare_sites[corr_sites[0]]))
            f_hi = _f_sp_1d(hi_s)
            step_k = 1
            while (not math.isfinite(f_hi) or f_hi > 0.0) and step_k < 52:
                if math.isfinite(f_hi) and f_hi > 0.0:
                    lo_s, f_lo = hi_s, f_hi
                    hi_s = u_crit * (1.0 - 0.5 ** (step_k + 1))
                else:
                    hi_s = 0.5 * (lo_s + hi_s)
                f_hi = _f_sp_1d(hi_s)
                step_k += 1

            u_sp_sol = 0.5 * (lo_s + hi_s)
            for it in range(90):
                if it % 3 != 2 and math.isfinite(f_hi) and math.isfinite(f_lo) and abs(f_hi - f_lo) > 1.0e-30:
                    cand = hi_s - f_hi * (hi_s - lo_s) / (f_hi - f_lo)
                    mid = cand if (lo_s < cand < hi_s) else 0.5 * (lo_s + hi_s)
                else:
                    mid = 0.5 * (lo_s + hi_s)
                fm = _f_sp_1d(mid)
                u_sp_sol = mid
                if math.isfinite(fm) and abs(fm) <= tol:
                    break
                if (hi_s - lo_s) <= 1.0e-14 * max(1.0, abs(mid)):
                    break
                if math.isfinite(fm) and fm > 0.0:
                    lo_s, f_lo = mid, fm
                else:
                    hi_s, f_hi = mid, fm

            for idx in corr_sites:
                u_sp_sites[idx] = u_sp_sol

            if len(corr_sites) > 1:
                for _ in range(40):
                    res_o, _, _, _ = _eval_spin_residual_vec(u_sp_sites)
                    site_res = np.array([float(np.mean(res_o[site_orbs[idx]])) for idx in corr_sites], dtype=np.float64)
                    if float(np.max(np.abs(site_res))) <= tol:
                        break
                    du_step = np.zeros(len(corr_sites), dtype=np.float64)
                    for k_i, sid_i in enumerate(corr_sites):
                        eps_u = max(1.0e-6, 1.0e-5 * u_sp_sites[sid_i])
                        u_pert = u_sp_sites.copy()
                        u_pert[sid_i] += eps_u
                        res_p, _, _, _ = _eval_spin_residual_vec(u_pert)
                        dr = (float(np.mean(res_p[site_orbs[sid_i]])) - site_res[k_i]) / eps_u
                        if abs(dr) > 1.0e-12:
                            du_step[k_i] = -site_res[k_i] / dr
                    damp = 1.0
                    for _ls in range(12):
                        u_try = u_sp_sites.copy()
                        for k_i, sid_i in enumerate(corr_sites):
                            u_try[sid_i] = max(1.0e-12, u_try[sid_i] + damp * du_step[k_i])
                        k_try = _build_site_kanamori_kernel(wtb.orbital_site_indices, site_ids, u_try, j_ratio_sites, pairs)
                        h_try = r0 @ k_try.u_spin.reshape((1,) * n_sp + (p, p)) @ r0
                        a_try = float(np.max(np.linalg.eigvalsh(0.5 * (h_try + np.conj(np.swapaxes(h_try, -1, -2))))))
                        if a_try < 1.0 - 1.0e-11:
                            u_sp_sites = u_try
                            break
                        damp *= 0.5

            res_sp_f, d_spin, chi_s_stat, alpha_s_tpsc = _eval_spin_residual_vec(u_sp_sites)

        # Solve charge channel U_ch so D^charge(U_ch) == d_spin (paramagnetic phase only)
        def _f_ch_1d(u_val: float) -> Tuple[float, float]:
            uv = np.zeros(n_sites, dtype=np.float64)
            for idx in corr_sites:
                uv[idx] = u_val
            res_o, _, _, a_c = _eval_charge_residual_vec(uv, d_spin)
            return float(np.mean(res_o[corr_orbs])), a_c

        u_ch_sol = float("nan")
        if not ordered_3d_sdw:
            u_ch_sol = _solve_charge_vertex(_f_ch_1d, float(u_bare_sites[corr_sites[0]]), tol)

        for idx in corr_sites:
            u_ch_sites[idx] = u_ch_sol

        if len(corr_sites) > 1 and not ordered_3d_sdw:
            # Coupled Newton steps with the full Jacobian: the sites exchange charge, so one-site updates can cycle.
            def _site_res(uv: np.ndarray) -> np.ndarray:
                res_s = _eval_charge_residual_vec(uv, d_spin)[0]
                return np.array([float(np.mean(res_s[site_orbs[idx]])) for idx in corr_sites], dtype=np.float64)

            r_now = _site_res(u_ch_sites)
            for _ in range(60):
                if float(np.max(np.abs(r_now))) <= tol:
                    break
                jac = np.empty((len(corr_sites), len(corr_sites)))
                for k_i, sid_i in enumerate(corr_sites):
                    eps_u = max(1.0e-6, 1.0e-5 * max(1.0, u_ch_sites[sid_i]))
                    u_pert = u_ch_sites.copy()
                    u_pert[sid_i] += eps_u
                    jac[:, k_i] = (_site_res(u_pert) - r_now) / eps_u
                step = np.zeros(n_sites)
                step[corr_sites] = np.linalg.lstsq(jac, -r_now, rcond=None)[0]
                for power in range(20):
                    u_try = u_ch_sites + step * 2.0 ** (-power)
                    if np.any(u_try < 0.0):
                        continue
                    r_try = _site_res(u_try)
                    if float(np.linalg.norm(r_try)) < float(np.linalg.norm(r_now)):
                        u_ch_sites, r_now = u_try, r_try
                        break
                else:
                    break

        if ordered_3d_sdw:
            d_charge, chi_c_stat, alpha_c_tpsc = d_spin, np.full_like(chi_s_stat, np.nan), float("nan")
            u_ch_sites = np.where(u_bare_sites > 0.0, np.nan, 0.0)
        else:
            _, d_charge, chi_c_stat, alpha_c_tpsc = _eval_charge_residual_vec(u_ch_sites, d_spin)
        converged = bool(
            not ordered_3d_sdw
            and alpha_s_tpsc < 1.0
            and float(np.max(np.abs(d_spin[corr_orbs] - d_charge[corr_orbs]))) <= 1.0e-8
            and float(np.max(np.abs(res_sp_f[corr_orbs]))) <= 1.0e-8
        )

    kern_spin = _build_site_kanamori_kernel(wtb.orbital_site_indices, site_ids, u_sp_sites, j_ratio_sites, pairs)
    kern_charge = _build_site_kanamori_kernel(
        wtb.orbital_site_indices, site_ids, np.where(np.isfinite(u_ch_sites), u_ch_sites, 0.0), j_ratio_sites, pairs
    )

    pauli_res = float(np.max(np.abs(d_spin - d_charge)))
    u_sp_orb_f = np.array([u_sp_sites[site_to_idx[int(s)]] for s in wtb.orbital_site_indices], dtype=np.float64)
    ans_res = float(np.max(np.abs(d_spin - _ansatz_double_occupancy_general(u_sp_orb_f, u_bare_orb, n_orb, d_uncorr))))
    q_lead, xi_sp = _extract_spin_correlation_length(chi_s_stat, dens_idx)
    if not ordered_3d_sdw and math.isfinite(xi_sp) and xi_sp > float(min(nk_t)):
        warnings.warn(
            f"Estimated spin correlation length xi = {xi_sp:.2f} cells exceeds mesh size min(nk) = {min(nk_t)}; "
            "finite-size effects are strong (increase nk).",
            RuntimeWarning,
            stacklevel=2,
        )
    e_pot_ansatz = float(np.sum(u_bare_orb * (d_spin - d_uncorr)))

    # Optional one-loop TPSC self-energy Sigma^(1)(k, i w_n) & Galitskii-Migdal consistency check
    sigma_tpsc: np.ndarray | None = None
    g0_w: np.ndarray | None = None
    g_dressed: np.ndarray | None = None
    z_band: np.ndarray | None = None
    e_pot_gm: float | None = None
    gm_err: float | None = None
    mu_dressed = float(mu0)
    flex_state: FlexState | None = None
    x0_grid: np.ndarray | None = None
    x0_jump: np.ndarray | None = None

    if compute_self_energy:
        h_k = _bloch_on_mesh(wtb, nk_t, shift_fermi=True)
        flex_state = FlexState(
            h_k=h_k,
            nk=nk_t,
            grid=_Grid(kT=kt, n_freq=nf),
            pairs=pairs,
            density=dens_val,
            orbital_labels=[str(s) for s in wtb.orbital_labels],
        )
        mu0_g, g0_w = _solve_mu(flex_state, None, float(mu0))
        g0_tau = _g_tau(flex_state, g0_w, mu0_g)
        _, x0_grid = dressed_bubble(flex_state, g0_tau)
        # Same bare bubble as in the sum rules: the FLEX-grid bubble differs from it by O(n_freq^-2), which
        # 1 / (1 - alpha) magnifies near the instability.
        x0_grid = np.array(x0_grid, dtype=np.complex128, copy=True)
        n_tau_g = int(x0_grid.shape[0])
        for j_b in range(0, n_tau_g // 2 + 1):
            x0_grid[j_b] = dyn.x0[j_b]
            if 0 < j_b < n_tau_g - j_b:
                x0_grid[n_tau_g - j_b] = np.conj(np.swapaxes(dyn.x0[j_b], -1, -2))
        x0_jump = _bubble_jump(flex_state, g0_tau)

        eye_p = np.eye(p, dtype=np.complex128)
        b_dyn = (1,) * (1 + n_sp) + (p, p)
        u_sb = kern_bare.u_spin
        u_cb = kern_bare.u_charge
        u_sp = kern_spin.u_spin
        u_ch = kern_charge.u_charge
        u_sb_d = u_sb.reshape(b_dyn)
        u_cb_d = u_cb.reshape(b_dyn)
        u_sp_d = u_sp.reshape(b_dyn)
        u_ch_d = u_ch.reshape(b_dyn)

        chi_s_g = np.empty_like(x0_grid)
        chi_c_g = np.empty_like(x0_grid)
        chi_s_g[0], chi_c_g[0] = chi_s_stat, chi_c_stat
        chi_s_g[1:] = np.linalg.solve(eye_p - x0_grid[1:] @ u_sp_d, x0_grid[1:])
        chi_c_g[1:] = np.linalg.solve(eye_p + x0_grid[1:] @ u_ch_d, x0_grid[1:])
        v_tpsc = (
            0.375 * (u_sb_d @ chi_s_g @ u_sp_d + u_sp_d @ chi_s_g @ u_sb_d)
            + 0.125 * (u_cb_d @ chi_c_g @ u_ch_d + u_ch_d @ chi_c_g @ u_cb_d)
        )
        v_jump = (
            0.375 * (u_sb @ x0_jump @ u_sp + u_sp @ x0_jump @ u_sb)
            + 0.125 * (u_cb @ x0_jump @ u_ch + u_ch @ x0_jump @ u_cb)
        )
        v_tau = _boson_to_tau(v_tpsc, flex_state.grid, v_jump)
        sp_axes = tuple(range(1, 1 + n_sp))
        v_r = np.fft.ifftn(v_tau, axes=sp_axes)
        g0_r = np.fft.ifftn(g0_tau, axes=sp_axes)
        sig_r = np.zeros(g0_r.shape[:-2] + (m, m), dtype=np.complex128)
        first, second = np.asarray(pairs.first), np.asarray(pairs.second)
        for ip in range(p):
            c_i, a_i = int(first[ip]), int(second[ip])
            for iq in range(p):
                d_i, b_i = int(first[iq]), int(second[iq])
                sig_r[..., a_i, b_i] += v_r[..., ip, iq] * g0_r[..., c_i, d_i]
        sig_k_tau = np.fft.fftn(sig_r, axes=sp_axes)
        sigma_tpsc = _tau_to_fermion(sig_k_tau, flex_state.grid)

        mu_dressed, g_dressed = _solve_mu(flex_state, sigma_tpsc, mu0_g)
        _ev, vec_h = np.linalg.eigh(h_k)
        sig_w0_band = np.sum(np.conj(vec_h) * (sigma_tpsc[nf] @ vec_h), axis=-2)
        w0 = float(flex_state.grid.omegas[nf])
        z_inv = 1.0 - np.imag(sig_w0_band) / w0
        z_band = 1.0 / np.maximum(z_inv, 1.0e-12)

        c1_sig = -(sig_k_tau[0] + sig_k_tau[-1])
        tr_c1 = float(np.real(np.mean(np.trace(c1_sig, axis1=-2, axis2=-1))))
        n_arr = np.arange(nf, dtype=np.float64)
        rem_f = (math.pi ** 2) / 8.0 - float(np.sum(1.0 / ((2.0 * n_arr + 1.0) ** 2)))
        tail_gm = -2.0 * kt * (rem_f / ((math.pi * kt) ** 2)) * tr_c1
        tr_mat = np.sum(sigma_tpsc * np.swapaxes(g0_w, -1, -2), axis=(-2, -1))
        tr_part = float(np.real(kt * np.mean(np.sum(tr_mat, axis=0))))
        e_pot_gm = tr_part + tail_gm
        if any(len(o) > 1 for o in site_orbs):
            gm_err = None  # U' and J contribute to Tr[Sigma G]; sum_a U (D_a - n_a^2/4) is not the potential energy
        elif abs(e_pot_ansatz) > 1.0e-12:
            gm_err = abs(e_pot_gm - e_pot_ansatz) / abs(e_pot_ansatz)
        else:
            gm_err = abs(e_pot_gm - e_pot_ansatz)
        if gm_err is not None and gm_err > 0.05:
            warnings.warn(
                f"Tr[Sigma G] and the potential energy differ by {gm_err:.1%}: the self-energy is not converged. Increase n_freq.",
                RuntimeWarning, stacklevel=2,
            )

    return TPSCResult(
        wtb=wtb,
        nk=nk_t,
        kT=kt,
        n_freq=nf,
        mu0=float(mu0),
        mu_dressed=float(mu_dressed),
        density=dens_val,
        orbital_densities=n_orb,
        site_ids=site_ids,
        u_bare_sites=u_bare_sites,
        j_hund_bare_sites=j_bare_sites,
        u_spin_sites=u_sp_sites,
        u_charge_sites=u_ch_sites,
        double_occupancy_orbitals=d_spin,
        double_occupancy_uncorrelated_orbitals=d_uncorr,
        double_occupancy_spin_check=d_spin,
        double_occupancy_charge_check=d_charge,
        pauli_sum_rule_residual=pauli_res,
        ansatz_residual=ans_res,
        alpha_spin_tpsc=alpha_s_tpsc,
        alpha_charge_tpsc=alpha_c_tpsc,
        alpha_spin_bare_rpa=alpha_bare_rpa,
        leading_q_spin_frac=q_lead,
        spin_correlation_length_cells=xi_sp,
        chi_spin_static=chi_s_stat,
        chi_charge_static=chi_c_stat,
        pairs=pairs,
        sigma_tpsc=sigma_tpsc,
        green_bare=g0_w,
        green_dressed=g_dressed,
        quasiparticle_z_band=z_band,
        galitskii_migdal_potential_energy=e_pot_gm,
        ansatz_potential_energy=e_pot_ansatz,
        galitskii_migdal_consistency_error=gm_err,
        converged=converged,
        periodic_dim=periodic_dim,
        ordered_3d_sdw=ordered_3d_sdw,
        sdw_order_parameter_moment=sdw_moment,
        _flex_state=flex_state,
        _x0_grid=x0_grid,
        _x0_jump=x0_jump,
        _kernel_bare=kern_bare,
        _kernel_spin=kern_spin,
        _kernel_charge=kern_charge,
    )


def tpsc_to_flex_result(tpsc: TPSCResult) -> FlexResult:
    """
    Wraps a `TPSCResult` (computed with `compute_self_energy=True`) as a `FlexResult`, enabling
    real-frequency ARPES / pseudogap DOS continuation via `flex_real_frequency_arpes`.
    """
    if tpsc.sigma_tpsc is None or tpsc.green_dressed is None or tpsc._flex_state is None or tpsc._x0_grid is None:
        raise ValueError("tpsc_to_flex_result requires a TPSCResult computed with compute_self_energy=True.")
    assert tpsc._kernel_spin is not None
    return FlexResult(
        state=tpsc._flex_state,
        kernel=tpsc._kernel_spin,
        mu=float(tpsc.mu_dressed),
        mu_noninteracting=float(tpsc.mu0),
        sigma=tpsc.sigma_tpsc,
        green=tpsc.green_dressed,
        x0=tpsc._x0_grid,
        alpha_spin=float(tpsc.alpha_spin_tpsc),
        alpha_charge=float(tpsc.alpha_charge_tpsc),
        alpha_spin_bare=float(tpsc.alpha_spin_bare_rpa),
        orbital_occupations_per_spin=0.5 * tpsc.orbital_densities,
        converged=bool(tpsc.converged),
        iterations=1,
        history=[],
        x0_jump=tpsc._x0_jump,
        backend_used="python",
    )


@dataclass(frozen=True)
class TPSCPairingResult:
    channel: Literal["singlet", "triplet"]
    greens_mode: Literal["dressed", "bare"]
    vertex_mode: Literal["dynamic", "static"]
    eigenvalues: np.ndarray  # real parts descending, shape (n_eig,)
    max_imag_eigenvalue: float
    d_inf: np.ndarray  # (n_eig, *nk, M, M)
    d_dyn: np.ndarray | None  # (n_eig, 2*n_freq, *nk, M, M) or None if static
    static_fs_irrep: str | None


def solve_tpsc_pairing_gap(
    tpsc: TPSCResult,
    *,
    channel: Literal["singlet", "triplet"] = "singlet",
    greens_mode: Literal["dressed", "bare"] = "dressed",
    vertex_mode: Literal["dynamic", "static"] = "dynamic",
    n_eig: int = 4,
    max_iter: int = 40,
    tol: float = 1.0e-8,
    seed: int = 42,
) -> TPSCPairingResult:
    """
    Solves the full Matsubara + full-BZ linearized gap equation (in 2D or 3D) with the asymmetric
    TPSC pairing vertex `M_tpsc(q, i W_m) = U_bare + c_s/2 (U^s chi_sp U_sp + h.c.) + c_c/2 (U^c chi_ch U_ch + h.c.)`.
    """
    if not tpsc.converged:
        raise FluctuationPairingRefusal("TPSC sum rules have not converged.")
    if int(n_eig) < 1:
        raise ValueError("n_eig must be positive.")
    ch = str(channel).strip().lower()
    if ch not in ("singlet", "triplet"):
        raise ValueError("channel must be 'singlet' or 'triplet'.")
    gm = str(greens_mode).strip().lower()
    if gm not in ("dressed", "bare"):
        raise ValueError("greens_mode must be 'dressed' or 'bare'.")
    vm = str(vertex_mode).strip().lower()
    if vm not in ("dynamic", "static"):
        raise ValueError("vertex_mode must be 'dynamic' or 'static'.")
    if tpsc._flex_state is None or tpsc._x0_grid is None or tpsc.green_bare is None:
        raise ValueError("solve_tpsc_pairing_gap requires a TPSCResult computed with compute_self_energy=True.")

    st = tpsc._flex_state
    green = tpsc.green_dressed if (gm == "dressed" and tpsc.green_dressed is not None) else tpsc.green_bare
    assert green is not None and tpsc._kernel_bare is not None and tpsc._kernel_spin is not None and tpsc._kernel_charge is not None

    nk_t = tuple(int(v) for v in st.nk)
    n_sp = len(nk_t)
    sp_axes_0 = tuple(range(n_sp))
    sp_axes_1 = tuple(range(1, 1 + n_sp))
    m = st.num_orb
    pb = st.pairs
    p = pb.size
    sign = 1.0 if ch == "singlet" else -1.0
    c_spin, c_charge = (1.5, -0.5) if ch == "singlet" else (-0.5, -0.5)

    eye_p = np.eye(p, dtype=np.complex128)
    b_dyn = (1,) * (1 + n_sp) + (p, p)
    u_sb = tpsc._kernel_bare.u_spin
    u_cb = tpsc._kernel_bare.u_charge
    u_sp = tpsc._kernel_spin.u_spin
    u_ch = tpsc._kernel_charge.u_charge
    u_sb_d = u_sb.reshape(b_dyn)
    u_cb_d = u_cb.reshape(b_dyn)
    u_sp_d = u_sp.reshape(b_dyn)
    u_ch_d = u_ch.reshape(b_dyn)
    x0 = tpsc._x0_grid[:1] if vm == "static" else tpsc._x0_grid

    chi_s = np.empty_like(x0)
    chi_c = np.empty_like(x0)
    chi_s[0], chi_c[0] = tpsc.chi_spin_static, tpsc.chi_charge_static
    if x0.shape[0] > 1:
        chi_s[1:] = np.linalg.solve(eye_p - x0[1:] @ u_sp_d, x0[1:])
        chi_c[1:] = np.linalg.solve(eye_p + x0[1:] @ u_ch_d, x0[1:])
    dyn_v = (
        0.5 * c_spin * (u_sb_d @ chi_s @ u_sp_d + u_sp_d @ chi_s @ u_sb_d)
        + 0.5 * c_charge * (u_cb_d @ chi_c @ u_ch_d + u_ch_d @ chi_c @ u_cb_d)
    )

    m_inf = np.broadcast_to(tpsc._kernel_bare.u_bare.reshape((1,) * n_sp + (p, p)), nk_t + (p, p)).astype(np.complex128).copy()
    dyn_r: np.ndarray | None = None
    if vm == "static":
        m_inf = m_inf + dyn_v[0]
    else:
        jump = tpsc._x0_jump if tpsc._x0_jump is not None else np.zeros(nk_t + (p, p), dtype=np.complex128)
        dyn_jump = (
            0.5 * c_spin * (u_sb @ jump @ u_sp + u_sp @ jump @ u_sb)
            + 0.5 * c_charge * (u_cb @ jump @ u_ch + u_ch @ jump @ u_cb)
        )
        dyn_r = np.fft.ifftn(_boson_to_tau(dyn_v, st.grid, dyn_jump), axes=sp_axes_1)
    inf_r = np.fft.ifftn(m_inf, axes=sp_axes_0)
    g_rev_t = np.swapaxes(_minus_spatial(green[::-1], nk_t, 1), -1, -2)

    pair_terms = [
        (int(pb.second[i]), int(pb.first[j]), i, j, int(pb.first[i]), int(pb.second[j]))
        for i in range(p)
        for j in range(p)
    ]
    pair_terms = [
        t
        for t in pair_terms
        if float(np.max(np.abs(inf_r[..., t[2], t[3]]))) > 0.0
        or (dyn_r is not None and float(np.max(np.abs(dyn_r[..., t[2], t[3]]))) > 0.0)
    ]

    if not pair_terms:
        raise FluctuationPairingRefusal("The TPSC pairing kernel vanishes. No gap mode is selected.")
    shape_inf = nk_t + (m, m)
    size_inf = int(np.prod(nk_t)) * m * m
    shape_dyn = green.shape

    def _pauli_proj(d_inf: np.ndarray, d_dyn: np.ndarray | None) -> Tuple[np.ndarray, np.ndarray | None]:
        a = 0.5 * (d_inf + sign * np.swapaxes(_minus_spatial(d_inf, nk_t, 0), -1, -2))
        if d_dyn is None:
            return a, None
        b = 0.5 * (d_dyn + sign * np.swapaxes(_minus_spatial(d_dyn[::-1], nk_t, 1), -1, -2))
        return a, b

    def _unpack(vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray | None]:
        di = vec[:size_inf].reshape(shape_inf)
        dd = None if dyn_r is None else vec[size_inf:].reshape(shape_dyn)
        return di, dd

    def _pack(di: np.ndarray, dd: np.ndarray | None) -> np.ndarray:
        if dd is None:
            return di.reshape(-1)
        return np.concatenate([di.reshape(-1), dd.reshape(-1)])

    def _matvec(vec: np.ndarray) -> np.ndarray:
        di, dd = _pauli_proj(*_unpack(vec))
        delta = di[None] if dd is None else (dd + di[None])
        f_w = green @ delta @ g_rev_t
        f_r = np.fft.ifftn(_fermion_to_tau(f_w, st.grid, 0.0, -di), axes=sp_axes_1)
        new_inf = np.zeros(shape_inf, dtype=np.complex128)
        new_dyn = None if dyn_r is None else np.zeros(f_r.shape, dtype=np.complex128)
        for a, b, i_p, j_p, c, d in pair_terms:
            new_inf[..., a, b] -= inf_r[..., i_p, j_p] * f_r[0, ..., c, d]
            if new_dyn is not None and dyn_r is not None:
                new_dyn[..., a, b] -= dyn_r[..., i_p, j_p] * f_r[..., c, d]
        out_inf = np.fft.fftn(new_inf, axes=sp_axes_0)
        out_dyn = None if new_dyn is None else _tau_to_fermion(np.fft.fftn(new_dyn, axes=sp_axes_1), st.grid)
        out_inf, out_dyn = _pauli_proj(out_inf, out_dyn)
        return _pack(out_inf, out_dyn)

    rng = np.random.default_rng(int(seed))
    s_inf = rng.normal(size=shape_inf) + 1.0j * rng.normal(size=shape_inf)
    s_dyn = None if dyn_r is None else (rng.normal(size=shape_dyn) + 1.0j * rng.normal(size=shape_dyn))
    start = _pack(*_pauli_proj(s_inf, s_dyn))
    k_want = min(int(n_eig), int(start.size))
    k_max = min(int(start.size), max(int(max_iter), 4 * k_want + 10))
    if vm == "static" and size_inf <= 256:
        # An odd/even exchange basis removes the forbidden nullspace. A single
        # Arnoldi start can resolve only one vector in an exact degenerate pair.
        idx = np.arange(size_inf)
        swap = np.swapaxes(_minus_spatial(idx.reshape(shape_inf), nk_t, 0), -1, -2).reshape(-1)
        keep = idx[idx <= swap] if sign > 0 else idx[idx < swap]
        if not keep.size:
            raise FluctuationPairingRefusal("The requested Pauli sector has zero dimension.")
        basis = np.zeros((size_inf, keep.size), dtype=np.complex128)
        cols = np.arange(keep.size)
        basis[keep, cols] = 1.
        basis[swap[keep], cols] += sign
        basis /= np.linalg.norm(basis, axis=0, keepdims=True)
        images = np.stack([_matvec(vec) for vec in basis.T], axis=1)
        vals_c, reduced = np.linalg.eig(basis.conj().T @ images)
        vecs_c = (basis @ reduced).T
    else:
        # One start vector resolves one vector per degenerate eigenspace; point-group irreps have dimension <= 3.
        got_v: List[complex] = []
        got_x: List[np.ndarray] = []
        for i_start in range(2 if n_sp == 2 else 3):
            if i_start > 0:
                s_inf = rng.normal(size=shape_inf) + 1.0j * rng.normal(size=shape_inf)
                s_dyn = None if dyn_r is None else (rng.normal(size=shape_dyn) + 1.0j * rng.normal(size=shape_dyn))
                start = _pack(*_pauli_proj(s_inf, s_dyn))
            v_i, x_i, residuals, _ = _arnoldi_largest(_matvec, start, k_want, max_iter=k_max, tol=float(tol))
            if not np.all(np.isfinite(residuals)) or np.any(residuals > float(tol)):
                warnings.warn("Arnoldi residuals exceed tol. Increase max_iter.", RuntimeWarning, stacklevel=2)
            for val, x in zip(v_i, x_i):
                x = x / max(float(np.linalg.norm(x)), 1.0e-300)
                same = [y for w, y in zip(got_v, got_x) if abs(w - val) <= 1.0e-6 * max(abs(val), 1.0e-300)]
                if same:
                    basis_y = np.linalg.qr(np.array(same).T)[0]
                    if float(np.linalg.norm(x - basis_y @ (basis_y.conj().T @ x))) < 1.0e-3:
                        continue
                got_v.append(complex(val))
                got_x.append(x)
        vals_c, vecs_c = np.array(got_v), np.array(got_x)
    order = np.argsort(np.real(vals_c))[::-1][:k_want]
    vals_c = vals_c[order]
    vecs_c = vecs_c[order]
    k_want = int(vals_c.size)
    if k_want == 0:
        raise FluctuationPairingRefusal("No resolvable TPSC pairing modes.")
    max_imag = float(np.max(np.abs(np.imag(vals_c)))) if vals_c.size > 0 else 0.0

    d_inf_out = np.zeros((k_want,) + shape_inf, dtype=np.complex128)
    d_dyn_out = None if dyn_r is None else np.zeros((k_want,) + shape_dyn, dtype=np.complex128)
    for ie in range(k_want):
        di, dd = _pauli_proj(*_unpack(vecs_c[ie]))
        d_inf_out[ie] = di
        if d_dyn_out is not None and dd is not None:
            d_dyn_out[ie] = dd

    # Optional 2D point-group symmetry classification on the Fermi surface
    irrep_label: str | None = None
    if len(nk_t) == 2 and not bool(np.any(tpsc.wtb.r_vectors[:, 2] != 0)):
        try:
            ns_fs = normal_state(tpsc.wtb, nk=(nk_t[0], nk_t[1]), kT=tpsc.kT, density=tpsc.density)
            fs = fermi_surface(ns_fs, nk_fs=max(16, nk_t[0]))
            if fs.size > 0:
                g_lead = d_inf_out[0] if d_dyn_out is None else (d_inf_out[0] + d_dyn_out[0, st.grid.n_freq])
                g_fs_mat = _bilinear(g_lead, fs.k)
                g_fs_band = np.einsum("ia,iab,ib->i", np.conj(fs.evec), g_fs_mat, np.conj(fs.evec[fs.partner]))
                nrm_fs = float(np.sqrt(np.sum(fs.weight * np.abs(g_fs_band) ** 2)))
                if nrm_fs > 1.0e-12:
                    from .fluctuation_pairing import GapSolution

                    sol_fs = GapSolution(
                        channel=ch,
                        eigenvalues=np.array([float(np.real(vals_c[0]))]),
                        gaps=(g_fs_band / nrm_fs)[:, None],
                        residuals=np.array([0.0]),
                        parity_errors=np.array([0.0]),
                    )
                    cls_rep = classify_pairing_symmetry(ns_fs, fs, sol_fs)
                    if isinstance(cls_rep, list) and cls_rep:
                        irrep_label = str(cls_rep[0].get("irrep", ""))
                    elif isinstance(cls_rep, dict) and cls_rep.get("levels"):
                        irrep_label = str(cls_rep["levels"][0].get("irrep", ""))
        except (FluctuationPairingRefusal, ValueError) as exc:
            warnings.warn(f"Fermi-surface irrep classification skipped: {exc}", RuntimeWarning, stacklevel=2)
            irrep_label = None

    return TPSCPairingResult(
        channel=ch,  # type: ignore[arg-type]
        greens_mode=gm,  # type: ignore[arg-type]
        vertex_mode=vm,  # type: ignore[arg-type]
        eigenvalues=np.asarray(np.real(vals_c), dtype=np.float64),
        max_imag_eigenvalue=max_imag,
        d_inf=d_inf_out,
        d_dyn=d_dyn_out,
        static_fs_irrep=irrep_label,
    )


def scan_tpsc_temperature(
    wtb: WannierTightBinding,
    *,
    U: float | Sequence[float],
    J_hund: float | Sequence[float] = 0.0,
    temperatures_kT: Sequence[float],
    density: float,
    nk: int | Sequence[int] = 16,
    n_freq: int = 96,
    channel: Literal["singlet", "triplet"] = "singlet",
    greens_mode: Literal["dressed", "bare"] = "dressed",
    solve_pairing: bool = True,
) -> Dict[str, Any]:
    """
    Sweeps `temperatures_kT` with TPSC (in 2D or 3D), tracking `U_sp(T)`, `U_ch(T)`, `D^*(T)`,
    `alpha_S(T)`, `ordered_3d_sdw(T)`, spin correlation length `xi_sp(T)`, and optional leading
    pairing eigenvalue `lambda(T)`.
    """
    t_arr = np.asarray(temperatures_kT, dtype=np.float64).reshape(-1)
    if t_arr.size == 0 or np.any(t_arr <= 0.0) or not np.all(np.isfinite(t_arr)):
        raise ValueError("temperatures_kT must be non-empty positive finite floats.")

    results: List[TPSCResult] = []
    u_sp_list: List[np.ndarray] = []
    u_ch_list: List[np.ndarray] = []
    d_list: List[np.ndarray] = []
    alpha_tpsc = np.zeros(t_arr.size, dtype=np.float64)
    alpha_rpa = np.zeros(t_arr.size, dtype=np.float64)
    xi_arr = np.zeros(t_arr.size, dtype=np.float64)
    ord_arr = np.zeros(t_arr.size, dtype=bool)
    lam_arr = np.full(t_arr.size, float("nan"), dtype=np.float64)
    irreps: List[str | None] = []

    for i, kt in enumerate(t_arr):
        res = run_tpsc(
            wtb,
            U=U,
            J_hund=J_hund,
            nk=nk,
            kT=float(kt),
            density=density,
            n_freq=n_freq,
            compute_self_energy=bool(solve_pairing),
        )
        results.append(res)
        u_sp_list.append(res.u_spin_sites)
        u_ch_list.append(res.u_charge_sites)
        d_list.append(res.double_occupancy_orbitals)
        alpha_tpsc[i] = res.alpha_spin_tpsc
        alpha_rpa[i] = res.alpha_spin_bare_rpa
        xi_arr[i] = res.spin_correlation_length_cells
        ord_arr[i] = bool(res.ordered_3d_sdw)
        if solve_pairing and res.converged and not np.any(res.u_bare_sites):
            lam_arr[i] = 0.
            irreps.append(None)
        elif solve_pairing and res.converged:
            gap = solve_tpsc_pairing_gap(res, channel=channel, greens_mode=greens_mode, n_eig=2)
            lam_arr[i] = float(gap.eigenvalues[0])
            irreps.append(gap.static_fs_irrep)
        else:
            irreps.append(None)

    return {
        "temperatures_kT": t_arr,
        "u_spin_sites": np.asarray(u_sp_list, dtype=np.float64),
        "u_charge_sites": np.asarray(u_ch_list, dtype=np.float64),
        "double_occupancy_orbitals": np.asarray(d_list, dtype=np.float64),
        "alpha_spin_tpsc": alpha_tpsc,
        "alpha_spin_bare_rpa": alpha_rpa,
        "spin_correlation_length_cells": xi_arr,
        "ordered_3d_sdw": ord_arr,
        "leading_pairing_eigenvalue": lam_arr,
        "leading_irrep": irreps,
        "results": results,
    }


# =============================================================================
# 3D Magnetic Ordering Temperature Solver (Dare, Vilk & Tremblay 1996)
# =============================================================================


@dataclass(frozen=True)
class TPSC3DOrderingResult:
    kT_sdw_tpsc: float
    kT_sdw_rpa: float
    suppression_ratio: float
    leading_q_spin_frac: Tuple[float, float, float]
    u_crit_at_transition: float
    double_occupancy_at_transition: np.ndarray
    bracket_converged: bool


def find_tpsc_3d_ordering_temperature(
    wtb: WannierTightBinding,
    *,
    U: float | Sequence[float],
    J_hund: float | Sequence[float] = 0.0,
    density: float = 1.0,
    nk: Sequence[int] = (8, 8, 8),
    kT_min: float = 0.02,
    kT_max: float = 4.0,
    n_freq: int = 48,
    tol_kT: float = 1.0e-3,
) -> TPSC3DOrderingResult:
    """
    Locates the 3D magnetic (SDW / Neel) ordering temperature `kT_sdw_tpsc` of TPSC and compares
    it with the bare RPA ordering temperature `kT_sdw_rpa`, demonstrating fluctuation suppression
    `0 < kT_sdw_tpsc < kT_sdw_rpa` and the dimensional crossover `kT_sdw_tpsc(t_z -> 0) -> 0`.

    Mesh-convergence note: near doped 3D magnetic phase boundaries (for example `n = 0.9`, where
    `8^3` can order near `kT ~ 0.125` while `12^3` remains paramagnetic) and at small `|t_z / t|`,
    verify convergence across at least two `nk` meshes and increase the in-plane mesh density.
    """
    nk_t = _normalize_nk_2d_or_3d(nk)
    if len(nk_t) != 3 or nk_t[2] < 2:
        raise ValueError(f"find_tpsc_3d_ordering_temperature requires a 3D mesh (n1, n2, n3) with n3 >= 2, got {nk!r}.")
    t_lo_init = float(kT_min)
    t_hi_init = float(kT_max)
    if not (math.isfinite(t_hi_init) and 0.0 < t_lo_init < t_hi_init):
        raise ValueError("Require 0 < kT_min < kT_max.")
    if not (math.isfinite(float(tol_kT)) and float(tol_kT) > 0.):
        raise ValueError("tol_kT must be finite and positive.")

    # 1. Locate bare RPA transition kT_sdw_rpa where alpha_spin_bare_rpa(kT) == 1.0
    def _eval_t(kt_v: float) -> TPSCResult:
        return run_tpsc(
            wtb,
            U=U,
            J_hund=J_hund,
            nk=nk_t,
            kT=float(kt_v),
            density=density,
            n_freq=n_freq,
            compute_self_energy=False,
        )

    res_lo = _eval_t(t_lo_init)
    t_hi_rpa = t_hi_init
    res_hi = _eval_t(t_hi_rpa)
    for _ in range(10):
        if res_hi.alpha_spin_bare_rpa < 1.0:
            break
        t_hi_rpa *= 2.0
        res_hi = _eval_t(t_hi_rpa)
    if not (res_hi.alpha_spin_bare_rpa < 1.0):
        raise ValueError("Could not bracket the RPA transition.")

    if res_lo.alpha_spin_bare_rpa < 1.0:
        q3 = (float(res_lo.leading_q_spin_frac[0]), float(res_lo.leading_q_spin_frac[1]), float(res_lo.leading_q_spin_frac[2]))
        return TPSC3DOrderingResult(
            kT_sdw_tpsc=0.0,
            kT_sdw_rpa=0.0,
            suppression_ratio=0.0,
            leading_q_spin_frac=q3,
            u_crit_at_transition=float(res_lo.u_spin_sites[0]),
            double_occupancy_at_transition=res_lo.double_occupancy_orbitals,
            bracket_converged=False,
        )

    lo_r, hi_r = t_lo_init, t_hi_rpa
    for _ in range(45):
        mid_r = 0.5 * (lo_r + hi_r)
        rm = _eval_t(mid_r)
        if rm.alpha_spin_bare_rpa >= 1.0:
            lo_r = mid_r
        else:
            hi_r = mid_r
        if hi_r - lo_r <= float(tol_kT) * mid_r:
            break
    kt_rpa = 0.5 * (lo_r + hi_r)
    rpa_ok = (hi_r - lo_r <= 1.01 * float(tol_kT) * kt_rpa)

    # 2. Highest TPSC ordering temperature: step down from the RPA value to the first ordered point, then bisect
    hi_t = kt_rpa
    lo_t = kt_rpa
    res_at: TPSCResult | None = None
    while lo_t > t_lo_init:
        lo_t = max(t_lo_init, 0.85 * lo_t)
        cand = _eval_t(lo_t)
        if cand.ordered_3d_sdw:
            res_at = cand
            break
        hi_t = lo_t
    if res_at is None:
        q3 = (float(res_lo.leading_q_spin_frac[0]), float(res_lo.leading_q_spin_frac[1]), float(res_lo.leading_q_spin_frac[2]))
        return TPSC3DOrderingResult(
            kT_sdw_tpsc=0.0,
            kT_sdw_rpa=kt_rpa,
            suppression_ratio=0.0,
            leading_q_spin_frac=q3,
            u_crit_at_transition=float(res_lo.u_spin_sites[0]),
            double_occupancy_at_transition=res_lo.double_occupancy_orbitals,
            bracket_converged=False,
        )

    for _ in range(45):
        mid_t = 0.5 * (lo_t + hi_t)
        rm = _eval_t(mid_t)
        if rm.ordered_3d_sdw:
            lo_t = mid_t
            res_at = rm
        else:
            hi_t = mid_t
        if hi_t - lo_t <= float(tol_kT) * mid_t:
            break
    kt_tpsc = 0.5 * (lo_t + hi_t)
    res_pm = _eval_t(hi_t)  # paramagnetic side: U_sp -> u_crit and D are continuous at the transition
    q3 = (float(res_at.leading_q_spin_frac[0]), float(res_at.leading_q_spin_frac[1]), float(res_at.leading_q_spin_frac[2]))
    return TPSC3DOrderingResult(
        kT_sdw_tpsc=kt_tpsc,
        kT_sdw_rpa=kt_rpa,
        suppression_ratio=(kt_tpsc / kt_rpa) if kt_rpa > 0.0 else 0.0,
        leading_q_spin_frac=q3,
        u_crit_at_transition=float(res_at.u_spin_sites[0]),
        double_occupancy_at_transition=res_pm.double_occupancy_orbitals,
        bracket_converged=bool(rpa_ok and hi_t - lo_t <= 1.01 * float(tol_kT) * kt_tpsc),
    )


# =============================================================================
# Spin-Anisotropic / SOC-Coupled Spinor TPSC (`SpinorTightBinding`)
# =============================================================================


def _spinor_bloch_on_mesh(stb: SpinorTightBinding, nk_t: Tuple[int, ...], *, shift_fermi: bool = True) -> np.ndarray:
    m2 = 2 * int(stb.num_spatial_orbitals)
    if len(nk_t) == 2:
        h_k, _, _, _, _, _ = stb.hamiltonian_and_derivatives_2d(nk_t, mu=0.0, shift_fermi=shift_fermi)
        return h_k
    n1, n2, n3 = nk_t
    g1, g2, g3 = np.meshgrid(
        np.arange(n1, dtype=np.float64) / float(n1),
        np.arange(n2, dtype=np.float64) / float(n2),
        np.arange(n3, dtype=np.float64) / float(n3),
        indexing="ij",
    )
    kf = np.stack([g1.reshape(-1), g2.reshape(-1), g3.reshape(-1)], axis=1)
    r_vec = np.asarray(stb.wtb.r_vectors, dtype=np.float64)
    h_r = np.asarray(stb.wtb.h_r_meV, dtype=np.complex128) / np.asarray(stb.wtb.ndegen, dtype=np.float64)[:, None, None]
    phases = np.exp(2.0j * math.pi * (kf @ r_vec.T))
    hk = np.einsum("nr,rab->nab", phases, h_r)
    hk = 0.5 * (hk + np.conj(np.swapaxes(hk, 1, 2)))
    if shift_fermi and float(stb.wtb.fermi_energy_meV) != 0.0:
        hk = hk - float(stb.wtb.fermi_energy_meV) * np.eye(m2, dtype=np.complex128)
    return hk.reshape(n1, n2, n3, m2, m2)


def _correlate_spinor_pauli_nd(
    a_2m: np.ndarray,
    b_2m: np.ndarray,
    pb: PairBasis,
    nk_t: Tuple[int, ...],
    m_spatial: int,
) -> np.ndarray:
    """
    Evaluates the `4P x 4P` Pauli-channel bare correlation function on any 2D/3D mesh:
      `out[q, (p, mu), (q', nu)] = (1 / N_k) sum_{k, s1, s2, r1, r2} tau^mu_{s1 s2} conj(tau^nu_{r1 r2})`
      `                            * A_{(a_p s1), (a_{q'} r1)}(k) * B_{(b_p s2), (b_{q'} r2)}(k + q)`
    via FFT over `k`.
    """
    sp_axes = tuple(range(len(nk_t)))
    n_k = int(np.prod(nk_t))
    p = pb.size
    ah = _minus_spatial(np.fft.fftn(a_2m, axes=sp_axes), nk_t, 0).reshape(nk_t + (m_spatial, 2, m_spatial, 2))
    bh = np.fft.fftn(b_2m, axes=sp_axes).reshape(nk_t + (m_spatial, 2, m_spatial, 2))
    f_idx, s_idx = np.asarray(pb.first), np.asarray(pb.second)
    # ah_p: (*nk, P, P, 2, 2) with axes (..., p, q, s1, r1)
    ah_p = np.swapaxes(np.take(np.take(ah, f_idx, axis=-4), f_idx, axis=-2), -3, -2)
    # bh_p: (*nk, P, P, 2, 2) with axes (..., p, q, s2, r2)
    bh_p = np.swapaxes(np.take(np.take(bh, s_idx, axis=-4), s_idx, axis=-2), -3, -2)
    prod = np.einsum("mst,nru,...pqsr,...pqtu->...pmqn", _PAULI_TAU, np.conj(_PAULI_TAU), ah_p, bh_p)
    prod = prod.reshape(nk_t + (4 * p, 4 * p))
    return np.fft.ifftn(prod, axes=sp_axes) / float(n_k)


def _spinor_pauli_bare_susceptibility(
    stb: SpinorTightBinding,
    nk_t: Tuple[int, ...],
    *,
    kT: float,
    density: float,
    pairs: PairBasis,
    n_matsubara: int,
    filon_tol: float = 1.0e-10,
) -> Dict[str, Any]:
    """Computes `4P x 4P` dynamic Pauli-channel bare susceptibility `X0_pauli(q, i Omega_j)` via Filon-Legendre."""
    m = int(stb.num_spatial_orbitals)
    h_k = _spinor_bloch_on_mesh(stb, nk_t, shift_fermi=True)
    evals, evecs = np.linalg.eigh(h_k)
    mu0 = _solve_spinful_mu(evals, float(density), float(kT))
    xi = evals - mu0
    f = _fermi(xi / kT)
    beta = 1.0 / kT
    nm = int(n_matsubara)
    p = pairs.size
    n_k = int(np.prod(nk_t))

    # Exact non-interacting local 2x2 spin density matrix per spatial orbital
    rho_k = _band_fn_nd(evecs, f, False)  # sum_n u_{alpha, n} conj(u_{beta, n}) f_n
    rho_loc = np.mean(rho_k.reshape(n_k, 2 * m, 2 * m), axis=0)
    n_orb = np.zeros(m, dtype=np.float64)
    s_pol_0 = np.zeros((m, 3), dtype=np.float64)
    d_uncorr = np.zeros(m, dtype=np.float64)
    for a in range(m):
        blk = rho_loc[2 * a : 2 * a + 2, 2 * a : 2 * a + 2]
        n_a = float(np.real(np.trace(blk)))
        sx = 0.5 * float(np.real(np.trace(blk @ _SIGMA_X)))
        sy = 0.5 * float(np.real(np.trace(blk @ _SIGMA_Y)))
        sz = 0.5 * float(np.real(np.trace(blk @ _SIGMA_Z)))
        n_orb[a] = n_a
        s_pol_0[a] = (sx, sy, sz)
        # det(rho_a) = n_a^2 / 4 - |<S_a>_0|^2
        d_uncorr[a] = max(0.0, 0.25 * n_a * n_a - (sx * sx + sy * sy + sz * sz))

    chi_tau0 = _correlate_spinor_pauli_nd(
        _band_fn_nd(evecs, f, True), _band_fn_nd(evecs, 1.0 - f, False), pairs, nk_t, m
    )
    chi_tau_beta = _correlate_spinor_pauli_nd(
        _band_fn_nd(evecs, 1.0 - f, True), _band_fn_nd(evecs, f, False), pairs, nk_t, m
    )
    one = np.ones_like(xi)
    tail = np.zeros(nk_t + (4 * p, 4 * p), dtype=np.complex128)
    for gm, gn, sgn in ((xi, f, 1.0), (xi * f, one, -1.0), (one, xi * f, -1.0), (f, xi, 1.0)):
        tail = tail + sgn * _correlate_spinor_pauli_nd(
            _band_fn_nd(evecs, gm, True), _band_fn_nd(evecs, gn, False), pairs, nk_t, m
        )

    width = float(np.max(xi) - np.min(xi))
    prm = filon_default_params(beta, width, filon_tol)
    tau_f = filon_nodes(beta, prm)
    wts = filon_weights(beta, prm, np.arange(0, nm))
    n_f = int(tau_f.size)

    x0 = np.empty((nm,) + nk_t + (4 * p, 4 * p), dtype=np.complex128)
    bcast = (slice(None),) + (None,) * (len(nk_t) + 2)
    x0[...] = wts[:, 0][bcast] * chi_tau0[None] + wts[:, -1][bcast] * chi_tau_beta[None]
    x0f = x0.reshape(nm, -1)
    log_f = -np.logaddexp(0.0, xi * beta)
    log_h = -np.logaddexp(0.0, -xi * beta)
    col = 65536
    for j0 in range(1, n_f - 1, 16):
        jb = min(16, n_f - 1 - j0)
        chib = np.stack(
            [
                _correlate_spinor_pauli_nd(
                    _band_fn_nd(evecs, np.exp(tau_f[j] * xi + log_f), True),
                    _band_fn_nd(evecs, np.exp(-tau_f[j] * xi + log_h), False),
                    pairs,
                    nk_t,
                    m,
                ).reshape(-1)
                for j in range(j0, j0 + jb)
            ]
        )
        for c0 in range(0, chib.shape[1], col):
            x0f[:, c0 : c0 + col] += wts[:, j0 : j0 + jb] @ chib[:, c0 : c0 + col]

    return {
        "mu0": float(mu0),
        "xi": xi,
        "evecs": evecs,
        "x0": x0,
        "chi_tau0": chi_tau0,
        "chi_tau_beta": chi_tau_beta,
        "tail": tail,
        "n_orb": n_orb,
        "s_pol_0": s_pol_0,
        "d_uncorr": d_uncorr,
    }


def _build_pauli_u_matrix(
    kern_spin: InteractionKernel,
    kern_charge: InteractionKernel,
    spin_aniso: Tuple[float, float, float],
) -> np.ndarray:
    p = kern_spin.pairs.size
    u_p = np.zeros((4 * p, 4 * p), dtype=np.complex128)
    u_p[0::4, 0::4] = -kern_charge.u_charge
    u_p[1::4, 1::4] = float(spin_aniso[0]) * kern_spin.u_spin
    u_p[2::4, 2::4] = float(spin_aniso[1]) * kern_spin.u_spin
    u_p[3::4, 3::4] = float(spin_aniso[2]) * kern_spin.u_spin
    return u_p


@dataclass(frozen=True)
class SpinorTPSCResult:
    stb: SpinorTightBinding
    nk: Tuple[int, ...]
    periodic_dim: int
    kT: float
    n_freq: int
    mu0: float
    density: float
    orbital_densities: np.ndarray  # (M,)
    local_spin_polarization_0: np.ndarray  # (M, 3)
    site_ids: Tuple[int, ...]
    u_bare_sites: np.ndarray
    j_hund_bare_sites: np.ndarray
    spin_exchange_anisotropy: Tuple[float, float, float]
    u_spin_sites: np.ndarray
    u_charge_sites: np.ndarray
    double_occupancy_orbitals: np.ndarray
    double_occupancy_uncorrelated_orbitals: np.ndarray
    double_occupancy_spin_check: np.ndarray
    double_occupancy_charge_check: np.ndarray
    local_spin_sq_xyz: np.ndarray  # (M, 3): <S_x^2> = <S_y^2> = <S_z^2> = (n - 2 D) / 4
    local_charge_fluct_orbitals: np.ndarray  # (M,): <delta n_a^2>
    pauli_sum_rule_residual: float
    ansatz_residual: float
    alpha_max_tpsc: float
    alpha_spin_tpsc: float
    alpha_charge_tpsc: float
    alpha_max_bare_rpa: float
    ordered_3d_sdw: bool
    sdw_order_parameter_moment: float
    leading_q_frac: Tuple[float, ...]
    chi_pauli_static: np.ndarray  # (*nk, 4P, 4P)
    x0_pauli_static: np.ndarray  # (*nk, 4P, 4P)
    chi_spin_xyz_qmax: np.ndarray  # (3,) trace of chi_xx, chi_yy, chi_zz at leading_q_frac
    spin_anisotropy_zz_over_xx: float
    pairs: PairBasis
    converged: bool
    local_spin_sq_channel_xyz: np.ndarray | None = None  # (M, 3): fluctuation estimate per channel; only its trace is constrained
    _xi: np.ndarray | None = None
    _evecs: np.ndarray | None = None
    _kernel_bare: InteractionKernel | None = None
    _kernel_spin: InteractionKernel | None = None
    _kernel_charge: InteractionKernel | None = None


def run_spinor_tpsc(
    stb: SpinorTightBinding,
    *,
    U: float | Sequence[float],
    J_hund: float | Sequence[float] = 0.0,
    spin_exchange_anisotropy: Sequence[float] = (1.0, 1.0, 1.0),
    nk: int | Sequence[int] = 12,
    kT: float = 0.25,
    density: float = 0.85,
    n_freq: int = 64,
    tol: float = 1.0e-11,
) -> SpinorTPSCResult:
    """
    Runs Spin-Anisotropic / SOC-Coupled Two-Particle Self-Consistent (`TPSC`) theory on a
    `SpinorTightBinding` model (in 2D or 3D), solving the coupled `4P x 4P` Pauli spin–charge
    sum rules:
      `D_a^spin = n_a / 2 - (2/3) ( <S_{a,x}^2> + <S_{a,y}^2> + <S_{a,z}^2> ) == D_a^ansatz`,
      `D_a^charge = ( <delta n_a^2> + n_a^2 - n_a ) / 2 == D_a^*`.

    Validity & convergence notes: weak-to-intermediate-coupling paramagnetic theory (`T > T_SDW`);
    `converged` checks the Pauli and ansatz sum-rule residuals on correlated (`U > 0`) sites only.
    """
    nk_t = _normalize_nk_2d_or_3d(nk)
    periodic_dim = 3 if (len(nk_t) == 3 and nk_t[2] >= 2) else 2
    kt = float(kT)
    if not (math.isfinite(kt) and kt > 0.0):
        raise ValueError(f"kT must be positive finite, got {kT!r}.")
    nf = int(n_freq)
    if nf < 8:
        raise ValueError(f"n_freq must be >= 8, got {nf}.")
    ev_w = np.linalg.eigvalsh(_spinor_bloch_on_mesh(stb, nk_t))
    nf = max(nf + 1, int(math.ceil(3.0 * float(np.max(ev_w) - np.min(ev_w)) / (2.0 * math.pi * kt))) + 8)
    m = int(stb.num_spatial_orbitals)
    dens_val = float(density)
    if not (math.isfinite(dens_val) and 0.0 < dens_val < 2.0 * float(m)):
        raise ValueError(f"density must lie strictly in (0, {2 * m}), got {density!r}.")

    aniso_arr = np.asarray(spin_exchange_anisotropy, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(aniso_arr)) or np.any(aniso_arr < 0.0) or float(np.max(aniso_arr)) <= 0.0:
        raise ValueError(f"spin_exchange_anisotropy must be 3 non-negative finite numbers with max > 0, got {spin_exchange_anisotropy!r}.")
    aniso = (float(aniso_arr[0]), float(aniso_arr[1]), float(aniso_arr[2]))

    site_ids = tuple(sorted({int(s) for s in stb.spatial_site_indices}))
    n_sites = len(site_ids)
    site_to_idx = {sid: idx for idx, sid in enumerate(site_ids)}
    site_orbs = [[a for a, s in enumerate(stb.spatial_site_indices) if int(s) == sid] for sid in site_ids]

    if isinstance(U, (int, float, np.integer, np.floating)):
        u_bare_sites = np.full(n_sites, float(U), dtype=np.float64)
    else:
        u_bare_sites = np.asarray(U, dtype=np.float64).reshape(n_sites)
    if isinstance(J_hund, (int, float, np.integer, np.floating)):
        j_bare_sites = np.full(n_sites, float(J_hund), dtype=np.float64)
    else:
        j_bare_sites = np.asarray(J_hund, dtype=np.float64).reshape(n_sites)
    if not (np.all(np.isfinite(u_bare_sites)) and np.all(np.isfinite(j_bare_sites))):
        raise ValueError("U and J_hund must be finite.")
    if np.any(u_bare_sites < 0.0) or np.any(j_bare_sites < 0.0):
        raise ValueError("Spinor TPSC requires non-negative repulsive U >= 0 and J_hund >= 0.")
    for idx in range(n_sites):
        if len(site_orbs[idx]) > 1 and u_bare_sites[idx] < 2.0 * j_bare_sites[idx] - 1.0e-12:
            raise ValueError(f"Site {site_ids[idx]} has U' = U - 2*J_hund < 0.")

    j_ratio_sites = np.where(u_bare_sites > 0.0, j_bare_sites / np.maximum(u_bare_sites, 1.0e-300), 0.0)
    pairs = same_site_pairs(stb.spatial_site_indices)
    _refuse_unsampled_kz(stb.wtb.r_vectors, nk_t, "run_spinor_tpsc")
    p = pairs.size
    dens_idx = pairs.density_indices()
    pauli_diag_indices = [4 * int(d) + mu for d in dens_idx for mu in (0, 1, 2, 3)]

    bare = _spinor_pauli_bare_susceptibility(
        stb, nk_t, kT=kt, density=dens_val, pairs=pairs, n_matsubara=nf, filon_tol=1.0e-10
    )
    x0 = bare["x0"]
    chi_tau0 = bare["chi_tau0"]
    n_orb = bare["n_orb"]
    s_pol_0 = bare["s_pol_0"]
    d_uncorr = bare["d_uncorr"]
    s_pol_sq = np.sum(s_pol_0 * s_pol_0, axis=1)
    u_bare_orb = np.array([u_bare_sites[site_to_idx[int(s)]] for s in stb.spatial_site_indices], dtype=np.float64)

    _check_tail_onset(x0, bare["tail"], kt)
    tail_prep = _build_resummed_tail_prep(
        x0, bare["tail"], chi_tau0, bare["chi_tau_beta"], n_matsubara=nf, kT=kt
    )
    r0 = tail_prep["r0"]
    n_sp = len(nk_t)

    kern_bare = _build_site_kanamori_kernel(stb.spatial_site_indices, site_ids, u_bare_sites, j_ratio_sites, pairs)
    u_pauli_bare = _build_pauli_u_matrix(kern_bare, kern_bare, aniso)
    h_bare = r0 @ u_pauli_bare.reshape((1,) * n_sp + (4 * p, 4 * p)) @ r0
    h_bare = 0.5 * (h_bare + np.conj(np.swapaxes(h_bare, -1, -2)))
    alpha_bare_rpa = float(np.max(np.linalg.eigvalsh(h_bare)))

    corr_sites = [idx for idx in range(n_sites) if u_bare_sites[idx] > 0.0]
    u_sp_sites = np.zeros(n_sites, dtype=np.float64)
    u_ch_sites = np.zeros(n_sites, dtype=np.float64)
    ordered_3d_sdw = False
    sdw_moment = 0.0
    reg_3d = periodic_dim == 3 and bool(np.any(stb.wtb.r_vectors[:, 2] != 0))

    def _eval_pauli_state(u_sp_vec: np.ndarray, u_ch_vec: np.ndarray) -> Dict[str, Any]:
        k_sp = _build_site_kanamori_kernel(stb.spatial_site_indices, site_ids, u_sp_vec, j_ratio_sites, pairs)
        k_ch = _build_site_kanamori_kernel(stb.spatial_site_indices, site_ids, u_ch_vec, j_ratio_sites, pairs)
        u_p = _build_pauli_u_matrix(k_sp, k_ch, aniso)
        loc_4m, chi_st, a_max = _resummed_equal_time_local_generic(
            x0,
            chi_tau0,
            tail_prep,
            u_p,
            n_matsubara=nf,
            kT=kt,
            sign=1.0,
            diag_indices=pauli_diag_indices,
            regularize_3d_peak=reg_3d,
        )
        loc_m4 = loc_4m.reshape(m, 4)
        # Charge: <delta n_a^2> = 2 * S_loc[(d, 0)]
        dn2 = 2.0 * loc_m4[:, 0]
        d_ch = 0.5 * (dn2 + n_orb * n_orb - n_orb)
        # Spin: <S_{a, alpha}^2> = 0.5 * S_loc[(d, alpha)] + <S_{a, alpha}>_0^2
        s_sq_xyz = 0.5 * loc_m4[:, 1:4] + s_pol_0 * s_pol_0
        d_sp = 0.5 * n_orb - (2.0 / 3.0) * np.sum(s_sq_xyz, axis=1)
        u_sp_orb = np.array([u_sp_vec[site_to_idx[int(s)]] for s in stb.spatial_site_indices], dtype=np.float64)
        d_ans = _ansatz_double_occupancy_general(u_sp_orb, u_bare_orb, n_orb, d_uncorr)
        return {
            "d_sp": d_sp,
            "d_ch": d_ch,
            "d_ans": d_ans,
            "s_sq_xyz": s_sq_xyz,
            "dn2": dn2,
            "chi_st": chi_st,
            "alpha_max": a_max,
            "k_sp": k_sp,
            "k_ch": k_ch,
        }

    if len(corr_sites) == 0:
        st_f = _eval_pauli_state(u_sp_sites, u_ch_sites)
        d_spin = st_f["d_sp"]
        d_charge = st_f["d_ch"]
        s_sq_xyz = st_f["s_sq_xyz"]
        dn2 = st_f["dn2"]
        chi_p_stat = st_f["chi_st"]
        alpha_max_tpsc = 0.0
        converged = True
    else:
        corr_orbs = [a for idx in corr_sites for a in site_orbs[idx]]
        u_ch_sites = u_bare_sites.copy()

        def _find_u_crit_for_uch(u_ch_vec: np.ndarray) -> float:
            k_ch_tmp = _build_site_kanamori_kernel(stb.spatial_site_indices, site_ids, u_ch_vec, j_ratio_sites, pairs)

            def _alpha_at(u_s_val: float) -> float:
                uv = np.zeros(n_sites, dtype=np.float64)
                for idx in corr_sites:
                    uv[idx] = u_s_val
                k_sp_tmp = _build_site_kanamori_kernel(stb.spatial_site_indices, site_ids, uv, j_ratio_sites, pairs)
                u_p_tmp = _build_pauli_u_matrix(k_sp_tmp, k_ch_tmp, aniso)
                h_tmp = r0 @ u_p_tmp.reshape((1,) * n_sp + (4 * p, 4 * p)) @ r0
                h_tmp = 0.5 * (h_tmp + np.conj(np.swapaxes(h_tmp, -1, -2)))
                return float(np.max(np.linalg.eigvalsh(h_tmp)))

            # Upper bound from spin-only Stoner eigenvalue
            uv_1 = np.zeros(n_sites, dtype=np.float64)
            for idx in corr_sites:
                uv_1[idx] = 1.0
            k_sp_1 = _build_site_kanamori_kernel(stb.spatial_site_indices, site_ids, uv_1, j_ratio_sites, pairs)
            u_p_1 = _build_pauli_u_matrix(k_sp_1, _build_site_kanamori_kernel(stb.spatial_site_indices, site_ids, np.zeros(n_sites), j_ratio_sites, pairs), aniso)
            h_1 = r0 @ u_p_1.reshape((1,) * n_sp + (4 * p, 4 * p)) @ r0
            lam_1 = float(np.max(np.linalg.eigvalsh(0.5 * (h_1 + np.conj(np.swapaxes(h_1, -1, -2))))))
            u_est = 1.0 / max(lam_1, 1.0e-300)
            lo_u = 0.0
            hi_u = u_est
            for _ in range(30):
                if _alpha_at(hi_u) >= 1.0:
                    break
                lo_u = hi_u
                hi_u *= 1.5
            for _ in range(60):
                mid_u = 0.5 * (lo_u + hi_u)
                if _alpha_at(mid_u) < 1.0:
                    lo_u = mid_u
                else:
                    hi_u = mid_u
                if hi_u - lo_u <= 1.0e-13 * max(1.0, mid_u):
                    break
            return 0.5 * (lo_u + hi_u)

        st_f: Dict[str, Any] = {}
        d_target = d_uncorr.copy()
        for _outer in range(10):
            u_sp_prev = u_sp_sites.copy()
            u_ch_prev = u_ch_sites.copy()
            u_crit = _find_u_crit_for_uch(u_ch_sites)

            def _f_sp_1d(u_val: float) -> float:
                uv = np.zeros(n_sites, dtype=np.float64)
                for idx in corr_sites:
                    uv[idx] = u_val
                ev = _eval_pauli_state(uv, u_ch_sites)
                return float(np.mean((ev["d_sp"] - ev["d_ans"])[corr_orbs]))

            f_crit = _f_sp_1d(u_crit) if reg_3d else -float("inf")
            if reg_3d and math.isfinite(f_crit) and f_crit >= 0.0:
                ordered_3d_sdw = True
                for idx in corr_sites:
                    u_sp_sites[idx] = u_crit
                ev_c = _eval_pauli_state(u_sp_sites, u_ch_sites)
                st_f = ev_c
                d_target = np.full(m, float("nan"))
                sdw_moment = float("nan")
                break
            else:
                ordered_3d_sdw = False
                sdw_moment = 0.0
                lo_s = 0.0
                f_lo = _f_sp_1d(lo_s)
                hi_s = min(0.5 * u_crit, float(u_bare_sites[corr_sites[0]]))
                f_hi = _f_sp_1d(hi_s)
                step_k = 1
                while (not math.isfinite(f_hi) or f_hi > 0.0) and step_k < 52:
                    if math.isfinite(f_hi) and f_hi > 0.0:
                        lo_s, f_lo = hi_s, f_hi
                        hi_s = u_crit * (1.0 - 0.5 ** (step_k + 1))
                    else:
                        hi_s = 0.5 * (lo_s + hi_s)
                    f_hi = _f_sp_1d(hi_s)
                    step_k += 1

                u_sp_sol = 0.5 * (lo_s + hi_s)
                for it in range(85):
                    if it % 3 != 2 and math.isfinite(f_hi) and math.isfinite(f_lo) and abs(f_hi - f_lo) > 1.0e-30:
                        cand = hi_s - f_hi * (hi_s - lo_s) / (f_hi - f_lo)
                        mid = cand if (lo_s < cand < hi_s) else 0.5 * (lo_s + hi_s)
                    else:
                        mid = 0.5 * (lo_s + hi_s)
                    fm = _f_sp_1d(mid)
                    u_sp_sol = mid
                    if math.isfinite(fm) and abs(fm) <= tol:
                        break
                    if (hi_s - lo_s) <= 1.0e-14 * max(1.0, abs(mid)):
                        break
                    if math.isfinite(fm) and fm > 0.0:
                        lo_s, f_lo = mid, fm
                    else:
                        hi_s, f_hi = mid, fm
                for idx in corr_sites:
                    u_sp_sites[idx] = u_sp_sol
                ev_s = _eval_pauli_state(u_sp_sites, u_ch_sites)
                d_target = ev_s["d_sp"].copy()

            # Charge channel root-finding against d_target
            def _f_ch_1d(u_val: float) -> float:
                uv = np.zeros(n_sites, dtype=np.float64)
                for idx in corr_sites:
                    uv[idx] = u_val
                ev = _eval_pauli_state(u_sp_sites, uv)
                return float(np.mean((ev["d_ch"] - d_target)[corr_orbs]))

            lo_c = 0.0
            f_lo_c = _f_ch_1d(lo_c)
            hi_c = max(float(u_bare_sites[corr_sites[0]]), 1.0)
            f_hi_c = _f_ch_1d(hi_c)
            for _ in range(40):
                if f_hi_c <= 0.0:
                    break
                lo_c, f_lo_c = hi_c, f_hi_c
                hi_c *= 2.0
                f_hi_c = _f_ch_1d(hi_c)

            u_ch_sol = 0.5 * (lo_c + hi_c)
            for it in range(85):
                if it % 3 != 2 and abs(f_hi_c - f_lo_c) > 1.0e-30:
                    cand = hi_c - f_hi_c * (hi_c - lo_c) / (f_hi_c - f_lo_c)
                    mid = cand if (lo_c < cand < hi_c) else 0.5 * (lo_c + hi_c)
                else:
                    mid = 0.5 * (lo_c + hi_c)
                fm = _f_ch_1d(mid)
                u_ch_sol = mid
                if abs(fm) <= tol or (hi_c - lo_c) <= 1.0e-14 * max(1.0, abs(mid)):
                    break
                if fm > 0.0:
                    lo_c, f_lo_c = mid, fm
                else:
                    hi_c, f_hi_c = mid, fm
            for idx in corr_sites:
                u_ch_sites[idx] = u_ch_sol

            st_f = _eval_pauli_state(u_sp_sites, u_ch_sites)
            du_max = max(
                float(np.max(np.abs(u_sp_sites - u_sp_prev))),
                float(np.max(np.abs(u_ch_sites - u_ch_prev))),
            )
            if du_max <= 1.0e-10 and float(np.max(np.abs((st_f["d_ch"] - d_target)[corr_orbs]))) <= 1.0e-9:
                break

        # Refine the uniform starting point when inequivalent sites require separate vertices.
        if not ordered_3d_sdw and len(corr_sites) > 1:
            nc = len(corr_sites)
            def evaluate_sites(v: np.ndarray):
                us, uc = np.zeros(n_sites), np.zeros(n_sites)
                us[corr_sites], uc[corr_sites] = v[:nc], v[nc:]
                ev = _eval_pauli_state(us, uc)
                residual = np.concatenate([
                    (ev["d_sp"] - ev["d_ans"])[corr_orbs],
                    (ev["d_ch"] - ev["d_sp"])[corr_orbs],
                ])
                return residual, ev

            vec = np.r_[u_sp_sites[corr_sites], u_ch_sites[corr_sites]]
            residual, st_f = evaluate_sites(vec)
            for _ in range(20):
                err = float(np.linalg.norm(residual))
                if not math.isfinite(err) or err <= tol:
                    break
                jac = np.empty((residual.size, vec.size))
                for col in range(vec.size):
                    h = 1.e-6 * max(1., abs(vec[col]))
                    perturbed = vec.copy()
                    # A backwards step in U_sp avoids crossing the spin pole.
                    if col < nc and vec[col] > h:
                        h = -h
                    perturbed[col] += h
                    jac[:, col] = (evaluate_sites(perturbed)[0] - residual) / h
                if not np.all(np.isfinite(jac)):
                    break
                step = np.linalg.lstsq(jac, -residual, rcond=None)[0]
                for power in range(14):
                    trial = vec + step * 2.**(-power)
                    if np.any(trial < 0.):
                        continue
                    res_try, st_try = evaluate_sites(trial)
                    if st_try["alpha_max"] < 1. and float(np.linalg.norm(res_try)) < err:
                        vec, residual, st_f = trial, res_try, st_try
                        break
                else:
                    break
            u_sp_sites[corr_sites], u_ch_sites[corr_sites] = vec[:nc], vec[nc:]

        d_spin = d_target if ordered_3d_sdw else st_f["d_sp"]
        d_charge = d_target if ordered_3d_sdw else st_f["d_ch"]
        s_sq_xyz = st_f["s_sq_xyz"]
        dn2 = st_f["dn2"]
        if not ordered_3d_sdw and any(len(o) > 1 for o in site_orbs) and (
            not np.all(np.isfinite(d_charge))
            or float(st_f["alpha_max"]) >= 1.0
            or float(np.max(np.abs(u_ch_sites))) > 1.0e8 * float(np.max(u_bare_sites))
            or float(np.max(np.abs(u_sp_sites))) < 1.0e-8 * float(np.max(u_bare_sites))
        ):
            raise FluctuationPairingRefusal(
                "The local charge sum rule has no solution U_ch below the charge/orbital instability of this model.",
                {"reason": "charge_sum_rule_no_solution"},
            )
        chi_p_stat = st_f["chi_st"]
        alpha_max_tpsc = 1.0 if ordered_3d_sdw else float(st_f["alpha_max"])
        ans_check_err = 0.0 if ordered_3d_sdw else float(np.max(np.abs((st_f["d_sp"] - st_f["d_ans"])[corr_orbs])))
        converged = bool(
            not ordered_3d_sdw
            and alpha_max_tpsc < 1.0
            and float(np.max(np.abs((d_spin - d_charge)[corr_orbs]))) <= 1.0e-8
            and ans_check_err <= 1.0e-8
        )

    kern_spin = _build_site_kanamori_kernel(stb.spatial_site_indices, site_ids, u_sp_sites, j_ratio_sites, pairs)
    kern_charge = _build_site_kanamori_kernel(stb.spatial_site_indices, site_ids, u_ch_sites, j_ratio_sites, pairs)

    # Channel-resolved spin/charge Stoner factors and leading wavevector
    u_p_final = _build_pauli_u_matrix(kern_spin, kern_charge, aniso)
    h_st_f = r0 @ u_p_final.reshape((1,) * n_sp + (4 * p, 4 * p)) @ r0
    h_st_f = 0.5 * (h_st_f + np.conj(np.swapaxes(h_st_f, -1, -2)))
    eigs_st, vecs_st = np.linalg.eigh(h_st_f)
    max_per_q = np.real(eigs_st[..., -1])
    flat_q = int(np.argmax(max_per_q))
    q_coords = tuple(int(v) for v in np.unravel_index(flat_q, nk_t))
    q_lead = tuple(float(q_coords[a]) / float(nk_t[a]) for a in range(n_sp))

    # Project Stoner modes onto charge (0::4) vs spin (1::4, 2::4, 3::4)
    flat_eigs = np.real(eigs_st).reshape(-1, 4 * p)
    flat_vecs = vecs_st.reshape(-1, 4 * p, 4 * p)
    w_chg = np.sum(np.abs(flat_vecs[:, 0::4, :]) ** 2, axis=1)
    sp_mask = (1.0 - w_chg) >= 0.5
    ch_mask = w_chg >= 0.5
    alpha_spin_tpsc = float(np.max(flat_eigs[sp_mask])) if np.any(sp_mask) else 0.0
    alpha_charge_tpsc = float(np.max(flat_eigs[ch_mask])) if np.any(ch_mask) else 0.0
    if ordered_3d_sdw:
        alpha_spin_tpsc = 1.0

    # Static spin susceptibility components (chi_xx, chi_yy, chi_zz) at leading_q_frac
    chi_at_q = chi_p_stat[q_coords]
    chi_xyz_qmax = np.array(
        [
            sum(float(np.real(chi_at_q[4 * int(d) + mu, 4 * int(d) + mu])) for d in dens_idx)
            for mu in (1, 2, 3)
        ],
        dtype=np.float64,
    )
    aniso_zz_xx = float(chi_xyz_qmax[2] / chi_xyz_qmax[0]) if abs(float(chi_xyz_qmax[0])) > 1.0e-30 else float("nan")

    # S_alpha^2 = (n - 2 n_up n_dn) / 4 for one orbital, whatever the axis: the exact local value follows from D.
    s_sq_channel = s_sq_xyz
    s_sq_xyz = np.repeat(((n_orb - 2.0 * d_spin) / 4.0)[:, None], 3, axis=1)
    pauli_res = float(np.max(np.abs(d_spin - d_charge)))
    u_sp_orb_f = np.array([u_sp_sites[site_to_idx[int(s)]] for s in stb.spatial_site_indices], dtype=np.float64)
    ans_res = float(np.max(np.abs(d_spin - _ansatz_double_occupancy_general(u_sp_orb_f, u_bare_orb, n_orb, d_uncorr))))
    return SpinorTPSCResult(
        stb=stb,
        nk=nk_t,
        periodic_dim=periodic_dim,
        kT=kt,
        n_freq=nf,
        mu0=float(bare["mu0"]),
        density=dens_val,
        orbital_densities=n_orb,
        local_spin_polarization_0=s_pol_0,
        site_ids=site_ids,
        u_bare_sites=u_bare_sites,
        j_hund_bare_sites=j_bare_sites,
        spin_exchange_anisotropy=aniso,
        u_spin_sites=u_sp_sites,
        u_charge_sites=np.full_like(u_ch_sites, float("nan")) if ordered_3d_sdw else u_ch_sites,
        double_occupancy_orbitals=d_spin,
        double_occupancy_uncorrelated_orbitals=d_uncorr,
        double_occupancy_spin_check=d_spin,
        double_occupancy_charge_check=d_charge,
        local_spin_sq_xyz=s_sq_xyz,
        local_spin_sq_channel_xyz=s_sq_channel,
        local_charge_fluct_orbitals=dn2,
        pauli_sum_rule_residual=pauli_res,
        ansatz_residual=ans_res,
        alpha_max_tpsc=alpha_max_tpsc,
        alpha_spin_tpsc=alpha_spin_tpsc,
        alpha_charge_tpsc=alpha_charge_tpsc,
        alpha_max_bare_rpa=alpha_bare_rpa,
        ordered_3d_sdw=ordered_3d_sdw,
        sdw_order_parameter_moment=sdw_moment,
        leading_q_frac=q_lead,
        chi_pauli_static=chi_p_stat,
        x0_pauli_static=x0[0],
        chi_spin_xyz_qmax=chi_xyz_qmax,
        spin_anisotropy_zz_over_xx=aniso_zz_xx,
        pairs=pairs,
        converged=converged,
        _xi=bare["xi"],
        _evecs=bare["evecs"],
        _kernel_bare=kern_bare,
        _kernel_spin=kern_spin,
        _kernel_charge=kern_charge,
    )


def solve_spinor_tpsc_pairing_gap(
    tpsc_sp: SpinorTPSCResult,
    *,
    n_eig: int = 6,
    vertex_symmetry: Literal["asymmetric", "symmetric"] = "asymmetric",
    include_bare: bool = True,
) -> SpinOrbitGapResult:
    """
    Solves the gauge-invariant, antisymmetrized mixed singlet–triplet Cooper linearized gap
    equation on a 2D `SpinorTPSCResult` using the TPSC Pauli fluctuation vertex:
      - `vertex_symmetry="asymmetric"` (default Vilk-Tremblay):
        `Phi_TPSC(q) = 0.5 * (U_bare @ chi_pauli(q, 0) @ U_tpsc + U_tpsc @ chi_pauli(q, 0) @ U_bare)`
      - `vertex_symmetry="symmetric"`:
        `Phi_TPSC(q) = U_tpsc @ chi_pauli(q, 0) @ U_tpsc`.
    """
    if not tpsc_sp.converged:
        raise FluctuationPairingRefusal("Spinor TPSC sum rules have not converged.")
    if int(n_eig) < 1:
        raise ValueError("n_eig must be positive.")
    if len(tpsc_sp.nk) != 2:
        raise ValueError(f"solve_spinor_tpsc_pairing_gap currently supports 2D meshes, got nk={tpsc_sp.nk!r}.")
    if tpsc_sp._xi is None or tpsc_sp._evecs is None or tpsc_sp._kernel_bare is None or tpsc_sp._kernel_spin is None or tpsc_sp._kernel_charge is None:
        raise ValueError("SpinorTPSCResult is missing cached normal-state or kernel data.")
    vsym = str(vertex_symmetry).strip().lower()
    if vsym not in ("asymmetric", "symmetric"):
        raise ValueError("vertex_symmetry must be 'asymmetric' or 'symmetric'.")

    n1, n2 = int(tpsc_sp.nk[0]), int(tpsc_sp.nk[1])
    n_k = n1 * n2
    m = int(tpsc_sp.stb.num_spatial_orbitals)
    ns = 2 * m
    d_pair = ns * ns
    kt = float(tpsc_sp.kT)

    xi_k = tpsc_sp._xi
    u_k = tpsc_sp._evecs
    xi_mk = _minus_k_2d(xi_k)
    u_mk = _minus_k_2d(u_k)
    pi_pp = _pp_cooper_kernel(xi_k[:, :, :, None], xi_mk[:, :, None, :], kt)

    k_pp_half = np.zeros((n1, n2, d_pair, d_pair), dtype=np.complex128)
    sq_pi = np.sqrt(np.maximum(pi_pp, 0.0))
    for i1 in range(n1):
        for i2 in range(n2):
            u_pp = np.einsum("an,bm->abnm", u_k[i1, i2], u_mk[i1, i2]).reshape(d_pair, d_pair)
            w_flat = sq_pi[i1, i2].reshape(d_pair)
            k_pp_half[i1, i2] = (u_pp * w_flat[None, :]) @ u_pp.conj().T

    pb = tpsc_sp.pairs
    p = pb.size
    v_dir = np.zeros((n1, n2, d_pair, d_pair), dtype=np.complex128)
    p_in_arr = pb.first
    m_out_arr = pb.second
    n_out_arr = pb.first
    q_in_arr = pb.second

    if include_bare:
        u_b = tpsc_sp._kernel_bare.u_bare
        for ip in range(p):
            pin, mout = int(p_in_arr[ip]), int(m_out_arr[ip])
            for iq in range(p):
                val = u_b[ip, iq]
                if abs(val) == 0.0:
                    continue
                nout, qin = int(n_out_arr[iq]), int(q_in_arr[iq])
                for s1 in (0, 1):
                    for s2 in (0, 1):
                        row = (2 * mout + s1) * ns + (2 * nout + s2)
                        col = (2 * pin + s1) * ns + (2 * qin + s2)
                        v_dir[:, :, row, col] += val

    u_pauli_bare = _build_pauli_u_matrix(tpsc_sp._kernel_bare, tpsc_sp._kernel_bare, tpsc_sp.spin_exchange_anisotropy)
    u_pauli_tpsc = _build_pauli_u_matrix(tpsc_sp._kernel_spin, tpsc_sp._kernel_charge, tpsc_sp.spin_exchange_anisotropy)
    chi_p = tpsc_sp.chi_pauli_static
    if vsym == "asymmetric":
        phi_q = 0.5 * (
            u_pauli_bare[None, None] @ chi_p @ u_pauli_tpsc[None, None]
            + u_pauli_tpsc[None, None] @ chi_p @ u_pauli_bare[None, None]
        )
    else:
        phi_q = u_pauli_tpsc[None, None] @ chi_p @ u_pauli_tpsc[None, None]

    phi_q_4 = phi_q.reshape(n1, n2, p, 4, p, 4)
    spin_t = np.einsum("mac,nbd->mnabcd", _PAULI_TAU, _PAULI_TAU)
    for ip in range(p):
        pin, mout = int(p_in_arr[ip]), int(m_out_arr[ip])
        for iq in range(p):
            block = phi_q_4[:, :, ip, :, iq, :]
            if float(np.max(np.abs(block))) == 0.0:
                continue
            nout, qin = int(n_out_arr[iq]), int(q_in_arr[iq])
            c_spin = -np.einsum("ijmn,mnabcd->ijabcd", block, spin_t)
            for s1 in (0, 1):
                for s2 in (0, 1):
                    row = (2 * mout + s1) * ns + (2 * nout + s2)
                    for s3 in (0, 1):
                        for s4 in (0, 1):
                            col = (2 * pin + s3) * ns + (2 * qin + s4)
                            v_dir[:, :, row, col] += c_spin[:, :, s1, s2, s3, s4]

    v_mq_dag = np.conj(np.swapaxes(_minus_k_2d(v_dir), -2, -1))
    v_scale = max(float(np.max(np.abs(v_dir))), 1.0e-300)
    herm_res = float(np.max(np.abs(v_dir - v_mq_dag))) / v_scale
    v_dir = 0.5 * (v_dir + v_mq_dag)

    v_fft = np.fft.fft2(v_dir, axes=(0, 1))
    dim = n_k * d_pair

    def _p_asym(vec_grid: np.ndarray) -> np.ndarray:
        g4 = vec_grid.reshape(n1, n2, ns, ns)
        g_swap = np.swapaxes(_minus_k_2d(g4), -2, -1)
        return (0.5 * (g4 - g_swap)).reshape(n1, n2, d_pair)

    def _matvec(v_flat: np.ndarray) -> np.ndarray:
        vg = _p_asym(v_flat.reshape(n1, n2, d_pair))
        kv = np.einsum("ijab,ijb->ija", k_pp_half, vg)
        kv_fft = np.fft.fft2(kv, axes=(0, 1))
        conv = np.fft.ifft2(np.einsum("ijab,ijb->ija", v_fft, kv_fft), axes=(0, 1)) / float(n_k)
        out = -np.einsum("ijab,ijb->ija", k_pp_half, conv)
        return _p_asym(out).reshape(dim)

    k_want = min(int(n_eig), dim)
    eig_tol = 64. * np.finfo(float).eps * d_pair * v_scale * float(np.max(pi_pp))
    if dim <= 512:
        mat = np.zeros((dim, dim), dtype=np.complex128)
        e_vec = np.zeros(dim, dtype=np.complex128)
        for col in range(dim):
            e_vec[col] = 1.0
            mat[:, col] = _matvec(e_vec)
            e_vec[col] = 0.0
        mat = 0.5 * (mat + mat.conj().T)
        all_vals, all_vecs = np.linalg.eigh(mat)
        order = np.argsort(all_vals)[::-1]
        order = order[np.abs(all_vals[order]) > eig_tol][:k_want]
        vals = np.asarray(all_vals[order], dtype=np.float64)
        vecs = all_vecs[:, order]
    else:
        vals, vecs = _hermitian_lanczos_top_k(_matvec, dim, k_want, max_steps=max(70, 5 * k_want + 20),
                                               zero_tol=eig_tol)
    k_want = int(vals.size)
    if k_want == 0:
        raise FluctuationPairingRefusal("No nonzero spinor TPSC pairing modes.")

    gaps_out = np.zeros((k_want, n1, n2, ns, ns), dtype=np.complex128)
    s_weights = np.zeros(k_want, dtype=np.float64)
    t_weights = np.zeros(k_want, dtype=np.float64)
    d_weights = np.zeros((k_want, 3), dtype=np.float64)
    asym_res = np.zeros(k_want, dtype=np.float64)

    for ie in range(k_want):
        v_g = _p_asym(vecs[:, ie].reshape(n1, n2, d_pair))
        kv = np.einsum("ijab,ijb->ija", k_pp_half, v_g)
        kv_fft = np.fft.fft2(kv, axes=(0, 1))
        delta_raw = -np.fft.ifft2(np.einsum("ijab,ijb->ija", v_fft, kv_fft), axes=(0, 1)) / float(n_k)
        delta_raw = _p_asym(delta_raw)
        nrm = float(np.linalg.norm(delta_raw))
        if nrm > 1.0e-30:
            delta_raw = delta_raw / nrm
        else:
            delta_raw = v_g / max(float(np.linalg.norm(v_g)), 1.0e-30)
        d_mat = delta_raw.reshape(n1, n2, ns, ns)
        gaps_out[ie] = d_mat
        sw, tw, dw = _decompose_singlet_triplet_weights(d_mat, m)
        s_weights[ie] = sw
        t_weights[ie] = tw
        d_weights[ie] = dw
        d_swap = np.swapaxes(_minus_k_2d(d_mat), -2, -1)
        asym_res[ie] = float(np.max(np.abs(d_mat + d_swap))) / max(float(np.max(np.abs(d_mat))), 1.0e-300)

    return SpinOrbitGapResult(
        eigenvalues=vals,
        gaps_k=gaps_out,
        singlet_weights=s_weights,
        triplet_weights=t_weights,
        d_vector_weights=d_weights,
        antisymmetry_residuals=asym_res,
        hermiticity_residual=herm_res,
    )
