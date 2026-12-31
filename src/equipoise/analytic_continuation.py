# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Causal Matsubara-to-Real-Frequency Analytic Continuation & Real-Frequency FLEX / DMFT / RPA Probes
(`equipoise.analytic_continuation`)
==================================================================================================

Bridges imaginary-frequency outputs (`G(k, i*w_n)`, `Sigma(k, i*w_n)`, `chi^{s,c}(q, i*W_m)`) from
`fluctuation_flex`, `fluctuation_dynamic`, and `dmft` to causal real-frequency observables:
  - Angle-resolved photoemission spectral density `A(k, omega) = -(1/pi) Im Tr G^R(k, omega)`,
  - Correlated density of states `N(omega)` and thermodynamic-limit DMFT `A_loc(omega)` (free of
    discrete star-bath delta combs via Dyson self-energy continuation `Sigma(i*w_n) -> Sigma^R(omega)`),
  - Multi-orbital Kubo-bubble real-frequency optical conductivity `sigma_{aa}(omega)` and DC limit
    `sigma_DC` using exact Wannier Bloch velocities `v_a(k) = d H_0(k) / d k_a`,
  - Dissipative bosonic dynamical susceptibility `chi''(q, omega) = pi * omega * B(omega)` (`omega * chi'' >= 0`)
    audited against exact static `chi(q, 0)` and analytic `f`-sum-rule `C_2(q)` moments.

Implements three mathematically distinct continuation engines with automatic causality auditing:
  1. **Nevanlinna-Schur Causal Interpolation** (`method="nevanlinna"`, Fei, Yeh & Gull, PRL 126, 056402 (2021)):
     - Evaluates the exact Pick causality matrix `P_{jk} = (1 - theta_j conj(theta_k)) / (1 - zeta_j conj(zeta_k))`
       and runs 80-digit arbitrary-precision (`decimal.Decimal`) Schur recursion so `float64` catastrophic
       cancellation never corrupts the continued fraction, guaranteeing `Im G^R(omega + i*eta) < 0` and
       `A(omega) >= 0` everywhere.
     - Optional Tikhonov NNLS causal-cone projection (`project_noisy=True`) pre-filters stochastic or
       `tau`-grid discretization noise when raw data violates `P >= 0`.
  2. **Bryan Singular-Space Maximum Entropy** (`method="maxent"`, Bryan, Eur. Biophys. J. 18, 165 (1990)):
     - Supports both **fermionic** (`A(omega) >= 0`) and **bosonic** (`B(omega) = chi''(omega)/(pi*omega) >= 0`)
       kernels in the low-dimensional singular space `Range(K_W^T)` (`rank <= 32`) with exact Lagrange
       0th-moment enforcement and three hyperparameter criteria: `"bryan"` (Bayesian posterior evidence
       integral with posterior `1-sigma` spectral uncertainty), `"classic"`, and `"chi2kink"` (L-curve).
  3. **High-Precision Thiele Padé Approximant with Causal Pole Audit** (`method="pade"`, Vidberg & Serene (1977)):
     - 80-digit `decimal.Decimal` Thiele continued fraction eliminating `float64` rounding Froissart
       doublets, paired with Kramers-Kronig positivity clamping audit when non-causal poles occur.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import decimal
import math
import time
import warnings as _warnings
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .abinitio import WannierTightBinding
from .dmft import EDDMFTResult, _bethe_hilbert_transform, _build_square_2d_dispersion_grid, solve_finite_t_anderson_impurity
from .fluctuation_dynamic import DynamicSusceptibility
from .fluctuation_flex import FlexResult
from .fluctuation_pairing import InteractionKernel, PairBasis
from .units import KB_MEV_PER_K


__all__ = [
    "AnalyticContinuationResult",
    "ContinuationComparisonReport",
    "FlexRealFrequencyResult",
    "DMFTRealFrequencyResult",
    "BosonicRealFrequencySusceptibilityResult",
    "compute_pick_causality_audit",
    "project_onto_causal_cone",
    "continue_nevanlinna",
    "continue_maxent",
    "continue_pade",
    "continue_matsubara",
    "compare_analytic_continuation_methods",
    "benchmark_analytic_continuation_on_impurity",
    "flex_real_frequency_arpes",
    "dmft_real_frequency_spectrum",
    "continue_dynamic_susceptibility",
]


# ============================================================================
# 1. Data Containers & Pick-Matrix Causality Audit
# ============================================================================


@dataclass
class AnalyticContinuationResult:
    """Real-frequency spectral function and causality/moment audit produced from Matsubara data."""

    method_used: str
    statistics: str  # "fermionic" or "bosonic"
    omegas_meV: np.ndarray  # (N_w,)
    matsubara_omegas_meV: np.ndarray  # (N_iw,)
    matsubara_input: np.ndarray  # (N_iw,) complex128
    matsubara_reconstructed: np.ndarray  # (N_iw,) complex128
    retarded_function: np.ndarray  # (N_w,) complex128: G^R(w) or chi^R(w) = chi'(w) + i chi''(w)
    spectral_density: np.ndarray  # (N_w,) float64: A(w) >= 0 (fermionic) or chi''(w) (bosonic)
    bosonic_relaxation_density: np.ndarray | None  # (N_w,) float64: B(w) = chi''(w) / (pi * w) >= 0
    spectral_uncertainty: np.ndarray | None  # (N_w,) float64 posterior 1-sigma or None
    zero_moment_target: float
    zero_moment_measured: float
    second_moment_measured: float
    causality_audit: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method_used": self.method_used,
            "statistics": self.statistics,
            "num_omega": int(self.omegas_meV.size),
            "num_matsubara": int(self.matsubara_omegas_meV.size),
            "zero_moment_target": float(self.zero_moment_target),
            "zero_moment_measured": float(self.zero_moment_measured),
            "second_moment_measured": float(self.second_moment_measured),
            "causality_audit": dict(self.causality_audit),
            "elapsed_s": float(self.elapsed_s),
        }


@dataclass
class ContinuationComparisonReport:
    """Multi-method (`nevanlinna`, `maxent`, `pade`) consensus & discrepancy report."""

    statistics: str
    omegas_meV: np.ndarray
    methods_run: Tuple[str, ...]
    results: Dict[str, AnalyticContinuationResult]
    consensus_spectral_mean: np.ndarray
    consensus_spectral_spread: np.ndarray  # pointwise max - min across methods
    max_pairwise_l1_distance: float
    all_causal: bool
    elapsed_s: float


@dataclass
class FlexRealFrequencyResult:
    """Real-frequency ARPES `A(k, omega)`, DOS `N(omega)`, and Kubo-bubble optical conductivity from `FlexResult`."""

    method_used: str
    continuation_target: str  # "self_energy" or "greens_function"
    omegas_meV: np.ndarray  # (N_w,)
    k_points_frac: np.ndarray  # (N_k, D)
    k_path_distance: np.ndarray  # (N_k,)
    eta_broadening_meV: float
    mu_meV: float
    sigma_inf_meV: np.ndarray  # (N_k, M, M)
    sigma_retarded_meV: np.ndarray | None  # (N_k, N_w, M, M)
    greens_retarded_per_meV: np.ndarray  # (N_k, N_w, M, M)
    arpes_spectral_total_per_meV: np.ndarray  # (N_k, N_w)
    arpes_orbital_resolved_per_meV: np.ndarray  # (N_k, N_w, M)
    arpes_band_resolved_per_meV: np.ndarray  # (N_k, N_w, M)
    dos_total_per_meV_per_spin: np.ndarray  # (N_w,)
    optical_omegas_meV: np.ndarray | None  # (N_opt,)
    optical_conductivity: np.ndarray | None  # (D_opt, N_opt)
    optical_conductivity_unit: str
    dc_conductivity: np.ndarray | None  # (D_opt,)
    audit: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0


@dataclass
class DMFTRealFrequencyResult:
    """Thermodynamic-limit real-frequency local spectral function `A_loc(omega)` & self-energy from `EDDMFTResult`."""

    method_used: str
    lattice: str
    temperature_K: float
    U_meV: float
    mu_meV: float
    omegas_meV: np.ndarray  # (N_w,)
    eta_broadening_meV: float
    sigma_hartree_meV: float
    sigma_second_moment_meV2: float
    sigma_retarded_meV: np.ndarray  # (N_w,) complex128
    g_loc_dyson_retarded: np.ndarray  # (N_w,) complex128: lattice Hilbert transform with Sigma^R(w)
    spectral_A_loc_dyson_per_meV: np.ndarray  # (N_w,) float64: smooth thermodynamic-limit DOS
    spectral_A_loc_direct_per_meV: np.ndarray  # (N_w,) float64: direct continuation of G_loc(i*w_n)
    quasiparticle_weight_z_real_freq: float
    sum_rule_dyson: float
    sum_rule_direct: float
    dyson_vs_direct_l1_diff: float
    audit: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0


@dataclass
class BosonicRealFrequencySusceptibilityResult:
    """Real-frequency dissipative susceptibility `chi''(q, omega)` continued from Matsubara `X(q, i*Omega_m)`."""

    method_used: str
    omegas_meV: np.ndarray  # (N_w,)
    q_indices: List[Tuple[int, int]]
    q_points_frac: np.ndarray  # (N_q, 2)
    pair_trace_mode: str  # "total_density_trace" or "leading_eigenmode"
    chi_imag: np.ndarray  # (N_q, N_w) float64: chi''(q, omega)
    chi_real: np.ndarray  # (N_q, N_w) float64: chi'(q, omega)
    relaxation_density: np.ndarray  # (N_q, N_w) float64: B(q, w) = chi''(q, w) / (pi * w) >= 0
    low_freq_slope_per_meV2: np.ndarray  # (N_q,) float64: lim_{w->0} chi''(q, w) / w = pi * B(q, 0)
    static_chi_target: np.ndarray  # (N_q,)
    static_chi_measured: np.ndarray  # (N_q,)
    f_sum_c2_target: np.ndarray | None  # (N_q,) analytic C_2(q) when available
    f_sum_c2_measured: np.ndarray  # (N_q,) (1/pi) int w chi''(q, w) dw
    audit: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """Exact composite trapezoidal quadrature weights `w_l > 0` for strictly increasing 1D `x`."""
    n = int(x.size)
    if n < 2:
        raise ValueError("Real-frequency grid omegas_meV must have at least 2 points.")
    dx = np.diff(x)
    if np.any(dx <= 0.0):
        raise ValueError("Real-frequency grid omegas_meV must be strictly increasing.")
    w = np.empty(n, dtype=np.float64)
    w[0] = 0.5 * dx[0]
    w[-1] = 0.5 * dx[-1]
    if n > 2:
        w[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    return w


def _hilbert_retarded_from_density(omegas: np.ndarray, density: np.ndarray, eta_meV: float) -> np.ndarray:
    """Evaluates `F^R(w + i*eta) = int d_nu density(nu) / (w + i*eta - nu)` via exact piecewise-linear integration."""
    x = np.asarray(omegas, dtype=np.float64).reshape(-1)
    f = np.asarray(density, dtype=np.float64).reshape(-1)
    eta = max(1.0e-6, float(eta_meV))
    if x.size < 2:
        return np.zeros_like(x, dtype=np.complex128)
    dx = np.diff(x)  # (N-1,)
    slope = np.diff(f) / dx  # (N-1,)
    z = x[:, None] + 1j * eta  # (N, 1)
    z0 = z - x[:-1][None, :]  # (N, N-1)
    z1 = z - x[1:][None, :]   # (N, N-1)
    # Exact integral over [x_k, x_{k+1}]: (f_k + s_k*(z - x_k)) * ln((z - x_k)/(z - x_{k+1})) - s_k * dx_k
    log_ratio = np.log(z0) - np.log(z1)
    contrib = (f[:-1][None, :] + slope[None, :] * z0) * log_ratio - (slope * dx)[None, :]
    return np.sum(contrib, axis=1)


def _bosonic_real_part_from_relaxation(omegas: np.ndarray, b_relax: np.ndarray, eta_meV: float) -> np.ndarray:
    """
    Evaluates `chi^R(w + i*eta) = (1/pi) int d_nu chi''(nu) / (nu - (w + i*eta))`
    `= int d_nu [nu * B(nu)] / (nu - w - i*eta)` via exact piecewise-linear integration.
    """
    return -_hilbert_retarded_from_density(omegas, omegas * b_relax, eta_meV)


def compute_pick_causality_audit(
    matsubara_omegas_meV: Sequence[float] | np.ndarray,
    g_matsubara: Sequence[complex] | np.ndarray,
    *,
    norm_m0: float = 1.0,
    tol: float = 1.0e-11,
) -> Dict[str, Any]:
    """
    Evaluates the Nevanlinna-Pick causality matrix `P_{jk} = (1 - theta_j conj(theta_k)) / (1 - zeta_j conj(zeta_k))`
    for fermionic Matsubara data `G(i*omega_j)` (`omega_j > 0`, normalized by `norm_m0 > 0`).

    By Pick's theorem, an exact causal spectral representation `A(omega) >= 0` interpolating all `M`
    points exists if and only if `P` is positive semidefinite (`min_eigenvalue >= 0`).
    """
    wn = np.asarray(matsubara_omegas_meV, dtype=np.float64).reshape(-1)
    gv = np.asarray(g_matsubara, dtype=np.complex128).reshape(-1)
    if wn.size == 0 or wn.size != gv.size:
        raise ValueError("matsubara_omegas_meV and g_matsubara must be non-empty 1D arrays of equal length.")
    if np.any(wn <= 0.0):
        raise ValueError("Nevanlinna-Pick causality audit requires strictly positive fermionic Matsubara frequencies.")
    if not math.isfinite(float(norm_m0)) or float(norm_m0) <= 0.0:
        raise ValueError(f"norm_m0 must be finite and > 0, got {norm_m0!r}.")
    m0 = float(norm_m0)
    spectral_mass_lb = float(np.max(-wn * np.imag(gv)))
    consistent_m0 = bool(math.isfinite(spectral_mass_lb) and spectral_mass_lb <= m0 + abs(tol) * max(1.0, m0))

    # Dimensionless Herglotz function `h(z) = -G(z) / |G(i*w_0)|` has `Im h(i*w_n) >= 0`
    # and is strictly invariant under energy-unit rescaling `(wn, gv) -> (u*wn, gv/u)`!
    g_scale = max(1.0e-30, float(np.abs(gv[0])), float(np.max(np.abs(gv))))
    h_vals = -gv / g_scale
    im_violations = int(np.sum(np.imag(h_vals) < -abs(tol)))
    theta = (h_vals - 1j) / (h_vals + 1j)
    w_ref = math.sqrt(float(wn[0]) * float(wn[-1]))
    zeta = (wn - w_ref) / (wn + w_ref)  # real in (-1, 1) since z_j = i * wn_j and z_ref = i * w_ref!

    num = 1.0 - theta[:, None] * np.conj(theta[None, :])
    den = 1.0 - zeta[:, None] * zeta[None, :]
    pick = 0.5 * (num / den + np.conj((num / den).T))
    evals = np.linalg.eigvalsh(pick)
    min_ev = float(np.min(evals))

    # Determine maximal causal prefix `k = 1 .. M` whose leading `k x k` Pick block is PSD within `tol`
    max_pref = 0
    for k in range(1, int(wn.size) + 1):
        ev_k = float(np.min(np.linalg.eigvalsh(pick[:k, :k])))
        if ev_k >= -abs(tol):
            max_pref = k
        else:
            break

    return {
        "is_pick_causal": bool(min_ev >= -abs(tol) and im_violations == 0),
        "pick_min_eigenvalue": min_ev,
        "pick_max_eigenvalue": float(np.max(evals)),
        "max_causal_prefix": int(max_pref),
        "herglotz_sign_violations": im_violations,
        "max_disk_modulus": float(np.max(np.abs(theta))),
        "spectral_mass_lower_bound": spectral_mass_lb,
        "consistent_with_norm_m0": consistent_m0,
    }


# ============================================================================
# 2. Causal-Cone NNLS Projection (Denoising Pre-Filter for Nevanlinna & Padé)
# ============================================================================


def _build_real_stacked_kernel(
    matsubara_omegas: np.ndarray,
    real_omegas: np.ndarray,
    statistics: str,
) -> np.ndarray:
    """
    Constructs the `(2 * N_iw, N_w)` real-valued forward kernel `K` mapping spectral density
    `A(w_l)` (fermionic) or `B(w_l) = chi''(w_l)/(pi*w_l)` (bosonic) to `[Re F(i*w_n); Im F(i*w_n)]`
    (prior to multiplying by quadrature weights `dw_l`).
    """
    stat = str(statistics).strip().lower()
    n_iw = int(matsubara_omegas.size)
    n_w = int(real_omegas.size)
    if stat == "fermionic":
        # G(i*w_n) = int dw A(w) / (i*w_n - w) = int dw A(w) [ -w - i*w_n ] / (w_n^2 + w^2)
        denom = (matsubara_omegas[:, None] ** 2) + (real_omegas[None, :] ** 2)
        k_re = -real_omegas[None, :] / denom
        k_im = -matsubara_omegas[:, None] / denom
    elif stat == "bosonic":
        # X(i*W_m) = int dw B(w) * w / (w - i*W_m) = int dw B(w) [ w^2 + i*w*W_m ] / (w^2 + W_m^2), with K(0, w) == 1
        k_re = np.ones((n_iw, n_w), dtype=np.float64)
        k_im = np.zeros((n_iw, n_w), dtype=np.float64)
        nz = np.abs(matsubara_omegas) > 1.0e-15
        if np.any(nz):
            wm = matsubara_omegas[nz][:, None]
            w2 = real_omegas[None, :] ** 2
            den = w2 + (wm ** 2)
            k_re[nz] = w2 / den
            k_im[nz] = (real_omegas[None, :] * wm) / den
    else:
        raise ValueError(f"Unknown statistics {statistics!r}; expected 'fermionic' or 'bosonic'.")
    return np.vstack([k_re, k_im])


def _reconstruct_matsubara_from_density(
    matsubara_omegas: np.ndarray,
    real_omegas: np.ndarray,
    density: np.ndarray,
    statistics: str,
) -> np.ndarray:
    k_mat = _build_real_stacked_kernel(matsubara_omegas, real_omegas, statistics)
    w_quad = _trapezoid_weights(real_omegas)
    y_rec = k_mat @ (w_quad * density)
    n_iw = int(matsubara_omegas.size)
    return y_rec[:n_iw] + 1j * y_rec[n_iw:]


def _build_internal_causal_grid(wn_full: np.ndarray) -> np.ndarray:
    """
    Build an output-window-independent, energy-scale-invariant non-uniform real-frequency grid
    for causal-cone projection and adaptive Padé depth selection:
    dense near omega = 0 (step <= first positive Matsubara frequency w_0) and logarithmic out
    to 1.5 * max(wn_full), so long Matsubara sets retain full low-frequency spectral resolution.
    """
    w0 = float(wn_full[1]) if (wn_full.size > 1 and wn_full[0] <= 1.0e-12) else max(1.0e-30, float(wn_full[0]))
    w_max = max(1.5 * float(wn_full[-1]), 16.0 * w0)
    w_core = min(w_max, 60.0 * w0)
    pos_core = np.linspace(0.0, w_core, 91, dtype=np.float64)
    if w_max > 1.01 * w_core:
        pos_tail = np.geomspace(w_core, w_max, 70, dtype=np.float64)[1:]
        pos_all = np.concatenate([pos_core, pos_tail])
    else:
        pos_all = pos_core
    return np.concatenate([-pos_all[:0:-1], pos_all])


def project_onto_causal_cone(
    matsubara_omegas_meV: Sequence[float] | np.ndarray,
    matsubara_data: Sequence[complex] | np.ndarray,
    *,
    statistics: str = "fermionic",
    omegas_aux_meV: np.ndarray | None = None,
    sigma_err: Sequence[float] | np.ndarray | None = None,
    target_m0: float | None = None,
    tikhonov_reg: float = 1.0e-5,
    max_iter: int = 400,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Projects potentially noisy Matsubara data onto the exact causal cone (`A(w) >= 0` or `B(w) >= 0`,
    with optional sum rule `int A(w) dw = target_m0`) via Nesterov-accelerated projected gradient
    Tikhonov NNLS, returning `(causal_matsubara_data, omegas_aux, projected_density)`.
    """
    wn = np.asarray(matsubara_omegas_meV, dtype=np.float64).reshape(-1)
    gv = np.asarray(matsubara_data, dtype=np.complex128).reshape(-1)
    if omegas_aux_meV is None:
        w_span = max(8.0, min(40.0, 2.5 * float(np.max(wn))))
        w_aux = np.linspace(-w_span, +w_span, 301, dtype=np.float64)
    else:
        w_aux = np.asarray(omegas_aux_meV, dtype=np.float64).reshape(-1)

    dw = _trapezoid_weights(w_aux)
    k_raw = _build_real_stacked_kernel(wn, w_aux, statistics)
    y_vec = np.concatenate([np.real(gv), np.imag(gv)])

    se_2n = _normalize_sigma_err_2n(sigma_err, int(wn.size))
    if se_2n is not None:
        inv_s = 1.0 / np.maximum(1.0e-30, se_2n)
    else:
        scale_y = max(1.0e-30, float(np.linalg.norm(y_vec) / math.sqrt(max(1, y_vec.size))))
        inv_s = np.full(y_vec.size, 1.0 / scale_y, dtype=np.float64)

    # Solve for quadrature weights `x_l = dw_l * A(w_l) >= 0` (with optional simplex constraint `sum_l x_l = m0`)!
    a_mat = inv_s[:, None] * k_raw  # (2*N_iw, N_w)
    b_vec = inv_s * y_vec
    ata = a_mat.T @ a_mat
    reg = float(tikhonov_reg) * max(1.0e-12, float(np.trace(ata)) / float(w_aux.size))
    ata_reg = ata + reg * np.eye(w_aux.size, dtype=np.float64)
    atb = a_mat.T @ b_vec
    lip = max(1.0e-12, float(np.linalg.norm(ata_reg, ord=2)))
    step = 1.0 / lip

    m0_val: float | None = float(target_m0) if target_m0 is not None else None
    if m0_val is not None and m0_val <= 0.0:
        m0_val = None

    def _proj_constraint(v: np.ndarray) -> np.ndarray:
        if m0_val is None:
            return np.maximum(0.0, v)
        # Duchi et al. (2008) exact O(N log N) Euclidean projection onto simplex `{x >= 0, sum x = m0}`!
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - m0_val
        ind = np.arange(1, v.size + 1, dtype=np.float64)
        cond = u - cssv / ind > 0.0
        nz = np.where(cond)[0]
        rho = int(nz[-1]) if nz.size > 0 else 0
        theta = cssv[rho] / float(rho + 1)
        return np.maximum(0.0, v - theta)

    x_cur = _proj_constraint(np.full(w_aux.size, (m0_val or 1.0) / float(w_aux.size), dtype=np.float64))
    y_mom = x_cur.copy()
    t_nes = 1.0
    for _ in range(max(20, int(max_iter))):
        grad = ata_reg @ y_mom - atb
        x_nxt = _proj_constraint(y_mom - step * grad)
        if float(np.linalg.norm(x_nxt - x_cur)) <= 1.0e-11 * max(1.0, float(np.linalg.norm(x_nxt))):
            x_cur = x_nxt
            break
        t_nxt = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_nes * t_nes))
        y_mom = x_nxt + ((t_nes - 1.0) / t_nxt) * (x_nxt - x_cur)
        x_cur = x_nxt
        t_nes = t_nxt

    dens = x_cur / dw
    y_clean = k_raw @ x_cur
    n_iw = int(wn.size)
    g_clean = y_clean[:n_iw] + 1j * y_clean[n_iw:]
    return g_clean, w_aux, dens


# ============================================================================
# 3. 80-Digit Arbitrary-Precision Complex Helper (`decimal.Decimal`, Stdlib Only)
# ============================================================================


class _DecComplex:
    """Minimal 80-digit complex arithmetic over Python's stdlib `decimal.Decimal`."""

    __slots__ = ("re", "im")

    def __init__(self, re: decimal.Decimal, im: decimal.Decimal) -> None:
        self.re = re
        self.im = im

    @classmethod
    def from_complex(cls, z: complex) -> "_DecComplex":
        return cls(decimal.Decimal(repr(float(z.real))), decimal.Decimal(repr(float(z.imag))))

    def conj(self) -> "_DecComplex":
        return _DecComplex(self.re, -self.im)

    def abs_sq(self) -> decimal.Decimal:
        return self.re * self.re + self.im * self.im

    def __add__(self, o: "_DecComplex") -> "_DecComplex":
        return _DecComplex(self.re + o.re, self.im + o.im)

    def __sub__(self, o: "_DecComplex") -> "_DecComplex":
        return _DecComplex(self.re - o.re, self.im - o.im)

    def __mul__(self, o: "_DecComplex") -> "_DecComplex":
        return _DecComplex(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    def __truediv__(self, o: "_DecComplex") -> "_DecComplex":
        d = o.re * o.re + o.im * o.im
        return _DecComplex((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)

    def to_complex(self) -> complex:
        return complex(float(self.re), float(self.im))


# ============================================================================
# 4. Solver 1: Nevanlinna-Schur Causal Continuation (`continue_nevanlinna`)
# ============================================================================


def continue_nevanlinna(
    matsubara_omegas_meV: Sequence[float] | np.ndarray,
    g_matsubara: Sequence[complex] | np.ndarray,
    omegas_meV: Sequence[float] | np.ndarray,
    *,
    eta_meV: float | None = None,
    norm_m0: float = 1.0,
    max_matsubara_nodes: int = 26,
    project_noisy: bool = True,
    sigma_err: Sequence[float] | np.ndarray | None = None,
    decimal_prec: int = 80,
) -> AnalyticContinuationResult:
    """
    Performs strictly causal Nevanlinna-Schur analytic continuation (Fei, Yeh & Gull, PRL 126, 056402)
    in 80-digit `decimal.Decimal` arithmetic, guaranteeing `Im G^R(omega + i*eta) < 0` and `A(omega) >= 0`.
    """
    t0 = time.perf_counter()
    wn_full = np.asarray(matsubara_omegas_meV, dtype=np.float64).reshape(-1)
    gv_full = np.asarray(g_matsubara, dtype=np.complex128).reshape(-1)
    w_real = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
    dw_quad = _trapezoid_weights(w_real)
    m0 = max(1.0e-15, float(norm_m0))

    raw_pick = compute_pick_causality_audit(wn_full, gv_full, norm_m0=m0, tol=1.0e-11)
    se_2n = _normalize_sigma_err_2n(sigma_err, int(wn_full.size))
    warnings_list: List[str] = []
    projected = False
    gv_work = gv_full.copy()

    if (se_2n is not None and project_noisy) or (
        not raw_pick["is_pick_causal"] and raw_pick["max_causal_prefix"] < min(6, int(wn_full.size))
    ):
        if project_noisy:
            projected = True
            w_int_nev = _build_internal_causal_grid(wn_full)
            gv_work, _, _ = project_onto_causal_cone(
                wn_full,
                gv_full,
                statistics="fermionic",
                omegas_aux_meV=w_int_nev,
                sigma_err=se_2n,
                target_m0=m0,
            )
            warnings_list.append(
                f"Raw Matsubara data failed Pick PSD check (min_eig={raw_pick['pick_min_eigenvalue']:.3e}); "
                "projected onto causal Nevanlinna cone prior to Schur interpolation."
            )
        else:
            warnings_list.append(
                f"Raw Matsubara data violates Pick causality (min_eig={raw_pick['pick_min_eigenvalue']:.3e}, "
                f"prefix={raw_pick['max_causal_prefix']}); truncating Schur cascade at causal prefix."
            )

    n_use = min(int(wn_full.size), max(2, int(max_matsubara_nodes)))
    wn_sub = wn_full[:n_use]
    gv_sub = gv_work[:n_use]

    if eta_meV is None:
        dw_med = float(np.median(np.diff(w_real)))
        eta_val = max(1.5 * dw_med, 0.35 * float(wn_full[0]))
    else:
        eta_val = max(1.0e-5, float(eta_meV))

    with decimal.localcontext() as ctx:
        ctx.prec = max(50, int(decimal_prec))
        d_zero = decimal.Decimal(0)
        d_one = decimal.Decimal(1)
        c_one = _DecComplex(d_one, d_zero)
        c_i = _DecComplex(d_zero, d_one)
        d_m0 = decimal.Decimal(repr(m0))
        contractive_lim = d_one - decimal.Decimal("1e-16")

        z_nodes = [_DecComplex(d_zero, decimal.Decimal(repr(float(w)))) for w in wn_sub]
        theta_tab: List[_DecComplex] = []
        for g_c in gv_sub:
            # h(z) = -G(z) / m0, theta(z) = (h(z) - i) / (h(z) + i)
            h_c = _DecComplex(
                -decimal.Decimal(repr(float(g_c.real))) / d_m0,
                -decimal.Decimal(repr(float(g_c.imag))) / d_m0,
            )
            theta_tab.append((h_c - c_i) / (h_c + c_i))

        # Iterative Schur table extraction:
        # At step `k`, `phi_k = theta_k(z_k)` must satisfy `|phi_k| < 1`.
        # For `j > k`:
        #   bl_kj(z_j) = (z_j - z_k) / (z_j - conj(z_k))
        #   theta_{k+1}(z_j) = [ (theta_k(z_j) - phi_k) / (1 - conj(phi_k) theta_k(z_j)) ] / bl_kj(z_j)
        phis: List[_DecComplex] = []
        z_used: List[_DecComplex] = []
        cur_vals = list(theta_tab)
        th_terminal = _DecComplex(d_zero, d_zero)
        for k in range(n_use):
            pk = cur_vals[k]
            pk_sq = pk.abs_sq()
            if pk_sq >= contractive_lim * contractive_lim:
                # Finite-pole Pick-causal function attains the unit circle boundary |theta_M| = 1:
                # by the Maximum Modulus Principle, theta_M(z) is identically the unimodular constant pk / |pk|.
                if pk_sq <= decimal.Decimal("1.0001") and (
                    bool(raw_pick["is_pick_causal"]) or projected or abs(pk_sq - d_one) <= decimal.Decimal("1e-6")
                ):
                    r_pk = pk_sq.sqrt()
                    th_terminal = _DecComplex(pk.re / r_pk, pk.im / r_pk)
                break
            phis.append(pk)
            zk = z_nodes[k]
            z_used.append(zk)
            zk_conj = zk.conj()
            pk_conj = pk.conj()
            nxt_vals = list(cur_vals)
            valid_step = True
            for j in range(k + 1, n_use):
                zj = z_nodes[j]
                bl = (zj - zk) / (zj - zk_conj)
                num = cur_vals[j] - pk
                den = c_one - pk_conj * cur_vals[j]
                if den.abs_sq() <= decimal.Decimal("1e-60"):
                    valid_step = False
                    break
                nxt_vals[j] = (num / den) / bl
            if not valid_step:
                phis.pop()
                z_used.pop()
                break
            cur_vals = nxt_vals

        m_schur = len(phis)
        if m_schur == 0:
            raise RuntimeError("Nevanlinna Schur cascade yielded 0 contractive nodes; input has Im G(i*w_0) >= 0.")
        if m_schur < n_use and th_terminal.abs_sq() == d_zero:
            warnings_list.append(
                f"Nevanlinna Schur cascade truncated at {m_schur}/{n_use} nodes due to ill-conditioning or "
                "floating-point rounding near the Pick boundary; real-axis output may be sensitive to input precision."
            )
        elif not projected and float(raw_pick["pick_min_eigenvalue"]) <= 1.0e-12 * max(1.0, float(np.max(np.abs(gv_full)))):
            warnings_list.append(
                f"Pick matrix is numerically near-singular (min_eig={raw_pick['pick_min_eigenvalue']:.3e}); "
                "high-order Nevanlinna continuation can be sensitive to machine-precision input rounding."
            )

        # Evaluate backward Mobius recurrence with Hardy-center boundary `theta_{m_schur}(z) == th_terminal`
        # at every real-frequency point `z = omega + i * eta_val`!
        d_eta = decimal.Decimal(repr(eta_val))
        g_ret = np.empty(w_real.size, dtype=np.complex128)
        phis_conj = [p.conj() for p in phis]
        z_used_conj = [z.conj() for z in z_used]

        for iw, w_v in enumerate(w_real):
            z_ev = _DecComplex(decimal.Decimal(repr(float(w_v))), d_eta)
            th = th_terminal
            for k in range(m_schur - 1, -1, -1):
                bl = (z_ev - z_used[k]) / (z_ev - z_used_conj[k])
                bt = bl * th
                th = (bt + phis[k]) / (c_one + phis_conj[k] * bt)
            # Invert Cayley map: h(z) = i * (1 + theta) / (1 - theta), G^R(z) = -m0 * h(z)
            h_ev = c_i * ((c_one + th) / (c_one - th))
            g_ev = _DecComplex(-d_m0 * h_ev.re, -d_m0 * h_ev.im)
            g_ret[iw] = g_ev.to_complex()

    a_raw = (-1.0 / math.pi) * np.imag(g_ret)
    a_spec = np.maximum(0.0, a_raw)
    m0_raw = float(np.sum(dw_quad * a_raw))
    m0_meas = float(np.sum(dw_quad * a_spec))
    # Analytic Lorentzian finite-window tail estimate for diagnostic transparency
    w_lim = max(1.0e-6, min(abs(float(w_real[0])), abs(float(w_real[-1]))))
    lorentz_capture = (2.0 / math.pi) * math.atan(w_lim / eta_val)
    m2_meas = float(np.sum(dw_quad * (w_real ** 2) * a_spec))

    g_rec = _reconstruct_matsubara_from_density(wn_full, w_real, a_spec, "fermionic")
    res_abs = np.abs(g_rec - gv_full)

    audit = {
        "pick_causal": bool(raw_pick["is_pick_causal"]),
        "pick_min_eigenvalue": float(raw_pick["pick_min_eigenvalue"]),
        "pick_prefix_used": int(m_schur),
        "causal_projection_applied": projected,
        "eta_broadening_meV": eta_val,
        "lorentzian_window_capture_fraction": lorentz_capture,
        "spectral_min_value": float(np.min((-1.0 / math.pi) * np.imag(g_ret))),
        "strictly_causal_spectrum": bool(np.min((-1.0 / math.pi) * np.imag(g_ret)) >= -1.0e-14),
        "matsubara_max_abs_residual": float(np.max(res_abs)),
        "matsubara_rms_residual": float(math.sqrt(float(np.mean(res_abs ** 2)))),
        # Audited on the RAW interpolant (before the max(0, A) used for the returned spectrum).
        "sum_rule_rel_error": abs(m0_raw - m0 * lorentz_capture) / m0,
        "sum_rule_rel_error_after_clip": abs(m0_meas - m0 * lorentz_capture) / m0,
        "warnings": warnings_list,
    }

    return AnalyticContinuationResult(
        method_used="nevanlinna",
        statistics="fermionic",
        omegas_meV=w_real.copy(),
        matsubara_omegas_meV=wn_full.copy(),
        matsubara_input=gv_full.copy(),
        matsubara_reconstructed=g_rec,
        retarded_function=g_ret,
        spectral_density=a_spec,
        bosonic_relaxation_density=None,
        spectral_uncertainty=None,
        zero_moment_target=m0,
        zero_moment_measured=m0_meas,
        second_moment_measured=m2_meas,
        causality_audit=audit,
        elapsed_s=time.perf_counter() - t0,
    )


# ============================================================================
# 5. Solver 2: Bryan Singular-Space Maximum Entropy (`continue_maxent`)
# ============================================================================


def _build_default_model(
    omegas: np.ndarray,
    dw: np.ndarray,
    target_m0: float,
    width_meV: float,
    center_meV: float = 0.0,
    shape: str = "gaussian",
    symmetric: bool = False,
) -> np.ndarray:
    sig = max(1.0e-30, float(width_meV))
    x = (omegas - (0.0 if symmetric else float(center_meV))) / sig
    if str(shape).strip().lower() == "lorentzian":
        raw = 1.0 / (1.0 + x * x)
    elif str(shape).strip().lower() == "flat":
        raw = np.ones_like(omegas)
    else:
        raw = np.exp(-0.5 * np.minimum(120.0, x * x)) + 1.0e-8
    if symmetric:
        raw = 0.5 * (raw + raw[::-1]) if np.allclose(omegas, -omegas[::-1], atol=1.0e-12) else raw
    z = max(1.0e-30, float(np.sum(dw * raw)))
    return (float(target_m0) / z) * raw


def _normalize_sigma_err_2n(sigma_err: Any, n_iw: int) -> np.ndarray | None:
    """
    Normalizes ``sigma_err`` (``None``, scalar, length-1, length-``n_iw``, or length-``2*n_iw``)
    into a strictly positive ``(2 * n_iw,)`` float64 vector ``[sigma(Re G_n); sigma(Im G_n)]``
    (or ``None`` if ``sigma_err is None``), shared across MaxEnt, Padé, Nevanlinna, and dispatchers.
    """
    if sigma_err is None:
        return None
    if isinstance(sigma_err, (float, int, np.floating, np.integer)):
        val = float(sigma_err)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"sigma_err must be finite and strictly positive, got {sigma_err!r}.")
        return np.full(2 * n_iw, max(1.0e-30, val), dtype=np.float64)
    se_arr = np.asarray(sigma_err, dtype=np.float64).reshape(-1)
    if se_arr.size == 0 or not np.all(np.isfinite(se_arr)) or np.any(se_arr <= 0.0):
        raise ValueError("sigma_err entries must be finite and strictly positive.")
    if se_arr.size == 1:
        return np.full(2 * n_iw, max(1.0e-30, float(se_arr[0])), dtype=np.float64)
    if se_arr.size == n_iw:
        return np.maximum(1.0e-30, np.concatenate([se_arr, se_arr]))
    if se_arr.size == 2 * n_iw:
        return np.maximum(1.0e-30, se_arr.copy())
    raise ValueError(f"sigma_err length must be 1, {n_iw}, or {2 * n_iw} (got {se_arr.size}).")


def _matsubara_sigma_vector(gv: np.ndarray, sigma_err: Any, n_iw: int) -> np.ndarray:
    """`(2 n_iw,)` error vector `[sigma(Re G_n); sigma(Im G_n)]` used by MaxEnt."""
    se_2n = _normalize_sigma_err_2n(sigma_err, n_iw)
    if se_2n is not None:
        return se_2n
    gv_scale = max(1.0e-30, float(np.max(np.abs(gv))))
    # Default precision floor for deterministic Matsubara inputs (ED, DMFT, FLEX)
    s_val = max(1.0e-30, 1.5e-6 * gv_scale)
    return np.full(2 * n_iw, s_val, dtype=np.float64)


def _first_moment_from_matsubara_tail(
    wn: np.ndarray, re_g: np.ndarray, se_re: np.ndarray, m0: float, w_abs_max: float
) -> float:
    """
    `<w> = m1 / m0` from a `1 / sigma^2`-weighted least-squares fit of `Re G(i w_n) = -m1 / w_n^2 + m3 / w_n^4`
    over the asymptotic tail (`w_n >= 2 max|w|`, at least 4 points). Returns 0.0 when `|m1|` is not
    resolved above twice its fit error, so noise cannot shift the default model.
    """
    mask = wn >= 2.0 * w_abs_max
    if int(np.sum(mask)) < 4:
        mask = np.zeros(wn.size, dtype=bool)
        mask[-max(4, wn.size // 3) :] = True
    if int(np.sum(mask)) < 3:
        return 0.0
    w_t = wn[mask]
    sig = np.maximum(1.0e-30, se_re[mask])
    design = np.column_stack([-1.0 / w_t**2, 1.0 / w_t**4]) / sig[:, None]
    rhs = re_g[mask] / sig
    coef, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    try:
        cov = np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError:
        return 0.0
    m1, s_m1 = float(coef[0]), float(math.sqrt(max(0.0, cov[0, 0])))
    if not math.isfinite(m1) or abs(m1) < 2.0 * s_m1:
        return 0.0
    return m1 / max(1.0e-12, m0)


def continue_maxent(
    matsubara_omegas_meV: Sequence[float] | np.ndarray,
    matsubara_data: Sequence[complex] | np.ndarray,
    omegas_meV: Sequence[float] | np.ndarray,
    *,
    statistics: str = "fermionic",
    sigma_err: Sequence[float] | np.ndarray | float | None = None,
    norm_m0: float | None = None,
    enforce_sum_rule: bool = True,
    alpha_criterion: str = "bryan",  # "bryan", "classic", or "chi2kink"
    default_model: np.ndarray | str = "gaussian",
    default_width_meV: float | None = None,
    eta_retarded_meV: float | None = None,
    svd_tol: float = 1.0e-12,
    n_alpha: int = 56,
    alpha_min: float = 1.0e-8,
    alpha_max: float = 1.0e4,
) -> AnalyticContinuationResult:
    """
    Bryan (1990) singular-space Maximum Entropy analytic continuation for **fermionic** (`A(omega) >= 0`)
    and **bosonic** (`B(omega) = chi''(omega) / (pi * omega) >= 0`) Matsubara functions.
    """
    t0 = time.perf_counter()
    stat = str(statistics).strip().lower()
    if stat not in ("fermionic", "bosonic"):
        raise ValueError(f"Unsupported statistics {statistics!r}; expected 'fermionic' or 'bosonic'.")
    crit = str(alpha_criterion).strip().lower()
    if crit not in ("bryan", "classic", "chi2kink"):
        raise ValueError(f"Unsupported alpha_criterion {alpha_criterion!r}; expected 'bryan', 'classic', or 'chi2kink'.")

    wn = np.asarray(matsubara_omegas_meV, dtype=np.float64).reshape(-1)
    gv = np.asarray(matsubara_data, dtype=np.complex128).reshape(-1)
    w_real = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
    dw = _trapezoid_weights(w_real)
    n_iw = int(wn.size)
    n_w = int(w_real.size)

    maxent_warnings: List[str] = []
    eff_enforce_sum_rule = bool(enforce_sum_rule)
    if stat == "fermionic":
        if np.any(wn <= 0.0):
            raise ValueError("Fermionic MaxEnt requires positive Matsubara frequencies omega_n > 0.")
        m0 = 1.0 if norm_m0 is None else float(norm_m0)
        # Default-model centre = first moment `<w> = m1 / m0`, from a weighted fit of the tail
        # `Re G(i w_n) = -m1 / w_n^2 + m3 / w_n^4`. The former one-point estimate `-w_N^2 Re G(i w_N)` multiplied
        # the noise by `w_N^2` (x 2.7e5 for 32 frequencies at 25 K) and pinned the centre to the window edge.
        se_re = _matsubara_sigma_vector(gv, sigma_err, n_iw)[:n_iw]
        c_est = _first_moment_from_matsubara_tail(wn, np.real(gv), se_re, m0, float(np.max(np.abs(w_real))))
        c_est = max(float(w_real[0]) * 0.5, min(float(w_real[-1]) * 0.5, c_est))
    else:
        if np.any(wn < -1.0e-15):
            raise ValueError("Bosonic MaxEnt requires non-negative Matsubara frequencies Omega_m >= 0.")
        if norm_m0 is not None:
            m0 = float(norm_m0)
        elif abs(float(wn[0])) <= 1.0e-14:
            m0 = max(1.0e-30, float(np.real(gv[0])))
        else:
            # Omega = 0 was not provided: extrapolate chi(0) from lowest positive frequencies for default-model scale
            # and do NOT clamp the sum rule to chi(i*Omega_1)!
            x0 = max(1.0e-30, float(np.real(gv[0])))
            if wn.size >= 2 and float(np.real(gv[1])) > 1.0e-30 and float(np.real(gv[0])) > float(np.real(gv[1])):
                w0_s, w1_s = float(wn[0]), float(wn[1])
                y0_inv, y1_inv = 1.0 / float(np.real(gv[0])), 1.0 / float(np.real(gv[1]))
                slope_w = (y1_inv - y0_inv) / max(1.0e-15, w1_s - w0_s)
                y_at_0_inv = y0_inv - slope_w * w0_s
                m0 = max(x0, 1.0 / y_at_0_inv) if y_at_0_inv > 1.0e-30 else x0
            else:
                m0 = x0
            eff_enforce_sum_rule = False
            maxent_warnings.append(
                "Bosonic Matsubara input omits Omega=0 without norm_m0; static sum rule chi(0) was not pinned to chi(i*Omega_1)."
            )
        c_est = 0.0
    m0 = max(1.0e-30, m0)

    se_vec = _matsubara_sigma_vector(gv, sigma_err, n_iw)

    if isinstance(default_model, np.ndarray):
        d_mod = np.maximum(1.0e-16, np.asarray(default_model, dtype=np.float64).reshape(n_w))
        d_mod *= m0 / max(1.0e-30, float(np.sum(dw * d_mod)))
    else:
        w_span = 0.25 * float(w_real[-1] - w_real[0])
        w0_scale_me = float(wn[1]) if (wn.size > 1 and wn[0] <= 1.0e-12) else max(1.0e-30, float(wn[0]))
        wid = float(default_width_meV) if default_width_meV is not None else max(1.0e-30, w_span, 2.0 * w0_scale_me)
        d_mod = _build_default_model(
            w_real,
            dw,
            target_m0=m0,
            width_meV=wid,
            center_meV=c_est,
            shape=str(default_model),
            symmetric=(stat == "bosonic" and float(np.max(np.abs(np.imag(gv)))) <= 1.0e-10 * float(np.max(np.abs(gv)) + 1.0)),
        )

    k_raw = _build_real_stacked_kernel(wn, w_real, stat)
    y_raw = np.concatenate([np.real(gv), np.imag(gv)])
    inv_se = 1.0 / se_vec
    k_white = inv_se[:, None] * k_raw  # (2*N_iw, N_w)
    y_white = inv_se * y_raw

    # Thin SVD of `K_white^T = U_k * diag(sv) * V_k^T`
    u_full, sv_full, vt_full = np.linalg.svd(k_white.T, full_matrices=False)
    keep = sv_full > (float(svd_tol) * max(1.0e-30, float(sv_full[0])))
    s_rank = max(1, int(np.sum(keep)))
    u_k = u_full[:, :s_rank]  # (N_w, s_rank)
    sv = sv_full[:s_rank]  # (s_rank,)
    v_k = vt_full[:s_rank, :].T  # (2*N_iw, s_rank)

    # Augment basis with constant vector `1` if `enforce_sum_rule` is active so exact normalization
    # `sum_l dw_l a_l = m0` lives strictly inside the exponential subspace `ln(a/d) = U_b * u`!
    if eff_enforce_sum_rule:
        one_col = np.ones((n_w, 1), dtype=np.float64) / math.sqrt(float(n_w))
        u_aug, _ = np.linalg.qr(np.hstack([u_k, one_col]), mode="reduced")
        # Map `K_white^T = U_aug * B_mat * V_k^T`, where `B_mat = U_aug^T @ U_k @ diag(sv)` (`s_b x s_rank`)
        u_basis = u_aug
        b_mat = (u_basis.T @ u_k) * sv[None, :]  # (s_b, s_rank)
    else:
        u_basis = u_k
        b_mat = np.diag(sv)
    s_b = int(u_basis.shape[1])
    bb_t = b_mat @ b_mat.T  # (s_b, s_b) symmetric PSD (`K_white^T K_white` restricted to `U_basis`!)
    b_vt_y = b_mat @ (v_k.T @ y_white)  # `U_basis^T @ K_white^T @ y_white`

    gv_scale_me = max(1.0e-30, float(np.max(np.abs(gv))))
    w_sum_sigma = max(1.0e-4, float(np.min(se_vec)) / gv_scale_me) * m0
    c_one_u = np.sum(u_basis, axis=0)  # `U_basis^T @ 1` (exact gradient of `sum(dw * a) = 1^T wa` w.r.t. `wa`!)

    alphas = np.geomspace(float(alpha_max), float(alpha_min), max(12, int(n_alpha)))
    u_vec = np.zeros(s_b, dtype=np.float64)

    a_list: List[np.ndarray] = []
    chi2_list: List[float] = []
    ent_list: List[float] = []
    log_prob_list: List[float] = []
    classic_diff_list: List[float] = []
    post_var_list: List[np.ndarray] = []
    conv_list: List[bool] = []

    for alpha in alphas:
        al = float(alpha)
        converged_al = False
        mu_lm = 0.0

        def _eval_obj(u_cand: np.ndarray) -> float:
            lr = np.clip(u_basis @ u_cand, -500.0, 80.0)
            ac = d_mod * np.exp(lr)
            wac = dw * ac
            rw = k_white @ wac - y_white
            c2 = 0.5 * float(np.dot(rw, rw))
            if eff_enforce_sum_rule:
                c2 += 0.5 * (((float(np.sum(wac)) - m0) / w_sum_sigma) ** 2)
            sj = float(np.sum(wac * lr - dw * (ac - d_mod)))  # = -S_SJ >= 0
            return c2 + al * sj

        f_cur = _eval_obj(u_vec)
        # Bryan (1990) Levenberg-Marquardt damped Newton solve of `F_alpha(a(u)) = 0` in `R^{s_b}`!
        # Convergence is checked via the dimensionless Newton decrement `0.5 * (-grad_Q . du)`
        # (independent of data weight scaling `1 / sigma_err^2` and energy units).
        for _it in range(300):
            log_ratio = np.clip(u_basis @ u_vec, -500.0, 80.0)
            a_cur = d_mod * np.exp(log_ratio)
            wa = dw * a_cur  # quadrature-weighted spectrum
            kw_wa = k_white @ wa
            res_w = kw_wa - y_white

            g_u = b_mat @ (v_k.T @ res_w) + al * u_vec
            m_u = (u_basis.T * wa[None, :]) @ u_basis  # `U_basis^T diag(dw * a) U_basis` (SPD `s_b x s_b`)
            jac_base = bb_t @ m_u
            if eff_enforce_sum_rule:
                sr_diff = float(np.sum(wa) - m0)
                inv_v0 = 1.0 / (w_sum_sigma * w_sum_sigma)
                c_wa = u_basis.T @ wa  # `M(u) @ c_one_u`
                g_u = g_u + (inv_v0 * sr_diff) * c_one_u
                jac_base = jac_base + inv_v0 * np.outer(c_one_u, c_wa)

            grad_q = m_u @ g_u  # exact gradient of Q(u) = 0.5*chi^2 - alpha*S_SJ
            gnorm = float(np.linalg.norm(g_u))
            if gnorm <= 1.0e-12 * max(1.0, al):
                converged_al = True
                break

            # Evaluate undamped Newton decrement `0.5 * lambda^2 = 0.5 * (-grad_Q . du_newton)`
            jac_undamped = jac_base + al * np.eye(s_b, dtype=np.float64)
            try:
                du_undamped = -np.linalg.solve(jac_undamped, g_u)
                newton_dec = max(0.0, -0.5 * float(np.dot(grad_q, du_undamped)))
            except np.linalg.LinAlgError:
                du_undamped = None
                newton_dec = float("inf")

            if newton_dec <= 1.0e-4:
                converged_al = True
                break

            accepted = False
            for _lm_it in range(20):
                if _lm_it == 0 and mu_lm == 0.0 and du_undamped is not None:
                    du = du_undamped.copy()
                else:
                    jac_u = jac_base + (al + mu_lm) * np.eye(s_b, dtype=np.float64)
                    try:
                        du = -np.linalg.solve(jac_u, g_u)
                    except np.linalg.LinAlgError:
                        du = -np.linalg.lstsq(jac_u + 1.0e-8 * np.eye(s_b, dtype=np.float64), g_u, rcond=None)[0]

                max_pos_du = float(np.max(u_basis @ du))
                if max_pos_du > 3.0:
                    du *= 3.0 / max_pos_du

                f_try = _eval_obj(u_vec + du)
                if f_try <= f_cur + 1.0e-12 * max(1.0, abs(f_cur)):
                    df = abs(f_cur - f_try)
                    u_vec = u_vec + du
                    f_cur = f_try
                    mu_lm = 0.0 if mu_lm <= 1.0e-4 * max(1.0, al) else 0.1 * mu_lm
                    accepted = True
                    if df <= 1.0e-8 and newton_dec <= 1.0e-3:
                        converged_al = True
                    break
                mu_lm = max(
                    1.0e-3 * max(1.0, al),
                    5.0 * mu_lm if mu_lm > 0.0 else 1.0e-2 * max(1.0, float(np.trace(jac_base)) / max(1, s_b)),
                )

            if converged_al or not accepted:
                if not converged_al:
                    converged_al = bool(newton_dec <= 1.0e-3)
                break

        lr_f = np.clip(u_basis @ u_vec, -500.0, 80.0)
        a_sol = d_mod * np.exp(lr_f)
        if eff_enforce_sum_rule:
            a_sol *= m0 / max(1.0e-30, float(np.sum(dw * a_sol)))
        wa_sol = dw * a_sol
        rw_sol = k_white @ wa_sol - y_white
        chi2_val = float(np.dot(rw_sol, rw_sol))
        s_sj = -float(np.sum(wa_sol * np.log(np.maximum(1.0e-300, a_sol / d_mod)) - dw * (a_sol - d_mod)))

        # Symmetric Bayesian curvature matrix `Lambda = M^{1/2} (B B^T) M^{1/2}`
        m_sol = 0.5 * ((u_basis.T * wa_sol[None, :]) @ u_basis)
        m_sol = m_sol + m_sol.T
        ev_m, ec_m = np.linalg.eigh(m_sol)
        m_half = (ec_m * np.sqrt(np.maximum(1.0e-30, ev_m))[None, :]) @ ec_m.T
        k_eff = bb_t
        if eff_enforce_sum_rule:
            k_eff = k_eff + (1.0 / (w_sum_sigma * w_sum_sigma)) * np.outer(c_one_u, c_one_u)
        lam_mat = m_half @ k_eff @ m_half
        lam_ev = np.maximum(0.0, np.linalg.eigvalsh(0.5 * (lam_mat + lam_mat.T)))

        n_good = float(np.sum(lam_ev / (al + lam_ev)))
        classic_diff = abs(n_good - (-2.0 * al * s_sj))
        log_det = 0.5 * float(np.sum(np.log(1.0 + lam_ev / al)))
        # Jeffreys measure `d alpha / alpha = d(ln alpha)` is applied in the Bryan integral over `ln alpha` below.
        log_p = -0.5 * chi2_val + al * s_sj - log_det

        # Pointwise posterior diagonal variance `Var(a_l | alpha) ~ a_l^2 [U_basis (B B^T M + alpha I)^{-1} M?`
        # Using symmetric precision in `delta u`: `Cov(delta a) = diag(a) U M^{-1/2} (Lambda + alpha I)^{-1} alpha?`
        # Wait: Hessian of `-ln P(a | y, alpha) = (1/2) chi^2 - alpha S` wrt `a` is `W_dw K_w^T K_w W_dw + alpha diag(dw / a)`;
        # in `u`-space `a(u) = d exp(U u)`, `d^2 (-ln P) / du^2 = M (B B^T) M + alpha M`!
        hess_u = m_sol @ k_eff @ m_sol + al * m_sol + 1.0e-14 * np.eye(s_b)
        try:
            cov_u = np.linalg.inv(0.5 * (hess_u + hess_u.T))
            var_log_a = np.maximum(0.0, np.sum((u_basis @ cov_u) * u_basis, axis=1))
        except np.linalg.LinAlgError:
            var_log_a = np.zeros(n_w, dtype=np.float64)

        a_list.append(a_sol)
        chi2_list.append(chi2_val)
        ent_list.append(s_sj)
        log_prob_list.append(log_p)
        classic_diff_list.append(classic_diff)
        post_var_list.append((a_sol ** 2) * np.minimum(4.0, var_log_a))
        conv_list.append(converged_al)

    a_stack = np.stack(a_list, axis=0)  # (N_a, N_w)
    chi2_arr = np.asarray(chi2_list, dtype=np.float64)
    lp_arr = np.asarray(log_prob_list, dtype=np.float64)

    if crit == "classic":
        idx_sel = int(np.argmin(np.asarray(classic_diff_list)))
        dens_out = a_stack[idx_sel].copy()
        alpha_sel = float(alphas[idx_sel])
        chi2_sel = float(chi2_arr[idx_sel])
        unc_out = np.sqrt(np.maximum(0.0, post_var_list[idx_sel]))
    elif crit == "chi2kink":
        # Maximum curvature of `(log10 alpha, log10(chi2 + 1e-16))` L-curve
        lx = np.log10(alphas)
        ly = np.log10(np.maximum(1.0e-16, chi2_arr))
        dx1 = np.gradient(lx)
        dy1 = np.gradient(ly)
        dx2 = np.gradient(dx1)
        dy2 = np.gradient(dy1)
        curv = (dx1 * dy2 - dy1 * dx2) / np.maximum(1.0e-15, (dx1 * dx1 + dy1 * dy1) ** 1.5)
        # Note `lx` decreases (`alpha_max -> alpha_min`), so `dx1 < 0`: elbow turning upward has maximal `|curv|`
        # among points where `chi2` has dropped near its plateau (`chi2 <= 10 * min(chi2) + 2*N_iw`).
        cand = np.where(chi2_arr <= max(4.0 * float(n_iw), 8.0 * float(np.min(chi2_arr))))[0]
        if cand.size >= 3:
            sub_c = cand[(cand > 0) & (cand < alphas.size - 1)]
            idx_sel = int(sub_c[int(np.argmax(np.abs(curv[sub_c])))]) if sub_c.size > 0 else int(cand[0])
        else:
            idx_sel = int(np.argmax(np.abs(curv[1:-1])) + 1)
        dens_out = a_stack[idx_sel].copy()
        alpha_sel = float(alphas[idx_sel])
        chi2_sel = float(chi2_arr[idx_sel])
        unc_out = np.sqrt(np.maximum(0.0, post_var_list[idx_sel]))
    else:
        # Bryan posterior expectation over `log(alpha)` (`d alpha / alpha` Jeffreys measure already in `lp_arr`!)
        d_lna = np.abs(np.gradient(np.log(alphas)))
        lp_shift = lp_arr + np.log(np.maximum(1.0e-30, d_lna))
        w_post = np.exp(np.maximum(-700.0, lp_shift - float(np.max(lp_shift))))
        w_post /= max(1.0e-300, float(np.sum(w_post)))
        dens_out = np.sum(w_post[:, None] * a_stack, axis=0)
        if eff_enforce_sum_rule:
            dens_out *= m0 / max(1.0e-30, float(np.sum(dw * dens_out)))
        alpha_sel = float(math.exp(float(np.sum(w_post * np.log(alphas)))))
        chi2_sel = float(np.sum(w_post * chi2_arr))
        var_within = np.sum(w_post[:, None] * np.stack(post_var_list, axis=0), axis=0)
        var_between = np.sum(w_post[:, None] * ((a_stack - dens_out[None, :]) ** 2), axis=0)
        unc_out = np.sqrt(np.maximum(0.0, var_within + var_between))

    eta_r = (
        float(eta_retarded_meV)
        if eta_retarded_meV is not None
        else max(1.5 * float(np.median(np.diff(w_real))), 1.0e-3)
    )
    g_rec = _reconstruct_matsubara_from_density(wn, w_real, dens_out, stat)
    res_abs = np.abs(g_rec - gv)
    m0_meas = float(np.sum(dw * dens_out))
    m2_meas = float(np.sum(dw * (w_real ** 2) * dens_out))

    if stat == "fermionic":
        ret_fn = _hilbert_retarded_from_density(w_real, dens_out, eta_r)
        spec_out = dens_out
        bos_rel: np.ndarray | None = None
        pick_d = compute_pick_causality_audit(wn, gv, norm_m0=m0)
        pick_causal: bool | None = bool(pick_d["is_pick_causal"])
        pick_min_ev: float | None = float(pick_d["pick_min_eigenvalue"])
    else:
        bos_rel = dens_out
        spec_out = math.pi * w_real * bos_rel  # chi''(w) = pi * w * B(w)
        ret_fn = _bosonic_real_part_from_relaxation(w_real, bos_rel, eta_r)
        # Ensure exact Im chi^R == chi'' on the grid
        ret_fn = np.real(ret_fn) + 1j * spec_out
        pick_causal = None
        pick_min_ev = None

    audit = {
        "pick_causal": pick_causal,
        "pick_min_eigenvalue": pick_min_ev,
        "singular_space_rank": int(s_rank),
        "alpha_criterion": crit,
        "maxent_alpha_selected": alpha_sel,
        "maxent_chi2_per_dof": chi2_sel / float(max(1, 2 * n_iw)),
        "spectral_min_value": float(np.min(dens_out)),
        "strictly_causal_spectrum": bool(np.min(dens_out) >= -1.0e-15),
        "matsubara_max_abs_residual": float(np.max(res_abs)),
        "matsubara_rms_residual": float(math.sqrt(float(np.mean(res_abs ** 2)))),
        "sum_rule_rel_error": abs(m0_meas - m0) / m0,
        "warnings": list(maxent_warnings),
    }
    if crit == "bryan":
        if any((not c_ok) and (w_p > 0.05) for c_ok, w_p in zip(conv_list, w_post)):
            audit["warnings"].append("MaxEnt Newton minimizer did not fully converge at dominant posterior alpha values.")
    elif not conv_list[idx_sel]:
        audit["warnings"].append(f"MaxEnt Newton minimizer did not fully converge at selected alpha={alpha_sel:.3e}.")
    chi2_dof_sel = chi2_sel / float(max(1, 2 * n_iw))
    if sigma_err is not None and not (chi2_dof_sel <= 3.0):
        msg_m = f"MaxEnt solution does not fit the data within the stated errors (chi^2/dof = {chi2_dof_sel:.3g} > 3)."
        audit["warnings"].append(msg_m)
        _warnings.warn(msg_m, UserWarning, stacklevel=2)
    elif sigma_err is None and not (chi2_dof_sel <= 25.0):
        msg_m = (
            f"MaxEnt misfit is large relative to the default deterministic error floor "
            f"(chi^2/dof = {chi2_dof_sel:.3g} > 25); if the Matsubara data contain noise, "
            "pass sigma_err explicitly."
        )
        audit["warnings"].append(msg_m)
        _warnings.warn(msg_m, UserWarning, stacklevel=2)

    return AnalyticContinuationResult(
        method_used="maxent",
        statistics=stat,
        omegas_meV=w_real.copy(),
        matsubara_omegas_meV=wn.copy(),
        matsubara_input=gv.copy(),
        matsubara_reconstructed=g_rec,
        retarded_function=ret_fn,
        spectral_density=spec_out,
        bosonic_relaxation_density=bos_rel,
        spectral_uncertainty=unc_out,
        zero_moment_target=m0,
        zero_moment_measured=m0_meas,
        second_moment_measured=m2_meas,
        causality_audit=audit,
        elapsed_s=time.perf_counter() - t0,
    )


# ============================================================================
# 6. Solver 3: 80-Digit Thiele Padé Approximant (`continue_pade`)
# ============================================================================


def continue_pade(
    matsubara_omegas_meV: Sequence[float] | np.ndarray,
    matsubara_data: Sequence[complex] | np.ndarray,
    omegas_meV: Sequence[float] | np.ndarray,
    *,
    statistics: str = "fermionic",
    eta_meV: float | None = None,
    norm_m0: float | None = None,
    n_pade_points: int | str | None = "auto",
    project_noisy: bool = False,
    sigma_err: Sequence[float] | np.ndarray | None = None,
    decimal_prec: int = 80,
) -> AnalyticContinuationResult:
    """
    80-digit `decimal.Decimal` Vidberg-Serene Thiele continued-fraction Padé analytic continuation
    supporting both **fermionic** (`G(i*omega_n)`) and **bosonic** (`chi(i*Omega_m)`) inputs, with
    built-in causality violation auditing.
    """
    t0 = time.perf_counter()
    stat = str(statistics).strip().lower()
    if stat not in ("fermionic", "bosonic"):
        raise ValueError(f"Unsupported statistics {statistics!r}; expected 'fermionic' or 'bosonic'.")

    wn_full = np.asarray(matsubara_omegas_meV, dtype=np.float64).reshape(-1)
    gv_full = np.asarray(matsubara_data, dtype=np.complex128).reshape(-1)
    w_real = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
    dw = _trapezoid_weights(w_real)

    if stat == "fermionic":
        if np.any(wn_full <= 0.0):
            raise ValueError("Fermionic Padé requires positive Matsubara frequencies omega_n > 0.")
        m0 = 1.0 if norm_m0 is None else max(1.0e-15, float(norm_m0))
        pick_d = compute_pick_causality_audit(wn_full, gv_full, norm_m0=m0)
        pick_causal: bool | None = bool(pick_d["is_pick_causal"])
        pick_min_ev: float | None = float(pick_d["pick_min_eigenvalue"])
    else:
        if np.any(wn_full < -1.0e-15):
            raise ValueError("Bosonic Padé requires non-negative Matsubara frequencies Omega_m >= 0.")
        m0 = (
            max(1.0e-15, float(norm_m0))
            if norm_m0 is not None
            else max(1.0e-15, float(np.real(gv_full[0])))
        )
        pick_causal = None
        pick_min_ev = None

    warnings_list: List[str] = []
    if stat == "bosonic" and norm_m0 is None and (wn_full.size == 0 or float(wn_full[0]) > 1.0e-12):
        msg_b0 = (
            "Bosonic Matsubara input omits Omega_0 = 0 and norm_m0 was not supplied; "
            "static susceptibility chi(0) is not constrained by the input data. "
            "Include Omega_0 = 0 or pass norm_m0 explicitly."
        )
        warnings_list.append(msg_b0)
        _warnings.warn(msg_b0, UserWarning, stacklevel=2)

    se_2n = _normalize_sigma_err_2n(sigma_err, int(wn_full.size))
    # Build an output-window-independent non-uniform internal grid derived strictly from Matsubara
    # frequencies so both causal-cone projection and adaptive Padé depth selection are invariant to
    # `omegas_meV` and keep low-frequency step <= w_0 even for long Matsubara sets.
    w_sel = _build_internal_causal_grid(wn_full)
    dw_sel = _trapezoid_weights(w_sel)

    gv_work = gv_full.copy()
    projected = False
    if project_noisy:
        # Dimensionless Pick causality check (invariant to energy units):
        # project when sigma_err is supplied or Pick violation exceeds numerical rounding (~5e-5),
        # so 1e-4 noise is denoised while 1e-7 converged FLEX rounding is untouched.
        needs_proj = False
        if se_2n is not None:
            needs_proj = True
        elif pick_causal is False and pick_min_ev is not None:
            max_pref = int(pick_d["max_causal_prefix"])
            if pick_min_ev < -5.0e-5 or max_pref < min(4, int(wn_full.size)):
                needs_proj = True
        if needs_proj:
            projected = True
            gv_work, _, _ = project_onto_causal_cone(
                wn_full,
                gv_full,
                statistics=stat,
                omegas_aux_meV=w_sel,
                sigma_err=se_2n,
                target_m0=m0,
            )
            warnings_list.append("Applied causal-cone denoising prior to Thiele Padé interpolation.")

    # Use strictly upper-half-plane Matsubara nodes (+i*w_n / +i*Omega_m) so the rational approximant
    # can represent continuous branch cuts on the real axis without forcing Im R(w) == 0!
    n_avail = int(wn_full.size)
    auto_pade = n_pade_points is None or (isinstance(n_pade_points, str) and n_pade_points.strip().lower() == "auto")
    if auto_pade:
        n_pos = min(n_avail, 48)
    else:
        n_pos = min(n_avail, max(4, int(n_pade_points)))
    z_pts_f: List[complex] = [1j * float(wn_full[j]) for j in range(n_pos)]
    u_pts_f: List[complex] = [complex(gv_work[j]) for j in range(n_pos)]

    if eta_meV is None:
        dw_med = float(np.median(np.diff(w_real)))
        w0_scale = float(wn_full[1]) if (wn_full.size > 1 and wn_full[0] == 0.0) else float(wn_full[0])
        eta_val = max(1.5 * dw_med, 0.25 * w0_scale)
        eta_sel_val = 0.25 * w0_scale
    else:
        eta_val = max(1.0e-30, float(eta_meV))
        eta_sel_val = eta_val

    with decimal.localcontext() as ctx:
        ctx.prec = max(50, int(decimal_prec))
        d_zero = decimal.Decimal(0)
        d_one = decimal.Decimal(1)
        c_one = _DecComplex(d_one, d_zero)
        z_dec = [_DecComplex.from_complex(z) for z in z_pts_f]
        u_dec = [_DecComplex.from_complex(u) for u in u_pts_f]

        # Vidberg-Serene recursion: `g_0(z_i) = u_i`, `a_p = g_p(z_p)`,
        # `g_p(z_i) = (g_{p-1}(z_{p-1}) - g_{p-1}(z_i)) / ((z_i - z_{p-1}) g_{p-1}(z_i))`
        n_tot = len(z_dec)
        g_cur = list(u_dec)
        a_coeffs: List[_DecComplex] = []
        z_kept: List[_DecComplex] = []
        for p in range(n_tot):
            ap = g_cur[p]
            if ap.abs_sq() <= decimal.Decimal("1e-70"):
                break
            a_coeffs.append(ap)
            z_kept.append(z_dec[p])
            nxt = list(g_cur)
            ok = True
            for i in range(p + 1, n_tot):
                denom = (z_dec[i] - z_dec[p]) * g_cur[i]
                if denom.abs_sq() <= decimal.Decimal("1e-70"):
                    ok = False
                    break
                nxt[i] = (ap - g_cur[i]) / denom
            if not ok:
                break
            g_cur = nxt

        m_max_cf = len(a_coeffs)
        d_eta = decimal.Decimal(repr(eta_val))

        def _eval_cf(depth: int, z_list: Sequence[_DecComplex]) -> np.ndarray:
            out_arr = np.empty(len(z_list), dtype=np.complex128)
            for idx_z, zev in enumerate(z_list):
                tail = c_one
                for p in range(depth - 1, 0, -1):
                    tail = c_one + ((zev - z_kept[p - 1]) * a_coeffs[p]) / tail
                if tail.abs_sq() <= decimal.Decimal("1e-120"):
                    out_arr[idx_z] = complex(float("nan"), float("nan"))
                else:
                    out_arr[idx_z] = (a_coeffs[0] / tail).to_complex()
            return out_arr

        z_real_dec = [_DecComplex(decimal.Decimal(repr(float(wv))), d_eta) for wv in w_real]

        if auto_pade and m_max_cf >= 10:
            d_eta_sel = decimal.Decimal(repr(eta_sel_val))
            z_sel_dec = [_DecComplex(decimal.Decimal(repr(float(wv))), d_eta_sel) for wv in w_sel]
            cand_depths = sorted({d for d in (12, 16, 20, 26, 32, 40, m_max_cf) if 4 <= d <= m_max_cf})
            # Holdout Matsubara frequencies beyond each candidate depth (or top tail if d == n_avail)
            gv_scale = max(1.0e-30, float(np.max(np.abs(gv_work))))
            best_score = (1, float("inf"), float("inf"))
            best_m = m_max_cf
            w_sel_max = float(np.maximum(1.0e-12, float(np.max(np.abs(w_sel)))))
            for d_cand in cand_depths:
                ret_c = _eval_cf(d_cand, z_sel_dec)
                if not np.all(np.isfinite(ret_c)):
                    continue
                if stat == "fermionic":
                    a_c = (-1.0 / math.pi) * np.imag(ret_c)
                    neg_f = float(
                        np.sum(dw_sel * np.maximum(0.0, -a_c)) / max(1.0e-300, float(np.sum(dw_sel * np.abs(a_c))))
                    )
                else:
                    ci_c = np.imag(ret_c)
                    b_c = np.where(np.abs(w_sel) >= 1.0e-8 * w_sel_max, ci_c / np.where(np.abs(w_sel) >= 1.0e-8 * w_sel_max, math.pi * w_sel, 1.0), 0.0)
                    neg_f = float(
                        np.sum(dw_sel * np.maximum(0.0, -b_c)) / max(1.0e-300, float(np.sum(dw_sel * np.abs(b_c))))
                    )
                # Evaluate holdout Matsubara residual on up to 8 points beyond d_cand
                if d_cand < n_avail:
                    ho_idx = np.linspace(d_cand, n_avail - 1, min(8, n_avail - d_cand), dtype=int)
                    z_ho = [_DecComplex(d_zero, decimal.Decimal(repr(float(wn_full[j])))) for j in ho_idx]
                    g_ho = _eval_cf(d_cand, z_ho)
                    if not np.all(np.isfinite(g_ho)):
                        ho_err = float("inf")
                    else:
                        ho_err = float(np.max(np.abs(g_ho - gv_work[ho_idx]))) / gv_scale
                else:
                    ho_err = 0.0
                # Strongly prefer pole-stable causal approximants (neg_f < 1e-3), then smallest holdout residual
                is_bad = 0 if neg_f < 1.0e-3 else 1
                score = (is_bad, ho_err + 10.0 * neg_f, -float(d_cand))
                if score < best_score:
                    best_score = score
                    best_m = d_cand
            m_cf = best_m
            ret_raw = _eval_cf(m_cf, z_real_dec)
        else:
            m_cf = m_max_cf
            ret_raw = _eval_cf(m_cf, z_real_dec)

    if stat == "fermionic":
        raw_a = (-1.0 / math.pi) * np.imag(ret_raw)
        min_raw = float(np.min(raw_a))
        spec_clean = np.maximum(0.0, raw_a)
        if min_raw < -1.0e-3 * max(1.0e-30, float(np.max(spec_clean))):
            warnings_list.append(
                f"Padé continued fraction exhibited negative spectral excursion min A(w) = {min_raw:.3e}; "
                "prefer Nevanlinna or MaxEnt on noisy inputs."
            )
        ret_out = ret_raw
        bos_rel: np.ndarray | None = None
        m0_raw = float(np.sum(dw * raw_a))
        neg_frac = float(np.sum(dw * np.maximum(0.0, -raw_a)) / max(1.0e-300, float(np.sum(dw * np.abs(raw_a)))))
        m0_meas = float(np.sum(dw * spec_clean))
        m2_meas = float(np.sum(dw * (w_real ** 2) * spec_clean))
        g_rec = _reconstruct_matsubara_from_density(wn_full, w_real, spec_clean, "fermionic")
    else:
        # Note: In our convention `X(z) = (1/pi) int chi''(nu) / (nu - z) d_nu`, at `z = w + i*0^+`:
        # `1 / (nu - w - i*0^+) = P/(nu - w) + i * pi * delta(nu - w)`, so `Im X(w + i*0^+) = +chi''(w)`!
        chi_im_raw = np.imag(ret_raw)
        # Relaxation density `B(w) = chi''(w) / (pi * w)` (use derivative at `w == 0`)
        b_raw = np.empty_like(w_real)
        small_w = np.abs(w_real) < 1.0e-8 * max(1.0e-30, float(np.max(np.abs(w_real))))
        b_raw[~small_w] = chi_im_raw[~small_w] / (math.pi * w_real[~small_w])
        if np.any(small_w):
            grad_im = np.gradient(chi_im_raw, w_real)
            b_raw[small_w] = grad_im[small_w] / math.pi
        min_raw = float(np.min(b_raw))
        bos_rel = np.maximum(0.0, b_raw)
        if min_raw < -1.0e-3 * max(1.0e-30, float(np.max(bos_rel))):
            warnings_list.append(
                f"Bosonic Padé exhibited dissipative sign excursion min chi''(w)/(pi*w) = {min_raw:.3e}; "
                "clamped B(w) >= 0 for Matsubara back-check."
            )
        spec_clean = math.pi * w_real * bos_rel
        ret_out = np.real(ret_raw) + 1j * spec_clean
        m0_raw = float(np.sum(dw * b_raw))
        neg_frac = float(np.sum(dw * np.maximum(0.0, -b_raw)) / max(1.0e-300, float(np.sum(dw * np.abs(b_raw)))))
        m0_meas = float(np.sum(dw * bos_rel))
        m2_meas = float(np.sum(dw * (w_real ** 2) * bos_rel))
        g_rec = _reconstruct_matsubara_from_density(wn_full, w_real, bos_rel, "bosonic")

    res_abs = np.abs(g_rec - gv_full)
    audit = {
        "pick_causal": pick_causal,
        "pick_min_eigenvalue": pick_min_ev,
        "pade_continued_fraction_depth": int(m_cf),
        "causal_projection_applied": projected,
        "eta_broadening_meV": eta_val,
        "spectral_min_value": min_raw,
        "strictly_causal_spectrum": bool(min_raw >= -1.0e-5 * max(1.0e-30, float(np.max(np.abs(spec_clean))))),
        "negative_weight_fraction": neg_frac,
        "matsubara_max_abs_residual": float(np.max(res_abs)),
        "matsubara_rms_residual": float(math.sqrt(float(np.mean(res_abs ** 2)))),
        # Audited on the RAW continued fraction; the clipped spectrum is reported separately.
        "sum_rule_rel_error": abs(m0_raw - m0) / m0,
        "sum_rule_rel_error_after_clip": abs(m0_meas - m0) / m0,
        "warnings": warnings_list,
    }

    return AnalyticContinuationResult(
        method_used="pade",
        statistics=stat,
        omegas_meV=w_real.copy(),
        matsubara_omegas_meV=wn_full.copy(),
        matsubara_input=gv_full.copy(),
        matsubara_reconstructed=g_rec,
        retarded_function=ret_out,
        spectral_density=spec_clean,
        bosonic_relaxation_density=bos_rel,
        spectral_uncertainty=None,
        zero_moment_target=m0,
        zero_moment_measured=m0_meas,
        second_moment_measured=m2_meas,
        causality_audit=audit,
        elapsed_s=time.perf_counter() - t0,
    )


# ============================================================================
# 7. Unified Dispatcher, Multi-Method Comparator & Exact Impurity Benchmark
# ============================================================================


def continue_matsubara(
    matsubara_omegas_meV: Sequence[float] | np.ndarray,
    matsubara_data: Sequence[complex] | np.ndarray,
    omegas_meV: Sequence[float] | np.ndarray,
    *,
    method: str = "auto",
    statistics: str = "fermionic",
    eta_meV: float | None = None,
    sigma_err: Sequence[float] | np.ndarray | float | None = None,
    norm_m0: float | None = None,
    alpha_criterion: str = "bryan",
    project_noisy: bool = True,
) -> AnalyticContinuationResult:
    """
    Unified Matsubara-to-real-frequency continuation dispatcher (`method in {"auto", "nevanlinna", "maxent", "pade"}`).
    """
    stat = str(statistics).strip().lower()
    meth = str(method).strip().lower()
    if meth == "auto":
        if stat == "bosonic" or sigma_err is not None:
            meth = "maxent"
        else:
            pick = compute_pick_causality_audit(
                matsubara_omegas_meV,
                matsubara_data,
                norm_m0=(1.0 if norm_m0 is None else float(norm_m0)),
            )
            meth = "nevanlinna" if (pick["is_pick_causal"] or pick["max_causal_prefix"] >= 10) else "maxent"

    n_iw_norm = int(np.asarray(matsubara_omegas_meV, dtype=np.float64).reshape(-1).size)
    se_norm = _normalize_sigma_err_2n(sigma_err, n_iw_norm)
    if meth == "nevanlinna":
        if stat != "fermionic":
            raise ValueError("Nevanlinna-Schur interpolation applies to fermionic Herglotz functions; use 'maxent' or 'pade' for bosonic data.")
        return continue_nevanlinna(
            matsubara_omegas_meV,
            matsubara_data,
            omegas_meV,
            eta_meV=eta_meV,
            norm_m0=(1.0 if norm_m0 is None else float(norm_m0)),
            project_noisy=project_noisy,
            sigma_err=se_norm,
        )
    if meth == "maxent":
        return continue_maxent(
            matsubara_omegas_meV,
            matsubara_data,
            omegas_meV,
            statistics=stat,
            sigma_err=se_norm,
            norm_m0=norm_m0,
            alpha_criterion=alpha_criterion,
            eta_retarded_meV=eta_meV,
        )
    if meth == "pade":
        return continue_pade(
            matsubara_omegas_meV,
            matsubara_data,
            omegas_meV,
            statistics=stat,
            eta_meV=eta_meV,
            norm_m0=norm_m0,
            project_noisy=project_noisy,
            sigma_err=se_norm,
        )
    raise ValueError(f"Unknown analytic continuation method {method!r}; expected 'auto', 'nevanlinna', 'maxent', or 'pade'.")


def compare_analytic_continuation_methods(
    matsubara_omegas_meV: Sequence[float] | np.ndarray,
    matsubara_data: Sequence[complex] | np.ndarray,
    omegas_meV: Sequence[float] | np.ndarray,
    *,
    statistics: str = "fermionic",
    methods: Sequence[str] | None = None,
    eta_meV: float | None = None,
    sigma_err: Sequence[float] | np.ndarray | float | None = None,
    norm_m0: float | None = None,
) -> ContinuationComparisonReport:
    """
    Runs all applicable independent continuation solvers (`nevanlinna`, `maxent`, `pade`) on the
    same Matsubara data and reports their pointwise consensus spectrum and spread.
    """
    t0 = time.perf_counter()
    stat = str(statistics).strip().lower()
    if methods is None:
        m_list = ("nevanlinna", "maxent", "pade") if stat == "fermionic" else ("maxent", "pade")
    else:
        m_list = tuple(str(m).strip().lower() for m in methods)

    w_real = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
    dw = _trapezoid_weights(w_real)
    results: Dict[str, AnalyticContinuationResult] = {}
    for m_name in m_list:
        results[m_name] = continue_matsubara(
            matsubara_omegas_meV,
            matsubara_data,
            w_real,
            method=m_name,
            statistics=stat,
            eta_meV=eta_meV,
            sigma_err=sigma_err,
            norm_m0=norm_m0,
        )

    def _cmp_spectrum(m_name: str, res: AnalyticContinuationResult) -> np.ndarray:
        if m_name == "maxent" and stat == "fermionic" and eta_meV is not None and float(eta_meV) > 0.0:
            return np.maximum(0.0, -np.imag(res.retarded_function) / math.pi)
        return res.spectral_density

    specs = np.stack([_cmp_spectrum(m, results[m]) for m in m_list], axis=0)
    mean_s = np.mean(specs, axis=0)
    spread_s = np.max(specs, axis=0) - np.min(specs, axis=0)
    max_l1 = 0.0
    for i in range(len(m_list)):
        for j in range(i + 1, len(m_list)):
            l1 = float(np.sum(dw * np.abs(specs[i] - specs[j])))
            max_l1 = max(max_l1, l1)

    all_c = all(bool(r.causality_audit.get("strictly_causal_spectrum", True)) for r in results.values())
    return ContinuationComparisonReport(
        statistics=stat,
        omegas_meV=w_real.copy(),
        methods_run=tuple(m_list),
        results=results,
        consensus_spectral_mean=mean_s,
        consensus_spectral_spread=spread_s,
        max_pairwise_l1_distance=max_l1,
        all_causal=all_c,
        elapsed_s=time.perf_counter() - t0,
    )


def benchmark_analytic_continuation_on_impurity(
    *,
    temperature_K: float = 15.0,
    U_f_meV: float = 3.2,
    eps_f_meV: float = -1.6,
    n_bath: int = 3,
    n_matsubara: int = 48,
    eta_broadening_meV: float = 0.25,
    w_max_meV: float | None = None,
    num_omega: int | None = None,
) -> Dict[str, Any]:
    """
    Validates `nevanlinna`, `maxent`, and `pade` directly against the **exact real-frequency
    multi-sector Lehmann spectral density** `A_f^{exact}(omega; T)` of the finite-temperature
    Anderson impurity model (:func:`solve_finite_t_anderson_impurity`).

    The frequencies run from `-w_max_meV` to `w_max_meV`. The default reaches 4.4 meV beyond the levels `eps_f` and `eps_f + U` of
    the impurity (hybridization, bath and broadening), at least to 6 meV, in steps of a fifth of the broadening or 0.05 meV; the part
    of the spectrum inside is `exact_zero_moment`.

    The quantitative measure is the relative L1 error, compared with the L1 distance between the exact
    spectrum and exact spectra of slightly wrong models (`control_l1_rel_distances`, `U +- 20%`,
    `eps_f + 0.3 meV`): `l1_error_over_min_control < 1` means the continuation resolves such a change.
    To compare on equal footing with `a_exact`, `nevanlinna`, and `pade`, the deconvolved `maxent`
    density is broadened with the same Lorentzian width `eta_broadening_meV` (`-Im G^R(w + i*eta) / pi`).
    """
    if w_max_meV is None:
        w_max_meV = max(6.0, max(abs(float(eps_f_meV)), abs(float(eps_f_meV) + float(U_f_meV))) + 4.4)
    if num_omega is None:
        num_omega = 2 * int(math.ceil(abs(float(w_max_meV)) / min(0.05, max(0.2 * abs(float(eta_broadening_meV)), 1.0e-3)) - 1.0e-9)) + 1
    w_grid = np.linspace(-abs(float(w_max_meV)), +abs(float(w_max_meV)), int(num_omega), dtype=np.float64)
    dw = _trapezoid_weights(w_grid)
    imp = solve_finite_t_anderson_impurity(
        [float(temperature_K)],
        U_f_meV=float(U_f_meV),
        eps_f_meV=float(eps_f_meV),
        bath_geometry="chain",
        n_bath=int(n_bath),
        t_bath_meV=1.0,
        V_hyb_meV=0.55,
        n_matsubara=int(n_matsubara),
        omegas_meV=w_grid,
        eta_broadening_meV=float(eta_broadening_meV),
        method="exact_sector_lehmann",
        compute_susceptibility=False,
    )
    wn = imp.matsubara_omegas_meV[0]
    gf_iw = imp.greens_f_matsubara[0]
    a_exact = imp.spectral_A_f_per_meV[0]

    comp = compare_analytic_continuation_methods(
        wn,
        gf_iw,
        w_grid,
        statistics="fermionic",
        eta_meV=float(eta_broadening_meV),
        sigma_err=None,
        norm_m0=1.0,
    )

    l1_errors: Dict[str, float] = {}
    corr_scores: Dict[str, float] = {}
    for m_name, res in comp.results.items():
        spec_cmp = (
            np.maximum(0.0, -np.imag(res.retarded_function) / math.pi)
            if (m_name == "maxent" and float(eta_broadening_meV) > 0.0)
            else res.spectral_density
        )
        l1_errors[m_name] = float(np.sum(dw * np.abs(spec_cmp - a_exact)))
        num_c = float(np.dot(spec_cmp, a_exact))
        den_c = max(1.0e-30, float(np.linalg.norm(spec_cmp) * np.linalg.norm(a_exact)))
        corr_scores[m_name] = num_c / den_c

    # Negative controls: how far the EXACT spectrum moves under a modest change of the model (U +- 20%,
    # eps_f + 0.3 meV). A continuation whose L1 error is not below this cannot tell those models apart, and
    # a high cosine similarity alone (which ignores weight shifts) would hide that.
    a_norm = max(1.0e-300, float(np.sum(dw * np.abs(a_exact))))
    control_l1: Dict[str, float] = {}
    for c_name, u_c, e_c in (
        ("U_x0.8", 0.8 * float(U_f_meV), float(eps_f_meV)),
        ("U_x1.2", 1.2 * float(U_f_meV), float(eps_f_meV)),
        ("eps_f_+0.3meV", float(U_f_meV), float(eps_f_meV) + 0.3),
    ):
        imp_c = solve_finite_t_anderson_impurity(
            [float(temperature_K)],
            U_f_meV=u_c,
            eps_f_meV=e_c,
            bath_geometry="chain",
            n_bath=int(n_bath),
            t_bath_meV=1.0,
            V_hyb_meV=0.55,
            n_matsubara=int(n_matsubara),
            omegas_meV=w_grid,
            eta_broadening_meV=float(eta_broadening_meV),
            method="exact_sector_lehmann",
            compute_susceptibility=False,
        )
        control_l1[c_name] = float(np.sum(dw * np.abs(imp_c.spectral_A_f_per_meV[0] - a_exact))) / a_norm
    min_control = float(min(control_l1.values()))
    l1_rel = {k: v / a_norm for k, v in l1_errors.items()}
    resolution_ratio = {k: v / max(1.0e-300, min_control) for k, v in l1_rel.items()}

    return {
        "temperature_K": float(temperature_K),
        "U_f_meV": float(U_f_meV),
        "eta_broadening_meV": float(eta_broadening_meV),
        "exact_zero_moment": float(np.sum(dw * a_exact)),
        "pick_is_causal": bool(comp.results["nevanlinna"].causality_audit["pick_causal"]),
        "l1_errors_vs_exact_lehmann": l1_errors,
        "l1_rel_errors_vs_exact_lehmann": l1_rel,
        "control_l1_rel_distances": control_l1,
        # < 1: the continuation is closer to the truth than the exact spectrum of a slightly wrong model.
        "l1_error_over_min_control": resolution_ratio,
        "resolves_model_change": {k: bool(v < 1.0) for k, v in resolution_ratio.items()},
        "cosine_similarity_vs_exact_lehmann": corr_scores,
        "max_pairwise_method_l1": float(comp.max_pairwise_l1_distance),
        "all_causal": bool(comp.all_causal),
    }


# ============================================================================
# 8. Real-Frequency Bridges for `FLEX` (ARPES & Optical Conductivity), `ED-DMFT` & `RPA`
# ============================================================================


def _continue_scalar_self_energy(
    wn_pos: np.ndarray,
    sig_pos: np.ndarray,
    w_real: np.ndarray,
    *,
    method: str,
    eta_meV: float,
    warnings_out: List[str] | None = None,
) -> np.ndarray:
    """
    Continues a diagonal/eigenband dynamical self-energy `Sigma(i*w_n) = Sigma_inf + Sigma_dyn(i*w_n)`
    to `Sigma^R(w + i*eta)` by extracting `Sigma_inf` and the exact 1st moment `Sigma_1 = -w_n Im Sigma(i*w_n) >= 0`.
    """
    # High-frequency asymptotic expansion on the top Matsubara tail:
    #   Re Sigma(i w_n) = Sigma_inf - c_2 / w_n^2 + c_4 / w_n^4
    #   -w_n Im Sigma(i w_n) = c_1 - c_3 / w_n^2 + c_5 / w_n^4
    # Fitting up to O(1/w_n^4) removes asymmetric-tail bias in Sigma_inf and c_1.
    n_iw_s = int(wn_pos.size)
    n_tail = min(n_iw_s, max(6, n_iw_s // 4))
    w_t = wn_pos[-n_tail:]
    inv_w2 = 1.0 / (w_t * w_t)
    tail_unstable = False
    if n_tail >= 4:
        design_t = np.column_stack([np.ones_like(w_t), -inv_w2, inv_w2 * inv_w2])
        coef_re, _, _, _ = np.linalg.lstsq(design_t, np.real(sig_pos[-n_tail:]), rcond=None)
        coef_im, _, _, _ = np.linalg.lstsq(design_t, -w_t * np.imag(sig_pos[-n_tail:]), rcond=None)
        sig_inf = float(coef_re[0])
        sig_1 = float(coef_im[0])
        if not math.isfinite(sig_1) or sig_1 <= 0.0:
            sig_1 = float(np.mean(-w_t * np.imag(sig_pos[-n_tail:])))
            tail_unstable = True
        else:
            # Audit high-Matsubara asymptotic convergence:
            # 1) Compare fit on `n_tail` vs `n_tail2` points
            # 2) Check whether subleading O(1/w_max^2) term is still large relative to c_1
            w_max_sq = float(wn_pos[-1] ** 2)
            sub_ratio = abs(float(coef_im[1])) / max(1.0e-30, w_max_sq * abs(sig_1))
            if sub_ratio > 0.25:
                tail_unstable = True
            n_tail2 = min(n_iw_s, max(4, n_tail // 2))
            if n_tail2 >= 4 and n_tail2 < n_tail:
                w_t2 = wn_pos[-n_tail2:]
                inv_w2_2 = 1.0 / (w_t2 * w_t2)
                d_t2 = np.column_stack([np.ones_like(w_t2), -inv_w2_2, inv_w2_2 * inv_w2_2])
                c_re2, _, _, _ = np.linalg.lstsq(d_t2, np.real(sig_pos[-n_tail2:]), rcond=None)
                c_im2, _, _, _ = np.linalg.lstsq(d_t2, -w_t2 * np.imag(sig_pos[-n_tail2:]), rcond=None)
                sig_scale = max(1.0e-30, float(np.max(np.abs(sig_pos))))
                if (
                    abs(float(c_im2[0]) - sig_1) / max(1.0e-30, abs(sig_1)) > 0.15
                    or abs(float(c_re2[0]) - sig_inf) / sig_scale > 0.05
                ):
                    tail_unstable = True
    else:
        sig_inf = float(np.mean(np.real(sig_pos[-n_tail:])))
        sig_1 = float(np.mean(-w_t * np.imag(sig_pos[-n_tail:])))
    if tail_unstable and warnings_out is not None:
        warnings_out.append(
            f"High-Matsubara self-energy tail has not reached its 1/w_n asymptotic regime "
            f"(w_max = {float(wn_pos[-1]):.1f} meV); Sigma_inf and first moment Sigma_1 are uncertain. "
            "Increase n_freq or temperature so w_max exceeds the self-energy bandwidth."
        )
    sig_dyn = sig_pos - sig_inf
    if sig_1 <= 1.0e-10 or float(np.max(np.abs(np.imag(sig_dyn)))) <= 1.0e-11:
        return np.full(w_real.size, sig_inf, dtype=np.complex128)

    res = continue_matsubara(
        wn_pos,
        sig_dyn,
        w_real,
        method=method,
        statistics="fermionic",
        eta_meV=eta_meV,
        norm_m0=sig_1,
        project_noisy=False,
    )
    if warnings_out is not None:
        for w_msg in (res.causality_audit.get("warnings") or ()):
            warnings_out.append(str(w_msg))
    return sig_inf + res.retarded_function


def _wannier_velocity_on_kpoints(
    wtb: WannierTightBinding,
    k_frac: np.ndarray,
    *,
    lattice_vectors_A: Sequence[Sequence[float]] | np.ndarray | None = None,
    orbital_frac_coords: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> Tuple[np.ndarray, str, float]:
    """
    Evaluates Bloch band velocity matrices `v_alpha(k) = (1/hbar) d H_0(k) / d k_alpha` from
    `WannierTightBinding`:
      - When real-space Bravais vectors `lattice_vectors_A` (`3 x 3` in Angstrom) are present on `wtb`,
        `d H_0 / d k_cart,a = i * sum_R (R + tau_b - tau_a)_cart,a * exp(2*pi*i k_frac . R) H(R) / ndegen(R)` in `meV * A`,
        and the cell volume `V_cell` (`A^3`) converts Kubo conductivity directly to SI `S / cm`!
      - Otherwise uses crystal derivatives `d H_0 / d (2*pi*k_frac,a)` in dimensionless lattice units
        (`e^2 / h` per layer).
    """
    kf = np.asarray(k_frac, dtype=np.float64)
    n_k, d_dim = kf.shape
    m = int(wtb.num_wann)
    r_int = np.asarray(wtb.r_vectors, dtype=np.float64)  # (N_R, 3)
    h_r = np.asarray(wtb.h_r_meV, dtype=np.complex128) / np.asarray(wtb.ndegen, dtype=np.float64)[:, None, None]

    tau_raw = orbital_frac_coords if orbital_frac_coords is not None else getattr(wtb, "orbital_frac_coords", None)
    tau_arr: np.ndarray | None = None
    if tau_raw is not None:
        tau_arr = np.asarray(tau_raw, dtype=np.float64).reshape(m, 3)
    elif m > 1 and len(set(int(s) for s in wtb.orbital_site_indices)) > 1:
        import warnings as _warnings

        _warnings.warn(
            "Multi-site WannierTightBinding lacks orbital_frac_coords; optical velocity omits intra-cell "
            "Peierls dipole displacements (tau_b - tau_a).",
            UserWarning,
            stacklevel=2,
        )

    kf3 = np.zeros((n_k, 3), dtype=np.float64)
    kf3[:, : min(3, d_dim)] = kf[:, : min(3, d_dim)]
    phases = np.exp(2.0j * math.pi * (kf3 @ r_int.T))  # (N_k, N_R)

    lat_A = lattice_vectors_A
    if lat_A is None:
        lat_A = getattr(wtb, "lattice_vectors_A", getattr(wtb, "lattice_vectors_angstrom", None))
    if lat_A is not None:
        lat_mat = np.asarray(lat_A, dtype=np.float64).reshape(3, 3)
        vol_A3 = abs(float(np.linalg.det(lat_mat)))
        if vol_A3 > 1.0e-8:
            r_cart_A = r_int @ lat_mat  # (N_R, 3) in Angstrom
            dtau_cart = (
                ((tau_arr[None, :, :] - tau_arr[:, None, :]) @ lat_mat)
                if tau_arr is not None
                else None
            )
            v_out = np.zeros((min(3, d_dim), n_k, m, m), dtype=np.complex128)
            for ax in range(min(3, d_dim)):
                if dtau_cart is None:
                    w_ph = phases * (1j * r_cart_A[None, :, ax])
                    va = np.einsum("kr,rab->kab", w_ph, h_r)
                else:
                    disp_ax = r_cart_A[:, None, None, ax] + dtau_cart[None, :, :, ax]
                    va = 1j * np.einsum("kr,rab->kab", phases, disp_ax * h_r)
                v_out[ax] = 0.5 * (va + np.conj(np.swapaxes(va, -1, -2)))
            return v_out, "S/cm", vol_A3

    v_cryst = np.zeros((min(3, d_dim), n_k, m, m), dtype=np.complex128)
    for ax in range(min(3, d_dim)):
        if tau_arr is None:
            w_ph = phases * (1j * r_int[None, :, ax])
            va = np.einsum("kr,rab->kab", w_ph, h_r)
        else:
            disp_ax = r_int[:, None, None, ax] + (tau_arr[None, :, ax] - tau_arr[:, None, ax])[None, :, :]
            va = 1j * np.einsum("kr,rab->kab", phases, disp_ax * h_r)
        v_cryst[ax] = 0.5 * (va + np.conj(np.swapaxes(va, -1, -2)))
    return v_cryst, "e^2_over_hbar_lattice", 1.0


def flex_real_frequency_arpes(
    flex_result: FlexResult,
    *,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    k_grid_indices: Sequence[Tuple[int, ...]] | None = None,
    method: str = "pade",
    continuation_target: str = "self_energy",  # "self_energy" or "greens_function"
    eta_broadening_meV: float = 8.0,
    static_hf_self_energy_meV: np.ndarray | None = None,
    compute_optical_conductivity: bool = False,
    optical_omegas_meV: Sequence[float] | np.ndarray | None = None,
    wtb: WannierTightBinding | None = None,
    lattice_vectors_A: Sequence[Sequence[float]] | np.ndarray | None = None,
    orbital_frac_coords: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> FlexRealFrequencyResult:
    """
    Continues a converged `FlexResult` from Matsubara frequencies to real-frequency ARPES spectral
    functions `A(k, omega)`, orbital/band-resolved spectra, DOS `N(omega)`, and optional multi-orbital
    Kubo-bubble optical conductivity `sigma_{aa}(omega)` (including exact `omega -> 0` DC limit).

    - `continuation_target="self_energy"` (recommended): continues `Sigma(k, i*w_n)` in the eigenbasis
      of `H_0(k) + Sigma_HF` and solves the exact matrix Dyson equation
      `G^R(k, w) = [(w + i*eta + mu) I - H_0(k) - Sigma_HF - Sigma^R(k, w)]^{-1}`, guaranteeing
      exact `U -> 0` band dispersion recovery and full `M x M` matrix causal structure.
    - `k_grid_indices`: sequence of mesh index tuples `(i1, i2)` (or `(i1, i2, i3)`) along a BZ cut
      (e.g. `Gamma -> X -> M -> Gamma`), or `None` to continue the entire `nk` Brillouin-zone mesh.
    """
    t0 = time.perf_counter()
    st = flex_result.state
    m = int(st.num_orb)
    nk_tup = tuple(int(v) for v in st.nk)
    d_dim = len(nk_tup)
    eta = max(1.0e-4, float(eta_broadening_meV))
    tgt = str(continuation_target).strip().lower()
    if tgt not in ("self_energy", "greens_function"):
        raise ValueError(f"continuation_target must be 'self_energy' or 'greens_function' (got {continuation_target!r}).")

    # Positive Matsubara slice `w_n > 0` (`n >= n_freq` in `FlexState.grid`)
    n_pos0 = int(st.grid.n_freq)
    wn_pos = np.asarray(st.grid.omegas[n_pos0:], dtype=np.float64)

    if omegas_meV is None:
        ev_all = np.linalg.eigvalsh(st.h_k) - float(flex_result.mu)
        kt_val = max(1.0e-6, float(getattr(st, "kT", getattr(st.grid, "kT", float(wn_pos[0]) / math.pi))))
        w_lo = float(np.min(ev_all)) - 4.0 * max(eta, kt_val) - 50.0
        w_hi = float(np.max(ev_all)) + 4.0 * max(eta, kt_val) + 50.0
        w_real = np.linspace(w_lo, w_hi, 201, dtype=np.float64)
    else:
        w_real = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
    dw = _trapezoid_weights(w_real)
    n_w = int(w_real.size)

    flex_warnings: List[str] = []
    max_dw = float(np.max(np.abs(np.diff(w_real)))) if n_w >= 2 else 0.0
    if n_w >= 2 and max_dw > eta:
        msg_dw = (
            f"omegas_meV grid spacing (max dw = {max_dw:.3g} meV) exceeds broadening linewidth "
            f"(eta_broadening_meV = {eta:.3g} meV); spectral peaks are undersampled on omegas_meV."
        )
        flex_warnings.append(msg_dw)
        _warnings.warn(msg_dw, UserWarning, stacklevel=2)
    input_converged = bool(getattr(flex_result, "converged", True))
    if not input_converged:
        msg_conv = (
            "Input FlexResult did not converge (converged=False); "
            "real-frequency ARPES/optical spectra continued from an unconverged solution may be unreliable."
        )
        flex_warnings.append(msg_conv)
        _warnings.warn(msg_conv, UserWarning, stacklevel=2)

    if k_grid_indices is None:
        idx_list = list(np.ndindex(*nk_tup))
    else:
        idx_list = [tuple(int(c) % nk_tup[ax] for ax, c in enumerate(pt)) for pt in k_grid_indices]
    if not idx_list:
        raise ValueError("k_grid_indices must not be empty.")
    n_k = len(idx_list)
    n_full_bz = int(math.prod(nk_tup))
    is_full_bz = (k_grid_indices is None) or (len(set(idx_list)) == n_full_bz and n_k == n_full_bz)
    if not is_full_bz and compute_optical_conductivity:
        msg_kp = (
            f"k_grid_indices covers only {n_k}/{n_full_bz} Brillouin-zone points (a k-path/subset); "
            "dos_total_per_meV_per_spin and optical/dc_conductivity are averaged over the supplied k-path "
            "rather than the full Brillouin zone."
        )
        flex_warnings.append(msg_kp)
        _warnings.warn(msg_kp, UserWarning, stacklevel=2)

    k_frac = np.array([[float(pt[ax]) / float(nk_tup[ax]) for ax in range(d_dim)] for pt in idx_list], dtype=np.float64)
    k_dist = np.zeros(n_k, dtype=np.float64)
    if n_k > 1:
        dk = np.diff(k_frac, axis=0)
        # Minimum-image wrap across BZ boundary so `M -> Gamma` distance is smooth
        dk = dk - np.round(dk)
        k_dist[1:] = np.cumsum(np.linalg.norm(dk, axis=1))

    hf_add = (
        np.zeros((m, m), dtype=np.complex128)
        if static_hf_self_energy_meV is None
        else np.asarray(static_hf_self_energy_meV, dtype=np.complex128).reshape(m, m)
    )

    sig_inf_out = np.zeros((n_k, m, m), dtype=np.complex128)
    sig_ret_out = np.zeros((n_k, n_w, m, m), dtype=np.complex128) if tgt == "self_energy" else None
    g_ret_out = np.zeros((n_k, n_w, m, m), dtype=np.complex128)
    arpes_orb = np.zeros((n_k, n_w, m), dtype=np.float64)
    arpes_band = np.zeros((n_k, n_w, m), dtype=np.float64)

    eye_m = np.eye(m, dtype=np.complex128)
    z_vec = (w_real + 1j * eta + float(flex_result.mu))[:, None, None] * eye_m[None, :, :]
    # Causality / positivity are audited on the RAW continued quantities, before the projections below.
    raw_ah_min_eig = 0.0
    raw_ah_scale = 0.0
    raw_arpes_min = 0.0
    raw_opt_min = 0.0

    # Two-pass symmetry-orbit-averaged 1D continuation:
    # Group 1D Matsubara series that agree within 1e-11 relative (e.g. C4/D4h/inversion FFT partners)
    # and continue their exact orbit average once so point-group symmetries are preserved to machine
    # precision even under adaptive Padé depth selection.
    orbit_refs: List[Tuple[np.ndarray, float]] = []
    orbit_members: List[List[np.ndarray]] = []

    def _register_series(s_vec: np.ndarray) -> int:
        s_arr = np.asarray(s_vec, dtype=np.complex128)
        for oid, (ref_s, ref_tol) in enumerate(orbit_refs):
            if float(np.max(np.abs(s_arr - ref_s))) <= ref_tol:
                orbit_members[oid].append(s_arr)
                return oid
        oid = len(orbit_refs)
        scale = max(1.0, float(np.max(np.abs(s_arr))))
        orbit_refs.append((s_arr, 1.0e-11 * scale))
        orbit_members.append([s_arr])
        return oid

    k_records: List[Dict[str, Any]] = []
    for ik, pt in enumerate(idx_list):
        hk_eff = np.asarray(st.h_k[pt], dtype=np.complex128) + hf_add
        _eb, u_band = np.linalg.eigh(0.5 * (hk_eff + hk_eff.conj().T))
        rec: Dict[str, Any] = {"hk_eff": hk_eff, "u_band": u_band}
        if tgt == "self_energy":
            sig_iw_k = np.asarray(flex_result.sigma[(slice(n_pos0, None),) + pt], dtype=np.complex128)  # (N, M, M)
            sig_band_iw = np.einsum("am,nab,bp->nmp", np.conj(u_band), sig_iw_k, u_band)
            diag_oids = [_register_series(sig_band_iw[:, b_i, b_i]) for b_i in range(m)]
            off_oids: List[Tuple[int, int, int, int, int, int]] = []
            for b_i in range(m):
                for b_j in range(b_i + 1, m):
                    off_norm = float(np.max(np.abs(sig_band_iw[:, b_i, b_j])))
                    if off_norm <= 1.0e-4:
                        continue
                    s_ii = sig_band_iw[:, b_i, b_i]
                    s_jj = sig_band_iw[:, b_j, b_j]
                    s_ij = sig_band_iw[:, b_i, b_j]
                    s_ji = sig_band_iw[:, b_j, b_i]
                    off_oids.append((
                        b_i,
                        b_j,
                        _register_series(0.5 * (s_ii + s_jj + s_ij + s_ji)),
                        _register_series(0.5 * (s_ii + s_jj - s_ij - s_ji)),
                        _register_series(0.5 * (s_ii + s_jj - 1j * s_ij + 1j * s_ji)),
                        _register_series(0.5 * (s_ii + s_jj + 1j * s_ij - 1j * s_ji)),
                    ))
            rec["sig_iw_k"] = sig_iw_k
            rec["diag_oids"] = diag_oids
            rec["off_oids"] = off_oids
        else:
            g_iw_k = np.asarray(flex_result.green[(slice(n_pos0, None),) + pt], dtype=np.complex128)
            g_band_iw = np.einsum("am,nab,bp->nmp", np.conj(u_band), g_iw_k, u_band)
            rec["diag_oids"] = [_register_series(g_band_iw[:, b_i, b_i]) for b_i in range(m)]
        k_records.append(rec)

    orbit_ret: List[np.ndarray] = []
    inner_warnings_raw: List[str] = []
    for members in orbit_members:
        s_mean = members[0] if len(members) == 1 else np.mean(np.stack(members, axis=0), axis=0)
        if tgt == "self_energy":
            orbit_ret.append(
                _continue_scalar_self_energy(
                    wn_pos, s_mean, w_real, method=method, eta_meV=eta, warnings_out=inner_warnings_raw
                )
            )
        else:
            rc = continue_matsubara(
                wn_pos, s_mean, w_real, method=method, statistics="fermionic", eta_meV=eta, norm_m0=1.0, project_noisy=False
            )
            for w_msg in (rc.causality_audit.get("warnings") or ()):
                inner_warnings_raw.append(str(w_msg))
            orbit_ret.append(rc.retarded_function)
    for w_msg in inner_warnings_raw:
        if w_msg not in flex_warnings:
            flex_warnings.append(w_msg)
            _warnings.warn(w_msg, UserWarning, stacklevel=2)

    for ik, rec in enumerate(k_records):
        hk_eff = rec["hk_eff"]
        u_band = rec["u_band"]
        if tgt == "self_energy":
            sig_iw_k = rec["sig_iw_k"]
            sig_band_ret = np.zeros((n_w, m, m), dtype=np.complex128)
            for b_i, oid in enumerate(rec["diag_oids"]):
                sig_band_ret[:, b_i, b_i] = orbit_ret[oid]
            for b_i, b_j, o_xp, o_xm, o_yp, o_ym in rec["off_oids"]:
                p_xp = orbit_ret[o_xp]
                p_xm = orbit_ret[o_xm]
                p_yp = orbit_ret[o_yp]
                p_ym = orbit_ret[o_ym]
                half_sym = 0.5 * (p_xp - p_xm)  # = (Sigma^R_{ij} + Sigma^R_{ji}) / 2
                half_anti = -0.5j * (p_ym - p_yp)  # = (Sigma^R_{ij} - Sigma^R_{ji}) / 2
                sig_band_ret[:, b_i, b_j] = half_sym + half_anti
                sig_band_ret[:, b_j, b_i] = half_sym - half_anti

            # Enforce causal anti-Hermitian part `(Sigma^R - Sigma^{R,dag}) / (2i) <= 0` at every `omega`
            ah = (-1.0 / (2.0j)) * (sig_band_ret - np.conj(np.swapaxes(sig_band_ret, -1, -2)))  # should be >= 0!
            ev_ah, ec_ah = np.linalg.eigh(0.5 * (ah + np.conj(np.swapaxes(ah, -1, -2))))
            raw_ah_min_eig = min(raw_ah_min_eig, float(np.min(ev_ah)))
            raw_ah_scale = max(raw_ah_scale, float(np.max(np.abs(ev_ah))))
            if float(np.min(ev_ah)) < 0.0:
                ah_psd = np.einsum("wab,wb,wcb->wac", ec_ah, np.maximum(0.0, ev_ah), np.conj(ec_ah))
                hm = 0.5 * (sig_band_ret + np.conj(np.swapaxes(sig_band_ret, -1, -2)))
                sig_band_ret = hm - 1j * ah_psd

            sig_orb_ret = np.einsum("am,wmp,bp->wab", u_band, sig_band_ret, np.conj(u_band))
            assert sig_ret_out is not None
            sig_ret_out[ik] = sig_orb_ret
            sig_inf_out[ik] = 0.5 * (sig_iw_k[-1] + np.conj(sig_iw_k[-1].T)) + hf_add

            inv_g = z_vec - hk_eff[None, :, :] - sig_orb_ret
            gk_ret = np.linalg.inv(inv_g)
        else:
            g_band_ret = np.zeros((n_w, m, m), dtype=np.complex128)
            for b_i, oid in enumerate(rec["diag_oids"]):
                g_band_ret[:, b_i, b_i] = orbit_ret[oid]
            gk_ret = np.einsum("am,wmp,bp->wab", u_band, g_band_ret, np.conj(u_band))

        g_ret_out[ik] = gk_ret
        spec_mat_k = (-1.0 / (2.0 * math.pi * 1j)) * (gk_ret - np.conj(np.swapaxes(gk_ret, -1, -2)))
        raw_diag_k = np.real(np.diagonal(spec_mat_k, axis1=-2, axis2=-1))
        raw_arpes_min = min(raw_arpes_min, float(np.min(raw_diag_k)))
        arpes_orb[ik] = np.maximum(0.0, raw_diag_k)
        spec_band_k = np.einsum("am,wab,bp->wmp", np.conj(u_band), spec_mat_k, u_band)
        arpes_band[ik] = np.maximum(0.0, np.real(np.diagonal(spec_band_k, axis1=-2, axis2=-1)))

    arpes_tot = np.sum(arpes_orb, axis=-1)  # (N_k, N_w)
    dos_tot = np.mean(arpes_tot, axis=0)

    opt_w: np.ndarray | None = None
    opt_sig: np.ndarray | None = None
    opt_unit = "none"
    dc_sig: np.ndarray | None = None

    if compute_optical_conductivity:
        if wtb is None:
            raise ValueError("wtb (WannierTightBinding) must be supplied when compute_optical_conductivity=True.")
        v_mats, opt_unit, vol_A3 = _wannier_velocity_on_kpoints(
            wtb, k_frac, lattice_vectors_A=lattice_vectors_A, orbital_frac_coords=orbital_frac_coords
        )
        d_opt = int(v_mats.shape[0])

        if optical_omegas_meV is None:
            w_span_opt = min(0.5 * float(w_real[-1] - w_real[0]), 250.0)
            opt_w = np.linspace(0.0, max(10.0, w_span_opt), 61, dtype=np.float64)
        else:
            opt_w = np.asarray(optical_omegas_meV, dtype=np.float64).reshape(-1)
            if np.any(opt_w < 0.0):
                raise ValueError("optical_omegas_meV must be non-negative (>= 0).")

        # Kubo bubble formula (spin-degenerate `2` included):
        # `sigma_{aa}(Omega) = prefactor * (2 * pi / N_k) sum_k int d_nu [(f(nu) - f(nu + Omega)) / Omega] Tr[v_a(k) A(k, nu) v_a(k) A(k, nu + Omega)]`
        # Note units:
        #   `v_a` has units `[E * L]` (`meV * A`), `A(k, nu)` has `[1 / E]` (`1 / meV`), `d_nu` has `[E]`, `(f - f)/Omega` has `[1 / E]`!
        #   So `int d_nu [(f - f)/Omega] Tr[v A v A]` has units `[L^2] = A^2`!
        #   Dividing by `V_cell` (`A^3`) gives `[1 / A] = 10^8 cm^{-1}`, times `e^2 / hbar = 2.4341348e-4 S` (`G_0 * pi = (2 e^2 / h) * pi = e^2 / hbar`!):
        #   Wait: check exact SI factor!
        #     `sigma = (2 * pi * e^2 / (hbar * V_cell)) * (1/N_k) sum_k int d_nu ...` (factor `2` for spin, `pi` from Kubo formula `pi e^2 / hbar` per spin)!
        #     Check `e^2 / hbar`: `e = 1.602176634e-19 C`, `hbar = 1.054571817e-34 J s`
        #     `e^2 / hbar = 2.434134806e-4 S`!
        #     In `1 / A = 1e8 / cm`: `(2 * pi * 2.434134806e-4 S) * 1e8 cm^{-1} / V_cell[A^3] = 1.529412e5 / V_cell[A^3] [S / cm]`?
        #     HOLD ON — verify the `pi` factor in Kubo-Greenwood!
        #     Kubo-Greenwood formula for 1 spin channel:
        #     `Re sigma_{xx}(Omega) = (pi * e^2 * hbar / V) sum_{k, m, n} |<km | v_x^phys | kn>|^2 [(f(E_m) - f(E_n)) / (E_n - E_m)] delta(Omega - (E_n - E_m))`!
        #     Substitute `hbar * v_x^phys = d H / d k_x` (`= v_a` in `meV * A`!) and `A(k, nu) = sum_m |km><km| delta(nu - E_m)`:
        #     `int d_nu Tr[ (dH/dk_x) A(k, nu) (dH/dk_x) A(k, nu + Omega) ] = sum_{m,n} |<km | hbar v_x^phys | kn>|^2 delta(Omega - (E_n - E_m))`!
        #     Divide by `hbar^2` from `(hbar v)^2`, multiply by `hbar` in numerator -> `pi * e^2 / (hbar * V)` PER SPIN!
        #     Times `2` spins = `(2 * pi * e^2) / (hbar * V)`!
        #     Check Drude limit of 2D/3D free electron gas with `A(k, nu) = (gamma / pi) / ((nu - xi_k)^2 + gamma^2)` (`gamma = hbar / (2 * tau)`):
        #     `int d_nu (-df/d_nu) A(k, nu)^2 = 1 / (2 * pi * gamma) * (-df/d_xi_k) = tau / (pi * hbar) * (-df/d_xi_k)`!
        #     Plug into `(2 * pi * e^2 / (hbar * V)) * sum_k (hbar v_x)^2 * [tau / (pi * hbar)] (-df/d_xi_k)`
        #     `= (2 * e^2 * tau / V) sum_k (v_x^phys)^2 (-df/d_xi_k) = n * e^2 * tau / m^*`!!
        #     EXACT TO EVERY FACTOR OF `2`, `pi`, AND `hbar`!!
        e2_over_hbar_S = (1.602176634e-19 ** 2) / 1.054571817e-34  # 2.434134806e-4 Siemens
        if opt_unit == "S/cm":
            prefactor = (2.0 * math.pi * e2_over_hbar_S * 1.0e8) / vol_A3
        else:
            prefactor = 2.0 * math.pi  # dimensionless `(e^2 / hbar)` units

        kt = max(1.0e-6, float(getattr(st.grid, "kT", float(wn_pos[0]) / math.pi)))

        def _fermi_nu(x: np.ndarray) -> np.ndarray:
            u = np.clip(x / kt, -500.0, 500.0)
            return 1.0 / (1.0 + np.exp(u))

        # When the caller's omegas_meV grid is coarser than 0.5 * eta, continue onto an internal
        # resolved frequency grid for the Kubo optical-conductivity bubble so narrow peaks are not
        # distorted by coarse linear/spline interpolation.
        w_opt_base = w_real
        dw_opt_base = dw
        spec_mats_opt = (-1.0 / (2.0 * math.pi * 1j)) * (g_ret_out - np.conj(np.swapaxes(g_ret_out, -1, -2)))
        meth_low_opt = str(method).strip().lower()
        if (
            n_w >= 2
            and max_dw > 0.5 * eta
            and float(w_real[-1]) > float(w_real[0])
            and (meth_low_opt in ("pade", "thiele", "thiele_pade") or len(orbit_members) <= 32)
        ):
            step_target = max(1.0e-3, 0.4 * eta)
            n_w_fine = min(2001, max(n_w, int(math.ceil((float(w_real[-1]) - float(w_real[0])) / step_target)) + 1))
            if n_w_fine > n_w:
                w_fine = np.linspace(float(w_real[0]), float(w_real[-1]), n_w_fine, dtype=np.float64)
                orbit_ret_fine: List[np.ndarray] = []
                for members in orbit_members:
                    s_mean = members[0] if len(members) == 1 else np.mean(np.stack(members, axis=0), axis=0)
                    if tgt == "self_energy":
                        orbit_ret_fine.append(
                            _continue_scalar_self_energy(wn_pos, s_mean, w_fine, method=method, eta_meV=eta)
                        )
                    else:
                        rc_f = continue_matsubara(
                            wn_pos, s_mean, w_fine, method=method, statistics="fermionic", eta_meV=eta, norm_m0=1.0, project_noisy=False
                        )
                        orbit_ret_fine.append(rc_f.retarded_function)
                z_vec_fine = (w_fine + 1j * eta + float(flex_result.mu))[:, None, None] * eye_m[None, :, :]
                g_ret_fine = np.zeros((n_k, n_w_fine, m, m), dtype=np.complex128)
                for ik, rec in enumerate(k_records):
                    hk_eff = rec["hk_eff"]
                    u_band = rec["u_band"]
                    if tgt == "self_energy":
                        sig_b_f = np.zeros((n_w_fine, m, m), dtype=np.complex128)
                        for b_i, oid in enumerate(rec["diag_oids"]):
                            sig_b_f[:, b_i, b_i] = orbit_ret_fine[oid]
                        for b_i, b_j, o_xp, o_xm, o_yp, o_ym in rec["off_oids"]:
                            half_sym = 0.5 * (orbit_ret_fine[o_xp] - orbit_ret_fine[o_xm])
                            half_anti = -0.5j * (orbit_ret_fine[o_ym] - orbit_ret_fine[o_yp])
                            sig_b_f[:, b_i, b_j] = half_sym + half_anti
                            sig_b_f[:, b_j, b_i] = half_sym - half_anti
                        ah_f = (-1.0 / (2.0j)) * (sig_b_f - np.conj(np.swapaxes(sig_b_f, -1, -2)))
                        ev_ah_f, ec_ah_f = np.linalg.eigh(0.5 * (ah_f + np.conj(np.swapaxes(ah_f, -1, -2))))
                        if float(np.min(ev_ah_f)) < 0.0:
                            ah_psd_f = np.einsum("wab,wb,wcb->wac", ec_ah_f, np.maximum(0.0, ev_ah_f), np.conj(ec_ah_f))
                            hm_f = 0.5 * (sig_b_f + np.conj(np.swapaxes(sig_b_f, -1, -2)))
                            sig_b_f = hm_f - 1j * ah_psd_f
                        sig_orb_f = np.einsum("am,wmp,bp->wab", u_band, sig_b_f, np.conj(u_band))
                        g_ret_fine[ik] = np.linalg.inv(z_vec_fine - hk_eff[None, :, :] - sig_orb_f)
                    else:
                        g_b_f = np.zeros((n_w_fine, m, m), dtype=np.complex128)
                        for b_i, oid in enumerate(rec["diag_oids"]):
                            g_b_f[:, b_i, b_i] = orbit_ret_fine[oid]
                        g_ret_fine[ik] = np.einsum("am,wmp,bp->wab", u_band, g_b_f, np.conj(u_band))
                w_opt_base = w_fine
                dw_opt_base = _trapezoid_weights(w_fine)
                spec_mats_opt = (-1.0 / (2.0 * math.pi * 1j)) * (g_ret_fine - np.conj(np.swapaxes(g_ret_fine, -1, -2)))

        n_w_opt = int(w_opt_base.size)
        f_nu = _fermi_nu(w_opt_base)
        df_dnu = (f_nu * (1.0 - f_nu)) / kt  # `-df / d_nu`

        # Internal fine grid for DC `-df/d_nu` quadrature when output step > 0.5 * kT
        # (`-df/d_nu` has FWHM ~ 3.53 kT and decays exponentially beyond +-12 kT).
        i0_w = int(np.argmin(np.abs(w_opt_base)))
        dw_local = float(dw_opt_base[i0_w]) if n_w_opt > 1 else 0.0
        if n_w >= 2 and (float(w_real[0]) > -2.0 * kt or float(w_real[-1]) < 2.0 * kt):
            msg_win_dc = (
                f"omegas_meV [{float(w_real[0]):.3g}, {float(w_real[-1]):.3g}] meV does not bracket "
                f"omega = 0 by at least +-2*kT (+-{2.0 * kt:.3g} meV); DC and low-frequency optical "
                "conductivity integrals will be truncated."
            )
            flex_warnings.append(msg_win_dc)
            _warnings.warn(msg_win_dc, UserWarning, stacklevel=2)
        use_fine_dc = bool(n_w_opt >= 2 and dw_local > 0.5 * kt and w_opt_base[0] < 0.0 < w_opt_base[-1])
        if use_fine_dc:
            w_dc_lo = max(float(w_opt_base[0]), -12.0 * kt)
            w_dc_hi = min(float(w_opt_base[-1]), +12.0 * kt)
            n_dc = max(81, int(math.ceil((w_dc_hi - w_dc_lo) / (0.2 * kt))) + 1)
            w_dc = np.linspace(w_dc_lo, w_dc_hi, n_dc, dtype=np.float64)
            dw_dc = _trapezoid_weights(w_dc)
            f_dc = _fermi_nu(w_dc)
            df_dc = (f_dc * (1.0 - f_dc)) / kt
        else:
            w_dc = w_opt_base
            dw_dc = dw_opt_base
            df_dc = df_dnu

        def _integrate_dc_trace(tr_arr: np.ndarray) -> float:
            if not use_fine_dc:
                return prefactor * float(np.sum(dw_opt_base * df_dnu * tr_arr))
            if n_w_opt >= 4:
                try:
                    from scipy.interpolate import CubicSpline

                    tr_fine = np.maximum(0.0, CubicSpline(w_opt_base, tr_arr)(w_dc))
                except Exception:
                    tr_fine = np.maximum(0.0, np.interp(w_dc, w_opt_base, tr_arr))
            else:
                tr_fine = np.maximum(0.0, np.interp(w_dc, w_opt_base, tr_arr))
            return prefactor * float(np.sum(dw_dc * df_dc * tr_fine))

        spec_mats = spec_mats_opt  # (N_k, N_w_opt, M, M)
        opt_sig = np.zeros((d_opt, opt_w.size), dtype=np.float64)

        for ax in range(d_opt):
            va = v_mats[ax]  # (N_k, M, M)
            # Precompute `B(k, w) = v_a(k) @ A(k, w)` (`(N_k, N_w_opt, M, M)`)!
            va_spec = np.einsum("kab,kwbc->kwac", va, spec_mats)
            for io, om_v in enumerate(opt_w):
                om_f = float(om_v)
                if om_f <= 1.0e-9:
                    tr_0 = np.real(np.einsum("kwab,kwba->w", va_spec, va_spec)) / float(n_k)
                    opt_sig[ax, io] = _integrate_dc_trace(tr_0)
                else:
                    # Linear interpolation of `va_spec(k, w + om_f)` along `w_opt_base`
                    w_shift = w_opt_base + om_f
                    in_win = (w_shift >= w_opt_base[0]) & (w_shift <= w_opt_base[-1])
                    if not np.any(in_win):
                        opt_sig[ax, io] = 0.0
                        continue
                    idx_hi = np.clip(np.searchsorted(w_opt_base, w_shift[in_win], side="right"), 1, n_w_opt - 1)
                    idx_lo = idx_hi - 1
                    alpha_i = (w_shift[in_win] - w_opt_base[idx_lo]) / np.maximum(1.0e-15, w_opt_base[idx_hi] - w_opt_base[idx_lo])
                    vs_shift = (1.0 - alpha_i)[None, :, None, None] * va_spec[:, idx_lo] + alpha_i[None, :, None, None] * va_spec[:, idx_hi]
                    vs_base = va_spec[:, in_win]
                    tr_w = np.real(np.einsum("kwab,kwba->w", vs_base, vs_shift)) / float(n_k)
                    if use_fine_dc and int(np.sum(in_win)) >= 2:
                        w_in = w_opt_base[in_win]
                        w_opt_lo = max(float(w_in[0]), -om_f - 12.0 * kt)
                        w_opt_hi = min(float(w_in[-1]), +12.0 * kt)
                        if w_opt_hi > w_opt_lo + 1.0e-12:
                            n_of = min(2001, max(81, int(math.ceil((w_opt_hi - w_opt_lo) / (0.25 * kt))) + 1))
                            w_of = np.linspace(w_opt_lo, w_opt_hi, n_of, dtype=np.float64)
                            dw_of = _trapezoid_weights(w_of)
                            if w_in.size >= 4:
                                try:
                                    from scipy.interpolate import CubicSpline

                                    tr_of = np.maximum(0.0, CubicSpline(w_in, tr_w)(w_of))
                                except Exception:
                                    tr_of = np.maximum(0.0, np.interp(w_of, w_in, tr_w))
                            else:
                                tr_of = np.maximum(0.0, np.interp(w_of, w_in, tr_w))
                            f_diff_of = (_fermi_nu(w_of) - _fermi_nu(w_of + om_f)) / om_f
                            opt_sig[ax, io] = prefactor * float(np.sum(dw_of * f_diff_of * tr_of))
                        else:
                            opt_sig[ax, io] = 0.0
                    else:
                        f_diff = (f_nu[in_win] - _fermi_nu(w_shift[in_win])) / om_f
                        opt_sig[ax, io] = prefactor * float(np.sum(dw_opt_base[in_win] * f_diff * tr_w))
            raw_opt_min = min(raw_opt_min, float(np.min(opt_sig[ax])) / max(1.0e-300, float(np.max(np.abs(opt_sig[ax])))))
            opt_sig[ax] = np.maximum(0.0, opt_sig[ax])

        dc_sig = opt_sig[:, 0].copy() if (opt_w.size > 0 and float(opt_w[0]) <= 1.0e-9) else np.array(
            [
                _integrate_dc_trace(
                    np.real(
                        np.einsum(
                            "kwab,kwba->w",
                            np.einsum("kab,kwbc->kwac", v_mats[ax], spec_mats),
                            np.einsum("kab,kwbc->kwac", v_mats[ax], spec_mats),
                        )
                    )
                    / float(n_k)
                )
                for ax in range(d_opt)
            ],
            dtype=np.float64,
        )

    dos_int = float(np.sum(dw * dos_tot))
    audit = {
        "input_converged": input_converged,
        "full_bz_mesh": is_full_bz,
        "num_k_points": n_k,
        "num_orbitals": m,
        "dos_integral_per_spin": dos_int,
        "expected_integral_per_spin": float(m),
        "window_capture_ratio": dos_int / float(max(1, m)),
        # `arpes_*` arrays are clipped at 0; these entries report the RAW values before clipping.
        "arpes_min_value": raw_arpes_min,
        "arpes_raw_min_rel": raw_arpes_min / max(1.0e-300, float(np.max(arpes_tot))),
        "strictly_nonnegative": bool(raw_arpes_min >= -1.0e-14),
        "sigma_raw_antihermitian_min_eig_meV": raw_ah_min_eig,
        "sigma_causal_projection_applied": bool(raw_ah_min_eig < 0.0),
        "sigma_causal_projection_rel_size": abs(min(0.0, raw_ah_min_eig)) / max(1.0e-300, raw_ah_scale),
        "optical_conductivity_raw_min_rel": raw_opt_min,
        "warnings": list(flex_warnings),
    }

    return FlexRealFrequencyResult(
        method_used=str(method),
        continuation_target=tgt,
        omegas_meV=w_real.copy(),
        k_points_frac=k_frac,
        k_path_distance=k_dist,
        eta_broadening_meV=eta,
        mu_meV=float(flex_result.mu),
        sigma_inf_meV=sig_inf_out,
        sigma_retarded_meV=sig_ret_out,
        greens_retarded_per_meV=g_ret_out,
        arpes_spectral_total_per_meV=arpes_tot,
        arpes_orbital_resolved_per_meV=arpes_orb,
        arpes_band_resolved_per_meV=arpes_band,
        dos_total_per_meV_per_spin=dos_tot,
        optical_omegas_meV=opt_w,
        optical_conductivity=opt_sig,
        optical_conductivity_unit=opt_unit,
        dc_conductivity=dc_sig,
        audit=audit,
        elapsed_s=time.perf_counter() - t0,
    )


def dmft_real_frequency_spectrum(
    dmft_result: EDDMFTResult,
    *,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    method: str = "maxent",
    eta_broadening_meV: float = 0.08,
) -> DMFTRealFrequencyResult:
    """
    Continues a converged single-band `EDDMFTResult` to the real frequency axis via **both**:
      1. **Dyson Self-Energy Continuation** (`Sigma(i*w_n) -> Sigma^R(omega)` plugged into the exact
         thermodynamic-limit Bethe / 2D-square lattice Hilbert transform, eliminating discrete
         star-bath poles), and
      2. **Direct Local Green's Function Continuation** (`G_loc(i*w_n) -> A_loc^{direct}(omega)`),
    reporting their L1 consistency and real-frequency quasiparticle renormalization `Z`.
    """
    t0 = time.perf_counter()
    dmft_ac_warnings: List[str] = []
    dmft_input_converged = bool(getattr(dmft_result, "converged", True))
    if not dmft_input_converged:
        msg_dc = (
            "Input EDDMFTResult did not converge (converged=False); "
            "real-frequency DMFT spectra continued from an unconverged solution may be unreliable."
        )
        dmft_ac_warnings.append(msg_dc)
        _warnings.warn(msg_dc, UserWarning, stacklevel=2)
    eta = max(1.0e-4, float(eta_broadening_meV))
    d_bw = float(dmft_result.half_bandwidth_meV)
    u_val = float(dmft_result.U_meV)
    mu_val = float(dmft_result.mu_meV)

    if omegas_meV is None:
        w_lim = max(2.5 * d_bw, abs(u_val) + 1.6 * d_bw)
        w_real = np.linspace(-w_lim, +w_lim, 301, dtype=np.float64)
    else:
        w_real = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
    dw = _trapezoid_weights(w_real)

    wn = np.asarray(dmft_result.matsubara_omegas_meV, dtype=np.float64)
    sig_iw = np.asarray(dmft_result.self_energy_matsubara_meV, dtype=np.complex128)
    gloc_iw = np.asarray(dmft_result.g_loc_matsubara, dtype=np.complex128)

    # Exact paramagnetic / spin-resolved Hartree & 2nd-moment asymptotes:
    # `Sigma_H = U * (n / 2)`, `Sigma_1 = U^2 * (n / 2) * (1 - n / 2)`!
    n_spin = 0.5 * float(dmft_result.occupancy)
    sig_h = u_val * n_spin if abs(u_val) > 1.0e-14 else 0.0
    sig_1 = (u_val * u_val) * n_spin * max(0.0, 1.0 - n_spin)

    if sig_1 <= 1.0e-10:
        sig_ret = np.full(w_real.size, sig_h, dtype=np.complex128)
        sig_audit: Dict[str, Any] = {"noninteracting": True}
    else:
        sig_dyn = sig_iw - sig_h
        res_sig = continue_matsubara(
            wn,
            sig_dyn,
            w_real,
            method=method,
            statistics="fermionic",
            eta_meV=eta,
            norm_m0=sig_1,
            project_noisy=True,
        )
        sig_ret = sig_h + res_sig.retarded_function
        sig_audit = dict(res_sig.causality_audit)

    zeta = (w_real + 1j * eta + mu_val) - sig_ret
    if str(dmft_result.lattice).strip().lower() == "bethe":
        g_dyson = _bethe_hilbert_transform(zeta, d_bw)
    else:
        t_v = float(dmft_result.t_meV)
        tp_v = float(dmft_result.t_prime_meV)
        ky = (np.arange(4096, dtype=np.float64) + 0.5) * (math.pi / 4096.0)
        cy = np.cos(ky)
        a_m = zeta[:, None] + (2.0 * t_v) * cy[None, :]
        b_m = (2.0 * t_v + 4.0 * tp_v * cy)[None, :]
        rt = np.sqrt(a_m - b_m) * np.sqrt(a_m + b_m)
        rt = np.where((np.imag(rt) * np.imag(a_m)) < 0.0, -rt, rt)
        g_dyson = np.mean(1.0 / rt, axis=1)

    a_dyson_raw = (-1.0 / math.pi) * np.imag(g_dyson)
    a_dyson = np.maximum(0.0, a_dyson_raw)
    res_gloc = continue_matsubara(
        wn,
        gloc_iw,
        w_real,
        method=method,
        statistics="fermionic",
        eta_meV=eta,
        norm_m0=1.0,
        project_noisy=True,
    )
    a_direct = res_gloc.spectral_density

    # Real-frequency quasiparticle weight `Z = [1 - d Re Sigma^R(w) / dw |_{w=0}]^{-1}`
    i0 = int(np.argmin(np.abs(w_real)))
    d_re_sig = float(np.gradient(np.real(sig_ret), w_real)[i0])
    if d_re_sig > 0.0:
        z_rf = float("nan")
        msg_z = (
            f"Real-frequency self-energy slope dRe Sigma^R/dw|_0 = {d_re_sig:+.3f} > 0 is unphysical "
            "(yields quasiparticle weight Z not in (0, 1]); setting quasiparticle_weight_z_real_freq to NaN."
        )
        dmft_ac_warnings.append(msg_z)
        sig_audit.setdefault("warnings", [])
        if isinstance(sig_audit["warnings"], list):
            sig_audit["warnings"].append(msg_z)
        _warnings.warn(msg_z, UserWarning, stacklevel=2)
    else:
        z_rf = float(1.0 / (1.0 - d_re_sig))

    # Sum rule and positivity audited on the RAW Dyson spectrum (the returned array is clipped at 0).
    sr_dyson = float(np.sum(dw * a_dyson_raw))
    dyson_raw_min = float(np.min(a_dyson_raw))
    sr_direct = float(np.sum(dw * a_direct))
    l1_diff = float(np.sum(dw * np.abs(a_dyson - a_direct)))

    return DMFTRealFrequencyResult(
        method_used=str(method),
        lattice=str(dmft_result.lattice),
        temperature_K=float(dmft_result.temperature_K),
        U_meV=u_val,
        mu_meV=mu_val,
        omegas_meV=w_real.copy(),
        eta_broadening_meV=eta,
        sigma_hartree_meV=sig_h,
        sigma_second_moment_meV2=sig_1,
        sigma_retarded_meV=sig_ret,
        g_loc_dyson_retarded=g_dyson,
        spectral_A_loc_dyson_per_meV=a_dyson,
        spectral_A_loc_direct_per_meV=a_direct,
        quasiparticle_weight_z_real_freq=z_rf,
        sum_rule_dyson=sr_dyson,
        sum_rule_direct=sr_direct,
        dyson_vs_direct_l1_diff=l1_diff,
        audit={
            "input_converged": dmft_input_converged,
            "self_energy_audit": sig_audit,
            "direct_gloc_audit": dict(res_gloc.causality_audit),
            "dyson_raw_min_value": dyson_raw_min,
            "dyson_strictly_nonnegative": bool(dyson_raw_min >= -1.0e-12),
            "dyson_sum_rule_after_clip": float(np.sum(dw * a_dyson)),
            "warnings": dmft_ac_warnings,
        },
        elapsed_s=time.perf_counter() - t0,
    )


def continue_dynamic_susceptibility(
    susceptibility: DynamicSusceptibility | np.ndarray,
    *,
    matsubara_omegas_meV: Sequence[float] | np.ndarray | None = None,
    pairs: PairBasis | None = None,
    tail_c2: np.ndarray | None = None,
    q_indices: Sequence[Tuple[int, int]] | None = None,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    pair_trace_mode: str = "total_density_trace",  # "total_density_trace" or "leading_eigenmode"
    method: str = "maxent",
    sigma_err: float | None = None,
) -> BosonicRealFrequencySusceptibilityResult:
    """
    Continues a Matsubara bosonic susceptibility (`DynamicSusceptibility` from `matsubara_bare_susceptibility`
    or `(N_W, n1, n2, P, P)` array from `matsubara_rpa`) at selected `q_indices` to causal real-frequency
    `chi''(q, omega)`, auditing both the static sum rule `chi(q, 0)` and the `f`-sum rule `C_2(q)`.
    """
    t0 = time.perf_counter()
    import warnings as _warnings
    if isinstance(susceptibility, DynamicSusceptibility):
        x_arr = np.asarray(susceptibility.x0, dtype=np.complex128)
        wm = np.asarray(susceptibility.omegas, dtype=np.float64)
        pb = susceptibility.pairs
        c2_arr: np.ndarray | None = np.asarray(susceptibility.tail, dtype=np.complex128)
    else:
        x_arr = np.asarray(susceptibility, dtype=np.complex128)
        if matsubara_omegas_meV is None:
            raise ValueError("matsubara_omegas_meV must be provided when susceptibility is a raw ndarray.")
        wm = np.asarray(matsubara_omegas_meV, dtype=np.float64).reshape(-1)
        pb = pairs
        c2_arr = None if tail_c2 is None else np.asarray(tail_c2, dtype=np.complex128)

    n_wm, n1, n2, p_sz, _ = x_arr.shape
    if q_indices is None:
        q_list = [(0, 0), (n1 // 2, 0), (n1 // 2, n2 // 2)]
        # Deduplicate while preserving order
        seen: set[Tuple[int, int]] = set()
        q_list = [q for q in q_list if not (q in seen or seen.add(q))]
    else:
        q_list = [(int(i1) % n1, int(i2) % n2) for i1, i2 in q_indices]

    # Identify density-pair indices `(a, a)` in `PairBasis` for physical total susceptibility `sum_{a,b} chi_{(aa),(bb)}`
    if pb is not None:
        dens_mask = np.asarray(pb.first) == np.asarray(pb.second)
        dens_idx = np.where(dens_mask)[0]
    else:
        dens_idx = np.arange(p_sz)

    mode = str(pair_trace_mode).strip().lower()
    if mode not in ("total_density_trace", "leading_eigenmode"):
        raise ValueError(f"pair_trace_mode must be 'total_density_trace' or 'leading_eigenmode' (got {pair_trace_mode!r}).")

    # Pre-extract scalar susceptibilities so automatic frequency window scales with spectral moments / decay
    scalar_q_list: List[np.ndarray] = []
    c2_q_list: List[float | None] = []
    for i1, i2 in q_list:
        xq_m = x_arr[:, i1, i2]
        if mode == "leading_eigenmode":
            x0_h = 0.5 * (xq_m[0] + np.conj(xq_m[0].T))
            _ev, ec = np.linalg.eigh(x0_h)
            v_lead = ec[:, -1]
            s_iw = np.einsum("a,mab,b->m", np.conj(v_lead), xq_m, v_lead)
            c2_v = float(np.real(np.conj(v_lead) @ c2_arr[i1, i2] @ v_lead)) if c2_arr is not None else None
        else:
            sub_iw = xq_m[:, dens_idx][:, :, dens_idx]
            s_iw = np.sum(sub_iw, axis=(1, 2))
            c2_v = float(np.real(np.sum(c2_arr[i1, i2][np.ix_(dens_idx, dens_idx)]))) if c2_arr is not None else None
        scalar_q_list.append(s_iw)
        c2_q_list.append(c2_v)

    if omegas_meV is None:
        w_char_est = 0.0
        w_bw_est = 0.0
        pos_wm_mask = wm > 1.0e-12
        wm_pos = wm[pos_wm_mask]
        for s_iw, c2_v in zip(scalar_q_list, c2_q_list):
            c0_v = float(np.real(s_iw[0]))
            if c0_v <= 1.0e-30:
                continue
            if c2_v is not None and c2_v > 0.0:
                w_char_est = max(w_char_est, math.sqrt(c2_v / c0_v))
            elif n_wm > 2:
                c2_tail = float((wm[-1] ** 2) * np.real(s_iw[-1]))
                if c2_tail > 0.0:
                    w_char_est = max(w_char_est, math.sqrt(c2_tail / c0_v))
                # Also estimate half-decay scale of Re chi(i*Omega_m)
                re_s = np.real(s_iw)
                below_half = np.where(re_s <= 0.5 * c0_v)[0]
                if below_half.size > 0:
                    w_char_est = max(w_char_est, float(wm[int(below_half[0])]))
            # High-frequency moment ratio sqrt(C_4 / C_2) from tail W^2 Re chi(iW) = C_2 - C_4 / W^2:
            # invariant to RPA Stoner enhancement of chi(0), preventing window clipping near Stoner instability.
            if wm_pos.size >= 4:
                n_t_s = max(4, wm_pos.size // 2)
                wt = wm_pos[-n_t_s:]
                st_re = np.real(s_iw[pos_wm_mask][-n_t_s:])
                y_m = (wt * wt) * st_re
                design_m = np.column_stack([np.ones_like(wt), -1.0 / (wt * wt)])
                coef_m, _, _, _ = np.linalg.lstsq(design_m, y_m, rcond=None)
                c2_fit, c4_fit = float(coef_m[0]), float(coef_m[1])
                if c2_fit > 1.0e-30 and c4_fit > 0.0:
                    w_bw_est = max(w_bw_est, math.sqrt(c4_fit / c2_fit))
        w_lim = max(3.5 * w_char_est, 2.5 * w_bw_est)
        if w_lim <= 0.0:
            w_lim = 0.45 * float(np.max(wm)) if wm.size > 1 else 100.0
        if w_lim <= 0.0:
            w_lim = 100.0
        if w_char_est > 0.0:
            n_def = min(1201, max(301, 2 * int(math.ceil(w_lim / max(1.0e-12, 0.15 * w_char_est))) + 1))
        else:
            n_def = 301
        w_real = np.linspace(-w_lim, +w_lim, n_def, dtype=np.float64)
    else:
        w_real = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
    n_q = len(q_list)
    n_w = int(w_real.size)
    dw_real = _trapezoid_weights(w_real)

    q_frac = np.array([[float(i1) / float(n1), float(i2) / float(n2)] for i1, i2 in q_list], dtype=np.float64)
    chi_im_out = np.zeros((n_q, n_w), dtype=np.float64)
    chi_re_out = np.zeros((n_q, n_w), dtype=np.float64)
    b_rel_out = np.zeros((n_q, n_w), dtype=np.float64)
    slope_out = np.zeros(n_q, dtype=np.float64)
    st_tgt = np.zeros(n_q, dtype=np.float64)
    st_meas = np.zeros(n_q, dtype=np.float64)
    c2_tgt: np.ndarray | None = np.zeros(n_q, dtype=np.float64) if c2_arr is not None else None
    c2_meas = np.zeros(n_q, dtype=np.float64)
    i_zero = int(np.argmin(np.abs(w_real)))

    all_input_causal = True
    susc_warnings: List[str] = []
    for iq, (i1, i2) in enumerate(q_list):
        scalar_iw = scalar_q_list[iq]
        if c2_tgt is not None and c2_q_list[iq] is not None:
            c2_tgt[iq] = float(c2_q_list[iq])

        chi0_val = float(np.real(scalar_iw[0]))
        st_tgt[iq] = chi0_val
        # Audit bosonic Matsubara causality: Re chi(i*Omega_m) >= 0 and non-increasing with Omega_m >= 0
        ord_wm = np.argsort(wm)
        re_ord = np.real(scalar_iw[ord_wm])
        scale_c = float(np.max(np.abs(re_ord)))
        if sigma_err is not None:
            se_s = float(sigma_err) if isinstance(sigma_err, (int, float, np.floating, np.integer)) else float(np.max(np.asarray(sigma_err, dtype=np.float64)))
            neg_viol = float(np.min(re_ord)) < -3.5 * se_s
            mono_viol = re_ord.size >= 2 and float(np.max(np.diff(re_ord))) > 3.5 * math.sqrt(2.0) * se_s
        else:
            neg_viol = scale_c > 0.0 and float(np.min(re_ord)) < -1.0e-8 * scale_c
            mono_viol = scale_c > 0.0 and re_ord.size >= 2 and float(np.max(np.diff(re_ord))) > 1.0e-6 * scale_c
        if neg_viol or mono_viol:
            all_input_causal = False
            msg_c = (
                f"Bosonic Matsubara susceptibility at q_index=({i1},{i2}) violates causal monotonicity/positivity "
                "(Re chi(i*Omega_m) must be non-negative and non-increasing with Omega_m)."
            )
            susc_warnings.append(msg_c)
            _warnings.warn(msg_c, UserWarning, stacklevel=2)
        if chi0_val <= 1.0e-30:
            continue

        # Estimate default spectral width from `sqrt(C_2 / chi(0))` when available!
        def_w: float | None = None
        if c2_tgt is not None and c2_tgt[iq] > 1.0e-30:
            def_w = max(1.0, math.sqrt(float(c2_tgt[iq]) / chi0_val))
        elif n_wm > 2:
            c2_est = float((wm[-1] ** 2) * np.real(scalar_iw[-1]))
            if c2_est > 1.0e-30:
                def_w = max(1.0, math.sqrt(c2_est / chi0_val))

        if str(method).strip().lower() == "maxent":
            res_q = continue_maxent(
                wm,
                scalar_iw,
                w_real,
                statistics="bosonic",
                sigma_err=sigma_err,
                norm_m0=chi0_val,
                default_width_meV=def_w,
            )
        else:
            res_q = continue_matsubara(
                wm,
                scalar_iw,
                w_real,
                method=method,
                statistics="bosonic",
                sigma_err=sigma_err,
                norm_m0=chi0_val,
            )

        assert res_q.bosonic_relaxation_density is not None
        chi_im_out[iq] = res_q.spectral_density
        chi_re_out[iq] = np.real(res_q.retarded_function)
        b_rel_out[iq] = res_q.bosonic_relaxation_density
        slope_out[iq] = math.pi * float(res_q.bosonic_relaxation_density[i_zero])
        st_meas[iq] = float(res_q.zero_moment_measured)
        c2_meas[iq] = float(res_q.second_moment_measured)

        # Check for spectral weight pile-up near +-omega_max (in both B(w) and |chi''(w)|)
        w_abs_edge = float(np.max(np.abs(w_real)))
        tot_b_wt = float(np.sum(dw_real * np.maximum(0.0, b_rel_out[iq])))
        tot_im_wt = float(np.sum(dw_real * np.abs(chi_im_out[iq])))
        if tot_b_wt > 0.0 and w_abs_edge > 0.0:
            edge_mask = np.abs(w_real) >= 0.9 * w_abs_edge
            edge_frac_b = float(np.sum(dw_real[edge_mask] * np.maximum(0.0, b_rel_out[iq][edge_mask]))) / tot_b_wt
            edge_frac_im = (
                float(np.sum(dw_real[edge_mask] * np.abs(chi_im_out[iq][edge_mask]))) / tot_im_wt
                if tot_im_wt > 0.0
                else 0.0
            )
            edge_frac = max(edge_frac_b, edge_frac_im)
            if edge_frac > 0.03:
                msg_e = (
                    f"Susceptibility spectral weight piles up near the frequency window edge +- {w_abs_edge:.1f} meV "
                    f"({100.0 * edge_frac:.1f}% in outer 10%); widen omegas_meV."
                )
                susc_warnings.append(msg_e)
                _warnings.warn(msg_e, UserWarning, stacklevel=2)

    max_sr_err = float(np.max(np.abs(st_meas - st_tgt) / np.maximum(1.0e-30, st_tgt)))
    audit: Dict[str, Any] = {
        "num_q_points": n_q,
        "max_static_sum_rule_rel_error": max_sr_err,
        "all_dissipative_causal": bool(all_input_causal and np.min(b_rel_out) >= -1.0e-14),
        "warnings": susc_warnings,
    }
    if c2_tgt is not None:
        nz = c2_tgt > 1.0e-8
        if np.any(nz):
            audit["max_f_sum_c2_rel_diff"] = float(np.max(np.abs(c2_meas[nz] - c2_tgt[nz]) / c2_tgt[nz]))

    return BosonicRealFrequencySusceptibilityResult(
        method_used=str(method),
        omegas_meV=w_real.copy(),
        q_indices=q_list,
        q_points_frac=q_frac,
        pair_trace_mode=mode,
        chi_imag=chi_im_out,
        chi_real=chi_re_out,
        relaxation_density=b_rel_out,
        low_freq_slope_per_meV2=slope_out,
        static_chi_target=st_tgt,
        static_chi_measured=st_meas,
        f_sum_c2_target=c2_tgt,
        f_sum_c2_measured=c2_meas,
        audit=audit,
        elapsed_s=time.perf_counter() - t0,
    )
