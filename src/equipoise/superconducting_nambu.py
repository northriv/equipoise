# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Superconducting Ordered-State (`T < T_inst`) Nonlinear Nambu Solvers, Bogoliubov Quasiparticle
Spectroscopy (STM Tunneling DOS / dI/dV & ARPES), and Superconducting NMR / NQR Relaxation Engine
(`equipoise.superconducting_nambu`).

Extends Equipoise's normal-state fluctuation-pairing suite (`fluctuation_pairing`,
`fluctuation_eliashberg`, `fluctuation_flex_gap`, `fluctuation_instability`, `fluctuation_nmr`)
into the symmetry-broken superconducting phase below the instability threshold `lambda_max(T) > 1`:

1. **Full-BZ Multi-Orbital Self-Consistent Nambu-BdG (`run_nambu_bdg`)**:
   Solves the unrestricted `2M x 2M` Hermitian Bogoliubov-de Gennes Hamiltonian in the spinful
   Nambu spinor basis `Psi_k = (c_{k,up}, c^dag_{-k,dn})^T` (zero double-counting across the BZ)
   with exact linearized-Arnoldi irrep auto-seeding, Pulay/DIIS acceleration, canonical fixed-density
   chemical potential updates, variational Helmholtz/grand-potential condensation energy audit
   (`Delta F <= 0`), and point-group symmetry classification (`A1g` / `B1g` / `s+-`).

2. **Fermi-Surface Nonlinear Matsubara Nambu-Eliashberg (`solve_nonlinear_eliashberg`,
   `run_nonlinear_eliashberg`)**:
   Solves the coupled nonlinear Matsubara equations for `phi_j(i w_n) = Z_j(i w_n) Delta_j(i w_n)`
   and `Z_j(i w_n)` with Nambu denominator `D_j(n) = sqrt((w_n Z_j(n))^2 + |phi_j(n)|^2)`,
   bifurcating continuously from `solve_linearized_eliashberg` at `lambda_max(T_inst) = 1`.

3. **Bogoliubov Spectroscopy (`compute_superconducting_spectroscopy`)**:
   Per-spin orbital-resolved & total tunneling DOS `N_SC(w)` (resolving U-shaped full gaps in
   `s++` / `s+-` vs V-shaped nodal DOS in `d_{x^2-y^2}`), thermally broadened STM `dI/dV(eV; T)`,
   and Bogoliubov ARPES `A_SC(k, w)`.

4. **Superconducting Gor'kov Spin Susceptibility & NMR `1 / (T_1 T)` (`superconducting_nmr_observables`,
   `scan_superconducting_temperature_evolution`)**:
   Full multi-orbital normal (`-G G`) + anomalous (`+F F^dag`) Nambu spin bubble `X0^SC(q)` and
   spectral slope `Y0^SC(q)` with Type-II spin-singlet coherence factors and optional superconducting
   RPA enhancement, capturing:
     * Yosida spin Knight shift suppression `K_s(T) -> 0`;
     * Hebel-Slichter coherence peak in isotropic `s++`;
     * Coherence-peak suppression in sign-reversing `d_{x^2-y^2}` and bilayer `s+-`.

Scope & Guardrails
------------------
Mean-field / Eliashberg order-parameter approximations (`tc_claim_refused = True`): reported
instability scales `kT_inst` are properties of the chosen approximation and mesh, not claims of
a real material's `T_c`. Spin-triplet superconducting NMR (`channel="triplet"`) is deterministically
refused in the isotropic spin-rotation-invariant engine because triplet Knight shifts and `1/T_1`
depend on the `d`-vector orientation relative to the applied magnetic field `B`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .abinitio import WannierTightBinding
from .fluctuation_eliashberg import (
    _extend as _eliashberg_extend,
    solve_linearized_eliashberg,
    streamed_dynamic_vertices,
)
from .fluctuation_flex import FlexResult
from .fluctuation_flex_gap import _arnoldi_largest
from .fluctuation_nmr import (
    NuclearSite,
    _HBAR_EV_S,
    _H_EV_S,
    _K_B_EV_PER_K,
    _MU_B_EV_PER_T,
    _form_factors,
    korringa_constant_s_K,
)
from .fluctuation_pairing import (
    FermiSurface,
    FluctuationPairingRefusal,
    GapSolution,
    InteractionKernel,
    NormalState,
    PairBasis,
    _bilinear,
    _fermi,
    _lindhard,
    _mesh_k,
    _mesh_permutation,
    _q_grid,
    _stoner_spectra,
    bare_susceptibility,
    classify_pairing_symmetry,
    detect_point_group,
    fermi_surface,
    normal_state,
    same_site_pairs,
    stoner_factors,
)
from .resonance import MU_B_PER_ION_TO_EMU_PER_MOL, knight_shift_from_susceptibility
from .units import EV_TO_J, MEV_TO_J, PLANCK_HBAR_J_S, energy_to_mev

_MU0_SI: float = 4.0e-7 * math.pi

__all__ = [
    "NambuBdGResult",
    "NonlinearEliashbergResult",
    "SuperconductingSpectroscopyResult",
    "SuperfluidStiffnessResult",
    "PearlScreeningResult",
    "DynamicNambuSpinSusceptibilityResult",
    "ElectronicRamanResult",
    "pauli_project_orbital_gap",
    "lift_fermi_surface_gap_to_mesh",
    "calibrate_nambu_coupling_to_instability",
    "run_nambu_bdg",
    "solve_nonlinear_eliashberg",
    "run_nonlinear_eliashberg",
    "compute_superconducting_spectroscopy",
    "build_2d_bz_arpes_path",
    "compute_bogoliubov_arpes_cut",
    "compute_superfluid_stiffness",
    "compute_pearl_and_london_lengths",
    "estimate_bkt_temperature",
    "compute_superconducting_electronic_raman",
    "nambu_spin_susceptibility_and_slope",
    "compute_nambu_dynamic_spin_susceptibility",
    "superconducting_nmr_observables",
    "scan_superconducting_temperature_evolution",
]


def _try_load_nambu_cpp() -> Any:
    try:
        import equipoise_cpp as _cpp  # type: ignore[import-not-found]

        if hasattr(_cpp, "evaluate_nambu_bdg_mesh_cpp") and hasattr(_cpp, "compute_nambu_spin_response_mesh_cpp"):
            return _cpp
    except Exception:
        pass
    return None


def _normalize_nk2(nk: int | Sequence[int]) -> Tuple[int, int]:
    if isinstance(nk, (int, np.integer)):
        n = int(nk)
        if n < 2:
            raise ValueError("nk must be >= 2.")
        return (n, n)
    tup = tuple(int(x) for x in nk)
    if len(tup) != 2 or tup[0] < 2 or tup[1] < 2:
        raise ValueError(f"nk must be an int >= 2 or 2-tuple of ints >= 2 (got {nk!r}).")
    return (tup[0], tup[1])


def _minus_k_2d(arr: np.ndarray) -> np.ndarray:
    """Reverses `(k1, k2) -> (-k1 mod n1, -k2 mod n2)` on leading two axes."""
    n1, n2 = int(arr.shape[0]), int(arr.shape[1])
    i1 = (-np.arange(n1)) % n1
    i2 = (-np.arange(n2)) % n2
    return arr[i1][:, i2]


def pauli_project_orbital_gap(delta_k: np.ndarray, *, channel: str = "singlet") -> np.ndarray:
    """Projects orbital gap `Delta_{ab}(k)` onto Pauli subspace `Delta_{ab}(k) = s Delta_{ba}(-k)`."""
    ch = str(channel).strip().lower()
    if ch not in ("singlet", "triplet"):
        raise ValueError("channel must be 'singlet' or 'triplet'.")
    sgn = 1.0 if ch == "singlet" else -1.0
    d = np.asarray(delta_k, dtype=np.complex128)
    d_mk_t = np.swapaxes(_minus_k_2d(d), -1, -2)
    return 0.5 * (d + sgn * d_mk_t)


def _pauli_symmetry_error(delta_k: np.ndarray, channel: str) -> float:
    sgn = 1.0 if channel == "singlet" else -1.0
    d = np.asarray(delta_k, dtype=np.complex128)
    scale = max(float(np.max(np.abs(d))), 1.0e-300)
    d_mk_t = np.swapaxes(_minus_k_2d(d), -1, -2)
    return float(np.max(np.abs(d - sgn * d_mk_t))) / scale


def _resize_delta_fourier(delta_old: np.ndarray, target_nk: Tuple[int, int]) -> np.ndarray:
    """Resizes `(n1_old, n2_old, M, M)` gap to `(n1_new, n2_new, M, M)` via centered 2D FFT."""
    o1, o2, m, _ = delta_old.shape
    t1, t2 = target_nk
    if (o1, o2) == (t1, t2):
        return delta_old.copy()
    r_old = np.fft.fftshift(np.fft.ifft2(delta_old, axes=(0, 1)), axes=(0, 1))
    r_new = np.zeros((t1, t2, m, m), dtype=np.complex128)
    c1, c2 = min(o1, t1), min(o2, t2)
    so1, so2 = (o1 - c1) // 2, (o2 - c2) // 2
    st1, st2 = (t1 - c1) // 2, (t2 - c2) // 2
    r_new[st1 : st1 + c1, st2 : st2 + c2] = r_old[so1 : so1 + c1, so2 : so2 + c2]
    return np.fft.fft2(np.fft.ifftshift(r_new, axes=(0, 1)), axes=(0, 1))


def _diis_extrapolate(xs: List[np.ndarray], rs: List[np.ndarray]) -> np.ndarray | None:
    """Pulay DIIS linear combination of iterates `xs` minimizing `||sum_i c_i r_i||_2` s.t. `sum c_i = 1`."""
    m_full = len(rs)
    if m_full < 2:
        return None
    for start in range(0, m_full - 1):
        xs_sub = xs[start:]
        rs_sub = rs[start:]
        m = len(rs_sub)
        b = np.zeros((m + 1, m + 1), dtype=np.float64)
        for i in range(m):
            for j in range(i, m):
                v = float(np.real(np.vdot(rs_sub[i], rs_sub[j])))
                b[i, j] = v
                b[j, i] = v
        scale = max(float(np.max(np.abs(b[:m, :m]))), 1.0e-300)
        b[:m, :m] /= scale
        for i in range(m):
            b[i, i] += 1.0e-10
        b[:m, m] = -1.0
        b[m, :m] = -1.0
        rhs = np.zeros(m + 1, dtype=np.float64)
        rhs[m] = -1.0
        try:
            sol = np.linalg.solve(b, rhs)
        except np.linalg.LinAlgError:
            continue
        coeffs = sol[:m]
        if not np.all(np.isfinite(coeffs)) or float(np.sum(np.abs(coeffs))) > 100.0:
            continue
        out = np.zeros_like(xs_sub[-1])
        for c, x in zip(coeffs, xs_sub):
            out = out + float(c) * x
        return out
    return None


# =============================================================================
# 1. Dataclasses
# =============================================================================


@dataclass
class NambuBdGResult:
    """Self-consistent (or fixed-gap) multi-orbital 2M x 2M Nambu-BdG superconducting state."""

    wtb: WannierTightBinding
    kernel: InteractionKernel | None
    channel: str
    pairing_source: str
    nk: Tuple[int, int]
    kT: float
    mu: float
    mu_normal: float
    density: float
    orbital_occupations: np.ndarray  # (M,) both spins
    delta_k: np.ndarray  # (n1, n2, M, M)
    phi_k: np.ndarray  # (n1, n2, M, M) <c_{-k,b,dn} c_{k,a,up}>
    evals: np.ndarray  # (n1, n2, 2M)
    u_mat: np.ndarray  # (n1, n2, M, 2M)
    v_mat: np.ndarray  # (n1, n2, M, 2M)
    h_k: np.ndarray  # (n1, n2, M, M)
    superconducting: bool
    converged: bool
    iterations: int
    residual: float
    linearized_eigenvalue: float | None
    vertex_scale: float
    max_gap: float
    fs_rms_gap: float
    min_quasiparticle_energy_on_fs: float
    grand_potential_sc: float
    grand_potential_normal: float
    condensation_energy: float  # F_SC - F_N (fixed density) or Omega_SC - Omega_N (fixed mu) <= 0
    pauli_symmetry_error: float
    symmetry_classification: Dict[str, Any] | None = None
    energy_unit: str = "eV"
    tc_claim_refused: bool = True
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "channel": self.channel,
            "pairing_source": self.pairing_source,
            "nk": list(self.nk),
            "kT": float(self.kT),
            "mu": float(self.mu),
            "mu_normal": float(self.mu_normal),
            "density": float(self.density),
            "orbital_occupations": [float(x) for x in self.orbital_occupations],
            "superconducting": bool(self.superconducting),
            "converged": bool(self.converged),
            "iterations": int(self.iterations),
            "residual": float(self.residual),
            "linearized_eigenvalue": (None if self.linearized_eigenvalue is None else float(self.linearized_eigenvalue)),
            "vertex_scale": float(self.vertex_scale),
            "max_gap": float(self.max_gap),
            "fs_rms_gap": float(self.fs_rms_gap),
            "min_quasiparticle_energy_on_fs": float(self.min_quasiparticle_energy_on_fs),
            "grand_potential_sc": float(self.grand_potential_sc),
            "grand_potential_normal": float(self.grand_potential_normal),
            "condensation_energy": float(self.condensation_energy),
            "pauli_symmetry_error": float(self.pauli_symmetry_error),
            "symmetry_classification": self.symmetry_classification,
            "energy_unit": self.energy_unit,
            "tc_claim_refused": bool(self.tc_claim_refused),
            "warnings": list(self.warnings),
        }


@dataclass
class NonlinearEliashbergResult:
    """Nonlinear even-frequency Matsubara Nambu-Eliashberg solution on the Fermi surface."""

    phi: np.ndarray  # (N, n_fs) anomalous self-energy phi = Z * Delta on w_n > 0
    z: np.ndarray  # (N, n_fs) nonlinear mass renormalization Z(i w_n)
    delta: np.ndarray  # (N, n_fs) Delta(i w_n) = phi / Z
    omegas: np.ndarray  # (N,)
    kT: float
    channel: str
    superconducting: bool
    converged: bool
    iterations: int
    residual: float
    linearized_eigenvalue: float
    max_gap_omega0: float
    fs_rms_gap_omega0: float
    parity_error: float
    symmetry_classification: Dict[str, Any] | None = None
    tc_claim_refused: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kT": float(self.kT),
            "channel": self.channel,
            "n_matsubara": int(self.omegas.size),
            "n_fs": int(self.phi.shape[1]) if self.phi.ndim == 2 else 0,
            "superconducting": bool(self.superconducting),
            "converged": bool(self.converged),
            "iterations": int(self.iterations),
            "residual": float(self.residual),
            "linearized_eigenvalue": float(self.linearized_eigenvalue),
            "max_gap_omega0": float(self.max_gap_omega0),
            "fs_rms_gap_omega0": float(self.fs_rms_gap_omega0),
            "parity_error": float(self.parity_error),
            "symmetry_classification": self.symmetry_classification,
            "tc_claim_refused": bool(self.tc_claim_refused),
        }


@dataclass
class SuperconductingSpectroscopyResult:
    """Bogoliubov tunneling DOS, thermal STM dI/dV, and optional ARPES A_SC(k, w)."""

    omegas: np.ndarray
    dos_per_spin: np.ndarray  # (N_w,)
    dos_normal_per_spin: np.ndarray  # (N_w,)
    dos_orbital_per_spin: np.ndarray  # (N_w, M)
    didv_total: np.ndarray  # (N_w,) both spins
    didv_normalized: np.ndarray  # (N_w,) dI/dV_SC / dI/dV_N
    zero_bias_dos_ratio: float
    coherence_peak_omega: float
    gap_morphology: str
    spectral_sum_rule_per_spin: float
    eta: float
    kernel_type: str
    arpes_k_path: np.ndarray | None = None
    arpes_a_kw: np.ndarray | None = None
    arpes_a_kw_normal: np.ndarray | None = None
    eliashberg_pade_dos: np.ndarray | None = None


# =============================================================================
# 2. Low-level Nambu-BdG Mesh Evaluation (C++20 + Pure-Python Fallback)
# =============================================================================


def _evaluate_nambu_bdg_mesh_py(
    h_k: np.ndarray,
    delta_k: np.ndarray,
    mu: float,
    kT: float,
) -> Dict[str, Any]:
    n1, n2, m, _ = h_k.shape
    nb = 2 * m
    eye_m = np.eye(m, dtype=np.complex128).reshape(1, 1, m, m)
    xi_k = h_k - float(mu) * eye_m
    xi_mk_t = np.swapaxes(_minus_k_2d(xi_k), -1, -2)

    h_bdg = np.empty((n1, n2, nb, nb), dtype=np.complex128)
    h_bdg[..., :m, :m] = xi_k
    h_bdg[..., m:, m:] = -xi_mk_t
    h_bdg[..., :m, m:] = delta_k
    h_bdg[..., m:, :m] = np.conj(np.swapaxes(delta_k, -1, -2))
    h_bdg = 0.5 * (h_bdg + np.conj(np.swapaxes(h_bdg, -1, -2)))

    evals, vecs = np.linalg.eigh(h_bdg)
    u_mat = np.ascontiguousarray(vecs[..., :m, :], dtype=np.complex128)
    v_mat = np.ascontiguousarray(vecs[..., m:, :], dtype=np.complex128)

    x = evals / float(kT)
    f = _fermi(x)
    omf = _fermi(-x)

    phi_k = np.einsum("ijaw,ijbw,ijw->ijab", u_mat, np.conj(v_mat), f)
    occ_k = np.sum(
        (np.abs(u_mat) ** 2) * f[:, :, None, :] + (np.abs(v_mat) ** 2) * omf[:, :, None, :],
        axis=-1,
    )
    orbital_occ = np.mean(occ_k, axis=(0, 1))
    density = float(np.sum(orbital_occ))

    tr_xi = np.real(np.trace(xi_k, axis1=-2, axis2=-1))
    om_log = np.sum(np.minimum(0.0, x) - np.log1p(np.exp(-np.abs(x))), axis=-1)
    omega_kp = float(np.mean(tr_xi + float(kT) * om_log))
    return {
        "evals": evals,
        "u_mat": u_mat,
        "v_mat": v_mat,
        "phi_k": phi_k,
        "orbital_occupations": np.asarray(orbital_occ, dtype=np.float64),
        "density": density,
        "omega_kin_pair": omega_kp,
    }


def _evaluate_nambu_bdg_mesh(
    h_k: np.ndarray,
    delta_k: np.ndarray,
    mu: float,
    kT: float,
    *,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    cpp_mod = _try_load_nambu_cpp() if bool(use_cpp) else None
    if cpp_mod is not None:
        return cpp_mod.evaluate_nambu_bdg_mesh_cpp(
            h_k=np.ascontiguousarray(h_k, dtype=np.complex128),
            delta_k=np.ascontiguousarray(delta_k, dtype=np.complex128),
            mu=float(mu),
            kT=float(kT),
        )
    return _evaluate_nambu_bdg_mesh_py(h_k, delta_k, float(mu), float(kT))


def _solve_mu_nambu(
    h_k: np.ndarray,
    delta_k: np.ndarray,
    target_density: float,
    kT: float,
    mu_guess: float,
    *,
    use_cpp: bool = True,
    tol: float = 1.0e-10,
) -> Tuple[float, Dict[str, Any]]:
    """Canonical chemical potential root-finder at fixed `target_density` (both spins)."""
    ev0 = _evaluate_nambu_bdg_mesh(h_k, delta_k, mu_guess, kT, use_cpp=use_cpp)
    if abs(ev0["density"] - target_density) <= tol:
        return float(mu_guess), ev0

    step = max(0.25, 2.0 * float(kT))
    lo, hi = float(mu_guess), float(mu_guess)
    d_lo, d_hi = ev0["density"], ev0["density"]
    if d_lo < target_density:
        for _ in range(40):
            hi += step
            ev_hi = _evaluate_nambu_bdg_mesh(h_k, delta_k, hi, kT, use_cpp=use_cpp)
            d_hi = ev_hi["density"]
            if d_hi >= target_density:
                break
            lo, d_lo = hi, d_hi
            step *= 2.0
    else:
        for _ in range(40):
            lo -= step
            ev_lo = _evaluate_nambu_bdg_mesh(h_k, delta_k, lo, kT, use_cpp=use_cpp)
            d_lo = ev_lo["density"]
            if d_lo <= target_density:
                break
            hi, d_hi = lo, d_lo
            step *= 2.0

    best_mu = float(mu_guess)
    best_ev = ev0
    for _ in range(60):
        # Safeguarded secant / bisection step
        if abs(d_hi - d_lo) > 1.0e-14:
            frac = (target_density - d_lo) / (d_hi - d_lo)
            if 0.1 < frac < 0.9:
                mid = lo + frac * (hi - lo)
            else:
                mid = 0.5 * (lo + hi)
        else:
            mid = 0.5 * (lo + hi)
        ev_m = _evaluate_nambu_bdg_mesh(h_k, delta_k, mid, kT, use_cpp=use_cpp)
        dm = ev_m["density"]
        best_mu, best_ev = mid, ev_m
        if abs(dm - target_density) <= tol or abs(hi - lo) <= 1.0e-14 * max(1.0, abs(mid)):
            break
        if dm < target_density:
            lo, d_lo = mid, dm
        else:
            hi, d_hi = mid, dm
    return best_mu, best_ev


# =============================================================================
# 3. Gauge-Invariant FS Gap Lift, Static Pairing Kernel, & Calibration
# =============================================================================


def lift_fermi_surface_gap_to_mesh(
    ns: NormalState,
    fs: FermiSurface,
    fs_gap: np.ndarray,
    *,
    channel: str = "singlet",
    pair_cutoff_energy: float | None = None,
) -> np.ndarray:
    """
    Lifts a Fermi-surface gap `fs_gap[(n_fs,)]` onto the full 2D `(n1, n2, M, M)` orbital mesh
    using the gauge-invariant band projector `P_{nu, ab}(k) = u_{a, nu}(k) conj(u_{b, nu}(k))`.
    """
    g_arr = np.asarray(fs_gap, dtype=np.complex128).reshape(-1)
    if g_arr.shape[0] != fs.size:
        raise ValueError(f"fs_gap length {g_arr.shape[0]} does not match fs.size {fs.size}.")
    n1, n2 = ns.nk
    m = ns.num_orb
    k_mesh = _mesh_k(n1, n2)  # (nk, 2)
    sigma_k = 1.25 / float(min(fs.nk_fs))
    inv_2sig2 = 0.5 / (sigma_k * sigma_k)

    delta_k = np.zeros((n1, n2, m, m), dtype=np.complex128)
    for nu in np.unique(fs.band):
        sel = fs.band == nu
        k_nu = fs.k[sel]  # (n_nu, 2)
        g_nu = g_arr[sel]
        w_fs = fs.weight[sel]
        diff = k_mesh[:, None, :] - k_nu[None, :, :]
        diff = diff - np.round(diff)
        d2 = np.sum(diff * diff, axis=-1)  # (nk, n_nu)
        # Shift by per-row minimum d2 for numerical stability far from FS
        d2_min = np.min(d2, axis=1, keepdims=True)
        wt = np.exp(-np.minimum((d2 - d2_min) * inv_2sig2, 80.0)) * w_fs[None, :]
        wt_sum = np.maximum(np.sum(wt, axis=1), 1.0e-300)
        d_nu = (wt @ g_nu) / wt_sum
        d_nu_grid = d_nu.reshape(n1, n2)
        if pair_cutoff_energy is not None and float(pair_cutoff_energy) > 0.0:
            oc = float(pair_cutoff_energy)
            d_nu_grid = d_nu_grid / (1.0 + (ns.xi[..., int(nu)] / oc) ** 4)
        u_nu = ns.evecs[..., int(nu)]  # (n1, n2, M)
        proj = u_nu[..., :, None] * np.conj(u_nu)[..., None, :]  # gauge-invariant P_nu(k)
        delta_k = delta_k + d_nu_grid[..., None, None] * proj
    return pauli_project_orbital_gap(delta_k, channel=channel)


def _window_matrix_k(ns: NormalState, pair_cutoff_energy: float | None) -> Tuple[np.ndarray | None, np.ndarray | None]:
    if pair_cutoff_energy is None:
        return None, None
    oc = float(pair_cutoff_energy)
    if oc <= 0.0:
        raise ValueError("pair_cutoff_energy must be positive when provided.")
    w_band = 1.0 / np.sqrt(1.0 + (ns.xi / oc) ** 4)
    c_k = np.einsum("ijan,ijn,ijbn->ijab", ns.evecs, w_band, np.conj(ns.evecs))
    c_mk_t = np.swapaxes(_minus_k_2d(c_k), -1, -2)
    return c_k, c_mk_t


def _build_static_pairing_kernel_r(
    ns: NormalState,
    kernel: InteractionKernel,
    *,
    channel: str = "singlet",
    pairing_source: str = "rpa",
    flex_result: FlexResult | None = None,
    x0_override: np.ndarray | None = None,
    x0_charge_override: np.ndarray | None = None,
    vertex_scale: float = 1.0,
    use_cpp: bool = True,
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int, int, int]], float, float]:
    ch = str(channel).strip().lower()
    src = str(pairing_source).strip().lower()
    if ch not in ("singlet", "triplet"):
        raise ValueError("channel must be 'singlet' or 'triplet'.")
    if src not in ("rpa", "bare", "flex_static"):
        raise ValueError("pairing_source must be 'rpa', 'bare', or 'flex_static'.")

    n1, n2 = ns.nk
    pb = kernel.pairs
    p = pb.size
    q_grid = _q_grid(n1, n2)
    u_s, u_c = kernel.matrices_at(q_grid)  # (n1, n2, P, P)
    c_spin, c_charge = (1.5, -0.5) if ch == "singlet" else (-0.5, -0.5)

    m_q = (
        kernel.u_bare[None, None, :, :]
        + c_spin * (u_s - kernel.u_spin[None, None, :, :])
        + 0.5 * (u_c - kernel.u_charge[None, None, :, :])
    ).astype(np.complex128)

    a_s, a_c = 0.0, 0.0
    if src in ("rpa", "flex_static"):
        if x0_override is not None:
            x0_s = np.asarray(x0_override, dtype=np.complex128)
            x0_c = x0_s if x0_charge_override is None else np.asarray(x0_charge_override, dtype=np.complex128)
        elif src == "flex_static":
            if flex_result is None:
                raise ValueError("pairing_source='flex_static' requires flex_result.")
            x0_s = np.asarray(flex_result.x0[0], dtype=np.complex128)
            if x0_s.shape[:2] != (n1, n2):
                raise ValueError(f"flex_result mesh {x0_s.shape[:2]} does not match nk={(n1, n2)}.")
            x0_c = x0_s
        else:
            x0_s = bare_susceptibility(ns, pb, use_cpp=use_cpp).x0
            x0_c = x0_s
        a_s, _ac_tmp = stoner_factors(x0_s, kernel)
        _as_tmp, a_c = stoner_factors(x0_c, kernel) if x0_c is not x0_s else (a_s, _ac_tmp)
        if a_s >= 1.0 or a_c >= 1.0:
            raise FluctuationPairingRefusal(
                f"Normal state Stoner-unstable (alpha_S={a_s:.4f}, alpha_C={a_c:.4f}); static RPA pairing kernel diverges.",
                {"reason": "stoner_unstable", "alpha_spin": float(a_s), "alpha_charge": float(a_c)},
            )
        eye = np.eye(p, dtype=np.complex128)[None, None, :, :]
        chi_s = np.linalg.solve(eye - x0_s @ u_s, x0_s)
        chi_c = np.linalg.solve(eye + x0_c @ u_c, x0_c)
        m_q = m_q + c_spin * (u_s @ chi_s @ u_s) + c_charge * (u_c @ chi_c @ u_c)

    m_q = float(vertex_scale) * m_q
    inf_r = np.fft.ifft2(m_q, axes=(0, 1))
    pair_terms: List[Tuple[int, int, int, int, int, int]] = []
    for i in range(p):
        for j in range(p):
            if float(np.max(np.abs(inf_r[..., i, j]))) > 1.0e-15:
                pair_terms.append((int(pb.second[i]), int(pb.first[j]), i, j, int(pb.first[i]), int(pb.second[j])))
    return inf_r, pair_terms, float(a_s), float(a_c)


def _apply_static_pairing_convolution(
    phi_k: np.ndarray,
    inf_r: np.ndarray,
    pair_terms: Sequence[Tuple[int, int, int, int, int, int]],
    c_k: np.ndarray | None = None,
    c_mk_t: np.ndarray | None = None,
) -> np.ndarray:
    """Computes `Delta_new(k) = +(1/Nk) sum_{k'} M(k - k') Phi(k')` via 2D FFT."""
    phi_eff = (c_k @ phi_k @ c_mk_t) if (c_k is not None and c_mk_t is not None) else phi_k
    phi_r = np.fft.ifft2(phi_eff, axes=(0, 1))
    new_r = np.zeros_like(phi_r)
    for a, b, i, j, c, d in pair_terms:
        new_r[..., a, b] += inf_r[..., i, j] * phi_r[..., c, d]
    delta_new = np.fft.fft2(new_r, axes=(0, 1))
    if c_k is not None and c_mk_t is not None:
        delta_new = c_k @ delta_new @ c_mk_t
    return delta_new


def _solve_linearized_bdg_leading_mode(
    ns: NormalState,
    inf_r: np.ndarray,
    pair_terms: Sequence[Tuple[int, int, int, int, int, int]],
    *,
    channel: str = "singlet",
    c_k: np.ndarray | None = None,
    c_mk_t: np.ndarray | None = None,
    seed: int = 0,
    max_iter: int = 45,
    tol: float = 1.0e-8,
) -> Tuple[float, np.ndarray]:
    """
    Exact linearized BdG Jacobian `L_BdG[delta_Delta]` via band-space divided differences
    and Arnoldi iteration; returns `(lambda_max, leading_delta_k)`.
    """
    n1, n2 = ns.nk
    m = ns.num_orb
    shape = (n1, n2, m, m)
    u0 = ns.evecs  # (n1, n2, M, M)
    u0_dag = np.conj(np.swapaxes(u0, -1, -2))
    u0_mk = _minus_k_2d(u0)
    u0_mk_conj = np.conj(u0_mk)
    u0_mk_t = np.swapaxes(u0_mk, -1, -2)
    xi_k = ns.xi
    xi_mk = _minus_k_2d(xi_k)
    # `-W_Lind(xi_k_mu, -xi_{-k}_nu) = [f(xi_k_mu) - f(-xi_{-k}_nu)] / (xi_k_mu + xi_{-k}_nu)`
    w_lin = -_lindhard(xi_k[..., :, None], -xi_mk[..., None, :], ns.kT)  # (n1, n2, M, M)

    def matvec(vec: np.ndarray) -> np.ndarray:
        d_in = pauli_project_orbital_gap(vec.reshape(shape), channel=channel)
        d_band = u0_dag @ d_in @ u0_mk_conj
        phi_band = w_lin * d_band
        phi_orb = u0 @ phi_band @ u0_mk_t
        d_out = _apply_static_pairing_convolution(phi_orb, inf_r, pair_terms, c_k, c_mk_t)
        return pauli_project_orbital_gap(d_out, channel=channel).reshape(-1)

    rng = np.random.default_rng(int(seed) + 17)
    raw = rng.standard_normal(shape) + 0.25j * rng.standard_normal(shape)
    start = pauli_project_orbital_gap(raw, channel=channel).reshape(-1)
    nrm = float(np.linalg.norm(start))
    if nrm <= 1.0e-30:
        return 0.0, np.zeros(shape, dtype=np.complex128)
    start = start / nrm

    vals, vecs, _res, _it = _arnoldi_largest(matvec, start, n_eig=2, max_iter=max_iter, tol=tol)
    lam = float(np.real(vals[0]))
    mode = pauli_project_orbital_gap(vecs[0].reshape(shape), channel=channel)
    # Canonical global U(1) gauge fix: largest entry real & positive
    flat = mode.reshape(-1)
    piv = flat[int(np.argmax(np.abs(flat)))]
    if abs(piv) > 1.0e-30:
        mode = mode * (abs(piv) / piv)
    if float(np.max(np.abs(np.imag(mode)))) <= 1.0e-6 * max(float(np.max(np.abs(mode))), 1.0e-300):
        mode = np.real(mode).astype(np.complex128)
    return lam, mode


def calibrate_nambu_coupling_to_instability(
    wtb: WannierTightBinding,
    kernel: InteractionKernel,
    *,
    kT_inst: float,
    nk: int | Sequence[int] = 32,
    density: float | None = None,
    mu: float | None = None,
    channel: str = "singlet",
    pairing_source: str = "rpa",
    flex_result: FlexResult | None = None,
    pair_cutoff_energy: float | None = None,
    energy_unit: str = "eV",
    seed: int = 0,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates the exact linearized Nambu-BdG eigenvalue `lambda_BdG(kT_inst)` at `vertex_scale = 1`
    and returns `vertex_scale = 1 / lambda_BdG` so `run_nambu_bdg(..., vertex_scale=...)` bifurcates
    continuously at `kT_inst` (e.g. from `find_pairing_instability_temperature`).
    """
    nk_tup = _normalize_nk2(nk)
    ns = normal_state(wtb, nk=nk_tup, kT=float(kT_inst), density=density, mu=mu, energy_unit=energy_unit)
    inf_r, pair_terms, a_s, a_c = _build_static_pairing_kernel_r(
        ns, kernel, channel=channel, pairing_source=pairing_source, flex_result=flex_result, vertex_scale=1.0, use_cpp=use_cpp
    )
    c_k, c_mk_t = _window_matrix_k(ns, pair_cutoff_energy)
    lam, _mode = _solve_linearized_bdg_leading_mode(
        ns, inf_r, pair_terms, channel=channel, c_k=c_k, c_mk_t=c_mk_t, seed=seed
    )
    if lam <= 1.0e-12:
        raise FluctuationPairingRefusal(
            f"No attractive pairing channel found at kT_inst={kT_inst:.4g} (lambda_BdG={lam:.4g} <= 0).",
            {"reason": "no_attractive_channel", "unscaled_eigenvalue": float(lam)},
        )
    return {
        "kT_inst": float(kT_inst),
        "unscaled_eigenvalue": float(lam),
        "vertex_scale": float(1.0 / lam),
        "alpha_spin": float(a_s),
        "alpha_charge": float(a_c),
    }


def _symmetry_seed_delta(ns: NormalState, symmetry_seed: str, channel: str, amplitude: float) -> np.ndarray:
    n1, n2 = ns.nk
    m = ns.num_orb
    k = _mesh_k(n1, n2).reshape(n1, n2, 2)
    kx = 2.0 * math.pi * k[..., 0]
    ky = 2.0 * math.pi * k[..., 1]
    key = str(symmetry_seed).strip().lower()
    eye = np.eye(m, dtype=np.complex128)[None, None, :, :]
    if key in ("s", "s_wave", "swave", "a1g"):
        d = amplitude * np.ones((n1, n2, 1, 1), dtype=np.complex128) * eye
    elif key in ("d", "d_wave", "d_x2_y2", "b1g"):
        form = (np.cos(kx) - np.cos(ky))[..., None, None]
        d = amplitude * form * eye
    elif key in ("d_xy", "b2g"):
        form = (np.sin(kx) * np.sin(ky))[..., None, None]
        d = amplitude * form * eye
    elif key in ("s_pm", "s_plus_minus", "spm"):
        if m >= 2:
            # Inter-layer / inter-orbital off-diagonal singlet seed (bonding/antibonding sign flip)
            mat = np.zeros((m, m), dtype=np.complex128)
            for a in range(m - 1):
                mat[a, a + 1] = 1.0
                mat[a + 1, a] = 1.0
            d = amplitude * np.ones((n1, n2, 1, 1), dtype=np.complex128) * mat[None, None, :, :]
        else:
            form = (np.cos(kx) + np.cos(ky))[..., None, None]
            d = amplitude * form * eye
    else:
        raise ValueError(f"Unknown symmetry_seed {symmetry_seed!r}; expected 's_wave', 'd_x2_y2', 'd_xy', or 's_plus_minus'.")
    return pauli_project_orbital_gap(d, channel=channel)


def _classify_bdg_on_fs(
    ns: NormalState,
    delta_k: np.ndarray,
    channel: str,
    *,
    evals: np.ndarray | None = None,
) -> Tuple[float, float, Dict[str, Any] | None]:
    n1, n2 = ns.nk
    nk_fs = min(24, max(12, min(n1, n2) // 2))
    try:
        fs = fermi_surface(ns, nk_fs=nk_fs)
    except FluctuationPairingRefusal:
        min_qp = float(np.min(np.abs(evals))) if evals is not None else float("nan")
        return 0.0, min_qp, None
    d_fs = _bilinear(delta_k, fs.k)  # (n_fs, M, M)
    g_fs = np.einsum("ia,iab,ib->i", np.conj(fs.evec), d_fs, np.conj(fs.evec[fs.partner]))
    abs_g = np.abs(g_fs)
    fs_rms = math.sqrt(float(np.sum(fs.weight * (abs_g ** 2)) / max(float(np.sum(fs.weight)), 1.0e-300)))
    min_e = float(np.min(np.hypot(fs.xi, abs_g)))
    if float(np.max(abs_g)) <= 1.0e-12:
        return fs_rms, min_e, None
    g_norm = g_fs / max(math.sqrt(float(np.sum(fs.weight * (abs_g ** 2)))), 1.0e-300)
    gsol = GapSolution(
        channel=channel,
        eigenvalues=np.array([1.0], dtype=np.float64),
        gaps=g_norm[:, None],
        residuals=np.array([0.0], dtype=np.float64),
        parity_errors=np.array([0.0], dtype=np.float64),
    )
    cls_list = classify_pairing_symmetry(ns, fs, gsol)
    return fs_rms, min_e, (cls_list[0] if cls_list else None)


# =============================================================================
# 4. Self-Consistent Multi-Orbital Nambu-BdG Driver
# =============================================================================


def run_nambu_bdg(
    wtb: WannierTightBinding,
    kernel: InteractionKernel | None = None,
    *,
    kT: float,
    nk: int | Sequence[int] = 32,
    density: float | None = None,
    mu: float | None = None,
    channel: str = "singlet",
    pairing_source: str = "rpa",
    flex_result: FlexResult | None = None,
    fixed_delta_k: np.ndarray | None = None,
    initial_delta: NambuBdGResult | np.ndarray | None = None,
    symmetry_seed: str | None = None,
    vertex_scale: float = 1.0,
    calibrate_to_kT_inst: float | None = None,
    pair_cutoff_energy: float | None = None,
    feedback_chi: bool = False,
    max_iter: int = 600,
    tol: float = 1.0e-8,
    mixing: float = 0.5,
    diis_history: int = 6,
    seed: int = 0,
    energy_unit: str = "eV",
    use_cpp: bool = True,
) -> NambuBdGResult:
    """
    Full-BZ multi-orbital `2M x 2M` self-consistent Nambu-BdG superconducting solver (`T < T_inst`).

    * `pairing_source="rpa"`: static spin+charge fluctuation-exchange pairing kernel `M(q)`.
    * `pairing_source="bare"`: bare + intersite interaction (e.g. attractive Hubbard `U < 0` or `J_ij`).
    * `pairing_source="flex_static"`: static kernel built from `flex_result.x0[0]`.
    * `pairing_source="fixed_gap"` (or `fixed_delta_k is not None`): single-shot BdG evaluation on
      a given `(n1, n2, M, M)` orbital gap matrix (e.g. lifted from nonlinear Eliashberg).
    """
    ch = str(channel).strip().lower()
    if ch not in ("singlet", "triplet"):
        raise ValueError("channel must be 'singlet' or 'triplet'.")
    src = "fixed_gap" if fixed_delta_k is not None else str(pairing_source).strip().lower()
    if src not in ("rpa", "bare", "flex_static", "fixed_gap"):
        raise ValueError("pairing_source must be 'rpa', 'bare', 'flex_static', or 'fixed_gap'.")

    nk_tup = _normalize_nk2(nk)
    ns = normal_state(wtb, nk=nk_tup, kT=float(kT), density=density, mu=mu, energy_unit=energy_unit)
    viol = ns.real_gauge_violation()
    if viol > 1.0e-10:
        raise FluctuationPairingRefusal(
            "H_0(-k) != conj(H_0(k)): complex orbital gauge is not supported in run_nambu_bdg.",
            {"reason": "complex_orbital_gauge", "violation": float(viol)},
        )

    h_k = ns.hamiltonian_on_mesh()
    n1, n2 = nk_tup
    m = ns.num_orb
    zero_delta = np.zeros((n1, n2, m, m), dtype=np.complex128)
    ev_norm = _evaluate_nambu_bdg_mesh(h_k, zero_delta, ns.mu, float(kT), use_cpp=use_cpp)
    mu_norm = float(ns.mu)
    om_norm = float(ev_norm["omega_kin_pair"])
    f_norm = om_norm + mu_norm * float(ev_norm["density"])

    v_scale = float(vertex_scale)
    warnings: List[str] = []

    if src == "fixed_gap":
        if fixed_delta_k is None:
            raise ValueError("pairing_source='fixed_gap' requires fixed_delta_k.")
        d_use = pauli_project_orbital_gap(np.asarray(fixed_delta_k, dtype=np.complex128), channel=ch)
        if d_use.shape != (n1, n2, m, m):
            raise ValueError(f"fixed_delta_k shape {d_use.shape} != {(n1, n2, m, m)}.")
        if density is not None:
            mu_sc, ev_sc = _solve_mu_nambu(h_k, d_use, float(density), float(kT), mu_norm, use_cpp=use_cpp)
        else:
            mu_sc = mu_norm
            ev_sc = _evaluate_nambu_bdg_mesh(h_k, d_use, mu_sc, float(kT), use_cpp=use_cpp)
        max_gap = float(np.max(np.abs(d_use)))
        fs_rms, min_e, sym_cls = _classify_bdg_on_fs(ns, d_use, ch, evals=np.asarray(ev_sc["evals"], dtype=np.float64))
        return NambuBdGResult(
            wtb=wtb,
            kernel=kernel,
            channel=ch,
            pairing_source=src,
            nk=nk_tup,
            kT=float(kT),
            mu=float(mu_sc),
            mu_normal=mu_norm,
            density=float(ev_sc["density"]),
            orbital_occupations=np.asarray(ev_sc["orbital_occupations"], dtype=np.float64),
            delta_k=d_use,
            phi_k=np.asarray(ev_sc["phi_k"], dtype=np.complex128),
            evals=np.asarray(ev_sc["evals"], dtype=np.float64),
            u_mat=np.asarray(ev_sc["u_mat"], dtype=np.complex128),
            v_mat=np.asarray(ev_sc["v_mat"], dtype=np.complex128),
            h_k=h_k,
            superconducting=bool(max_gap > 1.0e-9),
            converged=True,
            iterations=0,
            residual=0.0,
            linearized_eigenvalue=None,
            vertex_scale=v_scale,
            max_gap=max_gap,
            fs_rms_gap=fs_rms,
            min_quasiparticle_energy_on_fs=min_e,
            grand_potential_sc=float(ev_sc["omega_kin_pair"]),
            grand_potential_normal=om_norm,
            condensation_energy=float("nan"),
            pauli_symmetry_error=_pauli_symmetry_error(d_use, ch),
            symmetry_classification=sym_cls,
            energy_unit=str(energy_unit),
            tc_claim_refused=True,
            warnings=warnings,
        )

    if kernel is None:
        raise ValueError(f"kernel is required for pairing_source={src!r}.")

    if src == "flex_static" and flex_result is not None:
        fl_kt = float(getattr(flex_result.state, "kT", flex_result.state.grid.kT))
        if abs(fl_kt - float(kT)) > 1.0e-6 * max(1.0, abs(float(kT))):
            warnings.append(
                f"flex_result.state.kT={fl_kt:.6g} does not match BdG kT={float(kT):.6g}."
            )
        if density is not None:
            fl_dens = 2.0 * float(np.sum(flex_result.orbital_occupations_per_spin))
            if abs(fl_dens - float(density)) > 1.0e-3 * max(1.0, abs(float(density))):
                warnings.append(
                    f"flex_result total density={fl_dens:.6g} does not match BdG density={float(density):.6g}."
                )
        fl_k = flex_result.kernel
        k_mismatch = (
            fl_k.u_spin.shape != kernel.u_spin.shape
            or float(np.max(np.abs(fl_k.u_spin - kernel.u_spin))) > 1.0e-6 * max(1.0, float(np.max(np.abs(kernel.u_spin))))
            or float(np.max(np.abs(fl_k.u_charge - kernel.u_charge))) > 1.0e-6 * max(1.0, float(np.max(np.abs(kernel.u_charge))))
            or float(np.max(np.abs(fl_k.u_bare - kernel.u_bare))) > 1.0e-6 * max(1.0, float(np.max(np.abs(kernel.u_bare))))
        )
        if k_mismatch:
            warnings.append("flex_result.kernel interaction parameters do not match the BdG kernel.")

    if calibrate_to_kT_inst is not None:
        cal = calibrate_nambu_coupling_to_instability(
            wtb,
            kernel,
            kT_inst=float(calibrate_to_kT_inst),
            nk=nk_tup,
            density=density,
            mu=mu,
            channel=ch,
            pairing_source=src,
            flex_result=flex_result,
            pair_cutoff_energy=pair_cutoff_energy,
            energy_unit=energy_unit,
            seed=seed,
            use_cpp=use_cpp,
        )
        v_scale = float(cal["vertex_scale"])

    inf_r, pair_terms, _as, _ac = _build_static_pairing_kernel_r(
        ns, kernel, channel=ch, pairing_source=src, flex_result=flex_result, vertex_scale=v_scale, use_cpp=use_cpp
    )
    c_k, c_mk_t = _window_matrix_k(ns, pair_cutoff_energy)
    lam_lin, lead_mode = _solve_linearized_bdg_leading_mode(
        ns, inf_r, pair_terms, channel=ch, c_k=c_k, c_mk_t=c_mk_t, seed=seed
    )

    if initial_delta is not None:
        raw_init = initial_delta.delta_k if isinstance(initial_delta, NambuBdGResult) else np.asarray(initial_delta, dtype=np.complex128)
        delta_cur = pauli_project_orbital_gap(_resize_delta_fourier(raw_init, nk_tup), channel=ch)
        if float(np.max(np.abs(delta_cur))) <= 1.0e-12 and lam_lin > 1.0 + 1.0e-7:
            amp = 1.5 * float(kT) * math.sqrt(max(lam_lin - 1.0, 0.04))
            delta_cur = amp * lead_mode / max(float(np.max(np.abs(lead_mode))), 1.0e-300)
    elif symmetry_seed is not None:
        amp = 1.5 * float(kT) * math.sqrt(max(abs(lam_lin - 1.0), 0.1))
        delta_cur = _symmetry_seed_delta(ns, symmetry_seed, ch, amp)
    else:
        if lam_lin <= 1.0 + 1.0e-7:
            fs_rms, min_e, _ = _classify_bdg_on_fs(ns, zero_delta, ch, evals=np.asarray(ev_norm["evals"], dtype=np.float64))
            return NambuBdGResult(
                wtb=wtb,
                kernel=kernel,
                channel=ch,
                pairing_source=src,
                nk=nk_tup,
                kT=float(kT),
                mu=mu_norm,
                mu_normal=mu_norm,
                density=float(ev_norm["density"]),
                orbital_occupations=np.asarray(ev_norm["orbital_occupations"], dtype=np.float64),
                delta_k=zero_delta,
                phi_k=np.asarray(ev_norm["phi_k"], dtype=np.complex128),
                evals=np.asarray(ev_norm["evals"], dtype=np.float64),
                u_mat=np.asarray(ev_norm["u_mat"], dtype=np.complex128),
                v_mat=np.asarray(ev_norm["v_mat"], dtype=np.complex128),
                h_k=h_k,
                superconducting=False,
                converged=True,
                iterations=0,
                residual=0.0,
                linearized_eigenvalue=float(lam_lin),
                vertex_scale=v_scale,
                max_gap=0.0,
                fs_rms_gap=fs_rms,
                min_quasiparticle_energy_on_fs=min_e,
                grand_potential_sc=om_norm,
                grand_potential_normal=om_norm,
                condensation_energy=0.0,
                pauli_symmetry_error=0.0,
                symmetry_classification=None,
                energy_unit=str(energy_unit),
                tc_claim_refused=True,
                warnings=warnings,
            )
        amp = 1.5 * float(kT) * math.sqrt(max(lam_lin - 1.0, 0.04))
        delta_cur = amp * lead_mode / max(float(np.max(np.abs(lead_mode))), 1.0e-300)

    mu_cur = mu_norm
    xs_hist: List[np.ndarray] = []
    rs_hist: List[np.ndarray] = []
    converged = False
    residual = float("inf")
    prev_residual = float("inf")
    prev_diff: np.ndarray | None = None
    alpha_eff = min(max(float(mixing), 0.02), 1.0)
    smooth_steps = 0
    ev_sc = ev_norm
    it_done = 0

    for it in range(1, int(max_iter) + 1):
        it_done = it
        if density is not None:
            mu_cur, ev_sc = _solve_mu_nambu(h_k, delta_cur, float(density), float(kT), mu_cur, use_cpp=use_cpp)
        else:
            ev_sc = _evaluate_nambu_bdg_mesh(h_k, delta_cur, mu_cur, float(kT), use_cpp=use_cpp)

        if feedback_chi and src == "rpa" and ch == "singlet" and it > 1:
            tmp_bdg = NambuBdGResult(
                wtb=wtb, kernel=kernel, channel=ch, pairing_source=src, nk=nk_tup, kT=float(kT),
                mu=mu_cur, mu_normal=mu_norm, density=float(ev_sc["density"]),
                orbital_occupations=np.asarray(ev_sc["orbital_occupations"]), delta_k=delta_cur,
                phi_k=np.asarray(ev_sc["phi_k"]), evals=np.asarray(ev_sc["evals"]),
                u_mat=np.asarray(ev_sc["u_mat"]), v_mat=np.asarray(ev_sc["v_mat"]), h_k=h_k,
                superconducting=True, converged=False, iterations=it, residual=residual,
                linearized_eigenvalue=lam_lin, vertex_scale=v_scale, max_gap=float(np.max(np.abs(delta_cur))),
                fs_rms_gap=0.0, min_quasiparticle_energy_on_fs=0.0, grand_potential_sc=0.0,
                grand_potential_normal=om_norm, condensation_energy=0.0, pauli_symmetry_error=0.0,
                energy_unit=str(energy_unit),
            )
            x0_sc_spin = nambu_spin_susceptibility_and_slope(
                tmp_bdg, kernel=None, compute_y0=False, reduce_symmetry=True, use_cpp=use_cpp, anomalous_sign=1.0
            )["x0"]
            x0_sc_charge = nambu_spin_susceptibility_and_slope(
                tmp_bdg, kernel=None, compute_y0=False, reduce_symmetry=True, use_cpp=False, anomalous_sign=-1.0
            )["x0"]
            inf_r, pair_terms, _as, _ac = _build_static_pairing_kernel_r(
                ns,
                kernel,
                channel=ch,
                pairing_source="rpa",
                x0_override=x0_sc_spin,
                x0_charge_override=x0_sc_charge,
                vertex_scale=v_scale,
                use_cpp=use_cpp,
            )

        phi_k = np.asarray(ev_sc["phi_k"], dtype=np.complex128)
        delta_target = pauli_project_orbital_gap(
            _apply_static_pairing_convolution(phi_k, inf_r, pair_terms, c_k, c_mk_t),
            channel=ch,
        )
        diff = delta_target - delta_cur
        scale = max(float(np.max(np.abs(delta_target))), float(np.max(np.abs(delta_cur))), 1.0e-12)
        residual = float(np.max(np.abs(diff)))
        if residual <= float(tol) * max(1.0, scale):
            delta_cur = delta_target
            converged = True
            break

        # Adaptive damping for repulsive/oscillatory channels + Pulay/Anderson acceleration
        nrm_cur = float(np.linalg.norm(delta_cur))
        nrm_tgt = float(np.linalg.norm(delta_target))
        oscillating = (
            prev_diff is not None
            and float(np.real(np.vdot(diff, prev_diff))) < 0.0
        )
        growing = (nrm_tgt > 1.001 * max(nrm_cur, 1.0e-30)) and not oscillating
        if oscillating:
            alpha_eff = max(0.05, 0.5 * alpha_eff)
            smooth_steps = 0
        elif not growing and residual > 1.15 * prev_residual and it > 3:
            alpha_eff = max(0.05, 0.6 * alpha_eff)
            smooth_steps = 0
        elif residual < 0.98 * prev_residual:
            smooth_steps += 1
            if smooth_steps >= 4:
                alpha_eff = min(float(mixing), 1.15 * alpha_eff)
                smooth_steps = 0
        prev_residual = residual
        prev_diff = diff.copy()

        d_lin = (1.0 - alpha_eff) * delta_cur + alpha_eff * delta_target
        if int(diis_history) >= 2 and not growing:
            xs_hist.append(d_lin.reshape(-1).copy())
            rs_hist.append(diff.reshape(-1).copy())
            if len(xs_hist) > int(diis_history):
                xs_hist.pop(0)
                rs_hist.pop(0)
            d_diis = _diis_extrapolate(xs_hist, rs_hist) if len(xs_hist) >= 2 else None
            diis_ok = (
                d_diis is not None
                and np.all(np.isfinite(d_diis))
                and (
                    lam_lin <= 1.0 + 1.0e-7
                    or float(np.linalg.norm(d_diis)) >= 0.25 * nrm_tgt
                )
            )
            if diis_ok:
                delta_cur = pauli_project_orbital_gap(d_diis.reshape(delta_cur.shape), channel=ch)
            else:
                delta_cur = pauli_project_orbital_gap(d_lin, channel=ch)
        else:
            xs_hist.clear()
            rs_hist.clear()
            delta_cur = pauli_project_orbital_gap(d_lin, channel=ch)

    if not converged:
        warnings.append(f"Nambu-BdG did not reach tol={tol:.2e} within {max_iter} iterations (residual={residual:.2e}).")
        is_sc = False
        delta_cur = zero_delta
        ev_sc = ev_norm
        mu_cur = mu_norm
        phi_k = np.asarray(ev_norm["phi_k"], dtype=np.complex128)
        max_gap = 0.0
        om_sc = om_norm
        cond_e = float("nan")
    else:
        # Final evaluation at converged delta_cur
        if density is not None:
            mu_cur, ev_sc = _solve_mu_nambu(h_k, delta_cur, float(density), float(kT), mu_cur, use_cpp=use_cpp)
        else:
            ev_sc = _evaluate_nambu_bdg_mesh(h_k, delta_cur, mu_cur, float(kT), use_cpp=use_cpp)

        phi_k = np.asarray(ev_sc["phi_k"], dtype=np.complex128)
        max_gap = float(np.max(np.abs(delta_cur)))
        dc_term = float(np.real(np.mean(np.sum(np.conj(delta_cur) * phi_k, axis=(-2, -1)))))
        om_sc = float(ev_sc["omega_kin_pair"]) - dc_term
        if density is not None:
            f_sc = om_sc + mu_cur * float(ev_sc["density"])
            cond_e = f_sc - f_norm
        else:
            cond_e = om_sc - om_norm

        is_sc = bool(max_gap > 1.0e-7)
        if is_sc and lam_lin < 1.0 - 1.0e-9 and (cond_e >= -1.0e-9 or max_gap < 1.0e-5):
            is_sc = False
        if not is_sc:
            delta_cur = zero_delta
            ev_sc = ev_norm
            mu_cur = mu_norm
            phi_k = np.asarray(ev_norm["phi_k"], dtype=np.complex128)
            max_gap = 0.0
            om_sc = om_norm
            cond_e = 0.0
            if lam_lin > 1.0 + 1.0e-7:
                warnings.append(
                    f"Normal state is linearly unstable (linearized_eigenvalue={lam_lin:.4f} > 1), "
                    f"but BdG iteration converged to the normal state (symmetry_seed={symmetry_seed!r} may be orthogonal to the leading instability)."
                )

    fs_rms, min_e, sym_cls = _classify_bdg_on_fs(ns, delta_cur, ch, evals=np.asarray(ev_sc["evals"], dtype=np.float64))
    return NambuBdGResult(
        wtb=wtb,
        kernel=kernel,
        channel=ch,
        pairing_source=src,
        nk=nk_tup,
        kT=float(kT),
        mu=float(mu_cur),
        mu_normal=mu_norm,
        density=float(ev_sc["density"]),
        orbital_occupations=np.asarray(ev_sc["orbital_occupations"], dtype=np.float64),
        delta_k=delta_cur,
        phi_k=phi_k,
        evals=np.asarray(ev_sc["evals"], dtype=np.float64),
        u_mat=np.asarray(ev_sc["u_mat"], dtype=np.complex128),
        v_mat=np.asarray(ev_sc["v_mat"], dtype=np.complex128),
        h_k=h_k,
        superconducting=is_sc,
        converged=converged,
        iterations=it_done,
        residual=float(residual),
        linearized_eigenvalue=float(lam_lin),
        vertex_scale=v_scale,
        max_gap=max_gap if is_sc else 0.0,
        fs_rms_gap=fs_rms if is_sc else 0.0,
        min_quasiparticle_energy_on_fs=min_e,
        grand_potential_sc=float(om_sc),
        grand_potential_normal=om_norm,
        condensation_energy=float(cond_e),
        pauli_symmetry_error=_pauli_symmetry_error(delta_cur, ch),
        symmetry_classification=sym_cls if is_sc else None,
        energy_unit=str(energy_unit),
        tc_claim_refused=True,
        warnings=warnings,
    )


# =============================================================================
# 5. Nonlinear Matsubara Nambu-Eliashberg Solver on the Fermi Surface
# =============================================================================


def solve_nonlinear_eliashberg(
    weights: Sequence[float],
    pairing_kernel: np.ndarray,
    *,
    kT: float,
    n_matsubara: int,
    normal_kernel: np.ndarray | None = None,
    pairing_asymptote: np.ndarray | float = 0.0,
    partner: np.ndarray | None = None,
    channel: str = "singlet",
    initial_phi: NonlinearEliashbergResult | np.ndarray | None = None,
    max_iter: int = 200,
    tol: float = 1.0e-9,
    mixing: float = 0.5,
    diis_history: int = 6,
    seed: int = 0,
    use_cpp: bool = True,
) -> NonlinearEliashbergResult:
    """
    Solves the coupled even-frequency nonlinear Matsubara Nambu-Eliashberg equations on `omega_n > 0`:
        D_j(n')     = sqrt((omega_{n'} Z_j(n'))^2 + phi_j(n')^2),
        Z_i(n)      = 1 + (pi kT / omega_n) sum_{n', j} [V^Z_{ij}(|n-n'|) - V^Z_{ij}(n+n'+1)] w_j (omega_{n'} Z_j(n') / D_j(n')),
        phi_i(n)    = -pi kT sum_{n', j} [Gamma_{ij}(|n-n'|) + Gamma_{ij}(n+n'+1)] w_j (phi_j(n') / D_j(n')).
    """
    ch = str(channel).strip().lower()
    if ch not in ("singlet", "triplet"):
        raise ValueError("channel must be 'singlet' or 'triplet'.")
    sgn = 1.0 if ch == "singlet" else -1.0

    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    nf = int(w.size)
    n = int(n_matsubara)
    kt = float(kT)
    if n < 1 or nf < 1 or not (kt > 0.0):
        raise ValueError("n_matsubara, weights size, and kT must be positive.")

    k_ext, _ = _eliashberg_extend(pairing_kernel, 2 * n, kt, pairing_asymptote)
    k_ext = 0.5 * (k_ext + np.swapaxes(k_ext, 1, 2))
    v_ext = _eliashberg_extend(normal_kernel, 2 * n, kt, 0.0)[0] if normal_kernel is not None else None
    omegas = (2.0 * np.arange(n, dtype=np.float64) + 1.0) * math.pi * kt
    idx_minus = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    idx_plus = np.arange(n)[:, None] + np.arange(n)[None, :] + 1

    lin_sol, _ = solve_linearized_eliashberg(
        w,
        pairing_kernel,
        kT=kt,
        n_matsubara=n,
        normal_kernel=normal_kernel,
        pairing_asymptote=pairing_asymptote,
        n_eig=2,
        method="lanczos",
        seed=seed,
        use_cpp=use_cpp,
    )
    lam_lin = float(lin_sol.eigenvalues[0])

    if initial_phi is not None:
        raw_phi = initial_phi.phi if isinstance(initial_phi, NonlinearEliashbergResult) else np.asarray(initial_phi, dtype=np.float64)
        phi = np.array(raw_phi, dtype=np.float64, copy=True)
        if phi.shape != (n, nf):
            raise ValueError(f"initial_phi shape {phi.shape} != {(n, nf)}.")
    elif lam_lin <= 1.0 + 1.0e-7:
        z_lin = np.asarray(lin_sol.z, dtype=np.float64)
        zeros = np.zeros((n, nf), dtype=np.float64)
        return NonlinearEliashbergResult(
            phi=zeros,
            z=z_lin,
            delta=zeros.copy(),
            omegas=omegas,
            kT=kt,
            channel=ch,
            superconducting=False,
            converged=True,
            iterations=0,
            residual=0.0,
            linearized_eigenvalue=lam_lin,
            max_gap_omega0=0.0,
            fs_rms_gap_omega0=0.0,
            parity_error=0.0,
            tc_claim_refused=True,
        )
    else:
        lead = np.asarray(lin_sol.phi[0], dtype=np.float64)
        scale = math.pi * kt * math.sqrt(max(lam_lin - 1.0, 0.05))
        phi = scale * lead / max(float(np.max(np.abs(lead))), 1.0e-300)

    z_cur = np.array(lin_sol.z, dtype=np.float64, copy=True)
    if partner is not None:
        p_idx = np.asarray(partner, dtype=np.int64)
        phi = 0.5 * (phi + sgn * phi[:, p_idx])

    xs_hist: List[np.ndarray] = []
    rs_hist: List[np.ndarray] = []
    converged = False
    residual = float("inf")
    it_done = 0

    for it in range(1, int(max_iter) + 1):
        it_done = it
        denom = np.sqrt((omegas[:, None] * z_cur) ** 2 + phi ** 2)
        if v_ext is not None:
            z_src = (w[None, :] * omegas[:, None] * z_cur) / denom  # (N, nf)
            z_new = np.ones((n, nf), dtype=np.float64)
            for i in range(n):
                kern_z = v_ext[idx_minus[i]] - v_ext[idx_plus[i]]  # (N, nf, nf)
                z_new[i] = 1.0 + (math.pi * kt / omegas[i]) * np.einsum("pij,pj->i", kern_z, z_src)
        else:
            z_new = np.ones((n, nf), dtype=np.float64)

        phi_src = (w[None, :] * phi) / denom  # (N, nf)
        phi_new = np.empty((n, nf), dtype=np.float64)
        for i in range(n):
            kern_p = k_ext[idx_minus[i]] + k_ext[idx_plus[i]]
            phi_new[i] = -math.pi * kt * np.einsum("pij,pj->i", kern_p, phi_src)
        if partner is not None:
            phi_new = 0.5 * (phi_new + sgn * phi_new[:, p_idx])

        diff_p = phi_new - phi
        diff_z = z_new - z_cur
        scale = max(float(np.max(np.abs(phi_new))), float(np.max(np.abs(phi))), 1.0e-12)
        residual = max(float(np.max(np.abs(diff_p))), float(np.max(np.abs(diff_z))) * scale)
        if residual <= float(tol) * max(1.0, scale):
            phi = phi_new
            z_cur = z_new
            converged = True
            break

        z_cur = (1.0 - float(mixing)) * z_cur + float(mixing) * z_new
        p_lin = (1.0 - float(mixing)) * phi + float(mixing) * phi_new
        nrm_p_cur = float(np.linalg.norm(phi))
        nrm_p_tgt = float(np.linalg.norm(phi_new))
        p_growing = nrm_p_tgt > 1.05 * max(nrm_p_cur, 1.0e-30)
        if int(diis_history) >= 2 and not p_growing:
            xs_hist.append(p_lin.reshape(-1).copy())
            rs_hist.append(diff_p.reshape(-1).copy())
            if len(xs_hist) > int(diis_history):
                xs_hist.pop(0)
                rs_hist.pop(0)
            p_diis = _diis_extrapolate(xs_hist, rs_hist) if len(xs_hist) >= 2 else None
            if p_diis is not None and float(np.linalg.norm(p_diis)) >= 0.25 * nrm_p_tgt:
                phi = p_diis.reshape(n, nf)
            else:
                phi = p_lin
        else:
            xs_hist.clear()
            rs_hist.clear()
            phi = p_lin
        if partner is not None:
            phi = 0.5 * (phi + sgn * phi[:, p_idx])

    delta = phi / np.maximum(z_cur, 1.0e-300)
    max_g0 = float(np.max(np.abs(delta[0])))
    is_sc = bool(max_g0 > 1.0e-7)
    if not is_sc:
        phi = np.zeros_like(phi)
        delta = np.zeros_like(delta)
        max_g0 = 0.0
    rms_g0 = math.sqrt(float(np.sum(w * (delta[0] ** 2)) / max(float(np.sum(w)), 1.0e-300)))
    par_err = (
        float(np.max(np.abs(delta[:, p_idx] - sgn * delta))) / max(float(np.max(np.abs(delta))), 1.0e-300)
        if (partner is not None and is_sc)
        else 0.0
    )
    return NonlinearEliashbergResult(
        phi=phi,
        z=z_cur,
        delta=delta,
        omegas=omegas,
        kT=kt,
        channel=ch,
        superconducting=is_sc,
        converged=converged,
        iterations=it_done,
        residual=float(residual),
        linearized_eigenvalue=lam_lin,
        max_gap_omega0=max_g0,
        fs_rms_gap_omega0=rms_g0,
        parity_error=par_err,
        tc_claim_refused=True,
    )


def run_nonlinear_eliashberg(
    ns: NormalState,
    kernel: InteractionKernel,
    *,
    n_matsubara: int = 24,
    nk_fs: int = 20,
    channel: str = "singlet",
    include_z: bool = True,
    initial_phi: NonlinearEliashbergResult | np.ndarray | None = None,
    max_chunk_bytes: float = 512.0e6,
    max_iter: int = 200,
    tol: float = 1.0e-8,
    wtb: WannierTightBinding | None = None,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    End-to-end nonlinear Matsubara Nambu-Eliashberg driver using bounded-memory streamed RPA vertices.
    Also returns a gauge-invariantly lifted full-BZ `NambuBdGResult` when `wtb` is supplied.
    """
    st_res = streamed_dynamic_vertices(
        ns,
        None,
        kernel,
        n_boson=2 * int(n_matsubara),
        nk_fs=nk_fs,
        channel=channel,
        include_z=bool(include_z),
        max_chunk_bytes=max_chunk_bytes,
        use_cpp=use_cpp,
    )
    fs: FermiSurface = st_res["fermi_surface"]
    vert = st_res["vertices"]
    nl = solve_nonlinear_eliashberg(
        fs.weight,
        vert["pairing"],
        kT=ns.kT,
        n_matsubara=n_matsubara,
        normal_kernel=(vert["normal"] if include_z else None),
        pairing_asymptote=vert["pairing_asymptote"],
        partner=fs.partner,
        channel=channel,
        initial_phi=initial_phi,
        max_iter=max_iter,
        tol=tol,
        use_cpp=use_cpp,
    )
    if nl.superconducting:
        g0 = nl.delta[0]
        g_norm = g0 / max(math.sqrt(float(np.sum(fs.weight * (g0 ** 2)))), 1.0e-300)
        gsol = GapSolution(
            channel=channel,
            eigenvalues=np.array([nl.linearized_eigenvalue], dtype=np.float64),
            gaps=g_norm[:, None],
            residuals=np.array([nl.residual], dtype=np.float64),
            parity_errors=np.array([nl.parity_error], dtype=np.float64),
        )
        cls_list = classify_pairing_symmetry(ns, fs, gsol)
        nl.symmetry_classification = cls_list[0] if cls_list else None

    lifted_bdg: NambuBdGResult | None = None
    if wtb is not None:
        d_mesh = lift_fermi_surface_gap_to_mesh(ns, fs, nl.delta[0], channel=channel)
        lifted_bdg = run_nambu_bdg(
            wtb,
            kernel,
            kT=ns.kT,
            nk=ns.nk,
            mu=ns.mu,
            channel=channel,
            pairing_source="fixed_gap",
            fixed_delta_k=d_mesh,
            energy_unit=ns.energy_unit,
            use_cpp=use_cpp,
        )

    return {
        "solution": nl,
        "fermi_surface": fs,
        "alpha_spin": float(st_res["alpha_spin"]),
        "alpha_charge": float(st_res["alpha_charge"]),
        "dynamic_audit": st_res["dynamic_audit"],
        "lifted_bdg": lifted_bdg,
        "tc_claim_refused": True,
    }


# =============================================================================
# 6. Bogoliubov Spectroscopy: STM Tunneling DOS, dI/dV, & ARPES A_SC(k, w)
# =============================================================================


def _broadened_delta(diff: np.ndarray, eta: float, kernel_type: str) -> np.ndarray:
    if kernel_type == "gaussian":
        u2 = np.minimum((diff / eta) ** 2, 120.0)
        return (1.0 / (math.sqrt(math.pi) * eta)) * np.exp(-u2)
    return (eta / math.pi) / (diff * diff + eta * eta)


def compute_superconducting_spectroscopy(
    state: NambuBdGResult | NonlinearEliashbergResult,
    *,
    omega_max: float | None = None,
    n_omega: int = 401,
    eta: float | None = None,
    kernel_type: str = "gaussian",
    k_path: np.ndarray | Sequence[Sequence[float]] | None = None,
    ns_for_eliashberg: NormalState | None = None,
    fs_for_eliashberg: FermiSurface | None = None,
    wtb_for_eliashberg: WannierTightBinding | None = None,
    use_cpp: bool = True,
) -> SuperconductingSpectroscopyResult:
    """
    Computes per-spin Bogoliubov tunneling DOS `N_SC(w)` (vs normal `N_N(w)`), thermally broadened
    STM `dI/dV(eV; T)`, automatic U-shaped vs V-shaped gap morphology classification, and optional
    Bogoliubov ARPES `A_SC(k, w)` along `k_path`.
    """
    ktype = str(kernel_type).strip().lower()
    if ktype not in ("gaussian", "lorentzian"):
        raise ValueError("kernel_type must be 'gaussian' or 'lorentzian'.")

    pade_dos: np.ndarray | None = None
    if isinstance(state, NonlinearEliashbergResult):
        if ns_for_eliashberg is None or fs_for_eliashberg is None or wtb_for_eliashberg is None:
            raise ValueError(
                "When passing a NonlinearEliashbergResult, supply ns_for_eliashberg, fs_for_eliashberg, and wtb_for_eliashberg."
            )
        d_mesh = lift_fermi_surface_gap_to_mesh(ns_for_eliashberg, fs_for_eliashberg, state.delta[0], channel=state.channel)
        bdg = run_nambu_bdg(
            wtb_for_eliashberg,
            None,
            kT=state.kT,
            nk=ns_for_eliashberg.nk,
            mu=ns_for_eliashberg.mu,
            channel=state.channel,
            pairing_source="fixed_gap",
            fixed_delta_k=d_mesh,
            energy_unit=ns_for_eliashberg.energy_unit,
            use_cpp=use_cpp,
        )
        el_res: NonlinearEliashbergResult | None = state
    else:
        bdg = state
        el_res = None

    n1, n2 = bdg.nk
    m = int(bdg.h_k.shape[-1])
    ev_flat = bdg.evals.reshape(-1)
    width = max(float(np.max(ev_flat) - np.min(ev_flat)), 1.0e-6)
    if omega_max is None:
        om_hi = max(float(np.max(np.abs(ev_flat))) + 0.5, 4.0 * max(bdg.max_gap, bdg.kT))
    else:
        om_hi = float(omega_max)
    nw = max(21, int(n_omega))
    omegas = np.linspace(-om_hi, om_hi, nw, dtype=np.float64)
    dw = float(omegas[1] - omegas[0])
    eta_use = max(0.30 * width / float(min(n1, n2)), 2.5 * dw) if eta is None else float(eta)
    if eta_use <= 0.0:
        raise ValueError("eta must be positive.")

    # Per-spin orbital DOS: (1 / (2 Nk)) sum_{k, al} [|U_{a,al}|^2 delta(w - E_al) + |V_{a,al}|^2 delta(w + E_al)]
    ev_k = bdg.evals.reshape(-1, 2 * m)  # (nk, 2M)
    u2 = (np.abs(bdg.u_mat) ** 2).reshape(-1, m, 2 * m)  # (nk, M, 2M)
    v2 = (np.abs(bdg.v_mat) ** 2).reshape(-1, m, 2 * m)
    nk = ev_k.shape[0]
    dos_orb = np.zeros((nw, m), dtype=np.float64)
    chunk_w = 64
    for w0 in range(0, nw, chunk_w):
        w1 = min(nw, w0 + chunk_w)
        ww = omegas[w0:w1, None, None]  # (cw, 1, 1)
        d_pos = _broadened_delta(ww - ev_k[None, :, :], eta_use, ktype)  # (cw, nk, 2M)
        d_neg = _broadened_delta(ww + ev_k[None, :, :], eta_use, ktype)
        dos_orb[w0:w1] = 0.5 * (
            np.einsum("wkn,kan->wa", d_pos, u2) + np.einsum("wkn,kan->wa", d_neg, v2)
        ) / float(nk)
    dos_tot = np.sum(dos_orb, axis=1)

    # Normal-state reference DOS on identical grid & broadening
    eye_m = np.eye(m, dtype=np.complex128)[None, None, :, :]
    eps_n = np.linalg.eigvalsh(bdg.h_k - bdg.mu_normal * eye_m).reshape(-1)
    dos_n = np.zeros(nw, dtype=np.float64)
    for w0 in range(0, nw, chunk_w):
        w1 = min(nw, w0 + chunk_w)
        dos_n[w0:w1] = np.sum(_broadened_delta(omegas[w0:w1, None] - eps_n[None, :], eta_use, ktype), axis=1) / float(nk)

    # Thermal STM differential conductance dI/dV(V; T) = int dw 2 N(w) (-df(w - V)/dw)
    kt = float(bdg.kT)
    if kt >= 0.25 * dw:
        diff_w = (omegas[None, :] - omegas[:, None]) / (2.0 * kt)
        df_kern = 1.0 / (4.0 * kt * (np.cosh(np.clip(diff_w, -40.0, 40.0)) ** 2))
        norm_k = np.maximum(np.sum(df_kern, axis=1) * dw, 1.0e-300)
        didv_sc = 2.0 * (df_kern @ dos_tot) * dw / norm_k
        didv_n = 2.0 * (df_kern @ dos_n) * dw / norm_k
    else:
        didv_sc = 2.0 * dos_tot
        didv_n = 2.0 * dos_n
    didv_norm = didv_sc / np.maximum(didv_n, 1.0e-300)

    i0 = int(np.argmin(np.abs(omegas)))
    n0_ratio = float(dos_tot[i0] / max(float(dos_n[i0]), 1.0e-300))
    pos_mask = omegas >= 0.0
    pos_om = omegas[pos_mask]
    pos_dos = dos_tot[pos_mask]
    # Search coherence peak within 3 * max_gap of E_F if superconducting
    if bdg.superconducting and bdg.max_gap > 0.0:
        win = pos_om <= max(2.5 * bdg.max_gap, 3.0 * eta_use)
        sub_om = pos_om[win] if np.any(win) else pos_om
        sub_dos = pos_dos[win] if np.any(win) else pos_dos
        coh_om = float(sub_om[int(np.argmax(sub_dos))])
    else:
        coh_om = 0.0

    # Gap morphology classification (U-shaped full gap vs V-shaped nodal)
    if not bdg.superconducting or bdg.max_gap <= 1.0e-7:
        morph = "normal_ungapped"
    elif bdg.fs_rms_gap <= 1.0e-12:
        min_qp = float(np.min(np.abs(bdg.evals)))
        morph = "full_gap_u_shaped" if min_qp >= 0.15 * bdg.max_gap else "nodal_v_shaped"
    else:
        ratio_min = float(bdg.min_quasiparticle_energy_on_fs) / max(float(bdg.fs_rms_gap), 1.0e-12)
        if ratio_min >= 0.50 or (n0_ratio <= 0.06 and ratio_min >= 0.20):
            morph = "full_gap_u_shaped"
        elif ratio_min < 0.15:
            morph = "nodal_v_shaped"
        else:
            morph = "anisotropic_nodeless"

    sum_rule = float(np.trapezoid(dos_tot, omegas)) if hasattr(np, "trapezoid") else float(np.trapz(dos_tot, omegas))

    # Optional Bogoliubov ARPES along k_path
    arpes_kp: np.ndarray | None = None
    arpes_sc: np.ndarray | None = None
    arpes_n: np.ndarray | None = None
    if k_path is not None:
        kp = np.asarray(k_path, dtype=np.float64).reshape(-1, 2)
        arpes_kp = kp
        n_kp = kp.shape[0]
        from .fluctuation_pairing import _TightBindingData

        tb = _TightBindingData.from_wannier(bdg.wtb, shift_fermi=True)
        hk_p = tb.bloch(kp)  # (n_kp, M, M)
        hmk_p = tb.bloch(-kp)
        dk_p = _bilinear(bdg.delta_k, kp)  # (n_kp, M, M)
        eye_p = np.eye(m, dtype=np.complex128)[None, :, :]
        h_bdg_p = np.empty((n_kp, 2 * m, 2 * m), dtype=np.complex128)
        h_bdg_p[:, :m, :m] = hk_p - bdg.mu * eye_p
        h_bdg_p[:, m:, m:] = -np.swapaxes(hmk_p - bdg.mu * eye_p, -1, -2)
        h_bdg_p[:, :m, m:] = dk_p
        h_bdg_p[:, m:, :m] = np.conj(np.swapaxes(dk_p, -1, -2))
        h_bdg_p = 0.5 * (h_bdg_p + np.conj(np.swapaxes(h_bdg_p, -1, -2)))
        ev_p, vec_p = np.linalg.eigh(h_bdg_p)
        u_p = vec_p[:, :m, :]
        u2_p = np.sum(np.abs(u_p) ** 2, axis=1)  # (n_kp, 2M)
        arpes_sc = np.einsum(
            "kn,kwn->kw",
            u2_p,
            _broadened_delta(omegas[None, :, None] - ev_p[:, None, :], eta_use, ktype),
        )
        eps_np = np.linalg.eigvalsh(hk_p - bdg.mu_normal * eye_p)
        arpes_n = np.sum(_broadened_delta(omegas[None, :, None] - eps_np[:, None, :], eta_use, ktype), axis=-1)

    # Optional McMillan-Rowell Eliashberg real-frequency DOS via static/Pade continuation
    if el_res is not None and fs_for_eliashberg is not None and el_res.superconducting:
        fs_w = fs_for_eliashberg.weight / max(float(np.sum(fs_for_eliashberg.weight)), 1.0e-300)
        d0 = el_res.delta[0]  # (n_fs,)
        z_om = omegas[:, None] + 1.0j * max(eta_use * 0.5, 1.0e-4)
        rad = np.sqrt(z_om * z_om - d0[None, :] ** 2)
        # Choose physical retarded branch sign(Im rad) >= 0 and Re(z / rad) >= 0
        ratio = z_om / np.where(np.abs(rad) > 1.0e-30, rad, 1.0e-30)
        ratio = np.where(np.real(ratio) < 0.0, -ratio, ratio)
        pade_dos = np.real(ratio @ fs_w)

    return SuperconductingSpectroscopyResult(
        omegas=omegas,
        dos_per_spin=dos_tot,
        dos_normal_per_spin=dos_n,
        dos_orbital_per_spin=dos_orb,
        didv_total=didv_sc,
        didv_normalized=didv_norm,
        zero_bias_dos_ratio=n0_ratio,
        coherence_peak_omega=coh_om,
        gap_morphology=morph,
        spectral_sum_rule_per_spin=sum_rule,
        eta=eta_use,
        kernel_type=ktype,
        arpes_k_path=arpes_kp,
        arpes_a_kw=arpes_sc,
        arpes_a_kw_normal=arpes_n,
        eliashberg_pade_dos=pade_dos,
    )


# =============================================================================
# 7. Superconducting Gor'kov Spin Susceptibility & NMR 1 / (T_1 T) Engine
# =============================================================================


def _build_nambu_q_orbit_tables(
    ns: NormalState,
    delta_k: np.ndarray,
    reduce_symmetry: bool,
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """
    Nambu-aware point-group q-orbit reduction: keeps a point-group op `g` only if
    `Delta(g k) = exp(i phi_g) Delta(k)` elementwise (`|exp(i phi_g)| = 1`), and keeps `-q`
    conjugation only if both `H_0` and `Delta` are real up to a global phase.
    """
    n1, n2 = ns.nk
    nq = n1 * n2
    d_scale = float(np.max(np.abs(delta_k)))
    d_flat = delta_k.reshape(nq, -1)

    perms: List[Tuple[np.ndarray, bool]] = []
    if reduce_symmetry:
        minus = _mesh_permutation(-np.eye(2, dtype=np.int64), n1, n2)
        real_h = ns.real_gauge_violation() <= 1.0e-10
        real_d = True
        if d_scale > 1.0e-15:
            piv = d_flat.reshape(-1)[int(np.argmax(np.abs(d_flat)))]
            d_rot = d_flat * (abs(piv) / piv)
            real_d = float(np.max(np.abs(np.imag(d_rot)))) <= 1.0e-9 * d_scale

        for g in detect_point_group(ns, elementwise=True):
            perm = _mesh_permutation(g, n1, n2)
            if perm is None:
                continue
            if d_scale > 1.0e-15:
                d_rot = d_flat[perm]
                ov = np.vdot(d_flat, d_rot)
                if abs(ov) <= 1.0e-15 * (d_scale ** 2):
                    continue
                phase = ov / abs(ov)
                if float(np.max(np.abs(d_rot - phase * d_flat))) > 1.0e-9 * d_scale:
                    continue
            perms.append((perm, False))
            if real_h and real_d and minus is not None:
                perms.append((minus[perm], True))

    done = np.zeros(nq, dtype=bool)
    rep_q: List[int] = []
    orbit_offsets: List[int] = [0]
    orbit_targets: List[int] = []
    orbit_conj: List[int] = []
    for iq in range(nq):
        if done[iq]:
            continue
        rep_q.append(iq)
        orbit_targets.append(iq)
        orbit_conj.append(0)
        done[iq] = True
        for perm, conj in perms:
            jq = int(perm[iq])
            if not done[jq]:
                orbit_targets.append(jq)
                orbit_conj.append(1 if conj else 0)
                done[jq] = True
        orbit_offsets.append(len(orbit_targets))
    return rep_q, orbit_offsets, orbit_targets, orbit_conj


def _gaussian_slope_weight_py(e1: np.ndarray, e2: np.ndarray, kT: float, eta: float) -> np.ndarray:
    d = e1 - e2
    u2 = (d / eta) ** 2
    mask = u2 <= 80.0
    lw = _lindhard(e1, e2, kT)
    out = np.zeros_like(lw, dtype=np.float64)
    out[mask] = np.maximum(lw[mask] * (math.sqrt(math.pi) / eta) * np.exp(-u2[mask]), 0.0)
    return out


def _lorentzian_slope_weight_py(e1: np.ndarray, e2: np.ndarray, kT: float, eta: float) -> np.ndarray:
    d = e1 - e2
    df = _fermi(e1 / kT) - _fermi(e2 / kT)
    return np.maximum(-df * 2.0 * d * eta / (d * d + eta * eta) ** 2, 0.0)


def _compute_nambu_spin_response_mesh_py(
    evals: np.ndarray,
    u_mat: np.ndarray,
    v_mat: np.ndarray,
    pb: PairBasis,
    kT: float,
    eta: float,
    kernel_is_gaussian: bool,
    compute_x0: bool,
    compute_y0: bool,
    compute_y0_wide: bool,
    rep_q: Sequence[int],
    orbit_offsets: Sequence[int],
    orbit_targets: Sequence[int],
    orbit_conj: Sequence[int],
    anomalous_sign: float = 1.0,
) -> Dict[str, np.ndarray]:
    n1, n2, nb = evals.shape
    nq = n1 * n2
    p = pb.size
    uf_c = np.conj(u_mat[:, :, pb.first, :])  # (n1, n2, P, nb)
    vs_c = np.conj(v_mat[:, :, pb.second, :])

    x0_out = np.zeros((nq, p, p), dtype=np.complex128) if compute_x0 else None
    y0_out = np.zeros((nq, p, p), dtype=np.complex128) if compute_y0 else None
    yw_out = np.zeros((nq, p, p), dtype=np.complex128) if compute_y0_wide else None

    i1_rev = (-np.arange(n1)) % n1
    i2_rev = (-np.arange(n2)) % n2
    e_rev = evals[i1_rev][:, i2_rev]
    uf_rev = uf_c[i1_rev][:, i2_rev]
    vs_rev = vs_c[i1_rev][:, i2_rev]

    slope_fn = _gaussian_slope_weight_py if kernel_is_gaussian else _lorentzian_slope_weight_py

    for r_idx, iq in enumerate(rep_q):
        s1, s2 = iq // n2, iq % n2
        # ikt = (-(k + q)) % n = roll(rev(k), shift=(+s1, +s2))!
        # Check: at index (k1, k2), roll(arr_rev, (+s1, +s2))[k1, k2] = arr_rev[(k1 - s1)%n1, (k2 - s2)%n2]
        # = arr[(-(k1 - s1))%n1, ...] -> WRONG sign! We want arr[(-(k1 + s1))%n1] = arr_rev[(k1 + s1)%n1]
        # = roll(arr_rev, shift=(-s1, -s2))!
        e_kt = np.roll(e_rev, shift=(-s1, -s2), axis=(0, 1))
        uf_kt = np.roll(uf_rev, shift=(-s1, -s2), axis=(0, 1))
        vs_kt = np.roll(vs_rev, shift=(-s1, -s2), axis=(0, 1))

        e1 = evals[:, :, :, None]
        e2 = -e_kt[:, :, None, :]
        # A[k1,k2,P,al,be] = uf_c[k,P,al] * vs_kt[k,P,be]
        a_t = uf_c[:, :, :, :, None] * vs_kt[:, :, :, None, :]
        cb_t = vs_c[:, :, :, :, None] * uf_kt[:, :, :, None, :]
        r_t = a_t - float(anomalous_sign) * cb_t

        def _contract(w_arr: np.ndarray) -> np.ndarray:
            sw = np.sqrt(np.maximum(w_arr, 0.0))[:, :, None, :, :]
            xl = np.transpose(a_t * sw, (2, 0, 1, 3, 4)).reshape(p, -1)
            xr = np.transpose(r_t * sw, (2, 0, 1, 3, 4)).reshape(p, -1)
            mat = (xl @ np.conj(xr).T) / float(nq)
            return 0.5 * (mat + np.conj(mat.T))

        o0, o1 = orbit_offsets[r_idx], orbit_offsets[r_idx + 1]
        if compute_x0 and x0_out is not None:
            m_x = _contract(_lindhard(e1, e2, kT))
            for oi in range(o0, o1):
                jq = orbit_targets[oi]
                x0_out[jq] = np.conj(m_x) if orbit_conj[oi] else m_x
        if compute_y0 and y0_out is not None:
            m_y = _contract(slope_fn(e1, e2, kT, eta))
            for oi in range(o0, o1):
                jq = orbit_targets[oi]
                y0_out[jq] = np.conj(m_y) if orbit_conj[oi] else m_y
        if compute_y0_wide and yw_out is not None:
            m_yw = _contract(slope_fn(e1, e2, kT, 2.0 * eta))
            for oi in range(o0, o1):
                jq = orbit_targets[oi]
                yw_out[jq] = np.conj(m_yw) if orbit_conj[oi] else m_yw

    out: Dict[str, np.ndarray] = {}
    if x0_out is not None:
        out["x0"] = x0_out.reshape(n1, n2, p, p)
    if y0_out is not None:
        out["y0"] = y0_out.reshape(n1, n2, p, p)
    if yw_out is not None:
        out["y0_wide"] = yw_out.reshape(n1, n2, p, p)
    return out


def default_superconducting_nmr_broadening(bdg: NambuBdGResult) -> float:
    """Temperature- and gap-independent mesh broadening `0.40 * bandwidth / min(n1, n2)`."""
    n1, n2 = bdg.nk
    m = int(bdg.h_k.shape[-1])
    eps = np.linalg.eigvalsh(bdg.h_k - bdg.mu_normal * np.eye(m, dtype=np.complex128)[None, None, :, :])
    width = max(float(np.max(eps) - np.min(eps)), 1.0e-6)
    return 0.40 * width / float(min(n1, n2))


def nambu_spin_susceptibility_and_slope(
    bdg: NambuBdGResult,
    kernel: InteractionKernel | None = None,
    *,
    pairs: PairBasis | None = None,
    eta: float | None = None,
    kernel_type: str = "gaussian",
    compute_x0: bool = True,
    compute_y0: bool = True,
    reduce_symmetry: bool = True,
    also_compute_wide_eta: bool = False,
    use_cpp: bool = True,
    anomalous_sign: float = 1.0,
) -> Dict[str, Any]:
    """
    Evaluates the multi-orbital spin-singlet Nambu Gor'kov bare spin bubble `X0^SC(q)` and
    low-frequency spectral slope `Y0^SC(q) = lim_{w->0} Im chi_0^SC(q, w) / w`, plus optional
    superconducting spin-RPA enhancement `chi_s^SC`, `Y_s^SC = D_SC Y0^SC D_SC^dag`.
    """
    if bdg.channel != "singlet":
        raise FluctuationPairingRefusal(
            "Spin-triplet superconducting NMR requires specifying d-vector orientation relative to applied field B; "
            "spin-singlet channel required.",
            {"reason": "triplet_d_vector_orientation_required", "channel": bdg.channel},
        )
    ktype = str(kernel_type).strip().lower()
    if ktype not in ("gaussian", "lorentzian"):
        raise ValueError("kernel_type must be 'gaussian' or 'lorentzian'.")

    ns = normal_state(bdg.wtb, nk=bdg.nk, kT=bdg.kT, mu=bdg.mu_normal, energy_unit=bdg.energy_unit)
    pb = kernel.pairs if kernel is not None else (same_site_pairs(ns.orbital_site_indices) if pairs is None else pairs)
    eta_use = default_superconducting_nmr_broadening(bdg) if eta is None else float(eta)
    if eta_use <= 0.0:
        raise ValueError("eta must be positive.")

    rep_q, orb_off, orb_tgt, orb_cj = _build_nambu_q_orbit_tables(ns, bdg.delta_k, reduce_symmetry)
    need_x0 = bool(compute_x0 or (kernel is not None))
    cpp_mod = _try_load_nambu_cpp() if (bool(use_cpp) and float(anomalous_sign) == 1.0) else None
    if cpp_mod is not None:
        raw = cpp_mod.compute_nambu_spin_response_mesh_cpp(
            evals=np.ascontiguousarray(bdg.evals, dtype=np.float64),
            u_mat=np.ascontiguousarray(bdg.u_mat, dtype=np.complex128),
            v_mat=np.ascontiguousarray(bdg.v_mat, dtype=np.complex128),
            pair_first=[int(x) for x in pb.first],
            pair_second=[int(x) for x in pb.second],
            kT=float(bdg.kT),
            eta=eta_use,
            kernel_is_gaussian=(ktype == "gaussian"),
            compute_x0=need_x0,
            compute_y0=bool(compute_y0),
            compute_y0_wide=bool(also_compute_wide_eta and compute_y0),
            rep_q_indices=rep_q,
            orbit_offsets=orb_off,
            orbit_targets=orb_tgt,
            orbit_conj=orb_cj,
        )
        res_d: Dict[str, Any] = {k: np.asarray(v, dtype=np.complex128) for k, v in raw.items()}
    else:
        res_d = _compute_nambu_spin_response_mesh_py(
            bdg.evals, bdg.u_mat, bdg.v_mat, pb, float(bdg.kT), eta_use,
            (ktype == "gaussian"), need_x0, bool(compute_y0), bool(also_compute_wide_eta and compute_y0),
            rep_q, orb_off, orb_tgt, orb_cj, anomalous_sign=float(anomalous_sign),
        )

    res_d["eta"] = eta_use
    res_d["kernel_type"] = ktype
    res_d["pairs"] = pb

    if kernel is not None:
        x0 = res_d["x0"]
        root, h_s, _h_c, u_s, _u_c = _stoner_spectra(x0, kernel)
        alpha = float(np.max(np.linalg.eigvalsh(h_s)))
        if alpha >= 1.0:
            raise FluctuationPairingRefusal(
                f"Superconducting-state spin Stoner factor alpha_S = {alpha:.4f} >= 1; spin-RPA NMR is unstable.",
                {"reason": "stoner_unstable", "alpha_spin": alpha},
            )
        eye = np.eye(pb.size, dtype=np.complex128)
        d_mat = np.linalg.inv(eye - x0 @ u_s)
        d_adj = np.conj(np.swapaxes(d_mat, -1, -2))
        chi_s = root @ np.linalg.solve(eye - h_s, root)
        res_d["alpha_spin"] = alpha
        res_d["chi_spin"] = chi_s
        if compute_y0:
            y_s = d_mat @ res_d["y0"] @ d_adj
            res_d["y_spin"] = 0.5 * (y_s + np.conj(np.swapaxes(y_s, -1, -2)))
            if "y0_wide" in res_d:
                yw_s = d_mat @ res_d["y0_wide"] @ d_adj
                res_d["y_spin_wide"] = 0.5 * (yw_s + np.conj(np.swapaxes(yw_s, -1, -2)))
    else:
        res_d["alpha_spin"] = 0.0
        if "x0" in res_d:
            res_d["chi_spin"] = res_d["x0"]
        if "y0" in res_d:
            res_d["y_spin"] = res_d["y0"]
        if "y0_wide" in res_d:
            res_d["y_spin_wide"] = res_d["y0_wide"]
    return res_d


@dataclass
class DynamicNambuSpinSusceptibilityResult:
    """Finite-frequency 2D Nambu-Gor'kov bare & RPA spin susceptibility."""

    omegas: np.ndarray  # (n_w,) [bdg.energy_unit]
    eta: float
    nk: Tuple[int, int]
    q_frac: np.ndarray  # (n1, n2, 2)
    pairs: PairBasis
    x0: np.ndarray  # (n_w, n1, n2, P, P) complex retarded chi_0(q, w + i eta) or Matsubara chi_0(q, i Omega)
    chi_spin: np.ndarray  # (n_w, n1, n2, P, P) complex spin-RPA susceptibility
    chi_spin_density: np.ndarray  # (n_w, n1, n2, M, M) density-channel block
    imag_chi0_density: np.ndarray  # (n_w, n1, n2, M, M) Hermitian dissipative part of chi_0
    imag_chi_spin_density: np.ndarray  # (n_w, n1, n2, M, M) Hermitian dissipative part of chi_s
    max_static_alpha_spin: float
    min_imag_eigenvalue_raw_x0: float
    min_imag_eigenvalue_raw_chis: float
    n_q_total: int
    n_q_computed: int
    energy_unit: str
    is_imaginary_frequency: bool = False
    tc_claim_refused: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "omegas": [float(x) for x in self.omegas],
            "eta": float(self.eta),
            "nk": list(self.nk),
            "max_static_alpha_spin": float(self.max_static_alpha_spin),
            "min_imag_eigenvalue_raw_x0": float(self.min_imag_eigenvalue_raw_x0),
            "min_imag_eigenvalue_raw_chis": float(self.min_imag_eigenvalue_raw_chis),
            "n_q_total": int(self.n_q_total),
            "n_q_computed": int(self.n_q_computed),
            "energy_unit": str(self.energy_unit),
            "is_imaginary_frequency": bool(self.is_imaginary_frequency),
            "tc_claim_refused": bool(self.tc_claim_refused),
        }


def _herm_sym_last2(mat: np.ndarray) -> np.ndarray:
    return 0.5 * (mat + np.conj(np.swapaxes(mat, -1, -2)))


def compute_nambu_dynamic_spin_susceptibility(
    bdg: NambuBdGResult,
    kernel: InteractionKernel | None = None,
    *,
    omegas: Sequence[float] | np.ndarray = (0.0,),
    eta: float | None = None,
    pairs: PairBasis | None = None,
    reduce_symmetry: bool = True,
    imaginary_frequency: bool = False,
    q_indices: Sequence[Tuple[int, int]] | None = None,
    refuse_stoner_instability: bool = True,
) -> DynamicNambuSpinSusceptibilityResult:
    r"""
    Evaluates the spin-singlet multi-orbital Nambu-Gor'kov dynamic bare spin bubble
    `chi_0^SC(q, z)` and dynamic spin-RPA susceptibility
    `chi_s^SC(q, z) = [I - chi_0^SC(q, z) U^s(q)]^-1 chi_0^SC(q, z)` at retarded real frequencies
    `z = omega + i eta` (or bosonic Matsubara frequencies `z = i Omega_m` when
    `imaginary_frequency=True`).

    Causality-preserving point-group / `-q` orbit reduction:
      Decomposes `chi_0(q, z) = H_re(q, w) + i H_im(q, w)` into two Hermitian pair-space operators
      so `-q` conjugation maps `(H_re, H_im) -> (conj(H_re), conj(H_im))` without flipping `+i eta`.
    """
    if bdg.channel != "singlet":
        raise FluctuationPairingRefusal(
            "Spin-triplet superconducting dynamic spin susceptibility requires specifying d-vector orientation; "
            "spin-singlet channel required.",
            {"reason": "triplet_d_vector_orientation_required", "channel": bdg.channel},
        )

    w_arr = np.atleast_1d(np.asarray(omegas, dtype=np.float64)).reshape(-1)
    if w_arr.size == 0:
        raise ValueError("omegas must be non-empty.")

    ns: NormalState = normal_state(bdg.wtb, nk=bdg.nk, kT=bdg.kT, mu=bdg.mu_normal, energy_unit=bdg.energy_unit)
    n1, n2 = ns.nk
    nq = n1 * n2
    pb = kernel.pairs if kernel is not None else (same_site_pairs(ns.orbital_site_indices) if pairs is None else pairs)
    p = pb.size
    dens = np.asarray(pb.density_indices(), dtype=np.int64)
    kT = float(bdg.kT)

    if imaginary_frequency:
        eta_use = 0.0
    else:
        eta_use = default_superconducting_nmr_broadening(bdg) if eta is None else float(eta)
        if eta_use <= 0.0:
            raise ValueError(f"eta must be strictly positive for real-frequency response (got {eta_use}).")

    # Audit static spin Stoner factor across the full BZ before RPA solves
    max_alpha_s = 0.0
    if kernel is not None:
        st_resp = nambu_spin_susceptibility_and_slope(
            bdg,
            None,
            pairs=pb,
            compute_x0=True,
            compute_y0=False,
            reduce_symmetry=bool(reduce_symmetry),
            use_cpp=False,
        )
        _, h_s_static, _, _, _ = _stoner_spectra(st_resp["x0"], kernel)
        max_alpha_s = float(np.max(np.linalg.eigvalsh(h_s_static)))
        if bool(refuse_stoner_instability) and max_alpha_s >= 1.0:
            raise FluctuationPairingRefusal(
                f"Superconducting-state static spin Stoner factor alpha_S = {max_alpha_s:.4f} >= 1; "
                "dynamic spin-RPA response is unstable.",
                {"reason": "stoner_unstable", "alpha_spin": max_alpha_s},
            )

    if q_indices is not None:
        rep_q = [(int(q1) % n1) * n2 + (int(q2) % n2) for q1, q2 in q_indices]
        orbit_offsets = list(range(len(rep_q) + 1))
        orbit_targets = list(rep_q)
        orbit_conj = [0] * len(rep_q)
    else:
        rep_q, orbit_offsets, orbit_targets, orbit_conj = _build_nambu_q_orbit_tables(
            ns, bdg.delta_k, bool(reduce_symmetry)
        )

    evals = np.asarray(bdg.evals, dtype=np.float64)
    u_mat = np.asarray(bdg.u_mat, dtype=np.complex128)
    v_mat = np.asarray(bdg.v_mat, dtype=np.complex128)
    uf_c = np.conj(u_mat[:, :, pb.first, :])  # (n1, n2, P, 2M)
    vs_c = np.conj(v_mat[:, :, pb.second, :])

    i1_rev = (-np.arange(n1)) % n1
    i2_rev = (-np.arange(n2)) % n2
    e_rev = evals[i1_rev][:, i2_rev]
    uf_rev = uf_c[i1_rev][:, i2_rev]
    vs_rev = vs_c[i1_rev][:, i2_rev]

    n_w = int(w_arr.size)
    x0_all = np.zeros((n_w, nq, p, p), dtype=np.complex128)
    him_all = np.zeros((n_w, nq, p, p), dtype=np.complex128)

    for r_idx, iq in enumerate(rep_q):
        s1, s2 = iq // n2, iq % n2
        e_kt = np.roll(e_rev, shift=(-s1, -s2), axis=(0, 1))
        uf_kt = np.roll(uf_rev, shift=(-s1, -s2), axis=(0, 1))
        vs_kt = np.roll(vs_rev, shift=(-s1, -s2), axis=(0, 1))

        e1 = evals[:, :, :, None]
        e2 = -e_kt[:, :, None, :]
        d = (e1 - e2).reshape(-1)
        df = (_fermi(e1 / kT) - _fermi(e2 / kT)).reshape(-1)
        neg_df = -df

        a_t = uf_c[:, :, :, :, None] * vs_kt[:, :, :, None, :]
        cb_t = vs_c[:, :, :, :, None] * uf_kt[:, :, :, None, :]
        r_t = a_t - cb_t
        xl_full = np.transpose(a_t, (2, 0, 1, 3, 4)).reshape(p, -1)
        xr_full = np.transpose(r_t, (2, 0, 1, 3, 4)).reshape(p, -1)

        o0, o1 = orbit_offsets[r_idx], orbit_offsets[r_idx + 1]
        for iw in range(n_w):
            wv = float(w_arr[iw])
            if imaginary_frequency:
                if abs(wv) <= 1.0e-15:
                    w_re = _lindhard(e1, e2, kT).reshape(-1)
                    w_im = np.zeros_like(w_re)
                else:
                    denom = d * d + wv * wv
                    w_re = (neg_df * d) / denom
                    w_im = (df * wv) / denom
            else:
                dpw = d + wv
                denom = dpw * dpw + eta_use * eta_use
                w_re = (neg_df * dpw) / denom
                w_im = (df * eta_use) / denom

            m_re = _herm_sym_last2(((xl_full * w_re[None, :]) @ np.conj(xr_full).T) / float(nq))
            m_im = _herm_sym_last2(((xl_full * w_im[None, :]) @ np.conj(xr_full).T) / float(nq))
            for oi in range(o0, o1):
                jq = orbit_targets[oi]
                if orbit_conj[oi]:
                    h_r_t = np.conj(m_re)
                    h_i_t = np.conj(m_im)
                else:
                    h_r_t = m_re
                    h_i_t = m_im
                him_all[iw, jq] = h_i_t
                x0_all[iw, jq] = h_r_t + 1.0j * h_i_t

    q_grid = _q_grid(n1, n2)
    x0_grid = x0_all.reshape(n_w, n1, n2, p, p)
    him_x0_grid = him_all.reshape(n_w, n1, n2, p, p)

    pos_w_mask = w_arr > 0.0
    if np.any(pos_w_mask) and not imaginary_frequency:
        if q_indices is not None:
            q_sel_lin = [(int(q1) % n1) * n2 + (int(q2) % n2) for q1, q2 in q_indices]
            raw_d_x0 = him_all[pos_w_mask][:, q_sel_lin][:, :, dens][:, :, :, dens]
        else:
            raw_d_x0 = him_x0_grid[pos_w_mask][..., dens, :][..., :, dens]
        min_im_x0 = float(np.min(np.linalg.eigvalsh(_herm_sym_last2(raw_d_x0))))
    else:
        min_im_x0 = 0.0

    if kernel is not None:
        u_s, _u_c = kernel.matrices_at(q_grid)
        eye_p = np.eye(p, dtype=np.complex128)
        chi_s_grid = np.zeros_like(x0_grid)
        him_chis_grid = np.zeros_like(x0_grid)
        for iw in range(n_w):
            a_mat = eye_p[None, None, :, :] - x0_grid[iw] @ u_s
            cs = np.linalg.solve(a_mat, x0_grid[iw])
            chi_s_grid[iw] = cs
            him_chis_grid[iw] = _herm_sym_last2((cs - np.conj(np.swapaxes(cs, -1, -2))) / (2.0j))
    else:
        chi_s_grid = x0_grid.copy()
        him_chis_grid = him_x0_grid.copy()

    if np.any(pos_w_mask) and not imaginary_frequency:
        if q_indices is not None:
            q_sel_lin = [(int(q1) % n1) * n2 + (int(q2) % n2) for q1, q2 in q_indices]
            raw_d_cs = him_chis_grid.reshape(n_w, nq, p, p)[pos_w_mask][:, q_sel_lin][:, :, dens][:, :, :, dens]
        else:
            raw_d_cs = him_chis_grid[pos_w_mask][..., dens, :][..., :, dens]
        min_im_chis = float(np.min(np.linalg.eigvalsh(_herm_sym_last2(raw_d_cs))))
    else:
        min_im_chis = 0.0

    chi_s_dens = chi_s_grid[..., dens, :][..., :, dens]
    im_x0_dens = him_x0_grid[..., dens, :][..., :, dens]
    im_cs_dens = him_chis_grid[..., dens, :][..., :, dens]

    return DynamicNambuSpinSusceptibilityResult(
        omegas=w_arr,
        eta=eta_use,
        nk=(n1, n2),
        q_frac=q_grid,
        pairs=pb,
        x0=x0_grid,
        chi_spin=chi_s_grid,
        chi_spin_density=chi_s_dens,
        imag_chi0_density=im_x0_dens,
        imag_chi_spin_density=im_cs_dens,
        max_static_alpha_spin=max_alpha_s,
        min_imag_eigenvalue_raw_x0=min_im_x0,
        min_imag_eigenvalue_raw_chis=min_im_chis,
        n_q_total=nq,
        n_q_computed=len(rep_q),
        energy_unit=str(bdg.energy_unit),
        is_imaginary_frequency=bool(imaginary_frequency),
        tc_claim_refused=True,
    )


def _resolve_energy_unit_eV(energy_unit: str | None, energy_unit_eV: float | None) -> float:
    if energy_unit_eV is not None:
        unit = float(energy_unit_eV)
        if unit <= 0.0:
            raise ValueError("energy_unit_eV must be positive.")
        return unit
    if energy_unit is None:
        return 1.0
    u_str = str(energy_unit).strip()
    if u_str in ("", "t", "dimensionless"):
        return 1.0
    try:
        return float(energy_to_mev(1.0, u_str)) * 1.0e-3
    except Exception:
        return 1.0


def superconducting_nmr_observables(
    bdg: NambuBdGResult,
    nuclei: Sequence[NuclearSite],
    *,
    kernel: InteractionKernel | None = None,
    energy_unit_eV: float | None = None,
    g_factor: float = 2.0,
    field_direction: Sequence[float] = (0.0, 0.0, 1.0),
    eta: float | None = None,
    kernel_type: str = "gaussian",
    mirror_permutation: Sequence[int] | None = None,
    check_broadening: bool = True,
    compare_normal_state: bool = True,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Spin-singlet superconducting NMR Knight shift `K_spin(T)` (Yosida suppression) and nuclear
    spin-lattice relaxation rate `1 / (T_1 T)` & `1 / T_1` (Hebel-Slichter vs sign-reversing
    coherence-factor diagnostic) across arbitrary `NuclearSite` hyperfine form factors.
    """
    unit = _resolve_energy_unit_eV(bdg.energy_unit, energy_unit_eV)
    g = float(g_factor)
    n1, n2 = bdg.nk
    nq = n1 * n2
    m = int(bdg.h_k.shape[-1])

    sc_resp = nambu_spin_susceptibility_and_slope(
        bdg,
        kernel=kernel,
        eta=eta,
        kernel_type=kernel_type,
        compute_x0=True,
        compute_y0=True,
        reduce_symmetry=True,
        also_compute_wide_eta=bool(check_broadening),
        use_cpp=use_cpp,
    )
    eta_use = float(sc_resp["eta"])
    pb: PairBasis = sc_resp["pairs"]
    dens = np.asarray(pb.density_indices(), dtype=np.int64)

    warnings: List[str] = []
    norm_resp: Dict[str, Any] | None = None
    norm_stoner_unstable = False
    if compare_normal_state:
        bdg_norm = run_nambu_bdg(
            bdg.wtb,
            None,
            kT=bdg.kT,
            nk=bdg.nk,
            mu=bdg.mu_normal,
            channel="singlet",
            pairing_source="fixed_gap",
            fixed_delta_k=np.zeros_like(bdg.delta_k),
            energy_unit=bdg.energy_unit,
            use_cpp=use_cpp,
        )
        try:
            norm_resp = nambu_spin_susceptibility_and_slope(
                bdg_norm,
                kernel=kernel,
                eta=eta_use,
                kernel_type=kernel_type,
                compute_x0=True,
                compute_y0=True,
                reduce_symmetry=True,
                also_compute_wide_eta=False,
                use_cpp=use_cpp,
            )
        except FluctuationPairingRefusal:
            # Normal state is Stoner-unstable at this T: RPA normal-state reference is undefined
            norm_stoner_unstable = True
            warnings.append(
                "Normal state at the same temperature is Stoner-unstable (alpha_S >= 1): "
                "normal-state RPA reference and inv_T1_ratio_vs_normal_same_T are undefined (NaN)."
            )
            norm_resp = nambu_spin_susceptibility_and_slope(
                bdg_norm,
                kernel=None,
                eta=eta_use,
                kernel_type=kernel_type,
                compute_x0=True,
                compute_y0=True,
                reduce_symmetry=True,
                also_compute_wide_eta=False,
                use_cpp=use_cpp,
            )

    def dd(arr: np.ndarray) -> np.ndarray:
        return arr[..., dens, :][..., :, dens].reshape(nq, m, m)

    y_rpa, y_bare = dd(sc_resp["y_spin"]), dd(sc_resp["y0"])
    chi0_q0 = sc_resp["x0"][0, 0][np.ix_(dens, dens)].real
    chi_q0 = sc_resp["chi_spin"][0, 0][np.ix_(dens, dens)].real
    y_wide = dd(sc_resp["y_spin_wide"]) if "y_spin_wide" in sc_resp else None

    y_n_rpa = dd(norm_resp["y_spin"]) if norm_resp is not None else None
    y_n_bare = dd(norm_resp["y0"]) if norm_resp is not None else None
    chi_n_q0 = norm_resp["chi_spin"][0, 0][np.ix_(dens, dens)].real if norm_resp is not None else None
    chi0_n_q0 = norm_resp["x0"][0, 0][np.ix_(dens, dens)].real if norm_resp is not None else None

    b_dir = np.asarray(field_direction, dtype=np.float64).reshape(3)
    b_dir = b_dir / max(float(np.linalg.norm(b_dir)), 1.0e-300)
    p_perp = np.eye(3) - np.outer(b_dir, b_dir)
    q = _q_grid(n1, n2).reshape(nq, 2)
    temperature_K = float(bdg.kT) * unit / _K_B_EV_PER_K
    moment_per_tesla = 0.5 * g * g * _MU_B_EV_PER_T / unit
    to_emu = MU_B_PER_ION_TO_EMU_PER_MOL * 1.0e-4

    projectors: Dict[str, np.ndarray] = {}
    if mirror_permutation is not None:
        perm = np.asarray(mirror_permutation, dtype=np.int64)
        pi_mat = np.zeros((m, m))
        pi_mat[np.arange(m), perm] = 1.0
        projectors = {"even": 0.5 * (np.eye(m) + pi_mat), "odd": 0.5 * (np.eye(m) - pi_mat)}

    if bdg.superconducting and bdg.max_gap > 0.0 and eta_use > 0.5 * bdg.max_gap:
        warnings.append(
            f"eta = {eta_use:.4g} > 0.5 * max_gap = {0.5 * bdg.max_gap:.4g}: coherence peak and gap edge are smeared by mesh broadening."
        )

    out_nuclei: List[Dict[str, Any]] = []
    for site in nuclei:
        f_q = _form_factors(site, m, q)
        gam_h = _H_EV_S * float(site.gamma_MHz_per_T) * 1.0e6
        prefactor = (_K_B_EV_PER_K / _HBAR_EV_S) * (g * gam_h / unit) ** 2
        g_ab = 0.5 * np.einsum("xy,aqxz,bqyz->qab", p_perp, np.conj(f_q), f_q)

        def rate(y_arr: np.ndarray, left: np.ndarray | None = None, right: np.ndarray | None = None) -> float:
            yy = y_arr if left is None else np.einsum("ab,qbc,cd->qad", left, y_arr, right)
            return prefactor * float(np.real(np.einsum("qab,qab->", g_ab, yy))) / float(nq)

        def shift(chi_arr: np.ndarray) -> np.ndarray:
            k_mat = np.zeros((3, 3))
            for a in range(m):
                chi_a = moment_per_tesla * float(np.sum(chi_arr[a, :])) * to_emu
                k_mat += np.asarray(knight_shift_from_susceptibility(chi_a, f_q[a, 0].real))
            return k_mat

        inv_t1t = rate(y_rpa)
        inv_t1t_bare = rate(y_bare)
        k_tensor = shift(chi_q0)
        k_spin = float(b_dir @ k_tensor @ b_dir)
        k_spin_bare = float(b_dir @ shift(chi0_q0) @ b_dir)
        s0 = korringa_constant_s_K(site.gamma_MHz_per_T, g)

        entry: Dict[str, Any] = {
            "label": site.label,
            "gamma_MHz_per_T": float(site.gamma_MHz_per_T),
            "K_spin": k_spin,
            "K_spin_noninteracting": k_spin_bare,
            "K_total": k_spin + float(site.K_orbital),
            "K_spin_tensor": k_tensor.tolist(),
            "inv_T1T_s_inv_K_inv": inv_t1t,
            "inv_T1T_noninteracting_s_inv_K_inv": inv_t1t_bare,
            "inv_T1_s_inv": inv_t1t * temperature_K,
            "inv_T1_noninteracting_s_inv": inv_t1t_bare * temperature_K,
            "korringa_constant_s_K": s0,
        }
        if y_wide is not None:
            entry["broadening_sensitivity_rel"] = abs(rate(y_wide) - inv_t1t) / max(abs(inv_t1t), 1.0e-300)
        if y_n_rpa is not None and y_n_bare is not None and chi_n_q0 is not None and chi0_n_q0 is not None:
            inv_t1t_n_bare = rate(y_n_bare)
            k_spin_n_bare = float(b_dir @ shift(chi0_n_q0) @ b_dir)
            if norm_stoner_unstable:
                entry["inv_T1T_normal_same_T_s_inv_K_inv"] = float("nan")
                entry["inv_T1_normal_same_T_s_inv"] = float("nan")
                entry["inv_T1_ratio_vs_normal_same_T"] = float("nan")
                entry["yosida_knight_ratio"] = float("nan")
            else:
                inv_t1t_n = rate(y_n_rpa)
                k_spin_n = float(b_dir @ shift(chi_n_q0) @ b_dir)
                entry["inv_T1T_normal_same_T_s_inv_K_inv"] = inv_t1t_n
                entry["inv_T1_normal_same_T_s_inv"] = inv_t1t_n * temperature_K
                entry["inv_T1_ratio_vs_normal_same_T"] = inv_t1t / inv_t1t_n if inv_t1t_n > 0.0 else float("nan")
                entry["yosida_knight_ratio"] = k_spin / k_spin_n if abs(k_spin_n) > 1.0e-30 else float("nan")
            entry["coherence_enhancement_bare"] = inv_t1t_bare / inv_t1t_n_bare if inv_t1t_n_bare > 0.0 else float("nan")
            entry["yosida_knight_ratio_bare"] = k_spin_bare / k_spin_n_bare if abs(k_spin_n_bare) > 1.0e-30 else float("nan")
        if projectors:
            parts = {name: rate(y_rpa, p_m, p_m) for name, p_m in projectors.items()}
            entry["parity_contributions"] = {
                "even": parts["even"],
                "odd": parts["odd"],
                "even_fraction": parts["even"] / inv_t1t if inv_t1t > 0.0 else float("nan"),
                "odd_fraction": parts["odd"] / inv_t1t if inv_t1t > 0.0 else float("nan"),
            }
        out_nuclei.append(entry)

    return {
        "temperature_K": temperature_K,
        "kT": float(bdg.kT),
        "superconducting": bool(bdg.superconducting),
        "max_gap": float(bdg.max_gap),
        "energy_unit_eV": unit,
        "g_factor": g,
        "field_direction": b_dir.tolist(),
        "eta": eta_use,
        "kernel_type": str(sc_resp["kernel_type"]),
        "alpha_spin": float(sc_resp["alpha_spin"]),
        "nuclei": out_nuclei,
        "warnings": warnings,
        "tc_claim_refused": True,
    }


def scan_superconducting_temperature_evolution(
    wtb: WannierTightBinding,
    kernel: InteractionKernel,
    kT_values: Sequence[float],
    *,
    nuclei: Sequence[NuclearSite] = (),
    nk: int | Sequence[int] = 32,
    density: float | None = None,
    mu: float | None = None,
    channel: str = "singlet",
    pairing_source: str = "rpa",
    vertex_scale: float = 1.0,
    calibrate_to_kT_inst: float | None = None,
    pair_cutoff_energy: float | None = None,
    nmr_kernel: InteractionKernel | None = None,
    energy_unit: str = "eV",
    energy_unit_eV: float | None = None,
    eta_nmr: float | None = None,
    kernel_type_nmr: str = "gaussian",
    seed: int = 0,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Descending-temperature continuation sweep across `kT_values` (warm-starting `Delta(k; T)` from
    adjacent temperatures), tracking `max_gap(T)`, `condensation_energy(T)`, Yosida Knight shift,
    and superconducting NMR `1/T_1(T)` to diagnose Hebel-Slichter coherence-peak enhancement vs
    sign-reversing (`d_{x^2-y^2}` / `s+-`) suppression.
    """
    kts = sorted([float(x) for x in kT_values], reverse=True)
    if not kts:
        raise ValueError("kT_values must be non-empty.")
    unit_ev = _resolve_energy_unit_eV(energy_unit, energy_unit_eV)

    v_scale = float(vertex_scale)
    if calibrate_to_kT_inst is not None:
        cal = calibrate_nambu_coupling_to_instability(
            wtb,
            kernel,
            kT_inst=float(calibrate_to_kT_inst),
            nk=nk,
            density=density,
            mu=mu,
            channel=channel,
            pairing_source=pairing_source,
            pair_cutoff_energy=pair_cutoff_energy,
            energy_unit=energy_unit,
            seed=seed,
            use_cpp=use_cpp,
        )
        v_scale = float(cal["vertex_scale"])

    prev_bdg: NambuBdGResult | None = None
    eta_fixed = eta_nmr
    points: List[Dict[str, Any]] = []
    for kt in kts:
        bdg = run_nambu_bdg(
            wtb,
            kernel,
            kT=kt,
            nk=nk,
            density=density,
            mu=mu,
            channel=channel,
            pairing_source=pairing_source,
            initial_delta=(prev_bdg if (prev_bdg is not None and prev_bdg.superconducting and prev_bdg.converged) else None),
            vertex_scale=v_scale,
            pair_cutoff_energy=pair_cutoff_energy,
            energy_unit=energy_unit,
            seed=seed,
            use_cpp=use_cpp,
        )
        if eta_fixed is None:
            eta_fixed = default_superconducting_nmr_broadening(bdg)
        if bdg.superconducting and bdg.converged:
            prev_bdg = bdg
        pt: Dict[str, Any] = {
            "kT": kt,
            "temperature_K": kt * unit_ev / _K_B_EV_PER_K,
            "superconducting": bool(bdg.superconducting),
            "converged": bool(bdg.converged),
            "max_gap": float(bdg.max_gap),
            "fs_rms_gap": float(bdg.fs_rms_gap),
            "condensation_energy": float(bdg.condensation_energy),
            "linearized_eigenvalue": bdg.linearized_eigenvalue,
            "irrep": (bdg.symmetry_classification.get("irrep") if bdg.symmetry_classification else None),
            "is_s_plus_minus": (bool(bdg.symmetry_classification.get("is_s_plus_minus")) if bdg.symmetry_classification else False),
        }
        if nuclei:
            nmr = superconducting_nmr_observables(
                bdg,
                nuclei,
                kernel=nmr_kernel,
                energy_unit_eV=unit_ev,
                eta=eta_fixed,
                kernel_type=kernel_type_nmr,
                check_broadening=False,
                compare_normal_state=True,
                use_cpp=use_cpp,
            )
            pt["nmr"] = nmr["nuclei"]
        points.append(pt)

    # Sort ascending in kT for convenient plotting/indexing
    points.sort(key=lambda p: p["kT"])
    sc_pts = [p for p in points if p["superconducting"]]
    peak_ratios: Dict[str, float] = {}
    if nuclei and sc_pts:
        for idx_n, site in enumerate(nuclei):
            ratios = [
                float(p["nmr"][idx_n]["inv_T1_ratio_vs_normal_same_T"])
                for p in sc_pts
                if "nmr" in p and math.isfinite(float(p["nmr"][idx_n]["inv_T1_ratio_vs_normal_same_T"]))
            ]
            peak_ratios[site.label] = max(ratios) if ratios else float("nan")

    max_hs = max(peak_ratios.values()) if peak_ratios else float("nan")
    return {
        "vertex_scale": v_scale,
        "eta_nmr": eta_fixed,
        "points": points,
        "hebel_slichter_peak_ratio_by_nucleus": peak_ratios,
        "hebel_slichter_peak_ratio": max_hs,
        "has_hebel_slichter_peak": bool(math.isfinite(max_hs) and max_hs > 1.15),
        "tc_claim_refused": True,
    }


# =============================================================================
# 8. Superfluid Phase Stiffness (2D BKT Upper Bound), Electronic Raman & ARPES
# =============================================================================


@dataclass
class SuperfluidStiffnessResult:
    """Multi-orbital Peierls superfluid phase stiffness tensor `J_s^{ab}(T)` and 2D BKT bound."""

    kT: float
    nk: Tuple[int, int]
    superconducting: bool
    phase_stiffness_tensor: np.ndarray  # (2, 2) J_s^{ab}: d^2 (Omega/N_k) / (dq_a dq_b), BKT: kT = (pi/2) J_s
    superfluid_weight_ds_tensor: np.ndarray  # (2, 2) D_s^{ab} = 4 J_s^{ab} (parabolic limit n / m^*)
    diamagnetic_tensor: np.ndarray  # (2, 2)
    paramagnetic_tensor: np.ndarray  # (2, 2)
    phase_stiffness_isotropic: float  # sqrt(max(0, det(J_s)))
    bkt_upper_bound_kT: float  # (pi / 2) * J_s^{iso}
    energy_unit: str = "eV"
    warnings: List[str] = field(default_factory=list)
    tc_claim_refused: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kT": float(self.kT),
            "nk": list(self.nk),
            "superconducting": bool(self.superconducting),
            "phase_stiffness_tensor": self.phase_stiffness_tensor.tolist(),
            "superfluid_weight_ds_tensor": self.superfluid_weight_ds_tensor.tolist(),
            "diamagnetic_tensor": self.diamagnetic_tensor.tolist(),
            "paramagnetic_tensor": self.paramagnetic_tensor.tolist(),
            "phase_stiffness_isotropic": float(self.phase_stiffness_isotropic),
            "bkt_upper_bound_kT": float(self.bkt_upper_bound_kT),
            "energy_unit": str(self.energy_unit),
            "warnings": list(self.warnings),
            "tc_claim_refused": bool(self.tc_claim_refused),
        }


@dataclass
class ElectronicRamanResult:
    """Multi-channel superconducting electronic Raman response with Coulomb backflow screening."""

    omegas: np.ndarray
    channels: Tuple[str, ...]
    chi_imag_screened: Dict[str, np.ndarray]
    chi_imag_unscreened: Dict[str, np.ndarray]
    peak_omega: Dict[str, float]
    peak_omega_over_2max_gap: Dict[str, float]
    backflow_suppression_ratio: Dict[str, float]
    eta: float
    tc_claim_refused: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "omegas": [float(x) for x in self.omegas],
            "channels": list(self.channels),
            "chi_imag_screened": {k: [float(x) for x in v] for k, v in self.chi_imag_screened.items()},
            "chi_imag_unscreened": {k: [float(x) for x in v] for k, v in self.chi_imag_unscreened.items()},
            "peak_omega": {k: float(v) for k, v in self.peak_omega.items()},
            "peak_omega_over_2max_gap": {k: float(v) for k, v in self.peak_omega_over_2max_gap.items()},
            "backflow_suppression_ratio": {k: float(v) for k, v in self.backflow_suppression_ratio.items()},
            "eta": float(self.eta),
            "tc_claim_refused": bool(self.tc_claim_refused),
        }


def _bloch_derivatives_2d(
    wtb: WannierTightBinding,
    nk: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Bloch derivatives `v_x, v_y` (first) and `t_xx, t_yy, t_xy` (second) of `H_0(k)`
    with respect to dimensionless crystal momentum `k_tilde = 2 pi k_frac` (`a = 1`).
    Returns five `(n1, n2, M, M)` Hermitian arrays.
    """
    from .fluctuation_pairing import _TightBindingData

    n1, n2 = int(nk[0]), int(nk[1])
    tb = _TightBindingData.from_wannier(wtb, shift_fermi=True)
    m = tb.num_orb
    kf = _mesh_k(n1, n2)  # (n1*n2, 2)
    r2 = tb.r2.astype(np.float64)  # (nR, 2)
    rx = r2[:, 0]
    ry = r2[:, 1]
    phases = np.exp(2.0j * math.pi * (kf @ r2.T))  # (nk, nR)

    def _build(weights: np.ndarray) -> np.ndarray:
        arr = np.einsum("nr,rab->nab", phases * weights[None, :], tb.h_r).reshape(n1, n2, m, m)
        return 0.5 * (arr + np.conj(np.swapaxes(arr, -1, -2)))

    vx = _build(1.0j * rx)
    vy = _build(1.0j * ry)
    txx = _build(-(rx * rx))
    tyy = _build(-(ry * ry))
    txy = _build(-(rx * ry))
    return vx, vy, txx, tyy, txy


def _compute_stiffness_core(
    h_k: np.ndarray,
    v_list: Tuple[np.ndarray, np.ndarray],
    t_mat: Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    u_mat: np.ndarray,
    v_mat: np.ndarray,
    ev: np.ndarray,
    kt: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n1, n2 = int(h_k.shape[0]), int(h_k.shape[1])
    nq = float(n1 * n2)
    m = int(h_k.shape[-1])
    w_bdg = np.concatenate([u_mat, v_mat], axis=2)  # (n1, n2, 2M, 2M)
    w_dag = np.conj(np.swapaxes(w_bdg, -1, -2))
    f_ev = _fermi(ev / kt)  # (n1, n2, 2M)
    lind = _lindhard(ev[..., :, None], ev[..., None, :], kt)  # (n1, n2, 2M, 2M) >= 0

    def _lift_nambu(op_el: np.ndarray) -> np.ndarray:
        op_mk_t = np.swapaxes(_minus_k_2d(op_el), -1, -2)
        out = np.zeros((n1, n2, 2 * m, 2 * m), dtype=np.complex128)
        out[..., :m, :m] = op_el
        out[..., m:, m:] = -op_mk_t
        return out

    def _exp_diag(m_nambu: np.ndarray) -> float:
        mw = m_nambu @ w_bdg
        diag_m = np.real(np.sum(np.conj(w_bdg) * mw, axis=2))
        return float(np.sum(f_ev * diag_m)) / nq

    j_eig: List[np.ndarray] = [w_dag @ _lift_nambu(0.5 * v_list[a]) @ w_bdg for a in range(2)]

    dia = np.zeros((2, 2), dtype=np.float64)
    para = np.zeros((2, 2), dtype=np.float64)
    for a in range(2):
        for b in range(a, 2):
            d_val = _exp_diag(_lift_nambu(0.25 * t_mat[a][b]))
            p_val = -float(np.sum(lind * np.real(j_eig[a] * np.swapaxes(j_eig[b], -1, -2)))) / nq
            dia[a, b] = dia[b, a] = d_val
            para[a, b] = para[b, a] = p_val

    js = dia + para

    # Relax internal orbital U(1) gauge phases (minimal quantum metric / Schur complement):
    # guarantees exact invariance under unit-cell choice and intra-cell orbital positions.
    if m > 1:
        eye_m = np.eye(m, dtype=np.float64)
        j_orb_eig: List[np.ndarray] = []
        for p in range(m):
            diff_p = (eye_m[:, p][:, None] - eye_m[:, p][None, :])[None, None, :, :]
            v_p = -1.0j * diff_p * h_k
            j_orb_eig.append(w_dag @ _lift_nambu(v_p) @ w_bdg)

        c_mat = np.zeros((2, m), dtype=np.float64)
        for a in range(2):
            for p in range(m):
                diff_p = (eye_m[:, p][:, None] - eye_m[:, p][None, :])[None, None, :, :]
                m_ap = -0.5j * diff_p * v_list[a]
                d_ap = _exp_diag(_lift_nambu(m_ap))
                p_ap = -float(np.sum(lind * np.real(j_eig[a] * np.swapaxes(j_orb_eig[p], -1, -2)))) / nq
                c_mat[a, p] = d_ap + p_ap

        if float(np.max(np.abs(c_mat))) > 1.0e-12:
            k_mat = np.zeros((m, m), dtype=np.float64)
            for p in range(m):
                diff_p = (eye_m[:, p][:, None] - eye_m[:, p][None, :])[None, None, :, :]
                for q in range(p, m):
                    diff_q = (eye_m[:, q][:, None] - eye_m[:, q][None, :])[None, None, :, :]
                    m_pq = -(diff_p * diff_q) * h_k
                    d_pq = _exp_diag(_lift_nambu(m_pq))
                    p_pq = -float(np.sum(lind * np.real(j_orb_eig[p] * np.swapaxes(j_orb_eig[q], -1, -2)))) / nq
                    k_mat[p, q] = k_mat[q, p] = d_pq + p_pq
            evals_k, evecs_k = np.linalg.eigh(k_mat)
            k_scale = max(float(np.max(np.abs(evals_k))), 1.0e-12)
            inv_k = np.where(evals_k > 1.0e-9 * k_scale, 1.0 / np.where(evals_k > 1.0e-9 * k_scale, evals_k, 1.0), 0.0)
            k_pinv = (evecs_k * inv_k[None, :]) @ evecs_k.T
            relax = c_mat @ k_pinv @ c_mat.T
            js = js - relax
            para = para - relax

    return js, dia, para


def compute_superfluid_stiffness(bdg: NambuBdGResult) -> SuperfluidStiffnessResult:
    """
    Computes the exact multi-orbital Peierls 2D superfluid phase stiffness tensor `J_s^{ab}(T)`
    (including both conventional intraband, interband/quantum-geometric, and internal orbital-phase
    relaxation contributions) via exact second-order Daleckii-Krein perturbation theory:

        J_s^{ab}(T) = (1 / N_k) sum_k [ sum_n f(E_n) <n| M_{ab}(k) |n>
                        - sum_{n,m} L(E_n, E_m; kT) Re(<n| J_a(k) |m> <m| J_b(k) |n>) ] - (C K^+ C^T)_{ab},

    where `J_a = (1/2) diag(v_a(k), -v_a(-k)^T)` and `M_{ab} = (1/4) diag(t_{ab}(k), -t_{ab}(-k)^T)`.
    The isotropic stiffness is `J_s^{iso} = sqrt(max(0, det J_s))` (invariant under unimodular lattice
    basis changes), and the Nelson-Kosterlitz BKT condition is `k_B T_BKT = (pi / 2) J_s^{iso}(T_BKT)`.
    """
    n1, n2 = bdg.nk
    kt = float(bdg.kT)
    vx, vy, txx, tyy, txy = _bloch_derivatives_2d(bdg.wtb, bdg.nk)
    v_list = (vx, vy)
    t_mat = ((txx, txy), (txy, tyy))
    ev = np.asarray(bdg.evals, dtype=np.float64)

    js, dia, para = _compute_stiffness_core(bdg.h_k, v_list, t_mat, bdg.u_mat, bdg.v_mat, ev, kt)
    det_js = float(js[0, 0] * js[1, 1] - js[0, 1] * js[1, 0])
    js_iso = math.sqrt(max(0.0, det_js))

    warnings: List[str] = []
    if bdg.superconducting:
        if det_js <= 0.0:
            warnings.append(
                f"Superconducting state has non-positive stiffness determinant det(J_s)={det_js:.4g} on nk={bdg.nk}; "
                "k-mesh may be under-resolved relative to Delta / v_F."
            )
        elif n1 >= 4 and n2 >= 4 and n1 % 2 == 0 and n2 % 2 == 0:
            js_half, _, _ = _compute_stiffness_core(
                bdg.h_k[::2, ::2],
                (vx[::2, ::2], vy[::2, ::2]),
                ((txx[::2, ::2], txy[::2, ::2]), (txy[::2, ::2], tyy[::2, ::2])),
                bdg.u_mat[::2, ::2],
                bdg.v_mat[::2, ::2],
                ev[::2, ::2],
                kt,
            )
            det_half = float(js_half[0, 0] * js_half[1, 1] - js_half[0, 1] * js_half[1, 0])
            js_iso_half = math.sqrt(max(0.0, det_half))
            rel_diff = abs(js_iso - js_iso_half) / max(abs(js_iso), abs(js_iso_half), 1.0e-12)
            if rel_diff > 0.05:
                warnings.append(
                    f"Superfluid stiffness may be under-resolved on nk={bdg.nk}: "
                    f"full-mesh J_s={js_iso:.4g} vs half-mesh J_s={js_iso_half:.4g} (rel_diff={rel_diff:.1%}); refine nk."
                )

    return SuperfluidStiffnessResult(
        kT=kt,
        nk=bdg.nk,
        superconducting=bool(bdg.superconducting),
        phase_stiffness_tensor=js,
        superfluid_weight_ds_tensor=4.0 * js,
        diamagnetic_tensor=dia,
        paramagnetic_tensor=para,
        phase_stiffness_isotropic=js_iso,
        bkt_upper_bound_kT=0.5 * math.pi * js_iso,
        energy_unit=str(bdg.energy_unit),
        warnings=warnings,
        tc_claim_refused=True,
    )


@dataclass
class PearlScreeningResult:
    """2D Pearl screening length `Lambda_Pearl = 2 lambda_L^2 / d` and effective 3D London depth `lambda_L`."""

    kT: float
    nk: Tuple[int, int]
    superconducting: bool
    energy_unit: str
    layer_thickness_angstrom: float
    phase_stiffness_isotropic: float
    superfluid_weight_ds_isotropic: float
    pearl_lambda_angstrom: float
    pearl_lambda_x_angstrom: float
    pearl_lambda_y_angstrom: float
    london_lambda_3d_nm: float
    bkt_upper_bound_kT: float
    warnings: List[str] = field(default_factory=list)
    tc_claim_refused: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kT": float(self.kT),
            "nk": list(self.nk),
            "superconducting": bool(self.superconducting),
            "energy_unit": str(self.energy_unit),
            "layer_thickness_angstrom": float(self.layer_thickness_angstrom),
            "phase_stiffness_isotropic": float(self.phase_stiffness_isotropic),
            "superfluid_weight_ds_isotropic": float(self.superfluid_weight_ds_isotropic),
            "pearl_lambda_angstrom": float(self.pearl_lambda_angstrom),
            "pearl_lambda_x_angstrom": float(self.pearl_lambda_x_angstrom),
            "pearl_lambda_y_angstrom": float(self.pearl_lambda_y_angstrom),
            "london_lambda_3d_nm": float(self.london_lambda_3d_nm),
            "bkt_upper_bound_kT": float(self.bkt_upper_bound_kT),
            "warnings": list(self.warnings),
            "tc_claim_refused": bool(self.tc_claim_refused),
        }


def compute_pearl_and_london_lengths(
    bdg_or_stiffness: NambuBdGResult | SuperfluidStiffnessResult,
    *,
    energy_unit: str | None = None,
    layer_thickness_angstrom: float = 6.5,
) -> PearlScreeningResult:
    r"""
    Converts the 2D superfluid phase stiffness `J_s^{ab}(T)` from `compute_superfluid_stiffness`
    into the 2D Pearl magnetic screening length
        `\Lambda_{\mathrm{Pearl}} = \frac{2 \lambda_L^2}{d} = \frac{\hbar^2}{2 \mu_0 e^2 J_s}`
    [in `Angstrom`] and effective 3D London penetration depth `\lambda_L = \sqrt{\Lambda_{\mathrm{Pearl}} d / 2}`
    [in `nm`]. Returns `+inf` when `J_s <= 0`.
    """
    d_A = float(layer_thickness_angstrom)
    if d_A <= 0.0:
        raise ValueError(f"layer_thickness_angstrom must be positive, got {d_A}.")

    if isinstance(bdg_or_stiffness, NambuBdGResult):
        st = compute_superfluid_stiffness(bdg_or_stiffness)
        e_unit = str(bdg_or_stiffness.energy_unit) if energy_unit is None else str(energy_unit)
    elif isinstance(bdg_or_stiffness, SuperfluidStiffnessResult):
        st = bdg_or_stiffness
        e_unit = str(st.energy_unit) if energy_unit is None else str(energy_unit)
    else:
        raise TypeError(
            "bdg_or_stiffness must be a NambuBdGResult or SuperfluidStiffnessResult."
        )

    unit_to_J = energy_to_mev(1.0, e_unit) * MEV_TO_J
    d_m = d_A * 1.0e-10
    elem_q = EV_TO_J  # exact CODATA elementary charge e [C] == 1 eV / 1 V
    pref_m = (PLANCK_HBAR_J_S ** 2) / (2.0 * _MU0_SI * (elem_q ** 2))

    def _js_to_pearl_A(js_val: float) -> float:
        js_J = float(js_val) * unit_to_J
        if js_J <= 1.0e-35:
            return float("inf")
        return (pref_m / js_J) * 1.0e10

    js_iso = float(st.phase_stiffness_isotropic)
    lp_iso_A = _js_to_pearl_A(js_iso)
    lp_x_A = _js_to_pearl_A(float(st.phase_stiffness_tensor[0, 0]))
    lp_y_A = _js_to_pearl_A(float(st.phase_stiffness_tensor[1, 1]))
    lam_3d_nm = math.sqrt(0.5 * (lp_iso_A * 1.0e-10) * d_m) * 1.0e9 if math.isfinite(lp_iso_A) else float("inf")

    warnings: List[str] = []
    if st.superconducting and js_iso <= 0.0:
        warnings.append(
            "Superconducting state has non-positive discrete phase stiffness J_s <= 0: "
            "the k-mesh nk may be under-resolved relative to the gap scale Delta / bandwidth."
        )

    return PearlScreeningResult(
        kT=float(st.kT),
        nk=st.nk,
        superconducting=bool(st.superconducting),
        energy_unit=e_unit,
        layer_thickness_angstrom=d_A,
        phase_stiffness_isotropic=js_iso,
        superfluid_weight_ds_isotropic=4.0 * js_iso,
        pearl_lambda_angstrom=lp_iso_A,
        pearl_lambda_x_angstrom=lp_x_A,
        pearl_lambda_y_angstrom=lp_y_A,
        london_lambda_3d_nm=lam_3d_nm,
        bkt_upper_bound_kT=float(st.bkt_upper_bound_kT),
        warnings=warnings,
        tc_claim_refused=True,
    )


def estimate_bkt_temperature(
    wtb: WannierTightBinding,
    kernel: InteractionKernel,
    *,
    kT_inst: float,
    nk: int | Sequence[int] = 28,
    density: float | None = None,
    mu: float | None = None,
    channel: str = "singlet",
    pairing_source: str = "bare",
    vertex_scale: float = 1.0,
    n_grid: int = 10,
    energy_unit: str = "eV",
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Estimates the 2D Berezinskii-Kosterlitz-Thouless phase-ordering temperature `kT_bkt`
    by solving the Nelson-Kosterlitz universal jump condition `k_B T_BKT = (pi / 2) J_s^{iso}(T_BKT)`
    using self-consistent Nambu-BdG superfluid stiffness `J_s^{iso}(T)` across `T in (0, T_inst]`.
    """
    kt_ref = float(kT_inst)
    if kt_ref <= 0.0:
        raise ValueError("kT_inst must be positive.")
    ng = max(5, int(n_grid))
    ratios = np.linspace(1.05, 0.12, ng)
    pts: List[Dict[str, Any]] = []
    prev_delta: np.ndarray | None = None

    def _eval_at(kt_val: float, seed: np.ndarray | None) -> Tuple[NambuBdGResult, SuperfluidStiffnessResult]:
        bdg_i = run_nambu_bdg(
            wtb,
            kernel,
            kT=kt_val,
            nk=nk,
            density=density,
            mu=mu,
            channel=channel,
            pairing_source=pairing_source,
            vertex_scale=vertex_scale,
            initial_delta=seed,
            energy_unit=energy_unit,
            use_cpp=use_cpp,
        )
        st_i = compute_superfluid_stiffness(bdg_i)
        return bdg_i, st_i

    warnings: List[str] = []
    for r in ratios:
        kt_i = float(kt_ref * r)
        bdg_i, st_i = _eval_at(kt_i, prev_delta)
        if bdg_i.superconducting and bdg_i.converged:
            prev_delta = bdg_i.delta_k
        g_val = 0.5 * math.pi * st_i.phase_stiffness_isotropic - kt_i
        pts.append(
            {
                "kT": kt_i,
                "T_over_Tinst": kt_i / kt_ref,
                "superconducting": bool(bdg_i.superconducting),
                "max_gap": float(bdg_i.max_gap),
                "phase_stiffness_iso": float(st_i.phase_stiffness_isotropic),
                "superfluid_weight_ds_iso": float(4.0 * st_i.phase_stiffness_isotropic),
                "nk_line_2_over_pi_kT": float(2.0 * kt_i / math.pi),
                "g_bkt": float(g_val),
            }
        )

    pts.sort(key=lambda p: p["kT"])
    kT_bkt = float("nan")
    bracket: Tuple[Dict[str, Any], Dict[str, Any]] | None = None
    for i in range(len(pts) - 1):
        if pts[i]["g_bkt"] >= 0.0 and pts[i + 1]["g_bkt"] <= 0.0:
            bracket = (pts[i], pts[i + 1])
            break

    if bracket is not None:
        lo_p, hi_p = bracket
        lo_t, lo_g = lo_p["kT"], lo_p["g_bkt"]
        hi_t, hi_g = hi_p["kT"], hi_p["g_bkt"]
        seed_ref = prev_delta
        for _ in range(3):
            if abs(hi_g - lo_g) > 1.0e-14:
                frac = max(0.15, min(0.85, lo_g / (lo_g - hi_g)))
                mid_t = lo_t + frac * (hi_t - lo_t)
            else:
                mid_t = 0.5 * (lo_t + hi_t)
            bdg_m, st_m = _eval_at(mid_t, seed_ref)
            if bdg_m.superconducting and bdg_m.converged:
                seed_ref = bdg_m.delta_k
            mid_g = 0.5 * math.pi * st_m.phase_stiffness_isotropic - mid_t
            if mid_g >= 0.0:
                lo_t, lo_g = mid_t, mid_g
            else:
                hi_t, hi_g = mid_t, mid_g
        if abs(hi_g - lo_g) > 1.0e-14:
            kT_bkt = lo_t + (lo_g / (lo_g - hi_g)) * (hi_t - lo_t)
        else:
            kT_bkt = 0.5 * (lo_t + hi_t)
    elif pts and pts[0]["g_bkt"] < 0.0:
        # Very low-density / phase-fluctuation-dominated regime: extrapolate below lowest grid point
        kT_bkt = min(pts[0]["kT"], 0.5 * math.pi * pts[0]["phase_stiffness_iso"])
        warnings.append(
            "Nelson-Kosterlitz crossing lies below the lowest scanned temperature; kT_bkt is extrapolated."
        )
    else:
        warnings.append(
            "No Nelson-Kosterlitz crossing ((pi/2) J_s(T) = k_B T) found in the scanned temperature range; "
            "(pi/2) J_s remained above k_B T up to the highest scanned temperature."
        )

    ratio_bkt = (kT_bkt / kt_ref) if math.isfinite(kT_bkt) else float("nan")
    suppression = max(0.0, 1.0 - ratio_bkt) if math.isfinite(ratio_bkt) else float("nan")
    return {
        "kT_bkt": float(kT_bkt),
        "kT_inst": float(kt_ref),
        "bkt_to_mean_field_ratio": float(ratio_bkt),
        "phase_fluctuation_suppression": float(suppression),
        "zero_t_stiffness_extrapolated": float(pts[0]["phase_stiffness_iso"]) if pts else 0.0,
        "points": pts,
        "warnings": warnings,
        "tc_claim_refused": True,
    }


def compute_superconducting_electronic_raman(
    bdg: NambuBdGResult,
    *,
    channels: Sequence[str] = ("A1g", "B1g", "B2g"),
    omega_max: float | None = None,
    n_omega: int = 181,
    eta: float | None = None,
    custom_vertices: Dict[str, np.ndarray] | None = None,
) -> ElectronicRamanResult:
    """
    Computes multi-channel superconducting electronic Raman spectra `chi''_{gamma gamma}(omega)`
    across effective-mass symmetry vertices (`A1g`, `B1g`, `B2g`, or custom orbital matrices)
    both unscreened and with exact long-wavelength Coulomb / particle-number backflow screening:

        chi_tilde^R_{gg}(w) = chi^R_{gg}(w) - chi^R_{g1}(w) chi^R_{1g}(w) / chi^R_{11}(w).
    """
    n1, n2 = bdg.nk
    nq = float(n1 * n2)
    m = int(bdg.h_k.shape[-1])
    kt = float(bdg.kT)

    _vx, _vy, t11, t22, t12 = _bloch_derivatives_2d(bdg.wtb, bdg.nk)
    # Transform second derivatives from fractional crystal momentum to Cartesian k
    # using the lattice metric invariant under the detected 2D point group.
    a_lat = np.eye(2, dtype=np.float64)
    try:
        ns_pg = normal_state(bdg.wtb, nk=(min(n1, 16), min(n2, 16)), kT=kt, mu=bdg.mu_normal, energy_unit=bdg.energy_unit)
        ops_pg = detect_point_group(ns_pg)
        if ops_pg:
            g_rec = np.mean([g.T @ g for g in ops_pg], axis=0).astype(np.float64)
            g_real = np.linalg.inv(g_rec)
            g_real = g_real / math.sqrt(max(float(np.linalg.det(g_real)), 1.0e-30))
            a_lat = np.linalg.cholesky(g_real)
    except Exception:
        a_lat = np.eye(2, dtype=np.float64)
    txx = (
        (a_lat[0, 0] ** 2) * t11
        + 2.0 * a_lat[0, 0] * a_lat[1, 0] * t12
        + (a_lat[1, 0] ** 2) * t22
    )
    tyy = (
        (a_lat[0, 1] ** 2) * t11
        + 2.0 * a_lat[0, 1] * a_lat[1, 1] * t12
        + (a_lat[1, 1] ** 2) * t22
    )
    txy = (
        a_lat[0, 0] * a_lat[0, 1] * t11
        + (a_lat[0, 0] * a_lat[1, 1] + a_lat[1, 0] * a_lat[0, 1]) * t12
        + a_lat[1, 0] * a_lat[1, 1] * t22
    )
    built_in: Dict[str, np.ndarray] = {
        "A1g": 0.5 * (txx + tyy),
        "B1g": 0.5 * (txx - tyy),
        "B2g": txy,
    }
    if custom_vertices:
        for k, v in custom_vertices.items():
            built_in[str(k)] = np.asarray(v, dtype=np.complex128)

    ch_list = tuple(str(c) for c in channels)
    for ch in ch_list:
        if ch not in built_in:
            raise ValueError(f"Unknown Raman channel {ch!r}; available: {sorted(built_in)}.")

    om_hi = max(3.2 * max(bdg.max_gap, bdg.kT), 0.1) if omega_max is None else float(omega_max)
    nw = max(21, int(n_omega))
    omegas = np.linspace(0.0, om_hi, nw, dtype=np.float64)
    dw = float(omegas[1] - omegas[0])
    eta_use = max(0.06 * max(bdg.max_gap, bdg.kT), 2.0 * dw) if eta is None else float(eta)
    if eta_use <= 0.0:
        raise ValueError("eta must be positive.")

    w_bdg = np.concatenate([bdg.u_mat, bdg.v_mat], axis=2)  # (n1, n2, 2M, 2M)
    w_dag = np.conj(np.swapaxes(w_bdg, -1, -2))
    ev = np.asarray(bdg.evals, dtype=np.float64).reshape(-1, 2 * m)  # (nk, 2M)
    f_ev = _fermi(ev / kt)  # (nk, 2M)
    # Pair energy differences & occupation differences for n != m
    nb = 2 * m
    d_e = ev[:, :, None] - ev[:, None, :]  # (nk, 2M, 2M) = E_n - E_m
    d_f = f_ev[:, :, None] - f_ev[:, None, :]  # (nk, 2M, 2M) = f(E_n) - f(E_m)
    off_diag = ~np.eye(nb, dtype=bool)[None, :, :]
    d_f = np.where(off_diag, d_f, 0.0)

    def _lift_and_rotate(gam: np.ndarray) -> np.ndarray:
        g_mk_t = np.swapaxes(_minus_k_2d(gam), -1, -2)
        g_nambu = np.zeros((n1, n2, nb, nb), dtype=np.complex128)
        g_nambu[..., :m, :m] = gam
        g_nambu[..., m:, m:] = -g_mk_t
        rot = (w_dag @ g_nambu @ w_bdg).reshape(-1, nb, nb)
        return np.where(off_diag, rot, 0.0)

    eye_orb = np.broadcast_to(np.eye(m, dtype=np.complex128)[None, None, :, :], (n1, n2, m, m)).copy()
    g1_rot = _lift_and_rotate(eye_orb)
    g1_rot_t = np.swapaxes(g1_rot, -1, -2)

    # Flatten (nk, 2M, 2M) keeping only pairs with |d_f| > 1e-12
    mask_nz = np.abs(d_f) > 1.0e-12
    de_nz = d_e[mask_nz]  # (P_nz,)
    df_nz = d_f[mask_nz]
    w11_nz = df_nz * (g1_rot[mask_nz] * g1_rot_t[mask_nz])

    def _eval_chi(weights_nz: np.ndarray) -> np.ndarray:
        out = np.zeros(nw, dtype=np.complex128)
        if weights_nz.size == 0:
            return out
        chunk = 16384
        z_om = omegas[:, None] + 1.0j * eta_use  # (nw, 1)
        for p0 in range(0, weights_nz.size, chunk):
            p1 = min(weights_nz.size, p0 + chunk)
            denom = z_om + de_nz[None, p0:p1]
            out += -np.sum(weights_nz[None, p0:p1] / denom, axis=1) / nq
        return out

    chi_11 = _eval_chi(w11_nz)
    chi_unscr: Dict[str, np.ndarray] = {}
    chi_scr: Dict[str, np.ndarray] = {}
    pk_om: Dict[str, float] = {}
    pk_ratio: Dict[str, float] = {}
    bf_ratio: Dict[str, float] = {}
    two_d = 2.0 * max(float(bdg.max_gap), 1.0e-12)

    for ch in ch_list:
        gg_rot = _lift_and_rotate(built_in[ch])
        gg_rot_t = np.swapaxes(gg_rot, -1, -2)
        chi_gg = _eval_chi(df_nz * (gg_rot[mask_nz] * gg_rot_t[mask_nz]))
        chi_g1 = _eval_chi(df_nz * (gg_rot[mask_nz] * g1_rot_t[mask_nz]))
        chi_1g = _eval_chi(df_nz * (g1_rot[mask_nz] * gg_rot_t[mask_nz]))
        safe_11 = np.where(np.abs(chi_11) > 1.0e-14, chi_11, 1.0)
        backflow = np.where(np.abs(chi_11) > 1.0e-14, (chi_g1 * chi_1g) / safe_11, 0.0)
        chi_t = chi_gg - backflow

        im_u = np.maximum(0.0, np.imag(chi_gg))
        im_s = np.maximum(0.0, np.imag(chi_t))
        chi_unscr[ch] = im_u
        chi_scr[ch] = im_s
        i_pk = int(np.argmax(im_s)) if im_s.size else 0
        pk_om[ch] = float(omegas[i_pk])
        pk_ratio[ch] = float(omegas[i_pk] / two_d)
        max_u = float(np.max(im_u)) if im_u.size else 0.0
        max_s = float(np.max(im_s)) if im_s.size else 0.0
        bf_ratio[ch] = float(max_s / max_u) if max_u > 1.0e-15 else 1.0

    return ElectronicRamanResult(
        omegas=omegas,
        channels=ch_list,
        chi_imag_screened=chi_scr,
        chi_imag_unscreened=chi_unscr,
        peak_omega=pk_om,
        peak_omega_over_2max_gap=pk_ratio,
        backflow_suppression_ratio=bf_ratio,
        eta=eta_use,
        tc_claim_refused=True,
    )


def build_2d_bz_arpes_path(
    preset: str = "square_high_symmetry",
    *,
    points_per_segment: int = 40,
) -> Dict[str, Any]:
    """
    Constructs a labeled 2D fractional-coordinate Brillouin-zone path (`k_frac in [0, 1)^2`)
    for Bogoliubov ARPES spectroscopy (`square_high_symmetry`, `nodal_cut`, `antinodal_cut`).
    """
    key = str(preset).strip().lower()
    if key == "square_high_symmetry":
        nodes = [("Γ", (0.0, 0.0)), ("X", (0.5, 0.0)), ("M", (0.5, 0.5)), ("Γ", (0.0, 0.0))]
    elif key == "nodal_cut":
        nodes = [("Γ", (0.0, 0.0)), ("M", (0.5, 0.5))]
    elif key == "antinodal_cut":
        nodes = [("X", (0.5, 0.0)), ("M", (0.5, 0.5))]
    else:
        raise ValueError(f"Unknown ARPES path preset {preset!r}; expected 'square_high_symmetry', 'nodal_cut', or 'antinodal_cut'.")

    n_seg = max(4, int(points_per_segment))
    k_pts: List[np.ndarray] = []
    s_vals: List[float] = []
    tick_pos: List[float] = [0.0]
    tick_lab: List[str] = [nodes[0][0]]
    s_acc = 0.0
    for idx in range(len(nodes) - 1):
        p0 = np.array(nodes[idx][1], dtype=np.float64)
        p1 = np.array(nodes[idx + 1][1], dtype=np.float64)
        seg_len = float(np.linalg.norm(p1 - p0))
        ts = np.linspace(0.0, 1.0, n_seg, endpoint=(idx == len(nodes) - 2))
        for t in ts:
            k_pts.append((1.0 - t) * p0 + t * p1)
            s_vals.append(s_acc + float(t) * seg_len)
        s_acc += seg_len
        tick_pos.append(s_acc)
        tick_lab.append(nodes[idx + 1][0])

    return {
        "preset": key,
        "k_path": np.asarray(k_pts, dtype=np.float64),
        "s_coord": np.asarray(s_vals, dtype=np.float64),
        "tick_positions": tick_pos,
        "tick_labels": tick_lab,
    }


def compute_bogoliubov_arpes_cut(
    bdg: NambuBdGResult,
    *,
    preset: str = "square_high_symmetry",
    k_path: np.ndarray | Sequence[Sequence[float]] | None = None,
    points_per_segment: int = 40,
    omega_max: float | None = None,
    n_omega: int = 241,
    eta: float | None = None,
    kernel_type: str = "gaussian",
) -> Dict[str, Any]:
    """
    Evaluates momentum-resolved Bogoliubov ARPES `A_SC(k, w)` along a labeled 2D Brillouin-zone
    cut, returning positive quasiparticle dispersion `E_+(k)`, particle/hole coherence weights
    `|u_k|^2, |v_k|^2`, and minimum quasiparticle energy along the cut.
    """
    from .fluctuation_pairing import _TightBindingData

    if k_path is None:
        path_info = build_2d_bz_arpes_path(preset, points_per_segment=points_per_segment)
        kp = path_info["k_path"]
    else:
        kp = np.asarray(k_path, dtype=np.float64).reshape(-1, 2)
        ds = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(kp, axis=0), axis=1))])
        path_info = {"preset": "custom", "k_path": kp, "s_coord": ds, "tick_positions": [0.0, float(ds[-1])], "tick_labels": ["start", "end"]}

    spec = compute_superconducting_spectroscopy(
        bdg,
        omega_max=omega_max,
        n_omega=n_omega,
        eta=eta,
        kernel_type=kernel_type,
        k_path=kp,
    )
    m = int(bdg.h_k.shape[-1])
    tb = _TightBindingData.from_wannier(bdg.wtb, shift_fermi=True)
    hk_p = tb.bloch(kp)
    hmk_p = tb.bloch(-kp)
    dk_p = _bilinear(bdg.delta_k, kp)
    eye_p = np.eye(m, dtype=np.complex128)[None, :, :]
    h_bdg_p = np.empty((kp.shape[0], 2 * m, 2 * m), dtype=np.complex128)
    h_bdg_p[:, :m, :m] = hk_p - bdg.mu * eye_p
    h_bdg_p[:, m:, m:] = -np.swapaxes(hmk_p - bdg.mu * eye_p, -1, -2)
    h_bdg_p[:, :m, m:] = dk_p
    h_bdg_p[:, m:, :m] = np.conj(np.swapaxes(dk_p, -1, -2))
    h_bdg_p = 0.5 * (h_bdg_p + np.conj(np.swapaxes(h_bdg_p, -1, -2)))
    ev_p, vec_p = np.linalg.eigh(h_bdg_p)
    ev_pos = ev_p[:, m:]  # (n_kp, M) >= 0
    u2_w = np.sum(np.abs(vec_p[:, :m, :]) ** 2, axis=1)  # (n_kp, 2M)
    v2_w = np.sum(np.abs(vec_p[:, m:, :]) ** 2, axis=1)  # (n_kp, 2M)

    return {
        "preset": path_info["preset"],
        "k_path": kp,
        "s_coord": path_info["s_coord"],
        "tick_positions": path_info["tick_positions"],
        "tick_labels": path_info["tick_labels"],
        "omegas": spec.omegas,
        "arpes_a_kw": spec.arpes_a_kw,
        "arpes_a_kw_normal": spec.arpes_a_kw_normal,
        "quasiparticle_dispersion_pos": ev_pos,
        "min_quasiparticle_energy": float(np.min(ev_pos)),
        "u2_weight": u2_w,
        "v2_weight": v2_w,
        "eta": spec.eta,
        "tc_claim_refused": True,
    }
