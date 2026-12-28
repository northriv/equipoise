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
    so1, so2 = o1 // 2 - c1 // 2, o2 // 2 - c2 // 2
    st1, st2 = t1 // 2 - c1 // 2, t2 // 2 - c2 // 2
    r_new[st1 : st1 + c1, st2 : st2 + c2] = r_old[so1 : so1 + c1, so2 : so2 + c2]
    if o1 % 2 == 0 and t1 > o1:
        r_new[st1, :] *= 0.5
        r_new[st1 + o1, :] += r_new[st1, :]
    if o2 % 2 == 0 and t2 > o2:
        r_new[:, st2] *= 0.5
        r_new[:, st2 + o2] += r_new[:, st2]
    return np.fft.fft2(np.fft.ifftshift(r_new, axes=(0, 1)), axes=(0, 1))


def _diis_extrapolate(xs: List[np.ndarray], rs: List[np.ndarray]) -> np.ndarray | None:
    """Pulay DIIS linear combination of iterates `xs` minimizing `||sum_i c_i r_i||_2` s.t. `sum c_i = 1`."""
    m = len(rs)
    if m < 2:
        return None
    b = np.zeros((m + 1, m + 1), dtype=np.float64)
    for i in range(m):
        for j in range(i, m):
            v = float(np.real(np.vdot(rs[i], rs[j])))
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
        return None
    coeffs = sol[:m]
    if not np.all(np.isfinite(coeffs)) or float(np.sum(np.abs(coeffs))) > 25.0:
        return None
    out = np.zeros_like(xs[-1])
    for c, x in zip(coeffs, xs):
        out = out + float(c) * x
    return out


def _anderson_step(
    xs: List[np.ndarray],
    rs: List[np.ndarray],
    beta: float,
    rcond: float = 1.0e-9,
) -> np.ndarray | None:
    """Anderson acceleration step `dx` for fixed-point residual `r(x) = g(x) - x`."""
    if len(rs) < 2:
        return None
    r_last = rs[-1]
    x_last = xs[-1]
    dr = np.column_stack([r_last - r for r in rs[:-1]])
    dx = np.column_stack([x_last - x for x in xs[:-1]])
    if np.iscomplexobj(dr) or np.iscomplexobj(r_last):
        dr_real = np.vstack([dr.real, dr.imag])
        rl_real = np.concatenate([r_last.real, r_last.imag])
    else:
        dr_real = dr
        rl_real = r_last
    try:
        gamma, *_ = np.linalg.lstsq(dr_real, rl_real, rcond=rcond)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(gamma)) or float(np.sum(np.abs(gamma))) > 1.0e6:
        return None
    step = float(beta) * r_last - (dx + float(beta) * dr) @ gamma
    if not np.all(np.isfinite(step)):
        return None
    return step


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
    superconducting: bool | None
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
    energy_unit: str = "meV"
    tc_claim_refused: bool = True
    warnings: List[str] = field(default_factory=list)
    _energy_unit_explicit: bool = field(default=True, repr=False)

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
            "superconducting": (None if self.superconducting is None else bool(self.superconducting)),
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
    superconducting: bool | None
    converged: bool
    iterations: int
    residual: float
    linearized_eigenvalue: float
    max_gap_omega0: float
    fs_rms_gap_omega0: float
    parity_error: float
    symmetry_classification: Dict[str, Any] | None = None
    warnings: List[str] = field(default_factory=list)
    tc_claim_refused: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kT": float(self.kT),
            "channel": self.channel,
            "n_matsubara": int(self.omegas.size),
            "n_fs": int(self.phi.shape[1]) if self.phi.ndim == 2 else 0,
            "superconducting": (None if self.superconducting is None else bool(self.superconducting)),
            "converged": bool(self.converged),
            "iterations": int(self.iterations),
            "residual": float(self.residual),
            "linearized_eigenvalue": float(self.linearized_eigenvalue),
            "max_gap_omega0": float(self.max_gap_omega0),
            "fs_rms_gap_omega0": float(self.fs_rms_gap_omega0),
            "parity_error": float(self.parity_error),
            "symmetry_classification": self.symmetry_classification,
            "warnings": list(self.warnings),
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
    warnings: List[str] = field(default_factory=list)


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


def _solve_linearized_bdg_modes(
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
) -> Tuple[float, np.ndarray, float, np.ndarray | None]:
    """
    Exact linearized BdG Jacobian `L_BdG[delta_Delta]` via band-space divided differences
    and Arnoldi iteration; returns `(lambda_1, mode_1, lambda_2, mode_2)`.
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
        return 0.0, np.zeros(shape, dtype=np.complex128), 0.0, None
    start = start / nrm

    vals, vecs, _res, _it = _arnoldi_largest(matvec, start, n_eig=2, max_iter=max_iter, tol=tol)

    def _canonicalize(v: np.ndarray) -> np.ndarray:
        mode = pauli_project_orbital_gap(v.reshape(shape), channel=channel)
        flat = mode.reshape(-1)
        piv = flat[int(np.argmax(np.abs(flat)))]
        if abs(piv) > 1.0e-30:
            mode = mode * (abs(piv) / piv)
        if float(np.max(np.abs(np.imag(mode)))) <= 1.0e-6 * max(float(np.max(np.abs(mode))), 1.0e-300):
            mode = np.real(mode).astype(np.complex128)
        return mode

    lam1 = float(np.real(vals[0]))
    mode1 = _canonicalize(vecs[0])
    if len(vals) >= 2 and len(vecs) >= 2:
        lam2 = float(np.real(vals[1]))
        mode2: np.ndarray | None = _canonicalize(vecs[1])
    else:
        lam2 = 0.0
        mode2 = None
    return lam1, mode1, lam2, mode2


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
    lam1, mode1, _lam2, _mode2 = _solve_linearized_bdg_modes(
        ns,
        inf_r,
        pair_terms,
        channel=channel,
        c_k=c_k,
        c_mk_t=c_mk_t,
        seed=seed,
        max_iter=max_iter,
        tol=tol,
    )
    return lam1, mode1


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
    energy_unit: str = "meV",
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
    cls = cls_list[0] if cls_list else None
    if cls is not None:
        # Gauge-invariant check for broken time-reversal symmetry (TRSB) in real-space gap:
        # Optimal global U(1) phase phi_0 = 0.5 * arg(sum(Delta_R^2)) minimizes ||Im(e^{-i phi_0} Delta_R)||.
        delta_r = np.fft.ifft2(delta_k, axes=(0, 1)).reshape(-1)
        nrm_r = float(np.linalg.norm(delta_r))
        if nrm_r > 1.0e-30:
            z2_sum = complex(np.sum(delta_r * delta_r))
            phi0 = 0.5 * math.atan2(z2_sum.imag, z2_sum.real)
            d_rot = delta_r * complex(math.cos(-phi0), math.sin(-phi0))
            trsb_frac = float(np.linalg.norm(d_rot.imag)) / nrm_r
        else:
            trsb_frac = 0.0
        trsb = bool(trsb_frac > 0.05)
        cls["time_reversal_broken"] = trsb
        cls["trsb_imag_fraction"] = float(trsb_frac)
        purity = float(cls.get("irrep_purity", 1.0))
        mult = cls.get("irrep_multiplicities") or {}
        if purity < 0.85 and mult:
            sig = sorted(
                ((k, float(v)) for k, v in mult.items() if float(v) > 0.10),
                key=lambda kv: -kv[1],
            )
            if len(sig) >= 2:
                names = [k for k, _ in sig]
                joiner = "+i" if trsb else "+"
                cls["irrep"] = joiner.join(names)
                cls["mixed_irreps"] = names
                cls["is_mixed_irrep"] = True
                if trsb:
                    cls["hint"] = f"mixed {cls['irrep']} (time-reversal symmetry broken)"
                else:
                    cls["hint"] = f"mixed {cls['irrep']}"
            else:
                cls["is_mixed_irrep"] = False
        else:
            cls["is_mixed_irrep"] = False
    return fs_rms, min_e, cls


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
    energy_unit: str | None = None,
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

    energy_unit_explicit = energy_unit is not None
    e_unit = "meV" if energy_unit is None else str(energy_unit)

    nk_tup = _normalize_nk2(nk)
    ns = normal_state(wtb, nk=nk_tup, kT=float(kT), density=density, mu=mu, energy_unit=e_unit)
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
            grand_potential_sc=float("nan"),
            grand_potential_normal=om_norm,
            condensation_energy=float("nan"),
            pauli_symmetry_error=_pauli_symmetry_error(d_use, ch),
            symmetry_classification=sym_cls,
            energy_unit=e_unit,
            tc_claim_refused=True,
            warnings=warnings,
            _energy_unit_explicit=energy_unit_explicit,
        )

    if kernel is None:
        raise ValueError(f"kernel is required for pairing_source={src!r}.")

    if feedback_chi and not (src == "rpa" and ch == "singlet"):
        warnings.append(
            f"feedback_chi=True is only supported for pairing_source='rpa' and channel='singlet' "
            f"(got pairing_source={src!r}, channel={ch!r}); feedback_chi is ignored."
        )
        feedback_chi = False

    if src == "flex_static" and flex_result is not None:
        if not bool(getattr(flex_result, "converged", True)):
            warnings.append(
                f"flex_result did not converge (converged=False, residual={getattr(flex_result, 'residual', float('nan')):.2e}); "
                "static FLEX pairing kernel may be unreliable."
            )
        fl_kt = float(getattr(flex_result.state, "kT", flex_result.state.grid.kT))
        if abs(fl_kt - float(kT)) > 1.0e-6 * max(1.0, abs(float(kT))):
            warnings.append(
                f"flex_result.state.kT={fl_kt:.6g} does not match BdG kT={float(kT):.6g}."
            )
        if calibrate_to_kT_inst is not None and abs(float(calibrate_to_kT_inst) - fl_kt) > 1.0e-6 * max(1.0, abs(fl_kt)):
            warnings.append(
                f"calibrate_to_kT_inst={float(calibrate_to_kT_inst):.6g} differs from flex_result.state.kT={fl_kt:.6g}."
            )
        fl_dens = 2.0 * float(np.sum(flex_result.orbital_occupations_per_spin))
        bdg_dens_ref = float(density) if density is not None else float(ev_norm["density"])
        if abs(fl_dens - bdg_dens_ref) > 1.0e-3 * max(1.0, abs(bdg_dens_ref)):
            warnings.append(
                f"flex_result total density={fl_dens:.6g} does not match BdG normal-state density={bdg_dens_ref:.6g}."
            )
        fl_hk = getattr(flex_result.state, "h_k", None)
        if fl_hk is not None:
            fl_hk_arr = np.asarray(fl_hk, dtype=np.complex128)
            if fl_hk_arr.shape != h_k.shape or float(np.max(np.abs(fl_hk_arr - h_k))) > 1.0e-6 * max(1.0, float(np.max(np.abs(h_k)))):
                warnings.append("flex_result.state.h_k dispersion does not match the BdG WannierTightBinding Hamiltonian.")
        fl_k = flex_result.kernel
        q_chk = _q_grid(n1, n2)
        k_mismatch = fl_k.u_spin.shape != kernel.u_spin.shape or fl_k.u_bare.shape != kernel.u_bare.shape
        if not k_mismatch:
            us_fl, uc_fl = fl_k.matrices_at(q_chk)
            us_bdg, uc_bdg = kernel.matrices_at(q_chk)
            k_mismatch = (
                float(np.max(np.abs(us_fl - us_bdg))) > 1.0e-6 * max(1.0, float(np.max(np.abs(us_bdg))))
                or float(np.max(np.abs(uc_fl - uc_bdg))) > 1.0e-6 * max(1.0, float(np.max(np.abs(uc_bdg))))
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
            energy_unit=e_unit,
            seed=seed,
            use_cpp=use_cpp,
        )
        if abs(v_scale - 1.0) > 1.0e-12:
            warnings.append(
                f"vertex_scale={v_scale:.6g} was supplied together with calibrate_to_kT_inst={float(calibrate_to_kT_inst):.6g}; "
                "applying vertex_scale as a multiplier on the calibrated coupling."
            )
        v_scale = v_scale * float(cal["vertex_scale"])

    inf_r, pair_terms, _as, _ac = _build_static_pairing_kernel_r(
        ns, kernel, channel=ch, pairing_source=src, flex_result=flex_result, vertex_scale=v_scale, use_cpp=use_cpp
    )
    c_k, c_mk_t = _window_matrix_k(ns, pair_cutoff_energy)
    lam_lin, lead_mode, lam_2, mode_2 = _solve_linearized_bdg_modes(
        ns, inf_r, pair_terms, channel=ch, c_k=c_k, c_mk_t=c_mk_t, seed=seed
    )

    if initial_delta is not None:
        raw_init = initial_delta.delta_k if isinstance(initial_delta, NambuBdGResult) else np.asarray(initial_delta, dtype=np.complex128)
        delta_seed = pauli_project_orbital_gap(_resize_delta_fourier(raw_init, nk_tup), channel=ch)
        if float(np.max(np.abs(delta_seed))) <= 1.0e-12 and lam_lin > 1.0 + 1.0e-7:
            amp = 1.5 * float(kT) * math.sqrt(max(lam_lin - 1.0, 0.04))
            delta_seed = amp * lead_mode / max(float(np.max(np.abs(lead_mode))), 1.0e-300)
    elif symmetry_seed is not None:
        amp = 1.5 * float(kT) * math.sqrt(max(abs(lam_lin - 1.0), 0.1))
        delta_seed = _symmetry_seed_delta(ns, symmetry_seed, ch, amp)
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
                energy_unit=e_unit,
                tc_claim_refused=True,
                warnings=warnings,
                _energy_unit_explicit=energy_unit_explicit,
            )
        amp = 1.5 * float(kT) * math.sqrt(max(lam_lin - 1.0, 0.04))
        delta_seed = amp * lead_mode / max(float(np.max(np.abs(lead_mode))), 1.0e-300)

    def _solve_from_seed(
        d_init: np.ndarray,
        inf_r_in: np.ndarray,
        pair_terms_in: List[Tuple[int, int, int, int, int, int]],
        do_feedback: bool,
    ) -> Tuple[np.ndarray, float, Dict[str, Any], bool, float, int]:
        d_cur = d_init.copy()
        m_cur = mu_norm
        ir_cur = inf_r_in
        pt_cur = pair_terms_in
        xs_h: List[np.ndarray] = []
        rs_h: List[np.ndarray] = []
        conv = False
        res = float("inf")
        prev_res = float("inf")
        prev_df: np.ndarray | None = None
        a_eff = min(max(float(mixing), 0.02), 1.0)
        s_steps = 0
        ev_s = ev_norm
        iters = 0
        and_hist = max(int(diis_history), 8)
        need_feedback = bool(do_feedback and src == "rpa" and ch == "singlet")
        feedback_applied = not need_feedback

        for it in range(1, int(max_iter) + 1):
            iters = it
            if density is not None:
                m_cur, ev_s = _solve_mu_nambu(h_k, d_cur, float(density), float(kT), m_cur, use_cpp=use_cpp)
            else:
                ev_s = _evaluate_nambu_bdg_mesh(h_k, d_cur, m_cur, float(kT), use_cpp=use_cpp)

            if need_feedback and (it > 1 or initial_delta is not None):
                feedback_applied = True
                tmp_bdg = NambuBdGResult(
                    wtb=wtb, kernel=kernel, channel=ch, pairing_source=src, nk=nk_tup, kT=float(kT),
                    mu=m_cur, mu_normal=mu_norm, density=float(ev_s["density"]),
                    orbital_occupations=np.asarray(ev_s["orbital_occupations"]), delta_k=d_cur,
                    phi_k=np.asarray(ev_s["phi_k"]), evals=np.asarray(ev_s["evals"]),
                    u_mat=np.asarray(ev_s["u_mat"]), v_mat=np.asarray(ev_s["v_mat"]), h_k=h_k,
                    superconducting=True, converged=False, iterations=it, residual=res,
                    linearized_eigenvalue=lam_lin, vertex_scale=v_scale, max_gap=float(np.max(np.abs(d_cur))),
                    fs_rms_gap=0.0, min_quasiparticle_energy_on_fs=0.0, grand_potential_sc=0.0,
                    grand_potential_normal=om_norm, condensation_energy=0.0, pauli_symmetry_error=0.0,
                    energy_unit=e_unit, _energy_unit_explicit=energy_unit_explicit,
                )
                x0_sc_spin = nambu_spin_susceptibility_and_slope(
                    tmp_bdg, kernel=None, compute_y0=False, reduce_symmetry=True, use_cpp=use_cpp,
                    anomalous_sign=1.0, _allow_unconverged=True,
                )["x0"]
                x0_sc_charge = nambu_spin_susceptibility_and_slope(
                    tmp_bdg, kernel=None, compute_y0=False, reduce_symmetry=True, use_cpp=False,
                    anomalous_sign=-1.0, _allow_unconverged=True,
                )["x0"]
                ir_cur, pt_cur, _as2, _ac2 = _build_static_pairing_kernel_r(
                    ns,
                    kernel,
                    channel=ch,
                    pairing_source="rpa",
                    x0_override=x0_sc_spin,
                    x0_charge_override=x0_sc_charge,
                    vertex_scale=v_scale,
                    use_cpp=use_cpp,
                )

            phi_cur = np.asarray(ev_s["phi_k"], dtype=np.complex128)
            d_tgt = pauli_project_orbital_gap(
                _apply_static_pairing_convolution(phi_cur, ir_cur, pt_cur, c_k, c_mk_t),
                channel=ch,
            )
            df = d_tgt - d_cur
            sc = max(float(np.max(np.abs(d_tgt))), float(np.max(np.abs(d_cur))), 1.0e-12)
            res = float(np.max(np.abs(df)))
            if feedback_applied and res <= float(tol) * max(1.0, sc):
                d_cur = d_tgt
                conv = True
                break

            nrm_cur = float(np.linalg.norm(d_cur))
            nrm_tgt = float(np.linalg.norm(d_tgt))
            oscillating = prev_df is not None and float(np.real(np.vdot(df, prev_df))) < 0.0
            if oscillating:
                a_eff = max(0.08, 0.5 * a_eff)
                s_steps = 0
            elif res > 1.25 * prev_res and it > 3:
                a_eff = max(0.08, 0.65 * a_eff)
                s_steps = 0
            elif res < 0.98 * prev_res:
                s_steps += 1
                if s_steps >= 4:
                    a_eff = min(float(mixing), 1.15 * a_eff)
                    s_steps = 0
            prev_res = res
            prev_df = df.copy()

            d_lin = (1.0 - a_eff) * d_cur + a_eff * d_tgt
            if int(diis_history) >= 2:
                xs_h.append(d_cur.reshape(-1).copy())
                rs_h.append(df.reshape(-1).copy())
                if len(xs_h) > and_hist:
                    xs_h.pop(0)
                    rs_h.pop(0)
                beta_and = min(a_eff, 0.25) if lam_lin > 1.0 + 1.0e-7 else a_eff
                step = _anderson_step(xs_h, rs_h, beta=beta_and) if len(xs_h) >= 2 else None
                if step is not None:
                    step_arr = step.reshape(d_cur.shape)
                    max_cur = float(np.max(np.abs(d_cur)))
                    max_step = float(np.max(np.abs(step_arr)))
                    if lam_lin > 1.0 + 1.0e-7 and max_cur > 1.0e-6 * float(kT) and max_step > 0.30 * max_cur:
                        step_arr = step_arr * (0.30 * max_cur / max_step)
                    d_cand = d_cur + step_arr
                    cand_nrm = float(np.linalg.norm(d_cand))
                    if lam_lin > 1.0 + 1.0e-7 and nrm_tgt > 1.0e-12 and cand_nrm < 0.70 * nrm_tgt:
                        d_cur = pauli_project_orbital_gap(d_lin, channel=ch)
                    elif lam_lin <= 1.0 + 1.0e-7 and cand_nrm > 1.5 * max(nrm_cur, nrm_tgt, 1.0e-30):
                        d_cur = pauli_project_orbital_gap(d_lin, channel=ch)
                    else:
                        d_cur = pauli_project_orbital_gap(d_cand, channel=ch)
                else:
                    d_cur = pauli_project_orbital_gap(d_lin, channel=ch)
            else:
                d_cur = pauli_project_orbital_gap(d_lin, channel=ch)

        return d_cur, m_cur, ev_s, conv, res, iters

    delta_cur, mu_cur, ev_sc, converged, residual, it_done = _solve_from_seed(
        delta_seed, inf_r, pair_terms, bool(feedback_chi)
    )

    def _eval_thermodynamics(d_sol: np.ndarray, m_sol: float) -> Tuple[float, Dict[str, Any], float, float, float]:
        if density is not None:
            m_f, ev_f = _solve_mu_nambu(h_k, d_sol, float(density), float(kT), m_sol, use_cpp=use_cpp)
        else:
            m_f = m_sol
            ev_f = _evaluate_nambu_bdg_mesh(h_k, d_sol, m_f, float(kT), use_cpp=use_cpp)
        p_f = np.asarray(ev_f["phi_k"], dtype=np.complex128)
        mg_f = float(np.max(np.abs(d_sol)))
        dc_f = float(np.real(np.mean(np.sum(np.conj(d_sol) * p_f, axis=(-2, -1)))))
        om_f = float(ev_f["omega_kin_pair"]) - dc_f
        if density is not None:
            ce_f = (om_f + m_f * float(ev_f["density"])) - f_norm
        else:
            ce_f = om_f - om_norm
        return m_f, ev_f, mg_f, om_f, ce_f

    if not converged:
        warnings.append(f"Nambu-BdG did not reach tol={tol:.2e} within {max_iter} iterations (residual={residual:.2e}).")
        is_sc: bool | None = None if lam_lin > 1.0 + 1.0e-7 else False
        delta_cur = zero_delta
        ev_sc = ev_norm
        mu_cur = mu_norm
        phi_k = np.asarray(ev_norm["phi_k"], dtype=np.complex128)
        max_gap = float("nan")
        om_sc = float("nan")
        cond_e = float("nan")
    else:
        mu_cur, ev_sc, max_gap, om_sc, cond_e = _eval_thermodynamics(delta_cur, mu_cur)

        # Probe competing symmetry-broken (pure orthogonal channel and mixed TRSB e.g. s+id) states
        # whenever a second orthogonal pairing channel is also linearly unstable (lambda_2 > 1),
        # including when warm-started with initial_delta (e.g. during temperature scans).
        if (
            symmetry_seed is None
            and not feedback_chi
            and max_gap > 1.0e-7
            and mode_2 is not None
            and lam_2 > 1.0 + 1.0e-7
        ):
            d_nrm = float(np.linalg.norm(delta_cur))
            best_orth: np.ndarray | None = None
            best_orth_ratio = 0.0
            for cand_m in (mode_2, lead_mode):
                if cand_m is None:
                    continue
                m_orth = cand_m - (np.vdot(delta_cur, cand_m) / max(d_nrm * d_nrm, 1.0e-300)) * delta_cur
                ratio = float(np.linalg.norm(m_orth)) / max(float(np.linalg.norm(cand_m)), 1.0e-300)
                if ratio > best_orth_ratio:
                    best_orth_ratio = ratio
                    best_orth = m_orth
            m2_orth = best_orth if best_orth is not None else np.zeros_like(delta_cur)
            m2_max = float(np.max(np.abs(m2_orth)))
            if best_orth_ratio > 1.0e-6 and m2_max > 1.0e-12:
                m2_unit = m2_orth / m2_max
                pure2_seed = pauli_project_orbital_gap(max_gap * m2_unit, channel=ch)
                trsb_seed = pauli_project_orbital_gap(
                    delta_cur + 0.8j * max_gap * m2_unit,
                    channel=ch,
                )
                conv_trsb = False
                for is_trsb_cand, cand_seed in ((False, pure2_seed), (True, trsb_seed)):
                    d_alt, m_alt, _ev_alt, conv_alt, res_alt, it_alt = _solve_from_seed(
                        cand_seed, inf_r, pair_terms, False
                    )
                    if is_trsb_cand:
                        conv_trsb = bool(conv_alt)
                    if conv_alt:
                        m_alt, ev_alt, mg_alt, om_alt, ce_alt = _eval_thermodynamics(d_alt, m_alt)
                        if ce_alt < cond_e - 1.0e-7 * max(1.0, abs(cond_e)):
                            delta_cur = d_alt
                            mu_cur = m_alt
                            ev_sc = ev_alt
                            max_gap = mg_alt
                            om_sc = om_alt
                            cond_e = ce_alt
                            residual = res_alt
                            it_done = it_alt
                if not conv_trsb:
                    warnings.append(
                        f"A competing pairing channel is also linearly unstable (lambda_2={lam_2:.4f}, lambda_1={lam_lin:.4f}); "
                        "another or mixed-symmetry (e.g. s+id) pairing state lies close and may have lower free energy."
                    )

        # Stability of the solution. Anderson mixing (like Newton's method) converges to saddle points of the grand
        # potential as well: push the state in directions of all pairing channels, follow the plain iteration, which
        # leaves a saddle point, and keep the state of lowest free energy.
        if symmetry_seed is None and not feedback_chi and max_gap > 1.0e-7:

            def _plain_step(d_in: np.ndarray, m_in: float, eval_energy: bool) -> Tuple[np.ndarray, float, float]:
                """One plain iteration `d -> K phi(d)` and the mean-field energy of its result."""

                def _mesh(d: np.ndarray, m: float) -> Tuple[float, Dict[str, Any]]:
                    if density is not None:
                        return _solve_mu_nambu(h_k, d, float(density), float(kT), m, use_cpp=use_cpp)
                    return m, _evaluate_nambu_bdg_mesh(h_k, d, m, float(kT), use_cpp=use_cpp)

                m_s, ev_s = _mesh(d_in, m_in)
                phi_s = np.asarray(ev_s["phi_k"], dtype=np.complex128)
                d_s = pauli_project_orbital_gap(
                    _apply_static_pairing_convolution(phi_s, inf_r, pair_terms, c_k, c_mk_t), channel=ch
                )
                if not eval_energy:
                    return d_s, m_s, math.nan
                m_s, ev_s = _mesh(d_s, m_s)
                # Full HFB variational mean-field energy of rho(d_s): exact upper bound for any interaction sign.
                phi_s = np.asarray(ev_s["phi_k"], dtype=np.complex128)
                k_phi = pauli_project_orbital_gap(
                    _apply_static_pairing_convolution(phi_s, inf_r, pair_terms, c_k, c_mk_t), channel=ch
                )
                om_s = float(ev_s["omega_kin_pair"]) + float(
                    np.real(np.mean(np.sum(np.conj(phi_s) * k_phi - 2.0 * np.conj(d_s) * phi_s, axis=(-2, -1))))
                )
                ce_s = (om_s + m_s * float(ev_s["density"]) - f_norm) if density is not None else (om_s - om_norm)
                return d_s, m_s, ce_s

            def _same_state(d_in: np.ndarray, tol_rel: float) -> bool:
                """Check equivalence to the current solution up to a global U(1) phase."""
                ov = complex(np.vdot(delta_cur, d_in))
                ph = ov / abs(ov) if abs(ov) > 0.0 else 1.0
                return float(np.max(np.abs(d_in - ph * delta_cur))) < tol_rel * max_gap

            rng_s = np.random.default_rng(20)
            for _round in range(6):
                noise = rng_s.normal(size=delta_cur.shape) + 1.0j * rng_s.normal(size=delta_cur.shape)
                push = pauli_project_orbital_gap(
                    _apply_static_pairing_convolution(noise, inf_r, pair_terms, c_k, c_mk_t), channel=ch
                )
                push_max = float(np.max(np.abs(push)))
                if push_max <= 1.0e-300:
                    break
                d_try = delta_cur + (0.3 if _round < 3 else 1.0) * max_gap / push_max * push
                m_try = mu_cur
                ce_try = math.inf
                e_tol = 1.0e-6 * max(abs(cond_e), 1.0e-12)
                returned = False
                res_try = math.inf
                it_plain = 0
                # A repulsive part of the interaction makes the plain iteration oscillate: damp the step until stable.
                # Effective length 42 (60 full steps) to leave a saddle point; once below cond_e, up to 420 to settle.
                step = 0.7
                length = 0.0
                d_step = np.zeros_like(d_try)
                for _ip in range(1, 3001):
                    it_plain = _ip
                    want_energy = (_ip % 10 == 0)
                    d_new, m_try, ce_new = _plain_step(d_try, m_try, want_energy)
                    res_try = float(np.max(np.abs(d_new - d_try)))
                    if float(np.real(np.vdot(d_step, d_new - d_try))) < 0.0:
                        step = max(0.6 * step, 0.01)
                    d_step = d_new - d_try
                    d_try = d_try + step * d_step
                    length += step
                    if want_energy:
                        ce_try = ce_new
                        returned = _same_state(d_try, 1.0e-3)
                        if returned or (length >= 42.0 and ce_try >= cond_e - e_tol) or length >= 420.0:
                            break
                    if res_try <= float(tol) * max(1.0, float(np.max(np.abs(d_new)))):
                        if not want_energy:
                            _, m_try, ce_try = _plain_step(d_try, m_try, True)
                            returned = _same_state(d_try, 1.0e-3)
                        break
                if returned or ce_try >= cond_e - e_tol:
                    continue
                d_alt, m_alt, _ev_alt, conv_alt, res_alt, it_alt = _solve_from_seed(d_try, inf_r, pair_terms, False)
                if conv_alt:
                    m_alt, ev_alt, mg_alt, om_alt, ce_alt = _eval_thermodynamics(d_alt, m_alt)
                if not (conv_alt and ce_alt <= ce_try + e_tol) and res_try <= float(tol) * max(1.0, float(np.max(np.abs(d_try)))):
                    # Anderson mixing returned to the saddle point; keep the converged plain-iteration state.
                    d_alt, conv_alt, res_alt, it_alt = d_try, True, res_try, it_plain
                    m_alt, ev_alt, mg_alt, om_alt, ce_alt = _eval_thermodynamics(d_alt, m_try)
                if conv_alt and ce_alt < cond_e:
                    delta_cur, mu_cur, ev_sc, max_gap, om_sc, cond_e = d_alt, m_alt, ev_alt, mg_alt, om_alt, ce_alt
                    residual, it_done = res_alt, it_alt
                else:
                    warnings.append(
                        "The converged state is a saddle point: a state of lower free energy exists, but it did not converge."
                    )
                    break

        phi_k = np.asarray(ev_sc["phi_k"], dtype=np.complex128)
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
        max_gap=(max_gap if is_sc is True else (float("nan") if not converged else 0.0)),
        fs_rms_gap=(fs_rms if is_sc is True else (float("nan") if not converged else 0.0)),
        min_quasiparticle_energy_on_fs=(min_e if converged else float("nan")),
        grand_potential_sc=float(om_sc),
        grand_potential_normal=om_norm,
        condensation_energy=float(cond_e),
        pauli_symmetry_error=_pauli_symmetry_error(delta_cur, ch),
        symmetry_classification=sym_cls if is_sc is True else None,
        energy_unit=e_unit,
        tc_claim_refused=True,
        warnings=warnings,
        _energy_unit_explicit=energy_unit_explicit,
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
    prev_res = float("inf")
    prev_diff_p: np.ndarray | None = None
    last_used_diis = False
    mix_eff = min(max(float(mixing), 0.02), 1.0)
    s_steps = 0
    it_done = 0
    el_warnings: List[str] = []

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

        oscillating = (not last_used_diis) and prev_diff_p is not None and float(np.vdot(diff_p, prev_diff_p)) < 0.0
        if oscillating:
            mix_eff = max(0.05, 0.5 * mix_eff)
            s_steps = 0
        elif (not last_used_diis) and residual > 1.25 * prev_res and it > 3:
            mix_eff = max(0.05, 0.65 * mix_eff)
            s_steps = 0
        elif residual < 0.98 * prev_res:
            s_steps += 1
            if s_steps >= 4:
                mix_eff = min(float(mixing), 1.15 * mix_eff)
                s_steps = 0
        prev_res = residual
        prev_diff_p = diff_p.copy()

        z_lin = (1.0 - mix_eff) * z_cur + mix_eff * z_new
        p_lin = (1.0 - mix_eff) * phi + mix_eff * phi_new
        nrm_p_cur = float(np.linalg.norm(phi))
        nrm_p_tgt = float(np.linalg.norm(phi_new))
        p_growing = nrm_p_tgt > 1.05 * max(nrm_p_cur, 1.0e-30)
        last_used_diis = False
        if int(diis_history) >= 2 and not p_growing:
            if v_ext is not None:
                xs_hist.append(np.concatenate([p_lin.reshape(-1), z_lin.reshape(-1)]))
                rs_hist.append(np.concatenate([diff_p.reshape(-1), diff_z.reshape(-1)]))
            else:
                xs_hist.append(p_lin.reshape(-1).copy())
                rs_hist.append(diff_p.reshape(-1).copy())
            if len(xs_hist) > int(diis_history):
                xs_hist.pop(0)
                rs_hist.pop(0)
            x_diis = _diis_extrapolate(xs_hist, rs_hist) if len(xs_hist) >= 2 else None
            if x_diis is not None:
                p_diis = x_diis[: n * nf]
                z_diis = x_diis[n * nf :] if v_ext is not None else None
            else:
                p_diis = None
                z_diis = None
            min_ratio = 0.85 if lam_lin > 1.0 + 1.0e-7 else 0.25
            min_nrm_ref = max(nrm_p_tgt, 0.5 * nrm_p_cur) if lam_lin > 1.0 + 1.0e-7 else nrm_p_tgt
            z_ok = z_diis is None or bool(np.all(z_diis > 0.1))
            if p_diis is not None and z_ok and float(np.linalg.norm(p_diis)) >= min_ratio * min_nrm_ref:
                phi = p_diis.reshape(n, nf)
                z_cur = z_diis.reshape(n, nf) if z_diis is not None else z_lin
                last_used_diis = True
            else:
                phi = p_lin
                z_cur = z_lin
        else:
            xs_hist.clear()
            rs_hist.clear()
            phi = p_lin
            z_cur = z_lin
        if partner is not None:
            phi = 0.5 * (phi + sgn * phi[:, p_idx])

    delta = phi / np.maximum(z_cur, 1.0e-300)
    if not converged:
        el_warnings.append(
            f"Nonlinear Eliashberg did not converge within {max_iter} iterations (residual={residual:.2e}, tol={tol:.2e})."
        )
        is_sc: bool | None = None if lam_lin > 1.0 + 1.0e-7 else False
        max_g0 = float("nan")
        rms_g0 = float("nan")
        par_err = float("nan")
    else:
        max_g0 = float(np.max(np.abs(delta[0])))
        is_sc = bool(max_g0 > 1.0e-7)
        if not is_sc:
            if lam_lin > 1.0 + 1.0e-7:
                converged = False
                is_sc = None
                max_g0 = float("nan")
                rms_g0 = float("nan")
                par_err = 0.0
                el_warnings.append(
                    f"Normal state is linearly unstable (lambda={lam_lin:.4f} > 1), but nonlinear Eliashberg collapsed to zero gap."
                )
            else:
                phi = np.zeros_like(phi)
                delta = np.zeros_like(delta)
                max_g0 = 0.0
                rms_g0 = 0.0
                par_err = 0.0
        else:
            rms_g0 = math.sqrt(float(np.sum(w * (delta[0] ** 2)) / max(float(np.sum(w)), 1.0e-300)))
            par_err = (
                float(np.max(np.abs(delta[:, p_idx] - sgn * delta))) / max(float(np.max(np.abs(delta))), 1.0e-300)
                if partner is not None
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
        warnings=el_warnings,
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
    mixing: float = 0.5,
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
        mixing=mixing,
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
        lifted_bdg.converged = bool(nl.converged)
        lifted_bdg.residual = float(nl.residual)
        lifted_bdg.iterations = int(nl.iterations)
        if not nl.converged:
            lifted_bdg.warnings.append(
                f"Lifted from unconverged nonlinear Eliashberg solution (residual={nl.residual:.2e})."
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
    n_omega: int | None = None,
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
    spec_warnings: List[str] = []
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
        bdg.converged = bool(state.converged)
        bdg.residual = float(state.residual)
        el_res: NonlinearEliashbergResult | None = state
    else:
        bdg = state
        el_res = None

    n1, n2 = bdg.nk
    m = int(bdg.h_k.shape[-1])
    ev_flat = bdg.evals.reshape(-1)
    width = max(float(np.max(ev_flat) - np.min(ev_flat)), 1.0e-30)
    eta_est = 0.30 * width / float(min(n1, n2))
    max_gap_clean = float(bdg.max_gap) if math.isfinite(float(bdg.max_gap)) else 0.0
    if omega_max is None:
        om_hi = max(float(np.max(np.abs(ev_flat))) + 2.5 * eta_est, 4.0 * max(max_gap_clean, float(bdg.kT)))
    else:
        om_hi = float(omega_max)
    nw = max(21, int(401 if n_omega is None else n_omega))
    if n_omega is None and eta is None and bdg.superconducting and max_gap_clean > 1.0e-7:
        # Refine default frequency grid so 2.5*dw does not artificially inflate eta above small gaps
        dw_base = 2.0 * om_hi / float(nw - 1)
        if 2.5 * dw_base > max(eta_est, 0.25 * max_gap_clean):
            target_dw = max(0.4 * eta_est, 0.08 * max_gap_clean, 2.0 * om_hi / 2000.0)
            nw_need = int(math.ceil(2.0 * om_hi / target_dw)) + 1
            if nw_need % 2 == 0:
                nw_need += 1
            nw = max(nw, min(2001, nw_need))
    omegas = np.linspace(-om_hi, om_hi, nw, dtype=np.float64)
    dw = float(omegas[1] - omegas[0])
    eta_use = max(eta_est, 2.5 * dw) if eta is None else float(eta)
    if eta_use <= 0.0:
        raise ValueError("eta must be positive.")
    if (
        eta is None
        and bdg.converged
        and bdg.superconducting
        and max_gap_clean > 1.0e-7
        and eta_use > 0.30 * max_gap_clean
        and 2.5 * dw >= eta_est
    ):
        spec_warnings.append(
            f"Spectroscopy frequency-grid broadening eta={eta_use:.4g} exceeds 0.30 * max_gap={0.30 * max_gap_clean:.4g}; "
            "sub-gap tunneling DOS and coherence peak position may be broadened (set omega_max, n_omega, or eta)."
        )

    if not bdg.converged:
        spec_warnings.append(
            f"Input superconducting state did not converge (converged=False, residual={bdg.residual:.2e}); "
            "spectroscopy observables are undefined (NaN)."
        )
        nan_w = np.full(nw, float("nan"), dtype=np.float64)
        return SuperconductingSpectroscopyResult(
            omegas=omegas,
            dos_per_spin=nan_w.copy(),
            dos_normal_per_spin=nan_w.copy(),
            dos_orbital_per_spin=np.full((nw, m), float("nan"), dtype=np.float64),
            didv_total=nan_w.copy(),
            didv_normalized=nan_w.copy(),
            zero_bias_dos_ratio=float("nan"),
            coherence_peak_omega=float("nan"),
            gap_morphology="unconverged",
            spectral_sum_rule_per_spin=float("nan"),
            eta=eta_use,
            kernel_type=ktype,
            arpes_k_path=None,
            arpes_a_kw=None,
            arpes_a_kw_normal=None,
            eliashberg_pade_dos=None,
            warnings=spec_warnings,
        )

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
    didv_n_max = float(np.max(didv_n)) if didv_n.size else 0.0
    didv_floor = 1.0e-3 * didv_n_max
    didv_norm = np.where(
        didv_n > didv_floor,
        didv_sc / np.where(didv_n > didv_floor, didv_n, 1.0),
        float("nan"),
    )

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
    # Test for sign changes ONLY along each connected Fermi contour (with gauge-invariant parallel transport),
    # so sign differences between disconnected Fermi sheets/pockets are not misclassified as nodal.
    has_fs_sign_change = False
    if bdg.superconducting and bdg.max_gap > 1.0e-7 and bdg.fs_rms_gap > 1.0e-12:
        try:
            nk_fs_m = max(32, min(n1, n2))
            ns_morph = normal_state(bdg.wtb, nk=bdg.nk, kT=bdg.kT, mu=bdg.mu_normal, energy_unit=bdg.energy_unit)
            fs_morph = fermi_surface(ns_morph, nk_fs=nk_fs_m)
            d_fs_m = _bilinear(bdg.delta_k, fs_morph.k)
            g_fs_m = np.einsum(
                "ia,iab,ib->i",
                np.conj(fs_morph.evec),
                d_fs_m,
                np.conj(fs_morph.evec[fs_morph.partner]),
            )
            dist_cut = 2.5 / float(nk_fs_m)
            for nu in np.unique(fs_morph.band):
                idx_nu = np.flatnonzero(fs_morph.band == nu)
                if idx_nu.size < 2:
                    continue
                k_nu = fs_morph.k[idx_nu]  # (P, 2)
                evec_nu = fs_morph.evec[idx_nu]  # (P, M)
                evec_mk_nu = fs_morph.evec[fs_morph.partner[idx_nu]]  # (P, M)
                g_nu = g_fs_m[idx_nu]
                p_cnt = int(idx_nu.size)
                dk = ((k_nu[:, None, :] - k_nu[None, :, :] + 0.5) % 1.0) - 0.5
                dists = np.hypot(dk[..., 0], dk[..., 1])
                visited = np.zeros(p_cnt, dtype=bool)
                for start_i in range(p_cnt):
                    if visited[start_i]:
                        continue
                    # BFS to gather connected component and parallel-transport gauge phase
                    comp_nodes: List[int] = [start_i]
                    visited[start_i] = True
                    acc_phase: Dict[int, complex] = {start_i: 1.0 + 0.0j}
                    g_trans: Dict[int, complex] = {start_i: complex(g_nu[start_i])}
                    queue: List[int] = [start_i]
                    q_head = 0
                    while q_head < len(queue):
                        u = queue[q_head]
                        q_head += 1
                        nbrs = np.flatnonzero((dists[u] <= dist_cut) & (~visited))
                        for v_idx in nbrs:
                            v = int(v_idx)
                            ov_k = complex(np.vdot(evec_nu[u], evec_nu[v]))
                            ov_mk = complex(np.vdot(evec_mk_nu[u], evec_mk_nu[v]))
                            if abs(ov_k) < 0.5 or abs(ov_mk) < 0.5:
                                continue
                            # Gauge-invariant transport: g_v_in_u = g_v * (ov_k/|ov_k|) * (ov_mk/|ov_mk|)
                            step_phase = (ov_k / abs(ov_k)) * (ov_mk / abs(ov_mk))
                            v_phase = acc_phase[u] * step_phase
                            visited[v] = True
                            comp_nodes.append(v)
                            queue.append(v)
                            acc_phase[v] = v_phase
                            g_trans[v] = complex(g_nu[v]) * v_phase
                    if len(comp_nodes) < 2:
                        continue
                    vals_c = np.array([g_trans[u] for u in comp_nodes], dtype=np.complex128)
                    piv = vals_c[int(np.argmax(np.abs(vals_c)))]
                    if abs(piv) <= 1.0e-12:
                        continue
                    g_rot = vals_c * (abs(piv) / piv)
                    max_re = float(np.max(np.real(g_rot)))
                    min_re = float(np.min(np.real(g_rot)))
                    max_im = float(np.max(np.abs(np.imag(g_rot))))
                    if max_im <= 0.12 * max(max_re, 1.0e-12) and min_re < -0.05 * max_re:
                        has_fs_sign_change = True
                        break
                if has_fs_sign_change:
                    break
        except FluctuationPairingRefusal:
            has_fs_sign_change = False

    if not bdg.superconducting or bdg.max_gap <= 1.0e-7:
        morph = "normal_ungapped"
    elif bdg.fs_rms_gap <= 1.0e-12:
        min_qp = float(np.min(np.abs(bdg.evals)))
        morph = "full_gap_u_shaped" if min_qp >= 0.15 * bdg.max_gap else "nodal_v_shaped"
    elif has_fs_sign_change:
        morph = "nodal_v_shaped"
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
        warnings=spec_warnings,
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
    _allow_unconverged: bool = False,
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

    if not bdg.converged and not _allow_unconverged:
        n1, n2 = bdg.nk
        p = pb.size
        nan_arr = np.full((n1, n2, p, p), complex(float("nan"), float("nan")), dtype=np.complex128)
        out_unconv: Dict[str, Any] = {
            "eta": eta_use,
            "kernel_type": ktype,
            "pairs": pb,
            "alpha_spin": float("nan"),
            "warnings": [
                f"Input BdG state did not converge (converged=False, residual={bdg.residual:.2e}); "
                "Nambu spin response is undefined (NaN)."
            ],
        }
        if compute_x0 or kernel is not None:
            out_unconv["x0"] = nan_arr.copy()
            out_unconv["chi_spin"] = nan_arr.copy()
        if compute_y0:
            out_unconv["y0"] = nan_arr.copy()
            out_unconv["y_spin"] = nan_arr.copy()
            if also_compute_wide_eta:
                out_unconv["y0_wide"] = nan_arr.copy()
                out_unconv["y_spin_wide"] = nan_arr.copy()
        return out_unconv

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
    warnings: List[str] = field(default_factory=list)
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
            "warnings": list(self.warnings),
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

    q_grid = _q_grid(n1, n2)
    n_w = int(w_arr.size)
    m_orb = int(ns.num_orb)
    if not bdg.converged:
        nan_p = np.full((n_w, n1, n2, p, p), complex(float("nan"), float("nan")), dtype=np.complex128)
        nan_m = np.full((n_w, n1, n2, m_orb, m_orb), complex(float("nan"), float("nan")), dtype=np.complex128)
        return DynamicNambuSpinSusceptibilityResult(
            omegas=w_arr,
            eta=eta_use,
            nk=(n1, n2),
            q_frac=q_grid,
            pairs=pb,
            x0=nan_p.copy(),
            chi_spin=nan_p.copy(),
            chi_spin_density=nan_m.copy(),
            imag_chi0_density=nan_m.copy(),
            imag_chi_spin_density=nan_m.copy(),
            max_static_alpha_spin=float("nan"),
            min_imag_eigenvalue_raw_x0=float("nan"),
            min_imag_eigenvalue_raw_chis=float("nan"),
            n_q_total=nq,
            n_q_computed=0,
            energy_unit=str(bdg.energy_unit),
            is_imaginary_frequency=bool(imaginary_frequency),
            warnings=[
                f"Input BdG state did not converge (converged=False, residual={bdg.residual:.2e}); "
                "dynamic spin susceptibility is undefined (NaN)."
            ],
            tc_claim_refused=True,
        )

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

    x0_all = np.full((n_w, nq, p, p), complex(float("nan"), float("nan")), dtype=np.complex128)
    him_all = np.full((n_w, nq, p, p), complex(float("nan"), float("nan")), dtype=np.complex128)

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
        min_im_x0 = float("nan")

    if kernel is not None:
        u_s, _u_c = kernel.matrices_at(q_grid)
        eye_p = np.eye(p, dtype=np.complex128)
        chi_s_grid = np.full_like(x0_grid, complex(float("nan"), float("nan")))
        him_chis_grid = np.full_like(x0_grid, complex(float("nan"), float("nan")))
        if q_indices is not None:
            q_sel_rc = [(int(q1) % n1, int(q2) % n2) for q1, q2 in q_indices]
            for iw in range(n_w):
                for q1_i, q2_i in q_sel_rc:
                    x0_q = x0_grid[iw, q1_i, q2_i]
                    cs_q = np.linalg.solve(eye_p - x0_q @ u_s[q1_i, q2_i], x0_q)
                    chi_s_grid[iw, q1_i, q2_i] = cs_q
                    him_chis_grid[iw, q1_i, q2_i] = _herm_sym_last2((cs_q - np.conj(cs_q.T)) / (2.0j))
        else:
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
        min_im_chis = float("nan")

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


def _resolve_energy_unit_eV(
    energy_unit: str | None,
    energy_unit_eV: float | None,
    *,
    allow_override: bool = False,
) -> float:
    unit_from_str: float | None = None
    if energy_unit is not None:
        u_str = str(energy_unit).strip()
        if u_str in ("", "t", "dimensionless"):
            unit_from_str = 1.0 if energy_unit_eV is None else None
        else:
            unit_from_str = float(energy_to_mev(1.0, u_str)) * 1.0e-3
    if energy_unit_eV is not None:
        unit_ev = float(energy_unit_eV)
        if not math.isfinite(unit_ev) or unit_ev <= 0.0:
            raise ValueError(f"energy_unit_eV must be finite and positive (got {energy_unit_eV!r}).")
        if unit_from_str is not None and not allow_override:
            if abs(unit_from_str - unit_ev) > 1.0e-4 * max(unit_from_str, unit_ev):
                raise ValueError(
                    f"Contradictory energy_unit={energy_unit!r} ({unit_from_str:.6g} eV) and "
                    f"energy_unit_eV={unit_ev:.6g} eV."
                )
        return unit_ev
    if unit_from_str is not None:
        return unit_from_str
    return 1.0e-3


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

    Note: `kernel_type="gaussian"` is strongly recommended in gapped superconducting states;
    `kernel_type="lorentzian"` has algebraic tails that fill the superconducting gap and produce
    spurious sub-gap `1 / (T_1 T)` weight.
    """
    unit = _resolve_energy_unit_eV(
        bdg.energy_unit,
        energy_unit_eV,
        allow_override=not getattr(bdg, "_energy_unit_explicit", True),
    )
    g = float(g_factor)
    n1, n2 = bdg.nk
    nq = n1 * n2
    m = int(bdg.h_k.shape[-1])
    b_dir = np.asarray(field_direction, dtype=np.float64).reshape(3)
    b_dir = b_dir / max(float(np.linalg.norm(b_dir)), 1.0e-300)
    temperature_K = float(bdg.kT) * unit / _K_B_EV_PER_K

    if not bdg.converged:
        eta_u = default_superconducting_nmr_broadening(bdg) if eta is None else float(eta)
        ktype_u = str(kernel_type).strip().lower()
        unconv_warn = (
            f"Input BdG state did not converge (converged=False, residual={bdg.residual:.2e}); "
            "superconducting NMR observables are undefined (NaN)."
        )
        nan_nuclei: List[Dict[str, Any]] = []
        for site in nuclei:
            s0 = korringa_constant_s_K(site.gamma_MHz_per_T, g)
            nan_entry: Dict[str, Any] = {
                "label": site.label,
                "gamma_MHz_per_T": float(site.gamma_MHz_per_T),
                "K_spin": float("nan"),
                "K_spin_noninteracting": float("nan"),
                "K_total": float("nan"),
                "K_spin_tensor": [[float("nan")] * 3 for _ in range(3)],
                "inv_T1T_s_inv_K_inv": float("nan"),
                "inv_T1T_noninteracting_s_inv_K_inv": float("nan"),
                "inv_T1_s_inv": float("nan"),
                "inv_T1_noninteracting_s_inv": float("nan"),
                "korringa_constant_s_K": s0,
            }
            if compare_normal_state:
                nan_entry["inv_T1T_normal_same_T_s_inv_K_inv"] = float("nan")
                nan_entry["inv_T1_normal_same_T_s_inv"] = float("nan")
                nan_entry["inv_T1_ratio_vs_normal_same_T"] = float("nan")
                nan_entry["yosida_knight_ratio"] = float("nan")
                nan_entry["coherence_enhancement_bare"] = float("nan")
                nan_entry["yosida_knight_ratio_bare"] = float("nan")
            nan_nuclei.append(nan_entry)
        return {
            "temperature_K": temperature_K,
            "kT": float(bdg.kT),
            "superconducting": bdg.superconducting,
            "max_gap": float(bdg.max_gap),
            "energy_unit_eV": unit,
            "g_factor": g,
            "field_direction": b_dir.tolist(),
            "eta": eta_u,
            "kernel_type": ktype_u,
            "alpha_spin": float("nan"),
            "nuclei": nan_nuclei,
            "warnings": [unconv_warn],
            "tc_claim_refused": True,
        }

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
    if str(sc_resp["kernel_type"]) == "lorentzian" and bdg.superconducting and float(bdg.max_gap) > 1.0e-12:
        warnings.append(
            "kernel_type='lorentzian' has algebraic tails that fill the superconducting gap and produce spurious sub-gap "
            "1/(T_1 T) weight; use kernel_type='gaussian' for gapped superconducting states."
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
    energy_unit: str | None = None,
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

    Note: `kernel_type_nmr="gaussian"` is strongly recommended for gapped superconducting states;
    `kernel_type_nmr="lorentzian"` has algebraic tails that fill the gap.
    """
    kts = sorted([float(x) for x in kT_values], reverse=True)
    if not kts:
        raise ValueError("kT_values must be non-empty.")
    e_unit = "meV" if energy_unit is None else str(energy_unit)
    unit_ev = _resolve_energy_unit_eV(
        energy_unit if energy_unit is not None else ("meV" if energy_unit_eV is None else None),
        energy_unit_eV,
    )

    scan_warnings: List[str] = []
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
            energy_unit=e_unit,
            seed=seed,
            use_cpp=use_cpp,
        )
        if abs(v_scale - 1.0) > 1.0e-12:
            scan_warnings.append(
                f"vertex_scale={v_scale:.6g} was supplied together with calibrate_to_kT_inst={float(calibrate_to_kT_inst):.6g}; "
                "applying vertex_scale as a multiplier on the calibrated coupling."
            )
        v_scale = v_scale * float(cal["vertex_scale"])

    prev_bdg: NambuBdGResult | None = None
    eta_fixed = eta_nmr
    points: List[Dict[str, Any]] = []
    for kt in kts:
        try:
            bdg = run_nambu_bdg(
                wtb,
                kernel,
                kT=kt,
                nk=nk,
                density=density,
                mu=mu,
                channel=channel,
                pairing_source=pairing_source,
                initial_delta=(prev_bdg if (prev_bdg is not None and prev_bdg.superconducting is True and prev_bdg.converged) else None),
                vertex_scale=v_scale,
                pair_cutoff_energy=pair_cutoff_energy,
                energy_unit=energy_unit,
                seed=seed,
                use_cpp=use_cpp,
            )
        except FluctuationPairingRefusal as exc:
            msg = f"Refused at kT={kt:.6g}: {exc}"
            scan_warnings.append(msg)
            points.append(
                {
                    "kT": kt,
                    "temperature_K": kt * unit_ev / _K_B_EV_PER_K,
                    "superconducting": None,
                    "converged": False,
                    "refused": True,
                    "refusal_reason": str(exc),
                    "max_gap": float("nan"),
                    "fs_rms_gap": float("nan"),
                    "condensation_energy": float("nan"),
                    "linearized_eigenvalue": None,
                    "irrep": None,
                    "is_s_plus_minus": False,
                    "warnings": [msg],
                }
            )
            continue

        if eta_fixed is None:
            eta_fixed = default_superconducting_nmr_broadening(bdg)
        if bdg.superconducting is True and bdg.converged:
            prev_bdg = bdg
        pt_warnings: List[str] = list(bdg.warnings)
        pt: Dict[str, Any] = {
            "kT": kt,
            "temperature_K": kt * unit_ev / _K_B_EV_PER_K,
            "superconducting": (None if bdg.superconducting is None else bool(bdg.superconducting)),
            "converged": bool(bdg.converged),
            "max_gap": float(bdg.max_gap),
            "fs_rms_gap": float(bdg.fs_rms_gap),
            "condensation_energy": float(bdg.condensation_energy),
            "linearized_eigenvalue": bdg.linearized_eigenvalue,
            "irrep": (bdg.symmetry_classification.get("irrep") if bdg.symmetry_classification else None),
            "mixed_irreps": (bdg.symmetry_classification.get("mixed_irreps") if bdg.symmetry_classification else None),
            "time_reversal_broken": (
                bool(bdg.symmetry_classification.get("time_reversal_broken", False))
                if bdg.symmetry_classification
                else False
            ),
            "is_s_plus_minus": (bool(bdg.symmetry_classification.get("is_s_plus_minus")) if bdg.symmetry_classification else False),
        }
        if nuclei:
            try:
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
                for w_msg in nmr.get("warnings", []):
                    if w_msg not in pt_warnings:
                        pt_warnings.append(w_msg)
            except FluctuationPairingRefusal as exc:
                msg = f"NMR refused at kT={kt:.6g}: {exc}"
                pt_warnings.append(msg)
                pt["nmr_refusal_reason"] = str(exc)
        pt["warnings"] = pt_warnings
        for w_msg in pt_warnings:
            if w_msg not in scan_warnings:
                scan_warnings.append(w_msg)
        points.append(pt)

    # Sort ascending in kT for convenient plotting/indexing
    points.sort(key=lambda p: p["kT"])
    sc_pts = [p for p in points if p["superconducting"] is True]
    peak_ratios: Dict[str, float] = {}
    all_peak_ratios: List[float] = []
    if nuclei and sc_pts:
        label_counts: Dict[str, int] = {}
        for site in nuclei:
            label_counts[site.label] = label_counts.get(site.label, 0) + 1
        for idx_n, site in enumerate(nuclei):
            ratios = [
                float(p["nmr"][idx_n]["inv_T1_ratio_vs_normal_same_T"])
                for p in sc_pts
                if "nmr" in p and math.isfinite(float(p["nmr"][idx_n]["inv_T1_ratio_vs_normal_same_T"]))
            ]
            r_max = max(ratios) if ratios else float("nan")
            key = f"{site.label}#{idx_n}" if label_counts[site.label] > 1 else site.label
            peak_ratios[key] = r_max
            if math.isfinite(r_max):
                all_peak_ratios.append(r_max)

    max_hs = max(all_peak_ratios) if all_peak_ratios else float("nan")
    has_hs: bool | None = bool(math.isfinite(max_hs) and max_hs > 1.15)
    if nuclei and sc_pts and not has_hs and eta_fixed is not None:
        max_sc_gap = max(
            (float(p["max_gap"]) for p in sc_pts if math.isfinite(float(p["max_gap"]))),
            default=0.0,
        )
        if max_sc_gap > 0.0 and float(eta_fixed) > 0.20 * max_sc_gap:
            has_hs = None
            scan_warnings.append(
                f"NMR broadening eta_nmr={float(eta_fixed):.4g} exceeds 0.20 * max_gap={0.20 * max_sc_gap:.4g} "
                "and may obscure the Hebel-Slichter coherence peak; has_hebel_slichter_peak is undetermined (None)."
            )

    return {
        "vertex_scale": v_scale,
        "eta_nmr": eta_fixed,
        "points": points,
        "hebel_slichter_peak_ratio_by_nucleus": peak_ratios,
        "hebel_slichter_peak_ratio": max_hs,
        "has_hebel_slichter_peak": has_hs,
        "warnings": scan_warnings,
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
    superconducting: bool | None
    phase_stiffness_tensor: np.ndarray  # (2, 2) J_s^{ab}: d^2 (Omega/N_k) / (dq_a dq_b), BKT: kT = (pi/2) J_s
    superfluid_weight_ds_tensor: np.ndarray  # (2, 2) D_s^{ab} = 4 J_s^{ab} (parabolic limit n / m^*)
    diamagnetic_tensor: np.ndarray  # (2, 2)
    paramagnetic_tensor: np.ndarray  # (2, 2)
    phase_stiffness_isotropic: float  # sqrt(det(J_s)) when positive-definite, else 0.0
    bkt_upper_bound_kT: float  # (pi / 2) * J_s^{iso}
    energy_unit: str = "meV"
    phase_stiffness_tensor_raw_mesh: np.ndarray | None = None
    phase_stiffness_isotropic_raw_mesh: float | None = None
    warnings: List[str] = field(default_factory=list)
    tc_claim_refused: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kT": float(self.kT),
            "nk": list(self.nk),
            "superconducting": (None if self.superconducting is None else bool(self.superconducting)),
            "phase_stiffness_tensor": self.phase_stiffness_tensor.tolist(),
            "superfluid_weight_ds_tensor": self.superfluid_weight_ds_tensor.tolist(),
            "diamagnetic_tensor": self.diamagnetic_tensor.tolist(),
            "paramagnetic_tensor": self.paramagnetic_tensor.tolist(),
            "phase_stiffness_isotropic": float(self.phase_stiffness_isotropic),
            "bkt_upper_bound_kT": float(self.bkt_upper_bound_kT),
            "energy_unit": str(self.energy_unit),
            "phase_stiffness_tensor_raw_mesh": (
                None if self.phase_stiffness_tensor_raw_mesh is None else self.phase_stiffness_tensor_raw_mesh.tolist()
            ),
            "phase_stiffness_isotropic_raw_mesh": (
                None if self.phase_stiffness_isotropic_raw_mesh is None else float(self.phase_stiffness_isotropic_raw_mesh)
            ),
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
    warnings: List[str] = field(default_factory=list)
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
            "warnings": list(self.warnings),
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


def _extract_active_bond_components_r(
    delta_k: np.ndarray,
    channel: str,
    tol_rel: float = 1.0e-7,
) -> Tuple[bool, List[Tuple[int, int, int, int, complex]]]:
    """
    Decomposes `delta_k` into independent Pauli-symmetric real-space pairing bond amplitudes.
    Returns `(has_intersite, bonds)` where each bond is `(r1_signed, r2_signed, a, b, val)`.
    """
    n1, n2, m, _ = delta_k.shape
    delta_r = np.fft.ifft2(delta_k, axes=(0, 1))
    max_r = float(np.max(np.abs(delta_r)))
    if max_r <= 1.0e-15:
        return False, []
    thresh = tol_rel * max_r
    seen: set[Tuple[int, int, int, int]] = set()
    bonds: List[Tuple[int, int, int, int, complex]] = []
    has_intersite = False
    for r1 in range(n1):
        mr1 = (-r1) % n1
        r1_s = r1 if r1 <= n1 // 2 else r1 - n1
        for r2 in range(n2):
            mr2 = (-r2) % n2
            r2_s = r2 if r2 <= n2 // 2 else r2 - n2
            for a in range(m):
                for b in range(m):
                    val = complex(delta_r[r1, r2, a, b])
                    if abs(val) <= thresh:
                        continue
                    key = (r1, r2, a, b)
                    partner = (mr1, mr2, b, a)
                    if key in seen or partner in seen:
                        continue
                    seen.add(key)
                    seen.add(partner)
                    if not (r1 == 0 and r2 == 0 and a == b):
                        has_intersite = True
                    bonds.append((r1_s, r2_s, a, b, val))
    return has_intersite, bonds


def _build_bond_deltas_on_mesh(
    bonds: Sequence[Tuple[int, int, int, int, complex]],
    nk: Tuple[int, int],
    m: int,
    channel: str,
) -> List[np.ndarray]:
    n1, n2 = int(nk[0]), int(nk[1])
    sgn = 1.0 if channel == "singlet" else -1.0
    out: List[np.ndarray] = []
    for r1_s, r2_s, a, b, val in bonds:
        e_r = np.zeros((n1, n2, m, m), dtype=np.complex128)
        r1 = r1_s % n1
        r2 = r2_s % n2
        mr1 = (-r1) % n1
        mr2 = (-r2) % n2
        e_r[r1, r2, a, b] = val
        if (r1, r2, a, b) != (mr1, mr2, b, a):
            e_r[mr1, mr2, b, a] = sgn * val
        out.append(np.fft.fft2(e_r, axes=(0, 1)))
    return out


def _stiffness_isotropic_from_tensor(js: np.ndarray) -> Tuple[float, float, np.ndarray]:
    js_sym = 0.5 * (js + js.T)
    eigs = np.linalg.eigvalsh(js_sym)
    min_eig = float(eigs[0])
    if min_eig <= 0.0:
        return 0.0, min_eig, eigs
    return math.sqrt(max(0.0, float(eigs[0] * eigs[1]))), min_eig, eigs


def _compute_stiffness_core(
    h_k: np.ndarray,
    v_list: Tuple[np.ndarray, np.ndarray],
    t_mat: Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    u_mat: np.ndarray,
    v_mat: np.ndarray,
    ev: np.ndarray,
    kt: float,
    *,
    bond_deltas_k: Sequence[np.ndarray] | None = None,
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

    def _lift_pairing(d_op: np.ndarray) -> np.ndarray:
        out = np.zeros((n1, n2, 2 * m, 2 * m), dtype=np.complex128)
        out[..., :m, m:] = d_op
        out[..., m:, :m] = np.conj(np.swapaxes(d_op, -1, -2))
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

    # Relax internal pairing phases (Schur complement):
    # - For self-consistent multi-site inter-site pairing (`bond_deltas_k` provided), relax each
    #   independent bond pairing phase theta_p via D_p -> exp(i theta_p) D_p.
    # - For multi-orbital on-site pairing, relax internal orbital U(1) gauge phases (minimal quantum metric).
    if bond_deltas_k is not None and len(bond_deltas_k) > 1:
        nb_modes = len(bond_deltas_k)
        j_bond_eig: List[np.ndarray] = [w_dag @ _lift_pairing(1.0j * d_p) @ w_bdg for d_p in bond_deltas_k]
        c_mat = np.zeros((2, nb_modes), dtype=np.float64)
        for a in range(2):
            for p_idx in range(nb_modes):
                c_mat[a, p_idx] = -float(
                    np.sum(lind * np.real(j_eig[a] * np.swapaxes(j_bond_eig[p_idx], -1, -2)))
                ) / nq
        if float(np.max(np.abs(c_mat))) > 1.0e-12:
            k_mat = np.zeros((nb_modes, nb_modes), dtype=np.float64)
            for p_idx in range(nb_modes):
                d_pp = _exp_diag(_lift_pairing(-bond_deltas_k[p_idx]))
                for q_idx in range(p_idx, nb_modes):
                    p_pq = -float(
                        np.sum(lind * np.real(j_bond_eig[p_idx] * np.swapaxes(j_bond_eig[q_idx], -1, -2)))
                    ) / nq
                    k_mat[p_idx, q_idx] = k_mat[q_idx, p_idx] = (d_pp + p_pq) if p_idx == q_idx else p_pq
            evals_k, evecs_k = np.linalg.eigh(k_mat)
            k_scale = max(float(np.max(np.abs(evals_k))), 1.0e-12)
            inv_k = np.where(evals_k > 1.0e-6 * k_scale, 1.0 / np.where(evals_k > 1.0e-6 * k_scale, evals_k, 1.0), 0.0)
            k_pinv = (evecs_k * inv_k[None, :]) @ evecs_k.T
            relax = c_mat @ k_pinv @ c_mat.T
            js = js - relax
            para = para - relax
    elif m > 1:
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
    Computes the multi-orbital Peierls 2D superfluid phase stiffness tensor `J_s^{ab}(T)`
    (including conventional intraband, interband/quantum-geometric, and internal orbital- or
    per-bond phase relaxation contributions) via second-order Daleckii-Krein perturbation theory:

        J_s^{ab}(T) = (1 / N_k) sum_k [ sum_n f(E_n) <n| M_{ab}(k) |n>
                        - sum_{n,m} L(E_n, E_m; kT) Re(<n| J_a(k) |m> <m| J_b(k) |n>) ] - (C K^+ C^T)_{ab},

    where `J_a = (1/2) diag(v_a(k), -v_a(-k)^T)` and `M_{ab} = (1/4) diag(t_{ab}(k), -t_{ab}(-k)^T)`.
    For converged superconducting states, the gap is Fourier-interpolated onto progressively denser
    k-meshes until `J_s^{iso}` converges (with the raw-mesh tensor preserved in
    `phase_stiffness_tensor_raw_mesh`). The isotropic stiffness is `J_s^{iso} = sqrt(det J_s)` when
    `J_s` is positive-definite (and `0` with a warning otherwise), and the Nelson-Kosterlitz BKT
    condition is `k_B T_BKT = (pi / 2) J_s^{iso}(T_BKT)`.
    """
    n1, n2 = bdg.nk
    kt = float(bdg.kT)
    m = int(bdg.h_k.shape[-1])
    warnings: List[str] = []

    if not bdg.converged:
        nan2 = np.full((2, 2), float("nan"), dtype=np.float64)
        warnings.append(
            f"Input BdG state did not converge (converged=False, residual={bdg.residual:.2e}); "
            "superfluid stiffness is undefined (NaN)."
        )
        return SuperfluidStiffnessResult(
            kT=kt,
            nk=bdg.nk,
            superconducting=bdg.superconducting,
            phase_stiffness_tensor=nan2.copy(),
            superfluid_weight_ds_tensor=nan2.copy(),
            diamagnetic_tensor=nan2.copy(),
            paramagnetic_tensor=nan2.copy(),
            phase_stiffness_isotropic=float("nan"),
            bkt_upper_bound_kT=float("nan"),
            energy_unit=str(bdg.energy_unit),
            phase_stiffness_tensor_raw_mesh=nan2.copy(),
            phase_stiffness_isotropic_raw_mesh=float("nan"),
            warnings=warnings,
            tc_claim_refused=True,
        )

    if not bdg.superconducting or not math.isfinite(float(bdg.max_gap)) or float(bdg.max_gap) <= 1.0e-12:
        z2 = np.zeros((2, 2), dtype=np.float64)
        return SuperfluidStiffnessResult(
            kT=kt,
            nk=bdg.nk,
            superconducting=False,
            phase_stiffness_tensor=z2.copy(),
            superfluid_weight_ds_tensor=z2.copy(),
            diamagnetic_tensor=z2.copy(),
            paramagnetic_tensor=z2.copy(),
            phase_stiffness_isotropic=0.0,
            bkt_upper_bound_kT=0.0,
            energy_unit=str(bdg.energy_unit),
            phase_stiffness_tensor_raw_mesh=z2.copy(),
            phase_stiffness_isotropic_raw_mesh=0.0,
            warnings=warnings,
            tc_claim_refused=True,
        )

    has_intersite, active_bonds = _extract_active_bond_components_r(bdg.delta_k, bdg.channel)
    use_bond_relax = (
        m > 1
        and has_intersite
        and 1 < len(active_bonds) <= 32
    )
    if m > 1 and has_intersite and not use_bond_relax:
        warnings.append(
            f"Multi-orbital inter-site pairing has {len(active_bonds)} active bond components; "
            "per-bond phase relaxation was approximated by orbital-only gauge relaxation."
        )

    vx, vy, txx, tyy, txy = _bloch_derivatives_2d(bdg.wtb, bdg.nk)
    v_list = (vx, vy)
    t_mat = ((txx, txy), (txy, tyy))
    ev = np.asarray(bdg.evals, dtype=np.float64)
    bond_deltas_raw = _build_bond_deltas_on_mesh(active_bonds, bdg.nk, m, bdg.channel) if use_bond_relax else None

    js_raw, dia_raw, para_raw = _compute_stiffness_core(
        bdg.h_k, v_list, t_mat, bdg.u_mat, bdg.v_mat, ev, kt, bond_deltas_k=bond_deltas_raw
    )
    js_iso_raw, min_eig_raw, _eigs_raw = _stiffness_isotropic_from_tensor(js_raw)

    # Characteristic Bloch velocity scale for k-mesh resolution diagnostic: dk_energy = v_scale * 2*pi / nk
    v_scale_bloch = float(
        np.sqrt(np.mean(np.sum(np.abs(vx) ** 2 + np.abs(vy) ** 2, axis=(-2, -1)) / float(max(m, 1))))
    )
    fs_rms_clean = float(bdg.fs_rms_gap) if math.isfinite(float(bdg.fs_rms_gap)) else 0.0
    gap_e_scale = max(fs_rms_clean, 0.5 * float(bdg.max_gap), kt, 1.0e-30)

    # Refine k-mesh via Fourier interpolation of the converged gap until stiffness converges
    js, dia, para = js_raw, dia_raw, para_raw
    js_iso, min_eig, eigs_js = js_iso_raw, min_eig_raw, _eigs_raw
    used_nk = bdg.nk
    mesh_converged = False
    last_rel_diff = float("inf")
    refined_once = False

    from .fluctuation_pairing import _TightBindingData

    tb_ref = _TightBindingData.from_wannier(bdg.wtb, shift_fermi=True)
    max_kpts = 100000 if m == 1 else (16384 if m == 2 else 4096)
    cur_nk = (n1, n2)
    prev_js = js_raw
    prev_iso = js_iso_raw
    prev_min_eig = min_eig_raw
    consec_ok = 0

    for _step in range(4):
        next_nk = (cur_nk[0] * 2, cur_nk[1] * 2)
        if next_nk[0] * next_nk[1] > max_kpts:
            break
        refined_once = True
        kf_d = _mesh_k(next_nk[0], next_nk[1])
        hk_d = tb_ref.bloch(kf_d).reshape(next_nk[0], next_nk[1], m, m)
        d_d = pauli_project_orbital_gap(_resize_delta_fourier(bdg.delta_k, next_nk), channel=bdg.channel)
        ev_d = _evaluate_nambu_bdg_mesh(hk_d, d_d, float(bdg.mu), kt, use_cpp=True)
        vx_d, vy_d, txx_d, tyy_d, txy_d = _bloch_derivatives_2d(bdg.wtb, next_nk)
        bd_d = _build_bond_deltas_on_mesh(active_bonds, next_nk, m, bdg.channel) if use_bond_relax else None
        js_d, dia_d, para_d = _compute_stiffness_core(
            hk_d,
            (vx_d, vy_d),
            ((txx_d, txy_d), (txy_d, tyy_d)),
            np.asarray(ev_d["u_mat"], dtype=np.complex128),
            np.asarray(ev_d["v_mat"], dtype=np.complex128),
            np.asarray(ev_d["evals"], dtype=np.float64),
            kt,
            bond_deltas_k=bd_d,
        )
        iso_d, meig_d, eigs_d = _stiffness_isotropic_from_tensor(js_d)
        rel_diff = abs(iso_d - prev_iso) / max(abs(iso_d), abs(prev_iso), 1.0e-12)
        tensor_rel = float(np.max(np.abs(js_d - prev_js))) / max(
            float(np.max(np.abs(js_d))), float(np.max(np.abs(prev_js))), 1.0e-12
        )
        step_rel = max(rel_diff, tensor_rel)
        js, dia, para = js_d, dia_d, para_d
        js_iso, min_eig, eigs_js = iso_d, meig_d, eigs_d
        used_nk = next_nk
        last_rel_diff = step_rel
        dk_e = v_scale_bloch * (2.0 * math.pi / float(min(next_nk)))
        if meig_d > 0.0 and prev_min_eig > 0.0 and step_rel < 0.01:
            if dk_e <= 2.5 * gap_e_scale:
                mesh_converged = True
                break
            consec_ok += 1
            if consec_ok >= 2:
                mesh_converged = True
                break
        else:
            consec_ok = 0
        cur_nk = next_nk
        prev_js = js_d
        prev_iso = iso_d
        prev_min_eig = meig_d

    if not refined_once and min(n1, n2) >= 8:
        # Doubling exceeded max_kpts: estimate mesh sensitivity by comparing against the half-mesh
        half_nk = (max(4, n1 // 2), max(4, n2 // 2))
        kf_h = _mesh_k(half_nk[0], half_nk[1])
        hk_h = tb_ref.bloch(kf_h).reshape(half_nk[0], half_nk[1], m, m)
        d_h = pauli_project_orbital_gap(_resize_delta_fourier(bdg.delta_k, half_nk), channel=bdg.channel)
        ev_h = _evaluate_nambu_bdg_mesh(hk_h, d_h, float(bdg.mu), kt, use_cpp=True)
        vx_h, vy_h, txx_h, tyy_h, txy_h = _bloch_derivatives_2d(bdg.wtb, half_nk)
        bd_h = _build_bond_deltas_on_mesh(active_bonds, half_nk, m, bdg.channel) if use_bond_relax else None
        js_h, _dia_h, _para_h = _compute_stiffness_core(
            hk_h,
            (vx_h, vy_h),
            ((txx_h, txy_h), (txy_h, tyy_h)),
            np.asarray(ev_h["u_mat"], dtype=np.complex128),
            np.asarray(ev_h["v_mat"], dtype=np.complex128),
            np.asarray(ev_h["evals"], dtype=np.float64),
            kt,
            bond_deltas_k=bd_h,
        )
        iso_h, meig_h, _eigs_h = _stiffness_isotropic_from_tensor(js_h)
        rel_diff_h = abs(js_iso - iso_h) / max(abs(js_iso), abs(iso_h), 1.0e-12)
        tensor_rel_h = float(np.max(np.abs(js - js_h))) / max(
            float(np.max(np.abs(js))), float(np.max(np.abs(js_h))), 1.0e-12
        )
        last_rel_diff = max(rel_diff_h, tensor_rel_h)
        dk_e_raw = v_scale_bloch * (2.0 * math.pi / float(min(used_nk)))
        if min_eig > 0.0 and meig_h > 0.0 and last_rel_diff < 0.01 and dk_e_raw <= 2.5 * gap_e_scale:
            mesh_converged = True

    dk_e_final = v_scale_bloch * (2.0 * math.pi / float(min(used_nk)))
    if min_eig <= 0.0:
        js_iso = 0.0
        warnings.append(
            f"Superconducting state has non-positive stiffness eigenvalue (min_eig={min_eig:.4g}, "
            f"eigvals={eigs_js.tolist()}) on refined nk={used_nk} (raw nk={bdg.nk}); "
            "phase_stiffness_isotropic set to 0 and k-mesh may be under-resolved relative to Delta / v_F."
        )
    elif not mesh_converged and not math.isfinite(last_rel_diff):
        warnings.append(
            f"Superfluid stiffness k-mesh refinement was skipped on nk={used_nk} (exceeded point limit); "
            "mesh convergence was not verified."
        )
    elif not mesh_converged and (last_rel_diff > 0.02 or (not refined_once and dk_e_final > 2.5 * gap_e_scale)):
        warnings.append(
            f"Superfluid stiffness may still be under-resolved on k-mesh nk={used_nk} (raw nk={bdg.nk}): "
            f"mesh sensitivity rel_diff={last_rel_diff:.1%}; refine nk."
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
        phase_stiffness_tensor_raw_mesh=js_raw,
        phase_stiffness_isotropic_raw_mesh=js_iso_raw,
        warnings=warnings,
        tc_claim_refused=True,
    )


@dataclass
class PearlScreeningResult:
    """2D Pearl screening length `Lambda_Pearl = 2 lambda_L^2 / d` and effective 3D London depth `lambda_L`."""

    kT: float
    nk: Tuple[int, int]
    superconducting: bool | None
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
            "superconducting": (None if self.superconducting is None else bool(self.superconducting)),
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
        if not math.isfinite(js_J):
            return float("nan")
        if js_J <= 1.0e-35:
            return float("inf")
        return (pref_m / js_J) * 1.0e10

    js_iso = float(st.phase_stiffness_isotropic)
    lp_iso_A = _js_to_pearl_A(js_iso)
    lp_x_A = _js_to_pearl_A(float(st.phase_stiffness_tensor[0, 0]))
    lp_y_A = _js_to_pearl_A(float(st.phase_stiffness_tensor[1, 1]))
    if math.isnan(lp_iso_A):
        lam_3d_nm = float("nan")
    elif math.isfinite(lp_iso_A):
        lam_3d_nm = math.sqrt(0.5 * (lp_iso_A * 1.0e-10) * d_m) * 1.0e9
    else:
        lam_3d_nm = float("inf")

    warnings: List[str] = list(st.warnings)
    if st.superconducting is True and math.isfinite(js_iso) and js_iso <= 0.0:
        msg_np = (
            "Superconducting state has non-positive discrete phase stiffness J_s <= 0: "
            "the k-mesh nk may be under-resolved relative to the gap scale Delta / bandwidth."
        )
        if not any("non-positive" in w for w in warnings):
            warnings.append(msg_np)

    return PearlScreeningResult(
        kT=float(st.kT),
        nk=st.nk,
        superconducting=(None if st.superconducting is None else bool(st.superconducting)),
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
    energy_unit: str | None = None,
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
    e_unit = "meV" if energy_unit is None else str(energy_unit)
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
            energy_unit=e_unit,
            use_cpp=use_cpp,
        )
        st_i = compute_superfluid_stiffness(bdg_i)
        return bdg_i, st_i

    warnings: List[str] = []
    for r in ratios:
        kt_i = float(kt_ref * r)
        bdg_i, st_i = _eval_at(kt_i, prev_delta)
        if bdg_i.superconducting is True and bdg_i.converged:
            prev_delta = bdg_i.delta_k
        for w_msg in st_i.warnings:
            if w_msg not in warnings:
                warnings.append(w_msg)
        js_i = float(st_i.phase_stiffness_isotropic)
        g_val = (0.5 * math.pi * js_i - kt_i) if math.isfinite(js_i) else float("nan")
        pts.append(
            {
                "kT": kt_i,
                "T_over_Tinst": kt_i / kt_ref,
                "superconducting": (None if bdg_i.superconducting is None else bool(bdg_i.superconducting)),
                "converged": bool(bdg_i.converged),
                "max_gap": float(bdg_i.max_gap),
                "phase_stiffness_iso": js_i,
                "superfluid_weight_ds_iso": float(4.0 * js_i),
                "nk_line_2_over_pi_kT": float(2.0 * kt_i / math.pi),
                "g_bkt": float(g_val),
            }
        )

    pts.sort(key=lambda p: p["kT"])
    has_any_sc = any(p["superconducting"] is True for p in pts)
    has_any_converged = any(p["converged"] for p in pts)
    has_unconverged = any(not p["converged"] for p in pts)
    kT_bkt = float("nan")

    if not has_any_sc:
        if not has_any_converged or has_unconverged:
            kT_bkt = float("nan")
            warnings.append(
                "No converged superconducting state found in the scanned temperature range "
                "(one or more BdG points did not converge); kT_bkt is undetermined (NaN)."
            )
        else:
            kT_bkt = 0.0
            warnings.append(
                "No superconducting state found in the scanned temperature range; BKT transition temperature is 0."
            )
    else:
        finite_pts = [(idx, p) for idx, p in enumerate(pts) if math.isfinite(p["g_bkt"])]
        bracket: Tuple[int, int] | None = None
        for k_i in range(len(finite_pts) - 1):
            idx0, p0 = finite_pts[k_i]
            idx1, p1 = finite_pts[k_i + 1]
            if p0["g_bkt"] >= 0.0 and p1["g_bkt"] <= 0.0:
                bracket = (idx0, idx1)
                break

        if bracket is not None:
            idx0, idx1 = bracket
            lo_p, hi_p = pts[idx0], pts[idx1]
            if any(not pts[j]["converged"] for j in range(max(0, idx0 - 1), min(len(pts), idx1 + 2))):
                warnings.append(
                    "One or more BdG points adjacent to the Nelson-Kosterlitz crossing did not converge."
                )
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
                for w_msg in st_m.warnings:
                    if w_msg not in warnings:
                        warnings.append(w_msg)
                if bdg_m.superconducting is True and bdg_m.converged:
                    seed_ref = bdg_m.delta_k
                if not bdg_m.converged or not math.isfinite(st_m.phase_stiffness_isotropic):
                    warnings.append(f"Refinement point at kT={mid_t:.4g} did not converge during BKT bisection.")
                    break
                mid_g = 0.5 * math.pi * st_m.phase_stiffness_isotropic - mid_t
                if mid_g >= 0.0:
                    lo_t, lo_g = mid_t, mid_g
                else:
                    hi_t, hi_g = mid_t, mid_g
            if abs(hi_g - lo_g) > 1.0e-14:
                kT_bkt = lo_t + (lo_g / (lo_g - hi_g)) * (hi_t - lo_t)
            else:
                kT_bkt = 0.5 * (lo_t + hi_t)
            if math.isfinite(kT_bkt) and kT_bkt > kt_ref and any("did not converge" in w for w in warnings):
                warnings.append(
                    f"Interpolated BKT crossing ({kT_bkt:.4g}) exceeded kT_inst ({kt_ref:.4g}) due to unconverged BdG points; "
                    "kT_bkt is undetermined (NaN)."
                )
                kT_bkt = float("nan")
        elif finite_pts and finite_pts[0][1]["g_bkt"] < 0.0:
            p_lo = finite_pts[0][1]
            kT_bkt = min(p_lo["kT"], 0.5 * math.pi * p_lo["phase_stiffness_iso"])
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
    lattice_vectors: np.ndarray | Sequence[Sequence[float]] | None = None,
    orbital_positions: np.ndarray | Sequence[Sequence[float]] | None = None,
) -> ElectronicRamanResult:
    """
    Computes multi-channel superconducting electronic Raman spectra `chi''_{gamma gamma}(omega)`
    across effective-mass symmetry vertices (`A1g`, `B1g`, `B2g`, or custom orbital matrices)
    both unscreened and with exact long-wavelength Coulomb / particle-number backflow screening:

        chi_tilde^R_{gg}(w) = chi^R_{gg}(w) - chi^R_{g1}(w) chi^R_{1g}(w) / chi^R_{11}(w).

    Optional `lattice_vectors` (2x2 rows `a1, a2` in Cartesian coordinates) and `orbital_positions`
    (`(M, 2)` fractional coordinates) compute exact Cartesian second-derivative vertices for
    multi-site or low-symmetry lattices.
    """
    n1, n2 = bdg.nk
    nq = float(n1 * n2)
    m = int(bdg.h_k.shape[-1])
    kt = float(bdg.kT)
    ch_list = tuple(str(c) for c in channels)
    raman_warnings: List[str] = []

    ev_flat = np.asarray(bdg.evals, dtype=np.float64).reshape(-1)
    width = max(float(np.max(ev_flat) - np.min(ev_flat)), 1.0e-30)
    max_gap_clean = float(bdg.max_gap) if math.isfinite(float(bdg.max_gap)) else 0.0
    scale_e = max(max_gap_clean, kt)
    if scale_e <= 0.0:
        scale_e = 0.05 * width
    om_hi = (3.2 * scale_e) if omega_max is None else float(omega_max)
    nw = max(21, int(n_omega))
    omegas = np.linspace(0.0, om_hi, nw, dtype=np.float64)
    dw = float(omegas[1] - omegas[0])
    eta_use = max(0.06 * scale_e, 2.0 * dw) if eta is None else float(eta)
    if eta_use <= 0.0:
        raise ValueError("eta must be positive.")

    if not bdg.converged:
        raman_warnings.append(
            f"Input BdG state did not converge (converged=False, residual={bdg.residual:.2e}); "
            "electronic Raman response is undefined (NaN)."
        )
        nan_w = np.full(nw, float("nan"), dtype=np.float64)
        return ElectronicRamanResult(
            omegas=omegas,
            channels=ch_list,
            chi_imag_screened={ch: nan_w.copy() for ch in ch_list},
            chi_imag_unscreened={ch: nan_w.copy() for ch in ch_list},
            peak_omega={ch: float("nan") for ch in ch_list},
            peak_omega_over_2max_gap={ch: float("nan") for ch in ch_list},
            backflow_suppression_ratio={ch: float("nan") for ch in ch_list},
            eta=eta_use,
            warnings=raman_warnings,
            tc_claim_refused=True,
        )

    if lattice_vectors is not None:
        from .fluctuation_pairing import _TightBindingData

        a_lat = np.asarray(lattice_vectors, dtype=np.float64).reshape(2, 2)
        if orbital_positions is not None:
            r_cart = np.asarray(orbital_positions, dtype=np.float64).reshape(m, 2) @ a_lat
        else:
            r_cart = np.zeros((m, 2), dtype=np.float64)
            if m > 1:
                raman_warnings.append(
                    "Multi-orbital Raman calculation called with lattice_vectors but without orbital_positions; "
                    "assuming all orbitals lie at the unit-cell origin."
                )
        tb = _TightBindingData.from_wannier(bdg.wtb, shift_fermi=True)
        kf = _mesh_k(n1, n2)
        r2 = tb.r2.astype(np.float64)
        phases = np.exp(2.0j * math.pi * (kf @ r2.T))  # (nk, nR)
        disp = (r2 @ a_lat)[:, None, None, :] + r_cart[None, None, :, :] - r_cart[None, :, None, :]  # (nR, M, M, 2)
        dx = disp[..., 0]
        dy = disp[..., 1]

        def _build_cart(weight_rab: np.ndarray) -> np.ndarray:
            arr = np.einsum("nr,rab->nab", phases, tb.h_r * weight_rab).reshape(n1, n2, m, m)
            return 0.5 * (arr + np.conj(np.swapaxes(arr, -1, -2)))

        txx = _build_cart(-(dx * dx))
        tyy = _build_cart(-(dy * dy))
        txy = _build_cart(-(dx * dy))
    else:
        _vx, _vy, t11, t22, t12 = _bloch_derivatives_2d(bdg.wtb, bdg.nk)
        if m > 1:
            raman_warnings.append(
                f"Multi-site/multi-orbital system (M={m}) without lattice_vectors and orbital_positions: "
                "Cartesian Raman vertices cannot be uniquely determined from H(k) alone."
            )
        # Transform second derivatives from fractional crystal momentum to Cartesian k
        # using the lattice metric invariant under the detected 2D point group on an equal mesh.
        a_lat = np.eye(2, dtype=np.float64)
        has_rot_346 = False
        try:
            n_pg = min(max(min(n1, n2), 12), 16)
            ns_pg = normal_state(bdg.wtb, nk=(n_pg, n_pg), kT=kt, mu=bdg.mu_normal, energy_unit=bdg.energy_unit)
            ops_pg = detect_point_group(ns_pg, tol=1.0e-2)
            has_rot_346 = any(
                round(float(np.linalg.det(g))) == 1 and round(float(np.trace(g))) in (-1, 0, 1)
                for g in ops_pg
            )
            if ops_pg and has_rot_346:
                g_rec = np.mean([g.T @ g for g in ops_pg], axis=0).astype(np.float64)
                g_real = np.linalg.inv(g_rec)
                g_real = g_real / math.sqrt(max(float(np.linalg.det(g_real)), 1.0e-30))
                a_lat = np.linalg.cholesky(g_real)
        except Exception:
            a_lat = np.eye(2, dtype=np.float64)
            has_rot_346 = False
        if not has_rot_346 and m == 1:
            raman_warnings.append(
                "No 3-, 4-, or 6-fold rotational symmetry detected and lattice_vectors not provided: "
                "2D lattice metric is undetermined and defaults to identity."
            )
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

    for ch in ch_list:
        if ch not in built_in:
            raise ValueError(f"Unknown Raman channel {ch!r}; available: {sorted(built_in)}.")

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
        tol_11 = 1.0e-14 / max(width, 1.0e-30)
        safe_11 = np.where(np.abs(chi_11) > tol_11, chi_11, 1.0)
        backflow = np.where(np.abs(chi_11) > tol_11, (chi_g1 * chi_1g) / safe_11, 0.0)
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
        warnings=raman_warnings,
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
    if not bdg.converged:
        arpes_warnings = list(spec.warnings)
        if not arpes_warnings:
            arpes_warnings.append(
                f"Input superconducting state did not converge (converged=False, residual={bdg.residual:.2e}); "
                "ARPES quasiparticle dispersion is undefined (NaN)."
            )
        return {
            "preset": path_info["preset"],
            "k_path": kp,
            "s_coord": path_info["s_coord"],
            "tick_positions": path_info["tick_positions"],
            "tick_labels": path_info["tick_labels"],
            "omegas": spec.omegas,
            "arpes_a_kw": spec.arpes_a_kw,
            "arpes_a_kw_normal": spec.arpes_a_kw_normal,
            "quasiparticle_dispersion_pos": np.full((kp.shape[0], m), float("nan"), dtype=np.float64),
            "min_quasiparticle_energy": float("nan"),
            "u2_weight": np.full((kp.shape[0], 2 * m), float("nan"), dtype=np.float64),
            "v2_weight": np.full((kp.shape[0], 2 * m), float("nan"), dtype=np.float64),
            "eta": spec.eta,
            "converged": False,
            "warnings": arpes_warnings,
            "tc_claim_refused": True,
        }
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
        "converged": True,
        "warnings": list(spec.warnings),
        "tc_claim_refused": True,
    }
