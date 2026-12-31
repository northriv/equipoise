# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Thermal Pure Quantum State (`cTPQ` / `mTPQ`) Finite-Temperature & Real-Time Dynamical Engine (`equipoise.tpq`)
=============================================================================================================

Implements sign-problem-free, entanglement-free, `O(D)`-memory (with `n_deflate=0`) Thermal Pure Quantum (TPQ) state
thermodynamics and real-time dynamical correlation solvers for general 1D/2D/3D frustrated spin
systems (`SpinModelSpec`, `FrustratedSpin2DModel`, `CrystalSpinGraph`) and canonical-doping
correlated fermion systems (`FermionicLatticeModel`, `MultilayerHubbardModel`, `FermionGraphModel`)
in pure Python + NumPy (zero `scipy`) with automatic multi-core C++20 `Eigen` + `kamestm`
acceleration (`use_cpp=True`):

1. **Canonical TPQ (`cTPQ`) with Exact Forward-Mode Tangent Chebyshev Kubo Susceptibility**:
   - Cools Haar-uniform random vectors `|0>` (`|| |0> ||_2^2 == D`) along `|\beta_j> = exp(-\beta_j H / 2) |0>`
     [S. Sugiura & A. Shimizu, *Phys. Rev. Lett.* **111**, 010401 (2013)] via substepped
     exponentially-scaled Bessel-Chebyshev expansion (`\alpha_{\mathrm{step}} \le 2.5`, 14+ digit
     precision, strictly `O(D)` vector memory with zero `D x M` Krylov basis storage when `n_deflate=0`;
     enabling `n_deflate > 0` adds block-Lanczos deflation vectors).
   - Evaluates the **true canonical Kubo susceptibility** (`[H, M_a] != 0` safe, converging to the
     exact finite Van Vleck plateau as `T -> 0` without false `1 / T` Curie divergence) via
     **forward-mode tangent Chebyshev differentiation**
     `|\partial_\gamma \beta_j> = \partial_{h_\gamma} exp(-\beta_j (H - h \cdot M) / 2) |0>|_{h=0}`:
         `\chi_{ab}^{\mathrm{Kubo}}(T) = \frac{1}{N_{\mathrm{sites}}} \left( \frac{\overline{2\,\mathrm{Re}\langle \partial_b \beta | M_a | \beta \rangle}}{\overline{\langle \beta | \beta \rangle}} - \beta \langle M_a \rangle_T \langle M_b \rangle_T \right)`
     eliminating finite-difference `\pm \delta B` step-size bias and low-temperature Zeeman saturation.

2. **2-Vector Microcanonical TPQ (`mTPQ`) & Finite-Size Ensemble-Equivalence Audit**:
   - Iterates `|k + 1> = (E_{\mathrm{top}} - H) |k>` [S. Sugiura & A. Shimizu, *Phys. Rev. Lett.*
     **108**, 240401 (2012)] using only **2 statevectors in RAM**, recording microcanonical
     trajectories `(k, T_{\mathrm{micro}}(k), u_k)` alongside the exact positive-weight Legendre
     canonical series (`G_{2k} = <k|k>`, `G_{2k+1} = (E_{\mathrm{top}} - E_k) G_{2k}`) and auditing
     finite-size ensemble equivalence between `cTPQ` and `mTPQ`.

3. **Canonical-Doping Fermion TPQ & Ensemble-1RDM-Wick-Subtracted Finite-T Pairing**:
   - Evaluates `U(T)`, `C_v(T)`, `S_{\mathrm{canon}}(T)`, double occupancy `d(T)`, spin-bond
     correlations `<S_u . S_v>_T` (tracking spin-gap / short-range AFM crossover `T^*`), and
     connected superconducting pair correlations `P^{\mathrm{conn}}(T)` subtracted against the
     ensemble-averaged thermal 1-RDMs `G_{\uparrow}(T), G_{\downarrow}(T)` inside the Leave-One-Out
     Jackknife estimator — guaranteeing `P^{\mathrm{conn}}(T) == 0` identically at `U = V = J = 0`
     across all temperatures `T > 0` and finite cluster sizes.

4. **Two-Vector Real-Time Symmetric Wightman `cTPQ` Dynamical Structure Factor & Moriya NMR `1/T_1(T)`**:
   - Prepares `|\psi_L(0)> = exp(-\beta H / 4) |0>` and `|\psi_R(0)> = exp(-\beta H / 2) O_{r_0, b} |\psi_L(0)>`,
     evolves both in real time via Bessel-Chebyshev polynomials `exp(-i H \Delta t)`, and evaluates
     a stochastic (cTPQ trace) estimate of the symmetric Wightman spacetime tensor
     `G^W_{j a, r_0 b}(t; T) = Z^{-1} \mathrm{Tr}[e^{-\beta H / 2} \delta O_{j, a}(t) e^{-\beta H / 2} \delta O_{r_0, b}(0)]`
     without single-state thermal energy-variance broadening artifacts.  KMS detailed balance of the
     resulting spectra holds only up to the sampling error `~ 1 / sqrt(n_samples * d_eff)`.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
import math
import time
import warnings
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .stm import scoped_solver_run

from .camps import PauliSumTable
from .fermion import FermionicLatticeModel
from .ftlm import (
    _build_cpp_spin_spec_dict,
    _build_spin1_operators,
    _build_spin_half_operators,
    _deflate_low_eigenstates,
    _jackknife_mean_and_se,
    _lanczos_ritz_decomposition,
    _resolve_spin_g_tensor,
)
from .lab import SpinModelSpec, _spec_active_local_fields, analyze_model
from .multilayer_hubbard import MultilayerHubbardModel
from .plateaus import FrustratedSpin2DModel
from .single_ion import _expm1c
from .stm import _cpp, scoped_solver_run, stm_check_stopped
from .thermo_dynamics import (
    FiniteTDynamicsResult,
    _build_local_observable_site_ops,
    _compute_si_moriya_nmr_t1,
    _extract_lattice_geometry,
    _extract_purification_hamiltonian,
    _resolve_component_indices,
    _wightman_tensor_time_to_frequency_spectra,
    _wightman_time_to_frequency_spectra,
)
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    MUB_MEV_PER_T,
    R_GAS_J_PER_MOL_K,
    energy_to_mev,
)


# ============================================================================
# 1. Pure-NumPy Miller Bessel Recurrences & Spectral Bound Estimator
# ============================================================================


def _scaled_bessel_i_series_py(alpha: float, tol: float = 1.0e-15) -> np.ndarray:
    """Returns `tilde_I_n(alpha) = exp(-alpha) I_n(alpha)` (`n = 0 .. M`) via Miller downward recurrence."""
    if alpha <= 1.0e-15:
        return np.array([1.0], dtype=np.float64)
    n_start = max(44, int(math.ceil(alpha)) + 36)
    b = np.zeros(n_start + 2, dtype=np.float64)
    b[n_start] = 1.0
    for n in range(n_start, 0, -1):
        b[n - 1] = (2.0 * float(n) / alpha) * b[n] + b[n + 1]
        if b[n - 1] > 1.0e120:
            b[n - 1 : n_start + 1] *= 1.0e-120
    norm_s = float(b[0] + 2.0 * np.sum(b[1 : n_start + 1]))
    out = b[: n_start + 1] / norm_s
    nz = np.where(2.0 * out >= tol)[0]
    m_keep = int(nz[-1]) if nz.size > 0 else 0
    return out[: m_keep + 1].copy()


def _bessel_j_series_small_z_py(z: float, tol: float = 1.0e-15) -> np.ndarray:
    """Returns `J_n(z)` (`0 <= z <= 2.2`, `n = 0 .. M`) via Miller downward recurrence."""
    if z <= 1.0e-15:
        return np.array([1.0], dtype=np.float64)
    n_start = max(44, int(math.ceil(z)) + 36)
    b = np.zeros(n_start + 2, dtype=np.float64)
    b[n_start] = 1.0
    for n in range(n_start, 0, -1):
        b[n - 1] = (2.0 * float(n) / z) * b[n] - b[n + 1]
        if abs(b[n - 1]) > 1.0e120:
            b[n - 1 : n_start + 1] *= 1.0e-120
    norm_s = float(b[0] + 2.0 * np.sum(b[2 : n_start + 1 : 2]))
    out = b[: n_start + 1] / norm_s
    nz = np.where(2.0 * np.abs(out) >= tol)[0]
    m_keep = int(nz[-1]) if nz.size > 0 else 0
    return out[: m_keep + 1].copy()


def _estimate_spectral_bounds_3term_py(
    h_mv: Callable[[np.ndarray], np.ndarray],
    dim: int,
    rng: np.random.Generator,
    n_steps: int = 32,
) -> Tuple[float, float]:
    if dim <= 1:
        v = float(np.real(h_mv(np.ones(1, dtype=np.complex128))[0]))
        return v - 0.5, v + 0.5
    q_prev = np.zeros(dim, dtype=np.complex128)
    q_cur = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    q_cur /= max(1.0e-30, float(np.linalg.norm(q_cur)))
    alphas: List[float] = []
    betas: List[float] = []
    m_lim = min(int(n_steps), dim)
    b_prev = 0.0
    for step in range(m_lim):
        w = np.asarray(h_mv(q_cur), dtype=np.complex128)
        if step > 0:
            w = w - b_prev * q_prev
        ak = float(np.real(np.vdot(q_cur, w)))
        alphas.append(ak)
        if step == m_lim - 1:
            break
        w = w - ak * q_cur
        bk = float(np.linalg.norm(w))
        if bk <= 1.0e-12:
            break
        betas.append(bk)
        q_prev = q_cur
        q_cur = w / bk
        b_prev = bk
    t_mat = np.diag(np.asarray(alphas, dtype=np.float64))
    if betas:
        ba = np.asarray(betas[: len(alphas) - 1], dtype=np.float64)
        t_mat += np.diag(ba, k=1) + np.diag(ba, k=-1)
    ew = np.linalg.eigvalsh(t_mat)
    lmin, lmax = float(ew[0]), float(ew[-1])
    btail = float(betas[-1]) if betas else 0.0
    raw_span = max(0.0, lmax - lmin) + 2.0 * btail
    scale_h = max(raw_span, 1.0e-6 * max(abs(lmin), abs(lmax)), 1.0e-12)
    margin = 0.20 * scale_h
    return lmin - btail - margin, lmax + btail + margin


# ============================================================================
# 2. `TPQResult` & `run_tpq_thermodynamics` (Spin-1/2, Spin-1, and U(1)_{S^z} Sectors)
# ============================================================================


@dataclass
class TPQResult:
    """
    Certified Thermal Pure Quantum (`cTPQ` / `mTPQ`) thermodynamic, tangent-Chebyshev Kubo
    susceptibility, custom observable, and finite-size ensemble-equivalence audit profiles.
    """

    method_used: str
    backend_used: str
    hilbert_dim: int
    num_sites: int
    n_samples: int
    n_deflated: int
    temperatures_K: np.ndarray
    internal_energy_per_site_meV: np.ndarray
    internal_energy_err_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    specific_heat_err_J_per_mol_K: np.ndarray
    entropy_J_per_mol_K: np.ndarray
    entropy_err_J_per_mol_K: np.ndarray
    magnetization_per_site_muB: np.ndarray
    magnetization_err_muB: np.ndarray
    chi_kubo_tensor_emu_per_mol: np.ndarray
    chi_kubo_tensor_err_emu_per_mol: np.ndarray
    chi_iso_emu_per_mol: np.ndarray
    chi_iso_err_emu_per_mol: np.ndarray
    van_vleck_chi_added_emu_per_mol: np.ndarray
    custom_observables_mean: Dict[str, np.ndarray] = field(default_factory=dict)
    custom_observables_err: Dict[str, np.ndarray] = field(default_factory=dict)
    mtpq_steps: np.ndarray | None = None
    mtpq_temperature_K: np.ndarray | None = None
    mtpq_energy_per_site_meV: np.ndarray | None = None
    mtpq_energy_variance_meV2: np.ndarray | None = None
    mtpq_canonical_u_per_site_meV: np.ndarray | None = None
    mtpq_canonical_u_err_meV: np.ndarray | None = None
    mtpq_canonical_cv_J_mol_K: np.ndarray | None = None
    mtpq_canonical_cv_err_J_mol_K: np.ndarray | None = None
    mtpq_canonical_s_J_mol_K: np.ndarray | None = None
    mtpq_canonical_s_err_J_mol_K: np.ndarray | None = None
    ensemble_equivalence_audit: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method_used": self.method_used,
            "backend_used": self.backend_used,
            "hilbert_dim": int(self.hilbert_dim),
            "num_sites": int(self.num_sites),
            "n_samples": int(self.n_samples),
            "n_deflated": int(self.n_deflated),
            "temperatures_K": self.temperatures_K.tolist(),
            "internal_energy_per_site_meV": self.internal_energy_per_site_meV.tolist(),
            "internal_energy_err_meV": self.internal_energy_err_meV.tolist(),
            "specific_heat_J_per_mol_K": self.specific_heat_J_per_mol_K.tolist(),
            "specific_heat_err_J_per_mol_K": self.specific_heat_err_J_per_mol_K.tolist(),
            "entropy_J_per_mol_K": self.entropy_J_per_mol_K.tolist(),
            "entropy_err_J_per_mol_K": self.entropy_err_J_per_mol_K.tolist(),
            "chi_iso_emu_per_mol": self.chi_iso_emu_per_mol.tolist(),
            "chi_iso_err_emu_per_mol": self.chi_iso_err_emu_per_mol.tolist(),
            "chi_zz_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 2, 2].tolist(),
            "magnetization_per_site_muB": self.magnetization_per_site_muB.tolist(),
            "custom_observables_mean": {k: v.tolist() for k, v in self.custom_observables_mean.items()},
            "ensemble_equivalence_audit": dict(self.ensemble_equivalence_audit),
            "elapsed_s": float(self.elapsed_s),
        }


def _build_ensemble_audit(
    temps_K: np.ndarray,
    u_ctpq: np.ndarray | None,
    u_err_ctpq: np.ndarray | None,
    cv_ctpq: np.ndarray | None,
    cv_err_ctpq: np.ndarray | None,
    u_mtpq_can: np.ndarray | None,
    u_err_mtpq_can: np.ndarray | None,
    cv_mtpq_can: np.ndarray | None,
    cv_err_mtpq_can: np.ndarray | None,
    mtpq_t_K: np.ndarray | None,
    mtpq_u_site: np.ndarray | None,
    num_sites: int,
) -> Dict[str, Any]:
    warnings_list: List[str] = []
    audit: Dict[str, Any] = {"audited": False, "warnings": warnings_list}
    if u_ctpq is not None and u_mtpq_can is not None and cv_ctpq is not None and cv_mtpq_can is not None:
        du = np.abs(u_ctpq - u_mtpq_can)
        dcv = np.abs(cv_ctpq - cv_mtpq_can)
        e_scale_t = np.maximum(
            KB_MEV_PER_K * np.asarray(temps_K, dtype=np.float64),
            np.maximum(np.abs(u_ctpq), np.abs(u_mtpq_can)),
        )
        tol_u = np.maximum(1.0e-3 * e_scale_t, 1.0e-12)
        cv_scale_t = np.maximum(np.maximum(np.abs(cv_ctpq), np.abs(cv_mtpq_can)), 1.0e-2)
        tol_cv = 0.05 * cv_scale_t
        consistent = bool(np.all(du <= tol_u) and np.all(dcv <= tol_cv))
        audit["audited"] = True
        # NOTE: cTPQ and mTPQ are run on the *same* random vectors |psi_0>, so their sampling errors are
        # fully correlated and `du` measures only the algorithmic difference (Chebyshev cooling vs mTPQ
        # moment series + Legendre transform).  This is a same-sample implementation cross-check, not two
        # statistically independent estimates; validate the sampling error against `exact_full` instead.
        audit["shared_random_vectors"] = True
        audit["audit_kind"] = "same_sample_algorithm_cross_check"
        audit["ctpq_vs_mtpq_legendre_max_du_meV"] = float(np.max(du))
        audit["ctpq_vs_mtpq_legendre_max_dcv_J_mol_K"] = float(np.max(dcv))
        audit["ctpq_vs_mtpq_legendre_consistent"] = consistent
        if not consistent:
            warnings_list.append(
                f"cTPQ and Legendre-transformed mTPQ differ by {float(np.max(du)):.4g} meV/site; "
                "increase mtpq_max_steps or n_samples."
            )

    if u_ctpq is not None and mtpq_t_K is not None and mtpq_u_site is not None and mtpq_t_K.size >= 4:
        # Interpolate direct microcanonical `(T_micro(k), u_k)` against canonical `u(T)` inside overlap window
        t_hi = float(np.max(mtpq_t_K))
        t_lo = float(np.min(mtpq_t_K))
        mask = (temps_K >= max(t_lo * 1.15, 1.0e-6)) & (temps_K <= t_hi * 0.85)
        if np.any(mask):
            ord_m = np.argsort(mtpq_t_K)
            u_micro_interp = np.interp(temps_K[mask], mtpq_t_K[ord_m], mtpq_u_site[ord_m])
            gap_mc = float(np.max(np.abs(u_micro_interp - u_ctpq[mask])))
            audit["microcanonical_vs_canonical_max_du_meV"] = gap_mc
            if num_sites <= 16 and gap_mc > 0.05:
                warnings_list.append(
                    f"Finite-size microcanonical vs canonical energy difference {gap_mc:.3g} meV/site "
                    f"on N={num_sites} cluster (expected O(1/N) ensemble difference)."
                )
    return audit


def _try_extract_u1_sz_bonds(
    sp: SpinModelSpec,
    energy_scale_meV: float,
    *,
    frustrated_model: FrustratedSpin2DModel | None = None,
) -> Tuple[int, List[float], List[Tuple[int, int, float, float, float]], np.ndarray] | None:
    """
    If `sp` is a Spin-1/2 model strictly conserving `U(1)_{S^z}` (`[H, S_tot^z] == 0`), extracts
    `(n_sites, hz_site_meV, [(u, v, j_xy_meV, j_z_meV, dz_meV)], g_mat)`. Returns `None` otherwise.
    """
    if sp.is_spin1:
        return None
    lf = _spec_active_local_fields(sp)
    if lf is not None and float(np.max(np.abs(lf[:, :2]))) > 1.0e-15:
        return None  # a transverse site field breaks [H, S_tot^z] = 0
    scale = float(energy_scale_meV)
    b_cub = tuple(float(x) for x in sp.resolved_b_cubic())
    if frustrated_model is not None or sp.family in ("triangular_2d", "kagome_2d", "shastry_sutherland_2d"):
        fmod = frustrated_model if frustrated_model is not None else sp.to_frustrated_2d_model()
        if not fmod.u1_sz_conserved:
            return None
        vac_set = set(fmod.vacancy_sites)
        active_sites = [s for s in range(fmod.n_sites) if s not in vac_set]
        n_act = len(active_sites)
        site_to_act = {s: idx for idx, s in enumerate(active_sites)}
        hz_act = [
            scale
            * (
                float(fmod.eff_field[2])
                + float(fmod.local_hz[s])
                + (
                    float(fmod.pinning_field)
                    if (abs(fmod.pinning_field) > 1.0e-15 and int(fmod.three_color_labels[s]) == int(fmod.pinning_sublattice))
                    else 0.0
                )
            )
            for s in active_sites
        ]
        btups = [
            (
                int(site_to_act[b.u]),
                int(site_to_act[b.v]),
                scale * float(b.j_xy),
                scale * float(b.j_z),
                scale * float(b.dm_vec[2]),
            )
            for b in fmod.bonds
            if b.u in site_to_act and b.v in site_to_act
        ]
        if frustrated_model is not None:
            g_mat = (
                fmod.g_tensor.copy()
                if float(np.max(np.abs(fmod.g_tensor - np.eye(3)))) > 1.0e-15
                else 2.0 * np.eye(3, dtype=np.float64)
            )
        else:
            g_mat = _resolve_spin_g_tensor(sp, None, is_spin1=False)
        return n_act, hz_act, btups, g_mat

    if sp.family == "heisenberg_xyz_chain":
        jx = float(sp.J if sp.Jx is None else sp.Jx)
        jy = float(sp.J if sp.Jy is None else sp.Jy)
        jz = float(sp.J if sp.Jz is None else sp.Jz)
        dm = tuple(float(x) for x in (sp.Dm or (0.0, 0.0, 0.0)))
        g_spec = sp.resolved_g_tensor()
        eff_b = float(sp.mu_b) * (np.asarray(b_cub, dtype=np.float64) @ g_spec)
        if (
            abs(jx - jy) > 1.0e-12
            or abs(float(sp.hx or 0.0)) > 1.0e-12
            or abs(float(eff_b[0])) > 1.0e-12
            or abs(float(eff_b[1])) > 1.0e-12
            or abs(dm[0]) > 1.0e-12
            or abs(dm[1]) > 1.0e-12
        ):
            return None
        p_full = int(sp.resolved_n_sites())
        vac_set = set(int(v) for v in (sp.vacancy_sites or ()))
        act = [i for i in range(p_full) if i not in vac_set]
        s_map = {orig: idx for idx, orig in enumerate(act)}
        n_s = len(act)
        hz_v = scale * float(eff_b[2])
        hz_site = [hz_v + (0.0 if lf is None else scale * float(lf[i, 2])) for i in act]
        max_b = p_full if (str(sp.bc_x) == "periodic" and p_full > 2) else (p_full - 1)
        btups = [
            (s_map[i], s_map[(i + 1) % p_full], scale * jx, scale * jz, scale * dm[2])
            for i in range(max_b)
            if i in s_map and ((i + 1) % p_full) in s_map and s_map[i] != s_map[(i + 1) % p_full]
        ]
        g_mat = _resolve_spin_g_tensor(sp, None, is_spin1=False)
        return n_s, hz_site, btups, g_mat

    return None


def _chebyshev_cool_step_py(
    h_mv: Callable[[np.ndarray], np.ndarray],
    m_mvs: Sequence[Callable[[np.ndarray], np.ndarray]],
    c_center: float,
    a_halfwidth: float,
    dbeta: float,
    v_def: np.ndarray | None,
    psi_norm: np.ndarray,
    log_half_z: float,
    propagate_tangents: bool,
    eta_list: List[np.ndarray],
) -> Tuple[np.ndarray, float, List[np.ndarray]]:
    if dbeta <= 0.0:
        return psi_norm, log_half_z, eta_list

    def _proj(v: np.ndarray) -> np.ndarray:
        if v_def is None or v_def.shape[1] == 0:
            return v
        v = v - v_def @ (v_def.conj().T @ v)
        return v - v_def @ (v_def.conj().T @ v)

    inv_a = 1.0 / a_halfwidth

    def _ht(v: np.ndarray) -> np.ndarray:
        return _proj((np.asarray(h_mv(v), dtype=np.complex128) - c_center * v) * inv_a)

    alpha_tot = 0.5 * dbeta * a_halfwidth
    n_sub = max(1, int(math.ceil(alpha_tot / 2.5)))
    db_sub = dbeta / float(n_sub)
    alpha = 0.5 * db_sub * a_halfwidth
    ti_bess = _scaled_bessel_i_series_py(alpha, 1.0e-15)
    mc = int(ti_bess.size) - 1

    psi = psi_norm
    ell = float(log_half_z)
    etas = [e.copy() for e in eta_list] if propagate_tangents else []

    for _ in range(n_sub):
        v_prev = psi
        phi_acc = ti_bess[0] * v_prev
        vp_prev = [e.copy() for e in etas] if propagate_tangents else []
        zeta_acc = [ti_bess[0] * e for e in vp_prev] if propagate_tangents else []

        if mc >= 1:
            v_cur = _ht(v_prev)
            w1 = -2.0 * float(ti_bess[1])
            phi_acc = phi_acc + w1 * v_cur
            vp_cur: List[np.ndarray] = []
            if propagate_tangents:
                for g in range(3):
                    mv0 = _proj(np.asarray(m_mvs[g](v_prev), dtype=np.complex128))
                    c1 = _ht(vp_prev[g]) - inv_a * mv0
                    vp_cur.append(c1)
                    zeta_acc[g] = zeta_acc[g] + w1 * c1

            for n in range(1, mc):
                v_nxt = 2.0 * _ht(v_cur) - v_prev
                wn1 = (-2.0 if ((n + 1) & 1) else 2.0) * float(ti_bess[n + 1])
                phi_acc = phi_acc + wn1 * v_nxt
                if propagate_tangents:
                    for g in range(3):
                        mvn = _proj(np.asarray(m_mvs[g](v_cur), dtype=np.complex128))
                        cn1 = 2.0 * _ht(vp_cur[g]) - (2.0 * inv_a) * mvn - vp_prev[g]
                        zeta_acc[g] = zeta_acc[g] + wn1 * cn1
                        vp_prev[g] = vp_cur[g]
                        vp_cur[g] = cn1
                v_prev = v_cur
                v_cur = v_nxt

        phi_acc = _proj(phi_acc)
        rn = max(1.0e-300, float(np.linalg.norm(phi_acc)))
        psi = phi_acc / rn
        if propagate_tangents:
            etas = [_proj(z) / rn for z in zeta_acc]
        ell += math.log(rn) + alpha - 0.5 * db_sub * c_center

    return psi, ell, etas


def run_tpq_thermodynamics(
    spec: SpinModelSpec | FrustratedSpin2DModel | Mapping[str, Any],
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    ensemble: str = "both",
    use_u1_sectors: str | bool = False,
    exact_sector_cutoff: int = 512,
    energy_unit: str | None = None,
    g_tensor: np.ndarray | None = None,
    van_vleck_chi_emu_per_mol: np.ndarray | None = None,
    include_metadata_van_vleck: bool = True,
    compute_susceptibility: bool = True,
    custom_observables: Mapping[str, PauliSumTable | Callable[[np.ndarray], float]] | None = None,
    n_samples: int = 16,
    n_deflate: int = 4,
    mtpq_max_steps: int = 0,
    seed: int = 42,
    use_cpp: bool = True,
) -> TPQResult:
    """
    Evaluates finite-temperature thermodynamics (`U(T)`, `C_v(T)`, `S(T)`, `<M(T)>`), exact
    forward-mode tangent-Chebyshev Kubo susceptibility `chi_{ab}^{Kubo}(T)` [`emu / mol`],
    custom multi-body observable expectations, and finite-size microcanonical-vs-canonical
    ensemble equivalence via Thermal Pure Quantum (`cTPQ` / `mTPQ`) states.

    - `ensemble`: `"both"` (default: runs both `cTPQ` and 2-vector `mTPQ` and audits their agreement),
      `"ctpq"`, or `"mtpq"`.
    - `use_u1_sectors`: `True` or `"auto"` decomposes `U(1)_{S^z}`-conserving spin-1/2 models across
      `n_down = 0 .. N` magnetization sectors (`N <= 26` in C++20), solving small sectors (`dim <= exact_sector_cutoff`)
      by exact diagonalization and larger sectors by `cTPQ` (`chi_{zz}` longitudinal susceptibility).
    """
    t0 = time.perf_counter()
    fmod_orig: FrustratedSpin2DModel | None = None
    if isinstance(spec, FrustratedSpin2DModel):
        fmod_orig = spec
        g_diag_f = np.diag(spec.g_tensor)
        is_uniaxial_diag_f = (
            np.allclose(spec.g_tensor, np.diag(g_diag_f), atol=1.0e-12)
            and abs(float(g_diag_f[0] - g_diag_f[1])) <= 1.0e-12
        )
        has_local_hz_f = bool(np.any(np.abs(spec.local_hz) > 1.0e-15))
        if spec.family == "custom_spin_lattice" or has_local_hz_f or not is_uniaxial_diag_f:
            from .lattice_graph import CrystalSpinGraph

            def _dm_mat(dv: Tuple[float, float, float]) -> np.ndarray:
                return np.array([[0.0, dv[2], -dv[1]], [-dv[2], 0.0, dv[0]], [dv[1], -dv[0], 0.0]], dtype=np.float64)

            g_bonds = [
                (b.u, b.v, np.diag([b.j_xy, b.j_xy, b.j_z]) + _dm_mat(b.dm_vec))
                for b in spec.bonds
            ]
            loc_f = np.zeros((spec.n_sites, 3), dtype=np.float64)
            loc_f[:, 2] = spec.local_hz
            sp = CrystalSpinGraph(
                spec.n_sites,
                g_bonds,
                site_positions=spec.site_positions,
                sublattice_labels=spec.sublattice_labels,
                three_color_labels=spec.three_color_labels,
                B_field=spec.B_field,
                g_tensor=spec.g_tensor,
                mu_b=spec.mu_b,
                local_fields=loc_f,
                vacancy_sites=spec.vacancy_sites,
                pinning_field=spec.pinning_field,
                pinning_sublattice=spec.pinning_sublattice,
                label=spec.geometry_tag,
            ).to_spec()
            if g_tensor is None and float(np.max(np.abs(spec.g_tensor - np.eye(3)))) > 1.0e-15:
                g_tensor = spec.g_tensor.copy()
        else:
            meta_f: Dict[str, Any] = {}
            if float(np.max(np.abs(spec.g_tensor - np.eye(3)))) > 1.0e-15:
                meta_f["g_tensor_override"] = spec.g_tensor.tolist()
                meta_f["operator_dictionary"] = {"g_tensor": spec.g_tensor.tolist()}
            g_diag = np.diag(spec.g_tensor)
            is_uniaxial_diag = (
                np.allclose(spec.g_tensor, np.diag(g_diag), atol=1.0e-12)
                and abs(float(g_diag[0] - g_diag[1])) <= 1.0e-12
            )
            sp = SpinModelSpec(
                family=spec.family,
                l1=spec.l1,
                l2=spec.l2,
                bc_x=spec.bc_x,
                bc_y=spec.bc_y,
                cluster_preset=spec.cluster_preset,
                J=spec.J,
                Jz=spec.Jz,
                J_prime=spec.J_prime,
                Jz_prime=spec.Jz_prime,
                Dm=tuple(float(x) for x in spec.Dm),
                B_cubic=(float(spec.B_field[0]), float(spec.B_field[1]), float(spec.B_field[2])),
                g_ab=float(g_diag[0]) if is_uniaxial_diag else 1.0,
                g_c=float(g_diag[2]) if is_uniaxial_diag else 1.0,
                mu_b=float(spec.mu_b),
                vacancy_sites=tuple(spec.vacancy_sites),
                pinning_field=float(spec.pinning_field),
                pinning_sublattice=int(spec.pinning_sublattice),
                metadata=meta_f,
            )
            if g_tensor is None and float(np.max(np.abs(spec.g_tensor - np.eye(3)))) > 1.0e-15:
                g_tensor = spec.g_tensor.copy()
    elif isinstance(spec, SpinModelSpec):
        sp = spec
    elif hasattr(spec, "to_spec") and callable(getattr(spec, "to_spec")):
        sp = spec.to_spec()
    else:
        sp = SpinModelSpec.from_dict(dict(spec))

    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or not np.all(np.isfinite(temps)) or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must be a non-empty array of finite strictly positive temperatures [K].")

    ens = str(ensemble).strip().lower()
    if ens == "tpq":
        ens = "both"
    if ens not in ("ctpq", "mtpq", "both"):
        raise ValueError(f"Unsupported TPQ ensemble {ensemble!r}; expected 'ctpq', 'mtpq', or 'both'.")

    if energy_unit is not None:
        e_unit = str(energy_unit)
    elif isinstance(sp.metadata, Mapping) and "energy_unit" in sp.metadata:
        e_unit = str(sp.metadata["energy_unit"])
    else:
        e_unit = "meV"
    e_scale = float(energy_to_mev(1.0, e_unit))

    if (
        sp.is_bosonic
        or sp.is_fermionic
        or sp.is_multilayer_hubbard
        or sp.is_kondo_lattice
        or sp.is_periodic_anderson
        or sp.is_impurity
        or getattr(sp, "is_custom_fermion_lattice", False)
    ):
        raise ValueError(
            f"run_tpq_thermodynamics targets spin-1/2 and spin-1 models (got family={sp.family!r}); "
            "use run_fermion_tpq_thermodynamics for canonical correlated fermion models."
        )

    vv_molar = np.zeros((3, 3), dtype=np.float64)
    b_vec_T = np.zeros(3, dtype=np.float64)
    if van_vleck_chi_emu_per_mol is not None:
        vv_molar = np.asarray(van_vleck_chi_emu_per_mol, dtype=np.float64).reshape(3, 3)
    elif include_metadata_van_vleck and isinstance(sp.metadata, Mapping):
        od_meta = sp.metadata.get("operator_dictionary")
        if isinstance(od_meta, Mapping) and "van_vleck_chi_emu_per_mol" in od_meta:
            vv_molar = np.asarray(od_meta["van_vleck_chi_emu_per_mol"], dtype=np.float64).reshape(3, 3)
        if "B_cubic_T" in sp.metadata:
            b_vec_T = np.asarray(sp.metadata["B_cubic_T"], dtype=np.float64).reshape(3)
    vv_ion = vv_molar / CHI_ION_MEV_TO_EMU_PER_MOL
    mu_vv_per_site = vv_ion @ (MUB_MEV_PER_T * b_vec_T)

    # Optional U(1)_{S^z} multi-sector hybrid exact + cTPQ fast path (enables N = 20..26 frustrated 2D clusters!)
    if isinstance(use_u1_sectors, str):
        u1_mode_str = use_u1_sectors.strip().lower()
        if u1_mode_str == "auto":
            explicit_u1 = False
            want_u1 = int(sp.P) > 16 and not custom_observables
        elif u1_mode_str in ("true", "1", "yes", "on"):
            explicit_u1 = True
            want_u1 = True
        elif u1_mode_str in ("false", "0", "no", "off", ""):
            explicit_u1 = False
            want_u1 = False
        else:
            raise ValueError(f"Invalid use_u1_sectors={use_u1_sectors!r}; expected bool or 'auto'.")
    else:
        explicit_u1 = bool(use_u1_sectors)
        want_u1 = explicit_u1

    u1_fallback_reason: str | None = None
    if want_u1:
        if custom_observables:
            u1_fallback_reason = "custom_observables require full-space evaluation"
        else:
            u1_ext = _try_extract_u1_sz_bonds(sp, e_scale, frustrated_model=fmod_orig)
            if u1_ext is None:
                u1_fallback_reason = "model does not expose a conserved U(1)_{S^z} bond decomposition"
            elif not (use_cpp and _cpp is not None and hasattr(_cpp, "run_tpq_u1_sz_sectors_cpp")):
                u1_fallback_reason = "C++20 U(1)-sector kernel is unavailable (or use_cpp=False)"
            else:
                n_act_u1, hz_u1, b_u1, g_mat_u1 = u1_ext
                if g_tensor is not None:
                    g_mat_u1 = np.asarray(g_tensor, dtype=np.float64).reshape(3, 3)
                is_su2_ham = (
                    all(abs(h) <= 1.0e-12 for h in hz_u1)
                    and all(abs(jxy - jz) <= 1.0e-12 and abs(dz) <= 1.0e-12 for _, _, jxy, jz, dz in b_u1)
                )
                mz_has_transverse_spin = (
                    abs(float(g_mat_u1[2, 0])) > 1.0e-12 or abs(float(g_mat_u1[2, 1])) > 1.0e-12
                )
                if compute_susceptibility and mz_has_transverse_spin and not is_su2_ham:
                    u1_fallback_reason = "off-diagonal g_zx/g_zy mixes transverse spin into M_z on non-SU(2) Hamiltonian"
                else:
                    rc = _cpp.run_tpq_u1_sz_sectors_cpp(
                        int(n_act_u1),
                        hz_u1,
                        b_u1,
                        temps,
                        1.0,
                        0.0,
                        0.0,
                        int(max(2, int(n_samples))),
                        int(exact_sector_cutoff),
                        int(seed) & 0xFFFFFFFFFFFFFFFF,
                    )
                    if str(ensemble).strip().lower() in ("mtpq", "both"):
                        warnings.warn(
                            f"use_u1_sectors=True evaluates canonical U(1)_{{S^z}} sectors ({rc['method_used']}); "
                            f"requested ensemble={ensemble!r} microcanonical mTPQ fields are not populated.",
                            UserWarning,
                            stacklevel=2,
                        )
                    sz_site = np.asarray(rc["magnetization_per_site_muB"], dtype=np.float64)[:, 2]
                    sz_site_err = np.asarray(rc["magnetization_err_muB"], dtype=np.float64)[:, 2]
                    mag_u1 = sz_site[:, None] * g_mat_u1[:, 2][None, :] + mu_vv_per_site[None, :]
                    mag_err_u1 = sz_site_err[:, None] * np.abs(g_mat_u1[:, 2])[None, :]

                    chi_spin_zz = np.asarray(rc["chi_kubo_tensor_emu_per_mol"], dtype=np.float64)[:, 2, 2]
                    chi_spin_zz_err = np.asarray(rc["chi_kubo_tensor_err_emu_per_mol"], dtype=np.float64)[:, 2, 2]
                    n_t_u1 = int(temps.size)
                    chi_ten_u1 = np.full((n_t_u1, 3, 3), np.nan, dtype=np.float64)
                    chi_ten_err_u1 = np.full((n_t_u1, 3, 3), np.nan, dtype=np.float64)
                    chi_iso_u1 = np.full(n_t_u1, np.nan, dtype=np.float64)
                    chi_iso_err_u1 = np.full(n_t_u1, np.nan, dtype=np.float64)
                    if compute_susceptibility:
                        if is_su2_ham:
                            gg_t = g_mat_u1 @ g_mat_u1.T
                            chi_ten_u1 = chi_spin_zz[:, None, None] * gg_t[None, :, :] + vv_molar[None, :, :]
                            chi_ten_err_u1 = chi_spin_zz_err[:, None, None] * np.abs(gg_t)[None, :, :]
                            chi_iso_u1 = np.trace(chi_ten_u1, axis1=1, axis2=2) / 3.0
                            chi_iso_err_u1 = chi_spin_zz_err * (float(np.trace(gg_t)) / 3.0)
                        else:
                            g22_sq = float(g_mat_u1[2, 2]) ** 2
                            chi_ten_u1[:, 2, 2] = g22_sq * chi_spin_zz + float(vv_molar[2, 2])
                            chi_ten_err_u1[:, 2, 2] = g22_sq * chi_spin_zz_err
                    return TPQResult(
                        method_used=str(rc["method_used"]),
                        backend_used="cpp20_kamestm",
                        hilbert_dim=int(rc["hilbert_dim"]),
                        num_sites=int(rc["num_sites"]),
                        n_samples=int(rc["n_samples"]),
                        n_deflated=0,
                        temperatures_K=temps,
                        internal_energy_per_site_meV=np.asarray(rc["internal_energy_per_site_meV"], dtype=np.float64),
                        internal_energy_err_meV=np.asarray(rc["internal_energy_err_meV"], dtype=np.float64),
                        specific_heat_J_per_mol_K=np.asarray(rc["specific_heat_J_per_mol_K"], dtype=np.float64),
                        specific_heat_err_J_per_mol_K=np.asarray(rc["specific_heat_err_J_per_mol_K"], dtype=np.float64),
                        entropy_J_per_mol_K=np.asarray(rc["entropy_J_per_mol_K"], dtype=np.float64),
                        entropy_err_J_per_mol_K=np.asarray(rc["entropy_err_J_per_mol_K"], dtype=np.float64),
                        magnetization_per_site_muB=mag_u1,
                        magnetization_err_muB=mag_err_u1,
                        chi_kubo_tensor_emu_per_mol=chi_ten_u1,
                        chi_kubo_tensor_err_emu_per_mol=chi_ten_err_u1,
                        chi_iso_emu_per_mol=chi_iso_u1,
                        chi_iso_err_emu_per_mol=chi_iso_err_u1,
                        van_vleck_chi_added_emu_per_mol=vv_molar,
                        elapsed_s=time.perf_counter() - t0,
                    )
    if explicit_u1 and u1_fallback_reason is not None:
        warnings.warn(
            f"use_u1_sectors=True requested, but falling back to full-space TPQ ({u1_fallback_reason}); "
            "full-space TPQ evaluates the complete 3x3 Kubo susceptibility tensor rather than sector-only NaN transverse entries.",
            UserWarning,
            stacklevel=2,
        )

    obs_dict = dict(custom_observables or {})
    all_pauli_obs = all(isinstance(v, PauliSumTable) for v in obs_dict.values())
    can_use_cpp = bool(
        use_cpp
        and _cpp is not None
        and hasattr(_cpp, "run_tpq_spin_cpp")
        and (all_pauli_obs and (not sp.is_spin1 or len(obs_dict) == 0))
    )

    if can_use_cpp:
        _dim_cpp, _ns_cpp, cpp_spec_d = _build_cpp_spin_spec_dict(
            sp,
            energy_scale_meV=e_scale,
            g_tensor_override=g_tensor,
            max_qubits=24,
            max_qutrits=13,
        )
        obs_names = list(obs_dict.keys())
        obs_cpp_list = []
        for nm in obs_names:
            ot = obs_dict[nm]
            assert isinstance(ot, PauliSumTable)
            obs_cpp_list.append(
                {
                    "x": np.ascontiguousarray(ot.x_bits, dtype=np.uint8),
                    "z": np.ascontiguousarray(ot.z_bits, dtype=np.uint8),
                    "s": np.ascontiguousarray(ot.signs, dtype=np.uint8),
                    "w": np.ascontiguousarray(ot.weights, dtype=np.float64),
                }
            )

        r_samples = max(2, int(n_samples))
        with scoped_solver_run(
            action="run_tpq_thermodynamics",
            family=sp.family,
            solver=f"tpq_{ens}",
        ) as (run_node, is_top):
            if is_top:
                run_node.init_finite_temperature(
                    temps,
                    solver=f"tpq_{ens}",
                    total_units=r_samples,
                    total_samples=r_samples,
                    phase="tpq_sampling",
                    backend="cpp20_kamestm",
                )
            rc = _cpp.run_tpq_spin_cpp(
                cpp_spec_d,
                obs_cpp_list,
                temps,
                vv_molar,
                mu_vv_per_site,
                bool(compute_susceptibility),
                ens,
                int(r_samples),
                int(n_deflate),
                int(mtpq_max_steps),
                int(seed) & 0xFFFFFFFFFFFFFFFF,
            )
            cust_mean: Dict[str, np.ndarray] = {}
            cust_err: Dict[str, np.ndarray] = {}
            if obs_names and "custom_obs_mean" in rc:
                if ens in ("ctpq", "both"):
                    cm = np.asarray(rc["custom_obs_mean"], dtype=np.float64)
                    ce = np.asarray(rc["custom_obs_err"], dtype=np.float64)
                    for idx_o, nm in enumerate(obs_names):
                        cust_mean[nm] = cm[:, idx_o].copy()
                        cust_err[nm] = ce[:, idx_o].copy()
                else:
                    for nm in obs_names:
                        cust_mean[nm] = np.full(temps.size, np.nan, dtype=np.float64)
                        cust_err[nm] = np.full(temps.size, np.nan, dtype=np.float64)

            u_c = np.asarray(rc["internal_energy_per_site_meV"], dtype=np.float64)
            ue_c = np.asarray(rc["internal_energy_err_meV"], dtype=np.float64)
            cv_c = np.asarray(rc["specific_heat_J_per_mol_K"], dtype=np.float64)
            cve_c = np.asarray(rc["specific_heat_err_J_per_mol_K"], dtype=np.float64)
            mt_u = (
                np.asarray(rc["mtpq_canonical_u_per_site_meV"], dtype=np.float64)
                if "mtpq_canonical_u_per_site_meV" in rc
                else None
            )
            mt_ue = (
                np.asarray(rc["mtpq_canonical_u_err_meV"], dtype=np.float64)
                if "mtpq_canonical_u_err_meV" in rc
                else None
            )
            mt_cv = (
                np.asarray(rc["mtpq_canonical_cv_J_mol_K"], dtype=np.float64)
                if "mtpq_canonical_cv_J_mol_K" in rc
                else None
            )
            mt_cve = (
                np.asarray(rc["mtpq_canonical_cv_err_J_mol_K"], dtype=np.float64)
                if "mtpq_canonical_cv_err_J_mol_K" in rc
                else None
            )
            mt_s = (
                np.asarray(rc["mtpq_canonical_s_J_mol_K"], dtype=np.float64)
                if "mtpq_canonical_s_J_mol_K" in rc
                else None
            )
            mt_se = (
                np.asarray(rc["mtpq_canonical_s_err_J_mol_K"], dtype=np.float64)
                if "mtpq_canonical_s_err_J_mol_K" in rc
                else None
            )
            mt_tk = np.asarray(rc["mtpq_temperature_K"], dtype=np.float64) if "mtpq_temperature_K" in rc else None
            mt_uk = (
                np.asarray(rc["mtpq_energy_per_site_meV"], dtype=np.float64)
                if "mtpq_energy_per_site_meV" in rc
                else None
            )

            audit = _build_ensemble_audit(
                temps,
                u_c if ens in ("ctpq", "both") else None,
                ue_c if ens in ("ctpq", "both") else None,
                cv_c if ens in ("ctpq", "both") else None,
                cve_c if ens in ("ctpq", "both") else None,
                mt_u,
                mt_ue,
                mt_cv,
                mt_cve,
                mt_tk,
                mt_uk,
                int(rc["num_sites"]),
            )

            has_mag = ens in ("ctpq", "both")
            has_chi = has_mag and bool(compute_susceptibility)
            mag_out = (
                np.asarray(rc["magnetization_per_site_muB"], dtype=np.float64)
                if has_mag
                else np.full((temps.size, 3), np.nan, dtype=np.float64)
            )
            mag_err_out = (
                np.asarray(rc["magnetization_err_muB"], dtype=np.float64)
                if has_mag
                else np.full((temps.size, 3), np.nan, dtype=np.float64)
            )
            chi_ten_out = (
                np.asarray(rc["chi_kubo_tensor_emu_per_mol"], dtype=np.float64)
                if has_chi
                else np.full((temps.size, 3, 3), np.nan, dtype=np.float64)
            )
            chi_ten_err_out = (
                np.asarray(rc["chi_kubo_tensor_err_emu_per_mol"], dtype=np.float64)
                if has_chi
                else np.full((temps.size, 3, 3), np.nan, dtype=np.float64)
            )
            chi_iso_out = (
                np.asarray(rc["chi_iso_emu_per_mol"], dtype=np.float64)
                if has_chi
                else np.full(temps.size, np.nan, dtype=np.float64)
            )
            chi_iso_err_out = (
                np.asarray(rc["chi_iso_err_emu_per_mol"], dtype=np.float64)
                if has_chi
                else np.full(temps.size, np.nan, dtype=np.float64)
            )
            res_out = TPQResult(
                method_used=str(rc["method_used"]),
                backend_used="cpp20_kamestm",
                hilbert_dim=int(rc["hilbert_dim"]),
                num_sites=int(rc["num_sites"]),
                n_samples=int(rc["n_samples"]),
                n_deflated=int(rc["n_deflated"]),
                temperatures_K=temps,
                internal_energy_per_site_meV=u_c,
                internal_energy_err_meV=ue_c,
                specific_heat_J_per_mol_K=cv_c,
                specific_heat_err_J_per_mol_K=cve_c,
                entropy_J_per_mol_K=np.asarray(rc["entropy_J_per_mol_K"], dtype=np.float64),
                entropy_err_J_per_mol_K=np.asarray(rc["entropy_err_J_per_mol_K"], dtype=np.float64),
                magnetization_per_site_muB=mag_out,
                magnetization_err_muB=mag_err_out,
                chi_kubo_tensor_emu_per_mol=chi_ten_out,
                chi_kubo_tensor_err_emu_per_mol=chi_ten_err_out,
                chi_iso_emu_per_mol=chi_iso_out,
                chi_iso_err_emu_per_mol=chi_iso_err_out,
                van_vleck_chi_added_emu_per_mol=vv_molar,
                custom_observables_mean=cust_mean,
                custom_observables_err=cust_err,
                mtpq_steps=np.asarray(rc["mtpq_steps"], dtype=np.float64) if "mtpq_steps" in rc else None,
                mtpq_temperature_K=mt_tk,
                mtpq_energy_per_site_meV=mt_uk,
                mtpq_energy_variance_meV2=(
                    np.asarray(rc["mtpq_energy_variance_meV2"], dtype=np.float64)
                    if "mtpq_energy_variance_meV2" in rc
                    else None
                ),
                mtpq_canonical_u_per_site_meV=mt_u,
                mtpq_canonical_u_err_meV=mt_ue,
                mtpq_canonical_cv_J_mol_K=mt_cv,
                mtpq_canonical_cv_err_J_mol_K=mt_cve,
                mtpq_canonical_s_J_mol_K=mt_s,
                mtpq_canonical_s_err_J_mol_K=mt_se,
                ensemble_equivalence_audit=audit,
                elapsed_s=time.perf_counter() - t0,
            )
            if is_top:
                run_node.publish_python_finite_temperature(
                    phase="completed",
                    completed_units=r_samples,
                    total_units=r_samples,
                    state_label="done",
                    u_per_site_meV=res_out.internal_energy_per_site_meV,
                    c_J_mol_K=res_out.specific_heat_J_per_mol_K,
                    s_J_mol_K=res_out.entropy_J_per_mol_K,
                    chi_iso_emu_mol=(res_out.chi_iso_emu_per_mol if compute_susceptibility else None),
                    sample_count=np.full(temps.size, r_samples, dtype=np.int32),
                    backend="cpp20_kamestm",
                )
                run_node.mark_completed(certificate_issued=False)
            return res_out

    # Pure-Python + NumPy fallback (`use_cpp=False` or callable custom observables)
    if sp.is_spin1:
        dim, n_sites, h_mv, m_mvs, _ = _build_spin1_operators(
            sp, energy_scale_meV=e_scale, g_tensor_override=g_tensor
        )
    else:
        dim, n_sites, h_mv, m_mvs, _ = _build_spin_half_operators(
            sp, energy_scale_meV=e_scale, g_tensor_override=g_tensor
        )

    obs_names = list(obs_dict.keys())
    obs_evals: List[Callable[[np.ndarray], float]] = []
    for nm in obs_names:
        ov = obs_dict[nm]
        if isinstance(ov, PauliSumTable):
            obs_evals.append((lambda tab=ov: (lambda psi: float(np.real(np.vdot(psi, tab.apply_to_statevector(psi))))))())
        else:
            obs_evals.append(ov)
    n_obs = len(obs_evals)

    n_t = temps.size
    r_samples = max(2, int(n_samples))
    betas = 1.0 / (KB_MEV_PER_K * temps)
    order = np.argsort(betas)
    rng = np.random.default_rng(int(seed))

    elo, ehi = _estimate_spectral_bounds_3term_py(h_mv, dim, rng, 32)
    c_center = 0.5 * (ehi + elo)
    a_hw = max(1.0e-12, 0.5 * (ehi - elo))
    e_top = ehi

    ew_low, v_low = _deflate_low_eigenstates(h_mv, dim, max(0, int(n_deflate)), rng)
    k_def = int(v_low.shape[1])
    dim_q = dim - k_def
    v_def_opt = v_low if k_def > 0 else None

    def _proj_q(vec: np.ndarray) -> np.ndarray:
        vc = np.asarray(vec, dtype=np.complex128)
        if k_def == 0:
            return vc
        vc = vc - v_low @ (v_low.conj().T @ vc)
        return vc - v_low @ (v_low.conj().T @ vc)

    do_ctpq = ens in ("ctpq", "both")
    do_mtpq = ens in ("mtpq", "both")
    k_mtpq = int(mtpq_max_steps)
    if k_mtpq <= 0:
        k_mtpq = int(min(5000, max(64, math.ceil(1.35 * float(betas[order[-1]]) * (e_top - elo) + 48.0))))

    log_z_q_s = np.full((r_samples, n_t), -1.0e300, dtype=np.float64)
    e1_q_s = np.zeros((r_samples, n_t), dtype=np.float64)
    var_q_s = np.zeros((r_samples, n_t), dtype=np.float64)
    m_q_s = np.zeros((r_samples, n_t, 3), dtype=np.float64)
    kubo_q_s = np.zeros((r_samples, n_t, 9), dtype=np.float64)
    cust_q_s = np.zeros((r_samples, n_t, n_obs), dtype=np.float64)

    mt_log_z_q_s = np.full((r_samples, n_t), -1.0e300, dtype=np.float64)
    mt_e1_q_s = np.zeros((r_samples, n_t), dtype=np.float64)
    mt_var_q_s = np.zeros((r_samples, n_t), dtype=np.float64)
    mt_t_hist_all: List[np.ndarray] = []
    mt_u_hist_all: List[np.ndarray] = []
    mt_v_hist_all: List[np.ndarray] = []

    for s_i in range(r_samples):
        stm_check_stopped()
        if dim_q <= 0:
            continue
        psi0 = _proj_q(rng.standard_normal(dim) + 1j * rng.standard_normal(dim))
        psi0 /= max(1.0e-30, float(np.linalg.norm(psi0)))
        ell0 = 0.5 * math.log(float(dim_q))

        if do_ctpq:
            psi_cur = psi0.copy()
            ell_cur = ell0
            etas = [np.zeros(dim, dtype=np.complex128) for _ in range(3)] if compute_susceptibility else []
            b_prev = 0.0
            for ti_ord in order:
                ti = int(ti_ord)
                db = float(betas[ti]) - b_prev
                psi_cur, ell_cur, etas = _chebyshev_cool_step_py(
                    h_mv, m_mvs, c_center, a_hw, db, v_def_opt, psi_cur, ell_cur, bool(compute_susceptibility), etas
                )
                b_prev = float(betas[ti])
                log_z_q_s[s_i, ti] = 2.0 * ell_cur
                h_psi = np.asarray(h_mv(psi_cur), dtype=np.complex128)
                e1 = float(np.real(np.vdot(psi_cur, h_psi)))
                e1_q_s[s_i, ti] = e1
                var_q_s[s_i, ti] = max(0.0, float(np.linalg.norm(h_psi - e1 * psi_cur) ** 2))
                for a in range(3):
                    m_psi = np.asarray(m_mvs[a](psi_cur), dtype=np.complex128)
                    m_q_s[s_i, ti, a] = float(np.real(np.vdot(psi_cur, m_psi)))
                    if compute_susceptibility:
                        for b in range(3):
                            kubo_q_s[s_i, ti, 3 * a + b] = 2.0 * float(np.real(np.vdot(etas[b], m_psi)))
                for oi, fn_o in enumerate(obs_evals):
                    cust_q_s[s_i, ti, oi] = float(fn_o(psi_cur))

        if do_mtpq:
            psi_k = psi0.copy()
            lg2k = math.log(float(dim_q))
            ek_h: List[float] = []
            vk_h: List[float] = []
            nuk_h: List[float] = []
            lg_h: List[float] = []
            t_tr: List[float] = []
            u_tr: List[float] = []
            v_tr: List[float] = []
            for k in range(k_mtpq + 1):
                wk = _proj_q(h_mv(psi_k))
                ek = float(np.real(np.vdot(psi_k, wk)))
                vk = max(0.0, float(np.linalg.norm(wk - ek * psi_k) ** 2))
                dt = max(1.0e-12, e_top - ek)
                ek_h.append(ek)
                vk_h.append(vk)
                lg_h.append(lg2k)
                if k >= 1:
                    t_tr.append((dt / (2.0 * float(k))) / KB_MEV_PER_K)
                    u_tr.append(ek / float(n_sites))
                    v_tr.append(vk)
                if k == k_mtpq:
                    nuk_h.append(dt)
                    break
                wk_nxt = _proj_q(e_top * psi_k - wk)
                nu = max(1.0e-300, float(np.linalg.norm(wk_nxt)))
                nuk_h.append(nu)
                psi_k = wk_nxt / nu
                lg2k += 2.0 * math.log(nu)

            mt_t_hist_all.append(np.asarray(t_tr, dtype=np.float64))
            mt_u_hist_all.append(np.asarray(u_tr, dtype=np.float64))
            mt_v_hist_all.append(np.asarray(v_tr, dtype=np.float64))

            m_tot = 2 * k_mtpq + 1
            eref = min(ek_h) - 1.0e-6
            dtop = e_top - eref
            lgm = np.zeros(m_tot, dtype=np.float64)
            etm = np.zeros(m_tot, dtype=np.float64)
            e2m = np.zeros(m_tot, dtype=np.float64)
            lfact = np.zeros(m_tot, dtype=np.float64)
            if m_tot > 1:
                lfact[1:] = np.cumsum(np.log(np.arange(1, m_tot, dtype=np.float64)))
            for k in range(k_mtpq + 1):
                ek = ek_h[k]
                vk = vk_h[k]
                dt = max(1.0e-14, e_top - ek)
                et = max(0.0, ek - eref)
                lgm[2 * k] = lg_h[k]
                etm[2 * k] = et
                e2m[2 * k] = et * et + vk
                if k < k_mtpq:
                    nu = nuk_h[k]
                    etn = max(0.0, ek_h[k + 1] - eref)
                    lgm[2 * k + 1] = lg_h[k] + math.log(dt)
                    h1c = (et * dt - vk) / nu
                    e1o = max(0.0, et - vk / dt)
                    e2o = max(e1o * e1o, (nu / dt) * (dtop * h1c - nu * etn))
                    etm[2 * k + 1] = e1o
                    e2m[2 * k + 1] = e2o
            m_idx_arr = np.arange(m_tot, dtype=np.float64)
            for ti in range(n_t):
                bv = float(betas[ti])
                lw = m_idx_arr * math.log(bv) - lfact + lgm
                mlw = float(np.max(lw))
                wm = np.exp(lw - mlw)
                sw = max(1.0e-300, float(np.sum(wm)))
                em = float(np.sum(wm * etm)) / sw
                vm = max(0.0, float(np.sum(wm * e2m)) / sw - em * em)
                mt_log_z_q_s[s_i, ti] = -bv * e_top + mlw + math.log(sw)
                mt_e1_q_s[s_i, ti] = eref + em
                mt_var_q_s[s_i, ti] = vm

    # Deterministic deflated P block
    log_z_p = np.full(n_t, -1.0e300, dtype=np.float64)
    e1_p = np.zeros(n_t, dtype=np.float64)
    var_p = np.zeros(n_t, dtype=np.float64)
    m_p = np.zeros((n_t, 3), dtype=np.float64)
    kubo_p = np.zeros((n_t, 9), dtype=np.float64)
    cust_p = np.zeros((n_t, n_obs), dtype=np.float64)

    if k_def > 0:
        e0_p = float(ew_low[0])
        ew_p_rel = ew_low - e0_p
        mp_vecs = [np.column_stack([m_mvs[a](v_low[:, n]) for n in range(k_def)]) for a in range(3)]
        m_pp = [v_low.conj().T @ mp_vecs[a] for a in range(3)]
        cust_diag_p = np.zeros((k_def, n_obs), dtype=np.float64)
        for oi, fn_o in enumerate(obs_evals):
            for n in range(k_def):
                cust_diag_p[n, oi] = float(fn_o(v_low[:, n]))

        i_pq_rel = np.zeros((n_t, 3, 3), dtype=np.float64)
        if do_ctpq and compute_susceptibility:
            for n_idx in range(k_def):
                en_rel = float(ew_p_rel[n_idx])
                for b in range(3):
                    v_nb_q = _proj_q(mp_vecs[b][:, n_idx])
                    norm_nb, ew_nb_raw, q_nb, u_nb = _lanczos_ritz_decomposition(h_mv, v_nb_q, 36, v_deflate=v_def_opt)
                    if ew_nb_raw.size == 0 or norm_nb <= 1.0e-14:
                        continue
                    ew_nb_rel = np.maximum(0.0, ew_nb_raw - e0_p)
                    u0_nb = u_nb[0, :]
                    e_min_pq = np.minimum(en_rel, ew_nb_rel)
                    abs_de_pq = np.abs(ew_nb_rel - en_rel)
                    w_pq_a = [
                        norm_nb * u0_nb * np.real((mp_vecs[a][:, n_idx].conj().T @ q_nb) @ u_nb)
                        for a in range(3)
                    ]
                    for ti, bv in enumerate(betas):
                        kern_pq = np.exp(-bv * e_min_pq) * bv * _expm1c(-bv * abs_de_pq)
                        for a in range(3):
                            i_pq_rel[ti, a, b] += float(np.sum(kern_pq * w_pq_a[a]))

        e_min_pp = np.minimum(ew_p_rel[:, None], ew_p_rel[None, :])
        abs_de_pp = np.abs(ew_p_rel[None, :] - ew_p_rel[:, None])
        s_pp = np.empty((3, 3, k_def, k_def), dtype=np.float64)
        for a in range(3):
            for b in range(a, 3):
                pr = np.real(m_pp[a] * m_pp[b].T)
                s_pp[a, b] = pr
                s_pp[b, a] = pr

        for ti, bv in enumerate(betas):
            bp = np.exp(-bv * ew_p_rel)
            zp = max(1.0e-300, float(np.sum(bp)))
            pp = bp / zp
            log_z_p[ti] = -bv * e0_p + math.log(zp)
            em = float(np.sum(pp * ew_p_rel))
            e1_p[ti] = e0_p + em
            var_p[ti] = float(np.sum(pp * ((ew_p_rel - em) ** 2)))
            for a in range(3):
                m_p[ti, a] = float(np.sum(pp * np.real(np.diag(m_pp[a]))))
            for oi in range(n_obs):
                cust_p[ti, oi] = float(np.sum(pp * cust_diag_p[:, oi]))
            if do_ctpq and compute_susceptibility:
                kern_pp = (np.exp(-bv * e_min_pp) / zp) * bv * _expm1c(-bv * abs_de_pp)
                k_tot_p = np.einsum("nm,abnm->ab", kern_pp, s_pp) + (i_pq_rel[ti] + i_pq_rel[ti].T) / zp
                kubo_p[ti] = k_tot_p.reshape(9)

    u_c = ue_c = cv_c = cve_c = s_c = se_c = None
    mag_c = mage_c = chi_c = chie_c = chi_iso_c = chi_isoe_c = None
    cust_mean_out: Dict[str, np.ndarray] = {}
    cust_err_out: Dict[str, np.ndarray] = {}

    if do_ctpq:
        log_scale = np.maximum(log_z_p, np.max(log_z_q_s, axis=0))
        log_scale = np.where(log_scale > -1.0e290, log_scale, 0.0)
        e_anchor = e1_p.copy() if k_def > 0 else np.mean(e1_q_s, axis=0)

        packed: List[np.ndarray] = []
        for s_i in range(r_samples):
            arr = np.zeros((n_t, 15 + n_obs), dtype=np.float64)
            wp = np.where((k_def > 0) & ((log_z_p - log_scale) > -700.0), np.exp(np.maximum(-700.0, log_z_p - log_scale)), 0.0)
            wq = np.where((log_z_q_s[s_i] - log_scale) > -700.0, np.exp(np.maximum(-700.0, log_z_q_s[s_i] - log_scale)), 0.0)
            dep = e1_p - e_anchor
            deq = e1_q_s[s_i] - e_anchor
            arr[:, 0] = wp + wq
            arr[:, 1] = wp * dep + wq * deq
            arr[:, 2] = wp * (var_p + dep * dep) + wq * (var_q_s[s_i] + deq * deq)
            arr[:, 3:6] = wp[:, None] * m_p + wq[:, None] * m_q_s[s_i]
            if compute_susceptibility:
                arr[:, 6:15] = wp[:, None] * kubo_p + wq[:, None] * kubo_q_s[s_i]
            if n_obs > 0:
                arr[:, 15:] = wp[:, None] * cust_p + wq[:, None] * cust_q_s[s_i]
            packed.append(arr)

        def _est_c(mean_arr: np.ndarray) -> np.ndarray:
            out_o = np.zeros((n_t, 16 + n_obs), dtype=np.float64)
            z_sc = np.maximum(mean_arr[:, 0], 1.0e-300)
            de_m = mean_arr[:, 1] / z_sc
            e_tot = e_anchor + de_m
            var_e = np.maximum(0.0, mean_arr[:, 2] / z_sc - de_m * de_m)
            ln_z = log_scale + np.log(z_sc)
            out_o[:, 0] = e_tot / float(n_sites)
            out_o[:, 1] = (R_GAS_J_PER_MOL_K / float(n_sites)) * (betas * betas * var_e)
            out_o[:, 2] = (R_GAS_J_PER_MOL_K / float(n_sites)) * (ln_z + betas * e_tot)
            m_tot = mean_arr[:, 3:6] / z_sc[:, None]
            out_o[:, 3:6] = (m_tot / float(n_sites)) + mu_vv_per_site[None, :]
            if compute_susceptibility:
                kraw = (mean_arr[:, 6:15] / z_sc[:, None]).reshape(n_t, 3, 3)
                disc = betas[:, None, None] * (m_tot[:, :, None] * m_tot[:, None, :])
                chi_s = (kraw - disc) / float(n_sites)
                chi_m = CHI_ION_MEV_TO_EMU_PER_MOL * 0.5 * (chi_s + np.swapaxes(chi_s, 1, 2)) + vv_molar[None, :, :]
                out_o[:, 6:15] = chi_m.reshape(n_t, 9)
                out_o[:, 15] = (chi_m[:, 0, 0] + chi_m[:, 1, 1] + chi_m[:, 2, 2]) / 3.0
            else:
                out_o[:, 6:16] = np.nan
            if n_obs > 0:
                out_o[:, 16:] = mean_arr[:, 15:] / z_sc[:, None]
            return out_o

        est, err = _jackknife_mean_and_se(packed, _est_c)
        if not compute_susceptibility:
            est[:, 6:16] = np.nan
            err[:, 6:16] = np.nan
        u_c, ue_c = est[:, 0], err[:, 0]
        cv_c, cve_c = est[:, 1], err[:, 1]
        s_c, se_c = est[:, 2], err[:, 2]
        mag_c, mage_c = est[:, 3:6], err[:, 3:6]
        chi_c, chie_c = est[:, 6:15].reshape(n_t, 3, 3), err[:, 6:15].reshape(n_t, 3, 3)
        chi_iso_c, chi_isoe_c = est[:, 15], err[:, 15]
        for oi, nm in enumerate(obs_names):
            cust_mean_out[nm] = est[:, 16 + oi].copy()
            cust_err_out[nm] = err[:, 16 + oi].copy()

    mt_steps_arr = mt_tk_arr = mt_uk_arr = mt_vk_arr = None
    mt_u = mt_ue = mt_cv = mt_cve = mt_s = mt_se = None
    if do_mtpq:
        if mt_t_hist_all:
            min_len = min(a.size for a in mt_t_hist_all)
            mt_steps_arr = np.arange(1, min_len + 1, dtype=np.float64)
            mt_tk_arr = np.mean(np.stack([a[:min_len] for a in mt_t_hist_all], axis=0), axis=0)
            mt_uk_arr = np.mean(np.stack([a[:min_len] for a in mt_u_hist_all], axis=0), axis=0)
            mt_vk_arr = np.mean(np.stack([a[:min_len] for a in mt_v_hist_all], axis=0), axis=0)

        lsm = np.maximum(log_z_p, np.max(mt_log_z_q_s, axis=0))
        lsm = np.where(lsm > -1.0e290, lsm, 0.0)
        eam = e1_p.copy() if k_def > 0 else np.mean(mt_e1_q_s, axis=0)
        packed_m = []
        for s_i in range(r_samples):
            arr = np.zeros((n_t, 3), dtype=np.float64)
            wp = np.where((k_def > 0) & ((log_z_p - lsm) > -700.0), np.exp(np.maximum(-700.0, log_z_p - lsm)), 0.0)
            wq = np.where((mt_log_z_q_s[s_i] - lsm) > -700.0, np.exp(np.maximum(-700.0, mt_log_z_q_s[s_i] - lsm)), 0.0)
            dep = e1_p - eam
            deq = mt_e1_q_s[s_i] - eam
            arr[:, 0] = wp + wq
            arr[:, 1] = wp * dep + wq * deq
            arr[:, 2] = wp * (var_p + dep * dep) + wq * (mt_var_q_s[s_i] + deq * deq)
            packed_m.append(arr)

        def _est_m(mean_arr: np.ndarray) -> np.ndarray:
            oo = np.zeros((n_t, 3), dtype=np.float64)
            zs = np.maximum(mean_arr[:, 0], 1.0e-300)
            dm = mean_arr[:, 1] / zs
            et = eam + dm
            ve = np.maximum(0.0, mean_arr[:, 2] / zs - dm * dm)
            oo[:, 0] = et / float(n_sites)
            oo[:, 1] = (R_GAS_J_PER_MOL_K / float(n_sites)) * (betas * betas * ve)
            oo[:, 2] = (R_GAS_J_PER_MOL_K / float(n_sites)) * (lsm + np.log(zs) + betas * et)
            return oo

        est_m, err_m = _jackknife_mean_and_se(packed_m, _est_m)
        mt_u, mt_ue = est_m[:, 0], err_m[:, 0]
        mt_cv, mt_cve = est_m[:, 1], err_m[:, 1]
        mt_s, mt_se = est_m[:, 2], err_m[:, 2]

        if not do_ctpq:
            u_c, ue_c = mt_u, mt_ue
            cv_c, cve_c = mt_cv, mt_cve
            s_c, se_c = mt_s, mt_se
            mag_c = np.full((n_t, 3), np.nan, dtype=np.float64)
            mage_c = np.full((n_t, 3), np.nan, dtype=np.float64)
            chi_c = np.full((n_t, 3, 3), np.nan, dtype=np.float64)
            chie_c = np.full((n_t, 3, 3), np.nan, dtype=np.float64)
            chi_iso_c = np.full(n_t, np.nan, dtype=np.float64)
            chi_isoe_c = np.full(n_t, np.nan, dtype=np.float64)
            for nm in obs_names:
                cust_mean_out[nm] = np.full(n_t, np.nan, dtype=np.float64)
                cust_err_out[nm] = np.full(n_t, np.nan, dtype=np.float64)

    audit = _build_ensemble_audit(
        temps,
        u_c if do_ctpq else None,
        ue_c if do_ctpq else None,
        cv_c if do_ctpq else None,
        cve_c if do_ctpq else None,
        mt_u,
        mt_ue,
        mt_cv,
        mt_cve,
        mt_tk_arr,
        mt_uk_arr,
        n_sites,
    )

    assert u_c is not None and ue_c is not None and cv_c is not None and cve_c is not None
    assert s_c is not None and se_c is not None and mag_c is not None and mage_c is not None
    assert chi_c is not None and chie_c is not None and chi_iso_c is not None and chi_isoe_c is not None

    return TPQResult(
        method_used=ens,
        backend_used="python",
        hilbert_dim=dim,
        num_sites=n_sites,
        n_samples=r_samples,
        n_deflated=k_def,
        temperatures_K=temps,
        internal_energy_per_site_meV=u_c,
        internal_energy_err_meV=ue_c,
        specific_heat_J_per_mol_K=cv_c,
        specific_heat_err_J_per_mol_K=cve_c,
        entropy_J_per_mol_K=s_c,
        entropy_err_J_per_mol_K=se_c,
        magnetization_per_site_muB=mag_c,
        magnetization_err_muB=mage_c,
        chi_kubo_tensor_emu_per_mol=chi_c,
        chi_kubo_tensor_err_emu_per_mol=chie_c,
        chi_iso_emu_per_mol=chi_iso_c,
        chi_iso_err_emu_per_mol=chi_isoe_c,
        van_vleck_chi_added_emu_per_mol=vv_molar,
        custom_observables_mean=cust_mean_out,
        custom_observables_err=cust_err_out,
        mtpq_steps=mt_steps_arr,
        mtpq_temperature_K=mt_tk_arr,
        mtpq_energy_per_site_meV=mt_uk_arr,
        mtpq_energy_variance_meV2=mt_vk_arr,
        mtpq_canonical_u_per_site_meV=mt_u,
        mtpq_canonical_u_err_meV=mt_ue,
        mtpq_canonical_cv_J_mol_K=mt_cv,
        mtpq_canonical_cv_err_J_mol_K=mt_cve,
        mtpq_canonical_s_J_mol_K=mt_s,
        mtpq_canonical_s_err_J_mol_K=mt_se,
        ensemble_equivalence_audit=audit,
        elapsed_s=time.perf_counter() - t0,
    )


# ============================================================================
# 3. Canonical-Doping Correlated Fermion `TPQ` (`FermionTPQResult`, `run_fermion_tpq_thermodynamics`)
# ============================================================================


@dataclass
class FermionTPQResult:
    """
    Canonical `(N_up, N_down)` correlated fermion finite-temperature TPQ profiles including
    double occupancy `d(T)`, spin-bond correlations `<S_u . S_v>_T`, and ensemble-1RDM-Wick-subtracted
    connected superconducting pair correlations `P^{conn}(T)` (`P^{conn}(T) == 0` at `U = V = J = 0`).
    """

    method_used: str
    backend_used: str
    n_orbitals: int
    n_up: int
    n_down: int
    sector_dimension: int
    n_samples: int
    n_deflated: int
    temperatures_K: np.ndarray
    internal_energy_per_orbital_meV: np.ndarray
    internal_energy_err_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    specific_heat_err_J_per_mol_K: np.ndarray
    canonical_entropy_J_per_mol_K: np.ndarray
    canonical_entropy_err_J_per_mol_K: np.ndarray
    double_occupancy: np.ndarray
    double_occupancy_err: np.ndarray
    orbital_density: np.ndarray
    orbital_density_err: np.ndarray
    spin_probe_bonds: List[Tuple[int, int]]
    spin_bond_corr: np.ndarray
    spin_bond_corr_err: np.ndarray
    pair_probe_labels: List[str]
    pair_probe_quads: List[Tuple[int, int, int, int]]
    pair_singlet_raw: np.ndarray
    pair_singlet_conn: np.ndarray
    pair_singlet_conn_err: np.ndarray
    pair_onsite_swave_nonlocal_sum: np.ndarray
    pair_onsite_swave_nonlocal_err: np.ndarray
    mtpq_canonical_u_per_orbital_meV: np.ndarray | None = None
    mtpq_canonical_cv_J_mol_K: np.ndarray | None = None
    mtpq_canonical_s_J_mol_K: np.ndarray | None = None
    orbitals_per_site: int = 1
    n_physical_sites: int = 0
    specific_heat_J_per_mol_site_K: np.ndarray | None = None
    specific_heat_over_T_mJ_per_mol_site_K2: np.ndarray | None = None
    canonical_entropy_J_per_mol_site_K: np.ndarray | None = None
    elapsed_s: float = 0.0

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method_used": self.method_used,
            "backend_used": self.backend_used,
            "n_orbitals": int(self.n_orbitals),
            "n_up": int(self.n_up),
            "n_down": int(self.n_down),
            "sector_dimension": int(self.sector_dimension),
            "n_samples": int(self.n_samples),
            "temperatures_K": self.temperatures_K.tolist(),
            "internal_energy_per_orbital_meV": self.internal_energy_per_orbital_meV.tolist(),
            "specific_heat_J_per_mol_K": self.specific_heat_J_per_mol_K.tolist(),
            "canonical_entropy_J_per_mol_K": self.canonical_entropy_J_per_mol_K.tolist(),
            "double_occupancy": self.double_occupancy.tolist(),
            "pair_onsite_swave_nonlocal_sum": self.pair_onsite_swave_nonlocal_sum.tolist(),
            "pair_probes": {
                lbl: self.pair_singlet_conn[:, idx].tolist()
                for idx, lbl in enumerate(self.pair_probe_labels)
            },
            "elapsed_s": float(self.elapsed_s),
        }


def _resolve_fermion_model_and_perm(model: Any) -> Tuple[Any, np.ndarray | None]:
    """
    Resolves `SpinModelSpec` wrappers to concrete fermion model instances and extracts any non-identity
    user-to-internal orbital map `orig_to_mps` (`internal_idx = orig_to_mps[user_idx]`, `-1` for a removed site).
    """
    if isinstance(model, SpinModelSpec):
        if model.family in ("hubbard_1d", "hubbard_2d"):
            resolved = model.to_fermionic_model()
        elif model.family == "multilayer_hubbard_2d":
            resolved = model.to_multilayer_hubbard_model()
        elif getattr(model, "is_custom_fermion_lattice", False):
            resolved = model.to_fermion_graph()
        else:
            raise ValueError(f"Unsupported fermion SpinModelSpec family {model.family!r} for Fermion TPQ.")
    else:
        resolved = model

    removed = sorted({int(v) for v in (getattr(resolved, "vacancy_sites", ()) or ())})
    if removed:
        o2m = np.full(int(resolved.n_sites), -1, dtype=np.int64)
        kept = np.setdiff1d(np.arange(o2m.size), removed)
        o2m[kept] = np.arange(kept.size)
        return resolved, o2m

    o2m_raw = getattr(resolved, "orig_to_mps", None)
    n_orb_attr = getattr(resolved, "n_orbitals", getattr(resolved, "n_sites", None))
    if o2m_raw is not None and n_orb_attr is not None:
        o2m = np.asarray(o2m_raw, dtype=np.int64).reshape(-1)
        n_o = int(n_orb_attr)
        if o2m.size == n_o and not np.array_equal(o2m, np.arange(n_o, dtype=np.int64)):
            return resolved, o2m
    return resolved, None


def _check_probe_orbitals(name: str, probes: Sequence[Sequence[int]], n_orb: int, orig_to_mps: np.ndarray | None) -> None:
    """Refuses a probe on an orbital that does not exist or that was removed (`vacancy_sites`)."""
    n_user = int(n_orb) if orig_to_mps is None else int(orig_to_mps.size)
    for probe in probes:
        if not all(0 <= int(i) < n_user for i in probe):
            raise ValueError(f"{name} entry {tuple(probe)} out of range for n_orbitals={n_user}.")
        if orig_to_mps is not None and any(int(orig_to_mps[int(i)]) < 0 for i in probe):
            raise ValueError(f"{name} entry {tuple(probe)} contains a removed site (vacancy_sites).")


def _to_user_orbitals(values: np.ndarray, orig_to_mps: np.ndarray | None, n_axes: int = 1) -> np.ndarray:
    """Reorders the last `n_axes` axes from the solver's orbitals to the user's; a removed site gets 0."""
    out = np.asarray(values, dtype=np.float64)
    if orig_to_mps is None:
        return out
    for axis in range(out.ndim - n_axes, out.ndim):
        out = np.take(out, np.maximum(orig_to_mps, 0), axis=axis)
        out[(slice(None),) * axis + (orig_to_mps < 0,)] = 0.0
    return out


def _extract_fermion_sector_inputs(
    model: Any,
    energy_scale_meV: float,
) -> Tuple[
    int,
    int,
    int,
    List[Tuple[int, int, complex, complex]],
    List[float],
    List[float],
    List[Tuple[int, int, float]],
    List[Tuple[int, int, float]],
    List[Tuple[int, int, float]],
    float,
    List[Tuple[int, int]],
    List[str],
    List[Tuple[int, int, int, int]],
]:
    scale = float(energy_scale_meV)
    if isinstance(model, SpinModelSpec):
        if model.family in ("hubbard_1d", "hubbard_2d"):
            model = model.to_fermionic_model()
        elif model.family == "multilayer_hubbard_2d":
            model = model.to_multilayer_hubbard_model()
        elif getattr(model, "is_custom_fermion_lattice", False):
            model = model.to_fermion_graph()
        else:
            raise ValueError(f"Unsupported fermion SpinModelSpec family {model.family!r} for Fermion TPQ.")

    if isinstance(model, FermionicLatticeModel):
        if not model.spinful:
            raise ValueError("run_fermion_tpq_thermodynamics requires a spinful (N_up, N_down) model.")
        # A removed site holds no electron: its bonds and its orbital are left out and the others are renumbered.
        # The probes and their labels keep the numbers of the model; the caller maps them.
        removed = {int(v) for v in model.vacancy_sites}
        new_index = {old: new for new, old in enumerate(i for i in range(int(model.n_sites)) if i not in removed)}

        def remaining(bonds: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
            return [(int(u), int(v)) for u, v in bonds if int(u) in new_index and int(v) in new_index]

        n_orb = len(new_index)
        hops: List[Tuple[int, int, complex, complex]] = []
        v_bonds: List[Tuple[int, int, float]] = []
        if model.is_2d:
            for u, v in remaining(model.leg_bonds()):
                hops.append((new_index[u], new_index[v], complex(scale * model.t), complex(scale * model.t)))
                if abs(model.V) > 1.0e-15:
                    v_bonds.append((new_index[u], new_index[v], scale * model.V))
            for u, v in remaining(model.rung_bonds()):
                hops.append((new_index[u], new_index[v], complex(scale * model.t_perp), complex(scale * model.t_perp)))
                if abs(model.V) > 1.0e-15:
                    v_bonds.append((new_index[u], new_index[v], scale * model.V))
        else:
            for u, v in remaining(model.nn_bonds()):
                hops.append((new_index[u], new_index[v], complex(scale * model.t), complex(scale * model.t)))
                if abs(model.V) > 1.0e-15:
                    v_bonds.append((new_index[u], new_index[v], scale * model.V))
        for u, v in remaining(model.nnn_bonds()):
            if abs(model.t_prime) > 1.0e-15:
                hops.append((new_index[u], new_index[v], complex(scale * model.t_prime), complex(scale * model.t_prime)))
            if abs(model.V_prime) > 1.0e-15:
                v_bonds.append((new_index[u], new_index[v], scale * model.V_prime))
        u_vec = [scale * model.U] * n_orb
        eps_vec = [0.0] * n_orb
        if model.impurity_site is not None and int(model.impurity_site) in new_index:
            eps_vec[new_index[int(model.impurity_site)]] += scale * model.V_imp

        spin_probes: List[Tuple[int, int]] = []
        pair_labels: List[str] = []
        pair_quads: List[Tuple[int, int, int, int]] = []
        if model.is_2d:
            rungs = remaining(model.rung_bonds())
            legs = remaining(model.leg_bonds())
            spin_probes.extend(rungs[:4])
            spin_probes.extend(legs[:4])
            # Non-overlapping rung-rung and rung-leg singlet pair probes
            for idx_r in range(len(rungs)):
                for idx_r2 in range(idx_r + 1, len(rungs)):
                    a, b = rungs[idx_r]
                    c, d = rungs[idx_r2]
                    if len({a, b, c, d}) == 4:
                        pair_labels.append(f"rung({a},{b})_rung({c},{d})")
                        pair_quads.append((a, b, c, d))
            for (a, b) in rungs[:2]:
                for (c, d) in legs:
                    if len({a, b, c, d}) == 4:
                        pair_labels.append(f"rung({a},{b})_leg({c},{d})")
                        pair_quads.append((a, b, c, d))
        else:
            nns = remaining(model.nn_bonds())
            spin_probes.extend(nns[:4])
            for i in range(len(nns)):
                for j in range(i + 1, len(nns)):
                    a, b = nns[i]
                    c, d = nns[j]
                    if len({a, b, c, d}) == 4:
                        pair_labels.append(f"bond({a},{b})_bond({c},{d})")
                        pair_quads.append((a, b, c, d))

        return (
            n_orb,
            int(model.n_up),
            int(model.n_down),
            hops,
            u_vec,
            eps_vec,
            v_bonds,
            [],
            [],
            scale * float(model.hz),
            spin_probes,
            pair_labels,
            pair_quads,
        )

    if isinstance(model, MultilayerHubbardModel):
        n_orb = int(model.n_sites)
        hops = []
        v_bonds = []
        j_bonds: List[Tuple[int, int, float]] = []
        for a, b, _ell, _ax in model.intralayer_nn_bonds():
            if abs(model.t) > 1.0e-15:
                hops.append((a, b, complex(scale * model.t), complex(scale * model.t)))
            if abs(model.V_intra) > 1.0e-15:
                v_bonds.append((a, b, scale * model.V_intra))
        for a, b, _ell in model.intralayer_nnn_bonds():
            if abs(model.t_prime) > 1.0e-15:
                hops.append((a, b, complex(scale * model.t_prime), complex(scale * model.t_prime)))
        v_rungs = model.interlayer_vertical_rungs()
        for a, b, _x, _y, _ell in v_rungs:
            if abs(model.t_perp) > 1.0e-15:
                hops.append((a, b, complex(scale * model.t_perp), complex(scale * model.t_perp)))
            if abs(model.V_perp) > 1.0e-15:
                v_bonds.append((a, b, scale * model.V_perp))
            if abs(model.J_perp) > 1.0e-15:
                j_bonds.append((a, b, scale * model.J_perp))

        u_vec = [scale * model.U] * n_orb
        eps_vec = [
            scale * float(model.layer_potentials[s % model.n_layers])
            for s in range(n_orb)
        ]
        lf_vec = [
            scale * float(model.layer_fields[s % model.n_layers])
            for s in range(n_orb)
        ]
        hz_tot = scale * float(model.hz)
        if all(abs(x - lf_vec[0]) <= 1.0e-14 for x in lf_vec):
            hz_tot += lf_vec[0]
            hz_site_vec = [0.0] * n_orb
        else:
            hz_site_vec = lf_vec
        spin_probes = [(a, b) for a, b, _, _, _ in v_rungs[:4]]
        in_nn = [(a, b) for a, b, _, _ in model.intralayer_nn_bonds()[:4]]
        spin_probes.extend(in_nn)
        pair_labels = []
        pair_quads = []
        for i in range(len(v_rungs)):
            for j in range(i + 1, len(v_rungs)):
                a, b = v_rungs[i][0], v_rungs[i][1]
                c, d = v_rungs[j][0], v_rungs[j][1]
                if len({a, b, c, d}) == 4:
                    pair_labels.append(f"interlayer({a},{b})_({c},{d})")
                    pair_quads.append((a, b, c, d))
        return (
            n_orb,
            int(model.n_up),
            int(model.n_down),
            hops,
            u_vec,
            eps_vec,
            v_bonds,
            j_bonds,
            [],
            hz_tot,
            spin_probes,
            pair_labels,
            pair_quads,
            hz_site_vec,
        )

    if hasattr(model, "n_orbitals") and hasattr(model, "hop_bonds") and hasattr(model, "U_onsite"):
        if not getattr(model, "spinful", True):
            raise ValueError("run_fermion_tpq_thermodynamics requires spinful=True.")
        n_orb = int(model.n_orbitals)
        hops = [
            (int(u), int(v), complex(scale * tu), complex(scale * td))
            for u, v, tu, td in model.hop_bonds
        ]
        u_vec = [scale * float(x) for x in model.U_onsite]
        eps_vec = [scale * float(x) for x in model.onsite_potentials]
        v_bonds = [(int(u), int(v), scale * float(c)) for u, v, c in model.density_bonds]
        j_bonds = [(int(u), int(v), scale * float(c)) for u, v, c in model.exchange_bonds]
        p_bonds = [(int(u), int(v), scale * float(c)) for u, v, c in model.pair_hopping_bonds]
        m2o_raw = getattr(model, "mps_to_orig", None)
        if m2o_raw is not None and len(m2o_raw) == n_orb:
            hb_pairs = [(int(m2o_raw[int(u)]), int(m2o_raw[int(v)])) for u, v, _, _ in model.hop_bonds[:6]]
        else:
            hb_pairs = [(int(u), int(v)) for u, v, _, _ in model.hop_bonds[:6]]
        pair_labels = []
        pair_quads = []
        for i in range(len(hb_pairs)):
            for j in range(i + 1, len(hb_pairs)):
                a, b = hb_pairs[i]
                c, d = hb_pairs[j]
                if len({a, b, c, d}) == 4:
                    pair_labels.append(f"bond({a},{b})_({c},{d})")
                    pair_quads.append((a, b, c, d))
        return (
            n_orb,
            int(model.n_up),
            int(model.n_down),
            hops,
            u_vec,
            eps_vec,
            v_bonds,
            j_bonds,
            p_bonds,
            scale * float(model.hz),
            hb_pairs[:4],
            pair_labels[:12],
            pair_quads[:12],
        )

    raise TypeError(f"Unsupported fermion model type {type(model).__name__} for run_fermion_tpq_thermodynamics.")


def _run_fermion_sector_tpq_python(
    n_orb: int,
    n_up: int,
    n_dn: int,
    hops: Sequence[Tuple[int, int, complex, complex]],
    u_vec: Sequence[float],
    eps_vec: Sequence[float],
    v_bonds: Sequence[Tuple[int, int, float]],
    j_bonds: Sequence[Tuple[int, int, float]],
    p_bonds: Sequence[Tuple[int, int, float]],
    hz: float,
    spin_probes: Sequence[Tuple[int, int]],
    pair_quads: Sequence[Tuple[int, int, int, int]],
    temps: np.ndarray,
    ens: str,
    use_exact: bool,
    n_samples: int,
    n_deflate: int,
    mtpq_max_steps: int,
    seed: int,
    hz_site_vec: Sequence[float] | None = None,
) -> Dict[str, Any]:
    """Pure-NumPy canonical `(N_up, N_dn)` Kronecker fermion reference engine (`use_cpp=False`)."""
    from itertools import combinations

    def _build_basis(k_p: int) -> Tuple[List[int], Dict[int, int], np.ndarray]:
        if k_p == 0:
            return [0], {0: 0}, np.zeros((1, n_orb), dtype=np.float64)
        masks = [sum(1 << idx for idx in comb) for comb in combinations(range(n_orb), k_p)]
        lut = {m: i for i, m in enumerate(masks)}
        occ = np.array([[(m >> o) & 1 for o in range(n_orb)] for m in masks], dtype=np.float64)
        return masks, lut, occ

    def _f_sgn(mask: int, dst: int, src: int) -> float:
        lo, hi = (dst, src) if dst < src else (src, dst)
        if hi - lo <= 1:
            return 1.0
        btw = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
        return -1.0 if ((mask & btw).bit_count() & 1) else 1.0

    m_up, lut_up, occ_up = _build_basis(n_up)
    m_dn, lut_dn, occ_dn = _build_basis(n_dn)
    du, dd = len(m_up), len(m_dn)
    dim = du * dd

    def _hop_1p(masks: List[int], lut: Dict[int, int], dst_o: int, src_o: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        srcs, dsts, sgns = [], [], []
        for c, m in enumerate(masks):
            if ((m >> src_o) & 1) and not ((m >> dst_o) & 1):
                srcs.append(c)
                dsts.append(lut[m ^ (1 << src_o) ^ (1 << dst_o)])
                sgns.append(_f_sgn(m, dst_o, src_o))
        return np.asarray(srcs, dtype=np.int32), np.asarray(dsts, dtype=np.int32), np.asarray(sgns, dtype=np.float64)

    hops_1p_u = {(i, j): _hop_1p(m_up, lut_up, i, j) for i in range(n_orb) for j in range(n_orb) if i != j}
    hops_1p_d = {(i, j): _hop_1p(m_dn, lut_dn, i, j) for i in range(n_orb) for j in range(n_orb) if i != j}

    eps_arr = np.asarray(eps_vec, dtype=np.float64)
    u_arr = np.asarray(u_vec, dtype=np.float64)
    hz_loc = (
        np.asarray(hz_site_vec, dtype=np.float64)
        if hz_site_vec is not None
        else np.zeros(n_orb, dtype=np.float64)
    )
    d1_u = occ_up @ (eps_arr - 0.5 * (hz + hz_loc))
    d1_d = occ_dn @ (eps_arr + 0.5 * (hz + hz_loc))
    diag_2p = d1_u[:, None] + d1_d[None, :] + (occ_up * u_arr[None, :]) @ occ_dn.T
    for u, v, vc in v_bonds:
        nu_m = occ_up[:, u][:, None] + occ_dn[:, u][None, :]
        nv_m = occ_up[:, v][:, None] + occ_dn[:, v][None, :]
        diag_2p = diag_2p + vc * nu_m * nv_m
    for u, v, jc in j_bonds:
        szu = 0.5 * (occ_up[:, u][:, None] - occ_dn[:, u][None, :])
        szv = 0.5 * (occ_up[:, v][:, None] - occ_dn[:, v][None, :])
        diag_2p = diag_2p + jc * szu * szv

    h1_up = np.zeros((du, du), dtype=np.complex128)
    h1_dn = np.zeros((dd, dd), dtype=np.complex128)
    for u, v, tu, td in hops:
        if u == v:
            continue
        su, du_i, sgn_u = hops_1p_u[(u, v)]
        if su.size > 0 and abs(tu) > 1.0e-15:
            h1_up[du_i, su] -= tu * sgn_u
            h1_up[su, du_i] -= np.conj(tu) * sgn_u
        sd, dd_i, sgn_d = hops_1p_d[(u, v)]
        if sd.size > 0 and abs(td) > 1.0e-15:
            h1_dn[dd_i, sd] -= td * sgn_d
            h1_dn[sd, dd_i] -= np.conj(td) * sgn_d

    def h_mv(psi: np.ndarray) -> np.ndarray:
        x = np.asarray(psi, dtype=np.complex128).reshape(du, dd)
        y = diag_2p * x + h1_up @ x + x @ h1_dn.T
        for u, v, jc in j_bonds:
            if abs(jc) <= 1.0e-15 or u == v:
                continue
            su, r_d, sgu = hops_1p_u[(u, v)]
            sd, c_d, sgd = hops_1p_d[(v, u)]
            if su.size > 0 and sd.size > 0:
                w = -0.5 * jc * np.outer(sgu, sgd)
                y[np.ix_(r_d, c_d)] += w * x[np.ix_(su, sd)]
                y[np.ix_(su, sd)] += w * x[np.ix_(r_d, c_d)]
        for u, v, pc in p_bonds:
            if abs(pc) <= 1.0e-15 or u == v:
                continue
            su, r_d, sgu = hops_1p_u[(u, v)]
            sd, c_d, sgd = hops_1p_d[(u, v)]
            if su.size > 0 and sd.size > 0:
                w = pc * np.outer(sgu, sgd)
                y[np.ix_(r_d, c_d)] += w * x[np.ix_(su, sd)]
                y[np.ix_(su, sd)] += w * x[np.ix_(r_d, c_d)]
        return y.reshape(dim)

    def _measure(psi_norm: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = psi_norm.reshape(du, dd)
        x2 = np.abs(x) ** 2
        pu = np.sum(x2, axis=1)
        pd = np.sum(x2, axis=0)
        nu = occ_up.T @ pu
        nd = occ_dn.T @ pd
        up_x2 = occ_up.T @ x2
        dbl = np.array([float(up_x2[i] @ occ_dn[:, i]) for i in range(n_orb)], dtype=np.float64)

        gu = np.diag(nu.astype(np.complex128))
        gd = np.diag(nd.astype(np.complex128))
        for i in range(n_orb):
            for j in range(i + 1, n_orb):
                su, du_i, sgu = hops_1p_u[(i, j)]
                if su.size > 0:
                    val_u = complex(np.sum(sgu[:, None] * np.conj(x[du_i, :]) * x[su, :]))
                    gu[i, j] = val_u
                    gu[j, i] = np.conj(val_u)
                sd, dd_i, sgd = hops_1p_d[(i, j)]
                if sd.size > 0:
                    val_d = complex(np.sum(sgd[None, :] * np.conj(x[:, dd_i]) * x[:, sd]))
                    gd[i, j] = val_d
                    gd[j, i] = np.conj(val_d)

        def _bilin(p: int, q: int, r: int, s: int) -> float:
            if p == q and r == s:
                return float(up_x2[p] @ occ_dn[:, r])
            if p == q:
                sd, dd_i, sgd = hops_1p_d[(r, s)]
                if sd.size == 0:
                    return 0.0
                mask_u = occ_up[:, p] > 0.5
                return float(np.real(np.sum(sgd[None, :] * np.conj(x[mask_u][:, dd_i]) * x[mask_u][:, sd])))
            if r == s:
                su, du_i, sgu = hops_1p_u[(p, q)]
                if su.size == 0:
                    return 0.0
                mask_d = occ_dn[:, r] > 0.5
                return float(np.real(np.sum(sgu[:, None] * np.conj(x[du_i][:, mask_d]) * x[su][:, mask_d])))
            su, du_i, sgu = hops_1p_u[(p, q)]
            sd, dd_i, sgd = hops_1p_d[(r, s)]
            if su.size == 0 or sd.size == 0:
                return 0.0
            return float(np.real(np.sum(np.outer(sgu, sgd) * np.conj(x[np.ix_(du_i, dd_i)]) * x[np.ix_(su, sd)])))

        sp_out = np.zeros(len(spin_probes), dtype=np.float64)
        for idx_s, (u, v) in enumerate(spin_probes):
            if u == v:
                sp_out[idx_s] = 0.75 * (nu[u] + nd[u] - 2.0 * dbl[u])
            else:
                szu = 0.5 * (occ_up[:, u][:, None] - occ_dn[:, u][None, :])
                szv = 0.5 * (occ_up[:, v][:, None] - occ_dn[:, v][None, :])
                szz = float(np.sum(x2 * szu * szv))
                sp_out[idx_s] = szz - _bilin(u, v, v, u)

        sw_raw = np.zeros((n_orb, n_orb), dtype=np.float64)
        for i in range(n_orb):
            sw_raw[i, i] = dbl[i]
            for j in range(i + 1, n_orb):
                pij = _bilin(i, j, i, j)
                sw_raw[i, j] = pij
                sw_raw[j, i] = pij

        pp_raw = np.zeros(len(pair_quads), dtype=np.float64)
        for idx_p, (a, b, c, d) in enumerate(pair_quads):
            pp_raw[idx_p] = 0.5 * (
                _bilin(b, d, a, c) + _bilin(b, c, a, d) + _bilin(a, d, b, c) + _bilin(a, c, b, d)
            )
        return float(np.mean(dbl)), nu + nd, gu, gd, sp_out, sw_raw, pp_raw

    n_t = temps.size
    betas = 1.0 / (KB_MEV_PER_K * temps)
    n_sp = len(spin_probes)
    n_pp = len(pair_quads)
    n_sw_off = (n_orb * (n_orb - 1)) // 2
    n_g = n_orb * n_orb
    col_dens = 4
    col_sp = col_dens + n_orb
    col_pp = col_sp + n_sp
    col_sw = col_pp + n_pp
    col_g = col_sw + n_sw_off
    tot_cols = col_g + 4 * n_g

    def _pack(dst: np.ndarray, ti: int, wt: float, dbl_m: float, dens: np.ndarray, gu: np.ndarray, gd: np.ndarray, spc: np.ndarray, swr: np.ndarray, ppr: np.ndarray) -> None:
        dst[ti, 3] += wt * dbl_m
        dst[ti, col_dens : col_dens + n_orb] += wt * dens
        dst[ti, col_sp : col_sp + n_sp] += wt * spc
        dst[ti, col_pp : col_pp + n_pp] += wt * ppr
        sw_i = 0
        for i in range(n_orb):
            for j in range(i + 1, n_orb):
                dst[ti, col_sw + sw_i] += wt * swr[i, j]
                sw_i += 1
        dst[ti, col_g : col_g + n_g] += wt * np.real(gu).reshape(-1)
        dst[ti, col_g + n_g : col_g + 2 * n_g] += wt * np.imag(gu).reshape(-1)
        dst[ti, col_g + 2 * n_g : col_g + 3 * n_g] += wt * np.real(gd).reshape(-1)
        dst[ti, col_g + 3 * n_g : col_g + 4 * n_g] += wt * np.imag(gd).reshape(-1)

    def _decode(mean_arr: np.ndarray, log_sc: np.ndarray, e_anc: np.ndarray) -> np.ndarray:
        out_o = np.zeros((n_t, 5 + n_orb + n_sp + 2 * n_pp), dtype=np.float64)
        for ti in range(n_t):
            zs = max(1.0e-300, float(mean_arr[ti, 0]))
            dm = float(mean_arr[ti, 1]) / zs
            et = float(e_anc[ti]) + dm
            ve = max(0.0, float(mean_arr[ti, 2]) / zs - dm * dm)
            bv = float(betas[ti])
            out_o[ti, 0] = et / float(n_orb)
            out_o[ti, 1] = (R_GAS_J_PER_MOL_K / float(n_orb)) * (bv * bv * ve)
            out_o[ti, 2] = (R_GAS_J_PER_MOL_K / float(n_orb)) * (float(log_sc[ti]) + math.log(zs) + bv * et)
            out_o[ti, 3] = float(mean_arr[ti, 3]) / zs
            gu = (mean_arr[ti, col_g : col_g + n_g] / zs + 1j * mean_arr[ti, col_g + n_g : col_g + 2 * n_g] / zs).reshape(n_orb, n_orb)
            gd = (mean_arr[ti, col_g + 2 * n_g : col_g + 3 * n_g] / zs + 1j * mean_arr[ti, col_g + 3 * n_g : col_g + 4 * n_g] / zs).reshape(n_orb, n_orb)
            sw_sum = 0.0
            sw_i = 0
            for i in range(n_orb):
                for j in range(i + 1, n_orb):
                    raw_ij = float(mean_arr[ti, col_sw + sw_i]) / zs
                    sw_sum += 2.0 * (raw_ij - float(np.real(gu[i, j] * gd[i, j])))
                    sw_i += 1
            out_o[ti, 4] = sw_sum / float(n_orb)
            oc = 5
            out_o[ti, oc : oc + n_orb] = mean_arr[ti, col_dens : col_dens + n_orb] / zs
            oc += n_orb
            out_o[ti, oc : oc + n_sp] = mean_arr[ti, col_sp : col_sp + n_sp] / zs
            oc += n_sp
            for ip, (a, b, c, d) in enumerate(pair_quads):
                rp = float(mean_arr[ti, col_pp + ip]) / zs
                wp_wick = 0.5 * float(np.real(gu[b, d] * gd[a, c] + gu[b, c] * gd[a, d] + gu[a, d] * gd[b, c] + gu[a, c] * gd[b, d]))
                out_o[ti, oc + ip] = rp
                out_o[ti, oc + n_pp + ip] = rp - wp_wick
        return out_o

    if use_exact:
        hd = np.column_stack([h_mv(e_c) for e_c in np.eye(dim, dtype=np.complex128)])
        hd = 0.5 * (hd + hd.conj().T)
        ew, ve = np.linalg.eigh(hd)
        e0 = float(ew[0])
        erel = ew - e0
        acc = np.zeros((n_t, tot_cols), dtype=np.float64)
        lsc = np.zeros(n_t, dtype=np.float64)
        eanc = np.full(n_t, e0, dtype=np.float64)
        p_t = []
        for ti, bv in enumerate(betas):
            bp = np.exp(-bv * erel)
            zr = max(1.0e-300, float(np.sum(bp)))
            pt = bp / zr
            p_t.append(pt)
            lsc[ti] = -bv * e0 + math.log(zr)
            em = float(np.sum(pt * erel))
            acc[ti, 0] = 1.0
            acc[ti, 1] = em
            acc[ti, 2] = float(np.sum(pt * ((erel - em) ** 2))) + em * em
        for n in range(dim):
            dm_v, dn_v, gu_v, gd_v, sp_v, sw_v, pp_v = _measure(ve[:, n])
            for ti in range(n_t):
                if p_t[ti][n] > 1.0e-18:
                    _pack(acc, ti, float(p_t[ti][n]), dm_v, dn_v, gu_v, gd_v, sp_v, sw_v, pp_v)
        est = _decode(acc, lsc, eanc)
        err = np.zeros_like(est)
        return {"method_used": "exact_sector", "sector_dimension": dim, "n_samples": 0, "n_deflated": 0, "est": est, "err": err}

    rng = np.random.default_rng(int(seed))
    r_samples = max(2, int(n_samples))
    elo, ehi = _estimate_spectral_bounds_3term_py(h_mv, dim, rng, 32)
    c_c = 0.5 * (ehi + elo)
    a_hw = max(1.0e-12, 0.5 * (ehi - elo))
    ew_low, v_low = _deflate_low_eigenstates(h_mv, dim, max(0, int(n_deflate)), rng)
    k_def = int(v_low.shape[1])
    dim_q = dim - k_def
    v_def_opt = v_low if k_def > 0 else None

    def _proj(v: np.ndarray) -> np.ndarray:
        if k_def == 0:
            return v
        v = v - v_low @ (v_low.conj().T @ v)
        return v - v_low @ (v_low.conj().T @ v)

    order = np.argsort(betas)
    lz_q = np.full((r_samples, n_t), -1.0e300, dtype=np.float64)
    e1_q = np.zeros((r_samples, n_t), dtype=np.float64)
    vr_q = np.zeros((r_samples, n_t), dtype=np.float64)
    obs_q = np.zeros((r_samples, n_t, tot_cols), dtype=np.float64)

    for s_i in range(r_samples):
        if dim_q <= 0:
            continue
        psi = _proj(rng.standard_normal(dim) + 1j * rng.standard_normal(dim))
        psi /= max(1.0e-30, float(np.linalg.norm(psi)))
        ell = 0.5 * math.log(float(dim_q))
        b_prev = 0.0
        for ti_ord in order:
            ti = int(ti_ord)
            psi, ell, _ = _chebyshev_cool_step_py(h_mv, (), c_c, a_hw, float(betas[ti]) - b_prev, v_def_opt, psi, ell, False, [])
            b_prev = float(betas[ti])
            hp = h_mv(psi)
            e1 = float(np.real(np.vdot(psi, hp)))
            lz_q[s_i, ti] = 2.0 * ell
            e1_q[s_i, ti] = e1
            vr_q[s_i, ti] = max(0.0, float(np.linalg.norm(hp - e1 * psi) ** 2))
            dm_v, dn_v, gu_v, gd_v, sp_v, sw_v, pp_v = _measure(psi)
            _pack(obs_q[s_i], ti, 1.0, dm_v, dn_v, gu_v, gd_v, sp_v, sw_v, pp_v)

    lz_p = np.full(n_t, -1.0e300, dtype=np.float64)
    e1_p = np.zeros(n_t, dtype=np.float64)
    vr_p = np.zeros(n_t, dtype=np.float64)
    obs_p = np.zeros((n_t, tot_cols), dtype=np.float64)
    if k_def > 0:
        e0 = float(ew_low[0])
        erel = ew_low - e0
        pt_list = []
        for ti, bv in enumerate(betas):
            bp = np.exp(-bv * erel)
            zr = max(1.0e-300, float(np.sum(bp)))
            pt = bp / zr
            pt_list.append(pt)
            lz_p[ti] = -bv * e0 + math.log(zr)
            em = float(np.sum(pt * erel))
            e1_p[ti] = e0 + em
            vr_p[ti] = float(np.sum(pt * ((erel - em) ** 2)))
        for n in range(k_def):
            dm_v, dn_v, gu_v, gd_v, sp_v, sw_v, pp_v = _measure(v_low[:, n])
            for ti in range(n_t):
                _pack(obs_p, ti, float(pt_list[ti][n]), dm_v, dn_v, gu_v, gd_v, sp_v, sw_v, pp_v)

    lsc = np.maximum(lz_p, np.max(lz_q, axis=0))
    lsc = np.where(lsc > -1.0e290, lsc, 0.0)
    eanc = e1_p.copy() if k_def > 0 else np.mean(e1_q, axis=0)
    packed = []
    for s_i in range(r_samples):
        arr = np.zeros((n_t, tot_cols), dtype=np.float64)
        wp = np.where((k_def > 0) & ((lz_p - lsc) > -700.0), np.exp(np.maximum(-700.0, lz_p - lsc)), 0.0)
        wq = np.where((lz_q[s_i] - lsc) > -700.0, np.exp(np.maximum(-700.0, lz_q[s_i] - lsc)), 0.0)
        dep = e1_p - eanc
        deq = e1_q[s_i] - eanc
        arr[:, 0] = wp + wq
        arr[:, 1] = wp * dep + wq * deq
        arr[:, 2] = wp * (vr_p + dep * dep) + wq * (vr_q[s_i] + deq * deq)
        arr[:, 3:] = wp[:, None] * obs_p[:, 3:] + wq[:, None] * obs_q[s_i, :, 3:]
        packed.append(arr)

    est, err = _jackknife_mean_and_se(packed, lambda ma: _decode(ma, lsc, eanc))
    _ = mtpq_max_steps
    return {"method_used": ens, "sector_dimension": dim, "n_samples": r_samples, "n_deflated": k_def, "est": est, "err": err}


def run_fermion_tpq_thermodynamics(
    model: Any,
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    ensemble: str = "both",
    method: str = "auto",
    exact_dim_threshold: int = 256,
    energy_unit: str = "meV",
    orbitals_per_site: int | None = None,
    spin_probe_bonds: Sequence[Tuple[int, int]] | None = None,
    pair_probe_quads: Sequence[Tuple[int, int, int, int]] | None = None,
    pair_probe_labels: Sequence[str] | None = None,
    n_samples: int = 16,
    n_deflate: int = 4,
    mtpq_max_steps: int = 0,
    seed: int = 42,
    use_cpp: bool = True,
) -> FermionTPQResult:
    """
    Evaluates finite-temperature canonical `(N_up, N_down)` thermodynamics, double occupancy `d(T)`,
    spin correlations `<S_u . S_v>_T`, and ensemble-1RDM-Wick-subtracted connected superconducting
    pair correlations `P^{conn}(T)` via `cTPQ` / `mTPQ` (or exact sector diagonalization when
    `sector_dimension <= exact_dim_threshold` or `method="exact_sector"`).

    Values per orbital count the orbitals that remain after `vacancy_sites`; `orbital_density` keeps the
    numbering of the model, with 0 at a removed site.
    """
    t0 = time.perf_counter()
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or not np.all(np.isfinite(temps)) or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must be non-empty, finite, and strictly positive.")
    e_scale = float(energy_to_mev(1.0, energy_unit))
    ens = str(ensemble).strip().lower()
    if ens == "tpq":
        ens = "both"
    if ens not in ("ctpq", "mtpq", "both"):
        raise ValueError(f"Unsupported ensemble {ensemble!r}; expected 'ctpq', 'mtpq', or 'both'.")

    resolved_model, orig_to_mps = _resolve_fermion_model_and_perm(model)
    ext_f = _extract_fermion_sector_inputs(resolved_model, e_scale)
    if len(ext_f) == 14:
        (
            n_orb,
            n_up,
            n_dn,
            hops,
            u_vec,
            eps_vec,
            v_bonds,
            j_bonds,
            p_bonds,
            hz_meV,
            def_sp,
            def_plbl,
            def_pquad,
            hz_site_vec,
        ) = ext_f
    else:
        (
            n_orb,
            n_up,
            n_dn,
            hops,
            u_vec,
            eps_vec,
            v_bonds,
            j_bonds,
            p_bonds,
            hz_meV,
            def_sp,
            def_plbl,
            def_pquad,
        ) = ext_f
        hz_site_vec = [0.0] * n_orb

    sp_bonds = [(int(u), int(v)) for u, v in (spin_probe_bonds if spin_probe_bonds is not None else def_sp)]
    _check_probe_orbitals("spin_probe_bonds", sp_bonds, n_orb, orig_to_mps)
    if orbitals_per_site is not None:
        ops_eff = int(orbitals_per_site)
        if ops_eff < 1 or (n_orb % ops_eff) != 0:
            raise ValueError(
                f"orbitals_per_site={ops_eff} must be >= 1 and divide n_orbitals={n_orb}."
            )
        n_phys_sites = n_orb // ops_eff
    else:
        ops_eff = max(1, int(getattr(resolved_model, "orbitals_per_site", 1)))
        n_phys_sites = int(getattr(resolved_model, "n_physical_sites", max(1, n_orb // ops_eff)))
        if n_phys_sites < 1:
            n_phys_sites = n_orb
    site_scale = float(n_orb) / float(n_phys_sites)
    if pair_probe_quads is not None:
        p_quads = [(int(a), int(b), int(c), int(d)) for a, b, c, d in pair_probe_quads]
        _check_probe_orbitals("pair_probe_quads", p_quads, n_orb, orig_to_mps)
        p_lbls = (
            [str(x) for x in pair_probe_labels]
            if pair_probe_labels is not None
            else [f"pair({a},{b})_({c},{d})" for a, b, c, d in p_quads]
        )
    else:
        p_quads = def_pquad
        p_lbls = def_plbl

    if orig_to_mps is not None:
        sp_bonds_int = [(int(orig_to_mps[u]), int(orig_to_mps[v])) for u, v in sp_bonds]
        p_quads_int = [
            (int(orig_to_mps[a]), int(orig_to_mps[b]), int(orig_to_mps[c]), int(orig_to_mps[d]))
            for a, b, c, d in p_quads
        ]
    else:
        sp_bonds_int = sp_bonds
        p_quads_int = p_quads

    sec_dim = math.comb(n_orb, n_up) * math.comb(n_orb, n_dn)
    meth = str(method).strip().lower()
    if meth == "auto":
        use_ex = sec_dim <= int(exact_dim_threshold)
    elif meth in ("exact", "exact_sector", "ed"):
        if sec_dim > 4096:
            raise ValueError(f"exact_sector limited to dim <= 4096 (got {sec_dim}); use method='tpq'.")
        use_ex = True
    elif meth in ("tpq", "ctpq", "mtpq"):
        use_ex = False
    else:
        raise ValueError(f"Unknown method {method!r}; expected 'auto', 'exact_sector', or 'tpq'.")

    has_nonuniform_hz = any(abs(x) > 1.0e-15 for x in hz_site_vec)
    if use_cpp and (not has_nonuniform_hz) and _cpp is not None and hasattr(_cpp, "run_tpq_fermion_sector_cpp"):
        rc = _cpp.run_tpq_fermion_sector_cpp(
            int(n_orb),
            int(n_up),
            int(n_dn),
            hops,
            u_vec,
            eps_vec,
            v_bonds,
            j_bonds,
            p_bonds,
            float(hz_meV),
            sp_bonds_int,
            p_quads_int,
            temps,
            ens,
            bool(use_ex),
            int(max(2, int(n_samples))),
            int(n_deflate),
            int(mtpq_max_steps),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
        )
        orb_dens_cpp = _to_user_orbitals(rc["orbital_density"], orig_to_mps)
        orb_dens_err_cpp = _to_user_orbitals(rc["orbital_density_err"], orig_to_mps)
        return FermionTPQResult(
            method_used=str(rc["method_used"]),
            backend_used="cpp20_kamestm",
            n_orbitals=n_orb,
            n_up=n_up,
            n_down=n_dn,
            sector_dimension=int(rc["sector_dimension"]),
            n_samples=int(rc["n_samples"]),
            n_deflated=int(rc["n_deflated"]),
            temperatures_K=temps,
            internal_energy_per_orbital_meV=np.asarray(rc["internal_energy_per_orbital_meV"], dtype=np.float64),
            internal_energy_err_meV=np.asarray(rc["internal_energy_err_meV"], dtype=np.float64),
            specific_heat_J_per_mol_K=np.asarray(rc["specific_heat_J_per_mol_K"], dtype=np.float64),
            specific_heat_err_J_per_mol_K=np.asarray(rc["specific_heat_err_J_per_mol_K"], dtype=np.float64),
            canonical_entropy_J_per_mol_K=np.asarray(rc["canonical_entropy_J_per_mol_K"], dtype=np.float64),
            canonical_entropy_err_J_per_mol_K=np.asarray(rc["canonical_entropy_err_J_per_mol_K"], dtype=np.float64),
            double_occupancy=np.asarray(rc["double_occupancy"], dtype=np.float64),
            double_occupancy_err=np.asarray(rc["double_occupancy_err"], dtype=np.float64),
            orbital_density=orb_dens_cpp,
            orbital_density_err=orb_dens_err_cpp,
            spin_probe_bonds=sp_bonds,
            spin_bond_corr=np.asarray(rc["spin_bond_corr"], dtype=np.float64),
            spin_bond_corr_err=np.asarray(rc["spin_bond_corr_err"], dtype=np.float64),
            pair_probe_labels=p_lbls,
            pair_probe_quads=p_quads,
            pair_singlet_raw=np.asarray(rc["pair_singlet_raw"], dtype=np.float64),
            pair_singlet_conn=np.asarray(rc["pair_singlet_conn"], dtype=np.float64),
            pair_singlet_conn_err=np.asarray(rc["pair_singlet_conn_err"], dtype=np.float64),
            pair_onsite_swave_nonlocal_sum=np.asarray(rc["pair_onsite_swave_nonlocal_sum"], dtype=np.float64),
            pair_onsite_swave_nonlocal_err=np.asarray(rc["pair_onsite_swave_nonlocal_err"], dtype=np.float64),
            mtpq_canonical_u_per_orbital_meV=(
                np.asarray(rc["mtpq_canonical_u_per_orbital_meV"], dtype=np.float64)
                if "mtpq_canonical_u_per_orbital_meV" in rc
                else None
            ),
            mtpq_canonical_cv_J_mol_K=(
                np.asarray(rc["mtpq_canonical_cv_J_mol_K"], dtype=np.float64)
                if "mtpq_canonical_cv_J_mol_K" in rc
                else None
            ),
            mtpq_canonical_s_J_mol_K=(
                np.asarray(rc["mtpq_canonical_s_J_mol_K"], dtype=np.float64)
                if "mtpq_canonical_s_J_mol_K" in rc
                else None
            ),
            orbitals_per_site=ops_eff,
            n_physical_sites=n_phys_sites,
            specific_heat_J_per_mol_site_K=site_scale * np.asarray(rc["specific_heat_J_per_mol_K"], dtype=np.float64),
            specific_heat_over_T_mJ_per_mol_site_K2=1000.0 * site_scale * np.asarray(rc["specific_heat_J_per_mol_K"], dtype=np.float64) / temps,
            canonical_entropy_J_per_mol_site_K=site_scale * np.asarray(rc["canonical_entropy_J_per_mol_K"], dtype=np.float64),
            elapsed_s=time.perf_counter() - t0,
        )

    if ens in ("mtpq", "both") and not use_ex:
        import warnings as _warnings

        _warnings.warn(
            "Pure-Python fermion TPQ path does not implement mTPQ; falling back to cTPQ.",
            UserWarning,
            stacklevel=2,
        )
    rp = _run_fermion_sector_tpq_python(
        n_orb, n_up, n_dn, hops, u_vec, eps_vec, v_bonds, j_bonds, p_bonds,
        hz_meV, sp_bonds_int, p_quads_int, temps, ("ctpq" if (ens in ("mtpq", "both") and not use_ex) else ens),
        use_ex, n_samples, n_deflate, mtpq_max_steps, seed,
        hz_site_vec=hz_site_vec,
    )
    est, err = rp["est"], rp["err"]
    n_sp = len(sp_bonds)
    n_pp = len(p_quads)
    orb_dens_py = _to_user_orbitals(est[:, 5 : 5 + n_orb], orig_to_mps)
    orb_dens_err_py = _to_user_orbitals(err[:, 5 : 5 + n_orb], orig_to_mps)
    return FermionTPQResult(
        method_used=str(rp["method_used"]),
        backend_used="python",
        n_orbitals=n_orb,
        n_up=n_up,
        n_down=n_dn,
        sector_dimension=int(rp["sector_dimension"]),
        n_samples=int(rp["n_samples"]),
        n_deflated=int(rp["n_deflated"]),
        temperatures_K=temps,
        internal_energy_per_orbital_meV=est[:, 0],
        internal_energy_err_meV=err[:, 0],
        specific_heat_J_per_mol_K=est[:, 1],
        specific_heat_err_J_per_mol_K=err[:, 1],
        canonical_entropy_J_per_mol_K=est[:, 2],
        canonical_entropy_err_J_per_mol_K=err[:, 2],
        double_occupancy=est[:, 3],
        double_occupancy_err=err[:, 3],
        orbital_density=orb_dens_py,
        orbital_density_err=orb_dens_err_py,
        spin_probe_bonds=sp_bonds,
        spin_bond_corr=est[:, 5 + n_orb : 5 + n_orb + n_sp],
        spin_bond_corr_err=err[:, 5 + n_orb : 5 + n_orb + n_sp],
        pair_probe_labels=p_lbls,
        pair_probe_quads=p_quads,
        pair_singlet_raw=est[:, 5 + n_orb + n_sp : 5 + n_orb + n_sp + n_pp],
        pair_singlet_conn=est[:, 5 + n_orb + n_sp + n_pp : 5 + n_orb + n_sp + 2 * n_pp],
        pair_singlet_conn_err=err[:, 5 + n_orb + n_sp + n_pp : 5 + n_orb + n_sp + 2 * n_pp],
        pair_onsite_swave_nonlocal_sum=est[:, 4],
        pair_onsite_swave_nonlocal_err=err[:, 4],
        orbitals_per_site=ops_eff,
        n_physical_sites=n_phys_sites,
        specific_heat_J_per_mol_site_K=site_scale * est[:, 1],
        specific_heat_over_T_mJ_per_mol_site_K2=1000.0 * site_scale * est[:, 1] / temps,
        canonical_entropy_J_per_mol_site_K=site_scale * est[:, 2],
        elapsed_s=time.perf_counter() - t0,
    )


# ============================================================================
# 4. Two-Vector Real-Time Symmetric Wightman `cTPQ` Dynamical Structure Factor & NMR `1/T_1(T)`
# ============================================================================


def _chebyshev_realtime_step_py(
    h_mv: Callable[[np.ndarray], np.ndarray],
    c_center: float,
    a_halfwidth: float,
    dt_step: float,
    psi: np.ndarray,
) -> np.ndarray:
    if abs(dt_step) <= 1.0e-16:
        return psi
    z_tot = abs(dt_step) * a_halfwidth
    n_sub = max(1, int(math.ceil(z_tot / 1.8)))
    dt_sub = dt_step / float(n_sub)
    z = abs(dt_sub) * a_halfwidth
    sgn = -1.0 if dt_sub >= 0.0 else +1.0
    jb = _bessel_j_series_small_z_py(z, 1.0e-15)
    mc = int(jb.size) - 1
    inv_a = 1.0 / a_halfwidth
    g_phase = complex(math.cos(-dt_sub * c_center), math.sin(-dt_sub * c_center))
    cur = psi
    for _ in range(n_sub):
        v_prev = cur
        acc = jb[0] * v_prev
        if mc >= 1:
            v_cur = (np.asarray(h_mv(v_prev), dtype=np.complex128) - c_center * v_prev) * inv_a
            i_pow = 1j * sgn
            acc = acc + (2.0 * float(jb[1]) * i_pow) * v_cur
            for n in range(1, mc):
                v_nxt = 2.0 * ((np.asarray(h_mv(v_cur), dtype=np.complex128) - c_center * v_cur) * inv_a) - v_prev
                i_pow *= 1j * sgn
                acc = acc + (2.0 * float(jb[n + 1]) * i_pow) * v_nxt
                v_prev = v_cur
                v_cur = v_nxt
        cur = g_phase * acc
    return cur


def run_tpq_dynamical_correlations(
    spec: SpinModelSpec | Mapping[str, Any],
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    t_max_meV_inv: float = 6.0,
    dt_meV_inv: float = 0.08,
    eta_broadening_meV: float | None = None,
    q_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
    source_sites: Sequence[int] | str = "auto",
    components: Sequence[str | int] = ("x", "y", "z"),
    observable: str = "magnetic_moment",
    energy_unit: str | None = None,
    g_tensor: np.ndarray | None = None,
    nmr_isotope: str | None = None,
    hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None = None,
    hyperfine_T_per_muB: Any = None,
    field_direction: Sequence[float] = (0.0, 0.0, 1.0),
    larmor_freq_MHz: float = 0.0,
    use_off_diagonal_correlations: bool = True,
    n_samples: int = 16,
    seed: int = 42,
    use_cpp: bool = True,
) -> FiniteTDynamicsResult:
    """
    Computes finite-temperature dynamical spin / magnetic-moment structure factors `S_{ab}(q, omega; T)`,
    dissipative susceptibilities `chi''_{ab}(q, omega; T)`, and SI-calibrated Moriya NMR `1 / T_1(T)` [`s^-1`]
    via two-vector real-time symmetric Wightman `cTPQ` propagation (`method_used = "tpq_realtime"`).

    Unlike Barthel TFD MPS evolution, `run_tpq_dynamical_correlations` is completely insensitive to
    2D periodic torus entanglement and frustration (`P <= 22` in C++20) and avoids single-state
    thermal energy-variance broadening.  KMS detailed balance `S(q, -omega) = exp(-beta omega) S(-q, +omega)`
    is *not* exact here: it holds only up to the cTPQ sampling error (which falls off as
    `1 / sqrt(n_samples * d_eff)`, with `d_eff` the thermally accessible dimension, so it is largest at
    low `T`) plus the finite-window broadening.  `detailed_balance_max_rel_error` reports the measured
    residual of the broadened raw spectra; compare against `exact_lehmann_dynamical_spin_correlations`
    on the same time window to separate the two.
    """
    t0 = time.perf_counter()
    if isinstance(spec, FrustratedSpin2DModel):
        g_diag_f = np.diag(spec.g_tensor)
        is_uniaxial_diag_f = (
            np.allclose(spec.g_tensor, np.diag(g_diag_f), atol=1.0e-12)
            and abs(float(g_diag_f[0] - g_diag_f[1])) <= 1.0e-12
        )
        has_local_hz_f = bool(np.any(np.abs(spec.local_hz) > 1.0e-15))
        if spec.family == "custom_spin_lattice" or has_local_hz_f or not is_uniaxial_diag_f:
            from .lattice_graph import CrystalSpinGraph

            def _dm_mat_dyn(dv: Tuple[float, float, float]) -> np.ndarray:
                return np.array([[0.0, dv[2], -dv[1]], [-dv[2], 0.0, dv[0]], [dv[1], -dv[0], 0.0]], dtype=np.float64)

            g_bonds_dyn = [
                (b.u, b.v, np.diag([b.j_xy, b.j_xy, b.j_z]) + _dm_mat_dyn(b.dm_vec))
                for b in spec.bonds
            ]
            loc_f_dyn = np.zeros((spec.n_sites, 3), dtype=np.float64)
            loc_f_dyn[:, 2] = spec.local_hz
            sp = CrystalSpinGraph(
                spec.n_sites,
                g_bonds_dyn,
                site_positions=spec.site_positions,
                sublattice_labels=spec.sublattice_labels,
                three_color_labels=spec.three_color_labels,
                B_field=spec.B_field,
                g_tensor=spec.g_tensor,
                mu_b=spec.mu_b,
                local_fields=loc_f_dyn,
                vacancy_sites=spec.vacancy_sites,
                pinning_field=spec.pinning_field,
                pinning_sublattice=spec.pinning_sublattice,
                optimize_1d_ordering=False,
                label=spec.geometry_tag,
            ).to_spec()
        else:
            meta_f_dyn: Dict[str, Any] = {}
            if float(np.max(np.abs(spec.g_tensor - np.eye(3)))) > 1.0e-15:
                meta_f_dyn["g_tensor_override"] = spec.g_tensor.tolist()
                meta_f_dyn["operator_dictionary"] = {"g_tensor": spec.g_tensor.tolist()}
            sp = SpinModelSpec(
                family=spec.family,
                l1=spec.l1,
                l2=spec.l2,
                bc_x=spec.bc_x,
                bc_y=spec.bc_y,
                cluster_preset=spec.cluster_preset,
                J=spec.J,
                Jz=spec.Jz,
                J_prime=spec.J_prime,
                Jz_prime=spec.Jz_prime,
                Dm=tuple(float(x) for x in spec.Dm),
                B_cubic=(float(spec.B_field[0]), float(spec.B_field[1]), float(spec.B_field[2])),
                g_ab=float(g_diag_f[0]),
                g_c=float(g_diag_f[2]),
                mu_b=float(spec.mu_b),
                vacancy_sites=tuple(spec.vacancy_sites),
                pinning_field=float(spec.pinning_field),
                pinning_sublattice=int(spec.pinning_sublattice),
                metadata=meta_f_dyn,
            )
        if g_tensor is None and float(np.max(np.abs(spec.g_tensor - np.eye(3)))) > 1.0e-15:
            g_tensor = spec.g_tensor.copy()
    elif isinstance(spec, SpinModelSpec):
        sp = spec
    elif hasattr(spec, "to_spec") and callable(getattr(spec, "to_spec")):
        sp = spec.to_spec()
    else:
        sp = SpinModelSpec.from_dict(dict(spec))
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or not np.all(np.isfinite(temps)) or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must be non-empty, finite, and strictly positive.")

    if energy_unit is not None:
        e_unit = str(energy_unit)
    elif isinstance(sp.metadata, Mapping) and "energy_unit" in sp.metadata:
        e_unit = str(sp.metadata["energy_unit"])
    else:
        e_unit = "meV"
    e_scale = float(energy_to_mev(1.0, e_unit))

    ext = _extract_purification_hamiltonian(sp, energy_scale_meV=e_scale, g_tensor_override=g_tensor)
    n_sites = ext.num_sites
    d_loc = ext.local_space.dim

    from .thermo_dynamics import (
        _check_eta_vs_kt_warning,
        _get_cluster_period_vectors,
        _is_translation_invariant_cluster,
        _resolve_hyperfine_site_clusters,
        _resolve_source_sites,
    )

    pos, q_def, auto_srcs = _extract_lattice_geometry(sp, n_sites)
    d_pos_tpq = int(pos.shape[1])
    qs = q_def if q_vectors is None else np.asarray(q_vectors, dtype=np.float64)
    if qs.ndim == 1:
        if d_pos_tpq == 1:
            qs = qs[:, None]
        else:
            raise ValueError(
                f"1D q_vectors of shape {qs.shape} is ambiguous for a {d_pos_tpq}D lattice; "
                f"pass a 2D array of shape (N_q, {d_pos_tpq})."
            )
    if not np.all(np.isfinite(qs)):
        raise ValueError("q_vectors must contain only finite values.")
    has_nmr_req = nmr_isotope is not None or hyperfine_bonds is not None or hyperfine_T_per_muB is not None
    explicit_src_tpq = not isinstance(source_sites, str)
    srcs, reported_srcs_tpq = _resolve_source_sites(
        sp,
        n_sites,
        source_sites,
        auto_srcs,
        warn_non_ti_subset=(not has_nmr_req),
        q_vectors=qs,
    )
    nmr_srcs_tpq = srcs
    src_idx_map_tpq = {int(s): i for i, s in enumerate(srcs)}
    nmr_src_idxs_tpq = [src_idx_map_tpq[int(s)] for s in nmr_srcs_tpq if int(s) in src_idx_map_tpq] or list(range(len(srcs)))
    period_vecs_tpq = tuple(_get_cluster_period_vectors(sp, n_sites, pos.shape[1]))
    is_ti_tpq = _is_translation_invariant_cluster(sp, n_sites)

    comp_names, comp_idxs = _resolve_component_indices(components)
    ops_xyz = _build_local_observable_site_ops(sp, ext, observable=observable)

    n_steps = max(1, int(round(float(t_max_meV_inv) / float(dt_meV_inv))))
    times = np.arange(n_steps + 1, dtype=np.float64) * float(dt_meV_inv)
    if eta_broadening_meV is not None:
        eta_chk = float(eta_broadening_meV)
        if not math.isfinite(eta_chk) or eta_chk <= 0.0:
            raise ValueError(f"eta_broadening_meV must be finite and strictly positive, got {eta_broadening_meV!r}.")
        eta_val = eta_chk
    else:
        eta_val = 2.6 / max(float(times[-1]), 0.5)
    bandwidth_est = max(4.0, float(min(n_sites, 8)) * 2.5 * ext.energy_scale_typical_meV)
    if omegas_meV is None:
        w_lim = min(max(6.0, 4.5 * ext.energy_scale_typical_meV), math.pi / max(float(dt_meV_inv), 1.0e-3))
        omegas = np.linspace(-w_lim, +w_lim, 241, dtype=np.float64)
    else:
        omegas = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(omegas)):
            raise ValueError("omegas_meV must contain only finite values.")

    n_t = temps.size
    n_src = len(srcs)
    n_q = qs.shape[0]
    r_samples = max(1, int(n_samples))

    is_mag_obs = str(observable).strip().lower().startswith("mag")
    g_resolved_tpq = _resolve_spin_g_tensor(
        sp, g_tensor, is_spin1=getattr(sp, "is_spin1", False)
    )
    g_spin_tpq = None if is_mag_obs else g_resolved_tpq
    calc_srcs_list = list(srcs)
    clusters_tpq: List[List[Tuple[int, np.ndarray]]] | None = None
    if has_nmr_req and hyperfine_bonds is not None:
        clusters_tpq = _resolve_hyperfine_site_clusters(
            pos,
            nmr_srcs_tpq,
            n_sites,
            hyperfine_bonds,
            period_vecs_tpq,
            g_spin_mat=g_spin_tpq,
            explicit_source_sites=explicit_src_tpq,
        )
        if clusters_tpq is not None:
            seen_c = set(calc_srcs_list)
            for matched_c in clusters_tpq:
                for j_m, _ in matched_c:
                    if j_m not in seen_c:
                        seen_c.add(j_m)
                        calc_srcs_list.append(j_m)
    calc_srcs = tuple(calc_srcs_list)
    n_calc_src = len(calc_srcs)

    can_use_cpp = bool(use_cpp and _cpp is not None and hasattr(_cpp, "run_tpq_realtime_dynamics_cpp"))
    if can_use_cpp:
        _, _, cpp_spec_d = _build_cpp_spin_spec_dict(
            sp, energy_scale_meV=e_scale, g_tensor_override=g_tensor, max_qubits=22, max_qutrits=11
        )
        if not sp.is_spin1:
            # Extract real `(3, n_sites, 3)` Pauli coefficients `(cx, cy, cz)` of `O_{j, alpha} = cx X + cy Y + cz Z`
            pauli_cf = np.zeros((3, n_sites, 3), dtype=np.float64)
            for a in range(3):
                for j in range(n_sites):
                    mat2 = np.asarray(ops_xyz[a][j], dtype=np.complex128)
                    pauli_cf[a, j, 0] = 0.5 * float(np.real(mat2[0, 1] + mat2[1, 0]))
                    pauli_cf[a, j, 1] = 0.5 * float(np.imag(mat2[1, 0] - mat2[0, 1]))
                    pauli_cf[a, j, 2] = 0.5 * float(np.real(mat2[0, 0] - mat2[1, 1]))
            site_ops_arg: Any = pauli_cf
        else:
            site_ops_arg = [[np.asarray(ops_xyz[a][j], dtype=np.complex128) for j in range(n_sites)] for a in range(3)]

        gw_ten_st_all = np.asarray(
            _cpp.run_tpq_realtime_dynamics_cpp(
                cpp_spec_d,
                site_ops_arg,
                [int(s) for s in calc_srcs],
                temps,
                float(dt_meV_inv),
                int(n_steps),
                int(r_samples),
                int(seed) & 0xFFFFFFFFFFFFFFFF,
            ),
            dtype=np.complex128,
        )
        backend_str = "cpp20_kamestm"
    else:
        backend_str = "python"
        if sp.is_spin1:
            dim, _, h_mv, _, _ = _build_spin1_operators(sp, energy_scale_meV=e_scale, g_tensor_override=g_tensor)
        else:
            dim, _, h_mv, _, _ = _build_spin_half_operators(sp, energy_scale_meV=e_scale, g_tensor_override=g_tensor)

        def _apply_site_py(a_idx: int, j_site: int, psi_in: np.ndarray) -> np.ndarray:
            op_loc = np.asarray(ops_xyz[a_idx][j_site], dtype=np.complex128)
            dl = d_loc ** j_site
            dr = d_loc ** (n_sites - 1 - j_site)
            v3 = psi_in.reshape(dl, d_loc, dr)
            return np.einsum("pq,lqr->lpr", op_loc, v3).reshape(dim)

        rng = np.random.default_rng(int(seed))
        elo, ehi = _estimate_spectral_bounds_3term_py(h_mv, dim, rng, 32)
        c_c = 0.5 * (ehi + elo)
        a_hw = max(1.0e-12, 0.5 * (ehi - elo))

        log_z_s = np.zeros((r_samples, n_t), dtype=np.float64)
        st_mean_s = np.zeros((r_samples, n_t, 3, n_sites), dtype=np.float64)
        raw_gw_s = np.zeros((r_samples, n_t, 3, 3, n_calc_src, n_steps + 1, n_sites), dtype=np.complex128)

        for s_i in range(r_samples):
            psi0 = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
            psi0 /= max(1.0e-30, float(np.linalg.norm(psi0)))
            ell0 = 0.5 * math.log(float(dim))
            for ti in range(n_t):
                beta = 1.0 / (KB_MEV_PER_K * float(temps[ti]))
                psi_b, ell_b, _ = _chebyshev_cool_step_py(h_mv, (), c_c, a_hw, beta, None, psi0, ell0, False, [])
                log_z_s[s_i, ti] = 2.0 * ell_b
                for a in range(3):
                    for j in range(n_sites):
                        st_mean_s[s_i, ti, a, j] = float(np.real(np.vdot(psi_b, _apply_site_py(a, j, psi_b))))

                psi_r_map: Dict[Tuple[int, int], Tuple[float, np.ndarray]] = {}
                for b_src in range(3):
                    for si, r0 in enumerate(calc_srcs):
                        u_v = _apply_site_py(b_src, r0, psi_b)
                        ru = float(np.linalg.norm(u_v))
                        if ru <= 1.0e-30:
                            continue
                        psi_r_map[(b_src, si)] = (ru, u_v / ru)

                psi_lt = psi_b.copy()
                for step in range(n_steps + 1):
                    if step > 0:
                        psi_lt = _chebyshev_realtime_step_py(h_mv, c_c, a_hw, float(dt_meV_inv), psi_lt)
                        for key, (asc, pr) in list(psi_r_map.items()):
                            psi_r_map[key] = (asc, _chebyshev_realtime_step_py(h_mv, c_c, a_hw, float(dt_meV_inv), pr))
                    for (b_src, si), (asc, pr) in psi_r_map.items():
                        for a_tgt in range(3):
                            for j in range(n_sites):
                                raw_gw_s[s_i, ti, a_tgt, b_src, si, step, j] = asc * np.vdot(
                                    psi_lt, _apply_site_py(a_tgt, j, pr)
                                )

        gw_ten_st_all = np.zeros((n_t, 3, 3, n_calc_src, n_steps + 1, n_sites), dtype=np.complex128)
        for ti in range(n_t):
            lmax = float(np.max(log_z_s[:, ti]))
            ws = np.exp(np.maximum(-700.0, log_z_s[:, ti] - lmax))
            z_sum = max(1.0e-300, float(np.sum(ws)))
            m_st = np.tensordot(ws, st_mean_s[:, ti], axes=([0], [0])) / z_sum  # (3, n_sites)
            gw_t = np.tensordot(ws, raw_gw_s[:, ti], axes=([0], [0])) / z_sum  # (3, 3, n_calc_src, n_steps+1, n_sites)
            for a_tgt in range(3):
                for b_src in range(3):
                    for si, r0 in enumerate(calc_srcs):
                        disc = m_st[a_tgt, :][None, :] * float(m_st[b_src, r0])
                        gw_t[a_tgt, b_src, si] -= disc
            gw_ten_st_all[ti] = gw_t

    gw_ten_st = gw_ten_st_all[:, :, :, :n_src, :, :]

    # Spatial Fourier transform (both +q and -q for exact chi''(q, w)!) & standard FDT / Moriya NMR 1/T_1 pipeline
    phases_by_src = [np.exp(-1j * (qs @ (pos - pos[r0][None, :]).T)) for r0 in srcs]
    phases_neg_by_src = [np.conj(ph) for ph in phases_by_src]
    gw_ten_qt = np.zeros((n_t, 3, 3, n_q, n_steps + 1), dtype=np.complex128)
    gw_ten_neg_qt = np.zeros((n_t, 3, 3, n_q, n_steps + 1), dtype=np.complex128)
    for ti in range(n_t):
        for a_tgt in range(3):
            for b_src in range(3):
                acc_ab = np.zeros((n_q, n_steps + 1), dtype=np.complex128)
                acc_neg_ab = np.zeros((n_q, n_steps + 1), dtype=np.complex128)
                for si in range(n_src):
                    st_t = gw_ten_st[ti, a_tgt, b_src, si].T
                    acc_ab += phases_by_src[si] @ st_t
                    acc_neg_ab += phases_neg_by_src[si] @ st_t
                gw_ten_qt[ti, a_tgt, b_src] = acc_ab / float(n_src)
                gw_ten_neg_qt[ti, a_tgt, b_src] = acc_neg_ab / float(n_src)

    gw_qt_sel = np.stack([gw_ten_qt[:, ax, ax] for ax in comp_idxs], axis=1)
    gw_qt_neg_sel = np.stack([gw_ten_neg_qt[:, ax, ax] for ax in comp_idxs], axis=1)
    gw_st_sel = np.stack([gw_ten_st[:, ax, ax] for ax in comp_idxs], axis=1)
    gw_loc_sel = np.stack(
        [
            np.mean(np.stack([gw_ten_st[:, ax, ax, si, :, srcs[si]] for si in range(n_src)], axis=0), axis=0)
            for ax in comp_idxs
        ],
        axis=1,
    )

    if float(np.min(np.linalg.norm(qs, axis=1))) <= 1.0e-7:
        _check_eta_vs_kt_warning(eta_val, temps, "run_tpq_dynamical_correlations")

    vv_full33 = (
        np.asarray(ext.van_vleck_chi_emu_per_mol, dtype=np.float64).reshape(3, 3)
        if is_mag_obs
        else np.zeros((3, 3), dtype=np.float64)
    )
    vv_diag = np.array([float(vv_full33[ax, ax]) for ax in comp_idxs], dtype=np.float64)
    gw_qw, sqw_c, chi_im, chi_sum, db_err = _wightman_time_to_frequency_spectra(
        wightman_qt=gw_qt_sel,
        temperatures_K=temps,
        times_meV_inv=times,
        omegas_meV=omegas,
        q_vectors=qs,
        eta_meV=eta_val,
        spectral_bandwidth_meV=bandwidth_est,
        vv_diag_emu_per_mol=vv_diag,
        wightman_neg_qt=gw_qt_neg_sel,
    )
    sqw_tot = np.sum(sqw_c, axis=1)
    sqw_ten_out, chi_im_ten_out, chi_sum_ten_out, ten_kms_err = _wightman_tensor_time_to_frequency_spectra(
        wightman_tensor_qt=gw_ten_qt,
        temperatures_K=temps,
        times_meV_inv=times,
        omegas_meV=omegas,
        q_vectors=qs,
        eta_meV=eta_val,
        vv_tensor_emu_per_mol=vv_full33,
        wightman_tensor_neg_qt=gw_ten_neg_qt,
    )
    w3_full = np.stack([gw_ten_qt[:, a, a] for a in (0, 1, 2)], axis=1)

    gw_loc_ten = np.mean(
        np.stack([gw_ten_st[:, :, :, si, :, srcs[si]] for si in nmr_src_idxs_tpq], axis=0),
        axis=0,
    )  # (n_T, 3, 3, n_steps + 1)
    gw_hf_field_tpq: np.ndarray | None = None
    if has_nmr_req and hyperfine_bonds is not None and clusters_tpq is not None:
        calc_src_to_idx = {int(s): i for i, s in enumerate(calc_srcs)}
        hf_acc_tpq = np.zeros((n_t, 3, 3, n_steps + 1), dtype=np.complex128)
        for matched_s0 in clusters_tpq:
            for j_a, a_mat in matched_s0:
                for j_b, b_mat in matched_s0:
                    c_jb_ja = gw_ten_st_all[:, :, :, calc_src_to_idx[j_b], :, j_a]
                    hf_acc_tpq += np.einsum("pa,tabs,qb->tpqs", a_mat, c_jb_ja, b_mat)
        gw_hf_field_tpq = hf_acc_tpq / float(len(clusters_tpq))
    nmr_iso_out = nmr_ff = nmr_t1 = nmr_t1t = nmr_t1_diag = nmr_t1_off = None
    if has_nmr_req:
        t1_d = _compute_si_moriya_nmr_t1(
            temperatures_K=temps,
            omegas_meV=omegas,
            q_vectors=qs,
            components=("x", "y", "z"),
            wightman_qt_3=w3_full,
            wightman_tensor_qt_33=gw_ten_qt,
            wightman_loc_tensor_33=gw_loc_ten,
            wightman_hyperfine_field_33=gw_hf_field_tpq,
            use_off_diagonal_correlations=use_off_diagonal_correlations,
            times_meV_inv=times,
            eta_meV=eta_val,
            isotope=str(nmr_isotope or "63Cu"),
            hyperfine_bonds=hyperfine_bonds,
            hyperfine_T_per_muB=hyperfine_T_per_muB,
            field_direction=field_direction,
            larmor_freq_MHz=larmor_freq_MHz,
            g_tensor_for_spin_obs=g_spin_tpq,
        )
        nmr_iso_out = t1_d["isotope"]
        nmr_ff = t1_d["form_factor_perp"]
        nmr_t1 = t1_d["inv_t1_s_inv"]
        nmr_t1t = t1_d["inv_t1_T_s_inv_K_inv"]
        nmr_t1_diag = t1_d["inv_t1_diagonal_only_s_inv"]
        nmr_t1_off = t1_d["off_diagonal_contribution_s_inv"]

    return FiniteTDynamicsResult(
        method_used="tpq_realtime",
        backend_used=backend_str,
        observable=observable,
        num_sites=n_sites,
        local_dim=d_loc,
        chi_cool=0,
        chi_dyn=0,
        evolver_used="chebyshev_tpq",
        temperatures_K=temps,
        times_meV_inv=times,
        omegas_meV=omegas,
        q_vectors=qs,
        source_sites=reported_srcs_tpq,
        components=comp_names,
        eta_broadening_meV=eta_val,
        wightman_qt=gw_qt_sel,
        wightman_local_t=gw_loc_sel,
        wightman_spacetime=gw_st_sel,
        wightman_qw=gw_qw,
        sqw_components=sqw_c,
        sqw_total=sqw_tot,
        chi_imag_components=chi_im,
        chi_kubo_sum_rule_emu_per_mol=chi_sum,
        detailed_balance_max_rel_error=db_err,
        half_cut_entropy_max=np.zeros(n_t, dtype=np.float64),
        max_bond_dim_used=np.zeros(n_t, dtype=np.int64),
        wightman_tensor_qt=gw_ten_qt,
        wightman_tensor_spacetime=gw_ten_st,
        sqw_tensor=sqw_ten_out,
        chi_imag_tensor=chi_im_ten_out,
        chi_kubo_sum_rule_tensor_emu_per_mol=chi_sum_ten_out,
        tensor_kms_antisym_error=ten_kms_err,
        nmr_isotope=nmr_iso_out,
        nmr_larmor_freq_MHz=float(larmor_freq_MHz),
        nmr_form_factor_perp=nmr_ff,
        nmr_inv_t1_s_inv=nmr_t1,
        nmr_inv_t1_T_s_inv_K_inv=nmr_t1t,
        nmr_inv_t1_diagonal_only_s_inv=nmr_t1_diag,
        nmr_off_diagonal_t1_contribution_s_inv=nmr_t1_off,
        nv_relaxation_rate_index=None,
        elapsed_s=time.perf_counter() - t0,
        _wightman_qt_full3=w3_full,
        _wightman_tensor_qt_full33=gw_ten_qt,
        _wightman_loc_tensor33=gw_loc_ten,
        _resolved_g_tensor=g_resolved_tpq,
        _site_positions=pos.copy(),
        _period_vecs=period_vecs_tpq,
        _is_ti_cluster=is_ti_tpq,
        _compact_source_sites=srcs,
        site_numbers=_resolve_source_sites(sp, n_sites, "all", ())[1],
    )


# ============================================================================
# 5. Kronecker-BLAS Deflated Fermion FTLM & Grand-Canonical Twist Averaging (GCTA)
# ============================================================================


@dataclass
class FermionFTLMResult:
    """Finite-temperature multi-sector Kronecker-BLAS Deflated FTLM result for correlated fermions."""

    method_used: str
    ensemble: str
    n_orbitals: int
    n_physical_sites: int
    orbitals_per_site: int
    n_elec_target: float
    sectors_used: List[Tuple[int, int]]
    total_hilbert_dim: int
    n_samples: int
    krylov_dim: int
    n_deflate: int
    temperatures_K: np.ndarray
    chemical_potential_meV: np.ndarray
    mean_electron_count: np.ndarray
    internal_energy_per_orbital_meV: np.ndarray
    internal_energy_err_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    specific_heat_err_J_per_mol_K: np.ndarray
    specific_heat_J_per_mol_site_K: np.ndarray
    specific_heat_over_T_mJ_per_mol_site_K2: np.ndarray
    canonical_entropy_J_per_mol_K: np.ndarray
    canonical_entropy_J_per_mol_site_K: np.ndarray
    chi_spin_zz_emu_per_mol_orb: np.ndarray
    chi_spin_zz_emu_per_mol_site: np.ndarray
    chi_spin_zz_err_emu_per_mol_site: np.ndarray
    double_occupancy: np.ndarray | None
    double_occupancy_err: np.ndarray | None
    orbital_density: np.ndarray | None
    spin_probe_bonds: List[Tuple[int, int]]
    spin_bond_corr: np.ndarray | None
    pair_probe_labels: List[str]
    pair_probe_quads: List[Tuple[int, int, int, int]]
    pair_singlet_raw: np.ndarray | None
    pair_singlet_conn: np.ndarray | None
    pair_singlet_conn_err: np.ndarray | None
    density_corr_raw: np.ndarray | None = None
    density_corr_conn: np.ndarray | None = None
    elapsed_s: float = 0.0

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method_used": self.method_used,
            "ensemble": self.ensemble,
            "n_orbitals": int(self.n_orbitals),
            "n_physical_sites": int(self.n_physical_sites),
            "orbitals_per_site": int(self.orbitals_per_site),
            "n_elec_target": float(self.n_elec_target),
            "n_sectors": len(self.sectors_used),
            "total_hilbert_dim": int(self.total_hilbert_dim),
            "temperatures_K": self.temperatures_K.tolist(),
            "chemical_potential_meV": self.chemical_potential_meV.tolist(),
            "mean_electron_count": self.mean_electron_count.tolist(),
            "specific_heat_J_per_mol_K": self.specific_heat_J_per_mol_K.tolist(),
            "specific_heat_J_per_mol_site_K": self.specific_heat_J_per_mol_site_K.tolist(),
            "specific_heat_over_T_mJ_per_mol_site_K2": self.specific_heat_over_T_mJ_per_mol_site_K2.tolist(),
            "canonical_entropy_J_per_mol_site_K": self.canonical_entropy_J_per_mol_site_K.tolist(),
            "chi_spin_zz_emu_per_mol_site": self.chi_spin_zz_emu_per_mol_site.tolist(),
            "double_occupancy": (self.double_occupancy.tolist() if self.double_occupancy is not None else None),
            "elapsed_s": float(self.elapsed_s),
        }


@dataclass
class TwistAveragedThermodynamicsResult:
    """Grand-Canonical Twist-Averaged (GCTA) metallic thermodynamics result for a Wannier cluster."""

    shape: Tuple[int, ...]
    n_cells: int
    n_orbitals_per_cell: int
    n_physical_sites_per_cell: int
    orbitals_per_site: int
    n_twist_grid: Tuple[int, ...]
    twist_phases: List[Tuple[float, ...]]
    twist_weights: np.ndarray
    target_density: float
    temperatures_K: np.ndarray
    chemical_potential_meV: np.ndarray
    mean_density_per_cell: np.ndarray
    internal_energy_per_orbital_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    specific_heat_J_per_mol_site_K: np.ndarray
    specific_heat_over_T_mJ_per_mol_site_K2: np.ndarray
    canonical_entropy_J_per_mol_K: np.ndarray
    canonical_entropy_J_per_mol_site_K: np.ndarray
    chi_spin_zz_emu_per_mol_orb: np.ndarray
    chi_spin_zz_emu_per_mol_site: np.ndarray
    double_occupancy: np.ndarray | None = None
    orbital_density: np.ndarray | None = None
    spin_probe_bonds: List[Tuple[int, int]] = field(default_factory=list)
    spin_bond_corr: np.ndarray | None = None
    pair_probe_labels: List[str] = field(default_factory=list)
    pair_probe_quads: List[Tuple[int, int, int, int]] = field(default_factory=list)
    pair_singlet_raw: np.ndarray | None = None
    pair_singlet_conn: np.ndarray | None = None
    density_corr_raw: np.ndarray | None = None
    density_corr_conn: np.ndarray | None = None
    structure_factor_q_points: np.ndarray | None = None
    charge_structure_factor: np.ndarray | None = None
    spin_structure_factor: np.ndarray | None = None
    elapsed_s: float = 0.0

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "shape": list(self.shape),
            "n_cells": int(self.n_cells),
            "n_orbitals_per_cell": int(self.n_orbitals_per_cell),
            "n_physical_sites_per_cell": int(self.n_physical_sites_per_cell),
            "orbitals_per_site": int(self.orbitals_per_site),
            "n_twist_grid": list(self.n_twist_grid),
            "n_unique_twists": len(self.twist_phases),
            "target_density": float(self.target_density),
            "temperatures_K": self.temperatures_K.tolist(),
            "chemical_potential_meV": self.chemical_potential_meV.tolist(),
            "mean_density_per_cell": self.mean_density_per_cell.tolist(),
            "specific_heat_J_per_mol_site_K": self.specific_heat_J_per_mol_site_K.tolist(),
            "specific_heat_over_T_mJ_per_mol_site_K2": self.specific_heat_over_T_mJ_per_mol_site_K2.tolist(),
            "canonical_entropy_J_per_mol_site_K": self.canonical_entropy_J_per_mol_site_K.tolist(),
            "chi_spin_zz_emu_per_mol_site": self.chi_spin_zz_emu_per_mol_site.tolist(),
            "elapsed_s": float(self.elapsed_s),
        }


def _lanczos_reorth_hermitian(
    h_mv: Callable[[np.ndarray], np.ndarray],
    dim: int,
    v0: np.ndarray,
    m_steps: int,
    *,
    v_def: np.ndarray | None = None,
    is_complex: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full-reorthogonalization Hermitian Lanczos supporting both real (`float64`) and complex (`complex128`)."""
    dtype = np.complex128 if is_complex else np.float64
    m_cap = max(1, min(int(m_steps), int(dim)))
    q_mat = np.zeros((dim, m_cap), dtype=dtype)
    alpha = np.zeros(m_cap, dtype=np.float64)
    beta = np.zeros(max(0, m_cap - 1), dtype=np.float64)

    q0 = np.asarray(v0, dtype=dtype).copy()
    if v_def is not None and v_def.shape[1] > 0:
        q0 = q0 - v_def @ (v_def.conj().T @ q0)
        q0 = q0 - v_def @ (v_def.conj().T @ q0)
    nrm0 = float(np.linalg.norm(q0))
    if nrm0 <= 1.0e-30:
        return q_mat[:, :0], np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64)
    q_mat[:, 0] = q0 / nrm0

    m_eff = 0
    for j in range(m_cap):
        w = np.asarray(h_mv(q_mat[:, j]), dtype=dtype)
        if v_def is not None and v_def.shape[1] > 0:
            w = w - v_def @ (v_def.conj().T @ w)
        if j > 0:
            w = w - beta[j - 1] * q_mat[:, j - 1]
        al_j = float(np.real(np.vdot(q_mat[:, j], w)))
        alpha[j] = al_j
        w = w - al_j * q_mat[:, j]
        # Two-pass full Gram-Schmidt reorthogonalization
        if j > 0:
            q_prev = q_mat[:, : j + 1]
            w = w - q_prev @ (q_prev.conj().T @ w)
            w = w - q_prev @ (q_prev.conj().T @ w)
        if v_def is not None and v_def.shape[1] > 0:
            w = w - v_def @ (v_def.conj().T @ w)
        m_eff = j + 1
        if j + 1 < m_cap:
            bn = float(np.linalg.norm(w))
            if bn <= 1.0e-12 * max(1.0, abs(al_j)):
                break
            beta[j] = bn
            q_mat[:, j + 1] = w / bn

    t_mat = np.diag(alpha[:m_eff])
    if m_eff > 1:
        off = beta[: m_eff - 1]
        t_mat += np.diag(off, 1) + np.diag(off, -1)
    ew, ev = np.linalg.eigh(t_mat)
    return q_mat[:, :m_eff], ew, ev


def _solve_fermion_sector_ftlm(
    n_orb: int,
    n_up: int,
    n_dn: int,
    hops: Sequence[Tuple[int, int, complex, complex]],
    u_vec: Sequence[float],
    eps_vec: Sequence[float],
    v_bonds: Sequence[Tuple[int, int, float]],
    j_bonds: Sequence[Tuple[int, int, float]],
    p_bonds: Sequence[Tuple[int, int, float]],
    hz: float,
    spin_probes: Sequence[Tuple[int, int]],
    pair_quads: Sequence[Tuple[int, int, int, int]],
    *,
    exact_dim_threshold: int,
    n_samples: int,
    krylov_dim: int,
    n_deflate: int,
    seed: int,
    multiplicity: int = 1,
    compute_observables: bool = True,
    hz_site_vec: Sequence[float] | None = None,
) -> Dict[str, Any]:
    """Kronecker-BLAS exact or Deflated Jaklic-Prelovsek FTLM spectral decomposition for one `(n_up, n_dn)` sector."""
    from itertools import combinations

    is_complex = any(
        abs(np.imag(tu)) > 1.0e-15 or abs(np.imag(td)) > 1.0e-15 for _, _, tu, td in hops
    )
    dtype = np.complex128 if is_complex else np.float64

    def _build_basis(k_p: int) -> Tuple[List[int], Dict[int, int], np.ndarray]:
        if k_p == 0:
            return [0], {0: 0}, np.zeros((1, n_orb), dtype=np.float64)
        masks = [sum(1 << idx for idx in comb) for comb in combinations(range(n_orb), k_p)]
        lut = {m: i for i, m in enumerate(masks)}
        occ = np.array([[(m >> o) & 1 for o in range(n_orb)] for m in masks], dtype=np.float64)
        return masks, lut, occ

    def _f_sgn(mask: int, dst: int, src: int) -> float:
        lo, hi = (dst, src) if dst < src else (src, dst)
        if hi - lo <= 1:
            return 1.0
        btw = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
        return -1.0 if ((mask & btw).bit_count() & 1) else 1.0

    m_up, lut_up, occ_up = _build_basis(n_up)
    m_dn, lut_dn, occ_dn = _build_basis(n_dn)
    du, dd = len(m_up), len(m_dn)
    dim = du * dd

    def _hop_1p(
        masks: List[int], lut: Dict[int, int], dst_o: int, src_o: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        srcs, dsts, sgns = [], [], []
        for c, m in enumerate(masks):
            if ((m >> src_o) & 1) and not ((m >> dst_o) & 1):
                srcs.append(c)
                dsts.append(lut[m ^ (1 << src_o) ^ (1 << dst_o)])
                sgns.append(_f_sgn(m, dst_o, src_o))
        return (
            np.asarray(srcs, dtype=np.int32),
            np.asarray(dsts, dtype=np.int32),
            np.asarray(sgns, dtype=np.float64),
        )

    # Build 1-particle hop tables lazily for only required orbital pairs (or all pairs if measuring observables)
    hop_pairs_needed: set[Tuple[int, int]] = set()
    for u, v, _, _ in hops:
        if u != v:
            hop_pairs_needed.add((u, v))
    for u, v, jc in j_bonds:
        if abs(jc) > 1.0e-15 and u != v:
            hop_pairs_needed.add((u, v))
            hop_pairs_needed.add((v, u))
    for u, v, pc in p_bonds:
        if abs(pc) > 1.0e-15 and u != v:
            hop_pairs_needed.add((u, v))
    if compute_observables:
        for i in range(n_orb):
            for j in range(n_orb):
                if i != j:
                    hop_pairs_needed.add((i, j))

    hops_1p_u = {pair: _hop_1p(m_up, lut_up, pair[0], pair[1]) for pair in hop_pairs_needed}
    hops_1p_d = {pair: _hop_1p(m_dn, lut_dn, pair[0], pair[1]) for pair in hop_pairs_needed}

    eps_arr = np.asarray(eps_vec, dtype=np.float64)
    u_arr = np.asarray(u_vec, dtype=np.float64)
    hz_loc = (
        np.asarray(hz_site_vec, dtype=np.float64)
        if hz_site_vec is not None
        else np.zeros(n_orb, dtype=np.float64)
    )
    d1_u = occ_up @ (eps_arr - 0.5 * (hz + hz_loc))
    d1_d = occ_dn @ (eps_arr + 0.5 * (hz + hz_loc))
    diag_2p = d1_u[:, None] + d1_d[None, :] + (occ_up * u_arr[None, :]) @ occ_dn.T
    for u, v, vc in v_bonds:
        if abs(vc) <= 1.0e-15 or u == v:
            continue
        nu_m = occ_up[:, u][:, None] + occ_dn[:, u][None, :]
        nv_m = occ_up[:, v][:, None] + occ_dn[:, v][None, :]
        diag_2p = diag_2p + vc * nu_m * nv_m
    for u, v, jc in j_bonds:
        if abs(jc) <= 1.0e-15 or u == v:
            continue
        szu = 0.5 * (occ_up[:, u][:, None] - occ_dn[:, u][None, :])
        szv = 0.5 * (occ_up[:, v][:, None] - occ_dn[:, v][None, :])
        diag_2p = diag_2p + jc * szu * szv

    h1_up = np.zeros((du, du), dtype=dtype)
    h1_dn = np.zeros((dd, dd), dtype=dtype)
    for u, v, tu, td in hops:
        if u == v:
            continue
        su, du_i, sgn_u = hops_1p_u[(u, v)]
        if su.size > 0 and abs(tu) > 1.0e-15:
            tu_v = complex(tu) if is_complex else float(np.real(tu))
            h1_up[du_i, su] -= tu_v * sgn_u
            h1_up[su, du_i] -= (np.conj(tu_v) if is_complex else tu_v) * sgn_u
        sd, dd_i, sgn_d = hops_1p_d[(u, v)]
        if sd.size > 0 and abs(td) > 1.0e-15:
            td_v = complex(td) if is_complex else float(np.real(td))
            h1_dn[dd_i, sd] -= td_v * sgn_d
            h1_dn[sd, dd_i] -= (np.conj(td_v) if is_complex else td_v) * sgn_d
    h1_dn_t = h1_dn.T.copy()

    j_terms = [
        (hops_1p_u[(u, v)], hops_1p_d[(v, u)], -0.5 * float(jc))
        for u, v, jc in j_bonds
        if abs(jc) > 1.0e-15 and u != v
    ]
    p_terms = [
        (hops_1p_u[(u, v)], hops_1p_d[(u, v)], float(pc))
        for u, v, pc in p_bonds
        if abs(pc) > 1.0e-15 and u != v
    ]

    def h_mv(psi: np.ndarray) -> np.ndarray:
        x = np.asarray(psi, dtype=dtype).reshape(du, dd)
        y = diag_2p * x + h1_up @ x + x @ h1_dn_t
        for (su, r_d, sgu), (sd, c_d, sgd), coef in j_terms:
            if su.size > 0 and sd.size > 0:
                w = coef * np.outer(sgu, sgd)
                y[np.ix_(r_d, c_d)] += w * x[np.ix_(su, sd)]
                y[np.ix_(su, sd)] += w * x[np.ix_(r_d, c_d)]
        for (su, r_d, sgu), (sd, c_d, sgd), coef in p_terms:
            if su.size > 0 and sd.size > 0:
                w = coef * np.outer(sgu, sgd)
                y[np.ix_(r_d, c_d)] += w * x[np.ix_(su, sd)]
                y[np.ix_(su, sd)] += w * x[np.ix_(r_d, c_d)]
        return y.reshape(dim)

    n_sp = len(spin_probes)
    n_pp = len(pair_quads)

    def _measure_state(
        psi_vec: np.ndarray,
    ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = psi_vec.reshape(du, dd)
        x2 = np.abs(x) ** 2
        pu = np.sum(x2, axis=1)
        pd = np.sum(x2, axis=0)
        nu = occ_up.T @ pu
        nd = occ_dn.T @ pd
        up_x2 = occ_up.T @ x2
        ud_mat = up_x2 @ occ_dn
        uu_mat = (occ_up.T * pu[None, :]) @ occ_up
        dd_mat = (occ_dn.T * pd[None, :]) @ occ_dn
        nn_mat = uu_mat + dd_mat + ud_mat + ud_mat.T
        szsz_mat = 0.25 * (uu_mat + dd_mat - ud_mat - ud_mat.T)
        dbl_mean = float(np.mean(np.diag(ud_mat)))
        orb_n = nu + nd

        gu = np.diag(nu.astype(np.complex128))
        gd = np.diag(nd.astype(np.complex128))
        for i in range(n_orb):
            for j in range(i + 1, n_orb):
                su, du_i, sgu = hops_1p_u[(i, j)]
                if su.size > 0:
                    val_u = complex(np.sum(sgu[:, None] * np.conj(x[du_i, :]) * x[su, :]))
                    gu[i, j] = val_u
                    gu[j, i] = np.conj(val_u)
                sd, dd_i, sgd = hops_1p_d[(i, j)]
                if sd.size > 0:
                    val_d = complex(np.sum(sgd[None, :] * np.conj(x[:, dd_i]) * x[:, sd]))
                    gd[i, j] = val_d
                    gd[j, i] = np.conj(val_d)

        def _bilin_c(p: int, q: int, r: int, s: int) -> complex:
            if p == q and r == s:
                return complex(float(up_x2[p] @ occ_dn[:, r]))
            if p == q:
                sd, dd_i, sgd = hops_1p_d[(r, s)]
                if sd.size == 0:
                    return 0.0j
                mask_u = occ_up[:, p] > 0.5
                return complex(np.sum(sgd[None, :] * np.conj(x[mask_u][:, dd_i]) * x[mask_u][:, sd]))
            if r == s:
                su, du_i, sgu = hops_1p_u[(p, q)]
                if su.size == 0:
                    return 0.0j
                mask_d = occ_dn[:, r] > 0.5
                return complex(np.sum(sgu[:, None] * np.conj(x[du_i][:, mask_d]) * x[su][:, mask_d]))
            su, du_i, sgu = hops_1p_u[(p, q)]
            sd, dd_i, sgd = hops_1p_d[(r, s)]
            if su.size == 0 or sd.size == 0:
                return 0.0j
            return complex(np.sum(np.outer(sgu, sgd) * np.conj(x[np.ix_(du_i, dd_i)]) * x[np.ix_(su, sd)]))

        sp_vals = np.zeros(n_sp, dtype=np.float64)
        for idx_b, (u, v) in enumerate(spin_probes):
            if u == v:
                sp_vals[idx_b] = 0.75 * float(nu[u] + nd[u] - 2.0 * (up_x2[u] @ occ_dn[:, u]))
            else:
                szu = 0.5 * (occ_up[:, u][:, None] - occ_dn[:, u][None, :])
                szv = 0.5 * (occ_up[:, v][:, None] - occ_dn[:, v][None, :])
                szsz = float(np.sum(x2 * szu * szv))
                s_flip = -float(np.real(_bilin_c(u, v, v, u)))
                sp_vals[idx_b] = szsz + s_flip

        pr_vals = np.zeros(n_pp, dtype=np.complex128)
        for idx_q, (a, b, c, d) in enumerate(pair_quads):
            pr_vals[idx_q] = 0.5 * (
                _bilin_c(a, c, b, d) + _bilin_c(a, d, b, c) + _bilin_c(b, c, a, d) + _bilin_c(b, d, a, c)
            )

        return dbl_mean, orb_n, sp_vals, pr_vals, gu, gd, nn_mat, szsz_mat

    def _pack_obs(states: np.ndarray) -> Dict[str, np.ndarray] | None:
        if not compute_observables:
            return None
        k_st = states.shape[1]
        dbl = np.zeros(k_st, dtype=np.float64)
        orb_n = np.zeros((k_st, n_orb), dtype=np.float64)
        sp = np.zeros((k_st, n_sp), dtype=np.float64)
        pr = np.zeros((k_st, n_pp), dtype=np.complex128)
        gu = np.zeros((k_st, n_orb, n_orb), dtype=np.complex128)
        gd = np.zeros((k_st, n_orb, n_orb), dtype=np.complex128)
        nn = np.zeros((k_st, n_orb, n_orb), dtype=np.float64)
        szsz = np.zeros((k_st, n_orb, n_orb), dtype=np.float64)
        for m_i in range(k_st):
            dbl[m_i], orb_n[m_i], sp[m_i], pr[m_i], gu[m_i], gd[m_i], nn[m_i], szsz[m_i] = _measure_state(
                states[:, m_i]
            )
        return {"dbl": dbl, "orb_n": orb_n, "sp": sp, "pr": pr, "gu": gu, "gd": gd, "nn": nn, "szsz": szsz}

    # Exact diagonalization for small sectors
    if dim <= int(exact_dim_threshold):
        if dim == 1:
            ew = np.array([float(diag_2p[0, 0])], dtype=np.float64)
            ev = np.ones((1, 1), dtype=dtype)
        else:
            eye = np.eye(dim, dtype=dtype)
            h_dense = np.column_stack([h_mv(eye[:, j]) for j in range(dim)])
            h_dense = 0.5 * (h_dense + h_dense.conj().T)
            ew, ev = np.linalg.eigh(h_dense)
        return {
            "n_up": n_up,
            "n_dn": n_dn,
            "n_tot": n_up + n_dn,
            "sz": 0.5 * float(n_up - n_dn),
            "dim": dim,
            "dim_rem": 0,
            "multiplicity": int(multiplicity),
            "is_exact": True,
            "exact_evals": ew,
            "exact_obs": _pack_obs(ev),
            "stoch_samples": [],
        }

    # Deflated Jaklic-Prelovsek FTLM for larger sectors
    rng = np.random.default_rng(int(seed))
    v_def: np.ndarray | None = None
    e_def = np.zeros(0, dtype=np.float64)
    k_def_req = min(max(0, int(n_deflate)), dim - 1)
    if k_def_req > 0:
        v_init = (
            rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
            if is_complex
            else rng.standard_normal(dim)
        )
        m_def = min(dim, max(40, 6 * k_def_req, int(krylov_dim)))
        q_d, ew_d, ev_d = _lanczos_reorth_hermitian(h_mv, dim, v_init, m_def, is_complex=is_complex)
        span_d = (
            max(float(ew_d[-1] - ew_d[0]), 1.0e-6 * max(abs(float(ew_d[0])), abs(float(ew_d[-1]))), 1.0e-12)
            if ew_d.size >= 2
            else 1.0
        )
        kept: List[np.ndarray] = []
        for j_k in range(min(k_def_req, ew_d.size)):
            vj = q_d @ ev_d[:, j_k]
            nrm_v = float(np.linalg.norm(vj))
            if nrm_v <= 1.0e-15:
                continue
            vj /= nrm_v
            res = float(np.linalg.norm(h_mv(vj) - ew_d[j_k] * vj))
            if res <= 1.0e-5 * span_d:
                kept.append(vj)
        if kept:
            v_raw = np.column_stack(kept)
            v_def, _ = np.linalg.qr(v_raw, mode="reduced")
            hv_d = np.column_stack([h_mv(v_def[:, j]) for j in range(v_def.shape[1])])
            h_sub = v_def.conj().T @ hv_d
            h_sub = 0.5 * (h_sub + h_sub.conj().T)
            e_def, u_sub = np.linalg.eigh(h_sub)
            v_def = v_def @ u_sub

    k_keep = int(e_def.size)
    exact_obs = _pack_obs(v_def) if (k_keep > 0 and v_def is not None) else None
    dim_rem = dim - k_keep
    nr = max(2, int(n_samples))
    m_k = min(max(4, int(krylov_dim)), max(1, dim_rem))

    stoch_samples: List[Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray] | None]] = []
    if dim_rem > 0:
        for _ in range(nr):
            v0 = (
                rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
                if is_complex
                else rng.standard_normal(dim)
            )
            q_r, ew_r, ev_r = _lanczos_reorth_hermitian(
                h_mv, dim, v0, m_k, v_def=v_def, is_complex=is_complex
            )
            w_r = np.abs(ev_r[0, :]) ** 2
            w_sum = float(np.sum(w_r))
            if w_sum > 0.0:
                w_r = w_r / w_sum
            obs_r = _pack_obs(q_r @ ev_r) if compute_observables else None
            stoch_samples.append((ew_r, w_r, obs_r))

    return {
        "n_up": n_up,
        "n_dn": n_dn,
        "n_tot": n_up + n_dn,
        "sz": 0.5 * float(n_up - n_dn),
        "dim": dim,
        "dim_rem": dim_rem,
        "multiplicity": int(multiplicity),
        "is_exact": False,
        "exact_evals": e_def,
        "exact_obs": exact_obs,
        "stoch_samples": stoch_samples,
    }


def _evaluate_ftlm_sectors_at_beta_mu(
    sector_records: Sequence[Dict[str, Any]],
    beta: float,
    mu: float,
    *,
    mask_r: np.ndarray | None = None,
    compute_observables: bool = False,
    n_orb: int = 0,
    n_sp: int = 0,
    n_pp: int = 0,
    pair_quads: Sequence[Tuple[int, int, int, int]] | None = None,
) -> Dict[str, Any]:
    """Log-sum-exp stabilized evaluation of grand/canonical thermal moments from sector FTLM records."""
    # First pass: global maximum exponent `lmax = max(-beta * (E - mu * N))`
    lmax = -np.inf
    for rec in sector_records:
        shift_n = mu * float(rec["n_tot"])
        e_ex = rec["exact_evals"]
        if e_ex.size > 0:
            lmax = max(lmax, float(np.max(-beta * (e_ex - shift_n))))
        samples = rec["stoch_samples"]
        if samples:
            for r_i, (ew_r, _w_r, _obs_r) in enumerate(samples):
                if mask_r is not None and not bool(mask_r[r_i]):
                    continue
                if ew_r.size > 0:
                    lmax = max(lmax, float(np.max(-beta * (ew_r - shift_n))))

    z_s = 0.0
    e1_s = 0.0
    e2_s = 0.0
    n1_s = 0.0
    n2_s = 0.0
    en_s = 0.0
    sz1_s = 0.0
    sz2_s = 0.0
    dbl_s = 0.0
    orb_n_s = np.zeros(n_orb, dtype=np.float64) if compute_observables else None
    sp_s = np.zeros(n_sp, dtype=np.float64) if compute_observables else None
    pr_s = np.zeros(n_pp, dtype=np.complex128) if compute_observables else None
    pr_conn_sec_s = np.zeros(n_pp, dtype=np.complex128) if (compute_observables and pair_quads is not None) else None
    gu_s = np.zeros((n_orb, n_orb), dtype=np.complex128) if compute_observables else None
    gd_s = np.zeros((n_orb, n_orb), dtype=np.complex128) if compute_observables else None
    nn_s = np.zeros((n_orb, n_orb), dtype=np.float64) if compute_observables else None
    szsz_s = np.zeros((n_orb, n_orb), dtype=np.float64) if compute_observables else None

    for rec in sector_records:
        ntot = float(rec["n_tot"])
        sz = float(rec["sz"])
        mult = float(rec["multiplicity"])
        sz_eff = 0.0 if mult > 1.5 else sz
        shift_n = mu * ntot

        ws_sec = 0.0
        pr_sec = np.zeros(n_pp, dtype=np.complex128) if (compute_observables and n_pp > 0) else None
        gu_sec = np.zeros((n_orb, n_orb), dtype=np.complex128) if compute_observables else None
        gd_sec = np.zeros((n_orb, n_orb), dtype=np.complex128) if compute_observables else None

        e_ex = rec["exact_evals"]
        if e_ex.size > 0:
            w = mult * np.exp(-beta * (e_ex - shift_n) - lmax)
            ws = float(np.sum(w))
            we = float(np.dot(w, e_ex))
            z_s += ws
            ws_sec += ws
            e1_s += we
            e2_s += float(np.dot(w, e_ex * e_ex))
            n1_s += ws * ntot
            n2_s += ws * (ntot * ntot)
            en_s += we * ntot
            sz1_s += ws * sz_eff
            sz2_s += ws * (sz * sz)
            if compute_observables and rec["exact_obs"] is not None:
                ob = rec["exact_obs"]
                dbl_s += float(np.dot(w, ob["dbl"]))
                orb_n_s += w @ ob["orb_n"]
                if n_sp > 0:
                    sp_s += w @ ob["sp"]
                if n_pp > 0:
                    pr_sec += w @ ob["pr"]
                gu_sec += np.tensordot(w, ob["gu"], axes=([0], [0]))
                gd_sec += np.tensordot(w, ob["gd"], axes=([0], [0]))
                nn_s += np.tensordot(w, ob["nn"], axes=([0], [0]))
                szsz_s += np.tensordot(w, ob["szsz"], axes=([0], [0]))

        samples = rec["stoch_samples"]
        if samples and rec["dim_rem"] > 0:
            idx_list = [
                r_i for r_i in range(len(samples)) if (mask_r is None or bool(mask_r[r_i]))
            ]
            if idx_list:
                scale_r = mult * float(rec["dim_rem"]) / float(len(idx_list))
                for r_i in idx_list:
                    ew_r, wr_r, obs_r = samples[r_i]
                    w = scale_r * wr_r * np.exp(-beta * (ew_r - shift_n) - lmax)
                    ws = float(np.sum(w))
                    we = float(np.dot(w, ew_r))
                    z_s += ws
                    ws_sec += ws
                    e1_s += we
                    e2_s += float(np.dot(w, ew_r * ew_r))
                    n1_s += ws * ntot
                    n2_s += ws * (ntot * ntot)
                    en_s += we * ntot
                    sz1_s += ws * sz_eff
                    sz2_s += ws * (sz * sz)
                    if compute_observables and obs_r is not None:
                        dbl_s += float(np.dot(w, obs_r["dbl"]))
                        orb_n_s += w @ obs_r["orb_n"]
                        if n_sp > 0:
                            sp_s += w @ obs_r["sp"]
                        if n_pp > 0:
                            pr_sec += w @ obs_r["pr"]
                        gu_sec += np.tensordot(w, obs_r["gu"], axes=([0], [0]))
                        gd_sec += np.tensordot(w, obs_r["gd"], axes=([0], [0]))
                        nn_s += np.tensordot(w, obs_r["nn"], axes=([0], [0]))
                        szsz_s += np.tensordot(w, obs_r["szsz"], axes=([0], [0]))

        if compute_observables:
            if n_pp > 0 and pr_sec is not None:
                pr_s += pr_sec
                if pr_conn_sec_s is not None and pair_quads is not None and ws_sec > 1.0e-300:
                    gu_b = gu_sec / ws_sec
                    gd_b = gd_sec / ws_sec
                    for iq, (a, b, c, d) in enumerate(pair_quads):
                        wick_s = 0.5 * (
                            gu_b[a, c] * gd_b[b, d]
                            + gu_b[a, d] * gd_b[b, c]
                            + gu_b[b, c] * gd_b[a, d]
                            + gu_b[b, d] * gd_b[a, c]
                        )
                        pr_conn_sec_s[iq] += pr_sec[iq] - ws_sec * wick_s
            if mult > 1.5:
                g_sym = 0.5 * (gu_sec + gd_sec)
                gu_s += g_sym
                gd_s += g_sym
            else:
                gu_s += gu_sec
                gd_s += gd_sec

    z_safe = max(1.0e-300, z_s)
    e_avg = e1_s / z_safe
    n_avg = n1_s / z_safe
    sz_avg = sz1_s / z_safe
    var_e = max(0.0, e2_s / z_safe - e_avg * e_avg)
    var_n = max(0.0, n2_s / z_safe - n_avg * n_avg)
    cov_en = en_s / z_safe - e_avg * n_avg
    var_sz = max(0.0, sz2_s / z_safe - sz_avg * sz_avg)
    log_z = lmax + math.log(z_safe)
    out: Dict[str, Any] = {
        "log_z": log_z,
        "e_avg": e_avg,
        "n_avg": n_avg,
        "var_e": var_e,
        "var_n": var_n,
        "cov_en": cov_en,
        "var_sz": var_sz,
    }
    if compute_observables:
        out["dbl"] = dbl_s / z_safe
        out["orb_n"] = orb_n_s / z_safe
        out["sp"] = sp_s / z_safe
        out["pr"] = pr_s / z_safe
        if pr_conn_sec_s is not None:
            out["pr_conn_sec"] = pr_conn_sec_s / z_safe
        out["gu"] = gu_s / z_safe
        out["gd"] = gd_s / z_safe
        out["nn"] = nn_s / z_safe
        out["szsz"] = szsz_s / z_safe
    return out


def _logsumexp_list(vals: Sequence[float]) -> float:
    if not vals:
        return -math.inf
    m = max(vals)
    if not math.isfinite(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _solve_chemical_potential_log_space(
    sector_groups: Sequence[Sequence[Dict[str, Any]]],
    group_weights: Sequence[float],
    beta: float,
    n_target: float,
    *,
    mask_r: np.ndarray | None = None,
    mu_hint: float = 0.0,
) -> float:
    """Plateau-free log-space solver for `<N(mu)> == n_target` across finite-T FTLM sector groups."""
    # Precompute per-group, per-sector `(n_tot, log_Z_s(beta, mu=0))`
    group_data: List[Tuple[float, List[Tuple[float, float]]]] = []
    min_n = math.inf
    max_n = -math.inf
    for recs, gw in zip(sector_groups, group_weights):
        if gw <= 0.0:
            continue
        sec_list: List[Tuple[float, float]] = []
        for rec in recs:
            ntot = float(rec["n_tot"])
            mult = float(rec["multiplicity"])
            lmax = -math.inf
            e_ex = rec["exact_evals"]
            if e_ex.size > 0:
                lmax = max(lmax, float(np.max(-beta * e_ex)))
            samples = rec["stoch_samples"]
            idx_list: List[int] = []
            if samples and rec["dim_rem"] > 0:
                idx_list = [r_i for r_i in range(len(samples)) if (mask_r is None or bool(mask_r[r_i]))]
                for r_i in idx_list:
                    ew_r = samples[r_i][0]
                    if ew_r.size > 0:
                        lmax = max(lmax, float(np.max(-beta * ew_r)))
            if not math.isfinite(lmax):
                continue
            z_acc = 0.0
            if e_ex.size > 0:
                z_acc += float(np.sum(mult * np.exp(-beta * e_ex - lmax)))
            if idx_list:
                scale_r = mult * float(rec["dim_rem"]) / float(len(idx_list))
                for r_i in idx_list:
                    ew_r, wr_r, _ = samples[r_i]
                    z_acc += float(np.sum(scale_r * wr_r * np.exp(-beta * ew_r - lmax)))
            if z_acc > 0.0:
                sec_list.append((ntot, lmax + math.log(z_acc)))
                min_n = min(min_n, ntot)
                max_n = max(max_n, ntot)
        if sec_list:
            group_data.append((math.log(float(gw)), sec_list))

    if not group_data:
        return float(mu_hint)
    if n_target <= min_n + 1.0e-15:
        # Choose mu sufficiently below the lowest chemical-potential transition from min_n
        # so that every sector with N > min_n has Boltzmann weight < exp(-60) relative to min_n.
        mu_lows: List[float] = []
        for _, sl in group_data:
            lz_min = max((lzs for ntot, lzs in sl if ntot == min_n), default=None)
            if lz_min is None:
                continue
            for ntot, lzs in sl:
                if ntot > min_n:
                    mu_lows.append((lz_min - lzs) / (beta * float(ntot - min_n)))
        base_lo = min(mu_lows) if mu_lows else float(mu_hint)
        return base_lo - max(60.0 / max(beta, 1.0e-12), 1.0e4)
    if n_target >= max_n - 1.0e-15:
        mu_highs: List[float] = []
        for _, sl in group_data:
            lz_max = max((lzs for ntot, lzs in sl if ntot == max_n), default=None)
            if lz_max is None:
                continue
            for ntot, lzs in sl:
                if ntot < max_n:
                    mu_highs.append((lzs - lz_max) / (beta * float(max_n - ntot)))
        base_hi = max(mu_highs) if mu_highs else float(mu_hint)
        return base_hi + max(60.0 / max(beta, 1.0e-12), 1.0e4)

    single_group = len(group_data) == 1

    def _f_log_balance(mu_v: float) -> float:
        pos_terms: List[float] = []
        neg_terms: List[float] = []
        if single_group:
            _, sl = group_data[0]
            for ntot, lzs in sl:
                dn = ntot - n_target
                if dn > 1.0e-14:
                    pos_terms.append(math.log(dn) + lzs + beta * mu_v * ntot)
                elif dn < -1.0e-14:
                    neg_terms.append(math.log(-dn) + lzs + beta * mu_v * ntot)
        else:
            for log_w, sl in group_data:
                log_za = _logsumexp_list([lzs + beta * mu_v * ntot for ntot, lzs in sl])
                for ntot, lzs in sl:
                    dn = ntot - n_target
                    if dn > 1.0e-14:
                        pos_terms.append(log_w + math.log(dn) + lzs + beta * mu_v * ntot - log_za)
                    elif dn < -1.0e-14:
                        neg_terms.append(log_w + math.log(-dn) + lzs + beta * mu_v * ntot - log_za)
        return _logsumexp_list(pos_terms) - _logsumexp_list(neg_terms)

    span = 2000.0
    lo = float(mu_hint) - span
    hi = float(mu_hint) + span
    f_lo = _f_log_balance(lo)
    f_hi = _f_log_balance(hi)
    for _ in range(16):
        if f_lo <= 0.0 <= f_hi:
            break
        span *= 2.5
        if f_lo > 0.0:
            hi, f_hi = lo, f_lo
            lo -= span
            f_lo = _f_log_balance(lo)
        elif f_hi < 0.0:
            lo, f_lo = hi, f_hi
            hi += span
            f_hi = _f_log_balance(hi)
    if f_lo >= 0.0:
        return lo
    if f_hi <= 0.0:
        return hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f_mid = _f_log_balance(mid)
        if abs(f_mid) <= 1.0e-13 or (hi - lo) <= 1.0e-12 * max(1.0, abs(mid)):
            return mid
        if f_mid < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _bisect_chemical_potential(
    n_eval_fn: Callable[[float], float],
    n_target: float,
    mu_hint: float = 0.0,
    span_init: float = 2000.0,
) -> float:
    """Finds `mu` such that `n_eval_fn(mu) == n_target` using bracket expansion + 60-step bisection."""
    lo = float(mu_hint) - float(span_init)
    hi = float(mu_hint) + float(span_init)
    n_lo = float(n_eval_fn(lo))
    n_hi = float(n_eval_fn(hi))
    step = float(span_init)
    for _ in range(12):
        if n_lo <= n_target <= n_hi:
            break
        step *= 2.5
        if n_lo > n_target:
            hi, n_hi = lo, n_lo
            lo -= step
            n_lo = float(n_eval_fn(lo))
        elif n_hi < n_target:
            lo, n_lo = hi, n_hi
            hi += step
            n_hi = float(n_eval_fn(hi))
    if n_lo >= n_target:
        return lo
    if n_hi <= n_target:
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        n_mid = float(n_eval_fn(mid))
        if abs(n_mid - n_target) <= 1.0e-11:
            return mid
        if n_mid < n_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run_fermion_ftlm_thermodynamics(
    model: Any,
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    ensemble: str = "canonical_n",
    target_n_elec: float | None = None,
    n_elec_window: int | None = None,
    energy_unit: str = "meV",
    g_z: float | None = None,
    orbitals_per_site: int | None = None,
    exact_dim_threshold: int = 512,
    n_samples: int = 16,
    krylov_dim: int = 45,
    n_deflate: int = 4,
    spin_probe_bonds: Sequence[Tuple[int, int]] | None = None,
    pair_probe_quads: Sequence[Tuple[int, int, int, int]] | None = None,
    pair_probe_labels: Sequence[str] | None = None,
    compute_observables: bool = True,
    seed: int = 42,
) -> FermionFTLMResult:
    """
    Kronecker-BLAS Deflated Finite-Temperature Lanczos Method (FTLM) for correlated multi-orbital fermions
    supporting real and complex (twisted-boundary) hoppings, full 2-orbital Kanamori + intersite `V`/`J`,
    and three thermodynamic ensembles:
      - `ensemble="fixed_sector"`: single `(n_up, n_down)` sector (`chi_spin_zz == 0`),
      - `ensemble="canonical_n"`: all `(n_up, n_down)` sectors at fixed `n_up + n_down == N_e`
        (unlocking full singlet-triplet spin susceptibility `chi_spin_zz(T)`),
      - `ensemble="grand_canonical"`: multi-`N` grand-canonical ensemble solving `mu(T)` to match
        `target_n_elec` with exact fixed-mean-`N` specific heat variance correction
        `C_{V,<N>} = k_B beta^2 [Var(E) - Cov(E, N)^2 / Var(N)]`.

    `g_z` is the g factor of `chi_spin_zz`. Without it, a `SpinModelSpec` gives its own (`moment_g_tensor()`),
    and every other model gets 2. Values per orbital count the orbitals that remain after `vacancy_sites`; the
    arrays over orbitals keep the numbering of the model, with 0 at a removed site.
    """
    t0 = time.perf_counter()
    if g_z is None:
        g_z = float(np.linalg.norm(model.moment_g_tensor()[2])) if isinstance(model, SpinModelSpec) else 2.0
    with scoped_solver_run(
        action="run_fermion_ftlm_thermodynamics",
        family="fermion_ftlm",
        solver="fermion_ftlm_python",
    ):
        return _run_fermion_ftlm_thermodynamics_impl(
            model,
            temperatures_K,
            ensemble=ensemble,
            target_n_elec=target_n_elec,
            n_elec_window=n_elec_window,
            energy_unit=energy_unit,
            g_z=g_z,
            orbitals_per_site=orbitals_per_site,
            exact_dim_threshold=exact_dim_threshold,
            n_samples=n_samples,
            krylov_dim=krylov_dim,
            n_deflate=n_deflate,
            spin_probe_bonds=spin_probe_bonds,
            pair_probe_quads=pair_probe_quads,
            pair_probe_labels=pair_probe_labels,
            compute_observables=compute_observables,
            seed=seed,
            t0=t0,
        )


def _run_fermion_ftlm_thermodynamics_impl(
    model: Any,
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    ensemble: str,
    target_n_elec: float | None,
    n_elec_window: int | None,
    energy_unit: str,
    g_z: float,
    orbitals_per_site: int | None,
    exact_dim_threshold: int,
    n_samples: int,
    krylov_dim: int,
    n_deflate: int,
    spin_probe_bonds: Sequence[Tuple[int, int]] | None,
    pair_probe_quads: Sequence[Tuple[int, int, int, int]] | None,
    pair_probe_labels: Sequence[str] | None,
    compute_observables: bool,
    seed: int,
    t0: float,
) -> FermionFTLMResult:
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or not np.all(np.isfinite(temps)) or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must be non-empty, finite, and strictly positive.")
    nt = int(temps.size)
    betas = 1.0 / (KB_MEV_PER_K * temps)
    e_scale = float(energy_to_mev(1.0, energy_unit))

    ens = str(ensemble).strip().lower()
    if ens not in ("fixed_sector", "canonical_n", "grand_canonical"):
        raise ValueError(
            f"Unsupported ensemble {ensemble!r}; expected 'fixed_sector', 'canonical_n', or 'grand_canonical'."
        )

    resolved_model, orig_to_mps = _resolve_fermion_model_and_perm(model)
    ext_f = _extract_fermion_sector_inputs(resolved_model, e_scale)
    if len(ext_f) == 14:
        (
            n_orb,
            n_up_0,
            n_dn_0,
            hops,
            u_vec,
            eps_vec,
            v_bonds,
            j_bonds,
            p_bonds,
            hz_meV,
            def_sp,
            def_plbl,
            def_pquad,
            hz_site_vec,
        ) = ext_f
    else:
        (
            n_orb,
            n_up_0,
            n_dn_0,
            hops,
            u_vec,
            eps_vec,
            v_bonds,
            j_bonds,
            p_bonds,
            hz_meV,
            def_sp,
            def_plbl,
            def_pquad,
        ) = ext_f
        hz_site_vec = [0.0] * n_orb

    if orbitals_per_site is not None:
        ops_eff = int(orbitals_per_site)
        if ops_eff < 1 or (n_orb % ops_eff) != 0:
            raise ValueError(f"orbitals_per_site={ops_eff} must be >= 1 and divide n_orbitals={n_orb}.")
        n_phys_sites = n_orb // ops_eff
    else:
        ops_eff = max(1, int(getattr(resolved_model, "orbitals_per_site", 1)))
        n_phys_sites = int(getattr(resolved_model, "n_physical_sites", max(1, n_orb // ops_eff)))
        if n_phys_sites < 1:
            n_phys_sites = n_orb

    sp_bonds = [(int(u), int(v)) for u, v in (spin_probe_bonds if spin_probe_bonds is not None else def_sp)]
    _check_probe_orbitals("spin_probe_bonds", sp_bonds, n_orb, orig_to_mps)
    if pair_probe_quads is not None:
        p_quads = [(int(a), int(b), int(c), int(d)) for a, b, c, d in pair_probe_quads]
        _check_probe_orbitals("pair_probe_quads", p_quads, n_orb, orig_to_mps)
        p_lbls = (
            [str(x) for x in pair_probe_labels]
            if pair_probe_labels is not None
            else [f"pair({a},{b})_({c},{d})" for a, b, c, d in p_quads]
        )
    else:
        p_quads = def_pquad
        p_lbls = def_plbl
    if orig_to_mps is not None:
        sp_bonds_int = [(int(orig_to_mps[u]), int(orig_to_mps[v])) for u, v in sp_bonds]
        p_quads_int = [
            (int(orig_to_mps[a]), int(orig_to_mps[b]), int(orig_to_mps[c]), int(orig_to_mps[d]))
            for a, b, c, d in p_quads
        ]
    else:
        sp_bonds_int = sp_bonds
        p_quads_int = p_quads
    n_sp = len(sp_bonds)
    n_pp = len(p_quads)

    n_target = float(n_up_0 + n_dn_0) if target_n_elec is None else float(target_n_elec)
    has_site_hz = hz_site_vec is not None and any(abs(float(x)) > 1.0e-15 for x in hz_site_vec)
    spin_sym = (
        (not has_site_hz)
        and abs(hz_meV) <= 1.0e-15
        and all(abs(tu - td) <= 1.0e-15 for _, _, tu, td in hops)
    )

    # Assemble sector list `(nu, nd, multiplicity)`
    sector_specs: List[Tuple[int, int, int]] = []
    sectors_all: List[Tuple[int, int]] = []
    if ens == "fixed_sector":
        if target_n_elec is not None and abs(float(target_n_elec) - float(n_up_0 + n_dn_0)) > 1.0e-9:
            raise ValueError(
                f"ensemble='fixed_sector' fixes the model sector (n_up={n_up_0}, n_down={n_dn_0}, "
                f"N={n_up_0 + n_dn_0}), which conflicts with target_n_elec={float(target_n_elec):g}."
            )
        n_target = float(n_up_0 + n_dn_0)
        sector_specs.append((n_up_0, n_dn_0, 1))
        sectors_all.append((n_up_0, n_dn_0))
    elif ens == "canonical_n":
        if not math.isfinite(n_target) or abs(n_target - round(n_target)) > 1.0e-9:
            raise ValueError(
                f"ensemble='canonical_n' requires an integer target_n_elec (got {n_target:g}); "
                "use ensemble='grand_canonical' for non-integer average fillings."
            )
        n_int = int(round(n_target))
        if not (0 <= n_int <= 2 * n_orb):
            raise ValueError(f"target_n_elec={n_target:g} out of range [0, {2 * n_orb}].")
        for nu in range(max(0, n_int - n_orb), min(n_orb, n_int) + 1):
            nd = n_int - nu
            sectors_all.append((nu, nd))
            if spin_sym:
                if nu > nd:
                    sector_specs.append((nu, nd, 2))
                elif nu == nd:
                    sector_specs.append((nu, nd, 1))
            else:
                sector_specs.append((nu, nd, 1))
    else:
        if not (0.0 <= n_target <= float(2 * n_orb)):
            raise ValueError(f"target_n_elec={n_target:g} out of range [0, {2 * n_orb}].")
        if n_elec_window is None:
            n_lo_w, n_hi_w = 0, 2 * n_orb
        else:
            w_int = max(1, int(n_elec_window))
            n_lo_w = max(0, int(math.floor(n_target)) - w_int)
            n_hi_w = min(2 * n_orb, int(math.ceil(n_target)) + w_int)
        for n_int in range(n_lo_w, n_hi_w + 1):
            for nu in range(max(0, n_int - n_orb), min(n_orb, n_int) + 1):
                nd = n_int - nu
                sectors_all.append((nu, nd))
                if spin_sym:
                    if nu > nd:
                        sector_specs.append((nu, nd, 2))
                    elif nu == nd:
                        sector_specs.append((nu, nd, 1))
                else:
                    sector_specs.append((nu, nd, 1))

    nr = max(2, int(n_samples))
    sector_records: List[Dict[str, Any]] = []
    tot_dim = 0
    for idx_s, (nu, nd, mult) in enumerate(sector_specs):
        rec = _solve_fermion_sector_ftlm(
            n_orb,
            nu,
            nd,
            hops,
            u_vec,
            eps_vec,
            v_bonds,
            j_bonds,
            p_bonds,
            hz_meV,
            sp_bonds_int,
            p_quads_int,
            exact_dim_threshold=int(exact_dim_threshold),
            n_samples=nr,
            krylov_dim=int(krylov_dim),
            n_deflate=int(n_deflate),
            seed=int(seed) + 1009 * idx_s,
            multiplicity=mult,
            compute_observables=bool(compute_observables),
            hz_site_vec=hz_site_vec,
        )
        sector_records.append(rec)
        tot_dim += int(rec["dim"]) * int(mult)

    any_exact = any(r["is_exact"] for r in sector_records)
    any_stoch = any(not r["is_exact"] for r in sector_records)
    if any_exact and not any_stoch:
        method_used = "exact_sector"
    elif any_stoch and not any_exact:
        method_used = "ftlm_deflated"
    else:
        method_used = "ftlm_mixed"

    def _eval_subset(
        mask_r: np.ndarray | None,
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        mu_v = np.zeros(nt, dtype=np.float64)
        n_v = np.zeros(nt, dtype=np.float64)
        u_v = np.zeros(nt, dtype=np.float64)
        cv_orb_v = np.zeros(nt, dtype=np.float64)
        s_orb_v = np.zeros(nt, dtype=np.float64)
        chi_orb_v = np.zeros(nt, dtype=np.float64)
        dbl_v = np.zeros(nt, dtype=np.float64)
        orbn_v = np.zeros((nt, n_orb), dtype=np.float64)
        sp_v = np.zeros((nt, n_sp), dtype=np.float64)
        pr_raw_v = np.zeros((nt, n_pp), dtype=np.float64)
        pr_conn_v = np.zeros((nt, n_pp), dtype=np.float64)
        nn_raw_v = np.zeros((nt, n_orb, n_orb), dtype=np.float64)
        nn_conn_v = np.zeros((nt, n_orb, n_orb), dtype=np.float64)

        mu_hint = 0.0
        for ti in range(nt):
            bt = float(betas[ti])
            if ens == "grand_canonical":
                mu_ti = _solve_chemical_potential_log_space(
                    [sector_records], [1.0], bt, n_target, mask_r=mask_r, mu_hint=mu_hint
                )
                mu_hint = mu_ti
            else:
                mu_ti = 0.0

            st = _evaluate_ftlm_sectors_at_beta_mu(
                sector_records,
                bt,
                mu_ti,
                mask_r=mask_r,
                compute_observables=bool(compute_observables),
                n_orb=n_orb,
                n_sp=n_sp,
                n_pp=n_pp,
                pair_quads=(p_quads_int if compute_observables else None),
            )
            mu_v[ti] = mu_ti
            n_v[ti] = st["n_avg"]
            u_v[ti] = st["e_avg"] / float(n_orb)
            if ens == "grand_canonical" and st["var_n"] > 1.0e-14:
                var_e_eff = max(0.0, st["var_e"] - (st["cov_en"] ** 2) / st["var_n"])
            else:
                var_e_eff = st["var_e"]
            cv_orb_v[ti] = R_GAS_J_PER_MOL_K * (bt * bt * var_e_eff / float(n_orb))
            s_tot = st["log_z"] + bt * (st["e_avg"] - mu_ti * st["n_avg"])
            s_orb_v[ti] = R_GAS_J_PER_MOL_K * (s_tot / float(n_orb))
            chi_orb_v[ti] = CHI_ION_MEV_TO_EMU_PER_MOL * (bt * (float(g_z) ** 2) * st["var_sz"] / float(n_orb))

            if compute_observables:
                dbl_v[ti] = st["dbl"]
                orbn_v[ti] = st["orb_n"]
                nn_raw_v[ti] = st["nn"]
                nn_conn_v[ti] = st["nn"] - np.outer(st["orb_n"], st["orb_n"])
                if n_sp > 0:
                    sp_v[ti] = st["sp"]
                if n_pp > 0:
                    pr_raw_v[ti] = np.real(st["pr"])
                    if ens != "grand_canonical" and "pr_conn_sec" in st:
                        pr_conn_v[ti] = np.real(st["pr_conn_sec"])
                    else:
                        gu = st["gu"]
                        gd = st["gd"]
                        for iq, (a, b, c, d) in enumerate(p_quads_int):
                            wick = 0.5 * float(
                                np.real(
                                    gu[a, c] * gd[b, d]
                                    + gu[a, d] * gd[b, c]
                                    + gu[b, c] * gd[a, d]
                                    + gu[b, d] * gd[a, c]
                                )
                            )
                            pr_conn_v[ti, iq] = pr_raw_v[ti, iq] - wick

        return (
            mu_v,
            n_v,
            u_v,
            cv_orb_v,
            s_orb_v,
            chi_orb_v,
            dbl_v,
            orbn_v,
            sp_v,
            pr_raw_v,
            pr_conn_v,
            nn_raw_v,
            nn_conn_v,
        )

    full_mask = np.ones(nr, dtype=bool)
    (
        mu_f,
        n_f,
        u_f,
        cv_orb_f,
        s_orb_f,
        chi_orb_f,
        dbl_f,
        orbn_f,
        sp_f,
        pr_raw_f,
        pr_conn_f,
        nn_raw_f,
        nn_conn_f,
    ) = _eval_subset(full_mask)
    site_scale = float(n_orb) / float(n_phys_sites)

    if any_stoch:
        jk_u = np.zeros((nr, nt), dtype=np.float64)
        jk_cv = np.zeros((nr, nt), dtype=np.float64)
        jk_chi = np.zeros((nr, nt), dtype=np.float64)
        jk_dbl = np.zeros((nr, nt), dtype=np.float64)
        jk_pr = np.zeros((nr, nt, n_pp), dtype=np.float64)
        for r_i in range(nr):
            m_sub = full_mask.copy()
            m_sub[r_i] = False
            _, _, u_s, cv_s, _, ch_s, db_s, _, _, _, pr_s, _, _ = _eval_subset(m_sub)
            jk_u[r_i] = u_s
            jk_cv[r_i] = cv_s
            jk_chi[r_i] = ch_s
            jk_dbl[r_i] = db_s
            if n_pp > 0:
                jk_pr[r_i] = pr_s
        fac = float(nr - 1) / float(nr)
        u_err = np.sqrt(fac * np.sum((jk_u - np.mean(jk_u, axis=0, keepdims=True)) ** 2, axis=0))
        cv_err = np.sqrt(fac * np.sum((jk_cv - np.mean(jk_cv, axis=0, keepdims=True)) ** 2, axis=0))
        chi_site_err = site_scale * np.sqrt(fac * np.sum((jk_chi - np.mean(jk_chi, axis=0, keepdims=True)) ** 2, axis=0))
        dbl_err = np.sqrt(fac * np.sum((jk_dbl - np.mean(jk_dbl, axis=0, keepdims=True)) ** 2, axis=0))
        pr_err = (
            np.sqrt(fac * np.sum((jk_pr - np.mean(jk_pr, axis=0, keepdims=True)) ** 2, axis=0))
            if n_pp > 0
            else np.zeros((nt, 0), dtype=np.float64)
        )
    else:
        u_err = np.zeros(nt, dtype=np.float64)
        cv_err = np.zeros(nt, dtype=np.float64)
        chi_site_err = np.zeros(nt, dtype=np.float64)
        dbl_err = np.zeros(nt, dtype=np.float64)
        pr_err = np.zeros((nt, n_pp), dtype=np.float64)

    cv_site = site_scale * cv_orb_f
    s_site = site_scale * s_orb_f
    chi_site = site_scale * chi_orb_f
    if compute_observables:
        orbn_f = _to_user_orbitals(orbn_f, orig_to_mps)
        nn_raw_f = _to_user_orbitals(nn_raw_f, orig_to_mps, n_axes=2)
        nn_conn_f = _to_user_orbitals(nn_conn_f, orig_to_mps, n_axes=2)

    return FermionFTLMResult(
        method_used=method_used,
        ensemble=ens,
        n_orbitals=n_orb,
        n_physical_sites=n_phys_sites,
        orbitals_per_site=ops_eff,
        n_elec_target=n_target,
        sectors_used=sectors_all,
        total_hilbert_dim=tot_dim,
        n_samples=nr if any_stoch else 0,
        krylov_dim=int(krylov_dim),
        n_deflate=int(n_deflate),
        temperatures_K=temps,
        chemical_potential_meV=mu_f,
        mean_electron_count=n_f,
        internal_energy_per_orbital_meV=u_f,
        internal_energy_err_meV=u_err,
        specific_heat_J_per_mol_K=cv_orb_f,
        specific_heat_err_J_per_mol_K=cv_err,
        specific_heat_J_per_mol_site_K=cv_site,
        specific_heat_over_T_mJ_per_mol_site_K2=1000.0 * cv_site / temps,
        canonical_entropy_J_per_mol_K=s_orb_f,
        canonical_entropy_J_per_mol_site_K=s_site,
        chi_spin_zz_emu_per_mol_orb=chi_orb_f,
        chi_spin_zz_emu_per_mol_site=chi_site,
        chi_spin_zz_err_emu_per_mol_site=chi_site_err,
        double_occupancy=(dbl_f if compute_observables else None),
        double_occupancy_err=(dbl_err if compute_observables else None),
        orbital_density=(orbn_f if compute_observables else None),
        spin_probe_bonds=(sp_bonds if compute_observables else []),
        spin_bond_corr=(sp_f if compute_observables else None),
        pair_probe_labels=(p_lbls if compute_observables else []),
        pair_probe_quads=(p_quads if compute_observables else []),
        pair_singlet_raw=(pr_raw_f if compute_observables else None),
        pair_singlet_conn=(pr_conn_f if compute_observables else None),
        pair_singlet_conn_err=(pr_err if compute_observables else None),
        density_corr_raw=(nn_raw_f if compute_observables else None),
        density_corr_conn=(nn_conn_f if compute_observables else None),
        elapsed_s=time.perf_counter() - t0,
    )


def run_twist_averaged_fermion_thermodynamics(
    wtb: Any,
    kernel: Any | None = None,
    *,
    temperatures_K: Sequence[float] | np.ndarray,
    shape: Sequence[int] = (2, 2),
    n_twist_grid: Sequence[int] | int = 4,
    target_density: float | None = None,
    bc: Sequence[str] | str = "periodic",
    hubbard_u: float | Sequence[float] | None = None,
    hz: float = 0.0,
    g_z: float = 2.0,
    shift_fermi: bool = True,
    exact_dim_threshold: int = 512,
    n_samples: int = 12,
    krylov_dim: int = 40,
    n_deflate: int = 4,
    n_elec_window: int | None = None,
    compute_observables: bool = False,
    spin_probe_bonds: Sequence[Tuple[int, int]] | None = None,
    pair_probe_quads: Sequence[Tuple[int, int, int, int]] | None = None,
    pair_probe_labels: Sequence[str] | None = None,
    structure_factor_q_points: Sequence[Sequence[float]] | np.ndarray | None = None,
    seed: int = 42,
) -> TwistAveragedThermodynamicsResult:
    """
    Grand-Canonical Twist-Averaged (GCTA) metallic thermodynamics for a `(WannierTightBinding, InteractionKernel)`
    cluster over a midpoint Brillouin-zone twist grid `n_twist_grid`.

    At each temperature `T`, a global chemical potential `mu(T)` is solved across all twist clusters so that
    the twist-averaged electron density per unit cell equals `target_density`, and the specific heat is evaluated
    with the exact fixed-mean-`N` variance correction:
        `C_{V,<N>}(T) = k_B beta^2 [mean_alpha Var_alpha(E) - (mean_alpha Cov_alpha(E, N))^2 / (mean_alpha Var_alpha(N))]`.
    At `U = 0`, this recovers the exact Bloch Fermi-Dirac `C_V(T)/T` and Pauli `chi_s(T)` on the expanded
    `(L_x * N_tw_x) x (L_y * N_tw_y) x ...` momentum mesh to machine precision.

    When `compute_observables=True` (or probe bonds/quads or `structure_factor_q_points` are given),
    evaluates per-twist Wick-subtracted connected pairing `P_conn(T)`, connected density-density
    correlations `<n_i n_j> - <n_i><n_j>`, and optional cell-level charge/spin structure factors
    `S_n(q, T)` and `S_s(q, T)` at momenta `q` [rad / primitive lattice vector].
    """
    with scoped_solver_run(
        action="run_twist_averaged_fermion_thermodynamics",
        family="fermion_ftlm",
        solver="fermion_gcta_python",
    ):
        return _run_twist_averaged_fermion_thermodynamics_impl(
            wtb,
            kernel,
            temperatures_K=temperatures_K,
            shape=shape,
            n_twist_grid=n_twist_grid,
            target_density=target_density,
            bc=bc,
            hubbard_u=hubbard_u,
            hz=hz,
            g_z=g_z,
            shift_fermi=shift_fermi,
            exact_dim_threshold=exact_dim_threshold,
            n_samples=n_samples,
            krylov_dim=krylov_dim,
            n_deflate=n_deflate,
            n_elec_window=n_elec_window,
            compute_observables=compute_observables,
            spin_probe_bonds=spin_probe_bonds,
            pair_probe_quads=pair_probe_quads,
            pair_probe_labels=pair_probe_labels,
            structure_factor_q_points=structure_factor_q_points,
            seed=seed,
        )


def _run_twist_averaged_fermion_thermodynamics_impl(
    wtb: Any,
    kernel: Any | None = None,
    *,
    temperatures_K: Sequence[float] | np.ndarray,
    shape: Sequence[int] = (2, 2),
    n_twist_grid: Sequence[int] | int = 4,
    target_density: float | None = None,
    bc: Sequence[str] | str = "periodic",
    hubbard_u: float | Sequence[float] | None = None,
    hz: float = 0.0,
    g_z: float = 2.0,
    shift_fermi: bool = True,
    exact_dim_threshold: int = 512,
    n_samples: int = 12,
    krylov_dim: int = 40,
    n_deflate: int = 4,
    n_elec_window: int | None = None,
    compute_observables: bool = False,
    spin_probe_bonds: Sequence[Tuple[int, int]] | None = None,
    pair_probe_quads: Sequence[Tuple[int, int, int, int]] | None = None,
    pair_probe_labels: Sequence[str] | None = None,
    structure_factor_q_points: Sequence[Sequence[float]] | np.ndarray | None = None,
    seed: int = 42,
) -> TwistAveragedThermodynamicsResult:
    from itertools import product
    from .lattice_graph import FermionGraphModel

    t0 = time.perf_counter()
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or not np.all(np.isfinite(temps)) or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must be non-empty, finite, and strictly positive.")
    nt = int(temps.size)
    betas = 1.0 / (KB_MEV_PER_K * temps)

    shp_raw = tuple(int(x) for x in shape)
    dim_in = len(shp_raw)
    if isinstance(n_twist_grid, int):
        tw_grid = tuple(max(1, int(n_twist_grid)) for _ in range(dim_in))
    else:
        tw_grid = tuple(max(1, int(x)) for x in n_twist_grid)
        if len(tw_grid) != dim_in:
            raise ValueError(f"n_twist_grid {n_twist_grid!r} must match len(shape) == {dim_in}.")

    if isinstance(bc, str):
        p_flag = bc.strip().lower() in ("periodic", "torus", "pbc")
        bc_flags = tuple(p_flag for _ in range(dim_in))
    else:
        bc_flags = tuple(str(b).strip().lower() in ("periodic", "torus", "pbc") for b in bc)
        if len(bc_flags) != dim_in:
            raise ValueError(f"bc {bc!r} must match len(shape) == {dim_in}.")

    need_obs = bool(
        compute_observables
        or spin_probe_bonds is not None
        or pair_probe_quads is not None
        or structure_factor_q_points is not None
    )
    q_arr: np.ndarray | None = None
    if structure_factor_q_points is not None:
        q_arr = np.asarray(structure_factor_q_points, dtype=np.float64)
        if q_arr.ndim == 1 and dim_in == 1:
            q_arr = q_arr.reshape(-1, 1)
        if q_arr.ndim != 2 or q_arr.shape[1] != dim_in:
            raise ValueError(
                f"structure_factor_q_points must have shape (n_q, {dim_in}), got {q_arr.shape}."
            )
        for q_pt in q_arr:
            for ax in range(dim_in):
                if bc_flags[ax]:
                    m_q = float(q_pt[ax]) * float(shp_raw[ax]) / (2.0 * math.pi)
                    if abs(m_q - round(m_q)) > 1.0e-5:
                        raise ValueError(
                            f"structure_factor_q_points entry {q_pt.tolist()} is not commensurate with "
                            f"periodic cluster shape={shp_raw} along axis {ax} (q*L/(2*pi)={m_q:.4f})."
                        )

    axes_twists = [
        [2.0 * math.pi * (m + 0.5) / float(tw_grid[ax]) for m in range(tw_grid[ax])]
        if bc_flags[ax]
        else [0.0]
        for ax in range(dim_in)
    ]
    all_twists = list(product(*axes_twists))
    n_tw_total = len(all_twists)

    # Fold time-reversal pairs Phi <-> -Phi (mod 2pi) when H(R) is real and hz == 0
    is_tr_sym = (
        abs(float(hz)) <= 1.0e-15
        and float(np.max(np.abs(np.imag(np.asarray(wtb.h_r_meV, dtype=np.complex128))))) <= 1.0e-12
    )
    unique_twists: List[Tuple[float, ...]] = []
    twist_counts: List[int] = []
    if is_tr_sym:
        seen: Dict[Tuple[int, ...], int] = {}
        two_pi = 2.0 * math.pi
        for phi in all_twists:
            key = tuple(int(round(((x % two_pi) / two_pi) * 1_000_000)) % 1_000_000 for x in phi)
            neg_key = tuple((-k) % 1_000_000 for k in key)
            canon = min(key, neg_key)
            if canon in seen:
                twist_counts[seen[canon]] += 1
            else:
                seen[canon] = len(unique_twists)
                unique_twists.append(tuple(float(x) for x in phi))
                twist_counts.append(1)
    else:
        unique_twists = [tuple(float(x) for x in phi) for phi in all_twists]
        twist_counts = [1] * n_tw_total

    twist_weights = np.asarray(twist_counts, dtype=np.float64) / float(n_tw_total)

    n_cells = int(math.prod(shp_raw))
    m_orb = int(wtb.num_wann)
    n_orb_tot = n_cells * m_orb
    dens_tgt = float(m_orb) if target_density is None else float(target_density)
    n_elec_cluster_tgt = dens_tgt * float(n_cells)
    if not (0.0 <= n_elec_cluster_tgt <= float(2 * n_orb_tot)):
        raise ValueError(f"target_density={dens_tgt:g} out of range [0, {2 * m_orb}].")

    if n_elec_window is None:
        n_lo_w, n_hi_w = 0, 2 * n_orb_tot
    else:
        w_int = max(1, int(n_elec_window))
        n_lo_w = max(0, int(math.floor(n_elec_cluster_tgt)) - w_int)
        n_hi_w = min(2 * n_orb_tot, int(math.ceil(n_elec_cluster_tgt)) + w_int)

    # Pre-solve sector spectra for each unique twist
    twist_records: List[List[Dict[str, Any]]] = []
    n_phys_sites_cluster = n_orb_tot
    ops_eff = 1
    sp_bonds: List[Tuple[int, int]] = []
    p_quads: List[Tuple[int, int, int, int]] = []
    p_lbls: List[str] = []
    for t_idx, phi in enumerate(unique_twists):
        m_tw = FermionGraphModel.from_wannier_cluster(
            wtb,
            kernel,
            shape=shp_raw,
            bc=bc,
            twist_phases=phi,
            hubbard_u=hubbard_u,
            hz=hz,
            shift_fermi=shift_fermi,
            optimize_1d_ordering=False,
        )
        (
            n_orb_m,
            _nu0,
            _nd0,
            hops_m,
            u_vec_m,
            eps_vec_m,
            v_bonds_m,
            j_bonds_m,
            p_bonds_m,
            hz_m,
            def_sp_m,
            def_pl_m,
            def_pq_m,
        ) = _extract_fermion_sector_inputs(m_tw, 1.0)
        if t_idx == 0:
            n_phys_sites_cluster = int(m_tw.n_physical_sites)
            ops_eff = int(m_tw.orbitals_per_site)
            if need_obs:
                sp_bonds = (
                    [(int(u), int(v)) for u, v in spin_probe_bonds]
                    if spin_probe_bonds is not None
                    else list(def_sp_m)
                )
                p_quads = (
                    [(int(a), int(b), int(c), int(d)) for a, b, c, d in pair_probe_quads]
                    if pair_probe_quads is not None
                    else list(def_pq_m)
                )
                if pair_probe_labels is not None:
                    p_lbls = [str(x) for x in pair_probe_labels]
                elif pair_probe_quads is not None:
                    p_lbls = [f"pair_{i}" for i in range(len(p_quads))]
                else:
                    p_lbls = list(def_pl_m)
        spin_sym_m = abs(hz_m) <= 1.0e-15 and all(abs(tu - td) <= 1.0e-15 for _, _, tu, td in hops_m)
        sec_recs_tw: List[Dict[str, Any]] = []
        s_counter = 0
        for n_int in range(n_lo_w, n_hi_w + 1):
            for nu in range(max(0, n_int - n_orb_m), min(n_orb_m, n_int) + 1):
                nd = n_int - nu
                if spin_sym_m:
                    if nu < nd:
                        continue
                    mult = 2 if nu > nd else 1
                else:
                    mult = 1
                rec = _solve_fermion_sector_ftlm(
                    n_orb_m,
                    nu,
                    nd,
                    hops_m,
                    u_vec_m,
                    eps_vec_m,
                    v_bonds_m,
                    j_bonds_m,
                    p_bonds_m,
                    hz_m,
                    sp_bonds if need_obs else [],
                    p_quads if need_obs else [],
                    exact_dim_threshold=int(exact_dim_threshold),
                    n_samples=max(2, int(n_samples)),
                    krylov_dim=int(krylov_dim),
                    n_deflate=int(n_deflate),
                    seed=int(seed) + 10007 * t_idx + 131 * s_counter,
                    multiplicity=mult,
                    compute_observables=need_obs,
                )
                sec_recs_tw.append(rec)
                s_counter += 1
        twist_records.append(sec_recs_tw)

    n_sp = len(sp_bonds)
    n_pp = len(p_quads)

    # Exact snake cell coordinates matching FermionGraphModel.from_wannier_cluster(..., optimize_1d_ordering=False)
    cell_coords: np.ndarray | None = None
    cells_3d: List[Tuple[int, int, int]] = []
    if need_obs or q_arr is not None:
        shp3 = shp_raw + (1,) * (3 - dim_in)
        for r0 in range(shp3[0]):
            r1_it = range(shp3[1]) if (r0 % 2 == 0) else range(shp3[1] - 1, -1, -1)
            for r1 in r1_it:
                r2_it = range(shp3[2]) if ((r0 + r1) % 2 == 0) else range(shp3[2] - 1, -1, -1)
                for r2 in r2_it:
                    cells_3d.append((r0, r1, r2))
        if q_arr is not None:
            cell_coords = np.asarray(cells_3d, dtype=np.float64)[:, :dim_in]

    # Boundary-wrap integer vectors W_quad[iq] for Bloch twist phases on pair probes crossing periodic boundaries.
    # Build the directed supercell hopping graph from `wtb` so multi-site unit cells resolve the true
    # connected periodic image for each bond and minimum-hop inter-bond separation (V16-184).
    pair_wrap_vecs: List[Tuple[int, ...]] = []
    if need_obs and n_pp > 0:
        import heapq

        cell_to_idx: Dict[Tuple[int, int, int], int] = {rc: ci for ci, rc in enumerate(cells_3d)}
        adj_hop: List[List[Tuple[int, Tuple[int, ...]]]] = [[] for _ in range(n_orb_tot)]
        if hasattr(wtb, "r_vectors") and hasattr(wtb, "h_r_meV"):
            r_vecs_tb = np.asarray(wtb.r_vectors, dtype=np.int64)
            h_r_tb = np.asarray(wtb.h_r_meV)
            for ci, r_c in enumerate(cells_3d):
                for ri in range(r_vecs_tb.shape[0]):
                    rv = r_vecs_tb[ri]
                    hm = h_r_tb[ri]
                    r_tgt = [int(r_c[ax]) + int(rv[ax]) for ax in range(3)]
                    valid_edge = True
                    r_wrap = [0, 0, 0]
                    w_edge = [0] * dim_in
                    for ax in range(3):
                        if ax < dim_in and bc_flags[ax]:
                            L_ax = int(shp_raw[ax])
                            w_edge[ax] = r_tgt[ax] // L_ax
                            r_wrap[ax] = r_tgt[ax] % L_ax
                        else:
                            if not (0 <= r_tgt[ax] < int(shp3[ax])):
                                valid_edge = False
                                break
                            r_wrap[ax] = r_tgt[ax]
                    if not valid_edge:
                        continue
                    tgt_ci = cell_to_idx.get((r_wrap[0], r_wrap[1], r_wrap[2]))
                    if tgt_ci is None:
                        continue
                    w_t = tuple(w_edge)
                    for a_o in range(m_orb):
                        for b_o in range(m_orb):
                            if abs(complex(hm[a_o, b_o])) > 1.0e-12:
                                u_o = ci * m_orb + a_o
                                v_o = tgt_ci * m_orb + b_o
                                if u_o == v_o and all(x == 0 for x in w_t):
                                    continue
                                adj_hop[u_o].append((v_o, w_t))

        def _min_img_cell_wrap(u_o: int, v_o: int) -> Tuple[int, ...]:
            cu = cells_3d[u_o // m_orb]
            cv = cells_3d[v_o // m_orb]
            out_w: List[int] = []
            for ax in range(dim_in):
                if bc_flags[ax]:
                    L_ax = int(shp_raw[ax])
                    d = int(cv[ax] - cu[ax])
                    if d > 0.5 * L_ax:
                        out_w.append(-1)
                    elif d < -0.5 * L_ax:
                        out_w.append(1)
                    else:
                        out_w.append(0)
                else:
                    out_w.append(0)
            return tuple(out_w)

        _hop_cache: Dict[int, Dict[int, Tuple[int, int, Tuple[int, ...]]]] = {}

        def _hop_wrap(u_o: int, v_o: int) -> Tuple[int, ...]:
            if u_o == v_o:
                return tuple(0 for _ in range(dim_in))
            if u_o not in _hop_cache:
                zero_w = tuple(0 for _ in range(dim_in))
                best: Dict[int, Tuple[int, int, Tuple[int, ...]]] = {u_o: (0, 0, zero_w)}
                pq: List[Tuple[int, int, Tuple[int, ...], int]] = [(0, 0, zero_w, u_o)]
                while pq:
                    dist_u, norm_u, w_u, node_u = heapq.heappop(pq)
                    cur_b = best.get(node_u)
                    if cur_b is not None and (dist_u, norm_u, w_u) > cur_b:
                        continue
                    for nbr, w_e in adj_hop[node_u]:
                        w_n = tuple(w_u[ax] + w_e[ax] for ax in range(dim_in))
                        cand = (dist_u + 1, sum(abs(x) for x in w_n), w_n)
                        prev = best.get(nbr)
                        if prev is None or cand < prev:
                            best[nbr] = cand
                            heapq.heappush(pq, (cand[0], cand[1], cand[2], nbr))
                _hop_cache[u_o] = best
            found = _hop_cache[u_o].get(v_o)
            if found is not None:
                return found[2]
            return _min_img_cell_wrap(u_o, v_o)

        for oa, ob, oc, od in p_quads:
            w_b = _hop_wrap(oa, ob)
            w_c = _hop_wrap(oa, oc)
            w_cd = _hop_wrap(oc, od)
            w_d = tuple(w_c[ax] + w_cd[ax] for ax in range(dim_in))
            w_q = tuple(int(w_c[ax] + w_d[ax] - w_b[ax]) for ax in range(dim_in))
            pair_wrap_vecs.append(w_q)

    mu_out = np.zeros(nt, dtype=np.float64)
    dens_out = np.zeros(nt, dtype=np.float64)
    u_orb_out = np.zeros(nt, dtype=np.float64)
    cv_orb_out = np.zeros(nt, dtype=np.float64)
    s_orb_out = np.zeros(nt, dtype=np.float64)
    chi_orb_out = np.zeros(nt, dtype=np.float64)

    dbl_out = np.zeros(nt, dtype=np.float64) if need_obs else None
    orbn_out = np.zeros((nt, n_orb_tot), dtype=np.float64) if need_obs else None
    sp_out = np.zeros((nt, n_sp), dtype=np.float64) if need_obs else None
    pr_raw_out = np.zeros((nt, n_pp), dtype=np.float64) if need_obs else None
    pr_conn_out = np.zeros((nt, n_pp), dtype=np.float64) if need_obs else None
    nn_raw_out = np.zeros((nt, n_orb_tot, n_orb_tot), dtype=np.float64) if need_obs else None
    nn_conn_out = np.zeros((nt, n_orb_tot, n_orb_tot), dtype=np.float64) if need_obs else None
    sn_q_out = np.zeros((nt, q_arr.shape[0]), dtype=np.float64) if q_arr is not None else None
    ss_q_out = np.zeros((nt, q_arr.shape[0]), dtype=np.float64) if q_arr is not None else None

    mu_hint = 0.0
    for ti in range(nt):
        bt = float(betas[ti])
        mu_ti = _solve_chemical_potential_log_space(
            twist_records, twist_weights, bt, n_elec_cluster_tgt, mu_hint=mu_hint
        )
        mu_hint = mu_ti
        mu_out[ti] = mu_ti

        e_bar = 0.0
        n_bar = 0.0
        var_e_bar = 0.0
        var_n_bar = 0.0
        cov_en_bar = 0.0
        var_sz_bar = 0.0
        s_bar = 0.0
        szsz_bar = np.zeros((n_orb_tot, n_orb_tot), dtype=np.float64) if q_arr is not None else None

        for a in range(len(unique_twists)):
            wa = float(twist_weights[a])
            phi_a = unique_twists[a]
            st = _evaluate_ftlm_sectors_at_beta_mu(
                twist_records[a],
                bt,
                mu_ti,
                compute_observables=need_obs,
                n_orb=n_orb_tot,
                n_sp=n_sp,
                n_pp=n_pp,
            )
            e_bar += wa * st["e_avg"]
            n_bar += wa * st["n_avg"]
            var_e_bar += wa * st["var_e"]
            var_n_bar += wa * st["var_n"]
            cov_en_bar += wa * st["cov_en"]
            var_sz_bar += wa * st["var_sz"]
            s_bar += wa * (st["log_z"] + bt * (st["e_avg"] - mu_ti * st["n_avg"]))

            if need_obs:
                dbl_out[ti] += wa * float(st["dbl"])
                orbn_a = st["orb_n"]
                orbn_out[ti] += wa * orbn_a
                if n_sp > 0:
                    sp_out[ti] += wa * st["sp"]
                nn_a = st["nn"]
                nn_raw_out[ti] += wa * nn_a
                # Per-twist connected subtraction before twist-averaging
                nn_conn_out[ti] += wa * (nn_a - np.outer(orbn_a, orbn_a))
                if n_pp > 0:
                    pr_a = st["pr"]
                    gu_a = st["gu"]
                    gd_a = st["gd"]
                    for iq, (oa, ob, oc, od) in enumerate(p_quads):
                        w_q = pair_wrap_vecs[iq]
                        ph_arg = sum(phi_a[ax] * float(w_q[ax]) for ax in range(dim_in))
                        ph_fac = complex(math.cos(ph_arg), math.sin(ph_arg)) if abs(ph_arg) > 1.0e-15 else 1.0
                        pr_iq = complex(pr_a[iq]) * ph_fac
                        wick_c = 0.5 * (
                            gu_a[oa, oc] * gd_a[ob, od]
                            + gu_a[oa, od] * gd_a[ob, oc]
                            + gu_a[ob, oc] * gd_a[oa, od]
                            + gu_a[ob, od] * gd_a[oa, oc]
                        ) * ph_fac
                        pr_raw_out[ti, iq] += wa * float(np.real(pr_iq))
                        pr_conn_out[ti, iq] += wa * float(np.real(pr_iq - wick_c))
                if q_arr is not None:
                    sz_orb_a = 0.5 * np.real(np.diag(st["gu"]) - np.diag(st["gd"]))
                    szsz_bar += wa * (st["szsz"] - np.outer(sz_orb_a, sz_orb_a))

        dens_out[ti] = n_bar / float(n_cells)
        u_orb_out[ti] = e_bar / float(n_orb_tot)
        var_e_eff = (
            max(0.0, var_e_bar - (cov_en_bar * cov_en_bar) / var_n_bar)
            if var_n_bar > 1.0e-14
            else var_e_bar
        )
        cv_orb_out[ti] = R_GAS_J_PER_MOL_K * (bt * bt * var_e_eff / float(n_orb_tot))
        s_orb_out[ti] = R_GAS_J_PER_MOL_K * (s_bar / float(n_orb_tot))
        chi_orb_out[ti] = CHI_ION_MEV_TO_EMU_PER_MOL * (
            bt * (float(g_z) ** 2) * var_sz_bar / float(n_orb_tot)
        )

        if q_arr is not None and cell_coords is not None:
            cell_nn_conn = nn_conn_out[ti].reshape(n_cells, m_orb, n_cells, m_orb).sum(axis=(1, 3))
            cell_szsz = szsz_bar.reshape(n_cells, m_orb, n_cells, m_orb).sum(axis=(1, 3))
            for iq in range(q_arr.shape[0]):
                exp_iqr = np.exp(1j * (cell_coords @ q_arr[iq]))
                sn_q_out[ti, iq] = float(np.real(np.vdot(exp_iqr, cell_nn_conn @ exp_iqr))) / float(n_cells)
                ss_q_out[ti, iq] = float(np.real(np.vdot(exp_iqr, cell_szsz @ exp_iqr))) / float(n_cells)

    site_scale = float(n_orb_tot) / float(n_phys_sites_cluster)
    cv_site_out = site_scale * cv_orb_out
    s_site_out = site_scale * s_orb_out
    chi_site_out = site_scale * chi_orb_out
    n_phys_per_cell = max(1, n_phys_sites_cluster // n_cells)

    return TwistAveragedThermodynamicsResult(
        shape=shp_raw,
        n_cells=n_cells,
        n_orbitals_per_cell=m_orb,
        n_physical_sites_per_cell=n_phys_per_cell,
        orbitals_per_site=ops_eff,
        n_twist_grid=tw_grid,
        twist_phases=unique_twists,
        twist_weights=twist_weights,
        target_density=dens_tgt,
        temperatures_K=temps,
        chemical_potential_meV=mu_out,
        mean_density_per_cell=dens_out,
        internal_energy_per_orbital_meV=u_orb_out,
        specific_heat_J_per_mol_K=cv_orb_out,
        specific_heat_J_per_mol_site_K=cv_site_out,
        specific_heat_over_T_mJ_per_mol_site_K2=1000.0 * cv_site_out / temps,
        canonical_entropy_J_per_mol_K=s_orb_out,
        canonical_entropy_J_per_mol_site_K=s_site_out,
        chi_spin_zz_emu_per_mol_orb=chi_orb_out,
        chi_spin_zz_emu_per_mol_site=chi_site_out,
        double_occupancy=dbl_out,
        orbital_density=orbn_out,
        spin_probe_bonds=sp_bonds if need_obs else [],
        spin_bond_corr=sp_out,
        pair_probe_labels=p_lbls if need_obs else [],
        pair_probe_quads=p_quads if need_obs else [],
        pair_singlet_raw=pr_raw_out,
        pair_singlet_conn=pr_conn_out,
        density_corr_raw=nn_raw_out,
        density_corr_conn=nn_conn_out,
        structure_factor_q_points=q_arr,
        charge_structure_factor=sn_q_out,
        spin_structure_factor=ss_q_out,
        elapsed_s=time.perf_counter() - t0,
    )


_ = analyze_model
