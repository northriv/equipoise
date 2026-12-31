# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Zero-Temperature Large-Cluster (`N = 24-64`) MPS & Clifford-Augmented MPS (`CAMPS`) Dynamical
Structure-Factor Engine (`equipoise.mps_dynamics`)
=============================================================================================

Computes the zero-temperature `3 x 3` dynamical spin / magnetic-moment structure-factor tensor
`S_{ab}(q, omega; T = 0)` beyond the `P <= 18` Exact-Diagonalization wall across all Spin-1/2
lattice families (`Kitaev`, `J-K-Gamma-J3`, `kagome_2d`, `triangular_2d`, `shastry_sutherland_2d`,
`maple_leaf_2d`, `breathing_pyrochlore_3d`, `heisenberg_xyz_chain`, `CrystalSpinGraph`):

  1. **Ground-State Clifford Frame Disentangling (`CAMPS`)**:
     Finds `|Psi_0> = C_0 |Phi_0>` (`H_eff = C_0^dag H C_0`, exact rank-1 `PauliSumTable` with zero
     MPO bond-dimension blowup) via 20-coset `Cl_2 / (Cl_1 x Cl_1)` + optional stabilizer flux
     disentangling (`gs_mode in {"camps_flux", "camps", "flux_mps", "mps"}`), transforming all
     single-site spin operators `tilde_O_{j, a} = C_0^dag O_{j, a} C_0` into single Pauli strings.

  2. **Jackson-Damped Chebyshev-MPS Spectral Expansion** (`method="chebyshev_mps"`,
     Holzner et al., Phys. Rev. B 83, 195115 (2011)):
     - Pair-grouped Weyl 2-qubit eigenvalue upper bound `E_max(H) <= E_Weyl` guarantees
       `||tilde_H||_infty <= 0.97 < 1` across the entire `2^P` Hilbert space (preventing Chebyshev
       blowup while 2-3x tighter than `l_1` Pauli-weight bounds).
     - Variational 2-site tangent projection of `|t_{n+1}> = 2 tilde_H |t_n> - |t_{n-1}>` with exact
       least-squares scalar amplitude tracking, Jackson positive kernel reconstruction (zero Gibbs
       ringing, exact sum rule `int d_omega S_{aa}(q, omega) = S_{aa}(q)`), and built-in Chebyshev
       doubling audit (`mu_{2m} == 2 ||t_m||^2 - mu_0`).

  3. **Symmetric 2-Site Real-Time Krylov TDVP** (`method="tdvp2"`,
     Haegeman et al., Phys. Rev. B 94, 165116 (2016)):
     - Evolves source-site excitations `|psi^{(r0, b)}(t)> = exp(-i (H_eff - E_0) t) delta tilde_O_{r0, b} |Phi_0>`
       and Fourier-transforms `C_{j, r0}^{ab}(t)` to arbitrary 1D/2D/3D Brillouin-zone `q`-paths in
       a single simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .camps import CliffordAugmentedMPS, PauliSumTable, build_stabilizer_disentangler
from .ftlm import _resolve_spin_g_tensor
from .jkgamma import JKGammaJ3Honeycomb, deduplicate_pauli_terms
from .lab import GenericPauliSpinModel, SpinModelSpec, _spec_active_local_fields, build_pauli_hamiltonian
from .lattice_graph import CrystalSpinGraph
from .plateaus import FrustratedSpin2DModel
from .stm import _cpp, scoped_solver_run
from .thermo_dynamics import _extract_lattice_geometry
from .units import energy_to_mev


__all__ = [
    "ZeroTMPSDynamicsResult",
    "jackson_chebyshev_kernel_weights",
    "reconstruct_chebyshev_spectrum",
    "run_zero_t_mps_dynamical_structure_factor",
    "compare_zero_t_dynamics_solvers",
]


# ============================================================================
# 1. Jackson Kernel Reconstruction & Result Container
# ============================================================================


def jackson_chebyshev_kernel_weights(n_moments: int) -> np.ndarray:
    """
    Returns strictly positive-definite Jackson damping factors `g_0 .. g_{N-1}` (`g_0 == 1`)
    eliminating Gibbs oscillations while preserving exact 0th-moment sum rules.
    """
    n_tot = max(1, int(n_moments))
    n = np.arange(n_tot, dtype=np.float64)
    np1 = float(n_tot + 1)
    ang = math.pi / np1
    g = ((np1 - n) * np.cos(n * ang) + np.sin(n * ang) / math.tan(ang)) / np1
    g[0] = 1.0
    return g


def reconstruct_chebyshev_spectrum(
    moments_q_ab_n: np.ndarray,
    omegas_meV: np.ndarray,
    *,
    a_scale_meV: float,
    b_shift_meV: float,
    use_jackson_kernel: bool = True,
    project_psd: bool = True,
    eta_broadening_meV: float | None = None,
) -> np.ndarray:
    """
    Reconstructs `S_{ab}(q, omega)` (`shape (N_q, 3, 3, N_w)`) from Chebyshev moments
    `mu_n^{ab}(q) = <chi_{q, a} | T_n((H - E_0 - b_shift)/a_scale) | chi_{q, b}>` (`(N_q, 3, 3, N_cheb)`),
    normalized so `int d_omega S_{ab}(q, omega) = mu_0^{ab}(q) = S_{ab}^{static}(q)`.
    When `eta_broadening_meV` is supplied (`> 0`), uses the exact Chebyshev-Lorentzian resolvent
    kernel `Re[(1 / (pi * a * sqrt(1 - z^2))) * sum_n g_n (2 - delta_{n0}) mu_n (z - i sqrt(1 - z^2))^n]`
    with `z = (omega - b_shift + i * eta) / a_scale`.
    When `project_psd=True`, symmetrizes `(S + S^H)/2` and clips any sub-threshold negative `3 x 3`
    eigenvalues induced by finite-`chi_dyn` MPS SVD truncation onto the positive-semidefinite cone.
    Note that exact zeroth-moment conservation `int d_omega S_{ab}(q, omega) = mu_0^{ab}(q)` holds
    before PSD clipping (and with `use_jackson_kernel=True` for exact moments); combining
    `use_jackson_kernel=False` with `project_psd=True` clips negative Dirichlet oscillations and
    strictly increases the integrated spectral weight.
    """
    mu = np.asarray(moments_q_ab_n, dtype=np.complex128)
    n_q, _, _, n_mom = mu.shape
    w = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
    n_w = int(w.size)
    a_sc = float(a_scale_meV)
    b_sh = float(b_shift_meV)

    g_w = jackson_chebyshev_kernel_weights(n_mom) if use_jackson_kernel else np.ones(n_mom, dtype=np.float64)
    c_weights = g_w.copy()
    if n_mom > 1:
        c_weights[1:] *= 2.0

    if eta_broadening_meV is not None and float(eta_broadening_meV) > 0.0:
        eta_v = float(eta_broadening_meV)
        z = (w - b_sh + 1j * eta_v) / a_sc
        s = np.sqrt(1.0 - z * z)
        r = z - 1j * s
        flip = np.abs(r) > 1.0
        s = np.where(flip, -s, s)
        r = z - 1j * s
        pows = np.ones((n_mom, n_w), dtype=np.complex128)
        for n in range(1, n_mom):
            nxt = pows[n - 1] * r
            pows[n] = np.where(np.abs(nxt) < 1.0e-150, 0.0, nxt)
        kernel_nw = np.real((c_weights[:, None] * pows) / (math.pi * a_sc * s[None, :]))
        raw_all = np.einsum("qabn,nw->qabw", mu, kernel_nw)
        herm_all = 0.5 * (raw_all + np.conj(np.swapaxes(raw_all, 1, 2)))
        if project_psd:
            mats = np.moveaxis(herm_all, -1, 1)
            ew, ev = np.linalg.eigh(mats)
            if np.any(ew < 0.0):
                ew_psd = np.maximum(0.0, ew)
                mats_psd = np.einsum("qwai,qwi,qwbi->qwab", ev, ew_psd, np.conj(ev))
                herm_all = np.moveaxis(mats_psd, 1, -1)
        return herm_all

    x = (w - b_sh) / a_sc
    inside = np.abs(x) < (1.0 - 1.0e-9)
    out = np.zeros((n_q, 3, 3, n_w), dtype=np.complex128)
    if not np.any(inside):
        return out

    x_in = x[inside]
    n_in = int(x_in.size)
    t_polys = np.zeros((n_mom, n_in), dtype=np.float64)
    t_polys[0] = 1.0
    if n_mom > 1:
        t_polys[1] = x_in
        for n in range(1, n_mom - 1):
            t_polys[n + 1] = 2.0 * x_in * t_polys[n] - t_polys[n - 1]

    pref = 1.0 / (math.pi * a_sc * np.sqrt(np.maximum(1.0e-18, 1.0 - x_in * x_in)))
    weighted_t = (c_weights[:, None] * t_polys) * pref[None, :]  # (N_mom, N_in)
    raw_in = np.einsum("qabn,nw->qabw", mu, weighted_t)
    # Enforce exact Hermiticity `S_{ab}(q, w) == conj(S_{ba}(q, w))` across `(a, b)`
    herm_in = 0.5 * (raw_in + np.conj(np.swapaxes(raw_in, 1, 2)))
    if project_psd:
        # Vectorized `(N_q, N_in, 3, 3)` eigendecomposition projecting finite-chi truncation ripples onto PSD cone
        mats = np.moveaxis(herm_in, -1, 1)  # (N_q, N_in, 3, 3)
        ew, ev = np.linalg.eigh(mats)
        if np.any(ew < 0.0):
            ew_psd = np.maximum(0.0, ew)
            mats_psd = np.einsum("qwai,qwi,qwbi->qwab", ev, ew_psd, np.conj(ev))
            herm_in = np.moveaxis(mats_psd, 1, -1)
    out[:, :, :, inside] = herm_in
    return out


@dataclass
class ZeroTMPSDynamicsResult:
    """Zero-temperature dynamical spin / magnetic-moment structure-factor tensor `S_{ab}(q, omega)`."""

    method_used: str  # "chebyshev_mps", "tdvp2", or "exact_lanczos_ed"
    gs_mode_used: str
    backend_used: str
    observable: str
    num_sites: int
    chi_gs: int
    chi_dyn: int
    ground_energy_meV: float
    ground_energy_per_site_meV: float
    gs_half_cut_entropy: float
    gs_disentangle_moves: int
    gs_num_clifford_gates: int
    omegas_meV: np.ndarray  # (N_w,)
    q_vectors: np.ndarray  # (N_q, D)
    static_sq_tensor: np.ndarray  # (N_q, 3, 3) complex128 exact `<Phi_0 | O_{q,a} O_{q,b}^dag | Phi_0>`
    static_sq_total: np.ndarray  # (N_q,) float64
    sqw_tensor: np.ndarray  # (N_q, 3, 3, N_w) complex128 (`int dw S_{ab}(q, w) == static_sq_tensor`)
    sqw_components: np.ndarray  # (N_q, 3, N_w) float64 diagonal `(S_xx, S_yy, S_zz)`
    sqw_total: np.ndarray  # (N_q, N_w) float64 `S_xx + S_yy + S_zz`
    integrated_spectral_weight: np.ndarray  # (N_q,) float64 `int dw S_tot(q, w)`
    chebyshev_moments: np.ndarray | None = None  # (N_q, 3, 3, N_cheb)
    times_meV_inv: np.ndarray | None = None  # (N_t,)
    spacetime_correlator: np.ndarray | None = None  # (3, 3, N_src, N_t, P)
    max_dyn_bond_entropy: float = 0.0
    max_svd_truncation_weight: float = 0.0
    audit: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0
    _jackson_sqw_total: np.ndarray | None = field(default=None, repr=False)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method_used": self.method_used,
            "gs_mode_used": self.gs_mode_used,
            "backend_used": self.backend_used,
            "observable": self.observable,
            "num_sites": int(self.num_sites),
            "chi_gs": int(self.chi_gs),
            "chi_dyn": int(self.chi_dyn),
            "ground_energy_meV": float(self.ground_energy_meV),
            "ground_energy_per_site_meV": float(self.ground_energy_per_site_meV),
            "gs_half_cut_entropy": float(self.gs_half_cut_entropy),
            "gs_disentangle_moves": int(self.gs_disentangle_moves),
            "max_dyn_bond_entropy": float(self.max_dyn_bond_entropy),
            "max_svd_truncation_weight": float(self.max_svd_truncation_weight),
            "audit": dict(self.audit),
            "elapsed_s": float(self.elapsed_s),
        }


# ============================================================================
# 2. Model Extraction, Exact Static Sum-Rule & Pure-Python Fallback Helpers
# ============================================================================


def _normalize_frustrated_jx_jy(sp: SpinModelSpec) -> SpinModelSpec:
    """Preserves equal `Jx == Jy` on XXZ 2D frustrated lattices; refuses unsupported `Jx != Jy`."""
    if sp.family in ("triangular_2d", "kagome_2d", "shastry_sutherland_2d", "square_j1j2_2d") and (
        sp.Jx is not None or sp.Jy is not None
    ):
        jx = float(sp.J if sp.Jx is None else sp.Jx)
        jy = float(sp.J if sp.Jy is None else sp.Jy)
        if abs(jx - jy) > 1.0e-12 * max(1.0, abs(jx), abs(jy)):
            raise ValueError(
                f"{sp.family!r} requires Jx == Jy (XXZ symmetry), got Jx={jx}, Jy={jy}; "
                "use CrystalSpinGraph for general XYZ anisotropy."
            )
        return replace(sp, J=jx, Jx=None, Jy=None)
    return sp


def _compact_pauli_table_vacancies_local(tab: PauliSumTable, vac_set: set[int]) -> PauliSumTable:
    """Drops Pauli terms touching `vac_set` and compacts remaining active qubits to `0 .. P_act - 1`."""
    n_full = int(tab.num_qubits)
    act_idx = [i for i in range(n_full) if i not in vac_set]
    if len(act_idx) < 1:
        raise ValueError(f"All {n_full} sites were removed by vacancy_sites={sorted(vac_set)}.")
    vac_idx = sorted(v for v in vac_set if 0 <= v < n_full)
    if tab.num_terms == 0:
        return PauliSumTable(
            len(act_idx),
            np.zeros((0, len(act_idx)), dtype=np.uint8),
            np.zeros((0, len(act_idx)), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.float64),
        )
    if vac_idx:
        touches_vac = np.any((tab.x_bits[:, vac_idx] != 0) | (tab.z_bits[:, vac_idx] != 0), axis=1)
        keep = ~touches_vac
    else:
        keep = np.ones(tab.num_terms, dtype=bool)
    return PauliSumTable(
        len(act_idx),
        np.ascontiguousarray(tab.x_bits[keep][:, act_idx], dtype=np.uint8),
        np.ascontiguousarray(tab.z_bits[keep][:, act_idx], dtype=np.uint8),
        np.ascontiguousarray(tab.signs[keep], dtype=np.uint8),
        np.ascontiguousarray(tab.weights[keep], dtype=np.float64),
    )


def _coerce_spin_half_spec(model: Any) -> SpinModelSpec:
    if isinstance(model, SpinModelSpec):
        return _normalize_frustrated_jx_jy(model)
    if isinstance(model, CrystalSpinGraph):
        return model.to_spec()
    if isinstance(model, FrustratedSpin2DModel):
        if model.family not in ("triangular_2d", "kagome_2d", "shastry_sutherland_2d") or getattr(
            model, "cluster_preset", None
        ) == "custom_bonds":
            # Custom graph constructed via FrustratedSpin2DModel.from_bonds(...): preserve exact bonds & positions!
            bonds_cg = []
            for b in model.bonds:
                dx, dy, dz = (float(b.dm_vec[0]), float(b.dm_vec[1]), float(b.dm_vec[2]))
                dm_m = np.array([[0.0, dz, -dy], [-dz, 0.0, dx], [dy, -dx, 0.0]], dtype=np.float64)
                jm = np.diag([float(b.j_xy), float(b.j_xy), float(b.j_z)]) + dm_m
                bonds_cg.append((int(b.u), int(b.v), jm))
            cg = CrystalSpinGraph(
                num_sites=int(model.n_sites),
                bonds=bonds_cg,
                site_positions=model.site_positions.tolist(),
                B_field=tuple(float(x) for x in model.B_field),
                g_tensor=getattr(model, "g_tensor", None),
                mu_b=float(getattr(model, "mu_b", 1.0)),
                vacancy_sites=tuple(int(v) for v in (model.vacancy_sites or ())),
                pinning_field=float(model.pinning_field),
                pinning_sublattice=int(model.pinning_sublattice),
                label=str(getattr(model, "geometry_tag", "custom_bonds")),
            )
            return cg.to_spec()
        gt_f = getattr(model, "g_tensor", None)
        mu_b_f = float(getattr(model, "mu_b", 1.0))
        b_raw_f = np.asarray(model.B_field, dtype=np.float64).reshape(3)
        if gt_f is not None:
            g_arr_f = np.asarray(gt_f, dtype=np.float64).reshape(3, 3)
            b_eff_f = tuple(float(x) for x in b_raw_f)
            mu_b_spec_f = mu_b_f
            meta_f: Dict[str, Any] = {"g_tensor_override": g_arr_f.tolist()}
        else:
            b_eff_f = tuple(float(x) for x in b_raw_f)
            mu_b_spec_f = mu_b_f
            meta_f = {}
        return SpinModelSpec(
            family=model.family,
            l1=model.l1,
            l2=model.l2,
            bc_x=model.bc_x,
            bc_y=model.bc_y,
            cluster_preset=model.cluster_preset,
            J=model.J,
            Jz=model.Jz,
            J_prime=model.J_prime,
            Jz_prime=model.Jz_prime,
            Dm=model.Dm,
            B_cubic=b_eff_f,
            mu_b=mu_b_spec_f,
            vacancy_sites=model.vacancy_sites,
            pinning_field=model.pinning_field,
            pinning_sublattice=model.pinning_sublattice,
            metadata=meta_f,
        )
    if isinstance(model, JKGammaJ3Honeycomb):
        mu_b_h = float(getattr(model, "mu_b", 1.0))
        gt_all = getattr(model, "g_tensors", None)
        h_eff_sites = getattr(model, "h_eff_sites", None)
        meta_h: Dict[str, Any] = {}
        if gt_all is not None and len(gt_all) > 0:
            g0 = np.asarray(gt_all[0], dtype=np.float64).reshape(3, 3)
            if not np.allclose(gt_all, g0[None, :, :], atol=1.0e-12):
                raise ValueError(
                    "Site-dependent g_tensors on JKGammaJ3Honeycomb cannot be represented as a uniform SpinModelSpec; "
                    "pass a CrystalSpinGraph with explicit local_fields instead."
                )
            b_eff_h = tuple(float(x) for x in model.B_field)
            mu_b_spec_h = mu_b_h
            meta_h = {"g_tensor_override": g0.tolist()}
        else:
            b_eff_h = tuple(float(x) for x in model.B_field)
            mu_b_spec_h = mu_b_h
        return SpinModelSpec(
            family="jkgamma_j3",
            l1=model.l1,
            l2=model.l2,
            bc_x=model.bc_x,
            bc_y=model.bc_y,
            J=model.J,
            K=model.K,
            Kx=float(getattr(model, "Kx", model.K)),
            Ky=float(getattr(model, "Ky", model.K)),
            Kz=float(getattr(model, "Kz", model.K)),
            Gamma=model.Gamma,
            J3=model.J3,
            B_cubic=b_eff_h,
            mu_b=mu_b_spec_h,
            metadata=meta_h,
        )
    if isinstance(model, Mapping):
        return _normalize_frustrated_jx_jy(SpinModelSpec.from_dict(dict(model)))
    raise TypeError(f"Unsupported model type {type(model)!r} for zero-temperature MPS/CAMPS spin dynamics.")


def _compute_weyl_upper_bound_py(h_tab: PauliSumTable, scale: float) -> float:
    p = int(h_tab.num_qubits)
    p1 = {
        0: np.eye(2, dtype=np.complex128),
        1: np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        2: np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
        3: np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    }
    h1: Dict[int, np.ndarray] = {}
    h2: Dict[Tuple[int, int], np.ndarray] = {}
    bound = 0.0
    sw_all = scale * h_tab.signed_weights()
    for r in range(h_tab.num_terms):
        sw = float(sw_all[r])
        if abs(sw) <= 1.0e-16:
            continue
        act: List[Tuple[int, int]] = []
        for q in range(p):
            pc = int(h_tab.x_bits[r, q]) | (int(h_tab.z_bits[r, q]) << 1)
            if pc != 0:
                act.append((q, pc))
        if len(act) == 0:
            bound += sw
        elif len(act) == 1:
            q0, pc0 = act[0]
            h1[q0] = h1.get(q0, np.zeros((2, 2), dtype=np.complex128)) + sw * p1[pc0]
        elif len(act) == 2:
            (q0, pc0), (q1, pc1) = act[0], act[1]
            h2[(q0, q1)] = h2.get((q0, q1), np.zeros((4, 4), dtype=np.complex128)) + sw * np.kron(p1[pc0], p1[pc1])
        else:
            bound += abs(sw)
    for m2 in h1.values():
        bound += float(np.max(np.linalg.eigvalsh(0.5 * (m2 + m2.conj().T))))
    for m4 in h2.values():
        bound += float(np.max(np.linalg.eigvalsh(0.5 * (m4 + m4.conj().T))))
    return bound


def _build_pauli_site_coeffs(
    sp: SpinModelSpec,
    p: int,
    observable: str,
    g_tensor_override: np.ndarray | None,
) -> np.ndarray:
    """Returns `(3 * P, 3)` matrix where row `alpha * P + j` holds `(c_x, c_y, c_z)` of `O_{j, alpha}`."""
    obs = str(observable).strip().lower()
    if obs.startswith("mag"):
        g_ovr = g_tensor_override
        if g_ovr is None and isinstance(sp.metadata, Mapping) and sp.metadata.get("g_tensor_override") is not None:
            g_ovr = np.asarray(sp.metadata["g_tensor_override"], dtype=np.float64).reshape(3, 3)
        g_mat = _resolve_spin_g_tensor(sp, g_ovr, is_spin1=False)
    elif obs in ("spin", "s"):
        g_mat = np.eye(3, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported observable {observable!r}; expected 'spin' or 'magnetic_moment'.")

    # All `p` qubits in the compacted Hamiltonian are active physical spins (vacancies already removed).
    out = np.zeros((3 * p, 3), dtype=np.float64)
    for alpha in range(3):
        for j in range(p):
            out[alpha * p + j, 0] = 0.5 * float(g_mat[alpha, 0])
            out[alpha * p + j, 1] = 0.5 * float(g_mat[alpha, 1])
            out[alpha * p + j, 2] = 0.5 * float(g_mat[alpha, 2])
    return out


def _evaluate_exact_static_sq_from_pauli_correlators(
    p: int,
    pauli_site_coeffs: np.ndarray,
    q_phases: np.ndarray,  # (N_q, P) = exp(+i q . R_j) / sqrt(P)
    measure_pauli_fn: Any,  # Callable[[PauliSumTable], np.ndarray] returning `<Psi_0 | term_r | Psi_0>`
) -> np.ndarray:
    """
    Evaluates the exact ground-state static structure-factor matrix
    `S_{ab}^{static}(q) = (1/P) sum_{j, r0} exp(-i q . (R_j - R_{r0})) <0 | delta O_{j, a} delta O_{r0, b} | 0>`
    directly from `<0 | sigma_j^u sigma_{r0}^v | 0>` expectations on `|Psi_0>`, completely free of
    `chi_dyn` excitation-compression truncation!
    """
    axes_ch = ("x", "y", "z")
    # 1. Single-site expectations `<sigma_j^u>_0` (`3 * P` terms)
    t1_terms: List[Tuple[float, List[Tuple[int, str]]]] = [
        (1.0, [(j, axes_ch[u])]) for j in range(p) for u in range(3)
    ]
    exp1 = np.asarray(measure_pauli_fn(PauliSumTable.from_terms(p, t1_terms)), dtype=np.float64).reshape(p, 3)

    # 2. Two-site distinct correlators `j < r0`: `<sigma_j^u sigma_{r0}^v>_0` (`9 * P * (P - 1) / 2` terms)
    pair_keys: List[Tuple[int, int, int, int]] = []
    t2_terms: List[Tuple[float, List[Tuple[int, str]]]] = []
    for j in range(p):
        for r0 in range(j + 1, p):
            for u in range(3):
                for v in range(3):
                    pair_keys.append((j, r0, u, v))
                    t2_terms.append((1.0, [(j, axes_ch[u]), (r0, axes_ch[v])]))

    corr_pauli = np.zeros((p, 3, p, 3), dtype=np.complex128)
    # On-site `j == r0`: `sigma^u sigma^v = delta_{uv} I + i eps_{uvw} sigma^w`
    eps_levi = ((0, 1, 2, +1.0), (1, 2, 0, +1.0), (2, 0, 1, +1.0), (0, 2, 1, -1.0), (2, 1, 0, -1.0), (1, 0, 2, -1.0))
    for j in range(p):
        for u in range(3):
            corr_pauli[j, u, j, u] = 1.0 - exp1[j, u] * exp1[j, u]
        for u, v, w_ax, sgn in eps_levi:
            corr_pauli[j, u, j, v] = 1j * sgn * exp1[j, w_ax] - exp1[j, u] * exp1[j, v]

    if t2_terms:
        exp2 = np.asarray(measure_pauli_fn(PauliSumTable.from_terms(p, t2_terms)), dtype=np.float64)
        for idx, (j, r0, u, v) in enumerate(pair_keys):
            c_conn = float(exp2[idx]) - exp1[j, u] * exp1[r0, v]
            corr_pauli[j, u, r0, v] = c_conn
            corr_pauli[r0, v, j, u] = c_conn

    # Map `(j, u)` to physical `(alpha, j)` via `pauli_site_coeffs` (`(3, P, 3)`)
    c_aj_u = pauli_site_coeffs.reshape(3, p, 3)
    # `C_{a, j, b, r0} = sum_{u, v} c_{a, j, u} corr_pauli[j, u, r0, v] c_{b, r0, v}`
    c_phys = np.einsum("aju,jurv,brv->ajbr", c_aj_u, corr_pauli, c_aj_u)  # (3, P, 3, P)
    # `S_{ab}(q) = sum_{j, r0} conj(q_phases[iq, j]) * C_{a, j, b, r0} * q_phases[iq, r0]`
    sq_static = np.einsum("qj,ajbr,qr->qab", np.conj(q_phases), c_phys, q_phases)
    return sq_static


def _exact_lanczos_zero_t_sqw(
    h_tab: PauliSumTable,
    scale_meV: float,
    pauli_site_coeffs: np.ndarray,
    q_vectors: np.ndarray,
    q_phases: np.ndarray,
    omegas_meV: np.ndarray,
    *,
    observable: str,
    eta_meV: float,
    n_krylov: int = 100,
    seed: int = 42,
) -> ZeroTMPSDynamicsResult:
    """Matrix-free `2^P` Lanczos continued-fraction exact reference (`P <= 18`)."""
    t0 = time.perf_counter()
    p = int(h_tab.num_qubits)
    if p > 18:
        raise ValueError(f"exact_lanczos_ed zero-T dynamics requires P <= 18 spins (got P = {p}).")
    dim = 1 << p
    w_grid = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
    n_q = int(q_phases.shape[0])
    eta = max(1.0e-5, float(eta_meV))

    def h_mv(v: np.ndarray) -> np.ndarray:
        return scale_meV * h_tab.apply_to_statevector(v)

    # 1. Ground state `(E_0, psi_0)`
    if dim <= 512:
        paulis = {
            (0, 0): np.eye(2, dtype=np.complex128),
            (1, 0): np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
            (0, 1): np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
            (1, 1): np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        }
        hd = np.zeros((dim, dim), dtype=np.complex128)
        sw = scale_meV * h_tab.signed_weights()
        for r in range(h_tab.num_terms):
            if abs(float(sw[r])) <= 1.0e-16:
                continue
            cur = np.array([[float(sw[r])]], dtype=np.complex128)
            for q in range(p):
                cur = np.kron(cur, paulis[(int(h_tab.x_bits[r, q]), int(h_tab.z_bits[r, q]))])
            hd += cur
        ew, ev = np.linalg.eigh(0.5 * (hd + hd.conj().T))
        e0 = float(ew[0])
        e_scale_h = max(1.0e-12, float(np.sum(h_tab.weights) * scale_meV) / float(max(1, p)))
        deg_tol = 1.0e-8 * max(abs(e0), e_scale_h)
        gs_cols = np.where(np.abs(ew - e0) <= deg_tol)[0]
        gs_vecs = [ev[:, int(c)].copy() for c in gs_cols]
        deg_truncated = False
    else:
        e_scale_h = max(1.0e-12, float(np.sum(h_tab.weights) * scale_meV) / float(max(1, p)))
        rng = np.random.default_rng(int(seed))
        m_gs = min(140, dim)
        gs_vecs = []
        e0 = 0.0
        max_deg = 64
        deg_truncated = False
        for k_deg in range(max_deg):
            v0 = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
            for _ in range(2):
                for u_prev in gs_vecs:
                    v0 -= np.vdot(u_prev, v0) * u_prev
            nv0 = float(np.linalg.norm(v0))
            if nv0 <= 1.0e-13:
                break
            m_lim = min(m_gs, dim - len(gs_vecs))
            if m_lim <= 0:
                break
            V_gs = np.zeros((m_lim, dim), dtype=np.complex128)
            V_gs[0] = v0 / nv0
            al_g = np.zeros(m_lim)
            be_g = np.zeros(m_lim)
            k_g = m_lim
            for j in range(m_lim):
                w = h_mv(V_gs[j])
                for u_prev in gs_vecs:
                    w -= np.vdot(u_prev, w) * u_prev
                if j > 0:
                    w -= be_g[j - 1] * V_gs[j - 1]
                aj = float(np.real(np.vdot(V_gs[j], w)))
                al_g[j] = aj
                w -= aj * V_gs[j]
                if j > 0:
                    w -= (V_gs[: j + 1].conj() @ w) @ V_gs[: j + 1]
                for u_prev in gs_vecs:
                    w -= np.vdot(u_prev, w) * u_prev
                bj = float(np.linalg.norm(w))
                if bj <= 1.0e-13 or j == m_lim - 1:
                    k_g = j + 1
                    break
                be_g[j] = bj
                V_gs[j + 1] = w / bj
            tm = np.diag(al_g[:k_g])
            if k_g > 1:
                ib = np.arange(k_g - 1)
                tm[ib, ib + 1] = be_g[: k_g - 1]
                tm[ib + 1, ib] = be_g[: k_g - 1]
            te, tv = np.linalg.eigh(tm)
            ek = float(te[0])
            psi_k = tv[:, 0] @ V_gs[:k_g]
            if k_deg == 0:
                e0 = ek
                psi_k /= float(np.linalg.norm(psi_k))
                gs_vecs.append(psi_k)
            else:
                deg_tol = 1.0e-7 * max(abs(e0), e_scale_h)
                if ek < e0 - deg_tol:
                    e0 = ek
                    gs_vecs.clear()
                    psi_k /= float(np.linalg.norm(psi_k))
                    gs_vecs.append(psi_k)
                elif abs(ek - e0) <= deg_tol:
                    for _ in range(2):
                        for u_prev in gs_vecs:
                            psi_k -= np.vdot(u_prev, psi_k) * u_prev
                    nvk = float(np.linalg.norm(psi_k))
                    if nvk > 1.0e-8:
                        gs_vecs.append(psi_k / nvk)
                    else:
                        break
                else:
                    break
        if len(gs_vecs) >= max_deg:
            deg_truncated = True
            import warnings as _warnings
            _warnings.warn(
                f"Ground-state degeneracy reached Lanczos search limit ({max_deg}); "
                "degenerate manifold average may be incomplete.",
                UserWarning,
                stacklevel=2,
            )

    deg = max(1, len(gs_vecs))
    inv_deg = 1.0 / float(deg)
    axes_ch = ("x", "y", "z")
    pauli_tabs = [
        [PauliSumTable.from_terms(p, [(1.0, [(j, axes_ch[b])])]) for b in range(3)]
        for j in range(p)
    ]

    static_sq = np.zeros((n_q, 3, 3), dtype=np.complex128)
    sqw_ten = np.zeros((n_q, 3, 3, w_grid.size), dtype=np.complex128)
    site_spin_exp_mean = np.zeros((p, 3), dtype=np.float64)
    gs_spin_mat = np.zeros((deg, deg, p, 3), dtype=np.complex128)

    for b_gs, psi0 in enumerate(gs_vecs):
        sig_psi0: List[List[np.ndarray]] = []
        for j in range(p):
            row_l: List[np.ndarray] = []
            for b in range(3):
                v_jb = pauli_tabs[j][b].apply_to_statevector(psi0)
                row_l.append(v_jb)
                site_spin_exp_mean[j, b] += inv_deg * 0.5 * float(np.real(np.vdot(psi0, v_jb)))
                for a_gs, bra_g in enumerate(gs_vecs):
                    gs_spin_mat[a_gs, b_gs, j, b] = 0.5 * complex(np.vdot(bra_g, v_jb))
            sig_psi0.append(row_l)

        for iq in range(n_q):
            chis: List[np.ndarray] = []
            for alpha in range(3):
                chi_a = np.zeros(dim, dtype=np.complex128)
                for j in range(p):
                    ph_j = complex(q_phases[iq, j])
                    for b in range(3):
                        cb = float(pauli_site_coeffs[alpha * p + j, b])
                        if abs(cb) <= 1.0e-15:
                            continue
                        chi_a += (ph_j * cb) * sig_psi0[j][b]
                # Project out the entire degenerate ground-state manifold
                for u_g in gs_vecs:
                    chi_a -= np.vdot(u_g, chi_a) * u_g
                chis.append(chi_a)

            for a in range(3):
                for b in range(3):
                    static_sq[iq, a, b] += inv_deg * np.vdot(chis[a], chis[b])

            for beta in range(3):
                nb_sq = float(np.real(np.vdot(chis[beta], chis[beta])))
                if nb_sq <= 1.0e-15:
                    continue
                m_st = min(max(16, int(n_krylov)), dim)
                V = np.zeros((m_st, dim), dtype=np.complex128)
                V[0] = chis[beta] / math.sqrt(nb_sq)
                al = np.zeros(m_st)
                be = np.zeros(m_st)
                k_u = m_st
                for j in range(m_st):
                    w = h_mv(V[j])
                    if j > 0:
                        w -= be[j - 1] * V[j - 1]
                    aj = float(np.real(np.vdot(V[j], w)))
                    al[j] = aj
                    w -= aj * V[j]
                    if j > 0:
                        w -= (V[: j + 1].conj() @ w) @ V[: j + 1]
                    bj = float(np.linalg.norm(w))
                    if bj <= 1.0e-13 or j == m_st - 1:
                        k_u = j + 1
                        break
                    be[j] = bj
                    V[j + 1] = w / bj
                tm = np.diag(al[:k_u])
                if k_u > 1:
                    ib = np.arange(k_u - 1)
                    tm[ib, ib + 1] = be[: k_u - 1]
                    tm[ib + 1, ib] = be[: k_u - 1]
                te, tv = np.linalg.eigh(tm)
                poles = te - e0
                lor = (eta / math.pi) / (((w_grid[:, None] - poles[None, :]) ** 2) + eta * eta)
                ket_r = math.sqrt(nb_sq) * tv[0, :]
                for alpha in range(3):
                    ov_v = np.conj(chis[alpha]) @ V[:k_u].T
                    bra_l = ov_v @ tv
                    weights_ab = bra_l * ket_r
                    sqw_ten[iq, alpha, beta] += inv_deg * (lor @ weights_ab)

    sqw_comp = np.stack([np.real(sqw_ten[:, a, a]) for a in range(3)], axis=1)
    sqw_tot = np.sum(sqw_comp, axis=1)
    st_tot = np.real(static_sq[:, 0, 0] + static_sq[:, 1, 1] + static_sq[:, 2, 2])
    dw = np.gradient(w_grid)
    int_w = np.sum(sqw_tot * dw[None, :], axis=1)

    return ZeroTMPSDynamicsResult(
        method_used="exact_lanczos_ed",
        gs_mode_used="exact_ed",
        backend_used="python_lanczos_ed",
        observable=observable,
        num_sites=p,
        chi_gs=dim,
        chi_dyn=dim,
        ground_energy_meV=e0,
        ground_energy_per_site_meV=e0 / float(p),
        gs_half_cut_entropy=0.0,
        gs_disentangle_moves=0,
        gs_num_clifford_gates=0,
        omegas_meV=w_grid.copy(),
        q_vectors=np.asarray(q_vectors, dtype=np.float64).copy(),
        static_sq_tensor=static_sq,
        static_sq_total=st_tot,
        sqw_tensor=sqw_ten,
        sqw_components=sqw_comp,
        sqw_total=sqw_tot,
        integrated_spectral_weight=int_w,
        audit={
            "eta_broadening_meV": eta,
            "exact_ed": True,
            "gs_degeneracy": deg,
            "gs_degeneracy_truncated": deg_truncated,
            "site_spin_expectation": site_spin_exp_mean,
            "gs_spin_matrix": gs_spin_mat,
        },
        elapsed_s=time.perf_counter() - t0,
    )


# Pure-NumPy MPS Chebyshev & TDVP2 fallback (for Pure-Python CI when `equipoise_cpp` is absent)
def _mps_apply_pauli_row_py(tab: PauliSumTable, row: int, tensors: List[np.ndarray]) -> List[np.ndarray]:
    p = int(tab.num_qubits)
    out = [t.copy() for t in tensors]
    for q in range(p):
        xb = int(tab.x_bits[row, q])
        zb = int(tab.z_bits[row, q])
        if xb == 1 and zb == 0:
            out[q] = out[q][:, [1, 0], :]
        elif xb == 0 and zb == 1:
            out[q][:, 1, :] *= -1.0
        elif xb == 1 and zb == 1:
            t_old = out[q].copy()
            out[q][:, 0, :] = -1.0j * t_old[:, 1, :]
            out[q][:, 1, :] = +1.0j * t_old[:, 0, :]
    sw = (-1.0 if int(tab.signs[row]) else 1.0) * float(tab.weights[row])
    out[0] *= sw
    return out


def _mps_inner_py(bra: List[np.ndarray], ket: List[np.ndarray]) -> complex:
    ov = np.ones((1, 1), dtype=np.complex128)
    for tb, tk in zip(bra, ket):
        dbl, _, dbr = tb.shape
        dkl, _, dkr = tk.shape
        tmp = (ov @ tk.reshape(dkl, 2 * dkr)).reshape(dbl * 2, dkr)
        ov = tb.conj().reshape(dbl * 2, dbr).T @ tmp
    return complex(ov[0, 0])


def _split_2site_unit_py(
    th: np.ndarray,  # (dl, 2, 2, dr)
    chi_max: int,
    moving_right: bool,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    dl, _, _, dr = th.shape
    mat = th.reshape(2 * dl, 2 * dr)
    rn = float(np.linalg.norm(mat))
    if rn <= 1.0e-30:
        a = np.zeros((dl, 2, 1), dtype=np.complex128)
        b = np.zeros((1, 2, dr), dtype=np.complex128)
        a[0, 0, 0] = 1.0
        b[0, 0, 0] = 1.0
        return a, b, 0.0, 0.0, 0.0
    mat_n = mat / rn
    try:
        u, sv, vh = np.linalg.svd(mat_n, full_matrices=False)
    except np.linalg.LinAlgError:
        gram = mat_n @ mat_n.conj().T
        ew, u = np.linalg.eigh(0.5 * (gram + gram.conj().T))
        idx = np.argsort(ew)[::-1]
        sv = np.sqrt(np.maximum(0.0, ew[idx]))
        u = u[:, idx]
        nz = np.where(sv > 1.0e-15, sv, 1.0)
        vh = (u.conj().T @ mat_n) / nz[:, None]
    tot_sq = max(1.0e-30, float(np.dot(sv, sv)))
    keep = max(1, min(int(chi_max), int(np.sum(sv > 1.0e-13 * sv[0])), int(sv.size)))
    sk = sv[:keep]
    tr_w = max(0.0, 1.0 - float(np.dot(sk, sk)) / tot_sq)
    sk_n = max(1.0e-30, float(np.linalg.norm(sk)))
    sk_u = sk / sk_n
    p2 = sk_u * sk_u
    s_vn = float(-np.sum(p2[p2 > 1.0e-16] * np.log(p2[p2 > 1.0e-16])))
    uk = u[:, :keep]
    vhk = vh[:keep, :]
    if moving_right:
        ak = uk.reshape(dl, 2, keep)
        bk1 = (sk_u[:, None] * vhk).reshape(keep, 2, dr)
    else:
        ak = (uk * sk_u[None, :]).reshape(dl, 2, keep)
        bk1 = vhk.reshape(keep, 2, dr)
    return ak, bk1, rn * sk_n, s_vn, tr_w


def _make_rand_rc_mps_py(p: int, chi: int, rng: np.random.Generator) -> List[np.ndarray]:
    bdims = [1] * (p + 1)
    c = 1
    for k in range(1, p):
        c = min(chi, c * 2)
        bdims[k] = c
    c = 1
    for k in range(p - 1, 0, -1):
        c = min(chi, c * 2)
        bdims[k] = min(bdims[k], c)
    ts = [
        rng.standard_normal((bdims[q], 2, bdims[q + 1])) + 1j * rng.standard_normal((bdims[q], 2, bdims[q + 1]))
        for q in range(p)
    ]
    for q in range(p - 1, 0, -1):
        dl, _, dr = ts[q].shape
        u, sv, vh = np.linalg.svd(ts[q].reshape(dl, 2 * dr), full_matrices=False)
        rk = max(1, int(sv.size))
        ts[q] = vh[:rk, :].reshape(rk, 2, dr)
        ts[q - 1] = np.tensordot(ts[q - 1], u[:, :rk] * sv[None, :rk], axes=([2], [0]))
    n0 = max(1.0e-30, float(np.linalg.norm(ts[0])))
    ts[0] /= n0
    return ts


def _fit_mps_lc_py(
    coeffs: List[complex],
    terms: List[List[np.ndarray]],
    chi_max: int,
    n_sweeps: int,
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], float]:
    n_k = len(terms)
    p = len(terms[0])
    psi = _make_rand_rc_mps_py(p, max(4, chi_max), rng)

    def _step_l(ol: np.ndarray, tb: np.ndarray, tk: np.ndarray) -> np.ndarray:
        dbl, _, dbr = tb.shape
        dkl, _, dkr = tk.shape
        return tb.conj().reshape(dbl * 2, dbr).T @ (ol @ tk.reshape(dkl, 2 * dkr)).reshape(dbl * 2, dkr)

    def _step_r(or_n: np.ndarray, tb: np.ndarray, tk: np.ndarray) -> np.ndarray:
        dbl, _, dbr = tb.shape
        dkl, _, dkr = tk.shape
        # `out[ab, ak] = sum_{s, bb, bk} conj(tb[ab, s, bb]) * or_n[bb, bk] * tk[ak, s, bk]`
        t1 = np.tensordot(tb.conj(), or_n, axes=([2], [0]))  # (dbl, 2, dkr)
        return np.tensordot(t1, tk, axes=([1, 2], [1, 2]))  # (dbl, dkl)

    ov_l = [[np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)] for _ in range(n_k)]
    ov_r = [[np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)] for _ in range(n_k)]
    for m in range(n_k):
        for q in range(p - 1, 0, -1):
            ov_r[m][q] = _step_r(ov_r[m][q + 1], psi[q], terms[m][q])

    nu = 0.0
    for _ in range(max(2, n_sweeps)):
        for k in range(p - 1):
            dl = psi[k].shape[0]
            dr = psi[k + 1].shape[2]
            rhs = np.zeros((dl, 2, 2, dr), dtype=np.complex128)
            for m in range(n_k):
                th_m = np.tensordot(terms[m][k], terms[m][k + 1], axes=([2], [0]))
                p1 = np.tensordot(ov_l[m][k], th_m, axes=([1], [0]))
                rhs += coeffs[m] * np.tensordot(p1, ov_r[m][k + 2], axes=([3], [1]))
            ak, bk1, nu, _, _ = _split_2site_unit_py(rhs, chi_max, True)
            if nu <= 1.0e-28:
                return psi, 0.0
            psi[k], psi[k + 1] = ak, bk1
            for m in range(n_k):
                ov_l[m][k + 1] = _step_l(ov_l[m][k], ak, terms[m][k])
        for k in range(p - 2, -1, -1):
            dl = psi[k].shape[0]
            dr = psi[k + 1].shape[2]
            rhs = np.zeros((dl, 2, 2, dr), dtype=np.complex128)
            for m in range(n_k):
                th_m = np.tensordot(terms[m][k], terms[m][k + 1], axes=([2], [0]))
                p1 = np.tensordot(ov_l[m][k], th_m, axes=([1], [0]))
                rhs += coeffs[m] * np.tensordot(p1, ov_r[m][k + 2], axes=([3], [1]))
            ak, bk1, nu, _, _ = _split_2site_unit_py(rhs, chi_max, False)
            if nu <= 1.0e-28:
                return psi, 0.0
            psi[k], psi[k + 1] = ak, bk1
            for m in range(n_k):
                ov_r[m][k + 1] = _step_r(ov_r[m][k + 2], bk1, terms[m][k + 1])
    return psi, nu


def _camps_ground_state_trials_py(
    h_tab_meV: PauliSumTable,
    plaq_list: List[List[Tuple[int, str]]],
    chi_gs: int,
    gs_sweeps: int,
    gs_polish_sweeps: int,
    gs_mode_str: str,
    seed: int,
    gs_trials: int,
) -> "CliffordAugmentedMPS":
    """
    Pure-Python counterpart of `prepare_camps_ground_state` (C++): runs `gs_trials` independent
    CAMPS / MPS ground-state optimizations and returns the solver with the lowest energy. As in the C++
    code, with `gs_mode = "camps_flux"` and two or more trials every odd trial starts without the flux
    disentangler, so that a small periodic cluster whose ground state lies in a non-zero flux sector
    cannot trap all trials in the flux-pinned frame.
    """
    p = int(h_tab_meV.num_qubits)
    use_flux = gs_mode_str in ("camps_flux", "flux_mps") and len(plaq_list) > 0
    camps_mode = "camps" if gs_mode_str in ("camps_flux", "camps") else "mps"
    n_tr = max(1, int(gs_trials))
    best: CliffordAugmentedMPS | None = None
    best_e = float("inf")
    for ti in range(n_tr):
        trial_flux = use_flux and not (gs_mode_str == "camps_flux" and n_tr >= 2 and ti % 2 == 1)
        gen_mod = GenericPauliSpinModel(p, h_tab_meV, plaq_list if trial_flux else [], l1=p, l2=1)
        solver = CliffordAugmentedMPS(
            gen_mod, chi_max=max(2, chi_gs), mode=camps_mode, use_flux_init=trial_flux, seed=int(seed) + 7919 * ti
        )
        res = solver.run(n_sweeps=max(2, gs_sweeps), polish_sweeps=max(1, gs_polish_sweeps), tol=1.0e-9)
        if float(res["energy"]) < best_e:
            best_e = float(res["energy"])
            best = solver
            best.last_run_result = res  # type: ignore[attr-defined]
    assert best is not None
    return best


def _run_py_chebyshev_or_tdvp(
    method_low: str,
    h_tab_meV: PauliSumTable,
    plaq_tab: PauliSumTable,
    pauli_site_coeffs: np.ndarray,
    q_phases: np.ndarray,
    source_sites: Sequence[int],
    chi_gs: int,
    chi_dyn: int,
    n_cheb: int,
    dt_meV_inv: float,
    n_steps: int,
    gs_sweeps: int,
    gs_polish_sweeps: int,
    gs_mode_str: str,
    energy_ceiling_override: float,
    seed: int,
    gs_trials: int = 1,
) -> Dict[str, Any]:
    """Pure-Python CAMPS + Chebyshev-MPS / TDVP2 fallback."""
    from .camps import _PAULI_2Q_MATS, _PAULI_MATS

    p = int(h_tab_meV.num_qubits)
    e_weyl = _compute_weyl_upper_bound_py(h_tab_meV, 1.0)
    e_weyl_lo = -_compute_weyl_upper_bound_py(h_tab_meV, -1.0)
    use_flux = gs_mode_str in ("camps_flux", "flux_mps") and plaq_tab.num_terms > 0
    camps_mode = "camps" if gs_mode_str in ("camps_flux", "camps") else "mps"

    plaq_list: List[List[Tuple[int, str]]] = []
    if use_flux:
        axes_map = {(1, 0): "x", (0, 1): "z", (1, 1): "y"}
        for r in range(plaq_tab.num_terms):
            row_ops = []
            for q in range(p):
                key = (int(plaq_tab.x_bits[r, q]), int(plaq_tab.z_bits[r, q]))
                if key in axes_map:
                    row_ops.append((q, axes_map[key]))
            if row_ops:
                plaq_list.append(row_ops)

    solver = _camps_ground_state_trials_py(
        h_tab_meV, plaq_list, chi_gs, gs_sweeps, gs_polish_sweeps, gs_mode_str, seed, gs_trials
    )
    res_gs = solver.last_run_result  # type: ignore[attr-defined]
    e0 = float(res_gs["energy"])
    phi0 = [t.copy() for t in solver.tensors]
    h_eff = solver.h_eff.copy()
    m_terms = int(h_eff.num_terms)
    sw_h = h_eff.signed_weights()
    p_codes = (h_eff.x_bits.astype(np.int32) | (h_eff.z_bits.astype(np.int32) << 1))  # (M, P)

    axes_ch = ("x", "y", "z")
    sp_terms = [(1.0, [(j, axes_ch[b])]) for j in range(p) for b in range(3)]
    sp_eff = PauliSumTable.from_terms(p, sp_terms)
    if solver.clifford_gates:
        sp_eff.conjugate_gates_in_place(solver.clifford_gates, adjoint=True)
    pauli_phi0 = [_mps_apply_pauli_row_py(sp_eff, r, phi0) for r in range(3 * p)]
    sp_means = np.array([float(np.real(_mps_inner_py(phi0, pauli_phi0[r]))) for r in range(3 * p)], dtype=np.float64)
    rng = np.random.default_rng(int(seed) + 17)

    def _c_left_asym(lp: np.ndarray, tb: np.ndarray, tk: np.ndarray, q: int) -> np.ndarray:
        # lp: (M, dl_b, dl_k) -> (M, dr_b, dr_k)
        t_mid = np.einsum("mab,bsd->masd", lp, tk)  # (M, dl_b, 2, dr_k)
        p_m = _PAULI_MATS[p_codes[:, q]]  # (M, 2, 2)
        p_t = np.einsum("mts,masd->matd", p_m, t_mid)
        return np.einsum("atc,matd->mcd", np.conj(tb), p_t)

    def _c_right_asym(rn: np.ndarray, tb: np.ndarray, tk: np.ndarray, q: int) -> np.ndarray:
        # rn: (M, dr_k, dr_b) -> (M, dl_k, dl_b) (ket_bond x bra_bond!)
        t_mid = np.einsum("aks,msb->makb", tk, rn)  # (M, dl_k, 2, dr_b)
        p_m = _PAULI_MATS[p_codes[:, q]]  # (M, 2, 2) `P_{t, k}`
        p_t = np.einsum("mtk,makb->matb", p_m, t_mid)
        return np.einsum("matb,ctb->mac", p_t, np.conj(tb))

    if method_low == "chebyshev_mps":
        has_ceil = math.isfinite(energy_ceiling_override) and (energy_ceiling_override > e0 + 1.0e-12)
        e_top = energy_ceiling_override if has_ceil else e_weyl
        e_bot = min(e0, e_weyl_lo)
        e_span_min = max(1.0e-12, 1.0e-6 * max(abs(e0), abs(e_weyl), abs(e_weyl_lo)))
        w_hi = max(e_span_min, e_top - e0)
        w_lo = min(0.0, e_bot - e0)
        b_shift = 0.5 * (w_hi + w_lo)
        a_scale = 0.5 * (w_hi - w_lo) / 0.97
        n_q = int(q_phases.shape[0])
        n_mom = max(4, int(n_cheb))
        moments = np.zeros((n_q, 3, 3, n_mom), dtype=np.complex128)
        init_nsq = np.zeros((n_q, 3), dtype=np.float64)
        max_s = 0.0
        max_tr = 0.0
        max_dbl = 0.0

        def _cheb_step_py(
            c_h: float, c_n: float, hat_n: List[np.ndarray], c_p: float, hat_p: List[np.ndarray] | None
        ) -> Tuple[List[np.ndarray], float, float, float]:
            psi = _make_rand_rc_mps_py(p, max(4, chi_dyn), rng)
            lh = [np.ones((m_terms, 1, 1), dtype=np.complex128) for _ in range(p + 1)]
            rh = [np.ones((m_terms, 1, 1), dtype=np.complex128) for _ in range(p + 1)]
            oln = [np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)]
            orn = [np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)]
            olp = [np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)]
            orp = [np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)]

            def _sr(or_nx: np.ndarray, tb: np.ndarray, tk: np.ndarray) -> np.ndarray:
                return np.tensordot(np.tensordot(tb.conj(), or_nx, axes=([2], [0])), tk, axes=([1, 2], [1, 2]))

            def _sl(ol_pr: np.ndarray, tb: np.ndarray, tk: np.ndarray) -> np.ndarray:
                dbl, _, dbr = tb.shape
                dkl, _, dkr = tk.shape
                return tb.conj().reshape(dbl * 2, dbr).T @ (ol_pr @ tk.reshape(dkl, 2 * dkr)).reshape(dbl * 2, dkr)

            for q in range(p - 1, 0, -1):
                rh[q] = _c_right_asym(rh[q + 1], psi[q], hat_n[q], q)
                orn[q] = _sr(orn[q + 1], psi[q], hat_n[q])
                if hat_p is not None:
                    orp[q] = _sr(orp[q + 1], psi[q], hat_p[q])

            nu_out = 0.0
            ms_loc = 0.0
            mt_loc = 0.0
            for _ in range(2):
                for moving_r, k_iter in ((True, range(p - 1)), (False, range(p - 2, -1, -1))):
                    if not moving_r:
                        ms_loc, mt_loc = 0.0, 0.0
                    for k in k_iter:
                        dl_b = psi[k].shape[0]
                        dr_b = psi[k + 1].shape[2]
                        th_n = np.tensordot(hat_n[k], hat_n[k + 1], axes=([2], [0]))  # (dl_k, 2, 2, dr_k)
                        dl_k, _, _, dr_k = th_n.shape
                        pc2 = (p_codes[:, k] << 2) | p_codes[:, k + 1]
                        p2_m = _PAULI_2Q_MATS[pc2]  # (M, 4, 4)
                        p_th = np.einsum("mst,atd->masd", p2_m, th_n.reshape(dl_k, 4, dr_k))  # (M, dl_k, 4, dr_k)
                        pr_r = np.einsum("masd,mdr->masr", p_th, rh[k + 2])
                        l_pr = np.einsum("m,mla,masr->lsr", c_h * sw_h, lh[k], pr_r)
                        rhs = l_pr.reshape(dl_b, 2, 2, dr_b)
                        rhs += c_n * np.tensordot(np.tensordot(oln[k], th_n, axes=([1], [0])), orn[k + 2], axes=([3], [1]))
                        if hat_p is not None and abs(c_p) > 1.0e-30:
                            th_p = np.tensordot(hat_p[k], hat_p[k + 1], axes=([2], [0]))
                            rhs += c_p * np.tensordot(np.tensordot(olp[k], th_p, axes=([1], [0])), orp[k + 2], axes=([3], [1]))
                        ak, bk1, nu_out, sv_b, tr_b = _split_2site_unit_py(rhs, chi_dyn, moving_r)
                        if nu_out <= 1.0e-28:
                            return psi, 0.0, 0.0, 0.0
                        psi[k], psi[k + 1] = ak, bk1
                        if moving_r:
                            lh[k + 1] = _c_left_asym(lh[k], ak, hat_n[k], k)
                            oln[k + 1] = _sl(oln[k], ak, hat_n[k])
                            if hat_p is not None:
                                olp[k + 1] = _sl(olp[k], ak, hat_p[k])
                        else:
                            ms_loc = max(ms_loc, sv_b)
                            mt_loc = max(mt_loc, tr_b)
                            rh[k + 1] = _c_right_asym(rh[k + 2], bk1, hat_n[k + 1], k + 1)
                            orn[k + 1] = _sr(orn[k + 2], bk1, hat_n[k + 1])
                            if hat_p is not None:
                                orp[k + 1] = _sr(orp[k + 2], bk1, hat_p[k + 1])
            return psi, nu_out, ms_loc, mt_loc

        for iq in range(n_q):
            hat_t0: List[List[np.ndarray]] = [[], [], []]
            nu0 = [0.0, 0.0, 0.0]
            for alpha in range(3):
                lc_c: List[complex] = []
                lc_t: List[List[np.ndarray]] = []
                id_sh = 0.0j
                for j in range(p):
                    ph_j = complex(q_phases[iq, j])
                    for b in range(3):
                        cb = float(pauli_site_coeffs[alpha * p + j, b])
                        if abs(cb) <= 1.0e-15:
                            continue
                        lc_c.append(ph_j * cb)
                        lc_t.append(pauli_phi0[3 * j + b])
                        id_sh -= ph_j * (cb * float(sp_means[3 * j + b]))
                if abs(id_sh) > 1.0e-15:
                    lc_c.append(id_sh)
                    lc_t.append(phi0)
                if lc_t:
                    hat_t0[alpha], nu0[alpha] = _fit_mps_lc_py(lc_c, lc_t, max(4, chi_dyn), 3, rng)
                    init_nsq[iq, alpha] = nu0[alpha] ** 2

            for beta in range(3):
                if nu0[beta] <= 1.0e-15:
                    continue
                for alpha in range(3):
                    if nu0[alpha] > 1.0e-15:
                        ov = 1.0 + 0.0j if alpha == beta else _mps_inner_py(hat_t0[alpha], hat_t0[beta])
                        moments[iq, alpha, beta, 0] = (nu0[alpha] * nu0[beta]) * ov
                nu_hist = [0.0] * n_mom
                nu_hist[0] = nu0[beta]
                hat_prev = hat_t0[beta]
                nu_prev = nu0[beta]
                hat_cur, nu_cur, s1, tr1 = _cheb_step_py(
                    nu_prev / a_scale, -nu_prev * (e0 + b_shift) / a_scale, hat_prev, 0.0, None
                )
                max_s, max_tr = max(max_s, s1), max(max_tr, tr1)
                nu_hist[1] = nu_cur
                if nu_cur > 1.0e-28:
                    for alpha in range(3):
                        if nu0[alpha] > 1.0e-15:
                            moments[iq, alpha, beta, 1] = (nu0[alpha] * nu_cur) * _mps_inner_py(hat_t0[alpha], hat_cur)
                for n in range(1, n_mom - 1):
                    if nu_cur <= 1.0e-28 and nu_prev <= 1.0e-28:
                        break
                    hat_nxt, nu_nxt, sn, trn = _cheb_step_py(
                        2.0 * nu_cur / a_scale, -2.0 * nu_cur * (e0 + b_shift) / a_scale, hat_cur, -nu_prev, hat_prev
                    )
                    max_s, max_tr = max(max_s, sn), max(max_tr, trn)
                    nu_hist[n + 1] = nu_nxt
                    if nu_nxt > 1.0e-28:
                        for alpha in range(3):
                            if nu0[alpha] > 1.0e-15:
                                moments[iq, alpha, beta, n + 1] = (nu0[alpha] * nu_nxt) * _mps_inner_py(
                                    hat_t0[alpha], hat_nxt
                                )
                    if ((n + 1) & 1) == 0:
                        mh = (n + 1) // 2
                        mu0 = float(np.real(moments[iq, beta, beta, 0]))
                        if mu0 > 1.0e-12:
                            max_dbl = max(
                                max_dbl,
                                abs(float(np.real(moments[iq, beta, beta, n + 1])) - (2.0 * (nu_hist[mh] ** 2) - mu0)) / mu0,
                            )
                    hat_prev, nu_prev = hat_cur, nu_cur
                    hat_cur, nu_cur = hat_nxt, nu_nxt

        return {
            "e0": e0,
            "e_weyl_upper": e_weyl,
            "a_scale": a_scale,
            "b_shift": b_shift,
            "gs_half_cut_entropy": float(res_gs["mps_half_cut_entropy"]),
            "gs_disentangle_moves": int(res_gs["disentangle_moves"]),
            "gs_num_clifford_gates": int(res_gs["num_clifford_gates"]),
            "max_dyn_entropy": max_s,
            "max_trunc_weight": max_tr,
            "max_doubling_audit_error": max_dbl,
            "init_fit_norm_sq": init_nsq,
            "moments": moments,
        }

    # Pure-Python 2-site TDVP fallback
    def _krylov_exp_py(mv_fn: Any, v0: np.ndarray, dt_s: float, m_k: int = 16) -> np.ndarray:
        vf = v0.reshape(-1)
        nrm = float(np.linalg.norm(vf))
        if nrm <= 1.0e-30 or abs(dt_s) <= 1.0e-16:
            return v0
        dim = int(vf.size)
        ms = min(m_k, dim)
        V = np.zeros((ms, dim), dtype=np.complex128)
        V[0] = vf / nrm
        al = np.zeros(ms)
        be = np.zeros(ms)
        ku = ms
        for j in range(ms):
            w = mv_fn(V[j].reshape(v0.shape)).reshape(-1) - e0 * V[j]
            if j > 0:
                w -= be[j - 1] * V[j - 1]
            aj = float(np.real(np.vdot(V[j], w)))
            al[j] = aj
            w -= aj * V[j]
            if j > 0:
                w -= (V[: j + 1].conj() @ w) @ V[: j + 1]
            bj = float(np.linalg.norm(w))
            if bj <= 1.0e-13 or j == ms - 1:
                ku = j + 1
                break
            be[j] = bj
            V[j + 1] = w / bj
        tm = np.diag(al[:ku])
        if ku > 1:
            ib = np.arange(ku - 1)
            tm[ib, ib + 1] = be[: ku - 1]
            tm[ib + 1, ib] = be[: ku - 1]
        te, tv = np.linalg.eigh(tm)
        ck = tv @ (np.exp(-1j * dt_s * te) * tv[0, :])
        return (nrm * (ck @ V[:ku])).reshape(v0.shape)

    site_means = np.zeros((3, p), dtype=np.float64)
    for a in range(3):
        for j in range(p):
            site_means[a, j] = float(np.dot(pauli_site_coeffs[a * p + j], sp_means[3 * j : 3 * j + 3]))

    n_src = len(source_sites)
    corr = np.zeros((3, 3, n_src, n_steps + 1, p), dtype=np.complex128)
    max_s = 0.0
    max_tr = 0.0
    hdt = 0.5 * float(dt_meV_inv)
    sw_max_py = float(np.max(np.abs(sw_h))) if sw_h.size > 0 else 0.0
    right_cross_terms = [
        np.flatnonzero((np.abs(sw_h) > 1.0e-15 * sw_max_py) & np.any(p_codes[:, k_cut + 1 :] != 0, axis=1))
        for k_cut in range(p - 1)
    ]
    left_cross_terms = [
        np.flatnonzero((np.abs(sw_h) > 1.0e-15 * sw_max_py) & np.any(p_codes[:, : k_cut + 1] != 0, axis=1))
        for k_cut in range(p - 1)
    ]

    def _split_2site_with_subspace_expansion_py(
        k_idx: int,
        th_blk: np.ndarray,
        moving_right: bool,
        le_k: np.ndarray,
        re_k2: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        ak, bk1, _, sv_b, tr_b = _split_2site_unit_py(th_blk, chi_dyn, moving_right)
        dl, _, _, dr = th_blk.shape
        k0 = int(ak.shape[2])
        n_q_cut = min(k_idx + 1, p - 1 - k_idx)
        max_cut_rank = min(int(chi_dyn), 1 << n_q_cut) if n_q_cut < 20 else int(chi_dyn)
        if k0 >= max_cut_rank or sw_max_py <= 1.0e-30:
            return ak, bk1, sv_b, tr_b
        th_nrm = float(np.linalg.norm(th_blk))
        if th_nrm <= 1.0e-30:
            return ak, bk1, sv_b, tr_b
        th_norm = th_blk / th_nrm

        if moving_right:
            target_cap = min(max_cut_rank, 2 * dl)
            idx_cr = right_cross_terms[k_idx]
            if k0 >= target_cap or idx_cr.size == 0:
                return ak, bk1, sv_b, tr_b
            u0 = ak.reshape(2 * dl, k0)
            w_rel = sw_h[idx_cr] / sw_max_py
            x_all = np.einsum(
                "mla,mts,asud->mltud",
                le_k[idx_cr],
                _PAULI_MATS[p_codes[idx_cr, k_idx]],
                th_norm,
            ).reshape(idx_cr.size, 2 * dl, 2 * dr)
            # Two-pass orthogonal projection onto (I - u0 @ u0^H)
            x_all = x_all - np.einsum("ak,bk,mbd->mad", u0, u0.conj(), x_all)
            x_all = x_all - np.einsum("ak,bk,mbd->mad", u0, u0.conj(), x_all)
            w2 = w_rel * w_rel
            wxn2 = w2 * np.sum((x_all.real ** 2) + (x_all.imag ** 2), axis=(1, 2))
            keep_m = wxn2 > 1.0e-22
            if not np.any(keep_m):
                return ak, bk1, sv_b, tr_b
            xm = x_all[keep_m]
            g_ext = np.einsum("m,mac,mbc->ab", w2[keep_m], xm, xm.conj())
            g_ext = 0.5 * (g_ext + g_ext.conj().T)
            evals, evecs = np.linalg.eigh(g_ext)
            ev_max = float(evals[-1])
            if ev_max <= 1.0e-22:
                return ak, bk1, sv_b, tr_b
            ev_cut = max(1.0e-22, 1.0e-22 * ev_max)
            max_add = target_cap - k0
            ext_cols: List[np.ndarray] = []
            for idx_e in range(2 * dl - 1, -1, -1):
                if len(ext_cols) >= max_add or float(evals[idx_e]) <= ev_cut:
                    break
                col = evecs[:, idx_e].copy()
                col = col - u0 @ (u0.conj().T @ col)
                for prev in ext_cols:
                    col = col - prev * np.vdot(prev, col)
                cn1 = float(np.linalg.norm(col))
                if cn1 <= 1.0e-6:
                    continue
                col = col / cn1
                col = col - u0 @ (u0.conj().T @ col)
                for prev in ext_cols:
                    col = col - prev * np.vdot(prev, col)
                cn2 = float(np.linalg.norm(col))
                if cn2 > 0.5:
                    ext_cols.append(col / cn2)
            if not ext_cols:
                return ak, bk1, sv_b, tr_b
            u_full = np.column_stack([u0, *ext_cols])
            k_new = int(u_full.shape[1])
            ak_new = u_full.reshape(dl, 2, k_new)
            bk1_new = np.zeros((k_new, 2, dr), dtype=np.complex128)
            bk1_new[:k0] = bk1
            return ak_new, bk1_new, sv_b, tr_b

        target_cap = min(max_cut_rank, 2 * dr)
        idx_cl = left_cross_terms[k_idx]
        if k0 >= target_cap or idx_cl.size == 0:
            return ak, bk1, sv_b, tr_b
        v0 = bk1.reshape(k0, 2 * dr).conj().T  # (2 * dr, k0)
        w_rel = sw_h[idx_cl] / sw_max_py
        x_all = np.einsum(
            "asud,mvu,mdr->masvr",
            th_norm,
            _PAULI_MATS[p_codes[idx_cl, k_idx + 1]],
            re_k2[idx_cl],
        ).reshape(idx_cl.size, 2 * dl, 2 * dr)
        # Two-pass orthogonal projection onto (I - v0 @ v0^H) on the right bond
        x_all = x_all - (x_all @ v0) @ v0.conj().T
        x_all = x_all - (x_all @ v0) @ v0.conj().T
        w2 = w_rel * w_rel
        wxn2 = w2 * np.sum((x_all.real ** 2) + (x_all.imag ** 2), axis=(1, 2))
        keep_m = wxn2 > 1.0e-22
        if not np.any(keep_m):
            return ak, bk1, sv_b, tr_b
        xm = x_all[keep_m]
        g_ext = np.einsum("m,mca,mcb->ab", w2[keep_m], xm.conj(), xm)
        g_ext = 0.5 * (g_ext + g_ext.conj().T)
        evals, evecs = np.linalg.eigh(g_ext)
        ev_max = float(evals[-1])
        if ev_max <= 1.0e-22:
            return ak, bk1, sv_b, tr_b
        ev_cut = max(1.0e-22, 1.0e-22 * ev_max)
        max_add = target_cap - k0
        ext_cols_r: List[np.ndarray] = []
        for idx_e in range(2 * dr - 1, -1, -1):
            if len(ext_cols_r) >= max_add or float(evals[idx_e]) <= ev_cut:
                break
            col = evecs[:, idx_e].copy()
            col = col - v0 @ (v0.conj().T @ col)
            for prev in ext_cols_r:
                col = col - prev * np.vdot(prev, col)
            cn1 = float(np.linalg.norm(col))
            if cn1 <= 1.0e-6:
                continue
            col = col / cn1
            col = col - v0 @ (v0.conj().T @ col)
            for prev in ext_cols_r:
                col = col - prev * np.vdot(prev, col)
            cn2 = float(np.linalg.norm(col))
            if cn2 > 0.5:
                ext_cols_r.append(col / cn2)
        if not ext_cols_r:
            return ak, bk1, sv_b, tr_b
        v_full = np.column_stack([v0, *ext_cols_r])
        k_new = int(v_full.shape[1])
        ak_new = np.zeros((dl, 2, k_new), dtype=np.complex128)
        ak_new[:, :, :k0] = ak
        bk1_new = v_full.conj().T.reshape(k_new, 2, dr)
        return ak_new, bk1_new, sv_b, tr_b

    for beta in range(3):
        for si, r0 in enumerate(source_sites):
            lc_c = []
            lc_t = []
            for b in range(3):
                cb = float(pauli_site_coeffs[beta * p + r0, b])
                if abs(cb) > 1.0e-15:
                    lc_c.append(complex(cb))
                    lc_t.append(pauli_phi0[3 * r0 + b])
            if abs(site_means[beta, r0]) > 1.0e-15:
                lc_c.append(complex(-site_means[beta, r0]))
                lc_t.append(phi0)
            if not lc_t:
                continue
            psi_t, nu0_t = _fit_mps_lc_py(lc_c, lc_t, max(4, chi_dyn), 3, rng)
            if nu0_t <= 1.0e-15:
                continue

            for step in range(n_steps + 1):
                if step > 0:
                    le = [np.ones((m_terms, 1, 1), dtype=np.complex128) for _ in range(p + 1)]
                    re = [np.ones((m_terms, 1, 1), dtype=np.complex128) for _ in range(p + 1)]
                    for q in range(p - 1, 0, -1):
                        re[q] = _c_right_asym(re[q + 1], psi_t[q], psi_t[q], q)

                    for k in range(p - 1):
                        th0 = np.tensordot(psi_t[k], psi_t[k + 1], axes=([2], [0]))
                        dl, _, _, dr = th0.shape
                        pc2 = (p_codes[:, k] << 2) | p_codes[:, k + 1]
                        p2m = _PAULI_2Q_MATS[pc2]

                        def _mv2(x_blk: np.ndarray, _le=le[k], _re=re[k + 2], _p2m=p2m, _dl=dl, _dr=dr) -> np.ndarray:
                            pth = np.einsum("mst,atd->masd", _p2m, x_blk.reshape(_dl, 4, _dr))
                            pr = np.einsum("masd,mdr->masr", pth, _re)
                            return np.einsum("m,mla,masr->lsr", sw_h, _le, pr).reshape(_dl, 2, 2, _dr)

                        th_ev = _krylov_exp_py(_mv2, th0, +hdt)
                        ak, bk1, sv_b, tr_b = _split_2site_with_subspace_expansion_py(
                            k, th_ev, True, le[k], re[k + 2]
                        )
                        max_s, max_tr = max(max_s, sv_b), max(max_tr, tr_b)
                        psi_t[k], psi_t[k + 1] = ak, bk1
                        le[k + 1] = _c_left_asym(le[k], ak, ak, k)
                        if k < p - 2:
                            pm1 = _PAULI_MATS[p_codes[:, k + 1]]

                            def _mv1(x1: np.ndarray, _le1=le[k + 1], _re1=re[k + 2], _pm1=pm1) -> np.ndarray:
                                px = np.einsum("mts,asd->matd", _pm1, x1)
                                pr = np.einsum("matd,mdr->matr", px, _re1)
                                return np.einsum("m,mla,matr->ltr", sw_h, _le1, pr)

                            b_back = _krylov_exp_py(_mv1, psi_t[k + 1], -hdt)
                            psi_t[k + 1] = b_back / max(1.0e-30, float(np.linalg.norm(b_back)))

                    for k in range(p - 2, -1, -1):
                        th0 = np.tensordot(psi_t[k], psi_t[k + 1], axes=([2], [0]))
                        dl, _, _, dr = th0.shape
                        pc2 = (p_codes[:, k] << 2) | p_codes[:, k + 1]
                        p2m = _PAULI_2Q_MATS[pc2]

                        def _mv2r(x_blk: np.ndarray, _le=le[k], _re=re[k + 2], _p2m=p2m, _dl=dl, _dr=dr) -> np.ndarray:
                            pth = np.einsum("mst,atd->masd", _p2m, x_blk.reshape(_dl, 4, _dr))
                            pr = np.einsum("masd,mdr->masr", pth, _re)
                            return np.einsum("m,mla,masr->lsr", sw_h, _le, pr).reshape(_dl, 2, 2, _dr)

                        th_ev = _krylov_exp_py(_mv2r, th0, +hdt)
                        ak, bk1, sv_b, tr_b = _split_2site_with_subspace_expansion_py(
                            k, th_ev, False, le[k], re[k + 2]
                        )
                        max_s, max_tr = max(max_s, sv_b), max(max_tr, tr_b)
                        psi_t[k], psi_t[k + 1] = ak, bk1
                        re[k + 1] = _c_right_asym(re[k + 2], bk1, bk1, k + 1)
                        if k > 0:
                            pm1 = _PAULI_MATS[p_codes[:, k]]

                            def _mv1l(x1: np.ndarray, _le1=le[k], _re1=re[k + 1], _pm1=pm1) -> np.ndarray:
                                px = np.einsum("mts,asd->matd", _pm1, x1)
                                pr = np.einsum("matd,mdr->matr", px, _re1)
                                return np.einsum("m,mla,matr->ltr", sw_h, _le1, pr)

                            a_back = _krylov_exp_py(_mv1l, psi_t[k], -hdt)
                            psi_t[k] = a_back / max(1.0e-30, float(np.linalg.norm(a_back)))

                ov0 = _mps_inner_py(phi0, psi_t)
                pov = np.array([_mps_inner_py(pauli_phi0[r], psi_t) for r in range(3 * p)], dtype=np.complex128)
                for alpha in range(3):
                    for j in range(p):
                        val = -site_means[alpha, j] * ov0 + np.dot(pauli_site_coeffs[alpha * p + j], pov[3 * j : 3 * j + 3])
                        corr[alpha, beta, si, step, j] = nu0_t * val

    return {
        "e0": e0,
        "gs_half_cut_entropy": float(res_gs["mps_half_cut_entropy"]),
        "gs_disentangle_moves": int(res_gs["disentangle_moves"]),
        "gs_num_clifford_gates": int(res_gs["num_clifford_gates"]),
        "max_dyn_entropy": max_s,
        "max_trunc_weight": max_tr,
        "correlator": corr,
    }


# ============================================================================
# 3. Main Zero-Temperature MPS / CAMPS Dynamical Structure-Factor Entry Point
# ============================================================================


def run_zero_t_mps_dynamical_structure_factor(
    model: SpinModelSpec | CrystalSpinGraph | FrustratedSpin2DModel | JKGammaJ3Honeycomb | Mapping[str, Any],
    *,
    q_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    method: str = "chebyshev_mps",  # "chebyshev_mps", "tdvp2", or "exact_lanczos_ed"
    gs_mode: str = "camps_flux",  # "camps_flux", "camps", "flux_mps", or "mps"
    observable: str = "spin",  # "spin" or "magnetic_moment"
    chi_gs: int = 24,
    chi_dyn: int = 32,
    n_cheb: int = 120,
    n_fit_sweeps: int = 2,
    t_max_meV_inv: float | None = None,
    dt_meV_inv: float | None = None,
    eta_broadening_meV: float | None = None,
    tdvp_window: str = "gaussian",  # "gaussian" or "lorentzian"
    source_sites: Sequence[int] | str = "auto",
    gs_sweeps: int = 10,
    gs_polish_sweeps: int = 2,
    gs_trials: int = 2,
    energy_ceiling_meV: float | None = None,
    energy_unit: str | None = None,
    g_tensor: np.ndarray | None = None,
    seed: int = 42,
    use_cpp: bool = True,
) -> ZeroTMPSDynamicsResult:
    """
    Evaluates the zero-temperature `3 x 3` dynamical spin / magnetic-moment structure-factor tensor
    `S_{ab}(q, omega; T = 0)` (`int d_omega S_{ab}(q, omega) == S_{ab}^{static}(q)`) on Spin-1/2
    clusters up to `P <= 64` spins using `CAMPS` ground-state disentangling paired with either
    Jackson-damped Chebyshev-MPS (`method="chebyshev_mps"`) or symmetric 2-site Krylov TDVP (`method="tdvp2"`).
    """
    t0 = time.perf_counter()
    sp = _coerce_spin_half_spec(model)
    if (
        sp.is_spin1
        or sp.is_bosonic
        or sp.is_fermionic
        or sp.is_multilayer_hubbard
        or sp.is_kondo_lattice
        or sp.is_periodic_anderson
        or sp.is_impurity
        or getattr(sp, "is_custom_fermion_lattice", False)
    ):
        raise ValueError(
            f"run_zero_t_mps_dynamical_structure_factor targets Spin-1/2 Pauli-sum models (got family={sp.family!r})."
        )

    if energy_unit is not None:
        e_unit = str(energy_unit)
    elif isinstance(sp.metadata, Mapping) and "energy_unit" in sp.metadata:
        e_unit = str(sp.metadata["energy_unit"])
    else:
        e_unit = "meV"
    e_scale = float(energy_to_mev(1.0, e_unit))

    h_tab_raw, plaq_tab_raw, native_mod = build_pauli_hamiltonian(sp)
    vac_set = {int(v) for v in (sp.vacancy_sites or ())}
    if vac_set:
        n_full_est: int | None = None
        if getattr(sp, "is_frustrated_2d_spin", False) and hasattr(native_mod, "n_sites"):
            n_full_est = int(native_mod.n_sites)
        elif getattr(sp, "is_custom_spin_lattice", False):
            n_full_est = len(sp.site_positions) if sp.site_positions else int(sp.resolved_n_sites())
        elif sp.family == "heisenberg_xyz_chain":
            n_full_est = int(sp.resolved_n_sites())
        elif sp.family in ("jkgamma_j3", "kitaev_honeycomb", "kitaev_heisenberg"):
            n_full_est = 2 * int(sp.l1) * int(sp.l2)
        if n_full_est is not None and int(h_tab_raw.num_qubits) == n_full_est and any(0 <= v < n_full_est for v in vac_set):
            h_tab_raw = _compact_pauli_table_vacancies_local(h_tab_raw, vac_set)
            plaq_tab_raw = _compact_pauli_table_vacancies_local(plaq_tab_raw, vac_set)
    p = int(h_tab_raw.num_qubits)
    h_tab_meV = PauliSumTable(
        p,
        h_tab_raw.x_bits.copy(),
        h_tab_raw.z_bits.copy(),
        h_tab_raw.signs.copy(),
        (e_scale * h_tab_raw.weights).astype(np.float64),
    )

    pos, q_def, auto_srcs = _extract_lattice_geometry(sp, p)
    if vac_set and pos.shape[0] > p:
        pos = np.asarray([pos[i] for i in range(pos.shape[0]) if i not in vac_set], dtype=np.float64).reshape(p, -1)
    d_pos = int(pos.shape[1])
    qs = q_def if q_vectors is None else np.asarray(q_vectors, dtype=np.float64)
    if qs.ndim == 1:
        if d_pos == 1:
            qs = qs[:, None]
        elif qs.size == d_pos or qs.size in (2, 3):
            qs = qs[None, :]
        else:
            raise ValueError(
                f"1D q_vectors of length {qs.size} is ambiguous for a {d_pos}D lattice; "
                f"pass a 2D array of shape (N_q, {d_pos})."
            )
    if qs.shape[1] != d_pos:
        # Pad or slice reciprocal vectors to match `pos` spatial dimension
        qs_fix = np.zeros((qs.shape[0], d_pos), dtype=np.float64)
        d_min = min(int(qs.shape[1]), d_pos)
        qs_fix[:, :d_min] = qs[:, :d_min]
        qs = qs_fix

    if eta_broadening_meV is not None:
        eta_chk = float(eta_broadening_meV)
        if not math.isfinite(eta_chk) or eta_chk <= 0.0:
            raise ValueError(f"eta_broadening_meV must be finite and strictly positive, got {eta_broadening_meV!r}.")

    n_q = int(qs.shape[0])
    q_phases = np.exp(+1j * (qs @ pos.T)) / math.sqrt(float(p))  # (N_q, P)
    pauli_coeffs = _build_pauli_site_coeffs(sp, p, observable, g_tensor)

    typ_e = max(1.0e-9, float(np.sum(h_tab_meV.weights)) / float(max(1, p)))
    if omegas_meV is None:
        w_grid = np.linspace(-0.6 * typ_e, 5.0 * typ_e, 241, dtype=np.float64)
    else:
        w_grid = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
        if w_grid.size < 2:
            raise ValueError(f"omegas_meV must contain at least 2 frequency points, got {w_grid.size}.")
        if not np.all(np.isfinite(w_grid)):
            raise ValueError("omegas_meV must contain only finite values.")
    dw = np.gradient(w_grid)

    meth = str(method).strip().lower()
    if meth == "tdvp2":
        win_norm = str(tdvp_window).strip().lower()
        if win_norm not in ("gaussian", "lorentzian"):
            raise ValueError(f"Unknown tdvp_window {tdvp_window!r}; expected 'gaussian' or 'lorentzian'.")
    from .thermo_dynamics import _resolve_source_sites

    is_ed = meth in ("exact", "ed", "exact_ed", "exact_lanczos_ed", "lanczos_ed")
    # Like the finite-T functions: numbers count the sites of the full lattice, vacancies and numbers outside it are refused.
    site_numbers = _resolve_source_sites(sp, p, "all", ())[1]
    if isinstance(source_sites, str):
        given_srcs: Tuple[int, ...] | None = None
        uses_all = source_sites.strip().lower() in ("auto", "unit_cell", "all")
    else:
        given_srcs = _resolve_source_sites(sp, p, source_sites, (), warn_non_ti_subset=(meth == "tdvp2"))[0]
        uses_all = set(given_srcs) == set(range(p))
    if (is_ed or meth == "chebyshev_mps") and not uses_all:
        raise ValueError(
            f"source_sites={source_sites!r} is only used by method='tdvp2'; {method!r} computes S(q, omega) from the "
            "operator of all sites."
        )
    if is_ed:
        eta_ed = float(eta_broadening_meV) if eta_broadening_meV is not None else max(0.03 * typ_e, 2.5 * float(np.median(np.diff(w_grid))))
        res_ed = _exact_lanczos_zero_t_sqw(
            h_tab_raw,
            e_scale,
            pauli_coeffs,
            qs,
            q_phases,
            w_grid,
            observable=observable,
            eta_meV=eta_ed,
            seed=seed,
        )
        # The site arrays in `audit` follow the order of the calculation: row k is the site `site_numbers[k]` of the full lattice.
        res_ed.audit["site_numbers"] = list(site_numbers)
        return res_ed
    if meth not in ("chebyshev_mps", "tdvp2"):
        raise ValueError(f"Unsupported zero-T MPS dynamics method {method!r}; expected 'chebyshev_mps', 'tdvp2', or 'exact_lanczos_ed'.")

    gsm = str(gs_mode).strip().lower()
    gs_mode_map = {"mps": 0, "camps": 1, "camps_id": 1, "camps_flux": 2, "flux_mps": 3}
    if gsm not in gs_mode_map:
        raise ValueError(f"Unsupported gs_mode {gs_mode!r}; expected 'camps_flux', 'camps', 'flux_mps', or 'mps'.")
    gs_mode_int = gs_mode_map[gsm]

    if isinstance(source_sites, str):
        s_low = source_sites.strip().lower()
        if s_low == "all":
            srcs = tuple(range(p))
        elif s_low in ("auto", "unit_cell"):
            from .thermo_dynamics import _all_q_commensurate_with_periods, _get_cluster_period_vectors

            bc_x_per = str(getattr(sp, "bc_x", "open")).strip().lower() == "periodic"
            bc_y_per = str(getattr(sp, "bc_y", "open")).strip().lower() == "periodic"
            is_1d_fam = sp.family == "heisenberg_xyz_chain"
            is_3d_fam = sp.family == "hyperhoneycomb_3d"
            has_open_bc = (not bc_x_per) if is_1d_fam else ((not (bc_x_per and bc_y_per)) if not is_3d_fam else False)
            has_pinning = abs(float(getattr(sp, "pinning_field", 0.0))) > 1.0e-15
            period_vecs_0t = _get_cluster_period_vectors(sp, p, d_pos)
            q_commensurate = _all_q_commensurate_with_periods(qs, period_vecs_0t)
            unverified_equiv = (
                bool(getattr(sp, "is_custom_spin_lattice", False))
                or bool(vac_set)
                or has_open_bc
                or has_pinning
                or _spec_active_local_fields(sp) is not None
                or not q_commensurate
            )
            if unverified_equiv:
                srcs = tuple(range(p))
            else:
                srcs = tuple(int(s) for s in auto_srcs if 0 <= int(s) < p) or tuple(range(p))
        elif s_low == "center":
            srcs = (p // 2,)
        else:
            raise ValueError(f"Unknown source_sites mode {source_sites!r}; expected 'auto', 'all', 'center', or site list.")
    else:
        srcs = given_srcs

    can_cpp = bool(
        use_cpp
        and _cpp is not None
        and hasattr(_cpp, "run_camps_chebyshev_moments_cpp")
        and hasattr(_cpp, "run_camps_tdvp2_spacetime_cpp")
    )
    e_ceil_arg = float(energy_ceiling_meV) if energy_ceiling_meV is not None else float("nan")
    w_max_abs = float(np.max(np.abs(w_grid))) if w_grid.size > 0 else (5.0 * typ_e)
    dt_use = (
        float(dt_meV_inv)
        if dt_meV_inv is not None
        else min(0.08 / typ_e, 0.5 * math.pi / max(1.0e-9, w_max_abs))
    )
    t_max_use = (
        float(t_max_meV_inv)
        if t_max_meV_inv is not None
        else (
            4.0 / max(1.0e-9, float(eta_broadening_meV))
            if eta_broadening_meV is not None
            else (12.0 / typ_e)
        )
    )
    if meth == "tdvp2" and dt_meV_inv is not None and (math.pi / max(1.0e-15, dt_use)) < 0.999 * w_max_abs:
        import warnings as _warnings

        _warnings.warn(
            f"dt_meV_inv={dt_use:.4g} has Nyquist frequency pi/dt={math.pi / dt_use:.2f} meV "
            f"below max(|omegas_meV|)={w_max_abs:.2f} meV; spectral aliasing will distort frequency integrals.",
            UserWarning,
            stacklevel=2,
        )
    n_steps = max(1, int(round(t_max_use / max(1.0e-15, dt_use))))

    # Check for ground-state degeneracy on small clusters (P <= 12) so MPS/CAMPS never silently
    # returns a seed-dependent single state from a degenerate ground manifold.
    gs_deg_probe = 1
    if p <= 12:
        import warnings as _warnings

        dim_p = 1 << p
        rng_p = np.random.default_rng(int(seed) + 997)
        gs_vs: List[np.ndarray] = []
        e0_p = 0.0
        for k_deg in range(2):
            v0 = rng_p.standard_normal(dim_p) + 1j * rng_p.standard_normal(dim_p)
            for u_prev in gs_vs:
                v0 -= np.vdot(u_prev, v0) * u_prev
            nv0 = float(np.linalg.norm(v0))
            if nv0 <= 1.0e-14:
                break
            m_k = min(60, dim_p - len(gs_vs))
            Vp = np.zeros((m_k, dim_p), dtype=np.complex128)
            Vp[0] = v0 / nv0
            alp = np.zeros(m_k)
            bep = np.zeros(m_k)
            ku_p = m_k
            for j in range(m_k):
                w = h_tab_meV.apply_to_statevector(Vp[j])
                for u_prev in gs_vs:
                    w -= np.vdot(u_prev, w) * u_prev
                if j > 0:
                    w -= bep[j - 1] * Vp[j - 1]
                aj = float(np.real(np.vdot(Vp[j], w)))
                alp[j] = aj
                w -= aj * Vp[j]
                if j > 0:
                    w -= (Vp[: j + 1].conj() @ w) @ Vp[: j + 1]
                bj = float(np.linalg.norm(w))
                if bj <= 1.0e-12 or j == m_k - 1:
                    ku_p = j + 1
                    break
                bep[j] = bj
                Vp[j + 1] = w / bj
            tm_p = np.diag(alp[:ku_p])
            if ku_p > 1:
                ib_p = np.arange(ku_p - 1)
                tm_p[ib_p, ib_p + 1] = bep[: ku_p - 1]
                tm_p[ib_p + 1, ib_p] = bep[: ku_p - 1]
            ew_p, ev_p = np.linalg.eigh(tm_p)
            ek = float(ew_p[0])
            if k_deg == 0:
                e0_p = ek
                vec0 = ev_p[:, 0] @ Vp[:ku_p]
                gs_vs.append(vec0 / float(np.linalg.norm(vec0)))
                if ku_p >= 2 and abs(float(ew_p[1]) - e0_p) <= 1.0e-6 * max(1.0, abs(e0_p)):
                    gs_deg_probe = 2
                    break
            else:
                if abs(ek - e0_p) <= 1.0e-6 * max(1.0, abs(e0_p)):
                    gs_deg_probe = 2
        if gs_deg_probe > 1:
            _warnings.warn(
                f"Degenerate ground state detected (gap <= 1e-6 meV for P={p}); "
                f"{meth} selects a single state in the degenerate manifold and S(q, w) may depend on seed.",
                UserWarning,
                stacklevel=2,
            )

    with scoped_solver_run(
        action="run_zero_t_mps_dynamical_structure_factor",
        family=sp.family,
        solver=f"zero_t_{meth}",
    ):
        if meth == "chebyshev_mps":
            if can_cpp:
                rc = _cpp.run_camps_chebyshev_moments_cpp(
                    np.ascontiguousarray(h_tab_meV.x_bits, dtype=np.uint8),
                    np.ascontiguousarray(h_tab_meV.z_bits, dtype=np.uint8),
                    np.ascontiguousarray(h_tab_meV.signs, dtype=np.uint8),
                    np.ascontiguousarray(h_tab_meV.weights, dtype=np.float64),
                    np.ascontiguousarray(plaq_tab_raw.x_bits, dtype=np.uint8),
                    np.ascontiguousarray(plaq_tab_raw.z_bits, dtype=np.uint8),
                    np.ascontiguousarray(plaq_tab_raw.signs, dtype=np.uint8),
                    np.ascontiguousarray(plaq_tab_raw.weights, dtype=np.float64),
                    np.ascontiguousarray(pauli_coeffs, dtype=np.float64),
                    np.ascontiguousarray(q_phases, dtype=np.complex128),
                    int(chi_gs),
                    int(chi_dyn),
                    int(n_cheb),
                    int(gs_sweeps),
                    int(gs_polish_sweeps),
                    int(gs_trials),
                    int(gs_mode_int),
                    int(n_fit_sweeps),
                    float(e_ceil_arg),
                    int(seed) & 0xFFFFFFFFFFFFFFFF,
                )
                backend_str = "cpp20_kamestm"
                e0 = float(rc["e0"])
                e_weyl = float(rc["e_weyl_upper"])
                a_scale = float(rc["a_scale"])
                b_shift = float(rc["b_shift"])
                gs_s = float(rc["gs_half_cut_entropy"])
                gs_mv = int(rc["gs_disentangle_moves"])
                gs_ng = int(rc["gs_num_clifford_gates"])
                max_s = float(rc["max_dyn_entropy"])
                max_tr = float(rc["max_trunc_weight"])
                max_dbl = float(rc["max_doubling_audit_error"])
                init_nsq = np.asarray(rc["init_fit_norm_sq"], dtype=np.float64)
                moments = np.asarray(rc["moments"], dtype=np.complex128).reshape(n_q, 3, 3, max(4, int(n_cheb)))
            else:
                backend_str = "python"
                rp = _run_py_chebyshev_or_tdvp(
                    "chebyshev_mps",
                    h_tab_meV,
                    plaq_tab_raw,
                    pauli_coeffs,
                    q_phases,
                    srcs,
                    chi_gs,
                    chi_dyn,
                    n_cheb,
                    dt_use,
                    n_steps,
                    gs_sweeps,
                    gs_polish_sweeps,
                    gsm,
                    e_ceil_arg,
                    seed,
                    gs_trials=gs_trials,
                )
                e0 = float(rp["e0"])
                e_weyl = float(rp["e_weyl_upper"])
                a_scale = float(rp["a_scale"])
                b_shift = float(rp["b_shift"])
                gs_s = float(rp["gs_half_cut_entropy"])
                gs_mv = int(rp["gs_disentangle_moves"])
                gs_ng = int(rp["gs_num_clifford_gates"])
                max_s = float(rp["max_dyn_entropy"])
                max_tr = float(rp["max_trunc_weight"])
                max_dbl = float(rp["max_doubling_audit_error"])
                init_nsq = np.asarray(rp["init_fit_norm_sq"], dtype=np.float64)
                moments = np.asarray(rp["moments"], dtype=np.complex128)

            eta_cheb = float(eta_broadening_meV) if eta_broadening_meV is not None else None
            sqw_raw = reconstruct_chebyshev_spectrum(
                moments, w_grid, a_scale_meV=a_scale, b_shift_meV=b_shift,
                use_jackson_kernel=True, project_psd=False, eta_broadening_meV=eta_cheb,
            )
            raw_min_diag = float(np.min(np.stack([np.real(sqw_raw[:, a, a]) for a in range(3)], axis=1)))
            sqw_ten = reconstruct_chebyshev_spectrum(
                moments, w_grid, a_scale_meV=a_scale, b_shift_meV=b_shift,
                use_jackson_kernel=True, project_psd=True, eta_broadening_meV=eta_cheb,
            )
            static_sq = moments[:, :, :, 0].copy()
            st_tot = np.real(static_sq[:, 0, 0] + static_sq[:, 1, 1] + static_sq[:, 2, 2])
            sqw_comp = np.stack([np.real(sqw_ten[:, a, a]) for a in range(3)], axis=1)
            sqw_tot = np.sum(sqw_comp, axis=1)
            int_w = np.sum(sqw_tot * dw[None, :], axis=1)
            if eta_cheb is not None and eta_cheb > 0.0:
                sqw_jack_ten = reconstruct_chebyshev_spectrum(
                    moments, w_grid, a_scale_meV=a_scale, b_shift_meV=b_shift,
                    use_jackson_kernel=True, project_psd=True, eta_broadening_meV=None,
                )
                jack_tot: np.ndarray | None = np.sum(
                    np.stack([np.real(sqw_jack_ten[:, a, a]) for a in range(3)], axis=1), axis=1
                )
            else:
                jack_tot = sqw_tot

            sqw_raw_comp = np.stack([np.real(sqw_raw[:, a, a]) for a in range(3)], axis=1)
            int_w_raw = np.sum(np.sum(sqw_raw_comp, axis=1) * dw[None, :], axis=1)
            nz_st = st_tot > 1.0e-10
            sr_err = (
                float(np.max(np.abs(int_w[nz_st] - st_tot[nz_st]) / st_tot[nz_st]))
                if np.any(nz_st)
                else 0.0
            )
            sr_err_raw = (
                float(np.max(np.abs(int_w_raw[nz_st] - st_tot[nz_st]) / st_tot[nz_st]))
                if np.any(nz_st)
                else 0.0
            )
            psd_weight_shift = (
                float(np.max(np.abs(int_w[nz_st] - int_w_raw[nz_st]) / st_tot[nz_st]))
                if np.any(nz_st)
                else 0.0
            )
            audit = {
                "weyl_upper_bound_meV": e_weyl,
                "chebyshev_a_scale_meV": a_scale,
                "chebyshev_b_shift_meV": b_shift,
                "n_chebyshev_moments": int(moments.shape[-1]),
                "chebyshev_doubling_audit_rel_error": max_dbl,
                "sum_rule_window_max_rel_error": sr_err,
                "raw_unclipped_sum_rule_window_max_rel_error": sr_err_raw,
                "psd_projection_weight_shift_max_rel": psd_weight_shift,
                "raw_unclipped_min_diagonal_value": raw_min_diag,
                "positivity_min_diagonal_value": float(np.min(sqw_comp)),
                "init_fit_norm_sq_total": np.sum(init_nsq, axis=1).tolist(),
            }
            return ZeroTMPSDynamicsResult(
                method_used="chebyshev_mps",
                gs_mode_used=gsm,
                backend_used=backend_str,
                observable=observable,
                num_sites=p,
                chi_gs=int(chi_gs),
                chi_dyn=int(chi_dyn),
                ground_energy_meV=e0,
                ground_energy_per_site_meV=e0 / float(p),
                gs_half_cut_entropy=gs_s,
                gs_disentangle_moves=gs_mv,
                gs_num_clifford_gates=gs_ng,
                omegas_meV=w_grid.copy(),
                q_vectors=qs.copy(),
                static_sq_tensor=static_sq,
                static_sq_total=st_tot,
                sqw_tensor=sqw_ten,
                sqw_components=sqw_comp,
                sqw_total=sqw_tot,
                integrated_spectral_weight=int_w,
                chebyshev_moments=moments,
                max_dyn_bond_entropy=max_s,
                max_svd_truncation_weight=max_tr,
                audit=audit,
                elapsed_s=time.perf_counter() - t0,
                _jackson_sqw_total=jack_tot,
            )

        # `method == "tdvp2"`
        if can_cpp:
            rc_t = _cpp.run_camps_tdvp2_spacetime_cpp(
                np.ascontiguousarray(h_tab_meV.x_bits, dtype=np.uint8),
                np.ascontiguousarray(h_tab_meV.z_bits, dtype=np.uint8),
                np.ascontiguousarray(h_tab_meV.signs, dtype=np.uint8),
                np.ascontiguousarray(h_tab_meV.weights, dtype=np.float64),
                np.ascontiguousarray(plaq_tab_raw.x_bits, dtype=np.uint8),
                np.ascontiguousarray(plaq_tab_raw.z_bits, dtype=np.uint8),
                np.ascontiguousarray(plaq_tab_raw.signs, dtype=np.uint8),
                np.ascontiguousarray(plaq_tab_raw.weights, dtype=np.float64),
                np.ascontiguousarray(pauli_coeffs, dtype=np.float64),
                [int(s) for s in srcs],
                int(chi_gs),
                int(chi_dyn),
                float(dt_use),
                int(n_steps),
                18,
                int(gs_sweeps),
                int(gs_polish_sweeps),
                int(gs_trials),
                int(gs_mode_int),
                int(seed) & 0xFFFFFFFFFFFFFFFF,
            )
            backend_str = "cpp20_kamestm"
            e0 = float(rc_t["e0"])
            gs_s = float(rc_t["gs_half_cut_entropy"])
            gs_mv = int(rc_t["gs_disentangle_moves"])
            gs_ng = int(rc_t["gs_num_clifford_gates"])
            max_s = float(rc_t["max_dyn_entropy"])
            max_tr = float(rc_t["max_trunc_weight"])
            corr_st = np.asarray(rc_t["correlator"], dtype=np.complex128).reshape(3, 3, len(srcs), n_steps + 1, p)
        else:
            backend_str = "python"
            rp_t = _run_py_chebyshev_or_tdvp(
                "tdvp2",
                h_tab_meV,
                plaq_tab_raw,
                pauli_coeffs,
                q_phases,
                srcs,
                chi_gs,
                chi_dyn,
                n_cheb,
                dt_use,
                n_steps,
                gs_sweeps,
                gs_polish_sweeps,
                gsm,
                e_ceil_arg,
                seed,
                gs_trials=gs_trials,
            )
            e0 = float(rp_t["e0"])
            gs_s = float(rp_t["gs_half_cut_entropy"])
            gs_mv = int(rp_t["gs_disentangle_moves"])
            gs_ng = int(rp_t["gs_num_clifford_gates"])
            max_s = float(rp_t["max_dyn_entropy"])
            max_tr = float(rp_t["max_trunc_weight"])
            corr_st = np.asarray(rp_t["correlator"], dtype=np.complex128)

        times = np.arange(n_steps + 1, dtype=np.float64) * float(dt_use)
        t_tot = max(1.0e-12, float(times[-1]))
        eta_val = float(eta_broadening_meV) if eta_broadening_meV is not None else (2.4 / t_tot)

        # Spatial Fourier transform:
        # `C_{ab}(q, t) = (1 / N_src) sum_{s} sum_j exp(-i q . (R_j - R_{r_s})) C_{a, b, s, t, j}`
        n_src = len(srcs)
        phases_by_src = [np.exp(-1j * (qs @ (pos - pos[r0][None, :]).T)) for r0 in srcs]  # list of `(N_q, P)`
        c_qt = np.zeros((n_q, 3, 3, n_steps + 1), dtype=np.complex128)
        for a in range(3):
            for b in range(3):
                acc_qt = np.zeros((n_q, n_steps + 1), dtype=np.complex128)
                for si in range(n_src):
                    acc_qt += phases_by_src[si] @ corr_st[a, b, si].T
                c_qt[:, a, b] = acc_qt / float(n_src)

        static_sq = c_qt[:, :, :, 0].copy()
        st_tot = np.real(static_sq[:, 0, 0] + static_sq[:, 1, 1] + static_sq[:, 2, 2])

        # Time-to-frequency Fourier integral with `W(0) == 1` so `int d_omega S_{ab}(q, omega) == C_{ab}(q, 0)`:
        # `S_{ab}(q, w) = (1 / (2*pi)) int_0^{t_max} dt W(t) [ exp(+i w t) C_{ab}(q, t) + exp(-i w t) conj(C_{ba}(q, t)) ]`
        dt_w = _trapezoid_time_weights(times)
        if str(tdvp_window).strip().lower() == "lorentzian":
            win_t = np.exp(-eta_val * times)
        else:
            win_t = np.exp(-0.5 * ((eta_val * times) ** 2))
        wt = dt_w * win_t  # (N_t,)
        exp_p = np.exp(+1j * np.outer(times, w_grid))  # (N_t, N_w)
        exp_m = np.conj(exp_p)

        c_ba_conj = np.conj(np.swapaxes(c_qt, 1, 2))  # `conj(C_{ba}(q, t))`
        sqw_ten = (1.0 / (2.0 * math.pi)) * (
            np.einsum("qabt,tw->qabw", c_qt * wt[None, None, None, :], exp_p)
            + np.einsum("qabt,tw->qabw", c_ba_conj * wt[None, None, None, :], exp_m)
        )
        sqw_comp = np.stack([np.real(sqw_ten[:, a, a]) for a in range(3)], axis=1)
        sqw_tot = np.sum(sqw_comp, axis=1)
        int_w = np.sum(sqw_tot * dw[None, :], axis=1)

        nz_st = st_tot > 1.0e-10
        sr_err = (
            float(np.max(np.abs(int_w[nz_st] - st_tot[nz_st]) / st_tot[nz_st]))
            if np.any(nz_st)
            else 0.0
        )
        audit = {
            "t_max_meV_inv": float(times[-1]),
            "dt_meV_inv": float(dt_use),
            "eta_broadening_meV": eta_val,
            "tdvp_window": str(tdvp_window),
            "source_sites": [site_numbers[s] for s in srcs],
            "site_numbers": list(site_numbers),  # column k of `spacetime_correlator` is the site `site_numbers[k]`
            "sum_rule_window_max_rel_error": sr_err,
            "positivity_min_diagonal_value": float(np.min(sqw_comp)),
        }
        return ZeroTMPSDynamicsResult(
            method_used="tdvp2",
            gs_mode_used=gsm,
            backend_used=backend_str,
            observable=observable,
            num_sites=p,
            chi_gs=int(chi_gs),
            chi_dyn=int(chi_dyn),
            ground_energy_meV=e0,
            ground_energy_per_site_meV=e0 / float(p),
            gs_half_cut_entropy=gs_s,
            gs_disentangle_moves=gs_mv,
            gs_num_clifford_gates=gs_ng,
            omegas_meV=w_grid.copy(),
            q_vectors=qs.copy(),
            static_sq_tensor=static_sq,
            static_sq_total=st_tot,
            sqw_tensor=sqw_ten,
            sqw_components=sqw_comp,
            sqw_total=sqw_tot,
            integrated_spectral_weight=int_w,
            times_meV_inv=times,
            spacetime_correlator=corr_st,
            max_dyn_bond_entropy=max_s,
            max_svd_truncation_weight=max_tr,
            audit=audit,
            elapsed_s=time.perf_counter() - t0,
        )


def _trapezoid_time_weights(times: np.ndarray) -> np.ndarray:
    n = int(times.size)
    if n < 2:
        return np.ones(n, dtype=np.float64)
    dt = np.diff(times)
    w = np.empty(n, dtype=np.float64)
    w[0] = 0.5 * dt[0]
    w[-1] = 0.5 * dt[-1]
    if n > 2:
        w[1:-1] = 0.5 * (dt[:-1] + dt[1:])
    return w


def compare_zero_t_dynamics_solvers(
    model: SpinModelSpec | CrystalSpinGraph | FrustratedSpin2DModel | JKGammaJ3Honeycomb | Mapping[str, Any],
    *,
    q_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    methods: Sequence[str] = ("exact_lanczos_ed", "chebyshev_mps", "tdvp2"),
    chi_gs: int = 20,
    chi_dyn: int = 28,
    n_cheb: int = 100,
    t_max_meV_inv: float | None = None,
    dt_meV_inv: float | None = None,
    eta_broadening_meV: float | None = None,
    seed: int = 42,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Cross-validates independent `T = 0` dynamical structure-factor solvers (`exact_lanczos_ed`,
    `chebyshev_mps`, `tdvp2`) on the same Spin-1/2 model, comparing ground-state energy `E_0`,
    static sum rules `S(q)`, and spectral peak / first-moment positions.
    """
    t0 = time.perf_counter()
    results: Dict[str, ZeroTMPSDynamicsResult] = {}
    for m_name in methods:
        results[str(m_name)] = run_zero_t_mps_dynamical_structure_factor(
            model,
            q_vectors=q_vectors,
            omegas_meV=omegas_meV,
            method=str(m_name),
            chi_gs=chi_gs,
            chi_dyn=chi_dyn,
            n_cheb=n_cheb,
            t_max_meV_inv=t_max_meV_inv,
            dt_meV_inv=dt_meV_inv,
            eta_broadening_meV=eta_broadening_meV,
            source_sites="all",
            seed=seed,
            use_cpp=use_cpp,
        )

    m_keys = list(results.keys())
    e0_vals = [results[k].ground_energy_per_site_meV for k in m_keys]
    max_de0 = float(max(e0_vals) - min(e0_vals)) if len(e0_vals) >= 2 else 0.0

    # Compare static sum rules `S_tot(q)` and first spectral moments `<omega>_q = int w S(q, w) dw / int S(q, w) dw`
    st_arr = np.stack([results[k].static_sq_total for k in m_keys], axis=0)
    max_dsq = float(np.max(np.max(st_arr, axis=0) - np.min(st_arr, axis=0))) if len(m_keys) >= 2 else 0.0

    first_moments: Dict[str, np.ndarray] = {}
    for k, r in results.items():
        w = r.omegas_meV
        dw = np.gradient(w)
        eta_r = float(r.audit.get("eta_broadening_meV", 0.25))
        pos_mask = w >= -2.5 * eta_r  # physical T = 0 absorption support `omega >= 0` (including broadening wing)
        sqw_m1 = r._jackson_sqw_total if r._jackson_sqw_total is not None else r.sqw_total
        num = np.sum((w[pos_mask][None, :] * np.maximum(0.0, sqw_m1[:, pos_mask])) * dw[pos_mask][None, :], axis=1)
        den = np.maximum(1.0e-12, np.sum(np.maximum(0.0, sqw_m1[:, pos_mask]) * dw[pos_mask][None, :], axis=1))
        first_moments[k] = num / den

    fm_stack = np.stack([first_moments[k] for k in m_keys], axis=0)
    active_q = np.mean(st_arr, axis=0) > 1.0e-4
    max_dfm = (
        float(np.max(np.max(fm_stack[:, active_q], axis=0) - np.min(fm_stack[:, active_q], axis=0)))
        if (len(m_keys) >= 2 and np.any(active_q))
        else 0.0
    )

    # Dimensionless energy-scale-relative tolerances so rescaled Hamiltonians (`J = 0.02` .. `60 meV`) work uniformly
    e0_abs = float(np.mean(np.abs(e0_vals))) if e0_vals else 0.0
    fm_abs = float(np.mean(np.abs(fm_stack[:, active_q]))) if (fm_stack.size > 0 and np.any(active_q)) else 0.0
    e_scale_cmp = max(1.0e-9, e0_abs, 0.5 * fm_abs)
    de0_tol = 5.0e-3 * e_scale_cmp
    dsq_tol = 3.0e-2 * max(1.0, float(np.max(st_arr))) if st_arr.size > 0 else 3.0e-2
    dfm_tol = 0.35 * e_scale_cmp

    return {
        "methods": m_keys,
        "results": results,
        "max_ground_energy_per_site_diff_meV": max_de0,
        "max_static_sq_diff": max_dsq,
        "first_spectral_moments_meV": {k: v.tolist() for k, v in first_moments.items()},
        "max_first_moment_diff_meV": max_dfm,
        "all_consistent": bool(max_de0 <= de0_tol and max_dsq <= dsq_tol and max_dfm <= dfm_tol),
        "elapsed_s": time.perf_counter() - t0,
    }
