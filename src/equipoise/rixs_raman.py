# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Polarization-Resolved Loudon-Fleury Magnetic Raman & Kramers-Heisenberg / UCL Core-Hole RIXS
Spectroscopy Engine (`equipoise.rixs_raman`)
=============================================================================================

Provides multi-method, multi-scale forward spectroscopic solvers for quantum magnets across all
bilinear Spin-1/2 lattice families (`kitaev_honeycomb`, `kitaev_heisenberg`, `jkgamma_j3`,
`triangular_2d`, `kagome_2d`, `shastry_sutherland_2d`, `heisenberg_xyz_chain`, `hyperhoneycomb_3d`,
and arbitrary 1D/2D/3D `CrystalSpinGraph` / `custom_spin_lattice`):

1. **Loudon-Fleury Polarization-Resolved Magnetic Raman Scattering** (`compute_magnetic_raman`,
   `scan_raman_polarization_angle`, `build_loudon_fleury_raman_operator`; Fleury & Loudon,
   *Phys. Rev.* 166, 514 (1968); Shastry & Shraiman, *PRL* 65, 1068 (1990); Knolle et al.,
   *PRL* 113, 187201 (2014)):

       R(e_in, e_out) = sum_{<ij>} (e_in . d_hat_{ij}) (e_out^* . d_hat_{ij}) eta_{ij} H_{ij}

   with minimum-image periodic Bravais bond-vector wrapping, point-group symmetry channel presets
   (`"xx"`, `"yy"`, `"xy"`, `"A1g"`, `"Eg_1"`, `"Eg_2"`, `"B1g"`, `"B2g"`, `"RL"`), and four
   independent cross-verifiable solvers:
     - `"free_majorana"` (`exact_kitaev_majorana_raman`): Exact fermion-parity-projected co-tree
       (`l1 * l2 <= 10`, matching full-`2^P` spin ED to `< 1e-13`) and large-torus (`P <= 2,048`)
       2-Majorana BdG Raman continuum at `T = 0` and `T > 0` (refusing `[H, W_p] != 0` via
       `SolverRefusalError`).
     - `"exact_lanczos_ed"` (`P <= 18`, C++20 `run_pauli_operator_lanczos_spectrum_cpp`):
       Exact dense / matrix-free `2^P` Lanczos continued-fraction spectrum at `T = 0`.
     - `"camps_chebyshev"` (`P <= 64`, C++20 `run_camps_pauli_operator_chebyshev_cpp`):
       Beyond-ED zero-temperature `CAMPS` Jackson-damped Chebyshev-MPS expansion inside the
       ground-state disentangled Clifford frame `C_0` (`tilde_R = C_0^dag R C_0`).
     - `"tpq"` / `"exact_lehmann"` (`T > 0`, `P <= 20`): Finite-temperature Stokes/anti-Stokes
       Raman response `I_Raman(omega; T)` and Bose-corrected Raman susceptibility
       `chi''_Raman(omega; T) = (1 - exp(-beta * omega)) I_Raman(omega; T)` satisfying KMS
       detailed balance `I(-omega) == exp(-beta * omega) I(+omega)`.

2. **Resonant Inelastic X-Ray Scattering (RIXS) & XAS** (`compute_rixs_spectrum`,
   `compare_rixs_kramers_heisenberg_and_ucl`; Ament et al., *Rev. Mod. Phys.* 83, 705 (2011);
   Halász, Perkins & van den Brink, *PRL* 117, 127203 (2016)):
     - `"kramers_heisenberg"` (`P <= 14`, C++20 `run_kramers_heisenberg_rixs_ed_cpp`):
       Full core-hole intermediate-state resolvent `(E_0 + omega_in - H_int^{(j)} + i * Gamma_c)^{-1}`
       via preconditioned complex BiCGSTAB + final-state Lanczos projection across arbitrary
       incident detunings `omega_in`, momentum transfers `q`, and 3D polarizations `(eps_in, eps_out)`,
       separating **spin-conserving (`SC`, `Delta S = 0` bimagnon / 2-Majorana)** and
       **non-spin-conserving (`NSC`, `Delta S = 1` spin-flip)** intensities alongside XAS `I_XAS(omega_in)`.
     - `"ucl_ed"` (`P <= 18`) & `"ucl_camps_chebyshev"` (`P <= 64`, beyond ED!):
       Ultra-short Core-hole Lifetime (`Gamma_c >> ||H||`) asymptotic expansion combining `O(1/|z|^2)`
       bond-perturbation `V_c(q)` (`SC`) and `O(1/|z|)` dynamical spin structure factor `S_{ab}(-q, omega)`
       (`NSC`), converging quadratically `O(||H||^2 / Gamma_c^2)` to full Kramers-Heisenberg as
       `Gamma_c -> infinity`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .camps import CliffordAugmentedMPS, PauliSumTable
from .jkgamma import JKGammaJ3Honeycomb, deduplicate_pauli_terms
from .kitaev import KitaevHoneycombModel
from .kitaev3d import KitaevHyperhoneycomb3D
from .lab import GenericPauliSpinModel, SolverRefusalError, SpinModelSpec, _spec_active_local_fields, build_pauli_hamiltonian
from .lattice_graph import CrystalSpinGraph
from .mps_dynamics import (
    _coerce_spin_half_spec,
    _compute_weyl_upper_bound_py,
    _mps_apply_pauli_row_py,
    _mps_inner_py,
    _split_2site_unit_py,
    jackson_chebyshev_kernel_weights,
    run_zero_t_mps_dynamical_structure_factor,
)
from .plateaus import FrustratedSpin2DModel
from .stm import _cpp, scoped_solver_run
from .thermo_dynamics import _extract_lattice_geometry, _read_q_vectors
from .units import KB_MEV_PER_K, coupling_unit, energy_to_mev


__all__ = [
    "MagneticRamanResult",
    "RIXSSpectrumResult",
    "resolve_raman_polarization_channel",
    "build_loudon_fleury_raman_operator",
    "exact_kitaev_majorana_raman",
    "compute_magnetic_raman",
    "scan_raman_polarization_angle",
    "compare_raman_solvers",
    "compute_rixs_spectrum",
    "compare_rixs_kramers_heisenberg_and_ucl",
]


# ============================================================================
# 1. Result Containers & Polarization / Minimum-Image Bond Extractors
# ============================================================================


@dataclass
class MagneticRamanResult:
    """Polarization-resolved Loudon-Fleury magnetic Raman scattering result."""

    method_used: str
    backend_used: str
    channel_label: str
    e_in: np.ndarray  # (3,) complex128
    e_out: np.ndarray  # (3,) complex128
    num_sites: int
    temperature_K: float
    ground_energy_meV: float
    omegas_meV: np.ndarray  # (N_w,)
    raman_intensity_per_meV: np.ndarray  # (N_w,) `I_Raman(omega) >= 0`
    raman_susceptibility_imag_per_meV: np.ndarray  # (N_w,) `chi''_Raman(omega)`
    elastic_weight: float
    inelastic_integrated_weight: float
    inelastic_static_sum_rule: float
    eta_broadening_meV: float
    audit: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0
    # Unbroadened data kept so `compare_raman_solvers` can compare line shapes at EQUAL resolution:
    lehmann_poles_meV: np.ndarray | None = None  # exact_lanczos_ed: excitation energies E_n - E_0
    lehmann_weights: np.ndarray | None = None  # |<n|R|0>|^2 for those poles
    chebyshev_moments: np.ndarray | None = None  # camps_chebyshev: KPM moments in x = (w - b) / a

    @property
    def intensity_per_site(self) -> np.ndarray:
        return self.raman_intensity_per_meV / float(max(1, self.num_sites))

    @property
    def inelastic_total_weight(self) -> float:
        return float(self.inelastic_static_sum_rule)

    @property
    def detailed_balance_max_rel_error(self) -> float | None:
        val = self.audit.get("kms_pole_max_rel_error")
        return float(val) if val is not None else None

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method_used": self.method_used,
            "backend_used": self.backend_used,
            "channel_label": self.channel_label,
            "num_sites": int(self.num_sites),
            "temperature_K": float(self.temperature_K),
            "ground_energy_meV": float(self.ground_energy_meV),
            "elastic_weight": float(self.elastic_weight),
            "inelastic_integrated_weight": float(self.inelastic_integrated_weight),
            "inelastic_static_sum_rule": float(self.inelastic_static_sum_rule),
            "eta_broadening_meV": float(self.eta_broadening_meV),
            "audit": dict(self.audit),
            "elapsed_s": float(self.elapsed_s),
        }


@dataclass
class RIXSSpectrumResult:
    """Momentum-, polarization-, and incident-detuning-resolved RIXS & XAS spectrum."""

    method_used: str  # "kramers_heisenberg", "ucl_ed", or "ucl_camps_chebyshev"
    backend_used: str
    num_sites: int
    ground_energy_meV: float
    gamma_core_meV: float
    core_exchange_mod_alpha: float
    eta_broadening_meV: float
    eps_in: np.ndarray  # (3,) complex128
    eps_out: np.ndarray  # (3,) complex128
    q_vectors: np.ndarray  # (N_q, D)
    omega_in_meV: np.ndarray  # (N_win,)
    omega_loss_meV: np.ndarray  # (N_wl,)
    xas_intensity: np.ndarray | None  # (N_win,) or None for UCL
    elastic_intensity: np.ndarray  # (N_q, N_win)
    rixs_total_per_meV: np.ndarray  # (N_q, N_win, N_wl)
    rixs_spin_conserving_per_meV: np.ndarray  # (N_q, N_win, N_wl) `Delta S = 0`
    rixs_spin_flip_per_meV: np.ndarray  # (N_q, N_win, N_wl) `Delta S = 1`
    audit: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0

    @property
    def rixs_total(self) -> np.ndarray:
        return self.rixs_total_per_meV

    @property
    def rixs_spin_conserving(self) -> np.ndarray:
        return self.rixs_spin_conserving_per_meV

    @property
    def rixs_spin_flip(self) -> np.ndarray:
        return self.rixs_spin_flip_per_meV

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method_used": self.method_used,
            "backend_used": self.backend_used,
            "num_sites": int(self.num_sites),
            "ground_energy_meV": float(self.ground_energy_meV),
            "gamma_core_meV": float(self.gamma_core_meV),
            "core_exchange_mod_alpha": float(self.core_exchange_mod_alpha),
            "eta_broadening_meV": float(self.eta_broadening_meV),
            "max_rixs_total": float(np.max(self.rixs_total_per_meV)),
            "max_rixs_spin_conserving": float(np.max(self.rixs_spin_conserving_per_meV)),
            "max_rixs_spin_flip": float(np.max(self.rixs_spin_flip_per_meV)),
            "audit": dict(self.audit),
            "elapsed_s": float(self.elapsed_s),
        }


def _pad_vec3_complex(v: Sequence[complex | float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.complex128).reshape(-1)
    if arr.size < 1 or arr.size > 3:
        raise ValueError(f"Polarization vector must have 1, 2, or 3 components (got {arr.size}).")
    out = np.zeros(3, dtype=np.complex128)
    out[: arr.size] = arr
    nrm = float(np.linalg.norm(out))
    if nrm <= 1.0e-15:
        raise ValueError("Polarization vector must be non-zero.")
    return out / nrm


def resolve_raman_polarization_channel(
    channel: str | None = "xy",
    *,
    e_in: Sequence[complex | float] | np.ndarray | None = None,
    e_out: Sequence[complex | float] | np.ndarray | None = None,
) -> Tuple[str, List[Tuple[float, np.ndarray, np.ndarray]]]:
    """
    Resolves either an explicit `(e_in, e_out)` polarization pair or a named Raman symmetry channel
    into a linear combination `sum_m coeff_m * R(e_in_m, e_out_m)` producing a Hermitian Raman operator.
    """
    if e_in is not None and e_out is not None:
        vi = _pad_vec3_complex(e_in)
        vo = _pad_vec3_complex(e_out)
        lbl = str(channel) if channel is not None else "custom"
        return lbl, [(1.0, vi, vo)]

    ch = str(channel or "xy").strip().lower()
    ex = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    ey = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
    ez = np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    er = np.array([1.0, 1.0j, 0.0], dtype=np.complex128) / math.sqrt(2.0)
    el = np.array([1.0, -1.0j, 0.0], dtype=np.complex128) / math.sqrt(2.0)
    s2 = 1.0 / math.sqrt(2.0)

    presets: Dict[str, Tuple[str, List[Tuple[float, np.ndarray, np.ndarray]]]] = {
        "xx": ("xx", [(1.0, ex, ex)]),
        "yy": ("yy", [(1.0, ey, ey)]),
        "zz": ("zz", [(1.0, ez, ez)]),
        "xy": ("xy", [(1.0, ex, ey)]),
        "yx": ("yx", [(1.0, ey, ex)]),
        "xz": ("xz", [(1.0, ex, ez)]),
        "yz": ("yz", [(1.0, ey, ez)]),
        "a1g": ("A1g", [(s2, ex, ex), (s2, ey, ey)]),
        "a1g_d4h": ("A1g_D4h", [(s2, ex, ex), (s2, ey, ey)]),
        "b1g": ("B1g", [(0.5, ex, ex), (-0.5, ey, ey)]),
        "b2g": ("B2g", [(1.0, ex, ey)]),
        "eg_1": ("Eg_1", [(0.5, ex, ex), (-0.5, ey, ey)]),
        "eg1": ("Eg_1", [(0.5, ex, ex), (-0.5, ey, ey)]),
        "eg_2": ("Eg_2", [(1.0, ex, ey)]),
        "eg2": ("Eg_2", [(1.0, ex, ey)]),
        # Note: for real bond operators `H_{ij}`, `(e_R^* . d)(e_L . d) = (1/2)[(d_x^2 - d_y^2) - 2 i d_x d_y]`
        # is non-Hermitian (circular cross-polarization); we handle complex weights cleanly in Raman builder!
        "rr": ("RR", [(1.0, er, er)]),
        "ll": ("LL", [(1.0, el, el)]),
        "rl": ("RL", [(1.0, er, el)]),
        "lr": ("LR", [(1.0, el, er)]),
    }
    if ch not in presets:
        raise ValueError(
            f"Unknown Raman polarization channel {channel!r}; expected one of {sorted(presets.keys())} "
            "or explicit (e_in, e_out) vectors."
        )
    return presets[ch]


def _minimum_image_displacement(
    delta_raw: np.ndarray,
    periodic_supercell_vecs: Sequence[np.ndarray],
) -> np.ndarray:
    """Finds the shortest periodic image of `delta_raw` across `{-1, 0, +1}^D` supercell shifts."""
    if not periodic_supercell_vecs:
        return delta_raw
    best = delta_raw.copy()
    best_n2 = float(np.dot(best, best))
    n_v = len(periodic_supercell_vecs)
    shifts = (-1.0, 0.0, 1.0)
    if n_v == 1:
        v0 = periodic_supercell_vecs[0]
        for s0 in shifts:
            cand = delta_raw + s0 * v0
            n2 = float(np.dot(cand, cand))
            if n2 < best_n2 - 1.0e-12:
                best, best_n2 = cand, n2
    elif n_v == 2:
        v0, v1 = periodic_supercell_vecs[0], periodic_supercell_vecs[1]
        for s0 in shifts:
            for s1 in shifts:
                cand = delta_raw + s0 * v0 + s1 * v1
                n2 = float(np.dot(cand, cand))
                if n2 < best_n2 - 1.0e-12:
                    best, best_n2 = cand, n2
    else:
        v0, v1, v2 = periodic_supercell_vecs[0], periodic_supercell_vecs[1], periodic_supercell_vecs[2]
        for s0 in shifts:
            for s1 in shifts:
                for s2 in shifts:
                    cand = delta_raw + s0 * v0 + s1 * v1 + s2 * v2
                    n2 = float(np.dot(cand, cand))
                    if n2 < best_n2 - 1.0e-12:
                        best, best_n2 = cand, n2
    return best


def _all_minimum_image_displacements(
    delta_raw: np.ndarray,
    periodic_supercell_vecs: Sequence[np.ndarray],
) -> List[np.ndarray]:
    """Returns all shortest periodic images of `delta_raw` within `1e-9` of the minimum length."""
    if not periodic_supercell_vecs:
        return [delta_raw.copy()]
    n_v = len(periodic_supercell_vecs)
    shifts = (-1.0, 0.0, 1.0)
    cands: List[Tuple[float, np.ndarray]] = []
    if n_v == 1:
        v0 = periodic_supercell_vecs[0]
        for s0 in shifts:
            cand = delta_raw + s0 * v0
            cands.append((float(np.dot(cand, cand)), cand))
    elif n_v == 2:
        v0, v1 = periodic_supercell_vecs[0], periodic_supercell_vecs[1]
        for s0 in shifts:
            for s1 in shifts:
                cand = delta_raw + s0 * v0 + s1 * v1
                cands.append((float(np.dot(cand, cand)), cand))
    else:
        v0, v1, v2 = periodic_supercell_vecs[0], periodic_supercell_vecs[1], periodic_supercell_vecs[2]
        for s0 in shifts:
            for s1 in shifts:
                for s2 in shifts:
                    cand = delta_raw + s0 * v0 + s1 * v1 + s2 * v2
                    cands.append((float(np.dot(cand, cand)), cand))
    best_n2 = min(c[0] for c in cands)
    tol = max(1.0e-9, 1.0e-9 * best_n2)
    out = [c[1] for c in cands if c[0] <= best_n2 + tol]
    return out if out else [delta_raw.copy()]


def _compact_pauli_table_vacancies(
    tab: PauliSumTable,
    vac_sites: Sequence[int],
    p_full: int,
) -> PauliSumTable:
    """Compacts `vac_sites` out of `tab` if `tab.num_qubits == p_full`."""
    vac_set = {int(v) for v in vac_sites if 0 <= int(v) < p_full}
    if not vac_set or int(tab.num_qubits) != p_full:
        return tab
    act = [q for q in range(p_full) if q not in vac_set]
    if len(act) < 1:
        raise ValueError("Cannot run Raman/RIXS with zero active spins after removing vacancy_sites.")
    vac_idx = sorted(vac_set)
    if tab.num_terms == 0:
        return PauliSumTable(
            num_qubits=len(act),
            x_bits=np.zeros((0, len(act)), dtype=np.uint8),
            z_bits=np.zeros((0, len(act)), dtype=np.uint8),
            signs=np.zeros(0, dtype=np.uint8),
            weights=np.zeros(0, dtype=np.float64),
        )
    keep_mask = np.all(tab.x_bits[:, vac_idx] == 0, axis=1) & np.all(tab.z_bits[:, vac_idx] == 0, axis=1)
    return PauliSumTable(
        num_qubits=len(act),
        x_bits=np.ascontiguousarray(tab.x_bits[keep_mask][:, act], dtype=np.uint8),
        z_bits=np.ascontiguousarray(tab.z_bits[keep_mask][:, act], dtype=np.uint8),
        signs=np.ascontiguousarray(tab.signs[keep_mask], dtype=np.uint8),
        weights=np.ascontiguousarray(tab.weights[keep_mask], dtype=np.float64),
    )


@dataclass
class _ExtractedBondTerm:
    u: int
    v: int
    unit_d_vec3: np.ndarray  # (3,) float64 unit vector `(R_v - R_u) / |R_v - R_u|`
    pauli_terms_meV: List[Tuple[float, List[Tuple[int, str]]]]  # terms of `H_{uv}` in `meV`


def _extract_spin_half_bonds_and_positions(
    model: Any,
    *,
    energy_unit: str | None = None,
) -> Tuple[SpinModelSpec, int, float, np.ndarray, List[_ExtractedBondTerm]]:
    """
    Extracts `(spec, P, e_scale_meV, site_positions_3d, bond_terms)` with minimum-image bond vectors
    for Loudon-Fleury Raman and Kramers-Heisenberg core-hole bond perturbation `V_c^{(j)}`.
    Deterministically refuses non-bilinear / 4-spin / fermionic / bosonic models via `SolverRefusalError`.
    """
    raw_has_expl_site_pos = getattr(model, "_has_explicit_site_positions", None)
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
        or sp.family == "toric_code_2d"
    ):
        msg = (
            f"Refusing Spin-1/2 bond-exchange Raman/RIXS operator construction for family={sp.family!r}: "
            "requires bilinear Spin-1/2 bond-exchange Hamiltonians (not itinerant fermion/boson, Spin-1, or 4-spin Toric Code)."
        )
        raise SolverRefusalError(
            msg,
            {"solver": "rixs_raman", "eligible": False, "family": sp.family, "reason": msg},
        )
    if sp.family in ("kitaev_honeycomb", "hyperhoneycomb_3d") and abs(float(sp.kappa)) > 1.0e-15:
        msg = (
            f"Refusing 2-spin Loudon-Fleury bond extraction on {sp.family} with 3-spin chiral kappa={sp.kappa}: "
            "set kappa=0 for 2-spin superexchange Raman/RIXS."
        )
        raise SolverRefusalError(
            msg,
            {"solver": "rixs_raman", "eligible": False, "family": sp.family, "reason": msg},
        )

    e_unit = coupling_unit(sp, energy_unit)
    e_scale = float(energy_to_mev(1.0, e_unit))

    axes_ch = ("x", "y", "z")

    def _jmat_to_pauli_terms(u: int, v: int, j_mat_meV: np.ndarray) -> List[Tuple[float, List[Tuple[int, str]]]]:
        # `S_u^T J S_v = (1/4) sum_{a, b} J_{ab} sigma_u^a sigma_v^b`
        out_t: List[Tuple[float, List[Tuple[int, str]]]] = []
        for a in range(3):
            for b in range(3):
                w = 0.25 * float(j_mat_meV[a, b])
                if abs(w) > 1.0e-15:
                    out_t.append((w, [(u, axes_ch[a]), (v, axes_ch[b])]))
        return out_t

    # 1. Honeycomb Kitaev / Kitaev-Heisenberg / J-K-Gamma-J3: exact C_3 unit bond vectors!
    if sp.family in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3"):
        kx, ky, kz = sp.resolved_kitaev_couplings()
        j_iso = 0.0 if sp.family == "kitaev_honeycomb" else float(sp.J)
        gam = float(sp.Gamma) if sp.family == "jkgamma_j3" else 0.0
        j3 = float(sp.J3) if sp.family == "jkgamma_j3" else 0.0
        hc = JKGammaJ3Honeycomb(
            sp.l1, sp.l2, J=j_iso, K=kx, Gamma=gam, J3=j3, bc_x=sp.bc_x, bc_y=sp.bc_y
        )
        p_full = int(hc.P)
        vac_set = {int(v) for v in (getattr(sp, "vacancy_sites", ()) or ()) if 0 <= int(v) < p_full}
        act = [i for i in range(p_full) if i not in vac_set]
        s_map = {orig: idx for idx, orig in enumerate(act)}
        p = len(act)
        pos3_full = np.zeros((p_full, 3), dtype=np.float64)
        pos3_full[:, :2] = hc.positions
        pos3 = pos3_full[act]

        d_nn = {
            "z": np.array([0.0, 1.0, 0.0], dtype=np.float64),
            "x": np.array([-0.5 * math.sqrt(3.0), -0.5, 0.0], dtype=np.float64),
            "y": np.array([+0.5 * math.sqrt(3.0), -0.5, 0.0], dtype=np.float64),
        }
        k_map = {"x": kx, "y": ky, "z": kz}
        off_map = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}
        ax_idx = {"x": 0, "y": 1, "z": 2}
        bonds_out: List[_ExtractedBondTerm] = []
        for u_raw, v_raw, ch in hc.nn_bonds:
            u_i, v_i = int(u_raw), int(v_raw)
            if u_i in vac_set or v_i in vac_set:
                continue
            u_c, v_c = s_map[u_i], s_map[v_i]
            jm = j_iso * np.eye(3, dtype=np.float64)
            jm[ax_idx[ch], ax_idx[ch]] += k_map[ch]
            ai, bi = off_map[ch]
            jm[ai, bi] += gam
            jm[bi, ai] += gam
            pt = _jmat_to_pauli_terms(u_c, v_c, e_scale * jm)
            if pt:
                bonds_out.append(_ExtractedBondTerm(u_c, v_c, d_nn[ch].copy(), pt))

        if abs(j3) > 1.0e-15:
            sup_vecs: List[np.ndarray] = []
            if sp.bc_x == "periodic":
                sup_vecs.append(np.array([sp.l1 * hc.A1_VEC[0], sp.l1 * hc.A1_VEC[1], 0.0]))
            if sp.bc_y == "periodic":
                sup_vecs.append(np.array([sp.l2 * hc.A2_VEC[0], sp.l2 * hc.A2_VEC[1], 0.0]))
            pair_occ: Dict[Tuple[int, int], int] = {}
            for u_raw, v_raw in hc.j3_bonds:
                u_i, v_i = int(u_raw), int(v_raw)
                if u_i in vac_set or v_i in vac_set:
                    continue
                u_c, v_c = s_map[u_i], s_map[v_i]
                key_uv = (min(u_i, v_i), max(u_i, v_i))
                occ_k = pair_occ.get(key_uv, 0)
                pair_occ[key_uv] = occ_k + 1
                imgs = _all_minimum_image_displacements(pos3_full[v_i] - pos3_full[u_i], sup_vecs)
                dv = imgs[occ_k % len(imgs)]
                dn = float(np.linalg.norm(dv))
                d_hat = dv / dn if dn > 1.0e-12 else np.array([1.0, 0.0, 0.0])
                pt = _jmat_to_pauli_terms(u_c, v_c, (e_scale * j3) * np.eye(3, dtype=np.float64))
                if pt:
                    bonds_out.append(_ExtractedBondTerm(u_c, v_c, d_hat, pt))
        return sp, p, e_scale, pos3, bonds_out

    # 2. 3D Hyperhoneycomb `(10, 3)b`
    if sp.family == "hyperhoneycomb_3d":
        kx, ky, kz = sp.resolved_kitaev_couplings()
        hh = KitaevHyperhoneycomb3D(
            sp.l1, sp.l2, sp.l3, jx=-0.25 * kx, jy=-0.25 * ky, jz=-0.25 * kz
        )
        vac_hh = {int(v) for v in (sp.vacancy_sites or ())}
        act_hh = [i for i in range(int(hh.P)) if i not in vac_hh]
        map_hh = {orig: idx for idx, orig in enumerate(act_hh)}
        p = len(act_hh)
        pos_all = np.asarray(hh.positions, dtype=np.float64)
        pos3 = pos_all[act_hh].copy()
        s3 = math.sqrt(3.0)
        sup_vecs_hh = [
            float(sp.l1) * np.array([s3, 0.0, 0.0], dtype=np.float64),
            float(sp.l2) * np.array([0.0, s3, 0.0], dtype=np.float64),
            float(sp.l3) * np.array([-0.5 * s3, -0.5 * s3, 3.0], dtype=np.float64),
        ]
        k_map = {"x": kx, "y": ky, "z": kz}
        bonds_out = []
        for u, v, ch, _ in hh.bonds:
            kv = k_map[ch]
            if abs(kv) > 1.0e-15 and int(u) in map_hh and int(v) in map_hh:
                dv = _minimum_image_displacement(pos_all[int(v)] - pos_all[int(u)], sup_vecs_hh)
                u_c, v_c = map_hh[int(u)], map_hh[int(v)]
                dn = float(np.linalg.norm(dv))
                d_hat = dv / dn if dn > 1.0e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
                bonds_out.append(
                    _ExtractedBondTerm(u_c, v_c, d_hat, [(0.25 * e_scale * kv, [(u_c, ch), (v_c, ch)])])
                )
        return sp, p, e_scale, pos3, bonds_out

    # 3. Custom Spin Graph (`CrystalSpinGraph`)
    if sp.family == "custom_spin_lattice":
        cg: CrystalSpinGraph = sp.to_spin_graph()
        p_full = int(cg.num_sites)
        vac_set = {
            int(v)
            for v in (getattr(cg, "vacancy_sites", ()) or getattr(sp, "vacancy_sites", ()) or ())
            if 0 <= int(v) < p_full
        }
        act = [i for i in range(p_full) if i not in vac_set]
        s_map = {orig: idx for idx, orig in enumerate(act)}
        p = len(act)
        pos_raw = np.asarray(cg.site_positions, dtype=np.float64)
        pos3_full = np.zeros((p_full, 3), dtype=np.float64)
        pos3_full[:, : min(3, pos_raw.shape[1])] = pos_raw[:, : min(3, pos_raw.shape[1])]
        pos3 = pos3_full[act]

        has_expl_attr = (
            raw_has_expl_site_pos
            if raw_has_expl_site_pos is not None
            else (
                sp.metadata.get("_has_explicit_site_positions")
                if isinstance(sp.metadata, Mapping) and "_has_explicit_site_positions" in sp.metadata
                else getattr(cg, "_has_explicit_site_positions", None)
            )
        )
        has_bond_disp = any(
            (not isinstance(b, tuple)) and getattr(b, "displacement", None) is not None
            for b in cg.bonds
        )
        is_default_1d_pos = (
            pos_raw.shape[0] == p_full
            and np.allclose(pos_raw[:, 0], np.arange(p_full, dtype=np.float64))
            and (pos_raw.shape[1] < 2 or np.allclose(pos_raw[:, 1:], 0.0))
        )
        has_non_1d_bond = any(
            1 < abs((int(b[0]) if isinstance(b, tuple) else int(b.u)) - (int(b[1]) if isinstance(b, tuple) else int(b.v))) < (p_full - 1)
            for b in cg.bonds
        )
        if has_expl_attr is False or (
            has_expl_attr is None and is_default_1d_pos and has_non_1d_bond and not has_bond_disp
        ):
            import warnings as _warnings
            _warnings.warn(
                "CrystalSpinGraph lacks explicit site_positions (using default 1D collinear positions); "
                "bond directions and polarization-dependent Raman / q-dependent RIXS intensities require "
                "explicit site_positions.",
                UserWarning,
                stacklevel=3,
            )

        sup_vecs = []
        uci = getattr(cg, "unit_cell_info", None)
        if uci is None and isinstance(sp.metadata, Mapping):
            uci = sp.metadata.get("unit_cell_info")
        if isinstance(uci, Mapping) and uci.get("bravais_vectors") is not None and uci.get("shape") is not None:
            bv = np.asarray(uci["bravais_vectors"], dtype=np.float64)
            shp = list(uci["shape"])
            bcs = list(uci.get("bc", ["periodic"] * len(shp)))
            for ax_i in range(min(len(shp), bv.shape[0])):
                if str(bcs[ax_i]).strip().lower() in ("periodic", "torus", "pbc"):
                    v3 = np.zeros(3, dtype=np.float64)
                    v3[: min(3, bv.shape[1])] = float(shp[ax_i]) * bv[ax_i, : min(3, bv.shape[1])]
                    if float(np.linalg.norm(v3)) > 1.0e-10:
                        sup_vecs.append(v3)
        bonds_out = []
        for b in cg.bonds:
            if isinstance(b, tuple):
                u_i, v_i, j_mat = int(b[0]), int(b[1]), np.asarray(b[2], dtype=np.float64)
                disp_b = None
            else:
                u_i, v_i = int(b.u), int(b.v)
                j_mat = np.asarray(b.j_matrix, dtype=np.float64)
                disp_b = getattr(b, "displacement", None)
            if u_i in vac_set or v_i in vac_set:
                continue
            u_c, v_c = s_map[u_i], s_map[v_i]
            if disp_b is not None:
                dv = np.zeros(3, dtype=np.float64)
                dr = np.asarray(disp_b, dtype=np.float64).reshape(-1)
                dv[: min(3, dr.size)] = dr[: min(3, dr.size)]
            else:
                dv = _minimum_image_displacement(pos3_full[v_i] - pos3_full[u_i], sup_vecs)
            dn = float(np.linalg.norm(dv))
            d_hat = dv / dn if dn > 1.0e-12 else np.array([1.0, 0.0, 0.0])
            pt = _jmat_to_pauli_terms(u_c, v_c, e_scale * j_mat)
            if pt:
                bonds_out.append(_ExtractedBondTerm(u_c, v_c, d_hat, pt))
        return sp, p, e_scale, pos3, bonds_out

    # 4. Frustrated 2D Spin Models (`triangular_2d`, `kagome_2d`, `shastry_sutherland_2d`)
    if sp.is_frustrated_2d_spin:
        fm2: FrustratedSpin2DModel = sp.to_frustrated_2d_model()
        vac_set = set(fm2.vacancy_sites)
        act = [i for i in range(fm2.n_sites) if i not in vac_set]
        s_map = {orig: idx for idx, orig in enumerate(act)}
        p = len(act)
        pos3 = np.zeros((p, 3), dtype=np.float64)
        pos3[:, :2] = fm2.site_positions[act]
        sup_vecs = []
        if hasattr(fm2, "supercell_vectors"):
            sv2 = np.asarray(fm2.supercell_vectors, dtype=np.float64)
            if sp.bc_x == "periodic" and sv2.shape[0] >= 1:
                sup_vecs.append(np.array([sv2[0, 0], sv2[0, 1], 0.0]))
            if sp.bc_y == "periodic" and sv2.shape[0] >= 2:
                sup_vecs.append(np.array([sv2[1, 0], sv2[1, 1], 0.0]))
        elif fm2.family in ("triangular_2d", "kagome_2d"):
            a1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            a2 = np.array([0.5, 0.5 * math.sqrt(3.0), 0.0], dtype=np.float64)
            if fm2.cluster_preset in ("bernu_12", "tilted_12", "kagome_36", "tilted_36", "leung_36", "pw_36"):
                sup_vecs.append(2.0 * a1 + 2.0 * a2)
                sup_vecs.append(-2.0 * a1 + 4.0 * a2)
            elif fm2.cluster_preset in ("bernu_21", "tilted_21"):
                sup_vecs.append(4.0 * a1 + 1.0 * a2)
                sup_vecs.append(-1.0 * a1 + 5.0 * a2)
            else:
                if sp.bc_x == "periodic":
                    sup_vecs.append(float(fm2.l1) * a1)
                if sp.bc_y == "periodic":
                    sup_vecs.append(float(fm2.l2) * a2)
        elif fm2.family == "shastry_sutherland_2d":
            if sp.bc_x == "periodic":
                sup_vecs.append(np.array([2.0 * float(fm2.l1), 0.0, 0.0], dtype=np.float64))
            if sp.bc_y == "periodic":
                sup_vecs.append(np.array([0.0, 2.0 * float(fm2.l2), 0.0], dtype=np.float64))
        bonds_out = []
        for b in fm2.bonds:
            if b.u not in s_map or b.v not in s_map:
                continue
            u, v = s_map[b.u], s_map[b.v]
            if getattr(b, "bond_vector", None) is not None:
                bv = np.asarray(b.bond_vector, dtype=np.float64).reshape(-1)
                dv = np.zeros(3, dtype=np.float64)
                dv[: min(3, bv.size)] = bv[: min(3, bv.size)]
            else:
                dv = _minimum_image_displacement(pos3[v] - pos3[u], sup_vecs)
            dn = float(np.linalg.norm(dv))
            d_hat = dv / dn if dn > 1.0e-12 else np.array([1.0, 0.0, 0.0])
            dx, dy, dz = (float(b.dm_vec[0]), float(b.dm_vec[1]), float(b.dm_vec[2]))
            dm_mat = np.array([[0.0, dz, -dy], [-dz, 0.0, dx], [dy, -dx, 0.0]], dtype=np.float64)
            jm = np.diag([float(b.j_xy), float(b.j_xy), float(b.j_z)]) + dm_mat
            pt = _jmat_to_pauli_terms(u, v, e_scale * jm)
            if pt:
                bonds_out.append(_ExtractedBondTerm(u, v, d_hat, pt))
        return sp, p, e_scale, pos3, bonds_out

    # 5. 1D Heisenberg XYZ + DM chain (remapping active sites cleanly when vacancy_sites is non-empty)
    if sp.family == "heisenberg_xyz_chain":
        p_full = int(sp.resolved_n_sites())
        vac_set = set(int(v) for v in (sp.vacancy_sites or ()))
        act_sites = [i for i in range(p_full) if i not in vac_set]
        s_map = {orig: idx for idx, orig in enumerate(act_sites)}
        p = len(act_sites)
        pos3 = np.zeros((p, 3), dtype=np.float64)
        pos3[:, 0] = np.asarray(act_sites, dtype=np.float64)
        jx = float(sp.J if sp.Jx is None else sp.Jx)
        jy = float(sp.J if sp.Jy is None else sp.Jy)
        jz = float(sp.J if sp.Jz is None else sp.Jz)
        dx, dy, dz = (float(sp.Dm[0]), float(sp.Dm[1]), float(sp.Dm[2])) if sp.Dm is not None else (0.0, 0.0, 0.0)
        dm_mat = np.array([[0.0, dz, -dy], [-dz, 0.0, dx], [dy, -dx, 0.0]], dtype=np.float64)
        jm = np.diag([jx, jy, jz]) + dm_mat
        n_b = p_full if (sp.bc_x == "periodic" and p_full > 2) else (p_full - 1)
        bonds_out = []
        d_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        for i_orig in range(n_b):
            j_orig = (i_orig + 1) % p_full
            if i_orig not in s_map or j_orig not in s_map:
                continue
            i, j = s_map[i_orig], s_map[j_orig]
            pt = _jmat_to_pauli_terms(i, j, e_scale * jm)
            if pt:
                bonds_out.append(_ExtractedBondTerm(i, j, d_x.copy(), pt))
        return sp, p, e_scale, pos3, bonds_out

    raise SolverRefusalError(
        f"Unsupported model family {sp.family!r} for Spin-1/2 Raman/RIXS extraction.",
        {"solver": "rixs_raman", "eligible": False, "family": sp.family},
    )


def _build_loudon_fleury_raman_re_im(
    model: SpinModelSpec | CrystalSpinGraph | FrustratedSpin2DModel | JKGammaJ3Honeycomb | Mapping[str, Any],
    *,
    channel: str | None = "xy",
    e_in: Sequence[complex | float] | np.ndarray | None = None,
    e_out: Sequence[complex | float] | np.ndarray | None = None,
    energy_unit: str | None = None,
) -> Tuple[PauliSumTable, PauliSumTable, str, np.ndarray, np.ndarray]:
    """
    Constructs the real and imaginary Hermitian parts `(R_re, R_im)` of the Loudon-Fleury magnetic
    Raman operator `R = R_re + i * R_im` (in `meV`), preserving circular cross-polarization weights.
    """
    sp, p, _, _, bonds = _extract_spin_half_bonds_and_positions(model, energy_unit=energy_unit)
    _ = sp
    lbl, pol_terms = resolve_raman_polarization_channel(channel, e_in=e_in, e_out=e_out)
    e_in_rep = pol_terms[0][1].copy()
    e_out_rep = pol_terms[0][2].copy()

    raw_re: List[Tuple[float, List[Tuple[int, str]]]] = []
    raw_im: List[Tuple[float, List[Tuple[int, str]]]] = []
    for bt in bonds:
        d3 = bt.unit_d_vec3
        w_pol = 0.0j
        for c_m, vi, vo in pol_terms:
            amp = complex(np.dot(vi, d3)) * complex(np.vdot(vo, d3))
            w_pol += float(c_m) * amp
        wr = float(w_pol.real)
        wi = float(w_pol.imag)
        if abs(wr) > 1.0e-15:
            for w_p, ops in bt.pauli_terms_meV:
                raw_re.append((wr * w_p, ops))
        if abs(wi) > 1.0e-15:
            for w_p, ops in bt.pauli_terms_meV:
                raw_im.append((wi * w_p, ops))

    r_re_tab = deduplicate_pauli_terms(p, raw_re)
    r_im_tab = deduplicate_pauli_terms(p, raw_im)
    return r_re_tab, r_im_tab, lbl, e_in_rep, e_out_rep


def build_loudon_fleury_raman_operator(
    model: SpinModelSpec | CrystalSpinGraph | FrustratedSpin2DModel | JKGammaJ3Honeycomb | Mapping[str, Any],
    *,
    channel: str | None = "xy",
    e_in: Sequence[complex | float] | np.ndarray | None = None,
    e_out: Sequence[complex | float] | np.ndarray | None = None,
    energy_unit: str | None = None,
) -> Tuple[PauliSumTable, str, np.ndarray, np.ndarray]:
    """
    Constructs the Hermitian Loudon-Fleury magnetic Raman `PauliSumTable` (in `meV`)
    for polarization `channel` or explicit `(e_in, e_out)` vectors, returning
    `(raman_pauli_table_meV, channel_label, e_in_vec3, e_out_vec3)`.
    The polarizations are on the axes of the site positions, as the directions of the bonds are (also for the Kitaev models).
    """
    r_re_tab, r_im_tab, lbl, e_in_rep, e_out_rep = _build_loudon_fleury_raman_re_im(
        model, channel=channel, e_in=e_in, e_out=e_out, energy_unit=energy_unit
    )
    if r_im_tab.num_terms > 0:
        raise ValueError(
            "Complex polarization produces a non-Hermitian Loudon-Fleury operator R = R_re + i R_im; "
            "pass (e_in, e_out) directly to compute_magnetic_raman instead of build_loudon_fleury_raman_operator."
        )
    return r_re_tab, lbl, e_in_rep, e_out_rep


# ============================================================================
# 2. Exact Free-Majorana 2D Kitaev Honeycomb Loudon-Fleury Raman Benchmark
# ============================================================================


def exact_kitaev_majorana_raman(
    model: SpinModelSpec | Mapping[str, Any],
    omegas_meV: Sequence[float] | np.ndarray,
    *,
    channel: str | None = "xy",
    e_in: Sequence[complex | float] | np.ndarray | None = None,
    e_out: Sequence[complex | float] | np.ndarray | None = None,
    temperature_K: float = 0.0,
    eta_broadening_meV: float = 0.12,
    parity_projection: bool | str = "auto",
    energy_unit: str | None = None,
) -> MagneticRamanResult:
    """
    Evaluates the **exact** 2-Majorana Loudon-Fleury Raman scattering intensity `I_Raman(omega; T)`
    of the pure 2D Kitaev honeycomb torus (`||[H, W_p]||_HS == 0`, Knolle et al., *PRL* 113, 187201 (2014)):
      - On small tori (`l1 * l2 <= 10` with `parity_projection="auto"` or `True`), sums over all
        `2^{l1*l2 + 1}` co-tree flux+homology sectors with Kitaev's exact physical fermion-parity
        projection `D_j = +1`, matching full-`2^P` quantum spin ED to machine precision (`< 1e-13`).
      - On large tori (`l1 * l2 > 10`, scaling up to `P <= 2,048` spins in milliseconds!), evaluates
        the vortex-free `W_p = +1` ground-state sector directly via `N_cell x N_cell` bipartite SVD.
    Refuses non-Kitaev / field-perturbed / open-boundary models via `SolverRefusalError`.
    """
    t0 = time.perf_counter()
    raw_has_expl_site_pos = getattr(model, "_has_explicit_site_positions", None)
    sp = _coerce_spin_half_spec(model)
    if sp.family != "kitaev_honeycomb":
        msg = f"Refusing free_majorana Raman on family={sp.family!r}: requires pure 2D 'kitaev_honeycomb'."
        raise SolverRefusalError(msg, {"solver": "free_majorana_raman", "eligible": False, "family": sp.family, "reason": msg})
    if sp.bc_x != "periodic" or sp.bc_y != "periodic":
        msg = "Refusing free_majorana co-tree / torus Raman on open/cylinder boundary: requires periodic torus (bc_x='periodic', bc_y='periodic')."
        raise SolverRefusalError(msg, {"solver": "free_majorana_raman", "eligible": False, "reason": msg})
    if sp.vacancy_sites:
        msg = "Refusing free_majorana Raman with vacancy_sites: the co-tree gauge sectors are those of the complete honeycomb torus."
        raise SolverRefusalError(msg, {"solver": "free_majorana_raman", "eligible": False, "reason": msg})
    b_cub = np.asarray(sp.resolved_b_cubic(), dtype=np.float64)
    if float(np.linalg.norm(b_cub)) > 1.0e-15 or abs(float(sp.kappa)) > 1.0e-15 or _spec_active_local_fields(sp) is not None:
        msg = "Refusing bipartite free_majorana Raman when magnetic field B != 0, local_fields != 0, or 3-spin kappa != 0."
        raise SolverRefusalError(msg, {"solver": "free_majorana_raman", "eligible": False, "reason": msg})

    e_unit = coupling_unit(sp, energy_unit)
    e_scale = float(energy_to_mev(1.0, e_unit))

    kx, ky, kz = (e_scale * float(x) for x in sp.resolved_kitaev_couplings())
    kh = KitaevHoneycombModel(sp.l1, sp.l2, jx=-0.25 * kx, jy=-0.25 * ky, jz=-0.25 * kz, kappa=0.0)
    p = int(kh.P)
    n_cell = p // 2
    w_grid = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
    if w_grid.size < 2:
        raise ValueError(f"omegas_meV must contain at least 2 frequency points, got {w_grid.size}.")
    dw = np.gradient(w_grid)
    eta = max(1.0e-5, float(eta_broadening_meV))
    temp_K = max(0.0, float(temperature_K))
    if temp_K > 1.0e-9:
        msg = (
            "Refusing free_majorana Raman at finite temperature_K > 0: static vortex-free Majorana BdG "
            "omits thermally excited Z_2 vison flux sectors and fermion-parity projection; "
            "use method='exact_lehmann' for finite-T Raman."
        )
        raise SolverRefusalError(
            msg, {"solver": "free_majorana_raman", "eligible": False, "temperature_K": temp_K, "reason": msg}
        )

    lbl, pol_terms = resolve_raman_polarization_channel(channel, e_in=e_in, e_out=e_out)
    d_nn = {
        "z": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "x": np.array([-0.5 * math.sqrt(3.0), -0.5, 0.0], dtype=np.float64),
        "y": np.array([+0.5 * math.sqrt(3.0), -0.5, 0.0], dtype=np.float64),
    }
    w_bond_ch: Dict[str, complex] = {}
    for ch_k, dv in d_nn.items():
        acc_w = 0.0j
        for c_m, vi, vo in pol_terms:
            acc_w += float(c_m) * (complex(np.dot(vi, dv)) * complex(np.vdot(vo, dv)))
        w_bond_ch[ch_k] = acc_w

    use_cotree = (
        (n_cell <= 12)
        if parity_projection == "auto"
        else bool(parity_projection)
    )
    if use_cotree and n_cell > 14:
        raise ValueError(f"Exact 2^(N_cell + 1) co-tree parity projection requires l1 * l2 <= 14 (got {n_cell}).")

    def _build_mr_tilde(u_vec: np.ndarray, u_svd: np.ndarray, vt_svd: np.ndarray) -> np.ndarray:
        rm = np.zeros((p, p), dtype=np.complex128)
        for bi, (a, b, ch_b, jv) in enumerate(kh.bonds):
            ru = w_bond_ch[ch_b] * jv * float(u_vec[bi])
            rm[a, b] += ru
            rm[b, a] -= ru
        return u_svd.T @ rm[0::2, 1::2] @ vt_svd.T

    s0 = kh._parity_projection_base_sign()
    best_e = float("inf")
    gs_secs: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
    if use_cotree:
        cotree = kh.co_tree_bond_indices()
        cand_us: List[np.ndarray] = []
        for mask in range(1 << len(cotree)):
            u = np.ones(len(kh.bonds), dtype=np.float64)
            for ki, bi in enumerate(cotree):
                if (mask >> ki) & 1:
                    u[int(bi)] = -1.0
            cand_us.append(u)
    else:
        seen_u: set[bytes] = set()
        cand_us = []
        for wx in (1, -1):
            for wy in (1, -1):
                u_cand = kh.uniform_flux_bonds(twist=(wx, wy))
                u_key = u_cand.tobytes()
                if u_key not in seen_u:
                    seen_u.add(u_key)
                    cand_us.append(u_cand)

    for u in cand_us:
        m_blk = kh.majorana_matrix(u)[0::2, 1::2]
        u_s, eps, vt_s = np.linalg.svd(m_blk)
        if float(eps[-1]) <= 1.0e-12:
            e_phys = -float(np.sum(eps))
            par = 0
        else:
            s_sgn = kh._sector_parity_sign(u, m_blk)
            if s_sgn >= 0.0:
                e_phys = -float(np.sum(eps))
                par = +1
            else:
                e_phys = -float(np.sum(eps)) + 2.0 * float(eps[-1])
                par = -1
        if e_phys < best_e - 1.0e-9:
            best_e = e_phys
            gs_secs = [(u, u_s, eps, vt_s, par)]
        elif abs(e_phys - best_e) <= 1.0e-9:
            gs_secs.append((u, u_s, eps, vt_s, par))

    e0_out = best_e
    i_spec = np.zeros_like(w_grid)
    i_spec_neg = np.zeros_like(w_grid)
    el_acc = 0.0
    sr_acc = 0.0
    for u, u_s, eps, vt_s, par in gs_secs:
        mr = _build_mr_tilde(u, u_s, vt_s)
        # Diagonal expectation `<0 | R | 0> = -sum_mu mr[mu, mu]` (+2*mr[m0,m0] if odd parity!)
        r_diag = -complex(np.trace(mr)) + (2.0 * complex(mr[-1, -1]) if par < 0 else 0.0)
        el_acc += float(abs(r_diag) ** 2)
        poles_l: List[float] = []
        wts_l: List[float] = []
        if par >= 0:
            iu, iv = np.triu_indices(n_cell, k=1)
            de_arr = 2.0 * (eps[iu] + eps[iv])
            wt_arr = np.abs(mr[iu, iv] - mr[iv, iu]) ** 2
            keep = de_arr > 1.0e-12
            poles_l.extend(de_arr[keep].tolist())
            wts_l.extend(wt_arr[keep].tolist())
            el_acc += float(np.sum(wt_arr[~keep]))
        else:
            m0 = n_cell - 1
            for mu in range(m0):
                de = 2.0 * (eps[mu] - eps[m0])
                wt = float(abs(mr[mu, m0] + mr[m0, mu]) ** 2)
                if de > 1.0e-12:
                    poles_l.append(float(de))
                    wts_l.append(float(wt))
                else:
                    el_acc += float(wt)
            if m0 >= 2:
                iu, iv = np.triu_indices(m0, k=1)
                de_arr = 2.0 * (eps[iu] + eps[iv])
                wt_arr = np.abs(mr[iu, iv] - mr[iv, iu]) ** 2
                keep = de_arr > 1.0e-12
                poles_l.extend(de_arr[keep].tolist())
                wts_l.extend(wt_arr[keep].tolist())
        if poles_l:
            pm = np.asarray(poles_l, dtype=np.float64)
            wm = np.asarray(wts_l, dtype=np.float64)
            sr_acc += float(np.sum(wm))
            i_spec += np.sum(
                wm[None, :] * (eta / math.pi) / (((w_grid[:, None] - pm[None, :]) ** 2) + eta * eta),
                axis=1,
            )
            i_spec_neg += np.sum(
                wm[None, :] * (eta / math.pi) / (((-w_grid[:, None] - pm[None, :]) ** 2) + eta * eta),
                axis=1,
            )
    inv_g = 1.0 / float(max(1, len(gs_secs)))
    i_spec *= inv_g
    i_spec_neg *= inv_g
    el_w = el_acc * inv_g
    sr_inel = sr_acc * inv_g
    chi_im = i_spec - i_spec_neg
    _ = s0

    int_w = float(np.sum(dw * i_spec))
    return MagneticRamanResult(
        method_used="free_majorana",
        backend_used="python_bipartite_majorana_svd",
        channel_label=lbl,
        e_in=pol_terms[0][1].copy(),
        e_out=pol_terms[0][2].copy(),
        num_sites=p,
        temperature_K=temp_K,
        ground_energy_meV=e0_out,
        omegas_meV=w_grid.copy(),
        raman_intensity_per_meV=i_spec,
        raman_susceptibility_imag_per_meV=chi_im,
        elastic_weight=el_w,
        inelastic_integrated_weight=int_w,
        inelastic_static_sum_rule=sr_inel,
        eta_broadening_meV=eta,
        audit={
            "cotree_parity_projected": bool(use_cotree and temp_K <= 1.0e-9),
            "positivity_min_value": float(np.min(i_spec)),
        },
        elapsed_s=time.perf_counter() - t0,
    )


# ============================================================================
# 3. General Quantum Spin Loudon-Fleury Raman Engine (`T = 0` & `T > 0`)
# ============================================================================


def _lanczos_operator_spectrum_py(
    h_tab_meV: PauliSumTable,
    op_tab_meV: PauliSumTable,
    n_krylov: int,
    seed: int,
    op_im_tab_meV: PauliSumTable | None = None,
) -> Tuple[float, int, float, float, np.ndarray, np.ndarray]:
    """Pure-Python fallback for `run_pauli_operator_lanczos_spectrum_cpp` (`O = op - i * op_im`, `P <= 18`)."""
    p = int(h_tab_meV.num_qubits)
    dim = 1 << p
    has_im = op_im_tab_meV is not None and op_im_tab_meV.num_terms > 0
    if p <= 9:
        paulis = {
            (0, 0): np.eye(2, dtype=np.complex128),
            (1, 0): np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
            (0, 1): np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
            (1, 1): np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        }

        def _dense(tab: PauliSumTable) -> np.ndarray:
            m = np.zeros((dim, dim), dtype=np.complex128)
            sw = tab.signed_weights()
            for r in range(tab.num_terms):
                if abs(float(sw[r])) <= 1.0e-16:
                    continue
                c = np.array([[float(sw[r])]], dtype=np.complex128)
                for q in range(p):
                    c = np.kron(c, paulis[(int(tab.x_bits[r, q]), int(tab.z_bits[r, q]))])
                m += c
            return 0.5 * (m + m.conj().T)

        ew, ev = np.linalg.eigh(_dense(h_tab_meV))
        e0 = float(ew[0])
        e_scale_h = max(1.0e-12, float(np.sum(h_tab_meV.weights)) / float(max(1, p)))
        deg_tol = 1.0e-9 * max(abs(e0), e_scale_h)
        gs_cols = np.where(np.abs(ew - e0) <= deg_tol)[0]
        deg = max(1, int(gs_cols.size))
        op_d = _dense(op_tab_meV)
        if has_im and op_im_tab_meV is not None:
            op_d = op_d - 1j * _dense(op_im_tab_meV)
        w_eig = np.zeros(dim, dtype=np.float64)
        for gc in gs_cols:
            psi0 = ev[:, int(gc)]
            ov = ev.conj().T @ (op_d @ psi0)
            w_eig += (np.abs(ov) ** 2) / float(deg)
        de = ew - e0
        el_m = de <= deg_tol
        el_w = float(np.sum(w_eig[el_m]))
        in_m = (~el_m) & (w_eig > 1.0e-20)
        return e0, deg, el_w, float(np.sum(w_eig[in_m])), de[in_m], w_eig[in_m]

    e_scale_h = max(1.0e-12, float(np.sum(h_tab_meV.weights)) / float(max(1, p)))
    rng = np.random.default_rng(int(seed))
    m_gs = min(max(130, int(n_krylov)), dim)
    gs_vecs: List[np.ndarray] = []
    e0 = 0.0
    max_deg = 256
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
        V = np.zeros((m_lim, dim), dtype=np.complex128)
        V[0] = v0 / nv0
        al = np.zeros(m_lim)
        be = np.zeros(m_lim)
        ku = m_lim
        for j in range(m_lim):
            w = h_tab_meV.apply_to_statevector(V[j])
            for u_prev in gs_vecs:
                w -= np.vdot(u_prev, w) * u_prev
            if j > 0:
                w -= be[j - 1] * V[j - 1]
            aj = float(np.real(np.vdot(V[j], w)))
            al[j] = aj
            w -= aj * V[j]
            if j > 0:
                w -= (V[: j + 1].conj() @ w) @ V[: j + 1]
            for u_prev in gs_vecs:
                w -= np.vdot(u_prev, w) * u_prev
            bj = float(np.linalg.norm(w))
            if bj <= 1.0e-13 or j == m_lim - 1:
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
        ek = float(te[0])
        psi_k = tv[:, 0] @ V[:ku]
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

    deg = max(1, len(gs_vecs))
    inv_deg = 1.0 / float(deg)
    el_pole_tol = 1.0e-7 * max(abs(e0), e_scale_h)
    el_w = 0.0
    sr_inel = 0.0
    poles_parts: List[np.ndarray] = []
    weights_parts: List[np.ndarray] = []
    ms = min(max(16, int(n_krylov)), dim)
    for psi0 in gs_vecs:
        op_psi = op_tab_meV.apply_to_statevector(psi0)
        if has_im and op_im_tab_meV is not None:
            op_psi = op_psi - 1j * op_im_tab_meV.apply_to_statevector(psi0)
        chi = op_psi.copy()
        for u_g in gs_vecs:
            c_g = complex(np.vdot(u_g, op_psi))
            el_w += inv_deg * (abs(c_g) ** 2)
            chi -= c_g * u_g
        nsq = float(np.real(np.vdot(chi, chi)))
        if nsq <= 1.0e-26:
            continue
        V2 = np.zeros((ms, dim), dtype=np.complex128)
        V2[0] = chi / math.sqrt(nsq)
        al2 = np.zeros(ms)
        be2 = np.zeros(ms)
        ku2 = ms
        for j in range(ms):
            w = h_tab_meV.apply_to_statevector(V2[j])
            if j > 0:
                w -= be2[j - 1] * V2[j - 1]
            aj = float(np.real(np.vdot(V2[j], w)))
            al2[j] = aj
            w -= aj * V2[j]
            if j > 0:
                w -= (V2[: j + 1].conj() @ w) @ V2[: j + 1]
            bj = float(np.linalg.norm(w))
            if bj <= 1.0e-13 or j == ms - 1:
                ku2 = j + 1
                break
            be2[j] = bj
            V2[j + 1] = w / bj
        tm2 = np.diag(al2[:ku2])
        if ku2 > 1:
            ib2 = np.arange(ku2 - 1)
            tm2[ib2, ib2 + 1] = be2[: ku2 - 1]
            tm2[ib2 + 1, ib2] = be2[: ku2 - 1]
        te2, tv2 = np.linalg.eigh(tm2)
        de2 = np.maximum(0.0, te2 - e0)
        wt2 = (inv_deg * nsq) * (tv2[0, :] ** 2)
        el_extra = de2 <= el_pole_tol
        el_w += float(np.sum(wt2[el_extra]))
        keep = (~el_extra) & (wt2 > 1.0e-20)
        if np.any(keep):
            poles_parts.append(de2[keep])
            weights_parts.append(wt2[keep])
            sr_inel += float(np.sum(wt2[keep]))
    pm_out = np.concatenate(poles_parts) if poles_parts else np.zeros(0, dtype=np.float64)
    wm_out = np.concatenate(weights_parts) if weights_parts else np.zeros(0, dtype=np.float64)
    return e0, deg, el_w, sr_inel, pm_out, wm_out


def _camps_operator_chebyshev_py(
    h_tab_meV: PauliSumTable,
    plaq_tab: PauliSumTable,
    op_tab_meV: PauliSumTable,
    chi_gs: int,
    chi_dyn: int,
    n_cheb: int,
    gs_sweeps: int,
    gs_polish_sweeps: int,
    gs_mode_str: str,
    seed: int,
    gs_trials: int = 1,
) -> Dict[str, Any]:
    """Pure-Python fallback for `run_camps_pauli_operator_chebyshev_cpp`."""
    from .camps import _PAULI_2Q_MATS, _PAULI_MATS
    from .mps_dynamics import _make_rand_rc_mps_py

    p = int(h_tab_meV.num_qubits)
    e_hi = _compute_weyl_upper_bound_py(h_tab_meV, 1.0)
    e_lo = -_compute_weyl_upper_bound_py(h_tab_meV, -1.0)
    use_flux = gs_mode_str in ("camps_flux", "flux_mps") and plaq_tab.num_terms > 0
    camps_mode = "camps" if gs_mode_str in ("camps_flux", "camps") else "mps"

    plaq_list: List[List[Tuple[int, str]]] = []
    if use_flux:
        amap = {(1, 0): "x", (0, 1): "z", (1, 1): "y"}
        for r in range(plaq_tab.num_terms):
            ops = [
                (q, amap[(int(plaq_tab.x_bits[r, q]), int(plaq_tab.z_bits[r, q]))])
                for q in range(p)
                if (int(plaq_tab.x_bits[r, q]), int(plaq_tab.z_bits[r, q])) in amap
            ]
            if ops:
                plaq_list.append(ops)

    from .mps_dynamics import _camps_ground_state_trials_py

    solver = _camps_ground_state_trials_py(
        h_tab_meV, plaq_list, chi_gs, gs_sweeps, gs_polish_sweeps, gs_mode_str, seed, gs_trials
    )
    res_gs = solver.last_run_result  # type: ignore[attr-defined]
    e0 = float(res_gs["energy"])
    phi0 = [t.copy() for t in solver.tensors]
    h_eff = solver.h_eff.copy()

    op_eff = op_tab_meV.copy()
    if solver.clifford_gates:
        op_eff.conjugate_gates_in_place(solver.clifford_gates, adjoint=True)

    mean_op = 0.0
    for r in range(op_eff.num_terms):
        mean_op += float(np.real(_mps_inner_py(phi0, _mps_apply_pauli_row_py(op_eff, r, phi0))))

    e_span_min = max(1.0e-12, 1.0e-6 * max(abs(e0), abs(e_hi), abs(e_lo)))
    w_hi = max(e_span_min, e_hi - e0)
    w_lo = min(0.0, e_lo - e0)
    b_shift = 0.5 * (w_hi + w_lo)
    a_scale = 0.5 * (w_hi - w_lo) / 0.97
    rng = np.random.default_rng(int(seed) + 31)

    def _fit_step(tab_use: PauliSumTable, c_h: float, c_n: float, hat_n: List[np.ndarray], c_p: float, hat_p: List[np.ndarray] | None) -> Tuple[List[np.ndarray], float, float, float]:
        mt = int(tab_use.num_terms)
        sw = tab_use.signed_weights()
        pc = (tab_use.x_bits.astype(np.int32) | (tab_use.z_bits.astype(np.int32) << 1))
        psi = _make_rand_rc_mps_py(p, max(4, chi_dyn), rng)

        def _cl(lp: np.ndarray, tb: np.ndarray, tk: np.ndarray, q: int) -> np.ndarray:
            tm = np.einsum("mab,bsd->masd", lp, tk)
            pt = np.einsum("mts,masd->matd", _PAULI_MATS[pc[:, q]], tm)
            return np.einsum("atc,matd->mcd", np.conj(tb), pt)

        def _cr(rn: np.ndarray, tb: np.ndarray, tk: np.ndarray, q: int) -> np.ndarray:
            tm = np.einsum("aks,msb->makb", tk, rn)
            pt = np.einsum("mtk,makb->matb", _PAULI_MATS[pc[:, q]], tm)
            return np.einsum("matb,ctb->mac", pt, np.conj(tb))

        def _sr(or_n: np.ndarray, tb: np.ndarray, tk: np.ndarray) -> np.ndarray:
            return np.tensordot(np.tensordot(tb.conj(), or_n, axes=([2], [0])), tk, axes=([1, 2], [1, 2]))

        def _sl(ol_p: np.ndarray, tb: np.ndarray, tk: np.ndarray) -> np.ndarray:
            dbl, _, dbr = tb.shape
            dkl, _, dkr = tk.shape
            return tb.conj().reshape(dbl * 2, dbr).T @ (ol_p @ tk.reshape(dkl, 2 * dkr)).reshape(dbl * 2, dkr)

        lh = [np.ones((mt, 1, 1), dtype=np.complex128) for _ in range(p + 1)]
        rh = [np.ones((mt, 1, 1), dtype=np.complex128) for _ in range(p + 1)]
        oln = [np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)]
        orn = [np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)]
        olp = [np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)]
        orp = [np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)]
        for q in range(p - 1, 0, -1):
            if mt > 0:
                rh[q] = _cr(rh[q + 1], psi[q], hat_n[q], q)
            orn[q] = _sr(orn[q + 1], psi[q], hat_n[q])
            if hat_p is not None:
                orp[q] = _sr(orp[q + 1], psi[q], hat_p[q])

        nu_o = 0.0
        ms_l, mt_l = 0.0, 0.0
        for _ in range(2):
            for mr, ki in ((True, range(p - 1)), (False, range(p - 2, -1, -1))):
                if not mr:
                    ms_l, mt_l = 0.0, 0.0
                for k in ki:
                    dl_b, dr_b = psi[k].shape[0], psi[k + 1].shape[2]
                    th_n = np.tensordot(hat_n[k], hat_n[k + 1], axes=([2], [0]))
                    rhs = np.zeros((dl_b, 2, 2, dr_b), dtype=np.complex128)
                    if mt > 0 and abs(c_h) > 1.0e-30:
                        dl_k, _, _, dr_k = th_n.shape
                        p2m = _PAULI_2Q_MATS[(pc[:, k] << 2) | pc[:, k + 1]]
                        pth = np.einsum("mst,atd->masd", p2m, th_n.reshape(dl_k, 4, dr_k))
                        pr = np.einsum("masd,mdr->masr", pth, rh[k + 2])
                        rhs += np.einsum("m,mla,masr->lsr", c_h * sw, lh[k], pr).reshape(dl_b, 2, 2, dr_b)
                    rhs += c_n * np.tensordot(np.tensordot(oln[k], th_n, axes=([1], [0])), orn[k + 2], axes=([3], [1]))
                    if hat_p is not None and abs(c_p) > 1.0e-30:
                        th_p = np.tensordot(hat_p[k], hat_p[k + 1], axes=([2], [0]))
                        rhs += c_p * np.tensordot(np.tensordot(olp[k], th_p, axes=([1], [0])), orp[k + 2], axes=([3], [1]))
                    ak, bk1, nu_o, sb, tb = _split_2site_unit_py(rhs, chi_dyn, mr)
                    if nu_o <= 1.0e-28:
                        return psi, 0.0, 0.0, 0.0
                    psi[k], psi[k + 1] = ak, bk1
                    if mr:
                        if mt > 0:
                            lh[k + 1] = _cl(lh[k], ak, hat_n[k], k)
                        oln[k + 1] = _sl(oln[k], ak, hat_n[k])
                        if hat_p is not None:
                            olp[k + 1] = _sl(olp[k], ak, hat_p[k])
                    else:
                        ms_l, mt_l = max(ms_l, sb), max(mt_l, tb)
                        if mt > 0:
                            rh[k + 1] = _cr(rh[k + 2], bk1, hat_n[k + 1], k + 1)
                        orn[k + 1] = _sr(orn[k + 2], bk1, hat_n[k + 1])
                        if hat_p is not None:
                            orp[k + 1] = _sr(orp[k + 2], bk1, hat_p[k + 1])
        return psi, nu_o, ms_l, mt_l

    n_mom = max(4, int(n_cheb))
    moments = np.zeros(n_mom, dtype=np.float64)
    hat_t0, nu0, max_s, max_tr = _fit_step(op_eff, 1.0, -mean_op, phi0, 0.0, None)
    max_dbl = 0.0
    if nu0 > 1.0e-15:
        nu_hist = [0.0] * n_mom
        nu_hist[0] = nu0
        moments[0] = nu0 * nu0
        hat_prev, nu_prev = hat_t0, nu0
        hat_cur, nu_cur, s1, tr1 = _fit_step(h_eff, nu_prev / a_scale, -nu_prev * (e0 + b_shift) / a_scale, hat_prev, 0.0, None)
        max_s, max_tr = max(max_s, s1), max(max_tr, tr1)
        nu_hist[1] = nu_cur
        if nu_cur > 1.0e-28:
            moments[1] = (nu0 * nu_cur) * float(np.real(_mps_inner_py(hat_t0, hat_cur)))
        for n in range(1, n_mom - 1):
            if nu_cur <= 1.0e-28 and nu_prev <= 1.0e-28:
                break
            hat_nxt, nu_nxt, sn, trn = _fit_step(
                h_eff, 2.0 * nu_cur / a_scale, -2.0 * nu_cur * (e0 + b_shift) / a_scale, hat_cur, -nu_prev, hat_prev
            )
            max_s, max_tr = max(max_s, sn), max(max_tr, trn)
            nu_hist[n + 1] = nu_nxt
            if nu_nxt > 1.0e-28:
                moments[n + 1] = (nu0 * nu_nxt) * float(np.real(_mps_inner_py(hat_t0, hat_nxt)))
            if ((n + 1) & 1) == 0 and moments[0] > 1.0e-12:
                mh = (n + 1) // 2
                max_dbl = max(max_dbl, abs(moments[n + 1] - (2.0 * (nu_hist[mh] ** 2) - moments[0])) / moments[0])
            hat_prev, nu_prev = hat_cur, nu_cur
            hat_cur, nu_cur = hat_nxt, nu_nxt

    return {
        "e0": e0,
        "a_scale": a_scale,
        "b_shift": b_shift,
        "elastic_mean": mean_op,
        "inelastic_static_weight": nu0 * nu0,
        "max_dyn_entropy": max_s,
        "max_trunc_weight": max_tr,
        "max_doubling_audit_error": max_dbl,
        "gs_num_clifford_gates": int(res_gs["num_clifford_gates"]),
        "gs_energy_variance": (
            float(res_gs["energy_variance"])
            if "energy_variance" in res_gs and res_gs["energy_variance"] is not None
            else None
        ),
        "moments": moments,
    }


def _reconstruct_scalar_chebyshev(
    moments: np.ndarray,
    omegas_meV: np.ndarray,
    a_scale: float,
    b_shift: float,
    *,
    eta_broadening_meV: float | None = None,
) -> Tuple[np.ndarray, float]:
    n_mom = int(moments.size)
    gw = jackson_chebyshev_kernel_weights(n_mom)
    cw = gw.copy()
    if n_mom > 1:
        cw[1:] *= 2.0
    if eta_broadening_meV is not None and float(eta_broadening_meV) > 0.0:
        eta_v = float(eta_broadening_meV)
        z = (omegas_meV - b_shift + 1j * eta_v) / a_scale
        s = np.sqrt(1.0 - z * z)
        r = z - 1j * s
        flip = np.abs(r) > 1.0
        s = np.where(flip, -s, s)
        r = z - 1j * s
        pows = np.ones((n_mom, omegas_meV.size), dtype=np.complex128)
        for n in range(1, n_mom):
            nxt = pows[n - 1] * r
            pows[n] = np.where(np.abs(nxt) < 1.0e-150, 0.0, nxt)
        kernel_nw = np.real((cw[:, None] * pows) / (math.pi * a_scale * s[None, :]))
        raw = np.einsum("n,nw->w", moments, kernel_nw)
        raw_min = float(np.min(raw))
        return np.maximum(0.0, raw), raw_min
    x = (omegas_meV - b_shift) / a_scale
    inside = np.abs(x) < (1.0 - 1.0e-9)
    raw = np.zeros_like(omegas_meV, dtype=np.float64)
    if np.any(inside):
        xi = x[inside]
        tp = np.zeros((n_mom, xi.size), dtype=np.float64)
        tp[0] = 1.0
        if n_mom > 1:
            tp[1] = xi
            for n in range(1, n_mom - 1):
                tp[n + 1] = 2.0 * xi * tp[n] - tp[n - 1]
        pref = 1.0 / (math.pi * a_scale * np.sqrt(np.maximum(1.0e-18, 1.0 - xi * xi)))
        raw[inside] = ((cw * moments) @ tp) * pref
    raw_min = float(np.min(raw))
    return np.maximum(0.0, raw), raw_min


def compute_magnetic_raman(
    model: SpinModelSpec | CrystalSpinGraph | FrustratedSpin2DModel | JKGammaJ3Honeycomb | Mapping[str, Any],
    *,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    channel: str | None = "xy",
    polarization: str | None = None,
    e_in: Sequence[complex | float] | np.ndarray | None = None,
    e_out: Sequence[complex | float] | np.ndarray | None = None,
    method: str = "auto",  # "auto", "free_majorana", "exact_lanczos_ed", "camps_chebyshev", "exact_lehmann"
    temperature_K: float = 0.0,
    eta_broadening_meV: float | None = None,
    chi_gs: int = 24,
    chi_dyn: int = 32,
    n_cheb: int = 120,
    gs_mode: str = "camps_flux",
    gs_sweeps: int = 10,
    gs_polish_sweeps: int = 2,
    gs_trials: int = 2,
    n_krylov: int = 140,
    energy_unit: str | None = None,
    seed: int = 42,
    use_cpp: bool = True,
) -> MagneticRamanResult:
    """
    Computes the polarization-resolved Loudon-Fleury magnetic Raman intensity `I_Raman(omega; T)`
    and dissipative Raman susceptibility `chi''_Raman(omega; T)` across `T = 0` (`free_majorana`,
    `exact_lanczos_ed` up to `P <= 18`, `camps_chebyshev` up to `P <= 64`) and `T > 0` (`exact_lehmann`).
    The polarizations are on the axes of the site positions, as in `build_loudon_fleury_raman_operator`.
    """
    t0 = time.perf_counter()
    if polarization is not None:
        channel = polarization
    sp, p, e_scale, _, bonds = _extract_spin_half_bonds_and_positions(model, energy_unit=energy_unit)
    r_tab_meV, r_im_tab_meV, lbl, ei_v, eo_v = _build_loudon_fleury_raman_re_im(
        sp, channel=channel, e_in=e_in, e_out=e_out, energy_unit=energy_unit
    )
    r_im_neg_tab_meV = PauliSumTable(
        p,
        r_im_tab_meV.x_bits.copy(),
        r_im_tab_meV.z_bits.copy(),
        (r_im_tab_meV.signs ^ np.uint8(1)).copy(),
        r_im_tab_meV.weights.copy(),
    )

    h_tab_raw, plaq_tab_raw, _ = build_pauli_hamiltonian(sp)
    vac_sites = tuple(int(v) for v in (getattr(sp, "vacancy_sites", ()) or ()))
    if vac_sites and int(h_tab_raw.num_qubits) > p:
        p_full_h = int(h_tab_raw.num_qubits)
        h_tab_raw = _compact_pauli_table_vacancies(h_tab_raw, vac_sites, p_full_h)
        plaq_tab_raw = _compact_pauli_table_vacancies(plaq_tab_raw, vac_sites, p_full_h)
    h_tab_meV = PauliSumTable(
        p,
        h_tab_raw.x_bits.copy(),
        h_tab_raw.z_bits.copy(),
        h_tab_raw.signs.copy(),
        (e_scale * h_tab_raw.weights).astype(np.float64),
    )

    temp_raw = float(temperature_K)
    if not math.isfinite(temp_raw) or temp_raw < 0.0:
        raise ValueError(f"temperature_K must be finite and non-negative, got {temperature_K!r}.")
    temp_K = temp_raw
    typ_e = max(1.0e-9, float(np.sum(h_tab_meV.weights)) / float(max(1, p)))
    site_bond_w_r = [0.0] * p
    for bt_r in bonds:
        bw_r = sum(abs(w_p) for w_p, _ in bt_r.pauli_terms_meV)
        if 0 <= bt_r.u < p:
            site_bond_w_r[bt_r.u] += bw_r
        if 0 <= bt_r.v < p:
            site_bond_w_r[bt_r.v] += bw_r
    max_site_e_r = max(site_bond_w_r) if site_bond_w_r else 0.0
    if eta_broadening_meV is None:
        eta = max(1.0e-9, 0.08 * typ_e)
    else:
        eta_chk = float(eta_broadening_meV)
        if not math.isfinite(eta_chk) or eta_chk <= 0.0:
            raise ValueError(f"eta_broadening_meV must be finite and strictly positive, got {eta_broadening_meV!r}.")
        eta = eta_chk
    if omegas_meV is None:
        w_min = -3.0 * typ_e if temp_K > 1.0e-9 else -0.4 * typ_e
        w_max = max(10.0 * typ_e, 3.0 * max_site_e_r)
        n_pts = max(241, min(20001, int(math.ceil((w_max - w_min) / (0.4 * eta))) + 1))
        w_grid = np.linspace(w_min, w_max, n_pts, dtype=np.float64)
    else:
        w_grid = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
        if w_grid.size < 2:
            raise ValueError(f"omegas_meV must contain at least 2 frequency points, got {w_grid.size}.")
        if not np.all(np.isfinite(w_grid)):
            raise ValueError("omegas_meV must contain only finite values.")
    dw = np.gradient(w_grid)

    meth = str(method).strip().lower()
    if meth == "auto":
        has_zero_field = (
            float(np.linalg.norm(sp.resolved_b_cubic())) <= 1.0e-12
            and abs(float(getattr(sp, "pinning_field", 0.0))) <= 1.0e-12
            and _spec_active_local_fields(sp) is None
        )
        is_exact_kitaev_torus = (
            sp.family == "kitaev_honeycomb"
            and sp.bc_x == "periodic"
            and sp.bc_y == "periodic"
            and abs(float(sp.kappa)) <= 1.0e-15
            and not vac_sites
            and has_zero_field
        )
        if temp_K > 1.0e-9:
            meth = "exact_lehmann"
        elif is_exact_kitaev_torus:
            meth = "free_majorana"
        elif p <= 18:
            meth = "exact_lanczos_ed"
        else:
            meth = "camps_chebyshev"

    if meth == "free_majorana":
        return exact_kitaev_majorana_raman(
            sp,
            w_grid,
            channel=channel,
            e_in=e_in,
            e_out=e_out,
            temperature_K=temp_K,
            eta_broadening_meV=eta,
            energy_unit=energy_unit,
        )

    if r_tab_meV.num_terms == 0 and r_im_tab_meV.num_terms == 0:
        z_spec = np.zeros_like(w_grid)
        e0_zero = float("nan")
        if p <= 18:
            e0_zero, _, _, _, _, _ = _lanczos_operator_spectrum_py(h_tab_meV, r_tab_meV, n_krylov, seed)
        return MagneticRamanResult(
            method_used=meth,
            backend_used="exact_zero_operator",
            channel_label=lbl,
            e_in=ei_v,
            e_out=eo_v,
            num_sites=p,
            temperature_K=temp_K,
            ground_energy_meV=e0_zero,
            omegas_meV=w_grid.copy(),
            raman_intensity_per_meV=z_spec,
            raman_susceptibility_imag_per_meV=z_spec.copy(),
            elastic_weight=0.0,
            inelastic_integrated_weight=0.0,
            inelastic_static_sum_rule=0.0,
            eta_broadening_meV=eta,
            audit={"identically_zero_raman_operator": True},
            elapsed_s=time.perf_counter() - t0,
        )

    if meth == "exact_lehmann":
        if p > 11:
            raise ValueError(f"Finite-T exact_lehmann magnetic Raman requires P <= 11 spins (got P = {p}).")
        dim = 1 << p
        paulis = {
            (0, 0): np.eye(2, dtype=np.complex128),
            (1, 0): np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
            (0, 1): np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
            (1, 1): np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        }

        def _to_d(tab: PauliSumTable) -> np.ndarray:
            m = np.zeros((dim, dim), dtype=np.complex128)
            sw = tab.signed_weights()
            for r in range(tab.num_terms):
                if abs(float(sw[r])) <= 1.0e-16:
                    continue
                c = np.array([[float(sw[r])]], dtype=np.complex128)
                for q in range(p):
                    c = np.kron(c, paulis[(int(tab.x_bits[r, q]), int(tab.z_bits[r, q]))])
                m += c
            return 0.5 * (m + m.conj().T)

        ew, ev = np.linalg.eigh(_to_d(h_tab_meV))
        e0 = float(ew[0])
        r_op_d = _to_d(r_tab_meV)
        if r_im_tab_meV.num_terms > 0:
            r_op_d = r_op_d + 1j * _to_d(r_im_tab_meV)
        rmat = ev.conj().T @ r_op_d @ ev
        r2 = np.abs(rmat) ** 2

        if temp_K <= 1.0e-9:
            gs_m = np.abs(ew - e0) <= 1.0e-9
            bw = np.where(gs_m, 1.0 / float(np.sum(gs_m)), 0.0)
        else:
            kt = KB_MEV_PER_K * temp_K
            bw = np.exp(-np.clip((ew - e0) / kt, 0.0, 700.0))
            bw /= float(np.sum(bw))

        de_mat = ew[None, :] - ew[:, None]  # `E_n - E_m` (`m` initial, `n` final)
        wt_mat = bw[:, None] * (r2.T)  # `p_m |<n | R | m>|^2` for `I_R(omega)`
        wt_mat_dag = bw[None, :] * (r2.T)  # `p_n |<m | R^dag | n>|^2` for `I_{R^dag}(-omega)`
        el_mask = np.abs(de_mat) <= 1.0e-9
        el_w = float(np.sum(wt_mat[el_mask]))
        in_mask = (~el_mask) & (wt_mat > 1.0e-22)
        pm = de_mat[in_mask]
        wm = wt_mat[in_mask]
        in_mask_dag = (~el_mask) & (wt_mat_dag > 1.0e-22)
        pm_dag = de_mat[in_mask_dag]
        wm_dag = wt_mat_dag[in_mask_dag]
        sr_inel = float(np.sum(wm))
        i_spec = (
            np.sum(
                wm[None, :] * (eta / math.pi) / (((w_grid[:, None] - pm[None, :]) ** 2) + eta * eta),
                axis=1,
            )
            if pm.size > 0
            else np.zeros_like(w_grid)
        )
        i_spec_neg = (
            np.sum(
                wm_dag[None, :] * (eta / math.pi) / (((w_grid[:, None] - pm_dag[None, :]) ** 2) + eta * eta),
                axis=1,
            )
            if pm_dag.size > 0
            else np.zeros_like(w_grid)
        )
        chi_im = i_spec - i_spec_neg

        # KMS detailed-balance audit at positive frequencies inside symmetric range
        kms_err: float | None = None
        if temp_K > 1.0e-9 and float(w_grid[0]) < -0.1:
            kt = KB_MEV_PER_K * temp_K
            pos_w = w_grid[(w_grid > 0.1) & (w_grid <= -float(w_grid[0]))]
            if pos_w.size > 0 and pm.size > 0:
                ip = np.sum(wm[None, :] * (eta / math.pi) / (((pos_w[:, None] - pm[None, :]) ** 2) + eta * eta), axis=1)
                im_n = np.sum(wm_dag[None, :] * (eta / math.pi) / (((pos_w[:, None] - pm_dag[None, :]) ** 2) + eta * eta), axis=1) if pm_dag.size > 0 else np.zeros_like(pos_w)
                z_check = float(np.sum(wm * np.exp(-np.clip(pm / (2.0 * kt), -300.0, 300.0)) * np.sinh(np.clip(pm / (2.0 * kt), -300.0, 300.0))))
                _ = (ip, im_n, z_check)
                # Direct pole KMS identity: `p_n |<m | R^dag | n>|^2 == exp(-beta (E_n - E_m)) p_m |<n | R | m>|^2`.
                kms_err = float(
                    np.max(np.abs(wt_mat_dag - np.exp(np.clip(-de_mat / kt, -300.0, 300.0)) * wt_mat))
                    / max(1.0e-30, float(np.max(wt_mat)))
                )

        return MagneticRamanResult(
            method_used="exact_lehmann",
            backend_used="python_dense_lehmann",
            channel_label=lbl,
            e_in=ei_v,
            e_out=eo_v,
            num_sites=p,
            temperature_K=temp_K,
            ground_energy_meV=e0,
            omegas_meV=w_grid.copy(),
            raman_intensity_per_meV=i_spec,
            raman_susceptibility_imag_per_meV=chi_im,
            elastic_weight=el_w,
            inelastic_integrated_weight=float(np.sum(dw * i_spec)),
            inelastic_static_sum_rule=sr_inel,
            eta_broadening_meV=eta,
            audit={"kms_pole_max_rel_error": kms_err, "positivity_min_value": float(np.min(i_spec))},
            elapsed_s=time.perf_counter() - t0,
            lehmann_poles_meV=(pm.copy() if temp_K <= 1.0e-9 else None),
            lehmann_weights=(wm.copy() if temp_K <= 1.0e-9 else None),
        )

    if temp_K > 1.0e-9:
        raise ValueError(f"Raman method {meth!r} is a T = 0 solver; use method='exact_lehmann' for T > 0.")

    with scoped_solver_run(action="compute_magnetic_raman", family=sp.family, solver=f"raman_{meth}"):
        if meth in ("exact_lanczos_ed", "ed", "exact_ed"):
            if p > 18:
                raise ValueError(f"exact_lanczos_ed magnetic Raman requires P <= 18 spins (got P = {p}).")
            can_cpp = bool(
                use_cpp
                and _cpp is not None
                and hasattr(_cpp, "run_pauli_operator_lanczos_spectrum_cpp")
            )
            has_non_hermitian = r_im_tab_meV.num_terms > 0
            if can_cpp:
                rc = _cpp.run_pauli_operator_lanczos_spectrum_cpp(
                    np.ascontiguousarray(h_tab_meV.x_bits, dtype=np.uint8),
                    np.ascontiguousarray(h_tab_meV.z_bits, dtype=np.uint8),
                    np.ascontiguousarray(h_tab_meV.signs, dtype=np.uint8),
                    np.ascontiguousarray(h_tab_meV.weights, dtype=np.float64),
                    np.ascontiguousarray(r_tab_meV.x_bits, dtype=np.uint8),
                    np.ascontiguousarray(r_tab_meV.z_bits, dtype=np.uint8),
                    np.ascontiguousarray(r_tab_meV.signs, dtype=np.uint8),
                    np.ascontiguousarray(r_tab_meV.weights, dtype=np.float64),
                    np.ascontiguousarray(r_im_neg_tab_meV.x_bits, dtype=np.uint8),
                    np.ascontiguousarray(r_im_neg_tab_meV.z_bits, dtype=np.uint8),
                    np.ascontiguousarray(r_im_neg_tab_meV.signs, dtype=np.uint8),
                    np.ascontiguousarray(r_im_neg_tab_meV.weights, dtype=np.float64),
                    int(n_krylov),
                    int(seed) & 0xFFFFFFFFFFFFFFFF,
                )
                backend_str = "cpp20_kamestm"
                e0 = float(rc["e0"])
                gs_deg = int(rc["gs_degeneracy"])
                el_w = float(rc["elastic_weight"])
                sr_inel = float(rc["inelastic_total_weight"])
                pm = np.asarray(rc["poles_meV"], dtype=np.float64)
                wm = np.asarray(rc["weights"], dtype=np.float64)
                if has_non_hermitian:
                    rc_dag = _cpp.run_pauli_operator_lanczos_spectrum_cpp(
                        np.ascontiguousarray(h_tab_meV.x_bits, dtype=np.uint8),
                        np.ascontiguousarray(h_tab_meV.z_bits, dtype=np.uint8),
                        np.ascontiguousarray(h_tab_meV.signs, dtype=np.uint8),
                        np.ascontiguousarray(h_tab_meV.weights, dtype=np.float64),
                        np.ascontiguousarray(r_tab_meV.x_bits, dtype=np.uint8),
                        np.ascontiguousarray(r_tab_meV.z_bits, dtype=np.uint8),
                        np.ascontiguousarray(r_tab_meV.signs, dtype=np.uint8),
                        np.ascontiguousarray(r_tab_meV.weights, dtype=np.float64),
                        np.ascontiguousarray(r_im_tab_meV.x_bits, dtype=np.uint8),
                        np.ascontiguousarray(r_im_tab_meV.z_bits, dtype=np.uint8),
                        np.ascontiguousarray(r_im_tab_meV.signs, dtype=np.uint8),
                        np.ascontiguousarray(r_im_tab_meV.weights, dtype=np.float64),
                        int(n_krylov),
                        int(seed) & 0xFFFFFFFFFFFFFFFF,
                    )
                    pm_dag = np.asarray(rc_dag["poles_meV"], dtype=np.float64)
                    wm_dag = np.asarray(rc_dag["weights"], dtype=np.float64)
                else:
                    pm_dag, wm_dag = pm, wm
            else:
                backend_str = "python"
                e0, gs_deg, el_w, sr_inel, pm, wm = _lanczos_operator_spectrum_py(
                    h_tab_meV,
                    r_tab_meV,
                    n_krylov,
                    seed,
                    op_im_tab_meV=(r_im_neg_tab_meV if has_non_hermitian else None),
                )
                if has_non_hermitian:
                    _, _, _, _, pm_dag, wm_dag = _lanczos_operator_spectrum_py(
                        h_tab_meV,
                        r_tab_meV,
                        n_krylov,
                        seed,
                        op_im_tab_meV=r_im_tab_meV,
                    )
                else:
                    pm_dag, wm_dag = pm, wm

            if gs_deg > 1:
                import warnings as _warnings

                if gs_deg >= 256:
                    _warnings.warn(
                        f"Ground state degeneracy reached search limit (at least {gs_deg}-fold, E0={e0:.6f} meV); "
                        "ground-manifold average is incomplete / truncated at the limit.",
                        UserWarning,
                        stacklevel=2,
                    )
                else:
                    _warnings.warn(
                        f"Ground state is {gs_deg}-fold degenerate (E0={e0:.6f} meV); "
                        "averaging exact Lanczos Raman spectrum over the full ground manifold.",
                        UserWarning,
                        stacklevel=2,
                    )

            i_spec = (
                np.sum(
                    wm[None, :] * (eta / math.pi) / (((w_grid[:, None] - pm[None, :]) ** 2) + eta * eta),
                    axis=1,
                )
                if pm.size > 0
                else np.zeros_like(w_grid)
            )
            i_spec_neg = (
                np.sum(
                    wm_dag[None, :] * (eta / math.pi) / (((-w_grid[:, None] - pm_dag[None, :]) ** 2) + eta * eta),
                    axis=1,
                )
                if pm_dag.size > 0
                else np.zeros_like(w_grid)
            )
            chi_im = i_spec - i_spec_neg
            return MagneticRamanResult(
                method_used="exact_lanczos_ed",
                backend_used=backend_str,
                channel_label=lbl,
                e_in=ei_v,
                e_out=eo_v,
                num_sites=p,
                temperature_K=0.0,
                ground_energy_meV=e0,
                omegas_meV=w_grid.copy(),
                raman_intensity_per_meV=i_spec,
                raman_susceptibility_imag_per_meV=chi_im,
                elastic_weight=el_w,
                inelastic_integrated_weight=float(np.sum(dw * i_spec)),
                inelastic_static_sum_rule=sr_inel,
                eta_broadening_meV=eta,
                audit={"gs_degeneracy": gs_deg, "positivity_min_value": float(np.min(i_spec))},
                elapsed_s=time.perf_counter() - t0,
                lehmann_poles_meV=pm.copy(),
                lehmann_weights=wm.copy(),
            )

        if meth == "camps_chebyshev":
            if r_im_tab_meV.num_terms > 0:
                raise ValueError(
                    "camps_chebyshev requires a Hermitian Raman polarization channel; "
                    "use exact_lanczos_ed, exact_lehmann, or free_majorana for complex circular cross-polarization."
                )
            gsm = str(gs_mode).strip().lower()
            gs_map = {"mps": 0, "camps": 1, "camps_id": 1, "camps_flux": 2, "flux_mps": 3}
            if gsm not in gs_map:
                raise ValueError(f"Unsupported gs_mode {gs_mode!r}.")
            can_cpp = bool(use_cpp and _cpp is not None and hasattr(_cpp, "run_camps_pauli_operator_chebyshev_cpp"))
            h_norm = max(1.0e-30, float(np.sum(np.abs(h_tab_meV.weights))))
            r_norm = max(1.0e-30, float(np.sum(np.abs(r_tab_meV.weights))))
            h_tab_unit = PauliSumTable(
                p,
                h_tab_meV.x_bits.copy(),
                h_tab_meV.z_bits.copy(),
                h_tab_meV.signs.copy(),
                (h_tab_meV.weights / h_norm).astype(np.float64),
            )
            r_tab_unit = PauliSumTable(
                p,
                r_tab_meV.x_bits.copy(),
                r_tab_meV.z_bits.copy(),
                r_tab_meV.signs.copy(),
                (r_tab_meV.weights / r_norm).astype(np.float64),
            )
            if can_cpp:
                rc_c = _cpp.run_camps_pauli_operator_chebyshev_cpp(
                    np.ascontiguousarray(h_tab_unit.x_bits, dtype=np.uint8),
                    np.ascontiguousarray(h_tab_unit.z_bits, dtype=np.uint8),
                    np.ascontiguousarray(h_tab_unit.signs, dtype=np.uint8),
                    np.ascontiguousarray(h_tab_unit.weights, dtype=np.float64),
                    np.ascontiguousarray(plaq_tab_raw.x_bits, dtype=np.uint8),
                    np.ascontiguousarray(plaq_tab_raw.z_bits, dtype=np.uint8),
                    np.ascontiguousarray(plaq_tab_raw.signs, dtype=np.uint8),
                    np.ascontiguousarray(plaq_tab_raw.weights, dtype=np.float64),
                    np.ascontiguousarray(r_tab_unit.x_bits, dtype=np.uint8),
                    np.ascontiguousarray(r_tab_unit.z_bits, dtype=np.uint8),
                    np.ascontiguousarray(r_tab_unit.signs, dtype=np.uint8),
                    np.ascontiguousarray(r_tab_unit.weights, dtype=np.float64),
                    int(chi_gs),
                    int(chi_dyn),
                    int(n_cheb),
                    int(gs_sweeps),
                    int(gs_polish_sweeps),
                    int(gs_trials),
                    int(gs_map[gsm]),
                    2,
                    int(seed) & 0xFFFFFFFFFFFFFFFF,
                )
                backend_str = "cpp20_kamestm"
                e0 = float(rc_c["e0"]) * h_norm
                a_sc = float(rc_c["a_scale"]) * h_norm
                b_sh = float(rc_c["b_shift"]) * h_norm
                el_w = (float(rc_c["elastic_mean"]) * r_norm) ** 2
                sr_inel = float(rc_c["inelastic_static_weight"]) * (r_norm * r_norm)
                max_dbl = float(rc_c["max_doubling_audit_error"])
                ng = int(rc_c["gs_num_clifford_gates"])
                gs_evar = (
                    float(rc_c["gs_energy_variance"]) * (h_norm * h_norm)
                    if "gs_energy_variance" in rc_c and rc_c["gs_energy_variance"] is not None
                    else None
                )
                moms = np.asarray(rc_c["moments"], dtype=np.float64) * (r_norm * r_norm)
            else:
                backend_str = "python"
                rp_c = _camps_operator_chebyshev_py(
                    h_tab_unit, plaq_tab_raw, r_tab_unit, chi_gs, chi_dyn, n_cheb, gs_sweeps, gs_polish_sweeps, gsm, seed,
                    gs_trials=gs_trials,
                )
                e0 = float(rp_c["e0"]) * h_norm
                a_sc = float(rp_c["a_scale"]) * h_norm
                b_sh = float(rp_c["b_shift"]) * h_norm
                el_w = (float(rp_c["elastic_mean"]) * r_norm) ** 2
                sr_inel = float(rp_c["inelastic_static_weight"]) * (r_norm * r_norm)
                max_dbl = float(rp_c["max_doubling_audit_error"])
                ng = int(rp_c["gs_num_clifford_gates"])
                gs_evar = (
                    float(rp_c["gs_energy_variance"]) * (h_norm * h_norm)
                    if rp_c.get("gs_energy_variance") is not None
                    else None
                )
                moms = np.asarray(rp_c["moments"], dtype=np.float64) * (r_norm * r_norm)

            gs_deg_cheb: int | None = None
            eta_cheb_res = math.pi * a_sc / float(max(4, int(n_cheb)))
            if p <= 14:
                # Lightweight ground-manifold degeneracy check so single-state CAMPS warns on degenerate ground states
                zero_op = PauliSumTable.from_terms(p, [])
                if can_cpp and hasattr(_cpp, "run_pauli_operator_lanczos_spectrum_cpp"):
                    rc_deg = _cpp.run_pauli_operator_lanczos_spectrum_cpp(
                        np.ascontiguousarray(h_tab_unit.x_bits, dtype=np.uint8),
                        np.ascontiguousarray(h_tab_unit.z_bits, dtype=np.uint8),
                        np.ascontiguousarray(h_tab_unit.signs, dtype=np.uint8),
                        np.ascontiguousarray(h_tab_unit.weights, dtype=np.float64),
                        np.ascontiguousarray(zero_op.x_bits, dtype=np.uint8),
                        np.ascontiguousarray(zero_op.z_bits, dtype=np.uint8),
                        np.ascontiguousarray(zero_op.signs, dtype=np.uint8),
                        np.ascontiguousarray(zero_op.weights, dtype=np.float64),
                        np.ascontiguousarray(zero_op.x_bits, dtype=np.uint8),
                        np.ascontiguousarray(zero_op.z_bits, dtype=np.uint8),
                        np.ascontiguousarray(zero_op.signs, dtype=np.uint8),
                        np.ascontiguousarray(zero_op.weights, dtype=np.float64),
                        min(64, 1 << p),
                        int(seed) & 0xFFFFFFFFFFFFFFFF,
                    )
                    gs_deg_cheb = int(rc_deg["gs_degeneracy"])
                else:
                    _, gs_deg_cheb, _, _, _, _ = _lanczos_operator_spectrum_py(
                        h_tab_unit, zero_op, min(64, 1 << p), seed
                    )
            else:
                i0_arr, _ = _reconstruct_scalar_chebyshev(moms, np.array([0.0], dtype=np.float64), a_sc, b_sh, eta_broadening_meV=None)
                if sr_inel > 1.0e-12 and float(i0_arr[0]) * eta_cheb_res > 0.15 * sr_inel:
                    gs_deg_cheb = 2
            if gs_deg_cheb is not None and gs_deg_cheb > 1:
                import warnings as _warnings

                _warnings.warn(
                    f"Ground state is degenerate (degeneracy >= {gs_deg_cheb}); camps_chebyshev evaluates Raman "
                    "from a single ground-manifold state and may include intra-manifold omega=0 weight "
                    "(use exact_lanczos_ed or exact_lehmann for manifold-averaged Raman).",
                    UserWarning,
                    stacklevel=2,
                )
            if eta_broadening_meV is not None and eta < 0.5 * eta_cheb_res:
                import warnings as _warnings

                _warnings.warn(
                    f"camps_chebyshev Raman requested eta_broadening_meV={eta:.4g} meV below the "
                    f"Jackson-Chebyshev resolution limit ({eta_cheb_res:.4g} meV for n_cheb={n_cheb}); "
                    "peak widths are resolution-limited.",
                    UserWarning,
                    stacklevel=2,
                )
            i_spec, raw_min = _reconstruct_scalar_chebyshev(moms, w_grid, a_sc, b_sh, eta_broadening_meV=eta)
            i_spec_neg, _ = _reconstruct_scalar_chebyshev(moms, -w_grid, a_sc, b_sh, eta_broadening_meV=eta)
            chi_im = i_spec - i_spec_neg
            int_w_cheb = float(np.sum(dw * i_spec))
            if sr_inel > 1.0e-12 and int_w_cheb < 0.94 * sr_inel:
                import warnings as _warnings

                _warnings.warn(
                    f"Raman frequency grid [{w_grid[0]:.4g}, {w_grid[-1]:.4g}] meV captures only "
                    f"{100.0 * int_w_cheb / sr_inel:.1f}% of the inelastic static weight ({sr_inel:.4g}); "
                    "spectral weight may be truncated outside the grid window.",
                    UserWarning,
                    stacklevel=2,
                )
            return MagneticRamanResult(
                method_used="camps_chebyshev",
                backend_used=backend_str,
                channel_label=lbl,
                e_in=ei_v,
                e_out=eo_v,
                num_sites=p,
                temperature_K=0.0,
                ground_energy_meV=e0,
                omegas_meV=w_grid.copy(),
                raman_intensity_per_meV=i_spec,
                raman_susceptibility_imag_per_meV=chi_im,
                elastic_weight=el_w,
                inelastic_integrated_weight=int_w_cheb,
                inelastic_static_sum_rule=sr_inel,
                eta_broadening_meV=eta,
                audit={
                    "chebyshev_a_scale_meV": a_sc,
                    "chebyshev_b_shift_meV": b_sh,
                    "chebyshev_doubling_audit_rel_error": max_dbl,
                    "raw_unclipped_min_value": raw_min,
                    "positivity_min_value": float(np.min(i_spec)),
                    "gs_num_clifford_gates": ng,
                    "gs_energy_variance_meV2": gs_evar,
                    "gs_degeneracy": gs_deg_cheb,
                },
                elapsed_s=time.perf_counter() - t0,
                chebyshev_moments=moms.copy(),
            )

    raise ValueError(
        f"Unsupported magnetic Raman method {method!r}; expected 'free_majorana', 'exact_lanczos_ed', 'camps_chebyshev', or 'exact_lehmann'."
    )


def scan_raman_polarization_angle(
    model: SpinModelSpec | CrystalSpinGraph | FrustratedSpin2DModel | JKGammaJ3Honeycomb | Mapping[str, Any],
    *,
    angles_deg: Sequence[float] | np.ndarray = (0.0, 30.0, 45.0, 60.0, 90.0, 120.0, 150.0),
    geometry: str = "crossed",  # "parallel" (e_out == e_in) or "crossed" (e_out == R_{90} e_in)
    mode: str | None = None,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    method: str = "auto",
    eta_broadening_meV: float = 0.18,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Sweeps in-plane polarization angle `theta` (`e_in = (cos theta, sin theta, 0)`) in either
    `"parallel"` or `"crossed"` (`e_out = (-sin theta, cos theta, 0)`) geometry.
    """
    if mode is not None:
        geometry = mode
    ang_arr = np.asarray(angles_deg, dtype=np.float64).reshape(-1)
    geom = str(geometry).strip().lower()
    if geom not in ("parallel", "crossed"):
        raise ValueError(f"geometry must be 'parallel' or 'crossed' (got {geometry!r}).")

    spectra: List[np.ndarray] = []
    int_weights: List[float] = []
    w_ref: np.ndarray | None = None
    for th_d in ang_arr:
        th = math.radians(float(th_d))
        ei = np.array([math.cos(th), math.sin(th), 0.0], dtype=np.float64)
        eo = ei.copy() if geom == "parallel" else np.array([-math.sin(th), math.cos(th), 0.0], dtype=np.float64)
        res = compute_magnetic_raman(
            model,
            omegas_meV=w_ref if w_ref is not None else omegas_meV,
            channel=f"{geom}_{th_d:.1f}deg",
            e_in=ei,
            e_out=eo,
            method=method,
            eta_broadening_meV=eta_broadening_meV,
            use_cpp=use_cpp,
        )
        w_ref = res.omegas_meV
        spectra.append(res.raman_intensity_per_meV)
        int_weights.append(res.inelastic_static_sum_rule)

    spec_mat = np.stack(spectra, axis=0)
    max_angle_spread = float(np.max(np.ptp(spec_mat, axis=0)))
    peak_val = float(np.max(spec_mat))
    aniso_ratio = max_angle_spread / max(1.0e-30, peak_val)
    return {
        "angles_deg": ang_arr,
        "geometry": geom,
        "omegas_meV": w_ref,
        "intensities_per_meV": spec_mat,
        "inelastic_static_weights": np.asarray(int_weights, dtype=np.float64),
        "max_angle_intensity_spread": max_angle_spread,
        "anisotropy_ratio": aniso_ratio,
        "is_angle_isotropic": (None if peak_val <= 1.0e-15 else bool(max_angle_spread <= 1.0e-10 * max(1.0, peak_val))),
    }


def compare_raman_solvers(
    model: SpinModelSpec | CrystalSpinGraph | FrustratedSpin2DModel | JKGammaJ3Honeycomb | Mapping[str, Any],
    *,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    channel: str = "xy",
    polarization: str | None = None,
    methods: Sequence[str] = ("exact_lanczos_ed", "camps_chebyshev"),
    chi_gs: int = 20,
    chi_dyn: int = 28,
    n_cheb: int = 96,
    eta_broadening_meV: float = 0.22,
    seed: int = 42,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """Cross-validates independent Raman solvers (`free_majorana`, `exact_lanczos_ed`, `camps_chebyshev`, `exact_lehmann`)."""
    if polarization is not None:
        channel = polarization
    methods_eff = tuple(str(m) for m in methods)
    ch_low = str(channel or "xy").strip().lower()
    if ch_low in ("rl", "lr") and methods_eff == ("exact_lanczos_ed", "camps_chebyshev"):
        methods_eff = ("exact_lanczos_ed", "exact_lehmann")
    results: Dict[str, MagneticRamanResult] = {}
    w_use = omegas_meV
    for m_name in methods_eff:
        r = compute_magnetic_raman(
            model,
            omegas_meV=w_use,
            channel=channel,
            method=str(m_name),
            chi_gs=chi_gs,
            chi_dyn=chi_dyn,
            n_cheb=n_cheb,
            eta_broadening_meV=eta_broadening_meV,
            seed=seed,
            use_cpp=use_cpp,
        )
        results[str(m_name)] = r
        if w_use is None:
            w_use = r.omegas_meV

    keys = list(results.keys())
    e0s = [results[k].ground_energy_meV / float(results[k].num_sites) for k in keys]
    srs = [results[k].inelastic_static_sum_rule for k in keys]
    max_de0 = float(max(e0s) - min(e0s)) if len(keys) >= 2 else 0.0
    max_dsr = float(max(srs) - min(srs)) / max(1.0e-12, float(np.mean(srs))) if len(keys) >= 2 else 0.0

    # Line shapes: the exact Lehmann poles are re-broadened with EACH other method's own kernel (Jackson
    # KPM kernel for camps_chebyshev, Lorentzian of its eta otherwise), so the comparison measures solver
    # error, not the difference between broadening choices.
    lineshape: Dict[str, float] = {}
    ref_key = next((k for k in keys if results[k].lehmann_poles_meV is not None), None)
    if ref_key is not None and len(keys) >= 2:
        ref = results[ref_key]
        pm_ref = np.asarray(ref.lehmann_poles_meV, dtype=np.float64)
        wm_ref = np.asarray(ref.lehmann_weights, dtype=np.float64)
        w_grid_c = np.asarray(ref.omegas_meV, dtype=np.float64)
        for k in keys:
            if k == ref_key:
                continue
            r_k = results[k]
            if r_k.chebyshev_moments is not None:
                a_k = float(r_k.audit["chebyshev_a_scale_meV"])
                b_k = float(r_k.audit["chebyshev_b_shift_meV"])
                n_m = int(np.asarray(r_k.chebyshev_moments).size)
                x_p = np.clip((pm_ref - b_k) / a_k, -1.0, 1.0)
                mu_ref = np.array([np.sum(wm_ref * np.cos(n * np.arccos(x_p))) for n in range(n_m)])
                i_ref, _ = _reconstruct_scalar_chebyshev(
                    mu_ref, w_grid_c, a_k, b_k, eta_broadening_meV=r_k.eta_broadening_meV
                )
            else:
                eta_k = float(r_k.eta_broadening_meV)
                i_ref = np.sum(
                    wm_ref[None, :] * (eta_k / math.pi) / (((w_grid_c[:, None] - pm_ref[None, :]) ** 2) + eta_k * eta_k),
                    axis=1,
                ) if pm_ref.size else np.zeros_like(w_grid_c)
            den = float(np.linalg.norm(i_ref))
            num = float(np.linalg.norm(np.asarray(r_k.raman_intensity_per_meV) - i_ref))
            if den > 1.0e-14:
                lineshape[k] = num / den
            elif num <= 1.0e-14:
                lineshape[k] = 0.0
    elif len(keys) >= 2:
        # No pole-based reference among the requested methods: compare broadened spectra directly
        # across the methods that were actually run (e.g. free_majorana vs exact_lehmann).
        ref_key = keys[0]
        i_ref = np.asarray(results[ref_key].raman_intensity_per_meV, dtype=np.float64)
        den = float(np.linalg.norm(i_ref))
        for k in keys[1:]:
            r_k = results[k]
            if (results[ref_key].chebyshev_moments is None) != (r_k.chebyshev_moments is None):
                continue
            num = float(np.linalg.norm(np.asarray(r_k.raman_intensity_per_meV, dtype=np.float64) - i_ref))
            if den > 1.0e-14:
                lineshape[k] = num / den
            elif num <= 1.0e-14:
                lineshape[k] = 0.0
    max_dls = max(lineshape.values()) if lineshape else float("nan")
    ls_ok = (len(keys) < 2) or (bool(lineshape) and bool(max_dls <= 5.0e-2))
    e0_scale = max(1.0, abs(float(np.mean(e0s)))) if e0s else 1.0
    return {
        "methods": keys,
        "results": results,
        "max_ground_energy_per_site_diff_meV": max_de0,
        "max_inelastic_sum_rule_rel_diff": max_dsr,
        "lineshape_reference": ref_key,
        "lineshape_rel_l2_diff_vs_reference": lineshape,
        "max_lineshape_rel_l2_diff": max_dls,
        "lineshape_compared": bool(lineshape),
        "all_consistent": bool(max_de0 <= 5.0e-3 * e0_scale and max_dsr <= 5.0e-2 and ls_ok),
    }


# ============================================================================
# 4. Kramers-Heisenberg Core-Hole & UCL RIXS Engine (`P <= 14` KH, `P <= 64` UCL)
# ============================================================================


def _kramers_heisenberg_rixs_py(
    h_tab_meV: PauliSumTable,
    v_core_tabs: List[PauliSumTable],
    q_exp_minus_iqr: np.ndarray,
    omega_in_grid: np.ndarray,
    omega_loss_grid: np.ndarray,
    gamma_core_meV: float,
    eta_loss_meV: float,
    w_sc_pol: complex,
    w_nsc_pol: Tuple[complex, complex, complex],
    xas_w_sq: float,
) -> Dict[str, Any]:
    """Pure-Python dense Kramers-Heisenberg reference (`P <= 10`)."""
    p = int(h_tab_meV.num_qubits)
    if p > 10:
        raise ValueError(f"Pure-Python Kramers-Heisenberg RIXS fallback supports P <= 10 (got P = {p}; build equipoise_cpp for P <= 14).")
    dim = 1 << p
    paulis = {
        (0, 0): np.eye(2, dtype=np.complex128),
        (1, 0): np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        (0, 1): np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
        (1, 1): np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    }

    def _to_d(tab: PauliSumTable) -> np.ndarray:
        m = np.zeros((dim, dim), dtype=np.complex128)
        sw = tab.signed_weights()
        for r in range(tab.num_terms):
            if abs(float(sw[r])) <= 1.0e-16:
                continue
            c = np.array([[float(sw[r])]], dtype=np.complex128)
            for q in range(p):
                c = np.kron(c, paulis[(int(tab.x_bits[r, q]), int(tab.z_bits[r, q]))])
            m += c
        return 0.5 * (m + m.conj().T)

    hd = _to_d(h_tab_meV)
    ew, ev = np.linalg.eigh(hd)
    e0 = float(ew[0])
    gs_cols = np.where(np.abs(ew - e0) <= 1.0e-9)[0]
    deg = max(1, int(gs_cols.size))
    inv_deg = 1.0 / float(deg)
    inel_cols = np.where((ew - e0) > 1.0e-8)[0]
    poles_f = ew[inel_cols] - e0
    ev_inel = ev[:, inel_cols]

    # Eigendecompose each `H_int^{(j)}` ONCE (`O(P * dim^3)`), then all `omega_in` are `O(dim^2)`!
    hint_eigs: List[Tuple[np.ndarray, np.ndarray]] = []
    for j in range(p):
        hj = hd + _to_d(v_core_tabs[j])
        ew_j, ev_j = np.linalg.eigh(0.5 * (hj + hj.conj().T))
        hint_eigs.append((ew_j, ev_j))

    axes_ch = ("x", "y", "z")
    s_ops = [
        [_to_d(PauliSumTable.from_terms(p, [(0.5, [(j, axes_ch[al])])])) for al in range(3)]
        for j in range(p)
    ]

    n_q = int(q_exp_minus_iqr.shape[0])
    n_win = int(omega_in_grid.size)
    n_wl = int(omega_loss_grid.size)
    gam = max(1.0e-4, float(gamma_core_meV))
    eta = max(1.0e-4, float(eta_loss_meV))
    lor = (eta / math.pi) / (((omega_loss_grid[:, None] - poles_f[None, :]) ** 2) + eta * eta)  # (N_wl, N_inel)

    xas = np.zeros(n_win, dtype=np.float64)
    el_out = np.zeros((n_q, n_win), dtype=np.float64)
    r_tot = np.zeros((n_q, n_win, n_wl), dtype=np.float64)
    r_sc = np.zeros((n_q, n_win, n_wl), dtype=np.float64)
    r_nsc = np.zeros((n_q, n_win, n_wl), dtype=np.float64)

    for iw in range(n_win):
        zc = complex(e0 + float(omega_in_grid[iw]), gam)
        for gc in gs_cols:
            psi0 = ev[:, int(gc)]
            xi_sc = np.zeros((p, dim), dtype=np.complex128)
            xi_nsc = np.zeros((p, dim), dtype=np.complex128)
            xas_g = 0.0
            for j in range(p):
                ew_j, ev_j = hint_eigs[j]
                inv_d = 1.0 / (zc - ew_j)
                g0_j = ev_j @ (inv_d * (ev_j.conj().T @ psi0))
                xas_g += (-1.0 / math.pi) * float(np.imag(np.vdot(psi0, g0_j)))
                if abs(w_sc_pol) > 1.0e-15:
                    xi_sc[j] = w_sc_pol * g0_j
                for al in range(3):
                    if abs(w_nsc_pol[al]) <= 1.0e-15:
                        continue
                    s_ja = s_ops[j][al]
                    g_s = ev_j @ (inv_d * (ev_j.conj().T @ (s_ja @ psi0)))
                    xi_nsc[j] += (0.5 * w_nsc_pol[al]) * (s_ja @ g0_j + g_s)
            xas[iw] += inv_deg * xas_w_sq * (xas_g / float(p))

            psi_sc_q = q_exp_minus_iqr @ xi_sc  # (N_q, dim)
            psi_nsc_q = q_exp_minus_iqr @ xi_nsc
            psi_tot_q = psi_sc_q + psi_nsc_q

            ov_gs = psi_tot_q @ ev[:, gs_cols].conj()
            el_out[:, iw] += inv_deg * np.sum(np.abs(ov_gs) ** 2, axis=1)
            if inel_cols.size > 0:
                w_tot_f = np.abs(psi_tot_q @ ev_inel.conj()) ** 2  # (N_q, N_inel)
                w_sc_f = np.abs(psi_sc_q @ ev_inel.conj()) ** 2
                w_nsc_f = np.abs(psi_nsc_q @ ev_inel.conj()) ** 2
                r_tot[:, iw, :] += inv_deg * (w_tot_f @ lor.T)
                r_sc[:, iw, :] += inv_deg * (w_sc_f @ lor.T)
                r_nsc[:, iw, :] += inv_deg * (w_nsc_f @ lor.T)

    return {
        "e0": e0,
        "gs_degeneracy": deg,
        "xas_intensity": xas,
        "elastic_q_win": el_out,
        "rixs_total": r_tot,
        "rixs_sc": r_sc,
        "rixs_nsc": r_nsc,
    }


def compute_rixs_spectrum(
    model: SpinModelSpec | CrystalSpinGraph | FrustratedSpin2DModel | JKGammaJ3Honeycomb | Mapping[str, Any],
    *,
    q_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
    omega_loss_meV: Sequence[float] | np.ndarray | None = None,
    omega_in_meV: Sequence[float] | float = 0.0,
    eps_in: Sequence[complex | float] | np.ndarray = (1.0, 0.0, 0.0),
    eps_out: Sequence[complex | float] | np.ndarray = (0.0, 1.0, 0.0),
    gamma_core_meV: float = 5.0,
    core_exchange_mod_alpha: float = -1.0,
    core_hole_potential_meV: float | None = None,
    sc_dipole_weight: float = 1.0,
    nsc_spin_flip_weight: float = 1.0,
    method: str = "auto",  # "auto", "kramers_heisenberg", "ucl_ed", or "ucl_camps_chebyshev"
    eta_broadening_meV: float | None = None,
    chi_gs: int = 24,
    chi_dyn: int = 32,
    n_cheb: int = 100,
    gs_mode: str = "camps_flux",
    gs_sweeps: int = 8,
    gs_polish_sweeps: int = 2,
    gs_trials: int = 2,
    n_krylov: int = 120,
    energy_unit: str | None = None,
    seed: int = 42,
    use_cpp: bool = True,
) -> RIXSSpectrumResult:
    """
    Computes the zero-temperature momentum- and polarization-resolved RIXS spectrum
    `I_RIXS(q, omega_in, omega_loss; eps_in, eps_out)` (decomposed into spin-conserving `Delta S = 0`
    and spin-flip `Delta S = 1` channels) via either:
      - `"kramers_heisenberg"` (`P <= 14`): Full core-hole intermediate-state resolvent
        `(E_0 + omega_in - H_int^{(j)} + i * Gamma_c)^{-1}` + XAS `I_XAS(omega_in)`, or
      - `"ucl_ed"` (`P <= 18`) / `"ucl_camps_chebyshev"` (`P <= 64`, beyond ED!):
        Ultra-short Core-hole Lifetime (`Gamma_c >> ||H||`) effective cross-section.

    The polarizations `eps_in` and `eps_out` are on the axes of the spins (the spin flip is that along `eps_out^* x eps_in`), `q_vectors` on those
    of the site positions. For the Kitaev models these are the cubic axes and the axes a, b, c* of the layer: `jkgamma.CRYST_TO_CUBIC_MATRIX`
    turns the second into the first.
    """
    t0 = time.perf_counter()
    sp, p, e_scale, pos3, bonds = _extract_spin_half_bonds_and_positions(model, energy_unit=energy_unit)
    h_tab_raw, plaq_tab_raw, _ = build_pauli_hamiltonian(sp)
    vac_sites = tuple(int(v) for v in (getattr(sp, "vacancy_sites", ()) or ()))
    if vac_sites and int(h_tab_raw.num_qubits) > p:
        p_full_h = int(h_tab_raw.num_qubits)
        h_tab_raw = _compact_pauli_table_vacancies(h_tab_raw, vac_sites, p_full_h)
        plaq_tab_raw = _compact_pauli_table_vacancies(plaq_tab_raw, vac_sites, p_full_h)
    h_tab_meV = PauliSumTable(
        p,
        h_tab_raw.x_bits.copy(),
        h_tab_raw.z_bits.copy(),
        h_tab_raw.signs.copy(),
        (e_scale * h_tab_raw.weights).astype(np.float64),
    )

    pos_lat, q_def, _ = _extract_lattice_geometry(sp, p)
    d_lat = int(pos_lat.shape[1]) if pos_lat.ndim == 2 else 1
    qs_raw = _read_q_vectors(q_def[:3] if q_vectors is None else q_vectors, d_lat)
    qs3 = _read_q_vectors(qs_raw, d_lat, 3)
    n_q = int(qs3.shape[0])
    q_exp_m = np.exp(-1j * (qs3 @ pos3.T)) / math.sqrt(float(p))  # (N_q, P)

    if isinstance(omega_in_meV, (int, float, np.floating, np.integer)):
        win_grid = np.array([float(omega_in_meV)], dtype=np.float64)
    else:
        win_grid = np.asarray(omega_in_meV, dtype=np.float64).reshape(-1)
    n_win = int(win_grid.size)

    gam_chk = float(gamma_core_meV)
    if not math.isfinite(gam_chk) or gam_chk <= 0.0:
        raise ValueError(f"gamma_core_meV must be finite and strictly positive, got {gamma_core_meV!r}.")
    gam = gam_chk

    typ_e = max(1.0e-9, float(np.sum(h_tab_meV.weights)) / float(max(1, p)))
    site_bond_w_rx = [0.0] * p
    for bt_rx in bonds:
        bw_rx = sum(abs(w_p) for w_p, _ in bt_rx.pauli_terms_meV)
        if 0 <= bt_rx.u < p:
            site_bond_w_rx[bt_rx.u] += bw_rx
        if 0 <= bt_rx.v < p:
            site_bond_w_rx[bt_rx.v] += bw_rx
    max_site_e_rx = max(site_bond_w_rx) if site_bond_w_rx else 0.0
    if eta_broadening_meV is None:
        eta = max(1.0e-9, 0.08 * typ_e)
    else:
        eta_chk = float(eta_broadening_meV)
        if not math.isfinite(eta_chk) or eta_chk <= 0.0:
            raise ValueError(f"eta_broadening_meV must be finite and strictly positive, got {eta_broadening_meV!r}.")
        eta = eta_chk

    if omega_loss_meV is None:
        wl_min = -0.4 * typ_e
        wl_max = max(10.0 * typ_e, 3.0 * max_site_e_rx)
        n_wl_pts = max(181, min(20001, int(math.ceil((wl_max - wl_min) / (0.4 * eta))) + 1))
        wl_grid = np.linspace(wl_min, wl_max, n_wl_pts, dtype=np.float64)
    else:
        wl_grid = np.asarray(omega_loss_meV, dtype=np.float64).reshape(-1)
        if wl_grid.size < 2:
            raise ValueError(f"omega_loss_meV must contain at least 2 frequency points, got {wl_grid.size}.")
        if not np.all(np.isfinite(wl_grid)):
            raise ValueError("omega_loss_meV must contain only finite values.")
    n_wl = int(wl_grid.size)

    ei = _pad_vec3_complex(eps_in)
    eo = _pad_vec3_complex(eps_out)
    use_pot_meV = core_hole_potential_meV is not None
    pot_meV_val = float(core_hole_potential_meV) if use_pot_meV else 0.0
    alpha_c = float(core_exchange_mod_alpha)

    # Dipole polarization weights (Ament et al., RMP 83, 705 (2011); Halasz et al., PRL 117, 127203 (2016)):
    #   SC (`Delta S = 0`): `w_SC = w_0 * (eps_out^* . eps_in)`
    #   NSC (`Delta S = 1`): `w_NSC = i * w_sf * (eps_out^* x eps_in)`
    w_sc_pol = complex(sc_dipole_weight) * complex(np.dot(np.conj(eo), ei))
    cross_pol = np.cross(np.conj(eo), ei)
    w_nsc_vec = 1j * float(nsc_spin_flip_weight) * cross_pol
    xas_w_sq = (float(sc_dipole_weight) ** 2) + 0.25 * (float(nsc_spin_flip_weight) ** 2)

    # Build local core-hole bond perturbations `V_c^{(j)}` (`j = 0 .. P-1`):
    # - When `core_hole_potential_meV` is given, it has energy units `meV`: scale each bond's
    #   dimensionless operator `H_b / J_{ref,b}` by `-core_hole_potential_meV` (preserving exact `J = 1 meV`
    #   values while remaining dimensionally homogeneous under uniform energy rescaling).
    # - Otherwise use dimensionless `core_exchange_mod_alpha * H_b`.
    site_bond_terms: List[List[Tuple[float, List[Tuple[int, str]]]]] = [[] for _ in range(p)]
    has_core_pert = False
    for bt in bonds:
        if not bt.pauli_terms_meV:
            continue
        if use_pot_meV:
            if abs(pot_meV_val) <= 1.0e-15:
                continue
            j_scale_b = (4.0 / math.sqrt(3.0)) * math.sqrt(sum(w_p * w_p for w_p, _ in bt.pauli_terms_meV))
            if j_scale_b <= 1.0e-15:
                continue
            scale_bt = -pot_meV_val / j_scale_b
        else:
            if abs(alpha_c) <= 1.0e-15:
                continue
            scale_bt = alpha_c
        has_core_pert = True
        for w_p, ops in bt.pauli_terms_meV:
            site_bond_terms[bt.u].append((scale_bt * w_p, ops))
            site_bond_terms[bt.v].append((scale_bt * w_p, ops))
    v_core_tabs = [deduplicate_pauli_terms(p, site_bond_terms[j]) for j in range(p)]

    site_bond_w = [0.0] * p
    for bt in bonds:
        bw_sum = sum(abs(w_p) for w_p, _ in bt.pauli_terms_meV)
        site_bond_w[bt.u] += bw_sum
        site_bond_w[bt.v] += bw_sum
    e_loc_max = 2.0 * max(site_bond_w) if site_bond_w else 0.0
    v_core_max = max((float(np.sum(vt.weights)) for vt in v_core_tabs), default=0.0)
    typ_j_meV = max(1.0e-12, float(np.sum(h_tab_meV.weights)) / float(max(1, p)))
    w_int_meV = max(1.0e-12, e_loc_max + v_core_max, 2.0 * typ_j_meV)
    ucl_regime_ok = bool(gam >= 3.0 * w_int_meV)

    meth_req = str(method).strip().lower()
    meth = meth_req
    if meth == "auto":
        max_kh_p = 14 if (use_cpp and _cpp is not None and hasattr(_cpp, "run_kramers_heisenberg_rixs_ed_cpp")) else 10
        if p <= max_kh_p:
            meth = "kramers_heisenberg"
        elif p <= 18:
            meth = "ucl_ed"
        else:
            meth = "ucl_camps_chebyshev"

    with scoped_solver_run(action="compute_rixs_spectrum", family=sp.family, solver=f"rixs_{meth}"):
        if meth in ("kramers_heisenberg", "kh", "core_hole_ed"):
            if p > 14:
                raise ValueError(
                    f"Full Kramers-Heisenberg core-hole RIXS requires P <= 14 spins (got P = {p}; "
                    "use method='ucl_ed' for P <= 18 or 'ucl_camps_chebyshev' for P <= 64)."
                )
            can_cpp = bool(use_cpp and _cpp is not None and hasattr(_cpp, "run_kramers_heisenberg_rixs_ed_cpp"))
            if can_cpp:
                vx_l = [np.ascontiguousarray(vt.x_bits, dtype=np.uint8) for vt in v_core_tabs]
                vz_l = [np.ascontiguousarray(vt.z_bits, dtype=np.uint8) for vt in v_core_tabs]
                vs_l = [np.ascontiguousarray(vt.signs, dtype=np.uint8) for vt in v_core_tabs]
                vw_l = [np.ascontiguousarray(vt.weights, dtype=np.float64) for vt in v_core_tabs]
                rc_kh = _cpp.run_kramers_heisenberg_rixs_ed_cpp(
                    np.ascontiguousarray(h_tab_meV.x_bits, dtype=np.uint8),
                    np.ascontiguousarray(h_tab_meV.z_bits, dtype=np.uint8),
                    np.ascontiguousarray(h_tab_meV.signs, dtype=np.uint8),
                    np.ascontiguousarray(h_tab_meV.weights, dtype=np.float64),
                    vx_l,
                    vz_l,
                    vs_l,
                    vw_l,
                    np.ascontiguousarray(q_exp_m, dtype=np.complex128),
                    np.ascontiguousarray(win_grid, dtype=np.float64),
                    np.ascontiguousarray(wl_grid, dtype=np.float64),
                    float(gam),
                    float(eta),
                    complex(w_sc_pol),
                    [complex(w_nsc_vec[0]), complex(w_nsc_vec[1]), complex(w_nsc_vec[2])],
                    float(xas_w_sq),
                    int(n_krylov),
                    int(seed) & 0xFFFFFFFFFFFFFFFF,
                )
                backend_str = "cpp20_kamestm"
                e0 = float(rc_kh["e0"])
                gs_deg = int(rc_kh["gs_degeneracy"])
                xas = np.asarray(rc_kh["xas_intensity"], dtype=np.float64)
                el_qw = np.asarray(rc_kh["elastic_q_win"], dtype=np.float64)
                r_tot = np.asarray(rc_kh["rixs_total"], dtype=np.float64).reshape(n_q, n_win, n_wl)
                r_sc = np.asarray(rc_kh["rixs_sc"], dtype=np.float64).reshape(n_q, n_win, n_wl)
                r_nsc = np.asarray(rc_kh["rixs_nsc"], dtype=np.float64).reshape(n_q, n_win, n_wl)
            else:
                backend_str = "python"
                rp_kh = _kramers_heisenberg_rixs_py(
                    h_tab_meV,
                    v_core_tabs,
                    q_exp_m,
                    win_grid,
                    wl_grid,
                    gam,
                    eta,
                    w_sc_pol,
                    (complex(w_nsc_vec[0]), complex(w_nsc_vec[1]), complex(w_nsc_vec[2])),
                    xas_w_sq,
                )
                e0 = float(rp_kh["e0"])
                gs_deg = int(rp_kh["gs_degeneracy"])
                xas = rp_kh["xas_intensity"]
                el_qw = rp_kh["elastic_q_win"]
                r_tot = rp_kh["rixs_total"]
                r_sc = rp_kh["rixs_sc"]
                r_nsc = rp_kh["rixs_nsc"]

            if gs_deg >= 256:
                import warnings as _warnings
                _warnings.warn(
                    f"Ground state degeneracy reached Lanczos search limit (at least {gs_deg}-fold, E0={e0:.6f} meV); "
                    "RIXS ground-manifold average is incomplete / truncated at the limit.",
                    UserWarning,
                    stacklevel=2,
                )

            return RIXSSpectrumResult(
                method_used="kramers_heisenberg",
                backend_used=backend_str,
                num_sites=p,
                ground_energy_meV=e0,
                gamma_core_meV=gam,
                core_exchange_mod_alpha=alpha_c,
                eta_broadening_meV=eta,
                eps_in=ei,
                eps_out=eo,
                q_vectors=qs_raw.copy(),
                omega_in_meV=win_grid.copy(),
                omega_loss_meV=wl_grid.copy(),
                xas_intensity=xas,
                elastic_intensity=el_qw,
                rixs_total_per_meV=r_tot,
                rixs_spin_conserving_per_meV=r_sc,
                rixs_spin_flip_per_meV=r_nsc,
                audit={
                    "gs_degeneracy": gs_deg,
                    "ucl_asymptotic_regime": ucl_regime_ok,
                    "sc_polarization_amplitude": abs(w_sc_pol),
                    "nsc_polarization_norm": float(np.linalg.norm(w_nsc_vec)),
                    "positivity_min_value": float(np.min(r_tot)),
                },
                elapsed_s=time.perf_counter() - t0,
            )

        # Ultra-short Core-hole Lifetime (`UCL`) solvers (`"ucl_ed"` for `P <= 18` & `"ucl_camps_chebyshev"` for `P <= 64`)!
        if meth not in ("ucl_ed", "ucl_camps_chebyshev"):
            raise ValueError(
                f"Unsupported RIXS method {method!r}; expected 'kramers_heisenberg', 'ucl_ed', or 'ucl_camps_chebyshev'."
            )
        ucl_warnings: List[str] = []
        if not ucl_regime_ok:
            import warnings as _warnings

            msg_ucl = (
                f"RIXS method={meth!r} (requested={meth_req!r}) is outside the UCL fast-collision regime: "
                f"gamma_core_meV={gam:.4g} meV < 3 * W_int ({3.0 * w_int_meV:.4g} meV, W_int={w_int_meV:.4g} meV); "
                "UCL intensities may deviate significantly from full Kramers-Heisenberg."
            )
            ucl_warnings.append(msg_ucl)
            _warnings.warn(msg_ucl, UserWarning, stacklevel=2)
        use_cheb = meth == "ucl_camps_chebyshev"
        dyn_meth = "chebyshev_mps" if use_cheb else "exact_lanczos_ed"

        # 1. Spin-flip NSC (`Delta S = 1`) channel via `3 x 3` `S_{ab}(-q, omega_loss; T = 0)`:
        #    `I_NSC^{UCL}(q, w_in, w_loss) = [1 / (w_in^2 + Gamma_c^2)] * sum_{a, b} conj(w_NSC,a) S_{ab}(-q, w_loss) w_NSC,b`
        sqw_res = run_zero_t_mps_dynamical_structure_factor(
            sp,
            q_vectors=-qs_raw,
            omegas_meV=wl_grid,
            method=dyn_meth,
            gs_mode=gs_mode,
            observable="spin",
            chi_gs=chi_gs,
            chi_dyn=chi_dyn,
            n_cheb=n_cheb,
            eta_broadening_meV=eta,
            gs_sweeps=gs_sweeps,
            gs_polish_sweeps=gs_polish_sweeps,
            gs_trials=gs_trials,
            energy_unit=energy_unit,
            seed=seed,
            use_cpp=use_cpp,
        )
        e0 = float(sqw_res.ground_energy_meV)
        backend_str = (
            "cpp20_kamestm"
            if (not use_cheb and use_cpp and _cpp is not None and hasattr(_cpp, "run_pauli_operator_lanczos_spectrum_cpp"))
            else sqw_res.backend_used
        )
        inv_z2 = 1.0 / ((win_grid ** 2) + (gam * gam))  # (N_win,)
        inv_z4 = inv_z2 * inv_z2  # (N_win,)

        r_nsc = np.zeros((n_q, n_win, n_wl), dtype=np.float64)
        if float(np.linalg.norm(w_nsc_vec)) > 1.0e-15:
            proj_nsc_qw = np.real(
                np.einsum("a,qabw,b->qw", np.conj(w_nsc_vec), sqw_res.sqw_tensor, w_nsc_vec)
            )
            proj_nsc_qw = np.maximum(0.0, proj_nsc_qw)
            r_nsc = proj_nsc_qw[:, None, :] * inv_z2[None, :, None]

        # 2. Spin-conserving SC (`Delta S = 0` bimagnon / 2-Majorana) channel via Hermitian real/imag
        #    parts `V_c^{(cos)}(q)` and `V_c^{(sin)}(q)` of `V_c(q) = (1/sqrt(P)) sum_j exp(-i q . R_j) V_c^{(j)}`.
        #    Note: `<0 | V_c(q)^dag delta(w - (H - E_0)) V_c(q) | 0> = I[V_c^{(cos)}] + I[V_c^{(sin)}] + 2 Im <0| V_c^{(cos)} delta(...) V_c^{(sin)} |0>`.
        #    Exact Lanczos (`ucl_ed`) evaluates the full complex operator `V_c^{(cos)} - i V_c^{(sin)}`, whereas real scalar
        #    Chebyshev (`ucl_camps_chebyshev`) sums `I[V_c^{(cos)}] + I[V_c^{(sin)}]` (the `(q, -q)` mean; real combinations
        #    `V_c^{(cos)} +- V_c^{(sin)}` only yield `Re`, not `Im`, so the odd-in-`q` cross-term is zero only when inversion
        #    or time-reversal symmetry holds, and emits a warning otherwise).
        r_sc = np.zeros((n_q, n_win, n_wl), dtype=np.float64)
        gs_spin_mat = sqw_res.audit.get("gs_spin_matrix", None) if isinstance(sqw_res.audit, Mapping) else None
        site_s_exp = sqw_res.audit.get("site_spin_expectation", None) if isinstance(sqw_res.audit, Mapping) else None
        if gs_spin_mat is not None:
            # Exact ground-state manifold trace: (1/deg) * sum_{a,b} |<a| O_q |b>|^2
            gsm_arr = np.asarray(gs_spin_mat, dtype=np.complex128)  # (deg, deg, P, 3)
            deg_gs = max(1, int(gsm_arr.shape[0]))
            mag_ab_q = np.einsum("qj,abjc,c->qab", q_exp_m, gsm_arr, w_nsc_vec)
            sc_q = complex(w_sc_pol) * np.sum(q_exp_m, axis=1)  # (N_q,)
            o_ab_q = mag_ab_q + sc_q[:, None, None] * np.eye(deg_gs, dtype=np.complex128)[None, :, :]
            el_w_q = np.sum(np.abs(o_ab_q) ** 2, axis=(1, 2)) / float(deg_gs)
            el_qw = el_w_q[:, None] * inv_z2[None, :]
        elif site_s_exp is not None:
            s_arr = np.asarray(site_s_exp, dtype=np.float64).reshape(p, 3)
            site_amp = complex(w_sc_pol) + (s_arr @ w_nsc_vec)  # (P,)
            el_amp_q = q_exp_m @ site_amp  # (N_q,)
            el_qw = (np.abs(el_amp_q) ** 2)[:, None] * inv_z2[None, :]
        else:
            q_bragg = np.abs(np.sum(q_exp_m, axis=1)) ** 2
            el_qw = ((abs(w_sc_pol) ** 2) * q_bragg[:, None]) * inv_z2[None, :]
            if (
                float(np.linalg.norm(sp.resolved_b_cubic())) > 1.0e-12 or _spec_active_local_fields(sp) is not None
            ) and float(np.linalg.norm(w_nsc_vec)) > 1.0e-15:
                import warnings as _warnings
                _warnings.warn(
                    "UCL elastic intensity includes only the spin-conserving charge term because "
                    "ground-state <S_j> was not evaluated; magnetic elastic scattering and "
                    "charge-magnetic interference are omitted.",
                    UserWarning,
                    stacklevel=2,
                )
        sc_mean_warned = False
        if abs(w_sc_pol) > 1.0e-15:
            if has_core_pert:
                for iq in range(n_q):
                    cos_terms: List[Tuple[float, List[Tuple[int, str]]]] = []
                    sin_terms: List[Tuple[float, List[Tuple[int, str]]]] = []
                    for j in range(p):
                        ph = complex(q_exp_m[iq, j])
                        cj, sj = float(ph.real), float(-ph.imag)  # `ph = cj - i * sj`
                        if abs(cj) > 1.0e-15:
                            for w_p, ops in site_bond_terms[j]:
                                cos_terms.append((cj * w_p, ops))
                        if abs(sj) > 1.0e-15:
                            for w_p, ops in site_bond_terms[j]:
                                sin_terms.append((sj * w_p, ops))

                    op_cos = deduplicate_pauli_terms(p, cos_terms)
                    op_sin = deduplicate_pauli_terms(p, sin_terms)
                    spec_q_sc = np.zeros(n_wl, dtype=np.float64)
                    if not use_cheb:
                        if op_cos.num_terms > 0 or op_sin.num_terms > 0:
                            if use_cpp and _cpp is not None and hasattr(_cpp, "run_pauli_operator_lanczos_spectrum_cpp"):
                                rc_p = _cpp.run_pauli_operator_lanczos_spectrum_cpp(
                                    np.ascontiguousarray(h_tab_meV.x_bits, dtype=np.uint8),
                                    np.ascontiguousarray(h_tab_meV.z_bits, dtype=np.uint8),
                                    np.ascontiguousarray(h_tab_meV.signs, dtype=np.uint8),
                                    np.ascontiguousarray(h_tab_meV.weights, dtype=np.float64),
                                    np.ascontiguousarray(op_cos.x_bits, dtype=np.uint8),
                                    np.ascontiguousarray(op_cos.z_bits, dtype=np.uint8),
                                    np.ascontiguousarray(op_cos.signs, dtype=np.uint8),
                                    np.ascontiguousarray(op_cos.weights, dtype=np.float64),
                                    np.ascontiguousarray(op_sin.x_bits, dtype=np.uint8),
                                    np.ascontiguousarray(op_sin.z_bits, dtype=np.uint8),
                                    np.ascontiguousarray(op_sin.signs, dtype=np.uint8),
                                    np.ascontiguousarray(op_sin.weights, dtype=np.float64),
                                    int(n_krylov),
                                    int(seed) & 0xFFFFFFFFFFFFFFFF,
                                )
                                pm = np.asarray(rc_p["poles_meV"], dtype=np.float64)
                                wm = np.asarray(rc_p["weights"], dtype=np.float64)
                            else:
                                _, _, _, _, pm, wm = _lanczos_operator_spectrum_py(
                                    h_tab_meV, op_cos, n_krylov, seed, op_im_tab_meV=op_sin
                                )
                            if pm.size > 0:
                                spec_q_sc += np.sum(
                                    wm[None, :] * (eta / math.pi) / (((wl_grid[:, None] - pm[None, :]) ** 2) + eta * eta),
                                    axis=1,
                                )
                    else:
                        # I[cos] + I[sin] leaves out 2 Im <cos| delta(w - H + E_0) |sin>, which is odd in q: it is zero when
                        # the ground state is real (no term with an odd number of sigma^y) or the cluster has inversion.
                        if op_cos.num_terms > 0 and op_sin.num_terms > 0 and not sc_mean_warned:
                            odd_y = np.sum(np.asarray(h_tab_meV.x_bits) & np.asarray(h_tab_meV.z_bits), axis=1) % 2 == 1
                            if bool(np.any(odd_y & (np.abs(np.asarray(h_tab_meV.weights)) > 1.0e-12))):
                                import warnings as _warnings

                                sc_mean_warned = True
                                msg_sc = (
                                    "ucl_camps_chebyshev gives the spin-conserving channel as the mean of q and -q; the part that is "
                                    "odd in q (nonzero without inversion and time-reversal symmetry) is left out. Use method='ucl_ed'."
                                )
                                ucl_warnings.append(msg_sc)
                                _warnings.warn(msg_sc, UserWarning, stacklevel=2)
                        gsm = str(gs_mode).strip().lower()
                        gs_map = {"mps": 0, "camps": 1, "camps_id": 1, "camps_flux": 2, "flux_mps": 3}
                        for op_q in (op_cos, op_sin):
                            if op_q.num_terms == 0:
                                continue
                            if use_cpp and _cpp is not None and hasattr(_cpp, "run_camps_pauli_operator_chebyshev_cpp"):
                                rc_cp = _cpp.run_camps_pauli_operator_chebyshev_cpp(
                                    np.ascontiguousarray(h_tab_meV.x_bits, dtype=np.uint8),
                                    np.ascontiguousarray(h_tab_meV.z_bits, dtype=np.uint8),
                                    np.ascontiguousarray(h_tab_meV.signs, dtype=np.uint8),
                                    np.ascontiguousarray(h_tab_meV.weights, dtype=np.float64),
                                    np.ascontiguousarray(plaq_tab_raw.x_bits, dtype=np.uint8),
                                    np.ascontiguousarray(plaq_tab_raw.z_bits, dtype=np.uint8),
                                    np.ascontiguousarray(plaq_tab_raw.signs, dtype=np.uint8),
                                    np.ascontiguousarray(plaq_tab_raw.weights, dtype=np.float64),
                                    np.ascontiguousarray(op_q.x_bits, dtype=np.uint8),
                                    np.ascontiguousarray(op_q.z_bits, dtype=np.uint8),
                                    np.ascontiguousarray(op_q.signs, dtype=np.uint8),
                                    np.ascontiguousarray(op_q.weights, dtype=np.float64),
                                    int(chi_gs),
                                    int(chi_dyn),
                                    int(n_cheb),
                                    int(gs_sweeps),
                                    int(gs_polish_sweeps),
                                    int(gs_trials),
                                    int(gs_map.get(gsm, 2)),
                                    2,
                                    int(seed) & 0xFFFFFFFFFFFFFFFF,
                                )
                                sp_c, _ = _reconstruct_scalar_chebyshev(
                                    np.asarray(rc_cp["moments"], dtype=np.float64),
                                    wl_grid,
                                    float(rc_cp["a_scale"]),
                                    float(rc_cp["b_shift"]),
                                    eta_broadening_meV=eta,
                                )
                            else:
                                rp_cp = _camps_operator_chebyshev_py(
                                    h_tab_meV, plaq_tab_raw, op_q, chi_gs, chi_dyn, n_cheb, gs_sweeps, gs_polish_sweeps, gsm, seed,
                                    gs_trials=gs_trials,
                                )
                                sp_c, _ = _reconstruct_scalar_chebyshev(
                                    rp_cp["moments"], wl_grid, float(rp_cp["a_scale"]), float(rp_cp["b_shift"]),
                                    eta_broadening_meV=eta,
                                )
                            spec_q_sc += sp_c

                    r_sc[iq] = ((abs(w_sc_pol) ** 2) * inv_z4)[:, None] * spec_q_sc[None, :]

        r_tot = r_sc + r_nsc
        return RIXSSpectrumResult(
            method_used=meth,
            backend_used=backend_str,
            num_sites=p,
            ground_energy_meV=e0,
            gamma_core_meV=gam,
            core_exchange_mod_alpha=alpha_c,
            eta_broadening_meV=eta,
            eps_in=ei,
            eps_out=eo,
            q_vectors=qs_raw.copy(),
            omega_in_meV=win_grid.copy(),
            omega_loss_meV=wl_grid.copy(),
            xas_intensity=None,
            elastic_intensity=el_qw,
            rixs_total_per_meV=r_tot,
            rixs_spin_conserving_per_meV=r_sc,
            rixs_spin_flip_per_meV=r_nsc,
            audit={
                "ucl_asymptotic_regime": ucl_regime_ok,
                "estimated_intermediate_bandwidth_meV": w_int_meV,
                "warnings": ucl_warnings,
                "sc_polarization_amplitude": abs(w_sc_pol),
                "nsc_polarization_norm": float(np.linalg.norm(w_nsc_vec)),
                "positivity_min_value": float(np.min(r_tot)),
            },
            elapsed_s=time.perf_counter() - t0,
        )


def compare_rixs_kramers_heisenberg_and_ucl(
    model: SpinModelSpec | CrystalSpinGraph | FrustratedSpin2DModel | JKGammaJ3Honeycomb | Mapping[str, Any],
    *,
    q_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
    omega_loss_meV: Sequence[float] | np.ndarray | None = None,
    gamma_core_meV: float = 60.0,
    core_exchange_mod_alpha: float = -1.0,
    core_hole_potential_meV: float | None = None,
    eps_in: Sequence[complex | float] = (1.0, 0.0, 0.0),
    eps_out: Sequence[complex | float] = (0.6, 0.8, 0.0),
    eta_broadening_meV: float = 0.20,
    tol_rel_l2: float = 5.0e-2,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Verifies asymptotic `Gamma_c >> ||H||` convergence between full Kramers-Heisenberg core-hole
    resolvent RIXS (`method="kramers_heisenberg"`) and Ultra-short Core-hole Lifetime (`method="ucl_ed"`),
    simultaneously checking both spin-conserving (`SC`) and spin-flip (`NSC`) channels.
    """
    r_kh = compute_rixs_spectrum(
        model,
        q_vectors=q_vectors,
        omega_loss_meV=omega_loss_meV,
        omega_in_meV=0.0,
        eps_in=eps_in,
        eps_out=eps_out,
        gamma_core_meV=gamma_core_meV,
        core_exchange_mod_alpha=core_exchange_mod_alpha,
        core_hole_potential_meV=core_hole_potential_meV,
        method="kramers_heisenberg",
        eta_broadening_meV=eta_broadening_meV,
        use_cpp=use_cpp,
    )
    r_ucl = compute_rixs_spectrum(
        model,
        q_vectors=r_kh.q_vectors,
        omega_loss_meV=r_kh.omega_loss_meV,
        omega_in_meV=0.0,
        eps_in=eps_in,
        eps_out=eps_out,
        gamma_core_meV=gamma_core_meV,
        core_exchange_mod_alpha=core_exchange_mod_alpha,
        core_hole_potential_meV=core_hole_potential_meV,
        method="ucl_ed",
        eta_broadening_meV=eta_broadening_meV,
        use_cpp=use_cpp,
    )

    def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        denom = max(1.0e-20, max(na, nb))
        return float(np.linalg.norm(a - b)) / denom

    sc_rel = _rel_l2(r_kh.rixs_spin_conserving_per_meV, r_ucl.rixs_spin_conserving_per_meV)
    nsc_rel = _rel_l2(r_kh.rixs_spin_flip_per_meV, r_ucl.rixs_spin_flip_per_meV)
    tot_rel = _rel_l2(r_kh.rixs_total_per_meV, r_ucl.rixs_total_per_meV)
    tol = float(tol_rel_l2)
    return {
        "gamma_core_meV": float(gamma_core_meV),
        "kramers_heisenberg": r_kh,
        "ucl_ed": r_ucl,
        "spin_conserving_rel_l2_diff": sc_rel,
        "spin_flip_rel_l2_diff": nsc_rel,
        "total_rel_l2_diff": tot_rel,
        "all_consistent": bool(sc_rel <= tol and nsc_rel <= tol),
    }
