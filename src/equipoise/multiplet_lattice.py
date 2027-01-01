# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Multi-Level CEF Lehmann Response & Multi-Level CEF + Exchange Lattice Expansion
(`equipoise.multiplet_lattice`)
===============================================================================

Strictly separates **non-conserved Crystal-Electric-Field (CEF) excited subspaces**
(`[H_CEF + H_exchange, P_n] != 0`) from conserved quantum-number sectors (`SectorDecomposition`
in `equipoise.sectors`):

1. **Single-Ion Multi-Level CEF Lehmann Response (`single_ion_cef_lehmann_response`)**:
   - Evaluates exact finite-temperature Lehmann dynamical magnetic response `S_{aa}^{CEF}(omega; T)`,
     dissipative susceptibility `chi''_{aa}(omega; T)`, Kubo static susceptibility `chi_{ab}(T)`
     (cleanly split into intra-multiplet Curie + inter-multiplet Van Vleck with zero overlap),
     Schottky specific heat `C_CEF(T)`, entropy `S_CEF(T)`, and discrete inelastic CEF transition
     intensities across all `D_ion` crystal-field eigenstates (`4f^n` and `3d/4d/5d`).

2. **Dual CEF Cutoff Audit (`CEFCutoffAudit` / `audit_cef_projection_cutoff`)**:
   - Audits **both** dimensionless control parameters whenever truncating an ion of dimension
     `D_ion` to `d_keep` states separated from the next CEF state by `Delta_CEF = E_{d_keep} - E_{d_keep - 1}`:
       * Thermal excitation ratio `Delta_CEF / (k_B T_max)` (and discarded thermal population),
       * Quantum exchange-mixing ratio `||H_exchange|| / Delta_CEF`.
   - Recommends the minimal multiplet-complete `d_keep` needed when either temperature or exchange
     mixes/populates higher CEF levels.

3. **`LocalMultipletExpansion` (Multi-Level CEF + Exchange Lattice Hamiltonian)**:
   - Builds an explicit multi-level local Hilbert space of dimension `d_keep` (`2 <= d_keep <= D_ion`,
     never splitting degenerate multiplets) carrying on-site CEF splittings `h_i^{CEF}` and `d_keep^2 x d_keep^2`
     two-site exchange operators `Delta H_{ij}^{ex}` (subtracting bare 1-ion CEF terms per bond so
     on-site CEF is never double-counted across lattice coordination `z`), supporting:
       * 2-ion Fock-space Löwdin / factored 2nd-order Schrieffer-Wolff downfolding (`from_fock_downfolding`)
         for transition-metal `t2g^n` / `d^n` shells,
       * Microscopic angular-momentum / spin bilinear exchange projected onto `V_keep (x) V_keep`
         (`from_angular_momentum_exchange`) for `4f^n` rare-earth and spin-orbit ions where exchange
         directly mixes ground and excited CEF multiplets (`[H, P_n] != 0`).
   - **Zero `chi_VV` Double-Counting Guarantee**:
     * `chi_retained_lattice_emu_per_mol` already includes all intra-kept-multiplet Curie AND
       inter-kept-multiplet (`0 .. d_keep-1`) Van Vleck transitions.
     * `chi_unkept_residual_vv_emu_per_mol` includes **only** transitions between kept states
       `m < d_keep` and unkept states `n >= d_keep` (vanishing identically when `d_keep == D_ion`).
     * Optional single-ion differential thermal correction (`unkept_cef_thermal_mode="single_ion_differential_approx"`)
       is off by default, refused in `strict=True` mode when `||H_exchange|| / Delta_CEF` exceeds
       threshold, subtracts the retained `d_keep`-level single-ion baseline (`Delta F_CEF = F_full - F_retained`),
       and uses `chi_retained_lattice` (never `chi_retained + chi_VV(0)`) so `chi_VV` is never double-counted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .downfolding import (
    _block_krylov_lowest_eigenpairs,
    _build_two_site_sparse_coo,
    _solve_closed_or_open_tm_sector,
    _build_spin_orbital_hopping_matrix,
    _spin_rotation_from_so3,
    build_octahedral_hopping_matrix,
)
from .frames import IdentityFrame
from .lab import _DefaultFloat
from .metts import run_metts_thermodynamics
from .purification import (
    _ExtractedPhysicalHamiltonian,
    _build_general_fsa_mpo,
    _check_one_body_sum_commutes,
    run_purification_thermodynamics,
)
from .sectors import _reorth_lanczos_basis_and_ritz
from .single_ion import (
    ProjectionRefusalError,
    RareEarthJMultipletCEF,
    SingleIonResult,
    StageKind,
    TransitionMetalIonCEF,
    _expm1c,
    _fermion_annihilate_sign_and_state,
    _fermion_create_sign_and_state,
    solve_single_ion,
)
from .spin1 import LocalHilbertSpace
from .stm import scoped_solver_run, stm_check_stopped
from .resonance import get_nuclear_isotope
from .thermo_dynamics import (
    HBAR_MEV_S,
    _EnergyScales,
    _compute_si_moriya_nmr_t1,
    _default_frequencies,
    _Lattice,
    _lattice_of,
    _read_hyperfine_couplings,
    _refuse_two_kinds_of_hyperfine_couplings,
    _Resolution,
    _resolution_of_lines,
    _resolve_hyperfine_site_clusters,
    _project_hermitian_3x3_psd,
    _slow_couplings_of_low_levels,
    _SlowCouplings,
    _Unrelaxed,
    _warn_if_the_broadening_sets_the_rate,
    run_finite_t_spin_dynamics,
)
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    MEV_TO_K,
    MEV_TO_MHZ,
    MUB_MEV_PER_T,
    R_GAS_J_PER_MOL_K,
    energy_to_mev,
)


# ============================================================================
# 1. Multiplet Grouping & Dual CEF Cutoff Audit (Condition D)
# ============================================================================


def group_cef_multiplets(
    energies_meV: Sequence[float] | np.ndarray,
    *,
    degeneracy_tol_meV: float = 1.0e-4,
) -> List[Tuple[int, int, float]]:
    """
    Partitions ascending single-ion energies `energies_meV` (`E_0 = 0`) into degenerate CEF
    multiplets `[(start_idx, end_idx_exclusive, mean_energy_meV), ...]`.
    """
    ev = np.asarray(energies_meV, dtype=np.float64).reshape(-1)
    if ev.size == 0:
        return []
    groups: List[Tuple[int, int, float]] = []
    s = 0
    tol = max(1.0e-9, float(degeneracy_tol_meV))
    for i in range(1, ev.size):
        if float(ev[i] - ev[i - 1]) > tol:
            groups.append((s, i, float(np.mean(ev[s:i]))))
            s = i
    groups.append((s, int(ev.size), float(np.mean(ev[s:]))))
    return groups


def resolve_multiplet_complete_d_keep(
    ion_result: SingleIonResult,
    keep: int | str = "ground_plus_first_excited",
    *,
    energy_window_meV: float | None = None,
    degeneracy_tol_meV: float = 1.0e-4,
    strict: bool = True,
) -> int:
    """
    Resolves `d_keep` (`1 <= d_keep <= ion_result.dim`) while ensuring degenerate CEF multiplets
    are never cut mid-multiplet.
    """
    groups = group_cef_multiplets(ion_result.energies_meV, degeneracy_tol_meV=degeneracy_tol_meV)
    d_full = ion_result.dim

    if energy_window_meV is not None:
        win = float(energy_window_meV)
        d_sel = groups[0][1]
        for _, end_i, e_mean in groups:
            if e_mean <= win + float(degeneracy_tol_meV):
                d_sel = end_i
        return int(d_sel)

    if isinstance(keep, int):
        d_req = int(keep)
    else:
        k_low = str(keep).strip().lower()
        if k_low in ("all", "full", "full_ion"):
            d_req = d_full
        elif k_low in ("ground_plus_first_excited", "lowest_two_multiplets", "two_multiplets"):
            d_req = groups[min(1, len(groups) - 1)][1]
        elif k_low in ("lowest_three_multiplets", "three_multiplets"):
            d_req = groups[min(2, len(groups) - 1)][1]
        elif k_low in ("lowest_multiplet", "ground_multiplet", "lowest_kramers_doublet", "auto"):
            d_req = groups[0][1]
        else:
            raise ValueError(
                f"Unknown keep specification {keep!r}; expected integer d_keep, 'all', "
                f"'ground_plus_first_excited', 'lowest_three_multiplets', or 'lowest_multiplet'."
            )

    if d_req < 1 or d_req > d_full:
        raise ProjectionRefusalError(
            f"Requested d_keep = {d_req} out of valid range [1, {d_full}]."
        )
    if d_req < d_full:
        gap = float(ion_result.energies_meV[d_req] - ion_result.energies_meV[d_req - 1])
        if gap < float(degeneracy_tol_meV):
            msg = (
                f"d_keep = {d_req} cuts across a degenerate CEF multiplet: "
                f"E_{d_req} - E_{d_req - 1} = {gap:.3e} meV < {degeneracy_tol_meV:.1e} meV."
            )
            if strict:
                raise ProjectionRefusalError(msg)
    return d_req


@dataclass
class CEFCutoffAudit:
    """
    Condition D dual audit of a CEF subspace truncation `d_keep <= D_ion`:
      1. `delta_cef_over_kbt_max = Delta_CEF / (k_B T_max)` (thermal occupancy control),
      2. `exchange_over_delta_cef = ||H_exchange|| / Delta_CEF` (quantum exchange-mixing control).
    """

    source_dim: int
    retained_dim: int
    is_full_cef_space: bool
    delta_cef_meV: float  # inf if retained_dim == source_dim
    delta_cef_K: float
    t_max_K: float
    delta_cef_over_kbt_max: float
    kbt_max_over_delta_cef: float
    discarded_single_ion_population_at_tmax: float
    exchange_scale_meV: float
    exchange_over_delta_cef: float
    offdiag_inter_subspace_mixing_ratio: float
    recommended_d_keep: int
    regime: str
    passed_thermal_cutoff: bool
    passed_exchange_cutoff: bool
    passed_guardrail: bool
    warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_dim": self.source_dim,
            "retained_dim": self.retained_dim,
            "is_full_cef_space": self.is_full_cef_space,
            "delta_cef_meV": self.delta_cef_meV,
            "delta_cef_K": self.delta_cef_K,
            "t_max_K": self.t_max_K,
            "delta_cef_over_kbt_max": self.delta_cef_over_kbt_max,
            "kbt_max_over_delta_cef": self.kbt_max_over_delta_cef,
            "discarded_single_ion_population_at_tmax": self.discarded_single_ion_population_at_tmax,
            "exchange_scale_meV": self.exchange_scale_meV,
            "exchange_over_delta_cef": self.exchange_over_delta_cef,
            "offdiag_inter_subspace_mixing_ratio": self.offdiag_inter_subspace_mixing_ratio,
            "recommended_d_keep": self.recommended_d_keep,
            "regime": self.regime,
            "passed_thermal_cutoff": self.passed_thermal_cutoff,
            "passed_exchange_cutoff": self.passed_exchange_cutoff,
            "passed_guardrail": self.passed_guardrail,
            "warnings": list(self.warnings),
        }


def audit_cef_projection_cutoff(
    ion_result: SingleIonResult,
    d_keep: int,
    *,
    temperatures_K: Sequence[float] | np.ndarray = (2.0,),
    exchange_scale_meV: float = 0.0,
    offdiag_mixing_meV: float | None = None,
    min_delta_over_kbt: float = 5.0,  # k_B T_max <= 0.20 * Delta_CEF
    max_exchange_over_delta: float = 0.20,  # ||H_ex|| <= 0.20 * Delta_CEF
    degeneracy_tol_meV: float = 1.0e-4,
) -> CEFCutoffAudit:
    """Evaluates both `Delta_CEF / (k_B T_max)` and `||H_exchange|| / Delta_CEF` (Condition D)."""
    d_full = ion_result.dim
    dk = int(d_keep)
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    t_max = float(np.max(temps)) if temps.size > 0 else 0.0
    kbt_max = KB_MEV_PER_K * max(t_max, 0.0)
    ex_mev = abs(float(exchange_scale_meV))
    ev = ion_result.energies_meV

    if dk >= d_full:
        return CEFCutoffAudit(
            source_dim=d_full,
            retained_dim=d_full,
            is_full_cef_space=True,
            delta_cef_meV=float("inf"),
            delta_cef_K=float("inf"),
            t_max_K=t_max,
            delta_cef_over_kbt_max=float("inf"),
            kbt_max_over_delta_cef=0.0,
            discarded_single_ion_population_at_tmax=0.0,
            exchange_scale_meV=ex_mev,
            exchange_over_delta_cef=0.0,
            offdiag_inter_subspace_mixing_ratio=0.0,
            recommended_d_keep=d_full,
            regime="exact_full_cef",
            passed_thermal_cutoff=True,
            passed_exchange_cutoff=True,
            passed_guardrail=True,
            warnings=(),
        )

    # Gap above the ground level (or top of retained space) to lowest discarded CEF level:
    # Using E_{dk} - E_{dk - 1} measures the actual energetic separation across the cut!
    delta_cut = max(0.0, float(ev[dk] - ev[dk - 1]))
    delta_from_ground = max(delta_cut, float(ev[dk] - ev[0]))
    delta_k = delta_cut * MEV_TO_K

    if kbt_max <= 1.0e-15:
        d_over_kbt = float("inf") if delta_cut > 0.0 else 0.0
        kbt_over_d = 0.0 if delta_cut > 0.0 else float("inf")
        p_disc = 0.0
    else:
        d_over_kbt = delta_from_ground / kbt_max
        kbt_over_d = kbt_max / max(delta_from_ground, 1.0e-15)
        bol = np.exp(-ev / kbt_max)
        p_disc = float(np.sum(bol[dk:]) / np.sum(bol))

    ex_ratio = 0.0 if ex_mev == 0.0 else (ex_mev / max(delta_cut, 1.0e-15))
    mix_ratio = (
        (abs(float(offdiag_mixing_meV)) / max(delta_cut, 1.0e-15))
        if offdiag_mixing_meV is not None
        else ex_ratio
    )

    ok_th = (d_over_kbt >= float(min_delta_over_kbt)) and (p_disc <= 0.03)
    ok_ex = (ex_ratio <= float(max_exchange_over_delta)) and (mix_ratio <= float(max_exchange_over_delta))

    # Recommend minimal multiplet-complete `d_rec` satisfying both criteria
    groups = group_cef_multiplets(ev, degeneracy_tol_meV=degeneracy_tol_meV)
    req_gap = max(
        float(min_delta_over_kbt) * kbt_max,
        ex_mev / max(float(max_exchange_over_delta), 1.0e-6),
    )
    d_rec = d_full
    for g_idx, (_, end_i, _) in enumerate(groups):
        if end_i < dk:
            continue
        if end_i == d_full:
            d_rec = d_full
            break
        next_e = float(ev[end_i])
        cut_gap = float(ev[end_i] - ev[end_i - 1])
        if next_e >= float(min_delta_over_kbt) * kbt_max and cut_gap * float(max_exchange_over_delta) >= ex_mev:
            d_rec = end_i
            break
        _ = g_idx

    warnings: List[str] = []
    if not ok_ex:
        warnings.append(
            f"Exchange-CEF mixing ratio ||H_ex|| / Delta_CEF = {ex_ratio:.3f} "
            f"(off-diagonal mixing {mix_ratio:.3f}) exceeds {max_exchange_over_delta:.2f} "
            f"(||H_ex|| = {ex_mev:.3f} meV vs cut gap {delta_cut:.3f} meV); "
            f"exchange mixes discarded CEF states — retain d_keep >= {d_rec} in LocalMultipletExpansion."
        )
    if not ok_th:
        warnings.append(
            f"Thermal CEF ratio Delta_CEF / (k_B T_max) = {d_over_kbt:.2f} < {min_delta_over_kbt:.1f} "
            f"(discarded single-ion population {p_disc:.1%} at T_max = {t_max:.1f} K); "
            f"retain d_keep >= {d_rec} in LocalMultipletExpansion."
        )

    if ok_th and ok_ex:
        regime = "well_controlled_multiplet"
    elif (not ok_ex) and (not ok_th):
        regime = "exchange_mixing_and_thermal_cef_require_higher_d_keep"
    elif not ok_ex:
        regime = "strong_exchange_cef_mixing_requires_higher_d_keep"
    else:
        regime = "thermal_cef_occupation_requires_higher_d_keep"

    return CEFCutoffAudit(
        source_dim=d_full,
        retained_dim=dk,
        is_full_cef_space=False,
        delta_cef_meV=delta_cut,
        delta_cef_K=delta_k,
        t_max_K=t_max,
        delta_cef_over_kbt_max=d_over_kbt,
        kbt_max_over_delta_cef=kbt_over_d,
        discarded_single_ion_population_at_tmax=p_disc,
        exchange_scale_meV=ex_mev,
        exchange_over_delta_cef=ex_ratio,
        offdiag_inter_subspace_mixing_ratio=mix_ratio,
        recommended_d_keep=d_rec,
        regime=regime,
        passed_thermal_cutoff=ok_th,
        passed_exchange_cutoff=ok_ex,
        passed_guardrail=(ok_th and ok_ex),
        warnings=tuple(warnings),
    )


# ============================================================================
# 2. Step 3: Single-Ion Multi-Level CEF Lehmann Dynamical & Thermal Solver
# ============================================================================


@dataclass
class SingleIonCEFLehmannResult:
    """Exact multi-level Lehmann thermodynamics, susceptibility decomposition, and inelastic CEF spectrum."""

    shell: str
    hilbert_dim: int
    multiplets: Tuple[Dict[str, Any], ...]
    temperatures_K: np.ndarray
    multiplet_populations: np.ndarray  # (n_T, n_multiplets)
    free_energy_meV: np.ndarray
    internal_energy_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray  # exact Schottky specific heat
    entropy_J_per_mol_K: np.ndarray
    chi_curie_intra_multiplet_emu_per_mol: np.ndarray  # (n_T, 3, 3) |E_n - E_m| <= tol
    chi_van_vleck_inter_multiplet_emu_per_mol: np.ndarray  # (n_T, 3, 3) |E_n - E_m| > tol
    chi_total_emu_per_mol: np.ndarray  # (n_T, 3, 3) exact sum == chi_curie + chi_van_vleck
    chi_iso_emu_per_mol: np.ndarray  # (n_T,)
    omegas_meV: np.ndarray
    eta_broadening_meV: float
    sqw_components: np.ndarray  # (n_T, 3, n_omega) S_{aa}^{CEF}(omega; T)
    sqw_total: np.ndarray  # (n_T, n_omega) sum_a S_{aa}^{CEF}(omega; T)
    chi_imag_components: np.ndarray  # (n_T, 3, n_omega)
    cef_transitions: Tuple[Dict[str, Any], ...]
    zeroth_moment_sum_rule_rel_error: float
    kms_detailed_balance_rel_error: float
    kubo_spectral_sum_rule_rel_error: float


def single_ion_cef_lehmann_response(
    ion_or_spec: SingleIonResult | Mapping[str, Any],
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    eta_broadening_meV: float | None = None,
    degeneracy_tol_meV: float = 1.0e-4,
) -> SingleIonCEFLehmannResult:
    """
    Computes exact multi-level Lehmann dynamical magnetic structure factors `S_{aa}^{CEF}(omega; T)`,
    Schottky specific heat, multiplet thermal occupancies, discrete inelastic CEF exciton lines,
    and disjoint Curie vs inter-multiplet Van Vleck susceptibility tensors on a single ion.
    """
    ion_res = ion_or_spec if isinstance(ion_or_spec, SingleIonResult) else solve_single_ion(ion_or_spec)
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must contain positive temperatures [K].")

    ev = ion_res.energies_meV  # ascending, ev[0] == 0.0
    v_eig = ion_res.eigenvectors
    d_ion = ion_res.dim
    mod = ion_res.model
    m_eig = [v_eig.conj().T @ op @ v_eig for op in (mod.Mx, mod.My, mod.Mz)]

    groups = group_cef_multiplets(ev, degeneracy_tol_meV=degeneracy_tol_meV)
    mult_info = tuple(
        {
            "multiplet_index": idx,
            "start": s,
            "end": e,
            "degeneracy": e - s,
            "energy_meV": e_m,
            "energy_K": e_m * MEV_TO_K,
        }
        for idx, (s, e, e_m) in enumerate(groups)
    )

    n_t = int(temps.size)
    betas = 1.0 / (KB_MEV_PER_K * temps)
    kbt = KB_MEV_PER_K * temps
    bandwidth = max(1.0, float(ev[-1] - ev[0]))
    eta = max(0.20, 0.008 * bandwidth) if eta_broadening_meV is None else float(eta_broadening_meV)
    if not math.isfinite(eta) or eta <= 0.0:
        raise ValueError(f"eta_broadening_meV must be finite and strictly positive, got {eta_broadening_meV!r}.")
    if omegas_meV is None:
        w_lim = max(5.0, 1.30 * bandwidth + 5.0 * eta)
        omegas = _default_frequencies(w_lim, eta, math.inf, "single_ion_cef_lehmann_response", at_least=321)
    else:
        omegas = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
    n_w = int(omegas.size)

    f_mev = np.zeros(n_t, dtype=np.float64)
    u_mev = np.zeros(n_t, dtype=np.float64)
    c_mol = np.zeros(n_t, dtype=np.float64)
    s_mol = np.zeros(n_t, dtype=np.float64)
    mult_pops = np.zeros((n_t, len(groups)), dtype=np.float64)
    chi_curie = np.zeros((n_t, 3, 3), dtype=np.float64)
    chi_vv = np.zeros((n_t, 3, 3), dtype=np.float64)
    sqw_comp = np.zeros((n_t, 3, n_w), dtype=np.float64)
    chi_spec_diag = np.zeros((n_t, 3), dtype=np.float64)

    de_mat = ev[:, None] - ev[None, :]  # E_n - E_m: row n (final), col m (initial)
    abs_de = np.abs(de_mat)
    e_min_mat = np.minimum(ev[:, None], ev[None, :])
    intra_mask = abs_de <= float(degeneracy_tol_meV)
    inter_mask = ~intra_mask
    pref_gauss = math.sqrt(2.0 * math.pi) / eta

    exact_m0 = np.zeros((n_t, 3), dtype=np.float64)
    sqw_neg_comp = np.zeros_like(sqw_comp)
    kms_num = 0.0
    kms_den = 0.0

    for ti, beta in enumerate(betas):
        bol = np.exp(-beta * ev)
        z_p = float(np.sum(bol))
        p_m = bol / z_p
        log_z = math.log(z_p)

        f_mev[ti] = -kbt[ti] * log_z
        u1 = float(np.sum(p_m * ev))
        u2 = float(np.sum(p_m * (ev ** 2)))
        u_mev[ti] = u1
        c_mol[ti] = R_GAS_J_PER_MOL_K * (beta ** 2) * max(0.0, u2 - u1 ** 2)
        s_mol[ti] = R_GAS_J_PER_MOL_K * (log_z + beta * u1)
        for g_i, (s, e, _) in enumerate(groups):
            mult_pops[ti, g_i] = float(np.sum(p_m[s:e]))

        m_mean = np.array([float(np.sum(p_m * np.real(np.diag(m_eig[a])))) for a in range(3)], dtype=np.float64)
        kern = (np.exp(-beta * e_min_mat) / z_p) * beta * _expm1c(-beta * abs_de)
        for a in range(3):
            ma_conn = m_eig[a] - np.diag(np.full(d_ion, m_mean[a], dtype=np.complex128))
            for b in range(a, 3):
                mb_conn = m_eig[b] - np.diag(np.full(d_ion, m_mean[b], dtype=np.complex128))
                # Since M_a is Hermitian, <m|dM_a|n><n|dM_b|m> = conj(ma_conn[n,m]) * mb_conn[n,m]
                prod = np.real(np.conj(ma_conn) * mb_conn)
                c_intra = CHI_ION_MEV_TO_EMU_PER_MOL * float(np.sum(prod[intra_mask] * kern[intra_mask]))
                c_inter = CHI_ION_MEV_TO_EMU_PER_MOL * float(np.sum(prod[inter_mask] * kern[inter_mask]))
                chi_curie[ti, a, b] = chi_curie[ti, b, a] = c_intra
                chi_vv[ti, a, b] = chi_vv[ti, b, a] = c_inter

            mod_sq = (ma_conn.real ** 2) + (ma_conn.imag ** 2)  # |<n | dM_a | m>|^2
            w_poles = mod_sq * p_m[None, :]  # initial state m, final state n, pole at +(E_n - E_m)
            exact_m0[ti, a] = float(np.sum(w_poles))
            chi_spec_diag[ti, a] = CHI_ION_MEV_TO_EMU_PER_MOL * float(np.sum(mod_sq * kern))

            # Pole-level KMS detailed balance: w_poles.T (pole at -(E_n - E_m)) == exp(-beta*(E_n - E_m)) * w_poles.
            # NOTE: an algebraic identity given Hermitian dM (|M_nm|^2 == |M_mn|^2) and Boltzmann p_m; it only
            # guards those two invariants (kind: self_consistency) and does not validate the spectrum.
            safe = np.abs(beta * de_mat) <= 40.0
            if np.any(safe):
                lhs = w_poles.T[safe]
                rhs = np.exp(-beta * de_mat[safe]) * w_poles[safe]
                kms_num = max(kms_num, float(np.max(np.abs(lhs - rhs))))
                kms_den = max(kms_den, float(np.max(np.abs(rhs))))

            nz = w_poles > 1.0e-18
            if np.any(nz):
                poles_f = de_mat[nz]
                wf_nz = w_poles[nz]
                g_mat_w = pref_gauss * np.exp(-0.5 * (((omegas[None, :] - poles_f[:, None]) / eta) ** 2))
                g_mat_neg_w = pref_gauss * np.exp(-0.5 * (((-omegas[None, :] - poles_f[:, None]) / eta) ** 2))
                sqw_comp[ti, a] = wf_nz @ g_mat_w
                sqw_neg_comp[ti, a] = wf_nz @ g_mat_neg_w

    chi_tot = chi_curie + chi_vv
    chi_iso = np.trace(chi_tot, axis1=1, axis2=2) / 3.0
    sqw_tot = np.sum(sqw_comp, axis=1)
    chi_im = 0.5 * (sqw_comp - sqw_neg_comp)

    # Discrete multiplet-to-multiplet inelastic CEF transitions (g_src < g_dst)
    tr_list: List[Dict[str, Any]] = []
    for gi in range(len(groups)):
        si, ei, e_i = groups[gi]
        for gf in range(gi + 1, len(groups)):
            sf, ef, e_f = groups[gf]
            dip_xyz = [
                float(np.sum(np.abs(m_eig[a][sf:ef, si:ei]) ** 2)) for a in range(3)
            ]
            dip_tot = sum(dip_xyz)
            if dip_tot > 1.0e-12:
                # Thermal absorption weight at T: (p_multiplet[gi] / deg_i) * dip_tot
                therm_int = (mult_pops[:, gi] / float(ei - si)) * dip_tot
                tr_list.append(
                    {
                        "from_multiplet": gi,
                        "to_multiplet": gf,
                        "delta_E_meV": float(e_f - e_i),
                        "delta_E_K": float((e_f - e_i) * MEV_TO_K),
                        "dipole_strength_muB2_xyz": dip_xyz,
                        "dipole_strength_total_muB2": dip_tot,
                        "thermal_absorption_muB2_vs_T": therm_int.tolist(),
                    }
                )

    dw = np.gradient(omegas) if omegas.size > 1 else np.array([math.nan])  # one frequency: no integral, no sum rule
    num_m0 = np.sum(sqw_comp * dw[None, None, :], axis=2) / (2.0 * math.pi)
    sum_rule_err = float(np.max(np.abs(num_m0 - exact_m0) / np.maximum(1.0e-12, exact_m0)))
    kms_err = kms_num / max(1.0e-15, kms_den)
    chi_diag_ref = np.stack([chi_tot[:, a, a] for a in range(3)], axis=1)
    kubo_spec_err = float(
        np.max(np.abs(chi_spec_diag - chi_diag_ref) / np.maximum(1.0e-12, np.abs(chi_diag_ref)))
    )

    return SingleIonCEFLehmannResult(
        shell=ion_res.spec.shell,
        hilbert_dim=d_ion,
        multiplets=mult_info,
        temperatures_K=temps,
        multiplet_populations=mult_pops,
        free_energy_meV=f_mev,
        internal_energy_meV=u_mev,
        specific_heat_J_per_mol_K=c_mol,
        entropy_J_per_mol_K=s_mol,
        chi_curie_intra_multiplet_emu_per_mol=chi_curie,
        chi_van_vleck_inter_multiplet_emu_per_mol=chi_vv,
        chi_total_emu_per_mol=chi_tot,
        chi_iso_emu_per_mol=chi_iso,
        omegas_meV=omegas,
        eta_broadening_meV=eta,
        sqw_components=sqw_comp,
        sqw_total=sqw_tot,
        chi_imag_components=chi_im,
        cef_transitions=tuple(tr_list),
        zeroth_moment_sum_rule_rel_error=sum_rule_err,
        kms_detailed_balance_rel_error=kms_err,
        kubo_spectral_sum_rule_rel_error=kubo_spec_err,
    )


# ============================================================================
# 3. Step 4: `LocalMultipletExpansion` (Multi-Level CEF + Exchange Lattice)
# ============================================================================


_BROADENINGS = np.array([1.0, 1.25, 1.0 / 3.0])  # relative to that of a rate: what `_resolution_of_lines` compares


def _spectrum_of_the_levels(
    levels_meV: np.ndarray,
    of_sites: Mapping[Tuple[int, int], np.ndarray],
    weights: np.ndarray,
    temperatures_K: np.ndarray,
    omegas_meV: Sequence[float],
    etas_meV: np.ndarray,
) -> np.ndarray:
    """
    `S_{ab}(w; T)` at a few frequencies, for several Gaussian broadenings, of the sums over the sites `A_a = sum_j weights[q, j] m_{j, a}` with
    the matrices `of_sites[a, j]` between the levels. Shape `(n_eta, n_T, 3, 3, n_q, n_omega)`.
    """
    distance = levels_meV[:, None] - levels_meV[None, :]  # of the final level (row) from the initial one (column)
    lines = np.array([[math.sqrt(2.0 * math.pi) / x * np.exp(-0.5 * ((w - distance) / x) ** 2) for w in omegas_meV] for x in etas_meV])
    out = np.zeros((len(etas_meV), len(temperatures_K), 3, 3, len(weights), len(omegas_meV)), dtype=np.complex128)
    for q, of_site in enumerate(weights):
        sums = [sum(x * of_sites[a, j] for j, x in enumerate(of_site) if x != 0.0) for a in range(3)]
        for t, temperature in enumerate(temperatures_K):
            p = np.exp(-(levels_meV - levels_meV[0]) / (KB_MEV_PER_K * temperature))
            p /= np.sum(p)
            fluctuation = [(x - np.sum(p * np.diag(x)) * np.eye(p.size)).T for x in sums]  # <initial| A_a - <A_a> |final>
            for a in range(3):
                for b in range(a, 3):
                    strength = fluctuation[a] * np.conj(fluctuation[b]) * p
                    out[:, t, a, b, q] = np.einsum("mn,ewmn->ew", strength, lines)
                    out[:, t, b, a, q] = np.conj(out[:, t, a, b, q])
    return out


def _rates_from_the_levels(
    levels_meV: np.ndarray,
    of_sites: Mapping[Tuple[int, int], np.ndarray],
    forms: np.ndarray,
    temperatures_K: np.ndarray,
    omegas_meV: Sequence[float],
    etas_meV: np.ndarray,
) -> np.ndarray:
    """
    Rates `sum_{xy} M_xy S_xy(w; T)` for the symmetric matrices `forms` `(n_rates, 3 n_sites, 3 n_sites)`, where x = a n_sites + j stands for the
    component a of the moment of site j, one frequency for each rate. Shape `(n_rates, n_T, n_eta)`.
    """
    keys, count = sorted(of_sites), len(levels_meV)
    own = np.array([np.diagonal(of_sites[key]) for key in keys]).T  # the values in the levels
    strengths = np.zeros((len(forms), count, count))  # (initial level, final level)
    for rows in np.array_split(np.arange(count), 1 + len(keys) * count * count // 2_000_000):
        moments = np.array([of_sites[key][rows] for key in keys]).reshape(len(keys), -1)
        for k, form in enumerate(forms):
            strengths[k, rows] = np.real(np.sum(moments * (form @ moments.conj()), axis=0)).reshape(len(rows), count)
    energy = levels_meV[None, :] - levels_meV[:, None]
    out = np.zeros((len(forms), len(temperatures_K), len(etas_meV)))
    for k, (form, strength, omega) in enumerate(zip(forms, strengths, omegas_meV)):
        np.fill_diagonal(strength, 0.0)  # without the mean values, below
        height = math.sqrt(2.0 * math.pi) / np.asarray(etas_meV)
        between = [h * np.sum(strength * np.exp(-0.5 * ((omega - energy) / x) ** 2), axis=1) for h, x in zip(height, etas_meV)]
        for t, temperature in enumerate(temperatures_K):
            p = np.exp(-(levels_meV - levels_meV[0]) / (KB_MEV_PER_K * temperature))
            p /= np.sum(p)
            change = own - p @ own
            elastic = float(np.real(np.einsum("n,nx,xy,ny->", p, change, form, change.conj(), optimize=True)))
            out[k, t] = np.array(between) @ p + elastic * height * np.exp(-0.5 * (omega / np.asarray(etas_meV)) ** 2)
    return np.maximum(0.0, out)


@dataclass
class MultiLevelCEFLatticeResult:
    """
    Thermodynamic & dynamical result of `LocalMultipletExpansion.solve(...)`, keeping
    `chi_retained_lattice_emu_per_mol` (all intra- & inter-kept-multiplet Curie + Van Vleck)
    strictly separate from `chi_unkept_residual_vv_emu_per_mol` (only `m < d_keep <-> n >= d_keep`)
    so `chi_VV` is never double-counted!
    """

    method_used: str  # "exact_multilevel_lehmann" or "multilevel_ftlm"
    is_exact: bool
    shell: str
    num_sites: int
    d_keep: int
    source_ion_dim: int
    lattice_hilbert_dim: int
    unkept_cef_thermal_mode: str  # "residual_vv_only" or "single_ion_differential_approx"
    cef_cutoff_audit: CEFCutoffAudit
    temperatures_K: np.ndarray
    free_energy_per_site_meV: np.ndarray
    internal_energy_per_site_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    entropy_J_per_mol_K: np.ndarray
    magnetization_per_site_muB: np.ndarray  # (n_T, 3)
    chi_retained_lattice_emu_per_mol: np.ndarray  # (n_T, 3, 3) pure retained d_keep^N lattice Kubo
    chi_unkept_residual_vv_emu_per_mol: np.ndarray  # (n_T, 3, 3) ONLY kept <-> unkept residual VV (0 when d_keep == D_ion)
    chi_unkept_excited_approx_emu_per_mol: np.ndarray  # (n_T, 3, 3) optional single-ion differential QxQ term
    chi_kubo_tensor_emu_per_mol: np.ndarray  # (n_T, 3, 3) zero-double-counted total susceptibility
    chi_iso_emu_per_mol: np.ndarray  # (n_T,)
    van_vleck_included: bool
    # Stochastic / Krylov audits (zero for exact_multilevel_lehmann)
    internal_energy_err_meV: np.ndarray
    specific_heat_err_J_per_mol_K: np.ndarray
    chi_iso_err_emu_per_mol: np.ndarray
    krylov_truncation_rel_audit: float
    # Momentum- & frequency-resolved dynamical magnetic response S_{ab}(q, omega; T)
    q_vectors: np.ndarray | None = None
    omegas_meV: np.ndarray | None = None
    eta_broadening_meV: float = 0.0
    sqw_components: np.ndarray | None = None  # (n_T, 3, n_q, n_omega)
    sqw_total: np.ndarray | None = None  # (n_T, n_q, n_omega)
    chi_imag_components: np.ndarray | None = None  # (n_T, 3, n_q, n_omega)
    sqw_tensor: np.ndarray | None = None  # (n_T, 3, 3, n_q, n_omega) complex128 Hermitian PSD
    chi_imag_tensor: np.ndarray | None = None  # (n_T, 3, 3, n_q, n_omega) complex128
    zeroth_moment_sum_rule_rel_error: float = 0.0
    kms_detailed_balance_rel_error: float = 0.0
    # Optional direct SI Moriya NMR 1 / T_1(T) [s^-1] (full 3x3 tensor + off-diagonal audit)
    nmr_isotope: str | None = None
    nmr_inv_t1_s_inv: np.ndarray | None = None
    nmr_inv_t1_T_s_inv_K_inv: np.ndarray | None = None
    nmr_inv_t1_diagonal_only_s_inv: np.ndarray | None = None
    nmr_off_diagonal_t1_contribution_s_inv: np.ndarray | None = None
    nmr_eta_broadening_meV: float | None = None  # broadening of 1 / T1; by default narrower than that of the spectrum (exact_lehmann)
    # Optional MPS Purification / METTS entanglement & bond-dimension diagnostics
    half_cut_entropies: np.ndarray | None = None
    max_bond_dims_used: np.ndarray | None = None
    dynamics_method_used: str | None = None
    backend_used: str = "python"
    elapsed_s: float = 0.0
    converged: bool = True
    warnings: Tuple[str, ...] = ()
    _eta_of_the_rates: float | None = None  # broadening that relaxation rates need, also in a run without a rate (exact_lehmann)
    _slow_couplings_meV: _SlowCouplings | None = None  # only with a default broadening, as in FiniteTDynamicsResult
    _source: Any = field(default=None, repr=False, compare=False)  # has the spectrum at other frequencies: the lattice, or its dynamics run
    _lattice: _Lattice | None = None

    @property
    def _site_positions(self) -> np.ndarray | None:
        return self._source.site_positions if isinstance(self._source, LocalMultipletExpansion) else getattr(self._source, "_site_positions", None)

    @property
    def _sources_of_the_rates(self) -> Tuple[int, ...]:
        return tuple(range(self.num_sites)) if isinstance(self._source, LocalMultipletExpansion) else self._source._sources_of_the_rates

    def _rates_in_space(self, weights: np.ndarray, omegas_meV: Sequence[float]) -> Tuple[np.ndarray, List[_Resolution]] | None:
        """
        Relaxation rates and their resolution, as in `FiniteTDynamicsResult`. Without time functions (exact_lehmann) the lattice is diagonalized
        once more, because this result has the spectrum only at its own frequencies and with its own broadening.
        """
        if not isinstance(self._source, LocalMultipletExpansion):
            return None if self._source is None else self._source._rates_in_space(weights, omegas_meV)
        size = 3 * self.num_sites
        return self._rates_of_forms(np.transpose(weights, (0, 1, 3, 2, 4)).reshape(-1, size, size) / self.num_sites, omegas_meV)

    def _rates_of_forms(self, forms: np.ndarray, omegas_meV: Sequence[float]) -> Tuple[np.ndarray, List[_Resolution]]:
        levels, of_sites, _ = self._source._moments_between_the_levels()
        rates = _rates_from_the_levels(levels, of_sites, forms, self.temperatures_K, omegas_meV, _BROADENINGS * self._eta_of_the_rates)
        return rates[..., 0], [_resolution_of_lines(*x.T) for x in rates]

    def _nmr_t1(
        self,
        isotope: str,
        *,
        hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None = None,
        hyperfine_T_per_muB: Any = None,
        field_direction: Sequence[float] = (0.0, 0.0, 1.0),
    ) -> Dict[str, Any] | None:
        """`inv_t1_s_inv`, `resolution` and `form_factor_of_one_moment` of `FiniteTDynamicsResult.compute_nmr_t1`, without its warning."""
        couplings = {"hyperfine_bonds": hyperfine_bonds, "hyperfine_T_per_muB": hyperfine_T_per_muB, "field_direction": field_direction}
        if not isinstance(self._source, LocalMultipletExpansion):
            return None if self._source is None else self._source._nmr_t1(isotope, **couplings)
        places, across, seen = self._source._places_of_a_nucleus(self._lattice, **couplings)
        form = np.zeros((3, self.num_sites, 3, self.num_sites))
        for place in places:
            for j, a_j in place:
                for s, a_s in place:
                    form[:, j, :, s] += a_j.T @ across @ a_s / len(places)
        form *= 0.5 * (2.0e6 * math.pi * get_nuclear_isotope(isotope).gamma_MHz_per_T) ** 2 * HBAR_MEV_S
        rates, resolution = self._rates_of_forms(form.reshape(1, 3 * self.num_sites, -1), (0.0,))
        return {"inv_t1_s_inv": rates[0], "resolution": resolution[0], "form_factor_of_one_moment": seen}

    def to_summary_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "method_used": self.method_used,
            "backend_used": self.backend_used,
            "is_exact": self.is_exact,
            "converged": bool(self.converged),
            "warnings": list(self.warnings),
            "shell": self.shell,
            "num_sites": self.num_sites,
            "d_keep": self.d_keep,
            "source_ion_dim": self.source_ion_dim,
            "lattice_hilbert_dim": self.lattice_hilbert_dim,
            "unkept_cef_thermal_mode": self.unkept_cef_thermal_mode,
            "cef_cutoff_audit": self.cef_cutoff_audit.to_dict(),
            "temperatures_K": self.temperatures_K.tolist(),
            "free_energy_per_site_meV": [
                None if math.isnan(float(x)) else float(x) for x in self.free_energy_per_site_meV
            ],
            "internal_energy_per_site_meV": self.internal_energy_per_site_meV.tolist(),
            "specific_heat_J_per_mol_K": self.specific_heat_J_per_mol_K.tolist(),
            "entropy_J_per_mol_K": [
                None if math.isnan(float(x)) else float(x) for x in self.entropy_J_per_mol_K
            ],
            "magnetization_per_site_muB": self.magnetization_per_site_muB.tolist(),
            "chi_retained_iso_emu_per_mol": (
                np.trace(self.chi_retained_lattice_emu_per_mol, axis1=1, axis2=2) / 3.0
            ).tolist(),
            "chi_unkept_residual_vv_iso_emu_per_mol": (
                np.trace(self.chi_unkept_residual_vv_emu_per_mol, axis1=1, axis2=2) / 3.0
            ).tolist(),
            "chi_iso_emu_per_mol": self.chi_iso_emu_per_mol.tolist(),
            "chi_xx_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 0, 0].tolist(),
            "chi_yy_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 1, 1].tolist(),
            "chi_zz_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 2, 2].tolist(),
            "van_vleck_included": self.van_vleck_included,
            "chi_iso_err_emu_per_mol": self.chi_iso_err_emu_per_mol.tolist(),
            "specific_heat_err_J_per_mol_K": self.specific_heat_err_J_per_mol_K.tolist(),
            "krylov_truncation_rel_audit": self.krylov_truncation_rel_audit,
            "zeroth_moment_sum_rule_rel_error": self.zeroth_moment_sum_rule_rel_error,
            "kms_detailed_balance_rel_error": self.kms_detailed_balance_rel_error,
            "has_full_3x3_sqw_tensor": self.sqw_tensor is not None,
            "elapsed_s": round(self.elapsed_s, 4),
        }
        if self.dynamics_method_used is not None:
            out["dynamics_method_used"] = self.dynamics_method_used
        if self.half_cut_entropies is not None:
            out["half_cut_entropies"] = self.half_cut_entropies.tolist()
        if self.max_bond_dims_used is not None:
            out["max_bond_dims_used"] = self.max_bond_dims_used.tolist()
        if self.nmr_inv_t1_s_inv is not None:
            out["nmr_t1"] = {
                "isotope": self.nmr_isotope,
                "eta_broadening_meV": self.nmr_eta_broadening_meV,
                "inv_t1_s_inv": self.nmr_inv_t1_s_inv.tolist(),
                "inv_t1_T_s_inv_K_inv": (
                    self.nmr_inv_t1_T_s_inv_K_inv.tolist()
                    if self.nmr_inv_t1_T_s_inv_K_inv is not None
                    else None
                ),
                "inv_t1_diagonal_only_s_inv": (
                    self.nmr_inv_t1_diagonal_only_s_inv.tolist()
                    if self.nmr_inv_t1_diagonal_only_s_inv is not None
                    else None
                ),
                "off_diagonal_contribution_s_inv": (
                    self.nmr_off_diagonal_t1_contribution_s_inv.tolist()
                    if self.nmr_off_diagonal_t1_contribution_s_inv is not None
                    else None
                ),
            }
        return out


def _coupling_of_low_levels(ext: _ExtractedPhysicalHamiltonian) -> float:
    """
    Largest coupling J [meV] between two ions, for the levels of an ion that lie no higher above the lowest one than the exchange reaches
    (at least the lowest two). It is that of the J S_i.S_j whose levels span as much, so that it does not depend on the number of levels
    that are kept far above.
    """
    d = int(ext.local_space.dim)
    largest = 0.0
    for pair, op in ext.two_site_ops_meV.items():
        reach = float(np.ptp(np.linalg.eigvalsh(op)))
        kept = []
        for site in pair:
            e, v = np.linalg.eigh(ext.onsite_ops_meV.get(site, np.zeros((d, d), dtype=np.complex128)))
            kept.append(v[:, e - e[0] <= max(reach, float(e[1] - e[0])) * (1.0 + 1.0e-9)])
        low = np.kron(*kept)
        m = math.sqrt(low.shape[1])
        largest = max(largest, float(np.ptp(np.linalg.eigvalsh(low.conj().T @ op @ low))) / (0.5 * m * (m - 1.0)))
    return largest


class LocalMultipletExpansion:
    """
    Multi-level local Hilbert space (`d_keep` retained single-ion CEF eigenstates per site)
    paired with explicit `d_keep^2 x d_keep^2` two-site exchange operators `Delta H_{ij}^{ex}`
    that capture quantum and thermal CEF level mixing (`[H, P_n] != 0`).

    Strictly separate from `SectorDecomposition` (`[H, P_q] == 0`).
    """

    def __init__(
        self,
        ion_result: SingleIonResult,
        *,
        d_keep: int,
        num_sites: int,
        bonds: Sequence[Tuple[int, int, str]],
        bond_exchange_ops_meV: Mapping[str, np.ndarray],
        site_positions: np.ndarray | None = None,
        applied_field_cubic_T: Sequence[float] = (0.0, 0.0, 0.0),
        offdiag_mixing_meV: float | None = None,
        degeneracy_tol_meV: float = 1.0e-4,
    ) -> None:
        dk = resolve_multiplet_complete_d_keep(
            ion_result, int(d_keep), degeneracy_tol_meV=degeneracy_tol_meV, strict=True
        )
        self.ion_result = ion_result
        self.d_keep = dk
        self.num_sites = int(num_sites)
        if self.num_sites < 1:
            raise ValueError("num_sites must be >= 1")
        self.bonds: Tuple[Tuple[int, int, str], ...] = tuple(
            (int(u), int(v), str(lbl)) for u, v, lbl in bonds
        )
        self.degeneracy_tol_meV = float(degeneracy_tol_meV)
        self.applied_field_cubic_T = np.asarray(applied_field_cubic_T, dtype=np.float64).reshape(3)

        # Retained single-ion eigenbasis V_keep (D_ion x d_keep) and discarded V_unkept (D_ion x (D_ion - d_keep))
        self.v_keep = ion_result.eigenvectors[:, :dk].copy()
        self.v_unkept = ion_result.eigenvectors[:, dk:].copy()
        self.e_keep_meV = ion_result.energies_meV[:dk].copy()
        self.e_unkept_meV = ion_result.energies_meV[dk:].copy()

        mod = ion_result.model
        # Physical magnetic dipole operators mu_a / mu_B = -(L_a + g_s S_a) (matching SingleIonResult.magnetization_vs_field
        # where H(B) = H_0 - mu . B = H_0 + mu_B B . (L + g_s S) and <mu_parallel> > 0 along +B!):
        mu_full = (-mod.Mx, -mod.My, -mod.Mz)
        # Physical magnetic dipole operators inside P_keep (`mu_B`):
        # Contains ALL intra-multiplet Curie AND inter-kept-multiplet (0 .. d_keep - 1) Van Vleck elements!
        self.moment_ops_keep_muB: Tuple[np.ndarray, np.ndarray, np.ndarray] = tuple(
            0.5 * ((self.v_keep.conj().T @ mu_op @ self.v_keep) + (self.v_keep.conj().T @ mu_op @ self.v_keep).conj().T)
            for mu_op in mu_full
        )  # type: ignore[assignment]

        # Off-diagonal dipole matrix elements strictly between P_keep (m < d_keep) and Q_unkept (n >= d_keep)
        self._m_keep_unkept: Tuple[np.ndarray, np.ndarray, np.ndarray] = tuple(
            self.v_keep.conj().T @ mu_op @ self.v_unkept for mu_op in mu_full
        )  # type: ignore[assignment]

        # On-site 1-body CEF + Zeeman Hamiltonian h_site (d_keep x d_keep) [meV]: H_Z = -mu_B B . (mu / mu_B)
        h_loc = np.diag(self.e_keep_meV.astype(np.complex128))
        for a in range(3):
            if abs(float(self.applied_field_cubic_T[a])) > 1.0e-15:
                h_loc = h_loc - (MUB_MEV_PER_T * float(self.applied_field_cubic_T[a])) * self.moment_ops_keep_muB[a]
        self.h_site_meV = 0.5 * (h_loc + h_loc.conj().T)

        # Validate & store pure interaction bond operators `Delta H_{ij}^{ex}` (d_keep^2 x d_keep^2)
        d2 = dk * dk
        self.bond_exchange_ops_meV: Dict[str, np.ndarray] = {}
        for lbl, mat in bond_exchange_ops_meV.items():
            arr = np.asarray(mat, dtype=np.complex128).reshape(d2, d2)
            self.bond_exchange_ops_meV[str(lbl)] = 0.5 * (arr + arr.conj().T)

        for u, v, lbl in self.bonds:
            if not (0 <= u < self.num_sites and 0 <= v < self.num_sites) or u == v:
                raise ValueError(f"Invalid bond endpoints ({u}, {v}) for num_sites = {self.num_sites}")
            if lbl not in self.bond_exchange_ops_meV:
                raise KeyError(f"Bond label {lbl!r} missing from bond_exchange_ops_meV")

        # Measure per-site exchange norm `max_i sum_{bonds touching i} 0.5 * ||Delta H_bond||_2`
        site_ex_norms = np.zeros(self.num_sites, dtype=np.float64)
        bond_op_norms: Dict[str, float] = {}
        for lbl, bmat in self.bond_exchange_ops_meV.items():
            # Traceless spectral norm of the 2-site interaction operator
            b_trless = bmat - (float(np.real(np.trace(bmat))) / float(d2)) * np.eye(d2, dtype=np.complex128)
            ew_b = np.linalg.eigvalsh(b_trless)
            bond_op_norms[lbl] = float(np.max(np.abs(ew_b)))
        for u, v, lbl in self.bonds:
            bn = bond_op_norms[lbl]
            site_ex_norms[u] += bn
            site_ex_norms[v] += bn
        self.exchange_scale_per_site_meV = float(np.max(site_ex_norms)) if self.num_sites > 0 else 0.0
        self.offdiag_mixing_meV = offdiag_mixing_meV

        # Measure actual intra-kept CEF non-conservation `||[Delta H_bond, P_multiplet (x) I]||_2`!
        groups_kept = group_cef_multiplets(self.e_keep_meV, degeneracy_tol_meV=degeneracy_tol_meV)
        cef_mixing_norm = 0.0
        if len(groups_kept) > 1:
            i_dk = np.eye(dk, dtype=np.complex128)
            for s_g, e_g, _ in groups_kept:
                p_g = np.zeros((dk, dk), dtype=np.complex128)
                for idx_m in range(s_g, e_g):
                    p_g[idx_m, idx_m] = 1.0
                p_12 = np.kron(p_g, i_dk)
                for bmat in self.bond_exchange_ops_meV.values():
                    comm_g = bmat @ p_12 - p_12 @ bmat
                    cef_mixing_norm = max(cef_mixing_norm, float(np.linalg.norm(comm_g, ord=2)))
        self.retained_cef_multiplet_commutator_norm_meV = cef_mixing_norm

        if site_positions is None:
            self.site_positions = np.arange(self.num_sites, dtype=np.float64).reshape(self.num_sites, 1)
        else:
            self.site_positions = np.asarray(site_positions, dtype=np.float64)
            if self.site_positions.ndim == 1:
                self.site_positions = self.site_positions[:, None]

    @property
    def family(self) -> str:
        return "multilevel_cef"

    @property
    def lattice_hilbert_dim(self) -> int:
        return int(self.d_keep ** self.num_sites)

    def is_time_reversal_symmetric(self) -> bool:
        """Returns `True` when both lattice `applied_field_cubic_T` and single-ion `b_ext_T` vanish."""
        if float(np.linalg.norm(self.applied_field_cubic_T)) > 1.0e-15:
            return False
        b_ion = getattr(self.ion_result.spec, "b_ext_T", (0.0, 0.0, 0.0))
        if b_ion is not None and float(np.linalg.norm(np.asarray(b_ion, dtype=np.float64))) > 1.0e-15:
            return False
        return True

    def extract_lattice_geometry(self) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]:
        """Returns `(positions, default_q_vectors, auto_source_sites)` for `thermo_dynamics`."""
        pos = self.site_positions.copy()
        n_s = self.num_sites
        if pos.shape[1] == 1:
            has_wrap = n_s >= 3 and any(abs(u - v) == n_s - 1 for u, v, _ in self.bonds)
            deg = [0] * n_s
            for u, v, _ in self.bonds:
                deg[u] += 1
                deg[v] += 1
            is_uniform_ring = has_wrap and all(d_i == deg[0] for d_i in deg)
            nq = n_s if (is_uniform_ring and n_s >= 4) else max(n_s, 16)
            m_g = np.arange(nq, dtype=np.float64)
            q1 = 2.0 * math.pi * m_g / float(nq)
            q1 = np.where(q1 > math.pi + 1.0e-12, q1 - 2.0 * math.pi, q1)
            q_def = q1.reshape(nq, 1)
            if is_uniform_ring:
                srcs = (0,)
            elif n_s <= 6:
                srcs = tuple(range(n_s))
            else:
                srcs = (n_s // 2 - 1, n_s // 2) if (n_s % 2 == 0) else (n_s // 2,)
            return pos, q_def, srcs

        q_def_nd = np.zeros((1, pos.shape[1]), dtype=np.float64)
        srcs_nd = tuple(range(n_s)) if n_s <= 6 else (n_s // 2,)
        return pos, q_def_nd, srcs_nd

    def to_extracted_purification_hamiltonian(
        self,
        *,
        energy_scale_meV: float = 1.0,
        g_tensor_override: np.ndarray | None = None,
        van_vleck_chi_override: np.ndarray | None = None,
        include_metadata_van_vleck: bool = True,
        physical_frame: Any = None,
        extra_field_cubic_T: Sequence[float] | None = None,
    ) -> _ExtractedPhysicalHamiltonian:
        """
        Builds `_ExtractedPhysicalHamiltonian` for arbitrary `d_keep >= 2` multi-level CEF + exchange
        lattices, enabling `run_purification_thermodynamics`, `run_metts_thermodynamics`, and
        `run_finite_t_spin_dynamics` (`method="barthel_tfd"`) in both Python and C++20 `equipoise_cpp`:
          - Splits 1-site and 2-site traces into `const_shift_meV` so `Tr(H) / d_keep^N == const_shift_meV`
            identically at `beta = 0` (`T -> inf`).
          - Populates `van_vleck_chi_emu_per_mol` ONLY with the unkept (`m < d_keep <-> n >= d_keep`)
            residual Van Vleck tensor (exact `0` when `d_keep == D_ion` or `include_metadata_van_vleck=False`),
            guaranteeing zero `chi_VV` double-counting!
        """
        if physical_frame is not None and not isinstance(physical_frame, IdentityFrame):
            if not (isinstance(physical_frame, str) and physical_frame.strip().lower() in ("identity", "none", "id")):
                raise ValueError(
                    "Qubit physical UnitaryFrame is not applicable to multi-level CEF LocalMultipletExpansion."
                )
        _ = g_tensor_override
        dk = self.d_keep
        n_s = self.num_sites
        if n_s < 2:
            raise ValueError("Purification / METTS / Barthel MPS solvers require num_sites >= 2.")
        sp_loc = LocalHilbertSpace(
            kind=f"cef_d{dk}",
            dim=dk,
            basis_labels=tuple(f"cef_{m}" for m in range(dk)),
            u1_charges=None,
            u1_scale=1.0,
            operators={
                "Mx": self.moment_ops_keep_muB[0],
                "My": self.moment_ops_keep_muB[1],
                "Mz": self.moment_ops_keep_muB[2],
            },
        )
        e_sc = float(energy_scale_meV)
        db_vec = (
            np.asarray(extra_field_cubic_T, dtype=np.float64).reshape(3)
            if extra_field_cubic_T is not None
            else np.zeros(3, dtype=np.float64)
        )

        h1_loc = e_sc * self.h_site_meV.copy()
        if float(np.linalg.norm(db_vec)) > 0.0:
            for a in range(3):
                if abs(float(db_vec[a])) > 0.0:
                    h1_loc = h1_loc - (MUB_MEV_PER_T * float(db_vec[a])) * self.moment_ops_keep_muB[a]
        h1_loc = 0.5 * (h1_loc + h1_loc.conj().T)

        i_dk = np.eye(dk, dtype=np.complex128)
        i_d2 = np.eye(dk * dk, dtype=np.complex128)
        const_shift_val = 0.0

        tr1 = float(np.real(np.trace(h1_loc))) / float(dk)
        const_shift_val += float(n_s) * tr1
        h1_trless = h1_loc - tr1 * i_dk
        onsite_ops: Dict[int, np.ndarray] = {}
        if float(np.linalg.norm(h1_trless)) > 1.0e-15:
            for k in range(n_s):
                onsite_ops[k] = h1_trless.copy()

        raw_two_site: Dict[Tuple[int, int], np.ndarray] = {}
        for u, v, lbl in self.bonds:
            b_op = e_sc * self.bond_exchange_ops_meV[lbl]
            if u < v:
                pair = (u, v)
                b_ord = b_op
            else:
                pair = (v, u)
                b_ord = b_op.reshape(dk, dk, dk, dk).transpose(1, 0, 3, 2).reshape(dk * dk, dk * dk)
            raw_two_site[pair] = raw_two_site.get(
                pair, np.zeros((dk * dk, dk * dk), dtype=np.complex128)
            ) + b_ord

        two_site_ops: Dict[Tuple[int, int], np.ndarray] = {}
        for pair, h2_mat in sorted(raw_two_site.items()):
            h2_h = 0.5 * (h2_mat + h2_mat.conj().T)
            tr2 = float(np.real(np.trace(h2_h))) / float(dk * dk)
            const_shift_val += tr2
            h2_trless = h2_h - tr2 * i_d2
            if float(np.linalg.norm(h2_trless)) > 1.0e-15:
                two_site_ops[pair] = h2_trless

        mpo_mev = _build_general_fsa_mpo(sp_loc, n_s, const_shift_val, onsite_ops, two_site_ops, [])
        mag_ops: Tuple[List[np.ndarray], ...] = tuple(
            [self.moment_ops_keep_muB[a].copy() for _ in range(n_s)] for a in range(3)
        )
        is_nn_1d = all((j - i) == 1 for (i, j) in two_site_ops.keys())
        mag_comm = tuple(
            _check_one_body_sum_commutes(n_s, dk, onsite_ops, two_site_ops, [], mag_ops[a])
            for a in range(3)
        )
        n2_max = max((float(np.linalg.norm(m, ord=2)) for m in two_site_ops.values()), default=0.0)
        n1_max = max((float(np.linalg.norm(m, ord=2)) for m in onsite_ops.values()), default=0.0)
        e_typ = (2.0 * n2_max + n1_max) if (n2_max > 0.0 or n1_max > 0.0) else 1.0

        if van_vleck_chi_override is not None:
            vv_molar = np.asarray(van_vleck_chi_override, dtype=np.float64).reshape(3, 3)
        elif include_metadata_van_vleck and self.d_keep < self.ion_result.dim:
            # T -> 0 limit of unkept P_keep <-> Q_unkept residual Van Vleck ONLY (zero double-counting!)
            vv_molar = self.unkept_residual_van_vleck_vs_T_emu_per_mol(np.array([0.05], dtype=np.float64))[0]
        else:
            vv_molar = np.zeros((3, 3), dtype=np.float64)
        vv_ion = vv_molar / CHI_ION_MEV_TO_EMU_PER_MOL
        mu_vv_per_site = vv_ion @ (MUB_MEV_PER_T * (self.applied_field_cubic_T + db_vec))

        return _ExtractedPhysicalHamiltonian(
            num_sites=n_s,
            local_space=sp_loc,
            const_shift_meV=const_shift_val,
            onsite_ops_meV=onsite_ops,
            two_site_ops_meV=two_site_ops,
            multi_site_flights_meV=[],
            mpo_meV=mpo_mev,
            mag_site_ops_muB=mag_ops,  # type: ignore[arg-type]
            mag_mpos_muB=(None, None, None),
            mag_commutes_with_h=mag_comm,  # type: ignore[arg-type]
            is_nearest_neighbor_1d=is_nn_1d,
            conserves_u1_sz=False,
            energy_scale_typical_meV=e_typ,
            van_vleck_chi_emu_per_mol=vv_molar,
            mu_vv_per_site_muB=mu_vv_per_site,
            physical_frame=None,
        )

    def unkept_residual_van_vleck_vs_T_emu_per_mol(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """
        Computes ONLY the residual inter-subspace (`P_keep <-> Q_unkept`) Van Vleck susceptibility
        tensor `(n_T, 3, 3)` in `emu/mol`:
          - Returns exact `0.0` everywhere when `d_keep == ion_result.dim` (all CEF levels kept!).
          - Never includes `P_keep x P_keep` transitions (which are already solved inside the
            `d_keep^N` lattice Hamiltonian!), preventing any `chi_VV` double-counting!
          - Weights initial states `m < d_keep` by `exp(-beta E_m) / sum_{m' < d_keep} exp(-beta E_{m'})`
            (with divided-difference kernel `(e^{-beta E_m} - e^{-beta E_n}) / [(E_n - E_m) Z_full]` when
            thermal population reaches `E_n`, reducing smoothly to exact ground-only `2 / g_0` at `T -> 0`!).
        """
        temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        n_t = int(temps.size)
        out = np.zeros((n_t, 3, 3), dtype=np.float64)
        if self.d_keep >= self.ion_result.dim or self.e_unkept_meV.size == 0:
            return out

        denom = self.e_unkept_meV[None, :] - self.e_keep_meV[:, None]  # (d_keep, D - d_keep) > 0
        betas = 1.0 / (KB_MEV_PER_K * temps)
        for ti, beta in enumerate(betas):
            bol_keep = np.exp(-beta * self.e_keep_meV)
            bol_unkept = np.exp(-beta * self.e_unkept_meV)
            z_full = float(np.sum(bol_keep) + np.sum(bol_unkept))
            # Exact Kubo P_keep <-> Q_unkept cross-block `(2 / Z_full) sum_{m in P, n in Q} Re(M_{mn}^a M_{nm}^b) (e^{-beta E_m} - e^{-beta E_n}) / (E_n - E_m)`
            diff_bol = (bol_keep[:, None] - bol_unkept[None, :]) / (denom * z_full)
            for a in range(3):
                for b in range(a, 3):
                    num = np.real(self._m_keep_unkept[a] * np.conj(self._m_keep_unkept[b]))
                    val = 2.0 * CHI_ION_MEV_TO_EMU_PER_MOL * float(np.sum(num * diff_bol))
                    out[ti, a, b] = out[ti, b, a] = val
        return out

    @classmethod
    def from_angular_momentum_exchange(
        cls,
        ion_or_spec: SingleIonResult | Mapping[str, Any],
        *,
        keep: int | str = "ground_plus_first_excited",
        energy_window_meV: float | None = None,
        num_sites: int,
        bonds: Sequence[Tuple[int, int, str]],
        bond_j_tensors_meV: Mapping[str, np.ndarray | Sequence[Sequence[float]] | float],
        generator: str = "J",
        site_positions: np.ndarray | None = None,
        applied_field_cubic_T: Sequence[float] = (0.0, 0.0, 0.0),
        degeneracy_tol_meV: float = 1.0e-4,
    ) -> "LocalMultipletExpansion":
        """
        Builds a multi-level CEF + exchange lattice model where inter-site exchange acts on the
        microscopic total angular momentum `J = L + S` (`generator="J"`, standard for `4f^n`
        rare-earth Hund multiplets where `S_phys = (g_J - 1) J`) or physical spin `S` (`generator="S"`):

            Delta H_{ij}^{ex} = sum_{a, b in {x, y, z}} J_{ab}^{(bond)} (G_i^a)_{keep} (x) (G_j^b)_{keep}.

        Because `(G^a)_{keep} = V_keep^dag G^a V_keep` has off-diagonal matrix elements between
        distinct CEF multiplets, `Delta H_{ij}^{ex}` directly captures exchange-induced CEF level mixing!
        """
        ion_res = ion_or_spec if isinstance(ion_or_spec, SingleIonResult) else solve_single_ion(ion_or_spec)
        dk = resolve_multiplet_complete_d_keep(
            ion_res, keep, energy_window_meV=energy_window_meV, degeneracy_tol_meV=degeneracy_tol_meV, strict=True
        )
        mod = ion_res.model
        gen_low = str(generator).strip().lower()
        if gen_low in ("j", "total_j"):
            if isinstance(mod, RareEarthJMultipletCEF):
                g_full = (mod.Jx, mod.Jy, mod.Jz)
            else:
                g_full = (mod.Lx + mod.Sx, mod.Ly + mod.Sy, mod.Lz + mod.Sz)
        elif gen_low in ("s", "spin"):
            if isinstance(mod, RareEarthJMultipletCEF):
                # de Gennes projection S = (g_J - 1) J inside ground Hund J-multiplet
                dg = float(mod.g_J - 1.0)
                g_full = (dg * mod.Jx, dg * mod.Jy, dg * mod.Jz)
            else:
                g_full = (mod.Sx, mod.Sy, mod.Sz)
        elif gen_low in ("m", "moment"):
            g_full = (mod.Mx, mod.My, mod.Mz)
        else:
            raise ValueError(f"Unknown exchange generator {generator!r}; expected 'J', 'S', or 'M'.")

        vk = ion_res.eigenvectors[:, :dk]
        vu = ion_res.eigenvectors[:, dk:]
        g_keep = [0.5 * ((vk.conj().T @ g @ vk) + (vk.conj().T @ g @ vk).conj().T) for g in g_full]
        g_ku = [vk.conj().T @ g @ vu for g in g_full]

        bond_ops: Dict[str, np.ndarray] = {}
        max_offdiag_mix = 0.0
        for lbl, j_raw in bond_j_tensors_meV.items():
            j_arr = np.asarray(j_raw, dtype=np.float64)
            if j_arr.ndim == 0:
                j_mat = float(j_arr) * np.eye(3, dtype=np.float64)
            elif j_arr.shape == (3,):
                j_mat = np.diag(j_arr)
            else:
                j_mat = j_arr.reshape(3, 3)

            h_b = np.zeros((dk * dk, dk * dk), dtype=np.complex128)
            for a in range(3):
                for b in range(3):
                    jab = float(j_mat[a, b])
                    if abs(jab) > 1.0e-15:
                        h_b += jab * np.kron(g_keep[a], g_keep[b])
            bond_ops[str(lbl)] = 0.5 * (h_b + h_b.conj().T)

            if vu.shape[1] > 0:
                # Off-diagonal coupling norm from P_keep x P_keep -> Q_unkept x P_keep
                mix_b = np.zeros((vu.shape[1] * dk, dk * dk), dtype=np.complex128)
                for a in range(3):
                    for b in range(3):
                        jab = float(j_mat[a, b])
                        if abs(jab) > 1.0e-15:
                            mix_b += jab * np.kron(g_ku[a].conj().T, g_keep[b])
                max_offdiag_mix = max(max_offdiag_mix, float(np.linalg.norm(mix_b, ord=2)))

        return cls(
            ion_res,
            d_keep=dk,
            num_sites=num_sites,
            bonds=bonds,
            bond_exchange_ops_meV=bond_ops,
            site_positions=site_positions,
            applied_field_cubic_T=applied_field_cubic_T,
            offdiag_mixing_meV=max_offdiag_mix,
            degeneracy_tol_meV=degeneracy_tol_meV,
        )

    @classmethod
    def from_fock_downfolding(
        cls,
        ion_or_spec: SingleIonResult | Mapping[str, Any],
        *,
        keep: int | str = "ground_plus_first_excited",
        energy_window_meV: float | None = None,
        num_sites: int,
        bonds: Sequence[Tuple[int, int, str]],
        bond_hopping_specs: Mapping[str, Mapping[str, Any] | np.ndarray],
        energy_unit: str = "meV",
        downfold_method: str = "auto",
        max_exact_2site_dim: int = 10000,
        site_positions: np.ndarray | None = None,
        applied_field_cubic_T: Sequence[float] = (0.0, 0.0, 0.0),
        degeneracy_tol_meV: float = 1.0e-4,
    ) -> "LocalMultipletExpansion":
        """
        Downfolds 2-ion Fock-space transition-metal (`t2g^n` / `d^n`) superexchange onto the
        `d_keep x d_keep` multi-level subspace `V_keep (x) V_keep` via exact Löwdin orthogonalization
        (or factored 2nd-order Schrieffer-Wolff), subtracting the bare 1-ion CEF Hamiltonians
        `h_1^{CEF} (x) I + I (x) h_2^{CEF} + 2 E_0^{(1-ion)}` on each bond so on-site CEF splittings
        are never double-counted across multi-bond lattice coordinations!
        """
        ion_res = ion_or_spec if isinstance(ion_or_spec, SingleIonResult) else solve_single_ion(ion_or_spec)
        mod = ion_res.model
        if not isinstance(mod, TransitionMetalIonCEF):
            raise ValueError(
                "LocalMultipletExpansion.from_fock_downfolding requires a TransitionMetalIonCEF shell "
                "('t2g1'..'t2g5' or 'd1'..'d9'); use from_angular_momentum_exchange for 4f rare earths."
            )
        dk = resolve_multiplet_complete_d_keep(
            ion_res, keep, energy_window_meV=energy_window_meV, degeneracy_tol_meV=degeneracy_tol_meV, strict=True
        )
        vk = ion_res.eigenvectors[:, :dk]
        e_keep = ion_res.energies_meV[:dk]
        e0_raw = float(ion_res.ground_energy_raw_meV)
        h1_cef_diag = np.diag(e_keep.astype(np.complex128))
        i_dk = np.eye(dk, dtype=np.complex128)
        d12 = dk * dk
        bare_rel_12_mev = np.kron(h1_cef_diag, i_dk) + np.kron(i_dk, h1_cef_diag)

        tot_modes = 2 * (2 * mod.n_orb)
        tot_elec = 2 * mod.n_elec
        d_cluster = math.comb(tot_modes, tot_elec)
        m_low = str(downfold_method).strip().lower()
        use_lowdin = (m_low == "exact_lowdin") or (m_low == "auto" and d_cluster <= int(max_exact_2site_dim))

        def _sw2_multilevel(t_orb_mev: np.ndarray) -> Tuple[np.ndarray, float]:
            n_o = mod.n_orb
            n_m = 2 * n_o
            h_sw_int = np.zeros((d12, d12), dtype=np.complex128)
            e_ref_diag = (2.0 * e0_raw) + np.real(np.diag(bare_rel_12_mev))
            leak_s = 0.0

            c_eigs = None
            wp = None
            if mod.n_elec + 1 <= n_m:
                _, s2i_p, wp, vp = _solve_closed_or_open_tm_sector(mod, mod.n_elec + 1)
                c_raw = np.zeros((n_m, len(wp), mod.dim), dtype=np.complex128)
                for col, st in enumerate(mod.basis_states):
                    for mode in range(n_m):
                        sg, st_n = _fermion_create_sign_and_state(st, mode)
                        if sg:
                            c_raw[mode, s2i_p[st_n], col] = float(sg)
                c_eigs = [vp.conj().T @ c_raw[p] @ vk for p in range(n_m)]

            a_eigs = None
            wm = None
            if mod.n_elec - 1 >= 0:
                _, s2i_m, wm, vm = _solve_closed_or_open_tm_sector(mod, mod.n_elec - 1)
                a_raw = np.zeros((n_m, len(wm), mod.dim), dtype=np.complex128)
                for col, st in enumerate(mod.basis_states):
                    for mode in range(n_m):
                        sg, st_n = _fermion_annihilate_sign_and_state(st, mode)
                        if sg:
                            a_raw[mode, s2i_m[st_n], col] = float(sg)
                a_eigs = [vm.conj().T @ a_raw[p] @ vk for p in range(n_m)]

            if c_eigs is not None and wp is not None and a_eigs is not None and wm is not None:
                t_so_mev = (
                    np.asarray(t_orb_mev, dtype=np.complex128)
                    if np.asarray(t_orb_mev).shape == (n_m, n_m)
                    else np.kron(np.asarray(t_orb_mev, dtype=np.complex128), np.eye(2, dtype=np.complex128))
                )
                for ch_dir in (0, 1):
                    sgn_ct = (-1.0 if (mod.n_elec & 1) else 1.0) if ch_dir == 0 else (-1.0 if ((mod.n_elec - 1) & 1) else 1.0)
                    w_mat = np.zeros((wp.size * wm.size, d12), dtype=np.complex128)
                    for p_m in range(n_m):
                        for q_m in range(n_m):
                            tpq = complex(t_so_mev[p_m, q_m])
                            if abs(tpq) <= 1.0e-15:
                                continue
                            if ch_dir == 0:
                                w_mat += (-tpq * sgn_ct) * np.kron(c_eigs[p_m], a_eigs[q_m])
                            else:
                                w_mat += (-np.conj(tpq) * sgn_ct) * np.kron(a_eigs[p_m], c_eigs[q_m])
                    e_inter = (wp[:, None] + wm[None, :]).reshape(-1) if ch_dir == 0 else (wm[:, None] + wp[None, :]).reshape(-1)
                    denom = e_inter[:, None] - e_ref_diag[None, :]
                    if np.min(denom) <= 1.0e-6:
                        raise ProjectionRefusalError(
                            f"Multi-level 2nd-order SW charge-transfer denominator collapsed ({float(np.min(denom)):.4e} meV <= 0)."
                        )
                    w_div = w_mat / denom
                    h_sw_int -= 0.5 * (w_mat.conj().T @ w_div + w_div.conj().T @ w_mat)
                    leak_s += float(np.sum(np.abs(w_div) ** 2)) / float(d12)
            return 0.5 * (h_sw_int + h_sw_int.conj().T), float(leak_s)

        bond_ops: Dict[str, np.ndarray] = {}
        max_leak_scale = 0.0
        s_keep_ops = (
            vk.conj().T @ mod.Sx @ vk,
            vk.conj().T @ mod.Sy @ vk,
            vk.conj().T @ mod.Sz @ vk,
        )
        comm_err = float(
            np.linalg.norm(
                (s_keep_ops[0] @ s_keep_ops[1] - s_keep_ops[1] @ s_keep_ops[0])
                - 1j * s_keep_ops[2]
            )
        )
        if comm_err <= 1.0e-6 * max(1.0, float(np.linalg.norm(s_keep_ops[2]))):
            rot_gen_ops = s_keep_ops
        else:
            rot_gen_ops = (
                vk.conj().T @ (mod.Lx + mod.Sx) @ vk,
                vk.conj().T @ (mod.Ly + mod.Sy) @ vk,
                vk.conj().T @ (mod.Lz + mod.Sz) @ vk,
            )

        for lbl, b_spec in bond_hopping_specs.items():
            b_dict = {"matrix": b_spec, "axis": lbl} if isinstance(b_spec, np.ndarray) else dict(b_spec)
            def_ax = lbl.strip().lower() if lbl.strip().lower() in ("x", "y", "z") else "z"
            t_mat_mev, t_so_mev, _, r_rel = _build_spin_orbital_hopping_matrix(
                b_dict, n_orb=mod.n_orb, default_axis=def_ax, energy_unit=energy_unit, return_r_rel=True
            )
            if use_lowdin:
                _, idx_lut, rows, cols, vals = _build_two_site_sparse_coo(mod, mod, t_so_mev)
                m_modes = 2 * mod.n_orb
                b1 = np.asarray(mod.basis_states, dtype=np.int32)
                prod_masks = (b1[:, None] | (b1[None, :] << m_modes)).reshape(-1)
                prod_rows = idx_lut[prod_masks]
                v0 = np.zeros((d_cluster, d12), dtype=np.complex128)
                v0[prod_rows, :] = np.kron(vk, vk)

                if d_cluster <= 800:
                    h_dense = np.zeros((d_cluster, d_cluster), dtype=np.complex128)
                    np.add.at(h_dense, (rows, cols), vals)
                    h_dense = 0.5 * (h_dense + h_dense.conj().T)
                    mean_d = float(np.real(np.trace(h_dense))) / float(d_cluster)
                    w_all, v_all = np.linalg.eigh(h_dense - mean_d * np.eye(d_cluster, dtype=np.complex128))
                    w_all_raw = np.asarray(w_all + mean_d, dtype=np.float64)
                    # Select the d12 eigenstates carrying maximal neutral V_0 weight (robust even if 2*Delta_CEF > U!)
                    ov_all = v0.conj().T @ v_all
                    weights_v0 = np.sum(np.abs(ov_all) ** 2, axis=0)
                    sel_idx = np.sort(np.argsort(weights_v0)[::-1][:d12])
                    w_sel = w_all_raw[sel_idx]
                    psi_low = v_all[:, sel_idx]
                else:
                    w_ext, v_ext = _block_krylov_lowest_eigenpairs(d_cluster, rows, cols, vals, v0, min(d_cluster, d12 + 2))
                    w_sel = np.asarray(w_ext[:d12], dtype=np.float64)
                    psi_low = v_ext[:, :d12]

                s_ov = v0.conj().T @ psi_low
                u_s, sig_s, wt_s = np.linalg.svd(s_ov)
                leak_w = max(0.0, float(1.0 - np.sum(sig_s * sig_s) / float(d12)))
                u_eff = u_s @ wt_s
                # Measure energy relative to 2 * E_0^{(1-ion)} and subtract bare 1-ion CEF `h1 (x) I + I (x) h2`!
                e_minus_2e0 = w_sel - (2.0 * e0_raw)
                h_eff_rel = u_eff @ np.diag(e_minus_2e0.astype(np.complex128)) @ u_eff.conj().T
                delta_h_12 = 0.5 * ((h_eff_rel - bare_rel_12_mev) + (h_eff_rel - bare_rel_12_mev).conj().T)
            else:
                delta_h_12, leak_w = _sw2_multilevel(t_so_mev)

            if float(np.linalg.norm(r_rel - np.eye(3))) > 1.0e-10:
                w2_rot = _spin_rotation_from_so3(r_rel, rot_gen_ops)
                u_site2 = np.kron(i_dk, w2_rot)
                delta_h_12 = u_site2 @ delta_h_12 @ u_site2.conj().T
                delta_h_12 = 0.5 * (delta_h_12 + delta_h_12.conj().T)

            bond_ops[str(lbl)] = delta_h_12
            max_leak_scale = max(max_leak_scale, float(np.sqrt(max(0.0, leak_w))) * float(np.max(np.abs(t_mat_mev))))

        return cls(
            ion_res,
            d_keep=dk,
            num_sites=num_sites,
            bonds=bonds,
            bond_exchange_ops_meV=bond_ops,
            site_positions=site_positions,
            applied_field_cubic_T=applied_field_cubic_T,
            offdiag_mixing_meV=(max_leak_scale if dk < ion_res.dim else 0.0),
            degeneracy_tol_meV=degeneracy_tol_meV,
        )

    # --- Matrix-free & dense operators on `(d_keep)^N` ---

    def apply_hamiltonian_meV(self, psi: np.ndarray) -> np.ndarray:
        dk = self.d_keep
        n = self.num_sites
        dim = dk ** n
        v_in = np.asarray(psi, dtype=np.complex128).reshape(dim)
        out = np.zeros(dim, dtype=np.complex128)

        if float(np.linalg.norm(self.h_site_meV)) > 1.0e-15:
            for j in range(n):
                dl = dk ** j
                dr = dk ** (n - 1 - j)
                out += np.einsum("ab,lbr->lar", self.h_site_meV, v_in.reshape(dl, dk, dr)).reshape(dim)

        for u, v, lbl in self.bonds:
            b_op = self.bond_exchange_ops_meV[lbl]
            if u < v:
                p1, p2 = u, v
                b_t = b_op.reshape(dk, dk, dk, dk)
            else:
                p1, p2 = v, u
                b_t = b_op.reshape(dk, dk, dk, dk).transpose(1, 0, 3, 2)
            dl = dk ** p1
            dm = dk ** (p2 - p1 - 1)
            dr = dk ** (n - 1 - p2)
            out += np.einsum("abcd,lcmds->lambs", b_t, v_in.reshape(dl, dk, dm, dk, dr)).reshape(dim)
        return out

    def build_dense_hamiltonian_meV(self) -> np.ndarray:
        dim = self.lattice_hilbert_dim
        if dim > 4096:
            raise ValueError(f"Dense multi-level CEF Hamiltonian restricted to dim <= 4,096 (got {dim}).")
        dk = self.d_keep
        n = self.num_sites
        h_d = np.zeros((dim, dim), dtype=np.complex128)
        i_dk = np.eye(dk, dtype=np.complex128)

        if float(np.linalg.norm(self.h_site_meV)) > 1.0e-15:
            for j in range(n):
                dl = dk ** j
                dr = dk ** (n - 1 - j)
                h_d += np.kron(np.eye(dl, dtype=np.complex128), np.kron(self.h_site_meV, np.eye(dr, dtype=np.complex128)))

        for u, v, lbl in self.bonds:
            b_op = self.bond_exchange_ops_meV[lbl]
            if u < v:
                p1, p2 = u, v
                b_t = b_op.reshape(dk, dk, dk, dk)
            else:
                p1, p2 = v, u
                b_t = b_op.reshape(dk, dk, dk, dk).transpose(1, 0, 3, 2)
            # Apply 2-site tensor across identity columns? Faster directly via tensor reshape on eye or Kronecker:
            if p2 == p1 + 1:
                dl = dk ** p1
                dr = dk ** (n - 1 - p2)
                b_mat = b_t.reshape(dk * dk, dk * dk)
                h_d += np.kron(np.eye(dl, dtype=np.complex128), np.kron(b_mat, np.eye(dr, dtype=np.complex128)))
            else:
                dl = dk ** p1
                dm = dk ** (p2 - p1 - 1)
                dr = dk ** (n - 1 - p2)
                eye_5 = np.eye(dim, dtype=np.complex128).reshape(dl, dk, dm, dk, dr, dim)
                h_d += np.einsum("abcd,lcmdsn->lambsn", b_t, eye_5).reshape(dim, dim)
                _ = i_dk
        return 0.5 * (h_d + h_d.conj().T)

    def apply_total_moment_muB(self, axis: int, psi: np.ndarray) -> np.ndarray:
        dk = self.d_keep
        n = self.num_sites
        dim = dk ** n
        v_in = np.asarray(psi, dtype=np.complex128).reshape(dim)
        m_loc = self.moment_ops_keep_muB[int(axis)]
        out = np.zeros(dim, dtype=np.complex128)
        for j in range(n):
            dl = dk ** j
            dr = dk ** (n - 1 - j)
            out += np.einsum("ab,lbr->lar", m_loc, v_in.reshape(dl, dk, dr)).reshape(dim)
        return out

    def solve(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        *,
        method: str = "auto",
        exact_dim_threshold: int = 2048,
        ftlm_dim_threshold: int = 16384,
        krylov_dim: int = 40,
        n_samples: int = 16,
        metts_n_warmup: int = 4,
        chi_max: int = 24,
        ancilla_gauge: str = "hauschild_u4",
        evolver: str = "auto",
        dbeta_max: float | None = None,
        seed: int = 42,
        include_residual_van_vleck: bool = True,
        unkept_cef_thermal_mode: str = "residual_vv_only",
        strict: bool = True,
        compute_dynamics: bool = False,
        dynamics_method: str = "auto",
        chi_cool: int | None = None,
        chi_dyn: int = 32,
        t_max_meV_inv: float = _DefaultFloat(6.0),
        dt_meV_inv: float = _DefaultFloat(0.08),
        source_sites: Sequence[int] | str = "auto",
        q_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
        omegas_meV: Sequence[float] | np.ndarray | None = None,
        eta_broadening_meV: float | None = None,
        nmr_isotope: str | None = None,
        hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None = None,
        hyperfine_T_per_muB: Any = None,
        field_direction: Sequence[float] = (0.0, 0.0, 1.0),
        larmor_freq_MHz: float = 0.0,
        use_off_diagonal_correlations: bool = True,
        use_cpp: bool = True,
    ) -> MultiLevelCEFLatticeResult:
        """
        Solves finite-temperature thermodynamics, zero-double-counted Kubo susceptibility,
        and optional full 3x3 dynamical `S_{ab}(q, omega; T)` + SI Moriya NMR `1/T_1(T)` on the
        multi-level `d_keep^N` CEF + exchange lattice:
          - `method="auto"`: selects `"exact_lehmann"` for `d_keep^N <= exact_dim_threshold` (`2,048`),
            `"ftlm"` for intermediate clusters without dynamics (`d_keep^N <= ftlm_dim_threshold`),
            and `"purification"` (with `"barthel_tfd"` real-time dynamics when requested) for all
            larger multi-level lattices (`L = 10, 12, 16, 24+`, `d_keep^N >> 65,536`).
          - `method="purification"` / `"metts"`: sign-problem-free general-`d_keep` super-site TFD
            MPS Purification (Hauschild `U(d_keep^2)` ancilla gauge) or general-`d_keep` MUB METTS.
        """
        _refuse_two_kinds_of_hyperfine_couplings(hyperfine_bonds, hyperfine_T_per_muB)
        t0 = time.perf_counter()
        temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        if temps.size == 0 or np.any(temps <= 0.0):
            raise ValueError("temperatures_K must be a non-empty array of positive temperatures [K].")

        audit = audit_cef_projection_cutoff(
            self.ion_result,
            self.d_keep,
            temperatures_K=temps,
            exchange_scale_meV=self.exchange_scale_per_site_meV,
            offdiag_mixing_meV=self.offdiag_mixing_meV,
            degeneracy_tol_meV=self.degeneracy_tol_meV,
        )

        u_mode = str(unkept_cef_thermal_mode).strip().lower()
        if u_mode not in ("residual_vv_only", "none", "single_ion_differential_approx"):
            raise ValueError(
                f"Unknown unkept_cef_thermal_mode {unkept_cef_thermal_mode!r}; expected "
                f"'residual_vv_only', 'none', or 'single_ion_differential_approx'."
            )
        if u_mode == "single_ion_differential_approx" and not audit.passed_exchange_cutoff and strict:
            raise ProjectionRefusalError(
                f"Refusing single_ion_differential_approx because exchange mixes CEF levels "
                f"(||H_ex|| / Delta_CEF = {audit.exchange_over_delta_cef:.3f}); "
                f"increase d_keep >= {audit.recommended_d_keep} in LocalMultipletExpansion."
            )

        dim = self.lattice_hilbert_dim
        want_dyn = bool(
            compute_dynamics
            or nmr_isotope is not None
            or hyperfine_bonds is not None
            or hyperfine_T_per_muB is not None
        )
        m_req = str(method).strip().lower()
        if m_req == "auto":
            if dim <= int(exact_dim_threshold):
                chosen = "exact_lehmann"
            elif dim <= int(ftlm_dim_threshold) and (not want_dyn or self.num_sites < 2):
                chosen = "ftlm"
            elif self.num_sites >= 2:
                chosen = "purification"
            else:
                chosen = "exact_lehmann"
        elif m_req in ("exact", "exact_lehmann", "exact_full"):
            if dim > 4096:
                raise ValueError(
                    f"Exact multi-level Lehmann restricted to d_keep^N <= 4,096 (got {self.d_keep}^{self.num_sites} = {dim}); "
                    f"use method='purification', 'metts', or 'auto'."
                )
            chosen = "exact_lehmann"
        elif m_req == "ftlm":
            if dim > 65536:
                raise ValueError(
                    f"Multi-level FTLM statevector dimension d_keep^N = {self.d_keep}^{self.num_sites} = {dim} "
                    f"exceeds 65,536; use method='purification', 'metts', or 'auto'."
                )
            chosen = "ftlm"
        elif m_req in ("purification", "mps_purification", "tfd"):
            chosen = "purification"
        elif m_req == "metts":
            chosen = "metts"
        else:
            raise ValueError(
                f"Unknown method {method!r}; expected 'auto', 'exact_lehmann', 'ftlm', 'purification', or 'metts'."
            )

        if chosen == "exact_lehmann":
            return self._solve_exact_multilevel(
                temps,
                audit=audit,
                include_residual_van_vleck=include_residual_van_vleck,
                unkept_mode=u_mode,
                want_dyn=want_dyn,
                q_vectors=q_vectors,
                omegas_meV=omegas_meV,
                eta_broadening_meV=eta_broadening_meV,
                nmr_isotope=nmr_isotope,
                hyperfine_bonds=hyperfine_bonds,
                hyperfine_T_per_muB=hyperfine_T_per_muB,
                field_direction=field_direction,
                larmor_freq_MHz=larmor_freq_MHz,
                use_off_diagonal_correlations=use_off_diagonal_correlations,
                t0=t0,
            )

        if chosen == "ftlm":
            base_res = self._solve_ftlm_multilevel(
                temps,
                audit=audit,
                krylov_dim=krylov_dim,
                n_samples=n_samples,
                seed=seed,
                include_residual_van_vleck=include_residual_van_vleck,
                unkept_mode=u_mode,
                t0=t0,
            )
            if want_dyn and self.num_sites >= 2:
                base_res = self._attach_realtime_dynamics(
                    base_res,
                    temps=temps,
                    dynamics_method=dynamics_method,
                    chi_cool=(int(chi_cool) if chi_cool is not None else int(chi_max)),
                    chi_dyn=int(chi_dyn),
                    t_max_meV_inv=t_max_meV_inv,
                    dt_meV_inv=dt_meV_inv,
                    source_sites=source_sites,
                    q_vectors=q_vectors,
                    omegas_meV=omegas_meV,
                    eta_broadening_meV=eta_broadening_meV,
                    nmr_isotope=nmr_isotope,
                    hyperfine_bonds=hyperfine_bonds,
                    hyperfine_T_per_muB=hyperfine_T_per_muB,
                    field_direction=field_direction,
                    larmor_freq_MHz=larmor_freq_MHz,
                    use_off_diagonal_correlations=use_off_diagonal_correlations,
                    use_cpp=use_cpp,
                    t0=t0,
                )
            return base_res

        return self._solve_mps_multilevel(
            temps,
            solver_kind=chosen,
            audit=audit,
            chi_max=int(chi_max),
            ancilla_gauge=ancilla_gauge,
            evolver=evolver,
            dbeta_max=dbeta_max,
            n_samples=int(n_samples),
            metts_n_warmup=int(metts_n_warmup),
            seed=int(seed),
            include_residual_van_vleck=include_residual_van_vleck,
            unkept_mode=u_mode,
            want_dyn=want_dyn,
            dynamics_method=dynamics_method,
            chi_cool=(int(chi_cool) if chi_cool is not None else int(chi_max)),
            chi_dyn=int(chi_dyn),
            t_max_meV_inv=t_max_meV_inv,
            dt_meV_inv=dt_meV_inv,
            source_sites=source_sites,
            q_vectors=q_vectors,
            omegas_meV=omegas_meV,
            eta_broadening_meV=eta_broadening_meV,
            nmr_isotope=nmr_isotope,
            hyperfine_bonds=hyperfine_bonds,
            hyperfine_T_per_muB=hyperfine_T_per_muB,
            field_direction=field_direction,
            larmor_freq_MHz=larmor_freq_MHz,
            use_off_diagonal_correlations=use_off_diagonal_correlations,
            use_cpp=use_cpp,
            t0=t0,
        )

    def _apply_unkept_cef_correction(
        self,
        temps: np.ndarray,
        f_lat: np.ndarray,
        u_lat: np.ndarray,
        c_lat: np.ndarray,
        s_lat: np.ndarray,
        chi_retained: np.ndarray,
        *,
        include_residual_van_vleck: bool,
        unkept_mode: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """
        Combines `chi_retained` (which ALREADY contains all `P_keep x P_keep` Curie + Van Vleck!)
        with unkept-level (`n >= d_keep`) corrections WITHOUT ever double-counting `chi_VV` or
        double-counting the retained CEF states!
        """
        n_t = int(temps.size)
        zeros_33 = np.zeros((n_t, 3, 3), dtype=np.float64)
        if self.d_keep >= self.ion_result.dim or unkept_mode == "none" or not include_residual_van_vleck:
            vv_res = (
                self.unkept_residual_van_vleck_vs_T_emu_per_mol(temps)
                if (include_residual_van_vleck and unkept_mode != "none" and self.d_keep < self.ion_result.dim)
                else zeros_33
            )
            return (
                f_lat,
                u_lat,
                c_lat,
                s_lat,
                vv_res,
                zeros_33,
                chi_retained + vv_res,
                bool(include_residual_van_vleck and unkept_mode != "none"),
            )

        if unkept_mode == "residual_vv_only":
            vv_res = self.unkept_residual_van_vleck_vs_T_emu_per_mol(temps)
            return f_lat, u_lat, c_lat, s_lat, vv_res, zeros_33, chi_retained + vv_res, True

        # Approximate single-ion differential mode (`unkept_mode == "single_ion_differential_approx"`):
        # 1) Potentials: Delta F_CEF(T) = F_{ion, full}(T) - F_{ion, retained_0..d_keep-1}(T)
        betas = 1.0 / (KB_MEV_PER_K * temps)
        kbt = KB_MEV_PER_K * temps
        ev_full = self.ion_result.energies_meV
        ev_keep = self.e_keep_meV
        ev_unkept = self.e_unkept_meV

        f_out = f_lat.copy()
        u_out = u_lat.copy()
        c_out = c_lat.copy()
        s_out = s_lat.copy()
        vv_pq = np.zeros((n_t, 3, 3), dtype=np.float64)
        chi_qq = np.zeros((n_t, 3, 3), dtype=np.float64)
        chi_tot = np.zeros((n_t, 3, 3), dtype=np.float64)

        mod = self.ion_result.model
        m_unkept = [
            self.v_unkept.conj().T @ (-op) @ self.v_unkept for op in (mod.Mx, mod.My, mod.Mz)
        ]
        denom_pq = ev_unkept[None, :] - ev_keep[:, None]
        abs_de_qq = np.abs(ev_unkept[:, None] - ev_unkept[None, :])
        emin_qq = np.minimum(ev_unkept[:, None], ev_unkept[None, :])

        for ti, beta in enumerate(betas):
            b_full = np.exp(-beta * ev_full)
            b_keep = np.exp(-beta * ev_keep)
            b_unkept = np.exp(-beta * ev_unkept)
            z_full = float(np.sum(b_full))
            z_keep = float(np.sum(b_keep))
            p_keep_prob = z_keep / z_full

            # Exact single-ion full minus retained-only single-ion potentials (zero retained-level double count!)
            f_full = -kbt[ti] * math.log(z_full)
            f_ret = -kbt[ti] * math.log(z_keep)
            u1_f = float(np.sum(b_full * ev_full)) / z_full
            u2_f = float(np.sum(b_full * (ev_full ** 2))) / z_full
            u1_r = float(np.sum(b_keep * ev_keep)) / z_keep
            u2_r = float(np.sum(b_keep * (ev_keep ** 2))) / z_keep
            c_f = R_GAS_J_PER_MOL_K * (beta ** 2) * max(0.0, u2_f - u1_f ** 2)
            c_r = R_GAS_J_PER_MOL_K * (beta ** 2) * max(0.0, u2_r - u1_r ** 2)
            s_f = R_GAS_J_PER_MOL_K * (math.log(z_full) + beta * u1_f)
            s_r = R_GAS_J_PER_MOL_K * (math.log(z_keep) + beta * u1_r)

            f_out[ti] += f_full - f_ret
            u_out[ti] += u1_f - u1_r
            c_out[ti] += c_f - c_r
            s_out[ti] += s_f - s_r

            # Disjoint 3-block susceptibility assembly:
            #   chi_tot(T) = p_keep(T) * chi_retained(T) + chi_VV_{P<->Q}(T) + chi_{Q x Q}(T)
            # Notice: chi_retained(T) has NO static chi_VV(0), so chi_VV_{P<->Q}(T) is counted ONCE!
            diff_pq = (b_keep[:, None] - b_unkept[None, :]) / (denom_pq * z_full)
            kern_qq = (np.exp(-beta * emin_qq) / z_full) * beta * _expm1c(-beta * abs_de_qq)
            for a in range(3):
                for b in range(a, 3):
                    num_pq = np.real(self._m_keep_unkept[a] * np.conj(self._m_keep_unkept[b]))
                    val_pq = 2.0 * CHI_ION_MEV_TO_EMU_PER_MOL * float(np.sum(num_pq * diff_pq))
                    prod_qq = np.real(np.conj(m_unkept[a]) * m_unkept[b])
                    val_qq = CHI_ION_MEV_TO_EMU_PER_MOL * float(np.sum(prod_qq * kern_qq))
                    vv_pq[ti, a, b] = vv_pq[ti, b, a] = val_pq
                    chi_qq[ti, a, b] = chi_qq[ti, b, a] = val_qq

            chi_tot[ti] = p_keep_prob * chi_retained[ti] + vv_pq[ti] + chi_qq[ti]

        return f_out, u_out, c_out, s_out, vv_pq, chi_qq, chi_tot, True

    def _moments_between_the_levels(
        self, *, keep_sites: bool = True
    ) -> Tuple[np.ndarray, Dict[Tuple[int, int], np.ndarray], List[np.ndarray]]:
        """The levels [meV], and the matrices between them [mu_B] of the moment of every site `(component, site)` and of the total moment."""
        dim, n_sites, dk = self.lattice_hilbert_dim, self.num_sites, self.d_keep
        h_d = self.build_dense_hamiltonian_meV()
        stm_check_stopped()
        mean_d = float(np.real(np.trace(h_d))) / float(dim)
        w_c, v_eig = np.linalg.eigh(h_d - mean_d * np.eye(dim, dtype=np.complex128))
        of_sites: Dict[Tuple[int, int], np.ndarray] = {}
        total: List[np.ndarray] = [np.zeros((dim, dim), dtype=np.complex128) for _ in range(3)]
        for a in range(3):
            for j in range(n_sites):
                v_r = v_eig.reshape(dk**j, dk, dk ** (n_sites - 1 - j), dim)
                ov = np.einsum("pq,lqrn->lprn", self.moment_ops_keep_muB[a], v_r).reshape(dim, dim)
                mj_eig = v_eig.conj().T @ ov
                if keep_sites:
                    of_sites[(a, j)] = mj_eig
                total[a] += mj_eig
        return np.asarray(w_c + mean_d, dtype=np.float64), of_sites, total

    def _places_of_a_nucleus(
        self,
        lattice: _Lattice,
        *,
        hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None,
        hyperfine_T_per_muB: Any,
        field_direction: Sequence[float],
    ) -> Tuple[List[List[Tuple[int, np.ndarray]]], np.ndarray, np.ndarray]:
        """
        The equivalent places of a nucleus in the lattice, each with the ions that it feels and their hyperfine tensors [T / mu_B], the projector
        across the static field, and the weight of the components of a single moment in 1 / T1.
        """
        bonds, across, seen = _read_hyperfine_couplings(hyperfine_bonds, hyperfine_T_per_muB, field_direction, self.site_positions.shape[1])
        places = _resolve_hyperfine_site_clusters(self.site_positions, range(self.num_sites), self.num_sites, bonds, lattice.periods)
        if places is None:
            raise ValueError("No place in this lattice has an ion at the end of each of the hyperfine_bonds.")
        return places, across, seen

    def _solve_exact_multilevel(
        self,
        temps: np.ndarray,
        *,
        audit: CEFCutoffAudit,
        include_residual_van_vleck: bool,
        unkept_mode: str,
        want_dyn: bool,
        q_vectors: Sequence[Sequence[float]] | np.ndarray | None,
        omegas_meV: Sequence[float] | np.ndarray | None,
        eta_broadening_meV: float | None,
        nmr_isotope: str | None,
        hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None,
        hyperfine_T_per_muB: Any,
        field_direction: Sequence[float],
        larmor_freq_MHz: float,
        use_off_diagonal_correlations: bool = True,
        t0: float,
    ) -> MultiLevelCEFLatticeResult:
        dim = self.lattice_hilbert_dim
        n_sites = self.num_sites
        dk = self.d_keep
        n_t = int(temps.size)
        betas = 1.0 / (KB_MEV_PER_K * temps)
        kbt = KB_MEV_PER_K * temps

        with scoped_solver_run(
            action="multilevel_cef_lattice",
            family=self.ion_result.spec.shell,
            solver="exact_multilevel_lehmann",
        ) as (run_node, is_top):
            if is_top:
                run_node.init_finite_temperature(
                    temps,
                    solver="exact_multilevel_lehmann",
                    total_units=max(1, n_t),
                    total_samples=0,
                    phase="exact_multilevel_diag",
                    backend="python",
                )
            e_raw, site_m_eig, m_tot_eig = self._moments_between_the_levels(keep_sites=want_dyn)
            e0 = float(e_raw[0])
            e_rel = e_raw - e0
            span = float(e_rel[-1] - e_rel[0])

            f_site = np.zeros(n_t, dtype=np.float64)
            u_site = np.zeros(n_t, dtype=np.float64)
            c_mol = np.zeros(n_t, dtype=np.float64)
            s_mol = np.zeros(n_t, dtype=np.float64)
            mag_site = np.zeros((n_t, 3), dtype=np.float64)
            chi_ret = np.zeros((n_t, 3, 3), dtype=np.float64)

            emin_mat = np.minimum(e_rel[:, None], e_rel[None, :])
            abs_de = np.abs(e_rel[:, None] - e_rel[None, :])

            for ti, beta in enumerate(betas):
                bol = np.exp(-beta * e_rel)
                z_p = float(np.sum(bol))
                p_n = bol / z_p
                lz = math.log(z_p)

                f_site[ti] = (e0 - kbt[ti] * lz) / float(n_sites)
                u1 = float(np.sum(p_n * e_raw))
                u1_rel = float(np.sum(p_n * e_rel))
                u2_rel = float(np.sum(p_n * (e_rel ** 2)))
                u_site[ti] = u1 / float(n_sites)
                c_mol[ti] = R_GAS_J_PER_MOL_K * (beta ** 2) * max(0.0, u2_rel - u1_rel ** 2) / float(n_sites)
                s_mol[ti] = R_GAS_J_PER_MOL_K * (lz + beta * u1_rel) / float(n_sites)

                m_tot_avg = np.array(
                    [float(np.sum(p_n * np.real(np.diag(m_tot_eig[a])))) for a in range(3)],
                    dtype=np.float64,
                )
                mag_site[ti] = m_tot_avg / float(n_sites)

                kern = (np.exp(-beta * emin_mat) / z_p) * beta * _expm1c(-beta * abs_de)
                for a in range(3):
                    for b in range(a, 3):
                        prod = np.real(np.conj(m_tot_eig[a]) * m_tot_eig[b])
                        val_ion = (float(np.sum(prod * kern)) - beta * m_tot_avg[a] * m_tot_avg[b]) / float(n_sites)
                        chi_ret[ti, a, b] = chi_ret[ti, b, a] = CHI_ION_MEV_TO_EMU_PER_MOL * val_ion

            f_fin, u_fin, c_fin, s_fin, vv_res, chi_qq, chi_tot, vv_inc = self._apply_unkept_cef_correction(
                temps,
                f_site,
                u_site,
                c_mol,
                s_mol,
                chi_ret,
                include_residual_van_vleck=include_residual_van_vleck,
                unkept_mode=unkept_mode,
            )
            chi_iso = np.trace(chi_tot, axis1=1, axis2=2) / 3.0

            qs_out = None
            omegas_out = None
            sqw_comp = None
            sqw_tot = None
            chi_im = None
            sqw_ten = None
            chi_im_ten = None
            sum_rule_err = 0.0
            kms_err = 0.0
            nmr_iso_out = None
            nmr_t1 = None
            nmr_t1t = None
            nmr_t1_diag = None
            nmr_t1_off = None
            # Default broadening: 0.2 J for the largest coupling J between the ions. The spectrum needs a frequency grid that reaches to the
            # crystal-field levels and keeps at least 0.8 % of this range. 1 / T1 is a sum over the levels at a single frequency: 0.2 J for
            # the coupling that decides the relaxation.
            slow, group, factor = 0.0, 1, 1.0
            unrelaxed: Tuple[_Unrelaxed, ...] = ()
            if want_dyn and n_sites >= 2:
                ext = self.to_extracted_purification_hamiltonian(include_metadata_van_vleck=False)
                slow, _, unrelaxed, group = _slow_couplings_of_low_levels(ext)
                slow, factor = min(_coupling_of_low_levels(ext), slow), _EnergyScales.of(ext).factor
            if eta_broadening_meV is None:
                eta = max(0.20 * factor, 0.008 * span)
                eta_rate = 0.20 * slow if slow > 0.0 else eta
            else:
                eta = eta_rate = float(eta_broadening_meV)
                if not math.isfinite(eta) or eta <= 0.0:
                    raise ValueError(f"eta_broadening_meV must be finite and strictly positive, got {eta_broadening_meV!r}.")

            lattice: _Lattice | None = None
            if want_dyn:
                if q_vectors is None:
                    lattice = _lattice_of(self, n_sites, self.site_positions.shape[1])
                    nq = n_sites if lattice.periods and n_sites >= 4 else max(n_sites, 8)
                    if self.site_positions.shape[1] == 1:
                        m_g = np.arange(nq, dtype=np.float64)
                        q1 = 2.0 * math.pi * m_g / float(nq)
                        q1 = np.where(q1 > math.pi + 1.0e-12, q1 - 2.0 * math.pi, q1)
                        qs_out = q1.reshape(nq, 1)
                    else:
                        qs_out = np.zeros((1, self.site_positions.shape[1]), dtype=np.float64)
                else:
                    from .thermo_dynamics import _read_q_vectors

                    qs_out = _read_q_vectors(q_vectors, self.site_positions.shape[1])
                    lattice = _lattice_of(self, n_sites, self.site_positions.shape[1], qs_out)
                n_q = int(qs_out.shape[0])

                if omegas_meV is None:
                    w_lim = max(5.0 * factor, 1.30 * span + 5.0 * eta)
                    omegas_out = _default_frequencies(w_lim, eta, math.inf, "LocalMultipletExpansion.solve")
                else:
                    omegas_out = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
                n_w = int(omegas_out.size)
                pref_gauss = math.sqrt(2.0 * math.pi) / eta

                sqw_comp = np.zeros((n_t, 3, n_q, n_w), dtype=np.float64)
                sqw_ten = np.zeros((n_t, 3, 3, n_q, n_w), dtype=np.complex128)
                de_mat = e_rel[:, None] - e_rel[None, :]  # row m_f (final), col n_i (initial): E_{m_f} - E_{n_i}
                exact_m0_q = np.zeros((n_t, 3, n_q), dtype=np.float64)
                kms_num = 0.0
                kms_den = 0.0

                need_t1 = nmr_isotope is not None or hyperfine_bonds is not None or hyperfine_T_per_muB is not None
                omega0_meV = abs(float(larmor_freq_MHz)) / MEV_TO_MHZ
                sqw_comp_neg_w = np.zeros_like(sqw_comp)
                sqw_ten_neg_w = np.zeros_like(sqw_ten)

                for iq in range(n_q):
                    phases_q = np.exp(-1j * (self.site_positions @ qs_out[iq])) / math.sqrt(float(n_sites))
                    mq_eig_3 = [np.zeros((dim, dim), dtype=np.complex128) for _ in range(3)]
                    for a in range(3):
                        for j in range(n_sites):
                            mq_eig_3[a] += phases_q[j] * site_m_eig[(a, j)]

                    for ti, beta in enumerate(betas):
                        bol = np.exp(-beta * e_rel)
                        p_n = bol / float(np.sum(bol))
                        # Column = initial state n_i, Row = final state m_f:
                        # (dM_{q, a}^T)[m_f, n_i] == <n_i | dM_{q, a} | m_f>
                        # And dM_{-q, a} = dM_{q, a}^dag => <n_i | dM_{-q, a} | m_f> = conj(dM_{q, a}[m_f, n_i])
                        mq_tr_3: List[np.ndarray] = []
                        mq_neg_tr_3: List[np.ndarray] = []
                        for a in range(3):
                            mq_mean = np.sum(p_n * np.diag(mq_eig_3[a]))
                            mq_conn = mq_eig_3[a] - np.diag(np.full(dim, mq_mean, dtype=np.complex128))
                            mq_tr_3.append(mq_conn.T)
                            mq_neg_tr_3.append(np.conj(mq_conn))

                        for a in range(3):
                            mod_sq = (mq_tr_3[a].real ** 2) + (mq_tr_3[a].imag ** 2)
                            w_poles = mod_sq * p_n[None, :]
                            exact_m0_q[ti, a, iq] = float(np.sum(w_poles))

                            if iq == 0:
                                # Identity check (Hermitian dM + Boltzmann p): self-consistency guard only.
                                safe = np.abs(beta * de_mat) <= 40.0
                                if np.any(safe):
                                    lhs = w_poles.T[safe]
                                    rhs = np.exp(-beta * de_mat[safe]) * w_poles[safe]
                                    kms_num = max(kms_num, float(np.max(np.abs(lhs - rhs))))
                                    kms_den = max(kms_den, float(np.max(np.abs(rhs))))

                            nz = w_poles > 1.0e-18
                            if np.any(nz):
                                poles_f = de_mat[nz]
                                wf_nz = w_poles[nz]
                                g_mat_w = pref_gauss * np.exp(
                                    -0.5 * (((omegas_out[None, :] - poles_f[:, None]) / eta) ** 2)
                                )
                                s_aa_w = wf_nz @ g_mat_w
                                sqw_comp[ti, a, iq] = s_aa_w
                                sqw_ten[ti, a, a, iq] = s_aa_w

                            # Exact (-q, -w) correlator directly from dM_{-q, a} = dM_{q, a}^dag
                            w_poles_neg = mod_sq.T * p_n[None, :]
                            nz_neg = w_poles_neg > 1.0e-18
                            if np.any(nz_neg):
                                poles_neg = de_mat[nz_neg]
                                wf_neg = w_poles_neg[nz_neg]
                                g_mat_neg_w = pref_gauss * np.exp(
                                    -0.5 * (((-omegas_out[None, :] - poles_neg[:, None]) / eta) ** 2)
                                )
                                s_aa_neg = wf_neg @ g_mat_neg_w
                                sqw_comp_neg_w[ti, a, iq] = s_aa_neg
                                sqw_ten_neg_w[ti, a, a, iq] = s_aa_neg

                        for a in range(3):
                            for b in range(a + 1, 3):
                                # W_{ab}[m_f, n_i] = p_{n_i} <n_i | dM_{q, a} | m_f> <m_f | dM_{q, b}^dag | n_i>
                                w_ab = (mq_tr_3[a] * np.conj(mq_tr_3[b])) * p_n[None, :]
                                nz_ab = np.abs(w_ab) > 1.0e-18
                                if np.any(nz_ab):
                                    poles_ab = de_mat[nz_ab]
                                    wf_ab = w_ab[nz_ab]
                                    g_ab_w = pref_gauss * np.exp(
                                        -0.5 * (((omegas_out[None, :] - poles_ab[:, None]) / eta) ** 2)
                                    )
                                    s_ab_w = wf_ab @ g_ab_w
                                    sqw_ten[ti, a, b, iq] = s_ab_w
                                    sqw_ten[ti, b, a, iq] = np.conj(s_ab_w)
                                w_ab_neg = (mq_neg_tr_3[a] * np.conj(mq_neg_tr_3[b])) * p_n[None, :]
                                nz_ab_neg = np.abs(w_ab_neg) > 1.0e-18
                                if np.any(nz_ab_neg):
                                    poles_ab_neg = de_mat[nz_ab_neg]
                                    wf_ab_neg = w_ab_neg[nz_ab_neg]
                                    g_ab_neg = pref_gauss * np.exp(
                                        -0.5 * (((-omegas_out[None, :] - poles_ab_neg[:, None]) / eta) ** 2)
                                    )
                                    s_ab_neg = wf_ab_neg @ g_ab_neg
                                    sqw_ten_neg_w[ti, a, b, iq] = s_ab_neg
                                    sqw_ten_neg_w[ti, b, a, iq] = np.conj(s_ab_neg)

                sqw_ten = _project_hermitian_3x3_psd(sqw_ten.transpose(0, 3, 4, 1, 2)).transpose(0, 3, 4, 1, 2)
                sqw_ten_neg_w = _project_hermitian_3x3_psd(sqw_ten_neg_w.transpose(0, 3, 4, 1, 2)).transpose(0, 3, 4, 1, 2)
                sqw_tot = np.sum(sqw_comp, axis=1)
                chi_im = 0.5 * (sqw_comp - sqw_comp_neg_w)
                sqw_ba_neg = np.swapaxes(sqw_ten_neg_w, 1, 2)
                chi_im_ten = 0.5 * (sqw_ten - sqw_ba_neg)

                dw = np.gradient(omegas_out) if n_w > 1 else np.array([math.nan])  # one frequency: no integral, no sum rule
                num_m0 = np.sum(sqw_comp * dw[None, None, None, :], axis=3) / (2.0 * math.pi)
                sum_rule_err = float(np.max(np.abs(num_m0 - exact_m0_q) / np.maximum(1.0e-12, exact_m0_q)))
                kms_err = kms_num / max(1.0e-15, kms_den)

                if need_t1:
                    nmr_iso_out = str(nmr_isotope or "63Cu")
                    # The mean over the places of the nucleus, each with the field of its own ions: exact for all positions, whether or not
                    # q_vectors covers the Brillouin zone.
                    sources, own_coupling = site_m_eig, hyperfine_T_per_muB
                    places, _, seen = self._places_of_a_nucleus(
                        lattice,
                        hyperfine_bonds=hyperfine_bonds,
                        hyperfine_T_per_muB=hyperfine_T_per_muB,
                        field_direction=field_direction,
                    )
                    if hyperfine_bonds is not None:
                        own_coupling = 1.0  # the field itself
                        sources = {
                            (a, k): sum(
                                (x * site_m_eig[b, j] for j, tensor in place for b, x in enumerate(tensor[a]) if x != 0.0),
                                np.zeros((dim, dim), dtype=np.complex128),
                            )
                            for a in range(3)
                            for k, place in enumerate(places)
                        }
                    # The other two broadenings tell how much 1 / T1 depends on it.
                    etas_rate = _BROADENINGS * eta_rate
                    t1_sqw_33 = _spectrum_of_the_levels(e_rel, sources, np.eye(len(places)), temps, [omega0_meV], etas_rate)[..., 0]
                    t1_sqw_33 = np.mean(t1_sqw_33, axis=-1, keepdims=True)
                    t1_d, broader, finer = (
                        _compute_si_moriya_nmr_t1(
                            temperatures_K=temps,
                            omegas_meV=omegas_out,
                            q_vectors=np.zeros((1, self.site_positions.shape[1])),
                            components=("x", "y", "z"),
                            wightman_qt_3=None,
                            sqw_tensor_33_at_w0=t1_sqw_33[k],
                            use_off_diagonal_correlations=use_off_diagonal_correlations,
                            times_meV_inv=np.array([0.0, 1.0], dtype=np.float64),
                            eta_meV=eta_k,
                            isotope=nmr_iso_out,
                            hyperfine_T_per_muB=own_coupling,
                            field_direction=field_direction,
                            larmor_freq_MHz=larmor_freq_MHz,
                        )
                        for k, eta_k in enumerate(etas_rate)
                    )
                    if eta_broadening_meV is None:
                        _warn_if_the_broadening_sets_the_rate(
                            _resolution_of_lines(*(x["inv_t1_s_inv"] for x in (t1_d, broader, finer))),
                            temps,
                            eta_rate,
                            (slow, 0.0, unrelaxed, group),
                            "LocalMultipletExpansion.solve (exact_lehmann)",
                            seen=seen,
                        )
                    nmr_t1 = np.asarray(t1_d["inv_t1_s_inv"], dtype=np.float64)
                    nmr_t1t = np.asarray(t1_d["inv_t1_T_s_inv_K_inv"], dtype=np.float64)
                    nmr_t1_diag = np.asarray(t1_d["inv_t1_diagonal_only_s_inv"], dtype=np.float64)
                    nmr_t1_off = np.asarray(t1_d["off_diagonal_contribution_s_inv"], dtype=np.float64)

            if is_top:
                run_node.publish_python_finite_temperature(
                    phase="completed",
                    completed_units=max(1, n_t),
                    total_units=max(1, n_t),
                    state_label="done",
                    u_per_site_meV=u_fin,
                    c_J_mol_K=c_fin,
                    s_J_mol_K=s_fin,
                    chi_iso_emu_mol=chi_iso,
                    backend="python",
                )

        # is_exact == True ONLY when NO CEF levels were discarded (`d_keep == source_ion_dim`)!
        is_truly_exact = self.d_keep == self.ion_result.dim
        zeros_t = np.zeros(n_t, dtype=np.float64)
        return MultiLevelCEFLatticeResult(
            method_used="exact_multilevel_lehmann",
            is_exact=is_truly_exact,
            shell=self.ion_result.spec.shell,
            num_sites=n_sites,
            d_keep=dk,
            source_ion_dim=self.ion_result.dim,
            lattice_hilbert_dim=dim,
            unkept_cef_thermal_mode=unkept_mode,
            cef_cutoff_audit=audit,
            temperatures_K=temps,
            free_energy_per_site_meV=f_fin,
            internal_energy_per_site_meV=u_fin,
            specific_heat_J_per_mol_K=c_fin,
            entropy_J_per_mol_K=s_fin,
            magnetization_per_site_muB=mag_site,
            chi_retained_lattice_emu_per_mol=chi_ret,
            chi_unkept_residual_vv_emu_per_mol=vv_res,
            chi_unkept_excited_approx_emu_per_mol=chi_qq,
            chi_kubo_tensor_emu_per_mol=chi_tot,
            chi_iso_emu_per_mol=chi_iso,
            van_vleck_included=vv_inc,
            internal_energy_err_meV=zeros_t,
            specific_heat_err_J_per_mol_K=zeros_t,
            chi_iso_err_emu_per_mol=zeros_t,
            krylov_truncation_rel_audit=0.0,
            q_vectors=qs_out,
            omegas_meV=omegas_out,
            eta_broadening_meV=eta,
            sqw_components=sqw_comp,
            sqw_total=sqw_tot,
            chi_imag_components=chi_im,
            sqw_tensor=sqw_ten,
            chi_imag_tensor=chi_im_ten,
            zeroth_moment_sum_rule_rel_error=sum_rule_err,
            kms_detailed_balance_rel_error=kms_err,
            nmr_isotope=nmr_iso_out,
            nmr_inv_t1_s_inv=nmr_t1,
            nmr_inv_t1_T_s_inv_K_inv=nmr_t1t,
            nmr_inv_t1_diagonal_only_s_inv=nmr_t1_diag,
            nmr_off_diagonal_t1_contribution_s_inv=nmr_t1_off,
            nmr_eta_broadening_meV=(eta_rate if nmr_t1 is not None else None),
            _eta_of_the_rates=(eta_rate if want_dyn else None),
            _slow_couplings_meV=((slow, 0.0, unrelaxed, group) if want_dyn and eta_broadening_meV is None else None),
            _source=(self if want_dyn else None),
            _lattice=lattice,
            dynamics_method_used=("exact_multilevel_lehmann" if want_dyn else None),
            backend_used="python_exact_ed",
            elapsed_s=time.perf_counter() - t0,
        )

    def _solve_ftlm_multilevel(
        self,
        temps: np.ndarray,
        *,
        audit: CEFCutoffAudit,
        krylov_dim: int,
        n_samples: int,
        seed: int,
        include_residual_van_vleck: bool,
        unkept_mode: str,
        t0: float,
    ) -> MultiLevelCEFLatticeResult:
        """Stochastic two-Krylov FTLM on `d_keep^N` (`is_exact=False`, with Jackknife + Krylov audits)."""
        rng = np.random.default_rng(int(seed))
        dim = self.lattice_hilbert_dim
        n_sites = self.num_sites
        n_t = int(temps.size)
        betas = 1.0 / (KB_MEV_PER_K * temps)
        kbt = KB_MEV_PER_K * temps
        r_samp = max(2, int(n_samples))
        m_kry = max(6, min(int(krylov_dim), dim))
        m_sub = max(4, int(round(0.75 * m_kry)))

        samples_data = []
        e_min = float("inf")
        with scoped_solver_run(
            action="multilevel_cef_lattice",
            family=self.ion_result.spec.shell,
            solver="multilevel_ftlm",
        ) as (run_node, is_top):
            if is_top:
                run_node.init_finite_temperature(
                    temps,
                    solver="multilevel_ftlm",
                    total_units=r_samp,
                    total_samples=r_samp,
                    phase="multilevel_ftlm",
                    backend="python",
                )
            for _ in range(r_samp):
                stm_check_stopped()
                rv = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
                rv *= math.sqrt(float(dim)) / max(1.0e-15, float(np.linalg.norm(rv)))
                ew1, rv1, ov1, _ = _reorth_lanczos_basis_and_ritz(self.apply_hamiltonian_meV, rv, m_kry)
                ew_sub, _, ov_sub, _ = _reorth_lanczos_basis_and_ritz(self.apply_hamiltonian_meV, rv, m_sub)
                if ew1.size > 0:
                    e_min = min(e_min, float(ew1[0]))
                m_rv1 = [
                    np.column_stack([self.apply_total_moment_muB(a, rv1[:, j]) for j in range(ew1.size)])
                    for a in range(3)
                ]
                sec_3 = []
                for b in range(3):
                    mr_b = self.apply_total_moment_muB(b, rv)
                    ew2, rv2, ov2, nrm2 = _reorth_lanczos_basis_and_ritz(self.apply_hamiltonian_meV, mr_b, m_kry)
                    sec_3.append((ew2, rv2, ov2 * nrm2, nrm2, mr_b))
                samples_data.append((ew1, rv1, ov1 * math.sqrt(float(dim)), ew_sub, (np.abs(ov_sub) ** 2) * float(dim), m_rv1, sec_3))

            z_rep = np.zeros((r_samp, n_t), dtype=np.float64)
            e1_rep = np.zeros((r_samp, n_t), dtype=np.float64)
            e2_rep = np.zeros((r_samp, n_t), dtype=np.float64)
            m1_rep = np.zeros((r_samp, n_t, 3), dtype=np.float64)
            chi_num_rep = np.zeros((r_samp, n_t, 3, 3), dtype=np.float64)
            z_sub_tot = np.zeros(n_t, dtype=np.float64)
            e1_sub_tot = np.zeros(n_t, dtype=np.float64)

            for s_i, (ew1, rv1, w_amp1, ew_sub, w_sub_sq, m_rv1, sec_3) in enumerate(samples_data):
                de1 = ew1 - e_min
                w_sq = (w_amp1.real ** 2) + (w_amp1.imag ** 2)
                de_sub = ew_sub - e_min
                for ti, beta in enumerate(betas):
                    bol = np.exp(-beta * de1) * w_sq
                    z_rep[s_i, ti] = float(np.sum(bol))
                    e1_rep[s_i, ti] = float(np.sum(bol * ew1))
                    e2_rep[s_i, ti] = float(np.sum(bol * (ew1 ** 2)))
                    bol_sub = np.exp(-beta * de_sub) * w_sub_sq
                    z_sub_tot[ti] += float(np.sum(bol_sub)) / float(r_samp)
                    e1_sub_tot[ti] += float(np.sum(bol_sub * ew_sub)) / float(r_samp)

                for a in range(3):
                    mr_a = sec_3[a][4]
                    wt_m = np.real(w_amp1 * (rv1.conj().T @ mr_a))
                    for ti, beta in enumerate(betas):
                        m1_rep[s_i, ti, a] = float(np.sum(np.exp(-beta * de1) * wt_m))

                for b in range(3):
                    ew2, rv2, amp2, nrm2, _ = sec_3[b]
                    if nrm2 <= 1.0e-14 or ew2.size == 0:
                        continue
                    de2 = ew2 - e_min
                    emin_jk = np.minimum(de2[:, None], de1[None, :])
                    abs_djk = np.abs(de2[:, None] - de1[None, :])
                    for a in range(3):
                        o_kj = (rv2.conj().T @ m_rv1[a]).conj()
                        w_kj = np.real(amp2[:, None] * o_kj * w_amp1[None, :])
                        for ti, beta in enumerate(betas):
                            kern = np.exp(-beta * emin_jk) * beta * _expm1c(-beta * abs_djk)
                            chi_num_rep[s_i, ti, a, b] = float(np.sum(w_kj * kern))

            z_mean = np.mean(z_rep, axis=0)
            e1_mean = np.mean(e1_rep, axis=0)
            e2_mean = np.mean(e2_rep, axis=0)
            lz = np.log(np.maximum(1.0e-300, z_mean))
            u_tot = e1_mean / z_mean
            var_e = np.maximum(0.0, e2_mean / z_mean - u_tot ** 2)

            f_site = (e_min - kbt * lz) / float(n_sites)
            u_site = u_tot / float(n_sites)
            c_mol = R_GAS_J_PER_MOL_K * (betas ** 2) * var_e / float(n_sites)
            s_mol = R_GAS_J_PER_MOL_K * (lz + betas * (u_tot - e_min)) / float(n_sites)
            m_avg = np.mean(m1_rep, axis=0) / z_mean[:, None]
            mag_site = m_avg / float(n_sites)

            u_sub_site = (e1_sub_tot / np.maximum(1.0e-300, z_sub_tot)) / float(n_sites)
            krylov_audit = float(
                np.max(np.abs(u_site - u_sub_site) / np.maximum(1.0e-3, np.abs(u_site)))
            )

            chi_ret = np.zeros((n_t, 3, 3), dtype=np.float64)
            num_mean = np.mean(chi_num_rep, axis=0)
            for ti, beta in enumerate(betas):
                sym_n = 0.5 * (num_mean[ti] + num_mean[ti].T) / (z_mean[ti] * float(n_sites))
                disc = (beta / float(n_sites)) * np.outer(m_avg[ti], m_avg[ti])
                chi_ret[ti] = CHI_ION_MEV_TO_EMU_PER_MOL * (sym_n - disc)

            jk_pref = math.sqrt(float(r_samp - 1))
            u_jk = np.zeros((r_samp, n_t), dtype=np.float64)
            c_jk = np.zeros((r_samp, n_t), dtype=np.float64)
            chi_jk = np.zeros((r_samp, n_t), dtype=np.float64)
            for s_i in range(r_samp):
                z_l = (np.sum(z_rep, axis=0) - z_rep[s_i]) / float(r_samp - 1)
                e1_l = (np.sum(e1_rep, axis=0) - e1_rep[s_i]) / float(r_samp - 1)
                e2_l = (np.sum(e2_rep, axis=0) - e2_rep[s_i]) / float(r_samp - 1)
                u_l = e1_l / z_l
                v_l = np.maximum(0.0, e2_l / z_l - u_l ** 2)
                u_jk[s_i] = u_l / float(n_sites)
                c_jk[s_i] = R_GAS_J_PER_MOL_K * (betas ** 2) * v_l / float(n_sites)
                num_l = (np.sum(chi_num_rep, axis=0) - chi_num_rep[s_i]) / float(r_samp - 1)
                m1_l = ((np.sum(m1_rep, axis=0) - m1_rep[s_i]) / float(r_samp - 1)) / z_l[:, None]
                for ti, beta in enumerate(betas):
                    sym_l = 0.5 * (num_l[ti] + num_l[ti].T) / (z_l[ti] * float(n_sites))
                    disc_l = (beta / float(n_sites)) * np.outer(m1_l[ti], m1_l[ti])
                    chi_jk[s_i, ti] = float(np.trace(CHI_ION_MEV_TO_EMU_PER_MOL * (sym_l - disc_l))) / 3.0

            u_err = jk_pref * np.std(u_jk, axis=0, ddof=0)
            c_err = jk_pref * np.std(c_jk, axis=0, ddof=0)
            chi_err = jk_pref * np.std(chi_jk, axis=0, ddof=0)

            f_fin, u_fin, c_fin, s_fin, vv_res, chi_qq, chi_tot, vv_inc = self._apply_unkept_cef_correction(
                temps,
                f_site,
                u_site,
                c_mol,
                s_mol,
                chi_ret,
                include_residual_van_vleck=include_residual_van_vleck,
                unkept_mode=unkept_mode,
            )
            chi_iso = np.trace(chi_tot, axis1=1, axis2=2) / 3.0

            if is_top:
                run_node.publish_python_finite_temperature(
                    phase="completed",
                    completed_units=r_samp,
                    total_units=r_samp,
                    state_label="done",
                    u_per_site_meV=u_fin,
                    c_J_mol_K=c_fin,
                    s_J_mol_K=s_fin,
                    chi_iso_emu_mol=chi_iso,
                    backend="python",
                )

        return MultiLevelCEFLatticeResult(
            method_used="multilevel_ftlm",
            is_exact=False,
            shell=self.ion_result.spec.shell,
            num_sites=n_sites,
            d_keep=self.d_keep,
            source_ion_dim=self.ion_result.dim,
            lattice_hilbert_dim=dim,
            unkept_cef_thermal_mode=unkept_mode,
            cef_cutoff_audit=audit,
            temperatures_K=temps,
            free_energy_per_site_meV=f_fin,
            internal_energy_per_site_meV=u_fin,
            specific_heat_J_per_mol_K=c_fin,
            entropy_J_per_mol_K=s_fin,
            magnetization_per_site_muB=mag_site,
            chi_retained_lattice_emu_per_mol=chi_ret,
            chi_unkept_residual_vv_emu_per_mol=vv_res,
            chi_unkept_excited_approx_emu_per_mol=chi_qq,
            chi_kubo_tensor_emu_per_mol=chi_tot,
            chi_iso_emu_per_mol=chi_iso,
            van_vleck_included=vv_inc,
            internal_energy_err_meV=u_err,
            specific_heat_err_J_per_mol_K=c_err,
            chi_iso_err_emu_per_mol=chi_err,
            krylov_truncation_rel_audit=krylov_audit,
            elapsed_s=time.perf_counter() - t0,
        )

    def _attach_realtime_dynamics(
        self,
        base_res: MultiLevelCEFLatticeResult,
        *,
        temps: np.ndarray,
        dynamics_method: str,
        chi_cool: int,
        chi_dyn: int,
        t_max_meV_inv: float,
        dt_meV_inv: float,
        source_sites: Sequence[int] | str,
        q_vectors: Sequence[Sequence[float]] | np.ndarray | None,
        omegas_meV: Sequence[float] | np.ndarray | None,
        eta_broadening_meV: float | None,
        nmr_isotope: str | None,
        hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None,
        hyperfine_T_per_muB: Any,
        field_direction: Sequence[float],
        larmor_freq_MHz: float,
        use_off_diagonal_correlations: bool,
        use_cpp: bool,
        t0: float,
    ) -> MultiLevelCEFLatticeResult:
        dm_low = str(dynamics_method).strip().lower()
        dyn_meth = (
            ("exact_lehmann" if self.lattice_hilbert_dim <= 256 else "barthel_tfd")
            if dm_low == "auto"
            else dm_low
        )
        dyn_out = run_finite_t_spin_dynamics(
            self,
            temps,
            method=dyn_meth,
            chi_cool=int(chi_cool),
            chi_dyn=int(chi_dyn),
            t_max_meV_inv=t_max_meV_inv,
            dt_meV_inv=dt_meV_inv,
            source_sites=source_sites,
            q_vectors=q_vectors,
            omegas_meV=omegas_meV,
            eta_broadening_meV=eta_broadening_meV,
            nmr_isotope=nmr_isotope,
            hyperfine_bonds=hyperfine_bonds,
            hyperfine_T_per_muB=hyperfine_T_per_muB,
            field_direction=field_direction,
            larmor_freq_MHz=larmor_freq_MHz,
            use_off_diagonal_correlations=use_off_diagonal_correlations,
            use_cpp=use_cpp,
        )
        base_res.q_vectors = dyn_out.q_vectors
        base_res.omegas_meV = dyn_out.omegas_meV
        base_res.eta_broadening_meV = dyn_out.eta_broadening_meV
        base_res.sqw_components = dyn_out.sqw_components
        base_res.sqw_total = dyn_out.sqw_total
        base_res.chi_imag_components = dyn_out.chi_imag_components
        base_res.sqw_tensor = dyn_out.sqw_tensor
        base_res.chi_imag_tensor = dyn_out.chi_imag_tensor
        base_res.kms_detailed_balance_rel_error = float(
            dyn_out.tensor_kms_antisym_error
            if dyn_out.tensor_kms_antisym_error is not None
            else dyn_out.detailed_balance_max_rel_error
        )
        base_res.nmr_isotope = dyn_out.nmr_isotope
        base_res.nmr_inv_t1_s_inv = dyn_out.nmr_inv_t1_s_inv
        base_res.nmr_inv_t1_T_s_inv_K_inv = dyn_out.nmr_inv_t1_T_s_inv_K_inv
        base_res.nmr_inv_t1_diagonal_only_s_inv = dyn_out.nmr_inv_t1_diagonal_only_s_inv
        base_res.nmr_off_diagonal_t1_contribution_s_inv = dyn_out.nmr_off_diagonal_t1_contribution_s_inv
        base_res.nmr_eta_broadening_meV = dyn_out.nmr_eta_broadening_meV
        base_res._eta_of_the_rates = dyn_out._eta_of_the_rates
        base_res._slow_couplings_meV = dyn_out._slow_couplings_meV
        base_res._source = dyn_out
        base_res._lattice = dyn_out._lattice
        base_res.dynamics_method_used = dyn_out.method_used
        base_res.elapsed_s = time.perf_counter() - t0
        return base_res

    def _solve_mps_multilevel(
        self,
        temps: np.ndarray,
        *,
        solver_kind: str,
        audit: CEFCutoffAudit,
        chi_max: int,
        ancilla_gauge: str,
        evolver: str,
        dbeta_max: float | None,
        n_samples: int,
        metts_n_warmup: int,
        seed: int,
        include_residual_van_vleck: bool,
        unkept_mode: str,
        want_dyn: bool,
        dynamics_method: str,
        chi_cool: int,
        chi_dyn: int,
        t_max_meV_inv: float,
        dt_meV_inv: float,
        source_sites: Sequence[int] | str,
        q_vectors: Sequence[Sequence[float]] | np.ndarray | None,
        omegas_meV: Sequence[float] | np.ndarray | None,
        eta_broadening_meV: float | None,
        nmr_isotope: str | None,
        hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None,
        hyperfine_T_per_muB: Any,
        field_direction: Sequence[float],
        larmor_freq_MHz: float,
        use_off_diagonal_correlations: bool,
        use_cpp: bool,
        t0: float,
    ) -> MultiLevelCEFLatticeResult:
        """
        Scales multi-level `d_keep >= 2` CEF + exchange lattices to `L = 10, 12, 16, 24+` sites
        via super-site TFD MPS Purification (`solver_kind == 'purification'`) or general-`d_keep`
        MUB METTS (`solver_kind == 'metts'`), keeping `include_metadata_van_vleck=False` inside
        the MPS call so `_apply_unkept_cef_correction` adds `chi_unkept_residual_vv_emu_per_mol(T)`
        exactly once with zero `chi_VV` double-counting!
        """
        n_t = int(temps.size)
        zeros_t = np.zeros(n_t, dtype=np.float64)
        kbt = KB_MEV_PER_K * temps

        if solver_kind == "purification":
            gauge_eff = (
                "hauschild_u4"
                if str(ancilla_gauge).strip().lower() in ("auto", "hauschild", "hauschild_u1")
                else ancilla_gauge
            )
            pu = run_purification_thermodynamics(
                self,
                temps,
                chi_max=int(chi_max),
                ancilla_gauge=gauge_eff,
                use_u1_symmetry=False,
                evolver=evolver,
                dbeta_max=dbeta_max,
                include_metadata_van_vleck=False,
                compute_susceptibility=True,
                use_cpp=use_cpp,
            )
            f_lat = pu.free_energy_per_site_meV
            u_lat = pu.internal_energy_per_site_meV
            c_lat = pu.specific_heat_J_per_mol_K
            s_lat = pu.entropy_J_per_mol_K
            mag_site = pu.magnetization_per_site_muB.copy()
            chi_ret = pu.chi_kubo_tensor_emu_per_mol
            u_err = np.full(n_t, np.nan, dtype=np.float64)
            c_err = np.full(n_t, np.nan, dtype=np.float64)
            chi_err = np.full(n_t, np.nan, dtype=np.float64)
            half_s = pu.half_cut_entropies
            max_chi_arr = pu.max_bond_dims_used
            meth_label = "multilevel_purification"
            backend_str = pu.backend_used
            mps_converged = bool(getattr(pu, "converged", True))
            mps_warnings = tuple(str(w) for w in getattr(pu, "warnings", ()))
        else:
            mt = run_metts_thermodynamics(
                self,
                temps,
                chi_max=int(chi_max),
                n_samples=int(n_samples),
                n_warmup=int(metts_n_warmup),
                evolver=evolver,
                dbeta_max=dbeta_max,
                include_metadata_van_vleck=False,
                compute_susceptibility=True,
                use_cpp=use_cpp,
                seed=int(seed),
            )
            u_lat = mt.internal_energy_per_site_meV
            c_lat = mt.specific_heat_J_per_mol_K
            s_lat = mt.entropy_J_per_mol_K
            f_lat = u_lat - kbt * (s_lat / R_GAS_J_PER_MOL_K)
            mag_site = mt.magnetization_per_site_muB.copy()
            chi_ret = mt.chi_kubo_tensor_emu_per_mol
            u_err = mt.internal_energy_err_meV
            c_err = mt.specific_heat_err_J_per_mol_K
            chi_err = mt.chi_iso_err_emu_per_mol
            half_s = mt.mean_half_cut_entropies
            max_chi_arr = mt.max_bond_dims_used
            meth_label = "multilevel_metts"
            backend_str = mt.backend_used
            mps_converged = bool(getattr(mt, "converged", True))
            mps_warnings = tuple(str(w) for w in getattr(mt, "warnings", ()))

        f_fin, u_fin, c_fin, s_fin, vv_res, chi_qq, chi_tot, vv_inc = self._apply_unkept_cef_correction(
            temps,
            f_lat,
            u_lat,
            c_lat,
            s_lat,
            chi_ret,
            include_residual_van_vleck=include_residual_van_vleck,
            unkept_mode=unkept_mode,
        )
        if vv_inc and float(np.linalg.norm(self.applied_field_cubic_T)) > 1.0e-15:
            for ti in range(n_t):
                vv_ion_ti = vv_res[ti] / CHI_ION_MEV_TO_EMU_PER_MOL
                mag_site[ti] = mag_site[ti] + vv_ion_ti @ (MUB_MEV_PER_T * self.applied_field_cubic_T)
        chi_iso = np.trace(chi_tot, axis1=1, axis2=2) / 3.0

        res = MultiLevelCEFLatticeResult(
            method_used=meth_label,
            is_exact=False,
            shell=self.ion_result.spec.shell,
            num_sites=self.num_sites,
            d_keep=self.d_keep,
            source_ion_dim=self.ion_result.dim,
            lattice_hilbert_dim=self.lattice_hilbert_dim,
            unkept_cef_thermal_mode=unkept_mode,
            cef_cutoff_audit=audit,
            temperatures_K=temps,
            free_energy_per_site_meV=f_fin,
            internal_energy_per_site_meV=u_fin,
            specific_heat_J_per_mol_K=c_fin,
            entropy_J_per_mol_K=s_fin,
            magnetization_per_site_muB=mag_site,
            chi_retained_lattice_emu_per_mol=chi_ret,
            chi_unkept_residual_vv_emu_per_mol=vv_res,
            chi_unkept_excited_approx_emu_per_mol=chi_qq,
            chi_kubo_tensor_emu_per_mol=chi_tot,
            chi_iso_emu_per_mol=chi_iso,
            van_vleck_included=vv_inc,
            internal_energy_err_meV=u_err,
            specific_heat_err_J_per_mol_K=c_err,
            chi_iso_err_emu_per_mol=chi_err,
            krylov_truncation_rel_audit=0.0,
            half_cut_entropies=half_s,
            max_bond_dims_used=max_chi_arr,
            backend_used=backend_str,
            elapsed_s=time.perf_counter() - t0,
            converged=mps_converged,
            warnings=mps_warnings,
        )
        if want_dyn:
            res = self._attach_realtime_dynamics(
                res,
                temps=temps,
                dynamics_method=dynamics_method,
                chi_cool=chi_cool,
                chi_dyn=chi_dyn,
                t_max_meV_inv=t_max_meV_inv,
                dt_meV_inv=dt_meV_inv,
                source_sites=source_sites,
                q_vectors=q_vectors,
                omegas_meV=omegas_meV,
                eta_broadening_meV=eta_broadening_meV,
                nmr_isotope=nmr_isotope,
                hyperfine_bonds=hyperfine_bonds,
                hyperfine_T_per_muB=hyperfine_T_per_muB,
                field_direction=field_direction,
                larmor_freq_MHz=larmor_freq_MHz,
                use_off_diagonal_correlations=use_off_diagonal_correlations,
                use_cpp=use_cpp,
                t0=t0,
            )
        return res
