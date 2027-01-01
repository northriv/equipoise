# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Finite-Temperature General-Bath Anderson Impurity Solver, Single-Band ED-DMFT,
and Normal-State Bilayer Rung Cellular DMFT (`equipoise.dmft`)
==============================================================================

Implements Stages 2–4 on top of the conserved-sector fermionic Lehmann / two-sector
Krylov infrastructure (`equipoise.sectors`):

1. **Stage 2 — Finite-Temperature Anderson Impurity Solver**
   (:func:`solve_finite_t_anderson_impurity`,
   :func:`compare_finite_t_impurity_with_zero_t_lanczos`):
   - Arbitrary discrete star bath ``{(eps_k, V_k)}_{k=1}^{N_b}`` or 1D open/periodic
     tight-binding / Hubbard chain bath coupled to a correlated ``f``-orbital
     (``eps_f_meV``, ``U_f_meV``, ``hz_imp_meV``, ``mu_meV``).
   - Evaluates exact multi-sector Lehmann (`exact_sector_lehmann`, ``is_exact=True``)
     or two-sector Krylov (`sector_ftlm`, ``is_exact=False`` with Leave-One-Out
     Jackknife error bars and Krylov convergence audit) Matsubara Green's function
     ``G_f(i*omega_n; T)``, Dyson self-energy ``Sigma_f(i*omega_n; T)``, retarded
     spectral density ``A_f(omega; T)`` (with explicit discrete-bath ``eta`` caveat),
     and both local Kubo ``chi_{f,loc}^{Kubo}(T)`` and incremental ``chi_{imp}(T)``
     susceptibilities in ``emu/mol``.
   - Built-in verification audits: ``U_f = 0`` single-particle resolvent parity,
     causality ``Im Sigma_f(i*omega_n > 0) <= 0``, particle-hole symmetry, and
     high-frequency Matsubara moments ``Sigma_inf = U_f <n_{f,-s}>_T``,
     ``Sigma_1 = U_f^2 <n_{f,-s}>_T (1 - <n_{f,-s}>_T)``.

2. **Stage 3 — Single-Band ED-DMFT Self-Consistent Loop**
   (:func:`run_ed_dmft`, :func:`audit_ed_dmft_bath_sensitivity`):
   - Self-consistent local dynamical mean-field loop on the infinite-coordination
     Bethe lattice (semicircular DOS of half-bandwidth ``D = 2*t``) or 2D square
     lattice (``t, t'``), using pure-NumPy analytic-Jacobian multi-start
     Levenberg-Marquardt bath fitting with configurable Matsubara frequency weight
     ``1 / omega_n^p`` and explicit bath-discretization / cost-function audits.

3. **Stage 4 — Normal-State Bilayer Rung Cellular DMFT & Finite-Cluster Cross-Check**
   (:func:`run_bilayer_rung_cdmft`, :func:`compare_bilayer_cdmft_and_clusters`):
   - Deterministically refuses (:class:`SolverRefusalError`) intractable multi-plaquette
     cluster + bath thermal ED requests (``N_c > 2`` with bath, e.g. ``2x2x2 + bath``)
     and broken-symmetry small-bath Nambu superconducting claims where discrete-bath
     truncation artifacts cannot be separated from physical pairing.
   - Solves the exact normal-state 2-site interlayer dimer Cellular DMFT
     (``N_c = 2``, mirror bonding/antibonding channels ``+ / -`` coupled to
     ``N_b in {2, 4}`` bath orbitals) with intralayer hopping ``t``, interlayer
     hopping ``t_perp``, Hubbard ``U``, and interlayer superexchange ``J_perp``,
     auditing ``N_b = 2 <-> 4`` sensitivity and comparing rung-singlet / pairing
     trends against finite ``2x2x2`` and ``3x2x2`` :class:`MultilayerHubbardModel`
     clusters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
import warnings
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .camps import PauliSumTable
from .fermion import fermion_monomial_hermitian_pauli_terms
from .impurity import SingleImpurityAndersonChain
from .jkgamma import deduplicate_pauli_terms
from .lab import SolverRefusalError, SpinModelSpec
from .multilayer_hubbard import MultilayerHubbardModel
from .sectors import (
    InterSectorBlock,
    InterSectorOperator,
    SectorDecomposition,
    SectorFermionGreensResult,
    SectorResolvedThermalSolver,
    SectorThermalResult,
)
from .stm import scoped_solver_run, stm_check_stopped
from .units import CHI_ION_MEV_TO_EMU_PER_MOL, KB_MEV_PER_K, coupling_unit, energy_to_mev, spin_z_g_factor

_DMFT_CPP_MOD: Any = None
_DMFT_CPP_CHECKED: bool = False


def _try_load_dmft_cpp() -> Any:
    global _DMFT_CPP_MOD, _DMFT_CPP_CHECKED
    if not _DMFT_CPP_CHECKED:
        _DMFT_CPP_CHECKED = True
        try:
            import equipoise_cpp as _m  # type: ignore[import-not-found]

            if hasattr(_m, "solve_fermion_sector_greens_cpp") and hasattr(_m, "run_ed_dmft_cpp"):
                _DMFT_CPP_MOD = _m
        except Exception:
            _DMFT_CPP_MOD = None
    return _DMFT_CPP_MOD


def _cpp_greens_dict_to_result(
    d_cpp: Mapping[str, Any],
    *,
    orbitals: Tuple[int, ...],
    spin: str,
    include_thermo: bool = True,
) -> SectorFermionGreensResult:
    g_ret = np.asarray(d_cpp["greens_retarded"], dtype=np.complex128)
    spec_mat = (-1.0 / (2.0 * math.pi * 1j)) * (g_ret - np.swapaxes(np.conj(g_ret), -1, -2))
    spec_diag = np.real(np.diagonal(spec_mat, axis1=-2, axis2=-1))
    n_orb = int(d_cpp["n_orb"])
    temps = np.asarray(d_cpp["temperatures_K"], dtype=np.float64)
    n_t = int(temps.size)
    thermo_res: SectorThermalResult | None = None
    if include_thermo:
        chi_zz_site = np.asarray(d_cpp["chi_tot_zz_emu_per_mol"], dtype=np.float64) / float(max(1, n_orb))
        chi_ten = np.zeros((n_t, 3, 3), dtype=np.float64)
        chi_ten[:, 0, 0] = chi_zz_site
        chi_ten[:, 1, 1] = chi_zz_site
        chi_ten[:, 2, 2] = chi_zz_site
        z_t = np.zeros(n_t, dtype=np.float64)
        n_sec = (n_orb + 1) * (n_orb + 1)
        thermo_res = SectorThermalResult(
            method_used=str(d_cpp["method_used"]),
            is_exact=bool(d_cpp["is_exact"]),
            symmetry_kind="fermion_n_up_n_dn",
            num_sites=n_orb,
            num_sectors=n_sec,
            total_hilbert_dim=1 << (2 * n_orb),
            dimension_sum_verified=True,
            commutator_leakage_norm=0.0,
            temperatures_K=temps,
            sector_labels=tuple(f"(Nup={nu},Ndn={nd})" for nu in range(n_orb + 1) for nd in range(n_orb + 1)),
            sector_dims=tuple(
                math.comb(n_orb, nu) * math.comb(n_orb, nd) for nu in range(n_orb + 1) for nd in range(n_orb + 1)
            ),
            sector_ground_energies_meV=np.zeros(n_sec, dtype=np.float64),
            sector_thermal_weights=np.zeros((n_t, n_sec), dtype=np.float64),
            log_partition_function=np.asarray(d_cpp["log_partition_function"], dtype=np.float64),
            global_ground_energy_meV=float(d_cpp["global_ground_energy_meV"]),
            free_energy_per_site_meV=np.asarray(d_cpp["free_energy_per_site_meV"], dtype=np.float64),
            internal_energy_per_site_meV=np.asarray(d_cpp["internal_energy_per_site_meV"], dtype=np.float64),
            specific_heat_J_per_mol_K=np.asarray(d_cpp["specific_heat_J_per_mol_K"], dtype=np.float64),
            entropy_J_per_mol_K=np.asarray(d_cpp["entropy_J_per_mol_K"], dtype=np.float64),
            chi_spin_tensor_emu_per_mol=chi_ten,
            chi_vv_tensor_emu_per_mol=np.zeros((n_t, 3, 3), dtype=np.float64),
            chi_kubo_tensor_emu_per_mol=chi_ten.copy(),
            chi_iso_emu_per_mol=chi_zz_site.copy(),
            van_vleck_included=False,
            internal_energy_err_meV=z_t,
            specific_heat_err_J_per_mol_K=z_t,
            chi_iso_err_emu_per_mol=z_t,
            krylov_truncation_rel_audit=float(d_cpp["krylov_truncation_rel_audit"]),
            elapsed_s=float(d_cpp["elapsed_s"]),
        )
    return SectorFermionGreensResult(
        method_used=str(d_cpp["method_used"]),
        is_exact=bool(d_cpp["is_exact"]),
        symmetry_kind="fermion_n_up_n_dn",
        orbitals=orbitals,
        spin=str(spin),
        temperatures_K=temps,
        matsubara_omegas_meV=np.asarray(d_cpp["matsubara_omegas_meV"], dtype=np.float64),
        greens_matsubara=np.asarray(d_cpp["greens_matsubara"], dtype=np.complex128),
        omegas_meV=np.asarray(d_cpp["omegas_meV"], dtype=np.float64),
        eta_broadening_meV=float(d_cpp["eta_broadening_meV"]),
        greens_retarded=g_ret,
        spectral_matrix=spec_mat,
        spectral_density_diag=spec_diag,
        tau_rel_grid=np.asarray(d_cpp["tau_rel_grid"], dtype=np.float64),
        greens_tau=np.asarray(d_cpp["greens_tau"], dtype=np.complex128),
        occupancies=np.asarray(d_cpp["occupancies"], dtype=np.float64),
        double_occupancies=np.asarray(d_cpp["double_occupancies"], dtype=np.float64),
        pole_sum_rule_max_abs_error=float(d_cpp["pole_sum_rule_max_abs_error"]),
        quadrature_sum_rule_max_abs_error=float(d_cpp["quadrature_sum_rule_max_abs_error"]) if spec_diag.shape[1] > 1 else math.nan,
        kms_tau_boundary_max_abs_error=float(d_cpp["kms_tau_boundary_max_abs_error"]),
        matsubara_high_freq_tail_error=float(d_cpp["matsubara_high_freq_tail_error"]),
        greens_matsubara_err=np.asarray(d_cpp["greens_matsubara_err"], dtype=np.float64),
        spectral_diag_err=np.asarray(d_cpp["spectral_diag_err"], dtype=np.float64),
        krylov_truncation_rel_audit=float(d_cpp["krylov_truncation_rel_audit"]),
        active_transition_blocks=int(d_cpp["active_transition_blocks"]),
        thermodynamics=thermo_res,
        elapsed_s=float(d_cpp["elapsed_s"]),
    )


# ============================================================================
# Internal Helpers: Pauli Builders, Resolvents, and Multi-Start LM Bath Fitter
# ============================================================================


def _compile_spinful_fermion_pauli_hamiltonian(
    n_orbitals: int,
    *,
    onsite_up_meV: Sequence[float],
    onsite_dn_meV: Sequence[float],
    hop_bonds_up: Sequence[Tuple[int, int, float]],
    hop_bonds_dn: Sequence[Tuple[int, int, float]] | None = None,
    hubbard_u_meV: Sequence[float],
    heisenberg_bonds: Sequence[Tuple[int, int, float]] = (),
) -> Tuple[float, PauliSumTable, Tuple[int, ...], Tuple[int, ...]]:
    """
    Compiles a general ``n_orbitals`` spinful fermion + Heisenberg-exchange Hamiltonian into a
    Jordan-Wigner :class:`PauliSumTable` with spin-interleaved qubit ordering
    ``(2*orb = up, 2*orb + 1 = down)``:

      ``H = sum_i [eps_{i,up} n_{i,up} + eps_{i,dn} n_{i,dn} + U_i n_{i,up} n_{i,dn}]``
      ``    + sum_{(a,b,v) in hop_bonds_s} v * (c_{a,s}^dag c_{b,s} + c_{b,s}^dag c_{a,s})``
      ``    + sum_{(a,b,J_ab)} J_ab S_a . S_b``.

    Note: ``hop_bonds_*`` uses the direct matrix-element sign ``+v * (c_a^dag c_b + h.c.)`` so
    ``v = h_{1p}[a, b]`` directly!
    """
    n_orb = int(n_orbitals)
    p_qubits = 2 * n_orb
    up_q = tuple(2 * i for i in range(n_orb))
    dn_q = tuple(2 * i + 1 for i in range(n_orb))
    hops_d = hop_bonds_up if hop_bonds_dn is None else hop_bonds_dn

    c0 = 0.0
    terms: List[Tuple[float, List[Tuple[int, str]]]] = []

    # 1. On-site single-particle terms: eps * n_q = eps * 0.5 * (I - Z_q)
    for i in range(n_orb):
        eu = float(onsite_up_meV[i])
        ed = float(onsite_dn_meV[i])
        if abs(eu) > 1.0e-15:
            c0 += 0.5 * eu
            terms.append((-0.5 * eu, [(up_q[i], "z")]))
        if abs(ed) > 1.0e-15:
            c0 += 0.5 * ed
            terms.append((-0.5 * ed, [(dn_q[i], "z")]))

    # 2. On-site Hubbard interaction: U_i * n_{i,up} * n_{i,dn} = (U_i / 4) * (I - Z_u - Z_d + Z_u Z_d)
    for i in range(n_orb):
        ui = float(hubbard_u_meV[i])
        if abs(ui) > 1.0e-15:
            qu, qd = up_q[i], dn_q[i]
            c0 += 0.25 * ui
            terms.append((-0.25 * ui, [(qu, "z")]))
            terms.append((-0.25 * ui, [(qd, "z")]))
            terms.append((+0.25 * ui, [(qu, "z"), (qd, "z")]))

    # 3. Hopping terms: +v * (c_a^dag c_b + c_b^dag c_a) = 2*v * 0.5 * (c_a^dag c_b + h.c.)
    for a, b, v_ab in hop_bonds_up:
        if int(a) == int(b) or abs(float(v_ab)) <= 1.0e-15:
            continue
        sh, tl = fermion_monomial_hermitian_pauli_terms(
            p_qubits, [(up_q[int(a)], True), (up_q[int(b)], False)], coeff=2.0 * float(v_ab)
        )
        c0 += sh
        terms.extend(tl)

    for a, b, v_ab in hops_d:
        if int(a) == int(b) or abs(float(v_ab)) <= 1.0e-15:
            continue
        sh, tl = fermion_monomial_hermitian_pauli_terms(
            p_qubits, [(dn_q[int(a)], True), (dn_q[int(b)], False)], coeff=2.0 * float(v_ab)
        )
        c0 += sh
        terms.extend(tl)

    # 4. Optional inter-orbital Heisenberg superexchange: J_ab * S_a . S_b
    #    S_a^z S_b^z = 0.25 * (n_{a,u} - n_{a,d})(n_{b,u} - n_{b,d}) = (1/16)(-Z_{a,u} + Z_{a,d})(-Z_{b,u} + Z_{b,d})
    #    0.5 * (S_a^+ S_b^- + S_a^- S_b^+) = 0.5 * (c_{a,u}^dag c_{a,d} c_{b,d}^dag c_{b,u} + h.c.)
    for a_i, b_i, j_ab in heisenberg_bonds:
        jv = float(j_ab)
        if int(a_i) == int(b_i) or abs(jv) <= 1.0e-15:
            continue
        a, b = int(a_i), int(b_i)
        qau, qad = up_q[a], dn_q[a]
        qbu, qbd = up_q[b], dn_q[b]
        for sa, qa in ((-1.0, qau), (+1.0, qad)):
            for sb, qb in ((-1.0, qbu), (+1.0, qbd)):
                terms.append(((jv / 16.0) * sa * sb, [(qa, "z"), (qb, "z")]))
        sh_xy, tl_xy = fermion_monomial_hermitian_pauli_terms(
            p_qubits,
            [(qau, True), (qad, False), (qbd, True), (qbu, False)],
            coeff=jv,
        )
        c0 += sh_xy
        terms.extend(tl_xy)

    h_tab = deduplicate_pauli_terms(p_qubits, terms)
    return float(c0), h_tab, up_q, dn_q


def _scale_plus_intersector_ops(
    terms: Sequence[Tuple[complex, InterSectorOperator]],
    *,
    name: str,
    is_hermitian: bool = False,
    statistics: str = "bosonic",
) -> InterSectorOperator:
    """Forms the exact linear combination ``sum_k coeff_k * op_k`` across sector blocks."""
    by_pair: Dict[Tuple[int, int], np.ndarray] = {}
    meta_pair: Dict[Tuple[int, int], Tuple[Tuple[int, ...], Tuple[int, ...], int, int]] = {}
    for coeff, op in terms:
        c_val = complex(coeff)
        if abs(c_val) <= 1.0e-15:
            continue
        for blk in op.blocks:
            key = (blk.src_index, blk.dst_index)
            mat = c_val * blk.build_dense_block()
            if key in by_pair:
                by_pair[key] = by_pair[key] + mat
            else:
                by_pair[key] = mat
                meta_pair[key] = (blk.src_label, blk.dst_label, blk.src_dim, blk.dst_dim)

    out_blocks: List[InterSectorBlock] = []
    for (sq, dq), mat in sorted(by_pair.items()):
        if float(np.linalg.norm(mat)) <= 1.0e-15:
            continue
        s_lbl, d_lbl, d_src, d_dst = meta_pair[(sq, dq)]

        def _mk_blk(m_c: np.ndarray):
            mc = m_c.copy()
            mch = mc.conj().T.copy()
            return (
                lambda v, m=mc: m @ np.asarray(v, dtype=np.complex128),
                lambda v, mh=mch: mh @ np.asarray(v, dtype=np.complex128),
                lambda m=mc: m.copy(),
            )

        ap, ap_adj, bd = _mk_blk(mat)
        out_blocks.append(
            InterSectorBlock(
                src_index=sq,
                dst_index=dq,
                src_label=s_lbl,
                dst_label=d_lbl,
                src_dim=d_src,
                dst_dim=d_dst,
                apply_vec=ap,
                apply_adjoint_vec=ap_adj,
                build_dense_block=bd,
            )
        )
    return InterSectorOperator(
        name=name,
        blocks=tuple(out_blocks),
        is_hermitian=is_hermitian,
        statistics=statistics,
    )


def _single_particle_subblock_resolvent(
    h1p: np.ndarray,
    z_grid: np.ndarray,
    n_sub: int = 1,
) -> np.ndarray:
    """
    Evaluates ``[(z I - h1p)^{-1}]_{:n_sub, :n_sub}`` via eigendecomposition of ``h1p``
    for arbitrary 1D or 2D complex ``z_grid``, returning ``z_grid.shape + (n_sub, n_sub)``.
    """
    ev, ec = np.linalg.eigh(0.5 * (h1p + h1p.T))
    u_sub = ec[:n_sub, :]  # (n_sub, N_orb)
    z_flat = np.asarray(z_grid, dtype=np.complex128).reshape(-1)
    denom = 1.0 / (z_flat[:, None] - ev[None, :])  # (M, N_orb)
    # G_{ab}(z_m) = sum_k u_sub[a, k] * denom[m, k] * u_sub[b, k]
    out = np.einsum("ak,mk,bk->mab", u_sub, denom, u_sub, optimize=True)
    return out.reshape(np.asarray(z_grid).shape + (n_sub, n_sub))


def _bethe_hilbert_transform(zeta: np.ndarray, half_bandwidth_meV: float) -> np.ndarray:
    """
    Exact branch-cut-safe semicircular Bethe-lattice Hilbert transform
    ``g_Bethe(zeta) = int_{-D}^{D} d_eps [2 / (pi D^2)] sqrt(D^2 - eps^2) / (zeta - eps)``
    ``             = 2 / (zeta + s)``
    with ``s = sqrt(zeta^2 - D^2)`` chosen on the physical sheet ``Im(s) * Im(zeta) > 0``.
    """
    z = np.asarray(zeta, dtype=np.complex128)
    d_bw = float(half_bandwidth_meV)
    if d_bw <= 1.0e-15:
        return 1.0 / z
    s = np.sqrt(z * z - (d_bw * d_bw))
    im_z = np.imag(z)
    flip = (np.imag(s) * im_z < 0.0) | ((np.abs(im_z) <= 1.0e-15) & (np.real(s) * np.real(z) < 0.0))
    s = np.where(flip, -s, s)
    return 2.0 / (z + s)


def _square_2d_gloc_exact(zeta: np.ndarray, t_meV: float, t_prime_meV: float, n_ky: int = 4096) -> np.ndarray:
    """Exact 1D-analytic kx-integrated + high-resolution ky midpoint quadrature for 2D square lattice G_loc(z)."""
    ky = (np.arange(int(n_ky), dtype=np.float64) + 0.5) * (math.pi / float(n_ky))
    cy = np.cos(ky)
    a_m = zeta[:, None] + (2.0 * float(t_meV)) * cy[None, :]
    b_m = (2.0 * float(t_meV) + 4.0 * float(t_prime_meV) * cy)[None, :]
    rt = np.sqrt(a_m - b_m) * np.sqrt(a_m + b_m)
    rt = np.where((np.imag(rt) * np.imag(a_m)) < 0.0, -rt, rt)
    return np.mean(1.0 / rt, axis=1)


def _compute_star_bath_fit_cost(
    wn: np.ndarray,
    delta_bath: np.ndarray,
    delta_target: np.ndarray,
    *,
    n_fit_matsubara: int,
    weight_power: float,
    fit_target: str,
    eps_imp_rel_meV: float,
) -> float:
    """Evaluates the fixed-point star-bath fit cost of `delta_bath` against unmixed `delta_target`."""
    n_fit = min(int(wn.size), max(1, int(n_fit_matsubara)))
    w_s = wn[:n_fit]
    db_s = delta_bath[:n_fit]
    dt_s = delta_target[:n_fit]
    rw = 1.0 / (np.maximum(1.0e-8, w_s) ** (0.5 * float(weight_power)))
    ft_norm = str(fit_target).strip().lower()
    if ft_norm in ("weiss_g0", "g0", "weiss"):
        z = 1j * w_s
        diff = (1.0 / (z - float(eps_imp_rel_meV) - db_s)) - (1.0 / (z - float(eps_imp_rel_meV) - dt_s))
    else:
        diff = db_s - dt_s
    return float(np.mean((rw * np.abs(diff)) ** 2))


def _is_mott_insulating_self_energy(
    sig_iw: np.ndarray,
    *,
    u_meV: float,
    occ: float,
    d_bw: float,
    g_loc_iw: np.ndarray | None = None,
    w0_meV: float | None = None,
) -> bool:
    """
    Classifies a single-band DMFT solution as a Mott insulator vs metallic Fermi liquid
    at half filling by comparing the low-Matsubara local spectral weight
    ``-Im G(i*omega_0)`` against the non-interacting Bethe-lattice reference
    ``-Im G_0(i*omega_0) = 2 / (omega_0 + sqrt(omega_0^2 + D^2))`` at the same
    temperature, with strong-scattering self-energy divergence as a tie-breaker in
    the crossover regime.

    This handles both:
    - Weakly coupled metals at high temperature (``kT > D/8``), where second-order
      perturbation theory gives ``-Im Sigma(i*w_0) > -Im Sigma(i*w_1)`` while the
      Fermi-level spectral weight remains close to the non-interacting value; and
    - Mott insulators with chemical potential shifted off ``U/2`` inside the gap,
      where the self-energy pole moves away from ``omega = 0`` while ``-Im G(i*w_0)``
      remains strongly suppressed.
    """
    if abs(float(u_meV)) <= 1.0e-12 or float(d_bw) <= 1.0e-12:
        return False
    if sig_iw.size < 2 or abs(float(occ) - 1.0) >= 0.08:
        return False
    d_val = float(d_bw)
    if g_loc_iw is not None and g_loc_iw.size >= 1 and w0_meV is not None and float(w0_meV) > 0.0:
        w0 = float(w0_meV)
        neg_im_g0 = 2.0 / (w0 + math.hypot(w0, d_val))
        neg_im_g = -float(np.imag(g_loc_iw[0]))
        spectral_ratio = neg_im_g / max(1.0e-30, neg_im_g0)
        if spectral_ratio < 0.20:
            return True
        if spectral_ratio > 0.45:
            return False
        neg_im0 = -float(np.imag(sig_iw[0]))
        neg_im1 = -float(np.imag(sig_iw[1]))
        return bool(neg_im0 > 0.25 * d_val and neg_im0 > 1.02 * neg_im1)
    neg_im0 = -float(np.imag(sig_iw[0]))
    neg_im1 = -float(np.imag(sig_iw[1]))
    return bool(neg_im0 > 0.25 * d_val and neg_im0 > 1.02 * neg_im1)


def _validate_dmft_fit_target(fit_target: str) -> str:
    ft = str(fit_target).strip().lower()
    if ft not in ("hybridization", "weiss_g0", "weiss", "g0"):
        raise ValueError(
            f"Unknown fit_target {fit_target!r}; expected 'hybridization' or 'weiss_g0'."
        )
    return ft


def _validate_dmft_initial_guess(initial_guess: str) -> str:
    ig = str(initial_guess).strip().lower()
    if ig not in ("metallic", "metal", "fermi_liquid", "insulating", "mott", "atomic"):
        raise ValueError(
            f"Unknown initial_guess {initial_guess!r}; expected 'metallic' or 'insulating'."
        )
    return ig


def _build_square_2d_dispersion_grid(
    t_meV: float,
    t_prime_meV: float = 0.0,
    nk_quarter: int = 64,
) -> np.ndarray:
    """
    Midpoint quadrature grid over the irreducible Brillouin-zone quadrant ``(0, pi)^2``
    for ``eps(kx, ky) = -2*t*(cos kx + cos ky) - 4*t'*cos kx * cos ky``.
    """
    nk = max(16, int(nk_quarter))
    ks = (np.arange(nk, dtype=np.float64) + 0.5) * (math.pi / float(nk))
    ck = np.cos(ks)
    cx, cy = np.meshgrid(ck, ck, indexing="ij")
    eps = -2.0 * float(t_meV) * (cx + cy) - 4.0 * float(t_prime_meV) * (cx * cy)
    return eps.reshape(-1)


def _star_hybridization_eval(
    iw: np.ndarray,
    eps_bath: np.ndarray,
    v_bath: np.ndarray,
) -> np.ndarray:
    """Evaluates ``Delta(i*w_n) = sum_k V_k^2 / (i*w_n - eps_k)`` for positive Matsubara ``w_n``."""
    z = 1j * np.asarray(iw, dtype=np.float64)[:, None]
    v2 = np.asarray(v_bath, dtype=np.float64)[None, :] ** 2
    eb = np.asarray(eps_bath, dtype=np.float64)[None, :]
    return np.sum(v2 / (z - eb), axis=1)


def _fit_star_bath_multistart(
    omegas_n_meV: np.ndarray,
    delta_target: np.ndarray,
    *,
    n_bath: int,
    half_bandwidth_meV: float,
    enforce_ph_symmetry: bool = True,
    weight_power: float = 1.0,
    fit_target: str = "hybridization",
    eps_imp_rel_meV: float = 0.0,
    prev_bath: Tuple[np.ndarray, np.ndarray] | None = None,
    n_fit_matsubara: int | None = None,
    n_multistart: int = 8,
    max_lm_iter: int = 90,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Pure-NumPy analytic-Jacobian multi-start Levenberg-Marquardt star-bath fitter minimizing

      ``J(eps, V) = (1 / N_fit) sum_{n=0}^{N_fit - 1} |F_model(i*w_n) - F_target(i*w_n)|^2 / w_n^p``

    where ``F = Delta`` (`fit_target="hybridization"`) or ``F = G_0 = [i*w_n - eps_imp - Delta]^{-1}``
    (`fit_target="weiss_g0"`), returning ``(eps_sorted, V_abs_sorted, best_cost, multistart_cost_spread)``.
    """
    nb = int(n_bath)
    if nb < 1:
        raise ValueError(f"n_bath must be >= 1, got {nb}")
    wn_all = np.asarray(omegas_n_meV, dtype=np.float64).reshape(-1)
    dt_all = np.asarray(delta_target, dtype=np.complex128).reshape(-1)
    n_fit = min(int(wn_all.size), int(n_fit_matsubara) if n_fit_matsubara is not None else int(wn_all.size))
    wn = wn_all[:n_fit]
    dt = dt_all[:n_fit]
    d_scale = max(0.25, float(half_bandwidth_meV))
    if float(np.max(np.abs(dt))) <= 1.0e-15:
        return np.zeros(nb, dtype=np.float64), np.zeros(nb, dtype=np.float64), 0.0, 0.0

    # Frequency weights: w_n^{-p/2} on residual so squared norm has weight w_n^{-p}
    p_wt = float(weight_power)
    if not math.isfinite(p_wt):
        raise ValueError(f"weight_power must be finite, got {weight_power!r}.")
    ft_norm = _validate_dmft_fit_target(fit_target)
    if not (np.all(np.isfinite(wn)) and np.all(np.isfinite(dt.real)) and np.all(np.isfinite(dt.imag))):
        raise ValueError("Non-finite Matsubara frequencies or target hybridization in star-bath fit.")
    rw = 1.0 / np.maximum(1.0e-8, wn) ** (0.5 * p_wt)
    use_g0 = ft_norm in ("weiss_g0", "g0", "weiss")
    z_iw = 1j * wn
    g0_tgt = 1.0 / (z_iw - float(eps_imp_rel_meV) - dt) if use_g0 else None

    # Asymptotic sum rule estimate M2 ~ -w_max * Im Delta(i*w_max)
    m2_est = max(1.0e-4, float(-wn[-1] * np.imag(dt[-1])))
    v_rms = math.sqrt(m2_est / float(nb))

    rng = np.random.default_rng(int(seed))

    if enforce_ph_symmetry:
        n_pairs = nb // 2
        has_zero = (nb % 2) == 1
        # Parameter vector theta: [eps_0 .. eps_{n_pairs-1}, v_0 .. v_{n_pairs-1}, (v_zero if has_zero)]

        def unpack_ph(th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            ep_p = np.abs(th[:n_pairs])
            vp_p = np.abs(th[n_pairs : 2 * n_pairs])
            eps_l: List[float] = []
            vs_l: List[float] = []
            for r in range(n_pairs):
                eps_l.extend([-float(ep_p[r]), +float(ep_p[r])])
                vs_l.extend([float(vp_p[r]), float(vp_p[r])])
            if has_zero:
                eps_l.append(0.0)
                vs_l.append(abs(float(th[2 * n_pairs])))
            eb = np.asarray(eps_l, dtype=np.float64)
            vb = np.asarray(vs_l, dtype=np.float64)
            ord_idx = np.argsort(eb, kind="stable")
            return eb[ord_idx], vb[ord_idx]

        def res_and_jac_ph(th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            ep = th[:n_pairs]
            vp = th[n_pairs : 2 * n_pairs]
            # Purely imaginary Delta(i*w_n) = -i * sum_r 2*w_n * vp_r^2 / (w_n^2 + ep_r^2) - i * v0^2 / w_n
            w2 = wn[:, None] ** 2  # (n_fit, 1)
            if n_pairs > 0:
                den = w2 + (ep[None, :] ** 2)  # (n_fit, n_pairs)
                im_mod = -np.sum((2.0 * wn[:, None] * (vp[None, :] ** 2)) / den, axis=1)
            else:
                den = np.ones((n_fit, 0), dtype=np.float64)
                im_mod = np.zeros(n_fit, dtype=np.float64)
            if has_zero:
                v0 = float(th[2 * n_pairs])
                im_mod = im_mod - (v0 * v0) / wn

            d_mod = 1j * im_mod
            n_par = th.size
            # d(im_mod)/d(theta) has shape (n_fit, n_par)
            d_im = np.zeros((n_fit, n_par), dtype=np.float64)
            if n_pairs > 0:
                d_im[:, :n_pairs] = (4.0 * wn[:, None] * (vp[None, :] ** 2) * ep[None, :]) / (den * den)
                d_im[:, n_pairs : 2 * n_pairs] = -(4.0 * wn[:, None] * vp[None, :]) / den
            if has_zero:
                v0 = float(th[2 * n_pairs])
                d_im[:, 2 * n_pairs] = -(2.0 * v0) / wn

            if not use_g0:
                # Residual is [Re(d_mod - dt) = -Re(dt) (constant in theta!), Im(d_mod - dt) = im_mod - Im(dt)]
                r_re = (-np.real(dt)) * rw
                r_im = (im_mod - np.imag(dt)) * rw
                r_vec = np.concatenate([r_re, r_im]) / math.sqrt(float(n_fit))
                j_mat = np.zeros((2 * n_fit, n_par), dtype=np.float64)
                j_mat[n_fit:, :] = (d_im * rw[:, None]) / math.sqrt(float(n_fit))
                return r_vec, j_mat

            assert g0_tgt is not None
            inv_g0 = z_iw - float(eps_imp_rel_meV) - d_mod
            g0_mod = 1.0 / inv_g0
            # d(g0_mod)/d(im_mod) = g0_mod^2 * i
            dg_dim = (g0_mod * g0_mod) * 1j
            diff = (g0_mod - g0_tgt) * rw / math.sqrt(float(n_fit))
            r_vec = np.concatenate([np.real(diff), np.imag(diff)])
            scale_j = (dg_dim * rw / math.sqrt(float(n_fit)))[:, None]
            j_c = scale_j * d_im
            return r_vec, np.vstack([np.real(j_c), np.imag(j_c)])

        seeds_th: List[np.ndarray] = []
        if prev_bath is not None and prev_bath[0].size == nb:
            eb0, vb0 = prev_bath
            ord0 = np.argsort(np.abs(eb0))[::-1]
            # Pair opposite poles
            ep_init = np.sort(np.abs(eb0))[nb % 2 :: 2] if n_pairs > 0 else np.zeros(0)
            vp_init = np.sort(np.abs(vb0))[nb % 2 :: 2] if n_pairs > 0 else np.zeros(0)
            if ep_init.size == n_pairs:
                t_prev = list(ep_init) + list(np.maximum(1.0e-3, vp_init))
                if has_zero:
                    z_idx = int(np.argmin(np.abs(eb0)))
                    t_prev.append(max(1.0e-3, abs(float(vb0[z_idx]))))
                seeds_th.append(np.asarray(t_prev, dtype=np.float64))
                _ = ord0

        # Metallic log-spaced seed (captures narrow Kondo peak near omega = 0 + band edges)
        if n_pairs > 0:
            ep_met = d_scale * (0.08 * (6.5 ** np.linspace(0.0, 1.0, n_pairs))) if n_pairs > 1 else np.array([0.38 * d_scale])
            vp_met = np.full(n_pairs, v_rms, dtype=np.float64)
            s_met = list(ep_met) + list(vp_met) + ([v_rms] if has_zero else [])
            seeds_th.append(np.asarray(s_met, dtype=np.float64))

            # Mott-gapped seed (poles near +/- 0.5*D .. 0.85*D, away from Fermi level)
            ep_ins = d_scale * np.linspace(0.45, 0.85, n_pairs)
            vp_ins = np.full(n_pairs, v_rms, dtype=np.float64)
            s_ins = list(ep_ins) + list(vp_ins) + ([0.02 * v_rms] if has_zero else [])
            seeds_th.append(np.asarray(s_ins, dtype=np.float64))

            # Uniform linear grid seed
            ep_lin = d_scale * (np.arange(1, n_pairs + 1, dtype=np.float64) / float(n_pairs + 1))
            s_lin = list(ep_lin) + list(vp_met) + ([0.7 * v_rms] if has_zero else [])
            seeds_th.append(np.asarray(s_lin, dtype=np.float64))
        elif has_zero:
            seeds_th.append(np.array([v_rms], dtype=np.float64))

        while len(seeds_th) < max(3, int(n_multistart)):
            ep_r = d_scale * rng.uniform(0.03, 0.95, size=n_pairs)
            vp_r = v_rms * rng.uniform(0.35, 1.65, size=n_pairs)
            sr = list(np.sort(ep_r)) + list(vp_r) + ([float(v_rms * rng.uniform(0.1, 1.4))] if has_zero else [])
            seeds_th.append(np.asarray(sr, dtype=np.float64))

        res_jac_fn = res_and_jac_ph
        unpack_fn = unpack_ph

    else:
        # General asymmetric bath: theta = [eps_0 .. eps_{nb-1}, V_0 .. V_{nb-1}]
        def unpack_gen(th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            eb = th[:nb].copy()
            vb = np.abs(th[nb : 2 * nb])
            ord_idx = np.argsort(eb, kind="stable")
            return eb[ord_idx], vb[ord_idx]

        def res_and_jac_gen(th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            eb = th[:nb]
            vb = th[nb : 2 * nb]
            inv_d = 1.0 / (z_iw[:, None] - eb[None, :])  # (n_fit, nb)
            d_mod = inv_d @ (vb * vb)
            # d(d_mod)/d(eb_k) = vb_k^2 * inv_d^2; d(d_mod)/d(vb_k) = 2 * vb_k * inv_d
            dd_deb = (vb[None, :] ** 2) * (inv_d * inv_d)
            dd_dvb = (2.0 * vb[None, :]) * inv_d
            j_complex = np.hstack([dd_deb, dd_dvb])  # (n_fit, 2*nb)

            scale_w = rw / math.sqrt(float(n_fit))
            if not use_g0:
                diff = (d_mod - dt) * scale_w
                jc = j_complex * scale_w[:, None]
            else:
                assert g0_tgt is not None
                g0_mod = 1.0 / (z_iw - float(eps_imp_rel_meV) - d_mod)
                diff = (g0_mod - g0_tgt) * scale_w
                jc = j_complex * ((g0_mod * g0_mod) * scale_w)[:, None]
            return np.concatenate([np.real(diff), np.imag(diff)]), np.vstack([np.real(jc), np.imag(jc)])

        # Estimate center-of-mass shift of bath from high-frequency real part:
        # Delta(iw) ~ M2 / (iw) + M2 * <eps_b> / (iw)^2 => Re Delta(iw) ~ -M2 * <eps_b> / w^2
        e_center = float(np.clip(-np.real(dt[-1]) * (wn[-1] ** 2) / max(1.0e-6, m2_est), -2.5 * d_scale, 2.5 * d_scale))
        seeds_th = []
        if prev_bath is not None and prev_bath[0].size == nb:
            seeds_th.append(np.concatenate([prev_bath[0], np.maximum(1.0e-3, np.abs(prev_bath[1]))]))

        if nb == 1:
            seeds_th.append(np.array([e_center, v_rms], dtype=np.float64))
            seeds_th.append(np.array([0.0, v_rms], dtype=np.float64))
        else:
            eb_lin = e_center + np.linspace(-0.65 * d_scale, +0.65 * d_scale, nb)
            vb_uni = np.full(nb, v_rms, dtype=np.float64)
            seeds_th.append(np.concatenate([eb_lin, vb_uni]))
            eb_narrow = e_center + np.linspace(-0.22 * d_scale, +0.22 * d_scale, nb)
            seeds_th.append(np.concatenate([eb_narrow, vb_uni]))
            eb_sym = np.linspace(-0.75 * d_scale, +0.75 * d_scale, nb)
            seeds_th.append(np.concatenate([eb_sym, vb_uni]))

        while len(seeds_th) < max(4, int(n_multistart)):
            eb_r = e_center + d_scale * rng.uniform(-0.95, +0.95, size=nb)
            vb_r = v_rms * rng.uniform(0.35, 1.65, size=nb)
            seeds_th.append(np.concatenate([np.sort(eb_r), vb_r]))

        res_jac_fn = res_and_jac_gen
        unpack_fn = unpack_gen

    e_bound = 6.0 * d_scale + 10.0
    v_bound = 6.0 * max(d_scale, math.sqrt(m2_est) + 1.0)
    best_cost = float("inf")
    best_th: np.ndarray | None = None
    all_costs: List[float] = []

    for th0 in seeds_th:
        th = th0.astype(np.float64, copy=True)
        r_vec, j_mat = res_jac_fn(th)
        cost = float(np.dot(r_vec, r_vec))
        lam = 1.0e-3
        eye_p = np.eye(th.size, dtype=np.float64)
        for _ in range(int(max_lm_iter)):
            jtj = j_mat.T @ j_mat
            g_vec = j_mat.T @ r_vec
            if float(np.max(np.abs(g_vec))) <= 1.0e-12:
                break
            diag_scale = np.maximum(1.0e-6, np.diag(jtj))
            try:
                step = -np.linalg.solve(jtj + lam * np.diag(diag_scale) + 1.0e-12 * eye_p, g_vec)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            if float(np.linalg.norm(step)) <= 1.0e-12 * (1.0 + float(np.linalg.norm(th))):
                break
            th_cand = np.clip(th + step, -max(e_bound, v_bound), +max(e_bound, v_bound))
            r_cand, j_cand = res_jac_fn(th_cand)
            c_cand = float(np.dot(r_cand, r_cand))
            if c_cand < cost:
                rel_imp = (cost - c_cand) / max(1.0e-15, cost)
                th, r_vec, j_mat, cost = th_cand, r_cand, j_cand, c_cand
                lam = max(1.0e-8, 0.35 * lam)
                if rel_imp < 1.0e-11:
                    break
            else:
                lam = min(1.0e8, 4.0 * lam)
        all_costs.append(cost)
        if cost < best_cost:
            best_cost = cost
            best_th = th.copy()

    assert best_th is not None
    eb_best, vb_best = unpack_fn(best_th)
    spread = float(max(all_costs) - min(all_costs)) if len(all_costs) >= 2 else 0.0
    return eb_best, vb_best, float(best_cost), spread


# ============================================================================
# Stage 2: General-Bath Finite-Temperature Anderson Impurity Solver
# ============================================================================


@dataclass
class FiniteTAndersonImpurityResult:
    """
    Finite-temperature Anderson impurity Green's function, Dyson self-energy, and susceptibility
    result across arbitrary star or 1D chain baths.
    """

    method_used: str  # "exact_sector_lehmann" or "sector_ftlm"
    is_exact: bool
    bath_geometry: str  # "star" or "chain"
    n_bath: int
    n_total_orbitals: int
    eps_f_meV: float
    U_f_meV: float
    mu_meV: float
    hz_imp_meV: float
    bath_energies_meV: np.ndarray  # (n_bath,)
    bath_hybridizations_meV: np.ndarray  # (n_bath,)
    temperatures_K: np.ndarray  # (n_T,)
    matsubara_omegas_meV: np.ndarray  # (n_T, n_iw)
    greens_f_matsubara: np.ndarray  # (n_T, n_iw) complex128
    g0_f_matsubara: np.ndarray  # (n_T, n_iw) complex128
    hybridization_matsubara_meV: np.ndarray  # (n_T, n_iw) complex128
    self_energy_matsubara_meV: np.ndarray  # (n_T, n_iw) complex128
    omegas_meV: np.ndarray  # (n_w,)
    eta_broadening_meV: float
    greens_f_retarded: np.ndarray  # (n_T, n_w) complex128
    spectral_A_f_per_meV: np.ndarray  # (n_T, n_w) float64
    self_energy_retarded_meV: np.ndarray  # (n_T, n_w) complex128
    tau_rel_grid: np.ndarray  # (n_tau,)
    greens_f_tau: np.ndarray  # (n_T, n_tau) float64
    impurity_occupancy: np.ndarray  # (n_T,) <n_{f,up} + n_{f,dn}>_T
    impurity_double_occupancy: np.ndarray  # (n_T,) <n_{f,up} n_{f,dn}>_T
    impurity_local_moment_s2: np.ndarray  # (n_T,) 0.75 * (<n_f>_T - 2 * <n_{f,up} n_{f,dn}>_T)
    quasiparticle_weight_z_est: np.ndarray  # (n_T,) [1 - Im Sigma(i*w_0)/w_0]^{-1}
    chi_f_local_kubo_emu_per_mol: np.ndarray | None  # (n_T,) local f-orbital Kubo spin susceptibility
    chi_imp_incremental_emu_per_mol: np.ndarray | None  # (n_T,) chi_tot^zz(T) - chi_bath(T)
    # Automatic verification & causality audits
    is_particle_hole_symmetric: bool
    noninteracting_resolvent_max_abs_error: float | None
    causality_max_violation_meV: float  # max(0, Im Sigma(i*w_n > 0))
    ph_symmetry_max_abs_error: float | None
    sigma_hartree_analytic_meV: np.ndarray  # (n_T,) U_f * <n_{f,-s}>_T
    sigma_moment1_analytic_meV2: np.ndarray  # (n_T,) U_f^2 * <n_{f,-s}>_T * (1 - <n_{f,-s}>_T)
    hartree_high_freq_abs_error_meV: float
    moment1_high_freq_abs_error_meV2: float
    pole_sum_rule_max_abs_error: float
    kms_tau_boundary_max_abs_error: float
    greens_matsubara_err: np.ndarray  # (n_T, n_iw) Jackknife error (0 for exact)
    krylov_truncation_rel_audit: float
    sector_greens: SectorFermionGreensResult
    elapsed_s: float

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method_used": self.method_used,
            "is_exact": self.is_exact,
            "bath_geometry": self.bath_geometry,
            "n_bath": self.n_bath,
            "n_total_orbitals": self.n_total_orbitals,
            "eps_f_meV": self.eps_f_meV,
            "U_f_meV": self.U_f_meV,
            "mu_meV": self.mu_meV,
            "temperatures_K": self.temperatures_K.tolist(),
            "impurity_occupancy": self.impurity_occupancy.tolist(),
            "impurity_double_occupancy": self.impurity_double_occupancy.tolist(),
            "impurity_local_moment_s2": self.impurity_local_moment_s2.tolist(),
            "quasiparticle_weight_z_est": self.quasiparticle_weight_z_est.tolist(),
            "chi_f_local_kubo_emu_per_mol": (
                self.chi_f_local_kubo_emu_per_mol.tolist() if self.chi_f_local_kubo_emu_per_mol is not None else None
            ),
            "chi_imp_incremental_emu_per_mol": (
                self.chi_imp_incremental_emu_per_mol.tolist() if self.chi_imp_incremental_emu_per_mol is not None else None
            ),
            "is_particle_hole_symmetric": self.is_particle_hole_symmetric,
            "noninteracting_resolvent_max_abs_error": self.noninteracting_resolvent_max_abs_error,
            "causality_max_violation_meV": self.causality_max_violation_meV,
            "ph_symmetry_max_abs_error": self.ph_symmetry_max_abs_error,
            "hartree_high_freq_abs_error_meV": self.hartree_high_freq_abs_error_meV,
            "moment1_high_freq_abs_error_meV2": self.moment1_high_freq_abs_error_meV2,
            "pole_sum_rule_max_abs_error": self.pole_sum_rule_max_abs_error,
            "kms_tau_boundary_max_abs_error": self.kms_tau_boundary_max_abs_error,
            "krylov_truncation_rel_audit": self.krylov_truncation_rel_audit,
            "discrete_bath_real_axis_caveat": (
                f"Discrete bath (N_b={self.n_bath}): real-axis A_f(omega; T) is broadened by "
                f"eta={self.eta_broadening_meV:.4g} meV; Matsubara G_f(i*omega_n; T) and "
                "Sigma_f(i*omega_n; T) are broadening-free."
            ),
            "elapsed_s": round(self.elapsed_s, 4),
        }


def solve_finite_t_anderson_impurity(
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    U_f_meV: float = 4.0,
    eps_f_meV: float | None = None,
    mu_meV: float = 0.0,
    hz_imp_meV: float = 0.0,
    bath_geometry: str = "star",
    bath_energies_meV: Sequence[float] | np.ndarray | None = None,
    bath_hybridizations_meV: Sequence[float] | np.ndarray | None = None,
    n_bath: int = 4,
    t_bath_meV: float = 1.0,
    V_hyb_meV: float = 0.5,
    U_bath_meV: float = 0.0,
    mu_bath_meV: float = 0.0,
    periodic_bath: bool = False,
    spec: SpinModelSpec | Mapping[str, Any] | None = None,
    spin: str = "up",
    method: str = "auto",
    n_matsubara: int = 64,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    eta_broadening_meV: float = 0.08,
    tau_rel_grid: Sequence[float] | np.ndarray | None = None,
    compute_susceptibility: bool = True,
    exact_max_total_dim: int = 8192,
    exact_sector_dim_cutoff: int = 128,
    krylov_dim: int = 40,
    n_samples_per_sector: int = 10,
    n_deflate: int = 4,
    seed: int = 42,
    use_cpp: bool = True,
) -> FiniteTAndersonImpurityResult:
    """
    Solves the finite-temperature Single-Impurity Anderson Model (SIAM) in the grand-canonical
    ensemble across all ``(N_up, N_dn)`` conserved sectors using :class:`SectorResolvedThermalSolver`.

    Supports both:
      - ``bath_geometry="star"``: arbitrary discrete star bath ``{(eps_k, V_k)}_{k=1}^{N_b}``
        (with ``eps_k`` measured relative to the Fermi level, as used inside ED-DMFT), and
      - ``bath_geometry="chain"`` (or ``spec=SpinModelSpec(family="anderson_impurity_1d", ...)``):
        1D open/periodic tight-binding or Hubbard conduction chain.

    A ``spec`` replaces the model given by the other arguments except ``mu_meV``. Its couplings are in the ``energy_unit`` of its
    metadata (meV without one), and the two susceptibilities have the z row of its g tensor (g = 2 without one, as without a
    ``spec``). ``sector_greens`` holds the raw thermodynamics of the solver, always for g = 2.
    """
    t0 = time.perf_counter()
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must contain strictly positive temperatures in Kelvin.")
    if str(spin) not in ("up", "down"):
        raise ValueError(f"spin must be 'up' or 'down', got {spin!r}")

    g_row = np.array([0.0, 0.0, 2.0])  # z row of the g tensor of the susceptibilities
    if spec is not None:
        sp = SpinModelSpec.of(spec)
        if sp.family != "anderson_impurity_1d":
            raise ValueError(f"Expected spec.family == 'anderson_impurity_1d', got {sp.family!r}")
        im = sp.to_impurity_model()
        geom = "chain"
        nb = int(im.n_bath)
        unit = energy_to_mev(1.0, coupling_unit(sp))
        uf = unit * float(im.U)
        ef = unit * float(im.eps_f)
        hz = unit * float(im.hz_imp)
        hz_uniform = unit * float(getattr(im, "hz", getattr(im, "_uniform_hz", 0.0)))
        tb = unit * float(im.t)
        vh = unit * float(im.V_hyb)
        ub = unit * float(im.U_bath)
        mub = unit * float(im.mu_bath)
        per_b = bool(im.periodic_bath)
        g_row = sp.moment_g_tensor()[2]
        unused = [k for k in ("n_elec", "n_up", "n_down", "two_sz", "sz_target", "eta", "spectral_eta") if k in sp._effective_explicit_keys()]
        if unused:
            warnings.warn(
                f"{', '.join(unused)} of the specification: not used here. All electron numbers enter, at the chemical potential `mu_meV`, "
                "and `eta_broadening_meV` is the broadening.",
                UserWarning,
                stacklevel=2,
            )
    else:
        geom = str(bath_geometry).strip().lower()
        uf = float(U_f_meV)
        ef = (-0.5 * uf) if eps_f_meV is None else float(eps_f_meV)
        hz = float(hz_imp_meV)
        hz_uniform = 0.0
        tb = float(t_bath_meV)
        vh = float(V_hyb_meV)
        ub = float(U_bath_meV)
        mub = float(mu_bath_meV)
        per_b = bool(periodic_bath)
        if geom == "star":
            if bath_energies_meV is not None:
                eb_arr = np.asarray(bath_energies_meV, dtype=np.float64).reshape(-1)
                nb = int(eb_arr.size)
            else:
                nb = int(n_bath)
                eb_arr = np.linspace(-1.5 * tb, +1.5 * tb, nb, dtype=np.float64) if nb > 1 else np.zeros(1)
            if bath_hybridizations_meV is not None:
                vb_arr = np.asarray(bath_hybridizations_meV, dtype=np.float64).reshape(-1)
            else:
                vb_arr = np.full(nb, vh / math.sqrt(max(1, nb)), dtype=np.float64)
            if eb_arr.size != nb or vb_arr.size != nb:
                raise ValueError("bath_energies_meV and bath_hybridizations_meV must have identical length.")
        elif geom == "chain":
            nb = int(n_bath)
        else:
            raise ValueError(f"bath_geometry must be 'star' or 'chain', got {bath_geometry!r}")

    if nb < 1:
        raise ValueError(f"Anderson impurity requires n_bath >= 1, got {nb}")
    n_orb = 1 + nb
    if 2 * n_orb > 20:
        msg = (
            f"Full multi-sector finite-T Anderson impurity requires 1 + n_bath <= 10 orbitals "
            f"(P <= 20 qubits), got n_bath={nb} (P={2 * n_orb})."
        )
        raise SolverRefusalError(
            msg,
            {
                "solver": "finite_t_anderson_impurity",
                "eligible": False,
                "n_bath": nb,
                "num_qubits": 2 * n_orb,
                "reason": msg,
                "valid_alternatives": ["SingleImpurityAndersonChain.exact_sector_ed", "run_anderson_impurity_camps"],
            },
        )

    mu_f = float(mu_meV)
    sgn_sp = 1.0 if spin == "up" else -1.0

    # Construct exact grand-canonical single-particle matrix h_{1p, spin} (for U_f = U_bath = 0)
    # and many-body grand-canonical Pauli Hamiltonian H - mu N
    h1p_up = np.zeros((n_orb, n_orb), dtype=np.float64)
    h1p_dn = np.zeros((n_orb, n_orb), dtype=np.float64)
    h1p_up[0, 0] = (ef - mu_f) - 0.5 * (hz + hz_uniform)
    h1p_dn[0, 0] = (ef - mu_f) + 0.5 * (hz + hz_uniform)
    hops: List[Tuple[int, int, float]] = []
    u_vec = np.zeros(n_orb, dtype=np.float64)
    u_vec[0] = uf

    if geom == "star":
        for k in range(nb):
            ek = float(eb_arr[k])
            vk = float(vb_arr[k])
            h1p_up[1 + k, 1 + k] = ek - 0.5 * hz_uniform
            h1p_dn[1 + k, 1 + k] = ek + 0.5 * hz_uniform
            h1p_up[0, 1 + k] = h1p_up[1 + k, 0] = vk
            h1p_dn[0, 1 + k] = h1p_dn[1 + k, 0] = vk
            if abs(vk) > 1.0e-15:
                hops.append((0, 1 + k, vk))
        bath_e_out = eb_arr.copy()
        bath_v_out = vb_arr.copy()
    else:
        for i in range(1, n_orb):
            h1p_up[i, i] = -(mub + mu_f) - 0.5 * hz_uniform
            h1p_dn[i, i] = -(mub + mu_f) + 0.5 * hz_uniform
            u_vec[i] = ub
        if abs(vh) > 1.0e-15:
            h1p_up[0, 1] = h1p_up[1, 0] = -vh
            h1p_dn[0, 1] = h1p_dn[1, 0] = -vh
            hops.append((0, 1, -vh))
        for i in range(1, n_orb - 1):
            if abs(tb) > 1.0e-15:
                h1p_up[i, i + 1] = h1p_up[i + 1, i] = -tb
                h1p_dn[i, i + 1] = h1p_dn[i + 1, i] = -tb
                hops.append((i, i + 1, -tb))
        if per_b and nb >= 3 and abs(tb) > 1.0e-15:
            h1p_up[1, n_orb - 1] = h1p_up[n_orb - 1, 1] = -tb
            h1p_dn[1, n_orb - 1] = h1p_dn[n_orb - 1, 1] = -tb
            hops.append((1, n_orb - 1, -tb))
        # Equivalent star-bath representation via diagonalization of h_bath
        ev_b, ec_b = np.linalg.eigh(h1p_up[1:, 1:])
        v_chain = h1p_up[0, 1:]
        bath_e_out = ev_b.copy()
        bath_v_out = np.abs(ec_b.T @ v_chain)

    m_req = str(method).strip().lower()
    total_hilbert_dim = 1 << (2 * n_orb)
    if m_req == "auto":
        resolved_method = (
            "exact_sector_lehmann"
            if total_hilbert_dim <= int(exact_max_total_dim)
            else "sector_ftlm"
        )
    else:
        resolved_method = method

    has_spin_field = bool(float(np.max(np.abs(np.diag(h1p_up) - np.diag(h1p_dn)))) > 1.0e-12)
    cpp_mod = _try_load_dmft_cpp() if bool(use_cpp) else None
    can_use_cpp_imp = (
        cpp_mod is not None
        and n_orb <= 10
        and not (bool(compute_susceptibility) and str(resolved_method).strip().lower() in ("sector_ftlm", "ftlm"))
        and not (bool(compute_susceptibility) and has_spin_field)
    )

    cpp_chi_orb0: np.ndarray | None = None
    if can_use_cpp_imp:
        w_in = (
            np.empty(0, dtype=np.float64)
            if omegas_meV is None
            else np.ascontiguousarray(omegas_meV, dtype=np.float64).reshape(-1)
        )
        u_tau_in = (
            np.linspace(0.0, 1.0, 41, dtype=np.float64)
            if tau_rel_grid is None
            else np.ascontiguousarray(tau_rel_grid, dtype=np.float64).reshape(-1)
        )
        d_cpp = cpp_mod.solve_fermion_sector_greens_cpp(
            n_orb=n_orb,
            onsite_up_meV=np.diag(h1p_up).tolist(),
            onsite_dn_meV=np.diag(h1p_dn).tolist(),
            hubbard_u_meV=u_vec.tolist(),
            hop_up=hops,
            hop_dn=hops,
            heis_bonds=[],
            temperatures_K=temps,
            orbitals_sel=[0],
            spin_is_up=(str(spin) == "up"),
            method=str(resolved_method).strip().lower(),
            n_matsubara=int(n_matsubara),
            omegas_meV=w_in,
            eta_broadening_meV=float(eta_broadening_meV),
            tau_rel_grid=u_tau_in,
            compute_orb0_kubo_chi=bool(compute_susceptibility),
            compute_bilayer_rung_obs=False,
            exact_max_total_dim=int(exact_max_total_dim),
            exact_sector_dim_cutoff=int(exact_sector_dim_cutoff),
            krylov_dim=int(krylov_dim),
            n_samples_per_sector=int(n_samples_per_sector),
            n_deflate=int(n_deflate),
            seed=int(seed) & 0xFFFFFFFFFFFFFFFF,
        )
        fg_res = _cpp_greens_dict_to_result(
            d_cpp, orbitals=(0,), spin=str(spin), include_thermo=bool(compute_susceptibility)
        )
        n_sp = fg_res.occupancies[:, 0]
        d_occ = fg_res.double_occupancies[:, 0]
        n_opp = np.asarray(d_cpp["occupancies_opposite_spin"], dtype=np.float64)[:, 0]
        if compute_susceptibility:
            cpp_chi_orb0 = np.asarray(d_cpp["chi_orb0_local_kubo_emu_per_mol"], dtype=np.float64)
        decomp = None
        solver = None
    else:
        c0_gc, h_tab_gc, up_q, dn_q = _compile_spinful_fermion_pauli_hamiltonian(
            n_orb,
            onsite_up_meV=np.diag(h1p_up),
            onsite_dn_meV=np.diag(h1p_dn),
            hop_bonds_up=hops,
            hubbard_u_meV=u_vec,
        )
        decomp = SectorDecomposition.from_pauli_fermion_hamiltonian(
            h_tab_gc,
            const_shift_meV=c0_gc,
            up_qubits=up_q,
            down_qubits=dn_q,
            mu_meV=0.0,  # already absorbed in onsite_up/dn so star bath eps_k stay relative to Fermi level
            num_sites=n_orb,
            energy_unit="meV",
            family="anderson_impurity_finite_t",
        )
        solver = SectorResolvedThermalSolver(decomp)

        # Solve single-particle Green's function on orbital 0 (both spins in a field to get <n_{f,up}>, <n_{f,dn}>)
        fg_res = solver.solve_fermionic_greens(
            temps,
            orbitals=(0,),
            spin=spin,
            method=resolved_method,
            n_matsubara=int(n_matsubara),
            omegas_meV=omegas_meV,
            eta_broadening_meV=float(eta_broadening_meV),
            tau_rel_grid=tau_rel_grid,
            compute_thermodynamics=bool(compute_susceptibility),
            exact_sector_dim_cutoff=int(exact_sector_dim_cutoff),
            krylov_dim=int(krylov_dim),
            n_samples_per_sector=int(n_samples_per_sector),
            n_deflate=int(n_deflate),
            seed=int(seed),
        )

        n_sp = fg_res.occupancies[:, 0]  # <n_{0, spin}>_T
        d_occ = fg_res.double_occupancies[:, 0]  # <n_{0, up} n_{0, dn}>_T
        if not has_spin_field:
            n_opp = n_sp.copy()
        else:
            opp_spin = "down" if spin == "up" else "up"
            fg_opp = solver.solve_fermionic_greens(
                temps,
                orbitals=(0,),
                spin=opp_spin,
                method=resolved_method,
                n_matsubara=max(4, min(8, int(n_matsubara))),
                omegas_meV=np.array([0.0]),
                eta_broadening_meV=float(eta_broadening_meV),
                tau_rel_grid=np.array([0.0, 1.0]),
                compute_thermodynamics=False,
                exact_sector_dim_cutoff=int(exact_sector_dim_cutoff),
                krylov_dim=int(krylov_dim),
                n_samples_per_sector=int(n_samples_per_sector),
                n_deflate=int(n_deflate),
                seed=int(seed) + 17,
            )
            n_opp = fg_opp.occupancies[:, 0]

    imp_occ = n_sp + n_opp
    imp_s2 = np.maximum(0.0, 0.75 * (imp_occ - 2.0 * d_occ))

    # Non-interacting Weiss Green's function G_{0,f}(z), hybridization Delta(z), and Dyson self-energy Sigma_f(z)
    h1p_sel = h1p_up if spin == "up" else h1p_dn
    iw_grid = 1j * fg_res.matsubara_omegas_meV  # (n_T, n_iw)
    g0_iw = _single_particle_subblock_resolvent(h1p_sel, iw_grid, n_sub=1)[..., 0, 0]
    gf_iw = fg_res.greens_matsubara[:, :, 0, 0]
    delta_iw = iw_grid - h1p_sel[0, 0] - (1.0 / g0_iw)
    if abs(ub) <= 1.0e-14:
        sigma_iw = (1.0 / g0_iw) - (1.0 / gf_iw)
    else:
        # When U_bath != 0, define local Dyson self-energy relative to bare (U_f=U_bath=0) G_{0,f}
        sigma_iw = (1.0 / g0_iw) - (1.0 / gf_iw)

    z_ret = fg_res.omegas_meV.astype(np.complex128) + 1j * float(fg_res.eta_broadening_meV)
    g0_ret_1d = _single_particle_subblock_resolvent(h1p_sel, z_ret, n_sub=1)[:, 0, 0]
    gf_ret = fg_res.greens_retarded[:, :, 0, 0]
    a_f = fg_res.spectral_density_diag[:, :, 0]
    sigma_ret = (1.0 / g0_ret_1d[None, :]) - (1.0 / gf_ret)

    w0 = fg_res.matsubara_omegas_meV[:, 0]
    z_qp = 1.0 / np.maximum(1.0e-12, 1.0 - np.imag(sigma_iw[:, 0]) / w0)

    # Local f-orbital Kubo susceptibility and incremental impurity susceptibility
    n_t = temps.size
    chi_f_loc: np.ndarray | None = None
    chi_imp_inc: np.ndarray | None = None
    if compute_susceptibility:
        if cpp_chi_orb0 is not None:
            chi_f_loc = cpp_chi_orb0
        else:
            assert decomp is not None and solver is not None
            op_mf_z = InterSectorOperator.fermion_magnetic_moment(decomp, axis="z", orbitals=(0,))
            th_f = solver.solve(
                temps,
                method=fg_res.method_used,
                probe_operator_b=op_mf_z,
                omegas_meV=np.array([-1.0, 0.0, 1.0]),
                eta_broadening_meV=max(0.1, float(eta_broadening_meV)),
                compute_susceptibility=False,
                include_van_vleck=False,
                exact_sector_dim_cutoff=int(exact_sector_dim_cutoff),
                krylov_dim=int(krylov_dim),
                n_samples_per_sector=int(n_samples_per_sector),
                n_deflate=int(n_deflate),
                seed=int(seed),
            )
            assert th_f.chi_kubo_from_spectrum_ion_meV_inv is not None
            chi_f_loc = CHI_ION_MEV_TO_EMU_PER_MOL * th_f.chi_kubo_from_spectrum_ion_meV_inv

        assert fg_res.thermodynamics is not None
        chi_tot_zz = float(n_orb) * fg_res.thermodynamics.chi_spin_tensor_emu_per_mol[:, 2, 2]
        if abs(ub) <= 1.0e-14:
            betas = 1.0 / (KB_MEV_PER_K * temps)
            ev_b = np.concatenate([np.linalg.eigvalsh(h1p[1:, 1:]) for h1p in (h1p_up, h1p_dn)])
            half_be = np.clip(0.5 * betas[:, None] * ev_b[None, :], -300.0, +300.0)
            sech_sq = 1.0 / (np.cosh(half_be) ** 2)
            chi_bath_0 = CHI_ION_MEV_TO_EMU_PER_MOL * betas * np.sum(0.25 * sech_sq, axis=1)
            chi_imp_inc = chi_tot_zz - chi_bath_0
        else:
            # Solve the exact isolated interacting bath (n_bath orbitals, U_bath = ub) for continuous chi_imp = chi_tot - chi_bath
            b_hops = [(u - 1, v - 1, c) for u, v, c in hops if u >= 1 and v >= 1]
            b_u_vec = np.full(nb, ub, dtype=np.float64)
            c0_b, h_tab_b, up_qb, dn_qb = _compile_spinful_fermion_pauli_hamiltonian(
                nb,
                onsite_up_meV=np.diag(h1p_up)[1:],
                onsite_dn_meV=np.diag(h1p_dn)[1:],
                hop_bonds_up=b_hops,
                hubbard_u_meV=b_u_vec,
            )
            dec_b = SectorDecomposition.from_pauli_fermion_hamiltonian(
                h_tab_b,
                const_shift_meV=c0_b,
                up_qubits=up_qb,
                down_qubits=dn_qb,
                mu_meV=0.0,
                num_sites=nb,
                energy_unit="meV",
                family="anderson_bath_finite_t",
            )
            sol_b = SectorResolvedThermalSolver(dec_b)
            th_b = sol_b.solve(
                temps,
                method="exact_sector_lehmann",
                compute_susceptibility=True,
                include_van_vleck=False,
                exact_sector_dim_cutoff=int(exact_sector_dim_cutoff),
            )
            chi_b_ten = getattr(th_b, "chi_spin_tensor_emu_per_mol", None)
            if chi_b_ten is None:
                chi_b_ten = th_b.chi_kubo_tensor_emu_per_mol
            chi_bath_u = float(nb) * chi_b_ten[:, 2, 2]
            chi_imp_inc = chi_tot_zz - chi_bath_u
        g_scale = (spin_z_g_factor(g_row, isotropic=not has_spin_field) / 2.0) ** 2  # everything above is for g = 2
        chi_f_loc, chi_imp_inc = g_scale * chi_f_loc, g_scale * chi_imp_inc

    # Verification audits
    nonint_err: float | None = None
    if abs(uf) <= 1.0e-13 and abs(ub) <= 1.0e-13:
        err_iw = float(np.max(np.abs(gf_iw - g0_iw)))
        err_ret = float(np.max(np.abs(gf_ret - g0_ret_1d[None, :])))
        nonint_err = max(err_iw, err_ret)

    causality_viol = float(max(0.0, float(np.max(np.imag(sigma_iw)))))

    # Particle-hole symmetry check:
    # PH holds when h1p[0,0] == -U_f/2, there is no field, U_bath == 0, and bath eigenvalues pair into +/- eps
    ev_bath_sorted = np.sort(bath_e_out)
    v2_order = (bath_v_out[np.argsort(bath_e_out)]) ** 2
    bath_ph = (
        float(np.max(np.abs(ev_bath_sorted + ev_bath_sorted[::-1]))) <= 1.0e-10
        and float(np.max(np.abs(v2_order - v2_order[::-1]))) <= 1.0e-10
    )
    is_ph = (
        abs((ef - mu_f) + 0.5 * uf) <= 1.0e-10
        and not has_spin_field
        and abs(ub) <= 1.0e-12
        and (bath_ph if geom == "star" else (not per_b and abs(mub + mu_f) <= 1.0e-12))
    )
    ph_err: float | None = None
    if is_ph:
        err_occ = float(np.max(np.abs(imp_occ - 1.0)))
        err_re_g = float(np.max(np.abs(np.real(gf_iw))))
        err_re_sig = float(np.max(np.abs(np.real(sigma_iw) - 0.5 * uf)))
        ph_err = max(err_occ, err_re_g, err_re_sig)

    # High-frequency Matsubara moment check via O(omega^{-4}) Richardson elimination of 1/omega^2 tail
    sig_inf_exact = uf * n_opp
    sig_m1_exact = (uf * uf) * n_opp * (1.0 - n_opp)
    if fg_res.matsubara_omegas_meV.shape[1] >= 2 and abs(ub) <= 1.0e-14:
        wa = fg_res.matsubara_omegas_meV[:, -2]
        wb = fg_res.matsubara_omegas_meV[:, -1]
        wa2, wb2 = wa * wa, wb * wb
        den_r = np.maximum(1.0e-15, wb2 - wa2)
        re_a = np.real(sigma_iw[:, -2])
        re_b = np.real(sigma_iw[:, -1])
        sig_inf_rich = (wb2 * re_b - wa2 * re_a) / den_r

        m1_a = -wa * np.imag(sigma_iw[:, -2])
        m1_b = -wb * np.imag(sigma_iw[:, -1])
        sig_m1_rich = (wb2 * m1_b - wa2 * m1_a) / den_r
        hartree_err = float(np.max(np.abs(sig_inf_rich - sig_inf_exact)))
        m1_err = float(np.max(np.abs(sig_m1_rich - sig_m1_exact)))
    else:
        hartree_err = float(np.max(np.abs(np.real(sigma_iw[:, -1]) - sig_inf_exact)))
        m1_err = float(np.max(np.abs(-fg_res.matsubara_omegas_meV[:, -1] * np.imag(sigma_iw[:, -1]) - sig_m1_exact)))

    _ = sgn_sp
    return FiniteTAndersonImpurityResult(
        method_used=fg_res.method_used,
        is_exact=fg_res.is_exact,
        bath_geometry=geom,
        n_bath=nb,
        n_total_orbitals=n_orb,
        eps_f_meV=ef,
        U_f_meV=uf,
        mu_meV=mu_f,
        hz_imp_meV=hz,
        bath_energies_meV=bath_e_out,
        bath_hybridizations_meV=bath_v_out,
        temperatures_K=temps,
        matsubara_omegas_meV=fg_res.matsubara_omegas_meV,
        greens_f_matsubara=gf_iw,
        g0_f_matsubara=g0_iw,
        hybridization_matsubara_meV=delta_iw,
        self_energy_matsubara_meV=sigma_iw,
        omegas_meV=fg_res.omegas_meV,
        eta_broadening_meV=fg_res.eta_broadening_meV,
        greens_f_retarded=gf_ret,
        spectral_A_f_per_meV=a_f,
        self_energy_retarded_meV=sigma_ret,
        tau_rel_grid=fg_res.tau_rel_grid,
        greens_f_tau=np.real(fg_res.greens_tau[:, :, 0, 0]),
        impurity_occupancy=imp_occ,
        impurity_double_occupancy=d_occ,
        impurity_local_moment_s2=imp_s2,
        quasiparticle_weight_z_est=z_qp,
        chi_f_local_kubo_emu_per_mol=chi_f_loc,
        chi_imp_incremental_emu_per_mol=chi_imp_inc,
        is_particle_hole_symmetric=is_ph,
        noninteracting_resolvent_max_abs_error=nonint_err,
        causality_max_violation_meV=causality_viol,
        ph_symmetry_max_abs_error=ph_err,
        sigma_hartree_analytic_meV=sig_inf_exact,
        sigma_moment1_analytic_meV2=sig_m1_exact,
        hartree_high_freq_abs_error_meV=hartree_err,
        moment1_high_freq_abs_error_meV2=m1_err,
        pole_sum_rule_max_abs_error=fg_res.pole_sum_rule_max_abs_error,
        kms_tau_boundary_max_abs_error=fg_res.kms_tau_boundary_max_abs_error,
        greens_matsubara_err=fg_res.greens_matsubara_err[:, :, 0, 0],
        krylov_truncation_rel_audit=fg_res.krylov_truncation_rel_audit,
        sector_greens=fg_res,
        elapsed_s=time.perf_counter() - t0,
    )


def compare_finite_t_impurity_with_zero_t_lanczos(
    *,
    n_sites: int = 4,
    t_bath_meV: float = 1.0,
    V_hyb_meV: float = 0.45,
    U_f_meV: float = 4.0,
    eps_f_meV: float | None = None,
    low_temperature_K: float = 0.05,
    eta_broadening_meV: float = 0.10,
    w_min_meV: float | None = None,
    w_max_meV: float | None = None,
    num_omega: int | None = None,
) -> Dict[str, Any]:
    """
    Cross-checks the grand-canonical finite-temperature Lehmann solver
    (:func:`solve_finite_t_anderson_impurity`) at low temperature ``k_B T << Delta E`` against
    the independent zero-temperature canonical continued-fraction Lanczos solver
    (:meth:`SingleImpurityAndersonChain.exact_sector_ed`).

    The Green's functions are compared from ``w_min_meV`` to ``w_max_meV``. The default window reaches 2.5 meV plus the
    hybridization (by which the levels repel each other) beyond the levels of the impurity and the edges of the bath, at least from -5 to
    5 meV, in steps of 0.05 meV or of the broadening if that is smaller.
    """
    L = int(n_sites)
    ef = (-0.5 * float(U_f_meV)) if eps_f_meV is None else float(eps_f_meV)
    reach = max(5.0, max(abs(ef), abs(ef + float(U_f_meV)), 2.0 * abs(float(t_bath_meV))) + abs(float(V_hyb_meV)) + 2.5)
    w_lo = -reach if w_min_meV is None else float(w_min_meV)
    w_hi = reach if w_max_meV is None else float(w_max_meV)
    if num_omega is None:
        num_omega = int(math.ceil(abs(w_hi - w_lo) / min(0.05, max(abs(float(eta_broadening_meV)), 1.0e-3)) - 1.0e-9)) + 1
    chain0 = SingleImpurityAndersonChain(
        L,
        bc="open",
        t=float(t_bath_meV),
        V_hyb=float(V_hyb_meV),
        U=float(U_f_meV),
        eps_f=ef,
        n_up=L // 2,
        n_down=L - (L // 2),
    )
    ed0 = chain0.exact_sector_ed(
        compute_gap=True,
        compute_spectral=True,
        omega_min=w_lo,
        omega_max=w_hi,
        num_omega=int(num_omega),
        eta=float(eta_broadening_meV),
        lanczos_poles=120,
    )
    w_grid = np.asarray(ed0["omega_grid"], dtype=np.float64)
    g0_zero_t = np.asarray(ed0["greens_re_imp"], dtype=np.float64) + 1j * np.asarray(
        ed0["greens_im_imp"], dtype=np.float64
    )
    a0_zero_t = np.asarray(ed0["spectral_A_imp"], dtype=np.float64)

    ft_up = solve_finite_t_anderson_impurity(
        [float(low_temperature_K)],
        U_f_meV=float(U_f_meV),
        eps_f_meV=ef,
        mu_meV=0.0,
        bath_geometry="chain",
        n_bath=L - 1,
        t_bath_meV=float(t_bath_meV),
        V_hyb_meV=float(V_hyb_meV),
        spin="up",
        method="exact_sector_lehmann",
        omegas_meV=w_grid,
        eta_broadening_meV=float(eta_broadening_meV),
        compute_susceptibility=False,
    )
    if L % 2 == 0:
        g_ft = ft_up.greens_f_retarded[0]
        a_ft = ft_up.spectral_A_f_per_meV[0]
    else:
        ft_dn = solve_finite_t_anderson_impurity(
            [float(low_temperature_K)],
            U_f_meV=float(U_f_meV),
            eps_f_meV=ef,
            mu_meV=0.0,
            bath_geometry="chain",
            n_bath=L - 1,
            t_bath_meV=float(t_bath_meV),
            V_hyb_meV=float(V_hyb_meV),
            spin="down",
            method="exact_sector_lehmann",
            omegas_meV=w_grid,
            eta_broadening_meV=float(eta_broadening_meV),
            compute_susceptibility=False,
        )
        g_ft = 0.5 * (ft_up.greens_f_retarded[0] + ft_dn.greens_f_retarded[0])
        a_ft = 0.5 * (ft_up.spectral_A_f_per_meV[0] + ft_dn.spectral_A_f_per_meV[0])

    return {
        "n_sites": L,
        "low_temperature_K": float(low_temperature_K),
        "kbt_meV": float(KB_MEV_PER_K * low_temperature_K),
        "zero_t_sector_gap_meV": ed0.get("gap"),
        "occupancy_abs_diff": abs(float(ft_up.impurity_occupancy[0]) - float(ed0["impurity_occupancy"])),
        "double_occupancy_abs_diff": abs(
            float(ft_up.impurity_double_occupancy[0]) - float(ed0["impurity_double_occupancy"])
        ),
        "retarded_greens_max_abs_diff": float(np.max(np.abs(g_ft - g0_zero_t))),
        "spectral_A_max_abs_diff": float(np.max(np.abs(a_ft - a0_zero_t))),
    }


# ============================================================================
# Stage 3: Single-Band ED-DMFT Self-Consistent Loop & Bath Sensitivity Audit
# ============================================================================


@dataclass
class EDDMFTResult:
    """Self-consistent single-band Exact-Diagonalization DMFT result at finite temperature."""

    converged: bool
    iterations_used: int
    lattice: str  # "bethe" or "square_2d"
    half_bandwidth_meV: float
    dos_second_moment_meV2: float
    t_meV: float
    t_prime_meV: float
    U_meV: float
    mu_meV: float
    temperature_K: float
    n_bath: int
    weight_power: float
    fit_target: str
    enforce_ph_symmetry: bool
    bath_energies_meV: np.ndarray  # (n_bath,)
    bath_hybridizations_meV: np.ndarray  # (n_bath,)
    matsubara_omegas_meV: np.ndarray  # (n_iw,)
    g_loc_matsubara: np.ndarray  # (n_iw,) complex128
    g_imp_matsubara: np.ndarray  # (n_iw,) complex128
    self_energy_matsubara_meV: np.ndarray  # (n_iw,) complex128
    delta_target_matsubara_meV: np.ndarray  # (n_iw,) complex128
    delta_bath_matsubara_meV: np.ndarray  # (n_iw,) complex128
    quasiparticle_weight_z: float
    occupancy: float
    double_occupancy: float
    local_moment_s2: float
    chi_local_kubo_emu_per_mol: float
    phase_diagnosis: str  # "noninteracting_metal", "correlated_fermi_liquid", or "mott_insulator"
    self_consistency_delta_diff_meV: float
    gloc_gimp_matsubara_max_diff: float
    bath_fit_cost: float
    bath_fit_multistart_spread: float
    hybridization_sum_rule_abs_mismatch_meV2: float  # |sum_k V_k^2 - M_2^{DOS}| at U=0 / Bethe reference
    iteration_history: List[Dict[str, float]]
    impurity_result: FiniteTAndersonImpurityResult
    elapsed_s: float
    warnings: List[str] = field(default_factory=list)
    # With `enforce_ph_symmetry`, `self_energy_matsubara_meV` has Re Sigma overwritten by U/2, so particle-hole
    # symmetry of the returned Sigma holds by construction. This is the deviation of the RAW final impurity
    # Sigma before that overwrite (the genuine PH-symmetry audit); `None` when no symmetry was enforced.
    ph_raw_re_sigma_max_dev_meV: float | None = None

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "converged": self.converged,
            "iterations_used": self.iterations_used,
            "lattice": self.lattice,
            "half_bandwidth_meV": self.half_bandwidth_meV,
            "U_meV": self.U_meV,
            "U_over_D": self.U_meV / max(1.0e-12, self.half_bandwidth_meV),
            "mu_meV": self.mu_meV,
            "temperature_K": self.temperature_K,
            "n_bath": self.n_bath,
            "weight_power": self.weight_power,
            "fit_target": self.fit_target,
            "bath_energies_meV": self.bath_energies_meV.tolist(),
            "bath_hybridizations_meV": self.bath_hybridizations_meV.tolist(),
            "quasiparticle_weight_z": self.quasiparticle_weight_z,
            "occupancy": self.occupancy,
            "double_occupancy": self.double_occupancy,
            "local_moment_s2": self.local_moment_s2,
            "chi_local_kubo_emu_per_mol": self.chi_local_kubo_emu_per_mol,
            "phase_diagnosis": self.phase_diagnosis,
            "self_consistency_delta_diff_meV": self.self_consistency_delta_diff_meV,
            "gloc_gimp_matsubara_max_diff": self.gloc_gimp_matsubara_max_diff,
            "bath_fit_cost": self.bath_fit_cost,
            "bath_fit_multistart_spread": self.bath_fit_multistart_spread,
            "hybridization_sum_rule_abs_mismatch_meV2": self.hybridization_sum_rule_abs_mismatch_meV2,
            "ph_raw_re_sigma_max_dev_meV": self.ph_raw_re_sigma_max_dev_meV,
            "bath_discretization_caveat": (
                f"ED-DMFT with N_b={self.n_bath} discrete star-bath orbitals approximates continuous "
                "Delta(i*omega_n); always inspect audit_ed_dmft_bath_sensitivity across N_b and weight_power."
            ),
            "warnings": list(self.warnings),
            "elapsed_s": round(self.elapsed_s, 4),
        }

    def real_frequency_spectrum(self, **kwargs: Any) -> Any:
        """Continues `EDDMFTResult` to smooth thermodynamic-limit `A_loc(omega)` via Dyson & direct continuation."""
        from .analytic_continuation import dmft_real_frequency_spectrum

        return dmft_real_frequency_spectrum(self, **kwargs)


@dataclass
class DMFTBathSensitivityAudit:
    """
    Systematic bath-discretization and cost-function sensitivity audit for single-band ED-DMFT
    across ``n_bath``, ``weight_power``, and ``initial_guess`` branches.
    """

    lattice: str
    U_meV: float
    half_bandwidth_meV: float
    temperature_K: float
    runs: List[Dict[str, Any]]
    z_min: float
    z_max: float
    z_spread: float
    double_occupancy_min: float
    double_occupancy_max: float
    double_occupancy_spread: float
    sigma_iw0_imag_spread_meV: float
    coexistence_hysteresis_detected: bool | None
    consistent_phase_across_runs: bool
    warnings: List[str] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "lattice": self.lattice,
            "U_meV": self.U_meV,
            "half_bandwidth_meV": self.half_bandwidth_meV,
            "temperature_K": self.temperature_K,
            "n_runs": len(self.runs),
            "z_min": self.z_min,
            "z_max": self.z_max,
            "z_spread": self.z_spread,
            "double_occupancy_min": self.double_occupancy_min,
            "double_occupancy_max": self.double_occupancy_max,
            "double_occupancy_spread": self.double_occupancy_spread,
            "sigma_iw0_imag_spread_meV": self.sigma_iw0_imag_spread_meV,
            "coexistence_hysteresis_detected": self.coexistence_hysteresis_detected,
            "consistent_phase_across_runs": self.consistent_phase_across_runs,
            "runs": self.runs,
        }


def run_ed_dmft(
    *,
    U_meV: float = 2.0,
    t_meV: float = 1.0,
    t_prime_meV: float = 0.0,
    mu_meV: float | None = None,
    temperature_K: float = 1.5,
    lattice: str = "bethe",
    n_bath: int = 4,
    n_matsubara: int = 64,
    n_fit_matsubara: int = 32,
    weight_power: float = 1.0,
    fit_target: str = "hybridization",
    enforce_ph_symmetry: bool | None = None,
    initial_guess: str = "metallic",
    initial_bath: Tuple[Sequence[float], Sequence[float]] | None = None,
    mixing: float = 0.5,
    max_iter: int = 40,
    tol_meV: float = 1.0e-5,
    eta_broadening_meV: float = 0.08,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    n_multistart: int = 8,
    allow_large_bath: bool = False,
    seed: int = 42,
    use_cpp: bool = True,
) -> EDDMFTResult:
    """
    Runs a single-band finite-temperature Exact-Diagonalization DMFT self-consistency loop on
    either the semicircular Bethe lattice (``lattice="bethe"``, ``D = 2*t_meV``) or the 2D
    square lattice (``lattice="square_2d"``, ``D = 4*t_meV`` at ``t_prime_meV = 0``).

    Convention: bare local orbital energy is ``0``, so half-filling on bipartite lattices
    (``t_prime_meV = 0``) corresponds to ``mu_meV = U_meV / 2`` (default when ``mu_meV is None``).
    Interactive laptop runs should use ``n_bath in {2, 3, 4}`` (``n_bath == 5`` takes ~10 s;
    ``n_bath >= 6`` is refused unless ``allow_large_bath=True`` because ``4^(1 + n_bath) >= 16,384``
    sectors per DMFT iteration become prohibitively slow in pure Python).
    """
    t0 = time.perf_counter()
    lat = str(lattice).strip().lower()
    if lat not in ("bethe", "square_2d"):
        raise ValueError(f"lattice must be 'bethe' or 'square_2d', got {lattice!r}")
    nb = int(n_bath)
    cpp_mod = _try_load_dmft_cpp() if bool(use_cpp) else None
    nb_cap = (7 if cpp_mod is not None else 6) if bool(allow_large_bath) else 5
    if nb < 1 or nb > nb_cap:
        msg = (
            f"Single-site finite-T ED-DMFT interactive cap is 1 <= n_bath <= {nb_cap} (got n_bath={nb}); "
            "n_bath in {2, 3, 4} finishes in < 1 s while n_bath >= 6 requires 4^7 = 16,384-state multi-sector "
            "diagonalizations at every DMFT iteration (pass allow_large_bath=True up to n_bath=6 only for offline runs)."
        )
        raise SolverRefusalError(
            msg,
            {
                "solver": "ed_dmft",
                "eligible": False,
                "n_bath": nb,
                "reason": msg,
                "valid_alternatives": ["run_ed_dmft(n_bath=4)", "run_ed_dmft(n_bath=5)"],
            },
        )
    temp_k = float(temperature_K)
    if not (math.isfinite(temp_k) and temp_k > 0.0):
        raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K!r}.")

    u_val = float(U_meV)
    t_val = float(t_meV)
    tp_val = float(t_prime_meV)
    mu_val = (0.5 * u_val) if mu_meV is None else float(mu_meV)
    for _nm, _vl in (
        ("U_meV", u_val),
        ("t_meV", t_val),
        ("t_prime_meV", tp_val),
        ("mu_meV", mu_val),
        ("weight_power", float(weight_power)),
        ("mixing", float(mixing)),
        ("tol_meV", float(tol_meV)),
        ("eta_broadening_meV", float(eta_broadening_meV)),
    ):
        if not math.isfinite(_vl):
            raise ValueError(f"{_nm} must be finite, got {_vl!r}.")
    ft_norm = _validate_dmft_fit_target(fit_target)
    ig_norm = _validate_dmft_initial_guess(initial_guess)
    eps_imp_rel = -mu_val  # eps_d - mu = 0 - mu

    if lat == "bethe":
        d_bw = 2.0 * abs(t_val)
        m2_dos = t_val * t_val
        eps_sq_grid = None
    else:
        eps_sq_grid = _build_square_2d_dispersion_grid(t_val, tp_val, nk_quarter=64)
        d_bw = float(0.5 * (np.max(eps_sq_grid) - np.min(eps_sq_grid)))
        m2_dos = float(np.mean(eps_sq_grid ** 2))

    is_bipartite_ph = abs(mu_val - 0.5 * u_val) <= 1.0e-10 and (lat == "bethe" or abs(tp_val) <= 1.0e-12)
    ph_sym = is_bipartite_ph if enforce_ph_symmetry is None else bool(enforce_ph_symmetry)

    kbt = KB_MEV_PER_K * temp_k
    n_iw = max(16, int(n_matsubara))
    wn = (2.0 * np.arange(n_iw, dtype=np.float64) + 1.0) * math.pi * kbt
    iw = 1j * wn

    if cpp_mod is not None:
        init_eb = None if initial_bath is None else np.asarray(initial_bath[0], dtype=np.float64).reshape(nb)
        init_vb = None if initial_bath is None else np.asarray(initial_bath[1], dtype=np.float64).reshape(nb)
        ph_mode = -1 if enforce_ph_symmetry is None else (1 if bool(enforce_ph_symmetry) else 0)
        w_in = (
            np.empty(0, dtype=np.float64)
            if omegas_meV is None
            else np.ascontiguousarray(omegas_meV, dtype=np.float64).reshape(-1)
        )
        with scoped_solver_run(action="run_ed_dmft", family=f"dmft_{lat}", solver="ed_dmft_cpp20"):
            rc = cpp_mod.run_ed_dmft_cpp(
                U_meV=u_val,
                t_meV=t_val,
                t_prime_meV=tp_val,
                mu_meV=mu_val,
                temperature_K=temp_k,
                lattice=lat,
                n_bath=nb,
                n_matsubara=n_iw,
                n_fit_matsubara=int(n_fit_matsubara),
                weight_power=float(weight_power),
                fit_target=ft_norm,
                enforce_ph_mode=ph_mode,
                initial_guess=ig_norm,
                init_bath_eps=init_eb,
                init_bath_v=init_vb,
                mixing=float(mixing),
                max_iter=int(max_iter),
                tol_meV=float(tol_meV),
                eta_broadening_meV=float(eta_broadening_meV),
                omegas_meV=w_in,
                n_multistart=int(n_multistart),
                seed=int(seed) & 0xFFFFFFFFFFFFFFFF,
            )
        converged = bool(rc["converged"])
        it_used = int(rc["iterations_used"])
        eb = np.asarray(rc["bath_energies_meV"], dtype=np.float64)
        vb = np.asarray(rc["bath_hybridizations_meV"], dtype=np.float64)
        g_loc_fin = np.asarray(rc["g_loc_matsubara"], dtype=np.complex128)
        g_imp_fin = np.asarray(rc["g_imp_matsubara"], dtype=np.complex128)
        sig_fin = np.asarray(rc["self_energy_matsubara_meV"], dtype=np.complex128)
        delta_tgt_fin = np.asarray(rc["delta_target_matsubara_meV"], dtype=np.complex128)
        delta_bath_fin = np.asarray(rc["delta_bath_matsubara_meV"], dtype=np.complex128)
        z_fin = float(rc["quasiparticle_weight_z"])
        occ_fin = float(rc["occupancy"])
        docc_fin = float(rc["double_occupancy"])
        s2_fin = float(rc["local_moment_s2"])
        chi_fin = float(rc["chi_local_kubo_emu_per_mol"]) if nb <= 6 else float("nan")
        sc_diff = float(rc["self_consistency_delta_diff_meV"])
        gloc_gimp_diff = float(rc["gloc_gimp_matsubara_max_diff"])
        last_cost = _compute_star_bath_fit_cost(
            wn,
            delta_bath_fin,
            delta_tgt_fin,
            n_fit_matsubara=int(n_fit_matsubara),
            weight_power=float(weight_power),
            fit_target=ft_norm,
            eps_imp_rel_meV=eps_imp_rel,
        )
        last_spread = float(rc["bath_fit_multistart_spread"])
        history = [dict(h) for h in rc["history"]]
        imp_method_fin = "exact_sector_lehmann" if nb <= 6 else "sector_ftlm"
        imp_final = solve_finite_t_anderson_impurity(
            [temp_k],
            U_f_meV=u_val,
            eps_f_meV=0.0,
            mu_meV=mu_val,
            bath_geometry="star",
            bath_energies_meV=eb,
            bath_hybridizations_meV=vb,
            method=imp_method_fin,
            n_matsubara=n_iw,
            omegas_meV=omegas_meV,
            eta_broadening_meV=float(eta_broadening_meV),
            compute_susceptibility=(nb <= 6),
            exact_max_total_dim=65536,
            seed=int(seed) + 999,
            use_cpp=True,
        )
        if d_bw <= 1.0e-12:
            phase = "atomic_local_moment_insulator" if (abs(u_val) > 1.0e-12 and abs(occ_fin - 1.0) < 0.12) else "atomic_limit"
        elif abs(u_val) <= 1.0e-12:
            phase = "noninteracting_metal"
        elif _is_mott_insulating_self_energy(
            sig_fin, u_meV=u_val, occ=occ_fin, d_bw=d_bw, g_loc_iw=g_loc_fin, w0_meV=float(wn[0])
        ):
            phase = "mott_insulator"
        else:
            phase = "correlated_fermi_liquid"

        dmft_warnings_cpp: List[str] = []
        n_fit_eff = min(n_iw, max(1, int(n_fit_matsubara)))
        if d_bw > 1.0e-12 and float(wn[n_fit_eff - 1]) < 1.5 * d_bw:
            dmft_warnings_cpp.append(
                f"Matsubara bath fit window reaches only omega_{n_fit_eff - 1} = {float(wn[n_fit_eff - 1]):.2f} meV "
                f"< 1.5 * D ({1.5 * d_bw:.2f} meV); increase n_matsubara and n_fit_matsubara for low-T convergence."
            )
        if not converged:
            phase = f"unconverged_{phase}"
            dmft_warnings_cpp.append(
                f"ED-DMFT did not meet bath_step_diff <= {tol_meV:.2e} meV within max_iter={max_iter} "
                f"(final self_consistency_delta_diff = {sc_diff:.3e} meV); phase_diagnosis is flagged '{phase}'. "
                "Increase max_iter, adjust mixing, or compare metallic vs insulating initial_guess."
            )
        if lat == "bethe" and d_bw > 1.0e-12 and (kbt / d_bw) > 0.025 and abs(u_val) > 0.5 * d_bw:
            dmft_warnings_cpp.append(
                f"At k_B T / D = {kbt / d_bw:.3f} (> T_c / D ~ 0.02), single-site Bethe DMFT probes the smooth "
                "finite-temperature metal-insulator crossover rather than first-order coexistence."
            )
        if nb >= 5:
            dmft_warnings_cpp.append(
                f"n_bath = {nb} (4^{1 + nb} = {4 ** (1 + nb):,d} Fock states per iteration) increases runtime; "
                "use n_bath in {2, 3, 4} for rapid parameter sweeps."
            )
        m2_mismatch = abs(float(np.sum(vb * vb)) - m2_dos)
        return EDDMFTResult(
            converged=converged,
            iterations_used=it_used,
            lattice=lat,
            half_bandwidth_meV=d_bw,
            dos_second_moment_meV2=m2_dos,
            t_meV=t_val,
            t_prime_meV=tp_val,
            U_meV=u_val,
            mu_meV=mu_val,
            temperature_K=temp_k,
            n_bath=nb,
            weight_power=float(weight_power),
            fit_target=str(fit_target),
            enforce_ph_symmetry=ph_sym,
            bath_energies_meV=eb,
            bath_hybridizations_meV=vb,
            matsubara_omegas_meV=wn,
            g_loc_matsubara=g_loc_fin,
            g_imp_matsubara=g_imp_fin,
            self_energy_matsubara_meV=sig_fin,
            delta_target_matsubara_meV=delta_tgt_fin,
            delta_bath_matsubara_meV=delta_bath_fin,
            quasiparticle_weight_z=z_fin,
            occupancy=occ_fin,
            double_occupancy=docc_fin,
            local_moment_s2=s2_fin,
            chi_local_kubo_emu_per_mol=chi_fin,
            phase_diagnosis=phase,
            self_consistency_delta_diff_meV=sc_diff,
            gloc_gimp_matsubara_max_diff=gloc_gimp_diff,
            bath_fit_cost=last_cost,
            bath_fit_multistart_spread=last_spread,
            hybridization_sum_rule_abs_mismatch_meV2=m2_mismatch,
            iteration_history=history,
            impurity_result=imp_final,
            elapsed_s=time.perf_counter() - t0,
            warnings=dmft_warnings_cpp,
        )

    def eval_lattice_gloc_and_delta(sigma_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        zeta = iw + mu_val - sigma_vec
        if lat == "bethe":
            gl = _bethe_hilbert_transform(zeta, d_bw)
            dl = (t_val * t_val) * gl
        else:
            gl = _square_2d_gloc_exact(zeta, t_val, tp_val)
            dl = zeta - (1.0 / gl)
        return gl, dl

    # Initialize bath parameters
    if initial_bath is not None:
        eb = np.asarray(initial_bath[0], dtype=np.float64).reshape(nb)
        vb = np.asarray(initial_bath[1], dtype=np.float64).reshape(nb)
    else:
        guess_kind = str(initial_guess).strip().lower()
        if guess_kind in ("insulating", "mott", "atomic"):
            # Seed from atomic-limit self-energy Sigma_at(iw) = U/2 + (U^2/4)/(iw)
            sig0 = (0.5 * u_val) + (0.25 * u_val * u_val) / iw
        else:
            # Metallic Hartree seed Sigma_0(iw) = U/2 (exact for U=0 and PH-symmetric Fermi liquid start)
            sig0 = np.full(n_iw, 0.5 * u_val if is_bipartite_ph else 0.0, dtype=np.complex128)
        _, delta_init = eval_lattice_gloc_and_delta(sig0)
        eb, vb, _, _ = _fit_star_bath_multistart(
            wn,
            delta_init,
            n_bath=nb,
            half_bandwidth_meV=max(0.2, d_bw),
            enforce_ph_symmetry=ph_sym,
            weight_power=float(weight_power),
            fit_target=fit_target,
            eps_imp_rel_meV=eps_imp_rel,
            n_fit_matsubara=int(n_fit_matsubara),
            n_multistart=max(4, int(n_multistart)),
            seed=int(seed),
        )

    mix = float(np.clip(mixing, 0.05, 1.0))
    history: List[Dict[str, float]] = []
    converged = False
    it_used = 0
    last_cost = 0.0
    last_spread = 0.0
    delta_diff = float("inf")
    g_loc = np.zeros(n_iw, dtype=np.complex128)
    delta_tgt = np.zeros(n_iw, dtype=np.complex128)
    delta_bath_cur = _star_hybridization_eval(wn, eb, vb)

    for it in range(1, max(1, int(max_iter)) + 1):
        stm_check_stopped()
        it_used = it
        imp_it = solve_finite_t_anderson_impurity(
            [temp_k],
            U_f_meV=u_val,
            eps_f_meV=0.0,
            mu_meV=mu_val,
            bath_geometry="star",
            bath_energies_meV=eb,
            bath_hybridizations_meV=vb,
            method="exact_sector_lehmann",
            n_matsubara=n_iw,
            omegas_meV=np.array([0.0]),
            eta_broadening_meV=float(eta_broadening_meV),
            tau_rel_grid=np.array([0.0, 1.0]),
            compute_susceptibility=False,
            seed=int(seed) + it,
        )
        sig_imp = imp_it.self_energy_matsubara_meV[0]
        if ph_sym:
            # Enforce exact particle-hole Re Sigma(iw) == U/2 to eliminate finite-precision drift
            sig_imp = (0.5 * u_val) + 1j * np.imag(sig_imp)

        g_loc, delta_new_raw = eval_lattice_gloc_and_delta(sig_imp)
        n_cmp = min(n_iw, max(8, int(n_fit_matsubara)))
        delta_diff = float(np.max(np.abs(delta_new_raw[:n_cmp] - delta_bath_cur[:n_cmp])))
        z_cur = float(imp_it.quasiparticle_weight_z_est[0])
        history.append(
            {
                "iter": float(it),
                "delta_max_diff_meV": delta_diff,
                "z_est": z_cur,
                "double_occupancy": float(imp_it.impurity_double_occupancy[0]),
                "bath_fit_cost": last_cost,
            }
        )

        # Mix target hybridization and project onto star bath
        delta_tgt = delta_new_raw
        delta_mixed = (1.0 - mix) * delta_bath_cur + mix * delta_new_raw if it > 1 else delta_new_raw
        eb_next, vb_next, last_cost, last_spread = _fit_star_bath_multistart(
            wn,
            delta_mixed,
            n_bath=nb,
            half_bandwidth_meV=max(0.2, d_bw),
            enforce_ph_symmetry=ph_sym,
            weight_power=float(weight_power),
            fit_target=fit_target,
            eps_imp_rel_meV=eps_imp_rel,
            prev_bath=(eb, vb),
            n_fit_matsubara=int(n_fit_matsubara),
            n_multistart=max(4, int(n_multistart)),
            seed=int(seed) + 31 * it,
        )
        delta_bath_next = _star_hybridization_eval(wn, eb_next, vb_next)
        bath_step_diff = float(np.max(np.abs(delta_bath_next[:n_cmp] - delta_bath_cur[:n_cmp])))
        eb, vb, delta_bath_cur = eb_next, vb_next, delta_bath_next
        history[-1]["bath_fit_cost"] = last_cost
        history[-1]["bath_step_diff_meV"] = bath_step_diff
        if bath_step_diff <= float(tol_meV) and (it >= 2 or abs(u_val) <= 1.0e-13):
            converged = True
            break

    # Final full observable evaluation on the converged star bath
    imp_final = solve_finite_t_anderson_impurity(
        [temp_k],
        U_f_meV=u_val,
        eps_f_meV=0.0,
        mu_meV=mu_val,
        bath_geometry="star",
        bath_energies_meV=eb,
        bath_hybridizations_meV=vb,
        method="exact_sector_lehmann",
        n_matsubara=n_iw,
        omegas_meV=omegas_meV,
        eta_broadening_meV=float(eta_broadening_meV),
        compute_susceptibility=True,
        seed=int(seed) + 999,
    )
    sig_fin = imp_final.self_energy_matsubara_meV[0]
    ph_raw_dev: float | None = None
    if ph_sym:
        ph_raw_dev = float(np.max(np.abs(np.real(sig_fin) - 0.5 * u_val)))
        sig_fin = (0.5 * u_val) + 1j * np.imag(sig_fin)
    g_loc_fin, delta_tgt_fin = eval_lattice_gloc_and_delta(sig_fin)
    g_imp_fin = imp_final.greens_f_matsubara[0]
    delta_bath_fin = _star_hybridization_eval(wn, eb, vb)
    n_cmp = min(n_iw, max(8, int(n_fit_matsubara)))
    sc_diff = float(np.max(np.abs(delta_tgt_fin[:n_cmp] - delta_bath_fin[:n_cmp])))
    gloc_gimp_diff = float(np.max(np.abs(g_loc_fin[:n_cmp] - g_imp_fin[:n_cmp])))

    z_fin = float(1.0 / max(1.0e-12, 1.0 - float(np.imag(sig_fin[0])) / float(wn[0])))
    occ_fin = float(imp_final.impurity_occupancy[0])
    docc_fin = float(imp_final.impurity_double_occupancy[0])
    s2_fin = float(imp_final.impurity_local_moment_s2[0])
    chi_fin = float(imp_final.chi_f_local_kubo_emu_per_mol[0]) if imp_final.chi_f_local_kubo_emu_per_mol is not None else float("nan")
    last_cost = _compute_star_bath_fit_cost(
        wn,
        delta_bath_fin,
        delta_tgt_fin,
        n_fit_matsubara=int(n_fit_matsubara),
        weight_power=float(weight_power),
        fit_target=ft_norm,
        eps_imp_rel_meV=eps_imp_rel,
    )

    # Phase diagnosis based on low-frequency self-energy divergence (-Im Sigma(i*w_0) > -Im Sigma(i*w_1))
    if d_bw <= 1.0e-12:
        phase = "atomic_local_moment_insulator" if (abs(u_val) > 1.0e-12 and abs(occ_fin - 1.0) < 0.12) else "atomic_limit"
    elif abs(u_val) <= 1.0e-12:
        phase = "noninteracting_metal"
    elif _is_mott_insulating_self_energy(
        sig_fin, u_meV=u_val, occ=occ_fin, d_bw=d_bw, g_loc_iw=g_loc_fin, w0_meV=float(wn[0])
    ):
        # In a Mott insulator low-frequency spectral weight -Im G(i*w_0) is suppressed relative to U=0
        phase = "mott_insulator"
    else:
        phase = "correlated_fermi_liquid"

    dmft_warnings: List[str] = []
    n_fit_eff_py = min(n_iw, max(1, int(n_fit_matsubara)))
    if d_bw > 1.0e-12 and float(wn[n_fit_eff_py - 1]) < 1.5 * d_bw:
        dmft_warnings.append(
            f"Matsubara bath fit window reaches only omega_{n_fit_eff_py - 1} = {float(wn[n_fit_eff_py - 1]):.2f} meV "
            f"< 1.5 * D ({1.5 * d_bw:.2f} meV); increase n_matsubara and n_fit_matsubara for low-T convergence."
        )
    if not converged:
        phase = f"unconverged_{phase}"
        dmft_warnings.append(
            f"ED-DMFT did not meet bath_step_diff <= {tol_meV:.2e} meV within max_iter={max_iter} "
            f"(final self_consistency_delta_diff = {sc_diff:.3e} meV); phase_diagnosis is flagged '{phase}'. "
            "Increase max_iter, adjust mixing, or compare metallic vs insulating initial_guess."
        )
    if lat == "bethe" and d_bw > 1.0e-12 and (kbt / d_bw) > 0.025 and abs(u_val) > 0.5 * d_bw:
        dmft_warnings.append(
            f"At k_B T / D = {kbt / d_bw:.3f} (> T_c / D ~ 0.02), single-site Bethe DMFT probes the smooth "
            "finite-temperature metal-insulator crossover rather than first-order coexistence."
        )
    if nb >= 5:
        dmft_warnings.append(
            f"n_bath = {nb} (4^{1 + nb} = {4 ** (1 + nb):,d} Fock states per iteration) increases runtime; "
            "use n_bath in {2, 3, 4} for rapid parameter sweeps."
        )

    sum_v2 = float(np.sum(vb * vb))
    m2_mismatch = abs(sum_v2 - m2_dos)

    return EDDMFTResult(
        converged=converged,
        iterations_used=it_used,
        lattice=lat,
        half_bandwidth_meV=d_bw,
        dos_second_moment_meV2=m2_dos,
        t_meV=t_val,
        t_prime_meV=tp_val,
        U_meV=u_val,
        mu_meV=mu_val,
        temperature_K=temp_k,
        n_bath=nb,
        weight_power=float(weight_power),
        fit_target=str(fit_target),
        enforce_ph_symmetry=ph_sym,
        bath_energies_meV=eb,
        bath_hybridizations_meV=vb,
        matsubara_omegas_meV=wn,
        g_loc_matsubara=g_loc_fin,
        g_imp_matsubara=g_imp_fin,
        self_energy_matsubara_meV=sig_fin,
        delta_target_matsubara_meV=delta_tgt_fin,
        delta_bath_matsubara_meV=delta_bath_fin,
        quasiparticle_weight_z=z_fin,
        occupancy=occ_fin,
        double_occupancy=docc_fin,
        local_moment_s2=s2_fin,
        chi_local_kubo_emu_per_mol=chi_fin,
        phase_diagnosis=phase,
        self_consistency_delta_diff_meV=sc_diff,
        gloc_gimp_matsubara_max_diff=gloc_gimp_diff,
        bath_fit_cost=last_cost,
        bath_fit_multistart_spread=last_spread,
        hybridization_sum_rule_abs_mismatch_meV2=m2_mismatch,
        iteration_history=history,
        impurity_result=imp_final,
        elapsed_s=time.perf_counter() - t0,
        warnings=dmft_warnings,
        ph_raw_re_sigma_max_dev_meV=ph_raw_dev,
    )


def audit_ed_dmft_bath_sensitivity(
    *,
    U_meV: float = 2.0,
    t_meV: float = 1.0,
    temperature_K: float = 1.5,
    lattice: str = "bethe",
    n_bath_values: Sequence[int] = (2, 4),
    weight_powers: Sequence[float] = (0.5, 1.0),
    initial_guesses: Sequence[str] = ("metallic", "insulating"),
    max_iter: int = 300,
    tol_meV: float = 2.0e-5,
    seed: int = 42,
    use_cpp: bool = True,
) -> DMFTBathSensitivityAudit:
    """
    Audits the sensitivity of single-band ED-DMFT observables (quasiparticle weight ``Z``,
    double occupancy ``d``, ``Im Sigma(i*omega_0)``, and phase classification) to the discrete
    bath size ``n_bath``, Matsubara frequency weight ``1 / omega_n^p``, and initial metallic vs
    insulating seed (detecting first-order Mott coexistence hysteresis when present).

    Note: Inside the first-order Mott coexistence region, the C++ and Python bath-fit optimizers
    may converge to different coexisting branches from the same starting point.
    """
    runs: List[Dict[str, Any]] = []
    zs: List[float] = []
    ds: List[float] = []
    im_s0s: List[float] = []
    phases: List[str] = []
    hysteresis: bool | None = False
    d_bw_ref = 2.0 * abs(float(t_meV))
    audit_warnings: List[str] = []

    for nb in n_bath_values:
        for wp in weight_powers:
            branch_z_by_guess: Dict[str, float] = {}
            for ig in initial_guesses:
                res = run_ed_dmft(
                    U_meV=float(U_meV),
                    t_meV=float(t_meV),
                    temperature_K=float(temperature_K),
                    lattice=lattice,
                    n_bath=int(nb),
                    weight_power=float(wp),
                    initial_guess=str(ig),
                    max_iter=int(max_iter),
                    tol_meV=float(tol_meV),
                    allow_large_bath=(int(nb) >= 6),
                    seed=int(seed),
                    use_cpp=bool(use_cpp),
                )
                d_bw_ref = res.half_bandwidth_meV
                im0 = float(np.imag(res.self_energy_matsubara_meV[0]))
                zs.append(res.quasiparticle_weight_z)
                ds.append(res.double_occupancy)
                im_s0s.append(im0)
                phases.append(res.phase_diagnosis)
                branch_z_by_guess[str(ig)] = res.quasiparticle_weight_z
                runs.append(
                    {
                        "n_bath": int(nb),
                        "weight_power": float(wp),
                        "initial_guess": str(ig),
                        "converged": res.converged,
                        "iterations_used": res.iterations_used,
                        "z": res.quasiparticle_weight_z,
                        "double_occupancy": res.double_occupancy,
                        "im_sigma_iw0_meV": im0,
                        "bath_fit_cost": res.bath_fit_cost,
                        "gloc_gimp_max_diff": res.gloc_gimp_matsubara_max_diff,
                        "phase_diagnosis": res.phase_diagnosis,
                    }
                )
            conv_z = [r["z"] for r in runs[-len(initial_guesses):] if r["converged"]]
            if len(conv_z) >= 2:
                z_lo, z_hi = min(conv_z), max(conv_z)
                if (z_hi - z_lo) > 0.05 or ((z_hi / max(1.0e-9, z_lo)) > 3.0 and (z_hi - z_lo) > 0.02):
                    hysteresis = True

    n_unconv = sum(1 for r in runs if not r["converged"])
    if not hysteresis and n_unconv > 0:
        hysteresis = None
        audit_warnings.append(
            f"{n_unconv} of {len(runs)} ED-DMFT bath-sensitivity runs did not converge within "
            f"max_iter={int(max_iter)}; coexistence_hysteresis_detected is indeterminate (None). "
            "Increase max_iter or adjust mixing to resolve coexistence."
        )

    return DMFTBathSensitivityAudit(
        lattice=str(lattice),
        U_meV=float(U_meV),
        half_bandwidth_meV=d_bw_ref,
        temperature_K=float(temperature_K),
        runs=runs,
        z_min=float(min(zs)),
        z_max=float(max(zs)),
        z_spread=float(max(zs) - min(zs)),
        double_occupancy_min=float(min(ds)),
        double_occupancy_max=float(max(ds)),
        double_occupancy_spread=float(max(ds) - min(ds)),
        sigma_iw0_imag_spread_meV=float(max(im_s0s) - min(im_s0s)),
        coexistence_hysteresis_detected=hysteresis,
        consistent_phase_across_runs=(len(set(phases)) == 1),
        warnings=audit_warnings,
    )


# ============================================================================
# Stage 4: Normal-State 2-Site Bilayer Rung Cellular DMFT & Cluster Scaling
# ============================================================================


@dataclass
class BilayerRungCDMFTResult:
    """
    Normal-state 2-site interlayer dimer Cellular DMFT result for a bilayer Hubbard /
    Hubbard-Heisenberg lattice (``N_c = 2`` correlated sites ``{0, 1}`` + ``N_b in {2, 4}``
    mirror bonding/antibonding bath orbitals).
    """

    converged: bool
    iterations_used: int
    lattice: str  # "bethe" or "square_2d"
    n_cluster_sites: int  # 2
    n_bath: int  # 2 or 4 (m_b = n_bath // 2 per mirror channel)
    n_total_orbitals: int  # 2 + n_bath
    in_plane_half_bandwidth_meV: float
    t_meV: float
    t_perp_meV: float
    U_meV: float
    J_perp_meV: float
    mu_meV: float
    temperature_K: float
    bonding_bath_energies_meV: np.ndarray  # (m_b,)
    bonding_bath_hybridizations_meV: np.ndarray  # (m_b,)
    antibonding_bath_energies_meV: np.ndarray  # (m_b,)
    antibonding_bath_hybridizations_meV: np.ndarray  # (m_b,)
    matsubara_omegas_meV: np.ndarray  # (n_iw,)
    g_bonding_matsubara: np.ndarray  # (n_iw,) complex128
    g_antibonding_matsubara: np.ndarray  # (n_iw,) complex128
    g00_matsubara: np.ndarray  # (n_iw,) complex128
    g01_matsubara: np.ndarray  # (n_iw,) complex128
    sigma_bonding_matsubara_meV: np.ndarray  # (n_iw,) complex128
    sigma_antibonding_matsubara_meV: np.ndarray  # (n_iw,) complex128
    sigma00_matsubara_meV: np.ndarray  # (n_iw,) complex128
    sigma01_matsubara_meV: np.ndarray  # (n_iw,) complex128
    z_bonding: float
    z_antibonding: float
    layer_occupancy: float  # per site <n_{l,up} + n_{l,dn}>_T
    bonding_occupancy: float  # <n_{+,up} + n_{+,dn}>_T
    antibonding_occupancy: float  # <n_{-,up} + n_{-,dn}>_T
    double_occupancy: float  # per site <n_{l,up} n_{l,dn}>_T
    rung_spin_corr_s0_dot_s1: float  # <S_0 . S_1>_T
    local_interlayer_pair_weight: float  # <Delta_perp^dag Delta_perp>_T
    chi_interlayer_pair_kubo_per_meV: float  # int_0^beta d_tau <Delta_perp^dag(tau) Delta_perp(0)>_T
    chi_spin_per_site_emu_per_mol: float
    regime_diagnosis: str
    self_consistency_delta_diff_meV: float
    bath_fit_cost_bonding: float
    bath_fit_cost_antibonding: float
    bath_size_sensitivity_audit: Dict[str, Any] | None
    elapsed_s: float

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "converged": self.converged,
            "iterations_used": self.iterations_used,
            "lattice": self.lattice,
            "n_cluster_sites": self.n_cluster_sites,
            "n_bath": self.n_bath,
            "n_total_orbitals": self.n_total_orbitals,
            "t_meV": self.t_meV,
            "t_perp_meV": self.t_perp_meV,
            "U_meV": self.U_meV,
            "J_perp_meV": self.J_perp_meV,
            "mu_meV": self.mu_meV,
            "temperature_K": self.temperature_K,
            "z_bonding": self.z_bonding,
            "z_antibonding": self.z_antibonding,
            "layer_occupancy": self.layer_occupancy,
            "bonding_occupancy": self.bonding_occupancy,
            "antibonding_occupancy": self.antibonding_occupancy,
            "double_occupancy": self.double_occupancy,
            "rung_spin_corr_s0_dot_s1": self.rung_spin_corr_s0_dot_s1,
            "local_interlayer_pair_weight": self.local_interlayer_pair_weight,
            "chi_interlayer_pair_kubo_per_meV": self.chi_interlayer_pair_kubo_per_meV,
            "chi_spin_per_site_emu_per_mol": self.chi_spin_per_site_emu_per_mol,
            "regime_diagnosis": self.regime_diagnosis,
            "self_consistency_delta_diff_meV": self.self_consistency_delta_diff_meV,
            "bath_fit_cost_bonding": self.bath_fit_cost_bonding,
            "bath_fit_cost_antibonding": self.bath_fit_cost_antibonding,
            "bath_size_sensitivity_audit": self.bath_size_sensitivity_audit,
            "scientific_scope_note": (
                "Normal-state 2-site interlayer dimer CDMFT (no broken U(1) Nambu bath); "
                "chi_interlayer_pair_kubo_per_meV measures local rung-singlet pair susceptibility "
                "and must be cross-checked with finite-cluster size scaling."
            ),
            "elapsed_s": round(self.elapsed_s, 4),
        }


def _evaluate_bilayer_rung_cluster_observables(
    decomp: SectorDecomposition,
    solver: SectorResolvedThermalSolver,
    temperature_K: float,
) -> Dict[str, float]:
    """
    Evaluates exact thermal ``<S_0 . S_1>_T``, bonding/antibonding occupancies, equal-time
    interlayer singlet pair weight ``<Delta_perp^dag Delta_perp>_T``, and static Kubo pair
    susceptibility ``chi_{pair,perp}(T) = int_0^beta d_tau <Delta_perp^dag(tau) Delta_perp(0)>_T``
    on the converged ``2 + N_b`` orbital bilayer-rung impurity cluster.
    """
    # Interlayer rung singlet pair annihilation operator:
    # Delta_perp = (1 / sqrt(2)) * (c_{0,up} c_{1,dn} - c_{0,dn} c_{1,up})
    c0u = InterSectorOperator.fermion_annihilation(decomp, 0, "up")
    c1d = InterSectorOperator.fermion_annihilation(decomp, 1, "down")
    c0d = InterSectorOperator.fermion_annihilation(decomp, 0, "down")
    c1u = InterSectorOperator.fermion_annihilation(decomp, 1, "up")
    t1 = c0u.compose(c1d, statistics="bosonic")
    t2 = c0d.compose(c1u, statistics="bosonic")
    inv_rt2 = 1.0 / math.sqrt(2.0)
    delta_perp = _scale_plus_intersector_ops(
        [(+inv_rt2, t1), (-inv_rt2, t2)],
        name="Delta_perp_rung_singlet",
        is_hermitian=False,
        statistics="bosonic",
    )

    th = solver.solve(
        [float(temperature_K)],
        method="exact_sector_lehmann",
        probe_operator_b=delta_perp,
        omegas_meV=np.array([-1.0, 0.0, 1.0]),
        eta_broadening_meV=0.25,
        compute_susceptibility=True,
        include_van_vleck=False,
    )
    assert th.chi_kubo_from_spectrum_ion_meV_inv is not None
    chi_pair = float(th.chi_kubo_from_spectrum_ion_meV_inv[0])

    # Exact thermal trace over sector eigenbases for <S_0 . S_1>_T, <c_0^dag c_1>_T, and <Delta_perp^dag Delta_perp>_T
    beta = 1.0 / (KB_MEV_PER_K * float(temperature_K))
    e_min = float(th.global_ground_energy_meV)
    log_z = float(th.log_partition_function[0])

    # Build intra-sector operators S_0 . S_1 and sum_s (c_{0,s}^dag c_{1,s} + c_{1,s}^dag c_{0,s})
    c0u_dag = c0u.adjoint()
    c1u_dag = c1u.adjoint()
    c0d_dag = c0d.adjoint()
    c1d_dag = c1d.adjoint()
    hop01 = _scale_plus_intersector_ops(
        [
            (1.0, c0u_dag.compose(c1u)),
            (1.0, c1u_dag.compose(c0u)),
            (1.0, c0d_dag.compose(c1d)),
            (1.0, c1d_dag.compose(c0d)),
        ],
        name="hop_01",
        is_hermitian=True,
        statistics="bosonic",
    )
    # Spin flip: 0.5 * (S_0^+ S_1^- + S_0^- S_1^+) = 0.5 * (c_{0,u}^dag c_{0,d} c_{1,d}^dag c_{1,u} + h.c.)
    sp0 = c0u_dag.compose(c0d, statistics="bosonic")
    sm1 = c1d_dag.compose(c1u, statistics="bosonic")
    sp0_sm1 = sp0.compose(sm1, statistics="bosonic")
    s_xy = _scale_plus_intersector_ops(
        [(0.5, sp0_sm1), (0.5, sp0_sm1.adjoint())],
        name="S0_S1_xy",
        is_hermitian=True,
        statistics="bosonic",
    )

    p_qubits = int(decomp.metadata["num_qubits"])
    b0u = np.int64(1 << (p_qubits - 1 - int(decomp.metadata["up_qubits"][0])))
    b0d = np.int64(1 << (p_qubits - 1 - int(decomp.metadata["down_qubits"][0])))
    b1u = np.int64(1 << (p_qubits - 1 - int(decomp.metadata["up_qubits"][1])))
    b1d = np.int64(1 << (p_qubits - 1 - int(decomp.metadata["down_qubits"][1])))

    s0_dot_s1 = 0.0
    hop01_avg = 0.0
    n01_tot = 0.0
    pair_eq = 0.0

    for sec in decomp.sectors:
        q = sec.index
        ew, ev = np.linalg.eigh(sec.build_dense_h_meV())
        p_m = np.exp(-beta * (np.asarray(ew, dtype=np.float64) - e_min) - log_z)
        if float(np.max(p_m)) <= 1.0e-20:
            continue
        st = sec.basis_states
        assert st is not None
        n0u = ((st & b0u) != 0).astype(np.float64)
        n0d = ((st & b0d) != 0).astype(np.float64)
        n1u = ((st & b1u) != 0).astype(np.float64)
        n1d = ((st & b1d) != 0).astype(np.float64)
        sz0_sz1 = 0.25 * (n0u - n0d) * (n1u - n1d)
        n_sum = n0u + n0d + n1u + n1d
        prob_basis = ((ev.real ** 2) + (ev.imag ** 2)) @ p_m  # (dim_q,)
        s0_dot_s1 += float(np.dot(sz0_sz1, prob_basis))
        n01_tot += float(np.dot(n_sum, prob_basis))

        blk_xy = s_xy.block_between(q, q)
        if blk_xy is not None:
            m_xy = blk_xy.build_dense_block()
            diag_xy = np.real(np.einsum("im,ij,jm->m", np.conj(ev), m_xy, ev, optimize=True))
            s0_dot_s1 += float(np.dot(diag_xy, p_m))

        blk_h = hop01.block_between(q, q)
        if blk_h is not None:
            m_h = blk_h.build_dense_block()
            diag_h = np.real(np.einsum("im,ij,jm->m", np.conj(ev), m_h, ev, optimize=True))
            hop01_avg += float(np.dot(diag_h, p_m))

        for blk_p in delta_perp.blocks_from_sector(q):
            mp = blk_p.build_dense_block() @ ev  # (d_dst, d_q)
            col_norm_sq = np.sum((mp.real ** 2) + (mp.imag ** 2), axis=0)
            pair_eq += float(np.dot(col_norm_sq, p_m))

    # <n_+> = 0.5 * (<n_0 + n_1> + sum_s <c_{0,s}^dag c_{1,s} + c_{1,s}^dag c_{0,s}>)
    # <n_-> = 0.5 * (<n_0 + n_1> - sum_s <c_{0,s}^dag c_{1,s} + c_{1,s}^dag c_{0,s}>)
    n_plus = 0.5 * (n01_tot + hop01_avg)
    n_minus = 0.5 * (n01_tot - hop01_avg)
    # Cluster-only rung spin Kubo susceptibility per correlated site: (1/2) * chi_Kubo(M_{0,z} + M_{1,z})
    op_m_rung = InterSectorOperator.fermion_magnetic_moment(decomp, axis="z", orbitals=(0, 1))
    th_spin_rung = solver.solve(
        [float(temperature_K)],
        method="exact_sector_lehmann",
        probe_operator_b=op_m_rung,
        omegas_meV=np.array([-1.0, 0.0, 1.0]),
        eta_broadening_meV=0.25,
        compute_susceptibility=False,
        include_van_vleck=False,
    )
    assert th_spin_rung.chi_kubo_from_spectrum_ion_meV_inv is not None
    chi_site = 0.5 * CHI_ION_MEV_TO_EMU_PER_MOL * float(th_spin_rung.chi_kubo_from_spectrum_ion_meV_inv[0])

    return {
        "s0_dot_s1": float(s0_dot_s1),
        "n_bonding": float(n_plus),
        "n_antibonding": float(n_minus),
        "pair_weight_eq": float(pair_eq),
        "chi_pair_kubo_per_meV": float(chi_pair),
        "chi_total_per_rung_site_emu_per_mol": float(chi_site),
    }


def run_bilayer_rung_cdmft(
    *,
    U_meV: float = 6.0,
    t_meV: float = 1.0,
    t_prime_meV: float = 0.0,
    t_perp_meV: float = 1.0,
    J_perp_meV: float = 0.0,
    mu_meV: float | None = None,
    temperature_K: float = 1.5,
    lattice: str = "bethe",
    n_cluster_sites: int = 2,
    n_bath: int = 4,
    allow_broken_symmetry_superconductivity: bool = False,
    n_matsubara: int = 64,
    n_fit_matsubara: int = 32,
    weight_power: float = 1.0,
    mixing: float = 0.5,
    max_iter: int = 40,
    tol_meV: float = 2.0e-5,
    audit_bath_discretization: bool = False,
    n_multistart: int = 8,
    seed: int = 42,
    use_cpp: bool = True,
) -> BilayerRungCDMFTResult:
    """
    Runs normal-state 2-site Bilayer Rung Cellular DMFT (``N_c = 2`` interlayer dimer ``{0, 1}``
    coupled to ``N_b in {2, 4}`` mirror bonding/antibonding bath orbitals; ``N_orb = 2 + N_b``).

    Scientific guardrails (:class:`SolverRefusalError`):
      - Refuses ``n_cluster_sites != 2`` (e.g. ``n_cluster_sites = 8`` ``2x2x2`` plaquette + bath,
        which exceeds exact thermal multi-sector ED limits and forces uncontrolled bath truncation).
      - Refuses ``allow_broken_symmetry_superconductivity=True`` on small discrete ED baths, where
        Nambu pairing anomalies depend sensitively on bath discretization; instead evaluates the
        gauge-invariant normal-state local interlayer singlet pair susceptibility
        ``chi_interlayer_pair_kubo_per_meV`` alongside mandatory bath-discretization auditing.
    """
    t0 = time.perf_counter()
    if bool(allow_broken_symmetry_superconductivity):
        msg = (
            "Refusing broken-symmetry Nambu superconducting ED-CDMFT on small discrete baths: "
            "superconducting order on N_b <= 4 bath orbitals is dominated by bath-discretization "
            "artifacts. Use normal-state run_bilayer_rung_cdmft pair susceptibility "
            "(chi_interlayer_pair_kubo_per_meV) together with compare_bilayer_cdmft_and_clusters."
        )
        raise SolverRefusalError(
            msg,
            {
                "solver": "bilayer_rung_cdmft",
                "eligible": False,
                "allow_broken_symmetry_superconductivity": True,
                "reason": msg,
                "valid_alternatives": ["run_bilayer_rung_cdmft(allow_broken_symmetry_superconductivity=False)", "compare_bilayer_cdmft_and_clusters"],
            },
        )
    nc = int(n_cluster_sites)
    if nc != 2:
        msg = (
            f"Exact finite-T Bilayer Cellular DMFT requires n_cluster_sites == 2 (one interlayer "
            f"vertical rung), got n_cluster_sites={nc}. Multi-plaquette clusters (e.g. 2x2x2 + bath, "
            "N_orb >= 10, 4^{N_orb} >= 1,048,576 states) exceed full thermal ED limits; use "
            "MultilayerHubbardModel / Fermionic CAMPS via compare_bilayer_cdmft_and_clusters."
        )
        raise SolverRefusalError(
            msg,
            {
                "solver": "bilayer_rung_cdmft",
                "eligible": False,
                "n_cluster_sites": nc,
                "reason": msg,
                "valid_alternatives": ["run_bilayer_rung_cdmft(n_cluster_sites=2)", "MultilayerHubbardModel.exact_sector_ed", "run_multilayer_hubbard_camps"],
            },
        )
    nb = int(n_bath)
    if nb not in (0, 2, 4):
        msg = (
            f"Bilayer Rung CDMFT requires mirror-paired n_bath in {{2, 4}} (or n_bath=0 in the t=0 "
            f"isolated-dimer limit), got n_bath={nb}."
        )
        raise SolverRefusalError(
            msg,
            {
                "solver": "bilayer_rung_cdmft",
                "eligible": False,
                "n_bath": nb,
                "reason": msg,
                "valid_alternatives": ["run_bilayer_rung_cdmft(n_bath=2)", "run_bilayer_rung_cdmft(n_bath=4)"],
            },
        )

    lat = str(lattice).strip().lower()
    if lat not in ("bethe", "square_2d"):
        raise ValueError(f"lattice must be 'bethe' or 'square_2d', got {lattice!r}")
    temp_k = float(temperature_K)
    u_val = float(U_meV)
    t_val = float(t_meV)
    tp_val = float(t_prime_meV)
    tperp_val = float(t_perp_meV)
    jperp_val = float(J_perp_meV)
    mu_val = (0.5 * u_val) if mu_meV is None else float(mu_meV)
    mix_val = float(mixing)
    for _pname, _pval in (
        ("U_meV", u_val),
        ("t_meV", t_val),
        ("t_prime_meV", tp_val),
        ("t_perp_meV", tperp_val),
        ("J_perp_meV", jperp_val),
        ("mu_meV", mu_val),
        ("temperature_K", temp_k),
        ("mixing", mix_val),
        ("weight_power", float(weight_power)),
        ("tol_meV", float(tol_meV)),
    ):
        if not math.isfinite(_pval):
            raise ValueError(f"{_pname} must be finite, got {_pval!r}")
    if temp_k <= 0.0:
        raise ValueError("temperature_K must be > 0.")
    if nb == 0 and (abs(t_val) > 1.0e-15 or abs(tp_val) > 1.0e-15):
        msg = (
            f"Bilayer Rung CDMFT with n_bath=0 is only exact in the isolated-dimer limit "
            f"(t_meV == 0 and t_prime_meV == 0), got t_meV={t_val}, t_prime_meV={tp_val}; "
            "use n_bath in {2, 4} for finite in-plane hopping."
        )
        raise SolverRefusalError(
            msg,
            {
                "solver": "bilayer_rung_cdmft",
                "eligible": False,
                "n_bath": nb,
                "t_meV": t_val,
                "t_prime_meV": tp_val,
                "reason": msg,
                "valid_alternatives": ["run_bilayer_rung_cdmft(n_bath=2)", "run_bilayer_rung_cdmft(n_bath=4)"],
            },
        )

    if lat == "bethe":
        d_bw = 2.0 * abs(t_val)
        eps_sq_grid = None
    else:
        eps_sq_grid = _build_square_2d_dispersion_grid(t_val, tp_val, nk_quarter=64)
        d_bw = float(0.5 * (np.max(eps_sq_grid) - np.min(eps_sq_grid)))

    is_half_filled_ph = abs(mu_val - 0.5 * u_val) <= 1.0e-10 and (lat == "bethe" or abs(tp_val) <= 1.0e-12)
    is_decoupled_ph = is_half_filled_ph and abs(tperp_val) <= 1.0e-12

    kbt = KB_MEV_PER_K * temp_k
    n_iw = max(16, int(n_matsubara))
    wn = (2.0 * np.arange(n_iw, dtype=np.float64) + 1.0) * math.pi * kbt
    iw = 1j * wn

    mb = nb // 2  # bath orbitals per mirror channel (+ / -)

    # Bare mirror-channel cluster energies: h_{rung,+}^{(0)} = -mu - t_perp; h_{rung,-}^{(0)} = -mu + t_perp
    h0_plus = -mu_val - tperp_val
    h0_minus = -mu_val + tperp_val

    def eval_mirror_gloc_and_delta(sig_ch: np.ndarray, sign_perp: float) -> Tuple[np.ndarray, np.ndarray]:
        # Bonding (+): eps_{k,+} = eps_k - t_perp => zeta_+ = iw + mu + t_perp - Sigma_+(iw)
        # Antibonding (-): eps_{k,-} = eps_k + t_perp => zeta_- = iw + mu - t_perp - Sigma_-(iw)
        zeta = iw + mu_val + float(sign_perp) * tperp_val - sig_ch
        if abs(t_val) <= 1.0e-15 and abs(tp_val) <= 1.0e-15:
            gl = 1.0 / zeta
            dl = np.zeros_like(iw)
        elif lat == "bethe":
            gl = _bethe_hilbert_transform(zeta, d_bw)
            dl = (t_val * t_val) * gl
        else:
            gl = _square_2d_gloc_exact(zeta, t_val, tp_val)
            dl = zeta - (1.0 / gl)
        return gl, dl

    def build_cluster_params(
        eb_p: np.ndarray,
        vb_p: np.ndarray,
        eb_m: np.ndarray,
        vb_m: np.ndarray,
    ) -> Tuple[int, np.ndarray, np.ndarray, List[Tuple[int, int, float]], List[Tuple[int, int, float]]]:
        n_orb = 2 + 2 * mb
        onsite = np.zeros(n_orb, dtype=np.float64)
        onsite[0] = -mu_val
        onsite[1] = -mu_val
        u_arr = np.zeros(n_orb, dtype=np.float64)
        u_arr[0] = u_val
        u_arr[1] = u_val
        hops: List[Tuple[int, int, float]] = []
        if abs(tperp_val) > 1.0e-15:
            hops.append((0, 1, -tperp_val))
        inv_rt2 = 1.0 / math.sqrt(2.0)
        for r in range(mb):
            idx_b = 2 + r
            onsite[idx_b] = float(eb_p[r])
            vp = float(vb_p[r]) * inv_rt2
            if abs(vp) > 1.0e-15:
                hops.append((0, idx_b, vp))
                hops.append((1, idx_b, vp))
        for r in range(mb):
            idx_a = 2 + mb + r
            onsite[idx_a] = float(eb_m[r])
            vm = float(vb_m[r]) * inv_rt2
            if abs(vm) > 1.0e-15:
                hops.append((0, idx_a, +vm))
                hops.append((1, idx_a, -vm))
        heis = [(0, 1, jperp_val)] if abs(jperp_val) > 1.0e-15 else []
        return n_orb, onsite, u_arr, hops, heis

    def build_cluster_decomp(
        eb_p: np.ndarray,
        vb_p: np.ndarray,
        eb_m: np.ndarray,
        vb_m: np.ndarray,
    ) -> SectorDecomposition:
        n_orb, onsite, u_arr, hops, heis = build_cluster_params(eb_p, vb_p, eb_m, vb_m)
        c0_c, h_tab_c, uq_c, dq_c = _compile_spinful_fermion_pauli_hamiltonian(
            n_orb,
            onsite_up_meV=onsite,
            onsite_dn_meV=onsite,
            hop_bonds_up=hops,
            hubbard_u_meV=u_arr,
            heisenberg_bonds=heis,
        )
        return SectorDecomposition.from_pauli_fermion_hamiltonian(
            h_tab_c,
            const_shift_meV=c0_c,
            up_qubits=uq_c,
            down_qubits=dq_c,
            mu_meV=0.0,
            num_sites=n_orb,
            energy_unit="meV",
            family="bilayer_rung_cdmft",
        )

    cpp_mod = _try_load_dmft_cpp() if bool(use_cpp) else None

    def solve_rung_greens(
        eb_p: np.ndarray,
        vb_p: np.ndarray,
        eb_m: np.ndarray,
        vb_m: np.ndarray,
        *,
        with_rung_obs: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float] | None]:
        if cpp_mod is not None:
            n_orb, onsite, u_arr, hops, heis = build_cluster_params(eb_p, vb_p, eb_m, vb_m)
            d_c = cpp_mod.solve_fermion_sector_greens_cpp(
                n_orb=n_orb,
                onsite_up_meV=onsite.tolist(),
                onsite_dn_meV=onsite.tolist(),
                hubbard_u_meV=u_arr.tolist(),
                hop_up=hops,
                hop_dn=hops,
                heis_bonds=heis,
                temperatures_K=np.array([temp_k], dtype=np.float64),
                orbitals_sel=[0, 1],
                spin_is_up=True,
                method="exact_sector_lehmann",
                n_matsubara=n_iw,
                omegas_meV=np.array([0.0], dtype=np.float64),
                eta_broadening_meV=0.1,
                tau_rel_grid=np.array([0.0, 1.0], dtype=np.float64),
                compute_orb0_kubo_chi=False,
                compute_bilayer_rung_obs=bool(with_rung_obs),
                exact_max_total_dim=65536,
            )
            obs_d: Dict[str, float] | None = None
            if with_rung_obs:
                obs_d = {
                    "s0_dot_s1": float(d_c["rung_s0_dot_s1"][0]),
                    "n_bonding": float(d_c["rung_n_bonding"][0]),
                    "n_antibonding": float(d_c["rung_n_antibonding"][0]),
                    "pair_weight_eq": float(d_c["rung_pair_weight_eq"][0]),
                    "chi_pair_kubo_per_meV": float(d_c["rung_chi_pair_kubo_per_meV"][0]),
                    "chi_total_per_rung_site_emu_per_mol": float(d_c["rung_chi_spin_per_site_emu_per_mol"][0])
                    if "rung_chi_spin_per_site_emu_per_mol" in d_c
                    else 0.5 * float(d_c["chi_tot_zz_emu_per_mol"][0]),
                }
            return (
                np.asarray(d_c["greens_matsubara"], dtype=np.complex128)[0],
                np.asarray(d_c["occupancies"], dtype=np.float64)[0],
                np.asarray(d_c["double_occupancies"], dtype=np.float64)[0],
                obs_d,
            )
        dec_c = build_cluster_decomp(eb_p, vb_p, eb_m, vb_m)
        sol_c = SectorResolvedThermalSolver(dec_c)
        fg_c = sol_c.solve_fermionic_greens(
            [temp_k],
            orbitals=(0, 1),
            spin="up",
            method="exact_sector_lehmann",
            n_matsubara=n_iw,
            omegas_meV=np.array([0.0]),
            eta_broadening_meV=0.1,
            tau_rel_grid=np.array([0.0, 1.0]),
            compute_thermodynamics=False,
        )
        obs_py = _evaluate_bilayer_rung_cluster_observables(dec_c, sol_c, temp_k) if with_rung_obs else None
        return fg_c.greens_matsubara[0], fg_c.occupancies[0], fg_c.double_occupancies[0], obs_py

    def fit_channel_bath(
        dt_vec: np.ndarray,
        *,
        ph_flag: bool,
        eps_rel: float,
        prev_pair: Tuple[np.ndarray, np.ndarray] | None,
        seed_val: int,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        if cpp_mod is not None:
            bf = cpp_mod.fit_star_bath_multistart_cpp(
                omegas_n_meV=wn,
                delta_target=dt_vec,
                n_bath=mb,
                half_bandwidth_meV=max(0.2, d_bw),
                enforce_ph_symmetry=bool(ph_flag),
                weight_power=float(weight_power),
                fit_target="hybridization",
                eps_imp_rel_meV=float(eps_rel),
                prev_eps=(None if prev_pair is None else prev_pair[0]),
                prev_v=(None if prev_pair is None else prev_pair[1]),
                n_fit_matsubara=int(n_fit_matsubara),
                n_multistart=max(4, int(n_multistart)),
                max_lm_iter=90,
                seed=int(seed_val) & 0xFFFFFFFFFFFFFFFF,
            )
            return (
                np.asarray(bf["eps_bath"], dtype=np.float64),
                np.asarray(bf["v_bath"], dtype=np.float64),
                float(bf["best_cost"]),
            )
        e_o, v_o, c_o, _ = _fit_star_bath_multistart(
            wn,
            dt_vec,
            n_bath=mb,
            half_bandwidth_meV=max(0.2, d_bw),
            enforce_ph_symmetry=ph_flag,
            weight_power=float(weight_power),
            eps_imp_rel_meV=eps_rel,
            prev_bath=prev_pair,
            n_fit_matsubara=int(n_fit_matsubara),
            n_multistart=max(4, int(n_multistart)),
            seed=int(seed_val),
        )
        return e_o, v_o, c_o

    # Atomic limit shortcut when t == 0 and tp == 0 (or mb == 0)
    if mb == 0 or (abs(t_val) <= 1.0e-15 and abs(tp_val) <= 1.0e-15):
        eb_p = np.zeros(mb, dtype=np.float64)
        vb_p = np.zeros(mb, dtype=np.float64)
        eb_m = np.zeros(mb, dtype=np.float64)
        vb_m = np.zeros(mb, dtype=np.float64)
        converged = True
        it_used = 1
        sc_diff = 0.0
        cost_p = 0.0
        cost_m = 0.0
    else:
        sig0_p = np.full(n_iw, 0.5 * u_val if is_half_filled_ph else 0.0, dtype=np.complex128)
        sig0_m = sig0_p.copy()
        _, dt_p0 = eval_mirror_gloc_and_delta(sig0_p, +1.0)
        _, dt_m0 = eval_mirror_gloc_and_delta(sig0_m, -1.0)
        eb_p, vb_p, cost_p = fit_channel_bath(
            dt_p0, ph_flag=is_decoupled_ph, eps_rel=h0_plus, prev_pair=None, seed_val=int(seed)
        )
        if is_half_filled_ph:
            # Exact cross-channel PH symmetry c_{+,s} <-> c_{-,s}^dag: eps_{-,r} = -eps_{+,r}, V_{-,r} = V_{+,r}
            eb_m = (-eb_p)[::-1].copy()
            vb_m = vb_p[::-1].copy()
            cost_m = cost_p
        else:
            eb_m, vb_m, cost_m = fit_channel_bath(
                dt_m0, ph_flag=False, eps_rel=h0_minus, prev_pair=None, seed_val=int(seed) + 19
            )

        mix = float(np.clip(mixing, 0.05, 1.0))
        db_p_cur = _star_hybridization_eval(wn, eb_p, vb_p)
        db_m_cur = _star_hybridization_eval(wn, eb_m, vb_m)
        converged = False
        it_used = 0
        sc_diff = float("inf")
        n_cmp = min(n_iw, max(8, int(n_fit_matsubara)))

        for it in range(1, max(1, int(max_iter)) + 1):
            stm_check_stopped()
            it_used = it
            g_mat, _, _, _ = solve_rung_greens(eb_p, vb_p, eb_m, vb_m, with_rung_obs=False)
            g00 = 0.5 * (g_mat[:, 0, 0] + g_mat[:, 1, 1])
            g01 = 0.5 * (g_mat[:, 0, 1] + g_mat[:, 1, 0])
            gp = g00 + g01
            gm = g00 - g01

            g0p_inv = iw - h0_plus - db_p_cur
            g0m_inv = iw - h0_minus - db_m_cur
            sig_p = g0p_inv - (1.0 / gp)
            sig_m = g0m_inv - (1.0 / gm)
            if is_half_filled_ph:
                # Enforce exact cross-channel PH relation Sigma_-(iw) == U - Sigma_+(iw)^*
                sig_p_sym = 0.5 * (sig_p + (u_val - np.conj(sig_m)))
                sig_m_sym = u_val - np.conj(sig_p_sym)
                sig_p, sig_m = sig_p_sym, sig_m_sym

            _, dt_p_new = eval_mirror_gloc_and_delta(sig_p, +1.0)
            _, dt_m_new = eval_mirror_gloc_and_delta(sig_m, -1.0)

            dp_mix = ((1.0 - mix) * db_p_cur + mix * dt_p_new) if it > 1 else dt_p_new
            dm_mix = ((1.0 - mix) * db_m_cur + mix * dt_m_new) if it > 1 else dt_m_new

            eb_p_nx, vb_p_nx, cost_p = fit_channel_bath(
                dp_mix,
                ph_flag=is_decoupled_ph,
                eps_rel=h0_plus,
                prev_pair=(eb_p, vb_p),
                seed_val=int(seed) + 41 * it,
            )
            if is_half_filled_ph:
                eb_m_nx = (-eb_p_nx)[::-1].copy()
                vb_m_nx = vb_p_nx[::-1].copy()
                cost_m = cost_p
            else:
                eb_m_nx, vb_m_nx, cost_m = fit_channel_bath(
                    dm_mix,
                    ph_flag=False,
                    eps_rel=h0_minus,
                    prev_pair=(eb_m, vb_m),
                    seed_val=int(seed) + 41 * it + 7,
                )

            db_p_nx = _star_hybridization_eval(wn, eb_p_nx, vb_p_nx)
            db_m_nx = _star_hybridization_eval(wn, eb_m_nx, vb_m_nx)
            step_diff = max(
                float(np.max(np.abs(db_p_nx[:n_cmp] - db_p_cur[:n_cmp]))),
                float(np.max(np.abs(db_m_nx[:n_cmp] - db_m_cur[:n_cmp]))),
            )
            eb_p, vb_p, db_p_cur = eb_p_nx, vb_p_nx, db_p_nx
            eb_m, vb_m, db_m_cur = eb_m_nx, vb_m_nx, db_m_nx
            sc_diff = max(
                float(np.max(np.abs(dt_p_new[:n_cmp] - db_p_cur[:n_cmp]))),
                float(np.max(np.abs(dt_m_new[:n_cmp] - db_m_cur[:n_cmp]))),
            )
            if step_diff <= float(tol_meV) and (it >= 2 or (abs(u_val) <= 1.0e-13 and abs(jperp_val) <= 1.0e-13)):
                converged = True
                break

    # Final observable evaluation on converged cluster + bath
    g_mat_fin, occ_fin_2, docc_fin_2, obs_opt = solve_rung_greens(eb_p, vb_p, eb_m, vb_m, with_rung_obs=True)
    assert obs_opt is not None
    obs = obs_opt
    g00_f = 0.5 * (g_mat_fin[:, 0, 0] + g_mat_fin[:, 1, 1])
    g01_f = 0.5 * (g_mat_fin[:, 0, 1] + g_mat_fin[:, 1, 0])
    gp_f = g00_f + g01_f
    gm_f = g00_f - g01_f

    db_p_f = _star_hybridization_eval(wn, eb_p, vb_p) if mb > 0 else np.zeros_like(iw)
    db_m_f = _star_hybridization_eval(wn, eb_m, vb_m) if mb > 0 else np.zeros_like(iw)
    sig_p_f = (iw - h0_plus - db_p_f) - (1.0 / gp_f)
    sig_m_f = (iw - h0_minus - db_m_f) - (1.0 / gm_f)
    if is_half_filled_ph:
        sig_p_f = 0.5 * (sig_p_f + (u_val - np.conj(sig_m_f)))
        sig_m_f = u_val - np.conj(sig_p_f)
    sig00_f = 0.5 * (sig_p_f + sig_m_f)
    sig01_f = 0.5 * (sig_p_f - sig_m_f)

    if mb > 0 and (abs(t_val) > 1.0e-15 or abs(tp_val) > 1.0e-15):
        _, dt_p_fin = eval_mirror_gloc_and_delta(sig_p_f, +1.0)
        _, dt_m_fin = eval_mirror_gloc_and_delta(sig_m_f, -1.0)
        cost_p = _compute_star_bath_fit_cost(
            wn,
            db_p_f,
            dt_p_fin,
            n_fit_matsubara=int(n_fit_matsubara),
            weight_power=float(weight_power),
            fit_target="hybridization",
            eps_imp_rel_meV=h0_plus,
        )
        cost_m = _compute_star_bath_fit_cost(
            wn,
            db_m_f,
            dt_m_fin,
            n_fit_matsubara=int(n_fit_matsubara),
            weight_power=float(weight_power),
            fit_target="hybridization",
            eps_imp_rel_meV=h0_minus,
        )

    zp = float(1.0 / max(1.0e-12, 1.0 - float(np.imag(sig_p_f[0])) / float(wn[0])))
    zm = float(1.0 / max(1.0e-12, 1.0 - float(np.imag(sig_m_f[0])) / float(wn[0])))
    layer_occ = float(np.mean(2.0 * occ_fin_2))
    docc = float(np.mean(docc_fin_2))

    s0s1 = obs["s0_dot_s1"]

    # Classify gapped band insulator via low-Matsubara frequency scaling of -Im G(i*w_n):
    # in a gapped band insulator -Im G(i*w_n) ~ c * w_n increases with w_n (-Im G(i*w_1) > -Im G(i*w_0)),
    # whereas in a metal -Im G(i*w_n) decreases or stays flat as w_n increases.
    im_g0 = -float(np.imag(g00_f[0]))
    im_g1 = -float(np.imag(g00_f[1]))
    dos_scale = max(1.0e-6, d_bw + abs(tperp_val))
    gapped_at_ef = (im_g0 > 0.0 and im_g1 > 1.15 * im_g0) or (im_g0 < 1.0e-6 / dos_scale)
    is_band_insulator = (
        abs(layer_occ - 1.0) < 0.015
        and gapped_at_ef
        and docc > 0.12
        and s0s1 > -0.45
        and min(zp, zm) > 0.5
    )
    if is_band_insulator:
        regime = "bonding_antibonding_band_insulator"
    elif abs(u_val) <= 1.0e-12 and abs(jperp_val) <= 1.0e-12:
        regime = "noninteracting_bilayer_metal"
    elif s0s1 < -0.45 and abs(layer_occ - 1.0) < 0.05:
        regime = "interlayer_rung_singlet_dimer_insulator"
    elif min(zp, zm) < 0.12 and abs(layer_occ - 1.0) < 0.05:
        regime = "correlated_bilayer_mott_regime"
    elif s0s1 < -0.25 and abs(layer_occ - 1.0) >= 0.05:
        regime = "doped_rung_singlet_correlated_metal"
    else:
        regime = "correlated_bilayer_fermi_liquid"

    bath_audit: Dict[str, Any] | None = None
    if audit_bath_discretization and nb in (2, 4) and (abs(t_val) > 1.0e-15 or abs(tp_val) > 1.0e-15):
        other_nb = 2 if nb == 4 else 4
        other = run_bilayer_rung_cdmft(
            U_meV=u_val,
            t_meV=t_val,
            t_prime_meV=tp_val,
            t_perp_meV=tperp_val,
            J_perp_meV=jperp_val,
            mu_meV=mu_val,
            temperature_K=temp_k,
            lattice=lat,
            n_cluster_sites=2,
            n_bath=other_nb,
            n_matsubara=n_iw,
            n_fit_matsubara=int(n_fit_matsubara),
            weight_power=float(weight_power),
            mixing=float(mixing),
            max_iter=int(max_iter),
            tol_meV=float(tol_meV),
            audit_bath_discretization=False,
            n_multistart=int(n_multistart),
            seed=int(seed) + 503,
            use_cpp=bool(use_cpp),
        )
        bath_audit = {
            "compared_n_bath": [nb, other_nb],
            "z_bonding_diff": abs(zp - other.z_bonding),
            "z_antibonding_diff": abs(zm - other.z_antibonding),
            "double_occupancy_diff": abs(docc - other.double_occupancy),
            "rung_spin_corr_diff": abs(s0s1 - other.rung_spin_corr_s0_dot_s1),
            "chi_interlayer_pair_kubo_diff": abs(
                obs["chi_pair_kubo_per_meV"] - other.chi_interlayer_pair_kubo_per_meV
            ),
        }

    return BilayerRungCDMFTResult(
        converged=converged,
        iterations_used=it_used,
        lattice=lat,
        n_cluster_sites=2,
        n_bath=nb,
        n_total_orbitals=2 + 2 * mb,
        in_plane_half_bandwidth_meV=d_bw,
        t_meV=t_val,
        t_perp_meV=tperp_val,
        U_meV=u_val,
        J_perp_meV=jperp_val,
        mu_meV=mu_val,
        temperature_K=temp_k,
        bonding_bath_energies_meV=eb_p,
        bonding_bath_hybridizations_meV=vb_p,
        antibonding_bath_energies_meV=eb_m,
        antibonding_bath_hybridizations_meV=vb_m,
        matsubara_omegas_meV=wn,
        g_bonding_matsubara=gp_f,
        g_antibonding_matsubara=gm_f,
        g00_matsubara=g00_f,
        g01_matsubara=g01_f,
        sigma_bonding_matsubara_meV=sig_p_f,
        sigma_antibonding_matsubara_meV=sig_m_f,
        sigma00_matsubara_meV=sig00_f,
        sigma01_matsubara_meV=sig01_f,
        z_bonding=zp,
        z_antibonding=zm,
        layer_occupancy=layer_occ,
        bonding_occupancy=obs["n_bonding"],
        antibonding_occupancy=obs["n_antibonding"],
        double_occupancy=docc,
        rung_spin_corr_s0_dot_s1=s0s1,
        local_interlayer_pair_weight=obs["pair_weight_eq"],
        chi_interlayer_pair_kubo_per_meV=obs["chi_pair_kubo_per_meV"],
        chi_spin_per_site_emu_per_mol=obs["chi_total_per_rung_site_emu_per_mol"],
        regime_diagnosis=regime,
        self_consistency_delta_diff_meV=sc_diff,
        bath_fit_cost_bonding=cost_p,
        bath_fit_cost_antibonding=cost_m,
        bath_size_sensitivity_audit=bath_audit,
        elapsed_s=time.perf_counter() - t0,
    )


def compare_bilayer_cdmft_and_clusters(
    *,
    U_meV: float = 6.0,
    t_meV: float = 1.0,
    t_perp_meV: float = 1.0,
    J_perp_values_meV: Sequence[float] = (0.0, 0.8),
    temperature_K: float = 2.0,
    n_bath: int = 2,
    cluster_geometries: Sequence[Tuple[int, int]] = ((2, 2),),
    hole_doping: float = 0.25,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Cross-validates normal-state 2-site Bilayer Rung CDMFT (:func:`run_bilayer_rung_cdmft`)
    against exact ``T = 0`` finite-cluster size scaling (:class:`MultilayerHubbardModel`, e.g.
    ``2x2x2`` and ``3x2x2`` doped bilayers) across ``J_perp`` / ``t_perp`` values, separating
    local rung-singlet formation (``<S_0 . S_1>``) from non-local site-disjoint ``s_+-``
    interlayer pair correlations ``P_perp^{conn}(r != r')``.
    """
    target_filling = 1.0 - float(hole_doping)
    records: List[Dict[str, Any]] = []
    for jp in J_perp_values_meV:
        if abs(target_filling - 1.0) <= 1.0e-6:
            mu_solve = 0.5 * float(U_meV)
            cdmft_res = run_bilayer_rung_cdmft(
                U_meV=float(U_meV),
                t_meV=float(t_meV),
                t_perp_meV=float(t_perp_meV),
                J_perp_meV=float(jp),
                mu_meV=mu_solve,
                temperature_K=float(temperature_K),
                lattice="square_2d",
                n_bath=int(n_bath),
                max_iter=30,
                seed=int(seed),
            )
        else:
            mu_lo = 0.5 * float(U_meV) - (2.0 * abs(float(U_meV)) + 6.0 * abs(float(t_meV)) + 2.0 * abs(float(t_perp_meV)) + 2.0)
            mu_hi = 0.5 * float(U_meV) + (2.0 * abs(float(U_meV)) + 6.0 * abs(float(t_meV)) + 2.0 * abs(float(t_perp_meV)) + 2.0)
            if target_filling < 1.0:
                mu_hi = 0.5 * float(U_meV)
            else:
                mu_lo = 0.5 * float(U_meV)
            cdmft_res = None
            for _bi in range(14):
                mu_mid = 0.5 * (mu_lo + mu_hi)
                cdmft_res = run_bilayer_rung_cdmft(
                    U_meV=float(U_meV),
                    t_meV=float(t_meV),
                    t_perp_meV=float(t_perp_meV),
                    J_perp_meV=float(jp),
                    mu_meV=mu_mid,
                    temperature_K=float(temperature_K),
                    lattice="square_2d",
                    n_bath=int(n_bath),
                    max_iter=25,
                    seed=int(seed),
                )
                if abs(cdmft_res.layer_occupancy - target_filling) <= 0.008:
                    break
                if cdmft_res.layer_occupancy < target_filling:
                    mu_lo = mu_mid
                else:
                    mu_hi = mu_mid
            assert cdmft_res is not None
        cluster_entries: List[Dict[str, Any]] = []
        for lx, ly in cluster_geometries:
            n_sites = int(lx) * int(ly) * 2
            n_elec = max(2, 2 * int(round(0.5 * float(n_sites) * (1.0 - float(hole_doping)))))
            mm = MultilayerHubbardModel(
                lx=int(lx),
                ly=int(ly),
                n_layers=2,
                bc_x="open",
                bc_y="open",
                t=float(t_meV),
                t_perp=float(t_perp_meV),
                U=float(U_meV),
                J_perp=float(jp),
                n_elec=n_elec,
            )
            ed_c = mm.exact_sector_ed(compute_gap=False)
            cluster_entries.append(
                {
                    "geometry": f"{int(lx)}x{int(ly)}x2",
                    "n_sites": n_sites,
                    "n_elec": n_elec,
                    "filling": mm.filling,
                    "energy_per_site_meV": float(ed_c["energy_per_site"]),
                    "interlayer_rung_spin_corr": float(ed_c["mean_interlayer_rung_spin_corr"]),
                    "pair_interlayer_nonlocal_nn_conn": float(ed_c["pair_interlayer_nonlocal_nn_mean"]),
                    "pair_interband_BA_conn": ed_c["pair_interband_BA_conn"],
                    "dominant_pairing_regime": ed_c["dominant_pairing_regime"],
                }
            )
        records.append(
            {
                "J_perp_meV": float(jp),
                "cdmft": cdmft_res.to_summary_dict(),
                "finite_clusters": cluster_entries,
            }
        )

    return {
        "U_meV": float(U_meV),
        "t_meV": float(t_meV),
        "t_perp_meV": float(t_perp_meV),
        "temperature_K": float(temperature_K),
        "cdmft_n_bath": int(n_bath),
        "records": records,
    }


def scan_ed_dmft_stm(
    param_name: str,
    values: Sequence[float] | np.ndarray,
    *,
    U_meV: float = 3.0,
    t_meV: float = 1.0,
    t_prime_meV: float = 0.0,
    mu_meV: float | None = None,
    temperature_K: float = 1.5,
    lattice: str = "bethe",
    n_bath: int = 4,
    n_matsubara: int = 64,
    n_fit_matsubara: int = 32,
    weight_power: float = 1.0,
    fit_target: str = "hybridization",
    initial_guess: str = "metallic",
    mixing: float = 0.55,
    max_iter: int = 40,
    tol_meV: float = 1.0e-5,
    n_multistart: int = 8,
    coop_rounds: int = 1,
    allow_large_bath: bool = False,
    seed: int = 42,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Cooperative multi-point ED-DMFT scan across ``param_name in {'U_meV', 'temperature_K', 'mu_meV'}``
    warm-starting adjacent star-bath solutions ``(eps_bath, V_bath)`` via lock-free ``kamestm``
    (:class:`CampsFieldStmNode`) when ``equipoise_cpp`` is available (with sequential warm-started
    pure-Python fallback when ``use_cpp=False``).
    """
    t0 = time.perf_counter()
    p_key = str(param_name).strip()
    if p_key not in ("U_meV", "U", "temperature_K", "T", "mu_meV", "mu"):
        raise ValueError(
            f"scan_ed_dmft_stm param_name must be 'U_meV', 'temperature_K', or 'mu_meV', got {param_name!r}"
        )
    vals = [float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1)]
    nb = int(n_bath)
    cpp_mod = _try_load_dmft_cpp() if bool(use_cpp) else None
    nb_cap = (7 if cpp_mod is not None else 6) if bool(allow_large_bath) else 5
    if nb < 1 or nb > nb_cap:
        raise SolverRefusalError(
            f"scan_ed_dmft_stm requires 1 <= n_bath <= {nb_cap} (got {nb}); pass allow_large_bath=True for n_bath=6.",
            {"solver": "scan_ed_dmft_stm", "eligible": False, "n_bath": nb},
        )
    lat = str(lattice).strip().lower()
    if lat not in ("bethe", "square_2d"):
        raise ValueError(f"lattice must be 'bethe' or 'square_2d', got {lattice!r}")

    auto_half = mu_meV is None
    base_mu = (0.5 * float(U_meV)) if mu_meV is None else float(mu_meV)

    if cpp_mod is not None:
        with scoped_solver_run(action="scan_ed_dmft_stm", family=f"dmft_{lat}", solver="ed_dmft_stm_cpp20"):
            rc = cpp_mod.scan_ed_dmft_stm_cpp(
                param_name=p_key,
                values=vals,
                base_U_meV=float(U_meV),
                base_t_meV=float(t_meV),
                base_t_prime_meV=float(t_prime_meV),
                auto_half_filled_mu=bool(auto_half),
                base_mu_meV=base_mu,
                base_temperature_K=float(temperature_K),
                lattice=lat,
                n_bath=nb,
                n_matsubara=int(n_matsubara),
                n_fit_matsubara=int(n_fit_matsubara),
                weight_power=float(weight_power),
                fit_target=str(fit_target).strip().lower(),
                initial_guess=str(initial_guess).strip().lower(),
                mixing=float(mixing),
                max_iter=int(max_iter),
                tol_meV=float(tol_meV),
                n_multistart=int(n_multistart),
                coop_rounds=max(0, int(coop_rounds)),
                seed=int(seed) & 0xFFFFFFFFFFFFFFFF,
            )
        pts_out = []
        d_bw_scan = (
            2.0 * abs(float(t_meV))
            if lat == "bethe"
            else float(
                0.5
                * (
                    np.max(_build_square_2d_dispersion_grid(float(t_meV), float(t_prime_meV), nk_quarter=32))
                    - np.min(_build_square_2d_dispersion_grid(float(t_meV), float(t_prime_meV), nk_quarter=32))
                )
            )
        )
        for p in rc["points"]:
            val_p = float(p["param_value"])
            z_p = float(p["quasiparticle_weight_z"])
            u_p = val_p if p_key in ("U_meV", "U") else float(U_meV)
            t_p = val_p if p_key in ("temperature_K", "T") else float(temperature_K)
            mu_p = val_p if p_key in ("mu_meV", "mu") else ((0.5 * u_p) if auto_half else base_mu)
            eb_p = np.asarray(p["bath_energies_meV"], dtype=np.float64)
            vb_p = np.asarray(p["bath_hybridizations_meV"], dtype=np.float64)
            imp_p = solve_finite_t_anderson_impurity(
                [t_p],
                U_f_meV=u_p,
                eps_f_meV=0.0,
                mu_meV=mu_p,
                bath_geometry="star",
                bath_energies_meV=eb_p,
                bath_hybridizations_meV=vb_p,
                method=("exact_sector_lehmann" if eb_p.size <= 6 else "sector_ftlm"),
                n_matsubara=4,
                compute_susceptibility=False,
                exact_max_total_dim=65536,
                use_cpp=True,
            )
            wn_p = imp_p.matsubara_omegas_meV[0]
            delta_p = _star_hybridization_eval(wn_p, eb_p, vb_p)
            sig_p = (1j * wn_p + mu_p - delta_p) - (1.0 / imp_p.greens_f_matsubara[0])
            branch_p = (
                "insulating"
                if _is_mott_insulating_self_energy(
                    sig_p,
                    u_meV=u_p,
                    occ=float(p["occupancy"]),
                    d_bw=d_bw_scan,
                    g_loc_iw=imp_p.greens_f_matsubara[0],
                    w0_meV=float(wn_p[0]),
                )
                else "metallic"
            )
            pts_out.append(
                {
                    "param_value": val_p,
                    "converged": bool(p["converged"]),
                    "warm_started": bool(p["warm_started"]),
                    "iterations_used": int(p["iterations_used"]),
                    "quasiparticle_weight_z": z_p,
                    "branch": branch_p,
                    "occupancy": float(p["occupancy"]),
                    "double_occupancy": float(p["double_occupancy"]),
                    "local_moment_s2": float(p["local_moment_s2"]),
                    "chi_local_kubo_emu_per_mol": float(p["chi_local_kubo_emu_per_mol"]),
                    "self_consistency_delta_diff_meV": float(p["self_consistency_delta_diff_meV"]),
                    "gloc_gimp_matsubara_max_diff": float(p["gloc_gimp_matsubara_max_diff"]),
                    "bath_fit_cost": float(p["bath_fit_cost"]),
                    "bath_energies_meV": eb_p.tolist(),
                    "bath_hybridizations_meV": vb_p.tolist(),
                }
            )
        return {
            "backend_used": "cpp20_kamestm",
            "param_name": p_key,
            "values": vals,
            "n_points": len(pts_out),
            "stm_commits": int(rc["stm_commits"]),
            "coop_improvements": int(rc["coop_improvements"]),
            "points": pts_out,
            "elapsed_s": time.perf_counter() - t0,
        }

    # Sequential warm-started pure-Python fallback
    pts_py: List[Dict[str, Any]] = []
    prev_bath: Tuple[np.ndarray, np.ndarray] | None = None
    for idx, val in enumerate(vals):
        u_i = val if p_key in ("U_meV", "U") else float(U_meV)
        t_k = val if p_key in ("temperature_K", "T") else float(temperature_K)
        mu_i = val if p_key in ("mu_meV", "mu") else ((0.5 * u_i) if auto_half else base_mu)
        r_i = run_ed_dmft(
            U_meV=u_i,
            t_meV=float(t_meV),
            t_prime_meV=float(t_prime_meV),
            mu_meV=mu_i,
            temperature_K=t_k,
            lattice=lat,
            n_bath=nb,
            n_matsubara=int(n_matsubara),
            n_fit_matsubara=int(n_fit_matsubara),
            weight_power=float(weight_power),
            fit_target=fit_target,
            initial_guess=initial_guess,
            initial_bath=prev_bath,
            mixing=float(mixing),
            max_iter=int(max_iter),
            tol_meV=float(tol_meV),
            n_multistart=int(n_multistart),
            allow_large_bath=bool(allow_large_bath),
            seed=int(seed) + 97 * idx,
            use_cpp=False,
        )
        if r_i.converged:
            prev_bath = (r_i.bath_energies_meV.copy(), r_i.bath_hybridizations_meV.copy())
        pts_py.append(
            {
                "param_value": val,
                "converged": r_i.converged,
                "warm_started": (idx > 0 and prev_bath is not None),
                "iterations_used": r_i.iterations_used,
                "quasiparticle_weight_z": r_i.quasiparticle_weight_z,
                "branch": (
                    "insulating"
                    if _is_mott_insulating_self_energy(
                        r_i.self_energy_matsubara_meV,
                        u_meV=u_i,
                        occ=r_i.occupancy,
                        d_bw=r_i.half_bandwidth_meV,
                        g_loc_iw=r_i.g_loc_matsubara,
                        w0_meV=float(r_i.matsubara_omegas_meV[0]),
                    )
                    else "metallic"
                ),
                "occupancy": r_i.occupancy,
                "double_occupancy": r_i.double_occupancy,
                "local_moment_s2": r_i.local_moment_s2,
                "chi_local_kubo_emu_per_mol": r_i.chi_local_kubo_emu_per_mol,
                "self_consistency_delta_diff_meV": r_i.self_consistency_delta_diff_meV,
                "gloc_gimp_matsubara_max_diff": r_i.gloc_gimp_matsubara_max_diff,
                "bath_fit_cost": r_i.bath_fit_cost,
                "bath_energies_meV": r_i.bath_energies_meV.tolist(),
                "bath_hybridizations_meV": r_i.bath_hybridizations_meV.tolist(),
            }
        )
    return {
        "backend_used": "python_sequential",
        "param_name": p_key,
        "values": vals,
        "n_points": len(pts_py),
        "stm_commits": 0,
        "coop_improvements": 0,
        "points": pts_py,
        "elapsed_s": time.perf_counter() - t0,
    }


__all__ = [
    "BilayerRungCDMFTResult",
    "DMFTBathSensitivityAudit",
    "EDDMFTResult",
    "FiniteTAndersonImpurityResult",
    "audit_ed_dmft_bath_sensitivity",
    "compare_bilayer_cdmft_and_clusters",
    "compare_finite_t_impurity_with_zero_t_lanczos",
    "run_bilayer_rung_cdmft",
    "run_ed_dmft",
    "scan_ed_dmft_stm",
    "solve_finite_t_anderson_impurity",
]
