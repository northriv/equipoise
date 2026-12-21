# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Tests for:
  1. Low-temperature Chebyshev substepping and deflation in `run_tj_thermodynamics(..., method="ctpq")`.
  2. Twisted boundary conditions (`twist_phases`) and multi-orbital site metadata on `FermionGraphModel`.
  3. Kronecker-BLAS Deflated Fermion FTLM (`run_fermion_ftlm_thermodynamics`), site-level density
     interactions (`with_site_density_terms`), and per-physical-site normalization.
  4. Grand-Canonical Twist Averaging (`run_twist_averaged_fermion_thermodynamics`) vs exact Bloch
     Fermi-Dirac thermodynamics at `U = 0`.
  5. Sublattice/block gap weight decomposition (`decompose_gap_sublattice_weights`,
     `decompose_flex_gap_sublattice_weights`, `select_bulk_gap_eigenmode`).
"""

from __future__ import annotations

import math

import unittest

import numpy as np

from equipoise.abinitio import WannierTightBinding
from equipoise.fluctuation_flex import run_flex
from equipoise.fluctuation_flex_gap import (
    decompose_flex_gap_sublattice_weights,
    run_flex_gap,
    select_bulk_gap_eigenmode,
)
from equipoise.fluctuation_pairing import (
    decompose_gap_sublattice_weights,
    fermi_surface,
    hubbard_kernel,
    kanamori_kernel,
    normal_state,
    run_fluctuation_pairing,
    with_intersite_terms,
    with_site_density_terms,
)
from equipoise.lattice_graph import FermionGraphModel
from equipoise.tj_model import TJLatticeModel, run_tj_thermodynamics
from equipoise.tpq import (
    run_fermion_ftlm_thermodynamics,
    run_fermion_tpq_thermodynamics,
    run_twist_averaged_fermion_thermodynamics,
)
from equipoise.units import CHI_ION_MEV_TO_EMU_PER_MOL, KB_MEV_PER_K, R_GAS_J_PER_MOL_K


def _square_1orb_wtb(t_meV: float = 150.0, tp_meV: float = -30.0) -> WannierTightBinding:
    r_vecs = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0)]
    h_r = np.zeros((len(r_vecs), 1, 1), dtype=np.complex128)
    for idx, rv in enumerate(r_vecs):
        if rv == (0, 0, 0):
            h_r[idx, 0, 0] = 0.0
        elif abs(rv[0]) + abs(rv[1]) == 1:
            h_r[idx, 0, 0] = -float(t_meV)
        else:
            h_r[idx, 0, 0] = -float(tp_meV)
    return WannierTightBinding(
        num_wann=1,
        r_vectors=np.asarray(r_vecs, dtype=np.int64),
        ndegen=np.ones(len(r_vecs), dtype=np.int64),
        h_r_meV=h_r,
        orbital_labels=("orb_0",),
        orbital_site_indices=(0,),
        fermi_energy_meV=0.0,
    )


def _two_orbital_square_wtb(
    tx0: float = 180.0,
    ty0: float = 140.0,
    tx1: float = 90.0,
    ty1: float = 110.0,
    t_hyb: float = 45.0,
    delta_cf: float = 120.0,
) -> WannierTightBinding:
    r_vecs = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    h_r = np.zeros((len(r_vecs), 2, 2), dtype=np.complex128)
    h_r[0] = np.array([[0.0, 0.0], [0.0, delta_cf]], dtype=np.complex128)
    hx = np.array([[-tx0, -t_hyb], [-t_hyb, -tx1]], dtype=np.complex128)
    hy = np.array([[-ty0, +t_hyb], [+t_hyb, -ty1]], dtype=np.complex128)
    h_r[1] = hx
    h_r[2] = hx.conj().T
    h_r[3] = hy
    h_r[4] = hy.conj().T
    return WannierTightBinding(
        num_wann=2,
        r_vectors=np.asarray(r_vecs, dtype=np.int64),
        ndegen=np.ones(len(r_vecs), dtype=np.int64),
        h_r_meV=h_r,
        orbital_labels=("orb_a", "orb_b"),
        orbital_site_indices=(0, 0),
        fermi_energy_meV=0.0,
    )


def _decoupled_heterostructure_wtb() -> WannierTightBinding:
    """Generic 3-orbital 2D heterostructure: orbital 0 = narrow spacer, orbitals 1-2 = coupled bilayer."""
    r_vecs = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    h_r = np.zeros((len(r_vecs), 3, 3), dtype=np.complex128)
    # Onsite: spacer at 0 meV, bilayer has interlayer hopping t_perp = 120 meV
    h_r[0] = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -120.0],
            [0.0, -120.0, 0.0],
        ],
        dtype=np.complex128,
    )
    h_nn = np.diag([-65.0, -180.0, -180.0]).astype(np.complex128)
    for idx in range(1, 5):
        h_r[idx] = h_nn
    return WannierTightBinding(
        num_wann=3,
        r_vectors=np.asarray(r_vecs, dtype=np.int64),
        ndegen=np.ones(len(r_vecs), dtype=np.int64),
        h_r_meV=h_r,
        orbital_labels=("spacer_0", "bulk_top", "bulk_bot"),
        orbital_site_indices=(0, 1, 2),
        fermi_energy_meV=0.0,
    )


def _run_tj_ctpq_low_temperature_substepping_and_deflation() -> None:
    """Low-T cTPQ must remain finite and match exact_gibbs without Chebyshev overflow."""
    model = TJLatticeModel(
        lx=2,
        ly=2,
        n_layers=1,
        t=1.0,
        J=0.4,
        n_elec=2,
    )
    temps = np.array([5.0, 20.0, 80.0, 300.0], dtype=np.float64)
    res_ex = run_tj_thermodynamics(
        model,
        temps,
        method="exact_gibbs",
        ensemble="canonical_n",
        energy_scale_meV=200.0,
    )
    res_def = run_tj_thermodynamics(
        model,
        temps,
        method="ctpq",
        ensemble="canonical_n",
        energy_scale_meV=200.0,
        n_samples=10,
        n_deflate=4,
        seed=7,
        use_cpp=False,
    )
    res_sub = run_tj_thermodynamics(
        model,
        temps,
        method="ctpq",
        ensemble="canonical_n",
        energy_scale_meV=200.0,
        n_samples=16,
        n_deflate=0,
        seed=11,
        use_cpp=False,
    )

    assert np.all(np.isfinite(res_def.specific_heat_J_per_mol_K))
    assert np.all(np.isfinite(res_sub.specific_heat_J_per_mol_K))
    assert np.all(res_def.specific_heat_J_per_mol_K >= 0.0)
    assert np.all(res_sub.specific_heat_J_per_mol_K >= 0.0)
    # analytic: small 2x2 2-electron t-J sectors (dim <= 12) are exact under n_deflate=4
    np.testing.assert_allclose(res_def.internal_energy_per_site_meV, res_ex.internal_energy_per_site_meV, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_def.specific_heat_J_per_mol_K, res_ex.specific_heat_J_per_mol_K, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_def.chi_spin_zz_emu_per_mol, res_ex.chi_spin_zz_emu_per_mol, rtol=1e-10, atol=1e-10)
    # analytic: pure substepped cTPQ (n_deflate=0) stays bounded and tracks exact_gibbs at low T=5 K
    assert res_sub.specific_heat_J_per_mol_K[0] < 50.0
    np.testing.assert_allclose(res_sub.internal_energy_per_site_meV, res_ex.internal_energy_per_site_meV, rtol=0.05, atol=5.0)


def _run_from_wannier_cluster_twist_phases_match_bloch_spectrum() -> None:
    """Twisted-BC cluster 1-body spectrum must match Bloch H_0(k) at shifted momenta to machine precision."""
    wtb = _two_orbital_square_wtb()
    phi_x = 0.37 * math.pi
    phi_y = 0.71 * math.pi
    model = FermionGraphModel.from_wannier_cluster(
        wtb,
        shape=(2, 2),
        bc="periodic",
        twist_phases=(phi_x, phi_y),
        optimize_1d_ordering=True,
    )

    # definition: 2x2 cells x 2 orbitals/site = 8 orbitals, 4 physical sites, 2 orbitals per site
    assert model.n_orbitals == 8
    assert model.n_physical_sites == 4
    assert model.orbitals_per_site == 2
    assert len(set(int(s) for s in model.orbital_site_indices)) == 4
    assert model.has_complex_hoppings

    h_cluster = np.diag(model.onsite_potentials.astype(np.complex128))
    for u, v, tu, _td in model.hop_bonds:
        h_cluster[u, v] -= complex(tu)
        h_cluster[v, u] -= np.conj(complex(tu))
    evals_cluster = np.sort(np.linalg.eigvalsh(h_cluster))

    evals_bloch: list[float] = []
    for mx in range(2):
        for my in range(2):
            kx = (mx + phi_x / (2.0 * math.pi)) / 2.0
            ky = (my + phi_y / (2.0 * math.pi)) / 2.0
            hk = wtb.bloch_hamiltonian_meV((kx, ky, 0.0))
            evals_bloch.extend(float(x) for x in np.linalg.eigvalsh(hk))
    evals_bloch_arr = np.sort(np.asarray(evals_bloch, dtype=np.float64))

    # analytic: Bloch theorem exact equivalence between twisted cluster and shifted k-mesh
    np.testing.assert_allclose(evals_cluster, evals_bloch_arr, rtol=1e-12, atol=1e-12)


def _run_with_site_density_terms_and_kanamori_ftlm_multi_solver_agreement() -> None:
    """Site-level density terms, Kanamori cluster FTLM, TPQ exact agreement, Wick cancellation, and 2x site scaling."""
    wtb = _two_orbital_square_wtb(tx0=160.0, ty0=160.0, tx1=100.0, ty1=100.0, t_hyb=40.0, delta_cf=80.0)
    k_base = kanamori_kernel(wtb.orbital_site_indices, U=1200.0, J_hund=200.0)
    k_site = with_site_density_terms(k_base, wtb.orbital_site_indices, [(0, 0, (1, 0), 180.0)])
    k_manual = with_intersite_terms(
        k_base,
        density_bonds=[
            (0, 0, (1, 0), 180.0),
            (0, 1, (1, 0), 180.0),
            (1, 0, (1, 0), 180.0),
            (1, 1, (1, 0), 180.0),
        ],
    )
    q_pts = np.array([[0.0, 0.0], [0.25, 0.0], [0.5, 0.5]], dtype=np.float64)
    ds1, dc1 = k_site.q_dependent(q_pts)
    ds2, dc2 = k_manual.q_dependent(q_pts)
    # analytic: site-level expansion equals explicit sum over orbital pairs
    np.testing.assert_allclose(ds1, ds2, atol=1e-12)
    np.testing.assert_allclose(dc1, dc2, atol=1e-12)

    model = FermionGraphModel.from_wannier_cluster(
        wtb,
        k_site,
        shape=(2, 1),
        bc="periodic",
        n_up=2,
        n_down=2,
        optimize_1d_ordering=False,
    )
    assert model.n_orbitals == 4
    assert model.n_physical_sites == 2
    assert model.orbitals_per_site == 2

    temps = np.array([100.0, 300.0, 800.0], dtype=np.float64)
    ftlm_ex = run_fermion_ftlm_thermodynamics(
        model,
        temps,
        ensemble="fixed_sector",
        exact_dim_threshold=512,
        pair_probe_quads=[(0, 2, 1, 3)],
    )
    ftlm_stoch = run_fermion_ftlm_thermodynamics(
        model,
        temps,
        ensemble="fixed_sector",
        exact_dim_threshold=4,
        n_samples=24,
        krylov_dim=36,
        n_deflate=4,
        pair_probe_quads=[(0, 2, 1, 3)],
        seed=13,
    )
    tpq_ex = run_fermion_tpq_thermodynamics(
        model,
        temps,
        method="exact_sector",
        pair_probe_quads=[(0, 2, 1, 3)],
        use_cpp=False,
    )

    # analytic: exact FTLM and exact TPQ solve the identical (N_up=2, N_dn=2) sector Hamiltonian
    np.testing.assert_allclose(ftlm_ex.internal_energy_per_orbital_meV, tpq_ex.internal_energy_per_orbital_meV, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ftlm_ex.specific_heat_J_per_mol_K, tpq_ex.specific_heat_J_per_mol_K, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ftlm_ex.canonical_entropy_J_per_mol_K, tpq_ex.canonical_entropy_J_per_mol_K, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ftlm_ex.double_occupancy, tpq_ex.double_occupancy, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ftlm_ex.pair_singlet_conn, tpq_ex.pair_singlet_conn, rtol=1e-8, atol=1e-9)

    # definition: 2 orbitals per physical site gives exact 2x per-site specific heat and entropy
    np.testing.assert_allclose(ftlm_ex.specific_heat_J_per_mol_site_K, 2.0 * ftlm_ex.specific_heat_J_per_mol_K, rtol=1e-12)
    np.testing.assert_allclose(tpq_ex.specific_heat_J_per_mol_site_K, 2.0 * tpq_ex.specific_heat_J_per_mol_K, rtol=1e-12)
    np.testing.assert_allclose(ftlm_ex.canonical_entropy_J_per_mol_site_K, 2.0 * ftlm_ex.canonical_entropy_J_per_mol_K, rtol=1e-12)

    # Deflated stochastic FTLM agrees closely with exact sector FTLM
    np.testing.assert_allclose(ftlm_stoch.internal_energy_per_orbital_meV, ftlm_ex.internal_energy_per_orbital_meV, rtol=0.03, atol=5.0)
    np.testing.assert_allclose(ftlm_stoch.specific_heat_J_per_mol_site_K, ftlm_ex.specific_heat_J_per_mol_site_K, rtol=0.08, atol=0.5)

    # canonical_n includes S_z != 0 sectors so chi_spin_zz > 0 (whereas fixed_sector has chi_spin_zz == 0)
    ftlm_canon = run_fermion_ftlm_thermodynamics(
        model,
        temps,
        ensemble="canonical_n",
        exact_dim_threshold=512,
    )
    assert np.all(ftlm_ex.chi_spin_zz_emu_per_mol_site == 0.0)
    assert np.all(ftlm_canon.chi_spin_zz_emu_per_mol_site > 0.0)

    # analytic: non-interacting limit U = J_H = V = 0 obeys Wick's theorem identically (P_conn == 0)
    model_free = FermionGraphModel.from_wannier_cluster(
        wtb,
        None,
        shape=(2, 1),
        bc="periodic",
        n_up=2,
        n_down=2,
        optimize_1d_ordering=False,
    )
    ftlm_free = run_fermion_ftlm_thermodynamics(
        model_free,
        temps,
        ensemble="grand_canonical",
        target_n_elec=3.2,
        exact_dim_threshold=512,
        pair_probe_quads=[(0, 2, 1, 3)],
    )
    np.testing.assert_allclose(ftlm_free.pair_singlet_conn, 0.0, atol=1e-11)
    np.testing.assert_allclose(ftlm_free.mean_electron_count, 3.2, atol=1e-9)


def _run_gcta_reproduces_exact_noninteracting_bloch_fermi_dirac_thermodynamics() -> None:
    """At U=0, GCTA over midpoint twists must match exact Bloch Fermi-Dirac C_V/T, S, and chi_s."""
    wtb = _square_1orb_wtb(t_meV=50.0, tp_meV=-12.0)
    temps = np.array([80.0, 200.0, 500.0], dtype=np.float64)
    target_density = 0.85

    gcta = run_twist_averaged_fermion_thermodynamics(
        wtb,
        kernel=None,
        temperatures_K=temps,
        shape=(2, 2),
        n_twist_grid=(4, 4),
        target_density=target_density,
        exact_dim_threshold=512,
    )

    # Exact Bloch Fermi-Dirac reference on the identical 8x8 midpoint-shifted momentum mesh
    eps_k: list[float] = []
    for mx in range(8):
        for my in range(8):
            kx = (mx + 0.5) / 8.0
            ky = (my + 0.5) / 8.0
            eps_k.append(float(np.real(wtb.bloch_hamiltonian_meV((kx, ky, 0.0))[0, 0])))
    ek = np.asarray(eps_k, dtype=np.float64)
    nk_tot = float(ek.size)

    mu_ref = np.zeros_like(temps)
    cv_over_t_ref = np.zeros_like(temps)
    s_ref = np.zeros_like(temps)
    chi_ref = np.zeros_like(temps)
    for ti, t_k in enumerate(temps):
        bt = 1.0 / (KB_MEV_PER_K * float(t_k))
        lo, hi = -2000.0, 2000.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            n_val = float(2.0 * np.sum(1.0 / (1.0 + np.exp(np.clip(bt * (ek - mid), -500.0, 500.0)))) / nk_tot)
            if n_val < target_density:
                lo = mid
            else:
                hi = mid
        mu = 0.5 * (lo + hi)
        mu_ref[ti] = mu
        f = 1.0 / (1.0 + np.exp(np.clip(bt * (ek - mu), -500.0, 500.0)))
        w_fd = f * (1.0 - f)
        var_n = 2.0 * float(np.sum(w_fd))
        var_e = 2.0 * float(np.sum((ek ** 2) * w_fd))
        cov_en = 2.0 * float(np.sum(ek * w_fd))
        var_e_eff = var_e - (cov_en ** 2) / var_n
        cv_site = R_GAS_J_PER_MOL_K * (bt * bt * var_e_eff / nk_tot)
        cv_over_t_ref[ti] = 1000.0 * cv_site / float(t_k)
        s_term = -(np.where(f > 1e-300, f * np.log(np.maximum(f, 1e-300)), 0.0) + np.where(1.0 - f > 1e-300, (1.0 - f) * np.log(np.maximum(1.0 - f, 1e-300)), 0.0))
        s_ref[ti] = R_GAS_J_PER_MOL_K * (2.0 * float(np.sum(s_term)) / nk_tot)
        # analytic: spin-1/2 Pauli susceptibility with g=2 -> Var(S^z) = (1/4) * 2 * sum f(1-f)
        var_sz = 0.5 * float(np.sum(w_fd))
        chi_ref[ti] = CHI_ION_MEV_TO_EMU_PER_MOL * (bt * 4.0 * var_sz / nk_tot)

    # analytic: GCTA at U=0 reproduces exact Bloch Fermi-Dirac thermodynamics to machine precision
    np.testing.assert_allclose(gcta.mean_density_per_cell, target_density, atol=1e-9)
    np.testing.assert_allclose(gcta.chemical_potential_meV, mu_ref, rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(gcta.specific_heat_over_T_mJ_per_mol_site_K2, cv_over_t_ref, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(gcta.canonical_entropy_J_per_mol_site_K, s_ref, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(gcta.chi_spin_zz_emu_per_mol_site, chi_ref, rtol=1e-8, atol=1e-8)

    # Negative control: single Gamma-point fixed-N_e cluster at T=200 K misses metallic C_V/T badly
    m_single = FermionGraphModel.from_wannier_cluster(
        wtb, None, shape=(2, 2), bc="periodic", n_elec=4, optimize_1d_ordering=False
    )
    res_single = run_fermion_ftlm_thermodynamics(m_single, [200.0], ensemble="canonical_n", exact_dim_threshold=512)
    assert cv_over_t_ref[1] > 5.0
    assert abs(res_single.specific_heat_over_T_mJ_per_mol_site_K2[0] - cv_over_t_ref[1]) / cv_over_t_ref[1] > 0.2


def _run_sublattice_gap_weight_decomposition_and_bulk_mode_selection() -> None:
    """Decoupled spacer+bilayer heterostructure cleanly separates spacer vs bulk pairing eigenmodes."""
    wtb = _decoupled_heterostructure_wtb()
    groups = {"spacer": [0], "bulk": [1, 2]}
    # Give spacer and bulk interactions below the Stoner threshold (alpha_spin < 0.9) so both sublattices produce modes
    kern = hubbard_kernel(wtb.orbital_site_indices, [145.0, 390.0, 390.0])

    # 1. Static RPA Fermi-surface sublattice weight decomposition
    rpa = run_fluctuation_pairing(wtb, kernel=kern, nk=(12, 12), kT=40.0, density=2.8, nk_fs=12, n_eig=6)
    assert rpa.solution is not None and rpa.fermi_surface is not None
    w_rpa = decompose_gap_sublattice_weights(rpa.fermi_surface, rpa.solution.gaps, groups)
    assert len(w_rpa) == rpa.solution.gaps.shape[1]
    for wd in w_rpa:
        # definition: partition of all orbitals sums identically to 1
        np.testing.assert_allclose(wd["spacer"] + wd["bulk"], 1.0, atol=1e-12)
        # analytic: decoupled sublattices yield pure spacer or pure bulk modes
        assert max(wd["spacer"], wd["bulk"]) > 0.99

    # 2. FLEX orbital-space sublattice weight decomposition and bulk mode selection
    flex_res = run_flex(wtb, kern, nk=(8, 8), kT=50.0, density=2.8, n_freq=16, max_iter=15, tol=1e-4, use_cpp=False)
    fg = run_flex_gap(
        flex_res,
        ns=normal_state(wtb, nk=(8, 8), kT=50.0, density=2.8),
        n_eig=6,
        max_iter=40,
        tol=1e-4,
        sublattice_groups=groups,
        bulk_group="bulk",
        use_cpp=False,
    )
    entry = fg["solutions"]["dynamic"]
    sol = entry["solution"]
    w_flex = decompose_flex_gap_sublattice_weights(sol, groups, n_freq=flex_res.state.grid.n_freq)
    assert len(w_flex) == len(entry["sublattice_weights"])
    for wd in w_flex:
        # definition: marginal weights across a partition of all orbitals sum to 1
        np.testing.assert_allclose(wd["marginal_weights"]["spacer"] + wd["marginal_weights"]["bulk"], 1.0, atol=1e-12)
        assert wd["inter_sublattice_weight"] < 1e-4

    bulk_pick = select_bulk_gap_eigenmode(sol, groups, "bulk", n_freq=flex_res.state.grid.n_freq)
    assert bulk_pick is not None
    assert bulk_pick["bulk_group"] == "bulk"
    assert bulk_pick["bulk_weight"] > 0.95
    assert entry["leading_bulk_even"] is not None
    assert entry["leading_bulk_even"]["mode_index"] == bulk_pick["mode_index"]


class TestFermionFtlmGctaAndSublatticeGap(unittest.TestCase):
    def test_tj_ctpq_low_temperature_substepping_and_deflation(self) -> None:
        _run_tj_ctpq_low_temperature_substepping_and_deflation()

    def test_from_wannier_cluster_twist_phases_match_bloch_spectrum(self) -> None:
        _run_from_wannier_cluster_twist_phases_match_bloch_spectrum()

    def test_with_site_density_terms_and_kanamori_ftlm_multi_solver_agreement(self) -> None:
        _run_with_site_density_terms_and_kanamori_ftlm_multi_solver_agreement()

    def test_gcta_reproduces_exact_noninteracting_bloch_fermi_dirac_thermodynamics(self) -> None:
        _run_gcta_reproduces_exact_noninteracting_bloch_fermi_dirac_thermodynamics()

    def test_sublattice_gap_weight_decomposition_and_bulk_mode_selection(self) -> None:
        _run_sublattice_gap_weight_decomposition_and_bulk_mode_selection()


if __name__ == "__main__":
    unittest.main()
