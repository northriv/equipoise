# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Regression and falsifiability tests for WP50 (`equipoise-new-modules-28432f3` audit items `P1`-`P5`, `V1`-`V5`, `S1`-`S3`).
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise.fluctuation_pairing import hubbard_kernel, layered_stack_wannier
from equipoise.lswt import CrystalBond, LinearSpinWaveModel
from equipoise.spin_crossover import (
    SpinCrossoverModel,
    SpinStateSpec,
    compute_sco_coexistence_and_hysteresis,
    scan_sco_magnetic_phase_diagram,
    solve_sco_mean_field,
)
from equipoise.spin_orbit_pairing import (
    SpinfulBdGResult,
    SpinorTightBinding,
    compute_2d_crpa_screened_interactions,
    compute_ising_pauli_critical_field,
    compute_quantum_geometric_superfluid_weight,
    compute_spinful_pauli_rpa,
    run_spinful_nambu_bdg,
    solve_spin_orbit_pairing_gap,
)
from equipoise.units import KB_MEV_PER_K, MUB_MEV_PER_T
from equipoise.vdw_magnetism import (
    VdWInterlayerSpec,
    VdWLayerSpec,
    build_vdw_multilayer_lswt,
    scan_tyablikov_magnetization,
    scan_vdw_metamagnetic_field,
    solve_tyablikov_callen_tc,
)
from equipoise.verification import assert_falsifiable, within, worst


def _bisect_root(fn, lo: float, hi: float, steps: int = 85) -> float:
    flo = fn(lo)
    fhi = fn(hi)
    if not (flo * fhi < 0.0):
        raise ValueError(f"Root not bracketed on [{lo}, {hi}]: f(lo)={flo}, f(hi)={fhi}")
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if flo * fn(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _eigenvector_free_singlet_chi(
    n: int,
    tp: float,
    mu: float,
    kt: float,
    *,
    h: float = 0.0,
    axis: int = 0,
    beta: float = 0.0,
    rashba: float = 0.0,
) -> float:
    """Independent 4-branch spin-projector singlet Cooper susceptibility without eigenvectors."""
    k = 2.0 * math.pi * np.arange(n, dtype=np.float64) / float(n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    eps = -200.0 * (np.cos(kx) + np.cos(ky)) - 4.0 * tp * np.cos(kx) * np.cos(ky) - mu
    d = np.stack([rashba * np.sin(ky), -rashba * np.sin(kx), beta * np.sin(kx)], axis=-1)
    field = h * np.eye(3, dtype=np.float64)[axis]
    da = d - field
    db = -d - field
    na = np.linalg.norm(da, axis=-1)
    nb = np.linalg.norm(db, axis=-1)
    dot = np.divide(np.sum(da * db, axis=-1), na * nb, out=np.zeros_like(na), where=(na * nb) > 1.0e-24)
    val = 0.0
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            u = eps + s1 * na
            w = eps + s2 * nb
            lim = 0.25 / (kt * (np.cosh((u - w) / (4.0 * kt)) ** 2))
            quot = np.divide(
                np.tanh(u / (2.0 * kt)) + np.tanh(w / (2.0 * kt)),
                2.0 * (u + w),
                out=lim,
                where=np.abs(u + w) > 1.0e-8 * kt,
            )
            val += float(np.mean(quot * 0.25 * (1.0 - s1 * s2 * dot)))
    return val


class TestWP50SpinOrbitPairingRegressions(unittest.TestCase):
    def test_p1_p2_singlet_susceptibility_contraction_isotropy_and_bdg_tc_parity(self) -> None:
        wtb = layered_stack_wannier(t=100.0, t_prime=-25.0, n_layers=1)
        stb_su2 = SpinorTightBinding.from_spinless_wannier(wtb)
        u_ref = 1.0 / _eigenvector_free_singlet_chi(8, -25.0, -30.0, 10.0)
        h_ref = _bisect_root(lambda hv: u_ref * _eigenvector_free_singlet_chi(8, -25.0, -30.0, 5.0, h=hv) - 1.0, 0.0, 40.0)

        # P1: SU(2) spin-rotation invariance across x, y, z field directions
        for axis_idx, vec in enumerate(np.eye(3, dtype=np.float64)):
            res = compute_ising_pauli_critical_field(
                stb_su2, kT_c0=10.0, kT_eval=5.0, nk=8, mu=-30.0, field_direction=vec
            )
            self.assertLess(abs(res["zeeman_hc2_meV"] - h_ref) / h_ref, 1.0e-9, msg=f"axis {axis_idx}")
            self.assertLess(abs(res["u_attr_calibrated_meV"] - u_ref) / u_ref, 1.0e-11, msg=f"axis {axis_idx}")

        # P1: Rashba calibration and Ising Pauli enhancement vs 4-branch spin projector
        stb_rash = SpinorTightBinding.from_spinless_wannier(wtb, rashba_soc=30.0)
        res_rash = compute_ising_pauli_critical_field(stb_rash, kT_c0=10.0, kT_eval=5.0, nk=8, mu=-30.0)
        u_rash_ref = 1.0 / _eigenvector_free_singlet_chi(8, -25.0, -30.0, 10.0, rashba=30.0)
        self.assertLess(abs(res_rash["u_attr_calibrated_meV"] - u_rash_ref) / u_rash_ref, 1.0e-11)

        wtb0 = layered_stack_wannier(t=100.0, t_prime=0.0, n_layers=1)
        stb_is = SpinorTightBinding.from_spinless_wannier(wtb0, ising_soc=50.0)
        res_is = compute_ising_pauli_critical_field(stb_is, kT_c0=6.0, kT_eval=1.5, nk=16)
        chi0_is = _eigenvector_free_singlet_chi(16, 0.0, 0.0, 6.0, beta=50.0)
        hc_is_ref = _bisect_root(
            lambda hv: _eigenvector_free_singlet_chi(16, 0.0, 0.0, 1.5, h=hv, beta=50.0) / chi0_is - 1.0,
            0.0,
            24.0,
        )
        # analytic: BCS weak-coupling Pauli field H_P = 1.763877 * kT_c0 / sqrt(2) in Zeeman energy units g mu_B B / 2
        bcs_denom = 1.763877 * 6.0 / math.sqrt(2.0)
        self.assertLess(abs(res_is["zeeman_hc2_meV"] - hc_is_ref) / hc_is_ref, 1.0e-9)
        self.assertLess(abs(res_is["pauli_enhancement_ratio"] - hc_is_ref / bcs_denom), 1.0e-9)

        # P2: Linearized Cooper gap eigenvalue lambda == 1.0 at exact BdG T_c
        kern_attr = hubbard_kernel(wtb.orbital_site_indices, U=-u_ref)
        rpa_attr = compute_spinful_pauli_rpa(stb_su2, kern_attr, nk=(8, 8), kT=10.0, mu=-30.0)
        gap_tc = solve_spin_orbit_pairing_gap(stb_su2, rpa_attr, kern_attr, n_eig=1, include_rpa_fluctuation=False)
        self.assertAlmostEqual(float(gap_tc.eigenvalues[0]), 1.0, places=10)

        bdg_probe = run_spinful_nambu_bdg(stb_su2, nk=8, kT=10.0, mu=-30.0, uniform_singlet_gap_meV=1.0e-4)
        f_occ = 1.0 / (1.0 + np.exp(bdg_probe.evals / 10.0))
        rho_bdg = (bdg_probe.evecs * f_occ[..., None, :]) @ np.swapaxes(bdg_probe.evecs.conj(), -2, -1)
        bdg_slope = -u_ref * float(np.mean(rho_bdg[..., 0, 3]).real) / 1.0e-4
        self.assertAlmostEqual(bdg_slope, float(gap_tc.eigenvalues[0]), places=8)

        # Falsifiability: factor-of-2 error in U_attr fails lambda(T_c) == 1
        assert_falsifiable(
            lambda scale: within(
                abs(
                    float(
                        solve_spin_orbit_pairing_gap(
                            stb_su2,
                            compute_spinful_pauli_rpa(
                                stb_su2, hubbard_kernel(wtb.orbital_site_indices, U=-scale * u_ref), nk=(8, 8), kT=10.0, mu=-30.0
                            ),
                            hubbard_kernel(wtb.orbital_site_indices, U=-scale * u_ref),
                            n_eig=1,
                            include_rpa_fluctuation=False,
                        ).eigenvalues[0]
                    )
                    - 1.0
                ),
                1.0e-8,
            ),
            1.0,
            0.5,
            what="P2 linearized Cooper eigenvalue parity with BdG T_c",
        )

    def test_p3_rank_deficient_pairing_interaction_dense_and_lanczos(self) -> None:
        wtb = layered_stack_wannier(t=100.0, t_prime=-25.0, n_layers=1)
        stb = SpinorTightBinding.from_spinless_wannier(wtb)
        kern_rep = hubbard_kernel(wtb.orbital_site_indices, U=100.0)

        # Both nk=4 (dense dim=64) and nk=12 (Lanczos dim=576), and both n_eig=6 and n_eig=1,
        # must return exactly the 1 physical nonzero mode (-U <K_pp>) without nullspace noise or IndexError.
        for n_grid in (4, 12):
            rpa = compute_spinful_pauli_rpa(stb, kern_rep, nk=n_grid, kT=20.0, mu=-30.0)
            ker_exact = np.tanh(rpa.xi[..., 0] / 40.0) / (2.0 * rpa.xi[..., 0])
            eig_expected = -100.0 * float(np.mean(ker_exact))
            for n_req in (6, 1):
                gap = solve_spin_orbit_pairing_gap(stb, rpa, kern_rep, n_eig=n_req, include_rpa_fluctuation=False)
                self.assertEqual(gap.eigenvalues.shape, (1,), msg=f"nk={n_grid}, n_eig={n_req}")
                self.assertEqual(gap.gaps_k.shape, (1, n_grid, n_grid, 2, 2))
                self.assertAlmostEqual(float(gap.eigenvalues[0]), eig_expected, places=10)
                g01 = gap.gaps_k[0, :, :, 0, 1]
                residual = gap.eigenvalues[0] * g01 + 100.0 * np.mean(g01 * ker_exact)
                self.assertLess(float(np.linalg.norm(residual)), 1.0e-12)

        # Zero interaction returns 0 modes cleanly; invalid n_eig < 1 raises ValueError
        rpa4 = compute_spinful_pauli_rpa(stb, kern_rep, nk=4, kT=20.0, mu=-30.0)
        gap_zero = solve_spin_orbit_pairing_gap(
            stb, rpa4, kern_rep, n_eig=4, include_bare=False, include_rpa_fluctuation=False
        )
        self.assertEqual(gap_zero.eigenvalues.size, 0)
        self.assertEqual(gap_zero.gaps_k.shape, (0, 4, 4, 2, 2))
        with self.assertRaises(ValueError):
            solve_spin_orbit_pairing_gap(stb, rpa4, kern_rep, n_eig=0)

    def test_p4_p5_crpa_duplicate_target_refusal_and_normal_state_bkt_zero(self) -> None:
        wtb = layered_stack_wannier(t=100.0, t_prime=-25.0, n_layers=1)
        # P4: full-space target [0] leaves W_r == V_bare == 100 meV; duplicate [0, 0] raises ValueError
        crpa_ok = compute_2d_crpa_screened_interactions(
            wtb, target_orbitals=[0], u_bare_onsite_meV=100.0, kT=20.0, mu=-30.0, nk=4
        )
        self.assertLess(float(np.max(np.abs(crpa_ok.w_r_q_meV - 100.0))), 1.0e-12)
        with self.assertRaises(ValueError):
            compute_2d_crpa_screened_interactions(
                wtb, target_orbitals=[0, 0], u_bare_onsite_meV=100.0, kT=20.0, mu=-30.0, nk=4
            )

        # P5: normal state (Delta == 0) keeps exact finite-mesh grand-potential curvature while reporting BKT == 0
        stb = SpinorTightBinding.from_spinless_wannier(wtb)
        for n_grid in (12, 24, 48):
            bdg_norm = run_spinful_nambu_bdg(stb, nk=n_grid, kT=1.0, mu=-30.0)
            self.assertEqual(bdg_norm.max_gap_meV, 0.0)
            stiff = compute_quantum_geometric_superfluid_weight(bdg_norm)
            self.assertEqual(stiff.bkt_kT_meV, 0.0)
            self.assertEqual(stiff.bkt_temperature_K, 0.0)

            # Analytic finite-mesh normal-state curvature: (1/2) * 2_spin * (1/4) <f xi_xx - f(1-f) xi_x^2 / kT>
            k = 2.0 * math.pi * np.arange(n_grid, dtype=np.float64) / float(n_grid)
            kx, ky = np.meshgrid(k, k, indexing="ij")
            xi = -200.0 * (np.cos(kx) + np.cos(ky)) + 100.0 * np.cos(kx) * np.cos(ky) + 30.0
            vx = 200.0 * np.sin(kx) - 100.0 * np.sin(kx) * np.cos(ky)
            txx = 200.0 * np.cos(kx) - 100.0 * np.cos(kx) * np.cos(ky)
            f = 1.0 / (1.0 + np.exp(np.clip(xi, -500.0, 500.0)))
            jxx_ref = 0.5 * float(np.mean(f * txx - f * (1.0 - f) * (vx * vx)))
            self.assertLess(abs(float(stiff.phase_stiffness_total_meV[0, 0]) - jxx_ref), 1.0e-10)

        # Unconverged BdG result also reports zero BKT temperature
        bdg_finite = run_spinful_nambu_bdg(stb, nk=12, kT=2.0, mu=-30.0, uniform_singlet_gap_meV=15.0)
        bdg_unconv = SpinfulBdGResult(
            stb=bdg_finite.stb,
            nk=bdg_finite.nk,
            kT=bdg_finite.kT,
            mu=bdg_finite.mu,
            h_k=bdg_finite.h_k,
            delta_k=bdg_finite.delta_k,
            evals=bdg_finite.evals,
            evecs=bdg_finite.evecs,
            max_gap_meV=bdg_finite.max_gap_meV,
            converged=False,
        )
        self.assertGreater(compute_quantum_geometric_superfluid_weight(bdg_finite).bkt_temperature_K, 0.0)
        self.assertTrue(math.isnan(compute_quantum_geometric_superfluid_weight(bdg_unconv).bkt_temperature_K))


class TestWP50VdWMagnetismRegressions(unittest.TestCase):
    def test_v1_triangular_j1_j2_j3_energy_and_finite_q_folded_dispersion(self) -> None:
        # 1. FM coherent-state energy E/N = 3 S^2 (J1 + J2 + J3) on both 1-site and 3-site cells
        for j1 in (-1.0, 1.0):
            for j2, j3 in ((0.0, 0.0), (0.2, 0.0), (0.0, 0.2), (0.15, -0.25)):
                sp = VdWLayerSpec(lattice="triangular", spin_s=1.5, j1_iso_meV=j1, j2_iso_meV=j2, j3_iso_meV=j3)
                mod = build_vdw_multilayer_lswt(sp)
                dirs = np.tile([0.0, 0.0, 1.0], (mod.num_sublattices, 1))
                e_per_spin = mod.coherent_state_energy_and_molecular_field(dirs)[0] / mod.num_sublattices
                # analytic: z_1 = z_2 = z_3 = 6 undirected neighbors -> 3 bonds/spin per shell
                e_ref = 3.0 * (1.5**2) * (j1 + j2 + j3)
                self.assertAlmostEqual(e_per_spin, e_ref, places=12)

        # 2. Finite-q magnon dispersion equivalence between 1-site primitive cell and 3-sublattice sqrt(3)xsqrt(3) cell
        # Force the 3-sublattice cell via magnetic_supercell="zigzag_stripy_rect" with FM couplings + B_z stabilizing FM
        sp_fm = VdWLayerSpec(
            lattice="triangular",
            spin_s=1.5,
            j1_iso_meV=-1.2,
            j2_iso_meV=0.22,
            j3_iso_meV=-0.18,
            sia_D_meV=-0.3,
        )
        mod_1 = build_vdw_multilayer_lswt(sp_fm, magnetic_supercell="primitive", field_T=(0.0, 0.0, 2.0))
        mod_3 = build_vdw_multilayer_lswt(sp_fm, magnetic_supercell="zigzag_stripy_rect", field_T=(0.0, 0.0, 2.0))
        self.assertEqual(mod_1.num_sublattices, 1)
        self.assertEqual(mod_3.num_sublattices, 3)

        # Folded reciprocal vector K_fold of sqrt(3)xsqrt(3) cell satisfies K_fold . a1 = 2*pi, K_fold . a2 = 2*pi/3 mod 2*pi
        b_rec_3 = 2.0 * math.pi * np.linalg.inv(mod_3.lattice_vectors[:, :2]).T
        g_fold = np.array([b_rec_3[0, 0] + b_rec_3[1, 0], b_rec_3[0, 1] + b_rec_3[1, 1], 0.0])
        dirs_1 = np.array([[0.0, 0.0, 1.0]])
        dirs_3 = np.tile([0.0, 0.0, 1.0], (3, 1))
        for q_test in (
            np.array([0.37, -0.21, 0.0]),
            np.array([-0.83, 0.64, 0.0]),
            np.array([0.19, 1.13, 0.0]),
        ):
            d3, _, _ = mod_3.build_dynamical_matrix(q_test, dirs_3)
            w3 = np.sort(mod_3.colpa_diagonalize(d3)["omega_plus_meV"])
            w1_folded = []
            for m_shift in (-1, 0, 1):
                d1, _, _ = mod_1.build_dynamical_matrix(q_test + float(m_shift) * g_fold, dirs_1)
                w1_folded.append(float(mod_1.colpa_diagonalize(d1)["omega_plus_meV"][0]))
            w1_sorted = np.sort(np.asarray(w1_folded))
            self.assertLess(float(np.max(np.abs(w3 - w1_sorted))), 1.0e-11)

    def test_v2_v3_uncoupled_periodic_c_and_vacuum_slab_mermin_wagner_and_t0_magnetization(self) -> None:
        z_dir = np.array([[0.0, 0.0, 1.0]])
        for dj in (0.0, -0.1):
            sp = VdWLayerSpec(lattice="square", spin_s=1.5, j1_iso_meV=-1.0, j1_xxz_delta_meV=dj)
            slab = build_vdw_multilayer_lswt(sp)
            bulk_uncoupled = build_vdw_multilayer_lswt(sp, periodic_c=True)
            curve = scan_tyablikov_magnetization(slab, [0.0, 0.1], spin_dirs=z_dir, nk=6)
            # V3: T = 0 ordered moment along spin_dirs is exact S = 1.5, while T > 0 vanishes for dj == 0
            self.assertAlmostEqual(float(curve["sublattice_magnetization"][0, 0]), 1.5, places=12)
            if dj == 0.0:
                self.assertEqual(float(curve["sublattice_magnetization"][1, 0]), 0.0)
                self.assertEqual(curve["tc_K"], 0.0)
            for n_grid in (6, 16):
                ref_2d = solve_tyablikov_callen_tc(bulk_uncoupled, nk=n_grid, periodic_dim=2, spin_dirs=z_dir)
                auto_res = solve_tyablikov_callen_tc(bulk_uncoupled, nk=n_grid, spin_dirs=z_dir)
                self.assertEqual(auto_res.periodic_dim, 2)
                self.assertAlmostEqual(auto_res.tc_K, ref_2d.tc_K, places=11)

        # Open coupled bilayer embedded in a 3D supercell with vacuum along c (no c-wrapping bond)
        # has nonzero delta_pos . b_3 inside the cell, yet zero cycle winding -> still 2D Mermin-Wagner!
        sp_iso = VdWLayerSpec(lattice="square", spin_s=1.0, j1_iso_meV=-1.0)
        inter_fm = VdWInterlayerSpec(j_perp_iso_meV=-0.3, c_spacing_angstrom=6.5)
        open_bi = build_vdw_multilayer_lswt(sp_iso, n_layers=2, interlayer_spec=inter_fm, periodic_c=False)
        lat_3d_vac = np.vstack([open_bi.lattice_vectors, np.array([[0.0, 0.0, 19.5]])])
        vac_bi_3d = LinearSpinWaveModel(
            num_sublattices=open_bi.num_sublattices,
            bonds=open_bi.bonds,
            spin_lengths=open_bi.spin_lengths,
            sublattice_positions=open_bi.sublattice_positions,
            lattice_vectors=lat_3d_vac,
        )
        res_vac = solve_tyablikov_callen_tc(vac_bi_3d, spin_dirs=np.tile([0.0, 0.0, 1.0], (2, 1)), nk=8)
        self.assertEqual(res_vac.periodic_dim, 2)
        self.assertTrue(res_vac.mermin_wagner_disordered)
        self.assertEqual(res_vac.tc_K, 0.0)

        # True 3D coupled periodic crystal (periodic_c=True with nonzero j_perp) percolates in 3D -> finite T_C > 0
        true_3d = build_vdw_multilayer_lswt(sp_iso, n_layers=2, interlayer_spec=inter_fm, periodic_c=True)
        res_3d = solve_tyablikov_callen_tc(true_3d, spin_dirs=np.tile([0.0, 0.0, 1.0], (2, 1)), nk=8)
        self.assertEqual(res_3d.periodic_dim, 3)
        self.assertFalse(res_3d.mermin_wagner_disordered)
        self.assertGreater(res_3d.tc_K, 10.0)

    def test_v4_v5_smooth_canting_filter_and_2d_small_gap_magnetization_refinement(self) -> None:
        # V4: Isotropic bilayer AFM canting M(B) = M_sat * B / B_sat is linear -> 0 metamagnetic jumps
        sp_cant = VdWLayerSpec(lattice="square", spin_s=1.0, g_factor=2.0)
        inter_afm = VdWInterlayerSpec(j_perp_iso_meV=0.2)
        b_sat = 2.0 * 0.2 / (2.0 * MUB_MEV_PER_T)
        for n_pts in (5, 11):
            frac = np.linspace(0.1, 0.9, n_pts)
            res = scan_vdw_metamagnetic_field(sp_cant, interlayer_spec=inter_afm, fields_T=frac * b_sat)
            self.assertLess(float(np.max(np.abs(res["magnetization_muB_per_ion"] - 2.0 * frac))), 1.0e-5)
            self.assertEqual(len(res["transition_fields_T"]), 0)

        # V5: 2D small-gap XXZ FM (delta_Jzz = -1e-4 meV) finite-T magnetization refinement at T = 1 K
        c1024 = np.cos(2.0 * math.pi * np.arange(1024, dtype=np.float64) / 1024.0)
        disp = 4.0 * 1.0001 - 2.0 * (c1024[:, None] + c1024[None, :])
        m_dense = 0.5
        for _ in range(28):
            m_dense = 0.5 / (1.0 + 2.0 * float(np.mean(1.0 / np.expm1(m_dense * disp / KB_MEV_PER_K))))

        sp_sg = VdWLayerSpec(lattice="square", spin_s=0.5, j1_iso_meV=-1.0, j1_xxz_delta_meV=-1.0e-4)
        mod_sg = build_vdw_multilayer_lswt(sp_sg)
        for n_grid in (24, 48):
            curve = scan_tyablikov_magnetization(mod_sg, [1.0], spin_dirs=[[0.0, 0.0, 1.0]], nk=n_grid)
            m_got = float(curve["sublattice_magnetization"][0, 0])
            self.assertLess(abs(m_got - m_dense) / 0.5, 0.05, msg=f"nk={n_grid}, got={m_got}, dense={m_dense}")


class TestWP50SpinCrossoverRegressions(unittest.TestCase):
    def test_s1_s2_s3_inverse_spinodals_anticooperative_t0_and_reentrant_magnetic_window(self) -> None:
        # S1: Both normal (Delta_S > 0) and inverse (Delta_S < 0) first-order SCO transitions resolve exact spinodals
        for sign in (1, -1):
            mod = SpinCrossoverModel(
                low_spin=SpinStateSpec("L", spin_s=0.0, orbital_degeneracy=(1 if sign > 0 else 75)),
                high_spin=SpinStateSpec(
                    "H",
                    spin_s=2.0,
                    orbital_degeneracy=(3 if sign > 0 else 1),
                    e0_meV=sign * 200.0 * KB_MEV_PER_K * math.log(15.0),
                ),
                cooperativity_gamma_meV=40.0,
            )
            coex = compute_sco_coexistence_and_hysteresis(mod, pressure_GPa=0.0, t_bounds_K=(1.0, 500.0))

            def _sp_eq(tt: float) -> float:
                x = 0.5 * (1.0 - math.sqrt(1.0 - 2.0 * KB_MEV_PER_K * tt / 40.0))
                return (
                    40.0 * (1.0 - 2.0 * x)
                    + KB_MEV_PER_K * tt * math.log(x / (1.0 - x))
                    - abs(tt - 200.0) * KB_MEV_PER_K * math.log(15.0)
                )

            t_lo_ref = _bisect_root(_sp_eq, 1.0, 200.0)
            t_hi_ref = _bisect_root(_sp_eq, 200.0, 231.0)
            self.assertAlmostEqual(float(coex.t_half_K), 200.0, places=9)
            assert coex.t_down_K is not None and coex.t_up_K is not None
            self.assertAlmostEqual(coex.t_down_K, t_lo_ref, places=7)
            self.assertAlmostEqual(coex.t_up_K, t_hi_ref, places=7)
            self.assertAlmostEqual(coex.hysteresis_width, t_hi_ref - t_lo_ref, places=7)

        # S2: Anticooperative Gamma = -10 meV < 0 yields interior mixed ground state gamma = 0.4 at T = 0
        mod_anti = SpinCrossoverModel(
            low_spin=SpinStateSpec("L", spin_s=0.0),
            high_spin=SpinStateSpec("H", spin_s=2.0, e0_meV=2.0),
            cooperativity_gamma_meV=-10.0,
        )
        mf0 = solve_sco_mean_field(mod_anti, 0.0)
        mf_eps = solve_sco_mean_field(mod_anti, 1.0e-3)
        # analytic: argmin_{[0,1]} [2*gamma - 10*gamma*(1-gamma)] = (2 - 10) / (-20) = 0.4, G = -1.6 meV
        self.assertAlmostEqual(mf0.gamma_equilibrium, 0.4, places=12)
        self.assertAlmostEqual(mf0.free_energy_equilibrium_meV, -1.6, places=12)
        self.assertFalse(mf0.bistable)
        self.assertLess(abs(mf0.gamma_equilibrium - mf_eps.gamma_equilibrium), 1.0e-4)

        # S3: Re-entrant magnetic ordering temperature resolves both wide and 0.32 K near-tangent windows
        e_of_x = lambda x: 300.0 * KB_MEV_PER_K * x * math.log(15.0 * (1.0 - x) / x)
        x_max = _bisect_root(lambda x: math.log(15.0 * (1.0 - x) / x) - 1.0 / (1.0 - x), 0.1, 0.9)
        for e0_val in (20.0, e_of_x(x_max) * (1.0 - 1.0e-6)):
            mod_re = SpinCrossoverModel(
                low_spin=SpinStateSpec("L", spin_s=0.0),
                high_spin=SpinStateSpec("H", spin_s=2.0, orbital_degeneracy=3, e0_meV=e0_val),
                hs_magnetic_tc0_K=300.0,
            )
            pd = scan_sco_magnetic_phase_diagram(mod_re, [0.0])
            t_hi_exact = 300.0 * _bisect_root(lambda x: e_of_x(x) - e0_val, x_max, 0.99999)
            self.assertLess(abs(float(pd["t_mag_K"][0]) - t_hi_exact) / 300.0, 1.0e-9)

        # Falsifiability: above e_of_x(x_max), no re-entrant magnetic window exists (t_mag_K == 0)
        assert_falsifiable(
            lambda scale: float(
                scan_sco_magnetic_phase_diagram(
                    SpinCrossoverModel(
                        low_spin=SpinStateSpec("L", spin_s=0.0),
                        high_spin=SpinStateSpec("H", spin_s=2.0, orbital_degeneracy=3, e0_meV=e_of_x(x_max) * scale),
                        hs_magnetic_tc0_K=300.0,
                    ),
                    [0.0],
                )["t_mag_K"][0]
            )
            > 100.0,
            1.0 - 1.0e-6,
            1.0 + 1.0e-4,
            what="S3 near-tangent re-entrant magnetic phase boundary",
        )


if __name__ == "__main__":
    unittest.main()
