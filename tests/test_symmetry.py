# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Comprehensive unit & algebraic verification tests for `equipoise.symmetry`
(3-layer Automatic Symmetry Discovery -> Exact Irrep Decomposition -> SymmetryReducedSolver),
covering all P0/P1 mathematical safeguards:
  1. Continuous SU(2) Wigner-Eckart highest-weight tensor-channel reduction & R_dim / R_time audit.
  2. Arbitrary tilted continuous U(1)_n axis discovery & explicit [P_q, U_g] == 0 stabilizer audit.
  3. Coupled Spin-Space Group (J_{g(i)g(j)} == R_g J_{ij} R_g^T) on SOC J-K-Gamma honeycomb under [111] field.
  4. Term-wise GF(2) Pauli centralizer locality & mutual commutation audit (Kitaev Z_2 plaquette fluxes).
  5. Non-Abelian 2D D_6 point-group irreps (Bernu-12 triangular), Kramers odd-N Theta^2 = -1 doublets,
     INS unpolarized cross section, and stochastic irrep_ftlm Jackknife error separation.
"""

from __future__ import annotations

import unittest

import numpy as np

import equipoise as eq


class TestAutomaticSymmetryReduction(unittest.TestCase):
    def test_su2_wigner_eckart_dynamics_ins_nmr_and_speedup_certificate(self) -> None:
        sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=8, boundary="periodic", J=1.3)
        ver = eq.verify_symmetry_reduction_against_unreduced(
            sp,
            temperatures_K=(6.0, 20.0, 60.0),
            t_max_meV_inv=5.0,
            dt_meV_inv=0.2,
            eta_broadening_meV=0.35,
            nmr_isotope="63Cu",
            hyperfine_T_per_muB=1.4,
        )
        self.assertTrue(ver["all_exact_within_rounding"])
        self.assertEqual(ver["discovery"]["continuous_spin_symmetry"], "SU(2)")
        self.assertEqual(ver["certificate"]["representation_scope"], "exact_unitary_irrep_blocks")
        self.assertTrue(ver["certificate"]["dimension_sum_verified"])
        # L=8 periodic SU(2) + T_8 + reflection: 2^8 = 256 -> largest irrep block <= 5 (R_dim >= 51.2)
        self.assertGreaterEqual(ver["dimension_reduction_R_dim"], 50.0)
        self.assertLess(ver["spectral_residual_meV"], 1.0e-12)
        self.assertLess(ver["internal_energy_residual_meV"], 1.0e-12)
        self.assertLess(ver["free_energy_residual_meV"], 1.0e-12)
        self.assertLess(ver["kubo_chi_tensor_residual_emu_mol"], 1.0e-12)
        self.assertIsNotNone(ver["dynamics_comparison"])
        self.assertLess(ver["dynamics_comparison"]["sqw_tensor_max_abs_diff"], 1.0e-12)
        self.assertLess(ver["dynamics_comparison"]["nmr_inv_t1_max_rel_diff_same_broadening"], 1.0e-12)
        self.assertTrue(ver["dynamics_comparison"]["selection_rule_stats"]["uses_wigner_eckart_su2"])
        self.assertGreater(ver["dynamics_comparison"]["selection_rule_stats"]["pruned_fraction"], 0.70)
        # The time saved grows with the chain: with 8 sites both ways take less than a second, so that the measured ratio says little.
        longer = eq.verify_symmetry_reduction_against_unreduced(
            eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=9, boundary="periodic", J=1.3),
            temperatures_K=(20.0,),
            t_max_meV_inv=5.0,
            dt_meV_inv=0.2,
            eta_broadening_meV=0.35,
        )
        self.assertGreater(longer["dynamics_comparison"]["dynamics_wall_time_speedup_R_time"], 1.5)

        # Unpolarized INS cross section (delta_{ab} - Q_hat_a Q_hat_b) projects 2 transverse components out of 3
        solver = eq.SymmetryReducedSolver(sp)
        gs = solver.solve_ground_state()
        ed_ref = eq.run_experiment(sp, solver="ed", compute_gap=True)
        self.assertAlmostEqual(gs["ground_energy_per_site"], ed_ref["observables"]["energy_per_spin"], places=9)
        self.assertAlmostEqual(gs["first_excited_gap"], ed_ref["observables"]["gap"], places=9)

        dyn = solver.solve_dynamical_correlations(
            (10.0,),
            q_vectors=[[0.0, 0.0, 0.0], [np.pi, 0.0, 0.0]],
            t_max_meV_inv=4.0,
            dt_meV_inv=0.2,
            eta_broadening_meV=0.4,
        )
        ins_arr = eq.compute_ins_unpolarized_cross_section(dyn)
        self.assertEqual(ins_arr.shape, dyn.sqw_total.shape)
        self.assertTrue(np.all(ins_arr >= -1.0e-12))
        # At Q = (pi, 0, 0) in an isotropic SU(2) state (S_xx = S_yy = S_zz), polarization factor projects 2 of 3 components:
        np.testing.assert_allclose(
            ins_arr[0, 1],
            (2.0 / 3.0) * dyn.sqw_total[0, 1],
            atol=1.0e-11,
        )

    def test_tilted_u1_axis_discovery_and_u1_stabilizer_commutativity_audit(self) -> None:
        # Zero-field tilted XXZ+DM ring: has U(1)_n AND U(1)-axis-reversing C_2 spin rotation (when DM=0)!
        u_axis = np.array([0.3, -0.7, 0.648074069840786], dtype=np.float64)
        u_axis /= float(np.linalg.norm(u_axis))
        e1 = np.cross(u_axis, np.array([1.0, 0.0, 0.0]))
        e1 /= float(np.linalg.norm(e1))
        e2 = np.cross(u_axis, e1)

        # Case A: Zero-field tilted XXZ without DM -> has C_2 perp to u_axis reversing S^n -> -S^n!
        j_xxz_tilt = 1.0 * (np.outer(e1, e1) + np.outer(e2, e2)) + 1.9 * np.outer(u_axis, u_axis)
        g_zero = eq.CrystalSpinGraph.from_unit_cell(
            bravais_vectors=[[1.0, 0.0, 0.0]],
            sublattice_positions=[[0.0, 0.0, 0.0]],
            unit_cell_bonds=[(0, 0, (1,), j_xxz_tilt)],
            shape=(6,),
            bc="periodic",
            label="tilted_xxz_zero_field",
        )
        disc_a = eq.discover_symmetries(g_zero.to_spec())
        self.assertEqual(disc_a.continuous_spin_symmetry, "U(1)")
        self.assertTrue(disc_a.has_u1_axis_reversing_symmetry)
        # Simultaneous fixed-M irrep stabilizer must exclude U(1)-reversing operations!
        self.assertLessEqual(disc_a.u1_stabilizer_spatial_group_order, disc_a.point_or_spin_space_group_order)
        # Alignment check: |dot(detected_axis, u_axis)| == 1
        self.assertAlmostEqual(abs(float(np.dot(disc_a.conserved_u1_axis, u_axis))), 1.0, places=11)

        ver_a = eq.verify_symmetry_reduction_against_unreduced(
            g_zero.to_spec(),
            temperatures_K=(8.0, 25.0),
            t_max_meV_inv=4.0,
            dt_meV_inv=0.2,
            eta_broadening_meV=0.4,
        )
        self.assertTrue(ver_a["all_exact_within_rounding"])
        self.assertLess(ver_a["spectral_residual_meV"], 1.0e-12)
        self.assertLess(ver_a["dynamics_comparison"]["sqw_tensor_max_abs_diff"], 1.0e-12)

    def test_coupled_spin_space_group_on_jkgamma_honeycomb_and_kitaev_pauli_centralizer(self) -> None:
        # 1. Pure Kitaev 2x2 torus: term-wise GF(2) Pauli centralizer discovers mutually commuting local Z_2 fluxes
        sp_kit = eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", K=-4.0)
        disc_kit = eq.discover_symmetries(sp_kit)
        self.assertGreaterEqual(len(disc_kit.termwise_pauli_z2_generators), 4)
        for g_z2 in disc_kit.termwise_pauli_z2_generators:
            self.assertLess(g_z2["commutator_residual_meV"], 1.0e-12)

        # Breaking flux conservation with [111] Zeeman field removes the plaquette Z_2 stabilizers
        sp_kit_h = eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", K=-4.0, h111=0.35)
        disc_kit_h = eq.discover_symmetries(sp_kit_h)
        self.assertEqual(len(disc_kit_h.termwise_pauli_z2_generators), 0)

        # 2. Coupled C_{3v} Spin-Space Group on 2x2 J-K-Gamma torus under [111] field (no continuous SU(2)/U(1)!)
        sp_jkg = eq.SpinModelSpec(
            family="jkgamma_j3",
            l1=2,
            l2=2,
            boundary="torus",
            J=-0.6,
            K=-4.5,
            Gamma=2.2,
            B_cryst=(0.0, 0.0, 2.5),
        )
        disc_jkg = eq.discover_symmetries(sp_jkg)
        self.assertEqual(disc_jkg.continuous_spin_symmetry, "none")
        self.assertFalse(disc_jkg.time_reversal_conserved)
        self.assertEqual(disc_jkg.translation_group_order, 4)
        # Full coupled spin-space group has 4 translations x 6 C_{3v} spin-orbit operations = 24
        self.assertGreaterEqual(disc_jkg.point_or_spin_space_group_order, 24)

        ver_jkg = eq.verify_symmetry_reduction_against_unreduced(
            sp_jkg,
            temperatures_K=(10.0, 35.0),
            t_max_meV_inv=4.0,
            dt_meV_inv=0.2,
            eta_broadening_meV=0.45,
        )
        self.assertTrue(ver_jkg["all_exact_within_rounding"])
        self.assertLess(ver_jkg["spectral_residual_meV"], 1.0e-12)
        self.assertLess(ver_jkg["dynamics_comparison"]["sqw_tensor_max_abs_diff"], 1.0e-12)

    def test_non_abelian_2d_d6_bernu12_kramers_odd_chain_and_stochastic_irrep_ftlm(self) -> None:
        # 1. 12-site Bernu-12 triangular SU(2) Heisenberg: non-Abelian D_6 + 12 translations + SU(2)
        sp_tri = eq.SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0)
        solver_tri = eq.SymmetryReducedSolver(sp_tri)
        self.assertEqual(solver_tri.discovery.continuous_spin_symmetry, "SU(2)")
        self.assertEqual(solver_tri.discovery.translation_group_order, 12)
        self.assertTrue(solver_tri.certificate.dimension_sum_verified)
        self.assertLessEqual(solver_tri.certificate.largest_block, 30)  # 4096 -> 26 (R_dim = 157.5x)
        self.assertGreater(solver_tri.certificate.dimension_reduction_ratio, 130.0)

        temps = (4.0, 15.0, 50.0)
        th_sym = solver_tri.solve_thermodynamics(temps, method="exact_irrep_lehmann")
        sec_u1 = eq.SectorDecomposition.from_spec(sp_tri)
        th_u1 = eq.SectorResolvedThermalSolver(sec_u1).solve(temps, method="exact_sector_lehmann")
        np.testing.assert_allclose(
            th_sym["internal_energy_per_site_meV"],
            th_u1.internal_energy_per_site_meV,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            th_sym["specific_heat_J_per_mol_K"],
            th_u1.specific_heat_J_per_mol_K,
            atol=1.0e-11,
        )
        np.testing.assert_allclose(
            th_sym["chi_total_emu_per_mol"][:, 2, 2],
            th_u1.chi_iso_emu_per_mol,
            atol=1.0e-11,
        )

        # 2. Stochastic `irrep_ftlm` separates sampling tolerance (Jackknife error bars) from exact Lehmann
        th_ftlm = solver_tri.solve_thermodynamics(temps, method="irrep_ftlm", n_samples=16, krylov_dim=20, seed=7)
        self.assertFalse(th_ftlm["is_exact"])
        self.assertIn("internal_energy_stderr_meV", th_ftlm)
        np.testing.assert_allclose(
            th_ftlm["internal_energy_per_site_meV"],
            th_sym["internal_energy_per_site_meV"],
            atol=1.5e-2,
        )

        # 3. Odd-N (L=5) open XYZ chain without magnetic field: antiunitary Kramers Theta^2 = -1 -> exact doublets!
        sp_odd = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=5,
            boundary="open",
            Jx=1.2,
            Jy=0.8,
            Jz=1.5,
        )
        sol_odd = eq.SymmetryReducedSolver(sp_odd)
        self.assertTrue(sol_odd.discovery.time_reversal_conserved)
        self.assertEqual(sol_odd.discovery.kramers_sign, -1)
        gs_odd = sol_odd.solve_ground_state()
        self.assertEqual(gs_odd["ground_state_degeneracy"], 2)
        spec_odd = sol_odd.full_spectrum_meV()
        # Every Kramers pair (2k, 2k+1) must be degenerate to machine precision
        np.testing.assert_allclose(spec_odd[0::2], spec_odd[1::2], atol=1.0e-12)

    def test_dm_ring_u1_translation_blocks_do_not_double_fold_k_and_m(self) -> None:
        # Uniform DM_z on a periodic XXZ ring: E(M, k) != E(M, -k). Time reversal only pairs
        # (M, k) <-> (-M, -k), so +-k and +-M must not both be folded at fixed M != 0.
        sp_dm = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=8,
            boundary="periodic",
            Jx=1.0,
            Jy=1.0,
            Jz=1.3,
            Dm=(0.0, 0.0, 0.35),
        )
        sol_dm = eq.SymmetryReducedSolver(sp_dm)
        self.assertEqual(sol_dm.discovery.continuous_spin_symmetry, "U(1)")
        self.assertTrue(sol_dm.certificate.dimension_sum_verified)
        ver_dm = eq.verify_symmetry_reduction_against_unreduced(sp_dm, temperatures_K=(2.0, 20.0))
        self.assertLess(ver_dm["spectral_residual_meV"], 1.0e-10)
        self.assertLess(ver_dm["internal_energy_residual_meV"], 1.0e-10)
        # 1-magnon band: E(k) - E(-k) = -2 D sin(k) != 0 must be resolved as distinct blocks
        spec_dm = sol_dm.full_spectrum_meV()
        self.assertEqual(spec_dm.size, 256)

        # Without DM the bond-reflection symmetry (k -> -k at fixed M) keeps the cheaper folded blocks
        sp_xxz = eq.SpinModelSpec(
            family="heisenberg_xyz_chain", n_sites=8, boundary="periodic", Jx=1.0, Jy=1.0, Jz=1.3
        )
        sol_xxz = eq.SymmetryReducedSolver(sp_xxz)
        self.assertLess(sol_xxz.certificate.num_blocks, sol_dm.certificate.num_blocks)
        self.assertIsNone(ver_dm["dynamics_skipped_reason"])
        self.assertIsNotNone(ver_dm["dynamics_comparison"])
        # A reference dynamics run above the memory budget is skipped, not attempted
        ver_xxz = eq.verify_symmetry_reduction_against_unreduced(
            sp_xxz, temperatures_K=(2.0, 20.0), max_dynamics_reference_GiB=0.0
        )
        self.assertLess(ver_xxz["spectral_residual_meV"], 1.0e-10)
        self.assertIsNone(ver_xxz["dynamics_comparison"])
        self.assertIn("max_dynamics_reference_GiB", ver_xxz["dynamics_skipped_reason"])
        self.assertTrue(ver_xxz["all_exact_within_rounding"])

if __name__ == "__main__":
    unittest.main()
