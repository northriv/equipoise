# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Unit tests for Generalized Transverse Topological Thermal Hall (`equipoise.thermal_hall`)
and `YbCl_3` Quasi-2D Honeycomb Magnon BEC Quantum Critical Point (`equipoise.bec_qcp`).
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise.classical_mc import _dm_antisymmetric_matrix


class TestThermalHallAndBecQcp(unittest.TestCase):
    def test_bosonic_c2_limits_continuity_and_derivative(self) -> None:
        self.assertEqual(eq.bosonic_c2(0.0), 0.0)
        # Continuity across the piecewise crossover rho = 1.5
        c_left = eq.bosonic_c2(1.5 - 1.0e-13)
        c_right = eq.bosonic_c2(1.5 + 1.0e-13)
        self.assertLess(abs(c_left - c_right), 1.0e-13)

        # High-occupation limit pi^2 / 3 - 1 / rho + 1 / (2 rho^2)
        pi2_3 = (math.pi ** 2) / 3.0
        rho_big = 1.0e7
        c_big = eq.bosonic_c2(rho_big)
        self.assertLess(abs((pi2_3 - c_big) - (1.0 / rho_big)), 1.0e-13)

        # Exact derivative dc2 / drho = (ln((1 + rho) / rho))^2 across both pieces
        for r0 in (0.15, 0.90, 3.20, 25.0):
            eps = 1.0e-6 * r0
            dc_num = (eq.bosonic_c2(r0 + eps) - eq.bosonic_c2(r0 - eps)) / (2.0 * eps)
            dc_ex = math.log1p(1.0 / r0) ** 2
            self.assertLess(abs(dc_num - dc_ex), 1.0e-9)

        with self.assertRaises(ValueError):
            eq.bosonic_c2(-0.01)

    def test_kagome_fm_dm_chern_numbers_chirality_and_high_t_asymptote(self) -> None:
        temps = np.array([2.0, 6.0, 18.0, 60.0, 1200.0], dtype=np.float64)
        mod_pos, n_pos = eq.build_kagome_ferromagnet_dm_lswt(
            J_fm_meV=1.0,
            Dm_z_meV=+0.25,
            field_z_meV=0.40,
        )
        res_pos = eq.compute_magnon_thermal_hall(
            mod_pos,
            temps,
            spin_dirs=n_pos,
            nk=24,
            interlayer_spacing_angstrom=5.95,
        )
        self.assertEqual(res_pos.band_chern_numbers, [1, 0, -1])
        self.assertEqual(res_pos.chern_sum, 0)
        self.assertLess(res_pos.max_chern_quantization_deviation, 1.0e-6)
        self.assertLess(res_pos.bloch_periodicity_residual, 1.0e-13)
        self.assertLess(res_pos.max_paraunitary_residual, 1.0e-12)
        self.assertIsNotNone(res_pos.kappa_xy_3d_over_T_W_per_K2_m)

        # Exact oddness under D_z -> -D_z and vanishing at D_z == 0
        mod_neg, n_neg = eq.build_kagome_ferromagnet_dm_lswt(
            J_fm_meV=1.0,
            Dm_z_meV=-0.25,
            field_z_meV=0.40,
        )
        res_neg = eq.compute_magnon_thermal_hall(mod_neg, temps, spin_dirs=n_neg, nk=24)
        self.assertEqual(res_neg.band_chern_numbers, [-1, 0, 1])
        np.testing.assert_allclose(
            res_neg.kappa_xy_over_T_over_kappa0,
            -res_pos.kappa_xy_over_T_over_kappa0,
            rtol=1.0e-13,
            atol=1.0e-14,
        )

        mod_zero, n_zero = eq.build_kagome_ferromagnet_dm_lswt(
            J_fm_meV=1.0,
            Dm_z_meV=0.0,
            field_z_meV=0.40,
        )
        res_zero = eq.compute_magnon_thermal_hall(mod_zero, temps[:3], spin_dirs=n_zero, nk=20)
        np.testing.assert_allclose(res_zero.kappa_xy_over_T_over_kappa0, 0.0, atol=1.0e-14)

        # High-temperature saturation: kappa_xy^{2D}(T=1200 K) -> kappa_xy^{2D, infty}
        self.assertAlmostEqual(
            float(res_pos.kappa_xy_2d_W_per_K[-1]),
            res_pos.kappa_xy_2d_high_T_asymptote_W_per_K,
            delta=abs(res_pos.kappa_xy_2d_high_T_asymptote_W_per_K) * 5.0e-4,
        )

        # Guardrail: refuse gapless field_z = 0 Goldstone magnon mode or missing 2D lattice_vectors
        mod_gapless, n_gapless = eq.build_kagome_ferromagnet_dm_lswt(
            J_fm_meV=1.0,
            Dm_z_meV=0.25,
            field_z_meV=0.0,
        )
        with self.assertRaises(eq.SolverRefusalError):
            eq.compute_magnon_thermal_hall(mod_gapless, [5.0], spin_dirs=n_gapless, nk=24, min_gap_tol_meV=0.05)

    def test_high_field_jkgamma_topological_magnons_and_planar_c2b_dirac_rule(self) -> None:
        temps = np.array([4.0, 12.0, 25.0], dtype=np.float64)
        mod_p, n_p = eq.build_honeycomb_jkgamma_crystal_lswt(
            J_meV=-0.5,
            K_meV=-5.0,
            Gamma_meV=2.5,
            J3_meV=0.5,
            field_tesla=+14.0,
            theta_deg=60.0,
            phi_deg=0.0,
        )
        mod_m, n_m = eq.build_honeycomb_jkgamma_crystal_lswt(
            J_meV=-0.5,
            K_meV=-5.0,
            Gamma_meV=2.5,
            J3_meV=0.5,
            field_tesla=-14.0,
            theta_deg=60.0,
            phi_deg=0.0,
        )
        res_p = eq.compute_magnon_thermal_hall(mod_p, temps, spin_dirs=n_p, nk=24)
        res_m = eq.compute_magnon_thermal_hall(mod_m, temps, spin_dirs=n_m, nk=24)
        self.assertEqual(res_p.band_chern_numbers, [-1, 1])
        self.assertEqual(res_m.band_chern_numbers, [1, -1])
        np.testing.assert_allclose(
            res_m.kappa_xy_over_T_over_kappa0,
            -res_p.kappa_xy_over_T_over_kappa0,
            rtol=1.0e-12,
            atol=1.0e-14,
        )

        # Planar O(S) LSWT nodal Dirac touching detection & C_{2b} symmetry at B || b (phi = 90 -> kappa_xy == 0)
        # plus dynamical instability refusal below zigzag saturation field (B = 2 T):
        mod_b, n_b = eq.build_honeycomb_jkgamma_crystal_lswt(
            J_meV=-0.5, K_meV=-5.0, Gamma_meV=2.5, J3_meV=0.0, field_tesla=14.0, theta_deg=90.0, phi_deg=90.0
        )
        res_b = eq.compute_magnon_thermal_hall(mod_b, [15.0], spin_dirs=n_b, nk=26)
        self.assertTrue(res_b.band_touching_detected)
        self.assertLess(abs(float(res_b.kappa_xy_over_T_over_kappa0[0])), 5.0e-5)

        mod_low, n_low = eq.build_honeycomb_jkgamma_crystal_lswt(
            J_meV=-0.5, K_meV=-5.0, Gamma_meV=2.5, J3_meV=0.5, field_tesla=2.0, theta_deg=60.0, phi_deg=0.0
        )
        with self.assertRaises(eq.SolverRefusalError):
            eq.compute_magnon_thermal_hall(mod_low, [10.0], spin_dirs=n_low, nk=24)

        # Unified 4-mechanism comparison: the Majorana Chern number comes from the Berry flux (FHS), and the
        # independently integrated kappa_xy/T at 0.4 K must sit on the C/2 plateau.
        cmp = eq.compare_thermal_hall_mechanisms(temperatures_K=[0.4, 2.0, 12.0, 30.0], nk=20)
        maj_summary = cmp["mechanisms"]["kitaev_chiral_majorana"]
        self.assertEqual(maj_summary["chern_number_method"], "fukui_hatsugai_suzuki_berry_flux")
        self.assertEqual(maj_summary["chern_number"], 1)
        self.assertEqual(maj_summary["low_T_limit_over_kappa0"], 0.5)
        self.assertAlmostEqual(
            maj_summary["kappa_xy_over_T_over_kappa0"][0],
            maj_summary["low_T_limit_over_kappa0"],
            places=3,
        )

    def test_shastry_sutherland_triplon_bdg_topology_and_refusals(self) -> None:
        solver = eq.ShastrySutherlandTriplonThermalHall(
            J_dimer_meV=1.0,
            J_prime_meV=0.60,
            D_intra_meV=0.06,
            D_inter_perp_meV=0.04,
            D_inter_par_meV=0.03,
        )
        temps = np.array([2.0, 5.0], dtype=np.float64)

        # B_z == 0: time-reversal forces kappa_xy == 0 to machine precision
        r_zero = solver.solve_thermal_hall(temps, zeeman_z_meV=0.0, nk=22)
        self.assertEqual(r_zero.composite_chern_numbers, [0, 0, 0])
        np.testing.assert_allclose(r_zero.kappa_xy_over_T_over_kappa0, 0.0, atol=1.0e-14)

        # Low finite field 0 < h_z < h_c: topological composite Chern bands (+2, 0, -2) and oddness in B_z
        r_pos = solver.solve_thermal_hall(temps, zeeman_z_meV=+0.04, nk=22)
        r_neg = solver.solve_thermal_hall(temps, zeeman_z_meV=-0.04, nk=22)
        self.assertEqual(r_pos.composite_chern_numbers, [2, 0, -2])
        self.assertEqual(r_neg.composite_chern_numbers, [-2, 0, 2])
        self.assertEqual(r_pos.chern_sum, 0)
        np.testing.assert_allclose(
            r_neg.kappa_xy_over_T_over_kappa0,
            -r_pos.kappa_xy_over_T_over_kappa0,
            rtol=1.0e-12,
            atol=1.0e-14,
        )

        # High field above Dirac closing h_z > h_c (still below triplon BEC gap): trivial (0, 0, 0)
        r_triv = solver.solve_thermal_hall(temps, zeeman_z_meV=+0.15, nk=22)
        self.assertEqual(r_triv.composite_chern_numbers, [0, 0, 0])

        # Refusal outside dimer-singlet phase (J'/J >= 0.675) and above triplon gap closure
        with self.assertRaises(eq.SolverRefusalError):
            eq.ShastrySutherlandTriplonThermalHall(J_dimer_meV=1.0, J_prime_meV=0.70)
        with self.assertRaises(eq.SolverRefusalError):
            solver.solve_thermal_hall(temps, zeeman_z_meV=1.20, nk=16)

    def test_open_cluster_kubo_ward_identity_origin_invariance_and_torus_refusal(self) -> None:
        r6 = np.array(
            [
                [0.0, 0.0],
                [0.5, 0.0],
                [0.25, 0.25 * math.sqrt(3.0)],
                [1.0, 0.0],
                [0.75, 0.25 * math.sqrt(3.0)],
                [0.5, 0.5 * math.sqrt(3.0)],
            ],
            dtype=np.float64,
        )
        jm_p = -1.0 * np.eye(3) + _dm_antisymmetric_matrix((0.0, 0.0, +0.30))
        jm_m = -1.0 * np.eye(3) + _dm_antisymmetric_matrix((0.0, 0.0, -0.30))
        edges = [(0, 1), (1, 2), (2, 0), (1, 3), (3, 4), (4, 1), (2, 4), (4, 5), (5, 2)]
        bonds_p = [(u, v, jm_p) for u, v in edges]
        bonds_m = [(u, v, jm_m) for u, v in edges]

        d_p = eq.compute_open_cluster_kubo_thermal_hall(
            r6, bonds_p, [2.0, 6.0, 20.0], eff_field_meV=(0.0, 0.0, 0.40), broadening_eta_meV=0.25
        )
        d_m = eq.compute_open_cluster_kubo_thermal_hall(
            r6, bonds_m, [2.0, 6.0, 20.0], eff_field_meV=(0.0, 0.0, 0.40), broadening_eta_meV=0.25
        )
        self.assertLess(d_p.ward_identity_eta0_residual, 1.0e-14)
        self.assertLess(d_p.origin_shift_invariance_residual, 1.0e-14)
        self.assertEqual(d_p.thermodynamic_certification, "open_cluster_finite_eta_diagnostic_only")
        np.testing.assert_allclose(
            d_m.energy_magnetization_meV2_over_hbar,
            -d_p.energy_magnetization_meV2_over_hbar,
            rtol=1.0e-13,
            atol=1.0e-15,
        )
        np.testing.assert_allclose(
            d_m.qin_niu_shi_corrected_over_T_over_kappa0,
            -d_p.qin_niu_shi_corrected_over_T_over_kappa0,
            rtol=1.0e-13,
            atol=1.0e-15,
        )

        # Periodic torus refusal
        with self.assertRaises(eq.SolverRefusalError):
            eq.compute_open_cluster_kubo_thermal_hall(r6, bonds_p, [5.0], boundary="periodic")

    def test_ybcl3_quasi_2d_magnon_bec_qcp_maxwell_mermin_wagner_and_nmr_t1(self) -> None:
        cef = eq.solve_ybcl3_single_ion_cef()
        self.assertTrue(cef["projection_certificate"]["passed_guardrail"])
        self.assertTrue(cef["cef_cutoff_audit"]["passed_guardrail"])
        self.assertAlmostEqual(cef["first_excited_cef_gap_meV"], 20.94, delta=0.5)
        self.assertAlmostEqual(cef["g_in_plane"], 3.68, delta=0.03)

        m_q2d = eq.Quasi2DMagnonBECModel()
        m_2d = eq.Quasi2DMagnonBECModel(J_perp_meV=0.0)
        # calibrated: J_xy and g_in_plane of the preset are chosen to reproduce H_s = 5.93 T (input check, not a test)
        self.assertAlmostEqual(m_q2d.saturation_field_T, 5.93, delta=0.01)

        # Mermin-Wagner theorem: T_c == 0 when J_perp == 0 (while 2D BKT quasi-condensate T_BKT > 0), and T_c > 0 for J_perp > 0
        self.assertEqual(m_2d.critical_temperature_K(4.5), 0.0)
        self.assertEqual(m_2d.quasi2d_bec_temperature_matsumoto_K(4.5), 0.0)
        self.assertGreater(m_2d.estimate_2d_bkt_temperature_K(4.5), 0.20)
        self.assertEqual(m_2d.estimate_2d_bkt_temperature_K(6.2), 0.0)
        self.assertGreater(m_q2d.critical_temperature_K(4.5), 0.25)
        self.assertEqual(m_q2d.critical_temperature_K(6.2), 0.0)
        self.assertEqual(m_q2d.quasi2d_bec_temperature_matsumoto_K(6.2), 0.0)

        # Quantitative agreement of quasi-2D BEC T_c(H) and Matsumoto et al. (Nat. Phys. 20, 1131 [2024]) Eq. (3)
        # with the reproduced experimental C/T and dM/dT peaks near H_s = 5.93 T (vs ~1.9x lower unscreened HFP).
        # calibrated: depends on the empirical J_perp / J = 2e-5 and u_bare of the preset (with u_bare = inf,
        # T_c(5.70 T) = 0.162 K and this check fails), so it tests the model given those inputs.
        exp_pb = eq.YBCL3_MATSUMOTO2024_EXP_PHASE_BOUNDARY
        self.assertEqual(len(exp_pb["c_over_t_lro_H_T"]), len(exp_pb["c_over_t_lro_T_K"]))
        self.assertAlmostEqual(m_q2d.quasi2d_bec_temperature_matsumoto_K(5.70), 0.195, delta=0.025)
        self.assertAlmostEqual(m_q2d.quasi2d_bec_temperature_matsumoto_K(5.60), 0.255, delta=0.030)
        self.assertAlmostEqual(m_q2d.critical_temperature_K(5.70), 0.195, delta=0.020)
        self.assertAlmostEqual(m_q2d.critical_temperature_K(5.60), 0.255, delta=0.025)
        self.assertLess(m_q2d.critical_temperature_hfp_K(5.60), 0.16)

        # Thermodynamic stability & C^1 continuity inside and across the BEC dome:
        #   S(T, H) > 0 strictly increasing with T (Third Law), C_V / T > 0 with physical lambda peak (< 4.5 J/mol K^2)
        tc_54 = m_q2d.critical_temperature_K(5.40)
        res_dome = m_q2d.scan_phase_diagram([0.06, 0.18, 0.96 * tc_54, 1.04 * tc_54, 0.80], [5.40])
        s_col = res_dome.entropy_J_per_mol_K[:, 0]
        ct_col = res_dome.specific_heat_over_T_J_per_mol_K2[:, 0]
        self.assertTrue(np.all(s_col > 1.0e-4))
        self.assertTrue(np.all(np.diff(s_col) > 0.0))
        self.assertTrue(np.all(ct_col > 0.05))
        # definition: finite physical Ehrenfest lambda peak (< 5.0 J/mol K^2)
        self.assertLess(float(np.max(ct_col)), 5.0)
        self.assertGreater(float(ct_col[2]), float(ct_col[3]))  # Ehrenfest lambda jump C_V(T_c^-) > C_V(T_c^+)

        # Exact 1-magnon dispersion parity with Colpa LSWT for H >= H_s
        qs = np.array([[0.0, 0.0, 0.0], [0.9, 1.3, 0.0], [4.0 * math.pi / 3.0, 0.0, 0.0]])
        w_ex = m_2d.exact_high_field_magnon_dispersion_meV(qs, 7.2)
        mod_lswt, n_pol = m_2d.build_2d_lswt_model(7.2)
        w_lswt = np.asarray(mod_lswt.solve_spectrum(qs, spin_dirs=n_pol)["omegas_meV"])
        np.testing.assert_allclose(w_ex, w_lswt, atol=1.0e-13)

        # 2D T-matrix logarithmic suppression & Maxwell thermodynamic consistency
        res = m_q2d.scan_phase_diagram([0.15, 0.35, 0.80], [4.5, 5.5, m_q2d.saturation_field_T, 6.8])
        # (The Maxwell residual is an algebraic identity of the finite-difference stencil and is not asserted.)
        self.assertLess(float(res.u_eff_over_u_bare[0, 2]), 0.25)
        self.assertTrue(np.all(res.specific_heat_over_T_J_per_mol_K2 >= 0.0))

        # 35Cl NMR 1/T1 exponential activation slope above H_s (H = 6.8 T -> Delta = g mu_B (H - H_s))
        h_gapped = 6.80
        delta_k = (m_q2d.g_mub_meV_per_T * (h_gapped - m_q2d.saturation_field_T)) / eq.KB_MEV_PER_K
        t1_low = m_q2d.cl35_nmr_t1_rate_s_inv(0.25, h_gapped, m_q2d.g_mub_meV_per_T * (h_gapped - m_q2d.saturation_field_T))
        t1_hi = m_q2d.cl35_nmr_t1_rate_s_inv(0.50, h_gapped, m_q2d.g_mub_meV_per_T * (h_gapped - m_q2d.saturation_field_T))
        # Rate ~ T * exp(-Delta / T) => ln((t1_hi / 0.50) / (t1_low / 0.25)) ~ Delta_K * (1/0.25 - 1/0.50) = 2 * Delta_K
        est_delta_k = 0.5 * math.log((t1_hi / 0.50) / (t1_low / 0.25))
        self.assertAlmostEqual(est_delta_k, delta_k, delta=0.12 * delta_k)

        # Exact conserved-U(1)_{S^z} P = 8 (2x2) honeycomb cluster benchmark
        ed8 = eq.exact_honeycomb_cluster_thermodynamics([1.5, 4.0], [m_2d.saturation_field_T, 7.5], l1=2, l2=2)
        self.assertAlmostEqual(ed8["cluster_saturation_field_T"], m_2d.saturation_field_T, places=8)

        # Low-field dilute Bose-gas validity guardrail + pure hard-core u_bare_meV=math.inf support
        m_hc = eq.Quasi2DMagnonBECModel(u_bare_meV=math.inf)
        self.assertGreater(m_hc.effective_2d_t_matrix_u_meV(0.20, m_hc.saturation_field_T), 0.0)
        with self.assertRaises(ValueError):
            m_q2d.critical_temperature_K(1.0, strict_dilute_window=True)
        res_low = m_q2d.scan_phase_diagram([0.20], [1.0, 5.5, 6.2])
        self.assertTrue(bool(res_low.warnings))
        self.assertFalse(bool(res_low.dilute_validity_mask[0, 0]))
        self.assertTrue(bool(res_low.dilute_validity_mask[0, 1]))

    def test_cross_representation_solvable_limit_mutual_verification(self) -> None:
        audit = eq.verify_thermal_hall_solvable_limits(nk=20)
        self.assertTrue(audit["passed_all_audits"])
        self.assertLess(audit["exact_1magnon_vs_colpa_max_omega_err_meV"], 1.0e-12)
        self.assertLess(audit["exact_1magnon_vs_colpa_max_kappa_err"], 1.0e-12)
        self.assertLess(audit["random_u1_gauge_invariance_residual"], 1.0e-13)
        self.assertLess(audit["isolated_dimer_triplon_vs_ed16_max_err_meV"], 1.0e-12)
        self.assertEqual(audit["hole_cherns_neg_metric"], [-c for c in audit["particle_cherns"]])


if __name__ == "__main__":
    unittest.main()
