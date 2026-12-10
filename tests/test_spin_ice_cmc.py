# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise.lab import SpinModelSpec, run_experiment
from equipoise.spin_ice import PyrochloreSpinIceModel, render_lswt_spin_ice_html, scan_kagome_ice_111_field
from equipoise.stm import _cpp


class TestPyrochloreSpinIceDeterministicCMC(unittest.TestCase):
    def test_ewald_alpha_invariance_and_hertog_gingras_couplings(self) -> None:
        dy = PyrochloreSpinIceModel(lx=1, material_preset="dy2ti2o7")
        self.assertEqual(dy.n_spins, 16)
        self.assertEqual(dy.n_tet, 8)
        self.assertAlmostEqual(dy.J_nn_K, -1.24, places=10)
        self.assertAlmostEqual(dy.D_nn_K, 2.35, places=10)
        self.assertAlmostEqual(dy.J_eff_K, 1.11, places=10)

        ew_audit = dy.audit_ewald_alpha_invariance()
        self.assertTrue(ew_audit["ewald_invariant"], msg=f"Ewald alpha mismatch: {ew_audit}")
        self.assertLess(ew_audit["max_abs_diff_K"], 1.0e-11)

        # Also check non-cubic 2 x 1 x 1 supercell (N = 32) Ewald alpha invariance
        ho = PyrochloreSpinIceModel(lx=2, ly=1, lz=1, material_preset="ho2ti2o7")
        self.assertEqual(ho.n_spins, 32)
        ew2 = ho.audit_ewald_alpha_invariance()
        self.assertTrue(ew2["ewald_invariant"], msg=f"2x1x1 Ewald alpha mismatch: {ew2}")

    def test_schedule_invariant_bit_for_bit_parity_stm_sync_and_python(self) -> None:
        # Dipolar Spin Ice (Dy2Ti2O7) in weak [111] field with Ewald dipolar + short-loop + BKL + replica swaps!
        b111 = (0.15 / math.sqrt(3.0), 0.15 / math.sqrt(3.0), 0.15 / math.sqrt(3.0))
        mod = PyrochloreSpinIceModel(lx=1, material_preset="dy2ti2o7", field_tesla=b111)
        temps = [30.0, 8.0, 2.2, 0.7, 0.22]

        res_py = mod.run_cmc(
            temps,
            n_therm=60,
            n_meas=140,
            chunk_sweeps=5,
            loop_moves_per_sweep=3,
            enable_loop_updates=True,
            enable_bkl_low_t=True,
            use_cpp=False,
            seed=20261210,
        )
        self.assertEqual(res_py["backend"], "python_deterministic_spin_ice_cmc")

        if _cpp is not None and hasattr(_cpp, "run_spin_ice_cmc"):
            res_stm = mod.run_cmc(
                temps,
                n_therm=60,
                n_meas=140,
                chunk_sweeps=5,
                loop_moves_per_sweep=3,
                enable_loop_updates=True,
                enable_bkl_low_t=True,
                use_stm_wavefront=True,
                use_cpp=True,
                seed=20261210,
            )
            res_sync = mod.run_cmc(
                temps,
                n_therm=60,
                n_meas=140,
                chunk_sweeps=5,
                loop_moves_per_sweep=3,
                enable_loop_updates=True,
                enable_bkl_low_t=True,
                use_stm_wavefront=False,
                use_cpp=True,
                seed=20261210,
            )
            self.assertEqual(res_stm["backend"], "cpp20_kamestm_causal_wavefront_spin_ice_cmc")
            self.assertGreater(res_stm["stm_commits"], 0)

            # Exact bit-for-bit integer & floating-point parity between kamestm causal wavefront and sync C++!
            self.assertEqual(res_stm["total_single_flips"], res_sync["total_single_flips"])
            self.assertEqual(res_stm["total_bkl_jumps"], res_sync["total_bkl_jumps"])
            self.assertEqual(res_stm["total_loop_attempts"], res_sync["total_loop_attempts"])
            self.assertEqual(res_stm["total_loop_accepts"], res_sync["total_loop_accepts"])
            self.assertEqual(res_stm["final_low_T_sigma"], res_sync["final_low_T_sigma"])
            np.testing.assert_allclose(res_stm["energy_per_spin_K"], res_sync["energy_per_spin_K"], atol=1.0e-14, rtol=0.0)
            np.testing.assert_allclose(
                res_stm["specific_heat_per_spin_kB"], res_sync["specific_heat_per_spin_kB"], atol=1.0e-13, rtol=0.0
            )

            # And exact trajectory parity with pure Python!
            self.assertEqual(res_stm["total_single_flips"], res_py["total_single_flips"])
            self.assertEqual(res_stm["total_bkl_jumps"], res_py["total_bkl_jumps"])
            self.assertEqual(res_stm["total_loop_accepts"], res_py["total_loop_accepts"])
            self.assertEqual(res_stm["final_low_T_sigma"], res_py["final_low_T_sigma"])
            np.testing.assert_allclose(res_stm["energy_per_spin_K"], res_py["energy_per_spin_K"], atol=1.0e-13)

    def test_exact_2pow16_partition_function_parity_dipolar_and_nn_spin_ice(self) -> None:
        # 1. Nearest-Neighbor Spin Ice on 1x1x1 cubic cell (N = 16, 2^16 = 65,536 states)
        nn_mod = PyrochloreSpinIceModel(lx=1, material_preset="nn_spin_ice")
        t_grid = np.geomspace(50.0, 0.25, 18)
        ex_nn = nn_mod.exact_partition_function_thermodynamics(t_grid)
        # Every ice-rule ground state on 1x1x1 NN spin ice has energy -J_nn = -1.0 K per spin
        self.assertAlmostEqual(ex_nn["ground_energy_per_spin_K"], -1.0, places=12)
        self.assertEqual(ex_nn["ground_state_degeneracy"], 90)

        cmc_nn = nn_mod.run_cmc(
            t_grid,
            n_therm=500,
            n_meas=2500,
            chunk_sweeps=10,
            loop_moves_per_sweep=4,
            seed=137,
        )
        np.testing.assert_allclose(cmc_nn["energy_per_spin_K"], ex_nn["energy_per_spin_K"], atol=0.025)
        np.testing.assert_allclose(cmc_nn["ice_rule_fraction"], ex_nn["ice_rule_fraction"], atol=0.025)
        # Integrated Ramirez entropy from high-T matches exact Gibbs residual entropy (ln Omega_0) / N!
        self.assertAlmostEqual(
            cmc_nn["low_T_residual_entropy_kB"],
            ex_nn["exact_residual_entropy_per_spin_kB"],
            delta=0.02,
        )

        # 2. Dipolar Spin Ice (Dy2Ti2O7) exact 2^16 partition function parity (verifying loop detailed balance with D > 0!)
        dy_mod = PyrochloreSpinIceModel(lx=1, material_preset="dy2ti2o7")
        t_dy = np.geomspace(45.0, 0.35, 16)
        ex_dy = dy_mod.exact_partition_function_thermodynamics(t_dy)
        cmc_dy = dy_mod.run_cmc(
            t_dy,
            n_therm=600,
            n_meas=3000,
            chunk_sweeps=10,
            loop_moves_per_sweep=5,
            seed=31415,
        )
        np.testing.assert_allclose(cmc_dy["energy_per_spin_K"], ex_dy["energy_per_spin_K"], atol=0.035)
        np.testing.assert_allclose(cmc_dy["single_monopole_density"], ex_dy["single_monopole_density"], atol=0.025)

    def test_pauling_entropy_loop_ergodicity_kagome_ice_and_pinch_points(self) -> None:
        # 2x2x2 cubic supercell (N = 128 spins, 64 tetrahedra): Pauling entropy -> (1/2) ln(3/2) = 0.20273 k_B
        # and sharp pinch-point contrast at Q = (0, 0, 2) in the [h, h, l] plane!
        mod128 = PyrochloreSpinIceModel(lx=2, material_preset="nn_spin_ice")
        t_ladder = np.geomspace(55.0, 0.20, 22)
        res128 = mod128.run_cmc(
            t_ladder,
            n_therm=300,
            n_meas=900,
            chunk_sweeps=10,
            loop_moves_per_sweep=6,
            record_low_t_corr=True,
            seed=777,
        )
        self.assertGreater(res128["ice_rule_fraction"][-1], 0.998)
        self.assertGreater(res128["total_loop_accepts"], 500)
        self.assertGreater(res128["total_bkl_jumps"], 1000)
        self.assertAlmostEqual(res128["low_T_residual_entropy_kB"], 0.5 * math.log(1.5), delta=0.022)

        # Check [h, h, l] spin-flip neutron pinch point around (0, 0, 2):
        # Approaching (0, 0, 2) transversely along (h, h, 2) (Q perp nodal line? Wait:
        # At Q = (0, 0, 2), q_hat = (0, 0, 1), so e_sf = [1,-1,0]/sqrt(2) x (0,0,1) = (-1,-1,0)/sqrt(2) = -[1,1,0]!
        # Along (0, 0, l), div(S) = 0 => Q . S(Q) = 0 forces S_z(0, 0, l) = 0, while transverse S_{hh}(0, 0, l) is MAXIMUM!
        # Along (h, h, 2) vs (0, 0, 2 + dl), the bow-tie pinch point shows strong directional discontinuity!)
        pp = mod128.compute_hhl_pinch_point_map(
            res128["spin_corr_low_T"],
            h_range=(-0.5, 0.5),
            l_range=(1.5, 2.5),
            n_grid=5,  # h in [-0.5, -0.25, 0, 0.25, 0.5], l in [1.5, 1.75, 2.0, 2.25, 2.5]
            polarized_sf=True,
        )
        imap = np.asarray(pp["intensity"], dtype=np.float64)
        # Along (0, 0, l != 2) [ih=2, il=0 or 4] vs along (h != 0, h != 0, 2) [ih=0 or 4, il=2]: strong bow-tie anisotropy!
        along_l = 0.5 * (imap[2, 0] + imap[2, 4])
        along_hh = 0.5 * (imap[0, 2] + imap[4, 2])
        self.assertGreater(abs(along_l - along_hh), 0.35)

        # Also verify [111] Kagome-Ice 3.33 mu_B/ion plateau & HTML explorer loader + LSWT lab certificate!
        ki = scan_kagome_ice_111_field([0.45, 1.60], lx=1, material_preset="nn_spin_ice", temperature_K=0.20, n_therm=150, n_meas=450, seed=515)
        self.assertAlmostEqual(ki["points"][0]["M_111_muB_per_ion"], 10.0 / 3.0, delta=0.18)
        self.assertAlmostEqual(ki["points"][1]["M_111_muB_per_ion"], 5.0, delta=0.10)
        html_txt = render_lswt_spin_ice_html()
        self.assertIn("lswt_spin_ice_explorer.html", html_txt)

        lswt_exp = run_experiment(
            SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0, Jz=1.2, B_cubic=(0.0, 0.0, 2.0)),
            solver="lswt",
        )
        self.assertEqual(lswt_exp["certificate"]["solver_used"], "lswt")
        self.assertTrue(lswt_exp["observables"]["dynamically_stable"])


if __name__ == "__main__":
    unittest.main()
