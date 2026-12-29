# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise.lab import SpinModelSpec, run_experiment
from equipoise.spin_ice import (
    PyrochloreSpinIceModel,
    build_ewald_dipolar_field_tensor_T,
    build_pyrochlore_oxygen_sites,
    render_lswt_spin_ice_html,
    scan_kagome_ice_111_field,
    simulate_spin_ice_17o_nmr,
)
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
        self.assertIn("spin_ice_explorer.html", html_txt)

        lswt_exp = run_experiment(
            SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0, Jz=1.2, B_cubic=(0.0, 0.0, 2.0)),
            solver="lswt",
        )
        self.assertEqual(lswt_exp["certificate"]["solver_used"], "lswt")
        self.assertTrue(lswt_exp["observables"]["dynamically_stable"])

    def test_spin_ice_17o_nmr_ewald_alpha_invariance_monopole_coulomb_and_48f_quadrupolar(self) -> None:
        dy1 = PyrochloreSpinIceModel(lx=1, material_preset="dy2ti2o7")
        oxy = build_pyrochlore_oxygen_sites(dy1, x_48f=0.329)
        self.assertEqual(oxy["tet_center_positions"].shape, (8, 3))
        self.assertEqual(oxy["bridging_48f_positions"].shape, (48, 3))
        self.assertAlmostEqual(oxy["tet_center_dy_distance_angstrom"], 2.1919, delta=0.002)
        self.assertAlmostEqual(oxy["bridging_48f_dy_distance_angstrom"], 2.4900, delta=0.002)

        # Verify SO(3) orthonormality (R^T R == I_3, det(R) == +1) of all 48 C_{2v} EFG frames
        rots = oxy["bridging_48f_efg_rotations"]
        for p in range(48):
            np.testing.assert_allclose(rots[p].T @ rots[p], np.eye(3), atol=1.0e-13)
            self.assertAlmostEqual(float(np.linalg.det(rots[p])), 1.0, places=13)

        # 14-digit Ewald splitting-parameter alpha invariance for 3D dipolar internal-field tensor at both 8a/8b & 48f!
        for pos_arr in (oxy["tet_center_positions"], oxy["bridging_48f_positions"][:12]):
            f_a1 = build_ewald_dipolar_field_tensor_T(
                pos_arr, dy1.positions, dy1.easy_axes, dy1.box_lengths, alpha=2.1, lattice_a_angstrom=dy1.lattice_a_angstrom
            )
            f_a2 = build_ewald_dipolar_field_tensor_T(
                pos_arr, dy1.positions, dy1.easy_axes, dy1.box_lengths, alpha=3.3, lattice_a_angstrom=dy1.lattice_a_angstrom
            )
            self.assertLess(float(np.max(np.abs(f_a1 - f_a2))), 1.0e-12)

        # Direct open-space spherical cutoff verification of the G = 0 demagnetizing term (demag_factor = 1/3)
        # on a net-magnetized q = 0 2-in-2-out state (M != 0, where Lorentz cavity +1/3 and sphere demag -1/3 cancel!):
        from equipoise.resonance import DIPOLE_T_ANG3_PER_MUB

        sigma_q0 = np.array([1.0 if (s in (0, 1)) else -1.0 for s in dy1.sublattices], dtype=np.float64)
        pref_t = (DIPOLE_T_ANG3_PER_MUB * dy1.mu_eff_muB) / (dy1.lattice_a_angstrom ** 3)
        rcut = 14.0
        grid_1d = np.arange(-15, 16, dtype=np.float64)
        nx, ny, nz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
        shifts = np.stack([nx.reshape(-1), ny.reshape(-1), nz.reshape(-1)], axis=1)
        for p_probe in (oxy["tet_center_positions"][0], oxy["bridging_48f_positions"][0]):
            b_sphere = np.zeros(3, dtype=np.float64)
            for j in range(dy1.n_spins):
                d_vec = p_probe - (dy1.positions[j] + shifts)
                r2 = np.sum(d_vec * d_vec, axis=1)
                mask = (r2 > 1.0e-12) & (r2 <= rcut * rcut)
                dv = d_vec[mask]
                rv = np.sqrt(r2[mask])
                mu_dir = sigma_q0[j] * dy1.easy_axes[j]
                mdotr = dv @ mu_dir
                b_sphere += pref_t * np.sum(
                    (3.0 * mdotr[:, None] * dv / (rv[:, None] ** 5)) - (mu_dir[None, :] / (rv[:, None] ** 3)),
                    axis=0,
                )
            f_ew_sphere = build_ewald_dipolar_field_tensor_T(
                p_probe[None, :],
                dy1.positions,
                dy1.easy_axes,
                dy1.box_lengths,
                mu_eff_muB=dy1.mu_eff_muB,
                lattice_a_angstrom=dy1.lattice_a_angstrom,
                demag_factor=1.0 / 3.0,
            )
            np.testing.assert_allclose(f_ew_sphere[0] @ sigma_q0, b_sphere, atol=2.0e-3)

        # Zero-field Dy2Ti2O7 17O NMR across ice-rule (0.35 K) and thermally excited monopole gas (4.5 K)
        nmr0 = simulate_spin_ice_17o_nmr(
            lx=2,
            material_preset="dy2ti2o7",
            temperatures_K=[0.35, 4.5],
            oxygen_site="both",
            nu_Q_48f_MHz=0.85,
            eta_48f=0.35,
            n_therm=250,
            n_meas=640,
            n_snapshots_per_T=24,
            seed=99,
        )
        r_low = nmr0["results_per_T"][0]
        r_hi = nmr0["results_per_T"][1]
        self.assertGreater(r_low["ice_rule_fraction"], 0.99)
        self.assertGreater(r_hi["single_monopole_density"], 0.20)

        # Tetrahedral-center (8a/8b): full 3D Ewald ice-rule <100> peak ~4.33 T (reinforced above bare 4-spin 4.07 T by
        # correlated ice-rule loops!), monopole <111> peak ~3.67 T, and > 4x monopole 1/r^2 Coulomb broadening with T!
        tet_low = r_low["tet_center_8a_8b"]
        tet_hi = r_hi["tet_center_8a_8b"]
        self.assertAlmostEqual(tet_low["mean_B_ice_rule_T"], 4.33, delta=0.12)
        self.assertAlmostEqual(tet_hi["mean_B_monopole_T"], 3.67, delta=0.18)
        self.assertGreater(tet_hi["coulomb_broadening_std_B_ice_T"], 3.0 * tet_low["coulomb_broadening_std_B_ice_T"])

        # Bridging 48f O(2): exact 2/3 : 1/3 (2 : 1) antiparallel in-out vs parallel in-in/out-out split in 2-in-2-out state!
        b48_low = r_low["bridging_48f"]
        self.assertAlmostEqual(b48_low["antiparallel_in_out_fraction"], 2.0 / 3.0, delta=0.015)
        self.assertAlmostEqual(b48_low["parallel_in_in_fraction"], 1.0 / 3.0, delta=0.015)
        self.assertLess(b48_low["mean_B_antiparallel_T"], b48_low["mean_B_parallel_T"])

        # High [111] field (1.8 T -> 3-in-1-out monopole crystal): 48f O(2) switches from 2:1 to 1:1 (0.50 : 0.50)!
        b111_hi = tuple(1.8 / math.sqrt(3.0) for _ in range(3))
        nmr_111 = simulate_spin_ice_17o_nmr(
            lx=1,
            material_preset="dy2ti2o7",
            field_tesla=b111_hi,
            temperatures_K=[0.28],
            oxygen_site="O(2)",
            n_therm=200,
            n_meas=400,
            n_snapshots_per_T=16,
            seed=123,
        )
        r_sat = nmr_111["results_per_T"][0]
        self.assertGreater(r_sat["single_monopole_density"], 0.98)
        self.assertAlmostEqual(r_sat["bridging_48f"]["antiparallel_in_out_fraction"], 0.50, delta=0.02)
        self.assertAlmostEqual(r_sat["bridging_48f"]["parallel_in_in_fraction"], 0.50, delta=0.02)

    def test_translation_kernel_demag_and_further_neighbors(self) -> None:
        from equipoise.spin_ice import (
            _expand_translation_kernel_to_dense,
            build_ewald_dipolar_kernel_K,
            build_ewald_dipolar_matrix_K,
        )
        from equipoise.verification import assert_falsifiable

        # 1. O(N) translation kernel expansion matches dense build_ewald_dipolar_matrix_K for isotropic & ellipsoid N_d
        for dims, nd in (((2, 1, 1), 1.0 / 3.0), ((2, 2, 2), (0.1, 0.2, 0.7))):
            mod = PyrochloreSpinIceModel(lx=dims[0], ly=dims[1], lz=dims[2], D_dipolar_K=1.41, demag_factor=nd)
            k_dip, _ = build_ewald_dipolar_kernel_K(dims[0], dims[1], dims[2], 1.41, demag_factor=nd)
            m_from_k = _expand_translation_kernel_to_dense(k_dip)
            m_dense = build_ewald_dipolar_matrix_K(mod.positions, mod.easy_axes, mod.box_lengths, 1.41, demag_factor=nd)
            np.testing.assert_allclose(m_from_k, m_dense, atol=1.0e-12)
            self.assertTrue(mod.audit_ewald_alpha_invariance()["ewald_invariant"])

        # 2. Open-sphere dipolar energy difference E(sigma_q0) - E(sigma_m0) at demag_factor = 1/3
        #    (cancelling the state-independent i==j periodic self-image constant while testing the exact
        #    macroscopic demagnetizing energy +(1/2) D r_nn^3 (4pi/V) M . N_d M), with a falsifiable
        #    negative control against demag_factor = 0.0 (tin-foil BC).
        mod_sph = PyrochloreSpinIceModel(lx=1, J_global_K=0.0, D_dipolar_K=1.41, demag_factor=1.0 / 3.0)
        mod_tf = PyrochloreSpinIceModel(lx=1, J_global_K=0.0, D_dipolar_K=1.41, demag_factor=0.0)
        sigma_q0 = np.array([1.0 if (s in (0, 1)) else -1.0 for s in mod_sph.sublattices], dtype=np.float64)
        # Zero-magnetization all-in/all-out configuration (M == 0 -> E_demag == 0)
        sigma_m0 = np.ones(mod_sph.n_spins, dtype=np.float64)
        de_sph = (
            0.5 * float(sigma_q0 @ (mod_sph.m_dipolar_K @ sigma_q0))
            - 0.5 * float(sigma_m0 @ (mod_sph.m_dipolar_K @ sigma_m0))
        ) / float(mod_sph.n_spins)
        de_tf = (
            0.5 * float(sigma_q0 @ (mod_tf.m_dipolar_K @ sigma_q0))
            - 0.5 * float(sigma_m0 @ (mod_tf.m_dipolar_K @ sigma_m0))
        ) / float(mod_tf.n_spins)

        # Direct spherical cutoff dipole energy difference per spin on R <= 10 a
        r_nn3 = (math.sqrt(2.0) / 4.0) ** 3
        pref_dip = 1.41 * r_nn3
        rcut = 10.0
        g1d = np.arange(-11, 12, dtype=np.float64)
        nx, ny, nz = np.meshgrid(g1d, g1d, g1d, indexing="ij")
        shifts = np.stack([nx.reshape(-1), ny.reshape(-1), nz.reshape(-1)], axis=1)

        def _direct_sphere_energy_per_spin(sig: np.ndarray) -> float:
            e_tot = 0.0
            for i in range(mod_sph.n_spins):
                di = sig[i] * mod_sph.easy_axes[i]
                for j in range(mod_sph.n_spins):
                    dj = sig[j] * mod_sph.easy_axes[j]
                    dv = (mod_sph.positions[i] - mod_sph.positions[j])[None, :] - shifts
                    r2 = np.sum(dv * dv, axis=1)
                    mask = (r2 > 1.0e-12) & (r2 <= rcut * rcut)
                    dvm = dv[mask]
                    r2m = r2[mask]
                    rm = np.sqrt(r2m)
                    dot_ij = float(np.dot(di, dj))
                    e_tot += 0.5 * pref_dip * float(
                        np.sum(dot_ij / (r2m * rm) - 3.0 * (dvm @ di) * (dvm @ dj) / (r2m * r2m * rm))
                    )
            return e_tot / float(mod_sph.n_spins)

        de_direct = _direct_sphere_energy_per_spin(sigma_q0) - _direct_sphere_energy_per_spin(sigma_m0)
        assert_falsifiable(
            lambda e_val: abs(float(e_val) - de_direct) < 3.0e-3,
            de_sph,
            de_tf,
            what="open-sphere dipolar energy difference (demag_factor=1/3 vs tin-foil 0.0)",
        )

        # 3. Further-neighbor J2, J3a, J3b analytic energy per spin on L = 2 (no self-image wrap)
        # On all-in/all-out (sigma = +1):
        #   - J1 (z=6):  all 6 NN have d_i.d_j = -1/3  => e_1 = 0.5 * 6 * (-J1 * (-1/3)) = +J1
        #   - J2 (z=12): all 12 2NN have d_i.d_j = -1/3 => e_2 = 0.5 * 12 * (-J2 * (-1/3)) = +2 J2
        #   - J3a (z=6): all 6 3aNN share sublattice (d_i.d_j = +1) => e_3a = 0.5 * 6 * (-J3a * 1) = -3 J3a
        #   - J3b (z=6): all 6 3bNN share sublattice (d_i.d_j = +1) => e_3b = 0.5 * 6 * (-J3b * 1) = -3 J3b
        j1_t, j2_t, j3a_t, j3b_t = -3.0, 0.25, 0.15, -0.40
        mod_fn = PyrochloreSpinIceModel(
            lx=2, J_global_K=j1_t, J2_global_K=j2_t, J3a_global_K=j3a_t, J3b_global_K=j3b_t, D_dipolar_K=0.0
        )
        sig_all1 = np.ones(mod_fn.n_spins, dtype=np.float64)
        e_all1 = 0.5 * float(sig_all1 @ mod_fn._matvec_kernel_total(sig_all1)) / float(mod_fn.n_spins)
        e_analytic = j1_t + 2.0 * j2_t - 3.0 * j3a_t - 3.0 * j3b_t  # analytic: pyrochlore shells (z=6,12,6,6)
        self.assertAlmostEqual(e_all1, e_analytic, places=12)

        # Verify dy2ti2o7_gdsm preset loads all further-neighbor parameters
        mod_gdsm = PyrochloreSpinIceModel(lx=2, material_preset="dy2ti2o7_gdsm")
        self.assertAlmostEqual(mod_gdsm.J2_global_K, 0.14, places=12)  # ref: Yavors'kii PRL 101, 037204 (2008)
        self.assertAlmostEqual(mod_gdsm.J3a_global_K, -0.025, places=12)  # ref: Yavors'kii PRL 101, 037204 (2008)
        self.assertAlmostEqual(mod_gdsm.J3b_global_K, -0.025, places=12)  # ref: Yavors'kii PRL 101, 037204 (2008)

    def test_kernel_cmc_parity_and_exact_chi_thermodynamics(self) -> None:
        from equipoise.units import CURIE_CONSTANT_FACTOR_EMU_K_PER_MOL
        from equipoise.verification import assert_falsifiable

        # 1. Exact bit-for-bit parity across C++20 wavefront, C++20 sync, and pure Python (including snapshots & chi)
        b_vec = (0.15, 0.15, 0.15)
        mod = PyrochloreSpinIceModel(
            lx=1,
            material_preset="dy2ti2o7",
            demag_factor=1.0 / 3.0,
            field_tesla=b_vec,
        )
        t_grid = [12.0, 4.0, 1.5, 0.6]
        r_wf = mod.run_cmc(
            t_grid, n_therm=40, n_meas=80, chunk_sweeps=10, loop_moves_per_sweep=3,
            snapshot_stride=20, max_snapshots_per_T=4, use_stm_wavefront=True, use_cpp=True, seed=314,
        )
        r_sync = mod.run_cmc(
            t_grid, n_therm=40, n_meas=80, chunk_sweeps=10, loop_moves_per_sweep=3,
            snapshot_stride=20, max_snapshots_per_T=4, use_stm_wavefront=False, use_cpp=True, seed=314,
        )
        r_py = mod.run_cmc(
            t_grid, n_therm=40, n_meas=80, chunk_sweeps=10, loop_moves_per_sweep=3,
            snapshot_stride=20, max_snapshots_per_T=4, use_cpp=False, seed=314,
        )

        if _cpp is not None and hasattr(_cpp, "run_spin_ice_cmc_kernel"):
            self.assertIn("cpp20_kamestm", r_wf["backend"])
            self.assertIn("cpp20_synchronous", r_sync["backend"])
        for other in (r_sync, r_py):
            self.assertEqual(r_wf["total_single_flips"], other["total_single_flips"])
            self.assertEqual(r_wf["total_bkl_jumps"], other["total_bkl_jumps"])
            self.assertEqual(r_wf["total_loop_attempts"], other["total_loop_attempts"])
            self.assertEqual(r_wf["total_loop_accepts"], other["total_loop_accepts"])
            np.testing.assert_allclose(r_wf["energy_per_spin_K"], other["energy_per_spin_K"], atol=1.0e-12)
            np.testing.assert_allclose(r_wf["chi_tensor_emu_per_mol_spin"], other["chi_tensor_emu_per_mol_spin"], atol=1.0e-10)
            np.testing.assert_allclose(
                r_wf["sublattice_magnetization_per_spin"], other["sublattice_magnetization_per_spin"], atol=1.0e-12
            )
            np.testing.assert_array_equal(r_wf["final_sigmas_all_T"], other["final_sigmas_all_T"])
            self.assertEqual(len(r_wf["sampled_sigmas_per_T"]), len(other["sampled_sigmas_per_T"]))
            for k in range(len(t_grid)):
                self.assertEqual(len(r_wf["sampled_sigmas_per_T"][k]), len(other["sampled_sigmas_per_T"][k]))
                for sa, sb in zip(r_wf["sampled_sigmas_per_T"][k], other["sampled_sigmas_per_T"][k]):
                    np.testing.assert_array_equal(sa, sb)

        # 2. CMC chi_iso(T) and chi_parallel(T) vs exact 2^16 enumeration via Jackknife z-score
        t_chk = [20.0, 5.0, 2.0, 0.8]
        ex = mod.exact_partition_function_thermodynamics(t_chk)
        cmc = mod.run_cmc(t_chk, n_therm=400, n_meas=2000, chunk_sweeps=10, loop_moves_per_sweep=5, seed=77)

        def _chi_agrees(chi_pair: tuple[list[float], list[float], list[float]]) -> bool:
            chi_cmc, chi_err, chi_ex = chi_pair
            return all(abs(a - b) / max(s, 1.0e-4) < 4.5 for a, s, b in zip(chi_cmc, chi_err, chi_ex))

        self.assertTrue(_chi_agrees((cmc["chi_parallel_per_K"], cmc["chi_parallel_err_per_K"], ex["chi_parallel_per_K"])))
        assert_falsifiable(
            _chi_agrees,
            (cmc["chi_iso_per_K"], cmc["chi_iso_err_per_K"], ex["chi_iso_per_K"]),
            ([1.5 * x for x in cmc["chi_iso_per_K"]], cmc["chi_iso_err_per_K"], ex["chi_iso_per_K"]),
            what="CMC chi_iso(T) vs exact 2^16 partition function",
        )

        # 3. High-T Curie law: T * chi_iso_molar(T) -> C = CURIE_CONSTANT_FACTOR * mu_eff^2
        mod_hi = PyrochloreSpinIceModel(lx=1, material_preset="dy2ti2o7", demag_factor=1.0 / 3.0)
        t_hi = 500.0
        ex_hi = mod_hi.exact_partition_function_thermodynamics([t_hi])
        c_analytic = CURIE_CONSTANT_FACTOR_EMU_K_PER_MOL * (mod_hi.mu_eff_muB ** 2)  # analytic: Curie constant C
        self.assertAlmostEqual(t_hi * ex_hi["chi_iso_emu_per_mol_spin"][0], c_analytic, delta=0.05 * c_analytic)

    def test_fft_local_fields_large_l8_checkpoint_and_cli(self) -> None:
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        from equipoise.spin_ice import (
            build_ewald_dipolar_field_tensor_T,
            build_pyrochlore_b_sites,
            build_pyrochlore_oxygen_sites,
            load_spin_ice_checkpoint,
            save_spin_ice_checkpoint,
        )

        # 1. 3D-FFT compute_local_fields vs dense build_ewald_dipolar_field_tensor_T (< 1e-12 T)
        mod2 = PyrochloreSpinIceModel(lx=2, material_preset="dy2ti2o7", demag_factor=1.0 / 3.0)
        rng = np.random.default_rng(2026)
        snaps = rng.choice(np.array([-1.0, 1.0]), size=(3, mod2.n_spins))

        b_info = build_pyrochlore_b_sites(mod2)
        oxy_info = build_pyrochlore_oxygen_sites(mod2, x_48f=0.329)

        for site_name, pos_dense in (
            ("b_site", b_info["b_site_positions"]),
            ("tet_center", oxy_info["tet_center_positions"]),
            ("bridging_48f", oxy_info["bridging_48f_positions"]),
        ):
            lf = mod2.compute_local_fields(snaps, site=site_name, demag_factor=1.0 / 3.0, x_48f=0.329)
            f_dense = build_ewald_dipolar_field_tensor_T(
                pos_dense,
                mod2.positions,
                mod2.easy_axes,
                mod2.box_lengths,
                mu_eff_muB=mod2.mu_eff_muB,
                lattice_a_angstrom=mod2.lattice_a_angstrom,
                demag_factor=1.0 / 3.0,
            )
            b_ref = np.einsum("paj,mj->mpa", f_dense, snaps)
            np.testing.assert_allclose(lf["fields_T"], b_ref, atol=1.0e-12)

        # A-site internal field consistency
        lf_a = mod2.compute_local_fields(snaps[:1], site="a_site")
        self.assertEqual(lf_a["fields_T"].shape, (1, mod2.n_spins, 3))
        self.assertGreater(lf_a["mean_field_magnitude_T"], 0.1)

        # 2. Large L = 8 (N = 8,192) C++20 kamestm CMC + O(N) compact corr + FFT local fields + 3D FFT + pinch points
        mod8 = PyrochloreSpinIceModel(lx=8, material_preset="dy2ti2o7", demag_factor=1.0 / 3.0)
        self.assertEqual(mod8.n_spins, 8192)  # definition: 16 * 8^3
        self.assertIsNone(mod8._m_total_K_cache)  # no dense O(N^2) matrix allocated
        r8 = mod8.run_cmc(
            [10.0, 2.0], n_therm=2, n_meas=4, chunk_sweeps=2, loop_moves_per_sweep=1,
            max_corr_snapshots=2, seed=11,
        )
        self.assertIsNone(mod8._m_total_K_cache)
        self.assertIsNotNone(r8["spin_corr_low_T"])
        self.assertEqual(r8["spin_corr_low_T"].dtype, np.int8)
        self.assertEqual(r8["spin_corr_low_T"].shape[1], 8192)  # definition: N = 16 * 8^3

        lf8 = mod8.compute_local_fields(r8, site="b_site")
        self.assertEqual(lf8["fields_T"].shape[1:], (8192, 3))  # definition: 16d B-sites == 16 * 8^3
        f3d = mod8.compute_3d_fft_structure_factor(r8, q_zones=1)
        self.assertEqual(f3d["s_perp_3d"].shape, (16, 16, 16))  # definition: 2 * q_zones * L = 16
        pmap8 = mod8.compute_hhl_pinch_point_map(r8, n_grid=5)
        self.assertEqual(len(pmap8["intensity"]), 5)

        # 3. Checkpoint save / load warm-start roundtrip
        with tempfile.TemporaryDirectory() as tmpd:
            ck_path = Path(tmpd) / "spin_ice_ckpt.npz"
            r_init = mod2.run_cmc([6.0, 1.5], n_therm=10, n_meas=20, chunk_sweeps=10, seed=55)
            save_spin_ice_checkpoint(ck_path, mod2, r_init)
            loaded = load_spin_ice_checkpoint(ck_path)
            np.testing.assert_array_equal(loaded["final_sigmas_all_T"], r_init["final_sigmas_all_T"])
            r_cont_a = mod2.run_cmc(
                [6.0, 1.5], n_therm=5, n_meas=10, chunk_sweeps=5,
                initial_sigmas=loaded["final_sigmas_all_T"], seed=56,
            )
            r_cont_b = mod2.run_cmc(
                [6.0, 1.5], n_therm=5, n_meas=10, chunk_sweeps=5,
                initial_sigmas=loaded["final_sigmas_all_T"], seed=56,
            )
            np.testing.assert_array_equal(r_cont_a["final_sigmas_all_T"], r_cont_b["final_sigmas_all_T"])

        # 4. CLI `equipoise spin-ice --json` smoke test
        proc = subprocess.run(
            [
                sys.executable, "-m", "equipoise", "spin-ice",
                "--lx", "1", "--preset", "dy2ti2o7", "--demag", "0.3333333333333333",
                "--temperatures", "10.0,2.0", "--n-therm", "20", "--n-meas", "40", "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        cli_out = json.loads(proc.stdout)
        self.assertEqual(cli_out["n_spins"], 16)
        self.assertEqual(len(cli_out["chi_iso_emu_per_mol_spin"]), 2)


if __name__ == "__main__":
    unittest.main()
