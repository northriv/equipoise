# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Unit & physics verification tests for `equipoise.sse_qmc`:
  1. Pre-flight sign-problem & continuous `U(1)_n` symmetry audit (`audit_sse_sign_problem` & `SolverRefusalError`),
     catching frustrated XY odd cycles (triangular, kagome, J1-J2 square) while accepting mixed FM/AFM unfrustrated
     graphs, purely Ising frustrated lattices (`J_xy == 0`), and `YbCl_3`-type in-plane fields (`H || a`).
  2. Exact agreement with `exact_full` Gibbs diagonalization across thermodynamics (`u`, `C_v`, `M`, `chi_parallel`),
     exact twisted-boundary-condition `d^2F / d(theta)^2` spin stiffness `rho_s`, exact Lehmann Matsubara
     `chi^{zz}(q, i*Omega_m)` & `f`-sum rule `C_2^{zz}(q)`, and `MaxEnt` / `Nevanlinna` `S^{zz}(q, omega; T)` + Moriya `1/T_1`.
  3. Large-scale beyond-ED (`N = 288` `12 x 12 x 2` `YbCl_3` honeycomb across `H = 2.0, 5.93, 7.0 T` BEC-QCP and
     `N = 256` `16 x 16` 2D square easy-plane BKT spin-stiffness jump) plus C++20 vs pure-Python parity.
"""

from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (os.path.join(_REPO_ROOT, "cpp"), os.path.join(_REPO_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipoise as eq
from equipoise import sse_qmc as sse
from equipoise.units import KB_MEV_PER_K


class TestDirectedLoopSSEQMC(unittest.TestCase):
    def test_sign_problem_guardrails_and_mixed_fm_afm_sublattice_gauge(self) -> None:
        # 1) Frustrated XY models must be refused deterministically with an odd-cycle witness
        for sp_frust in (
            eq.SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0),
            eq.SpinModelSpec(family="kagome_2d", l1=2, l2=2, boundary="torus", J=1.0),
            eq.CrystalSpinGraph.square_j1_j2(4, 4, J1=1.0, J2=0.4).to_spec(),
        ):
            aud = eq.audit_sse_sign_problem(sp_frust)
            self.assertFalse(aud.eligible)
            self.assertIsNotNone(aud.frustrated_cycle_witness)
            self.assertGreaterEqual(len(aud.frustrated_cycle_witness), 4)
            with self.assertRaises(eq.SolverRefusalError):
                eq.run_sse_thermodynamics(sp_frust, [5.0])

        # 2) Non-U(1) Kitaev-Gamma and transverse-field XXZ must be refused cleanly
        sp_kit = eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", K=-4.0)
        self.assertFalse(eq.audit_sse_sign_problem(sp_kit).eligible)
        sp_tf = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, boundary="periodic", Jx=1.0, Jy=1.0, Jz=2.0, B_cubic=(0.5, 0.0, 0.0))
        self.assertFalse(eq.audit_sse_sign_problem(sp_tf).eligible)

        # 3) Mixed FM-rung (`J_rung = -1.2 < 0`) + AFM-leg (`J_leg = +1.0 > 0`) 2-leg ladder IS sign-problem-free
        #    via general Z_2 bond-sign BFS (`tau_u * tau_v = +1` on FM rungs, `-1` on AFM legs) and matches Exact ED!
        g_lad = eq.CrystalSpinGraph.from_unit_cell(
            bravais_vectors=[[1.0, 0.0]],
            sublattice_positions=[[0.0, 0.0], [0.0, 1.0]],
            unit_cell_bonds=[
                (0, 1, (0,), -1.2),   # FM rung!
                (0, 0, (1,), +1.0),   # AFM leg 0
                (1, 1, (1,), +1.0),   # AFM leg 1
            ],
            shape=(4,),
            bc="periodic",
            B_field=(0.0, 0.0, 0.3),
        )
        sp_lad = g_lad.to_spec()
        aud_lad = eq.audit_sse_sign_problem(sp_lad)
        self.assertTrue(aud_lad.eligible, msg=aud_lad.reason)

        ex_lad = eq.run_ftlm_thermodynamics(sp_lad, [4.0, 15.0], method="exact_full")
        mc_lad = eq.run_sse_thermodynamics(sp_lad, [4.0, 15.0], n_therm=1500, n_sweeps=15000, seed=19)
        self.assertLess(
            float(np.max(np.abs(mc_lad.internal_energy_per_site_meV - ex_lad.internal_energy_per_site_meV))),
            0.015,
        )
        self.assertLess(
            float(np.max(np.abs(mc_lad.chi_parallel_emu_per_mol - ex_lad.chi_kubo_tensor_emu_per_mol[:, 2, 2]))),
            0.004,
        )

    def test_exact_ed_parity_matsubara_maxent_continuation_and_cpp_vs_python(self) -> None:
        sp = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=6,
            boundary="periodic",
            Jx=1.2,
            Jy=1.2,
            Jz=1.2,
        )
        temps = [5.0, 16.0]
        q_vecs = [[0.0], [math.pi / 3.0], [2.0 * math.pi / 3.0], [math.pi]]
        ex = eq.run_ftlm_thermodynamics(sp, temps, method="exact_full")

        mc_py = eq.run_sse_thermodynamics(
            sp, temps, n_therm=1000, n_sweeps=8000, n_bins=8, q_vectors=q_vecs, n_matsubara=8, use_cpp=False, seed=42
        )
        mc_cpp = eq.run_sse_thermodynamics(
            sp, temps, n_therm=1500, n_sweeps=20000, n_bins=10, q_vectors=q_vecs, n_matsubara=8, use_cpp=True, seed=42
        )
        self.assertLess(float(np.max(np.abs(mc_py.internal_energy_per_site_meV - ex.internal_energy_per_site_meV))), 0.025)
        self.assertLess(float(np.max(np.abs(mc_cpp.internal_energy_per_site_meV - ex.internal_energy_per_site_meV))), 0.015)
        self.assertLess(float(np.max(np.abs(mc_cpp.chi_parallel_emu_per_mol - ex.chi_kubo_tensor_emu_per_mol[:, 2, 2]))), 0.002)

        # `q = 0` conserved mode must have `C_2(q = 0) == 0` identically and zero inelastic Matsubara weight (`m >= 1`)!
        assert mc_cpp.f_sum_c2_zz is not None and mc_cpp.chi_zz_matsubara is not None
        self.assertLess(float(np.max(np.abs(mc_cpp.f_sum_c2_zz[:, 0]))), 1.0e-12)
        self.assertLess(float(np.max(np.abs(mc_cpp.chi_zz_matsubara[:, 0, 1:]))), 1.0e-12)
        self.assertGreater(float(mc_cpp.chi_zz_matsubara[0, 3, 0]), float(mc_cpp.chi_zz_matsubara[0, 1, 0]))

        # Analytic continuation (`MaxEnt` & `Nevanlinna`) + Moriya `63Cu` NMR `1/T_1`
        cont_me = eq.continue_sse_dynamical_structure_factor(
            mc_cpp,
            temp_index=0,
            omegas_meV=np.linspace(-4.0, 4.0, 161),
            method="maxent",
            nmr_isotope="63Cu",
            hyperfine_bonds=[((0.0, 0.0, 0.0), 1.5)],
        )
        self.assertTrue(cont_me.audit["strictly_nonnegative_sqw"])
        self.assertLess(cont_me.audit["max_static_sum_rule_rel_error"], 0.03)
        self.assertIsNotNone(cont_me.nmr_inv_t1_s_inv)
        self.assertGreater(float(cont_me.nmr_inv_t1_s_inv), 0.0)

        # Also verify `compare_finite_t_solvers` integration with `"sse_qmc"`
        rep = eq.compare_finite_t_solvers(
            sp, temperatures_K=temps, solvers=("exact_full", "sector_exact", "sse_qmc"), energy_tol_meV=0.03, seed=42
        )
        self.assertTrue(rep.runs["sse_qmc"]["eligible"])
        self.assertTrue(rep.all_consistent, msg=rep.format_table())

    def test_large_scale_2d_ybcl3_honeycomb_bec_qcp_and_square_bkt_stiffness(self) -> None:
        if sse._try_load_sse_cpp() is None:
            self.skipTest("Large-scale N = 256..288 2D SSE QMC test requires C++20 extension.")

        # 1) N = 288 (`12 x 12 x 2` spins, Hilbert space `2^288`!) YbCl3 honeycomb Heisenberg (`J = 0.421 meV`, `g_a = 3.68`)
        #    at T = 0.45 K across `H = 3.0 T < H_s = 5.93 T < H = 7.2 T`:
        #    - Below `H_s` (`3.0 T`): superfluid/canted AF phase with finite 2D spin stiffness `rho_s^{2D} > 0` and partial magnetization;
        #    - Above `H_s` (`7.2 T`): gapped quantum paramagnetic vacuum (`m -> g_a / 2 = 1.84 mu_B`, `rho_s^{2D} -> 0`)!
        res_low_h = eq.run_sse_thermodynamics(
            eq.SpinModelSpec(family="kitaev_heisenberg", l1=12, l2=12, boundary="torus", J=0.421, K=0.0, g_ab=3.68, g_c=2.44),
            [0.45],
            field_tesla=eq.field_cryst_to_cubic(3.0, theta_deg=90.0, phi_deg=0.0),
            n_therm=600,
            n_sweeps=1800,
            n_bins=6,
            seed=101,
        )
        res_high_h = eq.run_sse_thermodynamics(
            eq.SpinModelSpec(family="kitaev_heisenberg", l1=12, l2=12, boundary="torus", J=0.421, K=0.0, g_ab=3.68, g_c=2.44),
            [0.45],
            field_tesla=eq.field_cryst_to_cubic(7.2, theta_deg=90.0, phi_deg=0.0),
            n_therm=600,
            n_sweeps=1800,
            n_bins=6,
            seed=102,
        )
        self.assertEqual(res_low_h.num_sites, 288)
        self.assertEqual(res_low_h.backend_used, "cpp20_kamestm")
        self.assertGreater(float(res_low_h.spin_stiffness_2d_meV[0]), 0.015)
        self.assertGreater(float(res_low_h.spin_stiffness_over_bkt_threshold[0]), 0.6)
        self.assertLess(float(res_low_h.magnetization_per_site_muB[0]), 1.30)
        # Above saturation H_s = 5.93 T, polarized vacuum has m ~ 1.84 mu_B and suppressed stiffness!
        self.assertGreater(float(res_high_h.magnetization_per_site_muB[0]), 1.78)
        self.assertLess(float(res_high_h.spin_stiffness_2d_meV[0]), 0.005)

        # 2) N = 256 (`16 x 16` 2D square easy-plane XY model `J_xy = 1.0 meV, J_z = 0.0`, `T_BKT ~ 0.343 J / k_B ~ 3.98 K`):
        #    Below `T_BKT` (`T = 2.0 K`): `rho_s^{2D} / ((2/pi) k_B T) > 1.0` (quasi-LRO superfluid);
        #    Above `T_BKT` (`T = 9.0 K`): `rho_s^{2D} / ((2/pi) k_B T) << 1.0` (vortex-proliferated disordered phase)!
        g_sq16 = eq.CrystalSpinGraph.from_unit_cell(
            bravais_vectors=[[1.0, 0.0], [0.0, 1.0]],
            sublattice_positions=[[0.0, 0.0]],
            unit_cell_bonds=[(0, 0, (1, 0), np.diag([1.0, 1.0, 0.0])), (0, 0, (0, 1), np.diag([1.0, 1.0, 0.0]))],
            shape=(16, 16),
            bc="periodic",
        )
        res_bkt = eq.run_sse_thermodynamics(g_sq16.to_spec(), [2.0, 9.0], n_therm=500, n_sweeps=1500, n_bins=5, seed=202)
        self.assertEqual(res_bkt.num_sites, 256)
        self.assertGreater(float(res_bkt.spin_stiffness_over_bkt_threshold[0]), 1.20)
        self.assertLess(float(res_bkt.spin_stiffness_over_bkt_threshold[1]), 0.15)

    def test_worm_transverse_susceptibility_exact_ed_and_cpp_vs_python(self) -> None:
        # 1) 4-site anisotropic XXZ ring in finite B_z: exact dense Lehmann chi_perp(q) vs C++20 and pure-Python worm estimator
        sp_r4 = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=4,
            boundary="periodic",
            Jx=1.0,
            Jy=1.0,
            Jz=1.35,
            B_cubic=(0.0, 0.0, 0.42),
        )
        temps = [5.0, 16.0]
        q_vecs = [[0.0], [0.5 * math.pi], [math.pi]]

        id2 = np.eye(2, dtype=np.complex128)
        sx = 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        sy = 0.5 * np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
        sz = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

        def _op4(m: np.ndarray, idx: int) -> np.ndarray:
            return np.kron(
                np.kron(m if idx == 0 else id2, m if idx == 1 else id2),
                np.kron(m if idx == 2 else id2, m if idx == 3 else id2),
            )

        h4 = np.zeros((16, 16), dtype=np.complex128)
        for i in range(4):
            j = (i + 1) % 4
            h4 += _op4(sx, i) @ _op4(sx, j) + _op4(sy, i) @ _op4(sy, j) + 1.35 * (_op4(sz, i) @ _op4(sz, j)) - 0.42 * _op4(sz, i)
        evals, evecs = np.linalg.eigh(h4)
        chi_q_ed = np.zeros((len(temps), len(q_vecs)), dtype=np.float64)
        for ti, tk in enumerate(temps):
            beta = 1.0 / (KB_MEV_PER_K * tk)
            bw = np.exp(-beta * (evals - evals[0]))
            p_n = bw / float(np.sum(bw))
            de = evals[:, None] - evals[None, :]
            wm = np.where(np.abs(de) < 1.0e-12, beta * p_n[:, None], (p_n[None, :] - p_n[:, None]) / np.where(np.abs(de) < 1.0e-12, 1.0, de))
            for qi, qv in enumerate(q_vecs):
                op_q = sum(np.exp(-1.0j * qv[0] * i) * _op4(sx, i) for i in range(4))
                m2 = np.abs(evecs.conj().T @ op_q @ evecs) ** 2
                chi_q_ed[ti, qi] = float(np.sum(wm * m2)) / 4.0

        mc_py = eq.run_sse_thermodynamics(
            sp_r4, temps, n_therm=1500, n_sweeps=14000, n_bins=8, q_vectors=q_vecs, use_cpp=False, seed=314
        )
        mc_cpp = eq.run_sse_thermodynamics(
            sp_r4, temps, n_therm=2000, n_sweeps=24000, n_bins=10, q_vectors=q_vecs, use_cpp=True, seed=314
        )
        assert mc_py.chi_perp_static_q is not None and mc_cpp.chi_perp_static_q is not None
        self.assertLess(float(np.max(np.abs(mc_py.chi_perp_static_q - chi_q_ed) / chi_q_ed)), 0.045)
        self.assertLess(float(np.max(np.abs(mc_cpp.chi_perp_static_q - chi_q_ed) / chi_q_ed)), 0.030)
        self.assertLess(
            float(np.max(np.abs(mc_cpp.transverse_staggered_susceptibility_per_meV - chi_q_ed[:, 2]) / chi_q_ed[:, 2])),
            0.030,
        )
        self.assertLess(
            float(np.max(np.abs(mc_cpp.transverse_uniform_susceptibility_per_meV - chi_q_ed[:, 0]) / chi_q_ed[:, 0])),
            0.030,
        )

    def test_quasi2d_neel_temperature_and_3d_stacked_honeycomb_sse_qmc(self) -> None:
        # 1) 3D AA-stacked honeycomb with AFM J_perp > 0: odd L_z = 3 periodic c-axis is frustrated (refused), even L_z = 4 is sign-free!
        g3_odd = eq.build_stacked_honeycomb_3d_graph(2, 2, 3, J_xy=0.421, J_perp_xy=0.05 * 0.421)
        aud_odd = eq.audit_sse_sign_problem(g3_odd.to_spec())
        self.assertFalse(aud_odd.eligible)
        self.assertIsNotNone(aud_odd.frustrated_cycle_witness)

        g3_4 = eq.build_stacked_honeycomb_3d_graph(4, 4, 4, J_xy=0.421, J_perp_xy=0.05 * 0.421)
        self.assertTrue(eq.audit_sse_sign_problem(g3_4.to_spec()).eligible)

        if sse._try_load_sse_cpp() is None:
            self.skipTest("2D/3D quasi-2D T_N cross-verification requires C++20 SSE extension.")

        # 2) Quasi-2D worm-RPA T_N(H) vs direct 3D stacked-honeycomb winding crossing T_N^{3D}
        j_mev = 0.421
        g_mat = np.diag([3.68, 3.68, 2.44])
        sp6 = eq.SpinModelSpec(family="kitaev_heisenberg", l1=6, l2=6, boundary="torus", J=j_mev, K=0.0)
        sp12 = eq.SpinModelSpec(family="kitaev_heisenberg", l1=12, l2=12, boundary="torus", J=j_mev, K=0.0)
        temps_2d = np.array([0.30, 0.55, 0.82, 1.10, 1.32, 1.55], dtype=np.float64)

        # At H = 0 (SU(2)): strict 2D has T_BKT == 0, while J_perp > 0 yields finite T_N(0) > 0!
        r6_h0 = eq.run_sse_thermodynamics(sp6, temps_2d, field_tesla=(0.0, 0.0, 0.0), g_tensor_override=g_mat, n_therm=900, n_sweeps=3600, n_bins=6, seed=501)
        r12_h0 = eq.run_sse_thermodynamics(sp12, temps_2d, field_tesla=(0.0, 0.0, 0.0), g_tensor_override=g_mat, n_therm=800, n_sweeps=3200, n_bins=6, seed=502)
        tn_zero_jp = eq.estimate_quasi2d_neel_temperature(r12_h0, 0.0, sse_2d_small=r6_h0)
        self.assertEqual(tn_zero_jp.bkt_temperature_2d_K, 0.0)
        self.assertEqual(tn_zero_jp.neel_temperature_K, 0.0)

        tn_weak_h0 = eq.estimate_quasi2d_neel_temperature(r12_h0, 2.0e-4 * j_mev, sse_2d_small=r6_h0)
        self.assertEqual(tn_weak_h0.bkt_temperature_2d_K, 0.0)
        self.assertGreater(tn_weak_h0.neel_temperature_K, 0.45)
        self.assertLess(tn_weak_h0.neel_temperature_K, 0.85)

        # At H = 3.6 T (0 < H < H_s): T_N(J_perp > 0) > T_BKT(H) > 0, and J_perp/J = 0.05 matches direct 3D SSE QMC!
        r6_hf = eq.run_sse_thermodynamics(sp6, temps_2d, field_tesla=(3.6, 0.0, 0.0), g_tensor_override=g_mat, n_therm=900, n_sweeps=3600, n_bins=6, seed=503)
        r12_hf = eq.run_sse_thermodynamics(sp12, temps_2d, field_tesla=(3.6, 0.0, 0.0), g_tensor_override=g_mat, n_therm=800, n_sweeps=3200, n_bins=6, seed=504)
        tn_weak_hf = eq.estimate_quasi2d_neel_temperature(r12_hf, 2.0e-4 * j_mev, sse_2d_small=r6_hf)
        self.assertGreater(tn_weak_hf.bkt_temperature_2d_K, 0.65)
        self.assertGreater(tn_weak_hf.neel_temperature_K, tn_weak_hf.bkt_temperature_2d_K)

        tn_rpa_05 = eq.estimate_quasi2d_neel_temperature(r12_hf, 0.05 * j_mev, sse_2d_small=r6_hf)
        self.assertEqual(tn_rpa_05.regime, "direct_qmc_crossing")

        sp3_4 = eq.build_stacked_honeycomb_3d_graph(4, 4, 4, J_xy=j_mev, J_perp_xy=0.05 * j_mev, g_tensor=g_mat).to_spec()
        sp3_6 = eq.build_stacked_honeycomb_3d_graph(6, 6, 6, J_xy=j_mev, J_perp_xy=0.05 * j_mev, g_tensor=g_mat).to_spec()
        temps_3d = np.array([1.15, 1.30, 1.42, 1.55], dtype=np.float64)
        r3_4 = eq.run_sse_thermodynamics(sp3_4, temps_3d, field_tesla=(3.6, 0.0, 0.0), g_tensor_override=g_mat, n_therm=700, n_sweeps=2800, n_bins=6, seed=505)
        r3_6 = eq.run_sse_thermodynamics(sp3_6, temps_3d, field_tesla=(3.6, 0.0, 0.0), g_tensor_override=g_mat, n_therm=600, n_sweeps=2400, n_bins=6, seed=506)
        cr_3d = eq.estimate_3d_sse_winding_crossing(r3_4, 4.0, r3_6, 6.0, channel="xy")
        self.assertTrue(cr_3d["crossed"])
        self.assertLess(abs(float(cr_3d["neel_temperature_K"]) - tn_rpa_05.neel_temperature_K), 0.12)

        # Above saturation (H = 6.8 T > H_s): gapped quantum paramagnet has T_N == 0!
        r12_hi = eq.run_sse_thermodynamics(sp12, [0.30, 0.70, 1.20], field_tesla=(6.8, 0.0, 0.0), g_tensor_override=g_mat, n_therm=600, n_sweeps=2000, n_bins=5, seed=507)
        r6_hi = eq.run_sse_thermodynamics(sp6, [0.30, 0.70, 1.20], field_tesla=(6.8, 0.0, 0.0), g_tensor_override=g_mat, n_therm=600, n_sweeps=2000, n_bins=5, seed=508)
        tn_hi = eq.estimate_quasi2d_neel_temperature(r12_hi, 2.0e-4 * j_mev, sse_2d_small=r6_hi)
        self.assertEqual(tn_hi.neel_temperature_K, 0.0)
        self.assertEqual(tn_hi.regime, "disordered_gapped_paramagnet")

    def test_thermodynamic_curve_and_map_reconstruction_against_exact_ed(self) -> None:
        j_mev = 0.421
        g_a = 3.68
        g_mat = np.diag([g_a, g_a, 2.44])
        sp12 = eq.SpinModelSpec(family="kitaev_heisenberg", l1=3, l2=2, boundary="torus", J=j_mev, K=0.0)
        t_disp = np.linspace(0.10, 1.40, 10, dtype=np.float64)
        fields = np.array([0.0, 2.4, 4.8, 6.4], dtype=np.float64)

        ed = eq.exact_honeycomb_cluster_thermodynamics(
            t_disp, fields, l1=3, l2=2, J_xy_meV=j_mev, J_z_meV=j_mev, g_field=g_a
        )
        tmap = eq.scan_sse_thermodynamic_map(
            sp12,
            t_disp,
            fields,
            field_direction=(1.0, 0.0, 0.0),
            energy_unit="meV",
            g_tensor_override=g_mat,
            n_therm=1400,
            n_sweeps=5600,
            n_bins=10,
            seed=931,
        )
        self.assertEqual(tmap.num_sites, 12)
        self.assertTrue(np.all(tmap.specific_heat_over_T_J_per_mol_K2 >= 0.0))
        self.assertTrue(np.all(tmap.entropy_J_per_mol_K >= 0.0))
        self.assertTrue(np.all(np.diff(tmap.entropy_J_per_mol_K, axis=0) >= -1.0e-9))
        # Exact H = 0 time-reversal enforcement
        np.testing.assert_allclose(tmap.dMdT_muB_per_K[:, 0], 0.0, atol=1.0e-12)
        # Agreement with exact 12-site entropy S(T, H) across all fields and temperatures
        s_diff = float(np.max(np.abs(tmap.entropy_J_per_mol_K - ed["entropy_J_per_mol_K"])))
        self.assertLess(s_diff, 0.16)
        self.assertLess(tmap.maxwell_rms_residual_muB_per_K, 0.15)


if __name__ == "__main__":
    unittest.main()
