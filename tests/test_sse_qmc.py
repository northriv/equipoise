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
from itertools import combinations

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (os.path.join(_REPO_ROOT, "cpp"), os.path.join(_REPO_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipoise as eq
from equipoise import sse_qmc as sse
from equipoise.cross_check import within
from equipoise.units import CHI_ION_MEV_TO_EMU_PER_MOL, KB_MEV_PER_K, MUB_MEV_PER_T, R_GAS_J_PER_MOL_K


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
        self.assertEqual(tmap.entropy_err_J_per_mol_K.shape, tmap.entropy_J_per_mol_K.shape)
        self.assertTrue(np.all(np.isfinite(tmap.entropy_err_J_per_mol_K)))
        self.assertTrue(np.all(tmap.entropy_err_J_per_mol_K > 0.0))
        # calibrated: 3.5 sigma statistical+regularization uncertainty plus 0.04 J/(mol K) piecewise-linear quadrature allowance on dT = 0.144 K grid across the T = 0.10 K 12-site Schottky spike
        s_abs_diff = np.abs(tmap.entropy_J_per_mol_K - ed["entropy_J_per_mol_K"])
        s_tol_grid = 3.5 * tmap.entropy_err_J_per_mol_K + 0.04
        max_s_ratio = float(np.max(s_abs_diff / s_tol_grid))
        self.assertTrue(within(max_s_ratio, 1.0), f"max |S_sse - S_ed| / tol = {max_s_ratio:.3f}")
        # Negative control: wrong-field ED entropy (gapped H=0 vs near-QCP H=4.8 T) must violate the same tolerance
        wrong_ratio = float(np.max(np.abs(tmap.entropy_J_per_mol_K[:, 0] - ed["entropy_J_per_mol_K"][:, 2]) / s_tol_grid[:, 0]))
        self.assertGreater(wrong_ratio, 2.0)
        # calibrated: Maxwell magnetocaloric consistency RMS residual across the 4-field coarse grid
        self.assertTrue(within(float(tmap.maxwell_rms_residual_muB_per_K), 0.15))


# =====================================================================================================================
# Quantitative cross-verification of the Directed-Loop SSE estimators (`u`, `C`, `M`, `chi`, `rho_s`, `S(Q)`,
# worm `chi_perp`) against exact limits, independent equipoise solvers on the same cluster, verified literature
# numbers, and identities between independent estimators. Every comparison states its tolerance in units of the
# combined statistical error bar (`n_sigma`) plus an explicit systematic allowance where one is physically required.
# Long runs are gated behind `EQUIPOISE_SLOW_TESTS=1`.
# =====================================================================================================================

_RUN_SLOW = os.environ.get("EQUIPOISE_SLOW_TESTS", "").strip().lower() not in ("", "0", "false", "no")
_SLOW_REASON = "set EQUIPOISE_SLOW_TESTS=1 to run the long SSE QMC validation runs"
_S3 = math.sqrt(3.0)
_J_YB = 0.421                                   # YbCl3 honeycomb Heisenberg J [meV]
_G_A = 3.68                                     # in-plane g_a
_G_YB = np.diag([_G_A, _G_A, 2.44])             # YbCl3 g tensor (H || a is the x axis)


def _honeycomb_graph(l1: int, l2: int, *, j_xy: float, j_z: float | None = None, b_field=(0.0, 0.0, 0.0)):
    jm = np.diag([j_xy, j_xy, j_xy if j_z is None else j_z])
    return eq.CrystalSpinGraph.from_unit_cell(
        bravais_vectors=[[1.0, 0.0], [0.5, 0.5 * _S3]],
        sublattice_positions=[[0.0, 0.0], [0.0, 1.0 / _S3]],
        unit_cell_bonds=[(0, 1, (0, 0), jm), (0, 1, (0, -1), jm), (0, 1, (1, -1), jm)],
        shape=(l1, l2),
        bc="periodic",
        B_field=b_field,
    )


def _honeycomb_bond_list(l1: int, l2: int) -> list:
    """Bond list isomorphic to `_honeycomb_graph(l1, l2)` (A at cell R -> B at R + (0,0), (0,-1), (1,-1))."""
    site = lambda a, b, sub: 2 * ((a % l1) * l2 + (b % l2)) + sub
    return [(site(a, b, 0), site(a + da, b + db, 1)) for a in range(l1) for b in range(l2) for da, db in ((0, 0), (0, -1), (1, -1))]


def _square_graph(L: int, *, j_xy: float = 1.0, j_z: float = 1.0):
    jm = np.diag([j_xy, j_xy, j_z])
    return eq.CrystalSpinGraph.from_unit_cell(
        bravais_vectors=[[1.0, 0.0], [0.0, 1.0]],
        sublattice_positions=[[0.0, 0.0]],
        unit_cell_bonds=[(0, 0, (1, 0), jm), (0, 0, (0, 1), jm)],
        shape=(L, L),
        bc="periodic",
    )


def _cubic_graph(L: int):
    return eq.CrystalSpinGraph.from_unit_cell(
        bravais_vectors=np.eye(3).tolist(),
        sublattice_positions=[[0.0, 0.0, 0.0]],
        unit_cell_bonds=[(0, 0, (1, 0, 0), np.eye(3)), (0, 0, (0, 1, 0), np.eye(3)), (0, 0, (0, 0, 1), np.eye(3))],
        shape=(L, L, L),
        bc="periodic",
    )


def _chain_graph(L: int, *, h: float = 0.0):
    return eq.CrystalSpinGraph.from_unit_cell(
        bravais_vectors=[[1.0]],
        sublattice_positions=[[0.0]],
        unit_cell_bonds=[(0, 0, (1,), np.eye(3))],
        shape=(L,),
        bc="periodic",
        B_field=(0.0, 0.0, h),
    )


def _sse_per_spin(res, g_par: float) -> dict:
    """SSE observables per spin along the quantization axis: `<S^z>/N`, `chi = beta <<M^z M^z>>/N` [1/meV], `C` [J/mol/K]."""
    gg = CHI_ION_MEV_TO_EMU_PER_MOL * g_par * g_par
    return {
        "u": res.internal_energy_per_site_meV,
        "u_err": res.internal_energy_err_meV,
        "c": res.specific_heat_J_per_mol_K,
        "c_err": res.specific_heat_err_J_per_mol_K,
        "sz": res.magnetization_per_site_muB / g_par,
        "sz_err": res.magnetization_err_muB / g_par,
        "chi": res.chi_parallel_emu_per_mol / gg,
        "chi_err": res.chi_parallel_err_emu_per_mol / gg,
    }


def _g_parallel(res, g_tensor: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(g_tensor, dtype=np.float64) @ res.quantization_axis))


def _assert_within_sigma(tc, label, a, a_err, b, b_err=0.0, *, n_sigma: float = 4.0, abs_tol: float = 0.0) -> None:
    a = np.atleast_1d(np.asarray(a, dtype=np.float64))
    b = np.atleast_1d(np.asarray(b, dtype=np.float64))
    sig = np.hypot(np.atleast_1d(np.asarray(a_err, dtype=np.float64)), np.atleast_1d(np.asarray(b_err, dtype=np.float64)))
    dev = np.abs(a - b)
    tol = n_sigma * sig + abs_tol
    tc.assertTrue(
        bool(np.all(dev <= tol)),
        msg=f"{label}: |a-b| = {np.array2string(dev, precision=6)} > tol = {np.array2string(tol, precision=6)} "
        f"(a = {np.array2string(a, precision=6)}, b = {np.array2string(b, precision=6)}, sigma = {np.array2string(sig, precision=6)})",
    )


def _few_magnon_spectrum(n_sites: int, bonds: list, j_xy: float, j_z: float, h: float):
    """
    Exact eigenvalues of the `0`, `1` and `2`-magnon sectors (`S^z_tot = N/2, N/2 - 1, N/2 - 2`) of
    `H = sum_b [J_z S^z S^z + (J_xy/2)(S^+ S^- + h.c.)] - h sum_i S^z_i`; returns `(E, S^z_tot, one_magnon_energies)`.
    """
    nbr = [[] for _ in range(n_sites)]
    for u, v in bonds:
        nbr[u].append(v)
        nbr[v].append(u)
    e_fp = len(bonds) * j_z / 4.0 - h * n_sites / 2.0
    h1 = np.zeros((n_sites, n_sites), dtype=np.float64)
    for i in range(n_sites):
        h1[i, i] = e_fp + h - len(nbr[i]) * j_z / 2.0
    for u, v in bonds:
        h1[u, v] += j_xy / 2.0
        h1[v, u] += j_xy / 2.0
    e1 = np.linalg.eigvalsh(h1)
    pairs = list(combinations(range(n_sites), 2))
    index = {p: k for k, p in enumerate(pairs)}
    bond_set = {frozenset(b) for b in bonds}
    h2 = np.zeros((len(pairs), len(pairs)), dtype=np.float64)
    for k, (i, j) in enumerate(pairs):
        h2[k, k] = e_fp + 2.0 * h - (len(nbr[i]) + len(nbr[j])) * j_z / 2.0 + (j_z if frozenset((i, j)) in bond_set else 0.0)
        for a, b in ((i, j), (j, i)):
            for c in nbr[a]:
                if c != b:
                    h2[k, index[tuple(sorted((c, b)))]] += j_xy / 2.0
    e2 = np.linalg.eigvalsh(h2)
    energies = np.concatenate([[e_fp], e1, e2])
    sz_tot = np.concatenate([[n_sites / 2.0], np.full(e1.size, n_sites / 2.0 - 1.0), np.full(e2.size, n_sites / 2.0 - 2.0)])
    return energies, sz_tot, e1 - e_fp


def _bethe_ansatz_xxx_point(b_cut: float, *, n_gl: int = 200):
    """
    `T = 0` Bethe ansatz of `H = J sum S_i.S_{i+1} - h sum S^z_i` (`J = 1`) at Fermi rapidity `B`:
    `rho + a_2 * rho = a_1`, `z + a_2 * z = 1` on `[-B, B]`, `h = pi rho(B) / z(B)` (dressed energy `eps(B) = 0`),
    `m = 1/2 - int rho`, `e = 1/4 - h m - pi int rho a_1`. Returns `(h, m, e)`.
    """
    a_n = lambda x, n: (n / (2.0 * math.pi)) / (x * x + 0.25 * n * n)
    x, w = np.polynomial.legendre.leggauss(n_gl)
    lam = b_cut * x
    wt = b_cut * w
    op = np.eye(n_gl) + a_n(lam[:, None] - lam[None, :], 2) * wt[None, :]
    rho = np.linalg.solve(op, a_n(lam, 1))
    zed = np.linalg.solve(op, np.ones(n_gl))
    k_b = a_n(b_cut - lam, 2) * wt
    h = math.pi * (a_n(b_cut, 1) - k_b @ rho) / (1.0 - k_b @ zed)
    m = 0.5 - float(wt @ rho)
    e = 0.25 - h * m - math.pi * float(wt @ (rho * a_n(lam, 1)))
    return float(h), float(m), float(e)


def _bethe_ansatz_xxx_at_field(h_target: float):
    """`(m, e)` of the `T = 0` XXX chain at field `0 < h < 2 J` by bisection on the Fermi rapidity `B`."""
    lo, hi = 1.0e-4, 6.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if _bethe_ansatz_xxx_point(mid)[0] > h_target:
            lo = mid
        else:
            hi = mid
    _, m, e = _bethe_ansatz_xxx_point(math.sqrt(lo * hi))
    return m, e


# 18-site (3 x 3 periodic) honeycomb reference computed with equipoise U(1)-sector cTPQ on the same cluster:
# `run_tpq_thermodynamics(spec, T, ensemble="ctpq", use_u1_sectors=True, n_samples=40, seed=2026)`, C++20 backend,
# field `h = g_a mu_B H` along z (equivalent to H || a for the SU(2) Heisenberg model; for the XXZ entry the same
# Zeeman energy is applied along the anisotropy axis c), `T = 1.5, 2.0, 3.0, 5.0 K`.
# `u` [meV/site], `c` [J/mol/K], `sz = <S^z>/N`, `chi = beta <<M^z M^z>>/N` [1/meV] (chi only at H = 0, see test).
# `test_slow_honeycomb_ctpq_reference_regeneration_and_24_sites` regenerates an independent-seed entry.
_HONEYCOMB18_T_K = (1.5, 2.0, 3.0, 5.0)
_HONEYCOMB18_CTPQ_REF: dict = {
    "heis_H0.0": {
        "u": (-0.22656837, -0.21219686, -0.17342262, -0.11846375), "u_err": (8.39e-05, 0.000396, 0.000498, 0.000168),
        "c": (1.96522, 3.45881, 3.53016, 1.93477), "c_err": (0.0652, 0.0659, 0.0287, 0.00869),
        "sz": (-8.4527e-07, -0.000387223, -0.000580344, -0.000248899), "sz_err": (0.00166, 0.00143, 0.00061, 0.00016),
        "chi": (0.190112, 0.227094, 0.268994, 0.266214), "chi_err": (0.00825, 0.00541, 0.0024, 0.00052),
    },
    "heis_H3.0": {
        "u": (-0.27243073, -0.25658455, -0.22814913, -0.18710361), "u_err": (0.000708, 0.000818, 0.000463, 0.000177),
        "c": (2.76271, 3.11276, 2.38831, 1.66688), "c_err": (0.0864, 0.0405, 0.0317, 0.00718),
        "sz": (0.184442, 0.18713, 0.187226, 0.171169), "sz_err": (0.00282, 0.0017, 0.000604, 0.000186),
        "chi": None, "chi_err": None,
    },
    "heis_H5.4": {
        "u": (-0.41302188, -0.40522608, -0.38804426, -0.35020077), "u_err": (0.000479, 0.000479, 0.000418, 0.000291),
        "c": (1.45017, 1.55675, 1.74788, 1.84056), "c_err": (0.0292, 0.0257, 0.0162, 0.008),
        "sz": (0.391851, 0.379439, 0.352274, 0.303516), "sz_err": (0.00223, 0.00182, 0.00124, 0.00057),
        "chi": None, "chi_err": None,
    },
    "heis_H6.6": {
        "u": (-0.53786385, -0.53054954, -0.51135751, -0.46636585), "u_err": (0.000614, 0.00089, 0.00112, 0.000875),
        "c": (1.20292, 1.59728, 2.04074, 2.20621), "c_err": (0.0742, 0.0611, 0.0348, 0.0223),
        "sz": (0.473753, 0.456238, 0.420822, 0.360852), "sz_err": (0.00234, 0.00261, 0.00233, 0.00129),
        "chi": None, "chi_err": None,
    },
    "xxz_H3.0": {
        "u": (-0.26925846, -0.2561777, -0.23277149, -0.19285392), "u_err": (0.000717, 0.000658, 0.000353, 0.000155),
        "c": (2.50185, 2.45357, 2.11337, 1.73186), "c_err": (0.0382, 0.0415, 0.0233, 0.00575),
        "sz": (0.276135, 0.278005, 0.263864, 0.221234), "sz_err": (0.00209, 0.00127, 0.000532, 0.000228),
        "chi": None, "chi_err": None,
    },
}


@unittest.skipIf(sse._try_load_sse_cpp() is None, "quantitative SSE validation needs the C++20 SSE extension")
class TestSSEQuantitativeValidation(unittest.TestCase):
    """Quantitative SSE QMC checks; tolerances are `n_sigma` combined error bars (+ stated systematic allowances)."""

    # ------------------------------------------------------------------------------------------------------------
    # 1. Same lattice / size / boundary as exact methods: YbCl3-type honeycomb Heisenberg & XXZ in a field
    # ------------------------------------------------------------------------------------------------------------
    def test_honeycomb_12site_field_scan_vs_exact_full_gibbs(self) -> None:
        """12-site (3 x 2) periodic honeycomb: SSE u, C, <S^z>, chi vs exact Gibbs ED, within 4 sigma.

        C, <S^z> and chi come from the conserved-S^z sector ED `exact_honeycomb_cluster_thermodynamics` (all sectors
        fully diagonalized) at every field; u from the dense full-spectrum `run_ftlm_thermodynamics(method="exact_full")`
        at one Heisenberg and the XXZ field (the two ED routes agree to machine precision on C, <S^z>, chi).
        Heisenberg cases use the YbCl3 setting (J = 0.421 meV, H || a with g = diag(3.68, 3.68, 2.44), i.e. the SSE
        quantization axis is rotated to x) against ED with the same Zeeman energy along z (SU(2) symmetry); the XXZ
        case (J_z = J_xy / 2) has H || c in both solvers, so the anisotropic vertex weights are exercised too.
        """
        temps = np.array([1.0, 1.5, 2.5, 4.0])
        cases = [("heis", 2.4, False), ("heis", 4.8, True), ("heis", 6.4, False), ("xxz", 3.0, True)]
        for k, (kind, h_t, dense_u) in enumerate(cases):
            j_z = _J_YB if kind == "heis" else 0.5 * _J_YB
            g_par = _G_A if kind == "heis" else 2.44
            sec = eq.exact_honeycomb_cluster_thermodynamics(temps, [h_t], l1=3, l2=2, J_xy_meV=_J_YB, J_z_meV=j_z, g_field=g_par)
            field = (h_t, 0.0, 0.0) if kind == "heis" else (0.0, 0.0, h_t)
            mc = eq.run_sse_thermodynamics(
                _honeycomb_graph(3, 2, j_xy=_J_YB, j_z=j_z).to_spec(), temps, field_tesla=field, g_tensor_override=_G_YB,
                n_therm=3000, n_sweeps=60000, n_bins=20, seed=1100 + k,
            )
            self.assertAlmostEqual(_g_parallel(mc, _G_YB), g_par, places=12)
            s = _sse_per_spin(mc, g_par)
            lab = f"12-site {kind} H={h_t} T"
            _assert_within_sigma(self, lab + " C", s["c"], s["c_err"], sec["specific_heat_J_per_mol_K"][:, 0])
            _assert_within_sigma(self, lab + " Sz", s["sz"], s["sz_err"], sec["magnetization_muB_per_ion"][:, 0] / g_par)
            chi_ex = sec["susceptibility_dMdH_muB_per_T"][:, 0] / (g_par * g_par * MUB_MEV_PER_T)
            _assert_within_sigma(self, lab + " chi", s["chi"], s["chi_err"], chi_ex)
            # Resolution guard: u to < 2e-3 meV (0.5 % of J) and S^z to < 1 % so agreement is not vacuous
            self.assertLess(float(np.max(s["u_err"])), 2.0e-3)
            self.assertLess(float(np.max(s["sz_err"] / (sec["magnetization_muB_per_ion"][:, 0] / g_par))), 1.0e-2)
            if dense_u:
                h_mev = g_par * MUB_MEV_PER_T * h_t
                ex = eq.run_ftlm_thermodynamics(  # dense NumPy Gibbs ED (dim 4096) is ~3x faster here than the C++ Lanczos path
                    _honeycomb_graph(3, 2, j_xy=_J_YB, j_z=j_z, b_field=(0.0, 0.0, h_mev)).to_spec(), temps,
                    method="exact_full", use_cpp=False, compute_susceptibility=False,
                )
                _assert_within_sigma(self, lab + " u", s["u"], s["u_err"], ex.internal_energy_per_site_meV)
                np.testing.assert_allclose(ex.specific_heat_J_per_mol_K, sec["specific_heat_J_per_mol_K"][:, 0], rtol=1.0e-8, atol=1.0e-10)

    def test_honeycomb_18site_field_scan_vs_u1_sector_ctpq_reference(self) -> None:
        """18-site (3 x 3) periodic honeycomb, YbCl3 setting (H || a), 0 <= H <= 6.6 T across H_s = 5.93 T, and an
        XXZ (J_z = J_xy / 2, Zeeman energy g_a mu_B 3 T along c) case: SSE u, C, <S^z> (all fields) and chi (H = 0) vs the stored equipoise
        U(1)-sector cTPQ reference on the identical cluster (`_HONEYCOMB18_CTPQ_REF`), within 4 combined sigma.

        In-field chi is not compared against `_HONEYCOMB18_CTPQ_REF` here: that stored historical reference
        predates the v0.18.0 finite-field longitudinal `FTLM`/`cTPQ` `chi_zz` canonical-subtraction fix
        (`V16-77`; previously biased low along a finite conserved field), so in-field chi is validated
        against exact ED (12 sites), exact few-magnon sectors (72 sites), exact dimers and the
        `int chi dh = Delta M` identity instead.
        """
        temps = np.asarray(_HONEYCOMB18_T_K)
        self.assertEqual(len(_HONEYCOMB18_CTPQ_REF), 5)
        for k, (key, ref) in enumerate(sorted(_HONEYCOMB18_CTPQ_REF.items())):
            kind, h_t = key.split("_H")[0], float(key.split("_H")[1])
            if kind == "heis":
                mc = eq.run_sse_thermodynamics(
                    _honeycomb_graph(3, 3, j_xy=_J_YB).to_spec(), temps, field_tesla=(h_t, 0.0, 0.0), g_tensor_override=_G_YB,
                    n_therm=4000, n_sweeps=100000, n_bins=25, seed=1800 + k,
                )
                s = _sse_per_spin(mc, _g_parallel(mc, _G_YB))
            else:  # XXZ: Zeeman energy g_a mu_B H applied along c (z) directly, as in the reference
                b_z = (0.0, 0.0, _G_A * MUB_MEV_PER_T * h_t)
                mc = eq.run_sse_thermodynamics(
                    _honeycomb_graph(3, 3, j_xy=_J_YB, j_z=0.5 * _J_YB, b_field=b_z).to_spec(), temps,
                    n_therm=4000, n_sweeps=100000, n_bins=25, seed=1800 + k,
                )
                s = _sse_per_spin(mc, 2.0)
            lab = f"18-site {key} T={temps.tolist()}"
            _assert_within_sigma(self, lab + " u", s["u"], s["u_err"], ref["u"], ref["u_err"])
            _assert_within_sigma(self, lab + " C", s["c"], s["c_err"], ref["c"], ref["c_err"])
            _assert_within_sigma(self, lab + " Sz", s["sz"], s["sz_err"], ref["sz"], ref["sz_err"])
            if ref.get("chi") is not None:
                _assert_within_sigma(self, lab + " chi", s["chi"], s["chi_err"], ref["chi"], ref["chi_err"])

    # ------------------------------------------------------------------------------------------------------------
    # 2. Exact limits
    # ------------------------------------------------------------------------------------------------------------
    def test_polarized_phase_matches_exact_few_magnon_sectors_and_free_magnon_gas(self) -> None:
        """H = 7.5 T > H_s (gap h - 3J = 0.335 meV = 3.9 K): on the 72-site (6 x 6) YbCl3 honeycomb, the 0-, 1- and
        2-magnon sectors are diagonalized exactly (dims 1, 72, 2556); at T <= 0.8 K the neglected >= 3-magnon weight
        (~ z_1^3 / 6, z_1 = sum_k exp(-beta w_k)) shifts <S^z>/N by < 0.3 sigma, so SSE u, <S^z>, chi must agree with
        the truncated exact Gibbs sums within 4 sigma, and u, <S^z> with the free one-magnon Bose gas (interaction
        corrections are O(z_1^2) there). The C fluctuation estimator is not tested here: its error bar
        (~ R sqrt(2 <n>) / N per sample, <n> dominated by the Zeeman constant) exceeds C itself by 10-100x.
        """
        l_cells, h_t = 6, 7.5
        n_sites = 2 * l_cells * l_cells
        temps = np.array([0.6, 0.7, 0.8])
        h_mev = _G_A * MUB_MEV_PER_T * h_t
        energies, sz_tot, w_k = _few_magnon_spectrum(n_sites, _honeycomb_bond_list(l_cells, l_cells), _J_YB, _J_YB, h_mev)
        self.assertAlmostEqual(float(np.min(w_k)), h_mev - 3.0 * _J_YB, places=10)  # exact one-magnon gap: H_s = 3J / (g mu_B)

        mc = eq.run_sse_thermodynamics(
            _honeycomb_graph(l_cells, l_cells, j_xy=_J_YB).to_spec(), temps, field_tesla=(h_t, 0.0, 0.0),
            g_tensor_override=_G_YB, n_therm=4000, n_sweeps=60000, n_bins=20, seed=2101,
        )
        s = _sse_per_spin(mc, _G_A)
        u_ex, sz_ex, chi_ex, u_free, sz_free, z1 = [], [], [], [], [], []
        for tk in temps:
            beta = 1.0 / (KB_MEV_PER_K * tk)
            wts = np.exp(-beta * (energies - energies.min()))
            zz = float(np.sum(wts))
            e_mean, s_mean = float(wts @ energies) / zz, float(wts @ sz_tot) / zz
            u_ex.append(e_mean / n_sites)
            sz_ex.append(s_mean / n_sites)
            chi_ex.append(beta * (float(wts @ sz_tot**2) / zz - s_mean * s_mean) / n_sites)
            occ = 1.0 / np.expm1(beta * w_k)
            sz_free.append(0.5 - float(np.sum(occ)) / n_sites)
            u_free.append((energies[0] + float(w_k @ occ)) / n_sites)
            z1.append(float(np.sum(np.exp(-beta * w_k))))
        z1 = np.asarray(z1)
        # Truncation guard: estimated >= 3-magnon shift of <S^z>/N stays below 0.3 sigma
        self.assertTrue(bool(np.all((z1**3 / 6.0) * 3.0 / n_sites < 0.3 * s["sz_err"])), msg=f"z1 = {z1}")
        # Sensitivity guard: the thermal magnon depletion 1/2 - <S^z>/N is resolved at >= 10 sigma
        self.assertTrue(bool(np.all((0.5 - np.asarray(sz_ex)) > 10.0 * s["sz_err"])))
        _assert_within_sigma(self, "polarized u vs exact 0-2 magnon", s["u"], s["u_err"], u_ex)
        _assert_within_sigma(self, "polarized Sz vs exact 0-2 magnon", s["sz"], s["sz_err"], sz_ex)
        _assert_within_sigma(self, "polarized chi vs exact 0-2 magnon", s["chi"], s["chi_err"], chi_ex)
        _assert_within_sigma(self, "polarized u vs free magnon gas", s["u"], s["u_err"], u_free)
        _assert_within_sigma(self, "polarized Sz vs free magnon gas", s["sz"], s["sz_err"], sz_free)

    def test_decoupled_xxz_dimers_exact_partition_function(self) -> None:
        """16 decoupled XXZ dimers (J_xy = 1, J_z = 1.5 meV, h = 0.6 meV along z): exact 4-level Gibbs u, C, <S^z>, chi."""
        j_xy, j_z, h = 1.0, 1.5, 0.6
        graph = eq.CrystalSpinGraph.from_unit_cell(
            bravais_vectors=[[1.0, 0.0]], sublattice_positions=[[0.0, 0.0], [0.0, 0.5]],
            unit_cell_bonds=[(0, 1, (0,), np.diag([j_xy, j_xy, j_z]))], shape=(16,), bc="periodic", B_field=(0.0, 0.0, h),
        )
        t_red = np.array([0.15, 0.3, 0.6, 1.0, 2.0])
        mc = eq.run_sse_thermodynamics(graph.to_spec(), t_red / KB_MEV_PER_K, n_therm=3000, n_sweeps=80000, n_bins=20, seed=2201)
        s = _sse_per_spin(mc, 2.0)
        lev = np.array([-j_z / 4.0 - j_xy / 2.0, -j_z / 4.0 + j_xy / 2.0, j_z / 4.0 - h, j_z / 4.0 + h])
        mz = np.array([0.0, 0.0, 1.0, -1.0])
        u_ex, c_ex, sz_ex, chi_ex = [], [], [], []
        for beta in 1.0 / t_red:
            p = np.exp(-beta * (lev - lev.min()))
            p /= p.sum()
            u_ex.append(0.5 * p @ lev)
            c_ex.append(0.5 * R_GAS_J_PER_MOL_K * beta * beta * (p @ lev**2 - (p @ lev) ** 2))
            sz_ex.append(0.5 * p @ mz)
            chi_ex.append(0.5 * beta * (p @ mz**2 - (p @ mz) ** 2))
        _assert_within_sigma(self, "dimer u", s["u"], s["u_err"], u_ex)
        _assert_within_sigma(self, "dimer C", s["c"], s["c_err"], c_ex)
        _assert_within_sigma(self, "dimer Sz", s["sz"], s["sz_err"], sz_ex)
        _assert_within_sigma(self, "dimer chi", s["chi"], s["chi_err"], chi_ex)

    def test_heisenberg_chain_bethe_ansatz_magnetization_and_qtm_extrema(self) -> None:
        """S = 1/2 Heisenberg chain (J = 1 meV):
        (a) T = 0 Bethe-ansatz M(h), e(h) (solved here; self-checked against e(0) = 1/4 - ln 2 and h_s = 2J) vs SSE on
            L = 64 at T = 0.02 J, tolerance 4 sigma + 0.1/L in m (finite-L/T smearing of the 1/L magnetization steps,
            measured <= 0.07/L at L = 64, 128) and 4 sigma + 5e-4 J in e (finite-size + thermal ~ pi v (1/L^2 + T^2/v^2) / 6);
            at h = 2.2 J > h_s the chain is fully polarized;
        (b) Bethe-ansatz/QTM extrema (Johnston et al., PRB 61, 9558 (2000)): C/(N k_B) = 0.3497121 at T = 0.48028487 J
            and chi J / (N g^2 mu_B^2) = 0.14692628 at T = 0.6408510 J, on L = 128 within 4 sigma.
        """
        _, _, e_inf = _bethe_ansatz_xxx_point(8.0)
        self.assertAlmostEqual(e_inf, 0.25 - math.log(2.0), places=8)
        self.assertAlmostEqual(_bethe_ansatz_xxx_point(1.0e-3)[0], 2.0, places=3)

        n_l, t_j = 64, 0.02
        for k, h in enumerate((0.5, 1.0, 1.5, 2.2)):
            mc = eq.run_sse_thermodynamics(
                _chain_graph(n_l, h=h).to_spec(), [t_j / KB_MEV_PER_K], n_therm=2000, n_sweeps=12000, n_bins=12, seed=2301 + k
            )
            m_ba, e_ba = _bethe_ansatz_xxx_at_field(h) if h < 2.0 else (0.5, 0.25 - 0.5 * h)
            m_mc, m_err = mc.magnetization_per_site_muB / 2.0, mc.magnetization_err_muB / 2.0
            _assert_within_sigma(self, f"chain BA m(h={h})", m_mc, m_err, m_ba, abs_tol=0.1 / n_l)
            _assert_within_sigma(self, f"chain BA e(h={h})", mc.internal_energy_per_site_meV, mc.internal_energy_err_meV, e_ba, abs_tol=5.0e-4)

        t_c, t_chi = 0.48028487, 0.6408510
        mc = eq.run_sse_thermodynamics(
            _chain_graph(128).to_spec(), np.array([t_c, t_chi]) / KB_MEV_PER_K, n_therm=3000, n_sweeps=100000, n_bins=20, seed=2311
        )
        s = _sse_per_spin(mc, 2.0)
        _assert_within_sigma(self, "chain C_max", s["c"][0] / R_GAS_J_PER_MOL_K, s["c_err"][0] / R_GAS_J_PER_MOL_K, 0.3497121235)
        _assert_within_sigma(self, "chain chi_max", s["chi"][1], s["chi_err"][1], 0.146926279)
        self.assertLess(float(s["chi_err"][1]), 1.0e-3)

    # ------------------------------------------------------------------------------------------------------------
    # 3. Literature numbers that test the estimators
    # ------------------------------------------------------------------------------------------------------------
    def test_honeycomb_heisenberg_ground_state_energy_extrapolation(self) -> None:
        """Honeycomb S = 1/2 Heisenberg E_0/N: SSE at beta J = 2L on L x L (N = 72..288), fit E(N) = E_0 + a N^{-3/2},
        vs E_0 = -0.363035(13) J per bond = -0.54455(2) J per site (Löw, Condens. Matter Phys. 12, 497 (2009);
        Reger, Riera & Young 1989: -0.3630(3) per bond), within 4 combined sigma (literature sigma 2e-4 taken)."""
        sizes = np.array([6, 8, 10, 12])
        e_l, e_err = [], []
        for L in sizes:
            mc = eq.run_sse_thermodynamics(
                _honeycomb_graph(int(L), int(L), j_xy=1.0).to_spec(), [1.0 / (2.0 * L * KB_MEV_PER_K)],
                n_therm=2000, n_sweeps=20000, n_bins=20, seed=2400 + int(L),
            )
            e_l.append(float(mc.internal_energy_per_site_meV[0]))
            e_err.append(float(mc.internal_energy_err_meV[0]))
        e_l, e_err = np.asarray(e_l), np.asarray(e_err)
        n_s = 2.0 * sizes.astype(np.float64) ** 2
        design = np.vstack([np.ones_like(n_s), n_s**-1.5]).T / e_err[:, None]
        coef, *_ = np.linalg.lstsq(design, e_l / e_err, rcond=None)
        e0_err = math.sqrt(float(np.linalg.inv(design.T @ design)[0, 0]))
        _assert_within_sigma(self, "honeycomb E0/N", coef[0], e0_err, 1.5 * -0.363035, 2.0e-4)
        self.assertLess(e0_err, 5.0e-4)

    def test_layered_square_lattice_rpa_tn_vs_yasuda_qmc(self) -> None:
        """Quasi-2D (layered square lattice) S = 1/2 Heisenberg: `estimate_quasi2d_neel_temperature` on 2D SSE
        chi_perp(L = 16, 32) with z_perp = 2 and alpha_rpa = k_2 = 0.65 (Yasuda et al., PRL 94, 217201 (2005):
        zeta = 1 / (J' chi_s(T_N)) = k_2 z_2, k_2 = 0.65) vs their direct-QMC T_N/J = 0.4915 (J' = 0.1 J) and
        0.4267 (J' = 0.05 J) [Table I, T_N / J S(S+1) x 3/4], within 1.5 %. The per-spin chi_perp convention is
        verified implicitly: SSE chi_s(T_N^Yasuda) gives zeta = 1.28-1.31 at L = 64. Note: the default
        alpha_rpa = 0.80 gives T_N 3.4-5.3 % above Yasuda's QMC for these J'."""
        temps = np.array([0.39, 0.42, 0.45, 0.48, 0.51, 0.55, 0.60]) / KB_MEV_PER_K
        r16 = eq.run_sse_thermodynamics(_square_graph(16).to_spec(), temps, n_therm=1500, n_sweeps=8000, n_bins=16, seed=2501)
        r32 = eq.run_sse_thermodynamics(_square_graph(32).to_spec(), temps, n_therm=1500, n_sweeps=8000, n_bins=16, seed=2502)
        for j_p, tn_yasuda in ((0.1, 0.6553 * 0.75), (0.05, 0.5689 * 0.75)):
            q = eq.estimate_quasi2d_neel_temperature(r32, j_p, sse_2d_small=r16, z_perp=2, alpha_rpa=0.65)
            self.assertEqual(q.regime, "direct_qmc_crossing")
            tn = q.neel_temperature_K * KB_MEV_PER_K
            self.assertLess(abs(tn / tn_yasuda - 1.0), 0.015, msg=f"J'={j_p}: T_N^RPA = {tn:.4f} J vs Yasuda {tn_yasuda:.4f} J")

    # ------------------------------------------------------------------------------------------------------------
    # 4. Identities between independent estimators
    # ------------------------------------------------------------------------------------------------------------
    def test_thermodynamic_identities_between_independent_estimators(self) -> None:
        """72-site YbCl3 honeycomb (H || a), canted phase H_1 = 3.0 T -> H_2 = 5.4 T, T_1 = 1.5 K -> T_2 = 4.0 K.
        Integral (8-point Gauss-Legendre) forms, all sides from independent Markov chains, each within 4 sigma:
          (i)   u(T_2) - u(T_1) = int C dT                         [energy vs Var(n) specific-heat estimator]
          (ii)  <S^z>(h_2) - <S^z>(h_1) = int chi dh                [S^z vs <<M M>> fluctuation estimator]
          (iii) Maxwell (dM/dT)_H = (dS/dH)_T on the (T, H) rectangle with S from int C/T dT:
                Delta_H S(T_2) - Delta_H S(T_1) = int_{T_1}^{T_2} [C(T, h_2) - C(T, h_1)] / T dT, where
                Delta_H S(T) = beta [u(h_2) - u(h_1) + int_{h_1}^{h_2} <S^z> dh]  (F = U - TS, dF/dh = -<S^z>)
          (iv)  mixed second derivatives of ln Z: d(beta <S^z>)/d beta = -du/dh, integrated over the rectangle.
        No high-T sum rule (S(inf) = R ln 2, U(inf) = 0) enters any side.
        """
        l_cells = 6
        spec = _honeycomb_graph(l_cells, l_cells, j_xy=_J_YB).to_spec()
        t1, t2, hf1, hf2 = 1.5, 4.0, 3.0, 5.4
        tesla_to_mev = _G_A * MUB_MEV_PER_T
        x_gl, w_gl = np.polynomial.legendre.leggauss(8)
        node = lambda a, b: (0.5 * (b - a) * x_gl + 0.5 * (a + b), 0.5 * (b - a) * w_gl)
        t_nodes, t_w = node(t1, t2)
        b_nodes, b_w = node(1.0 / (KB_MEV_PER_K * t2), 1.0 / (KB_MEV_PER_K * t1))
        h_nodes, h_w = node(hf1 * tesla_to_mev, hf2 * tesla_to_mev)

        def run(temps, h_t, seed, sweeps=40000):
            r = eq.run_sse_thermodynamics(
                spec, np.asarray(temps), field_tesla=(h_t, 0.0, 0.0), g_tensor_override=_G_YB,
                n_therm=2000, n_sweeps=sweeps, n_bins=20, seed=seed,
            )
            return _sse_per_spin(r, _G_A)

        # Endpoint fields: T_1, T_2, the C/T nodes and the beta nodes (one chain per temperature)
        t_all = np.concatenate([[t1, t2], t_nodes, 1.0 / (KB_MEV_PER_K * b_nodes)])
        edge = {hf: run(t_all, hf, 2600 + i, sweeps=80000) for i, hf in enumerate((hf1, hf2))}
        # Interior Gauss-Legendre fields at T_1 and T_2
        mid = [run([t1, t2], hm / tesla_to_mev, 2610 + k) for k, hm in enumerate(h_nodes)]
        sl_t = slice(2, 10)
        sl_b = slice(10, 18)

        for hf in (hf1, hf2):  # (i)
            e = edge[hf]
            lhs, lhs_e = e["u"][1] - e["u"][0], math.hypot(e["u_err"][0], e["u_err"][1])
            rhs = KB_MEV_PER_K * float(t_w @ e["c"][sl_t]) / R_GAS_J_PER_MOL_K
            rhs_e = KB_MEV_PER_K * math.sqrt(float(t_w**2 @ e["c_err"][sl_t] ** 2)) / R_GAS_J_PER_MOL_K
            _assert_within_sigma(self, f"(i) Delta u vs int C dT at H={hf}", lhs, lhs_e, rhs, rhs_e)
            self.assertGreater(abs(lhs), 10.0 * math.hypot(lhs_e, rhs_e))

        sz_mid = np.array([[m["sz"][i] for m in mid] for i in range(2)])
        sz_mid_e = np.array([[m["sz_err"][i] for m in mid] for i in range(2)])
        chi_mid = np.array([[m["chi"][i] for m in mid] for i in range(2)])
        chi_mid_e = np.array([[m["chi_err"][i] for m in mid] for i in range(2)])
        for i in range(2):  # (ii)
            lhs = edge[hf2]["sz"][i] - edge[hf1]["sz"][i]
            lhs_e = math.hypot(edge[hf2]["sz_err"][i], edge[hf1]["sz_err"][i])
            rhs, rhs_e = float(h_w @ chi_mid[i]), math.sqrt(float(h_w**2 @ chi_mid_e[i] ** 2))
            _assert_within_sigma(self, f"(ii) Delta Sz vs int chi dh at T={(t1, t2)[i]}", lhs, lhs_e, rhs, rhs_e)

        ds, ds_e = [], []  # (iii)
        for i, tk in enumerate((t1, t2)):
            beta = 1.0 / (KB_MEV_PER_K * tk)
            ds.append(beta * (edge[hf2]["u"][i] - edge[hf1]["u"][i] + float(h_w @ sz_mid[i])))
            ds_e.append(beta * math.sqrt(edge[hf2]["u_err"][i] ** 2 + edge[hf1]["u_err"][i] ** 2 + float(h_w**2 @ sz_mid_e[i] ** 2)))
        lhs, lhs_e = ds[1] - ds[0], math.hypot(ds_e[0], ds_e[1])
        dc = (edge[hf2]["c"][sl_t] - edge[hf1]["c"][sl_t]) / R_GAS_J_PER_MOL_K
        dc_e = np.hypot(edge[hf2]["c_err"][sl_t], edge[hf1]["c_err"][sl_t]) / R_GAS_J_PER_MOL_K
        rhs, rhs_e = float(t_w @ (dc / t_nodes)), math.sqrt(float(t_w**2 @ (dc_e / t_nodes) ** 2))
        _assert_within_sigma(self, "(iii) Maxwell: Delta S from (u, M) vs int Delta C / T dT", lhs, lhs_e, rhs, rhs_e)
        self.assertGreater(abs(lhs), 3.0 * math.hypot(lhs_e, rhs_e))

        b_end = (1.0 / (KB_MEV_PER_K * t2), 1.0 / (KB_MEV_PER_K * t1))  # (iv): index 1 = T_2 = beta_1, index 0 = T_1 = beta_2
        lhs = b_end[1] * float(h_w @ sz_mid[0]) - b_end[0] * float(h_w @ sz_mid[1])
        lhs_e = math.hypot(b_end[1] * math.sqrt(float(h_w**2 @ sz_mid_e[0] ** 2)), b_end[0] * math.sqrt(float(h_w**2 @ sz_mid_e[1] ** 2)))
        du = edge[hf2]["u"][sl_b] - edge[hf1]["u"][sl_b]
        du_e = np.hypot(edge[hf2]["u_err"][sl_b], edge[hf1]["u_err"][sl_b])
        rhs, rhs_e = -float(b_w @ du), math.sqrt(float(b_w**2 @ du_e**2))
        _assert_within_sigma(self, "(iv) d(beta Sz)/d beta = -du/dh", lhs, lhs_e, rhs, rhs_e)
        self.assertGreater(abs(lhs), 10.0 * math.hypot(lhs_e, rhs_e))


    # ------------------------------------------------------------------------------------------------------------
    # Slow (EQUIPOISE_SLOW_TESTS=1): finite-size-scaling literature checks and the interlayer-RPA T_N study
    # ------------------------------------------------------------------------------------------------------------
    @unittest.skipUnless(_RUN_SLOW, _SLOW_REASON)
    def test_slow_honeycomb_ctpq_reference_regeneration(self) -> None:
        """Regenerates the stored 18-site H = 5.4 T cTPQ reference with an independent seed and 8 samples
        (~1-2 min on one core) and checks it against the stored entry within 4 combined sigma (provenance check)."""
        h_mev = _G_A * MUB_MEV_PER_T * 5.4
        ref = _HONEYCOMB18_CTPQ_REF["heis_H5.4"]
        tp = eq.run_tpq_thermodynamics(
            _honeycomb_graph(3, 3, j_xy=_J_YB, b_field=(0.0, 0.0, h_mev)).to_spec(), list(_HONEYCOMB18_T_K),
            ensemble="ctpq", use_u1_sectors=True, n_samples=8, seed=7, compute_susceptibility=False,
        )
        _assert_within_sigma(self, "cTPQ regen u", tp.internal_energy_per_site_meV, tp.internal_energy_err_meV, ref["u"], ref["u_err"])
        _assert_within_sigma(self, "cTPQ regen C", tp.specific_heat_J_per_mol_K, tp.specific_heat_err_J_per_mol_K, ref["c"], ref["c_err"])
        _assert_within_sigma(
            self, "cTPQ regen Sz", tp.magnetization_per_site_muB[:, 2] / 2.0, tp.magnetization_err_muB[:, 2] / 2.0, ref["sz"], ref["sz_err"]
        )

    @unittest.skipUnless(_RUN_SLOW, _SLOW_REASON)
    def test_slow_honeycomb_staggered_magnetization_and_energy_extrapolation(self) -> None:
        """Honeycomb S = 1/2 Heisenberg on L x L, L = 8..20 (N <= 800), beta J = 2L (~4 min):
        m_s^2(L) = 3 <(M_s^z)^2> / N^2 = 3 S_zz(Q) / N fitted to m_s^2 + a/L + b/L^2 vs m_s = 0.2681(8)
        (Löw 2009; Castro et al., PRB 73, 054422 (2006): 0.2677(6); Jiang 2008: 0.2688(3)), and E_0/N
        (fit E_0 + a N^{-3/2}) vs -0.54455(20); both within 4 combined sigma."""
        sizes = np.array([8, 10, 12, 14, 16, 20])
        e_l, e_err, m2, m2_err = [], [], [], []
        for L in sizes:
            mc = eq.run_sse_thermodynamics(
                _honeycomb_graph(int(L), int(L), j_xy=1.0).to_spec(), [1.0 / (2.0 * L * KB_MEV_PER_K)],
                n_therm=3000, n_sweeps=30000, n_bins=20, seed=2700 + int(L),
            )
            n_s = float(mc.num_sites)
            e_l.append(float(mc.internal_energy_per_site_meV[0]))
            e_err.append(float(mc.internal_energy_err_meV[0]))
            m2.append(3.0 * float(mc.staggered_structure_factor_zz[0]) / n_s)
            m2_err.append(3.0 * float(mc.staggered_structure_factor_err[0]) / n_s)
        e_l, e_err, m2, m2_err = map(np.asarray, (e_l, e_err, m2, m2_err))
        inv_l = 1.0 / sizes.astype(np.float64)
        design = np.vstack([np.ones_like(inv_l), inv_l, inv_l**2]).T / m2_err[:, None]
        coef, *_ = np.linalg.lstsq(design, m2 / m2_err, rcond=None)
        m_s = math.sqrt(coef[0])
        m_s_err = 0.5 * math.sqrt(float(np.linalg.inv(design.T @ design)[0, 0])) / m_s
        _assert_within_sigma(self, "honeycomb m_s", m_s, m_s_err, 0.2681, 0.0008)
        self.assertLess(m_s_err, 0.006)
        n_s = 2.0 * sizes.astype(np.float64) ** 2
        design = np.vstack([np.ones_like(n_s), n_s**-1.5]).T / e_err[:, None]
        coef, *_ = np.linalg.lstsq(design, e_l / e_err, rcond=None)
        _assert_within_sigma(self, "honeycomb E0/N (L=8..20)", coef[0], math.sqrt(float(np.linalg.inv(design.T @ design)[0, 0])), -0.5445525, 2.0e-4)

    @unittest.skipUnless(_RUN_SLOW, _SLOW_REASON)
    def test_slow_square_xy_bkt_temperature_from_log_corrected_stiffness_scaling(self) -> None:
        """S = 1/2 square-lattice XY model (J_xy = 1, J_z = 0), L = 8..32 (~2 min): at each T the winding stiffness is
        fitted to the Weber-Minnhagen form pi rho_s / (2T) = A(T) [1 + 1 / (2 ln(L / L_0))] (Harada & Kawashima,
        JPSJ 67, 2768 (1998), eq. 46), and T_KT is where A(T) = 1; compared with T_KT = 0.3427(2) J within 4 combined
        sigma (sigma from a parametric bootstrap). The single-size universal-jump crossing pi rho_s / (2T) = 1, which is
        what `estimate_quasi2d_neel_temperature` uses for T_BKT, overestimates T_KT at every L here (log correction;
        about +6 % at L = 16 and +3 % at L = 32)."""
        temps_j = np.round(np.arange(0.320, 0.3701, 0.005), 4)
        sizes = (8, 12, 16, 24, 32)
        y, y_err = {}, {}
        for L in sizes:
            mc = eq.run_sse_thermodynamics(
                _square_graph(L, j_xy=1.0, j_z=0.0).to_spec(), temps_j / KB_MEV_PER_K,
                n_therm=2000, n_sweeps=20000, n_bins=20, seed=2800 + L,
            )
            y[L] = math.pi * mc.spin_stiffness_2d_meV / (2.0 * temps_j)
            y_err[L] = math.pi * mc.spin_stiffness_2d_err_meV / (2.0 * temps_j)
        ln_l = np.log(np.asarray(sizes, dtype=np.float64))
        ln_l0_grid = np.linspace(-6.0, 1.5, 751)

        def t_kt(rng=None):
            amp = []
            for i in range(temps_j.size):
                yy = np.array([y[L][i] for L in sizes])
                ee = np.array([y_err[L][i] for L in sizes])
                if rng is not None:
                    yy = yy + rng.normal(size=yy.size) * ee
                best = (math.inf, 0.0)
                for ln_l0 in ln_l0_grid:
                    if np.any(ln_l - ln_l0 <= 0.3):
                        continue
                    g = 1.0 + 1.0 / (2.0 * (ln_l - ln_l0))
                    a = float(np.sum(yy * g / ee**2) / np.sum(g * g / ee**2))
                    c = float(np.sum(((yy - a * g) / ee) ** 2))
                    if c < best[0]:
                        best = (c, a)
                amp.append(best[1])
            slope, icpt = np.polyfit(temps_j, np.asarray(amp) - 1.0, 1)
            return -icpt / slope

        t_est = t_kt()
        rng = np.random.default_rng(2026)
        t_err = float(np.std([t_kt(rng) for _ in range(40)]))
        _assert_within_sigma(self, "square XY T_KT", t_est, t_err, 0.3427, 0.0002)
        self.assertLess(t_err, 0.003)
        # Naive single-size jump crossing lies above T_KT: at T = 0.345 J > T_KT every L still has
        # pi rho_s / (2T) > 1 by > 4 sigma (positive log correction 1 / (2 ln(L / L_0)))
        i_345 = int(np.argmin(np.abs(temps_j - 0.345)))
        for L in sizes:
            self.assertGreater(y[L][i_345] - 1.0, 4.0 * y_err[L][i_345], msg=f"L={L}")

    @unittest.skipUnless(_RUN_SLOW, _SLOW_REASON)
    def test_slow_cubic_heisenberg_neel_temperature_from_winding_crossing(self) -> None:
        """3D simple-cubic S = 1/2 Heisenberg AF, L = 6, 8, 10 (~1 min): `estimate_3d_sse_winding_crossing` of <W^2>
        for (6, 8) and (8, 10) vs T_N = 0.946(1) J (Sandvik, PRL 80, 5196 (1998)) within 4 combined sigma."""
        temps_j = np.round(np.arange(0.90, 1.001, 0.01), 3)
        runs = {
            L: eq.run_sse_thermodynamics(
                _cubic_graph(L).to_spec(), temps_j / KB_MEV_PER_K, n_therm=2000, n_sweeps=20000, n_bins=20, seed=2900 + L
            )
            for L in (6, 8, 10)
        }
        for a, b in ((6, 8), (8, 10)):
            cr = eq.estimate_3d_sse_winding_crossing(runs[a], float(a), runs[b], float(b), channel="xy")
            self.assertTrue(cr["crossed"])
            _assert_within_sigma(
                self, f"cubic T_N crossing ({a},{b})", cr["neel_temperature_K"] * KB_MEV_PER_K,
                cr["neel_temperature_err_K"] * KB_MEV_PER_K, 0.946, 0.001,
            )

    @unittest.skipUnless(_RUN_SLOW, _SLOW_REASON)
    def test_slow_layered_square_lattice_rpa_tn_down_to_jperp_0p01(self) -> None:
        """As the fast Yasuda check, with 2D L = 24, 48 (~1.5 min) and J'/J = 0.1, 0.05, 0.02, 0.01
        (Yasuda T_N/J = 0.4915, 0.4267, 0.3635, 0.3264); J' = 0.01 needs the Chakravarty-Halperin-Nelson
        continuation below the converged window. Tolerance 1.5 % with alpha_rpa = 0.65."""
        temps = np.array([0.30, 0.33, 0.36, 0.39, 0.42, 0.45, 0.48, 0.51, 0.55, 0.60]) / KB_MEV_PER_K
        r24 = eq.run_sse_thermodynamics(_square_graph(24).to_spec(), temps, n_therm=1500, n_sweeps=8000, n_bins=16, seed=3001)
        r48 = eq.run_sse_thermodynamics(_square_graph(48).to_spec(), temps, n_therm=1500, n_sweeps=8000, n_bins=16, seed=3002)
        for j_p, tn_s1 in ((0.1, 0.6553), (0.05, 0.5689), (0.02, 0.48463), (0.01, 0.43515)):
            q = eq.estimate_quasi2d_neel_temperature(r48, j_p, sse_2d_small=r24, z_perp=2, alpha_rpa=0.65)
            tn = q.neel_temperature_K * KB_MEV_PER_K
            self.assertLess(abs(tn / (0.75 * tn_s1) - 1.0), 0.015, msg=f"J'={j_p}: {tn:.4f} J vs {0.75 * tn_s1:.4f} J ({q.regime})")

    @unittest.skipUnless(_RUN_SLOW, _SLOW_REASON)
    def test_slow_interlayer_rpa_vs_direct_3d_stacked_honeycomb_tn(self) -> None:
        """YbCl3 honeycomb at H = 3.6 T || a (field-induced U(1) BEC): quasi-2D RPA T_N from 2D (6 x 6, 12 x 12) worm
        chi_perp with the default alpha_rpa = 0.80 vs direct 3D AA-stacked SSE winding crossing (4^3 vs 6^3 cells)
        at J_perp/J = 0.05, 0.1, 0.2 (~1.5 min). Tolerance: 4 sigma_3D + 6 % T_3D (RPA systematic; measured -1.3 %,
        +3.4 %, +4.8 %, i.e. the error grows with J_perp, and the alpha that would reproduce the 3D T_N is 0.85, 0.71,
        0.70; Yasuda's square-lattice k_2 = 0.65).

        Extrapolation to J_perp/J ~ 1e-5 (YbCl3), where no direct 3D check is possible: chi_crit = 1/(alpha z J_perp)
        lies ~3 decades above the measured chi_perp, T_N comes from the Kosterlitz-Hikami continuation and is
        pinned close to T_BKT, and its dependence on alpha is weak (asserted: < 1 % for alpha = 0.65..1.0, versus 9-15 % at
        J_perp/J = 0.05-0.2). The error there is set by T_BKT and the KT scale b instead: T_BKT is taken from the
        single-size jump crossing rho_s = 2T/pi, which on the square XY model overestimates T_KT by +3 % (L = 32) to
        +6 % (L = 16) because of the log correction (see the XY test), so the quasi-2D T_N inherits an upward bias of
        that order at L = 12 unless T_BKT is passed in from a log-corrected finite-size analysis (`t_bkt_K`).
        """
        h_t = 3.6
        sp6 = eq.SpinModelSpec(family="kitaev_heisenberg", l1=6, l2=6, boundary="torus", J=_J_YB, K=0.0)
        sp12 = eq.SpinModelSpec(family="kitaev_heisenberg", l1=12, l2=12, boundary="torus", J=_J_YB, K=0.0)
        t2d = np.array([0.30, 0.55, 0.82, 1.0, 1.1, 1.2, 1.32, 1.45, 1.55, 1.7, 1.85, 2.0, 2.2, 2.4])
        kw = dict(field_tesla=(h_t, 0.0, 0.0), g_tensor_override=_G_YB, n_therm=1000, n_sweeps=4000, n_bins=8)
        r6 = eq.run_sse_thermodynamics(sp6, t2d, seed=3101, **kw)
        r12 = eq.run_sse_thermodynamics(sp12, t2d, seed=3102, **kw)
        t3d = np.array([1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.25])
        alpha_spread = {}
        for k, jr in enumerate((0.05, 0.1, 0.2)):
            g4 = sse.build_stacked_honeycomb_3d_graph(4, 4, 4, J_xy=_J_YB, J_perp_xy=jr * _J_YB, g_tensor=_G_YB)
            g6 = sse.build_stacked_honeycomb_3d_graph(6, 6, 6, J_xy=_J_YB, J_perp_xy=jr * _J_YB, g_tensor=_G_YB)
            a = eq.run_sse_thermodynamics(g4.to_spec(), t3d, seed=3110 + k, **kw)
            b = eq.run_sse_thermodynamics(g6.to_spec(), t3d, seed=3120 + k, **kw)
            cr = eq.estimate_3d_sse_winding_crossing(a, 4.0, b, 6.0, channel="xy")
            self.assertTrue(cr["crossed"])
            t3, t3_err = float(cr["neel_temperature_K"]), float(cr["neel_temperature_err_K"])
            q = eq.estimate_quasi2d_neel_temperature(r12, jr * _J_YB, sse_2d_small=r6)
            self.assertEqual(q.regime, "direct_qmc_crossing")
            self.assertLess(abs(q.neel_temperature_K - t3), 4.0 * t3_err + 0.06 * t3, msg=f"J_perp/J={jr}: RPA {q.neel_temperature_K:.4f} K vs 3D {t3:.4f}({t3_err:.4f}) K")
            tns = [eq.estimate_quasi2d_neel_temperature(r12, jr * _J_YB, sse_2d_small=r6, alpha_rpa=al).neel_temperature_K for al in (0.65, 1.0)]
            alpha_spread[jr] = (tns[1] - tns[0]) / q.neel_temperature_K
        q5 = [eq.estimate_quasi2d_neel_temperature(r12, 1.0e-5 * _J_YB, sse_2d_small=r6, alpha_rpa=al) for al in (0.65, 0.80, 1.0)]
        self.assertTrue(all(qq.regime == "kosterlitz_bkt_rg_continuation" for qq in q5))
        spread_5 = (q5[2].neel_temperature_K - q5[0].neel_temperature_K) / q5[1].neel_temperature_K
        self.assertLess(spread_5, 0.01)
        self.assertGreater(min(alpha_spread.values()), 5.0 * spread_5)
        self.assertGreater(q5[1].neel_temperature_K, q5[1].bkt_temperature_2d_K)

    def test_stage7_audit_guardrails_and_decoupled_3d_crossing(self) -> None:
        # definition: sign-problem audit must refuse DM, off-axis J_xz, and non-collinear fields while accepting frustrated Ising
        g_dm = eq.CrystalSpinGraph(
            4,
            [(i, (i + 1) % 4, np.array([[1.0, 0.3, 0.0], [-0.3, 1.0, 0.0], [0.0, 0.0, 1.0]])) for i in range(4)],
        )
        self.assertFalse(eq.audit_sse_sign_problem(g_dm.to_spec()).eligible)

        g_jxz = eq.CrystalSpinGraph(
            4,
            [(i, (i + 1) % 4, np.array([[1.0, 0.0, 0.25], [0.0, 1.0, 0.0], [0.25, 0.0, 1.0]])) for i in range(4)],
        )
        self.assertFalse(eq.audit_sse_sign_problem(g_jxz.to_spec()).eligible)

        g_nc = eq.CrystalSpinGraph(
            4,
            [(i, (i + 1) % 4, np.eye(3)) for i in range(4)],
            local_fields=[(0.0, 0.0, 0.4), (0.4, 0.0, 0.0), (0.0, 0.0, 0.4), (0.0, 0.4, 0.0)],
        )
        self.assertFalse(eq.audit_sse_sign_problem(g_nc.to_spec()).eligible)

        g_ising = eq.CrystalSpinGraph(
            3,
            [(i, (i + 1) % 3, np.diag([0.0, 0.0, 1.0])) for i in range(3)],
        )
        self.assertTrue(eq.audit_sse_sign_problem(g_ising.to_spec()).eligible)

        # analytic: decoupled 2D layers (J_perp = 0) have zero out-of-plane stiffness and must not report a 3D Neel crossing
        g_dec4 = sse.build_stacked_honeycomb_3d_graph(2, 2, 2, J_xy=1.0, J_perp_xy=0.0)
        g_dec6 = sse.build_stacked_honeycomb_3d_graph(3, 3, 2, J_xy=1.0, J_perp_xy=0.0)
        t_dec = np.array([2.0, 4.0, 8.0], dtype=np.float64)
        r_d4 = eq.run_sse_thermodynamics(g_dec4.to_spec(), t_dec, n_therm=200, n_sweeps=600, n_bins=6, seed=71)
        r_d6 = eq.run_sse_thermodynamics(g_dec6.to_spec(), t_dec, n_therm=200, n_sweeps=600, n_bins=6, seed=72)
        with self.assertWarns(UserWarning):
            cr_dec = eq.estimate_3d_sse_winding_crossing(r_d4, 2.0, r_d6, 3.0, channel="xy")
        self.assertFalse(cr_dec["crossed"])
        self.assertTrue(math.isnan(float(cr_dec["neel_temperature_K"])))


if __name__ == "__main__":
    unittest.main()
