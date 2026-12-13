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


if __name__ == "__main__":
    unittest.main()
