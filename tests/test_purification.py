# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Verification suite for Finite-Temperature MPS Purification & Ancilla-Gauge Benchmarking
(`equipoise.purification`):

  1. Machine-precision check of `exact_xx_open_chain_thermodynamics` against `exact_full` ED,
     and `U(1)`-block TEBD purification convergence.
  2. `[H, M_a] != 0`-safe Kubo susceptibility cross-checks against `run_ftlm_thermodynamics(exact_full)`
     on large-`D` Spin-1 chains (`[H, M_z] == 0` vs `[H, M_x] != 0` Van Vleck plateau), frustrated
     anisotropic `jkgamma_j3` clusters (`hybrid_w1_tdvp2`), and bilateral Choi-conjugate
     `C_flux (x) C_flux^*` physical frames on magnetic-field Kitaev clusters.
  3. 1D Heisenberg / XXZ ancilla-gauge gatekeeper benchmark (`standard_dense`, `standard_u1_block`,
     `hauschild_u1_block`, `hauschild_u4`, `ancilla_clifford`, and equal-wall-time `U(1)` standard),
     verifying `drop_discrete_ancilla_clifford_use_hauschild`.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

if "equipoise" in sys.modules and getattr(sys.modules["equipoise"], "__file__", None) is None:
    del sys.modules["equipoise"]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import equipoise as eq
from equipoise.units import R_GAS_J_PER_MOL_K


class TestPurificationAndAncillaGauges(unittest.TestCase):
    def test_analytical_xx_exactness_and_u1_tebd_purification(self) -> None:
        sp_xx6 = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=6,
            boundary="open",
            Jx=2.0,
            Jy=2.0,
            Jz=0.0,
        )
        temps = [1.5, 5.0, 20.0, 150.0]
        ex = eq.exact_xx_open_chain_thermodynamics(6, temps, J_meV=2.0)
        ft = eq.run_ftlm_thermodynamics(sp_xx6, temps, method="exact_full")

        np.testing.assert_allclose(
            ex["internal_energy_per_site_meV"], ft.internal_energy_per_site_meV, atol=1.0e-13
        )
        np.testing.assert_allclose(
            ex["specific_heat_J_per_mol_K"], ft.specific_heat_J_per_mol_K, atol=1.0e-12
        )
        np.testing.assert_allclose(
            ex["entropy_J_per_mol_K"], ft.entropy_J_per_mol_K, atol=1.0e-13
        )
        np.testing.assert_allclose(
            ex["chi_zz_emu_per_mol"], ft.chi_kubo_tensor_emu_per_mol[:, 2, 2], atol=1.0e-13
        )

        pu = eq.run_purification_thermodynamics(
            sp_xx6, temps, chi_max=20, ancilla_gauge="none", use_u1_symmetry=True
        )
        self.assertTrue(pu.used_u1_symmetry)
        self.assertEqual(pu.kubo_axes_methods[2], "commuting_exact_covariance")
        np.testing.assert_allclose(
            pu.internal_energy_per_site_meV, ex["internal_energy_per_site_meV"], atol=1.5e-3
        )
        np.testing.assert_allclose(
            pu.chi_kubo_tensor_emu_per_mol[:, 2, 2], ex["chi_zz_emu_per_mol"], atol=1.5e-3
        )
        self.assertAlmostEqual(
            float(pu.entropy_J_per_mol_K[-1]), R_GAS_J_PER_MOL_K * math.log(2.0), delta=0.02
        )

    def test_noncommuting_kubo_spin1_van_vleck_jkgamma_and_choi_cflux(self) -> None:
        # 1. Gapped Spin-1 chain with large easy-plane D_aniso = 2.5 meV (L = 5 open, dim = 243)
        sp_s1 = eq.SpinModelSpec(
            family="spin1_haldane_chain",
            n_sites=5,
            boundary="open",
            J=1.0,
            D_aniso=2.5,
        )
        temps_s1 = [0.6, 3.0, 15.0, 600.0]
        ft_s1 = eq.run_ftlm_thermodynamics(sp_s1, temps_s1, method="exact_full")
        pu_s1 = eq.run_purification_thermodynamics(
            sp_s1, temps_s1, chi_max=24, ancilla_gauge="hauschild_u1"
        )
        self.assertTrue(pu_s1.used_u1_symmetry)
        self.assertEqual(
            pu_s1.kubo_axes_methods,
            (
                "trs_odd_finite_field_kubo",
                "trs_odd_finite_field_kubo",
                "commuting_exact_covariance",
            ),
        )
        # At T = 0.6 K: chi_zz -> 0 while transverse chi_xx saturates to finite Van Vleck plateau (~0.032 emu/mol)
        self.assertLess(float(pu_s1.chi_kubo_tensor_emu_per_mol[0, 2, 2]), 1.0e-5)
        self.assertAlmostEqual(
            float(pu_s1.chi_kubo_tensor_emu_per_mol[0, 0, 0]),
            float(ft_s1.chi_kubo_tensor_emu_per_mol[0, 0, 0]),
            delta=1.0e-3,
        )
        np.testing.assert_allclose(
            pu_s1.internal_energy_per_site_meV, ft_s1.internal_energy_per_site_meV, atol=6.0e-3
        )
        np.testing.assert_allclose(
            pu_s1.entropy_J_per_mol_K, ft_s1.entropy_J_per_mol_K, atol=1.5e-2
        )
        self.assertAlmostEqual(
            float(pu_s1.entropy_J_per_mol_K[-1]), R_GAS_J_PER_MOL_K * math.log(3.0), delta=0.02
        )

        # 2. Frustrated anisotropic 2x2 J-K-Gamma cylinder (P = 8, [H, M_a] != 0 on all 3 axes) + chi_VV
        vv_add = np.diag([1.2e-4, 1.2e-4, 2.5e-4])
        sp_jkg = eq.SpinModelSpec(
            family="jkgamma_j3",
            l1=2,
            l2=2,
            boundary="cylinder",
            J=-0.8,
            K=4.0,
            Gamma=1.8,
            g_ab=2.3,
            g_c=1.4,
        )
        temps_jkg = [6.0, 20.0, 60.0, 200.0]
        ft_jkg = eq.run_ftlm_thermodynamics(
            sp_jkg, temps_jkg, method="exact_full", van_vleck_chi_emu_per_mol=vv_add
        )
        pu_jkg = eq.run_purification_thermodynamics(
            sp_jkg,
            temps_jkg,
            chi_max=24,
            ancilla_gauge="hauschild_u4",
            van_vleck_chi_emu_per_mol=vv_add,
            verify_kubo_linearity=True,
        )
        self.assertEqual(pu_jkg.evolver_used, "hybrid_w1_tdvp2")
        self.assertIsNotNone(pu_jkg.kubo_linearity_max_rel_diff)
        self.assertLess(float(pu_jkg.kubo_linearity_max_rel_diff or 1.0), 2.5e-2)
        np.testing.assert_allclose(
            pu_jkg.internal_energy_per_site_meV, ft_jkg.internal_energy_per_site_meV, atol=8.0e-3
        )
        np.testing.assert_allclose(
            pu_jkg.chi_iso_emu_per_mol, ft_jkg.chi_iso_emu_per_mol, atol=2.0e-3
        )

        # 3. Bilateral Choi-conjugate C_flux (x) C_flux^* physical frame on [111]-field 2x2 Kitaev cylinder
        sp_kit = eq.SpinModelSpec(
            family="kitaev_honeycomb", l1=2, l2=2, boundary="cylinder", K=4.0, h111=0.15
        )
        temps_kit = [6.0, 25.0, 100.0]
        ft_kit = eq.run_ftlm_thermodynamics(sp_kit, temps_kit, method="exact_full")
        pu_kit_cf = eq.run_purification_thermodynamics(
            sp_kit,
            temps_kit,
            chi_max=28,
            ancilla_gauge="hauschild_u4",
            physical_frame="clifford_flux",
            compute_susceptibility=True,
        )
        self.assertEqual(pu_kit_cf.kubo_axes_methods[0], "centered_finite_field_kubo")
        np.testing.assert_allclose(
            pu_kit_cf.internal_energy_per_site_meV, ft_kit.internal_energy_per_site_meV, atol=8.0e-3
        )
        np.testing.assert_allclose(
            pu_kit_cf.chi_iso_emu_per_mol, ft_kit.chi_iso_emu_per_mol, atol=3.0e-3
        )

    def test_heisenberg_gatekeeper_benchmark_prefers_hauschild_and_u1_over_discrete_clifford(self) -> None:
        sp_hb = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=16,
            boundary="open",
            J=10.0,
        )
        temps = [8.0, 25.0, 100.0]
        rep = eq.benchmark_purification_gauges(
            sp_hb,
            temps,
            chi_max=8,
            reference_chi_max=24,
            include_equal_time_standard=True,
            compute_susceptibility=True,
        )
        by_name = {c["name"]: c for c in rep["candidates"]}
        self.assertEqual(
            rep["clifford_gatekeeper_verdict"],
            "drop_discrete_ancilla_clifford_use_hauschild",
        )
        # Equal-chi: continuous Hauschild beats standard Purification in energy error and low-T entanglement
        self.assertLess(
            by_name["hauschild_u4"]["max_abs_energy_err_meV"],
            by_name["standard_u1_block"]["max_abs_energy_err_meV"],
        )
        self.assertLess(
            by_name["hauschild_u1_block"]["low_T_half_cut_entropy"],
            by_name["standard_u1_block"]["low_T_half_cut_entropy"],
        )
        # Equal-wall-time U(1)-block standard Purification beats discrete ancilla Clifford decisively
        eq_cands = [c for nm, c in by_name.items() if "eqtime" in nm]
        self.assertEqual(len(eq_cands), 1)
        self.assertLess(
            eq_cands[0]["max_abs_energy_err_meV"],
            0.25 * by_name["ancilla_clifford"]["max_abs_energy_err_meV"],
        )

    def test_2d_jkgamma_torus_low_t_specific_heat_and_truncation_diagnostics(self) -> None:
        sp = eq.SpinModelSpec(
            family="jkgamma_j3",
            l1=2,
            l2=2,
            boundary="torus",
            J=-0.40,
            K=1.40,
            Gamma=0.55,
            B_cubic=(0.45, -0.25, 0.30),
        )
        temps = [2.5, 4.0, 6.5, 16.0]
        ft = eq.run_ftlm_thermodynamics(sp, temps, method="exact_full")

        # Converged bond dimension matches exact U, C, and S closely on 2D torus
        pu_ok = eq.run_purification_thermodynamics(
            sp,
            temps,
            chi_max=80,
            ancilla_gauge="hauschild_u4",
            compute_susceptibility=False,
        )
        self.assertTrue(pu_ok.converged)
        self.assertLess(pu_ok.max_discarded_weight, 1.0e-5)
        np.testing.assert_allclose(
            pu_ok.internal_energy_per_site_meV, ft.internal_energy_per_site_meV, atol=2.0e-3
        )
        np.testing.assert_allclose(
            pu_ok.specific_heat_J_per_mol_K, ft.specific_heat_J_per_mol_K, atol=4.0e-2
        )
        np.testing.assert_allclose(
            pu_ok.entropy_J_per_mol_K, ft.entropy_J_per_mol_K, atol=3.0e-2
        )

        # Severely truncated bond dimension flags non-convergence and records discarded weight
        pu_trunc = eq.run_purification_thermodynamics(
            sp,
            temps,
            chi_max=8,
            ancilla_gauge="hauschild_u4",
            compute_susceptibility=False,
        )
        self.assertFalse(pu_trunc.converged)
        self.assertGreater(pu_trunc.max_discarded_weight, 1.0e-5)
        self.assertGreater(len(pu_trunc.warnings), 0)

    def test_periodic_chain_low_t_specific_heat_and_entropy_hermite_accuracy(self) -> None:
        sp_pbc = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=6,
            boundary="periodic",
            J=1.0,
        )
        temps = [1.5, 3.0, 6.0, 15.0, 40.0]
        ft = eq.run_ftlm_thermodynamics(sp_pbc, temps, method="exact_full")
        pu = eq.run_purification_thermodynamics(
            sp_pbc,
            temps,
            chi_max=64,
            ancilla_gauge="hauschild_u4",
            compute_susceptibility=False,
        )
        self.assertTrue(pu.converged)
        np.testing.assert_allclose(
            pu.internal_energy_per_site_meV, ft.internal_energy_per_site_meV, atol=2.0e-3
        )
        np.testing.assert_allclose(
            pu.specific_heat_J_per_mol_K, ft.specific_heat_J_per_mol_K, atol=5.0e-2
        )
        np.testing.assert_allclose(
            pu.entropy_J_per_mol_K, ft.entropy_J_per_mol_K, atol=4.0e-2
        )


if __name__ == "__main__":
    unittest.main()
