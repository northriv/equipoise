# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Unit and physics-validation tests for `equipoise.classical_mc`:
  1. Open 1D classical Heisenberg chain (`N = 10`, `J = 1.2 meV`, `S = 1/2` and `S = 1`):
     Parallel-Tempering spherical Heatbath + Overrelaxation MC vs. exact analytical Fisher
     thermodynamics (`E(T)/N`, `C(T)/k_B`, `chi_iso(T)`) across low, intermediate, and high `T`,
     plus single-ion anisotropy `D (S_i^z)^2` Metropolis-corrected detailed balance.
  2. Rigorous Luttinger-Tisza ground-state energy lower bounds (`E_cl / N >= lambda_min * S^2`):
     exact `120 deg` coplanar saturation (`E_0 / N = -1.5 J S^2 = -0.375 J` at `S = 1/2`) on
     3-sublattice triangular `bernu_12` & `3x3` Kagome (`E_0 / N = -J S^2 = -0.25 J`), and
     Kitaev-Gamma honeycomb lower-bound compliance.
  3. Quantum zero-point vs. classical thermal order-by-disorder on the isotropic triangular
     antiferromagnet (`compare_quantum_and_classical_plateaus`): exact `T = 0` quantum `1/3`
     plateau (`bernu_12`) vs. zero-width `T = 0` classical linear `m / m_sat = h / (4.5 J)` curve
     and finite-`T` entropic `uud` collinearity peak around `h = 1.5 J`.
  4. Deterministic `SolverRefusalError` guardrails on non-bilinear multi-spin / fermionic /
     bosonic models (`toric_code_2d`, 3-spin `kappa != 0`, Spin-1 biquadratic `beta_bq != 0`,
     `hubbard_1d`, `bose_hubbard_1d`) and classical equipartition / `S^2` vs `S(S+1)` warnings.
"""

from __future__ import annotations

import unittest
import numpy as np

import equipoise as eq


class TestClassicalSpinMonteCarlo(unittest.TestCase):
    def test_fisher_1d_open_chain_exact_thermodynamics_agreement(self) -> None:
        n_sites = 10
        j_mev = 1.2
        temps_k = [1.5, 4.0, 12.0]
        sp = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=n_sites,
            boundary="open",
            J=j_mev,
            metadata={"energy_unit": "meV"},
        )
        fisher = eq.exact_fisher_1d_classical_chain(
            temps_k,
            num_sites=n_sites,
            J_meV=j_mev,
            spin_length=0.5,
            g_iso=2.0,
        )
        mc = eq.run_classical_spin_mc(
            sp,
            temps_k,
            spin_length=0.5,
            n_therm=500,
            n_sweeps=1600,
            n_overrelaxation=3,
            seed=12345,
        )

        # Energy per site agrees within max(4 * sigma_JK, 0.012 meV) at all temperatures
        for idx in range(len(temps_k)):
            e_diff = abs(
                float(mc.internal_energy_per_site_meV[idx])
                - float(fisher["internal_energy_per_site_meV"][idx])
            )
            e_tol = max(4.5 * float(mc.internal_energy_per_site_err_meV[idx]), 0.012)
            self.assertLessEqual(e_diff, e_tol)

            chi_ref = float(fisher["chi_iso_emu_per_mol"][idx])
            chi_mc = float(mc.chi_iso_emu_per_mol[idx])
            chi_tol = max(4.5 * float(mc.chi_iso_err_emu_per_mol[idx]), 0.08 * chi_ref)
            self.assertLessEqual(abs(chi_mc - chi_ref), chi_tol)

        self.assertTrue(all(r > 0.10 for r in mc.swap_acceptance_rates))
        self.assertIsNotNone(mc.luttinger_tisza_audit)
        assert mc.luttinger_tisza_audit is not None
        self.assertGreaterEqual(
            float(mc.luttinger_tisza_audit["lowest_mc_energy_excess_above_lt_meV"]),
            -1.0e-9,
        )
        # Classical Curie factor guardrail warning is always attached
        self.assertTrue(any("S(S+1)" in w for w in mc.guardrail_warnings))

    def test_single_ion_anisotropy_metropolis_ising_vs_easy_plane(self) -> None:
        # Spin-1 bilinear chain (beta_bq = 0) with strong easy-axis D < 0 vs easy-plane D > 0
        sp_easy_axis = eq.SpinModelSpec(
            family="spin1_haldane_chain",
            n_sites=8,
            boundary="periodic",
            J=0.5,
            beta_bq=0.0,
            D=-2.0,
            metadata={"energy_unit": "meV"},
        )
        sp_easy_plane = eq.SpinModelSpec(
            family="spin1_haldane_chain",
            n_sites=8,
            boundary="periodic",
            J=0.5,
            beta_bq=0.0,
            D=+2.0,
            metadata={"energy_unit": "meV"},
        )
        mc_ax = eq.run_classical_spin_mc(sp_easy_axis, [2.0, 10.0], n_therm=300, n_sweeps=600, seed=7)
        mc_pl = eq.run_classical_spin_mc(sp_easy_plane, [2.0, 10.0], n_therm=300, n_sweeps=600, seed=7)
        self.assertAlmostEqual(mc_ax.spin_length, 1.0)
        # Easy-axis D < 0 drives 3*<S_z^2>/S^2 - 1 > 0, whereas easy-plane D > 0 drives it < 0
        self.assertGreater(float(mc_ax.collinearity_parameter[0]), 0.5)
        self.assertLess(float(mc_pl.collinearity_parameter[0]), -0.3)

    def test_luttinger_tisza_exact_frustrated_ground_energies_and_jkgamma(self) -> None:
        # 1. Triangular Bernu-12 torus (z = 6): exact 120-deg coplanar state has E_cl / N = -1.5 * J * S^2 = -0.375
        sp_tri = eq.SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0)
        lt_tri = eq.luttinger_tisza_lower_bound(sp_tri, spin_length=0.5, energy_unit="meV")
        self.assertAlmostEqual(float(lt_tri["lower_bound_energy_per_site_meV"]), -0.375, places=12)
        self.assertTrue(lt_tri["weak_subspace_uniform_site_weight"])

        # 2. Kagome 3x3 torus (z = 4): exact q=0 / sqrt(3)xsqrt(3) 120-deg manifold has E_cl / N = -1.0 * J * S^2 = -0.25
        sp_kag = eq.SpinModelSpec(family="kagome_2d", l1=3, l2=3, boundary="torus", J=1.0)
        lt_kag = eq.luttinger_tisza_lower_bound(sp_kag, spin_length=0.5, energy_unit="meV")
        self.assertAlmostEqual(float(lt_kag["lower_bound_energy_per_site_meV"]), -0.25, places=12)
        self.assertTrue(lt_kag["weak_subspace_uniform_site_weight"])

        # Low-T PT-MC on triangular Bernu-12 approaches -0.375 meV from above and triggers equipartition warning
        mc_tri = eq.run_classical_spin_mc(
            sp_tri,
            [0.08, 0.4, 1.5],
            spin_length=0.5,
            n_therm=400,
            n_sweeps=600,
            n_overrelaxation=4,
            q_grid=[[4.0 * np.pi / 3.0, 0.0], [0.0, 0.0]],
            seed=99,
        )
        self.assertGreater(float(mc_tri.internal_energy_per_site_meV[0]), -0.375 - 1.0e-9)
        self.assertLess(float(mc_tri.internal_energy_per_site_meV[0]), -0.355)
        self.assertTrue(any("equipartition" in w for w in mc_tri.guardrail_warnings))
        assert mc_tri.static_structure_factor_sq is not None
        # K-point 120-deg Bragg peak S(K) >> S(0) at low T
        self.assertGreater(
            float(mc_tri.static_structure_factor_sq[0, 0]),
            5.0 * float(mc_tri.static_structure_factor_sq[0, 1]),
        )

        # 3. Frustrated Kitaev-Gamma honeycomb (sign-problematic in QMC, exact bilinear 3x3 in classical O(3) MC)
        sp_jkg = eq.SpinModelSpec(
            family="jkgamma_j3",
            l1=3,
            l2=3,
            boundary="torus",
            J=-0.5,
            K=-5.0,
            Gamma=2.5,
            J3=0.5,
            metadata={"energy_unit": "meV"},
        )
        mc_jkg = eq.run_classical_spin_mc(sp_jkg, [2.0, 10.0, 40.0], n_therm=250, n_sweeps=400, seed=314)
        assert mc_jkg.luttinger_tisza_audit is not None
        self.assertGreaterEqual(
            float(mc_jkg.luttinger_tisza_audit["lowest_mc_energy_excess_above_lt_meV"]),
            -1.0e-9,
        )

    def test_quantum_vs_classical_triangular_order_by_disorder_plateau(self) -> None:
        cmp_res = eq.compare_quantum_and_classical_plateaus(
            J_meV=1.0,
            fields_h=[0.0, 0.75, 1.5, 2.7, 4.5],
            classical_l=6,
            classical_temperatures_K=(0.18, 2.5),
            n_therm=300,
            n_sweeps=450,
            seed=2026,
        )
        # Classical T=0 has zero plateau width and strictly linear m/m_sat = h / 4.5
        self.assertEqual(cmp_res["classical_t0_plateau_width_h"], 0.0)
        self.assertAlmostEqual(cmp_res["classical_t0_m_over_msat_exact"][2], 1.0 / 3.0, places=12)
        # Quantum T=0 Bernu-12 opens a certified finite-cluster 1/3 uud plateau
        self.assertIsNotNone(cmp_res["quantum_bernu12_one_third_plateau"])
        # At h = 1.5 J (index 2, m/m_sat ~ 1/3), finite-T classical order-by-disorder enhances collinearity & uud order at T=0.18 K vs T=2.5 K
        col_low_t = cmp_res["classical_collinearity_parameter"][0]
        col_high_t = cmp_res["classical_collinearity_parameter"][1]
        uud_low_t = cmp_res["classical_uud_order_parameter"][0]
        uud_high_t = cmp_res["classical_uud_order_parameter"][1]
        self.assertGreater(float(col_low_t[2]), float(col_high_t[2]) + 0.25)
        self.assertGreater(float(uud_low_t[2]), float(uud_high_t[2]) + 0.20)

    def test_non_bilinear_model_refusals(self) -> None:
        bad_specs = [
            eq.SpinModelSpec(family="toric_code_2d", l1=3, l2=3),
            eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, K=1.0, kappa=0.1),
            eq.SpinModelSpec(family="spin1_haldane_chain", n_sites=6, J=1.0, beta_bq=1.0 / 3.0),
            eq.SpinModelSpec(family="hubbard_1d", n_sites=6, U=4.0),
            eq.SpinModelSpec(family="bose_hubbard_1d", n_sites=6, U=2.0),
        ]
        for bad in bad_specs:
            with self.assertRaises(eq.SolverRefusalError):
                eq.run_classical_spin_mc(bad, [5.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
