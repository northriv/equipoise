# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Unit & falsifiability tests for `equipoise.spin_crossover`."""

from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise.spin_crossover import (
    GPA_A3_TO_MEV,
    LatticeSCOSpec,
    SpinCrossoverModel,
    SpinStateSpec,
    build_3d_cef_spin_crossover_model,
    compute_dft_u_sco_uncertainty,
    compute_sco_coexistence_and_hysteresis,
    exact_enumerate_2d_sco_cluster,
    run_2d_spin_crossover_mc,
    scan_sco_magnetic_phase_diagram,
    solve_sco_mean_field,
)
from equipoise.units import KB_MEV_PER_K, MUB_MEV_PER_T
from equipoise.verification import assert_falsifiable, batch_zscore


class TestSpinCrossoverThermodynamics(unittest.TestCase):
    @staticmethod
    def _d6_model(*, gamma_coop: float = 0.0, tc0_K: float = 0.0, pc: float = 0.0) -> SpinCrossoverModel:
        ls = SpinStateSpec(
            label="d6_LS",
            spin_s=0.0,
            orbital_degeneracy=1,
            e0_meV=0.0,
            volume_A3=46.0,
            phonon_energies_meV=(35.0, 35.0, 35.0, 28.0, 28.0, 28.0),
        )
        hs = SpinStateSpec(
            label="d6_HS",
            spin_s=2.0,
            orbital_degeneracy=3,
            e0_meV=110.0,
            volume_A3=52.0,
            phonon_energies_meV=(22.0, 22.0, 22.0, 17.0, 17.0, 17.0),
            g_factor=2.0,
        )
        return SpinCrossoverModel(
            low_spin=ls,
            high_spin=hs,
            cooperativity_gamma_meV=gamma_coop,
            hs_magnetic_tc0_K=tc0_K,
            percolation_threshold=pc,
        )

    def test_noninteracting_boltzmann_and_clapeyron_exact(self) -> None:
        m = self._d6_model(gamma_coop=0.0)
        t_val, p_val, b_val = 260.0, 1.5, 12.0
        kt = KB_MEV_PER_K * t_val
        # Analytic single-ion free energy difference
        f_ls_ref = 0.0 + p_val * 46.0 * GPA_A3_TO_MEV + kt * sum(
            math.log1p(-math.exp(-w / kt)) for w in m.low_spin.phonon_energies_meV
        )
        z_spin = sum(math.exp(2.0 * MUB_MEV_PER_T * b_val * ms / kt) for ms in (-2.0, -1.0, 0.0, 1.0, 2.0))
        f_hs_ref = (
            110.0
            + p_val * 52.0 * GPA_A3_TO_MEV
            - kt * math.log(3.0 * z_spin)
            + kt * sum(math.log1p(-math.exp(-w / kt)) for w in m.high_spin.phonon_energies_meV)
        )
        df_ref = f_hs_ref - f_ls_ref
        gamma_ref = 1.0 / (1.0 + math.exp(df_ref / kt))
        res = solve_sco_mean_field(m, t_val, p_val, b_val)
        self.assertFalse(res.bistable)
        self.assertAlmostEqual(res.delta_f_single_ion_meV, df_ref, places=12)
        self.assertAlmostEqual(res.gamma_equilibrium, gamma_ref, places=12)

        # Clapeyron slope dT_{1/2}/dP vs finite difference of T_{1/2}(P +/- dP)
        c0 = compute_sco_coexistence_and_hysteresis(m, pressure_GPa=0.5)
        self.assertTrue(c0.coexistence_exists)
        self.assertIsNotNone(c0.t_half_K)
        self.assertIsNotNone(c0.clapeyron_dT_dP_K_per_GPa)
        dp = 1.0e-4
        cp = compute_sco_coexistence_and_hysteresis(m, pressure_GPa=0.5 + dp)
        cm = compute_sco_coexistence_and_hysteresis(m, pressure_GPa=0.5 - dp)
        assert cp.t_half_K is not None and cm.t_half_K is not None and c0.clapeyron_dT_dP_K_per_GPa is not None
        fd_slope = (cp.t_half_K - cm.t_half_K) / (2.0 * dp)
        self.assertLess(abs(c0.clapeyron_dT_dP_K_per_GPa - fd_slope) / abs(fd_slope), 1.0e-7)

        # Negative control: perturbing delta_V must break Clapeyron agreement
        def passes_clap(dv_scale: float) -> bool:
            hs_bad = SpinStateSpec(
                label="d6_HS",
                spin_s=2.0,
                orbital_degeneracy=3,
                e0_meV=110.0,
                volume_A3=46.0 + 6.0 * dv_scale,
                phonon_energies_meV=m.high_spin.phonon_energies_meV,
            )
            m_bad = SpinCrossoverModel(low_spin=m.low_spin, high_spin=hs_bad)
            cb = compute_sco_coexistence_and_hysteresis(m_bad, pressure_GPa=0.5)
            assert cb.clapeyron_dT_dP_K_per_GPa is not None
            return abs(cb.clapeyron_dT_dP_K_per_GPa - fd_slope) <= 1.0e-4 * abs(fd_slope)

        assert_falsifiable(passes_clap, 1.0, 1.1, what="Clapeyron slope vs volume change")

    def test_slichter_drickamer_critical_cooperativity_and_spinodal_hysteresis(self) -> None:
        t_fixed = 200.0
        kt = KB_MEV_PER_K * t_fixed
        # Sub-critical: Gamma < 2 k_B T -> continuous crossover, zero hysteresis
        m_sub = self._d6_model(gamma_coop=1.5 * kt)
        c_sub = compute_sco_coexistence_and_hysteresis(m_sub, temperature_K=t_fixed)
        self.assertTrue(c_sub.coexistence_exists)
        self.assertFalse(c_sub.is_first_order)
        self.assertEqual(c_sub.hysteresis_width, 0.0)
        self.assertEqual(c_sub.delta_gamma_jump, 0.0)

        # Super-critical: Gamma = 3.0 k_B T > 2 k_B T -> exact spinodal width
        gam_c = 3.0 * kt
        m_sup = self._d6_model(gamma_coop=gam_c)
        c_sup = compute_sco_coexistence_and_hysteresis(m_sup, temperature_K=t_fixed)
        self.assertTrue(c_sup.coexistence_exists)
        self.assertTrue(c_sup.is_first_order)
        s_sp = math.sqrt(1.0 - 2.0 * kt / gam_c)
        df_sp_exact = gam_c * s_sp - kt * math.log((1.0 + s_sp) / (1.0 - s_sp))
        dp_hyst_exact = 2.0 * df_sp_exact / (m_sup.delta_volume_A3 * GPA_A3_TO_MEV)
        self.assertAlmostEqual(c_sup.hysteresis_width, dp_hyst_exact, places=10)
        self.assertGreater(c_sup.delta_gamma_jump, 0.5)

        # Check bistability inside hysteresis loop and monostability outside
        assert c_sup.p_half_GPa is not None and c_sup.p_up_GPa is not None and c_sup.p_down_GPa is not None
        mf_mid = solve_sco_mean_field(m_sup, t_fixed, c_sup.p_half_GPa)
        self.assertTrue(mf_mid.bistable)
        self.assertAlmostEqual(mf_mid.gamma_low_branch + mf_mid.gamma_high_branch, 1.0, places=10)
        mf_out = solve_sco_mean_field(m_sup, t_fixed, c_sup.p_up_GPa + 0.5)
        self.assertFalse(mf_out.bistable)

    def test_magnetic_percolation_collapse_and_dft_u_uncertainty(self) -> None:
        # Ambient HS (e0_HS < e0_LS) collapsing to diamagnetic LS under pressure
        ls = SpinStateSpec(label="LS", spin_s=0.0, orbital_degeneracy=1, e0_meV=200.0, volume_A3=45.0)
        hs = SpinStateSpec(label="HS", spin_s=2.0, orbital_degeneracy=1, e0_meV=0.0, volume_A3=51.0)
        m = SpinCrossoverModel(
            low_spin=ls,
            high_spin=hs,
            cooperativity_gamma_meV=40.0,
            hs_magnetic_tc0_K=120.0,
            percolation_threshold=0.5,
        )
        pd = scan_sco_magnetic_phase_diagram(m, np.linspace(0.0, 10.0, 21))
        t_mag = pd["t_mag_K"]
        self.assertGreater(float(t_mag[0]), 110.0)
        self.assertEqual(float(t_mag[-1]), 0.0)

        # DFT+U sensitivity propagation
        u_grid = [2.0, 3.0, 4.0, 5.0]
        de_grid = [50.0, -50.0, -150.0, -250.0]  # slope = -100 meV / eV
        sens = compute_dft_u_sco_uncertainty(
            u_grid, de_grid, base_model=m, u_nominal_eV=2.5, sigma_u_eV=0.6, temperature_K=300.0
        )
        self.assertAlmostEqual(sens.d_delta_e_d_u_meV_per_eV, -100.0, places=10)
        self.assertAlmostEqual(sens.d_pc_d_u_GPa_per_eV, 100.0 / (6.0 * GPA_A3_TO_MEV), places=10)
        self.assertTrue(sens.ambient_state_uncertain)

    def test_build_3d_cef_spin_crossover_model_d6(self) -> None:
        m = build_3d_cef_spin_crossover_model(
            "d6",
            ten_Dq_ls_meV=2600.0,
            ten_Dq_hs_meV=1100.0,
            racah_B_meV=100.0,
            racah_C_meV=400.0,
            soc_meV=0.0,
            volume_ls_A3=46.0,
            volume_hs_A3=52.0,
            delta_e0_hl_meV=80.0,
            multiplet_window_meV=50.0,
        )
        self.assertEqual(m.low_spin.spin_s, 0.0)
        self.assertEqual(m.high_spin.spin_s, 2.0)
        # analytic: 3d^6 octahedral ^1A_1g LS has 1 state; ^5T_2g HS has 3*5 = 15 states
        self.assertEqual(m.low_spin.zero_field_electronic_degeneracy, 1)
        self.assertEqual(m.high_spin.zero_field_electronic_degeneracy, 15)

    def test_2d_lattice_mc_vs_exact_3x3_enumeration(self) -> None:
        m = self._d6_model(gamma_coop=0.0)
        spec = LatticeSCOSpec(
            model=m,
            lattice="square",
            l1=3,
            l2=3,
            j_elastic_meV=1.8,
            j_magnetic_meV=-1.4,
        )
        temps = [180.0, 220.0, 260.0]
        mc = run_2d_spin_crossover_mc(
            spec, temps, pressure_GPa=0.5, field_T=0.0, n_therm=1000, n_sweeps=4800, n_bins=12, seed=17
        )
        for it, tv in enumerate(temps):
            ex = exact_enumerate_2d_sco_cluster(spec, tv, pressure_GPa=0.5, field_T=0.0)
            zb_g = batch_zscore(mc.gamma_hs_bins[:, it], ex["gamma_hs"])
            zb_m = batch_zscore(mc.m_uniform_sq_bins[:, it], ex["m_uniform_sq"])
            self.assertLessEqual(zb_g["z"], 4.0)
            self.assertLessEqual(zb_m["z"], 4.0)

        # Non-interacting limit (j_elastic = j_magnetic = 0) matches single-ion Boltzmann exactly
        spec_ni = LatticeSCOSpec(model=m, lattice="honeycomb", l1=2, l2=2, j_elastic_meV=0.0, j_magnetic_meV=0.0)
        ex_ni = exact_enumerate_2d_sco_cluster(spec_ni, 240.0, pressure_GPa=0.2)
        mf_ni = solve_sco_mean_field(m, 240.0, pressure_GPa=0.2)
        self.assertAlmostEqual(ex_ni["gamma_hs"], mf_ni.gamma_equilibrium, places=12)

        # Input validation guardrails
        with self.assertRaises(ValueError):
            SpinStateSpec(label="bad", spin_s=0.3, volume_A3=50.0)
        with self.assertRaises(ValueError):
            SpinStateSpec(label="bad_nan", spin_s=1.0, e0_meV=float("nan"), volume_A3=50.0)
        with self.assertRaises(ValueError):
            exact_enumerate_2d_sco_cluster(LatticeSCOSpec(model=m, lattice="square", l1=4, l2=4), 200.0)


if __name__ == "__main__":
    unittest.main()
