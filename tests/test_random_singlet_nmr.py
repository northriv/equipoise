# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Unit tests for `equipoise.disorder` (SDRG Random-Singlet State & Inhomogeneous NMR / Stretched T1)."""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq


class TestRandomSingletAndDisorderedNMR(unittest.TestCase):
    def test_sdrg_4site_hierarchical_xxz_and_periodic_ring_vs_exact_ed(self) -> None:
        # 4-site open chain (J_L, Omega, J_R) = (0.02, 1.0, 0.015) across Heisenberg (1.0), XXZ (0.5), and XX (0.0)
        # Note: 2nd-order SDRG matches exact ED up to 3rd-order O(J_L J_R (J_L + J_R) / Omega^2) ~ 5e-6 meV!
        couplings = [0.02, 1.0, 0.015]
        for delta_xxz in (1.0, 0.5, 0.0):
            sdrg = eq.run_dasgupta_ma_sdrg(
                couplings_perp=couplings,
                anisotropy_delta=delta_xxz,
                boundary="open",
                temperatures_K=[0.5, 5.0, 50.0],
            )
            ed = eq.run_disordered_spin_ensemble(
                "1d_chain",
                n_sites=4,
                boundary="open",
                anisotropy_delta=delta_xxz,
                explicit_couplings_perp=couplings,
                n_samples=1,
                temperatures_K=[0.5, 5.0, 50.0],
            )
            self.assertAlmostEqual(
                sdrg.ground_energy_per_site_meV,
                ed.ground_energy_per_site_mean_meV,
                delta=5.0e-6,
            )
            self.assertAlmostEqual(
                sdrg.singlet_bonds[-1].singlet_triplet_gap_meV,
                ed.singlet_triplet_gap_mean_meV,
                delta=1.0e-5,
            )

        # 4-site periodic ring (0.02, 1.0, 0.015, 0.001): mediated J_med = 0.00015 merges with wrap bond 0.001 -> 0.00115!
        ring_couplings = [0.02, 1.0, 0.015, 0.001]
        sdrg_ring = eq.run_dasgupta_ma_sdrg(couplings_perp=ring_couplings, anisotropy_delta=1.0, boundary="periodic")
        ed_ring = eq.run_disordered_spin_ensemble(
            "1d_chain",
            n_sites=4,
            boundary="periodic",
            anisotropy_delta=1.0,
            explicit_couplings_perp=ring_couplings,
            n_samples=1,
        )
        self.assertAlmostEqual(sdrg_ring.singlet_bonds[-1].singlet_triplet_gap_meV, 0.00115, delta=1.0e-6)
        self.assertAlmostEqual(
            sdrg_ring.singlet_bonds[-1].singlet_triplet_gap_meV,
            ed_ring.singlet_triplet_gap_mean_meV,
            delta=1.0e-5,
        )

        # Guardrails: ferromagnetic bond, easy-axis Ising Delta > 1, and odd periodic ring -> SolverRefusalError
        with self.assertRaises(eq.SolverRefusalError):
            eq.run_dasgupta_ma_sdrg(couplings_perp=[0.5, -0.2, 0.8])
        with self.assertRaises(eq.SolverRefusalError):
            eq.run_dasgupta_ma_sdrg(20, anisotropy_delta=1.35)
        with self.assertRaises(eq.SolverRefusalError):
            eq.run_dasgupta_ma_sdrg(7, boundary="periodic")

        # Odd open chain leaves 1 unscreened S=1/2 free spin with residual low-T entropy (R ln 2) / L
        sdrg_odd = eq.run_dasgupta_ma_sdrg(7, distribution="power_law", power_law_delta=2.0, boundary="open", temperatures_K=[1.0e-4, 100.0])
        self.assertEqual(sdrg_odd.unscreened_free_spins, 1)
        self.assertAlmostEqual(float(sdrg_odd.entropy_J_per_mol_K[0]), eq.R_GAS_J_PER_MOL_K * math.log(2.0) / 7.0, delta=0.02)

    def test_large_chain_irfp_activated_scaling_and_thermodynamic_limits(self) -> None:
        temps = np.array([0.04, 0.15, 0.6, 2.5, 15.0, 120.0], dtype=np.float64)
        res = eq.run_dasgupta_ma_sdrg(
            320,
            j_scale=1.0,
            distribution="power_law",
            power_law_delta=2.5,
            boundary="open",
            temperatures_K=temps,
            seed=19,
        )
        self.assertEqual(len(res.singlet_bonds), 160)
        self.assertEqual(res.unscreened_free_spins, 0)
        self.assertGreater(res.max_singlet_length, 25)
        self.assertGreater(res.irfp_sqrt_r_slope, 2.0)
        self.assertGreater(res.irfp_gamma_vs_sqrt_r_corr, 0.85)

        # High-T Curie constant ~ 0.37515 emu K / mol and entropy -> R ln 2 = 5.7628 J / (mol K)
        self.assertAlmostEqual(float(res.chi_times_T_emu_K_per_mol[-1]), 0.37515, delta=0.015)
        self.assertAlmostEqual(float(res.entropy_J_per_mol_K[-1]), eq.R_GAS_J_PER_MOL_K * math.log(2.0), delta=0.04)
        # Sub-Curie random-singlet divergence: chi grows as T -> 0 while T * chi decreases monotonically
        self.assertGreater(float(res.susceptibility_emu_per_mol[0]), float(res.susceptibility_emu_per_mol[2]))
        self.assertLess(float(res.chi_times_T_emu_K_per_mol[0]), float(res.chi_times_T_emu_K_per_mol[2]))

        # Weak-disorder warning check
        weak = eq.run_dasgupta_ma_sdrg(40, distribution="uniform_box", disorder_delta=0.04)
        self.assertTrue(any("weak_disorder_pre_asymptotic_sdrg_regime" in w for w in weak.warnings))

    def test_johnston_analytical_beta_half_laplace_benchmark(self) -> None:
        # Exact Pollak-Johnston inverse Laplace transform for beta = 1/2:
        #   int_0^inf P_{1/2}(s) exp(-s tau) ds = exp(-sqrt(tau))
        # Under y = 1 / (2 sqrt(s)) in (0, inf): s = 1 / (4 y^2), P_{1/2}(s) ds = (2 / sqrt(pi)) exp(-y^2) dy!
        n_quad = 1600
        dy = 5.2 / float(n_quad)
        y_nodes = (np.arange(n_quad, dtype=np.float64) + 0.5) * dy
        weights = (2.0 / math.sqrt(math.pi)) * np.exp(-(y_nodes * y_nodes)) * dy
        weights /= float(np.sum(weights))
        w_star_true = 25.0  # s^-1 => T_1^* = 0.04 s, Johnston <T_1> = (T_1^* / 0.5) * Gamma(2) = 0.08 s
        s_rates = w_star_true / (4.0 * y_nodes * y_nodes)

        times = np.geomspace(1.0e-4, 1.2, 90)
        rec = np.sum(weights[:, None] * np.exp(-np.minimum(700.0, s_rates[:, None] * times[None, :])), axis=0)
        exact_rec = np.exp(-np.sqrt(w_star_true * times))
        self.assertLess(float(np.max(np.abs(rec - exact_rec))), 2.0e-5)

        fit = eq.fit_stretched_exponential_recovery(times, rec)
        self.assertAlmostEqual(fit.stretched_exponent_beta, 0.50, delta=2.0e-3)
        self.assertAlmostEqual(fit.inv_t1_star_s_inv, w_star_true, delta=0.10)
        self.assertAlmostEqual(fit.johnston_mean_t1_s / fit.t1_star_s, 2.0, delta=0.02)
        self.assertLess(fit.rms_residual, 1.0e-4)

    def test_clean_vs_disordered_kagome_and_diluted_chain_nmr_and_stretched_t1(self) -> None:
        temps = [0.35, 1.2, 6.0, 25.0]

        # 1. Clean 12-site Kagome torus: zero inhomogeneous Knight-shift variance & pure single-exponential beta == 1
        ens_clean = eq.run_disordered_spin_ensemble(
            "kagome_2d",
            l1=2,
            l2=2,
            distribution="clean",
            disorder_delta=0.0,
            n_samples=1,
            temperatures_K=temps,
            b_ext_T=8.0,
        )
        self.assertLess(ens_clean.site_vs_bulk_chi_sum_rule_residual, 1.0e-13)
        self.assertLess(ens_clean.site_vs_bulk_moment_sum_rule_residual, 1.0e-13)

        nmr_clean = eq.simulate_disordered_nmr_and_stretched_t1(
            ens_clean,
            isotope="1H",
            hyperfine_T_per_muB=-0.45,
            intrinsic_fwhm_percent=0.04,
        )
        self.assertLess(float(np.max(nmr_clean.inhomogeneous_std_shift_percent)), 1.0e-11)
        np.testing.assert_allclose(nmr_clean.fwhm_shift_percent, 0.04, atol=5.0e-4)
        np.testing.assert_allclose(nmr_clean.stretched_exponent_beta, 1.0, atol=1.0e-4)
        self.assertLess(float(np.max(np.abs(nmr_clean.peak_minus_first_moment_bias_percent))), 5.0e-4)

        # 2. Disordered 12-site Kagome ensemble: exact first-moment sum rule, low-T broadening, peak != <K>, beta < 1
        ens_dis = eq.run_disordered_spin_ensemble(
            "kagome_2d",
            l1=2,
            l2=2,
            distribution="uniform_box",
            disorder_delta=0.75,
            n_samples=16,
            temperatures_K=[0.4, 1.2, 5.0, 35.0],
            b_ext_T=2.5,
            seed=31,
        )
        self.assertLess(ens_dis.site_vs_bulk_chi_sum_rule_residual, 1.0e-13)
        nmr_dis = eq.simulate_disordered_nmr_and_stretched_t1(
            ens_dis,
            isotope="1H",
            hyperfine_T_per_muB=-0.80,
            intrinsic_fwhm_percent=0.08,
            broadening_eta_meV=0.25,
        )
        self.assertLess(nmr_dis.first_moment_vs_bulk_sum_rule_residual_percent, 1.0e-11)
        # Low-T inhomogeneous broadening: std, effective RMS linewidth, and IQR grow monotonically as T -> 0
        self.assertGreater(
            float(nmr_dis.inhomogeneous_std_shift_percent[0]),
            20.0 * float(nmr_dis.inhomogeneous_std_shift_percent[-1]),
        )
        self.assertGreater(
            float(nmr_dis.effective_rms_linewidth_percent[0]),
            20.0 * float(nmr_dis.effective_rms_linewidth_percent[-1]),
        )
        self.assertGreater(float(nmr_dis.interquartile_width_percent[0]), 4.0 * float(nmr_dis.interquartile_width_percent[-1]))
        # Peak shift vs exact center-of-gravity shift discrepancy at low T (peak -> ~0 singlet while <K> ~ -2.9%!)
        self.assertGreater(abs(float(nmr_dis.peak_minus_first_moment_bias_percent[0])), 1.0)
        # Stretched-exponential nuclear relaxation: low-T beta < 0.85 with Johnston <T_1> > T_1^*, high-T beta -> 1
        self.assertLess(float(nmr_dis.stretched_exponent_beta[0]), 0.85)
        self.assertGreater(float(nmr_dis.johnston_mean_t1_s[0]), 1.10 * float(nmr_dis.t1_star_s[0]))
        self.assertGreater(float(nmr_dis.stretched_exponent_beta[-1]), 0.95)

        # 3. Bridging bond-midpoint ligand probe & non-magnetic site dilution + P > 12 guardrail refusal
        nmr_lig = eq.simulate_disordered_nmr_and_stretched_t1(
            ens_dis,
            isotope="17O",
            hyperfine_T_per_muB=0.60,
            probe_geometry="bond_midpoint",
            shift_mode="linear_response",
        )
        self.assertEqual(nmr_lig.probe_geometry, "bond_midpoint")
        self.assertLess(nmr_lig.first_moment_vs_bulk_sum_rule_residual_percent, 1.0e-4)

        ens_vac = eq.run_disordered_spin_ensemble(
            "1d_chain",
            n_sites=8,
            vacancy_count=1,
            disorder_delta=0.6,
            n_samples=6,
            temperatures_K=[0.4, 5.0],
            seed=9,
        )
        self.assertEqual(ens_vac.vacancy_count, 1)
        self.assertLess(ens_vac.site_vs_bulk_chi_sum_rule_residual, 1.0e-13)
        nmr_vac = eq.simulate_disordered_nmr_and_stretched_t1(ens_vac, isotope="63Cu")
        self.assertLess(nmr_vac.first_moment_vs_bulk_sum_rule_residual_percent, 1.0e-11)

        with self.assertRaises(eq.SolverRefusalError):
            eq.run_disordered_spin_ensemble("1d_chain", n_sites=14)


if __name__ == "__main__":
    unittest.main()
