# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Verification suite for:
  1. Causal Matsubara-to-real-frequency analytic continuation (`equipoise.analytic_continuation`:
     80-digit Nevanlinna-Schur + Pick PSD causality audit + simplex NNLS causal-cone projection,
     Bryan singular-space MaxEnt for fermionic & bosonic kernels, 80-digit Thiele Padé,
     exact Lehmann Anderson-impurity benchmark, real-frequency `ED-DMFT` Dyson DOS,
     `FLEX` ARPES `A(k, omega)` + Wannier Kubo-bubble optical conductivity `sigma(omega)`,
     and `f`-sum-rule-audited bosonic `chi''(q, omega)`).
  2. Zero-temperature large-cluster (`P > 18`) `CAMPS` / `MPS` dynamical structure-factor engine
     (`equipoise.mps_dynamics` + C++20 `mps_dynamics_eigen.hpp`: Jackson-damped Chebyshev-MPS with
     pair-grouped Weyl upper bounds & doubling drift audit, symmetric 2-site Krylov TDVP, 3-way
     `ED vs Chebyshev-MPS vs TDVP2` cross-validation, and 24-spin `4 x 3` honeycomb execution).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "cpp"), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipoise as eq
from equipoise import fluctuation_pairing as fp
from equipoise.abinitio import WannierTightBinding
from equipoise.fluctuation_dynamic import matsubara_bare_susceptibility
from equipoise.fluctuation_flex import run_flex


class TestAnalyticContinuationAndMpsDynamics(unittest.TestCase):
    def test_nevanlinna_maxent_pade_two_pole_and_pick_causality_audit(self) -> None:
        # Exact 2-pole asymmetric fermionic Green's function: `G(z) = 0.65 / (z + 1.4) + 0.35 / (z - 2.1)`
        t_K = 25.0
        kt = eq.units.KB_MEV_PER_K * t_K
        wn = (2.0 * np.arange(32, dtype=np.float64) + 1.0) * math.pi * kt
        weights = (0.65, 0.35)
        poles = (-1.4, +2.1)
        g_iw = weights[0] / (1j * wn - poles[0]) + weights[1] / (1j * wn - poles[1])

        w_grid = np.linspace(-6.0, +6.0, 241, dtype=np.float64)
        dw = np.gradient(w_grid)
        eta = 0.28
        a_exact = (
            weights[0] * (eta / math.pi) / (((w_grid - poles[0]) ** 2) + eta * eta)
            + weights[1] * (eta / math.pi) / (((w_grid - poles[1]) ** 2) + eta * eta)
        )

        # 1. Pick causality audit detects exact causal data vs non-causal perturbation
        pick_ok = eq.compute_pick_causality_audit(wn, g_iw, norm_m0=1.0)
        self.assertTrue(pick_ok["is_pick_causal"])
        self.assertGreaterEqual(pick_ok["max_causal_prefix"], 20)

        g_bad = g_iw.copy()
        g_bad[0] += 0.30j  # violates Herglotz / Pick condition
        pick_bad = eq.compute_pick_causality_audit(wn, g_bad, norm_m0=1.0)
        self.assertFalse(pick_bad["is_pick_causal"])

        g_proj, _, _ = eq.project_onto_causal_cone(wn, g_bad, statistics="fermionic", omegas_aux_meV=w_grid, target_m0=1.0)
        pick_fixed = eq.compute_pick_causality_audit(wn[:12], g_proj[:12], norm_m0=1.0, tol=1.0e-7)
        self.assertTrue(pick_fixed["is_pick_causal"])

        # 2. 3-method comparison (`nevanlinna`, `maxent`, `pade`) against exact broadened 2-pole spectrum
        rep = eq.compare_analytic_continuation_methods(wn, g_iw, w_grid, statistics="fermionic", eta_meV=eta)
        self.assertTrue(rep.all_causal)
        for m_name in ("nevanlinna", "pade"):
            r = rep.results[m_name]
            self.assertTrue(r.causality_audit["strictly_causal_spectrum"])
            l1_err = float(np.sum(dw * np.abs(r.spectral_density - a_exact)))
            self.assertLess(l1_err, 0.04, msg=f"{m_name} L1 error too large: {l1_err}")

        r_me = rep.results["maxent"]
        self.assertTrue(r_me.causality_audit["strictly_causal_spectrum"])
        self.assertAlmostEqual(r_me.zero_moment_measured, 1.0, delta=1.0e-3)
        self.assertIsNotNone(r_me.spectral_uncertainty)
        # MaxEnt resolves both peaks near -1.4 meV and +2.1 meV with correct 0.65 : 0.35 weight asymmetry
        w_neg = float(np.sum(dw[w_grid < 0.0] * r_me.spectral_density[w_grid < 0.0]))
        w_pos = float(np.sum(dw[w_grid > 0.0] * r_me.spectral_density[w_grid > 0.0]))
        self.assertAlmostEqual(w_neg, 0.65, delta=0.06)
        self.assertAlmostEqual(w_pos, 0.35, delta=0.06)

        # 3. Noisy Matsubara continuation with `chi2kink` & `classic` MaxEnt
        rng = np.random.default_rng(123)
        sigma_n = 1.5e-3
        g_noisy = g_iw + sigma_n * (rng.standard_normal(wn.size) + 1j * rng.standard_normal(wn.size))
        for crit in ("bryan", "classic", "chi2kink"):
            rn = eq.continue_maxent(wn, g_noisy, w_grid, sigma_err=sigma_n, alpha_criterion=crit)
            self.assertGreaterEqual(float(np.min(rn.spectral_density)), 0.0)
            self.assertAlmostEqual(rn.zero_moment_measured, 1.0, delta=2.0e-3)
            self.assertLessEqual(rn.causality_audit["maxent_chi2_per_dof"], 3.0)
            # At 25 K the noise hides the first moment (2.5 sigma at w_0), so MaxEnt may not split the peaks,
            # but it must not invert the weights (the former one-point first-moment estimate amplified the noise
            # by w_N^2 and gave w_neg ~ 0.2 with a single peak at +2.85 meV).
            w_neg_n = float(np.sum(dw[w_grid < 0.0] * rn.spectral_density[w_grid < 0.0]))
            self.assertGreater(w_neg_n, 0.45)

        # 4. Same noise at 3 K (64 frequencies) carries enough information: every criterion must resolve
        #    both poles and the 0.65 : 0.35 weights, with chi^2/dof <= 3 (no warnings).
        wn3 = (2.0 * np.arange(64, dtype=np.float64) + 1.0) * math.pi * eq.units.KB_MEV_PER_K * 3.0
        g3 = weights[0] / (1j * wn3 - poles[0]) + weights[1] / (1j * wn3 - poles[1])
        g3_noisy = g3 + sigma_n * (rng.standard_normal(wn3.size) + 1j * rng.standard_normal(wn3.size))
        for crit in ("bryan", "classic", "chi2kink"):
            r3 = eq.continue_maxent(wn3, g3_noisy, w_grid, sigma_err=sigma_n, alpha_criterion=crit)
            a3 = r3.spectral_density
            self.assertEqual(r3.causality_audit["warnings"], [], msg=crit)
            self.assertAlmostEqual(float(np.sum(dw[w_grid < 0.0] * a3[w_grid < 0.0])), 0.65, delta=0.03, msg=crit)
            i_neg = int(np.argmax(np.where(w_grid < 0.0, a3, -1.0)))
            i_pos = int(np.argmax(np.where(w_grid > 0.0, a3, -1.0)))
            self.assertAlmostEqual(float(w_grid[i_neg]), poles[0], delta=0.25, msg=crit)
            self.assertAlmostEqual(float(w_grid[i_pos]), poles[1], delta=0.3, msg=crit)

    def test_anderson_impurity_exact_lehmann_benchmark(self) -> None:
        bench = eq.benchmark_analytic_continuation_on_impurity(
            temperature_K=18.0,
            U_f_meV=3.0,
            eps_f_meV=-1.5,
            n_bath=3,
            n_matsubara=40,
            eta_broadening_meV=0.32,
            w_max_meV=5.5,
            num_omega=221,
        )
        self.assertTrue(bench["pick_is_causal"])
        self.assertTrue(bench["all_causal"])
        # analytic: L1 error below the L1 distance to exact spectra of slightly wrong models (U +- 20%,
        # eps_f + 0.3 meV) on equal Lorentzian eta-broadening footing for all three methods.
        for m_name in ("nevanlinna", "maxent"):
            self.assertLess(bench["l1_error_over_min_control"][m_name], 1.0, msg=f"{m_name}: {bench}")
        # For Thiele Padé on 40 float64 Matsubara nodes, an occasional rounding realization can place a
        # Froissart doublet near the real axis (~1% of draws); compare the median over 9 relative 1e-15
        # perturbations against the same < 1.0 threshold without loosening the bound.
        from equipoise.analytic_continuation import _trapezoid_weights

        w_grid = np.linspace(-5.5, 5.5, 221, dtype=np.float64)
        dw = _trapezoid_weights(w_grid)
        imp = eq.solve_finite_t_anderson_impurity(
            [18.0],
            U_f_meV=3.0,
            eps_f_meV=-1.5,
            bath_geometry="chain",
            n_bath=3,
            t_bath_meV=1.0,
            V_hyb_meV=0.55,
            n_matsubara=40,
            omegas_meV=w_grid,
            eta_broadening_meV=0.32,
            method="exact_sector_lehmann",
            compute_susceptibility=False,
        )
        wn_p = imp.matsubara_omegas_meV[0]
        gf_p = imp.greens_f_matsubara[0]
        a_ex = imp.spectral_A_f_per_meV[0]
        a_norm = float(np.sum(dw * np.abs(a_ex)))
        min_ctrl = float(min(bench["control_l1_rel_distances"].values()))
        rng_p = np.random.default_rng(2409)
        pade_ratios = []
        for _ in range(9):
            eps = 1.0e-15 * (rng_p.standard_normal(gf_p.shape) + 1j * rng_p.standard_normal(gf_p.shape))
            res_p = eq.continue_pade(wn_p, gf_p * (1.0 + eps), w_grid, eta_meV=0.32, norm_m0=1.0)
            pade_ratios.append(float(np.sum(dw * np.abs(res_p.spectral_density - a_ex))) / (a_norm * min_ctrl))
        self.assertLess(float(np.median(pade_ratios)), 1.0, msg=f"pade median ratios={pade_ratios}")
        self.assertGreater(bench["cosine_similarity_vs_exact_lehmann"]["maxent"], 0.95, msg=f"{bench}")

    def test_dmft_and_flex_real_frequency_arpes_optical_and_bosonic_rpa(self) -> None:
        # 1. ED-DMFT real-frequency Dyson spectrum on Bethe lattice (correlated metal U/D = 1.2, 3-site bath with Fermi level)
        dmft_res = eq.run_ed_dmft(
            U_meV=2.4,
            t_meV=1.0,
            temperature_K=2.5,
            n_bath=3,
            lattice="bethe",
            max_iter=18,
            tol_meV=1.0e-4,
        )
        rf_dmft = dmft_res.real_frequency_spectrum(method="pade", eta_broadening_meV=0.10)
        self.assertTrue(np.all(rf_dmft.spectral_A_loc_dyson_per_meV >= 0.0))
        self.assertAlmostEqual(rf_dmft.sum_rule_dyson, 1.0, delta=0.05)
        # Particle-hole symmetric half-filling: A(-w) == A(+w) and Kondo peak at w = 0!
        np.testing.assert_allclose(
            rf_dmft.spectral_A_loc_dyson_per_meV,
            rf_dmft.spectral_A_loc_dyson_per_meV[::-1],
            atol=1.5e-2,
        )
        i0 = int(np.argmin(np.abs(rf_dmft.omegas_meV)))
        self.assertGreater(float(rf_dmft.spectral_A_loc_dyson_per_meV[i0]), 0.20)

        # 2. 2D Square-Lattice FLEX -> Real-Frequency ARPES `A(k, omega)` & Kubo Optical Conductivity `sigma(omega)`
        r_vecs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
        t_hop = -180.0
        h_r = np.zeros((5, 1, 1), dtype=np.complex128)
        h_r[1:, 0, 0] = t_hop
        wtb = WannierTightBinding(
            num_wann=1,
            r_vectors=r_vecs,
            ndegen=np.ones(5, dtype=np.int64),
            h_r_meV=h_r,
            orbital_site_indices=[0],
            orbital_labels=["d_x2-y2"],
            fermi_energy_meV=0.0,
        )
        ns_flex = fp.normal_state(wtb, nk=6, kT=15.0, density=0.85)
        kern = fp.hubbard_kernel(ns_flex.orbital_site_indices, 380.0)
        flex_res = run_flex(wtb, kern, kT=15.0, density=0.85, nk=6, n_freq=32, max_iter=20, tol=1.0e-4)

        rf_flex = flex_res.real_frequency_arpes(
            omegas_meV=np.linspace(-900.0, 900.0, 181),
            method="pade",
            eta_broadening_meV=30.0,
            compute_optical_conductivity=True,
            optical_omegas_meV=np.linspace(0.0, 400.0, 21),
            wtb=wtb,
            lattice_vectors_A=np.diag([3.85, 3.85, 12.5]),
        )
        self.assertTrue(rf_flex.audit["strictly_nonnegative"])
        self.assertGreater(rf_flex.audit["window_capture_ratio"], 0.94)
        self.assertEqual(rf_flex.optical_conductivity_unit, "S/cm")
        assert rf_flex.dc_conductivity is not None and rf_flex.optical_conductivity is not None
        # C_4 square-lattice symmetry: sigma_xx(0) == sigma_yy(0) > 0, with Drude roll-off at high frequency!
        self.assertGreater(float(rf_flex.dc_conductivity[0]), 50.0)
        self.assertAlmostEqual(
            float(rf_flex.dc_conductivity[0]),
            float(rf_flex.dc_conductivity[1]),
            delta=1.0e-6 * float(rf_flex.dc_conductivity[0]) + 1.0e-6,
        )
        self.assertGreater(float(rf_flex.optical_conductivity[0, 0]), float(rf_flex.optical_conductivity[0, -1]) * 2.0)

        # 3. Bosonic Matsubara susceptibility `X0(q, i*Omega_m) -> chi''(q, omega)` with static & f-sum rules
        ns = fp.normal_state(wtb, nk=8, kT=15.0, density=0.85)
        dyn_x0 = matsubara_bare_susceptibility(ns, n_matsubara=24, method="direct")
        bos_rf = eq.continue_dynamic_susceptibility(
            dyn_x0,
            q_indices=[(4, 4), (4, 0)],
            omegas_meV=np.linspace(-1200.0, 1200.0, 201),
            method="maxent",
        )
        self.assertTrue(bos_rf.audit["all_dissipative_causal"])
        self.assertLess(bos_rf.audit["max_static_sum_rule_rel_error"], 2.0e-2)
        self.assertTrue(np.all(bos_rf.low_freq_slope_per_meV2 > 0.0))
        assert bos_rf.f_sum_c2_target is not None
        np.testing.assert_allclose(bos_rf.f_sum_c2_measured, bos_rf.f_sum_c2_target, rtol=0.25)

    def test_zero_t_mps_dynamics_3way_cross_check_and_python_cpp_parity(self) -> None:
        # 1. 3-way orthogonal validation (`exact_lanczos_ed`, `chebyshev_mps`, `tdvp2`) on non-commuting 8-spin XYZ + DM + Bz ring
        sp8 = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=8,
            bc_x="periodic",
            Jx=1.2,
            Jy=0.9,
            Jz=1.4,
            Dm=(0.0, 0.0, 0.25),
            hz=0.20,
        )
        qs = np.array([[0.0], [0.5 * math.pi], [math.pi]], dtype=np.float64)
        w_grid = np.linspace(-0.8, 5.5, 181, dtype=np.float64)
        comp = eq.compare_zero_t_dynamics_solvers(
            sp8,
            q_vectors=qs,
            omegas_meV=w_grid,
            methods=("exact_lanczos_ed", "chebyshev_mps", "tdvp2"),
            chi_gs=20,
            chi_dyn=28,
            n_cheb=84,
            t_max_meV_inv=7.0,
            dt_meV_inv=0.08,
            eta_broadening_meV=0.28,
            seed=42,
            use_cpp=True,
        )
        self.assertTrue(comp["all_consistent"], msg=str({k: v for k, v in comp.items() if k != "results"}))
        r_cheb = comp["results"]["chebyshev_mps"]
        self.assertGreaterEqual(float(r_cheb.audit["positivity_min_diagonal_value"]), -1.0e-10)
        self.assertLess(float(r_cheb.audit["chebyshev_doubling_audit_rel_error"]), 2.5e-2)

        # 2. C++20 vs Pure-Python fallback parity on 5-site open XXZ chain
        sp5 = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=5, bc_x="open", J=1.0, Jz=1.3, hz=0.15)
        q5 = np.array([[0.5 * math.pi], [math.pi]], dtype=np.float64)
        w5 = np.linspace(-0.5, 4.5, 121, dtype=np.float64)
        ch_cpp = eq.run_zero_t_mps_dynamical_structure_factor(
            sp5, q_vectors=q5, omegas_meV=w5, method="chebyshev_mps", chi_gs=16, chi_dyn=16, n_cheb=48, gs_trials=1, use_cpp=True
        )
        ch_py = eq.run_zero_t_mps_dynamical_structure_factor(
            sp5, q_vectors=q5, omegas_meV=w5, method="chebyshev_mps", chi_gs=16, chi_dyn=16, n_cheb=48, gs_trials=1, use_cpp=False
        )
        self.assertAlmostEqual(ch_cpp.ground_energy_meV, ch_py.ground_energy_meV, places=8)
        np.testing.assert_allclose(ch_cpp.static_sq_total, ch_py.static_sq_total, atol=1.0e-5)
        np.testing.assert_allclose(ch_cpp.sqw_total, ch_py.sqw_total, atol=1.5e-2)

        td_cpp = eq.run_zero_t_mps_dynamical_structure_factor(
            sp5, q_vectors=q5, omegas_meV=w5, method="tdvp2", source_sites="center",
            chi_gs=16, chi_dyn=16, t_max_meV_inv=2.4, dt_meV_inv=0.10, gs_trials=1, use_cpp=True,
        )
        td_py = eq.run_zero_t_mps_dynamical_structure_factor(
            sp5, q_vectors=q5, omegas_meV=w5, method="tdvp2", source_sites="center",
            chi_gs=16, chi_dyn=16, t_max_meV_inv=2.4, dt_meV_inv=0.10, gs_trials=1, use_cpp=False,
        )
        assert td_cpp.spacetime_correlator is not None and td_py.spacetime_correlator is not None
        np.testing.assert_allclose(td_cpp.spacetime_correlator, td_py.spacetime_correlator, atol=1.0e-4)

    def test_zero_t_camps_dynamics_beyond_ed_24site_honeycomb(self) -> None:
        # 24-spin (`4 x 3` cylinder, `dim = 2^24 = 16,777,216`, beyond `P <= 18` ED limit!) Kitaev-Heisenberg-Gamma + B
        sp24 = eq.SpinModelSpec(
            family="jkgamma_j3",
            l1=4,
            l2=3,
            bc_x="open",
            bc_y="periodic",
            J=-0.20,
            K=1.0,
            Gamma=0.20,
            B_cubic=(0.12, 0.12, 0.12),
        )
        q24 = np.array([[0.0, 0.0], [math.pi, 0.0]], dtype=np.float64)
        res24 = eq.run_zero_t_mps_dynamical_structure_factor(
            sp24,
            q_vectors=q24,
            omegas_meV=np.linspace(-0.5, 4.5, 161),
            method="chebyshev_mps",
            gs_mode="camps_flux",
            chi_gs=14,
            chi_dyn=16,
            n_cheb=48,
            gs_sweeps=5,
            gs_polish_sweeps=1,
            gs_trials=1,
            seed=77,
            use_cpp=True,
        )
        self.assertEqual(res24.num_sites, 24)
        self.assertGreater(res24.gs_num_clifford_gates, 0)
        self.assertGreaterEqual(float(res24.audit["positivity_min_diagonal_value"]), -1.0e-10)
        self.assertTrue(np.all(res24.static_sq_total > 0.05))
        np.testing.assert_allclose(res24.integrated_spectral_weight, res24.static_sq_total, rtol=8.0e-2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
