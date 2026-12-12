# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Stage-1 static P1 electron spin bath around NV^- (`equipoise.p1_bath`):
  - Kittel-Abrahams dilute-limit Lorentzian width (B || NV axis, high field) and its linear scaling,
  - P1 moments: +-1/2 along B at high field, reduced by 14N hyperfine mixing at low field,
  - exact NV x P1 pair diagonalization agrees with first-order shifts away from the NV,
  - exact-pair fraction follows Poisson statistics; NV 14N triplet resolved when dilute, merged when dense,
  - refusal at the NV-P1 cross-relaxation field, lattice-site sampling, and shift-kernel broadening.
"""

from __future__ import annotations

import math
import unittest
from typing import Tuple

import numpy as np

import equipoise as eq
from equipoise import p1_bath as pb

_B_HIGH = (0.0, 0.0, 0.3)


def _kernel_hwhm(conc_ppm: float, b_nv, min_distance_nm: float = 0.0) -> Tuple[float, float]:
    """Quartile half-width of the analytic first-order shift kernel and the Kittel-Abrahams HWHM."""
    res = eq.simulate_nv_p1_static_spectrum(
        conc_ppm, b_nv, exact_pair_radius_nm=0.0, min_distance_nm=min_distance_nm, intrinsic_fwhm_MHz=0.01
    )
    i = int(np.argmax(res["bare_transitions"]["weight"]))
    x, k = res["shift_kernels"][i]
    cdf = np.cumsum(k) / np.sum(k)
    return 0.5 * (np.interp(0.75, cdf, x) - np.interp(0.25, cdf, x)), res["kittel_abrahams_hwhm_MHz"]


def _hwhm_ratio(conc_ppm: float, b_nv) -> float:
    h, ka = _kernel_hwhm(conc_ppm, b_nv)
    return h / ka


class TestNVP1StaticBath(unittest.TestCase):
    def test_kittel_abrahams_width_and_linear_concentration_scaling(self) -> None:
        self.assertAlmostEqual(eq.electron_dipolar_constant_MHz_nm3(), 52.06, delta=0.02)
        # Analytic (characteristic-function) kernel: Lorentzian quartiles sit at +-HWHM.
        self.assertAlmostEqual(_hwhm_ratio(1.0, _B_HIGH), 1.0, delta=0.02)
        self.assertAlmostEqual(_hwhm_ratio(10.0, _B_HIGH), 1.0, delta=0.02)
        self.assertAlmostEqual(_hwhm_ratio(100.0, _B_HIGH), 1.0, delta=0.03)
        ka1 = eq.kittel_abrahams_hwhm_MHz(1.0)
        self.assertAlmostEqual(eq.kittel_abrahams_hwhm_MHz(10.0) / ka1, 10.0, places=12)
        self.assertAlmostEqual(ka1, 0.02324, delta=2.0e-4)

    def test_p1_moments_high_field_and_low_field_reduction(self) -> None:
        st = eq.p1_center_states(_B_HIGH, pb._JT_AXES_NV[1])
        np.testing.assert_allclose(np.abs(st["moments"][:, 2]), 0.5, atol=2.0e-3)
        np.testing.assert_allclose(st["moments"][:, :2], 0.0, atol=2.0e-3)
        np.testing.assert_allclose(st["populations"], 1.0 / 6.0, atol=2.0e-3)  # 300 K
        st_low = eq.p1_center_states((0.0, 0.0, 0.002), pb._JT_AXES_NV[1])
        self.assertLess(float(np.mean(np.linalg.norm(st_low["moments"], axis=1))), 0.45)
        # Smaller P1 moments at 2 mT narrow the static line below the high-field Kittel-Abrahams width.
        self.assertLess(_hwhm_ratio(1.0, (0.0, 0.0, 0.002)), 0.8)

    def test_exact_pair_agrees_with_first_order_away_from_nv(self) -> None:
        sysm = pb._nv_system("14N")
        pair = pb._ExactPair(sysm, np.array(_B_HIGH), sysm.S0_ops[0], 300.0)
        site = pb._nearest_diamond_site_nm(np.array([[1.2, 0.8, 2.0]]))[0]
        r_nv = site @ pb._CRYSTAL_TO_NV.T
        t_dd = pb._dipolar_tensors_MHz(r_nv[None, :], eq.electron_dipolar_constant_MHz_nm3())[0]
        tr = pair.transitions(t_dd, 0)
        bare = eq.nv_bare_transitions(_B_HIGH)
        moments = eq.p1_center_states(_B_HIGH, pb._JT_AXES_NV[0])["moments"]
        pred = np.concatenate([bare["freq_MHz"] + bare["delta_S"] @ (t_dd @ m) for m in moments])
        strong = tr["weight"] > 1.0e-3 * float(np.max(tr["weight"]))
        got = tr["freq_MHz"][strong]
        self.assertEqual(got.size, pred.size)
        self.assertLess(max(float(np.min(np.abs(pred - g))) for g in got), 0.01)
        # Ising check: at high field with B || NV axis the shift is +-(J0/2)(1 - 3 cos^2 theta)/r^3.
        r = float(np.linalg.norm(r_nv))
        ising = 0.5 * eq.electron_dipolar_constant_MHz_nm3() * (1.0 - 3.0 * (r_nv[2] / r) ** 2) / r**3
        self.assertAlmostEqual(abs(t_dd[2, 2]) / 2.0, abs(ising), places=10)

    def test_exact_pair_statistics_and_hyperfine_triplet_merging(self) -> None:
        bare = eq.nv_bare_transitions(_B_HIGH)
        trip = np.sort(bare["freq_MHz"][bare["freq_MHz"] < 8000.0])
        self.assertEqual(trip.size, 3)
        mid = 0.5 * (trip[0] + trip[1])
        grid = np.linspace(trip[1] - 40.0, trip[1] + 40.0, 801)

        dilute = eq.simulate_nv_p1_static_spectrum(
            0.1, _B_HIGH, freqs_MHz=grid, n_configurations=400, intrinsic_fwhm_MHz=0.6, seed=21
        )
        y = dilute["line_strength"]
        self.assertLess(np.interp(mid, grid, y) / np.interp(trip[1], grid, y), 0.3)

        # 0.6 MHz intrinsic width keeps the 1500-configuration sampling noise of the merged line below ~5 %.
        dense = eq.simulate_nv_p1_static_spectrum(
            300.0, _B_HIGH, freqs_MHz=grid, n_configurations=1500, intrinsic_fwhm_MHz=0.6, seed=22
        )
        y = dense["line_strength"]
        self.assertGreater(np.interp(mid, grid, y) / np.interp(trip[1], grid, y), 0.85)
        # Enumeration: P(some near P1) = 1 - (1 - c)^N_near exactly; area of the 0 -> -1 group conserved.
        n_near = dense["near_sites"]
        self.assertAlmostEqual(dense["exact_pair_fraction"], 1.0 - (1.0 - 300.0e-6) ** n_near, places=12)
        self.assertTrue(np.all(dense["near_site_distances_nm"] >= 0.5))
        self.assertTrue(np.all(dense["near_site_distances_nm"] <= 1.5 + 1.0e-9))

        # Monte Carlo variant: sampled fraction of configurations with a near P1 follows Poisson statistics.
        mc = eq.simulate_nv_p1_static_spectrum(
            300.0, _B_HIGH, freqs_MHz=grid, n_configurations=1500, seed=23, method="monte_carlo"
        )
        p_exp = mc["exact_pair_fraction_expected"]
        sigma = math.sqrt(p_exp * (1.0 - p_exp) / 1500.0)
        self.assertLess(abs(mc["exact_pair_fraction"] - p_exp), 4.0 * sigma)
        self.assertTrue(np.all(mc["exact_pair_distances_nm"] >= 0.5))
        self.assertTrue(np.all(mc["exact_pair_distances_nm"] <= 1.5 + 1.0e-9))

    def test_enumerated_close_pair_satellites_match_ising_sticks(self) -> None:
        # Near shells 1.0-1.4 nm: satellites up to ~50 MHz; the far bath (r > 1.4 nm) cannot shift a
        # line by more than J0/r^3 ~ 19 MHz, so |offset| in [20, 60] MHz holds satellites only. There the
        # enumerated spectrum must equal the high-field Ising sticks +-(T_zz/2), each weighted by the
        # probability c (1 - c)^k that the site holds the nearest P1, plus the bare lines' Lorentzian tails.
        c_ppm, fwhm, r_ex, r_min = 10.0, 0.02, 1.4, 1.0
        c = c_ppm * 1.0e-6
        bare = eq.nv_bare_transitions(_B_HIGH)
        f0 = float(np.sort(bare["freq_MHz"][bare["freq_MHz"] < 8000.0])[1])
        grid = np.linspace(f0 - 70.0, f0 + 70.0, 28001)
        res = eq.simulate_nv_p1_static_spectrum(
            c_ppm, _B_HIGH, freqs_MHz=grid, n_configurations=2000, intrinsic_fwhm_MHz=fwhm,
            exact_pair_radius_nm=r_ex, min_distance_nm=r_min, seed=3,
        )
        sites = pb._enumerate_near_sites_nm(r_ex, r_min)
        t_zz = pb._dipolar_tensors_MHz(sites @ pb._CRYSTAL_TO_NV.T, eq.electron_dipolar_constant_MHz_nm3())[:, 2, 2]
        w_site = c * (1.0 - c) ** np.arange(t_zz.size)
        p_none = (1.0 - c) ** t_zz.size
        g = 0.5 * fwhm
        lor = lambda x: (g / math.pi) / (x * x + g * g)  # noqa: E731
        y_ref = np.zeros_like(grid)
        for nu, w in zip(bare["freq_MHz"], bare["weight"]):
            if nu > 8000.0:
                continue
            y_ref += p_none * w * lor(grid - nu)
            for sgn in (0.5, -0.5):
                y_ref += np.sum((0.5 * w * w_site)[:, None] * lor(grid[None, :] - (nu + sgn * t_zz[:, None])), axis=0)
        off = grid - f0
        for lo, hi in ((20.0, 60.0), (-60.0, -20.0)):
            m = (off >= lo) & (off < hi)
            ratio = np.trapezoid(res["line_strength"][m], grid[m]) / np.trapezoid(y_ref[m], grid[m])
            self.assertAlmostEqual(ratio, 1.0, delta=0.06, msg=f"window {lo}..{hi} MHz")

    def test_analytic_kernel_matches_monte_carlo_lattice_sampling(self) -> None:
        # 100 ppm with a 1 nm exclusion: lattice discreteness and the excluded core matter (width ~0.9 KA);
        # the analytic lattice-shell + continuum kernel must agree with direct lattice sampling.
        h_an, ka = _kernel_hwhm(100.0, _B_HIGH, min_distance_nm=1.0)
        mc = eq.simulate_nv_p1_static_spectrum(
            100.0, _B_HIGH, exact_pair_radius_nm=0.0, min_distance_nm=1.0, n_configurations=6000, seed=9,
            method="monte_carlo",
        )
        i = int(np.argmax(mc["bare_transitions"]["weight"]))
        q1, q3 = np.percentile(mc["shift_samples_MHz"][:, i], [25.0, 75.0])
        self.assertAlmostEqual(h_an / (0.5 * (q3 - q1)), 1.0, delta=0.06)
        self.assertLess(h_an / ka, 0.95)

    def test_refusal_at_nv_p1_cross_relaxation_field(self) -> None:
        with self.assertRaises(eq.SolverRefusalError) as ctx:
            eq.simulate_nv_p1_static_spectrum(1.0, (0.0, 0.0, 0.0512), n_configurations=10)
        self.assertLess(ctx.exception.structured["nv_p1_gap_MHz"], ctx.exception.structured["crossing_window_MHz"])

    def test_lattice_site_sampling(self) -> None:
        rng = np.random.default_rng(31)
        sites, _ = eq.sample_p1_sites_nm(20000.0, rng, radius_nm=4.0, min_distance_nm=0.3)  # ~940 sites
        self.assertGreater(sites.shape[0], 700)
        q = sites / (0.25 * pb.DIAMOND_LATTICE_CONSTANT_NM)  # diamond sites: integers, all even or all odd
        qi = np.rint(q)
        np.testing.assert_allclose(q, qi, atol=1.0e-6)
        par = np.mod(qi, 2.0)
        self.assertTrue(np.all(np.all(par == par[:, :1], axis=1)))
        sub_a = par[:, 0] == 0.0
        self.assertTrue(np.all(np.mod(np.sum(qi[sub_a], axis=1), 4.0) == 0.0))
        self.assertTrue(np.all(np.mod(np.sum(qi[~sub_a], axis=1) - 3.0, 4.0) == 0.0))
        self.assertTrue(np.all(np.linalg.norm(sites, axis=1) >= 0.3))
        # Uniform on sites: inner/outer shell counts follow their volumes.
        d = np.linalg.norm(sites, axis=1)
        frac_inner = float(np.mean(d < 4.0 / 2.0 ** (1.0 / 3.0)))
        self.assertAlmostEqual(frac_inner, 0.5, delta=0.05)

    def test_shift_kernel_broadening_keeps_area(self) -> None:
        grid = np.linspace(-20.0, 20.0, 4001)
        line = np.zeros_like(grid)
        line[2000] = 1.0
        rng = np.random.default_rng(41)
        samples = 0.5 * np.tan(math.pi * (rng.random(20000) - 0.5))  # Lorentzian, HWHM 0.5 MHz
        out = eq.broaden_spectrum_with_shift_samples(grid, line, samples)
        self.assertAlmostEqual(float(np.sum(out)), float(np.mean(np.abs(samples) < 20.0)), places=12)
        cdf = np.cumsum(out) / np.sum(out)
        hwhm = 0.5 * (np.interp(0.75, cdf, grid) - np.interp(0.25, cdf, grid))
        self.assertAlmostEqual(hwhm, 0.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
