# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
WP44 Regression Tests
=====================
Covers WP44 remediations (`V23-1` and unharnessed small items):
  - `V23-1`: `unmix_multiphase_xrd_weights` under Poisson counting noise uses difference-weighted
    pointwise variance (`c0 + c1 * signal` or explicit `intensity_sigma`), weighted least squares when
    `intensity_sigma` is given, and stratified quarter-range profile-likelihood trials so near-degenerate
    strained two-phase mixtures never claim `is_identifiable=True` with wrong volume fractions
  - Small item: underdetermined fits (`raw_dof < 0`) return `NaN` errors and `is_identifiable=False`
    even when `intensity_sigma` is supplied.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise import powder_xrd as pxrd
from equipoise.abinitio import CrystalSite, CrystalStructure
from equipoise.verification import assert_falsifiable, within


def _fcc_crystal(a_A: float, el: str) -> CrystalStructure:
    pts = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]
    sites = [CrystalSite(i, f"{el}{i}", el, p, tuple(a_A * x for x in p)) for i, p in enumerate(pts)]
    return CrystalStructure(np.diag([a_A, a_A, a_A]), sites, formula=el)


def _sim_fcc(a_A: float, el: str) -> pxrd.PowderXRDPattern:
    return pxrd.simulate_powder_xrd(_fcc_crystal(a_A, el), two_theta_min_deg=30.0, two_theta_max_deg=110.0, step_deg=0.05)


class TestWP44AuditRegressions(unittest.TestCase):
    def test_v23_1_poisson_counting_noise_identifiability_and_wls(self) -> None:
        # definition (V23-1): under Poisson counting noise (100-3000 peak counts), strained near-equal-lattice
        # mixtures (0.05-0.4% apart) must not report wrong fractions (|f - x| > max(0.1, 4*SE)) as identifiable,
        # either with or without intensity_sigma. Seeds 10001/10003/10023/20005 guard both local-noise Delta-chi^2
        # and quarter-stratified profile-likelihood starts.
        pairs_pool = [["Al", "Pt"], ["Al", "Au"], ["Ag", "Au"], ["Ni", "Cu"]]
        for sd in (10001, 10003, 10023, 20005):
            rng = np.random.default_rng(sd)
            els = [str(z) for z in rng.permutation(pairs_pool[int(rng.integers(4))])]
            x_true = float(rng.uniform(0.2, 0.8))
            n_peak = 10.0 ** float(rng.uniform(2.0, 3.5))
            da = float(rng.uniform(0.0005, 0.004))
            bg = n_peak * (10.0 ** float(rng.uniform(-2.5, -1.0)))
            a0 = float(rng.uniform(3.6, 4.1))
            q_str = rng.uniform(-0.003, 0.003, 2)
            pat_a = _sim_fcc(a0, els[0])
            pat_b = _sim_fcc(a0 * (1.0 + da), els[1])
            s_a = _sim_fcc(a0 * (1.0 + float(q_str[0])), els[0]).absolute_profile_intensity
            s_b = _sim_fcc(a0 * (1.0 + da) * (1.0 + float(q_str[1])), els[1]).absolute_profile_intensity
            y_mix = x_true * s_a + (1.0 - x_true) * s_b
            mean_cnt = n_peak * y_mix / float(np.max(y_mix)) + bg
            y_cnt = rng.poisson(mean_cnt).astype(np.float64)
            for kw in ({}, {"intensity_sigma": np.sqrt(mean_cnt)}):
                res = pxrd.unmix_multiphase_xrd_weights(
                    pat_a.two_theta_grid_deg, y_cnt, [pat_a, pat_b], phase_names=["P", "Q"], **kw
                )
                f_p = res.volume_fractions["P"]
                se_p = res.volume_fraction_errors["P"]
                self.assertFalse(
                    res.is_identifiable and abs(f_p - x_true) > max(0.10, 4.0 * se_p),
                    msg=f"False identifiable on seed {sd} ({els}, {kw.keys()}): true={x_true:.3f}, got={f_p:.3f}+-{se_p:.3f}",
                )

        # Control: well-separated 3% Cu/Ni mixture under Poisson counting noise is identifiable and accurate,
        # and returned fitted_intensity is unscaled (matching r_wp directly in weighted least squares).
        rng_ctrl = np.random.default_rng(44099)
        pat_cu = _sim_fcc(3.61, "Cu")
        pat_ni = _sim_fcc(3.61 * 1.03, "Ni")
        s_cu = _sim_fcc(3.61 * 1.0008, "Cu").absolute_profile_intensity
        s_ni = _sim_fcc(3.61 * 1.03 * 0.9993, "Ni").absolute_profile_intensity
        x_ctrl = 0.44
        y_ctrl = x_ctrl * s_cu + (1.0 - x_ctrl) * s_ni
        m_ctrl = 1200.0 * y_ctrl / float(np.max(y_ctrl)) + 20.0
        sig_ctrl = np.sqrt(m_ctrl)
        y_obs_ctrl = rng_ctrl.poisson(m_ctrl).astype(np.float64)
        for use_sig in (False, True):
            r_c = pxrd.unmix_multiphase_xrd_weights(
                pat_cu.two_theta_grid_deg,
                y_obs_ctrl,
                [pat_cu, pat_ni],
                phase_names=["Cu", "Ni"],
                intensity_sigma=(sig_ctrl if use_sig else None),
            )
            self.assertTrue(r_c.is_identifiable)
            assert_falsifiable(
                lambda err: within(err, 0.04),  # definition: 3%-separated fcc phases recover volume fraction within 4%
                abs(r_c.volume_fractions["Cu"] - x_ctrl),
                0.35,
                what=f"V23-1 3% Cu/Ni control accuracy (use_sig={use_sig})",
            )
            if use_sig:
                rwp_check = float(
                    np.linalg.norm((y_obs_ctrl - r_c.fitted_intensity) / sig_ctrl)
                    / np.linalg.norm(y_obs_ctrl / sig_ctrl)
                )
                assert_falsifiable(
                    lambda err: within(err, 1.0e-12),  # definition: unscaled fitted_intensity matches weighted r_wp
                    abs(rwp_check - r_c.r_wp),
                    0.3,
                    what="V23-1 unscaled fitted_intensity weighted r_wp consistency",
                )

        # Weighted least squares check: massive noise burst on high-sigma points corrupts unweighted fit while WLS stays exact
        tt_grid = pat_cu.two_theta_grid_deg
        sig_het = np.full(tt_grid.size, 2.0, dtype=np.float64)
        y_het_clean = x_ctrl * pat_cu.absolute_profile_intensity + (1.0 - x_ctrl) * pat_ni.absolute_profile_intensity
        y_het = 800.0 * y_het_clean / float(np.max(y_het_clean)) + 15.0
        # Inject a huge outlier with correspondingly huge known sigma on 20 points overlapping the Ni shoulder
        burst_idx = np.argsort(pat_ni.absolute_profile_intensity)[-20:]
        sig_het[burst_idx] = 5000.0
        y_het_noisy = y_het.copy()
        y_het_noisy[burst_idx] += 4500.0
        r_unw = pxrd.unmix_multiphase_xrd_weights(
            tt_grid, y_het_noisy, [pat_cu, pat_ni], phase_names=["Cu", "Ni"], refine_lattice_strain=False, refine_peak_width=False
        )
        r_wls = pxrd.unmix_multiphase_xrd_weights(
            tt_grid, y_het_noisy, [pat_cu, pat_ni], phase_names=["Cu", "Ni"],
            refine_lattice_strain=False, refine_peak_width=False, intensity_sigma=sig_het,
        )
        assert_falsifiable(
            lambda err: within(err, 0.01),  # analytic: WLS downweights sigma=5000 outlier points by 1/2500^2
            abs(r_wls.volume_fractions["Cu"] - x_ctrl),
            abs(r_unw.volume_fractions["Cu"] - x_ctrl),
            what="V23-1 weighted least squares downweights high-sigma outliers",
        )

        # Small item: strictly underdetermined fit (4 points around the strongest Bragg peak < 7 fitted parameters)
        # with intensity_sigma returns NaN errors and is_identifiable=False (not rejected merely for zero signal).
        pk = int(np.argmax(y_obs_ctrl))
        sl = slice(max(0, pk - 1), max(0, pk - 1) + 4)
        r_under = pxrd.unmix_multiphase_xrd_weights(
            tt_grid[sl],
            y_obs_ctrl[sl],
            [pat_cu, pat_ni],
            phase_names=["Cu", "Ni"],
            fit_linear_background=True,
            refine_lattice_strain=True,
            refine_peak_width=True,
            intensity_sigma=sig_ctrl[sl],
        )
        self.assertFalse(r_under.is_identifiable)
        self.assertTrue(math.isnan(r_under.volume_fraction_errors["Cu"]))
        self.assertTrue(math.isnan(r_under.weight_fraction_errors["Cu"]))


if __name__ == "__main__":
    unittest.main()
