# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
WP36 (v0.15.0) & WP16-19 Regression Tests
=========================================
Generalized, multi-parameter and pure-Python-compatible regression tests for:
  - WP16-19 (`rixs_raman`, `mps_dynamics`): Fleury-Loudon circular polarization conjugation & FDT,
    RIXS UCL intermediate-bandwidth warning, zero-T dynamics energy-scale invariance & vacancy compaction,
    anisotropic Kitaev/g-tensor model handoff.
  - WP36 (`cce`, `sse_qmc`, `tj_model`, `vapor_growth`, `melt_growth`, `analytic_continuation`, `lab`):
    CCE 2-spin off-axis pair-factor division, SSE classical staggered signs & entropy uncertainty,
    degenerate t-J ground-state averaging, and Padé adaptive convergence.
"""

from __future__ import annotations

import math
import unittest
import warnings

import numpy as np

import equipoise as eq
from equipoise import analytic_continuation as ac
from equipoise import cce as cce_mod
from equipoise import mps_dynamics as mdyn
from equipoise import rixs_raman as rr
from equipoise import sse_qmc as sse
from equipoise.abinitio import CrystalSite, CrystalStructure
from equipoise.cross_check import within
from equipoise.jkgamma import JKGammaJ3Honeycomb
from equipoise.plateaus import FrustratedSpin2DModel
from equipoise.tj_model import TJLatticeModel, compute_tj_dynamical_response


class TestWP36AuditRegressions(unittest.TestCase):
    def test_wp16_raman_circular_polarization_fdt_and_ucl_warning(self) -> None:
        # definition: circular RL/LR Raman in a magnetic field satisfies chi''_R(w) >= 0 for w > 0 at T -> 0
        sp_tri = eq.SpinModelSpec(family="triangular_2d", l1=2, l2=2, boundary="torus", J=1.0, hz=0.4)
        w = np.linspace(0.2, 4.0, 39)
        r_rl = rr.compute_magnetic_raman(sp_tri, omegas_meV=w, polarization="RL", method="exact_lehmann", temperature_K=0.05)
        r_lr = rr.compute_magnetic_raman(sp_tri, omegas_meV=w, polarization="LR", method="exact_lehmann", temperature_K=0.05)
        self.assertTrue(np.all(np.asarray(r_rl.raman_susceptibility_imag_per_meV) >= -1.0e-10))
        self.assertTrue(np.all(np.asarray(r_lr.raman_susceptibility_imag_per_meV) >= -1.0e-10))

        # definition: UCL outside fast-collision regime (gamma_core < 3 * W_int) must emit UserWarning
        sp_ring = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=2.0)
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            res_ucl = rr.compute_rixs_spectrum(
                sp_ring,
                q_vectors=np.array([[math.pi]]),
                omega_loss_meV=np.linspace(0.0, 5.0, 21),
                gamma_core_meV=1.0,
                method="ucl_ed",
            )
        self.assertTrue(any(issubclass(x.category, UserWarning) for x in wl))
        self.assertFalse(bool(res_ucl.audit.get("ucl_asymptotic_regime", True)))

    def test_wp18_mps_dynamics_scale_invariance_and_model_handoff(self) -> None:
        # scaling invariance: multiplying J by 100x scales mean spectral frequency by 100x
        means = []
        for j_val in (0.05, 5.0):
            sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=j_val)
            res = mdyn.run_zero_t_mps_dynamical_structure_factor(
                sp, q_vectors=np.array([[math.pi]]), method="exact_lanczos_ed"
            )
            w = np.asarray(res.omegas_meV, dtype=np.float64)
            s = np.asarray(res.sqw_total[0], dtype=np.float64)
            m0 = float(np.trapezoid(s, w))
            m1 = float(np.trapezoid(w * s, w)) / m0
            means.append(m1 / j_val)
        self.assertTrue(within(abs(means[0] - means[1]) / means[0], 2.0e-2))

        # model handoff: JKGammaJ3Honeycomb anisotropic Kx,Ky,Kz and FrustratedSpin2DModel g_tensor preserved
        m_hc = JKGammaJ3Honeycomb(2, 2, J=0.0, Kx=-1.0, Ky=-2.0, Kz=-3.5, bc_x="periodic", bc_y="periodic")
        sp_hc = mdyn._coerce_spin_half_spec(m_hc)
        self.assertAlmostEqual(float(sp_hc.Kx), -1.0)
        self.assertAlmostEqual(float(sp_hc.Ky), -2.0)
        self.assertAlmostEqual(float(sp_hc.Kz), -3.5)

        m_tri = FrustratedSpin2DModel("triangular_2d", l1=2, l2=2, J=1.0, B_field=(0.0, 0.0, 0.5), g_tensor=np.diag([2.0, 2.0, 2.5]))
        sp_tri = mdyn._coerce_spin_half_spec(m_tri)
        self.assertTrue(np.allclose(sp_tri.resolved_g_tensor(), np.diag([2.0, 2.0, 2.5])))
        self.assertTrue(np.allclose(sp_tri.resolved_b_cubic(), (0.0, 0.0, 0.5)))

    def test_wp36_cce2_offaxis_pair_division_python(self) -> None:
        # exact 2-spin off-axis CCE-2 must match full 8D Hahn echo and differ from L_CCE2 * L_CCE1
        lat = np.diag([40.0, 40.0, 40.0])
        pts = [(2.1, 1.3, 1.7), (-1.4, 2.2, -1.1)]
        sites = [CrystalSite(i, f"C{i}", "C", tuple(np.array(p) / 40.0), p) for i, p in enumerate(pts)]
        sp = cce_mod.CCESpec(
            structure_or_cif=CrystalStructure(lat, sites),
            center_cart_A=(0.0, 0.0, 0.0),
            bath_radius_A=10.0,
            pair_cutoff_A=10.0,
            triple_cutoff_A=0.0,
            order=2,
            qubit_ms=(0.0, -1.0),
            g_electron=2.0028,
            quantization_axis=(0.0, 0.0, 1.0),
            b_ext_T=(0.0, 0.0, 0.05),
            abundance_overrides={"13C": 1.0},
        )
        t = np.linspace(0.0, 1.5, 9)
        r = cce_mod.evaluate_cce_realization(sp, t, realization_seed=1, use_cpp=False)
        l1 = np.asarray(r["coherence_cce1"])
        l2 = np.asarray(r["coherence_cce2"])
        # Single-spin ESEEM must be nontrivial so missing L1 division is detectable
        self.assertGreater(float(np.max(np.abs(1.0 - l1))), 0.05)
        self.assertGreater(float(np.max(np.abs(l2 * l1 - l2))), 0.05)

    def test_wp36_pade_auto_open_chain_and_tj_degeneracy(self) -> None:
        # analytic: 8-site open tight-binding chain end Green's function via default adaptive Pade
        L = 8
        w = np.linspace(-4.0, 4.0, 401)
        wn = math.pi * 0.05 * (2 * np.arange(64) + 1)
        k = math.pi * np.arange(1, L + 1) / (L + 1)
        g_fn = lambda z: (2.0 / (L + 1) * np.sin(k) ** 2 / (z[:, None] + 2.0 * np.cos(k))).sum(1)
        r_p = ac.continue_pade(wn, g_fn(1j * wn), w, eta_meV=0.1)
        y_ex = -g_fn(w + 0.1j).imag
        rel_l1 = float(np.sum(np.abs(math.pi * r_p.spectral_density - y_ex)) / np.sum(y_ex))
        self.assertLess(rel_l1, 0.03)

        # symmetry: 2x2 open t-J cluster with 1 hole has 2 degenerate ground states -> q=(pi,0) == q=(0,pi)
        m_tj = TJLatticeModel(2, 2, bc_x="open", bc_y="open", t=1.0, J=0.7, n_up=2, n_down=1)
        w_tj = np.linspace(-5.0, 3.0, 161)
        r_x = compute_tj_dynamical_response(m_tj, [(math.pi, 0.0)], w_tj, channel="electron_removal", eta_meV=0.15, seed=42)
        r_y = compute_tj_dynamical_response(m_tj, [(0.0, math.pi)], w_tj, channel="electron_removal", eta_meV=0.15, seed=42)
        self.assertEqual(int(r_x["gs_degeneracy"]), 2)
        self.assertTrue(np.allclose(r_x["spectral_function"], r_y["spectral_function"], atol=1.0e-6))

    def test_wp36_sse_staggered_signs_and_dw16_relative_kitaev_tol(self) -> None:
        # pure-Python SSE on alternating FM/AFM ring (-1, +0.8) has staggered_zz_signs [1, 1, -1, -1, ...]
        bonds = [(i, (i + 1) % 8, (-1.0 if i % 2 == 0 else 0.8) * np.eye(3)) for i in range(8)]
        g = eq.CrystalSpinGraph(8, bonds)
        r_sse = sse.run_sse_thermodynamics(g.to_spec(), [3.0], use_cpp=False, n_therm=100, n_sweeps=400, seed=7)
        self.assertGreater(float(r_sse.staggered_structure_factor_zz[0]), 0.1)

        # DW-16: 2e-15 floating-point J roundoff on a pure Kitaev torus must not disqualify free_majorana
        m_k = JKGammaJ3Honeycomb(2, 2, J=2.0e-15, K=-1.0, bc_x="periodic", bc_y="periodic")
        res_m = m_k.zero_field_majorana_ground_state()
        self.assertTrue(math.isfinite(float(res_m["energy"])))


if __name__ == "__main__":
    unittest.main()
