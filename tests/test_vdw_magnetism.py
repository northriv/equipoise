# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Unit & falsifiability tests for `equipoise.vdw_magnetism`."""

from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise.units import KB_MEV_PER_K, MUB_MEV_PER_T
from equipoise.vdw_magnetism import (
    SpinConfigEnergySample,
    VdWInterlayerSpec,
    VdWLayerSpec,
    build_vdw_multilayer_lswt,
    callen_brillouin_spin_expectation,
    evaluate_registry_interlayer_exchange,
    fit_four_state_anisotropic_exchange,
    scan_tyablikov_magnetization,
    scan_vdw_interlayer_sliding_energy,
    scan_vdw_metamagnetic_field,
    solve_tyablikov_callen_tc,
)
from equipoise.verification import assert_falsifiable


class TestVdWMagnetism(unittest.TestCase):
    def test_callen_brillouin_limits_and_stability(self) -> None:
        # Exact S = 1/2 Tyablikov identity: <S^z> = 1 / (2 (1 + 2 Phi))
        for phi in (0.0, 0.25, 1.0, 5.0, 100.0, 1.0e6):
            val = callen_brillouin_spin_expectation(0.5, phi)
            self.assertAlmostEqual(float(val), 0.5 / (1.0 + 2.0 * phi), places=13)
        # High-Phi asymptote S(S+1)/(3 Phi) for S = 1, 3/2, 2, 5/2
        for s_val in (1.0, 1.5, 2.0, 2.5):
            self.assertAlmostEqual(float(callen_brillouin_spin_expectation(s_val, 0.0)), s_val, places=14)
            phi_big = 1.0e7
            m_big = float(callen_brillouin_spin_expectation(s_val, phi_big))
            asymp = s_val * (s_val + 1.0) / (3.0 * phi_big)
            self.assertLess(abs(m_big - asymp) / asymp, 1.0e-6)

    def test_mermin_wagner_2d_isotropic_zero_tc_and_exact_anisotropic_integral(self) -> None:
        # 1. Isotropic 2D honeycomb FM (S = 3/2, gap = 0) -> Mermin-Wagner T_C = 0
        iso_fm = VdWLayerSpec(lattice="honeycomb", spin_s=1.5, j1_iso_meV=-2.0, sia_D_meV=0.0)
        res_iso_fm = solve_tyablikov_callen_tc(build_vdw_multilayer_lswt(iso_fm, n_layers=1), nk=24)
        self.assertTrue(res_iso_fm.mermin_wagner_disordered)
        self.assertEqual(res_iso_fm.tc_K, 0.0)

        # 2. Isotropic 2D square Neel AFM (S = 1/2, gap = 0) -> Mermin-Wagner T_N = 0
        iso_afm = VdWLayerSpec(lattice="square", spin_s=0.5, j1_iso_meV=2.0, sia_D_meV=0.0)
        res_iso_afm = solve_tyablikov_callen_tc(build_vdw_multilayer_lswt(iso_afm, n_layers=1), nk=24)
        self.assertTrue(res_iso_afm.mermin_wagner_disordered)
        self.assertEqual(res_iso_afm.tc_K, 0.0)

        # 3. Quantum S = 1/2 SIA vanishing: D_SIA alone cannot open a gap for S = 1/2!
        s_half_sia = VdWLayerSpec(lattice="square", spin_s=0.5, j1_iso_meV=-2.0, sia_D_meV=-1.0)
        res_sh = solve_tyablikov_callen_tc(build_vdw_multilayer_lswt(s_half_sia, n_layers=1), nk=24)
        self.assertTrue(res_sh.mermin_wagner_disordered)
        self.assertEqual(res_sh.tc_K, 0.0)

        # 4. Exact 1-sublattice 2D square FM with XXZ anisotropy vs closed-form Callen-Watson sum
        j_fm = 2.0
        dj = 0.4  # J_zz = -(j_fm + dj)
        nk = 32
        spec_sq = VdWLayerSpec(lattice="square", spin_s=1.5, j1_iso_meV=-j_fm, j1_xxz_delta_meV=-dj)
        mod_sq = build_vdw_multilayer_lswt(spec_sq, n_layers=1)
        res_sq = solve_tyablikov_callen_tc(mod_sq, nk=nk)
        self.assertFalse(res_sq.mermin_wagner_disordered)
        # Analytic dispersion on square lattice: omega(q) = 2*S*(2*j_fm*(2 - cos qx - cos qy) + 4*dj)?
        # Wait: H = sum_{<i,j>} S_i^T J S_j with z = 4 undirected bonds per site = 2 bonds/cell:
        #   omega(q) = S * [4*dj + 2*j_fm*(2 - cos(qx) - cos(qy))] -> check exact formula!
        # For S=3/2, each site has 4 neighbors; E_flip = 4*S*(j_fm + dj) - 2*S*j_fm*(cos qx + cos qy)
        qx = 2.0 * math.pi * np.arange(nk) / nk
        g1, g2 = np.meshgrid(qx, qx, indexing="ij")
        w_exact = 1.5 * (4.0 * dj + 2.0 * j_fm * (2.0 - np.cos(g1) - np.cos(g2)))
        tc_ref = ((1.5 + 1.0) / (3.0 * float(np.mean(1.0 / w_exact)))) / KB_MEV_PER_K
        self.assertLess(abs(res_sq.tc_K - tc_ref) / tc_ref, 1.0e-7)

        # Negative control: perturbing anisotropy dj must fail the exact match
        def passes_tc(dj_val: float) -> bool:
            sp = VdWLayerSpec(lattice="square", spin_s=1.5, j1_iso_meV=-j_fm, j1_xxz_delta_meV=-dj_val)
            r = solve_tyablikov_callen_tc(build_vdw_multilayer_lswt(sp, n_layers=1), nk=nk)
            return abs(r.tc_K - tc_ref) <= 1.0e-4 * tc_ref

        assert_falsifiable(passes_tc, dj, dj * 1.25, what="2D anisotropic Tyablikov T_C")

    def test_thickness_dependent_tc_and_magnetization_curve(self) -> None:
        layer = VdWLayerSpec(lattice="honeycomb", spin_s=1.5, j1_iso_meV=-2.2, sia_D_meV=-0.4)
        inter = VdWInterlayerSpec(j_perp_iso_meV=-0.4)
        r1 = solve_tyablikov_callen_tc(build_vdw_multilayer_lswt(layer, n_layers=1, interlayer_spec=inter), nk=18)
        r2 = solve_tyablikov_callen_tc(build_vdw_multilayer_lswt(layer, n_layers=2, interlayer_spec=inter), nk=18)
        r3 = solve_tyablikov_callen_tc(build_vdw_multilayer_lswt(layer, n_layers=3, interlayer_spec=inter), nk=18)
        # Monotonic thickness enhancement T_C(1L) < T_C(2L) < T_C(3L)
        self.assertLess(r1.tc_K, r2.tc_K)
        self.assertLess(r2.tc_K, r3.tc_K)

        # Finite-T magnetization curve vanishes above T_C and approaches S at T = 0
        m_scan = scan_tyablikov_magnetization(
            build_vdw_multilayer_lswt(layer, n_layers=1),
            [0.0, 0.3 * r1.tc_K, 0.7 * r1.tc_K, 1.2 * r1.tc_K],
            nk=16,
        )
        ratios = m_scan["order_parameter_ratio"]
        self.assertAlmostEqual(float(ratios[0]), 1.0, places=6)
        self.assertGreater(float(ratios[1]), float(ratios[2]))
        self.assertEqual(float(ratios[3]), 0.0)

    def test_bilayer_metamagnetic_spin_flip_and_registry_switching(self) -> None:
        # Easy-axis A-type AFM bilayer: spin-flip transition at g * mu_B * B_flip = J_perp * S
        s_val = 1.5
        j_perp = 0.25
        layer = VdWLayerSpec(lattice="square", spin_s=s_val, j1_iso_meV=-2.0, sia_D_meV=-0.6, g_factor=2.0)
        inter = VdWInterlayerSpec(j_perp_iso_meV=j_perp)
        b_flip_exact = (j_perp * s_val) / (layer.g_factor * MUB_MEV_PER_T)
        fields = np.linspace(0.0, 2.0 * b_flip_exact, 41)
        scan = scan_vdw_metamagnetic_field(layer, n_layers=2, interlayer_spec=inter, fields_T=fields)
        self.assertAlmostEqual(float(scan["magnetization_muB_per_ion"][0]), 0.0, places=5)
        self.assertAlmostEqual(float(scan["magnetization_muB_per_ion"][-1]), 2.0 * s_val, places=5)
        self.assertTrue(len(scan["transition_fields_T"]) == 1)
        b_step = float(fields[1] - fields[0])
        self.assertLess(abs(scan["transition_fields_T"][0] - b_flip_exact), b_step)

        # Registry sliding switches from A_AFM at Delta r = (0, 0) to FM at shifted registry
        slide = scan_vdw_interlayer_sliding_energy([(0.0, 0.0), (2.5, 0.0)], spin_s=1.5)
        self.assertEqual(slide["preferred_order"][0], "A_AFM")
        self.assertEqual(slide["preferred_order"][1], "FM")
        self.assertGreater(evaluate_registry_interlayer_exchange((0.0, 0.0)), 0.0)

    def test_four_state_anisotropic_exchange_extraction_and_rank_guardrail(self) -> None:
        rng = np.random.default_rng(7)
        j_true = np.array(
            [
                [-1.8, 0.25, -0.15],
                [-0.25, -1.6, 0.30],
                [0.15, 0.30, -2.1],
            ],
            dtype=np.float64,
        )
        d_sia_true = -0.35
        e0_true = -125.0
        s_len = 1.5
        samples = []
        for ic in range(24):
            vecs = rng.normal(size=(2, 3))
            vecs = s_len * vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
            e_val = e0_true + float(vecs[0] @ j_true @ vecs[1]) + d_sia_true * float(np.sum(vecs[:, 2] ** 2))
            samples.append(SpinConfigEnergySample(spin_vectors=vecs, energy=e_val, label=f"cfg_{ic}"))

        fit = fit_four_state_anisotropic_exchange(samples, mode="full_3x3_target_bond", target_bond=(0, 1))
        self.assertLess(float(np.max(np.abs(fit["j_tensor_3x3_meV"] - j_true))), 1.0e-11)
        self.assertAlmostEqual(fit["d_sia_meV"], d_sia_true, places=11)
        self.assertLess(fit["rms_residual_meV"], 1.0e-12)
        self.assertIsNotNone(fit["jackknife_se_meV"])

        # Negative control: collinear z-only configurations cannot separate J_zz from D_SIA
        collinear = [
            SpinConfigEnergySample(np.array([[0.0, 0.0, s_len], [0.0, 0.0, s_len]]), -10.0),
            SpinConfigEnergySample(np.array([[0.0, 0.0, s_len], [0.0, 0.0, -s_len]]), -6.0),
            SpinConfigEnergySample(np.array([[0.0, 0.0, -s_len], [0.0, 0.0, s_len]]), -6.0),
            SpinConfigEnergySample(np.array([[0.0, 0.0, -s_len], [0.0, 0.0, -s_len]]), -10.0),
        ]
        with self.assertRaises(ValueError):
            fit_four_state_anisotropic_exchange(collinear, mode="xxz_sia", target_bond=(0, 1))


if __name__ == "__main__":
    unittest.main()
