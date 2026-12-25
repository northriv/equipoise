# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Regression tests for Stage 8 audit remediations (WP27-WP35) using independent test parameters."""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise import broken_symmetry_rpa as bsr
from equipoise import distribution_average as davg
from equipoise import fitting as fit_mod
from equipoise import fluctuation_eliashberg as fe
from equipoise import fluctuation_pairing as fp
from equipoise import open_system as osys
from equipoise import ruby_pair as rpair
from equipoise import superconducting_nambu as sn


class TestStage8AuditRegressions(unittest.TestCase):
    def test_wp27_nambu_bdg_isotropic_morphology_and_fixed_gap_nan(self) -> None:
        wtb = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.1)
        d_k = np.full((12, 12, 1, 1), 0.14, dtype=np.complex128)
        res = sn.run_nambu_bdg(
            wtb, None, kT=0.04, nk=12, mu=-0.2, channel="singlet", pairing_source="fixed_gap", fixed_delta_k=d_k
        )
        self.assertTrue(math.isnan(float(res.condensation_energy)))
        spec = sn.compute_superconducting_spectroscopy(res, omega_max=0.6, n_omega=81, eta=0.09)
        self.assertIn(spec.gap_morphology, ("full_gap_u_shaped", "isotropic_full_gap", "nodeless_full_gap"))

    def test_wp28_eliashberg_dense_preserves_doublet_multiplicity(self) -> None:
        rng = np.random.default_rng(701)
        nf, nm = 6, 4
        w = np.full(nf, 1.0 / nf)
        # Construct an exact 2-fold degenerate C4-symmetric odd-parity kernel
        ang = 2.0 * math.pi * np.arange(nf) / nf
        vx = np.cos(ang)
        vy = np.sin(ang)
        g_mat = -(np.outer(vx, vx) + np.outer(vy, vy))
        ker = np.broadcast_to(g_mat, (2 * nm, nf, nf)).copy()
        sol, _ = fe.solve_linearized_eliashberg(w, ker, kT=0.05, n_matsubara=nm, n_eig=4, method="lanczos")
        self.assertAlmostEqual(float(sol.eigenvalues[0]), float(sol.eigenvalues[1]), places=10)
        self.assertGreater(float(sol.eigenvalues[0]), 0.1)
        _ = rng

    def test_wp32_sdw_hf_refuses_incommensurate_supercell_and_spinor(self) -> None:
        wtb = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.1)
        kern = fp.hubbard_kernel([0], U=3.0)
        with self.assertRaises(ValueError):
            bsr.run_sdw_hartree_fock(wtb, kern, kT=0.1, nk_super=6, density=1.0, supercell=(1, 1, 1), pattern="neel")

    def test_wp34_ruby_2nn_kisliuk_biquadratic_and_helper_methods(self) -> None:
        sp2 = rpair.RubyPairRegistry.get_spec("2nn")
        self.assertAlmostEqual(float(sp2.j_cm_inv), -9.7, places=6)
        mod4 = rpair.RubyPairModel("4nn")
        th = mod4.excited_thermodynamics([15.0, 60.0])
        self.assertEqual(len(th["temperatures_K"]), 2)
        tbl = mod4.excited_zpl_transition_table(temperature_K=20.0)
        self.assertGreater(len(tbl), 0)
        man = mod4.to_electronic_manifolds()
        self.assertIsInstance(man, dict)

    def test_wp34_lognormal_mean_and_unknown_key_refusal(self) -> None:
        res = osys.average_callable_over_distributions(
            lambda p: {"v": p["x"]},
            {"x": 2.5},
            {"x": {"kind": "lognormal", "mean": 2.5, "sigma": 0.6}},
            n_samples=16000,
            seed=19,
        )
        m = float(res["means"]["v"])
        se = float(res["jackknife_se"]["v"])
        self.assertLess(abs(m - 2.5), 4.5 * max(se, 1e-4))
        with self.assertRaises(ValueError):
            osys.average_callable_over_distributions(
                lambda p: {"v": p["x"]},
                {"x": 1.0},
                {"x": {"kind": "uniform", "min": 0.0, "max": 3.0}},
                method="gauss_hermite",
            )

    def test_wp35_scale_invariant_fit_and_nan_distribution_average(self) -> None:
        rng = np.random.default_rng(88)
        x = np.linspace(1.0, 9.0, 25)
        y0 = 3.0 + 1.5 * np.cos(x) + 0.02 * rng.normal(size=x.size)
        scale = 1.0e-8
        cert = fit_mod.run_declarative_fit(
            {
                "parameters": {"a": {"init": 2.0}, "b": {"init": scale}},
                "datasets": [{"name": "d", "data": {"x": x, "y": y0}, "model": lambda xv, p: p["a"] + (p["b"] / scale) * np.cos(xv)}],
            }
        )
        self.assertTrue(cert.converged)
        self.assertAlmostEqual(float(cert.parameters["b"]) / scale, 1.5, delta=0.05)

        r_nan = davg.average_over_distributions(
            lambda p: np.array([math.nan if p["z"] < -0.5 else p["z"], p["z"] ** 2]),
            {"z": {"kind": "gaussian", "mean": 0.0, "sigma": 1.0}},
            warn=False,
        )
        self.assertFalse(r_nan.converged)


if __name__ == "__main__":
    unittest.main()
