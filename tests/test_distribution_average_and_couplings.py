# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Distribution averages with a convergence check, sweep convolution, and readable symmetry-allowed couplings."""

from __future__ import annotations

import math
import unittest
import warnings

import numpy as np

from equipoise.distribution_average import average_over_distributions, convolve_sweep, quadrature_rule
from equipoise.property_tensors import CoupledQuantity, SymmetryOperation, allowed_couplings, invariant_tensor_basis


class QuadratureRuleTest(unittest.TestCase):
    def test_scalar_moments(self):
        x, w = quadrature_rule({"kind": "gaussian", "mean": 2.0, "sigma": 0.3}, 5)
        self.assertAlmostEqual(float(w @ x), 2.0, places=12)
        self.assertAlmostEqual(float(w @ (x - 2.0) ** 2), 0.09, places=12)
        x, w = quadrature_rule({"kind": "gaussian", "mean": 5.0, "sigma_rel": 0.02}, 5)
        self.assertAlmostEqual(float(w @ (x - 5.0) ** 2), 0.01, places=12)
        x, w = quadrature_rule({"kind": "uniform", "min": 1.0, "max": 3.0}, 4)
        self.assertAlmostEqual(float(w @ x ** 3), (3.0 ** 4 - 1.0) / 8.0, places=12)
        x, w = quadrature_rule({"kind": "lognormal", "median": 2.0, "sigma_log": 0.4}, 20)
        self.assertAlmostEqual(float(w @ x), 2.0 * math.exp(0.08), places=10)
        x, w = quadrature_rule({"kind": "lognormal", "mean": 2.0, "sigma_log": 0.4}, 20)
        self.assertAlmostEqual(float(w @ x), 2.0, places=10)
        x, w = quadrature_rule({"kind": "discrete", "values": [1, 2, 4], "weights": [1, 1, 2]}, 3)
        self.assertAlmostEqual(float(w @ x), 2.75, places=12)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=12)

    def test_lorentzian_is_truncated_cauchy(self):
        # P(|x - c| < g) of a Cauchy distribution truncated at 50 hwhm, renormalized
        x, w = quadrature_rule({"kind": "lorentzian", "center": 1.0, "hwhm": 0.1}, 400)
        inside = float(w[np.abs(x - 1.0) < 0.1].sum())
        self.assertAlmostEqual(inside, (math.pi / 2) / (2 * math.atan(50.0)), delta=0.01)

    def test_directions(self):
        v, w = quadrature_rule({"kind": "sphere"}, 6)
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.einsum("k,ki,kj->ij", w, v, v), np.eye(3) / 3.0, atol=1e-12)
        sig = math.radians(2.0)
        v, w = quadrature_rule({"kind": "cone", "axis": [1.0, 1.0, 0.0], "sigma_deg": 2.0}, 12)
        axis = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
        # <theta^2> = 2 sigma^2 for a 2-D Gaussian tilt, so <cos theta> = 1 - sigma^2 to leading order
        self.assertAlmostEqual(float(w @ (v @ axis)), 1.0 - sig ** 2, delta=1e-6)
        np.testing.assert_allclose(w @ v, float(w @ (v @ axis)) * axis, atol=1e-12)   # symmetric about the axis


class DistributionAverageTest(unittest.TestCase):
    def test_smooth_function_converges_at_once(self):
        res = average_over_distributions(lambda p: p["x"] ** 2, {"x": {"kind": "gaussian", "mean": 1.0, "sigma": 0.5}})
        self.assertTrue(res.converged)
        self.assertAlmostEqual(float(res.mean), 1.25, places=12)
        self.assertEqual(res.history[0][0], 13)

    def test_sharp_peak_needs_many_nodes(self):
        # A peak of width 0.005 T averaged over a 2 % spread of 5.69 T (sigma = 0.114 T)
        f = lambda p: 1.0 / ((p["h"] - 5.69) ** 2 + 0.005 ** 2)
        spec = {"h": {"kind": "gaussian", "mean": 5.69, "sigma_rel": 0.02}}
        xs = np.linspace(5.69 - 1.5, 5.69 + 1.5, 600001)
        sig = 0.02 * 5.69
        ref = float(np.trapezoid(f({"h": xs}) * np.exp(-0.5 * ((xs - 5.69) / sig) ** 2), xs) / (math.sqrt(2 * math.pi) * sig))
        coarse = average_over_distributions(f, spec, n_nodes=7, check_convergence=False)
        self.assertGreater(abs(float(coarse.mean) / ref - 1.0), 0.5)          # 7 nodes: far off
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            short = average_over_distributions(f, spec, n_nodes=7, max_nodes=13)
        self.assertFalse(short.converged)
        self.assertTrue(any(issubclass(c.category, RuntimeWarning) for c in caught))
        good = average_over_distributions(f, spec, n_nodes=7, rtol=1e-3, max_nodes=2049)  # verification: ok (quadrature node cap, not an expected value)
        self.assertTrue(good.converged)
        self.assertAlmostEqual(float(good.mean) / ref, 1.0, delta=5e-3)

    def test_mapping_output_product_and_direction(self):
        def f(p):
            return {"a": p["x"] * p["y"], "b": np.array([p["x"], p["n"][2] ** 2])}
        res = average_over_distributions(f, {"x": {"kind": "uniform", "min": 0.0, "max": 2.0},
                                             "y": {"kind": "gaussian", "mean": 3.0, "sigma": 1.0},
                                             "n": {"kind": "sphere"}}, n_nodes=3)
        self.assertTrue(res.converged)
        self.assertAlmostEqual(float(res.mean["a"]), 3.0, places=10)
        np.testing.assert_allclose(res.mean["b"], [1.0, 1.0 / 3.0], atol=1e-10)

    def test_discrete_is_exact(self):
        res = average_over_distributions(lambda p: p["x"], {"x": {"kind": "discrete", "values": [1.0, 3.0]}})
        self.assertTrue(res.converged)
        self.assertEqual(res.n_evaluations, 2)
        self.assertAlmostEqual(float(res.mean), 2.0)

    def test_kinked_gaussian_converges_without_warning_at_default_max_nodes(self):
        # analytic: E[exp(-a * max(0, X))] for X ~ N(mu, sigma^2) via exact normal CDF
        mu, sig, a = 3.2, 1.0, 0.35
        norm_cdf = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        exact = norm_cdf(-mu / sig) + math.exp(-a * mu + 0.5 * a * a * sig * sig) * norm_cdf(
            (mu - a * sig * sig) / sig
        )
        f = lambda p: math.exp(-a * max(0.0, p["x"]))
        spec = {"x": {"kind": "gaussian", "mean": mu, "sigma": sig}}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = average_over_distributions(f, spec, n_nodes=11, rtol=1.0e-5)
        self.assertTrue(res.converged)
        self.assertEqual(res.n_nodes, 161)
        self.assertFalse(any(issubclass(c.category, RuntimeWarning) for c in caught))
        self.assertAlmostEqual(float(res.mean), exact, delta=5.0e-6)


class ConvolveSweepTest(unittest.TestCase):
    def test_linear_is_kept_and_edges_reported(self):
        x = np.linspace(0.0, 10.0, 2001)
        res = convolve_sweep(x, 2.0 * x + 1.0, sigma=0.2)
        inner = (x > 1.0) & (x < 9.0)
        np.testing.assert_allclose(res.y[inner], 2.0 * x[inner] + 1.0, atol=1e-6)
        self.assertAlmostEqual(float(res.edge_weight_lost[0]), 0.5, delta=1e-6)
        self.assertFalse(res.under_resolved)

    def test_relative_width_matches_quadrature(self):
        x = np.linspace(4.0, 7.5, 7001)
        y = 1.0 / ((x - 5.69) ** 2 + 0.005 ** 2)
        conv = convolve_sweep(x, y, sigma_rel=0.02)
        i = int(np.argmin(np.abs(x - 5.69)))
        quad = average_over_distributions(lambda p: 1.0 / ((p["h"] - 5.69) ** 2 + 0.005 ** 2),
                                          {"h": {"kind": "gaussian", "mean": float(x[i]), "sigma_rel": 0.02}},
                                          max_nodes=2049)
        self.assertAlmostEqual(float(conv.y[i]) / float(quad.mean), 1.0, delta=5e-3)

    def test_coarse_grid_is_flagged(self):
        x = np.linspace(0.0, 1.0, 11)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = convolve_sweep(x, x, sigma=0.05)
        self.assertTrue(res.under_resolved)
        self.assertTrue(caught)


def _c2h_4g():
    """C2h (frame a, b, c*; C2 || b) for a two-sublattice magnet on Wyckoff 4g: inversion and m_b swap A <-> B."""
    return [SymmetryOperation(np.eye(3), False, False, "E"),
            SymmetryOperation(np.diag([-1.0, 1.0, -1.0]), False, False, "C2b"),
            SymmetryOperation(-np.eye(3), True, False, "I"),
            SymmetryOperation(np.diag([1.0, -1.0, 1.0]), True, False, "m_b")]


def _d3d(c2h):
    th = 2.0 * math.pi / 3.0
    r3 = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
    return [SymmetryOperation(np.linalg.matrix_power(r3, k) @ g.rotation, g.swaps_sublattices, False, f"{k}{g.label}")
            for k in range(3) for g in c2h]


E = CoupledQuantity("E")
M = CoupledQuantity("M", kind="axial", time_odd=True)
N = CoupledQuantity("N", kind="axial", time_odd=True, staggered=True)


class AllowedCouplingsTest(unittest.TestCase):
    def test_monoclinic_4g_trilinear(self):
        res = allowed_couplings(_c2h_4g(), [E, M, N], axis_labels=("a", "b", "c*"))
        self.assertEqual(res.dimension, 13)
        ec = sorted(m for m in res.allowed_monomials if m.startswith("E_c* "))
        self.assertEqual(ec, ["E_c* M_a N_b", "E_c* M_b N_a", "E_c* M_b N_c*", "E_c* M_c* N_b"])
        self.assertNotIn("E_c* M_a N_a", res.allowed_monomials)
        self.assertEqual(res.operation_labels, ("E", "C2b", "I", "m_b"))
        self.assertEqual(res.sign_table["E_c*"], (1, -1, -1, 1))
        self.assertEqual(res.sign_table["M_a"], (1, -1, 1, -1))
        self.assertEqual(res.sign_table["N_b"], (1, 1, -1, -1))
        # same count as the lower-level API with the product character
        chars = [-1.0 if op.swaps_sublattices else 1.0 for op in _c2h_4g()]
        n_low = len(invariant_tensor_basis([op.rotation for op in _c2h_4g()], ("polar", "axial", "axial"), characters=chars))
        self.assertEqual(n_low, 13)

    def test_trigonal_d3d_trilinear(self):
        res = allowed_couplings(_d3d(_c2h_4g()), [E, M, N], axis_labels=("a", "b", "c*"))
        self.assertEqual(res.dimension, 4)
        self.assertIn("E_c* M_a N_b - E_c* M_b N_a", res.invariants)
        self.assertIsNone(res.sign_table["E_a"][res.operation_labels.index("1E")])   # C3 mixes a and b

    def test_time_reversal(self):
        c2h = _c2h_4g()
        gray = c2h + [SymmetryOperation(g.rotation, g.swaps_sublattices, True, g.label + "'") for g in c2h]
        self.assertGreater(allowed_couplings(c2h, [E, N]).dimension, 0)      # linear E.N without time reversal
        self.assertEqual(allowed_couplings(gray, [E, N]).dimension, 0)       # forbidden in the gray group
        self.assertEqual(allowed_couplings(gray, [E, M, N]).dimension, 13)   # M N is time-even

    def test_repeated_and_rank2(self):
        d3d = _d3d(_c2h_4g())
        res = allowed_couplings(d3d, [E, E], axis_labels=("a", "b", "c*"))
        self.assertEqual(res.invariants, ("E_a E_a + E_b E_b", "E_c* E_c*"))
        eps = CoupledQuantity("eps", rank=2)
        self.assertEqual(allowed_couplings(d3d, [eps, E]).dimension, 0)      # no piezoelectricity with inversion
        self.assertEqual(allowed_couplings(d3d, [eps]).dimension, 2)         # trace parts: eps_xx + eps_yy, eps_zz
        # tuple operations are accepted
        self.assertEqual(allowed_couplings([(op.rotation, op.swaps_sublattices) for op in _c2h_4g()], [E, M, N]).dimension, 13)


if __name__ == "__main__":
    unittest.main()
