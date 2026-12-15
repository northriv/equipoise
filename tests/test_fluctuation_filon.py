# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Graded-panel Filon `tau` quadrature (`fluctuation_filon`): rule, nodes, weights and accuracy."""

from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(_REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from equipoise import fluctuation_filon as ff  # noqa: E402
from equipoise import verification  # noqa: E402

_W = 4.0  # band width used throughout; the rule depends only on beta * W


def _gl_oracle(beta: float, params: dict, m: np.ndarray) -> np.ndarray:
    """Independent weights: Gauss-Legendre quadrature of `exp(i w t) l_j(t)` on every panel."""
    m = np.asarray(m, dtype=np.int64)
    n = params["n_nodes"]
    w = np.zeros((m.size, n), dtype=np.complex128)
    for na, nb, p, off in ff._panel_table(params):
        t = ff._lgl_nodes(p)
        for i, mm in enumerate(m):
            wl = 2.0 * math.pi * float(mm) * (nb - na) / float(1 << 33)
            ng = int(math.ceil((p + 1 + abs(wl) + 10.0 * abs(wl) ** (1.0 / 3.0) + 8.0) / 2.0))
            xg, wg = np.polynomial.legendre.leggauss(ng)
            ell = ff._lagrange_barycentric(t, xg)
            phase = np.exp(2j * math.pi * float(mm) * ((na + nb) / float(1 << 33)))
            w[i, off : off + p + 1] += beta * ((nb - na) / float(1 << 33)) * phase * ((wg * np.exp(1j * wl * xg)) @ ell)
    return w


def _exact_exponential_transform(beta: float, s: np.ndarray, omega: np.ndarray, mirrored: bool) -> np.ndarray:
    """`int_0^beta exp(i Omega tau) exp(-s tau) dtau` (or `exp(-s (beta - tau))`), bosonic `Omega`: shape (m, s)."""
    s_ = s[None, :]
    om = omega[:, None]
    num = -np.expm1(-s_ * beta)
    den = s_ + 1j * om if mirrored else s_ - 1j * om
    zero = (s_ == 0.0) & (om == 0.0)
    return np.where(zero, beta, num / np.where(den == 0.0, 1.0, den))


class TestFilonRule(unittest.TestCase):
    def test_node_counts_follow_the_closed_form_rule(self):
        lams = (3, 20, 40, 80, 90, 200, 225, 400, 450, 500, 1000, 2000, 5000)
        # snapshot: node counts of the panel rule; they guard the rule against unintended changes. Whether
        # these nodes reach `tol` is tested against exact transforms in `TestFilonWeights`.
        expected = {
            1e-8: (11, 23, 30, 41, 43, 63, 66, 85, 87, 89, 105, 124, 145),
            1e-10: (13, 25, 34, 46, 48, 70, 74, 98, 103, 106, 124, 147, 174),
            1e-12: (15, 28, 37, 50, 53, 77, 81, 107, 113, 119, 142, 168, 201),
        }
        for tol, ns in expected.items():
            got = tuple(ff.filon_default_params(lam / _W, _W, tol)["n_nodes"] for lam in lams)
            self.assertEqual(got, ns, msg=f"tol={tol}")
        # the count depends only on beta * W
        self.assertEqual(ff.filon_default_params(10.0, 50.0)["n_nodes"], ff.filon_default_params(125.0, 4.0)["n_nodes"])

    def test_node_structure_and_exact_mirror_symmetry(self):
        for lam in (0.1, 20.0, 450.0, 1000.0, 5000.0):
            beta = lam / _W
            prm = ff.filon_default_params(beta, _W)
            tau = ff.filon_nodes(beta, prm)
            self.assertEqual(tau.size, prm["n_nodes"])
            self.assertEqual(tau[0], 0.0)
            self.assertEqual(tau[-1], beta)
            self.assertTrue(np.all(np.diff(tau) > 0.0))
            np.testing.assert_array_equal(tau + tau[::-1], np.full(tau.size, beta))
            self.assertEqual(bool(np.any(tau == 0.5 * beta)), tau.size % 2 == 1)
            w = ff.filon_weights(beta, prm, np.arange(-5, 300))
            np.testing.assert_array_equal(w[:, ::-1], np.conj(w))
            self.assertTrue(w.flags["C_CONTIGUOUS"])

    def test_rows_do_not_depend_on_the_requested_window(self):
        for lam in (20.0, 200.0, 1000.0):
            beta = lam / _W
            prm = ff.filon_default_params(beta, _W)
            full = ff.filon_weights(beta, prm, np.arange(256))
            chunks = np.concatenate([ff.filon_weights(beta, prm, np.arange(a, min(a + 30, 256))) for a in range(0, 256, 30)])
            np.testing.assert_array_equal(chunks, full)
            for m in (0, 1, 17, 255):
                np.testing.assert_array_equal(ff.filon_weights(beta, prm, [m])[0], full[m])

    def test_errors(self):
        prm = ff.filon_default_params(25.0, _W)
        with self.assertRaises(ValueError):
            ff.filon_weights(25.0, prm, [1 << 20])
        with self.assertRaises(ValueError):
            ff.filon_default_params(25.0, _W, 0.0)
        with self.assertRaises(ValueError):
            ff.filon_default_params(25.0, _W, 1.0)
        bad = dict(ff.filon_default_params(250.0, _W))
        self.assertGreaterEqual(len(bad["breaks"]), 1)
        bad["breaks"] = [bad["breaks"][0], bad["breaks"][0]]
        bad["degrees"] = [bad["degrees"][0]] * 2
        with self.assertRaises(ValueError):
            ff.filon_nodes(250.0, bad)


class TestFilonWeights(unittest.TestCase):
    def test_polynomials_are_integrated_exactly(self):
        """`sum_nu w P_k(y_nu) = beta e^{i pi m} i^k j_k(pi m)`, `y = 2 tau / beta - 1`, `k <= 8`, `m < 512`."""
        m = np.arange(512)
        sign = np.where(m % 2 == 0, 1.0, -1.0)  # cos(pi m); sin(pi m) = 0 exactly
        jk = np.zeros((m.size, 9))
        jk[0, 0] = 1.0
        for i in range(1, m.size):
            x = math.pi * m[i]
            if x > 9.0:  # forward recurrence, stable for k < x
                jk[i, 0], jk[i, 1] = 0.0, -sign[i] / x
                for k in range(1, 8):
                    jk[i, k + 1] = (2 * k + 1) / x * jk[i, k] - jk[i, k - 1]
            else:  # Miller backward recurrence, normalized by j_1 = -cos(x) / x
                y_next, y = 0.0, 1e-30
                vals = {}
                for k in range(60, 0, -1):
                    y_next, y = y, (2 * k + 1) / x * y - y_next
                    if k - 1 <= 8:
                        vals[k - 1] = y
                scale = (-sign[i] / x) / vals[1]
                jk[i] = [vals[k] * scale for k in range(9)]
        ref_unit = jk * np.array([1.0, 1j, -1.0, -1j, 1.0, 1j, -1.0, -1j, 1.0])[None, :]  # i^k j_k(pi m)
        for lam in (20.0, 200.0, 1000.0):
            beta = lam / _W
            prm = ff.filon_default_params(beta, _W)
            tau = ff.filon_nodes(beta, prm)
            w = ff.filon_weights(beta, prm, m)
            got = w @ ff._legendre_all(8, 2.0 * tau / beta - 1.0)
            ref = beta * sign[:, None] * ref_unit
            # analytic reference; 2e-15 is a few double-precision roundings (measured <= 5e-16)
            self.assertLess(float(np.max(np.abs(got - ref))) / beta, 2e-15, msg=f"beta W = {lam}")

    def test_agrees_with_an_independent_gauss_legendre_oracle(self):
        m = np.arange(0, 512, 17)
        for lam in (20.0, 200.0, 1000.0):
            beta = lam / _W
            prm = ff.filon_default_params(beta, _W)
            err = float(np.max(np.abs(ff.filon_weights(beta, prm, m) - _gl_oracle(beta, prm, m)))) / beta
            # independent quadrature; 2e-13 bounds the rounding of the oracle's phases exp(i w x) with
            # |w| up to 2 pi 511 (measured <= 4.2e-14)
            self.assertLess(err, 2e-13, msg=f"beta W = {lam}")

    def test_flat_band_uses_one_low_degree_panel(self):
        for width in (0.0, 1e-3):
            prm = ff.filon_default_params(30.0, width)
            self.assertEqual((prm["breaks"], prm["n_nodes"]), ([], 7))  # degree floor 6
            w = ff.filon_weights(30.0, prm, np.arange(8))
            s = np.sum(w, axis=1)
            # analytic: int_0^beta exp(i Omega_m tau) dtau = beta delta_m0; 1e-14 is rounding (measured <= 1.5e-16)
            self.assertLess(abs(s[0] - 30.0), 1e-14 * 30.0)
            self.assertLess(float(np.max(np.abs(s[1:]))), 1e-14 * 30.0)

    def test_exponential_superpositions_meet_the_tolerance(self):
        """
        `chi(tau) = sum_s a_s e^{-s tau} + b_s e^{-s (beta - tau)}`, `0 <= s <= W`, the form of `chi0(q, tau)`;
        error `max_c |X - X_exact| / max_c |X_exact|` per frequency, over complex, positive and
        density-like (`a = b`) coefficient vectors.
        """
        rng = np.random.default_rng(7)
        s = np.concatenate([[0.0, _W], _W * np.logspace(-4.0, 0.0, 40)])
        coeffs = []
        for _ in range(4):
            coeffs.append((rng.normal(size=s.size) + 1j * rng.normal(size=s.size), rng.normal(size=s.size) + 1j * rng.normal(size=s.size)))
            pos = rng.random(s.size)
            coeffs.append((pos, rng.random(s.size)))
            coeffs.append((pos, pos))
        a = np.array([c[0] for c in coeffs]).T  # (s, c)
        b = np.array([c[1] for c in coeffs]).T
        m = np.arange(512)

        def rel_error(beta: float, prm: dict) -> float:
            tau = ff.filon_nodes(beta, prm)
            omega = 2.0 * np.pi * m / beta
            chi = np.exp(-np.outer(tau, s)) @ a + np.exp(-np.outer(beta - tau, s)) @ b  # (n, c)
            got = ff.filon_weights(beta, prm, m) @ chi
            exact = _exact_exponential_transform(beta, s, omega, False) @ a + _exact_exponential_transform(beta, s, omega, True) @ b
            return float(np.max(np.max(np.abs(got - exact), axis=1) / np.max(np.abs(exact), axis=1)))

        # analytic reference; the bound is the requested `tol` itself (measured max 0.55, 0.45 and 0.80 tol)
        for tol in (1e-8, 1e-10, 1e-12):
            for lam in (0.1, 3.0, 20.0, 80.0, 200.0, 500.0, 1000.0, 2000.0):
                beta = lam / _W
                self.assertLess(rel_error(beta, ff.filon_default_params(beta, _W, tol)), tol, msg=f"tol={tol}, beta W = {lam}")

        # negative control: the nodes of a coarser rule (tol 1e-6, error ~4e-7) must fail the 1e-10 bound
        beta = 1000.0 / _W
        verification.assert_falsifiable(
            lambda prm: rel_error(beta, prm) < 1e-10,
            ff.filon_default_params(beta, _W, 1e-10),
            ff.filon_default_params(beta, _W, 1e-6),
            what="Filon transform of exponential superpositions at tol 1e-10",
        )


if __name__ == "__main__":
    unittest.main()
