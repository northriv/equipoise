# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Regression tests of WP57 (docs/audits/AUDIT_HANDOFF_WP57.md): `metadata["local_fields"]` in every solver that accepts the model."""

import importlib.util
import pathlib
import sys
import unittest
import warnings

import numpy as np

from equipoise.classical_mc import ClassicalSpinLattice
from equipoise.lab import SpinModelSpec
from equipoise.lswt import run_lswt_experiment
from equipoise.sse_qmc import run_sse_thermodynamics
from equipoise.thermo_dynamics import exact_lehmann_dynamical_spin_correlations
from equipoise.tpq import run_tpq_thermodynamics
from equipoise.units import KB_MEV_PER_K
from equipoise.verification import assert_falsifiable, within

S_OPS = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([0.5, -0.5])]


def _site_op(n, i, a):
    return np.kron(np.kron(np.eye(2**i), S_OPS[a]), np.eye(2 ** (n - 1 - i)))


def _ring_hamiltonian(n, jz, fields):
    """Independent dense matrix: sum_i (Sx Sx + Sy Sy + jz Sz Sz)_{i,i+1} - sum_i h_i . S_i on a ring."""
    h = np.zeros((2**n, 2**n), complex)
    for i in range(n):
        for a, g in enumerate((1.0, 1.0, jz)):
            h += g * _site_op(n, i, a) @ _site_op(n, (i + 1) % n, a) - fields[i][a] * _site_op(n, i, a)
    return h


def _thermal_energy_per_site(h, n, t_k):
    w = np.linalg.eigvalsh(h)
    p = np.exp(-(w - w[0]) / (KB_MEV_PER_K * t_k))
    return float(p @ w / p.sum() / n)


class TestWP57LocalFields(unittest.TestCase):
    def setUp(self):
        self.jz = 0.8
        self.hz = np.zeros((6, 3))
        self.hz[:, 2] = [0.9, -0.7, 0.5, -0.8, 0.6, -0.4]
        self.kw = dict(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=1.0, Jz=self.jz)

    def _spec(self, fields, **extra):
        return SpinModelSpec(metadata={"local_fields": np.asarray(fields).tolist()}, **{**self.kw, **extra})

    def test_sse_energy_matches_dense_matrix(self):
        temps = [8.0, 20.0]
        exact = [_thermal_energy_per_site(_ring_hamiltonian(6, self.jz, self.hz), 6, t) for t in temps]
        without = [_thermal_energy_per_site(_ring_hamiltonian(6, self.jz, 0 * self.hz), 6, t) for t in temps]
        res = run_sse_thermodynamics(self._spec(self.hz), temps, n_therm=1000, n_sweeps=20000, seed=3)
        e = np.asarray(res.internal_energy_per_site_meV)
        err = np.asarray(res.internal_energy_err_meV)
        assert_falsifiable(
            lambda ref: within(float(np.max(np.abs(e - np.asarray(ref)) / err)), 5.0), exact, without, what="SSE energy with local fields"
        )

    def test_classical_energy_and_polarised_magnons(self):
        rng = np.random.default_rng(57)
        fields = rng.normal(size=(6, 3))
        s = rng.normal(size=(6, 3))
        s /= 2.0 * np.linalg.norm(s, axis=1)[:, None]
        g = np.array([1.0, 1.0, self.jz])
        own = sum(float(np.sum(g * s[i] * s[(i + 1) % 6])) for i in range(6)) - float(np.sum(fields * s))
        lat = ClassicalSpinLattice.from_spec(self._spec(fields))
        self.assertLess(abs(float(np.ravel(lat.evaluate_energies_meV(s))[0]) - own), 1.0e-10)
        # polarised open ferromagnet: the spin-wave gap is the lowest eigenvalue of the exact one-magnon matrix
        h = np.array([0.4, 1.1, 0.7, 1.4, 0.5, 0.9])
        m = np.diag(h.copy())
        for i in range(5):
            m[i, i] += 0.5
            m[i + 1, i + 1] += 0.5
            m[i, i + 1] -= 0.5
            m[i + 1, i] -= 0.5
        fz = np.zeros((6, 3))
        fz[:, 2] = h
        gap = run_lswt_experiment(self._spec(fz, boundary="open", J=-1.0, Jz=-1.0))["gap"]
        self.assertLess(abs(gap - float(np.linalg.eigvalsh(m)[0])), 1.0e-6)

    def test_dynamics_sums_over_all_source_sites(self):
        n, t_k = 8, 8.0
        fields = np.zeros((n, 3))
        fields[:, 2] = [1.2, 0.0, 0.0, -0.4, 0.0, 0.3, 0.0, 0.0]
        w, v = np.linalg.eigh(_ring_hamiltonian(n, self.jz, fields))
        p = np.exp(-(w - w[0]) / (KB_MEV_PER_K * t_k))
        d = np.diag((v * (p / p.sum())) @ v.conj().T).real
        sz = [np.diag(_site_op(n, i, 2)).real for i in range(n)]
        corr = np.array([[(d * a * b).sum() - (d * a).sum() * (d * b).sum() for b in sz] for a in sz])
        res = exact_lehmann_dynamical_spin_correlations(
            self._spec(fields, n_sites=n), [t_k], components=("z",), observable="spin", omegas_meV=np.linspace(-16.0, 16.0, 1601)
        )
        s0 = float(np.ravel(np.trapezoid(np.asarray(res.sqw_components), res.omegas_meV, axis=-1))[0]) / (2.0 * np.pi)
        # sum rule: (1/N) sum_ij of the connected correlation; control: site 0 alone. 5 % covers the tails outside the window
        assert_falsifiable(lambda ref: within(abs(s0 / ref - 1.0), 0.05), corr.sum() / n, corr[0].sum(), what="S(q=0) with local fields")

    def test_tpq_u1_sectors_use_or_refuse_the_fields(self):
        temps = [8.0, 25.0]
        rng = np.random.default_rng(5)
        for fields in (self.hz, 0.8 * rng.normal(size=(6, 3))):
            exact = np.array([_thermal_energy_per_site(_ring_hamiltonian(6, self.jz, fields), 6, t) for t in temps])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = run_tpq_thermodynamics(
                    self._spec(fields), temps, n_samples=40, use_u1_sectors=True, compute_susceptibility=False, seed=2
                )
            err = np.hypot(np.asarray(res.internal_energy_err_meV), 1.0e-3)
            z = np.abs(np.asarray(res.internal_energy_per_site_meV) - exact) / err
            self.assertTrue(within(float(np.max(z)), 5.0), msg=f"{res.method_used}: {z}")

    def test_families_without_local_fields_say_so(self):
        for family, kw in (("spin1_haldane_chain", dict(n_sites=4)), ("hubbard_1d", dict(n_sites=3, U=2.0))):
            n = int(SpinModelSpec(family=family, **kw).P)
            with self.assertWarnsRegex(UserWarning, "local_fields"):
                SpinModelSpec(family=family, metadata={"local_fields": np.ones((n, 3)).tolist()}, **kw)
        with self.assertWarnsRegex(UserWarning, "U=2.0"):
            SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, J=1.0, U=2.0)
        with self.assertWarnsRegex(UserWarning, "Gamma=0.3"):
            SpinModelSpec(family="toric_code_2d", l1=2, l2=2, Gamma=0.3)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self._spec(self.hz)

    def test_kitaev_torus_raman_auto_respects_local_fields(self):
        from equipoise.rixs_raman import compute_magnetic_raman

        lf = np.zeros((8, 3))
        lf[:, 2] = [0.8, -0.8, 0.5, -0.5, 0.7, -0.7, 0.4, -0.4]
        sp0 = SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, bc_x="periodic", bc_y="periodic", K=-1.0)
        sp_lf = SpinModelSpec(
            family="kitaev_honeycomb", l1=2, l2=2, bc_x="periodic", bc_y="periodic", K=-1.0, metadata={"local_fields": lf.tolist()}
        )
        r0 = compute_magnetic_raman(sp0, omegas_meV=np.linspace(0.0, 4.0, 81), method="auto")
        r_lf = compute_magnetic_raman(sp_lf, omegas_meV=np.linspace(0.0, 4.0, 81), method="auto")
        self.assertEqual(r0.method_used, "free_majorana")
        self.assertNotEqual(r_lf.method_used, "free_majorana")
        self.assertGreater(
            float(np.max(np.abs(np.asarray(r_lf.raman_intensity_per_meV) - np.asarray(r0.raman_intensity_per_meV)))),
            1.0e-3,
        )


class TestWP57Lint(unittest.TestCase):
    def test_verdicts_hidden_in_all_reassignment_and_tuples(self):
        path = pathlib.Path(__file__).resolve().parents[1] / "tools" / "check_verification_rules.py"
        spec = importlib.util.spec_from_file_location("_check_rules_wp57", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_check_rules_wp57"] = mod
        spec.loader.exec_module(mod)

        def found(body):
            return len(mod.check_cross_check_ast("src/equipoise/cross_check.py", ["def f():"] + body.splitlines())) > 0

        for body in (
            "    return C(passed=all(v < 1 for v in r))",
            "    ok = within(a, 1)\n    ok &= v < 2\n    return C(passed=ok)",
            "    ok = v < 2\n    ok = ok and within(a, 1)\n    return C(passed=ok)",
            "    ok, d = (v < 2), 3\n    return C(passed=ok)",
        ):
            self.assertTrue(found(body), msg=body)
        for body in ("    return C(passed=within(worst([v for v in r if v > 1]), 1.0))", "    return C(passed=all(c.passed for c in cs))"):
            self.assertFalse(found(body), msg=body)


if __name__ == "__main__":
    unittest.main()
