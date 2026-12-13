# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Magnon-BEC point states, static operator susceptibilities, property-tensor symmetry, superposition-model crystal
fields with Stark operators, complete Stevens operator sets and the public Nelder-Mead minimizer."""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise.resonance import _nelder_mead_minimize


def _rand_rotation(seed: int) -> np.ndarray:
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


class TestMagnonBECPointState(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = eq.Quasi2DMagnonBECModel()

    def test_matches_phase_diagram_scan(self) -> None:
        temps, fields = [0.2, 0.5], [4.5, 5.5, 6.2]
        scan = self.model.scan_phase_diagram(temps, fields)
        for it, t in enumerate(temps):
            for ih, h in enumerate(fields):
                st = self.model.point_state(t, h)
                self.assertAlmostEqual(st.magnetization_muB, scan.magnetization_muB_per_ion[it, ih], places=10)
                self.assertAlmostEqual(st.dM_dH_muB_per_T, scan.susceptibility_dMdH_muB_per_T[it, ih], places=6)
                self.assertAlmostEqual(st.condensate_density_n0, scan.condensate_density_n0[it, ih], places=12)
                self.assertAlmostEqual(st.spin_polarization * self.model.g_field, st.magnetization_muB, places=12)

    def test_odd_in_field_and_zero_at_zero(self) -> None:
        a, b = self.model.point_state(0.3, 5.6), self.model.point_state(0.3, -5.6)
        self.assertAlmostEqual(a.magnetization_muB, -b.magnetization_muB, places=12)
        self.assertAlmostEqual(a.dM_dH_muB_per_T, b.dM_dH_muB_per_T, places=12)
        self.assertEqual(self.model.point_state(2.0, 0.0).magnetization_muB, 0.0)

    def test_condensed_flag_follows_dome(self) -> None:
        h = 5.5
        tc = self.model.critical_temperature_K(h)
        self.assertTrue(self.model.point_state(0.8 * tc, h).condensed)
        self.assertFalse(self.model.point_state(1.2 * tc, h).condensed)
        self.assertGreater(self.model.point_state(1.2 * tc, h).effective_gap_meV, 0.0)
        self.assertTrue(self.model.point_state(0.3, h).within_dilute_window)
        self.assertFalse(self.model.point_state(0.3, 2.0).within_dilute_window)
        d = self.model.point_state(0.3, h).to_summary_dict()
        self.assertIn("spin_susceptibility_per_meV", d)


class TestStaticOperatorSusceptibility(unittest.TestCase):
    def _finite_difference(self, h, ops, t, eps=1.0e-6):
        beta = 1.0 / (eq.KB_MEV_PER_K * t)

        def means(field):
            hh = h - sum(f * a for f, a in zip(field, ops))
            w, v = np.linalg.eigh(hh)
            p = np.exp(-beta * (w - w.min()))
            p /= p.sum()
            return np.array([float(np.real(np.sum(p * np.diag(v.conj().T @ a @ v)))) for a in ops])

        n = len(ops)
        out = np.zeros((n, n))
        for b in range(n):
            e = np.zeros(n)
            e[b] = eps
            out[:, b] = (means(e) - means(-e)) / (2.0 * eps)
        return out

    def test_kramers_cef_in_field_against_finite_differences(self) -> None:
        ops = eq.stevens_operators(3.5)
        sm = eq.spin_matrices(3.5)
        h_cef = -0.28 * ops["O20"] - 0.0113 * ops["O40"] + 0.93 * ops["O43"] + 0.045 * ops["O22"]
        quad = [0.5 * (sm["Sx"] @ sm["Sy"] + sm["Sy"] @ sm["Sx"]), ops["O20"] / 10.0, sm["Sz"]]
        for field in ([0.0, 0.0, 0.0], [0.4, -0.2, 0.3]):
            h = h_cef - (field[0] * sm["Sx"] + field[1] * sm["Sy"] + field[2] * sm["Sz"])
            for t in (0.5, 5.0, 80.0):
                chi = eq.static_operator_susceptibility(h, quad, [t])[0]
                np.testing.assert_allclose(chi, self._finite_difference(h, quad, t), rtol=2.0e-5, atol=1.0e-6 * float(np.abs(chi).max()))
                np.testing.assert_allclose(chi, chi.T, atol=1.0e-12)

    def test_free_spin_curie_law_and_low_temperature(self) -> None:
        sm = eq.spin_matrices(0.5)
        chi = eq.static_operator_susceptibility(np.zeros((2, 2)), [sm["Sz"], sm["Sx"]], [1.0, 10.0])
        for it, t in enumerate((1.0, 10.0)):
            np.testing.assert_allclose(chi[it], np.eye(2) * 0.25 / (eq.KB_MEV_PER_K * t), rtol=1.0e-12)
        deep = eq.static_operator_susceptibility(np.diag([0.0, 5.0]), [sm["Sx"]], [1.0e-4])
        self.assertTrue(np.all(np.isfinite(deep)))
        self.assertAlmostEqual(float(deep[0, 0, 0]), 2.0 * 0.25 / 5.0, places=10)  # Van Vleck 2|<0|A|1>|^2 / Delta

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            eq.static_operator_susceptibility(np.array([[0.0, 1.0], [0.0, 0.0]]), [np.eye(2)], [1.0])
        with self.assertRaises(ValueError):
            eq.static_operator_susceptibility(np.eye(2), [np.eye(3)], [1.0])
        with self.assertRaises(ValueError):
            eq.static_operator_susceptibility(np.eye(2), [np.eye(2)], [0.0])


class TestPropertyTensors(unittest.TestCase):
    def test_textbook_counts(self) -> None:
        sym2 = ((0, 1),)
        self.assertEqual(len(eq.invariant_tensor_basis("Oh", ("polar", "polar"), symmetric_index_pairs=sym2)), 1)
        self.assertEqual(len(eq.invariant_tensor_basis("C2h", ("polar", "polar"), symmetric_index_pairs=sym2)), 4)
        self.assertEqual(len(eq.invariant_tensor_basis("D6h", ("polar",) * 4, symmetric_index_pairs=((0, 1), (2, 3)))), 6)
        self.assertEqual(len(eq.invariant_tensor_basis("Oh", ("polar",) * 4, symmetric_index_pairs=((0, 1), (2, 3)))), 3)
        # Piezoelectric d_{i,jk}: 4 in C3v, none with inversion
        self.assertEqual(len(eq.invariant_tensor_basis("C3v", ("polar", "polar", "polar"), symmetric_index_pairs=((1, 2),))), 4)
        self.assertEqual(len(eq.invariant_tensor_basis("D3d", ("polar", "polar", "polar"))), 0)
        # Linear magnetoelectric P_i = alpha_ij H_j in Cr2O3-like D3d with time reversal on the improper elements
        ops = eq.point_group_operations("D3d")
        chars = [-1.0 if np.linalg.det(r) < 0 else 1.0 for r in ops]
        alpha = eq.invariant_tensor_basis(ops, ("polar", "axial"), characters=chars)
        self.assertEqual(len(alpha), 2)
        np.testing.assert_allclose(sum(alpha), np.diag(np.diag(sum(alpha))), atol=1.0e-12)

    def test_two_sublattice_trilinear_coupling(self) -> None:
        # P_i = lambda_ijk M_j N_k with inversion and the mirror swapping the sublattices (site group C_2): 13 terms
        ops = eq.point_group_operations("C2h")
        chars = [-1.0 if np.linalg.det(r) < 0 else 1.0 for r in ops]
        basis = eq.invariant_tensor_basis(ops, ("polar", "axial", "axial"), characters=chars)
        self.assertEqual(len(basis), 13)
        x = np.random.default_rng(3).normal(size=(3, 3, 3))
        y = eq.project_property_tensor(x, ops, ("polar", "axial", "axial"), characters=chars)
        np.testing.assert_allclose(eq.project_property_tensor(y, ops, ("polar", "axial", "axial"), characters=chars), y, atol=1.0e-13)
        for r, c in zip(ops, chars):
            d = c * eq.tensor_representation(r, ("polar", "axial", "axial"))
            np.testing.assert_allclose(d @ y.reshape(-1), y.reshape(-1), atol=1.0e-13)
        self.assertEqual(len(eq.invariant_tensor_basis(ops, ("polar", "axial", "axial"))), 0)

    def test_frame_covariance_and_refusals(self) -> None:
        r = _rand_rotation(7)
        ops = [r @ g @ r.T for g in eq.point_group_operations("D3d")]
        self.assertEqual(len(eq.invariant_tensor_basis(ops, ("polar", "polar"), symmetric_index_pairs=((0, 1),))), 2)
        with self.assertRaises(ValueError):
            eq.property_tensor_projector("C2h", ("polar",), characters=[1.0, -1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            eq.property_tensor_projector("C2h", ("polar", "axial"), symmetric_index_pairs=((0, 1),))
        with self.assertRaises(ValueError):
            eq.tensor_representation(np.eye(3), ("spinor",))

    def test_overlapping_symmetric_index_pairs_form_full_permutation_closure(self) -> None:
        basis_c1 = eq.invariant_tensor_basis("C1", ("polar", "polar", "polar"), symmetric_index_pairs=((0, 1), (1, 2)))
        self.assertEqual(len(basis_c1), 10)
        for b in basis_c1:
            np.testing.assert_allclose(b, np.transpose(b, (1, 0, 2)), atol=1.0e-13)
            np.testing.assert_allclose(b, np.transpose(b, (2, 1, 0)), atol=1.0e-13)
        basis_c3v = eq.invariant_tensor_basis("C3v", ("polar", "polar", "polar"), symmetric_index_pairs=((0, 1), (1, 2)))
        self.assertEqual(len(basis_c3v), 3)


class TestStevensOperatorCompleteness(unittest.TestCase):
    def test_rotated_axial_operators_are_spanned(self) -> None:
        for J in (1.0, 3.5, 4.0, 7.5):
            ops = eq.stevens_operators(J)
            for k in (2, 4, 6):
                if k > 2.0 * J:
                    continue  # rank above 2J vanishes on the multiplet
                keys = [key for key in ops if key.startswith(f"O{k}") and "cubic" not in key]
                self.assertEqual(len(keys), 2 * k + 1)
                for key in keys:
                    np.testing.assert_allclose(ops[key], ops[key].conj().T, atol=1.0e-12)
                n = _rand_rotation(k)[2]
                target = eq.axial_stevens_operator(J, k, n)
                mat = np.array([ops[key].reshape(-1) for key in keys]).T
                coef, *_ = np.linalg.lstsq(mat, target.reshape(-1), rcond=None)
                self.assertLess(float(np.abs(mat @ coef - target.reshape(-1)).max()), 1.0e-9 * float(np.abs(target).max()))

    def test_stevens_coefficients_round_trip(self) -> None:
        ops = eq.stevens_operators(3.5)
        b = {"B20": -0.3, "B21": 0.04, "B41": 0.002, "B43": 0.9, "B6-5": 1.0e-4, "B66": -2.0e-4}
        h = sum(v * ops["O" + k[1:]] for k, v in b.items()) + 3.0 * np.eye(8)
        got = eq.stevens_coefficients(h, 3.5)
        for k, v in got.items():
            self.assertAlmostEqual(v, b.get(k, 0.0), places=10)


class TestSuperpositionCEF(unittest.TestCase):
    J = 3.5

    def _octahedron(self, a: float = 2.6, tilt: float = 0.15) -> list:
        base = [np.array(v, dtype=float) * a for v in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])]
        distort = np.diag([1.0, 1.0 + tilt, 1.0 - 0.5 * tilt])
        return [distort @ v for v in base]

    def test_axial_operator_and_rotation(self) -> None:
        ops = eq.stevens_operators(self.J)
        for k in (2, 4, 6):
            np.testing.assert_allclose(eq.axial_stevens_operator(self.J, k, [0, 0, 2.0]), ops[f"O{k}0"], atol=1.0e-9)
        ligs = self._octahedron()
        a = {2: 1.1, 4: 0.01, 6: 1.0e-4}
        h = eq.superposition_cef_hamiltonian(self.J, ligs, a, r0_A=2.6)
        ang = 37.0
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        u = eq.rotation_unitary(self.J, [0, 0, 1], ang)
        h_rot = eq.superposition_cef_hamiltonian(self.J, [rz @ v for v in ligs], a, r0_A=2.6)
        np.testing.assert_allclose(h_rot, u @ h @ u.conj().T, atol=1.0e-9)

    def test_fit_recovers_parameters_and_orientation(self) -> None:
        ligs = self._octahedron()
        a = {2: 1.3, 4: 0.0066, 6: 9.0e-5}
        t = {2: 6.0, 4: 11.0, 6: 9.0}
        h = eq.superposition_cef_hamiltonian(self.J, ligs, a, r0_A=2.55, exponents=t)
        u = eq.rotation_unitary(self.J, [0, 0, 1], -90.0)
        fit = eq.fit_superposition_cef(u @ h @ u.conj().T, ligs, self.J, exponents=t, r0_A=2.55,
                                       rotation_angles_deg=(0.0, 45.0, 90.0))
        self.assertEqual(fit.rotation_deg, 90.0)
        self.assertLess(fit.relative_residual, 1.0e-10)
        for k in (2, 4, 6):
            self.assertAlmostEqual(fit.intrinsic_meV[k] / a[k], 1.0, places=8)
        np.testing.assert_allclose(fit.levels_fit_meV, fit.levels_target_meV, atol=1.0e-9)
        self.assertGreater(fit.residual_by_rotation[45.0], 1.0e-3)

    def test_ligand_shell_and_stark_operators(self) -> None:
        # Rock-salt cell: the cation at the origin has six anions at a/2
        a0 = 5.2
        lat = a0 * np.eye(3)
        pos = np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0.5, 0.5]]) * a0
        labels = ["M", "X", "X", "X", "M"]
        shell = eq.ligand_shell(pos, lat, 0, rcut_A=2.7, labels=labels, ligand_label="X")
        self.assertEqual(len(shell), 6)
        for _, r in shell:
            self.assertAlmostEqual(float(np.linalg.norm(r)), 2.6, places=12)
        # A centrosymmetric site has no linear Stark effect; move the cation off center along x
        pos[0] = [0.12, 0.0, 0.0]
        shell = eq.ligand_shell(pos, lat, 0, rcut_A=3.0, labels=labels, ligand_label="X")
        self.assertEqual(len(shell), 6)
        pos_unwrapped = pos.copy()
        pos_unwrapped[0] += np.array([3.0, -2.0, 4.0]) * a0
        shell_unwrapped = eq.ligand_shell(pos_unwrapped, lat, 0, rcut_A=3.0, labels=labels, ligand_label="X")
        self.assertEqual(len(shell_unwrapped), 6)
        ra_sorted = sorted((r for _, r in shell), key=lambda v: tuple(np.round(v, 9)))
        rb_sorted = sorted((r for _, r in shell_unwrapped), key=lambda v: tuple(np.round(v, 9)))
        for ra, rb in zip(ra_sorted, rb_sorted):
            np.testing.assert_allclose(ra, rb, atol=1.0e-12)
        ligs = [r for _, r in shell]
        tilt = [np.diag([1.0, 1.05, 0.97]) @ r for r in ligs]
        fit = eq.fit_superposition_cef(eq.superposition_cef_hamiltonian(self.J, tilt, {2: 1.0, 4: 0.01, 6: 1.0e-4}, r0_A=2.6),
                                       tilt, self.J, r0_A=2.6)
        shell_t = [(i, r) for (i, _), r in zip(shell, tilt)]
        # Rigid translation of everything: no Stark operator. Anions moving along x against the cation: an x-odd term.
        rigid = np.zeros((5, 3, 3))
        rigid[:, :, :] = np.eye(3)[None, :, :] * 1.0e-3
        np.testing.assert_allclose(eq.stark_operators_from_displacements(fit, shell_t, rigid, 0), 0.0, atol=1.0e-12)
        polar = np.zeros((5, 3, 3))
        polar[[1, 2, 3], 0, 0] = -1.0e-3
        polar[[0, 4], 0, 0] = 1.0e-3
        d1 = eq.stark_operators_from_displacements(fit, shell_t, polar, 0, step=1.0)
        d2 = eq.stark_operators_from_displacements(fit, shell_t, polar, 0, step=0.25)
        d_def = eq.stark_operators_from_displacements(fit, shell_t, polar, 0)
        d_auto = eq.stark_operators_from_displacements(fit, shell_t, polar, 0, step=None)
        d_si = eq.stark_operators_from_displacements(fit, shell_t, polar * 1.0e6, 0, step=None)
        np.testing.assert_allclose(d_def, d1, atol=0.0)
        np.testing.assert_allclose(d1, d2, atol=1.0e-5 * float(np.abs(d1).max()))  # central difference, O(step^2)
        np.testing.assert_allclose(d_auto, d2, atol=1.0e-5 * float(np.abs(d2).max()))
        np.testing.assert_allclose(d_si, d2 * 1.0e6, rtol=1.0e-4, atol=1.0e-6 * float(np.abs(d2).max()) * 1.0e6)
        self.assertGreater(float(np.abs(d1[0]).max()), 0.0)
        np.testing.assert_allclose(d1[1:], 0.0, atol=1.0e-14)
        np.testing.assert_allclose(np.trace(d1[0]), 0.0, atol=1.0e-12)


class TestNelderMead(unittest.TestCase):
    def test_rosenbrock_and_bounds(self) -> None:
        rb = lambda x: (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2
        res = eq.nelder_mead_minimize(rb, [-1.2, 1.0], 0.5, max_iter=2000, tol=1.0e-10)
        self.assertTrue(res.converged)
        np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1.0e-6)
        boxed = eq.nelder_mead_minimize(rb, [-1.2, 1.0], 0.5, bounds=([-2.0, -2.0], [0.5, 2.0]), max_iter=2000, tol=1.0e-10)
        np.testing.assert_allclose(boxed.x, [0.5, 0.25], atol=1.0e-6)
        seen = []
        eq.nelder_mead_minimize(rb, [0.0, 0.0], max_iter=5, callback=lambda i, x, f: seen.append(i))
        self.assertEqual(seen, [0, 1, 2, 3, 4])

    def test_resonance_helper_delegates(self) -> None:
        f = lambda x: float(np.sum((x - np.array([0.3, -0.7, 2.0])) ** 2) + 0.3 * x[0] * x[1])
        lo, hi, step = np.full(3, -1.0), np.full(3, 1.0), np.full(3, 0.4)
        x, val = _nelder_mead_minimize(f, np.zeros(3), step, bounds_lo=lo, bounds_hi=hi, max_iter=400, tol=1.0e-10)
        ref = eq.nelder_mead_minimize(f, np.zeros(3), step, bounds=(lo, hi), max_iter=400, tol=1.0e-10)
        np.testing.assert_array_equal(x, ref.x)
        self.assertEqual(val, ref.fun)
        self.assertTrue(np.all(x >= lo) and np.all(x <= hi))


if __name__ == "__main__":
    unittest.main()
