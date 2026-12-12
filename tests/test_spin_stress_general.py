# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
General (any host, any site symmetry) spin-strain / spin-stress coupling (`equipoise.elasticity`,
`equipoise.spin_stress`):
  - point groups and the number of symmetry-allowed couplings (C3v 6, D3h 4, C3 10, Cs 16, Td 2, ...),
    with every basis map invariant and orthonormal,
  - anisotropic host stiffness: symmetry under the host group (C14 frame check), bulk moduli,
    the soft c axis of hBN,
  - NV in diamond reproduced as the C3v case, in stress and in strain form; orientation cosets
    (NV 4, V_B^- 1, Cr^3+ 2, axial C3v in 4H-SiC 2) and frame validation,
  - fits from tensors at several loads (and refusal of an insufficient load set), refusal of
    non-invariant models,
  - no double counting with a supplied ZFS, and the hBN / ruby preset hooks.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise import spin_stress as ss


def _sym(rng, scale=1.0):
    a = rng.normal(size=(3, 3)) * scale
    return a + a.T


class TestSymmetryAdaptedCouplings(unittest.TestCase):
    def test_group_orders(self):
        orders = {"C1": 1, "Cs": 2, "C2v": 4, "C3": 3, "C3v": 6, "D3": 6, "D3d": 12, "D3h": 12, "C6v": 12,
                  "D6h": 24, "Td": 24, "Oh": 48, "D2d": 8, "C4v": 8, "S6": 6, "T": 12}
        for name, n in orders.items():
            self.assertEqual(len(eq.point_group_operations(name)), n, name)

    def test_number_of_couplings_and_invariant_basis(self):
        expect = {"C3v": (6, 8), "D3h": (4, 6), "C3": (10, 12), "Cs": (16, 20), "Td": (2, 3), "Oh": (2, 3),
                  "C1": (30, 36), "C2v": (9, 12)}
        for g, (n_tl, n_sym) in expect.items():
            c = eq.SpinStrainCoupling(g)
            self.assertEqual(c.n_parameters, n_tl, g)
            self.assertEqual(eq.SpinStrainCoupling(g, output="symmetric").n_parameters, n_sym, g)
            gram = np.array([[np.sum(a * b) for b in c._basis] for a in c._basis])
            np.testing.assert_allclose(gram, np.eye(n_tl), atol=1e-10)
            for b in c._basis:
                self.assertTrue(c.is_invariant(b))
            self.assertEqual(len(c.basis_description()), n_tl)

    def test_fit_recovers_couplings_and_refuses_insufficient_loads(self):
        rng = np.random.default_rng(4)
        for g, out in (("D3h", "traceless"), ("C3", "traceless"), ("C3v", "symmetric")):
            true = eq.SpinStrainCoupling(g, output=out, coefficients=rng.normal(size=eq.SpinStrainCoupling(
                g, output=out).n_parameters) * 1.0e3)
            loads = [_sym(rng, 1.0e-3) for _ in range(6)]
            base = np.diag([-1.0, -1.0, 2.0]) * 1156.7 + (np.eye(3) * 2.0 if out == "symmetric" else 0.0)
            fit = eq.SpinStrainCoupling.fit(g, loads, [base + true.delta_tensor(x) for x in loads], output=out)
            np.testing.assert_allclose(fit["coupling"].coefficients, true.coefficients, atol=1e-6)
            np.testing.assert_allclose(fit["zero_load_tensor"], base, atol=1e-6)
        with self.assertRaises(eq.SolverRefusalError):  # two hydrostatic-like loads cannot fix 4 couplings
            eq.SpinStrainCoupling.fit("D3h", [np.eye(3) * 1e-3, np.eye(3) * 2e-3], [np.eye(3), np.eye(3)])

    def test_non_invariant_model_is_refused(self):
        with self.assertRaises(ValueError):
            eq.SpinStrainCoupling.from_linear_map("C3v", lambda x: np.diag([x[0, 0], 0.0, -x[0, 0]]))
        with self.assertRaises(eq.SolverRefusalError):
            eq.SpinStrainCoupling("C3v").delta_tensor(np.eye(3))  # no coefficients


class TestHostElasticity(unittest.TestCase):
    def test_host_symmetry_and_moduli(self):
        bulk = {"diamond": 442.3, "4H-SiC": 220.5, "Al2O3": 254.3, "hBN": 25.6}
        for name, b in bulk.items():
            h = eq.HOST_CRYSTALS[name]
            self.assertLess(h.stiffness.symmetry_residual(h.operations), 1e-9)
            self.assertAlmostEqual(h.stiffness.bulk_modulus_GPa, b, delta=0.1)
        # C14 of corundum needs x along a twofold axis: a frame rotated by 90 deg is rejected.
        r = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        with self.assertRaises(ValueError):
            eq.HostCrystal("bad", eq.HOST_CRYSTALS["Al2O3"].stiffness, "D3d",
                           operations=[r @ g @ r.T for g in eq.point_group_operations("D3d")])
        # hBN: hydrostatic pressure is almost a pure c-axis compression.
        eps = eq.HOST_CRYSTALS["hBN"].stiffness.strain_from_stress(-np.eye(3))
        self.assertGreater(eps[2, 2] / eps[0, 0], 30.0)
        rng = np.random.default_rng(5)
        e = _sym(rng, 1e-3)
        st = eq.HOST_CRYSTALS["Al2O3"].stiffness
        np.testing.assert_allclose(st.strain_from_stress(st.stress_from_strain(e)), e, atol=1e-14)


class TestDefectsInHosts(unittest.TestCase):
    def test_nv_is_reproduced_as_c3v_case_in_stress_and_strain_form(self):
        nv = eq.nv_defect_in_diamond()
        self.assertEqual(nv.coupling.n_parameters, 6)
        axes = sorted(tuple(np.round(np.abs(f[2] @ eq.NV_ORIENTATIONS_CRYSTAL.T), 6)) for f in nv.orientations)
        self.assertEqual(len(nv.orientations), 4)
        self.assertEqual(len({tuple(np.argmax(np.abs(f[2] @ eq.NV_ORIENTATIONS_CRYSTAL.T), keepdims=True))
                              for f in nv.orientations}), 4)
        # strain form: same physics through the diamond stiffness
        stiff = nv.host.stiffness
        e0 = nv.defect_frame

        def via_strain(eps_d):
            sig_host = stiff.stress_from_strain(e0.T @ eps_d @ e0)
            return nv.coupling.delta_tensor(e0 @ sig_host @ e0.T)

        nv_strain = eq.DefectInHost("NV-strain", nv.host, e0,
                                    eq.SpinStrainCoupling.from_linear_map("C3v", via_strain, variable="strain"))
        rng = np.random.default_rng(6)
        d0 = eq.nv_stressed_zfs_tensor_MHz(None)
        for _ in range(4):
            s = _sym(rng)
            for i, f in enumerate(nv.orientations):
                k = int(np.argmax(np.abs(eq.NV_ORIENTATIONS_CRYSTAL @ f[2])))
                ref = np.linalg.eigvalsh(eq.nv_stressed_zfs_tensor_MHz(s, k))
                np.testing.assert_allclose(np.linalg.eigvalsh(d0 + nv.delta_tensor(s, i)), ref, atol=1e-9)
                np.testing.assert_allclose(np.linalg.eigvalsh(d0 + nv_strain.delta_tensor(s, i)), ref, atol=1e-9)

    def test_orientation_cosets_and_frame_validation(self):
        self.assertEqual(len(eq.hbn_vb_defect().orientations), 1)
        self.assertEqual(len(eq.ruby_cr3_defect().orientations), 2)
        axial = eq.DefectInHost("axial", eq.HOST_CRYSTALS["4H-SiC"], np.eye(3), eq.SpinStrainCoupling("C3v"))
        self.assertEqual(len(axial.orientations), 2)
        in_plane_axis = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # defect z along host -x
        with self.assertRaises(ValueError):
            eq.DefectInHost("bad", eq.HOST_CRYSTALS["hBN"], in_plane_axis, eq.SpinStrainCoupling("C3v"))

    def test_ruby_orientations_differ_only_under_in_plane_stress(self):
        # The two C2'-related Cr sites respond alike to hydrostatic and c-axis stress; under in-plane stress
        # the C3 (not C3v) couplings rotate their in-plane ZFS response in opposite senses.
        rng = np.random.default_rng(7)
        cr = eq.ruby_cr3_defect(coefficients=rng.normal(size=10) * 1.0e3)

        def host_tensor(s, k):
            f = cr.orientations[k]
            return f.T @ cr.delta_tensor(s, k) @ f

        for s in (-2.0 * np.eye(3), eq.uniaxial_stress_GPa(2.0, (0, 0, 1))):
            np.testing.assert_allclose(host_tensor(s, 0), host_tensor(s, 1), atol=1e-9)
        s = eq.uniaxial_stress_GPa(2.0, (math.cos(0.3), math.sin(0.3), 0.0))
        self.assertGreater(float(np.max(np.abs(host_tensor(s, 0) - host_tensor(s, 1)))), 0.1)
        # a C3v-like coupling (C2'-even parts only) would make them identical
        c3v_like = eq.DefectInHost("c3v-like", cr.host, np.eye(3), eq.SpinStrainCoupling.from_linear_map(
            "C3", lambda x: np.mean([g.T @ cr.coupling.delta_tensor(g @ x @ g.T) @ g
                                     for g in eq.point_group_operations("D3")], axis=0)))
        f0, f1 = c3v_like.orientations
        np.testing.assert_allclose(f0.T @ c3v_like.delta_tensor(s, 0) @ f0, f1.T @ c3v_like.delta_tensor(s, 1) @ f1,
                                   atol=1e-9)

    def test_no_double_counting_with_supplied_zfs(self):
        vb = eq.hbn_vb_defect(coefficients=[1.0e3, -2.0e3, 5.0e2, 3.0e2])
        dft = eq.ZeroFieldSplittingData.from_D_E(3.6, 0.0, unit="GHz", spin=1.0, source="ab_initio")
        p = -2.0 * np.eye(3)
        with self.assertRaises(eq.SolverRefusalError):
            vb.stressed_zfs(p, base_zfs=dft, base_reference_stress_GPa=None)
        same = vb.stressed_zfs(p, base_zfs=dft, base_reference_stress_GPa=p)
        np.testing.assert_allclose(same.D_tensor_MHz, dft.D_tensor_MHz, atol=1e-9)
        half = vb.stressed_zfs(p, base_zfs=dft, base_reference_stress_GPa=0.5 * p)
        full = vb.stressed_zfs(p, base_zfs=dft, base_reference_stress_GPa=np.zeros((3, 3)))
        np.testing.assert_allclose(half.D_tensor_MHz - dft.D_tensor_MHz,
                                   0.5 * (full.D_tensor_MHz - dft.D_tensor_MHz), atol=1e-9)
        with self.assertRaises(eq.SolverRefusalError):
            eq.ODMRProbe.hbn_vb_minus(stress_GPa=p, spin_stress=vb, zfs=dft)
        pr = eq.ODMRProbe.hbn_vb_minus(stress_GPa=p, spin_stress=vb, zfs=dft, zfs_reference_stress_GPa=p)
        np.testing.assert_allclose(pr.zfs_data.D_tensor_MHz, dft.D_tensor_MHz, atol=1e-9)

    def test_preset_hooks(self):
        with self.assertRaises(eq.SolverRefusalError):  # no verified V_B^- couplings: stress alone is refused
            eq.ODMRProbe.hbn_vb_minus(stress_GPa=-np.eye(3))
        vb = eq.hbn_vb_defect(coefficients=[1.0e3, -2.0e3, 5.0e2, 3.0e2])
        p = -np.eye(3)
        expect = eq.ZeroFieldSplittingData.from_D_E(3.47, 0.05, unit="GHz", spin=1.0, source="x").D_tensor_MHz
        expect = expect + vb.delta_tensor(p)
        np.testing.assert_allclose(eq.ODMRProbe.hbn_vb_minus(stress_GPa=p, spin_stress=vb).zfs_data.D_tensor_MHz,
                                   expect, atol=1e-9)
        cyc = eq.OpticalCycleModel.hbn_vb_minus_preset(n_host_14N=1, stress_GPa=p, spin_stress=vb)
        ground = [m for m in cyc.manifolds if m.role == "ground"][0]
        np.testing.assert_allclose(ground.zfs.D_tensor_MHz, expect, atol=1e-9)
        cr = eq.ruby_cr3_defect(coefficients=np.linspace(-50.0, 50.0, 10))
        rc = eq.OpticalCycleModel.ruby_cr3_preset(stress_GPa=eq.uniaxial_stress_GPa(1.0, (1, 0, 0)), spin_stress=cr)
        g4a2 = [m for m in rc.manifolds if m.role == "ground"][0]
        base = [m for m in eq.OpticalCycleModel.ruby_cr3_preset().manifolds if m.role == "ground"][0].zfs.D_tensor_MHz
        np.testing.assert_allclose(g4a2.zfs.D_tensor_MHz,
                                   base + cr.delta_tensor(eq.uniaxial_stress_GPa(1.0, (1, 0, 0))), atol=1e-9)
        self.assertEqual(g4a2.zfs.spin, 1.5)


if __name__ == "__main__":
    unittest.main()
