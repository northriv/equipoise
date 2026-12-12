# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""QE ph.x Gamma DFPT dielectric analysis: readers, ASR, factor-group labels, eps_0, field-induced displacements."""

from __future__ import annotations

import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

import equipoise as eq
from equipoise import dfpt

BOHR_A = dfpt.BOHR_A
AMU_RY = dfpt.AMU_RY


def write_fildyn(path: Path, *, alat, at, species, amass_ry, ityp, tau, phi, eps, zstar) -> None:
    """Text fildyn in the ph.x layout (ibrav = 0), Gamma only."""
    nat = tau.shape[0]
    out = ["Dynamical matrix file", ""]
    out.append("%3d%5d%3d" % (len(species), nat, 0) + "".join("%11.7f" % x for x in [alat, 0, 0, 0, 0, 0]))
    out.append("Basis vectors")
    for row in at:
        out.append("  " + "".join("%15.9f" % x for x in row))
    for i, (s, m) in enumerate(zip(species, amass_ry)):
        out.append("           %d  '%-3s'    %.10f" % (i + 1, s, m))
    for na in range(nat):
        out.append("%5d%5d" % (na + 1, ityp[na] + 1) + "".join("%18.10f" % x for x in tau[na]))
    out += ["", "     Dynamical  Matrix in cartesian axes", "", "     q = (    0.000000000   0.000000000   0.000000000 ) ", ""]
    for na in range(nat):
        for nb in range(nat):
            out.append("%5d%5d" % (na + 1, nb + 1))
            for i in range(3):
                out.append("".join("%12.8f%12.8f  " % (phi[3 * na + i, 3 * nb + j], 0.0) for j in range(3)))
    out += ["", "     Dielectric Tensor:", ""]
    for row in eps:
        out.append("".join("%24.12f" % x for x in row))
    out += ["", "     Effective Charges E-U: Z_{alpha}{s,beta}", ""]
    for na in range(nat):
        out.append("     atom # %4d" % (na + 1))
        for row in zstar[na]:
            out.append("".join("%24.12f" % x for x in row))
    out += ["", "     Diagonalizing the dynamical matrix", ""]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def make_dyn(lattice_A, positions_A, labels, masses_amu, phi, eps, zstar) -> dfpt.QEGammaDynamicalMatrix:
    species = list(dict.fromkeys(labels))
    alat = float(np.linalg.norm(lattice_A[0])) / BOHR_A
    return dfpt.QEGammaDynamicalMatrix(
        alat_bohr=alat,
        lattice_alat=np.asarray(lattice_A) / (alat * BOHR_A),
        species=species,
        species_masses_ry=np.array([masses_amu[s] for s in species]) * AMU_RY,
        type_index=np.array([species.index(s) for s in labels]),
        positions_alat=np.asarray(positions_A) / (alat * BOHR_A),
        force_constants=phi,
        force_constants_max_imag=0.0,
        q_2pi_over_alat=np.zeros(3),
        eps_inf=np.asarray(eps, dtype=float),
        zstar=zstar,
    )


def group_reps(lattice_A, positions_A, labels):
    """Displacement representation and Cartesian rotation of every space-group operation (from equipoise)."""
    inv = np.linalg.inv(lattice_A)
    sites = [eq.CrystalSite(k, f"{s}{k}", s, tuple(r @ inv), tuple(r)) for k, (s, r) in enumerate(zip(labels, positions_A))]
    ops = eq.discover_space_group_operations(eq.CrystalStructure(np.asarray(lattice_A), sites), symprec_A=1e-4)
    nat = len(labels)
    out = []
    for op in ops:
        g = np.zeros((3 * nat, 3 * nat))
        for k, pk in enumerate(op["site_permutation"]):
            g[3 * pk : 3 * pk + 3, 3 * k : 3 * k + 3] = op["R_cart"]
        out.append((g, np.asarray(op["R_cart"]), op["site_permutation"]))
    return out


def symmetric_model(lattice_A, positions_A, labels, *, seed, charges=None, zscale=0.3):
    """Random positive force constants and Z* symmetrized over the space group, then the ASR imposed."""
    rng = np.random.default_rng(seed)
    nat = len(labels)
    reps = group_reps(lattice_A, positions_A, labels)
    a = rng.normal(size=(3 * nat, 3 * nat))
    phi = sum(g @ (a @ a.T * 0.01 + 0.05 * np.eye(3 * nat)) @ g.T for g, _, _ in reps) / len(reps)
    phi, _ = dfpt.impose_gamma_acoustic_sum_rule(phi)
    q = charges if charges is not None else {s: 1.0 for s in labels}
    z0 = np.array([q[s] * np.eye(3) + zscale * rng.normal(size=(3, 3)) for s in labels])
    z = np.zeros_like(z0)
    for _, r, perm in reps:
        for k, pk in enumerate(perm):
            z[pk] += r @ z0[k] @ r.T
    z /= len(reps)
    return phi, z - z.mean(axis=0, keepdims=True), len(reps)


def alcl3_type_cell():
    """Idealized AlCl3-type MX3 (C2/m): M on 4g, X on 4i and 8j, 8-atom primitive cell with x || a, y || b."""
    a, b, c, beta = 6.7, 11.6, 6.3, math.radians(110.0)
    A, B, C = np.array([a, 0, 0]), np.array([0, b, 0]), np.array([c * math.cos(beta), 0, c * math.sin(beta)])
    prim = np.array([A / 2 - B / 2, A / 2 + B / 2, C])
    conv = []
    for (x, y, z), s in [((0, 0.167, 0), "M"), ((0, -0.167, 0), "M"),
                         ((0.22, 0, 0.25), "X"), ((-0.22, 0, -0.25), "X"),
                         ((0.25, 0.32, 0.24), "X"), ((-0.25, 0.32, -0.24), "X"), ((-0.25, -0.32, -0.24), "X"), ((0.25, -0.32, 0.24), "X")]:
        conv.append((s, x * A + y * B + z * C))
    inv = np.linalg.inv(prim)
    pos, lab = [], []
    for s, r in conv:
        f = (r @ inv) % 1.0
        if not any(np.allclose((f - g + 0.5) % 1.0 - 0.5, 0, atol=1e-8) for g in [(p @ inv) % 1.0 for p in pos]):
            pos.append(f @ prim)
            lab.append(s)
    order = np.argsort([0 if s == "M" else 1 for s in lab], kind="stable")
    return prim, np.array(pos)[order], [lab[i] for i in order]


class TestAlCl3TypeMonoclinic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lat, cls.pos, cls.lab = alcl3_type_cell()
        phi, z, cls.order = symmetric_model(cls.lat, cls.pos, cls.lab, seed=7, charges={"M": 3.6, "X": -1.2})
        eps = np.array([[3.1, 0.0, 0.07], [0.0, 3.25, 0.0], [0.07, 0.0, 2.8]])
        dyn0 = make_dyn(cls.lat, cls.pos, cls.lab, {"M": 173.0, "X": 35.45}, phi, eps, z)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "mx3.dyn"
        write_fildyn(cls.path, alat=dyn0.alat_bohr, at=dyn0.lattice_alat, species=dyn0.species, amass_ry=dyn0.species_masses_ry,
                     ityp=dyn0.type_index, tau=dyn0.positions_alat, phi=phi, eps=eps, zstar=z)
        cls.dyn = eq.parse_qe_fildyn(cls.path)
        cls.an = eq.analyze_gamma_dielectric(cls.dyn)
        cls.phi, cls.z, cls.eps = phi, z, eps

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_fildyn_round_trip(self):
        self.assertEqual(self.dyn.nat, 8)
        self.assertEqual(self.dyn.atom_labels, ["M"] * 2 + ["X"] * 6)
        np.testing.assert_allclose(self.dyn.force_constants, self.phi, atol=1e-8)
        np.testing.assert_allclose(self.dyn.zstar, self.z, atol=1e-11)
        np.testing.assert_allclose(self.dyn.lattice_angstrom, self.lat, atol=1e-6)
        # path and file text are both accepted
        np.testing.assert_allclose(eq.parse_qe_fildyn(self.path.read_text()).force_constants, self.dyn.force_constants)

    def test_factor_group_labels(self):
        self.assertEqual(self.order, 4)
        self.assertEqual(self.an.factor_group_order, 4)
        self.assertEqual(self.an.warnings, [])
        self.assertEqual(Counter(self.an.irreps), Counter({"Ag": 6, "Bg": 6, "Au": 5, "Bu": 7}))
        self.assertEqual(Counter(l for l, a in zip(self.an.irreps, self.an.acoustic) if a), Counter({"Au": 1, "Bu": 2}))
        self.assertEqual({l for l, a in zip(self.an.irreps, self.an.ir_active) if a}, {"Au", "Bu"})
        self.assertEqual({l for l, a in zip(self.an.irreps, self.an.raman_active) if a}, {"Ag", "Bg"})

    def test_eigenvectors_are_exact_and_symmetry_adapted(self):
        u = self.an.eigvecs_mass_weighted
        inv_sqrt_m = np.repeat(1.0 / np.sqrt(self.dyn.atom_masses_ry), 3)
        phi, _ = eq.impose_gamma_acoustic_sum_rule(self.dyn.force_constants)
        d = phi * inv_sqrt_m[:, None] * inv_sqrt_m[None, :]
        w2 = np.diag(u.T @ d @ u)
        np.testing.assert_allclose(u.T @ u, np.eye(24), atol=1e-10)
        np.testing.assert_allclose(d @ u, u * w2[None, :], atol=1e-10 * np.abs(w2).max())
        np.testing.assert_allclose(np.sort(w2), np.linalg.eigvalsh(0.5 * (d + d.T)), atol=1e-12)

    def test_selection_rules_and_eps0(self):
        for m, lab in enumerate(self.an.irreps):
            de = self.an.mode_delta_eps[m]
            if self.an.acoustic[m] or lab in ("Ag", "Bg"):
                np.testing.assert_allclose(de, 0.0, atol=1e-12)
            elif lab == "Au":
                mask = np.zeros((3, 3), bool)
                mask[1, 1] = True
                np.testing.assert_allclose(de[~mask], 0.0, atol=1e-12)
            else:
                np.testing.assert_allclose(de[1, :], 0.0, atol=1e-12)
        np.testing.assert_allclose(self.an.eps0, self.an.eps0_pinv, rtol=1e-8, atol=1e-10)
        self.assertTrue(np.all(np.linalg.eigvalsh(self.an.eps0 - self.an.eps_inf) > -1e-12))
        d = self.an.to_dict()
        self.assertEqual(len(d["irreps"]), 24)

    def test_field_induced_displacements(self):
        u = eq.field_induced_displacements(self.dyn)
        self.assertEqual(u.shape, (8, 3, 3))
        np.testing.assert_allclose(eq.lattice_dielectric_from_displacements(self.dyn, u), self.an.eps0 - self.an.eps_inf, atol=1e-8)
        # the pseudo-inverse solution carries no rigid translation
        np.testing.assert_allclose(u.sum(axis=0), 0.0, atol=1e-12 * np.abs(u).max())
        # inversion partners (the two M atoms) move identically in a uniform field: u(-E) = -u(E), M1 <-> M2
        np.testing.assert_allclose(u[0], u[1], atol=1e-12 * np.abs(u).max())
        # E || b keeps C2 || b: M on the two-fold axis moves along b only
        np.testing.assert_allclose(u[0, [0, 2], 1], 0.0, atol=1e-12 * np.abs(u).max())


class TestRocksaltCubic(unittest.TestCase):
    def test_three_dimensional_irrep_and_analytic_eps0(self):
        a = 5.6
        lat = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
        pos = np.array([[0.0, 0.0, 0.0], [0.5 * a, 0.0, 0.0]])
        lab = ["Na", "Cl"]
        phi, _, order = symmetric_model(lat, pos, lab, seed=3)
        zq = 1.1
        z = np.array([zq * np.eye(3), -zq * np.eye(3)])
        dyn = make_dyn(lat, pos, lab, {"Na": 22.99, "Cl": 35.45}, phi, 2.3 * np.eye(3), z)
        an = eq.analyze_gamma_dielectric(dyn)
        self.assertEqual(order, 48)
        self.assertEqual(an.factor_group_order, 48)
        self.assertEqual(len(an.irrep_counts), 1)                 # T1u for acoustic and optical
        self.assertTrue(all(an.ir_active) and not any(an.raman_active))
        opt = ~an.acoustic
        w = an.freqs_cm1[opt] / dfpt.RY_TO_CMM1
        np.testing.assert_allclose(w, w[0], rtol=1e-10)
        mu = (22.99 * 35.45 / (22.99 + 35.45)) * AMU_RY
        de = 4.0 * math.pi * 2.0 / dyn.volume_bohr3 * zq ** 2 / (mu * w[0] ** 2)   # LST-type closed form
        np.testing.assert_allclose(an.eps0, (2.3 + de) * np.eye(3), rtol=1e-9, atol=1e-12)


class TestComplexIrreps(unittest.TestCase):
    def test_c3_cluster_pairs_conjugate_irreps(self):
        lat = np.array([[8.0, 0.0, 0.0], [-4.0, 4.0 * math.sqrt(3.0), 0.0], [0.0, 0.0, 8.0]])
        base = np.array([1.2, 0.5, 0.7])
        rot = lambda t: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])  # noqa: E731
        pos = np.array([[0.0, 0.0, 0.0]] + [rot(2 * math.pi * k / 3) @ base for k in range(3)])
        lab = ["X", "Y", "Y", "Y"]
        phi, _, order = symmetric_model(lat, pos, lab, seed=11)
        z = np.array([3.0 * np.eye(3)] + [-1.0 * np.eye(3)] * 3)
        an = eq.analyze_gamma_dielectric(make_dyn(lat, pos, lab, {"X": 50.0, "Y": 20.0}, phi, 2.0 * np.eye(3), z))
        self.assertEqual(order, 3)
        self.assertNotIn("?", an.irreps)
        pair = [l for l in an.irrep_counts if "+" in l]
        self.assertEqual(len(pair), 1)                             # E = the conjugate pair of C3
        self.assertEqual(an.irrep_counts[pair[0]], 8)
        self.assertEqual(sum(v for k, v in an.irrep_counts.items() if "+" not in k), 4)
        self.assertTrue(np.isrealobj(an.eigvecs_mass_weighted))
        np.testing.assert_allclose(an.eps0, an.eps0_pinv, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(an.eps0[0, 0], an.eps0[1, 1], rtol=1e-9)   # C3 makes the ab plane isotropic


class TestOrthorhombicNames(unittest.TestCase):
    def test_d2h_axis_convention(self):
        lat = np.diag([4.0, 5.0, 6.0])
        pos = np.array([[0.0, 0.0, 0.0], [2.0, 2.5, 3.0]])
        lab = ["A", "B"]
        phi, _, order = symmetric_model(lat, pos, lab, seed=5)
        z = np.array([np.diag([1.0, 1.2, 1.4]), -np.diag([1.0, 1.2, 1.4])])
        an = eq.analyze_gamma_dielectric(make_dyn(lat, pos, lab, {"A": 40.0, "B": 16.0}, phi, np.diag([2.0, 2.5, 3.0]), z))
        self.assertEqual(order, 8)
        self.assertEqual(Counter(an.irreps), Counter({"B1u": 2, "B2u": 2, "B3u": 2}))
        for m, lab_m in enumerate(an.irreps):
            axis = int(np.argmax(np.abs(an.displacements[m, 0])))
            self.assertEqual(lab_m, {2: "B1u", 1: "B2u", 0: "B3u"}[axis])   # B1u || z, B2u || y, B3u || x


class TestASRAndOutputs(unittest.TestCase):
    def test_asr_projection(self):
        lat, pos, lab = alcl3_type_cell()
        phi, z, _ = symmetric_model(lat, pos, lab, seed=2, charges={"M": 3.6, "X": -1.2})
        dyn = make_dyn(lat, pos, lab, {"M": 173.0, "X": 35.45}, phi + 0.002 * np.eye(24), 3.0 * np.eye(3), z + 0.05 * np.eye(3)[None])
        an = eq.analyze_gamma_dielectric(dyn)
        self.assertGreater(np.min(np.abs(an.freqs_cm1_without_asr)), 5.0)
        np.testing.assert_allclose(an.freqs_cm1[an.acoustic], 0.0, atol=1e-3)
        np.testing.assert_allclose(an.zstar_asr.sum(axis=0), 0.0, atol=1e-12)
        self.assertGreater(an.zstar_asr_correction, 0.04)

    def test_ph_and_dynmat_outputs(self):
        ph = """
          Dielectric constant in cartesian axis

          (       3.123456789       0.000000000       0.071234567 )
          (       0.000000000       3.234567890       0.000000000 )
          (       0.071234567       0.000000000       2.812345678 )

          Effective charges (d Force / dE) in cartesian axis without acoustic sum rule applied (asr)

           atom      1 Yb      Mean Z*:        3.80000
      {X} (        3.90000        0.00000        0.20000 )
      {Y} (        0.00000        3.80000        0.00000 )
      {Z} (        0.10000        0.00000        3.70000 )
           atom      2 Cl      Mean Z*:       -3.80000
      {X} (       -3.90000        0.00000       -0.20000 )
      {Y} (        0.00000       -3.80000        0.00000 )
      {Z} (       -0.10000        0.00000       -3.70000 )

     JOB DONE.
"""
        for x, y, zz in (("Ex ", "Ey ", "Ez "), ("E*x", "E*y", "E*z")):
            r = eq.parse_qe_ph_dielectric(ph.replace("{X}", x).replace("{Y}", y).replace("{Z}", zz))
            np.testing.assert_allclose(np.diag(r["eps_inf"]), [3.123456789, 3.234567890, 2.812345678])
            self.assertEqual(r["zstar_raw"].shape, (2, 3, 3))
            self.assertAlmostEqual(r["zstar_raw"][0, 0, 2], 0.2)
            self.assertTrue(r["job_done"])
        dm = """
 # mode   [cm-1]    [THz]      IR
     1      0.00    0.0000    0.0000
     2     55.12    1.6524    1.2345

Electronic dielectric permittivity tensor (relative, adimensional)
         3.022960   -0.000000   -0.010350
        -0.000000    3.033178   -0.000000
        -0.010350    0.000000    2.720222

 ... with zone-center polar mode contributions
         6.427980    0.000000   -0.015625
         0.000000    6.479550    0.000000
        -0.015625    0.000000    3.721969
"""
        r = eq.parse_qe_dynmat_output(dm)
        np.testing.assert_allclose(r["freqs_cm1"], [0.0, 55.12])
        np.testing.assert_allclose(np.diag(r["eps_inf"]), [3.022960, 3.033178, 2.720222])
        np.testing.assert_allclose(np.diag(r["eps0"]), [6.427980, 6.479550, 3.721969])

    def test_ibrav_nonzero_needs_lattice(self):
        text = "Dynamical matrix file\n\n  1    1  2  10.0000000  0.0  0.0  0.0  0.0  0.0\n"
        with self.assertRaises(NotImplementedError):
            eq.parse_qe_fildyn(text)
        with self.assertRaises(ValueError):
            eq.parse_qe_fildyn("not a dynamical matrix\n\n\n")

    def test_capacitance_and_principal_axes(self):
        eps = np.array([[6.0, 0.0, 0.5], [0.0, 6.5, 0.0], [0.5, 0.0, 3.7]])
        de = np.zeros((2, 3, 3))
        de[1] = 2.0 * eps
        np.testing.assert_allclose(eq.capacitance_relative_change(de, eps), [[0, 0, 0], [2, 2, 2]])
        n = [[1.0, 0.0, 1.0]]
        self.assertAlmostEqual(float(eq.capacitance_relative_change(de[1], eps, n)[0]), 2.0)
        ax = eq.dielectric_principal_axes(eps)
        np.testing.assert_allclose(ax["principal_axes"] @ np.diag(ax["principal_values"]) @ ax["principal_axes"].T, eps, atol=1e-12)

    def test_static_tensor_feeds_the_fnv_correction(self):
        lat, pos, lab = alcl3_type_cell()
        phi, z, _ = symmetric_model(lat, pos, lab, seed=4, charges={"M": 3.6, "X": -1.2})
        an = eq.analyze_gamma_dielectric(make_dyn(lat, pos, lab, {"M": 173.0, "X": 35.45}, phi, np.diag([3.0, 3.1, 2.7]), z))
        sc = 2.0 * lat
        r_aniso = eq.compute_fnv_charge_correction(sc, 1, an.eps0)
        r_iso = eq.compute_fnv_charge_correction(sc, 1, float(np.trace(an.eps0)) / 3.0)
        self.assertTrue(math.isfinite(r_aniso["total_correction_eV"]) and r_aniso["total_correction_eV"] > 0.0)
        # the effective dielectric of the anisotropic tensor is the harmonic-type average, not the trace average
        self.assertLess(r_aniso["effective_isotropic_dielectric"], float(np.trace(an.eps0)) / 3.0)
        self.assertNotAlmostEqual(r_aniso["total_correction_eV"], r_iso["total_correction_eV"], places=6)


if __name__ == "__main__":
    unittest.main()
