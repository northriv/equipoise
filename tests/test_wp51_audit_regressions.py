# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Regression tests for WP51 (V29-1 to V29-17): spin crossover, van der Waals magnets and spin-orbit pairing.

Every expected value is a closed formula, a definition or an independent calculation written in this file.
"""

from __future__ import annotations

import math
import unittest
import warnings

import numpy as np

from equipoise import spin_crossover as sco
from equipoise import spin_orbit_pairing as sop
from equipoise import vdw_magnetism as vdw
from equipoise.abinitio import WannierTightBinding
from equipoise.fluctuation_pairing import hubbard_kernel
from equipoise.units import KB_MEV_PER_K, MUB_MEV_PER_T

UP = np.array([[0.0, 0.0, 1.0]])


def _wannier(r_h: dict) -> WannierTightBinding:
    n = len(next(iter(r_h.values())))
    return WannierTightBinding(
        num_wann=n,
        r_vectors=np.array([(*r, 0) for r in r_h]),
        ndegen=np.ones(len(r_h), dtype=int),
        h_r_meV=np.array(list(r_h.values()), dtype=complex),
        orbital_site_indices=list(range(n)),
        orbital_labels=[f"o{i}" for i in range(n)],
    )


def _square(tx: float, ty: float) -> WannierTightBinding:
    return _wannier({(0, 0): [[0.0]], (1, 0): [[-tx]], (-1, 0): [[-tx]], (0, 1): [[-ty]], (0, -1): [[-ty]]})


def _energies(n: int, tx: float, ty: float, mu: float) -> np.ndarray:
    k = 2.0 * np.pi * np.arange(n) / n
    return -2.0 * tx * np.cos(k)[:, None] - 2.0 * ty * np.cos(k)[None] - mu


class TestWP51SpinOrbitPairing(unittest.TestCase):
    def test_critical_field_is_the_textbook_value_and_isotropic_without_spin_orbit_coupling(self) -> None:
        stb = sop.SpinorTightBinding.from_spinless_wannier(_square(100.0, 100.0))
        k = 2.0 * np.pi * (np.arange(256) + 0.5) / 512
        e = -200.0 * (np.cos(k)[:, None] + np.cos(k)[None]) + 60.0

        def chi(h: float, kt: float) -> float:
            return float(np.mean((np.tanh((e + h) / 2 / kt) + np.tanh((e - h) / 2 / kt)) / 4 / e))

        lo, hi = 0.0, 40.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if chi(mid, 3.0) > chi(0.0, 12.0) else (lo, mid)
        for axis in np.eye(3):
            r = sop.compute_ising_pauli_critical_field(stb, kT_c0=12.0, kT_eval=3.0, mu=-60.0, field_direction=axis)
            # analytic: textbook linearized gap equation of a singlet superconductor in a Zeeman field, own dense mesh
            self.assertLess(abs(r["zeeman_hc2_meV"] / lo - 1.0), 0.01)
            self.assertTrue(r["mesh_converged"])

    def test_critical_field_reports_an_unconverged_mesh(self) -> None:
        stb = sop.SpinorTightBinding.from_spinless_wannier(_square(100.0, 100.0))
        with self.assertWarns(RuntimeWarning):
            r = sop.compute_ising_pauli_critical_field(stb, kT_c0=6.0, kT_eval=1.5, mu=-60.0, nk_max=24)
        self.assertIs(r["mesh_converged"], False)

    def test_gap_equation_and_unit_eigenvalue_at_the_transition(self) -> None:
        n, kt, mu, u = 8, 12.0, -30.0, 170.0
        stb = sop.SpinorTightBinding.from_spinless_wannier(_square(100.0, 90.0))
        e = _energies(n, 100.0, 90.0, mu)
        d = sop.run_spinful_nambu_bdg(stb, pairing_u_attr_meV=u, nk=n, kT=kt, mu=mu, max_iter=4000, tol=1e-12).max_gap_meV
        big = np.sqrt(e * e + d * d)
        self.assertGreater(d, 1.0)
        # analytic: BCS gap equation 1/U = <tanh(E / 2kT) / 2E>
        self.assertLess(abs(u * float(np.mean(np.tanh(big / 2 / kt) / 2 / big)) - 1.0), 1.0e-8)
        rpa = sop.compute_spinful_pauli_rpa(stb, hubbard_kernel([0], U=1.0e-6), nk=n, kT=kt, mu=mu)
        res = sop.solve_spin_orbit_pairing_gap(stb, rpa, hubbard_kernel([0], U=-u), n_eig=1, include_rpa_fluctuation=False)
        # analytic: lambda = U <tanh(xi / 2kT) / 2 xi>, equal to 1 at T_c
        self.assertAlmostEqual(res.eigenvalues[0], u * float(np.mean(np.tanh(e / 2 / kt) / 2 / e)), places=5)

    def test_hubbard_rpa_eigenvalues_with_their_multiplicity(self) -> None:
        n, kt, mu, t = 12, 20.0, -30.0, 100.0
        e = _energies(n, t, t, mu)
        f = 0.5 * (1.0 - np.tanh(e / 2 / kt))
        x0 = np.zeros((n, n))
        for a in range(n):
            for b in range(n):
                q, fq = np.roll(e, (-a, -b), (0, 1)), np.roll(f, (-a, -b), (0, 1))
                same = np.abs(e - q) < 1.0e-7
                x0[a, b] = np.mean(np.where(same, f * (1 - f) / kt, (fq - f) / np.where(same, 1.0, e - q)))
        u = 0.8 / float(x0.max())
        cs, cc = x0 / (1 - u * x0), x0 / (1 + u * x0)
        w = np.sqrt((np.tanh(e / 2 / kt) / 2 / e).ravel())
        i1, i2 = np.divmod(np.arange(n * n), n)
        vals = []
        # ref: Scalapino, Rev. Mod. Phys. 84, 1383 (2012): singlet and triplet RPA pairing interactions of the Hubbard model
        for sg, mult, v in ((1, 1, u + 1.5 * u * u * cs - 0.5 * u * u * cc), (-1, 3, -0.5 * u * u * (cs + cc))):
            m = 0.5 * (v[(i1[:, None] - i1) % n, (i2[:, None] - i2) % n] + sg * v[(i1[:, None] + i1) % n, (i2[:, None] + i2) % n])
            vals += [x for x in np.linalg.eigvalsh(-w[:, None] * m * w / n / n) for _ in range(mult)]
        own = np.sort(vals)[::-1][:9]
        stb, kern = sop.SpinorTightBinding.from_spinless_wannier(_square(t, t)), hubbard_kernel([0], U=u)
        rpa = sop.compute_spinful_pauli_rpa(stb, kern, nk=n, kT=kt, mu=mu)
        res = sop.solve_spin_orbit_pairing_gap(stb, rpa, kern, n_eig=9)
        self.assertLess(float(np.max(np.abs(res.eigenvalues - own))), 1.0e-6 * own[0])

    def test_rashba_triplet_part_has_equal_dx_and_dy_weights(self) -> None:
        stb = sop.SpinorTightBinding.from_spinless_wannier(_square(100.0, 100.0), rashba_soc=60.0)
        kern = hubbard_kernel([0], U=150.0)
        rpa = sop.compute_spinful_pauli_rpa(stb, kern, nk=8, kT=20.0, mu=-60.0)
        res = sop.solve_spin_orbit_pairing_gap(stb, rpa, kern, n_eig=1)
        dx, dy, dz = res.d_vector_weights[0]
        self.assertGreater(dx, 1.0e-4)
        # definition: the fourfold axis exchanges d_x and d_y; the non-degenerate state has no d_z part
        self.assertLess(abs(dx - dy) + dz, 1.0e-6 * dx + 1.0e-9)

    def test_stiffness_does_not_depend_on_the_cell(self) -> None:
        tx, ty, n = 100.0, 60.0, 8

        def stiff(wtb: WannierTightBinding, nk: tuple) -> sop.QuantumGeometricStiffnessResult:
            stb = sop.SpinorTightBinding.from_spinless_wannier(wtb)
            b = sop.run_spinful_nambu_bdg(stb, pairing_u_attr_meV=200.0, nk=nk, kT=5.0, mu=-60.0, max_iter=4000, tol=1e-12)
            return sop.compute_quantum_geometric_superfluid_weight(b)

        one = stiff(_square(tx, ty), (2 * n, n))
        a, b = np.array([[0.0, 0.0], [-tx, 0.0]]), np.array([[0.0, -tx], [0.0, 0.0]])
        two = stiff(_wannier({(0, 0): a + b, (1, 0): a, (-1, 0): b, (0, 1): -ty * np.eye(2), (0, -1): -ty * np.eye(2)}), (n, n))
        j1, j2 = one.phase_stiffness_total_meV, two.phase_stiffness_total_meV
        # definition: a cell of two sites along x has twice the phase per cell along x and twice the energy
        self.assertLess(abs(j2[0, 0] - 0.5 * j1[0, 0]) + abs(j2[1, 1] - 2.0 * j1[1, 1]), 1.0e-7 * j1[0, 0])
        self.assertLess(abs(two.geometric_fraction), 1.0e-6)
        # definition: basis vectors (a1, a1 + a2) give J = A^T J' A with A = ((1, 0), (1, 1))
        sq = stiff(_square(tx, ty), (n, n)).phase_stiffness_total_meV
        sk = stiff(_wannier({(1, 0): [[-tx]], (-1, 0): [[-tx]], (-1, 1): [[-ty]], (1, -1): [[-ty]]}), (n, n)).phase_stiffness_total_meV
        trans = np.array([[1.0, 0.0], [1.0, 1.0]])
        self.assertLess(float(np.max(np.abs(trans.T @ sk @ trans - sq))), 1.0e-7 * sq[0, 0])
        # ref: Nelson and Kosterlitz, Phys. Rev. Lett. 39, 1201 (1977): k_B T_BKT = (pi / 2) J_s
        self.assertAlmostEqual(one.bkt_kT_meV, 0.5 * math.pi * math.sqrt(j1[0, 0] * j1[1, 1] - j1[0, 1] ** 2), places=9)

    def test_crpa_against_a_direct_sum(self) -> None:
        h0, hx = np.array([[0.0, 120.0], [120.0, -450.0]]), np.array([[-80.0, 40.0], [40.0, -150.0]])
        wtb = _wannier({(0, 0): h0, (1, 0): hx, (-1, 0): hx.T})
        n, kt, mu, u = 4, 40.0, -30.0, np.diag([6000.0, 3000.0])
        ev = [np.linalg.eigh(h0 + 2 * np.cos(2 * np.pi * i / n) * hx - mu * np.eye(2)) for i in range(n)]
        w = 0.0
        for q in range(n):
            x = np.zeros((2, 2))
            for i in range(n):
                (e, a), (g, b) = ev[i], ev[(i + q) % n]
                for r in range(2):
                    for s in range(2):
                        de, fe, fg = e[r] - g[s], 0.5 * (1 - np.tanh(e[r] / 2 / kt)), 0.5 * (1 - np.tanh(g[s] / 2 / kt))
                        chi = fe * (1 - fe) / kt if abs(de) < 1.0e-6 else (fg - fe) / de
                        # definition: 2 for spin; transitions inside the target are weighted out by their orbital content
                        amp = a[:, r] * b[:, s]
                        x += 2 * chi * (1 - a[0, r] ** 2 * b[0, s] ** 2) * np.outer(amp, amp) / n
            w += np.linalg.solve(np.eye(2) + u @ x, u)[0, 0] / n
        r = sop.compute_2d_crpa_screened_interactions(wtb, target_orbitals=(0,), u_bare_onsite_meV=(6000.0, 3000.0), nk=n, kT=kt, mu=mu)
        self.assertLess(abs(float(r.u_eff_target_onsite_meV[0]) / w - 1.0), 1.0e-9)

    def test_crpa_long_range_part_without_screening(self) -> None:
        r = sop.compute_2d_crpa_screened_interactions(
            _wannier({(0, 0): np.diag([0.0, -9.0e4])}), target_orbitals=(0,), u_bare_onsite_meV=1000.0, v_2d_long_range_meV=500.0
        )
        # analytic: average of v/|q| over the square zone = 2 ln(1 + sqrt 2) v / pi
        self.assertLess(abs(float(r.u_eff_target_onsite_meV[0]) - 1000.0 - 1000.0 * math.log(1 + math.sqrt(2)) / math.pi), 6.0)
        self.assertAlmostEqual(float(r.screening_ratio_u_eff_over_bare[0]), 1.0, places=9)

    def test_meaningless_input_is_refused(self) -> None:
        wtb = _square(100.0, 100.0)
        stb = sop.SpinorTightBinding.from_spinless_wannier(wtb)
        make = sop.SpinorTightBinding.from_spinless_wannier
        calls = [
            lambda: make(wtb, ising_soc=math.nan),
            lambda: make(wtb, rashba_soc=math.nan),
            lambda: make(wtb, zeeman_field_meV=(math.nan, 0.0, 0.0)),
            lambda: make(wtb, ising_soc=1.0, ising_bond_axis="z"),
            lambda: sop.run_spinful_nambu_bdg(stb, nk=4, mu=math.nan),
            lambda: sop.run_spinful_nambu_bdg(stb, nk=4, kT=math.nan),
            lambda: sop.run_spinful_nambu_bdg(stb, nk=4, delta_k_meV=np.broadcast_to(np.array([[0, 5.0], [5.0, 0]]), (4, 4, 2, 2))),
            lambda: sop.run_spinful_nambu_bdg(stb, nk=4, uniform_singlet_gap_meV=1.0, pairing_u_attr_meV=100.0),
            lambda: sop.compute_ising_pauli_critical_field(stb, kT_c0=30.0, g_factor=math.inf),
            lambda: sop.compute_2d_crpa_screened_interactions(wtb, target_orbitals=(0,), u_bare_onsite_meV=1.0, v_2d_long_range_meV=-1.0),
            lambda: sop.compute_2d_crpa_screened_interactions(
                wtb, target_orbitals=(0,), u_bare_onsite_meV=1.0, screening_length_r_star_cell=math.nan
            ),
        ]
        for i, call in enumerate(calls):
            with self.subTest(i=i), self.assertRaises(ValueError):
                call()


def _graded(n: int) -> tuple:
    x = (np.arange(n) + 0.5) / n * 2 - 1
    return np.sinh(11.0 * x) / np.sinh(11.0) / 2, 11.0 * np.cosh(11.0 * x) / np.sinh(11.0) / n


def _tc_ref(s: float, gap: float, j: float, dim: int) -> tuple:
    """Callen-Tyablikov T_c of a ferromagnet (energies per unit of <S^z>) and the data for M(T)."""
    y, w = _graded(120 if dim == 3 else 400)
    c = 2 * j * (1 - np.cos(2 * np.pi * y))
    e, wt = gap + c, w
    for _ in range(dim - 1):
        e, wt = e[..., None] + c, wt[..., None] * w
    return s * (s + 1) / 3 / float(np.sum(wt / e)) / KB_MEV_PER_K, e, wt


class TestWP51VdWMagnetism(unittest.TestCase):
    @staticmethod
    def _square_fm(gap: float, **kw) -> vdw.VdWLayerSpec:
        return vdw.VdWLayerSpec(lattice="square", spin_s=1.5, j1_iso_meV=-2.0, j1_xxz_delta_meV=-gap / 4, **kw)

    def test_tc_for_small_gaps(self) -> None:
        for gap in (2.0e-4, 0.02):
            tc = vdw.solve_tyablikov_callen_tc(vdw.build_vdw_multilayer_lswt(self._square_fm(gap)), spin_dirs=UP, nk=30).tc_K
            # analytic: S(S+1) / (3 <1/w>), own graded mesh
            self.assertLess(abs(tc / _tc_ref(1.5, gap, 2.0, 2)[0] - 1.0), 0.02)
        inter = vdw.VdWInterlayerSpec(j_perp_iso_meV=-2.0)
        for gap in (0.0, 6.0e-6, 6.0e-3):
            m = vdw.build_vdw_multilayer_lswt(self._square_fm(gap), interlayer_spec=inter, periodic_c=True)
            # ref: Watson, Q. J. Math. 10, 266 (1939): <1 / (3 - cos x - cos y - cos z)> = 0.505462
            ref = 1.25 / (0.505462 / 4.0) / KB_MEV_PER_K if gap == 0.0 else _tc_ref(1.5, gap, 2.0, 3)[0]
            self.assertLess(abs(vdw.solve_tyablikov_callen_tc(m, spin_dirs=UP, nk=10).tc_K / ref - 1.0), 0.04)

    def test_magnetization_near_tc_and_at_zero_temperature(self) -> None:
        for gap, frac in ((0.01, 0.8), (1.6, 0.998)):
            tc, e, w = _tc_ref(1.5, gap, 2.0, 2)
            m = vdw.build_vdw_multilayer_lswt(self._square_fm(gap))
            tc_code = vdw.solve_tyablikov_callen_tc(m, spin_dirs=UP, nk=20).tc_K
            r = vdw.scan_tyablikov_magnetization(m, [frac * tc_code], spin_dirs=UP, nk=20)
            lo, hi = 1.0e-9, 1.5 / (frac * tc)
            for _ in range(40):
                x = 0.5 * (lo + hi)
                phi = float(np.sum(w / np.expm1(np.minimum(700.0, e * x / KB_MEV_PER_K))))
                lo, hi = (x, hi) if vdw.callen_brillouin_spin_expectation(1.5, phi) / x > frac * tc else (lo, x)
            # analytic: one-dimensional root of m = Callen(Phi(m / T)), own graded mesh
            self.assertLess(abs(float(r["sublattice_magnetization"][0, 0]) - lo * frac * tc), 0.03)
            self.assertTrue(bool(r["converged"][0]))
        iso = vdw.scan_tyablikov_magnetization(vdw.build_vdw_multilayer_lswt(self._square_fm(0.0)), [0.0, 1.0], spin_dirs=UP, nk=10)
        # definition: saturated ferromagnet at T = 0, no order for T > 0 in two dimensions (Mermin-Wagner)
        self.assertAlmostEqual(float(iso["sublattice_magnetization"][0, 0]), 1.5, places=9)
        self.assertEqual(float(iso["sublattice_magnetization"][1, 0]), 0.0)

    def test_antiferromagnet_zero_point_reduction(self) -> None:
        m = vdw.build_vdw_multilayer_lswt(vdw.VdWLayerSpec(lattice="square", spin_s=0.5, j1_iso_meV=1.0, j1_xxz_delta_meV=0.4))
        nk = 12
        out = vdw.scan_tyablikov_magnetization(m, [0.0], spin_dirs=np.array([[0, 0, 1.0], [0, 0, -1.0]]), nk=nk)
        q = 2 * np.pi * np.arange(nk) / nk
        g = np.cos(0.5 * (q[:, None] + q[None])) * np.cos(0.5 * (q[:, None] - q[None])) / 1.4
        # analytic: Phi = <(1 / sqrt(1 - gamma^2) - 1) / 2>, then Callen's formula for S = 1/2: 1 / (2 (1 + 2 Phi))
        ref = 0.5 / float(np.mean(1.0 / np.sqrt(1.0 - g * g)))
        self.assertLess(float(np.max(np.abs(out["sublattice_magnetization"][0] - ref))), 1.0e-6)

    def test_no_transition_temperature_in_a_field(self) -> None:
        m = vdw.build_vdw_multilayer_lswt(self._square_fm(1.6), field_T=(0.0, 0.0, 2.0))
        self.assertTrue(math.isnan(vdw.solve_tyablikov_callen_tc(m, spin_dirs=UP, nk=6).tc_K))

    def test_bonds_of_all_lattices(self) -> None:
        c, s = math.cos(2 * math.pi / 3), math.sin(2 * math.pi / 3)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        j1, j2, j3 = 0.7, 0.23, 0.11
        for sign in (-1.0, 1.0):
            m = vdw.build_vdw_multilayer_lswt(vdw.VdWLayerSpec(lattice="triangular", j1_iso_meV=sign * j1, j2_iso_meV=j2, j3_iso_meV=j3))
            e = sum(b.j_meV[0, 0] for b in m.bonds) / m.num_sublattices
            # analytic: three bonds per site in every shell
            self.assertAlmostEqual(e, 3 * (sign * j1 + j2 + j3), places=12)
        ang = 2 * math.pi * np.arange(3) / 3
        sp = np.stack([np.cos(ang), np.sin(ang), 0 * ang], axis=1)
        e = sum(float(sp[b.u] @ b.j_meV @ sp[b.v]) for b in m.bonds) / 3
        # analytic: 120-degree order has S_i . S_j = -1/2 on the first and third shells and 1 on the second
        self.assertAlmostEqual(e, 3 * (-0.5 * j1 + j2 - 0.5 * j3), places=12)
        spec = vdw.VdWLayerSpec(j1_iso_meV=-j1, j2_iso_meV=j2, j3_iso_meV=j3, kitaev_K_meV=-3.0, gamma_offdiag_meV=1.3, dm_z_meV=0.4)
        m = vdw.build_vdw_multilayer_lswt(spec)
        # analytic: 3, 6 and 3 neighbours per site; the Kitaev term adds K/3 per bond to J_zz along c, Gamma 2/3
        zz = (3 * (-j1 - 1.0 + 2.6 / 3) + 6 * j2 + 3 * j3) / 2
        self.assertAlmostEqual(sum(b.j_meV[2, 2] for b in m.bonds) / 2, zz, places=9)
        for b in m.bonds:
            d = rot @ b.delta_pos
            hit = [x.j_meV for x in m.bonds if (x.u, x.v) == (b.u, b.v) and np.allclose(x.delta_pos, d)]
            hit += [x.j_meV.T for x in m.bonds if (x.v, x.u) == (b.u, b.v) and np.allclose(-np.asarray(x.delta_pos), d)]
            # definition: threefold rotation of the crystal
            self.assertTrue(len(hit) >= 1 and np.allclose(hit[0], rot @ b.j_meV @ rot.T))
        for lat in ("square", "triangular"):
            for name in ("kitaev_K_meV", "gamma_offdiag_meV", "dm_z_meV"):
                with self.assertRaises(ValueError):
                    vdw.VdWLayerSpec(lattice=lat, **{name: 1.0})

    def test_every_bond_joins_the_sublattices_that_it_names(self) -> None:
        for lat in ("square", "triangular", "honeycomb"):
            for cell in ("primitive", "zigzag_stripy_rect"):
                spec = vdw.VdWLayerSpec(lattice=lat, j1_iso_meV=-1.0, j2_iso_meV=0.3, j3_iso_meV=0.2)
                inter = vdw.VdWInterlayerSpec(j_perp_iso_meV=0.1)
                m = vdw.build_vdw_multilayer_lswt(spec, n_layers=2, interlayer_spec=inter, magnetic_supercell=cell)
                lv, pos = np.asarray(m.lattice_vectors), np.asarray(m.sublattice_positions)
                for b in m.bonds:
                    n = np.linalg.lstsq(lv.T, b.delta_pos - (pos[b.v] - pos[b.u]), rcond=None)[0]
                    # definition: the bond vector is the difference of two atomic positions of the crystal
                    self.assertLess(float(np.max(np.abs(np.round(n) @ lv + pos[b.v] - pos[b.u] - b.delta_pos))), 1.0e-9)

    def test_haldane_gap_of_the_honeycomb_ferromagnet(self) -> None:
        s, dm = 1.5, 0.2
        m = vdw.build_vdw_multilayer_lswt(vdw.VdWLayerSpec(spin_s=s, j1_iso_meV=-2.0, dm_z_meV=dm))
        k_pt = np.array([4 * math.pi / 3, 0.0, 0.0])
        w = m.colpa_diagonalize(m.build_dynamical_matrix(k_pt, np.repeat(UP, 2, 0))[0])["omega_plus_meV"]
        # analytic: 2 S D sum_d sin(K . d) = 3 sqrt(3) D S on one sublattice and minus that on the other (Haldane-type gap)
        self.assertAlmostEqual(float(np.ptp(w)), 6 * math.sqrt(3) * dm * s, places=6)

    def test_bulk_does_not_depend_on_the_number_of_layers_in_the_cell(self) -> None:
        def field(n: int) -> float:
            inter = vdw.VdWInterlayerSpec(j_perp_iso_meV=-0.3)
            m = vdw.build_vdw_multilayer_lswt(self._square_fm(0.4), n_layers=n, interlayer_spec=inter, periodic_c=True)
            return float(m.coherent_state_energy_and_molecular_field(np.repeat(UP, n, 0))[1][0, 2])

        # definition: the same crystal
        self.assertAlmostEqual(field(1), field(2), places=10)

    def test_transition_fields_do_not_depend_on_the_step(self) -> None:
        s, jp = 1.5, 0.3
        for k, n_f in ((0.03, 4), (0.6, 4)):
            # analytic: spin flop at 2 sqrt(K (J - K)) S^2 for K < J/2, spin flip at J S^2 for K > J/2, in g mu_B B S
            b_ref = (jp if k > jp / 2 else 2 * math.sqrt(k * (jp - k))) * s / (2 * MUB_MEV_PER_T)
            spec = vdw.VdWLayerSpec(lattice="square", spin_s=s, j1_iso_meV=-0.05, sia_D_meV=-k / (1 - 1 / (2 * s)))
            f = np.linspace(0.0, 9.0, n_f)
            inter = vdw.VdWInterlayerSpec(j_perp_iso_meV=jp)
            got = vdw.scan_vdw_metamagnetic_field(spec, n_layers=2, interlayer_spec=inter, fields_T=f)["transition_fields_T"]
            self.assertEqual(len(got), 1)
            self.assertLess(abs(got[0] - b_ref), 0.05)

    def test_four_state_fit_with_other_bonds_and_jackknife(self) -> None:
        rng = np.random.default_rng(3)
        j, jb = rng.normal(size=(3, 3)), 0.8
        shell = [(1, 2), (2, 0)]
        smp = []
        for _ in range(20):
            v = rng.normal(size=(3, 3))
            v *= 1.5 / np.linalg.norm(v, axis=1)[:, None]
            e = v[0] @ j @ v[1] + jb * sum(v[a] @ v[b] for a, b in shell) + 0.3 * np.sum(v[:, 2] ** 2)
            smp.append(vdw.SpinConfigEnergySample(v, float(e)))
        r = vdw.fit_four_state_anisotropic_exchange(smp, mode="full_3x3_target_bond", bond_shells=[shell])
        self.assertLess(float(np.max(np.abs(r["j_tensor_3x3_meV"] - j))), 1.0e-9)
        self.assertAlmostEqual(r["parameters_meV"]["J_iso_shell0_meV"], jb, places=9)
        x = np.array([q.spin_vectors[0] @ q.spin_vectors[1] for q in smp])
        y = 2.0 * x + rng.normal(size=20)
        noisy = [vdw.SpinConfigEnergySample(q.spin_vectors, float(b)) for q, b in zip(smp, y)]
        se = vdw.fit_four_state_anisotropic_exchange(noisy, mode="isotropic")["jackknife_se_meV"]["J_iso_shell0_meV"]
        loo = np.array([np.polyfit(np.delete(x, i), np.delete(y, i), 1)[0] for i in range(20)])
        # ref: Efron and Tibshirani, An Introduction to the Bootstrap (1993), eq. 11.5: sqrt((n-1)/n sum (x_i - mean)^2)
        self.assertAlmostEqual(se, math.sqrt(19 / 20 * float(np.sum((loo - loo.mean()) ** 2))), places=9)


class TestWP51SpinCrossover(unittest.TestCase):
    LS = sco.SpinStateSpec("LS", 0.0, 1, 0.0, 46.0)

    def _model(self, e0: float, gam: float = 0.0, **kw) -> sco.SpinCrossoverModel:
        return sco.SpinCrossoverModel(self.LS, sco.SpinStateSpec("HS", 2.0, 3, e0, 52.0), cooperativity_gamma_meV=gam, **kw)

    def test_hysteresis_limits_on_cooling_and_heating(self) -> None:
        for ratio in (0.85, 1.03, 1.25):
            m = self._model(60.0, 60.0 * ratio)
            c = sco.compute_sco_coexistence_and_hysteresis(m, pressure_GPa=0.0)
            assert c.t_half_K is not None and c.t_up_K is not None
            grid = np.arange(1.0, c.t_half_K, 0.5)[::-1]
            lost = next((x for x in grid if not sco.solve_sco_mean_field(m, float(x)).bistable), None)
            up = next(x for x in np.arange(c.t_half_K + 0.25, 1500.0, 0.5) if not sco.solve_sco_mean_field(m, float(x)).bistable)
            self.assertLess(abs(c.t_up_K - up), 0.6)
            if lost is None:
                self.assertTrue(c.t_down_K is None and math.isnan(c.hysteresis_width))
            else:
                assert c.t_down_K is not None
                self.assertLess(abs(c.t_down_K - lost), 0.6)

    def test_negative_cooperativity_at_zero_temperature(self) -> None:
        # analytic: minimum of gamma dE + G gamma (1 - gamma) at (1 + dE/G) / 2
        self.assertAlmostEqual(sco.solve_sco_mean_field(self._model(15.0, -60.0), 0.0).gamma_equilibrium, 0.375, places=12)
        self.assertEqual(sco.solve_sco_mean_field(self._model(90.0, -60.0), 0.0).gamma_equilibrium, 0.0)

    def test_magnetic_ordering_temperature_solves_its_equation(self) -> None:
        for nu in (1.0, 0.5):
            m = self._model(5.0, hs_magnetic_tc0_K=200.0, percolation_threshold=0.4, dilution_exponent=nu)
            t = float(sco.scan_sco_magnetic_phase_diagram(m, [0.0])["t_mag_K"][0])
            g = 1.0 / (1.0 + math.exp(5.0 / KB_MEV_PER_K / t) / 15.0)
            # definition: T_mag = T_c0 ((gamma(T_mag) - p_c) / (1 - p_c))^nu
            self.assertLess(abs(200.0 * ((g - 0.4) / 0.6) ** nu - t), 1.0e-6)

    def test_single_state_terms(self) -> None:
        kw = dict(spin_s=2.0, energy_levels_meV=(0.0,) * 5 + (30.0,) * 5)
        st = sco.SpinStateSpec("x", van_vleck_chi_muB2_per_meV=0.4, strain_stiffness_meV=900.0, **kw)
        ref = sco.SpinStateSpec("x", **kw)
        b = 7.0
        # definition: F = F_0 - chi B^2 / 2 + k eps^2 / 2
        self.assertAlmostEqual(st.free_energy_meV(50.0, field_T=b) - ref.free_energy_meV(50.0, field_T=b), -0.2 * (MUB_MEV_PER_T * b) ** 2)
        self.assertAlmostEqual(st.free_energy_meV(50.0, strain_ab=0.02) - ref.free_energy_meV(50.0), 450.0 * 0.02**2)
        # definition: the free energy is continuous at zero field
        self.assertLess(abs(ref.free_energy_meV(50.0, field_T=1.0e-4) - ref.free_energy_meV(50.0)), 1.0e-6)

    def test_lattice_bonds_and_single_ion_limit_in_a_field(self) -> None:
        for lat, z in (("square", 4), ("triangular", 6), ("honeycomb", 3)):
            sp = sco.LatticeSCOSpec(model=self._model(20.0), lattice=lat, l1=4, l2=4)  # type: ignore[arg-type]
            bonds, _ = sp.build_bonds_and_sublattice_signs()
            # definition: coordination number
            self.assertTrue(np.all(np.bincount(bonds.ravel(), minlength=sp.num_sites) == z))
        m = sco.SpinCrossoverModel(sco.SpinStateSpec("LS", 0.5, 1, 0.0, 46.0), sco.SpinStateSpec("HS", 2.5, 3, 2.0, 52.0))
        for b in (-9.0, 0.0, 12.0):
            ex = sco.exact_enumerate_2d_sco_cluster(sco.LatticeSCOSpec(model=m, l1=2, l2=2), 8.0, 0.0, b)
            # definition: independent sites are free ions
            g = sco.solve_sco_mean_field(m, 8.0, 0.0, b).gamma_equilibrium
            self.assertAlmostEqual(ex["gamma_hs"], g, places=12)
            ms = np.arange(-2.5, 3.0)
            w = np.exp(2 * MUB_MEV_PER_T * b * ms / KB_MEV_PER_K / 8.0)
            pol = float(np.sum(ms * w) / np.sum(w)) / 2.5
            pol2 = float(np.sum(ms**2 * w) / np.sum(w)) / 2.5**2
            # analytic: four independent ions with the mean values gamma <S_z>/S and gamma <S_z^2>/S^2 of the free ion
            self.assertAlmostEqual(ex["m_uniform_sq"], (g * pol2 + 3 * (g * pol) ** 2) / 4, places=12)
        with self.assertRaises(ValueError):
            sco.exact_enumerate_2d_sco_cluster(sco.LatticeSCOSpec(model=self._model(20.0, 30.0), l1=2, l2=2), 100.0)
        with self.assertRaises(ValueError):
            sco.run_2d_spin_crossover_mc(sco.LatticeSCOSpec(model=m, l1=2, l2=2), [100.0], n_sweeps=0)

    def test_crystal_field_multiplet_in_a_field(self) -> None:
        kw = dict(racah_B_meV=110.0, racah_C_meV=430.0, soc_meV=50.0, volume_ls_A3=46.0, volume_hs_A3=52.0, delta_e0_hl_meV=60.0)
        hs = sco.build_3d_cef_spin_crossover_model("d6", ten_Dq_ls_meV=2600.0, ten_Dq_hs_meV=900.0, **kw).high_spin
        for t in (1.0, 5.0, 100.0):
            self.assertGreaterEqual(hs.entropy_meV_per_K(t, 14.0), -1.0e-12)
        # analytic: lowest triplet of high-spin 3d6, S = 2 and effective l = 1 with g_l = -1 coupled to J = 1: Lande factor
        # g = 2 (2 + 6 - 2) / 4 - (2 + 2 - 6) / 4 = 3.5 for weak spin-orbit coupling
        mom, lev = np.asarray(hs.moment_matrix_muB), np.asarray(hs.energy_levels_meV)
        kt, b = KB_MEV_PER_K * 30.0, 0.5
        p = np.exp(-(lev - lev[0]) / kt)
        d = lev[:, None] - lev
        same = np.abs(d) < 1.0e-7
        k = np.where(same, p[:, None] / kt, (p[None] - p[:, None]) / np.where(same, 1.0, d))
        chi = float(np.sum(k * np.abs(mom) ** 2) / p.sum())
        df = hs.free_energy_meV(30.0, field_T=b) - hs.free_energy_meV(30.0)
        # analytic: second-order perturbation theory (Van Vleck), F(B) - F(0) = -chi B^2 / 2
        self.assertLess(abs(df / (-0.5 * chi * (MUB_MEV_PER_T * b) ** 2) - 1.0), 1.0e-3)
        lv = np.linalg.eigvalsh(mom[:3, :3])
        self.assertLess(float(np.max(np.abs(lv - [-3.5, 0.0, 3.5]))), 0.1)
        with self.assertRaises(ValueError):
            sco.build_3d_cef_spin_crossover_model("d6", ten_Dq_ls_meV=900.0, ten_Dq_hs_meV=2600.0, **kw)


if __name__ == "__main__":
    warnings.simplefilter("default")
    unittest.main()
