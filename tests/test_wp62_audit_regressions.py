"""Regression tests of the WP62 repairs (V40-1 to V40-5): positions near an axis, CIF symmetry tags, source_sites at T = 0."""

import unittest
import warnings

import numpy as np

import equipoise as eq
from equipoise.abinitio import generate_wyckoff_jacobian_structures, parse_mcif_magnetic_structure
from equipoise.verification import assert_falsifiable, within

P4MM = ("x,y,z", "-y,x,z", "-x,-y,z", "y,-x,z", "x,-y,z", "-x,y,z", "y,x,z", "-y,-x,z")
P6 = ("x,y,z", "x-y,x,z", "-y,x-y,z", "-x,-y,z", "-x+y,-x,z", "y,-x+y,z")
P3 = ("x,y,z", "-y,x-y,z", "-x+y,-x,z")
READERS = (eq.parse_cif_structure, parse_mcif_magnetic_structure)


def _cif(rows, ops, cell, tag="_space_group_symop_operation_xyz", group=None):
    keys = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
    s = "data_test\n" + "".join(f"_cell_{k} {v}\n" for k, v in zip(keys, cell))
    if group:
        s += f"_space_group_name_H-M_alt '{group}'\n"
    if ops:
        s += f"loop_\n{tag}\n" + "".join(f"'{o}'\n" for o in ops)
    cols = ("label", "type_symbol", "fract_x", "fract_y", "fract_z", "occupancy")
    return s + "loop_\n" + "".join(f"_atom_site_{c}\n" for c in cols) + "\n".join(rows) + "\n"


class TestWP62PositionsNearAnAxis(unittest.TestCase):
    def _radius(self, read, token, ops, gamma, a=20.0):
        res = read(_cif([f"O1 O {token} 0 0.25 0.25"], ops, (a, a, 6, 90, 90, gamma), group="P 4 m m"))
        sites = res["structure"].sites
        f = (np.array(sites[0].frac_coords) + 0.5) % 1.0 - 0.5
        return len(sites), float(np.linalg.norm((f * [1, 1, 0]) @ res["structure"].lattice_vectors_angstrom)), res["warnings"]

    def test_position_stays_or_becomes_special(self):
        # definition: the position listed at x a from the axis; near a fourfold axis two mirrors, or two of the four
        # rotations, lie within the error while the twofold rotation lies outside
        for read in READERS:
            for ops, gamma, token, x, count in (
                (P4MM, 90, "0.002", 0.002, 4),  # on a mirror
                (P4MM, 90, "0.010(5)", 0.010, 4),
                (P4MM[:4], 90, "0.004(2)", 0.004, 4),
                (P6, 120, "0.002", 0.002, 6),
            ):
                n, r, notes = self._radius(read, token, ops, gamma)
                with self.subTest(read=read.__name__, token=token, order=len(ops)):
                    self.assertEqual(n, count)
                    assert_falsifiable(lambda v: within(abs(v - 20.0 * x), 1.0e-9), r, 20.0 * x / 3.0, what="distance from the axis")
                    self.assertFalse(any("moved" in t for t in notes))

    def test_move_onto_the_axis_is_named(self):
        # definition: warning above 0.01 Angstrom; 0.001 is 0.020 Angstrom in a cell of 20 Angstrom and 0.008 in one of 8
        for read in READERS:
            for a, told in ((20.0, True), (8.0, False)):
                n, r, notes = self._radius(read, "0.001", P4MM, 90, a)
                with self.subTest(read=read.__name__, a=a):
                    self.assertEqual(n, 1)
                    self.assertTrue(within(r, 1.0e-9))
                    self.assertEqual(any("moved" in t for t in notes), told)

    def test_cubic_m3m_near_origin_stays_or_gains_symmetry(self):
        # definition: full 48-operation O_h point group of P m -3 m around (0, 0, 0)
        from itertools import permutations, product

        pm3m = tuple(
            ",".join(("-" if s < 0 else "") + "xyz"[p] for s, p in zip(signs, perm))
            for perm in permutations(range(3))
            for signs in product((1, -1), repeat=3)
        )
        cell = (20.0, 20.0, 20.0, 90, 90, 90)
        for read in READERS:
            # Split site on [100] 4-fold axis at 0.002 * 20 = 0.040 A from origin: stays 6-fold (Wyckoff 6e), not pulled to origin
            res_6e = read(_cif(["O1 O 0.002 0 0 1"], pm3m, cell, group="P m -3 m"))
            self.assertEqual(len(res_6e["structure"].sites), 6)  # analytic: 48 / |C_4v| = 6
            f_6e = (np.array(res_6e["structure"].sites[0].frac_coords) + 0.5) % 1.0 - 0.5
            self.assertTrue(within(abs(float(np.linalg.norm(f_6e * 20.0)) - 0.04), 1.0e-9))  # analytic: 20 * 0.002 = 0.04 A
            # Slightly rounded site near [110] 2-fold axis (0.0025(5), 0.0024(5), 0): snaps onto [110] (12i), not (0, 0, 0)
            res_12i = read(_cif(["O1 O 0.0025(5) 0.0024(5) 0 1"], pm3m, cell, group="P m -3 m"))
            self.assertEqual(len(res_12i["structure"].sites), 12)  # analytic: 48 / |C_2v| = 12


class TestWP62SymmetryTags(unittest.TestCase):
    ROWS = ("Fe1 Fe 0 0 0.1 1", "O1 O 0.12 0.31 0.36 1")
    CELL = (8.4, 8.4, 7, 90, 90, 120)

    def test_dotted_old_tag(self):
        text = _cif(self.ROWS, P3, self.CELL, tag="_symmetry_equiv.pos_as_xyz")
        for read in READERS:
            self.assertEqual([s.element for s in read(text)["structure"].sites], ["Fe", "O", "O", "O"])
        self.assertEqual(len(generate_wyckoff_jacobian_structures(text)["modes"]), 4)  # analytic: Fe z, O x y z

    def test_neither_operations_nor_group(self):
        for read in READERS:
            self.assertTrue(any("neither symmetry operations nor a space group" in w for w in read(_cif(self.ROWS, (), self.CELL))["warnings"]))
            self.assertEqual(read(_cif(self.ROWS, (), self.CELL, group="P 1"))["warnings"], [])


class TestWP62SourceSites(unittest.TestCase):
    FIELDS = (0.9, 0.1, 0.7, 0.2, 0.5, 0.3)

    def _spec(self, vac=None):
        meta = {"local_fields": [[0.0, 0.0, h] for h in self.FIELDS]}
        return eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, J=1.0, vacancy_sites=vac, metadata=meta)

    def _run(self, spec, src, method="tdvp2", use_cpp=True):
        kw = dict(t_max_meV_inv=0.2, dt_meV_inv=0.1) if method == "tdvp2" else dict(n_cheb=24)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return eq.run_zero_t_mps_dynamical_structure_factor(
                spec, q_vectors=[[0.7]], omegas_meV=np.linspace(-6.0, 6.0, 61), method=method, eta_broadening_meV=0.5,
                source_sites=src, chi_gs=8, chi_dyn=8, use_cpp=use_cpp, **kw,
            )

    def test_number_counts_the_full_lattice(self):
        # definition: own dense diagonalisation of the five spins left without site 1, connected correlation with one source
        keep = [0, 2, 3, 4, 5]
        ops = [np.array([[0, 1], [1, 0]], complex) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([0.5, -0.5]).astype(complex)]
        at = [[np.kron(np.kron(np.eye(2**i), s), np.eye(2 ** (4 - i))) for s in ops] for i in range(5)]
        ham = sum(at[i][c] @ at[i + 1][c] for i in (1, 2, 3) for c in range(3)) - sum(self.FIELDS[k] * at[i][2] for i, k in enumerate(keep))
        gs = np.linalg.eigh(ham)[1][:, 0]

        def static(k):
            return sum(
                float((gs.conj() @ at[j][c] @ at[k][c] @ gs).real - (gs.conj() @ at[j][c] @ gs).real * (gs.conj() @ at[k][c] @ gs).real)
                * np.cos(0.7 * (keep[j] - keep[k]))
                for j in range(5) for c in range(3)
            )

        for use_cpp in (True, False):
            res = self._run(self._spec((1,)), [2], use_cpp=use_cpp)
            got = float(np.ravel(res.static_sq_total)[0])
            assert_falsifiable(lambda ref: within(abs(got - ref), 1.0e-3), static(1), static(2), what="static S(q) of source site 2")

    def test_numbers_outside_the_kept_sites_are_refused(self):
        for use_cpp in (True, False):
            for vac, src in ((None, [6]), (None, [46]), (None, [-1]), (None, []), ((1,), [1])):
                with self.subTest(vac=vac, src=src, use_cpp=use_cpp), self.assertRaisesRegex(ValueError, "source_sites"):
                    self._run(self._spec(vac), src, use_cpp=use_cpp)
        try:
            import equipoise_cpp as cpp_mod
        except ImportError:
            cpp_mod = None
        if cpp_mod is not None and hasattr(cpp_mod, "run_camps_tdvp2_spacetime_cpp"):
            z_u8 = np.zeros((1, 4), dtype=np.uint8)
            z_u8[0, 0] = 1
            w_f = np.array([1.0], dtype=np.float64)
            e_u8 = np.zeros((0, 4), dtype=np.uint8)
            e_f = np.zeros((0,), dtype=np.float64)
            coeffs = np.zeros((12, 3), dtype=np.float64)
            for bad_srcs in ([], [-1], [4], [99]):
                with self.subTest(direct_cpp_srcs=bad_srcs), self.assertRaisesRegex(ValueError, "source_sites"):
                    cpp_mod.run_camps_tdvp2_spacetime_cpp(z_u8, z_u8, np.zeros(1, dtype=np.uint8), w_f, e_u8, e_u8, e_u8, e_f, coeffs, bad_srcs)

    def test_methods_without_sources_refuse_a_selection(self):
        for method in ("chebyshev_mps", "exact_lanczos_ed"):
            for src in ([2], "center"):
                with self.subTest(method=method, src=src), self.assertRaisesRegex(ValueError, "tdvp2"):
                    self._run(self._spec(), src, method=method)
            every, auto = (np.asarray(self._run(self._spec(), s, method=method).static_sq_total) for s in (list(range(6)), "auto"))
            self.assertTrue(within(float(np.abs(every - auto).max()), 1.0e-12))


if __name__ == "__main__":
    unittest.main()
