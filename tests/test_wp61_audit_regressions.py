"""Regression tests for the WP61 audit findings (V39-1 to V39-10)."""

import unittest
import warnings
from collections import Counter

import numpy as np

from equipoise import substitutional_lattice as sl
from equipoise.abinitio import (
    RYDBERG_TO_EV,
    generate_wyckoff_jacobian_structures,
    parse_cif_structure,
    parse_mcif_magnetic_structure,
    parse_qe_atomic_proj_wannier,
)
from equipoise.verification import assert_falsifiable, within

INVERSION = ("x,y,z", "-x,-y,-z")
P3 = ("x,y,z", "-y,x-y,z", "-x+y,-x,z")
COLS = "label occupancy fract_x fract_y fract_z type_symbol"


def _cif(rows, ops=INVERSION, cell=(4.0, 4.0, 8.0, 90, 90, 90), group=None, cols=COLS, extra=""):
    keys = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
    text = "data_test\n" + "".join(f"_cell_{k} {v}\n" for k, v in zip(keys, cell))
    if group:
        text += f"_space_group_name_H-M_alt '{group}'\n"
    if ops:
        text += "loop_\n_space_group_symop_operation_xyz\n" + "".join(f"'{o}'\n" for o in ops)
    return text + "loop_\n" + "".join(f"_atom_site_{c}\n" for c in cols.split()) + "\n".join(rows) + "\n" + extra


def _count(structure):
    return dict(Counter(s.element for s in structure.sites))


def _largest_shift(a, b):
    d = np.array([s.frac_coords for s in a.sites]) - np.array([s.frac_coords for s in b.sites])
    d -= np.round(d)
    return float(np.abs(d @ np.asarray(b.lattice_vectors_angstrom)).max())


def _projections(hams, n_target):
    """atomic_proj.xml of model Hamiltonians whose first `n_target` basis states are the target orbitals."""
    out = [
        f'<PROJECTIONS><HEADER NUMBER_OF_BANDS="{len(hams[0])}" NUMBER_OF_K-POINTS="{len(hams)}" '
        f'NUMBER_OF_SPIN_COMPONENTS="1" NUMBER_OF_ATOMIC_WFC="{n_target}" FERMI_ENERGY="0.0"/><EIGENSTATES>'
    ]
    for h in hams:
        e, v = np.linalg.eigh(h)
        out.append("<E>" + " ".join(f"{q / RYDBERG_TO_EV:.15f}" for q in e) + "</E><PROJS>")
        for o in range(n_target):
            out.append(f'<ATOMIC_WFC index="{o + 1}" spin="1">' + " ".join(f"{q:.15f} 0.0" for q in v[o]) + "</ATOMIC_WFC>")
        out.append("</PROJS>")
    return "\n".join(out) + "</EIGENSTATES></PROJECTIONS>"


def _wannier(text, n_target, kgrid, **kw):
    return parse_qe_atomic_proj_wannier(text, state_indices=list(range(1, n_target + 1)), kgrid=kgrid, energy_unit="eV", **kw)


class TestWP61CifReader(unittest.TestCase):
    def test_rounded_special_position_is_one_atom_in_a_large_cell(self):
        # definition: (1/3, 2/3, z) is a onefold position of P3 and (x, y, z) a threefold one
        for a in (5.0, 11.0, 15.0, 30.0):
            for third in ("0.333 0.667", "0.3333 0.6667", "0.33333 0.66667"):
                text = _cif([f"Fe1 1 {third} 0.25 Fe", "O1 1 0.12 0.31 0.4 O"], P3, (a, a, 9.0, 90, 90, 120))
                res = parse_cif_structure(text)
                self.assertEqual(_count(res["structure"]), {"Fe": 1, "O": 3})
                fe = np.array(res["structure"].sites[0].frac_coords) % 1.0
                off = np.abs(np.sort(fe[:2]) - np.array([1.0, 2.0]) / 3.0).max()
                self.assertTrue(within(off, 1.0e-12))
        # Negative control: a site that is off the axis by more than the rounding keeps its three atoms
        far = _cif(["Fe1 1 0.3400 0.6667 0.25 Fe"], P3, (30.0, 30.0, 9.0, 90, 90, 120))
        self.assertEqual(_count(parse_cif_structure(far)["structure"]), {"Fe": 3})

    def test_missing_symmetry_operations_are_named(self):
        rows = ["Sr1 1 0 0 0 Sr", "Ti1 1 0.5 0.5 0.5 Ti", "O1 1 0.5 0.5 0 O"]

        def named(args):
            return any("no symmetry operations" in w for w in parse_cif_structure(_cif(rows, *args))["warnings"])

        cube = (3.9, 3.9, 3.9, 90, 90, 90)
        assert_falsifiable(named, ((), cube, "P m -3 m"), ((), cube, "P 1"), what="CIF without symmetry operations")
        self.assertFalse(named((INVERSION, cube, "P -1")))

    def test_occupancy_defaults_and_empty_structures(self):
        for token in (".", "?"):  # ref: CIF core dictionary, _atom_site_occupancy has the default 1.0
            self.assertEqual(_count(parse_cif_structure(_cif([f"La1 {token} 0 0 0 La"]))["structure"]), {"La": 1})
        with self.assertRaisesRegex(ValueError, "occupancy 0"):
            parse_cif_structure(_cif(["La1 0 0 0 0 La"]))
        for bad_occ in ("-0.2", "nan"):
            with self.assertRaisesRegex(ValueError, "occupancy"):
                parse_cif_structure(_cif([f"La1 {bad_occ} 0 0 0 La"]))
        res = parse_cif_structure(_cif(["La1 1 0 0 0 La", "H1 0 ? ? ? H"]))
        self.assertEqual((_count(res["structure"]), res["skipped_zero_occupancy_sites"]), ({"La": 1}, ["H1"]))

    def test_cif2_dotted_tags_and_parenthesized_esd_special_positions(self):
        # definition: CIF2 dotted tags and experimental parenthesized standard uncertainties (su) on (1/3, 2/3, z) in P3
        cif2 = (
            "data_cod_style\n"
            "_cell.length_a 12.015(4)\n"
            "_cell.length_b 12.015(4)\n"
            "_cell.length_c 8.950(3)\n"
            "_cell.angle_alpha 90\n"
            "_cell.angle_beta 90\n"
            "_cell.angle_gamma 120\n"
            "_space_group.name_H-M_alt 'P 3'\n"
            "loop_\n"
            "_space_group_symop.operation_xyz\n"
            "  'x,y,z'\n"
            "  '-y,x-y,z'\n"
            "  '-x+y,-x,z'\n"
            "loop_\n"
            "_atom_site.label\n"
            "_atom_site.occupancy\n"
            "_atom_site.fract_x\n"
            "_atom_site.fract_y\n"
            "_atom_site.fract_z\n"
            "_atom_site.type_symbol\n"
            "Fe1 1.00(2) 0.3330(5) 0.6670(5) 0.2500(3) Fe3+\n"
            "O1  .       0.1200(4) 0.3100(4) 0.4000(4) O2-\n"
        )
        res = parse_cif_structure(cif2)
        self.assertEqual(_count(res["structure"]), {"Fe": 1, "O": 3})
        fe = np.array(res["structure"].sites[0].frac_coords) % 1.0
        off = np.abs(np.sort(fe[:2]) - np.array([1.0, 2.0]) / 3.0).max()
        self.assertTrue(within(off, 1.0e-12))  # analytic: exact 3-fold axis (1/3, 2/3)
        jac = generate_wyckoff_jacobian_structures(cif2, step_angstrom=0.02)
        self.assertEqual(len(jac["modes"]), 4)  # analytic: Fe1_z (1) + O1_{x,y,z} (3) = 4 free coordinates

    def test_sites_that_nearly_coincide_are_reported(self):
        def result(d, second="Sr1 0.5 0 0 {:.6f} Sr"):
            return parse_cif_structure(_cif(["La1 0.5 0 0 0.3 La", second.format(0.3 + d / 8.0)]))

        def named(d):
            return any("La1" in w and "Sr1" in w for w in result(d)["warnings"])

        for d in (0.0, 0.02, 0.08):
            assert_falsifiable(named, d, 1.2, what=f"two sites {d} Angstrom apart")
            self.assertEqual(_count(result(d)["structure"]), {"La": 2})
            self.assertEqual(len(result(d)["shared_position_conflicts"]), 1)
        self.assertTrue(named(0.3))
        self.assertEqual(_count(result(0.3)["structure"]), {"La": 2, "Sr": 2})

    def test_two_valences_of_one_element_keep_the_composition(self):
        def wrong_composition(el):
            text = _cif(["Fe1 0.4 0 0 0 Fe2+", f"M2 0.6 0 0 0 {el}3+"])
            return any("composition" in w for w in parse_cif_structure(text)["warnings"])

        assert_falsifiable(lambda el: not wrong_composition(el), "Fe", "Mn", what="Fe2+ and Fe3+ on one site")

    def test_warnings_reach_the_functions_that_take_a_cif(self):
        mixed = _cif(["Li1 0.1 0 0 0 Li", "Ni1 0.9 0 0 0 Ni", "O1 1 0.5 0.5 0.25 O"])
        ordered = _cif(["Ni1 1 0 0 0 Ni", "O1 1 0.5 0.5 0.25 O"])
        for call in (sl.resolve_crystal_structure, lambda c: sl.enumerate_neighbor_shells(c, "O", anion_element=None)):

            def told(text, f=call):
                with warnings.catch_warnings(record=True) as rec:
                    warnings.simplefilter("always")
                    f(text)
                return any("Li1" in str(w.message) and "Ni1" in str(w.message) for w in rec)

            assert_falsifiable(told, mixed, ordered, what="mixed host site")


class TestWP61DisplacedStructures(unittest.TestCase):
    def test_displaced_structures_keep_the_lattice_of_the_base(self):
        text = _cif(["La1 1 0 0 0.36 La", "O1 1 0.5 0 0.1234 O"], (), (4.1, 4.3, 8.2, 90, 90, 90), "C 2/m")
        for reduce, volume in ((True, 4.1 * 4.3 * 8.2 / 2.0), (False, 4.1 * 4.3 * 8.2)):  # analytic: cell volume
            res = generate_wyckoff_jacobian_structures(text, step_angstrom=0.02, reduce_to_primitive=reduce)
            self.assertEqual(len(res["modes"]), 6)
            for st in [res["base_structure"]] + [m[k] for m in res["modes"] for k in ("plus_structure", "minus_structure")]:
                vol = abs(float(np.linalg.det(np.asarray(st.lattice_vectors_angstrom))))
                self.assertTrue(within(abs(vol - volume), 1.0e-9 * volume))

    def test_empty_and_mixed_sites(self):
        o = "O1 1 0.5 0.5 0.1 O"
        la = "La1 {} 0.13 0.21 0.36 La"
        ref = generate_wyckoff_jacobian_structures(_cif([la.format(1), o]), step_angstrom=0.02)
        cases = {
            "empty site": [la.format(1), "Ba1 0 0.13 0.21 0.36 Ba", o],
            "mixed site": [la.format(0.5), "Ba1 0.5 0.13 0.21 0.36 Ba", o],
            "mixed site listed at the inverted position": [la.format(0.5), "Ba1 0.5 -0.13 -0.21 -0.36 Ba", o],
        }
        for what, rows in cases.items():
            res = generate_wyckoff_jacobian_structures(_cif(rows), step_angstrom=0.02)
            self.assertEqual(res["free_coordinates"], ref["free_coordinates"], what)
            for m, m_ref in zip(res["modes"], ref["modes"]):
                self.assertTrue(within(_largest_shift(m["plus_structure"], m_ref["plus_structure"]), 1.0e-9), what)
                self.assertFalse(within(_largest_shift(m["plus_structure"], res["base_structure"]), 1.0e-3), what)

    def test_quoted_text_columns_survive(self):
        text = _cif(["La1 1 0 0 0.36 La 'heavy atom'", "O1 1 0.5 0.5 0.1 O ''"], cols=COLS + " details")
        self.assertEqual(len(generate_wyckoff_jacobian_structures(text)["modes"]), 6)


class TestWP61MagneticCif(unittest.TestCase):
    MOMENTS = "loop_\n" + "".join(f"_atom_site_moment.{c}\n" for c in ("label", "crystalaxis_x", "crystalaxis_y", "crystalaxis_z")) + "Mn1 0 0 3\nFe1 0 0 4\n"

    def _net(self, occ_mn, occ_fe):
        rows = [f"Mn1 {occ_mn} 0.5 0.5 0.5 Mn", f"Fe1 {occ_fe} 0.5 0.5 0.5 Fe", "O1 1 0 0 0 O"]
        return parse_mcif_magnetic_structure(_cif(rows, extra=self.MOMENTS))

    def test_occupancy_is_used(self):
        res = self._net(1, 0)
        self.assertTrue(within(abs(res["net_moment_cart_muB"][2] - 3.0), 1.0e-12))  # analytic: the Mn moment alone
        self.assertEqual((_count(res["structure"]), res["skipped_zero_occupancy_sites"]), ({"Mn": 1, "O": 1}, ["Fe1"]))
        res = self._net(0, 1)
        self.assertTrue(within(abs(res["net_moment_cart_muB"][2] - 4.0), 1.0e-12))  # analytic: the Fe moment alone

    def test_mixed_site_is_named(self):
        res = self._net(0.5, 0.5)
        self.assertEqual(_count(res["structure"]), {"Mn": 1, "O": 1})
        self.assertEqual([c["dropped"] for c in res["shared_position_conflicts"]], ["Fe1"])
        self.assertTrue(any("Mn1" in w and "Fe1" in w for w in res["warnings"]))
        with self.assertRaisesRegex(ValueError, "occupancy 0"):
            parse_mcif_magnetic_structure(_cif(["Mn1 0 0.5 0.5 0.5 Mn"], extra=self.MOMENTS))
        no_ops = parse_mcif_magnetic_structure(
            _cif(["Mn1 1 0.5 0.5 0.5 Mn", "O1 1 0 0 0 O"], ops=(), group="P -1", extra=self.MOMENTS)
        )
        self.assertTrue(any("no magnetic symmetry operations" in w for w in no_ops["warnings"]))


class TestWP61ProjectedWannierWarning(unittest.TestCase):
    def test_advice_removes_the_problem(self):
        # The target band rises above the window at some k: only a wider window helps
        hams = [np.array([[3.9 + 1.5 * np.cos(2 * np.pi * i / 8), 0.4, 0], [0.4, -3.0, 0.2], [0, 0.2, -6.0]]) for i in range(8)]
        text = _projections(hams, 1)
        first = " ".join(_wannier(text, 1, (8, 1, 1), energy_window_eV=(-7, 4.5))["warnings"])
        self.assertIn("widen the window", first)
        self.assertNotIn("narrow", first)

        def quiet(window):
            return _wannier(text, 1, (8, 1, 1), energy_window_eV=window)["warnings"] == []

        assert_falsifiable(quiet, (-7, 7), (-3.5, 4.5), what="window after the advice")

    def test_advice_for_a_ligand_band_is_to_narrow(self):
        def ham(c):
            m = np.diag([-1.0, -1.0, -1.0 + 0.05 * c, -1.6, -0.4])
            m[0, 2], m[1, 3], m[1, 4], m[0, 1] = 1.4, 0.4 + 0.15 * c, 0.4 + 0.15 * c, 0.03
            return np.triu(m) + np.triu(m, 1).T

        text = _projections([ham(c) for c in (1, 0, -1, 0)], 2)
        first = " ".join(_wannier(text, 2, (4, 1, 1), energy_window_eV=(-3.5, 4.5))["warnings"])
        self.assertIn("narrow the window", first)
        self.assertNotIn("widen", first)
        self.assertEqual(_wannier(text, 2, (4, 1, 1), energy_window_eV=(-1.3, 4.5))["warnings"], [])

    def test_smooth_window_does_not_recommend_itself(self):
        text = _projections([np.diag([4.0, -3.0])] * 4, 1)
        res = _wannier(text, 1, (4, 1, 1), energy_window_eV=(-4, 3.9), band_selection="smooth_window", window_smearing_eV=(0.1, 0.1))
        self.assertIn("widen the window", " ".join(res["warnings"]))
        self.assertNotIn("smooth_window'", " ".join(res["warnings"]))

    def test_threshold_is_validated_and_unused_k_points_are_not_judged(self):
        ks = [(i / 3, j / 3, l / 4) for i in range(3) for j in range(3) for l in range(4)]
        text = _projections([np.array([[-1.0 + 3 * (1 - np.cos(2 * np.pi * k[2])), 0.3], [0.3, -3.0]]) for k in ks], 1)
        for bad in (float("nan"), -1.0, 5.0):
            with self.assertRaisesRegex(ValueError, "weak_projection_singular_value"):
                _wannier(text, 1, (3, 3, 4), kpoints_crystal=ks, energy_window_eV=(-9, 9), weak_projection_singular_value=bad)

        def flagged_kz(average):
            res = _wannier(text, 1, (3, 3, 4), kpoints_crystal=ks, energy_window_eV=(-4, 3), project_2d_kz_average=average)
            return sorted({ks[i][2] for i in res["weak_projection_k_indices"]})

        self.assertEqual(flagged_kz(False), [0.5])
        self.assertEqual(flagged_kz(True), [])
        res_2d = _wannier(text, 1, (3, 3, 4), kpoints_crystal=ks, energy_window_eV=(-4, 3), project_2d_kz_average=True)
        self.assertTrue(within(ks[res_2d["min_svd_k_index"]][2], 1.0e-12))  # analytic: kz0_slice uses only kz = 0
        self.assertGreater(res_2d["min_svd_singular_value"], 0.9)  # analytic: target band is inside (-4, 3) at kz = 0


if __name__ == "__main__":
    unittest.main()
