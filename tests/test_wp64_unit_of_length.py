"""The unit of length of the site positions is free (WP64).

Positions of a custom lattice, its periods and the bonds of a nucleus can be in any unit of length, the wave vectors are in its inverse. Lengths were
compared with fixed numbers between 1e-9 and 1e-4. In metres all sites were then at one place, and no bond had a length:

* a bond of a list was shared among all copies of its site (energies of spin waves, also in main before WP64);
* a nucleus felt every spin of the cluster with its full coupling (1 / T1 up to 20 times too large);
* ways around a small cluster counted as one (stiffness), and questions about periods and wave vectors that do not fit did not come;
* the cell of a layer had no area for the sensor bridge and the thermal Hall effect of magnons, which refused it.

Self-consistency: every result is the same in each unit. The energies are compared with own sums over the bonds (`test_wp64_bond_steps.flipped_spin`), the
areas with those of the cells. The references for the other values, in the unit of the distance of two sites, are in the files of these solvers.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import os
import sys
import tracemalloc
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import equipoise as eq  # noqa: E402
import exact_reference as ref  # noqa: E402
from equipoise import CrystalSpinGraph, SpinModelSpec, resonance, rixs_raman, thermal_hall, thermo_dynamics  # noqa: E402
from equipoise.symmetry import SymmetryReducedSolver, _estimate_spatial_orthogonal_matrix  # noqa: E402
from equipoise.tj_model import TJLatticeModel  # noqa: E402
from equipoise.sse_qmc import continue_sse_dynamical_structure_factor, run_sse_thermodynamics  # noqa: E402
import test_wp64_bond_steps as bond_steps  # noqa: E402
from test_random_ed_tj import Model as Electrons  # noqa: E402
from test_wp64_bond_steps import S3, TRIANGULAR, flipped_spin, spin_waves  # noqa: E402

UNITS = (1.0, 1.0e-10, 1.0e-5, 1.0e7)  # definition: of length, in the distance of two sites; the second one is about the metre


def ring(sites, unit, coupling=-1.0, **notes):
    """A ring of spins as a list of bonds, with its period unless `notes` say something else."""
    metadata = {"periodic_vectors": [[sites * unit]], **notes}
    bonds = [(k, (k + 1) % sites, coupling) for k in range(sites)]
    return SpinModelSpec(
        "custom_spin_lattice", n_sites=sites, custom_bonds=bonds, site_positions=[[k * unit] for k in range(sites)],
        metadata={key: value for key, value in metadata.items() if value is not None},
    )  # fmt: skip


def square(rows, columns, unit, periods=True, second=-0.3):
    """A piece of a square lattice with periods as a list of bonds. The ones along y have the coupling `second`."""
    at = lambda a, b: (a % rows) * columns + b % columns
    bonds = [(at(a, b), at(a + da, b + db), j) for a in range(rows) for b in range(columns) for da, db, j in ((1, 0, -1.0), (0, 1, second))]
    sites = [[a * unit, b * unit] for a in range(rows) for b in range(columns)]
    notes = {"periodic_vectors": [[rows * unit, 0.0], [0.0, columns * unit]]} if periods else {}
    return SpinModelSpec("custom_spin_lattice", n_sites=rows * columns, custom_bonds=bonds, site_positions=sites, metadata=notes)


def remarks_of(make):
    """The texts of all warnings that come while `make` runs, without the numbers in them, and what it returns."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        found = make()
    return found, sorted({" ".join(word for word in str(w.message).split() if not any(x.isdigit() for x in word)) for w in seen})


class TestUnitOfLength(unittest.TestCase):
    def test_spin_waves(self):
        """
        Lists of bonds, and a chain from its unit cell with third neighbours in three digits, against own sums. Negative control: wave vectors that are
        not in the inverse unit give other energies.
        """
        waves, chain, layer = np.array([[0.7], [2.5]]), [(0, 0, (1,), -1.0)], [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.3)]
        third = CrystalSpinGraph.from_unit_cell([[1.0]], [[0.0]], [*chain, (0, 0, (3,), -0.5)], shape=(4,))
        for unit in UNITS:
            with self.subTest("ring", unit=unit):
                found, told = spin_waves(ring(4, unit), waves / unit)
                np.testing.assert_allclose(found, flipped_spin([[1.0]], [[0.0]], chain, waves, (4,)), atol=1.0e-9)
                self.assertEqual(told, [])
            with self.subTest("square lattice", unit=unit):
                flat = np.array([[0.7, 0.2], [2.5, 0.3]])
                found, told = spin_waves(square(3, 3, unit), flat / unit)
                np.testing.assert_allclose(found, flipped_spin(np.eye(2), [[0.0, 0.0]], layer, flat, (3, 3)), atol=1.0e-9)
                self.assertEqual(told, [])
            with self.subTest("third neighbours, three digits", unit=unit):
                digits = lambda x: float(f"{unit * x / 3.0:.2e}")  # definition: sites 1 / 3 apart
                places = [[digits(x)] for (x,) in third.to_spec().site_positions]  # the graph numbers them in its own order
                spec = third.to_spec(site_positions=places, metadata={"periodic_vectors": [[digits(4)]]})
                own = flipped_spin([[1.0]], [[0.0]], [*chain, (0, 0, (3,), -0.5)], waves, (4,))
                found, told = spin_waves(spec, 3.0 * waves / unit)
                np.testing.assert_allclose(found, own, atol=0.02 * np.max(own))  # definition: half a unit of the third digit, in the phases of these waves
                self.assertEqual((told, spec._unused_input_notes), ([], ()))
        other = spin_waves(ring(4, 1.0e-10), waves)[0]
        self.assertGreater(np.max(np.abs(other - flipped_spin([[1.0]], [[0.0]], chain, waves, (4,)))), 0.1)

    def test_rates_of_nuclei(self):
        """
        1 / T1 of a nucleus that feels one or three sites of a ring, and one between two sites. Negative control: bonds in another unit than the positions
        fit at no place.
        """
        for name, bonds in (
            ("on a site", [(0.0, 0.2)]), ("three sites", [(0.0, 0.2), (1.0, 0.05), (-1.0, 0.05)]), ("between two sites", [(0.5, 0.1), (-0.5, 0.1)]),
        ):  # fmt: skip
            rates = []
            for unit in UNITS:
                coupled = [([end * unit], a) for end, a in bonds]
                run = eq.exact_lehmann_dynamical_spin_correlations(ring(6, unit), [20.0], nmr_isotope="63Cu", hyperfine_bonds=coupled, source_sites="all")
                rates.append(float(run.nmr_inv_t1_s_inv[0]))
            with self.subTest(name):
                np.testing.assert_allclose(rates, rates[0], rtol=1.0e-9)
        with self.assertRaisesRegex(ValueError, "No place in this lattice has a site at the end of each"):
            eq.exact_lehmann_dynamical_spin_correlations(
                ring(6, 1.0e-10), [20.0], nmr_isotope="63Cu", hyperfine_bonds=[([0.0], 0.2), ([1.0e-3 / 3.0], 0.05)], source_sites="all"
            )

    def test_places_of_a_nucleus(self):
        """
        Three places with two spins each have three nuclei, each of which feels two spins. Next to the free end of a chain a nucleus on a site keeps the
        neighbours that are there, one between two sites or in a gap has no place there. A bond out of the plane of the sites leads to none of them.
        """
        places, chain, flat = np.repeat(np.arange(3.0)[:, None], 2, axis=0), np.arange(4.0)[:, None], np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        for unit in UNITS:
            found = lambda sites, bonds, periods=(), sources=None: thermo_dynamics._resolve_hyperfine_site_clusters(
                unit * sites, range(len(sites)) if sources is None else sources, len(sites), [(unit * np.array(d), a) for d, a in bonds],
                [unit * np.array(v) for v in periods], explicit_source_sites=sources is not None,
            )  # fmt: skip
            with self.subTest(unit=unit):
                self.assertEqual([[k for k, _ in nucleus] for nucleus in found(places, [([0.0], 0.2)], [[3.0]])], [[0, 1], [2, 3], [4, 5]])
                self.assertEqual([[k for k, _ in nucleus] for nucleus in found(chain, [([0.0], 0.2), ([1.0], 0.1), ([-1.0], 0.1)], sources=[0])], [[0, 1]])
                for end, pairs in ((0.5, [[0, 1], [1, 2], [2, 3]]), (1.0, [[0, 2], [1, 3]])):
                    self.assertEqual([[k for k, _ in nucleus] for nucleus in found(chain, [([end], 0.2), ([-end], 0.1)], sources=[0])], pairs)
                with self.assertRaisesRegex(ValueError, "No place in this lattice has a site at the end of each"):
                    found(flat, [([0.0, 0.0, 0.0], 0.2), ([1.0, 0.0, 0.5], 0.1)])

    def test_sources_that_stand_for_others(self):
        """
        A source stands for the sites that a period of the cell leads to, not for those of the other sublattice, and wave vectors are a mesh if they are one
        for these sites: also with two spins at each place.
        """
        sites, kinds = np.array([[0.0], [0.4], [1.0], [1.4], [2.0], [2.4]]), np.array([0, 1, 0, 1, 0, 1])
        run, mesh = np.zeros((1, 3, 3, 1, 2, 6)), 2.0 * math.pi * np.arange(6)[:, None] / 3.0
        run[0, 0, 0, 0, 0] = np.arange(1.0, 7.0)  # of site 0 with each site
        for unit in UNITS:
            lattice = thermo_dynamics._Lattice(6, unit * np.array([[3.0]]), (True,), positions=unit * sites, cell=unit * np.array([[1.0]]))
            alone = lattice._replace(cell=unit * np.array([[1.0]]), sites=3, positions=unit * sites[::2])
            with self.subTest(unit=unit):
                few_digits = sites + 0.004 * np.array([[0.0], [1.0], [-1.0], [0.0], [1.0], [-1.0]])
                for a, b, places in ((2, 2, sites), (3, 2, sites), (1, 4, sites), (1, 1, sites), (3, 2, few_digits), (1, 4, few_digits), (1, 1, few_digits)):
                    pair = thermo_dynamics._lookup_ti_spacetime_corr(run, unit * places, lattice, {0: 0}, a, b, is_ti=True)
                    self.assertEqual(pair is not None, kinds[b] == 0)
                    if pair is not None:  # analytic: the site as far from site 0 as `a` from `b`
                        self.assertEqual(pair[0, 0, 0, 0], 1.0 + (a - b) % 6)
                self.assertEqual([thermo_dynamics._sites_are_alike(unit * x, y) for x, y in ((sites, lattice), (sites[::2], alone), (few_digits[::2], alone))], [False, True, True])
                twice = np.repeat(np.arange(3.0)[:, None], 2, axis=0)
                for waves, whole in ((mesh, True), (0.9 * mesh, False), (np.sqrt(mesh), False)):
                    self.assertEqual(thermo_dynamics._is_complete_reciprocal_mesh(waves / unit, unit * twice, 6), whole)

    def test_monte_carlo(self):
        """
        Stiffness of a cluster with two ways from each site to the next one, and the remarks on 1 / T1 for a part of the wave vectors and for sites that
        differ, all with one and the same seed.
        """
        options = {"n_therm": 20, "n_sweeps": 80, "n_bins": 4, "seed": 5}
        whole, both = [[math.pi * k / 2.0] for k in range(4)], [(0.0, 1.0), (1.0, 0.5)]
        free = CrystalSpinGraph.from_unit_cell([[1.0]], [[0.0]], [(0, 0, (1,), 1.0)], shape=(4,), bc="open")
        stiffness, rates = [], []
        for unit in UNITS:
            stiffness.append(float(run_sse_thermodynamics(square(2, 2, unit, second=-1.0), [5.0], **options).spin_stiffness_2d_meV[0]))
            open_chain = free.to_spec(site_positions=[[k * unit] for k in range(4)])
            for name, spec, part, expected in (("whole", ring(4, unit, 1.0), 4, ""), ("a part", ring(4, unit, 1.0), 2, "mesh"), ("free ends", open_chain, 4, "alike")):
                waves = (np.array(whole[:part]) / unit).tolist()
                with self.subTest(name, unit=unit), warnings.catch_warnings(record=True):
                    warnings.simplefilter("always")
                    run = run_sse_thermodynamics(spec, [20.0], q_vectors=waves, n_matsubara=4, **options)
                    ends = [([end * unit], a) for end, a in both]
                    out = continue_sse_dynamical_structure_factor(run, nmr_isotope="63Cu", method="pade", hyperfine_bonds=ends)
                    note = out.audit.get("nmr_inv_t1_note", "")
                    self.assertEqual(("are not a complete mesh of its" in note, "They are not all alike" in note), (expected == "mesh", expected == "alike"))
                    rates.append(float(np.ravel(out.nmr_inv_t1_s_inv)[0]))
        self.assertGreater(stiffness[0], 0.0)
        np.testing.assert_allclose(stiffness, stiffness[0], rtol=1.0e-9)
        rates = np.array(rates).reshape(len(UNITS), -1)
        np.testing.assert_allclose(rates, np.tile(rates[0], (len(UNITS), 1)), rtol=1.0e-9)

    def test_questions_about_periods(self):
        """
        Periods that are not given, that are in another unit than the sites, and that are right: the same questions in every unit. Negative control: the
        three cases do not say the same.
        """
        said = []
        for unit in UNITS:
            cases = []
            for periods in (None, [[3.8 * 6 * unit]], [[6 * unit]]):
                spec = ring(6, unit, periodic_vectors=periods)
                lattice = thermo_dynamics._lattice_of(spec, 6, 1)
                cases.append((" ".join(word for word in lattice.remark.split() if not any(x.isdigit() for x in word)), len(lattice.periods)))
            strip = square(2, 4, unit, periods=False)
            cases.append((thermo_dynamics._lattice_of(strip, 8, 2).remark, 0))
            said.append(cases)
        for unit, cases in zip(UNITS[1:], said[1:]):
            with self.subTest(unit=unit):
                self.assertEqual(cases, said[0])
        self.assertEqual([bool(text) for text, _ in said[0]], [False, True, False, True])
        self.assertEqual([number for _, number in said[0]], [1, 1, 1, 0])  # without given periods a row of sites is taken as a ring

    def test_columns_of_the_wave_vectors(self):
        """Electrons in a row, in a layer and in two layers have wave vectors with one, two and three components, and a list of spins has the same ones."""
        hops = {"custom_hoppings": [(0, 1, 1.0), (2, 3, 1.0), (0, 2, 1.0), (1, 3, 1.0)], "custom_exchanges": [(0, 1, 0.4)]}
        rows = ("a row", [[k, 0.0, 0.0] for k in range(4)], 1), ("a layer", [[a, b, 0.0] for b in (0.0, 1.0) for a in (0.0, 1.0)], 2)
        for name, places, columns in (*rows, ("two layers", [[a, 0.0, b] for b in (0.0, 1.0) for a in (0.0, 1.0)], 3)):
            electrons = TJLatticeModel(n_up=1, n_down=1, site_positions=places, custom_hop_bonds=hops["custom_hoppings"], custom_exchange_bonds=hops["custom_exchanges"])
            spins = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=hops["custom_hoppings"], site_positions=places)
            known = [thermo_dynamics._extract_lattice_geometry(spec, 4)[1] for spec in (electrons, spins)]
            self.assertEqual(known[0].shape[1], columns)
            for unit in UNITS[1:]:
                scaled = (unit * np.array(places)).tolist()
                other = TJLatticeModel(n_up=1, n_down=1, site_positions=scaled, custom_hop_bonds=hops["custom_hoppings"], custom_exchange_bonds=hops["custom_exchanges"])
                for what, spec, waves in (("electrons", other, known[0]), ("spins", dataclasses.replace(spins, site_positions=scaled), known[1])):
                    with self.subTest(name, what=what, unit=unit):
                        np.testing.assert_allclose(thermo_dynamics._extract_lattice_geometry(spec, 4)[1], waves)

    def test_steps_of_a_lattice(self):
        """
        Two spins at each place count as one place, also next to the end of a ring, where two places are closer than all others. The rows of a strip of a
        honeycomb lattice show its period, and a row of electrons with uneven steps is no chain of equal ones. Negative control: with its second site in the
        middle the same row is a ring of equal steps.
        """
        s3 = math.sqrt(3.0)
        honeycomb = ([[s3, 0.0], [0.5 * s3, 1.5]], [[0.0, 0.0], [0.5 * s3, 0.5]], [(0, 1, (0, 0)), (1, 0, (1, 0)), (1, 0, (0, 1))])
        closed, free = (bond_steps.TestSpinWaves.strip(honeycomb, x) for x in (True, False))
        places = np.repeat(np.arange(3.0)[:, None], 2, axis=0)
        for unit in UNITS:
            with self.subTest(unit=unit):
                for period in (3.0, 2.4):
                    found = np.array(thermo_dynamics._distances_of_copies(unit * places, unit * np.array([[period]]))) / unit
                    np.testing.assert_allclose(found, [period - 2.0, 1.0], rtol=1.0e-9)  # analytic: across the end and inside
                for strip, number in ((closed, 2), (free, 0)):  # one bond closes each of the two rows
                    ends = thermo_dynamics._bonds_that_join_ends(unit * np.array(strip.site_positions), [(u, v, abs(j)) for u, v, j in strip.custom_bonds])[0]
                    self.assertEqual(len(ends), number)
                for second, even in ((0.8, False), (1.0, True)):
                    row = [[unit * x, 0.0, 0.0] for x in (0.0, second, 2.0, 2.0 + second)]
                    lattice = thermo_dynamics._lattice_of(TJLatticeModel(4, bc_x="periodic", n_up=1, n_down=1, site_positions=row), 4, 1)
                    self.assertEqual(lattice.cell is not None, even)

    def test_raman(self):
        """A layer without known periods: the same warning and the same spectrum in every unit, and no warning for a row, where the direction is known."""
        along, omegas = [1.0, 0.0, 0.0], np.linspace(0.0, 4.0, 9)
        spectra = []
        for unit in UNITS:
            spectrum = lambda spec: rixs_raman.compute_magnetic_raman(spec, e_in=along, e_out=along, omegas_meV=omegas)
            layer, told = remarks_of(lambda: spectrum(square(3, 2, unit, periods=False, second=0.4)))
            row, told_for_a_row = remarks_of(lambda: spectrum(ring(6, unit, 1.0, periodic_vectors=None)))
            with self.subTest(unit=unit):
                self.assertEqual((len(told), told_for_a_row), (1, []))
            spectra.append(np.concatenate([layer.raman_intensity_per_meV, row.raman_intensity_per_meV]))
        self.assertGreater(np.max(spectra[0]), 0.0)
        np.testing.assert_allclose(spectra, np.tile(spectra[0], (len(UNITS), 1)), atol=1.0e-8 * np.max(spectra[0]))

    def test_areas_and_meshes(self):
        """The area of a site from the positions, against that of the cell, and the periods that a mesh of wave vectors shows."""
        places = np.array(list(np.ndindex(3, 3))) @ np.array(TRIANGULAR)
        two_layers = np.concatenate([np.pad(places, ((0, 0), (0, 1))), np.pad(places, ((0, 0), (0, 1))) + [0.0, 0.0, 0.7]])
        mesh = np.array(list(np.ndindex(3, 3))) @ (2.0 * math.pi * np.linalg.inv(3.0 * np.array(TRIANGULAR)).T)
        for unit in UNITS:
            with self.subTest(unit=unit):
                areas = [resonance._area_from_the_positions(unit * sites) / unit**2 for sites in (places, two_layers, np.repeat(places, 2, axis=0))]
                np.testing.assert_allclose(areas, np.array([1.0, 0.5, 0.5]) * math.sqrt(0.75), rtol=1.0e-9)  # analytic: of a triangular cell
                spans = thermo_dynamics._periods_of_a_mesh(mesh / unit, 2) / unit
                self.assertAlmostEqual(abs(np.linalg.det(spans)) / (9.0 * math.sqrt(0.75)), 1.0, places=8)  # analytic: nine cells
                row = thermo_dynamics._periods_of_a_mesh(2.0 * math.pi * np.arange(5)[:, None] / (5.0 * unit), 1) / unit
                np.testing.assert_allclose(np.abs(row), [[5.0]], rtol=1.0e-8)

    def test_sensor_above_a_layer(self):
        """The rates of a sensor and of a nucleus from one run, and the thermal Hall effect of magnons, which has the same cell. Cells without area are refused."""
        rates, conductances = [], []
        cell, places = np.array([[math.sqrt(3.0), 0.0, 0.0], [0.5 * math.sqrt(3.0), 1.5, 0.0]]), np.array([[0.0, 0.0, 0.0], [0.5 * math.sqrt(3.0), 0.5, 0.0]])
        second = 0.15 * np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        bonds = [(0, 1, (0, 0), -np.eye(3)), (1, 0, (1, 0), -np.eye(3)), (1, 0, (0, 1), -np.eye(3))]
        bonds += [(k, k, step, (1.0 - 2.0 * k) * second) for k in (0, 1) for step in ((1, 0), (-1, 1), (0, -1))]
        for unit in UNITS:
            run = eq.exact_lehmann_dynamical_spin_correlations(square(3, 2, unit, second=0.4), [20.0], source_sites="all")
            found, _ = remarks_of(lambda: resonance.evaluate_defect_relaxometry_and_nmr_bridge(run, lattice_constant_angstrom=3.8 / unit))
            rates.append([float(np.ravel(found[key])[0]) for key in ("sensor_stray_field_t1_rate_per_s", "nmr_inv_t1_per_s")])
            graph = CrystalSpinGraph.from_unit_cell((unit * cell).tolist(), (unit * places).tolist(), bonds, shape=(1, 1))
            hall = eq.compute_magnon_thermal_hall(eq.LinearSpinWaveModel.from_spec(graph.to_spec(hz=0.2)), [20.0], nk=16)
            self.assertEqual(hall.band_chern_numbers, [1, -1])  # ref: a honeycomb ferromagnet with a Dzyaloshinskii-Moriya exchange, Phys. Rev. Lett. 117, 227201 (2016)
            conductances.append(float(hall.kappa_xy_over_T_over_kappa0[0]))
        self.assertGreater(np.min(rates), 0.0)
        np.testing.assert_allclose(rates, np.tile(rates[0], (len(UNITS), 1)), rtol=1.0e-9)
        np.testing.assert_allclose(conductances, conductances[0], rtol=1.0e-8)
        for unit in UNITS:
            with self.subTest("no area", unit=unit):
                for side in ([1.0, 0.5], [0.1, 0.7]):  # the second one and three times itself have an area of 3e-17
                    with self.assertRaisesRegex(ValueError, "near-zero cell area"):
                        resonance._reciprocal_basis_2d(unit * np.array(side), 3.0 * unit * np.array(side))
                with self.assertRaisesRegex(eq.SolverRefusalError, "zero-area"):
                    thermal_hall._reciprocal_2d_vectors(unit * np.array([[1.0, 0.5], [2.0, 1.0]]), "test")
                with self.assertRaisesRegex(eq.SolverRefusalError, "out-of-plane"):
                    thermal_hall._reciprocal_2d_vectors(unit * np.array([[1.0, 0.0, 0.01], [0.0, 1.0, 0.0]]), "test")

    def test_crystal_below_a_sensor(self):
        """
        A flat crystal that is 25 times as long as its period across the layers keeps its sites in their places. Two layers of uneven sites without periods
        have no known area, and the kernels for the wave vectors of a run are those of the pairs of its sites. Self-consistency: the same in each unit.
        """
        flat = CrystalSpinGraph.from_unit_cell(np.diag([1.0, 1.0, 1.2]).tolist(), [[0.0, 0.0, 0.0], [0.5, 0.5, 1.0]], [(0, 1, (0, 0, 0), 1.0)], shape=(30, 2, 1))
        sites, uneven = np.array(flat.site_positions), np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.3, 1.2, 0.5], [1.4, 1.0, 0.5], [2.9, 0.4, 0.0]])
        weights, layer = np.random.default_rng(3).normal(size=(3, 3, 6, 6)), np.array(list(np.ndindex(3, 2)), dtype=float)
        waves = 2.0 * math.pi * np.array(list(np.ndindex(3, 2))) / [3.0, 2.0]
        known = resonance._kernels_of_wave_vectors(waves, layer, range(6), weights)
        self.assertGreater(np.max(np.abs(known[0])), 0.1)
        for unit in UNITS:
            with self.subTest(unit=unit):
                lattice = thermo_dynamics._Lattice(len(sites), unit * np.diag([30.0, 2.0, 1.2]), (True,) * 3, positions=unit * sites)
                places, _ = resonance._sorted_for_the_plane(unit * sites, lattice)
                np.testing.assert_allclose(places / unit, sites, atol=1.0e-9)
                with self.assertRaisesRegex(ValueError, "in several layers, and its area is not known"):
                    resonance._area_of_a_site(thermo_dynamics._Lattice(5), unit * uneven, waves / unit, 2.0)
                kernels, missed = resonance._kernels_of_wave_vectors(waves / unit, unit * layer, range(6), weights)
                np.testing.assert_allclose(kernels, known[0], atol=1.0e-9 * np.max(np.abs(known[0])))
                self.assertAlmostEqual(missed, known[1], places=9)

    def test_periods_of_a_classical_lattice(self):
        """A lattice of classical spins with given periods has the spin waves of a ring. The periods count in any unit, also in one where they are tiny numbers."""
        ring_of_four, waves = [(k, (k + 1) % 4, -np.eye(3)) for k in range(4)], np.array([[0.7, 0.0, 0.0], [2.5, 0.0, 0.0]])
        own = flipped_spin([[1.0]], [[0.0]], [(0, 0, (1,), -1.0)], waves[:, :1], (4,))
        for unit in (*UNITS, 1.0e-15):
            with self.subTest(unit=unit):
                lattice = eq.ClassicalSpinLattice(num_sites=4, bonds=ring_of_four, site_positions=[[k * unit, 0.0, 0.0] for k in range(4)])
                model = eq.LinearSpinWaveModel.from_classical_lattice(lattice, periodic_vectors=[[4.0 * unit, 0.0, 0.0]])
                np.testing.assert_allclose(spin_waves(model, waves / unit)[0], own, atol=1.0e-9)

    def test_nucleus_between_two_distances(self):
        """
        Chain with the distances 1 and 1 + x in turn and a strong and a weak coupling. A nucleus in the middle of the short bond, or on a site with other
        couplings to its two neighbours, is not one at the long bond: 1 / T1 against own sums over the levels, as ratio to that of a nucleus which feels one site.
        Which other places fit nearly is said, as numbers with few digits give the same picture. Negative control: the mean over both kinds of places.
        """
        cells, strong, weak = 3, 1.5, 0.5
        chain = ref.SpinCluster(2 * cells, [(k, (k + 1) % (2 * cells), (weak if k % 2 else strong) * np.eye(3)) for k in range(2 * cells)])
        levels, states = chain.eigh()
        grid = {"nmr_isotope": "63Cu", "source_sites": "all", "eta_broadening_meV": 0.3, "t_max_meV_inv": 20.0, "dt_meV_inv": 0.02}
        weights = np.exp(-(levels - levels[0]) / (0.08617333262 * 20.0))  # definition: k_B in meV / K, at 20 K
        line = weights[:, None] * np.exp(-0.5 * ((levels[:, None] - levels) / 0.3) ** 2)

        def own(places):
            """Zero-frequency correlation of the field along x at the nuclei, each of which feels the sites `(site, coupling)`."""
            fields = [sum(a * chain.spin(k, 0) for k, a in place) for place in places]
            return float(np.mean([np.sum(line * np.abs(states.conj().T @ field @ states) ** 2) for field in fields]))

        for x, unit in ((0.04, 1.0), (0.02, 1.0e-10), (0.004, 3.8), (0.0, 1.0)):
            graph = CrystalSpinGraph.from_unit_cell([[(2.0 + x) * unit]], [[0.0], [unit]], [(0, 1, (0,), strong), (1, 0, (1,), weak)], shape=(cells,))
            rate = lambda bonds: eq.exact_lehmann_dynamical_spin_correlations(graph.to_spec(), [20.0], hyperfine_bonds=[([d * unit], a) for d, a in bonds], **grid).nmr_inv_t1_s_inv[0]
            following = lambda k, step: 2 * ((k + step) // 2 % cells) + (k + step) % 2
            for bonds, feels in (
                (((-0.5, 0.1), (0.5, 0.1)), lambda k: [(k, 0.1), (following(k, 1), 0.1)]),
                (((0.0, 0.1), (1.0, 0.08), (-1.0 - x, 0.01)), lambda k: [(k, 0.1), (following(k, 1), 0.08), (following(k, -1), 0.01)]),
            ):  # fmt: skip
                with self.subTest(x=x, unit=unit, bonds=bonds), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    kinds = [k for k in range(2 * cells) if k % 2 == 0 or not x]
                    self.assertAlmostEqual(rate(bonds) / rate([(0.0, 0.1)]) / (own([feels(k) for k in kinds]) / own([[(k, 0.1)] for k in range(2 * cells)])), 1.0, places=6)
                    told = [str(w.message) for w in seen if "hyperfine_bonds" in str(w.message)]
                    self.assertEqual(["and nearly, within" in text and "at 3 more" in text for text in told], [True] if x else [])
                    both = own([feels(k) for k in range(2 * cells)]) / own([feels(k) for k in range(0, 2 * cells, 2)])
                    self.assertGreater(abs(both - 1.0), 0.1)
        # a given source site whose neighbours are not where the bonds lead
        with self.assertWarnsRegex(UserWarning, "are up to 0.04 away from the ends of these bonds"):
            bent = CrystalSpinGraph.from_unit_cell([[2.04]], [[0.0], [1.0]], [(0, 1, (0,), strong), (1, 0, (1,), weak)], shape=(cells,)).to_spec()
            second = [k for k, place in enumerate(bent.site_positions) if abs(place[0] - 1.0) < 1.0e-9]
            eq.exact_lehmann_dynamical_spin_correlations(bent, [20.0], hyperfine_bonds=[([0.0], 0.1), ([1.0], 0.08), ([-1.04], 0.01)], **{**grid, "source_sites": second})

    def test_digits_of_a_nucleus(self):
        """
        How many places a nucleus between two sites has if all numbers are rounded: all four of a honeycomb lattice in nm, also with three decimals, which is
        said. Negative control: distances of 1 and 1.01, or of 3.0 and 3.1, are two kinds of places although the numbers have few digits.
        """
        cells = np.array([[i, j] for i in range(2) for j in range(2)]) @ np.array([[1.0, 0.0], [0.5, S3 / 2]])
        honeycomb = 0.345 * np.array([x + k * np.array([0.5, 0.5 / S3]) for x in cells for k in range(2)])  # nm
        half, pairs = 0.345 * np.array([0.25, 0.25 / S3]), lambda short, long: np.array([[k // 2 * (short + long) + k % 2 * short] for k in range(6)])
        for name, sites, end, digits, number, told in (
            ("honeycomb", honeycomb, half, 3, 4, "only within 0.0014, which their last digits can explain"), ("honeycomb", honeycomb, half, 4, 4, None),
            ("honeycomb", honeycomb, half, 9, 4, None), ("periods in full", honeycomb, half, 3, 4, "last digits can explain"), ("1 and 1.01", pairs(1.0, 1.01), [0.5], 9, 3, "at 2 more"), ("3.0 and 3.1", pairs(3.0, 3.1), [1.5], 9, 3, "at 2 more"),
            ("1 and 1", pairs(1.0, 1.0), [0.5], 9, 5, None), ("1 and 1.00512345", pairs(1.0, 1.00512345), [0.5], 9, 3, "at 2 more"),
        ):  # fmt: skip
            for unit in (1.0, 1.0e-9):
                with self.subTest(name, digits=digits, unit=unit), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    bonds = [(unit * np.round(sign * np.array(end), digits), 0.1) for sign in (-1.0, 1.0)]
                    periods = list(2.0 * 0.345 * unit * np.array([[1.0, 0.0], [0.5, S3 / 2]])) if name == "periods in full" else []
                    found = thermo_dynamics._resolve_hyperfine_site_clusters(unit * np.round(sites, digits), [0], len(sites), bonds, periods)
                    self.assertEqual(len(found), number)
                    texts = [str(w.message).replace(f"{0.0014 * unit:.2g},", "0.0014,") for w in seen]
                    self.assertEqual([told in text for text in texts], [True] if told else [])
        with self.assertWarnsRegex(UserWarning, "fit at 2 places of this lattice, and nearly, within 0.1, at 2 more"):  # the worst bond counts, not the last one
            bonds = [([x], 0.1) for x in (-1.5, 1.5, 4.6)]
            self.assertEqual(len(thermo_dynamics._resolve_hyperfine_site_clusters(pairs(3.0, 3.1), [0], 6, bonds, [])), 2)
        chain, onsite = np.array([[0.0], [1.0], [2.0], [3.004]]), [([0.0], 0.3), ([1.0], 0.1), ([-1.0], 0.1)]  # definition: an input
        for source, bonds, felt in ((2, onsite[1:], {1, 3}), (3, onsite, {2, 3})):  # a source that was asked for may fit less well than others, up to 1 %
            with self.subTest("given source", source=source), warnings.catch_warnings():
                warnings.simplefilter("error")
                found = thermo_dynamics._resolve_hyperfine_site_clusters(chain, [source], 4, bonds, [], explicit_source_sites=True)
                self.assertEqual([{k for k, _ in one} for one in found], [felt])

    def test_plain_lists_of_positions(self):
        """Positions as a plain list of numbers are a chain, also in the description of the result. Self-consistency: as rows with one number."""
        for family, lists in (
            ("custom_spin_lattice", {"custom_bonds": [(0, 1, 1.0), (1, 2, 0.5), (2, 3, 1.0)]}),
            ("tj_lattice", {"custom_hoppings": [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)], "custom_bonds": [(0, 1, 0.4), (1, 2, 0.4), (2, 3, 0.4)], "n_up": 1, "n_down": 1}),
        ):  # fmt: skip
            flat, rows = (eq.run_experiment(SpinModelSpec(family, n_sites=4, site_positions=places, **lists), solver="ed") for places in ([0.0, 1.0, 2.0, 3.0], [[0.0], [1.0], [2.0], [3.0]]))
            with self.subTest(family):
                self.assertEqual(flat["spec"]["site_positions"], rows["spec"]["site_positions"])
                self.assertEqual(flat["observables"]["energy"], rows["observables"]["energy"])

    def test_staggered_moments_of_electrons(self):
        """
        The structure factor at (pi, pi) of a t-J ladder from a list of bonds, against the ground state of own matrices: the sign of a site follows from its
        place, in any unit of length and for any distance of the rungs, also for another order of the sites and if the exchange runs along the diagonals as well,
        or along them and not along the rungs. That of a ring follows from its exchange, also without two opposite sites. There is none for triangles and for a
        list without places. Negative control: the uniform moment is zero, and that at (pi, 0) is another one.
        """
        legs, rungs, diagonals, others = [(0, 2), (2, 4), (1, 3), (3, 5)], [(0, 1), (2, 3), (4, 5)], [(0, 3), (2, 5)], [(1, 2), (3, 4)]
        signs, hops = (1, -1, -1, 1, 1, -1), {**dict.fromkeys(legs, 1.0), **dict.fromkeys(rungs, 0.8)}  # analytic: (-1)^(x + y) of the sites 2 x + y
        solve = lambda hops, exchange, pairs=2, **options: TJLatticeModel(
            custom_hop_bonds=[(*b, t) for b, t in hops.items()], custom_exchange_bonds=[(*b, j) for b, j in exchange.items()], n_up=pairs, n_down=pairs, **options
        )  # fmt: skip
        for crossed, pairs, across in (
            ("no diagonals", 2, dict.fromkeys(rungs, 0.3)), ("one diagonal", 2, {**dict.fromkeys(rungs, 0.3), **dict.fromkeys(diagonals, 0.1)}),
            ("no rungs", 1, dict.fromkeys(diagonals + others, 0.1)),
        ):  # fmt: skip
            exchange = {**dict.fromkeys(legs, 0.4), **across}
            terms = Electrons(6, hops, exchange, {}, np.zeros(6), np.zeros((6, 3))).terms()
            fock = ref.FockModel(12, terms, lambda b: all(b[k] + b[k + 1] < 2 for k in range(0, 12, 2)) and sum(b) == 2 * pairs)
            levels, states = fock.eigh()
            self.assertGreater(levels[1] - levels[0], 1.0e-3)  # one state, so a singlet
            moments = [fock.operator(ref.fermion_spin(2 * k, 2 * k + 1, 2)) for k in range(6)]
            factor = lambda signs: 3.0 * np.linalg.norm(sum(s * m for s, m in zip(signs, moments)) @ states[:, 0]) ** 2 / 6
            self.assertLess(factor([1] * 6), 1.0e-12)
            self.assertGreater(abs(factor([1, 1, -1, -1, 1, 1]) - factor(signs)), 0.03)
            for unit, height in itertools.product((1.0, 2.0, 3.8, 1.0e-10, 1.0e7), (1.0, 2.0, 0.87)):
                model = solve(hops, exchange, pairs, site_positions=[[k // 2 * unit, k % 2 * height * unit] for k in range(6)])
                with self.subTest(crossed=crossed, unit=unit, height=height):
                    found = model.exact_sector_ed()
                    self.assertAlmostEqual(found["energy"], levels[0], places=9)
                    self.assertAlmostEqual(found["staggered_afm_structure_factor"], factor(signs), places=8)
                    other = model.permuted_sites([3, 0, 5, 2, 1, 4]).exact_sector_ed()
                    self.assertAlmostEqual(other["staggered_afm_structure_factor"], factor(signs), places=8)
            shifted = 0.02 * np.array([[0, 1], [1, 0], [-1, 1], [0, -1], [1, 1], [-1, 0]])
            uneven, relaxed = ([[(0.0, 1.0, gap)[k // 2], k % 2] for k in range(6)] for gap in (3.0, 2.0))
            found = [solve(hops, exchange, pairs, site_positions=x).exact_sector_ed()["staggered_afm_structure_factor"] for x in (uneven, np.array(relaxed) + shifted)]
            self.assertAlmostEqual(found[1], factor(signs), places=8)
            if crossed == "no diagonals":  # the exchange tells the sublattices if some rows are further apart, and a bond without a strength says nothing
                self.assertAlmostEqual(found[0], factor(signs), places=8)
                zeros = solve(hops, {**exchange, **dict.fromkeys(diagonals, 0.0)}, pairs, site_positions=uneven).exact_sector_ed()
                self.assertAlmostEqual(zeros["staggered_afm_structure_factor"], factor(signs), places=8)
            elif crossed == "one diagonal":  # odd rings: a longer bond, or a row that the list leaves out?
                self.assertIsNone(found[0])
            self.assertIsNone(solve(hops, exchange).exact_sector_ed()["staggered_afm_structure_factor"])
        corners = [[math.cos(k * math.pi / 3.0), math.sin(k * math.pi / 3.0)] for k in range(6)]
        ring = {"custom_hoppings": [(k, (k + 1) % 6, 1.0) for k in range(6)], "custom_bonds": [(k, (k + 1) % 6, 0.4) for k in range(6)], "site_positions": corners}
        cut = SpinModelSpec("tj_lattice", vacancy_sites=(1, 4), n_sites=6, n_up=2, n_down=2, **ring)  # two pairs of sites without a hole: two singlets
        found = eq.run_experiment(cut, solver="ed", compute_gap=False)
        self.assertAlmostEqual(found["observables"]["energy"], -0.8, places=8)  # analytic: -J for each of them, with the density term
        self.assertAlmostEqual(found["observables"]["staggered_afm_structure_factor"], 1.5, places=8)  # analytic: 3 / 4 for each site and each of its neighbours
        triangle = {(0, 1): 1.0, (1, 2): 1.0, (0, 2): 1.0, (1, 3): 1.0, (2, 3): 1.0}
        places = [[0.0, 0.0], [1.0, 0.0], [0.5, 0.75**0.5], [1.5, 0.75**0.5]]
        self.assertIsNone(solve(triangle, triangle, site_positions=places).exact_sector_ed()["staggered_afm_structure_factor"])
        places, along = [[0.0, 0.0], [1.0, 0.3], [1.9, 0.1], [2.6, 0.9]], {(0, 1): 1.0, (1, 2): 1.0, (2, 3): 1.0}  # no rows: only the exchange can tell
        found = solve(along, {(0, 2): 0.4, (1, 2): 0.4, (1, 3): 0.4}, 1, site_positions=places).exact_sector_ed()
        by_the_exchange, by_the_hoppings = (np.array(s) @ found["spin_corr_matrix"] @ np.array(s) / 4 for s in ([1, 1, -1, -1], [1, -1, 1, -1]))
        self.assertAlmostEqual(found["staggered_afm_structure_factor"], by_the_exchange, places=9)
        self.assertGreater(abs(by_the_exchange - by_the_hoppings), 0.1)
        two_pairs, three, odd = {(0, 1): 0.4, (2, 3): 0.4}, {(0, 1): 0.4, (1, 2): 0.4}, {(0, 1): 0.3, (1, 2): 0.3, (0, 2): 0.3, (2, 3): 0.3}
        for exchange, at in ((two_pairs, places), (three, places), (odd, [[0.2, 0.6], [1.4, 0.2], [1.9, 1.0], [0.8, 1.5]])):  # not joined; an odd ring, and nearly one site in each row
            self.assertIsNone(solve(along, exchange, 1, site_positions=at).exact_sector_ed()["staggered_afm_structure_factor"])
        on_a_slope = (np.array([[k // 2, k % 2] for k in range(6)]) @ [[0.8, 0.6], [-0.6, 0.8]]).tolist()
        mixed = dict.fromkeys(legs + rungs + diagonals, 0.3)
        for places in (on_a_slope, [[0.0, 0.0]] * 6):  # no rows along the axes, no distance at all, and an exchange with odd rings
            self.assertIsNone(solve(hops, mixed, site_positions=places).exact_sector_ed()["staggered_afm_structure_factor"])

    def test_wave_vectors_of_long_units(self):
        """
        Wave vectors are compared by the phases that they give the sites. In a unit of 1e7 sites q and -q, and q and zero, were taken for the same: chi'' of the
        solver with symmetries of a ring with a DM vector, against the sum over all levels, and the susceptibility at q = 0, which is there for a wave vector of
        the reciprocal lattice and not for another one. q and q + 2 pi are not the same for sites at 0 and 0.37: the detailed balance did not hold then.
        """
        rows = [[0.0, 0.3, 0.0], [-0.3, 0.0, 0.0], [0.0, 0.0, 0.0]]  # definition: a DM vector of 0.3 along z
        bonds, grid = [(k, (k + 1) % 6, np.eye(3) + np.array(rows)) for k in range(6)], {"omegas_meV": np.linspace(-4.0, 4.0, 41), "eta_broadening_meV": 0.5}
        for unit in (1.0, 1.0e7, 1.0e-10):
            spec = CrystalSpinGraph(6, bonds, site_positions=[[k * unit] for k in range(6)]).to_spec(metadata={"periodic_vectors": [[6.0 * unit]]})
            waves = lambda *q: [[x / unit] for x in q]
            own = eq.exact_lehmann_dynamical_spin_correlations(spec, [20.0], q_vectors=waves(math.pi / 3.0, 0.35), source_sites="all", **grid)
            found = SymmetryReducedSolver(spec).solve_dynamical_correlations([20.0], q_vectors=waves(math.pi / 3.0, 0.35), **grid)
            with self.subTest(unit=unit):
                np.testing.assert_allclose(found.chi_imag_tensor, own.chi_imag_tensor, atol=1.0e-6 * np.max(np.abs(own.chi_imag_tensor)))
                back = eq.exact_lehmann_dynamical_spin_correlations(spec, [20.0], q_vectors=waves(-math.pi / 3.0, -0.35), source_sites="all", **grid)
                self.assertGreater(np.max(np.abs(back.chi_imag_tensor - own.chi_imag_tensor)), 0.1 * np.max(np.abs(own.chi_imag_tensor)))
                at = lambda q: eq.exact_lehmann_dynamical_spin_correlations(spec, [20.0], q_vectors=waves(q), source_sites="all", **grid)
                for run in (own, found, at(0.35)):
                    self.assertTrue(np.all(np.isnan(run.chi_kubo_sum_rule_emu_per_mol)))
                np.testing.assert_allclose(at(2.0 * math.pi).chi_kubo_sum_rule_emu_per_mol, at(0.0).chi_kubo_sum_rule_emu_per_mol, rtol=1.0e-9)
                self.assertTrue(np.all(at(0.0).chi_kubo_sum_rule_emu_per_mol > 0.0))
        pairs, errors = CrystalSpinGraph.from_unit_cell([[1.0]], [[0.0], [0.37]], [(0, 1, (0,), np.eye(3) + np.array(rows)), (1, 0, (1,), 0.6)], shape=(3,)), []
        for unit in (1.0, 3.8):
            spec = pairs.to_spec(site_positions=[[x * unit for x in row] for row in pairs.to_spec().site_positions], metadata={"periodic_vectors": [[3.0 * unit]]})
            waves = [[q / unit] for q in (math.pi, -math.pi, 2.0 * math.pi, 2.0 * math.pi / 3.0, 8.0 * math.pi / 3.0, 0.4)]
            run = eq.exact_lehmann_dynamical_spin_correlations(spec, [20.0], q_vectors=waves, source_sites="all", **grid)
            errors.append([run.detailed_balance_max_rel_error, run.tensor_kms_antisym_error])
        np.testing.assert_allclose(errors, np.full((2, 2), errors[0][0]), rtol=1.0e-6)
        self.assertLess(np.max(errors), 1.0e-2)

    def test_many_wave_vectors(self):
        """
        Which wave vector of a long list is -q, against a table of all pairs of phases. The memory grows with the number of wave vectors, not with its square.
        Negative control: that table would be larger than the limit, and some wave vectors have no partner.
        """
        sites, number = np.array([[0.3, 0.1], [1.3, 0.1], [0.3, 1.1], [2.3, 1.1]]), 40  # the phases count from site to site, not from the origin
        for unit in (1.0, 1.0e-10):
            mesh = 2.0 * math.pi * np.array(list(itertools.product(range(-10, number - 10), repeat=2))) / number / unit
            waves = np.vstack((mesh, mesh[:50] + [0.01 / unit, 0.0]))[np.random.default_rng(3).permutation(len(mesh) + 50)]
            tracemalloc.start()
            try:
                partner = thermo_dynamics._same_for_the_cluster(waves, -waves, unit * sites)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            with self.subTest(unit=unit):
                self.assertLess(peak, 0.2 * 8 * len(waves) ** 2)  # definition: 8 bytes for each pair
                phases = np.exp(1.0j * (waves @ (unit * (sites - sites[0])).T))
                same = np.all(np.abs(phases[:, None] * phases[None] - 1.0) < 1.0e-9, axis=2)  # of q and q' = -q
                np.testing.assert_array_equal(partner >= 0, np.any(same, axis=1))
                self.assertTrue(np.all(same[np.flatnonzero(partner >= 0), partner[partner >= 0]]))
                self.assertEqual(np.count_nonzero(partner < 0), 50)
        alike = np.array([[-2.5], [0.5]])  # analytic: cos(q + 1) is the same, by which the rows are sorted, but not the phases exp(i q)
        for waves, right in ((alike, [1]), (alike[:1], [-1])):
            self.assertEqual(thermo_dynamics._same_for_the_cluster(waves, alike[1:], np.array([[0.0], [1.0]])).tolist(), right)

    def test_places_with_few_digits(self):
        """
        The sites at the ends of the bonds of a nucleus are found if positions, bonds and periods have three digits after the point, in units of the cell. Against
        own search for the nearest site. Negative control: the middle between two sites is no site, and bonds in a much smaller unit do not lead all to one site.
        And 1 / T1 of a nucleus in a ring of a honeycomb lattice.
        """
        high = 0.75**0.5
        lattices = (
            ("honeycomb", TRIANGULAR, [[0.0, 0.0], [0.5, high / 3.0]], (2, 2)), ("triangular", TRIANGULAR, [[0.0, 0.0]], (3, 3)),
            ("kagome", TRIANGULAR, [[0.0, 0.0], [0.5, 0.0], [0.25, 0.5 * high]], (2, 2)),
            ("pyrochlore", 0.5 * (1.0 - np.eye(3)), [[0.0, 0.0, 0.0], [0.0, 0.25, 0.25], [0.25, 0.0, 0.25], [0.25, 0.25, 0.0]], (2, 2, 1)),
        )  # fmt: skip
        for (name, cell, basis, shape), unit in itertools.product(lattices, (1.0, 1.0e-10)):
            cell, few = np.array(cell), lambda x: unit * np.round(x, 3)
            sites = np.array([np.array(n) @ cell + place for n in np.ndindex(*shape) for place in np.array(basis)])
            periods, copies = np.array(shape)[:, None] * cell, np.array(list(itertools.product((-1, 0, 1), repeat=len(cell))))
            step = lambda i, j: min((sites[j] - sites[i] + m @ periods for m in copies), key=np.linalg.norm)
            find = lambda bonds: thermo_dynamics._resolve_hyperfine_site_clusters(few(sites), [0], len(sites), bonds, [few(v) for v in periods])
            with self.subTest(name, unit=unit):
                found = find([(few(step(0, k)), 0.1 * (k + 1)) for k in range(len(sites))])
                self.assertEqual([[(k, round(float(a[0, 0]), 9)) for k, a in nucleus] for nucleus in found], [[(k, round(0.1 * (k + 1), 9)) for k in range(len(sites))]])
                near = min((step(0, k) for k in range(1, len(sites))), key=np.linalg.norm)
                with self.assertRaisesRegex(ValueError, "No place in this lattice has a site at the end of each"):
                    find([(0.0 * near, 0.1), (few(0.5 * near), 0.1)])
                with self.assertRaisesRegex(ValueError, "lead to different places that are closer than"):
                    find([(-1.0e-10 * few(near), 0.1), (1.0e-10 * few(near), 0.1)])  # in metres, and the sites in angstrom
        graph = bond_steps.unit_cells(TRIANGULAR, [[0.0, 0.0], [0.5, high / 3.0]], [(0, 1, (0, 0), 1.0), (1, 0, (1, 0), 1.0), (1, 0, (0, 1), 1.0)], (2, 2))
        corners = np.array([[math.cos(x), math.sin(x)] for x in math.pi / 6.0 + np.arange(6) * math.pi / 3.0]) / 3.0**0.5
        rate = lambda ends: eq.exact_lehmann_dynamical_spin_correlations(
            graph.to_spec(), [20.0], nmr_isotope="63Cu", hyperfine_bonds=[(end.tolist(), 0.1) for end in ends], source_sites="all"
        ).nmr_inv_t1_s_inv[0]  # fmt: skip
        self.assertAlmostEqual(rate(np.round(corners, 4)) / rate(corners), 1.0, places=9)

    def test_rotations_of_a_lattice(self):
        """A quarter turn and a mirror line of a square, and a step along a periodic lattice, are found from the places of the sites in any unit of length."""
        corners, turned = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]), [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # analytic: by 90 degrees
        grid = np.array(list(np.ndindex(3, 3)), dtype=float)
        for unit in (*UNITS, 3.8):
            found = lambda sites, order, cell=None, cells=(): _estimate_spatial_orthogonal_matrix(unit * sites, order, None if cell is None else unit * cell, cells)
            with self.subTest(unit=unit):
                for (matrix, mirrored), wanted in (
                    (found(corners, (1, 2, 3, 0)), turned), (found(corners, (1, 0, 3, 2)), np.diag([-1.0, 1.0, 1.0])),
                    (found(grid, tuple(np.roll(np.arange(9), 3)), np.eye(2), (3, 3)), np.eye(3)),
                    (found(grid, tuple(np.roll(np.arange(9).reshape(3, 3), (1, 1), (0, 1)).ravel()), np.eye(2), (3, 3)), np.eye(3)),
                ):  # fmt: skip
                    np.testing.assert_allclose(matrix, wanted, atol=1.0e-9)
                    self.assertEqual(mirrored, bool(np.linalg.det(wanted) < 0.0))
                self.assertEqual(found(0.0 * corners, (1, 0, 3, 2)), (None, False))


if __name__ == "__main__":
    unittest.main()
