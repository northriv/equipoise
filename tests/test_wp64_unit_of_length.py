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
import math
import os
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import equipoise as eq  # noqa: E402
from equipoise import CrystalSpinGraph, SpinModelSpec, resonance, rixs_raman, thermal_hall, thermo_dynamics  # noqa: E402
from equipoise.tj_model import TJLatticeModel  # noqa: E402
from equipoise.sse_qmc import continue_sse_dynamical_structure_factor, run_sse_thermodynamics  # noqa: E402
import test_wp64_bond_steps as bond_steps  # noqa: E402
from test_wp64_bond_steps import TRIANGULAR, flipped_spin, spin_waves  # noqa: E402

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
                for a, b in ((2, 2), (3, 2), (1, 4), (1, 1)):
                    pair = thermo_dynamics._lookup_ti_spacetime_corr(run, unit * sites, lattice, {0: 0}, a, b, is_ti=True)
                    self.assertEqual(pair is not None, kinds[b] == 0)
                    if pair is not None:  # analytic: the site as far from site 0 as `a` from `b`
                        self.assertEqual(pair[0, 0, 0, 0], 1.0 + (a - b) % 6)
                self.assertEqual([thermo_dynamics._sites_are_alike(unit * x, y) for x, y in ((sites, lattice), (sites[::2], alone))], [False, True])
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

    def test_staggered_moments_of_electrons(self):
        """The structure factor at (pi, pi) of a t-J lattice from a list is that of sites with whole numbers, and there is none for other positions."""
        hops = {"custom_hoppings": [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)], "J": 0.4}
        for unit, known in ((1.0, True), (1.0e-10, False), (0.3, False)):
            spec = SpinModelSpec("tj_lattice", n_sites=4, n_up=1, n_down=1, site_positions=[[k * unit, 0.0] for k in range(4)], **hops)
            with self.subTest(unit=unit), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                found = eq.run_experiment(spec, solver="ed", compute_gap=False)["observables"].get("staggered_afm_structure_factor")
                self.assertEqual(found is not None, known)


if __name__ == "__main__":
    unittest.main()
