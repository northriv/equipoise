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

import math
import os
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import equipoise as eq  # noqa: E402
from equipoise import CrystalSpinGraph, SpinModelSpec, resonance, rixs_raman, thermal_hall, thermo_dynamics  # noqa: E402
from equipoise.sse_qmc import continue_sse_dynamical_structure_factor, run_sse_thermodynamics  # noqa: E402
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
                with self.assertRaisesRegex(ValueError, "near-zero cell area"):
                    resonance._reciprocal_basis_2d(unit * np.array([1.0, 0.5]), unit * np.array([2.0, 1.0]))
                with self.assertRaisesRegex(eq.SolverRefusalError, "zero-area"):
                    thermal_hall._reciprocal_2d_vectors(unit * np.array([[1.0, 0.5], [2.0, 1.0]]), "test")
                with self.assertRaisesRegex(eq.SolverRefusalError, "out-of-plane"):
                    thermal_hall._reciprocal_2d_vectors(unit * np.array([[1.0, 0.0, 0.01], [0.0, 1.0, 0.0]]), "test")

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
