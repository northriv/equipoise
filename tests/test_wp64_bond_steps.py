# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Bonds that leave a small cluster on one side and come back on the other one (WP64).

Every bond of a crystal has its own step. In a small cluster several bonds lead from a site to the same other one, and a long bond leads to a copy of
a site that is not the nearest one. Spin waves, Raman operators and the spin stiffness of the Monte Carlo need the steps, not only the two sites. The
references are sums over the bonds of the endless crystal, written out here, and own diagonalizations.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import os
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise import SpinModelSpec  # noqa: E402
from equipoise.abinitio import AbInitioMaterialModel, CrystalSite, CrystalStructure, ExchangeBond3D  # noqa: E402
from equipoise.lattice_graph import CrystalSpinGraph, FermionGraphModel  # noqa: E402
from equipoise.plateaus import FrustratedSpin2DModel  # noqa: E402

S3 = math.sqrt(3.0)
TRIANGULAR = [[1.0, 0.0], [0.5, 0.5 * S3]]
NEXT = [(0, 0, (1, 0)), (0, 0, (0, 1)), (0, 0, (1, -1))]  # definition: the three directions of the neighbours on the triangular lattice
SECOND = [(0, 0, (1, 1)), (0, 0, (2, -1)), (0, 0, (1, -2))]  # definition: those of the second neighbours, at a distance of sqrt(3)
# definition: the Shastry-Sutherland lattice, four sites of a square lattice in each cell, and a dimer across every second square
SQUARE_SITES = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
SQUARE = [(0, 1, (0, 0)), (1, 0, (1, 0)), (2, 3, (0, 0)), (3, 2, (1, 0)), (0, 2, (0, 0)), (2, 0, (0, 1)), (1, 3, (0, 0)), (3, 1, (0, 1))]
DIMERS = [(0, 3, (0, 0)), (1, 2, (1, -1))]


def with_coupling(bonds, j):
    return [(a, b, shift, j) for a, b, shift in bonds]


def magnons(cell, places, bonds, waves, shape):
    """
    Spin-wave energies [meV] of a ferromagnet of spins 1/2 at each wave vector, for a magnetic cell of `shape` unit cells. They are the eigenvalues of
    J(k) - J(0) at the wave vectors k that differ by reciprocal vectors of the large cell, with a row for every site of the unit cell. A bond
    `(a, b, shift, (J, D))` is J S_a . S_b + D (S_a x S_b)_z: one flipped spin on its way along the bond has the amplitude (J + i D) / 2.
    """
    cell, places = np.array(cell, dtype=float), np.array(places, dtype=float)
    back, out = 2.0 * np.pi * np.linalg.inv(cell).T, []
    for q in np.atleast_2d(waves):
        energies = []
        for m in np.ndindex(*shape):
            k, matrix = q + np.divide(m, shape) @ back, np.zeros((len(places),) * 2, dtype=complex)
            for a, b, shift, coupling in bonds:
                j, d = coupling if isinstance(coupling, tuple) else (coupling, 0.0)
                phase = np.exp(1j * k @ (np.array(shift, dtype=float) @ cell + places[b] - places[a]))
                matrix[a, b] += 0.5 * (j - 1j * d) * phase
                matrix[b, a] += 0.5 * (j + 1j * d) * np.conj(phase)
                matrix[a, a] -= 0.5 * j
                matrix[b, b] -= 0.5 * j
            energies.extend(np.linalg.eigvalsh(matrix))
        out.append(sorted(energies))
    return np.array(out)


def spin_waves(source, waves):
    """The energies of the package for moments along z, and its warnings."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        model = source if isinstance(source, eq.LinearSpinWaveModel) else eq.LinearSpinWaveModel.from_spec(source)
        waves = np.atleast_2d(np.asarray(waves, dtype=float))
        found = model.solve_spectrum(
            np.pad(waves, ((0, 0), (0, 3 - waves.shape[1]))), spin_dirs=np.tile([0.0, 0.0, 1.0], (model.num_sublattices, 1))
        )
    return np.sort(found["omegas_meV"], axis=1), [str(w.message) for w in seen] + list(found["warnings"])


def unit_cells(cell, places, bonds, shape):
    """A periodic lattice of the package from its unit cell."""
    tensors = []
    for a, b, shift, coupling in bonds:
        j, d = coupling if isinstance(coupling, tuple) else (coupling, 0.0)
        tensors.append((a, b, shift, j * np.eye(3) + d * np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])))
    return CrystalSpinGraph.from_unit_cell(cell, places, tensors, shape=shape, bc="periodic")


class TestSpinWaves(unittest.TestCase):
    """`LinearSpinWaveModel` for magnetic cells that are small compared with the bonds."""

    WAVES = [[0.3, 0.2], [1.0, 0.4], [2.3, -0.7]]

    def test_lattices_from_a_unit_cell(self):
        """
        Chains with bonds to the second and third neighbour and layers with long bonds, for cells from one site on. Negative control: the same bonds
        between nearest copies give other energies, by a fifth of the width of the band or more.
        """
        chain = [(0, 0, (1,), -1.0), (0, 0, (2,), -0.3), (0, 0, (3,), -0.2)]
        far = with_coupling(NEXT, -1.0) + with_coupling([(0, 0, (2, 0)), (0, 0, (0, 2)), (0, 0, (2, -2))], -0.3)
        twisted = with_coupling(NEXT, (-1.0, 0.4)) + with_coupling(SECOND, (-0.3, -0.2))
        honeycomb = ([[S3, 0.0], [0.5 * S3, 1.5]], [[0.0, 0.0], [0.0, 1.0]])
        two_kinds = with_coupling([(0, 1, (0, 0)), (0, 1, (0, -1)), (0, 1, (1, -1))], -1.0) + with_coupling([*NEXT, *((1, 1, s) for _, _, s in NEXT)], -0.3)
        for name, cell, places, bonds, shapes in (
            ("chain", [[1.0]], [[0.0]], chain, [(1,), (2,), (3,), (4,), (7,)]),
            ("triangular", TRIANGULAR, [[0.0, 0.0]], far, [(1, 1), (2, 2), (2, 1), (3, 3), (5, 5)]),
            ("with a DM exchange", TRIANGULAR, [[0.0, 0.0]], twisted, [(1, 1), (2, 2), (3, 2), (4, 4)]),
            ("honeycomb", *honeycomb, two_kinds, [(1, 1), (2, 1), (2, 2)]),
        ):
            waves = np.array(self.WAVES)[:, : len(cell)]
            for shape in shapes:
                with self.subTest(name, shape=shape):
                    found, told = spin_waves(unit_cells(cell, places, bonds, shape).to_spec(), waves)
                    np.testing.assert_allclose(found, magnons(cell, places, bonds, waves, shape), atol=1.0e-9)
                    self.assertEqual(told, [])
        # The steps that the nearest copies would have on the chain with a cell of three sites: 1, -1 and 0
        nearest = [(0, 0, (1,), -1.3)]
        right, other = (magnons([[1.0]], [[0.0]], bonds, [[0.3], [1.0]], (3,)) for bonds in (chain, nearest))
        self.assertGreater(np.max(np.abs(right - other)), 0.2 * np.max(right))

    def test_models(self):
        """The same for the models of the package that have bonds to second neighbours, or dimers across squares."""
        second = dict(family="triangular_2d", J=-1.0, J_prime=-0.3)
        for given, cell, places, bonds, shapes in (
            (second, TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, -1.0) + with_coupling(SECOND, -0.3), [(2, 2), (3, 2), (2, 4), (3, 3), (5, 5)]),
            (
                dict(family="shastry_sutherland_2d", J=-1.0, J_prime=-0.4),
                [[2.0, 0.0], [0.0, 2.0]], SQUARE_SITES, with_coupling(DIMERS, -1.0) + with_coupling(SQUARE, -0.4), [(1, 1), (2, 1), (1, 2), (2, 2)],
            ),
        ):
            for shape in shapes:
                with self.subTest(given["family"], shape=shape):
                    found, told = spin_waves(SpinModelSpec(l1=shape[0], l2=shape[1], bc_x="periodic", bc_y="periodic", **given), self.WAVES)
                    np.testing.assert_allclose(found, magnons(cell, places, bonds, self.WAVES, shape), atol=1.0e-9)
                    self.assertEqual(told, [])

    def test_dm_exchange_on_two_cells(self):
        """
        Where two bonds with opposite DM exchange join the same two sites, the DM exchange still moves the spin waves: a cluster of two cells has energies
        of the cluster of six cells. Negative control: without the DM exchange it has not.
        """
        def energies(l1, l2, strength):
            return spin_waves(SpinModelSpec("triangular_2d", l1=l1, l2=l2, bc_x="periodic", bc_y="periodic", J=-1.0, Dm=(0.0, 0.0, strength)), self.WAVES)

        large, _ = energies(6, 6, 0.4)
        for strength, right in ((0.4, True), (0.0, False)):
            for shape in ((2, 2), (3, 2), (2, 3)):
                found, told = energies(*shape, strength)
                away = np.array([[np.min(np.abs(row - e)) for e in few] for row, few in zip(large, found)])
                self.assertEqual(bool(np.max(away) < 1.0e-9), right, (strength, shape))
                self.assertEqual(told, [])

    def test_crystals_of_a_material(self):
        """`AbInitioMaterialModel.to_lswt`, also for a unit cell with one atom (all energies were 0) and for cells that are not orthogonal."""
        hexagonal, cubic = [[3.0, 0.0, 0.0], [-1.5, 1.5 * S3, 0.0], [0.0, 0.0, 6.0]], (4.0 * np.eye(3)).tolist()
        layer = with_coupling([(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (1, 1, 0))], -1.0)
        honeycomb = with_coupling([(0, 1, (0, 0, 0)), (0, 1, (-1, 0, 0)), (0, 1, (0, 1, 0))], -1.0)
        second = with_coupling([(a, a, s) for a in (0, 1) for s in ((1, 0, 0), (0, 1, 0), (1, 1, 0))], -0.2)
        waves = np.array([[0.3, 0.1, 0.2], [0.8, 0.4, 0.0], [0.2, 0.9, 0.5]])
        for name, cell, fractions, bonds in (
            ("cubic", cubic, [[0.0] * 3], with_coupling([(0, 0, tuple(s)) for s in np.eye(3, dtype=int).tolist()], -1.0)),
            ("hexagonal", hexagonal, [[0.0] * 3], layer),
            ("honeycomb", hexagonal, [[1.0 / 3.0, 2.0 / 3.0, 0.0], [2.0 / 3.0, 1.0 / 3.0, 0.0]], honeycomb + second),
        ):
            places = np.array(fractions) @ np.array(cell)
            sites = [CrystalSite(i, f"Cu{i}", "Cu", np.array(f), x, is_magnetic=True) for i, (f, x) in enumerate(zip(fractions, places))]
            exchange = [ExchangeBond3D(a, b, shift, j * np.eye(3)) for a, b, shift, j in bonds]
            material = AbInitioMaterialModel(name, CrystalStructure(np.array(cell), sites), exchange_bonds=exchange)
            for shape in ((1, 1, 1), (2, 2, 1), (3, 1, 1)):
                with self.subTest(name, shape=shape):
                    right, model = magnons(cell, places, bonds, waves, shape), material.to_lswt(supercell=shape)
                    self.assertGreater(np.min(right[:, -1]), 0.5)
                    np.testing.assert_allclose(spin_waves(model, waves)[0], right, atol=1.0e-9)
                    np.testing.assert_allclose(model.lattice_vectors, np.array(shape)[:, None] * np.array(cell), atol=1.0e-12)

    def test_periods_of_a_list_of_bonds(self):
        """
        Bonds that only name two sites lead to the nearest copy by the periods, however these are written, also with a third period across a
        plane of sites. Without periods they have their length in the cluster: at a wave vector other than zero the result says so.
        """
        sites = [[float(x), float(y)] for x, y in np.ndindex(4, 3)]
        number = {tuple(p): i for i, p in enumerate(sites)}
        bonds = [(number[x, y], number[(x + 1) % 4, y], -1.0) for x, y in number] + [(number[x, y], number[x, (y + 1) % 3], -1.0) for x, y in number]
        own = with_coupling([(0, 0, (1, 0)), (0, 0, (0, 1))], -1.0)
        right = magnons(np.eye(2), [[0.0, 0.0]], own, self.WAVES, (4, 3))

        def lattice(**notes):
            return SpinModelSpec("custom_spin_lattice", n_sites=12, custom_bonds=bonds, site_positions=sites, metadata=notes)

        for periods in ([[4.0, 0.0], [0.0, 3.0]], [[4.0, 9.0], [-4.0, -6.0]], [[4.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 5.0]]):
            found, told = spin_waves(lattice(periodic_vectors=periods), self.WAVES)
            np.testing.assert_allclose(found, right, atol=1.0e-9)
            self.assertEqual(told, [])
        found, told = spin_waves(lattice(), self.WAVES)
        self.assertGreater(np.max(np.abs(found - right)), 0.1)
        self.assertEqual(len(told), 1)
        self.assertIn("Periodic supercell vectors are unknown", told[0])
        found, told = spin_waves(lattice(), [[0.0, 0.0]])
        np.testing.assert_allclose(found, magnons(np.eye(2), [[0.0, 0.0]], own, [[0.0, 0.0]], (4, 3)), atol=1.0e-9)
        self.assertEqual(told, [])

    def test_copies_that_are_equally_near(self):
        """
        A bond that only names two sites is shared by the copies that are equally near, also if the periods are long sums of short ones, or the positions
        are given with four decimals. Negative control: one of the copies alone gives other energies.
        """
        square, triangular = with_coupling([(0, 0, (1, 0)), (0, 0, (0, 1))], -1.0), with_coupling(NEXT, -1.0)
        for name, cell, bonds, shape, sums, digits in (
            ("square", np.eye(2), square, (3, 2), [[1, 0], [0, 1]], 12), ("long periods", np.eye(2), square, (3, 2), [[1, 0], [13, 1]], 12),
            ("triangular", np.array(TRIANGULAR), triangular, (4, 2), [[1, 0], [0, 1]], 12), ("rounded", np.array(TRIANGULAR), triangular, (4, 2), [[1, 0], [0, 1]], 4),
        ):
            n, own = cluster_of(cell, [[0.0, 0.0]], [(a, b, shift, (j, j)) for a, b, shift, j in bonds], shape)
            listed, periods = {}, np.array(sums) @ (np.array(shape)[:, None] * cell)
            for u, v, j, _, _ in own:
                listed[min(u, v), max(u, v)] = listed.get((min(u, v), max(u, v)), 0.0) + j
            sites = np.round(np.array(list(np.ndindex(*shape))) @ cell, digits)
            spec = SpinModelSpec(
                "custom_spin_lattice", n_sites=n, custom_bonds=[(*pair, j) for pair, j in listed.items()], site_positions=sites.tolist(),
                metadata={"periodic_vectors": np.round(periods, digits).tolist()},
            )  # fmt: skip
            right = magnons(cell, [[0.0, 0.0]], bonds, self.WAVES, shape)
            with self.subTest(name):
                found, told = spin_waves(spec, self.WAVES)
                np.testing.assert_allclose(found, right, atol=1.0e-9 if digits > 4 else 5.0e-4)
                self.assertEqual(told, [])
        ladder = [(0, 0, (1, 0), -1.0), (1, 1, (1, 0), -1.0), (0, 1, (0, 0), -2.0)]  # both bonds between the two rows as one
        one_sided = magnons([[1.0, 0.0], [0.0, 2.0]], [[0.0, 0.0], [0.0, 1.0]], ladder, self.WAVES, (3, 1))
        self.assertGreater(np.max(np.abs(one_sided - magnons(np.eye(2), [[0.0, 0.0]], square, self.WAVES, (3, 2)))), 0.1)

    def test_remarks_about_lattices_that_do_not_say_everything(self):
        """
        A DM exchange between two sites whose copies are equally near cancels, a file of an older version lacks the bonds from a site to its own copy, and a
        lattice is said to be periodic without its periods: each of these results says so.
        """
        dm = [[-1.0, 0.3, 0.0], [-0.3, -1.0, 0.0], [0.0, 0.0, -1.0]]
        pair = dict(family="custom_spin_lattice", n_sites=2, site_positions=[[0.0], [1.0]])
        saved = json.loads(json.dumps(unit_cells([[1.0]], [[0.0]], [(0, 0, (1,), -1.0), (0, 0, (2,), -0.5)], (2,)).to_spec().to_dict()))
        alone = json.loads(json.dumps(unit_cells(np.eye(2), [[0.0, 0.0]], with_coupling([(0, 0, (1, 0)), (0, 0, (0, 1))], -1.0), (1, 3)).to_spec().to_dict()))
        whole = copy.deepcopy(alone)
        del saved["metadata"]["unit_cell_info"]["bonds_to_own_copies"], alone["metadata"]["unit_cell_info"]["bonds_to_own_copies"]
        for source, remark in (
            (SpinModelSpec(custom_bonds=[(0, 1, dm)], metadata={"periodic_vectors": [[2.0]]}, **pair), "the Dzyaloshinskii-Moriya part of the exchange cancels"),
            (SpinModelSpec(custom_bonds=[(0, 1, -1.0)], metadata={"periodic_vectors": [[2.0]]}, **pair), None),
            (SpinModelSpec(custom_bonds=[(0, 1, dm)], **pair), None),
            (SpinModelSpec.from_dict(alone), "left out the bonds from a site to its own copy"), (SpinModelSpec.from_dict(whole), None),
            (SpinModelSpec.from_dict(saved), None),  # no cell count of one: nothing is known to be missing
            (SpinModelSpec(custom_bonds=[(0, 1, -1.0)], boundary="periodic", **pair), "Periodic supercell vectors are unknown"),
            (SpinModelSpec(custom_bonds=[(0, 1, -1.0)], **pair), None),
        ):
            told = [text for text in spin_waves(source, [[0.3, 0.2]])[1] if "magnon instability" not in text]  # with a DM exchange the moments turn
            self.assertEqual(len(told), int(remark is not None), (remark, told))
            self.assertTrue(remark is None or remark in told[0], told)

    def test_bonds_that_were_changed_afterwards(self):
        """A lattice for the classical Monte Carlo keeps the single bonds of its crystal. If its `bonds` are changed, these count."""
        lattice = unit_cells(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, -1.0), (3, 3)).to_classical_spin_lattice()
        periods = 3.0 * np.array(TRIANGULAR)
        right = magnons(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, -1.0), self.WAVES, (3, 3))
        for factor in (1.0, 2.0):
            lattice.bonds = [(u, v, factor * j) for u, v, j in lattice.bonds]
            found, _ = spin_waves(eq.LinearSpinWaveModel.from_classical_lattice(lattice, periodic_vectors=periods), self.WAVES)
            np.testing.assert_allclose(found, factor * right, atol=1.0e-9)

    def test_models_without_a_bond_to_the_next_copy(self):
        """Models that by definition have no bond across a boundary with one or two sites say at which wave vectors this counts."""
        for given in (dict(family="heisenberg_xyz_chain", n_sites=2, boundary="ring", J=-1.0), dict(family="triangular_2d", l1=1, l2=3, boundary="torus", J=-1.0)):
            found, told = spin_waves(SpinModelSpec(**given), self.WAVES)
            self.assertEqual(len(told), 1, given)
            self.assertIn("no bond across a boundary", told[0])
            self.assertEqual(spin_waves(SpinModelSpec(**given), [[0.0, 0.0]])[1], [])


def twist_stiffness(cluster, area, directions, temperature):
    """
    Spin stiffness [meV]: the mean over the directions of the second derivative of the free energy for each area, when every bond of `(n, bonds)` turns
    the spins about z by the angle (phi . step). Bonds are `(u, v, J_xy, J_z, step)`.
    """
    n, bonds = cluster
    up = (np.arange(2**n)[:, None] >> np.arange(n)) & 1

    def free_energy(phi):
        h = np.zeros((2**n,) * 2, dtype=complex)
        for u, v, j_xy, j_z, step in bonds:
            h[np.diag_indices(2**n)] += j_z * (up[:, u] - 0.5) * (up[:, v] - 0.5)
            start = np.flatnonzero((up[:, u] == 0) & (up[:, v] == 1))
            end, hop = start ^ (1 << u) ^ (1 << v), 0.5 * j_xy * np.exp(1j * np.dot(phi, step))
            h[end, start] += hop
            h[start, end] += np.conj(hop)
        energies, kt = np.linalg.eigvalsh(h), ref.KB_MEV_PER_K * temperature
        return energies[0] - kt * math.log(np.sum(np.exp(-(energies - energies[0]) / kt)))

    values, small = [], 0.02
    for direction in np.array(directions, dtype=float):
        f0, f1, f2 = (free_energy(k * small * direction) for k in range(3))
        values.append((-2.0 * f2 + 32.0 * f1 - 30.0 * f0) / (12.0 * small**2))  # analytic: fourth order, for a function that is even in phi
    return float(np.mean(values)) / area


def cluster_of(cell, places, bonds, shape):
    """The number of sites of a periodic cluster, and its bonds `(u, v, J_xy, J_z, step)` without those from a site to its own copy."""
    numbers, count, out = {c: i for i, c in enumerate(np.ndindex(*shape))}, len(places), []
    for at, i in numbers.items():
        for a, b, shift, (j_xy, j_z) in bonds:
            u, v = count * i + a, count * numbers[tuple((x + s) % n for x, s, n in zip(at, shift, shape))] + b
            if u != v:
                out.append((u, v, j_xy, j_z, np.array(shift) @ np.array(cell) + np.array(places[b]) - np.array(places[a])))
    return count * len(numbers), out


def to_the_nearest_copies(sites, bonds, periods):
    """The bonds of each two sites as one sum, shared by the copies that are equally near."""
    nearest = []
    for u, v in itertools.combinations(range(len(sites)), 2):
        j_xy, j_z = (sum(b[k] for b in bonds if {b[0], b[1]} == {u, v}) for k in (2, 3))
        steps = [sites[v] - sites[u] + np.array(m) @ periods for m in itertools.product((-1, 0, 1), repeat=len(periods))]
        least = min(np.linalg.norm(s) for s in steps)
        steps = [s for s in steps if np.linalg.norm(s) < least + 1.0e-6]
        nearest += [(u, v, j_xy / len(steps), j_z / len(steps), s) for s in steps]
    return nearest


def unit_cells_of_two_couplings(cell, places, bonds, shape):
    tensors = [(a, b, shift, np.diag([j_xy, j_xy, j_z])) for a, b, shift, (j_xy, j_z) in bonds]
    return CrystalSpinGraph.from_unit_cell(cell, places, tensors, shape=shape, bc="periodic").to_spec()


def monte_carlo(spec, temperature, sweeps=5000, **options):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = eq.run_sse_thermodynamics(spec, [temperature], n_therm=500, n_sweeps=sweeps, n_bins=20, seed=5, **options)
    return result, [str(w.message) for w in seen]


class TestStiffnessOfTheMonteCarlo(unittest.TestCase):
    """The spin stiffness of `run_sse_thermodynamics` against the free energy of a twisted cluster."""

    TEMPERATURE = 20.0

    def test_small_clusters(self):
        """
        Clusters in which several bonds join the same two sites. Negative control: the stiffness that follows if all bonds of two sites count with the
        steps of the nearest copies is more than five standard errors away.
        """
        j, second = (-5.0, -5.0), (-3.0, -3.0)
        cell, layer = [[2.0, 0.0], [0.0, 2.0]], with_coupling(SQUARE, second) + with_coupling(DIMERS, j)
        flat = with_coupling(NEXT, (-5.0, -2.5)) + with_coupling(SECOND, (-3.0, 0.0))
        for name, spec, crystal, shape, area in (
            ("Shastry-Sutherland", SpinModelSpec("shastry_sutherland_2d", l1=1, l2=1, boundary="torus", J=-5.0, J_prime=-3.0), (cell, SQUARE_SITES, layer), (1, 1), 4.0),
            (
                "triangular", SpinModelSpec("triangular_2d", l1=2, l2=2, boundary="torus", J=-5.0, Jz=-2.5, J_prime=-3.0, Jz_prime=0.0),
                (TRIANGULAR, [[0.0, 0.0]], flat), (2, 2), 2.0 * S3,
            ),
        ):
            n, bonds = cluster_of(*crystal, shape)
            directions = np.eye(2)
            right = twist_stiffness((n, bonds), area, directions, self.TEMPERATURE)
            periods = np.array(shape)[:, None] * np.array(crystal[0])
            sites = np.array([np.array(c) @ np.array(crystal[0]) + p for c in np.ndindex(*shape) for p in np.array(crystal[1])])
            other = twist_stiffness((n, to_the_nearest_copies(sites, bonds, periods)), area, directions, self.TEMPERATURE)
            for source in (spec, unit_cells_of_two_couplings(*crystal, shape)):
                with self.subTest(name, family=source.family):
                    result, told = monte_carlo(source, self.TEMPERATURE)
                    found, error = float(result.spin_stiffness_2d_meV[0]), float(result.spin_stiffness_2d_err_meV[0])
                    self.assertLess(abs(found - right) / error, 4.0, (found, right, error))
                    self.assertGreater(abs(found - other) / error, 5.0, (found, other, error))
                    self.assertEqual(told, [])

    def test_bonds_of_different_signs(self):
        """
        Where bonds of different signs join two sites, only their sum can be sampled: the energy is right and the stiffness unknown. The cluster of four cells
        has no such pairs.
        """
        given = dict(family="triangular_2d", boundary="torus", J=-5.0, J_prime=1.0)
        result, told = monte_carlo(SpinModelSpec(l1=2, l2=2, **given), self.TEMPERATURE, 20000)
        n, bonds = cluster_of(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, (-5.0, -5.0)) + with_coupling(SECOND, (1.0, 1.0)), (2, 2))
        own = ref.SpinCluster(n, [(u, v, j * np.eye(3)) for u, v, j, _, _ in bonds])
        levels = own.eigh()[0]
        weights = np.exp(-(levels - levels[0]) / (ref.KB_MEV_PER_K * self.TEMPERATURE))
        energy = float(weights @ levels / np.sum(weights)) / n
        self.assertLess(abs(result.internal_energy_per_site_meV[0] - energy) / result.internal_energy_err_meV[0], 4.0)
        self.assertTrue(np.all(np.isnan(result.spin_stiffness_2d_meV)) and np.all(np.isnan(result.spin_stiffness_axes_per_site_meV)))
        self.assertEqual(len(told), 1)
        self.assertIn("join the same two sites in different ways", told[0])
        with self.assertRaisesRegex(eq.SolverRefusalError, "frustration"):  # also for the sum: three sites with an antiferromagnetic bond
            monte_carlo(SpinModelSpec(l1=4, l2=4, **given), self.TEMPERATURE, 100)

    def test_lattices_from_a_list_of_bonds(self):
        """Periods that are known give a stiffness, free ends give none, and unknown periods give NaN and a warning (all three gave 0)."""
        ring = [(i, (i + 1) % 6, -5.0) for i in range(6)]
        sites = [[float(i)] for i in range(6)]
        n, bonds = cluster_of([[1.0]], [[0.0]], [(0, 0, (1,), (-5.0, -5.0))], (6,))
        right = twist_stiffness((n, bonds), 6.0, [[1.0]], self.TEMPERATURE)
        for name, listed, places, notes in (
            ("periods", ring, sites, {"periodic_vectors": [[6.0]]}), ("bonds of one length", ring, sites, {}),
            ("free ends", ring[:-1], sites, {}), ("unknown", ring, [[0.0], [1.0], [2.3], [3.1], [4.0], [5.0]], {}),
        ):
            with self.subTest(name):
                spec = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=listed, site_positions=places, metadata=notes)
                result, told = monte_carlo(spec, self.TEMPERATURE)
                found, error = float(result.spin_stiffness_2d_meV[0]), float(result.spin_stiffness_2d_err_meV[0])
                if name == "unknown":
                    self.assertTrue(math.isnan(found) and math.isnan(error))
                    self.assertTrue(len(told) == 1 and "its periods are not known" in told[0], told)
                else:
                    self.assertEqual(told, [])
                    self.assertEqual(found, 0.0) if name == "free ends" else self.assertLess(abs(found - right) / error, 4.0, (found, right, error))


def raman(source, e_in, e_out):
    """The inelastic Raman weight [meV^2] of the ground state by the package, and its warnings."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        found = eq.compute_magnetic_raman(
            source, e_in=e_in, e_out=e_out, omegas_meV=[0.0, 1.0], method="exact_lanczos_ed", eta_broadening_meV=0.1
        )
    return float(found.inelastic_static_sum_rule), [str(w.message) for w in seen]


def raman_weight(n, bonds, e_in, e_out):
    """<R^2> - <R>^2 of R = sum J (e_in . d)(e_out . d) S_u . S_v in the ground state of `(u, v, J, J, step)`, with the direction d of each step."""
    energies, vectors = ref.SpinCluster(n, [(u, v, j * np.eye(3)) for u, v, j, _, _ in bonds]).eigh()
    assert energies[1] - energies[0] > 0.05  # one ground state
    weighted = []
    for u, v, j, _, step in bonds:
        d = np.append(step, 0.0) / np.linalg.norm(step)
        weighted.append((u, v, j * (d @ e_in) * (d @ e_out) * np.eye(3)))
    image = ref.SpinCluster(n, weighted).apply(vectors[:, 0])
    return float(np.real(np.vdot(image, image) - np.vdot(vectors[:, 0], image) ** 2))


class TestRaman(unittest.TestCase):
    """The operator of Loudon and Fleury has the direction of every single bond."""

    X, Y, TILTED = (np.array(e) for e in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, 0.8, 0.0]))

    def test_small_clusters(self):
        """
        Models and lattices from their unit cell. Negative control: with the directions of the nearest copies the weight is another one, by a tenth or more
        in at least one geometry of the light.
        """
        square = [[2.0, 0.0], [0.0, 2.0]]
        for name, given, crystal, shape in (
            (
                "Shastry-Sutherland", dict(family="shastry_sutherland_2d", J=1.0, J_prime=0.8),
                (square, SQUARE_SITES, with_coupling(SQUARE, (0.8, 0.8)) + with_coupling(DIMERS, (1.0, 1.0))), (2, 1),
            ),
            (
                "triangular", dict(family="triangular_2d", J=1.0, J_prime=0.3),
                (TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, (1.0, 1.0)) + with_coupling(SECOND, (0.3, 0.3))), (4, 2),
            ),
        ):
            n, bonds = cluster_of(*crystal, shape)
            sites = np.array([np.array(c) @ np.array(crystal[0]) + p for c in np.ndindex(*shape) for p in np.array(crystal[1])])
            periods = np.array(shape)[:, None] * np.array(crystal[0])
            changes = []
            for e_in, e_out in ((self.X, self.X), (self.X, self.Y), (self.TILTED, self.Y)):
                right = raman_weight(n, bonds, e_in, e_out)
                changes.append(abs(raman_weight(n, to_the_nearest_copies(sites, bonds, periods), e_in, e_out) / right - 1.0))
                for source in (SpinModelSpec(l1=shape[0], l2=shape[1], boundary="torus", **given), unit_cells_of_two_couplings(*crystal, shape)):
                    with self.subTest(name, family=source.family, e_in=e_in, e_out=e_out):
                        found, told = raman(source, e_in, e_out)
                        self.assertAlmostEqual(found / right, 1.0, delta=1.0e-6)
                        self.assertEqual(told, [])
            self.assertGreater(max(changes), 0.1, name)

    def test_periods_of_a_list_of_bonds(self):
        """With its periods, in any way of writing, a list of bonds has the right directions. Without them it says that they are not known."""
        sites = [[float(x), float(y)] for x, y in np.ndindex(4, 2)]
        listed = [(2 * x + y, 2 * ((x + 1) % 4) + y, 1.0) for x, y in np.ndindex(4, 2)] + [(2 * x, 2 * x + 1, 0.7) for x in range(4)]
        n, bonds = cluster_of([[1.0, 0.0], [0.0, 2.0]], [[0.0, 0.0], [0.0, 1.0]], [(0, 0, (1, 0), (1.0, 1.0)), (1, 1, (1, 0), (1.0, 1.0)), (0, 1, (0, 0), (0.7, 0.7))], (4, 1))
        light = (self.TILTED, self.Y)
        right = raman_weight(n, bonds, *light)
        for periods in ([[4.0, 0.0]], [[4.0, 0.0], [0.0, 30.0]], [[4.0, 90.0], [4.0, 60.0]], [[-4.0, 0.0, 0.0]], None):
            notes = {} if periods is None else {"periodic_vectors": periods}
            found, told = raman(SpinModelSpec("custom_spin_lattice", n_sites=n, custom_bonds=listed, site_positions=sites, metadata=notes), *light)
            with self.subTest(periods=periods):
                self.assertEqual(len(told), int(periods is None), told)
                self.assertTrue(periods is not None or "its periods are not known" in told[0], told)
                self.assertAlmostEqual(found / right, 1.0, delta=1.0e-6)


class TestLatticeObjects(unittest.TestCase):
    """The single bonds and the periods of a lattice stay with it."""

    def check(self, graph, cell, places, bonds, shape):
        """The single bonds of a graph against `cluster_of`, in any order and either direction, and their sums against its `bonds`."""
        _, own = cluster_of(cell, places, bonds, shape)
        cells = np.array(graph.unit_cell_info["cell_coords"]) @ np.array(shape[1:] + (1,))  # the number of each site in `cluster_of`
        number = len(places) * cells + graph.sublattice_labels

        def written(u, v, j, step):
            return min((u, v, *np.round([*np.ravel(j), *step], 9).tolist()), (v, u, *np.round([*np.ravel(np.transpose(j)), *(-x for x in step)], 9).tolist()))

        found = [written(int(number[u]), int(number[v]), j, step[:2]) for u, v, j, step in graph.single_bonds if u != v]
        self.assertEqual(sorted(found), sorted(written(u, v, np.diag([xy, xy, z]), step) for u, v, xy, z, step in own))
        sums = {}
        for u, v, j, _ in graph.single_bonds:
            if u != v:
                pair, j = ((u, v), j) if u < v else ((v, u), j.T)
                sums[pair] = sums.get(pair, 0.0) + j
        given = {(u, v): j for u, v, j, _ in graph.bonds}
        self.assertEqual(set(sums), set(given))
        for pair, j in sums.items():
            np.testing.assert_allclose(j, given[pair], atol=1.0e-12)

    def test_single_bonds(self):
        """They are those of the crystal, for the lattice itself, a saved one, one made from its specification, and one with another order of the sites."""
        bonds = with_coupling(SQUARE, (0.8, 0.5)) + with_coupling(DIMERS, (1.0, 1.0)) + [(0, 0, (1, 0), (0.1, 0.2))]
        crystal = ([[2.0, 0.0], [0.0, 2.0]], SQUARE_SITES, bonds)
        tensors = [(a, b, shift, np.diag([j_xy, j_xy, j_z])) for a, b, shift, (j_xy, j_z) in bonds]
        for shape in ((1, 1), (2, 1), (3, 2)):
            for reorder in (False, True):
                graph = CrystalSpinGraph.from_unit_cell(*crystal[:2], tensors, shape=shape, bc="periodic", optimize_1d_ordering=reorder)
                spec = graph.to_spec()
                saved = SpinModelSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
                for name, other in (("itself", graph), ("from its specification", spec.to_spin_graph()), ("saved", saved.to_spin_graph())):
                    with self.subTest(name, shape=shape, reorder=reorder):
                        self.check(other, *crystal, shape)
                        own = [bond for bond in other.single_bonds if bond[0] == bond[1]]
                        self.assertEqual(len(own), shape[1] if shape[0] == 1 else 0)

    def test_changed_lattices(self):
        """
        The steps follow sites that are moved. Without some of the sites the bonds to them are gone. A lattice whose bonds were changed afterwards has
        none of the noted ones: its spin waves say so and use the nearest copies.
        """
        graph = CrystalSpinGraph.from_unit_cell(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, -1.0), shape=(3, 3), bc="periodic")
        before = {(u, v): step for u, v, _, step in graph.single_bonds}
        moved = copy.deepcopy(graph)
        moved.site_positions = np.array(moved.site_positions, dtype=float)
        moved.site_positions[4, :2] += [0.1, -0.2]
        for u, v, _, step in moved.single_bonds:
            change = np.array([0.1, -0.2, 0.0]) * ((v == 4) - (u == 4))
            np.testing.assert_allclose(step, before[u, v] + change, atol=1.0e-12)
        for spec in (graph.to_spec(vacancy_sites=(4,)), SpinModelSpec("triangular_2d", l1=3, l2=3, boundary="torus", J=-1.0, vacancy_sites=(4,))):
            model = spec.to_frustrated_2d_model() if spec.family == "triangular_2d" else spec.to_spin_graph()
            single = model.single_bonds
            ends = [(b.u, b.v) for b, _ in single] if spec.family == "triangular_2d" else [(u, v) for u, v, _, _ in single]
            self.assertEqual(len(ends), 27 - 6)  # definition: three bonds for each of nine sites, six of them at the removed site
            self.assertFalse(any(4 in pair for pair in ends))
        graph.bonds = [(u, v, 2.0 * j, kind) for u, v, j, kind in graph.bonds]
        self.assertIsNone(graph.single_bonds)
        found, told = spin_waves(graph.to_spec(), [[0.3, 0.2]])
        np.testing.assert_allclose(found, 2.0 * magnons(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, -1.0), [[0.3, 0.2]], (3, 3)), atol=1.0e-9)
        self.assertTrue(len(told) == 1 and "not those of its unit cell any more" in told[0], told)

    def test_models(self):
        """The single bonds of the models add up to their `bonds`, as many as the crystal has and with its lengths."""
        for family, sites, lengths in (  # the number of bonds of each length for each unit cell
            ("triangular_2d", 1, {1.0: 3, S3: 3}), ("kagome_2d", 3, {0.5: 6}), ("shastry_sutherland_2d", 4, {1.0: 8, math.sqrt(2.0): 2}),
        ):
            for shape in ((2, 2), (3, 2), (4, 4)):
                extra = {"J_prime": 0.4} if 1.0 in lengths else {}
                model = SpinModelSpec(family, l1=shape[0], l2=shape[1], boundary="torus", J=1.0, **extra).to_frustrated_2d_model()
                steps = np.array([np.linalg.norm(step) for _, step in model.single_bonds])
                for length, count in lengths.items():
                    self.assertEqual(int(np.sum(np.abs(steps - length) < 1.0e-9)), count * shape[0] * shape[1], (family, shape, length))
                self.assertEqual(len(steps), sum(lengths.values()) * shape[0] * shape[1])
                sums = {}
                for bond, _ in model.single_bonds:
                    sums[bond.u, bond.v] = sums.get((bond.u, bond.v), 0.0) + bond.j_z
                self.assertEqual({(b.u, b.v) for b in model.bonds}, set(sums))
                self.assertTrue(all(abs(sums[b.u, b.v] - b.j_z) < 1.0e-12 for b in model.bonds))
        self.assertIsNone(FrustratedSpin2DModel.from_bonds(2, [(0, 1, 1.0, 1.0)]).single_bonds)

    def test_periods_survive_conversions(self):
        """The periods that a user gives with a list of bonds are also those of the lattice object and of the specification made from it."""
        ring = [(i, (i + 1) % 4, -1.0) for i in range(4)]
        for key in ("periodic_vectors", "lattice_vectors"):
            spec = SpinModelSpec(
                "custom_spin_lattice", n_sites=4, custom_bonds=ring, site_positions=[[0.0], [1.0], [2.2], [3.1]], metadata={key: [[4.0]]}
            )
            again = spec.to_spin_graph().to_spec()
            self.assertEqual(np.array(again.metadata[key]).tolist(), [[4.0]])
            first, second = (spin_waves(x, [[0.3], [1.0]]) for x in (spec, again))
            np.testing.assert_allclose(first[0], second[0], atol=1.0e-12)
            self.assertEqual(first[1], second[1])

    def test_names_of_the_boundaries(self):
        """A ring is periodic (it was open, without a word), and a name that is not known is refused, by all functions that make a lattice from its cells."""
        def chain(bc):
            return CrystalSpinGraph.from_unit_cell([[1.0]], [[0.0]], [(0, 0, (1,), 1.0)], shape=(5,), bc=bc)

        for bc, count in (("periodic", 5), ("ring", 5), ("torus", 5), ("PBC", 5), (("ring",), 5), ("open", 4), ("obc", 4)):
            self.assertEqual(len(chain(bc).bonds), count, bc)
        for bc in ("rign", "closed", ("periodic", "periodic"), ()):
            with self.assertRaisesRegex(ValueError, "bc must be"):
                chain(bc)
        hopping = eq.WannierTightBinding(1, [[1, 0, 0], [-1, 0, 0]], [1, 1], -np.ones((2, 1, 1)), [0], ["s"])

        def electrons(bc):
            return FermionGraphModel.from_wannier_cluster(hopping, shape=(5,), bc=bc, n_up=1, n_down=1)

        def averaged(bc):
            return eq.run_twist_averaged_fermion_thermodynamics(hopping, temperatures_K=[5.0], shape=(3,), n_twist_grid=2, target_density=1.0, bc=bc)

        for bc, count in (("periodic", 5), ("ring", 5), ("open", 4)):
            self.assertEqual(len(electrons(bc).hop_bonds), count, bc)
        energies = [float(averaged(bc).internal_energy_per_orbital_meV[0]) for bc in ("periodic", "ring", "open")]
        self.assertAlmostEqual(energies[0], energies[1], delta=1.0e-9)
        self.assertGreater(abs(energies[0] - energies[2]), 0.1)
        for make in (electrons, averaged):
            with self.assertRaisesRegex(ValueError, "bc must be"):
                make("rign")


if __name__ == "__main__":
    unittest.main()
