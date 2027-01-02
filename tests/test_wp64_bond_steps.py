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
import dataclasses
import itertools
import json
import math
import os
import sys
import time
import tracemalloc
import unittest
import warnings
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise import SpinModelSpec, thermo_dynamics  # noqa: E402
from equipoise.abinitio import AbInitioMaterialModel, CrystalSite, CrystalStructure, ExchangeBond3D  # noqa: E402
from equipoise.lattice_graph import CrystalSpinGraph, FermionGraphModel, noted_bonds, unit_cell_of_sites  # noqa: E402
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


def flipped_spin(cell, places, bonds, waves, shape, free=()):
    """
    The energies of `magnons` from the matrix of one flipped spin in the whole cluster, also for rows and layers in space and for crystals with free ends
    along the directions `free`: every bond that stays in the cluster, or comes back on its other side, with its step in the endless crystal.
    """
    cell, places, out = np.array(cell, dtype=float), np.array(places, dtype=float), []
    number = {c: k * len(places) for k, c in enumerate(np.ndindex(*shape))}
    for q in np.atleast_2d(np.asarray(waves, dtype=float)):
        matrix = np.zeros((len(number) * len(places),) * 2, dtype=complex)
        for c in number:
            for a, b, shift, j in bonds:
                to = np.add(c, shift)
                if any(not 0 <= to[d] < shape[d] for d in free):
                    continue
                u, v = number[c] + a, number[tuple(int(x) for x in to % shape)] + b
                hop = 0.5 * j * np.exp(1j * q @ (np.array(shift, dtype=float) @ cell + places[b] - places[a]))
                matrix[u, v] += hop
                matrix[v, u] += np.conj(hop)
                matrix[u, u] -= 0.5 * j
                matrix[v, v] -= 0.5 * j
        out.append(np.linalg.eigvalsh(matrix))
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

    @staticmethod
    def ring(periods, last=1.0, copies=0):
        """Six spins at a distance of 1, whose ends are joined by a bond. Each one can be written `copies` rings further than the one before."""
        bonds = [(k, (k + 1) % 6, -1.0 if k < 5 else -last) for k in range(6)]
        notes = {} if periods is None else {"periodic_vectors": periods}
        places = [[float(k + 6 * copies * k)] for k in range(6)]
        return SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=bonds, site_positions=places, metadata=notes)

    @staticmethod
    def strip(lattice, closed):
        """Three by two cells as a list of bonds without periods, with or without the bonds that close it along the first side."""
        cell, places, bonds = lattice
        sites = [(np.array(c) @ np.array(cell) + p).tolist() for c in np.ndindex(3, 2) for p in np.array(places)]
        number, listed = {c: len(places) * k for k, c in enumerate(np.ndindex(3, 2))}, []
        for x, y in number:
            for a, b, (i, j) in bonds:
                if (x + i) % 3 == x + i or closed:
                    if 0 <= y + j < 2:
                        listed.append((number[x, y] + a, number[(x + i) % 3, y + j] + b, -1.0))
        return SpinModelSpec("custom_spin_lattice", n_sites=len(sites), custom_bonds=listed, site_positions=sites)

    def test_remarks_about_lattices_that_do_not_say_everything(self):
        """
        A DM exchange between two sites whose copies are equally near cancels, a file of an older version lacks the bonds from a site to its own copy, and a
        lattice is said to be periodic without its periods: each of these results says so. Periods in another unit than the positions are questioned.
        """
        dm = [[-1.0, 0.3, 0.0], [-0.3, -1.0, 0.0], [0.0, 0.0, -1.0]]
        honeycomb = ([[S3, 0.0], [0.5 * S3, 1.5]], [[0.0, 0.0], [0.5 * S3, 0.5]], [(0, 1, (0, 0)), (1, 0, (1, 0)), (1, 0, (0, 1))])
        crossed = [(0, 0, (1, 0)), (0, 0, (0, 1)), (0, 0, (1, 1)), (0, 0, (1, -1))]  # all of one strength: two rows of squares with their diagonals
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
            (self.ring([[6.0]]), None), (self.ring([[18.0]]), "Are they in the units of the site positions?"), (self.ring([[2.3]]), "Are they in the units"),
            (self.ring([[6.0]], copies=1), "They can be right if the sites are written in different copies of the cluster."),
            (self.ring(None, 0.5), "although this bond is weaker"), (self.ring(None), None),
            (self.strip(honeycomb, True), "Periodic supercell vectors are unknown"), (self.strip(honeycomb, False), None),
            (self.strip((np.eye(2), [[0.0, 0.0]], crossed), False), None),
        ):
            told = [text for text in spin_waves(source, [[0.3, 0.2]])[1] if "magnon instability" not in text]  # with a DM exchange the moments turn
            self.assertEqual(len(told), int(remark is not None), (remark, told))
            self.assertTrue(remark is None or remark in told[0], told)
        near, far = (spin_waves(self.ring([[6.0]], copies=n), [[0.3, 0.2]])[0] for n in (0, 1))
        np.testing.assert_allclose(far, near, atol=1.0e-9)

    def test_classical_ground_states(self):
        """
        The exchange of a site with its own copies is an anisotropy of this one spin, no field that it follows. The state that is found is as low as the
        best of many own searches. Negative control: along the axis with the largest exchange, where the spin had been sent, the energy is higher.
        """
        rng = np.random.default_rng(6)

        def random_bond(a, b, shift):
            j = rng.uniform(-1.0, 1.0, (3, 3))
            return a, b, shift, 0.5 * (j + j.T) + rng.uniform(-1.0, 1.0) * np.eye(3)

        easy = np.diag([-0.5, 1.0, 1.0])
        cases = [([[1.0]], [[0.0]], [(0, 0, (1,), easy)], (1,), (0.0, 0.1, 0.0))]
        cases += [(np.eye(2), [[0.0, 0.0]], [random_bond(0, 0, (1, 0)), random_bond(0, 0, (0, 1))], (1, 1), rng.normal(size=3) * 0.3 * (k % 2)) for k in range(8)]
        cases += [([[2.0]], [[0.0], [1.0]], [random_bond(0, 1, (0,)), random_bond(0, 0, (1,))], (1 + k % 2,), rng.normal(size=3) * 0.3) for k in range(6)]
        for cell, places, bonds, shape, field in cases:
            graph = CrystalSpinGraph.from_unit_cell(cell, places, bonds, shape=shape, bc="periodic", B_field=tuple(field))
            found = eq.LinearSpinWaveModel.from_spec(graph.to_spec()).find_classical_ground_state()
            energy = lowest_energy(cell, places, bonds, shape, field)
            self.assertAlmostEqual(found["energy_per_cell_meV"], energy, delta=1.0e-7)
            self.assertLess(found["max_torque_norm_meV"], 1.0e-7)
            if bonds[0][3] is easy:
                self.assertAlmostEqual(energy, -0.125 - 1.0 / 600.0, delta=1.0e-9)  # analytic: -1/8 + 3 s^2/8 - s/20 at s = 1/15, a spin 1/2 near x
                self.assertGreater(0.25 * easy[1, 1] - 0.5 * field[1], energy + 0.3)  # analytic: along y

    def test_gap_and_width_of_the_band(self):
        """
        `run_lswt_experiment` finds the lowest and the highest energy of the whole zone for every family (the path for the kagome lattice ended half-way),
        and for site positions in any unit. The path of a family reaches the corner of its zone. Negative control: on a path for another unit the highest
        energy is a lower one.
        """
        kagome = (TRIANGULAR, [[0.0, 0.0], [0.5, 0.0], [0.25, 0.25 * S3]])
        sides = [(0, 1, (0, 0)), (1, 0, (1, 0)), (0, 2, (0, 0)), (2, 0, (0, 1)), (1, 2, (0, 0)), (2, 1, (-1, 1))]
        second = with_coupling(NEXT, -1.0) + with_coupling([(0, 0, (2, 0)), (0, 0, (0, 2)), (0, 0, (2, -2))], 0.2)
        corner, of_one_site = 4.0 * math.pi / 3.0, math.sqrt(2.0) * math.pi  # analytic: of the zones with one cell, and with one site of the square lattice
        for name, source, crystal, places_in, reach in (
            ("kagome", SpinModelSpec("kagome_2d", l1=2, l2=2, boundary="torus", J=-1.0, hz=0.3), (*kagome, with_coupling(sides, -1.0)), 1.0, corner),
            (
                "Shastry-Sutherland", SpinModelSpec("shastry_sutherland_2d", l1=2, l2=2, boundary="torus", J=-1.0, J_prime=-0.4, hz=0.3),
                ([[2.0, 0.0], [0.0, 2.0]], SQUARE_SITES, with_coupling(DIMERS, -1.0) + with_coupling(SQUARE, -0.4)), 1.0, of_one_site,
            ),
            ("positions in nm", None, (TRIANGULAR, [[0.0, 0.0]], second), 0.4, None),
        ):
            with self.subTest(name):
                if source is None:
                    cell = (places_in * np.array(crystal[0])).tolist()
                    bonds = [(a, b, s, j * np.eye(3)) for a, b, s, j in crystal[2]]
                    source = CrystalSpinGraph.from_unit_cell(cell, crystal[1], bonds, shape=(1, 1), bc="periodic", B_field=(0.0, 0.0, 0.3)).to_spec()
                waves = np.array(list(np.ndindex(25, 25))) / 25.0 @ (2.0 * np.pi * np.linalg.inv(np.array(crystal[0])).T)
                own = magnons(*crystal, waves, (1, 1)) + 0.3
                found = eq.run_lswt_experiment(source)
                self.assertAlmostEqual(found["magnon_bandwidth_meV"] / np.max(own), 1.0, delta=0.01)
                self.assertAlmostEqual(found["gap"] / 0.3, 1.0, delta=1.0e-6)
                if reach is None:
                    self.assertLess(np.max(found["lswt_spectrum"]["omegas_meV"]), 0.9 * np.max(own))
                else:
                    self.assertAlmostEqual(np.max(np.linalg.norm(found["lswt_spectrum"]["q_points"], axis=1)), reach, delta=1.0e-9)

    def test_gap_at_a_corner_of_the_zone(self):
        """
        Antiferromagnets in a field that turns all moments up have their softest mode at a corner of the zone, where the mesh of a crystal has no point.
        The gap and the width of the band are right all the same. With second neighbours the softest mode is at no special point: there the mesh counts.
        """
        cubic = [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1))]
        for name, cell, bonds, shape, field, width in (  # analytic: field - 6 J at (pi, pi, pi) for the cube, field - 4.5 J at K for triangles
            ("cubic", np.eye(3).tolist(), cubic, (1, 1, 1), 6.05, 6.05), ("cubic, two cells", np.eye(3).tolist(), cubic, (2, 1, 1), 6.05, 6.05),
            ("triangular", TRIANGULAR, NEXT, (1, 1), 4.55, 4.55), ("triangular, in angstrom", (3.2 * np.array(TRIANGULAR)).tolist(), NEXT, (1, 1), 4.55, 4.55),
        ):
            with self.subTest(name):
                bonds = [(a, b, shift, np.eye(3)) for a, b, shift in bonds]
                spec = CrystalSpinGraph.from_unit_cell(cell, [[0.0] * len(cell)], bonds, shape=shape, bc="periodic", B_field=(0.0, 0.0, field)).to_spec()
                found = eq.run_lswt_experiment(spec)
                self.assertAlmostEqual(found["gap"] / 0.05, 1.0, delta=1.0e-6)
                self.assertAlmostEqual(found["magnon_bandwidth_meV"] / width, 1.0, delta=1.0e-6)
        field, second = 5.2, (0.45, 0.8)  # analytic: along each side the lowest energy is that at cos(q) = -1 / (4 J'), cos(q) - 1 + J' (cos(2 q) - 1)
        steps = [(0, 0, (1, 0), 1.0), (0, 0, (2, 0), second[0]), (0, 0, (0, 1), 1.0), (0, 0, (0, 2), second[1])]
        spec = CrystalSpinGraph.from_unit_cell(np.eye(2).tolist(), [[0.0, 0.0]], steps, shape=(1, 1), bc="periodic", B_field=(0.0, 0.0, field)).to_spec()
        lowest = field + sum(j * (2.0 * x * x - 2.0) + x - 1.0 for j in second for x in (-0.25 / j,))
        ends = field - 4.0  # at the corner (pi, pi)
        self.assertGreater(ends - lowest, 0.3)
        self.assertAlmostEqual(eq.run_lswt_experiment(spec)["gap"], lowest, delta=0.02)

    def test_moments_at_a_temperature(self):
        """
        The ordered moment of a triangular ferromagnet in a field as a mean over the zone, with the occupation numbers of its spin waves. If they take
        away more than the length of a spin, this is said.
        """
        model = eq.LinearSpinWaveModel.from_spec(unit_cells(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, -1.0), (1, 1)).to_spec(B_cubic=(0.0, 0.0, 1.0)))
        waves = (np.array(list(np.ndindex(36, 36))) + 0.5) / 36.0 @ (2.0 * np.pi * np.linalg.inv(np.array(TRIANGULAR)).T)
        energies = magnons(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, -1.0), waves, (1, 1)) + 1.0
        for temperature, ordered in ((4.0, True), (15.0, True), (100.0, False)):
            own = 0.5 - np.mean(1.0 / np.expm1(energies / (ref.KB_MEV_PER_K * temperature)))
            found = model.compute_brillouin_zone_ground_state(np.array([[0.0, 0.0, 1.0]]), temperature_K=temperature)
            self.assertAlmostEqual(found["ordered_spin_length_T"][0], own, delta=1.0e-9)
            self.assertAlmostEqual(found["ordered_spin_length_t0"][0], 0.5, delta=1.0e-12)
            self.assertLess(own, 0.5 - 1.0e-3)
            self.assertEqual(own > 0.0, ordered)
            self.assertEqual(any("There is no order at this temperature" in text for text in found["warnings"]), not ordered)

    def test_bonds_that_were_changed_afterwards(self):
        """
        A lattice for the classical Monte Carlo keeps the single bonds of its crystal. If its `bonds` are changed, these count. A list of bonds has none from
        a site to its own copy: where the crystal has such bonds, they are missing after a change, and this is said.
        """
        lattice = unit_cells(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, -1.0), (3, 3)).to_classical_spin_lattice()
        periods = 3.0 * np.array(TRIANGULAR)
        right = magnons(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, -1.0), self.WAVES, (3, 3))
        for factor in (1.0, 2.0):
            lattice.bonds = [(u, v, factor * j) for u, v, j in lattice.bonds]
            found, _ = spin_waves(eq.LinearSpinWaveModel.from_classical_lattice(lattice, periodic_vectors=periods), self.WAVES)
            np.testing.assert_allclose(found, factor * right, atol=1.0e-9)
        for shape, missing in (((3, 3), False), ((1, 3), True)):
            graph, bonds = unit_cells(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, -1.0), shape), with_coupling(NEXT, -2.0)
            spec = dataclasses.replace(graph.to_spec(), custom_bonds=[(u, v, (2.0 * np.array(j)).tolist()) for u, v, j, _ in graph.bonds])
            found, told = spin_waves(spec, self.WAVES)
            there = [b for b in bonds if not (missing and b[2][1] == 0)]  # those along the side with one cell lead to the own copy
            np.testing.assert_allclose(found, magnons(TRIANGULAR, [[0.0, 0.0]], there, self.WAVES, shape), atol=1.0e-9)
            self.assertEqual([("are not those of its unit cell any more" in text, "own copy" in text) for text in told], [(True, missing)])

    def test_other_periods_for_a_classical_lattice(self):
        """Periods that the single bonds do not fit count all the same, and this is said: free ends, or another unit."""
        lattice = unit_cells(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, -1.0), (3, 3)).to_classical_spin_lattice()
        periods, moments = 3.0 * np.array(TRIANGULAR), np.tile([0.0, 0.0, 1.0], (9, 1))
        free = ref.SpinCluster(9, [(u, v, j) for u, v, j in lattice.bonds]).hamiltonian()
        up = [k for k in range(2**9) if k.bit_count() == 1]
        free_ends = np.linalg.eigvalsh(np.asarray(free)[np.ix_(up, up)]) - float(np.real(np.asarray(free)[0, 0]))  # one spin turned over
        for given, other in ((periods, False), (periods[::-1], False), (np.round(periods, 4), False), ([], True), (3.5 * periods, True)):
            model = eq.LinearSpinWaveModel.from_classical_lattice(lattice, periodic_vectors=given)
            self.assertEqual(["do not lead to copies of its sites" in text for text in model.remarks], [True] * other)
            for q in self.WAVES:
                found = np.sort(model.solve_spectrum([[*q, 0.0]], spin_dirs=moments)["omegas_meV"][0])
                periodic = magnons(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, -1.0), [q], (3, 3))[0]
                np.testing.assert_allclose(found, free_ends if other else periodic, atol=1.0e-6)
                self.assertGreater(np.max(np.abs(free_ends - periodic)), 0.1 * np.max(periodic))

    def test_models_without_a_bond_to_the_next_copy(self):
        """Models that by definition have no bond across a boundary with one or two sites say at which wave vectors this counts."""
        for given in (dict(family="heisenberg_xyz_chain", n_sites=2, boundary="ring", J=-1.0), dict(family="triangular_2d", l1=1, l2=3, boundary="torus", J=-1.0)):
            found, told = spin_waves(SpinModelSpec(**given), self.WAVES)
            self.assertEqual(len(told), 1, given)
            self.assertIn("no bond across a boundary", told[0])
            self.assertEqual(spin_waves(SpinModelSpec(**given), [[0.0, 0.0]])[1], [])


def lowest_energy(cell, places, bonds, shape, field):
    """Lowest classical energy [meV] of spins 1/2 on a periodic cluster with bonds `(a, b, shift, 3 x 3)`, from 40 random states that go downhill."""
    numbers, count = {c: i for i, c in enumerate(np.ndindex(*shape))}, len(places)
    form = np.zeros((3 * count * len(numbers),) * 2)
    for at, i in numbers.items():
        for a, b, shift, j in bonds:
            u, v = count * i + a, count * numbers[tuple((x + s) % n for x, s, n in zip(at, shift, shape))] + b
            form[3 * u:3 * u + 3, 3 * v:3 * v + 3] += 0.25 * j
    form, pull = form + form.T, 0.5 * np.tile(np.asarray(field), count * len(numbers))
    spins = np.random.default_rng(1).normal(size=(40, count * len(numbers), 3))
    reach = 1.05 * np.linalg.norm(form, 2) + np.linalg.norm(pull)
    for _ in range(4000):  # analytic: no step goes uphill if `reach` is above every eigenvalue
        spins /= np.linalg.norm(spins, axis=2, keepdims=True)
        spins = reach * spins - (spins.reshape(40, -1) @ form - pull).reshape(spins.shape)
    flat = (spins / np.linalg.norm(spins, axis=2, keepdims=True)).reshape(40, -1)
    return float(np.min(0.5 * np.sum((flat @ form) * flat, axis=1) - flat @ pull))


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

    def test_second_moment_of_the_spectrum(self):
        """
        `f_sum_c2_zz` belongs to the operators of `chi_zz_matsubara`, also where bonds of different signs join two sites (it was 0 there, and the continued
        spectrum with it) and for wave vectors that do not fit the cluster. Reference: a sum over the levels.
        """
        bonds = {"triangular": (TRIANGULAR, with_coupling(NEXT, (-5.0, -5.0)) + with_coupling(SECOND, (1.0, 1.0)), (2, 2))}
        bonds["ring"] = ([[1.0]], [(0, 0, (1,), (-5.0, -5.0)), (0, 0, (3,), (-3.0, -3.0)), (0, 0, (5,), (1.0, 1.0))], (6,))
        for name, (cell, crystal, shape) in bonds.items():
            n, listed = cluster_of(cell, [[0.0] * len(cell)], crystal, shape)
            own = ref.SpinCluster(n, [(u, v, j * np.eye(3)) for u, v, j, _, _ in listed])
            levels, states = own.eigh()
            weights = np.exp(-(levels - levels[0]) / (ref.KB_MEV_PER_K * self.TEMPERATURE))
            source = unit_cells_of_two_couplings(cell, [[0.0] * len(cell)], crystal, shape)
            waves = np.array([[1.0 / k for k in shape], [0.11] * len(cell)]) @ (2.0 * np.pi * np.linalg.inv(np.array(cell)).T)
            places = np.array([np.array(c) @ np.array(cell) for c in np.ndindex(*shape)])
            right = []
            for q in waves:
                moment = states.conj().T @ sum(np.exp(-1j * q @ r) * own.spin(i, 2) for i, r in enumerate(places)) @ states
                right.append(2.0 * np.sum(np.abs(moment) ** 2 * (levels[:, None] - levels[None]) * weights[None]) / np.sum(weights) / n)
            values = []
            for seed in range(1, 7):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = eq.run_sse_thermodynamics(source, [self.TEMPERATURE], n_therm=500, n_sweeps=4000, seed=seed, q_vectors=waves, n_matsubara=6)
                values.append(result.f_sum_c2_zz[0])
            mean, error = np.mean(values, axis=0), np.std(values, axis=0, ddof=1) / math.sqrt(len(values))
            with self.subTest(name):
                self.assertLess(np.max(np.abs(mean - right) / error), 6.0, (mean, right, error))
                self.assertLess(np.max(error / np.array(right)), 0.02)
                spectrum = eq.continue_sse_dynamical_structure_factor(result, method="pade")
                self.assertGreater(np.min(np.max(spectrum.sqw_zz_per_meV, axis=1)), 0.0)

    def test_temperatures_from_an_unknown_stiffness(self):
        """A stiffness that is not known (NaN) gives no ordering temperature: it was taken for none at all (0 K)."""
        bonds = [(2 * x + y, 2 * ((x + 1) % 3) + y, np.diag([-5.0, -5.0, 0.0])) for x in range(3) for y in range(2)]
        bonds += [(2 * x, 2 * x + 1, np.diag([-5.0, -5.0, 0.0])) for x in range(3)]
        sites = [[float(x), float(y)] for x in range(3) for y in range(2)]
        results = []
        for notes in ({"periodic_vectors": [[3.0, 0.0], [0.0, 2.0]]}, {}):
            spec = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=bonds, site_positions=sites, metadata=notes)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                results.append(eq.run_sse_thermodynamics(spec, [10.0, 20.0, 40.0], n_therm=200, n_sweeps=1000, seed=3))
        known, unknown = results
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertGreater(eq.estimate_quasi2d_neel_temperature(known, 0.05).bkt_temperature_2d_K, 1.0)
            self.assertEqual(eq.estimate_quasi2d_neel_temperature(unknown, 0.05, t_bkt_K=12.0).bkt_temperature_2d_K, 12.0)
            for strength in (0.0, 0.05):
                with self.assertRaisesRegex(ValueError, "not known for this lattice"):
                    eq.estimate_quasi2d_neel_temperature(unknown, strength)
            with self.assertRaisesRegex(ValueError, "not known for this lattice"):
                eq.estimate_3d_sse_winding_crossing(known, 2, unknown, 3)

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
        _, told = monte_carlo(TestSpinWaves.ring([[18.0]]), self.TEMPERATURE, 100)
        self.assertTrue(len(told) == 1 and "Are they in the units of the site positions?" in told[0], told)
        honeycomb = ([[S3, 0.0], [0.5 * S3, 1.5]], [[0.0, 0.0], [0.5 * S3, 0.5]], [(0, 1, (0, 0)), (1, 0, (1, 0)), (1, 0, (0, 1))])
        for closed in (True, False):
            result, told = monte_carlo(TestSpinWaves.strip(honeycomb, closed), self.TEMPERATURE, 100)
            self.assertEqual(math.isnan(result.spin_stiffness_2d_meV[0]), closed)
            self.assertEqual(len(told), int(closed), told)

    def test_ways_of_writing_the_periods(self):
        """
        Only closed ways along the bonds carry a winding: one direction for a ladder or a row, two for layers that are not coupled. The value is the same for
        every way of writing the periods and every copy of a site. It is that of an own cluster, for the area of two periods, of one layer, or the length.
        """
        sites = [[float(x), float(y)] for x in range(3) for y in range(2)]
        along = [(2 * x + y, 2 * ((x + 1) % 3) + y, -5.0) for x in range(3) for y in range(2)]
        rungs = [(2 * x, 2 * x + 1, -4.0) for x in range(3)]  # with a period of two rows these are two bonds of -2, one to either side
        ring = cluster_of([[1.0]], [[0.0]], [(0, 0, (1,), (-5.0, -5.0))], (3,))
        ladder = cluster_of([[1.0]], [[0.0], [0.0]], [(0, 0, (1,), (-5.0,) * 2), (1, 1, (1,), (-5.0,) * 2), (0, 1, (0,), (-4.0,) * 2)], (3,))
        square = cluster_of(np.eye(2), [[0.0, 0.0]], [(0, 0, (1, 0), (-5.0, -5.0)), (0, 0, (0, 1), (-2.0, -2.0))], (3, 2))
        layers = [[*site, z] for z in (0.0, 5.0) for site in sites]
        twice = [(u + k, v + k, j) for k in (0, 6) for u, v, j in along + rungs]
        other_copy = [[0.0, 31.0] if k == 1 else site for k, site in enumerate(sites)]
        length, line = (twist_stiffness(cluster, 1.0, [[1.0]], self.TEMPERATURE) for cluster in (ladder, ring))
        layer = twist_stiffness(square, 1.0, np.eye(2), self.TEMPERATURE)
        for name, places, bonds, writings, right in (
            ("ladder", sites, along + rungs, ([[3.0, 0.0]], [[-3.0, 0.0]]), length / 3.0),
            ("ladders side by side", sites, along + rungs, ([[3.0, 0.0], [0.0, 30.0]], [[3.0, 30.0], [3.0, 60.0]], [[6.0, 30.0], [3.0, 0.0]]), length / 90.0),
            ("another copy of a site", other_copy, along + rungs, ([[3.0, 0.0], [0.0, 30.0]], [[3.0, 30.0], [3.0, 60.0]]), length / 90.0),
            ("rows without coupling", sites, along, ([[3.0, 0.0], [0.0, 2.0]], [[3.0, 2.0], [3.0, 4.0]]), 2.0 * line / 6.0),
            (
                "rows of a crystal", [[*site, 0.0] for site in sites], along,
                ([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]], [[3.0, 4.0, 0.0], [0.0, 4.0, 5.0], [3.0, 4.0, 5.0]]), 2.0 * line / 3.0,
            ),
            (
                "layers without coupling", layers, twice,
                ([[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 10.0]], [[3.0, 0.0, 10.0], [0.0, 2.0, 10.0], [3.0, 2.0, 10.0]]), 2.0 * layer / 6.0,
            ),
        ):
            first = None
            for periods in writings:
                with self.subTest(name, periods=periods):
                    notes = {"periodic_vectors": periods}
                    spec = SpinModelSpec("custom_spin_lattice", n_sites=len(places), custom_bonds=bonds, site_positions=places, metadata=notes)
                    result, told = monte_carlo(spec, self.TEMPERATURE, 1500)
                    found, error = float(result.spin_stiffness_2d_meV[0]), float(result.spin_stiffness_2d_err_meV[0])
                    first = found if first is None else first
                    self.assertLess(abs(found - right) / error, 4.0, (found, right, error))
                    self.assertAlmostEqual(found / first, 1.0, delta=1.0e-9)
                    self.assertEqual(told, [])

    def test_ways_that_close_after_two_turns(self):
        """
        Bonds to the second neighbours alone lead twice around a row of three sites before they close. The value is still that for the length of the row, or
        for the area of one layer. A loose spin, and bonds without a coupling that close another way, change nothing.
        """
        far, across = (0, 0, (2, 0, 0), (-5.0, -5.0)), (0, 0, (0, 1, 0), (-2.0, -2.0))
        row = ([[1.0]], [[0.0]], [(0, 0, (2,), (-5.0, -5.0))], (3,))
        layer = (np.diag([1.0, 1.0, 5.0]), [[0.0, 0.0, 0.0]], [far, across], (3, 2, 1))
        line = twist_stiffness(cluster_of([[1.0]], [[0.0]], [(0, 0, (1,), (-5.0, -5.0))], (3,)), 1.0, [[1.0]], self.TEMPERATURE)
        rows = (np.eye(2), [[0.0, 0.0]], [(0, 0, (1, 0), (-5.0, -5.0)), (0, 0, (0, 1), (0.0, 0.0))], (3, 2))
        loose = SpinModelSpec(
            "custom_spin_lattice", n_sites=4, custom_bonds=[(1, 2, -5.0), (2, 3, -5.0), (3, 1, -5.0)],
            site_positions=[[1.0, 4.0], [0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], metadata={"periodic_vectors": [[3.0, 0.0]]},
        )
        for name, source, right in (
            ("row", unit_cells_of_two_couplings(*row), twist_stiffness(cluster_of(*row), 3.0, [[1.0]], self.TEMPERATURE)),
            ("layer", unit_cells_of_two_couplings(*layer), twist_stiffness(cluster_of(*layer), 6.0, np.eye(3)[:2], self.TEMPERATURE)),
            ("loose spin", loose, line / 3.0), ("no coupling", unit_cells_of_two_couplings(*rows), 2.0 * line / 6.0),
        ):
            with self.subTest(name):
                result, told = monte_carlo(source, self.TEMPERATURE, 4000)
                found, error = float(result.spin_stiffness_2d_meV[0]), float(result.spin_stiffness_2d_err_meV[0])
                self.assertLess(abs(found - right) / error, 4.0, (found, right, error))
                self.assertLess(error, 0.06 * right)
                self.assertEqual(told, [])

    def test_strips(self):
        """
        A strip that is open on two sides has an area as well: the value is the same for a model and for a lattice from its unit cell. Negative control:
        for its length it is another one.
        """
        couplings = dict(J=-5.0, Jz=-2.5)
        bonds = [(0, 0, (1,)), (1, 1, (1,)), (0, 1, (0,)), (0, 1, (-1,))]  # definition: of two rows of the triangular lattice, to the right and upwards
        strip = cluster_of([[1.0, 0.0]], [[0.0, 0.0], [0.5, 0.5 * S3]], with_coupling(bonds, (-5.0, -2.5)), (3,))
        whole = twist_stiffness(strip, 1.0, [[1.0, 0.0]], self.TEMPERATURE)
        area, length = 3.0 * S3, 3.0  # analytic: six cells with the area sqrt(3) / 2, three steps along the strip
        tensors = with_coupling(NEXT, np.diag([-5.0, -5.0, -2.5]))
        for source in (
            SpinModelSpec("triangular_2d", l1=3, l2=2, bc_x="periodic", bc_y="open", **couplings),
            CrystalSpinGraph.from_unit_cell(TRIANGULAR, [[0.0, 0.0]], tensors, shape=(3, 2), bc=("periodic", "open")).to_spec(),
        ):
            with self.subTest(source.family):
                result, told = monte_carlo(source, self.TEMPERATURE)
                found, error = float(result.spin_stiffness_2d_meV[0]), float(result.spin_stiffness_2d_err_meV[0])
                self.assertLess(abs(found - whole / area) / error, 4.0, (found, whole / area, error))
                self.assertGreater(abs(found - whole / length) / error, 5.0)
                self.assertEqual(told, [])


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
        notes = {"periodic_vectors": [[12.0, 0.0]]}  # in another unit
        _, told = raman(SpinModelSpec("custom_spin_lattice", n_sites=n, custom_bonds=listed, site_positions=sites, metadata=notes), *light)
        self.assertTrue(len(told) == 1 and "Are they in the units of the site positions?" in told[0], told)

    def test_remarks_about_lattices_without_periods(self):
        """
        In a row all bonds have the same direction, and nothing has to be known about its ends, also if the distances differ. A strip of hexagons that is
        closed by bonds says that its periods are not known. An open one says nothing, nor does a piece of a triangular lattice with long bonds.
        """
        places = [[0.0, 0.0], [1.0, 0.0], [2.3, 0.0], [3.1, 0.0], [4.0, 0.0], [5.0, 0.0]]
        ring = [(k, (k + 1) % 6, 1.0) for k in range(6)]
        n, bonds = cluster_of([[1.0, 0.0]], [[0.0, 0.0]], [(0, 0, (1,), (1.0, 1.0))], (6,))
        twice = [(u, v, (1.0 if k % 2 else 0.6) * np.eye(3)) for k, (u, v, _) in enumerate(ring)]
        found, told = raman(SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=twice, site_positions=places), self.X, self.X)
        own = raman_weight(n, [(u, v, j[0, 0], j[0, 0], np.array([1.0, 0.0])) for u, v, j in twice], self.X, self.X)
        self.assertEqual(told, [])
        self.assertAlmostEqual(found, own, delta=1.0e-9)
        honeycomb = ([[S3, 0.0], [0.5 * S3, 1.5]], [[0.0, 0.0], [0.5 * S3, 0.5]], [(0, 1, (0, 0)), (1, 0, (1, 0)), (1, 0, (0, 1))])
        for closed in (True, False):
            _, told = raman(TestSpinWaves.strip(honeycomb, closed), self.X, self.X)
            self.assertEqual(["its periods are not known" in text for text in told if "degenerate" not in text], [True] * closed, told)
        piece = (TRIANGULAR, [[0.0, 0.0]], [*NEXT, *SECOND])  # with free ends, and couplings of one strength at two distances
        _, told = raman(TestSpinWaves.strip(piece, False), self.X, self.X)
        self.assertEqual([text for text in told if "degenerate" not in text], [])


class TestCoreHole(unittest.TestCase):
    """The potential of a core hole acts on every bond of its site."""

    HOLE, DAMPING, LINE, LOSSES = 2.0, 5.0, 0.3, np.linspace(0.5, 9.0, 18)

    def spin_flip(self, n, bonds, sites, q, doubled=False):
        """
        Spin-flip intensity of light from x to y by the formula of Kramers and Heisenberg: while the core hole is at a site, each bond `(u, v, J)` of this
        site has -HOLE S_u . S_v more. `doubled`: twice as much for the bonds weaker than 1.
        """
        cluster = ref.SpinCluster(n, [(u, v, j * np.eye(3)) for u, v, j in bonds])
        h = np.asarray(cluster.hamiltonian())
        energies, states = np.linalg.eigh(h)
        ground = states[:, energies - energies[0] < 1.0e-9]
        change = np.zeros(ground.shape, dtype=complex)
        for site in range(n):
            at_site = [(u, v, -self.HOLE * (2.0 if doubled and j < 1.0 else 1.0) * np.eye(3)) for u, v, j in bonds if site in (u, v)]
            hole = np.asarray(ref.SpinCluster(n, at_site).hamiltonian())
            between = np.linalg.inv((energies[0] + 1j * self.DAMPING) * np.eye(len(h)) - h - hole)
            turn = np.asarray(cluster.spin(site, 2))
            change += np.exp(-1j * np.dot(q, sites[site])) / math.sqrt(n) * 0.5 * (turn @ between + between @ turn) @ ground
        weights = np.mean(np.abs(states.conj().T @ change) ** 2, axis=1)
        excited = energies - energies[0] > 1.0e-8
        lines = self.LINE / math.pi / ((self.LOSSES[:, None] - energies[excited] + energies[0]) ** 2 + self.LINE**2)
        return lines @ weights[excited]

    def test_bonds_to_several_copies(self):
        """
        A bond to a site whose copies are equally near is one bond, and several bonds to one site are several, also in a list that names each of them. A
        coupling of zero is none. Negative control: with twice the potential on the weaker bonds the intensities are others, and for a list of the sums as
        well. A core hole that takes a part of each coupling does not ask how many bonds there are.
        """
        def intensity(source, q, hole=self.HOLE):
            return eq.compute_rixs_spectrum(
                source, q_vectors=[q], omega_in_meV=[0.0], omega_loss_meV=self.LOSSES, gamma_core_meV=self.DAMPING,
                eta_broadening_meV=self.LINE, core_hole_potential_meV=hole, method="kramers_heisenberg",
            ).rixs_spin_flip_per_meV[0, 0]

        ring = [(k, (k + 1) % 6, 1.0) for k in range(6)] + [(k, k + 3, 0.6) for k in range(3)]
        in_a_row = [[float(k), 0.0] for k in range(6)]
        honey_cell, honey = [[-0.5 * S3, -1.5], [0.5 * S3, -1.5]], [[0.0, 0.0], [0.0, 1.0]]
        third = [(0, 1, (1, 1)), (0, 1, (-1, 1)), (0, 1, (1, -1))]
        of_honey = with_coupling([(0, 1, (1, 0)), (0, 1, (0, 1)), (0, 1, (0, 0))], (1.0, 1.0)) + with_coupling(third, (0.6, 0.6))
        of_triangles = with_coupling(NEXT, (1.0, 1.0)) + with_coupling(SECOND, (0.3, 0.3))
        for name, crystal, shape, sources in (
            ("ring", None, None, [SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=ring, site_positions=in_a_row, metadata={"periodic_vectors": [[6.0, 0.0]]})]),
            ("honeycomb", (honey_cell, honey, of_honey), (2, 2), [SpinModelSpec("jkgamma_j3", l1=2, l2=2, J=1.0, K=0.0, Gamma=0.0, J3=0.6, boundary="torus")]),
            ("triangular", (TRIANGULAR, [[0.0, 0.0]], of_triangles), (3, 2), [SpinModelSpec("triangular_2d", l1=3, l2=2, J=1.0, J_prime=0.3, boundary="torus")]),
            ("square", ([[1.0, 0.0], [0.0, 1.0]], [[0.0, 0.0]], with_coupling([(0, 0, (1, 0)), (0, 0, (0, 1))], (1.0, 1.0))), (2, 2), []),
        ):
            sites, bonds, sums = in_a_row, ring, None
            if crystal is not None:
                sites = [np.array(c) @ np.array(crystal[0]) + p for c in np.ndindex(*shape) for p in np.array(crystal[1])]
                bonds = [b[:3] for b in cluster_of(*crystal, shape)[1]]
                given = dict(n_sites=len(sites), site_positions=np.array(sites).tolist(), metadata={"periodic_vectors": (np.diag(shape) @ np.array(crystal[0])).tolist()})
                each = SpinModelSpec("custom_spin_lattice", custom_bonds=bonds, **given)
                pairs = sorted({tuple(sorted(b[:2])) for b in bonds})
                sums = SpinModelSpec("custom_spin_lattice", custom_bonds=[(*p, sum(j for u, v, j in bonds if {u, v} == {*p})) for p in pairs], **given)
                again = CrystalSpinGraph(len(sites), bonds, site_positions=sites, optimize_1d_ordering=True).to_spec(metadata=given["metadata"])
                sources = [*sources, unit_cells_of_two_couplings(*crystal, shape), each, each.to_spin_graph(), again]
                if name == "square":
                    sources.append(dataclasses.replace(each, custom_bonds=[*bonds, (0, 3, 0.0)]))
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    np.testing.assert_allclose(intensity(each, [0.9, 0.4], None), intensity(sums, [0.9, 0.4], None), atol=1.0e-9)
            for q in ([0.9, 0.4], [1.7, -0.6]):
                right, other = (self.spin_flip(len(sites), bonds, sites, q, doubled) for doubled in (False, True))
                if name != "square":  # where all bonds are alike
                    self.assertGreater(float(np.max(np.abs(other - right))), 0.02 * float(np.max(right)))
                if sums is not None:
                    self.assertGreater(float(np.max(np.abs(intensity(sums, q) - right))), 0.02 * float(np.max(right)))
                for k, source in enumerate(sources):
                    with self.subTest(name, source=k, q=q), warnings.catch_warnings(record=True) as seen:
                        warnings.simplefilter("always")
                        np.testing.assert_allclose(intensity(source, q), right, rtol=0.0, atol=1.0e-6 * float(np.max(right)))
                        from_a_list = k >= len(sources) - 3 and name == "triangular"  # its two kinds of bonds join the same sites
                        self.assertEqual(any("has different ones between the same two sites" in str(w.message) for w in seen), from_a_list)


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

    def test_labels_and_places_that_were_changed(self):
        """
        The labels of the sublattices are free (a magnetic order has others), and a site can be written in any of its copies. Neither changes the steps of
        the bonds, the weight of the Raman lines or the stiffness. Sites that are really moved take the steps with them, and the specification says that the
        periods stay.
        """
        crystal = ([[S3, 0.0], [0.5 * S3, 1.5]], [[0.0, 0.0], [0.0, 1.0]])
        bonds, shape = [(0, 1, (0, 0)), (0, 1, (0, -1)), (0, 1, (1, -1))], (3, 1)
        spec, magnet = (unit_cells_of_two_couplings(*crystal, with_coupling(bonds, (j, j)), shape) for j in (1.0, -5.0))
        light = (TestRaman.TILTED, TestRaman.Y)
        weight = raman_weight(*cluster_of(*crystal, with_coupling(bonds, (1.0, 1.0)), shape), *light)
        stiffness = monte_carlo(magnet, 20.0, 1000)[0].spin_stiffness_2d_meV
        places = np.array(spec.site_positions)
        copies = places + np.outer([0, 0, 1, 0, -2, 0], 3.0 * np.array(crystal[0][0]))
        for name, change in (
            ("stripes", {"sublattice_labels": [0, 1, 1, 0, 0, 1]}), ("one label", {"sublattice_labels": [0] * 6}),
            ("other names", {"sublattice_labels": [1, 0] * 3}), ("six labels", {"sublattice_labels": [*range(6)]}),
            ("other copies", {"site_positions": copies.tolist()}), ("one step for all", {"site_positions": (places + [7.0, 0.3]).tolist()}),
        ):
            with self.subTest(name), warnings.catch_warnings():
                warnings.simplefilter("error")
                changed, other = (dataclasses.replace(x, **change) for x in (spec, magnet))
                steps = [[step for *_, step in x.to_spin_graph().single_bonds] for x in (spec, changed)]
                np.testing.assert_allclose(*steps, atol=1.0e-12)
                self.assertAlmostEqual(raman(changed, *light)[0] / weight, 1.0, delta=1.0e-6)
                np.testing.assert_allclose(monte_carlo(other, 20.0, 1000)[0].spin_stiffness_2d_meV, stiffness, rtol=1.0e-9)
        turned = places @ np.array([[0.6, 0.8], [-0.8, 0.6]])
        one_moved = places + np.outer([0, 0, 0, 1, 0, 0], [0.1, 0.0])
        for name, moved in (("another unit", 3.0 * places), ("turned", turned), ("one site moved", one_moved)):
            with self.subTest(name):
                with self.assertWarnsRegex(UserWarning, "whose periods are kept"):
                    changed = dataclasses.replace(spec, site_positions=moved.tolist(), sublattice_labels=[0] * 6)
                if name == "one site moved":
                    for (u, v, _, before), (*_, now) in zip(spec.to_spin_graph().single_bonds, changed.to_spin_graph().single_bonds):
                        np.testing.assert_allclose(now, before + np.array([0.1, 0.0, 0.0]) * ((v == 3) - (u == 3)), atol=1.0e-12)
        row = CrystalSpinGraph.from_unit_cell([[1.0]], [[0.0]], [(0, 0, (1,), 1.0)], shape=(4,), bc="open").to_spec()
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # a lattice with free ends has no periods that could be wrong
            longer = dataclasses.replace(row, site_positions=[[0.0], [1.0], [2.0], [7.0]])  # the last site by the length of the row, which is no period
        distances = [1.0, 1.0, 5.0]  # analytic: those of the sites
        np.testing.assert_allclose([step[0] for *_, step in longer.to_spin_graph().single_bonds], distances, atol=1.0e-12)

    def test_periods_given_for_a_lattice_from_its_unit_cell(self):
        """
        The sites of such a lattice in another unit, turned or mirrored, with the periods that belong to them: the bonds turn as well, for a row of sites
        in the plane, whose bonds lead to copies of the same site, and for a crystal with two sites in a cell. The periods can be other sums or have few
        digits; a row of sites does not show how it was turned, and sums are then not recognized. Periods that are not those of the lattice count, too, and
        this is said. Negative control: for the periods of the unit cell the spin waves are others.
        """
        bonds, waves = with_coupling(NEXT, -1.0) + with_coupling(SECOND, -0.3), np.array(TestSpinWaves.WAVES)
        honeycomb = ([[S3, 0.0], [0.5 * S3, 1.5]], [[0.0, 0.0], [0.5 * S3, 0.5]], [(0, 1, (0, 0), -1.0), (1, 0, (1, 0), -0.6), (1, 0, (0, 1), -0.3)])
        turn, mirror = np.array([[0.6, 0.8], [-0.8, 0.6]]), np.diag([1.0, -1.0])
        for crystal, shape in ((honeycomb, (2, 3)), ((TRIANGULAR, [[0.0, 0.0]], bonds), (1, 3)), ((TRIANGULAR, [[0.0, 0.0]], bonds), (3, 2))):
            graph, periods = unit_cells(*crystal, shape), np.diag(shape) @ np.array(crystal[0])
            places, right = np.array(graph.site_positions)[:, :2], magnons(*crystal, waves, shape)
            for name, change, sums, digits in (
                ("another unit", 3.5 * np.eye(2), np.eye(2), 12), ("turned", turn, np.eye(2), 12), ("mirrored, in another unit", 0.4 * mirror, np.eye(2), 12),
                ("other order", np.eye(2), mirror[::-1], 12), ("few digits", 3.5 * turn, np.eye(2), 3),
                ("long sums", 3.5 * turn, np.array([[1.0, 0.0], [9.0, 1.0]]), 12),
            ):
                sites, given = ((x @ change).round(digits).tolist() for x in (places, sums @ periods))
                notes, row = {"periodic_vectors": given}, 1 in shape
                if name == "long sums" and row:
                    with self.subTest(name, shape=shape), self.assertWarnsRegex(UserWarning, "in the order of the vectors of the unit cell"):
                        graph.to_spec(site_positions=sites, metadata=notes)
                    continue
                first = graph.to_spec(site_positions=sites, metadata=notes)
                twice, double = ((2.0 * np.array(x)).tolist() for x in (sites, given))
                if name != "other order":  # the lattice has the periods as they were given
                    np.testing.assert_allclose(np.diag(shape) @ np.array(first.metadata["unit_cell_info"]["bravais_vectors"])[:, :2], np.linalg.inv(sums) @ given, atol=1.0e-12)
                for way, make in (
                    ("to_spec", lambda: first),
                    ("changed twice", lambda: dataclasses.replace(first, site_positions=twice, metadata={**first.metadata, "periodic_vectors": double})),
                    ("replace", lambda: dataclasses.replace(graph.to_spec(), site_positions=sites, metadata={**graph.to_spec().metadata, **notes})),
                    ("there and back", lambda: graph.to_spec(site_positions=sites, metadata=notes).to_spin_graph().to_spec()),
                    ("file", lambda: SpinModelSpec.from_dict(json.loads(json.dumps(graph.to_spec(site_positions=sites, metadata=notes).to_dict())))),
                    ("copy in a field", lambda: dataclasses.replace(graph.to_spec(site_positions=sites, metadata=notes), hz=0.5)),
                ):
                    if name == "other order" and way == "changed twice" and row:
                        with self.subTest(name, way=way, shape=shape), self.assertWarnsRegex(UserWarning, "are not the periods of the unit cell"):
                            make()
                        continue
                    with self.subTest(name, way=way, shape=shape), warnings.catch_warnings():
                        warnings.simplefilter("error")
                        found, told = spin_waves(make(), waves @ np.linalg.inv(change).T * (0.5 if way == "changed twice" else 1.0))
                        np.testing.assert_allclose(found - (0.5 if way == "copy in a field" else 0.0), right, rtol=0.0, atol=1.0e-8 if digits == 12 else 2.0e-2)
                        self.assertEqual(told, [])
            with self.subTest("other periods", shape=shape), self.assertWarnsRegex(UserWarning, "are not the periods of the unit cell") as seen:
                other = graph.to_spec(metadata={"periodic_vectors": []})
            self.assertEqual("own copy" in str(seen.warning), shape[0] == 1)
            self.assertNotIn("unit_cell_info", other.metadata)
        with self.assertRaisesRegex(ValueError, "two sites of the cluster have the same place"):  # those of one cell
            spin_waves(graph.to_spec(metadata={"periodic_vectors": TRIANGULAR}), waves)
        with self.assertWarnsRegex(UserWarning, "give their periods"):
            kept = graph.to_spec(site_positions=(3.5 * places).tolist())
        self.assertGreater(np.max(np.abs(spin_waves(kept, waves / 3.5)[0] - right)), 0.1 * np.max(right))
        summed = [(u, v, j) for u, v, j, _ in graph.bonds]
        for key, given, as_list in (
            ("lattice_vectors", TRIANGULAR, None), ("lattice_vectors", periods.tolist(), None), ("periodic_vectors", periods, None),
            ("lattice_vectors", TRIANGULAR[::-1], None), ("lattice_vectors", periods[::-1].tolist(), None), ("periodic_vectors", periods[::-1], None),
            ("periodic_vectors", [], []), ("periodic_vectors", [[3.0, 0.0], [0.5, 2.0]], [[3.0, 0.0], [0.5, 2.0]]), ("periodic_vectors", [[3.0, 0.0]], [[3.0, 0.0]]),
        ):
            with self.subTest(key=key, given=given), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                spec, expected = graph.to_spec(metadata={key: given}), right
                if as_list is not None:
                    plain = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=summed, site_positions=places.tolist(), metadata={"periodic_vectors": as_list})
                    expected = spin_waves(plain, waves)[0]
                    self.assertGreater(np.max(np.abs(expected - right)), 0.02 * np.max(right))
                np.testing.assert_allclose(spin_waves(spec, waves)[0], expected, atol=1.0e-9)
                self.assertEqual([("are not the periods of the unit cell" in str(w.message)) for w in seen], [True] * (as_list is not None))
        for given in ([[3.0, 0.0], [0.5, 2.0]], [[1.0, 0.0], [0.0, S3]], (3.5 * np.array(TRIANGULAR)).tolist(), [[3.0, 0.0]], []):
            with self.subTest(lattice_vectors=given), self.assertWarnsRegex(UserWarning, "are neither the periods of this lattice nor the vectors of its unit cell"):
                described = graph.to_spec(metadata={"lattice_vectors": given})
            np.testing.assert_allclose(spin_waves(described, waves)[0], right, atol=1.0e-9)
        written = graph.to_spec().to_dict()
        del written["metadata"]["unit_cell_info"]["sublattices"]  # by an older version: only the periods show whether the lattice is the one before
        written["metadata"]["periodic_vectors"] = periods[::-1].tolist()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            np.testing.assert_allclose(spin_waves(SpinModelSpec.from_dict(written), waves)[0], right, atol=1.0e-9)
        written["metadata"]["periodic_vectors"] = (2.0 * periods).tolist()
        with self.assertWarnsRegex(UserWarning, "are not the periods of the unit cell"):
            SpinModelSpec.from_dict({**written, "site_positions": (2.0 * places).tolist()})
        del written["metadata"]["periodic_vectors"]
        for far_off, count in ((0.004, 0), (0.1, 1)):  # few digits are no move
            with self.subTest("older version, one site moved", by=far_off), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                SpinModelSpec.from_dict({**written, "site_positions": (places + np.outer(np.arange(len(places)) == 1, [far_off, 0.0])).tolist()})
                self.assertEqual(["whose periods are kept" in str(w.message) for w in seen], [True] * count)
        incomplete = {"unit_cell_info": {"cell_coords": written["metadata"]["unit_cell_info"]["cell_coords"]}}  # somebody's own notes
        self.assertEqual(SpinModelSpec.from_dict({**written, "metadata": incomplete}).metadata["unit_cell_info"], incomplete["unit_cell_info"])
        for given in (6.0, "abc", [["a", 0.0]]):
            with self.assertRaisesRegex(ValueError, "must be a list of vectors"):
                graph.to_spec(metadata={"periodic_vectors": given})
        for key, given in (("periodic_vectors", periods), ("lattice_vectors", np.array(TRIANGULAR))):  # a generator can be read once
            np.testing.assert_allclose(spin_waves(graph.to_spec(metadata={key: (v for v in given)}), waves)[0], right, atol=1.0e-9)
        for given in ([[3.0, 0.0], [6.0, 0.0]], [[0.0, 0.0], [0.0, 3.0]]):
            with self.assertRaisesRegex(ValueError, "independent vectors"):
                spin_waves(graph.to_spec(metadata={"periodic_vectors": given}), waves)
        row = CrystalSpinGraph.from_unit_cell([[1.0]], [[0.0]], [(0, 0, (1,), -1.0), (0, 0, (2,), -0.3)], shape=(3,))
        own = magnons([[1.0]], [[0.0]], [(0, 0, (1,), -1.0), (0, 0, (2,), -0.3)], [[0.3], [1.0]], (3,))
        found, told = spin_waves(row.to_spec(site_positions=[0.0, 2.0, 4.0], metadata={"periodic_vectors": [6.0]}), [[0.15], [0.5]])  # lists of numbers
        np.testing.assert_allclose(found, own, atol=1.0e-9)
        self.assertEqual(told, [])

    def test_turned_lattices_with_equal_sides(self):
        """
        Several turns map the periods of a square or a honeycomb onto themselves. The sites of a cluster show which one it was, in whatever order the periods
        are given, also if each is written in another copy. For one cell only the order of the periods tells: this is noted, and a list that can also be the
        lattice before, with its periods in another order, gives a warning if the bonds depend on it. Negative control: another turn of the same lattice has
        other spin waves.
        """
        square = (np.eye(2).tolist(), [[0.0, 0.0]])
        rows, equal = [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.3)], [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -1.0)]
        diagonal = [*equal, (0, 0, (1, 1), -0.5)]
        honeycomb = ([[S3, 0.0], [0.5 * S3, 1.5]], [[0.0, 0.0], [0.5 * S3, 0.5]], [(0, 1, (0, 0), -1.0), (1, 0, (1, 0), -0.6), (1, 0, (0, 1), -0.3)])
        quarter, swap, mirror, third = np.array([[0.0, 1.0], [-1.0, 0.0]]), np.eye(2)[::-1], np.diag([1.0, -1.0]), np.array([[-0.5, 0.5 * S3], [-0.5 * S3, -0.5]])
        slanted, waves, known, noted, doubt = np.array([[0.6, 0.8], [-0.8, 0.6]]), np.array(TestSpinWaves.WAVES), "", "were taken in the order", "in another order"
        for name, crystal, shape, change, order, told in (
            ("sites tell", (*square, rows), (3, 3), quarter, np.eye(2), known), ("sites tell, other order", (*square, rows), (3, 3), quarter, swap, known),
            ("the same periods", (*square, rows), (3, 3), swap, swap, known), ("honeycomb", honeycomb, (2, 2), third, np.eye(2), known),
            ("honeycomb, mirrored, other order", honeycomb, (2, 2), 2.0 * mirror, swap, known), ("one cell", (*square, rows), (1, 1), slanted, np.eye(2), noted),
            ("one cell in another unit", (*square, rows), (1, 1), 2.5 * quarter, np.eye(2), noted), ("equal bonds", (*square, equal), (1, 1), quarter, np.eye(2), known),
            ("equal bonds, in another unit", (*square, equal), (1, 1), 1.5 * slanted, np.eye(2), noted),
            ("sides not quite equal", ([[1.0, 0.0], [0.0, 1.005]], [[0.0, 0.0]], rows), (1, 1), quarter, np.eye(2), noted), ("2 x 2, mirrored", (*square, diagonal), (2, 2), mirror, np.eye(2), known),
            ("one diagonal", (*square, diagonal), (3, 3), quarter, np.eye(2), known), ("one diagonal, one cell", (*square, diagonal), (1, 1), mirror, np.eye(2), doubt),
            ("only turned?", (*square, rows), (1, 1), quarter, np.eye(2), doubt), ("only another order?", (*square, rows), (1, 1), np.eye(2), swap, doubt),
        ):
            with self.subTest(name), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                graph, right = unit_cells(*crystal, shape), magnons(*crystal, waves @ change.T, shape)
                sites, periods = np.array(graph.site_positions)[:, :2] @ change + [0.3, -0.2], order @ np.diag(shape) @ np.array(crystal[0]) @ change
                spec = graph.to_spec(site_positions=sites.tolist(), metadata={"periodic_vectors": periods.tolist()})
                found, _ = spin_waves(spec, waves)
                cell = spec.metadata["unit_cell_info"]  # its vectors and the places in it are those of the sites, up to whole periods and a common step
                places = np.array(cell["cell_coords"]) @ np.array(cell["bravais_vectors"])[:, :2] + np.array(cell["sublattice_positions"])[cell["sublattices"], :2]
                away = (places - places[0] - sites + sites[0]) @ np.linalg.inv(periods)
                np.testing.assert_allclose(away, np.rint(away), atol=1.0e-9)
                self.assertEqual([doubt in str(w.message) for w in seen], [True] * (told == doubt))
                self.assertEqual([told in note for note in spec._unused_input_notes], [True] * (told != known))
                if name not in ("only turned?", "one diagonal, one cell"):
                    np.testing.assert_allclose(found, right, atol=1.0e-8)
                else:
                    self.assertGreater(np.max(np.abs(found - right)), 0.1 * np.max(right))
        graph, one = unit_cells(*square, rows, (3, 3)), unit_cells(*square, rows, (1, 1))
        sites, periods = np.array(graph.site_positions)[:, :2] @ quarter, 3.0 * quarter
        copies = np.outer(np.arange(9) % 3 - 1, periods[0]) + np.outer(np.arange(9) // 3, periods[1])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for order in (np.eye(2), swap):
                written_elsewhere = graph.to_spec(site_positions=(sites + copies).tolist(), metadata={"periodic_vectors": (order @ periods).tolist()})
                np.testing.assert_allclose(spin_waves(written_elsewhere, waves)[0], magnons(*square, rows, waves @ quarter.T, (3, 3)), atol=1.0e-8)
            few_digits = one.to_spec(metadata={"periodic_vectors": [[1.0004, 0.0], [0.0, 1.0]]})  # definition: one cell, with a small error
        self.assertEqual(few_digits._unused_input_notes, one.to_spec()._unused_input_notes)
        # only the list of all ways to turn the lattice finds these: the sites are in other copies, and the cell has a long side, or its sides are rounded
        long_side = ([[1.0, 0.0], [3.0, 1.0]], [[0.0, 0.0]], [(0, 0, (1, 0), -1.0), (0, 0, (-3, 1), -0.3)])  # a quarter turn leads its first vector to (-3, 1)
        sixth, in_angstrom = np.array([[0.5, 0.5 * S3], [-0.5 * S3, 0.5]]), (3.2137 * np.array(TRIANGULAR)).tolist()
        for name, crystal, turn, unit, decimals in (("a long side", long_side, quarter, 1.0, 15), ("two decimals", (in_angstrom, [[0.0, 0.0]], rows), sixth, 3.2137, 2)):
            graph, periods = unit_cells(*crystal, (3, 3)), 3.0 * np.array(crystal[0]) @ turn
            places = np.array(graph.site_positions)[:, :2] @ turn + np.outer(np.arange(9) % 3 - 1, periods[0]) + np.outer(np.arange(9) // 3, periods[1])
            right, before = (magnons(*crystal, x / unit, (3, 3)) for x in (waves @ turn.T, waves))
            self.assertGreater(np.max(np.abs(before - right)), 0.05 * np.max(right))
            with self.subTest(name), warnings.catch_warnings():
                warnings.simplefilter("error")
                sites, given = (np.round(x, decimals).tolist() for x in (places, periods[::-1]))
                spec = graph.to_spec(site_positions=sites, metadata={"periodic_vectors": given})
                self.assertLess(np.max(np.abs(spin_waves(spec, waves / unit)[0] - right)), 0.02 * np.max(right) if decimals < 9 else 1.0e-8)

    def test_sites_in_other_copies_with_the_same_periods(self):
        """
        With the list of periods that the lattice has, sites that are written in other copies change nothing, and nothing is said. On two cells these sites
        also fit a lattice that was mirrored: it has the periods with other signs, and this is taken if they are given so, with a note if only the signs tell.
        Without the periods the same is taken, and a note says that the lattice could have been mirrored. Negative control: that lattice has other spin waves.
        """
        ring, square = [(0, 0, (1,), (-1.0, 0.5))], with_coupling([(0, 0, (1, 0)), (0, 0, (0, 1))], -1.0) + with_coupling([(0, 0, (1, 1))], -0.6)
        for name, crystal, shape, mirror in (
            ("ring", ([[1.0]], [[0.0]], ring), (2,), np.diag([-1.0])), ("square", (np.eye(2).tolist(), [[0.0, 0.0]], square), (2, 2), np.diag([-1.0, 1.0])),
        ):
            graph, waves, periods = unit_cells(*crystal, shape), np.array(TestSpinWaves.WAVES)[:, : len(shape)], np.diag(np.array(shape, dtype=float))
            places = np.array(graph.site_positions)[:, : len(shape)]
            right, mirrored = (magnons(*crystal, x, shape) for x in (waves, waves @ mirror))
            self.assertGreater(np.max(np.abs(right - mirrored)), 0.1 * np.max(right))
            for way, sites, given, expected in (
                ("other side", places @ mirror, periods, right), ("all by one period", places - periods[0], periods, right),
                ("each another", places - np.outer(np.arange(len(places)) % 3, periods[-1]), periods, right), ("mirrored", places @ mirror, periods @ mirror, mirrored),
            ):
                with self.subTest(name, way=way), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    spec = graph.to_spec(site_positions=sites.tolist(), metadata={"periodic_vectors": given.tolist()}, hz=0.5)  # the moments stay along z
                    np.testing.assert_allclose(spin_waves(spec, waves)[0], 0.5 + expected, atol=1.0e-9)
                    self.assertEqual(["alone do not show" in note for note in spec._unused_input_notes], [True] * (name == "ring" and way == "mirrored"))
                    if way != "mirrored":
                        spec = graph.to_spec(site_positions=sites.tolist(), hz=0.5)
                        np.testing.assert_allclose(spin_waves(spec, waves)[0], 0.5 + right, atol=1.0e-9)
                        known = ["turned or mirrored so that its periods are the same" in note for note in spec._unused_input_notes]
                        self.assertEqual(known, [True] * (way != "all by one period"))
            # the sites as they were, and the periods with other signs: four of them show that nothing was mirrored, two do not
            with self.subTest(name, way="other signs"), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                spec = graph.to_spec(site_positions=places.tolist(), metadata={"periodic_vectors": (periods @ mirror).tolist()}, hz=0.5)
                np.testing.assert_allclose(spin_waves(spec, waves)[0], 0.5 + right, atol=1.0e-9)
                self.assertEqual(["do not show whether the lattice was turned" in str(w.message) for w in seen], [True] * (name == "ring"))
                self.assertEqual(len(spec._unused_input_notes), len(seen))
        # turned, with the sites in those copies that look like the mirror image: periods in the order of the cell count more than what the sites look like
        turn, waves = np.array([[0.6, 0.8], [-0.8, 0.6]]), np.array(TestSpinWaves.WAVES)
        right, mirrored = (magnons(*crystal, waves @ turn.T @ x, shape) for x in (np.eye(2), mirror))
        self.assertGreater(np.max(np.abs(right - mirrored)), 0.1 * np.max(right))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            spec = graph.to_spec(site_positions=(places @ mirror @ turn).tolist(), metadata={"periodic_vectors": (periods @ turn).tolist()})
        np.testing.assert_allclose(spin_waves(spec, waves)[0], right, atol=1.0e-9)
        self.assertEqual(["alone do not show" in note for note in spec._unused_input_notes], [True])

    def test_three_sites_written_far_apart(self):
        """
        Two steps back lead three sites of a ring to the same places as one step on, and so do four steps on. They can also be sites in another unit: they are
        taken as copies, with the period as before, turned or stretched, and a warning asks for the units. Ten steps on are another unit. Sites far apart that
        have another form are copies, and nothing is said.
        """
        ring, turn, waves = [(0, 0, (1, 0), -1.0), (0, 0, (2, 0), -0.3)], np.array([[0.6, 0.8], [-0.8, 0.6]]), np.array(TestSpinWaves.WAVES)
        graph, ring_as_before = CrystalSpinGraph.from_unit_cell([[1.0, 0.0]], [[0.0, 0.0]], [(a, b, s[:1], j) for a, b, s, j in ring], shape=(3,)), np.eye(2)
        for change in (ring_as_before, turn, 1.3 * turn):
            right = flipped_spin(np.eye(2) @ change, [[0.0, 0.0]], ring, waves, (3, 1), free=(1,))
            for steps, told in (((0, 1, 2), False), ((0, -2, -4), True), ((0, 4, 8), True), ((0, 13, -10), False), ((0, 10, 20), True)):
                with self.subTest(change=change.tolist(), steps=steps), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    sites, period = np.outer(steps, change[0]), 3.0 * change[:1]
                    spec = graph.to_spec(site_positions=sites.tolist(), metadata={"periodic_vectors": period.tolist()})
                    surely = steps[1] == 10 and change is not ring_as_before
                    self.assertEqual([("are not the periods" if surely else "in another unit of length") in str(w.message) for w in seen], [True] * told)
                    if not surely:
                        np.testing.assert_allclose(spin_waves(spec, waves)[0], right, atol=1.0e-9)
        for steps, told in (((0, 1, 2), False), ((0, -2, -4), True)):  # the period with the other sign
            with self.subTest("other sign", steps=steps), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                spec = graph.to_spec(site_positions=np.outer(steps, [1.0, 0.0]).tolist(), metadata={"periodic_vectors": [[-3.0, 0.0]]})
                self.assertEqual(["in another unit of length" in str(w.message) for w in seen], [True] * told)
                self.assertEqual(len(spec._unused_input_notes), len(seen))
                np.testing.assert_allclose(spin_waves(spec, waves)[0], flipped_spin(np.eye(2), [[0.0, 0.0]], ring, waves, (3, 1), free=(1,)), atol=1.0e-9)
        four = CrystalSpinGraph.from_unit_cell([[1.0, 0.0]], [[0.0, 0.0]], [(a, b, s[:1], j) for a, b, s, j in ring], shape=(4,))
        with self.subTest("four sites, five times as far apart"), self.assertWarnsRegex(UserWarning, "are not the periods"):  # that is surely another unit
            four.to_spec(site_positions=(5.0 * np.outer(range(4), turn[0])).tolist(), metadata={"periodic_vectors": (4.0 * turn[:1]).tolist()})
        # the second site lies in the next cell, and its mirror image three periods from where it was: it is taken where it is
        graph = CrystalSpinGraph.from_unit_cell([[1.0]], [[0.0], [1.5]], [(0, 1, (0,), -1.0), (1, 0, (2,), -0.3)], shape=(1,))
        right = flipped_spin(np.diag([-1.0, 1.0]), [[0.0, 0.0], [-1.5, 0.0]], [(0, 1, (0, 0), -1.0), (1, 0, (2, 0), -0.3)], waves, (1, 1), free=(1,))
        with self.subTest("mirror image"), warnings.catch_warnings():
            warnings.simplefilter("error")
            spec = graph.to_spec(site_positions=[[0.0], [-1.5]], metadata={"periodic_vectors": [[1.0]]})
            np.testing.assert_allclose(spin_waves(spec, waves[:, :1])[0], right, atol=1.0e-9)
        # three spins at two places: the second place, written two periods further, is nine times as far away as before, which can also be another unit
        cell, places, bonds = [[4.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]], [(0, 2, (0, 0), -1.0), (2, 1, (1, 0), -0.4), (0, 1, (0, 0), -0.2)]
        graph = CrystalSpinGraph.from_unit_cell(cell[:1], places, [(a, b, s[:1], j) for a, b, s, j in bonds], shape=(1,))
        right = flipped_spin(np.array(cell) @ turn, np.array(places) @ turn, bonds, waves, (1, 1), free=(1,))
        with self.subTest("three spins at two places"), self.assertWarnsRegex(UserWarning, "in another unit of length"):
            sites = (np.array(places) + [[0.0, 0.0], [0.0, 0.0], [8.0, 0.0]]) @ turn
            spec = graph.to_spec(site_positions=sites.tolist(), metadata={"periodic_vectors": (np.array(cell)[:1] @ turn).tolist()})
            np.testing.assert_allclose(spin_waves(spec, waves)[0], right, atol=1.0e-9)

    def test_stretched_lattices(self):
        """
        Sites and periods that were stretched, sheared and turned together, the periods in the order of the vectors of the unit cell: the bonds follow, for
        the periods of the cluster and for the vectors of one cell, and also if sites moved within their cell. Where the sites do not show the change there
        is a note, and a warning if the cell gets another form. Negative control: the spin waves of the lattice before are others.
        """
        far = with_coupling(NEXT, -1.0) + with_coupling(SECOND, -0.3)
        triangular = (TRIANGULAR, [[0.0, 0.0]], far)
        honeycomb = ([[S3, 0.0], [0.5 * S3, 1.5]], [[0.0, 0.0], [0.5 * S3, 0.5]], [(0, 1, (0, 0), -1.0), (1, 0, (1, 0), -0.6), (1, 0, (0, 1), -0.3)])
        cube = (np.eye(3).tolist(), [[0.0] * 3], [(0, 0, (1, 0, 0), -1.0), (0, 0, (0, 1, 0), -0.5), (0, 0, (1, 1, 1), -0.3), (0, 0, (0, 0, 2), -0.2)])
        flat, deep = np.array(TestSpinWaves.WAVES), np.array([[0.3, 0.2, 0.5], [1.0, -0.4, 0.1]])
        turn, sheared = np.array([[0.6, 0.8], [-0.8, 0.6]]), np.array([[1.1, 0.1, 0.0], [0.0, 0.8, 0.2], [-0.1, 0.0, 1.3]])
        for name, crystal, shape, change, shown in (
            ("half a percent", triangular, (3, 3), np.diag([1.005, 1.0]), True), ("one percent", triangular, (3, 3), np.diag([1.009, 1.0]), True),
            ("along x", triangular, (3, 3), np.diag([1.3, 1.0]), True), ("sheared", honeycomb, (2, 2), np.array([[1.0, 0.25], [0.1, 0.9]]), True),
            ("turned, in another unit", honeycomb, (2, 1), 3.1 * np.diag([1.1, 0.9]) @ turn, True), ("in space", cube, (2, 2, 2), sheared, True),
            ("a row", triangular, (4, 1), np.diag([1.0, 1.2]), False), ("one cell", triangular, (1, 1), np.diag([1.2, 1.0]), False),
            ("turned, hardly stretched", triangular, (2, 2), turn @ np.diag([1.006, 1.0]), True),
            ("long and flat", triangular, (4, 1), np.diag([1.8, 0.4]), False), ("narrow and high", triangular, (1, 3), np.diag([0.3, 1.5]), False),
        ):
            graph, waves = unit_cells(*crystal, shape), deep if len(shape) == 3 else flat
            sites, cell = np.array(graph.site_positions)[:, : len(shape)] @ change, np.array(crystal[0]) @ change
            right = magnons(cell, np.array(crystal[1]) @ change, crystal[2], waves, shape)
            self.assertGreater(np.max(np.abs(magnons(*crystal, waves, shape) - right)), 1.0e-3 * np.max(right))
            for key, given in (("periodic_vectors", np.diag(shape) @ cell), ("lattice_vectors", cell)):
                with self.subTest(name, key=key), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    spec = graph.to_spec(site_positions=sites.tolist(), metadata={key: given.tolist()})
                    self.assertEqual(["Are they in that order?" in str(w.message) for w in seen], [True] * (name in ("long and flat", "narrow and high")))
                    np.testing.assert_allclose(spin_waves(spec, waves)[0], right, atol=1.0e-9)
                    self.assertEqual(["alone do not show how this lattice was turned or stretched" in x for x in spec._unused_input_notes], [True] * (not shown))
            if name == "sheared":  # the second site of each cell moved as well: this changes the phases of its spins, not the energies
                second = np.array(graph.sublattice_labels) == 1
                not_its_places = "site positions are not those of the unit cell"
                for far_off, told in ((0.02, not_its_places), (0.08, not_its_places), (0.4, "are not the periods of the unit cell")):
                    with self.subTest("sites moved in the cell", by=far_off), self.assertWarnsRegex(UserWarning, told):
                        moved = (sites + np.outer(second, far_off * cell[0])).tolist()
                        spec = graph.to_spec(site_positions=moved, metadata={"periodic_vectors": (np.diag(shape) @ cell).tolist()})
                        if far_off < 0.1:
                            np.testing.assert_allclose(spin_waves(spec, waves)[0], right, atol=1.0e-9)
        # the vectors of one cell are those of before within one percent, and the sites of three cells in a column follow: nothing is in doubt
        high, shape = np.diag([1.0, 1.0, 1.6]), (1, 1, 3)
        small = np.array([[0.986, 0.011, 0.005], [0.011, 1.011, 0.008], [0.005, 0.008, 1.002]])
        graph, right = unit_cells(high.tolist(), *cube[1:], shape), magnons(high @ small, [[0.0] * 3], cube[2], deep, shape)
        with self.subTest("a column, hardly stretched"), warnings.catch_warnings():
            warnings.simplefilter("error")
            spec = graph.to_spec(site_positions=(graph.site_positions @ small).tolist(), metadata={"lattice_vectors": (high @ small).tolist()})
            np.testing.assert_allclose(spin_waves(spec, deep)[0], right, atol=1.0e-9)
            self.assertEqual(spec._unused_input_notes, ())

    def test_lattices_with_free_ends(self):
        """
        A lattice with free ends has no periods that a warning could ask for, in whatever unit its sites are (the difference of 9.6 and 6.4 is not 3.2 to
        the last digit). A strip can be mirrored, and a ladder turned about its length, while the period along it stays. Negative control: a period that
        the bonds do not have is noticed.
        """
        square = with_coupling([(0, 0, (1, 0)), (0, 0, (0, 1))], -1.0) + with_coupling([(0, 0, (1, 1))], -0.4)
        for name, cell, bonds, shape in (
            ("chain", [[0.1]], [(0, 0, (1,), -1.0)], (6,)), ("square", [[3.2, 0.0], [0.0, 3.2]], square, (4, 4)), ("triangular", TRIANGULAR, with_coupling(NEXT, -1.0), (3, 3)),
        ):
            with self.subTest(name), warnings.catch_warnings():
                warnings.simplefilter("error")
                places, waves = [[0.0] * len(cell)], [[0.7] * len(cell)]
                found, told = spin_waves(CrystalSpinGraph.from_unit_cell(cell, places, bonds, shape=shape, bc="open").to_spec(), waves)
                np.testing.assert_allclose(found, flipped_spin(cell, places, bonds, waves, shape, free=range(len(cell))), atol=1.0e-9)
                self.assertEqual(told, [])
        rows = CrystalSpinGraph.from_unit_cell([[1.0, 0.0], [0.0, 0.05]], [[0.0, 0.0]], [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.3)], shape=(4, 2), bc=("periodic", "open"))
        flat = np.array(rows.site_positions)[:, :2] * [1.0, 0.0]  # two rows, close to each other, are put into one
        waves = np.array(TestSpinWaves.WAVES)
        own = flipped_spin(np.diag([1.0, 0.0]), [[0.0, 0.0]], [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.3)], waves, (4, 2), free=(1,))
        for unit in (1.0, 0.1):
            with self.subTest("two rows in one", unit=unit), self.assertWarnsRegex(UserWarning, "are not those of the unit cell"):
                spec = rows.to_spec(site_positions=(unit * flat).tolist(), metadata={"periodic_vectors": [[4.0 * unit, 0.0]]})
            np.testing.assert_allclose(spin_waves(spec, waves / unit)[0], own, atol=1.0e-9)
        pair = CrystalSpinGraph.from_unit_cell([[1.0]], [[0.0], [0.0]], [(0, 1, (0,), -1.0)], shape=(1,), bc="open")  # of spins at one place, then moved apart
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for notes in ({}, {"periodic_vectors": []}):
                np.testing.assert_allclose(spin_waves(pair.to_spec(site_positions=[[0.0], [0.4]], metadata=notes), [[0.7]])[0], [[0.0, 1.0]], atol=1.0e-9)
        ring = CrystalSpinGraph.from_unit_cell([[1.0]], [[0.0]], [(0, 0, (1,), -1.0)], shape=(4,)).to_classical_spin_lattice(energy_unit="meV")
        for period, count in ((4.0, 0), (5.0, 1)):
            model = eq.LinearSpinWaveModel.from_classical_lattice(ring, periodic_vectors=[[period]])
            self.assertEqual(["do not lead to copies of its sites" in x for x in model.remarks], [True] * count)
        ladder = ([[1.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [0.2, 1.9, 0.0]], [(0, 0, (1,), -1.0), (1, 1, (1,), -1.0), (0, 1, (0,), -0.5), (0, 1, (1,), -0.3)])
        about_x, apart = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]), np.diag([1.0, 1.5, 1.0])
        for name, crystal, shape, ends, change, waves in (
            ("ladder turned about its legs", ladder, (4,), "periodic", about_x, [[0.7, 0.2, 0.3]]), ("legs moved apart", ladder, (4,), "periodic", apart, [[0.7, 0.2, 0.3]]),
            ("strip mirrored", (np.eye(2).tolist(), [[0.0, 0.0]], square), (4, 3), ("periodic", "open"), np.diag([1.0, -1.0]), [[0.7, 0.2]]),
        ):
            graph = CrystalSpinGraph.from_unit_cell(*crystal, shape=shape, bc=ends)
            with self.subTest(name), warnings.catch_warnings():
                warnings.simplefilter("error")
                sites, period = np.array(graph.site_positions)[:, : len(change)] @ change, [[4.0, *[0.0] * (len(change) - 1)]]
                own = flipped_spin(np.array(crystal[0]) @ change, np.array(crystal[1]) @ change, crystal[2], waves, shape, free=range(1, len(shape)))
                for notes in ({"periodic_vectors": period}, {}):
                    found, told = spin_waves(graph.to_spec(site_positions=sites.tolist(), metadata=notes), waves)
                    np.testing.assert_allclose(found, own, atol=1.0e-9)
                    self.assertEqual(told, [])

    def test_sheared_lattices_with_free_ends(self):
        """
        A shear moves the rows of a ladder or a ribbon along their length, by more than half a period as well: the bonds follow the sites. A leg that is
        written in the next cluster is no shear, and the steps stay. If it can be both, by a large shear or by a small one and the next cluster, the sites
        count as they are given, and a warning says so. Many rows show the shear, and there is a remark; one leg can as well have been moved, or the ladder
        turned, and if its periods are those from before, a warning says that its sites are others. Negative control: with the steps of a leg in the other
        copy the Raman weight, which depends on the directions of the rungs, is less than half or more than twice as large.
        """
        legs = [(0, 0, (1,), (1.0, 1.0)), (1, 1, (1,), (1.0, 1.0)), (0, 1, (0,), (0.5, 0.5)), (0, 1, (1,), (0.3, 0.3))]
        cell, places, shear = np.array([[1.0, 0.0]]), np.array([[0.0, 0.0], [0.0, 2.0]]), np.array([[1.0, 0.0], [0.6, 1.0]])
        graph = unit_cells(cell.tolist(), places.tolist(), [(a, b, shift, j_xy) for a, b, shift, (j_xy, _) in legs], (2,))
        sites, period = np.array(graph.site_positions)[:, :2], np.array([[2.0, 0.0]])
        for light in ((TestRaman.X, TestRaman.X), (TestRaman.X, TestRaman.Y)):
            right, other = (raman_weight(*cluster_of(cell, np.array(x), legs, (2,)), *light) for x in (places @ shear, places @ shear - [[0.0, 0.0], [2.0, 0.0]]))
            self.assertTrue(other < 0.5 * right or other > 2.0 * right)
            for unit, told in ((1.0, "Each bond leads to the same copy of its site as before"), (3.2, "if it was stretched or sheared")):
                with self.subTest("ladder", light=np.array(light).tolist(), unit=unit), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    spec = graph.to_spec(site_positions=(unit * sites @ shear).tolist(), metadata={"periodic_vectors": (unit * period).tolist()})
                    self.assertAlmostEqual(raman(spec, *light)[0] / right, 1.0, delta=1.0e-6)
                    self.assertEqual([told in x for x in spec._unused_input_notes], [True])
                    self.assertEqual(bool(seen), unit == 1.0)
        with self.subTest("ladder, hardly sheared"), warnings.catch_warnings():
            warnings.simplefilter("error")
            slightly, light = np.array([[1.0, 0.0], [0.02, 1.0]]), (TestRaman.X, TestRaman.X)
            spec = graph.to_spec(site_positions=(sites @ slightly).tolist(), metadata={"periodic_vectors": period.tolist()})
            self.assertEqual(spec._unused_input_notes, ())
            self.assertAlmostEqual(raman(spec, *light)[0] / raman_weight(*cluster_of(cell, places @ slightly, legs, (2,)), *light), 1.0, delta=1.0e-6)
        with self.subTest("ladder, period with the other sign"), self.assertWarnsRegex(UserWarning, "do not show whether the lattice was turned"):
            graph.to_spec(site_positions=(sites @ shear).tolist(), metadata={"periodic_vectors": (-period).tolist()})
        almost_the_period, light = np.array([[1.0, 0.0], [0.9, 1.0]]), (TestRaman.X, TestRaman.X)  # the leg at 1.8 or, nearer, at -0.2
        with self.assertWarnsRegex(UserWarning, "if it was sheared, and with much less strain if some of them are written in other copies"):
            spec = graph.to_spec(site_positions=(sites @ almost_the_period).tolist(), metadata={"periodic_vectors": period.tolist()})
        self.assertAlmostEqual(raman(spec, *light)[0] / raman_weight(*cluster_of(cell, places @ almost_the_period, legs, (2,)), *light), 1.0, delta=1.0e-6)
        for change in (np.eye(2), np.array([[0.6, 0.8], [-0.8, 0.6]])):
            with self.subTest("one leg in the next cluster", change=change.tolist()), warnings.catch_warnings():
                warnings.simplefilter("error")
                elsewhere = (sites + np.outer(sites[:, 1] > 1.0, period[0])) @ change
                spec = graph.to_spec(site_positions=elsewhere.tolist(), metadata={"periodic_vectors": (period @ change).tolist()})
                found = [(u, v, *np.round(step[:2], 9)) for u, v, _, step in spec.to_spin_graph().single_bonds]
                self.assertEqual(found, [(u, v, *np.round(step[:2] @ change, 9)) for u, v, _, step in graph.to_spec().to_spin_graph().single_bonds])
        square, waves = [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.6), (0, 0, (1, 1), -0.3)], np.array(TestSpinWaves.WAVES)
        ribbon, slightly = CrystalSpinGraph.from_unit_cell(np.eye(2).tolist(), [[0.0, 0.0]], square, shape=(1, 8), bc=("periodic", "open")), np.array([[1.0, 0.0], [0.1, 1.0]])
        with self.subTest("ribbon"), warnings.catch_warnings():
            warnings.simplefilter("error")
            spec = ribbon.to_spec(site_positions=(np.array(ribbon.site_positions)[:, :2] @ slightly).tolist(), metadata={"periodic_vectors": [[1.0, 0.0]]})
            np.testing.assert_allclose(spin_waves(spec, waves)[0], flipped_spin(slightly, [[0.0, 0.0]], square, waves, (1, 8), free=(1,)), atol=1.0e-9)
            self.assertEqual(["if it was stretched or sheared" in x for x in spec._unused_input_notes], [True])
        wide = CrystalSpinGraph.from_unit_cell(np.eye(2).tolist(), [[0.0, 0.0]], square, shape=(3, 5), bc=("periodic", "open"))
        folded = np.array(wide.site_positions)[:, :2] @ np.array([[1.0, 0.0], [0.3, 1.0]])
        folded[:, 0] %= 3.0  # with sites in other copies the rows can have moved by more or less than it looks
        with self.subTest("ribbon, sites in other copies"), self.assertWarnsRegex(UserWarning, "Each bond leads to the same copy of its site as before"):
            wide.to_spec(site_positions=folded.tolist(), metadata={"periodic_vectors": [[3.0, 0.0]]})

    def test_sites_at_different_heights(self):
        """
        A layer with two sublattices at different heights, and a chain with a second site beside it. Every new place of the second sublattice fits the old
        periods if the crystal is sheared across them. Turned by half a turn it fits without a strain: the bonds follow the turn, with a note if the periods are
        not given. Another height alone is no doubt, unless two sites alone could as well be those of a chain that was stretched and turned. Negative control:
        the steps of the turned crystal are others than before.
        """
        half_a_turn, bonds = np.diag([-1.0, -1.0, 1.0]), [(0, 1, (0, 0), -np.eye(3)), (0, 1, (-1, 0), -0.6 * np.eye(3)), (0, 0, (1, 1), -0.3 * np.eye(3))]
        layer = CrystalSpinGraph.from_unit_cell([[1.0, 0.0, 0.0], [0.5, S3 / 2, 0.0]], [[0.0, 0.0, 0.0], [0.5, 0.2, 0.4]], bonds, shape=(2, 1))
        chain = CrystalSpinGraph.from_unit_cell([[1.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [0.3, 0.4, 0.0]], [(a, b, n[:1], j) for a, b, n, j in bonds], shape=(1,))
        for name, graph in (("layer", layer), ("chain", chain)):
            info, before = graph.unit_cell_info, [np.array(step) for *_, step in graph.to_spec().to_spin_graph().single_bonds]
            sites, periods = np.array(graph.site_positions), np.array(info["shape"])[:, None] * np.array(info["bravais_vectors"])
            steps_of = lambda spec: [step for *_, step in spec.to_spin_graph().single_bonds]
            self.assertGreater(np.max(np.abs(np.array(before) - np.array(before) @ half_a_turn)), 0.5)
            for notes in ({}, {"periodic_vectors": periods.tolist()}):
                with self.subTest(name, notes=notes), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    spec = graph.to_spec(site_positions=(sites @ half_a_turn).tolist(), metadata=notes)
                    np.testing.assert_allclose(steps_of(spec), np.array(before) @ half_a_turn, atol=1.0e-9)
                    self.assertEqual(["turned or mirrored so that its periods are the same" in x for x in spec._unused_input_notes], [True] * (not notes))
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                turned = graph.to_spec(site_positions=(sites @ half_a_turn).tolist(), metadata={"periodic_vectors": (periods @ half_a_turn).tolist()})
                np.testing.assert_allclose(steps_of(turned), np.array(before) @ half_a_turn, atol=1.0e-9)
                self.assertEqual(["in the order of the vectors of its unit cell" in x for x in turned._unused_input_notes], [True])
                across = np.eye(3)[2] if name == "layer" else np.array([0.0, 0.1, 0.05])
                higher = np.outer(np.array(graph.sublattice_labels) == 1, across)
                for notes in ({}, {"periodic_vectors": periods.tolist()})[0 if name == "layer" else 1 :]:
                    with self.subTest(name, moved="second sublattice", notes=notes):
                        for much in (1.0, -0.36) if name == "layer" else (1.0,):  # the second sublattice 3.5 times as high, or a tenth
                            spec = graph.to_spec(site_positions=(sites + much * higher).tolist(), metadata=notes)
                            moved = [much * (higher[b] - higher[a]) for a, b, *_ in graph.to_spec().to_spin_graph().single_bonds]
                            np.testing.assert_allclose(steps_of(spec), np.array(before) + np.array(moved), atol=1.0e-9)
                            self.assertEqual(spec._unused_input_notes, ())
        for along, warns in ((0.011, False), (0.015, True)):  # definition: a second row is moved if it is 1 % of the cell off and the shear is more than 3 %
            further = np.outer(np.array(chain.sublattice_labels) == 1, [along, 0.0, 0.0])
            with self.subTest("second row moved along the chain", by=along), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                spec = chain.to_spec(site_positions=(np.array(chain.site_positions) + further).tolist())
                self.assertEqual(["The site positions are not those of the unit cell" in str(w.message) for w in seen], [True] * warns)
                moved = [further[b] - further[a] for a, b, *_ in chain.to_spec().to_spin_graph().single_bonds]
                was = [step for *_, step in chain.to_spec().to_spin_graph().single_bonds]
                np.testing.assert_allclose([step for *_, step in spec.to_spin_graph().single_bonds], np.array(was) + np.array(moved), atol=1.0e-9)

    def test_another_unit_with_one_cell_along_the_period(self):
        """
        Ladders and ribbons with a single cell along the period: their sites alone do not show its length. Sites in nanometres with the period in angstrom, or
        without one, sites that were stretched or turned without the period, and periods in nanometres give a warning. Sites and period in the same unit, turned
        or not, are right without a word, and so are rungs that are longer by less than a half next to a given period. Negative control: in every warned case the
        energies are other ones than those of the lattice in the new unit.
        """
        square = [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.4), (0, 0, (1, 1), -0.3)]
        ladder = [(0, 0, (1,), -1.0), (1, 1, (1,), -1.0), (0, 1, (0,), -0.4), (0, 1, (1,), -0.3)]
        turned = np.array([[math.cos(0.3), math.sin(0.3)], [-math.sin(0.3), math.cos(0.3)]])
        for name, cell, places, bonds, shape, ends in (
            ("ribbon", 3.2 * np.eye(2), [[0.0, 0.0]], square, (1, 3), ("periodic", "open")),
            ("ribbon of three cells", 3.2 * np.eye(2), [[0.0, 0.0]], square, (3, 3), ("periodic", "open")),
            ("ladder", 3.2 * np.eye(2)[:1], [[0.0, 0.0], [0.0, 3.8]], ladder, (1,), "periodic"),
        ):
            graph = CrystalSpinGraph.from_unit_cell(cell.tolist(), places, bonds, shape=shape, bc=ends)
            sites, period, wave = np.array(graph.site_positions)[:, :2], np.array([[3.2 * shape[0], 0.0]]), np.array([[0.3, 0.1]])
            for change, to_the_period, expected in (
                (0.1 * np.eye(2), np.eye(2), "warning"), (0.1 * np.eye(2), None, "warning"), (np.eye(2), 0.1 * np.eye(2), "warning"), (5.0 * np.eye(2), None, "warning"),
                (1.1 * np.eye(2), None, "warning"), (turned, None, "warning"), (0.1 * np.eye(2), 0.1 * np.eye(2), "right"), (turned, turned, "right"),
                (np.eye(2), None, "right"), (np.diag([1.0, 1.3]), np.eye(2), "right"),
            ):  # fmt: skip
                notes = {} if to_the_period is None else {"periodic_vectors": (period @ to_the_period).tolist()}
                own = flipped_spin(cell @ change, np.array(places) @ change, bonds, wave @ np.linalg.inv(change).T, shape, free=range(1, len(shape)))
                with self.subTest(name, sites=change.tolist(), periods=notes), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    spec = graph.to_spec(site_positions=(sites @ change).tolist(), metadata=notes)
                    found, told = spin_waves(spec, wave @ np.linalg.inv(change).T)
                    self.assertEqual(bool(seen), expected == "warning")
                    self.assertEqual(float(np.max(np.abs(found - own))) < 1.0e-9, expected == "right")
                    self.assertEqual(told if expected == "right" else [], [])

    def test_crystals_with_a_long_vector(self):
        """
        A layered crystal with c / a = 6.8, stretched or turned by a few per cent without new periods: a hundredth of the long vector is a large part of a short
        one. Every distance counts in parts of the vector that it is along. Negative control: a third of a per cent is a sum of rounded digits, and nothing is said.
        """
        cell, bonds = np.diag([3.8, 3.8, 25.8]), [(0, 0, (1, 0, 0), -1.0), (0, 0, (0, 1, 0), -1.0), (0, 0, (0, 0, 1), -0.1)]
        for shape in ((2, 2, 1), (4, 4, 1), (2, 2, 2)):
            graph = CrystalSpinGraph.from_unit_cell(cell.tolist(), [[0.0, 0.0, 0.0]], bonds, shape=shape)
            sites = np.array(graph.site_positions)
            c, s = math.cos(0.07), math.sin(0.07)
            for change, count in (
                (np.diag([1.04, 1.0, 1.0]), 1), (np.diag([1.1, 1.0, 1.0]), 1), (np.diag([1.1, 1.1, 1.1]), 1), (np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]), 1),
                (np.diag([1.003, 1.0, 1.0]), 0),
            ):  # fmt: skip
                with self.subTest(shape=shape, change=change.tolist()), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    spec = graph.to_spec(site_positions=(sites @ change).tolist())
                    self.assertEqual(["The site positions are not those of the unit cell" in str(w.message) for w in seen], [True] * count)
                    self.assertEqual(spec.metadata["unit_cell_info"]["shape"], list(shape))

    def test_bonds_named_twice(self):
        """
        A cell of one site with a bond along each side, and its periods in another order. If one bond is named twice, also once in each direction, the sides
        differ, and a warning says that the lattice can have been turned. Negative control: with equal bonds it makes no difference, and nothing is said.
        """
        along = lambda *shifts: [(0, 0, shift, -1.0) for shift in shifts]
        for bonds, count in (
            (along((1, 0), (0, 1)), 0), (along((1, 0), (1, 0), (0, 1)), 1), (along((1, 0), (-1, 0), (0, 1)), 1), (along((1, 0), (-1, 0), (0, 1), (0, 1)), 0),
        ):  # fmt: skip
            with self.subTest(bonds=bonds), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                graph = CrystalSpinGraph.from_unit_cell([[3.0, 0.0], [0.0, 3.0]], [[0.0, 0.0]], bonds, shape=(1, 1))
                graph.to_spec(site_positions=[[0.0, 0.0]], metadata={"periodic_vectors": [[0.0, 3.0], [3.0, 0.0]]})
                self.assertEqual(["seem to be in another order" in str(w.message) for w in seen], [True] * count)

    def test_positions_taken_away(self):
        """
        A copy of a lattice from its unit cell with `site_positions=None` has the sites of the unit cell, turned if the lattice was turned. Notes of older
        versions, which do not tell the places, leave it without positions. Negative control: the numbers of the sites as positions, which every list without
        positions has, give other spin waves.
        """
        bonds, turn = with_coupling(NEXT, -1.0) + [(0, 1, (0, 0), -0.4), (1, 1, (1, 0), -0.7)], np.array([[0.6, 0.8], [-0.8, 0.6]])
        places, waves = [[0.0, 0.0], [0.4, 0.3]], np.array(TestSpinWaves.WAVES)
        graph = unit_cells(TRIANGULAR, places, bonds, (3, 2))
        periods = np.diag([3, 2]) @ np.array(TRIANGULAR) @ turn
        turned = graph.to_spec(site_positions=(np.array(graph.site_positions)[:, :2] @ turn).tolist(), metadata={"periodic_vectors": periods.tolist()})
        for name, spec, change in (("as made", graph.to_spec(), np.eye(2)), ("turned", turned, turn)):
            right = magnons(np.array(TRIANGULAR) @ change, np.array(places) @ change, bonds, waves, (3, 2))
            with self.subTest(name), warnings.catch_warnings():
                warnings.simplefilter("error")
                copy = dataclasses.replace(spec, site_positions=None, hz=0.25)
                self.assertEqual(len(copy.site_positions), 12)
                np.testing.assert_allclose(spin_waves(copy, waves)[0], 0.25 + right, atol=1.0e-9)
        spec = graph.to_spec()
        in_a_row = dataclasses.replace(spec, site_positions=None, metadata={})
        self.assertIsNone(in_a_row.site_positions)
        self.assertGreater(np.max(np.abs(spin_waves(in_a_row, waves)[0] - magnons(TRIANGULAR, places, bonds, waves, (3, 2)))), 0.1)
        older = {key: value for key, value in spec.metadata["unit_cell_info"].items() if key not in ("sublattices", "sublattice_positions")}
        self.assertIsNone(dataclasses.replace(spec, site_positions=None, metadata={"unit_cell_info": older}).site_positions)

    def test_vectors_and_positions_with_other_components(self):
        """
        A layer whose vectors have two components and whose sites have a height, and a chain with sites beside it, against own sums in the plane or along the
        chain: the heights only change the phases of the moments. Negative control: cut into rows of two numbers the same positions are three sublattices.
        """
        flat, waves = [[S3, 0.0], [0.5 * S3, 1.5]], np.array([[0.5, 0.35, 0.2], [1.1, 0.4, 0.9]])
        bonds = [(0, 1, (0, 0), -1.0), (1, 0, (1, 0), -0.6), (1, 0, (0, 1), -0.3)]
        for name, cell, places, steps, shape in (
            ("heights", flat, [[0.0, 0.0, 0.0], [0.5 * S3, 0.5, 0.4]], bonds, (2, 2)), ("one sublattice", flat, [[0.3, 0.1, 0.4]], with_coupling(NEXT, -1.0), (3, 2)),
            ("flat sites", [[*v, 0.0] for v in flat], [[0.0, 0.0], [0.5 * S3, 0.5]], bonds, (2, 2)),
            ("sites beside a chain", [[1.0]], [[0.0, 0.0], [0.4, 0.3]], [(0, 1, (0,), -1.0), (1, 0, (1,), -0.5)], (3,)),
        ):
            graph, along = unit_cells(cell, places, steps, shape), len(shape)
            with self.subTest(name):
                sites, columns = np.array(graph.site_positions), np.max([len(cell[0]), len(places[0])])
                self.assertEqual(sites.shape, (len(places) * int(np.prod(shape)), columns))
                beside = {tuple(np.round(row, 9)) for row in np.pad(np.array(places), ((0, 0), (0, 3)))[:, along:columns]}
                self.assertEqual({tuple(np.round(row, 9)) for row in sites[:, along:]}, beside)
                own = magnons(np.array(cell)[:, :along], np.array(places)[:, :along], steps, waves[:, :along], shape)
                np.testing.assert_allclose(spin_waves(graph.to_spec(), waves)[0], own, atol=1.0e-9)
        cut = unit_cells(flat, np.reshape([[0.0, 0.0, 0.0], [0.5 * S3, 0.5, 0.4]], (-1, 2)).tolist(), bonds, (2, 2))
        self.assertEqual(len(cut.site_positions), 12)
        one = unit_cells(np.eye(2).tolist(), [0.5, 0.25], [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -1.0)], (2, 2))  # a plain list: one site, as long as a vector
        self.assertEqual(sorted(np.round(one.site_positions, 9).tolist()), [[0.5, 0.25], [0.5, 1.25], [1.5, 0.25], [1.5, 1.25]])
        chain = np.array([0.0, 1.0, 2.5])
        for model in (CrystalSpinGraph(3, [(0, 1, 1.0)], site_positions=chain), FermionGraphModel(3, [(0, 1, 1.0)], site_positions=chain)):
            np.testing.assert_array_equal(model.site_positions, [[0.0, 0.0], [1.0, 0.0], [2.5, 0.0]])  # definition: on the x axis of a plane
        rows = np.array([[0.0, 0.0], [1.0, 0.0], [2.5, 0.0]])
        for model in (CrystalSpinGraph(3, [(0, 1, 1.0)], site_positions=rows), FermionGraphModel(3, [(0, 1, 1.0)], site_positions=rows)):
            model.site_positions += 1.0
            self.assertEqual(float(rows[0, 0]), 0.0)  # those of the user stay
        waves = eq.LinearSpinWaveModel(2, [(0, 1, (0, 0, 0), np.eye(3))], sublattice_positions=[0.0, 0.5])
        np.testing.assert_array_equal(waves.sublattice_positions, [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])

    def test_lists_for_another_number_of_sites(self):
        """
        Positions in two columns for six sites are no positions in three columns for four, in no constructor of a lattice. So it is with a copy that only has
        fewer sites. Negative control: a list that fits is taken, also a plain list of numbers for a chain.
        """
        ring, tensor = [(k, (k + 1) % 4, -1.0) for k in range(4)], -np.eye(3)
        hops, places = [(k, k + 1, 1.0) for k in range(3)], [[1.0 * k, 0.5] for k in range(6)]
        whole = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=[(k, (k + 1) % 6, -1.0) for k in range(6)], site_positions=places)
        makers = {
            "specification": lambda x: SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=ring, site_positions=x),
            "copy": lambda x: dataclasses.replace(whole, n_sites=4, custom_bonds=ring, site_positions=x),
            "graph": lambda x: CrystalSpinGraph(4, ring, site_positions=x),
            "classical spins": lambda x: eq.ClassicalSpinLattice(num_sites=4, bonds=[(u, v, tensor) for u, v, _ in ring], site_positions=x),
            "spins in a plane": lambda x: eq.FrustratedSpin2DModel.from_bonds(4, [(u, v, -1.0, -1.0) for u, v, _ in ring], site_positions=x),
            "electrons": lambda x: SpinModelSpec("custom_fermion_lattice", n_sites=4, n_up=1, n_down=1, custom_hoppings=hops, site_positions=x).to_fermion_graph(),
            "t-J model": lambda x: SpinModelSpec("tj_lattice", n_sites=4, n_up=1, n_down=1, custom_hoppings=hops, site_positions=x).to_tj_model(),
            "spin waves": lambda x: eq.LinearSpinWaveModel(4, [(u, v, [1.0, 0.0, 0.0], tensor) for u, v, _ in ring], sublattice_positions=x),
        }
        for name, make in makers.items():
            with self.subTest(name):
                make(places[:4])
                make([0.0, 1.0, 2.0, 3.0])
                for wrong in (places, places[:2], [[0.0] * 4] * 4, [[0.0, 1.0], [0.0], [1.0], [2.0]], [0.0, 1.0, 2.0]):
                    with self.assertRaisesRegex(ValueError, "positions must "):
                        make(wrong)
        for vectors, positions, words in (
            (np.eye(4)[:2], [[0.0, 0.0]], "bravais_vectors must have 2 rows"), (np.eye(2), [[0.0] * 4], "sublattice_positions must have 1 rows"),
        ):  # fmt: skip
            with self.assertRaisesRegex(ValueError, words):
                CrystalSpinGraph.from_unit_cell(vectors.tolist(), positions, [(0, 0, (1, 0), -1.0)], shape=(2, 2))
        for bond, shape, words in (
            ((0, 2, (0, 0), -1.0), (2, 2), "numbered from 0 to 1"), ((-1, 0, (1, 0), -1.0), (2, 2), "numbered from 0 to 1"),
            ((0, 1, (0.5, 0.5), -1.0), (2, 2), "must be 2 whole numbers of cells"), ((0, 1, (0,), -1.0), (2, 2), "must be 2 whole numbers of cells"),
            ((0, 1, (math.nan, 0), -1.0), (2, 2), "must be 2 whole numbers of cells"),
            ((0, 1, (0, 0), -1.0), (2.5, 2), "with whole numbers"), ((0, 1, (0, 0), -1.0), (2,), "must match number of Bravais vectors"),
        ):  # fmt: skip
            with self.assertRaisesRegex(ValueError, words):
                CrystalSpinGraph.from_unit_cell(np.eye(2).tolist(), [[0.0, 0.0], [0.5, 0.5]], [bond], shape=shape)
        oblique = np.array([[3.8, 0.0], [1.9, 3.29]])
        steps = [tuple(np.array(v) @ np.linalg.inv(oblique)) for v in ([3.8, 0.0], [1.9, 3.29], [-1.9, 3.29])]  # whole numbers of cells, but for the last digit
        computed, whole = (CrystalSpinGraph.from_unit_cell(oblique, [[0.0, 0.0]], [(0, 0, n, -1.0) for n in some], shape=(3, 3)) for some in (steps, [(1, 0), (0, 1), (-1, 1)]))
        self.assertEqual([b[:2] for b in computed.bonds], [b[:2] for b in whole.bonds])
        for vector, place, cells_on in ((1.0, [[0.0]], (1,)), ([[1.0]], 0.0, (1,)), ([1.0], [0.0], 1)):  # single numbers for a chain of one site in each cell
            chain = CrystalSpinGraph.from_unit_cell(vector, place, [(0, 0, cells_on, -1.0)], shape=(3,))
            np.testing.assert_array_equal(np.sort(np.ravel(chain.site_positions)), [0.0, 1.0, 2.0])
            self.assertEqual(len(chain.bonds), 3)
        for vectors, positions in ((np.eye(2), None), (None, [[0.0, 0.0]]), ([[math.nan, 0.0]], [[0.0, 0.0]])):
            with self.assertRaisesRegex(ValueError, "must be finite numbers"):
                CrystalSpinGraph.from_unit_cell(vectors, positions, [(0, 0, (1, 0), -1.0)], shape=(2, 2))
        pair = [(0, 0, [1.0, 0.0, 0.0], tensor)]
        for vectors, rows in (([[1.0, 0.0, 0.0]], 1), ([1.0, 0.0, 0.0], 1), ([[1.0, 0.0], [0.0, 1.0]], 2), ([], 0)):
            self.assertEqual(eq.LinearSpinWaveModel(1, pair, lattice_vectors=vectors).lattice_vectors.shape, (rows, 3))
        with self.assertRaisesRegex(ValueError, "lattice_vectors must have 1 rows with one to three components"):
            eq.LinearSpinWaveModel(1, pair, lattice_vectors=[[1.0, 0.0, 0.0, 0.0]])

    def test_another_number_of_sites(self):
        """
        A copy of a specification with one site more or fewer than its unit cell. Nothing is known about the steps of its bonds, which lead to the nearest
        copies, and a warning says so; its periods stay, or are those that were given, also in a copy before; the labels of the sites are left out. Own matrix of
        one flipped spin for the nearest copies. Negative control: with a period of twice the length the energies are others.
        """

        def energies(places, bonds, wave):
            matrix = np.zeros((len(places),) * 2, dtype=complex)
            for u, v, j in bonds:
                step = np.subtract(places[v], places[u])
                hop = 0.5 * j * np.exp(1j * wave @ (step - [18.0 * round(step[0] / 18.0), 0.0]))
                matrix += np.array([[-0.5 * j * (a == b and a in (u, v)) for b in range(len(places))] for a in range(len(places))])
                matrix[u, v] += hop
                matrix[v, u] += np.conj(hop)
            return np.sort(np.linalg.eigvalsh(matrix))

        graph, wave = unit_cells([[3.0, 0.0]], [[0.0, 0.0]], [(0, 0, (1,), -1.0), (0, 0, (2,), -0.3)], (6,)), np.array([0.25, 0.1])
        spec, sites, ring = graph.to_spec(), np.array(graph.site_positions)[:, :2].tolist(), [(u, v, float(j[0, 0])) for u, v, j, _ in graph.bonds]
        for name, places, bonds in (("one more", [*sites, [1.5, 2.0]], [*ring, (0, 6, -0.5)]), ("one fewer", sites[:5], [b for b in ring if 5 not in b[:2]])):
            own = energies(places, bonds, wave)
            for period, right in ((None, True), ([[18.0, 0.0]], True), ([[36.0, 0.0]], False)):
                notes = {**spec.metadata, **({} if period is None else {"periodic_vectors": period})}
                changes = {"n_sites": len(places), "site_positions": places, "sublattice_labels": None, "custom_bonds": bonds}
                with self.subTest(name, period=period), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    other = dataclasses.replace(spec, metadata=notes, **changes)
                    self.assertEqual(["leads to the nearest copy of its site" in str(w.message) for w in seen], [True])
                    self.assertIn("metadata['three_color_labels'] are left out", str(seen[0].message))
                    colors = [k % 3 for k in range(len(places))]  # for this number of sites: they stay
                    with self.assertWarnsRegex(UserWarning, "leads to the nearest copy of its site") as told:
                        again = dataclasses.replace(spec, metadata={**notes, "three_color_labels": colors}, **changes)
                    self.assertEqual((list(again.metadata["three_color_labels"]), "three_color_labels" in str(told.warning)), (colors, False))
                    self.assertEqual(other.metadata["periodic_vectors"], period or [[18.0, 0.0]])
                    self.assertEqual(float(np.max(np.abs(spin_waves(other, wave)[0][0] - own))) < 1.0e-9, right)
                    step = dataclasses.replace(spec, metadata={**spec.metadata, "periodic_vectors": [[36.0, 0.0]]})  # not the periods of the cell
                    again = dataclasses.replace(step, metadata={**step.metadata, "periodic_vectors": period}, **changes)
                    self.assertEqual(again.metadata["periodic_vectors"], period or [[18.0, 0.0]])
                    self.assertEqual(float(np.max(np.abs(spin_waves(again, wave)[0][0] - own))) < 1.0e-9, right)
        with self.assertWarnsRegex(UserWarning, "leads to the nearest copy of its site"):  # without positions those of six sites are not put back
            other = dataclasses.replace(spec, n_sites=5, site_positions=None, sublattice_labels=None, custom_bonds=[b for b in ring if 5 not in b[:2]])
        self.assertIsNone(other.site_positions)
        self.assertEqual(len(other.to_spin_graph().site_positions), 5)
        for name, wrong, text in (
            ("sublattice_labels", [0] * 5, "one number for each of the 6 sites"), ("three_color_labels", [0] * 7, "one number for each of the 6 sites"),
            ("local_fields", np.zeros((3, 6)), "one vector with three components for each of the 6 sites"),
        ):  # fmt: skip
            with self.assertRaisesRegex(ValueError, f"{name} needs {text}"):
                CrystalSpinGraph(6, ring, **{name: wrong})
        rows = np.arange(18.0).reshape(6, 3)
        np.testing.assert_array_equal(CrystalSpinGraph(6, ring, local_fields=rows.ravel()).local_fields, rows)

    def test_almost_symmetric_cells(self):
        """
        A cell whose second site is 1.6 % of a side away from the middle, mirrored or turned by half a turn so that its periods are the same. The sites fit the
        lattice before within 0.8 % if they are in other copies, but the mirrored one exactly, and the bonds follow. A note says so, also if the periods are
        given as they were. The lattice itself in other copies, or with its second site moved by a tenth of that, is the one before. Negative control: the
        energies of the two lattices are not the same.
        """
        bonds, waves = [(0, 1, (0, 0), -1.0), (1, 0, (1, 1), -1.0), (0, 1, (0, -1), -0.3), (1, 0, (1, 0), -0.3)], np.array([[0.5, 0.35], [1.1, 0.4]])
        for long, middle in ((4.0, 0.492), (15.0, 0.494)):
            cell, places = np.diag([3.0, long]), np.array([[0.0, 0.0], [1.5, middle * long]])
            for shape in ((1, 1), (2, 1), (3, 1)):
                graph = unit_cells(cell.tolist(), places.tolist(), bonds, shape)
                sites, periods = np.array(graph.site_positions)[:, :2], np.array(shape)[:, None] * cell
                right, before = (flipped_spin(cell @ x, places @ x, bonds, waves, shape) for x in (np.diag([1.0, -1.0]), np.eye(2)))
                self.assertGreater(np.max(np.abs(right - before)), 0.02 * np.max(right))
                lists = {"none": {}, "the same": {"periodic_vectors": periods.tolist()}, "other signs": {"periodic_vectors": (periods * [[1.0], [-1.0]]).tolist()}}
                lists["another order"] = {"periodic_vectors": periods[::-1].tolist()}  # the sites tell it
                copies, slightly = np.outer(np.arange(len(sites)) % 2, periods[1]), np.outer(np.arange(len(sites)) % 2, [0.0, 0.0016 * long])
                for name, places_now, notes, expected, noted in (
                    *((f"mirrored, list: {given}", sites @ np.diag([1.0, -1.0]), notes, right, given in ("none", "the same")) for given, notes in lists.items()),
                    ("other copies", sites - copies, lists["the same"], before, False), ("moved by little", sites + slightly, lists["the same"], None, False),
                ):  # fmt: skip
                    with self.subTest(name, long=long, shape=shape), warnings.catch_warnings():
                        warnings.simplefilter("error")
                        spec = graph.to_spec(site_positions=places_now.tolist(), metadata=notes)
                        if expected is None:  # the two sites are further apart, and every bond is between them
                            expected = flipped_spin(cell, places + [[0.0, 0.0], [0.0, 0.0016 * long]], bonds, waves, shape)
                        np.testing.assert_allclose(spin_waves(spec, waves)[0], expected, atol=1.0e-9)
                        self.assertEqual(any("turned or mirrored so that its periods are the same" in x for x in spec._unused_input_notes), noted)

    def test_one_layer_turned_onto_itself(self):
        """
        One layer of a crystal, and a bilayer with one cell along a period: no site shows this period. Turned onto themselves, with the periods not given or in
        another order, they fit without a strain, and the bonds follow. Negative control: the steps of the bonds before are others.
        """
        quarter, half = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), np.diag([-1.0, -1.0, 1.0])
        crystal = (np.diag([3.8, 3.8, 13.0]), [[0.0] * 3], [(0, 0, (1, 0, 0), -1.0), (0, 0, (0, 1, 0), -0.4), (0, 0, (0, 0, 1), -0.1), (0, 0, (2, 1, 0), -0.5)])
        bilayer = (np.diag([3.0, 4.0])[:, :2] @ np.eye(2, 3), [[0.0] * 3, [1.2, 1.1, 2.5]], [(0, 1, (0, 0), -1.0), (1, 0, (1, 0), -0.5), (1, 0, (0, 1), -0.3)])
        waves = np.array([[0.3, 0.5, 0.2], [0.5, 0.35, 0.8]])
        for name, (cell, places, bonds), shape, turn, orders in (
            ("one layer", crystal, (3, 3, 1), quarter, (np.eye(3)[[1, 0, 2]], np.diag([1.0, -1.0, 1.0]))), ("bilayer", bilayer, (3, 1), half, (np.eye(2)[::-1], np.diag([1.0, -1.0]))),
        ):
            graph = CrystalSpinGraph.from_unit_cell(cell.tolist(), places, bonds, shape=shape)
            sites, periods = np.array(graph.site_positions) @ turn, np.array(shape)[:, None] * cell @ turn
            right, before = flipped_spin(cell @ turn, np.array(places) @ turn, bonds, waves, shape), np.array([step for *_, step in graph.single_bonds])
            self.assertGreater(np.max(np.abs(before @ turn - before)), 1.0)
            for notes in ({}, *({"periodic_vectors": (order @ periods).tolist()} for order in orders)):
                with self.subTest(name, notes=notes), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    spec = graph.to_spec(site_positions=sites.tolist(), metadata=notes)
                    np.testing.assert_allclose(spin_waves(spec, waves)[0], right, atol=1.0e-9)
                    np.testing.assert_allclose([step for *_, step in spec.to_spin_graph().single_bonds], before @ turn, atol=1.0e-9)
                    self.assertEqual(["turned or mirrored so that its periods are the same" in x for x in spec._unused_input_notes], [True] * (not notes))

    def test_one_site_out_of_the_plane(self):
        """
        A site that was lifted out of its layer, or off its line, was moved, although it is in its place along the periods: a warning comes, and its bonds lead
        to where it is. Negative control: nothing is said if all sites are lifted.
        """
        layer = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.5)], (3, 2))
        for name, (cell, bonds, shape) in (("layer", layer), ("chain", ([[1.0, 0.0, 0.0]], [(0, 0, (1,), -1.0)], (4,)))):
            graph = CrystalSpinGraph.from_unit_cell(cell, [[0.0] * 3], bonds, shape=shape)
            sites, periods = np.array(graph.site_positions), {"periodic_vectors": (np.array(shape)[:, None] * np.array(cell)).tolist()}
            for lifted in (0.06, 0.3):
                up = np.outer(np.arange(len(sites)) == 1, [0.0, 0.0, lifted])
                for notes in ({}, periods):
                    with self.subTest(name, lifted=lifted, notes=notes):
                        with self.assertWarnsRegex(UserWarning, "The site positions are not those of the unit cell"):
                            spec = graph.to_spec(site_positions=(sites + up).tolist(), metadata=notes)
                        for (u, v, _, before), (*_, step) in zip(graph.single_bonds, spec.to_spin_graph().single_bonds):
                            np.testing.assert_allclose(step, before + up[v] - up[u], atol=1.0e-9)
            with self.subTest(name, lifted="all"), warnings.catch_warnings():
                warnings.simplefilter("error")
                self.assertEqual(graph.to_spec(site_positions=(sites + [0.0, 0.0, 0.3]).tolist(), metadata=periods)._unused_input_notes, ())

    def test_vectors_that_are_no_periods(self):
        """A cluster with free ends that is given periods says that they are not used. A vector with four components is refused, as for lists of bonds."""
        graph = CrystalSpinGraph.from_unit_cell([[1.0, 0.0], [0.0, 1.0]], [[0.0, 0.0]], [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -1.0)], shape=(3, 3), bc="open")
        with self.assertWarnsRegex(UserWarning, "made with free ends, and no bond leads along the vectors in metadata..periodic_vectors... They are not used"):
            spec = graph.to_spec(metadata={"periodic_vectors": [[3.0, 0.0], [0.0, 3.0]]})
        self.assertEqual(len(spec._unused_input_notes), 1)
        for key in ("periodic_vectors", "lattice_vectors"):
            with self.subTest(key), self.assertRaisesRegex(ValueError, "at most three components"):
                graph.to_spec(metadata={key: [[3.0, 0.0, 0.0, 5.0], [0.0, 3.0, 0.0, 0.0]]})

    def test_layers_turned_over(self):
        """
        A layer that was turned over, so that its periods are the same. In a small cluster the second sublattice, at another height, is then in a place that a
        mirror leads to as well. Some bonds depend on which of them it was, and a note says so if the periods are those from before. In the order of the cell
        the bonds are right. No note if every way makes the same bonds, or if the other ways lead to other periods. If nobody gave the periods, a note says that
        they were taken to be the same. Negative control: in some of the lattices with a note the bonds were read in the other way.
        """
        over, above, half = np.diag([1.0, -1.0, -1.0]), [0.0, 0.0, 0.4], [0.5, 0.5, 0.4]
        one_side, all_sides = [(0, 1, (0, 0), -1.0), (0, 1, (0, -2), -0.4)], [(0, 1, n, -1.0) for n in ((0, 0), (-1, 0), (0, -1), (-1, -1))]
        rows, square, other_way = [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.3), (0, 1, (0, 0), -0.5)], np.eye(2), 0

        def bonds_of(spec, change=np.eye(3)):
            found = [(u, v, np.round(step @ change, 6) + 0.0, j[0, 0]) for u, v, j, step in spec.to_spin_graph().single_bonds]
            return sorted(min((u, v, *step, j), (v, u, *(0.0 - step), j)) for u, v, step, j in found)  # a bond has no direction

        for name, cell, second, bonds, shape, notes_expected in (
            ("bonds to one side", square, half, one_side, (1, 1), (True, True)), ("bonds to one side, shown by the sites", square, half, one_side, (2, 2), (True, False)),
            ("bonds to all sides", square, half, all_sides, (1, 1), (True, False)), ("sites above each other", square, above, one_side, (1, 1), (True, True)),
            ("rows, one cell", square, above, rows, (1, 1), (True, True)), ("rows, two cells", square, above, rows, (1, 2), (True, False)),
            ("triangular, two cells", TRIANGULAR, [2.0 / 3.0, 0.0, 0.3], [(1, 0, (1, -2), -1.0)], (1, 2), (True, True)),
        ):
            flat = np.pad(cell, ((0, 0), (0, 1)))
            graph = CrystalSpinGraph.from_unit_cell(flat.tolist(), [[0.0, 0.0, 0.0], second], [(a, b, n, j * np.eye(3)) for a, b, n, j in bonds], shape=shape)
            sites, periods, right = (np.array(graph.site_positions) @ over).tolist(), np.diag(shape) @ flat, bonds_of(graph.to_spec(), over)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with self.subTest(name, periods="in the order of the cell"):
                    self.assertEqual(bonds_of(graph.to_spec(site_positions=sites, metadata={"periodic_vectors": (periods @ over).tolist()})), right)
                for notes, expected in zip(({}, {"periodic_vectors": periods.tolist()}), notes_expected):
                    with self.subTest(name, periods=notes):
                        spec = graph.to_spec(site_positions=sites, metadata=notes)
                        self.assertEqual(["turned or mirrored so that its periods are the same" in x for x in spec._unused_input_notes], [True] * expected)
                        self.assertTrue(expected or bonds_of(spec) == right)
                        other_way += bonds_of(spec) != right
        self.assertEqual(other_way, 6)  # definition: three of the lattices, with the periods given in two ways

    def test_layers_mirrored_at_their_plane(self):
        """
        A layer with two sublattices at different heights that was mirrored at its plane keeps its periods. With one cell along y and the two sublattices side
        by side along x, it can also have been turned about x. If the signs of the periods are others, a warning says so. If they are those of a cell that
        was turned, this is taken, with a note. In a larger cluster, or with the second site at another place along y, the sites tell it. Without the periods
        a note says that they were taken to be the same. Negative control: the steps of the two lattices are not the same.
        """
        mirrored, about_x = np.diag([1.0, 1.0, -1.0]), np.diag([1.0, -1.0, -1.0])
        bonds = [(0, 1, (0, -2), -np.eye(3)), (0, 1, (1, 0), -0.4 * np.eye(3)), (0, 0, (0, 1), -0.3 * np.eye(3))]
        steps_of = lambda spec: np.array([step for *_, step in spec.to_spin_graph().single_bonds])
        question, ordered = "seem to be in another order", "were taken in the order"
        for second, shape, told in (
            ((0.3, 0.0, 0.5), (3, 1), {(-1, 1): question, (1, -1): ordered, (-1, -1): question}), ((0.3, 0.0, 0.5), (1, 1), {(-1, 1): question, (1, -1): ordered, (-1, -1): question}),
            ((0.3, 0.0, 0.5), (3, 3), {}), ((0.3, 0.2, 0.5), (3, 3), {}),
        ):  # fmt: skip
            graph = CrystalSpinGraph.from_unit_cell([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0.0, 0.0, 0.0], list(second)], bonds, shape=shape)
            before, sites = steps_of(graph.to_spec()), (np.array(graph.site_positions) @ mirrored).tolist()
            self.assertGreater(np.max(np.abs(before @ mirrored - before @ about_x)), 1.0)
            for signs in ((-1, 1), (1, -1), (-1, -1)):
                with self.subTest(second=second, shape=shape, signs=signs), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    periods = (np.diag(signs) @ np.diag([*shape, 0.0])[:2]).tolist()
                    spec = graph.to_spec(site_positions=sites, metadata={"periodic_vectors": periods})
                    word = told.get(signs)
                    self.assertEqual([question in str(w.message) for w in seen], [True] * (word == question))
                    self.assertEqual([word in note for note in spec._unused_input_notes if word], [True] * (word is not None))
                    self.assertEqual(len(spec._unused_input_notes), int(word is not None))
                    np.testing.assert_allclose(steps_of(spec), before @ (about_x if word else mirrored), atol=1.0e-9)
            with self.subTest(second=second, shape=shape, signs=None), warnings.catch_warnings():
                warnings.simplefilter("error")
                spec = graph.to_spec(site_positions=sites)
                self.assertEqual(["turned or mirrored so that its periods are the same" in note for note in spec._unused_input_notes], [True])
                np.testing.assert_allclose(steps_of(spec), before @ mirrored, atol=1.0e-9)

    def test_sites_that_look_sheared(self):
        """
        Four sites of a turned square lattice, two of them in other copies, are in the places of a lattice that was sheared by four cells. With the periods as
        sums nothing tells the two apart, and a warning comes. In the order of the cell the lattice is read as it is. A lattice that was sheared gives the
        right bonds with a remark, also with the periods as sums. Negative control: the steps of the warned reading are others.
        """
        graph = CrystalSpinGraph.from_unit_cell(np.eye(2).tolist(), [[0.0, 0.0]], [(0, 0, (1, 0), -np.eye(3)), (0, 0, (1, 2), -0.4 * np.eye(3))], shape=(2, 2))
        sites, before = np.array(graph.site_positions)[:, :2], np.array([step for *_, step in graph.to_spec().to_spin_graph().single_bonds])[:, :2]
        turn, sums = np.array([[0.8, 0.6], [-0.6, 0.8]]), np.array([[-1, 0], [1, 1]])
        elsewhere = (sites - np.outer(sites[:, 0], [0.0, 4.0])) @ turn
        steps_of = lambda spec: np.array([step for *_, step in spec.to_spin_graph().single_bonds])[:, :2]
        with self.assertWarnsRegex(UserWarning, "if it was stretched or sheared"):
            spec = graph.to_spec(site_positions=elsewhere.tolist(), metadata={"periodic_vectors": (2.0 * sums @ turn).tolist()})
        self.assertGreater(np.max(np.abs(steps_of(spec) - before @ turn)), 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            spec = graph.to_spec(site_positions=elsewhere.tolist(), metadata={"periodic_vectors": (2.0 * turn).tolist()})
            np.testing.assert_allclose(steps_of(spec), before @ turn, atol=1.0e-9)
            sheared = np.array([[1.0, 0.0], [0.2, 1.1]]) @ turn
            for key, given, told in (("as sums", sums, [True]), ("in order", np.eye(2), [])):
                with self.subTest("a lattice that was sheared", periods=key):
                    spec = graph.to_spec(site_positions=(sites @ sheared).tolist(), metadata={"periodic_vectors": (2.0 * given @ sheared).tolist()})
                    np.testing.assert_allclose(steps_of(spec), before @ sheared, atol=1.0e-9)
                    self.assertEqual(["if it was stretched or sheared" in x for x in spec._unused_input_notes], told)

    def test_remarks_in_copies_and_files(self):
        """
        How the lattice was read where its sites do not show it is also said by a copy with another field, a file, and the specification of the graph, in the
        same words. Negative control: a lattice that was turned without any doubt, and one that is the same with its period in the other direction, have no
        remark, nor have their copies.
        """
        turn, quarter = np.array([[0.6, 0.8], [-0.8, 0.6]]), np.array([[0.0, 1.0], [-1.0, 0.0]])
        bonds = [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.3), (0, 0, (1, 1), -0.2)]
        row, square, strip = (unit_cells(np.eye(2).tolist(), [[0.0, 0.0]], bonds, shape) for shape in ((1, 3), (3, 3), (3, 4)))
        ribbon = CrystalSpinGraph.from_unit_cell(np.eye(2).tolist(), [[0.0, 0.0]], bonds, shape=(3, 3), bc=("periodic", "open"))  # three rows are enough to show a shear
        along, sums, tilt, almost = np.eye(1), np.array([[1.0, 0.0], [1.0, 1.0]]), np.array([[1.0, 0.0], [0.3, 1.0]]), np.array([[1.0, 0.0], [2.9, 1.0]])
        for name, graph, shape, change, given, text, warned in (
            ("a turned row", row, (1, 3), turn, np.eye(2), "alone do not show how this lattice was turned", False),
            ("a stretched row", row, (1, 3), np.diag([2.0, 0.5]), np.eye(2), "Are they in that order?", True),
            ("turned onto itself", square, (3, 3), quarter, None, "turned or mirrored so that its periods are the same", False),
            ("a sheared ribbon", ribbon, (3,), tilt, along, "if it was stretched or sheared", False),
            ("a sheared ribbon, its period in the other direction", ribbon, (3,), tilt, -along, "if it was stretched or sheared", False),
            ("a ribbon sheared by almost its period", ribbon, (3,), almost, along, "with much less strain if some of them are written in other copies", True),
            ("a ribbon with its period in the other direction", ribbon, (3,), np.eye(2), -along, None, False), ("a turned ribbon", ribbon, (3,), turn, along, None, False),
            ("a row with sums of its periods", row, (1, 3), np.eye(2), sums, "in another order, with other signs or as sums", False),
            ("other periods", square, (3, 3), np.eye(2), 1.5 * np.eye(2), "are not the periods of the unit cell", True),
            ("no doubt", strip, (3, 4), turn, np.eye(2), None, False), ("no doubt, sums", strip, (3, 4), turn, sums, None, False),
        ):
            sites, notes = np.array(graph.site_positions)[:, :2] @ change, {} if given is None else {"periodic_vectors": (given @ np.diag(shape) @ np.eye(len(shape), 2) @ change).tolist()}
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                spec = graph.to_spec(site_positions=sites.tolist(), metadata=notes)
            self.assertEqual([str(w.message) for w in seen], list(spec._unused_input_notes) * warned)
            self.assertEqual([text in note for note in spec._unused_input_notes], [True] * (text is not None))
            for way, same in (
                ("another field", lambda: dataclasses.replace(spec, hz=0.3)), ("a file", lambda: SpinModelSpec.from_dict(json.loads(json.dumps(spec.to_dict())))),
                ("the graph", lambda: spec.to_spin_graph().to_spec()), ("moved", lambda: dataclasses.replace(spec, site_positions=(sites + 1.0).tolist())),
            ):
                with self.subTest(name, way=way), warnings.catch_warnings(record=True) as again:
                    warnings.simplefilter("always")
                    copied = same()
                    self.assertEqual([str(w.message) for w in again], [str(w.message) for w in seen])
                    self.assertEqual(copied._unused_input_notes, spec._unused_input_notes)
                    self.assertEqual(eq.analyze_model(copied)["geometry_warnings"][: len(spec._unused_input_notes)], list(spec._unused_input_notes))

    def test_periods_put_right_in_a_copy(self):
        """
        Wrong periods, or sites without theirs, and then the right ones in a copy of the specification, as its warning asks for: the spin waves are those of the
        turned lattice, as if the right periods had been given at first, for a saved file as well, and for a graph, which can have its sites in another
        order, and the model of a plane made from it. Negative control: while the periods are wrong, the spin waves are others. A lattice that was not
        changed has one record only.
        """
        turn, unit = np.array([[0.6, 0.8], [-0.8, 0.6]]), 3.1
        bonds, waves = [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.3), (0, 0, (2, 1), -0.2)], np.array(TestSpinWaves.WAVES) / 3.1
        for shape, ordered in (((1, 3), False), ((4, 3), True)):
            graph = CrystalSpinGraph.from_unit_cell(np.eye(2).tolist(), [[0.0, 0.0]], bonds, shape=shape, optimize_1d_ordering=ordered)
            self.assertNotIn("unit_cell_as_made", graph.to_spec(site_positions=(graph.site_positions + 1.0).tolist()).metadata)
            sites, periods = (unit * np.array(x)[:, :2] @ turn for x in (graph.site_positions, np.diag(shape)))
            right = magnons(unit * turn, [[0.0, 0.0]], bonds, waves, shape)
            for name, positions, vectors, other in (
                ("a wrong number", sites, periods + [[0.7, 0.0], [0.0, 0.0]], True), ("another unit", sites, periods / unit, True), ("no periods", sites, None, False),
                ("the sites as before", np.array(graph.site_positions)[:, :2], periods, True), ("another order", sites, periods[::-1], True),
            ):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    wrong = graph.to_spec(site_positions=positions.tolist(), metadata={} if vectors is None else {"periodic_vectors": vectors.tolist()})
                shown = name == "another order" and shape == (4, 3)  # the sites tell how this lattice was turned
                self.assertEqual(len(wrong._unused_input_notes), int(not shown))
                saved = SpinModelSpec.from_dict(json.loads(json.dumps(wrong.to_dict())))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    other_numbers = dataclasses.replace(saved, optimize_1d_ordering=True).to_spin_graph()
                order = other_numbers.mps_to_orig.tolist()
                self.assertEqual(order != sorted(order), ordered)
                for way, make in (
                    ("copy", lambda: wrong), ("copy of a copy", lambda: dataclasses.replace(wrong, hz=0.1)), ("file", lambda: saved), ("graph", other_numbers.to_spec),
                    ("plane", lambda: other_numbers.to_frustrated_2d_model().to_spec()),
                ):
                    with self.subTest(shape=shape, name=name, way=way), warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        first, now = make(), sites[order] if way in ("graph", "plane") else sites
                        spec = dataclasses.replace(first, hz=0.0, site_positions=now.tolist(), metadata={**first.metadata, "periodic_vectors": periods.tolist()})
                        np.testing.assert_allclose(spin_waves(spec, waves)[0], right, atol=1.0e-9)
                        at_once = graph.to_spec(site_positions=sites.tolist(), metadata={"periodic_vectors": periods.tolist()})
                        self.assertEqual(spec._unused_input_notes, at_once._unused_input_notes)
                        if other and not shown:
                            self.assertGreater(np.max(np.abs(spin_waves(first, waves)[0] - right)), 0.03 * np.max(right))

    def test_numbers_of_the_sites(self):
        """
        The same sites with other numbers: the same words, and the same steps of the bonds. One of the sites was moved, or one period is too long, so that the
        lattice fits only nearly, and from some sites more than from others. Two rows that are almost at the same height show a mirror image only by a small
        distance, and of both readings the one counts that the sites fit better. With two decimals, or at still more equal heights, both fit, and a warning comes
        if it matters. Negative control: the steps of the mirror image are others.
        """
        rng, square, mirror = np.random.default_rng(3), np.eye(2), np.diag([1.0, -1.0])
        bonds = [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.3), (0, 0, (2, 1), -0.2)]

        def read(graph, order, positions, periods):
            """The words for a lattice whose sites have another order, and the steps of its bonds in the numbers from before."""
            info, back = graph.unit_cell_info, np.argsort(order)
            other = {key: [info[key][k] for k in order] for key in ("cell_coords", "sublattices")}
            other |= {key: [[int(back[u]), int(back[v]), j, step] for u, v, j, step in info[key]] for key in ("explicit_bonds", "bonds_to_own_copies")}
            notes, sites = {"unit_cell_info": {**info, **other}, "periodic_vectors": np.array(periods).tolist()}, np.array(positions)[order]
            found, told = unit_cell_of_sites(notes, sites.tolist(), [])
            return told, None if found["unit_cell_info"] is None else np.array([step for *_, step in noted_bonds(found["unit_cell_info"], sites)[0]])

        plain = unit_cells(square.tolist(), [[0.0, 0.0]], bonds, (4, 3))
        places, turn = np.array(plain.site_positions)[:, :2], np.array([[0.6, 0.8], [-0.8, 0.6]])
        one_moved = places + np.outer(np.arange(12) == 0, [0.0, 0.04])
        for name, positions, periods in (
            ("one site moved", one_moved @ turn, np.diag([4.0, 3.0]) @ turn), ("a period too long", places @ turn, np.diag([4.2, 3.0]) @ turn),
            ("as it is", places @ turn, np.diag([4.0, 3.0]) @ turn),
        ):
            told, steps = read(plain, np.arange(12), positions, periods)
            self.assertEqual(len(told), int(name != "as it is"))
            for order in (np.arange(12)[::-1], *(rng.permutation(12) for _ in range(6))):
                with self.subTest(name, order=order.tolist()):
                    words, same = read(plain, order, positions, periods)
                    self.assertEqual(words, told)
                    self.assertEqual(same is None, steps is None)
                    if steps is not None:
                        np.testing.assert_allclose(same, steps, atol=1.0e-9)
        for height, decimals, shown in ((0.004, 15, True), (0.004, 2, False), (0.0004, 15, False)):
            flat = unit_cells(square.tolist(), [[0.0, 0.0], [0.4, height]], [(0, 1, (0, 0), -1.0), (1, 0, (1, 1), -0.3)], (3, 1))
            places, before = np.array(flat.site_positions)[:, :2], np.array([step[:2] for *_, step in flat.unit_cell_info["explicit_bonds"]])
            self.assertGreater(np.max(np.abs(before @ mirror - before)), 1.0)
            for order in (np.arange(6), np.arange(6)[::-1], *(rng.permutation(6) for _ in range(6))):
                with self.subTest("almost one row", height=height, decimals=decimals, order=order.tolist()):
                    told, steps = read(flat, order, np.round(places @ mirror, decimals), np.diag([3.0, 1.0]) @ mirror)
                    self.assertEqual([("do not show whether the lattice was turned" in text, warns) for text, warns in told], [(True, True)] * (not shown))
                    if shown:
                        np.testing.assert_allclose(steps[: len(before), :2], before @ mirror, atol=1.0e-9)

    def test_another_order_and_another_form(self):
        """
        The periods of the lattice before in another order, with sites that fit them only if the lattice is sheared: a cubic crystal with one free direction,
        turned by half a turn about it, with the sites in other copies. They fit without a strain if it was turned, so that the steps are right in every order
        of the list. Negative control: the steps without a turn are others.
        """
        cell, places = np.eye(3), np.array([[0.0, 0.0, 0.0], [0.10, -0.50, -0.09]])
        bonds = [(0, 1, (1, -1, -2), -np.eye(3)), (1, 1, (0, 1, 0), -np.eye(3)), (1, 1, (0, 0, 1), -0.5 * np.eye(3))]
        graph, turn = CrystalSpinGraph.from_unit_cell(cell.tolist(), places.tolist(), bonds, shape=(1, 2, 2), bc=("open", "periodic", "periodic")), np.diag([1.0, -1.0, -1.0])
        periods = 2.0 * cell[1:] @ turn
        sites = graph.site_positions @ turn + np.array([[1, 0], [0, -1], [0, 1], [-1, 0], [0, 0], [1, 1], [0, 0], [-1, 1]]) @ periods
        before = np.array([step for *_, step in graph.to_spec().to_spin_graph().single_bonds])
        self.assertGreater(np.max(np.abs(before - before @ turn)), 1.0)
        for order in (np.eye(2), np.array([[1, 0], [-2, -1]]), np.eye(2)[::-1], -np.eye(2)):
            with self.subTest(order=order.tolist()), warnings.catch_warnings():
                warnings.simplefilter("error")
                spec = graph.to_spec(site_positions=sites.tolist(), metadata={"periodic_vectors": (order @ periods).tolist()})
                np.testing.assert_allclose([step for *_, step in spec.to_spin_graph().single_bonds], before @ turn, atol=1.0e-9)

    def test_the_lattice_before_in_another_order(self):
        """
        The lattice as it was made, with its periods in another order and its sites in other copies. One site or few in a cell do not show that it was not
        turned onto itself, which a note says. With many sites, in the order of the cell, or if the bonds of every turned lattice are the same, there is nothing
        to say. Negative control: the values do not change, but those of a lattice turned onto itself do.
        """
        bonds, waves = with_coupling(NEXT[:2], -1.0) + with_coupling(NEXT[2:], -0.3), np.array(TestSpinWaves.WAVES)
        sixth = np.array([[0.5, 0.5 * S3], [-0.5 * S3, 0.5]])
        for shape, sums, noted in (((2, 1), [[1, 2], [0, -1]], True), ((2, 1), [[1, 0], [0, 1]], False), ((3, 3), [[0, 1], [1, 0]], False)):
            graph, periods = unit_cells(TRIANGULAR, [[0.0, 0.0]], bonds, shape), np.array(shape)[:, None] * np.array(TRIANGULAR)
            right = flipped_spin(TRIANGULAR, [[0.0, 0.0]], bonds, waves, shape)
            self.assertGreater(np.max(np.abs(flipped_spin(np.array(TRIANGULAR) @ sixth, [[0.0, 0.0]], bonds, waves, shape) - right)), 0.05 * np.max(right))
            copies = np.outer(np.arange(len(graph.site_positions)) % 2, periods[1]) * (shape == (2, 1))
            with self.subTest(shape=shape, sums=sums), warnings.catch_warnings():
                warnings.simplefilter("error")
                sites = np.array(graph.site_positions)[:, :2] + copies
                spec = graph.to_spec(site_positions=sites.tolist(), metadata={"periodic_vectors": (np.array(sums) @ periods).tolist()})
                np.testing.assert_allclose(spin_waves(spec, waves)[0], right, atol=1.0e-9)
                self.assertEqual(["in another order, with other signs or as sums" in note for note in spec._unused_input_notes], [True] * noted)
        nearly_square, signs, swapped = np.diag([1.0, 1.01]), -np.eye(2), np.eye(2)[::-1]  # definition: the sides differ by 1 %, which shows their order
        for cell, second, shape, sums, noted in (
            (np.eye(2), -0.3, (1, 1), signs, True), (np.eye(2), -1.0, (1, 1), signs, False), (np.eye(2), -0.3, (1, 2), signs, False), (nearly_square, -0.3, (1, 1), swapped, True),
            (nearly_square, -0.3, (1, 1), signs, False), (np.array(TRIANGULAR), -1.0, (1, 1), signs, False), (np.array(TRIANGULAR), -0.3, (1, 1), signs, True),
        ):
            bonds = [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), second), *[(0, 0, (1, -1), -1.0)] * bool(cell[1, 0])]
            graph, periods = unit_cells(cell.tolist(), [[0.0, 0.0]], bonds, shape), sums @ np.diag(shape) @ cell
            with self.subTest("one site", cell=cell.tolist(), second=second, shape=shape, sums=sums.tolist()), warnings.catch_warnings():
                warnings.simplefilter("error")
                spec = graph.to_spec(site_positions=np.array(graph.site_positions)[:, :2].tolist(), metadata={"periodic_vectors": periods.tolist()})
                np.testing.assert_allclose(spin_waves(spec, waves)[0], flipped_spin(cell, [[0.0, 0.0]], bonds, waves, shape), atol=1.0e-9)
                self.assertEqual(["in another order, with other signs or as sums" in note for note in spec._unused_input_notes], [True] * noted)

    def test_turned_lattices_with_a_moved_site(self):
        """
        A square turned by half a turn or mirrored has its periods again, with other signs. With one site that is moved by 2 % of the cell (5 % where it is in
        another unit as well) it is still the turned one: its bonds follow, and a warning names the move. Negative control: with the bonds of the lattice
        before, each to the copy that is next to the old step, they are three times as long or longer, and the spin waves are others.
        """
        square, far = [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -1.0)], [(0, 0, (1,), -1.0), (0, 0, (2,), -0.6)]
        for name, cell, bonds, shape, change, unit, move in (
            ("half a turn", np.eye(2), square, (3, 3), -np.eye(2), 1.0, 0.02), ("mirrored", np.eye(2), square, (4, 4), np.diag([-3.2, 3.2]), 3.2, 0.05),
            ("chain", np.eye(1), far, (5,), -np.eye(1), 1.0, 0.02), ("longer chain", np.eye(1), far, (6,), -np.eye(1), 1.0, 0.02),
        ):
            graph, waves = unit_cells(cell.tolist(), [[0.0] * len(cell)], bonds, shape), np.array(TestSpinWaves.WAVES)[:, : len(cell)] / unit
            right = flipped_spin(cell @ change, [[0.0] * len(cell)], bonds, waves, shape)
            places = np.array(graph.site_positions)[:, : len(cell)]
            moved = places @ change + unit * move * np.outer(np.arange(len(places)) == 1, np.eye(len(cell))[0])
            notes = {"periodic_vectors": (np.diag(shape) @ cell @ change).tolist()}
            with self.subTest(name), self.assertWarnsRegex(UserWarning, "are not those of the unit cell"):
                spec = graph.to_spec(site_positions=moved.tolist(), metadata=notes)
            np.testing.assert_allclose(spin_waves(spec, waves)[0], right, atol=1.0e-9)
            lengths = [np.linalg.norm(step) for *_, step in spec.to_spin_graph().single_bonds]
            longest_bond = unit * (1.06 if len(cell) == 2 else 2.03)  # definition: of the neighbours, and the second ones of the chain, with the move
            self.assertLess(max(lengths), longest_bond)
            # a list of these bonds that leads to the copies next to the old steps, as it was once
            periods = np.diag(shape) @ cell @ change
            old = []
            for (u, v, j, step) in graph.single_bonds:
                between, step = moved[v] - moved[u], unit * np.array(step)[: len(cell)]
                old.append((u, v, j[0, 0], between + np.rint((step - between) @ np.linalg.inv(periods)) @ periods))
            matrix = np.zeros((len(waves), len(places), len(places)), dtype=complex)
            for k, q in enumerate(waves):
                for u, v, j, step in old:
                    matrix[k, u, v] += 0.5 * j * np.exp(1j * q @ step)
                    matrix[k, v, u] += 0.5 * j * np.exp(-1j * q @ step)
                    matrix[k, u, u] -= 0.5 * j
                    matrix[k, v, v] -= 0.5 * j
            self.assertGreater(np.max(np.abs(np.linalg.eigvalsh(matrix) - right)), 0.05 * np.max(right))

    def test_lattices_in_metres(self):
        """
        Crystals in metres, turned out of their line or plane, with the periods in another order or with other signs: the sites show it in this unit as well,
        also with few digits, as of a file with two decimals in angstrom, and in picometres with whole numbers. Negative control: the lattice before has
        other spin waves.
        """
        turn = np.linalg.qr(np.array([[0.3, 0.5, 0.8], [0.1, -0.9, 0.2], [0.7, 0.1, -0.4]]))[0]
        row, layer = [(0, 0, (1,), -1.0), (0, 0, (3,), -0.3)], with_coupling(NEXT, -1.0) + [(0, 0, (1, 1), -0.3)]  # the second one is longer than half the ring
        for name, cell, bonds, shape, sums in (
            ("chain", [[1.0, 0.0, 0.0]], row, (4,), -np.eye(1)), ("layer", np.pad(TRIANGULAR, ((0, 0), (0, 1))), layer, (3, 3), np.eye(2)[::-1]),
        ):
            graph, waves = CrystalSpinGraph.from_unit_cell(np.array(cell).tolist(), [[0.0] * 3], bonds, shape=shape), np.array([[0.7, 0.2, 0.4], [2.5, 0.3, 1.1]])
            periods = np.array(shape)[:, None] * np.array(cell)
            right, before = (flipped_spin(np.array(cell) @ x, [[0.0] * 3], bonds, waves, shape) for x in (turn, np.eye(3)))
            self.assertGreater(np.max(np.abs(before - right)), 0.1 * np.max(right))
            few = 0.02 * np.max(right)
            for unit, decimals, within in ((1.0, 15, 1.0e-9), (1.0e-3, 18, 1.0e-9), (1.0e-10, 25, 1.0e-9), (3.3333e-10, 12, few), (320.47, 0, few)):  # definition: units
                with self.subTest(name, unit=unit), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    sites, given = (np.round(unit * x @ turn, decimals).tolist() for x in (graph.site_positions, sums @ periods))
                    spec = graph.to_spec(site_positions=sites, metadata={"periodic_vectors": given})
                    np.testing.assert_allclose(spin_waves(spec, waves / unit)[0], right, atol=within)

    def test_ribbons_in_another_unit(self):
        """
        The sites of a ribbon were put into another unit of length and not its periods, which were not given or are the old ones. The ribbon could also have been
        made narrower or wider, so the question is asked whether the units are the same, also if one row is written in the next copy, or the rows are relaxed.
        Negative control: the bonds lead to other copies. Nothing is said about periods in the unit of the sites, nor about rows that are further apart.
        """
        bonds, waves = [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.5), (0, 0, (1, 1), -0.3)], np.array([[0.7, 0.2], [2.5, 0.3]])
        question = "they have its form in another unit of length"
        for shape, unit, moved, relaxed in itertools.product(((1, 3), (1, 4), (3, 2)), (10.0, 0.1, 1.0e-10), (0, 1), (0.0, 0.03)):
            graph = CrystalSpinGraph.from_unit_cell(np.eye(2).tolist(), [[0.0, 0.0]], bonds, shape=shape, bc=["periodic", "open"])
            sites, period = np.array(graph.site_positions)[:, :2], [[float(shape[0]), 0.0]]
            sites = sites + np.outer(moved * shape[0] * (sites[:, 1] == 1.0) + relaxed * (-1.0) ** sites[:, 1], [1.0, 0.0])  # the second row, in the next copy
            for given in (None, period):
                with self.subTest(shape=shape, unit=unit, moved=moved, relaxed=relaxed, given=given), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    notes = dict(graph.to_spec().metadata) if given is None else {"periodic_vectors": given}
                    spec = dataclasses.replace(graph.to_spec(), site_positions=(unit * sites).tolist(), metadata={**graph.to_spec().metadata, **notes})
                    self.assertEqual([question in str(w.message) or "If all sites were turned, stretched or are in another unit" in str(w.message) for w in seen], [True])
                    right = flipped_spin(np.eye(2), [[0.0, 0.0]], bonds, waves, shape, free=(1,))
                    self.assertGreater(np.max(np.abs(spin_waves(spec, waves / unit)[0] - right)), 0.01)
            if not relaxed:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    spec = graph.to_spec(site_positions=(unit * sites).tolist(), metadata={"periodic_vectors": (unit * np.array(period)).tolist()})
                np.testing.assert_allclose(spin_waves(spec, waves / unit)[0], right, atol=1.0e-9)
        wide = sites * [1.0, 2.0] - np.outer(moved * shape[0] * (sites[:, 1] == 1.0) + relaxed * (-1.0) ** sites[:, 1], [1.0, 0.0])  # rows of three sites
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            graph.to_spec(site_positions=wide.tolist(), metadata={"periodic_vectors": period})
        legs = [(k, k, (1,), -1.0) for k in range(3)] + [(0, 1, (0,), -0.5), (1, 2, (0,), -0.4)]  # of a ladder: another distance of them alone is no doubt
        ladder = CrystalSpinGraph.from_unit_cell([[1.0]], [[0.0, 0.0], [0.2, 1.0], [0.0, 2.1]], legs, shape=(2,))
        for wider in (0.93, 1.08, 1.15):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                ladder.to_spec(site_positions=(np.array(ladder.site_positions) * [1.0, wider]).tolist())
        for shape, unit, higher, aside in itertools.product(((1, 3), (3, 3), (3, 4)), (10.0, 1.0e10, 1.0e-10), (0.8, 1.15, 1.3), (0.0, 0.08)):
            graph = CrystalSpinGraph.from_unit_cell(np.eye(2).tolist(), [[0.0, 0.0]], bonds, shape=shape, bc=["periodic", "open"])
            places = np.array(graph.site_positions)[:, :2] * [1.0, higher]  # the rows are also nearer or further apart than before, and perhaps moved
            places[:, 0] += aside * (-1.0) ** np.rint(places[:, 1] / higher)
            for given in ({}, {"periodic_vectors": [[float(shape[0]), 0.0]]}):
                with self.subTest("other rows", shape=shape, unit=unit, higher=higher, aside=aside, given=given), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    graph.to_spec(site_positions=(unit * places).tolist(), metadata=given)
                    self.assertEqual([question in str(w.message) or "If all sites were turned, stretched or are in another unit" in str(w.message) for w in seen], [True])

    def test_many_sites_and_long_cells(self):
        """
        The memory for a changed lattice grows with its number of sites, not with the square of it, and a cell with one long side needs no search: the number
        of decompositions of matrices is small. Negative control: one matrix with a row and a column for each site would be larger than the limit.
        """
        turn, side = np.array([[0.6, 0.8], [-0.8, 0.6]]), 40
        graph = unit_cells(np.eye(2).tolist(), [[0.0, 0.0]], [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.5)], (side, side))
        places, notes = (np.array(graph.site_positions)[:, :2] @ turn).tolist(), {"periodic_vectors": (side * turn).tolist()}
        one_matrix = 8 * side**4  # definition: bytes of a matrix with a row and a column for each site
        tracemalloc.start()
        try:
            unit_cell_of_sites({**graph.to_spec().metadata, **notes}, places, [])
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 0.3 * one_matrix)
        long = np.diag([3.8, 3.8, 100.0])  # definition: sides in angstrom, as of a layer with a vacuum
        layer = CrystalSpinGraph.from_unit_cell(long.tolist(), [[0.0] * 3], [(0, 0, (1, 0, 0), -1.0), (0, 0, (0, 1, 0), -0.4)], shape=(1, 1, 1))
        with mock.patch("numpy.linalg.svd", wraps=np.linalg.svd) as calls, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            layer.to_spec(metadata={"periodic_vectors": long[[1, 2, 0]].tolist()})
        self.assertLess(calls.call_count, 200)  # definition: three for each of the 16 ways to turn a tetragonal cell, and for the sites in other copies

    def test_vectors_of_zeros(self):
        """A vector of zeros, as some programs write it for the direction across a layer, is no period, and nothing is said. Of a list of bonds it is refused."""
        bonds, waves = with_coupling(NEXT, -1.0) + [(0, 0, (1, 1), -0.3)], np.array(TestSpinWaves.WAVES)
        graph, right = unit_cells(TRIANGULAR, [[0.0, 0.0]], bonds, (3, 3)), magnons(TRIANGULAR, [[0.0, 0.0]], bonds, waves, (3, 3))
        cell = np.pad(TRIANGULAR, ((0, 1), (0, 1)))
        for key, given in (("lattice_vectors", cell), ("lattice_vectors", 3.0 * cell), ("periodic_vectors", 3.0 * cell), ("periodic_vectors", 3.0 * cell[[2, 0, 1]])):
            with self.subTest(key=key, given=given.tolist()), warnings.catch_warnings():
                warnings.simplefilter("error")
                spec = graph.to_spec(metadata={key: given.tolist()})
                np.testing.assert_allclose(spin_waves(spec, waves)[0], right, atol=1.0e-9)
                self.assertEqual(spec._unused_input_notes, ())
        listed = SpinModelSpec("custom_spin_lattice", n_sites=9, custom_bonds=graph.to_spec().custom_bonds, site_positions=graph.site_positions.tolist(), metadata={"periodic_vectors": (3.0 * cell).tolist()})
        with self.assertRaisesRegex(ValueError, "none of them zero"):
            spin_waves(listed, waves)

    def test_notes_in_the_result_of_the_spin_waves(self):
        """What a specification says about its lattice is in the result of each way to the spin waves."""
        graph = unit_cells(np.eye(2).tolist(), [[0.0, 0.0]], [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.3)], (1, 1))
        spec = graph.to_spec(metadata={"periodic_vectors": [[0.6, 0.8], [-0.8, 0.6]]})
        for way, found in (("directly", eq.run_lswt_experiment(spec)), ("with a certificate", eq.run_experiment(spec, solver="lswt")["certificate"])):
            with self.subTest(way):
                self.assertEqual(["alone do not show how this lattice was turned" in note for note in found["geometry_warnings"]], [True])

    def test_stretched_cell_that_looks_turned(self):
        """
        One site in one cell: a stretched cell with its vectors in order can look like the cell before with exchanged vectors, within a percent or to all
        digits. The order of the list counts, and a note says so if the cell changed by more than a percent. Negative control: the exchanged cell has other
        spin waves.
        """
        flat, deep = np.array(TestSpinWaves.WAVES), np.array([[0.7, 0.2, 0.4], [2.5, 0.3, 1.1]])
        for before, after, noted in (
            ((1.0, 1.1), (1.1, 1.0 / 1.095), True), ((1.0, 1.01), (1.02, 1.01), False), ((5.40, 5.45), (5.47, 5.42), False), ((1.0, 1.05), (1.05, 1.0), True),
            ((1.0, 1.05, 3.0), (1.05, 1.0, 3.0), True), ((5.40, 5.45, 7.60), (5.47, 5.42, 7.60), True),
        ):
            sides, far = len(before), [(0, 0, (1, 2), -1.0), (0, 0, (1, 0), -0.4)] if len(before) == 2 else [(0, 0, (1, 2, 0), -1.0), (0, 0, (1, 0, 0), -0.4), (0, 0, (0, 0, 1), -0.2)]
            waves, place = (flat if sides == 2 else deep) / before[0], [[0.0] * sides]
            graph, right = unit_cells(np.diag(before).tolist(), place, far, (1,) * sides), magnons(np.diag(after), place, far, waves, (1,) * sides)
            for key in ("periodic_vectors", "lattice_vectors"):
                with self.subTest(before=before, after=after, key=key), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    spec = graph.to_spec(metadata={key: np.diag(after).tolist()})
                    np.testing.assert_allclose(spin_waves(spec, waves)[0], right, atol=1.0e-9)
                    self.assertEqual(["alone do not show how this lattice was turned or stretched" in x for x in spec._unused_input_notes], [True] * noted)
            exchanged = magnons(np.diag(after)[[1, 0, *range(2, sides)]], place, far, waves, (1,) * sides)
            self.assertGreater(np.max(np.abs(exchanged - right)), 0.1 * np.max(right))
        # the magnetic sites of an orthorhombic perovskite (Pbnm), whose sides a and b change their order, in one cell and in several
        before, after = np.diag([5.40, 5.45, 7.60]), np.diag([5.47, 5.42, 7.60])
        sites, bonds = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, 0.5]]), [(k, k + 1, (x, y, 0), -1.0) for k in (0, 2) for x in (0, -1) for y in (0, -1)]
        bonds += [(k, k + 2, (0, 0, z), -0.5) for k in (0, 1) for z in (0, -1)] + [(k, k, step, j) for k in range(4) for step, j in (((1, 0, 0), -0.3), ((0, 1, 0), -0.1))]
        for shape, noted in (((1, 1, 1), True), ((2, 1, 1), False), ((2, 2, 1), False)):
            graph, right = unit_cells(before.tolist(), (sites @ before).tolist(), bonds, shape), magnons(after, sites @ after, bonds, deep / 5.4, shape)
            for key, number in (("periodic_vectors", np.array(shape)), ("lattice_vectors", 1)):
                with self.subTest("four sites", shape=shape, key=key), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    places = np.array(graph.site_positions) @ np.linalg.inv(before) @ after
                    spec = graph.to_spec(site_positions=places.tolist(), metadata={key: (number * after).tolist()})
                    np.testing.assert_allclose(spin_waves(spec, deep / 5.4)[0], right, atol=1.0e-9)
                    self.assertEqual(["alone do not show how this lattice was turned or stretched" in x for x in spec._unused_input_notes], [True] * noted)
        turned = after[[1, 0, 2]][:, [1, 0, 2]]  # the cell with a and b exchanged, and its sides along y and x
        self.assertGreater(np.max(np.abs(magnons(turned, sites @ turned, bonds, deep[:, [1, 0, 2]] / 5.4, (1, 1, 1)) - magnons(after, sites @ after, bonds, deep / 5.4, (1, 1, 1)))), 0.1)
        waves = flat
        # the periods as they were, with two digits and in another order, are no stretched cell
        cell, bonds = np.array([[1.0, 0.0], [0.0, 1.3]]), [(0, 0, (0, 1), -1.0), (0, 0, (1, 0), -0.4)]
        graph, as_before = unit_cells((cell + [[0.004, 0.0], [0.0, -0.004]]).tolist(), [[0.0, 0.0]], bonds, (1, 1)), magnons(cell, [[0.0, 0.0]], bonds, waves, (1, 1))
        for key in ("periodic_vectors", "lattice_vectors"):
            with self.subTest("two digits", key=key), warnings.catch_warnings():
                warnings.simplefilter("error")
                spec = graph.to_spec(metadata={key: cell[::-1].tolist()})
                np.testing.assert_allclose(spin_waves(spec, waves)[0], as_before, atol=1.0e-9)

    def test_places_with_few_digits(self):
        """
        Sites and vectors in angstrom with two decimals, as in many files, are those of the lattice, turned or not, and nothing is said. The sites of many cells
        tell the vectors of one cell better than two decimals. With one decimal they may be too far off, which gives a warning; the lattice is not taken for its
        mirror image, which fits as badly. Negative control: that lattice has other spin waves.
        """
        side, flat = 3.2047, np.array(TestSpinWaves.WAVES)
        oblique, turn = (side * np.array([[1.0, 0.0], [0.31, 1.1]])).tolist(), np.array([[0.6, 0.8], [-0.8, 0.6]])
        bonds, shape, waves = [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.5), (0, 0, (1, 1), -0.3)], (12, 2), flat / side
        graph = unit_cells(oblique, [[0.0, 0.0]], bonds, shape)
        for change in (np.eye(2), turn):
            cell = np.array(oblique) @ change
            sites, right = np.round(np.array(graph.site_positions)[:, :2] @ change, 2), magnons(cell, [[0.0, 0.0]], bonds, waves, shape)
            for notes in ({}, {"periodic_vectors": np.round(np.diag(shape) @ cell, 2).tolist()}, {"lattice_vectors": np.round(cell, 2).tolist()}):
                if notes or change is not turn:
                    with self.subTest(list(notes), turned=change is turn), warnings.catch_warnings():
                        warnings.simplefilter("error")
                        spec = graph.to_spec(site_positions=sites.tolist(), metadata=notes)
                        found, told = spin_waves(spec, waves)
                        self.assertLess(np.max(np.abs(found - right)), 5.0e-3 * np.max(right))
                        self.assertEqual((told, spec._unused_input_notes), ([], ()))
                        of_the_lattice = np.diag(shape) @ np.array(spec.metadata["unit_cell_info"]["bravais_vectors"])[:, :2]
                        self.assertLess(np.max(np.abs(of_the_lattice - np.diag(shape) @ cell)), 0.01)
        waves = flat / 5.297  # definition: the side of the cell in angstrom
        for change, digits, rows in ((turn, 1, 5), (-np.eye(2), 2, 2)):  # the first fits other signs better, the second the lattice before with other copies
            row = unit_cells((5.297 * np.array(TRIANGULAR)).tolist(), [[0.0, 0.0]], bonds, (1, rows))
            cell = 5.297 * np.array(TRIANGULAR) @ change
            with self.subTest("a row of sites", change=change.tolist(), decimals=digits, rows=rows):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    notes = {"periodic_vectors": np.round(np.diag([1, rows]) @ cell, digits).tolist()}
                    spec = row.to_spec(site_positions=np.round(np.array(row.site_positions)[:, :2] @ change, digits).tolist(), metadata=notes)
                np.testing.assert_allclose(np.array(spec.metadata["unit_cell_info"]["bravais_vectors"])[:, :2], cell, atol=0.1)
                right = magnons(cell, [[0.0, 0.0]], bonds, waves, (1, rows))
                self.assertLess(np.max(np.abs(spin_waves(spec, waves)[0] - right)), 0.02 * np.max(right))
        cell, waves = [[4.9426, 0.0], [0.0, 6.7714]], flat / 4.9426  # definition: the sides of the cell in angstrom
        graph, right = unit_cells(cell, [[0.0, 0.0]], bonds, (7, 2)), magnons(cell, [[0.0, 0.0]], bonds, waves, (7, 2))
        kept = graph.to_spec(site_positions=np.round(np.array(graph.site_positions)[:, :2], 1).tolist())
        np.testing.assert_allclose(spin_waves(kept, waves)[0], right, atol=1.0e-9)
        self.assertGreater(np.max(np.abs(magnons(cell, [[0.0, 0.0]], bonds, waves * [1.0, -1.0], (7, 2)) - right)), 0.05 * np.max(right))
        for notes in ({}, {"periodic_vectors": (np.diag([7, 2]) @ cell).tolist()}):  # one site that is 2 % of the cell off is a move
            with self.subTest("one site moved", notes=notes), self.assertWarnsRegex(UserWarning, "are not those of the unit cell"):
                graph.to_spec(site_positions=(np.array(graph.site_positions)[:, :2] + np.outer(np.arange(14) == 3, [0.15, 0.0])).tolist(), metadata=notes)

    def test_lattices_turned_onto_themselves(self):
        """
        A lattice that was turned onto the lattice of its own periods needs none in the metadata: its sites show how it was turned, and a note says so. With
        the periods in another order nothing is said, also with two decimals. Where the sites do not fit, the specification asks for the periods. Negative
        control: the bonds of the lattice before give other spin waves.
        """
        rows, waves = [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.3), (0, 0, (1, 1), -0.2)], np.array(TestSpinWaves.WAVES)
        long_side = ([[1.0, 0.0], [3.0, 1.0]], [[0.0, 0.0]], [(0, 0, (1, 0), -1.0), (0, 0, (-3, 1), -0.3)])  # a quarter turn leads its first vector to (-3, 1)
        honeycomb = ([[S3, 0.0], [0.5 * S3, 1.5]], [[0.0, 0.0], [0.5 * S3, 0.5]], [(0, 1, (0, 0), -1.0), (1, 0, (1, 0), -0.6), (1, 0, (0, 1), -0.3)])
        quarter, third = np.array([[0.0, 1.0], [-1.0, 0.0]]), np.array([[-0.5, 0.5 * S3], [-0.5 * S3, -0.5]])
        for name, crystal, shape, change, shown in (
            ("square", (np.eye(2).tolist(), [[0.0, 0.0]], rows), (3, 3), quarter, True), ("honeycomb", honeycomb, (2, 2), third, True),
            ("square, cell with a long side", long_side, (3, 3), quarter, True), ("not onto itself", (np.eye(2).tolist(), [[0.0, 0.0]], rows), (3, 4), quarter, False),
        ):
            graph, right = unit_cells(*crystal, shape), magnons(*crystal, waves @ change.T, shape)
            with self.subTest(name), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                spec = graph.to_spec(site_positions=(np.array(graph.site_positions)[:, :2] @ change + [0.4, 0.1]).tolist())
                self.assertEqual(["whose periods are kept" in str(w.message) for w in seen], [True] * (not shown))
                self.assertEqual(any("turned or mirrored so that its periods are the same" in note for note in spec._unused_input_notes), shown)
                self.assertEqual(bool(np.max(np.abs(spin_waves(spec, waves)[0] - right)) < 1.0e-8), shown)
            self.assertGreater(np.max(np.abs(magnons(*crystal, waves, shape) - right)), 0.02 * np.max(right))
            other_order = (np.array(shape)[:, None] * np.array(crystal[0]) @ change)[::-1]
            for unit, decimals, within in ((1.0, 15, 1.0e-8), (3.2137, 2, 0.02 * np.max(right))) if shown else ():  # definition: a distance of sites in angstrom
                with self.subTest(name, decimals=decimals), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    places, periods = (np.round(unit * np.array(x), decimals).tolist() for x in (np.array(graph.site_positions)[:, :2] @ change, other_order))
                    spec = graph.to_spec(site_positions=places, metadata={"periodic_vectors": periods})
                    self.assertEqual(spec._unused_input_notes, ())
                    self.assertLess(np.max(np.abs(spin_waves(spec, waves / unit)[0] - right)), within)
        ends_free = CrystalSpinGraph.from_unit_cell(np.eye(2).tolist(), [[0.0, 0.0]], [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.3)], shape=(3, 2), bc="open")
        spec = ends_free.to_spec(site_positions=(np.array(ends_free.site_positions)[:, :2] @ quarter).tolist())
        self.assertFalse(any("turned" in note for note in spec._unused_input_notes))  # without periods there is nothing to say
        # The note also comes where the sites fit the lattice before in other copies, or a mirrored one as well as a turned one, but not for a small distortion.
        row, little = (np.eye(2).tolist(), [[0.0, 0.0]], [(0, 0, (1, 1), -0.3), (0, 0, (-1, 1), -1.0)]), math.radians(0.5)
        slight = np.array([[math.cos(little), math.sin(little)], [-math.sin(little), math.cos(little)]])
        for name, crystal, shape, change, notes, noted in (
            ("other copies", long_side, (2, 1), quarter, {}, True), ("a row", row, (3, 1), np.diag([-1.0, 1.0]), {"periodic_vectors": [[3.0, 0.0], [0.0, 1.0]]}, True),
            ("half a degree", (np.eye(2).tolist(), [[0.0, 0.0]], rows), (2, 2), slight, {}, False),
        ):
            graph = unit_cells(*crystal, shape)
            with self.subTest(name), warnings.catch_warnings():
                warnings.simplefilter("error")
                spec = graph.to_spec(site_positions=(np.array(graph.site_positions)[:, :2] @ change).tolist(), metadata=notes)
                self.assertEqual(any("turned or mirrored so that its periods are the same" in note for note in spec._unused_input_notes), noted)
        # written three cells away, the second site of the honeycomb also fits a turned lattice with the same periods: not without a word
        graph, right = unit_cells(*honeycomb, (1, 1)), magnons(*honeycomb, waves, (1, 1))
        for cells, told in (((-1, 1), False), ((-3, 1), True)):
            away = np.array(graph.site_positions)[:, :2] + np.outer([0, 1], np.array(cells) @ np.array(honeycomb[0]))
            with self.subTest("second site in another cell", cells=cells), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                spec = graph.to_spec(site_positions=away.tolist())
                self.assertEqual(["whose periods are kept" in str(w.message) for w in seen], [True] * told)
                np.testing.assert_allclose(spin_waves(spec, waves)[0], right, atol=1.0e-9)

    def test_sites_and_periods_in_different_units(self):
        """
        Ten is one more than three times three: with periods in nm the sites of a lattice of three cells in angstrom look as if they were written in other
        copies of a lattice in nm. This is no lattice in another unit, and a warning asks for the units; so it is for sites that were multiplied by ten, or by
        a side of the cell of 2 to 5 angstrom, while the periods stay. Negative control: sites and periods in the same unit, the sites in other copies, are
        taken.
        """
        layer, waves = with_coupling(NEXT, -1.0) + [(0, 0, (1, 1), -0.3)], np.array(TestSpinWaves.WAVES) / 3.2
        triangular, honeycomb = (3.2 * np.array(TRIANGULAR)).tolist(), [[0.0, 0.0], [1.6, 1.6 / S3]]
        joined = [(0, 1, (0, 0), -1.0), (0, 1, (-1, 0), -0.6), (0, 1, (0, -1), -0.3)]
        for name, crystal, shape in (("triangular", (triangular, [[0.0, 0.0]], layer), (3, 3)), ("honeycomb", (triangular, honeycomb, joined), (1, 1))):
            graph, right = unit_cells(*crystal, shape), magnons(*crystal, waves, shape)
            sites, periods = np.array(graph.site_positions)[:, :2], np.diag(shape) @ np.array(triangular)
            with self.subTest(name, way="periods in nm"):
                with self.assertWarnsRegex(UserWarning, "are not the periods of the unit cell"):
                    spec = graph.to_spec(metadata={"periodic_vectors": (0.1 * periods).tolist()})
                self.assertTrue(any("Are they in the units of the site positions" in x for x in spin_waves(spec, waves)[1]))
                with self.assertWarnsRegex(UserWarning, "are neither the periods"):  # these are not used
                    spec = graph.to_spec(metadata={"lattice_vectors": (0.1 * np.array(triangular)).tolist()})
                np.testing.assert_allclose(spin_waves(spec, waves)[0], right, atol=1.0e-9)
                with self.assertWarnsRegex(UserWarning, "site positions are not those of the unit cell"):  # and the sites were moved
                    graph.to_spec(site_positions=(1.2 * sites).tolist(), metadata={"lattice_vectors": (0.1 * np.array(triangular)).tolist()})
            for notes, told in (({}, "or are in another unit, give their periods"), ({"periodic_vectors": periods.tolist()}, "Are they in the units of metadata")):
                with self.subTest(name, way="sites in another unit", notes=notes), self.assertWarnsRegex(UserWarning, told):
                    graph.to_spec(site_positions=(10.0 * sites).tolist(), metadata=notes)
            # multiples that lead to copies of the same or of other sites: two to five with three cells, and four with the two sites of a honeycomb
            for factor, notes in itertools.product((2.0, 3.0, 4.0, 5.0) if name == "triangular" else (4.0,), ({}, {"periodic_vectors": periods.tolist()})):
                with self.subTest(name, way="sites times a whole number", factor=factor, notes=notes), self.assertWarnsRegex(UserWarning, "are not those of the unit cell"):
                    graph.to_spec(site_positions=(factor * sites).tolist(), metadata=notes)
            elsewhere = sites + np.outer(np.arange(len(sites)) % 2, periods[0]) - np.outer(np.arange(len(sites)) % 3 == 1, periods[1])
            for unit, turn in itertools.product((0.1, 1.0e-10), (np.eye(2), np.array([[0.6, 0.8], [-0.8, 0.6]]), np.array([[0.0, 1.0], [1.0, 0.0]]))):
                with self.subTest(name, way="both in another unit", unit=unit), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    spec = graph.to_spec(site_positions=(unit * elsewhere @ turn).tolist(), metadata={"periodic_vectors": (unit * periods @ turn).tolist()})
                    np.testing.assert_allclose(spin_waves(spec, waves @ turn / unit)[0], right, atol=1.0e-9)

    def test_more_vectors_than_periods(self):
        """
        The third vector of the cell of a layer, or one along free ends, is not used, and the others count as before: for spin waves, Raman lines and the
        stiffness. Bonds that were added to the list can lead along it, and then all of the periods are taken. Negative control: with the nearest copies
        alone the spin waves are others.
        """
        far, waves = with_coupling(NEXT, -1.0) + [(0, 0, (1, 1), -0.3)], np.array(TestSpinWaves.WAVES)
        graph, right = unit_cells(TRIANGULAR, [[0.0, 0.0]], far, (3, 3)), magnons(TRIANGULAR, [[0.0, 0.0]], far, waves, (3, 3))
        cell, up = np.pad(TRIANGULAR, ((0, 0), (0, 1))), [[0.0, 0.0, 10.0]]
        light, magnet = (TestRaman.TILTED, TestRaman.Y), unit_cells_of_two_couplings(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, (-5.0, -5.0)), (3, 3))
        scatterer = unit_cells(TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, 1.0) + [(0, 0, (1, 1), 0.3)], (3, 3))
        stiffness, weight = monte_carlo(magnet, 20.0, 500)[0].spin_stiffness_2d_meV, raman(scatterer.to_spec(), *light)[0]
        for key, given in (("lattice_vectors", [*cell, *up]), ("lattice_vectors", [*(3.0 * cell), *up]), ("periodic_vectors", [*up, *(3.0 * cell)])):
            with self.subTest(key=key, given=np.array(given).tolist()), warnings.catch_warnings():
                warnings.simplefilter("error")
                notes = {key: np.array(given).tolist()}
                spec = graph.to_spec(metadata=notes)
                found, told = spin_waves(spec, waves)
                np.testing.assert_allclose(found, right, atol=1.0e-9)
                self.assertEqual(told, [])
                self.assertEqual([x for x in spec._unused_input_notes if "has more vectors than this lattice has periods" in x and key in x], list(spec._unused_input_notes))
                self.assertEqual(len(spec._unused_input_notes), 1)
                other = dataclasses.replace(magnet, metadata={**magnet.metadata, **notes})
                np.testing.assert_allclose(monte_carlo(other, 20.0, 500)[0].spin_stiffness_2d_meV, stiffness, rtol=1.0e-9)
                self.assertAlmostEqual(raman(scatterer.to_spec(metadata=notes), *light)[0] / weight, 1.0, delta=1.0e-9)
        # one cell of a layer, stretched, the axis across the layer before the others: any two of the three vectors could be its periods
        one, wider = unit_cells(TRIANGULAR, [[0.0, 0.0]], far, (1, 1)), np.diag([1.2, 1.0, 1.0])
        in_plane = magnons((cell @ wider)[:, :2], [[0.0, 0.0]], far, waves, (1, 1))
        for given in ([*up, *(cell @ wider)], [*(cell @ wider), *up]):
            spec = one.to_spec(metadata={"periodic_vectors": np.array(given).tolist()})
            np.testing.assert_allclose(spin_waves(spec, waves)[0], in_plane, atol=1.0e-9)
        # one cell of a layer of a cubic crystal, stretched along one side: the two other vectors look more like the cell before, and are not taken
        cube, equal = np.eye(3), [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -1.0)]
        for columns, by, place in itertools.product((2, 3), (1.005, 1.02, 1.05), (slice(None), [2, 0, 1])):
            layer, longer, q = unit_cells(cube[:2, :columns].tolist(), [[0.0] * columns], equal, (1, 1)), np.diag([by, 1.0, 1.0]), np.pad(waves, ((0, 0), (0, 1)))[:, :columns] + 0.4
            own, across = (flipped_spin((cube @ longer)[x, :columns], [[0.0] * columns], equal, q, (1, 1)) for x in ([0, 1], [1, 2]))
            self.assertGreater(np.max(np.abs(across - own)), 0.1 * np.max(own))
            for key in ("lattice_vectors", "periodic_vectors"):
                with self.subTest("cubic", key=key, columns=columns, by=by, place=place), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    spec = layer.to_spec(metadata={key: (cube @ longer)[place].tolist()})
                    np.testing.assert_allclose(spin_waves(spec, q)[0], own, atol=1.0e-9)
                    numbers = "[1, 2]" if place == slice(None) else "[2, 3]"  # definition: where the two vectors in the plane are in the list
                    self.assertEqual([f"are taken from the vectors {numbers} of the list" in x for x in spec._unused_input_notes if "more vectors" in x], [True])
        # one cell turned out of its plane, so that none of the vectors lies there: two that stretch the cell a lot are not taken, two that do by 5 % are
        tilted, q = np.linalg.qr(np.array([[0.3, 0.5, 0.8], [0.1, -0.9, 0.2], [0.7, 0.1, -0.4]]))[0], np.array([[0.7, 0.2, 0.4], [2.5, 0.3, 1.1]])
        unlike = [(0, 0, (1, 0), -1.0), (0, 0, (0, 1), -0.4)]
        for name, sides, by, place, numbers in (
            ("the axis first", [1.0, 1.5, 1.7], 1.0, [2, 0, 1], "[2, 3]"), ("stretched", [1.0, 1.0, 1.0], 1.05, [0, 1, 2], "[1, 2]"),
            ("with a row of zeros", [1.0, 1.5, 1.7], 1.0, [3, 2, 0, 1], "[3, 4]"),
        ):
            now = np.diag(sides) @ np.diag([by, 1.0, 1.0]) @ tilted
            layer = CrystalSpinGraph.from_unit_cell(np.diag(sides)[:2].tolist(), [[0.0] * 3], unlike, shape=(1, 1))
            with self.subTest("out of the plane", name=name), warnings.catch_warnings():
                warnings.simplefilter("error")
                spec = layer.to_spec(metadata={"periodic_vectors": np.vstack((now, np.zeros(3)))[place].tolist()})
                np.testing.assert_allclose(spin_waves(spec, q)[0], flipped_spin(now[:2], [[0.0] * 3], unlike, q, (1, 1)), atol=1.0e-9)
                self.assertEqual([f"are taken from the vectors {numbers} of the list" in x for x in spec._unused_input_notes if "more vectors" in x], [True])
        # all the vectors of a cell with one free direction, of equal length, turned: their places in the list count
        three, turn = [(0, 0, (1, 0, 0), -1.0), (0, 0, (0, 0, 1), -0.4)], np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        open_cube, q = CrystalSpinGraph.from_unit_cell(cube.tolist(), [[0.0] * 3], three, shape=(1, 1, 3), bc=("periodic", "open", "periodic")), [[0.7, 0.2, 0.4], [2.5, 0.3, 1.1]]
        spec = open_cube.to_spec(site_positions=(open_cube.site_positions @ turn).tolist(), metadata={"lattice_vectors": (cube @ turn).tolist()})
        np.testing.assert_allclose(spin_waves(spec, q)[0], flipped_spin(turn, [[0.0] * 3], three, q, (1, 1, 3), free=(1,)), atol=1.0e-9)
        both = graph.to_spec(metadata={"periodic_vectors": (3.0 * cell).tolist(), "lattice_vectors": (2.0 * cell).tolist()})
        np.testing.assert_allclose(spin_waves(both, waves)[0], right, atol=1.0e-9)
        self.assertEqual(["lattice_vectors'] are not used next to" in x for x in both._unused_input_notes], [True])
        strip = (TRIANGULAR, [[0.0, 0.0]], with_coupling(NEXT, -1.0))
        cut = CrystalSpinGraph.from_unit_cell(*strip, shape=(4, 3), bc=("periodic", "open"))
        own = flipped_spin(*strip, waves, (4, 3), free=(1,))
        for key, given, warns in (("lattice_vectors", TRIANGULAR, False), ("periodic_vectors", (np.diag([4.0, 3.0]) @ TRIANGULAR).tolist(), True)):
            with self.subTest("free ends", key=key), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                spec = cut.to_spec(metadata={key: given})
                np.testing.assert_allclose(spin_waves(spec, waves)[0], own, atol=1.0e-9)
                self.assertEqual(["No bond leads along the others" in str(w.message) for w in seen], [True] * warns)
                self.assertEqual(["No bond leads along the others" in x for x in spec._unused_input_notes], [True])
        with self.subTest("one cell between the free ends"), warnings.catch_warnings():  # a layer that is written as a crystal: nothing to warn about
            warnings.simplefilter("error")
            thin = CrystalSpinGraph.from_unit_cell([[1.0, 0.0], [0.0, 2.0]], [[0.0, 0.0]], [(0, 0, (1, 0), -1.0)], shape=(4, 1), bc=("periodic", "open"))
            thin.to_spec(metadata={"periodic_vectors": [[4.0, 0.0], [0.0, 2.0]]})
        row = CrystalSpinGraph.from_unit_cell([[1.0]], [[0.0]], [(0, 0, (1,), -1.0)], shape=(4,), bc="open").to_spec()
        closed = [*row.custom_bonds, {**row.custom_bonds[0], "u": 3, "v": 0}]
        with self.assertWarnsRegex(UserWarning, "are not the periods of the unit cell"):
            ring = dataclasses.replace(row, custom_bonds=closed, metadata={**row.metadata, "periodic_vectors": [[4.0]]})
        chain = magnons([[1.0]], [[0.0]], [(0, 0, (1,), -1.0)], [[0.3], [1.0]], (4,))
        np.testing.assert_allclose(spin_waves(ring, [[0.3], [1.0]])[0], chain, atol=1.0e-9)
        nearest = SpinModelSpec("custom_spin_lattice", n_sites=9, custom_bonds=graph.to_spec().custom_bonds, site_positions=graph.site_positions.tolist(), metadata={"periodic_vectors": (3.0 * cell).tolist()})
        self.assertGreater(np.max(np.abs(spin_waves(nearest, waves)[0] - right)), 0.02 * np.max(right))

    def test_pairs_that_a_list_names_twice(self):
        """A graph gives back every bond of a list, with its own numbers of the sites. A coupling of zero is no bond."""
        j = np.array([[1.0, 0.3, 0.0], [-0.3, 1.0, 0.1], [0.2, -0.1, 0.5]])
        order, count = [5, 0, 3, 6, 1, 4, 7, 2], 8  # the sites of a ring, listed in no order
        ring = [(order[k], order[(k + 1) % count], factor * j) for k in range(count) for factor in (1.0, 0.5)] + [(5, 3, np.zeros((3, 3)))]
        graph = CrystalSpinGraph(count, [b if k % 3 else (b[1], b[0], b[2].T) for k, b in enumerate(ring)], optimize_1d_ordering=True)
        own = [(*(int(graph.orig_to_mps[site]) for site in b[:2]), b[2]) for b in ring[:-1]]
        self.assertTrue(any(u > v for u, v, _ in own) and any(u < v for u, v, _ in own))

        def written(bonds):
            return np.array(sorted([u, v, *np.ravel(x)] if u < v else [v, u, *np.ravel(np.transpose(x))] for u, v, x in bonds))

        for lattice in (graph, graph.to_spec().to_spin_graph(), SpinModelSpec.from_dict(json.loads(json.dumps(graph.to_spec().to_dict()))).to_spin_graph()):
            np.testing.assert_allclose(written([b[:3] for b in lattice.listed_bonds]), written(own), atol=1.0e-12)
            self.assertEqual(len(lattice.bonds), count)
        graph.bonds = graph.bonds[1:]  # a list that is changed afterwards counts
        self.assertEqual(len(graph.listed_bonds), count - 1)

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
        bonds = with_coupling(NEXT, -1.0) + with_coupling(SECOND, -0.3)
        graph, waves = unit_cells(TRIANGULAR, [[0.0, 0.0]], bonds, (3, 2)), TestSpinWaves.WAVES
        for source in (graph.to_frustrated_2d_model(), graph.to_frustrated_2d_model().to_spec(), graph.to_classical_spin_lattice()):  # the steps as well
            source = eq.LinearSpinWaveModel.from_classical_lattice(source) if isinstance(source, eq.ClassicalSpinLattice) else source
            found, told = spin_waves(source, waves)
            np.testing.assert_allclose(found, magnons(TRIANGULAR, [[0.0, 0.0]], bonds, waves, (3, 2)), atol=1.0e-9)
            self.assertEqual(told, [])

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

    def test_names_of_the_boundary_of_a_specification(self):
        """
        Every name for a periodic boundary says that a list of bonds is periodic ("pbc" did not): without periods this is told. Names for free ends say
        nothing, and a name that is not known is refused.
        """
        def told(**given):
            pair = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, -1.0)], site_positions=[[0.0], [1.0]], **given)
            return any("Periodic supercell vectors are unknown" in text for text in spin_waves(pair, [[0.3]])[1])

        for name, periodic in (
            ("periodic", True), ("torus", True), ("ring", True), ("pbc", True), ("PBC", True), ("cylinder", True), ("open", False), ("obc", False), (None, False),
        ):
            with self.subTest(name):
                self.assertEqual(told(boundary=name), periodic)
        with self.assertRaises(ValueError):
            told(boundary="rign")
        square = [(3 * x + y, 3 * ((x + 1) % 3) + y, -1.0) for x in range(3) for y in range(3)] + [(3 * x + y, 3 * x + (y + 1) % 3, -1.0) for x in range(3) for y in range(3)]
        given = dict(n_sites=9, custom_bonds=square, site_positions=[[float(x), float(y)] for x in range(3) for y in range(3)])
        closed = unit_cells(np.eye(2), [[0.0, 0.0]], with_coupling([(0, 0, (1, 0)), (0, 0, (0, 1))], -1.0), (3, 3))
        for name, note, free in ((None, None, False), ("pbc", "adds no bonds to a list", False), ("cylinder", "adds no bonds to a list", False), ("open", None, True)):
            with self.subTest("square", name=name), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                spec = SpinModelSpec("custom_spin_lattice", **given, boundary=name)
                self.assertEqual([note in str(w.message) for w in seen], [True] * (note is not None))
                self.assertEqual([note in text for text in spec._unused_input_notes], [True] * (note is not None))
                for source in (spec, spec.to_spin_graph().to_spec(), spec.to_spin_graph().to_frustrated_2d_model().to_spec()):  # the word of the user stays
                    self.assertEqual(source.boundary, name)
                    self.assertNotIn("boundary", source.metadata)
                    stiffness = monte_carlo(source, 20.0, 200)[0].spin_stiffness_2d_meV[0]
                    self.assertEqual(stiffness == 0.0, free)
                    self.assertEqual(math.isnan(stiffness), not free)
                    self.assertEqual(any("Periodic supercell vectors are unknown" in text for text in spin_waves(source, [[0.3, 0.1]])[1]), not free)
        right = magnons([[1.0]], [[0.0]], [(0, 0, (1,), -1.0)], [[0.3]], (6,))
        for name, joined in ((None, True), ("ring", True), ("open", False)):  # a row whose ends are joined is a ring, unless they are said to be free
            found = spin_waves(dataclasses.replace(TestSpinWaves.ring(None), boundary=name), [[0.3]])[0]
            self.assertEqual(float(np.max(np.abs(found - right))) < 1.0e-9, joined, name)
        periodic = {"periodic_vectors": [[3.0, 0.0], [0.0, 3.0]]}
        for key in ("boundary", "bc_x", "bc_y"):
            for make in (lambda: SpinModelSpec("custom_spin_lattice", **given, **{key: "open"}, metadata=periodic), lambda: closed.to_spec(**{key: "open"})):
                with self.subTest(key), self.assertWarnsRegex(UserWarning, f"{key}='open' are not used"):
                    spec = make()
                self.assertGreater(monte_carlo(spec, 5.0, 200)[0].spin_stiffness_2d_meV[0], 0.1)

    def test_notes_of_the_user_join_those_of_the_lattice(self):
        """`to_spec(metadata=...)` keeps the fields, g tensors and periods of the lattice object: a note of the user removed them without a word."""
        n, field, g, staggered = 4, 0.5, np.diag([1.0, 1.0, 2.0]), [0.3, -0.3, 0.3, -0.3]
        own = ref.SpinCluster(n, [(i, (i + 1) % n, np.eye(3)) for i in range(n)], [[0.0, 0.0, -(g[2, 2] * field + h)] for h in staggered])
        right = float(own.eigh()[0][0])
        graph = CrystalSpinGraph.from_unit_cell([[1.0]], [[0.0]], [(0, 0, (1,), 1.0)], shape=(n,), bc="periodic", B_field=(0.0, 0.0, field), g_tensor=g)
        graph.local_fields = np.array([[0.0, 0.0, staggered[int(round(x))]] for x, *_ in graph.site_positions])  # the graph has its own order of sites
        for notes in (None, {}, {"sample": "A"}):
            spec = graph.to_spec() if notes is None else graph.to_spec(metadata=notes)
            found = eq.run_experiment(spec, solver="ed")["observables"]["energy"]
            self.assertAlmostEqual(found, right, delta=1.0e-9, msg=str(notes))
            self.assertEqual(spec.metadata.get("sample"), "A" if notes else None)
            self.assertIn("unit_cell_info", spec.metadata)
        electrons = FermionGraphModel.from_wannier_cluster(
            eq.WannierTightBinding(1, [[1, 0, 0], [-1, 0, 0]], [1, 1], -np.ones((2, 1, 1)), [0], ["s"]), shape=(4,), bc="periodic", n_up=2, n_down=2
        )
        plain, noted = electrons.to_spec(), electrons.to_spec(metadata={"sample": "A"})
        self.assertEqual({**plain.metadata, "sample": "A"}.keys(), noted.metadata.keys())

    def test_distances_of_the_copies(self):
        """
        The smallest distance between two sites of a cluster and its copies, as a sum over many copies: for sites written in any copy, several spins at one
        place, and periods written as long sums. Large lists do not take long (they took minutes).
        """
        rng = np.random.default_rng(5)
        for case in range(200):
            columns = int(rng.integers(1, 4))
            count, sites = int(rng.integers(1, columns + 1)), int(rng.integers(1, 9))
            while True:  # periods that are neither short nor nearly parallel: then the copies within six periods are enough for the own sum
                periods = rng.uniform(-4.0, 4.0, (count, columns))
                lengths = np.linalg.norm(periods, axis=1)
                if np.min(lengths) > 2.5 and np.sqrt(np.linalg.det(periods @ periods.T)) > 0.6 * np.prod(lengths):
                    break
            places = rng.uniform(-2.0, 2.0, (sites, columns))
            if sites > 2:
                places[1] = places[0]  # two spins at one place
            moves = (np.array(list(np.ndindex(*(13,) * count))) - 6) @ periods
            apart = np.linalg.norm(places[:, None] - places[None], axis=2)
            away = np.linalg.norm(places[:, None, None] - places[None, :, None] - moves[None, None], axis=3)
            inside = float(np.min(apart[apart > 1.0e-9], initial=np.inf))
            own = float(np.min(away[(apart[:, :, None] > 1.0e-9) | (np.eye(sites, dtype=bool)[:, :, None] & np.any(moves != 0.0, axis=1)[None, None])], initial=np.inf))
            turned = np.eye(count) + np.triu(rng.integers(-4, 5, (count, count)), 1)
            written = places + rng.integers(-3, 4, (sites, count)) @ periods if case % 2 and sites < 3 else places
            nearest, shortest = thermo_dynamics._distances_of_copies(written, turned @ periods)
            self.assertAlmostEqual(nearest, own, delta=1.0e-9, msg=str(case))
            if written is places:
                self.assertTrue(shortest == inside or abs(shortest - inside) < 1.0e-9, (case, shortest, inside))
        large = np.array(list(np.ndindex(70, 70)), dtype=float)
        start = time.process_time()
        nearest, shortest = thermo_dynamics._distances_of_copies(large, np.array([[70.0, 0.0], [0.0, 70.0]]))
        self.assertLess(time.process_time() - start, 20.0)  # takes about 0.1 s
        self.assertEqual([round(nearest, 9), round(shortest, 9)], [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
