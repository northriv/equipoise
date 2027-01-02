"""Regression tests for the WP64 findings on the field of the moments of a layer at a defect sensor, and at nuclei that feel several sites.

* `evaluate_defect_relaxometry_and_nmr_bridge` took the spins of Kitaev layers on the axes of the layer (they are on the cubic axes), S(q + G) of
  honeycomb and kagome layers as S(q), and free ends as if wave vectors between those of the cluster belonged to a longer lattice. The rate of the
  sensor was wrong by factors of 0.6 to 1.7, and far above open clusters by up to 250 (also in main).
* 1 / T1 of a nucleus that feels several sites of a honeycomb cluster with one open direction took the other lattice vector as its period, and
  that of a nucleus between ions was a mean over wave vectors that do not fit the ring of ions (also in main).
* `compute_ins_unpolarized_cross_section` and `evaluate_lswt_stray_field_t1_rate` took the spins of Kitaev models on the axes of the layer.
* `evaluate_lswt_stray_field_t1_rate` took the first two periods of a crystal for those of its layer, and only the spin waves with q_z = 0: the rate
  was up to 30 times too large, and another one for other basis vectors of the same lattice (also in main).

Independent references: the levels of `exact_reference.SpinCluster`, and sums over the dipole fields of its moments in real space.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import os
import sys
import unittest
import warnings
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise import SpinModelSpec, downfolding, resonance, thermo_dynamics  # noqa: E402
from equipoise.lab import HAS_CPP, KitaevHyperhoneycomb3D  # noqa: E402
from equipoise.symmetry import SymmetryReducedSolver, compute_ins_unpolarized_cross_section  # noqa: E402
from test_wp64_dynamics_times import GAMMA_CU63, HBAR, KB  # noqa: E402

MUB = 9.2740100783e-24  # J / T  # ref: CODATA 2018
GAMMA_SENSOR = 2.0028 * MUB / 1.054571817e-34  # rad / (s T)  # ref: CODATA 2018, g of the NV center: Doherty et al., Phys. Rep. 528, 1 (2013)
SENSOR_MEV = 2.87 / 241.7989242  # analytic: h times 2.87 GHz
S3 = math.sqrt(3.0)
# The honeycomb layer of the Kitaev models: lattice vectors, and the three neighbours of a site of the first kind (bonds x, y, z)
HONEYCOMB = np.array([[-0.5 * S3, -1.5], [0.5 * S3, -1.5]])
NEIGHBOURS = np.array([[-0.5 * S3, -0.5], [0.5 * S3, -0.5], [0.0, 1.0]])


def cubic_axes_of_the_layer():
    """The axes a, b, c* of the layer as columns, in cubic components: c* is (1, 1, 1), and every bond is perpendicular to its own cubic axis."""
    along_z = np.array([-1.0, 1.0, 0.0]) / math.sqrt(2.0)  # b: the direction of the z bond
    normal = np.ones(3) / S3
    return np.column_stack([np.cross(along_z, normal), along_z, normal])


def field_noise(sites, distance, axis, periods=()):
    """
    Products of the fields [T^2] that unit moments [mu_B] of two sites make across the axis of a sensor, integrated over its position in the plane
    at `distance` [angstrom] above the topmost site: `(3 n, 3 n)` for the moment components (site, axis), times angstrom^2. Along `periods` the
    cluster repeats itself, and the integral is over one period.
    """
    n, periods = len(sites), [np.asarray(v, dtype=float) for v in periods]
    height = distance + np.max(sites[:, 2]) - sites[:, 2]
    ends = []  # the positions along each of two directions, and the length for which each of them counts
    directions = list(periods)
    while len(directions) < 2:  # across the periods, or along x and y
        directions.append(np.array([-periods[0][1], periods[0][0]]) / np.linalg.norm(periods[0]) if periods else np.eye(2)[len(directions)])
    for k, v in enumerate(directions):
        if k < len(periods):
            count = int(math.ceil(1.6 * np.linalg.norm(v) / distance)) + 4
            ends.append((v[None] * (np.arange(count) / count)[:, None], np.full(count, np.linalg.norm(v) / count)))
        else:  # steps of a quarter of the distance above the cluster, and wider ones far away from it
            along, u = sites[:, :2] @ v, 0.25 * np.arange(-20, 21)
            middle = 0.5 * (np.min(along) + np.max(along))
            ends.append((v[None] * (middle + distance * np.sinh(u))[:, None], 0.25 * distance * np.cosh(u)))
    places = (ends[0][0][:, None] + ends[1][0][None]).reshape(-1, 2)
    turned = abs(np.linalg.det(np.array([v / np.linalg.norm(v) for v in directions])))
    area = np.ravel(ends[0][1][:, None] * ends[1][1][None]) * turned
    images = np.zeros((1, 2))
    for v in periods:
        far = int(math.ceil((12.0 if len(periods) == 2 else 40.0) * distance / np.linalg.norm(v)))
        images = (images[:, None] + np.arange(-far, far + 1)[None, :, None] * v).reshape(-1, 2)
    field = np.zeros((len(places), 3, n, 3))  # T, for (position, component of the field, site, component of the moment)
    for j in range(n):
        for image in images:
            r = np.column_stack([places - sites[j, :2] - image, np.full(len(places), height[j])])
            length = np.linalg.norm(r, axis=1)[:, None, None]
            field[:, :, j] += 1.0e-7 * MUB * 1.0e30 * (3.0 * r[:, :, None] * r[:, None, :] / length**5 - np.eye(3) / length**3)
    if len(periods) == 2:
        field -= np.mean(field, axis=0)  # a uniform layer has no field: what is left of it is the end of the sum over the images
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    field = field.reshape(len(places), 3, 3 * n)
    return np.einsum("k,kax,ab,kby->xy", area, field, np.eye(3) - np.outer(axis, axis), field, optimize=True)


def correlations(levels, moments, temperature, window, eta, frequency):
    """
    S_xy(w) [1 / meV] of the operators x and y as a sum over the levels, for a window of times and a broadening: the integral of
    exp(i w t - (eta t)^2 / 2) (<x(t) y(0)> - <x><y>) from -window to window.
    """
    energies, vectors = levels
    p = np.exp(-(energies - energies[0]) / (KB * temperature))
    p /= p.sum()
    t = np.linspace(0.0, window, 2001)
    weights = np.full(t.size, t[1]) * np.exp(-0.5 * (eta * t) ** 2)
    weights[[0, -1]] *= 0.5
    waves = np.exp(1j * np.outer(energies - energies[0], t))
    lines = 2.0 * np.real((waves * weights * np.exp(1j * frequency * t)) @ waves.conj().T)  # (initial level, final level)
    inside = np.array([vectors.conj().T @ m @ vectors for m in moments])
    inside -= np.einsum("n,xnn->x", p, inside)[:, None, None] * np.eye(p.size)
    inside = inside.reshape(len(moments), -1)
    return (inside * np.ravel(p[:, None] * lines)) @ inside.conj().T


def rate_of_a_sensor(noise, area, moments_in_time):
    """Rate [1/s] for the noise of `field_noise`, the area of the cluster [angstrom^2], and `correlations` of its moments [mu_B] (site, axis)."""
    return 0.5 * GAMMA_SENSOR**2 * HBAR * float(np.real(np.sum(noise * moments_in_time))) / area


def rate_of_a_nucleus(places, moments_in_time, strength=1.0):
    """
    1 / T1 [1/s] for a field along z: the mean over the `places` of a nucleus, each a list of `(site, A)` with the coupling [T / mu_B] to the
    moment of a site, a number or a tensor (field, moment). `moments_in_time` is that of `rate_of_a_sensor`, in the axes of the field.
    """
    rate = 0.0
    for place in places:
        across = [(i, (a * np.eye(3))[:2] if np.ndim(a) == 0 else np.asarray(a)[:2]) for i, a in place]
        for i, a_i in across:
            for j, a_j in across:
                rate += float(np.sum((a_i.T @ a_j) * np.real(moments_in_time[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]))) / len(places)
    return 0.5 * (GAMMA_CU63 * strength) ** 2 * HBAR * rate


def honeycomb(l1, l2, tensors, periodic=(True, True)):
    """Positions (in units of the distance of neighbours), bonds `(i, j, tensor)`, periods, and the site at a point of the lattice (or None)."""
    sites = np.array([i * HONEYCOMB[0] + j * HONEYCOMB[1] + s * NEIGHBOURS[2] for i in range(l1) for j in range(l2) for s in range(2)])
    periods = [n * v for n, v, wraps in zip((l1, l2), HONEYCOMB, periodic) if wraps]
    images = np.array([sum(((c - 1) * v for c, v in zip(n, periods)), np.zeros(2)) for n in np.ndindex(*(3,) * len(periods))])

    def at(point):
        found = np.argwhere(np.linalg.norm(sites[:, None] + images[None] - point, axis=2) < 1.0e-6)
        return int(found[0, 0]) if len(found) else None

    bonds = [(i, at(sites[i] + step), tensor) for i in range(0, len(sites), 2) for step, tensor in zip(NEIGHBOURS, tensors)]
    return sites, [b for b in bonds if b[1] is not None], periods, at


def triangular_strip(periodic):
    """Positions of two rows of three sites (the site i * 3 + j at i a + j b), the pairs of neighbours, and the lattice vectors a and b."""
    cells = np.array([[1.0, 0.0], [0.5, 0.5 * S3]])
    sites = [i * cells[0] + j * cells[1] for i, j in np.ndindex(2, 3)]
    ends = [(i, j, i + di, j + dj) for i, j in np.ndindex(2, 3) for di, dj in ((0, 1), (1, 0), (1, -1))]
    return sites, [(3 * i + j, 3 * k + m % 3) for i, j, k, m in ends if k < 2 and (periodic or 0 <= m < 3)], cells


def jkgamma_tensors(j, k, gamma):
    """Exchange tensors of the x, y and z bonds in cubic components."""
    out = []
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        tensor = j * np.eye(3)
        tensor[c, c] += k
        tensor[a, b] = tensor[b, a] = gamma
        out.append(tensor)
    return out


def turned(moments, rotation):
    """Moments (site, axis) on the axes that are the columns of `rotation`."""
    return [sum(rotation[c, a] * moments[3 * j + c] for c in range(3)) for j in range(len(moments) // 3) for a in range(3)]


def solve(spec, temperature, method="exact_lehmann", **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return eq.run_finite_t_spin_dynamics(spec, [temperature], method=method, **{"nmr_isotope": "63Cu", **options})


def bridge(source, distance, axis, side, **options):
    """The rate of the sensor [1/s], that of the nucleus, and the warnings of the result."""
    quick = dict(wait_times_us=[0.0, 1.0], cw_freqs_MHz=[2870.0], sensor_freq_GHz=2.87)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = eq.evaluate_defect_relaxometry_and_nmr_bridge(
            source, standoff_distance_angstrom=distance, nv_axis=tuple(axis), lattice_constant_angstrom=side, **{**quick, **options}
        )
    return out["sensor_stray_field_t1_rate_per_s"][0], out["nmr_inv_t1_per_s"][0], out["warnings"]


class TestFieldAtTheSensor(unittest.TestCase):
    """The rate of the sensor of `evaluate_defect_relaxometry_and_nmr_bridge` against the dipole fields of the moments."""

    SIDE = 3.4  # angstrom for a distance of 1 between the sites

    def own(self, run, cluster, sites, area, distance, axis, temperature, *shapes, rotation=np.eye(3)):
        """The rate for every set of periods in `shapes`, from the levels and the dipole fields. Lengths in units of SIDE, `area` of the cluster."""
        sites = self.SIDE * np.pad(np.asarray(sites, dtype=float), ((0, 0), (0, 3 - len(sites[0]))))
        moments = turned([2.0 * cluster.spin(j, a) for j in range(len(sites)) for a in range(3)], rotation)  # g = 2
        found = correlations(cluster.eigh(), moments, temperature, run.times_meV_inv[-1], run._eta_of_the_rates, SENSOR_MEV)
        across = [field_noise(sites, distance, axis, [self.SIDE * np.asarray(v) for v in periods]) for periods in shapes]
        return [rate_of_a_sensor(noise, area * self.SIDE**2, found) for noise in across]

    def test_axes_of_a_kitaev_layer(self):
        """A J-K-Gamma layer with and without free ends. Negative control: with the spins on the axes of the layer the rate is another one."""
        temperature, axes = 4.0, cubic_axes_of_the_layer()
        tensors = jkgamma_tensors(-0.5, -1.0, 0.6)
        for boundary, distance, axis in (((True, True), 6.0, (0.3, -0.5, 1.0)), ((False, True), 7.0, (0.0, 0.0, 1.0)), ((True, False), 7.0, (1, 1, 1))):
            with self.subTest(periodic=boundary):
                sites, bonds, periods, _ = honeycomb(2, 2, tensors, boundary)
                names = dict(zip(("bc_x", "bc_y"), ("periodic" if x else "open" for x in boundary)))
                run = solve(SpinModelSpec("jkgamma_j3", l1=2, l2=2, J=-0.5, K=-1.0, Gamma=0.6, **names), temperature)
                given = (run, ref.SpinCluster(8, bonds), sites, 8 * 0.75 * S3, distance, axis, temperature, periods)
                found = bridge(run, distance, axis, self.SIDE)[0]  # the area of a honeycomb layer is known
                self.assertAlmostEqual(found / self.own(*given, rotation=axes)[0], 1.0, delta=2.0e-3)
                self.assertGreater(abs(found / self.own(*given)[0] - 1.0), 0.05)

    def test_free_ends(self):
        """
        Across open boundaries the layer consists of separate clusters. Negative control: for a cluster that repeats itself in both directions the
        field is another one, far smaller at a larger distance.
        """
        temperature = 6.0
        for boundary in (("open", "periodic"), ("open", "open")):
            sites, pairs, cells = triangular_strip(boundary[1] == "periodic")
            cluster = ref.SpinCluster(6, [(*b, np.eye(3)) for b in pairs])
            run = solve(SpinModelSpec("triangular_2d", l1=2, l2=3, J=1.0, bc_x="open", bc_y=boundary[1]), temperature)
            whole = [2 * cells[0], 3 * cells[1]]
            for distance in (5.0, 9.0):
                with self.subTest(boundary=boundary, distance=distance):
                    given = (run, cluster, sites, 6 * 0.5 * S3, distance, (1.0, 0.0, 0.5), temperature, whole[1:] if boundary[1] == "periodic" else [], whole)
                    own, torus = self.own(*given)
                    self.assertAlmostEqual(bridge(run, distance, (1.0, 0.0, 0.5), self.SIDE)[0] / own, 1.0, delta=2.0e-3)
                    self.assertGreater(own / torus, 1.5 if distance < 6.0 else 5.0)

    def test_lattices_with_own_positions(self):
        """Rings and chains with other distances than 1, with the wave vectors that the run takes by default, which are not theirs."""
        temperature, axis, distance = 8.0, (0.0, 0.3, 1.0), 6.0
        pair = lambda i, j, x: (i, j, x * np.eye(3))  # noqa: E731
        ring = [(i, (i + 1) % 6, 1.0) for i in range(6)]
        dimers = [(i, i + 1, 1.0 if i % 2 == 0 else 0.4) for i in range(5)]
        wide, uneven = [[1.3 * i] for i in range(6)], [[2.0 * (i // 2) + 0.8 * (i % 2)] for i in range(6)]
        around, far = dimers + [(5, 0, 0.4)], [(i, j, -1.0 / (j - i) ** 3) for j in range(6) for i in range(j)]
        rows = (  # positions, bonds, what the specification says of the periods, the periods, and the mean distance of the sites and of the chains
            ("ring of equal distances", wide, ring, {}, [[7.8, 0.0]], 1.3),
            ("open chain of pairs", uneven, dimers, {}, [], 1.0),
            ("open chain with a coupling of all pairs", [[float(i)] for i in range(6)], far, {}, [], 1.0),
            ("ring of pairs", uneven, around, {"metadata": {"periodic_vectors": [[6.0]]}}, [[6.0, 0.0]], 1.0),
        )
        for name, sites, bonds, more, periods, apart in rows:
            with self.subTest(name):
                run = solve(SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=bonds, site_positions=sites, **more), temperature)
                cluster = ref.SpinCluster(6, [pair(*b) for b in bonds])
                own, other = self.own(run, cluster, sites, 6.0 * apart**2, distance, axis, temperature, periods, [] if periods else [[6.0, 0.0]])
                found, _, told = bridge(run, distance, axis, self.SIDE)
                self.assertAlmostEqual(found / own, 1.0, delta=2.0e-3)
                self.assertGreater(abs(other / own - 1.0), 0.05)  # negative control
                self.assertFalse(any("periods are not known" in text for text in told), told)
        # The ends of the last one are free if its periods are not given (this is told). A complete mesh of wave vectors also gives the period, if it
        # makes the bond between the ends one like the others.
        free = self.own(run, cluster, sites, 6.0, distance, axis, temperature, [])[0]
        given = dict(n_sites=6, custom_bonds=bonds, site_positions=sites)
        unknown = solve(SpinModelSpec("custom_spin_lattice", **given), temperature)
        meshes = ([[2.0 * math.pi * k / n] for k in range(n)] for n in (6, 7))
        right, wrong = (solve(SpinModelSpec("custom_spin_lattice", **given), temperature, q_vectors=mesh) for mesh in meshes)
        for source, expected, count in ((unknown, free, 1), (right, own, 0), (wrong, free, 1)):
            found, _, told = bridge(source, distance, axis, self.SIDE)
            self.assertAlmostEqual(found / expected, 1.0, delta=2.0e-3)
            self.assertEqual(sum("periods are not known" in text for text in told), count, told)
        # Ions of two spins that only join each other: no bond has a length, and the area of a place belongs to both of its spins.
        places, inside = [[float(i // 2)] for i in range(6)], [(i, i + 1, -2.0) for i in (0, 2, 4)]
        run = solve(SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=inside, site_positions=places), temperature)
        own = self.own(run, ref.SpinCluster(6, [pair(*b) for b in inside]), places, 3.0, distance, axis, temperature, [])[0]
        self.assertAlmostEqual(bridge(run, distance, axis, self.SIDE)[0] / own, 1.0, delta=2.0e-3)

    def test_wave_vectors_of_a_plot(self):
        """
        The wave vectors that a run is asked for do not change the field of its moments: those of a path between the corners of the zone do not fit
        the periods of the cluster. Negative control: with free ends the rate is another one.
        """
        corners = np.array([[0.0, 0.0], [2.0 * math.pi, 2.0 * math.pi / S3], [8.0 * math.pi / 3.0, 0.0], [0.0, 0.0]]) / 2.0
        path = np.concatenate([a + (b - a) * np.arange(5)[:, None] / 5.0 for a, b in zip(corners, corners[1:])])
        ring = {"n_sites": 6, "J": 1.0, "metadata": {"periodic_vectors": [[6.0]]}}
        ring |= {"custom_bonds": [(i, (i + 1) % 6, 1.0) for i in range(6)], "site_positions": [[2.0 * (i // 2) + 0.8 * (i % 2)] for i in range(6)]}
        for spec, lists, distance in (
            (SpinModelSpec("triangular_2d", l1=3, l2=2, J=1.0, bc_x="periodic", bc_y="periodic"), (path, path[:1], path[3:4]), 8.0),
            (SpinModelSpec("custom_spin_lattice", **ring), (np.linspace(0.0, math.pi, 9)[:, None], [[0.3]], [[1.047]]), 20.0),
        ):
            run = solve(spec, 8.0)
            expected = bridge(run, distance, (0.0, 0.3, 1.0), self.SIDE)
            for chosen in lists:
                with self.subTest(family=spec.family, wave_vectors=len(chosen)):
                    found = bridge(solve(spec, 8.0, q_vectors=chosen), distance, (0.0, 0.3, 1.0), self.SIDE)
                    self.assertAlmostEqual(found[0] / expected[0], 1.0, delta=1.0e-9)
                    self.assertEqual(sum("too coarse" in text for text in found[2]), 1)  # the periods of the cluster are short, whatever the list
            free = dataclasses.replace(run, _lattice=run._lattice._replace(periodic=(False, False)))
            self.assertGreater(abs(bridge(free, distance, (0.0, 0.3, 1.0), self.SIDE)[0] / expected[0] - 1.0), 0.2)

    def test_units_of_the_positions(self):
        """
        Site positions in angstrom with the lattice constant 1, and the same ones in units of their distance: one layer, one rate. Its area comes
        from the positions, not from the default wave vectors, which know nothing about their unit.
        """
        pairs = [(i, j) for i in range(6) for j in range(i) if abs(i // 2 - j // 2) + abs(i % 2 - j % 2) == 1]
        square, chain = [[float(i // 2), float(i % 2)] for i in range(6)], [[float(i)] for i in range(6)]
        for name, sites, bonds in (("square", square, pairs), ("chain", chain, [(i, i + 1) for i in range(5)])):
            rates = []
            for unit in (1.0, 3.0, 3.8):
                shown = (np.array(sites) * unit).tolist()
                spec = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=[(*b, 1.0) for b in bonds], site_positions=shown)
                rates.append(bridge(solve(spec, 8.0), 5.0, (0.2, -0.5, 0.7), 3.8 / unit)[0])
            with self.subTest(name):
                np.testing.assert_allclose(rates, rates[0], rtol=1.0e-9)
                cluster = ref.SpinCluster(6, [(*b, np.eye(3)) for b in bonds])
                sites = np.array(sites) * 3.8 / self.SIDE
                given = (6.0 * (3.8 / self.SIDE) ** 2, 5.0, (0.2, -0.5, 0.7), 8.0, [])
                self.assertAlmostEqual(rates[0] / self.own(solve(spec, 8.0), cluster, sites, *given)[0], 1.0, delta=2.0e-3)

    def test_removed_sites(self):
        """A removed site takes its moment away, not its area. Negative control: the rate for the area of the other sites."""
        temperature, axis, distance = 8.0, (0.0, 0.0, 1.0), 5.0
        ring = [[float(i)] for i in range(6)], [(i, (i + 1) % 6) for i in range(6)], 1.0, [[6.0, 0.0]]
        sites, pairs, cells = triangular_strip(True)
        for family, gone, options, (sites, pairs, area, periods) in (
            ("heisenberg_xyz_chain", 2, {"n_sites": 6, "boundary": "periodic"}, ring),
            ("triangular_2d", 4, {"l1": 2, "l2": 3, "bc_x": "open", "bc_y": "periodic"}, (sites, pairs, 0.5 * S3, [3 * cells[1]])),
        ):
            with self.subTest(family):
                run = solve(SpinModelSpec(family, J=1.0, vacancy_sites=[gone], **options), temperature)
                left = [i for i in range(6) if i != gone]
                cluster = ref.SpinCluster(5, [(left.index(i), left.index(j), np.eye(3)) for i, j in pairs if gone not in (i, j)])
                own = self.own(run, cluster, [sites[i] for i in left], 6.0 * area, distance, axis, temperature, periods)[0]
                found = bridge(run, distance, axis, self.SIDE)[0]
                self.assertAlmostEqual(found / own, 1.0, delta=2.0e-3)
                self.assertGreater(abs(found / (own * 6.0 / 5.0) - 1.0), 0.1)

    def test_hoppings_from_a_list(self):
        """
        A ring of t-J sites that is given as a list of bonds, whole and with a removed site: its ends are joined, and the removed site keeps its area.
        Negative controls: free ends, and the area of the sites that are left.
        """
        ring, distance, axis, temperature = [(i, (i + 1) % 3) for i in range(3)], 10.0, (0.3, 0.0, 1.0), 12.0
        given = {"n_sites": 3, "custom_hoppings": [(*b, 0.8) for b in ring], "custom_bonds": [(*b, 0.5) for b in ring], "mu": 0.3}
        places = 1.5 * np.arange(3.0)[:, None]
        for gone in ((), (1,)):
            left = [i for i in range(3) if i not in gone]
            modes, terms = {i: (2 * k, 2 * k + 1) for k, i in enumerate(left)}, []
            for i, j in (b for b in ring if not set(b) & set(gone)):
                terms += [term for s in (0, 1) for term in ref.hop(modes[i][s], modes[j][s], -0.8)]
                terms += ref.exchange(modes[i], modes[j], 0.5) + ref.density_density(modes[i], modes[j], -0.125)
            terms += [(-0.3, ref.number(m)) for i in left for m in modes[i]]
            fock = ref.FockModel(2 * len(left), terms, lambda n: all(n[2 * k] + n[2 * k + 1] < 2 for k in range(len(n) // 2)))
            cluster = SimpleNamespace(eigh=fock.eigh, spin=lambda k, a: fock.operator(ref.fermion_spin(*modes[left[k]], a)))
            spec = SpinModelSpec("tj_lattice", site_positions=places.tolist(), vacancy_sites=gone, **given)
            options = {"chi_cool": 9, "chi_dyn": 9, "eta_broadening_meV": 0.6, "t_max_meV_inv": 5.0, "dt_meV_inv": 0.25}
            run = solve(spec, temperature, method="barthel_tfd", **options)
            shapes = (3 * 1.5**2, distance, axis, temperature, [[4.5, 0.0]], [])
            own, free = self.own(run, cluster, places[left], *shapes)
            found = bridge(run, distance, axis, self.SIDE)[0]
            with self.subTest(removed=gone):
                self.assertAlmostEqual(found / own, 1.0, delta=2.0e-3)
                self.assertGreater(abs(free / own - 1.0), 0.05)
        given["custom_bonds"] = given["custom_bonds"][:1]  # a bond that has only a hopping joins the ends as well
        lattice = thermo_dynamics._lattice_of(SpinModelSpec("tj_lattice", site_positions=places.tolist(), **given), 3, 1)
        np.testing.assert_allclose(lattice.periods, [[4.5]], atol=1.0e-12)

    def test_layers(self):
        """
        Two coupled layers, the upper one at the standoff distance: the field of the lower one is that at its own distance, and the correlations
        between the layers count. Negative controls: both layers at the standoff distance; the area of a layer for each of its own sites.
        """
        sites = np.array([[x, y, 0.6 * z] for z in range(2) for x in range(2) for y in range(2)], dtype=float)
        pairs = [(a, b) for a in range(8) for b in range(a) if abs(np.linalg.norm(sites[a, :2] - sites[b, :2]) + abs(sites[a, 2] - sites[b, 2]) - 0.8) < 0.21]
        self.assertEqual(len(pairs), 12)  # 4 bonds in each layer, 4 between them
        temperature, axis, distance = 6.0, (0.4, 0.1, 1.0), 4.0
        spec = SpinModelSpec("custom_spin_lattice", n_sites=8, custom_bonds=[(*b, 1.0) for b in pairs], site_positions=sites.tolist())
        run, cluster = solve(spec, temperature), ref.SpinCluster(8, [(*b, np.eye(3)) for b in pairs])
        found = bridge(run, distance, axis, self.SIDE, site_area_angstrom2=0.5 * self.SIDE**2)[0]  # a plane of 4 a^2 for 8 sites
        self.assertAlmostEqual(bridge(run, distance, axis, self.SIDE)[0] / found, 1.0, delta=1.0e-9)
        given = (4.0, distance, axis, temperature, [])
        self.assertAlmostEqual(found / self.own(run, cluster, sites, *given)[0], 1.0, delta=2.0e-3)
        self.assertGreater(abs(found / self.own(run, cluster, sites * [1.0, 1.0, 0.0], *given)[0] - 1.0), 0.1)
        # Sources in one of the layers alone do not stand for the other one. Two neighbours in each layer stand for all sites.
        for sources in ([0], [4, 5, 6, 7], [0, 4, 5]):
            with self.subTest(sources=sources), self.assertRaisesRegex(ValueError, "not at the same distances .* Repeat the run with source_sites='all'"):
                bridge(solve(spec, temperature, source_sites=sources), distance, axis, self.SIDE)
        half = bridge(solve(spec, temperature, source_sites=[0, 1, 4, 5]), distance, axis, self.SIDE)[0]
        self.assertAlmostEqual(half / found, 1.0, delta=1.0e-6)
        upright = {"custom_bonds": [(0, 1, 1.0), (2, 3, 1.0), (0, 2, 1.0), (1, 3, 1.0)], "site_positions": sites[[0, 1, 4, 5]].tolist()}
        with self.assertRaisesRegex(ValueError, "several layers, and its area is not known. Pass explicit site_area_angstrom2"):
            bridge(solve(SpinModelSpec("custom_spin_lattice", n_sites=4, **upright), temperature), distance, axis, self.SIDE)

    def test_a_part_of_the_sites(self):
        """A run from some of the sites gives their rate, and a message says so unless the translations of the model make the others like them."""
        kagome = {"family": "kagome_2d", "l1": 2, "l2": 1, "J": 1.0, "bc_x": "periodic", "bc_y": "periodic"}
        chain = {"family": "heisenberg_xyz_chain", "n_sites": 6, "J": 1.0}
        for name, given, sources, told in (
            ("end of a chain", chain, [0], 1),
            ("whole chain", chain, "all", 0),
            ("site of a ring", {**chain, "boundary": "periodic"}, [3], 0),
            ("one site of a cell", kagome, [1], 1),
            ("one cell", kagome, [0, 1, 2], 0),
        ):
            _, _, texts = bridge(solve(SpinModelSpec(**given), 10.0, source_sites=sources), 6.0, (0.3, 0.0, 1.0), self.SIDE)
            self.assertEqual(sum("counts all sites like the source sites" in text for text in texts), told, name)

    def test_a_crystal(self):
        """Of a cluster that repeats itself across the plane the rate counts one period, and a warning says so."""
        sites = np.array([[x, 0.0, 0.6 * z] for z in range(2) for x in range(3)], dtype=float)
        bonds = [(3 * z + x, 3 * z + (x + 1) % 3, 1.0) for z in range(2) for x in range(3)] + [(x, 3 + x, 0.7) for x in range(3)]
        periods = [[3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.2]]
        temperature, axis, distance = 6.0, (0.0, 0.0, 1.0), 5.0
        cluster = ref.SpinCluster(6, [(i, j, x * np.eye(3)) for i, j, x in bonds])
        for count in (2, 3):
            notes = {"periodic_vectors": periods[:count]}
            spec = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=bonds, site_positions=sites.tolist(), metadata=notes)
            run = solve(spec, temperature)
            found, _, told = bridge(run, distance, axis, self.SIDE)  # the periods in the plane give the area
            own = self.own(run, cluster, sites, 3.0, distance, axis, temperature, [v[:2] for v in periods[:2]])[0]
            self.assertAlmostEqual(found / own, 1.0, delta=2.0e-3)
            self.assertEqual(sum("one period of this cluster across the plane" in text for text in told), count - 2, told)
        # In a model that knows its translations one source site stands for its copies, in the upper and in the lower layer.
        for source in (0, 4):
            single = solve(spec, temperature, source_sites=[source])
            known, unknown = (dataclasses.replace(single, _is_ti_cluster=translations) for translations in (True, False))
            self.assertAlmostEqual(bridge(known, distance, axis, self.SIDE)[0] / own, 1.0, delta=2.0e-3)
            with self.assertRaisesRegex(ValueError, "not at the same distances"):
                bridge(unknown, distance, axis, self.SIDE)

    def test_a_crystal_of_primitive_cells(self):
        """
        The primitive vectors of fcc and bcc crystals all point out of the plane, and the periods in the plane are their sums. In 2 x 2 x 2 cells the
        highest and the lowest layers are incomplete, until some sites are replaced by their copies. Negative controls: the layers as they are
        listed, and a cluster with free ends.
        """
        temperature, axis, distance = 12.0, (0.2, -0.5, 0.7), 3.5
        fcc, bcc = 0.5 * (1.0 - np.eye(3)), np.eye(3) - 0.5
        for name, cell, up, in_the_plane, area in (  # also the period that brings the lower half of the sites up, and the area of the cluster
            ("fcc", fcc, [0.0, 1.0, 1.0], [[1.0, 1.0], [-1.0, 1.0]], 2.0),
            ("bcc", bcc, [-1.0, 1.0, 1.0], [[2.0, 0.0], [0.0, 2.0]], 4.0),
        ):
            cells = list(np.ndindex(2, 2, 2))
            sites = np.array(cells) @ cell
            complete = sites + np.outer(np.max(sites[:, 2]) - sites[:, 2] > 0.9, up)
            self.assertEqual(sorted(np.max(sites[:, 2]) - complete[:, 2]), [0.0] * 4 + [0.5] * 4)  # definition: two layers
            ends = [(i, cells.index(tuple((np.array(n) + step) % 2)), k) for i, n in enumerate(cells) for k, step in enumerate(np.eye(3, dtype=int))]
            bonds = [(i, j, (0.5, 0.2, 0.3)[k] * (1.0 + 0.1 * i)) for i, j, k in ends]
            given = dict(n_sites=8, custom_bonds=bonds, site_positions=sites.tolist())
            run = solve(SpinModelSpec("custom_spin_lattice", **given, metadata={"periodic_vectors": (2.0 * cell).tolist()}), temperature)
            cluster = ref.SpinCluster(8, [(i, j, x * np.eye(3)) for i, j, x in bonds])
            own, free = self.own(run, cluster, complete, area, distance, axis, temperature, in_the_plane, [])
            as_listed = self.own(run, cluster, sites, area, distance, axis, temperature, in_the_plane)[0]
            for options in ({}, {"site_area_angstrom2": area / 8.0 * self.SIDE**2}):
                found, _, told = bridge(run, distance, axis, self.SIDE, **options)
                with self.subTest(name, **options):
                    self.assertAlmostEqual(found / own, 1.0, delta=2.0e-3)
                    self.assertEqual(sum("one period of this cluster across the plane" in text for text in told), 1, told)
            self.assertGreater(min(own / as_listed, free / own), 1.15)
            graph = eq.CrystalSpinGraph.from_unit_cell(cell, [[0.0] * 3], [(0, 0, (1, 0, 0), 0.4), (0, 0, (0, 1, 1), 0.3)], shape=(2, 2, 2), bc="periodic")
            places, lattice = resonance._sorted_for_the_plane(sites, thermo_dynamics._lattice_of(graph.to_spec(), 8, 3))
            np.testing.assert_allclose(places[:, 2], complete[:, 2], atol=1.0e-12)
            plane = np.array([v[:2] for v in lattice.periods if v[2] == 0.0])
            self.assertAlmostEqual(abs(np.linalg.det(plane)), area, places=9)
            lengths = dict(lattice_constant_angstrom=1.0, standoff_distance_angstrom=1.0, area_per_moment_angstrom2=1.0)
            step = resonance._weights_of_a_sensor(places, lattice, [0], nv_axis=axis, **lengths)[1]
            self.assertAlmostEqual(step, 2.0 * math.pi / math.sqrt(area), places=9)  # analytic: the shortest periods make a square
        # The sums of these periods come close to the plane, but none lies in it.
        tilted = {"periodic_vectors": [[2.0, 0.0, 0.5 * math.sqrt(2.0)], [0.0, 2.0, 0.5], [0.0, 0.0, 2.0]]}
        run = solve(SpinModelSpec("custom_spin_lattice", **given, metadata=tilted), temperature)
        with self.assertRaisesRegex(ValueError, "does not repeat itself in the plane"):
            bridge(run, distance, axis, self.SIDE)

    def test_periods_given_as_long_sums(self):
        """
        The periods of an oblique layer as they are, and as long sums of these: the same lattice, with the same rates and the same warnings. At the
        larger distance only the shortest wave vectors count, and the long sums hide them. Negative control: the wave vectors of the long sums
        themselves, whose steps are several times longer.
        """
        cell = np.array([[1.1, 0.2], [-0.3, 1.2]])
        sites = [(i * cell[0] + j * cell[1]).tolist() for i, j in np.ndindex(3, 2)]
        bonds = [(2 * i + j, 2 * ((i + 1) % 3) + j, 1.0) for i, j in np.ndindex(3, 2)] + [(2 * i, 2 * i + 1, 0.6) for i in range(3)]
        periods = cell * [[3.0], [2.0]]
        sums = np.array([[-3.0, -5.0], [-2.0, -3.0]]) @ periods
        given = dict(n_sites=6, custom_bonds=bonds, site_positions=sites)
        runs = [solve(SpinModelSpec("custom_spin_lattice", **given, metadata={"periodic_vectors": p.tolist()}), 10.0) for p in (periods, sums)]
        for distance in (4.0, 24.0):
            (rate, nucleus, told), (again, same_nucleus, same) = (bridge(run, distance, (0.2, -0.5, 0.7), self.SIDE) for run in runs)
            self.assertGreater(rate, 0.0)
            np.testing.assert_allclose([again, same_nucleus], [rate, nucleus], rtol=1.0e-9)
            self.assertEqual(same, told)
            self.assertFalse(any("Are they in the units" in text for text in told), told)
        longest = [np.max(np.linalg.norm(np.linalg.inv(p), axis=0)) for p in (periods, sums)]
        self.assertGreater(longest[1], 4.0 * longest[0])

    def test_periods_with_few_digits(self):
        """
        A simple cubic crystal under a sensor on its (112) face, whose positions and periods have all digits or only a few: sums of its periods lie
        in the plane except for the error of the last digit. Negative control: a crystal that is turned by any other angle has no such sums, and is
        refused.
        """
        cells = np.array(list(np.ndindex(2, 2, 2)), dtype=float)
        bonds = [(i, j, 2.0) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(cells[i] - cells[j])) == 1.0]
        normal, along = np.array([1.0, 1.0, 2.0]) / math.sqrt(6.0), np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
        axes = np.array([along, np.cross(normal, along), normal])

        def crystal(turn, digits):
            given = {"site_positions": np.round(cells @ turn.T, digits).tolist(), "metadata": {"periodic_vectors": np.round(2.0 * turn.T, digits).tolist()}}
            return SpinModelSpec("custom_spin_lattice", n_sites=8, custom_bonds=bonds, **given)

        run = solve(crystal(axes, 15), 10.0)

        def rates(turn, digits):  # the correlation functions do not depend on the positions
            spec, moved = crystal(turn, digits), copy.copy(run)
            moved._site_positions, moved._lattice = np.array(spec.site_positions), thermo_dynamics._lattice_of(spec, 8, 3)
            return [bridge(moved, distance, (0.0, 0.0, 1.0), 3.0)[0] for distance in (4.0, 7.0)]

        right = rates(axes, 15)
        # definition: the steps of the plane, and one layer of it after the other down to the next copy of a site
        step, beside, down = 2.0 * np.array([-1.0, 1.0, 0.0]), 2.0 * np.array([-1.0, -1.0, 1.0]), np.array([2.0, 0.0, 0.0])
        heights = cells @ normal
        sites = (cells + np.outer(np.floor((np.max(heights) - heights) / (down @ normal) + 1.0e-9), down)) @ axes.T
        in_plane = [(axes @ v)[:2] for v in (step, beside)]
        area = abs(in_plane[0][0] * in_plane[1][1] - in_plane[0][1] * in_plane[1][0])
        pairs = [(i, j, j_meV * np.eye(3)) for i, j, j_meV in bonds]
        own = [rate_of_a_sensor(field_noise(3.0 * sites, d, (0.0, 0.0, 1.0), [3.0 * v for v in in_plane]), 9.0 * area, correlations(
            ref.SpinCluster(8, pairs).eigh(), [2.0 * ref.SpinCluster(8, pairs).spin(j, a) for j in range(8) for a in range(3)], 10.0,
            run.times_meV_inv[-1], run._eta_of_the_rates, SENSOR_MEV)) for d in (4.0, 7.0)]
        np.testing.assert_allclose(right, own, rtol=2.0e-3)
        for digits in (6, 5, 4, 3):  # with 5 digits two steps down are a little more than the height of the crystal
            np.testing.assert_allclose(rates(axes, digits), right, rtol=5.0e-3)
        angle = 0.3
        other = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(angle), -math.sin(angle)], [0.0, math.sin(angle), math.cos(angle)]]) @ axes
        for digits in (15, 4):
            with self.assertRaisesRegex(ValueError, "does not repeat itself in the plane"):
                rates(other, digits)

    def test_a_crystal_with_free_ends(self):
        """
        Two layers of one row of sites, repeated along the row and downwards: the unit cell tells how far the next row would be (twice as far as the
        next site), and with it the area of a site. Negative control: the area of a row without a unit cell, the square of the distance of its sites.
        """
        cell, shape = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.5]], (3, 1, 2)
        bonds = [(0, 0, (1, 0, 0), 0.5), (0, 0, (0, 0, 1), 0.3)]
        spec = eq.CrystalSpinGraph.from_unit_cell(cell, [[0.0] * 3], bonds, shape=shape, bc=["periodic", "open", "periodic"]).to_spec()
        temperature, axis, distance = 12.0, (0.2, -0.5, 0.7), 3.5
        run = solve(spec, temperature)
        sites = np.asarray(run._site_positions)  # in the order of the graph
        number = {tuple(n): i for i, n in enumerate(np.rint(sites @ np.linalg.inv(cell)).astype(int))}
        self.assertEqual(sorted(number), list(np.ndindex(shape)))
        pairs = [(i, number[(n[0] + 1) % 3, 0, n[2]], 0.5 * np.eye(3)) for n, i in number.items()]
        pairs += [(number[x, 0, 0], number[x, 0, 1], 0.6 * np.eye(3)) for x in range(3)]  # definition: the bonds to both neighbours across the plane
        own, other = (self.own(run, ref.SpinCluster(6, pairs), sites, a, distance, axis, temperature, [[3.0, 0.0]])[0] for a in (6.0, 3.0))
        found, _, told = bridge(run, distance, axis, self.SIDE)
        self.assertAlmostEqual(found / own, 1.0, delta=2.0e-3)
        self.assertGreater(other / own, 1.9)


class TestResultsWithoutFunctionsInSpace(unittest.TestCase):
    """Results that have kept S(q, t) or only S(q, w), and spectra of other origin."""

    LACKING, WEAK = "its wave vectors do not determine them", "Weaker couplings decide the rates"

    def rates(self, run, distance, **options):
        """Rate of the sensor from the run, from its S(q, t) and from its spectrum, and the warnings of the last two."""
        values, texts = [], []
        for lost in ((), ("wightman_tensor_spacetime",), ("wightman_tensor_spacetime", "wightman_tensor_qt")):
            value, _, told = bridge(dataclasses.replace(run, **dict.fromkeys(lost)), distance, (0.2, 0.0, 1.0), 3.0, **options)
            values.append(value)
            texts.append(told)
        return values, texts[1:]

    def test_complete_lists_of_wave_vectors(self):
        """
        The default wave vectors determine the correlations of every model of the package with one site, or two in a layer, in its unit cell. The
        last lattice is a ring with its own list, where S_xz(q) and S_zx(q) differ: a Dzyaloshinskii-Moriya exchange turns its spins.
        """
        frequencies = {"omegas_meV": [0.0, SENSOR_MEV, 1.0], "nmr_isotope": None}  # one broadening for the spectrum and the rates
        turning = [(j, (j + 1) % 6, [[1.0, 0.0, 0.8], [0.0, 1.0, 0.0], [-0.8, 0.0, 1.0]]) for j in range(6)]
        for spec, mesh in (
            (SpinModelSpec("heisenberg_xyz_chain", n_sites=6, J=1.0, boundary="periodic"), None),
            (SpinModelSpec("heisenberg_xyz_chain", n_sites=5, J=1.0, boundary="open"), None),
            (SpinModelSpec("kitaev_heisenberg", l1=2, l2=2, Jx=1.0, Jy=0.8, Jz=1.2, Kx=0.5, Ky=0.5, Kz=0.5, bc_x="open", bc_y="periodic"), None),
            (SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=turning, site_positions=np.arange(6.0)[:, None]), np.arange(6) * math.pi / 3.0),
        ):
            with self.subTest(family=spec.family, boundary=spec.bc_x):
                (own, by_time, by_spectrum), texts = self.rates(solve(spec, 8.0, q_vectors=mesh, **frequencies), 5.0)
                self.assertAlmostEqual(by_time / own, 1.0, delta=1.0e-9)
                self.assertAlmostEqual(by_spectrum / own, 1.0, delta=1.0e-2)
                self.assertFalse(any(self.LACKING in text or self.WEAK in text for told in texts for text in told), texts)

    def test_incomplete_lists_of_wave_vectors(self):
        """Without functions in space a list that does not determine them is told, with the error of a pair of sites."""
        spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=6, J=1.0, boundary="periodic")
        mesh = math.pi / 3.0 * np.arange(6)[:, None]
        for name, chosen, missed in (("every second", mesh[::2], True), ("q = 0", mesh[:1], True), ("the mesh twice", np.concatenate([mesh, mesh]), False)):
            with self.subTest(name):
                (own, by_time, _), (told, _) = self.rates(solve(spec, 8.0, q_vectors=chosen), 5.0)
                self.assertEqual(sum(self.LACKING in text for text in told), int(missed), told)
                if missed:
                    self.assertGreater(abs(by_time / own - 1.0), 0.05)
                else:
                    self.assertAlmostEqual(by_time / own, 1.0, delta=1.0e-9)
        # Very close to the layer the rate is the sum over single sites. Every second wave vector has only the mean of S(r) and S(r + 3).
        told = self.rates(solve(spec, 8.0, q_vectors=mesh[::2]), 0.4)[1][0]
        self.assertTrue(any("errors of up to 50 % of a single site" in text for text in told), told)

    def test_default_wave_vectors_of_ions(self):
        """
        The mean of S(q) cos(q r) over the default wave vectors is the sum of the correlations of the ions r apart, in a ring also of those next
        to the bond that closes it. Negative control: the eight wave vectors of a row for a ring, and the five of a ring for a row.
        """
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        exchange, temperature, eta, spins = 0.4 * np.eye(3), 1.5, 0.1, ref.spin_matrices(1)
        given = {"d_keep": 2, "num_sites": 5, "bond_exchange_ops_meV": {"near": sum(0.4 * np.kron(x, x) for x in spins)}}
        apart = np.subtract.outer(np.arange(5), np.arange(5))
        for ring in (True, False):
            bonds = [(i, (i + 1) % 5) for i in range(5 if ring else 4)]
            lattice = eq.LocalMultipletExpansion(ion, bonds=[(*b, "near") for b in bonds], **given)
            moment = np.real([[np.trace(m @ x) * 2.0 for x in spins] for m in lattice.moment_ops_keep_muB])  # of a doublet: m = moment . s
            cluster = ref.SpinCluster(5, [(*b, exchange) for b in bonds])
            moments = [sum(moment[a, b] * cluster.spin(j, b) for b in range(3)) for j in range(5) for a in range(3)]
            own = np.real(correlations(cluster.eigh(), moments, temperature, 10.0 / eta, eta, 0.0)).reshape(5, 3, 5, 3)
            own = np.array([np.sum(np.einsum("iaja->ij", own)[(apart % 5 if ring else apart) == r]) for r in range(3)]) / 5
            other = {"q_vectors": 2.0 * math.pi / (8 if ring else 5) * np.arange(8 if ring else 5)[:, None]}
            for options, fits in (({}, True), (other, False)):
                with self.subTest(ring=ring, default=fits), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    options |= {"omegas_meV": [0.0, 1.0], "eta_broadening_meV": eta}
                    run = lattice.solve([temperature], method="exact_lehmann", compute_dynamics=True, **options)
                    found = np.cos(np.outer(np.arange(3), run.q_vectors[:, 0])) @ run.sqw_total[0, :, 0] / len(run.q_vectors)
                    self.assertEqual(np.max(np.abs(found - own)) < 1.0e-6 * own[0], fits, (found, own))

    def test_broadening_of_a_spectrum(self):
        """A spectrum has the broadening of the largest coupling. Where weaker ones decide the rate this is told."""
        pairs = [(i, i + 1, 1.0 if i % 2 == 0 else 0.3) for i in range(5)]
        run = solve(SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=pairs), 8.0, q_vectors=math.pi / 8.0 * np.arange(16)[:, None])
        self.assertAlmostEqual(run._eta_of_the_rates / run.eta_broadening_meV, 0.3, delta=1.0e-6)
        (own, by_time, by_spectrum), (told_time, told_spectrum) = self.rates(run, 5.0)
        self.assertAlmostEqual(by_time / own, 1.0, delta=1.0e-9)
        self.assertLess(by_spectrum / own, 0.7)
        self.assertEqual([sum(self.WEAK in text for text in told) for told in (told_time, told_spectrum)], [0, 1])

    def test_spectrum_of_other_origin(self):
        """
        A result that does not know its sites is that of a lattice with one site in its unit cell: the mean over the wave vectors in the zone, and
        over those that differ only across the plane. Wave vectors on one line are those of chains side by side. The reference is the field of
        moments of which every twelfth is the same: without other correlations S(q) is constant.
        """
        side, distance = 3.0, 5.0
        line = 2.0 * math.pi * np.arange(12) / 12
        flat = np.array([[x, y] for x in line for y in line])
        layered = np.array([[*q, z] for q in flat for z in (0.0, math.pi)])
        level = np.array([0.7, 0.4, 0.2])  # S_xx, S_yy, S_zz [mu_B^2 / meV]
        square, x, slanted = 12.0 * side * np.eye(2), np.array([1.0, 0.0]), np.array([0.6, 0.8])
        lists = {"plane": (flat, np.ones(144), square), "layers": (layered, np.tile([0.5, 1.5], 144), square)}
        lists["chain"] = (line[:, None], np.ones(12), square[:1])
        lists["along x"] = (np.outer(line, x), np.ones(12), square[:1])
        lists["along (3, 4, 0)"] = (np.outer(line, [*slanted, 0.0]), np.ones(12), [12.0 * side * slanted])
        for axis in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)):
            for name, (q, weights, periods) in lists.items():
                with self.subTest(name, axis=axis):
                    own = rate_of_a_sensor(field_noise(np.zeros((1, 3)), distance, axis, periods), side**2, np.diag(level))
                    tensor = np.einsum("a,ab,q->abq", level, np.eye(3), weights)[None, ..., None]
                    source = {"q_vectors": q, "omegas_meV": np.zeros(1), "temperatures_K": np.array([5.0]), "sqw_tensor": tensor, "sqw_total": None}
                    found, _, told = bridge(SimpleNamespace(**source, observable="magnetic_moment"), distance, axis, side)
                    self.assertAlmostEqual(found / own, 1.0, delta=2.0e-3)
                    self.assertEqual(sum("are on one line" in text for text in told), int(name.startswith("along")), told)

    def test_lists_of_a_spectrum_of_other_origin(self):
        """
        The mesh of a cluster in the usual forms: one end of the zone, both ends, several zones, folded into the zone around zero. The sites have a
        quarter of their own correlation with the nearest ones. What the list does not show is refused: a part of the zone or the mesh of a cluster
        with tilted periods, if the sensor is so near that it sees what is beyond, and without an area every cell that is not square or
        triangular with the lattice constant. Negative control: without the correlations the rate is another one.
        """
        side, axis, level, square = 3.0, (0.2, -0.5, 0.7), np.array([0.7, 0.4, 0.2]), np.eye(2)
        triangular, long = np.array([[1.0, 0.0], [0.5, 0.5 * S3]]), np.diag([1.0, 1.4])
        rhombic = np.array([[1.0, 0.0], [math.cos(1.3), math.sin(1.3)]])
        not_shown, unknown = "are not whole Brillouin zones, listed as parallelograms", "pass explicit site_area_angstrom2"

        def spectrum(q, cell):
            shape = 1.0 + 0.5 * np.cos(q @ cell[0]) + 0.5 * np.cos(q @ cell[1])
            tensor = np.einsum("a,ab,q->abq", level, np.eye(3), shape)[None, ..., None]
            known = {"omegas_meV": np.zeros(1), "temperatures_K": np.array([5.0]), "sqw_tensor": tensor, "sqw_total": None}
            return SimpleNamespace(q_vectors=q, observable="magnetic_moment", **known)

        def mesh(cell, periods, start=0.0, ends=0, zones=1, nearest=False, zero=True):
            """Wave vectors of the cluster with these periods (in cells), from `start` on, in zones."""
            zone = 2.0 * math.pi * np.linalg.inv(cell).T
            steps = np.linalg.inv(np.array(periods)).T
            turns = np.array(list(np.ndindex(40, 40))) @ steps - 20.0 * np.sum(steps, axis=0)
            last = start + zones + (1.0e-9 if ends else -1.0e-9)
            q = turns[np.all((turns > start - 1.0e-9) & (turns < last), axis=1)] @ zone
            if nearest:
                images = q[:, None] + (np.array(list(np.ndindex(3, 3))) - 1.0) @ zone
                q = np.take_along_axis(images, np.argmin(np.linalg.norm(images, axis=2) + 1.0e-6 * images[:, :, 0], axis=1)[:, None, None], axis=1)[:, 0]
            return q if zero else q[np.linalg.norm(q, axis=1) > 1.0e-6]

        def own(cell, periods, distance, near=0.25):
            sites = np.array([x for x in (np.array(list(np.ndindex(24, 24))) - 12.0) @ np.linalg.inv(periods) if np.all(x > -1.0e-9) and np.all(x < 1.0 - 1.0e-9)])
            turns = (sites[:, None] - sites[None]) @ np.array(periods)
            pairs = np.eye(len(sites))
            for step in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                apart = (turns - step) @ np.linalg.inv(periods)
                pairs += near * (np.max(np.abs(apart - np.rint(apart)), axis=2) < 1.0e-6)
            around = side * np.array(periods) @ cell
            noise = field_noise(np.pad(side * sites @ periods @ cell, ((0, 0), (0, 1))), distance, axis, around)
            return rate_of_a_sensor(noise, abs(np.linalg.det(around)), np.kron(pairs, np.diag(level)))

        six, strip, tilted = [[6.0, 0.0], [0.0, 6.0]], [[6.0, 0.0], [0.0, 4.0]], [[2.0, 2.0], [-2.0, 4.0]]
        for name, cell, periods, options, distance, without, given in (  # without and with the area of a site: right, or the words of the refusal
            ("one end", square, strip, {}, 3.3, None, None),
            ("around zero", triangular, strip, {"start": -0.5}, 3.3, None, None),
            ("both ends", square, strip, {"ends": 1, "start": -0.5}, 3.3, None, None),
            ("both ends from zero on", triangular, six, {"ends": 1}, 3.3, None, None),
            ("without q = 0", triangular, strip, {"start": -0.5, "zero": False}, 3.3, None, None),
            ("four zones", square, strip, {"zones": 2, "start": -1.0}, 1.5, unknown, None),
            ("folded", triangular, six, {"nearest": True}, 3.3, None, None),
            ("another cell", long, strip, {}, 3.3, unknown, None),
            ("another cell of equal sides", rhombic, strip, {}, 3.3, unknown, None),
            ("another cell, both ends", long, strip, {"ends": 1}, 3.3, unknown, None),
            ("another cell, both ends of half as many", long, [[3.0, 0.0], [0.0, 2.0]], {"ends": 1}, 3.3, unknown, None),
            ("folded strip", triangular, strip, {"nearest": True}, 3.3, unknown, not_shown),
            ("tilted", triangular, tilted, {}, 3.3, unknown, not_shown),
            ("tilted, both ends", triangular, [[0.0, 3.0], [3.0, 1.0]], {"ends": 1}, 3.3, unknown, not_shown),
            ("tilted, far away", triangular, tilted, {}, 20.0, unknown, not_shown),
        ):
            expected = own(cell, periods, distance)
            if distance < 5.0:
                self.assertGreater(abs(own(cell, periods, distance, near=0.0) / expected - 1.0), 5.0e-3)  # five times the tolerance below
            for area, words in ((None, without), (abs(np.linalg.det(cell)) * side**2, given)):
                with self.subTest(name, area=area):
                    source = spectrum(mesh(cell, periods, **options), cell)
                    if words is not None:
                        with self.assertRaisesRegex(ValueError, words):
                            bridge(source, distance, axis, side, site_area_angstrom2=area)
                        continue
                    found, _, told = bridge(source, distance, axis, side, site_area_angstrom2=area)
                    self.assertAlmostEqual(found / expected, 1.0, delta=1.0e-3)
                    self.assertEqual(sum("does not know its lattice" in text for text in told), int("another" in name), told)
        # A list of four decimals. The far sensor sees only the shortest wave vectors, and a copy of q = 0 is not quite zero in the list.
        once, twice = (mesh(triangular, [[5.0, 0.0], [0.0, 4.0]], ends=ends) for ends in (0, 1))
        twice = np.round(twice, 4)[np.linalg.norm(twice, axis=1) > 1.0e-6]
        rates = [bridge(spectrum(q, triangular), 30.0, axis, side)[0] for q in (once, twice)]
        self.assertAlmostEqual(rates[1] / rates[0], 1.0, delta=5.0e-3)
        # Half of the zone in each direction is enough for a sensor far away, and not for a near one.
        q = mesh(square, [[36.0, 0.0], [0.0, 36.0]], start=-0.5)
        whole, part = spectrum(q, square), spectrum(q[np.all(np.abs(q) < 0.5 * math.pi, axis=1)], square)
        far, near = ([bridge(x, d, axis, side, site_area_angstrom2=side**2)[0] for x in (whole, part)[: 1 + (d > 5.0)]] for d in (14.0, 3.3))
        self.assertAlmostEqual(far[1] / far[0], 1.0, delta=1.0e-2)
        with self.assertRaisesRegex(ValueError, not_shown):
            bridge(part, 3.3, axis, side, site_area_angstrom2=side**2)
        self.assertGreater(near[0], 0.0)
        # The spectrum beyond the list can be as strong as the strongest of the list. With a peak at its edge it is not enough far away either.
        part.sqw_tensor[..., int(np.argmax(np.linalg.norm(part.q_vectors, axis=1))), :] *= 1000.0
        with self.assertRaisesRegex(ValueError, not_shown):
            bridge(part, 14.0, axis, side, site_area_angstrom2=side**2)

    def test_nuclei_of_a_spectrum_of_other_origin(self):
        """S(q) is enough for a nucleus that feels several sites only if the lattice has one site in its unit cell: that is said."""
        words, line = "if the lattice has one site in its unit cell", 0.5 * math.pi * np.arange(4)
        q = np.array([[x, y] for x in line for y in line])
        tensor = np.einsum("ab,q->abq", np.eye(3), 1.0 + 0.5 * np.cos(q[:, 0]))[None, ..., None]
        source = {"q_vectors": q, "omegas_meV": np.zeros(1), "temperatures_K": np.array([5.0]), "sqw_tensor": tensor, "sqw_total": None}
        for bonds, strength, count in (  # analytic: the square of the couplings, and twice their product with the quarter of the neighbours
            ([((0.0, 0.0), 1.0)], 1.0, 0),
            ([((0.0, 0.0), 0.5), ((0.0, 0.0), 0.5)], 1.0, 0),
            ([((0.0, 0.0), 1.0), ((1.0, 0.0), 0.6)], 1.0 + 0.36 + 2.0 * 0.6 * 0.25, 1),
        ):
            _, found, told = bridge(SimpleNamespace(**source, observable="magnetic_moment"), 6.0, (0.0, 0.0, 1.0), 3.0, hyperfine_bonds=bonds)
            self.assertAlmostEqual(found / rate_of_a_nucleus([[(0, 1.0)]], np.eye(3)), strength, delta=1.0e-6)
            self.assertEqual(sum(words in text for text in told), count)

    def test_parts_of_the_zone(self):
        """
        A list that is only a part of the zone, or has no q = 0, gives other means than the whole one: that is said for the nucleus. The wave vectors of
        6 x 4 cells in the hexagonal zone are a whole one, in a form that no parallelogram has. In a longer list one wave vector counts as well.
        """
        line = 2.0 * math.pi * (np.arange(12) - 6) / 12.0
        whole = np.array([[x, y] for x in line for y in line])
        lengths = np.linalg.norm(whole, axis=1)
        triangular = np.array([[1.0, 0.0], [0.5, 0.5 * math.sqrt(3.0)]])
        back = 2.0 * math.pi * np.linalg.inv(triangular).T
        copies = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]) @ back
        hexagon, longer = (
            np.array([min(copies + np.array([i / n, j / m]) @ back, key=lambda q: round(float(q @ q), 9)) for i in range(n) for j in range(m)])
            for n, m in ((6, 4), (12, 6))
        )
        outside = np.linalg.norm(hexagon, axis=1) > 3.0
        by_length = longer[np.argsort(np.linalg.norm(longer, axis=1))]  # q = 0 first
        partly = "do not cover whole Brillouin zones"
        for name, q, cell, words in (
            ("whole", whole, np.eye(2), None), ("part", whole[lengths < 0.8 * math.pi], np.eye(2), partly),
            ("no zero", whole[lengths > 1.0e-9], np.eye(2), "have no q = 0"),
            ("hexagon", hexagon, triangular, None), ("part of a hexagon", hexagon[~outside], triangular, partly),
            ("longer", longer, triangular, None), ("longer, no zero", by_length[1:], triangular, "have no q = 0"),
            ("longer, zero twice", np.vstack((by_length[:1], by_length)), triangular, partly), ("longer, one missing", by_length[:-1], triangular, partly),
            ("longer, zero twice and one missing", np.vstack((by_length[:1], by_length[:-1])), triangular, partly),
        ):
            with self.subTest(name):
                steps = cell if cell is not triangular else np.array([*cell, cell[1] - cell[0]])
                shape = 1.0 - 0.8 / len(steps) * np.sum(np.cos(q @ steps.T), axis=1)  # analytic: the mean over the whole zone is 1
                tensor = np.einsum("ab,q->abq", np.eye(3), shape)[None, ..., None]
                source = {"q_vectors": q, "omegas_meV": np.zeros(1), "temperatures_K": np.array([5.0]), "sqw_tensor": tensor, "sqw_total": None}
                area = 9.0 * abs(float(np.linalg.det(cell)))
                _, found, told = bridge(SimpleNamespace(**source, observable="magnetic_moment"), 12.0, (0.0, 0.0, 1.0), 3.0, site_area_angstrom2=area)
                other = abs(found / rate_of_a_nucleus([[(0, 1.5)]], np.eye(3)) - 1.0)
                self.assertEqual(other > 1.0e-3, words is not None, other)
                self.assertEqual([text for text in told if "too coarse" not in text] == [], words is None, told)
                self.assertTrue(words is None or any(words in text for text in told), told)

    def test_layers_that_differ(self):
        """
        Two rows of sites above each other, one with strong and one with weak couplings: without the functions in space a result only knows their mean. The
        rate of the sensor is then another one, and the result says under which condition it is right. In one layer it is the same, without a word.
        """
        words = "only if the sites of all layers are alike"
        mesh = [[2.0 * math.pi * i / 3.0, 0.0, math.pi * k] for i in range(3) for k in range(2)]
        rows = [(3 * z + x, 3 * z + (x + 1) % 3, j) for z, j in ((0, 4.0), (1, 1.0)) for x in range(3)] + [(x, x + 3, 0.5) for x in range(3)]
        for height, count in ((1.0, 1), (0.0, 0)):
            sites = [[float(x), 0.0 if height else float(z), height * z] for z in range(2) for x in range(3)]
            spec = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=rows, site_positions=sites, metadata={"periodic_vectors": [[3.0, 0.0, 0.0]]})
            waves = mesh if height else [[x, y, 0.0] for x, _, y in mesh]
            run = solve(spec, 12.0, q_vectors=waves, eta_broadening_meV=0.4)
            (right, _, told), (found, _, said) = (
                bridge(x, 4.0, (0.0, 0.0, 1.0), 3.0, site_area_angstrom2=4.5) for x in (run, dataclasses.replace(run, wightman_tensor_spacetime=None))
            )
            self.assertEqual(sum(words in text for text in said), count, said)
            self.assertFalse(any(words in text for text in told), told)
            self.assertEqual(abs(found / right - 1.0) > 0.05, count == 1, found / right)

    def test_both_ends_of_the_zone(self):
        """
        A list of wave vectors (with four decimals) that has both ends of the zone counts them once, for the sensor and for the nucleus. Neighbours
        along the chain have a quarter of the correlation of a site with itself: S(q) = 1 + cos(q) / 2. Negative control: the mean over the list.
        """
        side, distance, axis, q = 3.0, 5.0, (0.3, 0.0, 1.0), np.linspace(-math.pi, math.pi, 13)
        level, shape, ring = np.array([0.7, 0.4, 0.2]), 1.0 + 0.5 * np.cos(q), np.eye(12)
        pairs = np.kron(ring + 0.25 * (np.roll(ring, 1, axis=0) + np.roll(ring, -1, axis=0)), np.diag(level))  # analytic: S(q) back in space
        tensor = np.einsum("a,ab,q->abq", level, np.eye(3), shape)[None, ..., None]
        source = {"q_vectors": np.round(q, 4)[:, None], "omegas_meV": np.zeros(1), "temperatures_K": np.array([5.0]), "sqw_tensor": tensor, "sqw_total": None}
        sensor, nucleus, _ = bridge(SimpleNamespace(**source, observable="magnetic_moment"), distance, axis, side)
        sites = side * np.outer(np.arange(12), [1.0, 0.0, 0.0])
        own = rate_of_a_sensor(field_noise(sites, distance, axis, [[12.0 * side, 0.0]]), 12.0 * side**2, pairs)
        self.assertAlmostEqual(sensor / own, 1.0, delta=2.0e-3)
        self.assertAlmostEqual(nucleus / rate_of_a_nucleus([[(0, 1.5)]], pairs), 1.0, delta=1.0e-5)  # definition: 1.5 T / mu_B without bonds
        self.assertGreater(abs(np.mean(shape) - 1.0), 0.03)


class TestNuclei(unittest.TestCase):
    """1 / T1 of nuclei that feel several sites across the boundary of a cluster, and of nuclei between ions."""

    def test_honeycomb_with_one_open_direction(self):
        """
        A nucleus at a site with its three neighbours, and one in the centre of a hexagon, both also across the periodic boundary. Negative
        control: the other lattice vector as the period gives rates that are 1.1 to 1.5 times as large.
        """
        temperature, tensors = 6.0, [np.eye(3)] * 3
        around = [(0.0, 1.0), (0.0, -1.0), *((a * 0.5 * S3, 0.5 * b) for a in (1, -1) for b in (1, -1))]
        own_and_neighbours = [((0.0, 0.0), 1.0), *((tuple(u), 0.5) for u in NEIGHBOURS)]
        for boundary in ((False, True), (True, False)):
            names = dict(zip(("bc_x", "bc_y"), ("periodic" if x else "open" for x in boundary)))
            spec = SpinModelSpec("jkgamma_j3", l1=2, l2=2, J=1.0, K=0.0, Gamma=0.0, **names)
            sites, bonds, _, at = honeycomb(2, 2, tensors, boundary)
            other = honeycomb(2, 2, tensors, boundary[::-1])[3]
            cluster = ref.SpinCluster(8, bonds)
            moments = [2.0 * cluster.spin(j, a) for j in range(8) for a in range(3)]
            for name, couplings in (("site and neighbours", own_and_neighbours), ("centre of a hexagon", [(x, 1.0) for x in around])):
                with self.subTest(name, boundary=boundary):
                    run = solve(spec, temperature, hyperfine_bonds=couplings)
                    found = correlations(cluster.eigh(), moments, temperature, run.times_meV_inv[-1], run._eta_of_the_rates, 0.0)
                    rates = []
                    for find in (at, other):
                        places = []
                        for site in sites:  # the nucleus that has this site at the end of its first bond
                            felt = [(find(site - np.array(couplings[0][0]) + np.array(step)), strength) for step, strength in couplings]
                            places += [felt] if all(j is not None for j, _ in felt) else []
                        rates.append(rate_of_a_nucleus(places, found))
                    self.assertAlmostEqual(run.nmr_inv_t1_s_inv[0] / rates[0], 1.0, delta=2.0e-3)
                    self.assertGreater(rates[1] / rates[0], 1.1)
                    again = run.compute_nmr_t1("63Cu", hyperfine_bonds=couplings)["inv_t1_s_inv"][0]
                    self.assertAlmostEqual(again / rates[0], 1.0, delta=2.0e-3)
                    self.assertAlmostEqual(bridge(run, 10.0, (0.0, 0.0, 1.0), 3.0, hyperfine_bonds=couplings)[1] / rates[0], 1.0, delta=2.0e-3)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        sectors = SymmetryReducedSolver(spec).solve_dynamical_correlations([temperature], nmr_isotope="63Cu", hyperfine_bonds=couplings)
                    self.assertAlmostEqual(sectors.nmr_inv_t1_s_inv[0] / rates[0], 1.0, delta=2.0e-3)

    def test_several_spins_at_one_place(self):
        """
        Ions of one or two spins in a row: a nucleus feels every spin at the place where its bond ends, and every ion has one nucleus. Negative
        controls: only the first spin of each ion, and a nucleus for every spin.
        """
        temperature, ions = 8.0, [[0, 1], [2], [3, 4]]
        joined = [(0, 1, -2.0), (3, 4, -2.0), *((i, j, 0.5) for a, b in zip(ions, ions[1:]) for i in a for j in b)]
        places = [[float(k)] for k, ion in enumerate(ions) for _ in ion]
        spec = SpinModelSpec("custom_spin_lattice", n_sites=5, custom_bonds=joined, site_positions=places)
        cluster = ref.SpinCluster(5, [(i, j, x * np.eye(3)) for i, j, x in joined])
        moments = [2.0 * cluster.spin(j, a) for j in range(5) for a in range(3)]
        own, middle = [[(i, 1.0) for i in ion] for ion in ions], [[(0, 0.5), (1, 0.5), (2, 1.0), (3, 0.5), (4, 0.5)]]
        for couplings, felt in (([((0.0,), 1.0)], own), ([((-1.0,), 0.5), ((0.0,), 1.0), ((1.0,), 0.5)], middle)):
            with self.subTest(bonds=len(couplings)):
                run = solve(spec, temperature, hyperfine_bonds=couplings)
                found = correlations(cluster.eigh(), moments, temperature, run.times_meV_inv[-1], run._eta_of_the_rates, 0.0)
                expected = rate_of_a_nucleus(felt, found)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sectors = SymmetryReducedSolver(spec).solve_dynamical_correlations([temperature], nmr_isotope="63Cu", hyperfine_bonds=couplings)
                rates = [run.nmr_inv_t1_s_inv[0], run.compute_nmr_t1("63Cu", hyperfine_bonds=couplings)["inv_t1_s_inv"][0], sectors.nmr_inv_t1_s_inv[0]]
                np.testing.assert_allclose(np.array(rates) / expected, 1.0, atol=2.0e-3)
                first = [[(i, a) for i, a in place if i in (0, 2, 3)] for place in felt]
                self.assertGreater(abs(rate_of_a_nucleus(first, found) / expected - 1.0), 0.1)
        for_every_spin = [place for place, ion in zip(own, ions) for _ in ion]
        once, twice = (rate_of_a_nucleus(x, found) for x in (own, for_every_spin))
        self.assertGreater(abs(twice / once - 1.0), 0.05)

    def test_ions(self):
        """
        Rows and rings of ions, from their levels: a nucleus between two of them with two kinds of coupling, and the field at a sensor. One of the
        rings consists of pairs in a magnetic field, whose mean moment relaxes nothing. Negative controls: the same nucleus with one ion more at
        the free end of a row, or one less where a ring closes; the transposed coupling; no nucleus where the ring of pairs closes.
        """
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        exchange, temperature, eta, side = np.diag([0.5, 0.3, 0.4]), 10.0, 0.3, 3.0
        spins = ref.spin_matrices(1)
        pair = sum(exchange[a, a] * np.kron(spins[a], spins[a]) for a in range(3))
        tensor = np.array([[0.6, 0.0, 0.0], [0.4, 0.8, 0.0], [1.5, 0.3, 1.2]])
        between = [((-0.5,), tensor), ((0.5,), 0.6)]
        for n, ring, second, field in ((4, False, 1.0, (0.0, 0.0, 0.0)), (4, True, 3.0, (0.5, -1.0, 1.0)), (5, True, 1.0, (0.0, 0.0, 0.0))):
            with self.subTest(ions=n, ring=ring, field=field):
                bonds = [(i, (i + 1) % n) for i in range(n if ring else n - 1)]
                given = {"d_keep": 2, "num_sites": n, "bonds": [(*b, ("one", "two")[b[0] % 2]) for b in bonds]}
                given["bond_exchange_ops_meV"] = {"one": pair, "two": second * pair}
                lattice = eq.LocalMultipletExpansion(ion, applied_field_cubic_T=field, **given)
                moment = np.real([[np.trace(m @ x) * 2.0 for x in spins] for m in lattice.moment_ops_keep_muB])  # of a doublet: m = moment . s
                strengths = [(*b, (1.0, second)[b[0] % 2] * exchange) for b in bonds]
                cluster = ref.SpinCluster(n, strengths, ref.MU_B_MEV_PER_T * np.array(field) @ moment)
                moments = [sum(moment[a, b] * cluster.spin(j, b) for b in range(3)) for j in range(n) for a in range(3)]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    options = {"compute_dynamics": True, "nmr_isotope": "63Cu", "hyperfine_bonds": between, "eta_broadening_meV": eta}
                    run = lattice.solve([temperature], method="exact_lehmann", **options)
                slow, fast = (correlations(cluster.eigh(), moments, temperature, 10.0 / eta, eta, w) for w in (0.0, SENSOR_MEV))
                places = [[(i, tensor), (j, 0.6)] for i, j in bonds]
                own = rate_of_a_nucleus(places, slow)
                self.assertAlmostEqual(run.nmr_inv_t1_s_inv[0] / own, 1.0, delta=1.0e-6)
                end = places[:-1] if second != 1.0 else places[:-1] + [places[-1][:1]] if ring else places + [[(n - 1, tensor)]]
                for wrong in (end, [[(i, tensor.T), (j, 0.6)] for i, j in bonds]):
                    self.assertGreater(abs(rate_of_a_nucleus(wrong, slow) / own - 1.0), 0.02)
                sensor, nucleus, _ = bridge(run, 6.0, (0.0, 0.2, 1.0), side, hyperfine_bonds=between)
                self.assertAlmostEqual(nucleus / own, 1.0, delta=1.0e-6)
                sites = side * np.array([[float(j), 0.0, 0.0] for j in range(n)])
                noise = field_noise(sites, 6.0, (0.0, 0.2, 1.0), [np.array([n * side, 0.0])] if ring else [])
                self.assertAlmostEqual(sensor / rate_of_a_sensor(noise, n * side**2, fast), 1.0, delta=2.0e-3)
        far = {"compute_dynamics": True, "nmr_isotope": "63Cu", "hyperfine_bonds": [((0.0,), 1.0), ((9.3,), 1.0)]}
        with self.assertRaisesRegex(ValueError, "No place in this lattice has a site at the end of each of the hyperfine_bonds"):
            lattice.solve([temperature], method="exact_lehmann", **far)

    def test_sensor_above_an_uneven_ring_of_ions(self):
        """
        Pairs of ions with an antisymmetric part of their exchange. A complete mesh of given wave vectors shows the period of the ring, otherwise its
        ends are free, and this is told. Negative control: the sense of rotation of the moments reversed.
        """
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        exchange, temperature, eta, side = np.array([[0.5, 0.0, 1.2], [0.0, 0.3, 0.0], [-1.2, 0.0, 0.4]]), 4.0, 0.3, 3.0
        spins, places = ref.spin_matrices(1), [[0.0], [0.8], [2.0], [2.8]]
        pair = sum(exchange[a, b] * np.kron(spins[a], spins[b]) for a in range(3) for b in range(3))
        bonds = [(i, (i + 1) % 4) for i in range(4)]
        given = {"d_keep": 2, "num_sites": 4, "bonds": [(*b, "one") for b in bonds], "bond_exchange_ops_meV": {"one": pair}}
        lattice = eq.LocalMultipletExpansion(ion, site_positions=places, **given)
        moment = np.real([[np.trace(m @ x) * 2.0 for x in spins] for m in lattice.moment_ops_keep_muB])  # of a doublet: m = moment . s
        sites = side * np.pad(np.array(places), ((0, 0), (0, 2)))
        rates = []
        for tensor, periods in ((exchange, [np.array([4.0 * side, 0.0])]), (exchange, []), (exchange.T, [np.array([4.0 * side, 0.0])])):
            cluster = ref.SpinCluster(4, [(*b, tensor) for b in bonds])
            moments = [sum(moment[a, b] * cluster.spin(j, b) for b in range(3)) for j in range(4) for a in range(3)]
            noise = field_noise(sites, 4.0, (1.0, 0.0, 1.0), periods)
            rates.append(rate_of_a_sensor(noise, 4.0 * side**2, correlations(cluster.eigh(), moments, temperature, 10.0 / eta, eta, SENSOR_MEV)))
        options = {"compute_dynamics": True, "nmr_isotope": "63Cu", "eta_broadening_meV": eta}
        for mesh, own in (({"q_vectors": [[0.5 * math.pi * k] for k in range(4)]}, rates[0]), ({}, rates[1])):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run = lattice.solve([temperature], method="exact_lehmann", **options, **mesh)
            sensor, _, told = bridge(run, 4.0, (1.0, 0.0, 1.0), side)
            self.assertAlmostEqual(sensor / own, 1.0, delta=2.0e-3)
            self.assertEqual(sum("its periods are not known" in text for text in told), int(not mesh), told)
        for wrong in rates[1:]:
            self.assertGreater(abs(wrong / rates[0] - 1.0), 0.05)

    def test_no_place(self):
        """
        A nucleus with sites at distances that no place of an open chain has is refused by every route; two of them took a mean over wave vectors,
        as if the chain were a ring. So is one with a site between those of a ring, where each route gave a value of its own. Control: in a longer
        chain the first one has places.
        """
        couplings = [((0.0,), 1.0), *(((float(x),), 0.5) for x in (-2, -1, 1, 2))]
        routes = {
            "exact": lambda spec, **options: solve(spec, 10.0, **options),
            "times": lambda spec, **options: solve(spec, 10.0, method="barthel_tfd", chi_cool=8, chi_dyn=8, **options),
            "TPQ": lambda spec, **options: eq.run_tpq_dynamical_correlations(spec, [10.0], n_samples=2, **options),
            "sectors": lambda spec, **options: SymmetryReducedSolver(spec).solve_dynamical_correlations([10.0], **options),
        }
        for n in (4, 5, 6):
            spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=n, J=1.0, boundary="periodic" if n == 6 else "open")
            couplings = [((0.0,), 1.0), ((0.5,), 0.5)] if n == 6 else couplings
            for route, run in routes.items():
                with self.subTest(route, sites=n), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if n == 5:
                        self.assertGreater(run(spec, nmr_isotope="63Cu", hyperfine_bonds=couplings).nmr_inv_t1_s_inv[0], 0.0)
                        continue
                    with self.assertRaisesRegex(ValueError, "No place in this lattice has a site at the end of each of the hyperfine_bonds"):
                        run(spec, nmr_isotope="63Cu", hyperfine_bonds=couplings)
                    if route == "exact":
                        with self.assertRaisesRegex(ValueError, "No place in this lattice has a site at the end of each of the hyperfine_bonds"):
                            run(spec).compute_nmr_t1("63Cu", hyperfine_bonds=couplings)

    def test_translations_that_move_the_dimers(self):
        """
        The sites of a Shastry-Sutherland lattice form a square lattice, but a step of one site moves its dimers. A run of 16 sites measures the
        correlations with the four sites of one cell, and those with other sites follow by steps of two sites. Without J_prime the lattice is a set
        of pairs with known correlations. Negative control: every site takes those of the first site of the run.
        """
        temperature, side = 10.0, 4
        spec = SpinModelSpec("shastry_sutherland_2d", l1=2, l2=2, J=1.0, J_prime=0.0, bc_x="periodic", bc_y="periodic")
        options = {"chi_cool": 12, "chi_dyn": 12, "t_max_meV_inv": 8.0, "dt_meV_inv": 0.2, "eta_broadening_meV": 0.4}
        run = solve(spec, temperature, method="barthel_tfd", **options)
        self.assertEqual(len(run.source_sites), 4)  # definition: one unit cell
        lattice = spec.to_frustrated_2d_model()
        sites = np.rint(lattice.site_positions).astype(int)
        number = {tuple(r): i for i, r in enumerate(sites)}
        pair = ref.SpinCluster(2, [(0, 1, np.eye(3))])
        moments = [2.0 * pair.spin(i, a) for i in (0, 1) for a in range(3)]
        of_a_pair = correlations(pair.eigh(), moments, temperature, run.times_meV_inv[-1], run.eta_broadening_meV, 0.0)
        whole = np.zeros((48, 48), dtype=complex)
        for i, j in lattice.dimer_pairs:
            at = np.r_[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
            whole[np.ix_(at, at)] = of_a_pair
        astray, first = whole.copy(), run.source_sites[0]
        for i, j in np.ndindex(16, 16):
            if j not in run.source_sites:
                moved = number[tuple((sites[i] + sites[first] - sites[j]) % side)]
                astray[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = whole[3 * moved : 3 * moved + 3, 3 * first : 3 * first + 3]
        for name, bonds, changes in (
            ("own site and a diagonal one", [((0, 0), 1.0), ((1, 1), 1.0)], True),
            ("with opposite signs", [((0, 0), 1.0), ((1, 1), -1.0)], True),
            ("own site and four diagonal ones", [((0, 0), 1.0)] + [((x, y), 0.4) for x in (1, -1) for y in (1, -1)], False),
            ("four sites around the centre of a dimer", [((x, y), 1.0) for x in (0.5, -0.5) for y in (0.5, -0.5)], False),
            ("own site", [((0, 0), 1.0)], False),
        ):
            ends = [np.rint(np.subtract(end, bonds[0][0])).astype(int) for end, _ in bonds]
            places = [[(number[tuple((r + end) % side)], a) for end, (_, a) in zip(ends, bonds)] for r in sites]
            with self.subTest(name):
                expected = rate_of_a_nucleus(places, whole)
                found = run.compute_nmr_t1("63Cu", hyperfine_bonds=bonds)["inv_t1_s_inv"][0]
                self.assertAlmostEqual(found / expected, 1.0, delta=3.0e-3)
                if changes:
                    wrong = rate_of_a_nucleus([places[i] for i in run.source_sites], astray)
                    self.assertGreater(abs(wrong / expected - 1.0), 0.15)

    def test_chosen_source_sites(self):
        """
        A nucleus that feels the two sublattices of a honeycomb lattice needs the correlations with a site of each. A run with one source site is
        refused (the mean over its wave vectors has half of the cross terms), one with both sites of a cell is as good as all. Without functions
        in space the mean over the wave vectors serves a nucleus with one bond, and in a lattice with one site in its cell every nucleus.
        """
        both = [((0.0, 0.0), 1.0), ((0.0, 1.0), 0.5)]
        layer = SpinModelSpec("jkgamma_j3", l1=2, l2=2, J=-0.3, K=0.5, Gamma=0.7, bc_x="periodic", bc_y="periodic")
        options = {"eta_broadening_meV": 0.4, "t_max_meV_inv": 8.0, "dt_meV_inv": 0.1}
        runs = {name: solve(layer, 12.0, source_sites=sites, **options) for name, sites in (("all", "all"), ("cell", [0, 1]), ("one", [0]))}
        rate = {name: run.compute_nmr_t1("63Cu", hyperfine_bonds=both)["inv_t1_s_inv"][0] for name, run in runs.items() if name != "one"}
        self.assertAlmostEqual(rate["cell"] / rate["all"], 1.0, delta=1.0e-9)
        with self.assertRaisesRegex(ValueError, "Repeat the run with source_sites='all'"):
            runs["one"].compute_nmr_t1("63Cu", hyperfine_bonds=both)
        chain = SpinModelSpec("heisenberg_xyz_chain", n_sites=6, J=1.0, boundary="periodic")
        ring = solve(chain, 12.0, source_sites=[2], **options)
        short = lambda run: dataclasses.replace(run, wightman_tensor_spacetime=None)  # noqa: E731
        for run, bonds in ((runs["all"], both[:1]), (ring, [((0.0,), 1.0), ((1.0,), 0.5), ((-1.0,), 0.2)])):
            kept, left = (r.compute_nmr_t1("63Cu", hyperfine_bonds=bonds)["inv_t1_s_inv"][0] for r in (run, short(run)))
            self.assertAlmostEqual(left / kept, 1.0, delta=1.0e-9)
        with self.assertRaisesRegex(ValueError, "only if all sites are alike"):
            short(runs["all"]).compute_nmr_t1("63Cu", hyperfine_bonds=both)
        part = solve(chain, 12.0, source_sites=[2], q_vectors=[[math.pi * k / 3.0] for k in range(4)], **options)
        for bonds in ([((0.0,), 1.0)], [((0.0,), 1.0), ((1.0,), 0.5)]):
            kept, whole = (run.compute_nmr_t1("63Cu", hyperfine_bonds=bonds)["inv_t1_s_inv"][0] for run in (part, ring))
            self.assertAlmostEqual(kept / whole, 1.0, delta=1.0e-9)
            with self.assertRaisesRegex(ValueError, "enough only on a complete mesh of wave vectors"):
                short(part).compute_nmr_t1("63Cu", hyperfine_bonds=bonds)
        # A bond of more than two periods leads to the same site as the short one.
        near, far = (ring.compute_nmr_t1("63Cu", hyperfine_bonds=[((0.0,), 1.0), ((x,), 0.5)])["inv_t1_s_inv"][0] for x in (1.0, 19.0))
        self.assertAlmostEqual(far / near, 1.0, delta=1.0e-9)

    def test_monte_carlo_with_sites_that_differ(self):
        """S(q) of a Monte Carlo run is a mean over its sites, and the rate of a nucleus with bonds to several of them only if all are alike."""
        own, both = [((0.0, 0.0), 1.0)], [((0.0, 0.0), 1.0), ((0.0, 1.0), 0.5)]
        zone = 2.0 * math.pi * np.linalg.inv(np.array(HONEYCOMB)).T
        square = [[0.5 * math.pi * a, 0.5 * math.pi * b] for a, b in np.ndindex(4, 4)]
        layer = SpinModelSpec("kitaev_heisenberg", l1=2, l2=2, J=1.0, K=0.0, bc_x="periodic", bc_y="periodic")

        def patch(bc):
            bonds = [(0, 0, (1, 0), 1.0), (0, 0, (0, 1), 1.0)]
            return eq.CrystalSpinGraph.from_unit_cell([[1.0, 0.0], [0.0, 1.0]], [[0.0, 0.0]], bonds, shape=(4, 4), bc=bc).to_spec()

        whole = [(a * zone[0] + b * zone[1]) / 2.0 for a, b in np.ndindex(6, 6)]
        for name, spec, wave_vectors, told_for_both in (
            ("honeycomb", layer, whole, 1),
            ("honeycomb, a part of the wave vectors", layer, whole[:4], 1),
            ("square lattice", patch("periodic"), square, 0),
            ("square lattice without one site", dataclasses.replace(patch("periodic"), vacancy_sites=[5]), square, 1),
            ("square lattice with free ends", patch(["open", "periodic"]), square, 1),
            ("chain with free ends", SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=1.0, boundary="open"), [[x[1]] for x in square[:4]], 1),
        ):
            options = {"n_therm": 20, "n_sweeps": 80, "n_bins": 4, "n_matsubara": 4}
            run = eq.run_sse_thermodynamics(spec, [20.0], q_vectors=wave_vectors, **options)
            for bonds, count in ((own, 0), (both, told_for_both)):
                bonds = [(end[::-1], a) for end, a in bonds] if name.startswith("chain") else bonds
                with self.subTest(name, bonds=len(bonds)), warnings.catch_warnings(record=True) as told:
                    warnings.simplefilter("always")
                    out = eq.continue_sse_dynamical_structure_factor(run, nmr_isotope="63Cu", method="pade", hyperfine_bonds=bonds)
                    self.assertEqual(sum("They are not all alike" in str(w.message) for w in told), count)
                    note, part = out.audit.get("nmr_inv_t1_note", ""), name.endswith("a part of the wave vectors")
                    self.assertEqual(("They are not all alike" in note, "are not a complete mesh of its" in note), (bool(count), part))
                    self.assertEqual(bool(note), bool(count) or part)

    def test_monte_carlo_with_a_part_of_the_wave_vectors(self):
        """1 / T1 from quantum Monte Carlo is a mean over the wave vectors of the run: a list that is no complete mesh of the cluster is named."""
        spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=6, J=1.0, boundary="periodic")
        whole = [[math.pi * k / 3.0] for k in range(6)]
        twice = [[2.0 * q for q in x] for x in whole]  # as many as the sites, but each of them twice
        lists = (("whole ring", whole, 0), ("half of it", whole[:4], 1), ("one", whole[3:4], 1), ("none", None, 1), ("every second one", twice, 1))
        for name, wave_vectors, count in lists:
            with self.subTest(name), warnings.catch_warnings(record=True) as told:
                warnings.simplefilter("always")
                options = {"n_therm": 20, "n_sweeps": 80, "n_bins": 4, "n_matsubara": 4}
                run = eq.run_sse_thermodynamics(spec, [20.0], q_vectors=wave_vectors, **options)
                out = eq.continue_sse_dynamical_structure_factor(run, nmr_isotope="63Cu", method="pade")
                self.assertEqual(sum("are not a complete mesh of its 6 sites" in str(w.message) for w in told), count)
                self.assertEqual("nmr_inv_t1_note" in out.audit, bool(count))
                eq.continue_sse_dynamical_structure_factor(run, method="pade")  # without a nucleus there is nothing to say
                self.assertEqual(sum("are not a complete mesh of its 6 sites" in str(w.message) for w in told), count)

    def test_further_sites_of_a_run(self):
        """
        The symmetry solver also keeps the correlation functions of the second site that a nucleus of the run feels. They do not belong to the
        rate of the sensor, which is that of the run without this nucleus.
        """
        spec, rates = SpinModelSpec("heisenberg_xyz_chain", n_sites=6, J=1.0, boundary="periodic"), []
        for bonds in (None, [((0.0,), 1.0), ((1.0,), 0.3)]):
            run = SymmetryReducedSolver(spec).solve_dynamical_correlations([8.0], nmr_isotope="63Cu", hyperfine_bonds=bonds)
            rates.append(bridge(run, 5.0, (0.2, 0.0, 1.0), 3.0)[0])
        self.assertGreater(run.wightman_tensor_spacetime.shape[3], len(run._compact_source_sites))
        self.assertAlmostEqual(rates[1] / rates[0], 1.0, delta=1.0e-9)


class TestAxesOfKitaevModels(unittest.TestCase):
    """Directions in space and spin components of models whose spins have cubic axes."""

    def test_rotation(self):
        """Every bond is perpendicular to the cubic axis of its name: exactly in the layer, and for the z bonds of the hyperhoneycomb lattice."""
        for family in ("jkgamma_j3", "kitaev_heisenberg", "kitaev_honeycomb"):
            turn = thermo_dynamics._rotation_to_spin_axes(SpinModelSpec(family, l1=2, l2=2))
            np.testing.assert_allclose(turn, cubic_axes_of_the_layer(), atol=1.0e-12)
            for k, step in enumerate(NEIGHBOURS):
                self.assertAlmostEqual((turn @ np.append(step, 0.0))[k], 0.0, delta=1.0e-12)
        turn = thermo_dynamics._rotation_to_spin_axes(SpinModelSpec("hyperhoneycomb_3d", l1=2, l2=2, l3=2))
        np.testing.assert_allclose(turn @ turn.T, np.eye(3), atol=1.0e-12)
        self.assertAlmostEqual(np.linalg.det(turn), 1.0, delta=1.0e-12)
        model = eq.KitaevHyperhoneycomb3D(2, 2, 2)
        cell = 2.0 * np.array([[S3, 0.0, 0.0], [0.0, S3, 0.0], [-0.5 * S3, -0.5 * S3, 3.0]])
        images = np.array([np.array(n) @ cell for n in np.ndindex(3, 3, 3)]) - np.sum(cell, axis=0)
        largest = dict.fromkeys("xyz", 0.0)
        for i, j, name, *_ in model.bonds:
            steps = model.positions[j] - model.positions[i] + images
            step = steps[int(np.argmin(np.linalg.norm(steps, axis=1)))]
            self.assertAlmostEqual(float(np.linalg.norm(step)), 1.0, delta=1.0e-9)
            largest[name] = float(np.maximum(largest[name], abs((turn @ step)["xyz".index(name)])))
        self.assertLess(largest["z"], 1.0e-12)
        for name in "xy":  # analytic: half the difference between 90 degrees and arccos(1/3) is 9.7, its projection on the axis 4.6 degrees
            self.assertLess(largest[name], math.sin(math.radians(4.7)))

    def test_neutron_intensity(self):
        """The unpolarized intensity of a J-K-Gamma layer from every route. Negative control: the spins on the axes of the layer."""
        temperature, omegas = 10.0, [0.0, 0.5, 2.0]
        q_vectors = np.array([[0.4, 0.1], [0.0, 2.0], [1.5, -0.7]])
        sites, bonds, _, _ = honeycomb(2, 2, jkgamma_tensors(-0.2, -1.0, 1.0), (False, False))
        cluster = ref.SpinCluster(8, bonds)
        spec = SpinModelSpec("jkgamma_j3", l1=2, l2=2, J=-0.2, K=-1.0, Gamma=1.0, bc_x="open", bc_y="open")
        options = {"q_vectors": q_vectors, "omegas_meV": omegas, "eta_broadening_meV": 0.5, "t_max_meV_inv": 12.0}
        moments = np.array([2.0 * cluster.spin(j, a) for j in range(8) for a in range(3)])
        own = np.zeros((2, len(q_vectors), len(omegas)))
        for w, omega in enumerate(omegas):
            found = correlations(cluster.eigh(), moments, temperature, 12.0, 0.5, omega).reshape(8, 3, 8, 3)
            for k, q in enumerate(q_vectors):
                phases = np.exp(-1j * sites @ q)
                tensor = np.real(np.einsum("i,iajb,j->ab", phases, found, phases.conj())) / 8.0
                along = np.append(q, 0.0) / np.linalg.norm(q)
                for case, unit in enumerate((cubic_axes_of_the_layer() @ along, along)):
                    own[case, k, w] = np.trace(tensor) - unit @ tensor @ unit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            runs = {"exact": eq.exact_lehmann_dynamical_spin_correlations(spec, [temperature], **options)}
            runs["symmetry"] = SymmetryReducedSolver(spec).solve_dynamical_correlations([temperature], **options)
            options.update(t_max_meV_inv=0.2, dt_meV_inv=0.1, eta_broadening_meV=10.0, source_sites=[0, 1])
            gates = eq.run_finite_t_spin_dynamics(spec, [300.0], method="barthel_tfd", chi_cool=8, chi_dyn=8, **options)
            states = eq.run_tpq_dynamical_correlations(spec, [300.0], n_samples=1, **options)
        for name, run in runs.items():
            with self.subTest(name):
                np.testing.assert_allclose(compute_ins_unpolarized_cross_section(run)[0], own[0], rtol=2.0e-3)
        self.assertGreater(np.max(np.abs(own[1] / own[0] - 1.0)), 0.1)
        for run in (gates, states):  # two steps in time, only for the axes of their results
            np.testing.assert_allclose(run._lattice_to_spin_rotation, runs["exact"]._lattice_to_spin_rotation, atol=1.0e-12)

    def test_spin_waves(self):
        """
        The field of the spin waves of a ferromagnet with Heisenberg exchange does not know the cubic axes: with the moments along the same
        direction in space it is that of the same layer as a custom lattice. Negative control: the same components on both kinds of axes.
        """
        sites, bonds, periods, _ = honeycomb(2, 2, [-np.eye(3)] * 3, (True, True))
        notes = {"periodic_vectors": [v.tolist() for v in periods]}
        layer = SpinModelSpec("custom_spin_lattice", n_sites=8, custom_bonds=bonds, site_positions=sites.tolist(), metadata=notes)
        kitaev = SpinModelSpec("jkgamma_j3", l1=2, l2=2, J=-1.0, K=0.0, Gamma=0.0, bc_x="periodic", bc_y="periodic")
        options = {"lattice_scale_angstrom": 4.0, "temperature_K": 10.0, "probe_omega_meV": 0.1, "sigma_magnon_meV": 0.2}
        options.update(nv_axis=(1.0, 0.0, 0.5), n_q_1bz=4, q_cutoff_factor=3.0)

        def rate(spec, direction):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = eq.LinearSpinWaveModel.from_spec(spec)
                return resonance.evaluate_lswt_stray_field_t1_rate(model, np.tile(direction, (8, 1)), 3.0, **options)["rate_per_s"]

        for direction in (np.array([0.0, 0.0, 1.0]), np.array([0.3, -0.5, 1.0])):
            expected = rate(layer, direction)
            self.assertAlmostEqual(rate(kitaev, cubic_axes_of_the_layer() @ direction) / expected, 1.0, delta=1.0e-6)
            self.assertGreater(abs(rate(kitaev, direction) / expected - 1.0), 0.05)


class TestSpinWavesAboveACrystal(unittest.TestCase):
    """`evaluate_lswt_stray_field_t1_rate` for crystals: one period below the sensor counts, with the correlations of the whole crystal."""

    DISTANCE, AXIS, MOMENTS, FIELD = 5.0, np.array([0.3, -0.2, 1.0]), np.array([0.4, 0.7, 1.0]), 0.3
    OPTIONS = {"lattice_scale_angstrom": 5.0, "temperature_K": 20.0, "probe_omega_meV": 0.2, "sigma_magnon_meV": 0.5}

    def own(self, plane, across, places, bonds, axis=AXIS, moments=MOMENTS, sizes=(8, 11)):
        """
        The rate for a ferromagnet of spins 1/2 with the moments along `moments`, for `bonds` `(a, b, (i, j, k), J)` with the numbers of the cells along
        the two periods in the `plane` and the one `across` it: states with one flipped spin of periodic clusters, the fields of the sites of the
        topmost period in real space, and the limit of large clusters (the noise ~ q^2 exp(-2 q d) makes an error ~ 1 / size^5).
        """
        scale, sigma, temperature = (self.OPTIONS[k] for k in ("lattice_scale_angstrom", "sigma_magnon_meV", "temperature_K"))
        places, rates = np.array(places, dtype=float), []
        for size in sizes:
            cells = {c: k for k, c in enumerate(np.ndindex(size, size, 6))}
            energy = self.FIELD * np.eye(len(cells) * len(places))
            for cell, k in cells.items():
                for a, b, shift, j in bonds:
                    u, v = k * len(places) + a, cells[tuple((np.array(cell) + shift) % (size, size, 6))] * len(places) + b
                    energy[[u, v, u, v], [u, v, v, u]] += 0.5 * j * np.array([-1.0, -1.0, 1.0, 1.0])
            levels, states = np.linalg.eigh(energy)
            top = [(cells[i, j, 0] * len(places) + a, i * np.append(plane[0], 0.0) + j * np.append(plane[1], 0.0) + places[a]) for i, j in np.ndindex(size, size) for a in range(len(places))]
            states = states[[u for u, _ in top]]
            first = np.cross(moments, [1.0, 0.0, 0.0])
            second = np.cross(moments, first)
            up = 2.0 * 0.5 * (first / np.linalg.norm(first) + 1j * second / np.linalg.norm(second))  # g sqrt(S / 2) (e1 + i e2) a + its conjugate a^+
            number = 1.0 / np.expm1(levels / (KB * temperature))
            correlations = np.zeros((len(top), 3, len(top), 3), dtype=complex)
            for lines, moved in ((1.0 + number, up), (number, up.conj())):
                away = self.OPTIONS["probe_omega_meV"] - levels * (1.0 if moved is up else -1.0)
                weights = lines * math.sqrt(2.0 * math.pi) / sigma * np.exp(-0.5 * (away / sigma) ** 2)
                correlations += np.einsum("ij,a,b->iajb", (states * weights) @ states.T, moved, moved.conj())
            sides = [size * scale * np.array(v, dtype=float) for v in plane]
            noise = field_noise(scale * np.array([r for _, r in top]), self.DISTANCE, axis, sides)
            rates.append(rate_of_a_sensor(noise, abs(np.linalg.det(np.array(sides))), correlations.reshape(3 * len(top), -1)))
        return rates[1] + (rates[1] - rates[0]) / ((sizes[1] / sizes[0]) ** 5 - 1.0)

    def rate(self, model, axis=AXIS, moments=MOMENTS, **options):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if not isinstance(model, eq.LinearSpinWaveModel):
                cell, places, bonds, shape = model
                field = tuple(self.FIELD * moments / np.linalg.norm(moments))
                model = eq.CrystalSpinGraph.from_unit_cell(cell, places, bonds, shape=shape, bc="periodic", B_field=field).to_spec()
                model = eq.LinearSpinWaveModel.from_spec(model)
            return resonance.evaluate_lswt_stray_field_t1_rate(
                model, np.tile(moments, (model.num_sublattices, 1)), self.DISTANCE, nv_axis=axis, **self.OPTIONS, **options
            )

    def test_basis_vectors(self):
        """
        A face-centred cubic ferromagnet, for three ways to choose its basis vectors and for a larger magnetic cell. Negative control: the spin waves with
        q_z = 0 alone, which counted before, give another rate.
        """
        j, in_plane, across = -0.12, [[0.5, 0.5], [0.5, -0.5]], [0.5, 0.0, 0.5]
        neighbours = [np.array(v) for v in ([0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.0, 0.5], [0.5, 0.0, -0.5], [0.0, 0.5, 0.5], [0.0, 0.5, -0.5])]

        def bonds(cell):
            return [(0, 0, tuple(int(i) for i in np.rint(v @ np.linalg.inv(cell))), j) for v in neighbours]

        right = self.own(in_plane, across, [[0.0] * 3], bonds([[*in_plane[0], 0.0], [*in_plane[1], 0.0], across]), sizes=(11, 15))
        area = 0.5 * self.OPTIONS["lattice_scale_angstrom"] ** 2  # analytic: a square layer with the distance a / sqrt(2)
        for cell, shape in (
            ([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]], (1, 1, 1)), ([[0.5, 0.5, 0.0], [0.5, -0.5, 0.0], across], (1, 1, 1)),
            ([[0.0, 0.0, 1.0], [0.5, 0.5, 0.0], across], (1, 1, 1)), ([[0.5, 0.5, 0.0], [0.5, -0.5, 0.0], across], (2, 1, 1)),
        ):
            with self.subTest(cell=cell, shape=shape):
                found = self.rate((cell, [[0.0] * 3], bonds(cell), shape))
                self.assertAlmostEqual(found["rate_per_s"] / right, 1.0, delta=2.0e-3)
                self.assertGreater(found["n_qz_effective"], 1)
                self.assertAlmostEqual(found["cell_area_angstrom2"] / (shape[0] * shape[1]), area, delta=1.0e-9 * area)
        flat = [(0, 0, v * [1.0, 1.0, 0.0], j * np.eye(3)) for v in neighbours]
        field = self.FIELD * self.MOMENTS / np.linalg.norm(self.MOMENTS)
        layer = eq.LinearSpinWaveModel(1, flat, sublattice_positions=np.zeros((1, 3)), lattice_vectors=np.array(in_plane), eff_field_meV=field)
        self.assertGreater(abs(self.rate(layer, q_cutoff_factor=4.0)["rate_per_s"] / right - 1.0), 0.3)

    def test_layers_at_two_heights(self):
        """
        Two layers in each period, the sensor above and below the crystal. Its distance counts from the nearest layer, wherever the sites are. Negative
        control: for the sensor on the other side the rate is another one.
        """
        plane, across, places = np.eye(2).tolist(), [0.0, 0.0, 1.3], np.array([[0.0, 0.0, 0.0], [0.5, 0.5, -0.4]])
        layers = [(0, 0, -0.15), (1, 1, -0.1)]
        bonds = [(a, b, shift, j) for a, b, j in layers for shift in ((1, 0, 0), (0, 1, 0))] + [(0, 1, (0, 0, 0), -0.2), (1, 0, (0, 0, 1), -0.3)]
        cell, turn = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], across], np.array([1.0, -1.0, -1.0])  # by 180 degrees around x
        above = self.own(plane, across, places, bonds)
        turned = [(a, b, tuple(int(i) for i in turn * shift), j) for a, b, shift, j in bonds]
        below = self.own(plane, across, places * turn, turned, self.AXIS * turn, self.MOMENTS * turn)
        self.assertGreater(abs(above / below - 1.0), 0.05)
        for height in (0.0, 7.3):
            for side, right in ((1, above), (-1, below)):
                with self.subTest(height=height, side=side):
                    found = self.rate((cell, (places + [0.0, 0.0, height]).tolist(), bonds, (1, 1, 1)), surface_side=side)
                    self.assertAlmostEqual(found["rate_per_s"] / right, 1.0, delta=2.0e-3)

    def test_two_layers_built_by_hand(self):
        """Two layers with periods in the plane alone: the steps of the bonds between them can have a height or none, the sites have theirs."""
        plane, places = np.eye(2), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.2]])
        bonds = [(0, 0, (1, 0, 0), -0.15), (0, 0, (0, 1, 0), -0.15), (1, 1, (1, 0, 0), -0.1), (1, 1, (0, 1, 0), -0.1), (0, 1, (0, 0, 0), -0.2)]
        right = self.own(plane.tolist(), [0.0, 0.0, 50.0], places, bonds)
        field = self.FIELD * self.MOMENTS / np.linalg.norm(self.MOMENTS)
        for name, height in (("with a height", [-1.2]), ("without", [0.0]), ("two components", [])):
            with self.subTest(name):
                steps = [(a, b, [*shift[:2], *(height if a != b else [0.0] * len(height))], j * np.eye(3)) for a, b, shift, j in bonds]
                model = eq.LinearSpinWaveModel(2, steps, sublattice_positions=places, lattice_vectors=plane, eff_field_meV=field)
                self.assertAlmostEqual(self.rate(model)["rate_per_s"] / right, 1.0, delta=2.0e-3)

    def test_modes_without_energy(self):
        """
        Modes that have no energy in the whole plane (layers of a kagome antiferromagnet) give no finite rate: that is said, and not searched for a long
        time. Negative control: a ferromagnet without a field has such a mode at q = 0 alone. Its rate falls with the distance as an own integral does.
        """
        words = "have no energy for all wave vectors in the plane"
        s3, back = math.sqrt(3.0), [(0, 1, (0, 0, 0)), (1, 0, (1, 0, 0)), (0, 2, (0, 0, 0)), (2, 0, (0, 1, 0)), (1, 2, (0, 0, 0)), (2, 1, (-1, 1, 0))]
        cell, places = np.array([[1.0, 0.0, 0.0], [0.5, 0.5 * s3, 0.0], [0.0, 0.0, 1.2]]), np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.25 * s3, 0.0]])
        steps = [(a, b, shift @ cell + places[b] - places[a], np.eye(3)) for a, b, shift in back] + [(a, a, cell[2], -0.2 * np.eye(3)) for a in range(3)]
        layers = eq.LinearSpinWaveModel(3, steps, sublattice_positions=places, lattice_vectors=cell)
        moments = np.array([[math.cos(x), math.sin(x), 0.0] for x in 2.0 * math.pi / 3.0 * np.arange(3)])
        cube = eq.LinearSpinWaveModel(1, [(0, 0, v, -np.eye(3)) for v in np.eye(3)], sublattice_positions=np.zeros((1, 3)), lattice_vectors=np.eye(3))
        options = {"lattice_scale_angstrom": 4.0, "temperature_K": 20.0, "probe_omega_meV": 0.01, "sigma_magnon_meV": 0.1, "q_cutoff_factor": 7.0}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = resonance.evaluate_lswt_stray_field_t1_rate(layers, moments, 8.0, **options)
            near, far = (resonance.evaluate_lswt_stray_field_t1_rate(cube, [[0.0, 0.0, 1.0]], d, **options) for d in (100.0, 400.0))
        self.assertTrue(any(words in text for text in found["warnings"]), found["warnings"])
        few = 40
        self.assertLess(found["n_qz_effective"], few)
        own = []
        for d in (100.0, 400.0):  # the noise q^2 exp(-2 q d) of a layer, for a mean over the heights q_z of the lines of a ferromagnet
            q, angle = np.linspace(0.0, 7.0 / d, 141)[1:], (np.arange(8) + 0.5) * math.pi / 16.0
            x, y = (4.0 * q[:, None] * f(angle) for f in (np.cos, np.sin))
            plane = 2.0 - np.cos(x) - np.cos(y)
            along = math.pi * np.linspace(0.0, 1.0, 6001)[1:] ** 3  # denser near q_z = 0
            energy = plane[..., None] + 1.0 - np.cos(along)
            lines = np.exp(-0.5 * ((0.01 - energy) / 0.1) ** 2) + (np.exp(-0.5 * ((0.01 - energy) / 0.1) ** 2) + np.exp(-0.5 * ((0.01 + energy) / 0.1) ** 2)) / np.expm1(energy / (KB * 20.0))
            mean = np.mean(np.sum(0.5 * (lines[..., 1:] + lines[..., :-1]) * np.diff(along), axis=-1), axis=1)
            own.append(float(np.sum(q**3 * np.exp(-2.0 * q * d) * mean)) * (q[1] - q[0]))
        self.assertAlmostEqual(far["rate_per_s"] / near["rate_per_s"] / (own[1] / own[0]), 1.0, delta=2.0e-2)
        self.assertFalse(any(words in text for text in (*near["warnings"], *far["warnings"])))

    def test_antiferromagnet(self):
        """
        Many wave vectors at once give the modes that `LinearSpinWaveModel.solve_spectrum` finds one by one: sublattices that differ in height by almost
        nothing have the rate of a flat layer. Negative control: a lower sublattice counts less. Modes that are not stable are told.
        """
        up = np.array([0.0, 0.0, 1.0])
        bonds = [(0, 1, np.array(d), np.diag([1.0, 1.0, 1.2])) for d in ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0])]

        def found(height, states=(up, -up)):
            places = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, -height]])
            cell = np.array([[1.0, 1.0], [1.0, -1.0]])
            steps = [(u, v, d - [0.0, 0.0, height], j) for u, v, d, j in bonds]
            model = eq.LinearSpinWaveModel(2, steps, sublattice_positions=places, lattice_vectors=cell, g_tensors=np.array([np.diag([2.0, 2.1, 2.2]), 1.9 * np.eye(3)]))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                options = {**self.OPTIONS, "probe_omega_meV": 1.2, "q_cutoff_factor": 4.0}
                return resonance.evaluate_lswt_stray_field_t1_rate(model, np.array(states), self.DISTANCE, nv_axis=self.AXIS, **options)

        flat = found(0.0)
        self.assertAlmostEqual(found(1.0e-7)["rate_per_s"] / flat["rate_per_s"], 1.0, delta=1.0e-5)
        self.assertGreater(abs(found(0.3)["rate_per_s"] / flat["rate_per_s"] - 1.0), 0.05)
        for height in (0.0, 0.3):
            wrong = found(height, (up, up))
            self.assertFalse(wrong["dynamically_stable"])
            self.assertTrue(any("instability" in w for w in wrong["warnings"]), wrong["warnings"])

    def test_crystals_without_a_layer(self):
        """A layer needs two periods in the plane under the sensor, and a crystal the period across it."""
        bond = [(0, 0, np.array(d, dtype=float), -np.eye(3)) for d in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]
        for periods, text in (
            (np.eye(3)[:2], "lead across its plane"), ([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]], "no two periods in the plane"),
            ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.3], [0.0, 0.2, math.sqrt(2.0)]], "does not repeat itself in the plane"),
        ):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                self.rate(eq.LinearSpinWaveModel(1, bond, sublattice_positions=np.zeros((1, 3)), lattice_vectors=np.array(periods), eff_field_meV=self.MOMENTS))


class TestLattices(unittest.TestCase):
    """The ends and the periods of a cluster."""

    def test_periods_join_the_bonds(self):
        """With the periods every bond of a model is as short as one between neighbours; without them some are not, if the model has periods."""
        rows = [("heisenberg_xyz_chain", {"n_sites": 6, "J": 1.0, "boundary": b}) for b in ("open", "periodic")]
        rows += [("spin1_haldane_chain", {"n_sites": 4, "boundary": "periodic"}), ("hyperhoneycomb_3d", {"l1": 2, "l2": 2, "l3": 2})]
        for family in ("jkgamma_j3", "kitaev_heisenberg", "kitaev_honeycomb", "triangular_2d", "kagome_2d", "shastry_sutherland_2d"):
            rows += [(family, {"l1": 3, "l2": 2, "bc_x": x, "bc_y": y}) for x in ("open", "periodic") for y in ("open", "periodic")]
        rows += [("triangular_2d", {"cluster_preset": name}) for name in ("bernu_12", "tilted_21")]
        rows += [("kagome_2d", {"cluster_preset": name}) for name in ("kagome_36", "pw_36")]
        rows += [("tj_lattice", {"l1": 3, "l2": 2, "l3": 2, "bc_x": x, "bc_y": y, "n_elec": 4}) for x in ("open", "periodic") for y in ("open", "periodic")]
        rows += [("tj_lattice", {"l1": 3, "l2": 2, "l3": 2, "bc_x": "periodic", "n_elec": 4, "vacancy_sites": (1, 6)})]
        for family, options in rows:
            with self.subTest(family=family, **options):
                spec = SpinModelSpec(family, **options)
                hamiltonian = thermo_dynamics._extract_purification_hamiltonian(spec, energy_scale_meV=1.0, compress_mpo=False)
                positions, wave_vectors, _ = thermo_dynamics._extract_lattice_geometry(spec, hamiltonian.num_sites)
                lattice = thermo_dynamics._lattice_of(spec, hamiltonian.num_sites, positions.shape[1])
                self.assertEqual(lattice.sites, hamiltonian.num_sites + len(options.get("vacancy_sites", ())))
                pairs = [b[:2] for b in spec.to_tj_model().hop_bonds] if family == "tj_lattice" else hamiltonian.two_site_ops_meV
                steps = np.array([positions[j] - positions[i] for i, j in pairs])
                images = np.zeros((1, positions.shape[1]))
                for v in lattice.periods:
                    images = (images[:, None] + np.array([-1.0, 0.0, 1.0])[None, :, None] * v).reshape(-1, len(v))
                longest = float(np.max(np.min(np.linalg.norm(steps[:, None] + images[None], axis=2), axis=1)))
                self.assertLess(longest, 1.5)  # the distance of neighbours is 1, the diagonal of a square 1.41
                if lattice.periods and all(np.linalg.norm(v) > 2.5 for v in lattice.periods):
                    self.assertGreater(float(np.max(np.linalg.norm(steps, axis=1))), longest + 0.4)
                turns = np.reshape([wave_vectors @ v / (2.0 * math.pi) for v in lattice.periods], -1)
                np.testing.assert_allclose(turns, np.round(turns), atol=1.0e-9)  # the default wave vectors fit the periods

    def test_crystal_graph(self):
        """The supercells of `CrystalSpinGraph.from_unit_cell` state which of their ends are joined, and by which vector."""
        cells = np.array([[1.0, 0.0], [0.3, 1.1]])
        bonds = [(0, 0, (1, 0), 1.0), (0, 0, (0, 1), 0.6)]
        for boundary, periods in (("periodic", [3.0 * cells[0], 2.0 * cells[1]]), (("open", "periodic"), [2.0 * cells[1]]), ("open", [])):
            with self.subTest(boundary=boundary):
                spec = eq.CrystalSpinGraph.from_unit_cell(cells, [[0.0, 0.0]], bonds, shape=(3, 2), bc=boundary).to_spec()
                lattice = thermo_dynamics._lattice_of(spec, 6, 2)
                np.testing.assert_allclose(np.reshape(lattice.periods, (-1, 2)), np.reshape(periods, (-1, 2)), atol=1.0e-12)
                self.assertEqual(lattice.remark, "")

    def test_translations(self):
        """The translations of the hyperhoneycomb lattice bring every bond to one of its kind, and the source sites of a run to all sites."""
        for shape in ((2, 2, 2), (3, 2, 2)):
            with self.subTest(shape=shape):
                model, count = KitaevHyperhoneycomb3D(*shape), 4 * math.prod(shape)
                spec = SpinModelSpec("hyperhoneycomb_3d", l1=shape[0], l2=shape[1], l3=shape[2])
                positions, _, sources = thermo_dynamics._extract_lattice_geometry(spec, count)
                copies = resonance._copies_by_translation(positions, thermo_dynamics._lattice_of(spec, count, 3).periods)
                self.assertEqual(len(copies), math.prod(shape))
                self.assertEqual(sorted(copies[:, list(sources)].ravel()), list(range(count)))
                bonds = {(frozenset(b[:2]), b[2]) for b in model.bonds}
                for copy in copies:
                    self.assertEqual({(frozenset(int(copy[i]) for i in pair), kind) for pair, kind in bonds}, bonds)

    def test_area_of_a_site(self):
        """
        The area for each site of pieces of lattices, in any unit, turned, with three decimals or with two layers, against that of their cell. Pieces
        that do not show a lattice give none. Negative control: for the area of the default wave vectors all of them would have the area 1.
        """

        def piece(a, b, basis=((0.0, 0.0),), shape=(3, 2)):
            return np.array([m * np.array(a) + n * np.array(b) + np.array(x) for m in range(shape[0]) for n in range(shape[1]) for x in basis])

        triangular, honeycomb = ((1.0, 0.0), (0.5, 0.5 * S3)), ((S3, 0.0), (0.5 * S3, 1.5))
        kagome, angle = ((0.0, 0.0), (0.5, 0.0), (0.25, 0.25 * S3)), 0.3
        turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        flat = (  # analytic: the area of the cell divided by its sites
            ("square", piece((1.0, 0.0), (0.0, 1.0)), 1.0),
            ("four sites", piece((1.0, 0.0), (0.0, 1.0), shape=(2, 2)), 1.0),
            ("rectangular", piece((1.0, 0.0), (0.0, 2.0)), 2.0),
            ("pairs", piece((2.0, 0.0), (0.0, 1.0), ((0.0, 0.0), (0.8, 0.0))), 1.0),
            ("triangular", piece(*triangular), 0.5 * S3),
            ("honeycomb", piece(*honeycomb, ((0.0, 0.0), (0.0, 1.0)), (2, 2)), 0.75 * S3),
            ("kagome", piece(*triangular, kagome, (2, 2)), S3 / 6.0),
            ("row", piece((1.3, 0.0), (0.0, 1.0), shape=(5, 1)), 1.69),
            ("row of pairs", piece((2.0, 0.0), (0.0, 1.0), ((0.0, 0.0), (0.8, 0.0)), (3, 1)), 1.0),
            ("row without an order", np.array([[0.0, 0.0], [1.0, 0.0], [2.3, 0.0], [2.9, 0.0], [4.4, 0.0]]), 1.21),
        )
        for name, sites, area in flat:
            with self.subTest(name):
                pieces = (sites, np.round(3.8 * sites @ turn.T, 3), sites[::-1], np.repeat(sites, 2, axis=0))  # the last one: two spins at each place
                found = [resonance._area_from_the_positions(x) for x in pieces]
                np.testing.assert_allclose(found, [area, 3.8**2 * area, area, area / 2.0], rtol=2.0e-3)
        layers = np.array([[x + 0.5 * z, y + 0.5 * z, 0.6 * z] for z in range(2) for x in range(3) for y in range(2)])
        self.assertAlmostEqual(resonance._area_from_the_positions(layers), 0.5, places=9)
        terrace = layers[(layers[:, 2] == 0.0) | (layers[:, 0] < 2.0)]  # 6 sites below 4
        self.assertAlmostEqual(resonance._area_from_the_positions(terrace - 0.5 * np.sign(terrace[:, 2:])), 0.6, places=9)
        upright, without_order = layers[layers[:, 1] == 0.0], np.array([[0.0, 0.0], [1.0, 0.1], [0.3, 1.2], [2.1, 1.0], [1.6, 2.4]])
        for name, sites in (("upright", np.concatenate([upright, upright + [0.0, 0.0, 0.6]])), ("without an order", without_order)):
            self.assertIsNone(resonance._area_from_the_positions(sites), name)
        # A t-J lattice from a list of hoppings: a removed site has its place and its area.
        square = 3.0 * piece((1.0, 0.0), (0.0, 1.0))
        hops = {"custom_hoppings": [(0, 1, 1.0), (1, 3, 1.0), (2, 3, 1.0), (0, 2, 1.0), (2, 4, 1.0), (3, 5, 1.0), (4, 5, 1.0)]}
        for gone in ((), (2,)):
            spec = SpinModelSpec("tj_lattice", n_sites=6, site_positions=square.tolist(), vacancy_sites=gone, **hops)
            left, model = [i for i in range(6) if i not in gone], spec.to_tj_model()
            self.assertEqual(model.lattice.n_sites, len(left))  # its own results are those of the sites that are left
            for source in (spec, model, model.permuted_sites(range(len(left))[::-1])):
                lattice = thermo_dynamics._lattice_of(source, len(left), 3)
                self.assertEqual(lattice.sites, 6)
                self.assertAlmostEqual(resonance._area_of_a_site(lattice, square[left], np.zeros((1, 2)), 2.0), 36.0, places=9)
        pairs, places = [(i, i + 1, 1.0) for i in range(5)], [[2.0 * (i // 2) + 0.8 * (i % 2)] for i in range(6)]
        for bonds, joined in ((pairs, False), (pairs + [(5, 0, 1.0)], True)):  # also spins, with and without free ends
            spec = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=bonds, site_positions=places, vacancy_sites=[1])
            lattice = thermo_dynamics._lattice_of(spec, 5, 1)
            self.assertEqual("its periods are not known" in lattice.remark, joined)
            self.assertAlmostEqual(resonance._area_of_a_site(lattice, np.array(places[:1] + places[2:]), np.zeros((1, 1)), 2.0), 4.0, places=9)
        # Cells of crystals. In the small fcc crystal no bond is as long as the cluster, but equal bonds have two lengths.
        cells = list(np.ndindex(2, 2, 2))
        fcc, cube = np.array(cells) @ (0.5 * (1.0 - np.eye(3))), np.array(cells, dtype=float)
        pairs = [(i, j, np.subtract(cells[i], cells[j])) for i in range(8) for j in range(i)]
        around = [(i, j, 1.0) for i, j, step in pairs if np.sum(np.abs(step)) < 3]  # analytic: every site has the six others around it, each of them twice
        near = [(i, j, 1.0) for i, j, _ in around if np.linalg.norm(fcc[i] - fcc[j]) < 0.8]
        edges = [(i, j, 1.0) for i, j, step in pairs if np.sum(np.abs(step)) == 1]
        for name, sites, bonds, joined in (("fcc", fcc, around, True), ("fcc with free ends", fcc, near, False), ("cube", cube, edges, False)):
            spec = SpinModelSpec("custom_spin_lattice", n_sites=8, custom_bonds=bonds, site_positions=sites.tolist())
            self.assertEqual("its periods are not known" in thermo_dynamics._lattice_of(spec, 8, 3).remark, joined, name)
        # A ring without an order, whose length is known, with one and with two columns
        uneven, line = np.array([0.0, 1.0, 2.3, 2.9]), np.array([0.6, 0.8])
        for columns in (np.ones(1), line, np.array([0.6, 0.8, 0.0])):
            known = thermo_dynamics._Lattice(4, (4.4 * columns,), (True,))
            self.assertAlmostEqual(resonance._area_of_a_site(known, np.outer(uneven, columns), np.zeros((1, len(columns))), 2.0), 4.84, places=9)
        for spins in ((2, 2, 2, 2), (1, 2, 1, 2)):  # definition: every place has the same area, which its spins share
            several = np.repeat(uneven, spins)[:, None]
            known = thermo_dynamics._Lattice(len(several), (4.4 * np.ones(1),), (True,))._replace(positions=several)
            self.assertAlmostEqual(resonance._area_of_a_site(known, several, np.zeros((1, 1)), 2.0), 4.84 * 4 / len(several), places=9)
        ladder = thermo_dynamics._Lattice(8, np.array([[4.0, 0.0]]), (True,))  # one period, but two rows
        self.assertAlmostEqual(resonance._area_of_a_site(ladder, piece((1.0, 0.0), (0.0, 1.5), shape=(4, 2)), np.zeros((1, 2)), 2.0), 6.0, places=9)
        # A corner of a square lattice: the distances of neighbours and the default wave vectors, which hold nine zones for positions in angstrom.
        corner, mesh = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, 2.0]]), 0.5 * math.pi * piece((1.0, 0.0), (0.0, 1.0), shape=(4, 4))
        for unit in (1.0, 3.0):
            self.assertAlmostEqual(resonance._area_of_a_site(thermo_dynamics._Lattice(5), unit * corner, mesh, 2.0), 4.0 * unit**2, places=9)
        with self.assertRaisesRegex(ValueError, "pass explicit site_area_angstrom2"):
            resonance._area_of_a_site(thermo_dynamics._Lattice(5), corner * [1.0, 2.3], mesh, 2.0)

    def test_three_sites_in_a_row(self):
        """The first and the last of three sites have a coupling of their own if it is weaker than the others, else they close a ring."""
        for strength, periods in ((1.0, [3.0]), (-1.0, [3.0]), (0.7, []), (-0.7, [])):
            with self.subTest(strength=strength):
                bonds = [(0, 1, 1.0), (1, 2, 1.0), (0, 2, strength)]
                spec = SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=bonds, site_positions=[[0.0], [1.0], [2.0]])
                lattice = thermo_dynamics._lattice_of(spec, 3, 1)
                np.testing.assert_allclose(np.ravel(lattice.periods), periods, atol=1.0e-12)
                self.assertEqual(lattice.remark, "")

    def test_one_row(self):
        """A single row of two t-J layers does not repeat itself across, also with the default periodic boundary there: no bond joins its images."""
        for boundary, count in (("open", 0), ("periodic", 1)):
            spec = SpinModelSpec("tj_lattice", l1=3, l2=1, l3=2, bc_x=boundary, n_elec=3)
            self.assertEqual(spec.bc_y, "periodic")
            positions = thermo_dynamics._extract_lattice_geometry(spec, 6)[0]
            self.assertEqual(positions.shape, (6, 3))
            self.assertEqual(len(thermo_dynamics._lattice_of(spec, 6, 3).periods), count)


class TestRefusedInputs(unittest.TestCase):
    """Inputs of the bridge and of the hyperfine couplings that were taken as others, or dropped, without a word."""

    def setUp(self):
        self.spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=1.0, boundary="periodic")

    def test_lengths_and_directions(self):
        run = solve(self.spec, 10.0)
        cold = SimpleNamespace(q_vectors=run.q_vectors, omegas_meV=run.omegas_meV, sqw_tensor=run.sqw_tensor[0])  # of the ground state
        with self.assertRaisesRegex(ValueError, "need a result at finite temperature"):
            bridge(cold, 5.0, (0.0, 0.0, 1.0), 3.0)
        for text, distance, axis, side in (
            ("standoff_distance_angstrom must be positive", 0.0, (0.0, 0.0, 1.0), 3.0),
            ("standoff_distance_angstrom must be positive", math.nan, (0.0, 0.0, 1.0), 3.0),
            ("lattice_constant_angstrom must be positive", 5.0, (0.0, 0.0, 1.0), -3.0),
            ("lattice_constant_angstrom must be positive", 5.0, (0.0, 0.0, 1.0), math.inf),
            ("nv_axis must be a direction", 5.0, (0.0, 0.0, 0.0), 3.0),
        ):
            with self.subTest(text, distance=distance, side=side), self.assertRaisesRegex(ValueError, text):
                bridge(run, distance, axis, side)
        # An area of zero, a negative one and one that is no number were taken as 1e-10 square angstrom.
        layer = (np.array([[0.1, 0.0]]), np.ones(1), 10.0)
        for area in (0.0, -9.0, math.nan, math.inf):
            for call in (
                lambda x: bridge(run, 5.0, (0.0, 0.0, 1.0), 3.0, site_area_angstrom2=x),
                lambda x: resonance.nv_stray_field_t1_rate(*layer, site_area_angstrom2=x),
                lambda x: resonance.stray_field_singlet_triplet_gradient_rate(*layer, site_area_angstrom2=x),
            ):
                with self.subTest(area=area), self.assertRaisesRegex(ValueError, "site_area_angstrom2 must be positive"):
                    call(area)
            with self.subTest(area_of_a_wave_vector=area), self.assertRaisesRegex(ValueError, "dq_area_inv_angstrom2 must be positive"):
                resonance.nv_stray_field_t1_rate(*layer, dq_area_inv_angstrom2=area)
        with self.assertRaisesRegex(ValueError, "an older version has saved it"):
            bridge(dataclasses.replace(run, _lattice=None), 5.0, (0.0, 0.0, 1.0), 3.0)
        with self.assertRaisesRegex(ValueError, "nv_axis must be a direction"):
            resonance.nv_stray_field_t1_rate(np.array([[0.1, 0.0]]), np.ones(1), 10.0, nv_axis=(0.0, 0.0, 0.0), site_area_angstrom2=9.0)
        # Lengths below 0.5 angstrom are those that are given: the rate of independent moments on a fine mesh goes like 1 / (area distance^4).
        first, second = (bridge(run, 20.0 * x, (0.0, 0.0, 1.0), 4.0 * x)[0] for x in (1.0, 0.1))
        self.assertAlmostEqual(second / first, 1.0e6, delta=1.0)

    def test_periods_of_a_given_lattice(self):
        """
        Periods that cannot be those of the cluster are refused, by the finite-temperature runs and by the spin waves. Those that leave the bonds
        between its ends long, or bring sites side by side, are told. An empty list says that the ends are free.
        """
        places = np.array([[float(i), float(j)] for i in range(3) for j in range(2)])
        torus = [(2 * i + j, 2 * ((i + 1) % 3) + j, 1.0) for i in range(3) for j in range(2)] + [(2 * i, 2 * i + 1, 0.8) for i in range(3)]
        four = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (0, 2, 0.6), (1, 3, 0.6), (0, 3, 0.6)]
        pairs, row = [(0, 1, 1.0), (1, 2, 0.5), (2, 3, 1.0), (3, 0, 0.5)], np.arange(4.0)[:, None]

        def lattice(bonds, sites, periods):
            notes = {} if periods is None else {"periodic_vectors": periods}
            return SpinModelSpec("custom_spin_lattice", n_sites=len(sites), custom_bonds=bonds, site_positions=sites.tolist(), metadata=notes)

        for text, periods in (
            ("two sites of the cluster have the same place", [[2.0, 0.0], [0.0, 2.0]]),
            ("must be independent vectors", [[3.0, 0.0], [0.0, 0.0]]),
            ("must be independent vectors", [3.0, 2.0]),
            ("must be independent vectors", [[3.0, 0.0], [0.0, math.nan]]),
            ("has components that the site positions", [[3.0, 0.0, 0.5], [0.0, 2.0, 0.0]]),
        ):
            with self.subTest(text, periods=periods):
                with self.assertRaisesRegex(ValueError, text):
                    solve(lattice(torus, places, periods), 10.0)
                with self.assertRaisesRegex(ValueError, text):
                    eq.LinearSpinWaveModel.from_spec(lattice(torus, places, periods))
        right = [[3.0, 0.0], [0.0, 2.0]]
        for text, sites, bonds, periods, count in (  # also the number of periods found
            ("", places, torus, right, 2),
            ("", places, torus, [[3.0, 0.0], [3.0, 2.0]], 2),
            ("2 of its bonds are as long as the cluster", places, torus, [[9.0, 0.0], [0.0, 6.0]], 2),
            ("copies of its sites are only 0.1 apart, those in the cluster at least 3.9", 3.9 * places, torus, right, 2),
            ("its periods are not known", places, torus, None, 0),
            ("", places, torus, [], 0),
            ("which is taken as a ring, although this bond is weaker than all others", row, four, None, 1),
            ("", row, four, [], 0),
            ("", row, pairs, None, 1),
        ):
            with self.subTest(periods=periods, sites=len(sites), expected=text):
                found = thermo_dynamics._lattice_of(lattice(bonds, sites, periods), len(sites), sites.shape[1])
                self.assertEqual(len(found.periods), count)
                self.assertEqual(found.remark == "", text == "", found.remark)
                self.assertIn(text, found.remark)
        run = solve(lattice(four, row, None), 10.0)
        self.assertEqual(sum("is taken as a ring" in text for text in bridge(run, 5.0, (0.0, 0.0, 1.0), 3.0)[2]), 1)
        self.assertEqual(len(eq.LinearSpinWaveModel.from_spec(lattice(torus, places, right)).lattice_vectors), 2)

    def test_displacements_of_another_dimension(self):
        """The displacement of a hyperfine bond has as many columns as the wave vectors."""
        run = solve(self.spec, 10.0)
        for columns, bonds in ((2, [((0.0, 0.0), 1.0)]), (3, [((0.0,), 1.0), ((1.0, 0.0, 0.0), 0.5)])):
            with self.subTest(columns=columns), self.assertRaisesRegex(ValueError, f"Hyperfine bond displacement dim {columns} != q_vectors spatial dim 1"):
                run.compute_nmr_t1("63Cu", hyperfine_bonds=bonds)

    def test_electron_models_in_the_sum_over_levels(self):
        """A t-J model, as a specification or as an object, is refused by the exact method with the name of the one that has it (an AttributeError)."""
        spec = SpinModelSpec("tj_lattice", l1=4, l2=1, n_elec=3)
        for source in (spec, spec.to_tj_model()):
            with self.assertRaisesRegex(ValueError, "no t-J models.*barthel_tfd"):
                solve(source, 20.0)

    def test_two_kinds_of_hyperfine_couplings(self):
        """`hyperfine_T_per_muB` beside `hyperfine_bonds` was dropped without a word."""
        both = {"hyperfine_bonds": [((0.0,), 1.0), ((1.0,), 0.5)], "hyperfine_T_per_muB": 2.0}
        run, given = solve(self.spec, 10.0), {"nmr_isotope": "63Cu", **both}
        for route in (eq.run_finite_t_spin_dynamics, eq.exact_lehmann_dynamical_spin_correlations, eq.run_tpq_dynamical_correlations):
            with self.subTest(route.__name__), self.assertRaisesRegex(ValueError, "hyperfine_bonds or hyperfine_T_per_muB, not both"):
                route(self.spec, [10.0], **given)
        with self.assertRaisesRegex(ValueError, "not both"):
            SymmetryReducedSolver(self.spec).solve_dynamical_correlations([10.0], **given)
        with self.assertRaisesRegex(ValueError, "not both"):
            run.compute_nmr_t1("63Cu", **both)
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        ions = eq.LocalMultipletExpansion(ion, d_keep=2, num_sites=2, bonds=[(0, 1, "near")], bond_exchange_ops_meV={"near": 0.1 * np.eye(4)})
        for dynamics in (False, True):
            with self.subTest(ions=True, dynamics=dynamics), self.assertRaisesRegex(ValueError, "not both"):
                ions.solve([10.0], compute_dynamics=dynamics, **given)
        with self.assertRaisesRegex(ValueError, "compute_dynamics=True"):  # a result of the ions without their dynamics: it was an error of NumPy
            bridge(ions.solve([10.0]), 6.0, (0.0, 0.0, 1.0), 3.0)
        # In the material pipeline the one of the NMR settings belongs to the static field, and beside bonds only to it.
        choose = downfolding._couplings_of_a_relaxing_nucleus
        self.assertEqual(choose({}, both), {"hyperfine_bonds": both["hyperfine_bonds"], "hyperfine_T_per_muB": None})
        self.assertEqual(choose({}, {"hyperfine_T_per_muB": 2.0}), {"hyperfine_bonds": None, "hyperfine_T_per_muB": 2.0})
        self.assertEqual(choose({"hyperfine_T_per_muB": 3.0}, both), {"hyperfine_bonds": both["hyperfine_bonds"], "hyperfine_T_per_muB": 3.0})


if __name__ == "__main__":
    unittest.main()
