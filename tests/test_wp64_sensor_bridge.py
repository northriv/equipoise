"""Regression tests for the WP64 findings on the field of the moments of a layer at a defect sensor, and at nuclei that feel several sites.

* `evaluate_defect_relaxometry_and_nmr_bridge` took the spins of Kitaev layers on the axes of the layer (they are on the cubic axes), S(q + G) of
  honeycomb and kagome layers as S(q), and free ends as if wave vectors between those of the cluster belonged to a longer lattice. The rate of the
  sensor was wrong by factors of 0.6 to 1.7, and far above open clusters by up to 250 (also in main).
* 1 / T1 of a nucleus that feels several sites of a honeycomb cluster with one open direction took the other lattice vector as its period, and
  that of a nucleus between ions was a mean over wave vectors that do not fit the ring of ions (also in main).
* `compute_ins_unpolarized_cross_section` and `evaluate_lswt_stray_field_t1_rate` took the spins of Kitaev models on the axes of the layer.

Independent references: the levels of `exact_reference.SpinCluster`, and sums over the dipole fields of its moments in real space.
"""

from __future__ import annotations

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
from equipoise.lab import HAS_CPP  # noqa: E402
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
    1 / T1 [1/s] for a field along z: the mean over the `places` of a nucleus, each a list of `(site, A)` with a scalar coupling [T / mu_B] to the
    moment of a site. `moments_in_time` is that of `rate_of_a_sensor`, in the axes of the field.
    """
    rate = 0.0
    for place in places:
        for i, a_i in place:
            for j, a_j in place:
                rate += a_i * a_j * sum(np.real(moments_in_time[3 * i + c, 3 * j + c]) for c in (0, 1)) / len(places)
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
        rows = (  # positions, bonds, what the specification says of the periods, and the periods
            ("ring of equal distances", wide, ring, {}, [[7.8, 0.0]]),
            ("open chain of pairs", uneven, dimers, {}, []),
            ("open chain with a coupling of all pairs", [[float(i)] for i in range(6)], far, {}, []),
            ("ring of pairs", uneven, around, {"metadata": {"periodic_vectors": [[6.0]]}}, [[6.0, 0.0]]),
        )
        for name, sites, bonds, more, periods in rows:
            with self.subTest(name):
                run = solve(SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=bonds, site_positions=sites, **more), temperature)
                cluster = ref.SpinCluster(6, [pair(*b) for b in bonds])
                own, other = self.own(run, cluster, sites, 6.0, distance, axis, temperature, periods, [] if periods else [[6.0, 0.0]])
                found, _, told = bridge(run, distance, axis, self.SIDE)
                self.assertAlmostEqual(found / own, 1.0, delta=2.0e-3)
                self.assertGreater(abs(other / own - 1.0), 0.05)  # negative control
                self.assertFalse(any("periods are not known" in text for text in told), told)
        # The ends of the last one are free if its periods are not given (this is told), or for given wave vectors that do not fit them. One with
        # three decimals fits. A complete mesh of wave vectors also gives the period, if it makes the bond between the ends one like the others.
        free = self.own(run, cluster, sites, 6.0, distance, axis, temperature, [])[0]
        given = dict(n_sites=6, custom_bonds=bonds, site_positions=sites)
        unknown = solve(SpinModelSpec("custom_spin_lattice", **given), temperature)
        between, rounded = (solve(SpinModelSpec("custom_spin_lattice", **given, **more), temperature, q_vectors=[[q]]) for q in (0.3, 1.047))
        meshes = ([[2.0 * math.pi * k / n] for k in range(n)] for n in (6, 7))
        right, wrong = (solve(SpinModelSpec("custom_spin_lattice", **given), temperature, q_vectors=mesh) for mesh in meshes)
        for source, expected, count in ((unknown, free, 1), (between, free, 0), (rounded, own, 0), (right, own, 0), (wrong, free, 1)):
            found, _, told = bridge(source, distance, axis, self.SIDE)
            self.assertAlmostEqual(found / expected, 1.0, delta=2.0e-3)
            self.assertEqual(sum("periods are not known" in text for text in told), count, told)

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
        given = (4.0, distance, axis, temperature, [])
        self.assertAlmostEqual(found / self.own(run, cluster, sites, *given)[0], 1.0, delta=2.0e-3)
        self.assertGreater(abs(found / self.own(run, cluster, sites * [1.0, 1.0, 0.0], *given)[0] - 1.0), 0.1)
        with self.assertRaisesRegex(ValueError, "several layers, and its area is not known. Pass explicit site_area_angstrom2"):
            bridge(run, distance, axis, self.SIDE)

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

    def test_ions(self):
        """
        Rows and rings of ions, from their levels: a nucleus between two of them, and the field at a sensor. Negative control: the same nucleus
        with one ion more at the free end of a row, or one less where a ring closes.
        """
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        exchange, temperature, eta, side = np.diag([0.5, 0.3, 0.4]), 10.0, 0.3, 3.0
        spins = ref.spin_matrices(1)
        pair = sum(exchange[a, a] * np.kron(spins[a], spins[a]) for a in range(3))
        between = [((-0.5,), 1.0), ((0.5,), 0.6)]
        for n, ring in ((4, False), (4, True), (5, True)):
            with self.subTest(ions=n, ring=ring):
                bonds = [(i, (i + 1) % n) for i in range(n if ring else n - 1)]
                given = {"d_keep": 2, "num_sites": n, "bonds": [(*b, "near") for b in bonds], "bond_exchange_ops_meV": {"near": pair}}
                lattice = eq.LocalMultipletExpansion(ion, **given)
                moment = np.array([[np.trace(m @ x) * 2.0 for x in spins] for m in lattice.moment_ops_keep_muB])  # of a doublet: m = moment . s
                cluster = ref.SpinCluster(n, [(*b, exchange) for b in bonds])
                moments = [sum(moment[a, b] * cluster.spin(j, b) for b in range(3)) for j in range(n) for a in range(3)]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    options = {"compute_dynamics": True, "nmr_isotope": "63Cu", "hyperfine_bonds": between, "eta_broadening_meV": eta}
                    run = lattice.solve([temperature], method="exact_lehmann", **options)
                slow, fast = (correlations(cluster.eigh(), moments, temperature, 10.0 / eta, eta, w) for w in (0.0, SENSOR_MEV))
                places = [[(i, 1.0), (j, 0.6)] for i, j in bonds]
                own = rate_of_a_nucleus(places, slow)
                wrong = rate_of_a_nucleus(places[:-1] + [places[-1][:1]] if ring else places + [[(n - 1, 1.0)]], slow)
                self.assertAlmostEqual(run.nmr_inv_t1_s_inv[0] / own, 1.0, delta=1.0e-6)
                self.assertGreater(abs(wrong / own - 1.0), 0.02)
                sensor, nucleus, _ = bridge(run, 6.0, (0.0, 0.2, 1.0), side, hyperfine_bonds=between)
                self.assertAlmostEqual(nucleus / own, 1.0, delta=1.0e-6)
                sites = side * np.array([[float(j), 0.0, 0.0] for j in range(n)])
                noise = field_noise(sites, 6.0, (0.0, 0.2, 1.0), [np.array([n * side, 0.0])] if ring else [])
                self.assertAlmostEqual(sensor / rate_of_a_sensor(noise, n * side**2, fast), 1.0, delta=2.0e-3)
        far = {"compute_dynamics": True, "nmr_isotope": "63Cu", "hyperfine_bonds": [((0.0,), 1.0), ((9.3,), 1.0)]}
        with self.assertRaisesRegex(ValueError, "No place in this lattice has an ion at the end of each of the hyperfine_bonds"):
            lattice.solve([temperature], method="exact_lehmann", **far)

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
                self.assertFalse(lattice.joined_ends)

    def test_three_sites_in_a_row(self):
        """The first and the last of three sites have a coupling of their own if it is weaker than the others, else they close a ring."""
        for strength, periods in ((1.0, [3.0]), (-1.0, [3.0]), (0.7, []), (-0.7, [])):
            with self.subTest(strength=strength):
                bonds = [(0, 1, 1.0), (1, 2, 1.0), (0, 2, strength)]
                spec = SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=bonds, site_positions=[[0.0], [1.0], [2.0]])
                lattice = thermo_dynamics._lattice_of(spec, 3, 1)
                np.testing.assert_allclose(np.ravel(lattice.periods), periods, atol=1.0e-12)
                self.assertFalse(lattice.joined_ends)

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
        with self.assertRaisesRegex(ValueError, "nv_axis must be a direction"):
            resonance.nv_stray_field_t1_rate(np.array([[0.1, 0.0]]), np.ones(1), 10.0, nv_axis=(0.0, 0.0, 0.0), site_area_angstrom2=9.0)
        # Lengths below 0.5 angstrom are those that are given: the rate of independent moments on a fine mesh goes like 1 / (area distance^4).
        first, second = (bridge(run, 20.0 * x, (0.0, 0.0, 1.0), 4.0 * x)[0] for x in (1.0, 0.1))
        self.assertAlmostEqual(second / first, 1.0e6, delta=1.0)

    def test_displacements_of_another_dimension(self):
        """The displacement of a hyperfine bond has as many columns as the wave vectors."""
        run = solve(self.spec, 10.0)
        for columns, bonds in ((2, [((0.0, 0.0), 1.0)]), (3, [((0.0,), 1.0), ((1.0, 0.0, 0.0), 0.5)])):
            with self.subTest(columns=columns), self.assertRaisesRegex(ValueError, f"Hyperfine bond displacement dim {columns} != q_vectors spatial dim 1"):
                run.compute_nmr_t1("63Cu", hyperfine_bonds=bonds)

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
        # In the material pipeline the one of the NMR settings belongs to the static field, and beside bonds only to it.
        choose = downfolding._couplings_of_a_relaxing_nucleus
        self.assertEqual(choose({}, both), {"hyperfine_bonds": both["hyperfine_bonds"], "hyperfine_T_per_muB": None})
        self.assertEqual(choose({}, {"hyperfine_T_per_muB": 2.0}), {"hyperfine_bonds": None, "hyperfine_T_per_muB": 2.0})
        self.assertEqual(choose({"hyperfine_T_per_muB": 3.0}, both), {"hyperfine_bonds": both["hyperfine_bonds"], "hyperfine_T_per_muB": 3.0})


if __name__ == "__main__":
    unittest.main()
