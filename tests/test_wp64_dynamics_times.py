"""Regression tests for the WP64 finding on the time grid of the finite-temperature dynamics (in main before, too).

The default step of 0.08 meV^-1 tells a frequency w only up to pi / 0.08 = 39 meV from w - 2 pi / 0.08, and the default window of 8 meV^-1 is
hundreds of times 1 / J for couplings J of tens of meV: from about J = 3 to 10 meV on, the spectra were wrong without a warning (40 meV: by 80 %
of the maximum). For couplings well below 1 meV the same window gives a broadening larger than J, and 1 / T1 was several times too small. Now
the default times follow the couplings and the levels of a site, a coarse step that was given is divided for the two-site gates, and warnings say
when the spectrum or the frequencies that were asked for reach above pi / dt, and when the default broadening decides the relaxation rate.

The reference is a sum over the levels of `exact_reference.SpinCluster` (no import from the package) with the time integral
`S(q, w) = 2 Re int_0^t_max exp(-(eta t)^2 / 2) exp(i w t) <dO(t) dO^+(0)> dt` on a fine grid of its own.

`TestOtherSpectra`: further fixed times and frequencies (the spectrum of the Kitaev honeycomb model, the weight near the Fermi level of the
impurity model, the windows of two comparisons of impurity spectra).
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402
import peak_memory  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise import SpinModelSpec, cross_check, thermo_dynamics  # noqa: E402
from equipoise.cli import main  # noqa: E402
from equipoise.lab import HAS_CPP  # noqa: E402
from equipoise.stm import Root, Snapshot  # noqa: E402
from equipoise.symmetry import SymmetryReducedSolver, _unreduced_dynamics_reference_bytes, verify_symmetry_reduction_against_unreduced  # noqa: E402

KB = ref.KB_MEV_PER_K
FOLDED = "only frequencies up to pi / dt"
BROAD = "is set by the default broadening"
Q = 1.9
GAMMA_CU63 = 2.0e6 * math.pi * 0.26515473 * 42.5764  # ref: rad / (s T); frequency ratio of Harris et al., Pure Appl. Chem. 73, 1795 (2001), times 1H
HBAR = 6.582119569e-13  # ref: CODATA 2018, meV s


def spectrum(energies, vectors, operators, temperature, window, eta, omegas):
    """S(w) of the operators, summed, for a time window and a Gaussian broadening."""
    e = energies - energies[0]
    p = np.exp(-e / (KB * temperature))
    p /= p.sum()
    t = np.linspace(0.0, window, 4001)
    weights = np.full(t.size, t[1])
    weights[[0, -1]] *= 0.5
    weights *= np.exp(-0.5 * (eta * t) ** 2)
    total = np.zeros(omegas.size)
    for o in operators:
        m = vectors.conj().T @ o @ vectors
        m = m - np.sum(p * np.diag(m)) * np.eye(e.size)
        c = np.sum(np.exp(1j * np.outer(e, t)) * ((p[:, None] * np.abs(m) ** 2) @ np.exp(-1j * np.outer(e, t))), axis=0)
        total += 2.0 * np.real((c * weights) @ np.exp(1j * np.outer(t, omegas)))
    return total


def model(name, j):
    """Arguments of the specification, the same model as `SpinCluster`, and the positions along x."""
    n, bonds, two_s, fields, onsite, more = 5, None, 1, (0.0, 0.0, 0.0), (), {}
    if name == "ring":
        n, bonds, more = 6, ref.chain_bonds(6, True), {"boundary": "periodic"}
    elif name == "field":  # levels of one spin 20 J apart
        n, fields = 4, np.array([12.0, 0.0, 16.0]) * j
        more = {"B_cubic": tuple(fields)}
    elif name == "spin1":
        n, two_s = 3, 2
    elif name == "spin1 D":
        n, two_s = 3, 2
        sz = ref.spin_matrices(2)[2]
        onsite, more = [(i, 15.0 * j * sz @ sz) for i in range(n)], {"D": 15.0 * j}
    bonds = ref.chain_bonds(n, False) if bonds is None else bonds
    family = "spin1_haldane_chain" if two_s == 2 else "heisenberg_xyz_chain"
    cluster = ref.SpinCluster(n, [(a, b, j * np.eye(3)) for a, b in bonds], fields, two_s=two_s, onsite=onsite)
    return {"family": family, "n_sites": n, "J": j, **more}, cluster, np.arange(n)


def largest_error(result, cluster, x, temperature, omegas):
    """Largest difference from the reference in units of its maximum; the moments of the package have g = 2."""
    operators = [sum(np.exp(-1j * Q * x[i]) * 2.0 * cluster.spin(i, a) for i in range(len(x))) / math.sqrt(len(x)) for a in range(3)]
    exact = spectrum(*cluster.eigh(), operators, temperature, result.times_meV_inv[-1], result.eta_broadening_meV, omegas)
    return float(np.abs(result.sqw_total[0, 0] - exact).max() / exact.max())


def dynamics(route, spec, temperature, omegas, words=FOLDED, **options):
    """The result of one of the solvers and its warnings with these words (default: those about folded lines)."""
    common = {"q_vectors": [[Q]], "omegas_meV": omegas, **options}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        if route == "symmetry":
            result = SymmetryReducedSolver(spec).solve_dynamical_correlations([temperature], **common)
        elif route == "tpq":
            result = eq.run_tpq_dynamical_correlations(spec, [temperature], **{"n_samples": 60, "source_sites": "all", **common})
        elif route == "exact":
            result = eq.run_finite_t_spin_dynamics(spec, [temperature], method="exact_lehmann", source_sites="all", **common)
        else:  # two-site gates for a chain, TDVP else
            result = eq.run_finite_t_spin_dynamics(spec, [temperature], method="barthel_tfd", source_sites="all", chi_cool=32, chi_dyn=32, **common)
    return result, [str(w.message) for w in seen if words in str(w.message)]


@contextlib.contextmanager
def recorded_grids():
    """Times and broadenings `(t_max, dt, eta)` that the runs inside use."""
    used, original = [], thermo_dynamics._EnergyScales.time_grid

    def record(self, *given, **more):
        grid = original(self, *given, **more)
        used.append(grid[:3])
        return grid

    with mock.patch.object(thermo_dynamics._EnergyScales, "time_grid", record), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield used


class TestTimesOfTheDynamics(unittest.TestCase):
    """The time grid of the finite-temperature spin dynamics on every way to it."""

    def test_spectra_with_default_times(self):
        """The spectra are right for couplings of 0.05 to 40 meV, and in units of J they are the same."""
        limits = {"exact": 2.0e-3, "symmetry": 2.0e-3, "gates": 2.0e-3, "tpq": 0.1}  # tpq: 60 random states
        for route, limit in limits.items():
            name = "chain" if route == "gates" else "ring"
            one_state = route == "tpq" and not HAS_CPP  # 60 states take minutes in pure Python; a single one is random, but scales with J
            options = {"n_samples": 1, "source_sites": [0], "components": ("z",)} if one_state else {}
            scaled = []
            for j in (1.0, 0.05, 10.0, 40.0):
                with self.subTest(route=route, J=j):
                    given, cluster, x = model(name, j)
                    omegas = np.linspace(-4.0, 4.0, 41) * j
                    result, folded = dynamics(route, SpinModelSpec(**given), 8.0 * j, omegas, **options)
                    if not one_state:
                        self.assertLess(largest_error(result, cluster, x, 8.0 * j, omegas), limit)
                    self.assertEqual(folded, [])
                    scaled.append(result.sqw_total * j)
            for other in scaled[1:]:
                np.testing.assert_allclose(other, scaled[0], atol=(1.0e-3 if route == "gates" else 1.0e-9) * scaled[0].max())

    def test_the_former_times_are_noticed(self):
        """Negative control: with the former step and window the spectrum for J = 40 meV is wrong, and every solver says so."""
        given, cluster, x = model("ring", 40.0)
        omegas = np.linspace(-160.0, 160.0, 41)
        for route in ("exact", "symmetry"):
            with self.subTest(route=route):
                result, folded = dynamics(route, SpinModelSpec(**given), 320.0, omegas, t_max_meV_inv=8.0, dt_meV_inv=0.08)
                self.assertGreater(largest_error(result, cluster, x, 320.0, omegas), 0.5)
                self.assertEqual(len(folded), 1)
                self.assertIn("pi / dt = 39.3 meV", folded[0])
        for route in ("gates", "tpq"):
            with self.subTest(route=route):
                spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=40.0)
                self.assertEqual(len(dynamics(route, spec, 320.0, omegas, t_max_meV_inv=0.16, dt_meV_inv=0.08)[1]), 1)

    def test_levels_of_one_site(self):
        """The step also resolves large level distances of one site: a strong field and a strong single-ion term."""
        for name in ("field", "spin1 D"):
            for route, limit in (("gates", 1.5e-2), ("exact", 6.0e-3)):  # the splitting error of the gates is to stay near 1 %
                with self.subTest(name=name, route=route):
                    given, cluster, x = model(name, 1.0)
                    omegas = np.linspace(-24.0, 24.0, 49)
                    result, folded = dynamics(route, SpinModelSpec(**given), 40.0, omegas)
                    self.assertLess(result.times_meV_inv[1], 0.6 / 15.0 + 1.0e-12)
                    self.assertLess(largest_error(result, cluster, x, 40.0, omegas), limit)
                    self.assertEqual(folded, [])

    def test_a_coarse_step_that_was_given(self):
        """A coarse step for the output is divided for the two-site gates; without that the splitting error is several times larger."""
        for name, j, dt, limit in (("chain", 10.0, 0.06, 4.0e-3), ("spin1", 10.0, 0.06, 2.0e-2), ("field", 1.0, 0.08, 3.0e-3)):  # the last one: only for the levels of a site
            given, cluster, x = model(name, j)
            temperature, omegas = 8.0 * j, np.linspace(-4.0, 4.0, 41) * j * (6.0 if name == "field" else 1.0)
            options = dict(dt_meV_inv=dt, t_max_meV_inv=8.0 / j if name != "field" else 4.0)
            with self.subTest(name=name):
                result, _ = dynamics("gates", SpinModelSpec(**given), temperature, omegas, **options)
                np.testing.assert_allclose(np.diff(result.times_meV_inv), dt)
                error = largest_error(result, cluster, x, temperature, omegas)
                self.assertLess(error, limit)
                by_coupling = lambda self, dt: math.ceil(self.coupling * dt / 0.16 - 1.0e-9) if name == "field" else 1  # noqa: E731
                with mock.patch.object(thermo_dynamics._EnergyScales, "trotter_substeps", by_coupling):
                    undivided, _ = dynamics("gates", SpinModelSpec(**given), temperature, omegas, **options)
                self.assertGreater(largest_error(undivided, cluster, x, temperature, omegas), 2.0 * error)

    def test_rule_of_the_defaults(self):
        """J t stays the same; a given number is kept; a given broadening keeps a window of 3 / eta between the defaults for J and for 1 meV."""
        rows = (  # J, given, expected window, step and broadening
            (0.1, {}, 80.0, 0.8, 0.0325),
            (0.1, {"t_max_meV_inv": 8.0}, 8.0, 0.08, 2.6 / 8.0),  # a short window keeps at least 100 steps
            (0.1, {"t_max_meV_inv": 40.0}, 40.0, 0.4, 0.065),
            (0.1, {"dt_meV_inv": 0.5}, 80.0, 0.5, 0.0325),
            (0.1, {"eta_broadening_meV": 0.1}, 30.0, 0.3, 0.1),
            (0.1, {"eta_broadening_meV": 0.01}, 80.0, 0.8, 0.01),
            (0.1, {"eta_broadening_meV": 1.0}, 8.0, 0.08, 1.0),
            (1.0, {}, 8.0, 0.08, 2.6 / 8.0),
            (10.0, {}, 0.8, 0.008, 3.25),
            (40.0, {}, 0.2, 0.002, 13.0),
            (40.0, {"t_max_meV_inv": 1.0}, 1.0, 0.002, 2.6),
            (40.0, {"dt_meV_inv": 0.004}, 0.2, 0.004, 13.0),
            (1.0, {"eta_broadening_meV": 0.5}, 8.0, 0.08, 0.5),
            (10.0, {"eta_broadening_meV": 0.5}, 6.0, 0.008, 0.5),
            (10.0, {"eta_broadening_meV": 5.0}, 0.8, 0.008, 5.0),
            (10.0, {"eta_broadening_meV": 0.01, "omegas_meV": [0.0]}, 8.0, 0.008, 0.01),
        )
        for j, given, window, step, eta in rows:
            for route in ("exact", "symmetry", "tpq"):
                with self.subTest(J=j, given=given, route=route):
                    options = {"omegas": np.array([0.0, j]), **given}
                    options.pop("omegas_meV", None)
                    if route == "tpq":
                        options.update(n_samples=1, source_sites=[0], components=("z",))  # only the times count here
                    shorter = 6.0 / 8.0 if route == "tpq" and "t_max_meV_inv" not in given else 1.0  # its default window is 6
                    window_of_route = window if window in (6.0, 30.0) else window * shorter  # 3 / eta
                    result, _ = dynamics(route, SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=j), 8.0 * j, **options)
                    self.assertAlmostEqual(result.times_meV_inv[-1], window_of_route, delta=0.51 * step)
                    if given == {"eta_broadening_meV": 0.01}:
                        step = min(step, window_of_route / 100.0)
                    self.assertAlmostEqual(result.times_meV_inv[1], step, places=12)
                    expected = eta if "eta_broadening_meV" in given else 2.6 / result.times_meV_inv[-1]
                    self.assertAlmostEqual(result.eta_broadening_meV, expected, places=9)

    def test_coupling_that_sets_the_times(self):
        """The coupling is that of the J S_i.S_j whose levels span as much: J for spin 1/2 and spin 1, half of an Ising coupling."""
        for given, coupling, levels in (
            (dict(family="heisenberg_xyz_chain", n_sites=3, J=2.5), 2.5, 0.0),
            (dict(family="spin1_haldane_chain", n_sites=3, J=2.5), 2.5, 0.0),
            (dict(family="heisenberg_xyz_chain", n_sites=3, Jx=0.0, Jy=0.0, Jz=5.0), 2.5, 0.0),
            (dict(family="heisenberg_xyz_chain", n_sites=3, J=2.5, B_cubic=(3.0, 0.0, 4.0)), 2.5, 5.0),
            (dict(family="spin1_haldane_chain", n_sites=3, J=2.5, D=7.0), 2.5, 7.0),
            (dict(family="heisenberg_xyz_chain", n_sites=3, J=2.5, metadata={"energy_unit": "K"}), 2.5 * KB, 0.0),
            (dict(family="toric_code_2d", l1=2, l2=2, Je=1.0, Jm=2.5), 5.0, 0.0),  # the levels of 2.5 times four Pauli matrices: +-2.5
        ):
            with self.subTest(**given):
                spec = SpinModelSpec(**given)
                unit = eq.units.energy_to_mev(1.0, spec.metadata.get("energy_unit", "meV"))
                scales = thermo_dynamics._EnergyScales.of(thermo_dynamics._extract_purification_hamiltonian(spec, energy_scale_meV=unit))
                self.assertAlmostEqual(scales.coupling, coupling, delta=1.0e-5 * coupling)
                self.assertAlmostEqual(scales.levels, levels, places=9)

    def test_highest_frequency(self):
        """The estimate for the warning lies above 99.9 % of the weight of the spins of single sites, but not far above."""
        for name in ("chain", "ring", "field", "spin1", "spin1 D"):
            with self.subTest(name=name):
                given, cluster, x = model(name, 2.0)
                e, v = cluster.eigh()
                matrices = [v.conj().T @ cluster.spin(i, a) @ v for i in range(len(x)) for a in range(3)]  # every state counts the same: high temperature
                weights = sum(np.abs(m - np.trace(m) / e.size * np.eye(e.size)) ** 2 for m in matrices).ravel()
                order = np.argsort(np.abs(np.subtract.outer(e, e)).ravel())
                reached = np.abs(np.subtract.outer(e, e)).ravel()[order][np.searchsorted(np.cumsum(weights[order]), 0.999 * weights.sum())]
                scales = thermo_dynamics._EnergyScales.of(thermo_dynamics._extract_purification_hamiltonian(SpinModelSpec(**given), energy_scale_meV=1.0))
                self.assertGreater(scales.highest, reached)
                self.assertLess(scales.highest, 3.0 * reached)

    def test_warning_only_where_lines_are_folded(self):
        """The exact solution knows the weight above pi / dt: levels above it without weight are no reason for a warning."""
        spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=8, J=8.0)
        omegas = np.linspace(-30.0, 30.0, 11)
        quiet, folded = dynamics("exact", spec, 64.0, omegas, dt_meV_inv=0.08)
        span = np.ptp(ref.SpinCluster(8, [(a, b, 8.0 * np.eye(3)) for a, b in ref.chain_bonds(8, False)]).eigh()[0])
        self.assertGreater(span, math.pi / 0.08)
        self.assertEqual(folded, [])
        self.assertAlmostEqual(quiet.times_meV_inv[-1], 1.0, delta=0.05)
        _, folded = dynamics("exact", spec, 64.0, omegas, dt_meV_inv=0.2)
        self.assertEqual(len(folded), 1)
        # Lines above pi / dt whose copies stay outside of the frequencies that are asked for (with a rate the exact solvers choose such steps).
        bond, rate, omegas = [(0, 1, np.diag([0.1, 0.05, 0.05]))], {"nmr_isotope": "63Cu"}, np.linspace(-0.5, 0.5, 41)
        for route, fields in (("symmetry", (2.0, 2.0)), ("exact", (2.0, 1.5))):
            fields = [[0.0, 0.0, h] for h in fields]
            more = {"hz": 2.0} if route == "symmetry" else {"metadata": {"local_fields": fields}}
            pair, cluster = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=bond, **more), ref.SpinCluster(2, bond, fields)
            operators = [sum(np.exp(-1j * Q * i) * 2.0 * cluster.spin(i, a) for i in range(2)) / math.sqrt(2.0) for a in range(3)]
            steps = [(None, 0), (1.7, 0), (2.0 * math.pi / 2.1, 1)]  # the line at 2 meV appears at -1.7 and at -0.1 meV, too
            if route == "exact":  # the copy of the highest line 1.2 or 4 widths outside of the frequencies: its flank reaches them, or not
                e, v = cluster.eigh()
                weights = sum(np.abs(v.conj().T @ operator @ v) ** 2 for operator in operators)
                highest = np.abs(np.subtract.outer(e, e))[weights > 1.0e-2].max()
                eta = dynamics(route, pair, 30.0, omegas, **rate)[0].eta_broadening_meV
                steps += [(2.0 * math.pi / (highest + 0.5 + widths * eta), count) for widths, count in ((1.2, 1), (4.0, 0))]
            for step, count in steps:
                with self.subTest(route=route, step=step):
                    result, folded = dynamics(route, pair, 30.0, omegas, **rate, **({} if step is None else {"dt_meV_inv": step}))
                    self.assertEqual(len(folded), count, folded)
                    own = spectrum(*cluster.eigh(), operators, 30.0, result.times_meV_inv[-1], result.eta_broadening_meV, omegas)
                    error = np.abs(result.sqw_total[0, 0] - np.maximum(own, 0.0)).max() * result.eta_broadening_meV  # a line has the height 2.5 / eta
                    self.assertGreater(error, 0.1) if count else self.assertLess(error, 0.01)  # the cut at the end of the times leaves 0.004

    def test_a_small_weight_of_folded_lines(self):
        """In the exact solution a few per cent of the weight at wrong frequencies are told, with the share of the site that has most of it."""
        spec, cluster = SpinModelSpec("heisenberg_xyz_chain", n_sites=5, J=1.0), ref.SpinCluster(5, [(a, b, np.eye(3)) for a, b in ref.chain_bonds(5, False)])
        e, v = cluster.eigh()
        p, moved = np.exp(-(e - e[0]) / (KB * 20.0)), np.abs(np.subtract.outer(e, e))
        weights = [(p / p.sum())[:, None] * np.abs(v.conj().T @ cluster.spin(i, 2) @ v) ** 2 for i in range(5)]
        for step, count in ((2.0, 1), (1.4, 0)):
            result, folded = dynamics("exact", spec, 20.0, np.linspace(-0.3, 0.3, 13), dt_meV_inv=step)
            # definition: lines whose copies at a distance of 2 pi / dt come within three widths of the frequencies asked for
            first = 2.0 * math.pi / step - 0.3 - 3.0 * result.eta_broadening_meV
            share = 100.0 * max(w[moved > first].sum() / w.sum() for w in weights)
            with self.subTest(step=step):
                self.assertEqual(len(folded), count)
                if count:
                    self.assertTrue(0.2 < share < 9.0, share)
                    self.assertIn(f"has {share:.2g} % of its weight above {first:.3g} meV", folded[0])
                    # definition: with the step that is advised the copy of the highest line stays three widths away
                    advised = float(folded[0].split("Use dt_meV_inv <= ")[1].rstrip("."))
                    self.assertAlmostEqual(advised, 2.0 * math.pi / (np.ptp(e) + 0.3 + 3.0 * result.eta_broadening_meV), delta=0.051)
                else:
                    self.assertLess(share, 1.0e-6)

    def test_lines_folded_to_zero_frequency(self):
        """Only the frequency 0 is asked for: lines between pi / dt and 2 pi / dt appear at other frequencies, and there is nothing to warn about."""
        given, cluster, x = model("ring", 1.0)
        for route in ("exact", "symmetry", "tpq") if HAS_CPP else ("exact", "symmetry"):
            for step, count in ((1.3, 0), (2.6, 1)):  # lines up to about 2.5 meV; pi / dt = 2.4 and 1.2 meV
                with self.subTest(route=route, step=step):
                    result, folded = dynamics(route, SpinModelSpec(**given), 20.0, [0.0], dt_meV_inv=step)
                    self.assertEqual(len(folded), count, folded)
                    error = largest_error(result, cluster, x, 20.0, np.zeros(1))
                    self.assertGreater(error, 0.2) if count else self.assertLess(error, 0.05 if route == "tpq" else 0.01)

    def test_no_warning_about_the_times_of_the_package(self):
        """The product of broadening and window is 2.6 by default; a warning about it (below 3) comes only for given numbers."""
        bonds = [(0, 1, 1.0), (1, 2, 0.95), (2, 3, 1.0), (3, 4, 0.95), (4, 5, 1.0)]  # for a rate the window follows the weaker ones
        spec, rate = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=bonds), {"nmr_isotope": "63Cu", "q_vectors": [[0.0]]}
        for method in ("exact_lehmann", "barthel_tfd") if HAS_CPP else ("exact_lehmann",):
            # For a given broadening the package takes the window 3 / eta, in whole steps: between 2.98 and 3.02 in all.
            for given, count in (({}, 0), ({"eta_broadening_meV": 0.453}, 0), ({"t_max_meV_inv": 2.0, "eta_broadening_meV": 1.0}, 1)):
                with self.subTest(method=method, given=given), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    result = eq.run_finite_t_spin_dynamics(spec, [20.0], method=method, chi_cool=16, chi_dyn=16, source_sites=[0], **rate, **given)
                    self.assertEqual(sum("eta_broadening_meV * t_max_meV_inv = " in str(w.message) for w in seen), count)
                    if not given:
                        self.assertAlmostEqual(result.times_meV_inv[-1], 8.0 / 0.95, delta=0.05)

    def test_a_given_broadening_that_the_times_do_not_reach(self):
        """
        For J = 1 meV the default window does not become longer for a smaller given broadening. Where it ends before the Gaussian has fallen
        to 1 %, every route says so and names the window to take. The symmetry solver and the random states did not.
        """
        spec, bonds = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=1.0), ref.chain_bonds(4, False)
        cluster, omegas = ref.SpinCluster(4, [(i, j, np.eye(3)) for i, j in bonds]), np.linspace(-4.0, 4.0, 81)
        moments = [sum(np.exp(-1j * Q * i) * cluster.spin(i, a) for i in range(4)) for a in range(3)]  # g = 2, and 4 sites under the root
        for route in ("exact", "symmetry", "tpq", "gates") if HAS_CPP else ("exact", "symmetry"):
            for eta, more, count in ((0.5, {}, 0), (0.1, {}, 1), (0.1, {"t_max_meV_inv": 30.0}, 0), (0.1, {"t_max_meV_inv": 20.0}, 1)):
                if route in ("tpq", "gates") and more:
                    continue  # slow, and the same lines of the code
                with self.subTest(route=route, eta=eta, **more):
                    result, told = dynamics(route, spec, 20.0, omegas, "eta_broadening_meV * t_max_meV_inv = ", eta_broadening_meV=eta, **more)
                    self.assertEqual(len(told), count)
                    if count:
                        self.assertIn(f"recommend t_max_meV_inv >= {3.0 / eta:.3g}", told[0])
                    own = spectrum(*cluster.eigh(), moments, 20.0, 60.0, eta, omegas)
                    error = np.max(np.abs(result.sqw_total[0, 0] - own)) / np.max(own)
                    limit = {"tpq": 0.1, "gates": 0.01}.get(route, 0.005)
                    self.assertGreater(error, 0.2 if not more else 0.001) if count else self.assertLess(error, limit)

    def test_relaxation_rate(self):
        """1 / T1 with the default times is right for couplings of 0.05 to 20 meV: in units of J the spectrum at zero frequency is the same."""
        for j in (0.05, 1.0, 20.0):
            _, cluster, _ = model("ring", j)
            spec, temperature = SpinModelSpec("heisenberg_xyz_chain", n_sites=6, J=j, boundary="periodic"), 5.0 * j / KB
            rate = {"nmr_isotope": "63Cu", "hyperfine_T_per_muB": 2.5}
            for route in ("exact", "symmetry"):
                for given in ({}, {"t_max_meV_inv": 8.0}) if j == 0.05 else ({},):
                    with self.subTest(J=j, route=route, given=given), warnings.catch_warnings(record=True) as seen:
                        warnings.simplefilter("always")
                        if route == "exact":
                            result = eq.run_finite_t_spin_dynamics(spec, [temperature], method="exact_lehmann", **rate, **given)
                        else:
                            result = SymmetryReducedSolver(spec).solve_dynamical_correlations([temperature], **rate, **given)
                        found = result.nmr_inv_t1_s_inv[0]
                        window, eta = result.times_meV_inv[-1], result.eta_broadening_meV
                        across = [2.0 * cluster.spin(0, a) for a in (0, 1)]  # the two directions across the field, in Bohr magnetons
                        # definition: 1/T1 = (gamma A)^2 / 2 hbar S(w = 0)
                        exact = 0.5 * (GAMMA_CU63 * 2.5) ** 2 * HBAR * spectrum(*cluster.eigh(), across, temperature, window, eta, np.zeros(1))[0]
                        self.assertAlmostEqual(found / exact, 1.0, places=3)
                        broad = [str(w.message) for w in seen if BROAD in str(w.message)]
                        if given:  # negative control: the former window
                            self.assertLess(found * j, 0.25 * in_units_of_j)
                            self.assertEqual(len(broad), 1)
                            self.assertIn("eta_broadening_meV of about 0.015", broad[0])
                        else:
                            in_units_of_j = found * j
                            self.assertEqual(broad, [])
                            self.assertAlmostEqual(result.omegas_meV[-1] / j, 6.0, delta=1.5)  # the default frequencies follow J, too
                            if j != 0.05:
                                self.assertAlmostEqual(in_units_of_j / first, 1.0, places=6)
                            first = in_units_of_j

    def test_levels_far_above_a_small_coupling(self):
        """
        Where the field splits the levels by 600 J, the default window stops at 1000 steps, and the rate is announced as that of the broadening.
        For the rate the exact solver takes longer steps, as long as the copies of the lines stay away from the frequencies that are asked for; the
        window does not follow these frequencies.
        """
        j, field = 0.02, (0.0, 0.0, 12.0)
        cluster = ref.SpinCluster(4, [(a, b, j * np.eye(3)) for a, b in ref.chain_bonds(4, False)], field)
        spec, temperature = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=j, B_cubic=field), 150.0
        step = 2.0 * math.pi / (np.ptp(cluster.eigh()[0]) + 13.0 + 10.0 * 0.052)  # definition: lines and frequencies up to 13 meV, 10 widths apart
        window = step * round(1000 * 0.05 / step)  # definition: 1000 steps of 0.6 / 12 meV, those for the default frequencies up to 65 meV
        for given, grid in (({}, (window, step, 0.052)), ({"eta_broadening_meV": 0.006, "t_max_meV_inv": 500.0}, (500.0, 0.05, 0.006))):
            with self.subTest(given=given), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                result = eq.run_finite_t_spin_dynamics(
                    spec, [temperature], method="exact_lehmann", source_sites="all", q_vectors=[[Q]], omegas_meV=np.linspace(-13.0, 13.0, 27),
                    nmr_isotope="63Cu", **given,
                )  # fmt: skip
            np.testing.assert_allclose([*result.times_meV_inv[[-1, 1]], result.eta_broadening_meV], grid, rtol=1.0e-9)
            self.assertAlmostEqual(result.nmr_eta_broadening_meV, given.get("eta_broadening_meV", 2.6 / 50.0), places=9)
            self.assertLess(largest_error(result, cluster, np.arange(4), temperature, result.omegas_meV), 2.0e-3)
            self.assertEqual(sum(BROAD in str(w.message) for w in seen), 0 if given else 1)
        for quiet in ({}, {"nmr_isotope": "63Cu", "eta_broadening_meV": 0.05}):  # no rate asked for; a broadening that was chosen
            with self.subTest(quiet=quiet), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                eq.run_finite_t_spin_dynamics(spec, [temperature], method="exact_lehmann", **quiet)
            self.assertEqual([str(w.message) for w in seen if BROAD in str(w.message)], [])
        moderate = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=j, B_cubic=(0.0, 0.0, 1.0))  # 50 J: no limit yet
        with recorded_grids() as used:
            eq.run_finite_t_spin_dynamics(moderate, [temperature], method="exact_lehmann")
        np.testing.assert_allclose(used[0][:2], (400.0, 0.6), rtol=1.0e-9)
        free = SpinModelSpec("heisenberg_xyz_chain", n_sites=3, J=0.0, B_cubic=(0.0, 0.0, 15.0))  # no coupling: nothing to follow
        with recorded_grids() as used:
            eq.run_finite_t_spin_dynamics(free, [temperature], method="exact_lehmann")
        np.testing.assert_allclose(used[0][:2], (8.0, 0.04), rtol=1.0e-9)

    def test_default_frequencies(self):
        """Without given frequencies the range is the same in units of J (the exact solvers: in `test_relaxation_rate`)."""
        for route in ("gates", "tpq"):
            ends = []
            for j in (0.05, 1.0, 20.0):
                spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=3, J=j)
                result, _ = dynamics(route, spec, 8.0 * j, None, **({"n_samples": 1, "components": ("z",)} if route == "tpq" else {}))
                ends.append(result.omegas_meV[-1] / j)
            with self.subTest(route=route):
                np.testing.assert_allclose(ends, [6.0, 6.0, 6.0], rtol=1.0e-9)

    def test_default_frequencies_see_every_line(self):
        """
        Levels far apart beside weak couplings: lines as narrow as 0.33 J within 60 J or more. The default frequencies are close enough to one
        another that the sum over them is the whole weight, 2 pi <O^+ O> without <O^+><O>; 241 of them miss it.
        """
        cases = (
            ("heisenberg_xyz_chain", 6, {"hz": 1.2}, 1, (0.0, 0.0, 1.2), None),
            ("spin1_haldane_chain", 3, {"D": -1.0}, 2, (0.0, 0.0, 0.0), -1.0),
        )
        for family, n, more, two_s, fields, single in cases:
            sz = ref.spin_matrices(two_s)[2]
            onsite = [(i, single * sz @ sz) for i in range(n)] if single else ()
            cluster = ref.SpinCluster(n, [(a, b, 0.02 * np.eye(3)) for a, b in ref.chain_bonds(n, False)], fields, two_s=two_s, onsite=onsite)
            e, v = cluster.eigh()
            p = np.exp(-(e - e[0]) / (KB * 10.0))
            p /= p.sum()
            weight = 0.0
            for a in range(3):
                m = v.conj().T @ sum(2.0 * cluster.spin(i, a) for i in range(n)) @ v / math.sqrt(n)
                weight += p @ np.sum(np.abs(m) ** 2, axis=1) - (p @ np.diag(m).real) ** 2
            spec = SpinModelSpec(family, n_sites=n, J=0.02, **more)
            for route in ("exact", "symmetry", "gates", "tpq") if HAS_CPP and n == 3 else ("exact", "symmetry"):
                with self.subTest(family=family, route=route):
                    result, folded = dynamics(route, spec, 10.0, None, **({"n_samples": 50} if route == "tpq" else {}), q_vectors=[[0.0]])
                    omegas = result.omegas_meV
                    self.assertLessEqual(omegas[1] - omegas[0], 0.4001 * result.eta_broadening_meV)  # definition: at most 0.4 widths apart
                    self.assertLessEqual(omegas.size, 4001)  # definition: the largest number of default frequencies
                    share = np.sum(result.sqw_total[0, 0]) * (omegas[1] - omegas[0]) / (2.0 * math.pi * weight)
                    self.assertAlmostEqual(share, 1.0, delta=0.12 if route == "tpq" else 0.05)  # the cut at the end of the times adds up to 4 %
                    self.assertEqual(folded, [])
                    if route == "symmetry":  # negative control: the former frequencies, 241 up to 1.35 times the largest distance of the levels
                        few = np.linspace(-1.35 * np.ptp(e), 1.35 * np.ptp(e), 241)
                        former, _ = dynamics(route, spec, 10.0, few, q_vectors=[[0.0]])
                        self.assertGreater(abs(np.sum(former.sqw_total[0, 0]) * (few[1] - few[0]) / (2.0 * math.pi * weight) - 1.0), 0.3)
        # Number and range: 241, more where the lines are narrow, and at most 4001, which then cover the lines or 800 widths. From a distance
        # of 1.5 widths on a warning says that lines fall between them: the sum over a line is wrong by 1 % at 1.9 widths, by 50 % at 4.
        for (reach, eta, highest), size, end, told in (
            ((6.0, 0.325, math.inf), 241, 6.0, False),
            ((6.0, 0.05, math.inf), 601, 6.0, False),
            ((60.0, 0.1, math.inf), 3001, 60.0, False),
            ((100.0, 0.05, 50.0), 4001, 67.5, False),
            ((100.0, 0.05, 10.0), 4001, 40.0, False),
            ((100.0, 0.05, math.inf), 4001, 100.0, False),
            ((100.0, 0.034, math.inf), 4001, 100.0, False),
            ((100.0, 0.033, math.inf), 4001, 100.0, True),
            ((100.0, 0.0125, 70.0), 4001, 94.5, True),
        ):
            with self.subTest(reach=reach, eta=eta, highest=highest), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                omegas = thermo_dynamics._default_frequencies(reach, eta, highest, "caller")
                self.assertEqual((omegas.size, omegas[-1], omegas[0], omegas[omegas.size // 2]), (size, end, -end, 0.0))
                self.assertEqual([str(w.message).startswith("caller: the 4001 default frequencies up to ") for w in seen], [True] * told)
                sums = [(omegas[1] - omegas[0]) * np.sum(np.exp(-0.5 * ((omegas - x * omegas[1] + x * omegas[0]) / eta) ** 2)) for x in (0.0, 0.5)]
                wrong = np.abs(np.array(sums) / (eta * math.sqrt(2.0 * math.pi)) - 1.0).max()
                self.assertGreater(wrong, 3.0e-4) if told else self.assertLess(wrong, 3.0e-4)

    def test_default_frequencies_with_many_neighbours(self):
        """
        A spin with six neighbours, ferromagnetic and mostly along z, in a field: its highest line lies at the sum of the bonds and the field,
        3.5 meV, where the largest coupling is 0.55 meV. The range of the TPQ and the tensor-network solver, 6 times this before, missed it.
        """
        bond, field = np.diag([-0.1, -0.1, -1.0]), (0.0, 0.0, 0.5)
        star = ref.SpinCluster(7, [(0, i, bond) for i in range(1, 7)], field)
        e, v = star.eigh()
        p = np.exp(-(e - e[0]) / (KB * 5.0))
        weights = np.abs(v.conj().T @ (2.0 * star.spin(0, 0)) @ v) ** 2 * p[:, None] / p.sum()
        highest = np.abs(np.subtract.outer(e, e))[weights > 0.01 * weights.sum()].max()
        self.assertAlmostEqual(highest, 3.5, delta=0.02)
        given = dict(n_sites=7, custom_bonds=[(0, i, bond) for i in range(1, 7)], hz=0.5, site_positions=[[float(i)] for i in range(7)])
        spec = SpinModelSpec("custom_spin_lattice", **given)
        self.assertLess(6.0 * 0.55, highest)  # negative control: the former range
        for route, options in (("tpq", {"n_samples": 1}), ("gates", {})) if HAS_CPP else (("tpq", {"n_samples": 1}),):
            with self.subTest(route=route):
                omegas = dynamics(route, spec, 5.0, None, t_max_meV_inv=0.2, dt_meV_inv=0.1, **options)[0].omegas_meV
                self.assertGreater(omegas[-1], highest)
                self.assertLess(omegas[-1], 2.0 * highest)

    def test_frequencies_far_above_the_lines(self):
        """The default step keeps the copies of the lines away from the frequencies that are asked for; with a given step a warning names them."""
        for j, step in ((0.1, 0.8), (1.0, 0.08)):
            given, cluster, x = model("ring", j)
            omegas = np.linspace(-90.0, 90.0, 361) * j
            for route in ("exact", "symmetry", "tpq") if HAS_CPP else ("exact", "symmetry"):
                with self.subTest(J=j, route=route):
                    result, folded = dynamics(route, SpinModelSpec(**given), 8.0 * j, omegas)
                    self.assertLess(largest_error(result, cluster, x, 8.0 * j, omegas), 0.1 if route == "tpq" else 2.0e-3)
                    self.assertEqual(folded, [])
                    result, folded = dynamics(route, SpinModelSpec(**given), 8.0 * j, omegas, dt_meV_inv=step)
                    self.assertGreater(largest_error(result, cluster, x, 8.0 * j, omegas), 0.5)
                    self.assertEqual(len(folded), 1)
                    self.assertIn("is a copy of that at lower frequencies", folded[0])
            _, folded = dynamics("exact", SpinModelSpec(**given), 8.0 * j, 0.5 * omegas, dt_meV_inv=step)  # up to 45 J, the copies begin near 70 J
            self.assertEqual(folded, [])
            below = omegas[omegas <= 0.0]  # only negative frequencies reach as far
            result, folded = dynamics("exact", SpinModelSpec(**given), 8.0 * j, below)
            self.assertLess(largest_error(result, cluster, x, 8.0 * j, below), 2.0e-3)
            self.assertEqual(folded, [])
            self.assertEqual(len(dynamics("exact", SpinModelSpec(**given), 8.0 * j, below, dt_meV_inv=step)[1]), 1)

    def test_scales_of_the_tj_model(self):
        """The t-J model states its largest hopping or exchange and the splitting of an electron spin in the field."""
        for given, coupling, levels in (
            (dict(t=0.01, J=0.004), 0.01, 0.0),
            (dict(t=0.1, J=0.3), 0.3, 0.0),
            (dict(t=1.0, J=0.4, B_cubic=(3.0, 0.0, 4.0)), 1.0, 5.0),
            (dict(t=400.0, J=160.0, hz=2.0), 400.0, 2.0),
        ):
            with self.subTest(**given):
                spec = SpinModelSpec("tj_lattice", l1=3, l2=1, n_up=1, n_down=1, **given)
                scales = thermo_dynamics._EnergyScales.of(thermo_dynamics._extract_purification_hamiltonian(spec, energy_scale_meV=1.0))
                np.testing.assert_allclose(
                    [scales.coupling, scales.levels, scales.typical, scales.highest],
                    [coupling, levels, max(coupling, levels), 8.0 * coupling + levels], atol=1.0e-12,
                )  # fmt: skip

    def test_rate_of_ions_with_several_levels(self):
        """Exact lattice of Yb3+ ions: levels 54 meV above do not change 1 / T1 at low temperatures, however small the exchange is."""
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        rates = {}
        for scale in (1.0, 0.1, 0.01):
            for keep in (2, 4):
                lattice = eq.LocalMultipletExpansion.from_angular_momentum_exchange(
                    ion, keep=keep, num_sites=3, bonds=[(0, 1, "nn"), (1, 2, "nn")], bond_j_tensors_meV={"nn": scale * np.diag([0.3, 0.2, 0.4])}
                )
                run = dict(method="exact_lehmann", compute_dynamics=True, nmr_isotope="63Cu", hyperfine_T_per_muB=0.1)
                result = lattice.solve([5.0 * scale], **run)
                rates[scale, keep] = scale * result.nmr_inv_t1_s_inv[0]
                bond = lattice.bond_exchange_ops_meV["nn"]
                if keep == 2:
                    span = float(np.ptp(np.linalg.eigvalsh(bond)))  # of a pair of doublets: that of J S_i.S_j for J = span
                    s = ref.spin_matrices(1)
                    parts = [[np.trace(np.kron(a, b) @ bond) / np.trace(np.kron(a @ a, b @ b)) for b in s] for a in s]  # J_ab of S_a S_b
                    second = np.linalg.svd(np.array(parts), compute_uv=False)[1]  # definition: the largest component of an exchange does not decide
                    self.assertLess(second, 0.7 * span)
                self.assertAlmostEqual(result.nmr_eta_broadening_meV / (0.2 * second), 1.0, places=2)
                self.assertEqual(result.to_summary_dict()["nmr_t1"]["eta_broadening_meV"], result.nmr_eta_broadening_meV)
                if keep == 2:
                    self.assertAlmostEqual(result.omegas_meV[-1] / span, 5.0, places=6)
                    self.assertAlmostEqual(result.eta_broadening_meV / (0.2 * span), 1.0, places=6)
                if keep == 4:
                    self.assertGreater(result.eta_broadening_meV, 1.0)  # that of the spectrum, which reaches to 54 meV
                    wide = lattice.solve([5.0 * scale], eta_broadening_meV=result.eta_broadening_meV, **run)
                    self.assertEqual(wide.nmr_eta_broadening_meV, result.eta_broadening_meV)
                    if scale < 1.0:  # negative control: the former rate
                        self.assertLess(scale * wide.nmr_inv_t1_s_inv[0], 0.4 * rates[scale, 4])
            self.assertAlmostEqual(rates[scale, 2] / rates[1.0, 2], 1.0, places=6)
            self.assertLess(abs(rates[scale, 4] / rates[scale, 2] - 1.0), 0.05 * scale + 1.0e-3)
        for wrong in (0.0, -0.1, math.nan):
            with self.subTest(eta=wrong), self.assertRaisesRegex(ValueError, "eta_broadening_meV must be finite and strictly positive"):
                lattice.solve([5.0], method="exact_lehmann", compute_dynamics=True, eta_broadening_meV=wrong)

    def test_times_that_make_no_sense(self):
        spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=1.0)
        for route in ("exact", "symmetry", "gates", "tpq"):
            for name in ("t_max_meV_inv", "dt_meV_inv", "eta_broadening_meV"):
                for value in (0.0, -0.1, float("nan"), float("inf")):
                    with self.subTest(route=route, name=name, value=value):
                        with self.assertRaisesRegex(ValueError, f"{name} must be finite and strictly positive"):
                            dynamics(route, spec, 8.0, np.array([0.0, 1.0]), **{name: value})
            for value in (float("nan"), float("-inf")):
                with self.subTest(route=route, omega=value), self.assertRaisesRegex(ValueError, "omegas_meV must contain only finite values"):
                    dynamics(route, spec, 8.0, np.array([0.0, value]))

    def test_model_without_positions(self):
        """The refusal says what is missing; it called the toric code a model that is not one-dimensional."""
        with self.assertRaisesRegex(ValueError, "No site positions are known for family='toric_code_2d'"):
            eq.run_finite_t_spin_dynamics(SpinModelSpec("toric_code_2d", l1=2, l2=2), [8.0], q_vectors=[[0.0, 0.0]])

    @staticmethod
    def other_rate(result, factor):
        """The result with another 1 / T1, if it is that of the tensor networks."""
        if result.method_used != "barthel_tfd":
            return result
        return dataclasses.replace(result, nmr_inv_t1_s_inv=factor * np.asarray(result.nmr_inv_t1_s_inv))

    def test_comparison_of_two_solvers(self):
        """Both solvers get the same times and frequencies, and a strong term of a single site does not make the comparison fail."""
        kept, original = [], cross_check.run_finite_t_spin_dynamics

        def run(*given, **more):
            kept.append(original(*given, **more))
            return kept[-1]

        custom = lambda n, bonds: SpinModelSpec("custom_spin_lattice", n_sites=n, custom_bonds=bonds)  # noqa: E731
        for name, spec in (
            ("single-ion term", SpinModelSpec("spin1_haldane_chain", n_sites=3, J=1.0, D=12.0)),
            ("weak and strong", custom(3, [(0, 1, 0.4), (1, 2, 4.0)])),
            ("no weight at zero", SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=1.0, B_cubic=(0.877, 1.324, 2.017))),
        ):
            with self.subTest(name=name), mock.patch.object(cross_check, "run_finite_t_spin_dynamics", run), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kept.clear()
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    report = eq.compare_dynamical_solvers(spec, **({"temperatures_K": [2.838]} if name == "no weight at zero" else {}))
                self.assertFalse(any("eta_broadening_meV * t_max_meV_inv" in str(w.message) for w in seen))  # its own times: 1.7 < 3 by choice
                self.assertTrue(report.passed)
                self.assertLess(report.sqw_total_rel_l2_diff, 2.0e-3)
                first, second = kept
                self.assertEqual({first.method_used, second.method_used}, {"exact_lehmann", "barthel_tfd"})
                np.testing.assert_array_equal(first.omegas_meV, second.omegas_meV)
                np.testing.assert_array_equal(first.times_meV_inv, second.times_meV_inv)
                self.assertEqual(first.nmr_eta_broadening_meV, first.eta_broadening_meV)
                if name == "weak and strong":  # times and broadening follow the weak bond, which decides the relaxation
                    self.assertAlmostEqual(first.times_meV_inv[-1], 6.0 / 0.4, delta=0.05)
                    self.assertAlmostEqual(first.eta_broadening_meV, 0.28 * 0.4, places=3)
                if name == "no weight at zero":  # the two rates differ by more than the limit, both far below that of the whole weight
                    rates = [run.nmr_inv_t1_s_inv[0] for run in kept]
                    self.assertGreater(abs(rates[1] / rates[0] - 1.0), 0.05)
                    self.assertLess(report.nmr_inv_t1_max_rel_diff, 0.01)
                    # negative control: a wrong rate where there is weight, and where there is little (1.5 % of what the whole weight would give)
                    for chain, share in ({"n_sites": 4}, (0.1, 1.0)), ({"n_sites": 2, "hz": 2.2}, (0.005, 0.05)):
                        spec = SpinModelSpec("heisenberg_xyz_chain", J=1.0, **chain)
                        right = eq.compare_dynamical_solvers(spec)
                        self.assertTrue(right.passed)
                        # analytic: moments 2 S of spins 1/2 have the squares 1, and the field along z leaves x and y
                        whole = 0.5 * (GAMMA_CU63 * 1.0) ** 2 * HBAR * 2.0 * math.sqrt(2.0 * math.pi) / 0.28
                        self.assertTrue(share[0] < right.nmr_inv_t1_exact_s_inv[0] / whole < share[1])
                        for factor in (0.9, 1.1):
                            changed = lambda *a, f=factor, **k: self.other_rate(original(*a, **k), f)  # noqa: E731
                            with mock.patch.object(cross_check, "run_finite_t_spin_dynamics", changed):
                                wrong = eq.compare_dynamical_solvers(spec)
                            self.assertFalse(wrong.passed)
                            self.assertAlmostEqual(wrong.nmr_inv_t1_max_rel_diff, 0.1, delta=0.01)
                if name == "single-ion term":  # negative control: the default step of a single run is right for the spectra, not for C(t)
                    coarse = eq.compare_dynamical_solvers(spec, dt_meV_inv=0.6 / 12.0)
                    self.assertFalse(coarse.passed)
                    self.assertLess(coarse.sqw_total_rel_l2_diff, 2.0e-2)
                    self.assertGreater(coarse.wightman_tensor_max_abs_diff, 5.0 * report.wightman_tensor_max_abs_diff)

    def test_other_ways_to_the_dynamics(self):
        """Comparison of solvers, command line, pipeline, symmetry check, multiplet lattice: the default times follow J, given ones stay."""
        chain = dict(n_sites=4, J=40.0)
        with recorded_grids() as used:
            report = eq.compare_dynamical_solvers(SpinModelSpec("heisenberg_xyz_chain", **chain), [320.0])
        self.assertTrue(report.passed)
        np.testing.assert_allclose(used, [(0.15, 0.002, 11.2)] * len(used))
        self.assertGreaterEqual(len(used), 2)
        with tempfile.TemporaryDirectory() as folder:
            target = os.path.join(folder, "out.json")
            arguments = ["compare-dynamics", "--model", "heisenberg_xyz_chain", "--sites", "4", "--J", "40", "--temperatures", "320", "--json-out", target]
            for more, expected in (([], (0.15, 0.002, 11.2)), (["--t-max", "0.2", "--dt", "0.004", "--broadening", "15"], (0.2, 0.004, 15.0))):
                with self.subTest(more=more), recorded_grids() as used, contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(arguments + more), 0)
                np.testing.assert_allclose(used, [expected] * len(used))
                with open(target, encoding="utf-8") as f:
                    self.assertTrue(json.load(f)["passed"])
        for given, expected in (({}, (60.0, 0.8, 0.028)), ({"t_max_meV_inv": 6.0}, (6.0, 0.08, 0.28)), ({"t_max_meV_inv": 30.0}, (30.0, 0.3, 0.056))):
            with self.subTest(given=given), recorded_grids() as used:  # J = 0.1 meV: a short window does not get a narrow broadening
                self.assertTrue(eq.compare_dynamical_solvers(SpinModelSpec("heisenberg_xyz_chain", n_sites=3, J=0.1), [0.8 / KB], **given).passed)
            np.testing.assert_allclose(used, [expected] * len(used))
        with recorded_grids() as used:
            spec = SpinModelSpec("heisenberg_xyz_chain", boundary="periodic", **chain)
            check = verify_symmetry_reduction_against_unreduced(spec, temperatures_K=[320.0])
        self.assertLess(check["dynamics_comparison"]["sqw_tensor_max_abs_diff"], 1.0e-9)
        np.testing.assert_allclose(used, [(0.15, 0.0025, 18.0)] * len(used))
        self.assertGreaterEqual(len(used), 2)

    def test_pipeline(self):
        """Pipeline with an exchange of tens of meV: the default times follow it, given ones stay."""
        for given in ({}, {"t_max_meV_inv": 0.3, "dt_meV_inv": 0.004}):
            stages = [
                {"stage": "single_ion", "shell": "Cu2+", "crystal_field": {"ten_Dq": 1400.0, "tetragonal_eg": 300.0}, "soc": 100.0, "U": 8000.0, "hund": 800.0},
                {"stage": "project", "keep": "lowest_kramers_doublet"},
                {"stage": "exchange", "bonds": {"x": {"angle": 180, "t_pi": 100.0, "t_sigma": 300.0}}},
                {"stage": "lattice", "family": "heisenberg_xyz_chain", "n_sites": 4, "boundary": "open", "solver": "none"},
                {"stage": "observe", "temperatures_K": [300.0], "dynamics": {"nmr_isotope": "63Cu", **given}},
            ]
            with self.subTest(given=given), recorded_grids() as used:
                pipeline = eq.run_downfolding_pipeline(stages)
            self.assertIn("dynamics", pipeline.observations)
            jx, jy, jz = sorted((pipeline.lattice_spec.Jx, pipeline.lattice_spec.Jy, pipeline.lattice_spec.Jz))
            self.assertGreater(jx, 20.0)
            j = 0.5 * (jy + jz)  # analytic: distance of the lowest and the highest level of one bond
            # definition: the second largest component decides the relaxation rate, so the window follows it
            expected = (given["t_max_meV_inv"], given["dt_meV_inv"]) if given else (6.0 / jy, 0.08 / j)
            np.testing.assert_allclose([u[:2] for u in used], [expected] * len(used), rtol=1.0e-9)
            self.assertGreaterEqual(len(used), 1)

    def test_pipeline_with_several_levels(self):
        """Two doublets of Yb3+ are kept, 54 meV apart: the default step follows this distance, a given one stays. A rate needs a longer window."""
        for given in ({}, {"rate": True}, {"rate": True, "t_max_meV_inv": 0.5, "dt_meV_inv": 0.01}):
            times = {name: value for name, value in given.items() if name != "rate"}
            dynamics_stage = {**times, **({"nmr_isotope": "63Cu"} if given else {})}
            stages = [
                {"stage": "single_ion", "shell": "Yb3+", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}},
                {"stage": "project", "keep": "ground_plus_first_excited"},
                {"stage": "lattice", "family": "multilevel_cef", "n_sites": 2, "boundary": "open", "J_exchange_meV": 0.12},
                {"stage": "observe", "temperatures_K": [300.0], "thermo_method": "ftlm", "dynamics": dynamics_stage},
            ]  # the default method has no time grid
            with self.subTest(given=given), recorded_grids() as used:
                pipeline = eq.run_downfolding_pipeline(stages, strict=False)
            levels = pipeline.single_ion.energies_meV
            self.assertGreater(levels[2], 50.0)
            window, step = np.array([u[:2] for u in used]).T
            if times:
                np.testing.assert_allclose(np.stack([window, step], axis=1), [(0.5, 0.01)] * len(used))
            elif given:
                self.assertGreater(window.min(), 1.5 * 6.0 * 75.0 / levels[3])
                self.assertLess(step.max(), 2.0 * math.pi / (2.0 * levels[3]))  # lines and default frequencies reach at least to this distance
            else:
                np.testing.assert_allclose(window, 6.0 * 75.0 / levels[3], rtol=0.02)  # definition: the exchange is small, so the levels limit it
                np.testing.assert_allclose(step, 0.6 / levels[3], rtol=0.02)  # definition: 0.6 / largest level distance of one site
            self.assertGreaterEqual(len(used), 1)

    def test_material_model(self):
        """1/T1 of a chlorine between two ruthenium ions: the default times and broadening follow the exchange of 20 meV."""
        ions = [eq.CrystalSite(i, f"Ru{i}", "Ru", (0.4 * i, 0.0, 0.0), (2.0 * i, 0.0, 0.0), is_magnetic=True) for i in range(2)]
        nucleus = eq.CrystalSite(2, "Cl2", "Cl", (0.2, 0.2, 0.0), (1.0, 1.0, 0.0))
        crystal = eq.CrystalStructure(np.diag([5.0, 5.0, 6.0]), [*ions, nucleus])
        model = eq.AbInitioMaterialModel(
            "two ions", crystal, exchange_bonds=[eq.ExchangeBond3D(0, 1, (0, 0, 0), 20.0 * np.eye(3))],
            hyperfine_couplings=[eq.HyperfineCouplingEntry(2, a * np.eye(3), spin_site_index=i) for i, a in enumerate((1.0, 0.4))],
            efg_sites={2: eq.EFGSiteData.from_efg_tensor(2, "35Cl", np.diag([0.1, 0.1, -0.2]), unit="hartree_au")},
        )  # fmt: skip
        with recorded_grids() as used:
            found = model.simulate_many_body_nmr(2, [300.0], supercell=(1, 1, 1), bc="open", compute_moriya_t1=True)
        np.testing.assert_allclose(used, [(0.4, 0.004, 7.0)] * len(used))  # with the product 2.8 of the two the warning about 1/T1 can be given
        self.assertGreater(found["moriya_t1"]["inv_t1_s_inv"][0], 0.0)

    def test_crystal_field_levels(self):
        """Two Yb3+ ions with doublets 54 meV apart: with the former step these transitions lie above pi / dt."""
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        self.assertGreater(ion.energies_meV[2], 50.0)
        lattice = eq.LocalMultipletExpansion.from_angular_momentum_exchange(
            ion, keep=4, num_sites=2, bonds=[(0, 1, "nn")], bond_j_tensors_meV={"nn": np.diag([0.3, 0.2, 0.4])}
        )
        moments, one = lattice.moment_ops_keep_muB, np.eye(4)
        operators = [(np.kron(m, one) + np.exp(-1j * Q) * np.kron(one, m)) / math.sqrt(2.0) for m in moments]
        levels = np.linalg.eigh(lattice.build_dense_hamiltonian_meV())
        omegas = np.linspace(-90.0, 90.0, 91)
        for method in ("exact_lehmann", "barthel_tfd"):
            for given in ({}, {"t_max_meV_inv": 6.0, "dt_meV_inv": 0.08}):
                with self.subTest(method=method, given=given), recorded_grids() as used:
                    result = lattice.solve(
                        [300.0], method="ftlm", compute_dynamics=True, dynamics_method=method, q_vectors=[[Q]], omegas_meV=omegas,
                        source_sites="all", chi_cool=32, chi_dyn=32, **given,
                    )  # fmt: skip
                    window, step, _ = used[-1]
                    window = round(window / step) * step
                    exact = spectrum(*levels, operators, 300.0, window, result.eta_broadening_meV, omegas)
                    error = np.abs(result.sqw_total[0, 0] - exact).max() / exact.max()
                    if given:
                        self.assertGreater(error, 0.5)
                    else:
                        self.assertLess(error, 6.0e-3)

    def test_sum_over_levels(self):
        """The sum over pairs of levels without an array of times x levels x levels."""
        rng = np.random.default_rng(5)
        weights = rng.normal(size=(2, 7, 4)) + 1j * rng.normal(size=(2, 7, 4))
        e_n, e_m, times = rng.normal(size=7), rng.normal(size=4), np.linspace(0.0, 3.0, 11)
        direct = np.einsum("anm,tnm->at", weights, np.exp(1j * times[:, None, None] * (e_n[:, None] - e_m[None, :])))
        np.testing.assert_allclose(thermo_dynamics._sum_over_levels(weights, e_n, e_m, times), direct, atol=1.0e-13)

    def test_live_view_of_a_divided_step(self):
        """The numbers of steps done and of all steps are counted in the same steps."""
        dynamics("gates", SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=10.0), 80.0, np.array([0.0]), dt_meV_inv=0.06)
        shot = Snapshot(Root()["active"])
        self.assertEqual(len(shot.times_meV_inv), shot.total_time_steps)
        for done in shot.completed_time_steps:
            self.assertIn(shot.total_time_steps - done, (0, 1))
        self.assertAlmostEqual(shot.times_meV_inv[-1], 0.78, places=9)


class TestOtherSpectra(unittest.TestCase):
    """Further functions whose default times or frequencies were made for energies of about 1, found by scaling all energies by 40."""

    COUPLINGS = np.array([1.0, 0.85, 1.15, 0.23])  # Jx, Jy, Jz, kappa; the ground state of 8 spins is unique and without fluxes

    def kitaev(self, scale):
        """The model with eight spins; its lines from the ground state with the weights of s^z_0 and of s^z_0 (s^z_0 + s^z_1)."""
        jx, jy, jz, kappa = scale * self.COUPLINGS
        neighbour = {}
        for r1, r2 in np.ndindex(2, 2):
            for axis, (d1, d2) in enumerate(((1, 0), (0, 1), (0, 0))):
                a, b = 2 * (2 * r1 + r2), 2 * (2 * ((r1 + d1) % 2) + (r2 + d2) % 2) + 1
                neighbour[a, axis], neighbour[b, axis] = b, a
        bonds = [(a, neighbour[a, k], -4.0 * j * np.diag(np.eye(3)[k])) for a in range(0, 8, 2) for k, j in enumerate((jx, jy, jz))]
        triples = [(-8.0 * kappa, [(neighbour[j, a], a), (j, c), (neighbour[j, b], b)]) for j in range(8) for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1))]
        cluster = ref.SpinCluster(8, bonds, products=triples)
        e, v = cluster.eigh()
        s0, s1 = (2.0 * v.conj().T @ cluster.spin(i, 2) @ v[:, 0] for i in (0, 1))
        model = eq.KitaevHoneycombModel(2, 2, jx=jx, jy=jy, jz=jz, kappa=kappa)
        return model, e - e[0], np.abs(s0) ** 2, np.real(np.conj(s0) * (s0 + s1))

    @staticmethod
    def off(result, omegas, lines, weights, eta):
        lorentz = eta / np.pi / ((omegas[:, None] - lines) ** 2 + eta**2)
        return max(np.abs(result[key] - lorentz @ w).max() / (lorentz @ w).max() for key, w in zip(("s_local", "s_q0"), weights))

    def test_kitaev_spectrum(self):
        # analytic: the cut of the time integral at t_max leaves exp(-eta t_max) = 1.8 % of a line
        limit = 1.05 * math.exp(-4.0)
        for scale in (0.02, 1.0, 10.0, 40.0):
            model, lines, *weights = self.kitaev(scale)
            omegas = np.unique(np.concatenate([np.linspace(-2.0, 9.0, 551) * scale, lines[weights[0] > 1.0e-3]]))
            usual = 0.08 * 1.15 * scale
            for given, eta in (({}, usual), (dict(eta=0.05 * scale), 0.05 * scale), (dict(n_times=9), usual), (dict(t_max=40.0 / scale, eta=0.1 * scale, n_times=30), 0.1 * scale)):
                with self.subTest(scale=scale, **given):
                    result = model.dynamical_structure_factor(omegas, **given)
                    self.assertLess(self.off(result, omegas, lines, weights, eta), limit)
                    self.assertEqual(len(result["times"]), given.get("n_times", 400))
                    np.testing.assert_allclose(result["s_aa_t"], [np.sum(weights[0] * np.exp(-1j * lines * t)) for t in result["times"]], atol=1.0e-9)
            for low, high in ((-60.0, -40.0), (-1.0, 0.2), (40.0, 60.0)) if scale in (0.02, 10.0) else ():  # no line there, with few times or many
                few, many = (model.dynamical_structure_factor(np.linspace(low, high, 61) * scale, n_times=n)["s_q0"] for n in (9, 801))
                # analytic: the images of the lines stay 50 broadenings away, where a line has 1 / 2500 of its height
                np.testing.assert_allclose(few, many, atol=5.0 / 2500.0 / (np.pi * usual))
            if scale == 10.0:  # the former default times, and the plain sum over them
                t = np.linspace(0.0, 50.0, 400)
                c = model.dynamical_spin_correlations(t)[0] * np.exp(-0.08 * t) * t[1]
                c[[0, -1]] *= 0.5
                former = {"s_local": np.real(np.exp(1j * np.outer(omegas, t)) @ c) / np.pi}
                self.assertGreater(self.off(former, omegas, lines, weights[:1], 0.08), 0.1)

    def test_default_times_of_the_kitaev_spectrum(self):
        omegas = np.linspace(-6.0, 9.0, 31)
        small = eq.KitaevHoneycombModel(3, 3, jx=1.0, jy=0.7, jz=0.9, kappa=0.1)
        a, b = small.dynamical_structure_factor(omegas), small.dynamical_structure_factor(omegas, t_max=50.0, n_times=400, eta=0.08)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        for factor in (20.0, 0.02):
            scaled = eq.KitaevHoneycombModel(3, 3, jx=factor, jy=0.7 * factor, jz=0.9 * factor, kappa=0.1 * factor)
            np.testing.assert_allclose(factor * scaled.dynamical_structure_factor(factor * omegas)["s_q0"], a["s_q0"], atol=1.0e-9)
            with mock.patch.object(np.linalg, "slogdet", wraps=np.linalg.slogdet) as determinants:  # the steps that follow the phase scale, too
                small.dynamical_structure_factor(omegas)
                usual = determinants.call_count
                scaled.dynamical_structure_factor(factor * omegas)
            self.assertGreater(usual, 400)
            self.assertAlmostEqual(determinants.call_count / (2 * usual), 1.0, delta=0.01)
        large = eq.KitaevHoneycombModel(3, 3, jx=20.0, jy=14.0, jz=18.0, kappa=2.0)
        for given, window in ((dict(eta=0.2), 20.0), (dict(eta=10.0), 2.5), (dict(t_max=7.0), 7.0)):
            self.assertAlmostEqual(large.dynamical_structure_factor(omegas, **given)["times"][-1], window, places=9)
        middle = eq.KitaevHoneycombModel(3, 3, jx=4.0, jy=3.0, jz=2.0)
        for window, eta in ((60.0, 0.08), (40.0, 0.1), (5.0, 0.32)):  # the broadening that belongs to a given window
            a, b = middle.dynamical_structure_factor(omegas, t_max=window), middle.dynamical_structure_factor(omegas, t_max=window, eta=eta)
            np.testing.assert_allclose(a["s_q0"], b["s_q0"], rtol=1.0e-12, err_msg=str(window))
        weak = eq.KitaevHoneycombModel(3, 3, jx=0.1, jy=0.1, jz=0.1)
        for eta, window in ((0.2, 50.0), (0.008, 500.0), (0.004, 1000.0)):
            self.assertAlmostEqual(weak.dynamical_structure_factor(omegas, eta=eta)["times"][-1], window, places=9)
        for window, eta in ((40.0, 0.08), (100.0, 0.04), (1000.0, 0.008)):
            a, b = weak.dynamical_structure_factor(omegas, t_max=window), weak.dynamical_structure_factor(omegas, t_max=window, eta=eta)
            np.testing.assert_allclose(a["s_q0"], b["s_q0"], rtol=1.0e-12, err_msg=str(window))
        triple = eq.KitaevHoneycombModel(3, 3, jx=0.5, jy=0.5, jz=0.5, kappa=-10.0)
        self.assertAlmostEqual(triple.dynamical_structure_factor(omegas)["times"][-1], 5.0, places=9)
        for wrong in (dict(t_max=math.nan), dict(t_max=math.inf), dict(t_max=0.0), dict(eta=math.nan), dict(eta=-0.1), dict(n_times=7)):
            with self.subTest(**wrong), self.assertRaises(ValueError):
                small.dynamical_structure_factor(omegas, **wrong)
        with self.assertRaises(ValueError):
            small.dynamical_structure_factor([0.0, math.nan])

    @staticmethod
    def flux_quench(model):
        """The Majorana matrices of a model without fluxes and with the gauge variable of its first z bond (a, b) reversed; a, b, this variable."""
        a, b, bond = model.bonds_by_type["z"][0]
        u = model.uniform_flux_bonds(model.lowest_physical_twist())
        reversed_bond = np.where(np.arange(u.size) == bond, -u, u)
        return model.majorana_matrix(u), model.majorana_matrix(reversed_bond), a, b, float(u[bond])

    @staticmethod
    def quench_by_hand(k0, k1, a, b, u):
        """
        The Majorana operators c_j as matrices of 2^(P / 2) states (Jordan-Wigner), and H = i / 2 sum_jl k_jl c_j c_l. Returns the levels of H1 above
        the ground state M0 of H0, and their weights in L(t) = <M0| M0(t)>, <c_a c_a(t)> and -i u <c_a c_b(t)>, each a sum of exp(-i E t).
        """
        states = np.arange(1 << (len(k0) // 2))
        operators = []
        for site in range(len(k0) // 2):
            bit = 1 << site
            string = 1.0 - 2.0 * (np.bitwise_count(states & (bit - 1)) % 2)
            operators += [(bit, string + 0.0j), (bit, string * np.where(states & bit, -1.0j, 1.0j))]
        hamiltonians = [np.zeros((states.size, states.size), dtype=complex) for _ in range(2)]
        for h, k in zip(hamiltonians, (k0, k1)):
            for i, j in zip(*np.nonzero(k)):
                (flip, sign), (other, factor) = operators[i], operators[j]
                h[states ^ other ^ flip, states] += 0.5j * k[i, j] * factor * sign[states ^ other]
        levels, vectors = np.linalg.eigh(hamiltonians[0])
        assert levels[1] - levels[0] > 1.0e-3  # one ground state
        ground = vectors[:, 0]
        levels1, vectors1 = np.linalg.eigh(hamiltonians[1])
        parts = [vectors1.conj().T @ ground]
        for flip, sign in (operators[a], operators[b]):
            moved = np.zeros(states.size, dtype=complex)
            moved[states ^ flip] = sign * ground
            parts.append(vectors1.conj().T @ moved)
        return levels1 - levels[0], np.abs(parts[0]) ** 2, np.abs(parts[1]) ** 2, -1.0j * u * np.conj(parts[1]) * parts[2]

    def test_sign_of_the_kitaev_correlations(self):
        """
        The overlap L(t) of the state after a flux quench is the root of a determinant. Where the times pass close to a zero of L, the phase of L^2
        turns by 2 pi between two times; followed as no change, all later values had the other sign, in about 1 of 100 models.
        """
        times = np.linspace(0.0, 50.0, 400)
        for size, couplings in (((3, 3), (0.564, 0.692, -1.0, 0.0)), ((3, 3), (-0.29, -0.594, 1.0, -0.543)), ((3, 2), (1.0, 0.8, 0.9, 0.1))):
            jx, jy, jz, kappa = couplings
            model = eq.KitaevHoneycombModel(*size, jx=jx, jy=jy, jz=jz, kappa=kappa)
            k0, k1, a, b, u = self.flux_quench(model)
            lines, *weights = self.quench_by_hand(k0, k1, a, b, u)
            with self.subTest(couplings=couplings):
                np.testing.assert_allclose([np.sum(weights[0]), np.sum(weights[1])], 1.0, rtol=1.0e-9)
                for given in (times, np.array([31.0, 7.5, 7.5, 0.0, 49.0])):
                    exact = np.exp(-1j * np.outer(given, lines))
                    correlations = model.dynamical_spin_correlations(given)
                    for found, weight in zip(correlations, (weights[1], weights[2], weights[0])):
                        np.testing.assert_allclose(found, exact @ weight, atol=1.0e-9)
                omegas = np.linspace(-1.0, 9.0, 401)
                result = model.dynamical_structure_factor(omegas)
                height = 0.08 / np.pi / ((omegas[:, None] - lines) ** 2 + 0.08**2)
                for key, weight in (("s_local", weights[1]), ("s_q0", np.real(weights[1] + weights[2]))):
                    # analytic: the cut of the time integral at t_max leaves exp(-eta t_max) = 1.8 % of every line
                    left = 1.05 * math.exp(-4.0) * np.abs(weight).sum() / (0.08 * np.pi)
                    np.testing.assert_allclose(result[key], height @ weight, atol=left)
                if size == (3, 3):  # negative control: the phase of L^2, followed in steps of 0.025
                    amplitude = np.exp(-1j * np.outer(np.linspace(0.0, 50.0, 2001), lines)) @ weights[0]
                    followed = np.abs(amplitude) * np.exp(0.5j * np.unwrap(np.angle(amplitude**2)))
                    self.assertLess(np.minimum(np.abs(followed - amplitude), np.abs(followed + amplitude)).max(), 1.0e-9)
                    self.assertGreater(np.abs(followed - amplitude).max(), 1.0)

    def test_lines_of_three_fermions(self):
        """
        With a large kappa, 17 % of the spectrum lies above the lines of one fermion after the flux quench. The step of the times has to keep the
        images of these lines away, too: with few times asked for, it is divided.
        """
        model = eq.KitaevHoneycombModel(3, 3, jx=0.12, jy=-0.1, jz=-0.09, kappa=1.0)
        k0, k1, a, b, u = self.flux_quench(model)
        lines, _, weights, _ = self.quench_by_hand(k0, k1, a, b, u)
        one = np.min(lines) + 2.0 * np.max(np.linalg.eigvalsh(1j * k1))
        self.assertGreater(np.sum(weights[lines > one + 1.0e-6]), 0.15)
        omegas = np.linspace(-1.0, 9.0, 501)
        spectrum = (0.08 / np.pi / ((omegas[:, None] - lines) ** 2 + 0.08**2)) @ weights
        for n_times in (9, 400):
            found = model.dynamical_structure_factor(omegas, n_times=n_times)["s_local"]
            self.assertLess(np.max(np.abs(found - spectrum)) / np.max(spectrum), 1.05 * math.exp(-4.0))  # analytic: what the last time leaves
        t = np.linspace(0.0, 50.0, 8 * math.ceil(50.0 / 8.0 * (10.0 + 4.0) / (2.0 * np.pi)) + 1)  # negative control: the step for the lines of one fermion
        c = (np.exp(-1j * np.outer(t, lines)) @ weights) * np.exp(-0.08 * t) * t[1]
        c[[0, -1]] *= 0.5
        folded = np.real(np.exp(1j * np.outer(omegas, t)) @ c) / np.pi
        self.assertGreater(np.max(np.abs(folded - spectrum)) / np.max(spectrum), 2.0 * math.exp(-4.0))

    def test_sign_of_the_correlations_in_three_dimensions(self):
        """The same for the hyperhoneycomb model, whose states are too many: L(t) is a smooth function, and its values do not depend on the list of times."""
        model = eq.KitaevHyperhoneycomb3D(2, 2, 2, jx=0.354, jy=0.313, jz=-1.0)
        k0, k1, *_ = self.flux_quench(model)
        step = 0.025
        fine = np.arange(401) * step
        *correlations, amplitude = model.dynamical_spin_correlations(fine)
        # analytic: |L''| <= <(H1 - H0)^2> = (2 J_z)^2 for a sum of exp(-i E t) with positive weights; a wrong sign would be a jump by 2 |L|
        np.testing.assert_allclose(0.5 * np.abs(k1 - k0).sum(), 2.0, rtol=1.0e-12)
        bend = np.abs(np.diff(amplitude, 2)) / step**2
        self.assertAlmostEqual(amplitude[0], 1.0, places=12)
        self.assertAlmostEqual(2.0 * (1.0 - amplitude[1].real) / step**2, 4.0, delta=0.02)
        self.assertLess(bend.max(), 4.0 * (1.0 + 1.0e-6))
        for found, right in zip(model.dynamical_spin_correlations(fine[::10]), (*correlations, amplitude)):
            np.testing.assert_allclose(found, right[::10], atol=1.0e-9)
        nearest = int(np.argmin(np.abs(amplitude)))  # negative control: the times pass a zero of L at a distance of a few hundredths
        self.assertLess(np.abs(amplitude[nearest]), 0.05)
        wrong = np.where(np.arange(fine.size) > nearest, -amplitude, amplitude)
        self.assertGreater(np.abs(np.diff(wrong, 2)).max() / step**2, 5.0 * 4.0)

    def test_low_energy_weight_of_the_impurity(self):
        """It is the integral of the spectrum over the window, also where the lines are narrower than the steps of the printed frequencies."""
        for scale, sites in ((1.0, 5), (10.0, 6), (40.0, 6), (40.0, 5)):
            u, v = 4.0 * scale, 0.6 * scale
            model = SpinModelSpec("anderson_impurity_1d", n_sites=sites, t=scale, U=u, V_hyb=v, eps_f=-0.4 * u).to_impurity_model()
            for cpp in (True, False) if HAS_CPP else (False,):
                with self.subTest(scale=scale, sites=sites, cpp=cpp):
                    result = model.exact_sector_ed(use_cpp=cpp)
                    w = result["kondo_low_energy_window"]
                    inside = model.exact_sector_ed(use_cpp=cpp, omega_min=-w, omega_max=w, num_omega=20001)
                    # definition: integral of the spectrum between -w and w
                    integral = np.trapezoid(inside["spectral_A_imp"], inside["omega_grid"])
                    self.assertAlmostEqual(result["kondo_low_energy_weight"] / integral, 1.0, places=4)
                    self.assertAlmostEqual(inside["kondo_low_energy_weight"], result["kondo_low_energy_weight"], places=12)
                    if (scale, sites) == (40.0, 6):  # the former sum over the printed frequencies
                        grid, a = np.array(result["omega_grid"]), np.array(result["spectral_A_imp"])
                        self.assertGreater(abs(np.sum(a[np.abs(grid) <= w]) * (grid[1] - grid[0]) / integral - 1.0), 0.2)

    def test_frequency_windows_of_two_comparisons(self):
        """A comparison of spectra says nothing if the lines lie outside of its window."""
        module = importlib.import_module("equipoise.analytic_continuation")
        for level in (-10.0, -2.0):  # the lines of the impurity lie at about `level` and `level` + U
            with mock.patch.object(module, "solve_finite_t_anderson_impurity", wraps=module.solve_finite_t_anderson_impurity) as called:
                wide = eq.benchmark_analytic_continuation_on_impurity(U_f_meV=20.0, eps_f_meV=level, eta_broadening_meV=0.25)
            self.assertLessEqual(np.max(np.diff(called.call_args.kwargs["omegas_meV"])), 0.25 / 5.0 + 1.0e-9)
            self.assertGreater(wide["exact_zero_moment"], 0.95)
            self.assertTrue(level == -2.0 or (wide["resolves_model_change"]["nevanlinna"] and wide["resolves_model_change"]["pade"]))
        self.assertLess(eq.benchmark_analytic_continuation_on_impurity(U_f_meV=20.0, eps_f_meV=-10.0, w_max_meV=6.0)["exact_zero_moment"], 0.1)
        for kw, reach in (
            ({}, 5.0),
            (dict(U_f_meV=160.0, t_bath_meV=40.0, V_hyb_meV=18.0, low_temperature_K=2.0), 80.0),
            (dict(U_f_meV=4.0, V_hyb_meV=12.0), 15.0),  # the lines of the impurity lie at about +-V
            (dict(U_f_meV=4.0, t_bath_meV=6.0, V_hyb_meV=9.0), 15.0),
            (dict(U_f_meV=4.0, t_bath_meV=12.0, V_hyb_meV=6.0), 24.0),  # those of the bath at +-2 t
        ):
            with mock.patch.object(eq.dmft, "solve_finite_t_anderson_impurity", wraps=eq.dmft.solve_finite_t_anderson_impurity) as called:
                result = eq.compare_finite_t_impurity_with_zero_t_lanczos(**kw)
            grid = called.call_args.kwargs["omegas_meV"]
            self.assertLessEqual(max(grid[0], -grid[-1]), -reach)
            level, hopping, mixing = 0.5 * kw.get("U_f_meV", 4.0), kw.get("t_bath_meV", 1.0), kw.get("V_hyb_meV", 0.45)
            self.assertAlmostEqual(grid[-1], max(5.0, max(level, 2.0 * hopping) + mixing + 2.5), delta=0.05)  # definition: see its description
            self.assertLessEqual(np.max(np.diff(grid)), 0.05 + 1.0e-9)
            self.assertLess(result["retarded_greens_max_abs_diff"], 1.0e-9)
            spectrum = eq.solve_finite_t_anderson_impurity(*called.call_args.args, **called.call_args.kwargs).spectral_A_f_per_meV[0]
            self.assertGreater(np.trapezoid(spectrum, grid), 0.95)  # analytic: the whole weight is 1


class TestListsOfFrequencies(unittest.TestCase):
    """Lists of frequencies that hold one value, and the default ones of ions."""

    def setUp(self):
        self.ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})  # four doublets up to 103 meV
        doublet = [np.pad(m, (0, 2)) for m in ref.spin_matrices(1)]  # the lowest two of four levels
        self.lattice = eq.LocalMultipletExpansion(
            self.ion, d_keep=4, num_sites=2, bonds=[(0, 1, "nn")], bond_exchange_ops_meV={"nn": 0.5 * sum(np.kron(m, m) for m in doublet)}
        )

    def test_default_frequencies_of_ions(self):
        """They lie at most 0.4 widths apart and reach beyond the highest level, for a lattice of ions as for a single one."""
        for name, result, highest in (
            ("lattice", self.lattice.solve([30.0], method="exact_lehmann", compute_dynamics=True, q_vectors=[[0.0]]), np.ptp(self.ion.energies_meV[:4])),
            ("single ion", eq.single_ion_cef_lehmann_response(self.ion, 30.0), np.ptp(self.ion.energies_meV)),
        ):
            with self.subTest(name):
                step = np.diff(result.omegas_meV)
                self.assertLessEqual(step.max(), 0.4001 * result.eta_broadening_meV)  # definition: at most 0.4 widths apart
                self.assertGreater(min(result.omegas_meV[-1], -result.omegas_meV[0]), 1.2 * highest)
                self.assertGreater(np.ptp(result.omegas_meV) / 240.0, 0.5 * result.eta_broadening_meV)  # negative control: 241 would be too few

    def test_a_single_frequency(self):
        """
        The value at one frequency is that of the same frequency in a longer list. There is no integral over it, so the error of a sum rule
        is not a number. Several functions ended with an error, others called the sum rule exact.
        """
        ring = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=1.0)
        sectors = eq.SectorDecomposition.from_u1_sz(ring)
        lower = eq.InterSectorOperator.u1_spin_lowering_q(sectors, math.pi)
        electrons = eq.SectorDecomposition.from_spec(SpinModelSpec("hubbard_1d", n_sites=3, t=1.0, U=2.0))

        def ions(w):
            result = self.lattice.solve([30.0], method="exact_lehmann", compute_dynamics=True, q_vectors=[[0.0]], omegas_meV=w, eta_broadening_meV=0.6)
            return result.sqw_total[0, 0], None

        def single_ion(w):
            result = eq.single_ion_cef_lehmann_response(self.ion, 30.0, omegas_meV=w, eta_broadening_meV=0.6)
            return result.sqw_total[0], None

        def spins(method):
            def run(w):
                result = eq.SectorResolvedThermalSolver(sectors).solve([10.0], method=method, probe_operator_b=lower, omegas_meV=w)
                return result.sqw_forward[0], result.zeroth_moment_sum_rule_rel_error

            return run

        def greens(method):
            def run(w):
                result = eq.SectorResolvedThermalSolver(electrons).solve_fermionic_greens([10.0], method=method, omegas_meV=w)
                return result.spectral_density_diag[0].sum(axis=-1), result.quadrature_sum_rule_max_abs_error

            return run

        cases = [("ions", ions), ("single ion", single_ion)]
        cases += [(f"{name}, {m}", kind(m)) for name, kind in (("spins", spins), ("electrons", greens)) for m in ("exact_sector_lehmann", "sector_ftlm")]
        for name, run in cases:
            with self.subTest(name), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                (many, whole), (one, alone) = run([0.0, 0.5, 1.0]), run([0.5])
                self.assertEqual(np.shape(one), (1,))
                self.assertGreater(np.ptp(many), 1.0e-3 * np.max(many))
                np.testing.assert_allclose(one[0], many[1], rtol=1.0e-9)
                if whole is not None:
                    self.assertTrue(math.isfinite(float(np.max(whole))))
                    self.assertTrue(math.isnan(float(np.max(alone))))
        torus = SpinModelSpec("kitaev_honeycomb", l1=3, l2=3, Kx=1.0, Ky=1.0, Kz=1.0, bc_x="periodic", bc_y="periodic")
        with self.assertRaisesRegex(ValueError, "at least 2 frequency points"):  # its spectrum is a histogram over the list
            eq.exact_kitaev_majorana_raman(torus, omegas_meV=[0.5])


class TestMemoryOfTheSymmetryCheck(unittest.TestCase):
    @unittest.skipUnless(peak_memory.AVAILABLE, "the peak of the memory is read from /proc")
    def test_stated_memory(self):
        """The memory by which the symmetry check decides whether to run the full solution, against the measured peak."""
        prepare = """
import equipoise as eq
ring = lambda n: eq.SpinModelSpec("heisenberg_xyz_chain", n_sites=n, J=1.0, boundary="periodic")
solve = lambda n: eq.exact_lehmann_dynamical_spin_correlations(ring(n), [8.0], nmr_isotope="63Cu", hyperfine_T_per_muB=1.2, omegas_meV=[0.0])
solve(3)
"""
        measured, stated = peak_memory.peak_mib(prepare, "solve(8)"), _unreduced_dynamics_reference_bytes(256, 8) / 2**20
        self.assertGreater(measured, 0.7 * stated)
        self.assertLess(measured, 1.2 * stated)


if __name__ == "__main__":
    unittest.main()
