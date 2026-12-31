"""Regression tests for the WP64 finding on the time grid of the finite-temperature dynamics (in main before, too).

The default step of 0.08 meV^-1 tells a frequency w only up to pi / 0.08 = 39 meV from w - 2 pi / 0.08, and the default window of 8 meV^-1 is
hundreds of times 1 / J for couplings J of tens of meV: from about J = 3 to 10 meV on, the spectra were wrong without a warning (40 meV: by 80 %
of the maximum). Now the default times follow the couplings and the levels of a site, a coarse step that was given is divided for the two-site
gates, and a warning says when the spectrum reaches above pi / dt.

The reference is a sum over the levels of `exact_reference.SpinCluster` (no import from the package) with the time integral
`S(q, w) = 2 Re int_0^t_max exp(-(eta t)^2 / 2) exp(i w t) <dO(t) dO^+(0)> dt` on a fine grid of its own.
"""

from __future__ import annotations

import contextlib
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
from equipoise import SpinModelSpec, thermo_dynamics  # noqa: E402
from equipoise.cli import main  # noqa: E402
from equipoise.lab import HAS_CPP  # noqa: E402
from equipoise.stm import Root, Snapshot  # noqa: E402
from equipoise.symmetry import SymmetryReducedSolver, _unreduced_dynamics_reference_bytes, verify_symmetry_reduction_against_unreduced  # noqa: E402

KB = ref.KB_MEV_PER_K
FOLDED = "only frequencies up to pi / dt"
Q = 1.9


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


def dynamics(route, spec, temperature, omegas, **options):
    """The result of one of the solvers and its warnings about folded lines."""
    common = dict(q_vectors=[[Q]], omegas_meV=omegas, **options)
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
    return result, [str(w.message) for w in seen if FOLDED in str(w.message)]


@contextlib.contextmanager
def recorded_grids():
    """Times and broadenings `(t_max, dt, eta)` that the runs inside use."""
    used, original = [], thermo_dynamics._EnergyScales.time_grid

    def record(self, *given):
        used.append(original(self, *given))
        return used[-1]

    with mock.patch.object(thermo_dynamics._EnergyScales, "time_grid", record), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield used


class TestTimesOfTheDynamics(unittest.TestCase):
    """The time grid of the finite-temperature spin dynamics on every way to it."""

    def test_spectra_with_default_times(self):
        """The spectra are right for couplings of 1, 10 and 40 meV, and in units of J they are the same."""
        limits = {"exact": 2.0e-3, "symmetry": 2.0e-3, "gates": 2.0e-3, "tpq": 0.1}  # tpq: 60 random states
        for route, limit in limits.items():
            name = "chain" if route == "gates" else "ring"
            one_state = route == "tpq" and not HAS_CPP  # 60 states take minutes in pure Python; a single one is random, but scales with J
            options = {"n_samples": 1, "source_sites": [0], "components": ("z",)} if one_state else {}
            scaled = []
            for j in (1.0, 10.0, 40.0):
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
        """Up to J = 1 meV nothing changes; above, J t stays the same; a given number is kept; a given broadening keeps a window of 3 / eta."""
        rows = (  # J, given, expected window, step and broadening
            (0.3, {}, 8.0, 0.08, 2.6 / 8.0),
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
                    window_of_route = window if window == 6.0 else window * shorter
                    result, _ = dynamics(route, SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=j), 8.0 * j, **options)
                    self.assertAlmostEqual(result.times_meV_inv[-1], window_of_route, delta=0.51 * step)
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

    def test_times_that_make_no_sense(self):
        spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=1.0)
        for route in ("exact", "symmetry", "gates", "tpq"):
            for name in ("t_max_meV_inv", "dt_meV_inv"):
                for value in (0.0, -0.1, float("nan"), float("inf")):
                    with self.subTest(route=route, name=name, value=value):
                        with self.assertRaisesRegex(ValueError, f"{name} must be finite and strictly positive"):
                            dynamics(route, spec, 8.0, np.array([0.0, 1.0]), **{name: value})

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
            expected = (given["t_max_meV_inv"], given["dt_meV_inv"]) if given else (6.0 / j, 0.08 / j)
            np.testing.assert_allclose([u[:2] for u in used], [expected] * len(used), rtol=1.0e-9)
            self.assertGreaterEqual(len(used), 1)

    def test_pipeline_with_several_levels(self):
        """Two doublets of Yb3+ are kept, 54 meV apart: the default step follows this distance, a given one stays."""
        for given in ({}, {"t_max_meV_inv": 0.5, "dt_meV_inv": 0.01}):
            stages = [
                {"stage": "single_ion", "shell": "Yb3+", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}},
                {"stage": "project", "keep": "ground_plus_first_excited"},
                {"stage": "lattice", "family": "multilevel_cef", "n_sites": 2, "boundary": "open", "J_exchange_meV": 0.12},
                {"stage": "observe", "temperatures_K": [300.0], "thermo_method": "ftlm", "dynamics": {"nmr_isotope": "63Cu", **given}},
            ]  # the default method has no time grid
            with self.subTest(given=given), recorded_grids() as used:
                pipeline = eq.run_downfolding_pipeline(stages, strict=False)
            levels = pipeline.single_ion.energies_meV
            self.assertGreater(levels[2], 50.0)
            window, step = np.array([u[:2] for u in used]).T
            if given:
                np.testing.assert_allclose(np.stack([window, step], axis=1), [(0.5, 0.01)] * len(used))
            else:
                np.testing.assert_allclose(window, 6.0)  # the exchange is below 1 meV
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
        np.testing.assert_allclose(used, [(0.2, 0.004, 7.0)] * len(used))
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
