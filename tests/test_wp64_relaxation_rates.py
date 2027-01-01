"""Regression tests for the WP64 findings on 1 / T1, the NV index and the static susceptibility from real-time data.

* Where strong and weak couplings meet, the weak ones decide the relaxation rate. With times and a broadening for the largest coupling only, the
  default 1 / T1 was 7 to 20 times too small (never in main: the error came with the WP64 rule that divides the times by the largest coupling).
* A warning tells when the rate is a property of the default broadening. It rests on a second evaluation with a broader line, not on a ratio of
  energies.
* `chi_kubo_sum_rule_emu_per_mol` of the tensor networks and of TPQ came from the broadened spectrum. For a broadening above the temperature it
  was wrong by any factor (also in main for a given broadening). Now it is an integral over the times.

Independent references: a pair of spins that a strong coupling locks into a singlet does not relax, so it only dilutes the rate of the other
spins; sums over the levels of `exact_reference.SpinCluster`; the closed form of the susceptibility of a single line.
"""

from __future__ import annotations

import math
import os
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise import SpinModelSpec, thermo_dynamics  # noqa: E402
from equipoise.lab import HAS_CPP  # noqa: E402
from equipoise.symmetry import SymmetryReducedSolver  # noqa: E402
from test_wp64_dynamics_times import spectrum  # noqa: E402

KB = ref.KB_MEV_PER_K
NMR = {"nmr_isotope": "63Cu", "hyperfine_T_per_muB": 2.5}
SET_BY_ETA = "is set by the default broadening"


def solve(route, spec, temperature, **options):
    """The result of one of the solvers, and its warnings about rates and times."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        if route == "symmetry":
            result = SymmetryReducedSolver(spec).solve_dynamical_correlations([temperature], **options)
        elif route == "tpq":
            result = eq.run_tpq_dynamical_correlations(spec, [temperature], **{"source_sites": "all", **options})
        elif route == "exact":
            result = eq.run_finite_t_spin_dynamics(spec, [temperature], method="exact_lehmann", **options)
        else:
            result = eq.run_finite_t_spin_dynamics(spec, [temperature], method="barthel_tfd", source_sites="all", chi_cool=64, chi_dyn=64, **options)
    return result, [str(w.message) for w in seen if SET_BY_ETA in str(w.message) or "are short for the temperature" in str(w.message)]


def scales_of(spec):
    return thermo_dynamics._EnergyScales.of(thermo_dynamics._extract_purification_hamiltonian(spec, energy_scale_meV=1.0))


class TestRelaxationRates(unittest.TestCase):
    """1 / T1 and the NV index with default times."""

    def test_a_locked_pair_only_dilutes_the_rate(self):
        """Spins 0 and 1 with J = 1 meV beside a pair that 40 meV lock into a singlet: the rate is half of that without the second pair."""
        temperature = 20.0
        alone = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 1.0)])
        both = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=[(0, 1, 1.0), (2, 3, 40.0)])
        for route in ("exact", "symmetry", "gates", "tpq") if HAS_CPP else ("exact", "symmetry"):
            with self.subTest(route=route):
                more = {"n_samples": 400} if route == "tpq" else {}  # tpq: four low states, so a standard error of 1 / sqrt(4 * 400)
                result, _ = solve(route, both, temperature, **NMR, **more)
                shorter = 6.0 / 8.0 if route == "tpq" else 1.0  # its default window is 6 / J
                reached = min(8.0 * shorter, 1000 * 0.002) if route in ("gates", "tpq") else 8.0  # 1000 steps; the exact solvers take longer ones
                self.assertAlmostEqual(result.times_meV_inv[-1], reached, delta=0.05)
                self.assertAlmostEqual(result.nmr_eta_broadening_meV, 2.6 / reached, delta=1.0e-2)
                self.assertAlmostEqual(result.eta_broadening_meV, 2.6 / (0.2 * shorter), places=6)  # that of the spectrum: 8 / J for J = 40
                same = dict(t_max_meV_inv=result.times_meV_inv[-1], eta_broadening_meV=result.nmr_eta_broadening_meV)
                half = 0.5 * solve("exact", alone, temperature, **NMR, **same)[0].nmr_inv_t1_s_inv[0]
                self.assertAlmostEqual(result.nmr_inv_t1_s_inv[0] / half, 1.0, delta=0.12 if route == "tpq" else 2.0e-3)
                later = result.compute_nmr_t1(isotope="63Cu", hyperfine_T_per_muB=2.5)["inv_t1_s_inv"][0]
                self.assertAlmostEqual(later / result.nmr_inv_t1_s_inv[0], 1.0, places=9)
                self.assertEqual(result.to_summary_dict()["nmr_t1"]["eta_broadening_meV"], result.nmr_eta_broadening_meV)
        # Negative control: with the window of the strong pair, and its broadening for the rate as well, the rate is far too small.
        former, _ = solve("exact", both, temperature, t_max_meV_inv=0.2, dt_meV_inv=0.002, **NMR)
        slow, _ = solve("exact", both, temperature, **NMR)
        self.assertLess(former.nmr_inv_t1_s_inv[0], 0.1 * slow.nmr_inv_t1_s_inv[0])

    def test_ions(self):
        """The same for a lattice of Yb3+ ions, whose 1 / T1 is a sum over the levels."""
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        expand = lambda **more: eq.LocalMultipletExpansion.from_angular_momentum_exchange(ion, keep=2, **more)  # noqa: E731
        s = ref.spin_matrices(1)
        unit = expand(num_sites=2, bonds=[(0, 1, "nn")], bond_j_tensors_meV={"nn": np.eye(3)}).bond_exchange_ops_meV["nn"]
        parts = [np.trace(np.kron(a, a) @ unit).real / 0.25 for a in s]  # of J_i.J_j in the lowest doublet: sum_a c_a S_a S_a
        isotropic = np.diag(1.0 / np.array(parts))  # meV: with it the exchange of two doublets is S_i.S_j
        tensors, rates, temperature = {"weak": 0.5 * isotropic, "strong": 25.0 * isotropic}, [], 1.5 / KB
        for sites, bonds in ((2, [(0, 1, "weak")]), (4, [(0, 1, "weak"), (2, 3, "strong")])):
            lattice = expand(num_sites=sites, bonds=bonds, bond_j_tensors_meV=tensors)
            np.testing.assert_allclose(np.ptp(np.linalg.eigvalsh(lattice.bond_exchange_ops_meV["weak"])), 0.5, rtol=1.0e-6)
            result = lattice.solve([temperature], method="exact_lehmann", compute_dynamics=True, **NMR)
            rates.append(result.nmr_inv_t1_s_inv[0])
            self.assertAlmostEqual(result.nmr_eta_broadening_meV, 0.2 * 0.5, places=6)  # definition: a fifth of the coupling that decides
        self.assertAlmostEqual(rates[1] / (0.5 * rates[0]), 1.0, places=3)
        self.assertAlmostEqual(result.eta_broadening_meV, 0.2 * 25.0, places=6)  # the spectrum: of the largest coupling
        wide = lattice.solve([temperature], method="exact_lehmann", compute_dynamics=True, eta_broadening_meV=result.eta_broadening_meV, **NMR)
        self.assertLess(wide.nmr_inv_t1_s_inv[0], 0.1 * rates[1])  # negative control: the broadening of the spectrum

    def test_couplings_that_decide_the_rate(self):
        """The weakest of: the strongest coupling of every spin (its second component), and what ties pairs and groups of three to other spins."""
        custom = lambda n, bonds: SpinModelSpec("custom_spin_lattice", n_sites=n, custom_bonds=bonds)  # noqa: E731
        leg = lambda first: [(first + i, first + i + 1, 2.0) for i in range(3)]  # noqa: E731
        rungs = [(i, i + 4, 0.1) for i in range(4)]
        ring = dict(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic")
        rows = (  # model, coupling that decides the rate [meV], largest coupling [meV]
            (SpinModelSpec(**ring, J=1.7), 1.7, 1.7),
            (SpinModelSpec("spin1_haldane_chain", n_sites=4, J=1.3, D=0.4), 1.3, 1.3),
            (SpinModelSpec(**ring, Jx=0.3, Jy=0.3, Jz=2.0), 0.3, 1.15),
            (SpinModelSpec(**ring, Jx=1.0, Jy=0.5, Jz=0.0), 0.5, 0.75),
            (SpinModelSpec(**ring, Jx=0.0, Jy=0.0, Jz=2.0, hx=0.3), 1.0, 1.0),  # Ising: only the field flips spins, the exchange counts as usual
            (SpinModelSpec("kitaev_honeycomb", l1=2, l2=2, Kx=1.0, Ky=1.0, Kz=1.0), 0.5, 0.5),  # every bond Ising-like, the site is not
            (SpinModelSpec("shastry_sutherland_2d", l1=2, l2=2, J=0.3, J_prime=1.0), 1.0, 1.0),  # square lattice of J_prime
            (SpinModelSpec("shastry_sutherland_2d", l1=2, l2=2, J=1.0, J_prime=0.3), 0.3, 1.0),  # J holds pairs together
            (custom(4, [(0, 1, 1.0), (2, 3, 40.0)]), 1.0, 40.0),
            (custom(6, [(0, 1, 30.0), (1, 2, 30.0), (3, 4, 30.0), (4, 5, 30.0), (2, 3, 1.5)]), 1.5, 30.0),  # two groups of three
            (custom(8, leg(0) + leg(4) + rungs), 2.0, 2.0),  # two chains of four relax by themselves
            (custom(5, leg(0) + [(3, 4, 0.1)]), 0.1, 2.0),  # but not the fifth spin
            (custom(6, leg(0) + [(4, 5, 2.0), (3, 4, 0.1)]), 0.1, 2.0),  # nor a pair of spins beside them
            (SpinModelSpec("tj_lattice", l1=4, l2=1, t=1.0, J=0.4), 1.0, 1.0),
            (SpinModelSpec("tj_lattice", l1=4, l2=1, t=0.2, J=0.5), 0.5, 0.5),  # of a bond of two terms, the stronger one
            (SpinModelSpec("tj_lattice", n_sites=4, custom_hoppings=[(0, 1, 1.0), (1, 2, 0.2), (2, 3, 1.0)], J=0.0), 0.2, 1.0),
            (custom(2, []), 0.0, 0.0),
        )
        for spec, slow, largest in rows:
            with self.subTest(spec=spec.family, slow=slow):
                scales = scales_of(spec)
                self.assertAlmostEqual(scales.slow, slow, places=9)
                self.assertAlmostEqual(scales.coupling, largest, places=9)
        turned = np.array([[2.0, 1.0, 2.0], [-2.0, 2.0, 1.0], [-1.0, -2.0, 2.0]]) / 3.0  # a rotation of the axes of spin 0 only
        bond = turned @ np.diag([0.3, 0.3, 2.0])
        self.assertAlmostEqual(scales_of(custom(3, [(0, 1, bond), (1, 2, np.diag([0.3, 0.3, 2.0]))])).slow, 0.3, places=9)
        # An exchange of ions may contain a field of one ion on the other: it is no coupling. XX with 1 meV, ZZ with 0.3 meV, and such a field.
        x, _, z = ref.spin_matrices(1)
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        shifted = np.kron(x, x) + 0.3 * np.kron(z + np.eye(2), z + np.eye(2))
        lattice = eq.LocalMultipletExpansion(ion, d_keep=2, num_sites=2, bonds=[(0, 1, "pair")], bond_exchange_ops_meV={"pair": shifted})
        extracted = lattice.to_extracted_purification_hamiltonian(include_metadata_van_vleck=False)
        self.assertAlmostEqual(thermo_dynamics._slow_coupling_of_low_levels(extracted), 0.3, places=9)
        # Four low levels: J is that of J S_i.S_j for the spin 3/2. The quartet of Ce3+ in a cubic field, as such a spin.
        quartet = eq.solve_single_ion({"shell": "4f1", "crystal_field": {"B40": -0.5, "B44": -2.5}})
        self.assertLess(np.ptp(quartet.energies_meV[:4]), 1.0e-9)
        product = sum(np.kron(a, a) for a in ref.spin_matrices(3))
        chain = dict(d_keep=4, num_sites=3, bonds=[(0, 1, "strong"), (1, 2, "weak")], bond_exchange_ops_meV={"strong": 10.0 * product, "weak": 0.5 * product})
        extracted = eq.LocalMultipletExpansion(quartet, **chain).to_extracted_purification_hamiltonian(include_metadata_van_vleck=False)
        self.assertAlmostEqual(thermo_dynamics._slow_coupling_of_low_levels(extracted), 0.5, places=9)

    def test_grid_for_a_rate(self):
        """Window, step and broadenings for a largest coupling of 40 meV and a weak one."""
        window, step, no_eta = thermo_dynamics._DefaultFloat(8.0), thermo_dynamics._DefaultFloat(0.08), None
        scales = lambda slow: thermo_dynamics._EnergyScales(40.0, 0.0, 120.0, 40.0, slow)  # noqa: E731
        longer = 2.0 * math.pi / (160.0 + 240.0 + 130.0)  # definition: lines up to 160, default frequencies up to 6 J, ten widths of 2.6 / 0.2 apart
        rows = (  # weak coupling, arguments, options, expected (window, step, broadening of the spectrum, of the rate)
            (40.0, (window, step, no_eta), {"rate": True}, (0.2, 0.002, None, None)),
            (10.0, (window, step, no_eta), {"rate": True}, (0.8, 0.002, 13.0, 3.25)),
            (10.0, (window, step, no_eta), {"rate": False}, (0.2, 0.002, None, None)),
            (0.5, (window, step, no_eta), {"rate": True}, (2.0, 0.002, 13.0, 1.3)),  # 1000 steps
            (0.5, (window, step, no_eta), {"rate": True, "span": 160.0}, (1000.0 * longer, longer, 13.0, 2.6 / (1000.0 * longer))),
            (2.0, (window, step, no_eta), {"rate": True, "span": 160.0}, (4.0, longer, 13.0, 2.6 / 4.0)),
            (2.0, (window, step, no_eta, [50.0, -150.0]), {"rate": True, "span": 160.0}, (4.0, 2.0 * math.pi / (160.0 + 150.0 + 130.0), 13.0, 0.65)),
            (0.5, (window, 0.004, no_eta), {"rate": True, "span": 160.0}, (4.0, 0.004, 13.0, 0.65)),  # a given step stays
            (0.5, (0.3, step, no_eta), {"rate": True}, (0.3, 0.002, None, None)),  # a given window stays
            (0.5, (window, step, 20.0), {"rate": True}, (0.2, 0.002, 20.0, 20.0)),  # a given broadening stays
            (10.0, (window, step, thermo_dynamics._DefaultFloat(0.3)), {"rate": True}, (0.8, 0.002, 12.0, 3.0)),
            (0.0, (window, step, no_eta), {"rate": True}, (0.2, 0.002, None, None)),
        )
        for slow, given, options, expected in rows:
            with self.subTest(slow=slow, given=given, options=options):
                found = scales(slow).time_grid(*given, **options)
                for value, want in zip(found, expected):
                    if want is None:
                        self.assertIsNone(value)
                    else:
                        self.assertAlmostEqual(value / want, 1.0, places=9)

    def test_warning_is_measured(self):
        """The warning gives the exponent of the rate in the broadening, and comes only if the rate nearly follows the broadening."""
        cases = (  # number of spins, temperature [J], periodic, words of the warning
            (2, 5.0, False, "sharp levels of a small group"),
            (3, 5.0, True, "sharp levels of a small group"),
            (4, 5.0, False, None),
            (8, 5.0, True, None),
            (6, 1.0, True, None),
            (6, 0.15, True, "tails of lines at higher frequencies"),  # gapped ring far below its gap
        )
        for n, t, periodic, words in cases:
            spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=n, J=1.0, boundary="periodic" if periodic else "open")
            cluster = ref.SpinCluster(n, [(a, b, np.eye(3)) for a, b in ref.chain_bonds(n, periodic)])
            operators = [cluster.spin(i, a) for i in range(n) for a in range(2)]
            for route in ("exact", "symmetry") + (("gates",) if n == 2 else ()) + (("tpq",) if n == 3 and HAS_CPP else ()):
                window = 6.0 if route == "tpq" else 8.0  # definition: the default windows for J = 1 meV; the broadening is 2.6 / window
                narrow, broad = (spectrum(*cluster.eigh(), operators, t / KB, window, eta, np.zeros(1))[0] for eta in (2.6 / window, 3.25 / window))
                exponent = math.log(broad / narrow) / math.log(1.25)
                self.assertEqual(abs(exponent) > 0.7, words is not None)
                with self.subTest(n=n, T=t, route=route):
                    sites = {"source_sites": "all"} if route == "exact" else {}
                    seen = [text for text in solve(route, spec, t / KB, **sites, **NMR)[1] if SET_BY_ETA in text]
                    self.assertEqual(len(seen), 0 if words is None else 1)
                    if words is not None:
                        self.assertIn(words, seen[0])
                        self.assertAlmostEqual(float(seen[0].split("eta^(")[1].split(")")[0]), exponent, delta=0.051)  # two digits
                    for quiet in ({}, {**NMR, "eta_broadening_meV": 0.325}):  # no rate; a broadening that was chosen
                        self.assertEqual([text for text in solve(route, spec, t / KB, **quiet)[1] if SET_BY_ETA in text], [])
        with warnings.catch_warnings(record=True) as seen:  # two temperatures: the worse one is named
            warnings.simplefilter("always")
            eq.run_finite_t_spin_dynamics(spec, [5.0 / KB, 0.15 / KB], method="exact_lehmann", **NMR)
        self.assertEqual([f"T = {0.15 / KB:.4g} K" in str(w.message) for w in seen if SET_BY_ETA in str(w.message)], [True])
        # `compute_nmr_t1` on a run without a rate has only the broadening of the spectrum, and says so where weak couplings decide.
        mixed = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=[*((i, i + 1, 1.0) for i in range(3)), (4, 5, 40.0)])
        for route in ("exact", "symmetry"):
            for run, count in (({}, 1), (NMR, 0), ({"eta_broadening_meV": 13.0}, 0)):
                result, _ = solve(route, mixed, 20.0, **run)
                with self.subTest(route=route, run=run), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    result.compute_nmr_t1("63Cu", hyperfine_T_per_muB=2.5)
                    self.assertEqual(sum(SET_BY_ETA in str(w.message) for w in seen), count)
        # A broadening above the coupling is named although the rate changes only slowly with it: a field keeps the default times short.
        split = SpinModelSpec("heisenberg_xyz_chain", n_sites=6, J=0.01, B_cubic=(0.0, 0.0, 20.0), boundary="periodic")
        result, seen = solve("exact", split, 300.0, **NMR)
        self.assertGreater(result.nmr_eta_broadening_meV, 0.01)
        self.assertEqual([("decide the rate are about 0.01 meV" in text, "of about 0.003" in text) for text in seen], [(True, True)])

    def test_index_of_a_sensor(self):
        """The NV index is that of zero frequency, whether or not this frequency is listed, with the broadening of the rates."""
        lengths = {"lattice_vectors_angstrom": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 9.0]]}
        for route in ("exact", "symmetry", "gates"):
            common = dict(nv_standoff_angstrom=50.0, q_vectors=[[0.5], [-0.5]], eta_broadening_meV=0.3)
            size = dict(n_sites=3) if route == "gates" else dict(n_sites=6, boundary="periodic")
            spec = SpinModelSpec("heisenberg_xyz_chain", J=1.0, metadata=lengths, **size)
            with self.subTest(route=route):
                listed, _ = solve(route, spec, 60.0, omegas_meV=[0.0], **common)
                other, _ = solve(route, spec, 60.0, omegas_meV=[1.0, 2.0], **common)
                self.assertGreater(listed.nv_relaxation_rate_index[0], 0.0)
                self.assertAlmostEqual(other.nv_relaxation_rate_index[0] / listed.nv_relaxation_rate_index[0], 1.0, places=9)
                self.assertGreater(listed.sqw_total[0, 0, 0], 1.3 * other.sqw_total[0, 0, 0])  # negative control: they differ from one another
                self.assertAlmostEqual(listed.nmr_eta_broadening_meV, 0.3, places=12)
                q = thermo_dynamics._scale_q_vectors_to_inv_angstrom(spec, listed.q_vectors)
                want = eq.nv_stray_field_t1_rate(q, listed.sqw_total[0, :, 0], 50.0)["nv_relaxation_rate_index"]
                self.assertAlmostEqual(listed.nv_relaxation_rate_index[0] / want, 1.0, places=9)
        pairs = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=[(0, 1, 1.0), (2, 3, 40.0)], metadata=lengths)
        result, seen = solve("exact", pairs, 20.0, nv_standoff_angstrom=50.0, q_vectors=[[0.5], [-0.5]])
        self.assertAlmostEqual(result.nmr_eta_broadening_meV, 2.6 / 8.0, delta=2.0e-3)
        self.assertEqual(sum(SET_BY_ETA in text for text in seen), 1)  # pairs have sharp levels


class TestBridgeOfASensorAndANucleus(unittest.TestCase):
    """`evaluate_defect_relaxometry_and_nmr_bridge`: both rates from S(q, w) at their frequencies, with the broadening that rates need."""

    def bridge(self, source, temperature=None, **options):
        """Rates of the sensor and of the nucleus [1/s], the warnings of the result, and all warnings."""
        more = {} if temperature is None else {"temperatures_K": (temperature,)}
        quick = dict(wait_times_us=[0.0, 1.0], cw_freqs_MHz=[2870.0], standoff_distance_angstrom=5.0)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            out = eq.evaluate_defect_relaxometry_and_nmr_bridge(source, **{**quick, **more, **options})
        rates = np.array([out["sensor_stray_field_t1_rate_per_s"][0], out["nmr_inv_t1_per_s"][0]])
        self.assertAlmostEqual(1.0e6 * out["sensor_stray_field_t1_rate_per_us"][0] / rates[0], 1.0, places=12)
        return rates, out["warnings"], [str(w.message) for w in seen]

    def test_a_locked_pair_only_dilutes_the_rates(self):
        """A chain of four with J = 1 meV, alone and beside a pair that 60 meV lock into a singlet: 4 / 6 of the rates."""
        sites = [[float(i), 0.0, 0.0] for i in range(6)]
        bonds = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)]
        alone = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=bonds, site_positions=sites[:4])
        both = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=bonds + [(4, 5, 60.0)], site_positions=sites)
        mesh = [[2.0 * math.pi * k / 8, 0.0, 0.0] for k in range(-4, 5)]
        area = {"site_area_angstrom2": 14.44}
        stored = [solve("exact", spec, 20.0, q_vectors=mesh, **NMR)[0] for spec in (alone, both)]
        rates = [self.bridge(result, **area)[0] for result in stored]
        np.testing.assert_allclose(rates[1], rates[0] * 4.0 / 6.0, rtol=2.0e-3)
        # The frequencies that were asked for do not matter (but for the step, which follows them): zero and that of the sensor are far away.
        far = solve("exact", both, 20.0, q_vectors=mesh, omegas_meV=[5.0, 6.0], **NMR)[0]
        np.testing.assert_allclose(self.bridge(far, **area)[0], rates[1], rtol=1.0e-3)
        # A specification gives the rates of its own run.
        np.testing.assert_allclose(self.bridge(both, 20.0, **area)[0], self.bridge(solve("exact", both, 20.0, **NMR)[0], **area)[0], rtol=1.0e-9)
        # Negative control: with the broadening of the spectrum, which follows the strong pair, both rates are far too small, and are named.
        without_a_rate = solve("exact", both, 20.0, q_vectors=mesh)[0]
        wide, named, _ = self.bridge(without_a_rate, **area)
        self.assertTrue(np.all(wide < 0.1 * rates[1]), wide / rates[1])
        for name in ("sensor", "nucleus"):
            self.assertTrue(any(f"Relaxation of the {name}" in text and SET_BY_ETA in text for text in named), named)

    def test_the_rates_scale_with_the_couplings(self):
        """All energies times 10 (also k_B T and the frequency of the sensor): the rates are 10 times smaller."""
        ring = dict(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic")
        one, ten = (self.bridge(SpinModelSpec(**ring, J=j), 20.0 * j, sensor_freq_GHz=2.87 * j)[0] for j in (1.0, 10.0))
        np.testing.assert_allclose(10.0 * ten, one, rtol=1.0e-6)

    def test_warning_is_measured(self):
        """Far above a small cluster only its conserved total spin counts: a sharp line, whose height is that of the broadening."""
        ring = SpinModelSpec("heisenberg_xyz_chain", n_sites=8, boundary="periodic", J=1.0)
        for distance, warned in ((25.0, True), (5.0, False)):
            _, named, seen = self.bridge(ring, 2.0 / KB, standoff_distance_angstrom=distance)
            self.assertEqual(any("Relaxation of the sensor" in text for text in named), warned, named)
            self.assertEqual(any("Relaxation of the sensor" in text for text in seen), warned, seen)
            self.assertFalse(any("Relaxation of the nucleus" in text for text in named), named)
        given = solve("exact", ring, 2.0 / KB, eta_broadening_meV=0.3, **NMR)[0]
        self.assertFalse(any(SET_BY_ETA in text for text in self.bridge(given, standoff_distance_angstrom=25.0)[1]))

    def test_a_result_with_a_spectrum_only(self):
        """A lattice of ions keeps no time functions. The broadening of its spectrum follows the crystal-field levels."""
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        doublet = [np.pad(m, (0, 2)) for m in ref.spin_matrices(1)]  # the lowest two of four levels
        lattice = eq.LocalMultipletExpansion(
            ion,
            d_keep=4,
            num_sites=3,
            bonds=[(0, 1, "nn"), (1, 2, "nn")],
            bond_exchange_ops_meV={"nn": 0.5 * sum(np.kron(m, m) for m in doublet)},
            site_positions=np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
        )
        common = dict(method="exact_lehmann", compute_dynamics=True, q_vectors=[[0.0, 0.0], [math.pi, 0.0], [-math.pi, 0.0]])
        rates = []
        for options, reason in (
            ({"eta_broadening_meV": 0.1, "omegas_meV": [0.0, 0.0119]}, None),
            ({"omegas_meV": [0.0, 0.0119]}, "its broadening is"),
            ({"eta_broadening_meV": 0.1, "omegas_meV": [1.0, 2.0]}, "no frequency near these"),
        ):
            result = lattice.solve([10.0], **common, **options)
            values, named, _ = self.bridge(result, site_area_angstrom2=14.44)
            rates.append(values)
            self.assertEqual(any("has only a spectrum" in text for text in named), reason is not None, named)
            self.assertTrue(reason is None or any(reason in text for text in named), named)
        self.assertTrue(np.all(rates[1] < 0.3 * rates[0]), rates)  # too small, as the warning says


class TestStaticSusceptibility(unittest.TestCase):
    """`chi_kubo_sum_rule_emu_per_mol` of the solvers that know only the correlations in time."""

    def test_single_lines(self):
        """C(t) = a cos(w t) + b: chi = 2 a tanh(beta w / 2) / w + b beta (analytic), for any step that resolves the line."""
        for step, window, accuracy in ((0.08, 8.0, 5.0e-6), (0.5, 8.0, 2.0e-4), (0.01, 8.0, 5.0e-6)):
            times = np.arange(int(round(window / step)) + 1) * step
            for t in (30.0, 3.0, 0.5):  # temperatures in units of the line
                for w, a, b in ((1.0, 1.0, 0.0), (1.0, 0.3, 0.7), (4.0, 1.0, 0.1), (1.0, 0.0, 1.0)):
                    with self.subTest(step=step, t=t, w=w, a=a, b=b):
                        exact = 2.0 * a * math.tanh(0.5 * w / t) / w + b / t
                        data = (a * np.cos(w * times) + b + 0.4j * np.sin(w * times)).reshape(1, 1, -1)  # the imaginary part does not count
                        found, error = thermo_dynamics._static_susceptibility(data, times, np.array([t / KB]))
                        self.assertEqual(found.shape, (1, 1))
                        self.assertAlmostEqual(found[0, 0] / exact, 1.0, delta=accuracy)
                        self.assertLess(error[0, 0] / exact, accuracy + 1.0e-4)
                        wrong, _ = thermo_dynamics._static_susceptibility(data, times, np.array([1.1 * t / KB]))  # negative control
                        self.assertGreater(abs(wrong[0, 0] / exact - 1.0), 2.0e-3)
        constant = np.full((1, 1, 11), 0.7)  # a conserved moment: Curie's law however short the times are
        for t in (5.0, 0.01):
            found, error = thermo_dynamics._static_susceptibility(constant, np.arange(11) * 0.08, np.array([t / KB]))
            self.assertAlmostEqual(found[0, 0] * t / 0.7, 1.0, places=9)
            self.assertLess(error[0, 0] * t, 1.0e-9)
        # Times that end before the kernel exp(-pi t / beta): the estimate of the error has the size of the error.
        times = np.arange(101) * 0.08
        for w in (0.3, 0.5, 0.9):
            exact = 2.0 * math.tanh(0.5 * w / 0.03) / w
            found, error = thermo_dynamics._static_susceptibility(np.cos(w * times).reshape(1, 1, -1), times, np.array([0.03 / KB]))
            self.assertGreater(abs(found[0, 0] / exact - 1.0), 0.05)
            self.assertLess(0.2, error[0, 0] / abs(found[0, 0] - exact))
            self.assertLess(error[0, 0] / abs(found[0, 0] - exact), 5.0)

    def test_solvers(self):
        """Tensor networks and TPQ against the Kubo formula, for a conserved moment and for one that is not; with a broadening above the temperature."""
        pairs = ([(0, 1, 1.0), (2, 3, 40.0)], [(0, 1, np.diag([1.0, 0.4, 0.7])), (1, 2, np.diag([0.5, 1.2, 0.3])), (2, 3, np.eye(3))])
        for bonds in pairs:
            matrices = [(a, b, x if np.ndim(x) else x * np.eye(3)) for a, b, x in bonds]
            cluster = ref.SpinCluster(4, matrices)
            spec = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=bonds)
            temperature = 20.0
            total = [sum(2.0 * cluster.spin(i, a) for i in range(4)) for a in range(3)]
            exact = np.array([[ref.kubo_susceptibility(cluster.eigh(), a, b, 1.0 / (KB * temperature)) / 4.0 for b in total] for a in total])
            for route, more, limit in (("gates", {}, 1.0e-3), ("gates", {"eta_broadening_meV": 9.0, "t_max_meV_inv": 8.0}, 1.0e-3), ("tpq", {"n_samples": 400}, 0.15)):
                if not HAS_CPP and (route == "tpq" or more or bonds is pairs[0]):
                    continue  # minutes in pure Python
                with self.subTest(route=route, more=more, pair=bonds is pairs[0]):
                    result, seen = solve(route, spec, temperature, q_vectors=[[0.0]], omegas_meV=[0.0], **more)
                    found = result.chi_kubo_sum_rule_tensor_emu_per_mol[0] / ref.CHI_EMU
                    np.testing.assert_allclose(found, exact, atol=limit * exact.max())
                    np.testing.assert_allclose(result.chi_kubo_sum_rule_emu_per_mol[0], np.diag(found) * ref.CHI_EMU, rtol=1.0e-9)
                    self.assertEqual(seen, [])

    def test_times_too_short_for_the_temperature(self):
        """A warning comes where the times end too early for the temperature, and not for a conserved moment."""
        anisotropic = [(0, 1, np.diag([1.0, 0.2, 0.1])), (1, 2, np.diag([0.2, 1.0, 0.1]))]
        conserved = [(0, 1, 1.0), (1, 2, 1.0)]
        for bonds, temperature, count in ((anisotropic, 40.0, 0), (anisotropic, 0.5, 1), (conserved, 0.5, 0)):
            with self.subTest(temperature=temperature, conserved=bonds is conserved):
                spec = SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=bonds)
                result, seen = solve("gates", spec, temperature, q_vectors=[[0.0]], omegas_meV=[0.0], t_max_meV_inv=4.0)
                self.assertEqual(len(seen), count)
                if count:
                    self.assertIn("Use a longer t_max_meV_inv", seen[0])
        elsewhere, seen = solve("gates", SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=anisotropic), 0.5, q_vectors=[[1.0], [-1.0]], omegas_meV=[0.0])
        self.assertTrue(np.all(np.isnan(elsewhere.chi_kubo_sum_rule_emu_per_mol)))
        self.assertEqual(seen, [])


if __name__ == "__main__":
    unittest.main()
