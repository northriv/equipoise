"""Regression tests for the WP64 findings on 1 / T1, the NV index and the static susceptibility from real-time data.

* Where strong and weak couplings meet, the weak ones decide the relaxation rate. With times and a broadening for the largest coupling only, the
  default 1 / T1 was 7 to 20 times too small (never in main: the error came with the WP64 rule that divides the times by the largest coupling).
  The first repair knew only pairs and groups of three spins that weak bonds join; for groups of four to eight the factor was 3 to 16.
* A warning tells when the rate is a property of the default broadening. It rests on a second evaluation with a broader line, not on a ratio of
  energies.
* `chi_kubo_sum_rule_emu_per_mol` of the tensor networks and of TPQ came from the broadened spectrum. For a broadening above the temperature it
  was wrong by any factor (also in main for a given broadening). Now it is an integral over the times.

Independent references: a pair of spins that a strong coupling locks into a singlet does not relax, so it only dilutes the rate of the other
spins; sums over the levels of `exact_reference.SpinCluster`; the closed form of the susceptibility of a single line.
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import sys
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise import SpinModelSpec, effective_models, thermo_dynamics  # noqa: E402
from equipoise.lab import HAS_CPP  # noqa: E402
from equipoise.symmetry import SymmetryReducedSolver  # noqa: E402
from test_wp64_dynamics_times import GAMMA_CU63, HBAR, spectrum  # noqa: E402

KB = ref.KB_MEV_PER_K
NMR = {"nmr_isotope": "63Cu", "hyperfine_T_per_muB": 2.5}
SET_BY_ETA = "is set by the default broadening"
BETWEEN_GROUPS = "does not resolve the couplings between the chains or layers"
RELAXED_BY_NOTHING = "nothing in the model relaxes {} of its spins"
ONE_SIDED = "comes from the times of the chosen source sites alone"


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
            options = {"source_sites": "all", "chi_cool": 64, "chi_dyn": 64, **options}
            result = eq.run_finite_t_spin_dynamics(spec, [temperature], method="barthel_tfd", **options)
    words = (SET_BY_ETA, BETWEEN_GROUPS, "are short for the temperature", ONE_SIDED)
    return result, [str(w.message) for w in seen if any(word in str(w.message) for word in words)]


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
        # The dynamics beside another thermal method: from the functions of time, whose default window 6 / J belongs to a broadening of 2.6 J / 6.
        other = lattice.solve([temperature], method="ftlm", compute_dynamics=True, dynamics_method="exact_lehmann", **NMR)
        self.assertAlmostEqual(other.nmr_eta_broadening_meV, 2.6 / 6.0 * 0.5, places=6)
        self.assertAlmostEqual(other.eta_broadening_meV, 2.6 / 6.0 * 25.0, places=6)
        eta = other.nmr_eta_broadening_meV
        same = lattice.solve([temperature], method="exact_lehmann", compute_dynamics=True, eta_broadening_meV=eta, **NMR)
        cut = math.exp(-0.5 * 2.6**2)  # analytic: what is left of the Gaussian at the end of the window, 3 %
        self.assertAlmostEqual(other.nmr_inv_t1_s_inv[0] / same.nmr_inv_t1_s_inv[0], 1.0, delta=cut)

    def test_warning_for_ions(self):
        """
        Clusters of Yb3+ doublets with the exchange S_i.S_j: the warning says what three broadenings of their lines give. In the pair with the
        zz component 0.6 the lines lie one width from zero, where a slightly larger broadening changes nothing and a third of it nearly all.
        """
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        expand = lambda **more: eq.LocalMultipletExpansion.from_angular_momentum_exchange(ion, keep=2, **more)  # noqa: E731
        s = ref.spin_matrices(1)
        unit = expand(num_sites=2, bonds=[(0, 1, "nn")], bond_j_tensors_meV={"nn": np.eye(3)}).bond_exchange_ops_meV["nn"]
        isotropic = np.diag([0.25 / np.trace(np.kron(a, a) @ unit).real for a in s])  # meV
        few, tails = "sharp levels of a small group", "tails of lines at higher frequencies"
        rows = [(2, False, 1.0, 5.0, few), (4, False, 1.0, 5.0, None), (6, True, 1.0, 1.0, None), (4, True, 1.0, 5.0, few)]
        rows += [(6, True, 1.0, 0.08, tails), (2, False, 0.6, 5.0, tails)]
        for n, periodic, zz, t, words in rows:
            pairs, exchange = ref.chain_bonds(n, periodic), np.diag([1.0, 1.0, zz])
            lattice = expand(num_sites=n, bonds=[(a, b, "nn") for a, b in pairs], bond_j_tensors_meV={"nn": isotropic @ exchange})
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                result = lattice.solve([t / KB], method="exact_lehmann", compute_dynamics=True, **NMR)
            seen = [str(w.message) for w in seen if SET_BY_ETA in str(w.message)]
            cluster, eta = ref.SpinCluster(n, [(a, b, exchange) for a, b in pairs]), result.nmr_eta_broadening_meV
            e, v = cluster.eigh()
            p = np.exp(-(e - e[0]) / t)
            strength = sum(np.abs(v.conj().T @ cluster.spin(i, 0) @ v) ** 2 for i in range(n)) @ np.diag(p)  # field along z: x and y, which are alike
            rate, broad, fine = (np.sum(strength * np.exp(-0.5 * ((e[:, None] - e) / x) ** 2)) / x for x in (eta, 1.25 * eta, eta / 3.0))
            exponent, finer = math.log(broad / rate) / math.log(1.25), fine / rate
            with self.subTest(n=n, periodic=periodic, zz=zz, T=t):
                self.assertEqual({few: exponent < -0.73, tails: finer < 0.7, None: exponent > -0.73 and finer > 0.7}[words], True)
                if zz != 1.0:
                    self.assertLess(abs(exponent), 0.2)
                self.assertEqual([words in text for text in seen], [True] if words else [], seen)
                if words == few:
                    self.assertAlmostEqual(float(seen[0].split("eta^(")[1].split(")")[0]), exponent, delta=0.006)  # two digits

    def test_couplings_that_decide_the_rate(self):
        """
        The weakest of: the strongest coupling of every spin, what changes the strong component of an Ising-like one, and what joins groups of up
        to eight spins to others. The couplings between larger groups are noted apart.
        """
        custom = lambda n, bonds: SpinModelSpec("custom_spin_lattice", n_sites=n, custom_bonds=bonds)  # noqa: E731
        leg = lambda first, n=4: [(first + i, first + i + 1, 2.0) for i in range(n - 1)]  # noqa: E731
        rungs = lambda n: [(i, i + n, 0.1) for i in range(n)]  # noqa: E731
        ring = dict(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic")
        ising = dict(ring, Jx=0.0, Jy=0.0, Jz=2.0)
        rows = (  # model, coupling that decides the rate [meV], largest coupling [meV], and that between large groups if there are any
            (SpinModelSpec(**ring, J=1.7), 1.7, 1.7),
            (SpinModelSpec("spin1_haldane_chain", n_sites=4, J=1.3, D=0.4), 1.3, 1.3),
            (SpinModelSpec(**ring, Jx=0.3, Jy=0.3, Jz=2.0), 0.3, 1.15),
            (SpinModelSpec(**ring, Jx=1.0, Jy=0.5, Jz=0.0), 0.5, 0.75),
            (SpinModelSpec(**ising), 1.0, 1.0),  # Ising: nothing flips a spin, and no broadening is the right one; counts as usual
            (SpinModelSpec(**ising, hx=0.0002), 1.0, 1.0),  # less than a thousandth of the coupling is nothing
            (SpinModelSpec(**ising, hx=0.3), 0.3, 1.0),  # the field flips the spins
            (SpinModelSpec(**ising, hx=0.3, hz=5.0), 1.0, 1.0),  # unless a field along z, stronger than the exchange, splits their levels
            (SpinModelSpec(**ising, hx=0.3, hz=1.5), 0.3, 1.0),  # the exchange fields of both neighbours together are 2 x 2.0 x 1 / 2
            (SpinModelSpec(**ising, hx=0.3, hz=3.0), 1.0, 1.0),
            (SpinModelSpec(**{**ring, "Jx": 0.03, "Jy": 0.03, "Jz": 2.0}, hx=0.3), 0.3, 1.015),
            (SpinModelSpec(**{**ring, "Jx": 0.03, "Jy": 0.03, "Jz": 2.0}, hz=0.3), 0.03, 1.015),  # a field along z flips nothing
            (SpinModelSpec(**{**ring, "Jx": 0.001, "Jy": 0.001, "Jz": 2.0}), 1.0005, 1.0005),
            (SpinModelSpec(**{**ring, "Jx": 0.003, "Jy": 0.003, "Jz": 2.0}), 0.003, 1.0015),
            (SpinModelSpec("kitaev_honeycomb", l1=2, l2=2, Kx=1.0, Ky=1.0, Kz=1.0), 0.5, 0.5),  # every bond Ising-like, the site is not
            (SpinModelSpec("shastry_sutherland_2d", l1=2, l2=2, J=0.3, J_prime=1.0), 1.0, 1.0),  # square lattice of J_prime
            (SpinModelSpec("shastry_sutherland_2d", l1=2, l2=2, J=1.0, J_prime=0.3), 0.3, 1.0),  # J holds pairs together
            (custom(4, [(0, 1, 1.0), (2, 3, 40.0)]), 1.0, 40.0),
            (custom(6, [(0, 1, 30.0), (1, 2, 30.0), (3, 4, 30.0), (4, 5, 30.0), (2, 3, 1.5)]), 1.5, 30.0),  # two groups of three
            (custom(8, leg(0) + leg(4) + rungs(4)), 0.1, 2.0),  # two chains of four
            (custom(16, leg(0, 8) + leg(8, 8) + [(0, 8, 0.1)]), 0.1, 2.0),
            (custom(18, leg(0, 9) + leg(9, 9) + rungs(9)), 2.0, 2.0, 0.1),  # two chains of nine relax mostly by themselves
            (custom(27, leg(0, 9) + leg(9, 9) + leg(18, 9) + [(0, 9, 0.1), (9, 18, 0.05)]), 2.0, 2.0, 0.05),
            (custom(26, leg(0, 9) + leg(9, 9) + leg(18, 8) + [(0, 9, 0.1), (9, 18, 0.05)]), 0.05, 2.0, 0.1),  # the third one has eight
            (SpinModelSpec("heisenberg_xyz_chain", n_sites=30, J=1.3), 1.3, 1.3),
            (custom(10, leg(0, 9) + [(8, 9, 0.1)]), 0.1, 2.0),  # a single spin at the end of a chain of nine
            (custom(6, leg(0) + [(4, 5, 2.0), (3, 4, 0.1)]), 0.1, 2.0),
            (SpinModelSpec("tj_lattice", l1=4, l2=1, t=1.0, J=0.4), 1.0, 1.0),
            (SpinModelSpec("tj_lattice", l1=4, l2=1, t=0.2, J=0.5), 0.5, 0.5),  # of a bond of two terms, the stronger one
            (SpinModelSpec("tj_lattice", n_sites=4, custom_hoppings=[(0, 1, 1.0), (1, 2, 0.2), (2, 3, 1.0)], J=0.0), 0.2, 1.0),
            # Products of four spins with the levels +-0.3 and +-0.5: what is in the strong ones changes only by the weak ones.
            (SpinModelSpec("toric_code_2d", l1=2, l2=2, Je=0.3, Jm=0.5), 0.6, 1.0),
            (custom(2, []), 0.0, 0.0),
        )
        # definition: 1.5 times the sum of the spans at one spin, which belongs to two products of each kind
        self.assertAlmostEqual(scales_of(rows[-2][0]).highest, 1.5 * (2 * 0.6 + 2 * 1.0), places=9)
        for spec, slow, largest, *between in rows:
            with self.subTest(spec=spec.family, slow=slow, sites=spec.n_sites):
                scales = scales_of(spec)
                self.assertAlmostEqual(scales.slow, slow, places=9)
                self.assertAlmostEqual(scales.coupling, largest, places=9)
                self.assertAlmostEqual(scales.between, sum(between), places=9)
        turned = np.array([[2.0, 1.0, 2.0], [-2.0, 2.0, 1.0], [-1.0, -2.0, 2.0]]) / 3.0  # a rotation of the axes of spin 0 only
        bond = turned @ np.diag([0.3, 0.3, 2.0])
        self.assertAlmostEqual(scales_of(custom(3, [(0, 1, bond), (1, 2, np.diag([0.3, 0.3, 2.0]))])).slow, 0.3, places=9)
        # An exchange of ions may contain a field of one ion on the other: it is no coupling. XX with 1 meV, ZZ with 0.3 meV, and such a field.
        x, _, z = ref.spin_matrices(1)
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        shifted = np.kron(x, x) + 0.3 * np.kron(z + np.eye(2), z + np.eye(2))
        lattice = eq.LocalMultipletExpansion(ion, d_keep=2, num_sites=2, bonds=[(0, 1, "pair")], bond_exchange_ops_meV={"pair": shifted})
        extracted = lattice.to_extracted_purification_hamiltonian(include_metadata_van_vleck=False)
        self.assertAlmostEqual(thermo_dynamics._slow_couplings_of_low_levels(extracted)[0], 0.3, places=9)
        # Four low levels: J is that of J S_i.S_j for the spin 3/2. The quartet of Ce3+ in a cubic field, as such a spin.
        quartet = eq.solve_single_ion({"shell": "4f1", "crystal_field": {"B40": -0.5, "B44": -2.5}})
        self.assertLess(np.ptp(quartet.energies_meV[:4]), 1.0e-9)
        product = sum(np.kron(a, a) for a in ref.spin_matrices(3))
        chain = dict(d_keep=4, num_sites=3, bonds=[(0, 1, "strong"), (1, 2, "weak")], bond_exchange_ops_meV={"strong": 10.0 * product, "weak": 0.5 * product})
        extracted = eq.LocalMultipletExpansion(quartet, **chain).to_extracted_purification_hamiltonian(include_metadata_van_vleck=False)
        self.assertAlmostEqual(thermo_dynamics._slow_couplings_of_low_levels(extracted)[0], 0.5, places=9)
        # S_z S_z of two such quartets in a field of 1.2 along z, below the exchange field 3 / 2, and of 0.2 across it, which flips them.
        x, _, z = ref.spin_matrices(3)
        pair = dict(d_keep=4, num_sites=2, bonds=[(0, 1, "pair")], bond_exchange_ops_meV={"pair": np.kron(z, z)})
        extracted = eq.LocalMultipletExpansion(quartet, **pair).to_extracted_purification_hamiltonian(include_metadata_van_vleck=False)
        in_a_field = dataclasses.replace(extracted, onsite_ops_meV={site: 0.2 * x + 1.2 * z for site in range(2)})
        self.assertAlmostEqual(thermo_dynamics._slow_couplings_of_low_levels(in_a_field)[0], 0.2, places=9)
        self.assertEqual(len(thermo_dynamics._slow_couplings_of_low_levels(extracted)[2]), 2)  # negative control: without the field nothing does

    def test_weakly_joined_groups(self):
        """
        Two groups of four spins with J = 20 meV, 1 meV between them: the levels of a group are sharp, and only the weak bonds spread them. The
        default 1 / T1 is that of own matrices with a broadening for the weak bonds; with one for the strong bonds it is several times smaller.
        """
        legs = [(i, i + 1, 20.0) for i in (0, 1, 2, 4, 5, 6)]
        tetrahedra = [(first + i, first + j, 20.0) for first in (0, 4) for i in range(4) for j in range(i)]
        rows = (  # bonds, kinds of sites with their shares (the others follow by symmetry), least factor between the two broadenings
            ("chains with rungs", legs + [(i, i + 4, 1.0) for i in range(4)], {0: 0.5, 1: 0.5}, 5.0),
            ("chains end to end", legs + [(3, 4, 1.0)], {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25}, 5.0),
            ("tetrahedra", tetrahedra + [(3, 4, 1.0)], {0: 0.75, 3: 0.25}, 10.0),
        )
        for name, bonds, kinds, factor in rows:
            cluster = ref.SpinCluster(8, [(i, j, strength * np.eye(3)) for i, j, strength in bonds])
            spec = SpinModelSpec("custom_spin_lattice", n_sites=8, custom_bonds=bonds)
            # definition: 1/T1 = (gamma A)^2 / 2 hbar S(w = 0) of the two directions across the field, which are equal; moments with g = 2
            operators = [math.sqrt(2.0 * share) * 2.0 * cluster.spin(site, 2) for site, share in kinds.items()]
            rate = lambda scale: 0.5 * (GAMMA_CU63 * 2.5) ** 2 * HBAR * spectrum(*levels, operators, 232.1, 8.0 / scale, 0.325 * scale, np.zeros(1))[0]  # noqa: E731
            levels = cluster.eigh()
            weak, strong = rate(1.0), rate(20.0)
            self.assertGreater(weak, factor * strong)  # negative control
            for route in ("symmetry", "exact") if name == "tetrahedra" else ("symmetry",):
                with self.subTest(name=name, route=route):
                    result, _ = solve(route, spec, 232.1, **NMR)
                    self.assertAlmostEqual(result.nmr_inv_t1_s_inv[0] / weak, 1.0, delta=2.0e-3)
                    self.assertAlmostEqual(result.nmr_eta_broadening_meV, 0.325, places=6)
                    self.assertAlmostEqual(result.eta_broadening_meV, 0.325 * scales_of(spec).coupling, places=6)  # the spectrum: of the largest one

    def test_the_frequencies_asked_for_do_not_change_the_rate(self):
        """The rate is that of zero frequency: its broadening is the same whatever `omegas_meV` is, although the step follows `omegas_meV`."""
        mixed = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=[(0, 1, 1.0), (1, 2, 0.7), (2, 3, 1.0), (4, 5, 20.0)])
        for route in ("exact", "symmetry"):
            usual, *others = (solve(route, mixed, 20.0, omegas_meV=w, **NMR)[0] for w in (None, [0.1], [500.0]))
            self.assertAlmostEqual(usual.nmr_eta_broadening_meV, 0.325 * 0.7, places=6)
            self.assertLess(others[1].times_meV_inv[1], 0.3 * usual.times_meV_inv[1])
            for w, other in zip((0.1, 500.0), others):
                with self.subTest(route=route, w=w):
                    self.assertAlmostEqual(other.nmr_eta_broadening_meV / usual.nmr_eta_broadening_meV, 1.0, places=6)
                    self.assertAlmostEqual(other.nmr_inv_t1_s_inv[0] / usual.nmr_inv_t1_s_inv[0], 1.0, delta=2.0e-3)

    def test_ions_that_hardly_flip(self):
        """
        Two ions whose exchange is S_z S_z and a small part across it. The broadening follows this part, but not below a thousandth, where the rate
        would be that of an arbitrarily sharp line. All of it scales with the exchange.
        """
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        x, y, z = ref.spin_matrices(1)
        for across, expected in ((1.0e-5, 0.1), (0.01, 0.002), (0.3, 0.06)):  # definition: a fifth of the coupling; that of S_z S_z counts half
            for scale in (1.0, 1.0e-3):
                exchange = scale * (np.kron(z, z) + across * (np.kron(x, x) + np.kron(y, y)))
                pair = eq.LocalMultipletExpansion(ion, d_keep=2, num_sites=2, bonds=[(0, 1, "pair")], bond_exchange_ops_meV={"pair": exchange})
                with self.subTest(across=across, scale=scale), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    result = pair.solve([1.5 * scale / KB], method="exact_lehmann", compute_dynamics=True, **NMR)
                    self.assertAlmostEqual(result.nmr_eta_broadening_meV / scale, expected, delta=1.0e-4 * expected)
                    self.assertEqual(sum(RELAXED_BY_NOTHING.format(2) in str(w.message) for w in seen), int(across < 1.0e-3))
        # What rounding leaves of an exchange that vanishes between the low levels is no coupling: that of the other bond decides, or none.
        low, mixing = np.diag([0.5, -0.5, 0.0, 0.0]), np.kron([[0.0, 1.0], [1.0, 0.0]], np.eye(2))  # `mixing` only joins the two doublets
        exchange = {"pair": np.kron(low, low), "nothing": 0.1 * np.kron(mixing, mixing) + 1.0e-17 * np.kron(low, low)}
        for bonds in ([(0, 1, "pair"), (1, 2, "nothing")], [(0, 1, "nothing"), (1, 2, "nothing")]):
            lattice = eq.LocalMultipletExpansion(ion, d_keep=4, num_sites=3, bonds=bonds, bond_exchange_ops_meV=exchange)
            with self.subTest(bonds=bonds), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                result = lattice.solve([1.5 / KB], method="exact_lehmann", compute_dynamics=True, **NMR)
                expected = 0.1 if bonds[0][2] == "pair" else result.eta_broadening_meV  # definition: that of the spectrum if nothing couples the ions
                self.assertAlmostEqual(result.nmr_eta_broadening_meV, expected, places=9)
                self.assertEqual([str(w.message) for w in seen if "The couplings that decide" in str(w.message)], [])
                self.assertEqual(sum(RELAXED_BY_NOTHING.format(3) in str(w.message) for w in seen), 1)

    def test_grid_for_a_rate(self):
        """Window, step and broadenings for a largest coupling of 40 meV and a weak one."""
        window, step, no_eta = thermo_dynamics._DefaultFloat(8.0), thermo_dynamics._DefaultFloat(0.08), None
        scales = lambda slow: thermo_dynamics._EnergyScales(40.0, 0.0, 120.0, 40.0, slow)  # noqa: E731
        longer = 2.0 * math.pi / (160.0 + 240.0 + 130.0)  # definition: lines up to 160, default frequencies up to 6 J, ten widths of 2.6 / 0.2 apart
        fine = 2.0 * math.pi / (120.0 + 5.0e4 + 130.0)  # definition: lines up to 120, and a frequency of 50 eV that is asked for
        rows = (  # weak coupling, arguments, options, expected (window, step, broadening of the spectrum, of the rate)
            (40.0, (window, step, no_eta), {"rate": True}, (0.2, 0.002, None, None)),
            (10.0, (window, step, no_eta), {"rate": True}, (0.8, 0.002, 13.0, 3.25)),
            (10.0, (window, step, no_eta), {"rate": False}, (0.2, 0.002, None, None)),
            (0.5, (window, step, no_eta), {"rate": True}, (2.0, 0.002, 13.0, 1.3)),  # 1000 steps
            (0.5, (window, step, no_eta), {"rate": True, "span": 160.0}, (1000.0 * longer, longer, 13.0, 2.6 / (1000.0 * longer))),
            (2.0, (window, step, no_eta), {"rate": True, "span": 160.0}, (4.0, longer, 13.0, 2.6 / 4.0)),
            (2.0, (window, step, no_eta, [50.0, -150.0]), {"rate": True, "span": 160.0}, (4.0, 2.0 * math.pi / (160.0 + 150.0 + 130.0), 13.0, 0.65)),
            # frequencies asked for make the step finer, but not the window of 1000 default steps shorter
            (2.0, (window, step, no_eta), {"rate": True}, (2.0, 0.002, 13.0, 1.3)),
            (2.0, (window, step, no_eta, [5000.0]), {"rate": True}, (2.0, 2.0 * math.pi / (120.0 + 5000.0 + 130.0), 13.0, 1.3)),
            (2.0, (window, step, no_eta, [5.0e4]), {"rate": True}, (1.0e4 * fine, fine, 13.0, 2.6e-4 / fine)),  # but 10,000 steps at most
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
                        if exponent < 0.0:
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
        # Without a line near zero frequency, the rate is what the end of the time window leaves: it changes faster than 1 / eta.
        split = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, np.diag([0.1, 0.05, 0.05]))], hz=2.0)
        for route in ("exact", "symmetry", "gates"):
            result, seen = solve(route, split, 30.0, **NMR)
            self.assertEqual(["the end of the time window leaves" in text for text in seen], [True], seen)
            longer = {"t_max_meV_inv": 5.0 / 0.02, "eta_broadening_meV": 0.02}  # as the warning advises
            self.assertLess(solve(route, split, 30.0, **longer, **NMR)[0].nmr_inv_t1_s_inv[0], 1.0e-3 * result.nmr_inv_t1_s_inv[0])
        # A broadening above the coupling is named although the rate changes only slowly with it: a field keeps the default times short.
        split = SpinModelSpec("heisenberg_xyz_chain", n_sites=6, J=0.01, B_cubic=(0.0, 0.0, 20.0), boundary="periodic")
        result, seen = solve("exact", split, 300.0, **NMR)
        self.assertGreater(result.nmr_eta_broadening_meV, 0.01)
        self.assertEqual([("decide the rate are about 0.01 meV" in text, "of about 0.003" in text) for text in seen], [(True, True)])

    def test_advice_can_be_followed(self):
        """No number of an advice is rounded to the wrong side: a run that follows it gets no further warning, one with 0.9 of the times does."""
        number = r" ([0-9.e+-]*[0-9])"

        def told(call, *args, **options):
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                call(*args, **options)
            return " ".join(str(w.message) for w in seen)

        for coupling in (0.3, 0.07, 0.7, 0.11, 1.9, 23.0, 0.0031):
            resolution = thermo_dynamics._Resolution(*map(np.array, ((-0.5,), (0.5,), (1.0,))))
            text = told(thermo_dynamics._warn_if_the_broadening_sets_the_rate, resolution, np.array([5.0]), 2.0 * coupling, (coupling, 0.0, (), 8), "caller")
            width, window = (float(re.search(words + number, text)[1]) for words in ("broadening_meV of about", "t_max_meV_inv of at least"))
            short = thermo_dynamics._warn_if_the_times_are_short_for_eta
            with self.subTest(coupling=coupling):
                self.assertEqual(told(short, width, np.linspace(0.0, window, 1001), "caller"), "")
                recommended = float(re.search("recommend t_max_meV_inv >=" + number, told(short, width, np.linspace(0.0, 0.9 * window, 1001), "caller"))[1])
                self.assertEqual(told(short, width, np.linspace(0.0, recommended, 100001), "caller"), "")
                self.assertLess(width * max(recommended / 1.01, window / 1.1), 3.0)  # definition: two and three significant digits
        for highest, eta, omegas in ((7.3, 0.325, None), (31.0, 1.3, None), (64.0, 0.325, [0.0, 11.0]), (0.83, 0.05, [-2.0, 2.0])):
            folded = lambda dt: told(thermo_dynamics._warn_if_lines_are_folded, dt, highest, "caller", eta=eta, omegas=omegas)  # noqa: E731
            step = float(re.search("Use dt_meV_inv <=" + number, folded(20.0 / highest))[1])
            with self.subTest(highest=highest, omegas=omegas):
                self.assertEqual(folded(step), "")
                self.assertIn("Use dt_meV_inv <=", folded(1.12 * step))

    def test_advice_of_the_warning(self):
        """What the warning says for the resolution of two rates, a broadening of 0.3 meV, two couplings and the size of the largest group."""
        small, few, tails = "sharp levels of a small group", "only a few lines lie near the frequency of the rate", "tails of lines at higher"
        ended = "the end of the time window leaves"
        rows = (  # exponent, that relative to a sharp line, rate with a finer resolution at 5 K and 10 K; couplings [meV]; group; words; temperature
            ((-0.5, -0.6), (0.5, 0.6), (1.0, 1.0), (1.0, 0.0), 8, None, None),
            ((-0.5, -0.6), (0.72, 0.6), (0.71, 1.0), (1.0, 0.4), 8, None, None),
            ((-0.5, -0.6), (0.5, 0.6), (1.0, 1.0), (0.2, 0.0), 8, "are about 0.2 meV: use an eta_broadening_meV of about 0.06, with t_max_meV_inv of at least 50.", 10.0),
            ((-0.8, -0.6), (0.8, 0.6), (1.0, 1.0), (0.5, 0.0), 8, "are about 0.5 meV: use an eta_broadening_meV of about 0.15, with t_max_meV_inv of at least 20.", 5.0),
            ((-0.8, -0.9), (0.8, 0.9), (1.0, 1.0), (1.0, 0.0), 8, small, 10.0),
            ((-0.45, -0.5), (0.75, 0.6), (1.0, 1.0), (1.0, 0.0), 8, small, 5.0),  # a short window: a sharp line has an exponent of -0.6 there
            ((-0.8, -0.9), (0.8, 0.9), (1.0, 1.0), (0.0, 0.0), 8, small, 10.0),  # nothing couples the spins
            ((-0.1, -0.2), (0.1, 0.2), (1.0, 1.0), (1.0, 0.0), 4, None, None),
            ((-0.1, -0.2), (0.1, 0.2), (1.0, 1.0), (1.0, 0.0), 3, few, 10.0),
            ((-0.1, -0.9), (0.1, 0.9), (1.0, 1.0), (1.0, 0.0), 3, small, 10.0),
            ((-0.6, -1.3), (0.6, 1.3), (1.0, 1.0), (1.0, 0.0), 8, ended, 10.0),
            ((-0.5, math.nan), (0.5, math.nan), (1.0, math.nan), (1.0, 0.4), 8, ended, 10.0),  # a rate of zero
            ((-0.6, -1.3), (0.6, 1.3), (1.0, 1.0), (0.5, 0.0), 8, ended, 10.0),
            ((-0.6, -1.3), (0.6, 1.3), (1.0, 1.0), (0.2, 0.0), 8, "decide the rate are about 0.2 meV", 10.0),
            ((0.9, -0.5), (-0.9, 0.5), (1.0, 1.0), (1.0, 0.0), 8, tails, 5.0),
            ((0.1, -0.5), (-0.1, 0.5), (1.0, 0.69), (1.0, 0.0), 8, tails, 10.0),  # the rate hardly changes yet, but no line is near
            ((0.1, -0.8), (-0.1, 0.8), (1.0, 0.69), (1.0, 0.0), 3, few, 5.0),  # as many temperatures with each reason
            ((0.75, -0.8), (-0.75, 0.8), (1.0, 0.69), (1.0, 0.0), 3, tails, 10.0),
            ((-0.5, -0.6), (0.5, 0.6), (1.0, 1.0), (1.0, 0.1), 20, "0.1 meV: compare with an eta_broadening_meV of about 0.03, with t_max_meV_inv of at least 100.", None),
            ((-0.5, -0.9), (0.5, 0.9), (1.0, 1.0), (1.0, 0.1), 20, small, 10.0),  # the resolution is the stronger reason
        )  # fmt: skip
        temperatures, warn = np.array([5.0, 10.0]), thermo_dynamics._warn_if_the_broadening_sets_the_rate
        for *resolution, couplings, group, words, temperature in rows:
            with self.subTest(resolution=resolution, couplings=couplings, group=group), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                text = warn(thermo_dynamics._Resolution(*map(np.array, resolution)), temperatures, 0.3, (*couplings, (), group), "caller")
                self.assertEqual([str(w.message) for w in seen], [] if words is None else [text])
                if words is not None:
                    self.assertIn(words, text)
                    self.assertEqual("not by the model: at T = " in text, temperature is not None)
                    self.assertEqual(temperature is not None and f"at T = {temperature:.4g} K" in text, temperature is not None)
                    for other in {small, few, tails, ended} - {words}:
                        self.assertEqual(other in text, (words, other) == (few, small), text)
        # With three spins that nothing relaxes: whatever the exponent, unless the rate is zero. What else is said is about the other spins.
        free = tuple(thermo_dynamics._Unrelaxed(site, np.eye(3), math.inf) for site in (0, 2, 5))
        for exponents, couplings, words in (
            ((-0.1, 0.1), (1.0, 0.0), []),
            ((-0.9, -0.9), (0.0, 0.0), []),
            ((-0.1, math.nan), (0.2, 0.1), ["decide the rate are about 0.2 meV"]),
            ((-0.9, -0.1), (1.0, 0.1), ["They are about 0.1 meV"]),
            ((math.nan, math.nan), (0.0, 0.0), None),
        ):
            with self.subTest(exponents=exponents, couplings=couplings), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                resolution = thermo_dynamics._Resolution(np.array(exponents), -np.array(exponents), np.ones(2))
                text = warn(resolution, temperatures, 0.3, (*couplings, free, 20), "caller")
                expected = [] if words is None else [RELAXED_BY_NOTHING.format(3), *words]
                self.assertEqual([word in str(w.message) for word, w in zip(expected, seen)], [True] * len(expected))
                self.assertEqual(" ".join(str(w.message) for w in seen) or None, text)
                self.assertEqual(len(seen), len(expected))

    def test_spins_that_nothing_relaxes(self):
        """
        A spin without exchange, or an Ising-like one with nothing across its axis, has lines without any width: its part of a default 1 / T1
        is the broadening. In a field where the broadening reaches its lines this part hardly changes with the broadening, so the exponent
        does not tell. Away from all lines it is zero, which is right.
        """
        custom = lambda n, bonds, **more: SpinModelSpec("custom_spin_lattice", n_sites=n, custom_bonds=bonds, **more)  # noqa: E731
        chain = [(i, i + 1, 1.0) for i in range(3)]
        ising = dict(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", Jx=0.0, Jy=0.0, Jz=2.0)
        rows = (
            (custom(2, []), 2),
            (custom(4, chain), 0),
            (custom(6, chain), 2),
            (SpinModelSpec("heisenberg_xyz_chain", n_sites=6, J=1.0, vacancy_sites=[1, 3]), 2),  # the sites 0 and 2 are alone
            (SpinModelSpec(**ising), 6),
            (SpinModelSpec(**ising, hz=0.3), 6),
            (SpinModelSpec(**ising, hx=0.0002), 6),
            (SpinModelSpec(**ising, hx=0.3), 0),
            (SpinModelSpec(**ising, hx=0.3, hz=5.0), 0),  # slow, but not nothing
            (SpinModelSpec(**{**ising, "Jx": 0.003, "Jy": 0.003}), 0),
            (SpinModelSpec("kitaev_honeycomb", l1=2, l2=2, Kx=1.0, Ky=1.0, Kz=1.0), 0),
            (SpinModelSpec("tj_lattice", l1=4, l2=1, t=1.0, J=0.4), 0),
            (SpinModelSpec("tj_lattice", n_sites=4, custom_hoppings=[(0, 1, 1.0), (1, 2, 0.2)], J=0.0), 1),
        )
        for spec, alone in rows:
            with self.subTest(spec=spec.family, alone=alone, sites=spec.n_sites):
                found = scales_of(spec).slow_couplings[2]
                self.assertEqual(len(found), alone)
                for spin in found:  # no level was left out, and the neighbours of these Ising-like spins are constant too: all directions
                    np.testing.assert_allclose(spin.directions, np.eye(3), atol=1.0e-12)
                    self.assertEqual(spin.below, math.inf)
        for field, share in ((0.0, 1.0), (0.3, 0.66), (1.5, 0.0)):  # analytic: exp(-h^2 / 2 eta^2) with the default eta of 0.325 meV
            for route in ("exact", "symmetry", "gates") if HAS_CPP else ("exact", "symmetry"):
                with self.subTest(field=field, route=route):
                    result, seen = solve(route, custom(2, [], hz=field), 1.0e5, **NMR)
                    rate = result.nmr_inv_t1_s_inv[0]
                    if field == 0.0:
                        free = rate
                    self.assertAlmostEqual(rate / free, share, delta=0.02)
                    self.assertEqual([RELAXED_BY_NOTHING.format(2) in text for text in seen], [True] if share else [], seen)

    def test_directions_and_sites_that_nothing_relaxes(self):
        """
        An Ising-like spin keeps the component along its axis. The others turn in the exchange field of its neighbours, which relaxes them if
        the neighbours are not constant themselves. So the message about spins that nothing relaxes depends on the components and sites that
        the rate contains: for an isotropic hyperfine coupling, on the direction of the field. Own levels tell which spin components have
        only sharp lines: those that commute with H, and those with no more frequencies than a constant neighbourhood can have.
        """
        z, tilted = np.array([0.0, 0.0, 1.0]), np.array([1.0, 2.0, 2.0]) / 3.0
        ring, ising = [(i, (i + 1) % 5, np.eye(3)) for i in range(5)], np.diag([0.0, 0.0, 1.0])
        clusters = {
            "an Ising bond to a ring": (6, [*ring, (0, 5, np.outer(z, z))], {5: np.outer(z, z)}),
            "the same, tilted": (6, [*ring, (0, 5, 0.7 * np.outer(tilted, tilted))], {5: np.outer(tilted, tilted)}),
            "a free spin and a ring": (6, ring, {5: np.eye(3)}),
            "an Ising chain": (5, [(i, i + 1, ising) for i in range(4)], {i: np.eye(3) for i in range(5)}),
            "an Ising chain next to a ring": (6, [*[(i, (i + 1) % 3, np.eye(3)) for i in range(3)], (2, 3, ising), (3, 4, ising), (4, 5, ising)],
                                              {3: ising, 4: np.eye(3), 5: np.eye(3)}),
        }  # fmt: skip
        for name, (n, bonds, expected) in clusters.items():
            spec = SpinModelSpec("custom_spin_lattice", n_sites=n, custom_bonds=bonds)
            found = {spin.site: spin.directions for spin in scales_of(spec).unrelaxed}
            self.assertEqual(sorted(found), sorted(expected), name)
            cluster = ref.SpinCluster(n, bonds)
            levels, states = cluster.eigh()
            gaps = np.abs(levels[None] - levels[:, None])
            for site in range(n):
                np.testing.assert_allclose(found.get(site, np.zeros((3, 3))), expected.get(site, np.zeros((3, 3))), atol=1.0e-9)
                for axis in (*np.eye(3), tilted, np.array([0.0, 1.0, -1.0]) / math.sqrt(2.0)):
                    operator = sum(axis[a] * cluster.spin(site, a) for a in range(3))
                    weights = np.abs(states.conj().T @ operator @ states) ** 2
                    frequencies = np.unique(np.round(gaps[weights > 1.0e-9 * np.max(weights)], 6))
                    with self.subTest(cluster=name, site=site, axis=axis):
                        sharp = axis @ expected.get(site, np.zeros((3, 3))) @ axis
                        if sharp > 0.999:  # with two constant neighbours at most |+-J/2 +-J/2|
                            self.assertLessEqual(frequencies.size, 2)
                        elif sharp < 0.001:
                            self.assertGreater(frequencies.size, 2)
        hung, alone = (SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=clusters[name][1]) for name in ("the same, tilted", "a free spin and a ring"))
        along, across, slanted = tuple(tilted), (0.0, 1.0, -1.0), (1.0, 1.0, 1.0)
        rows = (  # the nuclei relax by the components across the field
            (hung, along, "all", 0), (hung, across, "all", 1), (hung, slanted, "all", 1), (hung, across, [0, 1, 2], 0), (hung, across, [5], 1),
            (hung, along, [5], 0), (alone, along, "all", 1), (alone, across, [1, 2], 0), (alone, across, [5], 1),
        )  # fmt: skip
        for spec, field, sources, number in rows:
            for route in ("exact", "symmetry", "tpq") if HAS_CPP else ("exact", "symmetry"):
                if route == "symmetry" and sources != "all":
                    continue
                with self.subTest(route=route, field=field, sources=sources, expected=number):
                    options = {} if route == "symmetry" else {"source_sites": sources}
                    result, seen = solve(route, spec, 5.0 / KB, field_direction=field, **NMR, **options)
                    words = RELAXED_BY_NOTHING.format(number)
                    self.assertEqual([words in text for text in seen if RELAXED_BY_NOTHING[:-15] in text], [True] * (number > 0), seen)
                    with warnings.catch_warnings(record=True) as later:
                        warnings.simplefilter("always")
                        result.compute_nmr_t1("63Cu", hyperfine_T_per_muB=2.5, field_direction=field)
                    self.assertEqual(sum(words in str(w.message) for w in later), int(number > 0))
        # A hyperfine coupling to given neighbours contains the correlations between all sites.
        result, seen = solve("exact", alone, 5.0 / KB, nmr_isotope="63Cu", hyperfine_bonds=[([0.0], 2.5)], source_sites=[1, 2])
        self.assertTrue(any(RELAXED_BY_NOTHING.format(1) in text for text in seen), seen)
        # A coupling that makes a field across the static one from the constant component of the moment, and its transpose.
        tensor = np.outer(across, along) / math.sqrt(2.0)
        for coupling, number in ((tensor, 1), (tensor.T, 0)):
            _, seen = solve("exact", hung, 5.0 / KB, nmr_isotope="63Cu", hyperfine_T_per_muB=coupling, field_direction=along)
            self.assertEqual(sum(RELAXED_BY_NOTHING.format(1) in text for text in seen), number, seen)

    def test_relaxation_through_a_level_left_out(self):
        """
        Spin-1 ions with an easy axis, D = -6 J: within the doublet m = +-1 the exchange is Ising-like and nothing relaxes. The level m = 0 lies
        |D| higher; at temperatures that reach it the spins relax through it. A nucleus in a field across the axis sees the component along it.
        """
        spec = SpinModelSpec("spin1_haldane_chain", n_sites=3, J=1.0, D_aniso=-6.0, boundary="periodic")
        below = [spin.below for spin in scales_of(spec).unrelaxed]
        np.testing.assert_allclose(below, 3 * [6.0], rtol=1.0e-9)
        for t, field, number in ((0.5, (1.0, 0.0, 0.0), 3), (1.15, (1.0, 0.0, 0.0), 3), (1.25, (1.0, 0.0, 0.0), 0), (10.0, (1.0, 0.0, 0.0), 0), (0.5, (0.0, 0.0, 1.0), 0)):
            with self.subTest(t=t, field=field):
                _, seen = solve("exact", spec, t / KB, field_direction=field, **NMR)
                told = [text for text in seen if "nothing in the model relaxes" in text]
                self.assertEqual(len(told), int(number > 0), seen)
                self.assertTrue(all(RELAXED_BY_NOTHING.format(number) + " within their lowest levels" in text for text in told), seen)

    def test_couplings_between_large_groups_are_named(self):
        """
        Chains or layers of more than eight spins relax mostly by themselves, so the broadening does not follow the coupling between them. If it
        is smaller than the broadening, a notice says so.
        """
        ring, chain = (SpinModelSpec("heisenberg_xyz_chain", n_sites=n, J=1.0, boundary=b) for n, b in ((6, "periodic"), (4, "open")))
        self.assertEqual(scales_of(ring).between, 0.0)
        hops = [(first + i, first + i + 1, 1.0) for first in (0, 9) for i in range(8)]
        for joined, slow, between in (([(0, 9, 0.05)], 1.0, 0.05), ([], 1.0, 0.0)):  # two t-J chains of nine sites
            scales = scales_of(SpinModelSpec("tj_lattice", n_sites=18, custom_hoppings=hops + joined, J=0.0))
            self.assertAlmostEqual(scales.slow, slow, places=9)
            self.assertAlmostEqual(scales.between, between, places=9)
        original = thermo_dynamics._slow_couplings_of_low_levels
        for between in (0.2, 0.4, 0.0):  # the broadening is 0.325 meV, with typical states 0.433 meV
            with mock.patch.object(thermo_dynamics, "_slow_couplings_of_low_levels", lambda ext, b=between: (original(ext)[0], b, (), 20)):
                for route in ("exact", "symmetry", "tpq", "gates") if HAS_CPP else ("exact", "symmetry"):
                    expected = int(0.0 < between < (0.433 if route == "tpq" else 0.325))
                    for options in (NMR, {}, {**NMR, "eta_broadening_meV": 0.325}):
                        with self.subTest(between=between, route=route, options=options):
                            result, seen = solve(route, chain if route == "gates" else ring, 5.0 / KB, **options)
                            if "eta_broadening_meV" in options:
                                self.assertIsNone(result._slow_couplings_meV)
                            else:
                                slow, between_groups, unrelaxed, group = result._slow_couplings_meV
                                np.testing.assert_allclose((slow, between_groups), (1.0, between), rtol=1.0e-9)
                                self.assertEqual((unrelaxed, group), ((), 20))
                            self.assertEqual(sum(BETWEEN_GROUPS in text for text in seen), expected if options is NMR else 0, seen)
                            with warnings.catch_warnings(record=True) as later:
                                warnings.simplefilter("always")
                                result.compute_nmr_t1("63Cu", hyperfine_T_per_muB=2.5)
                            found = [str(w.message) for w in later if BETWEEN_GROUPS in str(w.message)]
                            self.assertEqual(len(found), 0 if "eta_broadening_meV" in options else expected)
                            for text in found:  # analytic: a window of 3 / eta
                                advice = f"They are about {between:.3g} meV: compare with an eta_broadening_meV of about {0.3 * between:.2g}, with"
                                self.assertTrue(text.endswith(f"{advice} t_max_meV_inv of at least {float(f'{10.0 / between:.2g}'):g}."), text)

    def test_index_of_a_sensor(self):
        """The NV index is that of zero frequency, whether or not this frequency is listed, with the broadening of the rates."""
        lengths = {"lattice_vectors_angstrom": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 9.0]]}

        def by_hand(cluster, temperature, result):
            """
            For q along x the field of the moments is (q / 2) exp(-q d) (-i, 0, 1) (-i M_x + M_z). Its part across the axis z of the sensor, for
            an isotropic S(q, 0) with the trace S: q^2 exp(-2 q d) 2 S / 3, as a mean over q and in units of (mu_0 / 2)^2.
            """
            total = 0.0
            for q in (0.5, -0.5):
                moments = [2.0 * sum(np.exp(-1j * q * j) * cluster.spin(j, a) for j in range(cluster.n)) / math.sqrt(cluster.n) for a in range(3)]
                window = float(result.times_meV_inv[-1])
                signal = spectrum(*cluster.eigh(), moments, temperature, window, result.nmr_eta_broadening_meV, np.zeros(1))[0]
                total += 0.5 * (q / 4.0) ** 2 * math.exp(-2.0 * abs(q) / 4.0 * 50.0) * 2.0 * signal / 3.0
            return total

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
                bonds = [(a, b, np.eye(3)) for a, b in ref.chain_bonds(size["n_sites"], "boundary" in size)]
                want = by_hand(ref.SpinCluster(size["n_sites"], bonds), 60.0, listed)
                self.assertAlmostEqual(listed.nv_relaxation_rate_index[0] / want, 1.0, delta=3.0e-3)
        for route, strong in (("exact", 40.0), ("symmetry", 40.0), ("gates", 3.0)):
            if route == "gates" and not HAS_CPP:
                continue  # minutes in pure Python
            with self.subTest(route=route):
                pairs = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=[(0, 1, 1.0), (2, 3, strong)], metadata=lengths)
                result, seen = solve(route, pairs, 20.0, nv_standoff_angstrom=50.0, q_vectors=[[0.5], [-0.5]])
                self.assertAlmostEqual(result.nmr_eta_broadening_meV, 2.6 / 8.0, delta=2.0e-3)  # of the weak pair
                cluster = ref.SpinCluster(4, [(0, 1, np.eye(3)), (2, 3, strong * np.eye(3))])
                self.assertAlmostEqual(result.nv_relaxation_rate_index[0] / by_hand(cluster, 20.0, result), 1.0, delta=3.0e-3)
                self.assertEqual(sum(SET_BY_ETA in text for text in seen), 1)  # pairs have sharp levels
                if route != "gates":  # with 1 / T1 in the same run the warning comes once
                    _, seen = solve(route, pairs, 20.0, nv_standoff_angstrom=50.0, q_vectors=[[0.5], [-0.5]], **NMR)
                    self.assertEqual(sum(SET_BY_ETA in text for text in seen), 1)


    def test_lines_near_the_default_broadening(self):
        """
        No line at zero, but the lowest lines at about the default broadening: the rate is that of their flank. The change with a slightly
        larger broadening, which the warning looked at before, passes through zero just there. A ferromagnetic chain of five in a field of
        0.4 J at T = 0.3 J, and a chain of strong and weak bonds (10 and 5 meV) at T = 1 meV, far below its gap, whose rate the end of the
        times makes zero.
        """
        field = SpinModelSpec("heisenberg_xyz_chain", n_sites=5, J=-1.0, hz=0.4)
        bonds = [(i, i + 1, 5.0 if i % 2 else 10.0) for i in range(5)]
        gapped = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=bonds, site_positions=[[float(i)] for i in range(6)])
        tails, ended = "most of it is the tails of lines at higher frequencies", "no line lies near the frequency of the rate"
        for route in ("exact", "symmetry", "gates", "tpq") if HAS_CPP else ("exact", "symmetry"):
            more = {"n_samples": 40} if route == "tpq" else {}
            with self.subTest(route=route, model="ferromagnet in a field"):
                result, seen = solve(route, field, 0.3 / KB, **NMR, **more)
                self.assertEqual([tails in text for text in seen], [True])
                if route == "exact":
                    narrow = {"eta_broadening_meV": result.nmr_eta_broadening_meV / 2.0, "t_max_meV_inv": 16.0}
                    half, silent = solve(route, field, 0.3 / KB, **NMR, **narrow)
                    self.assertLess(half.nmr_inv_t1_s_inv[0], 0.3 * result.nmr_inv_t1_s_inv[0])  # the reason for the warning
                    self.assertEqual(silent, [])  # a broadening that was given is the choice of the user
                    signal = spectrum(*ref.SpinCluster(5, [(a, b, -np.eye(3)) for a, b in ref.chain_bonds(5, False)], (0.0, 0.0, 0.4)).eigh(),
                                      [2.0 * ref.SpinCluster(5, [], (0.0, 0.0, 0.0)).spin(i, a) / math.sqrt(5.0) for i in range(5) for a in (0, 1)],
                                      0.3 / KB, 8.0, result.nmr_eta_broadening_meV * 1.25, np.zeros(1))[0]  # fmt: skip
                    slope = math.log(0.5 * (GAMMA_CU63 * 2.5) ** 2 * HBAR * signal / result.nmr_inv_t1_s_inv[0]) / math.log(1.25)
                    self.assertLess(abs(slope), 0.7)  # negative control: the former measure, which warned above 0.7, is silent
            if route != "gates":  # minutes
                with self.subTest(route=route, model="gap"):
                    result, seen = solve(route, gapped, 1.0 / KB, **NMR, **more)
                    self.assertEqual([(tails if route == "tpq" else ended) in text for text in seen], [True])
                    self.assertEqual(result.nmr_inv_t1_s_inv[0] == 0.0, route != "tpq")
        # At a temperature where both models have lines near zero nothing is said.
        for model, temperature in ((gapped, 20.0), (SpinModelSpec("heisenberg_xyz_chain", n_sites=6, J=1.0), 2.0)):
            self.assertEqual(solve("exact", model, temperature / KB, **NMR)[1], [])

    def test_index_beside_the_rate(self):
        """
        Far above a ring of six only its conserved total spin counts: the NV index is that of a sharp line, 1 / T1 is not. A run that gives
        both tells it, as one that gives the index alone; a run whose 1 / T1 is already named says it once.
        """
        lengths = {"lattice_vectors_angstrom": [[3.8, 0.0, 0.0], [0.0, 3.8, 0.0], [0.0, 0.0, 6.0]]}
        ring = SpinModelSpec("heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=1.0, metadata=lengths)
        chain = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=1.0, metadata=lengths)
        index, rate = "the NV relaxation index is set by", "the relaxation rate 1 / T1 is set by"
        cases = [(r, ring, d, n) for r in ("exact", "symmetry") for d, n in ((20.0, 1), (3.0, 0))] + ([("gates", chain, 50.0, 1)] if HAS_CPP else [])
        for route, model, distance, count in cases:
            with self.subTest(route=route, distance=distance):
                for more in (NMR, {}):
                    told = solve(route, model, 2.0 / KB, nv_standoff_angstrom=distance, **more)[1]
                    self.assertEqual([index in text for text in told], [True] * count, told)
        pair = SpinModelSpec("heisenberg_xyz_chain", n_sites=2, J=1.0, metadata=lengths)
        for more, words in ((NMR, rate), ({}, index)):
            told = solve("exact", pair, 2.0 / KB, nv_standoff_angstrom=20.0, **more)[1]
            self.assertEqual([words in text for text in told], [True])


class TestBridgeOfASensorAndANucleus(unittest.TestCase):
    """`evaluate_defect_relaxometry_and_nmr_bridge`: both rates from S(q, w) at their frequencies, with the broadening that rates need."""

    AREA = {"site_area_angstrom2": 14.44}  # of a square of 3.8 angstrom

    def bridge(self, source, temperature=None, **options):
        """Rates of the sensor and of the nucleus [1/s], the warnings of the result, and all warnings."""
        more = {} if temperature is None else {"temperatures_K": (temperature,)}
        quick = dict(wait_times_us=[0.0, 1.0], cw_freqs_MHz=[2870.0], standoff_distance_angstrom=5.0)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            out = eq.evaluate_defect_relaxometry_and_nmr_bridge(source, **{**quick, **more, **options})
        rates = np.array([out["sensor_stray_field_t1_rate_per_s"][0], out["nmr_inv_t1_per_s"][0]])
        self.assertAlmostEqual(1.0e6 * out["sensor_stray_field_t1_rate_per_us"][0], rates[0], delta=1.0e-12 * rates[0])
        # The state m_s = 0 of the spin-1 sensor leaves to two others, and the three populations relax with three times the rate of one way.
        curve = out["t1_relaxometry_curve"]
        added = curve["total_t1_rate_per_us"] - curve["intrinsic_t1_rate_per_us"]
        self.assertAlmostEqual(added, 3.0e-6 * rates[0], delta=1.0e-9 * curve["total_t1_rate_per_us"])
        return rates, out["warnings"], [str(w.message) for w in seen]

    def test_a_locked_pair_only_dilutes_the_rates(self):
        """A chain of four with J = 1 meV, alone and beside a pair that 60 meV lock into a singlet: 4 / 6 of the rates."""
        sites = [[float(i), 0.0, 0.0] for i in range(6)]
        bonds = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)]
        alone = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=bonds, site_positions=sites[:4])
        both = SpinModelSpec("custom_spin_lattice", n_sites=6, custom_bonds=bonds + [(4, 5, 60.0)], site_positions=sites)
        mesh = [[2.0 * math.pi * k / 8, 0.0, 0.0] for k in range(-4, 5)]
        area = self.AREA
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

    def test_each_rate_at_its_own_frequency(self):
        """
        Free spins in a field along z, levels 1 meV apart. The stray field counts the moment along q and that along z equally, so the sensor
        sees (relative to zero field and zero frequency) p_up / 2 on the line of a flip, p_down / 2 at the opposite frequency, and at zero the
        fluctuations of S_z, 2 p_up p_down. The nucleus is at zero, where the moments across z have no weight.
        """
        ghz = 241.7989242  # of 1 meV  # ref: CODATA 2018, e / h
        mesh = [[2.0 * math.pi * k / 4, 0.0, 0.0] for k in range(-2, 3)]
        common = dict(n_sites=2, custom_bonds=[(0, 1, 1.0e-9)], site_positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        options = {"q_vectors": mesh, "eta_broadening_meV": 0.1, "t_max_meV_inv": 50.0, **NMR}
        free, split = (
            solve("exact", SpinModelSpec("custom_spin_lattice", **common, **field), 20.0, **options)[0]
            for field in ({}, {"B_cubic": (0.0, 0.0, 1.0)})
        )
        area = self.AREA
        reference = self.bridge(free, sensor_freq_GHz=0.0, **area)[0]
        up = 1.0 / (1.0 + math.exp(-1.0 / (20.0 * KB)))  # the lower level: the field term is -B.S
        for w, expected in ((1.0, 0.5 * up), (1.1, 0.5 * up * math.exp(-0.5)), (-1.0, 0.5 * (1.0 - up)), (0.0, 2.0 * up * (1.0 - up)), (0.5, 0.0)):
            with self.subTest(frequency=w):
                sensor, nucleus = self.bridge(split, sensor_freq_GHz=ghz * w, **area)[0] / reference
                self.assertAlmostEqual(sensor, expected, delta=1.0e-5)
                self.assertLess(nucleus, 1.0e-12)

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
        # A ring of four has too few levels for the rate of the nucleus. The bridge says so itself, also of a run that has given its 1 / T1.
        small, zone = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, boundary="periodic", J=1.0), [[0.5 * math.pi * k] for k in range(-2, 3)]
        for more, count in ((NMR, 1), ({}, 0)):
            result, run = solve("exact", small, 2.0 / KB, q_vectors=zone, **more)
            for couplings in (None, [((0.0,), 1.5)]):
                named = self.bridge(result, hyperfine_bonds=couplings)[1]
                self.assertEqual((len(run), sum("Relaxation of the nucleus" in text for text in named)), (count, 1))
        # That of the run is about its own field direction. With the field along x the rate contains S_z, which only Jx - Jy relaxes.
        exchange = np.diag([0.94, 1.0, 0.82])
        uneven = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=[(i, (i + 1) % 4, exchange) for i in range(4)], site_positions=[[float(i)] for i in range(4)])
        along_x = {"field_direction": (1.0, 0.0, 0.0)}
        result, run = solve("exact", uneven, 30.0, q_vectors=zone[1:], **NMR)
        self.assertEqual(run, [])
        for source, count in ((result, 0), (uneven, 1)):  # a model: the bridge makes the run, for its own field direction
            _, named, seen = self.bridge(source, 30.0, **along_x)
            self.assertEqual(sum("Relaxation of the nucleus" in text for text in named), 1)
            self.assertEqual(sum("spin dynamics (exact_lehmann)" in text and SET_BY_ETA in text for text in seen), count, seen)

    def test_chosen_source_site(self):
        """
        An open chain whose last bond is Ising-like: nothing relaxes the component of the last spin along z. A nucleus at the source site, the
        first, sees that site alone. The sensor sees its correlations with all sites, a part of them constant in time. (Field along x.)
        """
        bonds = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, np.diag([0.0, 0.0, 1.0]))]
        spec = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=bonds, site_positions=[[float(i)] for i in range(4)])
        x, z = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
        for sources, field, expected in (([0], x, ["sensor"]), ("all", x, ["sensor", "nucleus"]), ("all", z, ["sensor"])):  # across z: not S_z
            result = solve("exact", spec, 20.0, q_vectors=[[0.5 * math.pi * k] for k in range(-2, 3)], source_sites=sources)[0]
            named = self.bridge(result, field_direction=field)[1]
            told = [x for x in ("sensor", "nucleus") if any(f"Relaxation of the {x}" in text and RELAXED_BY_NOTHING.format(1) in text for text in named)]
            self.assertEqual(told, expected, named)

    def rate_of_a_nucleus(self, cluster, temperature, result, hyperfine, across):
        """1 / T1 [1/s] of nuclei on the sites of the spins (mean over them) from the levels; the field is across the two axes `across`."""
        operators = [2.0 * cluster.spin(i, a) / math.sqrt(cluster.n) for i in range(cluster.n) for a in across]
        line = spectrum(*cluster.eigh(), operators, temperature, result.times_meV_inv[-1], result._eta_of_the_rates, np.zeros(1))[0]
        return 0.5 * (GAMMA_CU63 * hyperfine) ** 2 * HBAR * line

    def test_three_wave_vectors(self):
        """With three wave vectors a list of 3 x 3 matrices has the shape (3, 3, 3) in both orders. Rings in a field along z, Jz = 0.3 J."""
        for n in (3, 4):
            bonds = [(i, j, np.diag([1.0, 1.0, 0.3])) for i, j in ref.chain_bonds(n, True)]
            cluster, turned = ref.SpinCluster(n, bonds, (0.0, 0.0, 0.5)), []
            spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=n, boundary="periodic", Jx=1.0, Jy=1.0, Jz=0.3, hz=0.5)
            result = solve("exact", spec, 20.0, q_vectors=[[2.0 * math.pi * k / n] for k in range(n)], **NMR)[0]
            for direction, across in (((1.0, 0.0, 0.0), (1, 2)), ((0.0, 0.0, 1.0), (0, 1))):
                with self.subTest(sites=n, field=direction):
                    rates = self.bridge(result, field_direction=direction, **self.AREA)[0]  # A = 1.5 T per Bohr magneton by default
                    own = self.rate_of_a_nucleus(cluster, 20.0, result, 1.5, across)
                    self.assertAlmostEqual(rates[1] / own, 1.0, delta=2.0e-4)
                    turned.append(own)
            self.assertGreater(abs(turned[0] / turned[1] - 1.0), 0.05)  # negative control: the two directions differ
        # The function itself: both orders, and with a fourth wave vector without weight (which leaves no doubt about the order).
        rng = np.random.default_rng(5)
        roots = rng.normal(size=(3, 3, 3)) + 1.0j * rng.normal(size=(3, 3, 3))
        spectra = roots @ np.swapaxes(roots.conj(), 1, 2)
        q, couplings = np.array([[0.0], [2.0], [-2.0], [1.0]]), [((1.0,), np.diag([1.0, 2.0, 3.0])), ((-0.5,), 0.4)]
        known = eq.moriya_t1_form_factor_rate(q, np.concatenate([spectra, np.zeros((1, 3, 3))]), couplings)["nmr_inv_t1_s_inv"] * 4.0 / 3.0
        for order in (spectra, np.moveaxis(spectra, 0, -1)):
            self.assertAlmostEqual(eq.moriya_t1_form_factor_rate(q[:3], order, couplings)["nmr_inv_t1_s_inv"] / known, 1.0, delta=1.0e-12)

    def test_the_sense_of_a_spiral(self):
        """
        With a DM exchange across the chain the moments turn in one sense along it, and S_xz(q) has an imaginary part: the stray field above
        depends on the sense. Against a direct sum over the fields of the moments (analytic: B = mu_0 / 4 pi (3 r (r.m) - m r^2) / r^5) of a
        sheet of independent rings, averaged over the lateral position of the sensor.
        """
        distance, side, axis, mesh = 5.0, 3.8, np.array([0.8, -0.2, -0.55]), [[2.0 * math.pi * k / 3] for k in range(3)]
        across = np.eye(3) - np.outer(axis, axis) / (axis @ axis)
        x, row = np.meshgrid(np.arange(-150, 151), np.arange(-30, 31))
        kernels = np.zeros((3, 3, 3), dtype=complex)  # rate = sum_q sum_ab K_ba(q) S_ab(q)
        for shift in np.ndindex(4, 2):
            r = 1.0e-10 * np.stack([(shift[0] / 4.0 - x) * side, (shift[1] / 2.0 - row) * side, np.full(x.shape, distance)], axis=-1)
            length = np.linalg.norm(r, axis=-1)[..., None, None]
            field = 1.0e-7 * 9.2740100783e-24 * (3.0 * r[..., :, None] * r[..., None, :] / length**5 - np.eye(3) / length**3)  # T per mu_B
            for k, (q,) in enumerate(mesh):
                wave = np.einsum("jx,jxab->jab", np.exp(1j * q * x), field)
                kernels[k] += np.einsum("jab,ac,jcd->bd", wave.conj(), across, wave) / 24.0  # the mean over 8 positions and 3 wave vectors
        rates = []
        for sense in (1.0, -1.0):
            bond = np.diag([0.9, 0.5, 0.7]) + sense * np.array([[0.0, 0.0, -0.6], [0.0, 0.0, 0.0], [0.6, 0.0, 0.0]])  # D along y
            bonds, h = [(i, (i + 1) % 3, bond) for i in range(3)], (0.1, 0.3, 0.4)
            spec = SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=bonds, site_positions=[[float(i)] for i in range(3)], B_cubic=h)
            run, cluster = solve("exact", spec, 8.0, q_vectors=mesh, **NMR)[0], ref.SpinCluster(3, bonds, h)
            given = dict(nv_axis=tuple(axis), sensor_freq_GHz=2.87, standoff_distance_angstrom=distance, lattice_constant_angstrom=side)
            found, own = self.bridge(run, **given, **self.AREA)[0][0], []
            for kernel in (kernels, np.swapaxes(kernels, 1, 2)):
                operators = []
                for (q,), (weights, modes) in zip(mesh, map(np.linalg.eigh, kernel)):
                    waves = [sum(np.exp(-1j * q * i) * 2.0 * cluster.spin(i, a) for i in range(3)) / math.sqrt(3.0) for a in range(3)]
                    operators += [math.sqrt(max(w, 0.0)) * sum(m.conj() * o for m, o in zip(mode, waves)) for w, mode in zip(weights, modes.T)]
                at = np.array([2.87 / 241.7989242])  # the frequency of the sensor [meV]
                line = spectrum(*cluster.eigh(), operators, 8.0, run.times_meV_inv[-1], run.nmr_eta_broadening_meV, at)[0]
                own.append(0.5 * (2.0028 * 9.2740100783e-24 / 1.054571817e-34) ** 2 * HBAR * line)
            self.assertAlmostEqual(found / own[0], 1.0, delta=2.0e-3)  # the sums in real space end at 150 sites and 30 chains
            self.assertGreater(abs(own[1] / own[0] - 1.0), 0.05)  # negative control: the other sense
            rates.append(found)
        self.assertGreater(abs(rates[0] / rates[1] - 1.0), 0.1)

    def test_mean_over_q_z(self):
        """
        A spectrum without the sites of its run: wave vectors that differ only in q_z count as one, with their mean. That over q_z = 0 and pi has
        no correlations between two layers, like the value at q_z = pi / 2. They are coupled by 1 meV, so that q_z = 0 alone gives another rate.
        """
        sites, bonds = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0]], [(0, 1, 0.5), (2, 3, 0.5), (0, 2, 1.0), (1, 3, 1.0)]
        spec = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=bonds, site_positions=sites)
        given = {"lattice_constant_angstrom": 3.8, **self.AREA}
        rates = []
        for along_z in ((0.0, math.pi), (0.5 * math.pi,), (0.0,)):
            mesh = [[math.pi * k, math.pi * m, q] for k in range(2) for m in range(2) for q in along_z]
            result = solve("exact", spec, 15.0, q_vectors=mesh, source_sites="all", omegas_meV=[0.0])[0]
            names = ("q_vectors", "omegas_meV", "temperatures_K", "sqw_tensor", "sqw_total", "observable")
            rates.append(self.bridge(SimpleNamespace(**{name: getattr(result, name) for name in names}), **given)[0][0])
        self.assertAlmostEqual(rates[0] / rates[1], 1.0, delta=1.0e-6)
        self.assertGreater(abs(rates[2] / rates[1] - 1.0), 0.2)

    def test_runs_without_all_components(self):
        """Both rates need the fluctuations of all three components: a run that has only some of them is refused, not counted as if it had all."""
        spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, boundary="periodic", J=1.0)
        mesh = [[0.5 * math.pi * k] for k in range(-2, 3)]
        for components, missing in ((("z",), "no x and y: repeat"), (("x", "y"), "no z: repeat")):
            result = solve("exact", spec, 20.0, q_vectors=mesh, components=components)[0]
            with self.subTest(components=components), self.assertRaisesRegex(ValueError, missing):
                self.bridge(result)

    def test_observable_g_tensor_and_temperatures(self):
        """A run for spins with a g tensor gives the rates of the run for moments, and several temperatures those of single runs."""
        # mu_a = sum_b g_ab S_b with a g that is not symmetric
        g, mesh = np.array([[2.1, 0.4, 0.1], [-0.2, 2.3, 0.0], [0.5, 0.0, 1.9]]), [[0.5 * math.pi * k] for k in range(-2, 3)]
        bonds = [(i, j, np.diag([1.0, 0.8, 0.4])) for i, j in ref.chain_bonds(4, True)]
        spec = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=bonds, hz=0.4, site_positions=[[float(i)] for i in range(4)])
        common = dict(method="exact_lehmann", q_vectors=mesh, source_sites="all", g_tensor=g)
        found = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, temperatures, observable in (("moments", [10.0, 20.0, 40.0], "magnetic_moment"), ("spins", [20.0], "spin")):
                run = eq.run_finite_t_spin_dynamics(spec, temperatures, observable=observable, **common)
                out = eq.evaluate_defect_relaxometry_and_nmr_bridge(run, wait_times_us=[0.0, 1.0], cw_freqs_MHz=[2870.0], **self.AREA)
                found[name] = np.array([out["sensor_stray_field_t1_rate_per_s"], out["nmr_inv_t1_per_s"]])
            without = eq.run_finite_t_spin_dynamics(spec, [20.0], observable="spin", **{**common, "g_tensor": None})
            plain = eq.evaluate_defect_relaxometry_and_nmr_bridge(
                without, wait_times_us=[0.0, 1.0], cw_freqs_MHz=[2870.0], **self.AREA
            )
        self.assertEqual(found["moments"].shape, (2, 3))
        np.testing.assert_allclose(found["spins"][:, 0], found["moments"][:, 1], rtol=1.0e-9)
        for k, temperature in enumerate((10.0, 20.0, 40.0)):
            alone = self.bridge(solve("exact", spec, temperature, q_vectors=mesh, g_tensor=g)[0], standoff_distance_angstrom=25.0, **self.AREA)[0]
            np.testing.assert_allclose(alone, found["moments"][:, k], rtol=1.0e-9)
        self.assertGreater(abs(found["moments"][0, 0] / found["moments"][0, 2] - 1.0), 0.05)  # negative controls: temperature and g tensor count
        self.assertGreater(abs(plain["nmr_inv_t1_per_s"][0] / found["spins"][1, 0] - 1.0), 0.02)
        # The nucleus by hand: the field is along z, and A = 1.5 T per Bohr magneton acts on the x and y components of g S.
        cluster = ref.SpinCluster(4, bonds, (0.0, 0.0, 0.4))
        moments = [sum(g[a, b] * cluster.spin(i, b) for b in range(3)) / 2.0 for i in range(4) for a in (0, 1)]  # / 2: the mean of four sites
        run = solve("exact", spec, 20.0, q_vectors=mesh[1:], g_tensor=g)[0]  # the four wave vectors of the ring, each once
        line = spectrum(*cluster.eigh(), moments, 20.0, run.times_meV_inv[-1], run._eta_of_the_rates, np.zeros(1))[0]
        self.assertAlmostEqual(0.5 * (GAMMA_CU63 * 1.5) ** 2 * HBAR * line / self.bridge(run, **self.AREA)[0][1], 1.0, delta=1.0e-3)

    def ions(self, ring=False, **options):
        """Three Yb3+ ions in a row or ring, whose lowest doublets are coupled as spins of 1/2 by 0.5 meV, with two doublets 54 meV apart."""
        ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B40": 0.06, "B44": 0.3, "B20": -1.4}})
        doublet = [np.pad(m, (0, 2)) for m in ref.spin_matrices(1)]  # the lowest two of four levels
        lattice = eq.LocalMultipletExpansion(
            ion,
            d_keep=4,
            num_sites=3,
            bonds=[(0, 1, "nn"), (1, 2, "nn")] + [(2, 0, "nn")] * ring,
            bond_exchange_ops_meV={"nn": 0.5 * sum(np.kron(m, m) for m in doublet)},
            site_positions=np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
        )
        wave_vectors = [[0.0, 0.0], [math.pi, 0.0], [-math.pi, 0.0]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return lattice, lattice.solve([10.0], compute_dynamics=True, **{"method": "exact_lehmann", "q_vectors": wave_vectors, **options})

    def test_lattices_of_ions(self):
        """The rate of the nucleus is the 1 / T1 of the run, whatever frequencies the run was asked for, and a sum over the levels."""
        mesh = [[2.0 * math.pi * k / 3, 0.0] for k in range(-1, 2)]
        routes = [{"method": "exact_lehmann"}]
        routes += [{"method": "ftlm", "dynamics_method": "barthel_tfd"}] if HAS_CPP else []
        for route in routes:
            with self.subTest(**route):
                lattice, run = self.ions(nmr_isotope="63Cu", hyperfine_T_per_muB=1.5, q_vectors=mesh, **route)
                values = self.bridge(run, **self.AREA)[0]
                self.assertAlmostEqual(values[1] / run.nmr_inv_t1_s_inv[0], 1.0, delta=1.0e-9)
                other = self.ions(nmr_isotope="63Cu", hyperfine_T_per_muB=1.5, q_vectors=mesh, omegas_meV=[1.0, 2.0], **route)[1]
                np.testing.assert_allclose(self.bridge(other, **self.AREA)[0], values, rtol=2.0e-3)
                if route["method"] == "exact_lehmann":
                    e, v = np.linalg.eigh(lattice.build_dense_hamiltonian_meV())
                    p = np.exp(-(e - e[0]) / (KB * 10.0))
                    p, width, line = p / p.sum(), run._eta_of_the_rates, 0.0
                    for site in range(3):
                        for moment in lattice.moment_ops_keep_muB[:2]:  # the field is along z
                            m = v.conj().T @ np.kron(np.kron(np.eye(4**site), moment), np.eye(4 ** (2 - site))) @ v
                            m = m - (p @ np.diag(m)) * np.eye(e.size)
                            line += np.sum(p[:, None] * np.abs(m) ** 2 * np.exp(-0.5 * (np.subtract.outer(e, e) / width) ** 2)) / 3.0
                    own = 0.5 * (GAMMA_CU63 * 1.5) ** 2 * HBAR * math.sqrt(2.0 * math.pi) / width * line
                    self.assertAlmostEqual(values[1] / own, 1.0, delta=1.0e-4)
                    self.assertGreater(run.eta_broadening_meV / width, 2.0)  # negative control: the spectrum is broader than the rate needs

    def test_a_result_with_a_spectrum_only(self):
        """Without time functions or a model both rates come from the nearest frequency, and a warning tells if there is none near."""
        ring = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, boundary="periodic", J=1.0)
        bond = np.array([[0.9, 0.0, -0.6], [0.0, 0.5, 0.0], [0.6, 0.0, 0.7]])  # D along y: the sign of the imaginary part of S_xz(q) counts
        turning = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=[(i, (i + 1) % 4, bond) for i in range(4)],
                                site_positions=[[float(i)] for i in range(4)], B_cubic=(0.1, 0.3, 0.4))  # fmt: skip
        mesh, near, far = [[0.5 * math.pi * k] for k in range(-2, 3)], [-0.1, 0.0, 0.0119, 0.1], [1.0, 2.0]
        third = [[2.0 * math.pi * k / 3, 0.0] for k in range(3)]
        in_time = {"wightman_tensor_qt": None, "wightman_tensor_spacetime": None}
        for omegas, reason in ((near, None), (far, "no frequency near these")):
            run = solve("exact", ring, 20.0, q_vectors=mesh, omegas_meV=omegas, eta_broadening_meV=0.2, t_max_meV_inv=40.0)[0]
            spiral = solve("exact", turning, 8.0, q_vectors=mesh[1:], omegas_meV=omegas, eta_broadening_meV=0.2, t_max_meV_inv=40.0)[0]
            ions = self.ions(ring=True, omegas_meV=omegas, eta_broadening_meV=0.1, q_vectors=third)[1]
            for name, whole, dropped in (
                ("spins", run, in_time),
                ("spins, only the sum", run, {**in_time, "sqw_tensor": None}),
                ("spiral", spiral, in_time),
                ("ions", ions, {"_source": None}),
            ):
                with self.subTest(result=name, omegas=omegas):
                    values, named, _ = self.bridge(dataclasses.replace(whole, **dropped), **self.AREA)
                    self.assertEqual([reason in text for text in named if "has only a spectrum" in text], [True] * (reason is not None), named)
                    complete = self.bridge(whole, **self.AREA)[0]
                    if reason is None:
                        np.testing.assert_allclose(values, complete, rtol=2.0e-2)
                    else:  # negative control
                        self.assertTrue(np.any(np.abs(values / complete - 1.0) > 0.15), values / complete)


class TestTensorOfSpectra(unittest.TestCase):
    def test_one_line(self):
        """One level with the matrix A of its moments: A times the integral of the damped wave over the window, by the trapezoidal rule."""
        rng = np.random.default_rng(5)
        m = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        a, line, eta = m @ m.conj().T, 0.9, 0.4  # a positive matrix; meV
        times, omegas = np.linspace(0.0, 4.0, 41), np.array([0.6, 0.9, 1.3])  # eta t = 1.6 at the end: the last time counts
        got = thermo_dynamics._tensor_spectrum(np.exp(-1j * line * times) * a[None, :, :, None, None], times, omegas, eta)
        for k, omega in enumerate(omegas):
            whole = np.trapezoid(2.0 * np.cos((omega - line) * times) * np.exp(-0.5 * (eta * times) ** 2), times)  # analytic
            self.assertGreater(whole, 0.0)
            np.testing.assert_allclose(got[0, :, :, 0, k], whole * a, rtol=0, atol=1.0e-12 * np.abs(a).max() * times[-1])

    def test_a_window_cut_short_gives_no_negative_weight(self):
        """
        Two lines with matrices of rank one, and a window that ends long before the broadening does: the integral over the times has negative
        eigenvalues between the lines. The spectrum is the nearest matrix without them.
        """
        rng = np.random.default_rng(6)
        vectors = rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))
        times, omegas = np.linspace(0.0, 6.0, 121), np.linspace(-2.0, 4.0, 25)
        parts = [np.outer(v, v.conj()) for v in vectors]
        correlator = sum(np.exp(-1j * line * times)[:, None, None] * part for line, part in zip((0.4, 1.5), parts))
        got = thermo_dynamics._tensor_spectrum(correlator.transpose(1, 2, 0)[None, :, :, None, :], times, omegas, 0.1)
        lowest = 0.0
        for k, omega in enumerate(omegas):
            wave = lambda line: np.trapezoid(2.0 * np.cos((omega - line) * times) * np.exp(-0.5 * (0.1 * times) ** 2), times)  # noqa: E731
            raw = sum(wave(line) * part for line, part in zip((0.4, 1.5), parts))
            values, vectors = np.linalg.eigh(raw)
            lowest = min(lowest, float(values[0]))
            np.testing.assert_allclose(got[0, :, :, 0, k], (vectors * np.maximum(values, 0.0)) @ vectors.conj().T, atol=1.0e-10 * np.abs(raw).max())
        self.assertLess(lowest, -1.0)  # negative control: the integral alone is no spectrum

    def test_all_components_without_inversion(self):
        """
        S_ab(q, w) and chi''_ab(q, w) = [S_ab(q, w) - S_ba(-q, -w)] / 2 of three spins with an antisymmetric exchange in a field, where
        neither q and -q nor ab and ba are the same, from the levels of an own matrix.
        """
        d = np.array([0.5, -0.4, 0.8])
        turn = np.array([[0.0, d[2], -d[1]], [-d[2], 0.0, d[0]], [d[1], -d[0], 0.0]])  # d . (S_i x S_j)
        bonds, field = [(0, 1, np.eye(3) + turn), (1, 2, 0.6 * np.eye(3) - 0.5 * turn)], (0.3, 0.2, 0.5)
        cluster = ref.SpinCluster(3, bonds, fields=field)
        spec = SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=bonds, site_positions=[[0.0], [1.0], [2.0]], B_cubic=field)
        q, omegas, kt, eta = 1.1, np.linspace(-2.5, 2.5, 21), 0.7, 0.2
        want = {sign: coupled_by_hand(cluster, [[0.0], [1.0], [2.0]], np.array([sign * q]), kt, eta, np.zeros((3, 3)), omegas) for sign in (1, -1)}
        response = lambda chi: 0.5j * (np.swapaxes(chi.conj(), -1, -2) - chi)  # noqa: E731
        self.assertGreater(np.abs(want[1][3] - want[-1][3]).max(), 0.1 * np.abs(want[1][3]).max())  # negative controls: q and -q, ab and ba
        self.assertGreater(np.abs(want[1][3] - np.swapaxes(want[1][3], 1, 2)).max(), 0.1 * np.abs(want[1][3]).max())
        for route in ("exact", "gates") if HAS_CPP else ("exact",):
            for listed in ([[q], [-q]], [[q]]):  # with -q in the list, or found by the package itself
                with self.subTest(route=route, q=listed):
                    result, _ = solve(route, spec, kt / KB, q_vectors=listed, omegas_meV=omegas, eta_broadening_meV=eta, t_max_meV_inv=35.0, source_sites="all")
                    for k, sign in enumerate((1, -1)[: len(listed)]):
                        _, _, chi, s = want[sign]
                        limit = 2.0e-3 if route == "exact" else 2.0e-2
                        np.testing.assert_allclose(result.sqw_tensor[0, :, :, k], s.transpose(1, 2, 0), atol=limit * np.abs(s).max())
                        np.testing.assert_allclose(result.chi_imag_tensor[0, :, :, k], response(chi).transpose(1, 2, 0), atol=limit * np.abs(chi).max())
                    if route == "exact" and len(listed) == 2:  # C(-q, t) taken from the list, or given beside it
                        times = {"times_meV_inv": result.times_meV_inv, "omegas_meV": omegas, "eta_meV": eta, "temperatures_K": result.temperatures_K}
                        given = dict(times, wightman_tensor_qt=result.wightman_tensor_qt, q_vectors=np.array(listed), vv_tensor_emu_per_mol=np.zeros((3, 3)))
                        spectra = thermo_dynamics._wightman_tensor_time_to_frequency_spectra
                        alone, beside = spectra(**given), spectra(**given, wightman_tensor_neg_qt=result.wightman_tensor_qt[:, :, :, ::-1])
                        for a, b in zip((*alone[:3], *alone[4]), (*beside[:3], *beside[4])):
                            np.testing.assert_allclose(a, b, atol=1.0e-12 * np.nanmax(np.abs(b), initial=1.0))


def dawson(x):
    """Dawson function exp(-x^2) int_0^x exp(y^2) dy, the real part of a Gaussian line, to double precision (G. B. Rybicki, Comput. Phys. 3, 85 (1989))."""
    x = np.asarray(x, dtype=float)
    even = 2.0 * np.round(x / 0.4)
    odd = np.arange(-41.0, 42.0, 2.0)
    return np.sum(np.exp(-((x[..., None] - 0.2 * (even[..., None] + odd)) ** 2)) / (even[..., None] + odd), axis=-1) / math.sqrt(math.pi)


def coupled_by_hand(cluster, positions, q, t, eta, exchange, frequencies, *, g=2.0, polarization=None):
    """
    Static chi_0(q), its part without the elastic line, and chi(q, w) and S(q, w) (n_w, 3, 3) of clusters coupled by J(q) = `exchange`, from the
    levels of one cluster, in units of mu_B^2. With chi_0(w) = V^dag (G - w)^-1 s V for its lines at the gaps G (s is their sign), the response
    of the coupled clusters is V^dag (G + s V J V^dag - w)^-1 s V: the eigenvalues of this matrix are their lines, Gaussians of the width eta.
    `g` is a number, one tensor, or one for each site; `polarization` is a susceptibility without frequency dependence that the exchange
    dresses as well, here lines at +-3e4 meV.
    """
    levels, states = cluster.eigh()
    p = np.exp(-(levels - levels[0]) / t)
    p /= np.sum(p)
    phases = np.exp(-1j * np.asarray(positions, dtype=float).reshape(cluster.n, -1) @ np.atleast_1d(q))
    tensors = np.broadcast_to(np.asarray(g, dtype=float) if np.ndim(g) else g * np.eye(3), (cluster.n, 3, 3))
    spins = np.array([[cluster.spin(i, a) for a in range(3)] for i in range(cluster.n)])
    moments = np.einsum("i,iab,ibnm->anm", phases, tensors, spins) / math.sqrt(cluster.n)
    moments = np.array([states.conj().T @ m @ states for m in moments])
    moments -= np.einsum("ann,n->a", moments, p)[:, None, None] * np.eye(levels.size)
    gaps, drops = levels[None] - levels[:, None], p[:, None] - p[None]
    moving = np.abs(gaps) > 1.0e-9
    rest = np.einsum("anm,bnm,nm->ab", moments, moments.conj(), p[:, None] * ~moving)
    moving &= np.abs(drops) > 1.0e-300
    gap, sign = gaps[moving], np.sign(drops[moving])
    v = (np.sqrt(np.abs(drops)) * moments)[:, moving].conj().T
    if polarization is not None:
        strengths, axes = np.linalg.eigh(polarization)
        axes, strengths = axes[:, strengths > 1.0e-14], strengths[strengths > 1.0e-14]
        gap, sign = (np.concatenate([x, np.repeat([y, -y], strengths.size)]) for x, y in ((gap, 3.0e4), (sign, 1.0)))
        v = np.concatenate([v, *2 * [(axes * np.sqrt(0.5 * 3.0e4 * strengths)).T]])
    lines, modes = np.linalg.eig(np.diag(gap) + sign[:, None] * (v @ exchange @ v.conj().T))
    assert np.max(np.abs(lines.imag)) < 1.0e-6 and np.min(np.abs(lines.real)) > 1.0e-9  # not beyond the order
    lines, parts = lines.real, np.einsum("am,mb->mab", v.conj().T @ modes, np.linalg.inv(modes) @ (sign[:, None] * v))
    slow = np.einsum("la,lb,l->ab", v.conj(), v, sign / gap)
    static = slow + rest / t
    dressed = [np.linalg.solve(np.eye(3) + x @ exchange, x) for x in (static, slow)]
    bell = lambda y: math.sqrt(2.0 * math.pi) / eta * np.exp(-0.5 * (y / eta) ** 2)  # noqa: E731
    w, width = np.asarray(frequencies)[:, None], math.sqrt(2.0) * eta
    chi = np.einsum("wm,mab->wab", 2.0 / width * dawson((lines - w) / width) + 0.5j * bell(w - lines), parts)
    spectrum = np.einsum("wm,mab->wab", bell(w - lines) / -np.expm1(-np.maximum(lines / t, -700.0)), parts)
    return static, slow, chi, spectrum + t * (dressed[0] - dressed[1]) * bell(w)[:, :, None]


def stated_doubt(warnings):
    """The error of S(q, w) of coupled clusters at low temperature that a warning states, as a part of the largest value; 0 without one."""
    texts = [text for text in warnings if "next to w = 0, S(q, w) of the coupled clusters may be wrong" in text]
    return max((float(text.split(" % of its largest value")[0].split()[-1]) / 100.0 for text in texts), default=0.0)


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
        # Times that end before the kernel exp(-pi t / beta): the estimate of the error is not far below the error and at most ten times it.
        times = np.arange(101) * 0.08
        for w in (0.3, 0.5, 0.9):
            exact = 2.0 * math.tanh(0.5 * w / 0.03) / w
            found, error = thermo_dynamics._static_susceptibility(np.cos(w * times).reshape(1, 1, -1), times, np.array([0.03 / KB]))
            self.assertGreater(abs(found[0, 0] / exact - 1.0), 0.05)
            self.assertLess(0.2, error[0, 0] / abs(found[0, 0] - exact))
            self.assertLess(error[0, 0] / abs(found[0, 0] - exact), 10.0)

    def test_error_of_lines_slower_than_the_window(self):
        """Where no error above 3 % is stated, there is none, also for lines that the window shows only in part (analytic susceptibility)."""
        times, missed = np.linspace(0.0, 1.0, 101), 0
        for phase in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0, 5.0, 2.0 * math.pi, 10.0):  # w times the window
            for beta in (0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0):
                for fast in (0.0, 1.0):  # the weight of a second line, which the window shows well
                    data = np.cos(phase * times) + fast * np.cos(25.0 * times)
                    exact = sum(a * 2.0 * math.tanh(0.5 * beta * w) / w for a, w in ((1.0, phase), (fast, 25.0)))
                    found, error = (x[0, 0] for x in thermo_dynamics._static_susceptibility(data.reshape(1, 1, -1), times, np.array([1.0 / (beta * KB)])))
                    with self.subTest(phase=phase, beta=beta, fast=fast):
                        self.assertTrue(abs(found / exact - 1.0) < 0.05 or error / abs(found) > 0.03, (found, exact, error))
                    # Negative control: the root mean square of C around its mean, all that the window shows, says nothing about these lines.
                    behind = beta - thermo_dynamics._static_susceptibility(np.r_[np.ones(100), np.zeros(1)].reshape(1, 1, -1), times, np.array([1.0 / (beta * KB)]))[0][0, 0]
                    within_window = abs(behind) * math.sqrt(np.trapezoid((data - np.trapezoid(data, times)) ** 2, times))
                    missed += abs(found / exact - 1.0) > 0.2 and within_window / abs(found) < 0.03
        self.assertGreater(missed, 5)

    def test_a_broadening_above_the_couplings(self):
        """A given broadening of 4 J makes the window shorter than 1 / J: the error of chi is stated, and a longer window removes it."""
        exchange, kt, q_points = 0.1 * np.diag([1.0, 0.4, 0.7]), 0.03, (0.0, math.pi)
        spec = SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=[(0, 1, exchange), (1, 2, exchange)], site_positions=[[0.0], [1.0], [2.0]])
        cluster = ref.SpinCluster(3, [(0, 1, exchange), (1, 2, exchange)])
        moments = [[sum(2.0 * math.cos(q * i) * cluster.spin(i, a) for i in range(3)) for a in range(3)] for q in q_points]
        own = np.array([[ref.kubo_susceptibility(cluster.eigh(), m, m, 1.0 / kt) / 3.0 for m in row] for row in moments])
        for more, named in (({"eta_broadening_meV": 0.4}, True), ({"eta_broadening_meV": 0.4, "t_max_meV_inv": 120.0}, False)):
            result, seen = solve("gates", spec, kt / KB, q_vectors=[[q] for q in q_points], omegas_meV=[0.0], **more)
            chi, error, _ = (np.einsum("aaq->qa", x[0]) for x in result._chi_static_tensor)
            coupled = eq.cluster_perturbation_susceptibility(result, [([3.0], 1.0e-9), ([-3.0], 1.0e-9)], g_tensor=2.0, strict=False)
            with self.subTest(**more):
                self.assertEqual(any("are short for the temperature" in text for text in seen), named, seen)
                self.assertEqual(any("are short for the temperature" in text for text in coupled.warnings), named, coupled.warnings)
                for found, exact, stated in zip(chi, own, error):
                    true = np.max(np.abs(found - exact))
                    if named:
                        self.assertGreater(true / exact.max(), 0.05)
                        self.assertLess(0.3 * true, np.max(stated))
                        self.assertLess(np.max(stated), 3.0 * true)
                    else:
                        self.assertLess(max(true, np.max(stated)) / exact.max(), 1.0e-3)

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

    def test_van_vleck_part(self):
        """A given Van Vleck susceptibility is added at q = 0, as a tensor; not to the part that an exchange between clusters acts on."""
        added = np.array([[3.0e-3, 4.0e-4, -2.0e-4], [4.0e-4, 1.0e-3, 5.0e-4], [-2.0e-4, 5.0e-4, 2.0e-3]])  # emu / mol, as large as that of the spins
        pair = dict(n_sites=3, custom_bonds=[(0, 1, 1.0), (1, 2, 0.5)])
        temperature = 60.0
        cluster = ref.SpinCluster(3, [(0, 1, np.eye(3)), (1, 2, 0.5 * np.eye(3))])
        total = sum(2.0 * cluster.spin(i, 2) for i in range(3))
        spins = ref.CHI_EMU * ref.kubo_susceptibility(cluster.eigh(), total, total, 1.0 / (KB * temperature)) / 3.0 * np.eye(3)
        for route, limit in (("exact", 1.0e-9), ("symmetry", 1.0e-4), ("gates", 1.0e-3), ("tpq", 0.15)):
            if route == "tpq" and not HAS_CPP:
                continue  # minutes in pure Python
            with self.subTest(route=route):
                spec = SpinModelSpec("custom_spin_lattice", metadata={"operator_dictionary": {"van_vleck_chi_emu_per_mol": added.tolist()}}, **pair)
                result, _ = solve(route, spec, temperature, q_vectors=[[0.0]], omegas_meV=[0.0], **({"n_samples": 400} if route == "tpq" else {}))
                found = result.chi_kubo_sum_rule_tensor_emu_per_mol[0]
                np.testing.assert_allclose(found, spins + added, atol=limit * spins.max())
                np.testing.assert_allclose(result.chi_kubo_sum_rule_emu_per_mol[0], np.diag(found), rtol=1.0e-9)
                np.testing.assert_allclose(ref.CHI_EMU * result._chi_static_tensor[0][0, :, :, 0], spins, atol=limit * spins.max())

    def test_every_wave_vector(self):
        """
        chi(q) of an open chain in a field, and the bare and dressed susceptibility of the cluster perturbation theory. Without inversion and
        time-reversal symmetry, q and -q count differently in the times.
        """
        shape = np.diag([1.0, 0.6, 0.8]) + np.array([[0.0, 0.5, 0.0], [-0.5, 0.0, 0.2], [0.0, -0.2, 0.0]])  # XYZ and DM
        mesh = np.array([0.0, 0.7, math.pi / 2, math.pi])[:, None]  # without the partners -q
        bonds = [(i, i + 1, shape * f) for i, f in enumerate((1.0, 0.4, 1.3))]
        field = np.array([0.4, -0.3, 0.6])
        cluster = ref.SpinCluster(4, bonds, fields=field)
        moments = [[2.0 * cluster.spin(i, a) for i in range(4)] for a in range(3)]
        for scale in (0.1, 10.0):
            spec = SpinModelSpec(
                "custom_spin_lattice", n_sites=4, custom_bonds=[(i, j, x * scale) for i, j, x in bonds], B_cubic=tuple(field * scale), site_positions=[[float(i)] for i in range(4)]
            )  # fmt: skip
            for t in (0.04, 0.4, 2.0):  # in units of the couplings
                own = np.zeros((4, 3, 3), dtype=complex)  # mu_B^2 / meV for each spin, from the cosine and the sine waves: S(q) = C - i S
                for k, (q,) in enumerate(mesh):
                    cosine, sine = ([sum(wave(q * i) * m for i, m in enumerate(row)) for row in moments] for wave in (np.cos, np.sin))
                    for left, right, factor in ((cosine, cosine, 1.0), (sine, sine, 1.0), (cosine, sine, 1.0j), (sine, cosine, -1.0j)):
                        part = np.array([[ref.kubo_susceptibility(cluster.eigh(), a, b, 1.0 / t) for b in right] for a in left])
                        own[k] += factor * part / (4.0 * scale)
                largest = np.max(np.abs(own))
                routes = [("exact", {"source_sites": "all"}, 1.0e-9)]  # from the levels
                if t > 0.1:  # from the times, whose default window is short at the lowest temperature
                    routes.append(("symmetry", {}, 5.0e-4))
                if HAS_CPP and t == 2.0:
                    routes += [("gates", {}, 1.0e-3), ("tpq", {"n_samples": 400}, 0.15)]
                for route, more, limit in routes:
                    with self.subTest(route=route, scale=scale, t=t):
                        result, _ = solve(route, spec, t * scale / KB, q_vectors=mesh, **more)
                        found = np.moveaxis(result._chi_static_tensor[0][0], 2, 0)
                        np.testing.assert_allclose(found, own, atol=limit * largest)
                        coupled = eq.cluster_perturbation_susceptibility(result, [([4.0], 0.1 * scale), ([-4.0], 0.1 * scale)], g_tensor=2.0)
                        np.testing.assert_allclose(coupled.chi_bare_emu_per_mol[0] / ref.CHI_EMU, own.real, atol=limit * largest)
                        between = 2.0 * 0.1 * scale * np.cos(mesh[:, 0]) / 4.0 / 2.0**2  # J(q) of bonds from end to end, for each spin and mu_B^2
                        dressed = np.array([np.linalg.solve(np.eye(3) + x * j, x) for x, j in zip(own, between)])
                        np.testing.assert_allclose(coupled.chi_cpt_emu_per_mol[0] / ref.CHI_EMU, dressed.real, atol=2.0 * limit * largest)
                        self.assertFalse(any("are short for the temperature" in text for text in coupled.warnings))
                        np.testing.assert_allclose(result.chi_kubo_sum_rule_tensor_emu_per_mol[0] / ref.CHI_EMU, own[0].real, atol=limit * largest)
                        if route in ("exact", "symmetry"):  # one component alone is calculated in another way
                            single, _ = solve(route, spec, t * scale / KB, q_vectors=mesh, components=("z",), **more)
                            np.testing.assert_allclose(single.chi_kubo_sum_rule_emu_per_mol[0] / ref.CHI_EMU, [own[0, 2, 2].real], atol=limit * largest)
        # Negative control: with the broadening of the spectrum, chi(w = 0) at q = pi is more than 5 % too large.
        alone = eq.cluster_perturbation_susceptibility(result, [([4.0], 1.0e-9), ([-4.0], 1.0e-9)], g_tensor=2.0)
        broadened = alone.chi_dyn_cpt_ion_muB2_per_meV[0, ..., int(np.argmin(np.abs(result.omegas_meV)))]
        self.assertGreater(np.max(np.abs(np.moveaxis(broadened, 2, 0).real - own.real)), 0.05 * largest)
        # Times that end too early for the temperature are named.
        short, _ = solve("symmetry", spec, 0.04 * scale / KB, q_vectors=mesh)
        coupled = eq.cluster_perturbation_susceptibility(short, [([4.0], 1.0e-9), ([-4.0], 1.0e-9)], g_tensor=2.0, strict=False)
        self.assertTrue(any("are short for the temperature" in text for text in coupled.warnings), coupled.warnings)

    def test_clusters_coupled_end_to_end(self):
        """
        A chain of dimers: an antiferromagnetic J' between their ends raises chi(pi) and lowers chi(0), as in the exact ring of eight spins.
        The phase of J' is that of the vector between the two spins it couples, not that of the displacement of the dimer. It does not
        depend on the unit of length.
        """
        t, weak = 1.0, 0.1
        ring = ref.SpinCluster(8, [(i, (i + 1) % 8, (1.0 if i % 2 == 0 else weak) * np.eye(3)) for i in range(8)])
        pairs = np.array([[ref.kubo_susceptibility(ring.eigh(), ring.spin(i, 2), ring.spin(j, 2), 1.0 / t) for j in range(8)] for i in range(2)])
        signs = (-1.0) ** (np.arange(2)[:, None] + np.arange(8))
        exact = 4.0 / 2.0 * np.array([np.sum(pairs), np.sum(signs * pairs)])
        x = math.exp(-1.0 / t)
        bare = 4.0 / (1.0 + 3.0 * x) * np.array([x / t, 1.0 - x])  # analytic, at q = 0 and pi
        # At another q: the RPA with both sites of a dimer (levels), and with the one mode at this q (dynamics). In units of g^2.
        q = 0.7
        same, other = np.sum(bare) / 8.0, (bare[0] - bare[1]) / 8.0
        pair, mode = np.array([[same, other], [other, same]]), np.array([1.0, np.exp(1j * q)]) / math.sqrt(2.0)
        between = weak * np.array([[0.0, np.exp(-2j * q)], [np.exp(2j * q), 0.0]])
        one = same + other * math.cos(q)
        both = {
            "levels": 4.0 * (mode.conj() @ np.linalg.solve(np.eye(2) + pair @ between, pair @ mode)).real,
            "dynamics": 4.0 * one / (1.0 + one * weak * math.cos(q)),
        }
        for spacing in (1.0, 3.5, 0.4):
            dimer = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 1.0)], site_positions=[[0.0], [spacing]])
            mesh = [[0.0], [math.pi / spacing], [q / spacing]]
            dynamics, _ = solve("exact", dimer, t / KB, q_vectors=mesh)
            thermal = eq.SectorResolvedThermalSolver(eq.SectorDecomposition.from_spec(dimer)).solve([t / KB], method="exact_sector_lehmann")
            step = 2.0 * spacing
            for name, bonds in {
                "displacement": [([step], weak), ([-step], weak)],
                "with the sites": [([step], weak, 1, 0), ([-step], weak, 0, 1)],
            }.items():
                for source, result in (("dynamics", dynamics), ("levels", thermal)):
                    with self.subTest(spacing=spacing, bonds=name, source=source):
                        found = eq.cluster_perturbation_susceptibility(result, bonds, q_vectors=mesh, g_tensor=2.0)
                        np.testing.assert_allclose(found.chi_bare_emu_per_mol[0, :2, 2, 2] / ref.CHI_EMU, bare, rtol=1.0e-9)
                        dressed = found.chi_cpt_emu_per_mol[0, :, 2, 2] / ref.CHI_EMU
                        np.testing.assert_allclose((dressed[:2] - bare) / (exact - bare), 1.0, atol=0.06)  # of first order in J'
                        self.assertAlmostEqual(dressed[2], both[source], places=9)
                        self.assertAlmostEqual(found.stoner_max_eigenvalue_vs_T[0], 2.0 * weak / 2.0 * bare[1] / 4.0, places=9)
            # Every site coupled to its image in a neighbouring chain: the phase is that of the displacement.
            plane = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 1.0)], site_positions=[[0.0, 0.0], [spacing, 0.0]])
            corner = [[math.pi / spacing, math.pi / spacing]]
            result, _ = solve("exact", plane, t / KB, q_vectors=corner)
            found = eq.cluster_perturbation_susceptibility(result, [([0.0, spacing], 2.0 * weak), ([0.0, -spacing], 2.0 * weak)], g_tensor=2.0)
            self.assertAlmostEqual(found.stoner_max_eigenvalue_vs_T[0], 2.0 * weak * bare[1] / 4.0, places=9)
        # A bond in the plane of a planar cluster needs its sites.
        corners = [[0.0, 0.0], [1.0, 0.0], [0.5, 0.8]]
        triangle = SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=[(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)], site_positions=corners)
        result, _ = solve("exact", triangle, t / KB, q_vectors=[[0.3, 0.5]])
        eq.cluster_perturbation_susceptibility(result, [([2.0, 0.0], weak, 1, 0), ([-2.0, 0.0], weak, 0, 1)], g_tensor=2.0)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            eq.cluster_perturbation_susceptibility(result, [([2.0, 0.0], weak), ([-2.0, 0.0], weak)], g_tensor=2.0)
        with self.assertRaisesRegex(ValueError, "has the sites 0 to 2"):
            eq.cluster_perturbation_susceptibility(result, [([2.0, 0.0], weak, 3, 0)], g_tensor=2.0)
        # So does a bond from one end of a ladder to the other, which its two legs share, also if only the component along the legs is given.
        rungs = [(0, 2, 1.0), (1, 3, 1.0), (0, 1, 0.5), (2, 3, 0.5)]
        ladder = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=rungs, site_positions=[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        levels = eq.SectorResolvedThermalSolver(eq.SectorDecomposition.from_spec(ladder)).solve([t / KB], method="exact_sector_lehmann")
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            eq.cluster_perturbation_susceptibility(levels, [([2.0], weak), ([-2.0], weak)], q_vectors=[[0.3]], g_tensor=2.0)
        eq.cluster_perturbation_susceptibility(levels, [([2.0], weak, 2, 0), ([-2.0], weak, 0, 2)], q_vectors=[[0.3]], g_tensor=2.0)
        # The sites of a bond say nothing if neither a susceptibility of the single sites nor their positions are known: a warning.
        array = np.array([np.diag([x] * 3) for x in bare])[None] * ref.CHI_EMU
        more = {"temperatures_K": [t / KB], "q_vectors": [[0.0], [math.pi]], "cluster_num_sites": 2, "g_tensor": 2.0}
        for bonds, told in (([([1.0], weak), ([-1.0], weak)], False), ([([1.0], weak, 1, 0), ([-1.0], weak, 0, 1)], True)):
            found = eq.cluster_perturbation_susceptibility(array, bonds, **more)
            np.testing.assert_allclose((found.chi_cpt_emu_per_mol[0, :, 2, 2] / ref.CHI_EMU - bare) / (exact - bare), 1.0, atol=0.06)
            self.assertEqual(any("sites named in the bonds are not used" in text for text in found.warnings), told)

    def test_coupled_clusters_without_inversion(self):
        """
        Dimers with a Dzyaloshinskii-Moriya exchange, coupled by an exchange J' with or without such a part: chi_0(q) is Hermitian with an
        imaginary antisymmetric part, which brings the dimers closer to their order. Static and dynamical response against own matrices.
        """
        vector = lambda j, d: np.array([[j, d, 0.0], [-d, j, 0.0], [0.0, 0.0, j]])  # J S_i.S_j + D (S_i x S_j)_z
        mesh, t, eta = np.array([-2.0, -0.9, 0.0, 0.9, 2.0]), 0.5, 0.03  # every level apart
        lists = {
            "all lines": (mesh, np.linspace(-7.0, 7.0, 281)),
            "no negative ones": (mesh, np.linspace(0.0, 7.0, 141)),
            "nor -q": (mesh[3:4], np.linspace(0.0, 7.0, 141)),
            "a few": (mesh, np.array([1.2, 0.0, -0.3, 0.9])),
            "one": (mesh, np.array([0.0])),
        }
        for field in (0.0, 0.4):
            spec = SpinModelSpec(
                "custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, vector(1.0, 1.0))], hz=field, site_positions=[[0.0], [1.0]]
            )  # fmt: skip
            cluster = ref.SpinCluster(2, [(0, 1, vector(1.0, 1.0))], fields=(0.0, 0.0, field))
            more = {"eta_broadening_meV": eta, "t_max_meV_inv": 200.0}
            runs = {name: solve("exact", spec, t / KB, q_vectors=x[:, None], omegas_meV=w, **more)[0] for name, (x, w) in lists.items()}
            for j, d in ((1.0, 0.0), (0.8, 0.4), (0.8, -0.4)):
                between = [([2.0], vector(j, d)), ([-2.0], vector(j, d).T)]
                for name, (points, frequencies) in lists.items():
                    with self.subTest(field=field, j=j, d=d, frequencies=name):
                        at_q = [(vector(j, d) * np.exp(1j * q) + vector(j, d).T * np.exp(-1j * q)) / 8.0 for q in points]  # bonds of length 1, for each spin
                        own = [coupled_by_hand(cluster, [0.0, 1.0], q, t, eta, x, frequencies) for q, x in zip(points, at_q)]
                        roots = [(w * np.sqrt(x)) @ w.conj().T for x, w in (np.linalg.eigh(x[0]) for x in own)]
                        values = [np.max(np.linalg.eigvalsh(-r @ x @ r)) for r, x in zip(roots, at_q)]
                        found = eq.cluster_perturbation_susceptibility(runs[name], between, g_tensor=2.0)
                        self.assertAlmostEqual(found.stoner_max_eigenvalue_vs_T[0], max(values), places=8)
                        self.assertEqual(found.ordering_q_index_vs_T[0], int(np.argmax(values)))
                        dressed = [np.linalg.solve(np.eye(3) + x[0] @ y, x[0]) for x, y in zip(own, at_q)]
                        np.testing.assert_allclose(found.chi_cpt_emu_per_mol[0] / ref.CHI_EMU, np.real(dressed), atol=1.0e-8)
                        for k, values_of_the_run in ((2, found.chi_dyn_cpt_ion_muB2_per_meV), (3, found.sqw_cpt_tensor_muB2_per_meV)):
                            exact = np.array([x[k] for x in own])
                            np.testing.assert_allclose(values_of_the_run[0].transpose(2, 3, 0, 1), exact, atol=1.0e-4 * np.max(np.abs(exact)))
                        # Negative control: with the real part only, the coupled dimers look further away from their order.
                        if name == "all lines" and d == 0.0:
                            real = max(float(np.max(np.linalg.eigvalsh(-x[0].real * math.cos(q) / 4.0))) for q, x in zip(points, own))
                            self.assertGreater(max(values), 1.02 * real)

    def random_coupled_clusters(self, rng, n, size, field, temperatures, shares):
        """
        `n` spins with any exchange, in a line (size 1) or a plane, coupled by any exchange between two named sites. Returns a function of the
        window in units of 1 / eta that runs the package and gives (result, coupled clusters), and the static part, its part without the elastic
        line, chi(q, w) and S(q, w) from the lines of the coupled clusters, and the conditions.
        """
        bonds = [(i, i + 1, 0.25 * rng.normal(size=(3, 3)) + np.diag(rng.uniform(0.5, 1.5, size=3))) for i in range(n - 1)]
        cluster = ref.SpinCluster(n, bonds, fields=(0.0, 0.0, field))
        eta, q, t = rng.uniform(0.05, 0.35), rng.uniform(-3.0, 3.0, size=size), rng.uniform(*temperatures)
        places = np.array([[i + 0.1 * (i == 1), 0.3 * (i == 1)][:size] for i in range(n)])
        a, b = (int(i) for i in rng.integers(0, n, size=2))
        step, j = np.array([float(n), 0.0][:size]), rng.normal(size=(3, 3))
        at_q = j * np.exp(1j * (step + places[b] - places[a]) @ q) / (4.0 * n)
        at_q = at_q + at_q.conj().T
        values, vectors = np.linalg.eigh(coupled_by_hand(cluster, places, q, t, eta, 0.0 * at_q, [0.0])[0])
        root = (vectors * np.sqrt(np.maximum(values, 0.0))) @ vectors.conj().T
        share = rng.uniform(*shares)  # of the coupling that orders the clusters
        strength = share / np.max(np.linalg.eigvalsh(-root @ at_q @ root))
        frequencies = rng.permutation(np.concatenate([[0.0], rng.uniform(-eta, eta, size=4), rng.uniform(-3.0, 3.0, size=25)]))
        spec = SpinModelSpec("custom_spin_lattice", n_sites=n, custom_bonds=bonds, hz=field, site_positions=places.tolist())

        def run(window):
            result, _ = solve("exact", spec, t / KB, q_vectors=[q], omegas_meV=frequencies, eta_broadening_meV=eta, t_max_meV_inv=window / eta)
            bonds_between = [(step, strength * j, a, b), (-step, strength * j.T, b, a)]
            return result, eq.cluster_perturbation_susceptibility(result, bonds_between, g_tensor=2.0)

        own = coupled_by_hand(cluster, places, q, t, eta, strength * at_q, frequencies)
        return run, own, {"eta": eta, "t": t, "q": q, "sites": (a, b), "share": share}

    def test_random_coupled_clusters(self):
        """
        Two or three spins with any exchange, in a line or a plane, with and without a field, coupled by any exchange between two named sites, far
        from and close to their order: against the lines of the coupled clusters from own levels.
        """
        rng = np.random.default_rng(5)
        for case in range(8):
            run, (static, slow, chi, lines), conditions = self.random_coupled_clusters(
                rng, 2 + case % 2, 1 + case // 2 % 2, 0.0 if case < 4 else 0.5, (0.1, 2.0), (0.2, 0.9)
            )  # fmt: skip
            for window in (6.0, 2.6):  # the default one is 2.6 / eta
                with self.subTest(case=case, window=window, **conditions):
                    result, found = run(window)
                    self.assertAlmostEqual(found.stoner_max_eigenvalue_vs_T[0], conditions["share"], places=8)
                    np.testing.assert_allclose(result._chi_static_tensor[0][0, :, :, 0], static, atol=1.0e-9 * np.max(np.abs(static)))
                    np.testing.assert_allclose(result._chi_static_tensor[2][0, :, :, 0], slow, atol=1.0e-9 * np.max(np.abs(static)))
                    self.assertEqual(stated_doubt(found.warnings), 0.0)
                    limit = 1.0e-4 if window > 3.0 else 0.03  # the end of the window leaves exp(-(eta t_max)^2 / 2) of a line, 3 % for the default one
                    for values, own in ((found.chi_dyn_cpt_ion_muB2_per_meV, chi), (found.sqw_cpt_tensor_muB2_per_meV, lines)):
                        np.testing.assert_allclose(np.moveaxis(values[0, :, :, 0], -1, 0), own, atol=limit * np.max(np.abs(own)))

    def test_random_coupled_clusters_at_low_temperature(self):
        """
        At low temperature, S(q, w) next to w = 0 needs what comes after the last time. Fields and general exchanges, where every term of this
        continuation counts: without one of them, the error is 1.1 to 100 %.
        """
        for seed, window in ((69, 4.0), (171, 4.0)):
            run, (_, _, chi, lines), conditions = self.random_coupled_clusters(
                np.random.default_rng(seed), 2 + seed % 2, 1, 0.2 + 0.1 * (seed % 5), (0.002, 0.03), (0.6, 0.95)
            )  # fmt: skip
            with self.subTest(seed=seed, window=window, **conditions):
                _, found = run(window)
                for values, own, limit in (
                    (found.chi_dyn_cpt_ion_muB2_per_meV, chi, 1.0e-3), (found.sqw_cpt_tensor_muB2_per_meV, lines, 0.01),  # tuned: 0.01, for these two
                ):  # fmt: skip
                    error = np.max(np.abs(np.moveaxis(values[0, :, :, 0], -1, 0) - own)) / np.max(np.abs(own))
                    self.assertLess(error, limit)

    def test_spectrum_of_coupled_clusters(self):
        """
        Dimers side by side, at a q between 0 and pi, where both the triplets at rest and the gap of 1 meV contribute. chi_0(w) = 2 A / (1 - w^2)
        gives the coupled dimers one line at E = sqrt(1 + 2 A J(q)) with the weight A / E, the width of the run and its own thermal factor, and an
        elastic line with the weight T [chi - chi(w -> 0)]. Every frequency has the same value on any list.
        """
        dimer = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 1.0)], site_positions=[[0.0, 0.0], [1.0, 0.0]])
        wide = np.linspace(-4.0, 4.0, 801)
        lists = {"all": wide, "no negative ones": wide[400:], "without the lines": wide[420:450], "any order": wide[::-7], "one": wide[400:401]}
        rows = (  # temperature, q, broadening, part of the coupling that orders the dimers, eta * t_max; None: the default of 2.6 and 0.325 meV
            (1.0, 1.5, 0.05, 0.3, 6.0), (1.0, 1.5, 0.05, 0.95, 6.0), (0.5, 2.0, 0.15, 0.6, 6.0), (1.0, 2.5, 0.15, -2.0, 6.0), (1.0, 1.5, 0.325, 0.5, 6.0),
            (0.05, 2.5, 0.325, 0.9, 6.0), (0.01, 1.5, 0.1, 0.9, 3.5), (1.0, 2.5, None, 0.3, 2.6), (0.2, 3.1, None, 0.95, 2.6), (0.2, 3.1, None, 0.999, 2.6), (0.02, 2.0, None, 0.6, 2.6),
            (1.0e-6, 2.5, None, 0.8, 2.6), (40.0, 1.0, None, 0.5, 2.6),
            (0.45 / (2.0 * math.pi), 2.0, 0.15, 0.5, 6.0),  # a pole of the thermal factor lies at the height of the contour
            (0.001, 2.0, 0.325, 0.8, 6.0),  # the thermal factor is a narrow step
        )  # fmt: skip
        for t, q, given, part, window in rows:
            eta = given or 0.325
            x = math.exp(-1.0 / t)
            states = 1.0 + 3.0 * x
            at_rest, strength = 2.0 * (1.0 + math.cos(q)) * x / states, (1.0 - math.cos(q)) * (1.0 - x) / states  # analytic, mu_B^2
            static = 2.0 * strength + at_rest / t
            exchange = -part / static  # J(q) for each spin and mu_B^2: two neighbours side by side at q_y = pi
            energy = math.sqrt(1.0 + 2.0 * strength * exchange)
            weight = t * (static / (1.0 + static * exchange) - 2.0 * strength / (1.0 + 2.0 * strength * exchange))
            bell = lambda w: math.sqrt(2.0 * math.pi) / eta * np.exp(-0.5 * (w / eta) ** 2)  # noqa: E731
            thermal = lambda e: 0.0 if e < -700.0 * t else -1.0 / math.expm1(-e / t)  # noqa: E731
            spectrum = lambda w: strength / energy * (bell(w - energy) * thermal(energy) - bell(w + energy) * thermal(-energy)) + weight * bell(w)  # noqa: E731
            dissipation = lambda w: 0.5 * strength / energy * (bell(w - energy) - bell(w + energy))  # noqa: E731
            most, limit = np.max(spectrum(wide)), max(1.0e-4, 0.9 * math.exp(-0.5 * window**2))  # what the end of the window leaves of a line
            if (t, part) == (1.0, 0.3) and given:  # negative controls: the thermal factor of the old line, and only one factor of the elastic line
                self.assertGreater(abs(thermal(1.0) / thermal(energy) - 1.0), 0.05)
                self.assertGreater(abs(at_rest / (1.0 + static * exchange) / weight - 1.0), 0.05)
            options = {} if given is None else {"eta_broadening_meV": eta, "t_max_meV_inv": window / eta}
            between = -4.0 * exchange  # for each dimer: two neighbours, four spins and moments of 2 mu_B
            for name, frequencies in lists.items():
                with self.subTest(t=t, q=q, eta=eta, part=part, frequencies=name):
                    result, _ = solve("exact", dimer, t / KB, q_vectors=[[q, math.pi]], omegas_meV=frequencies, **options)
                    found = eq.cluster_perturbation_susceptibility(result, [([0.0, 1.0], between), ([0.0, -1.0], between)], g_tensor=2.0)
                    self.assertAlmostEqual(result.eta_broadening_meV, eta, places=9)
                    self.assertAlmostEqual(found.stoner_max_eigenvalue_vs_T[0], part, places=6)
                    doubt = stated_doubt(found.warnings)  # only at low temperature
                    self.assertTrue(t < 0.06 or doubt == 0.0, found.warnings)
                    self.assertEqual(len(found.warnings), 1 + (doubt > 0.0))  # the one on the sites of the cluster comes always
                    np.testing.assert_allclose(
                        found.chi_dyn_cpt_ion_muB2_per_meV.imag[0, :, :, 0], dissipation(frequencies) * np.eye(3)[:, :, None], atol=limit * most
                    )  # fmt: skip
                    found_spectrum = found.sqw_cpt_tensor_muB2_per_meV[0, :, :, 0]
                    error = np.max(np.abs(found_spectrum - spectrum(frequencies) * np.eye(3)[:, :, None])) / most
                    self.assertLess(error, 0.055 if t < 0.06 else limit)  # tuned: 0.055, next to w = 0 the thermal factor needs longer times
                    self.assertTrue(error < 0.05 or error < 1.1 * doubt, (error, doubt))
        # Several temperatures in one call: each has the values of its own run, and the warning names the one that is too low.
        runs = [solve("exact", dimer, t / KB, q_vectors=[[2.5, math.pi]], omegas_meV=wide[::20])[0] for t in (0.3, 1.0e-6, 1.0)]
        whole = eq.exact_lehmann_dynamical_spin_correlations(
            dimer, [0.3 / KB, 1.0e-6 / KB, 1.0 / KB], q_vectors=[[2.5, math.pi]], omegas_meV=wide[::20]
        )  # fmt: skip
        between = [([0.0, 1.0], 0.89), ([0.0, -1.0], 0.89)]  # 0.8 of the coupling that orders them at T = 0
        found, *single = (eq.cluster_perturbation_susceptibility(x, between, g_tensor=2.0) for x in (whole, *runs))
        for k, one in enumerate(single):
            np.testing.assert_allclose(found.sqw_cpt_tensor_muB2_per_meV[k], one.sqw_cpt_tensor_muB2_per_meV[0], rtol=1.0e-9, atol=1.0e-9)
            self.assertEqual(stated_doubt(one.warnings) > 0.0, k == 1)
        self.assertTrue(any(f"temperature {1.0e-6 / KB:.4g} K: next to w = 0" in text for text in found.warnings), found.warnings)
        # Without a coupling, S(q, w) is that of the run.
        ring = SpinModelSpec("heisenberg_xyz_chain", n_sites=6, J=1.0, boundary="periodic")
        for frequencies in (None, np.linspace(0.0, 5.0, 101), np.concatenate([np.linspace(-3.0, 0.0, 61), np.linspace(0.02, 3.0, 150)])):
            result, _ = solve("exact", ring, 0.5 / KB, q_vectors=[[math.pi / 3.0], [math.pi]], omegas_meV=frequencies)
            self.assertLess(np.min(np.abs(result.omegas_meV)), 1.0e-12)
            found = eq.cluster_perturbation_susceptibility(result, [([6.0], 1.0e-10), ([-6.0], 1.0e-10)], g_tensor=2.0)
            np.testing.assert_allclose(found.sqw_cpt_tensor_muB2_per_meV, result.sqw_tensor, atol=1.0e-8 * np.max(np.abs(result.sqw_tensor)))

    def test_spectrum_of_coupled_clusters_from_times_alone(self):
        """
        The other solvers know chi(w -> 0) only from their times: it is right to a few per cent, never above the static susceptibility, and the
        spectrum of the coupled clusters is as good as that of the run.
        """
        vector = np.array([[1.0, 0.4, 0.0], [-0.4, 1.0, 0.0], [0.0, 0.0, 1.0]])
        spec = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, vector)], hz=0.3, site_positions=[[0.0], [1.0]])
        cluster = ref.SpinCluster(2, [(0, 1, vector)], fields=(0.0, 0.0, 0.3))
        q, eta = 2.0, 0.325
        for t in (0.5, 2.0):
            at_q = -0.5 * np.eye(3) * math.cos(q) / -4.0  # J' = 0.5 meV from end to end, 2 J' cos(q) / 2 spins / g^2
            own = coupled_by_hand(cluster, [0.0, 1.0], q, t, eta, at_q, np.linspace(-4.0, 4.0, 81))
            for route, more in (("symmetry", {}), ("gates", {"source_sites": "all"})) if HAS_CPP else (("symmetry", {}),):
                with self.subTest(route=route, t=t):
                    options = {"omegas_meV": np.linspace(-4.0, 4.0, 81), "eta_broadening_meV": eta, "t_max_meV_inv": 4.0 / eta}
                    result, _ = solve(route, spec, t / KB, q_vectors=[[q]], **options, **more)
                    static, _, slow = (x[0, :, :, 0] for x in result._chi_static_tensor)
                    np.testing.assert_allclose(static, own[0], atol=1.0e-3 * np.max(np.abs(own[0])))
                    np.testing.assert_allclose(slow, own[1], atol=0.05 * np.max(np.abs(own[1])))
                    self.assertGreaterEqual(np.min(np.linalg.eigvalsh(static - slow)), -1.0e-9)
                    found = eq.cluster_perturbation_susceptibility(result, [([2.0], 0.5), ([-2.0], 0.5)], g_tensor=2.0)
                    for values, exact in ((found.chi_dyn_cpt_ion_muB2_per_meV, own[2]), (found.sqw_cpt_tensor_muB2_per_meV, own[3])):
                        np.testing.assert_allclose(np.moveaxis(values[0, :, :, 0], -1, 0), exact, atol=2.0e-3 * np.max(np.abs(exact)))

    def test_cluster_perturbation_theory_knows_only_the_q_points_of_the_run(self):
        """chi_0 of a dimer at q = pi is not that at q = 0."""
        dimer = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 1.0)], site_positions=[[0.0], [1.0]])
        bonds = [([2.0], 0.1), ([-2.0], 0.1)]
        x = math.exp(-1.0)  # J = k_B T
        staggered, uniform = 4.0 * (1.0 - x) / (1.0 + 3.0 * x), 4.0 * x / (1.0 + 3.0 * x)  # analytic, mu_B^2 / meV for each spin
        for omegas in (None, [0.0]):
            with self.subTest(omegas=omegas):
                result, _ = solve("exact", dimer, 1.0 / KB, q_vectors=[[0.0], [math.pi]], omegas_meV=omegas)
                planar = [([x, 0.0], j) for (x,), j in bonds]
                found = eq.cluster_perturbation_susceptibility(result, planar, g_tensor=2.0, q_vectors=[[0.0, 0.0], [math.pi, 0.0]])
                np.testing.assert_allclose(found.chi_bare_emu_per_mol[0, :, 2, 2] / ref.CHI_EMU, [uniform, staggered], rtol=1.0e-9)
                self.assertEqual(found.chi_dyn_cpt_ion_muB2_per_meV.shape, (1, 3, 3, 2, 241 if omegas is None else 1))
        for others in ([[0.0]], [[0.0], [1.0]], [[math.pi], [0.0]], [[0.0], [1.0], [math.pi]]):
            with self.subTest(others=others), self.assertRaisesRegex(ValueError, "differ from those of the dynamics run"):
                eq.cluster_perturbation_susceptibility(result, bonds, g_tensor=2.0, q_vectors=others)

    def test_chosen_source_sites(self):
        """
        The susceptibility of a chosen source site j contains <S_i(t) S_j> and <S_j(t) S_i>. The times of the tensor networks and of TPQ give only
        the first one. It is enough in a model that equals its mirror image in time; for another one a warning comes. The exact solver has both.
        """
        bonds, temperature = [(0, 1, 1.92), (1, 2, -0.77)], 0.5 / KB
        directions = {  # fields of the three sites [meV]
            "three directions": [[2.67, -2.2, -2.1], [1.22, 0.0, 1.71], [0.87, -2.43, -0.29]],
            "one plane": [[2.67, 0.0, -2.1], [1.22, 0.0, 1.71], [0.87, 0.0, -0.29]],
        }
        for name, fields in directions.items():
            cluster = ref.SpinCluster(3, [(i, j, strength * np.eye(3)) for i, j, strength in bonds], fields=fields)
            spec = SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=bonds, metadata={"local_fields": fields})
            total = [sum(2.0 * cluster.spin(i, a) for i in range(3)) for a in range(3)]
            one = [2.0 * cluster.spin(0, a) for a in range(3)]
            exact = {  # per source site: of site 0 alone, and the mean over the three
                "one": [ref.kubo_susceptibility(cluster.eigh(), a, b, 1.0 / (KB * temperature)) for a, b in zip(total, one)],
                "all": [ref.kubo_susceptibility(cluster.eigh(), a, a, 1.0 / (KB * temperature)) / 3.0 for a in total],
            }
            for route in ("exact", "gates", "tpq") if HAS_CPP else ("exact", "gates"):
                for sources, chosen in (("one", [0]), ("all", "all")):
                    more = {"n_samples": 1500} if route == "tpq" else {}  # one or two low states: a standard error of 1 / sqrt(1500) or less
                    result, seen = solve(route, spec, temperature, q_vectors=[[0.0]], omegas_meV=[0.0], source_sites=chosen, **more)
                    found = np.array(result.chi_kubo_sum_rule_emu_per_mol[0]) / ref.CHI_EMU
                    wrong = name == "three directions" and sources == "one" and route != "exact"
                    with self.subTest(name=name, route=route, sources=sources):
                        self.assertEqual(sum(ONE_SIDED in text for text in seen), int(wrong), seen)
                        error = np.abs(found / exact[sources] - 1.0).max()
                        if wrong:  # the reason for the warning: an error that no step and no window removes
                            self.assertGreater(error, 0.1)
                        else:
                            self.assertLess(error, {"exact": 1.0e-9, "gates": 3.0e-3, "tpq": 0.1}[route])

    def test_sources_of_a_periodic_cluster(self):
        """Translations make one source per site of the unit cell enough, also where a field and a D vector distinguish the two directions."""
        ring = dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0, boundary="periodic")
        bond = np.array([[1.0, 0.6, 0.0], [-0.6, 1.0, 0.0], [0.0, 0.0, 1.0]])  # J S_i.S_j + D (S_i x S_j)_z
        for more, fields in (({"hz": 0.8}, (0.0, 0.0, 0.8)), ({"B_cubic": (0.5, 0.3, 0.4)}, (0.5, 0.3, 0.4))):
            spec = SpinModelSpec(**ring, Dm=(0.0, 0.0, 0.6), **more)
            cluster = ref.SpinCluster(4, [(a, b, bond) for a, b in ref.chain_bonds(4, True)], fields)
            total = [sum(2.0 * cluster.spin(i, a) for i in range(4)) for a in range(3)]
            own = [ref.CHI_EMU * ref.kubo_susceptibility(cluster.eigh(), a, a, 1.0 / 0.7) / 4.0 for a in total]
            for sources in ([2], "auto") if HAS_CPP else ([2],):
                with self.subTest(fields=fields, sources=sources):
                    result, seen = solve("gates", spec, 0.7 / KB, q_vectors=[[0.0]], omegas_meV=[0.0], source_sites=sources)
                    np.testing.assert_allclose(result.chi_kubo_sum_rule_emu_per_mol[0], own, rtol=5.0e-3)
                    self.assertEqual(seen, [])
                    if HAS_CPP:
                        self.assertEqual(solve("tpq", spec, 0.7 / KB, q_vectors=[[0.0]], omegas_meV=[0.0], source_sites=sources)[1], [])
        fields = [[2.67, -2.2, -2.1], [1.22, 0.0, 1.71], [0.87, -2.43, -0.29]]
        uneven = SpinModelSpec(**ring, metadata={"local_fields": fields + [[0.0, 0.0, 0.0]]})  # the unit cell of the ring is not enough now
        for route, rough in (("gates", {"chi_cool": 8, "chi_dyn": 8}), ("tpq", {"n_samples": 1})):  # only the warning counts
            for sources, count in (([0], 1), ("auto", 0)):
                with self.subTest(route=route, sources=sources):
                    given = {"t_max_meV_inv": 0.5, "q_vectors": [[0.0]], "omegas_meV": [0.0], "source_sites": sources, **rough}
                    seen = solve(route, uneven, 3.0 / KB, **given)[1]
                    self.assertEqual(sum(ONE_SIDED in text for text in seen), count)
        open_chain = SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=[(0, 1, 1.0), (1, 2, 1.0)], metadata={"local_fields": fields})
        extracted = thermo_dynamics._extract_purification_hamiltonian(open_chain, energy_scale_meV=1.0)
        spins = [[operator] * 3 for operator in (extracted.local_space.operators[name] for name in ("Sx", "Sy", "Sz"))]
        for sources, cell, count in (([0, 1], range(3), 1), ([2, 0, 1], range(3), 0), ([5], [0], 0), ([0, 2], [0, 1], 1), ([1, 7, 0], [0, 1], 0)):
            with self.subTest(sources=sources, cell=cell), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                thermo_dynamics._warn_if_sources_are_too_few_for_chi(extracted, spins, sources, cell, "test")
                self.assertEqual(len(seen), count)

    def test_mirror_image_in_time(self):
        """Random models of three spins: no warning only where <S_i(t) S_j> = <S_j(t) S_i> for all pairs, and every warning has a reason."""
        rng, kinds = np.random.default_rng(64), {True: set(), False: set()}

        def asymmetry(cluster, g):
            """Largest |<A_i(t) A_j> - <A_j(t) A_i>| of two sites, for the moments A_i = g S_i, T = 0.6 and four times."""
            e, v = cluster.eigh()
            p, largest = np.exp(-(e - e[0]) / 0.6), 0.0
            for row in np.asarray(g):
                s = [v.conj().T @ sum(x * cluster.spin(i, a) for a, x in enumerate(row)) @ v for i in range(3)]
                for i, j in ((0, 1), (0, 2), (1, 2)):
                    weights = p[:, None] * (s[i] * s[j].T - s[j] * s[i].T) / p.sum()
                    for t in (0.4, 1.3, 2.9, 5.1):
                        largest = max(largest, abs(np.sum(weights * np.exp(1j * t * (e[:, None] - e)))))
            return largest

        def found_by_the_rule(spec, g, product=()):
            extracted = thermo_dynamics._extract_purification_hamiltonian(spec, energy_scale_meV=1.0)
            spins = [extracted.local_space.operators[name] for name in ("Sx", "Sy", "Sz")]
            if product:
                extracted = dataclasses.replace(extracted, multi_site_flights_meV=[(tuple(range(len(product))), tuple(spins[a] for a in product))])
            return thermo_dynamics._is_its_mirror_in_time(extracted, [[sum(x * op for x, op in zip(row, spins))] * 3 for row in np.asarray(g)])

        turn = lambda d: np.array([[0.0, d[2], -d[1]], [-d[2], 0.0, d[0]], [d[1], -d[0], 0.0]])  # noqa: E731 (d . S x S)
        for exchange in ("isotropic", "along the axes", "antisymmetric", "symmetric", "any"):
            for field in ("none", "one axis", "one direction", "a plane of two axes", "another plane", "any"):
                axis, matrices, u, v = int(rng.integers(3)), [], rng.normal(size=3), rng.normal(size=3)
                for _ in range(2):
                    matrix = rng.uniform(0.3, 1.5) * np.eye(3)
                    if exchange == "along the axes":
                        matrix = np.diag(rng.uniform(-1.0, 1.5, 3))
                    elif exchange == "antisymmetric":
                        matrix = matrix + turn(np.eye(3)[axis] * rng.uniform(0.3, 1.0))
                    elif exchange == "symmetric":
                        a, b = (k for k in range(3) if k != axis)
                        matrix[a, b] = matrix[b, a] = rng.uniform(0.3, 1.0)
                    elif exchange == "any":
                        matrix = rng.uniform(-1.0, 1.0, (3, 3))
                    matrices.append(matrix)
                fields = {
                    "none": np.zeros((3, 3)),
                    "one axis": np.outer(rng.uniform(0.3, 1.0, 3), np.eye(3)[axis]),
                    "one direction": np.outer(rng.uniform(0.3, 1.0, 3), u),
                    "a plane of two axes": rng.uniform(-1.0, 1.0, (3, 3)) * (1.0 - np.eye(3)[axis]),
                    "another plane": rng.uniform(-1.0, 1.0, (3, 2)) @ np.array([u, v]),
                    "any": rng.uniform(-1.0, 1.0, (3, 3)),
                }[field]
                bonds = [(0, 1, matrices[0]), (1, 2, matrices[1])]
                spec = SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=bonds, metadata={"local_fields": fields.tolist()})
                found, largest = found_by_the_rule(spec, np.eye(3)), asymmetry(ref.SpinCluster(3, bonds, fields=fields), np.eye(3))
                with self.subTest(exchange=exchange, field=field):
                    if found:
                        self.assertLess(largest, 1.0e-12)
                    else:
                        self.assertGreater(largest, 1.0e-4)
                kinds[found].add((exchange, field))
        reals = {("isotropic", "one axis"), ("along the axes", "one axis"), ("isotropic", "one direction")}
        reals |= {(exchange, "a plane of two axes") for exchange in ("isotropic", "along the axes", "antisymmetric", "symmetric")}
        self.assertEqual({kind for kind in kinds[True] if kind[1] != "none"}, reals)
        self.assertEqual(len(kinds[True]), 5 + len(reals))  # definition: and every model without a field
        # A product of operators on several sites (the toric code has such terms, each of four equal factors) has the product of their signs.
        # S_x S_y S_z is odd whichever of the three is reversed (time reversal and a half turn), or all three; S_x S_y S_y is even if S_y is.
        for product, same in (((0, 1, 2), False), ((0, 1, 1), True), ((0, 1), True)):
            spec = SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=[(0, 1, np.diag([1.0, 0.2, 0.5])), (1, 2, np.diag([0.4, 1.1, -0.3]))])
            cluster = ref.SpinCluster(3, spec.custom_bonds, products=[(1.0, list(enumerate(product)))])
            with self.subTest(product=product):
                self.assertEqual(found_by_the_rule(spec, np.eye(3), product), same)
                self.assertEqual(asymmetry(cluster, np.eye(3)) < 1.0e-12, same)
        # Moments of several spin components. With a field along z only time reversal and a half turn about y (or x) together keep the model:
        # they reverse S_y alone (S_x alone), so a moment may mix x with z (y with z), but not x with y.
        bonds, field = [(0, 1, np.diag([1.0, 0.2, 0.5])), (1, 2, np.diag([0.4, 1.1, -0.3]))], [0.3, 0.7, 0.5]
        cluster = ref.SpinCluster(3, bonds, fields=[(0.0, 0.0, h) for h in field])
        for mixed, same in (((0, 0), True), ((0, 2), True), ((1, 2), True), ((0, 1), False)):
            g = np.diag([2.0, 2.2, 2.4])
            g[mixed] += 0.8
            g[mixed[::-1]] = g[mixed]
            more = {"local_fields": [[0.0, 0.0, h] for h in field], "moment_g_tensor": g.tolist()}
            spec = SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=bonds, metadata=more)
            with self.subTest(mixed=mixed):
                self.assertEqual(found_by_the_rule(spec, g), same)
                self.assertEqual(asymmetry(cluster, g) < 1.0e-12, same)
                _, seen = solve("gates", spec, 0.6 / KB, q_vectors=[[0.0]], omegas_meV=[0.0], source_sites=[0])
                self.assertEqual(len([x for x in seen if "chosen source sites alone" in x]), 0 if same else 1)

    def test_times_too_short_for_the_temperature(self):
        """A warning comes where the times end too early for the temperature, and not for a conserved moment."""
        anisotropic = [(0, 1, np.diag([1.0, 0.2, 0.1])), (1, 2, np.diag([0.2, 1.0, 0.1]))]
        conserved = [(0, 1, 1.0), (1, 2, 1.0)]
        cluster = ref.SpinCluster(3, anisotropic)
        levels, spins = cluster.eigh(), [sum(cluster.spin(i, k) for i in range(3)) for k in range(3)]
        # At 3 and 4 K the error is close to the 3 % from which it is told; 40 K and 0.5 K are far from it.
        for bonds, temperature, count in ((anisotropic, 40.0, 0), (anisotropic, 4.0, 0), (anisotropic, 3.0, 1), (anisotropic, 0.5, 1), (conserved, 0.5, 0)):
            for route in ("gates", "tpq") if HAS_CPP else ("gates",):
                with self.subTest(route=route, temperature=temperature, conserved=bonds is conserved):
                    spec = SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=bonds)
                    result, seen = solve(route, spec, temperature, q_vectors=[[0.0]], omegas_meV=[0.0], t_max_meV_inv=4.0)
                    self.assertEqual(len(seen), count)
                    if count:
                        self.assertIn("Use a longer t_max_meV_inv", seen[0])
                    if route == "gates" and temperature in (3.0, 4.0):
                        exact = np.array([4.0 * ref.CHI_EMU * ref.kubo_susceptibility(levels, s, s, 1.0 / (KB * temperature)) / 3.0 for s in spins])
                        error = np.max(np.abs(result.chi_kubo_sum_rule_emu_per_mol[0] - exact)) / np.max(exact)
                        self.assertGreater(error, 0.005)  # the times are short at both temperatures
                        stated = float(seen[0].split("may be wrong by ")[1].split(" %")[0]) / 100.0 if count else 0.03
                        self.assertLess(error, stated)
        elsewhere, seen = solve("gates", SpinModelSpec("custom_spin_lattice", n_sites=3, custom_bonds=anisotropic), 0.5, q_vectors=[[1.0], [-1.0]], omegas_meV=[0.0])
        self.assertTrue(np.all(np.isnan(elsewhere.chi_kubo_sum_rule_emu_per_mol)))
        self.assertEqual(seen, [])


if __name__ == "__main__":
    unittest.main()
