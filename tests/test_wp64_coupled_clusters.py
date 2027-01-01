"""Regression tests for the WP64 findings on coupled clusters (`cluster_perturbation_susceptibility`) and on runs with random states.

* The g tensor of the result was not used: a call without `g_tensor` took g = 2, and dimers with g = 3.5 looked 3 times closer to their order
  than they are. A run of the spins (`observable="spin"`) was taken for one of the moments. The Van Vleck part was missing. (All in main too.)
* The sites of a bond were counted in the list of the remaining sites, not in the lattice (never in main).
* With only the window or only the broadening given, the spectrum was wrong by up to 190 % where the exchange moves the lines by many widths
  (never in main).
* chi'' of a TPQ run at high temperature is a small difference of noisy numbers: for a ring of eight spins at T = 10 J it was wrong by more than
  its own size (also in main).

Independent references: the lines of the coupled clusters from own levels of `exact_reference.SpinCluster`, and closed forms for dimers.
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
import peak_memory  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise import SpinModelSpec, effective_models, thermo_dynamics  # noqa: E402
from equipoise.lab import HAS_CPP  # noqa: E402
from test_wp64_relaxation_rates import KB, TestBridgeOfASensorAndANucleus as Bridge, coupled_by_hand, solve, stated_doubt  # noqa: E402

ONE_MODE = "lacks an intra-cluster site-resolved chi_ab tensor"


def order_parameter(static, exchange):
    """Largest eigenvalue of -chi_0^(1/2) J chi_0^(1/2): the clusters order where it reaches 1."""
    values, vectors = np.linalg.eigh(static)
    root = (vectors * np.sqrt(np.maximum(values, 0.0))) @ vectors.conj().T
    return float(np.max(np.linalg.eigvalsh(-root @ exchange @ root)))


def real_symmetric(x):
    return 0.5 * np.real(x + np.swapaxes(x, -1, -2))


class TestGTensorsAndVanVleckPart(unittest.TestCase):
    def check(self, seed, observable, between_spins, each_its_own, van_vleck, images, route="exact"):
        """A random cluster in a plane, coupled by any exchange: every value of the result against own lines."""
        rng = np.random.default_rng(seed)
        n = 2 + seed % 2
        positions = np.array([[float(i), 0.0 if images else 0.3 * (i == 1)] for i in range(n)])
        bonds = [(i, i + 1, 0.25 * rng.normal(size=(3, 3)) + np.diag(rng.uniform(0.5, 1.5, size=3))) for i in range(n - 1)]
        field = np.array([0.0, 0.0, 0.3 * (seed % 3)])
        tensors = np.array([2.0 * np.eye(3) + 0.4 * rng.normal(size=(3, 3)) for _ in range(n if each_its_own else 1)])
        root = rng.normal(size=(3, 3))
        polarization = 0.05 * root @ root.T * van_vleck  # mu_B^2 / meV for each spin
        dictionary = {"site_g_tensors" if each_its_own else "g_tensor": (tensors if each_its_own else tensors[0]).tolist()}
        if van_vleck:
            dictionary["van_vleck_chi_emu_per_mol"] = (ref.CHI_EMU * polarization).tolist()
        spec = SpinModelSpec(
            "custom_spin_lattice", n_sites=n, custom_bonds=bonds, B_cubic=tuple(field), site_positions=positions.tolist(),
            metadata={"operator_dictionary": dictionary},
        )  # fmt: skip
        g, t, eta, q = np.broadcast_to(tensors, (n, 3, 3)), rng.uniform(0.3, 2.0), rng.uniform(0.15, 0.4), rng.uniform(-3.0, 3.0, size=2)
        frequencies = np.linspace(-4.0, 4.0, 41)
        options = {"q_vectors": [q], "omegas_meV": frequencies, "eta_broadening_meV": eta, "t_max_meV_inv": 4.2 / eta, "observable": observable}
        run, _ = solve(route, spec, t / KB, **options)
        # J(q) for the moments of the sites that are coupled
        j, unit = rng.normal(size=(3, 3)), np.linalg.inv(g) if between_spins else np.broadcast_to(np.eye(3), (n, 3, 3))
        step, (a, b) = np.array([0.0, 2.0] if images else [float(n), 0.4]), (int(x) for x in rng.integers(0, n, size=2))
        pairs = [(i, i, j / n) for i in range(n)] if images else [(a, b, j)]
        at_q = sum(unit[i].T @ x @ unit[k] * np.exp(1j * q @ (step + positions[k] - positions[i])) for i, k, x in pairs) / n
        at_q = at_q + at_q.conj().T
        inside = None if between_spins or not van_vleck else polarization  # an exchange between the spins does not reach it
        outside = polarization if inside is None else np.zeros((3, 3))
        cluster = ref.SpinCluster(n, bonds, fields=tuple(field))
        by_hand = lambda x: coupled_by_hand(cluster, positions, q, t, eta, x, frequencies, g=g, polarization=inside)  # noqa: E731
        bare = by_hand(0.0 * at_q)[0]
        strength = rng.uniform(0.3, 0.9) / order_parameter(bare, at_q)
        named = [(step, strength * j), (-step, strength * j.T)] if images else [(step, strength * j, a, b), (-step, strength * j.T, b, a)]
        mode = "spin" if between_spins else "moment"
        found = eq.cluster_perturbation_susceptibility(run, named, exchange_acts_on=mode)
        self.assertEqual([text for text in found.warnings if ONE_MODE not in text], [])
        _, _, chi, lines = by_hand(strength * at_q)
        dressed = np.linalg.solve(np.eye(3) + strength * bare @ at_q, bare)
        loose = 1.0e-7 if route == "exact" else 1.0e-3
        self.assertAlmostEqual(found.stoner_max_eigenvalue_vs_T[0], strength * order_parameter(bare, at_q), delta=loose)
        for values, own in ((found.chi_bare_emu_per_mol, bare), (found.chi_cpt_emu_per_mol, dressed)):
            own = real_symmetric(own) + outside
            np.testing.assert_allclose(values[0, 0] / ref.CHI_EMU, own, atol=loose * np.max(np.abs(own)))
        for values, own in ((found.chi_dyn_cpt_ion_muB2_per_meV, chi + outside), (found.sqw_cpt_tensor_muB2_per_meV, lines)):
            np.testing.assert_allclose(np.moveaxis(values[0, :, :, 0], -1, 0), own, atol=2.0e-3 * np.max(np.abs(own)))
        self.check_exchange_per_ion(run, named, n, found, exchange_acts_on=mode)
        return run, named, found, g[0]

    def check_exchange_per_ion(self, result, bonds, n, found, **options):
        """Definition: the exchange of the whole cluster divided by its number of ions gives the same."""
        divided = [(bond[0], np.asarray(bond[1]) / n, *bond[2:]) for bond in bonds]
        same = eq.cluster_perturbation_susceptibility(result, divided, bonds_normalization="per_ion", **options)
        for name in ("chi_cpt_emu_per_mol", "stoner_max_eigenvalue_vs_T", "sqw_cpt_tensor_muB2_per_meV"):
            if getattr(found, name) is not None:
                np.testing.assert_allclose(getattr(same, name), getattr(found, name), atol=1.0e-9 * np.max(np.abs(getattr(found, name))), err_msg=name)

    def test_a_dynamics_run_brings_them(self):
        """Runs of moments and of spins, exchange between spins and between moments, one g tensor and one for each site, with a Van Vleck part."""
        rows = [("magnetic_moment", spins, each, vv) for spins in (True, False) for each in (False, True) for vv in (False, True)]
        rows += [("spin", spins, False, vv) for spins in (True, False) for vv in (False, True)]
        for seed, row in enumerate(rows):
            for images in (False, True):
                with self.subTest(observable=row[0], between_spins=row[1], each=row[2], van_vleck=row[3], images=images):
                    self.check(seed + 20 * images, *row, images)
        for route in ("symmetry", "gates") if HAS_CPP else ("symmetry",):
            for observable in ("magnetic_moment", "spin"):
                with self.subTest(route=route, observable=observable):
                    self.check(40, observable, True, False, True, False, route)

    def test_given_tensor(self):
        """The same tensor given again changes nothing; another one counts, with a warning."""
        for observable in ("magnetic_moment", "spin"):
            run, bonds, found, g = self.check(50, observable, True, False, False, False)
            again = eq.cluster_perturbation_susceptibility(run, bonds, g_tensor=g)
            np.testing.assert_array_equal(again.sqw_cpt_tensor_muB2_per_meV, found.sqw_cpt_tensor_muB2_per_meV)
            self.assertEqual(again.warnings, found.warnings)
            other = eq.cluster_perturbation_susceptibility(run, bonds, g_tensor=2.0 * g)
            self.assertTrue(any("differs from the g_tensor stored" in text for text in other.warnings))
            # The same moments with twice the g are half the spins: a quarter of J(q). The same spins with twice the g have four times the response.
            ratio = other.stoner_max_eigenvalue_vs_T[0] / found.stoner_max_eigenvalue_vs_T[0]
            self.assertAlmostEqual(ratio, 0.25 if observable == "magnetic_moment" else 1.0, places=9)
            growth = other.chi_cpt_emu_per_mol / found.chi_cpt_emu_per_mol
            self.assertEqual(np.allclose(growth, 4.0), observable == "spin")
            forms = (4.6, [4.6, 4.6, 4.6], np.diag([4.6] * 3), np.diag([4.6] * 3).reshape(-1))
            first, *others = (eq.cluster_perturbation_susceptibility(run, bonds, g_tensor=form) for form in forms)
            for given in others:
                np.testing.assert_array_equal(given.chi_cpt_emu_per_mol, first.chi_cpt_emu_per_mol)

    def test_a_tensor_without_all_components(self):
        """Ising moments (g only along z) do not show all components of the spins that the exchange couples: refused, but not for a run of the spins."""
        spec = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 1.0)], site_positions=[[0.0], [1.0]])
        g, bonds, options = np.diag([0.0, 0.0, 6.0]), [([2.0], 0.1), ([-2.0], 0.1)], {"q_vectors": [[2.0]], "omegas_meV": [0.0, 1.0]}
        moments, spins, plain = (
            solve("exact", spec, 0.5 / KB, g_tensor=tensor, observable=name, **options)[0]
            for name, tensor in (("magnetic_moment", g), ("spin", g), ("magnetic_moment", 2.0 * np.eye(3)))
        )
        with self.assertRaisesRegex(ValueError, "observable='spin'"):
            eq.cluster_perturbation_susceptibility(moments, bonds)
        found, isotropic = (eq.cluster_perturbation_susceptibility(run, bonds) for run in (spins, plain))
        self.assertAlmostEqual(found.stoner_max_eigenvalue_vs_T[0], isotropic.stoner_max_eigenvalue_vs_T[0], places=12)
        np.testing.assert_allclose(found.chi_cpt_emu_per_mol, 9.0 * isotropic.chi_cpt_emu_per_mol * np.diag([0.0, 0.0, 1.0]), atol=1.0e-12)
        between_moments = eq.cluster_perturbation_susceptibility(moments, [(x, 0.01 * j) for x, j in bonds], exchange_acts_on="moment")
        self.assertEqual(np.count_nonzero(between_moments.chi_cpt_emu_per_mol), 1)
        with self.assertRaisesRegex(ValueError, "exchange_acts_on"):
            eq.cluster_perturbation_susceptibility(plain, bonds, exchange_acts_on="spins")

    def test_levels_with_a_van_vleck_part(self):
        """
        The result of the sector solver has the susceptibility of every pair of sites. An exchange between two of them, with the whole matrix
        [1 + X J(q)]^-1 X of the sites; sites are named by their numbers in the lattice, where one of them may be missing.
        """
        for seed in range(8):
            rng = np.random.default_rng(seed)
            full, gone, between_spins, van_vleck = 4, [None, 1, 2, 0][seed % 4], seed % 2 == 0, seed < 6
            left = [i for i in range(full) if i != gone]
            n, positions = len(left), np.arange(full) + rng.uniform(-0.2, 0.2, size=full)
            bonds = [(i, i + 1, rng.uniform(0.5, 1.5) * np.diag([1.0, 1.0, 0.7])) for i in range(3)] + [(0, 3, np.diag([0.4, 0.4, 0.3])), (0, 2, 0.2 * np.eye(3))]
            g, root, hz = np.diag([1.8, 1.8, rng.uniform(2.0, 3.0)]), rng.normal(size=(3, 3)), 0.4 * (seed % 3 == 0)
            polarization = 0.05 * root @ root.T * van_vleck
            dictionary = {"g_tensor": g.tolist(), **({"van_vleck_chi_emu_per_mol": (ref.CHI_EMU * polarization).tolist()} if van_vleck else {})}
            spec = SpinModelSpec(
                "custom_spin_lattice", n_sites=full, custom_bonds=bonds, hz=hz, site_positions=positions[:, None].tolist(),
                vacancy_sites=() if gone is None else (gone,), metadata={"operator_dictionary": dictionary},
            )  # fmt: skip
            t, q = rng.uniform(0.3, 2.0), rng.uniform(-3.0, 3.0)
            levels = eq.SectorResolvedThermalSolver(eq.SectorDecomposition.from_u1_sz(spec)).solve([t / KB], method="exact_sector_lehmann")
            self.assertEqual(levels.site_numbers, tuple(left))
            cluster = ref.SpinCluster(full, bonds, fields=(0.0, 0.0, hz), vacancies=() if gone is None else (gone,))
            moments = [sum(g[a, b] * cluster.spin(i, b) for b in range(3)) for i in range(n) for a in range(3)]  # the sites that are left
            eigen = cluster.eigh()
            alone = np.array([[ref.kubo_susceptibility(eigen, x, y, 1.0 / t) for y in moments] for x in moments])
            ions = np.kron(np.eye(n), polarization)
            inside = 0.0 * ions if between_spins else ions
            unit, j, (a, b) = np.linalg.inv(g) if between_spins else np.eye(3), rng.normal(size=(3, 3)), (int(x) for x in rng.integers(0, n, size=2))
            at_q = np.zeros((3 * n, 3 * n), dtype=complex)
            at_q[3 * a : 3 * a + 3, 3 * b : 3 * b + 3] = unit.T @ j @ unit * np.exp(1j * q * full)
            at_q = at_q + at_q.conj().T
            strength = 0.7 / order_parameter(alone + inside, at_q)
            named = [([float(full)], strength * j, left[a], left[b]), ([-float(full)], strength * j.T, left[b], left[a])]
            with self.subTest(seed=seed, gone=gone, between_spins=between_spins):
                mode = "spin" if between_spins else "moment"
                found = eq.cluster_perturbation_susceptibility(levels, named, q_vectors=[[q]], exchange_acts_on=mode)
                self.assertEqual(found.warnings, ())
                self.assertAlmostEqual(found.stoner_max_eigenvalue_vs_T[0], 0.7, places=7)
                self.check_exchange_per_ion(levels, named, n, found, q_vectors=[[q]], exchange_acts_on=mode)
                phases = np.vstack([np.exp(1j * q * positions[i]) * np.eye(3) for i in left]) / math.sqrt(n)
                dressed = np.linalg.solve(np.eye(3 * n) + strength * (alone + inside) @ at_q, alone + inside) + ions - inside
                for values, own in ((found.chi_bare_emu_per_mol, alone + ions), (found.chi_cpt_emu_per_mol, dressed)):
                    own = real_symmetric(phases.conj().T @ own @ phases)
                    np.testing.assert_allclose(values[0, 0] / ref.CHI_EMU, own, atol=1.0e-7 * np.max(np.abs(own)))

    def test_thermal_results(self):
        """
        The uniform chi of a thermal solver has the Van Vleck part in it. Under an exchange between spins this part stays beside them, under one
        between moments it feels the exchange: own chi of a pair in the field, with the formula of the random phase approximation.
        """
        polarization = np.array([[0.05, 0.01, 0.0], [0.01, 0.03, 0.02], [0.0, 0.02, 0.06]])  # mu_B^2 / meV
        g, t, j, positions = np.diag([1.8, 2.1, 2.9]), 0.8, np.diag([0.3, 0.2, 0.4]), [[0.0], [1.0]]
        dictionary = {"g_tensor": g.tolist(), "van_vleck_chi_emu_per_mol": (ref.CHI_EMU * polarization).tolist()}
        pair = dict(n_sites=2, custom_bonds=[(0, 1, 1.0)], site_positions=positions)
        spec = SpinModelSpec("custom_spin_lattice", **pair, hz=0.3, metadata={"operator_dictionary": dictionary})
        cluster = ref.SpinCluster(2, [(0, 1, np.eye(3))], fields=(0.0, 0.0, 0.3))
        moments = [sum(g[a, b] * (cluster.spin(0, b) + cluster.spin(1, b)) for b in range(3)) for a in range(3)]
        alone = np.array([[ref.kubo_susceptibility(cluster.eigh(), x, y, 1.0 / t) for y in moments] for x in moments]) / 2.0
        thermal = eq.run_ftlm_thermodynamics(spec, [t / KB])
        for mode, unit, inside in (("spin", np.linalg.inv(g), 0.0 * polarization), ("moment", np.eye(3), polarization)):
            found = eq.cluster_perturbation_susceptibility(thermal, [([2.0], j), ([-2.0], j)], q_vectors=[[0.0]], g_tensor=g, exchange_acts_on=mode)
            chi = alone + inside
            own = np.linalg.solve(np.eye(3) + chi @ unit.T @ j @ unit, chi) + polarization - inside  # two bonds and two sites
            np.testing.assert_allclose(found.chi_cpt_emu_per_mol[0, 0] / ref.CHI_EMU, own, atol=1.0e-8)
        # A dimer that was solved with random states has only its uniform chi; the staggered one follows from the gap. The levels give both.
        for tensor in (2.0 * np.eye(3), np.diag([1.8, 1.8, 2.9])):
            spec = SpinModelSpec("custom_spin_lattice", **pair, metadata={"operator_dictionary": {**dictionary, "g_tensor": tensor.tolist()}})
            solver, bonds = eq.SectorResolvedThermalSolver(eq.SectorDecomposition.from_u1_sz(spec)), [([2.0], 0.2, 1, 0), ([-2.0], 0.2, 0, 1)]
            levels, random = (solver.solve([0.6 / KB], method=method) for method in ("exact_sector_lehmann", "sector_ftlm"))
            self.assertIsNone(random.site_resolved_chi_tensor_ion_meV_inv)
            for mode in ("spin", "moment"):
                one, other = (
                    eq.cluster_perturbation_susceptibility(x, bonds, q_vectors=[[0.0], [1.3], [3.0]], exchange_acts_on=mode) for x in (levels, random)
                )
                np.testing.assert_allclose(other.chi_cpt_emu_per_mol, one.chi_cpt_emu_per_mol, rtol=1.0e-9, atol=1.0e-12)
                np.testing.assert_allclose(other.stoner_max_eigenvalue_vs_T, one.stoner_max_eigenvalue_vs_T, rtol=1.0e-9)

    def test_pair_without_site_resolved_values(self):
        """
        A pair solved with random states has only its uniform chi, and the formula for the staggered one is that of an isotropic pair. Another
        pair is refused, at every temperature; before, the pair (1, 1, 0) at k_B T = 0.6 meV got chi_zz = 0.0741 instead of 0.0577 emu/mol.
        """
        bonds, angle = [([2.0], 0.3, 1, 0), ([-2.0], 0.3, 0, 1)], 0.02
        turned = np.array([[math.cos(angle), math.sin(angle), 0.0], [-math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]])
        rows = (  # exchange, fields of the two sites, g tensor, accepted
            (np.eye(3), (0.0, 0.0), 2.0, True),
            (1.0e-4 * np.eye(3), (0.0, 0.0), 2.3, True),
            (np.diag([1.0, 1.0, 0.0]), (0.0, 0.0), 2.0, False),
            (np.diag([1.0, 1.0, 1.02]), (0.0, 0.0), 2.0, False),
            (-np.eye(3), (0.0, 0.0), 2.0, False),
            (turned, (0.0, 0.0), 2.0, False),  # the levels of an isotropic pair, whose spins are turned against each other
            (np.eye(3), (0.2, -0.2), 2.0, False),
            (np.eye(3), (0.2, 0.2), 2.0, False),
        )
        for exchange, fields, g, accepted in rows:
            more = {"local_fields": [[0.0, 0.0, h] for h in fields], "moment_g_tensor": (g * np.eye(3)).tolist()}
            spec = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, exchange)], site_positions=[[0.0], [1.0]], metadata=more)
            solver = eq.SectorResolvedThermalSolver(eq.SectorDecomposition.from_u1_sz(spec))
            for t in (0.01, 0.6, 5.0):
                with self.subTest(exchange=exchange.tolist(), fields=fields, T=t):
                    levels, random = (solver.solve([t * abs(exchange[0, 0]) / KB], method=x) for x in ("exact_sector_lehmann", "sector_ftlm"))
                    couple = lambda x, g=g: eq.cluster_perturbation_susceptibility(x, bonds, q_vectors=[[0.0], [3.0]], g_tensor=g, strict=False)  # noqa: E731
                    if accepted:
                        np.testing.assert_allclose(couple(random).chi_bare_emu_per_mol, couple(levels).chi_bare_emu_per_mol, rtol=1.0e-9, atol=1.0e-12)
                        if t > 0.1:  # nothing but the uniform part, which vanishes at low temperature, tells which g the result has
                            self.assertRaisesRegex(ValueError, "exact_sector_lehmann", couple, random, 1.01 * g)
                    else:
                        self.assertRaisesRegex(ValueError, "exact_sector_lehmann", couple, random)

    def test_ions(self):
        """Of an ion with crystal-field levels the exchange couples the whole moment, with the part of the levels that were left out."""
        lattice, thermal = Bridge("ions").ions(eta_broadening_meV=0.3)
        run = eq.exact_lehmann_dynamical_spin_correlations(lattice, [10.0], q_vectors=[[0.0, 0.0]], omegas_meV=[0.0, 1.0], eta_broadening_meV=0.3)
        left_out = run._van_vleck_chi_emu_per_mol / ref.CHI_EMU
        bonds = [([0.0, 1.0], 0.02), ([0.0, -1.0], 0.02)]
        for result, options in ((run, {}), (thermal, {"q_vectors": [[0.0, 0.0]]})):
            for mode, at_q in (("spin", 0.04 / 3.0 / 4.0), ("moment", 0.04 / 3.0)):  # two bonds and three ions; g = 2
                found = eq.cluster_perturbation_susceptibility(result, bonds, exchange_acts_on=mode, **options)
                chi = found.chi_bare_emu_per_mol[0, 0] / ref.CHI_EMU
                whole, rest = np.linalg.solve(np.eye(3) + at_q * chi, chi), chi - left_out
                np.testing.assert_allclose(found.chi_cpt_emu_per_mol[0, 0] / ref.CHI_EMU, whole, atol=1.0e-9)
                beside = np.linalg.solve(np.eye(3) + at_q * rest, rest) + left_out
                self.assertGreater(np.max(np.abs(beside - whole)), 1.0e-3)  # negative control


def left_by_the_window(product):
    """
    The end of a window of `product` = eta * t_max changes a Gaussian line by erfc(product / sqrt 2) of its height (analytic): 0.9 % for the
    default of 2.6. Five times this for lines close to each other.
    """
    return 5.0 * math.erfc(product / math.sqrt(2.0))


class TestSpectrum(unittest.TestCase):
    def test_lines_moved_by_many_widths(self):
        """
        Dimers side by side, at q = (pi, pi): chi_0(w) = 2 A / (1 - w^2) gives the coupled dimers the line E = sqrt(1 + 2 A J(q)) with the weight
        A / E (closed form). With long times the line moves by up to 160 widths, and what the end of the times leaves of the old line may not
        enter the new one. Default times, only the window given, only the broadening given, and both.
        """
        spec = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 1.0)], site_positions=[[0.0, 0.0], [1.0, 0.0]])
        t = 0.5
        x = math.exp(-1.0 / t)
        strength = 2.0 * (1.0 - x) / (1.0 + 3.0 * x)  # analytic, mu_B^2
        given = [{}] + [{"t_max_meV_inv": window} for window in (80.0, 500.0)] + [{"eta_broadening_meV": 0.0325}]
        given += [{"eta_broadening_meV": product / 200.0, "t_max_meV_inv": 200.0} for product in (3.0, 4.0, 5.0)]
        moved = []
        for route in ("exact", "symmetry"):
            for options in given:
                eta = options.get("eta_broadening_meV", 2.6 / options.get("t_max_meV_inv", 8.0))
                for part in (0.5, 0.98, -3.0):  # of the coupling that orders the dimers
                    energy = math.sqrt(1.0 - part)
                    near = eta * np.linspace(-4.0, 4.0, 33)
                    w = np.concatenate([near + energy, near - energy, near + 1.0, [0.0]])
                    bell = lambda y: math.sqrt(2.0 * math.pi) / eta * np.exp(-0.5 * (y / eta) ** 2)  # noqa: E731
                    dissipation = 0.5 * strength / energy * (bell(w - energy) - bell(w + energy))
                    lines = strength / energy * (bell(w - energy) / -math.expm1(-energy / t) - bell(w + energy) / -math.expm1(energy / t))
                    with self.subTest(route=route, part=part, **options):
                        run, _ = solve(route, spec, t / KB, q_vectors=[[math.pi, math.pi]], omegas_meV=w, **options)
                        self.assertAlmostEqual(run.eta_broadening_meV, eta, places=12)
                        between = part / strength * 4.0  # for each dimer and direction: J(q) = -J / 4 for each spin and mu_B^2, and lambda = 2 A |J(q)|
                        found = eq.cluster_perturbation_susceptibility(run, [([0.0, 1.0], 0.5 * between), ([0.0, -1.0], 0.5 * between)])
                        limit = left_by_the_window(eta * run.times_meV_inv[-1]) + 1.0e-4
                        for values, own in ((found.chi_dyn_cpt_ion_muB2_per_meV.imag, dissipation), (found.sqw_cpt_tensor_muB2_per_meV, lines)):
                            error = np.max(np.abs(values[0, :, :, 0] - own * np.eye(3)[:, :, None])) / np.max(np.abs(own))
                            self.assertLess(error, limit)
                        # Definition: as for the spectrum of a run, what the end of the times leaves below zero is cut off.
                        values = np.linalg.eigvalsh(np.moveaxis(found.sqw_cpt_tensor_muB2_per_meV[0, :, :, 0], -1, 0))
                        self.assertGreater(np.min(values), -1.0e-12 * np.max(values))
                        moved.append(abs(1.0 - energy) / eta)
        self.assertGreater(max(moved), 160.0)

    @unittest.skipUnless(peak_memory.AVAILABLE, "the peak of the memory is read from /proc")
    def test_memory(self):
        """Narrow lines in a wide range of frequencies, 480 widths to each side: the integral over the frequencies goes in blocks."""
        prepare = (
            "import numpy as np\nfrom equipoise import SpinModelSpec, cluster_perturbation_susceptibility, exact_lehmann_dynamical_spin_correlations\n"
            "spec = SpinModelSpec('custom_spin_lattice', n_sites=2, custom_bonds=[(0, 1, 30.0)], site_positions=[[0.0, 0.0], [1.0, 0.0]])\n"
            "run = exact_lehmann_dynamical_spin_correlations(spec, [20.0], q_vectors=[[1.0, 0.0], [2.0, 1.0], [3.0, 3.0]], "
            "omegas_meV=np.linspace(-60.0, 60.0, 121), eta_broadening_meV=0.125)\n"
            "bonds = [([0.0, 1.0], 5.0), ([0.0, -1.0], 5.0)]\n"
        )
        used = peak_memory.peak_mib(prepare, "cluster_perturbation_susceptibility(run, bonds)")
        self.assertLess(used, 300.0)  # with all frequencies at once: 1900 MiB

    def test_no_frequencies(self):
        """An empty list of frequencies: the static part alone, as with any other list."""
        spec = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 1.0)], site_positions=[[0.0], [1.0]])
        bonds, options = [([2.0], 0.3), ([-2.0], 0.3)], {"q_vectors": [[1.0], [3.0]]}
        for route in ("exact", "symmetry"):
            runs = [solve(route, spec, 0.5 / KB, omegas_meV=w, **options)[0] for w in ([], [0.0, 1.0])]
            none, some = (eq.cluster_perturbation_susceptibility(run, bonds) for run in runs)
            self.assertEqual(none.sqw_cpt_tensor_muB2_per_meV.shape, (1, 3, 3, 2, 0))
            self.assertEqual(none.chi_dyn_cpt_ion_muB2_per_meV.shape, (1, 3, 3, 2, 0))
            np.testing.assert_allclose(none.chi_cpt_emu_per_mol, some.chi_cpt_emu_per_mol, rtol=1.0e-12, atol=1.0e-15)
            self.assertEqual(none.warnings, some.warnings)

    def test_several_temperatures(self):
        """Each temperature has the spectrum of its own run: against own lines, for a cluster with any exchange."""
        rng = np.random.default_rng(3)
        bonds = [(0, 1, np.diag([0.8, 1.1, 1.3]) + 0.2 * rng.normal(size=(3, 3)))]
        cluster, positions, q, eta = ref.SpinCluster(2, bonds, fields=(0.0, 0.0, 0.4)), [0.0, 1.0], 1.9, 0.2
        spec = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=bonds, hz=0.4, site_positions=[[0.0], [1.0]])
        j, w, temperatures = np.diag([0.3, 0.2, 0.4]), np.linspace(-3.0, 3.0, 61), np.array([1.5, 0.2, 0.6])
        at_q = 2.0 * j * math.cos(q) / 8.0  # from end to end, for each spin and mu_B^2 with g = 2
        given = {"q_vectors": [[q]], "omegas_meV": w, "eta_broadening_meV": eta, "t_max_meV_inv": 5.0 / eta}
        run = eq.exact_lehmann_dynamical_spin_correlations(spec, temperatures / KB, **given)
        found = eq.cluster_perturbation_susceptibility(run, [([2.0], j), ([-2.0], j.T)])
        own = [coupled_by_hand(cluster, positions, q, t, eta, at_q, w) for t in temperatures]
        for k, (static, _, chi, lines) in enumerate(own):
            dressed = real_symmetric(np.linalg.solve(np.eye(3) + static @ at_q, static))
            np.testing.assert_allclose(found.chi_cpt_emu_per_mol[k, 0] / ref.CHI_EMU, dressed, atol=1.0e-8)
            for values, exact in ((found.chi_dyn_cpt_ion_muB2_per_meV, chi), (found.sqw_cpt_tensor_muB2_per_meV, lines)):
                np.testing.assert_allclose(np.moveaxis(values[k, :, :, 0], -1, 0), exact, atol=1.0e-3 * np.max(np.abs(exact)))
        # Negative control: the temperatures differ by more than the tolerance.
        self.assertGreater(np.max(np.abs(own[0][3] - own[2][3])), 0.1 * np.max(own[0][3].real))

    def test_times_short_for_the_temperature(self):
        """
        The solvers that know only the times have chi_0 with an error where the times end before beta / pi. The exchange makes it larger by
        1 / (1 - lambda): at T = 0.25 J and lambda = 0.98, 0.2 % become 11 %. The stated error holds this; in main and in the first repair it
        came without a word. Dimers as above, static part and S against closed forms.
        """
        spec = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 1.0)], site_positions=[[0.0, 0.0], [1.0, 0.0]])
        eta, w, seen = 0.325, np.linspace(-4.0, 4.0, 161), {True: 0, False: 0}
        bell = lambda y: math.sqrt(2.0 * math.pi) / eta * np.exp(-0.5 * (y / eta) ** 2)  # noqa: E731
        for t in (0.15, 0.2, 0.25, 0.3, 0.4):
            run, _ = solve("symmetry", spec, t / KB, q_vectors=[[math.pi, math.pi]], omegas_meV=w, eta_broadening_meV=eta)
            x = math.exp(-1.0 / t)
            static = 4.0 * (1.0 - x) / (1.0 + 3.0 * x)  # analytic, mu_B^2
            for part in (0.5, 0.9, 0.95, 0.98):
                energy = math.sqrt(1.0 - part)
                lines = 0.5 * static / energy * (bell(w - energy) / -math.expm1(-energy / t) - bell(w + energy) / -math.expm1(energy / t))
                between = 4.0 * part / static
                found = eq.cluster_perturbation_susceptibility(run, [([0.0, 1.0], between), ([0.0, -1.0], between)], strict=False)
                with self.subTest(t=t, part=part):
                    told = [text for text in found.warnings if "are short for" in text]
                    if not found.is_paramagnetic_stable:  # the error of chi_0 takes them beyond the order
                        self.assertTrue(any("may not order at all" in text for text in told), found.warnings)
                        with self.assertRaisesRegex(ValueError, "may not order at all"):
                            eq.cluster_perturbation_susceptibility(run, [([0.0, 1.0], between), ([0.0, -1.0], between)])
                        continue
                    error = abs(found.chi_cpt_emu_per_mol[0, 0, 2, 2] / ref.CHI_EMU / (static / (1.0 - part)) - 1.0)
                    error_of_lines = np.max(np.abs(found.sqw_cpt_tensor_muB2_per_meV[0, 2, 2, 0] - lines)) / np.max(lines)
                    stated = max((float(text.split("next to w = 0, by ")[1].split(" %")[0]) / 100.0 for text in told if "w = 0, by " in text), default=0.0)
                    self.assertTrue(stated or (error < 0.03 and error_of_lines < 0.03), (error, error_of_lines, found.warnings))
                    self.assertTrue(not stated or max(error, error_of_lines) < stated < 5.0 * max(error, 0.01), (error, error_of_lines, stated))
                    seen[stated > 0.0] += 1
        self.assertGreater(min(seen.values()), 4)

    def test_sums_over_the_times(self):
        """
        The sums over the times are integrals up to the last time. One line in closed form: X(t) = 2 a sin(e t), and with the exchange j
        D(t) = 2 a e / E sin(E t), E^2 = e^2 + 2 a e j. The trapezoidal rule at the last time has 40 times this error.
        """
        e, a, last, z = 2.0, 0.7, 6.125 * math.pi, np.linspace(-3.05, 3.05, 62)
        times = np.linspace(0.0, last, 381)

        def integral(energy):  # int_0^last dt exp(i z t) sin(energy t)
            above, below = (np.expm1(1j * (z + y) * last) / (1j * (z + y)) for y in (energy, -energy))
            return (above - below) / 2j

        for j in (1.3, -1.2):
            moved = math.sqrt(e * e + 2.0 * a * e * j)
            response, exchange = np.zeros((3, 3, 1, times.size), dtype=complex), np.zeros((1, 3, 3))
            response[2, 2, 0], exchange[0, 2, 2] = 2.0 * a * np.sin(e * times), j
            before = 2.0 * a * integral(e)
            change = 2.0 * a * e / moved * integral(moved) - before
            for function, own in ((effective_models._summands_of_the_times, before), (effective_models._change_by_the_exchange, change)):
                terms, points = function(response, times, *([exchange] if own is change else []))
                with self.subTest(j=j, function=function.__name__):
                    found = terms[2, 2, 0] @ np.exp(1j * np.outer(points, z))
                    self.assertLess(np.max(np.abs(found - own)), 1.0e-5 * np.max(np.abs(own)))

    def test_times_short_for_the_poles(self):
        """
        Dimers as above at low temperature, with the static part from the levels: S next to w = 0 needs chi_0 on the imaginary axis below
        1 / t_max. Told where S is wrong by more than 5 %, and the error is at most 1.7 times the stated one.
        """
        spec = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 1.0)], site_positions=[[0.0, 0.0], [1.0, 0.0]])
        eta, w, seen = 0.325, np.linspace(-3.0, 3.0, 121), []
        bell = lambda y: math.sqrt(2.0 * math.pi) / eta * np.exp(-0.5 * (y / eta) ** 2)  # noqa: E731
        for t in (0.03, 0.05, 0.1, 0.3):
            run, _ = solve("exact", spec, t / KB, q_vectors=[[math.pi, math.pi]], omegas_meV=w)
            static = 4.0 * (1.0 - math.exp(-1.0 / t)) / (1.0 + 3.0 * math.exp(-1.0 / t))  # analytic, mu_B^2
            for part in (0.9, 0.95, 0.98):
                energy = math.sqrt(1.0 - part)
                lines = 0.5 * static / energy * (bell(w - energy) / -math.expm1(-energy / t) - bell(w + energy) / -math.expm1(energy / t))
                between = 4.0 * part / static
                found = eq.cluster_perturbation_susceptibility(run, [([0.0, 1.0], between), ([0.0, -1.0], between)])
                error = np.max(np.abs(found.sqw_cpt_tensor_muB2_per_meV[0, 2, 2, 0] - lines)) / np.max(lines)
                told = [float(text.split("may be wrong by ")[1].split(" %")[0]) / 100.0 for text in found.warnings if "may be wrong by " in text]
                with self.subTest(t=t, part=part):
                    self.assertTrue(told or error < 0.05, (error, found.warnings))
                    self.assertTrue(not told or 0.5 * told[0] < error < 1.7 * told[0], (error, told))
                seen += told or [0.0]
        self.assertGreater(seen.count(0.0), 4)
        self.assertGreater(sum(0.03 < x < 0.06 for x in seen), 1)  # also a small doubt is told
        # The frequencies are computed in blocks: one far away, without any doubt, takes nothing from that of the others.
        bonds, doubts = [([0.0, 1.0], 0.95), ([0.0, -1.0], 0.95)], []
        for frequencies in (w, [*w, 500.0]):
            run, _ = solve("exact", spec, 0.05 / KB, q_vectors=[[math.pi, math.pi]], omegas_meV=frequencies, dt_meV_inv=0.0125)
            doubts.append([text for text in eq.cluster_perturbation_susceptibility(run, bonds).warnings if "may be wrong by " in text])
        self.assertEqual(len(doubts[0]), 1)
        self.assertEqual(doubts[0], doubts[1])

    def test_error_of_a_run_of_spins_in_moments(self):
        """
        The error of the static part of a run of the spins, turned into one of the moments, still holds the true error: every component of g
        counts with its absolute value. With their signs the errors of two components could cancel.
        """
        bond = np.diag([1.0, 0.8, 1.3]) + 0.4 * np.array([[0.0, 1.0, -0.5], [-1.0, 0.0, 0.3], [0.5, -0.3, 0.0]])
        cluster, t, q = ref.SpinCluster(2, [(0, 1, bond)], fields=(0.3, 0.0, 0.5)), 0.25, 1.9
        spec = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, bond)], B_cubic=(0.3, 0.0, 0.5), site_positions=[[0.0], [1.0]])
        run, _ = solve("symmetry", spec, t / KB, observable="spin", q_vectors=[[q]], omegas_meV=[0.0, 1.0], t_max_meV_inv=3.0)
        own = coupled_by_hand(cluster, np.array([0.0, 1.0]), q, t, 0.3, np.zeros((3, 3)), [0.0], g=np.ones((2, 1, 1)) * np.eye(3))[0]
        g = np.array([[2.0, -1.8, 0.3], [1.7, 2.1, -0.4], [-0.2, 0.5, 2.3]])
        moments = effective_models._in_magnetic_moments(run, g)
        static, error = (x[0, :, :, 0] for x in moments._chi_static_tensor[:2])
        away = np.abs(static - g @ own @ g.T)
        self.assertGreater(np.max(away), 1.0e-3 * np.max(np.abs(static)))  # the times are short
        self.assertTrue(np.all(away <= error), (away, error))
        with_signs = g @ run._chi_static_tensor[1][0, :, :, 0] @ g.T
        self.assertFalse(np.all(away <= with_signs))  # negative control

    def test_temperature_that_is_named(self):
        """
        Of several temperatures the warning names that with the largest error, bare or coupled. The chi of a dimer at q = (0.5, pi) is the largest
        at T = 0.6 J (closed form). There it is next to the ordering, while the times are shortest for T = 0.2 J. An order that the error cannot
        undo comes without the doubt.
        """
        spec = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 1.0)], site_positions=[[0.0, 0.0], [1.0, 0.0]])
        q, temperatures = 0.5, np.array([0.2, 0.6])
        x = np.exp(-1.0 / temperatures)
        static = (2.0 * (1.0 - math.cos(q)) * (1.0 - x) + 2.0 * (1.0 + math.cos(q)) * x / temperatures) / (1.0 + 3.0 * x)  # analytic, mu_B^2
        solver = eq.SymmetryReducedSolver(spec)
        run = solver.solve_dynamical_correlations(temperatures / KB, q_vectors=[[q, math.pi]], omegas_meV=[0.0, 1.0], t_max_meV_inv=1.0)
        for part, worst in ((0.98, 1), (0.5, 0)):
            between = 4.0 * part / static[1]
            found = eq.cluster_perturbation_susceptibility(run, [([0.0, 1.0], between), ([0.0, -1.0], between)])
            own = static / (1.0 - part * static / static[1])
            errors = np.abs(np.array([found.chi_bare_emu_per_mol[:, 0, 2, 2] / static, found.chi_cpt_emu_per_mol[:, 0, 2, 2] / own]) / ref.CHI_EMU - 1.0)
            self.assertEqual(int(np.argmax(np.max(errors, axis=0))), worst, errors)
            self.assertGreater(errors[0, 0], 10.0 * errors[0, 1])
            (text,) = (text for text in found.warnings if "are short for" in text)
            self.assertIn(f"{temperatures[worst] / KB:.4g} K", text)
        beyond = [([0.0, 1.0], 6.0 / static[0]), ([0.0, -1.0], 6.0 / static[0])]
        for window, doubt in ((30.0, False), (1.0, True)):
            run = solver.solve_dynamical_correlations([0.2 / KB], q_vectors=[[q, math.pi]], omegas_meV=[0.0, 1.0], t_max_meV_inv=window)
            found = eq.cluster_perturbation_susceptibility(run, beyond, strict=False)
            self.assertTrue(any("ordering instability" in text for text in found.warnings))
            self.assertEqual(any("may not order at all" in text for text in found.warnings), doubt)


class TestBondsAndSites(unittest.TestCase):
    def test_site_numbers(self):
        """
        The sites of a bond are numbered in the lattice of the specification, also if one of them is missing or if the solver keeps them in
        another order: five sites without one of them, and a chain 0 - 3 - 1 - 2, each coupled between two named sites.
        """
        q, t, strength = 2.9, 0.6, 0.3
        five = dict(
            n_sites=5, custom_bonds=[(0, 3, 1.0), (1, 3, 1.0), (1, 2, 0.9), (2, 4, 1.1), (3, 4, 0.4), (0, 2, 0.3)],
            site_positions=[[x] for x in (0.0, 2.1, 3.0, 0.9, 4.0)],
        )  # fmt: skip
        chain = dict(n_sites=4, custom_bonds=[(0, 3, 1.0), (1, 3, 1.0), (1, 2, 1.0)], site_positions=[[0.0], [2.0], [3.0], [1.0]])
        others = ("symmetry", "gates") if HAS_CPP else ("symmetry",)
        for lattice, gone, (a, b), wrong, routes in (
            (five, (2,), (3, 0), (4, 0), ("exact", *others)), (five, (0,), (4, 1), None, ("exact", "symmetry")), (five, (1,), (3, 0), (4, 0), ("exact",)),
            ({**chain, "optimize_1d_ordering": True}, (), (2, 0), (1, 0), ("exact", *others)),
        ):  # fmt: skip
            n, positions = lattice["n_sites"], np.array(lattice["site_positions"])[:, 0]
            left = [i for i in range(n) if i not in gone]
            cluster = ref.SpinCluster(n, [(i, j, x * np.eye(3)) for i, j, x in lattice["custom_bonds"]], vacancies=gone)
            static = coupled_by_hand(cluster, positions[left], q, t, 0.3, 0.0 * np.eye(3), [0.0])[0]
            at_q = lambda i, j: 2.0 * strength * math.cos(q * (n + positions[j] - positions[i])) * np.eye(3) / 4.0 / len(left)  # noqa: E731
            right = order_parameter(static, at_q(a, b))
            if wrong is not None:  # negative control: the numbers counted among the sites that are left, or in the order of the solver
                self.assertGreater(abs(order_parameter(static, at_q(*wrong)) - right), 0.02)
            spec = SpinModelSpec("custom_spin_lattice", vacancy_sites=gone, **lattice)
            for route in routes:
                with self.subTest(gone=gone, solver=route):
                    options = {"chi_cool": 16, "chi_dyn": 16} if route == "gates" else {}  # exact for four sites
                    run, _ = solve(route, spec, t / KB, q_vectors=[[q]], omegas_meV=[0.0, 1.0], **options)
                    found = eq.cluster_perturbation_susceptibility(run, [([float(n)], strength, a, b), ([-float(n)], strength, b, a)])
                    self.assertAlmostEqual(found.stoner_max_eigenvalue_vs_T[0], right, places=4 if route == "gates" else 6)
                    if gone:
                        with self.assertRaisesRegex(ValueError, "has the sites " + ", ".join(str(i) for i in left)):
                            eq.cluster_perturbation_susceptibility(run, [([float(n)], strength, gone[0], b)])

    def test_chosen_source_sites(self):
        """A run with the correlations of one site of an open chain does not know those of the others: told. Not for a ring, where all are alike."""
        bonds = [([4.0], 0.2), ([-4.0], 0.2)]
        for boundary in ("open", "periodic"):
            spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=1.0, boundary=boundary)
            for sources in ("auto", "all", "center", [0]):
                with self.subTest(boundary=boundary, sources=sources):
                    run, _ = solve("exact", spec, 1.0 / KB, q_vectors=[[1.0]], omegas_meV=[0.0], source_sites=sources)
                    found = eq.cluster_perturbation_susceptibility(run, bonds)
                    told = any("correlations of chosen source sites only" in text for text in found.warnings)
                    self.assertEqual(told, boundary == "open" and sources in ("center", [0]))

    def test_spin_components(self):
        """chi_0(q) has all three components; a run with fewer is refused, before anything else goes wrong."""
        spec = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 1.0)], site_positions=[[0.0], [1.0]])
        for components in ("z", ("x", "y")):
            run, _ = solve("exact", spec, 1.0 / KB, q_vectors=[[1.0]], omegas_meV=[0.0], components=components)
            with self.subTest(components=components), self.assertRaisesRegex(ValueError, "has only " + ", ".join(components)):
                eq.cluster_perturbation_susceptibility(run, [([2.0], 0.1), ([-2.0], 0.1)])

    def test_which_sites_a_bond_joins(self):
        """`(delta, J)` without sites: end to end, side by side, or not clear. Cases by hand."""
        sites = lambda delta, positions: effective_models._sites_of_bond((delta, 1.0), np.array(delta), np.array(positions), 1.0, tuple(range(len(positions))))  # noqa: E731
        self.assertEqual(sites([2.0], [[0.0], [1.0]]), (1, 0))
        self.assertEqual(sites([-2.0], [[0.0], [1.0]]), (0, 1))
        self.assertEqual(sites([1.001], [[0.0], [1.0]]), (1, 0))  # definition: a vector as long as the cluster joins its two ends
        self.assertIsNone(sites([1.0], [[0.0], [1.0]]))  # the images overlap
        self.assertIsNone(sites([0.0, 2.0], [[0.0, 0.0], [1.0, 0.0]]))
        for delta, positions in (
            ([2.0, 0.0], [[0.0, 0.0], [1.0, 0.01]]),  # not in one line
            ([2.0, 0.01], [[0.0, 0.0], [1.0, 0.0]]),  # not along it
            ([0.01, 2.0], [[0.0, 0.0], [1.0, 0.0]]),  # not across it
        ):
            with self.subTest(delta=delta), self.assertRaisesRegex(ValueError, "Ambiguous"):
                sites(delta, positions)
        for other, same in (([[1.0]], True), ([1.0], True), ([[1.0, 0.0]], True), ([[1.0 + 1.0e-9]], True), ([[1.001]], False), ([[1.0, 0.001]], False)):
            self.assertEqual(effective_models._same_points(other, [[1.0]]), same)


    def test_inputs_without_effect(self):
        """
        With an exchange between moments, a g tensor acts only on a run of spins. An array has no sites that a bond could name. Both are told,
        and a bond with another number of entries is refused.
        """
        pair = SpinModelSpec("heisenberg_xyz_chain", n_sites=2, J=1.0)
        moments, spins = (
            eq.exact_lehmann_dynamical_spin_correlations(pair, [10.0], q_vectors=[[0.0], [1.0]], omegas_meV=[0.0, 1.0], observable=x)
            for x in ("magnetic_moment", "spin")
        )
        thermal, array = eq.run_ftlm_thermodynamics(pair, [10.0]), np.diag([0.1, 0.2, 0.3])[None]
        at = {"q_vectors": [[0.0], [1.0]]}
        plain, wrong = [([2.0], 0.1), ([-2.0], 0.1)], "A bond is"
        for name, source, options in (
            ("run of moments", moments, {}),
            ("run of spins", spins, {}),
            ("thermal result", thermal, at),
            ("array", array, {"temperatures_K": [10.0], **at}),
        ):
            couple = lambda bonds, source=source, options=options, **more: eq.cluster_perturbation_susceptibility(source, bonds, **options, **more)  # noqa: E731
            for mode in ("spin", "moment"):
                with self.subTest(name, exchange_acts_on=mode):
                    one, other = (couple(plain, exchange_acts_on=mode, g_tensor=g) for g in (2.0, 2.6))
                    acts = bool(np.max(np.abs(one.chi_cpt_emu_per_mol[..., 2, 2] / other.chi_cpt_emu_per_mol[..., 2, 2] - 1.0)) > 1.0e-3)
                    self.assertEqual(acts, mode == "spin" or name == "run of spins")
                    for result in (one, other):
                        self.assertEqual(sum("g_tensor is not used" in text for text in result.warnings), int(not acts))
                    self.assertFalse(any("g_tensor is not used" in text for text in couple(plain, exchange_acts_on=mode).warnings))
            with self.subTest(name):
                for bond in (([2.0], 0.1, 1), ([2.0], 0.1, 1, 0, 0), ([2.0],)):
                    self.assertRaisesRegex(ValueError, wrong, couple, [bond])
                if name.startswith("run"):
                    self.assertRaisesRegex(ValueError, "has the sites 0 to 1", couple, [([2.0], 0.1, 3, 0)])
        for given, sites, told in (({}, (1, 0), 2), ({}, (0, 0), 0), ({"cluster_num_sites": 2}, (1, 0), 1), ({"cluster_num_sites": 2}, (0, 0), 1)):
            with self.subTest(given=given, sites=sites):
                found = eq.cluster_perturbation_susceptibility(array, [([2.0], 0.1, *sites)], temperatures_K=[10.0], **at, **given).warnings
                self.assertEqual(sum("sites named in the bonds are not used" in x for x in found) + sum("give cluster_num_sites" in x for x in found), told)


class TestRandomStatesAtHighTemperature(unittest.TestCase):
    """chi'' and every response are a part w / T of the correlations. Runs with random states: the noise may not become larger than they are."""

    RING = SpinModelSpec("heisenberg_xyz_chain", n_sites=6, J=1.0, boundary="periodic")
    OPTIONS = {"q_vectors": [[math.pi], [math.pi / 3.0]], "omegas_meV": np.linspace(-4.0, 4.0, 81)}

    @staticmethod
    def distance(found, exact):
        """Largest difference at each wave vector, as a part of the largest value there."""
        return np.max(np.abs(found - exact), axis=(0, 1, 2, 4)) / np.max(np.abs(exact), axis=(0, 1, 2, 4))

    @staticmethod
    def spectra(run, pair):
        """S and chi'' of the correlations `pair` at q and -q, at the times, wave vectors and frequencies of the run."""
        return thermo_dynamics._wightman_tensor_time_to_frequency_spectra(
            wightman_tensor_qt=pair[0], wightman_tensor_neg_qt=pair[1], times_meV_inv=run.times_meV_inv, temperatures_K=run.temperatures_K,
            omegas_meV=run.omegas_meV, q_vectors=run.q_vectors, eta_meV=run.eta_broadening_meV, vv_tensor_emu_per_mol=np.zeros((3, 3)),
        )[:2]  # fmt: skip

    def test_detailed_balance_from_the_mean(self):
        """
        The mean of <A(t) B> and <B A(t)> and the fluctuation-dissipation theorem, on exact correlations, with and without a made-up noise
        whose lines lie among those of the ring. Against the spectra of the exact correlations.
        """
        rng = np.random.default_rng(1)
        for t in (0.5, 1.0, 3.0, 30.0):
            run, _ = solve("exact", self.RING, t / KB, **self.OPTIONS)
            times = {"times_meV_inv": run.times_meV_inv, "temperatures_K": run.temperatures_K}
            exact = (run.wightman_tensor_qt, run._wightman_tensor_neg_qt)
            balanced = lambda pair: thermo_dynamics._with_detailed_balance(*pair, *times.values())  # noqa: E731
            noise = []
            for x in exact:
                lines, weights = rng.uniform(-3.0, 3.0, size=(3, 3, 2, 20, 1)), rng.normal(size=(3, 3, 2, 20, 2)) @ [1.0, 1.0j]
                waves = np.einsum("abqk,abqkt->abqt", weights, np.exp(-1j * lines * run.times_meV_inv))
                noise.append(0.03 * np.max(np.abs(x)) * waves[None] / math.sqrt(20.0))
            noisy = tuple(x + y for x, y in zip(exact, noise))
            spectra = lambda pair: self.spectra(run, pair)  # noqa: E731
            s, chi = spectra(exact)
            with self.subTest(t=t):
                if t * run.times_meV_inv[-1] <= 5.0:
                    for a, b in zip(balanced(noisy), noisy):
                        np.testing.assert_array_equal(a, b)
                    continue
                for values, own, limit in zip(spectra(balanced(exact)), (s, chi), (0.005, 0.012)):
                    self.assertLess(np.max(self.distance(values, own)), limit)
                (s_before, chi_before), (s_after, chi_after) = (
                    [self.distance(*x) for x in zip(spectra(pair), (s, chi))] for pair in (noisy, balanced(noisy))
                )  # fmt: skip
                self.assertLess(np.max(s_after / s_before), 1.3)
                # chi'' = S (1 - exp(-w / T)) / 2 gives the noise at 3 meV, the largest frequency of its lines, three times the weight of that at 1 meV.
                self.assertLess(np.max(chi_after / s_before), 4.0)
                self.assertGreater(np.min(chi_before / chi_after), 0.5 * t)

    def test_detailed_balance_without_inversion(self):
        """
        A chain in which q and -q differ: a DM exchange and a field. Exact correlations stay what they are: the spectra, and the times up to
        the last one, from which the coupled clusters are computed.
        """
        bond = np.diag([1.0, 0.8, 1.3]) + 0.4 * np.array([[0.0, 1.0, -0.5], [-1.0, 0.0, 0.3], [0.5, -0.3, 0.0]])
        bonds = [(0, 1, bond), (1, 2, bond), (2, 3, 0.6 * bond)]
        spec = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=bonds, B_cubic=(0.3, 0.0, 0.5), site_positions=[[float(i)] for i in range(4)])
        for t in (1.0, 3.0, 10.0):
            run, _ = solve("exact", spec, t / KB, q_vectors=[[0.8], [2.0]], omegas_meV=np.linspace(-6.0, 6.0, 121))
            exact, times = (run.wightman_tensor_qt, run._wightman_tensor_neg_qt), run.times_meV_inv
            found = thermo_dynamics._with_detailed_balance(*exact, times, run.temperatures_K)
            s, chi = self.spectra(run, exact)[0], self.spectra(run, exact)[1]
            with self.subTest(t=t):
                for values, own, limit in zip((*self.spectra(run, found), *found), (s, chi, *exact), (1.0e-3, 2.0e-3, 0.05, 0.05)):
                    self.assertLess(np.max(np.abs(values - own)), limit * np.max(np.abs(own)))
                self.assertGreater(np.max(np.abs(exact[0] - np.conj(exact[1]))), 0.05 * np.max(np.abs(exact[0])))  # negative control

    @unittest.skipUnless(HAS_CPP, "a minute without the C++ extension; the relation itself is Python code, see the test above")
    def test_runs_with_random_states(self):
        """
        Ring of six spins with the default samples against the levels: S, chi'' and S of coupled rings are as good at T = 30 J as at T = J. The
        error of chi'' was 1.1 and 3.3 times its largest value at T = 10 J and 30 J.
        """
        for t in (1.0, 10.0, 30.0):
            exact, _ = solve("exact", self.RING, t / KB, **self.OPTIONS)
            first = eq.cluster_perturbation_susceptibility(exact, [([0.0], -1.0)], strict=False).stoner_max_eigenvalue_vs_T[0]
            bonds = [([0.0], -0.7 / first)]  # 0.7 of the coupling that orders the rings
            coupled = eq.cluster_perturbation_susceptibility(exact, bonds).sqw_cpt_tensor_muB2_per_meV
            rows, balance = [], []
            for seed in range(3):
                run, _ = solve("tpq", self.RING, t / KB, seed=seed, **self.OPTIONS)
                found = eq.cluster_perturbation_susceptibility(run, bonds, strict=False)
                pairs = ((run.sqw_tensor, exact.sqw_tensor), (run.chi_imag_tensor, exact.chi_imag_tensor), (found.sqw_cpt_tensor_muB2_per_meV, coupled))
                rows.append([self.distance(*pair) for pair in pairs])
                balance.append(run.detailed_balance_max_rel_error)
            with self.subTest(t=t):
                spectrum, dissipation, dressed = np.median(rows, axis=0)
                # About three times the statistical error sqrt(6 / (16 samples * 64 states)) of each value, which is larger at T = J; the dressed
                # spectrum has 1 / (1 - 0.7) times that of chi_0 near w = 0.
                self.assertLess(np.max(spectrum), 0.3)
                self.assertLess(np.max(dissipation), 0.3)
                self.assertLess(np.max(dressed), 0.9)
                # The result still says how well the samples themselves keep detailed balance.
                self.assertGreater(min(balance), 0.01)
