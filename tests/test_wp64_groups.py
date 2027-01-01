"""Regression tests for WP64: tensor networks of lattices in groups that exchange no particles.

A chain cut by removed sites, layers or sites without hopping between them: each group keeps its number of electrons
(bosons, S^z), and the sweeps keep the distribution of the start state. The solvers stopped in the lowest state of a wrong
distribution, which has no variance, and called it "high".

The models here are cases of a random survey that stopped in an excited state (`# calibrated:` chosen for that; the
energies are not taken from the package). References: closed forms and the matrices of `exact_reference`.
"""

from __future__ import annotations

import itertools
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402

from equipoise import SpinModelSpec, run_experiment  # noqa: E402
from equipoise.lab import _classify_variational_eigenstate_quality, scan_parameter  # noqa: E402
from equipoise.lattice_graph_components import connected_groups, links_between_groups, with_sites  # noqa: E402

TOL = 1e-6  # relative to the energy, or to the unit of the couplings


def lowest(terms, sites, n_up, n_down, double=True):
    """The lowest energy of `n_up + n_down` electrons; mode `2 i + s`. Without `double`, no site holds two electrons."""
    keep = lambda b: sum(b[::2]) == n_up and sum(b[1::2]) == n_down and (double or all(u + d < 2 for u, d in zip(b[::2], b[1::2])))  # noqa: E731
    return float(ref.FockModel(2 * sites, terms, keep).eigh()[0][0])


def hops(bonds, t):
    return [x for i, j in bonds for s in (0, 1) for x in ref.hop(2 * i + s, 2 * j + s, -t)]


def repulsion(sites, u):
    return [(u, ref.number(2 * i) + ref.number(2 * i + 1)) for i in sites]


def levels(sites, energy):
    return [(energy, ref.number(2 * i + s)) for i in sites for s in (0, 1)]


def exchange(bonds):
    """`J (S.S - n n / 4)`"""
    pair = lambda i: (2 * i, 2 * i + 1)  # noqa: E731
    return [x for i, j, v in bonds for x in [*ref.exchange(pair(i), pair(j), v), *ref.density_density(pair(i), pair(j), -v / 4)]]


def dimer(u, potential):
    """The lowest energies of two sites with t = 1 for each `(n_up, n_down)`, closed form."""
    pair = u / 2 - math.hypot(u / 2, 2.0)
    kinetic = {(0, 0): 0.0, (1, 0): -1.0, (1, 1): pair, (2, 0): 0.0, (2, 1): u - 1.0, (2, 2): 2 * u}
    return {k: e + sum(k) * potential for a, e in kinetic.items() for k in (a, a[::-1])}


def two_dimers(u, potentials, n_up, n_down):
    a, b = (dimer(u, v) for v in potentials)
    return min(e + b[n_up - k[0], n_down - k[1]] for k, e in a.items() if (n_up - k[0], n_down - k[1]) in b)


def cases():
    """`(name, inputs, exact energy)`"""
    open_ = dict(bc_x="open", bc_y="open")
    yield "t-J chain in three pieces, one spin direction", dict(  # closed form: the levels 0, 0, 0 and -sqrt(2) t of free electrons
        family="tj_lattice", l1=7, l2=1, t=1.0, J=1.579, n_up=4, n_down=0, vacancy_sites=(1, 3), **open_
    ), -math.sqrt(2.0)
    pieces = [(0, 1), (2, 3), (3, 4)]  # of the five sites that are left
    yield "t-J chain in two pieces", dict(
        family="tj_lattice", l1=7, l2=1, t=1.0, J=0.193, n_up=2, n_down=2, vacancy_sites=(2, 3), **open_
    ), lowest(hops(pieces, 1.0) + exchange([(i, j, 0.193) for i, j in pieces]), 5, 2, 2, double=False)
    yield "t-J layers", dict(
        family="tj_lattice", l1=2, l2=1, n_layers=3, t=1.0, t_perp=0.0, J_perp=0.0, J=0.626, n_up=2, n_down=0, layer_potentials=(-0.046, -0.228, 0.228), **open_
    ), -1.046 - 1.228  # one electron in each of the two lower layers
    bonds = [(0, 1, 1.623), (1, 2, 0.256), (2, 3, -0.754), (4, 5, 1.78), (5, 6, 0.867), (6, 7, -0.65)]
    spins = ref.SpinCluster(8, [(i, j, v * np.eye(3)) for i, j, v in bonds])
    yield "t-J chain without holes, exchange in two pieces", dict(
        family="tj_lattice", n_sites=8, custom_hoppings=[(i, i + 1, 1.0) for i in range(7)], custom_bonds=bonds, n_up=1, n_down=7
    ), float(spins.sz_sector_energies()[-6][0]) - sum(v for *_, v in bonds) / 4
    for u, potentials, up, down in ((1.156, (0.161, 0.372), 1, 3), (-3.195, (0.295, 0.44), 1, 2), (7.008, (0.247, 0.553), 1, 0)):
        yield f"Hubbard layers, U = {u}", dict(
            family="multilayer_hubbard_2d", l1=2, l2=1, n_layers=2, t=1.0, t_perp=0.0, U=u, n_up=up, n_down=down, layer_potentials=potentials, **open_
        ), two_dimers(u, potentials, up, down)
    e = min(  # electrons that do not move: every arrangement
        3.846 * sum(u * d for u, d in zip(up, dn)) + sum(v * (up[i] + dn[i]) * (up[i + r] + dn[i + r]) for r, v in ((1, 2.748), (2, -1.164)) for i in range(6 - r))
        for up, dn in itertools.product(itertools.product((0, 1), repeat=6), repeat=2) if sum(up) == 1 and sum(dn) == 3
    )
    yield "Hubbard chain without hopping", dict(family="hubbard_1d", n_sites=6, t=0.0, U=3.846, V=2.748, V_prime=-1.164, n_up=1, n_down=3, bc_x="open"), e
    cells = [(0, 1), (2, 3), (4, 5)]  # c and f orbital of each cell
    yield "Anderson lattice without hopping between the cells", dict(
        family="periodic_anderson_1d", n_sites=3, t=0.0, V_hyb=1.63, U=5.157, eps_f=-0.858, n_up=1, n_down=5, bc_x="open"
    ), lowest(hops(cells, 1.63) + repulsion((1, 3, 5), 5.157) + levels((1, 3, 5), -0.858), 6, 1, 5)
    yield "Anderson lattice without hybridization", dict(  # the f level lies above the Fermi level: closed form
        family="periodic_anderson_1d", n_sites=2, t=1.0, V_hyb=0.0, U=5.719, eps_f=0.513, n_up=3, n_down=1, bc_x="open"
    ), -2.0 + 2 * 0.513
    yield "impurity whose bath has no hopping", dict(
        family="anderson_impurity_1d", n_sites=5, t=0.0, V_hyb=1.232, U=2.751, eps_f=-0.009, U_bath=-0.72, n_up=1, n_down=2, bc_x="open"
    ), lowest(hops([(0, 1)], 1.232) + repulsion((0,), 2.751) + repulsion((1, 2, 3, 4), -0.72) + levels((0,), -0.009), 5, 1, 2)
    yield "Kondo lattice without hopping", dict(  # closed form: both electrons on one site, the local spins in a singlet
        family="kondo_lattice_1d", n_sites=2, t=0.0, J_K=1.187, J_H=1.895, U_c=-1.95, n_elec=2, bc_x="open"
    ), -1.95 - 0.75 * 1.895
    e = min(sum(2.35 * n * (n - 1) for n in occ) - 0.276 * sum(a * b for a, b in zip(occ, occ[1:])) for occ in itertools.product(range(3), repeat=6) if sum(occ) == 10)
    yield "bosons without hopping", dict(family="bose_hubbard_1d", n_sites=6, t=0.0, U=4.7, V=-0.276, n_max=2, n_bosons=10, bc_x="open"), e
    chain = ref.SpinCluster(7, [(i, i + 1, -np.eye(3)) for i in range(6)], two_s=2, onsite=[(i, np.diag([-0.5, 0.0, -0.5])) for i in range(7)], vacancies=(1, 2))
    yield "spin-1 chain in two pieces", dict(
        family="spin1_haldane_chain", n_sites=7, J=-1.0, D_aniso=-0.5, sz_target=3, bc_x="open", vacancy_sites=(1, 2)
    ), float(chain.sz_sector_energies()[6][0])
    chain = ref.SpinCluster(8, [(i, i + 1, -0.27 * np.eye(3)) for i in range(7)], two_s=2, onsite=[(i, np.diag([-0.103, 0.0, -0.103])) for i in range(8)], vacancies=(3,))
    yield "spin-1 chain in two pieces that needs a strong extra exchange", dict(  # calibrated: with the weakest one alone, the run ends at -1.867
        family="spin1_haldane_chain", n_sites=8, J=-0.27, D_aniso=-0.103, sz_target=2, bc_x="open", vacancy_sites=(3,)
    ), float(chain.sz_sector_energies()[4][0])
    pieces = [(0, 1), (1, 2), (2, 3)]  # and one site alone
    yield "Hubbard chain in two pieces", dict(
        family="hubbard_1d", n_sites=6, t=1.0, U=6.604, V=-0.998, n_up=1, n_down=1, vacancy_sites=(4,), bc_x="open"
    ), lowest(hops(pieces, 1.0) + repulsion(range(5), 6.604) + [x for i, j in pieces for x in ref.density_density((2 * i, 2 * i + 1), (2 * j, 2 * j + 1), -0.998)], 5, 1, 1)


class TestGroupsThatExchangeNoParticles(unittest.TestCase):
    def test_ground_state_energies(self):
        for name, inputs, exact in cases():
            spec = SpinModelSpec(**inputs)
            for solver in ("ed", "mps") if spec.is_tj_lattice or spec.is_spin1 or spec.is_bosonic else ("ed", "mps", "camps"):
                with self.subTest(name, solver=solver):
                    result = run_experiment(spec, solver=solver, compute_gap=False)
                    self.assertLessEqual(abs(result["observables"]["energy"] - exact), TOL * max(1.0, abs(exact)))
                    # The fully polarized state lies below that of the S^z asked for in the one chain: 5 J + 7 D = -2.071 against -1.968.
                    words = "wrong_sector_ground_state_missed" if "strong extra exchange" in name else ("exact", "high")
                    self.assertTrue(result["certificate"]["eigenstate_quality"].startswith(words), result["certificate"]["eigenstate_quality"])

    def test_scan_through_a_point_without_hopping_between_the_layers(self):
        spec = SpinModelSpec(
            family="multilayer_hubbard_2d", l1=2, l2=1, n_layers=2, t=1.0, t_perp=0.3, U=1.156, n_up=1, n_down=3, layer_potentials=(0.161, 0.372), bc_x="open", bc_y="open"
        )
        bonds, layers = [(0, 2), (1, 3)], [x for k, v in enumerate((0.161, 0.372)) for x in levels((k, k + 2), v)]
        values = [0.0, 0.3]
        got = [p["runs"]["mps"]["observables"]["energy"] for p in scan_parameter(spec, "t_perp", values, solvers=("mps",))["points"]]
        for t_perp, energy in zip(values, got):
            exact = lowest(hops(bonds, 1.0) + hops([(0, 1), (2, 3)], t_perp) + repulsion(range(4), 1.156) + layers, 4, 1, 3)
            self.assertLessEqual(abs(energy - exact), TOL * max(1.0, abs(exact)), t_perp)

    def test_label_of_another_distribution(self):
        """An exact state of a wrong distribution: no variance, and yet not the ground state."""
        found = lambda energy: dict(energy=energy, energy_variance=0.0)  # noqa: E731
        layers = SpinModelSpec(
            family="tj_lattice", l1=2, l2=1, n_layers=3, t=1.0, t_perp=0.0, J_perp=0.0, J=0.626, n_up=2, n_down=0, layer_potentials=(-0.046, -0.228, 0.228), bc_x="open", bc_y="open"
        )
        for energy, label in ((-1.046 - 1.228, "high"), (-1.228 - 0.772, "metastable_excited_eigenstate")):  # layers 0 and 1, layers 1 and 2
            self.assertTrue(_classify_variational_eigenstate_quality(layers, "mps", found(energy), 0.0).startswith(label), label)
        connected = SpinModelSpec(family="hubbard_1d", n_sites=16, U=4.0, bc_x="open")
        for spec, label in ((connected, "high"), (SpinModelSpec(family="hubbard_1d", n_sites=16, U=4.0, bc_x="open", vacancy_sites=(5,)), "eigenstate_unverified_global_ground"),
                            (SpinModelSpec(family="spin1_haldane_chain", n_sites=16, J=1.0, bc_x="open", vacancy_sites=(5,)), "eigenstate_unverified_global_ground")):  # fmt: skip
            self.assertTrue(_classify_variational_eigenstate_quality(spec, "mps", found(-7.0), 0.0).startswith(label), label)


class TestLabelOfASector(unittest.TestCase):
    """The label says whether a state is the lowest one with the electrons (or the S^z) of the run."""

    def test_lists_of_hoppings(self):
        """Compared with the lowest level of all numbers of electrons, nearly every correct state was called an excited one."""
        bonds, potentials = [(0, 1, 1.0), (1, 2, 0.7), (2, 3, 1.3), (1, 3, 0.4)], [-0.9, 0.2, -0.4, 0.5]
        for spinful, electrons in ((False, (1, 2, 3)), (True, (1, 3, 6))):
            for n in electrons:
                modes = lambda i: (2 * i, 2 * i + 1) if spinful else (i,)  # noqa: B023, E731
                terms = [x for i, j, t in bonds for a, b in zip(modes(i), modes(j)) for x in ref.hop(a, b, -t)]
                terms += [(v, ref.number(m)) for i, v in enumerate(potentials) for m in modes(i)]
                terms += repulsion(range(4), 2.5) if spinful else []
                keep = (lambda b: sum(b[::2]) == (n + 1) // 2 and sum(b[1::2]) == n // 2) if spinful else (lambda b: sum(b) == n)  # noqa: B023
                energies = ref.FockModel(4 * len(modes(0)), terms, keep).eigh()[0]
                every = ref.FockModel(4 * len(modes(0)), terms, lambda b: True).eigh()[0][0]
                number = dict(n_up=(n + 1) // 2, n_down=n // 2, U=2.5) if spinful else dict(n_elec=n)
                spec = SpinModelSpec("custom_fermion_lattice", n_sites=4, custom_hoppings=bonds, metadata={"spinful": spinful, "onsite_potentials": potentials}, **number)
                with self.subTest(spinful=spinful, electrons=n):
                    for solver in ("mps", "camps"):
                        result = run_experiment(spec, solver=solver, compute_gap=False)
                        self.assertLessEqual(abs(result["observables"]["energy"] - energies[0]), TOL * abs(energies[0]))
                        self.assertEqual(result["certificate"]["eigenstate_quality"].split(" ")[0], "high")
                    label = _classify_variational_eigenstate_quality(spec, "mps", dict(energy=float(energies[1]), energy_variance=0.0), 0.0)
                    self.assertTrue(label.startswith("metastable_excited_eigenstate"), label)  # negative control: an excited state of this sector
                if n == 1:
                    self.assertLess(every, energies[0] - 0.1)  # the comparison with this level was the error

    def test_lower_sector_of_a_spin_1_chain(self):
        """The lowest state with the S^z asked for, while another S^z holds a lower one: both solvers use the same words."""
        field = 1.5  # in units of J, above the gap: the ground state has S^z > 0
        chain = ref.SpinCluster(4, [(i, i + 1, np.eye(3)) for i in range(3)], fields=(0.0, 0.0, field), two_s=2)
        sectors = {m // 2: float(e[0]) for m, e in chain.sz_sector_energies().items()}
        lowest_sector = min(sectors, key=sectors.get)
        self.assertNotEqual(lowest_sector, 0)
        for target, label in ((0, "wrong_sector_ground_state_missed"), (lowest_sector, None)):
            spec = SpinModelSpec("spin1_haldane_chain", n_sites=4, J=1.0, hz=field, sz_target=target, bc_x="open")
            for solver, good in (("ed", "exact"), ("mps", "high")):
                with self.subTest(target=target, solver=solver):
                    result = run_experiment(spec, solver=solver, compute_gap=False)
                    self.assertAlmostEqual(result["observables"]["energy"], sectors[target], places=6)
                    self.assertEqual(result["certificate"]["eigenstate_quality"].split(" ")[0], label or good)


class TestHelpers(unittest.TestCase):
    def test_groups_and_links(self):
        groups = connected_groups(7, [(0, 1), (1, 2), (5, 4)], removed=(2,))
        self.assertEqual(groups, [[0, 1], [3], [4, 5], [6]])
        self.assertEqual(links_between_groups(groups), [(1, 3), (3, 4), (5, 6)])
        self.assertEqual(links_between_groups([[0, 2], [1, 3]]), [(0, 1), (1, 2), (2, 3)])  # two layers
        self.assertEqual(links_between_groups([[0, 1, 2]]), [])

    def test_removed_sites_put_back(self):
        rng = np.random.default_rng(3)
        tensors = [rng.normal(size=s) for s in ((1, 3, 2), (2, 3, 4), (4, 3, 1))]

        def amplitudes(state):
            out = np.ones((1, 1))
            for a in state:
                out = np.tensordot(out, a, 1).reshape(-1, a.shape[2])
            return out.reshape((3,) * len(state))

        whole = amplitudes(with_sites(tensors, (0, 2, 5), state=1))
        self.assertEqual(whole.shape, (3,) * 6)
        np.testing.assert_allclose(whole[1, :, 1, :, :, 1], amplitudes(tensors), rtol=0, atol=1e-14)
        self.assertAlmostEqual(float(np.abs(whole).sum()), float(np.abs(amplitudes(tensors)).sum()), delta=1e-12)  # and no other amplitude


if __name__ == "__main__":
    unittest.main()
