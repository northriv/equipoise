"""Regression tests for the WP64 findings about removed sites (`vacancy_sites`).

The energies of models with removed sites were right, but averages over sites and pairs, sums, signs, stated sizes and
limits counted the removed sites. The references here:

- self-consistency: a chain or lattice whose last sites are removed is the smaller lattice, and a ring without one site
  is an open chain, whichever site it is;
- the spin-1 correlations of a ring without one site from the matrices of `exact_reference` (no import from the package).

The random tests (`test_random_ed_fermion`, `test_random_ed_spin1_boson`, `test_random_ed_spin_dynamics`) compare models
with sites removed anywhere against independent matrices.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402
import peak_memory  # noqa: E402
import test_random_ed_tj as tj  # noqa: E402
from test_random_ed_spin_ground_state import exact_cluster, planar_lattice  # noqa: E402
from test_wp64_moments_and_inputs import quiet  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise import SolverRefusalError, SpinModelSpec, analyze_model, run_experiment, run_purification_thermodynamics  # noqa: E402
from equipoise.fermion import FermionicLatticeModel  # noqa: E402
from equipoise.impurity import SpinHalfXXZChain  # noqa: E402
from equipoise.lab import HAS_CPP, estimate_resources, select_solver  # noqa: E402
from equipoise.plateaus import simulate_plateau_nmr_spectrum  # noqa: E402
from equipoise.spin1 import Spin1HaldaneChain, run_spin1_mps  # noqa: E402
from equipoise.stm import JobStoppedError, Root, RunNode, Snapshot, scoped_solver_run  # noqa: E402
from equipoise.verification import assert_falsifiable  # noqa: E402

SEED = 64
TOL = 1e-6  # of the largest entry of a list, or of 1: energies of Lanczos vectors are far better, correlations are not

#: These say where something sits in the numbering, or how the calculation went. The entropy of half a chain is cut in
#: the middle of the numbering, which is another place when sites are removed at one end.
NOT_COMPARED = (
    "elapsed_s", "lanczos_iterations", "vacancy_sites", "string_order_window", "half_cut_entropy", "num_sites",
    "spt_entanglement_doublet_splitting", "entanglement_spectrum", "spt_entanglement_spectrum_sz1", "bc", "family",
    "active_site_indices",
)  # fmt: skip


def results(spec, solver="ed"):
    """Models with removed sites are always solved in Python; the C++ solvers of the others report other names as well."""
    return run_experiment(spec, solver=solver, compute_gap=True, use_cpp=False)


def flat(entries, prefix=""):
    """`{name: number, text or array}` of nested results."""
    out = {}
    for key, value in entries.items():
        if key in NOT_COMPARED:
            continue
        if isinstance(value, dict):
            out.update(flat(value, f"{prefix}{key}."))
        else:
            out[prefix + key] = np.asarray(value, dtype=float) if isinstance(value, (list, tuple)) and value else value
    return out


def differences(with_removed, smaller, removed, n):
    """Names of the results that differ. A list with one entry (or one per spin) for every site loses the removed ones."""
    a, b = flat(with_removed), flat(smaller)
    out = {}
    for key in sorted(set(a) | set(b)):
        x, y = a.get(key), b.get(key)
        if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
            if x.shape != y.shape and x.size % n == 0:
                x = np.delete(x.reshape(n, -1), removed, axis=0).reshape(-1, *x.shape[1:])
            same = x.shape == y.shape and np.allclose(x, y, rtol=0, atol=TOL * max(1.0, float(np.abs(y).max())), equal_nan=True)
        elif isinstance(x, float) and isinstance(y, float):
            same = abs(x - y) <= TOL * max(1.0, abs(y)) or (x != x and y != y)
        else:
            same = type(x) is type(y) and (x == y if not isinstance(x, np.ndarray) else x.shape == y.shape)
        if not same:
            out[key] = (x, y)
    return out


CHAIN = dict(J=1.0, D_aniso=0.2, hz=0.1)
#: (model, removed sites, the lattice that is left)
SMALLER = {
    "spin-1 chain, last site": (
        dict(family="spin1_haldane_chain", n_sites=6, **CHAIN), (5,), dict(family="spin1_haldane_chain", n_sites=5, **CHAIN)),
    "spin-1 chain, both ends": (
        dict(family="spin1_haldane_chain", n_sites=7, J=1.0, hx=0.2), (0, 6), dict(family="spin1_haldane_chain", n_sites=5, J=1.0, hx=0.2)),
    "Hubbard chain, first site": (
        dict(family="hubbard_1d", n_sites=5, U=6.0, n_up=2, n_down=1), (0,), dict(family="hubbard_1d", n_sites=4, U=6.0, n_up=2, n_down=1)),
    "Hubbard chain, last two": (
        dict(family="hubbard_1d", n_sites=6, U=4.0, t_prime=0.2, n_up=2, n_down=1), (4, 5),
        dict(family="hubbard_1d", n_sites=4, U=4.0, t_prime=0.2, n_up=2, n_down=1)),
    "Hubbard ladder, last rung": (
        dict(family="hubbard_2d", l1=4, l2=2, bc_y="open", U=6.0, n_up=2, n_down=1), (6, 7),
        dict(family="hubbard_2d", l1=3, l2=2, bc_y="open", U=6.0, n_up=2, n_down=1)),
    "t-V chain": (dict(family="tv_chain_1d", n_sites=6, V=1.5, n_elec=2), (0,), dict(family="tv_chain_1d", n_sites=5, V=1.5, n_elec=2)),
    "XYZ chain": (
        dict(family="heisenberg_xyz_chain", n_sites=6, Jx=1.0, Jy=0.8, Jz=1.2, hz=0.3), (0,),
        dict(family="heisenberg_xyz_chain", n_sites=5, Jx=1.0, Jy=0.8, Jz=1.2, hz=0.3)),
    "triangular lattice": (
        dict(family="triangular_2d", l1=3, l2=3, J=1.0, bc_y="open", hz=0.3), (6, 7, 8),
        dict(family="triangular_2d", l1=2, l2=3, J=1.0, bc_y="open", hz=0.3)),
    "list of bonds": (
        dict(family="custom_spin_lattice", n_sites=5, custom_bonds=[(i, i + 1, 1.0) for i in range(4)], hz=0.3), (4,),
        dict(family="custom_spin_lattice", n_sites=4, custom_bonds=[(i, i + 1, 1.0) for i in range(3)], hz=0.3)),
}  # fmt: skip


class TestSmallerLattice(unittest.TestCase):
    """Self-consistency: a lattice without its last sites is the smaller lattice, in every number of the results."""

    def test_results(self) -> None:
        for name, (long, removed, short) in SMALLER.items():
            a, b = results(SpinModelSpec(**long, vacancy_sites=removed)), results(SpinModelSpec(**short))
            n = long.get("n_sites") or long["l1"] * long["l2"]
            with self.subTest(model=name):
                self.assertEqual(differences(a["observables"], b["observables"], removed, n), {})

    def test_estimated_resources(self) -> None:
        """The size, the memory and the time of a run are those of the smaller lattice, and a removed site may be on a ring."""
        ring = {name.replace("chain", "ring"): (dict(long, bc_x="periodic"), gone, short) for name, (long, gone, short) in SMALLER.items() if gone in ((0,), (5,))}
        tj = {"t-J ladder": (dict(family="tj_lattice", l1=3, l2=2, J=0.5, bc_y="open", n_up=2, n_down=1), (4, 5), dict(family="tj_lattice", l1=2, l2=2, J=0.5, bc_y="open", n_up=2, n_down=1))}
        self.assertEqual(len(ring), 4)
        for name, (long, removed, short) in {**SMALLER, **ring, **tj}.items():
            for solver in ("ed", "mps", "auto") if "t-J" in name or "spin-1" in name else ("ed", "mps", "camps", "auto"):
                got, want = (estimate_resources(s, solver=solver) for s in (SpinModelSpec(**long, vacancy_sites=removed), SpinModelSpec(**short)))
                with self.subTest(model=name, solver=solver):
                    self.assertEqual({k: v for k, v in got.items() if k != "reason"}, {k: v for k, v in want.items() if k != "reason"})

    def test_the_comparison_sees_removed_sites_that_count(self) -> None:
        """Negative control: the averages of the first version, in which pairs with a removed site counted as zeros."""
        long, removed, short = SMALLER["Hubbard chain, first site"]
        a, b = (results(SpinModelSpec(**m))["observables"] for m in (dict(long, vacancy_sites=removed), short))
        counted = dict(a, spin_dot_corr=[v * (4 - r) / (5 - r) for r, v in enumerate(a["spin_dot_corr"])])
        self.assertEqual(list(differences(counted, b, removed, 5)), ["spin_dot_corr"])


def spin1_chain(m, *, j=1.0, beta=0.0, d=0.0, field=(0.0, 0.0, 0.0)):
    """Open chain of `m` spins 1: exact matrices, no import from the package."""
    bonds, sz = [(k, k + 1) for k in range(m - 1)], ref.spin_matrices(2)[2]
    return ref.SpinCluster(
        m, [(a, b, j * np.eye(3)) for a, b in bonds], field, two_s=2,
        biquadratic=[(a, b, j * beta) for a, b in bonds], onsite=[(k, d * sz @ sz) for k in range(m)],
    )  # fmt: skip


def spin1_correlations(cluster, state, margin=0, pairs=None):
    """
    Averages over the pairs at the distances 1, 2, ... along an open chain, or over `pairs`: S.S, S^z S^z and the string
    order. Pairs with one of the `margin` sites at each end count only where there is no other pair.
    """
    n, sz = cluster.n, ref.spin_matrices(2)[2]
    flip = np.diag([-1.0, 1.0, -1.0])  # exp(i pi S^z)

    def mean(op):
        return float(np.real(np.vdot(state, op @ state)))

    on = {(i, a): cluster.spin(i, a) @ state for i in range(n) for a in range(3)}
    dot, zz, string = [], [], []
    lists = [pairs] if pairs else [[(i, i + r) for i in range(margin, n - margin - r)] or [(i, i + r) for i in range(n - r)] for r in range(1, n)]
    for pairs in lists:
        dot.append(np.mean([sum(np.vdot(on[i, a], on[j, a]).real for a in range(3)) for i, j in pairs]))
        zz.append(np.mean([mean(cluster.embed({i: sz, j: sz})) for i, j in pairs]))
        ops = [{i: -sz, j: sz, **{k: flip for k in range(i + 1, j)}} for i, j in pairs]
        string.append(np.mean([mean(cluster.embed(o)) for o in ops]))
    return np.array(dot), np.array(zz), np.array(string)


class TestRingWithoutOneSite(unittest.TestCase):
    def test_spin_one_correlations(self) -> None:
        """Every site of a ring of five may be removed: the same open chain of four spins is left."""
        for label, given, field in (("S^z = 0", dict(sz_target=0), (0, 0, 0)), ("field along x", dict(hx=0.3), (0.3, 0, 0))):
            chain = spin1_chain(4, d=0.2, field=field)
            e, v = chain.eigh()
            self.assertGreater(e[1] - e[0], 0.05)  # one ground state: its correlations are unique
            want = spin1_correlations(chain, v[:, 0])
            for removed in range(5):
                spec = SpinModelSpec("spin1_haldane_chain", n_sites=5, bc_x="periodic", J=1.0, D_aniso=0.2, vacancy_sites=(removed,), **given)
                for solver in ("ed", "mps") if removed in (0, 2) else ("ed",):
                    obs = results(spec, solver)["observables"]
                    tol = 1e-6 if solver == "ed" else 2e-4
                    with self.subTest(case=label, removed=removed, solver=solver):
                        self.assertEqual(obs["distances"], [1, 2, 3])
                        for key, exact in zip(("spin_dot_corr", "spin_zz_corr", "string_order_corr"), want):
                            np.testing.assert_allclose(obs[key], exact, rtol=0, atol=tol * np.abs(exact).max(), err_msg=key)
                        # The string between the two ends of the chain that is left.
                        self.assertAlmostEqual(obs["string_order_bulk"], want[2][-1], delta=tol)
                        self.assertAlmostEqual(obs["staggered_zz_bulk"], -want[1][-1], delta=tol)
        # Negative control: pairs over the gap at their distance around the ring, as an average over the numbering has them.
        dot = want[0]
        over_gap = [dot[0], 0.5 * (dot[1] + dot[2])]
        assert_falsifiable(
            lambda got: np.allclose(got, dot[:2], rtol=0, atol=1e-6 * np.abs(dot).max()), dot[:2], over_gap, what="pairs over the gap"
        )

    def test_phase_does_not_depend_on_the_place(self) -> None:
        """Self-consistency: a ring of six in S^z = 1 without one site is one open chain, with one string order."""
        chain = results(SpinModelSpec("spin1_haldane_chain", n_sites=5, J=1.0, D_aniso=0.2, sz_target=1))["observables"]
        for removed in range(6):
            spec = SpinModelSpec("spin1_haldane_chain", n_sites=6, bc_x="periodic", J=1.0, D_aniso=0.2, sz_target=1, vacancy_sites=(removed,))
            obs = results(spec)["observables"]
            with self.subTest(removed=removed):
                self.assertEqual(obs["phase_diagnosis"], chain["phase_diagnosis"])
                for key in ("string_order_bulk", "staggered_zz_bulk", "edge_spin_left", "edge_spin_right"):
                    self.assertAlmostEqual(obs[key], chain[key], delta=TOL, msg=key)
                np.testing.assert_allclose(obs["string_order_corr"], chain["string_order_corr"], rtol=0, atol=TOL)

    def test_distances_without_a_pair(self) -> None:
        """Sites 0, 2 and 4 are left: there is no pair at the distances 1 and 3. Nothing couples them."""
        obs = results(SpinModelSpec("spin1_haldane_chain", n_sites=5, J=1.0, D_aniso=0.2, sz_target=3, vacancy_sites=(1, 3)))["observables"]
        self.assertEqual(obs["distances"], [2, 4])
        # analytic: every spin is in m = 1, and the sign of the staggered order is (-1)^r for the distance r.
        np.testing.assert_allclose(obs["spin_dot_corr"], [1.0, 1.0], atol=1e-9)
        np.testing.assert_allclose(obs["staggered_zz_corr"], [1.0, 1.0], atol=1e-9)
        self.assertEqual([len(obs[k]) for k in ("spin_zz_corr", "staggered_zz_corr", "string_order_corr")], [2, 2, 2])

    def test_electrons(self) -> None:
        """Self-consistency: the averages do not depend on which site of the ring is removed; every list has its distances."""
        of = {"density_distances": ("density_corr_conn", "spin_dot_corr", "spin_zz_corr"), "pair_distances": ("pair_swave_conn", "pair_swave_raw"),
              "bond_pair_distances": ("pair_bond_singlet_conn", "pair_triplet_pwave_conn")}  # fmt: skip
        runs = [
            results(SpinModelSpec("hubbard_1d", n_sites=6, bc_x="periodic", U=5.0, t_prime=0.3, n_up=2, n_down=1, vacancy_sites=(i,)))["observables"]
            for i in (0, 2, 5)
        ]
        for obs in runs:
            for distances, lists in of.items():
                self.assertEqual({len(obs[k]) for k in lists}, {len(obs[distances])})
            for key in (*sum(of.values(), ()), "block_s2_profile"):
                np.testing.assert_allclose(obs[key], runs[0][key], rtol=0, atol=TOL, err_msg=key)
            for key in ("double_occupancy", "energy_per_site", "pair_swave_conn_nonlocal_sum", "pair_triplet_pwave_conn_nonlocal_sum"):
                self.assertAlmostEqual(obs[key], runs[0][key], delta=TOL, msg=key)

    def test_xxz_chain(self) -> None:
        """Self-consistency: the object `SpinHalfXXZChain` gives the energy per spin and the correlations of the open chain."""
        want = SpinHalfXXZChain(n_sites=5, bc="open", J=1.0, delta=0.7, sz_twice_target=1).exact_sector_ed()
        for removed in range(6):
            got = SpinHalfXXZChain(n_sites=6, bc="periodic", J=1.0, delta=0.7, sz_twice_target=1, vacancy_sites=(removed,)).exact_sector_ed()
            with self.subTest(removed=removed):
                self.assertAlmostEqual(got["energy_per_spin"], want["energy_per_spin"], delta=1e-9)
                self.assertEqual(got["distances"], want["distances"])
                np.testing.assert_allclose(got["spin_dot_corr"], want["spin_dot_corr"], atol=TOL)

    def test_xxz_chain_in_pieces(self) -> None:
        """With a gap in the chain that is left the distances are those of the lattice: no pair at the distance of a removed site."""
        bonds = [(i, i + 1, np.diag([1.0, 1.0, 0.7])) for i in range(5)] + [(5, 0, np.diag([1.0, 1.0, 0.7]))]
        for bc, gone, first, distances in (("open", (2,), 0, [1, 3, 4, 5]), ("open", (0, 3), 1, [1, 3, 4]), ("periodic", (1, 4), 2, [1, 3, 4])):
            with self.subTest(bc=bc, gone=gone):
                left = [i for i in range(6) if i not in gone]
                cluster = ref.SpinCluster(6, bonds if bc == "periodic" else bonds[:5], fields=(0.0, 0.0, 0.1), vacancies=gone)
                e, v = cluster.eigh()
                two_sz = [round(2.0 * np.real(np.vdot(v[:, k], sum(cluster.spin(i, 2) for i in range(len(left))) @ v[:, k]))) for k in range(cluster.dim)]
                psi = v[:, two_sz.index(len(left) % 2)]
                got = SpinHalfXXZChain(n_sites=6, bc=bc, J=1.0, delta=0.7, sz_twice_target=len(left) % 2, vacancy_sites=gone).exact_sector_ed()
                self.assertEqual(got["distances"], distances)
                at = {site: k for k, site in enumerate(left)}
                want = [sum(np.real(np.vdot(psi, cluster.spin(at[first], a) @ cluster.spin(at[(first + r) % 6], a) @ psi)) for a in range(3)) for r in distances]
                np.testing.assert_allclose(got["spin_dot_corr"], want, atol=1e-8)


def pieces_left(n, periodic, gone):
    """The sites that are left, in groups of neighbours along the chain."""
    start, out = gone[0] + 1 if periodic else 0, [[]]
    for i in ((start + k) % n for k in range(n)):
        if i in gone:
            out.append([])
        else:
            out[-1].append(i)
    return [piece for piece in out if piece]


def first_level(energies):
    """Distance of the first level above the ground energy; `None` if there is none."""
    above = energies[energies > energies.min() + 1e-6 * max(1.0, abs(energies.min()))]
    return float(above.min() - energies.min()) if above.size else None


class TestSpinOneChainsInPieces(unittest.TestCase):
    """Removed sites inside cut the chain. Exact matrices of the pieces (no import from the package)."""

    def test_gap(self) -> None:
        """A level of the whole is a sum of levels of the pieces: the gap is the smallest first excitation of the pieces."""
        rng = np.random.default_rng(SEED)
        seen = set()
        for k in range(20):
            n, periodic = int(rng.integers(4, 7)), bool(k % 2)
            gone = tuple(sorted(int(x) for x in rng.choice(n, int(rng.integers(1, n)), replace=False)))
            j, beta, d = (1.0, -1.0, 0.7)[k % 3], (0.0, 0.25)[k % 2], (0.0, 0.0, 0.4, -0.3)[k % 4]
            hz = 0.37 if k % 4 == 3 else 0.0
            pieces = pieces_left(n, periodic, gone)
            sectors = [spin1_chain(len(p), j=j, beta=beta, d=d, field=(0, 0, hz)).sz_sector_energies() for p in pieces]
            lowest = {0: 0.0}  # the lowest energy of the whole for every 2 S^z
            for of_piece in sectors:
                sums = [(a + b, x + float(y[0])) for a, x in lowest.items() for b, y in of_piece.items()]
                lowest = {q: min(e for p, e in sums if p == q) for q in {q for q, _ in sums}}
            e0 = min(lowest.values())
            two_sz = min((abs(q), q) for q, e in lowest.items() if e < e0 + 1e-9)[1]
            gaps = [first_level(np.concatenate(list(s.values()))) for s in sectors]
            want = min((g for g in gaps if g is not None), default=None)
            spec = SpinModelSpec(
                "spin1_haldane_chain", n_sites=n, bc_x="periodic" if periodic else "open", J=j, beta_bq=beta, D_aniso=d, hz=hz,
                sz_target=two_sz // 2, vacancy_sites=gone,
            )  # fmt: skip
            obs = results(spec)["observables"]
            seen.add((len(pieces) > 1, want is None))
            with self.subTest(n=n, periodic=periodic, removed=gone, J=j, beta=beta, D=d, hz=hz):
                self.assertAlmostEqual(obs["energy"], e0, delta=1e-8)
                if want is None:
                    self.assertIsNone(obs["gap"])
                else:
                    self.assertAlmostEqual(obs["gap"], want, delta=1e-6)
        self.assertLessEqual({(True, False), (False, False)}, seen)  # one piece and several pieces were drawn

    def test_gap_above_the_edge_states(self) -> None:
        """`haldane_gap` is the smallest E(2) - min(E(0), E(1)) of the pieces with two sites or more."""
        for n, periodic, gone in ((7, False, (2,)), (7, True, (0, 3)), (6, False, (1, 3))):
            sectors = [spin1_chain(len(p)).sz_sector_energies() for p in pieces_left(n, periodic, gone) if len(p) > 1]
            of_pieces = [float(e[4][0] - min(e[0][0], e[2][0])) for e in sectors]
            spec = SpinModelSpec("spin1_haldane_chain", n_sites=n, bc_x="periodic" if periodic else "open", J=1.0, vacancy_sites=gone)
            with self.subTest(n=n, removed=gone):
                self.assertAlmostEqual(results(spec)["observables"]["haldane_gap"], min(of_pieces), delta=1e-7)
        self.assertAlmostEqual(of_pieces[0], 3.0, delta=1e-9)  # analytic: two spins 1 have the levels -2 J, -J and J
        # Only free spins: no bulk, and no level above the ground energy unless `D` or a field splits their states.
        for n, gone, d in ((5, (1, 3), 0.0), (3, (0, 2), 0.0), (5, (1, 3), 0.4), (3, (0, 2), 0.4)):
            obs = results(SpinModelSpec("spin1_haldane_chain", n_sites=n, J=1.0, D_aniso=d, vacancy_sites=gone))["observables"]
            with self.subTest(n=n, removed=gone, D=d):
                self.assertIsNone(obs["haldane_gap"])
                self.assertEqual(obs["gap"] is None, d == 0.0)
                self.assertAlmostEqual(obs["gap"] or 0.0, d, delta=1e-9)  # analytic: the levels 0 and D of one spin

    def test_tensor_network(self) -> None:
        """The same gaps from the solver with tensors; it gives none for another sector than S^z = 0."""
        sectors = [spin1_chain(m).sz_sector_energies() for m in (2, 4)]
        want = min(first_level(np.concatenate(list(s.values()))) for s in sectors), min(float(e[4][0] - min(e[0][0], e[2][0])) for e in sectors)
        chain = dict(n_sites=7, J=1.0, vacancy_sites=(2,))
        obs = run_experiment(SpinModelSpec("spin1_haldane_chain", **chain), solver="mps", compute_gap=True)["observables"]
        np.testing.assert_allclose((obs["gap"], obs["haldane_gap"]), want, atol=1e-5)
        obs = run_experiment(SpinModelSpec("spin1_haldane_chain", sz_target=1, **chain), solver="mps", compute_gap=True)["observables"]
        self.assertIsNone(obs["gap"])

    def test_order_of_the_longest_piece(self) -> None:
        """The bulk values belong to the longest piece: between its ends, or between the sites a quarter inside from six sites on."""
        field = (0.0, 0.0, 0.5)  # one ground state, in which every piece has S^z = 1
        for n, periodic, gone, m, (a, b), window, solvers in (
            (8, False, (1,), 6, (1, 4), [3, 6], ("ed",)),
            (8, True, (1, 3), 5, (0, 4), [4, 0], ("ed", "mps")),  # over the end of the numbering
        ):
            chain = spin1_chain(m, d=0.2, field=field)
            e, v = chain.eigh()
            self.assertGreater(e[1] - e[0], 0.05)
            self.assertAlmostEqual(float(np.real(np.vdot(v[:, 0], chain.moment(2) @ v[:, 0]))), 1.0, delta=1e-9)
            _, zz, string = spin1_correlations(chain, v[:, 0], pairs=[(a, b)])
            spec = SpinModelSpec(
                "spin1_haldane_chain", n_sites=n, bc_x="periodic" if periodic else "open", J=1.0, D_aniso=0.2, hz=0.5, sz_target=2, vacancy_sites=gone
            )  # fmt: skip
            for solver in solvers:
                obs, tol = run_experiment(spec, solver=solver, compute_gap=False)["observables"], 1e-6 if solver == "ed" else 1e-3
                with self.subTest(n=n, removed=gone, solver=solver):
                    self.assertEqual(obs["string_order_window"], window)
                    self.assertAlmostEqual(obs["staggered_zz_bulk"], (-1) ** (b - a) * zz[0], delta=tol)
                    self.assertAlmostEqual(obs["string_order_bulk"], string[0], delta=tol)
        # Self-consistency: the phase is that of the longest piece alone.
        whole, alone = (results(SpinModelSpec("spin1_haldane_chain", J=1.0, **k))["observables"] for k in (dict(n_sites=7, vacancy_sites=(2,)), dict(n_sites=4)))
        self.assertEqual(whole["phase_diagnosis"], alone["phase_diagnosis"])
        obs = results(SpinModelSpec("spin1_haldane_chain", n_sites=5, J=1.0, vacancy_sites=(1, 3)))["observables"]
        self.assertEqual((obs["string_order_bulk"], obs["staggered_zz_bulk"]), (0.0, 0.0))  # definition: free spins

    def test_ends_of_a_longer_chain(self) -> None:
        """A ring of seven without one site has six: pairs with an end site count only where there is no other pair."""
        chain = spin1_chain(6, d=0.2, field=(0.0, 0.0, 0.5))
        e, v = chain.eigh()
        self.assertGreater(e[1] - e[0], 0.05)
        inside, everywhere = (spin1_correlations(chain, v[:, 0], margin) for margin in (1, 0))
        for removed in (0, 3):
            spec = SpinModelSpec("spin1_haldane_chain", n_sites=7, bc_x="periodic", J=1.0, D_aniso=0.2, hz=0.5, sz_target=1, vacancy_sites=(removed,))
            obs = results(spec)["observables"]
            for key, want in zip(("spin_dot_corr", "spin_zz_corr", "string_order_corr"), inside):
                np.testing.assert_allclose(obs[key], want, rtol=0, atol=1e-6, err_msg=key)
        # Negative control: averages over all pairs are other numbers.
        assert_falsifiable(lambda got: np.allclose(got, inside[0], rtol=0, atol=1e-6), obs["spin_dot_corr"], everywhere[0], what="pairs with an end site")


class TestStatedSizes(unittest.TestCase):
    def test_numbers_of_spins_and_states(self) -> None:
        # analytic: 4 spins 1 have 3^4 states, 19 of them with S^z = 0; one up and one down electron on four sites have 16.
        cases = {
            "spin 1": (dict(family="spin1_haldane_chain", n_sites=6, J=1.0, vacancy_sites=(0, 3)), 4, np.log2(81), 19),
            "Hubbard": (dict(family="hubbard_1d", n_sites=5, U=4.0, n_up=1, n_down=1, vacancy_sites=(4,)), 8, 8, 16),
            "t-V": (dict(family="tv_chain_1d", n_sites=5, V=1.0, n_elec=2, vacancy_sites=(4,)), 4, 4, 6),
            "XYZ chain": (dict(family="heisenberg_xyz_chain", n_sites=6, J=1.0, vacancy_sites=(5,)), 5, 5, None),
            "triangular": (dict(family="triangular_2d", l1=3, l2=3, J=1.0, vacancy_sites=(8,)), 8, 8, None),
        }
        for name, (given, n, states, sector) in cases.items():
            spec = SpinModelSpec(**given)
            summary = analyze_model(spec)["hamiltonian_summary"]
            with self.subTest(model=name):
                self.assertEqual((summary["num_spins"], summary["canonical_sector_dim"]), (n, sector))
                self.assertAlmostEqual(summary["hilbert_space_dim_log2"], states, places=5)
                self.assertEqual(estimate_resources(spec, solver="ed")["num_spins"], n)
                self.assertEqual(results(spec)["certificate"]["finite_size_constraints"]["num_spins"], n)
                self.assertTrue(any(f"{len(given['vacancy_sites'])} of them removed" in c["resolved_value"] for c in spec.assumption_checklist()))

    def test_exact_solver_of_the_spin_one_chain(self) -> None:
        """Only the states of the remaining spins count: 24 sites without 18 are six spins, with the gaps of six spins."""
        spec = SpinModelSpec("spin1_haldane_chain", n_sites=24, J=1.0, D_aniso=0.2, vacancy_sites=tuple(range(18)))
        self.assertEqual(select_solver(spec, "auto")["selected_solver"], "ed")
        obs = results(spec)["observables"]
        # ref: exact matrices of six spins by sectors of S^z; the gap of an open chain is E(2) - min(E(0), E(1)).
        sz = ref.spin_matrices(2)[2]
        cluster = ref.SpinCluster(6, [(i, i + 1, np.eye(3)) for i in range(5)], two_s=2, onsite=[(i, 0.2 * sz @ sz) for i in range(6)])
        two_m = np.rint(2 * np.real(np.diag(cluster.moment(2)))).astype(int)
        h = np.real(cluster.hamiltonian())
        lowest = {m: float(np.linalg.eigvalsh(h[np.ix_(two_m == 2 * m, two_m == 2 * m)])[0]) for m in (0, 1, 2)}
        self.assertAlmostEqual(obs["energy"], lowest[0], delta=1e-8)
        self.assertAlmostEqual(obs["edge_triplet_splitting"], abs(lowest[1] - lowest[0]), delta=1e-8)
        self.assertAlmostEqual(obs["haldane_gap"], lowest[2] - min(lowest[0], lowest[1]), delta=1e-8)

    def test_too_many_states_in_one_half(self) -> None:
        """A small sector of a long chain: the solver enumerates each half and says that this is too much."""
        spec = SpinModelSpec("spin1_haldane_chain", n_sites=40, J=1.0, sz_target=39)
        entry = analyze_model(spec)["solver_eligibility"]["ed"]
        self.assertFalse(entry["eligible"])
        self.assertIn("one half of the numbering", entry["reason"])
        with self.assertRaisesRegex(ValueError, "one half of the numbering"):
            Spin1HaldaneChain(n_sites=40, sz_target=39).exact_sector_ed()

        # The same with an empty first half: 3^18 states in the second one, 18 of them in the sector.
        given = dict(n_sites=36, sz_target=17, vacancy_sites=tuple(range(18)))
        entry = analyze_model(SpinModelSpec("spin1_haldane_chain", J=1.0, **given))["solver_eligibility"]["ed"]
        self.assertEqual((entry["eligible"], "one half of the numbering" in entry["reason"]), (False, True))
        chain = Spin1HaldaneChain(**given)
        self.assertEqual((chain.half_dimensions, chain.sector_dimension), ((1, 3**18), 18))
        with self.assertRaisesRegex(ValueError, "one half of the numbering"):
            chain.exact_sector_ed()

    def test_too_many_states_in_the_sector(self) -> None:
        """The solver itself refuses, not only `run_experiment`."""
        # analytic: 16 spins 1 have 5,196,627 states with S^z = 0 (central trinomial coefficient), 15 of them 1,787,607.
        chain = Spin1HaldaneChain(n_sites=17, vacancy_sites=(4,))
        self.assertEqual(chain.sector_dimension, 5_196_627)
        self.assertLess(max(chain.half_dimensions), 3**15)
        with self.assertRaisesRegex(ValueError, "exceeds MAX_LOCAL_SECTOR_ED_DIM"):
            chain.exact_sector_ed()
        # analytic: without conserved S^z every state of the five spins counts.
        self.assertEqual(Spin1HaldaneChain(n_sites=6, hx=0.3, vacancy_sites=(1,)).sector_dimension, 3**5)

    @unittest.skipUnless(peak_memory.AVAILABLE, "the peak of the memory is read from /proc")
    def test_memory_of_the_exact_spin_one_solver(self) -> None:
        """The estimate knew only the states of the sector: 0.2 MiB for 100 MiB. The two halves and the other sectors need more."""
        prepare = """
from equipoise import SpinModelSpec, run_experiment
solve = lambda n, m: run_experiment(SpinModelSpec("spin1_haldane_chain", n_sites=n, sz_target=m), solver="ed", compute_gap=False)
solve(4, 0)
"""
        for n, m in ((22, 20), (14, 12)) if HAS_CPP else ((22, 20),):  # the halves of the first chain are larger, other sectors of the second
            stated = estimate_resources(SpinModelSpec("spin1_haldane_chain", n_sites=n, sz_target=m), solver="ed")["estimated_memory_mib"]
            used = peak_memory.peak_mib(prepare, f"solve({n}, {m})")
            with self.subTest(sites=n, two_halves=2 * 3 ** (n // 2)):
                self.assertGreater(used, 8.0)
                self.assertLess(abs(np.log(stated / used)), np.log(2.0))

    def test_limits_count_the_remaining_spins(self) -> None:
        kitaev = dict(family="kitaev_honeycomb", l1=2, l2=5)  # 20 sites
        chain = dict(family="heisenberg_xyz_chain", J=1.0)
        large = dict(family="kitaev_heisenberg", l1=6, l2=6, J=0.3)  # 72 sites
        for given, removed, solver, eligible in (
            (kitaev, (3, 8), "ed", True), (kitaev, (3,), "ed", False),
            (dict(chain, n_sites=22), (0, 7), "ed", True), (dict(chain, n_sites=22), (0,), "ed", False),
            (dict(chain, n_sites=22, hx=0.2), (0, 3, 7, 9), "ed", True), (dict(chain, n_sites=22, hx=0.2), (0, 3, 7), "ed", False),
            (dict(chain, n_sites=70), tuple(range(6)), "mps", True), (dict(chain, n_sites=70), tuple(range(5)), "mps", False),
            (large, tuple(range(8)), "mps", True), (large, tuple(range(7)), "mps", False),
        ):  # fmt: skip
            spec = SpinModelSpec(**given, vacancy_sites=removed)
            with self.subTest(model=given, removed=removed, solver=solver):
                self.assertEqual(analyze_model(spec)["solver_eligibility"][solver]["eligible"], eligible)
        refused = estimate_resources(SpinModelSpec(**large, vacancy_sites=(0, 1)), solver="auto")
        self.assertEqual((refused["eligible"], refused["num_spins"]), (False, 70))

    def test_removed_sites_that_are_not_there(self) -> None:
        for given, removed in (
            (dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0), (4,)), (dict(family="kitaev_honeycomb", l1=2, l2=2), (8,)),
            (dict(family="hubbard_1d", n_sites=3, U=4.0), (3,)), (dict(family="tj_lattice", l1=2, l2=2), (4,)),
            (dict(family="spin1_haldane_chain", n_sites=4, J=1.0), (-1,)), (dict(family="triangular_2d", l1=2, l2=2, J=1.0), (1, 9)),
        ):  # fmt: skip
            with self.subTest(model=given), self.assertRaisesRegex(ValueError, "vacancy site -?[0-9]+ out of range"):
                SpinModelSpec(**given, vacancy_sites=removed)
        with self.assertRaisesRegex(ValueError, "All 4 sites were removed"):
            SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=1.0, vacancy_sites=range(4))

    def test_one_site_is_left(self) -> None:
        bonds = [(i, i + 1, 1.0) for i in range(3)]
        for given in (dict(family="custom_spin_lattice", n_sites=4, custom_bonds=bonds), dict(family="triangular_2d", l1=2, l2=2, J=1.0)):
            spec = SpinModelSpec(**given, hz=0.3, vacancy_sites=(1, 2, 3))
            with self.subTest(model=given["family"]):
                for solver in ("ed", "auto"):
                    self.assertAlmostEqual(results(spec, solver)["observables"]["energy"], -0.15, delta=1e-10)  # analytic: - h/2
                with self.assertRaisesRegex(SolverRefusalError, "at least 2 spins, and 1 is left"):
                    results(spec, "mps")
        with self.assertRaisesRegex(ValueError, "requires P >= 2 active spins"):
            results(SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=1.0, vacancy_sites=(1, 2, 3)))
        with self.assertRaisesRegex(ValueError, "at least 2 sites, got 1"):
            results(SpinModelSpec("tj_lattice", l1=2, l2=1, J=0.5, vacancy_sites=(0,)))

    def test_comparison_with_the_exact_aklt_energy(self) -> None:
        # analytic: every bond of an AKLT chain has the energy -2/3 J; the broken ring of six has four bonds and five spins.
        for given, per_spin in ((dict(n_sites=5, vacancy_sites=(4,)), -2.0 / 4), (dict(n_sites=6, bc_x="periodic", vacancy_sites=(2,)), -8.0 / 3 / 5)):
            run = results(SpinModelSpec("spin1_haldane_chain", J=1.0, beta_bq=1.0 / 3.0, **given))
            checks = run["certificate"]["cross_checks"]
            self.assertAlmostEqual(checks["aklt_exact_energy_per_spin"], per_spin, delta=1e-9)
            self.assertLess(checks["abs_diff_vs_aklt_exact_per_spin"], 1e-8)

    def test_table_of_the_hubbard_model(self) -> None:
        """No term acts on the modes of a removed site: the table is that of the shorter chain."""
        for spinful, family, given in ((True, "hubbard_1d", dict(U=-6.0, V=0.4, t_prime=0.3, hz=0.2, n_up=2, n_down=1)), (False, "tv_chain_1d", dict(V=1.5, n_elec=2))):
            removed = FermionicLatticeModel(family=family, n_sites=5, vacancy_sites=(4,), **given)
            short = FermionicLatticeModel(family=family, n_sites=4, **given)
            (c_a, a), (c_b, b) = removed.physical_hamiltonian_pauli_table(), short.physical_hamiltonian_pauli_table()
            modes = 8 if spinful else 4
            with self.subTest(family=family):
                self.assertAlmostEqual(c_a, c_b, delta=1e-12)
                self.assertFalse(np.any(a.x_bits[:, modes:]) or np.any(a.z_bits[:, modes:]))
                tables = [
                    sorted((bytes(x[:modes]), bytes(z[:modes]), int(s), round(float(w), 12)) for x, z, s, w in zip(t.x_bits, t.z_bits, t.signs, t.weights))
                    for t in (a, b)
                ]
                self.assertEqual(*tables)


class TestNotes(unittest.TestCase):
    def test_closed_ring_and_open_chain(self) -> None:
        """A ring without one site has no pair of momenta +-k_F and has two ends."""
        ring = dict(family="hubbard_1d", n_sites=5, bc_x="periodic", U=4.0, n_up=2, n_down=1)
        spin1 = dict(family="spin1_haldane_chain", n_sites=9, bc_x="periodic", J=1.0)
        for given, text, clean in ((ring, "+-k_F", True), (spin1, "Open Spin-1 Haldane chains", False)):
            for removed, expected in (((), clean), ((3,), not clean)):
                notes = analyze_model(SpinModelSpec(**given, vacancy_sites=removed))["geometry_warnings"]
                with self.subTest(model=given["family"], removed=removed):
                    self.assertEqual(any(text in w for w in notes), expected)


    def test_length_of_a_short_chain(self) -> None:
        """The note on finite-size gaps names the spins that are left."""
        for n, removed, left in ((12, range(5), 7), (12, range(4), None), (8, (3,), 7), (8, (), None)):
            notes = [w for w in analyze_model(SpinModelSpec("spin1_haldane_chain", n_sites=n, J=1.0, vacancy_sites=tuple(removed)))["geometry_warnings"] if "Short Spin-1 chain" in w]
            with self.subTest(n=n, removed=len(tuple(removed))):
                self.assertEqual([f"(L = {left})" in w for w in notes], [True] if left else [])

    def test_field_theory_curve(self) -> None:
        """The curve for blocks of spins belongs to a chain in one piece, and a ring without one site is an open chain."""
        given = dict(family="hubbard_1d", U=8.0, n_up=3, n_down=3)
        cut, ring, chain = (
            results(SpinModelSpec(**given, **k))["observables"]
            for k in (dict(n_sites=7, vacancy_sites=(3,)), dict(n_sites=7, bc_x="periodic", vacancy_sites=(3,)), dict(n_sites=6))
        )
        curve = [key for key in chain if "cft" in key]
        self.assertGreater(len(curve), 1)
        self.assertEqual([key for key in cut if "cft" in key], [])
        self.assertEqual(differences(*({key: obs[key] for key in curve} for obs in (ring, chain)), (3,), 7), {})

    def test_sites_that_differ_without_a_pinning_field(self) -> None:
        """What `simulate_plateau_nmr_spectrum` says about <S^z> on the sites, against the values themselves."""
        given = dict(family="triangular_2d", l1=3, l2=3, bc_x="periodic", bc_y="periodic")
        for j, removed, m, text, same in (
            (-1.0, (), 7 / 9, "enforces uniform <S_i^z>", True),
            (1.0, (), 7 / 9, "several ground states in this sector", False),  # one spin turned, with the wave vector K or -K
            (1.0, (0,), 1 / 4, "Removed sites break its translational symmetry", False),
        ):
            out = simulate_plateau_nmr_spectrum(SpinModelSpec(**given, J=j, vacancy_sites=removed), target_m_over_msat=m, pinning_field=0.0)
            left = [v for i, v in enumerate(out["local_sz"]) if i not in removed]
            with self.subTest(J=j, removed=removed):
                self.assertIn(text, out["translational_symmetry_note"])
                self.assertEqual(bool(np.ptp(left) < 1e-6), same)
                self.assertAlmostEqual(2 * np.mean(left), m, delta=1e-9)


class TestDimerState(unittest.TestCase):
    """The product of singlets on the dimers of the Shastry-Sutherland lattice, against own matrices of 8 sites or less."""

    def test_energy_and_eigenstate(self) -> None:
        seen = set()
        for removed, complete in (((), 4), ((0,), 3), ((0, 1), 3), ((0, 2), 2), ((0, 1, 2, 3), 2)):
            p = dict(family="shastry_sutherland_2d", l1=1, l2=2, bc_x="periodic", bc_y="periodic", J=1.0, J_prime=0.3, vacancy_sites=removed)
            xy, periods, shells = planar_lattice(p)
            distance, _, _, along = shells[0]
            dimers = [(i, j) for i, j, d in ref.bonds_by_distance(xy, periods, distance) if along(i, j, d) is not None and not {i, j} & set(removed)]
            self.assertEqual(len(dimers), complete)
            cluster = exact_cluster(p)
            at, h, one = {site: k for k, site in enumerate(cluster.active)}, cluster.hamiltonian(), np.eye(cluster.dim)
            singlets = one  # projector on the singlets of the dimers; a spin without its partner may be in any state
            for i, j in dimers:
                singlets = singlets @ (0.25 * one - sum(cluster.spin(at[i], a) @ cluster.spin(at[j], a) for a in range(3)))
            energy = -0.75 * complete  # analytic: -3/4 J for a singlet, nothing from the other bonds in the mean
            self.assertAlmostEqual(np.trace(singlets @ h).real / np.trace(singlets).real, energy, delta=1e-10)
            exact = np.allclose(h @ singlets, energy * singlets, atol=1e-10)
            state = SpinModelSpec(**p).to_frustrated_2d_model().verify_shastry_sutherland_dimer_singlet_eigenstate()
            checks = results(SpinModelSpec(**p))["certificate"]["cross_checks"]
            seen.add(exact)
            with self.subTest(removed=removed):
                self.assertEqual((state["num_dimers"], state["is_exact_zero_variance_eigenstate"]), (complete, exact))
                self.assertAlmostEqual(state["analytic_dimer_energy"], energy, delta=1e-10)
                self.assertAlmostEqual(state["analytic_dimer_energy_per_spin"], energy / cluster.n, delta=1e-10)
                self.assertAlmostEqual(checks["shastry_sutherland_dimer_singlet_energy_per_spin"], energy / cluster.n, delta=1e-10)
                self.assertGreaterEqual(energy, np.linalg.eigvalsh(h)[0] - 1e-10)
        self.assertEqual(seen, {True, False})


def diluted_tj(p, removed, up, down):
    """Ground state of a t-J lattice on the sites that are left, from the matrices of `test_random_ed_tj`."""
    model = tj.model_of(p)
    model.vacant = tuple(removed)
    ground = tj.Ground(tj.Space(model, [(up, down)]), up, down)
    corr, (pos, _, _), lists = ground.correlations(), tj.lattice_bonds(p), tj.PairChannels.of(p)
    left = [i for i in range(len(pos)) if i not in removed]
    spins, holes = corr["spin_corr_matrix"], corr["hole_corr_connected_matrix"]
    out = {"energy": ground.energy, "intra_sector_gap": ground.gap}
    for name, bonds in (("intralayer_nn", lists.bonds), ("interlayer_rung", lists.rungs)):
        kept = [b for b in bonds if not set(b) & set(removed)]
        if kept:
            out[f"mean_{name}_spin_corr"] = np.mean([spins[b] for b in kept])
            out[f"mean_{name}_hole_corr_conn"] = np.mean([holes[b] for b in kept])
    layers = [[corr["site_density"][i] for i in left if pos[i, 2] == z] for z in range(p["n_layers"])]
    out["layer_densities"] = [np.mean(layer) if layer else None for layer in layers]
    sign = (-1.0) ** pos.sum(axis=1)
    out["staggered_afm_structure_factor"] = sum(sign[i] * sign[j] * spins[i, j] for i in left for j in left) / len(left)
    for name, bonds, pairs in (
        ("pair_intralayer_parallel_disjoint_mean", lists.bonds, lists.parallel),
        ("pair_intralayer_perp_disjoint_mean", lists.bonds, lists.perpendicular),
        ("pair_interlayer_nonlocal_all_mean", lists.rungs, lists.rung_pairs),
    ):
        connected = ground.pairs(bonds)[1]
        kept = [(a, b) for a, b in pairs if not {*bonds[a], *bonds[b]} & set(removed)]
        out[name] = np.mean([connected[a, b] for a, b in kept]) if kept else 0.0
    return out


class TestDilutedTJLattices(unittest.TestCase):
    def test_bonds_and_layers_of_the_complete_lattice(self) -> None:
        """Neighbours, rungs and layers of the lattice, between sites that are left (own matrices, no import from the package)."""
        for lx, ly, nl, removed, up, down, extra in (
            (2, 1, 2, (3,), 1, 1, {}), (3, 1, 2, (0,), 2, 2, {}), (2, 1, 3, (4,), 1, 1, {}), (2, 1, 3, (1, 4), 2, 0, {}),
            (3, 2, 1, (2,), 1, 1, dict(t_prime=0.4)), (3, 2, 1, (0,), 2, 1, dict(t_prime=0.4)), (3, 3, 1, (4,), 2, 2, {}), (2, 2, 2, (1, 6), 2, 1, {}),
        ):  # fmt: skip
            couplings = dict(t=0.9, J=0.5, **(dict(t_perp=0.7, J_perp=0.3) if nl > 1 else {}), **extra)
            p = dict(lx=lx, ly=ly, n_layers=nl, bc_x="open", bc_y="open", **couplings)
            want = diluted_tj(p, removed, up, down)
            self.assertGreater(want["intra_sector_gap"], 0.01)  # one ground state
            spec = SpinModelSpec("tj_lattice", l1=lx, l2=ly, n_up=up, n_down=down, vacancy_sites=removed, **{k: v for k, v in p.items() if k not in ("lx", "ly")})
            for solver in ("ed", "mps") if lx * ly * nl < 6 else ("ed",):
                obs, tol = results(spec, solver)["observables"], TOL if solver == "ed" else 1e-4
                for name, value in want.items():
                    if solver == "mps" and name == "intra_sector_gap":
                        continue
                    with self.subTest(lattice=(lx, ly, nl), removed=removed, solver=solver, name=name):
                        got = np.array(obs[name], dtype=float)
                        np.testing.assert_allclose(got, np.array(value, dtype=float), rtol=0, atol=tol * max(1.0, float(np.nanmax(np.abs(got)))), equal_nan=True)
                # The results state the couplings and the size of the lattice.
                shape = dict(lx=lx, ly=ly, n_layers=nl, bc_x="open", bc_y="open")
                rungs = {} if nl > 1 or ly == 1 else dict(t_perp=0.9, J_perp=0.5)  # a ladder: rungs like legs unless given
                stated = {**dict(t_prime=0.0, J_prime=0.0, t_perp=0.0, J_perp=0.0), **rungs, **couplings, **shape}
                if (nl, ly) != (1, 3):
                    self.assertEqual({key: obs[key] for key in stated}, stated)

    def test_model_object_and_back(self) -> None:
        """The model of a diluted lattice and its `to_spec()` have the values of the lattice: in pairs of bonds and layers they differed."""
        couplings = dict(t=1.0, J=0.3, bc_x="open", bc_y="open")
        for given in (
            dict(l1=2, l2=1, n_layers=3, t_perp=0.4, J_perp=0.2, vacancy_sites=(2, 3), n_up=2, n_down=1),
            dict(l1=4, l2=2, vacancy_sites=(4,), n_up=3, n_down=3),
            dict(l1=3, l2=1, n_layers=2, t_perp=0.4, J_perp=0.2, vacancy_sites=(3,), n_up=2, n_down=1, layer_potentials=(0.3, -0.1)),
            dict(l1=2, l2=2, n_layers=2, t_perp=0.4, vacancy_sites=(0, 5), n_up=2, n_down=2, hz=0.2, metadata={"layer_fields": [0.5, -0.2]}),
            dict(l1=3, l2=2, vacancy_sites=(1,), n_up=2, n_down=1, metadata={"onsite_potentials": [0.1, 9.0, 0.2, -0.3, 0.4, 0.0]}),
        ):
            spec = SpinModelSpec("tj_lattice", **couplings, **given)
            model = spec.to_tj_model()
            back = model.to_spec()
            removed, up, down = given["vacancy_sites"], given["n_up"], given["n_down"]
            with self.subTest(given=given):
                self.assertEqual((back.l1, back.l2, back.n_layers, back.vacancy_sites), (given["l1"], given["l2"], given.get("n_layers", 1), removed))
                want = results(spec)
                self.assertGreater(len(flat(want["observables"])), 30)
                if not {"hz", "layer_potentials", "metadata"} & set(given):
                    p = dict(lx=given["l1"], ly=given["l2"], n_layers=given.get("n_layers", 1), **couplings)
                    p.update({name: given[name] for name in ("t_perp", "J_perp") if name in given})
                    self.assertAlmostEqual(want["observables"]["energy"], diluted_tj(p, removed, up, down)["energy"], delta=1e-9)
                for form in (model, back, SpinModelSpec.from_dict(back.to_dict())):
                    found = differences(results(form)["observables"], want["observables"], (), spec.n_sites)
                    self.assertEqual({k: v for k, v in found.items() if k != "ground_state_warning"}, {})  # an object has given numbers of electrons
        turned = model.permuted_sites([4, 2, 0, 1, 3]).to_spec()  # in another order the sites are only a list
        self.assertEqual((turned.vacancy_sites, turned.n_sites), ((), 5))

    def test_couplings_of_a_list_of_bonds(self) -> None:
        """Every bond has its own: the results state no common one (they stated the defaults t = 1 and J = 0.4)."""
        hops, bonds = [(0, 1, 0.9), (1, 2, 0.9), (2, 3, 0.3)], [(0, 1, 0.5), (1, 2, 0.5), (2, 3, 0.1)]
        for removed in ((), (3,)):
            obs = results(SpinModelSpec("tj_lattice", n_sites=4, custom_hoppings=hops, custom_bonds=bonds, vacancy_sites=removed))["observables"]
            self.assertEqual([obs[key] for key in ("t", "t_prime", "t_perp", "J", "J_prime", "J_perp", "V_intra", "V_perp")], [None] * 8)

    def test_steps_in_the_temperature(self) -> None:
        """
        The steps of the purification follow the largest hopping or exchange of the bonds. They followed the defaults
        t = 1 and J = 0.4: too large by a factor of 100 for a list of bonds or a lattice with a removed site in meV.
        """
        t, j, kelvin = 100.0, 50.0, [1160.45]
        p = dict(lx=3, ly=1, n_layers=1, bc_x="open", bc_y="open", t=t, J=j)
        space = tj.Space(tj.model_of(p), tj.all_sectors(3))
        want = ref.thermal_scalars(space.e, 1.0 / (kelvin[0] * ref.KB_MEV_PER_K))["U"] / 3
        chain = [(i, i + 1) for i in range(2)]
        for given in (
            dict(n_sites=3, custom_hoppings=[(*b, t) for b in chain], custom_bonds=[(*b, j) for b in chain]),
            dict(l1=4, l2=1, t=t, J=j, vacancy_sites=(3,)),
        ):
            out = run_purification_thermodynamics(SpinModelSpec("tj_lattice", n_up=1, n_down=1, **given), kelvin, chi_max=32, compute_susceptibility=False)
            with self.subTest(given=[*given]):
                self.assertAlmostEqual(out.internal_energy_per_site_meV[0], want, delta=2e-4 * abs(want))


class TestFramedSolver(unittest.TestCase):
    def test_honeycomb_lattice(self) -> None:
        """The flux through the hexagon that is left and the moment of each spin that is left, along [111]."""
        from equipoise.frames import run_framed_experiment

        given = dict(family="kitaev_honeycomb", l1=2, l2=2, bc_x="periodic", bc_y="periodic", K=1.0, B_cubic=(0.2, 0.2, 0.2), vacancy_sites=(1,))
        cluster = exact_cluster(given)
        self.assertEqual(cluster.n, 7)
        number = {old: new for new, old in enumerate(cluster.active)}
        hexagon = [(0, 2), (5, 1), (4, 0), (7, 2), (2, 1), (3, 0)]  # that of the cell (0, 0), with the bonds that point outward; site 1 is on all others
        flux = cluster.embed({number[i]: 2 * cluster.s[a] for i, a in hexagon})
        e, v = cluster.eigh()
        self.assertGreater(e[1] - e[0], 0.01)
        mean = lambda op: np.vdot(v[:, 0], op @ v[:, 0]).real  # noqa: E731
        moment = sum(mean(cluster.spin(i, a)) for i in range(7) for a in range(3)) / 7 / math.sqrt(3)
        for frame in ("identity", "auto"):
            with self.subTest(frame=frame):
                found = quiet(run_framed_experiment, SpinModelSpec(**given), frame=None if frame == "auto" else frame, chi_max=16)["observables"]
                self.assertAlmostEqual(found["energy"], e[0], places=7)
                self.assertAlmostEqual(found["energy_per_spin"], e[0] / 7, places=7)
                self.assertAlmostEqual(found["mean_flux"], mean(flux), places=5)
                self.assertAlmostEqual(found["mag_111"], moment, places=5)
        self.assertAlmostEqual(quiet(run_experiment, SpinModelSpec(**given), solver="ed", compute_gap=False)["observables"]["mean_flux"], mean(flux), places=8)
        rough = quiet(run_framed_experiment, SpinModelSpec(**given), frame="identity", chi_max=2, n_sweeps=1, n_trials=1)
        self.assertGreater(rough["observables"]["energy_variance"], 1e-4)
        self.assertAlmostEqual(rough["certificate"]["energy_variance_per_spin2"] * 7**2 / rough["observables"]["energy_variance"], 1.0, places=9)

    def test_hubbard_chain(self) -> None:
        from equipoise.frames import run_framed_experiment

        hops = [(0, 1), (1, 2)]  # sites 0, 1, 2 of four are left
        terms = [t for i, j in hops for s in (0, 1) for t in ref.hop(2 * i + s, 2 * j + s, -1.0)] + [(3.0, ref.number(2 * i) + ref.number(2 * i + 1)) for i in range(3)]
        energy = ref.FockModel(6, terms, keep=lambda n: (sum(n[0::2]), sum(n[1::2])) == (2, 1)).eigh()[0][0]
        spec = SpinModelSpec("hubbard_1d", n_sites=4, t=1.0, U=3.0, bc_x="open", vacancy_sites=(3,), n_up=2, n_down=1)
        found = quiet(run_framed_experiment, spec, chi_max=16)["observables"]
        self.assertAlmostEqual(found["energy"], energy, places=7)
        self.assertAlmostEqual(found["energy_per_site"], energy / 3, places=7)
        self.assertAlmostEqual(found["energy_per_spin"], energy / 6, places=7)  # definition: per mode that is left

    def test_solvers_that_know_only_the_complete_lattice(self) -> None:
        """The comparison of the finite-temperature methods leaves out those for the complete Kitaev torus, and refuses them by name."""
        from equipoise.cross_check import compare_finite_t_solvers

        whole = SpinModelSpec("kitaev_honeycomb", l1=2, l2=2, K=1.0, bc_x="periodic", bc_y="periodic")
        majorana = {"kitaev_majorana_exact", "majorana_qmc"}
        options = dict(compute_susceptibility=False, qmc_therm_sweeps=2, qmc_meas_sweeps=4)
        self.assertLessEqual(majorana, set(quiet(compare_finite_t_solvers, whole, [20.0], **options).runs))
        left = dataclasses.replace(whole, vacancy_sites=(1,))
        self.assertFalse(majorana & set(quiet(compare_finite_t_solvers, left, [20.0], **options).runs))
        runs = quiet(compare_finite_t_solvers, left, [20.0], solvers=("sector_exact", *majorana), **options).runs
        self.assertEqual({name: run["eligible"] for name, run in runs.items()}, {"sector_exact": True, "kitaev_majorana_exact": False, "majorana_qmc": False})


class TestLiveView(unittest.TestCase):
    """The energies "per spin" of `Snapshot(Root()["active"])`, which shows a calculation while it runs."""

    def shown(self, spec, solver, use_cpp):
        run = quiet(run_experiment, spec, solver=solver, chi_max=16, n_sweeps=5, n_trials=2, compute_gap=False, use_cpp=use_cpp)
        return run["observables"]["energy"], Snapshot(Root()["active"])

    def test_sweeps(self) -> None:
        """Divided by the spins that are left, not by all, by none or by the bond dimension; without the penalty of the sector."""
        orbitals = [(0, 1, 1.0), (1, 2, 1.0)]
        for spins, spec in (
            (8, SpinModelSpec("hubbard_1d", n_sites=5, U=4.0, vacancy_sites=(1,))),
            (4, SpinModelSpec("spin1_haldane_chain", n_sites=5, J=1.0, vacancy_sites=(0,))),
            (7, SpinModelSpec("heisenberg_xyz_chain", n_sites=8, J=1.0, vacancy_sites=(0,))),
            (5, SpinModelSpec("tj_lattice", l1=5, l2=1)),
            (4, SpinModelSpec("tj_lattice", l1=5, l2=1, vacancy_sites=(0,))),
            (8, SpinModelSpec("bilayer_hubbard", l1=2, l2=1, U=4.0, t_perp=0.0)),
            (6, SpinModelSpec("custom_fermion_lattice", n_sites=3, custom_hoppings=orbitals, U=2.0, n_up=1, n_down=1)),
        ):
            for use_cpp in {False, HAS_CPP}:
                with self.subTest(model=spec.family, spins=spins, use_cpp=use_cpp):
                    energy, shot = self.shown(spec, "mps", use_cpp)
                    self.assertEqual(shot.kind, "variational_sweeps")
                    self.assertAlmostEqual(shot.best_energy_per_spin, energy / spins, delta=1e-9)
                    self.assertLess(min(abs(shot.sweep_energies - energy / spins)), 1e-3 * abs(energy / spins))
                    self.assertLessEqual(shot.max_bond_dim_used, 16)

    def test_lanczos_steps(self) -> None:
        for spins, spec in (
            (12, SpinModelSpec("hubbard_1d", n_sites=6, U=4.0)),
            (8, SpinModelSpec("tj_lattice", l1=8, l2=1)),
            (12, SpinModelSpec("kondo_lattice_1d", n_sites=4)),
            (12, SpinModelSpec("custom_spin_lattice", n_sites=12, custom_bonds=[(i, i + 1, 1.0) for i in range(11)])),
        ):
            for use_cpp in {False, HAS_CPP}:
                energy, shot = self.shown(spec, "ed", use_cpp)
                if shot.kind == "krylov_ed":  # some solvers do not show their steps
                    with self.subTest(model=spec.family, use_cpp=use_cpp):
                        self.assertLess(min(abs(shot.ritz_energies - energy / spins)), 1e-6)

    def test_temperatures_of_monte_carlo_runs(self) -> None:
        """They are shown as given; the C++ solvers only know 1 / beta, in meV or eV."""
        given = [5.0, 20.0, 60.0]
        spins = SpinModelSpec("triangular_2d", l1=3, l2=3, J=1.0)
        cell = eq.CrystalStructure(
            lattice_vectors_angstrom=np.diag([3.0, 3.0, 10.0]), sites=[eq.CrystalSite(0, "X", "O", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))], formula="O"
        )
        clusters = eq.build_cluster_space(cell, {0: ("O", "F")}, pair_cutoff_angstrom=3.2)
        alloy = eq.compile_supercell_hamiltonian(clusters, (2, 2, 1), eci_eV=np.array([0.0, 0.0, 0.035]), chemical_potentials_eV={"F": 0.02})
        few = dict(n_equilibration_sweeps=10, n_production_sweeps=20, n_threads=2)  # one thread: not shown
        for name, run in (
            ("spins, C++" if HAS_CPP else "spins", lambda: eq.run_classical_spin_mc(spins, given, n_therm=20, n_sweeps=50)),
            ("spins, Python", lambda: eq.run_classical_spin_mc(spins, given, n_therm=20, n_sweeps=50, use_cpp=False)),
            ("alloy", lambda: eq.run_configurational_mc(alloy, ensemble="semi_grand_canonical", temperatures_K=given, **few)),
        ):
            with self.subTest(name):
                quiet(run)
                shot = Snapshot(Root()["active"])
                if name == "alloy" and not HAS_CPP:
                    continue  # the pure-Python run of an alloy is not shown
                self.assertEqual(shot.kind, "qmc_parallel_tempering")
                np.testing.assert_allclose(shot.temperatures, given, rtol=1e-12)
                self.assertEqual([row["T"] for row in shot.table()], given)

    def test_status(self) -> None:
        """A calculation is shown as running, and as completed, failed or stopped at its end. Most functions did not say that they had ended."""
        given = [5.0, 20.0]
        chain = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=1.0)
        sectors = eq.SectorResolvedThermalSolver(eq.SectorDecomposition.from_u1_sz(chain))
        for name, run in (
            ("run_classical_spin_mc", lambda: eq.run_classical_spin_mc(chain, given, n_therm=5, n_sweeps=20)),
            ("run_classical_spin_mc, Python", lambda: eq.run_classical_spin_mc(chain, given, n_therm=5, n_sweeps=20, use_cpp=False)),
            ("run_sse_thermodynamics", lambda: eq.run_sse_thermodynamics(chain, given, n_therm=10, n_sweeps=40)),
            ("compute_magnetic_raman", lambda: eq.compute_magnetic_raman(SpinModelSpec("triangular_2d", l1=2, l2=2, J=1.0), method="exact_lanczos_ed")),
            ("solve_magnetization_plateaus", lambda: eq.solve_magnetization_plateaus(chain)),
            ("sectors", lambda: sectors.solve(given, method="exact_sector_lehmann")),
            ("run_fermion_ftlm_thermodynamics", lambda: eq.run_fermion_ftlm_thermodynamics(SpinModelSpec("hubbard_1d", n_sites=3, U=2.0), given)),
            ("symmetry", lambda: eq.SymmetryReducedSolver(chain).solve_thermodynamics(given)),
            ("run_ftlm_thermodynamics", lambda: eq.run_ftlm_thermodynamics(chain, given)),
            ("run_experiment", lambda: run_experiment(chain, solver="ed")),
        ):
            with self.subTest(name):
                former = Root().active_run
                quiet(run)
                self.assertIsNot(Root().active_run, former)
                shot = Snapshot(Root()["active"])
                self.assertEqual((shot.status, shot.phase, shot.provisional), ("done", "completed", False))
                self.assertEqual(shot.elapsed_s, Snapshot(Root()["active"]).elapsed_s)  # the clock stands still
        for error, status in ((None, "done"), (ValueError("no"), "error"), (JobStoppedError("stop"), "stopped")):
            with self.subTest(error=error), contextlib.suppress(ValueError, JobStoppedError):
                with scoped_solver_run(action="test", family="", solver="none") as (node, outermost):
                    self.assertTrue(outermost)
                    with scoped_solver_run(action="part of it", family="", solver="none") as (same, outermost):
                        self.assertEqual((same, outermost), (node, False))
                    self.assertEqual(Snapshot(Root()["active"]).status, "running")  # the part has ended, the whole has not
                    if error is not None:
                        raise error
            self.assertEqual(Snapshot(Root()["active"]).status, status)

    def test_runs_for_a_start_state(self) -> None:
        """They have an extra hopping, so that their energies are not shown."""
        spec, sweeps = SpinModelSpec("bilayer_hubbard", l1=2, l2=1, U=4.0, t_perp=0.0), 5
        with mock.patch.object(RunNode, "publish_python_variational_sweep") as publish:
            self.shown(spec, "mps", False)
        self.assertGreater(publish.call_count, 3)
        self.assertLessEqual(publish.call_count, 3 * sweeps)  # two trials and the run from the extra start state


class TestTensorNetworks(unittest.TestCase):
    def test_spin_one_mps_with_removed_sites(self) -> None:
        """Self-consistency between the two solvers: the string over the end of the numbering is another code in each."""
        model = Spin1HaldaneChain(n_sites=7, bc="periodic", D=0.3, vacancy_sites=(1, 5))
        ed, mps = model.exact_sector_ed(), run_spin1_mps(model, chi_max=32, n_sweeps=12)
        self.assertEqual(mps["distances"], ed["distances"])
        for key in ("spin_dot_corr", "spin_zz_corr", "string_order_corr"):
            np.testing.assert_allclose(mps[key], ed[key], atol=1e-4, err_msg=key)


if __name__ == "__main__":
    unittest.main()
