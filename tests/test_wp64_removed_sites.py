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

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402

from equipoise import SpinModelSpec, analyze_model, run_experiment  # noqa: E402
from equipoise.fermion import FermionicLatticeModel  # noqa: E402
from equipoise.impurity import SpinHalfXXZChain  # noqa: E402
from equipoise.lab import estimate_resources, select_solver  # noqa: E402
from equipoise.spin1 import Spin1HaldaneChain, run_spin1_mps  # noqa: E402
from equipoise.verification import assert_falsifiable  # noqa: E402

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

    def test_the_comparison_sees_removed_sites_that_count(self) -> None:
        """Negative control: the averages of the first version, in which pairs with a removed site counted as zeros."""
        long, removed, short = SMALLER["Hubbard chain, first site"]
        a, b = (results(SpinModelSpec(**m))["observables"] for m in (dict(long, vacancy_sites=removed), short))
        counted = dict(a, spin_dot_corr=[v * (4 - r) / (5 - r) for r, v in enumerate(a["spin_dot_corr"])])
        self.assertEqual(list(differences(counted, b, removed, 5)), ["spin_dot_corr"])


def spin1_ring(n, removed, *, field=(0.0, 0.0, 0.0), d=0.2):
    """The open chain that is left, sites in their order along it: exact matrices, no import from the package."""
    order = [(removed + 1 + k) % n for k in range(n - 1)]
    m = len(order)
    bonds = [(k, k + 1, np.eye(3)) for k in range(m - 1)]
    sz = ref.spin_matrices(2)[2]
    return ref.SpinCluster(m, bonds, field, two_s=2, onsite=[(k, d * sz @ sz) for k in range(m)])


def spin1_correlations(cluster, state):
    """Averages over all pairs at the distances 1, 2, ... along an open chain: S.S, S^z S^z and the string order."""
    n, sz = cluster.n, ref.spin_matrices(2)[2]
    flip = np.diag([-1.0, 1.0, -1.0])  # exp(i pi S^z)

    def mean(op):
        return float(np.real(np.vdot(state, op @ state)))

    dot, zz, string = [], [], []
    for r in range(1, n):
        pairs = [(i, i + r) for i in range(n - r)]
        dot.append(np.mean([mean(sum(cluster.spin(i, a) @ cluster.spin(j, a) for a in range(3))) for i, j in pairs]))
        zz.append(np.mean([mean(cluster.embed({i: sz, j: sz})) for i, j in pairs]))
        ops = [{i: -sz, j: sz, **{k: flip for k in range(i + 1, j)}} for i, j in pairs]
        string.append(np.mean([mean(cluster.embed(o)) for o in ops]))
    return np.array(dot), np.array(zz), np.array(string)


class TestRingWithoutOneSite(unittest.TestCase):
    def test_spin_one_correlations(self) -> None:
        """Every site of a ring of five may be removed: the same open chain of four spins is left."""
        for label, given, field in (("S^z = 0", dict(sz_target=0), (0, 0, 0)), ("field along x", dict(hx=0.3), (0.3, 0, 0))):
            e, v = spin1_ring(5, 0, field=field).eigh()
            self.assertGreater(e[1] - e[0], 0.05)  # one ground state: its correlations are unique
            want = spin1_correlations(spin1_ring(5, 0, field=field), v[:, 0])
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
        # analytic: every spin is in m = 1.
        np.testing.assert_allclose(obs["spin_dot_corr"], [1.0, 1.0], atol=1e-9)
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
