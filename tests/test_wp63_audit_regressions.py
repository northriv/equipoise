"""
Regression tests of the WP63 repairs (V41-1 to V41-9): vacancies and `optimize_1d_ordering` in the sector and symmetry
solvers, the symmetry report of `analyze_model`, and the site numbers of the dynamics results.

The references come from `tests/exact_reference.py`, which imports nothing from the package.
"""

import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

import equipoise as eq
from equipoise.sectors import InterSectorOperator, SectorDecomposition, SectorResolvedThermalSolver
from equipoise.symmetry import SymmetryReducedSolver
from equipoise.verification import assert_falsifiable, within

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exact_reference import (  # noqa: E402
    CHI_EMU,
    KB_MEV_PER_K,
    R_GAS,
    FockModel,
    SpinCluster,
    boltzmann,
    chain_bonds,
    hop,
    kubo_susceptibility,
    number,
)

TOL = 1.0e-6  # both sides are full diagonalisations in double precision; the wrong answers below differ by more than 1e-3


def _beta(temperature):
    return 1.0 / (KB_MEV_PER_K * temperature)


def _mean(cluster, op, temperature):
    e, u = cluster.eigh()
    w = boltzmann(e, _beta(temperature))
    return complex(np.einsum("n,an,ab,bn->", w, u.conj(), op, u))


def _static(cluster, q, pos, temperature, axis=2, connected=False):
    """`<O^dag O>` with `O = N^(-1/2) sum_j exp(-i q r_j) S_j`; `pos` has one row per spin that is left."""
    op = sum(np.exp(-1j * np.dot(q, pos[k])) * cluster.spin(k, axis) for k in range(cluster.n)) / np.sqrt(cluster.n)
    out = _mean(cluster, op.conj().T @ op, temperature).real
    return out - (abs(_mean(cluster, op, temperature)) ** 2 if connected else 0.0)


def _static_from_sectors(dec, q, temperature):
    """The same number from the sectors, positions and momentum operator of the package."""
    op = InterSectorOperator.u1_spin_z_q(dec, q)
    eig = [np.linalg.eigh(s.build_dense_h_meV()) for s in dec.sectors]
    e0 = min(e[0] for e, _ in eig)
    w = [np.exp(-_beta(temperature) * (e - e0)) for e, _ in eig]
    z = sum(x.sum() for x in w)
    return sum(float((np.abs(b.build_dense_block() @ eig[b.src_index][1]) ** 2).sum(0) @ w[b.src_index]) for b in op.blocks) / z


class _Graph:
    """A connected graph of six spins with XXZ bonds and fields that `optimize_1d_ordering` reorders."""

    def __init__(self, seed, n=6):
        self.n, rng = n, np.random.default_rng([63, seed])
        for _ in range(200):
            path = rng.permutation(n)
            bonds = {frozenset((int(path[i]), int(path[i + 1]))) for i in range(n - 1)}
            while len(bonds) < n + 1:
                bonds.add(frozenset(int(x) for x in rng.choice(n, 2, replace=False)))
            self.bonds = [(*sorted(b), np.diag(rng.uniform(0.5, 1.6, 2)[[0, 0, 1]])) for b in sorted(bonds, key=sorted)]
            self.pos = np.c_[np.arange(n), rng.uniform(0.0, 0.6, n)]
            self.fields = np.c_[np.zeros((n, 2)), rng.uniform(-0.8, 0.8, n)]
            self.order = [int(x) for x in self.spec(ordering=True).to_spin_graph().mps_to_orig]
            if sum(o != i for i, o in enumerate(self.order)) >= n - 1:
                return
        raise RuntimeError("no graph was reordered")

    def spec(self, vac=None, ordering=False, fields=True):
        meta = {"metadata": {"local_fields": self.fields.tolist()}} if fields else {}
        return eq.SpinModelSpec(
            family="custom_spin_lattice", n_sites=self.n, site_positions=self.pos.tolist(), vacancy_sites=vac,
            custom_bonds=[(i, j, a.tolist()) for i, j, a in self.bonds], optimize_1d_ordering=ordering, **meta,
        )

    def own(self, vac=()):
        return SpinCluster(self.n, self.bonds, self.fields, vacancies=vac)


class TestWP63SectorDecomposition(unittest.TestCase):
    def test_vacancy_leaves_no_spin_behind(self):
        for seed, vac in ((1, (2,)), (2, (0, 4))):
            g = _Graph(seed)
            own, t, q = g.own(vac), 6.0, np.array([1.1, 0.7])
            dec = SectorDecomposition.from_spec(g.spec(vac))
            res = SectorResolvedThermalSolver(dec).solve([t])
            e, _ = own.eigh()
            w = boltzmann(e, _beta(t))
            entropy = -float(w @ np.log(w)) / own.n
            chi = CHI_EMU * kubo_susceptibility(own.eigh(), own.moment(2) * 2.0, own.moment(2) * 2.0, _beta(t)) / own.n
            # analytic: one idle spin per vacancy adds ln 2 to the entropy of the cluster, divided by the spins it then counts
            idle = (entropy * own.n + len(vac) * np.log(2.0)) / g.n
            with self.subTest(vac=vac):
                self.assertEqual(sum(s.dim for s in dec.sectors), 2**own.n)
                got = float(res.entropy_J_per_mol_K[0]) / R_GAS
                assert_falsifiable(lambda ref: within(abs(got - ref), TOL), entropy, idle, what="entropy per spin")
                self.assertTrue(within(abs(float(res.chi_kubo_tensor_emu_per_mol[0, 2, 2]) / chi - 1.0), TOL))
                self.assertTrue(within(abs(_static_from_sectors(dec, q, t) - _static(own, q, g.pos[own.active], t)), TOL))

    def test_internal_order_does_not_move_the_spins(self):
        for seed in (3, 4):
            g = _Graph(seed)
            own, t, q = g.own(), 5.0, np.array([1.3, 0.4])
            got = _static_from_sectors(SectorDecomposition.from_spec(g.spec(ordering=True)), q, t)
            right, moved = _static(own, q, g.pos, t), _static(own, q, g.pos[np.argsort(g.order)], t)
            with self.subTest(seed=seed):
                assert_falsifiable(lambda ref: within(abs(got - ref), TOL), right, moved, what="S^z(q) of a reordered graph")

    def test_ring_with_a_vacancy_keeps_its_positions(self):
        n, t = 7, 9.0
        for vac in ((2,), (1, 4)):
            own = SpinCluster(n, [(i, j, np.eye(3)) for i, j in chain_bonds(n, True)], vacancies=vac)
            spec = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, J=1.0, bc_x="periodic", vacancy_sites=vac)
            dec = SectorDecomposition.from_spec(spec)
            q = np.array([4.0 * np.pi / n])
            got = _static_from_sectors(dec, float(q[0]), t)
            right, squeezed = (_static(own, q, np.reshape(p, (-1, 1)), t) for p in (own.active, range(own.n)))
            with self.subTest(vac=vac):
                assert_falsifiable(lambda ref: within(abs(got - ref), TOL), right, squeezed, what="S^z(q) of a diluted ring")
        # custom_spin_lattice without explicit site_positions also keeps un-squeezed placeholder coordinates [0, 1, 3, ...]
        bonds_c = [(i, (i + 1) % n, 1.0) for i in range(n)]
        dec_c = SectorDecomposition.from_spec(
            eq.SpinModelSpec(family="custom_spin_lattice", n_sites=n, custom_bonds=bonds_c, vacancy_sites=(2,))
        )
        self.assertEqual(dec_c.site_positions.ravel().tolist(), [0.0, 1.0, 3.0, 4.0, 5.0, 6.0])
        # 3D hyperhoneycomb (2x2x2 = 32 sites with 16 vacancies -> 16 active spins <= 20, Kx=Ky=0, Kz=1) keeps 3D positions
        dec_hh = SectorDecomposition.from_spec(
            eq.SpinModelSpec(
                family="hyperhoneycomb_3d", l1=2, l2=2, l3=2, Kx=0.0, Ky=0.0, Kz=1.0, vacancy_sites=tuple(range(16))
            )
        )
        self.assertEqual(dec_hh.site_positions.shape, (16, 3))

    def test_orbital_numbers_of_a_reordered_graph(self):
        # own Green's function G_kk(i w_0) for mu = 0 in the full Fock space of four orbitals
        n, u, t = 4, 3.0, 12.0
        hops = [(0, 2, 1.1), (2, 1, 0.7), (1, 3, 1.4)]
        terms = [x for i, j, a in hops for s in (0, 1) for x in hop(2 * i + s, 2 * j + s, -a)]
        terms += [(u, number(2 * k) + number(2 * k + 1)) for k in range(n)]
        fock = FockModel(2 * n, terms)
        e, v = np.linalg.eigh(fock.hamiltonian())
        w = boltzmann(e, _beta(t))

        def greens(k):
            m = np.abs(v.conj().T @ fock.operator([(1.0, [(2 * k, False)])]) @ v) ** 2
            return complex((m * (w[:, None] + w[None, :]) / (1j * np.pi / _beta(t) + e[:, None] - e[None, :])).sum())

        spec = eq.SpinModelSpec(
            family="custom_fermion_lattice", n_sites=n, custom_hoppings=hops, U=u, n_up=2, n_down=2, optimize_1d_ordering=True
        )
        order = [int(x) for x in spec.to_fermion_graph().mps_to_orig]
        solver = SectorResolvedThermalSolver(SectorDecomposition.from_spec(spec))
        moved = [k for k in range(n) if order[k] != k and abs(greens(k) - greens(order[k])) > 1.0e-3]
        self.assertTrue(moved)
        for k in moved:
            got = complex(np.ravel(solver.solve_fermionic_greens([t], orbitals=[k], n_matsubara=1).greens_matsubara)[0])
            assert_falsifiable(lambda ref: within(abs(got - ref), TOL), greens(k), greens(order[k]), what=f"G of orbital {k}")

    def test_honeycomb_with_a_vacancy(self):
        # own bonds: A(r) = 2 (2 r1 + r2), B = A + 1; z in the cell, x to r + a1, y to r + a2
        def site(a, b):
            return 2 * ((a % 2) * 2 + b % 2)

        cells = [(a, b) for a in (0, 1) for b in (0, 1)]
        t, vac = 5.0, (3,)
        for family in ("kitaev_honeycomb", "jkgamma_j3", "kitaev_heisenberg"):
            kitaev = family == "kitaev_honeycomb"
            k = np.array([0.7, 1.1, 1.5]) if kitaev else np.zeros(3)
            bonds = []
            for a, b in cells:
                for c, (x, y) in enumerate(((a + 1, b), (a, b + 1), (a, b))):
                    bonds.append((site(a, b), site(x, y) + 1, np.diag((0.0 if kitaev else 0.9) + k * (np.arange(3) == c))))
            own = SpinCluster(8, bonds, vacancies=vac)
            kw = dict(Kx=k[0], Ky=k[1], Kz=k[2]) if kitaev else dict(K=0.0, J=0.9)
            dec = SectorDecomposition.from_spec(eq.SpinModelSpec(family=family, l1=2, l2=2, bc_x="periodic", bc_y="periodic", vacancy_sites=vac, **kw))
            res = SectorResolvedThermalSolver(dec).solve([t], compute_susceptibility=False)
            w = boltzmann(own.eigh()[0], _beta(t))
            entropy = -float(w @ np.log(w))
            got = float(res.entropy_J_per_mol_K[0]) / R_GAS
            with self.subTest(family=family):
                assert_falsifiable(
                    lambda ref: within(abs(got - ref), TOL), entropy / 7.0, (entropy + np.log(2.0)) / 8.0, what="entropy per spin"
                )
                self.assertEqual(dec.site_positions.shape, (7, 2))


class TestWP63SymmetrySolver(unittest.TestCase):
    GRID = dict(omegas_meV=np.linspace(-6.0, 6.0, 7), t_max_meV_inv=0.02, dt_meV_inv=0.02, observable="spin")

    def test_internal_order_does_not_move_the_spins(self):
        for seed in (5, 6):
            g = _Graph(seed)
            own, t, q = g.own(), 5.0, np.array([1.3, 0.4])
            res = SymmetryReducedSolver(g.spec(ordering=True)).solve_dynamical_correlations([t], q_vectors=[q.tolist()], **self.GRID)
            got = float(np.asarray(res.wightman_tensor_qt)[0, 2, 2, 0, 0].real)
            right, moved = (_static(own, q, p, t, connected=True) for p in (g.pos, g.pos[np.argsort(g.order)]))
            with self.subTest(seed=seed):
                assert_falsifiable(lambda ref: within(abs(got - ref), TOL), right, moved, what="S^z(q) of a reordered graph")

    def test_source_sites_count_the_full_lattice(self):
        g, vac, t = _Graph(7), (1,), 5.0
        own = g.own(vac)
        res = SymmetryReducedSolver(g.spec(vac)).solve_dynamical_correlations([t], q_vectors=[[1.0, 0.0]], **self.GRID)
        self.assertEqual(list(res.source_sites), own.active)
        self.assertEqual(list(res.site_numbers), own.active)
        rows = np.asarray(res.wightman_tensor_spacetime)[0, 2, 2, :, 0].real
        mean = [_mean(own, own.spin(k, 2), t).real for k in range(own.n)]
        for i, a in enumerate(res.source_sites):
            k = own.active.index(a)
            ref = [_mean(own, own.spin(j, 2) @ own.spin(k, 2), t).real - mean[j] * mean[k] for j in range(own.n)]
            self.assertTrue(within(float(np.abs(rows[i] - ref).max()), TOL))


class TestWP63SymmetryReport(unittest.TestCase):
    def _report(self, **kw):
        return eq.analyze_model(eq.SpinModelSpec(**kw))["symmetries"]

    def test_kramers_counts_the_spins_that_are_left(self):
        g = _Graph(8)
        for vac in (None, (0,), (1, 4)):
            left = 6 - len(vac or ())
            # analytic: Kramers' theorem, an odd number of spins 1/2 and time reversal
            self.assertEqual(eq.analyze_model(g.spec(vac, fields=False))["symmetries"]["kramers_degeneracy_guaranteed"], left % 2 == 1)
            for family, size in (("triangular_2d", dict(l1=3, l2=2)), ("kagome_2d", dict(l1=2, l2=1))):
                with self.subTest(family=family, vac=vac):
                    s = self._report(family=family, J=1.0, bc_x="open", bc_y="open", vacancy_sites=vac, **size)
                    self.assertTrue(s["time_reversal_invariant"])
                    self.assertEqual(s["kramers_degeneracy_guaranteed"], left % 2 == 1)  # analytic: Kramers' theorem

    def test_electrons(self):
        # analytic: U and hopping conserve the total spin and time reversal, a Zeeman field breaks both; Kramers' theorem holds
        # for an odd number of electrons with spin, never without spin
        ring = dict(l1=2, l2=2, boundary="open")
        for family, size in (("hubbard_1d", dict(n_sites=4)), ("hubbard_2d", ring), ("anderson_impurity_1d", dict(n_sites=4))):
            for n_up, n_down in ((2, 1), (2, 2)):
                s = self._report(family=family, t=1.0, U=4.0, n_up=n_up, n_down=n_down, **size)
                with self.subTest(family=family, electrons=n_up + n_down):
                    self.assertTrue(s["su2_spin_rotation_conserved"])
                    self.assertTrue(s["time_reversal_invariant"])
                    self.assertEqual(s["kramers_degeneracy_guaranteed"], (n_up + n_down) % 2 == 1)
        s = self._report(family="hubbard_1d", n_sites=4, t=1.0, U=4.0, n_up=2, n_down=1, hz=0.4)
        self.assertEqual([s["su2_spin_rotation_conserved"], s["time_reversal_invariant"], s["kramers_degeneracy_guaranteed"]], [False] * 3)
        for n in (4, 5):
            s = self._report(family="tv_chain_1d", n_sites=n, t=1.0, V=1.0, n_elec=2)
            self.assertEqual([s["time_reversal_invariant"], s["kramers_degeneracy_guaranteed"]], [True, False])
            self.assertEqual([s["su2_spin_rotation_conserved"], s["u1_conserved_spin_axes"]], [False, []])
        # custom_fermion_lattice without fixed n_elec (n_elec=None) does not crash and guarantees no Kramers doublet across all N
        s_gc = self._report(family="custom_fermion_lattice", n_sites=3, custom_hoppings=[(0, 1, 1.0), (1, 2, 1.0)], U=2.0)
        self.assertEqual([s_gc["su2_spin_rotation_conserved"], s_gc["time_reversal_invariant"], s_gc["kramers_degeneracy_guaranteed"]], [True, True, False])
        # A local field strictly on a removed vacancy site does not break time reversal or SU(2) of the remaining spins
        g = _Graph(8)
        vac_only_field = [[0.0, 0.0, 0.9 if i == 0 else 0.0] for i in range(6)]
        s_vf = eq.analyze_model(
            eq.SpinModelSpec(
                family="custom_spin_lattice",
                n_sites=6,
                custom_bonds=[(i, j, float(a[0, 0])) for i, j, a in g.bonds],
                vacancy_sites=(0,),
                metadata={"local_fields": vac_only_field},
            )
        )["symmetries"]
        self.assertEqual([s_vf["su2_spin_rotation_conserved"], s_vf["time_reversal_invariant"], s_vf["kramers_degeneracy_guaranteed"]], [True, True, True])


class TestWP63SiteNumbers(unittest.TestCase):
    def test_arrays_per_site_name_their_sites(self):
        g, t = _Graph(9), 5.0
        own, spec = g.own(), g.spec(ordering=True)
        grid = dict(q_vectors=[[0.9, 0.7]], omegas_meV=np.linspace(-8.0, 8.0, 9))
        steps = dict(t_max_meV_inv=0.02, dt_meV_inv=0.02)
        ground = own.eigh()[1][:, 0]
        spin = np.array([(ground.conj() @ own.spin(k, 2) @ ground).real for k in range(own.n)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cold = eq.run_zero_t_mps_dynamical_structure_factor(spec, method="exact_lanczos_ed", **grid)
            moving = eq.run_zero_t_mps_dynamical_structure_factor(spec, method="tdvp2", **grid, **steps)
            warm = eq.run_finite_t_spin_dynamics(spec, [t], method="exact_lehmann", observable="spin", source_sites=[2], **grid, **steps)
            sampled = eq.run_tpq_dynamical_correlations(spec, [t], observable="spin", n_samples=2, **grid, **steps)
        got = np.asarray(cold.audit["site_spin_expectation"])[:, 2]
        numbers = list(cold.audit["site_numbers"])
        assert_falsifiable(lambda o: within(float(np.abs(got - spin[o]).max()), 1.0e-5), numbers, list(range(own.n)), what="site_numbers at T = 0")
        self.assertEqual(sorted(moving.audit["site_numbers"]), list(range(own.n)))
        self.assertEqual(sorted(sampled.site_numbers), list(range(own.n)))
        mean = [_mean(own, own.spin(k, 2), t).real for k in range(own.n)]
        ref = np.array([_mean(own, own.spin(j, 2) @ own.spin(2, 2), t).real - mean[j] * mean[2] for j in range(own.n)])
        row = np.asarray(warm.wightman_tensor_spacetime)[0, 2, 2, 0, 0].real
        assert_falsifiable(
            lambda o: within(float(np.abs(row - ref[o]).max()), 1.0e-5), list(warm.site_numbers), list(range(own.n)), what="site_numbers at T > 0"
        )


if __name__ == "__main__":
    unittest.main()
