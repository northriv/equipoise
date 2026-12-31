"""Regression tests for the WP64 findings of the independent review and of the search that followed it.

- symmetry statements and norms of all model kinds against dense matrices (`V42-1`-`V42-8`, inputs that the first tests left out);
- `V42-11`: inputs that finite-temperature and other solvers lost (removed sites, g factors, the direction of a field);
- `V42-12`: functions that ignored the family of the specification.

The references are `exact_reference` (no import from the package) and the closed forms named in the tests.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import pickle
import sys
import tracemalloc
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402
from test_random_ed_tj import Model as ElectronsWithoutDoubleOccupancy  # noqa: E402
from test_wp59_audit_regressions import SMALL  # noqa: E402

from equipoise import SpinModelSpec, TJLatticeModel, analyze_model, run_experiment  # noqa: E402
from equipoise.lab import PauliSumTable, check_all_terms_commute, estimate_resources  # noqa: E402
from equipoise.symmetry import SymmetryReducedSolver, discover_symmetries  # noqa: E402

G_TENSOR = {"g_ab": 1.7, "g_c": 2.6}


def dense_symmetry(h_mat, spins, n_half):
    """(SU(2), conserved axes, time reversal, Kramers), the time-reversal-odd norm and the singular values of n -> [H, n.S]."""
    size = math.sqrt(len(h_mat))
    comm = np.array([(1j * (h_mat @ s - s @ h_mat)).ravel() / size for s in spins])
    e_y, v_y = np.linalg.eigh(spins[1])
    turn = (v_y * np.exp(1j * np.pi * e_y)) @ v_y.conj().T  # time reversal is exp(i pi S^y) times complex conjugation
    odd = float(np.linalg.norm(h_mat - turn @ h_mat.conj() @ turn.conj().T)) / 2 / size
    axes = [a for a, c in zip("xyz", comm) if np.linalg.norm(c) < 1e-10]
    tr = odd < 1e-10
    return (len(axes) == 3, axes, tr, tr and n_half % 2 == 1), odd, np.linalg.svd(comm, compute_uv=False)[::-1]


def reported(spec):
    s = analyze_model(spec)["symmetries"]
    keys = ("su2_spin_rotation_conserved", "u1_conserved_spin_axes", "time_reversal_invariant", "kramers_degeneracy_guaranteed")
    return tuple(s[k] for k in keys), s["time_reversal_odd_l2_norm"]


def total_spin(fock, orbitals):
    return [fock.operator([t for up, dn in orbitals for t in ref.fermion_spin(up, dn, k)]) for k in range(3)]


def zeeman(orbitals, fields):
    return [(-h * c, ops) for (up, dn), h in zip(orbitals, fields) for c, ops in ref.fermion_spin(up, dn, 2)]


def hubbard_chain(n, u, fields=None, periodic=False, eps=None):
    """`-sum (c^+ c + h.c.) + U sum n n - sum h_i S_i^z + sum eps_i n_i` as terms; spin up and down of site i are the modes 2i, 2i+1."""
    terms = []
    for i, j in ref.chain_bonds(n, periodic):
        terms += ref.hop(2 * i, 2 * j, -1.0) + ref.hop(2 * i + 1, 2 * j + 1, -1.0)
    for i in range(n):
        terms.append((u, ref.number(2 * i) + ref.number(2 * i + 1)))
        if eps is not None:
            terms += [(eps[i], ref.number(2 * i)), (eps[i], ref.number(2 * i + 1))]
    return terms + zeeman([(2 * i, 2 * i + 1) for i in range(n)], fields if fields is not None else [0.0] * n)


def two_layers(cells, hop, exchange, field=(0.0, 0.0, 0.0), layers=(0.0, 0.0), gone=(), dm=None, mu=0.0, electrons=None):
    """
    t-J model on an open chain of `cells` pairs of sites (site = 2 x + layer) without the sites `gone`. `hop` and `exchange`
    are the couplings along the chain and between the layers; `field` contains the g factors, `layers` are fields along z.
    """
    left = [i for i in range(2 * cells) if i not in gone]
    at = {old: new for new, old in enumerate(left)}
    legs = [(at[i], at[i + 2]) for i in left if i + 2 in at]
    rungs = [(at[i], at[i + 1]) for i in left if i % 2 == 0 and i + 1 in at]
    model = ElectronsWithoutDoubleOccupancy(
        len(left), {**dict.fromkeys(legs, hop[0]), **dict.fromkeys(rungs, hop[1])}, {**dict.fromkeys(legs, exchange[0]), **dict.fromkeys(rungs, exchange[1])}, {},
        np.full(len(left), -mu), np.array([np.asarray(field, float) + [0.0, 0.0, layers[i % 2]] for i in left]), dm={b: np.array(dm) for b in legs + rungs} if dm else {},
    )  # fmt: skip
    fock = ref.FockModel(2 * len(left), model.terms(), lambda b: all(b[i] + b[i + 1] < 2 for i in range(0, len(b), 2)) and electrons in (None, sum(b)))
    return fock, total_spin(fock, [(2 * i, 2 * i + 1) for i in range(len(left))])


class TestStatementsAgainstDenseMatrices(unittest.TestCase):
    def check_dense(self, spec, h_mat, spins, n_half, unit=1.0):
        want, odd, singular = dense_symmetry(h_mat, spins, n_half)
        found, norm = reported(spec)
        self.assertEqual(found, want)
        self.assertAlmostEqual(norm, unit * odd, delta=1e-9 * unit)
        return want, odd, singular

    def test_tj_fields_that_differ_and_g_tensors(self) -> None:
        """The z field per layer, the rows of g and the removed sites all enter; only the uniform part had been looked at."""
        turned = [[2.0, 0.6, 0.0], [0.6, 2.0, 0.0], [0.0, 0.0, 2.2]]  # couples a field along x to S^y
        seen = set()
        for field, layers, g, gone, dm in (
            ((0, 0, 0), (0.3, 0.3), {}, (), None),
            ((0, 0, 0), (0.3, -0.3), {}, (), None),
            ((0, 0, 0.2), (-0.2, -0.2), {}, (), None),  # the two fields cancel
            ((0, 0, 0), (0.3, 0.0), {}, (0, 2), None),  # both sites with the field are removed
            ((0, 0, 0), (0.3, 0.3), {}, (0,), None),
            ((0, 0.5, 0), (0.3, 0.3), {}, (0,), None),
            ((0.4, 0, 0), (0.0, 0.0), {"g_tensor_override": turned}, (), None),
            ((0.3, 0.4, 0.2), (0.0, 0.0), G_TENSOR, (), None),
            ((0, 0.4, 0), (0.0, 0.0), G_TENSOR, (), (0.0, 0.2, 0.0)),
            ((0, 0, 0), (0.0, 0.0), {}, (), (0.0, 0.0, 0.2)),
            ((0, 0, 0), (0.0, 0.0), {}, (), None),
        ):
            meta = {"layer_fields": layers} if any(layers) else {}
            meta.update({k: v for k, v in g.items() if k == "g_tensor_override"})
            tensor = np.array(turned) if "g_tensor_override" in g else np.diag([g.get("g_ab", 1.0)] * 2 + [g.get("g_c", 1.0)])
            spec = SpinModelSpec(
                family="tj_lattice", l1=2, l2=1, n_layers=2, t=1.0, J=0.4, t_perp=0.5, J_perp=0.3, n_elec=3 if not gone else 2,
                bc_x="open", B_cubic=field, vacancy_sites=gone, metadata=meta, Dm=dm or (0.0, 0.0, 0.0),
                **{k: v for k, v in g.items() if k != "g_tensor_override"},
            )  # fmt: skip
            fock, spins = two_layers(2, (1.0, 0.5), (0.4, 0.3), np.array(field, float) @ tensor, layers, gone, dm)
            with self.subTest(field=field, layers=layers, g=sorted(g), removed=gone, Dm=dm):
                want, *_ = self.check_dense(spec, fock.hamiltonian(), spins, 3 if not gone else 2)
                seen.add((want[0], len(want[1]), want[2]))
        self.assertGreaterEqual(len(seen), 4)  # the cases must cover different answers

    def test_electrons(self) -> None:
        """Hubbard, Anderson, Kondo and layered models: statements, norm, Kramers sign and singular values (in meV)."""
        one = [(2 * i, 2 * i + 1) for i in range(3)]
        ring = dict(family="hubbard_1d", n_sites=3, bc_x="periodic", t=1.0, U=3.0)
        impurity = dict(family="anderson_impurity_1d", n_sites=3, t=1.0, V_hyb=0.7, U=3.0, eps_f=-1.2)
        cells = dict(family="periodic_anderson_1d", n_sites=2, bc_x="open", t=1.0, V_hyb=0.7, U=3.0, eps_f=-1.2, t_f=0.0)
        kondo = dict(family="kondo_lattice_1d", n_sites=2, bc_x="open", t=1.0, J_K=1.3, J_H=0.4)
        kelvin = ref.KB_MEV_PER_K
        for n_up, n_down in ((2, 1), (1, 1)):
            count = dict(n_up=n_up, n_down=n_down)
            for h in (0.0, 0.3):
                cases = [
                    ("ring", dict(**ring, hz=h), hubbard_chain(3, 3.0, [h] * 3, periodic=True), one, 0),
                    ("ring without a site", dict(family="hubbard_1d", n_sites=4, bc_x="periodic", U=3.0, vacancy_sites=(1,), hz=h), hubbard_chain(3, 3.0, [h] * 3), one, 0),
                    ("impurity", dict(**impurity, hz_imp=h), self.impurity_terms(h), one, 0),
                    ("cells", dict(**cells, hz=h), self.cell_terms(h), [(2 * i, 2 * i + 1) for i in range(4)], 0),
                    ("Kondo", dict(**kondo, hz=h), self.kondo_terms(h), [(2 * i, 2 * i + 1) for i in range(4)], 2),
                ]
                for name, k, terms, orbitals, localized in cases:  # a localized spin is an orbital with exactly one electron, the last ones here
                    fock = ref.FockModel(2 * len(orbitals), terms, lambda b, m=localized: all(b[-2 * i - 1] + b[-2 * i - 2] == 1 for i in range(m)))
                    spec = SpinModelSpec(**k, **(count if name != "Kondo" else {"n_elec": n_up + n_down}))
                    with self.subTest(model=name, field=h, **count):
                        want, _, singular = self.check_dense(spec, fock.hamiltonian(), total_spin(fock, orbitals), n_up + n_down + localized)
                        found = discover_symmetries(spec, energy_unit="K")
                        self.assertEqual(found.kramers_sign, -1 if want[3] else 1)
                        self.assertEqual(found.time_reversal_conserved, want[2])
                        np.testing.assert_allclose(found.continuous_spin_commutator_singular_values_meV, kelvin * singular, atol=1e-12)
                        self.assertAlmostEqual(found.time_reversal_breaking_norm_meV, kelvin * dense_symmetry(fock.hamiltonian(), total_spin(fock, orbitals), 0)[1], delta=1e-12)

    @staticmethod
    def impurity_terms(h):
        """Site 0 is the impurity, sites 1 and 2 the bath."""
        terms = ref.hop(0, 2, -0.7) + ref.hop(1, 3, -0.7) + ref.hop(2, 4, -1.0) + ref.hop(3, 5, -1.0)
        terms += [(3.0, ref.number(0) + ref.number(1)), (-1.2, ref.number(0)), (-1.2, ref.number(1))]
        return terms + zeeman([(0, 1)], [h])

    @staticmethod
    def kondo_terms(h):
        """Two conduction orbitals (modes 0-3), and a localized spin at each of them (modes 4-7)."""
        terms = ref.hop(0, 2, -1.0) + ref.hop(1, 3, -1.0) + ref.exchange((4, 5), (6, 7), 0.4)
        terms += ref.exchange((0, 1), (4, 5), 1.3) + ref.exchange((2, 3), (6, 7), 1.3)
        return terms + zeeman([(0, 1), (2, 3), (4, 5), (6, 7)], [h] * 4)

    @staticmethod
    def cell_terms(h):
        """Two cells of a conduction orbital (even) and an f orbital (odd)."""
        terms = []
        for s in (0, 1):
            terms += ref.hop(s, 4 + s, -1.0) + ref.hop(s, 2 + s, 0.7) + ref.hop(4 + s, 6 + s, 0.7)
        for f in (2, 6):
            terms += [(3.0, ref.number(f) + ref.number(f + 1)), (-1.2, ref.number(f)), (-1.2, ref.number(f + 1))]
        return terms + zeeman([(0, 1), (2, 3), (4, 5), (6, 7)], [h] * 4)

    def test_layers_of_electrons(self) -> None:
        base = dict(family="multilayer_hubbard", l1=2, l2=1, n_layers=2, t=1.0, U=4.0, n_up=2, n_down=1)
        for hz, layers in ((0.0, (0.3, -0.3)), (0.2, (-0.2, 0.5)), (0.2, (-0.2, -0.2))):
            norm = reported(SpinModelSpec(**base, hz=hz, metadata={"layer_fields": list(layers)}))[1]
            # analytic: the odd part is -sum h_i S_i^z, and tr (S_i^z)^2 / 4 = 1/8 for one orbital; two sites per layer
            self.assertAlmostEqual(norm, math.sqrt(sum(2 * (hz + v) ** 2 for v in layers) / 8), places=9)

    def test_spins(self) -> None:
        """Fields per site, removed sites and a spin-1 chain with a removed site, also in another energy unit."""
        kelvin = ref.KB_MEV_PER_K
        bonds = [(i, i + 1, np.diag([1.0, 1.0, 1.0])) for i in range(3)]
        for name, fields, gone in (
            ("staggered", [[0.0, 0.0, 0.4 * (-1) ** i] for i in range(4)], ()),
            ("field on one site", [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], ()),
            ("field on the removed site", [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], (1,)),
            ("removed site", None, (1,)),
            ("no field", None, ()),
        ):
            spec = SpinModelSpec(
                family="heisenberg_xyz_chain", n_sites=4, bc_x="open", J=1.0, vacancy_sites=gone, metadata={"local_fields": fields} if fields else {}
            )
            cluster = ref.SpinCluster(4, bonds, fields if fields else (0.0, 0.0, 0.0), vacancies=gone)
            spins = [sum(cluster.spin(i, k) for i in range(cluster.n)) for k in range(3)]
            with self.subTest(model=name):
                self.check_dense(spec, cluster.hamiltonian(), spins, cluster.n)
        for gone, d_aniso, field in (((), 0.4, (0.0, 0.0, 0.3)), ((1,), 0.4, (0.3, 0.0, 0.2)), ((0, 3), 0.0, (0.2, -0.4, 0.1)), ((2,), 0.5, (0.0, 0.0, 0.0))):
            spec = SpinModelSpec(family="spin1_haldane_chain", n_sites=4, bc_x="open", J=1.0, D_aniso=d_aniso, B_cubic=field, vacancy_sites=gone)
            s_z = ref.spin_matrices(2)[2]
            cluster = ref.SpinCluster(4, bonds, field, two_s=2, onsite=[(i, d_aniso * s_z @ s_z) for i in range(4)], vacancies=gone)
            spins = [sum(cluster.spin(i, k) for i in range(cluster.n)) for k in range(3)]
            with self.subTest(spin=1, removed=gone, D=d_aniso, field=field):
                _, odd, singular = self.check_dense(spec, cluster.hamiltonian(), spins, 0)
                found = discover_symmetries(spec, energy_unit="K")
                np.testing.assert_allclose(found.continuous_spin_commutator_singular_values_meV, kelvin * singular, atol=1e-12)
                self.assertAlmostEqual(found.time_reversal_breaking_norm_meV, kelvin * odd, delta=1e-12)

    def test_products_of_four_spins_with_removed_sites(self) -> None:
        """A star or plaquette of the toric code that contains a removed spin is no term of the Hamiltonian."""
        from equipoise.lab import build_pauli_hamiltonian

        full = build_pauli_hamiltonian(SpinModelSpec(family="toric_code_2d", l1=2, l2=2))[0]
        axis = {(1, 0): 0, (1, 1): 1, (0, 1): 2}
        letters = [{q: axis[int(x[q]), int(z[q])] for q in np.flatnonzero(x | z)} for x, z in zip(full.x_bits, full.z_bits)]
        products = [(w * 2 ** len(ops), list(ops.items())) for w, ops in zip(full.signed_weights(), letters)]  # sigma = 2 S
        for gone, field in (((), 0.0), ((3,), 0.3), ((6, 3, 0), 0.3), ((3, 4, 2), 0.0), ((3, 4, 2), 0.3)):
            cluster = ref.SpinCluster(8, [], (0.0, 0.0, field), products=products, vacancies=gone)
            spins = [sum(cluster.spin(i, k) for i in range(cluster.n)) for k in range(3)]
            spec = SpinModelSpec(family="toric_code_2d", l1=2, l2=2, hz=field, vacancy_sites=gone)
            with self.subTest(removed=gone, field=field):
                want, *_ = self.check_dense(spec, cluster.hamiltonian(), spins, cluster.n)
                left = [ops for ops in letters if not set(ops) & set(gone)] + ([{q: 2} for q in cluster.active] if field else [])
                pairs = sum(sum(a[q] != b[q] for q in a if q in b) % 2 for i, a in enumerate(left) for b in left[:i])
                self.assertEqual(analyze_model(spec)["symmetries"]["num_anticommuting_term_pairs"], pairs)
                self.assertEqual(want[0], len(gone) == 3 and not left)  # no term is left without (3, 4, 2)

    def test_statements_do_not_depend_on_the_energy_unit(self) -> None:
        """Absolute tolerances called the rounding of large couplings a broken symmetry (1e6), and small fields no field (1e-9, 1e-12)."""
        kondo, hubbard = dict(family="kondo_lattice_1d", n_sites=3, n_elec=3), dict(family="hubbard_1d", n_sites=5, n_up=2, n_down=1)
        layers = dict(family="multilayer_hubbard_2d", l1=2, l2=1)
        for name, k, couplings in (
            ("Kondo", kondo, dict(t=1.0, J_K=1.3, hz=0.0)),
            ("Kondo, field", kondo, dict(t=1.0, J_K=1.3, hz=0.3)),
            ("Hubbard", hubbard, dict(t=0.7, U=3.3, V=0.4, hz=0.0)),
            ("Hubbard, small field", hubbard, dict(t=0.7, U=3.3, V=0.4, hz=0.05)),
            ("Hubbard, removed site", dict(**hubbard, bc_x="open", vacancy_sites=(0,)), dict(t=-0.47, V=-0.24, U=0.0, hz=0.08)),
            ("two layers, no field left", dict(**layers, n_layers=2, bc_x="periodic"), dict(t=0.32440610837932615, t_perp=-1.056388260987529, U=0.0, J_perp=1.0382170328310907, V_perp=-1.0661207384263642, hz=0.8567130875690805)),
            ("three layers", dict(**layers, n_layers=3, bc_x="open", n_up=1, n_down=2), dict(t=0.4035800358172734, t_perp=0.0, U=1.4778715626754306, J_perp=-1.3506815988779173, V_perp=0.6785788448771228)),
            ("impurity, field", dict(family="anderson_impurity_1d", n_sites=4, n_up=2, n_down=2), dict(t=1.0, V_hyb=0.7, U=3.0, eps_f=-1.2, U_bath=0.3, hz_imp=0.2)),
            ("t-J, small field", dict(family="tj_lattice", l1=3, l2=1, n_elec=2), dict(t=1.0, J=0.4, hz=0.05)),
            ("spin 1, field", dict(family="spin1_haldane_chain", n_sites=4), dict(J=1.0, D_aniso=0.3, hz=0.2)),
            ("XXZ", dict(family="heisenberg_xyz_chain", n_sites=5), dict(Jx=1.0, Jy=1.0, Jz=0.6, hz=0.0)),
        ):  # fmt: skip

            def statements(scale):
                fields = {"metadata": {"layer_fields": [-scale * couplings["hz"]] * 2}} if name.endswith("left") else {}
                spec = SpinModelSpec(**k, **fields, **{c: v * scale for c, v in couplings.items()})
                s = analyze_model(spec)["symmetries"]
                out = [s[key] for key in ("su2_spin_rotation_conserved", "u1_conserved_spin_axes", "time_reversal_invariant", "kramers_degeneracy_guaranteed")]
                if spec.family != "tj_lattice":
                    d = discover_symmetries(spec)
                    out += [d.continuous_spin_symmetry, d.time_reversal_conserved, d.kramers_sign]
                return out

            want = statements(1.0)
            for scale in (1e6, 1e-9, 1e-12):
                with self.subTest(model=name, scale=scale):
                    self.assertEqual(statements(scale), want)
            field = couplings.get("hz", 0.0) or couplings.get("hz_imp", 0.0)
            self.assertEqual(want[2], name.endswith("left") or field == 0.0)  # time reversal: any remaining field breaks it


class TestLargeModels(unittest.TestCase):
    def test_more_than_512_qubits(self) -> None:
        chain = dict(family="heisenberg_xyz_chain", n_sites=600, J=1.0)
        self.assertEqual(reported(SpinModelSpec(**chain))[0][:3], (True, ["x", "y", "z"], True))
        found, norm = reported(SpinModelSpec(**chain, hz=0.3, g_ab=1.0, g_c=1.0, mu_b=1.0))
        self.assertEqual(found[:3], (False, ["z"], False))
        self.assertAlmostEqual(norm, 0.3 * math.sqrt(600) / 2, places=8)  # analytic: tr (S^z)^2 / 2 = 1/4 for each spin

    def test_resources_beyond_the_range_of_floats(self) -> None:
        """`4 ** L` and `3 ** L` ended in an OverflowError, also from the command line."""
        for family, size in (("kondo_lattice_1d", dict(n_sites=400)), ("spin1_haldane_chain", dict(n_sites=700, J=1.0)), ("tj_lattice", dict(l1=1100, l2=1))):
            with self.subTest(family=family):
                self.assertFalse(estimate_resources(SpinModelSpec(family=family, **size), solver="ed")["eligible"])

    def test_memory_of_the_commutation_check(self) -> None:
        """Pairs of terms are compared in blocks: 9000 terms need 81 million comparisons, 650 MB if all are kept at once."""
        rng = np.random.default_rng(5)
        letters = rng.integers(0, 4, (9000, 24)).astype(np.uint8)
        table = PauliSumTable(24, letters & 1, letters >> 1, np.zeros(9000, np.uint8), np.ones(9000))
        tracemalloc.start()
        try:
            _, pairs = check_all_terms_commute(table)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        x, z = (letters[:300] & 1).astype(int), (letters[:300] >> 1).astype(int)
        few = PauliSumTable(24, letters[:300] & 1, letters[:300] >> 1, np.zeros(300, np.uint8), np.ones(300))
        self.assertEqual(check_all_terms_commute(few)[1], int(np.triu((x @ z.T + z @ x.T) % 2).sum()))
        self.assertAlmostEqual(pairs / (9000 * 8999 / 2), 0.5, delta=0.01)  # analytic: half of the pairs of random strings anticommute
        self.assertLess(peak, 3e8)


class TestFluxes(unittest.TestCase):
    def test_all_kinds_of_hyperhoneycomb_loops(self) -> None:
        """Every closed walk of ten bonds is a conserved loop; the graph is searched here without the loop templates."""
        from equipoise.lab import _hyperhoneycomb_loop_bits, build_pauli_hamiltonian

        size = 6  # a loop around the torus has at least 2 * 6 bonds
        spec = SpinModelSpec(family="hyperhoneycomb_3d", l1=size, l2=size, l3=size, K=1.0)
        table = build_pauli_hamiltonian(spec)[0]
        near: dict[int, list[int]] = {}
        for row in table.x_bits | table.z_bits:
            i, j = (int(q) for q in np.flatnonzero(row))
            near.setdefault(i, []).append(j)
            near.setdefault(j, []).append(i)

        def loops_through(start):
            found, walks = set(), [(start,)]
            for _ in range(9):
                walks = [w + (j,) for w in walks for j in near[w[-1]] if j not in w]
            for w in walks:
                if start in near[w[-1]]:
                    found.add(frozenset(w))
            return found

        x_rows, z_rows = _hyperhoneycomb_loop_bits(spec)
        rows = [frozenset(int(q) for q in np.flatnonzero(r)) for r in (x_rows | z_rows)]
        self.assertEqual(len(rows), size**3 * 4)
        for start in (0, 1, 2, 3):  # the four sites of one cell
            want = loops_through(start)
            self.assertEqual(len(want), 10)  # ref: vertex symbol 10_2.10_4.10_4 of the ths net (O'Keeffe et al., Acc. Chem. Res. 41, 1782)
            self.assertEqual({r for r in rows if start in r}, want)

    def test_mean_and_maximum(self) -> None:
        base = dict(family="kitaev_honeycomb", l1=4, l2=3, K=1.0, bc_x="periodic", bc_y="periodic")
        fields = np.zeros((24, 3))
        fields[5, 2] = 0.4
        s = analyze_model(SpinModelSpec(**base, metadata={"local_fields": fields.tolist()}))["symmetries"]
        # analytic: the site lies on three of the 12 hexagons, S^z anticommutes with two of them, |[h S^z, W]| = h
        self.assertAlmostEqual(s["max_flux_commutator_hs_norm"], 0.4, places=9)
        self.assertAlmostEqual(s["mean_flux_commutator_hs_norm"], 2 * 0.4 / 12, places=9)


class TestReductionRecord(unittest.TestCase):
    def test_only_symmetries_of_the_blocks_are_named(self) -> None:
        from equipoise.provenance import _reduction_description

        for spec, words, absent in (
            (dict(family="hubbard_1d", n_sites=3, U=4.0, n_elec=3, hz=0.3), (), ("U(1)", "time reversal")),
            (dict(family="hubbard_1d", n_sites=3, U=4.0, n_elec=3), (), ("SU(2)", "U(1)", "time reversal")),
            (dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0, bc_x="periodic"), ("SU(2)", "translations"), ("U(1)", "time reversal")),
            (dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0, bc_x="periodic", hz=0.3), ("U(1)", "translations"), ("SU(2)", "time reversal")),
        ):
            solver = SymmetryReducedSolver(SpinModelSpec(**spec))
            dec = solver.thermo_decomposition
            used = _reduction_description(solver.discovery, dec.certificate, dec.blocks)["symmetries_used"]
            with self.subTest(family=spec["family"]):
                self.assertEqual(bool(used), bool(words))
                for word in words:
                    self.assertTrue(any(word in u for u in used), used)
                for word in absent:
                    self.assertFalse(any(word in u for u in used), used)


class TestRemovedSites(unittest.TestCase):
    """`V42-11`: an electron model without a site was solved as if the site were there."""

    def reference(self, eps, hz, count, beta):
        """Sites 0, 1, 3 of an open chain of four with t' = 0.4 between second neighbours, U = 3, V = 0.5 (site 2 is removed)."""
        terms = hubbard_chain(3, 3.0, [hz] * 3, eps=eps)[8:]  # without the hopping of the open chain of three
        for i, j, t in ((0, 1, 1.0), (1, 2, 0.4)):
            terms += ref.hop(2 * i, 2 * j, -t) + ref.hop(2 * i + 1, 2 * j + 1, -t)
        terms += ref.density_density((0, 1), (2, 3), 0.5)
        fock = ref.FockModel(6, terms, lambda b: (sum(b[::2]), sum(b[1::2])) in count)
        eig = fock.eigh()
        out = ref.thermal_scalars(eig[0], beta)

        def mean(ops):
            return ref.thermal_average(eig, fock.operator(ops), beta)

        out["density"] = [mean([(1.0, ref.number(2 * i)), (1.0, ref.number(2 * i + 1))]) for i in range(3)]
        out["double"] = sum(mean([(1.0, ref.number(2 * i) + ref.number(2 * i + 1))]) for i in range(3)) / 3
        out["spin"] = mean(ref.exchange((0, 1), (2, 3), 1.0))
        s_z = fock.operator([t for i in range(3) for t in ref.fermion_spin(2 * i, 2 * i + 1, 2)])
        out["chi"] = ref.kubo_susceptibility(eig, s_z, s_z, beta) / 3 * ref.CHI_EMU
        return out

    def test_electron_solvers_at_finite_temperature(self) -> None:
        from equipoise.tpq import run_fermion_ftlm_thermodynamics as ftlm
        from equipoise.tpq import run_fermion_tpq_thermodynamics as tpq

        temperature, g_c = 20.0, 2.6
        beta = 1.0 / (ref.KB_MEV_PER_K * temperature)
        base = dict(family="hubbard_1d", n_sites=4, bc_x="open", t=1.0, t_prime=0.4, U=3.0, V=0.5, vacancy_sites=(2,), n_up=2, n_down=1)
        for hz in (0.0, 0.25):
            spec = SpinModelSpec(**base, impurity_site=3, V_imp=-0.6, hz=hz, g_ab=1.7, g_c=g_c)
            fixed = self.reference([0.0, 0.0, -0.6], g_c * hz, [(2, 1)], beta)
            all_sz = self.reference([0.0, 0.0, -0.6], g_c * hz, [(k, 3 - k) for k in range(4)], beta)
            for name, want, run in (
                ("tpq", fixed, lambda s, **k: tpq(s, [temperature], method="exact_sector", **k)),
                ("tpq, Python", fixed, lambda s, **k: tpq(s, [temperature], method="exact_sector", use_cpp=False, **k)),
                ("ftlm, one sector", fixed, lambda s, **k: ftlm(s, [temperature], ensemble="fixed_sector", **k)),
                ("ftlm, fixed number", all_sz, lambda s, **k: ftlm(s, [temperature], ensemble="canonical_n", **k)),
            ):
                with self.subTest(solver=name, hz=hz):
                    r = run(spec, spin_probe_bonds=[(0, 1)])
                    self.assertEqual(r.n_orbitals, 3)
                    self.assertAlmostEqual(float(r.internal_energy_per_orbital_meV[0]), want["U"] / 3, places=9)
                    self.assertAlmostEqual(float(r.specific_heat_J_per_mol_K[0]), ref.R_GAS * want["C"] / 3, places=8)
                    self.assertAlmostEqual(float(r.canonical_entropy_J_per_mol_K[0]), ref.R_GAS * want["S"] / 3, places=8)
                    np.testing.assert_allclose(r.orbital_density[0], np.insert(want["density"], 2, 0.0), atol=1e-9)  # 0 at the removed site
                    self.assertAlmostEqual(float(r.double_occupancy[0]), want["double"], places=9)
                    self.assertAlmostEqual(float(r.spin_bond_corr[0, 0]), want["spin"], places=9)
                    if name.startswith("ftlm"):  # the g factor of the specification, 2.0 had been used
                        self.assertAlmostEqual(float(r.chi_spin_zz_emu_per_mol_orb[0]), g_c**2 * want["chi"] if name.endswith("number") else 0.0, places=9)
                        self.assertEqual(r.density_corr_raw.shape[1:], (4, 4))
                        self.assertEqual(float(np.abs(r.density_corr_raw[0, 2]).max()), 0.0)
                    with self.assertRaisesRegex(ValueError, "removed site"):
                        run(spec, spin_probe_bonds=[(1, 2)])
        self.assertGreater(abs(fixed["U"] - all_sz["U"]), 1e-3)

    def test_ground_state_per_site(self) -> None:
        """Energy, doping and double occupancy per site counted the removed site; spin models had not."""
        base = dict(family="hubbard_1d", n_sites=4, bc_x="open", t=1.0, t_prime=0.4, U=3.0, V=0.5, vacancy_sites=(2,), n_up=2, n_down=1)
        want = self.reference(None, 0.0, [(2, 1)], 500.0)  # so cold that only the ground state counts
        for solver in ("ed", "mps"):
            with self.subTest(solver=solver):
                o = run_experiment(SpinModelSpec(**base), solver=solver, compute_gap=False)["observables"]
                self.assertAlmostEqual(o["energy_per_site"], want["U"] / 3, places=8)
                self.assertAlmostEqual(o["double_occupancy"], want["double"], places=6)
                self.assertAlmostEqual(o["hole_doping"], 0.0, places=9)  # definition: three electrons on three sites

    def test_symmetry_solver(self) -> None:
        """The removed site of a Hubbard model was a free atom with four states; the energy per site of a spin-1 chain counted it."""
        want = ref.FockModel(6, hubbard_chain(3, 3.0)).eigh()[0]
        solver = SymmetryReducedSolver(SpinModelSpec(family="hubbard_1d", n_sites=4, bc_x="periodic", U=3.0, vacancy_sites=(1,), n_up=2, n_down=1))
        np.testing.assert_allclose(np.sort(solver.full_spectrum_meV()), want, atol=1e-11)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the lowest state of all particle numbers
            self.assertAlmostEqual(solver.solve_ground_state()["ground_energy_per_site_meV"], want[0] / 3, places=11)
        temperature = 15.0
        beta = 1.0 / (ref.KB_MEV_PER_K * temperature)
        chain = ref.SpinCluster(4, [(i, i + 1, np.eye(3)) for i in range(3)], (0.0, 0.0, 0.4), two_s=2, vacancies=(1,))
        exact = ref.thermal_scalars(chain.eigh()[0], beta)
        solver = SymmetryReducedSolver(SpinModelSpec(family="spin1_haldane_chain", n_sites=4, bc_x="open", J=1.0, B_cubic=(0.0, 0.0, 0.4), vacancy_sites=(1,)))
        found = solver.solve_thermodynamics([temperature])
        self.assertAlmostEqual(float(found["internal_energy_per_site_meV"][0]), exact["U"] / 3, places=10)
        self.assertAlmostEqual(float(found["free_energy_per_site_meV"][0]), exact["F"] / 3, places=10)
        self.assertTrue(solver.thermo_decomposition.certificate.dimension_sum_verified)
        self.assertEqual(solver.discovery.total_hilbert_dim, 27)


class TestMomentsAtFiniteTemperature(unittest.TestCase):
    """`V42-11`: the g factor and the direction of a field were lost on the way to the magnetization."""

    def test_g_factor_of_one(self) -> None:
        """`g_ab=1, g_c=1` given to the constructor became g = 2: the susceptibility was four times too large."""
        from equipoise.classical_mc import run_classical_spin_mc
        from equipoise.ftlm import run_ftlm_thermodynamics
        from equipoise.purification import run_purification_thermodynamics
        from equipoise.sectors import SectorDecomposition, SectorResolvedThermalSolver
        from equipoise.sse_qmc import run_sse_thermodynamics

        temperature = 30.0
        beta = 1.0 / (ref.KB_MEV_PER_K * temperature)
        cluster = ref.SpinCluster(4, [(i, i + 1, np.eye(3)) for i in range(3)])
        s_z = sum(cluster.spin(i, 2) for i in range(4))
        unit = ref.CHI_EMU * ref.kubo_susceptibility(cluster.eigh(), s_z, s_z, beta) / 4  # for g = 1
        base = dict(family="heisenberg_xyz_chain", n_sites=4, bc_x="open", J=1.0)
        for given, g in ((dict(g_ab=1.0, g_c=1.0), 1.0), (dict(g_c=1.0), 1.0), (dict(g_ab=2.6, g_c=2.6), 2.6), ({}, 2.0)):  # definition: 2 if none is given
            spec = SpinModelSpec(**base, **given)
            for name, model in (("given", spec), ("read back", SpinModelSpec.from_dict(spec.to_dict())), ("changed", spec.with_param("J", 1.0))):
                with self.subTest(g=given, spec=name):
                    chi = run_ftlm_thermodynamics(model, [temperature], method="exact_full").chi_kubo_tensor_emu_per_mol
                    np.testing.assert_allclose(np.diag(chi[0]), g**2 * unit, rtol=1e-9)
            with self.subTest(g=given):
                chi = SectorResolvedThermalSolver(SectorDecomposition.from_spec(spec)).solve([temperature]).chi_kubo_tensor_emu_per_mol
                np.testing.assert_allclose(np.diag(chi[0]), g**2 * unit, rtol=1e-9)
                chi = SymmetryReducedSolver(spec).solve_thermodynamics([temperature])["chi_spin_emu_per_mol"]
                np.testing.assert_allclose(np.diag(np.asarray(chi)[0]), g**2 * unit, rtol=1e-9)
                chi = run_purification_thermodynamics(spec, [temperature], chi_max=16).chi_kubo_tensor_emu_per_mol
                np.testing.assert_allclose(np.diag(chi[0]), g**2 * unit, rtol=1e-4)  # Trotter steps of the imaginary time
        one, two = SpinModelSpec(**base, g_ab=1.0, g_c=1.0), SpinModelSpec(**base)
        for name, run in (
            ("classical", lambda s: run_classical_spin_mc(s, [temperature], n_therm=50, n_sweeps=100, seed=3).chi_iso_emu_per_mol[0]),
            ("sse", lambda s: run_sse_thermodynamics(s, [temperature], n_therm=50, n_sweeps=100, seed=3).chi_parallel_emu_per_mol[0]),
        ):
            with self.subTest(solver=name):
                self.assertAlmostEqual(float(run(two) / run(one)), 4.0, places=9)  # definition: chi ~ g^2, the same random numbers

    def test_tj_magnetization_follows_the_field(self) -> None:
        """A field along y gave a moment along x, whatever the g factors; fields per layer and removed sites enter as well."""
        from equipoise.purification import run_purification_thermodynamics

        temperature = 20.0
        beta = 1.0 / (ref.KB_MEV_PER_K * temperature)
        for field, g, layers, gone in (
            ((0.0, 0.5, 0.0), {}, (0.0, 0.0), ()),
            ((0.3, 0.4, 0.2), G_TENSOR, (0.0, 0.0), ()),
            ((0.0, 0.4, 0.0), G_TENSOR, (0.3, -0.1), (0,)),
        ):
            size = dict(l1=1, l2=1, n_layers=2) if not gone else dict(l1=2, l2=1, n_layers=2)
            spec = SpinModelSpec(
                family="tj_lattice", **size, t=1.0, J=0.5, t_perp=0.4, J_perp=0.3, mu=0.4, bc_x="open", B_cubic=field, vacancy_sites=gone,
                metadata={"layer_fields": layers} if any(layers) else {}, **g,
            )  # fmt: skip
            g_h = np.array([g.get("g_ab", 1.0)] * 2 + [g.get("g_c", 1.0)])  # the field term, mu_b g B
            g_m = np.array([g.get("g_ab", 2.0)] * 2 + [g.get("g_c", 2.0)])  # the moment, 2 without a g factor
            fock, spins = two_layers(size["l1"], (1.0, 0.4), (0.5, 0.3), np.array(field) * g_h, layers, gone, mu=0.4)
            n = fock.n_modes // 2
            moment = [g_m[k] * ref.thermal_average(fock.eigh(), spins[k], beta) / n for k in range(3)]
            chi = [[g_m[a] * g_m[b] * ref.kubo_susceptibility(fock.eigh(), spins[a], spins[b], beta) / n for b in range(3)] for a in range(3)]
            with self.subTest(field=field, g=g, layers=layers, removed=gone), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = run_purification_thermodynamics(spec, [temperature], chi_max=27)
                self.assertAlmostEqual(float(r.internal_energy_per_site_meV[0]), ref.thermal_scalars(fock.eigh()[0], beta)["U"] / n, delta=2e-5)
                np.testing.assert_allclose(r.magnetization_per_site_muB[0], moment, atol=2e-5)
                np.testing.assert_allclose(np.asarray(r.chi_kubo_tensor_emu_per_mol)[0], ref.CHI_EMU * np.array(chi), atol=2e-4 * ref.CHI_EMU * np.max(chi))
                self.assertGreater(abs(moment[1]), 0.05)  # the direction matters here


    def test_tj_susceptibility(self) -> None:
        """`run_tj_thermodynamics` used g = 2, and the comparison of solvers the column of the g tensor in place of its row."""
        from equipoise.cross_check import compare_finite_t_solvers
        from equipoise.tj_model import run_tj_thermodynamics

        temperature = 12.0
        beta = 1.0 / (ref.KB_MEV_PER_K * temperature)
        turned = np.array([[2.0, 0.6, 0.3], [0.0, 1.8, -0.2], [0.5, -0.4, 2.2]])
        for name, cells, k, g_z, field, layers in (
            ("g factors", 2, dict(**G_TENSOR, hz=0.2), (0.0, 0.0, 2.6), (0.0, 0.0, 0.2 * 2.6), (0.0, 0.0)),
            ("no g factor", 2, {}, (0.0, 0.0, 2.0), (0.0, 0.0, 0.0), (0.0, 0.0)),
            ("g tensor", 1, dict(metadata={"g_tensor_override": turned}), turned[2], (0.0, 0.0, 0.0), (0.0, 0.0)),
            ("transverse field", 1, dict(B_cubic=(0.4, 0.0, 0.0), metadata={"layer_fields": (0.9, 0.5)}), (0.0, 0.0, 2.0), (0.4, 0.0, 0.0), (0.9, 0.5)),
        ):
            electrons = 2 * cells - 1
            base = dict(family="tj_lattice", l1=cells, l2=1, n_layers=2, t=1.0, J=0.5, t_perp=0.4, J_perp=0.3, n_elec=electrons, bc_x="open")
            fock, spins = two_layers(cells, (1.0, 0.4), (0.5, 0.3), field, layers, electrons=electrons)
            moment = sum(g * s for g, s in zip(g_z, spins))
            want = ref.CHI_EMU * ref.kubo_susceptibility(fock.eigh(), moment, moment, beta) / (2 * cells)
            with self.subTest(case=name), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                spec = SpinModelSpec(**base, **k)
                accuracy = 1e-9 if name != "transverse field" else 2e-4  # purification with a difference of two fields
                self.assertAlmostEqual(float(run_tj_thermodynamics(spec, [temperature], chi_max=81).chi_spin_zz_emu_per_mol[0]) / want, 1.0, delta=accuracy)
                if name == "g tensor":
                    found = compare_finite_t_solvers(spec, [temperature], solvers=("sector_exact", "purification"), chi_max=81).runs
                    self.assertAlmostEqual(found["sector_exact"]["chi_zz_emu_per_mol"][0] / want, 1.0, delta=1e-9)
                    self.assertAlmostEqual(found["purification"]["chi_zz_emu_per_mol"][0] / want, 1.0, delta=2e-4)


class TestOneFamilyOnly(unittest.TestCase):
    """`V42-12`: a specification of another family was solved as a t-J, Kondo or other model with default couplings."""

    CONVERSIONS = {
        "to_spin_graph": ("custom_spin_lattice",),
        "to_fermion_graph": ("custom_fermion_lattice",),
        "to_multilayer_hubbard_model": ("multilayer_hubbard_2d",),
        "to_tj_model": ("tj_lattice",),
        "to_kondo_lattice_model": ("kondo_lattice_1d",),
        "to_periodic_anderson_model": ("periodic_anderson_1d",),
        "to_impurity_model": ("anderson_impurity_1d",),
        "to_boson_model": ("bose_hubbard_1d",),
        "to_spin1_model": ("spin1_haldane_chain",),
    }

    def test_conversions(self) -> None:
        for name, own in self.CONVERSIONS.items():
            for family, base in SMALL.items():
                spec = SpinModelSpec(family=family, **base)
                with self.subTest(conversion=name, family=family):
                    if family in own:
                        getattr(spec, name)()
                    else:
                        with self.assertRaisesRegex(ValueError, "needs a specification of family"):
                            getattr(spec, name)()

    def test_solver_of_the_tj_model(self) -> None:
        from equipoise.tj_model import run_tj_thermodynamics

        with self.assertRaisesRegex(ValueError, "not 'kondo_lattice_1d'"):
            run_tj_thermodynamics(SpinModelSpec(family="kondo_lattice_1d", n_sites=2), [20.0])
        spec = SpinModelSpec(family="tj_lattice", l1=1, l2=1, n_layers=2, t_perp=1.0, J_perp=0.4, n_elec=1, metadata={"layer_fields": (0.3, -0.1)})
        back = spec.to_tj_model().to_spec()  # the fields of the layers had been lost here
        self.assertEqual(back.to_tj_model().site_hz.tolist(), [0.3, -0.1])
        # Two of four sites are left in the upper layer and one in the lower: no specification holds these three fields
        gone = SpinModelSpec(
            family="tj_lattice", l1=2, l2=1, n_layers=2, t_perp=1.0, n_elec=1, vacancy_sites=(0,), metadata={"layer_fields": (0.3, -0.1)}
        ).to_tj_model()  # fmt: skip
        self.assertIsInstance(gone, TJLatticeModel)
        with self.assertRaisesRegex(ValueError, "differ from site to site"):
            gone.to_spec()


class TestFieldScans(unittest.TestCase):
    def test_a_replaced_field_is_named(self) -> None:
        from equipoise.plateaus import scan_field_magnetization, solve_magnetization_plateaus

        chain = dict(family="heisenberg_xyz_chain", n_sites=4, bc_x="open", J=1.0)
        plain, given = SpinModelSpec(**chain), SpinModelSpec(**chain, hz=0.7)
        with self.assertWarnsRegex(UserWarning, "is not used: the scanned field replaces it"):
            with_field = scan_field_magnetization(given, [0.0, 1.5])
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            without = scan_field_magnetization(plain, [0.0, 1.5])
        self.assertEqual(with_field["energies"], without["energies"])
        notes = solve_magnetization_plateaus(given, field_grid_h=[0.0, 1.5]).guardrail_warnings
        self.assertTrue(any("is not used" in note for note in notes))
        self.assertFalse(any("is not used" in note for note in solve_magnetization_plateaus(plain, field_grid_h=[0.0, 1.5]).guardrail_warnings))

    def test_spin_1_in_zero_field(self) -> None:
        """A chain with a total spin had the magnetization -1 (ferromagnet) or -1/3 (three sites) in zero field."""
        from equipoise.plateaus import scan_field_magnetization

        for n, j, polarized in ((4, -1.0, 1.0), (3, 1.0, 1.0 / 3.0)):
            with self.subTest(n=n, J=j):
                m = scan_field_magnetization(SpinModelSpec(family="spin1_haldane_chain", n_sites=n, J=j, bc_x="open"), [-0.2, 0.0, 0.2])
                np.testing.assert_allclose(m["magnetization_m_over_msat"], [-polarized, 0.0, polarized], atol=1e-9)

    def test_electrons_change_their_spin(self) -> None:
        """The lowest S^z in every field at the same number of electrons; only the S^z of the specification had been solved."""
        from equipoise.plateaus import scan_field_magnetization

        dense, fields = TestStatementsAgainstDenseMatrices, [0.0, 0.4, 1.1, 2.0, 5.0]
        three, four = ([(2 * i, 2 * i + 1) for i in range(n)] for n in (3, 4))
        square = [term for s in (0, 1) for i, j, t in ((0, 4, 1.0), (2, 6, 1.0), (0, 2, 0.6), (4, 6, 0.6)) for term in ref.hop(i + s, j + s, -t)]
        square += [(4.0, ref.number(2 * i) + ref.number(2 * i + 1)) for i in range(4)] + zeeman(four, [0.3, -0.2] * 2)
        graph = dict(family="custom_fermion_lattice", n_sites=3, U=3.0, custom_hoppings=((0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)))
        cases = [
            ("ring", dict(family="hubbard_1d", n_sites=3, bc_x="periodic", U=3.0, n_up=2, n_down=1), hubbard_chain(3, 3.0, periodic=True), three, 0, 3),
            ("graph", dict(**graph, n_elec=4, two_sz=0), hubbard_chain(3, 3.0, periodic=True), three, 0, 4),
            ("ring without a site", dict(family="hubbard_1d", n_sites=4, bc_x="periodic", U=3.0, vacancy_sites=(1,), n_elec=2), hubbard_chain(3, 3.0), three, 0, 2),
            ("impurity", dict(family="anderson_impurity_1d", n_sites=3, V_hyb=0.7, U=3.0, eps_f=-1.2, n_up=1, n_down=2), dense.impurity_terms(0.0), three, 0, 3),
            ("cells", dict(family="periodic_anderson_1d", n_sites=2, bc_x="open", V_hyb=0.7, U=3.0, eps_f=-1.2, t_f=0.0, n_elec=5), dense.cell_terms(0.0), four, 0, 5),
            ("Kondo", dict(family="kondo_lattice_1d", n_sites=2, bc_x="open", J_K=1.3, J_H=0.4, n_elec=2, two_sz=2), dense.kondo_terms(0.0), four, 2, 4),
            ("layers", dict(family="multilayer_hubbard", l1=2, l2=1, n_layers=2, U=4.0, t_perp=0.6, n_elec=3, metadata={"layer_fields": [0.3, -0.2]}), square, four, 0, 3),
        ]  # fmt: skip
        spins = set()
        for name, k, terms, orbitals, localized, electrons in cases:
            keep = lambda b, m=localized, n=electrons: sum(b) == n and all(b[-2 * i - 1] + b[-2 * i - 2] == 1 for i in range(m))  # noqa: E731
            fock = ref.FockModel(2 * len(orbitals), terms, keep)
            self.check_scan(name, scan_field_magnetization(SpinModelSpec(**k, g_c=2.6, mu_b=0.5), fields), fock, total_spin(fock, orbitals)[2], 1.3, fields, spins)
        fock, s_tot = two_layers(2, (1.0, 0.4), (0.5, 0.3), layers=(0.3, -0.1), electrons=3)
        spec = SpinModelSpec(family="tj_lattice", l1=2, l2=1, n_layers=2, J=0.5, t_perp=0.4, J_perp=0.3, n_elec=3, bc_x="open", g_ab=1.7, metadata={"layer_fields": [0.3, -0.1]})
        self.check_scan("t-J", scan_field_magnetization(spec, fields), fock, s_tot[2], 1.0, fields, spins)
        strong = {"layer_fields": [4.0, 4.0]}  # in this field the ground state is polarized, unlike the sector of the specification
        fock, s_tot = two_layers(2, (1.0, 0.4), (0.5, 0.3), layers=strong["layer_fields"], electrons=3)
        tilted = scan_field_magnetization(dataclasses.replace(spec, metadata=strong), [0.0, 0.5], field_axis=(1.0, 0.0, 0.0), chi_max=81)
        for b, energy in zip((0.0, 0.85), tilted["energies"]):
            self.assertAlmostEqual(energy, np.linalg.eigvalsh(fock.hamiltonian() - b * s_tot[0])[0], places=7)
        self.assertEqual(tilted["magnetization_m_over_msat"][0], 1.0)
        self.assertTrue(math.isnan(tilted["magnetization_m_over_msat"][1]))
        self.assertLess({0.0, 1.0}, spins)  # the cases must cover zero, full and partial magnetization

    def check_scan(self, name, found, fock, s_z, factor, fields, seen):
        for b, energy, m in zip(fields, found["energies"], found["magnetization_m_over_msat"]):
            e, v = np.linalg.eigh(fock.hamiltonian() - factor * b * s_z)
            low = v[:, e < e[0] + 1e-9]
            want = np.trace(low.conj().T @ s_z @ low).real / low.shape[1] / np.linalg.eigvalsh(s_z)[-1]
            seen.add(round(want, 6))
            with self.subTest(model=name, field=b):
                self.assertAlmostEqual(energy, e[0], places=8)
                self.assertAlmostEqual(m, want, places=8)


class TestCopies(unittest.TestCase):
    """`V42-11`: a copy of a specification has the inputs of the original; which ones were given was lost with new `metadata`."""

    def test_new_metadata(self) -> None:
        """chi / 4 for spins, J = 0.4 instead of 4 t^2 / U for the t-J model, odd numbers of electrons refused."""
        from equipoise.ftlm import run_ftlm_thermodynamics

        temperature, note = 30.0, {"note": "copy"}
        cluster = ref.SpinCluster(4, [(i, i + 1, np.eye(3)) for i in range(3)])
        s_z = sum(cluster.spin(i, 2) for i in range(4))
        unit = ref.CHI_EMU * ref.kubo_susceptibility(cluster.eigh(), s_z, s_z, 1.0 / (ref.KB_MEV_PER_K * temperature)) / 4  # for g = 1
        for given, g in (({}, 2.0), (dict(g_ab=1.0, g_c=1.0), 1.0), (dict(g_ab=2.6, g_c=2.6), 2.6)):  # definition: 2 if none is given
            spec = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, bc_x="open", J=1.0, **given)
            for name, copy_ in self.copies(spec, note, {}):
                with self.subTest(g=given, copy=name):
                    chi = run_ftlm_thermodynamics(copy_, [temperature], method="exact_full").chi_kubo_tensor_emu_per_mol
                    np.testing.assert_allclose(np.diag(chi[0]), g**2 * unit, rtol=1e-9)
        fock, _ = two_layers(2, (1.0, 0.4), (0.5, 0.0), electrons=3)
        spec = SpinModelSpec(family="tj_lattice", l1=2, l2=1, n_layers=2, U=8.0, t_perp=0.4, J_perp=0.0, n_elec=3, bc_x="open")
        for name, copy_ in self.copies(spec, note, {}):
            with self.subTest(model="t-J", copy=name):
                self.assertAlmostEqual(run_experiment(copy_, solver="ed", compute_gap=False)["observables"]["energy"], np.linalg.eigvalsh(fock.hamiltonian())[0], places=9)

    def test_changes(self) -> None:
        """The reference is the constructor with all inputs; `Jx=Jy=Jz`, `U=4`, `hz=None` and others failed in one way or another."""
        chain, ladder = dict(family="heisenberg_xyz_chain", n_sites=4, bc_x="open"), dict(family="tj_lattice", l1=2, l2=1, bc_x="open")
        cases = [
            (dict(**chain, Jx=1.0, Jy=0.5, Jz=0.2, hz=0.3), [dict(hz=0.7), dict(hz=None), dict(hx=0.4), dict(g_c=1.0), dict(Jz=None)]),
            (dict(**chain, J=1.0), [dict(g_ab=1.0), dict(g_c=2.2), dict(J=None), dict(Jx=0.3)]),
            (dict(family="spin1_haldane_chain", n_sites=4), [dict(Jx=0.3, Jy=0.3, Jz=0.3), dict(D=0.4), dict(sz_target=1), dict(J=0.0, D=0.2)]),
            (dict(family="shastry_sutherland_2d", l1=1, l2=1, J_dimer=1.0, J_inter=0.4), [dict(J_inter=0.7), dict(J_dimer=0.8), dict(Jz=0.5)]),
            (dict(**ladder, n_elec=3, n_layers=2, t_perp=0.4), [dict(U=4.0), dict(J=0.0), dict(J=0.7), dict(two_sz=3)]),
            (dict(family="tj_lattice", l1=3, l2=1, bc_x="open", U=8.0, n_elec=3), [dict(l3=2), dict(J=0.4), dict(l2=2), dict(n_elec=None)]),
            (dict(**ladder, U=8.0, n_layers=2, t_perp=0.0, J_perp=0.3, n_elec=3), [dict(J_perp=0.0), dict(t_perp=None), dict(U=None)]),
            (dict(family="bilayer_tj", l1=2, l2=1, bc_x="open", n_elec=3), [dict(J=0.7), dict(t_perp=0.4)]),
            (dict(family="tj_1d", l1=3, bc_x="open", n_elec=2), [dict(J=0.7), dict(l1=4)]),
            (dict(family="hubbard_1d", n_sites=3, n_elec=3, two_sz=1, hz=0.4), [dict(U=2.0), dict(two_sz=3), dict(hz=None), dict(n_elec=2, two_sz=2)]),
            (dict(family="kondo_lattice_1d", n_sites=2, bc_x="open", n_elec=1, two_sz=3), [dict(J_K=1.0), dict(two_sz=1), dict(J_H=0.4)]),
        ]  # fmt: skip
        for given, changes in cases:
            spec, meta = SpinModelSpec(**given), {"note": "copy"}
            unchanged = self.numbers(spec)
            for change in changes:
                want = self.numbers(SpinModelSpec(**{**given, **change}))
                self.assertGreater(np.max(np.abs(want - unchanged)), 1e-3, (given, change))  # the change must be visible
                for name, copy_ in self.copies(spec, meta, change):
                    with self.subTest(given=given, change=change, copy=name):
                        np.testing.assert_allclose(self.numbers(copy_), want, rtol=0, atol=1e-9)

    def test_saved_and_loaded_specifications_are_equal(self) -> None:
        small = [dict(family=family, **k) for family, k in SMALL.items()]
        for given in (*small, dict(family="spin1_haldane_chain", n_sites=4, D=0.3, beta=0.1, hz=0.2, two_sz=2), dict(family="bilayer_tj", l1=2, l2=1)):
            spec = SpinModelSpec(**given)
            for name, copy_ in self.copies(spec, dict(given.get("metadata", {})), {}):
                with self.subTest(given=given, copy=name):
                    self.assertEqual(copy_, spec)
                    self.assertEqual(copy_.to_dict(), spec.to_dict())
                    self.assertEqual(copy_.assumption_checklist(), spec.assumption_checklist())

    def test_checklist_of_assumptions(self) -> None:
        """What was given to the constructor was listed as a default value."""
        for given, expected in ((dict(bc_x="open"), True), (dict(n_sites=4), True), ({}, False)):
            with self.subTest(given=given):
                items = SpinModelSpec(family="heisenberg_xyz_chain", J=1.0, **given).assumption_checklist()
                self.assertEqual([i["explicitly_specified"] for i in items if "boundary" in i["parameter"]], [expected])

    @staticmethod
    def numbers(spec):
        return np.append(spec.moment_g_tensor(), run_experiment(spec, solver="ed", compute_gap=False)["observables"]["energy"])

    @staticmethod
    def copies(spec, metadata, change):
        loaded = SpinModelSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
        fields = json.loads(json.dumps(dataclasses.asdict(spec)))
        yield "replace", dataclasses.replace(spec, **change)
        yield "replace, new metadata", dataclasses.replace(spec, **change, metadata=metadata)
        yield "new metadata, then replace", dataclasses.replace(dataclasses.replace(spec, metadata=metadata), **change)
        yield "loaded", dataclasses.replace(loaded, **change)
        yield "loaded, new metadata", dataclasses.replace(loaded, **change, metadata=metadata)
        yield "pickled", dataclasses.replace(pickle.loads(pickle.dumps(spec)), **change)
        yield "asdict", dataclasses.replace(SpinModelSpec(**fields), **change)
        yield "asdict, from_dict", dataclasses.replace(SpinModelSpec.from_dict(fields), **change)


if __name__ == "__main__":
    unittest.main()
