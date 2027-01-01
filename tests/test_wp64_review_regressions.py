"""Regression tests for the WP64 findings of the independent review and of the search that followed it.

- symmetry statements and norms of all model kinds against dense matrices (`V42-1`-`V42-8`, inputs that the first tests left out);
- `V42-9`: files edited by hand, flags of the command line, copies and native objects against the constructor with all inputs;
- `V42-10`: the antisymmetric exchange of the t-J model on more than two sites, and on lists of bonds;
- `V42-11`: inputs that finite-temperature and other solvers lost (removed sites, g factors, the direction of a field);
- `V42-12`: functions that ignored the family of the specification;
- entries of lists of bonds, and inputs that act on nothing; the finite-temperature impurity solver; rings of two sites.

The references are `exact_reference` (no import from the package) and the closed forms named in the tests.
"""

from __future__ import annotations

import argparse
import base64
import copy
import dataclasses
import itertools
import json
import math
import os
import pathlib
import pickle
import sys
import tempfile
import tracemalloc
import unittest
import unittest.mock
import warnings
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402
from test_random_ed_tj import Model as ElectronsWithoutDoubleOccupancy  # noqa: E402
from test_wp59_audit_regressions import SMALL  # noqa: E402

from equipoise import CrystalSpinGraph, FrustratedSpin2DModel, SpinModelSpec, TJLatticeModel, analyze_model, cli, run_experiment  # noqa: E402
from equipoise.lab import PauliSumTable, build_pauli_hamiltonian, check_all_terms_commute, estimate_resources  # noqa: E402
from equipoise.mps_dynamics import _coerce_spin_half_spec  # noqa: E402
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


def dense(table):
    """The matrix of a sum of Pauli strings, made here from their bits."""
    n = int(table.num_qubits)
    out = np.zeros((2**n, 2**n), dtype=complex)
    pauli = {(0, 0): np.eye(2), (1, 0): np.array([[0, 1], [1, 0]]), (1, 1): np.array([[0, -1j], [1j, 0]]), (0, 1): np.diag([1.0, -1.0])}
    for x, z, w in zip(np.asarray(table.x_bits), np.asarray(table.z_bits), table.signed_weights()):
        term = np.ones((1, 1))
        for q in range(n):
            term = np.kron(term, pauli[int(x[q]), int(z[q])])
        out += w * term
    return out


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

    def test_places_of_the_remaining_tj_sites(self) -> None:
        """
        The momentum of a spectrum needs the places of the sites. Without one site, a t-J model put the others at 0, 1, 2, ... of a chain.
        Exact: `|O_q|^2` with `O_q = N^{-1/2} sum_r e^{-i q r} (o_r - <o_r>)` in the ground state of the sector.
        """
        from equipoise.tj_model import compute_tj_dynamical_response

        ring, ladder = [(0, 1), (1, 2), (2, 3), (3, 0)], [(0, 2), (2, 4), (1, 3), (3, 5), (0, 1), (2, 3), (4, 5)]
        chain = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (0, 2, 1.0)]
        listed = dict(family="tj_lattice", n_sites=5, custom_hoppings=chain, custom_bonds=[(i, j, 0.4) for i, j, _ in chain])
        q = np.array([[0.7, -0.4, 0.0], [math.pi / 2, 1.1, 0.0]])
        for given, bonds, gone, count, place in (
            (dict(family="tj_1d", l1=4, bc_x="periodic"), ring, (1,), (1, 1), lambda i: (i, 0, 0)),
            (dict(family="tj_2d", l1=3, l2=2, bc_x="open", bc_y="open"), ladder, (0, 3), (2, 1), lambda i: (i // 2, i % 2, 0)),
            (listed, chain, (1,), (2, 1), lambda i: (i, 0, 0)),  # without places: the numbers of the sites
            (dict(listed, site_positions=[[i, 0.3 * i * i, 0.0] for i in range(5)]), chain, (3,), (2, 1), lambda i: (i, 0.3 * i * i, 0)),
        ):  # fmt: skip
            left = [i for i in range(1 + max(max(b[:2]) for b in bonds)) if i not in gone]
            at = {old: new for new, old in enumerate(left)}
            left_bonds = [(at[b[0]], at[b[1]]) for b in bonds if b[0] in at and b[1] in at]
            model = ElectronsWithoutDoubleOccupancy(len(left), dict.fromkeys(left_bonds, 1.0), dict.fromkeys(left_bonds, 0.4), {}, np.zeros(len(left)), np.zeros((len(left), 3)))
            fock = ref.FockModel(2 * len(left), model.terms(), lambda b, n=len(left), c=count: all(b[2 * i] + b[2 * i + 1] < 2 for i in range(n)) and (sum(b[::2]), sum(b[1::2])) == c)
            levels, states = fock.eigh()
            ground = states[:, levels - levels[0] < 1e-9]
            spec = SpinModelSpec(**given, vacancy_sites=gone, n_up=count[0], n_down=count[1])
            native = spec.to_tj_model()
            np.testing.assert_array_equal(native.positions, [place(i) for i in left])
            for channel, op in (("spin_z", lambda i: ref.fermion_spin(2 * i, 2 * i + 1, 2)), ("charge", lambda i: [(1.0, ref.number(2 * i)), (1.0, ref.number(2 * i + 1))])):
                ops = [fock.operator(op(i)) for i in range(len(left))]

                def weight(r, ops=ops, ground=ground):  # the mean over the ground states
                    o_q = sum(np.exp(-1j * q @ np.array(x, float))[:, None, None] * (o - np.trace(ground.conj().T @ o @ ground) / ground.shape[1] * np.eye(len(o))) for x, o in zip(r, ops)) / math.sqrt(len(ops))
                    return np.sum(np.abs(o_q @ ground) ** 2, axis=(1, 2)) / ground.shape[1]

                want = weight([place(i) for i in left])
                self.assertGreater(np.abs(weight([(i, 0, 0) for i in range(len(left))]) - want).max(), 1e-3 * want.max())  # the old places
                for name, form in (("specification", spec), ("saved", SpinModelSpec.from_dict(saved(spec))), ("model", native), ("specification of the model", native.to_spec())):
                    with self.subTest(given=given, gone=gone, channel=channel, form=name):
                        found = compute_tj_dynamical_response(form, q, [0.0, 0.5], channel=channel)
                        self.assertAlmostEqual(found["ground_energy"], levels[0], places=9)
                        np.testing.assert_allclose(found["static_structure_factor"], want, rtol=0, atol=1e-8)

    def test_staggered_order_without_a_site(self) -> None:
        """The staggered structure factor of a t-J lattice without one site was not given at all."""
        fock, _ = two_layers(3, (1.0, 0.8), (0.4, 0.3), gone=(1,), electrons=4)
        levels, states = fock.eigh()
        signs = [(-1) ** (i // 2 + i % 2) for i in range(6) if i != 1]
        staggered = sum(s * o for s, o in zip(signs, (fock.operator(ref.fermion_spin(2 * i, 2 * i + 1, 2)) for i in range(5))))
        spec = SpinModelSpec(family="tj_lattice", l1=3, l2=1, n_layers=2, bc_x="open", bc_y="open", t=1.0, t_perp=0.8, J=0.4, J_perp=0.3, n_up=2, n_down=2, vacancy_sites=(1,))
        self.assertGreater(levels[1] - levels[0], 1e-3)
        found = run_experiment(spec, solver="ed", compute_gap=False)["observables"]
        self.assertAlmostEqual(found["energy"], levels[0], places=9)
        self.assertAlmostEqual(found["staggered_afm_structure_factor"], 3.0 * np.linalg.norm(staggered @ states[:, 0]) ** 2 / 5, places=8)  # a singlet

    def test_methods_of_the_complete_honeycomb_lattice(self) -> None:
        """The free-fermion methods of the Kitaev model know only the complete lattice. Asked for by name, they ignored `vacancy_sites`."""
        from equipoise.cross_check import compare_finite_t_solvers
        from equipoise.rixs_raman import compute_magnetic_raman

        coupling, temperatures = (0.536, -0.592, -0.927), [13.2, 30.0]
        pos, periods = ref.honeycomb(2, 2, True, True)
        bonds = [(i, j, np.diag(np.eye(3)[ref.honeycomb_bond_flavor(d, i % 2 == 0)]) * coupling) for i, j, d in ref.bonds_by_distance(pos, periods, 1.0)]
        self.assertEqual(len(bonds), 12)
        torus = dict(family="kitaev_honeycomb", l1=2, l2=2, Kx=coupling[0], Ky=coupling[1], Kz=coupling[2], boundary="torus")
        named = ("exact_full", "kitaev_majorana_exact", "majorana_qmc")
        for gone in ((), (4,)):
            cluster = ref.SpinCluster(8, bonds, vacancies=gone)
            energy = [ref.thermal_scalars(cluster.eigh()[0], 1.0 / (ref.KB_MEV_PER_K * t))["U"] / cluster.n for t in temperatures]
            spec = SpinModelSpec(**torus, vacancy_sites=gone)
            for solvers in (None, named):
                with self.subTest(gone=gone, solvers=solvers):
                    found = compare_finite_t_solvers(spec, temperatures, solvers=solvers)
                    used = {name for name, run in found.runs.items() if run["eligible"]}
                    self.assertEqual(used >= set(named[1:]), not gone)
                    self.assertEqual(found.all_consistent, solvers is None or not gone)  # one solver alone confirms nothing
                    for name in used & set(named[:2]):
                        np.testing.assert_allclose(found.runs[name]["u_meV"], energy, rtol=1e-9)
            grid = dict(omegas_meV=[0.0, 1.0, 2.0], eta_broadening_meV=0.3)
            with self.subTest(gone=gone, function="compute_magnetic_raman"):
                exact = compute_magnetic_raman(spec, method="exact_lehmann", **grid).raman_intensity_per_meV
                np.testing.assert_allclose(compute_magnetic_raman(spec, **grid).raman_intensity_per_meV, exact, rtol=1e-6)
                if gone:
                    self.assertRaisesRegex(ValueError, "vacancy_sites", compute_magnetic_raman, spec, method="free_majorana", **grid)

    def test_framed_experiments(self) -> None:
        """
        `run_framed_experiment` returned the energy of the complete toric code, and broke off for the honeycomb lattices and the chain.
        Exact: matrices of the remaining spins; the terms of the toric code commute, so each one that is left adds minus its coupling.
        """
        from equipoise.frame_benchmark import benchmark_frames
        from equipoise.frames import run_framed_experiment

        field, coupling = (0.1, -0.3, 0.2), np.diag([1.0, 0.4, -0.7])
        pos, periods = ref.honeycomb(2, 2, True, True)
        near = [(i, j, 0.3 * np.eye(3) - np.diag(np.eye(3)[ref.honeycomb_bond_flavor(d, i % 2 == 0)])) for i, j, d in ref.bonds_by_distance(pos, periods, 1.0)]
        ring = [(i, i + 1, coupling) for i in range(4)] + [(0, 4, coupling)]
        for given, gone, want in (
            (dict(family="toric_code_2d", l1=2, l2=2, Je=1.0, Jm=0.7), (1,), -2 * 1.0 - 2 * 0.7),  # a qubit belongs to two stars and two plaquettes
            (dict(family="kitaev_heisenberg", l1=2, l2=2, J=0.3, K=-1.0, B_cubic=field, g_ab=1.0, g_c=1.0, boundary="torus"), (6,), ref.SpinCluster(8, near, field, vacancies=(6,))),
            (dict(family="heisenberg_xyz_chain", n_sites=5, Jx=1.0, Jy=0.4, Jz=-0.7, bc_x="periodic", B_cubic=field), (0, 3), ref.SpinCluster(5, ring, field, vacancies=(0, 3))),
            (dict(family="custom_spin_lattice", n_sites=5, custom_bonds=[{"u": i, "v": j, "J_tensor": a.tolist()} for i, j, a in ring], B_cubic=field), (2,), ref.SpinCluster(5, ring, field, vacancies=(2,))),
        ):  # fmt: skip
            spec = SpinModelSpec(**given, vacancy_sites=gone)
            left = spec.P - len(gone)
            want = want if isinstance(want, float) else float(want.eigh()[0][0])
            with self.subTest(family=spec.family):
                rough = run_framed_experiment(spec, chi_max=2, n_sweeps=1, n_trials=1)
                report = benchmark_frames(spec, chi_max=16)
                for found in (run_experiment(spec, solver="ed", compute_gap=False), run_framed_experiment(spec), run_framed_experiment(spec, "identity", post_solver="camps")):
                    self.assertAlmostEqual(found["observables"]["energy"], want, places=8)
                    self.assertAlmostEqual(found["observables"]["energy_per_spin"], want / left, places=8)
                self.assertAlmostEqual(rough["certificate"]["energy_variance_per_spin2"], rough["observables"]["energy_variance"] / left**2, places=12)
                self.assertEqual([report["num_spins_or_modes"], report["ed_reference"]["unit_count"]] + [c["unit_count"] for c in report["candidates"]], [left] * (2 + len(report["candidates"])))
                self.assertTrue(all(abs(c["energy"] - want) < 1e-6 for c in report["candidates"]))
        chain = dict(family="hubbard_1d", n_sites=3, bc_x="open", t=1.0, t_prime=0.4, U=3.0, n_up=1, n_down=1)
        framed = run_framed_experiment(SpinModelSpec(**chain, vacancy_sites=(1,)))["observables"]
        want = 1.5 - math.sqrt(1.5**2 + 4 * 0.4**2)  # two electrons on the two sites that are left
        for key, value in (("energy", want), ("energy_per_site", want / 2), ("energy_per_spin", want / 4)):
            self.assertAlmostEqual(framed[key], value, places=8)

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
        from equipoise.lab import SolverRefusalError
        from equipoise.tj_model import run_tj_thermodynamics

        temperature = 12.0
        beta = 1.0 / (ref.KB_MEV_PER_K * temperature)
        turned = np.array([[2.0, 0.6, 0.3], [0.0, 1.8, -0.2], [0.5, -0.4, 2.2]])
        for name, cells, k, g_z, field, layers in (
            ("g factors", 2, dict(**G_TENSOR, hz=0.2), (0.0, 0.0, 2.6), (0.0, 0.0, 0.2 * 2.6), (0.0, 0.0)),
            ("no g factor", 2, {}, (0.0, 0.0, 2.0), (0.0, 0.0, 0.0), (0.0, 0.0)),
            ("g tensor", 1, dict(metadata={"g_tensor_override": turned}), turned[2], (0.0, 0.0, 0.0), (0.0, 0.0)),
            ("g tensor in a field", 1, dict(hz=0.4, metadata={"g_tensor_override": turned}), turned[2], 0.4 * turned[2], (0.0, 0.0)),
            ("moment only", 1, dict(hz=0.9, metadata={"moment_g_tensor": turned}), turned[2], (0.0, 0.0, 0.9), (0.0, 0.0)),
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
                accuracy = 1e-9 if name in ("g factors", "no g factor", "g tensor") else 2e-4  # purification with a difference of two fields
                for model in (spec, spec.to_tj_model()):
                    found = run_tj_thermodynamics(model, [temperature], chi_max=81)
                    self.assertAlmostEqual(float(found.chi_spin_zz_emu_per_mol[0]) / want, 1.0, delta=accuracy)
                if name in ("g tensor in a field", "moment only"):  # it was the length of the row times the response of S^z
                    along = ref.CHI_EMU * ref.kubo_susceptibility(fock.eigh(), spins[2], spins[2], beta) / (2 * cells)
                    self.assertGreater(abs(np.dot(g_z, g_z) * along / want - 1.0), 0.005)
                    with self.assertRaisesRegex(SolverRefusalError, "in-plane entries"):
                        run_tj_thermodynamics(spec, [temperature], method="exact_gibbs")
                if name == "g tensor":
                    found = compare_finite_t_solvers(spec, [temperature], solvers=("sector_exact", "purification"), chi_max=81).runs
                    self.assertAlmostEqual(found["sector_exact"]["chi_zz_emu_per_mol"][0] / want, 1.0, delta=1e-9)
                    self.assertAlmostEqual(found["purification"]["chi_zz_emu_per_mol"][0] / want, 1.0, delta=2e-4)

    def test_spin_components_of_the_tj_model(self) -> None:
        """The spins themselves had been given on axes turned with the transverse field; the moments were right."""
        from equipoise.thermo_dynamics import run_finite_t_spin_dynamics

        temperature = 12.0
        beta = 1.0 / (ref.KB_MEV_PER_K * temperature)
        exchanged = np.eye(3)[[1, 0, 2]]
        for field in ((0.0, 1.8, 0.0), (-0.9, 0.7, 1.1), (1.2, 0.0, 0.0)):
            spec = SpinModelSpec(family="tj_lattice", l1=1, l2=1, n_layers=2, t_perp=0.4, J_perp=0.9, mu=0.4, B_cubic=field)
            fock, spins = two_layers(1, (0.0, 0.4), (0.0, 0.9), field, mu=0.4)
            e, v = fock.eigh()
            p, s = ref.boltzmann(e, beta), np.array([v.conj().T @ x @ v for x in spins])
            s = s - np.einsum("n,ann->a", p, s)[:, None, None] * np.eye(len(e))  # the function gives <S S> - <S><S>
            for name, model in (("specification", spec), ("object", spec.to_tj_model()), ("back", spec.to_tj_model().to_spec())):
                with self.subTest(field=field, model=name), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    found = run_finite_t_spin_dynamics(model, [temperature], q_vectors=[[0.0, 0.0, 0.0]], observable="spin", t_max_meV_inv=0.8)
                    phase = np.exp(1j * np.multiply.outer(found.times_meV_inv, np.subtract.outer(e, e)))
                    want = np.einsum("n,anm,bmn,tnm->abt", p, s, s, phase) / 2
                    np.testing.assert_allclose(found.wightman_tensor_qt[0, :, :, 0], want, atol=2e-5)
                    if field[1] == 1.8:  # x and y were exchanged
                        self.assertGreater(np.max(np.abs(np.einsum("ac,bd,cdt->abt", exchanged, exchanged, want) - want)), 0.05)

    def test_a_g_tensor_for_each_site(self) -> None:
        """They were read by the classical solvers only, and there in the wrong order if the graph renumbers the sites; elsewhere g was 2."""
        from equipoise.classical_mc import ClassicalSpinLattice
        from equipoise.ftlm import run_ftlm_thermodynamics
        from equipoise.purification import run_purification_thermodynamics
        from equipoise.sectors import SectorDecomposition
        from equipoise.thermo_dynamics import run_finite_t_spin_dynamics

        rng, temperature = np.random.default_rng(6464), 9.0
        beta = 1.0 / (ref.KB_MEV_PER_K * temperature)
        pairs = [(2, 0), (0, 4), (4, 1), (1, 3)]  # a chain whose sites are not numbered along it
        orders = []
        for gone, reorder in ((), False), ((), True), ((3,), False):
            exchange, g = rng.normal(size=(4, 3, 3)), 2.0 * np.eye(3) + 0.5 * rng.normal(size=(5, 3, 3))
            field = rng.normal(size=3)
            spec = SpinModelSpec(
                family="custom_spin_lattice", n_sites=5, custom_bonds=[{"u": u, "v": v, "J_tensor": j.tolist()} for (u, v), j in zip(pairs, exchange)],
                B_cubic=tuple(field), vacancy_sites=gone, optimize_1d_ordering=reorder, metadata={"operator_dictionary": {"site_g_tensors": g.tolist()}},
            )  # fmt: skip
            cluster = ref.SpinCluster(5, [(u, v, j) for (u, v), j in zip(pairs, exchange)], field, vacancies=gone)
            moments = [sum(g[old][a, b] * cluster.spin(new, b) for new, old in enumerate(cluster.active) for b in range(3)) for a in range(3)]
            want = ref.CHI_EMU * np.array([[ref.kubo_susceptibility(cluster.eigh(), a, b, beta) / cluster.n for b in moments] for a in moments])
            two = 4.0 * ref.CHI_EMU * ref.kubo_susceptibility(cluster.eigh(), *[sum(cluster.spin(i, 2) for i in range(cluster.n))] * 2, beta) / cluster.n
            self.assertGreater(abs(two / want[2, 2] - 1.0), 0.05)  # g = 2, as it was
            graph = spec.to_spin_graph()
            orders.append(list(graph.mps_to_orig) != list(range(5)))
            for name, model in (("specification", spec), ("graph", graph), ("back", graph.to_spec())):
                with self.subTest(removed=gone, reordered=reorder, model=name):
                    found = run_ftlm_thermodynamics(model, [temperature], method="exact_full")
                    np.testing.assert_allclose(found.chi_kubo_tensor_emu_per_mol[0], want, atol=1e-10 * np.max(np.abs(want)))
                    np.testing.assert_allclose(found.magnetization_per_site_muB[0], [ref.thermal_average(cluster.eigh(), m, beta) / cluster.n for m in moments], atol=1e-10)
                    lattice = model.to_classical_spin_lattice() if name == "graph" else ClassicalSpinLattice.from_spec(model)
                    np.testing.assert_allclose(lattice.g_tensors, [g[i] for i in graph.mps_to_orig if i not in gone], atol=1e-14)
            with self.subTest(removed=gone, reordered=reorder, solver="purification"):
                found = run_purification_thermodynamics(spec, [temperature], chi_max=32).chi_kubo_tensor_emu_per_mol[0]
                np.testing.assert_allclose(found, want, atol=2e-4 * np.max(np.abs(want)))
        self.assertEqual(orders, [False, True, False])
        for call in (spec.moment_g_tensor, graph.moment_g_tensor, lambda: SectorDecomposition.from_spec(spec), lambda: run_finite_t_spin_dynamics(spec, [temperature], observable="spin")):
            with self.assertRaisesRegex(ValueError, "The g tensor differs between the sites"):
                call()  # one g tensor is needed there

    def test_spin_waves_with_a_g_tensor_for_each_site(self) -> None:
        """Linear spin waves are exact for one magnon on the polarized state; the sites of a renumbered chain had the g tensors of others."""
        from equipoise.lswt import LinearSpinWaveModel

        rng, n, field = np.random.default_rng(6465), 4, 6.0
        bonds, g = [(2, 0, -1.0), (0, 3, -0.7), (3, 1, -1.3)], 2.0 * np.eye(3) + 0.5 * rng.normal(size=(4, 3, 3))
        g[:, 2, :2] = 0.0  # the field along z acts on S^z alone
        cluster = ref.SpinCluster(n, [(i, j, x * np.eye(3)) for i, j, x in bonds], 5.7883818060e-2 * field * g[:, 2])  # ref: CODATA 2018, meV/T
        e, v = cluster.eigh()
        flipped = [np.vdot(v[:, k], sum(cluster.spin(i, 2) for i in range(n)) @ v[:, k]).real for k in range(len(e))]
        one = [k for k, s_z in enumerate(flipped) if abs(s_z - 1.0) < 1e-9]
        self.assertAlmostEqual(flipped[0], 2.0, places=9)  # the ground state is polarized
        to_one = np.array([[np.vdot(v[:, 0], sum(g[i, a, b] * cluster.spin(i, b) for i in range(n) for b in range(3)) @ v[:, k]) for a in range(3)] for k in one])
        want = np.einsum("ka,kb->kab", to_one, to_one.conj()) / n
        for reorder in (False, True):
            spec = SpinModelSpec(
                family="custom_spin_lattice", n_sites=n, custom_bonds=bonds, optimize_1d_ordering=reorder, metadata={"operator_dictionary": {"site_g_tensors": g.tolist()}},
            )  # fmt: skip
            found = LinearSpinWaveModel.from_spec(spec, field_tesla=(0.0, 0.0, field)).solve_spectrum(np.zeros((1, 3)), np.tile([0.0, 0.0, 1.0], (n, 1)))
            order = np.argsort(found["omegas_meV"][0])
            with self.subTest(reorder=reorder):
                np.testing.assert_allclose(np.array(found["omegas_meV"][0])[order], e[one] - e[0], atol=1e-9)
                np.testing.assert_allclose(found["moment_structure_weights_plus_muB2"][0][order], want, atol=1e-9)

    def test_energy_unit_of_the_electron_functions(self) -> None:
        """`energy_unit` in the metadata did nothing in four functions: couplings in K were taken as meV."""
        from equipoise.tj_model import compute_tj_dynamical_response, run_tj_thermodynamics
        from equipoise.tpq import run_fermion_ftlm_thermodynamics, run_fermion_tpq_thermodynamics

        temperature, omega = 20.0, np.linspace(0.05, 3.0, 7)
        energies = ("t", "U", "J", "t_perp", "J_perp", "hz")
        hubbard = dict(family="hubbard_1d", n_sites=2, bc_x="open", t=0.9, U=4.0, n_elec=2, hz=0.3)
        tj = dict(family="tj_lattice", l1=2, l2=1, n_layers=2, bc_x="open", t=0.9, J=0.5, t_perp=0.4, J_perp=0.3, n_elec=3, hz=0.3)
        # t of the chain is 1 in the reference
        e_hubbard = 0.9 * ref.FockModel(4, hubbard_chain(2, 4.0 / 0.9, [0.3 / 0.9] * 2), lambda b: sum(b) == 2).eigh()[0]
        e_tj = two_layers(2, (0.9, 0.4), (0.5, 0.3), (0.0, 0.0, 0.3), electrons=3)[0].eigh()[0]
        for name, given, call, e in (
            ("ftlm", hubbard, lambda m: run_fermion_ftlm_thermodynamics(m, [temperature]).internal_energy_per_orbital_meV[0], e_hubbard),
            ("tpq", hubbard, lambda m: run_fermion_tpq_thermodynamics(m, [temperature], n_samples=2, seed=1).internal_energy_per_orbital_meV[0], None),
            ("t-J", tj, lambda m: run_tj_thermodynamics(m, [temperature]).internal_energy_per_site_meV[0], e_tj),
            ("t-J response", tj, lambda m: compute_tj_dynamical_response(m, [[0.7, 0.0]], omega, channel="spin_z")["sqw"], None),
        ):
            numbers = {n: v / ref.KB_MEV_PER_K if n in energies else v for n, v in given.items()}
            spec = SpinModelSpec(**numbers, metadata={"energy_unit": "K"})
            objects = [spec.to_tj_model(), spec.to_tj_model().to_spec()] if name.startswith("t-J") else [spec.to_fermionic_model()]
            want = np.asarray(call(SpinModelSpec(**given)))
            for model in (spec, *objects):
                with self.subTest(function=name, model=type(model).__name__):
                    np.testing.assert_allclose(call(model), want, rtol=1e-7)
            with self.subTest(function=name, control=True):  # the same numbers in meV are another model
                self.assertGreater(np.max(np.abs(np.asarray(call(SpinModelSpec(**numbers))) - want)), 0.1 * np.max(np.abs(want)))
            if e is not None:
                self.assertAlmostEqual(float(want), ref.thermal_scalars(e, 1.0 / (ref.KB_MEV_PER_K * temperature))["U"] / spec.resolved_n_sites(), places=7)

    def test_comparisons_with_a_tilted_g_tensor(self) -> None:
        """
        A method that knows only S^z has no susceptibility along z if the z row of g has in-plane entries: the comparisons gave it
        the length of this row, and two such methods then agreed on a wrong value.
        """
        from equipoise.cross_check import compare_finite_t_solvers
        from equipoise.purification import benchmark_purification_gauges

        g = np.array([[2.0, 0.3, 0.4], [0.1, 1.9, 0.2], [0.9, -0.5, 2.2]])
        temperature = 12.0
        beta = 1.0 / (ref.KB_MEV_PER_K * temperature)
        noted = {"metadata": {"moment_g_tensor": g.tolist()}}
        xx = ref.SpinCluster(4, [(i, i + 1, np.diag([1.0, 1.0, 0.0])) for i in range(3)])
        layers, s_layers = two_layers(2, (1.0, 0.4), (0.5, 0.3), (0.0, 0.0, 0.9), electrons=3)
        chain = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, Jx=1.0, Jy=1.0, Jz=0.0, bc_x="open", **noted)
        for name, spec, model, spins, silent in (
            ("XX chain", chain, xx, [sum(xx.spin(i, a) for i in range(4)) for a in range(3)], ("free_xx_exact",)),
            ("t-J", SpinModelSpec(family="tj_lattice", l1=2, l2=1, n_layers=2, bc_x="open", J=0.5, t_perp=0.4, J_perp=0.3, n_elec=3, hz=0.9, **noted), layers, s_layers, ("sector_exact", "tpq")),
        ):  # fmt: skip
            unit = ref.CHI_EMU / 4
            moment = sum(x * op for x, op in zip(g[2], spins))
            want = unit * ref.kubo_susceptibility(model.eigh(), moment, moment, beta)
            length = unit * np.dot(g[2], g[2]) * ref.kubo_susceptibility(model.eigh(), spins[2], spins[2], beta)
            self.assertGreater(abs(length / want - 1.0), 5e-3)
            runs = compare_finite_t_solvers(spec, [temperature], chi_max=81, solvers=(*silent, "purification")).runs
            with self.subTest(model=name):
                for method in silent:
                    self.assertTrue(runs[method]["eligible"], runs[method])
                    self.assertIsNone(runs[method]["chi_zz_emu_per_mol"])
                self.assertAlmostEqual(runs["purification"]["chi_zz_emu_per_mol"][0] / want, 1.0, delta=1e-4)  # Trotter steps of the imaginary time
        found = benchmark_purification_gauges(chain, [temperature], include_equal_time_standard=False)
        self.assertEqual(found["reference_kind"], "exact_full_ed")
        self.assertLess(max(r["max_abs_chi_zz_err_emu_mol"] for r in found["candidates"]), 1e-4 * want)

    def test_equal_run_time_on_a_busy_machine(self) -> None:
        """
        The comparison of purifications at equal run time went by the clock on the wall: when other programs took the processor, the ordinary
        method seemed to need as long as the others with far fewer states. The CPU time of a run does not depend on other programs.
        """
        from equipoise import purification

        chain = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, J=10.0, bc_x="open")
        solve, cpu_time = purification.run_purification_thermodynamics, [0.0]

        def run(spec, temperatures, *, chi_max, ancilla_gauge, **options):
            """A run that takes `(chi / 8)^3` seconds, or six times that if the auxiliary sites are turned. Others stop it for `waits[chi]` times as long."""
            found = solve(spec, temperatures, chi_max=chi_max, ancilla_gauge=ancilla_gauge, **options)
            needed = (chi_max / 8) ** 3 * (1.0 if ancilla_gauge == "none" else 6.0)
            cpu_time[0] += needed
            return dataclasses.replace(found, wall_time_s=needed * waits.get(chi_max, 1.0))

        for waits in ({}, {12: 3.0}, {16: 0.1}, {8: 5.0}):
            with self.subTest(waits=waits), unittest.mock.patch.object(purification, "run_purification_thermodynamics", run):
                with unittest.mock.patch.object(purification.time, "process_time", lambda: cpu_time[0]):
                    found = purification.benchmark_purification_gauges(chain, [20.0], chi_max=8, reference_chi_max=40)
                chosen = [(r["chi_max"], r["cpu_time_s"]) for r in found["candidates"] if "eqtime" in r["name"]]
                self.assertEqual(chosen, [(16, 8.0)])  # analytic: 12 states take 3.4 s of the 6 s, 16 take 8 s

    def test_free_fermions_know_no_field(self) -> None:
        """The free fermions of the XX chain are its exact solution without a field. A field in the axes of the crystal was not seen."""
        from equipoise.cross_check import compare_finite_t_solvers

        chain = dict(family="heisenberg_xyz_chain", n_sites=4, Jx=1.0, Jy=1.0, Jz=0.0, bc_x="open")
        for field in ({}, dict(hx=0.8), dict(hz=0.8), dict(h111=0.8), dict(B_cryst=(0.0, 0.0, 0.8)), dict(B_cryst=(0.8, 0.0, 0.0)), dict(B_spherical_cryst=(0.8, 0.0, 0.0))):
            with self.subTest(field=field):
                for solvers in (None, ("free_xx_exact", "exact_full")):
                    found = compare_finite_t_solvers(SpinModelSpec(**chain, **field), [8.0], solvers=solvers)
                    self.assertEqual("free_xx_exact" in found.runs and found.runs["free_xx_exact"]["eligible"], not field)
                    self.assertEqual(found.all_consistent, solvers is None or not field)  # one solver alone confirms nothing

    def test_total_moment_of_the_spin_1_chain(self) -> None:
        """The total moment along z of a state is `sum_b g_zb <S_b>` with the g tensor of the moments; it had the g factor of the field term."""
        from equipoise.lab import scan_parameter

        chain = dict(family="spin1_haldane_chain", n_sites=4, J=1.0, bc_x="open")
        dictionary = {"operator_dictionary": {"g_tensor": np.diag([2.1, 2.1, 2.4]).tolist()}}
        tilted = [[2.0, 0.0, 0.3], [0.0, 2.0, 0.0], [1.2, 0.0, 1.6]]
        for given, g_zz in (
            ({}, 2.0),  # definition: 2 if none is given, as for the susceptibility
            (G_TENSOR, 2.6),
            (dict(g_ab=1.0, g_c=1.0, metadata=dictionary), 2.4),
            (dict(metadata={"moment_g_tensor": tilted}), 1.6),
        ):
            spec = SpinModelSpec(**chain, **given, sz_target=2)
            for solver in "ed", "dmrg":
                with self.subTest(g=g_zz, solver=solver):
                    found = run_experiment(spec, solver=solver, compute_gap=False)["observables"]
                    self.assertAlmostEqual(found["magnetic_moment_total_muB"], 2 * g_zz, places=6)
            with self.subTest(g=g_zz, solver="object"):
                self.assertAlmostEqual(spec.to_spin1_model().exact_sector_ed()["magnetic_moment_total_muB"], 2 * g_zz, places=6)
            with self.subTest(g=g_zz, solver="scan"):
                points = scan_parameter(spec, "hz", [0.1, 0.2], solvers=("mps",), compute_gap=False)["points"]
                np.testing.assert_allclose([pt["runs"]["mps"]["observables"]["magnetic_moment_total_muB"] for pt in points], 2 * g_zz, atol=1e-6)
        # A field that also acts on S^x gives <S^x>, which is not calculated and has a moment along z here: no number instead of a wrong one.
        found = run_experiment(SpinModelSpec(**chain, hz=0.4, metadata={"g_tensor_override": tilted}), solver="ed", compute_gap=False)["observables"]
        self.assertIsNone(found["magnetic_moment_total_muB"])

    def test_moment_of_a_downfolded_honeycomb_model(self) -> None:
        """The field term of a model of distorted ions had the mean g factors about [111], the moment the whole g tensor: it was not -dE/dB."""
        from equipoise.downfolding import run_downfolding_pipeline

        def solve(crystal_field, field):
            stages = [
                {"stage": "single_ion", "shell": "t2g5", "crystal_field": crystal_field, "soc": 400.0},
                {"stage": "project", "keep": "lowest_kramers_doublet"},
                {"stage": "exchange", "U": 2500.0, "hund": 300.0, "bonds": {"z": {"angle": 90, "t2": 140.0, "t1": 25.0, "t3": -35.0}}},
                {"stage": "lattice", "family": "jkgamma_j3", "l1": 2, "l2": 2, "boundary": "torus", "B_cubic_T": tuple(field), "solver": "ed", "compute_gap": False},
            ]
            out = run_downfolding_pipeline({"pipeline": stages})
            self.assertEqual(out.lattice_spec._unused_input_notes, ())  # no second g tensor beside the one that acts
            found = out.experimental_observables
            return found["energy_per_site_meV"], np.array(found["magnetic_moment_spin_muB"])

        field, along, step = np.array([9.0, 2.0, 5.0]), np.array([0.6, 0.0, -0.8]), 0.02
        for crystal_field in {"trigonal": -20.0}, {"trigonal": -20.0, "tetragonal": 60.0}:
            with self.subTest(crystal_field=crystal_field):
                moment = solve(crystal_field, field)[1] @ along
                slope = (solve(crystal_field, field + step * along)[0] - solve(crystal_field, field - step * along)[0]) / (2 * step)
                self.assertGreater(abs(moment), 0.1)
                self.assertAlmostEqual(-slope / ref.MU_B_MEV_PER_T, moment, delta=1e-4)  # analytic: Hellmann-Feynman


class TestImpurityAtFiniteTemperature(unittest.TestCase):
    """`V42-11`: `solve_finite_t_anderson_impurity` took the numbers of the specification as meV, g = 2, and half of a uniform field."""

    @staticmethod
    def reference(sites, closed, beta, u, u_bath, level, hop, hyb, h_imp, h):
        """All states of all electron numbers. Site 0 is the impurity; `h` is the field on all sites, `h_imp` that on site 0 alone."""

        def solve(first):
            terms = []
            for i in range(first, sites):
                terms += [(level if i == 0 else 0.0, ref.number(m)) for m in (2 * i, 2 * i + 1)]
                terms.append((u if i == 0 else u_bath, ref.number(2 * i) + ref.number(2 * i + 1)))
            bonds = [(0, 1, hyb)][first:] + [(i, i + 1, hop) for i in range(1, sites - 1)] + ([(1, sites - 1, hop)] if closed else [])
            terms += [t for i, j, a in bonds for s in (0, 1) for t in ref.hop(2 * i + s, 2 * j + s, -a)]
            orbitals = [(2 * i, 2 * i + 1) for i in range(first, sites)]
            fock = ref.FockModel(2 * sites, terms + zeeman(orbitals, [h + (h_imp if i == 0 else 0.0) for i in range(first, sites)]))
            s_z = total_spin(fock, orbitals)[2]
            return fock, ref.kubo_susceptibility(fock.eigh(), s_z, s_z, beta)

        (fock, chi), (_, chi_bath) = solve(0), solve(1)  # without the impurity its levels are empty states that do not change chi
        s_0 = total_spin(fock, [(0, 1)])[2]
        mean = lambda ops: ref.thermal_average(fock.eigh(), fock.operator(ops), beta)  # noqa: E731
        return mean([(1.0, ref.number(0)), (1.0, ref.number(1))]), mean([(1.0, ref.number(0) + ref.number(1))]), ref.kubo_susceptibility(fock.eigh(), s_0, s_0, beta), chi - chi_bath

    def test_occupations_and_susceptibilities(self) -> None:
        from equipoise.dmft import solve_finite_t_anderson_impurity

        names = ("impurity_occupancy", "impurity_double_occupancy", "chi_f_local_kubo_emu_per_mol", "chi_imp_incremental_emu_per_mol")
        couplings = dict(U=2.5, U_bath=0.6, eps_f=-1.1, t=0.8, V_hyb=0.5, hz_imp=0.3)
        for sites, bc, unit, in_mev, g, temperature in (
            (3, "open", "meV", 1.0, dict(g_ab=1.7, g_c=2.6), 9.0), (4, "periodic", "K", ref.KB_MEV_PER_K, {}, 2.0), (2, "open", "meV", 1.0, dict(g_ab=1.0, g_c=1.0), 30.0),
        ):  # fmt: skip
            for hz in (0.0, 0.4):
                spec = SpinModelSpec(family="anderson_impurity_1d", n_sites=sites, bc_x=bc, hz=hz, **couplings, **g, metadata={"energy_unit": unit})
                values = [in_mev * couplings[k] for k in ("U", "U_bath", "eps_f", "t", "V_hyb", "hz_imp")]
                field = in_mev * hz * g.get("g_c", 1.0)  # definition: without a given g tensor `hz` multiplies the spin
                want = self.reference(sites, bc == "periodic", 1.0 / (ref.KB_MEV_PER_K * temperature), *values, field)
                found = solve_finite_t_anderson_impurity([temperature], spec=spec, method="exact_sector_lehmann", n_matsubara=8)
                scale = np.array([1.0, 1.0, *[ref.CHI_EMU * g.get("g_c", 2.0) ** 2] * 2])
                with self.subTest(sites=sites, unit=unit, g=g, hz=hz):
                    np.testing.assert_allclose([float(getattr(found, n)[0]) for n in names], scale * np.array(want), rtol=1e-8, atol=1e-10)

    def test_uniform_field_and_free_bath(self) -> None:
        """Up and down differ in a uniform field, also without a field on the impurity alone; a bath without `U` has a formula of its own."""
        from equipoise.dmft import solve_finite_t_anderson_impurity

        temperature, turned = 9.0, np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.6, 0.0, 1.9]])
        for sites, closed, u, level in ((3, False, 2.0, -1.0), (3, False, 2.5, -0.7), (4, True, 2.5, -0.7)):  # the levels of a ring of three are not +-e
            for hz in (0.0, 0.5):
                given = dict(family="anderson_impurity_1d", n_sites=sites, bc_x="periodic" if closed else "open", U=u, eps_f=level, t=0.8, V_hyb=0.5, hz=hz)
                want = np.array(self.reference(sites, closed, 1.0 / (ref.KB_MEV_PER_K * temperature), u, 0.0, level, 0.8, 0.5, 0.0, hz))
                for options in ({}, dict(use_cpp=False), dict(spin="down"), dict(compute_susceptibility=False), dict(compute_susceptibility=False, spin="down", use_cpp=False)):
                    found = solve_finite_t_anderson_impurity([temperature], spec=SpinModelSpec(**given), method="exact_sector_lehmann", n_matsubara=8, **options)
                    with self.subTest(sites=sites, U=u, hz=hz, options=options):
                        np.testing.assert_allclose([found.impurity_occupancy[0], found.impurity_double_occupancy[0]], want[:2], atol=1e-9)
                        self.assertEqual(found.is_particle_hole_symmetric, level == -u / 2 and hz == 0.0)
                        if options.get("compute_susceptibility", True):
                            chi = [found.chi_f_local_kubo_emu_per_mol[0], found.chi_imp_incremental_emu_per_mol[0]]
                            np.testing.assert_allclose(chi, 4.0 * ref.CHI_EMU * want[2:], rtol=1e-8)
                spec = SpinModelSpec(**given, metadata={"moment_g_tensor": turned.tolist()})
                run = lambda: solve_finite_t_anderson_impurity([temperature], spec=spec, method="exact_sector_lehmann", n_matsubara=8)  # noqa: E731
                if hz:  # the response along x and that along z differ
                    with self.assertRaisesRegex(ValueError, "in-plane entries"):
                        run()
                else:
                    self.assertAlmostEqual(run().chi_f_local_kubo_emu_per_mol[0] / (turned[2] @ turned[2] * ref.CHI_EMU * want[2]), 1.0, delta=1e-8)

    def test_inputs_that_the_ensemble_does_not_use(self) -> None:
        """The solver takes all electron numbers together: a given filling is named."""
        from equipoise.dmft import solve_finite_t_anderson_impurity

        spec = SpinModelSpec(family="anderson_impurity_1d", n_sites=2, U=4.0, n_elec=2)
        with self.assertWarnsRegex(UserWarning, "n_elec"):
            solve_finite_t_anderson_impurity([20.0], spec=spec, method="exact_sector_lehmann", n_matsubara=8)


class TestRingsOfTwoSites(unittest.TestCase):
    """Two sites have one bond, also with a periodic boundary (as in the spin-1/2 models); spin-1 and boson chains counted it twice."""

    def test_energies(self) -> None:
        # analytic: J (S(S + 1) - 4) / 2 of two spins 1, and (U - sqrt(U^2 + 16 t^2)) / 2 of two bosons
        for given, want in (
            (dict(family="spin1_haldane_chain", n_sites=2, J=1.0), -2.0), (dict(family="bose_hubbard_1d", n_sites=2, U=2.0, t=1.0, n_bosons=2, n_max=2), 1.0 - math.sqrt(5.0)),
            (dict(family="heisenberg_xyz_chain", n_sites=2, J=1.0), -0.75), (dict(family="hubbard_1d", n_sites=2, U=2.0, n_elec=2), 1.0 - math.sqrt(5.0)),
        ):  # fmt: skip
            for bc in ("open", "periodic"):
                for solver in ("ed", "mps"):
                    with self.subTest(family=given["family"], bc=bc, solver=solver):
                        energy = run_experiment(SpinModelSpec(**given, bc_x=bc), solver=solver, compute_gap=False)["observables"]["energy"]
                        self.assertAlmostEqual(energy, want, places=8)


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
        # Two of four sites are left in the upper layer and one in the lower: the complete lattice with a removed site holds these fields
        gone = SpinModelSpec(
            family="tj_lattice", l1=2, l2=1, n_layers=2, t_perp=1.0, n_elec=1, vacancy_sites=(0,), metadata={"layer_fields": (0.3, -0.1)}
        ).to_tj_model()  # fmt: skip
        self.assertIsInstance(gone, TJLatticeModel)
        back = gone.to_spec()
        self.assertEqual((back.l1, back.l2, back.n_layers, back.vacancy_sites), (2, 1, 2, (0,)))
        self.assertEqual(back.to_tj_model().site_hz.tolist(), [-0.1, 0.3, -0.1])
        # In another order the three sites are a list of sites, and for that a specification has only one field
        with self.assertRaisesRegex(ValueError, "differ from site to site"):
            gone.permuted_sites([1, 0, 2]).to_spec()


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

    def test_every_input_that_the_scan_replaces(self) -> None:
        """All inputs of a uniform field go, not only `B_cubic`, and no warning names a spin sector or an electron number that the scan set itself."""
        from equipoise.plateaus import scan_field_magnetization

        honeycomb = dict(family="kitaev_honeycomb", l1=2, l2=2, bc_x="open", bc_y="open", K=1.0)
        want = scan_field_magnetization(SpinModelSpec(**honeycomb), [0.0, 1.1], solver="ed")["energies"]
        for field in (dict(h111=0.9), dict(B_cryst=(0.3, 0.5, 0.7)), dict(B_spherical_cryst=(0.9, 0.4, 0.2)), dict(hx=0.6, h111=0.3)):
            with self.subTest(field=field), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                spec = SpinModelSpec(**honeycomb, **field)
                self.assertGreater(abs(run_experiment(spec, solver="ed", compute_gap=False)["observables"]["energy"] - want[0]), 0.01)
                np.testing.assert_allclose(scan_field_magnetization(spec, [0.0, 1.1], solver="ed")["energies"], want, atol=1e-9)
        spin1, electrons = dict(family="spin1_haldane_chain", n_sites=3, J=1.0), dict(family="tj_lattice", l1=2, l2=1, J=0.5)
        for given, axis in itertools.product(
            (dict(spin1, two_sz=2), dict(spin1, sz_target=1), dict(electrons, n_up=1, n_down=0), dict(electrons, n_elec=2, sz_target=1.0)), ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
        ):  # fmt: skip
            with self.subTest(given=given, axis=axis), warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                scan_field_magnetization(SpinModelSpec(**given), [0.0, 0.7], field_axis=axis, solver="mps" if axis[0] and "tj" in given["family"] else "ed")

    def test_spin_1_in_zero_field(self) -> None:
        """A chain with a total spin had the magnetization -1 (ferromagnet) or -1/3 (three sites) in zero field."""
        from equipoise.plateaus import scan_field_magnetization

        for n, j, polarized in ((4, -1.0, 1.0), (3, 1.0, 1.0 / 3.0)):
            with self.subTest(n=n, J=j):
                m = scan_field_magnetization(SpinModelSpec(family="spin1_haldane_chain", n_sites=n, J=j, bc_x="open"), [-0.2, 0.0, 0.2])
                np.testing.assert_allclose(m["magnetization_m_over_msat"], [-polarized, 0.0, polarized], atol=1e-9)
        for family, size in (("spin1_haldane_chain", dict(n_sites=4)), ("heisenberg_xyz_chain", dict(n_sites=4, J=1.0)), ("hubbard_1d", dict(n_sites=4, U=4.0, n_elec=3)), ("tj_1d", dict(l1=4, n_elec=3))):
            with self.subTest(family=family):  # a removed site has no spin; it was counted for spin 1, so that all other spins together gave 3/4
                polarized = scan_field_magnetization(SpinModelSpec(family=family, vacancy_sites=(1,), **size), [-9.0, 9.0], solver="ed")
                np.testing.assert_allclose(polarized["magnetization_m_over_msat"], [-1.0, 1.0], atol=1e-9)

    def test_zero_field_of_a_scan_along_any_axis(self) -> None:
        """In zero field the solvers of one `S^z` were not asked for the other components, and the magnetization was NaN."""
        from equipoise.plateaus import scan_field_magnetization

        for given in (dict(family="triangular_2d", l1=2, l2=2), dict(family="custom_spin_lattice", n_sites=4, custom_bonds=[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)]), dict(family="spin1_haldane_chain", n_sites=3)):
            for axis in ((1.0, 0.0, 0.0), (1.0, -1.0, 1.0)):
                with self.subTest(given=given, axis=axis):
                    found = scan_field_magnetization(SpinModelSpec(**given), [0.0, 9.0], solver="ed", field_axis=axis)["magnetization_m_over_msat"]
                    self.assertAlmostEqual(found[0], 0.0, places=8)  # analytic: the ground state is a singlet
                    if "spin1" not in given["family"]:
                        self.assertAlmostEqual(found[1], 1.0, places=7)  # analytic: polarized (the solver rounds the components)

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
        self.assertEqual(tilted["magnetization_m_over_msat"][0], 0.0)  # polarized along z: nothing along the field axis x
        self.assertTrue(math.isnan(tilted["magnetization_m_over_msat"][1]))
        self.assertLess({0.0, 1.0}, spins)  # the cases must cover zero, full and partial magnetization

    def test_the_spin_sector_of_the_specification_does_not_matter(self) -> None:
        """The scan compares all sectors, whichever the specification names. That one was left out where it was named by `two_sz` (spin 1)."""
        from equipoise.plateaus import scan_field_magnetization

        fields, bonds = [0.0, 0.3, -0.7, 2.5], [(i, j, np.eye(3)) for i, j in ref.chain_bonds(3, False)]
        spin1 = ref.SpinCluster(3, bonds, two_s=2, onsite=[(i, np.diag([-0.8, 0.0, -0.8])) for i in range(3)]).hamiltonian()
        z1 = np.diag([sum(m) for m in itertools.product((1, 0, -1), repeat=3)]).astype(float)
        fock = ref.FockModel(6, hubbard_chain(3, 4.0), lambda b: sum(b) == 3)
        z2 = total_spin(fock, [(2 * i, 2 * i + 1) for i in range(3)])[2]
        for model, h, s_z, given in (
            (dict(family="spin1_haldane_chain", n_sites=3, J=1.0, D=-0.8), spin1, z1, [{}, *({"two_sz": 2 * m} for m in range(-3, 4)), *({"sz_target": m} for m in (-1, 1, 2)), {"two_sz": 2, "sz_target": 1}]),
            (dict(family="hubbard_1d", n_sites=3, U=4.0, n_elec=3), fock.hamiltonian(), z2, [{}, *({"two_sz": m} for m in (-3, -1, 1, 3)), {"sz_target": 1.5}, {"sz_target": -0.5}, {"n_up": 0}, {"n_up": 3, "n_down": 0}]),
        ):  # fmt: skip
            want = [np.linalg.eigvalsh(h - b * s_z)[0] for b in fields]
            for sector in given:
                with self.subTest(model=model["family"], sector=sector):
                    found = scan_field_magnetization(SpinModelSpec(**model, **sector), fields, solver="ed")
                    np.testing.assert_allclose(found["energies"], want, rtol=0, atol=1e-9)

    def test_in_plane_dm_of_the_tj_model(self) -> None:
        """An in-plane `Dm` breaks the conservation of S^z: the energies were those of single S^z sectors, without its effect."""
        from equipoise.plateaus import scan_field_magnetization

        fields = [0.2, 0.7, 2.0]
        for dm, axis in ((0.3, 0.0, 0.0), 1.0), ((0.1, 0.2, 0.3), -1.0), ((0.0, 0.0, 0.3), 1.0):
            spec = SpinModelSpec(family="tj_lattice", l1=2, l2=1, n_layers=2, J=0.5, t_perp=0.4, J_perp=0.3, Dm=dm, n_elec=2, two_sz=0, bc_x="open", g_c=2.6)
            found = scan_field_magnetization(spec, fields, field_axis=(0.0, 0.0, axis))
            effect = []
            for b, energy, m in zip(fields, found["energies"], found["magnetization_m_over_msat"]):
                fock, s_tot = two_layers(2, (1.0, 0.4), (0.5, 0.3), (0.0, 0.0, 2.6 * b * axis), dm=dm, electrons=2)
                e, v = fock.eigh()
                s_z = [(v.conj().T @ s_tot[2] @ v)[0, 0].real, *np.sort(np.linalg.eigvalsh(s_tot[2]))[-1:]]
                along = [fock.hamiltonian()[np.ix_(k, k)] for k in ([i for i, x in enumerate(np.diag(s_tot[2]).real) if x == sz] for sz in (-1, 0, 1))]
                effect.append(min(np.linalg.eigvalsh(h)[0] for h in along) - e[0])  # what the sectors of S^z leave out
                with self.subTest(Dm=dm, axis=axis, field=b):
                    self.assertAlmostEqual(energy, e[0], places=8)
                    self.assertAlmostEqual(m, axis * s_z[0] / s_z[1], places=6)
            self.assertEqual(max(effect) > 1e-3, any(dm[:2]), effect)

    def test_direction_of_the_magnetization(self) -> None:
        """
        The moment along the field over the one of polarized spins is the spin along `u·g` (u: the axis of the field). Along -z it had the
        wrong sign, for honeycomb models it was NaN, and where g turns the spins away from the field it was their component along the field.
        """
        from equipoise.plateaus import scan_field_magnetization

        near = ref.bonds_by_distance(*ref.honeycomb(2, 2, False, False), 1.0)
        kitaev = [(i, j, np.diag(np.eye(3)[ref.honeycomb_bond_flavor(d, i % 2 == 0)])) for i, j, d in near]
        chain, tilted = [(i, i + 1, np.eye(3)) for i in range(3)], np.array([[2.0, 0.3, 0.4], [0.1, -1.9, 0.2], [0.6, -0.5, 2.2]])
        uniaxial = {axis: ref.uniaxial_g(1.7, 2.6, axis) for axis in ((1.0, 1.0, 1.0), (0.0, 0.0, 1.0))}
        turned = []
        for name, k, cluster, g_axis in (  # the g factors of the honeycomb belong to the axis [111] of the cubic coordinates
            ("honeycomb", dict(family="kitaev_honeycomb", l1=2, l2=2, K=1.0, bc_x="open", bc_y="open"), (8, kitaev, 1), (1.0, 1.0, 1.0)),
            ("chain", dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0, bc_x="open"), (4, chain, 1), (0.0, 0.0, 1.0)),
            ("spin 1", dict(family="spin1_haldane_chain", n_sites=4, J=1.0, bc_x="open"), (4, chain, 2), (0.0, 0.0, 1.0)),
        ):
            for given, g in (G_TENSOR, uniaxial[g_axis]), ({"metadata": {"g_tensor_override": tilted.tolist()}}, tilted):
                for axis in ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.6, 0.0, 0.8], [-1.0, 0.0, 0.0]):
                    b = 0.5
                    acts_on = np.array(axis) @ g
                    model = ref.SpinCluster(cluster[0], cluster[1], b * acts_on, two_s=cluster[2])
                    e, v = model.eigh()
                    spins = [(v[:, 0].conj() @ sum(model.spin(i, a) for i in range(model.n)) @ v[:, 0]).real / (model.n * cluster[2] / 2) for a in range(3)]
                    along = np.dot(acts_on, spins) / np.linalg.norm(acts_on)
                    turned.append(abs(along - np.dot(axis, spins)))  # what the component along the field gives instead
                    with self.subTest(model=name, axis=axis, g=g[2].tolist()):
                        self.assertGreater(e[1] - e[0], 1e-3)
                        self.assertGreater(along, 0.05)
                        found = scan_field_magnetization(SpinModelSpec(**k, **given), [b], field_axis=axis)
                        self.assertAlmostEqual(found["energies"][0], e[0], places=7)
                        if name == "spin 1" and np.any(acts_on[:2]):  # its solvers give only the z component of the spin
                            self.assertTrue(math.isnan(found["magnetization_m_over_msat"][0]))
                        else:
                            self.assertAlmostEqual(found["magnetization_m_over_msat"][0], along, places=5)
        self.assertGreater(max(turned), 1e-2)

    def test_plateaus_with_a_tilted_g_tensor(self) -> None:
        """A field along z acts on the spins along the z row of the g tensor: its length sets the fields, its direction the moments."""
        from equipoise.plateaus import simulate_plateau_nmr_spectrum, solve_magnetization_plateaus
        from equipoise.sectors import SectorConservationError

        triangle = dict(family="kagome_2d", l1=1, l2=1, J=1.0, bc_x="open", bc_y="open")
        couplings, hyperfine = [(0, 1, 1.0), (1, 2, 0.7), (0, 2, 0.4)], np.array([[-3.0, 0.2, 0.0], [0.1, -4.0, 0.3], [0.0, 0.5, -10.0]])
        graph = dict(family="custom_spin_lattice", n_sites=3, custom_bonds=couplings, site_positions=[[0.0, 0.0], [1.0, 0.0], [0.5, 0.8]])
        for row in (0.0, 0.0, 2.0), (1.2, 0.0, 1.6), (0.3, -0.4, 2.1), (0.0, 0.0, -2.0):
            g = np.array([[2.0, 0.0, 0.3], [0.0, 1.8, 0.0], row])
            b_sat = 1.5 / (np.linalg.norm(row) * ref.MU_B_MEV_PER_T)  # analytic: E(S = 3/2) - E(S = 1/2) = 3 J / 2 of the triangle
            for key in "g_tensor_override", "moment_g_tensor":
                spec = SpinModelSpec(**triangle, metadata={key: g.tolist()})
                for model in spec, spec.to_frustrated_2d_model():
                    with self.subTest(row=row, given=key, model=type(model).__name__):
                        found = solve_magnetization_plateaus(model, j_coupling_unit="meV")
                        self.assertAlmostEqual(found.saturation_field_tesla, b_sat, places=6)
            cluster = ref.SpinCluster(3, [(i, j, x * np.eye(3)) for i, j, x in couplings], 1e-3 * np.array(row))
            state = cluster.eigh()[1][:, 0]
            spins = np.array([[(state.conj() @ cluster.spin(i, a) @ state).real for a in range(3)] for i in range(3)])
            spec = SpinModelSpec(**graph, metadata={"moment_g_tensor": g.tolist()})
            for model in spec, spec.to_frustrated_2d_model():
                found = simulate_plateau_nmr_spectrum(model, hyperfine_T_per_muB=hyperfine, field_grouping_tol_T=1e-9)
                fields = {line["sites"][0]: line["b_int_T"] for line in found["sublattice_internal_fields"]}
                with self.subTest(row=row, model=type(model).__name__):
                    np.testing.assert_allclose([fields[i] for i in sorted(fields)], spins @ g.T @ hyperfine.T, atol=1e-6)
        tilted, along_minus_z = {"moment_g_tensor": [[2, 0, 0], [0, 2, 0], [1.2, 0, 1.6]]}, {"moment_g_tensor": np.diag([2.0, 2.0, -2.0]).tolist()}
        site_fields = {"local_fields": [[0.0, 0.0, 0.3], [0.0, 0.0, -0.1], [0.0, 0.0, 0.2]]}
        for name, spec in (
            ("anisotropic exchange", SpinModelSpec(**triangle, Jz=0.5, metadata=tilted)),
            ("fields of sites", SpinModelSpec(**triangle, metadata={**tilted, **site_fields})),
            ("fields of sites, -z", SpinModelSpec(**triangle, metadata={**along_minus_z, **site_fields})),
            ("Dm on one bond", SpinModelSpec(**{**graph, "custom_bonds": [(0, 1, 1.0), {"u": 1, "v": 2, "J_xy": 1.0, "Jz": 1.0, "Dm": (0.0, 0.0, 0.5)}]}, metadata=tilted)),
        ):
            for solver in solve_magnetization_plateaus, simulate_plateau_nmr_spectrum:
                with self.subTest(model=name, solver=solver.__name__), self.assertRaisesRegex(SectorConservationError, "z row of the g tensor"):
                    solver(spec)

    def test_scans_of_a_field_with_a_given_g_tensor(self) -> None:
        """With the C++ extension `scan_parameter` solves all values at once: a field had the factor of `g_ab`, `g_c` there, also beside a g tensor."""
        from equipoise.lab import scan_parameter

        def energies(spec, name, values):
            points = scan_parameter(spec, name, values, solvers=("mps",), compute_gap=False, chi_max=32)["points"]
            return [pt["runs"]["mps"]["observables"]["energy"] for pt in points]

        diagonal, tilted = np.diag([1.8, 1.7, 2.6]), np.array([[1.8, 0.2, 0.1], [0.3, 1.7, -0.2], [0.4, 0.1, 2.6]])
        fields = [0.2, 0.6]
        for model in (
            dict(family="hubbard_1d", n_sites=4, U=3.0, bc_x="open", n_elec=4),
            dict(family="kondo_lattice_1d", n_sites=2, J_K=1.0),
            dict(family="periodic_anderson_1d", n_sites=2, U=3.0, V_hyb=0.5),
            dict(family="bilayer_hubbard", l1=2, l2=1, U=3.0),
        ):
            spec = SpinModelSpec(**model, two_sz=2, mu_b=0.7, metadata={"g_tensor_override": diagonal.tolist()})
            low, high = energies(spec, "hz", fields)
            with self.subTest(model=model["family"]):
                self.assertAlmostEqual(high - low, -0.7 * 2.6 * (fields[1] - fields[0]), places=6)  # analytic: S^z = 1 is conserved
        bonds = [(0, 1, np.eye(3)), (1, 2, np.eye(3))]
        for g in diagonal, tilted:
            for name, axis in ("hx", 0), ("hz", 2):
                sector = {} if np.any(g[axis, :2]) else {"sz_target": 1}  # S^z is conserved only if the field acts along z
                spec = SpinModelSpec(family="spin1_haldane_chain", n_sites=3, J=1.0, bc_x="open", **sector, metadata={"g_tensor_override": g.tolist()})
                want = [ref.SpinCluster(3, bonds, b * g[axis], two_s=2).eigh()[0][0] for b in fields]
                with self.subTest(model="spin 1", field=name, g=g[axis].tolist()):
                    np.testing.assert_allclose(energies(spec, name, fields), want, atol=1e-6)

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
            (dict(family="shastry_sutherland_2d", l1=1, l2=1, J_dimer=0.8, J_inter=0.4), [dict(J_dimer=None), dict(J_inter=None), dict(J_dimer=None, J=0.6)]),
            (dict(**ladder, n_elec=3, n_layers=2, t_perp=0.4), [dict(U=4.0), dict(J=0.0), dict(J=0.7), dict(two_sz=3)]),
            (dict(family="tj_lattice", l1=3, l2=1, bc_x="open", U=8.0, n_elec=3), [dict(l3=2), dict(J=0.4), dict(l2=2), dict(n_elec=None)]),
            (dict(**ladder, U=8.0, n_layers=2, t_perp=0.0, J_perp=0.3, n_elec=3), [dict(J_perp=0.0), dict(t_perp=None), dict(U=None)]),
            (dict(family="bilayer_tj", l1=2, l2=1, bc_x="open", n_elec=3), [dict(J=0.7), dict(t_perp=0.4)]),
            (dict(family="tj_1d", l1=3, bc_x="open", n_elec=2), [dict(J=0.7), dict(l1=4)]),
            (dict(family="hubbard_1d", n_sites=3, n_elec=3, two_sz=1, hz=0.4), [dict(U=2.0), dict(two_sz=3), dict(hz=None), dict(n_elec=2, two_sz=2)]),
            (dict(family="kondo_lattice_1d", n_sites=2, bc_x="open", n_elec=1, two_sz=3), [dict(J_K=1.0), dict(two_sz=1), dict(J_H=0.4)]),
            # What follows from the name of a family (one chain, two or three layers, the boundary of the toric code) goes with that name
            (dict(family="tj_1d", l1=4, J=0.4), [dict(family="tj_2d", l1=2, l2=2)]),
            (dict(family="bilayer_tj", l1=2, l2=1, J=0.4), [dict(family="tj_2d")]),
            (dict(family="trilayer_hubbard", l1=2, l2=1, U=4.0), [dict(family="multilayer_hubbard")]),
            (dict(family="toric_code_2d", l1=2, l2=2), [dict(family="kitaev_honeycomb")]),
            (dict(family="spin1_haldane_chain", n_sites=3), [dict(family="heisenberg_xyz_chain")]),
            # The fields of different names add up
            (dict(**chain, J=1.0, hz=2.0), [dict(h111=0.3), dict(B_cryst=(0.3, 0.2, 0.0))]),
            (dict(**chain, J=1.0, h111=2.0), [dict(hz=0.3), dict(hx=0.4), dict(B_cubic=(0.3, 0.0, 0.4))]),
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

        # A field given as a vector replaces the one given by its components, and a new U moves the level -U/2 of an impurity
        chain = dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0)
        self.assertEqual(dataclasses.replace(SpinModelSpec(**chain, hx=0.1, hz=0.3), B_cubic=(0.0, 0.2, 0.5)), SpinModelSpec(**chain, B_cubic=(0.0, 0.2, 0.5)))
        for family in ("anderson_impurity_1d", "periodic_anderson_1d"):
            for level in ({}, {"eps_f": -1.0}):
                spec, want = (SpinModelSpec(family=family, n_sites=2, U=u, **level) for u in (4.0, 6.0))
                for copy_ in (spec.with_param("U", 6.0), dataclasses.replace(spec, U=6.0)):
                    np.testing.assert_allclose(self.numbers(copy_), self.numbers(want), rtol=0, atol=1e-9, err_msg=family)
        # One component of the vector D: the other two stay
        ring = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=3, J=1.0, Dm=(0.1, 0.2, 0.3))
        for name, want in (("Dx", (0.7, 0.2, 0.3)), ("Dy", (0.1, 0.7, 0.3)), ("Dz", (0.1, 0.2, 0.7))):
            self.assertEqual(ring.with_param(name, 0.7), dataclasses.replace(ring, Dm=want))
        # A model that has no `n_holes` keeps its filling, and `n_holes` is named; it was the half-filled chain
        electrons = SpinModelSpec(family="hubbard_1d", n_sites=4, bc_x="open", U=4.0, n_up=1, n_down=1)
        for copy_ in (electrons.with_param("n_holes", 1), dataclasses.replace(electrons, n_holes=1)):
            np.testing.assert_allclose(self.numbers(copy_), self.numbers(electrons), rtol=0, atol=1e-9)
            self.assertIn("n_holes=1 are not used", " ".join(copy_._unused_input_notes))
        # A scan of the inner layer replaces given potentials of three layers; two layers have no inner one, and they lost their potentials
        for layers, potentials in ((3, (0.1, 0.9, -0.2)), (2, (0.0, 1.5))):
            base = dict(family="tj_lattice", l1=2, l2=1, bc_x="open", n_layers=layers, n_elec=3, J=0.4)
            spec = SpinModelSpec(**base, layer_potentials=potentials)
            copy_ = spec.with_param("delta_eps_inner", 0.6)
            want = SpinModelSpec(**base, delta_eps_inner=0.6) if layers == 3 else spec
            np.testing.assert_allclose(self.numbers(copy_), self.numbers(want), rtol=0, atol=1e-9)
            self.assertEqual("delta_eps_inner=0.6 are not used" in " ".join(copy_._unused_input_notes), layers == 2)
        # `allow_zero_J` in the metadata belongs to the J = 0 that it was given with
        pair = dict(family="tj_lattice", l1=2, l2=1, bc_x="open", U=8.0, n_elec=2)
        zero = SpinModelSpec(**pair, J=0.0, metadata={"allow_zero_J": True})
        for copy_ in (dataclasses.replace(zero, J=None), zero.with_param("J", None)):
            np.testing.assert_allclose(self.numbers(copy_), self.numbers(SpinModelSpec(**pair)), rtol=0, atol=1e-9)
        self.assertAlmostEqual(self.numbers(zero)[-1] - self.numbers(SpinModelSpec(**pair, J=0.0))[-1], 0.0, places=9)

    def test_a_given_value_that_the_model_already_shows(self) -> None:
        """`toric_code_2d` shows a periodic boundary, `hubbard_2leg` two legs. The same value, given with another model, was lost."""
        toric, plane = dict(family="toric_code_2d", l1=2, l2=2), dict(l1=2, l2=2)
        for base, change, want in (
            (toric, dict(family="kitaev_honeycomb", bc_x="periodic"), dict(plane, bc_x="periodic")),
            (dict(toric, bc_x="open"), dict(family="kitaev_honeycomb", bc_x="periodic"), dict(plane, bc_x="periodic")),
            (dict(toric, boundary="open"), dict(family="kitaev_honeycomb", bc_x="periodic", bc_y="periodic"), dict(plane, boundary="periodic")),
            (dict(toric, bc_x="open"), dict(family="kitaev_honeycomb"), dict(plane, bc_x="open")), (toric, dict(family="kitaev_honeycomb"), plane),
            (dict(family="hubbard_2leg", l1=2), dict(family="triangular_2d", l2=2), plane), (dict(family="bilayer_tj", **plane), dict(family="tj_2d", n_layers=2), dict(plane, n_layers=2)),
            (dict(family="tj_2d", **plane), dict(family="triangular_2d", J=0.4), dict(plane, J=0.4)),
        ):  # fmt: skip
            spec, want = SpinModelSpec(**base), SpinModelSpec(family=change["family"], **want)
            for way, found in (("replace", dataclasses.replace(spec, **change)), ("twice", dataclasses.replace(dataclasses.replace(spec), **change))):
                with self.subTest(base=base, change=change, way=way):
                    self.assertEqual((found.bc_x, found.bc_y, found.l1, found.l2, found.P), (want.bc_x, want.bc_y, want.l1, want.l2, want.P))
                    self.assertEqual(found.rendered_hamiltonian_formula(), want.rendered_hamiltonian_formula())
                    if want.P <= 8:
                        np.testing.assert_allclose(self.numbers(found), self.numbers(want), rtol=0, atol=1e-9)

    def test_couplings_of_the_rungs_in_a_file(self) -> None:
        """The rungs of a ladder take `J` and `V_intra`: a file showed a default of `J_perp` that is not used."""
        ladder = SpinModelSpec(family="tj_lattice", l1=3, l2=2, J=0.3).to_dict()
        self.assertEqual((ladder["J_perp"], ladder["V_perp"]), (None, None))
        self.assertEqual(SpinModelSpec(family="tj_lattice", l1=3, l2=2, J=0.3, J_perp=0.2).to_dict()["J_perp"], 0.2)

    def test_inputs_of_the_tj_model_given_in_the_metadata(self) -> None:
        """definition: the new value counts, not the one in `metadata`. With `metadata={"include_three_site": True}`,
        `dataclasses.replace(spec, include_three_site=False)` kept the three-site term without a word."""
        chain, pair = dict(family="tj_lattice", l1=3, l2=1, bc_x="open"), dict(n_up=1, n_down=1, include_three_site=True)
        for name, old, new, rest in (
            ("include_three_site", True, False, dict(n_up=1, n_down=1, U_parent=8.0)), ("U_parent", 6.0, 12.0, pair), ("n_holes", 1, 2, {}),
            ("alpha_nn", 0.0, 1.0, dict(pair, U_parent=8.0)), ("three_site_scale", 0.2, 1.0, dict(pair, U_parent=8.0)),
        ):  # fmt: skip
            spec = SpinModelSpec(**chain, **rest, metadata={name: old})
            self.assertEqual(getattr(spec, name), old)  # the field shows the value that counts
            loaded = SpinModelSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
            self.assertEqual(loaded, spec)
            for value in (new, None):
                plain = SpinModelSpec(**chain, **rest, **({} if value is None else {name: value}))
                want = self.numbers(plain)
                if (name, value) != ("n_holes", None):  # one hole is the default
                    self.assertGreater(float(np.max(np.abs(self.numbers(spec) - want))), 1e-3, name)
                copies = [dataclasses.replace(spec, **{name: value}), dataclasses.replace(loaded, **{name: value}), spec.with_param(name, value)]
                copies.append(SpinModelSpec.from_dict({**saved(spec), name: value}))  # a file that shows the entry of `metadata` in its place
                for copy_ in copies:
                    with self.subTest(name=name, value=value):
                        np.testing.assert_allclose(self.numbers(copy_), want, rtol=0, atol=1e-9)
                        self.assertEqual(copy_._unused_input_notes, plain._unused_input_notes)  # nothing about an entry that is gone
            if name != "include_three_site":  # two new values that contradict each other
                both = dataclasses.replace(spec, **{name: new}, metadata={name: 3})
                self.assertIn(f"metadata['{name}']", " ".join(both._unused_input_notes))
            self.assertEqual(getattr(dataclasses.replace(spec, metadata={}), name), getattr(SpinModelSpec(**chain, **rest), name))
        for name, first, second, rest in (("U_parent", 8.0, 6.0, pair), ("alpha_nn", 0.0, 0.5, dict(pair, U_parent=8.0)), ("three_site_scale", 0.2, 0.5, dict(pair, U_parent=8.0))):
            spec, plain = SpinModelSpec(**chain, **rest, **{name: first}, metadata={name: second, "note": 1}), SpinModelSpec(**chain, **rest, metadata={"note": 1})
            for copy_ in (spec.with_param(name, None), SpinModelSpec.from_dict(json.loads(json.dumps(spec.to_dict()))).with_param(name, None)):
                with self.subTest(emptied=name):  # `None` is the default value, not the one of the second place
                    self.assertEqual((copy_.metadata, copy_._unused_input_notes), (plain.metadata, plain._unused_input_notes))
                    np.testing.assert_allclose(self.numbers(copy_), self.numbers(plain), rtol=0, atol=1e-9)
        self.assertEqual(SpinModelSpec(**chain, n_holes=1, metadata={"n_holes": 2}).with_param("n_elec", 3).to_tj_model().n_holes, 0)
        # The holes stay when a number of electrons that was not given is emptied, and a new number of electrons replaces them
        holes = SpinModelSpec(**chain, metadata={"n_holes": 2})
        both = SpinModelSpec(**chain, n_elec=1, metadata={"n_holes": 2})
        for spec, change, electrons in ((holes, {"n_elec": None}, 1), (holes, {"n_up": None}, 1), (holes, {"n_elec": 2}, 2), (holes, {"n_elec": 3}, 3),
                                        (both, {"n_elec": None}, 1), (both, {"n_elec": 2}, 2)):
            for copy_ in (dataclasses.replace(spec, **change), spec.with_param(*next(iter(change.items())))):
                with self.subTest(change=change, both=spec is both):
                    self.assertEqual(copy_.to_tj_model().n_up + copy_.to_tj_model().n_down, electrons)

    def test_saved_and_loaded_specifications_are_equal(self) -> None:
        small = [dict(family=family, **k) for family, k in SMALL.items()]
        second_names = [  # `to_dict` writes the first name of an input
            dict(family="shastry_sutherland_2d", l1=1, l2=1, J_dimer=1.0, Jz_dimer=0.8, J_inter=0.4, Jz_inter=0.3),
            dict(family="anderson_impurity_1d", n_sites=3, eta=0.2), dict(family="spin1_haldane_chain", n_sites=4, D=0.3, beta=0.1, hz=0.2, two_sz=2),
            dict(family="bilayer_tj", l1=2, l2=1), dict(family="hubbard_2leg", l1=2), dict(family="heisenberg_xyz_chain", n_sites=4, boundary="periodic", hx=0.2, hz=0.3),
            dict(family="triangular_2d", l1=2, l2=2, boundary="cylinder"),
        ]  # fmt: skip
        for given in (*small, *second_names):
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
        name, value = next(iter(change.items()), (None, None))
        if len(change) == 1 and value is not None and name in ("J", "Jz", "U", "D", "hx", "hz", "h111", "t_perp", "J_perp", "J_K", "J_H", "two_sz", "sz_target", "n_elec", "g_c"):
            yield "with_param", spec.with_param(name, value)
        yield "replace, new metadata", dataclasses.replace(spec, **change, metadata=metadata)
        yield "new metadata, then replace", dataclasses.replace(dataclasses.replace(spec, metadata=metadata), **change)
        yield "loaded", dataclasses.replace(loaded, **change)
        yield "loaded, new metadata", dataclasses.replace(loaded, **change, metadata=metadata)
        yield "pickled", dataclasses.replace(pickle.loads(pickle.dumps(spec)), **change)
        yield "asdict", dataclasses.replace(SpinModelSpec(**fields), **change)
        yield "asdict, from_dict", dataclasses.replace(SpinModelSpec.from_dict(fields), **change)


def saved(spec):
    """The dictionary after a round through JSON with sorted keys: a second name is then before or after the first one."""
    return json.loads(json.dumps(spec.to_dict(), sort_keys=True))


def from_flags(data, *flags):
    parser = argparse.ArgumentParser()
    cli._add_model_args(parser)
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "model.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return cli._build_spec_from_args(parser.parse_args(["--spec", str(path), *flags]))


class TestFilesAndFlags(unittest.TestCase):
    """`V42-9`: a saved model that is edited by hand or by flags is the model with all these inputs given to the constructor."""

    def compare(self, found, **given):
        want = SpinModelSpec(**given)
        values = [{k: v for k, v in s.to_dict().items() if k != "metadata"} for s in (found, want)]
        self.assertEqual(*values)  # all inputs, each under one name; some of them depend on which inputs were given
        self.assertEqual(found.metadata, want.metadata)
        np.testing.assert_array_equal(found.moment_g_tensor(), want.moment_g_tensor())
        self.assertEqual(found.rendered_hamiltonian_formula(), want.rendered_hamiltonian_formula())

    def test_flags(self) -> None:
        dimers = dict(family="shastry_sutherland_2d", l1=1, l2=1)
        chain, spin1 = dict(family="heisenberg_xyz_chain", n_sites=4), dict(family="spin1_haldane_chain", n_sites=3)
        impurity, layers = dict(family="anderson_impurity_1d", n_sites=3), dict(family="multilayer_hubbard_2d", l1=2, l2=1)
        electrons = dict(family="hubbard_1d", n_sites=4)
        for file, flags, changed in (
            ({**dimers, "J_dimer": 1.0, "Jz_dimer": 0.8, "J_inter": 0.4, "Jz_inter": 0.3}, "--J 0.9 --Jz 0.5 --J-prime 0.7 --Jz-prime 0.6", dict(J=0.9, Jz=0.5, J_prime=0.7, Jz_prime=0.6)),
            ({**spin1, "D": 0.3, "beta": 0.1}, "--D 0.5 --beta 0.2", dict(D_aniso=0.5, beta_bq=0.2)),
            ({**impurity, "eta": 0.3}, "--eta 0.2", dict(spectral_eta=0.2)),
            ({**layers, "layers": 3}, "--layers 2", dict(n_layers=2)),
            ({**chain, "hz": 0.9}, "--B-cubic 0.1,0,2.5", dict(B_cubic=(0.1, 0.0, 2.5))),
            ({**chain, "B_cubic": [0.1, 0.2, 0.3]}, "--hz 2.5", dict(B_cubic=(0.1, 0.2, 2.5))),
            ({**chain, "B_cubic": [0.1, 0.2, 0.3]}, "--hx 0.4", dict(B_cubic=(0.4, 0.2, 0.3))),
            ({**electrons, "sz_target": 1}, "--two-sz 0", dict(two_sz=0)),
            ({**electrons, "two_sz": 2}, "--sz-target 0", dict(sz_target=0)),
            ({**chain, "n_sites": 4}, "--spins 5", dict(n_sites=None, num_spins=5)),
            ({"family": "heisenberg_xyz_chain", "num_spins": 4}, "--sites 5", dict(n_sites=5)),
            ({**chain, "J": 1.0}, "--g-ab 1 --g-c 1", dict(g_ab=1.0, g_c=1.0)),  # the values are the defaults, but now they are given
        ):  # fmt: skip
            names = {"J_dimer": "J", "Jz_dimer": "Jz", "J_inter": "J_prime", "Jz_inter": "Jz_prime", "D": "D_aniso", "beta": "beta_bq", "eta": "spectral_eta", "layers": "n_layers"}
            given = {names.get(k, k): v for k, v in file.items() if k not in ("hz", "sz_target", "two_sz", "num_spins")}
            for kind, data in (("plain", file), ("saved", saved(SpinModelSpec.from_dict(file)))):
                with self.subTest(file=file, kind=kind, flags=flags):
                    self.compare(from_flags(data, *flags.split()), **{**given, **changed})
        two = saved(SpinModelSpec(family="bilayer_tj", l1=2, l2=1))
        self.compare(from_flags(two, "--model", "trilayer_tj"), family="trilayer_tj", l1=2, l2=1)
        self.compare(from_flags(saved(SpinModelSpec(family="hubbard_2d", l1=4)), "--model", "hubbard_2leg"), family="hubbard_2leg", l1=4)

    def test_edited_files(self) -> None:
        dimers = dict(family="shastry_sutherland_2d", l1=1, l2=1, J=1.0, Jz=0.8, J_prime=0.4, Jz_prime=0.3)
        spin1, impurity = dict(family="spin1_haldane_chain", n_sites=3, D_aniso=0.3, beta_bq=0.1), dict(family="anderson_impurity_1d", n_sites=3, spectral_eta=0.3)
        chain, ladder = dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0), dict(family="tj_lattice", l1=2, l2=1)
        graph = dict(family="custom_fermion_lattice", n_sites=3, custom_hoppings=[[0, 1, 1.0], [1, 2, 1.0]], n_up=1, n_down=1)
        electrons = dict(family="hubbard_1d", n_sites=4, U=4.0)
        for given, edits, changed in (
            (dimers, {"J_dimer": 0.9}, dict(J=0.9)), (dimers, {"Jz_dimer": 0.5}, dict(Jz=0.5)),
            (dimers, {"J_inter": 0.7}, dict(J_prime=0.7)), (dimers, {"Jz_inter": 0.6}, dict(Jz_prime=0.6)),
            (spin1, {"D": 0.5}, dict(D_aniso=0.5)), (spin1, {"beta": 0.2}, dict(beta_bq=0.2)), (impurity, {"eta": 0.2}, dict(spectral_eta=0.2)),
            (dict(ladder, n_layers=2), {"layers": 3}, dict(n_layers=3)), (ladder, {"l3": 2}, dict(l3=2)), (dict(ladder, l3=2), {"l3": 3}, dict(l3=3)),
            (dict(chain, B_cubic=(0.1, 0.2, 0.3)), {"hz": 0.7}, dict(B_cubic=(0.1, 0.2, 0.7))), (dict(chain, hz=0.3), {"hx": 0.4}, dict(hx=0.4)),
            (dict(chain, hz=0.3), {"B_cubic": [0.0, 0.0, 0.8]}, dict(hz=None, B_cubic=(0.0, 0.0, 0.8))),
            (dict(ladder, n_layers=2, U=8.0), {"J": 0.7}, dict(J=0.7)), (dict(ladder, n_layers=2, J=0.7), {"J": None}, dict(J=None)),
            (graph, {"custom_hoppings": [[0, 1, 1.0], [0, 2, 0.5]]}, dict(custom_hoppings=[[0, 1, 1.0], [0, 2, 0.5]])),
            (dict(graph, metadata={"onsite_potentials": [0.1, 0.2, 0.3]}), {"U": 3.0}, dict(U=3.0)),
            (dict(electrons, sz_target=1), {"two_sz": 0}, dict(sz_target=None, two_sz=0)), (dict(electrons, sz_target=1), {"two_sz": 4}, dict(sz_target=None, two_sz=4)),
            (dict(electrons, two_sz=2), {"sz_target": 0}, dict(two_sz=None, sz_target=0)), (dict(electrons, two_sz=2), {"sz_target": 2}, dict(two_sz=None, sz_target=2)),
        ):  # fmt: skip
            for order in ("sorted", "appended"):
                data = {**saved(SpinModelSpec(**given)), **edits}
                with self.subTest(given=given, edits=edits, order=order):
                    self.compare(SpinModelSpec.from_dict(json.loads(json.dumps(data, sort_keys=order == "sorted"))), **{**given, **changed})
                    if None in edits.values():  # an entry that is taken out is not given either
                        self.compare(SpinModelSpec.from_dict({k: v for k, v in data.items() if k not in edits}), **{**given, **changed})

        for name, value in (("Dm", (0.0, 0.0, 0.5)), ("vacancy_sites", (1,)), ("B_cubic", (0.0, 0.0, 0.7))):  # arrays were a ValueError
            given = dict(chain, B_cubic=(0.0, 0.0, 0.3))
            self.compare(SpinModelSpec.from_dict({**SpinModelSpec(**given).to_dict(), name: np.array(value)}), **{**given, name: value})

    def test_an_input_that_is_written_again(self) -> None:
        """The file holds `J`, `B_cubic`, `bc_x` and `bc_y`. The same value under another name, `J_dimer`, `hz` or `boundary`, was lost."""
        dimers, chain = dict(family="shastry_sutherland_2d", l1=1, l2=1), dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0)
        spin1, impurity = dict(family="spin1_haldane_chain", n_sites=3), dict(family="anderson_impurity_1d", n_sites=3)
        in_file = {
            "J_dimer": ("J",), "Jz_dimer": ("Jz",), "J_inter": ("J_prime",), "Jz_inter": ("Jz_prime",), "D": ("D_aniso",), "beta": ("beta_bq",),
            "eta": ("spectral_eta",), "hx": ("B_cubic",), "hz": ("B_cubic",), "boundary": ("bc_x", "bc_y"),
        }  # fmt: skip
        for base, first, written in (
            (dimers, dict(J_dimer=0.9), dict(J_dimer=0.9)), (dimers, dict(J=0.9), dict(J_dimer=0.9)), (dimers, dict(Jz_dimer=0.5), dict(Jz_dimer=0.5)),
            (dimers, dict(J_inter=0.7), dict(J_inter=0.7)), (dimers, dict(Jz_inter=0.6), dict(Jz_inter=0.6)), (impurity, dict(eta=0.2), dict(eta=0.2)),
            (spin1, dict(D=0.3), dict(D=0.3)), (spin1, dict(D_aniso=0.3), dict(D=0.3)), (spin1, dict(beta=0.2), dict(beta=0.2)),
            (chain, dict(hz=0.4), dict(hz=0.4)), (chain, dict(hx=0.3, hz=0.4), dict(hx=0.3, hz=0.4)), (chain, dict(B_cubic=(0.0, 0.0, 0.4)), dict(hz=0.4)),
            (chain, dict(boundary="periodic"), dict(boundary="periodic")), (chain, dict(bc_x="periodic"), dict(boundary="periodic")),
            (dimers, dict(boundary="open"), dict(boundary="open")), (dimers, dict(bc_y="open"), dict(boundary="open")),
        ):  # fmt: skip
            data, old = saved(SpinModelSpec(**base, **first)), {name for other in written for name in in_file[other]}
            ways = {
                "in place of the old entry": SpinModelSpec.from_dict({**{k: v for k, v in data.items() if k not in old}, **written}),
                "beside the old entry": SpinModelSpec.from_dict({**data, **written}),
            }
            if {*written} <= {"boundary", "hx", "hz", "D", "beta", "eta"}:
                ways["flags"] = from_flags(data, *(f"--{name}={value}" for name, value in written.items()))
            for way, found in ways.items():
                with self.subTest(base=base, first=first, written=written, way=way):
                    self.compare(found, **base, **written)

    def test_values_that_were_shown_but_not_given(self) -> None:
        """A file of the t-J model says `J: 0.4`. With another model in the file the default is 1; nothing said that 0.4 is not used."""
        triangle, chain = dict(family="triangular_2d", l1=2, l2=2), dict(family="hubbard_1d", n_sites=4)
        for given, edits, unused in (
            (dict(family="tj_2d", l1=2, l2=2), triangle, ["J=0.4"]), (dict(family="tj_2d", l1=2, l2=2, J=0.4), triangle, []),
            (dict(family="toric_code_2d", l1=2, l2=2), dict(family="kitaev_honeycomb"), ["bc_x='periodic'"]), (dict(triangle), dict(family="kagome_2d"), []),
            (dict(family="hubbard_2leg", l1=2), dict(family="hubbard_1d", n_sites=4), []), (dict(family="hubbard_2leg", l1=2), triangle, ["J=0.0", "l2=2"]),
            (dict(family="bilayer_tj", l1=2, l2=1), dict(family="tj_2d"), ["n_layers=2"]), (dict(family="bilayer_tj", l1=2, l2=1), dict(J=0.7), []),
            (dict(chain, two_sz=2), dict(two_sz=None), ["sz_target=1.0"]), (dict(chain, two_sz=2), dict(two_sz=4), []),
            (dict(family="tj_2d", l1=2, l2=2), dict(J_dimer=0.7, boundary="open"), []),  # another name of the same input
            (dict(family="tj_2d", l1=2, l2=2), dict(U=8.0), ["J=0.4"]), (dict(family="tj_2d", l1=2, l2=2, J=0.4), dict(U=8.0), []),  # `U` gives `J`
        ):  # fmt: skip
            with self.subTest(given=given, edits=edits):
                if "l2" in edits and "l2=2" in unused:
                    edits = {k: v for k, v in edits.items() if k != "l2"}
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    found = SpinModelSpec.from_dict({**saved(SpinModelSpec(**given)), **edits})
                named = [note.split(" of the saved specification is not used")[0] for note in found._unused_input_notes if "saved specification" in note]
                self.assertEqual(named, unused)
                self.assertEqual([str(w.message) for w in caught if "saved specification" in str(w.message)], [n for n in found._unused_input_notes if "saved" in n])

    def test_files_of_older_versions(self) -> None:
        """The files were written by v0.17.1, v0.18.0 and `8678f3b`. The first recorded sizes and boundaries as given that were not."""
        path = pathlib.Path(__file__).parent / "data" / "specifications_of_older_versions.json"
        content = json.loads(path.read_text(encoding="utf-8"))
        for version in ("0.17.1", "0.18.0", "8678f3b"):
            for given, data in zip(content["given"], content[version], strict=True):
                if version == "0.17.1" and given.get("layer_potentials") and given.get("vacancy_sites"):  # it wrote [0.0] in their place
                    with self.assertRaisesRegex(ValueError, "layer_potentials length 1 != n_layers 2"):
                        SpinModelSpec.from_dict(data)
                    continue
                with self.subTest(version=version, given=given):
                    found, want = SpinModelSpec.from_dict(data), SpinModelSpec(**given)
                    self.assertEqual(found.rendered_hamiltonian_formula(), want.rendered_hamiltonian_formula())
                    self.assertEqual(found._unused_input_notes, want._unused_input_notes)
                    np.testing.assert_array_equal(found.moment_g_tensor(), want.moment_g_tensor())
                    energies = [run_experiment(s, solver="ed", compute_gap=False)["observables"]["energy"] for s in (found, want)]
                    self.assertAlmostEqual(*energies, places=11)

    def test_pickle_files_of_older_versions(self) -> None:
        """
        The same models, as these versions pickle them: they ended with an AttributeError, since their metadata have a class of their own. The copies of a
        specification of this version take the same way.
        """
        path = pathlib.Path(__file__).parent / "data" / "specifications_of_older_versions.json"
        content = json.loads(path.read_text(encoding="utf-8"))
        for version, text in content["pickled"].items():
            for given, found in zip(content["given"], pickle.loads(zlib.decompress(base64.b85decode(text))), strict=True):
                with self.subTest(version=version, given=given):
                    want = SpinModelSpec(**given)
                    self.assertEqual(found.rendered_hamiltonian_formula(), want.rendered_hamiltonian_formula())
                    self.assertEqual(found._unused_input_notes, want._unused_input_notes)
                    recorded, now = (set(s.to_dict()["metadata"]["explicit_keys"]) for s in (found, want))
                    self.assertLessEqual(recorded ^ now, {"n_layers", "Jz_prime", "Jz_inter"})  # set by the family; two names of one coupling
                    energies = [run_experiment(s, solver="ed", compute_gap=False)["observables"]["energy"] for s in (found, want)]
                    self.assertAlmostEqual(*energies, places=11)
                    self.compare(dataclasses.replace(found, hz=0.25), **{**given, "hz": 0.25})
        given = dict(family="triangular_2d", l1=3, l2=2, J=1.0, hz=0.2, metadata={"energy_unit": "K"})
        for copied in (copy.copy, copy.deepcopy, lambda s: pickle.loads(pickle.dumps(s))):
            self.compare(copied(SpinModelSpec(**given)), **given)

    def test_numbers_of_numpy(self) -> None:
        """`json.dumps` refused the dictionary of a specification that was made with numbers of NumPy."""
        plain = dict(family="hubbard_1d", n_sites=4, U=3.0, n_up=1, n_down=1, vacancy_sites=(2,), metadata={"onsite": [0, 1]})
        numpy = dict(plain, n_sites=np.int64(4), U=np.float32(3.0), n_up=np.int32(1), vacancy_sites=np.array([2]), metadata={"onsite": np.arange(2)})
        self.assertEqual(saved(SpinModelSpec(**numpy)), saved(SpinModelSpec(**plain)))

    def test_fractions_for_whole_numbers(self) -> None:
        """They were cut off: `n_holes=1.5` was one hole."""
        chain, hubbard, bond = dict(family="tj_1d", l1=4), dict(family="hubbard_1d", n_sites=4), [(0, 1, 1.0)]
        for given in (
            dict(chain, n_holes=1.5), dict(family="tj_1d", l1=3.5), dict(chain, vacancy_sites=(0.5,)), dict(chain, impurity_site=1.5, V_imp=1.0),
            dict(hubbard, n_up=1.5, n_down=1), dict(hubbard, two_sz=1.5), dict(hubbard, sz_target=0.3), dict(family="hubbard_1d", n_sites=3.5),
            dict(family="spin1_haldane_chain", n_sites=3, sz_target=0.5), dict(family="kondo_lattice_1d", n_sites=2, n_elec=1, sz_target=0.3),
            dict(family="bose_hubbard_1d", n_sites=3, n_max=2.5), dict(family="multilayer_hubbard", l1=2, l2=1, n_layers=2.5),
            dict(family="custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1.5, 1.0)]), dict(family="tj_lattice", n_sites=2, custom_hoppings=[(0, 0.5, 1.0)]),
            dict(family="custom_spin_lattice", n_sites=2, custom_bonds=bond, pinning_field=0.3, pinning_sublattice=0.5),
        ):  # fmt: skip
            with self.subTest(given=given), self.assertRaisesRegex(ValueError, "must be a whole number"):
                SpinModelSpec(**given)
        self.assertEqual((SpinModelSpec(**hubbard, sz_target=0.5, n_elec=3).sz_target, SpinModelSpec(family="tj_1d", l1=4.0).l1), (0.5, 4))

    def test_removed_spin_sector(self) -> None:
        """The file holds the sector under `two_sz` and `sz_target`; taking out `two_sz` did nothing."""
        hubbard = lambda keep: ref.FockModel(8, hubbard_chain(4, 4.0), keep).eigh()[0][0]  # noqa: E731
        everything, polarized = hubbard(lambda b: sum(b) == 4), hubbard(lambda b: sum(b[::2]) == 4 and not any(b[1::2]))
        self.assertGreater(polarized - everything, 1.0)
        for given in (
            dict(family="hubbard_1d", n_sites=4, U=4.0, bc_x="open"), dict(family="bilayer_hubbard", l1=2, l2=1), dict(family="kondo_lattice_1d", n_sites=2),
            dict(family="tj_1d", n_sites=4, n_elec=2), dict(family="spin1_haldane_chain", n_sites=4),
        ):  # fmt: skip
            name = "sz_target" if given["family"] == "spin1_haldane_chain" else "two_sz"
            data = saved(SpinModelSpec(**given, **{name: 2 if given["family"] == "tj_1d" else 4}))
            for way, edited in (("None", {**data, name: None}), ("taken out", {k: v for k, v in data.items() if k != name})):
                with self.subTest(given=given, way=way):
                    self.compare(SpinModelSpec.from_dict(edited), **given)
            if given["family"] == "hubbard_1d":
                for name, spec, want in ("sector", SpinModelSpec.from_dict(data), polarized), ("taken out", SpinModelSpec.from_dict(edited), everything):
                    with self.subTest(energy=name):
                        self.assertAlmostEqual(run_experiment(spec, solver="ed", compute_gap=False)["observables"]["energy"], want, places=9)

    def test_entries_that_follow_from_others(self) -> None:
        data = saved(SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, J=1.0, hz=0.3))
        lengths_and_words = ({"B_cubic_resolved": [0.0, 0.7]}, {"P": [4]}, {"P": "six"}, {"local_hilbert_dim": "qubit"})  # these were not named, or a TypeError
        for edit in ({"P": 6}, {"local_hilbert_dim": 3}, {"B_cubic_resolved": [0.0, 0.0, 0.7]}, *lengths_and_words):
            with self.assertWarnsRegex(UserWarning, rf"{next(iter(edit))}=.* is not used: it follows"):
                self.compare(SpinModelSpec.from_dict({**data, **edit}), family="heisenberg_xyz_chain", n_sites=4, J=1.0, hz=0.3)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            SpinModelSpec.from_dict(data)
        with self.assertRaisesRegex(ValueError, "Unknown key"):
            SpinModelSpec.from_dict({**data, "Jq": 0.3})


class TestInputsThatActOnNothing(unittest.TestCase):
    """`V42-9`: every input acts, is refused, or is named as not used. These were dropped without a word, or named although they act."""

    def solve(self, **given):
        """Ground-state energy, and what the specification says about unused inputs."""
        spec = SpinModelSpec(**given)
        return run_experiment(spec, solver="ed", compute_gap=False)["observables"]["energy"], " ".join(spec._unused_input_notes)

    def test_entries_of_electron_lists(self) -> None:
        pair, tj, tensor = [(0, 1, 1.0)], dict(family="tj_lattice", n_sites=2, n_elec=2), {"J_tensor": np.eye(3).tolist()}
        electrons = dict(family="custom_fermion_lattice", n_sites=2, custom_hoppings=pair, n_elec=2, U=4.0)
        hubbard = lambda terms: ref.FockModel(4, hubbard_chain(2, 4.0) + terms, lambda b: sum(b) == 2).eigh()[0][0]  # noqa: E731
        with_j, with_v = hubbard(ref.exchange((0, 1), (2, 3), 0.4)), hubbard(ref.density_density((0, 1), (2, 3), 0.4))
        self.assertGreater(abs(with_j - with_v), 0.1)
        # analytic: two electrons on two sites of the t-J model have J (S.S - n n / 4) = -J in the singlet, or V; one electron has -t
        for given, want, named in (
            (dict(tj, custom_bonds=[(0, 1, 0.4)]), -0.4, None), (dict(tj, custom_bonds=[(0, 1, 0.4, "exchange")]), -0.4, None),
            (dict(tj, custom_bonds=[(0, 1, 0.4, "density")]), 0.4, None), (dict(tj, custom_hoppings=pair, metadata={"custom_density_bonds": [(0, 1, 0.4)]}), 0.4, None),
            (dict(tj, custom_hoppings=pair, metadata={"custom_exchange_bonds": [(0, 1, 0.4), (0, 1, 0.3, "density")]}), -0.1, None),
            (dict(tj, metadata={"custom_exchange_bonds": [(0, 1, 0.7)]}), -0.4, "metadata['custom_exchange_bonds']"),  # beside a lattice
            (dict(tj, custom_bonds=[{"u": 0, "v": 1, "J": 0.4, "kind": "nn"}]), -0.4, "custom_bonds[...]['kind']"),
            (dict(tj, custom_bonds=[{"u": 0, "v": 1, "J": 0.4, **tensor}]), -0.4, "custom_bonds[...]['J_tensor']"),
            (dict(tj, custom_bonds=[(0, 1, 0.4), (1, 1, 0.3)]), -0.4, "custom_bonds entry (1, 1)"),
            (dict(electrons, custom_bonds=[(0, 1, 0.4)]), with_v, None), (dict(electrons, custom_bonds=[(0, 1, 0.4, "exchange")]), with_j, None),
            (dict(electrons, custom_bonds=[{"u": 0, "v": 1, "J": 0.4, **tensor}]), with_j, "custom_bonds[...]['J_tensor']"),
            (dict(electrons, custom_bonds=[(0, 1, 0.4), (0, 0, 0.7)]), with_v, "custom_bonds entry (0, 0)"),
            (dict(tj, n_elec=1, custom_hoppings=[(0, 1, 0.6), (0, 0, 0.3)]), -0.6, "custom_hoppings entry (0, 0)"),
            (dict(tj, n_elec=1, custom_hoppings=[(0, 1, 0.6, 0.6)]), -0.6, None),
            (dict(tj, n_elec=1, custom_hoppings=[{"u": 0, "v": 1, "t_up": 0.6, "t_down": 0.6}]), -0.6, None),
            (dict(tj, n_elec=1, custom_hoppings=[{"u": 0, "v": 1}], t=0.5), -0.5, None),  # the bond has the uniform t
            (dict(tj, n_elec=1, custom_hoppings=[{"u": 0, "v": 1}]), -1.0, None),  # definition: its default
            (dict(tj, n_elec=1, custom_hoppings=[(0, 1, 0.6)], t=0.5), -0.6, "t=0.5"),
            (dict(family="custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 0.4), (1, 1, 0.3)]), -0.3, "custom_bonds entry (1, 1)"),
        ):  # fmt: skip
            with self.subTest(given=given):
                energy, words = self.solve(**given)
                self.assertAlmostEqual(energy, want, places=10)
                self.assertEqual(words, f"Parameter(s) {named} are not used by family={given['family']!r} and will be ignored." if named else "")
        no_spin = dict(family="custom_fermion_lattice", n_sites=2, custom_hoppings=pair, n_elec=1, metadata={"spinful": False})
        for entry in ((0, 1, 0.4, "exchange"), {"u": 0, "v": 1, "J": 0.4}):
            self.assertIn("custom_bonds[...]['J']", self.solve(**no_spin, custom_bonds=[entry])[1])
        for given, words in (
            (dict(tj, custom_bonds=[(0, 1, 0.4, "nn")]), "with a kind of"), (dict(electrons, custom_bonds=[(0, 1, 0.4, 0.3)]), "with a kind of"),
            (dict(tj, custom_hoppings=[(0, 1, 1.0, 0.5)]), "one t for both"), (dict(tj, custom_hoppings=[(0, 1, 1.0, 1.0, 1.0)]), "is not"),
            (dict(tj, custom_bonds=[(0, 1, 0.4, "pair_hopping")]), "no pair hopping"),
            (dict(electrons, custom_hoppings=[{"u": 0, "v": 1}]), "no amplitude"), (dict(electrons, custom_hoppings=[(0, 1, 1.0, 1.0, 1.0)]), "is not"),
            (dict(electrons, custom_hoppings=[*pair, (0, 0, 0.3, 0.4)]), "one value for both"),
            (dict(electrons, custom_hoppings=[*pair, (0, 0, 0.3j)]), "must be real"), (dict(no_spin, custom_hoppings=[(0, 1, 1.0, 0.5)]), "have no spin"),
        ):  # fmt: skip
            with self.subTest(refused=given), self.assertRaisesRegex(ValueError, words):
                self.solve(**given)

    def test_dm_without_a_bond(self) -> None:
        """With an in-plane `Dm` all S^z were solved together, also when no bond was left on which `Dm` acts."""
        for given in (
            dict(l1=3, l2=1, bc_x="open", vacancy_sites=(1,)), dict(l1=2, l2=1, bc_x="open", n_layers=2, vacancy_sites=(0, 3)), dict(n_sites=2, custom_hoppings=[], custom_bonds=[(0, 1, 0.3, "density")]),
            dict(n_sites=3, custom_hoppings=[(0, 1, 1.0), (1, 2, 1.0)], U_parent=8.0, vacancy_sites=(1,)),
        ):  # fmt: skip
            with self.subTest(given=given):
                plain, spec = (SpinModelSpec(family="tj_lattice", hz=1.4, **given, **dm) for dm in ({}, {"Dm": (0.5, 0.0, 0.0)}))
                self.assertIn("Dm=(0.5, 0.0, 0.0)", " ".join(spec._unused_input_notes))
                self.assertEqual(analyze_model(spec)["symmetries"], analyze_model(plain)["symmetries"])
                self.assertNotIn("S_i x S_j", spec.rendered_hamiltonian_formula())
                np.testing.assert_allclose(TestCopies.numbers(spec), TestCopies.numbers(plain), rtol=0, atol=1e-12)
        # analytic: one electron up and one down on two separate sites have no energy in a field along z
        self.assertAlmostEqual(self.solve(family="tj_lattice", l1=3, l2=1, bc_x="open", vacancy_sites=(1,), hz=1.4, Dm=(0.5, 0.0, 0.0))[0], 0.0, places=12)

    def test_spin_split_without_conserved_spin(self) -> None:
        """Where S^z is not conserved, only the number of electrons counts."""
        base = dict(family="tj_lattice", l1=3, l2=1, bc_x="open", Dm=(0.5, 0.0, 0.0))
        for given, named in (
            (dict(n_up=2, n_down=0), "n_up - n_down=2"), (dict(n_up=0, n_elec=2), "n_up - n_down=-2"), (dict(n_down=0, n_elec=2), "n_up - n_down=2"),
            (dict(n_up=1, n_down=1), ""), (dict(n_elec=2), ""),
        ):  # fmt: skip
            with self.subTest(given=given):
                energy, words = self.solve(**base, **given)
                self.assertAlmostEqual(energy, self.solve(**base, n_elec=2)[0], places=11)
                self.assertEqual(words, f"Parameter(s) {named} are not used by family='tj_lattice' and will be ignored." if named else "")
        self.assertEqual(self.solve(**{**base, "Dm": (0.0, 0.0, 0.5)}, n_up=2, n_down=0)[1], "")

    def test_pinning_field_without_a_site(self) -> None:
        labels = dict(family="custom_spin_lattice", n_sites=3, custom_bonds=[(0, 1, 1.0), (1, 2, 0.7)], sublattice_labels=[0, 0, 1])
        for base, label, sites in (
            (dict(family="triangular_2d", l1=3, l2=2), 7, 0), (dict(family="triangular_2d", l1=3, l2=2), 1, 2), (labels, 2, 0), (labels, 1, 1),
            (dict(labels, vacancy_sites=(2,)), 1, 0), (dict(labels, sublattice_labels=None), 1, 0), (dict(labels, sublattice_labels=None), 0, 3),
        ):  # fmt: skip
            with self.subTest(base=base, label=label):
                pinned = dict(pinning_field=3.0, pinning_sublattice=label)
                (energy, words), (without, _) = self.solve(**base, **pinned), self.solve(**base)
                shown = f"-3.0000 sum_{{i in sublattice {label}}} S_i^z" in SpinModelSpec(**base, **pinned).rendered_hamiltonian_formula()
                self.assertEqual((abs(energy - without) > 1e-3, shown, f"pinning_field=3.0, pinning_sublattice={label}" not in words), (sites > 0,) * 3)

    def test_what_sits_on_a_removed_site(self) -> None:
        """Fields and potentials of a removed site were in the formula, and a transverse one kept TPQ from using the sectors of S^z."""
        from equipoise.tpq import _try_extract_u1_sz_bonds

        chain = dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0, vacancy_sites=(1,))
        fields = np.array([[0.0, 0.0, 0.2], [0.7, 0.0, 9.0], [0.0, 0.0, 0.0], [0.0, 0.0, -0.3]])
        on_all, on_present = (SpinModelSpec(**chain, metadata={"local_fields": f.tolist()}) for f in (fields, fields * [[1], [0], [1], [1]]))
        self.assertEqual(on_all.rendered_hamiltonian_formula(), on_present.rendered_hamiltonian_formula())
        self.assertIn("largest component 0.3000", on_all.rendered_hamiltonian_formula())
        self.assertEqual(_try_extract_u1_sz_bonds(on_all, 1.0), _try_extract_u1_sz_bonds(on_present, 1.0))
        self.assertIsNotNone(_try_extract_u1_sz_bonds(on_all, 1.0))
        tj = dict(family="tj_1d", l1=4, vacancy_sites=(1,), metadata={"onsite_potentials": [0.1, 5.0, 0.2, 0.0]})
        self.assertIn("largest size 0.2000", SpinModelSpec(**tj).rendered_hamiltonian_formula())
        self.assertIn("V_imp=2.0, impurity_site=1 are not used", " ".join(SpinModelSpec(**tj, impurity_site=1, V_imp=2.0)._unused_input_notes))
        self.assertNotIn("n_1", SpinModelSpec(**tj, impurity_site=1, V_imp=2.0).rendered_hamiltonian_formula())

    def test_direction_of_the_field_in_the_formula(self) -> None:
        """The object of a t-J model has its transverse field along x; the formula showed that, beside a `Dm` on the axes of the specification."""
        text = SpinModelSpec(family="tj_1d", l1=3, B_cubic=(0.1, -0.2, 0.3), Dm=(0.0, 0.0, 0.4)).rendered_hamiltonian_formula()
        for term in ("-0.1000 sum_i S_i^x", "+0.2000 sum_i S_i^y", "-0.3000 sum_i S_i^z"):
            self.assertIn(term, text)

    def test_field_in_the_formula(self) -> None:
        """
        analytic: without couplings the energy is `-n S |h|`, and `h = mu_b B.g` stands in the formula. The chain showed `B`, the spin-1
        chain no y component, and the lattices the uniaxial g also where `g_tensor_override` was used, or no g at all.
        """
        b, tensor = np.array([0.3, -0.5, 0.4]), np.array([[1.4, 0.2, 0.0], [0.1, 1.7, -0.3], [0.0, 0.2, 2.3]])
        shown_g = {False: "[g_ab=1.700, g_c=2.600]", True: "[g=((1.400, 0.200, 0.000), (0.100, 1.700, -0.300), (0.000, 0.200, 2.300))]"}
        zero = {name: 0.0 for name in ("J", "K")}
        for given, spins, axis in (
            (dict(family="heisenberg_xyz_chain", n_sites=3, J=0.0), 3, 0), (dict(family="custom_spin_lattice", n_sites=3, custom_bonds=[(0, 1, 0.0)]), 3, 0),
            (dict(family="spin1_haldane_chain", n_sites=3, J=0.0), 6, 0), (dict(family="tj_1d", l1=2, J=0.0, t=0.0, n_elec=2), 2, 0),
            (dict(family="triangular_2d", l1=2, l2=2, J=0.0), 4, 0), (dict(family="kagome_2d", l1=1, l2=1, J=0.0), 3, 0), (dict(family="shastry_sutherland_2d", l1=1, l2=1, J=0.0, J_prime=0.0), 4, 0),
            (dict(family="kitaev_honeycomb", l1=2, l2=2, K=0.0), 8, 1), (dict(family="kitaev_heisenberg", l1=2, l2=2, **zero), 8, 1), (dict(family="jkgamma_j3", l1=2, l2=2, **zero), 8, 1),
        ):  # fmt: skip
            for whole in (False, True):
                g = tensor if whole else ref.uniaxial_g(1.7, 2.6, (1.0, 1.0, 1.0) if axis else (0.0, 0.0, 1.0))
                h = 0.6 * b @ g
                spec = SpinModelSpec(**given, B_cubic=tuple(b), mu_b=0.6, **({"metadata": {"g_tensor_override": tensor.tolist()}} if whole else G_TENSOR))
                text = spec.rendered_hamiltonian_formula()
                with self.subTest(given=given, whole_tensor=whole):
                    energy = run_experiment(spec, solver="mps" if spec.is_tj_lattice else "ed", chi_max=16, compute_gap=False)["observables"]["energy"]
                    self.assertAlmostEqual(energy, -0.5 * spins * np.linalg.norm(h), places=7)
                    if "g S_i" in text:
                        self.assertIn(shown_g[whole], text)
                        self.assertIn("0.6000 sum_i (+0.3000,-0.5000,+0.4000)", text.replace(", +", ",+").replace(", -", ",-"))
                    elif "sum_i S_i^y" in text:
                        for x, name in zip(h, "xyz"):
                            self.assertIn(f"{-x:+.4f} sum_i S_i^{name}", text)
                    else:
                        self.assertIn(f"- sum_i ({h[0]:+.4f},{h[1]:+.4f},{h[2]:+.4f}).S_i", text)
                    checklist = [i["resolved_value"] for i in spec.assumption_checklist() if "g-tensor" in i["parameter"]]
                    self.assertTrue(all(shown_g[whole].strip("[]").replace("=", " = ") in item for item in checklist), checklist)
        three_site = lambda **k: SpinModelSpec(family="tj_1d", l1=4, include_three_site=True, U_parent=8.0, **k).rendered_hamiltonian_formula()  # noqa: E731
        self.assertIn("scale=0.3000", three_site(three_site_scale=0.3))

    def test_a_whole_g_tensor_beside_its_components(self) -> None:
        """`metadata["g_tensor_override"]` replaces `g_ab` and `g_c`; nothing said so."""
        for family in ("triangular_2d", "kitaev_honeycomb", "tj_2d"):
            whole = dict(family=family, l1=2, l2=2, hz=0.3, metadata={"g_tensor_override": np.diag([1.0, 1.0, 2.0]).tolist()})
            both = SpinModelSpec(**whole, g_ab=1.7, g_c=2.6)
            self.assertIn("g_ab=1.7, g_c=2.6 are not used", " ".join(both._unused_input_notes))
            self.assertEqual(SpinModelSpec(**whole)._unused_input_notes, ())
            np.testing.assert_array_equal(both.moment_g_tensor(), np.diag([1.0, 1.0, 2.0]))
            np.testing.assert_array_equal(both.resolved_g_tensor(), np.diag([1.0, 1.0, 2.0]))

    def test_symmetries_that_a_geometry_or_site_fields_break(self) -> None:
        for given, expected in (  # definition: an inversion about the centre of a bond maps the chain onto itself
            (dict(n_sites=4), True), (dict(n_sites=5), False), (dict(n_sites=4, vacancy_sites=(0,)), False), (dict(n_sites=4, vacancy_sites=(0, 3)), True),
            (dict(n_sites=5, vacancy_sites=(4,)), True), (dict(n_sites=6, vacancy_sites=(0, 2)), False), (dict(n_sites=6, vacancy_sites=(0, 3)), False),
            (dict(n_sites=5, bc_x="periodic"), True), (dict(n_sites=4, bc_x="periodic", vacancy_sites=(0,)), False),
            (dict(n_sites=6, bc_x="periodic", vacancy_sites=(2, 3)), True), (dict(n_sites=7, bc_x="periodic", vacancy_sites=(0, 1, 3)), False),
        ):  # fmt: skip
            with self.subTest(given=given):
                self.assertIs(analyze_model(SpinModelSpec(family="spin1_haldane_chain", **given))["symmetries"]["bond_inversion_symmetric"], expected)
        honeycomb = dict(family="kitaev_heisenberg", l1=2, l2=2, K=-1.0, J=0.5)
        klein = lambda **k: analyze_model(SpinModelSpec(**honeycomb, **k))["symmetries"]["klein_duality"]  # noqa: E731
        self.assertIsNotNone(klein())
        self.assertIsNone(klein(hz=0.5))
        self.assertIsNone(klein(metadata={"local_fields": [[0.0, 0.0, 0.5]] * 8}))  # the same field, site by site


class TestObjectsAndSpecifications(unittest.TestCase):
    """`V42-11`, `V42-9`: a native model gives what its specification gives, or it is refused."""

    TRIANGLE = [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)]

    def test_g_factor_of_the_moments(self) -> None:
        """chi of a lattice without a given g was 4 times too small, once a given g of 1 counted as given."""
        from equipoise.ftlm import run_ftlm_thermodynamics
        from equipoise.jkgamma import JKGammaJ3Honeycomb
        from equipoise.plateaus import simulate_plateau_nmr_spectrum, solve_magnetization_plateaus
        from equipoise.tpq import run_tpq_thermodynamics

        temperature = 25.0
        cluster = ref.SpinCluster(3, [(i, j, j_ * np.eye(3)) for i, j, j_ in self.TRIANGLE])
        s_z = sum(cluster.spin(i, 2) for i in range(3))
        unit = ref.CHI_EMU * ref.kubo_susceptibility(cluster.eigh(), s_z, s_z, 1.0 / (ref.KB_MEV_PER_K * temperature)) / 3  # for g = 1
        first = None
        for given, g in ((None, 2.0), (1.0, 1.0), (2.0, 2.0), (2.6, 2.6)):  # definition: 2 if none is given
            factors = {} if given is None else dict(g_ab=given, g_c=given)
            tensor = {} if given is None else dict(g_tensor=given * np.eye(3))
            spec = SpinModelSpec(family="custom_spin_lattice", custom_bonds=self.TRIANGLE, **factors)
            for name, model in (
                ("specification", spec), ("graph from it", spec.to_spin_graph()), ("model from it", spec.to_frustrated_2d_model()),
                ("graph", CrystalSpinGraph(3, self.TRIANGLE, **tensor)), ("model", FrustratedSpin2DModel.from_bonds(3, [(i, j, 1.0, 1.0) for i, j, _ in self.TRIANGLE], **tensor)),
                ("model from a graph", CrystalSpinGraph(3, self.TRIANGLE, **tensor).to_frustrated_2d_model()),
                ("kagome", SpinModelSpec(family="kagome_2d", l1=1, l2=1, J=1.0, bc_x="open", bc_y="open", **factors).to_frustrated_2d_model()),
                ("kagome", FrustratedSpin2DModel("kagome_2d", l1=1, l2=1, J=1.0, bc_x="open", bc_y="open", **tensor)),
            ):  # fmt: skip
                with self.subTest(g=given, model=name):
                    chi = run_ftlm_thermodynamics(model, [temperature], method="exact_full").chi_kubo_tensor_emu_per_mol[0]
                    np.testing.assert_allclose(np.diag(chi) / (g**2 * unit), 1.0, rtol=1e-9)
                    # The same random states for every model: only the g factor makes a difference
                    tpq = run_tpq_thermodynamics(model, [temperature], n_samples=2, seed=5).chi_iso_emu_per_mol[0]
                    first = first or tpq / g**2
                    self.assertAlmostEqual(tpq / (g**2 * first), 1.0, delta=1e-9)
                    np.testing.assert_allclose((spec if name == "specification" else _coerce_spin_half_spec(model)).moment_g_tensor(), g * np.eye(3), atol=1e-14)
            # analytic: 1.5 J = g mu_B B at saturation of a triangle, the field g mu_B B of a classical spin, and
            # A g <S^z> at the nuclei, where the three sites have S^z = 1/2 together
            model = FrustratedSpin2DModel("kagome_2d", l1=1, l2=1, J=1.0, bc_x="open", bc_y="open", **tensor)
            mu_b = 5.7883818060e-2  # ref: CODATA 2018, meV/T
            self.assertAlmostEqual(solve_magnetization_plateaus(model).saturation_field_tesla * g * mu_b, 1.5, places=8)
            classical = CrystalSpinGraph(3, self.TRIANGLE, **tensor).to_classical_spin_lattice(field_tesla=[0, 0, 1])
            np.testing.assert_allclose(classical.uniform_field_meV / (g * mu_b), [[0.0, 0.0, 1.0]] * 3, atol=1e-8)
            lines = simulate_plateau_nmr_spectrum(model, target_m_over_msat=(1, 3), pinning_field=0.2, hyperfine_T_per_muB=-10.0)["sublattice_internal_fields"]
            self.assertAlmostEqual(sum(x["multiplicity"] * x["b_int_z_T"] for x in lines) / (-10.0 * g * 0.5), 1.0, places=8)
            honeycomb = JKGammaJ3Honeycomb(l1=2, l2=2, J=1.0, K=0.4, **tensor)
            np.testing.assert_allclose(_coerce_spin_half_spec(honeycomb).moment_g_tensor(), g * np.eye(3), atol=1e-14)

    def test_unit_and_moments_go_with_the_object(self) -> None:
        """The energy unit, the g tensor of the moments and the Van Vleck part, as the downfolding writes them, were lost on the way to the object."""
        from equipoise.ftlm import run_ftlm_thermodynamics
        from equipoise.purification import run_purification_thermodynamics
        from equipoise.tpq import run_fermion_ftlm_thermodynamics

        temperature, kelvin = 9.0, ref.KB_MEV_PER_K
        beta = 1.0 / (kelvin * temperature)
        g, van_vleck = np.array([[2.1, 0.3, 0.0], [0.1, 1.8, -0.2], [0.0, 0.4, 2.5]]), np.diag([1e-3, 2e-3, 3e-3])
        notes = {"energy_unit": "K", "operator_dictionary": {"g_tensor": g.tolist(), "van_vleck_chi_emu_per_mol": van_vleck.tolist()}}
        ring, field = [(0, 1, 7.0), (1, 2, 5.0), (2, 3, 7.0), (3, 0, 4.0)], np.array([1.0, -2.0, 3.0])
        cluster = ref.SpinCluster(4, [(i, j, kelvin * j_ * np.eye(3)) for i, j, j_ in ring], kelvin * field)
        moments = [sum(g[a, b] * cluster.spin(i, b) for i in range(4) for b in range(3)) for a in range(3)]
        chi = van_vleck + ref.CHI_EMU * np.array([[ref.kubo_susceptibility(cluster.eigh(), a, b, beta) / 4 for b in moments] for a in moments])
        spec = SpinModelSpec(family="custom_spin_lattice", custom_bonds=ring, B_cubic=tuple(field), metadata=notes)
        graph, model = spec.to_spin_graph(), spec.to_frustrated_2d_model()
        for name, x in (("specification", spec), ("graph", graph), ("graph, back", graph.to_spec()), ("model", model), ("model, back", model.to_spec()), ("model of the graph", graph.to_frustrated_2d_model())):
            with self.subTest(model=name):
                found = run_ftlm_thermodynamics(x, [temperature], method="exact_full")
                self.assertAlmostEqual(4 * found.internal_energy_per_site_meV[0], ref.thermal_scalars(cluster.eigh()[0], beta)["U"], places=10)
                np.testing.assert_allclose(found.chi_kubo_tensor_emu_per_mol[0], chi, atol=1e-10 * np.max(chi))
                if name in ("specification", "graph, back"):  # purification takes no graph
                    np.testing.assert_allclose(run_purification_thermodynamics(x, [temperature], chi_max=16).chi_kubo_tensor_emu_per_mol[0], chi, atol=2e-4 * np.max(chi))

        along_z = {"energy_unit": "K", "operator_dictionary": {"g_tensor": np.diag([2.0, 2.0, 2.5]).tolist()}}
        chain, square = {(0, 1): 1.0, (1, 2): 1.0}, {(0, 1): 1.0, (2, 3): 1.0, (0, 2): 0.6, (1, 3): 0.6}  # hoppings in units of 10 K
        for way, given, hops in (
            ("to_fermionic_model", dict(family="hubbard_1d", n_sites=3, bc_x="open", t=10.0), chain),
            ("to_multilayer_hubbard_model", dict(family="bilayer_hubbard", l1=2, l2=1, t=10.0, t_perp=6.0, bc_x="open"), square),
            ("to_fermion_graph", dict(family="custom_fermion_lattice", custom_hoppings=[(0, 1, 10.0), (1, 2, 10.0)]), chain),
        ):
            n = 1 + max(max(b) for b in hops)
            terms = [(4.0, ref.number(2 * i) + ref.number(2 * i + 1)) for i in range(n)]
            terms += [x for (i, j), amplitude in hops.items() for up in (0, 1) for x in ref.hop(2 * i + up, 2 * j + up, -amplitude)]
            fock = ref.FockModel(2 * n, terms, lambda b: sum(b) == 2)
            e, v = fock.eigh()
            s_z = total_spin(fock, [(2 * i, 2 * i + 1) for i in range(n)])[2]
            spec = SpinModelSpec(**given, U=40.0, n_elec=2, metadata=along_z)
            native = getattr(spec, way)()
            for name, x in (("specification", spec), ("object", native), *([("back", native.to_spec())] if hasattr(native, "to_spec") else [])):
                with self.subTest(family=given["family"], model=name):
                    found = run_fermion_ftlm_thermodynamics(x, [temperature])
                    self.assertAlmostEqual(n * found.internal_energy_per_orbital_meV[0], 10 * kelvin * ref.thermal_scalars(e, 10 * kelvin * beta)["U"], places=10)
                    want = ref.CHI_EMU * 2.5**2 * ref.kubo_susceptibility((10 * kelvin * e, v), s_z, s_z, beta) / n
                    self.assertAlmostEqual(found.chi_spin_zz_emu_per_mol_orb[0] / want, 1.0, places=9)

    def test_which_g_tensor_the_moments_have(self) -> None:
        """All combinations of the ways to give one: the moments of the object and of its specification are those of the input, and so is the field term."""
        from equipoise.units import noted_g_tensors

        rng, n, field = np.random.default_rng(64), 4, np.array([1.0, 2.0, 3.0])
        override, one, for_moments = 2.0 * np.eye(3) + 0.3 * rng.normal(size=(3, 3, 3))
        each, moments_of_each = 2.0 * np.eye(3) + 0.3 * rng.normal(size=(2, n, 3, 3))
        factors, bonds = np.diag([1.8, 1.8, 2.4]), [(2, 0, 1.0), (0, 3, 2.0), (3, 1, 3.0)]  # a chain that is not numbered along it
        ways = 0
        for given, by_hand, single, sites, special, reorder in itertools.product((0, 1), (0, 1), (0, 1), (0, 1), (None, for_moments, moments_of_each), (False, True)):
            dictionary = {**({"g_tensor": one.tolist()} if single else {}), **({"site_g_tensors": each.tolist()} if sites else {})}
            meta = {**({"g_tensor_override": override.tolist()} if by_hand else {}), **({"operator_dictionary": dictionary} if dictionary else {})}
            meta.update({} if special is None else {"moment_g_tensor": special.tolist()})
            # definition: the entry for the moments, the override, the dictionary (one tensor, then those of the sites), g_ab and g_c, 2
            want = special if special is not None else override if by_hand else one if single else each if sites else factors if given else 2.0 * np.eye(3)
            on_field = field @ (override if by_hand else factors if given else np.eye(3))
            spec = SpinModelSpec(family="custom_spin_lattice", custom_bonds=bonds, B_cubic=tuple(field), optimize_1d_ordering=reorder, metadata=meta, **(dict(g_ab=1.8, g_c=2.4) if given else {}))
            graph = spec.to_spin_graph()
            back = graph.to_spec()
            with self.subTest(factors=given, override=by_hand, one=single, sites=sites, special=np.shape(special), reorder=reorder):
                for x in (graph.spec_metadata, back.metadata, back.to_spin_graph().to_spec().metadata):
                    found = noted_g_tensors(x)
                    found = graph.moment_g_tensor() if found is None else found
                    np.testing.assert_allclose(np.broadcast_to(found, (n, 3, 3)), np.broadcast_to(want, (n, 3, 3))[graph.mps_to_orig], atol=1e-14)
                for x in (spec, back):
                    np.testing.assert_allclose(np.asarray(x.resolved_b_cubic()) @ x.resolved_g_tensor(), on_field, atol=1e-12)
            ways += 1
        self.assertEqual(ways, 96)

    def test_fields_of_single_sites_and_labels(self) -> None:
        """The fields of the sites, along any axis, and the labels for the pinning field were lost on the way to the object or back."""
        from equipoise.ftlm import run_ftlm_thermodynamics
        from equipoise.plateaus import solve_magnetization_plateaus
        from equipoise.sectors import SectorConservationError

        b, g = np.array([0.2, -0.3, 0.4]), np.diag([1.7, 1.7, 2.6])
        ring = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 0.6)]
        opened, beta = dict(bc_x="open", bc_y="open"), 1.0 / (ref.KB_MEV_PER_K * 8.0)
        for axes in ("z", "xyz"):
            fields = np.random.default_rng(64).uniform(-0.4, 0.4, (4, 3)) * [a in axes for a in "xyz"]
            for name, k in (
                ("triangular", dict(family="triangular_2d", l1=2, l2=2, J=1.0, **opened)),
                ("Shastry-Sutherland", dict(family="shastry_sutherland_2d", l1=1, l2=1, J=1.0, J_prime=0.4, **opened)),
                ("list", dict(family="custom_spin_lattice", custom_bonds=ring, metadata={"three_color_labels": [0, 2, 1, 2]})),
            ):
                k = {**k, "metadata": {**k.get("metadata", {}), "local_fields": fields.tolist()}}
                spec = SpinModelSpec(**k, B_cubic=tuple(b), g_ab=1.7, g_c=2.6, pinning_field=0.3, pinning_sublattice=2)
                if name == "list" and axes == "xyz":
                    with self.assertRaisesRegex(ValueError, "local_fields along x or y"):
                        spec.to_frustrated_2d_model()
                objects = [("graph", spec.to_spin_graph())] if name == "list" else []
                objects += [("model", spec.to_frustrated_2d_model())] if name != "list" or axes == "z" else []
                model = objects[-1][1]
                # The bonds are those of the model; its sublattices are the labels given above or its own colours
                labels, bonds = np.asarray([0, 2, 1, 2]), [(i, j, j_ * np.eye(3)) for i, j, j_ in ring]
                if name != "list":
                    labels, bonds = model.three_color_labels, [(x.u, x.v, np.diag([x.j_xy, x.j_xy, x.j_z])) for x in model.bonds]
                total = fields + b @ g + 0.3 * np.outer(labels == 2, [0.0, 0.0, 1.0])
                cluster = ref.SpinCluster(4, bonds, total)
                e = cluster.eigh()[0]
                lost = cluster.hamiltonian() + sum(f[a] * cluster.spin(i, a) for i, f in enumerate(fields) for a in range(3))
                self.assertGreater(np.max(np.abs(np.linalg.eigvalsh(lost) - e)), 0.05)  # without the fields of the sites
                for kind, native in [("specification", spec), *objects]:
                    with self.subTest(model=name, axes=axes, kind=kind):
                        table = build_pauli_hamiltonian(spec if native is spec else _coerce_spin_half_spec(native))[0]
                        np.testing.assert_allclose(np.linalg.eigvalsh(dense(table)), e, atol=1e-10)
                        if hasattr(native, "hamiltonian_pauli_table"):
                            np.testing.assert_allclose(np.linalg.eigvalsh(dense(native.hamiltonian_pauli_table())), e, atol=1e-10)
                        u = run_ftlm_thermodynamics(native, [8.0], method="exact_full").internal_energy_per_site_meV[0]
                        self.assertAlmostEqual(4 * u, ref.thermal_scalars(e, beta)["U"], delta=1e-9)

        # A field on a removed site acts on nothing: along x it does not break the conservation of S^z
        gone = {"local_fields": [[0.5 * (i == 1), 0.0, 0.3 * (i == 1)] for i in range(4)]}
        for k in (dict(family="triangular_2d", l1=2, l2=2, J=1.0, **opened), dict(family="custom_spin_lattice", custom_bonds=ring)):
            spec, want = SpinModelSpec(**k, vacancy_sites=(1,), metadata=gone), SpinModelSpec(**k, vacancy_sites=(1,))
            for native in (spec, spec.to_frustrated_2d_model()):
                with self.subTest(family=k["family"], kind=type(native).__name__):
                    self.assertAlmostEqual(solve_magnetization_plateaus(native).saturation_field_tesla, solve_magnetization_plateaus(want).saturation_field_tesla, places=9)
            for way in (lambda x: x, lambda x: x.to_frustrated_2d_model()):  # on a site that is there it does
                with self.assertRaisesRegex((ValueError, SectorConservationError), "local_fields"):
                    solve_magnetization_plateaus(way(SpinModelSpec(**k, metadata=gone)))

    def test_tj_model_without_a_place_for_dm(self) -> None:
        """`spec.to_tj_model()` lost `Dm` without a word: -2.1436 instead of -2.4134 for the square."""
        from equipoise.tj_model import compute_tj_dynamical_response, compute_tj_pair_binding, run_tj_thermodynamics

        q, w = [[0.4, 0.3], [1.1, 0.2]], np.linspace(0.1, 4.0, 5)
        calls = [
            lambda m: m.exact_sector_ed(), lambda m: m.run_dmrg(chi_max=8, n_sweeps=1), lambda m: m.to_spec(),
            lambda m: m.to_extracted_purification_hamiltonian(), lambda m: compute_tj_pair_binding(m),
            lambda m: run_tj_thermodynamics(m, [20.0]), lambda m: compute_tj_dynamical_response(m, q, w),
        ]  # fmt: skip
        square, hops = dict(family="tj_lattice", l1=2, l2=2, J=0.4), [(0, 1, 1.0), (1, 2, 0.8)]
        for given in (dict(square, Dm=(0.1, 0.2, 0.5)), dict(square, vacancy_sites=(1,), Dm=(0.1, 0.2, 0.5)), dict(family="tj_lattice", n_sites=3, custom_hoppings=hops, U_parent=8.0, Dm=(0.1, 0.2, 0.5))):
            model = SpinModelSpec(**given).to_tj_model()
            for m in (model, model.permuted_sites([1, 0, *range(2, model.n_sites)])):
                for k, call in enumerate(calls):
                    with self.subTest(given=given, call=k), self.assertRaisesRegex(ValueError, r"Dm = \(0.1, 0.2, 0.5\) is not supported"):
                        call(m)
        # A zero vector, or hoppings without an exchange on which it could act
        for given in (dict(square, Dm=(0.0, 0.0, 0.0)), dict(family="tj_lattice", n_sites=3, custom_hoppings=hops, Dm=(0.1, 0.2, 0.5))):
            model = SpinModelSpec(**given).to_tj_model()
            for call in calls[:1] + calls[2:4]:
                call(model)

    def test_ways_there_and_back(self) -> None:
        """A model made from a specification gives a specification with the same energy and without inputs that nobody gave."""
        hops, positions = [(0, 1, 1.0), (1, 2, 0.8), (0, 2, 0.6)], [[0.0, 0.0], [1.0, 0.0], [0.4, 0.9]]
        lists = dict(n_sites=3, custom_hoppings=hops, site_positions=positions, n_up=1, n_down=1)
        for given in (
            dict(family="tj_lattice", **lists, U_parent=8.0), dict(family="tj_lattice", **lists, custom_bonds=[(0, 1, 0.3)], include_three_site=True, U_parent=8.0),
            dict(family="tj_lattice", l1=2, l2=2, U=8.0, hz=0.3), dict(family="tj_lattice", l1=2, l2=2, J=0.4, vacancy_sites=(1,), impurity_site=0, V_imp=0.5),
            dict(family="tj_lattice", l1=2, l2=1, n_layers=2, t_perp=0.6, V_perp=0.2, metadata={"layer_fields": [0.3, -0.2]}), dict(family="tj_lattice", l1=3, l2=2, J=0.3, V_intra=0.2, alpha_nn=0.5),
            dict(family="custom_fermion_lattice", **lists, U=3.0), dict(family="custom_fermion_lattice", **lists, metadata={"U_onsite": [3.0, 2.0, 1.0], "onsite_potentials": [0.1, 0.2, -0.3]}),
            dict(family="custom_fermion_lattice", n_sites=3, custom_hoppings=hops, n_elec=2, metadata={"spinful": False}, cluster_preset="my triangle"),
            dict(family="triangular_2d", cluster_preset="bernu_12", J=1.0, J_prime=0.2), dict(family="custom_spin_lattice", custom_bonds=hops, site_positions=positions, hz=0.3, g_c=2.2),
        ):  # fmt: skip
            with self.subTest(given=given), warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                spec = SpinModelSpec(**given)
                way = spec.to_tj_model if spec.is_tj_lattice else spec.to_fermion_graph if spec.is_custom_fermion_lattice else spec.to_frustrated_2d_model
                back = way().to_spec()
                np.testing.assert_allclose(TestCopies.numbers(back), TestCopies.numbers(spec), rtol=0, atol=1e-9)
        with warnings.catch_warnings():  # `U_parent` has nothing to do in this model: its specification does not hold it
            warnings.simplefilter("ignore", UserWarning)
            model = SpinModelSpec(family="tj_lattice", **lists, custom_bonds=[(0, 1, 0.3)], U_parent=8.0).to_tj_model()
        self.assertEqual(model.to_spec()._unused_input_notes, ())
        for given, exchange in ({}, 0.5), (dict(J=0.3), 0.3):  # analytic: 4 t^2 / U, unless the object was made with a J
            self.assertEqual(TJLatticeModel(lx=2, ly=1, **given).to_spec().with_param("U", 8.0).to_tj_model().J, exchange)
        spec = SpinModelSpec(family="custom_spin_lattice", custom_bonds=hops, sublattice_labels=[0, 1, 1], metadata={"three_color_labels": [2, 0, 1]})
        for back in (spec.to_frustrated_2d_model().to_spec(), spec.to_spin_graph().to_spec()):
            self.assertEqual((list(back.sublattice_labels), list(back.metadata["three_color_labels"])), ([0, 1, 1], [2, 0, 1]))

    def test_number_of_layers_and_sizes(self) -> None:
        """`trilayer_hubbard` was the model with two layers, and `n_layers` beside such a name was not used."""
        for name, layers in (("bilayer_tj", 2), ("trilayer_tj", 3), ("bilayer_hubbard", 2), ("trilayer_hubbard", 3), ("bilayer_hubbard_2d", 2), ("trilayer_hubbard_2d", 3)):
            for given in ({}, {"n_layers": layers}):
                self.assertEqual(SpinModelSpec(family=name, l1=2, l2=1, **given).resolved_n_sites(), 2 * layers)  # ref: the names
            with self.assertRaisesRegex(ValueError, f"has {layers} layers, but n_layers={5 - layers} is given"):
                SpinModelSpec(family=name, l1=2, l2=1, n_layers=5 - layers)
        # `hubbard_2leg` was a ladder with three legs, the default of `l2`
        for given, sizes in ({}, [3, 2]), ({"l1": 4}, [4, 2]), ({"l1": 4, "l2": None}, [4, 2]), ({"l1": 2, "l2": 4}, [2, 4]):
            for made in (SpinModelSpec(family="hubbard_2leg", **given), SpinModelSpec.from_dict({"model": "hubbard_2leg", **given})):
                self.assertEqual([[made.l1, made.l2]] + [[c.l1, c.l2] for c in (SpinModelSpec.from_dict(saved(made)), dataclasses.replace(made, U=3.0))], [sizes] * 3)
                self.assertIn("l2", made._effective_explicit_keys())  # the name gives it
        self.assertEqual(dataclasses.replace(SpinModelSpec(family="hubbard_2d", l1=4), family="hubbard_2leg").l2, 2)
        for lattice in ("tj", "hubbard"):
            two, three = (SpinModelSpec(family=f"{name}_{lattice}", l1=2, l2=1) for name in ("bilayer", "trilayer"))
            self.assertEqual((dataclasses.replace(two, family=f"trilayer_{lattice}"), dataclasses.replace(three, family=f"bilayer_{lattice}")), (three, two))
        for call in (lambda: SpinModelSpec(family="hubbard_2leg", l1=4, l2=3), lambda: dataclasses.replace(SpinModelSpec(family="hubbard_2d", l1=4, l2=3), family="hubbard_2leg")):
            with self.assertRaisesRegex(ValueError, "has two legs, but l1=4 and l2=3 are given"):
                call()
        hops = [(0, 1, 1.0), (1, 2, 1.0)]
        for given, lengths in (
            (dict(family="heisenberg_xyz_chain", n_sites=4), [4]), (dict(family="custom_spin_lattice", custom_bonds=hops), [3]), (dict(family="custom_fermion_lattice", custom_hoppings=hops), [3]),
            (dict(family="tj_lattice", custom_hoppings=hops), [3, 1, 1]), (dict(family="tj_lattice", l1=2, l2=1, l3=2), [2, 1, 2]), (dict(family="hubbard_2d", l1=2, l2=2), [2, 2]),
            (dict(family="multilayer_hubbard_2d", l1=2, l2=1, n_elec=1), [2, 1, 2]), (dict(family="triangular_2d", cluster_preset="bernu_12"), [12]), (dict(family="shastry_sutherland_2d", l1=1, l2=2), [1, 2]),
        ):  # fmt: skip
            with self.subTest(given=given):  # it was l1 = l2 = 3, the defaults, for the lists and the tilted cluster
                run = run_experiment(SpinModelSpec(**given), solver="ed", compute_gap=False)
                self.assertEqual(run["certificate"]["finite_size_constraints"]["dimensions"], lengths)
        self.assertEqual(SpinModelSpec(family="hyperhoneycomb_3d", l1=2, l2=2, l3=3)._resolved_dims(), [2, 2, 3])
        text = [i["resolved_value"] for i in SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4).assumption_checklist() if "boundary" in i["parameter"]]
        self.assertTrue(text[0].startswith("P = 4 spins, bc"), text)


class TestAntisymmetricExchangeOfTheTJModel(unittest.TestCase):
    """`V42-10`: `Dm.(S_i x S_j)` on more than two sites, where its sign follows the direction of each bond."""

    D = np.array([0.7, -1.1, 0.4])
    FIELD = np.array([0.5, 0.3, -0.4])  # -FIELD.S: without a field in a general direction the signs of the components of D cannot be seen

    def energy(self, **k):
        spec = SpinModelSpec(family="tj_lattice", Dm=tuple(self.D), B_cubic=tuple(self.FIELD), **k)
        return run_experiment(spec, solver="ed", compute_gap=False)["observables"]["energy"]

    def reference(self, hops, exchange, bonds, electrons, d=None, layers=None):
        """`bonds`: ordered pairs `(i, j)`; a pair that occurs twice counts twice."""
        n = 1 + max(max(b) for b in hops)
        dm = {b: bonds.count(b) * (self.D if d is None else np.asarray(d)) for b in bonds}
        field = np.array([self.FIELD + [0.0, 0.0, 0.0 if layers is None else layers[i % 2]] for i in range(n)])
        terms = ElectronsWithoutDoubleOccupancy(n, hops, exchange, {}, np.zeros(n), field, dm=dm).terms()
        keep = lambda b: sum(b) == electrons and all(b[i] + b[i + 1] < 2 for i in range(0, len(b), 2))  # noqa: E731
        return np.linalg.eigvalsh(ref.FockModel(2 * n, terms, keep).hamiltonian())[0]

    def cases(self):
        ring, square = [(0, 1), (1, 2), (2, 0)], [(0, 2), (1, 3), (0, 1), (2, 3)]
        j3 = {(0, 1): 0.6, (1, 2): 0.6, (2, 0): 0.6}
        same = lambda bonds, v: dict.fromkeys(bonds, v)  # noqa: E731
        uneven = {(1, 0): 0.6, (1, 2): 0.5, (2, 0): 0.4}
        listed = [dict(u=u, v=v, J=j) for (u, v), j in uneven.items()]
        # name, input, hoppings, exchange, directed bonds of D, electrons
        yield "closed along x", dict(l1=3, l2=1, bc_x="periodic", J=0.6), same(ring, 1.0), j3, ring, 3
        yield "closed along y", dict(l1=1, l2=3, bc_x="open", bc_y="periodic", J=0.6), same(ring, 1.0), j3, ring, 3
        yield "layers", dict(l1=2, l2=1, n_layers=2, bc_x="open", J=0.6, t_perp=0.7, J_perp=0.3), {**same(square[:2], 1.0), **same(square[2:], 0.7)}, {**same(square[:2], 0.6), **same(square[2:], 0.3)}, square, 3
        # sites 0 ... 3 of the square without 0: 1 -> 3 along x and 2 -> 3 along y are 0 -> 2 and 1 -> 2
        yield "vacancy", dict(l1=2, l2=2, bc_x="open", bc_y="open", J=0.6, vacancy_sites=(0,)), same([(0, 2), (1, 2)], 1.0), same([(0, 2), (1, 2)], 0.6), [(0, 2), (1, 2)], 3
        yield "J' without D", dict(l1=3, l2=1, bc_x="open", J=0.6, J_prime=0.5), same(ring[:2], 1.0), {(0, 1): 0.6, (1, 2): 0.6, (0, 2): 0.5}, ring[:2], 3
        # The entries of the exchange give the direction, not those of the hoppings
        hops = dict(n_sites=3, custom_hoppings=[(*b, 1.0) for b in ring])
        yield "list", dict(**hops, custom_bonds=listed), same(ring, 1.0), uneven, list(uneven), 3
        yield "list, exchange of zero", dict(**hops, custom_bonds=[(0, 1, 0.0), (2, 1, 0.0), (2, 0, 0.0)]), same(ring, 1.0), {}, [(0, 1), (2, 1), (2, 0)], 3
        yield "list, bonds twice", dict(**hops, custom_bonds=[(0, 1, 0.2), (0, 1, 0.3), (1, 2, 0.4), (2, 1, 0.1), (2, 0, 0.4)]), same(ring, 1.0), {(0, 1): 0.5, (1, 2): 0.5, (2, 0): 0.4}, [(0, 1), (0, 1), (2, 0)], 3
        yield "list, U_parent", dict(n_sites=3, custom_hoppings=[(0, 1, 1.0), (2, 1, 0.8), (2, 0, 1.0)], U_parent=8.0), {(0, 1): 1.0, (1, 2): 0.8, (2, 0): 1.0}, {(0, 1): 0.5, (1, 2): 0.32, (2, 0): 0.5}, [(0, 1), (2, 1), (2, 0)], 3
        # A hopping of zero gives no exchange (4 t^2 / U_parent), and so no D on that bond
        idle = dict(n_sites=4, custom_hoppings=[(0, 1, 1.0), (2, 1, 0.8), (2, 0, 1.0), (2, 3, 0.0)], U_parent=8.0)
        yield "list, U_parent, hopping of zero", idle, {(0, 1): 1.0, (1, 2): 0.8, (2, 0): 1.0, (2, 3): 0.0}, {(0, 1): 0.5, (1, 2): 0.32, (2, 0): 0.5}, [(0, 1), (2, 1), (2, 0)], 4
        # analytic: J = 4 t^2 / U_parent of the bonds that are left
        yield "list, U_parent, vacancy", dict(n_sites=4, custom_hoppings=[(3, 1, 1.0), (1, 2, 0.8), (2, 3, 1.0), (0, 3, 1.0)], U_parent=8.0, vacancy_sites=(0,)), {(2, 0): 1.0, (0, 1): 0.8, (1, 2): 1.0}, {(2, 0): 0.5, (0, 1): 0.32, (1, 2): 0.5}, [(2, 0), (0, 1), (1, 2)], 3

    def test_energies(self) -> None:
        for name, given, hops, exchange, bonds, electrons in self.cases():
            with self.subTest(model=name):
                self.assertAlmostEqual(self.energy(n_elec=electrons, **given), self.reference(hops, exchange, bonds, electrons), delta=1e-10)

    def test_what_the_energies_can_see(self) -> None:
        """Negative control of the cases: another direction of one bond or another sign of one component is another energy."""
        for name, _, hops, exchange, bonds, electrons in self.cases():
            right = self.reference(hops, exchange, bonds, electrons)
            turned = [self.reference(hops, exchange, [*bonds[:k], bonds[k][::-1], *bonds[k + 1 :]], electrons) for k in range(len(bonds))]
            flipped = [self.reference(hops, exchange, bonds, electrons, d=self.D * s) for s in 1.0 - 2.0 * np.eye(3)]
            with self.subTest(model=name):
                self.assertGreater(max(abs(e - right) for e in turned), 0.03)
                self.assertGreater(min(abs(e - right) for e in flipped), 1e-3)

    def test_overall_sign(self) -> None:
        """All bonds turned at once give the same energy, unless the two layers are in different fields."""
        square, layers = [(0, 2), (1, 3), (0, 1), (2, 3)], (0.6, -0.9)
        hops, exchange = ({**dict.fromkeys(square[:2], a), **dict.fromkeys(square[2:], b)} for a, b in ((1.0, 0.7), (0.6, 0.3)))
        found = self.energy(l1=2, l2=1, n_layers=2, bc_x="open", J=0.6, t_perp=0.7, J_perp=0.3, n_elec=3, metadata={"layer_fields": list(layers)})
        right, reversed_ = (self.reference(hops, exchange, square, 3, d=sign * self.D, layers=layers) for sign in (1.0, -1.0))
        self.assertAlmostEqual(found, right, delta=1e-10)
        self.assertGreater(abs(reversed_ - right), 0.1)


if __name__ == "__main__":
    unittest.main()
