"""Regression tests for the WP64 findings (`V42-1`-`V42-5`, `V42-7`-`V42-9`): symmetry reports and unused inputs."""

from __future__ import annotations

import dataclasses
import math
import os
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402
from test_wp59_audit_regressions import NO_COUPLING, SMALL  # noqa: E402

from equipoise import FermionGraphModel, SpinModelSpec, TJLatticeModel, analyze_model, run_experiment  # noqa: E402
from equipoise.lab import PauliSumTable, estimate_resources, pauli_commutator_table  # noqa: E402
from equipoise.symmetry import SymmetryReducedSolver, discover_symmetries  # noqa: E402

ALL_AXES = ["x", "y", "z"]
G_ONE = {"mu_b": 1.0, "g_ab": 1.0, "g_c": 1.0}


def symmetries(**kwargs):
    return analyze_model(SpinModelSpec(**kwargs))["symmetries"]


def statement(s):
    return s["su2_spin_rotation_conserved"], s["u1_conserved_spin_axes"], s["time_reversal_invariant"]


class TestLargeModels(unittest.TestCase):
    def test_toric_code_beyond_1024_qubits(self) -> None:
        """`2.0 ** P` overflowed while the text for exact diagonalization was written, whatever the solver."""
        spec = SpinModelSpec(family="toric_code_2d", l1=16, l2=33)
        obs = run_experiment(spec, solver="stabilizer")["observables"]
        self.assertEqual(obs["energy"], -2.0 * 16 * 33)  # analytic: every star and plaquette operator equals +1
        self.assertEqual(obs["topological_ground_state_degeneracy"], 4)
        res = estimate_resources(SpinModelSpec(family="heisenberg_xyz_chain", n_sites=1100, J=1.0), solver="ed")
        self.assertFalse(res["eligible"])

    def test_stabilizer_refusal_names_the_reason(self) -> None:
        """A toric code with a vacancy has no anticommuting terms: the reason for the refusal is another one."""
        base = {"family": "toric_code_2d", "l1": 2, "l2": 2}
        for extra, words in (({"vacancy_sites": (2,)}, "without vacancies"), ({"B_cubic": (0.0, 0.0, 0.3)}, "anticommuting")):
            with self.subTest(**extra):
                found = analyze_model(SpinModelSpec(**base, **extra))["solver_eligibility"]["stabilizer"]
                self.assertFalse(found["eligible"])
                self.assertIn(words, found["reason"])
                self.assertNotIn(" 0 anticommuting", found["reason"])

    def test_answers_do_not_depend_on_the_size(self) -> None:
        for name, family, small, large, want in (
            ("Kitaev", "kitaev_honeycomb", {"l1": 3, "l2": 3}, {"l1": 12, "l2": 12}, (False, [], True)),
            ("Heisenberg", "kitaev_heisenberg", {"l1": 3, "l2": 3}, {"l1": 12, "l2": 12}, (True, ALL_AXES, True)),
            ("XXZ", "heisenberg_xyz_chain", {"n_sites": 8}, {"n_sites": 270}, (False, ["z"], True)),
            ("Kondo", "kondo_lattice_1d", {"n_sites": 4}, {"n_sites": 90}, (True, ALL_AXES, True)),
        ):
            coupling = {
                "Kitaev": {"K": 1.0},
                "Heisenberg": {"K": 0.0, "J": 1.0},
                "XXZ": {"Jx": 1.0, "Jy": 1.0, "Jz": 0.6},
                "Kondo": {"t": 1.0, "J_K": 1.2, "n_elec": 2},
            }[name]
            for size in (small, large):
                with self.subTest(model=name, **size):
                    self.assertEqual(statement(symmetries(family=family, **size, **coupling)), want)


class TestFluxReport(unittest.TestCase):
    def test_large_honeycomb(self) -> None:
        for size in (4, 17):
            base = {"family": "kitaev_honeycomb", "l1": size, "l2": size, "K": 1.0, "bc_x": "periodic", "bc_y": "periodic"}
            with self.subTest(size=size):
                self.assertTrue(symmetries(**base)["plaquette_flux_conserved"])
                s = symmetries(**base, B_cubic=(0.0, 0.0, 0.3), **G_ONE)
                self.assertFalse(s["plaquette_flux_conserved"])
                # analytic: 4 of the 6 sites anticommute with h S^z, |[H, W]| = 2 (h / 2) sqrt(4)
                self.assertAlmostEqual(s["max_flux_commutator_hs_norm"], 2 * 0.3, places=9)
                self.assertEqual({t[1:7] for t in s["sample_flux_breaking_commutator_terms"]}, {"0.3000"})

    def test_hyperhoneycomb_loops(self) -> None:
        from equipoise.lab import _hyperhoneycomb_loop_bits

        base = {"family": "hyperhoneycomb_3d", "l1": 3, "l2": 3, "l3": 3, "K": 1.0}
        for extra in ({}, {"kappa": 0.2}, {"vacancy_sites": (3, 40)}):
            with self.subTest(**extra):
                self.assertTrue(symmetries(**base, **extra)["plaquette_flux_conserved"])
        x_rows, z_rows = _hyperhoneycomb_loop_bits(SpinModelSpec(**base))
        self.assertEqual(set((x_rows | z_rows).sum(axis=1).tolist()), {10})  # ten sites on every loop
        fields = np.zeros((108, 3))
        fields[17, 2] = 0.4
        s = symmetries(**base, metadata={"local_fields": fields.tolist()})
        self.assertFalse(s["plaquette_flux_conserved"])
        self.assertAlmostEqual(s["max_flux_commutator_hs_norm"], 0.4, places=9)  # analytic: 2 (h / 2)

    def test_norms_agree_with_the_commutator_table(self) -> None:
        from equipoise.lab import _single_pauli_commutator_norms

        rng = np.random.default_rng(64)
        letters = rng.integers(0, 4, (12, 5)).astype(np.uint8)
        h = PauliSumTable(5, letters & 1, letters >> 1, np.zeros(12, np.uint8), rng.normal(size=12))
        h = PauliSumTable(5, np.vstack([h.x_bits, h.x_bits[:2]]), np.vstack([h.z_bits, h.z_bits[:2]]), np.zeros(14, np.uint8), np.append(h.weights, [0.7, -0.4]))
        loops = rng.integers(0, 4, (9, 5)).astype(np.uint8)
        want = [pauli_commutator_table(h, PauliSumTable(5, w[None] & 1, w[None] >> 1, np.zeros(1, np.uint8), np.ones(1)))[1] for w in loops]
        self.assertGreater(max(want), 0.1)
        np.testing.assert_allclose(_single_pauli_commutator_norms(h, loops & 1, loops >> 1), want, atol=1e-12)


class TestMultilayerHubbard(unittest.TestCase):
    def test_su2_of_all_geometries(self) -> None:
        for l1, l2, n_layers in ((2, 1, 2), (2, 2, 2), (2, 1, 3)):
            base = {"family": "multilayer_hubbard", "l1": l1, "l2": l2, "n_layers": n_layers, "t": 1.0, "U": 4.0, "n_up": 2, "n_down": 1}
            with self.subTest(l1=l1, l2=l2, n_layers=n_layers):
                self.assertEqual(statement(symmetries(**base)), (True, ALL_AXES, True))
                self.assertEqual(statement(symmetries(**base, hz=0.3)), (False, ["z"], False))


class TestMissingAxes(unittest.TestCase):
    def test_tj_model(self) -> None:
        base = {"family": "tj_lattice", "l1": 4, "l2": 1, "t": 1.0, "J": 0.4, "n_up": 1, "n_down": 1, **G_ONE}
        for k, axis in enumerate("xyz"):
            along = tuple(0.3 * (i == k) for i in range(3))
            other = tuple(0.3 * (i == (k + 1) % 3) for i in range(3))
            with self.subTest(axis=axis):
                self.assertEqual(statement(symmetries(**base, B_cubic=along)), (False, [axis], False))
                self.assertEqual(statement(symmetries(**base, Dm=along)), (False, [axis], True))
                self.assertEqual(statement(symmetries(**base, Dm=along, B_cubic=along)), (False, [axis], False))
                self.assertEqual(statement(symmetries(**base, Dm=along, B_cubic=other)), (False, [], False))

    def test_spin1_chain(self) -> None:
        s1 = ref.spin_matrices(2)
        n = 4
        op = [[np.kron(np.kron(np.eye(3**i), m), np.eye(3 ** (n - 1 - i))) for m in s1] for i in range(n)]
        total = [sum(op[i][k] for i in range(n)) for k in range(3)]
        for d_aniso, field in ((0.0, (0.3, 0, 0)), (0.0, (0.2, -0.4, 0.1)), (0.0, (0, 0, -0.3)), (0.4, (0, 0, 0.3)), (0.4, (0.3, 0, 0)), (0.0, (0, 0, 0))):
            h_mat = sum(sum(op[i][k] @ op[i + 1][k] for k in range(3)) for i in range(n - 1))
            h_mat = h_mat + sum(d_aniso * op[i][2] @ op[i][2] - sum(field[k] * op[i][k] for k in range(3)) for i in range(n))
            comm = np.array([(1j * (h_mat @ s - s @ h_mat)).ravel() / 3 ** (n / 2) for s in total])
            gram, vecs = np.linalg.eigh((comm.conj() @ comm.T).real)
            spec = SpinModelSpec(family="spin1_haldane_chain", n_sites=n, J=1.0, D_aniso=d_aniso, B_cubic=field)
            found = discover_symmetries(spec)
            with self.subTest(D=d_aniso, field=field):
                np.testing.assert_allclose(found.continuous_spin_commutator_singular_values_meV, np.sqrt(np.maximum(gram, 0.0)), atol=1e-7)
                kind = "SU(2)" if gram[2] < 1e-14 else ("U(1)" if gram[0] < 1e-14 else "none")
                self.assertEqual(found.continuous_spin_symmetry, kind)
                if kind == "U(1)":
                    self.assertAlmostEqual(abs(float(np.dot(found.conserved_u1_axis, vecs[:, 0]))), 1.0, places=10)
                # The S^z sectors must not be used for another axis
                np.testing.assert_allclose(np.sort(SymmetryReducedSolver(spec).full_spectrum_meV()), np.linalg.eigvalsh(h_mat), atol=1e-9)


class TestElectronDiscovery(unittest.TestCase):
    def check(self, spec, kind, time_reversal, kramers, singular=0.0):
        found = discover_symmetries(spec)
        self.assertEqual(found.continuous_spin_symmetry, kind)
        self.assertEqual((found.time_reversal_conserved, found.kramers_sign), (time_reversal, -1 if kramers else 1))
        np.testing.assert_allclose(found.continuous_spin_commutator_singular_values_meV, (0.0, singular, singular), atol=1e-12)
        s = analyze_model(spec)["symmetries"]  # the two reports must agree
        self.assertEqual(s["su2_spin_rotation_conserved"], kind == "SU(2)")
        self.assertEqual((s["time_reversal_invariant"], s["kramers_degeneracy_guaranteed"]), (time_reversal, kramers))

    def test_layer_fields(self) -> None:
        base = {"family": "multilayer_hubbard", "l1": 2, "l2": 1, "n_layers": 2, "t": 1.0, "U": 4.0, "n_up": 2}
        for n_down in (1, 2):
            for hz, layers in ((0.0, (0.3, -0.3)), (0.0, (0.3, 0.0)), (0.2, (0.0, 0.0)), (0.2, (-0.2, -0.2)), (0.0, (0.0, 0.0))):
                fields = [hz + h for h in layers for _ in range(2)]
                spec = SpinModelSpec(**base, n_down=n_down, hz=hz, metadata={"layer_fields": list(layers)})
                with self.subTest(n_down=n_down, hz=hz, layers=layers):
                    free = not any(fields)
                    # analytic: |[H, S^x]|^2 = sum h_i^2 |S_i^y|^2 with |S_i^y|^2 = 1/8 for one orbital
                    norm = float(np.sqrt(sum(h * h for h in fields) / 8))
                    self.check(spec, "SU(2)" if free else "U(1)", free, free and n_down == 1, norm)

    def test_complex_hopping(self) -> None:
        """Opposite phases for up and down (a spin-dependent flux) keep time reversal and break SU(2); equal phases do the opposite."""
        phase = np.exp(0.7j)
        for name, up, down, kind, time_reversal in (("real", 1.0, 1.0, "SU(2)", True), ("equal", phase, phase, "SU(2)", False), ("opposite", phase, phase.conjugate(), "U(1)", True)):
            hoppings = [(0, 1, up, down), (1, 2, 1.0, 1.0), (0, 2, 1.0, 1.0)]
            spec = SpinModelSpec(family="custom_fermion_lattice", n_sites=3, custom_hoppings=hoppings, U=4.0, n_up=2, n_down=1)
            found = discover_symmetries(spec)
            with self.subTest(phases=name):
                self.assertEqual((found.continuous_spin_symmetry, found.time_reversal_conserved), (kind, time_reversal))
                self.assertEqual(found.kramers_sign, -1 if time_reversal else 1)

    def test_kondo_and_spinless(self) -> None:
        kondo = {"family": "kondo_lattice_1d", "n_sites": 3, "boundary": "open", "t": 1.0, "J_K": 1.0}
        for n_elec in (2, 3):  # three localized spins and n_elec electrons
            with self.subTest(n_elec=n_elec):
                self.check(SpinModelSpec(**kondo, n_elec=n_elec), "SU(2)", True, n_elec == 2)
                # analytic: |S_i^y|^2 = 1/8 for the orbital and 1/4 for the localized spin of each site
                self.check(SpinModelSpec(**kondo, n_elec=n_elec, hz=0.3), "U(1)", False, False, 0.3 * np.sqrt(3 * 3 / 8))
        graph = FermionGraphModel(3, [(0, 1, 1.0), (1, 2, 1.0)], spinful=False, n_elec=1)
        found = discover_symmetries(graph)
        self.assertEqual((found.continuous_spin_symmetry, found.conserved_u1_axis, found.particle_number_symmetry), ("none", None, "U(1)_N"))
        self.assertEqual((found.time_reversal_conserved, found.kramers_sign), (True, 1))


HOPS = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)]
EXCHANGE = [(0, 1, 0.4)]
# Models beside those of `SMALL`: with vacancies, layers, bonds given one by one, without spin
VARIANTS = {
    "tj vacancy": dict(family="tj_lattice", l1=2, l2=2, vacancy_sites=(3,), n_up=2, n_down=0),
    "tj layers": dict(family="tj_lattice", l1=2, l2=1, n_layers=2, n_up=2, n_down=1),
    "tj bonds": dict(family="tj_lattice", n_sites=4, custom_hoppings=HOPS, custom_bonds=EXCHANGE, n_up=2, n_down=1),
    "tj bonds, vacancy": dict(
        family="tj_lattice", n_sites=4, custom_hoppings=HOPS, custom_bonds=EXCHANGE, vacancy_sites=(3,), n_up=2, n_down=0
    ),
    "fermion bonds": dict(family="custom_fermion_lattice", n_sites=4, custom_hoppings=HOPS, n_up=2, n_down=1),
    "fermion bonds, V": dict(
        family="custom_fermion_lattice", n_sites=4, custom_hoppings=HOPS, n_up=2, n_down=1,
        custom_bonds=[dict(u=0, v=1, V=0.5, kind="density")],
    ),
    "spinless bonds": dict(
        family="custom_fermion_lattice", n_sites=4, custom_hoppings=HOPS, n_elec=2, metadata={"spinful": False}
    ),
    "spin bonds": dict(family="custom_spin_lattice", num_spins=4, custom_bonds=HOPS, vacancy_sites=(3,)),
}  # fmt: skip
# Inputs that are no couplings, with values that none of the models has by default
SETTINGS = {
    "n_up": 3, "n_elec": 1, "n_holes": 2, "n_bosons": 1, "n_max": 2, "l1": 7, "l2": 7, "l3": 3, "num_spins": 7, "n_sites": 7,
    "n_layers": 3, "layer_potentials": (0.5,), "cluster_preset": "kagome_12", "sublattice_labels": [1, 0] * 4,
    "site_positions": [[7.0 * k, 3.0 * k * k, 0.0] for k in range(8)], "include_three_site": True, "B_cryst": (0.0, 0.2, 0.3),
    "B_spherical_cryst": (0.4, 40.0, 70.0), "bc_x": "periodic",
}  # fmt: skip
METADATA = {
    "layer_fields": [9.0, 5.0], "onsite_potentials": [9.0, 8.0, 7.0, 1.0], "U_onsite": [9.0, 8.0, 7.0, 6.0], "n_holes": 2,
    "local_fields": [[0.0, 0.0, 9.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    "custom_exchange_bonds": [(0, 1, 9.0)], "custom_density_bonds": [(0, 1, -9.0)], "spinful": True,
}  # fmt: skip


def outcome(base: dict, more: dict, reference: tuple[float, str]) -> str:
    """What becomes of one more input: "acts", "refused", "named", "displayed" or "dropped" (energy of the exact diagonalization)."""
    name = next(k for k in more if k != "impurity_site")
    label = f"metadata['{next(k for k in more[name] if k not in base.get(name, {}))}']" if name == "metadata" else f"{name}="
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            spec = SpinModelSpec(**{**base, **more})
            energy = run_experiment(spec, solver="ed", compute_gap=False)["observables"]["energy"]
        except ValueError:
            return "refused"
    told = any(label in str(w.message) and "not used" in str(w.message) for w in seen)
    if abs(energy - reference[0]) > 1.0e-9 * max(1.0, abs(reference[0])):
        return "acts, but is named as ignored" if told else "acts"
    return "named" if told else ("displayed" if spec.rendered_hamiltonian_formula() != reference[1] else "dropped")


def solved(base: dict) -> tuple[float, str]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # the models themselves have no unused input
        spec = SpinModelSpec(**base)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_experiment(spec, solver="ed", compute_gap=False)["observables"]["energy"], spec.rendered_hamiltonian_formula()


class TestNoInputIsDropped(unittest.TestCase):
    """`n_holes` given to a Hubbard model, for example, was dropped without a word: the energy was that of half filling."""

    def test_couplings_of_the_variants(self) -> None:
        names = [f.name for f in dataclasses.fields(SpinModelSpec) if "float" in str(f.type) and "[f" not in str(f.type)]
        self.assertGreater(len(names), 50)
        for variant, base in VARIANTS.items():
            reference = solved(base)
            for name in set(names) - set(base) - NO_COUPLING:
                more = {name: 0.77, **({"impurity_site": 0} if name == "V_imp" else {})}
                with self.subTest(variant=variant, input=name):
                    self.assertIn(outcome(base, more, reference), ("acts", "refused", "named", "displayed"))

    def test_settings_and_metadata_of_all_models(self) -> None:
        models = {**{family: dict(family=family, **base) for family, base in SMALL.items()}, **VARIANTS}
        # Settings that a model has although its ground-state energy does not depend on them: positions and labels of
        # given bonds, a label of the t-J model, the boundary of a ring of two sites, and the torus of the toric code
        keeps = {("site_positions", v) for v in VARIANTS if "bonds" in v} | {("sublattice_labels", "spin bonds")}
        keeps |= {("cluster_preset", v) for v in models if v.startswith("tj") or "bonds" in v} | {("bc_x", "tj vacancy"), ("bc_x", "toric_code_2d")}
        found = {}
        for model, base in models.items():
            reference = solved(base)
            for name, value in SETTINGS.items():
                if name not in base:
                    found[name, model] = outcome(base, {name: value}, reference)
            for key, value in METADATA.items():
                if key not in base.get("metadata", {}):
                    found[key, model] = outcome(base, {"metadata": {**base.get("metadata", {}), key: value}}, reference)
        lost = {k for k, v in found.items() if v not in ("acts", "refused", "named", "displayed")}
        self.assertEqual(lost - keeps - {("spinful", m) for m in models}, set())
        # An independent list of what must act, so that naming everything as unused does not pass
        for key, model in (
            ("n_holes", "tj_lattice"), ("n_up", "hubbard_1d"), ("n_elec", "tv_chain_1d"), ("n_bosons", "bose_hubbard_1d"),
            ("n_max", "bose_hubbard_1d"), ("l3", "tj_lattice"), ("n_layers", "tj_lattice"), ("layer_potentials", "tj_lattice"),
            ("include_three_site", "tj_lattice"), ("B_cryst", "heisenberg_xyz_chain"), ("bc_x", "heisenberg_xyz_chain"),
            ("layer_fields", "multilayer_hubbard_2d"), ("onsite_potentials", "tj bonds"), ("U_onsite", "fermion bonds"),
            ("local_fields", "spin bonds"), ("custom_exchange_bonds", "tj bonds"), ("custom_density_bonds", "tj bonds"),
        ):  # fmt: skip
            with self.subTest(model=model, input=key):
                self.assertIn(found[key, model], ("acts", "refused") if key in ("n_up", "n_holes") else ("acts",))
        for key, model in (("n_holes", "hubbard_1d"), ("n_layers", "hubbard_2d"), ("onsite_potentials", "multilayer_hubbard_2d")):
            self.assertEqual(found[key, model], "named")

    def test_number_of_sites_and_boundary(self) -> None:
        """Eight sites gave a Kitaev model with 18, and an open toric code was the torus."""
        for family, sites in (("kitaev_honeycomb", 12), ("jkgamma_j3", 12), ("toric_code_2d", 12), ("triangular_2d", 6), ("kagome_2d", 18)):
            size = dict(family=family, l1=2, l2=3, **({"K": 1.0} if family == "kitaev_honeycomb" else {}))
            self.assertEqual(SpinModelSpec(**size).resolved_n_sites(), sites)  # analytic: sites per cell times cells
            self.assertEqual(SpinModelSpec(**size, n_sites=sites).P, sites)
            with self.assertRaises(ValueError):
                SpinModelSpec(**size, n_sites=sites + 2).to_frustrated_2d_model()
        for torus in (dict(family="toric_code_2d", l1=2, l2=2), dict(family="triangular_2d", cluster_preset="bernu_12")):
            with self.assertWarnsRegex(UserWarning, "always a torus"):
                spec = SpinModelSpec(**torus, bc_x="open")
            self.assertEqual((spec.bc_x, spec.bc_y), ("periodic", "periodic"))

    def test_size_of_the_tilted_clusters(self) -> None:
        """`cluster_preset` fixes the cluster: `l1`, `l2` and `n_sites` were accepted and had no effect."""
        for family, preset, sites in (("triangular_2d", "bernu_12", 12), ("triangular_2d", "tilted_21", 21), ("kagome_2d", "leung_36", 36)):
            self.assertEqual(SpinModelSpec(family=family, cluster_preset=preset, n_sites=sites).P, sites)  # ref: the names of the clusters
            with self.assertRaises(ValueError):
                SpinModelSpec(family=family, cluster_preset=preset, n_sites=sites - 3).to_frustrated_2d_model()
            with self.assertWarnsRegex(UserWarning, "l1=6, l2=6 are not used"):
                SpinModelSpec(family=family, cluster_preset=preset, l1=6, l2=6)
        with self.assertWarnsRegex(UserWarning, "l2=2 are not used"):
            SpinModelSpec(family="tj_1d", l1=4, l2=2)

    def test_couplings_of_one_given_bond(self) -> None:
        """An entry with both `V` and `J` lost one of them, and `kind` could select a coupling that was not there."""
        v, j, u = 0.5, 0.7, 3.0
        pair = dict(n_sites=2, custom_hoppings=[(0, 1, 1.0)], n_up=1, n_down=1)
        # analytic: singlet of two electrons on two sites, without and with the doubly occupied sites
        singlet = {"tj_lattice": lambda v, j: v - j, "custom_fermion_lattice": lambda v, j: (v - 0.75 * j + u) / 2 - math.hypot((v - 0.75 * j - u) / 2, 2.0)}
        for family, exact in singlet.items():
            base = dict(family=family, **pair, **({"U": u} if family == "custom_fermion_lattice" else {}))
            for bond in (dict(V=v), dict(J=j), dict(V=v, J=j), dict(V=v, J=j, kind="density"), dict(V=v, J=j, kind="exchange")):
                energy = solved({**base, "custom_bonds": [dict(u=0, v=1, **bond)]})[0]
                self.assertAlmostEqual(energy, exact(bond.get("V", 0.0), bond.get("J", 0.0)), delta=1.0e-10, msg=f"{family} {bond}")
            for bond in (dict(V=v, kind="exchange"), dict(J=j, kind="density")):
                with self.assertRaisesRegex(ValueError, "has kind="):
                    solved({**base, "custom_bonds": [dict(u=0, v=1, **bond)]})

    def test_unknown_keys_of_given_bonds(self) -> None:
        """A misspelled `t_dn` or `J_z` had no effect and was not reported."""
        spins, fermions = dict(family="custom_spin_lattice", num_spins=3), dict(family="custom_fermion_lattice", n_sites=3)
        electrons = dict(family="tj_lattice", n_sites=3, n_up=1, n_down=1)
        tensor = {"J_tensor": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}
        for base, name, bond, keys in (
            (spins, "custom_bonds", dict(J=1.0), ("J_z", "jz", "dm", "V")),
            (spins, "custom_bonds", tensor, ("J", "Gamma", "K")),
            (fermions, "custom_hoppings", dict(t=1.0), ("t_dn", "phase")),
            (fermions, "custom_bonds", dict(V=1.0), ("Vnn", "Jz")),
            ({**fermions, "metadata": {"spinful": False}, "n_elec": 1}, "custom_bonds", dict(V=1.0), ("J", "J_pair")),
            (electrons, "custom_hoppings", dict(t=1.0), ("t_up", "phase")),
            (electrons, "custom_bonds", dict(J=1.0), ("Jz", "J_pair")),
        ):
            given = {**base, name: [dict(u=0, v=1, **bond)]} if name == "custom_hoppings" or base is spins else {
                **base, "custom_hoppings": [(0, 1, 1.0)], name: [dict(u=0, v=1, **bond)]
            }  # fmt: skip
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # the entry itself is accepted without a word
                SpinModelSpec(**given)
            for key in keys:
                with self.subTest(family=base["family"], key=key), self.assertWarnsRegex(UserWarning, rf"{name}\[\.\.\.\]\['{key}'\]"):
                    SpinModelSpec(**{**given, name: [{**given[name][0], key: 0.3}]})

    def test_models_give_specs_without_unused_inputs(self) -> None:
        graph = FermionGraphModel(3, HOPS[:2], U=[1.0, 2.0, 3.0], onsite_potentials=[0.1, 0.2, 0.3], n_up=1, n_down=1)
        spinless = FermionGraphModel(3, HOPS[:2], spinful=False, n_elec=1)
        layered = TJLatticeModel(2, 1, 2, t_perp=0.5, J_perp=0.2, layer_fields=(0.3, -0.1), n_up=1, n_down=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            back = [m.to_spec() for m in (graph, spinless, layered)]
            again = [SpinModelSpec.from_dict(s.to_dict()) for s in back]
        self.assertEqual(again[0].to_fermion_graph().onsite_potentials.tolist(), [0.1, 0.2, 0.3])
        self.assertEqual(tuple(again[2].to_tj_model().layer_fields), (0.3, -0.1))

    def test_displayed_tj_model_with_vacancies_has_its_couplings(self) -> None:
        text = SpinModelSpec(family="tj_lattice", l1=2, l2=2, t=1.3, J=0.7, vacancy_sites=(3,)).rendered_hamiltonian_formula()
        self.assertIn("t_ij = +1.3000, J_ij = +0.7000", text)


if __name__ == "__main__":
    unittest.main()
