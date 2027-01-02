"""Regression tests for the WP64 findings `V42-1`-`V42-5` and `V42-7`-`V42-10`: symmetry reports and unused inputs."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import pathlib
import sys
import tempfile
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402
from test_wp59_audit_regressions import NO_COUPLING, SMALL  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise import FermionGraphModel, SpinModelSpec, TJLatticeModel, analyze_model, cli, run_experiment  # noqa: E402
from equipoise.lab import PauliSumTable, estimate_resources, pauli_commutator_table  # noqa: E402
from equipoise.symmetry import SymmetryReducedSolver, discover_symmetries  # noqa: E402
from equipoise.units import KB_MEV_PER_K  # noqa: E402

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
            _, singular, axes = np.linalg.svd(np.hstack([comm.real, comm.imag]).T, full_matrices=False)
            singular = singular[::-1]
            spec = SpinModelSpec(family="spin1_haldane_chain", n_sites=n, J=1.0, D_aniso=d_aniso, B_cubic=field)
            found = discover_symmetries(spec)
            with self.subTest(D=d_aniso, field=field):
                np.testing.assert_allclose(found.continuous_spin_commutator_singular_values_meV, singular, atol=1e-12)
                kind = "SU(2)" if singular[2] < 1e-12 else ("U(1)" if singular[0] < 1e-12 else "none")
                self.assertEqual(found.continuous_spin_symmetry, kind)
                if kind == "U(1)":
                    self.assertAlmostEqual(abs(float(np.dot(found.conserved_u1_axis, axes[-1]))), 1.0, places=10)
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
    "tj chain": dict(family="tj_lattice", l1=3, l2=1, n_up=1, n_down=1),
    "tj three layers": dict(family="tj_lattice", l1=2, l2=1, n_layers=3, n_up=1, n_down=1),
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
    "B_spherical_cryst": (0.4, 40.0, 70.0), "bc_x": "periodic", "B_cubic": (0.1, 0.2, 0.3), "Dm": (0.1, 0.2, 0.3), "two_sz": 2,
    "vacancy_sites": (1,), "impurity_site": 1, "pinning_sublattice": 1, "n_down": 3, "sz_target": 2, "boundary": "periodic",
    "optimize_1d_ordering": True,
}  # fmt: skip
METADATA = {
    "layer_fields": [9.0, 5.0], "onsite_potentials": [9.0, 8.0, 7.0, 1.0], "U_onsite": [9.0, 8.0, 7.0, 6.0], "n_holes": 2,
    "alpha_nn": 0.3, "include_three_site": True, "three_site_scale": 0.5, "U_parent": 7.0, "three_color_labels": [0, 1, 2, 0, 1, 2, 0, 1],
    "local_fields": [[0.0, 0.0, 9.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    "custom_exchange_bonds": [(0, 1, 9.0)], "custom_density_bonds": [(0, 1, -9.0)], "spinful": True,
}  # fmt: skip


# Second names of inputs; a warning uses either
ALIASES = {"D": "D_aniso", "beta": "beta_bq", "J_dimer": "J", "Jz_dimer": "Jz", "J_inter": "J_prime", "Jz_inter": "Jz_prime"}
# No couplings: factors of a field, and broadenings
NOT_IN_THE_ENERGY = {"g_ab", "g_c", "mu_b", "spectral_eta", "eta"}


# Inputs that change the lowest energy of a model when they are given alone
ACTING = {
    "hubbard_1d": "t t_prime U V V_prime", "hubbard_2d": "t t_perp U V V_prime", "tv_chain_1d": "t t_prime V V_prime",
    "multilayer_hubbard_2d": "t t_perp t_prime U J_perp V_perp V_intra", "bose_hubbard_1d": "t U V",
    "anderson_impurity_1d": "t U hz V_hyb eps_f U_bath hz_imp", "periodic_anderson_1d": "t U V_hyb eps_f t_f",
    "kondo_lattice_1d": "t J_K J_H U_c", "heisenberg_xyz_chain": "J Jx Jy Jz h111 hz hx",
    "spin1_haldane_chain": "J h111 beta_bq D_aniso hx", "triangular_2d": "J Jz J_prime Jz_prime pinning_field",
    "shastry_sutherland_2d": "J Jz hz hx J_prime Jz_prime pinning_field", "toric_code_2d": "Je Jm hx_toric hz_toric h111 hz hx",
    "kitaev_honeycomb": "K Kx Ky Kz kappa h111 hz hx", "kitaev_heisenberg": "J K Kx Ky Kz h111 hz hx",
    "jkgamma_j3": "J K Kx Ky Kz Gamma J3 h111 hz hx", "tj_lattice": "J t t_perp t_prime U V hz V_perp V_intra J_prime alpha_nn",
    "tj chain": "J t t_prime U V V_intra J_prime alpha_nn", "tj layers": "J t t_perp U V hz J_perp V_perp V_intra alpha_nn",
    "tj three layers": "J t t_perp U V J_perp V_perp V_intra delta_eps_inner alpha_nn",
    "tj vacancy": "t t_perp t_prime V hz V_perp V_intra alpha_nn", "tj bonds": "hz alpha_nn", "fermion bonds, V": "U hz",
    "spin bonds": "h111 hz hx pinning_field",
}  # fmt: skip
ACTING = {model: inputs.split() for model, inputs in ACTING.items()}


def outcome(base: dict, more: dict, reference: tuple[float, str]) -> str:
    """What becomes of one more input: "acts", "refused", "named", "displayed" or "dropped" (energy of the exact diagonalization)."""
    name = next(iter(more))
    labels = {f"{name}=", f"{ALIASES.get(name, name)}="}
    if name == "metadata":
        labels = {f"metadata['{next(k for k in more[name] if k not in base.get(name, {}))}']"}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            spec = SpinModelSpec(**{**base, **more})
            energy = run_experiment(spec, solver="ed", compute_gap=False)["observables"]["energy"]
        except ValueError:
            return "refused"
    notes = ("not used", "adds no bonds")  # the second one: a periodic boundary of a list of bonds
    told = any(label in str(w.message) and any(note in str(w.message) for note in notes) for w in seen for label in labels)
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
        self.assertLess(NOT_IN_THE_ENERGY, NO_COUPLING)
        rest = {family: dict(family=family, **base) for family, base in SMALL.items()}  # their couplings: tests of WP59
        for variant, base in {**VARIANTS, **rest}.items():
            reference = solved(base)
            for name in (set(names) if variant in VARIANTS else NO_COUPLING) - set(base) - NOT_IN_THE_ENERGY:
                more = {name: 0.77, **({"impurity_site": 0} if name == "V_imp" else {})}
                with self.subTest(variant=variant, input=name):
                    self.assertIn(outcome(base, more, reference), ("acts", "refused", "named", "displayed"))
            for name in NOT_IN_THE_ENERGY:  # named, unless the model has it
                has = variant in ("anderson_impurity_1d", "periodic_anderson_1d") if "eta" in name else variant not in ("tv_chain_1d", "bose_hubbard_1d", "spinless bonds")
                with self.subTest(variant=variant, input=name):
                    self.assertEqual(outcome(base, {name: 0.77}, reference), "dropped" if has else "named")

    def test_settings_and_metadata_of_all_models(self) -> None:
        models = {**{family: dict(family=family, **base) for family, base in SMALL.items()}, **VARIANTS}
        # Settings that a model has although its ground-state energy does not depend on them: positions and labels of
        # given bonds, a label of the t-J model, the boundary of a ring of two sites, and the torus of the toric code
        keeps = {("site_positions", v) for v in VARIANTS if "bonds" in v} | {("sublattice_labels", "spin bonds")}
        keeps |= {("cluster_preset", v) for v in models if v.startswith("tj") or "bonds" in v}
        keeps |= {("bc_x", "tj vacancy"), ("bc_x", "toric_code_2d"), ("l3", "tj three layers")}  # the last: three, as `n_layers`
        keeps |= {("two_sz", "tj vacancy"), ("two_sz", "tj bonds, vacancy")}  # the electrons are polarized already
        keeps |= {("boundary", "tj vacancy"), ("boundary", "toric_code_2d"), ("three_color_labels", "spin bonds")}
        keeps |= {("optimize_1d_ordering", v) for v in VARIANTS if "bonds" in v}  # the order of the sites in a matrix product state
        # Factors of a term that is zero: the site of `V_imp`, the sublattice of `pinning_field`
        keeps |= {("impurity_site", m) for m in models if m in ("hubbard_1d", "hubbard_2d", "tv_chain_1d") or m.startswith("tj")}
        keeps |= {("pinning_sublattice", m) for m in ("triangular_2d", "kagome_2d", "shastry_sutherland_2d", "spin bonds")}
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
            ("Dm", "tj bonds"), ("Dm", "tj layers"), ("Dm", "kagome_2d"), ("two_sz", "hubbard_1d"), ("vacancy_sites", "tj_lattice"),
        ):  # fmt: skip
            with self.subTest(model=model, input=key):
                self.assertIn(found[key, model], ("acts", "refused") if key in ("n_up", "n_holes") else ("acts",))
        for key, model in (("n_holes", "hubbard_1d"), ("n_layers", "hubbard_2d"), ("onsite_potentials", "multilayer_hubbard_2d")):
            self.assertEqual(found[key, model], "named")

    def test_every_input_is_named_where_it_has_no_meaning(self) -> None:
        """Each input in a model that does not have it: named, with the same energy; and without a word in one that has it."""
        dimers, tj = dict(family="shastry_sutherland_2d", l1=1, l2=1), dict(family="tj_lattice", l1=2, l2=1, n_up=1, n_down=1)
        two, three, free = dict(tj, n_layers=2), dict(tj, n_layers=3), dict(family="tj_lattice", l1=2, l2=1, n_elec=2)
        hubbard, spins, boson = dict(family="hubbard_1d", n_sites=4), dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0), dict(family="bose_hubbard_1d", n_sites=3)
        spin1, impurity = dict(family="spin1_haldane_chain", n_sites=3), dict(family="anderson_impurity_1d", n_sites=3)
        ring = dict(impurity, n_sites=4)  # a bath of three sites can be closed to a ring
        triangle, plane = dict(family="triangular_2d", l1=2, l2=2), dict(family="hubbard_2d", l1=2, l2=2)
        graph, spinless, spin_graph, tj_graph = (VARIANTS[k] for k in ("fermion bonds", "spinless bonds", "spin bonds", "tj bonds"))
        fields = [[0.0, 0.0, 0.3], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        for name, value, without, with_it in (
            ("n_up", 1, spins, hubbard), ("n_down", 1, spins, hubbard), ("n_down", 1, spinless, hubbard), ("n_elec", 2, spins, hubbard),
            ("two_sz", 2, spinless, hubbard), ("sz_target", 1, spinless, spin1), ("sz_target", 1, dict(spin1, hx=0.4), spin1),
            ("two_sz", 2, dict(free, Dm=(0.1, 0.2, 0.0)), free),
            ("n_holes", 1, hubbard, dict(family="tj_lattice", l1=4, l2=1)), ("n_bosons", 2, hubbard, boson), ("n_max", 2, hubbard, boson),
            ("include_three_site", True, hubbard, dict(tj, l1=3)), ("alpha_nn", 0.5, hubbard, tj), ("three_site_scale", 0.5, tj, dict(tj, l1=3, include_three_site=True)),
            ("U_parent", 7.0, tj, tj_graph | {"custom_bonds": None}), ("U", 7.0, dict(tj, J=0.3), tj), ("U", -7.0, tj, hubbard), ("V", 0.3, dict(tj, V_intra=0.5), tj),
            ("t_perp", 0.3, tj, two), ("J_perp", 0.3, tj, two), ("V_perp", 0.3, tj, two), ("delta_eps_inner", 0.3, two, three), ("delta_eps_inner", 0.3, dict(three, layer_potentials=(0.1, 0.2, 0.3)), three),
            ("B_cubic", (0.0, 0.0, 0.3), boson, spins), ("B_cryst", (0.0, 0.0, 0.3), boson, spins), ("B_spherical_cryst", (0.3, 10.0, 20.0), boson, spins),
            ("layer_potentials", (0.1, 0.4), plane, two), ("n_layers", 2, plane, tj), ("cluster_preset", "bernu_12", tj, dict(family="triangular_2d")),
            ("site_positions", [[k, k * k] for k in range(4)], hubbard, graph), ("sublattice_labels", [0, 1, 0, 1], hubbard, spin_graph),
            ("pinning_sublattice", 1, triangle, dict(triangle, pinning_field=0.3)), ("impurity_site", 1, hubbard, dict(hubbard, V_imp=0.3)),
            ("optimize_1d_ordering", True, hubbard, graph), ("spectral_eta", 0.3, hubbard, impurity), ("eta", 0.3, hubbard, impurity),
            ("g_ab", 1.5, boson, spins), ("g_c", 1.5, spinless, spins), ("mu_b", 1.5, boson, spins),
            ("l1", 4, graph, tj), ("l1", 5, spins, triangle), ("l2", 2, hubbard, triangle), ("l2", 2, graph, triangle), ("l3", 3, triangle, tj),
            ("bc_x", "periodic", graph, spins), ("bc_x", "periodic", impurity, ring), ("bc_y", "periodic", graph, triangle), ("boundary", "periodic", graph, spins), ("boundary", "periodic", impurity, ring),
            ("V_imp", 0.3, hubbard, dict(hubbard, impurity_site=1)), ("V_imp", 0.3, spins, dict(tj, impurity_site=1)),
            ("Dm", (0.1, 0.2, 0.3), tj_graph | {"custom_bonds": None}, tj),
            ("metadata", {"local_fields": fields}, hubbard, spins), ("metadata", {"layer_fields": [0.3, 0.1]}, spins, two), ("metadata", {"onsite_potentials": [0.3, 0.1, 0.2, 0.4]}, hubbard, graph),
            ("metadata", {"U_onsite": [1.0, 2.0, 3.0, 4.0]}, tj_graph, graph), ("metadata", {"spinful": False, "U_onsite": [1.0, 2.0, 3.0, 4.0]}, spinless, None), ("metadata", {"custom_exchange_bonds": [(0, 1, 0.3)]}, tj, tj_graph),
            ("metadata", {"custom_density_bonds": [(0, 1, 0.3)]}, graph, tj_graph), ("metadata", {"three_color_labels": [0, 1, 0, 1]}, triangle, spin_graph),
            ("metadata", {"g_tensor_override": np.diag([1.5, 1.5, 2.0]).tolist()}, boson, spins), ("metadata", {"spinful": False}, hubbard, graph | {"n_up": None, "n_down": None}),
            ("metadata", {"n_holes": 1}, hubbard, dict(family="tj_lattice", l1=4, l2=1)), ("metadata", {"alpha_nn": 0.5}, spins, tj), ("metadata", {"include_three_site": True}, hubbard, dict(tj, l1=3)),
            ("metadata", {"three_site_scale": 0.5}, tj, dict(tj, l1=3, include_three_site=True)), ("metadata", {"U_parent": 7.0}, tj, tj_graph | {"custom_bonds": None}),
        ):  # fmt: skip
            with self.subTest(input=name, value=value, without=without):
                self.assertEqual(outcome(without, {name: value}, reference=solved(without)), "named")
                if with_it is not None:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", UserWarning)
                        SpinModelSpec(**{**with_it, name: value})

    def test_number_of_sites_and_boundary(self) -> None:
        """Eight sites gave a Kitaev model with 18, and an open toric code was the torus."""
        for family, sites in (("kitaev_honeycomb", 12), ("jkgamma_j3", 12), ("toric_code_2d", 12), ("triangular_2d", 6), ("kagome_2d", 18)):
            size = dict(family=family, l1=2, l2=3, **({"K": 1.0} if family == "kitaev_honeycomb" else {}))
            self.assertEqual(SpinModelSpec(**size).resolved_n_sites(), sites)  # analytic: sites per cell times cells
            self.assertEqual(SpinModelSpec(**size, n_sites=sites).P, sites)
            with self.assertRaises(ValueError):
                SpinModelSpec(**size, n_sites=sites + 2).to_frustrated_2d_model()
        for torus in (dict(family="toric_code_2d", l1=2, l2=2), dict(family="hyperhoneycomb_3d", l1=2, l2=1, l3=1, K=1.0), dict(family="triangular_2d", cluster_preset="bernu_12")):
            for asked in ({"bc_x": "open"}, {"bc_y": "open"}, {"boundary": "open"}, {"boundary": "cylinder"}):
                with self.subTest(model=torus, asked=asked), self.assertWarnsRegex(UserWarning, "torus; the requested open boundary is not used"):
                    spec = SpinModelSpec(**torus, **asked)
                self.assertEqual((spec.bc_x, spec.bc_y), ("periodic", "periodic"))
            for asked in ({}, {"bc_x": "periodic"}, {"bc_y": "periodic"}, {"boundary": "periodic"}):  # nobody asks for an open one
                with self.subTest(model=torus, asked=asked), warnings.catch_warnings():
                    warnings.simplefilter("error", UserWarning)
                    self.assertEqual(SpinModelSpec(**torus, **asked).bc_x, "periodic")

    def test_size_of_the_tilted_clusters(self) -> None:
        """`cluster_preset` fixes the cluster: `l1`, `l2` and `n_sites` were accepted and had no effect."""
        for family, preset, sites in (("triangular_2d", "bernu_12", 12), ("triangular_2d", "tilted_21", 21), ("kagome_2d", "leung_36", 36)):
            self.assertEqual(SpinModelSpec(family=family, cluster_preset=preset, n_sites=sites).P, sites)  # ref: the names of the clusters
            with self.assertRaises(ValueError):
                SpinModelSpec(family=family, cluster_preset=preset, n_sites=sites - 3).to_frustrated_2d_model()
            with self.assertWarnsRegex(UserWarning, "l1=6, l2=6 are not used"):
                SpinModelSpec(family=family, cluster_preset=preset, l1=6, l2=6)
        for size, sites in ((dict(l1=4), 4), (dict(n_sites=6), 6), (dict(l1=6, num_spins=6), 6)):  # with `n_sites` it was 3 x 2
            with self.assertWarnsRegex(UserWarning, "l2=2 are not used"):
                self.assertEqual(SpinModelSpec(family="tj_1d", l2=2, **size).resolved_tj_dims(), (sites, 1, 1))
        with self.assertRaisesRegex(ValueError, "conflicts"):
            SpinModelSpec(family="tj_1d", l1=3, l2=2, n_sites=6)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            self.assertEqual(SpinModelSpec(family="tj_1d", l1=2, l2=2, l3=2).resolved_tj_dims(), (2, 2, 2))  # layers of planes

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
            if "U" in base:  # analytic: the pair hopping raises the even combination of the two doubly occupied sites
                energy = solved({**base, "custom_bonds": [dict(u=0, v=1, V=v, J=j, J_pair=0.4)]})[0]
                self.assertAlmostEqual(energy, (v - 0.75 * j + u + 0.4) / 2 - math.hypot((v - 0.75 * j - u - 0.4) / 2, 2.0), delta=1.0e-10)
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
            (electrons, "custom_hoppings", dict(t=1.0), ("t_dn", "phase")),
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

    def test_a_key_of_a_bond_beside_all_of_its_parts(self) -> None:
        """`J` of a bond gives the components without a key of their own. Beside all of them it has no effect, and it is named."""
        spins, fermions = dict(family="custom_spin_lattice", num_spins=2), dict(family="custom_fermion_lattice", n_sites=2, n_up=1, n_down=1, U=2.0)
        exchange = dict(Jx=1.0, Jy=0.6, Jz=0.5)
        for base, name, bond, key, acts in (
            (spins, "custom_bonds", exchange, "J", False), (spins, "custom_bonds", exchange, "J_xy", False),
            (spins, "custom_bonds", dict(J_xy=1.0, Jz=0.5), "J", False), (spins, "custom_bonds", dict(Jx=1.0, Jz=0.5), "J", True),
            (spins, "custom_bonds", dict(Jx=1.0, Jz=0.5), "J_xy", True), (spins, "custom_bonds", dict(J_xy=1.0), "J", True),
            (fermions, "custom_hoppings", dict(t_up=1.0, t_down=0.8), "t", False), (fermions, "custom_hoppings", dict(t_up=1.0), "t", True),
        ):  # fmt: skip
            with self.subTest(family=base["family"], bond=bond, key=key):
                with warnings.catch_warnings(record=True) as words:
                    warnings.simplefilter("always")
                    spec = SpinModelSpec(**{**base, name: [dict(u=0, v=1, **{**bond, key: 0.3})]})
                    found = run_experiment(spec, solver="ed", compute_gap=False)["observables"]["energy"]
                without = solved({**base, name: [dict(u=0, v=1, **bond)]})[0]
                self.assertEqual(abs(found - without) > 1e-3, acts)
                self.assertEqual(any(f"{name}[...]['{key}']" in str(w.message) for w in words), not acts)

    def test_an_empty_key_of_a_bond_is_not_given(self) -> None:
        """`"Jz": null` of a saved bond was a `TypeError`, or its other keys were named as ignored."""
        sites = dict(n_sites=3, n_up=1, n_down=1)
        hops = [dict(u=0, v=1, t=1.0, t_up=0.7), dict(u=1, v=2, t=0.8)]
        for base, name, bond, empty in (
            (dict(family="custom_spin_lattice"), "custom_bonds", dict(J=1.0), ("Jx", "Jz", "J_xy", "Dm", "J_tensor", "Gamma")),
            (dict(family="custom_fermion_lattice", **sites), "custom_hoppings", dict(t=1.0), ("t_up", "t_down")),
            (dict(family="custom_fermion_lattice", **sites, custom_hoppings=hops), "custom_bonds", dict(kind="density", V=0.4), ("J", "J_pair")),
            (dict(family="tj_lattice", **sites, custom_hoppings=[(0, 1, 1.0), (1, 2, 1.0)]), "custom_bonds", dict(J=0.4), ("V", "kind")),
        ):  # fmt: skip
            want = solved({**base, name: [dict(u=0, v=1, **bond)]})
            for key in empty:
                model = {**base, name: [dict(u=0, v=1, **bond, **{key: None})]}
                with self.subTest(family=base["family"], key=key):
                    self.assertEqual(solved(model), want)
                    self.assertEqual(SpinModelSpec.from_dict(model), SpinModelSpec(**model))

    def test_two_names_of_one_input(self) -> None:
        """`D=0.3, D_aniso=0.5` was the model with 0.3 or the one with 0.5, depending on how it was made."""
        spin1, dimers = dict(family="spin1_haldane_chain", n_sites=3, J=1.0), dict(family="shastry_sutherland_2d", l1=2, l2=2)
        for base, name, second in (
            (spin1, "D_aniso", "D"), (spin1, "beta_bq", "beta"), (dict(family="anderson_impurity_1d", n_sites=3), "spectral_eta", "eta"),
            (dimers, "J", "J_dimer"), (dimers, "Jz", "Jz_dimer"), (dimers, "J_prime", "J_inter"), (dimers, "Jz_prime", "Jz_inter"),
        ):  # fmt: skip
            with self.subTest(names=(name, second)):
                for make in (lambda **k: SpinModelSpec(**k), lambda **k: SpinModelSpec.from_dict(k)):
                    with self.assertRaisesRegex(ValueError, f"{name}.*(two names|second name)"):
                        make(**base, **{name: 0.5, second: 0.3})
                    self.assertEqual(getattr(make(**base, **{name: 0.3, second: 0.3}), name), 0.3)
                    for old, new in ((name, second), (second, name), (name, name), (second, second)):  # definition: the later of two changes counts
                        spec, changed, plain = make(**base, **{old: 0.3}), make(**base, **{new: 0.5}), make(**{k: v for k, v in base.items() if k != new})
                        self.assertEqual(getattr(changed, name), 0.5)
                        self.assertEqual(dataclasses.replace(spec, **{new: 0.5}), changed)
                        edited = (changed,) if old == new else (changed, make(**base, **{name: 0.5}))  # a file has the first name
                        self.assertIn(SpinModelSpec.from_dict({**spec.to_dict(), new: 0.5}), edited)
                        self.assertEqual(dataclasses.replace(spec, **{new: None}), spec if getattr(spec, new) is None else plain)
                        self.assertEqual(SpinModelSpec.from_dict({**spec.to_dict(), name: None}), plain)
        electrons = dict(family="hubbard_1d", n_sites=4, U=4.0)
        for old, name, value in ((dict(two_sz=2), "sz_target", 0), (dict(two_sz=2), "sz_target", 2), (dict(sz_target=1), "two_sz", 0), (dict(sz_target=1), "two_sz", 4)):
            spec, want = SpinModelSpec(**electrons, **old), SpinModelSpec(**electrons, **{name: value})
            for copy_ in (dataclasses.replace(spec, **{name: value}), spec.with_param(name, value)):
                with self.subTest(old=old, name=name, value=value):
                    self.assertEqual(copy_, want)
                    self.assertEqual((copy_.to_fermionic_model().n_up, copy_.to_fermionic_model().n_down), (want.to_fermionic_model().n_up, want.to_fermionic_model().n_down))
        chain = dict(family="heisenberg_xyz_chain", n_sites=3)
        for name, axis in (("hx", 0), ("hz", 2)):  # names of two components of `B_cubic`
            field = [0.1, 0.2, 0.3]
            for make in (lambda **k: SpinModelSpec(**k), lambda **k: SpinModelSpec.from_dict(k)):
                self.assertEqual(make(**chain, B_cubic=field, **{name: field[axis]}).B_cubic, (0.1, 0.2, 0.3))
                with self.assertRaisesRegex(ValueError, f"Conflicting {name}="):
                    make(**chain, B_cubic=field, **{name: 0.5})
        with self.assertRaisesRegex(ValueError, "second name"):
            SpinModelSpec.from_dict({"family": "hubbard_1d", "model": "tj_lattice", "n_sites": 4})
        with self.assertRaisesRegex(ValueError, "second name"):
            SpinModelSpec.from_dict({"family": "multilayer_hubbard_2d", "l1": 2, "l2": 1, "n_layers": 2, "layers": 3})
        # analytic: no coupling, no energy. A zero under the second name selected the default coupling
        for free in (dict(family="spin1_haldane_chain", n_sites=3), dict(family="tj_lattice", l1=2, l2=1, n_up=1, n_down=1)):
            for name in ("J", "J_dimer"):
                self.assertAlmostEqual(solved({**free, name: 0.0})[0], 0.0, delta=1.0e-12, msg=f"{free['family']} {name}")

    def test_boundary_and_its_two_parts(self) -> None:
        """`boundary="open", bc_x="periodic"` was the open chain without a word."""
        ring = dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0)
        for make in (lambda **k: SpinModelSpec(**k), lambda **k: SpinModelSpec.from_dict(k)):
            with self.assertRaisesRegex(ValueError, "contradict"):
                make(**ring, boundary="open", bc_x="periodic")
            self.assertEqual(make(**ring, boundary="cylinder", bc_x="open").bc_y, "periodic")
            for chain in (ring, dict(family="tj_1d", l1=4)):  # no y direction
                self.assertEqual(make(**chain, boundary="periodic", bc_y="open").bc_x, "periodic")
            with self.assertRaisesRegex(ValueError, "contradict"):
                make(family="hubbard_2d", l1=2, l2=2, boundary="cylinder", bc_y="open")
            for old, new, bc in (({"bc_x": "periodic"}, {"boundary": "open"}, "open"), ({"boundary": "open"}, {"bc_x": "periodic"}, "periodic")):
                spec = make(**ring, **old)
                self.assertEqual(dataclasses.replace(spec, **new).bc_x, bc)
                self.assertEqual(SpinModelSpec.from_dict({**spec.to_dict(), **new}).bc_x, bc)

    def test_inputs_that_others_replace(self) -> None:
        """`U` set the exchange of a t-J model with a given `J_dimer`, and vanished without a word beside `J`."""
        pair = dict(family="tj_lattice", l1=2, l2=1, n_up=1, n_down=1)
        self.assertAlmostEqual(solved({**pair, "U": 8.0})[0], -0.5, delta=1.0e-12)  # analytic: singlet of two sites, J = 4 t^2 / U
        chain, fermions = dict(family="heisenberg_xyz_chain", n_sites=4), dict(family="custom_fermion_lattice", n_sites=3)
        for base, used, name, value, exact in (
            (pair, dict(J=0.3), "U", 8.0, -0.3), (pair, dict(J_dimer=0.3), "U", 8.0, -0.3),  # analytic: E = -J
            (pair, dict(J=0.3, V_intra=0.5), "V", 0.2, 0.2),  # analytic: E = V - J
            ({**fermions, "custom_hoppings": HOPS[:2], "n_up": 1, "n_down": 1}, dict(metadata={"U_onsite": [3.0, 4.0, 5.0]}), "U", 2.0, None),
            (chain, dict(Jx=0.5, Jy=0.4, Jz=0.3), "J", 1.0, None),
            (dict(family="triangular_2d", l1=3, l2=1), dict(Jx=0.5, Jy=0.5), "J", 1.0, None),
            (dict(family="kitaev_honeycomb", l1=2, l2=2), dict(Kx=0.5, Ky=0.4, Kz=0.3), "K", 1.0, None),
        ):  # fmt: skip
            with self.subTest(family=base["family"], used=used, replaced=name):
                reference = solved({**base, **used})
                self.assertEqual(outcome({**base, **used}, {name: value}, reference), "named")
                if exact is not None:
                    self.assertAlmostEqual(reference[0], exact, delta=1.0e-12)
        # The same input in `metadata`, the second name of the number of bosons, and `allow_zero_J`
        layers, bosons = dict(pair, n_layers=2, n_up=2, n_down=1, include_three_site=True), dict(family="bose_hubbard_1d", n_sites=3)
        for base, used, more in (
            (layers, dict(alpha_nn=0.5), {"metadata": {"alpha_nn": 0.25}}), (layers, dict(three_site_scale=0.5), {"metadata": {"three_site_scale": 0.25}}),
            (layers, dict(U_parent=6.0), {"metadata": {"U_parent": 9.0}}), (layers, {}, {"metadata": {"include_three_site": False}}),
            (dict(family="tj_lattice", l1=4, l2=1), dict(n_holes=2), {"metadata": {"n_holes": 3}}),
            (bosons, dict(n_bosons=2), {"n_elec": 3}), (dict(pair, J=0.0), dict(metadata={"allow_zero_J": True}), {"U": 8.0}),
        ):  # fmt: skip
            with self.subTest(used=used, replaced=more):
                reference = solved({**base, **used})
                self.assertEqual(outcome({**base, **used}, more, reference), "named")
                self.assertGreater(abs(solved(base)[0] - reference[0]) if used and "metadata" not in used else 1.0, 1.0e-6)
        # Two inputs that agree are no contradiction, and equal components are the coupling of the spin-1 chain
        solved({**fermions, "custom_hoppings": HOPS[:2], "n_up": 1, "n_down": 1, "U": 2.0, "metadata": {"U_onsite": [2.0, 2.0, 2.0]}})
        solved({**chain, "J": 1.0, "Jx": 1.0, "Jy": 1.0, "Jz": 0.5})
        spin1 = dict(family="spin1_haldane_chain", n_sites=3)
        self.assertAlmostEqual(solved({**spin1, "Jx": 0.5, "Jy": 0.5, "Jz": 0.5})[0], solved({**spin1, "J": 0.5})[0], delta=1.0e-12)

    def test_antisymmetric_exchange_of_the_tj_model(self) -> None:
        """`Dm` vanished without a word at `J=0`, and was named as unused on given bonds although it acted."""
        d = (0.1, 0.2, 0.3)

        def exact(j: float) -> float:  # analytic: J (S1.S2 - 1/4) + D.(S1 x S2) mixes the singlet and one triplet
            return -(j + math.hypot(j, math.hypot(*d))) / 2

        two = dict(family="tj_lattice", n_up=1, n_down=1, Dm=d)
        bond = dict(two, n_sites=2, custom_hoppings=[(0, 1, 1.0)])
        for base, name in (
            (dict(two, l1=2, l2=1), "J"), (dict(two, l1=1, l2=2), "J"), (dict(two, l1=1, l2=1, n_layers=2), "J_perp"),
        ):  # fmt: skip
            for j in (0.0, 1.0e-7, 0.4):
                self.assertAlmostEqual(solved({**base, name: j})[0], exact(j), delta=1.0e-10, msg=f"{base} {name}={j}")
        for j in (0.0, 0.4):
            self.assertAlmostEqual(solved({**bond, "custom_bonds": [(0, 1, j)]})[0], exact(j), delta=1.0e-10)
        self.assertAlmostEqual(solved({**bond, "U_parent": 8.0})[0], exact(0.5), delta=1.0e-10)  # analytic: J = 4 t^2 / U
        # Two electrons that are second neighbours: only `J_prime` couples them
        apart = dict(family="tj_lattice", n_up=1, n_down=1, l1=3, l2=1, vacancy_sites=(1,), J=0.0, J_prime=0.4)
        self.assertAlmostEqual(solved(apart)[0], -0.4, delta=1.0e-10)  # analytic: singlet, -J'
        self.assertEqual(outcome(apart, {"Dm": d}, solved(apart)), "named")  # no nearest neighbours are left
        # Without an exchange on the given bonds `Dm` has no place
        reference = solved({k: v for k, v in bond.items() if k != "Dm"})
        self.assertEqual(outcome({k: v for k, v in bond.items() if k != "Dm"}, {"Dm": d}, reference), "named")

    def test_inputs_beside_all_others(self) -> None:
        """An input that acts alone also acts when all are given, or the model says that it does not."""
        random = np.random.default_rng(64)
        for model, inputs in ACTING.items():
            base = VARIANTS.get(model) or dict(family=model, **SMALL[model])
            value = {name: round(float(random.uniform(0.2, 0.8)), 3) for name in inputs}
            replaced = {"J"} & set(value) if "Jx" in value else {"K"} & set(value) or ({"U", "V"} & set(value) if model.startswith("tj") else set())
            together = {**base, **{k: v for k, v in value.items() if k not in replaced}}
            together = {k: v for k, v in together.items() if k not in replaced}
            reference = solved(together)
            for name in inputs:
                with self.subTest(model=model, input=name):
                    found = outcome(together, {name: value[name] + 0.13}, reference)
                    self.assertIn(found, ("named",) if name in replaced else ("acts",))

    def test_flags_replace_what_a_file_says_under_another_name(self) -> None:
        parser = argparse.ArgumentParser()
        cli._add_model_args(parser)
        with tempfile.TemporaryDirectory() as folder:
            for given, flags, name, value in (
                ({"family": "spin1_haldane_chain", "D": 0.3}, ("--D", "0.5"), "D_aniso", 0.5),
                ({"family": "spin1_haldane_chain", "bc_x": "periodic"}, ("--boundary", "open"), "bc_x", "open"),
                ({"family": "shastry_sutherland_2d", "l1": 2, "l2": 2, "J_dimer": 1.0}, ("--J", "2"), "J", 2.0),
                ({"model": "hubbard_1d", "n_sites": 4}, ("--model", "tj_lattice"), "family", "tj_lattice"),
            ):
                path = pathlib.Path(folder) / "model.json"
                path.write_text(json.dumps(given), encoding="utf-8")
                spec = cli._build_spec_from_args(parser.parse_args(["--spec", str(path), *flags]))
                self.assertEqual(getattr(spec, name), value)

    def test_models_give_specs_without_unused_inputs(self) -> None:
        graph = FermionGraphModel(3, HOPS[:2], U=[1.0, 2.0, 3.0], onsite_potentials=[0.1, 0.2, 0.3], n_up=1, n_down=1)
        uniform = FermionGraphModel(3, HOPS[:2], U=2.0, n_up=1, n_down=1)
        spinless = FermionGraphModel(3, HOPS[:2], spinful=False, n_elec=1)
        layered = TJLatticeModel(2, 1, 2, t_perp=0.5, J_perp=0.2, layer_fields=(0.3, -0.1), n_up=1, n_down=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            back = [m.to_spec() for m in (graph, spinless, layered, uniform)]
            again = [SpinModelSpec.from_dict(s.to_dict()) for s in back]
        self.assertEqual(again[0].to_fermion_graph().onsite_potentials.tolist(), [0.1, 0.2, 0.3])
        self.assertEqual(tuple(again[2].to_tj_model().layer_fields), (0.3, -0.1))

    def test_displayed_tj_model_with_vacancies_has_its_couplings(self) -> None:
        text = SpinModelSpec(family="tj_lattice", l1=2, l2=2, t=1.3, J=0.7, vacancy_sites=(3,)).rendered_hamiltonian_formula()
        self.assertIn("t_ij = +1.3000, J_ij = +0.7000", text)


class TestWaveVectors(unittest.TestCase):
    """
    Every function reads `q_vectors` in the same way: missing components are 0, components without a coordinate have
    no effect, and a plain list of numbers is a list of wave vectors for a chain and one wave vector for a lattice.
    """

    T_K = 20.0
    W = np.linspace(0.0, 4.0, 9)

    def thermal(self, spec):
        grid = dict(omegas_meV=self.W, observable="spin")
        yield "sums over the states", lambda q: eq.run_finite_t_spin_dynamics(
            spec, [self.T_K], q_vectors=q, method="exact_lehmann", **grid
        )
        yield "purified states", lambda q: eq.run_finite_t_spin_dynamics(
            spec, [self.T_K], q_vectors=q, method="barthel_tfd", t_max_meV_inv=0.4, **grid
        )
        yield "blocks", lambda q: SymmetryReducedSolver(spec).solve_dynamical_correlations([self.T_K], q_vectors=q, **grid)

    def spins(self, spec):
        for name, run in self.thermal(spec):
            yield name, run, "sqw_total"
        yield "random states", lambda q: eq.run_tpq_dynamical_correlations(
            spec, [self.T_K], q_vectors=q, omegas_meV=self.W, n_samples=1, t_max_meV_inv=0.4, seed=1
        ), "sqw_total"
        yield "ground state", lambda q: eq.run_zero_t_mps_dynamical_structure_factor(
            spec, q_vectors=q, omegas_meV=self.W, method="exact_lanczos_ed"
        ), "sqw_total"
        yield "RIXS", lambda q: eq.compute_rixs_spectrum(
            spec, q_vectors=q, omega_loss_meV=self.W, method="kramers_heisenberg"
        ), "rixs_total_per_meV"
        yield "Monte Carlo", lambda q: eq.run_sse_thermodynamics(
            spec, [self.T_K], q_vectors=q, n_matsubara=1, n_therm=20, n_sweeps=60, n_bins=3, seed=1
        ), "chi_zz_matsubara"

    def electrons(self, spec):
        yield "t-J model", lambda q: eq.compute_tj_dynamical_response(spec, q, self.W), "sqw"

    def check(self, routes, given, same, other):
        """`given` has to act like `same`, and `other` must give another spectrum (the check can fail)."""
        for name, run, field in routes:
            with self.subTest(route=name, given=given):
                a, b, c = (r if isinstance(r, dict) else vars(r) for r in (run(given), run(same), run(other)))
                np.testing.assert_array_equal(np.asarray(a["q_vectors"])[:, : len(same[0])], same)
                np.testing.assert_allclose(a[field], b[field], rtol=1e-12, atol=0)
                self.assertGreater(np.abs(c[field] - b[field]).max(), 0.01 * np.abs(b[field]).max())

    def test_planar_lattices(self) -> None:
        corners = [[0, 0], [1, 0], [1, 1], [0, 1]]
        square = eq.CrystalSpinGraph(4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)], site_positions=corners)
        ladder = SpinModelSpec(family="tj_2d", l1=2, l2=2, J=0.4, bc_x="open", bc_y="open")
        for routes in (lambda: self.spins(square.to_spec()), lambda: self.electrons(ladder)):
            self.check(routes(), [[0.7]], [[0.7, 0.0]], [[0.7, 2.9]])
            self.check(routes(), [[0.7, 0.9, 5.0]], [[0.7, 0.9]], [[0.7, 2.9]])
            self.check(routes(), [0.7, 0.9], [[0.7, 0.9]], [[0.7, 2.9]])
            for name, run, _ in routes():
                with self.subTest(route=name), self.assertRaisesRegex(ValueError, "ambiguous"):
                    run([0.1, 0.2, 0.3, 0.4])

    def test_chains(self) -> None:
        spins = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, J=1.0, bc_x="open")
        for routes in (lambda: self.spins(spins), lambda: self.electrons(SpinModelSpec(family="tj_1d", n_sites=4, J=0.4))):
            self.check(routes(), [0.7, 2.9], [[0.7], [2.9]], [[2.9], [0.7]])
            self.check(routes(), [[0.7, 2.9]], [[0.7]], [[2.9]])

    def test_equal_time_correlations(self) -> None:
        """Against sums over the pairs of spins with a Hamiltonian built in the test: which wave vector was used?"""
        spec = SpinModelSpec(family="triangular_2d", l1=2, l2=2, bc_x="open", bc_y="open", J=1.0)
        where = np.array([x * np.array([1.0, 0.0]) + y * np.array([0.5, math.sqrt(0.75)]) for x in (0, 1) for y in (0, 1)])
        cl = ref.SpinCluster(4, [(i, j, np.eye(3)) for i, j, _ in ref.bonds_by_distance(where, (), 1.0)])
        beta = 1.0 / (KB_MEV_PER_K * self.T_K)
        corr = np.array(
            [[ref.thermal_average(cl.eigh(), cl.spin(i, 2) @ cl.spin(j, 2), beta) for j in range(4)] for i in range(4)]
        )
        for q in ([0.7], [0.7, 0.9], [0.7, 0.9, 5.0]):
            phase = np.exp(1j * where[:, : len(q)] @ np.array(q[:2]))
            want = float((phase.conj() @ corr @ phase).real) / 4
            for name, run in self.thermal(spec):
                with self.subTest(route=name, q=q):
                    r = run([q])
                    got = r.wightman_qt[0, r.components.index("z"), 0, 0]
                    # The purified states have an error of 5e-6 from their steps in 1/T; (0.7, 0) and (0.7, 0.9) differ by 8 %.
                    self.assertLess(abs(got - want), 1e-4 * want)


if __name__ == "__main__":
    unittest.main()
