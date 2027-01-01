"""Regression tests for the WP64 findings of the last reviews: Van Vleck moments, units, and inputs of copies and objects.

- `V42-11`: the Van Vleck moment `chi B` in the applied field, on every way from the input to the result; fields and moments
  of downfolded and of material models; energies in the unit of the couplings;
- `V42-9`: inputs that a copy, a changed field or an object made from a specification lost.

The references are `exact_reference` (no import from the package) and the closed forms named in the tests.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402
import test_random_ed_tj as tj  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise import SpinModelSpec, run_experiment  # noqa: E402
from equipoise.lab import HAS_CPP  # noqa: E402

MU_B, KB = ref.MU_B_MEV_PER_T, ref.KB_MEV_PER_K
UNITS = {"meV": 1.0, "K": KB}
G = np.array([[2.1, 0.3, 0.1], [0.3, 1.8, -0.2], [0.1, -0.2, 2.6]])
CHI = np.array([[2.0e-3, 4.0e-4, -3.0e-4], [4.0e-4, 1.0e-3, 2.0e-4], [-3.0e-4, 2.0e-4, 4.0e-3]])  # emu/mol
FIELD = np.array([3.0, -2.0, 6.0])  # T
VAN_VLECK = CHI @ FIELD / ref.CHI_EMU * MU_B  # in mu_B per site
CHAIN = [(0, 1), (1, 2)]


def quiet(call, *args, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **options)


def in_a_field(unit="meV", *, j=1.5, g=G, chi=CHI, field=FIELD, name="van_vleck_chi_emu_per_mol", **given):
    """Three spins 1/2 in a row, `j` in meV and `field` in T, written in `unit`."""
    scale = UNITS[unit]
    metadata = {"energy_unit": unit, "operator_dictionary": {name: chi.tolist()}}
    if g is not None:
        metadata["g_tensor_override"] = g.tolist()
    return SpinModelSpec(
        "custom_spin_lattice", n_sites=3, custom_bonds=[(*b, j / scale) for b in CHAIN], mu_b=MU_B / scale, B_cubic=tuple(field), metadata=metadata, **given
    )


def moment_of_three_spins(temperature, *, j=1.5, g=G, field=FIELD, on_spins=None):
    """Mean moment of the spins per site in mu_B, without the Van Vleck part."""
    h = MU_B * field @ g if on_spins is None else on_spins
    cluster = ref.SpinCluster(3, [(*b, j * np.eye(3)) for b in CHAIN], h)
    return np.array([ref.thermal_average(cluster.eigh(), cluster.moment(a, g), 1.0 / (KB * temperature)) for a in range(3)]) / 3


class TestVanVleckMoment(unittest.TestCase):
    """The moment `chi B` had the size of the field term in place of the field, was left out, or came twice."""

    def test_methods(self) -> None:
        temperature = 20.0
        want = moment_of_three_spins(temperature) + VAN_VLECK
        for unit in UNITS:
            spec = in_a_field(unit)
            for name, run, tol in (
                ("FTLM", lambda s: eq.run_ftlm_thermodynamics(s, [temperature], method="exact_full"), 1e-9),
                ("purification", lambda s: eq.run_purification_thermodynamics(s, [temperature], chi_max=16, compute_susceptibility=False), 2e-5),
            ):
                for way, model in (("specification", spec), ("object", spec.to_spin_graph()), ("back", spec.to_spin_graph().to_spec())):
                    with self.subTest(unit=unit, method=name, model=way):
                        np.testing.assert_allclose(quiet(run, model).magnetization_per_site_muB[0], want, atol=tol)

    def test_spin_one_chain(self) -> None:
        """The moment and the susceptibility have the g tensor of the field term, or the one noted for the moments."""
        temperature, bonds, onsite = 9.0, [(*b, 1.2 * np.eye(3)) for b in CHAIN], 0.4
        for noted in None, np.diag([1.5, 2.5, 3.0]):
            metadata = {"g_tensor_override": G.tolist(), **({} if noted is None else {"moment_g_tensor": noted.tolist()})}
            spec = SpinModelSpec("spin1_haldane_chain", n_sites=3, J=1.2, D_aniso=onsite, bc_x="open", mu_b=MU_B, B_cubic=tuple(FIELD), metadata=metadata)
            sz = ref.spin_matrices(2)[2]
            cluster = ref.SpinCluster(3, bonds, MU_B * FIELD @ G, two_s=2, onsite=[(i, onsite * sz @ sz) for i in range(3)])
            moments = [cluster.moment(a, G if noted is None else noted) for a in range(3)]
            beta = 1.0 / (KB * temperature)
            want = np.array([ref.thermal_average(cluster.eigh(), m, beta) for m in moments]) / 3
            chi = ref.CHI_EMU * np.array([[ref.kubo_susceptibility(cluster.eigh(), a, b, beta) for b in moments] for a in moments]) / 3
            for name, run, tol in (
                ("FTLM", lambda s: eq.run_ftlm_thermodynamics(s, [temperature], method="exact_full"), 1e-9),
                ("purification", lambda s: eq.run_purification_thermodynamics(s, [temperature], chi_max=27), 1e-4),
            ):
                with self.subTest(moments="noted" if noted is not None else "of the field term", method=name):
                    found = quiet(run, spec)
                    np.testing.assert_allclose(found.magnetization_per_site_muB[0], want, atol=tol * np.max(np.abs(want)))
                    np.testing.assert_allclose(found.chi_kubo_tensor_emu_per_mol[0], chi, atol=tol * np.max(np.abs(chi)))

    def test_stochastic_methods(self) -> None:
        """The same random numbers with and without `chi`: the difference is the Van Vleck moment."""
        turned = np.diag([1.7, 1.7, 2.4])
        along = np.array([0.0, 0.0, 7.0])
        want = CHI @ along / ref.CHI_EMU * MU_B
        for unit in UNITS:
            with_part, without = (in_a_field(unit, g=turned, chi=c, field=along) for c in (CHI, np.zeros((3, 3))))
            for name, run, expected in (
                ("sse", lambda s: eq.run_sse_thermodynamics(s, [20.0], n_therm=50, n_sweeps=100, seed=5), want[2]),  # the moment along the field
                ("tpq", lambda s: eq.run_tpq_thermodynamics(s, [20.0], use_u1_sectors=True, ensemble="ctpq", seed=5), want),
                ("metts", lambda s: eq.run_metts_thermodynamics(s, [20.0], n_samples=2, n_warmup=0, seed=5), want),
            ):
                a, b = (np.asarray(quiet(run, s).magnetization_per_site_muB, dtype=float)[0] for s in (with_part, without))
                with self.subTest(unit=unit, method=name):
                    np.testing.assert_allclose(a - b, expected, atol=1e-9)

    def test_ways_to_give_the_field(self) -> None:
        temperature, m = 20.0, moment_of_three_spins(20.0) + VAN_VLECK
        exact = lambda s: eq.run_ftlm_thermodynamics(s, [temperature], method="exact_full").magnetization_per_site_muB[0]
        spec = in_a_field()
        along_y = np.array([0.0, 5.0, 0.0])
        for name, model, want in (
            ("another name of chi", in_a_field(name="chi_vv_emu_per_mol"), m),
            ("field as an energy", dataclasses.replace(spec, mu_b=1.0, B_cubic=tuple(MU_B * FIELD)), m),
            ("copy with another field", dataclasses.replace(spec, B_cubic=tuple(along_y)), moment_of_three_spins(20.0, field=along_y) + CHI @ along_y / ref.CHI_EMU * MU_B),
            ("copy without a field", dataclasses.replace(spec, B_cubic=(0.0, 0.0, 0.0)), np.zeros(3)),
            # definition: without a g factor the field term has g = 1 and the moments have g = 2.
            ("no g factor", in_a_field(g=None), moment_of_three_spins(20.0, g=2 * np.eye(3), on_spins=MU_B * FIELD) + VAN_VLECK),
        ):  # fmt: skip
            with self.subTest(way=name):
                np.testing.assert_allclose(exact(model), want, atol=1e-9)

    def test_noted_field(self) -> None:
        """`B_cubic_T` is a note: a warning names one that is not the field that acts."""
        for noted, warns in ((FIELD, False), (0.5 * FIELD, True)):
            spec = in_a_field()
            spec = SpinModelSpec.from_dict({**spec.to_dict(), "metadata": {**spec.to_dict()["metadata"], "B_cubic_T": noted.tolist()}})
            with self.subTest(noted=noted.tolist()), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                found = eq.run_ftlm_thermodynamics(spec, [20.0], method="exact_full").magnetization_per_site_muB[0]
                np.testing.assert_allclose(found, moment_of_three_spins(20.0) + VAN_VLECK, atol=1e-9)
                self.assertEqual(any("is not the field that acts on the spins" in str(w.message) for w in seen), warns)
        # An Ising moment: the field across its axis does not act on the spins, but on the Van Vleck part. As an energy it needs the note.
        axis = np.diag([0.0, 0.0, 4.0])
        spec = in_a_field(g=axis)
        energies = SpinModelSpec.from_dict({**spec.to_dict(), "mu_b": 1.0, "B_cubic": (MU_B * FIELD).tolist(), "metadata": {**spec.to_dict()["metadata"], "B_cubic_T": FIELD.tolist()}})
        for way, model in ("in T", spec), ("as energies", energies), ("object", energies.to_spin_graph()), ("back", energies.to_spin_graph().to_spec()):
            with self.subTest(ising=way):
                found = eq.run_ftlm_thermodynamics(model, [20.0], method="exact_full").magnetization_per_site_muB[0]
                np.testing.assert_allclose(found, moment_of_three_spins(20.0, g=axis) + VAN_VLECK, atol=1e-9)

    def test_material_model(self) -> None:
        """Two ions with `J S.S`: the moment of the triplet and `chi B`, in closed form. The Van Vleck part was missing."""
        from equipoise.abinitio import AbInitioMaterialModel, CrystalSite, CrystalStructure, ExchangeBond3D

        sites = [CrystalSite(i, f"Ru{i}", "Ru", (0.5 * i, 0.0, 0.0), (2.0 * i, 0.0, 0.0), is_magnetic=True) for i in range(2)]
        crystal, bond = CrystalStructure(np.diag([4.0, 5.0, 6.0]), sites), ExchangeBond3D(0, 1, (0, 0, 0), np.eye(3))
        model = AbInitioMaterialModel("two ions", crystal, exchange_bonds=[bond], g_tensors={}, van_vleck_chi_emu_per_mol=CHI)
        field, temperature = 10.0, 20.0
        levels = np.array([0.25 - 2.0 * MU_B * field * m for m in (-1, 0, 1)] + [-0.75])
        weights = np.exp(-levels / (KB * temperature))
        spins = 2.0 * (weights[2] - weights[0]) / np.sum(weights) / 2  # g = 2 and two ions
        spec = model.to_spin_spec(bc=("open",) * 3, B_field_T=(0.0, 0.0, field))
        want = np.array([0.0, 0.0, spins]) + CHI @ [0.0, 0.0, field] / ref.CHI_EMU * MU_B
        found = eq.run_ftlm_thermodynamics(spec, [temperature], method="exact_full").magnetization_per_site_muB[0]
        np.testing.assert_allclose(found, want, atol=1e-9)
        # Each ion with a g tensor of its own
        tensors, field = [G, np.array([[1.2, 0.0, -0.4], [0.2, 2.9, 0.0], [0.0, 0.5, 1.7]])], FIELD
        model = AbInitioMaterialModel("two ions", crystal, exchange_bonds=[bond], g_tensors=dict(enumerate(tensors)), van_vleck_chi_emu_per_mol=CHI)
        cluster = ref.SpinCluster(2, [(0, 1, np.eye(3))], np.array([MU_B * field @ g for g in tensors]))
        moments = [sum(g[a, b] * cluster.spin(i, b) for i, g in enumerate(tensors) for b in range(3)) for a in range(3)]
        want = np.array([ref.thermal_average(cluster.eigh(), m, 1.0 / (KB * temperature)) for m in moments]) / 2
        for way, made in ("graph", model.to_spin_graph), ("specification", model.to_spin_spec):
            with self.subTest(model=way):
                found = quiet(eq.run_ftlm_thermodynamics, made(bc=("open",) * 3, B_field_T=tuple(field)), [temperature], method="exact_full")
                np.testing.assert_allclose(found.magnetization_per_site_muB[0], want + VAN_VLECK, atol=1e-9)


class TestTjObjects(unittest.TestCase):
    """The object of a t-J model, also with its sites in another order (`permuted_sites`)."""

    PLANAR = [[0.0, 0.0], [1.0, 0.0], [1.5, 0.9], [2.4, 1.1]]
    HOPS, EXCHANGE = {(0, 1): 1.0, (1, 2): 0.8, (2, 3): 0.5, (0, 3): 0.3}, {(0, 1): 0.4, (1, 2): 0.3, (2, 3): 0.6}

    def test_van_vleck_moment(self) -> None:
        """With and without `chi`: the difference is `chi B`. An object with permuted sites had lost the field along z."""
        chain = lambda scale: dict(l1=3, l2=1, t=2.0 / scale, J=1.5 / scale)  # noqa: E731
        entries = lambda scale: dict(n_sites=3, custom_hoppings=[(*b, 2.0 / scale) for b in CHAIN], custom_bonds=[(*b, 1.5 / scale) for b in CHAIN])  # noqa: E731
        for unit, given in ("meV", chain), ("K", entries):
            made, scale = [], UNITS[unit]
            for chi in CHI, np.zeros((3, 3)):
                metadata = {"energy_unit": unit, "g_tensor_override": G.tolist(), "operator_dictionary": {"van_vleck_chi_emu_per_mol": chi.tolist()}}
                spec = SpinModelSpec("tj_lattice", mu_b=MU_B / scale, B_cubic=tuple(FIELD), metadata=metadata, **given(scale))
                model = spec.to_tj_model()
                made.append({"specification": spec, "object": model, "back": model.to_spec(), "permuted": model.permuted_sites([1, 0, 2])})
            made[0]["permuted, back"], made[1]["permuted, back"] = (m["permuted"].to_spec() for m in made)
            for way in made[0]:
                with self.subTest(unit=unit, model=way):
                    with_part, without = (quiet(eq.run_purification_thermodynamics, m[way], [300.0], chi_max=9, compute_susceptibility=False) for m in made)
                    np.testing.assert_allclose(with_part.magnetization_per_site_muB[0] - without.magnetization_per_site_muB[0], VAN_VLECK, atol=1e-9)

    def test_dynamics_of_a_planar_cluster(self) -> None:
        """`S(q)` against exact diagonalization: positions with two coordinates ended in an error, permuted sites had lost them."""
        from equipoise.tj_model import compute_tj_dynamical_response

        model = tj.Model(4, self.HOPS, self.EXCHANGE, {}, np.zeros(4), np.tile([0.0, 0.0, 0.25], (4, 1)))
        exact = tj.Ground(tj.Space(model, [(2, 1)]), 2, 1).correlations()
        zz = exact["spin_zz_matrix"] - np.outer(exact["site_sz"], exact["site_sz"])  # definition: without the elastic part
        q = np.array([[0.4, 0.3], [1.1, 0.2], [2.0, -1.7]])
        phases = np.exp(1j * q @ np.array(self.PLANAR).T)
        want = np.einsum("qi,ij,qj->q", phases, zz, phases.conj()).real / 4
        self.assertGreater(np.ptp(want), 0.05)
        spec = SpinModelSpec(
            "tj_lattice", n_sites=4, custom_hoppings=[(*b, t) for b, t in self.HOPS.items()], custom_bonds=[(*b, j) for b, j in self.EXCHANGE.items()],
            site_positions=self.PLANAR, n_up=2, n_down=1, hz=0.25,
        )  # fmt: skip
        flat = dataclasses.replace(spec, site_positions=[[x, y, 0.0] for x, y in self.PLANAR])
        model = spec.to_tj_model()
        for way, m in (("planar", spec), ("three coordinates", flat), ("object", model), ("back", model.to_spec()), ("permuted", model.permuted_sites([2, 0, 3, 1]))):
            with self.subTest(model=way):
                found = compute_tj_dynamical_response(m, q, np.linspace(0.1, 4.0, 5))
                np.testing.assert_allclose(found["static_structure_factor"], want, atol=1e-9)

    def test_lattice_with_given_positions(self) -> None:
        """Positions given for a lattice are those of the object and of the specification made from it again: S(q) at a general q depends on them."""
        from equipoise.tj_model import compute_tj_dynamical_response

        places = [[0.0, 0.0], [1.3, 0.1], [2.1, -0.2]]
        q = np.array([[0.9, 0.4], [2.3, -0.6]])
        found = {}
        for name, given in (("given", {"site_positions": places}), ("by default", {})):
            spec = SpinModelSpec("tj_lattice", l1=3, l2=1, t=1.0, J=0.4, n_up=1, n_down=1, **given)
            model = spec.to_tj_model()
            for way, m in (("specification", spec), ("object", model), ("back", model.to_spec())):
                found[name, way] = compute_tj_dynamical_response(m, q, np.linspace(0.1, 4.0, 5))["static_structure_factor"]
            np.testing.assert_allclose(np.asarray(model.to_spec().to_tj_model().positions)[:, :2], places if given else [[i, 0.0] for i in range(3)], atol=1e-12)
        for (name, way), values in found.items():
            with self.subTest(positions=name, model=way):
                np.testing.assert_allclose(values, found[name, "specification"], atol=1e-10)
        self.assertGreater(np.abs(found["given", "back"] - found["by default", "back"]).max(), 0.01)  # negative control

    def test_field_handed_back_to_a_specification(self) -> None:
        """An object has the field on its spins along x and z. A specification made from it has the given field, or a changed one on the given axes."""
        spec = SpinModelSpec("tj_lattice", l1=3, l2=1, t=2.0, J=1.5, mu_b=MU_B, B_cubic=tuple(FIELD), metadata={"g_tensor_override": G.tolist()})
        back = spec.to_tj_model().to_spec()
        self.assertEqual((back.mu_b, back.B_cubic, back.metadata["g_tensor_override"]), (MU_B, tuple(FIELD), G.tolist()))
        changed = spec.to_tj_model()
        changed.hz, changed.site_hz = 3.0 * changed.hz, 3.0 * changed.site_hz
        on_spins = MU_B * FIELD @ G * [1.0, 1.0, 3.0]
        np.testing.assert_allclose(changed.to_spec().B_cubic, on_spins, atol=1e-12)  # definition: without `mu_b` and g, in the unit of the couplings
        exact = tj.Model(3, dict.fromkeys(CHAIN, 2.0), dict.fromkeys(CHAIN, 1.5), {}, np.zeros(3), np.tile(on_spins, (3, 1)))
        one_each = lambda occupied: all(occupied[2 * i] + occupied[2 * i + 1] <= 1 for i in range(3))  # noqa: E731
        electrons = ref.FockModel(6, exact.terms(), one_each)
        spins = [electrons.operator([term for i in range(3) for term in ref.fermion_spin(2 * i, 2 * i + 1, a)]) for a in range(3)]
        want = G @ [ref.thermal_average(electrons.eigh(), s, 1.0 / (KB * 30.0)) for s in spins] / 3
        for way, model in ("object", changed), ("specification", changed.to_spec()):
            with self.subTest(way):
                found = quiet(eq.run_purification_thermodynamics, model, [30.0], chi_max=9, compute_susceptibility=False)
                np.testing.assert_allclose(found.magnetization_per_site_muB[0], want, atol=1e-4 * np.linalg.norm(want))

    def test_dm_on_hoppings_that_cancel(self) -> None:
        """The exchange follows from the total hopping `4 t^2 / U`: where this is zero, `D` does not act either."""
        hops = [(0, 1, 1.0), (1, 2, 0.7), (1, 2, -0.7), (2, 3, 0.6), (2, 3, 0.3)]
        spec = SpinModelSpec("tj_lattice", n_sites=4, custom_hoppings=hops, U_parent=8.0, Dm=(0.0, 0.0, 0.4), n_up=2, n_down=1)
        total, d = {(0, 1): 1.0, (2, 3): 0.9}, np.array([0.0, 0.0, 0.4])  # definition: `D` acts once for each entry of the list
        exact = tj.Model(4, total, {b: 4 * t * t / 8.0 for b, t in total.items()}, {}, np.zeros(4), np.zeros((4, 3)), dm={(0, 1): d, (2, 3): 2 * d})
        energy = tj.Ground(tj.Space(exact, [(2, 1)]), 2, 1).energy
        self.assertAlmostEqual(run_experiment(spec, solver="ed", compute_gap=False)["observables"]["energy"], energy, places=8)

    def test_lattice_with_sites_in_another_order(self) -> None:
        """The rungs and in-plane bonds, couplings and field stay those of the lattice; the results of each site move with it."""
        for given in (
            dict(l1=3, l2=1, n_layers=2, t_perp=0.6, bc_x="open", metadata={"layer_fields": [0.2, 0.1]}),
            dict(l1=3, l2=2, bc_x="open", bc_y="open", vacancy_sites=(2,)),
        ):
            model = SpinModelSpec("tj_lattice", J=0.4, hz=0.3, **given).to_tj_model()
            order = [3, 0, 4, 2, 1, 5][: model.n_sites]
            want, found = (m.exact_sector_ed(compute_gap=False) for m in (model, model.permuted_sites(order)))
            compared = 0
            for name, value in want.items():
                if name in ("half_cut_entropy", "lanczos_iters", "elapsed_s") or "bond_matrix" in name or not isinstance(value, (int, float, list)):
                    continue  # the cut and the matrices of the bonds follow the numbering
                with self.subTest(given=given, value=name):
                    a, b, n = np.array(value, dtype=float), np.array(found[name], dtype=float), model.n_sites
                    a = a[np.ix_(order, order)] if a.shape == (n, n) else a[order] if a.shape == (n,) else a
                    np.testing.assert_allclose(b, a, atol=1e-8)
                    compared += 1
            self.assertGreater(compared, 40)


class TestStepsOfTheCooling(unittest.TestCase):
    """The steps in the inverse temperature of the tensor-network route follow the energies of one site too, not only t and J."""

    def test_large_energies_of_a_site(self) -> None:
        """Chemical potential, potentials of the sites, a field and interactions V n_i n_j of 15 to 20 J. Negative control: the steps of J alone."""
        from equipoise.tj_model import TJLatticeModel, run_tj_thermodynamics

        whole, temperatures = TJLatticeModel.to_extracted_purification_hamiltonian, [30.0, 100.0]

        def of_the_exchange(model, **options):
            return dataclasses.replace(whole(model, **options), energy_scale_typical_meV=1.0)

        bond = {(0, 1): 1.0}
        for given, eps, h, v in (
            (dict(mu=-20.0), (20.0, 20.0), 0.0, 0.0),
            (dict(mu=20.0), (-20.0, -20.0), 0.0, 0.0),
            (dict(mu=1.0, hz=20.0), (-1.0, -1.0), 20.0, 0.0),
            (dict(metadata={"onsite_potentials": [-15.0, 20.0]}), (-15.0, 20.0), 0.0, 0.0),
            (dict(mu=0.5, V=20.0), (-0.5, -0.5), 0.0, 20.0),
            (dict(mu=-0.5, V=-20.0), (0.5, 0.5), 0.0, -20.0),
        ):
            space = tj.Space(tj.Model(2, bond, bond, {(0, 1): v}, np.array(eps), np.tile([0.0, 0.0, h], (2, 1))), tj.all_sectors(2))
            exact = [tj.Thermal(space, t, 1.0, 2.0).values() for t in temperatures]
            want = np.array([[x[k] for x in exact] for k in ("chi", "c", "density")])
            spec = SpinModelSpec("tj_lattice", l1=2, l2=1, J=1.0, t=1.0, n_up=1, n_down=1, **given)

            def error():
                r = quiet(run_tj_thermodynamics, spec, temperatures, method="purification", ensemble="grand_canonical", compute_pairing=False)
                found = np.array([r.chi_spin_zz_emu_per_mol, r.specific_heat_J_per_mol_K, r.electron_density_per_site])
                return float(np.max(np.abs(found / want - 1.0)))

            with self.subTest(given=given):
                self.assertLess(error(), 2.0e-4)  # ref: own sum over all states
                with mock.patch.object(TJLatticeModel, "to_extracted_purification_hamiltonian", of_the_exchange):
                    self.assertGreater(error(), 3.0e-3)


class TestElectronLattice(unittest.TestCase):
    def test_symmetry_solver_with_positions(self) -> None:
        """The positions of the sites were taken as those of the modes, twice as many: an error of NumPy."""
        from equipoise.symmetry import SymmetryReducedSolver

        hops, places = [(0, 1, 1.0), (1, 2, 0.8)], [[0.0, 0.0], [1.0, 0.0], [1.5, 0.9]]
        for spinful, spins in (True, 2), (False, 1):
            terms = [x for i, j, t in hops for s in range(spins) for x in ref.hop(spins * i + s, spins * j + s, -t)]
            terms += [(3.0, ref.number(2 * i) + ref.number(2 * i + 1)) for i in range(3)] if spinful else []
            want = ref.FockModel(3 * spins, terms).eigh()[0]
            for positions in None, places, [[*x, 0.0] for x in places]:
                with self.subTest(spinful=spinful, positions=positions):
                    given = dict(n_sites=3, custom_hoppings=hops, site_positions=positions, metadata={"spinful": spinful}, **({"U": 3.0} if spinful else {}))
                    found = quiet(lambda: SymmetryReducedSolver(SpinModelSpec("custom_fermion_lattice", **given)).full_spectrum_meV())
                    np.testing.assert_allclose(np.sort(np.ravel(found)), want, atol=1e-10)


class TestDownfoldedModels(unittest.TestCase):
    def test_field_on_a_cubic_ion(self) -> None:
        """
        Three Ni2+ ions in cubic surroundings: the energy does not depend on the direction of the field. Along z it was that of
        the sector S^z = 0, i.e. the one without a field.
        """
        stages = [
            {"stage": "single_ion", "shell": "Ni2+", "crystal_field": {"ten_Dq": 1400.0}, "soc": 53.3, "U": 4500.0, "hund": 800.0},
            {"stage": "project", "keep": "triplet"},
            {"stage": "exchange", "method": "second_order_sw", "bonds": {"z": {"angle": 180, "t_sigma": 124.3}}},
        ]
        lattice = {"stage": "lattice", "family": "spin1_haldane_chain", "n_sites": 3, "boundary": "open", "solver": "ed", "compute_gap": False}
        energies = []
        for axis in range(3):
            out = quiet(eq.run_downfolding_pipeline, [*stages, {**lattice, "B_cubic_T": tuple(9.7 * np.eye(3)[axis])}])
            spec = out.lattice_spec
            g = np.array(spec.metadata["operator_dictionary"]["g_tensor"])
            exchange, squares = ([(*b, x) for b in CHAIN] for x in (spec.J * np.eye(3), spec.J * spec.beta_bq))
            cluster = ref.SpinCluster(3, exchange, MU_B * 9.7 * g[axis], two_s=2, biquadratic=squares)
            energies.append(out.lattice_result["observables"]["energy"])
            with self.subTest(axis="xyz"[axis]):
                self.assertAlmostEqual(energies[-1], cluster.eigh()[0][0], delta=1e-6)
                self.assertGreater(abs(energies[-1] - ref.SpinCluster(3, exchange, two_s=2).eigh()[0][0]), 0.5)  # the field matters
        np.testing.assert_allclose(energies, energies[0], atol=1e-8)

    def test_moment_of_a_chain_with_turned_spins(self) -> None:
        """
        The spins of a downfolded chain have the axes of its exchange tensor, the field and the moment those of the crystal. `M = -dF/dB`
        then fixes the g tensor of the moments, also its sign: the second ion has a g tensor with a positive determinant.
        """
        beta, step, field = 1.0 / (KB * 12.0), 0.02, np.array([9.0, 2.0, 5.0])
        for crystal_field, sign in ({"trigonal": -20.0, "tetragonal": 60.0}, -1.0), ({"tetragonal": 400.0, "trigonal": 50.0}, 1.0):
            stages = [
                {"stage": "single_ion", "shell": "t2g5", "crystal_field": crystal_field, "soc": 400.0, "U": 2500.0, "hund": 300.0},
                {"stage": "project", "keep": "lowest_kramers_doublet"},
                {"stage": "exchange", "bonds": {"z": {"angle": 90, "t2": 140.0, "t1": 25.0, "t3": -35.0}}},
            ]

            def model(tesla):
                lattice = {"stage": "lattice", "family": "heisenberg_xyz_chain", "n_sites": 3, "boundary": "open", "B_cubic_T": tuple(tesla)}
                return quiet(eq.run_downfolding_pipeline, [*stages, lattice]).lattice_spec

            def free_energy(tesla):
                spec = model(tesla)
                exchange = np.diag([spec.Jx, spec.Jy, spec.Jz]) + ref.dm_matrix(spec.Dm)
                e = ref.SpinCluster(3, [(*b, exchange) for b in CHAIN], spec.mu_b * np.array(spec.B_cubic)).eigh()[0]
                return e[0] - np.log(np.sum(np.exp(-beta * (e - e[0])))) / beta

            want = np.array([free_energy(field - step * axis) - free_energy(field + step * axis) for axis in np.eye(3)]) / (2 * step * MU_B * 3)
            spec = model(field)
            noted = spec.metadata["operator_dictionary"]
            want += np.array(noted["van_vleck_chi_emu_per_mol"]) @ field / ref.CHI_EMU * MU_B  # not in the energy of the spins
            with self.subTest(crystal_field=crystal_field):
                self.assertGreater(sign * np.linalg.det(noted["g_tensor_signed"]), 0.0)
                self.assertGreater(np.min(np.abs(want)), 0.01)  # all three components matter
                found = quiet(eq.run_ftlm_thermodynamics, spec, [12.0], method="exact_full").magnetization_per_site_muB[0]
                np.testing.assert_allclose(found, want, atol=1e-5)

    def test_copy_with_another_field(self) -> None:
        """The moments follow the field of the copy: `chi B` kept that of the original, also without a field."""
        stages = [
            {"stage": "single_ion", "shell": "t2g5", "crystal_field": {"trigonal": -20.0}, "soc": 400.0, "U": 2500.0, "hund": 300.0},
            {"stage": "project", "keep": "lowest_kramers_doublet"},
            {"stage": "exchange", "bonds": {"z": {"angle": 90, "t2": 140.0, "t1": 25.0, "t3": -35.0}}},
        ]

        def model(tesla):
            lattice = {"stage": "lattice", "family": "heisenberg_xyz_chain", "n_sites": 4, "boundary": "open", "B_cubic_T": (0.0, 0.0, tesla)}
            return quiet(eq.run_downfolding_pipeline, [*stages, lattice]).lattice_spec

        moment = lambda spec: quiet(eq.run_ftlm_thermodynamics, spec, [10.0], method="exact_full").magnetization_per_site_muB[0]
        spec, half = model(10.0), model(5.0)
        self.assertGreater(np.linalg.norm(moment(spec) - moment(half)), 0.1)
        copy = dataclasses.replace(spec, B_cubic=tuple(0.5 * np.array(spec.B_cubic)))
        np.testing.assert_allclose(moment(copy), moment(half), atol=1e-9)
        for without in (dataclasses.replace(spec, B_cubic=None), dataclasses.replace(spec, B_cubic=(0.0, 0.0, 0.0))):
            np.testing.assert_allclose(moment(without), 0.0, atol=1e-9)


class TestUnitOfTheWaveVectors(unittest.TestCase):
    """One wave vector is the same momentum in every solver: all take the same positions of the sites for a family."""

    def test_positions(self) -> None:
        from equipoise.classical_mc import ClassicalSpinLattice
        from equipoise.sectors import SectorDecomposition
        from equipoise.sse_qmc import SSECompiledLattice
        from equipoise.thermo_dynamics import _extract_lattice_geometry

        torus = {"bc_x": "periodic", "bc_y": "periodic"}
        a1, a2 = np.array([-math.sqrt(0.75), -1.5]), np.array([math.sqrt(0.75), -1.5])
        honeycomb, small = ([a * a1 + b * a2 + (0.0, s) for a in range(n) for b in range(2) for s in (0, 1)] for n in (3, 2))  # neighbours at distance 1
        snake = [(0, 0), (0, 1), (1, 1), (1, 0), (2, 0), (2, 1)]  # the order of the sites of a triangular lattice
        layer = {"l1": 3, "l2": 2, **torus}
        models = {
            "Heisenberg honeycomb": (SpinModelSpec("kitaev_heisenberg", J=1.0, K=0.0, **layer), honeycomb, True),
            "J-K-Gamma honeycomb": (SpinModelSpec("jkgamma_j3", J=1.0, K=0.0, Gamma=0.0, J3=0.2, **layer), honeycomb, True),
            "honeycomb with a hole": (SpinModelSpec("kitaev_heisenberg", J=1.0, K=0.0, vacancy_sites=(5,), **layer), honeycomb[:5] + honeycomb[6:], True),
            "Kitaev": (SpinModelSpec("kitaev_honeycomb", Kx=1.0, Ky=1.0, Kz=1.0, l1=2, l2=2, **torus), small, False),
            "triangular": (SpinModelSpec("triangular_2d", l1=3, l2=2, J=1.0), [(a + b / 2, b * math.sqrt(0.75)) for a, b in snake], False),
            "chain": (SpinModelSpec("heisenberg_xyz_chain", n_sites=6, J=1.0), [[float(i)] for i in range(6)], True),
        }
        for name, (spec, want, monte_carlo) in models.items():
            want = np.pad(np.array(want), ((0, 0), (0, 3 - len(want[0]))))
            found = {
                "dynamics": _extract_lattice_geometry(spec, len(want))[0],
                "sectors": SectorDecomposition.from_spec(spec).site_positions,
                "classical Monte Carlo": ClassicalSpinLattice.from_spec(spec).site_positions,
            }
            if monte_carlo:
                found["Monte Carlo"] = SSECompiledLattice.from_spec(spec).site_positions
            for solver, positions in found.items():
                with self.subTest(name, solver=solver):
                    positions = np.pad(np.asarray(positions, dtype=float), ((0, 0), (0, 3 - np.shape(positions)[1])))
                    np.testing.assert_allclose(positions - positions[0], want - want[0], atol=1.0e-12)

    def test_structure_factor_of_a_honeycomb_torus(self) -> None:
        """`S^z(q)` against levels of an own matrix. Monte Carlo and the sectors had the length of a cell as unit of length, and other axes."""
        from equipoise.sectors import InterSectorOperator, SectorDecomposition

        temperature, q = 10.0, np.array([1.3, 0.7])

        def site(a, b):
            return 2 * (2 * (a % 2) + b % 2)

        a1, a2 = np.array([-math.sqrt(0.75), -1.5]), np.array([math.sqrt(0.75), -1.5])
        cells = [(a, b) for a in range(2) for b in range(2)]
        bonds = [(site(a, b), site(*other) + 1, np.eye(3)) for a, b in cells for other in ((a, b), (a + 1, b), (a, b + 1))]
        places = np.array([a * a1 + b * a2 + (0.0, s) for a, b in cells for s in (0, 1)])
        cluster = ref.SpinCluster(8, bonds)
        levels, beta = cluster.eigh(), 1.0 / (KB * temperature)

        def own(positions):
            phases = np.exp(-1.0j * (positions @ q)) / math.sqrt(8.0)
            operator = sum(phase * cluster.spin(i, 2) for i, phase in enumerate(phases))
            return float(ref.thermal_average(levels, operator.conj().T @ operator, beta).real)

        want = own(places)
        cell = np.array([[1.0, 0.0], [0.5, math.sqrt(0.75)]])  # the former unit: cell vectors of length 1
        before = own(np.array([a * cell[0] + b * cell[1] - s * (cell[0] + cell[1]) / 3.0 for a, b in cells for s in (0, 1)]))
        self.assertGreater(abs(before / want - 1.0), 0.1)

        spec = SpinModelSpec("kitaev_heisenberg", l1=2, l2=2, J=1.0, K=0.0, bc_x="periodic", bc_y="periodic")
        sectors = SectorDecomposition.from_spec(spec)
        operator = InterSectorOperator.u1_spin_z_q(sectors, q)
        blocks = [np.linalg.eigh(sector.build_dense_h_meV()) for sector in sectors.sectors]
        lowest = min(energies[0] for energies, _ in blocks)
        weights = [np.exp(-beta * (energies - lowest)) for energies, _ in blocks]
        elements = [(block.src_index, np.abs(block.build_dense_block() @ blocks[block.src_index][1]) ** 2) for block in operator.blocks]
        found = sum(float(values.sum(axis=0) @ weights[k]) for k, values in elements) / sum(float(w.sum()) for w in weights)
        self.assertAlmostEqual(found, want, places=10)

        times = {"t_max_meV_inv": 0.02, "dt_meV_inv": 0.02, "omegas_meV": np.linspace(-6.0, 6.0, 7)}
        run = quiet(eq.run_finite_t_spin_dynamics, spec, [temperature], q_vectors=[q], method="exact_lehmann", observable="spin", **times)
        self.assertAlmostEqual(float(np.asarray(run.wightman_tensor_qt)[0, 2, 2, 0, 0].real), want, places=9)

        run = eq.run_sse_thermodynamics(spec, [temperature], q_vectors=[q], n_therm=1000, n_sweeps=8000, n_bins=20, seed=5)
        error = float(run.equal_time_sq_zz_err[0, 0])
        self.assertLess(error, 0.02 * want)
        self.assertLess(abs(float(run.equal_time_sq_zz[0, 0]) - want), 4.0 * error)
        self.assertGreater(abs(float(run.equal_time_sq_zz[0, 0]) - before), 6.0 * error)

    def test_stiffness_of_a_honeycomb_torus(self) -> None:
        """The stiffness of a layer is the second derivative of the free energy with respect to a twist per length, divided by the area."""
        temperature = 8.0
        a1, a2, up = np.array([-math.sqrt(0.75), -1.5]), np.array([math.sqrt(0.75), -1.5]), np.array([0.0, 1.0])
        bonds = []
        for a in range(2):
            for b in range(2):
                for (c, d), step in (((a, b), up), ((a + 1, b), up + a1), ((a, b + 1), up + a2)):
                    bonds.append((2 * (2 * a + b), 2 * (2 * (c % 2) + d % 2) + 1, step))

        def free_energy(twist):
            tensors = []
            for i, j, step in bonds:
                c, s = math.cos(twist @ step), math.sin(twist @ step)
                tensors.append((i, j, np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])))
            energies = ref.SpinCluster(8, tensors).eigh()[0]
            return energies[0] - KB * temperature * math.log(np.exp(-(energies - energies[0]) / (KB * temperature)).sum())

        h, area = 0.02, 4 * 1.5 * math.sqrt(3.0)  # four cells
        want = [(free_energy(h * e) + free_energy(-h * e) - 2.0 * free_energy(0.0 * e)) / h**2 / area for e in np.eye(2)]
        self.assertAlmostEqual(want[0] / want[1], 1.0, places=6)  # the torus keeps the threefold axis
        spec = SpinModelSpec("kitaev_heisenberg", l1=2, l2=2, J=1.0, K=0.0, bc_x="periodic", bc_y="periodic")
        run = eq.run_sse_thermodynamics(spec, [temperature], n_therm=1000, n_sweeps=8000, n_bins=20, seed=5)
        error = float(run.spin_stiffness_2d_err_meV[0])
        self.assertLess(error, 0.05 * want[0])
        self.assertLess(abs(float(run.spin_stiffness_2d_meV[0]) - want[0]), 4.0 * error)
        self.assertGreater(abs(float(run.spin_stiffness_2d_meV[0]) - 3.0 * want[0]), 6.0 * error)  # control: cells of length 1 in the area only


class TestSourceSitesOfTheDynamics(unittest.TestCase):
    """By default the correlation functions are means over all sites of a lattice, in whatever way its sites were made different."""

    TEMPERATURE = 12.0  # K

    def mean(self, model, **options):
        """Mean of <S^z(t) S^z(0)> over the source sites of a run, its times, and the numbers of its source sites and of all its sites."""
        options = {"chi_cool": 9, "chi_dyn": 9, "t_max_meV_inv": 0.4, "dt_meV_inv": 0.1, "eta_broadening_meV": 7.5, "omegas_meV": [0.0, 1.0], **options}
        run = quiet(eq.run_finite_t_spin_dynamics, model, [self.TEMPERATURE], method="barthel_tfd", observable="spin", nmr_isotope=None, **options)
        in_space = run.wightman_tensor_spacetime[0, 2, 2]
        of_sites = [in_space[k, :, site] for k, site in enumerate(run._sources_of_the_rates)]
        return np.mean(of_sites, axis=0), run.times_meV_inv, (len(of_sites), in_space.shape[-1])

    def test_three_layers(self) -> None:
        """
        Columns of three t-J sites without bonds between them. The middle site has two neighbours, the others have one: the mean over two
        sites in the centre of the lattice, one of them in the middle layer, is another one (negative control).
        """
        exchange, modes, terms = 3.0, [(2 * k, 2 * k + 1) for k in range(3)], []
        for k in (0, 1):
            terms += ref.exchange(modes[k], modes[k + 1], exchange) + ref.density_density(modes[k], modes[k + 1], -0.25 * exchange)
        fock = ref.FockModel(6, terms, lambda n: all(n[2 * k] + n[2 * k + 1] < 2 for k in range(3)))
        energies, vectors = fock.eigh()
        weights = np.exp(-(energies - energies[0]) / (KB * self.TEMPERATURE))
        weights /= np.sum(weights)
        elements = [np.abs(vectors.conj().T @ fock.operator(ref.fermion_spin(*modes[k], 2)) @ vectors) ** 2 for k in range(3)]
        plane = {"l1": 3, "l2": 1, "t": 0.0, "t_perp": 0.0, "J": 0.0, "J_perp": exchange, "bc_x": "periodic"}
        for name, given in (("l3", {"family": "tj_lattice", "l3": 3}), ("n_layers", {"family": "tj_lattice", "n_layers": 3}), ("name", {"family": "trilayer_tj"})):
            spec = SpinModelSpec(**given, **plane)
            for model in (spec, spec.to_tj_model()):
                found, times, _ = self.mean(model)
                phases = np.exp(1j * np.outer(times, energies))
                own = np.array([np.sum((phases * weights) @ x * phases.conj(), axis=1) for x in elements])
                with self.subTest(given=name, model=type(model).__name__):
                    np.testing.assert_allclose(found, np.mean(own, axis=0), atol=2.0e-5)
                    self.assertGreater(float(np.max(np.abs(np.mean(own[:2], axis=0) - np.mean(own, axis=0)))), 1.0e-2)

    def test_potentials_of_single_sites(self) -> None:
        """Sites on their own, whose potentials give their moments in closed form. Negative control: two sites in the centre of the ring."""
        ring, steps, step = {"l1": 10, "l2": 1, "t": 0.0, "J": 0.0, "bc_x": "periodic"}, -0.4 * np.arange(10.0), np.where(np.arange(10) == 5, -4.0, 0.0)
        in_notes = SpinModelSpec("tj_lattice", metadata={"onsite_potentials": steps.tolist()}, **ring)
        impurity = SpinModelSpec("tj_lattice", impurity_site=5, V_imp=-4.0, **ring)
        for name, spec, potentials in (("notes", in_notes, steps), ("impurity", impurity, step)):
            filled = 2.0 * np.exp(-potentials / (KB * self.TEMPERATURE))
            moments = 0.25 * filled / (1.0 + filled)
            for model in (spec, spec.to_tj_model()):
                with self.subTest(given=name, model=type(model).__name__):
                    self.assertAlmostEqual(self.mean(model, chi_cool=2, chi_dyn=2)[0][0].real / np.mean(moments), 1.0, delta=1.0e-3)
                    self.assertGreater(abs(np.mean(moments[4:6]) / np.mean(moments) - 1.0), 0.01)

    def test_lattices_that_repeat_themselves(self) -> None:
        """Two sites stand for all others of a uniform ring, not for those of a ring with a hole or of one that is given as a list of bonds."""
        uniform, hole = (SpinModelSpec("tj_lattice", l1=10, l2=1, t=0.0, J=0.0, mu=0.3, bc_x="periodic", vacancy_sites=gone) for gone in ((), (3,)))
        for name, model, few in (
            ("uniform", uniform, True),
            ("uniform, object", uniform.to_tj_model(), True),
            ("hole", hole, False),
            ("hole, object", hole.to_tj_model(), False),
            ("other order", uniform.to_tj_model().permuted_sites(range(10)[::-1]), False),
        ):
            sources, sites = self.mean(model, chi_cool=2, chi_dyn=2)[2]
            self.assertEqual(sources, 2 if few else sites, name)


class TestNamesAndUnits(unittest.TestCase):
    def test_names_of_the_observable(self) -> None:
        """`moment`, `dipole` and `mu_b` meant the bare spins in some functions, i.e. a susceptibility four times too small."""
        from equipoise.symmetry import SymmetryReducedSolver
        from equipoise.thermo_dynamics import exact_lehmann_dynamical_spin_correlations, run_finite_t_spin_dynamics

        spec, temperature = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, J=1.0, hz=0.3), 20.0
        cluster = ref.SpinCluster(4, [(i, i + 1, np.eye(3)) for i in range(3)], [0.0, 0.0, 0.3])
        s_z = cluster.moment(2, np.eye(3))
        spins = ref.CHI_EMU * ref.kubo_susceptibility(cluster.eigh(), s_z, s_z, 1.0 / (KB * temperature)) / 4
        for name, run in (
            ("exact", lambda **k: exact_lehmann_dynamical_spin_correlations(spec, [temperature], **k).chi_kubo_sum_rule_emu_per_mol[0][2]),
            ("sectors", lambda **k: SymmetryReducedSolver(spec).solve_dynamical_correlations([temperature], **k).chi_kubo_sum_rule_emu_per_mol[0][2]),
            ("tensor network", lambda **k: run_finite_t_spin_dynamics(spec, [temperature], t_max_meV_inv=0.2, dt_meV_inv=0.1, **k).chi_kubo_sum_rule_emu_per_mol[0][2]),
        ):  # fmt: skip
            for observable, factor in (("magnetic_moment", 4.0), ("moment", 4.0), ("dipole", 4.0), ("mu_B", 4.0), ("Magnetization", 4.0), ("spin", 1.0), ("S", 1.0), (None, 4.0)):
                with self.subTest(function=name, observable=observable):
                    found = quiet(run, **({} if observable is None else {"observable": observable}))
                    self.assertAlmostEqual(found / (factor * spins), 1.0, delta=1e-4)
            with self.assertRaisesRegex(ValueError, "Unknown observable 'charge'"):
                quiet(run, observable="charge")

    def test_spin_waves_in_the_unit_of_the_couplings(self) -> None:
        """A ferromagnetic ring in a field: E = -10 K 4 / 4 - 2 K 4 / 2, and the lowest magnon costs the field."""
        spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=4, bc_x="periodic", J=-10.0, hz=2.0, metadata={"energy_unit": "K"})
        for solver in ("ed", "lswt"):
            obs = run_experiment(spec, solver=solver)["observables"]
            with self.subTest(solver=solver):
                self.assertAlmostEqual(obs["energy"], -14.0, delta=1e-8)
                self.assertAlmostEqual(obs["gap"], 2.0, delta=1e-6)


def energy(model, solver="ed", **options):
    return quiet(run_experiment, model, solver=solver, compute_gap=False, **options)["observables"]["energy"]


def open_chain(sites, removed=(), field=0.0):
    """Ground energy of the spin-1/2 chain `sum S.S - field S^z` on the sites that are left."""
    bonds = [(i, i + 1, np.eye(3)) for i in range(sites - 1)]
    return float(ref.SpinCluster(sites, bonds, [0.0, 0.0, field], vacancies=removed).eigh()[0][0])


class TestInputsOfASpecification(unittest.TestCase):
    CHAIN = dict(family="heisenberg_xyz_chain", J=1.0, bc_x="open")

    def test_collections_that_change_or_run_out(self) -> None:
        """A set that grew afterwards, or an iterator that was read once, gave a copy other removed sites."""
        from equipoise.plateaus import scan_field_magnetization

        removed, specs, right = set(), [], []
        for site in (1, 4, 2):
            removed.add(site)
            specs.append(SpinModelSpec(**self.CHAIN, n_sites=8, vacancy_sites=removed))
            right.append(open_chain(8, tuple(removed)))
        self.assertGreater(min(abs(np.diff(right))), 0.1)
        once = SpinModelSpec(**self.CHAIN, n_sites=4, vacancy_sites=map(int, "1".split(",")))
        for spec, want in (*zip(specs, right), (once, open_chain(4, (1,)))):
            copies = dict(itself=spec, copy=dataclasses.replace(spec), scan=spec.with_param("J", 1.0), file=SpinModelSpec.from_dict(json.loads(json.dumps(spec.to_dict()))))
            for name, model in copies.items():
                with self.subTest(removed=spec.vacancy_sites, model=name):
                    self.assertAlmostEqual(energy(model), want, delta=1e-9)
            self.assertAlmostEqual(scan_field_magnetization(spec, [0.0])["energies"][0], want, delta=1e-9)
        for given in ({1}, frozenset({1}), range(1, 2), (1,), [1], np.array([1])):
            as_text = json.dumps(dataclasses.asdict(SpinModelSpec(**self.CHAIN, n_sites=4, vacancy_sites=given)))
            self.assertAlmostEqual(energy(SpinModelSpec.from_dict(json.loads(as_text))), open_chain(4, (1,)), delta=1e-9)
        layers = dict(family="tj_lattice", l1=2, l2=1, n_layers=2)
        spec = SpinModelSpec(**layers, layer_potentials=map(float, "0 2".split()))
        self.assertAlmostEqual(energy(dataclasses.replace(spec)), energy(SpinModelSpec(**layers, layer_potentials=(0.0, 2.0))), delta=1e-10)

    def test_lists_given_as_arrays(self) -> None:
        """Bonds, hoppings and positions as NumPy arrays mean the same as lists, in every solver and in a file (the dynamics raised an error)."""
        bonds, places = [[0, 1, 1.0], [1, 2, 0.5], [2, 3, 0.7]], [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [2.0, 1.0]]
        spins = [
            SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=form(bonds), site_positions=form(places), sublattice_labels=form([0, 1, 0, 1]))
            for form in (list, np.array)
        ]
        electrons = [
            SpinModelSpec("custom_fermion_lattice", n_sites=4, custom_hoppings=form(bonds), site_positions=form(places), metadata={"spinful": True})
            for form in (list, np.array)
        ]
        self.assertIs(type(spins[1].site_positions), list)
        for given, as_array in (spins, electrons):
            energies = [quiet(run_experiment, s, solver="ed")["observables"]["energy"] for s in (given, as_array)]
            self.assertAlmostEqual(energies[0], energies[1], delta=1.0e-10)
            back = SpinModelSpec.from_dict(json.loads(json.dumps(as_array.to_dict())))
            self.assertEqual((back.site_positions, back.to_dict()), (given.site_positions, as_array.to_dict()))
        options = dict(method="exact_lehmann", q_vectors=[[0.3, 0.1]], omegas_meV=[0.0, 1.0], source_sites="all")
        lists, arrays = (quiet(eq.run_finite_t_spin_dynamics, s, [10.0], **options).sqw_total for s in spins)
        np.testing.assert_allclose(arrays, lists, rtol=1.0e-12)
        straight = [[float(i), 0.0] for i in range(4)]  # negative control: the positions count
        other = quiet(eq.run_finite_t_spin_dynamics, dataclasses.replace(spins[1], site_positions=np.array(straight)), [10.0], **options)
        self.assertGreater(np.abs(other.sqw_total / lists - 1.0).max(), 0.01)

    def test_inputs_set_afterwards(self) -> None:
        """`spec.hz = 3.0` changed the attribute and not the model, or the model and not the record of its inputs."""
        for given, name, value in (
            (dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0), "hz", 3.0),
            (dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0), "J_dimer", 2.0),
            (dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0), "boundary", "periodic"),
            (dict(family="spin1_haldane_chain", n_sites=3, J=1.0), "D", 0.7),
            (dict(family="shastry_sutherland_2d", l1=1, l2=1, J=1.0), "J_inter", 1.5),
            (dict(family="kitaev_honeycomb", l1=2, l2=2), "hz", 3.0),
            (dict(family="hubbard_1d", n_sites=3, U=4.0, n_up=2, n_down=1), "hz", 3.0),
        ):
            spec, inputs = SpinModelSpec(**given), {**given, name: value}
            if name == "J_dimer":
                del inputs["J"]  # another name of it, which the later value replaces
            before, want = energy(spec), energy(SpinModelSpec(**inputs))
            setattr(spec, name, value)
            with self.subTest(given=given, name=name):
                self.assertGreater(abs(want - before), 0.05)
                self.assertAlmostEqual(energy(spec), want, delta=1e-9)
                self.assertAlmostEqual(energy(SpinModelSpec.from_dict(spec.to_dict())), want, delta=1e-9)
                if given["family"] == "heisenberg_xyz_chain" and name == "hz":
                    self.assertAlmostEqual(want, 3 / 4 - 4 * 3.0 / 2, delta=1e-9)  # analytic: all spins along the field
        with self.assertRaisesRegex(ValueError, "vacancy site 3 out of range"):
            spec.vacancy_sites = (3,)
        self.assertEqual(spec.vacancy_sites, ())
        self.assertAlmostEqual(energy(spec), want, delta=1e-12)

    def test_potential_of_the_inner_layer(self) -> None:
        """`delta_eps_inner` changed by `with_param` acts, also where `layer_potentials` were given (documented there)."""
        given = dict(family="trilayer_tj", l1=2, l2=1, n_up=1, n_down=1)
        spec = SpinModelSpec(**given, layer_potentials=(1.0, 0.3, 0.5))
        want = energy(SpinModelSpec(**given, layer_potentials=(0.0, 0.2, 0.0)))
        self.assertGreater(abs(energy(spec) - want), 0.1)
        self.assertAlmostEqual(energy(spec.with_param("delta_eps_inner", 0.2)), want, delta=1e-9)

    def test_stated_potential_of_the_inner_layer(self) -> None:
        """Results state the difference of the potentials that acts, also where it follows from `layer_potentials` (0 was stated in Python)."""
        for potentials, want in (((1.0, 0.3, 0.5), -0.45), ((0.2, 0.2, 0.2), 0.0), ((0.5, 0.1), 0.0), ((0.0, 1.0, 2.0, 0.4), 1.3), (None, -0.4)):
            given = {"delta_eps_inner": -0.4, "n_layers": 3} if potentials is None else {"layer_potentials": potentials, "n_layers": len(potentials)}
            spec = SpinModelSpec("multilayer_hubbard_2d", l1=2, l2=1, n_up=1, n_down=1, U=4.0, **given)
            for solver, cpp in (("ed", False), ("mps", False), ("mps", True)):
                if cpp and not HAS_CPP:
                    continue
                with self.subTest(potentials=potentials, solver=solver, cpp=cpp):
                    out = run_experiment(spec, solver=solver, compute_gap=False, chi_max=16, n_sweeps=2, n_trials=1, use_cpp=cpp)
                    self.assertAlmostEqual(out["observables"]["delta_eps_inner"], want, delta=1e-12)

    def test_changes_that_replace_other_inputs(self) -> None:
        """A new number of holes acts beside a given number of electrons, a new `U` beside one for each site, a new size beside the name."""
        three_layers = 0.8 * math.sqrt(2.0)  # definition: t_perp = 0.8 t if it is not given
        holes = SpinModelSpec("tj_lattice", l1=2, l2=1, n_up=1, n_down=1, J=0.5).with_param("n_holes", 1)
        dimer = dict(family="custom_fermion_lattice", n_sites=2, custom_hoppings=[(0, 1, 1.0)])
        repulsion = SpinModelSpec(**dimer, n_up=1, n_down=1, metadata={"U_onsite": [4.0, 4.0]}).with_param("U", 1.0)
        layers = dataclasses.replace(SpinModelSpec("bilayer_tj", l1=1, l2=1, n_up=1, n_down=0), n_layers=3)
        legs = dataclasses.replace(SpinModelSpec("hubbard_2leg", l1=2, n_up=1, n_down=0, bc_x="open", bc_y="open"), l2=3)
        for name, spec, want in (
            ("holes", holes, -1.0),  # analytic: one electron on two sites
            ("U", repulsion, 0.5 - math.sqrt(0.25 + 4.0)),  # analytic: the Hubbard dimer, U / 2 - sqrt(U^2 / 4 + 4 t^2)
            ("layers", layers, -three_layers),  # analytic: one electron on three sites in a row
            ("legs", legs, -1.0 - math.sqrt(2.0)),  # analytic: 2 x 3 sites
            ("potential of an orbital", SpinModelSpec(**{**dimer, "custom_hoppings": [(0, 1, 1.0), (0, 0, 0.7)]}, n_up=1, n_down=0), -0.35 - math.sqrt(0.35**2 + 1.0)),
        ):  # fmt: skip
            with self.subTest(change=name):
                self.assertAlmostEqual(energy(spec), want, delta=1e-9)
        spec = SpinModelSpec("custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, 1.0)])
        spec.custom_bonds[0] = (0, 1, 3.0)  # an entry changed in place counts, in the model and in its copies
        for model in (spec, dataclasses.replace(spec), spec.with_param("hz", 0.0), SpinModelSpec.from_dict(spec.to_dict())):
            self.assertAlmostEqual(energy(model), -0.75 * 3.0, delta=1e-9)

    def test_values_per_site_that_is_left(self) -> None:
        """The variance of the energy per spin squared, and the energies of the sweeps per spin."""
        from equipoise.frame_benchmark import FrameCandidateSpec, benchmark_frames
        from equipoise.frames import run_framed_experiment
        from equipoise.stm import Root, Snapshot

        spec = SpinModelSpec("heisenberg_xyz_chain", n_sites=8, J=1.0, vacancy_sites=(0,))
        out = run_experiment(spec, solver="mps", chi_max=3, n_sweeps=3, n_trials=1, compute_gap=False)
        obs, sweeps = out["observables"], Snapshot(Root()["active"]).sweep_energies
        self.assertGreater(obs["energy_variance"], 1e-3)  # a small bond dimension
        self.assertAlmostEqual(out["certificate"]["energy_variance_per_spin2"], obs["energy_variance"] / 7**2, delta=1e-9)
        self.assertAlmostEqual(obs["energy_per_spin"], obs["energy"] / 7, delta=1e-9)
        self.assertGreater(len(sweeps), 0)
        self.assertAlmostEqual(sweeps[-1], obs["energy"] / 7, delta=1e-6)
        electrons = SpinModelSpec("hubbard_1d", n_sites=5, U=4.0, n_up=2, n_down=2, vacancy_sites=(4,))
        for model, units, modes in ((spec, 7, 7), (electrons, 4, 8)):
            settings = dict(chi_max=3, n_sweeps=3, n_trials=1, seed=3)
            framed = run_framed_experiment(model, frame="identity", post_solver="mps", **settings)["observables"]["energy_variance"]
            candidates = ["mps", FrameCandidateSpec("in a frame", "mps", frame="identity")]
            found = benchmark_frames(model, candidates=candidates, include_ed_reference=False, include_equal_time_mps=False, **settings)
            for run in found["candidates"]:
                with self.subTest(model=model.family, run=run["name"]):
                    self.assertEqual(run["unit_count"], units)
                    self.assertAlmostEqual(run["energy_per_unit"], run["energy"] / units, delta=1e-8)
            self.assertGreater(framed, 1e-3)
            self.assertAlmostEqual(found["candidates"][-1]["energy_variance_per_spin2"], framed / modes**2, delta=1e-9)

    def test_subclasses_and_tuples(self) -> None:
        @dataclasses.dataclass
        class Noted(SpinModelSpec):
            note: str = ""

        given, want = dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0), open_chain(4)
        spec = Noted(**given, note="text")
        self.assertEqual(spec.to_dict()["family"], "heisenberg_xyz_chain")
        for model in (spec, SpinModelSpec(*dataclasses.astuple(SpinModelSpec(**given)))):
            self.assertAlmostEqual(energy(model), want, delta=1e-9)

    def test_numbers_that_are_not_finite(self) -> None:
        """NaN gave an energy of NaN, or an error of the linear algebra."""
        bonds = [(0, 1, 1.0), (1, 2, float("nan"))]
        for given in (
            dict(self.CHAIN, n_sites=3, J=float("nan")), dict(self.CHAIN, n_sites=3, hz=float("inf")), dict(self.CHAIN, n_sites=3, Dm=(0.0, 0.0, float("nan"))),
            dict(family="hubbard_1d", n_sites=2, U=float("nan")), dict(family="tj_lattice", l1=2, l2=1, J=float("-inf")),
            dict(family="custom_spin_lattice", n_sites=3, custom_bonds=bonds),
        ):  # fmt: skip
            with self.subTest(given=given), self.assertRaisesRegex(ValueError, "is not a finite number"):
                SpinModelSpec(**given)

    def test_model_objects(self) -> None:
        """Every function that takes a specification takes an object with `to_spec()`, too; anything else is refused by name."""
        from equipoise.plateaus import scan_field_magnetization

        bonds = [(0, 1, 1.0), (1, 2, 0.5), (2, 3, 1.0)]
        spec = SpinModelSpec("custom_spin_lattice", n_sites=4, custom_bonds=bonds)
        want = float(ref.SpinCluster(4, [(i, j, x * np.eye(3)) for i, j, x in bonds]).eigh()[0][0])
        for model in (spec, spec.to_dict(), spec.to_spin_graph()):
            with self.subTest(model=type(model).__name__):
                self.assertAlmostEqual(energy(model), want, delta=1e-9)
                self.assertAlmostEqual(scan_field_magnetization(model, [0.0])["energies"][0], want, delta=1e-9)
                self.assertTrue(np.isfinite(eq.run_purification_thermodynamics(model, [30.0], chi_max=16).internal_energy_per_site_meV[0]))
        with self.assertRaisesRegex(TypeError, "Expected a SpinModelSpec, a dictionary of its inputs or a model object"):
            run_experiment(3.0)

    def test_shown_coupling(self) -> None:
        """The `J` that a specification shows is the one of the model."""
        for u, j in ((0.0, 0.4), (-2.0, 0.4), (8.0, 0.5)):  # definition: 4 t^2 / U where U > 0 was given, else 0.4
            spec = SpinModelSpec("tj_lattice", l1=2, l2=1, U=u)
            self.assertEqual([spec.J, spec.to_dict()["J"], spec.to_tj_model().J], [j] * 3)
        spec = SpinModelSpec("spin1_haldane_chain", n_sites=5, Jx=0.5, Jy=0.5, Jz=0.5)
        self.assertEqual([spec.J, spec.to_dict()["J"]], [0.5] * 2)
        cluster = ref.SpinCluster(5, [(i, i + 1, 0.5 * np.eye(3)) for i in range(4)], two_s=2)
        self.assertAlmostEqual(energy(spec), float(cluster.eigh()[0][0]), delta=1e-9)

    def test_frame_that_changes_nothing(self) -> None:
        """The spans of the operators in the start frame and after it are stated for the spins that are left."""
        from equipoise.frame_benchmark import benchmark_frames

        for removed in ((), (1,)):
            found = benchmark_frames(SpinModelSpec("triangular_2d", l1=3, l2=2, J=1.0, vacancy_sites=removed))
            identity = next(c for c in found["candidates"] if c["name"].startswith("identity"))
            self.assertAlmostEqual(identity["pauli_span_ratio"], 1.0, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
