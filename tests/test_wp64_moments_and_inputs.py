"""Regression tests for the WP64 findings of the last reviews: Van Vleck moments, units, and inputs of copies and objects.

- `V42-11`: the Van Vleck moment `chi B` in the applied field, on every way from the input to the result; fields and moments
  of downfolded and of material models; energies in the unit of the couplings;
- `V42-9`: inputs that a copy, a changed field or an object made from a specification lost.

The references are `exact_reference` (no import from the package) and the closed forms named in the tests.
"""

from __future__ import annotations

import dataclasses
import os
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_reference as ref  # noqa: E402
import test_random_ed_tj as tj  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise import SpinModelSpec, run_experiment  # noqa: E402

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
        # An Ising moment: the field across its axis does not act on the spins, but on the Van Vleck part.
        axis = np.diag([0.0, 0.0, 4.0])
        spec = in_a_field(g=axis)
        found = eq.run_ftlm_thermodynamics(spec, [20.0], method="exact_full").magnetization_per_site_muB[0]
        np.testing.assert_allclose(found, moment_of_three_spins(20.0, g=axis) + VAN_VLECK, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
