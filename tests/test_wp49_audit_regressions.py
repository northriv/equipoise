# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
WP49 Regression Tests
=====================
Covers WP49 remediations (`V28-1` to `V28-3`) and previously unguarded WP47/WP48 branches:
  - `V28-1`: exact-tie tolerance `_DE_TIE_K = 1e-10 K` keeps spin-ice CMC runs invariant to
    Ewald splitting `\alpha` / BLAS rounding of the last digits of couplings
  - `V28-2`: non-finite couplings/fields/moments/lattice constants, non-finite/non-positive
    temperatures, and `n_meas < 1` / `n_therm < 0` raise `ValueError`
  - `V28-3`: unused `exclude_self` parameter removed from `build_ewald_dipolar_matrix_K`
  - Additional coverage for `(N, N)` configuration stacks, `simulate_spin_ice_17o_nmr(None, ...)`,
    `allow_zero_J` cleanup on `with_param("J", None)`, and all non-sector `SpinModelSpec` families
"""

from __future__ import annotations

import inspect
import math
import unittest
import warnings

import numpy as np

import equipoise as eq
from equipoise.spin_ice import (
    PyrochloreSpinIceModel,
    _cpp,
    build_ewald_dipolar_matrix_K,
    simulate_spin_ice_17o_nmr,
)

BACKENDS = (True, False) if _cpp is not None else (False,)


def _energy(m: eq.SpinModelSpec) -> float:
    return float(eq.run_experiment(m, solver="ed", compute_gap=False)["observables"]["energy"])


class TestWP49SpinIce(unittest.TestCase):
    def test_v28_1_run_does_not_depend_on_the_last_digits_of_the_couplings(self) -> None:
        # definition (V28-1): the Ewald splitting parameter alpha is unphysical; exact dE == 0 ties in small
        # cells must not branch RNG consumption due to ~1e-16 BLAS / Ewald rounding.
        cell = dict(lx=1, ly=1, lz=2, material_preset="dy2ti2o7", demag_factor=1.0 / 3.0)
        a, b = PyrochloreSpinIceModel(**cell), PyrochloreSpinIceModel(**cell, ewald_alpha=2.5)
        self.assertFalse(np.array_equal(a.kernel_total_K, b.kernel_total_K))
        self.assertLess(float(np.max(np.abs(a.kernel_total_K - b.kernel_total_K))), 1.0e-11)
        for use_cpp in BACKENDS:
            for seed in range(4):
                x, y = (
                    m.run_cmc([4.0, 2.0, 1.0], n_therm=20, n_meas=60, seed=seed, use_cpp=use_cpp) for m in (a, b)
                )
                np.testing.assert_array_equal(x["final_sigmas_all_T"], y["final_sigmas_all_T"])
                np.testing.assert_allclose(x["energy_per_spin_K"], y["energy_per_spin_K"], atol=1.0e-10)

    def test_v28_2_inputs_without_a_meaning_are_refused(self) -> None:
        # definition (V28-2): non-finite couplings/fields/moments/lattice constants, invalid temperatures,
        # and n_meas < 1 / n_therm < 0 raise ValueError.
        base = dict(lx=1, material_preset="dy2ti2o7")
        for name in (
            "J_global_K", "J2_global_K", "J3a_global_K", "J3b_global_K", "D_dipolar_K",
            "mu_eff_muB", "lattice_a_angstrom", "J_nn_override_K", "field_tesla",
        ):
            for value in (math.nan, math.inf):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    PyrochloreSpinIceModel(**base, **{name: (0.0, value, 0.0) if name == "field_tesla" else value})
        m = PyrochloreSpinIceModel(**base)
        for bad in (math.nan, math.inf, 0.0, -1.0):
            with self.subTest(temperature=bad):
                self.assertRaises(ValueError, m.run_cmc, [bad, 1.0], n_therm=1, n_meas=2)
                self.assertRaises(ValueError, m.exact_partition_function_thermodynamics, [bad, 1.0])
                self.assertRaises(ValueError, simulate_spin_ice_17o_nmr, m, temperatures_K=[bad])
        self.assertRaises(ValueError, m.run_cmc, [1.0], n_therm=1, n_meas=0)
        self.assertRaises(ValueError, m.run_cmc, [1.0], n_therm=-1, n_meas=2)

    def test_v28_3_no_argument_without_effect(self) -> None:
        # definition (V28-3): build_ewald_dipolar_matrix_K must not expose an unused exclude_self parameter.
        self.assertNotIn("exclude_self", inspect.signature(build_ewald_dipolar_matrix_K).parameters)

    def test_as_many_configurations_as_spins(self) -> None:
        # definition (V27-2): an (N, N) array of +-1 is a stack of N configurations regardless of dtype.
        m = PyrochloreSpinIceModel(lx=1, material_preset="dy2ti2o7")
        conf = np.random.default_rng(4).choice([-1, 1], size=(m.n_spins, m.n_spins))
        fft = m.compute_3d_fft_structure_factor(conf.astype(float), q_zones=1)
        for idx in ((0, 1, 1), (0, 0, 1), (0, 0, 0)):
            q = 2.0 * math.pi * np.array([fft[k][i] for k, i in zip(("h_rlu", "k_rlu", "l_rlu"), idx)])
            amp = (conf * np.exp(-1j * (m.positions @ q))) @ m.easy_axes  # analytic: direct Fourier sum
            want = np.sum(np.abs(amp) ** 2, axis=1) - np.abs(amp @ q) ** 2 / float(q @ q)
            self.assertAlmostEqual(float(fft["s_perp_3d"][idx]), float(np.mean(want)) / m.n_spins, places=9)
        for dtype in (np.int8, np.int64):
            other = m.compute_3d_fft_structure_factor(conf.astype(dtype), q_zones=1)
            np.testing.assert_allclose(other["s_perp_3d"], fft["s_perp_3d"], atol=1.0e-12)
        self.assertEqual(m.compute_local_fields(conf, site="b_site")["n_snapshots"], m.n_spins)
        frozen = np.tile(conf[0], (m.n_spins, 1)) * conf[0][:, None]  # integers: N configurations, not a corr matrix
        self.assertEqual(m.compute_local_fields(frozen, site="b_site")["n_snapshots"], m.n_spins)

    def test_nmr_without_a_model_runs_the_shape_that_was_given(self) -> None:
        # definition (V27-3): simulate_spin_ice_17o_nmr(None, demag_factor=...) uses that shape in CMC too.
        kw = dict(temperatures_K=(4.0, 8.0, 16.0), n_therm=20, n_meas=100, n_snapshots_per_T=10, seed=4)
        mod = dict(lx=1, material_preset="ho2ti2o7", field_tesla=(0.1, 0.1, 0.4), demag_factor=(0.1, 0.3, 0.6))
        a = simulate_spin_ice_17o_nmr(None, **mod, **kw)
        b = simulate_spin_ice_17o_nmr(PyrochloreSpinIceModel(**mod), **kw)
        c = simulate_spin_ice_17o_nmr(
            PyrochloreSpinIceModel(**{**mod, "demag_factor": 0.0}), demag_factor=mod["demag_factor"], **kw
        )
        ice = [
            np.array([[rec["ice_rule_fraction"], rec["single_monopole_density"]] for rec in r["results_per_T"]])
            for r in (a, b, c)
        ]
        np.testing.assert_array_equal(ice[0], ice[1])
        self.assertGreater(float(np.max(np.abs(ice[0] - ice[2]))), 1.0e-3)  # definition: different shape -> different run


class TestWP49SpinModelSpec(unittest.TestCase):
    def test_v26_1_marker_of_an_intended_zero_exchange_goes_with_J(self) -> None:
        # definition (V26-1): with_param("J", None) clears metadata["allow_zero_J"] so default J=0.4 is restored.
        ladder = dict(family="tj_lattice", l1=2, l2=2, bc_y="open", n_holes=2)
        zero = eq.SpinModelSpec(**ladder, J=0.0, metadata={"allow_zero_J": True})
        never = eq.SpinModelSpec(**ladder)
        self.assertGreater(abs(_energy(zero) - _energy(never)), 1.0e-2)
        self.assertLess(abs(_energy(zero.with_param("J", None)) - _energy(never)), 1.0e-9)

    def test_v26_2_every_family_without_sectors(self) -> None:
        # definition (V26-2): all non-sector families reject nonzero two_sz and warn on sz_target=0 with pinning_field.
        for family, size in (
            ("heisenberg_xyz_chain", dict(n_sites=4)),
            ("triangular_2d", dict(l1=3, l2=2)),
            ("kagome_2d", dict(l1=1, l2=1)),
            ("shastry_sutherland_2d", dict(l1=1, l2=1)),
            ("kitaev_honeycomb", dict(l1=2, l2=2)),
            ("kitaev_heisenberg", dict(l1=2, l2=2)),
            ("jkgamma_j3", dict(l1=2, l2=2)),
            ("toric_code_2d", dict(l1=2, l2=2)),
            ("tv_chain_1d", dict(n_sites=6)),
            ("bose_hubbard_1d", dict(n_sites=4)),
        ):
            with self.subTest(family=family):
                eq.SpinModelSpec(family=family, **size)
                self.assertRaisesRegex(ValueError, "sz_target", eq.SpinModelSpec, family=family, **size, two_sz=2)
        with self.assertWarnsRegex(UserWarning, "sz_target"):
            eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, J=1.0, sz_target=0, pinning_field=0.4)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # a family that uses the pinning field: on a chain it is unused and named in a warning of its own
            eq.SpinModelSpec(family="triangular_2d", l1=3, l2=2, J=1.0, pinning_field=0.4)


if __name__ == "__main__":
    unittest.main()
