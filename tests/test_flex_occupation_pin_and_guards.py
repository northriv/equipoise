# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Guards and options of the FLEX chain found necessary on band-structure Hamiltonians:
  1. `run_flex_hartree_fock(pin_orbital_occupations=True)` holds the orbital occupations at those of
     the non-interacting state;
  2. `run_flex_gap` refuses a normal state that is not converged;
  3. the Stoner refusal of `run_flex` names the channel and the wave vector;
  4. `fermi_surface` accepts a time-reversal residue of the size left by a band calculation and still
     refuses a complex orbital gauge.
Each check has a negative control.
"""

import unittest

import numpy as np

import equipoise as eq
from equipoise import fluctuation_flex as ff
from equipoise import fluctuation_flex_gap as fg
from equipoise import fluctuation_flex_hf as fh
from equipoise import fluctuation_pairing as fp
from equipoise.verification import assert_falsifiable, within


def _crystal_field_model(imag_onsite: float = 0.0) -> eq.WannierTightBinding:
    """Wide band `a` and narrow band `b`, 0.9 below it, on a square lattice, with d-wave-like hybridization."""
    r = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    h = np.zeros((5, 2, 2), dtype=np.complex128)
    h[0] = np.array([[0.0, 1j * imag_onsite], [-1j * imag_onsite, -0.9]])
    for i, (rx, _ry, _rz) in enumerate(r[1:], 1):
        sg = 1.0 if rx != 0 else -1.0
        h[i] = [[-0.45, 0.12 * sg], [0.12 * sg, -0.10]]
    return eq.WannierTightBinding(
        num_wann=2, r_vectors=np.array(r, dtype=np.int64), ndegen=np.ones(5, dtype=np.int64), h_r_meV=h,
        orbital_site_indices=[0, 0], orbital_labels=["a", "b"],
    )


_FLEX = dict(kT=0.05, nk=8, n_freq=32, use_cpp=False)


class TestOccupationPin(unittest.TestCase):
    def test_pin_holds_orbital_occupations(self) -> None:
        """Reference kind: self-consistency (the constraint the option is defined by), with a negative control."""
        wtb = _crystal_field_model()
        kern = fp.kanamori_kernel([0, 0], 1.6, 0.24)
        runs = {
            pin: fh.run_flex_hartree_fock(
                wtb, kern, density=2.6, mode="relative", tol=1.0e-6, hf_tol=1.0e-5,
                pin_orbital_occupations=pin, pin_tol=1.0e-5, **_FLEX,
            )
            for pin in (False, True)
        }
        for out in runs.values():
            self.assertTrue(out.converged)
            self.assertTrue(out.flex.converged)
        free_shift = float(np.max(np.abs(runs[False].occupation_change_per_spin())))
        self.assertGreater(free_shift, 0.05)  # the effect is large in this model: about 0.12 electrons per spin
        # tolerance: 1e-3 of the unpinned shift (the signal). Negative control: the unpinned run.
        assert_falsifiable(
            lambda pin: within(float(np.max(np.abs(runs[pin].occupation_change_per_spin()))) / free_shift, 1.0e-3),
            True,
            False,
            what="pinned orbital occupations",
        )
        pinned = runs[True]
        self.assertEqual(pinned.occupation_pin_shift.shape, (2,))
        self.assertAlmostEqual(float(np.sum(pinned.occupation_pin_shift)), 0.0, places=12)  # analytic: zero mean by construction of the gauge
        self.assertEqual(runs[False].occupation_pin_shift.size, 0)
        # the shift is part of the effective one-body Hamiltonian that the gap equation uses
        d_on = np.real(np.diagonal(pinned.wtb_effective.h_r_meV[pinned.wtb_effective._find_r_index((0, 0, 0))]))
        expected = np.real(np.diagonal(wtb.h_r_meV[0])) + np.real(np.diagonal(pinned.sigma_static)) + pinned.occupation_pin_shift
        np.testing.assert_allclose(d_on, expected, atol=1.0e-12)
        with self.assertRaises(ValueError):
            fh.run_flex_hartree_fock(wtb, kern, density=2.6, dynamic=False, pin_orbital_occupations=True, **_FLEX)


class TestGuards(unittest.TestCase):
    def test_pin_step_cap_does_not_move_the_fixed_point(self) -> None:
        """Reference kind: self-consistency (the fixed point does not depend on the step cap), with a negative control."""
        wtb = _crystal_field_model()
        kern = fp.kanamori_kernel([0, 0], 1.6, 0.24)
        common = dict(density=2.6, mode="relative", tol=1.0e-6, hf_tol=1.0e-5, pin_orbital_occupations=True, pin_tol=1.0e-5, **_FLEX)
        ref = fh.run_flex_hartree_fock(wtb, kern, **common)  # default cap 10 kT = 0.5: never active here
        runs = {
            "capped": fh.run_flex_hartree_fock(wtb, kern, pin_max_step=0.03, hf_max_iter=60, **common),
            "cut_short": fh.run_flex_hartree_fock(wtb, kern, pin_max_step=0.03, hf_max_iter=3, **common),
        }
        self.assertTrue(runs["capped"].converged)
        signal = float(np.max(np.abs(ref.occupation_pin_shift)))  # about 0.22
        self.assertGreater(signal, 5 * 0.03)  # the cap is active for several updates
        self.assertGreater(runs["capped"].iterations, ref.iterations)
        # tolerance: 1e-3 of the shift. Negative control: three capped updates cannot have moved it more than 0.09.
        assert_falsifiable(
            lambda key: within(float(np.max(np.abs(runs[key].occupation_pin_shift - ref.occupation_pin_shift))) / signal, 1.0e-3),
            "capped",
            "cut_short",
            what="pin shift independent of the step cap",
        )
        self.assertLessEqual(float(np.max(np.abs(runs["cut_short"].occupation_pin_shift))), 3 * 0.03 + 1.0e-12)  # analytic: bound of three capped steps
        with self.assertRaises(ValueError):
            fh.run_flex_hartree_fock(wtb, kern, pin_max_step=0.0, **common)

    def test_gap_equation_refuses_unconverged_normal_state(self) -> None:
        wtb = _crystal_field_model()
        kern = fp.kanamori_kernel([0, 0], 1.2, 0.18)
        good = ff.run_flex(wtb, kern, density=2.6, tol=1.0e-6, **_FLEX)
        bad = ff.run_flex(wtb, kern, density=2.6, tol=1.0e-12, max_iter=2, **_FLEX)
        self.assertTrue(good.converged)
        self.assertFalse(bad.converged)

        def accepted(res) -> bool:
            try:
                fg.run_flex_gap(res, n_eig=1, max_iter=20, use_cpp=False)
            except fp.FluctuationPairingRefusal as exc:
                self.assertEqual(exc.structured["reason"], "normal_state_not_converged")
                return False
            return True

        assert_falsifiable(accepted, good, bad, what="gap equation on a converged normal state")
        forced = fg.run_flex_gap(bad, n_eig=1, max_iter=20, use_cpp=False, allow_unconverged=True)
        self.assertFalse(forced["flex_converged"])
        self.assertTrue(any("not converged" in w for w in forced["warnings"]))

    def test_hartree_fock_nonconvergence_reaches_the_flex_result(self) -> None:
        wtb = _crystal_field_model()
        kern = fp.kanamori_kernel([0, 0], 1.6, 0.24)
        out = fh.run_flex_hartree_fock(wtb, kern, density=2.6, mode="relative", tol=1.0e-6, hf_tol=1.0e-12, hf_max_iter=2, **_FLEX)
        self.assertFalse(out.converged)
        self.assertFalse(out.flex.converged)  # so that run_flex_gap(out.flex) refuses it
        with self.assertRaises(fp.FluctuationPairingRefusal):
            fg.run_flex_gap(out.flex, n_eig=1, max_iter=20, use_cpp=False)

    def test_stoner_refusal_names_channel_and_wave_vector(self) -> None:
        """Reference kind: analytic. A half-filled nearest-neighbour square lattice nests at q = (1/2, 1/2)."""
        r = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
        wtb = eq.WannierTightBinding(
            num_wann=1, r_vectors=np.array(r, dtype=np.int64), ndegen=np.ones(4, dtype=np.int64),
            h_r_meV=-1.0 * np.ones((4, 1, 1), dtype=np.complex128), orbital_site_indices=[0], orbital_labels=["s"],
        )
        with self.assertRaises(fp.FluctuationPairingRefusal) as ctx:
            ff.run_flex(wtb, fp.kanamori_kernel([0], 12.0, 0.0), density=1.0, max_ramp_splits=3, **_FLEX)
        info = ctx.exception.structured
        self.assertEqual(info["reason"], "flex_stoner_unstable")
        self.assertGreaterEqual(info["alpha_spin"], 1.0)
        self.assertEqual(info["q_spin"], [0.5, 0.5])
        self.assertIn("spin channel at q = (0.5, 0.5)", str(ctx.exception))

    def test_real_gauge_tolerance(self) -> None:
        """A residue of 1e-9 (band-calculation noise) passes; a complex gauge of relative size 1e-2 is refused."""

        def accepted(imag_onsite: float) -> bool:
            ns = fp.normal_state(_crystal_field_model(imag_onsite), nk=8, kT=0.05, density=2.6, energy_unit="eV")
            try:
                fp.fermi_surface(ns, nk_fs=8)
            except fp.FluctuationPairingRefusal as exc:
                self.assertEqual(exc.structured["reason"], "complex_orbital_gauge")
                return False
            return True

        assert_falsifiable(accepted, 1.0e-9, 2.0e-2, what="real-gauge check of the Fermi-surface projection")
        ns = fp.normal_state(_crystal_field_model(1.0e-9), nk=8, kT=0.05, density=2.6, energy_unit="eV")
        with self.assertRaises(fp.FluctuationPairingRefusal):  # the old absolute-style threshold is still available
            fp.fermi_surface(ns, nk_fs=8, real_gauge_tol=1.0e-12)


if __name__ == "__main__":
    unittest.main()
