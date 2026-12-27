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
        # Independently compute bare non-interacting orbital occupations via `noninteracting_reference`
        bare_ref = fg.noninteracting_reference(wtb, kern, density=2.6, kT=0.05, nk=8, n_freq=32)
        bare_occ = np.asarray(bare_ref.orbital_occupations_per_spin, dtype=np.float64)
        # tolerance: 1e-3 of the unpinned shift (the signal). Negative control: the unpinned run.
        assert_falsifiable(
            lambda pin: within(float(np.max(np.abs(np.real(np.diagonal(runs[pin].density_matrix)) - bare_occ))) / free_shift, 1.0e-3),
            True,
            False,
            what="pinned orbital occupations against independent non-interacting reference",
        )
        pinned = runs[True]
        self.assertEqual(pinned.occupation_pin_shift.shape, (2,))
        self.assertAlmostEqual(float(np.sum(pinned.occupation_pin_shift)), 0.0, places=12)  # analytic: zero mean by construction of the gauge
        self.assertEqual(runs[False].occupation_pin_shift.size, 0)
        # the shift is part of the effective one-body Hamiltonian that the gap equation uses
        d_on = np.real(np.diagonal(pinned.wtb_effective.h_r_meV[pinned.wtb_effective._find_r_index((0, 0, 0))]))
        expected = np.real(np.diagonal(wtb.h_r_meV[0])) + np.real(np.diagonal(pinned.sigma_static)) + pinned.occupation_pin_shift
        np.testing.assert_allclose(d_on, expected, atol=1.0e-12)
        # warm_from must inherit occupation_pin_shift and converge immediately
        warm_pinned = fh.run_flex_hartree_fock(
            wtb, kern, density=2.6, mode="relative", tol=1.0e-6, hf_tol=1.0e-5,
            pin_orbital_occupations=True, pin_tol=1.0e-5, warm_from=pinned, **_FLEX,
        )
        self.assertTrue(warm_pinned.converged)
        self.assertTrue(warm_pinned.warm_started)
        self.assertLessEqual(warm_pinned.iterations, 2)
        self.assertLess(warm_pinned.iterations, pinned.iterations)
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
        # Even when unconverged, wtb_effective must match the exact Hamiltonian flex was solved for (no 1-step drift)
        hk_eff = ff._bloch_on_mesh(out.wtb_effective, out.flex.state.nk, shift_fermi=True)
        np.testing.assert_allclose(hk_eff, out.flex.state.h_k, atol=1.0e-12)
        with self.assertRaises(fp.FluctuationPairingRefusal):
            fg.run_flex_gap(out.flex, n_eig=1, max_iter=20, use_cpp=False)

    def test_mixing_validation_and_sweep_handles_unconverged_point(self) -> None:
        wtb = _crystal_field_model()
        kern = fp.kanamori_kernel([0, 0], 1.2, 0.18)
        for use_cpp in (False, True):
            with self.assertRaises(ValueError):
                ff.run_flex(wtb, kern, density=2.6, kT=0.05, nk=8, n_freq=32, mixing=5.0, use_cpp=use_cpp)
            with self.assertRaises(ValueError):
                ff.run_flex(wtb, kern, density=2.6, kT=0.05, nk=8, n_freq=32, mixing=float("nan"), use_cpp=use_cpp)

        # Temperature sweep must record unconverged points instead of aborting with FluctuationPairingRefusal
        sw = eq.run_flex_temperature_sweep(
            wtb, kern, temperatures_kT=(0.12, 0.08), density=2.6, nk=6,
            n_freqs=(16, 16), flex_tol=1.0e-12, flex_max_iter=1,
            gap_n_eig=1, gap_max_iter=10, use_cpp=False,
        )
        self.assertEqual(len(sw.points), 2)
        self.assertTrue(all(not p.converged for p in sw.points))
        self.assertTrue(all(p.refusal_reason == "normal_state_not_converged" for p in sw.points))
        self.assertTrue(all(p.leading_eigenvalue is None for p in sw.points))

        # Tc search must also finish cleanly with warnings instead of crashing on unconverged normal state
        tc_res = eq.find_pairing_instability_temperature(
            wtb, kern, density=2.6, solver="flex", kT_max=0.12, kT_min=0.08, n_coarse_steps=2,
            nk=6, n_freq_min=16, n_freq_max=16, flex_tol=1.0e-12, flex_max_iter=1,
            gap_n_eig=1, gap_max_iter=10, use_cpp=False,
        )
        self.assertEqual(tc_res.status, "normal_state_not_converged")
        self.assertTrue(any("did not reach tol" in w for w in tc_res.warnings))

    def test_sublattice_partition_validation_and_symmetric_threshold(self) -> None:
        # Mirror-symmetric 2-orbital dimer where both orbitals have exact marginal weight 0.5
        r = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
        h = np.zeros((5, 2, 2), dtype=np.complex128)
        h[0] = np.array([[0.0, -0.35], [-0.35, 0.0]])
        for i in range(1, 5):
            h[i] = np.array([[-0.5, 0.0], [0.0, -0.5]])
        wtb = eq.WannierTightBinding(
            num_wann=2, r_vectors=np.array(r, dtype=np.int64), ndegen=np.ones(5, dtype=np.int64),
            h_r_meV=h, orbital_site_indices=[0, 1], orbital_labels=["top", "bot"],
        )
        kern = fp.kanamori_kernel([0, 1], 1.2, 0.0)
        fr = ff.run_flex(wtb, kern, density=1.8, kT=0.08, nk=6, n_freq=16, tol=1.0e-5, use_cpp=False)
        for sd in (0, 1, 2):
            sol = fg.solve_flex_gap(fr, n_eig=2, max_iter=30, tol=1.0e-5, seed=sd, use_cpp=False)
            # Default threshold 0.55 rejects exact 50/50 mirror-symmetric modes deterministically for every seed
            self.assertIsNone(fg.select_bulk_gap_eigenmode(sol, {"top": [0], "bot": [1]}, "top"))
            with self.assertRaises(ValueError):
                fg.decompose_flex_gap_sublattice_weights(sol, {"a": [0, 1], "b": [1]})
            with self.assertRaises(ValueError):
                fg.decompose_flex_gap_sublattice_weights(sol, {"a": [0]})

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

    def test_target_irrep_not_found_distinct_from_unconverged_and_stoner(self) -> None:
        """FX-1 / flexfix-4: a converged search for a nonexistent target_irrep must never report not_converged or stoner."""
        r = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
        wtb = eq.WannierTightBinding(
            num_wann=1, r_vectors=np.array(r, dtype=np.int64), ndegen=np.ones(4, dtype=np.int64),
            h_r_meV=-1.0 * np.ones((4, 1, 1), dtype=np.complex128), orbital_site_indices=[0], orbital_labels=["s"],
        )
        res = eq.find_pairing_instability_temperature(
            wtb,
            fp.hubbard_kernel([0], 2.5),
            kT_min=0.10,
            kT_max=0.20,
            density=0.8,
            solver="flex",
            nk=6,
            nk_fs=6,
            target_irrep="NonexistentIrrep",
            gap_n_eig=2,
            n_coarse_steps=2,
            use_cpp=False,
        )
        self.assertTrue(all(pt.converged for pt in res.points))
        self.assertEqual(res.status, "target_irrep_not_found")
        self.assertIsNone(res.stoner_boundary_bracket_kT)

    def test_audit_regressions_f2_f5_f6_f7_f8(self) -> None:
        """Regressions for F2 (unconverged gap), F5 (pinning cutoff & density bounds), F6 (audit_flex), F7 (3D bandwidth), F8 (partial ramp)."""
        # F5: invalid densities rejected; under-resolved Matsubara cutoff for pinning marked unconverged & fails audit
        one = eq.WannierTightBinding(
            num_wann=1,
            r_vectors=np.array([(0, 0, 0)], dtype=np.int64),
            ndegen=np.ones(1, dtype=np.int64),
            h_r_meV=np.zeros((1, 1, 1), dtype=np.complex128),
            orbital_site_indices=[0],
            orbital_labels=["s"],
        )
        for bad_d in (2.4, -0.4, float("nan")):
            with self.assertRaises(ValueError):
                fh.run_flex_hartree_fock(one, fp.hubbard_kernel([0], 0.0), nk=2, n_freq=8, kT=0.25, density=bad_d, use_cpp=False)

        atom = eq.WannierTightBinding(
            num_wann=2,
            r_vectors=np.array([(0, 0, 0)], dtype=np.int64),
            ndegen=np.ones(1, dtype=np.int64),
            h_r_meV=np.diag([-2.0, 2.0]).reshape(1, 2, 2).astype(np.complex128),
            orbital_site_indices=[0, 1],
            orbital_labels=["a", "b"],
        )
        under = fh.run_flex_hartree_fock(
            atom, fp.hubbard_kernel([0, 1], 0.0), nk=2, n_freq=32, density=2.0, kT=0.01,
            pin_orbital_occupations=True, pin_tol=1.0e-4, use_cpp=False,
        )
        self.assertFalse(under.converged)
        self.assertFalse(ff.audit_flex(under.flex)["passed"])

        # F6: audit_flex must fail when dynamical self-energy is zeroed out (falsifiable vs converged state)
        r_sq = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
        w_sq = eq.WannierTightBinding(
            num_wann=1, r_vectors=np.array(r_sq, dtype=np.int64), ndegen=np.ones(4, dtype=np.int64),
            h_r_meV=-1.0 * np.ones((4, 1, 1), dtype=np.complex128), orbital_site_indices=[0], orbital_labels=["s"],
        )
        fr_ok = ff.run_flex(w_sq, fp.hubbard_kernel([0], 2.0), kT=0.25, density=0.8, nk=6, n_freq=16, tol=1.0e-7, use_cpp=False)
        from dataclasses import replace as _dc_replace

        fr_bad = _dc_replace(fr_ok, sigma=np.zeros_like(fr_ok.sigma))
        assert_falsifiable(
            lambda r_obj: ff.audit_flex(r_obj)["passed"],
            fr_ok,
            fr_bad,
            what="audit_flex detects corrupted zeroed dynamical self-energy",
        )

        # F2: unconverged gap solve must yield status='gap_not_converged' and slope=None
        sw_nc = eq.run_flex_temperature_sweep(
            w_sq, fp.hubbard_kernel([0], 2.0), [0.25, 0.20], density=0.8, nk=6, n_freqs=[16, 16],
            flex_tol=1.0e-5, gap_max_iter=2, gap_tol=1.0e-7, use_cpp=False,
        )
        self.assertTrue(all(not p.gap_converged for p in sw_nc.points))
        self.assertIsNone(sw_nc.neg_dlambda_dln_kT)
        sr_nc = eq.find_pairing_instability_temperature(
            w_sq, fp.hubbard_kernel([0], 2.0), kT_min=0.15, kT_max=0.25, density=0.8, solver="flex",
            nk=6, nk_fs=6, n_freq_min=16, n_freq_max=16, omega_cutoff=10.0, flex_tol=1.0e-5,
            gap_max_iter=2, gap_tol=1.0e-7, n_coarse_steps=2, use_cpp=False,
        )
        self.assertEqual(sr_nc.status, "gap_not_converged")
        self.assertIsNone(sr_nc.approximation_instability_kT)

        # F7: 3D automatic-grid FLEX sweep succeeds without calling 2D normal_state
        r_3d = r_sq + [(0, 0, 1), (0, 0, -1)]
        h_3d = np.array([-1.0, -1.0, -1.0, -1.0, -0.2, -0.2], dtype=np.complex128).reshape(6, 1, 1)
        w_3d = eq.WannierTightBinding(
            num_wann=1, r_vectors=np.array(r_3d, dtype=np.int64), ndegen=np.ones(6, dtype=np.int64),
            h_r_meV=h_3d, orbital_site_indices=[0], orbital_labels=["s"],
        )
        sw_3d = eq.run_flex_temperature_sweep(
            w_3d, fp.hubbard_kernel([0], 0.8), [0.3], density=0.8, nk=(4, 4, 2),
            n_freq_min=8, n_freq_max=16, solve_gap=False, use_cpp=False,
        )
        self.assertTrue(sw_3d.points[0].converged)

        # F8: partial-ramp unconverged FLEX result records interaction_fraction and solve_flex_gap refuses it
        fr_part = ff.run_flex(
            w_sq, fp.hubbard_kernel([0], 3.5), kT=0.25, density=0.8, nk=6, n_freq=16,
            ramp=(0.5, 1.0), max_iter=1, tol=1.0e-12, use_cpp=False,
        )
        self.assertFalse(fr_part.converged)
        self.assertLess(fr_part.interaction_fraction, 1.0)
        with self.assertRaises(fp.FluctuationPairingRefusal) as ctx_f8:
            fg.solve_flex_gap(fr_part, use_cpp=False)
        self.assertEqual(ctx_f8.exception.structured["reason"], "normal_state_not_converged")


if __name__ == "__main__":
    unittest.main()
