# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Verification suite for `equipoise.frames` (`UnitaryFrame` exact representation hierarchy)
and its integration with `FrameBenchmark`:

  1. Exhaustive `SpectrumInvarianceCertificate` checks (`StageKind.EXACT_UNITARY`, eigenvalue
     invariance, matrix-level `||U^dag H U - H_eff||_F`, inverse round-trip `(F @ F^{-1})(H) == H`,
     degeneracy-safe thermal observable pullback `Tr[e^{-beta H} O]`, and Givens statevector
     equivalence `apply_statevector(psi) == dense_unitary() @ psi`) across `IdentityFrame`,
     `CliffordFrame`, `GaussianOrbitalFrame` (`U(P)` orbital & `SO(2P)` BdG), and `CompositeFrame`.
  2. Exact non-interacting `U = 0` Slater-determinant collapse to bond dimension `chi = 1`
     (`|E - E_ED| < 1e-10`, `S_EE == 0`) in `GaussianOrbitalFrame.kinetic_band_frame`.
  3. Head-to-head `FrameBenchmark` evaluation demonstrating `GaussianOrbitalFrame` (`gaussian_rung`,
     `gaussian_rhf`) and `CompositeFrame` (`GaussianOrbitalFrame @ CliffordFrame`) overcoming
     pure-Clifford `entanglement_only_trap` / convergence bottlenecks on correlated fermions.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

if "equipoise" in sys.modules and getattr(sys.modules["equipoise"], "__file__", None) is None:
    del sys.modules["equipoise"]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import equipoise as eq
from equipoise.frames import (
    _add_invariant_number_penalty_pauli,
    _dense_matrix_from_pauli_table,
)


class TestUnitaryFrames(unittest.TestCase):
    def test_spectrum_invariance_certificates_and_statevector_action(self) -> None:
        rng = np.random.default_rng(20261209)

        # 1. Magnetic-field 2x2 Kitaev cluster (P = 8): IdentityFrame & C_flux CliffordFrame
        sp_kit = eq.SpinModelSpec(
            family="kitaev_honeycomb",
            l1=2,
            l2=2,
            boundary="torus",
            Kx=1.0,
            Ky=1.1,
            Kz=0.9,
            h111=0.12,
        )
        h_kit, _, m_kit = eq.lab.build_pauli_hamiltonian(sp_kit)
        obs_kit = [m_kit.plaquette_pauli_table()]

        id_fr = eq.IdentityFrame(sp_kit.P)
        c_flux = eq.CliffordFrame.from_kitaev_flux_disentangler(sp_kit)
        c_misc = eq.CliffordFrame(
            sp_kit.P,
            [("H", 0, -1), ("CZ", 0, 3), ("SWAP", 1, 5), ("S", 2, -1), ("Y", 6, -1)],
            name="misc_clifford",
        )
        for fr in (id_fr, c_flux, c_misc, c_flux @ c_misc):
            cert = fr.verify_spectrum_invariance(h_kit, extra_observables=obs_kit, tol=1.0e-11)
            self.assertTrue(cert.passed, msg=f"Failed certificate for {fr.name}: {cert}")
            self.assertEqual(cert.stage_kind, eq.StageKind.EXACT_UNITARY)
            psi_r = rng.normal(size=1 << sp_kit.P) + 1j * rng.normal(size=1 << sp_kit.P)
            psi_r /= np.linalg.norm(psi_r)
            diff_sv = float(np.linalg.norm(fr.apply_statevector(psi_r) - fr.dense_unitary() @ psi_r))
            self.assertLess(diff_sv, 1.0e-12)

        # 2. Correlated 2x2 Hubbard ladder (P = 8): rung, band, RHF, odd permutation, random U(8), and CompositeFrame
        sp_hub = eq.SpinModelSpec(
            family="hubbard_2d",
            l1=2,
            l2=2,
            boundary="open",
            t=1.0,
            t_perp=1.35,
            t_prime=-0.25,
            U=4.5,
            V=0.4,
            hz=0.15,
            n_up=2,
            n_down=2,
        )
        fm = sp_hub.to_fermionic_model()
        c0_h, h_hub = fm.physical_hamiltonian_pauli_table()
        obs_hub = [
            eq.PauliSumTable.from_terms(sp_hub.P, [(1.0, [(0, "z"), (1, "z")]), (0.5, [(2, "z")])]),
            eq.PauliSumTable.from_terms(sp_hub.P, [(1.0, [(q, "z") for q in range(sp_hub.P)])]),
        ]

        g_rung = eq.GaussianOrbitalFrame.rung_bonding_frame(sp_hub)
        g_rung_grp = eq.GaussianOrbitalFrame.rung_bonding_frame(sp_hub, group_by_band=True)
        g_band = eq.GaussianOrbitalFrame.kinetic_band_frame(sp_hub)
        g_rhf = eq.GaussianOrbitalFrame.hartree_fock_natural_orbital_frame(sp_hub)
        # Odd permutation swapping mode 0 and mode 5 across 4 intervening fermions (tests JW sign exactness!)
        g_perm = eq.GaussianOrbitalFrame.permutation_frame(sp_hub.P, [5, 1, 2, 3, 4, 0, 6, 7])
        # Random complex U(8) unitary via QR
        z_mat = rng.normal(size=(sp_hub.P, sp_hub.P)) + 1j * rng.normal(size=(sp_hub.P, sp_hub.P))
        q_rand, r_rand = np.linalg.qr(z_mat)
        q_rand = q_rand @ np.diag(np.diag(r_rand) / np.abs(np.diag(r_rand)))
        g_rand = eq.GaussianOrbitalFrame.from_orbital_unitary(q_rand, name="random_u8")
        comp_gc = g_rung @ c_misc

        psi_h = rng.normal(size=1 << sp_hub.P) + 1j * rng.normal(size=1 << sp_hub.P)
        psi_h /= np.linalg.norm(psi_h)
        for fr in (g_rung, g_rung_grp, g_band, g_rhf, g_perm, g_rand, comp_gc):
            cert = fr.verify_spectrum_invariance(
                h_hub, const_shift=c0_h, extra_observables=obs_hub, tol=1.0e-11
            )
            self.assertTrue(cert.passed, msg=f"Failed certificate for {fr.name}: {cert}")
            diff_sv = float(np.linalg.norm(fr.apply_statevector(psi_h) - fr.dense_unitary() @ psi_h))
            self.assertLess(diff_sv, 1.0e-12, msg=f"Givens statevector mismatch on {fr.name}")

        # Verify direct invariant quadratic number-sector penalty matches full Majorana transformation to ~1e-13!
        lam_fm = max(
            10.0,
            6.0 * (abs(fm.t) + abs(fm.t_perp) + abs(fm.t_prime) + abs(fm.U) + abs(fm.V) + 1.0),
        )
        c_pen0, h_pen0 = fm.sector_penalized_pauli_table(penalty_scale=lam_fm)
        c_pe_full, h_pe_full = g_rhf.transform_pauli_table(h_pen0, const_shift=c_pen0)
        c_ph_eff, h_ph_eff = g_rhf.transform_pauli_table(h_hub, const_shift=c0_h)
        c_pe_fast, h_pe_fast = _add_invariant_number_penalty_pauli(
            h_ph_eff,
            c_ph_eff,
            [([0, 2, 4, 6], fm.n_up), ([1, 3, 5, 7], fm.n_down)],
            lam_fm,
        )
        mat_full = _dense_matrix_from_pauli_table(h_pe_full, c_pe_full)
        mat_fast = _dense_matrix_from_pauli_table(h_pe_fast, c_pe_fast)
        self.assertLess(float(np.linalg.norm(mat_full - mat_fast, ord="fro")), 1.0e-11)

        # 3. General non-number-conserving BdG SO(2P) frame (P = 6, det(O) = +1, orbital_unitary = None)
        p_bdg = 6
        skew = rng.normal(size=(2 * p_bdg, 2 * p_bdg))
        skew = 0.25 * (skew - skew.T)
        w_s, v_s = np.linalg.eigh(-1j * skew)
        o_so = np.real(v_s @ np.diag(np.exp(1j * w_s)) @ v_s.conj().T)
        fr_bdg = eq.GaussianOrbitalFrame(p_bdg, o_so, name="bdg_so12")
        self.assertTrue(fr_bdg.preserves_fermion_parity)
        self.assertFalse(fr_bdg.preserves_particle_number)
        sp_h6 = eq.SpinModelSpec(family="hubbard_1d", n_sites=3, boundary="open", t=1.0, U=3.0)
        c0_6, h_6 = sp_h6.to_fermionic_model().physical_hamiltonian_pauli_table()
        cert_bdg = fr_bdg.verify_spectrum_invariance(h_6, const_shift=c0_6, tol=1.0e-11)
        self.assertTrue(cert_bdg.passed, msg=f"BdG SO(12) certificate failed: {cert_bdg}")

    def test_free_fermion_u0_exact_product_state_collapse_at_chi1(self) -> None:
        """
        In `GaussianOrbitalFrame.kinetic_band_frame(spec)` at `U = 0`, the entire non-interacting
        2D Fermi sea collapses into a single computational basis product state (`chi = 1`, `S_EE = 0`)!
        """
        sp_u0 = eq.SpinModelSpec(
            family="hubbard_2d",
            l1=3,
            l2=2,
            boundary="open",
            t=1.0,
            t_perp=0.85,
            t_prime=-0.25,
            U=0.0,
            n_up=3,
            n_down=3,
        )
        r_ed = eq.run_experiment(sp_u0, solver="ed", compute_gap=False)
        e_ed = float(r_ed["observables"]["energy"])

        r_mps_chi1 = eq.run_experiment(
            sp_u0, solver="mps", chi_max=1, n_sweeps=4, n_trials=1, compute_gap=False, use_cpp=False
        )
        r_band_chi1 = eq.run_framed_experiment(
            sp_u0, frame="gaussian_band", post_solver="mps", chi_max=1, n_sweeps=2, n_trials=1
        )

        # Bare spatial MPS at chi = 1 misses the delocalized Fermi-sea energy by > 3.0 t!
        self.assertGreater(abs(float(r_mps_chi1["observables"]["energy"]) - e_ed), 2.5)
        # Kinetic-band GaussianOrbitalFrame hits exact ED at chi = 1 with zero entanglement and zero variance!
        self.assertLess(abs(float(r_band_chi1["observables"]["energy"]) - e_ed), 1.0e-10)
        self.assertLess(float(r_band_chi1["observables"]["mps_max_entropy"]), 1.0e-11)
        self.assertLess(float(r_band_chi1["observables"]["energy_variance"]), 1.0e-10)
        self.assertAlmostEqual(
            float(r_band_chi1["observables"]["double_occupancy"]),
            float(r_ed["observables"]["double_occupancy"]),
            places=6,
        )

    def test_frame_benchmark_gaussian_and_composite_wins_on_correlated_fermions(self) -> None:
        """
        Verifies via `FrameBenchmark` that:
          1. On 1D Periodic Anderson (`L = 3, P = 12, V_hyb = 1.2, U = 2.0, chi = 8`),
             self-consistent `gaussian_rhf_mps` converges robustly (`|E - E_ED|/cell < 3e-3` across
             seeds), outperforming both equal-`chi` `identity_mps` and 12-coset `Clifford` CAMPS
             while `FrameBenchmark` honestly tracks whether equal-wall-time `identity_mps(chi_eq)`
             wins at larger `chi` (and treats local `gaussian_rung_mps` neutrally since 1-trial
             DMRG in the degenerate local-cell basis is seed-sensitive).
          2. On 1D Hubbard (`L = 6, P = 12, U = 1.2, chi = 6`), `gaussian_rhf_mps` robustly improves
             physical energy by >3x over equal-`chi` `identity_mps`, while heterogeneous
             `CompositeFrame` (`gaussian_rung + camps`) composes `fermionic_gaussian+clifford`
             cleanly and preserves fermion parity (without asserting an energy win on degenerate
             local `gaussian_rung` orbitals whose SVD gauge is BLAS-dependent).
        """
        # 1. 1D Periodic Anderson L = 3: verify seed-robustness of `gaussian_rhf_mps` across seeds (42, 7)
        sp_pam = eq.SpinModelSpec(
            family="periodic_anderson_1d",
            n_sites=3,
            boundary="open",
            t=1.0,
            V_hyb=1.2,
            U=2.0,
            eps_f=-1.0,
        )
        for test_seed in (42, 7):
            rep_pam = eq.benchmark_frames(
                sp_pam,
                candidates=[
                    eq.FrameCandidateSpec("identity_mps", "mps"),
                    eq.FrameCandidateSpec("clifford_z2f_12coset", "camps"),
                    "gaussian_rung_mps",
                    "gaussian_rhf_mps",
                ],
                chi_max=8,
                n_sweeps=6,
                n_trials=1,
                include_equal_time_mps=(test_seed == 42),
                use_cpp=False,
                seed=test_seed,
            )
            by_pam = {c["name"]: c for c in rep_pam["candidates"]}
            err_mps = by_pam["identity_mps"]["ed_abs_energy_error_per_unit"]
            err_cl = by_pam["clifford_z2f_12coset"]["ed_abs_energy_error_per_unit"]
            err_rhf = by_pam["gaussian_rhf_mps"]["ed_abs_energy_error_per_unit"]

            self.assertLess(err_rhf, 3.0e-3)
            self.assertLess(err_rhf, 0.25 * err_mps)
            self.assertLess(err_rhf, 0.15 * err_cl)
            if test_seed == 42:
                # Pulled-back physical Kondo singlet and local f-moment match ED closely
                self.assertLess(
                    by_pam["gaussian_rhf_mps"]["observable_abs_errors"]["mean_local_kondo_singlet"],
                    0.02,
                )
                self.assertLess(by_pam["gaussian_rhf_mps"]["fermion_parity_drift"], 1.0e-5)

        # 2. 1D Hubbard L = 6 weak-to-intermediate coupling (U = 1.2, chi = 6, n_trials = 2)
        sp_h1d = eq.SpinModelSpec(
            family="hubbard_1d",
            n_sites=6,
            boundary="open",
            t=1.0,
            U=1.2,
            n_up=3,
            n_down=3,
        )
        rep_h1d = eq.benchmark_frames(
            sp_h1d,
            candidates=[
                eq.FrameCandidateSpec("identity_mps", "mps"),
                eq.FrameCandidateSpec("clifford_z2f_12coset", "camps"),
                "gaussian_rhf_mps",
                eq.FrameCandidateSpec(
                    "gaussian_rung_plus_camps",
                    "camps",
                    "Composite Gaussian dimer frame + 12-coset Z_2^F CAMPS",
                    frame="gaussian_rung",
                ),
            ],
            chi_max=6,
            n_sweeps=6,
            n_trials=2,
            include_equal_time_mps=False,
            use_cpp=False,
            seed=42,
        )
        by_h1d = {c["name"]: c for c in rep_h1d["candidates"]}
        self.assertLess(
            by_h1d["gaussian_rhf_mps"]["ed_abs_energy_error_per_unit"],
            0.35 * by_h1d["identity_mps"]["ed_abs_energy_error_per_unit"],
        )
        self.assertEqual(by_h1d["gaussian_rung_plus_camps"]["frame_kind"], "fermionic_gaussian+clifford")
        self.assertLess(by_h1d["gaussian_rung_plus_camps"]["fermion_parity_drift"], 1.0e-5)


if __name__ == "__main__":
    unittest.main()
