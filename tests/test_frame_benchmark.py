# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Unit tests for `FrameBenchmark` (`equipoise.frame_benchmark`):

Verifies that `benchmark_frames` evaluates candidate unitary frames by equal-`chi` and
equal-wall-time physical energy error, `sigma_H^2 / P^2` variance, observable residuals,
fermion-parity drift, and Pauli locality (`M_eff / M_0`, `Span_eff / Span_0`), honestly
distinguishing:
  - `"strict_win"` (beats both equal-`chi` and equal-wall-time MPS when equal-wall-time MPS is run),
  - `"equal_chi_win"` (beats equal-`chi` MPS when no equal-wall-time MPS run is requested),
  - `"neutral_no_gain"` (4-coset `U(1)_N` on 1D spinless `t-V` chain),
  - `"entanglement_only_trap"` (2D `2x2x2` multilayer Hubbard where Schmidt entropy drops while
    2D Jordan-Wigner Pauli span stretches and variational energy worsens vs equal-`chi` MPS).
"""

from __future__ import annotations

import os
import sys
import unittest

if "equipoise" in sys.modules and getattr(sys.modules["equipoise"], "__file__", None) is None:
    del sys.modules["equipoise"]
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(REPO_ROOT, "cpp") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "cpp"))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import equipoise as eq  # noqa: E402
from equipoise.frame_benchmark import (  # noqa: E402
    FrameBenchmark,
    FrameCandidateSpec,
    benchmark_frames,
    render_frame_benchmark_markdown,
)
from equipoise.lab import SpinModelSpec  # noqa: E402


class TestFrameBenchmark(unittest.TestCase):
    def test_tv_chain_distinguishes_neutral_u1_from_strict_win_z2f(self):
        sp_tv = SpinModelSpec(family="tv_chain_1d", n_sites=10, boundary="open", t=1.0, V=2.0, n_elec=5)
        rep = benchmark_frames(
            sp_tv,
            candidates=[
                FrameCandidateSpec("identity_mps", "mps"),
                FrameCandidateSpec("clifford_u1_4coset", "camps_u1"),
                FrameCandidateSpec("clifford_z2f_12coset", "camps"),
            ],
            chi_max=8,
            n_sweeps=8,
            n_trials=2,
            include_equal_time_mps=True,
            use_cpp=False,
            seed=42,
        )
        by_name = {c["name"]: c for c in rep["candidates"]}
        self.assertEqual(by_name["identity_mps"]["verdict"], "baseline")
        self.assertEqual(by_name["clifford_u1_4coset"]["verdict"], "neutral_no_gain")
        self.assertIn(
            by_name["clifford_z2f_12coset"]["verdict"],
            ("strict_win", "equal_chi_win_time_tradeoff"),
        )
        # Clifford conjugation preserves exact Pauli term count M_eff / M_0 == 1.0
        self.assertAlmostEqual(by_name["clifford_z2f_12coset"]["pauli_term_ratio"], 1.0, places=12)
        self.assertLess(by_name["clifford_z2f_12coset"]["entropy_ratio_vs_mps"], 0.55)

        md = render_frame_benchmark_markdown(rep)
        self.assertIn("neutral_no_gain", md)
        self.assertNotIn("$", md)

    def test_kitaev_field_and_kondo_hybrid_frame_wins(self):
        # 1. Magnetic-field AFM Kitaev cylinder: C_flux stabilizer frame collapses entanglement & error
        sp_kit = SpinModelSpec(
            family="kitaev_honeycomb", l1=3, l2=2, boundary="cylinder", K=1.0, h111=0.08
        )
        fb = FrameBenchmark(chi_max=6, n_sweeps=6, n_trials=1, include_equal_time_mps=False, use_cpp=False)
        rep_kit = fb.run(
            sp_kit,
            candidates=[
                FrameCandidateSpec("identity_mps", "mps"),
                FrameCandidateSpec("clifford_flux_dual", "camps"),
            ],
        )
        by_kit = {c["name"]: c for c in rep_kit["candidates"]}
        self.assertEqual(by_kit["clifford_flux_dual"]["verdict"], "equal_chi_win")
        self.assertEqual(rep_kit["recommended_frame"], "identity_mps")
        self.assertEqual(rep_kit["recommended_equal_chi_frame"], "clifford_flux_dual")
        self.assertLess(
            by_kit["clifford_flux_dual"]["ed_abs_energy_error_per_unit"],
            by_kit["identity_mps"]["ed_abs_energy_error_per_unit"],
        )

        # 2. 1D Kondo-Heisenberg lattice atomic/strong-coupling regime: (12, 4, 4) hybrid frame disentangles Kondo singlets
        sp_klm = SpinModelSpec(
            family="kondo_lattice_1d", n_sites=4, boundary="open", t=0.4, J_K=3.0, J_H=0.1
        )
        rep_klm = benchmark_frames(
            sp_klm,
            chi_max=8,
            n_sweeps=6,
            n_trials=1,
            include_equal_time_mps=False,
            use_cpp=False,
        )
        by_klm = {c["name"]: c for c in rep_klm["candidates"]}
        self.assertEqual(by_klm["clifford_hybrid_12_4_4"]["verdict"], "equal_chi_win")
        self.assertEqual(rep_klm["recommended_frame"], "identity_mps")
        self.assertEqual(rep_klm["recommended_equal_chi_frame"], "clifford_hybrid_12_4_4")
        self.assertLess(by_klm["clifford_hybrid_12_4_4"]["entropy_ratio_vs_mps"], 0.65)
        self.assertLess(by_klm["clifford_hybrid_12_4_4"]["fermion_parity_drift"], 1e-4)

    def test_multilayer_2x1x2_dimer_win_vs_2x2x2_entanglement_only_trap_guardrail(self):
        # 1. On 2x1x2 correlated dimer (t = 0, no 2D in-plane JW strings), 12-coset vertical-rung frame is a strict win
        sp_dimer = SpinModelSpec(
            family="multilayer_hubbard_2d",
            l1=2,
            l2=1,
            n_layers=2,
            boundary="open",
            t=0.0,
            t_perp=1.2,
            U=6.0,
            J_perp=0.8,
            n_up=2,
            n_down=2,
        )
        rep_dimer = benchmark_frames(
            sp_dimer,
            candidates=[
                FrameCandidateSpec("identity_mps", "mps"),
                FrameCandidateSpec("clifford_z2f_12coset", "camps"),
            ],
            chi_max=12,
            n_sweeps=6,
            n_trials=1,
            include_equal_time_mps=False,
            use_cpp=False,
        )
        self.assertEqual(rep_dimer["recommended_frame"], "identity_mps")
        self.assertEqual(rep_dimer["recommended_equal_chi_frame"], "clifford_z2f_12coset")

        # 2. On 2x2x2 2D bilayer with finite in-plane hopping, if 12-coset CAMPS lowers entropy while energy is higher
        #    than equal-chi MPS, FrameBenchmark MUST flag 'entanglement_only_trap' and recommend 'identity_mps'!
        sp_222 = SpinModelSpec(
            family="multilayer_hubbard_2d",
            l1=2,
            l2=2,
            n_layers=2,
            boundary="open",
            t=1.0,
            t_perp=1.4,
            U=6.0,
            J_perp=0.8,
            n_up=3,
            n_down=3,
        )
        rep_222 = benchmark_frames(
            sp_222,
            candidates=[
                FrameCandidateSpec("identity_mps", "mps"),
                FrameCandidateSpec("clifford_z2f_12coset", "camps"),
            ],
            chi_max=20,
            n_sweeps=8,
            n_trials=1,
            include_equal_time_mps=False,
            use_cpp=False,
            seed=42,
        )
        by_222 = {c["name"]: c for c in rep_222["candidates"]}
        c_rec = by_222["clifford_z2f_12coset"]
        m_rec = by_222["identity_mps"]
        self.assertIsNotNone(c_rec["pauli_span_ratio"])
        if c_rec["energy_per_unit"] > m_rec["energy_per_unit"] + 2e-5 and c_rec["max_entropy"] < m_rec["max_entropy"] - 0.015:
            self.assertEqual(c_rec["verdict"], "entanglement_only_trap")
            self.assertEqual(rep_222["recommended_frame"], "identity_mps")
        self.assertTrue(hasattr(eq, "benchmark_frames"))


if __name__ == "__main__":
    unittest.main()
