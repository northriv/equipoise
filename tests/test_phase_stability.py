# Copyright (c) 2026 Kentaro KITAGA
# SPDX-License-Identifier: MIT
"""
Unit tests for `equipoise.phase_stability`: pure-NumPy (zero scipy) N-component convex hull,
rank-deficient pseudo-binary subspaces, P*DeltaV & 3rd-order Birch-Murnaghan EOS enthalpy,
pressure-stabilization crossover detection, and QE `pw.x` `vc-relax` ingestion.
"""

from __future__ import annotations

import unittest

import numpy as np

import equipoise as eq


class TestPhaseStabilityConvexHull(unittest.TestCase):
    def test_pseudo_binary_homologous_series_in_ternary_space(self) -> None:
        """
        Generic homologous series A_{n+1} B_n X_{2n+2} = A2BX4 + (n-1)*ABX2 lies on a 1D
        tie-line inside 3-element (A, B, X) composition space (rank = 2 < 3).
        The SVD rank-reduced simplex solver must compute exact hull distances & stoichiometry.
        """
        e_end1 = -20.0  # A2BX4 (7 atoms)
        e_end2 = -12.0  # ABX2  (4 atoms)
        # Construct n=2 (A3B2X6, 11 atoms) strictly stable by -0.020 eV/atom below tie-line,
        # and n=3 (A4B3X8, 15 atoms) metastable by +0.015 eV/atom above the n=2..ABX2 facet.
        e_n2 = (e_end1 + e_end2) - 0.020 * 11.0
        # On tie-line between A3B2X6 + ABX2 = A4B3X8:
        e_n3_facet = e_n2 + e_end2
        e_n3 = e_n3_facet + 0.015 * 15.0

        entries = [
            eq.PhaseThermodynamicEntry("A2BX4", {"A": 2, "B": 1, "X": 4}, e_end1, volume_angstrom3_per_fu=90.0),
            eq.PhaseThermodynamicEntry("ABX2", {"A": 1, "B": 1, "X": 2}, e_end2, volume_angstrom3_per_fu=52.0),
            eq.PhaseThermodynamicEntry("A3B2X6", {"A": 3, "B": 2, "X": 6}, e_n2, volume_angstrom3_per_fu=140.0),
            eq.PhaseThermodynamicEntry("A4B3X8", {"A": 4, "B": 3, "X": 8}, e_n3, volume_angstrom3_per_fu=190.0),
        ]
        rep = eq.compute_convex_hull_stability(entries, pressure_GPa=0.0)
        self.assertLess(rep.max_duality_gap_eV_per_atom, 1.0e-11)
        self.assertEqual(set(rep.stable_phases), {"A2BX4", "ABX2", "A3B2X6"})

        p_n2 = rep.point_by_name("A3B2X6")
        self.assertTrue(p_n2.is_stable)
        self.assertAlmostEqual(p_n2.energy_above_hull_meV_per_atom, 0.0, places=9)
        self.assertIsNotNone(p_n2.inverse_hull_distance_meV_per_atom)
        # analytic: removing A3B2X6 leaves A2BX4 + ABX2 as the lowest hull facet, giving exactly -20.0 meV/atom
        self.assertAlmostEqual(float(p_n2.inverse_hull_distance_meV_per_atom), -20.0, places=8)

        p_n3 = rep.point_by_name("A4B3X8")
        self.assertFalse(p_n3.is_stable)
        self.assertAlmostEqual(p_n3.energy_above_hull_meV_per_atom, 15.0, places=9)
        # Exact stoichiometric decomposition: A4B3X8 -> 1.0 A3B2X6 + 1.0 ABX2
        self.assertAlmostEqual(p_n3.decomposition_formula_coefficients["A3B2X6"], 1.0, places=9)
        self.assertAlmostEqual(p_n3.decomposition_formula_coefficients["ABX2"], 1.0, places=9)
        # Reaction volume: V(A4B3X8) - (V(A3B2X6) + V(ABX2)) = 190 - (140 + 52) = -2.0 A^3/f.u.
        self.assertAlmostEqual(float(p_n3.reaction_delta_volume_angstrom3_per_fu), -2.0, places=9)

    def test_quaternary_hull_and_polymorph_ranking(self) -> None:
        """4-element (A, B, C, X) hull with competing polymorphs at the same composition."""
        entries = [
            eq.PhaseThermodynamicEntry("A", {"A": 1}, -2.0),
            eq.PhaseThermodynamicEntry("B", {"B": 1}, -3.0),
            eq.PhaseThermodynamicEntry("C", {"C": 1}, -4.0),
            eq.PhaseThermodynamicEntry("X", {"X": 1}, -1.0),
            eq.PhaseThermodynamicEntry("ABCX_low", {"A": 1, "B": 1, "C": 1, "X": 1}, -12.0),
            eq.PhaseThermodynamicEntry("ABCX_high", {"A": 1, "B": 1, "C": 1, "X": 1}, -11.6),
        ]
        rep = eq.compute_convex_hull_stability(entries)
        self.assertLess(rep.max_duality_gap_eV_per_atom, 1.0e-11)
        self.assertTrue(rep.point_by_name("ABCX_low").is_stable)
        self.assertFalse(rep.point_by_name("ABCX_high").is_stable)
        # analytic: (-11.6 - (-12.0)) / 4 atoms = 0.1 eV/atom = 100 meV/atom
        self.assertAlmostEqual(rep.point_by_name("ABCX_high").energy_above_hull_meV_per_atom, 100.0, places=9)
        self.assertAlmostEqual(rep.point_by_name("ABCX_high").decomposition_formula_coefficients["ABCX_low"], 1.0, places=9)

    def test_linear_pv_pressure_stabilization_crossover(self) -> None:
        """
        Dense metastable phase AB2 (Delta E0 = +0.10 eV/f.u., Delta V0 = -2.0 A^3/f.u.)
        must stabilize onto the convex hull at exact P_c = -Delta E0 / (Delta V0 * EV_PER_GPA_A3).
        """
        delta_e0 = 0.10
        delta_v0 = -2.0
        p_c_exact = -delta_e0 / (delta_v0 * eq.EV_PER_GPA_ANGSTROM3)

        entries = [
            eq.PhaseThermodynamicEntry("A", {"A": 1}, -5.0, volume_angstrom3_per_fu=20.0),
            eq.PhaseThermodynamicEntry("B", {"B": 1}, -4.0, volume_angstrom3_per_fu=15.0),
            eq.PhaseThermodynamicEntry("AB2", {"A": 1, "B": 2}, -13.0 + delta_e0, volume_angstrom3_per_fu=50.0 + delta_v0),
        ]
        scan = eq.scan_convex_hull_pressure(entries, pressures_GPa=[0.0, 5.0, 10.0, 15.0])
        self.assertEqual(len(scan.transitions), 1)
        tr = scan.transitions[0]
        self.assertEqual(tr.phase_name, "AB2")
        self.assertEqual(tr.direction, "stabilizes")
        self.assertAlmostEqual(tr.transition_pressure_GPa, p_c_exact, places=6)
        self.assertFalse(scan.reports[0].point_by_name("AB2").is_stable)
        self.assertTrue(scan.reports[-1].point_by_name("AB2").is_stable)

    def test_birch_murnaghan_eos_and_thermodynamic_identity(self) -> None:
        """
        Verify exact dH/dP = V(P) identity for 3rd-order Birch-Murnaghan compressible enthalpy
        and exact round-trip recovery of (E0, V0, B0, B0') from multi-volume & 2-pressure fits.
        """
        e0, v0, b0, bp = -100.0, 120.0, 145.0, 4.3
        entry = eq.PhaseThermodynamicEntry(
            "BM_phase",
            {"A": 1, "B": 1},
            energy_eV_per_fu=e0,
            volume_angstrom3_per_fu=v0,
            bulk_modulus_GPa=b0,
            bulk_modulus_prime=bp,
        )
        p_test = 15.0
        dp = 1.0e-4
        h_plus = entry.enthalpy_eV_per_fu(p_test + dp)
        h_minus = entry.enthalpy_eV_per_fu(p_test - dp)
        dh_dp_num = (h_plus - h_minus) / (2.0 * dp * eq.EV_PER_GPA_ANGSTROM3)
        v_p = entry.volume_at_pressure_angstrom3_per_fu(p_test)
        assert v_p is not None
        # analytic: dH/dP = V(P) identically at T = 0
        self.assertAlmostEqual(dh_dp_num, v_p, places=7)

        # Closed-form 2-pressure B0 recovery
        b0_rec = eq.fit_birch_murnaghan_from_pressure_points(e0, v0, p_test, v_p, b0_prime=bp)
        self.assertAlmostEqual(b0_rec, b0, places=9)

        # Multi-volume EOS fit recovery
        vols = np.linspace(0.88 * v0, 1.08 * v0, 9)
        enes = [eq.birch_murnaghan_energy_and_pressure(v, e0, v0, b0, bp)[0] for v in vols]
        fit = eq.fit_birch_murnaghan_eos(vols, enes)
        self.assertAlmostEqual(fit["e0_eV"], e0, places=7)
        self.assertAlmostEqual(fit["v0_angstrom3"], v0, places=6)
        self.assertAlmostEqual(fit["b0_GPa"], b0, places=4)
        self.assertAlmostEqual(fit["b0_prime"], bp, places=3)

    def test_phase_entry_from_qe_pw_output(self) -> None:
        """Verify QE `vc-relax` energy, volume, stress trace, and stoichiometry parsing."""
        synthetic_pw_out = """
     unit-cell volume          =     400.0000 (a.u.)^3
!    total energy              =    -100.00000000 Ry
     bfgs converged in  5 scf cycles and  4 bfgs steps
CELL_PARAMETERS (angstrom)
   4.000000000   0.000000000   0.000000000
   0.000000000   4.000000000   0.000000000
   0.000000000   0.000000000   3.500000000
ATOMIC_POSITIONS (crystal)
A             0.5000000000        0.5000000000        0.5000000000
B             0.0000000000        0.0000000000        0.0000000000
X             0.5000000000        0.0000000000        0.0000000000
X             0.0000000000        0.5000000000        0.0000000000
     Final scf calculation at the relaxed structure.
!    total energy              =    -100.50000000 Ry
          total   stress  (Ry/bohr**3)                   (kbar)     P=      150.00
   JOB DONE.
"""
        ent = eq.phase_entry_from_qe_pw_output("ABX2_hp", synthetic_pw_out, formula_units_Z=1)
        self.assertEqual(ent.composition, {"A": 1.0, "B": 1.0, "X": 2.0})
        # definition: synthetic pw.x fixture specifies final total energy -100.5 Ry for Z=1
        self.assertAlmostEqual(ent.energy_eV_per_fu, -100.5 * eq.phase_stability.RY_TO_EV, places=9)
        self.assertAlmostEqual(float(ent.volume_angstrom3_per_fu), 56.0, places=9)
        self.assertAlmostEqual(ent.reference_pressure_GPa, 15.0, places=9)
        self.assertTrue(ent.metadata["bfgs_converged"])
        self.assertTrue(ent.metadata["job_done"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
