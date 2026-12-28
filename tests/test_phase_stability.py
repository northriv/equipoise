# Copyright (c) 2026 Kentaro KITAGAWA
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

    def test_balance_and_evaluate_reaction_thermodynamics(self) -> None:
        """
        Verify automatic SVD stoichiometric balancing and exact Delta H(P), Delta E(P),
        Delta V(P), and P * Delta V evaluation (without P*V double-counting).
        """
        entries = [
            eq.PhaseThermodynamicEntry("A2X3", {"A": 2, "X": 3}, -30.0, volume_angstrom3_per_fu=84.0),
            eq.PhaseThermodynamicEntry("AY3", {"A": 1, "Y": 3}, -21.0, volume_angstrom3_per_fu=57.0),
            eq.PhaseThermodynamicEntry("AXY", {"A": 1, "X": 1, "Y": 1}, -17.36, volume_angstrom3_per_fu=49.0),
        ]
        # Automatic balance: (1/3) A2X3 + (1/3) AY3 -> 1 AXY
        r_map, p_map = eq.balance_reaction_stoichiometry(
            entries, ["A2X3", "AY3"], ["AXY"], anchor_phase="AXY", anchor_coeff=1.0
        )
        self.assertAlmostEqual(r_map["A2X3"], 1.0 / 3.0, places=10)
        self.assertAlmostEqual(r_map["AY3"], 1.0 / 3.0, places=10)
        self.assertAlmostEqual(p_map["AXY"], 1.0, places=10)

        rep0 = eq.evaluate_reaction_thermodynamics(entries, ["A2X3", "AY3"], ["AXY"], pressure_GPa=0.0)
        # analytic: -17.36 - (1/3)*(-30.0) - (1/3)*(-21.0) = -0.36 eV; -0.36 / 3 atoms = -120 meV/atom
        self.assertAlmostEqual(rep0.delta_enthalpy_eV, -0.36, places=10)
        self.assertAlmostEqual(rep0.delta_enthalpy_meV_per_atom, -120.0, places=9)
        self.assertAlmostEqual(float(rep0.delta_volume_angstrom3), 49.0 - (84.0 + 57.0) / 3.0, places=10)

        # At P = 15 GPa, Delta H = Delta E + P * Delta V
        p_gpa = 15.0
        dv_exact = 49.0 - (84.0 + 57.0) / 3.0
        pv_exact = p_gpa * dv_exact * eq.EV_PER_GPA_ANGSTROM3
        rep15 = eq.evaluate_reaction_thermodynamics(
            entries, {"A2X3": 1.0 / 3.0, "AY3": 1.0 / 3.0}, {"AXY": 1.0}, pressure_GPa=p_gpa
        )
        self.assertAlmostEqual(rep15.delta_internal_energy_eV, -0.36, places=10)
        self.assertAlmostEqual(float(rep15.pv_contribution_eV), pv_exact, places=10)
        self.assertAlmostEqual(rep15.delta_enthalpy_eV, -0.36 + pv_exact, places=10)

        # Birch-Murnaghan compressible entries must satisfy Delta H = Delta E(V(P)) + P * Delta V(P)
        bm_entries = [
            eq.PhaseThermodynamicEntry("A2X3", {"A": 2, "X": 3}, -30.0, volume_angstrom3_per_fu=84.0, bulk_modulus_GPa=110.0),
            eq.PhaseThermodynamicEntry("AY3", {"A": 1, "Y": 3}, -21.0, volume_angstrom3_per_fu=57.0, bulk_modulus_GPa=95.0),
            eq.PhaseThermodynamicEntry("AXY", {"A": 1, "X": 1, "Y": 1}, -17.36, volume_angstrom3_per_fu=49.0, bulk_modulus_GPa=120.0),
        ]
        rep_bm = eq.evaluate_reaction_thermodynamics(bm_entries, ["A2X3", "AY3"], ["AXY"], pressure_GPa=p_gpa)
        self.assertAlmostEqual(
            rep_bm.delta_enthalpy_eV,
            rep_bm.delta_internal_energy_eV + float(rep_bm.pv_contribution_eV),
            places=10,
        )

        # Atom-imbalanced explicit coefficients and reversed reaction must raise ValueError
        with self.assertRaises(ValueError):
            eq.evaluate_reaction_thermodynamics(entries, {"A2X3": 1.0, "AY3": 1.0}, {"AXY": 1.0})
        with self.assertRaises(ValueError):
            eq.balance_reaction_stoichiometry(entries, ["A2X3", "AXY"], ["AY3"])

    def test_estimate_dilute_substitution_solubility(self) -> None:
        """
        Verify convex-hull marginal substitution enthalpy, supercell invariance, metastable-host
        differential tangent, exothermic incorporation, and lattice-gas equilibrium solubility.
        """
        # Generic 4-element hull (A, B, X, Y):
        # Reference sink reaction for 1 Y replacing 1 X in host A3B2X7 -> A3B2X6Y:
        #   A3B2X6Y -> A2BX4 + BX + AXY  (exact: A=3, B=2, X=6, Y=1)
        e_a2x3, v_a2x3 = -30.0, 80.0
        e_bx, v_bx = -10.0, 18.0
        e_ay3, v_ay3 = -21.0, 56.0
        e_axy, v_axy = -17.5, 48.0  # stable sink below (1/3 A2X3 + 1/3 AY3 = -17.0)
        e_a2bx4, v_a2bx4 = -40.5, 94.0  # stable below A2X3 + BX = -40.0
        e_abx3, v_abx3 = -28.0, 56.0
        # Stable host A3B2X7 (12 atoms) below A2BX4 + ABX3 = -68.5 by -0.20 eV/fu
        e_host, v_host = -68.7, 148.0
        # Sink combination enthalpy for A3B2X6Y: A2BX4 + BX + AXY = -40.5 - 10.0 - 17.5 = -68.0
        # Set A3B2X6Y endothermic by exactly +0.45 eV/Y above A2BX4 + BX + AXY at P = 0 GPa,
        # and denser by -2.0 A^3/fu relative to A2BX4 + BX + AXY (V_sinks = 94 + 18 + 48 = 160 A^3).
        dh_sub_p0_exact = 0.45
        e_sub = -68.0 + dh_sub_p0_exact
        v_sub = 158.0

        hull_entries = [
            eq.PhaseThermodynamicEntry("A2X3", {"A": 2, "X": 3}, e_a2x3, volume_angstrom3_per_fu=v_a2x3),
            eq.PhaseThermodynamicEntry("BX", {"B": 1, "X": 1}, e_bx, volume_angstrom3_per_fu=v_bx),
            eq.PhaseThermodynamicEntry("AY3", {"A": 1, "Y": 3}, e_ay3, volume_angstrom3_per_fu=v_ay3),
            eq.PhaseThermodynamicEntry("AXY", {"A": 1, "X": 1, "Y": 1}, e_axy, volume_angstrom3_per_fu=v_axy),
            eq.PhaseThermodynamicEntry("A2BX4", {"A": 2, "B": 1, "X": 4}, e_a2bx4, volume_angstrom3_per_fu=v_a2bx4),
            eq.PhaseThermodynamicEntry("ABX3", {"A": 1, "B": 1, "X": 3}, e_abx3, volume_angstrom3_per_fu=v_abx3),
            eq.PhaseThermodynamicEntry("A3B2X7", {"A": 3, "B": 2, "X": 7}, e_host, volume_angstrom3_per_fu=v_host),
        ]
        sub_entry = eq.PhaseThermodynamicEntry("A3B2X6Y", {"A": 3, "B": 2, "X": 6, "Y": 1}, e_sub, volume_angstrom3_per_fu=v_sub)

        temps = [800.0, 1400.0]
        m_sites = 2.0
        rep0 = eq.estimate_dilute_substitution_solubility(
            hull_entries,
            "A3B2X7",
            sub_entry,
            site_multiplicity_per_host_fu=m_sites,
            temperatures_K=temps,
            pressure_GPa=0.0,
        )
        self.assertTrue(rep0.host_is_on_hull)
        self.assertFalse(rep0.is_exothermic_incorporation)
        # analytic: A3B2X6Y lies exactly +0.45 eV/Y above A2BX4 + BX + AXY
        self.assertAlmostEqual(rep0.marginal_enthalpy_eV_per_substituent, dh_sub_p0_exact, places=9)
        self.assertAlmostEqual(rep0.competing_sink_phases["AXY"], 1.0, places=6)
        for t_k in temps:
            y_exact = m_sites / (1.0 + float(np.exp(dh_sub_p0_exact / (eq.KB_EV_PER_K * t_k))))
            self.assertAlmostEqual(rep0.max_solubility_per_host_fu[t_k], y_exact, places=9)

        # High-pressure P = 15 GPa check: denser (4/3 A2BX4 + 2/3 BX + 1/3 AY3, V=156 A^3)
        # overtakes (A2BX4 + BX + AXY, V=160 A^3) on the convex hull at 15 GPa!
        p_gpa = 15.0
        h_sinks_p15 = (
            (4.0 / 3.0) * (e_a2bx4 + p_gpa * v_a2bx4 * eq.EV_PER_GPA_ANGSTROM3)
            + (2.0 / 3.0) * (e_bx + p_gpa * v_bx * eq.EV_PER_GPA_ANGSTROM3)
            + (1.0 / 3.0) * (e_ay3 + p_gpa * v_ay3 * eq.EV_PER_GPA_ANGSTROM3)
        )
        dh_sub_p15_exact = (e_sub + p_gpa * v_sub * eq.EV_PER_GPA_ANGSTROM3) - h_sinks_p15
        rep15 = eq.estimate_dilute_substitution_solubility(
            hull_entries,
            "A3B2X7",
            sub_entry,
            site_multiplicity_per_host_fu=m_sites,
            temperatures_K=temps,
            pressure_GPa=p_gpa,
        )
        self.assertAlmostEqual(rep15.marginal_enthalpy_eV_per_substituent, dh_sub_p15_exact, places=8)
        self.assertAlmostEqual(rep15.competing_sink_phases["AY3"], 1.0 / 3.0, places=6)
        self.assertGreater(rep15.max_solubility_per_host_fu[1400.0], rep0.max_solubility_per_host_fu[1400.0])

        # 2x1x1 supercell (A6B4X13Y = A3B2X7 + A3B2X6Y) must give identical marginal dH & solubility
        super_entry = eq.PhaseThermodynamicEntry(
            "A6B4X13Y_2x1x1",
            {"A": 6, "B": 4, "X": 13, "Y": 1},
            e_host + e_sub,
            volume_angstrom3_per_fu=v_host + v_sub,
        )
        rep_super = eq.estimate_dilute_substitution_solubility(
            hull_entries,
            "A3B2X7",
            super_entry,
            site_multiplicity_per_host_fu=m_sites,
            temperatures_K=temps,
            substitutions_per_entry=1.0,
            host_formula_units_per_entry=2.0,
            pressure_GPa=0.0,
        )
        self.assertAlmostEqual(rep_super.marginal_enthalpy_eV_per_substituent, dh_sub_p0_exact, places=9)
        self.assertAlmostEqual(rep_super.max_solubility_per_host_fu[1400.0], rep0.max_solubility_per_host_fu[1400.0], places=9)

        # Exothermic incorporation check (dH_sub = -0.25 eV/Y -> is_exothermic_incorporation=True, y_max > M/2)
        sub_exo = eq.PhaseThermodynamicEntry(
            "A3B2X6Y_exo",
            {"A": 3, "B": 2, "X": 6, "Y": 1},
            -68.0 - 0.25,
            volume_angstrom3_per_fu=v_sub,
        )
        rep_exo = eq.estimate_dilute_substitution_solubility(
            hull_entries,
            "A3B2X7",
            sub_exo,
            site_multiplicity_per_host_fu=m_sites,
            temperatures_K=[600.0],
            pressure_GPa=0.0,
        )
        self.assertTrue(rep_exo.is_exothermic_incorporation)
        self.assertAlmostEqual(rep_exo.marginal_enthalpy_eV_per_substituent, -0.25, places=8)
        self.assertGreater(rep_exo.max_solubility_per_host_fu[600.0], 0.99 * m_sites)

    def test_audit_regressions_unstable_host_polymorph_bm3_refp_and_landau(self) -> None:
        # 1. Unstable host in dilute substitution solubility: supercell size invariance (PS-2)
        e_a, e_b, e_c = -1.0, -2.0, -3.0
        # Host AB is +0.20 eV/fu above A + B; substituting B->C into AB_meta costs (0.35 - 0.20) = +0.15 eV per C
        entries_uh = [
            eq.PhaseThermodynamicEntry("A", {"A": 1}, e_a),
            eq.PhaseThermodynamicEntry("B", {"B": 1}, e_b),
            eq.PhaseThermodynamicEntry("C", {"C": 1}, e_c),
            eq.PhaseThermodynamicEntry("AB_meta", {"A": 1, "B": 1}, e_a + e_b + 0.20),
        ]
        sub1 = eq.PhaseThermodynamicEntry("AC_1", {"A": 1, "C": 1}, e_a + e_c + 0.35)
        sub4 = eq.PhaseThermodynamicEntry("A4B3C", {"A": 4, "B": 3, "C": 1}, 3 * (e_a + e_b + 0.20) + (e_a + e_c + 0.35))
        r1 = eq.estimate_dilute_substitution_solubility(
            entries_uh, "AB_meta", sub1, site_multiplicity_per_host_fu=1.0, temperatures_K=[900.0]
        )
        r4 = eq.estimate_dilute_substitution_solubility(
            entries_uh, "AB_meta", sub4, site_multiplicity_per_host_fu=1.0, temperatures_K=[900.0],
            substitutions_per_entry=1.0, host_formula_units_per_entry=4.0,
        )
        self.assertAlmostEqual(r1.marginal_enthalpy_eV_per_substituent, 0.15, places=9)
        self.assertAlmostEqual(r4.marginal_enthalpy_eV_per_substituent, 0.15, places=9)

        # 2. Same-composition polymorph transition in scan_convex_hull_pressure (PS-4)
        # dE = 0.20 eV, dV = -4.0 A^3 => Pc = 0.20 / (4.0 * EV_PER_GPA_ANGSTROM3)
        pc_exact = 0.20 / (4.0 * eq.EV_PER_GPA_ANGSTROM3)
        poly = [
            eq.PhaseThermodynamicEntry("M_lp", {"M": 1}, -5.0, volume_angstrom3_per_fu=22.0),
            eq.PhaseThermodynamicEntry("M_hp", {"M": 1}, -4.8, volume_angstrom3_per_fu=18.0),
        ]
        scan = eq.scan_convex_hull_pressure(poly, [0.0, 4.0, 12.0, 16.0])
        self.assertEqual(len(scan.transitions), 2)
        for tr in scan.transitions:
            self.assertAlmostEqual(tr.transition_pressure_GPa, pc_exact, places=6)

        # 3. Nonzero reference_pressure_GPa BM3 inversion (PS-5)
        v0, b0, bp, e0 = 25.0, 110.0, 4.2, -12.0
        v10 = eq.solve_birch_murnaghan_volume(10.0, v0, b0, bp)
        e10, _ = eq.birch_murnaghan_energy_and_pressure(v10, e0, v0, b0, bp)
        ent_ref10 = eq.PhaseThermodynamicEntry(
            "X", {"X": 1}, energy_eV_per_fu=e10, volume_angstrom3_per_fu=v10,
            bulk_modulus_GPa=b0, bulk_modulus_prime=bp, reference_pressure_GPa=10.0,
        )
        self.assertAlmostEqual(float(ent_ref10.volume_at_pressure_angstrom3_per_fu(0.0) or 0.0), v0, places=6)
        self.assertAlmostEqual(ent_ref10.enthalpy_eV_per_fu(0.0), e0, places=6)

        # 4. Landau soft-mode pressure fit: bidirectional A(P) sign change (+ -> - at P=30) & no crossing -> None (PS-6)
        probes_hi = {
            p_v: {q_v: 0.5 * (0.2 * (30.0 - p_v)) * (q_v ** 2) + 0.25 * 4.0 * (q_v ** 4) for q_v in (0.0, 0.2, 0.4)}
            for p_v in (20.0, 35.0, 45.0)
        }
        fit_hi = eq.fit_landau_soft_mode_pressure(probes_hi)
        self.assertIsNotNone(fit_hi.critical_pressure_GPa)
        self.assertAlmostEqual(float(fit_hi.critical_pressure_GPa or 0.0), 30.0, places=6)
        probes_const = {
            p_v: {q_v: 0.5 * 1.0 * (q_v ** 2) + 0.25 * 4.0 * (q_v ** 4) for q_v in (0.0, 0.2, 0.4)}
            for p_v in (0.0, 5.0, 10.0)
        }
        fit_none = eq.fit_landau_soft_mode_pressure(probes_const)
        self.assertIsNone(fit_none.critical_pressure_GPa)


if __name__ == "__main__":
    unittest.main(verbosity=2)
