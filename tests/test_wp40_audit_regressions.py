# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
WP40 Mutation-Proof Regression Tests
====================================
Covers WP40 findings (`V19-1`–`V19-13`, unharnessed small items, and unprotected
test items from `docs/audits/AUDIT_HANDOFF_WP40.md`):
  - `melt_growth`: Scheil full crystallization & strong trace uptake (`V19-1`),
    non-zero initial evaporation refusal, peritectic zero-window `follow_crystallization_path=False`.
  - `solid_state_synthesis`: overdetermined precursor permutation invariance &
    non-uniqueness warning (`V19-2`).
  - `container_compatibility`: external-overpressure above/below softening point (`V19-3`),
    cross-reaction formability invariance under inert elemental additions (`V19-10`).
  - `pourbaix_leaching`: open aqueous ligand chemical potential (`V19-4`), missing
    free-ligand / ligand-only refusals, `h2o_gibbs_eV` leaching-window shift (`V19-12`).
  - `powder_xrd`: small-crystallite window independence (`V19-5`), Kalpha2 window
    metadata, noise-aware fraction SEs & collinearity identifiability (`V19-6`),
    and lattice-strain phase-swap degeneracy detection (`V19-7`).
  - `ttt_kinetics`: temperature-order invariance of nose & tiny-fraction JMAK time (`V19-11`).
  - `fluctuation_instability`, `fluctuation_flex_hf`, `fluctuation_flex`:
    5-layer weakly coupled default `gap_max_iter=None` convergence (`V19-8`),
    `pin_orbital_occupations` cutoff warning + `stop_reason` (`V19-9`),
    unknown `**flex_kwargs` refusal, and static HF `audit_flex` residual `None`.
All tests use inputs distinct from `docs/audits/audit_repro_wp40.py` and obey
`docs/verification_policy.md` (V1-V3).
"""

from __future__ import annotations

import itertools
import math
import unittest
import warnings

import numpy as np

from equipoise import container_compatibility as cc
from equipoise import fluctuation_flex as ff
from equipoise import fluctuation_flex_hf as fhf
from equipoise import fluctuation_instability as fi
from equipoise import fluctuation_pairing as fp
from equipoise import melt_growth as mg
from equipoise import pourbaix_leaching as pl
from equipoise import powder_xrd as pxrd
from equipoise import solid_state_synthesis as sss
from equipoise import ttt_kinetics as ttt
from equipoise.abinitio import CrystalSite, CrystalStructure
from equipoise.phase_stability import PhaseThermodynamicEntry
from equipoise.verification import assert_falsifiable, within


def _bcc_crystal(name: str, a_A: float, species: str = "Fe") -> CrystalStructure:
    fcs = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)]
    sites = [
        CrystalSite(i, f"{species}{i}", species, fc, tuple(c * a_A for c in fc))
        for i, fc in enumerate(fcs)
    ]
    return CrystalStructure(np.diag([a_A, a_A, a_A]), sites, formula=name)


def _ideal_liquid(comps: list[str], t_m: float = 1500.0, dh: float = 0.25) -> mg.CalphadLiquidModel:
    return mg.CalphadLiquidModel(
        [mg.LiquidEndmemberSpec(c, {c: 1.0}, melting_point_K=t_m, enthalpy_of_fusion_eV_per_fu=dh) for c in comps]
    )


class TestWP40AuditRegressions(unittest.TestCase):
    def test_v19_1_scheil_full_crystallization_trace_and_nonzero_evap_start(self) -> None:
        # analytic (V19-1): when solid_fraction_target == 1.0, full melt crystallizes and
        # crystal average composition equals the initial melt solute fractions by conservation.
        sol = mg.SublatticePartitionSpec(
            name="M",
            site_multiplicity=1.0,
            species=("X", "Y"),
            liquid_component_map={"X": "X", "Y": "Y"},
            site_energies_eV={"X": 0.0, "Y": 0.045},
        )
        liq = _ideal_liquid(["X", "Y"])
        init_moles = {"X": 0.62, "Y": 0.38}
        res_full = mg.simulate_scheil_gulliver_crystallization(
            liquid_model=liq,
            sublattice=sol,
            initial_melt_moles=init_moles,
            temperatures_K=[1250.0, 1200.0, 1150.0],
            crystallized_formula_units_schedule=[0.0, 0.5, 1.0],
            n_substeps=10,
        )
        # analytic: exact conservation gives cumulative solid X fraction == 0.62
        mean_x = float(res_full.steps[-1].cumulative_site_fractions["X"])
        assert_falsifiable(
            lambda v: within(abs(v - 0.62), 1.0e-6),
            mean_x,
            0.38,
            what="V19-1 Scheil full crystallization conservation",
        )

        # analytic (V19-1 zero-solute flux branch): in a melt with inert solvent F=1.0, full solute
        # crystallization exhausts X and Y while liquid F remains (both dE=0 and dE=0.055).
        liq_flux = _ideal_liquid(["X", "Y", "F"])
        for de_val in (0.0, 0.055):
            sol_f = mg.SublatticePartitionSpec(
                name="M",
                site_multiplicity=1.0,
                species=("X", "Y"),
                liquid_component_map={"X": "X", "Y": "Y"},
                site_energies_eV={"X": 0.0, "Y": de_val},
            )
            res_f = mg.simulate_scheil_gulliver_crystallization(
                liquid_model=liq_flux,
                sublattice=sol_f,
                initial_melt_moles={"X": 0.35, "Y": 0.25, "F": 1.0},
                temperatures_K=list(np.linspace(1300.0, 1100.0, 11)),
                crystallized_formula_units_schedule=list(np.linspace(0.0, 0.60, 11)),
                n_substeps=6,
            )
            exp_x = 0.35 / 0.60  # analytic: exact solute conservation when all 0.60 mol crystallizes
            assert_falsifiable(
                lambda v: within(abs(v - exp_x), 1.0e-5),
                float(res_f.steps[-1].cumulative_site_fractions["X"]),
                0.25 / 0.60,
                what=f"V19-1 zero-solute flux branch dE={de_val}",
            )

        # analytic (V19-1): strongly preferred trace solute (dE = -1.35 eV at 1200 K -> exp(-dE/kT) > 1e5)
        # is taken up completely without false exhaustion error.
        sol_trace = mg.SublatticePartitionSpec(
            name="M",
            site_multiplicity=1.0,
            species=("X", "Tr"),
            liquid_component_map={"X": "X", "Tr": "Tr"},
            site_energies_eV={"X": 0.0, "Tr": -1.35},
        )
        liq_trace = _ideal_liquid(["X", "Tr"])
        res_tr = mg.simulate_scheil_gulliver_crystallization(
            liquid_model=liq_trace,
            sublattice=sol_trace,
            initial_melt_moles={"X": 0.9985, "Tr": 0.0015},
            temperatures_K=[1200.0, 1150.0],
            crystallized_formula_units_schedule=[0.0, 0.9],
            n_substeps=10,
        )
        # analytic: essentially all 0.0015 mol trace enters the 0.9 mol solid -> fraction ~ 0.0015 / 0.9
        expected_tr = 0.0015 / 0.9
        assert_falsifiable(
            lambda v: within(abs(v - expected_tr), 1.0e-5),
            float(res_tr.steps[-1].cumulative_site_fractions["Tr"]),
            0.0,
            what="V19-1 Scheil strong trace segregation",
        )

        # definition (WP40 small item): non-zero evaporated_solvent_moles_schedule[0] must be refused
        liq_evap = _ideal_liquid(["X", "Y", "F"])
        with self.assertRaises(ValueError):
            mg.simulate_scheil_gulliver_crystallization(
                liquid_model=liq_evap,
                sublattice=sol,
                initial_melt_moles={"X": 0.5, "Y": 0.5, "F": 1.0},
                temperatures_K=[1200.0, 1150.0],
                crystallized_formula_units_schedule=[0.0, 0.5],
                evaporated_solvent_moles_schedule={"F": [0.1, 0.2]},
                n_substeps=4,
            )

        s_x = mg.SolidPhaseSpec("SX", {"X": 1.0}, energy_eV_per_fu=0.0)
        with self.assertRaises(ValueError):
            mg.simulate_flux_evaporation_and_cooling(
                liquid_model=liq_evap,
                target_solid=s_x,
                initial_melt_moles={"X": 0.5, "Y": 0.5, "F": 1.0},
                temperatures_K=[1200.0, 1100.0],
                evaporated_solvent_moles_schedule={"F": [0.05, 0.2]},
            )

    def test_peritectic_zero_width_window_both_path_modes(self) -> None:
        # definition (WP40 test item): exact liquidus tie has primary_window_K == 0,
        # so has_primary_liquidus_window must be False for both follow_crystallization_path=True and False.
        liq_ab = _ideal_liquid(["A", "B"], t_m=1500.0, dh=0.25)
        s1 = mg.SolidPhaseSpec("Alpha", {"A": 1.0}, energy_eV_per_fu=0.0)
        s2 = mg.SolidPhaseSpec("Beta", {"B": 1.0}, energy_eV_per_fu=0.0)
        for follow in (False, True):
            scan = mg.scan_peritectic_liquidus_by_control(
                liq_ab,
                [s1, s2],
                "Alpha",
                [{"A": 0.5, "B": 0.5}],
                [0.0],
                lambda _c, _t: {},
                t_min_K=500.0,
                t_max_K=2000.0,
                follow_crystallization_path=follow,
            )
            self.assertFalse(scan[0].has_primary_liquidus_window)
            self.assertTrue(within(abs(scan[0].max_primary_window_K), 1.0e-12))

    def test_v19_2_overdetermined_precursor_permutation_invariance_and_warning(self) -> None:
        # analytic (V19-2): with open O and C, MO + TiO2 -> MTiO3 and MCO3 + TiO2 -> MTiO3 + CO2
        # have distinct driving forces; combining all three precursors is under-constrained and must be
        # permutation-invariant across all 6 precursor orders and warn "not unique".
        target = PhaseThermodynamicEntry("MTiO3", {"M": 1.0, "Ti": 1.0, "O": 3.0}, -15.5)
        p_mo = PhaseThermodynamicEntry("MO", {"M": 1.0, "O": 1.0}, -4.0)
        p_mco3 = PhaseThermodynamicEntry("MCO3", {"M": 1.0, "C": 1.0, "O": 3.0}, -8.2)
        p_tio2 = PhaseThermodynamicEntry("TiO2", {"Ti": 1.0, "O": 2.0}, -9.0)
        pool = [target, p_mo, p_mco3, p_tio2]
        open_mu = {"O": -1.0, "C": -3.0}

        # analytic pure-recipe driving forces (grand potential per conserved atom, 2 atoms M+Ti):
        # MO + TiO2 -> MTiO3: (-12.5 - (-3.0 + -7.0)) / 2 = -1.25 eV/atom = -1250 meV/atom
        # MCO3 + TiO2 -> MTiO3: (-12.5 - (-2.2 + -7.0)) / 2 = -1.65 eV/atom = -1650 meV/atom
        # Vertex average = -1450 meV/atom.
        perms = [list(p) for p in itertools.permutations(["MO", "MCO3", "TiO2"])]
        ranked = sss.rank_precursor_reaction_pathways(
            pool,
            target_phase="MTiO3",
            candidate_precursor_sets=perms,
            temperature_K=1000.0,
            open_chemical_potentials_eV=open_mu,
        )
        dgs = [float(r.total_driving_force_meV_per_atom) for r in ranked]
        for r in ranked:
            self.assertTrue(any("not unique" in w.lower() for w in r.warnings))
        # definition: exact permutation invariance across all 6 orderings
        spread = max(dgs) - min(dgs)
        assert_falsifiable(
            lambda s: within(s, 1.0e-9),
            spread,
            50.0,
            what="V19-2 precursor permutation spread",
        )
        # analytic: average over the two basic vertices is -1450.0 meV/atom
        assert_falsifiable(
            lambda v: within(abs(v - (-1450.0)), 1.0e-6),
            dgs[0],
            -1250.0,
            what="V19-2 average driving force across basic vertices",
        )

    def test_v19_3_and_v19_10_ampoule_softening_and_container_cross_reaction(self) -> None:
        # definition (V19-3): above softening point (1473 K), vacuum-sealed external overpressure
        # (p_ext > p_in) is NOT safe (is_safe is False) and must warn about softening.
        res_hot = cc.audit_sealed_ampoule_pressure_safety(
            inner_diameter_mm=8.0,
            outer_diameter_mm=11.0,
            temperature_K=1620.0,
            internal_pressure_bar=0.05,
            external_pressure_bar=1.0,
            softening_point_K=1473.0,
        )
        self.assertIs(res_hot.is_safe, False)
        self.assertTrue(any("soften" in w.lower() for w in res_hot.warnings))

        # definition (V19-3 control): below softening point, external overpressure returns is_safe=None
        res_cold = cc.audit_sealed_ampoule_pressure_safety(
            inner_diameter_mm=8.0,
            outer_diameter_mm=11.0,
            temperature_K=400.0,
            internal_pressure_bar=0.05,
            external_pressure_bar=1.0,
            softening_point_K=1473.0,
        )
        self.assertIs(res_cold.is_safe, None)

        # definition (V19-10): adding elemental X to pool must not erase cross-reaction XY + 2 YZ2 -> XZ3 + 4 Z
        # (container XY, sample YZ2, product XZ3, byproduct Z; note Y also appears in XY and YZ2 -> balanced with Y)
        cont = cc.ContainerMaterialSpec(
            name="XY",
            composition={"X": 1.0, "Y": 1.0},
            melting_point_K=2200.0,
            max_service_temp_air_K=1800.0,
            max_service_temp_inert_K=1800.0,
            formation_enthalpy_298_eV_per_fu=-2.0,
        )
        base_pool = [
            PhaseThermodynamicEntry("XY", {"X": 1.0, "Y": 1.0}, -2.0),
            PhaseThermodynamicEntry("YZ2", {"Y": 1.0, "Z": 2.0}, -3.0),
            PhaseThermodynamicEntry("XY3", {"X": 1.0, "Y": 3.0}, -1.0),
            PhaseThermodynamicEntry("Z", {"Z": 1.0}, 0.0),
        ]
        with_x_pool = list(base_pool) + [PhaseThermodynamicEntry("X", {"X": 1.0}, 0.0)]
        r_base = cc.audit_container_compatibility(
            cont, "YZ2", base_pool, temperature_K=900.0, p_o2_bar=0.0
        )
        r_with_x = cc.audit_container_compatibility(
            cont, "YZ2", with_x_pool, temperature_K=900.0, p_o2_bar=0.0
        )
        self.assertTrue(r_base.has_reaction_product_data)
        self.assertTrue(r_with_x.has_reaction_product_data)
        self.assertEqual(r_base.status, r_with_x.status)

    def test_v19_4_and_v19_12_pourbaix_open_ligand_and_h2o_shift(self) -> None:
        # analytic (V19-4): Pd(s) + 4 Cl- -> PdCl4^2- + 2 e- at pH=0, a=1 M.
        # E0 = (G(PdCl4^2-) - G(Pd) - 4*G(Cl-)) / (2 e).
        # With G(Pd)=0, G(Cl-)=-1.36 eV, G(PdCl4^2-)=-4.20 eV:
        # dG0 = -4.20 - 0 - 4*(-1.36) = +1.24 eV -> E0 = +0.62 V.
        # At Eh = 0.92 V (0.30 V above E0), driving force = 2 * 0.30 = 0.60 eV = 600 meV per Pd atom.
        pool = [
            pl.PourbaixSpeciesSpec("Pd", "solid", {"Pd": 1.0}, 0.0),
            pl.PourbaixSpeciesSpec("Cl-", "aqueous", {"Cl": 1.0}, -1.36, charge=-1),
            pl.PourbaixSpeciesSpec("PdCl4_2-", "aqueous", {"Pd": 1.0, "Cl": 4.0}, -4.20, charge=-2),
            pl.PourbaixSpeciesSpec("ZrO2", "solid", {"Zr": 1.0, "O": 2.0}, -10.8),
            pl.PourbaixSpeciesSpec("Zr4+", "aqueous", {"Zr": 1.0}, -5.4, charge=4),
        ]
        pt = pl.evaluate_pourbaix_stability_point(
            pool,
            "Pd",
            pH=0.0,
            eh_V=0.92,
            temperature_K=298.15,
            aqueous_activity_M=1.0,
            available_ligand_elements=("Cl",),
        )
        self.assertTrue(pt.has_complete_aqueous_coverage)
        assert_falsifiable(
            lambda v: within(abs(v - 600.0), 1.0e-6),
            float(pt.energy_above_pourbaix_hull_meV_per_atom),
            0.0,
            what="V19-4 open Cl- ligand driving force for Pd -> PdCl4^2-",
        )

        # definition (V19-4): missing free aqueous ligand species must raise ValueError
        pool_no_cl = [s for s in pool if s.name != "Cl-"]
        with self.assertRaises(ValueError):
            pl.evaluate_pourbaix_stability_point(
                pool_no_cl, "Pd", pH=0.0, eh_V=0.92, available_ligand_elements=("Cl",)
            )

        # definition (V19-4): querying a ligand-only phase must raise ValueError
        with self.assertRaises(ValueError):
            pl.evaluate_pourbaix_stability_point(
                pool, "Cl-", pH=0.0, eh_V=0.92, available_ligand_elements=("Cl",)
            )

        # definition (V19-12): shifting h2o_gibbs_eV moves aerated water potential E_OER - 0.35 V
        # by -delta_G_H2O / 2, shifting the selective leaching window threshold.
        w_std = pl.find_selective_leaching_window(
            pool,
            target_phase="ZrO2",
            flux_phase="Pd",
            pH_values=[0.0, 1.0, 2.0],
            aqueous_activity_M=1.0,
            h2o_gibbs_eV=-2.458,
            available_ligand_elements=("Cl",),
        )
        self.assertEqual(w_std.status, "selective_window_found")
        # Raise h2o_gibbs_eV to -1.50 eV -> E_OER(pH=0) = 0.75 V -> aerated Eh = 0.40 V < E0(0.62 V) -> no window
        w_shifted = pl.find_selective_leaching_window(
            pool,
            target_phase="ZrO2",
            flux_phase="Pd",
            pH_values=[0.0, 1.0, 2.0],
            aqueous_activity_M=1.0,
            h2o_gibbs_eV=-1.50,
            available_ligand_elements=("Cl",),
        )
        self.assertNotEqual(w_shifted.status, "selective_window_found")

    def test_v19_5_v19_6_v19_7_and_ka2_powder_xrd(self) -> None:
        # definition (V19-5): small crystallite (4.5 nm, Lorentzian) intensity at overlapping angles
        # must be independent of the simulated two-theta window.
        cryst = _bcc_crystal("Fe_bcc", 2.866)
        wide = pxrd.simulate_powder_xrd(
            cryst,
            two_theta_min_deg=20.0,
            two_theta_max_deg=110.0,
            step_deg=0.1,
            crystallite_size_nm=4.5,
            pseudo_voigt_eta=1.0,
            u_caglioti=0.0,
            v_caglioti=0.0,
            w_caglioti=0.01,
        )
        narrow = pxrd.simulate_powder_xrd(
            cryst,
            two_theta_min_deg=50.0,
            two_theta_max_deg=75.0,
            step_deg=0.1,
            crystallite_size_nm=4.5,
            pseudo_voigt_eta=1.0,
            u_caglioti=0.0,
            v_caglioti=0.0,
            w_caglioti=0.01,
        )
        w_on_n = np.interp(narrow.two_theta_grid_deg, wide.two_theta_grid_deg, wide.absolute_profile_intensity)
        rel_diff = float(np.max(np.abs(w_on_n - narrow.absolute_profile_intensity)) / np.max(wide.absolute_profile_intensity))
        assert_falsifiable(
            lambda d: within(d, 0.01),
            rel_diff,
            0.2,
            what="V19-5 small-crystallite window independence",
        )

        # definition (V19-5 >15-deg broad-tail branch): at 2.0 nm, Fe (110) at 44.67 deg has tail >15 deg
        # into [61.0, 64.0], which must match the wide [20.0, 110.0] simulation.
        wide_2nm = pxrd.simulate_powder_xrd(
            cryst, two_theta_min_deg=20.0, two_theta_max_deg=110.0, step_deg=0.1,
            crystallite_size_nm=2.0, pseudo_voigt_eta=1.0, u_caglioti=0.0, v_caglioti=0.0, w_caglioti=0.01,
        )
        far_2nm = pxrd.simulate_powder_xrd(
            cryst, two_theta_min_deg=61.0, two_theta_max_deg=64.0, step_deg=0.1,
            crystallite_size_nm=2.0, pseudo_voigt_eta=1.0, u_caglioti=0.0, v_caglioti=0.0, w_caglioti=0.01,
        )
        w2_on_f = np.interp(far_2nm.two_theta_grid_deg, wide_2nm.two_theta_grid_deg, wide_2nm.absolute_profile_intensity)
        rel_2nm = float(np.max(np.abs(w2_on_f - far_2nm.absolute_profile_intensity)) / np.max(wide_2nm.absolute_profile_intensity))
        assert_falsifiable(
            lambda d: within(d, 0.01),  # definition: 2 nm broad tails >15 deg outside window agree within 1%
            rel_2nm,
            0.2,
            what="V19-5 2 nm broad-tail >15-deg window independence",
        )

        # definition (WP40 small item): Kalpha2 window metadata distinguishes ka1+ka2 vs ka2_only
        # Fe BCC (110) at a=2.866 A has Cu Ka1 ~ 44.67 deg, Ka2 ~ 44.79 deg.
        ka2_cut_deg = 44.73  # analytic: midpoint (44.67 + 44.79)/2 deg between Fe BCC (110) Cu Ka1 and Ka2 Bragg angles
        ka2_pat = pxrd.simulate_powder_xrd(
            cryst,
            two_theta_min_deg=ka2_cut_deg,
            two_theta_max_deg=70.0,
            step_deg=0.05,
            include_ka2_doublet=True,
        )
        ka2_only_refs = [r for r in ka2_pat.reflections if r.in_window_lines == "ka2_only"]
        self.assertGreaterEqual(len(ka2_only_refs), 1)
        self.assertIsNotNone(ka2_only_refs[0].ka2_two_theta_deg)
        self.assertGreaterEqual(float(ka2_only_refs[0].ka2_two_theta_deg), ka2_cut_deg)
        self.assertLess(float(ka2_only_refs[0].two_theta_deg), ka2_cut_deg)

        # definition (V19-6): noisy collinear phases (da/a = 1e-5) must report volume_fraction_errors > 0.1
        # and is_identifiable=False; well-separated phases (da/a = 0.06) must be identifiable.
        rng = np.random.default_rng(4242)
        p_a = _bcc_crystal("A", 3.50)
        p_close = _bcc_crystal("A_close", 3.50 * (1.0 + 1.0e-5))
        p_far = _bcc_crystal("B_far", 3.50 * 1.06)
        pat_a = pxrd.simulate_powder_xrd(p_a, two_theta_min_deg=25.0, two_theta_max_deg=85.0, step_deg=0.05)
        pat_c = pxrd.simulate_powder_xrd(p_close, two_theta_min_deg=25.0, two_theta_max_deg=85.0, step_deg=0.05)
        pat_f = pxrd.simulate_powder_xrd(p_far, two_theta_min_deg=25.0, two_theta_max_deg=85.0, step_deg=0.05)

        y_col = 0.6 * pat_a.absolute_profile_intensity + 0.4 * pat_c.absolute_profile_intensity
        y_col_noisy = y_col + rng.normal(0.0, 0.01 * np.max(y_col), size=y_col.shape)
        u_col = pxrd.unmix_multiphase_xrd_weights(
            pat_a.two_theta_grid_deg,
            y_col_noisy,
            [pat_a, pat_c],
            refine_lattice_strain=False,
        )
        self.assertFalse(u_col.is_identifiable)
        self.assertIn("A", u_col.volume_fraction_errors)
        self.assertIn("A", u_col.weight_fraction_errors)
        self.assertGreater(float(max(u_col.volume_fraction_errors.values())), 0.1)

        y_sep = 0.6 * pat_a.absolute_profile_intensity + 0.4 * pat_f.absolute_profile_intensity
        y_sep_noisy = y_sep + rng.normal(0.0, 0.01 * np.max(y_sep), size=y_sep.shape)
        u_sep = pxrd.unmix_multiphase_xrd_weights(
            pat_a.two_theta_grid_deg,
            y_sep_noisy,
            [pat_a, pat_f],
            refine_lattice_strain=False,
        )
        self.assertTrue(u_sep.is_identifiable)
        assert_falsifiable(
            lambda v: within(abs(v - 0.6), 0.03),
            float(u_sep.volume_fractions["A"]),
            0.2,
            what="V19-6 separated phase unmixing accuracy",
        )

        # definition (V19-7): lattice-strain refinement on phases differing by 0.25% (< max_strain=1.5%)
        # under 1% noise is swap-degenerate -> is_identifiable must be False when fractions are asymmetric (0.75 / 0.25).
        p_near = _bcc_crystal("A_near", 3.50 * 1.0025)
        pat_n = pxrd.simulate_powder_xrd(p_near, two_theta_min_deg=25.0, two_theta_max_deg=85.0, step_deg=0.05)
        y_swap = 0.75 * pat_a.absolute_profile_intensity + 0.25 * pat_n.absolute_profile_intensity
        y_swap_noisy = y_swap + rng.normal(0.0, 0.01 * np.max(y_swap), size=y_swap.shape)
        u_swap = pxrd.unmix_multiphase_xrd_weights(
            pat_a.two_theta_grid_deg,
            y_swap_noisy,
            [pat_a, pat_n],
            refine_lattice_strain=True,
            max_lattice_strain=0.015,
        )
        self.assertFalse(u_swap.is_identifiable)

    def test_v19_11_ttt_temperature_order_and_tiny_fraction(self) -> None:
        # definition (V19-11): unsorted temperatures_K must yield identical nose temperature to ascending order,
        # and tiny fraction x=1e-18 must give strictly positive finite time matching t50*(-ln(1-x)/ln 2)^(1/4).
        temps_asc = [620.0, 680.0, 740.0, 800.0, 860.0]
        temps_rev = [860.0, 740.0, 620.0, 800.0, 680.0]
        d_asc = ttt.compute_ttt_diagram(
            temperatures_K=temps_asc,
            equilibrium_temperature_K=960.0,
            transformation_enthalpy_eV_per_atom=0.14,
            interfacial_energy_eV_per_angstrom2=0.012,
            atomic_volume_angstrom3=18.0,
            diffusion_activation_eV=1.1,
        )
        d_rev = ttt.compute_ttt_diagram(
            temperatures_K=temps_rev,
            equilibrium_temperature_K=960.0,
            transformation_enthalpy_eV_per_atom=0.14,
            interfacial_energy_eV_per_angstrom2=0.012,
            atomic_volume_angstrom3=18.0,
            diffusion_activation_eV=1.1,
        )
        assert_falsifiable(
            lambda diff: within(diff, 1.0e-9),
            abs(float(d_asc.nose_temperature_K) - float(d_rev.nose_temperature_K)),
            50.0,
            what="V19-11 TTT nose temperature order invariance",
        )
        pt0 = d_asc.points[2]
        t_tiny = ttt._tau_for_fraction(pt0, 1.0e-18)
        # analytic: JMAK n=4 exact scaling tau(x) = t50 * (-ln(1-x)/ln 2)^(1/4)
        t_ref = float(pt0.time_to_50pct_s) * ((1.0e-18 / math.log(2.0)) ** 0.25)
        self.assertGreater(t_tiny, 0.0)
        assert_falsifiable(
            lambda rel: within(rel, 1.0e-9),
            abs(t_tiny - t_ref) / t_ref,
            1.0,
            what="V19-11 JMAK tiny fraction 1e-18 time accuracy",
        )

    def test_v19_8_v19_9_flex_5layer_auto_iter_pin_warning_unknown_kwarg_and_static_hf_audit(self) -> None:
        # analytic (V19-8): weakly coupled 5-layer stack (t_z = 0.015) has pairing instability kT
        # matching single layer within O(t_z^2) using default gap_max_iter=None.
        wtb_1 = fp.layered_stack_wannier(n_layers=1, t=1.0, t_perp=0.0)
        wtb_5 = fp.layered_stack_wannier(n_layers=5, t=1.0, t_perp=0.015)
        k_1 = fp.hubbard_kernel(wtb_1.orbital_site_indices, U=3.1)
        k_5 = fp.hubbard_kernel(wtb_5.orbital_site_indices, U=3.1)
        r1 = fi.find_pairing_instability_temperature(
            wtb_1,
            k_1,
            density=0.85,
            solver="flex",
            target_eigenvalue=0.30,
            kT_min=0.06,
            kT_max=0.20,
            nk=(4, 4),
            omega_cutoff=6.0,
            n_freq_min=16,
            n_freq_max=32,
            seed=11,
        )
        r5 = fi.find_pairing_instability_temperature(
            wtb_5,
            k_5,
            density=0.85 * 5.0,
            solver="flex",
            target_eigenvalue=0.30,
            kT_min=0.06,
            kT_max=0.20,
            nk=(4, 4),
            omega_cutoff=6.0,
            n_freq_min=16,
            n_freq_max=32,
            seed=11,
        )
        self.assertEqual(r1.status, "instability_found")
        self.assertEqual(r5.status, "instability_found")
        self.assertIsNotNone(r1.approximation_instability_kT)
        self.assertIsNotNone(r5.approximation_instability_kT)
        assert_falsifiable(
            lambda rel: within(rel, 0.02),
            abs(float(r5.approximation_instability_kT) - float(r1.approximation_instability_kT))
            / float(r1.approximation_instability_kT),
            0.5,
            what="V19-8 5-layer weakly coupled FLEX instability kT vs 1-layer",
        )
        # definition (V19-8): explicit caller-supplied gap_max_iter=1 is respected (not auto-retried to 300)
        r5_cap = fi.find_pairing_instability_temperature(
            wtb_5,
            k_5,
            density=0.85 * 5.0,
            solver="flex",
            target_eigenvalue=0.30,
            kT_min=0.06,
            kT_max=0.20,
            nk=(4, 4),
            omega_cutoff=6.0,
            n_freq_min=16,
            n_freq_max=32,
            gap_max_iter=1,
            seed=11,
        )
        self.assertTrue(all(pt.gap_iterations <= 1 for pt in r5_cap.points))

        # definition (WP40 small item #3): unknown **flex_kwargs must raise TypeError
        wtb_2 = fp.layered_stack_wannier(n_layers=2, t=1.0, t_perp=0.4, layer_potentials=(0.35, -0.35))
        k_2 = fp.hubbard_kernel(wtb_2.orbital_site_indices, U=2.0)
        with self.assertRaises(TypeError):
            fhf.run_flex_hartree_fock(
                wtb_2,
                k_2,
                kT=0.2,
                density=1.7,
                nk=(4, 4),
                n_freq=32,
                mixxing=0.4,
            )

        # definition (WP40 small item #4): static Hartree-Fock (dynamic=False) has sigma == 0,
        # so audit_flex(res.flex)["self_consistency_residual"] must be None (not 1.0).
        hf_static = fhf.run_flex_hartree_fock(
            wtb_2,
            k_2,
            kT=0.2,
            density=1.7,
            nk=(4, 4),
            n_freq=32,
            dynamic=False,
        )
        aud = ff.audit_flex(hf_static.flex)
        self.assertIsNone(aud["self_consistency_residual"])

        # definition (V19-9): pin_orbital_occupations=True with insufficient n_freq stops cleanly,
        # records stop_reason, and emits a RuntimeWarning naming n_freq.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            hf_pin = fhf.run_flex_hartree_fock(
                wtb_2,
                k_2,
                kT=0.05,
                density=1.7,
                nk=(4, 4),
                n_freq=12,
                pin_orbital_occupations=True,
                hf_tol=1.0e-5,
            )
        self.assertFalse(hf_pin.converged)
        self.assertTrue(any("n_freq" in str(w.message) for w in caught))
        self.assertTrue(any("stop_reason" in row for row in hf_pin.history))


if __name__ == "__main__":
    unittest.main()
