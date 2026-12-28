# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Comprehensive analytic, independent-reference, and falsifiability verification suite for the
6 synthesis & post-growth characterization modules:
  1. `solid_state_synthesis`: interfacial tie-line hull, kinetic-trap precursor ranking & Carter/GB/Jander kinetics.
  2. `post_growth_annealing`: H2/H2O & CO/CO2 redox buffers, Brouwer -1/6 & +1/4 power laws, Darken factor & Crank-Nicolson Fickian diffusion vs exact Carslaw-Jaeger series.
  3. `container_compatibility`: crucible corrosion & thermal/atmosphere auditing, Lamé Cauchy equilibrium & Barlow thin-wall limit.
  4. `powder_xrd`: Cromer-Mann f0(0)=Z, supercell invariance, multi-phase wt% NNLS unmixing, linear-metric lattice refinement & Hendricks-Teller O(log N) vs direct O(N^2).
  5. `pourbaix_leaching`: Nernst carbonate pKa1/pKa2, water stability window & selective carbonate-flux washing window.
  6. `ttt_kinetics`: heterogeneous wetting factor, JMAK isothermal nose & Cahn-Scheil critical quench cooling rate.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise import (
    BUILTIN_AQUEOUS_IONS,
    BUILTIN_CONTAINERS,
    BUILTIN_SOLID_GETTERS,
    BrouwerDefectSpec,
    ContainerMaterialSpec,
    CrystalSite,
    CrystalStructure,
    EV_PER_J_MOL,
    EXTENDED_AQUEOUS_IONS,
    H2O_LIQUID_GIBBS_298_EV,
    KB_EV_PER_K,
    LayerStackingMarkovModel,
    PourbaixSpeciesSpec,
    SynthesisPhaseSpec,
    WAVELENGTH_CO_KA1_A,
    WAVELENGTH_CO_KA2_A,
    WAVELENGTH_CU_KA1_A,
    WAVELENGTH_MO_KA1_A,
    WAVELENGTH_MO_KA2_A,
    anomalous_scattering_factor_fp_fpp,
    atomic_scattering_factor_f0,
    audit_container_compatibility,
    audit_sealed_ampoule_pressure_safety,
    compute_ttt_diagram,
    evaluate_cct_and_critical_cooling_rate,
    evaluate_cnt_jmak_point,
    evaluate_interfacial_pair_reaction,
    evaluate_lame_cylinder_stresses_MPa,
    evaluate_pourbaix_species_potential,
    evaluate_pourbaix_stability_point,
    evaluate_pt_volatile_oxide_pressure_bar,
    evaluate_redox_buffer_oxygen_potential,
    exact_isothermal_fick_fractional_uptake,
    find_selective_leaching_window,
    heterogeneous_wetting_factor,
    invert_spherical_diffusion_alpha,
    rank_containers_for_synthesis,
    rank_precursor_reaction_pathways,
    refine_lattice_parameters_from_peaks,
    scan_brouwer_diagram,
    simulate_calcination_conversion_schedule,
    simulate_fickian_annealing_profile,
    simulate_hendricks_teller_stacking_diffraction,
    simulate_powder_xrd,
    solve_brouwer_defect_equilibrium,
    solve_isothermal_annealing_time,
    spherical_diffusion_g_of_alpha,
    unmix_multiphase_xrd_weights,
    water_electrochemical_window_V,
)
from equipoise.verification import assert_falsifiable, within


class TestSolidStateSynthesis(unittest.TestCase):
    """Interfacial reaction network, kinetic-trap precursor ranking & 3D spherical diffusion."""

    def test_interfacial_kinetic_trap_ranking_and_carter_diffusion(self) -> None:
        # Ternary A-B-C system: target ABC (-0.43 eV/fu) vs deep intermediate AB (-0.40 eV/fu = -200 meV/at)
        # Precursor set 1: (A, B, C) -> A+B hits deep AB trap (-200 meV/at), leaving tiny final drive AB+C->ABC (-10 meV/at)!
        # Precursor set 2: (AC, B) -> AC+B reacts directly to ABC without trapping!
        phases = [
            SynthesisPhaseSpec("A", {"A": 1.0}, 0.0),
            SynthesisPhaseSpec("B", {"B": 1.0}, 0.0),
            SynthesisPhaseSpec("C", {"C": 1.0}, 0.0),
            SynthesisPhaseSpec("AB", {"A": 1.0, "B": 1.0}, -0.40),
            SynthesisPhaseSpec("AC", {"A": 1.0, "C": 1.0}, -0.05),
            SynthesisPhaseSpec("ABC", {"A": 1.0, "B": 1.0, "C": 1.0}, -0.43),
        ]
        ir_ab = evaluate_interfacial_pair_reaction(phases, "A", "B", 1000.0)
        self.assertTrue(ir_ab.is_reactive)
        self.assertEqual(ir_ab.dominant_products, ("AB",))
        self.assertTrue(within(abs(ir_ab.max_driving_force_meV_per_atom - (-200.0)), 1.0e-8))

        ranked = rank_precursor_reaction_pathways(
            phases, "ABC", [("A", "B", "C"), ("AC", "B")], 1000.0, trap_threshold_meV_per_atom=15.0
        )
        self.assertEqual(ranked[0].precursors, ("AC", "B"))
        self.assertTrue(ranked[0].forms_target_at_first_interface)
        self.assertFalse(ranked[0].has_kinetic_trap_risk)
        self.assertEqual(ranked[1].precursors, ("A", "B", "C"))
        self.assertTrue(ranked[1].has_kinetic_trap_risk)

        # Carter smooth limit z -> 1 equals Ginstling-Brounshtein, with Jander negative control
        alpha_t = 0.70
        g_gb = spherical_diffusion_g_of_alpha(alpha_t, model="ginstling_brounshtein")
        g_carter_1 = spherical_diffusion_g_of_alpha(alpha_t, model="carter", volume_ratio_z=1.0)
        g_jander = spherical_diffusion_g_of_alpha(alpha_t, model="jander")
        assert_falsifiable(
            lambda g_val: within(abs(g_val - g_gb), 1.0e-12),
            g_carter_1,
            g_jander,
            what="Carter (z=1) equals Ginstling-Brounshtein vs Jander approximation",
        )
        self.assertTrue(within(abs(invert_spherical_diffusion_alpha(g_carter_1, model="carter", volume_ratio_z=1.0) - alpha_t), 1.0e-12))

        # Re-grinding schedule accelerates total conversion
        sched_no = simulate_calcination_conversion_schedule(
            initial_particle_radius_um=10.0,
            diffusivity_prefactor_cm2_per_s=1.0e-6,
            activation_energy_eV=1.2,
            times_hours=[0.0, 2.0, 4.0],
            temperatures_K=[1100.0, 1100.0, 1100.0],
        )
        sched_rg = simulate_calcination_conversion_schedule(
            initial_particle_radius_um=10.0,
            diffusivity_prefactor_cm2_per_s=1.0e-6,
            activation_energy_eV=1.2,
            times_hours=[0.0, 2.0, 4.0],
            temperatures_K=[1100.0, 1100.0, 1100.0],
            regrind_step_indices=[1],
            regrind_radius_scale=0.5,
        )
        self.assertLess(sched_no.final_conversion_fraction, 0.95)
        self.assertGreater(sched_rg.final_conversion_fraction, sched_no.final_conversion_fraction)

        # Uphill / metastable target above convex hull MUST trigger kinetic-trap warning
        phases_uphill = phases + [SynthesisPhaseSpec("ABC_meta", {"A": 1.0, "B": 1.0, "C": 1.0}, -0.25)]
        ranked_meta = rank_precursor_reaction_pathways(phases_uphill, "ABC_meta", [("A", "B", "C"), ("AC", "B")], 1000.0)
        for ass in ranked_meta:
            self.assertTrue(ass.has_kinetic_trap_risk)
            self.assertTrue(ass.is_thermodynamically_uphill)
            self.assertFalse(ass.target_is_on_hull)
            self.assertTrue(len(ass.warnings) > 0)


class TestPostGrowthAnnealing(unittest.TestCase):
    """Redox buffers, Brouwer -1/6 & +1/4 regimes, and Crank-Nicolson Fickian diffusion."""

    def test_redox_buffers_brouwer_slopes_and_fickian_series(self) -> None:
        buf_h2 = evaluate_redox_buffer_oxygen_potential(1000.0, h2o_to_h2_ratio=0.01)
        buf_co = evaluate_redox_buffer_oxygen_potential(1000.0, co2_to_co_ratio=0.01)
        self.assertLess(buf_h2["log10_p_o2_bar"], -20.0)
        self.assertLess(buf_co["log10_p_o2_bar"], -20.0)

        # Intrinsic V_O.. reduction: [V_O..] ~ pO2^(-1/6), Darken factor == 3
        vo = BrouwerDefectSpec("V_O", charge=+2, site_multiplicity=3.0, formation_energy_vbm_eV=-1.2, oxygen_stoichiometry_change=-1.0)
        pts = scan_brouwer_diagram([vo], 1000.0, [1.0e-14, 1.0e-10], band_gap_eV=3.0)
        slope_vo = (math.log(pts[1].defect_concentrations_per_fu["V_O"]) - math.log(pts[0].defect_concentrations_per_fu["V_O"])) / math.log(1.0e4)
        self.assertTrue(within(abs(slope_vo - (-1.0 / 6.0)), 1.0e-4))
        self.assertTrue(within(abs(float(pts[0].darken_thermodynamic_factor or 0.0) - 3.0), 1.0e-3))

        # Acceptor-pinned extrinsic regime: 2[V_O..] == [A'] => hole p ~ pO2^(+1/4)
        p_ext = scan_brouwer_diagram([vo], 1000.0, [1.0e-4, 1.0], band_gap_eV=3.0, fixed_dopant_charge_per_fu=-0.05)
        slope_p = (math.log(p_ext[1].hole_per_fu) - math.log(p_ext[0].hole_per_fu)) / math.log(1.0e4)
        self.assertTrue(within(abs(slope_p - 0.25), 5.0e-3))

        # Crank-Nicolson vs exact Carslaw-Jaeger series (negative control: sphere != slab!)
        fo = 0.20
        a_um = 100.0
        d_val = 1.0e-6
        t_s = fo * ((a_um * 1.0e-4) ** 2) / d_val
        ex_slab = exact_isothermal_fick_fractional_uptake(fo, geometry="slab")
        cn_slab = simulate_fickian_annealing_profile(
            half_dimension_um=a_um,
            d0_cm2_per_s=d_val,
            activation_energy_eV=0.0,
            times_s=[0.0, t_s],
            temperatures_K=[1000.0, 1000.0],
            equilibrium_surface_concentrations=[1.0, 1.0],
            geometry="slab",
            n_radial_cells=100,
            n_time_substeps_per_segment=50,
        )
        cn_sph = simulate_fickian_annealing_profile(
            half_dimension_um=a_um,
            d0_cm2_per_s=d_val,
            activation_energy_eV=0.0,
            times_s=[0.0, t_s],
            temperatures_K=[1000.0, 1000.0],
            equilibrium_surface_concentrations=[1.0, 1.0],
            geometry="sphere",
            n_radial_cells=100,
            n_time_substeps_per_segment=50,
        )
        assert_falsifiable(
            lambda res: within(abs(res.fractional_equilibration - ex_slab), 1.5e-3),
            cn_slab,
            cn_sph,
            what="Crank-Nicolson slab uptake vs exact Carslaw-Jaeger slab Fourier series",
        )
        t_99_h = solve_isothermal_annealing_time(half_dimension_um=a_um, chemical_diffusivity_cm2_per_s=d_val, target_fractional_equilibration=0.99, geometry="slab")
        self.assertGreater(t_99_h, 0.0)

        # Solid getter Ni/NiO at 1000 K matches O'Neill & Pownceby (1993): log10(pO2) = -15.62
        buf_ninio_named = evaluate_redox_buffer_oxygen_potential(1000.0, getter_buffer="Ni/NiO")
        buf_ninio_raw = evaluate_redox_buffer_oxygen_potential(
            1000.0,
            getter_dH_eV_per_O=-239700.0 * EV_PER_J_MOL,
            getter_dS_eV_per_O_K=-90.15 * EV_PER_J_MOL,
        )
        # ref: O'Neill & Pownceby, Contrib. Mineral. Petrol. 114, 296 (1993) Ni/NiO at 1000 K: log10(pO2/bar) = -15.62
        self.assertTrue(within(abs(buf_ninio_named["log10_p_o2_bar"] - (-15.62)), 0.15))
        self.assertTrue(within(abs(buf_ninio_raw["log10_p_o2_bar"] - buf_ninio_named["log10_p_o2_bar"]), 1.0e-12))
        # Consistency with p_o2_bar branch
        buf_p = evaluate_redox_buffer_oxygen_potential(1000.0, p_o2_bar=buf_ninio_named["effective_p_o2_bar"])
        self.assertTrue(within(abs(buf_p["delta_mu_O_eV"] - buf_ninio_named["delta_mu_O_eV"]), 1.0e-10))

        # Atmosphere switch c_eq: 1.0 -> 0.0 for long hold (Fo=8) decays monotonically to 0 without CN ringing
        t_long = 8.0 * ((a_um * 1.0e-4) ** 2) / d_val
        sw = simulate_fickian_annealing_profile(
            half_dimension_um=a_um,
            d0_cm2_per_s=d_val,
            activation_energy_eV=0.0,
            times_s=[0.0, t_s, t_s, t_s + t_long],
            temperatures_K=[1000.0, 1000.0, 1000.0, 1000.0],
            equilibrium_surface_concentrations=[1.0, 1.0, 0.0, 0.0],
            geometry="slab",
            n_radial_cells=80,
            n_time_substeps_per_segment=24,
        )
        self.assertTrue(within(abs(sw.surface_concentration), 1.0e-6))
        self.assertTrue(within(abs(sw.volume_average_concentration), 1.0e-5))
        self.assertGreaterEqual(float(np.min(sw.final_concentration_profile)), -1.0e-10)


class TestContainerCompatibility(unittest.TestCase):
    """Crucible corrosion ranking & thick-wall Lamé ampoule pressure burst safety."""

    def test_crucible_corrosion_and_lame_burst_safety(self) -> None:
        # BaO sample attacks Al2O3 (forming BaAl2O4), while Au with endothermic BaAu2O4 candidate is safe;
        # omitting cross-element reaction products MUST return status="unknown" (never silent "safe")
        pool_missing = [
            SynthesisPhaseSpec("BaO", {"Ba": 1.0, "O": 1.0}, -5.70),
            BUILTIN_CONTAINERS["Al2O3"].to_synthesis_phase(),
        ]
        unk = audit_container_compatibility("Al2O3", "BaO", pool_missing, 1150.0, p_o2_bar=0.21)
        self.assertEqual(unk.status, "unknown")
        self.assertFalse(unk.has_reaction_product_data)
        self.assertTrue(len(unk.warnings) > 0)

        pool = [
            SynthesisPhaseSpec("BaO", {"Ba": 1.0, "O": 1.0}, -5.70),
            BUILTIN_CONTAINERS["Al2O3"].to_synthesis_phase(),
            BUILTIN_CONTAINERS["Au"].to_synthesis_phase(),
            SynthesisPhaseSpec("BaAl2O4", {"Ba": 1.0, "Al": 2.0, "O": 4.0}, -24.50),
            SynthesisPhaseSpec("BaAu2O4_endothermic", {"Ba": 1.0, "Au": 2.0, "O": 4.0}, -3.00),
        ]
        ranked = rank_containers_for_synthesis(["Al2O3", "Au", "C_graphite"], "BaO", pool, 1150.0, p_o2_bar=0.21)
        self.assertEqual(ranked[0].container_name, "Au")
        self.assertEqual(ranked[0].status, "safe")
        al_res = [r for r in ranked if r.container_name == "Al2O3"][0]
        self.assertEqual(al_res.status, "incompatible")
        self.assertIn("BaAl2O4", al_res.corrosion_products)
        gr_res = [r for r in ranked if r.container_name == "C_graphite"][0]
        self.assertEqual(gr_res.status, "incompatible")

        # Open-pO2 oxidative corrosion of Pt: Pt + BaO + O2 -> BaPtO3 fails in air (pO2=0.21) but not in reducing Ar (1e-18)
        pt_pool = [
            SynthesisPhaseSpec("BaO", {"Ba": 1.0, "O": 1.0}, -5.70),
            SynthesisPhaseSpec("BaPtO3", {"Ba": 1.0, "Pt": 1.0, "O": 3.0}, -7.20),
        ]
        pt_air = audit_container_compatibility(
            "Pt", "BaO", pt_pool, 1000.0, p_o2_bar=0.21, energy_convention="gibbs_formation_T"
        )
        pt_ar = audit_container_compatibility(
            "Pt", "BaO", pt_pool, 1000.0, p_o2_bar=1.0e-18, energy_convention="gibbs_formation_T"
        )
        assert_falsifiable(
            lambda r: r.status == "incompatible" and "BaPtO3" in r.corrosion_products,
            pt_air,
            pt_ar,
            what="Open-pO2 oxidative Pt corrosion (Pt + BaO + O2 -> BaPtO3) in air vs reducing Ar",
        )
        # Volatile PtO2(g) pressure (Alcock & Hooper, Proc. R. Soc. A 254, 551, 1960): ~2.1e-6 bar at 1650 K in air
        p_pto2_1650 = evaluate_pt_volatile_oxide_pressure_bar(1650.0, 0.21)
        p_pto2_ref = 2.11e-6  # ref: Alcock & Hooper, Proc. R. Soc. A 254 (1960) 551; 0.21 * 1.6 * 10^(-8585/1650)
        self.assertTrue(within(abs(p_pto2_1650 - p_pto2_ref) / p_pto2_ref, 0.05))

        # Exact thick-wall Lamé radial equilibrium d(sig_r)/dr + (sig_r - sig_t)/r == 0
        r_m = 6.0
        dr = 1.0e-5
        sr_p, _ = evaluate_lame_cylinder_stresses_MPa(r_m + dr, 5.0, 7.0, 50.0, 1.0)
        sr_m, _ = evaluate_lame_cylinder_stresses_MPa(r_m - dr, 5.0, 7.0, 50.0, 1.0)
        sr_0, st_0 = evaluate_lame_cylinder_stresses_MPa(r_m, 5.0, 7.0, 50.0, 1.0)
        assert_falsifiable(
            lambda sign: within(abs((sr_p - sr_m) / (2.0 * dr) + sign * (sr_0 - st_0) / r_m), 1.0e-6),
            +1.0,
            -1.0,
            what="Lamé thick-wall Cauchy radial force equilibrium",
        )
        safe_amp = audit_sealed_ampoule_pressure_safety(
            inner_diameter_mm=10.0, outer_diameter_mm=14.0, temperature_K=1100.0, internal_pressure_bar=15.0
        )
        self.assertTrue(safe_amp.is_safe)
        burst_amp = audit_sealed_ampoule_pressure_safety(
            inner_diameter_mm=10.0, outer_diameter_mm=11.0, temperature_K=1550.0, internal_pressure_bar=40.0
        )
        self.assertFalse(burst_amp.is_safe)


class TestPowderXRD(unittest.TestCase):
    """Cromer-Mann form factors, supercell invariance, wt% unmixing, refinement & Hendricks-Teller."""

    def test_xrd_supercell_invariance_unmixing_refinement_and_hendricks_teller(self) -> None:
        # Full-table Cromer-Mann f_0(0) == Z and IT Vol. C Table 6.1.1.1 values for heavy/previously missing elements
        self.assertTrue(within(abs(float(atomic_scattering_factor_f0("O", 0.0)) - 8.0), 0.05))
        self.assertTrue(within(abs(float(atomic_scattering_factor_f0("Ba", 0.0)) - 56.0), 0.1))
        # ref: International Tables Vol. C Table 6.1.1.1 (Te at s=0.25 A^-1: 38.70; Mo: 30.68; W: 58.98; Se: 25.01; P: 9.34)
        self.assertTrue(within(abs(float(atomic_scattering_factor_f0("Te", 0.25)) - 38.70) / 38.70, 5.0e-3))  # ref: IT Vol. C Table 6.1.1.1
        self.assertTrue(within(abs(float(atomic_scattering_factor_f0("Mo", 0.25)) - 30.68) / 30.68, 5.0e-3))  # ref: IT Vol. C Table 6.1.1.1
        self.assertTrue(within(abs(float(atomic_scattering_factor_f0("W", 0.25)) - 58.98) / 58.98, 5.0e-3))  # ref: IT Vol. C Table 6.1.1.1
        self.assertTrue(within(abs(float(atomic_scattering_factor_f0("Se", 0.25)) - 25.01) / 25.01, 5.0e-3))  # ref: IT Vol. C Table 6.1.1.1
        self.assertTrue(within(abs(float(atomic_scattering_factor_f0("P", 0.25)) - 9.34) / 9.34, 5.0e-3))  # ref: IT Vol. C Table 6.1.1.1
        # ref: Cromer & Liberman (1970) / IT Vol. C Table 4.2.6.8 Fe Cu Ka anomalous dispersion
        fe_fp, fe_fpp = anomalous_scattering_factor_fp_fpp("Fe", WAVELENGTH_CU_KA1_A)
        self.assertTrue(within(abs(fe_fp - (-1.134)), 1.0e-3))  # ref: Cromer & Liberman (1970) Fe Cu Ka f'
        self.assertTrue(within(abs(fe_fpp - 3.197), 1.0e-3))  # ref: Cromer & Liberman (1970) Fe Cu Ka f''

        # True Fm-3m rocksalt MgO (a=4.2112 A, 8 sites) and Fd-3m diamond Si (a=5.43102 A, 8 sites)
        a_mgo = 4.2112
        fcc_mg = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]
        fcc_o = [(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.5, 0.5)]
        s_mgo = CrystalStructure(
            np.diag([a_mgo, a_mgo, a_mgo]),
            [CrystalSite(i, f"Mg{i}", "Mg", fc, tuple(c * a_mgo for c in fc)) for i, fc in enumerate(fcc_mg)]
            + [CrystalSite(4 + i, f"O{i}", "O", fc, tuple(c * a_mgo for c in fc)) for i, fc in enumerate(fcc_o)],
            formula="MgO",
        )
        a_si = 5.43102
        si_fc = [
            (0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0),
            (0.25, 0.25, 0.25), (0.25, 0.75, 0.75), (0.75, 0.25, 0.75), (0.75, 0.75, 0.25),
        ]
        s_si = CrystalStructure(
            np.diag([a_si, a_si, a_si]),
            [CrystalSite(i, f"Si{i}", "Si", fc, tuple(c * a_si for c in fc)) for i, fc in enumerate(si_fc)],
            formula="Si",
        )
        p_mgo = simulate_powder_xrd(s_mgo, two_theta_min_deg=20.0, two_theta_max_deg=75.0, step_deg=0.05)
        p_si = simulate_powder_xrd(s_si, two_theta_min_deg=20.0, two_theta_max_deg=75.0, step_deg=0.05)
        # Verify true FCC/diamond systematic absences: no (100) in rocksalt MgO, no (200) in diamond Si
        self.assertNotIn((0, 0, 1), {tuple(sorted(abs(x) for x in r.hkl)) for r in p_mgo.reflections})
        self.assertNotIn((0, 0, 2), {tuple(sorted(abs(x) for x in r.hkl)) for r in p_si.reflections})

        # Synthetic 50 wt% strained (+0.3% lattice constant) MgO + 50 wt% Si mixture + linear background
        a_mgo_str = a_mgo * 1.003
        s_mgo_str = CrystalStructure(
            np.diag([a_mgo_str, a_mgo_str, a_mgo_str]),
            [CrystalSite(s.index, s.label, s.element, s.frac_coords, tuple(c * a_mgo_str for c in s.frac_coords)) for s in s_mgo.sites],
            formula="MgO",
        )
        p_mgo_str = simulate_powder_xrd(s_mgo_str, two_theta_min_deg=20.0, two_theta_max_deg=75.0, step_deg=0.05)
        w_mgo_true = 0.50
        w_si_true = 0.50
        phi_mgo = w_mgo_true / p_mgo_str.theoretical_density_g_per_cm3
        phi_si = w_si_true / p_si.theoretical_density_g_per_cm3
        y_mix = phi_mgo * p_mgo_str.absolute_profile_intensity + phi_si * p_si.absolute_profile_intensity + 0.02 + 1.0e-4 * p_mgo.two_theta_grid_deg
        unmix_ref = unmix_multiphase_xrd_weights(p_mgo.two_theta_grid_deg, y_mix, [p_mgo, p_si], phase_names=["MgO", "Si"], refine_lattice_strain=True)
        unmix_no = unmix_multiphase_xrd_weights(p_mgo.two_theta_grid_deg, y_mix, [p_mgo, p_si], phase_names=["MgO", "Si"], refine_lattice_strain=False)
        assert_falsifiable(
            lambda res: within(abs(res.weight_fractions["MgO"] - w_mgo_true), 5.0e-3),
            unmix_ref,
            unmix_no,
            what="Strained (+0.3%) 50/50 wt% MgO/Si unmixing with vs without lattice-strain refinement",
        )
        self.assertTrue(within(abs(unmix_ref.weight_fractions["Si"] - w_si_true), 5.0e-3))
        self.assertTrue(within(abs(unmix_ref.refined_lattice_scales["MgO"] - 1.003), 5.0e-4))  # definition: +0.3% synthetic strain

        # Lattice parameter refinement recovers a_mgo to machine precision
        peaks = [(r.hkl[0], r.hkl[1], r.hkl[2], r.two_theta_deg) for r in p_mgo.reflections[:6]]
        ref = refine_lattice_parameters_from_peaks(peaks, crystal_system="cubic", wavelength_angstrom=WAVELENGTH_CU_KA1_A)
        self.assertTrue(within(abs(ref.a_angstrom - a_mgo), 1.0e-7))

        # Hendricks-Teller O(log N) binary doubling vs direct O(N^2) double sum (negative control: wrong thickness)
        mk = LayerStackingMarkovModel(
            block_names=("A", "B"),
            block_thickness_angstrom={"A": 4.0, "B": 7.5},
            block_free_energies_eV={"A": 0.0, "B": 0.02},
            interface_energies_eV={("A", "A"): 0.03, ("B", "B"): 0.03, ("A", "B"): -0.06},
        )
        qz = np.array([0.55, 1.10])
        ht = simulate_hendricks_teller_stacking_diffraction(mk, 1100.0, qz, block_form_factors={"A": 1.0, "B": 2.0}, n_layers=20)
        mk_bad = LayerStackingMarkovModel(
            block_names=("A", "B"),
            block_thickness_angstrom={"A": 4.3, "B": 7.5},
            block_free_energies_eV={"A": 0.0, "B": 0.02},
            interface_energies_eV={("A", "A"): 0.03, ("B", "B"): 0.03, ("A", "B"): -0.06},
        )
        ht_bad = simulate_hendricks_teller_stacking_diffraction(mk_bad, 1100.0, qz, block_form_factors={"A": 1.0, "B": 2.0}, n_layers=20)
        assert_falsifiable(
            lambda res: within(float(np.max(np.abs(res.intensity_per_layer - ht.intensity_per_layer))), 1.0e-12),
            ht,
            ht_bad,
            what="Hendricks-Teller stacking diffraction sensitivity to block thickness",
        )


class TestPourbaixAndTTTKinetics(unittest.TestCase):
    """Pourbaix Nernst pKa / selective flux leaching & CNT / JMAK / Cahn-Scheil TTT kinetics."""

    def test_pourbaix_nernst_pka_and_selective_flux_washing(self) -> None:
        t_ref = 298.15
        nernst = KB_EV_PER_K * t_ref * math.log(10.0)
        pka1 = (BUILTIN_AQUEOUS_IONS["HCO3-"].standard_gibbs_formation_eV - BUILTIN_AQUEOUS_IONS["H2CO3_aq"].standard_gibbs_formation_eV) / nernst
        # ref: Wagman et al. (NBS 1982) H2CO3/HCO3- pKa1 = 6.366 at 298.15 K
        self.assertTrue(within(abs(pka1 - 6.366), 0.01))
        e_her, e_oer = water_electrochemical_window_V(0.0)
        self.assertTrue(within(abs(e_her), 1.0e-12))
        self.assertTrue(within(abs(e_oer - 0.5 * abs(H2O_LIQUID_GIBBS_298_EV)), 1.0e-12))

        # Selective washing: soluble K2CO3 flux vs passive insoluble TiO2-like target oxide MO2
        pool = [
            BUILTIN_AQUEOUS_IONS["K+"],
            BUILTIN_AQUEOUS_IONS["H2CO3_aq"],
            BUILTIN_AQUEOUS_IONS["HCO3-"],
            BUILTIN_AQUEOUS_IONS["CO3^2-"],
            PourbaixSpeciesSpec.from_kJ_per_mol("K2CO3_s", "solid", {"K": 2.0, "C": 1.0, "O": 3.0}, -1063.5),
            PourbaixSpeciesSpec.from_kJ_per_mol("M_s", "solid", {"M": 1.0}, 0.0),
            PourbaixSpeciesSpec.from_kJ_per_mol("MO2_s", "solid", {"M": 1.0, "O": 2.0}, -890.0),
            PourbaixSpeciesSpec.from_kJ_per_mol("M4+", "aqueous", {"M": 1.0}, -360.0, +4),
        ]
        win = find_selective_leaching_window(pool, "MO2_s", "K2CO3_s", np.linspace(1.0, 13.0, 13))
        self.assertTrue(win.has_selective_window)
        self.assertEqual(win.status, "selective_window_found")
        self.assertIsNotNone(win.optimal_pH)
        pt_flux = evaluate_pourbaix_stability_point(pool, "K2CO3_s", 7.0, 0.5)
        self.assertGreater(pt_flux.energy_above_pourbaix_hull_meV_per_atom, 50.0)

        # Audit guard 1: Nd2O3 without Nd3+ MUST raise ValueError (never recommend pH 1!),
        # and adding Nd3+ from EXTENDED_AQUEOUS_IONS restricts safe window to alkaline pH only
        nd_pool_no_ion = [
            BUILTIN_AQUEOUS_IONS["K+"],
            BUILTIN_AQUEOUS_IONS["Cl-"],
            PourbaixSpeciesSpec.from_kJ_per_mol("KCl_s", "solid", {"K": 1.0, "Cl": 1.0}, -409.14),
            PourbaixSpeciesSpec.from_kJ_per_mol("Nd2O3_s", "solid", {"Nd": 2.0, "O": 3.0}, -1720.8),
        ]
        with self.assertRaises(ValueError):
            find_selective_leaching_window(nd_pool_no_ion, "Nd2O3_s", "KCl_s", np.linspace(1.0, 13.0, 13))
        win_nd_full = find_selective_leaching_window(
            nd_pool_no_ion + [EXTENDED_AQUEOUS_IONS["Nd3+"]], "Nd2O3_s", "KCl_s", np.linspace(1.0, 13.0, 13)
        )
        self.assertTrue(win_nd_full.has_selective_window)
        self.assertTrue(all(ph >= 10.0 for ph in win_nd_full.safe_pH_values))

        # Audit guard 2: Sn -> SnO2(s) solid-to-solid oxidation at neutral pH is NOT aqueous dissolution
        sn_pool = [
            EXTENDED_AQUEOUS_IONS["Sn2+"],
            EXTENDED_AQUEOUS_IONS["Sn(OH)6^2-"],
            EXTENDED_AQUEOUS_IONS["TiO2+"],
            PourbaixSpeciesSpec.from_kJ_per_mol("Sn_s", "solid", {"Sn": 1.0}, 0.0),
            PourbaixSpeciesSpec.from_kJ_per_mol("SnO2_s", "solid", {"Sn": 1.0, "O": 2.0}, -519.6),
            PourbaixSpeciesSpec.from_kJ_per_mol("TiO2_s", "solid", {"Ti": 1.0, "O": 2.0}, -889.5),
        ]
        win_sn = find_selective_leaching_window(sn_pool, "TiO2_s", "Sn_s", [5.0, 7.0, 9.0])
        self.assertFalse(win_sn.has_selective_window)
        self.assertEqual(win_sn.status, "no_selective_window")

        # Audit guard 3 (PBX-3): T != 298.15 K without entropies & h2o_gibbs_eV must refuse
        with self.assertRaises(ValueError):
            evaluate_pourbaix_stability_point(pool, "MO2_s", 7.0, 0.5, temperature_K=353.0)

        # Neutral Yb (Z=70) ITC Vol C Table 6.1.1.4 & Mo/Co K_alpha2 auto-resolution
        self.assertTrue(within(abs(float(atomic_scattering_factor_f0("Yb", 0.0)) - 69.964), 0.02))  # ref: ITC Vol. C Table 6.1.1.4
        self.assertTrue(within(abs(float(atomic_scattering_factor_f0("Yb", 0.2)) - 59.362), 0.05))  # ref: ITC Vol. C Table 6.1.1.4
        a_cs = 4.0
        s_cub = CrystalStructure(
            np.diag([a_cs, a_cs, a_cs]),
            [CrystalSite(0, "Al0", "Al", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))],
            formula="Al",
        )
        p_mo = simulate_powder_xrd(s_cub, wavelength_angstrom=WAVELENGTH_MO_KA1_A, include_ka2_doublet=True, two_theta_min_deg=10.0, two_theta_max_deg=35.0, step_deg=0.1)
        p_co = simulate_powder_xrd(s_cub, wavelength_angstrom=WAVELENGTH_CO_KA1_A, include_ka2_doublet=True, two_theta_min_deg=20.0, two_theta_max_deg=60.0, step_deg=0.1)
        self.assertAlmostEqual(p_mo.ka2_wavelength_angstrom, WAVELENGTH_MO_KA2_A, places=6)
        self.assertAlmostEqual(p_co.ka2_wavelength_angstrom, WAVELENGTH_CO_KA2_A, places=6)

    def test_ttt_nose_wetting_and_scheil_critical_cooling_rate(self) -> None:
        self.assertTrue(within(abs(heterogeneous_wetting_factor(90.0) - 0.5), 1.0e-14))
        self.assertTrue(within(abs(heterogeneous_wetting_factor(60.0) - (5.0 / 32.0)), 1.0e-14))

        kw = dict(
            equilibrium_temperature_K=1200.0,
            transformation_enthalpy_eV_per_atom=0.18,
            interfacial_energy_eV_per_angstrom2=0.015,
            atomic_volume_angstrom3=15.0,
            diffusion_activation_eV=1.1,
            onset_fraction=0.01,
        )
        ttt = compute_ttt_diagram(temperatures_K=np.linspace(500.0, 1150.0, 40), **kw)
        self.assertTrue(500.0 < ttt.nose_temperature_K < 1150.0)
        self.assertGreater(ttt.nose_time_s, 0.0)

        cct = evaluate_cct_and_critical_cooling_rate(t_end_K=400.0, **kw)
        rc = cct.critical_cooling_rate_K_per_s
        self.assertGreater(rc, 0.0)

        # Negative control: cooling at 2*R_c survives quench (S < 1), cooling at 0.5*R_c fails (S > 1)
        def _survives(rate_factor: float) -> bool:
            r_use = rate_factor * rc
            tr = [(0.0, 1200.0), ((1200.0 - 400.0) / r_use, 400.0)]
            rep = evaluate_cct_and_critical_cooling_rate(t_end_K=400.0, cooling_trajectory_t_s_T_K=tr, **kw)
            return bool(rep.trajectory_survives_quench)

        assert_falsifiable(_survives, 2.0, 0.5, what="Cahn-Scheil critical quench cooling rate survival boundary")

        # Strict validation guards
        with self.assertRaises(ValueError):
            heterogeneous_wetting_factor(200.0)
        with self.assertRaises(ValueError):
            audit_sealed_ampoule_pressure_safety(inner_diameter_mm=12.0, outer_diameter_mm=10.0, temperature_K=1000.0, internal_pressure_bar=5.0)
        with self.assertRaises(ValueError):
            evaluate_cnt_jmak_point(
                temperature_K=float("nan"),
                equilibrium_temperature_K=1200.0,
                transformation_enthalpy_eV_per_atom=0.2,
                interfacial_energy_eV_per_angstrom2=0.02,
                atomic_volume_angstrom3=15.0,
                diffusion_activation_eV=1.0,
            )

    def test_synthesis_audit_regressions(self) -> None:
        """Regressions for C1/C3/C4, S2/S3, L1/L2/L3, A2, T1/T2/T3, and X1/X3."""
        # C1: unformable cross-element product (extra absent element C) must leave status='unknown'
        wall = ContainerMaterialSpec("wall", {"A": 1.0}, 2000.0, 1800.0, 1800.0)
        samp = SynthesisPhaseSpec("s", {"B": 1.0}, 0.0)
        abc = SynthesisPhaseSpec("ABC", {"A": 1.0, "B": 1.0, "C": 1.0}, -1.0)
        ab = SynthesisPhaseSpec("AB", {"A": 1.0, "B": 1.0}, 0.1)
        r_unk = audit_container_compatibility(wall, "s", [samp, abc], 800.0)
        r_ok = audit_container_compatibility(wall, "s", [samp, ab], 800.0)
        self.assertEqual(r_unk.status, "unknown")
        self.assertEqual(r_ok.status, "safe")

        # C3: ContainerMaterialSpec rejects NaN limits and service limits above melting_point_K
        with self.assertRaises(ValueError):
            ContainerMaterialSpec("bad_nan", {"A": 1.0}, 2000.0, float("nan"), 1800.0)
        with self.assertRaises(ValueError):
            ContainerMaterialSpec("bad_tm", {"A": 1.0}, 700.0, 1800.0, 1800.0)

        # C4: external pressure > internal pressure reports is_safe=None (buckling not evaluated)
        amp_ext = audit_sealed_ampoule_pressure_safety(
            inner_diameter_mm=10.0, outer_diameter_mm=11.0, temperature_K=300.0,
            internal_pressure_bar=0.01, external_pressure_bar=1.0,
        )
        self.assertIsNone(amp_ext.is_safe)
        self.assertFalse(amp_ext.buckling_evaluated)
        self.assertTrue(len(amp_ext.warnings) > 0)

        # S2: underdetermined precursor set with inert bystander finds non-negative balance & active pair
        ph_s2 = [
            SynthesisPhaseSpec("A", {"A": 1.0}, 0.0),
            SynthesisPhaseSpec("B", {"B": 1.0}, 0.0),
            SynthesisPhaseSpec("C", {"A": 1.0, "B": 1.0, "Z": 1.0}, 0.0),
            SynthesisPhaseSpec("AB", {"A": 1.0, "B": 1.0}, -1.0),
        ]
        (a_s2,) = rank_precursor_reaction_pathways(ph_s2, "AB", [("A", "B", "C")], 800.0)
        self.assertEqual(a_s2.most_reactive_pair, ("A", "B"))
        self.assertTrue(within(abs(a_s2.stoichiometric_coefficients["C"]), 1.0e-12))

        # S3: small-kt Jander & GB inversion without catastrophic cancellation
        kt_tiny = 1.0e-18
        h_exact = math.sqrt(kt_tiny)
        a_exact_j = h_exact * (3.0 - 3.0 * h_exact + h_exact * h_exact)
        a_j = invert_spherical_diffusion_alpha(kt_tiny, model="jander")
        self.assertTrue(within(abs(a_j / a_exact_j - 1.0), 1.0e-10))
        a_gb = invert_spherical_diffusion_alpha(kt_tiny, model="ginstling_brounshtein")
        self.assertTrue(within(abs(spherical_diffusion_g_of_alpha(a_gb, model="ginstling_brounshtein") / kt_tiny - 1.0), 1.0e-8))

        # L1: unreachable complexed aqueous ion AX(aq) without source of X still raises ValueError
        pbx_pool = [
            PourbaixSpeciesSpec("T", "solid", {"A": 1.0}, -1.0),
            PourbaixSpeciesSpec("F", "solid", {"B": 1.0}, 0.0),
            PourbaixSpeciesSpec("Baq", "aqueous", {"B": 1.0}, -1.0),
            PourbaixSpeciesSpec("AXaq", "aqueous", {"A": 1.0, "X": 1.0}, 1.0),
        ]
        with self.assertRaises(ValueError):
            find_selective_leaching_window(pbx_pool, "T", "F", [7.0], aqueous_activity_M=1.0)

        # L2/L3: stable phase has empty decomposition_products & tie-breaking prefers solid residue
        tie_pool = [
            PourbaixSpeciesSpec("AB", "solid", {"A": 1.0, "B": 1.0}, -2.0),
            PourbaixSpeciesSpec("Aaq", "aqueous", {"A": 1.0}, -1.0),
            PourbaixSpeciesSpec("Baq", "aqueous", {"B": 1.0}, -1.0),
            PourbaixSpeciesSpec("Bs", "solid", {"B": 1.0}, -1.0),
        ]
        r_stable = evaluate_pourbaix_stability_point(tie_pool, "AB", 7.0, 0.2, aqueous_activity_M=1.0)
        self.assertTrue(r_stable.is_thermodynamically_stable)
        self.assertEqual(r_stable.decomposition_products, {})
        self.assertEqual(r_stable.dissolved_aqueous_products, ())

        # A2: non-isothermal TR-BDF2 achieves 2nd-order temporal convergence
        errs = []
        for n_sub in (48, 96, 192):
            res_a2 = simulate_fickian_annealing_profile(
                half_dimension_um=100.0, d0_cm2_per_s=1.0e-5, activation_energy_eV=0.5,
                times_s=[0.0, 100.0], temperatures_K=[700.0, 1100.0],
                equilibrium_surface_concentrations=[1.0, 1.0], initial_concentration=0.0,
                geometry="slab", n_radial_cells=60, n_time_substeps_per_segment=n_sub,
            )
            errs.append(res_a2.volume_average_concentration)
        ref_a2 = simulate_fickian_annealing_profile(
            half_dimension_um=100.0, d0_cm2_per_s=1.0e-5, activation_energy_eV=0.5,
            times_s=[0.0, 100.0], temperatures_K=[700.0, 1100.0],
            equilibrium_surface_concentrations=[1.0, 1.0], initial_concentration=0.0,
            geometry="slab", n_radial_cells=60, n_time_substeps_per_segment=768,
        ).volume_average_concentration
        order_a2 = math.log2(abs(errs[0] - ref_a2) / abs(errs[1] - ref_a2))
        self.assertGreater(order_a2, 1.8)

        # T1/T2/T3: extreme nucleation barrier without exp(-700) floor, tiny onset_fraction, unsorted temperatures
        kw_t = dict(
            equilibrium_temperature_K=1200.0, transformation_enthalpy_eV_per_atom=0.15,
            interfacial_energy_eV_per_angstrom2=0.025, atomic_volume_angstrom3=15.0,
            diffusion_activation_eV=1.2,
        )
        pt_hi_b = evaluate_cnt_jmak_point(temperature_K=1050.0, **kw_t)
        self.assertGreater(pt_hi_b.nucleation_barrier_over_kBT, 700.0)
        self.assertGreater(math.log10(pt_hi_b.time_to_50pct_s), 50.0)
        t_sorted = compute_ttt_diagram(temperatures_K=[400.0, 500.0, 600.0, 800.0, 1000.0], **kw_t)
        t_unsort = compute_ttt_diagram(temperatures_K=[600.0, 400.0, 500.0, 800.0, 1000.0], **kw_t)
        self.assertTrue(within(abs(t_sorted.nose_temperature_K - t_unsort.nose_temperature_K), 1.0e-3))

        # X1 & X3: boundary-adjacent peak tails preserved across nested windows & collinear unmixing flagged
        s_x = CrystalStructure(
            np.diag([4.0, 4.0, 4.0]),
            [CrystalSite(0, "Al0", "Al", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))],
            formula="Al",
        )
        p_wide = simulate_powder_xrd(s_x, two_theta_min_deg=15.0, two_theta_max_deg=45.0, step_deg=0.05)
        p_narrow = simulate_powder_xrd(s_x, two_theta_min_deg=22.4, two_theta_max_deg=45.0, step_deg=0.05)
        idx_w = int(np.argmin(np.abs(p_wide.two_theta_grid_deg - p_narrow.two_theta_grid_deg[0])))
        self.assertTrue(
            within(
                abs(p_narrow.absolute_profile_intensity[0] - p_wide.absolute_profile_intensity[idx_w]),
                1.0e-5 * max(1.0, float(p_wide.absolute_profile_intensity[idx_w])),
            )
        )
        unmix_dup = unmix_multiphase_xrd_weights(
            p_wide.two_theta_grid_deg, p_wide.absolute_profile_intensity, [p_wide, p_wide],
            phase_names=["P", "Q"], refine_lattice_strain=False, refine_peak_width=False,
        )
        self.assertFalse(unmix_dup.is_identifiable)
        self.assertTrue(len(unmix_dup.warnings) > 0)


if __name__ == "__main__":
    unittest.main()
