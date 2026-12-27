# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Rigorous analytic, finite-difference, and independent-BVP verification suite for `equipoise.vapor_growth`:
  1. Maier-Kelley Gibbs-Helmholtz derivative `d(mu^0)/dT = -S^0(T)`, JANAF diatomic consistency
     with `phase_stability.ideal_diatomic_gas_delta_mu_eV`, and convex-dual RAND homogeneous gas
     equilibrium in both isobaric (T, P) and isochoric (T, V) modes vs extensive finite differences
     `dG/dn_i|_{T,P} = mu_i` and `dF/dn_i|_{T,V} = mu_i` and exact `K_p(T)` mass-action laws.
  2. Congruent single-species Clausius-Clapeyron and dissociative binary sublimation
     `AB(s) <-> A(g) + 0.5 B2(g)` vapor pressures, cooling condensation vs endothermic pyrolytic
     CVD heating deposition onset, multi-solid CVD single-phase window, 2-zone Stefan stagnant-gas
     & sealed-ampoule CVT transport, and exothermic vs endothermic transport-direction reversal.
  3. Fuller-Schettler-Giddings (1966) binary diffusivity, Hertz-Knudsen vacuum sublimation flux,
     Grove (1967) CVD Damköhler kinetics & axial plug-flow depletion, strong-attraction &
     miscibility-gap `VaporSublatticePartitionSpec` vs dense 1D simplex grid, non-circular inverse
     vapor feed check, and dilute + non-dilute Rayleigh PVT source depletion vs exact invariant.
  4. Burton-Cabrera-Frank (1951) terrace diffusion capture efficiency vs independent 1D finite-
     difference Robin BVP solver, Bauer FM/SK/VW wetting & Matthews-Blakeslee (1974) critical
     thickness force balance, and strict input validation guards.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise import (
    GasSpeciesSpec,
    IdealGasMixtureModel,
    KB_EV_PER_K,
    R_BAR_CM3_PER_MOL_K,
    SolidPhaseSpec,
    VaporSublatticePartitionSpec,
    evaluate_bcf_step_flow_and_spiral_growth,
    evaluate_cvd_deposition_point,
    evaluate_cvd_grove_growth_rate,
    evaluate_epitaxial_growth_mode_and_critical_thickness,
    evaluate_fuller_binary_diffusivity,
    evaluate_hertz_knudsen_sublimation_flux,
    ideal_diatomic_gas_delta_mu_eV,
    map_cvd_deposition_field,
    scan_cvt_temperature_window,
    simulate_cvt_ampoule_transport,
    simulate_rayleigh_pvt_source_depletion,
    solve_condensation_temperature,
    solve_equilibrium_vapor_pressure,
    solve_gas_phase_equilibrium,
    solve_heterogeneous_zone_saturation,
    solve_inverse_vapor_feed_for_target_crystal,
    solve_vapor_solid_partitioning,
)
from equipoise.units import NA_PER_MOL, R_GAS_J_PER_MOL_K
from equipoise.verification import assert_falsifiable, within


class TestGasThermodynamicsAndRANDEquilibrium(unittest.TestCase):
    """Maier-Kelley derivatives, JANAF diatomic consistency, and isobaric/isochoric RAND equilibrium."""

    def test_maier_kelley_gibbs_helmholtz_and_diatomic_reference_consistency(self) -> None:
        t_test = 1150.0
        dt = 1.0e-3
        sp_good = GasSpeciesSpec.from_janaf(
            "SiCl4",
            {"Si": 1.0, "Cl": 4.0},
            enthalpy_298_kJ_per_mol=-662.7,
            entropy_298_J_per_mol_K=330.9,
            cp_J_per_mol_K=95.0,
            cp_b_J_per_mol_K2=0.012,
            cp_c_J_K_per_mol=-1.4e6,
        )
        sp_bad = GasSpeciesSpec.from_janaf(
            "SiCl4",
            {"Si": 1.0, "Cl": 4.0},
            enthalpy_298_kJ_per_mol=-662.7,
            entropy_298_J_per_mol_K=330.9,
            cp_J_per_mol_K=95.0 * 1.05,
            cp_b_J_per_mol_K2=0.012,
            cp_c_J_K_per_mol=-1.4e6,
        )
        # Finite-difference -dG^0/dT of sp_good must match analytical S^0(T) of sp_good, not sp_bad
        s_fd = -(sp_good.standard_gibbs_eV(t_test + dt) - sp_good.standard_gibbs_eV(t_test - dt)) / (2.0 * dt)
        # analytic: thermodynamic Maxwell identity -d(mu^0)/dT = S^0(T)
        assert_falsifiable(
            lambda sp: within(abs(sp.standard_entropy_eV_per_K(t_test) - s_fd) / abs(s_fd), 1.0e-9),
            sp_good,
            sp_bad,
            what="Maier-Kelley entropy vs finite-difference -dG^0/dT",
        )

        # Cross-check GasSpeciesSpec.from_diatomic_reference vs phase_stability.ideal_diatomic_gas_delta_mu_eV
        for name in ("O2", "N2", "Cl2", "H2", "F2"):
            sp_d = GasSpeciesSpec.from_diatomic_reference(name)
            mu_atom_vg = 0.5 * sp_d.chemical_potential_eV(1100.0, 0.25)
            mu_atom_ps = ideal_diatomic_gas_delta_mu_eV(1100.0, 0.25, species=name)
            # analytic: identical NIST-JANAF diatomic ideal-gas chemical potential per atom
            self.assertTrue(within(abs(mu_atom_vg - mu_atom_ps), 1.0e-12))

    def test_rand_isobaric_and_isochoric_finite_differences_and_mass_action(self) -> None:
        t_k = 1200.0
        kbt = KB_EV_PER_K * t_k
        sp_a2 = GasSpeciesSpec("A2", {"A": 2.0}, enthalpy_ref_eV=0.0, entropy_ref_eV_per_K=0.0)
        sp_a = GasSpeciesSpec("A", {"A": 1.0}, enthalpy_ref_eV=0.55, entropy_ref_eV_per_K=0.0)
        sp_b2 = GasSpeciesSpec("B2", {"B": 2.0}, enthalpy_ref_eV=0.0, entropy_ref_eV_per_K=0.0)
        sp_ab = GasSpeciesSpec("AB", {"A": 1.0, "B": 1.0}, enthalpy_ref_eV=-0.18, entropy_ref_eV_per_K=0.0)
        sp_trace = GasSpeciesSpec("A2B", {"A": 2.0, "B": 1.0}, enthalpy_ref_eV=5.8, entropy_ref_eV_per_K=0.0)
        gas = IdealGasMixtureModel([sp_a2, sp_a, sp_b2, sp_ab, sp_trace])

        eq_p = solve_gas_phase_equilibrium(gas, {"A": 1.3, "B": 0.9}, t_k, total_pressure_bar=1.8)
        eq_v = solve_gas_phase_equilibrium(gas, {"A": 1.3, "B": 0.9}, t_k, volume_cm3=350.0)

        for eq in (eq_p, eq_v):
            self.assertTrue(within(eq.element_conservation_max_error, 1.0e-11))
            self.assertTrue(within(eq.kkt_max_residual_eV, 1.0e-11))
            # analytic: exact mass-action constants K_p1 = p_A^2 / p_A2, K_p2 = p_AB^2 / (p_A2 * p_B2)
            p_a2 = eq.partial_pressures_bar["A2"]
            p_a = eq.partial_pressures_bar["A"]
            p_b2 = eq.partial_pressures_bar["B2"]
            p_ab = eq.partial_pressures_bar["AB"]
            kp1_exact = math.exp(-(2.0 * sp_a.standard_gibbs_eV(t_k) - sp_a2.standard_gibbs_eV(t_k)) / kbt)
            kp2_exact = math.exp(
                -(2.0 * sp_ab.standard_gibbs_eV(t_k) - sp_a2.standard_gibbs_eV(t_k) - sp_b2.standard_gibbs_eV(t_k)) / kbt
            )
            self.assertTrue(within(abs((p_a * p_a / p_a2) - kp1_exact) / kp1_exact, 1.0e-10))
            self.assertTrue(within(abs((p_ab * p_ab / (p_a2 * p_b2)) - kp2_exact) / kp2_exact, 1.0e-10))
            # Trace species at ~10^-25 bar must still satisfy K_p = p_A2B / (p_A2 * p_B2^0.5)
            p_tr = eq.partial_pressures_bar["A2B"]
            kp_tr_exact = math.exp(
                -(sp_trace.standard_gibbs_eV(t_k) - sp_a2.standard_gibbs_eV(t_k) - 0.5 * sp_b2.standard_gibbs_eV(t_k))
                / kbt
            )
            self.assertLess(p_tr, 1.0e-20)
            self.assertTrue(within(abs((p_tr / (p_a2 * math.sqrt(p_b2))) - kp_tr_exact) / kp_tr_exact, 1.0e-9))

        # Extensive finite-difference check: dG/dn_i|_{T,P} == mu_i and dF/dn_i|_{T,V} == mu_i
        n_test = {"A2": 0.4, "A": 0.25, "B2": 0.3, "AB": 0.5}
        h = 1.0e-7
        p_test = 1.8
        v_test = 350.0
        n_tot = sum(n_test.values())
        mu_p_an = gas.chemical_potentials_eV({k: (v / n_tot) * p_test for k, v in n_test.items()}, t_k)
        mu_v_an = gas.chemical_potentials_eV(
            {k: v * R_BAR_CM3_PER_MOL_K * t_k / v_test for k, v in n_test.items()}, t_k
        )

        max_err_g = 0.0
        for k in n_test:
            np_m, nm_m = dict(n_test), dict(n_test)
            np_m[k] += h
            nm_m[k] -= h
            dg_dn = (
                gas.gibbs_free_energy_eV(np_m, t_k, total_pressure_bar=p_test)
                - gas.gibbs_free_energy_eV(nm_m, t_k, total_pressure_bar=p_test)
            ) / (2.0 * h)
            max_err_g = max(max_err_g, abs(dg_dn - mu_p_an[k]))
        self.assertTrue(within(max_err_g, 1.0e-8))

        def _isochoric_fd_err(include_pv_term: bool) -> float:
            worst_e = 0.0
            for k in n_test:
                np_m, nm_m = dict(n_test), dict(n_test)
                np_m[k] += h
                nm_m[k] -= h
                fp = gas.helmholtz_free_energy_eV(np_m, t_k, volume_cm3=v_test)
                fm = gas.helmholtz_free_energy_eV(nm_m, t_k, volume_cm3=v_test)
                if not include_pv_term:
                    # Omitting -N k_B T (wrongly using G at constant V) shifts d/dn by +k_B T
                    fp += sum(np_m.values()) * kbt
                    fm += sum(nm_m.values()) * kbt
                worst_e = max(worst_e, abs((fp - fm) / (2.0 * h) - mu_v_an[k]))
            return worst_e

        # Negative control: omitting -N k_B T in Helmholtz F(n, T, V) fails by k_B T ~ 0.10 eV
        assert_falsifiable(
            lambda flag: within(_isochoric_fd_err(flag), 1.0e-8),
            True,
            False,
            what="Isochoric Helmholtz derivative dF/dn_i|_{T,V} == mu_i",
        )

        # Scale invariance across 9 orders of magnitude (1e-9 mol feed matches 1.0 mol partial pressures & potentials)
        eq_tiny = solve_gas_phase_equilibrium(gas, {"A": 1.3e-9, "B": 0.9e-9}, t_k, total_pressure_bar=1.8)
        self.assertTrue(within(eq_tiny.element_conservation_max_error, 1.0e-18))
        self.assertTrue(within(abs(eq_tiny.element_potentials_eV["A"] - eq_p.element_potentials_eV["A"]), 1.0e-10))
        self.assertTrue(
            within(abs(eq_tiny.partial_pressures_bar["AB"] - eq_p.partial_pressures_bar["AB"]) / eq_p.partial_pressures_bar["AB"], 1.0e-10)
        )


class TestSublimationCVDAndCVTTransport(unittest.TestCase):
    """Sublimation pressures, cooling vs pyrolytic CVD onset, Stefan CVT & direction reversal."""

    def test_clausius_clapeyron_and_dissociative_binary_sublimation(self) -> None:
        t_k = 1300.0
        kbt = KB_EV_PER_K * t_k
        sol_a = SolidPhaseSpec("A_s", {"A": 1.0}, energy_eV_per_fu=-2.0)
        dh_sub = 1.6
        t_sub = 1600.0
        sp_a = GasSpeciesSpec.from_solid_sublimation(
            "A_g", sol_a, enthalpy_of_sublimation_eV=dh_sub, sublimation_point_K=t_sub
        )
        gas1 = IdealGasMixtureModel([sp_a])
        sub1 = solve_equilibrium_vapor_pressure(gas1, sol_a, t_k)
        # analytic: Clausius-Clapeyron P_eq(T) = p_ref * exp(-(dH_sub / k_B) * (1/T - 1/T_sub))
        p_cc_exact = math.exp(-(dh_sub / KB_EV_PER_K) * (1.0 / t_k - 1.0 / t_sub))
        self.assertTrue(within(abs(sub1.equilibrium_vapor_pressure_bar - p_cc_exact) / p_cc_exact, 1.0e-10))
        self.assertTrue(within(abs(sub1.effective_sublimation_enthalpy_eV_per_mol_gas - dh_sub) / dh_sub, 1.0e-6))

        # Congruent binary dissociative sublimation: AB(s) <-> A(g) + 0.5 B2(g)
        sol_ab = SolidPhaseSpec("AB_s", {"A": 1.0, "B": 1.0}, energy_eV_per_fu=-1.8)
        sp_ag = GasSpeciesSpec("A_g", {"A": 1.0}, enthalpy_ref_eV=0.2, entropy_ref_eV_per_K=1.2e-3)
        sp_b2 = GasSpeciesSpec("B2_g", {"B": 2.0}, enthalpy_ref_eV=0.0, entropy_ref_eV_per_K=1.6e-3)
        gas_ab = IdealGasMixtureModel([sp_ag, sp_b2])
        sub_ab = solve_equilibrium_vapor_pressure(gas_ab, sol_ab, t_k)
        # analytic: p_A = 2 p_B2, p_A * p_B2^(1/2) = K_p => p_B2 = (K_p / 2)^(2/3), P_tot = 3 p_B2
        dg_rxn = sp_ag.standard_gibbs_eV(t_k) + 0.5 * sp_b2.standard_gibbs_eV(t_k) - sol_ab.gibbs_eV_per_fu(t_k)
        kp_ab = math.exp(-dg_rxn / kbt)
        p_tot_exact = 3.0 * ((0.5 * kp_ab) ** (2.0 / 3.0))

        def _ab_rel_err(e_solid: float) -> float:
            s_try = SolidPhaseSpec("AB_s", {"A": 1.0, "B": 1.0}, energy_eV_per_fu=e_solid)
            res = solve_equilibrium_vapor_pressure(gas_ab, s_try, t_k)
            return abs(res.equilibrium_vapor_pressure_bar - p_tot_exact) / p_tot_exact

        assert_falsifiable(
            lambda es: within(_ab_rel_err(es), 1.0e-9),
            -1.8,
            -1.78,
            what="Dissociative binary sublimation pressure AB(s) <-> A(g) + 0.5 B2(g)",
        )

    def test_pyrolytic_heating_cvd_onset_and_single_phase_window(self) -> None:
        # Endothermic pyrolysis: MH4(g) -> M(s) + 2 H2(g), dH > 0, dS > 0 => deposits on HEATING
        # Choose constant standard enthalpies/entropies so analytical T_onset is exact:
        #   Delta G_dep(T) = G_M(T) + 2 mu_H2(T, p_H2) - mu_MH4(T, p_MH4) == 0
        sp_mh4 = GasSpeciesSpec("MH4", {"M": 1.0, "H": 4.0}, enthalpy_ref_eV=-0.40, entropy_ref_eV_per_K=1.6e-3)
        sp_h2 = GasSpeciesSpec("H2", {"H": 2.0}, enthalpy_ref_eV=0.0, entropy_ref_eV_per_K=1.3e-3)
        gas_pyr = IdealGasMixtureModel([sp_mh4, sp_h2])
        sol_m = SolidPhaseSpec("M_s", {"M": 1.0}, energy_eV_per_fu=0.0, entropy_eV_per_fu_K=0.0, is_target=True)
        sol_bad = SolidPhaseSpec("M_meta", {"M": 1.0}, energy_eV_per_fu=0.35, entropy_eV_per_fu_K=0.0)

        feed = {"MH4": 0.05, "H2": 0.95}
        p_tot = 1.0
        # Cooling mode must return None (endothermic pyrolysis is undersaturated at low T, supersaturated at high T!)
        self.assertIsNone(
            solve_condensation_temperature(
                gas_pyr, sol_m, feed, total_pressure_bar=p_tot, t_min_K=300.0, t_max_K=1500.0, deposition_regime="cooling"
            )
        )
        t_heat = solve_condensation_temperature(
            gas_pyr, sol_m, feed, total_pressure_bar=p_tot, t_min_K=300.0, t_max_K=1500.0, deposition_regime="heating"
        )
        self.assertIsNotNone(t_heat)
        assert t_heat is not None
        # analytic: 0.40 - T * (2*1.3e-3 - 1.6e-3) + k_B T ln(0.95^2 / 0.05) = 0
        #   => T_onset = 0.40 / (1.0e-3 - k_B * ln(0.95^2 / 0.05))
        t_onset_exact = 0.40 / (1.0e-3 - KB_EV_PER_K * math.log((0.95 * 0.95) / 0.05))
        self.assertTrue(within(abs(t_heat - t_onset_exact) / t_onset_exact, 1.0e-9))

        # Single-phase CVD window between M_s onset and M_meta onset
        pt_win = evaluate_cvd_deposition_point(gas_pyr, [sol_m, sol_bad], feed, t_heat + 120.0, p_tot)
        self.assertEqual(pt_win.primary_depositing_phase, "M_s")
        self.assertTrue(pt_win.is_single_phase_deposition)
        self.assertGreater(pt_win.parasitic_margin_eV_per_atom, 0.0)

        cmap = map_cvd_deposition_field(
            gas_pyr,
            [sol_m, sol_bad],
            [(feed, t_heat - 80.0, p_tot), (feed, t_heat + 120.0, p_tot)],
        )
        self.assertAlmostEqual(cmap.target_single_phase_fraction, 0.5, places=12)

        # Multiphase GaAs MOVPE: V/III=50 yields single-phase GaAs (no Ga droplets); Ga-rich III/V=2 co-deposits Ga_l
        ga_g = GasSpeciesSpec("Ga_g", {"Ga": 1.0}, enthalpy_ref_eV=2.82, entropy_ref_eV_per_K=1.75e-3)
        as4_g = GasSpeciesSpec("As4_g", {"As": 4.0}, enthalpy_ref_eV=1.49, entropy_ref_eV_per_K=3.26e-3)
        h2_g = GasSpeciesSpec("H2_g", {"H": 2.0}, enthalpy_ref_eV=0.0, entropy_ref_eV_per_K=1.35e-3)
        movpe_gas = IdealGasMixtureModel([ga_g, as4_g, h2_g])
        ga_l = SolidPhaseSpec("Ga_l", {"Ga": 1.0}, energy_eV_per_fu=0.06, entropy_eV_per_fu_K=4.8e-4)
        as_s = SolidPhaseSpec("As_s", {"As": 1.0}, energy_eV_per_fu=0.0, entropy_eV_per_fu_K=3.7e-4)
        gaas_s = SolidPhaseSpec("GaAs_s", {"Ga": 1.0, "As": 1.0}, energy_eV_per_fu=-0.85, entropy_eV_per_fu_K=6.6e-4, is_target=True)
        pt_v50 = evaluate_cvd_deposition_point(movpe_gas, [ga_l, as_s, gaas_s], {"Ga": 1.0e-4, "As": 5.0e-3, "H": 2.0}, 950.0, 0.1)
        pt_ga_rich = evaluate_cvd_deposition_point(movpe_gas, [ga_l, as_s, gaas_s], {"Ga": 2.0e-4, "As": 1.0e-4, "H": 2.0}, 950.0, 0.1)
        assert_falsifiable(
            lambda pt: pt.primary_depositing_phase == "GaAs_s" and pt.is_single_phase_deposition,
            pt_v50,
            pt_ga_rich,
            what="Multiphase GaAs MOVPE V/III=50 single-phase vs Ga-rich co-deposition",
        )
        self.assertIn("Ga_l", pt_ga_rich.equilibrium_condensed_phases)

        # Multiphase Si-C-H CVD field: finite single-phase SiC window flanked by SiC+Si and SiC+C
        si_g = GasSpeciesSpec("Si_g", {"Si": 1.0}, enthalpy_ref_eV=4.66, entropy_ref_eV_per_K=1.74e-3)
        sih4_g = GasSpeciesSpec("SiH4_g", {"Si": 1.0, "H": 4.0}, enthalpy_ref_eV=0.35, entropy_ref_eV_per_K=2.12e-3)
        ch4_g = GasSpeciesSpec("CH4_g", {"C": 1.0, "H": 4.0}, enthalpy_ref_eV=-0.78, entropy_ref_eV_per_K=1.93e-3)
        sic_gas = IdealGasMixtureModel([si_g, sih4_g, ch4_g, h2_g])
        si_s = SolidPhaseSpec("Si_s", {"Si": 1.0}, energy_eV_per_fu=0.0, entropy_eV_per_fu_K=2.0e-4)
        c_s = SolidPhaseSpec("C_s", {"C": 1.0}, energy_eV_per_fu=0.0, entropy_eV_per_fu_K=6.0e-5)
        sic_s = SolidPhaseSpec("SiC_s", {"Si": 1.0, "C": 1.0}, energy_eV_per_fu=-0.75, entropy_eV_per_fu_K=1.7e-4, is_target=True)
        sic_conds = [({"Si": 1.0e-3, "C": r * 1.0e-3, "H": 2.0}, 1500.0, 1.0) for r in (0.3, 3.0, 50.0)]
        sic_map = map_cvd_deposition_field(sic_gas, [si_s, c_s, sic_s], sic_conds, target_phase="SiC_s")
        self.assertGreater(sic_map.target_single_phase_fraction, 0.0)
        self.assertTrue(sic_map.points[1].is_single_phase_deposition)
        self.assertEqual(sic_map.points[1].primary_depositing_phase, "SiC_s")
        self.assertIn("Si_s", sic_map.points[0].equilibrium_condensed_phases)
        self.assertIn("C_s", sic_map.points[2].equilibrium_condensed_phases)

    def test_stefan_stagnant_carrier_pvt_sealed_ampoule_and_cvt_direction_reversal(self) -> None:
        # 1. Exact Stefan (1873) stagnant carrier gas PVT diffusion identity
        sol_m = SolidPhaseSpec("M_s", {"Si": 1.0}, energy_eV_per_fu=-2.5)
        sp_mv = GasSpeciesSpec.from_solid_sublimation(
            "Si_g", sol_m, enthalpy_of_sublimation_eV=1.4, sublimation_point_K=1500.0
        )
        sp_ar = GasSpeciesSpec("Ar", {"Ar": 1.0}, enthalpy_ref_eV=0.0, entropy_ref_eV_per_K=1.5e-3)
        gas_pvt = IdealGasMixtureModel([sp_mv, sp_ar])

        t1, t2 = 1420.0, 1280.0
        p_tot = 1.0
        d_eff = 1.25
        l_cm = 12.0
        cvt = simulate_cvt_ampoule_transport(
            gas_pvt,
            sol_m,
            {"Ar": 1.0},
            t_source_K=t1,
            t_sink_K=t2,
            total_pressure_bar=p_tot,
            diffusion_length_cm=l_cm,
            effective_diffusivity_cm2_per_s=d_eff,
        )
        pv1 = solve_equilibrium_vapor_pressure(IdealGasMixtureModel([sp_mv]), sol_m, t1).equilibrium_vapor_pressure_bar
        pv2 = solve_equilibrium_vapor_pressure(IdealGasMixtureModel([sp_mv]), sol_m, t2).equilibrium_vapor_pressure_bar
        t_mean = 0.5 * (t1 + t2)
        # analytic: Stefan (1873) stagnant-film flux J = (D * P_tot / (L * R * T_mean)) * ln((P_tot - p_v2) / (P_tot - p_v1))
        j_stefan_exact = (d_eff * p_tot / (l_cm * R_BAR_CM3_PER_MOL_K * t_mean)) * math.log(
            (p_tot - pv2) / (p_tot - pv1)
        )
        assert_falsifiable(
            lambda j_val: within(abs(j_val - j_stefan_exact) / j_stefan_exact, 1.0e-8),
            cvt.molar_flux_stefan_mol_per_cm2_s,
            cvt.molar_flux_schaefer_mol_per_cm2_s,
            what="Stefan stagnant-gas log-mean PVT flux vs linear Schaefer approximation at high vapor pressure",
        )
        self.assertEqual(cvt.transport_direction, "source_to_sink")
        self.assertIsNotNone(cvt.mass_transport_rate_mg_per_h)

        # 2. Sealed-ampoule self-consistent pressure conserves transport agent across (V1, T1) + (V2, T2)
        v1, v2 = 12.0, 18.0
        n_ar_sealed = 4.0e-4
        cvt_sealed = simulate_cvt_ampoule_transport(
            gas_pvt,
            sol_m,
            {"Ar": n_ar_sealed},
            t_source_K=t1,
            t_sink_K=t2,
            source_zone_volume_cm3=v1,
            sink_zone_volume_cm3=v2,
            effective_diffusivity_cm2_per_s=d_eff,
        )
        n_ar_check = (
            (v1 / (R_BAR_CM3_PER_MOL_K * t1)) * cvt_sealed.source_zone.element_atomic_pressures_bar["Ar"]
            + (v2 / (R_BAR_CM3_PER_MOL_K * t2)) * cvt_sealed.sink_zone.element_atomic_pressures_bar["Ar"]
        )
        self.assertTrue(within(abs(n_ar_check - n_ar_sealed) / n_ar_sealed, 1.0e-9))

        # Sealed-ampoule low-carrier refusal: Ar charge far below (V2/RT2)*(p_sub(T1)-p_sub(T2)) must raise ValueError
        with self.assertRaises(ValueError):
            simulate_cvt_ampoule_transport(
                gas_pvt,
                sol_m,
                {"Ar": 1.0e-9},
                t_source_K=t1,
                t_sink_K=t2,
                source_zone_volume_cm3=v1,
                sink_zone_volume_cm3=v2,
                effective_diffusivity_cm2_per_s=d_eff,
            )

        # 3. Exothermic vs endothermic (Van Arkel-de Boer) CVT transport direction reversal
        # Reaction M(s) + 2 I2(g) <-> MI4(g): exothermic (dH < 0) transports COLD -> HOT (sink_to_source when T1 > T2)
        sol_ti = SolidPhaseSpec("Ti_s", {"Ti": 1.0}, energy_eV_per_fu=0.0)
        sp_i2 = GasSpeciesSpec("I2", {"I": 2.0}, enthalpy_ref_eV=0.0, entropy_ref_eV_per_K=2.7e-3)
        sp_tii4 = GasSpeciesSpec("TiI4", {"Ti": 1.0, "I": 4.0}, enthalpy_ref_eV=-1.2, entropy_ref_eV_per_K=4.2e-3)
        gas_van_arkel = IdealGasMixtureModel([sp_i2, sp_tii4])
        scan_va = scan_cvt_temperature_window(
            gas_van_arkel,
            sol_ti,
            {"I2": 1.0},
            mean_temperatures_K=[950.0, 1100.0],
            delta_T_K=100.0,
            total_pressure_bar=0.5,
            effective_diffusivity_cm2_per_s=0.8,
        )
        self.assertEqual(scan_va[0].transport_direction, "sink_to_source")
        self.assertLess(scan_va[0].molar_flux_stefan_mol_per_cm2_s, 0.0)


class TestKineticsPartitioningAndRayleighPVT(unittest.TestCase):
    """Fuller diffusivity, Hertz-Knudsen, Grove CVD, vapor-solid partitioning & Rayleigh PVT."""

    def test_fuller_diffusivity_hertz_knudsen_and_grove_cvd(self) -> None:
        # 1. Fuller-Schettler-Giddings (1966) H2-N2 binary diffusivity at 298 K, 1.01325 bar
        sp_h2 = GasSpeciesSpec("H2", {"H": 2.0})
        sp_n2 = GasSpeciesSpec("N2", {"N": 2.0})
        d_h2_n2 = evaluate_fuller_binary_diffusivity(sp_h2, sp_n2, 298.0, 1.01325)
        # ref: Fuller, Schettler & Giddings, Ind. Eng. Chem. 58, 18 (1966): experimental D(H2-N2, 298 K, 1 atm) ~ 0.78 cm^2/s
        self.assertTrue(within(abs(d_h2_n2 - 0.78) / 0.78, 0.05))
        # Exact T^1.75 / P scaling
        d_scaled = evaluate_fuller_binary_diffusivity(sp_h2, sp_n2, 596.0, 2.0265)
        self.assertTrue(within(abs(d_scaled / d_h2_n2 - (2.0 ** 1.75) / 2.0), 1.0e-12))

        # 2. Hertz-Knudsen ballistic vacuum sublimation flux
        sp_si = GasSpeciesSpec("Si", {"Si": 1.0})
        hk = evaluate_hertz_knudsen_sublimation_flux(
            sp_si, p_source_bar=1.0e-5, t_source_K=1500.0, solid_volume_angstrom3_per_fu=20.0
        )
        # analytic: J_mol = P / sqrt(2 pi M R T)
        j_hk_exact = (1.0e-5 * 1.0e5) / math.sqrt(
            2.0 * math.pi * (sp_si.resolved_mass_amu() * 1.0e-3) * R_GAS_J_PER_MOL_K * 1500.0
        )
        self.assertTrue(within(abs(hk.molar_flux_mol_per_m2_s - j_hk_exact) / j_hk_exact, 1.0e-13))
        self.assertGreater(hk.growth_rate_um_per_h or 0.0, 0.0)

        # 3. Grove CVD Damkohler regimes, series resistance & etching crossover
        g_kin = evaluate_cvd_grove_growth_rate(
            precursor_partial_pressure_bar=1.0e-3,
            temperature_K=700.0,
            boundary_layer_thickness_cm=0.5,
            gas_diffusivity_cm2_per_s=2.0,
            surface_rate_prefactor_cm_per_s=1.0e6,
            activation_energy_eV=1.2,
            solid_volume_angstrom3_per_fu=20.0,
            channel_height_cm=2.0,
            mean_flow_velocity_cm_per_s=20.0,
            axial_position_cm=5.0,
        )
        g_diff = evaluate_cvd_grove_growth_rate(
            precursor_partial_pressure_bar=1.0e-3,
            temperature_K=1500.0,
            boundary_layer_thickness_cm=0.5,
            gas_diffusivity_cm2_per_s=2.0,
            surface_rate_prefactor_cm_per_s=1.0e6,
            activation_energy_eV=1.2,
            solid_volume_angstrom3_per_fu=20.0,
        )
        g_etch = evaluate_cvd_grove_growth_rate(
            precursor_partial_pressure_bar=1.0e-4,
            equilibrium_partial_pressure_bar=5.0e-4,
            temperature_K=1200.0,
            boundary_layer_thickness_cm=0.5,
            gas_diffusivity_cm2_per_s=2.0,
            surface_rate_prefactor_cm_per_s=1.0e6,
            activation_energy_eV=1.2,
            solid_volume_angstrom3_per_fu=20.0,
        )
        self.assertEqual(g_kin.rate_limiting_regime, "surface_reaction_limited")
        self.assertEqual(g_diff.rate_limiting_regime, "mass_transport_limited")
        self.assertEqual(g_etch.rate_limiting_regime, "thermodynamic_etching")
        self.assertLess(g_etch.growth_rate_um_per_h, 0.0)
        # analytic: 1 / k_eff = 1 / k_s + 1 / h_g
        inv_err = abs(
            1.0 / g_kin.effective_rate_coeff_cm_per_s
            - (1.0 / g_kin.surface_rate_coeff_cm_per_s + 1.0 / g_kin.mass_transfer_coeff_cm_per_s)
        )
        self.assertTrue(within(inv_err * g_kin.effective_rate_coeff_cm_per_s, 1.0e-14))

    def test_vapor_partitioning_inverse_feed_and_rayleigh_pvt_depletion(self) -> None:
        t_k = 1200.0
        kbt = KB_EV_PER_K * t_k
        gas = IdealGasMixtureModel(
            [
                GasSpeciesSpec("A_g", {"A": 1.0}, enthalpy_ref_eV=-0.1, entropy_ref_eV_per_K=1.4e-3),
                GasSpeciesSpec("B_g", {"B": 1.0}, enthalpy_ref_eV=0.05, entropy_ref_eV_per_K=1.5e-3),
            ]
        )
        p_vap = {"A_g": 0.45, "B_g": 0.55}
        mu_v = gas.chemical_potentials_eV(p_vap, t_k)

        # Strong attraction & miscibility gap vs dense 1D simplex grid
        for omega in (-0.75, +0.34):
            sub = VaporSublatticePartitionSpec(
                name="AB_vap",
                site_multiplicity=1.0,
                species=("A", "B"),
                vapor_species_map={"A": "A_g", "B": "B_g"},
                site_energies_eV={"A": 0.0, "B": 0.02},
                regular_interactions_eV={("A", "B"): omega},
                sticking_factors={"A": 1.0, "B": 0.6},
            )
            res = solve_vapor_solid_partitioning(gas, sub, p_vap, t_k)
            self.assertTrue(within(res["equilibrium_residual_eV"], 1.0e-10))
            # definition: dense 1D simplex grid for independent global free-energy minimum
            ys = np.linspace(1.0e-8, 1.0 - 1.0e-8, 20001)
            f_grid = (
                ys * (0.0 - mu_v["A_g"])
                + (1.0 - ys) * (0.02 - mu_v["B_g"] - kbt * math.log(0.6))
                + kbt * (ys * np.log(ys) + (1.0 - ys) * np.log(1.0 - ys))
                + omega * ys * (1.0 - ys)
            )
            ya_ref = float(ys[int(np.argmin(f_grid))])
            self.assertTrue(within(abs(res["site_fractions"]["A"] - ya_ref), 1.0e-4))

        # Non-circular inverse precursor feed verification
        sub_inv = VaporSublatticePartitionSpec(
            name="AB_inv",
            site_multiplicity=2.0,
            species=("A", "B"),
            vapor_species_map={"A": "A_g", "B": "B_g"},
            site_energies_eV={"A": -0.05, "B": 0.03},
            regular_interactions_eV={("A", "B"): -0.08},
            sticking_factors={"A": 0.9, "B": 0.4},
        )
        y_tgt = {"A": 0.30, "B": 0.70}
        inv = solve_inverse_vapor_feed_for_target_crystal(
            gas, sub_inv, y_tgt, t_k, total_precursor_pressure_bar=0.02
        )
        self.assertTrue(within(inv["max_site_fraction_error"], 1.0e-11))
        # Independent exchange chemical-potential balance
        y_vec = np.array([0.30, 0.70], dtype=np.float64)
        mu_ex = sub_inv.excess_chemical_potentials_eV(y_vec)
        mu_v_inv = gas.chemical_potentials_eV(inv["precursor_partial_pressures_bar"], t_k)
        lams = [
            sub_inv.site_energies_eV[sp]
            + kbt * math.log(y_tgt[sp])
            + float(mu_ex[i])
            - mu_v_inv[sub_inv.vapor_species_map[sp]]
            - kbt * math.log(sub_inv.sticking_for(sp))
            for i, sp in enumerate(("A", "B"))
        ]
        self.assertTrue(within(abs(lams[0] - lams[1]), 1.0e-11))

        # Non-dilute Rayleigh PVT source depletion vs exact closed-form distillation invariant:
        #   (y_B / y_B0) / (y_A / y_A0)^alpha == (1 - f)^(alpha - 1)
        alpha_ba = 2.6
        y_a0, y_b0 = 0.65, 0.35
        f_end = 0.85
        ray = simulate_rayleigh_pvt_source_depletion(
            {"A": 1.0, "B": alpha_ba},
            {"A": y_a0, "B": y_b0},
            [0.0, 0.40, f_end],
            n_substeps=10,
        )
        ya_f = ray.steps[-1].remaining_source_fractions["A"]
        yb_f = ray.steps[-1].remaining_source_fractions["B"]
        lhs = (yb_f / y_b0) / ((ya_f / y_a0) ** alpha_ba)
        rhs = (1.0 - f_end) ** (alpha_ba - 1.0)
        # analytic: exact non-dilute Rayleigh distillation integral
        self.assertTrue(within(abs(lhs - rhs) / rhs, 1.0e-5))

        # Non-zero-start schedule [0.40, 0.85] must match [0.0, 0.40, 0.85] at f=0.40 and f=0.85
        ray_nz = simulate_rayleigh_pvt_source_depletion(
            {"A": 1.0, "B": alpha_ba},
            {"A": y_a0, "B": y_b0},
            [0.40, f_end],
            n_substeps=10,
        )
        self.assertTrue(
            within(abs(ray_nz.steps[0].remaining_source_fractions["B"] - ray.steps[1].remaining_source_fractions["B"]), 1.0e-6)
        )
        self.assertTrue(
            within(abs(ray_nz.steps[-1].remaining_source_fractions["B"] - ray.steps[-1].remaining_source_fractions["B"]), 1.0e-6)
        )


class TestBCFEpitaxyAndGuards(unittest.TestCase):
    """BCF 1D terrace BVP cross-check, Bauer / Matthews-Blakeslee force balance, and input guards."""

    def test_bcf_capture_efficiency_vs_independent_1d_fd_bvp_and_asymptotics(self) -> None:
        # Compare analytic BCF report against an independent 1D finite-difference BVP solver on [-L/2, +L/2]:
        #   D_s d^2 psi / dx^2 - psi / tau_s = 0,   +-D_s dpsi/dx = k_step * (1 - psi) at x = +-L/2
        # where psi(x) = (n_s(x) - n_eq) / (n_inf - n_eq) = sigma(x) / sigma and eta = (1/L) int (1 - psi) dx
        # (Wait: flux into steps = (1/L) int (1 - psi_norm) ... specifically psi = sigma(x)/sigma satisfies
        #  D_s psi'' - (psi - 1)/tau_s = 0 with boundary D_s psi'(L/2) = -k_step * psi(L/2), and
        #  capture efficiency eta = (2 D_s |psi'(L/2)|) / (L / tau_s) = (2 lambda_s^2 / L) * (-psi'(L/2))!)
        t_k = 1100.0
        common = dict(
            temperature_K=t_k,
            vapor_pressure_bar=1.5e-5,
            equilibrium_vapor_pressure_bar=1.0e-5,
            molecular_mass_amu=28.0855,
            lattice_hop_distance_angstrom=3.84,
            step_height_angstrom=3.14,
            area_per_fu_angstrom2=14.7,
            desorption_energy_eV=1.8,
            surface_diffusion_barrier_eV=0.75,
            gamma_lateral_eV_per_angstrom2=0.06,
            vicinal_miscut_deg=0.5,
        )
        k_step_cm_s = 0.05
        rep_robin = evaluate_bcf_step_flow_and_spiral_growth(**common, step_kinetic_velocity_cm_per_s=k_step_cm_s)
        rep_fast = evaluate_bcf_step_flow_and_spiral_growth(**common, step_kinetic_velocity_cm_per_s=None)

        # Independent 1D finite-difference BVP on half-terrace u in [0, L/2] with symmetry psi'(0) = 0
        n_grid = 2001
        l_cm = rep_robin.terrace_width_nm * 1.0e-7
        lam_cm = rep_robin.adatom_diffusion_length_nm * 1.0e-7
        d_s = rep_robin.surface_diffusivity_cm2_per_s
        dx = (0.5 * l_cm) / float(n_grid - 1)
        a_mat = np.zeros((n_grid, n_grid), dtype=np.float64)
        rhs = np.full(n_grid, -1.0 / (lam_cm * lam_cm), dtype=np.float64)
        # Symmetry at u=0: 2*(psi_1 - psi_0)/dx^2 - psi_0/lam^2 = -1/lam^2
        a_mat[0, 0] = -2.0 / (dx * dx) - 1.0 / (lam_cm * lam_cm)
        a_mat[0, 1] = 2.0 / (dx * dx)
        for i in range(1, n_grid - 1):
            a_mat[i, i - 1] = 1.0 / (dx * dx)
            a_mat[i, i] = -2.0 / (dx * dx) - 1.0 / (lam_cm * lam_cm)
            a_mat[i, i + 1] = 1.0 / (dx * dx)
        # Robin BC at u = L/2: D_s * (psi_{N-1} - psi_{N-2})/dx + k_step * psi_{N-1} = 0 (2nd-order ghost node)
        # Using ghost node: psi_N = psi_{N-2} - 2*dx*(k_step/D_s)*psi_{N-1}
        a_mat[-1, -2] = 2.0 / (dx * dx)
        a_mat[-1, -1] = -2.0 / (dx * dx) - 2.0 * (k_step_cm_s / d_s) / dx - 1.0 / (lam_cm * lam_cm)
        psi_num = np.linalg.solve(a_mat, rhs)
        # Capture efficiency = (2 * k_step * psi(L/2)) / (L / tau_s) = (2 * k_step * lam^2 / (D_s * L)) * psi(L/2)
        eta_bvp = (2.0 * k_step_cm_s * (lam_cm * lam_cm) / (d_s * l_cm)) * float(psi_num[-1])
        sigma_mid_bvp = rep_robin.supersaturation_sigma * float(psi_num[0])

        # Negative control: fast-sink (rho_step=0) rep_fast must NOT match the finite-k_step BVP!
        assert_falsifiable(
            lambda r: within(abs(r.terrace_capture_efficiency - eta_bvp) / eta_bvp, 1.0e-5)
            and within(abs(r.mid_terrace_supersaturation_sigma - sigma_mid_bvp) / sigma_mid_bvp, 1.0e-5),
            rep_robin,
            rep_fast,
            what="BCF Robin-boundary terrace capture efficiency vs 1D finite-difference BVP",
        )

    def test_bauer_epitaxy_matthews_blakeslee_and_validation_guards(self) -> None:
        # Strained Stranski-Krastanov film: uncapped vs capped critical thickness
        rep_uncapped = evaluate_epitaxial_growth_mode_and_critical_thickness(
            film_lattice_constant_angstrom=5.658,
            substrate_lattice_constant_angstrom=5.431,
            burgers_vector_angstrom=3.84,
            poisson_ratio=0.28,
            gamma_film_J_per_m2=1.0,
            gamma_substrate_J_per_m2=1.3,
            gamma_interface_J_per_m2=0.1,
            geometry="uncapped_single_layer",
        )
        rep_capped = evaluate_epitaxial_growth_mode_and_critical_thickness(
            film_lattice_constant_angstrom=5.658,
            substrate_lattice_constant_angstrom=5.431,
            burgers_vector_angstrom=3.84,
            poisson_ratio=0.28,
            gamma_film_J_per_m2=1.0,
            gamma_substrate_J_per_m2=1.3,
            gamma_interface_J_per_m2=0.1,
            geometry="capped_double_interface",
        )
        self.assertEqual(rep_uncapped.thermodynamic_growth_mode, "Stranski_Krastanov")
        self.assertTrue(within(rep_uncapped.force_balance_residual_dimensionless, 1.0e-13))
        self.assertTrue(within(rep_capped.force_balance_residual_dimensionless, 1.0e-13))
        self.assertGreater(rep_capped.critical_thickness_angstrom, 2.0 * rep_uncapped.critical_thickness_angstrom)

        # Lattice-matched wetting -> Frank-van der Merwe, infinite h_c; non-wetting -> Volmer-Weber
        rep_fm = evaluate_epitaxial_growth_mode_and_critical_thickness(
            film_lattice_constant_angstrom=5.0,
            substrate_lattice_constant_angstrom=5.0,
            burgers_vector_angstrom=3.5,
            poisson_ratio=0.25,
            gamma_film_J_per_m2=0.8,
            gamma_substrate_J_per_m2=1.2,
        )
        self.assertEqual(rep_fm.thermodynamic_growth_mode, "Frank_van_der_Merwe")
        self.assertTrue(math.isinf(rep_fm.critical_thickness_angstrom))

        rep_vw = evaluate_epitaxial_growth_mode_and_critical_thickness(
            film_lattice_constant_angstrom=5.0,
            substrate_lattice_constant_angstrom=5.0,
            burgers_vector_angstrom=3.5,
            poisson_ratio=0.25,
            gamma_film_J_per_m2=1.5,
            gamma_substrate_J_per_m2=1.0,
        )
        self.assertEqual(rep_vw.thermodynamic_growth_mode, "Volmer_Weber")

        # Strict validation guards: NaN, unknown keys, dual P & V, infeasible feed, P below sublimation
        with self.assertRaises(ValueError):
            GasSpeciesSpec("A", {"A": 1.0}, enthalpy_ref_eV=float("nan"))
        gas = IdealGasMixtureModel([GasSpeciesSpec("AB", {"A": 1.0, "B": 1.0})])
        with self.assertRaises(ValueError):
            solve_gas_phase_equilibrium(gas, {"A": 1.0, "B": 1.0}, 1000.0, total_pressure_bar=1.0, volume_cm3=10.0)
        with self.assertRaises(ValueError):
            solve_gas_phase_equilibrium(gas, {"A": 1.0, "B": 1.0}, 1000.0)
        with self.assertRaises(ValueError):
            # Infeasible: only AB exists in gas, so A:B must be 1:1
            solve_gas_phase_equilibrium(gas, {"A": 2.0, "B": 1.0}, 1000.0, total_pressure_bar=1.0)
        with self.assertRaises(ValueError):
            solve_gas_phase_equilibrium(gas, {"Typo": 1.0}, 1000.0, total_pressure_bar=1.0)
        sol_a = SolidPhaseSpec("A_s", {"A": 1.0}, energy_eV_per_fu=0.0)
        gas_sub = IdealGasMixtureModel(
            [
                GasSpeciesSpec.from_solid_sublimation("A_g", sol_a, enthalpy_of_sublimation_eV=1.0, sublimation_point_K=1000.0),
                GasSpeciesSpec("Ar", {"Ar": 1.0}),
            ]
        )
        with self.assertRaises(ValueError):
            # At T=1000 K, P_sub = 1.0 bar; open zone at P=0.5 bar < P_sub must refuse
            solve_heterogeneous_zone_saturation(gas_sub, sol_a, {"Ar": 1.0}, 1000.0, 0.5)

    def test_stoich_ratio_rename_and_deprecation_aliases(self) -> None:
        import warnings

        sp_si = GasSpeciesSpec("Si", {"Si": 1.0})
        hk_new = evaluate_hertz_knudsen_sublimation_flux(
            sp_si,
            p_source_bar=2.0e-5,
            t_source_K=1550.0,
            solid_volume_angstrom3_per_fu=20.0,
            solid_per_vapor_stoich_ratio=0.5,
        )
        with warnings.catch_warnings(record=True) as w_hk:
            warnings.simplefilter("always")
            hk_old = evaluate_hertz_knudsen_sublimation_flux(
                sp_si,
                p_source_bar=2.0e-5,
                t_source_K=1550.0,
                solid_volume_angstrom3_per_fu=20.0,
                vapor_to_solid_stoich_ratio=0.5,
            )
        self.assertTrue(any(issubclass(x.category, DeprecationWarning) for x in w_hk))
        self.assertTrue(within(abs(hk_new.growth_rate_um_per_h - hk_old.growth_rate_um_per_h), 1.0e-12))
        with self.assertRaises(ValueError):
            evaluate_hertz_knudsen_sublimation_flux(
                sp_si,
                p_source_bar=2.0e-5,
                t_source_K=1550.0,
                solid_volume_angstrom3_per_fu=20.0,
                solid_per_vapor_stoich_ratio=0.5,
                vapor_to_solid_stoich_ratio=1.0,
            )

        cvd_new = evaluate_cvd_grove_growth_rate(
            precursor_partial_pressure_bar=1.0e-3,
            temperature_K=1100.0,
            boundary_layer_thickness_cm=0.3,
            gas_diffusivity_cm2_per_s=2.0,
            surface_rate_prefactor_cm_per_s=1.0e4,
            activation_energy_eV=0.9,
            solid_volume_angstrom3_per_fu=22.0,
            solid_per_precursor_stoich_ratio=0.5,
        )
        with warnings.catch_warnings(record=True) as w_cvd:
            warnings.simplefilter("always")
            cvd_old = evaluate_cvd_grove_growth_rate(
                precursor_partial_pressure_bar=1.0e-3,
                temperature_K=1100.0,
                boundary_layer_thickness_cm=0.3,
                gas_diffusivity_cm2_per_s=2.0,
                surface_rate_prefactor_cm_per_s=1.0e4,
                activation_energy_eV=0.9,
                solid_volume_angstrom3_per_fu=22.0,
                precursor_to_solid_stoich_ratio=0.5,
            )
        self.assertTrue(any(issubclass(x.category, DeprecationWarning) for x in w_cvd))
        self.assertTrue(within(abs(cvd_new.growth_rate_um_per_h - cvd_old.growth_rate_um_per_h), 1.0e-12))
        with self.assertRaises(ValueError):
            evaluate_cvd_grove_growth_rate(
                precursor_partial_pressure_bar=1.0e-3,
                temperature_K=1100.0,
                boundary_layer_thickness_cm=0.3,
                gas_diffusivity_cm2_per_s=2.0,
                surface_rate_prefactor_cm_per_s=1.0e4,
                activation_energy_eV=0.9,
                solid_volume_angstrom3_per_fu=22.0,
                solid_per_precursor_stoich_ratio=0.5,
                precursor_to_solid_stoich_ratio=1.0,
            )

    def test_inverse_vapor_feed_rejects_duplicate_vapor_species_v3(self) -> None:
        """V3: solve_inverse_vapor_feed_for_target_crystal must reject duplicate vapor_species_map targets."""
        gas = IdealGasMixtureModel(
            [
                GasSpeciesSpec("A_g", {"A": 1.0}),
                GasSpeciesSpec("B_g", {"B": 1.0}),
            ]
        )
        sub_dup = VaporSublatticePartitionSpec(
            name="AB_dup",
            site_multiplicity=1.0,
            species=("A", "B"),
            vapor_species_map={"A": "A_g", "B": "A_g"},
            site_energies_eV={"A": 0.0, "B": 0.0},
        )
        with self.assertRaises(ValueError):
            solve_inverse_vapor_feed_for_target_crystal(
                gas, sub_dup, {"A": 0.5, "B": 0.5}, 1000.0, total_precursor_pressure_bar=1.0
            )


if __name__ == "__main__":
    unittest.main()
