# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Rigorous analytic, finite-difference, and Monte Carlo verification suite for `equipoise.melt_growth`:
  1. Ternary subregular Redlich-Kister partial molar chemical potentials vs central finite differences
     of extensive Gibbs free energy `d(N * G) / dn_m`, with real parameter-perturbation negative controls.
  2. Schroeder-van Laar ideal liquidus, retrograde endothermic decarbonation (`None`, no upper-bound
     artifact), exact analytical open-reservoir crossover window, and true crystallization-path
     single-phase cooling window `compute_crystallization_path_window`.
  3. Ideal binary solid-solution Seltz lens liquidus/solidus (`SolidSolutionPhaseSpec`) and
     melt-composition-dependent Lux-Flood open-reservoir basicity.
  4. Strong-attraction (`omega < -6 kT`) and repulsive miscibility-gap sublattice partitioning vs
     independent dense free-energy grid minimization, and non-circular analytical inverse-feed check.
  5. Adaptive RK4 Scheil-Gulliver integration (non-dilute & terminal `f_s = 0.99`) and self-consistent
     evaporative + polythermal flux crystallization vs closed-form Schroeder-van Laar mass balance.
  6. Asymmetric 3-state 1D Markov transfer-matrix stationary probabilities and exact Renewal-Reward
     mean fault-free domain length vs direct linear solve and seeded Monte Carlo simulation.
  7. Wulff / 2D pillbox nucleation identities and strict `NaN` / unknown-key / redundant-basis guards.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise import (
    CalphadLiquidModel,
    KB_EV_PER_K,
    LayerStackingMarkovModel,
    LiquidEndmemberSpec,
    OpenReservoirSpec,
    RedlichKisterBinaryTerm,
    SolidPhaseSpec,
    SolidSolutionPhaseSpec,
    SublatticePartitionSpec,
    compute_crystallization_path_window,
    compute_liquidus_and_primary_phase,
    evaluate_stacking_intergrowth_markov,
    evaluate_wulff_plate_and_2d_nucleation,
    map_primary_crystallization_field,
    scan_peritectic_liquidus_by_control,
    simulate_flux_evaporation_and_cooling,
    simulate_scheil_gulliver_crystallization,
    solve_equilibrium_crystal_partitioning,
    solve_inverse_melt_feed_for_target_crystal,
    solve_phase_liquidus_temperature,
    solve_solid_solution_liquidus_and_solidus,
)
from equipoise.verification import assert_falsifiable, within


class TestCalphadLiquidAndPathWindows(unittest.TestCase):
    """Finite-difference chemical potentials, liquidus brackets, open reservoirs, and path windows."""

    def test_chemical_potentials_match_extensive_finite_differences(self) -> None:
        em_a = LiquidEndmemberSpec("A", {"A": 1.0}, 1200.0, 0.36, reference_solid_energy_eV_per_fu=-2.0)
        em_b = LiquidEndmemberSpec("B", {"B": 1.0}, 1500.0, 0.45, reference_solid_energy_eV_per_fu=-3.5)
        em_c = LiquidEndmemberSpec("C", {"C": 1.0}, 1000.0, 0.25, reference_solid_energy_eV_per_fu=-1.2)
        terms = [
            RedlichKisterBinaryTerm("A", "B", l0_eV=-0.32, l1_eV=0.14, dl0_dT_eV_per_K=1.0e-4),
            RedlichKisterBinaryTerm("B", "C", l0_eV=0.18, l1_eV=-0.07, dl0_dT_eV_per_K=-0.5e-4),
            RedlichKisterBinaryTerm("A", "C", l0_eV=-0.11, l1_eV=0.05),
        ]
        rk_liq = CalphadLiquidModel([em_a, em_b, em_c], binary_terms=terms)
        # Negative-control model dropping l1 asymmetry (Euler x·mu==G would still hold, but d(NG)/dn_m differs!)
        rk_bad = CalphadLiquidModel(
            [em_a, em_b, em_c],
            binary_terms=[RedlichKisterBinaryTerm(t.component_a, t.component_b, l0_eV=t.l0_eV, l1_eV=0.0, dl0_dT_eV_per_K=t.dl0_dT_eV_per_K) for t in terms],
        )
        n0 = {"A": 0.25, "B": 0.45, "C": 0.30}
        t_test = 1150.0
        h = 1.0e-7

        def _fd_mu(model: CalphadLiquidModel) -> Dict[str, float]:
            out = {}
            for k in ("A", "B", "C"):
                np_m = dict(n0)
                nm_m = dict(n0)
                np_m[k] += h
                nm_m[k] -= h
                gp = sum(np_m.values()) * model.gibbs_eV_per_mol(np_m, t_test)
                gm = sum(nm_m.values()) * model.gibbs_eV_per_mol(nm_m, t_test)
                out[k] = (gp - gm) / (2.0 * h)
            return out

        mu_fd = _fd_mu(rk_liq)

        def _max_err_against_true_fd(model: CalphadLiquidModel) -> float:
            mu_an = model.chemical_potentials_eV(n0, t_test, min_clip=0.0)
            return max(abs(mu_an[k] - mu_fd[k]) for k in ("A", "B", "C"))

        # analytic: partial molar chemical potential mu_m = d(N * G_liq) / dn_m
        assert_falsifiable(
            lambda m: within(_max_err_against_true_fd(m), 1.0e-8),
            rk_liq,
            rk_bad,
            what="Subregular Redlich-Kister partial molar chemical potential vs extensive finite difference",
        )

    def test_schroeder_van_laar_and_retrograde_decarbonation_returns_none(self) -> None:
        tm_a, dh_a = 1200.0, 0.36
        em_a = LiquidEndmemberSpec("A", {"A": 1.0}, tm_a, dh_a, reference_solid_energy_eV_per_fu=-2.0)
        em_b = LiquidEndmemberSpec("B", {"B": 1.0}, 1500.0, 0.45, reference_solid_energy_eV_per_fu=-3.5)
        sol_a = SolidPhaseSpec("A_s", {"A": 1.0}, energy_eV_per_fu=-2.0)
        sol_b = SolidPhaseSpec("B_s", {"B": 1.0}, energy_eV_per_fu=-3.5)
        x_a = 0.85
        # analytic: 1 / T_liq = 1 / T_mA - (k_B / dH_A) * ln(X_A)
        t_liq_exact = 1.0 / ((1.0 / tm_a) - (KB_EV_PER_K / dh_a) * math.log(x_a))

        def _err_for_dh(dh_val: float) -> float:
            liq_loc = CalphadLiquidModel(
                [LiquidEndmemberSpec("A", {"A": 1.0}, tm_a, dh_val, -2.0), em_b]
            )
            pt = compute_liquidus_and_primary_phase(liq_loc, [sol_a, sol_b], {"A": x_a, "B": 1.0 - x_a}, t_min_K=600.0, t_max_K=1800.0)
            return abs(float(pt.liquidus_temperature_K) - t_liq_exact) / t_liq_exact

        # Real 1% enthalpy-of-fusion perturbation negative control
        assert_falsifiable(
            lambda dv: within(_err_for_dh(dv), 1.0e-6),
            dh_a,
            dh_a * 1.01,
            what="Schroeder-van Laar binary liquidus temperature",
        )

        # Retrograde endothermic decarbonation: MCO3(l) -> MO(s) + CO2(g) becomes MORE supersaturated on heating
        # because mu(CO2, T) = -T * S_CO2 drops steeply with T; cooling liquidus MUST be None (not t_max * 1.5^8!)
        liq_retro = CalphadLiquidModel(
            endmembers=[
                LiquidEndmemberSpec("K2CO3", {"K": 2.0, "C": 1.0, "O": 3.0}, 1164.0, 0.286, 0.0),
                LiquidEndmemberSpec("MCO3", {"M": 1.0, "C": 1.0, "O": 3.0}, 1600.0, 0.40, 0.0),
            ],
            open_reservoirs=[
                OpenReservoirSpec("CO2", {"C": 1.0, "O": 2.0}, chemical_potential_fn=lambda tk: -0.0022 * tk),
            ],
        )
        sol_retro = SolidPhaseSpec("MO_retro", {"M": 1.0, "O": 1.0}, energy_eV_per_fu=0.8)
        t_retro = solve_phase_liquidus_temperature(
            liq_retro, sol_retro, {"K2CO3": 0.85, "MCO3": 0.15}, t_min_K=900.0, t_max_K=2500.0
        )
        self.assertIsNone(t_retro)

    def test_exact_open_reservoir_window_and_crystallization_path_window(self) -> None:
        # 1. Exact analytical open-reservoir window: MO(s) vs MO2(s) in ideal melt (K2CO3, MCO3) + open CO2, O
        liq = CalphadLiquidModel(
            endmembers=[
                LiquidEndmemberSpec("K2CO3", {"K": 2.0, "C": 1.0, "O": 3.0}, 1164.0, 0.286, 0.0),
                LiquidEndmemberSpec("MCO3", {"M": 1.0, "C": 1.0, "O": 3.0}, 1600.0, 0.40, 0.0),
            ],
            open_reservoirs=[
                OpenReservoirSpec("CO2", {"C": 1.0, "O": 2.0}, chemical_potential_eV=0.0),
                OpenReservoirSpec("O", {"O": 1.0}, chemical_potential_eV=-0.10),
            ],
        )
        sol_low = SolidPhaseSpec("MO", {"M": 1.0, "O": 1.0}, energy_eV_per_fu=-0.12)
        sol_high = SolidPhaseSpec("MO2", {"M": 1.0, "O": 2.0}, energy_eV_per_fu=-0.52, is_target=True)
        sol_flux = SolidPhaseSpec("K2CO3_s", {"K": 2.0, "C": 1.0, "O": 3.0}, energy_eV_per_fu=0.0)

        x_m = 0.20
        mu_o = -0.10
        # analytic: G_solid = G_MCO3^0(T) + kBT ln(x_m) + eta_O * mu_O
        #   => 0.40 * (1 - T/1600) + kBT ln(x_m) = E_solid - eta_O * mu_O
        #   => T_liq = (0.40 - (E_solid - eta_O * mu_O)) / (0.40 / 1600 - kB ln(x_m))
        denom = 0.40 / 1600.0 - KB_EV_PER_K * math.log(x_m)
        t_high_exact = (0.40 - (-0.52 - 1.0 * mu_o)) / denom
        t_low_exact = (0.40 - (-0.12 - 0.0 * mu_o)) / denom
        win_exact = t_high_exact - t_low_exact

        def _win_err_for_o_count(o_count: float) -> float:
            s_test = SolidPhaseSpec("MO2", {"M": 1.0, "O": o_count}, energy_eV_per_fu=-0.52, is_target=True)
            pt = compute_liquidus_and_primary_phase(
                liq, [sol_low, s_test, sol_flux], {"K2CO3": 1.0 - x_m, "MCO3": x_m}, t_min_K=800.0, t_max_K=3500.0
            )
            return abs(pt.primary_window_K - win_exact)

        # Negative control: changing O stoichiometry from 2.0 to 3.0 shifts the analytical window by > 250 K
        assert_falsifiable(
            lambda oc: within(_win_err_for_o_count(oc), 1.0e-5),
            2.0,
            3.0,
            what="Exact analytical open-reservoir primary liquidus window",
        )

        # 2. Ideal binary eutectic: compare fixed-X0 primary_window_K vs true evolving crystallization-path window
        tm_a, dh_a = 1500.0, 0.40
        tm_b, dh_b = 1200.0, 0.32
        liq_bin = CalphadLiquidModel(
            [
                LiquidEndmemberSpec("A", {"A": 1.0}, tm_a, dh_a, 0.0),
                LiquidEndmemberSpec("B", {"B": 1.0}, tm_b, dh_b, 0.0),
            ]
        )
        sa = SolidPhaseSpec("A_s", {"A": 1.0}, 0.0)
        sb = SolidPhaseSpec("B_s", {"B": 1.0}, 0.0)
        # Solve exact binary eutectic T_e where X_A^eq(T_e) + X_B^eq(T_e) == 1
        lo, hi = 500.0, min(tm_a, tm_b)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            s_eq = math.exp(-(dh_a / KB_EV_PER_K) * (1.0 / mid - 1.0 / tm_a)) + math.exp(
                -(dh_b / KB_EV_PER_K) * (1.0 / mid - 1.0 / tm_b)
            )
            if s_eq > 1.0:
                hi = mid
            else:
                lo = mid
        t_eut_exact = 0.5 * (lo + hi)
        x_a0 = 0.75
        t_onset_exact = 1.0 / (1.0 / tm_a - (KB_EV_PER_K / dh_a) * math.log(x_a0))
        true_path_win_exact = t_onset_exact - t_eut_exact

        pw = compute_crystallization_path_window(
            liq_bin, [sa, sb], {"A": x_a0, "B": 1.0 - x_a0}, t_min_K=500.0, t_max_K=1800.0
        )
        self.assertEqual(pw.primary_phase, "A_s")
        self.assertEqual(pw.coprecipitating_phase, "B_s")
        # analytic: true cooling window from X_A0 along A liquidus down to binary eutectic T_e
        assert_falsifiable(
            lambda win_val: within(abs(win_val - true_path_win_exact), 1.0e-3),
            pw.path_primary_window_K,
            compute_liquidus_and_primary_phase(liq_bin, [sa, sb], {"A": x_a0, "B": 1.0 - x_a0}).primary_window_K,
            what="True crystallization-path cooling window down to binary eutectic vs fixed-X0 vertical difference",
        )

    def test_solid_solution_seltz_lens_and_lux_flood_basicity(self) -> None:
        # 1. Ideal binary solid-solution lens diagram: Seltz equation X_A exp(-dG_A/kT) + X_B exp(-dG_B/kT) = 1
        tm_a, dh_a = 1400.0, 0.35
        tm_b, dh_b = 1100.0, 0.28
        liq = CalphadLiquidModel(
            [
                LiquidEndmemberSpec("A", {"A": 1.0}, tm_a, dh_a, 0.0),
                LiquidEndmemberSpec("B", {"B": 1.0}, tm_b, dh_b, 0.0),
            ]
        )
        sub = SublatticePartitionSpec(
            name="AB_ss",
            site_multiplicity=1.0,
            species=("A", "B"),
            liquid_component_map={"A": "A", "B": "B"},
            site_energies_eV={"A": 0.0, "B": 0.0},
        )
        ss = SolidSolutionPhaseSpec("AB_solid_solution", sublattice=sub)
        x_a = 0.40
        res = solve_solid_solution_liquidus_and_solidus(liq, ss, {"A": x_a, "B": 1.0 - x_a}, t_min_K=900.0, t_max_K=1600.0)
        self.assertIsNotNone(res.liquidus_temperature_K)
        assert res.liquidus_temperature_K is not None and res.equilibrium_site_fractions is not None
        t_l = res.liquidus_temperature_K
        kbt = KB_EV_PER_K * t_l
        # analytic: Seltz ideal solid-solution liquidus & solidus identities y_i = X_i * exp(+dG_fus_i / kBT)
        ya_exact = x_a * math.exp(dh_a * (1.0 - t_l / tm_a) / kbt)
        yb_exact = (1.0 - x_a) * math.exp(dh_b * (1.0 - t_l / tm_b) / kbt)
        self.assertTrue(within(abs((ya_exact + yb_exact) - 1.0), 1.0e-9))
        self.assertTrue(within(abs(res.equilibrium_site_fractions["A"] - ya_exact), 1.0e-9))

        # 2. Composition-dependent Lux-Flood open reservoir: basic solvent raises effective mu_O(X, T)
        liq_lf = CalphadLiquidModel(
            endmembers=[
                LiquidEndmemberSpec("BasicFlux", {"F": 1.0}, 1100.0, 0.25, 0.0),
                LiquidEndmemberSpec("MO_l", {"M": 1.0, "O": 1.0}, 1900.0, 0.45, 0.0),
            ],
            open_reservoirs=[
                OpenReservoirSpec(
                    "O",
                    {"O": 1.0},
                    composition_chemical_potential_fn=lambda x_map, _tk: -0.60 + 0.50 * float(x_map["BasicFlux"]),
                )
            ],
        )
        s_mo = SolidPhaseSpec("MO_s", {"M": 1.0, "O": 1.0}, -0.10)
        s_mo2 = SolidPhaseSpec("MO2_s", {"M": 1.0, "O": 2.0}, -0.35)
        pt_basic = compute_liquidus_and_primary_phase(liq_lf, [s_mo, s_mo2], {"BasicFlux": 0.85, "MO_l": 0.15})
        pt_poor = compute_liquidus_and_primary_phase(liq_lf, [s_mo, s_mo2], {"BasicFlux": 0.10, "MO_l": 0.90})
        self.assertEqual(pt_basic.primary_phase, "MO2_s")
        self.assertEqual(pt_poor.primary_phase, "MO_s")


class TestPartitioningScheilAndEvaporation(unittest.TestCase):
    """Strong-attraction partitioning, non-circular inverse feed, RK4 Scheil, and evaporative yield."""

    def test_strong_attraction_and_miscibility_gap_partitioning_vs_grid_minimum(self) -> None:
        t_k = 1200.0
        kbt = KB_EV_PER_K * t_k
        liq = CalphadLiquidModel(
            [
                LiquidEndmemberSpec("A_l", {"A": 1.0}, 1500.0, 0.35, 0.0),
                LiquidEndmemberSpec("B_l", {"B": 1.0}, 1500.0, 0.35, 0.0),
            ]
        )
        melt = {"A_l": 0.48, "B_l": 0.52}
        mu_l = liq.chemical_potentials_eV(melt, t_k)

        # Test both strong attraction (omega = -0.80 eV ~ -7.7 kT, where Picard oscillates!)
        # and strong repulsion (omega = +0.35 eV > 2 kT, miscibility gap with 2 local minima!)
        for omega in (-0.80, +0.35):
            sub = SublatticePartitionSpec(
                name="AB",
                site_multiplicity=1.0,
                species=("A", "B"),
                liquid_component_map={"A": "A_l", "B": "B_l"},
                site_energies_eV={"A": 0.0, "B": 0.01},
                regular_interactions_eV={("A", "B"): omega},
            )
            res = solve_equilibrium_crystal_partitioning(liq, sub, melt, t_k)
            self.assertLess(res["equilibrium_residual_eV"], 1.0e-10)

            # Independent brute-force global minimum on dense 1D simplex grid
            ys = np.linspace(1.0e-8, 1.0 - 1.0e-8, 20001)
            f_grid = (
                ys * (0.0 - mu_l["A_l"])
                + (1.0 - ys) * (0.01 - mu_l["B_l"])
                + kbt * (ys * np.log(ys) + (1.0 - ys) * np.log(1.0 - ys))
                + omega * ys * (1.0 - ys)
            )
            ya_ref = float(ys[int(np.argmin(f_grid))])
            self.assertLess(abs(res["site_fractions"]["A"] - ya_ref), 1.0e-4)

    def test_inverse_feed_verified_against_independent_chemical_potential_balance(self) -> None:
        t_k = 1273.0
        kbt = KB_EV_PER_K * t_k
        liq = CalphadLiquidModel(
            endmembers=[
                LiquidEndmemberSpec("Flux", {"F": 1.0}, 1100.0, 0.25, 0.0),
                LiquidEndmemberSpec("A_liq", {"A": 1.0}, 1800.0, 0.50, 0.0),
                LiquidEndmemberSpec("B_liq", {"B": 1.0}, 1900.0, 0.55, 0.0),
                LiquidEndmemberSpec("C_liq", {"C": 1.0}, 2000.0, 0.60, 0.0),
            ],
            binary_terms=[
                RedlichKisterBinaryTerm("Flux", "A_liq", l0_eV=-0.35),
                RedlichKisterBinaryTerm("Flux", "B_liq", l0_eV=-0.10),
                RedlichKisterBinaryTerm("Flux", "C_liq", l0_eV=0.05),
            ],
        )
        sub = SublatticePartitionSpec(
            name="A_site",
            site_multiplicity=2.0,
            species=("A", "B", "C"),
            liquid_component_map={"A": "A_liq", "B": "B_liq", "C": "C_liq"},
            site_energies_eV={"A": 0.05, "B": 0.0, "C": -0.04},
            regular_interactions_eV={("A", "B"): -0.06},
        )
        y_target = {"A": 0.15, "B": 0.35, "C": 0.50}
        inv = solve_inverse_melt_feed_for_target_crystal(
            liq,
            sub,
            y_target,
            temperature_K=t_k,
            total_sublattice_solute_mole_fraction=0.12,
            fixed_other_melt_fractions={"Flux": 0.88},
        )
        # Non-circular check: directly verify equal exchange chemical potential mu_cryst(y_target) - mu_liq(X_solved) = const
        y_vec = np.array([y_target[sp] for sp in sub.species], dtype=np.float64)
        mu_ex_c = sub.excess_chemical_potentials_eV(y_vec)
        mu_liq = liq.chemical_potentials_eV(inv["melt_mole_fractions_dict"], t_k)
        lams = [
            sub.site_energies_eV[sp] + kbt * math.log(y_target[sp]) + float(mu_ex_c[i]) - mu_liq[sub.liquid_component_map[sp]]
            for i, sp in enumerate(sub.species)
        ]
        self.assertLess(max(lams) - min(lams), 1.0e-10)
        self.assertLess(inv["partition_coefficients"]["A"], inv["partition_coefficients"]["C"])

    def test_rk4_scheil_nondilute_terminal_and_evaporative_flux_mass_balance(self) -> None:
        # 1. Dilute Scheil power law + terminal f_s = 0.99 without Euler exhaustion failure
        t_iso = 1200.0
        kbt = KB_EV_PER_K * t_iso
        k_ratio = 0.40
        dg_b = -kbt * math.log(k_ratio)
        liq = CalphadLiquidModel(
            [
                LiquidEndmemberSpec("A_l", {"A": 1.0}, t_iso, 0.30, 0.0),
                LiquidEndmemberSpec("B_l", {"B": 1.0}, t_iso, 0.30, 0.0),
            ]
        )
        sub = SublatticePartitionSpec(
            name="site",
            site_multiplicity=1.0,
            species=("A", "B"),
            liquid_component_map={"A": "A_l", "B": "B_l"},
            site_energies_eV={"A": 0.0, "B": dg_b},
        )
        xb0 = 1.0e-4
        res = simulate_scheil_gulliver_crystallization(
            liq,
            sub,
            initial_melt_moles={"A_l": 1.0 - xb0, "B_l": xb0},
            temperatures_K=[t_iso, t_iso],
            crystallized_formula_units_schedule=[0.0, 0.50],
            n_substeps=8,
        )
        yb_exact = k_ratio * xb0 * ((1.0 - 0.50) ** (k_ratio - 1.0))
        self.assertLess(abs(res.steps[-1].instantaneous_site_fractions["B"] - yb_exact) / yb_exact, 5.0e-4)

        # Non-dilute terminal solidification to f_s = 0.99 must succeed accurately without spurious exhaustion error
        res_term = simulate_scheil_gulliver_crystallization(
            liq,
            sub,
            initial_melt_moles={"A_l": 0.70, "B_l": 0.30},
            temperatures_K=[t_iso, t_iso],
            crystallized_formula_units_schedule=[0.0, 0.99],
            n_substeps=8,
        )
        self.assertAlmostEqual(res_term.steps[-1].solid_fraction_of_solute, 0.99, places=6)

        # 2. Self-consistent isothermal evaporation + cooling vs exact Schroeder-van Laar mass balance
        tm_a, dh_a = 1500.0, 0.40
        liq_ev = CalphadLiquidModel(
            [
                LiquidEndmemberSpec("Solv", {"S": 1.0}, 1000.0, 0.25, 0.0),
                LiquidEndmemberSpec("A_l", {"A": 1.0}, tm_a, dh_a, 0.0),
            ]
        )
        sol_a = SolidPhaseSpec("A_s", {"A": 1.0}, 0.0)
        t_hold = 1300.0
        t_end = 1150.0
        # Start undersaturated: 10 mol Solv, 2 mol A (X_A = 0.1667 < X_eq(1300K) ~ 0.621)
        # Evaporate Solv 10 -> 1.0 mol at 1300 K (crosses saturation!), then cool 1300 -> 1150 K
        traj = simulate_flux_evaporation_and_cooling(
            liq_ev,
            sol_a,
            initial_melt_moles={"Solv": 10.0, "A_l": 2.0},
            temperatures_K=[t_hold, t_hold, t_end],
            evaporated_solvent_moles_schedule={"Solv": [0.0, 9.0, 9.0]},
            n_substeps=6,
        )
        # analytic: exact closed-form Schroeder-van Laar crystallized yield n_cryst = n_A0 - n_Solv * X_eq / (1 - X_eq)
        x_eq_hold = math.exp(-(dh_a / KB_EV_PER_K) * (1.0 / t_hold - 1.0 / tm_a))
        x_eq_end = math.exp(-(dh_a / KB_EV_PER_K) * (1.0 / t_end - 1.0 / tm_a))
        cryst_hold_exact = 2.0 - 1.0 * x_eq_hold / (1.0 - x_eq_hold)
        cryst_end_exact = 2.0 - 1.0 * x_eq_end / (1.0 - x_eq_end)
        self.assertEqual(traj.nucleation_onset_step_index, 1)
        self.assertLess(abs(traj.steps[1].cumulative_crystallized_fu - cryst_hold_exact), 1.0e-5)
        self.assertLess(abs(traj.total_crystallized_fu - cryst_end_exact), 1.0e-5)


class TestMarkovWulffAndValidation(unittest.TestCase):
    """Asymmetric Markov renewal domain length, Wulff/2D nucleation, and strict input validation."""

    def test_asymmetric_3block_markov_vs_linear_solve_and_monte_carlo(self) -> None:
        model = LayerStackingMarkovModel(
            block_names=("A", "B", "C"),
            block_thickness_angstrom={"A": 5.0, "B": 9.5, "C": 13.0},
            block_free_energies_eV={"A": 0.0, "B": 0.06, "C": 0.14},
            interface_energies_eV={
                ("A", "A"): 0.02,
                ("B", "B"): 0.0,
                ("C", "C"): 0.04,
                ("A", "B"): -0.055,
                ("B", "A"): -0.075,  # non-symmetric transfer matrix!
                ("A", "C"): -0.01,
                ("B", "C"): -0.02,
            },
        )
        rep = evaluate_stacking_intergrowth_markov(model, 1200.0, coherent_patch_cells=2.0, target_alternating_pair=("A", "B"))
        self.assertTrue(within(rep.raw_row_sum_max_error, 1.0e-14))

        # Independent stationary check: pi @ P == pi
        pi_vec = np.array([rep.stationary_block_fractions[b] for b in ("A", "B", "C")])
        self.assertLess(float(np.max(np.abs(pi_vec @ rep.transition_probabilities - pi_vec))), 1.0e-13)

        # Direct Monte Carlo check of maximal fault-free alternating (A, B) domain thickness
        rng = np.random.default_rng(12345)
        p_mat = rep.transition_probabilities
        d_arr = np.array([5.0, 9.5, 13.0])
        s = 0
        cur_len = d_arr[0]
        doms = []
        for _ in range(120000):
            nxt = int(rng.choice(3, p=p_mat[s]))
            if (s == 0 and nxt == 1) or (s == 1 and nxt == 0):
                cur_len += d_arr[nxt]
            else:
                if s in (0, 1):
                    doms.append(cur_len)
                cur_len = d_arr[nxt] if nxt in (0, 1) else 0.0
            s = nxt
        arr = np.array(doms)
        mc_mean = float(arr.mean())
        mc_sem = float(arr.std(ddof=1) / math.sqrt(arr.size))
        # Old geometric-mean formula was biased on asymmetric chains; Renewal-Reward matches MC within 3.5 sigma
        old_geom_domain = 0.5 * (5.0 + 9.5) / (1.0 - math.sqrt(float(p_mat[0, 1] * p_mat[1, 0])))
        assert_falsifiable(
            lambda l_val: within(abs(l_val - mc_mean) / mc_sem, 3.5),
            rep.mean_coherent_domain_angstrom,
            old_geom_domain,
            what="Asymmetric 3-state Markov Renewal-Reward mean domain length vs Monte Carlo",
        )

    def test_wulff_identities_and_strict_input_validation(self) -> None:
        gb, gl, h_s, a_fu, dmu = 0.025, 0.075, 16.7, 14.7, 0.12
        rep = evaluate_wulff_plate_and_2d_nucleation(
            gamma_basal_eV_per_angstrom2=gb,
            gamma_lateral_eV_per_angstrom2=gl,
            step_height_angstrom=h_s,
            area_per_fu_angstrom2=a_fu,
            supersaturation_eV_per_fu=dmu,
            temperature_K=1250.0,
        )
        self.assertTrue(within(abs(rep.equilibrium_plate_aspect_ratio - 3.0), 1.0e-14))
        dg_identity = math.pi * rep.critical_2d_radius_angstrom * h_s * gl
        self.assertTrue(within(abs(rep.critical_2d_nucleation_barrier_eV - dg_identity) / dg_identity, 1.0e-13))

        # Input validation guards: NaN, unknown keys, redundant redox endmembers
        with self.assertRaises(ValueError):
            LiquidEndmemberSpec("A", {"A": 1.0}, 1200.0, 0.3, delta_cp_eV_per_fu_K=float("nan"))
        with self.assertRaises(ValueError):
            SolidPhaseSpec("A_s", {"A": 1.0}, energy_eV_per_fu=float("nan"))
        liq = CalphadLiquidModel([LiquidEndmemberSpec("A", {"A": 1.0}, 1200.0, 0.3, 0.0)])
        with self.assertRaises(ValueError):
            liq.normalize_fractions({"A": 0.9, "Typo": 0.1})
        liq_red = CalphadLiquidModel(
            [
                LiquidEndmemberSpec("FeO", {"Fe": 1.0, "O": 1.0}, 1650.0, 0.32, 0.0),
                LiquidEndmemberSpec("Fe2O3", {"Fe": 2.0, "O": 3.0}, 1838.0, 0.60, 0.0),
            ],
            open_reservoirs=[OpenReservoirSpec("O", {"O": 1.0}, 0.0)],
        )
        with self.assertRaises(ValueError):
            liq_red.project_phase_stoichiometry({"Fe": 3.0, "O": 4.0})

    def test_po2_crossover_scan_primary_field_map_and_audit_guards(self) -> None:
        # Restored from pre-5ffb9e7 (CD-5): open-reservoir pO2 peritectic crossover scan & 2D primary-phase field map
        liq = CalphadLiquidModel(
            [
                LiquidEndmemberSpec("Flux", {"F": 1.0}, 900.0, 0.25, 0.0),
                LiquidEndmemberSpec("AO", {"A": 1.0, "O": 1.0}, 1700.0, 0.45, -2.0),
            ],
            open_reservoirs=[OpenReservoirSpec("O", {"O": 1.0}, 0.0)],
        )
        s_red = SolidPhaseSpec("AO_s", {"A": 1.0, "O": 1.0}, energy_eV_per_fu=-2.0)
        s_ox = SolidPhaseSpec("AO2_s", {"A": 1.0, "O": 2.0}, energy_eV_per_fu=-2.4)
        # Crossover where mu_O = E(AO2) - E(AO) = -0.40 eV (analytic)
        mus = [-0.80, -0.60, -0.45, -0.35, -0.20, 0.0]
        scan = scan_peritectic_liquidus_by_control(
            liq,
            [s_red, s_ox],
            "AO2_s",
            [{"Flux": 0.5, "AO": 0.5}],
            mus,
            lambda mu_val, _T: {"O": float(mu_val)},
            t_min_K=600.0,
            t_max_K=1800.0,
        )
        self.assertEqual(scan[0].max_primary_window_K, 0.0)
        self.assertGreater(scan[-1].max_primary_window_K, 0.0)
        # 2D primary crystallization field map
        fmap = map_primary_crystallization_field(
            liq,
            [s_red, s_ox],
            [{"Flux": 0.6, "AO": 0.4}, {"Flux": 0.3, "AO": 0.7}],
            target_phase="AO_s",
            open_potential_fn=lambda _T: {"O": -0.60},
            t_min_K=600.0,
            t_max_K=1800.0,
        )
        self.assertEqual(len(fmap.points), 2)
        self.assertTrue(all(pt.primary_phase == "AO_s" for pt in fmap.points))

        # Unknown open-reservoir override key must be rejected (MG-4)
        with self.assertRaises(ValueError):
            compute_liquidus_and_primary_phase(
                liq, [s_red], {"Flux": 0.5, "AO": 0.5}, open_potential_fn=lambda _T: {"N2": -0.5}
            )

        # Asymmetric strong-attraction partitioning (0.46/0.54, omega = -0.75 eV) vs exact 1D KKT root (CD-2)
        t_k = 1150.0
        kbt = KB_EV_PER_K * t_k
        liq_ab = CalphadLiquidModel(
            [
                LiquidEndmemberSpec("A", {"A": 1.0}, 1500.0, 0.35, 0.0),
                LiquidEndmemberSpec("B", {"B": 1.0}, 1500.0, 0.35, 0.0),
            ]
        )
        sub_ab = SublatticePartitionSpec(
            "AB", 1.0, ("A", "B"), {"A": "A", "B": "B"}, {"A": 0.0, "B": 0.0}, {("A", "B"): -0.75}
        )
        part = solve_equilibrium_crystal_partitioning(liq_ab, sub_ab, {"A": 0.46, "B": 0.54}, t_k)
        dmu = kbt * math.log(0.46 / 0.54)
        lo, hi = 1.0e-12, 1.0 - 1.0e-12
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if kbt * math.log(mid / (1.0 - mid)) - 0.75 * (1.0 - 2.0 * mid) - dmu < 0.0:
                lo = mid
            else:
                hi = mid
        y_exact = 0.5 * (lo + hi)
        assert_falsifiable(
            lambda y_val: within(abs(y_val - y_exact), 1.0e-9),
            part["site_fractions"]["A"],
            0.50,
            what="Asymmetric strong-attraction sublattice partitioning vs exact KKT root",
        )

    def test_audit_regressions_m6_to_m9(self) -> None:
        """Regressions for M6 (Scheil combined sinks), M7 (liquidus tie), M8 (micro-mol scale & is_saturated), M9 (rare Markov layers)."""
        # M6: combined companion + evaporation sinks and evaporation-only solid_fraction_of_solute
        liq_ab = CalphadLiquidModel(
            [
                LiquidEndmemberSpec("A", {"A": 1.0}, 1500.0, 0.35, 0.0),
                LiquidEndmemberSpec("B", {"B": 1.0}, 1500.0, 0.35, 0.0),
            ]
        )
        sub_ab = SublatticePartitionSpec(
            "AB", 1.0, ("A", "B"), {"A": "A", "B": "B"}, {"A": 0.0, "B": 0.0}
        )
        # Combined companion + evaporation exceeding available B must raise ValueError
        with self.assertRaises(ValueError):
            simulate_scheil_gulliver_crystallization(
                liq_ab,
                sub_ab,
                {"A": 0.5, "B": 0.5},
                [1400.0, 1300.0],
                [0.0, 0.3],
                companion_liquid_consumption_per_fu={"B": 1.0},
                evaporated_solvent_moles_schedule={"B": [0.0, 0.25]},
            )
        # Pure evaporation with zero crystallization must report solid_fraction_of_solute == 0.0
        ev_only = simulate_scheil_gulliver_crystallization(
            liq_ab,
            sub_ab,
            {"A": 0.5, "B": 0.5},
            [1400.0, 1300.0],
            [0.0, 0.0],
            evaporated_solvent_moles_schedule={"B": [0.0, 0.2]},
        )
        self.assertTrue(within(abs(ev_only.steps[-1].solid_fraction_of_solute), 1.0e-12))

        # M7: exact liquidus tie between two competing phases gives primary_window_K == 0 and no primary window
        s1 = SolidPhaseSpec("P1", {"A": 1.0}, energy_eV_per_fu=0.0)
        s2 = SolidPhaseSpec("P2", {"B": 1.0}, energy_eV_per_fu=0.0)
        pt_tie = compute_liquidus_and_primary_phase(liq_ab, [s1, s2], {"A": 0.5, "B": 0.5}, t_min_K=500.0, t_max_K=2000.0)
        self.assertEqual(pt_tie.co_saturated_phases, ("P1", "P2"))
        self.assertTrue(within(abs(pt_tie.primary_window_K), 1.0e-12))
        scan_tie = scan_peritectic_liquidus_by_control(
            liq_ab, [s1, s2], "P1", [{"A": 0.5, "B": 0.5}], [0.0], lambda _c, _t: {}, t_min_K=500.0, t_max_K=2000.0
        )
        self.assertFalse(scan_tie[0].has_primary_liquidus_window)

        # M8: micro-mole scale invariance in simulate_flux_evaporation_and_cooling + stationary is_saturated
        t_liq_a = solve_phase_liquidus_temperature(liq_ab, s1, {"A": 0.5, "B": 0.5}, t_min_K=500.0, t_max_K=2000.0)
        assert t_liq_a is not None
        tr_stat = simulate_flux_evaporation_and_cooling(liq_ab, s1, {"A": 0.5, "B": 0.5}, [t_liq_a, t_liq_a])
        self.assertTrue(all(st.is_saturated for st in tr_stat.steps))
        tr_macro = simulate_flux_evaporation_and_cooling(liq_ab, s1, {"A": 0.5, "B": 0.5}, [t_liq_a, t_liq_a - 150.0])
        scale = 1.0e-9
        tr_micro = simulate_flux_evaporation_and_cooling(
            liq_ab, s1, {"A": 0.5 * scale, "B": 0.5 * scale}, [t_liq_a, t_liq_a - 150.0]
        )
        assert_falsifiable(
            lambda ratio: within(abs(ratio - 1.0), 1.0e-6),
            (tr_micro.total_crystallized_fu / scale) / tr_macro.total_crystallized_fu,
            0.0,
            what="Flux crystallization scale invariance down to nanomole batch",
        )

        # M9: rare alternating layers in 3-block Markov model must not divide by clamped floor
        mk = LayerStackingMarkovModel(
            block_names=("A", "B", "C"),
            block_thickness_angstrom={"A": 5.0, "B": 5.0, "C": 5.0},
            block_free_energies_eV={"A": 2.0, "B": 2.0, "C": 0.0},
            interface_energies_eV={("A", "B"): 0.0, ("B", "A"): 0.0},
        )
        rep_mk = evaluate_stacking_intergrowth_markov(mk, temperature_K=300.0, target_alternating_pair=("A", "B"))
        self.assertTrue(within(abs(rep_mk.mean_coherent_domain_angstrom - 5.0), 1.0e-6))


if __name__ == "__main__":
    unittest.main()
