# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Analytic verification suite for `equipoise.melt_growth`:
  1. Subregular Redlich-Kister Gibbs-Duhem identity, Schroeder-van Laar ideal eutectic,
     and open-reservoir decarbonation / redox peritectic crossover.
  2. Multi-species crystal-melt partitioning, exact inverse flux-feed roundtrip, and
     analytical binary Scheil-Gulliver power-law solidification curve.
  3. Exact 1D Ising transfer-matrix layer-stacking alternating fidelity and Wulff / 2D
     pillbox step-nucleation energetics.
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
    SublatticePartitionSpec,
    compute_liquidus_and_primary_phase,
    evaluate_stacking_intergrowth_markov,
    evaluate_wulff_plate_and_2d_nucleation,
    map_primary_crystallization_field,
    scan_peritectic_liquidus_by_control,
    simulate_scheil_gulliver_crystallization,
    solve_equilibrium_crystal_partitioning,
    solve_inverse_melt_feed_for_target_crystal,
)
from equipoise.verification import assert_falsifiable, within


class TestCalphadLiquidAndPeritectic(unittest.TestCase):
    """Exact Gibbs-Duhem, Schroeder-van Laar eutectic, and open-reservoir peritectic checks."""

    def test_gibbs_duhem_and_schroeder_van_laar_liquidus(self) -> None:
        tm_a, dh_a = 1200.0, 0.36
        tm_b, dh_b = 1500.0, 0.45
        em_a = LiquidEndmemberSpec("A", {"A": 1.0}, tm_a, dh_a, reference_solid_energy_eV_per_fu=-2.0)
        em_b = LiquidEndmemberSpec("B", {"B": 1.0}, tm_b, dh_b, reference_solid_energy_eV_per_fu=-3.5)

        # 1. Subregular ternary Gibbs-Duhem identity sum_m X_m mu_m == G_liq
        em_c = LiquidEndmemberSpec("C", {"C": 1.0}, 1000.0, 0.25, reference_solid_energy_eV_per_fu=-1.2)
        rk_liq = CalphadLiquidModel(
            [em_a, em_b, em_c],
            binary_terms=[
                RedlichKisterBinaryTerm("A", "B", l0_eV=-0.32, l1_eV=0.14, dl0_dT_eV_per_K=1.0e-4),
                RedlichKisterBinaryTerm("B", "C", l0_eV=0.18, l1_eV=-0.07),
                RedlichKisterBinaryTerm("A", "C", l0_eV=-0.11, l1_eV=0.05),
            ],
        )
        x_test = {"A": 0.25, "B": 0.45, "C": 0.30}
        t_test = 1150.0
        g_tot = rk_liq.gibbs_eV_per_mol(x_test, t_test)
        mu_map = rk_liq.chemical_potentials_eV(x_test, t_test, min_clip=0.0)
        gd_sum = sum(x_test[k] * mu_map[k] for k in x_test)
        # analytic: Euler homogeneous Gibbs-Duhem identity sum_m X_m mu_m == G_liq
        assert_falsifiable(
            lambda val: within(abs(val - g_tot), 1.0e-13),
            gd_sum,
            gd_sum + 1.0e-3,
            what="Ternary subregular Redlich-Kister Gibbs-Duhem identity",
        )

        # 2. Ideal binary Schroeder-van Laar liquidus: ln(X_A) = -(dH_A / k_B) * (1/T_liq - 1/T_mA)
        ideal_liq = CalphadLiquidModel([em_a, em_b])
        sol_a = SolidPhaseSpec("A_s", {"A": 1.0}, energy_eV_per_fu=-2.0)
        sol_b = SolidPhaseSpec("B_s", {"B": 1.0}, energy_eV_per_fu=-3.5)
        x_a = 0.85
        # analytic: 1 / T_liq = 1 / T_mA - (k_B / dH_A) * ln(X_A)
        t_liq_exact = 1.0 / ((1.0 / tm_a) - (KB_EV_PER_K / dh_a) * math.log(x_a))
        res_pt = compute_liquidus_and_primary_phase(
            ideal_liq,
            [sol_a, sol_b],
            {"A": x_a, "B": 1.0 - x_a},
            t_min_K=600.0,
            t_max_K=1800.0,
        )
        self.assertEqual(res_pt.primary_phase, "A_s")
        # analytic: Schroeder-van Laar ideal liquidus formula
        assert_falsifiable(
            lambda t_val: within(abs(t_val - t_liq_exact), 1.0e-6),
            float(res_pt.liquidus_temperature_K),
            float(res_pt.liquidus_temperature_K) + 5.0,
            what="Schroeder-van Laar binary liquidus temperature",
        )

    def test_open_reservoir_decarbonation_and_peritectic_scan(self) -> None:
        # Carbonate flux K2CO3 + MO + O2(g) <-> M2O3_target + CO2(g)
        liq = CalphadLiquidModel(
            endmembers=[
                LiquidEndmemberSpec("K2CO3", {"K": 2.0, "C": 1.0, "O": 3.0}, 1164.0, 0.286, 0.0),
                LiquidEndmemberSpec("MCO3", {"M": 1.0, "C": 1.0, "O": 3.0}, 1600.0, 0.40, 0.0),
            ],
            open_reservoirs=[
                OpenReservoirSpec("CO2", {"C": 1.0, "O": 2.0}, chemical_potential_eV=0.0),
                OpenReservoirSpec("O", {"O": 1.0}, chemical_potential_eV=-0.5),
            ],
        )
        sol_low = SolidPhaseSpec("MO", {"M": 1.0, "O": 1.0}, energy_eV_per_fu=-0.12)
        # Oxidized phase MO2 gains 1 extra O from the open reservoir
        sol_high = SolidPhaseSpec("MO2", {"M": 1.0, "O": 2.0}, energy_eV_per_fu=-0.52, is_target=True)
        sol_flux = SolidPhaseSpec("K2CO3_s", {"K": 2.0, "C": 1.0, "O": 3.0}, energy_eV_per_fu=0.0)

        melts = [{"K2CO3": 0.85, "MCO3": 0.15}, {"K2CO3": 0.80, "MCO3": 0.20}]
        # Scan mu_O from reducing (-0.80 eV) to oxidizing (-0.10 eV)
        scan = scan_peritectic_liquidus_by_control(
            liq,
            [sol_low, sol_high, sol_flux],
            target_phase="MO2",
            melt_path_compositions=melts,
            control_values=(-0.80, -0.10),
            open_potential_for_control_fn=lambda mu_o, _tk: {"O": mu_o, "CO2": 0.0},
            t_min_K=900.0,
            t_max_K=1700.0,
        )
        # Reducing condition blocks MO2 in favor of MO; oxidizing condition stabilizes MO2 as primary phase
        self.assertFalse(scan[0].has_primary_liquidus_window)
        self.assertEqual(scan[0].limiting_competitor, "MO")
        self.assertTrue(scan[1].has_primary_liquidus_window)
        self.assertGreater(float(scan[1].max_primary_window_K), 20.0)

        fmap = map_primary_crystallization_field(
            liq,
            [sol_low, sol_high, sol_flux],
            melts,
            target_phase="MO2",
            t_min_K=900.0,
            t_max_K=1700.0,
            open_potential_fn=lambda _tk: {"O": -0.10, "CO2": 0.0},
        )
        # analytic: both melt compositions lie in the MO2 primary crystallization field at mu_O=-0.10 eV
        self.assertTrue(within(abs(fmap.target_primary_fraction - 1.0), 1.0e-12))


class TestPartitioningInverseFeedAndScheil(unittest.TestCase):
    """Exact inverse melt feed roundtrip and classic analytical Scheil power-law checks."""

    def test_inverse_feed_roundtrip_on_multispecies_sublattice(self) -> None:
        liq = CalphadLiquidModel(
            endmembers=[
                LiquidEndmemberSpec("Flux", {"F": 1.0}, 1100.0, 0.25, 0.0),
                LiquidEndmemberSpec("A_liq", {"A": 1.0}, 1800.0, 0.50, 0.0),
                LiquidEndmemberSpec("B_liq", {"B": 1.0}, 1900.0, 0.55, 0.0),
                LiquidEndmemberSpec("C_liq", {"C": 1.0}, 2000.0, 0.60, 0.0),
            ],
            binary_terms=[
                # A is strongly solvated in Flux (negative L0 => lower activity => needs buffer enrichment)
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
            temperature_K=1273.0,
            total_sublattice_solute_mole_fraction=0.12,
            fixed_other_melt_fractions={"Flux": 0.88},
        )
        # analytic: roundtrip forward solve at solved melt feed must recover target_site_fractions
        fwd = solve_equilibrium_crystal_partitioning(
            liq,
            sub,
            inv["melt_mole_fractions_dict"],
            temperature_K=1273.0,
        )
        for sp, y_exp in y_target.items():
            assert_falsifiable(
                lambda y_val, _ye=y_exp: within(abs(y_val - _ye), 1.0e-10),
                fwd["site_fractions"][sp],
                fwd["site_fractions"][sp] + 0.02,
                what=f"Inverse flux feed roundtrip for species {sp}",
            )
        # Because A is strongly complexed in Flux (L0 = -0.35 eV), its partition coefficient k_A < k_C
        self.assertLess(fwd["partition_coefficients"]["A"], fwd["partition_coefficients"]["C"])

    def test_dilute_scheil_matches_analytic_power_law(self) -> None:
        # Ideal binary A-B melt & ideal binary crystal at fixed T so k_B/k_A = exp(-Delta g / k_B T) is constant.
        # In the dilute B limit (X_B0 << 1), dy_B / df_s follows the exact Scheil power law:
        #   X_B(f_s) = X_B0 * (1 - f_s)^(k - 1),   y_B(f_s) = k * X_B0 * (1 - f_s)^(k - 1).
        t_iso = 1200.0
        kbt = KB_EV_PER_K * t_iso
        k_ratio = 0.40  # partition coefficient k < 1 => solute B enriches in remaining melt
        dg_b = -kbt * math.log(k_ratio)

        liq = CalphadLiquidModel(
            endmembers=[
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
        n_steps = 40
        f_grid = np.linspace(0.0, 0.50, n_steps)
        t_grid = np.full(n_steps, t_iso, dtype=np.float64)
        res = simulate_scheil_gulliver_crystallization(
            liq,
            sub,
            initial_melt_moles={"A_l": 1.0 - xb0, "B_l": xb0},
            temperatures_K=t_grid,
            crystallized_formula_units_schedule=f_grid,
            n_substeps=16,
        )
        f_end = res.steps[-1].solid_fraction_of_solute
        yb_num = res.steps[-1].instantaneous_site_fractions["B"]
        # analytic: classic Scheil equation y_B(f_s) = k * X_B0 * (1 - f_s)^(k - 1) + O(X_B0^2)
        yb_exact = k_ratio * xb0 * ((1.0 - f_end) ** (k_ratio - 1.0))
        rel_err = abs(yb_num - yb_exact) / yb_exact
        assert_falsifiable(
            lambda r_e: within(r_e, 1.0e-3),
            rel_err,
            0.25,
            what="Dilute Scheil-Gulliver analytic power-law agreement",
        )


class TestLayerStackingMarkovAndWulff(unittest.TestCase):
    """Exact 1D Ising stacking transfer matrix and Wulff / 2D terrace nucleation checks."""

    def test_symmetric_binary_ising_stacking_exact_transition_probability(self) -> None:
        # Symmetric 2-block model ("SL", "BL") with g_SL = g_BL = 0, J_same = 0, J_alt = -J0 (< 0 favors SL|BL)
        j0 = -0.075  # -75 meV per cell interface
        model = LayerStackingMarkovModel(
            block_names=("SL", "BL"),
            block_thickness_angstrom={"SL": 6.3, "BL": 10.4},
            block_free_energies_eV={"SL": 0.0, "BL": 0.0},
            interface_energies_eV={("SL", "SL"): 0.0, ("BL", "BL"): 0.0, ("SL", "BL"): j0},
        )
        t_k = 1200.0
        n_patch = 4.0
        rep = evaluate_stacking_intergrowth_markov(model, t_k, coherent_patch_cells=n_patch)

        # analytic: raw Perron-Frobenius transition matrix must be row-stochastic before any clipping
        self.assertTrue(within(rep.raw_row_sum_max_error, 1.0e-14))
        # analytic: for symmetric 2x2 transfer matrix [[1, exp(-beta*N*J0)], [exp(-beta*N*J0), 1]],
        #           P(BL | SL) = exp(-beta*N*J0) / (1 + exp(-beta*N*J0)) = 1 / (1 + exp(beta*N*J0))
        beta = 1.0 / (KB_EV_PER_K * t_k)
        p_alt_exact = 1.0 / (1.0 + math.exp(beta * n_patch * j0))
        assert_falsifiable(
            lambda val: within(abs(val - p_alt_exact), 1.0e-13),
            rep.alternating_order_fidelity,
            rep.alternating_order_fidelity - 0.10,
            what="1D Ising transfer-matrix alternating stacking fidelity",
        )

    def test_wulff_aspect_ratio_and_2d_nucleation_identities(self) -> None:
        gb = 0.025  # eV / A^2
        gl = 0.075  # eV / A^2  => equilibrium aspect ratio = 3.0
        h_s = 16.7
        a_fu = 14.7
        dmu = 0.12
        rep = evaluate_wulff_plate_and_2d_nucleation(
            gamma_basal_eV_per_angstrom2=gb,
            gamma_lateral_eV_per_angstrom2=gl,
            step_height_angstrom=h_s,
            area_per_fu_angstrom2=a_fu,
            supersaturation_eV_per_fu=dmu,
            temperature_K=1250.0,
        )
        # analytic: Wulff theorem L_inplane / L_c = gamma_lateral / gamma_basal = 3.0
        self.assertTrue(within(abs(rep.equilibrium_plate_aspect_ratio - 3.0), 1.0e-14))
        # analytic: 2D stationary condition d(Delta G_2D)/dr|_{r_c} == 0 => Delta G_2D^* = pi * r_c * h * gamma_lat
        dg_identity = math.pi * rep.critical_2d_radius_angstrom * h_s * gl
        assert_falsifiable(
            lambda val: within(abs(val - dg_identity) / dg_identity, 1.0e-13),
            rep.critical_2d_nucleation_barrier_eV,
            rep.critical_2d_nucleation_barrier_eV * 1.1,
            what="2D pillbox critical barrier identity pi * r_c * h * gamma_lateral",
        )


if __name__ == "__main__":
    unittest.main()
