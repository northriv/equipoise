# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Verification tests for:
  1. Exact conserved-symmetry sector decomposition (`SectorDecomposition`, `InterSectorOperator`,
     `SectorResolvedThermalSolver`) on `U(1)_{S^z}` XXZ / Spin-1 chains and `Z_2` Kitaev honeycomb
     flux sectors (cross-checked against exact Majorana flux-quench dynamics & full `2^P` / `3^L` ED).
  2. Single-ion multi-level CEF Lehmann dynamical & Schottky thermal response.
  3. Non-conserved multi-level CEF + exchange lattices (`LocalMultipletExpansion`, `[H, P_n] != 0`),
     dual `CEFCutoffAudit` (`Delta_CEF / k_B T` and `||H_ex|| / Delta_CEF`), Stage 5 pipeline
     integration (`Knight shift K(T)`, `NMR 1/T_1(T)`, `ESR`, `M(H)`, `C(T)`), and strict prevention
     of `chi_VV` double-counting across `d_keep = 2 .. D_ion`.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise.multiplet_lattice import (
    LocalMultipletExpansion,
    audit_cef_projection_cutoff,
    single_ion_cef_lehmann_response,
)
from equipoise.resonance import knight_shift_from_susceptibility
from equipoise.sectors import (
    InterSectorOperator,
    SectorConservationError,
    SectorDecomposition,
    SectorResolvedThermalSolver,
    compare_kitaev_flux_sectors_with_majorana_reference,
)
from equipoise.single_ion import ProjectionRefusalError
from equipoise.units import R_GAS_J_PER_MOL_K


class TestSectorsAndCEFMultiplets(unittest.TestCase):
    def test_u1_xxz_and_spin1_sectors_tilted_g_dynamics_and_conservation_refusal(self) -> None:
        # Condition A: broken U(1)_Sz symmetries must be deterministically refused
        with self.assertRaises(SectorConservationError):
            SectorDecomposition.from_u1_sz(
                eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, Jx=1.0, Jy=0.65, Jz=1.2)
            )
        with self.assertRaises(SectorConservationError):
            SectorDecomposition.from_u1_sz(
                eq.SpinModelSpec(
                    family="heisenberg_xyz_chain", n_sites=4, Jx=1.0, Jy=1.0, Jz=1.0, Dm=(0.2, 0.0, 0.0)
                )
            )
        with self.assertRaises(SectorConservationError):
            SectorDecomposition.from_u1_sz(
                eq.SpinModelSpec(family="spin1_haldane_chain", n_sites=4, J=1.0, D=0.5, hx=0.15)
            )

        # Tilted, off-diagonal CEF g-tensor mixing Delta(S^z) = 0 and +-1 transitions
        g_tilt = np.array(
            [[2.15, 0.32, -0.41], [0.32, 1.78, 0.24], [-0.41, 0.24, 2.55]],
            dtype=np.float64,
        )
        vv_ext = np.diag([1.2e-4, 1.5e-4, 0.9e-4])
        temps = [2.5, 9.0, 35.0]

        # 1) Spin-1/2 XXZ periodic ring (L = 6, dim = 64 across 7 U(1) sectors)
        sp_xxz = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=6,
            boundary="periodic",
            Jx=1.0,
            Jy=1.0,
            Jz=1.55,
            hz=0.25,
            metadata={"operator_dictionary": {"g_tensor": g_tilt, "van_vleck_chi_emu_per_mol": vv_ext}},
        )
        dec = SectorDecomposition.from_u1_sz(sp_xxz)
        self.assertTrue(dec.dimension_sum_verified)
        self.assertEqual(dec.total_hilbert_dim, 64)
        self.assertEqual(dec.num_sectors, 7)
        self.assertLessEqual(dec.commutator_leakage_norm, 1.0e-13)

        # Selection-rule check (Condition C): S_q^- has strictly L = 6 blocks (m -> m - 2)
        op_sm = InterSectorOperator.u1_spin_lowering_q(dec, q_vector=math.pi)
        self.assertEqual(len(op_sm.blocks), 6)

        res_ex = SectorResolvedThermalSolver(dec).solve(
            temps,
            method="exact_sector_lehmann",
            probe_operator_b=op_sm,
            eta_broadening_meV=0.18,
        )
        self.assertTrue(res_ex.is_exact)
        self.assertTrue(res_ex.van_vleck_included)
        # Verify exact chi_spin + chi_vv separation (zero chi_VV double-counting!)
        np.testing.assert_allclose(
            res_ex.chi_spin_tensor_emu_per_mol + res_ex.chi_vv_tensor_emu_per_mol,
            res_ex.chi_kubo_tensor_emu_per_mol,
            atol=1.0e-15,
        )

        ref_ft = eq.run_ftlm_thermodynamics(sp_xxz, temps, method="exact_full", exact_dim_threshold=4096)
        np.testing.assert_allclose(
            res_ex.internal_energy_per_site_meV, ref_ft.internal_energy_per_site_meV, atol=1.0e-13
        )
        np.testing.assert_allclose(
            res_ex.specific_heat_J_per_mol_K, ref_ft.specific_heat_J_per_mol_K, atol=1.0e-12
        )
        np.testing.assert_allclose(
            res_ex.entropy_J_per_mol_K, ref_ft.entropy_J_per_mol_K, atol=1.0e-12
        )
        np.testing.assert_allclose(
            res_ex.chi_kubo_tensor_emu_per_mol, ref_ft.chi_kubo_tensor_emu_per_mol, atol=1.0e-13
        )
        self.assertLess(res_ex.zeroth_moment_sum_rule_rel_error, 1.0e-12)
        # Pole-level KMS is an identity of Hermitian dB + Boltzmann weights (self-consistency guard, not a test
        # of the spectrum); the independent checks above are the comparisons against the dense reference.
        self.assertLess(res_ex.kms_detailed_balance_rel_error, 1.0e-12)

        # Stochastic two-sector FTLM on L = 8 XXZ: must report is_exact == False + Jackknife & Krylov audits
        sp8 = eq.SpinModelSpec(
            family="heisenberg_xyz_chain", n_sites=8, boundary="periodic", Jx=1.0, Jy=1.0, Jz=1.35
        )
        dec8 = SectorDecomposition.from_u1_sz(sp8, g_tensor=g_tilt)
        r8_ex = SectorResolvedThermalSolver(dec8).solve(temps, method="exact_sector_lehmann")
        r8_ft = SectorResolvedThermalSolver(dec8).solve(
            temps,
            method="sector_ftlm",
            exact_sector_dim_cutoff=8,
            krylov_dim=28,
            n_samples_per_sector=16,
            probe_operator_b=InterSectorOperator.u1_spin_lowering_q(dec8, math.pi),
            seed=17,
        )
        self.assertFalse(r8_ft.is_exact)
        self.assertLess(
            float(np.max(np.abs(r8_ft.internal_energy_per_site_meV - r8_ex.internal_energy_per_site_meV))),
            0.015,
        )
        self.assertLess(
            float(np.max(np.abs(r8_ft.chi_iso_emu_per_mol - r8_ex.chi_iso_emu_per_mol))),
            0.01,
        )
        self.assertLess(r8_ft.zeroth_moment_sum_rule_rel_error, 1.0e-4)
        self.assertGreater(float(np.max(r8_ft.internal_energy_err_meV)), 0.0)
        self.assertGreaterEqual(r8_ft.krylov_truncation_rel_audit, 0.0)

        # 2) Spin-1 chain with single-ion anisotropy D*(S^z)^2 + biquadratic + tilted g-tensor
        sp_s1 = eq.SpinModelSpec(
            family="spin1_haldane_chain", n_sites=5, boundary="open", J=1.0, D=0.85, beta_bq=0.12
        )
        dec_s1 = SectorDecomposition.from_u1_sz(sp_s1, g_tensor=g_tilt, van_vleck_chi_emu_per_mol=vv_ext)
        self.assertTrue(dec_s1.dimension_sum_verified)
        r_s1 = SectorResolvedThermalSolver(dec_s1).solve(temps, method="exact_sector_lehmann")
        ref_s1 = eq.run_ftlm_thermodynamics(
            sp_s1,
            temps,
            method="exact_full",
            exact_dim_threshold=4096,
            g_tensor=g_tilt,
        )
        np.testing.assert_allclose(
            r_s1.chi_spin_tensor_emu_per_mol, ref_s1.chi_kubo_tensor_emu_per_mol, atol=1.0e-13
        )

    def test_kitaev_z2_flux_sectors_vs_majorana_quench_reference(self) -> None:
        # Broken flux conservation (Heisenberg J != 0 or magnetic field) must be refused
        with self.assertRaises(SectorConservationError):
            SectorDecomposition.from_kitaev_flux(
                eq.SpinModelSpec(family="kitaev_heisenberg", l1=2, l2=2, boundary="torus", K=1.0, J=0.15)
            )
        with self.assertRaises(SectorConservationError):
            SectorDecomposition.from_kitaev_flux(
                eq.SpinModelSpec(family="jkgamma_j3", l1=2, l2=2, boundary="torus", K=1.0, h111=0.1)
            )

        for l1, l2, expected_sectors in ((2, 2, 8), (3, 2, 32)):
            cmp_res = compare_kitaev_flux_sectors_with_majorana_reference(
                l1, l2, Kx=1.0, Ky=0.82, Kz=1.18, bond_type="z"
            )
            self.assertTrue(cmp_res["dimension_sum_verified"])
            self.assertEqual(cmp_res["num_flux_sectors"], expected_sectors)
            self.assertEqual(cmp_res["active_blocks_from_ground_sector"], 1)
            self.assertLess(cmp_res["commutator_leakage_norm"], 1.0e-12)
            self.assertLess(cmp_res["thermo_energy_max_abs_err"], 1.0e-13)
            self.assertLess(cmp_res["thermo_cv_max_abs_err"], 1.0e-12)
            self.assertLess(cmp_res["thermo_entropy_max_abs_err"], 1.0e-13)
            self.assertLess(cmp_res["realtime_s_aa_max_abs_err"], 1.0e-12)
            self.assertLess(cmp_res["realtime_s_ab_max_abs_err"], 1.0e-12)
            # The twist is chosen from the Majorana side only; its energy must then agree with sector ED.
            self.assertLess(cmp_res["twist_energy_abs_err"], 1.0e-10)

    def test_single_ion_multilevel_cef_lehmann_and_zero_chi_vv_double_counting(self) -> None:
        ion_yb = eq.solve_single_ion(
            {
                "shell": "Yb3+",
                "crystal_field": {"B4": 0.0025, "B6": 0.00003, "stevens": {"B20": -0.04}},
            }
        )
        temps = [1.5, 10.0, 30.0, 150.0, 2000.0]
        leh = single_ion_cef_lehmann_response(ion_yb, temps)
        ref_chi = ion_yb.susceptibility_tensor_vs_T(temps)["chi_tensor_emu_per_mol"]
        ref_th = ion_yb.thermodynamics_vs_T(temps)

        np.testing.assert_allclose(leh.chi_total_emu_per_mol, ref_chi, atol=1.0e-13)
        np.testing.assert_allclose(
            leh.chi_curie_intra_multiplet_emu_per_mol + leh.chi_van_vleck_inter_multiplet_emu_per_mol,
            leh.chi_total_emu_per_mol,
            atol=1.0e-15,
        )
        np.testing.assert_allclose(
            leh.specific_heat_J_per_mol_K, ref_th["specific_heat_J_per_mol_K"], atol=1.0e-13
        )
        np.testing.assert_allclose(
            leh.entropy_J_per_mol_K, ref_th["entropy_J_per_mol_K"], atol=1.0e-13
        )
        self.assertAlmostEqual(
            float(leh.entropy_J_per_mol_K[-1]), R_GAS_J_PER_MOL_K * math.log(8.0), delta=1.0e-3
        )
        self.assertGreaterEqual(len(leh.cef_transitions), 3)
        self.assertLess(leh.zeroth_moment_sum_rule_rel_error, 1.0e-12)
        # Self-consistency guard only (pole-level KMS is an identity of Hermitian dM + Boltzmann weights).
        self.assertLess(leh.kms_detailed_balance_rel_error, 1.0e-12)
        self.assertLess(leh.kubo_spectral_sum_rule_rel_error, 1.0e-12)

        # Strict zero chi_VV double-counting check at J = 0 across ALL multiplet cutoffs d_keep in {2, 4, 6, 8}!
        t_low = [0.25]
        chi_ref_low = ion_yb.susceptibility_tensor_vs_T(t_low)["chi_tensor_emu_per_mol"][0]
        prev_unkept_vv = float("inf")
        for dk in (2, 4, 6, 8):
            lme0 = LocalMultipletExpansion.from_angular_momentum_exchange(
                ion_yb, keep=dk, num_sites=2, bonds=[(0, 1, "b")], bond_j_tensors_meV={"b": 0.0}
            )
            r0 = lme0.solve(t_low, method="exact_lehmann")
            np.testing.assert_allclose(r0.chi_kubo_tensor_emu_per_mol[0], chi_ref_low, rtol=1.0e-10, atol=1.0e-12)
            vv_iso = float(np.trace(r0.chi_unkept_residual_vv_emu_per_mol[0]) / 3.0)
            self.assertLess(vv_iso, prev_unkept_vv)
            prev_unkept_vv = vv_iso
            if dk == 8:
                self.assertEqual(vv_iso, 0.0)
                self.assertTrue(r0.is_exact)
            else:
                self.assertFalse(r0.is_exact)

            # At J = 0, single_ion_differential_approx must match full 8-level ion at ALL temperatures without double counting!
            r_diff = lme0.solve(
                temps, method="exact_lehmann", unkept_cef_thermal_mode="single_ion_differential_approx"
            )
            np.testing.assert_allclose(r_diff.chi_kubo_tensor_emu_per_mol, ref_chi, atol=1.0e-12)
            np.testing.assert_allclose(
                r_diff.specific_heat_J_per_mol_K, ref_th["specific_heat_J_per_mol_K"], atol=1.0e-12
            )

    def test_exchange_cef_mixing_dual_audit_and_stage5_pipeline_integration(self) -> None:
        ion_yb = eq.solve_single_ion(
            {
                "shell": "Yb3+",
                "crystal_field": {"B4": 0.0025, "B6": 0.00003, "stevens": {"B20": -0.04}},
            }
        )
        # Condition D: strong exchange-CEF mixing (||H_ex|| / Delta_CEF > 0.20) must flag audit & refuse differential approx
        lme_strong = LocalMultipletExpansion.from_angular_momentum_exchange(
            ion_yb, keep=2, num_sites=2, bonds=[(0, 1, "b")], bond_j_tensors_meV={"b": 0.35}
        )
        aud = audit_cef_projection_cutoff(
            ion_yb,
            2,
            temperatures_K=[2.0, 30.0],
            exchange_scale_meV=lme_strong.exchange_scale_per_site_meV,
            offdiag_mixing_meV=lme_strong.offdiag_mixing_meV,
        )
        self.assertFalse(aud.passed_exchange_cutoff)
        self.assertFalse(aud.passed_thermal_cutoff)
        self.assertGreaterEqual(aud.recommended_d_keep, 4)
        with self.assertRaises(ProjectionRefusalError):
            lme_strong.solve([2.0, 30.0], unkept_cef_thermal_mode="single_ion_differential_approx", strict=True)

        # Stage 1 -> 5 multi-level CEF + exchange pipeline (`Yb3+` 3-site periodic ring, d_keep = 4 -> dim = 64)
        pipe_yb = eq.run_downfolding_pipeline(
            [
                {
                    "stage": "single_ion",
                    "shell": "Yb3+",
                    "crystal_field": {"B4": 0.0025, "B6": 0.00003, "stevens": {"B20": -0.04}},
                },
                {"stage": "project", "keep": "ground_plus_first_excited"},
                {
                    "stage": "lattice",
                    "family": "multilevel_cef",
                    "n_sites": 3,
                    "boundary": "periodic",
                    "J_exchange_meV": 0.12,
                },
                {
                    "stage": "observe",
                    "temperatures_K": [2.0, 15.0, 50.0],
                    "fields_T": [0.0, 2.0],
                    "field_temperature_K": 4.0,
                    "nmr": {"isotope": "63Cu", "hyperfine_T_per_muB": 2.0, "compute_t1": True},
                    "esr": {"freq_GHz": 9.4},
                },
            ],
            strict=False,
        )
        self.assertEqual(pipe_yb.experimental_observables["d_keep"], 4)
        # Verify non-zero [H, P_n] != 0 inter-multiplet exchange mixing
        self.assertGreater(
            pipe_yb.experimental_observables["retained_cef_multiplet_commutator_norm_meV"], 0.1
        )
        th_obs = pipe_yb.observations["thermodynamics"]
        nmr_obs = pipe_yb.observations["nmr"]
        self.assertIn("cef_cutoff_audit", pipe_yb.observations)
        self.assertEqual(len(nmr_obs["inv_t1_vs_T_s_inv"]), 3)
        self.assertTrue(all(x > 0.0 for x in nmr_obs["inv_t1_vs_T_s_inv"]))

        # Verify Stage-5 Knight shift equals A_hf * (chi_retained + chi_unkept_residual_vv) with ZERO double-counting!
        chi_tot_ten = pipe_yb.thermo_result.chi_kubo_tensor_emu_per_mol
        k_ref = knight_shift_from_susceptibility(chi_tot_ten, 2.0 * np.eye(3))
        k_iso_ref = np.trace(k_ref, axis1=1, axis2=2) / 3.0
        np.testing.assert_allclose(nmr_obs["knight_shift_iso_vs_T"], k_iso_ref, atol=1.0e-13)

        # Stage 1 -> 5 Fock-downfolded transition-metal multi-level pipeline (`t2g5`, keep='all' -> d_keep = 6, exact!)
        pipe_ir = eq.run_downfolding_pipeline(
            [
                {
                    "stage": "single_ion",
                    "shell": "t2g5",
                    "crystal_field": {"trigonal": -30.0},
                    "soc": 150.0,
                    "U": 2200.0,
                    "hund": 250.0,
                },
                {"stage": "project", "keep": "all"},
                {
                    "stage": "exchange",
                    "bonds": {"z": {"angle": 90, "t2": 110.0, "t1": 15.0, "t3": -25.0}},
                },
                {
                    "stage": "lattice",
                    "family": "multilevel_cef",
                    "n_sites": 2,
                    "boundary": "open",
                },
                {
                    "stage": "observe",
                    "temperatures_K": [5.0, 40.0, 200.0],
                    "nmr": {"isotope": "35Cl", "hyperfine_T_per_muB": 1.2, "compute_t1": True},
                },
            ]
        )
        self.assertEqual(pipe_ir.experimental_observables["d_keep"], 6)
        self.assertTrue(pipe_ir.thermo_result.is_exact)
        self.assertEqual(
            float(np.max(np.abs(pipe_ir.thermo_result.chi_unkept_residual_vv_emu_per_mol))), 0.0
        )

        # Stage 1 -> 5 U(1) Spin-1 sector solver (`thermo_method="exact_sector_lehmann"`) vs `exact_full` FTLM parity!
        base_stages = [
            {
                "stage": "single_ion",
                "shell": "d8",
                "crystal_field": {"10Dq": 1200.0, "tetragonal": 80.0},
                "soc": 40.0,
                "U": 4000.0,
                "hund": 600.0,
            },
            {"stage": "project", "keep": "triplet"},
            {"stage": "exchange", "bonds": {"x": {"angle": 180, "axis": "x", "t_eg": 180.0}}},
            {"stage": "lattice", "family": "spin1_haldane_chain", "n_sites": 4, "boundary": "open"},
        ]
        p_sec = eq.run_downfolding_pipeline(
            base_stages + [{"stage": "observe", "temperatures_K": [5.0, 25.0, 100.0], "thermo_method": "exact_sector_lehmann"}]
        )
        p_full = eq.run_downfolding_pipeline(
            base_stages + [{"stage": "observe", "temperatures_K": [5.0, 25.0, 100.0], "thermo_method": "exact_full"}]
        )
        np.testing.assert_allclose(
            p_sec.observations["thermodynamics"]["chi_iso_emu_per_mol"],
            p_full.observations["thermodynamics"]["chi_iso_emu_per_mol"],
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            p_sec.observations["thermodynamics"]["specific_heat_J_per_mol_K"],
            p_full.observations["thermodynamics"]["specific_heat_J_per_mol_K"],
            atol=1.0e-12,
        )


if __name__ == "__main__":
    unittest.main()
