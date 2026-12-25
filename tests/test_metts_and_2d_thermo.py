# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Verification tests for pure-state Minimally Entangled Typical Thermal States (`equipoise.metts`),
Purification vs METTS finite-temperature crossover, 2D frustrated cylinders beyond FTLM's `P <= 18`
statevector limit, and Stage-5 `run_downfolding_pipeline` automatic thermodynamic dispatch.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise import (
    METTSResult,
    PurificationResult,
    R_GAS_J_PER_MOL_K,
    SpinModelSpec,
    compare_purification_and_metts,
    run_downfolding_pipeline,
    run_ftlm_thermodynamics,
    run_metts_thermodynamics,
)
from equipoise.metts import _local_collapse_bases


class TestMETTSAnd2DFiniteTemperature(unittest.TestCase):
    def test_local_mubs_and_spin1_crn_kubo_van_vleck(self) -> None:
        # 1. Verify exact mutual unbiasedness of d=2 Pauli MUBs and d=3 Wootters-Fields 4-MUBs
        for d, expected_n in ((2, 3), (3, 4)):
            bases = _local_collapse_bases(d)
            self.assertEqual(len(bases), expected_n)
            for idx_a, b_a in enumerate(bases):
                np.testing.assert_allclose(b_a.conj().T @ b_a, np.eye(d), atol=1.0e-13)
                for idx_b in range(idx_a + 1, len(bases)):
                    b_b = bases[idx_b]
                    overlaps_sq = np.abs(b_a.conj().T @ b_b) ** 2
                    np.testing.assert_allclose(
                        overlaps_sq, np.full((d, d), 1.0 / float(d)), atol=1.0e-13
                    )

        # 2. Gapped large-D Spin-1 chain (L = 4, [H, M_z] == 0 vs [H, M_x] != 0 transverse Van Vleck)
        spec_s1 = SpinModelSpec(
            family="spin1_haldane_chain",
            n_sites=4,
            boundary="open",
            J=1.0,
            D_aniso=2.5,
            metadata={"energy_unit": "meV"},
        )
        temps = [0.6, 15.0, 100.0]
        ex = run_ftlm_thermodynamics(spec_s1, temps, method="exact_full")
        mt = run_metts_thermodynamics(
            spec_s1,
            temps,
            chi_max=12,
            n_samples=32,
            n_warmup=8,
            n_jackknife_blocks=8,
            seed=42,
        )
        self.assertIsInstance(mt, METTSResult)
        self.assertEqual(
            mt.kubo_axes_methods,
            ("crn_reweighted_trs_kubo", "crn_reweighted_trs_kubo", "commuting_exact_covariance"),
        )

        # At T = 0.6 K (deep in large-D singlet ground state):
        # - longitudinal chi_zz -> 0
        # - transverse [H, M_x] != 0 Van Vleck plateau > 0.03 emu/mol with CRN variance ~ 0!
        self.assertLess(float(mt.chi_kubo_tensor_emu_per_mol[0, 2, 2]), 1.0e-4)
        self.assertAlmostEqual(
            float(mt.chi_kubo_tensor_emu_per_mol[0, 0, 0]),
            float(ex.chi_kubo_tensor_emu_per_mol[0, 0, 0]),
            delta=5.0e-4,
        )
        self.assertLess(float(mt.chi_kubo_tensor_err_emu_per_mol[0, 0, 0]), 2.0e-4)
        self.assertAlmostEqual(
            float(mt.internal_energy_per_site_meV[0]),
            float(ex.internal_energy_per_site_meV[0]),
            delta=5.0e-4,
        )

        # At T = 15.0 K (k_B T ~ 1.29 meV): U, C, S, chi_xx, chi_zz match exact_full within 3.5 sigma
        self.assertLessEqual(
            abs(float(mt.internal_energy_per_site_meV[1] - ex.internal_energy_per_site_meV[1])),
            3.5 * float(mt.internal_energy_err_meV[1]) + 2.0e-3,
        )
        self.assertLessEqual(
            abs(float(mt.specific_heat_J_per_mol_K[1] - ex.specific_heat_J_per_mol_K[1])),
            3.5 * float(mt.specific_heat_err_J_per_mol_K[1]) + 0.15,
        )
        # Entropy from int u dbeta: with only 15 K and 100 K above 0.6 K the quadrature error at 0.6 K exceeds
        # R ln(3) / 4, so S(0.6 K) is NaN with a note; S(15 K), S(100 K) must agree with exact_full.
        self.assertTrue(math.isnan(float(mt.entropy_J_per_mol_K[0])))
        self.assertIn("too coarse", str(mt.entropy_note))
        for i_t in (1, 2):
            self.assertLessEqual(
                abs(float(mt.entropy_J_per_mol_K[i_t] - ex.entropy_J_per_mol_K[i_t])),
                3.5 * float(mt.entropy_err_J_per_mol_K[i_t]),
            )
        self.assertLessEqual(
            abs(float(mt.chi_kubo_tensor_emu_per_mol[1, 0, 0] - ex.chi_kubo_tensor_emu_per_mol[1, 0, 0])),
            3.5 * float(mt.chi_kubo_tensor_err_emu_per_mol[1, 0, 0]) + 1.0e-3,
        )
        self.assertLessEqual(
            abs(float(mt.chi_kubo_tensor_emu_per_mol[1, 2, 2] - ex.chi_kubo_tensor_emu_per_mol[1, 2, 2])),
            3.5 * float(mt.chi_kubo_tensor_err_emu_per_mol[1, 2, 2]) + 1.0e-3,
        )

    def test_purification_vs_metts_crossover_and_2d_noncommuting_kubo(self) -> None:
        spec_2d = SpinModelSpec(
            family="jkgamma_j3",
            l1=2,
            l2=2,
            bc_x="open",
            bc_y="periodic",
            K=-5.0,
            J=0.8,
            Gamma=2.0,
            metadata={"energy_unit": "meV"},
        )
        cmp_res = compare_purification_and_metts(
            spec_2d,
            [1.5, 8.0, 40.0],
            purification_chi_max=18,
            metts_chi_max=10,
            metts_n_samples=14,
            metts_n_warmup=4,
            ancilla_gauge="none",
            compute_susceptibility=False,
            seed=42,
        )
        rows = cmp_res["temperature_table"]
        # At intermediate-low T = 8.0 K, pure-state METTS carries ~2x less half-cut entanglement than standard TFD
        self.assertGreater(float(rows[1]["entropy_compression_ratio_purif_over_metts"]), 1.70)
        # Low-T energy accuracy at T = 1.5 K matches exact_full to < 2e-3 meV for both engines
        self.assertLess(float(rows[0]["purification_abs_U_err_meV"]), 2.0e-3)
        self.assertLess(float(rows[0]["metts_abs_U_err_meV"]), 2.0e-3)
        # High-T variance-free Purification at T = 40.0 K beats small-sample stochastic METTS
        self.assertLess(float(rows[2]["purification_abs_U_err_meV"]), 1.0e-3)

        # Verify 3-axis [H, M_a] != 0 CRN Kubo susceptibility on frustrated 2D JKGamma at T = 1.5 K
        ex_2d = run_ftlm_thermodynamics(spec_2d, [1.5], method="exact_full")
        mt_2d = run_metts_thermodynamics(
            spec_2d,
            [1.5],
            chi_max=10,
            n_samples=6,
            n_warmup=2,
            n_jackknife_blocks=3,
            seed=42,
        )
        self.assertEqual(
            mt_2d.kubo_axes_methods,
            ("crn_reweighted_trs_kubo", "crn_reweighted_trs_kubo", "crn_reweighted_trs_kubo"),
        )
        self.assertLessEqual(
            abs(float(mt_2d.chi_iso_emu_per_mol[0] - ex_2d.chi_iso_emu_per_mol[0])),
            3.5 * float(mt_2d.chi_iso_err_emu_per_mol[0]) + 1.0e-3,
        )

    def test_stage5_pipeline_auto_purification_beyond_ftlm_p20_and_spin1_l10(self) -> None:
        # 1. FTLM refuses P = 24 (6x2 cylinder, above its P <= 20 limit). Stage 5 still sends anything above
        #    P = 18 to Purification, so the P = 20 (5x2 cylinder) pipeline below auto-dispatches Purification.
        spec_p24 = SpinModelSpec(
            family="jkgamma_j3",
            l1=6,
            l2=2,
            boundary="cylinder",
            K=-4.5,
            J=0.5,
            Gamma=1.5,
            metadata={"energy_unit": "meV"},
        )
        with self.assertRaises(ValueError):
            run_ftlm_thermodynamics(spec_p24, [10.0], compute_susceptibility=False)

        pipe_2d = run_downfolding_pipeline(
            [
                {
                    "stage": "single_ion",
                    "shell": "t2g5",
                    "crystal_field": {"trigonal": -35.0},
                    "soc": 140.0,
                    "U": 2500.0,
                    "hund": 300.0,
                },
                {"stage": "project", "keep": "lowest_kramers_doublet"},
                {
                    "stage": "exchange",
                    "bonds": {"z": {"angle": 90, "t2": 130.0, "t1": 20.0, "t3": -30.0}},
                },
                {
                    "stage": "lattice",
                    "family": "jkgamma_j3",
                    "l1": 5,
                    "l2": 2,
                    "boundary": "cylinder",
                    "solver": "none",
                },
                {
                    "stage": "observe",
                    "quantities": ["c_t", "s_t"],
                    "temperatures_K": [5.0, 25.0, 120.0],
                    "thermo_chi_max": 10,
                },
            ]
        )
        self.assertTrue(pipe_2d.all_certificates_valid)
        self.assertIsNone(pipe_2d.ftlm_result)
        self.assertIsInstance(pipe_2d.thermo_result, PurificationResult)
        obs_ledger = pipe_2d.stage_ledger[-1]
        self.assertEqual(obs_ledger["stage"], "observe")
        self.assertFalse(obs_ledger["is_exact"])
        self.assertEqual(obs_ledger["thermo_method_used"], "purification")
        s_vals = pipe_2d.observations["thermodynamics"]["entropy_J_per_mol_K"]
        self.assertGreater(s_vals[0], 0.0)
        self.assertLess(s_vals[0], s_vals[1])
        self.assertLess(s_vals[1], s_vals[2])
        self.assertLessEqual(s_vals[2], R_GAS_J_PER_MOL_K * math.log(2.0) + 0.05)

        # 2. d^8 Ni2+ Spin-1 chain of L = 10 (dim = 3^10 = 59,049 > Stage-5 Spin-1 FTLM threshold L <= 9):
        #    cross-check Stage-5 auto Purification vs explicit Stage-5 METTS + 19F NMR Knight shift!
        #    FTLM itself now accepts L <= 11, so its refusal is checked at L = 12.
        base_ni_stages = [
            {
                "stage": "single_ion",
                "shell": "Ni2+",
                "crystal_field": {"ten_Dq": 1400.0, "tetragonal_eg": 120.0, "tetragonal_t2g": 40.0},
                "soc": 60.0,
                "U": 4500.0,
                "hund": 800.0,
            },
            {"stage": "project", "keep": "triplet"},
            {
                "stage": "exchange",
                "method": "second_order_sw",
                "bonds": {"chain": {"angle": 180, "axis": "z", "t_sigma": 140.0}},
            },
            {
                "stage": "lattice",
                "family": "spin1_haldane_chain",
                "n_sites": 10,
                "boundary": "open",
                "solver": "none",
            },
        ]
        with self.assertRaises(ValueError):
            run_ftlm_thermodynamics(
                SpinModelSpec(family="spin1_haldane_chain", n_sites=12, boundary="open", J=1.0),
                [10.0],
                compute_susceptibility=False,
            )

        pipe_ni_purif = run_downfolding_pipeline(
            base_ni_stages
            + [
                {
                    "stage": "observe",
                    "temperatures_K": [4.0, 30.0],
                    "thermo_chi_max": 20,
                    "fields_T": [0.0, 3.0],
                    "field_temperature_K": 4.0,
                    "nmr": {"isotope": "19F", "hyperfine_T_per_muB": 0.8},
                }
            ]
        )
        pipe_ni_metts = run_downfolding_pipeline(
            base_ni_stages
            + [
                {
                    "stage": "observe",
                    "thermo_method": "metts",
                    "temperatures_K": [4.0, 30.0],
                    "thermo_chi_max": 12,
                    "metts_n_samples": 20,
                    "metts_n_warmup": 3,
                    "nmr": {"isotope": "19F", "hyperfine_T_per_muB": 0.8},
                }
            ]
        )
        self.assertIsInstance(pipe_ni_purif.thermo_result, PurificationResult)
        self.assertIsInstance(pipe_ni_metts.thermo_result, METTSResult)
        self.assertGreater(
            pipe_ni_purif.observations["magnetization_vs_field"]["M_parallel_muB_per_site"][1],
            0.01,
        )
        k_purif = pipe_ni_purif.observations["nmr"]["knight_shift_iso_vs_T"]
        k_metts = pipe_ni_metts.observations["nmr"]["knight_shift_iso_vs_T"]
        self.assertAlmostEqual(k_purif[0], k_metts[0], delta=4.0e-3)
        self.assertAlmostEqual(k_purif[1], k_metts[1], delta=8.0e-3)


if __name__ == "__main__":
    unittest.main()
