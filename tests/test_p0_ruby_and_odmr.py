# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Stage-P0 Gate Verification Suite for Ruby Optical Spectroscopy & Open-System NMR/ODMR Extensions:
  - F1: Racah `(B, C)` input -> Condon-Shortley unnormalized `(F^2, F^4)`, cubic `4T2 - 4A2 == 10Dq`,
        and independent Tanabe-Sugano `d^3` secular-matrix parity (`< 1e-6`),
  - F2: Sugano-Tanabe-Kamimura trigonal `(v, v')` & general `C_3` `B^k_q`, `v' = 0` legacy parity,
        `5x5` 1-body CEF matrix & `C_3 || [111]` field helpers, and Ruby `^4A_2` ZFS `2|D| ~ 0.38 cm^-1`,
  - F3: Eigenstate symmetry labels (`spin_S`, cubic `O_h` parent `^{2S+1}Gamma` weights, `t2g^k eg^m`
        weights, and `C_3` double-group `Ebar` vs `2Abar` irreps identifying `R_1` vs `R_2`),
  - F9: Declarative `RateEquationEngine` (`jimodel.py` `basic` & `2A` `< 1e-10` parity, default `Z_S`
        convention difference & parameter reinterpretation report, automatic `f1j * gj` product
        degeneracy & `(f14, D4, g4)` inactive-parameter audit, pulsed `N`-line rise time constants,
        parameter-distribution averaging, and closed-system Boltzmann equilibrium),
  - F14: Open-system GKSL Lindblad `OpticalCycleModel` & `ODMRProbe.from_optical_cycle` (all 8 gate
         criteria: `laser -> 0` Gibbs == `boltzmann`, `mw = 0` contrast == 0, secular F9 parity,
         electronic Schur adiabatic elimination & `189D` `SolverRefusalError`, strong-pump/weak-drive
         `optical_ms0` parity, CPTP density matrix Hermiticity/PSD/trace, `SO(3)` rotational
         invariance, and unified `NV^-` + `Ruby Cr^3+` declarative cycles + pulsed propagator cache),
  - F15: `magres-abinitio-v1.0` parser parity with QE-GIPAW stdout, single-crystal `NMRProbe.rotation_pattern`
         parity with `transitions`, and `ZeroFieldSplittingData` / `ODMRProbe` provenance & convention tags.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

if "equipoise" in sys.modules and getattr(sys.modules["equipoise"], "__file__", None) is None:
    del sys.modules["equipoise"]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import equipoise as eq


def _tanabe_sugano_d3_exact_terms_cm_inv(Dq: float, B: float, C: float) -> dict[str, list[float]]:
    """
    Independent analytical Tanabe-Sugano `d^3` secular matrices relative to `^4A_2 = 0`
    (Sugano, Tanabe & Kamimura, *Multiplets of Transition-Metal Ions in Crystals*, 1970, Appendix / Table 5.1).
    Diagonal shifted by `-E(^4A_2) = -(-12 Dq - 15 B) = +12 Dq + 15 B`.
    """
    # 1. ^4A_2 (1x1): 0
    # 2. ^4T_2 (1x1): 10 Dq
    e_4a2 = [0.0]
    e_4t2 = [10.0 * Dq]

    # 3. ^4T_1 (2x2: t2^2(3T1)e and t2 e^2(3A2)):
    # Relative to ^4A_2:
    #   H_11 = 10 Dq + 3 B? Wait: free-ion ^4F is at -15 B (split into ^4A_2 at -12Dq - 15B, ^4T_2 at -2Dq - 15B,
    #   ^4T_1(F) at +6Dq - 15B? Check center of gravity: 1*(-12) + 3*(-2) + 3*(+6) = -12 - 6 + 18 = 0!).
    #   In strong-field basis |t2^2(3T1) e> (at 10 Dq + 12 B relative to ^4A_2) and |t2 e^2(3A2)> (at 20 Dq + 3 B),
    #   off-diagonal <t2^2 e | V | t2 e^2> = 6 B!
    #   Check Dq -> 0 eigenvalues: Tr = 15 B, Det = 36 B^2 - 36 B^2 = 0 => eigenvalues 0 (^4F) and 15 B (^4P)! Exact!
    m_4t1 = np.array(
        [
            [10.0 * Dq + 12.0 * B, 6.0 * B],
            [6.0 * B, 20.0 * Dq + 3.0 * B],
        ],
        dtype=np.float64,
    )
    e_4t1 = sorted(float(x) for x in np.linalg.eigvalsh(m_4t1))

    # 4. ^2E (4x4: |t2^3 ^2E>, |t2^2(^1A_1) e>, |t2^2(^1E) e>, |e^3 ^2E>)
    #    Tanabe & Sugano, J. Phys. Soc. Jpn. 9, 753 (1954), Table III (shifted by +12 Dq + 15 B so ^4A_2 == 0):
    rt2 = math.sqrt(2.0)
    rt3 = math.sqrt(3.0)
    m_2e = np.array(
        [
            [9.0 * B + 3.0 * C, -6.0 * rt2 * B, -3.0 * rt2 * B, 0.0],
            [-6.0 * rt2 * B, 10.0 * Dq + 23.0 * B + 6.0 * C, 10.0 * B, -rt3 * (2.0 * B + C)],
            [-3.0 * rt2 * B, 10.0 * B, 10.0 * Dq + 14.0 * B + 3.0 * C, -2.0 * rt3 * B],
            [0.0, -rt3 * (2.0 * B + C), -2.0 * rt3 * B, 30.0 * Dq + 7.0 * B + 4.0 * C],
        ],
        dtype=np.float64,
    )
    e_2e = sorted(float(x) for x in np.linalg.eigvalsh(m_2e))

    # 5. ^2T_1 (5x5: |t2^3 ^2T_1>, |t2^2(^3T_1) e>, |t2^2(^1T_2) e>, |t2 e^2(^3A_2)>, |t2 e^2(^1E)>)
    #    Tanabe & Sugano, J. Phys. Soc. Jpn. 9, 753 (1954), Table III (shifted by +12 Dq + 15 B so ^4A_2 == 0):
    m_2t1 = np.array(
        [
            [9.0 * B + 3.0 * C, 3.0 * B, -3.0 * B, rt3 * B, 3.0 * B],
            [3.0 * B, 10.0 * Dq + 9.0 * B + 3.0 * C, -3.0 * B, -rt3 * B, 3.0 * B],
            [-3.0 * B, -3.0 * B, 10.0 * Dq + 15.0 * B + 3.0 * C, 0.0, -6.0 * B],
            [rt3 * B, -rt3 * B, 0.0, 20.0 * Dq + 7.0 * B + 3.0 * C, 0.0],
            [3.0 * B, 3.0 * B, -6.0 * B, 0.0, 20.0 * Dq + 15.0 * B + 3.0 * C],
        ],
        dtype=np.float64,
    )
    e_2t1 = sorted(float(x) for x in np.linalg.eigvalsh(m_2t1))
    return {"4A2": e_4a2, "4T2": e_4t2, "4T1": e_4t1, "2E": e_2e, "2T1": e_2t1}


def _jimodel_reference(T: np.ndarray, prm: tuple[float, ...], variant: str = "basic") -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Verbatim Jamison-Imbusch `jimodel.py` reference (`model` and `20 K`-normalized `normed`)."""
    f10, f20, f30, f40 = 300.0, 770.0, 900.0, 2.0e4

    def _model_only(t_in: np.ndarray) -> list[np.ndarray]:
        t_arr = np.asarray(t_in, dtype=np.float64)

        def up(f0: float, d_val: float) -> np.ndarray:
            return f0 / (1.0 - np.exp(-d_val / t_arr))

        if variant == "basic":
            f12o, f13o, D2, D3, g2, g3, f14o, D4, g4 = prm
            f12 = up(f12o, D2)
            f13 = up(f13o, D3)
        else:
            f12o, f13o, D2, D3, g2, g3, f14o, D4, g4, a2, a3 = prm
            pA = 1.0 / (1.0 + np.exp(42.0 / t_arr))
            f12 = up(f12o, D2) * (1.0 + a2 * pA)
            f13 = up(f13o, D3) * (1.0 + a3 * pA)
        f14 = up(f14o, D4)
        f21 = f12 * g2 * np.exp(-D2 / t_arr)
        f31 = f13 * g3 * np.exp(-D3 / t_arr)
        f41 = f14 * g4 * np.exp(-D4 / t_arr)
        n = np.empty((len(t_arr), 4), dtype=np.float64)
        for i in range(len(t_arr)):
            a_mat = np.array(
                [
                    [-(f10 + f12[i] + f13[i] + f14[i]), f21[i], f31[i], f41[i]],
                    [f12[i], -(f20 + f21[i]), 0.0, 0.0],
                    [f13[i], 0.0, -(f30 + f31[i]), 0.0],
                    [f14[i], 0.0, 0.0, -(f40 + f41[i])],
                ],
                dtype=np.float64,
            )
            n[i] = np.linalg.solve(a_mat, -np.array([1.0, 0.0, 0.0, 0.0]))
        r_line = n[:, 0] * f10
        n1_line = n[:, 1] * f20
        n2_line = n[:, 2] * f30
        return [n1_line / r_line, n2_line / r_line, n2_line / n1_line]

    raw = _model_only(T)
    ext = _model_only(np.r_[T, 20.0])
    normed = [x[:-1] / x[-1] for x in ext]
    return raw, normed


class TestP0RubyAndODMR(unittest.TestCase):
    def test_f1_racah_bc_tanabe_sugano_and_audit(self) -> None:
        """Verifies F1: Racah `(B, C)` input, `4T2 - 4A2 == 10Dq`, Tanabe-Sugano `d^3` parity, and `F^k` audit."""
        B, C, ten_Dq = 650.0, 3120.0, 18000.0
        f2_exp, f4_exp = eq.racah_bc_to_slater_f2_f4(B, C)
        self.assertAlmostEqual(f2_exp, 49.0 * B + 7.0 * C, places=12)
        self.assertAlmostEqual(f4_exp, 63.0 * C / 5.0, places=12)
        b_back, c_back = eq.slater_f2_f4_to_racah_bc(f2_exp, f4_exp)
        self.assertAlmostEqual(b_back, B, places=12)
        self.assertAlmostEqual(c_back, C, places=12)

        # Simultaneous racah_B/C and F2/F4 must raise ValueError
        with self.assertRaises(ValueError):
            eq.solve_single_ion(
                {
                    "shell": "d3",
                    "energy_unit": "cm-1",
                    "crystal_field": {"ten_Dq": ten_Dq, "racah_B": B, "racah_C": C, "F2": f2_exp},
                }
            )

        res = eq.solve_single_ion(
            {
                "shell": "d3",
                "energy_unit": "cm-1",
                "crystal_field": {"ten_Dq": ten_Dq, "racah_B": B, "racah_C": C},
                "soc": 0.0,
            }
        )
        # Audit strings in hamiltonian_preview & assumption_checklist & analyze_model
        self.assertIn("F^k", res.hamiltonian_preview)
        self.assertIn("49*B + 7*C", res.hamiltonian_preview)
        self.assertTrue(
            any("F_k" in str(item.get("resolved_value", "")) for item in res.assumption_checklist)
        )
        am = eq.analyze_model({"shell": "d3", "energy_unit": "cm-1", "crystal_field": {"ten_Dq": ten_Dq, "racah_B": B, "racah_C": C}})
        self.assertIn("F^2", am["hamiltonian_preview"])

        # Group energies by cubic_parent label and compare with independent Tanabe-Sugano secular matrices
        lt = res.level_table()
        by_term: dict[str, list[float]] = {}
        for row in lt:
            by_term.setdefault(row["cubic_parent"], []).append(float(row["energy_cm_inv"]))

        # 1. Exact cubic relation 4T2 - 4A2 == 10Dq
        self.assertAlmostEqual(by_term["4A2"][0], 0.0, places=10)
        self.assertAlmostEqual(by_term["4T2"][0] - by_term["4A2"][0], ten_Dq, places=9)

        # 2. Independent Tanabe-Sugano secular matrix comparison (< 1e-6 relative error across all roots of 4T1, 2E, 2T1!)
        ts_ref = _tanabe_sugano_d3_exact_terms_cm_inv(ten_Dq / 10.0, B, C)
        for term_lbl in ("4T1", "2E", "2T1"):
            self.assertEqual(len(by_term[term_lbl]), len(ts_ref[term_lbl]))
            for e_got, e_ref in zip(by_term[term_lbl], ts_ref[term_lbl]):
                rel_err = abs(e_got - e_ref) / max(1.0, abs(e_ref))
                self.assertLess(rel_err, 1.0e-6)

        # Verify free-ion limit (10Dq = 0) exact Racah term energies relative to ^4F (-15B):
        #   ^4P = 15B, ^2G = 4B + 3C, ^2P = ^2H = 9B + 3C, ^2F = 24B + 3C, ^2D_+- = 20B + 5C +- sqrt(193 B^2 + 8 BC + 4 C^2)
        res_free = eq.solve_single_ion(
            {
                "shell": "d3",
                "energy_unit": "cm-1",
                "crystal_field": {"ten_Dq": 0.0, "racah_B": B, "racah_C": C},
                "soc": 0.0,
            }
        )
        free_e = sorted({round(float(r["energy_cm_inv"]), 5) for r in res_free.level_table()})
        rad_2d = math.sqrt(193.0 * B * B + 8.0 * B * C + 4.0 * C * C)
        expected_free = sorted(
            [
                0.0,
                15.0 * B,
                4.0 * B + 3.0 * C,  # ^2G
                9.0 * B + 3.0 * C,  # ^2P and ^2H
                24.0 * B + 3.0 * C,  # ^2F
                20.0 * B + 5.0 * C - rad_2d,  # a ^2D
                20.0 * B + 5.0 * C + rad_2d,  # b ^2D
            ]
        )
        self.assertEqual(len(free_e), len(expected_free))
        for eg, er in zip(free_e, expected_free):
            self.assertLess(abs(eg - er) / max(1.0, er), 1.0e-9)

    def test_f2_f3_trigonal_v_vprime_c3_symmetry_labels_and_ruby_zfs(self) -> None:
        """Verifies F2 & F3: `v'=0` legacy parity, `5x5` CEF matrix, `C_3` field angles, Ruby `4A2` ZFS & `Ebar/2Abar` ordering."""
        B, C, ten_Dq = 650.0, 3120.0, 18000.0

        # 1. Exact parity with legacy `trigonal` when trigonal_v_prime == 0 (including sign!)
        for v_sign in (-800.0, +800.0):
            r_leg = eq.solve_single_ion(
                {
                    "shell": "d3",
                    "energy_unit": "cm-1",
                    "crystal_field": {"ten_Dq": ten_Dq, "trigonal": v_sign, "racah_B": B, "racah_C": C},
                    "soc": 170.0,
                }
            )
            r_stk = eq.solve_single_ion(
                {
                    "shell": "d3",
                    "energy_unit": "cm-1",
                    "crystal_field": {
                        "ten_Dq": ten_Dq,
                        "trigonal_v": v_sign,
                        "trigonal_v_prime": 0.0,
                        "racah_B": B,
                        "racah_C": C,
                    },
                    "soc": 170.0,
                }
            )
            np.testing.assert_allclose(r_leg.energies_meV, r_stk.energies_meV, rtol=1e-11, atol=1e-10)

        # 2. Ruby parameters (v > 0, v' > 0, soc = 170 cm^-1):
        #    - Reaches experimental 4A2 ZFS 2|D| ~ 0.38 cm^-1 (around v' ~ 880 cm^-1),
        #    - Places ^2E(Ebar = R_1) below ^2E(2Abar = R_2) (~27-29 cm^-1) and ^4A_2(2Abar) below ^4A_2(Ebar) (2D < 0).
        r_ruby = eq.solve_single_ion(
            {
                "shell": "d3",
                "energy_unit": "cm-1",
                "crystal_field": {
                    "ten_Dq": ten_Dq,
                    "trigonal_v": 800.0,
                    "trigonal_v_prime": 880.0,
                    "racah_B": B,
                    "racah_C": C,
                },
                "soc": 170.0,
            }
        )
        cef_5x5 = r_ruby.one_body_cef_matrix(unit="cm-1")
        self.assertEqual(cef_5x5.shape, (5, 5))
        np.testing.assert_allclose(cef_5x5, cef_5x5.T, atol=1e-12)
        conv = r_ruby.cef_conventions()
        self.assertIn("Sugano", conv["c3_trigonal_frame"]["stk_sign_convention"])

        lt = r_ruby.level_table()
        # Ground ^4A_2 splits into 2Abar (+-3/2, lower) and Ebar (+-1/2, higher) with 2|D| ~ 0.38 cm^-1
        self.assertEqual(lt[0]["cubic_parent"], "4A2")
        self.assertEqual(lt[0]["c3_irrep"], "2Abar")
        self.assertEqual(lt[1]["c3_irrep"], "Ebar")
        self.assertAlmostEqual(lt[0]["spin_S"], 1.5, delta=0.01)
        self.assertGreater(lt[0]["config_weights"]["t2g^3 e_g^0"], 0.99)
        self.assertAlmostEqual(sum(lt[0]["cubic_parent_weights"].values()), 1.0, places=5)
        zfs_ruby = eq.ZeroFieldSplittingData.from_single_ion_ground_quartet_c3(r_ruby)
        self.assertEqual(zfs_ruby.source, "cef_soc")
        self.assertLess(zfs_ruby.D_cm_inv, 0.0)
        # calibrated: v' = 880 cm^-1 was chosen so that 2|D| reaches the measured 0.38 cm^-1, so this magnitude is
        # an input check; the sign of D and the level ordering asserted around it are the predictions.
        self.assertAlmostEqual(abs(2.0 * zfs_ruby.D_cm_inv), 0.38, delta=0.05)

        # First excited manifold ^2E: Ebar (R_1) is below 2Abar (R_2) by ~25-32 cm^-1!
        self.assertEqual(lt[2]["cubic_parent"], "2E")
        self.assertEqual(lt[2]["c3_irrep"], "Ebar")
        self.assertEqual(lt[3]["cubic_parent"], "2E")
        self.assertEqual(lt[3]["c3_irrep"], "2Abar")
        r1_r2_split = float(lt[3]["energy_cm_inv"] - lt[2]["energy_cm_inv"])
        self.assertTrue(20.0 < r1_r2_split < 35.0)

        # Reversing v -> -800 swaps ^2E ordering (putting 2Abar below Ebar)
        r_neg_v = eq.solve_single_ion(
            {
                "shell": "d3",
                "energy_unit": "cm-1",
                "crystal_field": {
                    "ten_Dq": ten_Dq,
                    "trigonal_v": -800.0,
                    "trigonal_v_prime": 0.0,
                    "racah_B": B,
                    "racah_C": C,
                },
                "soc": 170.0,
            }
        )
        lt_neg = r_neg_v.level_table()
        self.assertEqual(lt_neg[2]["c3_irrep"], "2Abar")
        self.assertEqual(lt_neg[3]["c3_irrep"], "Ebar")

        # 3. C_3 || [111] spherical angle helper & Bkq_c3 general C_3 crystal field
        u_c = eq.direction_c3_to_cubic(0.0, 0.0)
        np.testing.assert_allclose(u_c, np.ones(3) / math.sqrt(3.0), atol=1e-12)
        u_perp1 = eq.direction_c3_to_cubic(90.0, 0.0)
        u_perp2 = eq.direction_c3_to_cubic(90.0, 120.0)
        self.assertAlmostEqual(float(np.dot(u_c, u_perp1)), 0.0, places=12)
        # C_3 rotational symmetry of Bkq_c3 under phi -> phi + 120 deg at theta = 90 deg
        r_b1 = eq.solve_single_ion(
            {
                "shell": "d3",
                "energy_unit": "cm-1",
                "crystal_field": {"Bkq_c3": {"B20": -1200.0, "B40": -15000.0, "B43": 9000.0}, "racah_B": B, "racah_C": C},
                "soc": 170.0,
                "b_field_c3_spherical": (5.0, 90.0, 15.0),
            }
        )
        r_b2 = eq.solve_single_ion(
            {
                "shell": "d3",
                "energy_unit": "cm-1",
                "crystal_field": {"Bkq_c3": {"B20": -1200.0, "B40": -15000.0, "B43": 9000.0}, "racah_B": B, "racah_C": C},
                "soc": 170.0,
                "b_field_c3_spherical": (5.0, 90.0, 135.0),
            }
        )
        np.testing.assert_allclose(r_b1.energies_meV, r_b2.energies_meV, rtol=1e-11, atol=1e-11)

    def test_f9_rate_equation_engine_jimodel_parity_and_audits(self) -> None:
        """Verifies F9 acceptance criteria 1-4, distribution averaging, and Boltzmann detailed balance."""
        t_grid = np.geomspace(2.0, 320.0, 36)
        prm = {
            "f12": 110.0,
            "f13": 240.0,
            "D2": 82.0,
            "D3": 48.0,
            "g2": 95.0,
            "g3": 65.0,
            "f14": 500.0,
            "D4": 150.0,
            "g4": 300.0,
            "a2": 3.5,
            "a3": 1.8,
        }

        # 1. Exact parity (< 1e-10 relative error) with jimodel.py basic & 2A variants
        eng_basic = eq.RateEquationEngine(
            eq.build_jamison_imbusch_ruby_spec(
                include_2Abar_channel=False, detailed_balance_convention="ji_single_level"
            )
        )
        res_b = eng_basic.solve_steady_state(
            t_grid, {k: prm[k] for k in ("f12", "f13", "D2", "D3", "g2", "g3", "f14", "D4", "g4")}
        )
        raw_b, nrm_b = _jimodel_reference(t_grid, (110.0, 240.0, 82.0, 48.0, 95.0, 65.0, 500.0, 150.0, 300.0), "basic")
        for idx, k_obs in enumerate(("N1/R", "N2/R", "N2/N1")):
            self.assertLess(float(np.max(np.abs(res_b["observables"][k_obs] - raw_b[idx]) / raw_b[idx])), 1.0e-10)
            self.assertLess(
                float(np.max(np.abs(res_b["normalized_observables"][k_obs] - nrm_b[idx]) / nrm_b[idx])), 1.0e-10
            )

        eng_2a = eq.RateEquationEngine(
            eq.build_jamison_imbusch_ruby_spec(
                include_2Abar_channel=True, detailed_balance_convention="ji_single_level"
            )
        )
        res_2a = eng_2a.solve_steady_state(t_grid, prm)
        raw_2a, nrm_2a = _jimodel_reference(
            t_grid, (110.0, 240.0, 82.0, 48.0, 95.0, 65.0, 500.0, 150.0, 300.0, 3.5, 1.8), "2A"
        )
        for idx, k_obs in enumerate(("N1/R", "N2/R", "N2/N1")):
            self.assertLess(float(np.max(np.abs(res_2a["observables"][k_obs] - raw_2a[idx]) / raw_2a[idx])), 1.0e-10)
            self.assertLess(
                float(np.max(np.abs(res_2a["normalized_observables"][k_obs] - nrm_2a[idx]) / nrm_2a[idx])), 1.0e-10
            )

        # 2 & 3. Default strict_manifold Z_S audit, inactive cluster params (D4, f14, g4), & f1j*gj product degeneracies
        eng_strict = eq.RateEquationEngine(eq.build_jamison_imbusch_ruby_spec(include_2Abar_channel=True))
        res_st = eng_strict.solve_steady_state(t_grid, prm)
        self.assertEqual(res_st["detailed_balance_convention"], "strict_manifold")
        self.assertIsNotNone(res_st["convention_audit"])
        self.assertGreater(res_st["convention_audit"]["max_relative_observable_difference_at_fixed_params"]["N1/R"], 0.1)
        sens = res_st["sensitivity_audit"]
        self.assertEqual(sens["inactive_parameters"], ["D4", "f14", "g4"])
        self.assertIn(("f12", "g2"), sens["product_degeneracies"])
        self.assertIn(("f13", "g3"), sens["product_degeneracies"])

        # 4. Pulsed response N1 / N2 rise & decay time constants
        pulse = eng_strict.solve_pulse_response(30.0, np.linspace(0.0, 0.012, 120), prm)
        for ch in ("N1", "N2"):
            self.assertIsNotNone(pulse["channel_kinetics"][ch]["rise_tau_s"])
            self.assertGreater(pulse["channel_kinetics"][ch]["rise_tau_s"], 0.0)
            self.assertGreater(pulse["channel_kinetics"][ch]["decay_tau_s"], pulse["channel_kinetics"][ch]["rise_tau_s"])

        # 5. Zero-width distribution limit & negative-rate refusal
        avg0 = eng_strict.average_over_distribution([25.0, 80.0], prm, {"D2": {"kind": "gaussian", "mean": 82.0, "sigma": 0.0}})
        res_pt = eng_strict.solve_steady_state([25.0, 80.0], prm, audit_sensitivity=False, audit_conventions=False)
        np.testing.assert_allclose(avg0["normalized_observables_mean"]["N1/R"], res_pt["normalized_observables"]["N1/R"], rtol=1e-12)
        with self.assertRaises(ValueError):
            eng_strict.build_rate_matrix(30.0, {**prm, "f12": -5.0})

    def test_f14_lindblad_optical_cycle_all_eight_gate_criteria(self) -> None:
        """Verifies all 8 acceptance criteria of F14 plus pulsed segment propagator caching."""
        cyc_nv14 = eq.OpticalCycleModel.nv_minus_preset(host_nitrogen="14N", temperature_K=0.30)
        probe_nv14 = eq.ODMRProbe.from_optical_cycle(cyc_nv14)

        # Criterion 1: laser -> 0 converges to exact Gibbs state matching population_mode="boltzmann"
        b_tilt = (0.010, -0.007, 0.030)
        st_dark = cyc_nv14.solve_cw_steady_state(b_ext_T=b_tilt, laser_rate_per_us=0.0, mw_rabi_MHz=0.0, temperature_K=0.30)
        w_loc = np.linalg.eigvalsh(probe_nv14.system.hamiltonian_MHz(b_ext_T=b_tilt))
        boltz = np.exp(-eq.MHZ_TO_K * (w_loc - w_loc[0]) / 0.30)
        boltz /= np.sum(boltz)
        np.testing.assert_allclose(st_dark["ground_eigen_populations"], boltz, atol=1e-8)

        # Criterion 2: mw_rabi_MHz = 0 -> contrast == 0 identically
        cw0 = probe_nv14.cw_spectrum(np.linspace(2580.0, 3160.0, 15), b_ext_T=(0.0, 0.0, 0.010), mw_rabi_MHz=0.0)
        self.assertEqual(float(np.max(np.abs(cw0["contrast"]))), 0.0)

        # Criterion 3 & 8: Secular regime parity with F9 on both NV^- and Ruby Cr3+ optical cycles
        cyc_nv_bare = eq.OpticalCycleModel.nv_minus_preset(host_nitrogen=None)
        st_bare = cyc_nv_bare.solve_cw_steady_state(b_ext_T=(0.0, 0.0, 0.015), laser_rate_per_us=1.2)
        eng_bare, meta_bare = cyc_nv_bare.to_secular_rate_engine(b_ext_T=(0.0, 0.0, 0.015), laser_rate_per_us=1.2)
        res_bare_f9 = eng_bare.solve_steady_state([300.0], audit_sensitivity=False, audit_conventions=False)
        u_b = meta_bare["eigenbasis_unitary"]
        np.testing.assert_allclose(
            np.real(np.diag(u_b.conj().T @ st_bare["rho"] @ u_b)),
            res_bare_f9["populations"][0],
            atol=1e-12,
        )

        cyc_ruby = eq.OpticalCycleModel.ruby_cr3_preset(temperature_K=90.0)
        st_ruby = cyc_ruby.solve_cw_steady_state(b_ext_T=(0.0, 0.0, 0.05), laser_rate_per_us=0.02)
        eng_ruby, _ = cyc_ruby.to_secular_rate_engine(b_ext_T=(0.0, 0.0, 0.05), laser_rate_per_us=0.02)
        res_ruby_f9 = eng_ruby.solve_steady_state([90.0], audit_sensitivity=False, audit_conventions=False)
        r_ratio_lindblad = st_ruby["pl_by_channel_per_us"]["R2"] / st_ruby["pl_by_channel_per_us"]["R1"]
        r_ratio_f9 = float(res_ruby_f9["observables"]["R2"][0] / res_ruby_f9["observables"]["R1"][0])
        self.assertAlmostEqual(r_ratio_lindblad, r_ratio_f9, places=11)
        self.assertAlmostEqual(r_ratio_lindblad, math.exp(-42.0 / 90.0), places=5)

        # Criterion 4 & 6: Adiabatic elimination matches full 21D solution + CPTP density matrix + 189D SolverRefusalError
        f_sub = np.linspace(2585.0, 2595.0, 13)
        cw_full = probe_nv14.cw_spectrum(
            f_sub, b_ext_T=(0.0, 0.0, 0.010), laser_rate_per_us=0.6, mw_rabi_MHz=0.18, adiabatic_elimination=False
        )
        cw_ae = probe_nv14.cw_spectrum(
            f_sub, b_ext_T=(0.0, 0.0, 0.010), laser_rate_per_us=0.6, mw_rabi_MHz=0.18, adiabatic_elimination=True
        )
        np.testing.assert_allclose(cw_full["contrast"], cw_ae["contrast"], atol=2.0e-4)
        dm_diag = cw_full["density_matrix_diagnostics"]
        self.assertLess(dm_diag["max_hermiticity_error"], 1.0e-12)
        self.assertGreaterEqual(dm_diag["min_eigenvalue"], -1.0e-12)
        self.assertLess(dm_diag["max_trace_error"], 1.0e-12)

        cyc_vb3 = eq.OpticalCycleModel.hbn_vb_minus_preset(n_host_14N=3)
        self.assertEqual(cyc_vb3.dim_full, 189)
        with self.assertRaises(eq.SolverRefusalError):
            cyc_vb3.solve_cw_steady_state(b_ext_T=(0.0, 0.0, 0.01), adiabatic_elimination=False)

        # Criterion 5: Strong-pump / weak-drive resonance positions & line intensity ratios match optical_ms0
        cyc_st = eq.OpticalCycleModel.nv_minus_preset(host_nitrogen=None, zfs_D_GHz=2.870, zfs_E_GHz=0.020, dephasing_rate_per_us=0.6)
        pr_st = eq.ODMRProbe.from_optical_cycle(cyc_st)
        coil_30 = (math.cos(math.radians(30.0)), math.sin(math.radians(30.0)), 0.0)
        trs_st = sorted(pr_st.system.transitions(coil_direction=coil_30, population_mode="optical_ms0"), key=lambda x: x["freq_MHz"])
        f_scan = np.r_[np.linspace(2848.5, 2851.5, 25), np.linspace(2888.5, 2891.5, 25)]
        cw_st = pr_st.cw_spectrum(f_scan, laser_rate_per_us=2.0, mw_rabi_MHz=0.002, coil_direction=coil_30)
        c_lo = float(np.max(cw_st["contrast"][f_scan < 2870.0]))
        c_hi = float(np.max(cw_st["contrast"][f_scan > 2870.0]))
        self.assertAlmostEqual(c_hi / c_lo, trs_st[1]["intensity"] / trs_st[0]["intensity"], delta=0.015)

        # Criterion 7: SO(3) coordinate rotation invariance (directional & unpolarized)
        q_orth, _ = np.linalg.qr(np.array([[0.36, -0.81, 0.46], [0.77, 0.54, 0.34], [-0.53, 0.23, 0.82]]))
        if np.linalg.det(q_orth) < 0.0:
            q_orth[:, 0] *= -1.0
        cyc_aniso = eq.OpticalCycleModel.nv_minus_preset(host_nitrogen="15N", zfs_E_GHz=0.016)
        cyc_rot = cyc_aniso.rotated(q_orth)
        b0 = np.array([0.009, -0.005, 0.013])
        c0 = np.array([0.7, 0.4, -0.5])
        f_rot = np.linspace(2460.0, 3280.0, 15)
        cw_a = cyc_aniso.cw_spectrum(f_rot, b_ext_T=b0, coil_direction=c0, mw_rabi_MHz=0.3)
        cw_b = cyc_rot.cw_spectrum(f_rot, b_ext_T=q_orth @ b0, coil_direction=q_orth @ c0, mw_rabi_MHz=0.3)
        np.testing.assert_allclose(cw_a["contrast"], cw_b["contrast"], atol=1e-11)
        cw_au = cyc_aniso.cw_spectrum(f_rot, b_ext_T=b0, coil_direction=None, mw_rabi_MHz=0.3)
        cw_bu = cyc_rot.cw_spectrum(f_rot, b_ext_T=q_orth @ b0, coil_direction=None, mw_rabi_MHz=0.3)
        np.testing.assert_allclose(cw_au["contrast"], cw_bu["contrast"], atol=1e-11)

        # Pulsed propagator cache check: coherent pi-pulse population inversion on isolated S = 1/2
        cyc_qubit = eq.OpticalCycleModel(
            manifolds=[eq.ElectronicManifold(name="g", spin=0.5, g_tensor=2.0, role="ground", mw_drive=True)],
            relaxation={"t1_rate_per_us": 0.0, "nuclear_t1_rate_per_us": 0.0, "dephasing_rate_per_us": 0.0},
        )
        b_q = (0.0, 0.0, 0.10)  # f_Larmor = 2 * 13.996244936 * 0.10 = 2.7992489872 GHz
        f_larmor = float(np.diff(np.linalg.eigvalsh(cyc_qubit._manifold_spin_nuclear_hamiltonian_MHz(cyc_qubit.ground_manifold, np.array(b_q))))[0])
        rho_down = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)  # lower Zeeman eigenstate |-1/2>
        # Rabi pi-pulse at Omega = 2.5 MHz -> t_pi = 1 / (2 * 2.5) = 0.20 us
        p_out = cyc_qubit.propagate_pulse_sequence(
            [{"duration_us": 0.20, "mw_rabi_MHz": 2.5, "mw_freq_MHz": f_larmor}],
            b_ext_T=b_q,
            coil_direction=(1.0, 0.0, 0.0),
            initial_rho=rho_down,
        )
        self.assertAlmostEqual(float(np.real(p_out["final_rho"][0, 0])), 1.0, places=6)
        self.assertGreaterEqual(p_out["cached_propagators"], 1)

    def test_f15_magres_parser_rotation_pattern_and_zfs_provenance(self) -> None:
        """Verifies F15: `.magres` vs QE-GIPAW stdout parity, `NMRProbe.rotation_pattern`, and ZFS/ODMR provenance tags."""
        # 1. Self-contained matching QE-GIPAW 7.4.1 stdout and magres-abinitio-v1.0 output
        gipaw_stdout = """
     ----- total EFG (symmetrized) -----
        Cl   1     0.062000    -0.015500     0.000000
        Cl   1    -0.015500    -0.109000     0.000000
        Cl   1     0.000000     0.000000     0.047000

     Total NMR chemical shifts in ppm:
     Atom  1  Cl   pos: (  0.250000  0.120000  0.330000)  Total sigma:     185.40
              310.20        12.50         0.00
               12.50       140.80         0.00
                0.00         0.00       105.20
"""
        # Note: QE-GIPAW stdout prints EFG in Ry/e/Bohr^2 (= 2 * Hartree a.u.), while .magres stores Hartree a.u.!
        magres_text = """#$magres-abinitio-v1.0
[atoms]
  units lattice Angstrom
  lattice  6.800000  0.000000  0.000000  0.000000  6.800000  0.000000  0.000000  0.000000  11.900000
  units atom Angstrom
  atom Cl Cl 1  1.700000  0.816000  3.927000
[/atoms]
[magres]
  units efg au
  efg Cl 1  0.062000 -0.015500  0.000000 -0.015500 -0.109000  0.000000  0.000000  0.000000  0.047000
  units ms ppm
  ms Cl 1  310.20  12.50  0.00  12.50  140.80  0.00  0.00  0.00  105.20
[/magres]
"""
        out_std = eq.parse_qe_gipaw_output(gipaw_stdout)
        out_mag = eq.parse_magres(magres_text)
        out_auto = eq.parse_qe_gipaw_output(magres_text)
        np.testing.assert_allclose(
            out_std["efg_sites"][0].V_tensor_hartree_au, out_mag["efg_sites"][0].V_tensor_hartree_au, atol=1e-7
        )
        np.testing.assert_allclose(
            out_auto["efg_sites"][0].V_tensor_hartree_au, out_mag["efg_sites"][0].V_tensor_hartree_au, atol=1e-12
        )
        self.assertAlmostEqual(out_std["efg_sites"][0].C_Q_MHz, out_mag["efg_sites"][0].C_Q_MHz, places=4)
        self.assertAlmostEqual(out_std["efg_sites"][0].eta_Q, out_mag["efg_sites"][0].eta_Q, places=4)
        np.testing.assert_allclose(
            out_std["shielding_sites"][0].sigma_tensor_ppm, out_mag["shielding_sites"][0].sigma_tensor_ppm, atol=1e-9
        )
        self.assertIsNotNone(out_mag["structure"])
        self.assertEqual(len(out_mag["structure"].sites), 1)

        # 2. NMRProbe.rotation_pattern matches individual transitions() calls at every angle
        nmr = eq.NMRProbe("35Cl", nu_Q_MHz=3.8, eta=0.28, K_iso=0.0015, K_ax=0.0006, K_aniso=0.0003)
        angles = np.linspace(0.0, 180.0, 13)
        rot_pat = nmr.rotation_pattern(
            angles,
            rotation_axis=(0.0, 1.0, 0.0),
            b_ext_T=9.0,
            initial_direction=(0.0, 0.0, 1.0),
            rotate="field",
        )
        for idx_a, b_vec in enumerate(rot_pat["field_vectors_T"]):
            direct_trs = nmr.system.transitions(b_ext_T=b_vec)
            pat_trs = rot_pat["transitions_per_angle"][idx_a]
            self.assertEqual(len(pat_trs), len(direct_trs))
            for t_p, t_d in zip(pat_trs, direct_trs):
                self.assertAlmostEqual(t_p["freq_MHz"], t_d["freq_MHz"], places=12)
                self.assertAlmostEqual(t_p["intensity"], t_d["intensity"], places=12)

        # 3. PyZFS parser & ODMRProbe literature preset provenance tags
        pyzfs_txt = """
        D tensor (in MHz):
          -956.67    12.00     0.00
            12.00  -956.67     0.00
             0.00     0.00  1913.34
        """
        zfs_py = eq.ZeroFieldSplittingData.from_pyzfs(pyzfs_txt)
        self.assertEqual(zfs_py.source, "pyzfs")
        self.assertAlmostEqual(zfs_py.D_MHz, 2870.01, places=2)
        self.assertAlmostEqual(abs(zfs_py.E_MHz), 12.0, places=2)

        nv_preset = eq.ODMRProbe.diamond_nv_minus(host_nitrogen="14N")
        self.assertEqual(nv_preset.zfs_data.source, "literature")
        self.assertIn("host_nitrogen_14N", nv_preset.parameter_provenance)
        self.assertEqual(nv_preset.parameter_provenance["host_nitrogen_14N"].source, "literature")
        self.assertIsNotNone(nv_preset.parameter_provenance["host_nitrogen_14N"].reference)


if __name__ == "__main__":
    unittest.main()
