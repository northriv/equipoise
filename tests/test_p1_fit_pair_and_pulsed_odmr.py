# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Stage-P1 Gate Verification Suite for Ruby Optical Spectroscopy & Open-System NMR/ODMR Extensions:
  - F12: `load_dataset` / `LoadedDataset` declarative CSV + JSON manifest ingestion, Edlén (1966)
         standard-air <-> vacuum wavenumber conversion, mandatory medium audit, binary-format &
         bare-CSV rejection, saturation/direction row exclusion, and `assumption_checklist` flow.
  - F6:  `run_declarative_fit`, `FitCertificate`, `FitRefusalError`, and `fit_rotation_pattern_tensors`:
         (1) Recovers a 9-parameter, 3-dataset joint calibration (shared `T0`) from synthetic data
             within uncertainty; an optional external real-data gate runs when
             `EQUIPOISE_F6_GATE_MODULE` points to a module providing `build_gate()`,
         (2) Automatically detects `f12 * g2` product degeneracy in F9's 20 K-normalized JI model,
         (3) Refuses (`FitRefusalError`) fitting 6 free `d^3` parameters `(B, C, Dq, v, v', zeta)`
             from only `(R1, R2)` (2 points), plus symmetry-label-matched level fitting,
         (4) Simultaneously fits global parameters and per-sweep (`scope='per_dataset'`) multiplier
             `alpha` & temperature offset `dT`,
         (5) Reconstructs `K` and `nu_Q` `3x3` tensors from synthetic `35Cl` single-crystal NMR
             rotation patterns and reports all unidentifiable component combinations on 1-axis data.
  - F7:  `RubyPairModel` & `RubyPairRegistry` (`1nn`–`4nn`, `N1`, `N2`):
         (1) Exact Landé interval rule `E(S) = (J/2)[S(S+1) - 15/2]` at `j = D = 0` and exact
             `Delta S = 0` selection rule (`S in {1, 2}`),
         (2) Fits Imbusch (1967) pair ground intervals and synthetic `N1_c` / `N2_c` air
             wavelengths, plus `F9` `acceptor_thermal_factor`
             integration (§1.1 candidate (b)).
  - F16: Declarative pulse-sequence layer (`pulsed_odmr.py`) & `ODMRProbe.run_pulse_protocol` /
         `estimate_sensitivity`:
         - Isolated-spin resonant & detuned Rabi oscillations and detuned damped Hahn echo match
           exact analytical formulas,
         - Declarative Ramsey, `CPMG-4`, `XY4-4`, `XY8-8`, `T_1` relaxometry, zero-field & GSLAC
           `NV^-` pulsed ODMR, and shot-noise-limited magnetometry sensitivity `eta_B` comparison.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest

import numpy as np

_SRC_ROOT = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

import equipoise as eq


# Synthetic joint-calibration truth for F6 criterion 1 (arbitrary, physically plausible values).
_SYNTH_CALIB_PARAMS = {
    "p1": 0.60,
    "a1": 5.0,
    "B1": 30.0,
    "D1": 180.0,
    "p2": 0.45,
    "a2": 12.0,
    "B2": 8.0,
    "D2": 90.0,
    "T0": 3.0,
}


def _synth_g(T: np.ndarray, p: float, a: float, B: float, D: float, T0: float) -> np.ndarray:
    """Generic two-channel form g(T) = T_eff^p e^{-a/T_eff} / (1 + B e^{-D/T_eff}), T_eff = sqrt(T^2 + T0^2)."""
    t_eff = np.hypot(np.asarray(T, dtype=np.float64), T0)
    return t_eff ** p * np.exp(-a / t_eff) / (1.0 + B * np.exp(-D / t_eff))


def _synth_f1_norm20(T: np.ndarray, p: dict) -> np.ndarray:
    a = (p["p1"], p["a1"], p["B1"], p["D1"], p["T0"])
    return _synth_g(T, *a) / _synth_g(20.0, *a)


def _synth_f2_norm20(T: np.ndarray, p: dict) -> np.ndarray:
    a = (p["p2"], p["a2"], p["B2"], p["D2"], p["T0"])
    return _synth_g(T, *a) / _synth_g(20.0, *a)


def _synth_f21_norm20(T: np.ndarray, p: dict) -> np.ndarray:
    return _synth_f2_norm20(T, p) / _synth_f1_norm20(T, p)


# Optional external real-data F6 gate. The module (kept outside this repository) must define
# `build_gate() -> {"spec": run_declarative_fit spec, "reference": {"params", "se", "band_rms"}, "n_data": int}`.
_F6_GATE_MODULE = os.environ.get("EQUIPOISE_F6_GATE_MODULE", "").strip()


def _load_external_f6_gate() -> dict:
    import importlib.util

    mod_spec = importlib.util.spec_from_file_location("_equipoise_external_f6_gate", _F6_GATE_MODULE)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return mod.build_gate()


class TestP1FitPairAndPulsedODMR(unittest.TestCase):
    def test_f12_dataset_loader_edlen_air_vacuum_and_exclusions(self) -> None:
        """Verifies F12: Edlén (1966) air/vacuum conversion, format/medium guards, exclusions, and checklist."""
        # Standard ruby R1 air wavelength 694.30 nm -> vacuum ~694.4915 nm (~14399.02 cm^-1)
        wn_r1 = eq.wavelength_nm_to_vacuum_cm_inv(694.30, medium="air")
        self.assertAlmostEqual(wn_r1, 14399.024, delta=0.02)
        lam_back = eq.vacuum_cm_inv_to_wavelength_nm(wn_r1, medium="air")
        self.assertAlmostEqual(lam_back, 694.30, places=9)
        lam_vac = eq.vacuum_cm_inv_to_wavelength_nm(wn_r1, medium="vacuum")
        self.assertAlmostEqual(lam_vac - 694.30, 0.1916, delta=0.005)

        # Must refuse unspecified optical medium
        with self.assertRaises(ValueError):
            eq.wavelength_nm_to_vacuum_cm_inv(694.30, medium=None)
        with self.assertRaises(ValueError):
            eq.vacuum_cm_inv_to_wavelength_nm(14400.0, medium="")

        # Must reject binary/spreadsheet formats and bare CSV without manifest
        for bad_path in ("data.xlsx", "data.xls", "data.pkl", "data.parquet", "bare_sweep.csv"):
            with self.assertRaises(ValueError):
                eq.load_dataset(bad_path)

        # Must refuse manifest declaring wavelength in nm without air/vacuum medium
        with self.assertRaises(ValueError):
            eq.load_dataset({"name": "ambiguous_nm", "wavelength": "nm", "csv_text": "T_K,wl\n10.0,694.3"})

        # Declarative CSV + manifest with saturation & direction filtering
        csv_body = "\n".join(
            [
                "T_K,direction,R1_area,R2_area,N1_area,N2_area,N2_val",
                "4.2,tdown,100.0,0.01,12.0,8.0,1500.0",
                "20.0,tdown,95.0,11.0,25.0,30.0,3200.0",
                "20.0,tup,94.0,11.0,24.8,29.5,3100.0",
                "60.0,tdown,70.0,35.0,40.0,45.0,14500.0",
            ]
        )
        ds = eq.load_dataset(
            {
                "name": "sweep_manifest",
                "csv_text": csv_body,
                "intensity": "area (Voigt integral)",
                "T_K": "T_K (sample Cernox)",
                "wavelength": "air_nm",
                "normalization": "20K",
                "direction": "tdown のみ",
                "power": "0.5 mW",
                "units": {"T_K": "K"},
                "exclude": {"saturated": "N2_val > 10000"},
            }
        )
        self.assertEqual(ds.n_rows_raw, 4)
        self.assertEqual(ds.n_rows_kept, 2)
        self.assertEqual(ds.n_rows_excluded, 2)
        self.assertEqual(ds.excluded_breakdown.get("saturated"), 1)
        np.testing.assert_allclose(ds.column_array("T_K"), np.array([4.2, 20.0]))
        chk_params = {c["parameter"] for c in ds.assumption_checklist}
        self.assertIn("dataset_convention:intensity", chk_params)
        self.assertIn("dataset_convention:wavelength", chk_params)
        self.assertIn("dataset_convention:normalization", chk_params)

    @unittest.skipUnless(
        _F6_GATE_MODULE and os.path.isfile(_F6_GATE_MODULE),
        "set EQUIPOISE_F6_GATE_MODULE to an external real-data gate module to run this F6 check",
    )
    def test_f6_external_real_data_gate(self) -> None:
        """F6 gate on external real data: refit reproduces the reference parameters, SEs, and band RMS."""
        gate = _load_external_f6_gate()
        ref = gate["reference"]
        cert = eq.run_declarative_fit(gate["spec"])
        self.assertTrue(cert.converged)
        self.assertEqual(cert.n_data, gate["n_data"])
        for k, v_ref in ref["params"].items():
            se_ref = ref["se"][k]
            self.assertLessEqual(abs(cert.parameters[k] - v_ref), 0.05 * se_ref, msg=f"param {k}")
            self.assertAlmostEqual(cert.standard_errors[k] / se_ref, 1.0, delta=0.01, msg=f"SE {k}")
        for ds, bands in ref.get("band_rms", {}).items():
            for band, v_ref in bands.items():
                self.assertAlmostEqual(cert.band_rms_by_dataset[ds][band], v_ref, delta=1.0e-3, msg=f"{ds} {band}")

    def test_f6_calib_reproduction_degeneracy_refusals_multisweep_and_nmr_inversion(self) -> None:
        """Verifies all 5 acceptance criteria of F6 (`run_declarative_fit` & `fit_rotation_pattern_tensors`)."""
        # Criterion 1 (synthetic): 3-dataset joint calibration with a shared T0 recovers the truth within 3 SE
        t_grid = np.geomspace(1.85, 295.0, 301)
        y1_ref = _synth_f1_norm20(t_grid, _SYNTH_CALIB_PARAMS)
        y2_ref = _synth_f2_norm20(t_grid, _SYNTH_CALIB_PARAMS)
        rng = np.random.default_rng(20261211)
        y1_obs = y1_ref * np.exp(rng.normal(0.0, 0.012, size=t_grid.size))
        y2_obs = y2_ref * np.exp(rng.normal(0.0, 0.012, size=t_grid.size))
        y3_obs = y2_obs / y1_obs

        calib_spec_params = {
            "p1": {"init": 0.50, "min": 0.05, "max": 2.5},
            "a1": {"init": 3.0, "min": 0.0, "max": 50.0},
            "B1": {"init": 15.0, "min": 0.1, "max": 500.0},
            "D1": {"init": 150.0, "min": 10.0, "max": 600.0},
            "p2": {"init": 0.35, "min": 0.05, "max": 2.5},
            "a2": {"init": 8.0, "min": 0.0, "max": 50.0},
            "B2": {"init": 5.0, "min": 0.1, "max": 500.0},
            "D2": {"init": 70.0, "min": 10.0, "max": 600.0},
            "T0": {"init": 2.0, "min": 0.3, "max": 15.0},
        }
        cert_cal = eq.run_declarative_fit(
            {
                "parameters": calib_spec_params,
                "datasets": [
                    {"name": "N1/(R1+R2)", "x": t_grid, "y": y1_obs, "model": _synth_f1_norm20},
                    {"name": "N2/(R1+R2)", "x": t_grid, "y": y2_obs, "model": _synth_f2_norm20},
                    {"name": "N2/N1", "x": t_grid, "y": y3_obs, "model": _synth_f21_norm20},
                ],
                "residual": {"mode": "log", "cov_scaling": "mean"},
            }
        )
        self.assertTrue(cert_cal.converged)
        self.assertEqual(cert_cal.n_free, 9)
        for k, v_true in _SYNTH_CALIB_PARAMS.items():
            tol = 3.0 * cert_cal.standard_errors[k]
            self.assertLessEqual(abs(cert_cal.parameters[k] - v_true), tol, msg=f"calib mismatch on {k}")
        self.assertIn("20-60", cert_cal.band_rms_by_dataset["N1/(R1+R2)"])

        # Criterion 2: Auto-detect `f12 * g2` product degeneracy in F9's 20 K-normalized JI model
        ji_eng = eq.RateEquationEngine(eq.build_jamison_imbusch_ruby_spec(normalize_at_K=20.0))
        t_ji = np.geomspace(2.0, 250.0, 36)
        ji_prm = {
            "D2": 215.0, "D3": 100.0, "D4": 400.0,
            "f12": 1200.0, "f13": 500.0, "f14": 1.0e4,
            "a2": 0.4, "a3": 0.2, "g2": 25.0, "g3": 15.0, "g4": 10.0,
        }
        y_ji = ji_eng.solve_steady_state(t_ji, ji_prm, audit_sensitivity=False, audit_conventions=False)[
            "normalized_observables"
        ]["N1/R"]
        with self.assertRaises(eq.FitRefusalError) as ctx_deg:
            eq.run_declarative_fit(
                {
                    "parameters": {
                        **{k: {"init": v, "fixed": True} for k, v in ji_prm.items() if k not in ("f12", "g2", "D2")},
                        "f12": {"init": 1200.0, "min": 1.0},
                        "g2": {"init": 25.0, "min": 0.01},
                        "D2": {"init": 215.0, "min": 20.0},
                    },
                    "datasets": [{"name": "JI_N1_R", "x": t_ji, "y": y_ji, "model": ji_eng, "observable": "N1/R"}],
                    "residual": "log",
                }
            )
        self.assertIn(("f12", "g2"), ctx_deg.exception.diagnostics["product_degeneracies"])
        self.assertTrue(
            any(p in ("f12", "g2") for p in ctx_deg.exception.diagnostics["suggested_parameters_to_fix"])
        )

        # Criterion 3: Refuse fitting 6 free d^3 parameters (B, C, Dq, v, v', zeta) from only (R1, R2) (2 points)
        ds_r12 = eq.load_dataset(
            {
                "name": "ruby_R1_R2",
                "unit": "cm-1",
                "levels": [
                    {"label": "2E(Ebar)", "value": 14418.0},
                    {"label": "2E(2Abar)", "value": 14447.0},
                ],
            }
        )
        with self.assertRaises(eq.FitRefusalError) as ctx_ud:
            eq.run_declarative_fit(
                {
                    "parameters": {
                        "ten_Dq": {"init": 2230.0},
                        "racah_B": {"init": 80.0},
                        "racah_C": {"init": 385.0},
                        "trigonal_v": {"init": 95.0},
                        "trigonal_v_prime": {"init": 50.0},
                        "soc": {"init": 21.0},
                    },
                    "datasets": [
                        {"name": "R_lines", "data": ds_r12, "model": {"shell": "d3", "energy_unit": "meV"}}
                    ],
                }
            )
        self.assertEqual(ctx_ud.exception.diagnostics["reason"], "underdetermined_n_data_lt_n_free")
        self.assertEqual(ctx_ud.exception.diagnostics["n_data"], 2)
        self.assertEqual(ctx_ud.exception.diagnostics["n_free"], 6)

        # Criterion 4: Global + per-sweep (`scope='per_dataset'`) simultaneous fit
        t_sw = np.linspace(6.0, 110.0, 28)
        rows_csv = ["T_K,sweep,y"]
        for sw_nm, al_v, dt_v in (("s1", 1.0, 0.0), ("s2", 1.42, 1.15), ("s3", 0.74, -0.85)):
            y_sw = al_v * (1.0 + 2.6 * np.exp(-90.0 / (t_sw + dt_v)))
            for tv, yv in zip(t_sw, y_sw):
                rows_csv.append(f"{tv:.4f},{sw_nm},{yv:.10f}")
        ds_sw = eq.load_dataset({"name": "sweeps", "csv_text": "\n".join(rows_csv), "T_K": "T_K"})
        cert_sw = eq.run_declarative_fit(
            {
                "parameters": {
                    "A_g": {"init": 2.0, "min": 0.1, "max": 20.0},
                    "D_g": {"init": 70.0, "min": 5.0, "max": 300.0},
                    "alpha": {"init": 1.0, "min": 0.1, "max": 5.0, "scope": "per_dataset"},
                    "dT": {"init": 0.0, "min": -4.0, "max": 4.0, "scope": "per_dataset"},
                },
                "datasets": [
                    {
                        "name": "multi",
                        "data": ds_sw,
                        "group_col": "sweep",
                        "x_col": "T_K",
                        "y_col": "y",
                        "model": lambda T, p: p["alpha"] * (1.0 + p["A_g"] * np.exp(-p["D_g"] / (T + p["dT"]))),
                    }
                ],
            }
        )
        self.assertAlmostEqual(cert_sw.parameters["A_g"], 2.6, places=4)
        self.assertAlmostEqual(cert_sw.parameters["D_g"], 90.0, places=3)
        self.assertAlmostEqual(cert_sw.parameters["alpha[s2]"], 1.42, places=4)
        self.assertAlmostEqual(cert_sw.parameters["dT[s2]"], 1.15, places=3)
        self.assertAlmostEqual(cert_sw.parameters["alpha[s3]"], 0.74, places=4)
        self.assertAlmostEqual(cert_sw.parameters["dT[s3]"], -0.85, places=3)

        # Criterion 5: Single-crystal 35Cl NMR rotation-pattern tensor inversion & 1-axis unidentifiability audit
        k_true = np.array([[0.0018, 0.0004, -0.0003], [0.0004, -0.0011, 0.0005], [-0.0003, 0.0005, 0.0032]])
        q_true = np.array([[-0.32, 0.11, -0.07], [0.11, -0.16, 0.05], [-0.07, 0.05, 0.48]])
        pr_true = eq.NMRProbe("35Cl", knight_shift_tensor=k_true, nu_Q_tensor_MHz=q_true)
        angs = np.linspace(0.0, 165.0, 12)
        sweeps_3ax = []
        for nm_a, ax_v, id_v in (
            ("rz", (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            ("rx", (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ("ry", (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ):
            rp = pr_true.rotation_pattern(angs, rotation_axis=ax_v, initial_direction=id_v, b_ext_T=9.0)
            fm = np.array(
                [
                    sorted(float(t["freq_MHz"]) for t in sorted(trs, key=lambda d: -float(d["intensity"]))[:3])
                    for trs in rp["transitions_per_angle"]
                ]
            )
            sweeps_3ax.append(
                {
                    "name": nm_a,
                    "angles_deg": angs,
                    "rotation_axis": ax_v,
                    "initial_direction": id_v,
                    "b_ext_T": 9.0,
                    "frequencies_MHz": fm,
                }
            )
        inv_full = eq.fit_rotation_pattern_tensors("35Cl", sweeps_3ax, enforce_traceless_nu_Q=True)
        np.testing.assert_allclose(inv_full["K_tensor"], k_true, atol=1.0e-5)
        np.testing.assert_allclose(inv_full["nu_Q_tensor_MHz"], q_true, atol=1.0e-3)
        self.assertEqual(len(inv_full["unidentifiable_combinations"]), 0)
        self.assertGreaterEqual(len(inv_full["discrete_ambiguities"]), 1)

        inv_1ax = eq.fit_rotation_pattern_tensors("35Cl", sweeps_3ax[:1], enforce_traceless_nu_Q=False)
        self.assertEqual(len(inv_1ax["unidentifiable_combinations"]), 6)
        self.assertAlmostEqual(inv_1ax["K_tensor"][0, 0], k_true[0, 0], places=4)
        self.assertAlmostEqual(inv_1ax["K_tensor"][1, 1], k_true[1, 1], places=4)
        self.assertAlmostEqual(inv_1ax["K_tensor"][0, 1], k_true[0, 1], places=4)

    def test_f7_phenomenological_cr_pair_lande_imbusch_and_f9_hook(self) -> None:
        """Verifies F7: Landé interval rule, 1nn-4nn presets, Imbusch interval & synthetic N1_c/N2_c fit, and F9 hook."""
        # Criterion 1: Exact Landé interval rule E(S) = (J/2)[S(S+1) - 15/2] at j = D = 0
        for j_ex in (44.6, -6.95):
            pm = eq.RubyPairModel({"pair_type": "lande", "J": j_ex, "j": 0.0, "D": 0.0, "Dg_exc": 0.0})
            counts = {0: 0, 1: 0, 2: 0, 3: 0}
            for row in pm.ground_levels():
                s_i = row["S_nearest"]
                counts[s_i] += 1
                e_lande = 0.5 * j_ex * (s_i * (s_i + 1) - 7.5)
                self.assertAlmostEqual(row["energy_cm_inv"], e_lande, places=11)
            self.assertEqual(counts, {0: 1, 1: 3, 2: 5, 3: 7})
            trs = pm.n_transitions(temperature_K=10.0, medium="air", min_weight=1.0e-12)
            self.assertEqual({t["ground_S"] for t in trs}, {1, 2})

        self.assertEqual(eq.RubyPairRegistry.list_presets(), ("1nn", "2nn", "3nn", "4nn"))

        # Criterion 2: Fit Imbusch (1967) ground interval + synthetic N1_c / N2_c air wavelengths (E0 = 14297 / 14122.5 cm^-1)
        ds_n2 = eq.load_dataset(
            {
                "name": "imbusch_4nn_N2",
                "unit": "cm-1",
                "levels": [
                    {"label": "N2_c", "value": 700.904, "unit": "nm", "medium": "air"},
                    {"label": "gnd(S=1)-gnd(S=2)", "value": 13.85, "unit": "cm-1"},
                ],
            }
        )
        cert_n2 = eq.run_declarative_fit(
            {
                "parameters": {
                    "E0": {"init": 14300.0, "min": 14000.0, "max": 14600.0},
                    "J": {"init": -5.0, "min": -30.0, "max": -0.5},
                },
                "datasets": [{"name": "N2", "data": ds_n2, "model": eq.RubyPairRegistry.get_model("4nn", j=0.0)}],
            }
        )
        self.assertLess(cert_n2.rms_residual, 1.0e-4)
        self.assertAlmostEqual(cert_n2.parameters["J"], -6.925, delta=0.05)

        t_amb = np.array([1.90, 10.05, 25.10, 50.20, 75.45])
        n1_c_amb = np.array([704.093, 704.093, 704.093, 704.093, 704.093])
        cert_n1 = eq.run_declarative_fit(
            {
                "parameters": {"E0": {"init": 14180.0, "min": 13900.0, "max": 14500.0}},
                "datasets": [
                    {
                        "name": "synthetic_N1_c",
                        "x": t_amb,
                        "y": n1_c_amb,
                        "model": eq.RubyPairRegistry.get_model("N1"),
                        "observable": "primary_line_nm_air",
                    }
                ],
            }
        )
        pred_n1 = eq.RubyPairRegistry.get_model("N1", E0=cert_n1.parameters["E0"]).predict_for_fit(
            t_amb, {}, observable="primary_line_nm_air"
        )
        np.testing.assert_allclose(pred_n1, n1_c_amb, atol=0.005)

        # F9 RateEquationEngine integration via acceptor_thermal_factor (§1.1 candidate (b))
        ji_spec = eq.build_jamison_imbusch_ruby_spec(normalize_at_K=20.0)
        m4 = eq.RubyPairRegistry.get_model("4nn")
        for tr in ji_spec["transfers"]:
            if tr["to"] == "pair4nn":
                tr["acceptor_thermal_factor"] = m4.acceptor_thermal_factor_callable(
                    allowed_spins=(1, 2), floor="c0_4nn"
                )
        eng = eq.RateEquationEngine(ji_spec)
        t_eval = np.array([2.0, 5.0, 10.0, 20.0, 50.0, 100.0])
        res_b = eng.solve_steady_state(
            t_eval,
            {
                "D2": 215.0, "D3": 100.0, "D4": 400.0,
                "f12": 1200.0, "f13": 800.0, "f14": 1.0e4,
                "a2": 0.3, "a3": 0.2, "g2": 20.0, "g3": 15.0, "g4": 10.0,
                "c0_4nn": 0.02,
            },
            audit_sensitivity=False,
        )
        r_n2 = res_b["normalized_observables"]["N2/R"]
        self.assertLess(float(r_n2[0]), 0.20)
        self.assertLess(float(r_n2[0]), float(r_n2[2]))
        self.assertLess(float(r_n2[2]), float(r_n2[3]))

    def test_f7_n1_n2_preset_spectroscopy_excited_manifold_and_inline_fit_cols(self) -> None:
        """Verifies corrected 3nn/N1 and 4nn/N2 presets, excited manifold hooks, solve_steady_state keys, and inline x_col/y_col."""
        # 1. 3nn / N1 preset ground levels & lowest Delta S=0 line (Powell et al., J. Appl. Phys. 37, 4973, 1966; Imbusch 1967; Kisliuk 1969)
        m3 = eq.RubyPairRegistry.get_model("3nn")
        g3 = m3.ground_levels()
        by_s3 = {
            s: float(np.mean([r["rel_energy_cm_inv"] for r in g3 if r["S_nearest"] == s]))
            for s in (0, 1, 2, 3)
        }
        # ref: Imbusch, Phys. Rev. 153, 326 (1967) Fig. 2; Kisliuk et al., Phys. Rev. 184, 367 (1969)
        self.assertAlmostEqual(by_s3[0], 0.0, delta=0.05)
        self.assertAlmostEqual(by_s3[1], 10.8, delta=0.1)
        self.assertAlmostEqual(by_s3[2], 33.2, delta=0.1)
        self.assertAlmostEqual(by_s3[3], 68.5, delta=0.1)
        self.assertEqual(m3.excited_levels()[0]["S_nearest"], 2)
        t3_main = max(m3.n_transitions(temperature_K=4.2, medium="air"), key=lambda d: d["emission_intensity"])
        self.assertEqual(t3_main["ground_S"], 2)
        # ref: Kisliuk et al., Phys. Rev. 184, 367 (1969): N1 = 704.06 nm air
        self.assertAlmostEqual(t3_main["wavelength_nm"], 704.06, delta=0.05)

        # 2. 4nn / N2 preset lowest excited S*=1 -> S=1 transition
        m4 = eq.RubyPairRegistry.get_model("4nn")
        self.assertEqual(m4.excited_levels()[0]["S_nearest"], 1)
        t4_main = max(m4.n_transitions(temperature_K=4.2, medium="air"), key=lambda d: d["emission_intensity"])
        self.assertEqual(t4_main["ground_S"], 1)
        # ref: Imbusch, Phys. Rev. 153, 326 (1967) Fig. 2: N2 = 700.89 nm air (S*=1 -> S=1)
        self.assertAlmostEqual(t4_main["wavelength_nm"], 700.89, delta=0.05)

        # 3. Excited-pair manifold hook in build_jamison_imbusch_ruby_spec & solve_steady_state observable aliases
        ji_exc = eq.build_jamison_imbusch_ruby_spec(
            normalize_at_K=20.0,
            f7_excited_models={"N2": "4nn"},
            zpl_window_cm_inv=2.0,
        )
        eng_exc = eq.RateEquationEngine(ji_exc)
        self.assertIn("D3", eng_exc.referenced_parameter_names())
        res_exc = eng_exc.solve_steady_state(
            np.array([10.0, 20.0, 80.0]),
            {
                "D2": 260.0, "D3": 170.0, "D4": 400.0,
                "f12": 1200.0, "f13": 800.0, "f14": 1.0e4,
                "a2": 0.3, "a3": 0.2, "g2": 20.0, "g3": 15.0, "g4": 10.0,
            },
            audit_sensitivity=False,
        )
        self.assertIn("raw_observables", res_exc)
        self.assertIn("effective_observables", res_exc)
        np.testing.assert_allclose(res_exc["raw_observables"]["N2/R"], res_exc["observables"]["N2/R"], atol=1.0e-14)
        np.testing.assert_allclose(
            res_exc["effective_observables"]["N2/R"], res_exc["normalized_observables"]["N2/R"], atol=1.0e-14
        )
        # definition: normalized observable at normalize_at_K = 20.0 K equals 1.0
        self.assertAlmostEqual(float(res_exc["effective_observables"]["N2/R"][1]), 1.0, places=12)

        # 4. run_declarative_fit inline dict with explicit x_col / y_col / sigma_col
        t_in = np.array([10.0, 20.0, 40.0, 80.0, 160.0])
        a_true, b_true = 2.5, 0.04
        y_in = a_true * np.exp(-b_true * t_in)
        sig_in = np.full_like(y_in, 0.01)
        cert_in = eq.run_declarative_fit(
            {
                "parameters": {
                    "a": {"init": 1.0, "min": 0.1, "max": 20.0},
                    "b": {"init": 0.01, "min": 0.001, "max": 1.0},
                },
                "datasets": [
                    {
                        "name": "inline_custom_cols",
                        "data": {"T_K": t_in, "value": y_in, "err": sig_in},
                        "x_col": "T_K",
                        "y_col": "value",
                        "sigma_col": "err",
                        "model": lambda x, p: p["a"] * np.exp(-p["b"] * np.asarray(x, dtype=np.float64)),
                    }
                ],
            }
        )
        self.assertAlmostEqual(cert_in.parameters["a"], a_true, delta=1.0e-5)
        self.assertAlmostEqual(cert_in.parameters["b"], b_true, delta=1.0e-5)

    def test_f16_declarative_pulsed_odmr_analytical_rabi_hahn_dd_and_sensitivity(self) -> None:
        """Verifies F16: analytical Rabi & Hahn echo gates, Ramsey, CPMG/XY4/XY8, NV^- GSLAC, and eta_B."""
        rho_down = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)

        # Gate 1: Isolated S = 1/2 resonant & detuned Rabi oscillations match analytical formula
        cyc_u, b_u = eq.build_isolated_spin_cycle(spin=0.5, larmor_MHz=2000.0, g_factor=2.0)
        t_rabi = np.linspace(0.0, 0.60, 31)
        om = 5.0
        for det in (0.0, 3.0):
            pr_rabi = eq.build_rabi_protocol(t_rabi, mw_freq_MHz=2000.0 - det, mw_rabi_MHz=om, optical_readout=False)
            out_r = eq.run_pulsed_protocol(cyc_u, pr_rabi, b_ext_T=b_u, initial_rho=rho_down)
            om_eff = math.hypot(om, det)
            exact_p_up = ((om / om_eff) ** 2) * (np.sin(math.pi * om_eff * t_rabi) ** 2)
            np.testing.assert_allclose(out_r["ground_spin_populations"][:, 0], exact_p_up, atol=1.0e-11)

        # Gate 2: Isolated S = 1/2 damped Ramsey, Hahn echo, and CPMG/XY4/XY8 match analytical decay
        t2_us = 12.0
        cyc_d, b_d = eq.build_isolated_spin_cycle(spin=0.5, larmor_MHz=2000.0, g_factor=2.0, t2_us=t2_us)
        t_echo = np.linspace(0.0, 24.0, 25)
        om_fast = 500.0
        det_s = 2.5

        pr_ram = eq.build_ramsey_protocol(
            t_echo, mw_freq_MHz=2000.0 - det_s, mw_rabi_MHz=om_fast, second_pulse_axis="-X", optical_readout=False
        )
        out_ram = eq.run_pulsed_protocol(cyc_d, pr_ram, b_ext_T=b_d, initial_rho=rho_down)
        exact_ram = 0.5 * (1.0 + np.cos(2.0 * math.pi * det_s * t_echo) * np.exp(-t_echo / t2_us))
        np.testing.assert_allclose(out_ram["ground_spin_populations"][:, 1], exact_ram, atol=2.0e-3)

        pr_echo = eq.build_hahn_echo_protocol(
            t_echo, mw_freq_MHz=2000.0 - det_s, mw_rabi_MHz=om_fast, optical_readout=False
        )
        out_echo = eq.run_pulsed_protocol(cyc_d, pr_echo, b_ext_T=b_d, initial_rho=rho_down)
        exact_echo = 0.5 * (1.0 + np.exp(-t_echo / t2_us))
        np.testing.assert_allclose(out_echo["ground_spin_populations"][:, 1], exact_echo, atol=2.0e-3)

        for scheme, n_p in (("cpmg", 4), ("xy4", 4), ("xy8", 8)):
            pr_dd = eq.build_dynamical_decoupling_protocol(
                t_echo,
                mw_freq_MHz=2000.0 - det_s,
                mw_rabi_MHz=om_fast,
                scheme=scheme,
                n_pulses=n_p,
                optical_readout=False,
            )
            out_dd = eq.run_pulsed_protocol(cyc_d, pr_dd, b_ext_T=b_d, initial_rho=rho_down)
            np.testing.assert_allclose(out_dd["ground_spin_populations"][:, 1], exact_echo, atol=4.0e-3)

        # Full NV^- OpticalCycleModel zero-field & GSLAC pulsed ODMR, T1 relaxometry, and sensitivity eta_B
        nv = eq.ODMRProbe.diamond_nv_minus(host_nitrogen=None)
        f_zf = np.linspace(2860.0, 2880.0, 41)
        res_zf = nv.run_pulse_protocol(
            eq.build_pulsed_odmr_protocol(f_zf, mw_rabi_MHz=1.5, transition_factor=math.sqrt(2.0))
        )
        self.assertAlmostEqual(float(f_zf[int(np.argmax(res_zf["contrast"]))]), 2870.0, delta=0.5)

        bz_gslac = 0.101
        f_exp_gslac = abs(2870.0 - 2.0028 * eq.MUB_GHZ_PER_T * 1000.0 * bz_gslac)
        f_gs = np.linspace(f_exp_gslac - 8.0, f_exp_gslac + 8.0, 33)
        res_gs = nv.run_pulse_protocol(
            eq.build_pulsed_odmr_protocol(f_gs, mw_rabi_MHz=1.0, transition_factor=math.sqrt(2.0)),
            b_ext_T=(0.0, 0.0, bz_gslac),
        )
        self.assertAlmostEqual(float(f_gs[int(np.argmax(res_gs["contrast"]))]), f_exp_gslac, delta=0.6)

        res_t1 = nv.run_pulse_protocol(
            eq.build_t1_relaxometry_protocol(np.array([0.0, 1000.0, 10000.0])),
            b_ext_T=(0.0, 0.0, 0.01),
        )
        p_ms0 = res_t1["ground_spin_populations"][:, 1]
        self.assertGreater(float(p_ms0[0]), float(p_ms0[1]))
        self.assertGreater(float(p_ms0[1]), float(p_ms0[2]))

        cw_zf = nv.cw_spectrum(f_zf, mw_rabi_MHz=1.5)
        ranked = eq.compare_odmr_protocols(
            {
                "cw": {"from_result": cw_zf, "profile": "cw_lorentzian"},
                "pulsed_odmr": {"from_result": res_zf, "profile": "pulsed_lorentzian", "duty_cycle": 0.25},
                "ramsey": {"contrast": 0.20, "coherence_time_us": 5.0, "profile": "ramsey", "duty_cycle": 0.5},
            },
            default_count_rate_cps=2.0e5,
        )
        self.assertEqual(ranked[0]["protocol_name"], "ramsey")
        self.assertLess(ranked[1]["eta_T_per_sqrt_Hz"], ranked[2]["eta_T_per_sqrt_Hz"])


if __name__ == "__main__":
    unittest.main()
