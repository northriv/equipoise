# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Unit & end-to-end verification tests for `equipoise.cross_check` and CLI
subcommands (`equipoise verify`, `equipoise compare-thermo`, `equipoise compare-dynamics`).
"""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (os.path.join(_REPO_ROOT, "cpp"), os.path.join(_REPO_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipoise as eq
from equipoise.cli import main as cli_main


class TestMultiMethodCrossCheck(unittest.TestCase):
    def test_all_twelve_builtin_cross_verification_suites(self) -> None:
        suites = eq.list_cross_check_suites()
        self.assertEqual(len(suites), 29)

        rep = eq.verify_cross_methods("all", seed=42, raise_on_failure=True)
        self.assertTrue(rep.all_passed)
        self.assertEqual(rep.num_passed, 29)
        self.assertEqual(len(rep.items), 29)
        tbl = rep.format_table()
        self.assertIn("29/29 PASSED", tbl)

        # Subset & alias resolution, checked without running the suites again: the "all" run above
        # already ran every one of them, and running 19 of them a second time took ~45 % of this test.
        keys = eq.resolve_cross_check_suites(
            "kitaev,toric,thermo,spin_ice,symmetry,tpq,continuation,rixs,sdw,sse,tj,purification_2d,nambu,filon,cce,fnv,dfpt,boson,cpp"
        )
        # definition: the alias table `_SUITE_ALIASES` of equipoise/cross_check.py, in the order given
        expected_keys = [
            "kitaev_representations", "stabilizer_toric_code", "finite_t_four_way", "spin_ice_cmc_and_ewald",
            "automatic_symmetry_reduction", "tpq_and_zero_t_mps_dynamics", "analytic_continuation_spectroscopy",
            "rixs_and_magnetic_raman", "broken_symmetry_sdw_rpa", "sse_qmc", "tj_lattice_and_sw_limit",
            "purification_2d_rcm_and_tj", "superconducting_nambu", "dynamic_fluctuations_flex_and_nmr",
            "defect_spin_decoherence_and_odmr", "defect_electrostatics_neutrality_and_kmc",
            "dfpt_tensors_elasticity_and_distributions", "boson_jkgamma_resonance_and_frames",
            "cpp_python_parity_and_thread_invariance",
        ]
        self.assertEqual(keys, expected_keys)
        self.assertEqual(eq.resolve_cross_check_suites("all"), [it.suite for it in rep.items])
        self.assertEqual(eq.resolve_cross_check_suites(["toric", "stabilizer", " TORIC "]), ["stabilizer_toric_code"])

        # A subset still runs end to end, on three of the fastest suites (under 0.5 s each with the C++ build).
        sub = eq.verify_cross_methods("spin_ice,rixs,sdw", seed=42, raise_on_failure=True)
        self.assertEqual([it.suite for it in sub.items], ["spin_ice_cmc_and_ewald", "rixs_and_magnetic_raman", "broken_symmetry_sdw_rpa"])
        self.assertTrue(sub.all_passed)

        with self.assertRaises(ValueError):
            eq.verify_cross_methods("nonexistent_suite_name")
        with self.assertRaises(ValueError):
            eq.resolve_cross_check_suites("kitaev,nonexistent_suite_name")

    def test_compare_finite_t_solvers_xx_kitaev_and_guardrail_refusal(self) -> None:
        # 1. Open 1D XX chain: 5-way finite-T comparison (JW, exact_full, U(1) sectors, purification, FTLM)
        sp_xx = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=6,
            boundary="open",
            Jx=2.0,
            Jy=2.0,
            Jz=0.0,
        )
        rep_xx = eq.compare_finite_t_solvers(
            sp_xx,
            temperatures_K=(6.0, 20.0, 60.0),
            solvers=("free_xx_exact", "exact_full", "sector_exact", "purification", "ftlm"),
            chi_max=16,
            ftlm_samples=32,
            energy_tol_meV=2.0e-2,
            seed=42,
        )
        self.assertTrue(rep_xx.all_consistent, msg=rep_xx.format_table())
        self.assertLess(rep_xx.runs["free_xx_exact"]["max_abs_energy_diff_meV"], 1.0e-13)
        self.assertLess(rep_xx.runs["sector_exact"]["max_abs_energy_diff_meV"], 1.0e-13)
        self.assertLess(rep_xx.runs["free_xx_exact"]["max_abs_chi_zz_diff_emu_mol"], 1.0e-12)

        # 2. 2D Kitaev torus: 4-way auto check + explicit guardrail refusal when flux is broken by h111 != 0
        sp_kit = eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", K=-4.0)
        rep_kit = eq.compare_finite_t_solvers(sp_kit, temperatures_K=(5.0, 20.0, 60.0), seed=42)
        self.assertTrue(rep_kit.all_consistent, msg=rep_kit.format_table())
        self.assertLess(rep_kit.runs["kitaev_majorana_exact"]["max_abs_energy_diff_meV"], 1.0e-13)
        self.assertLess(rep_kit.runs["sector_exact"]["max_abs_energy_diff_meV"], 1.0e-13)

        sp_broken = eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", K=-4.0, h111=0.25)
        rep_brk = eq.compare_finite_t_solvers(
            sp_broken,
            temperatures_K=(10.0, 30.0),
            solvers=("exact_full", "sector_exact", "majorana_qmc", "free_xx_exact"),
        )
        self.assertTrue(rep_brk.runs["exact_full"]["eligible"])
        self.assertFalse(rep_brk.runs["sector_exact"]["eligible"])
        self.assertFalse(rep_brk.runs["majorana_qmc"]["eligible"])
        self.assertFalse(rep_brk.runs["free_xx_exact"]["eligible"])

    def test_compare_dynamical_solvers_and_cli_subcommands(self) -> None:
        # 1. Exact Lehmann vs Barthel TFD 3x3 S(q,w;T) & Moriya 63Cu 1/T1 on off-diagonal XYZ+DM chain
        sp_dm = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=4,
            boundary="open",
            Jx=1.0,
            Jy=0.7,
            Jz=1.3,
            Dm=(0.0, 0.0, 0.35),
        )
        rep_dyn = eq.compare_dynamical_solvers(sp_dm, temperatures_K=(8.0,), t_max_meV_inv=5.0)
        self.assertTrue(rep_dyn.passed, msg=rep_dyn.format_table())
        self.assertLess(rep_dyn.wightman_tensor_max_abs_diff, 5.0e-3)
        self.assertLess(rep_dyn.nmr_inv_t1_max_rel_diff, 2.0e-2)

        # 2. CLI `verify --list --json` and `verify --suite toric,spin1 --json`
        buf_list = io.StringIO()
        with redirect_stdout(buf_list):
            rc_list = cli_main(["verify", "--list", "--json"])
        self.assertEqual(rc_list, 0)
        self.assertEqual(len(json.loads(buf_list.getvalue())), 29)

        buf_ver = io.StringIO()
        with redirect_stdout(buf_ver):
            rc_ver = cli_main(["verify", "--suite", "toric,spin1", "--json"])
        self.assertEqual(rc_ver, 0)
        ver_json = json.loads(buf_ver.getvalue())
        self.assertTrue(ver_json["all_passed"])
        self.assertEqual(ver_json["num_total"], 2)

        # 3. CLI `compare-thermo` and `compare-dynamics`
        buf_th = io.StringIO()
        with redirect_stdout(buf_th):
            rc_th = cli_main(
                [
                    "compare-thermo",
                    "--model",
                    "heisenberg_xyz_chain",
                    "--sites",
                    "4",
                    "--boundary",
                    "open",
                    "--Jx",
                    "2.0",
                    "--Jy",
                    "2.0",
                    "--Jz",
                    "0.0",
                    "--temperatures",
                    "10.0,40.0",
                    "--solvers",
                    "free_xx_exact,exact_full,sector_exact",
                    "--json",
                ]
            )
        self.assertEqual(rc_th, 0)
        self.assertTrue(json.loads(buf_th.getvalue())["all_consistent"])

        buf_dy = io.StringIO()
        with redirect_stdout(buf_dy):
            rc_dy = cli_main(
                [
                    "compare-dynamics",
                    "--model",
                    "heisenberg_xyz_chain",
                    "--sites",
                    "4",
                    "--boundary",
                    "open",
                    "--J",
                    "1.0",
                    "--temperatures",
                    "10.0",
                    "--t-max",
                    "4.0",
                    "--json",
                ]
            )
        self.assertEqual(rc_dy, 0)
        self.assertTrue(json.loads(buf_dy.getvalue())["passed"])


if __name__ == "__main__":
    unittest.main()
