# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Regression tests for WP54 minor findings across Python solvers, MCP/notebook, verification, and C++20 bindings."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import pathlib
import sys
import tempfile
import unittest
import warnings

import numpy as np

from equipoise import (
    defect_candidates,
    defect_screening,
    dfpt,
    kitaev3d,
    metts,
    nv_stress,
    p1_bath,
    property_tensors,
    pulsed_odmr,
    single_ion,
    spin_ice,
)
from equipoise.ftlm import run_ftlm_thermodynamics
from equipoise.lab import SpinModelSpec, run_experiment
from equipoise.mcp_server import EquipoiseMcpDispatcher, serve_stdio
from equipoise.notebook_kernel import EmbeddedLabKernel
from equipoise.plateaus import FrustratedSpin2DModel, solve_magnetization_plateaus
from equipoise.symmetry import SymmetryReducedSolver
from equipoise.verification import CheckRecord, assert_falsifiable, batch_zscore, within


class TestWP54MinorRegressions(unittest.TestCase):
    def test_spin_model_spec_merges_hz_and_b_cubic_and_warns_unused_params(self) -> None:
        sp = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, Jx=1.0, Jy=1.0, Jz=1.0, hz=3.0, B_cubic=(1.0, 0.0, 0.0))
        self.assertEqual(sp.B_cubic, (1.0, 0.0, 3.0))
        with self.assertRaises(ValueError):
            SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, Jx=1.0, Jy=1.0, Jz=1.0, hz=3.0, B_cubic=(1.0, 0.0, 2.0))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, J=1.0, J_prime=0.35)
        self.assertTrue(any("J_prime" in str(w.message) for w in caught))

    def test_symmetry_vacancy_spin1_and_hubbard_no_reshape_error(self) -> None:
        for sp in (
            SpinModelSpec(family="spin1_haldane_chain", n_sites=5, J=1.0, vacancy_sites=(2,)),
            SpinModelSpec(family="hubbard_1d", n_sites=4, t=1.0, U=2.0, vacancy_sites=(1,)),
        ):
            solver = SymmetryReducedSolver(sp)
            dec = solver.thermo_decomposition
            self.assertGreater(dec.certificate.original_hilbert_dim, 0)  # definition: valid Hilbert dimension

    def test_plateaus_kagome_vacancy_dimensionless_unit_and_partial_window_hsat(self) -> None:
        mod = FrustratedSpin2DModel(family="kagome_2d", l1=2, l2=2, J=1.0, Jz=1.0, vacancy_sites=(0,))
        with self.assertRaises(ValueError):
            mod.verify_kagome_localized_magnon_crystal()
        sp = SpinModelSpec(family="triangular_2d", l1=2, l2=2, J=1.0, Jz=1.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            res = solve_magnetization_plateaus(sp, energy_unit="J", temperatures_K=[1.0, 2.0])
        self.assertIsNone(res.magnetization_finite_t)
        self.assertTrue(any("dimensionless" in str(w.message) for w in caught))

        # Easy-axis / attractive-Jz metamagnetic jump from S^z = 0 directly to saturation:
        # partial sector window min_m_over_msat=0.5 (or max_n_down=2) must return the exact global saturation_field_h!
        sp_meta = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=8, boundary="periodic", Jx=0.4, Jy=0.4, Jz=-1.2)
        full_pl = solve_magnetization_plateaus(sp_meta)
        part_pl = solve_magnetization_plateaus(sp_meta, min_m_over_msat=0.5)
        self.assertAlmostEqual(part_pl.saturation_field_h, full_pl.saturation_field_h, places=11)
        self.assertEqual([r["two_sz"] for r in part_pl.sectors], [4, 6, 8])

    def test_metadata_local_fields_parity_between_plateaus_and_run_experiment(self) -> None:
        lf = [[0.0, 0.0, 0.35 * ((-1) ** i)] for i in range(6)]
        sp = SpinModelSpec(
            family="triangular_2d",
            l1=3,
            l2=2,
            boundary="open",
            J=1.0,
            Jz=1.2,
            metadata={"local_fields": lf},
        )
        pl = solve_magnetization_plateaus(sp)
        e_pl = min(float(r["energy_zero_field"]) for r in pl.sectors)
        e_ed = float(run_experiment(sp, solver="ed")["observables"]["energy"])
        self.assertAlmostEqual(e_ed, e_pl, places=10)

        # Also test non-U(1) transverse local_fields on heisenberg_xyz_chain against explicit 2^N dense Pauli matrix
        lf_tr = [[0.25, -0.15, 0.40], [-0.20, 0.30, -0.10], [0.10, 0.05, -0.35], [-0.15, -0.25, 0.20]]
        sp_tr = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, boundary="open", J=1.0, metadata={"local_fields": lf_tr})
        e_tr_ed = float(run_experiment(sp_tr, solver="ed", use_cpp=False)["observables"]["energy"])
        e_tr_no_lf = float(
            run_experiment(SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, boundary="open", J=1.0), solver="ed")["observables"]["energy"]
        )
        self.assertNotAlmostEqual(e_tr_ed, e_tr_no_lf, places=3)
        # independent dense matrix of H = sum_b S_i . S_j - sum_i h_i . S_i (open chain of 4 sites)
        s_ops = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([0.5, -0.5])]
        site_op = lambda i, a: np.kron(np.kron(np.eye(2**i), s_ops[a]), np.eye(2 ** (3 - i)))  # noqa: E731
        h_dense = sum(site_op(i, a) @ site_op(i + 1, a) for i in range(3) for a in range(3)) - sum(
            lf_tr[i][a] * site_op(i, a) for i in range(4) for a in range(3)
        )
        self.assertAlmostEqual(e_tr_ed, float(np.linalg.eigvalsh(h_dense)[0]), places=9)

    def test_run_experiment_cpp_and_python_observable_entropy_keys_match(self) -> None:
        try:
            import equipoise_cpp  # noqa: F401
        except ImportError:
            self.skipTest("equipoise_cpp not available")
        for sp, slv in (
            (SpinModelSpec(family="jkgamma_j3", l1=2, l2=2, J=-0.4, K=-1.0, Gamma=0.2), "camps"),
            (SpinModelSpec(family="hubbard_1d", n_sites=4, t=1.0, U=2.0, n_up=2, n_down=2), "mps"),
            (SpinModelSpec(family="spin1_haldane_chain", n_sites=4, J=1.0), "ed"),
        ):
            rc = run_experiment(sp, solver=slv, chi_max=12, n_sweeps=4, n_trials=1, use_cpp=True)["observables"]
            rp = run_experiment(sp, solver=slv, chi_max=12, n_sweeps=4, n_trials=1, use_cpp=False)["observables"]
            if slv in ("camps", "mps"):
                for k in ("max_entropy", "mps_max_entropy", "chi_max", "converged"):
                    self.assertIn(k, rc, msg=f"C++ missing {k} on {sp.family}")
                    self.assertIn(k, rp, msg=f"Python missing {k} on {sp.family}")
            else:
                self.assertNotIn("chi_max", rc)
                self.assertNotIn("max_bond_dim_used", rc)

    def test_metts_tdvp2_on_periodic_ring_upgrades_and_matches_exact_gibbs(self) -> None:
        sp_ring = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=8, boundary="periodic", J=1.0)
        ex = run_ftlm_thermodynamics(sp_ring, [7.5, 12.0], method="exact_full")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            mt = metts.run_metts_thermodynamics(
                sp_ring, [7.5, 12.0], evolver="tdvp2", chi_max=16, n_samples=40, n_warmup=8, seed=42
            )
        self.assertTrue(any("hybrid_w1_tdvp2" in str(w.message) for w in caught))
        for i in range(2):
            diff = abs(float(mt.internal_energy_per_site_meV[i]) - float(ex.internal_energy_per_site_meV[i]))
            self.assertLessEqual(diff, 3.0 * float(mt.internal_energy_err_meV[i]))

    def test_spin_ice_entropy_error_bars_and_kagome_ice_thermalization_guard(self) -> None:
        mod = spin_ice.PyrochloreSpinIceModel(lx=1, material_preset="nn_spin_ice")
        res = mod.run_cmc(np.geomspace(60.0, 0.35, 14), n_therm=500, n_meas=800, seed=17)
        self.assertIn("entropy_err_per_spin_kB", res)
        self.assertIn("low_T_residual_entropy_err_kB", res)
        self.assertGreater(float(res["low_T_residual_entropy_err_kB"]), 0.0)
        # analytic: 16-spin periodic pyrochlore unit cell (lx=1) has exactly 90 2-in-2-out ice states => ln(90)/16 k_B/spin
        s_exact_16 = math.log(90.0) / 16.0
        self.assertLessEqual(
            abs(float(res["low_T_residual_entropy_kB"]) - s_exact_16),
            4.0 * float(res["low_T_residual_entropy_err_kB"]) + 0.01,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            ki = spin_ice.scan_kagome_ice_111_field([0.5], lx=1, material_preset="nn_spin_ice", n_therm=100, n_meas=200, seed=9)
        self.assertTrue(any("n_therm" in str(w.message) for w in caught))
        self.assertIn("entropy_at_temperature_kB", ki["points"][0])
        self.assertIn("residual_entropy_err_kB", ki["points"][0])

    def test_single_ion_llw_W_and_rare_earth_ignored_params_warn(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            single_ion.solve_single_ion({"shell": "Yb3+", "crystal_field": {"B4": -0.01}, "orbital_reduction_k": 0.8})
        self.assertTrue(any("orbital_reduction_k" in str(w.message) for w in caught))

        r_w = single_ion.solve_single_ion({"shell": "Yb3+", "crystal_field": {"W": 0.12, "x": 0.5}})
        r_llw = single_ion.solve_single_ion({"shell": "Yb3+", "crystal_field": {"llw_W": 0.12, "llw_x": 0.5}})
        np.testing.assert_allclose(r_llw.energies_meV, r_w.energies_meV, atol=1.0e-12)

    def test_defect_candidates_half_integer_spin_isc_and_property_tensors_sign_table(self) -> None:
        # S = 3/2 silicon-vacancy-like package must populate m_s = +-0.5, +-1.5 on BOTH ISC transitions
        cand = defect_candidates.enumerate_defect_candidates(
            "diamond",
            supercell=(2, 2, 2),
            vacancies=["C"],
        )[0]
        pyzfs_log = (
            "PyZFS summary\n"
            "D tensor (MHz):\n"
            "  -23.3   0.0   0.0\n"
            "    0.0 -23.3   0.0\n"
            "    0.0   0.0  46.6\n"
        )
        pkg = defect_candidates.ingest_defect_dft_results(
            cand,
            charge_state=-1,
            ground_spin=1.5,
            pyzfs_ground=pyzfs_log,
            g_iso={"value": 2.003, "source": "qe_gipaw", "reference": "Kraus Nat. Phys. 10, 157 (2014)"},
            extra_parameters={
                "k_rad_per_us": {"value": 160.0, "source": "literature", "reference": "Kraus Nat. Phys. 10, 157 (2014)"},
                "k_isc_ms0_per_us": {"value": 20.0, "source": "literature", "reference": "Kraus Nat. Phys. 10, 157 (2014)"},
                "k_isc_ms1_per_us": {"value": 45.0, "source": "literature", "reference": "Kraus Nat. Phys. 10, 157 (2014)"},
                "k_shelf_to_ms0_per_us": {"value": 6.0, "source": "literature", "reference": "Kraus Nat. Phys. 10, 157 (2014)"},
                "k_shelf_to_ms1_per_us": {"value": 2.0, "source": "literature", "reference": "Kraus Nat. Phys. 10, 157 (2014)"},
            },
        )
        cyc = pkg.to_optical_cycle_model()
        isc_trs = [tr for tr in cyc.transitions_cfg if tr.get("kind") == "isc"]
        self.assertEqual(len(isc_trs), 2)
        for tr in isc_trs:
            self.assertEqual(sorted(tr["rates_by_ms"].keys()), [-1.5, -0.5, 0.5, 1.5])
        st = cyc.solve_cw_steady_state(b_ext_T=(0.0, 0.0, 0.02), laser_rate_per_us=2.0, mw_rabi_MHz=0.0)
        # definition: full steady-state density matrix trace equals 1 and ground_ms_populations sum to 1
        self.assertAlmostEqual(float(np.real(np.trace(st["rho"]))), 1.0, places=9)
        self.assertAlmostEqual(float(np.sum(st["ground_ms_populations"])), 1.0, places=9)
        self.assertGreater(float(st["ground_population_total"]), 0.0)

        # property_tensors.py:459: symmetric rank-2 strain eps_xy under closed C4v point group (8 operations)
        e_op = np.eye(3)
        c4z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        c2z = np.diag([-1.0, -1.0, 1.0])
        c4z3 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        mx = np.diag([-1.0, 1.0, 1.0])
        my = np.diag([1.0, -1.0, 1.0])
        m110 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        m1m10 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        eps_q = property_tensors.CoupledQuantity("eps", rank=2, symmetric=True)
        ac = property_tensors.allowed_couplings(
            [
                property_tensors.SymmetryOperation(e_op, label="E"),
                property_tensors.SymmetryOperation(c4z, label="C4z"),
                property_tensors.SymmetryOperation(c2z, label="C2z"),
                property_tensors.SymmetryOperation(c4z3, label="C4z3"),
                property_tensors.SymmetryOperation(mx, label="mx"),
                property_tensors.SymmetryOperation(my, label="my"),
                property_tensors.SymmetryOperation(m110, label="m110"),
                property_tensors.SymmetryOperation(m1m10, label="m1m10"),
            ],
            [eps_q],
        )
        # analytic: (R eps R^T)_xy on symmetric strain gives (1, -1, 1, -1, -1, -1, 1, 1) across C4v
        self.assertEqual(ac.sign_table["eps_xy"], (1, -1, 1, -1, -1, -1, 1, 1))
        self.assertNotIn("eps_yx", ac.sign_table)

    def test_defect_screening_siv_preset_and_spin_rep_ny_sign(self) -> None:
        res = defect_screening.screen_known_defect_preset("diamond_siv_minus")
        self.assertEqual(res["point_group"], "D3d")
        # analytic: D^(S=1)(Ry(pi/2)) must rotate S_z -> +S_x, i.e. D S_z D^dag == +S_x
        pg_c4 = defect_screening.PointGroupTable(
            name="test_ry",
            elements_o3=(np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),),
            irreps={"A": np.ones(1, dtype=np.complex128)},
            centrosymmetric=False,
            axial_z_preserved=False,
        )
        d1 = defect_screening._spin_representation_matrices(pg_c4, 1.0)[0]
        ops = defect_screening.spin_matrices(1.0)
        rot_sz = d1 @ ops["Sz"] @ d1.conj().T
        self.assertLess(float(np.max(np.abs(rot_sz - ops["Sx"]))), 1.0e-12)  # analytic: Ry(+pi/2) maps z -> +x

    def test_gaussian_cube_with_blank_comment_lines(self) -> None:
        cube_txt = "\n\n1 0.0 0.0 0.0\n2 1.0 0.0 0.0\n2 0.0 1.0 0.0\n2 0.0 0.0 1.0\n6 6.0 0.0 0.0 0.0\n1 2 3 4 5 6 7 8\n"
        parsed = defect_candidates.parse_gaussian_cube(cube_txt)
        self.assertEqual(parsed["grid_shape"], (2, 2, 2))
        self.assertEqual(len(parsed["atoms"]), 1)

    def test_pulsed_odmr_t2_bound_and_hahn_ac_and_nv_stress_rank_deficiency(self) -> None:
        with self.assertRaises(ValueError):
            pulsed_odmr.build_isolated_spin_cycle(spin=0.5, t1_us=10.0, t2_us=25.0)
        # analytic: sinusoidal AC Hahn echo sensitivity prefactor is (pi / 2) e
        self.assertAlmostEqual(pulsed_odmr._SENSITIVITY_PREFACTORS["hahn_ac"][0], 0.5 * math.pi * math.e, places=12)

        stresses = [p * np.eye(3) for p in (0.0, 1.0, 2.0)]
        tensors = [nv_stress.nv_stress_zfs_tensor_MHz(s, 0, "experiment") for s in stresses]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            fit = nv_stress.fit_nv_stress_parameters(stresses, tensors)
        self.assertTrue(len(fit["undetermined_parameters"]) > 0)
        self.assertTrue(all(math.isnan(fit["parameters"][k]) for k in fit["undetermined_parameters"]))
        self.assertTrue(any("rank-deficient" in str(w.message) for w in caught))

    def test_verification_within_missing_signal_scale_batch_zscore_and_ast_linter(self) -> None:
        self.assertFalse(within(5.0, math.inf))
        self.assertFalse(within(-1.0, 0.1))
        self.assertTrue(within(0.0, 0.0))

        # CheckRecord without signal_scale must be flagged as weak
        rec_no_scale = CheckRecord("unscaled", 0.0, 0.5, "analytic")
        self.assertTrue(rec_no_scale.is_weak)
        self.assertIn("no signal_scale given", rec_no_scale.weak_reasons)

        # batch_zscore refuses B < 6 (e.g. B = 2 where Student-t_1 exceeds 3 in 20.5% of draws) and reports z_normal_equiv
        for b_small in (2, 3, 5):
            with self.assertRaises(ValueError):
                batch_zscore(np.ones(b_small), np.array(1.0))
        rng = np.random.default_rng(20261230)
        samples6 = rng.normal(loc=1.0, scale=0.2, size=(1200, 6))
        exceed_zn = sum(1 for row in samples6 if batch_zscore(row, np.array(1.0))["z_normal_equiv"] > 3.0) / 1200.0
        # analytic: P(|Z| > 3) = erfc(3 / sqrt(2)) = 0.002700 < 0.01
        self.assertLess(exceed_zn, 0.01)
        zb_shift = batch_zscore(np.array([2.98, 2.99, 3.00, 3.00, 3.01, 3.02]), np.array(1.0))
        self.assertGreater(zb_shift["z"], 300.0)  # analytic: shift 2.0 / sem 0.00577 = 346.4 > 300
        self.assertGreater(zb_shift["z_normal_equiv"], 6.0)  # analytic: P(|T_5| >= 346.4) = 3.8e-12 => Gaussian z = 6.94 > 6.0

        # t^2 < nu (many batches): closed form for odd nu, 1 - p = (2/pi) [theta + sin(theta) (cos + (2/3) cos^3 + (2/3)(4/5) cos^5 + ...)]
        for n_b, t_val in ((32, 4.0), (16, 3.0), (64, 2.0), (6, 1.5)):
            nu = n_b - 1
            th = np.arctan(t_val / np.sqrt(nu))
            coef, tot = 1.0, 0.0
            for k in range(1, nu - 1, 2):
                tot += coef * np.cos(th) ** k
                coef *= (k + 1) / (k + 2)
            p_exact = 1.0 - (2.0 / np.pi) * (th + np.sin(th) * tot)
            base = np.linspace(-1.0, 1.0, n_b)
            base = base / base.std(ddof=1)
            zb = batch_zscore(1.0 + 0.01 * (base + t_val / np.sqrt(n_b)), np.array(1.0))
            self.assertLess(abs(zb["student_t_two_sided_p"] / p_exact - 1.0), 1.0e-8)  # analytic: closed form above

        # AST linter in tools/check_verification_rules.py catches multi-line and variable-indirected passed= comparisons
        root = pathlib.Path(__file__).resolve().parents[1]
        spec_mod = importlib.util.spec_from_file_location("check_verification_rules", root / "tools" / "check_verification_rules.py")
        assert spec_mod is not None and spec_mod.loader is not None
        cvr = importlib.util.module_from_spec(spec_mod)
        sys.modules["check_verification_rules"] = cvr
        spec_mod.loader.exec_module(cvr)
        bad_src = (
            "def suite():\n"
            "    d = max(\n"
            "        1.0, 2.0\n"
            "    )\n"
            "    ok = d <= 3.0\n"
            "    return CrossCheckItem(passed=ok), CrossCheckItem(\n"
            "        passed=bool(d > 0.5 and within(d, 3.0))\n"
            "    )\n"
        ).splitlines()
        viols = cvr.check_cross_check_ast("cross_check.py", bad_src)
        rules_found = [v.rule for v in viols]
        self.assertIn("V2", rules_found)
        self.assertGreaterEqual(rules_found.count("V3"), 2)

    def test_mcp_unknown_args_output_escape_and_malformed_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = pathlib.Path(tmp)
            kernel = EmbeddedLabKernel(workspace_dir=ws)
            with self.assertRaises(ValueError):
                kernel.notebook_edit(path="../outside.ipynb", index=0, source="x=1", mode="insert")
            disp = EquipoiseMcpDispatcher(workspace_dir=ws)
            with self.assertRaises(ValueError):
                disp.call_tool("tree", {"path": "", "unknown_option": 123})
            with self.assertRaises(ValueError):
                disp.call_tool("equipoise_api", {"topic": "nonexistent_topic"})
            with self.assertRaises(ValueError):
                disp.call_tool(
                    "run_experiment",
                    {"model_spec": {"family": "heisenberg_xyz_chain", "n_sites": 4, "J": 1.0}, "json_out": "../escape.json"},
                )

            inp = io.BytesIO(
                b"not-valid-json\n"
                + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode()
                + b"\n"
            )
            out = io.BytesIO()
            serve_stdio(stdin=inp, stdout=out, workspace_dir=ws)
            lines = [json.loads(ln) for ln in out.getvalue().decode("utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 2)
            # definition: JSON-RPC 2.0 Parse error code is -32700
            self.assertEqual(lines[0]["error"]["code"], -32700)
            self.assertEqual(lines[1]["id"], 1)

    def test_cpp_3d_kitaev_parity_projection_unlimited_sweep_threads_and_fork(self) -> None:
        try:
            import equipoise_cpp
        except ImportError:
            self.skipTest("equipoise_cpp not available")

        # 1. Bounds checks
        with self.assertRaises(ValueError):
            equipoise_cpp.u1_sz_sector_lanczos(4, 2, [0.0] * 4, [(0, 99, 1.0, 1.0, 0.0)], 1, 20, 1e-8, 1, False, False, False, 100)
        with self.assertRaises(ValueError):
            equipoise_cpp.permute_bitstates_u32_cpp(np.array([0, 1], dtype=np.uint32), 2, [0, 5])
        with self.assertRaises(ValueError):
            equipoise_cpp.apply_sparse_coo_to_isometry_cpp(
                np.zeros(2),
                np.array([0], dtype=np.int64),
                np.array([9], dtype=np.int64),
                np.array([1.0 + 0j], dtype=np.complex128),
                np.eye(2, dtype=np.complex128),
            )

        # 2. 3D hyperhoneycomb Kitaev C++ Majorana QMC, fermion-parity projection. On the 2x2x1 torus (16 spins) at T / J = 0.10
        # the projection moves the energy by more than 10 standard errors; on 2x2x2 the shift is only 1e-3 J at most.
        temps_k = [0.06, 0.10, 0.18, 0.35, 0.65, 1.2, 2.0, 3.0]
        cpp_hh = equipoise_cpp.KitaevHyperhoneycomb3DCpp(2, 2, 1, 1.0, 1.0, 1.0)
        runs = [cpp_hh.thermodynamics_qmc_parallel(temps_k, n_therm=100, n_sweeps=1000, swap_interval=1, seed=s) for s in range(1, 5)]
        e_mean = float(np.mean([r["energy_per_spin"][1] for r in runs]))
        e_sem = float(np.sqrt(np.mean([float(r["energy_err"][1]) ** 2 for r in runs]) / len(runs)))
        # ref: own sum over all 512 flux sectors with the physical parity (docs/audits/audit_repro_wp57.py, _kitaev3d_energy)
        e_phys = -0.8383238
        # ref: the same sum without the parity projection (what the code returned before the repair)
        e_unprojected = -0.8352477
        assert_falsifiable(
            lambda ref: within(abs(e_mean - ref) / e_sem, 5.0), e_phys, e_unprojected, what="3D Kitaev QMC energy with the parity projection"
        )

        # 3. > 600-point C++ STM sweep (700 points * 4 trials = 2800 tasks > 2048 old queue limit) & set_max_threads(1)
        try:
            equipoise_cpp.set_max_threads(1)
            self.assertEqual(int(equipoise_cpp.get_effective_threads()), 1)
            sc700 = equipoise_cpp.Spin1HaldaneCpp.scan_parameter_stm(
                n_sites=4,
                periodic=False,
                param_name="D",
                values=np.linspace(-0.5, 0.5, 700),
                chi_max=4,
                n_sweeps=1,
                n_trials=4,
                seed=11,
            )
            self.assertEqual(len(sc700["energies_per_spin"]), 700)
        finally:
            equipoise_cpp.set_max_threads(0)

        # 4. Post-fork C++ pool + dispatch_apply safety: warm parent worker pool first, then fork and run C++ solvers in child
        eng_jkg = equipoise_cpp.JKGammaJ3CampsCpp(
            2, 2, -0.5, -1.0, 0.2, 0.0, np.zeros(3), np.eye(3), 1.0, False, False
        )
        _ = eng_jkg.run_camps(chi_max=8, n_sweeps=2, mode=2, seed=7, n_trials=2)
        if hasattr(os, "fork"):
            pid = os.fork()
            if pid == 0:
                try:
                    eng_child = equipoise_cpp.JKGammaJ3CampsCpp(
                        2, 2, -0.5, -1.0, 0.2, 0.0, np.zeros(3), np.eye(3), 1.0, False, False
                    )
                    r_c = eng_child.run_camps(chi_max=8, n_sweeps=2, mode=2, seed=7, n_trials=2)
                    ok_c = math.isfinite(float(r_c["energy"]))
                    os._exit(0 if ok_c else 2)
                except BaseException:
                    os._exit(3)
            _, status = os.waitpid(pid, 0)
            self.assertTrue(os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"forked child failed with status={status}")


if __name__ == "__main__":
    unittest.main()
