# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Tests for Finite-Temperature Real-Time Dynamical Spin Structure Factors `S(q, omega; T)`,
Direct SI-Calibrated Moriya NMR `1/T_1(T)` [`s^-1`], Stage-5 Downfolding `K(T) + 1/T_1(T)`,
and Live MCP STM `Snapshot` Telemetry + Cooperative `stop_job` Cancellation.
"""

from __future__ import annotations

import time
import unittest

import numpy as np

from equipoise import (
    SpinModelSpec,
    exact_lehmann_dynamical_spin_correlations,
    run_downfolding_pipeline,
    run_finite_t_spin_dynamics,
    run_ftlm_thermodynamics,
    run_metts_thermodynamics,
    run_purification_thermodynamics,
)
from equipoise.mcp_server import EquipoiseMcpDispatcher
from equipoise.stm import Root, Snapshot, render_stm_tree


class TestThermoDynamicsAndNmrT1(unittest.TestCase):
    def test_barthel_tfd_matches_exact_lehmann_under_applied_field_and_sum_rules(self) -> None:
        """
        Verifies Barthel ancilla-backwards TFD real-time evolution (`use_cpp=False` pure Python
        and default backend) against exact dense Lehmann diagonalization on an `L = 5` Heisenberg
        chain in a static magnetic field `hz = 0.30` (`<M_z>_T != 0`), checking:
          1. Connected static-moment subtraction (`<m_j>_T <m_{r0}>_T` removed),
          2. Spacetime greater correlator `C_{j, r0}(t; T)`, `S(q, omega; T)`, and `chi''(q, omega; T)`,
          3. Detailed balance of the raw spectra relative to the exact correlator (same window),
          4. Positive-frequency FDT Kubo static susceptibility sum rule vs exact Kubo `FTLM`,
          5. SI-calibrated `63Cu` NMR `1 / T_1(T)` [`s^-1`] to `< 1%`.
        """
        sp = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=5, J=1.4, hz=0.30, boundary="open")
        temps = [36.0, 12.0]
        w_grid = np.linspace(-9.0, 9.0, 241)

        ex = exact_lehmann_dynamical_spin_correlations(
            sp,
            temps,
            omegas_meV=w_grid,
            t_max_meV_inv=4.5,
            dt_meV_inv=0.09,
            source_sites="all",
            nmr_isotope="63Cu",
            hyperfine_T_per_muB=2.2,
            larmor_freq_MHz=95.0,
        )
        bt_py = run_finite_t_spin_dynamics(
            sp,
            temps,
            method="barthel_tfd",
            omegas_meV=w_grid,
            t_max_meV_inv=4.5,
            dt_meV_inv=0.09,
            chi_cool=24,
            chi_dyn=32,
            source_sites="all",
            nmr_isotope="63Cu",
            hyperfine_T_per_muB=2.2,
            larmor_freq_MHz=95.0,
            use_cpp=False,
        )
        bt_def = run_finite_t_spin_dynamics(
            sp,
            temps,
            method="barthel_tfd",
            omegas_meV=w_grid,
            t_max_meV_inv=4.5,
            dt_meV_inv=0.09,
            chi_cool=24,
            chi_dyn=32,
            source_sites="all",
            nmr_isotope="63Cu",
            hyperfine_T_per_muB=2.2,
            larmor_freq_MHz=95.0,
        )
        ft_ex = run_ftlm_thermodynamics(sp, temps, method="exact_full")

        self.assertEqual(bt_py.backend_used, "python")
        self.assertLessEqual(int(np.max(bt_py.max_bond_dim_used)), 32)
        self.assertLessEqual(int(np.max(bt_def.max_bond_dim_used)), 32)
        self.assertLess(float(np.max(np.abs(bt_py.wightman_spacetime - ex.wightman_spacetime))), 1.0e-2)

        # Regression test: Python Barthel TFD must strictly obey chi_dyn (never inflating to chi_cool * d^2 = 128)
        sp_xyz8 = SpinModelSpec(
            family="heisenberg_xyz_chain", n_sites=8, Jx=1.0, Jy=0.6, Jz=1.4, boundary="open"
        )
        bt_xyz8_py = run_finite_t_spin_dynamics(
            sp_xyz8,
            [5.0],
            method="barthel_tfd",
            t_max_meV_inv=0.24,
            dt_meV_inv=0.08,
            chi_cool=32,
            chi_dyn=48,
            source_sites=(4,),
            components=("z",),
            use_cpp=False,
        )
        self.assertLessEqual(int(np.max(bt_xyz8_py.max_bond_dim_used)), 48)
        self.assertLess(float(np.max(np.abs(bt_def.wightman_spacetime - ex.wightman_spacetime))), 1.0e-2)
        rel_sqw = float(np.max(np.abs(bt_py.sqw_total - ex.sqw_total)) / np.max(ex.sqw_total))
        self.assertLess(rel_sqw, 1.0e-2)
        # Detailed balance on the raw spectra. At eta * t_max = 2.6 the Gaussian window is truncated, so even the
        # exact correlator has a residual (~1.5e-2); Barthel must match it within twice the spectral tolerance above.
        # (The exact long-window check, residual < 1e-10, is in test_verification_audit_fixes.)
        self.assertLess(abs(bt_py.detailed_balance_max_rel_error - ex.detailed_balance_max_rel_error), 2.0e-2)

        assert ex.nmr_inv_t1_s_inv is not None
        assert bt_py.nmr_inv_t1_s_inv is not None
        assert bt_def.nmr_inv_t1_s_inv is not None
        self.assertTrue(np.all(ex.nmr_inv_t1_s_inv > 0.0))
        self.assertTrue(np.allclose(bt_py.nmr_inv_t1_s_inv, ex.nmr_inv_t1_s_inv, rtol=1.0e-2))
        self.assertTrue(np.allclose(bt_def.nmr_inv_t1_s_inv, ex.nmr_inv_t1_s_inv, rtol=1.0e-2))

        # Kubo static sum rule matches exact static Kubo susceptibility within finite-t_max broadening tolerance
        chi_iso_sum = np.mean(bt_py.chi_kubo_sum_rule_emu_per_mol, axis=1)
        self.assertTrue(np.allclose(chi_iso_sum, ft_ex.chi_iso_emu_per_mol, rtol=0.08))

    def test_moriya_bridging_form_factor_and_gapped_spin1_t1_suppression(self) -> None:
        """
        Verifies two canonical condensed-matter NMR `1 / (T_1 T)` physical signatures:
          1. Geometric Moriya form-factor filtering: on a periodic AFM Heisenberg ring, a
             symmetric bridging ligand coupled equally to adjacent spins `[(0, A/2), (1, A/2)]`
             has `|A(q)|^2 = A^2 (1 + cos q)/2 == 0` at `q = pi`, suppressing low-`T` `1/(T_1 T)`
             relative to an equal-total-coupling onsite nucleus `[(0, A)]`.
          2. Spin-gap activated suppression: a gapped Spin-1 Large-`D` / Haldane chain (`D = 2.5 meV`)
             exhibits strong low-`T` drop in `1 / (T_1 T)` between `30 K` and `5 K`.
        """
        sp_afm = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, J=2.0, boundary="periodic")
        dyn_afm = exact_lehmann_dynamical_spin_correlations(
            sp_afm, [40.0, 7.0], t_max_meV_inv=7.0, dt_meV_inv=0.07
        )
        t1_onsite = dyn_afm.compute_nmr_t1("19F", hyperfine_bonds=[([0.0], 2.0)])
        t1_bridge = dyn_afm.compute_nmr_t1("19F", hyperfine_bonds=[([0.0], 1.0), ([1.0], 1.0)])
        # Check form factor vanishes identically at q = pi / -pi!
        q_vals = dyn_afm.q_vectors[:, 0]
        pi_idx = int(np.argmin(np.abs(np.abs(q_vals) - np.pi)))
        self.assertAlmostEqual(float(t1_bridge["form_factor_perp"][pi_idx]), 0.0, places=12)
        self.assertLess(
            float(t1_bridge["inv_t1_T_s_inv_K_inv"][1]),
            0.90 * float(t1_onsite["inv_t1_T_s_inv_K_inv"][1]),
        )

        # Spin-1 gapped chain via Barthel TFD (`d = 3`)
        sp_s1 = SpinModelSpec(family="spin1_haldane_chain", n_sites=4, J=0.8, D=2.5, boundary="open")
        dyn_s1 = run_finite_t_spin_dynamics(
            sp_s1,
            [35.0, 5.0],
            method="barthel_tfd",
            t_max_meV_inv=4.5,
            dt_meV_inv=0.09,
            chi_cool=18,
            chi_dyn=24,
            nmr_isotope="14N",
            hyperfine_T_per_muB=1.5,
        )
        assert dyn_s1.nmr_inv_t1_s_inv is not None
        # Low-T spin-lattice relaxation rate 1/T1(5 K) is strongly suppressed below 1/T1(35 K)
        self.assertLess(float(dyn_s1.nmr_inv_t1_s_inv[1]), 0.45 * float(dyn_s1.nmr_inv_t1_s_inv[0]))

    def test_stage5_downfolding_pipeline_joint_knight_shift_and_nmr_t1(self) -> None:
        """
        Verifies end-to-end 5-stage `run_downfolding_pipeline` (`t2g5` CEF+SOC -> `j_eff = 1/2` ->
        2-site Löwdin `J-K-Gamma` -> `2x2` honeycomb -> Stage 5 `observe`) computing BOTH
        static Knight shift `K(T)` AND dynamical Moriya `1 / T_1(T)` [`s^-1`] + `NV^-` relaxometry.
        """
        pipe = run_downfolding_pipeline(
            [
                {"stage": "single_ion", "shell": "t2g5", "soc": 400.0, "U": 2500.0, "hund": 300.0},
                {"stage": "project", "keep": "lowest_kramers_doublet"},
                {"stage": "exchange", "bonds": {"z": {"angle": 90, "t2": 150.0, "t1": 25.0, "t3": -40.0}}},
                {
                    "stage": "lattice",
                    "family": "jkgamma_j3",
                    "l1": 2,
                    "l2": 2,
                    "boundary": "torus",
                    "solver": "ed",
                    "lattice_vectors_angstrom": [[5.97, 0.0, 0.0], [2.985, 5.17, 0.0], [0.0, 0.0, 5.72]],
                },
                {
                    "stage": "observe",
                    "temperatures_K": [15.0, 60.0],
                    "nmr": {
                        "isotope": "35Cl",
                        "nu_Q_MHz": 4.8,
                        "hyperfine_T_per_muB": 1.2,
                        "b_ext_T": [0.0, 0.0, 7.0],
                        "compute_t1": True,
                    },
                    "odmr": {
                        "defect": "diamond_nv_minus",
                        "standoff_distance_angstrom": 45.0,
                        "compute_t1": True,
                    },
                    "dynamics": {"t_max_meV_inv": 2.4, "dt_meV_inv": 0.12},
                },
            ]
        )
        self.assertIn("dynamics", pipe.observations)
        self.assertIn("nmr", pipe.observations)
        nmr_obs = pipe.observations["nmr"]
        self.assertEqual(len(nmr_obs["knight_shift_iso_vs_T"]), 2)
        self.assertEqual(len(nmr_obs["inv_t1_vs_T_s_inv"]), 2)
        self.assertTrue(all(x > 0.0 for x in nmr_obs["inv_t1_vs_T_s_inv"]))
        self.assertGreater(float(nmr_obs["larmor_freq_MHz"]), 20.0)
        self.assertIn("nv_relaxation_rate_index_vs_T", pipe.observations["odmr"])

    def test_mcp_stm_live_snapshots_and_cooperative_stop_job_for_finite_t_solvers(self) -> None:
        """
        Verifies live Copy-on-Write `Snapshot(Root()['active'])`, `tree('active')`, and cooperative
        `stop_job` cancellation through `EquipoiseMcpDispatcher` on finite-temperature solvers.
        """
        disp = EquipoiseMcpDispatcher()

        # 1. Completed FTLM run populates certified/completed finite_temperature RunSnapshot
        r_sync = disp.call_tool(
            "execute_code",
            {
                "code": (
                    "sp_ft = SpinModelSpec(family='heisenberg_xyz_chain', n_sites=6, J=1.0)\n"
                    "ft_res = eq.run_ftlm_thermodynamics(sp_ft, [25.0, 8.0], method='ftlm', n_samples=4, n_deflate=2)\n"
                    "Snapshot(Root()['active']).summary()"
                )
            },
        )
        self.assertFalse(r_sync.get("isError", False))
        shot_ft = Snapshot(Root()["active"])
        self.assertEqual(shot_ft.kind, "finite_temperature")
        self.assertEqual(shot_ft.status, "done")
        self.assertFalse(shot_ft.provisional)
        self.assertEqual(len(shot_ft.temperatures_K), 2)
        self.assertTrue(np.all(np.isfinite(shot_ft.internal_energy_per_site_meV)))
        tree_txt = render_stm_tree("active", depth=2)
        self.assertIn("ThermoPoint", tree_txt)

        # 2. Async METTS job inspected mid-flight via Snapshot (provisional == True) & cooperatively stopped via stop_job!
        launch = disp.call_tool(
            "execute_code_async",
            {
                "code": (
                    "sp_long = SpinModelSpec(family='heisenberg_xyz_chain', n_sites=10, J=1.0, Jz=1.2, hx=0.3)\n"
                    "eq.run_metts_thermodynamics(sp_long, [15.0, 5.0], chi_max=16, n_samples=80, n_warmup=10, use_cpp=False)"
                )
            },
        )
        job_id = launch["job_id"]
        saw_provisional = False
        t0 = time.time()
        while time.time() - t0 < 8.0:
            s_cur = Snapshot(Root()["active"])
            if s_cur.kind == "finite_temperature" and s_cur.solver == "metts" and s_cur.status == "running":
                self.assertTrue(s_cur.provisional)
                self.assertEqual(s_cur.summary()["guardrail"], "PROVISIONAL_UNCERTIFIED")
                saw_provisional = True
                break
            time.sleep(0.01)
        self.assertTrue(saw_provisional)

        stop_resp = disp.call_tool("stop_job", {"job_id": job_id})
        self.assertIn(stop_resp["status"], ("running", "stopping", "stopped", "done"))
        gr = stop_resp
        t_wait = time.time()
        while time.time() - t_wait < 5.0:
            gr = disp.call_tool("get_result", {"job_id": job_id})
            if gr["status"] in ("stopped", "done"):
                break
            time.sleep(0.02)
        self.assertEqual(gr["status"], "stopped")
        s_after = Snapshot(Root()["active"])
        self.assertEqual(s_after.status, "stopped")
        self.assertTrue(s_after.provisional)


if __name__ == "__main__":
    unittest.main(verbosity=2)
