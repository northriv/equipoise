# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Comprehensive mathematical, physical, and algorithmic verification tests for Milestone 5:
Bilayer & Trilayer 2D Multilayer Hubbard / Hubbard-Heisenberg Superconductivity (`multilayer_hubbard_2d`).
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import re
import unittest

import numpy as np

if "equipoise" in sys.modules and getattr(sys.modules["equipoise"], "__file__", None) is None:
    del sys.modules["equipoise"]
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(REPO_ROOT, "cpp") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "cpp"))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from equipoise.camps import PauliSumTable  # noqa: E402
from equipoise.cli import main as cli_main  # noqa: E402
from equipoise.lab import (  # noqa: E402
    SolverRefusalError,
    SpinModelSpec,
    analyze_model,
    compare_solvers,
    estimate_resources,
    render_experiment_html,
    run_experiment,
    scan_parameter,
)
from equipoise.mcp_server import EquipoiseMcpDispatcher  # noqa: E402
from equipoise.multilayer_hubbard import (  # noqa: E402
    MultilayerHubbardModel,
    render_multilayer_hubbard_html,
    run_multilayer_hubbard_camps,
)


def _pauli_table_to_dense(c0: float, table: PauliSumTable) -> np.ndarray:
    """Reconstructs explicit 2^P x 2^P dense complex128 Hamiltonian from `(c0, PauliSumTable)`."""
    p = table.num_qubits
    mats = {
        (0, 0): np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
        (1, 0): np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        (0, 1): np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
        (1, 1): np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    }
    dim = 1 << p
    out = float(c0) * np.eye(dim, dtype=np.complex128)
    for m in range(table.num_terms):
        sgn = -1.0 if int(table.signs[m]) else 1.0
        coeff = sgn * float(table.weights[m])
        if abs(coeff) == 0.0:
            continue
        op = np.array([[1.0]], dtype=np.complex128)
        for q in range(p):
            op = np.kron(op, mats[(int(table.x_bits[m, q]), int(table.z_bits[m, q]))])
        out += coeff * op
    return out


class TestMultilayerHubbardSuperconductivity(unittest.TestCase):
    def test_dense_jordan_wigner_matrix_parity_bilayer_and_trilayer(self):
        """Verifies exact (N_up, N_down) Kronecker ED against full 2^P dense Jordan-Wigner matrix diagonalization."""
        # 1. 2 x 1 x 3 Trilayer (N_sites = 6, P = 12, 2^12 = 4096) with all interactions nonzero
        tri = MultilayerHubbardModel(
            lx=2,
            ly=1,
            n_layers=3,
            t=1.0,
            t_perp=0.83,
            U=5.7,
            J_perp=0.61,
            V_perp=0.29,
            V_intra=0.17,
            delta_eps_inner=-0.42,
            hz=0.13,
            n_up=2,
            n_down=3,
        )
        res_ed = tri.exact_sector_ed(compute_gap=True, use_cpp=False)
        c0, h_tab = tri.physical_hamiltonian_pauli_table()
        h_dense = _pauli_table_to_dense(c0, h_tab)
        self.assertTrue(np.allclose(h_dense, h_dense.conj().T, atol=1e-13))

        # Project dense 4096 x 4096 matrix onto canonical (N_up=2, N_down=3) sector
        up_qs = [tri.mode_index(s, 0) for s in range(tri.n_sites)]
        dn_qs = [tri.mode_index(s, 1) for s in range(tri.n_sites)]
        keep_idx = []
        for basis_idx in range(1 << tri.P):
            # Big-endian Kronecker convention in _pauli_table_to_dense: qubit q corresponds to bit (P - 1 - q)
            nu = sum((basis_idx >> (tri.P - 1 - q)) & 1 for q in up_qs)
            nd = sum((basis_idx >> (tri.P - 1 - q)) & 1 for q in dn_qs)
            if nu == tri.n_up and nd == tri.n_down:
                keep_idx.append(basis_idx)
        self.assertEqual(len(keep_idx), tri.sector_dimension)
        h_sec = h_dense[np.ix_(keep_idx, keep_idx)]
        evals_dense = np.linalg.eigvalsh(h_sec)

        self.assertAlmostEqual(res_ed["energy"], float(evals_dense[0]), places=11)
        self.assertAlmostEqual(res_ed["intra_sector_gap"], float(evals_dense[1] - evals_dense[0]), places=10)

        # 2. 2 x 1 x 2 Bilayer (P = 8, 2^8 = 256) spin gap check
        bi = MultilayerHubbardModel(
            lx=2,
            ly=1,
            n_layers=2,
            t=1.0,
            t_perp=1.15,
            U=7.2,
            J_perp=0.75,
            V_perp=0.2,
            n_up=2,
            n_down=2,
        )
        res_bi = bi.exact_sector_ed(compute_gap=True, compute_charge_gap=True, use_cpp=False)
        c0_b, h_tab_b = bi.physical_hamiltonian_pauli_table()
        hd_b = _pauli_table_to_dense(c0_b, h_tab_b)
        up_b = [bi.mode_index(s, 0) for s in range(bi.n_sites)]
        dn_b = [bi.mode_index(s, 1) for s in range(bi.n_sites)]
        idx_22 = [
            b for b in range(1 << bi.P)
            if sum((b >> (bi.P - 1 - q)) & 1 for q in up_b) == 2 and sum((b >> (bi.P - 1 - q)) & 1 for q in dn_b) == 2
        ]
        idx_31 = [
            b for b in range(1 << bi.P)
            if sum((b >> (bi.P - 1 - q)) & 1 for q in up_b) == 3 and sum((b >> (bi.P - 1 - q)) & 1 for q in dn_b) == 1
        ]
        e22 = float(np.linalg.eigvalsh(hd_b[np.ix_(idx_22, idx_22)])[0])
        e31 = float(np.linalg.eigvalsh(hd_b[np.ix_(idx_31, idx_31)])[0])
        self.assertAlmostEqual(res_bi["energy"], e22, places=11)
        self.assertAlmostEqual(res_bi["spin_gap"], e31 - e22, places=11)

    def test_wick_cancellation_at_noninteracting_point_and_bilayer_band_identity(self):
        """Verifies exact < 1e-12 4-point Wick cancellation at U = J_perp = V_perp = V_intra = 0 and exact band operator identity."""
        free_bi = MultilayerHubbardModel(
            lx=3,
            ly=2,
            n_layers=2,
            t=1.0,
            t_prime=-0.2,
            t_perp=0.85,
            U=0.0,
            J_perp=0.0,
            V_perp=0.0,
            V_intra=0.0,
            n_up=4,
            n_down=4,
        )
        r_free = free_bi.exact_sector_ed(compute_gap=False, use_cpp=False)
        # Raw interlayer pair correlator is O(0.1) from single-particle bonding hopping, while connected vanishes identically!
        vr_raw = np.asarray(r_free["pair_interlayer_rung_matrix_raw"], dtype=np.float64)
        vr_conn = np.asarray(r_free["pair_interlayer_rung_matrix_conn"], dtype=np.float64)
        ib_conn = np.asarray(r_free["pair_intralayer_bond_matrix_conn"], dtype=np.float64)
        self.assertGreater(float(np.max(np.abs(vr_raw))), 0.05)
        self.assertLess(float(np.max(np.abs(vr_conn))), 1e-12)
        self.assertLess(float(np.max(np.abs(ib_conn))), 1e-12)
        self.assertAlmostEqual(r_free["pair_onsite_swave_nonlocal_sum"], 0.0, places=12)
        self.assertAlmostEqual(r_free["pair_band_BA_interband_nonlocal_sum"], 0.0, places=12)
        self.assertEqual(r_free["dominant_pairing_regime"], "noninteracting_wick_zero")

        # Correlated bilayer band operator identity: P_BB + P_AA - 2 * P_BA == 2 * P_interlayer_nonlocal_sum
        corr_bi = MultilayerHubbardModel(
            lx=2,
            ly=2,
            n_layers=2,
            t=1.0,
            t_perp=1.2,
            U=8.0,
            J_perp=0.6,
            n_up=3,
            n_down=3,
        )
        r_corr = corr_bi.exact_sector_ed(compute_gap=False, use_cpp=False)
        self.assertAlmostEqual(
            r_corr["pair_spm_band_contrast_nonlocal_sum"],
            2.0 * r_corr["pair_interlayer_nonlocal_sum"],
            places=12,
        )
        self.assertLess(r_corr["pair_band_BA_interband_nonlocal_sum"], -0.01)

    def test_bilayer_3x2x2_dwave_to_interlayer_spm_crossover(self):
        """Verifies intralayer d_{x^2-y^2} sign reversal at weak t_perp vs interlayer s_+- dominance at strong (t_perp, J_perp)."""
        weak_bi = MultilayerHubbardModel(
            lx=3,
            ly=2,
            n_layers=2,
            t=1.0,
            t_perp=0.25,
            U=8.0,
            J_perp=0.0,
            n_up=4,
            n_down=4,
        )
        strong_bi = MultilayerHubbardModel(
            lx=3,
            ly=2,
            n_layers=2,
            t=1.0,
            t_perp=1.2,
            U=8.0,
            J_perp=0.8,
            n_up=4,
            n_down=4,
        )
        r_weak = weak_bi.exact_sector_ed(compute_gap=False, use_cpp=False)
        r_strong = strong_bi.exact_sector_ed(compute_gap=False, use_cpp=False)

        # Weak interlayer coupling: site-disjoint parallel > 0, perpendicular < 0 => intralayer d_{x^2-y^2} sign reversal!
        self.assertTrue(r_weak["has_site_disjoint_perp_bonds"])
        self.assertTrue(r_weak["intralayer_dwave_sign_reversal"])
        self.assertGreater(r_weak["pair_intralayer_parallel_disjoint_mean"], 0.01)
        self.assertLess(r_weak["pair_intralayer_perp_disjoint_mean"], -0.01)
        self.assertEqual(r_weak["dominant_pairing_regime"], "intralayer_dwave_bond_singlet_dominant")

        # Strong La_3Ni_2O_7-like interlayer coupling: interlayer s_+- dominates with P_BA^conn < 0 and deeply negative rung <S_0.S_1>
        self.assertGreater(r_strong["pair_interlayer_nonlocal_nn_mean"], 2.5 * r_weak["pair_interlayer_nonlocal_nn_mean"])
        self.assertLess(r_strong["pair_band_BA_interband_nonlocal_sum"], -0.05)
        self.assertLess(r_strong["mean_interlayer_rung_spin_corr"], -0.22)
        self.assertLess(r_strong["mean_interlayer_rung_spin_corr"], 3.0 * r_weak["mean_interlayer_rung_spin_corr"])
        self.assertTrue(r_strong["s_pm_sign_reversal_verified"])
        self.assertEqual(r_strong["dominant_pairing_regime"], "interlayer_singlet_spm_wave_dominant")

    def test_trilayer_2x2x3_mirror_symmetry_and_inner_outer_self_doping(self):
        """Verifies exact outer-plane mirror symmetry |n_0 - n_2| < 1e-11 and inner/outer plane self-doping response."""
        tri_pos = MultilayerHubbardModel(
            lx=2,
            ly=2,
            n_layers=3,
            t=1.0,
            t_perp=0.5,
            U=8.0,
            delta_eps_inner=+0.6,
            n_up=5,
            n_down=5,
        )
        tri_neg = MultilayerHubbardModel(
            lx=2,
            ly=2,
            n_layers=3,
            t=1.0,
            t_perp=0.5,
            U=8.0,
            delta_eps_inner=-0.6,
            n_up=5,
            n_down=5,
        )
        r_pos = tri_pos.exact_sector_ed(compute_gap=False, tol=1e-13, use_cpp=False)
        r_neg = tri_neg.exact_sector_ed(compute_gap=False, tol=1e-13, use_cpp=False)

        self.assertLess(r_pos["outer_layer_mirror_asymmetry"], 1e-10)
        self.assertLess(r_neg["outer_layer_mirror_asymmetry"], 1e-10)
        # Positive inner potential pushes electrons to outer planes (n_IP < n_OP), negative pulls electrons to inner plane (n_IP > n_OP)
        self.assertLess(r_pos["inner_plane_density"], r_pos["outer_plane_density"])
        self.assertGreater(r_neg["inner_plane_density"], r_neg["outer_plane_density"])

    def test_12coset_camps_dimer_disentangling_and_ed_parity(self):
        """Verifies exact chi=1 (S_EE=0) bonding-dimer disentangling by 12-coset CAMPS and 2x2x2 ED energy/parity parity."""
        # 0. Exact algebraic Z_2^F parity commutation on all 12 parity-even 2-site Clifford cosets: w^dag (Z_0 Z_1) w == +Z_0 Z_1
        from equipoise.camps import CL2_PARITY_EVEN_FERMION_COSETS

        z0z1 = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.complex128)
        for coset in CL2_PARITY_EVEN_FERMION_COSETS:
            self.assertLess(float(np.linalg.norm(coset.unitary_dag @ z0z1 @ coset.unitary - z0z1)), 1e-14)

        # 1. Decoupled non-interacting bilayer bonding dimers (t = 0, t_perp = 1.5, U = 0):
        #    12-coset CAMPS disentangles every vertical bonding state (|10> + |01>)/sqrt(2) to S_EE = 0 (chi = 1),
        #    whereas standard MPS must carry ln(2) = 0.693147 across every vertical rung bond!
        dimer = MultilayerHubbardModel(
            lx=2,
            ly=1,
            n_layers=2,
            t=0.0,
            t_perp=1.5,
            U=0.0,
            n_up=2,
            n_down=2,
        )
        r_ed_d = dimer.exact_sector_ed(compute_gap=False, use_cpp=False)
        r_camps_d = run_multilayer_hubbard_camps(dimer, method="camps", chi_max=8, n_sweeps=6, seed=42, use_cpp=False)
        r_mps_d = run_multilayer_hubbard_camps(dimer, method="mps", chi_max=8, n_sweeps=6, seed=42, use_cpp=False)

        self.assertAlmostEqual(r_ed_d["energy"], -6.0, places=11)
        self.assertAlmostEqual(r_camps_d["energy"], -6.0, places=9)
        self.assertAlmostEqual(r_mps_d["energy"], -6.0, places=9)
        self.assertLess(r_camps_d["mean_interlayer_bond_entropy"], 1e-10)
        self.assertGreater(r_mps_d["mean_interlayer_bond_entropy"], 0.68)
        self.assertAlmostEqual(r_camps_d["fermion_parity_expectation"], 1.0, places=11)

        # 2. Correlated 2 x 1 x 2 (P = 8) & 2 x 2 x 2 (P = 16) Bilayer Hubbard-Heisenberg: CAMPS vs ED
        bi_212 = MultilayerHubbardModel(
            lx=2, ly=1, n_layers=2, t=1.0, t_perp=1.2, U=6.0, J_perp=0.6, n_up=1, n_down=1
        )
        r_ed_212 = bi_212.exact_sector_ed(compute_gap=False, use_cpp=False)
        r_camps_212 = run_multilayer_hubbard_camps(
            bi_212, method="camps", chi_max=16, n_sweeps=8, n_trials=1, seed=42, use_cpp=False
        )
        self.assertLess(abs(r_camps_212["energy_per_spin"] - r_ed_212["energy_per_spin"]), 1e-5)

        bi_222 = MultilayerHubbardModel(
            lx=2,
            ly=2,
            n_layers=2,
            t=1.0,
            t_perp=1.2,
            U=6.0,
            J_perp=0.6,
            n_up=3,
            n_down=3,
        )
        r_ed_222 = bi_222.exact_sector_ed(compute_gap=False, use_cpp=False)
        r_camps_222 = run_multilayer_hubbard_camps(
            bi_222, method="camps", chi_max=36, n_sweeps=10, n_trials=2, seed=42, use_cpp=False
        )
        self.assertLess(abs(r_camps_222["energy_per_spin"] - r_ed_222["energy_per_spin"]), 5e-3)
        # Penalty-constrained finite-chi MPS tensor truncation maintains <(-1)^N> = +1 within penalty/SVD precision (~1e-8..1e-6)
        self.assertAlmostEqual(r_camps_222["fermion_parity_expectation"], 1.0, delta=1e-5)
        self.assertAlmostEqual(r_camps_222["measured_n_elec"], 6.0, places=2)

    def test_lab_cli_mcp_guardrails_and_zero_cdn_html(self):
        """Verifies SpinModelSpec, Lab guardrails, CLI, MCP JSON-RPC, and zero-CDN HTML explorer rendering."""
        spec = SpinModelSpec(
            family="multilayer_hubbard_2d",
            l1=2,
            l2=2,
            n_layers=2,
            boundary="open",
            t=1.0,
            t_perp=1.1,
            U=6.0,
            J_perp=0.5,
            n_up=3,
            n_down=3,
        )
        ana = analyze_model(spec)
        self.assertEqual(ana["hamiltonian_summary"]["num_spins"], 16)
        self.assertTrue(ana["symmetries"]["global_fermion_parity_conserved"])
        self.assertTrue(ana["symmetries"]["u1_charge_conserved"])
        self.assertTrue(ana["solver_eligibility"]["ed"]["eligible"])
        self.assertTrue(ana["solver_eligibility"]["camps"]["eligible"])
        self.assertFalse(ana["solver_eligibility"]["majorana_qmc"]["eligible"])
        self.assertFalse(ana["solver_eligibility"]["aklt_exact"]["eligible"])
        self.assertFalse(ana["solver_eligibility"]["free_majorana"]["eligible"])
        self.assertFalse(ana["solver_eligibility"]["stabilizer"]["eligible"])

        with self.assertRaises(SolverRefusalError):
            run_experiment(spec, solver="majorana_qmc", temperature=0.2)
        with self.assertRaises(SolverRefusalError):
            run_experiment(spec, solver="aklt_exact")

        est = estimate_resources(spec, solver="auto")
        self.assertTrue(est["eligible"])

        cmp_res = compare_solvers(spec, solvers=["ed", "camps"], chi_max=28, n_sweeps=8, n_trials=2, use_cpp=False)
        self.assertTrue(cmp_res["comparison"]["per_solver"]["ed"]["eligible"])
        self.assertTrue(cmp_res["comparison"]["per_solver"]["camps"]["eligible"])
        self.assertLess(cmp_res["comparison"]["per_solver"]["camps"]["abs_energy_error_per_spin"], 8e-3)

        scn = scan_parameter(spec, "J_perp", [0.0, 0.6], solvers=["ed"], compute_gap=False, use_cpp=False)
        self.assertEqual(len(scn["points"]), 2)
        lab_html = render_experiment_html(scn)
        self.assertNotIn("https://", lab_html)
        self.assertNotIn("http://", lab_html)

        # CLI run test
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "run",
                    "--model",
                    "multilayer_hubbard_2d",
                    "--l1",
                    "2",
                    "--l2",
                    "1",
                    "--layers",
                    "2",
                    "--t",
                    "1.0",
                    "--t-perp",
                    "1.0",
                    "--U",
                    "4.0",
                    "--J-perp",
                    "0.4",
                    "--n-up",
                    "1",
                    "--n-down",
                    "1",
                    "--solver",
                    "ed",
                    "--no-cpp",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        cli_out = json.loads(buf.getvalue())
        self.assertTrue(cli_out["eligible"])
        self.assertEqual(cli_out["spec"]["family"], "multilayer_hubbard_2d")

        # MCP dispatcher test
        disp = EquipoiseMcpDispatcher()
        mcp_res = disp.call_tool(
            "analyze_model",
            {"model_spec": {"family": "multilayer_hubbard_2d", "l1": 2, "l2": 2, "n_layers": 3, "delta_eps_inner": -0.4}},
        )
        self.assertEqual(mcp_res["hamiltonian_summary"]["num_spins"], 24)

        # Standalone 4-tab HTML explorer zero-CDN test
        demo_html = render_multilayer_hubbard_html(
            {
                "bilayer_scan": [r_ed_222 := cmp_res["runs"]["ed"]["observables"]],
                "trilayer_scan": [r_ed_222],
                "camps_benchmarks": [
                    {
                        "label": "2x2x2 test",
                        "ed": r_ed_222,
                        "camps": cmp_res["runs"]["camps"]["observables"],
                        "mps": cmp_res["runs"]["camps"]["observables"],
                    }
                ],
            }
        )
        self.assertIn("Pairing in Bilayer and Trilayer Hubbard Models", demo_html)
        # Zero-CDN: no external script, style sheet or image. The only external URL is the repository link
        # in the shared navigation bar.
        self.assertIsNone(re.search(r'(?:src|href)="https?://(?!github\.com/northriv/equipoise")', demo_html))
        self.assertEqual(demo_html.count("https://"), demo_html.count('href="https://github.com/northriv/equipoise"'))
        demo_html_no_data = "\n".join(
            ln for ln in demo_html.splitlines() if not ln.startswith("const DATA = ")
        )
        self.assertNotIn("{{", demo_html_no_data)
        self.assertNotIn("}}", demo_html_no_data)


if __name__ == "__main__":
    unittest.main()
