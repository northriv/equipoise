# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Comprehensive mathematical, physical, CLI, and MCP JSON-RPC 2.0 verification tests
for the Equipoise Agentic Quantum Spin Laboratory (`equipoise.lab`, `equipoise.cli`,
and `equipoise.mcp_server`).
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import pathlib
import sys
import tempfile
import time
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
    build_pauli_hamiltonian,
    compare_solvers,
    estimate_resources,
    list_supported_models,
    pauli_commutator_table,
    render_experiment_html,
    run_experiment,
    scan_parameter,
)
from equipoise.mcp_server import EquipoiseMcpDispatcher, serve_stdio  # noqa: E402


def _pauli_table_to_dense(table: PauliSumTable) -> np.ndarray:
    """Reconstructs explicit 2^P x 2^P dense complex128 matrix for small-P test verification."""
    p = table.num_qubits
    mats = {
        (0, 0): np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
        (1, 0): np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        (0, 1): np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
        (1, 1): np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    }
    dim = 1 << p
    out = np.zeros((dim, dim), dtype=np.complex128)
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


class TestEquipoiseLabAndMCP(unittest.TestCase):
    def test_symbolic_pauli_commutator_vs_dense_matrix_exact(self):
        spec = SpinModelSpec(
            family="jkgamma_j3",
            l1=2,
            l2=2,
            bc_x="periodic",
            bc_y="periodic",
            J=0.37,
            K=-0.83,
            Gamma=0.21,
            J3=0.11,
            B_cubic=(0.13, -0.07, 0.19),
        )
        h_tab, p_tab, _ = build_pauli_hamiltonian(spec)
        w0_tab = PauliSumTable(
            spec.P,
            p_tab.x_bits[0:1].copy(),
            p_tab.z_bits[0:1].copy(),
            p_tab.signs[0:1].copy(),
            np.array([1.0], dtype=np.float64),
        )

        comm_tab, hs_symbolic = pauli_commutator_table(h_tab, w0_tab)
        h_dense = _pauli_table_to_dense(h_tab)
        w0_dense = _pauli_table_to_dense(w0_tab)
        comm_dense_exact = -1.0j * (h_dense @ w0_dense - w0_dense @ h_dense)
        comm_dense_from_tab = _pauli_table_to_dense(comm_tab)

        self.assertTrue(np.allclose(comm_dense_from_tab, comm_dense_exact, atol=1e-13))
        raw_comm = h_dense @ w0_dense - w0_dense @ h_dense
        hs_dense = math.sqrt(float(np.real(np.trace(raw_comm.conj().T @ raw_comm))) / (1 << spec.P))
        self.assertAlmostEqual(hs_symbolic, hs_dense, places=12)

    def test_symmetry_detection_klein_duality_and_geometry_warnings(self):
        # 0. Ambiguity checklist tracks defaulted vs explicit keys and previews exact Hamiltonian formula
        under_spec = SpinModelSpec.from_dict({"family": "kitaev_honeycomb", "h111": 0.2})
        ana_under = analyze_model(under_spec)
        self.assertIn("S = sigma/2", ana_under["hamiltonian_preview"])
        chk_by_param = {c["parameter"]: c for c in ana_under["assumption_checklist"]}
        self.assertFalse(chk_by_param["Kitaev sign & spin operator scale"]["explicitly_specified"])
        self.assertTrue(chk_by_param["Magnetic field direction & g-tensor"]["explicitly_specified"])
        self.assertFalse(chk_by_param["Lattice cluster size & boundary conditions"]["explicitly_specified"])

        # 1. Pure Kitaev 3x3 torus: exact [H, W_p] = 0, no l2=2 trap, free_majorana + majorana_qmc eligible
        pure_k = SpinModelSpec(family="jkgamma_j3", l1=3, l2=3, boundary="torus", J=0.0, K=1.0, Gamma=0.0, J3=0.0)
        ana_k = analyze_model(pure_k)
        self.assertTrue(ana_k["symmetries"]["plaquette_flux_conserved"])
        self.assertEqual(ana_k["symmetries"]["max_flux_commutator_hs_norm"], 0.0)
        self.assertTrue(ana_k["symmetries"]["time_reversal_invariant"])
        self.assertTrue(ana_k["solver_eligibility"]["free_majorana"]["eligible"])
        self.assertTrue(ana_k["solver_eligibility"]["majorana_qmc"]["eligible"])

        # 2. Kitaev-Heisenberg on 4x2 torus: Klein duality exact + l2=2 periodic handle warning
        kh_4x2 = SpinModelSpec(family="kitaev_heisenberg", l1=4, l2=2, boundary="torus", J=0.15, K=0.85)
        ana_kh = analyze_model(kh_4x2)
        self.assertFalse(ana_kh["symmetries"]["plaquette_flux_conserved"])
        self.assertGreater(ana_kh["symmetries"]["max_flux_commutator_hs_norm"], 0.1)
        kd = ana_kh["symmetries"]["klein_duality"]
        self.assertIsNotNone(kd)
        self.assertAlmostEqual(kd["J_dual"], -0.15, places=8)
        self.assertAlmostEqual(kd["K_dual"], 1.15, places=8)
        self.assertTrue(kd["commensurate_on_current_lattice"])
        self.assertTrue(any("l2 = 2" in w for w in ana_kh["geometry_warnings"]))
        # A short periodic l1 is flagged too, and small tori carry the degeneracy note
        ana_23 = analyze_model(SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=3, boundary="torus", K=1.0))
        self.assertTrue(any("l1 = 2" in w for w in ana_23["geometry_warnings"]))
        self.assertTrue(any("Small torus" in w for w in ana_23["geometry_warnings"]))

        # 3. Odd-length SU(2) Heisenberg chain at B=0: SU(2) + Kramers doublet guarantee
        odd_chain = SpinModelSpec(family="heisenberg_xyz_chain", num_spins=7, boundary="open", Jx=1.0, Jy=1.0, Jz=1.0)
        ana_odd = analyze_model(odd_chain)
        self.assertTrue(ana_odd["symmetries"]["su2_spin_rotation_conserved"])
        self.assertEqual(ana_odd["symmetries"]["u1_conserved_spin_axes"], ["x", "y", "z"])
        self.assertTrue(ana_odd["symmetries"]["time_reversal_invariant"])
        self.assertTrue(ana_odd["symmetries"]["kramers_degeneracy_guaranteed"])

        # 4. XXZ chain in Bz field: U(1) z-axis only, broken time-reversal
        xxz_bz = SpinModelSpec(
            family="heisenberg_xyz_chain",
            num_spins=6,
            boundary="torus",
            Jx=1.0,
            Jy=1.0,
            Jz=0.4,
            B_cubic=(0.0, 0.0, 0.25),
        )
        ana_xxz = analyze_model(xxz_bz)
        self.assertFalse(ana_xxz["symmetries"]["su2_spin_rotation_conserved"])
        self.assertEqual(ana_xxz["symmetries"]["u1_conserved_spin_axes"], ["z"])
        self.assertFalse(ana_xxz["symmetries"]["time_reversal_invariant"])

    def test_solver_guardrail_refusals(self):
        frust = SpinModelSpec(family="jkgamma_j3", l1=2, l2=3, boundary="cylinder", J=0.2, K=0.8, Gamma=0.1, h111=0.15)
        with self.assertRaises(SolverRefusalError) as ctx_qmc:
            run_experiment(frust, solver="qmc", temperature=0.2)
        self.assertFalse(ctx_qmc.exception.structured["eligible"])
        self.assertGreater(ctx_qmc.exception.structured["symmetries"]["max_flux_commutator_hs_norm"], 0.0)

        big = SpinModelSpec(family="jkgamma_j3", l1=4, l2=3, boundary="cylinder", J=0.2, K=0.8)
        with self.assertRaises(SolverRefusalError) as ctx_ed:
            run_experiment(big, solver="ed")
        self.assertIn("camps", ctx_ed.exception.structured["recommended_alternatives"])

        with self.assertRaises(SolverRefusalError):
            run_experiment(frust, solver="ed", temperature=0.5)

        huge = SpinModelSpec(family="jkgamma_j3", l1=10, l2=10, boundary="cylinder", J=0.2, K=0.8)
        est_huge = estimate_resources(huge, solver="auto")
        self.assertFalse(est_huge["eligible"])

    def test_all_six_model_families_and_solver_cross_validation(self):
        self.assertEqual(len(list_supported_models()), 20)

        # 1. 2D Toric Code: exact stabilizer vs ED, then perturbed Toric Code: ED vs CAMPS
        tc = SpinModelSpec(family="toric_code_2d", l1=2, l2=2, Je=1.0, Jm=1.0)
        res_tc_stab = run_experiment(tc, solver="stabilizer")
        res_tc_ed = run_experiment(tc, solver="ed", compute_gap=True)
        self.assertAlmostEqual(res_tc_stab["observables"]["energy_per_spin"], -1.0, places=12)
        self.assertAlmostEqual(res_tc_ed["observables"]["energy_per_spin"], -1.0, places=10)
        self.assertAlmostEqual(res_tc_stab["observables"]["topological_entropy_gamma"], math.log(2.0), places=12)

        tc_pert = SpinModelSpec(family="toric_code_2d", l1=2, l2=2, Je=1.0, Jm=1.0, hx_toric=0.15, hz_toric=0.10)
        with self.assertRaises(SolverRefusalError):
            run_experiment(tc_pert, solver="stabilizer")
        cmp_tc = compare_solvers(tc_pert, solvers=["ed", "camps"], chi_max=16, n_sweeps=6)
        self.assertLess(cmp_tc["comparison"]["per_solver"]["camps"]["abs_energy_error_per_spin"], 1e-4)

        # 2. Pure 2D Kitaev honeycomb: free_majorana vs ED + sign-free Majorana QMC
        kit = SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=3, boundary="torus", K=1.0)
        r_maj = run_experiment(kit, solver="free_majorana")
        r_ed = run_experiment(kit, solver="ed", compute_gap=False)
        self.assertAlmostEqual(r_maj["observables"]["energy_per_spin"], r_ed["observables"]["energy_per_spin"], places=9)
        r_qmc = run_experiment(kit, solver="majorana_qmc", temperatures=[0.05, 0.5, 2.0], n_sweeps=40, seed=7)
        self.assertEqual(len(r_qmc["observables"]["temperatures"]), 3)
        # Energy rises monotonically with T by far more than the statistical error; <W_p> on this 2x3 torus is
        # not a robust discriminator (degenerate flux sectors, T = 0.05 above the flux-ordering scale).
        e_qmc = r_qmc["observables"]["energy_per_spin"]
        self.assertLess(e_qmc[0], e_qmc[1])
        self.assertLess(e_qmc[1], e_qmc[2])
        self.assertLess(abs(e_qmc[0] - r_ed["observables"]["energy_per_spin"]), 0.02)
        qmc_stat = r_qmc["certificate"]["statistical_error"]
        self.assertIsNotNone(qmc_stat["max_specific_heat_err"])
        self.assertIsNotNone(qmc_stat["max_energy_err_per_spin"])
        self.assertIsNotNone(qmc_stat["min_replica_swap_acceptance_rate"])
        self.assertIsNone(r_ed["certificate"]["ground_state_degenerate"])  # gap not computed above
        cert_gap = run_experiment(kit, solver="ed", compute_gap=True)["certificate"]
        self.assertTrue(cert_gap["ground_state_degenerate"])
        self.assertIn("degeneracy_warning", cert_gap)
        qmc_cert = r_qmc["certificate"]
        self.assertIn("hamiltonian_formula", qmc_cert)
        self.assertIn("convergence_criteria", qmc_cert)
        self.assertIsNotNone(qmc_cert["statistical_error"])
        self.assertEqual(qmc_cert["execution_environment"]["seed"], 7)
        self.assertEqual(qmc_cert["finite_size_constraints"]["num_spins"], 12)

        # 3. Frustrated J-K-Gamma-J3 + field: ED vs CAMPS vs MPS + pure-Python parity
        jkg = SpinModelSpec(
            family="jkgamma_j3",
            l1=2,
            l2=2,
            boundary="cylinder",
            J=0.3,
            K=0.7,
            Gamma=0.15,
            J3=0.05,
            h111=0.2,
        )
        cmp_jkg = compare_solvers(jkg, solvers=["ed", "camps", "mps"], chi_max=16, n_sweeps=8, n_trials=2)
        self.assertLess(cmp_jkg["comparison"]["per_solver"]["camps"]["abs_energy_error_per_spin"], 1e-5)
        r_py = run_experiment(jkg, solver="ed", compute_gap=True, use_cpp=False)
        self.assertAlmostEqual(
            r_py["observables"]["energy_per_spin"],
            cmp_jkg["comparison"]["per_solver"]["ed"]["energy_per_spin"],
            places=10,
        )

        # 4. 1D XYZ + DM chain: ED vs CAMPS
        xyz = SpinModelSpec(
            family="heisenberg_xyz_chain",
            num_spins=8,
            boundary="torus",
            Jx=1.0,
            Jy=0.8,
            Jz=1.2,
            Dm=(0.0, 0.0, 0.15),
        )
        cmp_xyz = compare_solvers(xyz, solvers=["ed", "camps"], chi_max=16, n_sweeps=8)
        self.assertLess(cmp_xyz["comparison"]["per_solver"]["camps"]["abs_energy_error_per_spin"], 1e-5)

        # 5. 3D Hyperhoneycomb Weyl spin liquid: free_majorana (S = sigma/2 => E_0/P ~ -0.197 * K)
        hh = SpinModelSpec(family="hyperhoneycomb_3d", l1=2, l2=2, l3=2, K=1.0)
        r_hh = run_experiment(hh, solver="free_majorana")
        self.assertAlmostEqual(r_hh["observables"]["energy_per_spin"], -0.197, delta=0.03)

        # 6. Generalized d = 3 Spin-1 Haldane / AKLT chain: aklt_exact vs ED vs MPS + qubit CAMPS refusal
        s1_ak = SpinModelSpec(family="spin1_haldane_chain", n_sites=6, boundary="open", J=1.0, beta_bq=1.0 / 3.0)
        with self.assertRaises(SolverRefusalError):
            run_experiment(s1_ak, solver="camps")
        cmp_s1 = compare_solvers(s1_ak, solvers=["aklt_exact", "ed", "mps"], chi_max=10, n_sweeps=6, n_trials=1)
        self.assertLess(cmp_s1["comparison"]["per_solver"]["aklt_exact"]["abs_energy_error_per_spin"], 1e-10)
        self.assertLess(cmp_s1["comparison"]["per_solver"]["mps"]["abs_energy_error_per_spin"], 1e-8)

    def test_cli_subcommands_and_html_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            html_file = str(pathlib.Path(tmp) / "scan.html")
            json_file = str(pathlib.Path(tmp) / "scan.json")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["models", "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(len(json.loads(buf.getvalue())), 20)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "scan",
                        "--model",
                        "kitaev_heisenberg",
                        "--l1",
                        "2",
                        "--l2",
                        "2",
                        "--boundary",
                        "torus",
                        "--K",
                        "1.0",
                        "--param",
                        "J",
                        "--values",
                        "0.0,0.1,0.2",
                        "--solvers",
                        "ed",
                        "--json",
                        "--json-out",
                        json_file,
                        "--html-out",
                        html_file,
                    ]
                )
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(len(parsed["points"]), 3)
            html_text = pathlib.Path(html_file).read_text(encoding="utf-8")
            self.assertIn("Equipoise Spin Lab", html_text)
            self.assertNotIn("https://", html_text)
            self.assertNotIn("http://", html_text)

            # Refusal returns exit code 2
            err_buf = io.StringIO()
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc_ref = cli_main(["run", "--model", "jkgamma_j3", "--l1", "2", "--l2", "2", "--J", "0.3", "--K", "0.7", "--solver", "qmc"])
            self.assertEqual(rc_ref, 2)

    def test_mcp_jsonrpc_stdio_both_framings_and_async_jobs(self):
        # 1. Newline-delimited JSON-RPC 2.0 framing
        reqs_nl = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "run_experiment",
                    "arguments": {
                        "model_spec": {"family": "jkgamma_j3", "l1": 2, "l2": 2, "J": 0.3, "K": 0.7},
                        "solver": "qmc",
                    },
                },
            },
        ]
        stdin_nl = io.BytesIO("".join(json.dumps(r) + "\n" for r in reqs_nl).encode("utf-8"))
        stdout_nl = io.BytesIO()
        serve_stdio(stdin=stdin_nl, stdout=stdout_nl)
        lines = [json.loads(line) for line in stdout_nl.getvalue().decode("utf-8").splitlines() if line.strip()]
        self.assertEqual(len(lines), 3)  # notification emits no response
        self.assertEqual(lines[0]["result"]["serverInfo"]["name"], "equipoise-spin-lab")
        self.assertIn("Snapshot", lines[0]["result"]["instructions"])
        self.assertEqual(len(lines[1]["result"]["tools"]), 12)
        self.assertTrue(lines[2]["result"]["isError"])
        refusal_payload = json.loads(lines[2]["result"]["content"][0]["text"])
        self.assertFalse(refusal_payload["eligible"])

        # 2. Content-Length header framing
        req_cl = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "analyze_model",
                    "arguments": {"model_spec": {"family": "toric_code_2d", "l1": 3, "l2": 3}},
                },
            }
        ).encode("utf-8")
        framed_in = io.BytesIO(f"Content-Length: {len(req_cl)}\r\n\r\n".encode("ascii") + req_cl)
        framed_out = io.BytesIO()
        serve_stdio(stdin=framed_in, stdout=framed_out)
        raw_resp = framed_out.getvalue()
        self.assertTrue(raw_resp.startswith(b"Content-Length: "))
        _, body_bytes = raw_resp.split(b"\r\n\r\n", 1)
        cl_msg = json.loads(body_bytes.decode("utf-8"))
        self.assertFalse(cl_msg["result"]["isError"])
        tc_ana = json.loads(cl_msg["result"]["content"][0]["text"])
        self.assertTrue(tc_ana["symmetries"]["stabilizer_exact"])

        # 3. Async job lifecycle (start_async_job -> get_job_status)
        disp = EquipoiseMcpDispatcher()
        started = disp.call_tool(
            "start_async_job",
            {
                "action": "run_experiment",
                "params": {
                    "model_spec": {"family": "heisenberg_xyz_chain", "num_spins": 6, "Jx": 1.0, "Jy": 1.0, "Jz": 1.0},
                    "solver": "ed",
                },
            },
        )
        job_id = started["job_id"]
        deadline = time.time() + 10.0
        status_rec = disp.call_tool("get_job_status", {"job_id": job_id})
        while status_rec["status"] == "running" and time.time() < deadline:
            time.sleep(0.02)
            status_rec = disp.call_tool("get_job_status", {"job_id": job_id})
        self.assertEqual(status_rec["status"], "completed")
        self.assertTrue(status_rec["result"]["eligible"])


if __name__ == "__main__":
    unittest.main()
