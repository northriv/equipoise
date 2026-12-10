# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Verification tests for Equipoise's KAME-style embedded Python kernel, `.ipynb` notebook
tools, Copy-on-Write STM `Root()` / `Snapshot()` intermediate-state payloads, and
cooperative `stop_job` cancellation across both pure-Python and C++20 `kamestm` backends.
"""

from __future__ import annotations

import io
import json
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

import equipoise as eq  # noqa: E402
from equipoise.mcp_server import EquipoiseMcpDispatcher, serve_stdio  # noqa: E402


class TestNotebookMcpAndStmPayloads(unittest.TestCase):
    def test_embedded_kernel_bare_expression_stm_transactions_and_html_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            disp = EquipoiseMcpDispatcher(workspace_dir=tmp)

            api_doc = disp.call_tool("equipoise_api", {"topic": "all"})
            self.assertIn("Snapshot", api_doc["stm_snapshot"])
            self.assertEqual(len(api_doc["models"]), len(eq.list_supported_models()))
            self.assertEqual(len(api_doc["models"]), 20)

            # 1. Bare expression evaluation, persistent globals, stdout isolation
            r1 = disp.call_tool(
                "execute_code",
                {
                    "code": (
                        "x_val = 7\n"
                        "print('hello kernel')\n"
                        "x_val * 6"
                    )
                },
            )
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["stdout"].strip(), "hello kernel")
            self.assertEqual(r1["result"], "42")

            # 2. KAME-style ValueStmNode atomic Transaction & immutable Snapshot
            r2 = disp.call_tool(
                "execute_code",
                {
                    "code": (
                        "sc = Root()['scratch']\n"
                        "sc['a'] = 1.5\n"
                        "sc['b'] = 0.0\n"
                        "na, nb = sc['a'], sc['b']\n"
                        "def _tx(tr):\n"
                        "    tr[na] = 3.25\n"
                        "    tr[nb] = float(tr[na]) * 2.0\n"
                        "sc.iterate_commit(_tx)\n"
                        "(Snapshot(na), Snapshot(nb))"
                    )
                },
            )
            self.assertTrue(r2["ok"])
            self.assertEqual(r2["result"], "(3.25, 6.5)")

            # 3. Standalone HTML explorer return value is auto-saved instead of flooding text repr
            r3 = disp.call_tool(
                "execute_code",
                {
                    "code": (
                        "sp = SpinModelSpec(family='heisenberg_xyz_chain', num_spins=4, J=1.0)\n"
                        "res_ed = eq.run_experiment(sp, solver='ed', use_cpp=False)\n"
                        "eq.render_experiment_html(res_ed)"
                    )
                },
            )
            self.assertTrue(r3["ok"])
            self.assertIsNone(r3["result"])
            self.assertEqual(len(r3["plots"]), 1)
            self.assertEqual(r3["plots"][0]["mimeType"], "text/html")
            self.assertTrue(pathlib.Path(r3["plots"][0]["path"]).is_file())

    def test_notebook_ipynb_lifecycle_and_busy_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            nb_path = pathlib.Path(tmp) / "bilayer_lab.ipynb"
            disp = EquipoiseMcpDispatcher(workspace_dir=tmp, notebook_path=nb_path)

            st0 = disp.call_tool("notebook_status", {})
            self.assertFalse(st0["exists_on_disk"])
            self.assertFalse(st0["kernel_busy"])

            # Insert markdown header & two code cells
            e0 = disp.call_tool(
                "notebook_edit",
                {
                    "index": -1,
                    "mode": "insert",
                    "cell_type": "markdown",
                    "source": "# Bilayer Hubbard Experiment\n",
                },
            )
            self.assertTrue(e0["ok"])
            self.assertIn("reload", e0["reload_notice"].lower())

            disp.call_tool(
                "notebook_edit",
                {
                    "index": -1,
                    "mode": "insert",
                    "cell_type": "code",
                    "source": "spec = SpinModelSpec(family='hubbard_1d', n_sites=4, U=4.0)\n",
                },
            )
            disp.call_tool(
                "notebook_edit",
                {
                    "index": -1,
                    "mode": "insert",
                    "cell_type": "code",
                    "source": "eq.analyze_model(spec)['symmetries']\n",
                },
            )

            rd = disp.call_tool("notebook_read", {"with_outputs": True})
            self.assertEqual(rd["cell_count"], 3)
            self.assertEqual(rd["cells"][0]["cell_type"], "markdown")
            self.assertIn("hubbard_1d", rd["cells"][1]["source"])

            # Replace cell 1 & delete cell 2
            disp.call_tool(
                "notebook_edit",
                {
                    "index": 1,
                    "mode": "replace",
                    "source": "spec = SpinModelSpec(family='hubbard_1d', n_sites=6, U=6.0)\n",
                },
            )
            disp.call_tool("notebook_edit", {"index": 2, "mode": "delete"})

            rd2 = disp.call_tool("notebook_read", {})
            self.assertEqual(rd2["cell_count"], 2)
            self.assertIn("n_sites=6", rd2["cells"][1]["source"])

            # Validate strict JSON nbformat v4 structure on disk
            raw_nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(raw_nb["nbformat"], 4)
            self.assertEqual(len(raw_nb["cells"]), 2)

            # Busy-cell edit protection
            disp.kernel._kernel_busy = True
            disp.kernel._running_cell_index = 1
            try:
                with self.assertRaises(RuntimeError):
                    disp.call_tool("notebook_edit", {"index": 1, "mode": "replace", "source": "x = 1"})
            finally:
                disp.kernel._running_cell_index = None
                disp.kernel._kernel_busy = False

    def test_pure_python_async_scan_live_snapshot_and_cooperative_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            disp = EquipoiseMcpDispatcher(workspace_dir=tmp)

            # 1. Pure-Python scan running to completion: verify immutable CoW RunSnapshot
            started = disp.call_tool(
                "execute_code_async",
                {
                    "code": (
                        "sp_py = SpinModelSpec(family='hubbard_1d', n_sites=4, boundary='open', U=4.0)\n"
                        "py_scan = eq.scan_parameter(sp_py, 'U', [0.0, 2.0, 4.0, 6.0], solvers=['ed'], use_cpp=False)\n"
                    )
                },
            )
            jid = started["job_id"]
            deadline = time.time() + 15.0
            st = disp.call_tool("get_result", {"job_id": jid})
            while st["status"] == "running" and time.time() < deadline:
                time.sleep(0.02)
                st = disp.call_tool("get_result", {"job_id": jid})
            self.assertEqual(st["status"], "done")
            self.assertEqual(st["snapshot"]["guardrail"], "CERTIFIED")
            self.assertFalse(st["snapshot"]["provisional"])

            # Verify read-only arrays & per-point scalar access via foreground execute_code
            check = disp.call_tool(
                "execute_code",
                {
                    "code": (
                        "shot = Snapshot(Root()['active'])\n"
                        "(shot.provisional, shot.values.flags.writeable, len(shot.table()), "
                        "round(float(shot.point(2)['energy_per_spin']), 6))"
                    )
                },
            )
            self.assertTrue(check["ok"])
            self.assertIn("(False, False, 4,", check["result"])

            # 2. Cooperative stop via mcp_checkpoint + interruptible sleep()
            started2 = disp.call_tool(
                "execute_code_async",
                {
                    "code": (
                        "for k in range(50):\n"
                        "    mcp_checkpoint(f'step {k}/50')\n"
                        "    Root()['scratch']['step'] = k\n"
                        "    sleep(0.05)\n"
                    )
                },
            )
            jid2 = started2["job_id"]
            deadline2 = time.time() + 5.0
            while time.time() < deadline2:
                r_mid = disp.call_tool("get_result", {"job_id": jid2})
                if r_mid["progress"].startswith("step "):
                    break
                time.sleep(0.01)
            disp.call_tool("stop_job", {"job_id": jid2})
            t_stop0 = time.time()
            while time.time() - t_stop0 < 3.0:
                r_fin = disp.call_tool("get_result", {"job_id": jid2})
                if r_fin["status"] != "running":
                    break
                time.sleep(0.01)
            self.assertEqual(r_fin["status"], "stopped")

    def test_pure_python_subpoint_variational_sweep_telemetry_and_mid_sweep_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            disp = EquipoiseMcpDispatcher(workspace_dir=tmp)

            # 1. Single pure-Python variational run_experiment streams sweep-by-sweep telemetry
            started_single = disp.call_tool(
                "execute_code_async",
                {
                    "code": (
                        "sp1 = SpinModelSpec(family='hubbard_1d', n_sites=4, boundary='open', U=4.0, n_up=2, n_down=2)\n"
                        "res1 = eq.run_experiment(sp1, solver='camps', chi_max=10, n_sweeps=5, n_trials=1, use_cpp=False)\n"
                    )
                },
            )
            jid1 = started_single["job_id"]
            deadline1 = time.time() + 20.0
            while time.time() < deadline1:
                st1 = disp.call_tool("get_result", {"job_id": jid1})
                if st1["status"] != "running":
                    break
                time.sleep(0.02)
            self.assertEqual(st1["status"], "done")
            self.assertGreaterEqual(st1["snapshot"]["stm_commits"], 3)
            chk1 = disp.call_tool(
                "execute_code",
                {
                    "code": (
                        "s = Snapshot(Root()['active'])\n"
                        "(s.kind, int(s.sweep) >= 3, len(s.sweep_energies) == int(s.sweep), s.provisional)"
                    )
                },
            )
            self.assertTrue(chk1["ok"])
            self.assertEqual(chk1["result"], "('variational_sweeps', True, True, False)")

            # 2. Pure-Python scan_parameter updates generations & energy_per_spin sweep-by-sweep BEFORE point 0 completes,
            #    and stop_job halts mid-sweep cooperatively.
            started_scan = disp.call_tool(
                "execute_code_async",
                {
                    "code": (
                        "sp_lad = SpinModelSpec(family='hubbard_2d', l1=4, l2=2, boundary='open', t=1.0, t_perp=1.0, U=4.0, n_up=3, n_down=3)\n"
                        "lad_scan = eq.scan_parameter(sp_lad, 'U', [0.0, 2.0, 4.0, 6.0], solvers=['camps'], chi_max=20, n_sweeps=10, n_trials=1, use_cpp=False)\n"
                    )
                },
            )
            jid_s = started_scan["job_id"]
            saw_subpoint_sweep = False
            deadline_s = time.time() + 25.0
            while time.time() < deadline_s:
                probe = disp.call_tool(
                    "execute_code",
                    {
                        "code": (
                            "sh = Snapshot(Root()['active'])\n"
                            "(sh.kind, sh.status, int(sh.generations[0]) if len(sh.generations) else 0, "
                            "sh.states[0] if len(sh.states) else '', int(sh.completed_units))"
                        )
                    },
                )
                if probe["ok"] and "sweeping(" in probe["result"]:
                    saw_subpoint_sweep = True
                    break
                st_s = disp.call_tool("get_result", {"job_id": jid_s})
                if st_s["status"] != "running":
                    break
                time.sleep(0.03)

            self.assertTrue(saw_subpoint_sweep, "Expected live sub-point sweeping(...) state in pure-Python scan")
            disp.call_tool("stop_job", {"job_id": jid_s})
            t_stop = time.time()
            while time.time() - t_stop < 6.0:
                st_fin = disp.call_tool("get_result", {"job_id": jid_s})
                if st_fin["status"] != "running":
                    break
                time.sleep(0.02)
            self.assertEqual(st_fin["status"], "stopped")
            self.assertTrue(st_fin["snapshot"]["provisional"])

    def test_cpp20_kamestm_live_intermediate_snapshot_tree_and_stop(self):
        if not getattr(eq.lab, "HAS_CPP", False):
            self.skipTest("equipoise_cpp extension not built")

        with tempfile.TemporaryDirectory() as tmp:
            disp = EquipoiseMcpDispatcher(workspace_dir=tmp)

            # 1. Launch an asynchronous C++20 kamestm multilayer_hubbard_2d CAMPS scan
            started = disp.call_tool(
                "execute_code_async",
                {
                    "code": (
                        "ml_spec = SpinModelSpec(\n"
                        "    family='multilayer_hubbard_2d', l1=2, l2=2, n_layers=2,\n"
                        "    boundary='open', t=1.0, t_perp=1.0, U=6.0, n_up=3, n_down=3\n"
                        ")\n"
                        "ml_scan = eq.scan_parameter(\n"
                        "    ml_spec, 't_perp', [0.5, 1.0, 1.5, 2.0],\n"
                        "    solvers=['camps'], chi_max=16, n_sweeps=6, n_trials=2\n"
                        ")\n"
                    )
                },
            )
            jid = started["job_id"]
            saw_running_provisional = False
            deadline = time.time() + 30.0
            while time.time() < deadline:
                st = disp.call_tool("get_result", {"job_id": jid})
                snap_sum = st.get("snapshot") or {}
                if st["status"] == "running" and snap_sum.get("kind") == "parameter_scan":
                    saw_running_provisional = saw_running_provisional or bool(snap_sum.get("provisional"))
                    tr_view = disp.call_tool("tree", {"path": "active", "depth": 2})["tree"]
                    self.assertIn("RunNode:parameter_scan", tr_view)
                if st["status"] != "running":
                    break
                time.sleep(0.015)

            self.assertEqual(st["status"], "done")
            self.assertEqual(st["snapshot"]["backend"], "cpp20_kamestm")
            self.assertGreaterEqual(st["snapshot"]["stm_commits"], 4)
            self.assertFalse(st["snapshot"]["provisional"])
            self.assertTrue(st["snapshot"]["certificate_issued"])

            # Verify tree() and foreground execute_code Snapshot readout over JSON-RPC stdio too
            rpc_req = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "tools/call",
                    "params": {"name": "tree", "arguments": {"path": "active", "depth": 2}},
                }
            ) + "\n"
            out_b = io.BytesIO()
            serve_stdio(stdin=io.BytesIO(rpc_req.encode("utf-8")), stdout=out_b, workspace_dir=tmp)
            rpc_resp = json.loads(out_b.getvalue().decode("utf-8").strip())
            self.assertFalse(rpc_resp["result"]["isError"])
            self.assertIn("CERTIFIED", rpc_resp["result"]["content"][0]["text"])

            # 2. Cooperative mid-flight C++20 kamestm stop_job test on a larger scan
            started_heavy = disp.call_tool(
                "execute_code_async",
                {
                    "code": (
                        "heavy_spec = SpinModelSpec(\n"
                        "    family='multilayer_hubbard_2d', l1=3, l2=2, n_layers=2,\n"
                        "    boundary='open', t=1.0, t_perp=1.0, U=8.0, n_up=5, n_down=5\n"
                        ")\n"
                        "heavy_scan = eq.scan_parameter(\n"
                        "    heavy_spec, 't_perp', [0.4, 0.7, 1.0, 1.25, 1.5, 1.8, 2.1, 2.5],\n"
                        "    solvers=['camps'], chi_max=28, n_sweeps=14, n_trials=4\n"
                        ")\n"
                    )
                },
            )
            jid_h = started_heavy["job_id"]
            # Wait until C++20 kamestm has attached its parameter_scan node array
            t_wait0 = time.time()
            while time.time() - t_wait0 < 10.0:
                st_h = disp.call_tool("get_result", {"job_id": jid_h})
                snap_h = st_h.get("snapshot") or {}
                if snap_h.get("kind") == "parameter_scan":
                    self.assertTrue(snap_h["provisional"])
                    self.assertEqual(snap_h["guardrail"], "PROVISIONAL_UNCERTIFIED")
                    break
                if st_h["status"] != "running":
                    break
                time.sleep(0.01)

            disp.call_tool("stop_job", {"job_id": jid_h})
            t_cancel0 = time.time()
            while time.time() - t_cancel0 < 8.0:
                st_h = disp.call_tool("get_result", {"job_id": jid_h})
                if st_h["status"] != "running":
                    break
                time.sleep(0.02)
            self.assertEqual(st_h["status"], "stopped")
            self.assertTrue(st_h["snapshot"]["provisional"])
            self.assertFalse(st_h["snapshot"]["certificate_issued"])


if __name__ == "__main__":
    unittest.main()
