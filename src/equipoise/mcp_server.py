# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
mcp_server.py — Zero-Dependency Model Context Protocol (MCP) JSON-RPC 2.0 Server
for the Equipoise Agentic Quantum Spin Laboratory (`python3 -m equipoise mcp`).

Speaks standard MCP JSON-RPC 2.0 over `stdio` using only the Python standard library
(auto-detecting newline-delimited JSON-RPC 2.0 per MCP 2024-11-05 / 2025-03-26 as well
as `Content-Length` framed JSON-RPC 2.0).
"""

from __future__ import annotations

import json
import pathlib
import sys
import threading
import time
import traceback
import uuid
from typing import Any, BinaryIO, Dict, List, Mapping

from . import __version__
from .lab import (
    SpinModelSpec,
    analyze_model,
    compare_solvers,
    estimate_resources,
    list_supported_models,
    render_experiment_html,
    run_experiment,
    scan_parameter,
)

MODEL_SPEC_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "description": "Declarative quantum lattice model specification (d = 2 spin-1/2 S^alpha = sigma^alpha/2, correlated Hubbard / t-V fermions, Bilayer & Trilayer 2D Multilayer Hubbard / Hubbard-Heisenberg superconductors, Single-Impurity Anderson / Kondo models, 1D Kondo-Heisenberg Lattice & Periodic Anderson heavy-fermion models, d = 3 Spin-1 Haldane / AKLT chains, and d = n_max + 1 1D Bose-Hubbard / Bosonization chains).",
    "properties": {
        "family": {
            "type": "string",
            "description": "Model family: 'kitaev_honeycomb', 'kitaev_heisenberg', 'jkgamma_j3', 'toric_code_2d', 'heisenberg_xyz_chain', 'hyperhoneycomb_3d', 'hubbard_1d', 'hubbard_2d', 'multilayer_hubbard_2d', 'tv_chain_1d', 'spin1_haldane_chain', 'bose_hubbard_1d', 'anderson_impurity_1d', 'kondo_lattice_1d', or 'periodic_anderson_1d'.",
        },
        "l1": {"type": "integer", "description": "Unit cells / sites along axis 1 (L_x for hubbard_2d, or chain length P for 1D chain)."},
        "l2": {"type": "integer", "description": "Unit cells / legs along axis 2 (L_y for hubbard_2d, circumference for 2D honeycomb/toric)."},
        "l3": {"type": "integer", "description": "Unit cells along axis 3 (for 3D hyperhoneycomb)."},
        "num_spins": {"type": "integer", "description": "Explicit spin count P for 1D 'heisenberg_xyz_chain'."},
        "boundary": {
            "type": "string",
            "enum": ["cylinder", "torus", "open"],
            "description": "Shortcut setting (bc_x, bc_y): 'cylinder'=(open, periodic), 'torus'=(periodic, periodic), 'open'=(open, open).",
        },
        "bc_x": {"type": "string", "enum": ["open", "periodic"]},
        "bc_y": {"type": "string", "enum": ["open", "periodic"]},
        "J": {"type": "number", "description": "Nearest-neighbor isotropic Heisenberg coupling J (S = sigma/2)."},
        "K": {"type": "number", "description": "Kitaev bond-directional coupling K (K > 0 AFM, K < 0 FM; S = sigma/2)."},
        "Kx": {"type": "number"},
        "Ky": {"type": "number"},
        "Kz": {"type": "number"},
        "Gamma": {"type": "number", "description": "Symmetric off-diagonal spin-orbit coupling Gamma."},
        "J3": {"type": "number", "description": "Third-neighbor Heisenberg coupling J3."},
        "kappa": {"type": "number", "description": "3-spin chiral Kitaev perturbation kappa."},
        "Jx": {"type": "number"},
        "Jy": {"type": "number"},
        "Jz": {"type": "number"},
        "Dm": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
            "description": "Dzyaloshinskii-Moriya vector [Dx, Dy, Dz] for 1D chain.",
        },
        "Je": {"type": "number"},
        "Jm": {"type": "number"},
        "hx_toric": {"type": "number"},
        "hz_toric": {"type": "number"},
        "h111": {"type": "number", "description": "Out-of-plane [111] || c* Zeeman field magnitude."},
        "B_cubic": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
            "description": "Magnetic field [Bx, By, Bz] in Kitaev cubic spin axes.",
        },
        "B_cryst": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
            "description": "Magnetic field [Ba, Bb, Bc*] in honeycomb crystallographic axes.",
        },
        "g_ab": {"type": "number", "description": "In-plane g-factor (default 1.0)."},
        "g_c": {"type": "number", "description": "Out-of-plane c* g-factor (default 1.0)."},
        "mu_b": {"type": "number", "description": "Bohr magneton scale factor (default 1.0)."},
        "n_sites": {"type": "integer", "description": "Spatial site count L for 1D Hubbard / spinless t-V models."},
        "t": {"type": "number", "description": "Nearest-neighbor fermion hopping t (leg hopping along x in hubbard_2d; default 1.0)."},
        "t_perp": {"type": "number", "description": "Transverse rung fermion hopping t_perp along y in hubbard_2d (defaults to t)."},
        "t_prime": {"type": "number", "description": "Next-nearest-neighbor / plaquette diagonal fermion hopping t' (default 0.0)."},
        "U": {"type": "number", "description": "On-site Hubbard interaction U (U < 0 attractive s-wave, U > 0 repulsive ladder d-wave-like sign-structure / Mott)."},
        "V": {"type": "number", "description": "Nearest-neighbor fermion density interaction V."},
        "V_prime": {"type": "number", "description": "Next-nearest-neighbor fermion density interaction V'."},
        "n_up": {"type": "integer", "description": "Canonical spin-up electron count N_up (hubbard_1d / hubbard_2d)."},
        "n_down": {"type": "integer", "description": "Canonical spin-down electron count N_down (hubbard_1d / hubbard_2d)."},
        "n_elec": {"type": "integer", "description": "Total canonical fermion count N_elec."},
        "beta_bq": {"type": "number", "description": "Spin-1 biquadratic ratio beta_bq in J[S_i.S_j + beta_bq (S_i.S_j)^2] (0 = Heisenberg Haldane chain, 1/3 = exact AKLT VBS point)."},
        "D_aniso": {"type": "number", "description": "Spin-1 single-ion anisotropy D in D sum_i (S_i^z)^2 (D/J > ~0.97 trivial Large-D, D/J < ~-0.31 Ising Neel AFM)."},
        "D": {"type": "number", "description": "Alias for D_aniso (Spin-1 single-ion anisotropy D)."},
        "sz_target": {"type": "integer", "description": "Target total S_tot^z sector for Spin-1 chain (default 0)."},
        "n_max": {"type": "integer", "description": "Bosonic Fock truncation n_max >= 1 (d = n_max + 1; 1 = hard-core XXZ/Tonks-Girardeau, default 3 for soft-core Bose-Hubbard)."},
        "n_bosons": {"type": "integer", "description": "Canonical total boson count N_bosons for bose_hubbard_1d (default: L for n_max>=2, L//2 for n_max=1)."},
        "mu": {"type": "number", "description": "Chemical potential mu in -mu sum_i n_i for bose_hubbard_1d (or bath mu in anderson_impurity_1d)."},
        "V_hyb": {"type": "number", "description": "Impurity-bath hybridization V_hyb for anderson_impurity_1d (default 0.5)."},
        "eps_f": {"type": "number", "description": "Impurity level eps_f for anderson_impurity_1d (defaults to symmetric Kondo point -U/2)."},
        "U_bath": {"type": "number", "description": "Conduction-bath Hubbard repulsion U_bath for an impurity in a 1D TLL bath (default 0.0)."},
        "hz_imp": {"type": "number", "description": "Local impurity Zeeman field hz_imp in -hz_imp S_0^z."},
        "vacancy_sites": {"type": "array", "items": {"type": "integer"}, "description": "Non-magnetic S=0 vacancy site indices for spin1_haldane_chain or heisenberg_xyz_chain."},
        "impurity_site": {"type": "integer", "description": "Local potential impurity / vacancy site index for hubbard_1d, hubbard_2d, or tv_chain_1d."},
        "V_imp": {"type": "number", "description": "Local potential impurity strength V_imp * n_{imp}."},
        "J_K": {"type": "number", "description": "Local Kondo exchange J_K in J_K sum_i s_{c,i}.S_{f,i} for kondo_lattice_1d (default 2.0)."},
        "J_H": {"type": "number", "description": "Inter-site f-f Heisenberg RKKY / superexchange J_H in J_H sum_<ij> S_{f,i}.S_{f,j} for kondo_lattice_1d (default 0.0)."},
        "U_c": {"type": "number", "description": "Conduction-band Hubbard repulsion U_c for kondo_lattice_1d (default 0.0)."},
        "t_f": {"type": "number", "description": "Direct f-orbital hopping t_f for periodic_anderson_1d (default 0.0)."},
        "two_sz": {"type": "integer", "description": "Integer 2*S_tot^z spin projection sector for kondo_lattice_1d (supports half-integer S_tot^z via odd two_sz)."},
        "spectral_eta": {"type": "number", "description": "Lorentzian broadening eta for retarded spectral functions in anderson_impurity_1d and periodic_anderson_1d (default 0.12)."},
        "n_layers": {"type": "integer", "description": "Vertical layer count L_z in [2, 6] (2 = bilayer, 3 = trilayer) for multilayer_hubbard_2d (default 2)."},
        "J_perp": {"type": "number", "description": "Interlayer vertical Heisenberg superexchange J_perp in J_perp sum_{r,l} S_{r,l}.S_{r,l+1} for multilayer_hubbard_2d (default 0.0)."},
        "V_perp": {"type": "number", "description": "Interlayer vertical density repulsion V_perp in V_perp sum_{r,l} n_{r,l} n_{r,l+1} for multilayer_hubbard_2d (default 0.0)."},
        "V_intra": {"type": "number", "description": "Intralayer nearest-neighbor density repulsion V_intra for multilayer_hubbard_2d (default 0.0)."},
        "delta_eps_inner": {"type": "number", "description": "Inner-plane vs outer-plane potential offset delta_eps_inner = eps_IP - eps_OP for trilayer+ multilayer_hubbard_2d (default 0.0)."},
        "layer_potentials": {"type": "array", "items": {"type": "number"}, "description": "Explicit per-layer potentials [eps_0, ..., eps_{L_z-1}] for multilayer_hubbard_2d."},
        "hz": {"type": "number", "description": "Longitudinal Zeeman field hz along z."},
        "hx": {"type": "number", "description": "Transverse Zeeman field hx along x."},
    },
}


MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "list_models",
        "description": "List all 15 supported quantum lattice model families (d = 2 spin-1/2, correlated fermions, Bilayer & Trilayer 2D Multilayer Hubbard / Hubbard-Heisenberg superconductors, Single-Impurity Anderson / Kondo models, 1D Kondo-Heisenberg Lattice & Periodic Anderson heavy-fermion models, d = 3 Spin-1 Haldane / AKLT chains, and d = n_max + 1 1D Bose-Hubbard / Bosonization chains), operator conventions, and native solver domains.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "analyze_model",
        "description": (
            "Construct the model representation for model_spec and evaluate exact symbolic symmetries "
            "(plaquette flux commutator ||[H, W_p]||_HS, spin-rotation [H, S_tot], Z2 / dihedral Z2xZ2 SPT symmetries, "
            "AKLT integrability, time-reversal Theta, Kramers doublets, 4-sublattice Klein duality), finite-size geometry "
            "warnings, and algebraic solver eligibility without exponential memory."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"model_spec": MODEL_SPEC_SCHEMA},
            "required": ["model_spec"],
        },
    },
    {
        "name": "estimate_resources",
        "description": "Estimate RAM footprint (MiB), runtime (s), and solver eligibility before running a calculation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_spec": MODEL_SPEC_SCHEMA,
                "solver": {"type": "string", "default": "auto"},
                "chi_max": {"type": "integer", "default": 24},
                "n_sweeps": {"type": "integer", "default": 10},
                "n_temperatures": {"type": "integer", "default": 16},
            },
            "required": ["model_spec"],
        },
    },
    {
        "name": "run_experiment",
        "description": (
            "Run an exact or variational calculation ('auto', 'ed', 'camps', 'mps', 'aklt_exact', 'free_majorana', "
            "'majorana_qmc', or 'stabilizer'). Enforces algebraic/sign-problem/local-Hilbert-dim/RAM guardrails (returning "
            "a structured refusal with exact symmetry evidence and alternatives if inapplicable) and "
            "attaches a deterministic ValidationCertificate."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_spec": MODEL_SPEC_SCHEMA,
                "solver": {"type": "string", "default": "auto"},
                "temperature": {"type": "number", "default": 0.0},
                "temperatures": {"type": "array", "items": {"type": "number"}},
                "chi_max": {"type": "integer", "default": 24},
                "n_sweeps": {"type": "integer", "default": 10},
                "n_trials": {"type": "integer", "default": 2},
                "compute_gap": {"type": "boolean", "default": True},
                "compute_magic": {"type": "boolean", "default": False},
                "seed": {"type": "integer", "default": 42},
                "json_out": {"type": "string", "description": "Optional path to save full JSON record."},
                "html_out": {"type": "string", "description": "Optional path to save standalone interactive HTML report."},
            },
            "required": ["model_spec"],
        },
    },
    {
        "name": "compare_solvers",
        "description": (
            "Run multiple solvers (e.g. ['ed', 'camps', 'mps']) head-to-head on the identical SpinModelSpec "
            "and compute energy error |dE|/P, H^2 variance improvement, and Clifford entanglement reduction."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_spec": MODEL_SPEC_SCHEMA,
                "solvers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": ["ed", "camps", "mps"],
                },
                "chi_max": {"type": "integer", "default": 24},
                "n_sweeps": {"type": "integer", "default": 10},
                "n_trials": {"type": "integer", "default": 2},
                "compute_gap": {"type": "boolean", "default": False},
                "compute_magic": {"type": "boolean", "default": False},
                "seed": {"type": "integer", "default": 42},
                "json_out": {"type": "string"},
                "html_out": {"type": "string"},
            },
            "required": ["model_spec"],
        },
    },
    {
        "name": "scan_parameter",
        "description": (
            "Sweep a 1D model parameter ('J', 'K', 'Gamma', 'J3', 'h111', 'Bx', 'Ba', 'Bc_star', etc.) across "
            "values while tracking symbolic ||[H, W_p]||_HS alongside numerical observables and optional "
            "standalone interactive HTML visualization."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_spec": MODEL_SPEC_SCHEMA,
                "param_name": {"type": "string"},
                "values": {"type": "array", "items": {"type": "number"}, "minItems": 2},
                "solvers": {"type": "array", "items": {"type": "string"}, "default": ["auto"]},
                "chi_max": {"type": "integer", "default": 24},
                "n_sweeps": {"type": "integer", "default": 10},
                "n_trials": {"type": "integer", "default": 2},
                "compute_gap": {"type": "boolean", "default": True},
                "compute_magic": {"type": "boolean", "default": False},
                "seed": {"type": "integer", "default": 42},
                "json_out": {"type": "string"},
                "html_out": {"type": "string"},
            },
            "required": ["model_spec", "param_name", "values"],
        },
    },
    {
        "name": "start_async_job",
        "description": "Launch a long-running 'run_experiment', 'compare_solvers', or 'scan_parameter' call in a background worker thread and return a job_id immediately.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["run_experiment", "compare_solvers", "scan_parameter"]},
                "params": {"type": "object"},
            },
            "required": ["action", "params"],
        },
    },
    {
        "name": "get_job_status",
        "description": "Poll or retrieve the result of an asynchronous job launched via start_async_job.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
]


class EquipoiseMcpDispatcher:
    """In-process tool dispatcher & async job registry usable both in tests and over stdio JSON-RPC."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _maybe_write_outputs(result: Dict[str, Any], args: Mapping[str, Any]) -> None:
        json_out = args.get("json_out")
        html_out = args.get("html_out")
        saved: Dict[str, str] = {}
        if json_out:
            jp = pathlib.Path(str(json_out)).expanduser().resolve()
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(result, indent=2), encoding="utf-8")
            saved["json_out"] = str(jp)
        if html_out and result.get("eligible", True):
            hp = pathlib.Path(str(html_out)).expanduser().resolve()
            hp.parent.mkdir(parents=True, exist_ok=True)
            hp.write_text(render_experiment_html(result), encoding="utf-8")
            saved["html_out"] = str(hp)
        if saved:
            result["saved_files"] = saved

    def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> Dict[str, Any]:
        args = dict(arguments or {})
        if name == "list_models":
            return {"models": list_supported_models()}

        if name == "analyze_model":
            spec = SpinModelSpec.from_dict(args["model_spec"])
            return analyze_model(spec)

        if name == "estimate_resources":
            spec = SpinModelSpec.from_dict(args["model_spec"])
            return estimate_resources(
                spec,
                solver=str(args.get("solver", "auto")),
                chi_max=int(args.get("chi_max", 24)),
                n_sweeps=int(args.get("n_sweeps", 10)),
                n_temperatures=int(args.get("n_temperatures", 16)),
            )

        if name == "run_experiment":
            spec = SpinModelSpec.from_dict(args["model_spec"])
            res = run_experiment(
                spec,
                solver=str(args.get("solver", "auto")),
                temperature=float(args.get("temperature", 0.0)),
                temperatures=args.get("temperatures"),
                chi_max=int(args.get("chi_max", 24)),
                n_sweeps=int(args.get("n_sweeps", 10)),
                n_trials=int(args.get("n_trials", 2)),
                compute_gap=bool(args.get("compute_gap", True)),
                compute_magic=bool(args.get("compute_magic", False)),
                seed=int(args.get("seed", 42)),
                allow_refusal_dict=True,
            )
            self._maybe_write_outputs(res, args)
            return res

        if name == "compare_solvers":
            spec = SpinModelSpec.from_dict(args["model_spec"])
            res = compare_solvers(
                spec,
                solvers=list(args.get("solvers", ["ed", "camps", "mps"])),
                chi_max=int(args.get("chi_max", 24)),
                n_sweeps=int(args.get("n_sweeps", 10)),
                n_trials=int(args.get("n_trials", 2)),
                compute_gap=bool(args.get("compute_gap", False)),
                compute_magic=bool(args.get("compute_magic", False)),
                seed=int(args.get("seed", 42)),
            )
            self._maybe_write_outputs(res, args)
            return res

        if name == "scan_parameter":
            spec = SpinModelSpec.from_dict(args["model_spec"])
            res = scan_parameter(
                spec,
                str(args["param_name"]),
                [float(x) for x in args["values"]],
                solvers=list(args.get("solvers", ["auto"])),
                chi_max=int(args.get("chi_max", 24)),
                n_sweeps=int(args.get("n_sweeps", 10)),
                n_trials=int(args.get("n_trials", 2)),
                compute_gap=bool(args.get("compute_gap", True)),
                compute_magic=bool(args.get("compute_magic", False)),
                seed=int(args.get("seed", 42)),
            )
            self._maybe_write_outputs(res, args)
            return res

        if name == "start_async_job":
            action = str(args["action"])
            if action not in ("run_experiment", "compare_solvers", "scan_parameter"):
                raise ValueError(f"Unsupported async action {action!r}")
            sub_params = dict(args.get("params") or {})
            job_id = uuid.uuid4().hex[:12]
            t_start = time.time()
            with self._lock:
                self._jobs[job_id] = {"job_id": job_id, "action": action, "status": "running", "started_at": t_start}

            def _worker() -> None:
                try:
                    out = self.call_tool(action, sub_params)
                    with self._lock:
                        self._jobs[job_id]["status"] = "completed"
                        self._jobs[job_id]["elapsed_s"] = round(time.time() - t_start, 3)
                        self._jobs[job_id]["result"] = out
                except Exception as exc:  # pragma: no cover - defensive worker capture
                    with self._lock:
                        self._jobs[job_id]["status"] = "failed"
                        self._jobs[job_id]["elapsed_s"] = round(time.time() - t_start, 3)
                        self._jobs[job_id]["error"] = str(exc)

            th = threading.Thread(target=_worker, daemon=True)
            th.start()
            return {"job_id": job_id, "status": "running", "action": action}

        if name == "get_job_status":
            job_id = str(args["job_id"])
            with self._lock:
                if job_id not in self._jobs:
                    raise KeyError(f"Unknown job_id {job_id!r}")
                rec = dict(self._jobs[job_id])
            if rec["status"] == "running":
                rec["elapsed_s"] = round(time.time() - float(rec["started_at"]), 3)
            return rec

        raise ValueError(f"Unknown MCP tool {name!r}")

    def handle_jsonrpc(self, msg: Mapping[str, Any]) -> Dict[str, Any] | None:
        """Handles a single JSON-RPC 2.0 message; returns `None` for notifications (no `id`)."""
        method = str(msg.get("method", ""))
        msg_id = msg.get("id", None)
        is_notification = "id" not in msg

        if is_notification:
            return None

        if method == "initialize":
            params = msg.get("params") or {}
            client_proto = str(params.get("protocolVersion", "2024-11-05"))
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": client_proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "equipoise-spin-lab", "version": __version__},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            params = msg.get("params") or {}
            t_name = str(params.get("name", ""))
            t_args = params.get("arguments") or {}
            try:
                payload = self.call_tool(t_name, t_args)
                is_err = bool(isinstance(payload, dict) and payload.get("eligible") is False)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
                        "isError": is_err,
                    },
                }
            except Exception as exc:
                err_body = {"error": str(exc), "type": exc.__class__.__name__, "traceback": traceback.format_exc(limit=4)}
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_body, indent=2, ensure_ascii=False)}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def serve_stdio(stdin: BinaryIO | None = None, stdout: BinaryIO | None = None) -> None:
    """
    Runs the MCP JSON-RPC 2.0 server loop over `stdin`/`stdout`, auto-detecting either:
      - Newline-delimited JSON-RPC 2.0 (`{...}\\n`, standard MCP 2024-11-05 / 2025-03-26 stdio), or
      - `Content-Length: N\\r\\n\\r\\n{...}` header-framed JSON-RPC 2.0.
    """
    inp = stdin if stdin is not None else sys.stdin.buffer
    out = stdout if stdout is not None else sys.stdout.buffer
    dispatcher = EquipoiseMcpDispatcher()
    use_content_length: bool | None = None

    while True:
        line = inp.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.lower().startswith(b"content-length:"):
            use_content_length = True
            length = int(stripped.split(b":", 1)[1].strip())
            # Consume remaining header lines until blank line
            while True:
                hline = inp.readline()
                if not hline or hline in (b"\r\n", b"\n"):
                    break
            body = inp.read(length)
            if not body:
                break
            req = json.loads(body.decode("utf-8"))
        else:
            if use_content_length is None:
                use_content_length = False
            req = json.loads(stripped.decode("utf-8"))

        resp = dispatcher.handle_jsonrpc(req)
        if resp is not None:
            raw = json.dumps(resp, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if use_content_length:
                header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
                out.write(header + raw)
            else:
                out.write(raw + b"\n")
            out.flush()


if __name__ == "__main__":
    serve_stdio()
