# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
stm.py — KAME-Style Copy-on-Write Software Transactional Memory (`Root`, `Snapshot`,
`Transaction`, `RunNode`, `RunSnapshot`) for Live Intermediate Quantum Simulation States.

Bridges Equipoise's lock-free C++20 `kamestm` transactional nodes (`RunTelemetryStmNode`,
`CampsFieldStmNode`, `QmcLadderStmNode`) and pure-Python solvers into an immutable,
race-free Copy-on-Write (`Payload`) tree readable at any time from an embedded IPython /
Jupyter kernel (`execute_code`, `tree`, `get_result`) while calculations run asynchronously.
"""

from __future__ import annotations

import contextlib
import math
import pathlib
import sys
import threading
import time
import types
import uuid
from typing import Any, Callable, Dict, Iterator, List, Mapping, Sequence, Tuple

import numpy as np


def _import_equipoise_cpp() -> Any:
    if "equipoise_cpp" in sys.modules:
        return sys.modules["equipoise_cpp"]
    try:
        import equipoise_cpp as mod  # type: ignore[import-not-found]

        return mod
    except ModuleNotFoundError:
        cpp_dir = pathlib.Path(__file__).resolve().parents[2] / "cpp"
        if cpp_dir.is_dir() and (any(cpp_dir.glob("equipoise_cpp*.so")) or any(cpp_dir.glob("equipoise_cpp*.pyd"))):
            cpp_str = str(cpp_dir)
            if cpp_str not in sys.path:
                sys.path.append(cpp_str)
            try:
                import equipoise_cpp as mod  # type: ignore[import-not-found]

                return mod
            except Exception:
                return None
        return None
    except Exception:  # pragma: no cover - pure-Python fallback
        return None


_cpp = _import_equipoise_cpp()


class JobStoppedError(RuntimeError):
    """Raised when an asynchronous run or solver is stopped cooperatively (`stop_job`)."""


def _is_cpp_stopped_exc(exc: BaseException) -> bool:
    return "EQUIPOISE_JOB_STOPPED" in str(exc)


def _freeze_array(values: Any, dtype: Any = np.float64) -> np.ndarray:
    arr = np.array(values, dtype=dtype, copy=True)
    arr.setflags(write=False)
    return arr


def _extract_scalar_observables(obs: Mapping[str, Any] | None) -> Dict[str, Any]:
    """Extracts compact scalar diagnostics while stripping O(N^2) matrices & spectral grids."""
    if not obs:
        return {}
    out: Dict[str, Any] = {}
    for k, v in obs.items():
        if isinstance(v, (bool, int, str)) or v is None:
            out[k] = v
        elif isinstance(v, float):
            if not math.isnan(v):
                out[k] = v
        elif isinstance(v, np.generic):
            py_v = v.item()
            if not (isinstance(py_v, float) and math.isnan(py_v)):
                out[k] = py_v
    return types.MappingProxyType(out)  # type: ignore[return-value]


class XNodeBase:
    """Base node in the Equipoise KAME-compatible hierarchical STM tree (`Root()`)."""

    def __init__(self, name: str) -> None:
        self._name = str(name)

    def getName(self) -> str:  # noqa: N802 - matches KAME XNode.getName() API
        return self._name

    @property
    def name(self) -> str:
        return self._name

    def list_children(self) -> List["XNodeBase"]:
        return []

    def get_child(self, key: str) -> "XNodeBase":
        raise KeyError(f"Node {self._name!r} has no child {key!r}")

    def __getitem__(self, key: str) -> "XNodeBase":
        if "/" in key:
            cur: XNodeBase = self
            for part in key.split("/"):
                if part:
                    cur = cur.get_child(part)
            return cur
        return self.get_child(key)

    def _snapshot_value(self) -> Any:
        return None


class ValueStmNode(XNodeBase):
    """Thread-safe Copy-on-Write scalar/value STM node supporting `Transaction` & `iterate_commit`."""

    def __init__(self, name: str, initial: Any = None) -> None:
        super().__init__(name)
        self._lock = threading.Lock()
        self._payload: Tuple[int, Any] = (0, initial)
        self._children: Dict[str, XNodeBase] = {}

    @property
    def revision(self) -> int:
        return self._payload[0]

    def _snapshot_value(self) -> Any:
        val = self._payload[1]
        if isinstance(val, np.ndarray):
            return _freeze_array(val, dtype=val.dtype)
        return val

    def set_value(self, value: Any) -> int:
        if isinstance(value, np.ndarray):
            value = _freeze_array(value, dtype=value.dtype)
        with self._lock:
            rev, _ = self._payload
            new_rev = rev + 1
            self._payload = (new_rev, value)
            return new_rev

    def list_children(self) -> List[XNodeBase]:
        with self._lock:
            return list(self._children.values())

    def get_child(self, key: str) -> XNodeBase:
        with self._lock:
            if key not in self._children:
                raise KeyError(f"Node {self._name!r} has no child {key!r}")
            return self._children[key]

    def __setitem__(self, key: str, value: Any) -> None:
        if isinstance(value, XNodeBase):
            with self._lock:
                self._children[str(key)] = value
            return
        with self._lock:
            child = self._children.get(str(key))
            if isinstance(child, ValueStmNode):
                target = child
            else:
                target = ValueStmNode(str(key), value)
                self._children[str(key)] = target
                return
        target.set_value(value)

    def iterate_commit(self, fn: Callable[["Transaction"], Any]) -> None:
        while True:
            tr = Transaction(self)
            fn(tr)
            if tr._try_commit():
                return

    def iterate_commit_if(self, fn: Callable[["Transaction"], bool]) -> None:
        while True:
            tr = Transaction(self)
            if fn(tr) and tr._try_commit():
                return

    def iterate_commit_while(self, fn: Callable[["Transaction"], bool]) -> bool:
        while True:
            tr = Transaction(self)
            if not fn(tr):
                return False
            if tr._try_commit():
                return True


class Transaction:
    """Optimistic Copy-on-Write transaction over `ValueStmNode` trees (matching KAME `Transaction`)."""

    def __init__(self, root_node: XNodeBase) -> None:
        self._root = root_node
        self._reads: Dict[ValueStmNode, Tuple[int, Any]] = {}
        self._writes: Dict[ValueStmNode, Any] = {}

    def __getitem__(self, node: ValueStmNode) -> Any:
        if not isinstance(node, ValueStmNode):
            raise TypeError("Transaction indexing expects a ValueStmNode")
        if node in self._writes:
            return self._writes[node]
        if node not in self._reads:
            self._reads[node] = node._payload
        return self._reads[node][1]

    def __setitem__(self, node: ValueStmNode, value: Any) -> None:
        if not isinstance(node, ValueStmNode):
            raise TypeError("Transaction assignment expects a ValueStmNode")
        if isinstance(value, np.ndarray):
            value = _freeze_array(value, dtype=value.dtype)
        if node not in self._reads:
            self._reads[node] = node._payload
        self._writes[node] = value

    def _try_commit(self) -> bool:
        if not self._writes:
            return True
        involved = sorted(set(self._reads.keys()) | set(self._writes.keys()), key=id)
        acquired: List[threading.Lock] = []
        try:
            for nd in involved:
                nd._lock.acquire()
                acquired.append(nd._lock)
            for nd, (seen_rev, _) in self._reads.items():
                if nd._payload[0] != seen_rev:
                    return False
            for nd, new_val in self._writes.items():
                rev = nd._payload[0] + 1
                nd._payload = (rev, new_val)
            return True
        finally:
            for lk in reversed(acquired):
                lk.release()

    def commit(self) -> bool:
        return self._try_commit()


class RunSnapshot:
    """
    Immutable, thread-safe Copy-on-Write `Payload` snapshot of an active or completed
    Equipoise simulation (`shot = Snapshot(Root()["active"])`).

    All NumPy arrays exposed on `RunSnapshot` are read-only (`writeable=False`).
    """

    def __init__(self, data: Mapping[str, Any]) -> None:
        frozen: Dict[str, Any] = {}
        for k, v in data.items():
            if isinstance(v, np.ndarray):
                arr = v.copy()
                arr.setflags(write=False)
                frozen[k] = arr
            elif isinstance(v, list):
                frozen[k] = tuple(v)
            elif isinstance(v, dict):
                frozen[k] = types.MappingProxyType(dict(v))
            else:
                frozen[k] = v
        self._data = types.MappingProxyType(frozen)

    @property
    def run_id(self) -> str:
        return str(self._data.get("run_id", "idle"))

    @property
    def action(self) -> str:
        return str(self._data.get("action", "idle"))

    @property
    def family(self) -> str:
        return str(self._data.get("family", ""))

    @property
    def solver(self) -> str:
        return str(self._data.get("solver", ""))

    @property
    def backend(self) -> str:
        return str(self._data.get("backend", "python"))

    @property
    def kind(self) -> str:
        return str(self._data.get("kind", "idle"))

    @property
    def status(self) -> str:
        return str(self._data.get("status", "idle"))

    @property
    def phase(self) -> str:
        return str(self._data.get("phase", "idle"))

    @property
    def provisional(self) -> bool:
        return bool(self._data.get("provisional", self.status != "done"))

    @property
    def certificate_issued(self) -> bool:
        return bool(self._data.get("certificate_issued", False))

    @property
    def stop_requested(self) -> bool:
        return bool(self._data.get("stop_requested", False))

    @property
    def revision(self) -> int:
        return int(self._data.get("revision", 0))

    @property
    def stm_commits(self) -> int:
        return int(self._data.get("stm_commits", 0))

    @property
    def completed_units(self) -> int:
        return int(self._data.get("completed_units", 0))

    @property
    def total_units(self) -> int:
        return int(self._data.get("total_units", 0))

    @property
    def fraction(self) -> float:
        tot = self.total_units
        if tot <= 0:
            return 1.0 if self.status == "done" else 0.0
        return min(1.0, max(0.0, float(self.completed_units) / float(tot)))

    @property
    def elapsed_s(self) -> float:
        return float(self._data.get("elapsed_s", 0.0))

    # --- Parameter-scan CoW arrays ---
    @property
    def param_name(self) -> str:
        return str(self._data.get("param_name", ""))

    @property
    def values(self) -> np.ndarray:
        return self._data.get("values", _freeze_array([]))

    @property
    def energies(self) -> np.ndarray:
        return self._data.get("energies", _freeze_array([]))

    @property
    def energies_per_spin(self) -> np.ndarray:
        return self._data.get("energies_per_spin", _freeze_array([]))

    @property
    def generations(self) -> np.ndarray:
        return self._data.get("generations", _freeze_array([], dtype=np.int32))

    @property
    def coop_improvements(self) -> np.ndarray:
        return self._data.get("coop_improvements", _freeze_array([], dtype=np.int32))

    @property
    def half_cut_entropies(self) -> np.ndarray:
        return self._data.get("half_cut_entropies", _freeze_array([]))

    @property
    def max_entropies(self) -> np.ndarray:
        return self._data.get("max_entropies", _freeze_array([]))

    @property
    def max_bond_dims(self) -> np.ndarray:
        return self._data.get("max_bond_dims", _freeze_array([], dtype=np.int32))

    @property
    def states(self) -> Tuple[str, ...]:
        if "states" in self._data:
            return tuple(self._data["states"])
        gens = self.generations
        coops = self.coop_improvements
        done = self.status == "done"
        out: List[str] = []
        for i in range(len(gens)):
            if int(gens[i]) <= 0:
                out.append("pending")
            elif done:
                out.append("done")
            elif int(coops[i]) > 0:
                out.append("coop_refined")
            else:
                out.append("seeded")
        return tuple(out)

    # --- Variational sweeps CoW arrays ---
    @property
    def trial(self) -> int:
        return int(self._data.get("trial", 0))

    @property
    def n_trials(self) -> int:
        return int(self._data.get("n_trials", 0))

    @property
    def sweep(self) -> int:
        return int(self._data.get("sweep", 0))

    @property
    def n_sweeps(self) -> int:
        return int(self._data.get("n_sweeps", 0))

    @property
    def sweep_energies(self) -> np.ndarray:
        return self._data.get("sweep_energies", _freeze_array([]))

    @property
    def bond_entropies(self) -> np.ndarray:
        return self._data.get("bond_entropies", _freeze_array([]))

    @property
    def best_energy_per_spin(self) -> float:
        return float(self._data.get("best_energy_per_spin", float("nan")))

    @property
    def max_bond_dim_used(self) -> int:
        return int(self._data.get("max_bond_dim_used", 0))

    @property
    def disentangle_moves(self) -> int:
        return int(self._data.get("disentangle_moves", 0))

    # --- Parallel-Tempering QMC CoW arrays ---
    @property
    def temperatures(self) -> np.ndarray:
        return self._data.get("temperatures", _freeze_array([]))

    @property
    def swept_sweeps(self) -> np.ndarray:
        return self._data.get("swept_sweeps", _freeze_array([], dtype=np.int32))

    @property
    def thermalization_sweeps(self) -> int:
        return int(self._data.get("thermalization_sweeps", 0))

    @property
    def total_sweeps(self) -> int:
        return int(self._data.get("total_sweeps", 0))

    @property
    def swap_accept_rates(self) -> np.ndarray:
        return self._data.get("swap_accept_rates", _freeze_array([]))

    @property
    def log_zf(self) -> np.ndarray:
        return self._data.get("log_zf", _freeze_array([]))

    @property
    def gs_hamming(self) -> np.ndarray:
        return self._data.get("gs_hamming", _freeze_array([], dtype=np.int32))

    @property
    def running_energy_per_spin(self) -> np.ndarray:
        """
        Energy per spin (cluster expansion: per cell) of the configuration that each replica of a Monte Carlo run holds; in pure
        Python the mean over the sweeps measured so far.
        """
        return self._data.get("running_energy_per_spin", _freeze_array([]))

    # --- Krylov Lanczos ED CoW arrays ---
    @property
    def stage(self) -> str:
        return str(self._data.get("stage", self.phase))

    @property
    def sector_dim(self) -> int:
        return int(self._data.get("sector_dim", 0))

    @property
    def lanczos_iter(self) -> int:
        return int(self._data.get("lanczos_iter", 0))

    @property
    def ritz_energies(self) -> np.ndarray:
        return self._data.get("ritz_energies", _freeze_array([]))

    @property
    def residual_norm(self) -> float:
        return float(self._data.get("residual_norm", float("nan")))

    # --- Finite-temperature thermodynamics & real-time dynamics CoW arrays ---
    @property
    def temperatures_K(self) -> np.ndarray:
        if "temperatures_K" in self._data:
            return self._data["temperatures_K"]
        return self._data.get("temperatures", _freeze_array([]))

    @property
    def internal_energy_per_site_meV(self) -> np.ndarray:
        return self._data.get("internal_energy_per_site_meV", _freeze_array([]))

    @property
    def specific_heat_J_per_mol_K(self) -> np.ndarray:
        return self._data.get("specific_heat_J_per_mol_K", _freeze_array([]))

    @property
    def entropy_J_per_mol_K(self) -> np.ndarray:
        return self._data.get("entropy_J_per_mol_K", _freeze_array([]))

    @property
    def chi_iso_emu_per_mol(self) -> np.ndarray:
        return self._data.get("chi_iso_emu_per_mol", _freeze_array([]))

    @property
    def completed_samples(self) -> np.ndarray:
        return self._data.get("completed_samples", _freeze_array([], dtype=np.int32))

    @property
    def total_samples(self) -> int:
        return int(self._data.get("total_samples", 0))

    @property
    def times_meV_inv(self) -> np.ndarray:
        return self._data.get("times_meV_inv", _freeze_array([]))

    @property
    def completed_time_steps(self) -> np.ndarray:
        return self._data.get("completed_time_steps", _freeze_array([], dtype=np.int32))

    @property
    def total_time_steps(self) -> int:
        return int(self._data.get("total_time_steps", 0))

    @property
    def local_autocorr_re(self) -> np.ndarray:
        return self._data.get("local_autocorr_re", _freeze_array([]))

    @property
    def nmr_inv_t1_s_inv(self) -> np.ndarray:
        return self._data.get("nmr_inv_t1_s_inv", _freeze_array([]))

    def keys(self) -> Sequence[str]:
        return tuple(self._data.keys())

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def point(self, index: int) -> Mapping[str, Any]:
        """Returns an immutable scalar summary dict for parameter-scan point `index`."""
        vals = self.values
        n = len(vals)
        if index < 0:
            index += n
        if index < 0 or index >= n:
            raise IndexError(f"Scan point index {index} out of range [0, {n})")
        eps = self.energies_per_spin
        ens = self.energies
        gens = self.generations
        coops = self.coop_improvements
        sts = self.states
        row: Dict[str, Any] = {
            "index": int(index),
            "param_name": self.param_name,
            "value": float(vals[index]),
            "state": sts[index] if index < len(sts) else "unknown",
            "energy": None if (index >= len(ens) or math.isnan(float(ens[index]))) else float(ens[index]),
            "energy_per_spin": None if (index >= len(eps) or math.isnan(float(eps[index]))) else float(eps[index]),
            "stm_generation": int(gens[index]) if index < len(gens) else 0,
            "coop_improvements": int(coops[index]) if index < len(coops) else 0,
            "provisional": self.provisional,
        }
        hs = self.half_cut_entropies
        if index < len(hs) and not math.isnan(float(hs[index])):
            row["half_cut_entropy"] = float(hs[index])
        bds = self.max_bond_dims
        if index < len(bds) and int(bds[index]) > 0:
            row["max_bond_dim_used"] = int(bds[index])
        pt_obs = self._data.get("point_scalars", ())
        if index < len(pt_obs) and pt_obs[index]:
            row["observables"] = pt_obs[index]
        return types.MappingProxyType(row)

    def table(self) -> List[Dict[str, Any]]:
        """Returns a compact list of row dicts suitable for Jupyter inspection or DataFrame/plotting."""
        if self.kind == "parameter_scan":
            return [dict(self.point(i)) for i in range(len(self.values))]
        if self.kind == "qmc_parallel_tempering":
            temps = self.temperatures
            sw = self.swept_sweeps
            ep = self.running_energy_per_spin
            ham = self.gs_hamming
            rows: List[Dict[str, Any]] = []
            for k in range(len(temps)):
                rows.append(
                    {
                        "replica": k,
                        "T": float(temps[k]),
                        "swept_sweeps": int(sw[k]) if k < len(sw) else 0,
                        "in_measurement": bool(k < len(sw) and int(sw[k]) > self.thermalization_sweeps),
                        "gs_hamming": int(ham[k]) if k < len(ham) else 0,
                        "energy_per_spin": None
                        if (k >= len(ep) or math.isnan(float(ep[k])))
                        else float(ep[k]),
                    }
                )
            return rows
        if self.kind == "variational_sweeps":
            se = self.sweep_energies
            return [{"step": i + 1, "energy_per_spin": float(se[i])} for i in range(len(se))]
        if self.kind == "krylov_ed":
            re = self.ritz_energies
            return [{"check_idx": i + 1, "ritz_energy_per_spin": float(re[i])} for i in range(len(re))]
        if self.kind == "solver_comparison":
            return [dict(x) for x in self._data.get("completed_solvers", ())]
        if self.kind == "finite_temperature":
            temps = self.temperatures_K
            u_arr = self.internal_energy_per_site_meV
            c_arr = self.specific_heat_J_per_mol_K
            s_arr = self.entropy_J_per_mol_K
            chi_arr = self.chi_iso_emu_per_mol
            hs = self.half_cut_entropies
            bds = self.max_bond_dims
            cs = self.completed_samples
            sts = self._data.get("states", ())
            rows_ft: List[Dict[str, Any]] = []
            for k in range(len(temps)):
                rows_ft.append(
                    {
                        "index": k,
                        "T_K": float(temps[k]),
                        "state": sts[k] if k < len(sts) else ("done" if self.status == "done" else "pending"),
                        "U_meV": None if (k >= len(u_arr) or math.isnan(float(u_arr[k]))) else float(u_arr[k]),
                        "C_J_mol_K": None if (k >= len(c_arr) or math.isnan(float(c_arr[k]))) else float(c_arr[k]),
                        "S_J_mol_K": None if (k >= len(s_arr) or math.isnan(float(s_arr[k]))) else float(s_arr[k]),
                        "chi_iso_emu_mol": None if (k >= len(chi_arr) or math.isnan(float(chi_arr[k]))) else float(chi_arr[k]),
                        "half_cut_entropy": None if (k >= len(hs) or math.isnan(float(hs[k]))) else float(hs[k]),
                        "max_bond_dim_used": int(bds[k]) if k < len(bds) else 0,
                        "completed_samples": int(cs[k]) if k < len(cs) else 0,
                        "provisional": self.provisional,
                    }
                )
            return rows_ft
        if self.kind == "finite_temperature_dynamics":
            temps = self.temperatures_K
            cts = self.completed_time_steps
            ac = self.local_autocorr_re
            t1r = self.nmr_inv_t1_s_inv
            hs = self.half_cut_entropies
            bds = self.max_bond_dims
            sts = self._data.get("states", ())
            rows_dyn: List[Dict[str, Any]] = []
            for k in range(len(temps)):
                rows_dyn.append(
                    {
                        "index": k,
                        "T_K": float(temps[k]),
                        "state": sts[k] if k < len(sts) else ("done" if self.status == "done" else "pending"),
                        "completed_time_steps": int(cts[k]) if k < len(cts) else 0,
                        "total_time_steps": self.total_time_steps,
                        "local_autocorr_re": None if (k >= len(ac) or math.isnan(float(ac[k]))) else float(ac[k]),
                        "nmr_inv_t1_s_inv": None if (k >= len(t1r) or math.isnan(float(t1r[k]))) else float(t1r[k]),
                        "half_cut_entropy": None if (k >= len(hs) or math.isnan(float(hs[k]))) else float(hs[k]),
                        "max_bond_dim_used": int(bds[k]) if k < len(bds) else 0,
                        "provisional": self.provisional,
                    }
                )
            return rows_dyn
        return [self.summary()]

    def summary(self) -> Dict[str, Any]:
        """Compact (< 1 KiB) JSON-serializable summary of this snapshot with scientific guardrails."""
        guard = "CERTIFIED" if (not self.provisional and self.certificate_issued) else "PROVISIONAL_UNCERTIFIED"
        out: Dict[str, Any] = {
            "run_id": self.run_id,
            "action": self.action,
            "family": self.family,
            "solver": self.solver,
            "backend": self.backend,
            "kind": self.kind,
            "status": self.status,
            "phase": self.phase,
            "guardrail": guard,
            "provisional": self.provisional,
            "certificate_issued": self.certificate_issued,
            "revision": self.revision,
            "stm_commits": self.stm_commits,
            "completed_units": self.completed_units,
            "total_units": self.total_units,
            "fraction": round(self.fraction, 4),
            "elapsed_s": round(self.elapsed_s, 3),
        }
        if self.kind == "parameter_scan":
            eps = self.energies_per_spin
            seeded = int(np.sum(~np.isnan(eps))) if len(eps) else 0
            out["param_name"] = self.param_name
            out["n_points"] = int(len(self.values))
            out["points_seeded"] = seeded
            out["total_coop_improvements"] = int(np.sum(self.coop_improvements)) if len(self.coop_improvements) else 0
            if seeded > 0:
                out["min_energy_per_spin"] = float(np.nanmin(eps))
        elif self.kind == "qmc_parallel_tempering":
            sw = self.swept_sweeps
            if len(sw):
                out["wavefront_sweeps_min_max"] = [int(np.min(sw)), int(np.max(sw))]
                out["total_sweeps_per_replica"] = self.total_sweeps
            rates = self.swap_accept_rates
            valid_r = rates[~np.isnan(rates)] if len(rates) else np.array([])
            if len(valid_r):
                out["min_swap_accept_rate"] = round(float(np.min(valid_r)), 4)
        elif self.kind == "variational_sweeps":
            out["trial"] = f"{self.trial + 1}/{max(1, self.n_trials)}"
            out["sweep"] = f"{self.sweep}/{max(1, self.n_sweeps)}"
            if not math.isnan(self.best_energy_per_spin):
                out["best_energy_per_spin"] = self.best_energy_per_spin
            out["max_bond_dim_used"] = self.max_bond_dim_used
        elif self.kind == "krylov_ed":
            out["sector_dim"] = self.sector_dim
            out["lanczos_iter"] = self.lanczos_iter
            if not math.isnan(self.residual_norm):
                out["residual_norm"] = self.residual_norm
        elif self.kind == "solver_comparison":
            out["completed_solvers"] = [s.get("solver") for s in self._data.get("completed_solvers", ())]
            out["pending_solvers"] = list(self._data.get("pending_solvers", ()))
        elif self.kind == "finite_temperature":
            temps = self.temperatures_K
            u_arr = self.internal_energy_per_site_meV
            chi_arr = self.chi_iso_emu_per_mol
            out["n_temperatures"] = int(len(temps))
            out["temperatures_seeded"] = int(np.sum(~np.isnan(u_arr))) if len(u_arr) else 0
            out["chi_seeded"] = int(np.sum(~np.isnan(chi_arr))) if len(chi_arr) else 0
            if self.total_samples > 0:
                out["total_samples"] = self.total_samples
            if len(bds := self.max_bond_dims):
                out["max_bond_dim_used"] = int(np.max(bds))
        elif self.kind == "finite_temperature_dynamics":
            temps = self.temperatures_K
            cts = self.completed_time_steps
            out["n_temperatures"] = int(len(temps))
            out["total_time_steps"] = self.total_time_steps
            if len(cts):
                out["time_steps_min_max"] = [int(np.min(cts)), int(np.max(cts))]
            if len(bds := self.max_bond_dims):
                out["max_bond_dim_used"] = int(np.max(bds))
        if "error" in self._data and self._data["error"]:
            out["error"] = str(self._data["error"])
        return out

    def __repr__(self) -> str:
        tag = "CERTIFIED" if (not self.provisional and self.certificate_issued) else "PROVISIONAL / UNCERTIFIED"
        return (
            f"<RunSnapshot [{tag}] run_id={self.run_id!r} status={self.status!r} "
            f"kind={self.kind!r} phase={self.phase!r} "
            f"progress={self.completed_units}/{self.total_units} "
            f"rev={self.revision} stm_commits={self.stm_commits} elapsed={self.elapsed_s:.3f}s>"
        )


class _PointProxyNode(XNodeBase):
    """Virtual child node exposing a single parameter-scan point or QMC replica in `tree()`."""

    def __init__(self, parent: "RunNode", index: int, label: str) -> None:
        super().__init__(label)
        self._parent = parent
        self._index = index

    def _snapshot_value(self) -> Any:
        shot = self._parent.take_snapshot()
        if shot.kind == "parameter_scan" and self._index < len(shot.values):
            return dict(shot.point(self._index))
        if shot.kind == "qmc_parallel_tempering" and self._index < len(shot.temperatures):
            tbl = shot.table()
            return tbl[self._index] if self._index < len(tbl) else {}
        if shot.kind in ("finite_temperature", "finite_temperature_dynamics") and self._index < len(shot.temperatures_K):
            tbl = shot.table()
            return tbl[self._index] if self._index < len(tbl) else {}
        return {}


class RunNode(XNodeBase):
    """
    Live STM node tracking an active or completed Equipoise calculation (`Root()["runs"][run_id]`).

    Combines C++20 `kamestm` wait-free snapshots (`StmRunHandleCpp`) with an atomic Copy-on-Write
    Python payload layer so pure-Python and C++20 solvers expose the identical `RunSnapshot` API.
    """

    def __init__(
        self,
        run_id: str | None = None,
        *,
        action: str = "run_experiment",
        family: str = "",
        solver: str = "auto",
    ) -> None:
        rid = str(run_id or f"run_{uuid.uuid4().hex[:10]}")
        super().__init__(rid)
        self.run_id = rid
        self.action = str(action)
        self.family = str(family)
        self.solver = str(solver)
        self.started_at = time.time()
        self._finished_at: float | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._py_revision = 1
        self._py_commits = 0
        self.spins = 0  # spins (or electron modes) of the model, by which energies "per spin" are divided; 0: the number that the solver gives
        self.temperatures: Sequence[float] = ()  # temperatures of a Monte Carlo ladder as they were given; empty: 1 / beta of the solver
        self._cpp_handle = (
            _cpp.StmRunHandleCpp(rid, self.family, self.solver) if _cpp is not None else None
        )
        self._py_payload: Mapping[str, Any] = types.MappingProxyType(
            {
                "kind": "idle",
                "status": "running",
                "phase": "initializing",
                "provisional": True,
                "certificate_issued": False,
                "completed_units": 0,
                "total_units": 0,
            }
        )

    def request_stop(self) -> None:
        """Requests cooperative cancellation across both Python loops and C++20 worker pools."""
        self._stop_event.set()
        if self._cpp_handle is not None:
            self._cpp_handle.request_stop()

    @property
    def stop_requested(self) -> bool:
        if self._stop_event.is_set():
            return True
        if self._cpp_handle is not None and self._cpp_handle.stop_requested():
            return True
        return False

    def check_stopped(self) -> None:
        if self.stop_requested:
            self.mark_stopped()
            raise JobStoppedError(f"Run {self.run_id!r} stopped cooperatively")

    def update_python_payload(self, **updates: Any) -> None:
        with self._lock:
            cur = dict(self._py_payload)
            for k, v in updates.items():
                if isinstance(v, np.ndarray):
                    cur[k] = _freeze_array(v, dtype=v.dtype)
                elif isinstance(v, list):
                    cur[k] = tuple(v)
                else:
                    cur[k] = v
            self._py_revision += 1
            self._py_payload = types.MappingProxyType(cur)

    def init_python_scan(self, param_name: str, values: Sequence[float], solver: str = "auto") -> None:
        n = len(values)
        self.update_python_payload(
            kind="parameter_scan",
            status="running",
            phase="python_point_scan",
            param_name=str(param_name),
            solver=str(solver),
            values=_freeze_array(values, dtype=np.float64),
            energies=_freeze_array(np.full(n, np.nan), dtype=np.float64),
            energies_per_spin=_freeze_array(np.full(n, np.nan), dtype=np.float64),
            generations=_freeze_array(np.zeros(n, dtype=np.int32), dtype=np.int32),
            coop_improvements=_freeze_array(np.zeros(n, dtype=np.int32), dtype=np.int32),
            half_cut_entropies=_freeze_array(np.full(n, np.nan), dtype=np.float64),
            max_entropies=_freeze_array(np.full(n, np.nan), dtype=np.float64),
            max_bond_dims=_freeze_array(np.zeros(n, dtype=np.int32), dtype=np.int32),
            states=tuple("pending" for _ in range(n)),
            point_scalars=tuple({} for _ in range(n)),
            completed_units=0,
            total_units=n,
        )

    def record_python_scan_point(self, index: int, solver_result: Mapping[str, Any]) -> None:
        obs = solver_result.get("observables") or {}
        with self._lock:
            cur = dict(self._py_payload)
            n = len(cur.get("values", ()))
            if index < 0 or index >= n:
                return
            ens = np.array(cur["energies"], dtype=np.float64, copy=True)
            eps = np.array(cur["energies_per_spin"], dtype=np.float64, copy=True)
            gens = np.array(cur["generations"], dtype=np.int32, copy=True)
            hs = np.array(cur["half_cut_entropies"], dtype=np.float64, copy=True)
            ms = np.array(cur["max_entropies"], dtype=np.float64, copy=True)
            bds = np.array(cur["max_bond_dims"], dtype=np.int32, copy=True)
            sts = list(cur.get("states", ("pending",) * n))
            pscal = list(cur.get("point_scalars", ({},) * n))

            if "energy" in obs and isinstance(obs["energy"], (int, float)):
                ens[index] = float(obs["energy"])
            ep_val = obs.get("energy_per_spin", obs.get("energy_per_site"))
            if isinstance(ep_val, (int, float)):
                eps[index] = float(ep_val)
            if isinstance(obs.get("half_cut_entropy"), (int, float)):
                hs[index] = float(obs["half_cut_entropy"])
            elif isinstance(obs.get("mps_half_cut_entropy"), (int, float)):
                hs[index] = float(obs["mps_half_cut_entropy"])
            if isinstance(obs.get("max_entropy"), (int, float)):
                ms[index] = float(obs["max_entropy"])
            elif isinstance(obs.get("mps_max_entropy"), (int, float)):
                ms[index] = float(obs["mps_max_entropy"])
            if isinstance(obs.get("max_bond_dim_used"), int):
                bds[index] = int(obs["max_bond_dim_used"])

            gens[index] += 1
            sts[index] = "done" if solver_result.get("eligible", True) else "refused"
            pscal[index] = _extract_scalar_observables(obs)

            cur["energies"] = _freeze_array(ens)
            cur["energies_per_spin"] = _freeze_array(eps)
            cur["generations"] = _freeze_array(gens, dtype=np.int32)
            cur["half_cut_entropies"] = _freeze_array(hs)
            cur["max_entropies"] = _freeze_array(ms)
            cur["max_bond_dims"] = _freeze_array(bds, dtype=np.int32)
            cur["states"] = tuple(sts)
            cur["point_scalars"] = tuple(pscal)
            cur["completed_units"] = int(sum(1 for s in sts if s in ("done", "refused")))
            self._py_commits += 1
            self._py_revision += 1
            self._py_payload = types.MappingProxyType(cur)

    def publish_python_variational_sweep(
        self,
        *,
        sweep: int,
        n_sweeps: int,
        energies: Sequence[float],
        spins: int,
        bond_entropies: Sequence[float],
        max_bond_dim_used: int,
        disentangle_moves: int = 0,
        trial: int = 0,
        n_trials: int = 1,
        point_index: int | None = None,
    ) -> None:
        """`energies`: total energies after the sweeps of this run; `spins`: counted by the solver, with the modes of removed sites."""
        self.check_stopped()
        sweep_energies = np.asarray(energies, dtype=np.float64) / max(1, self.spins or spins)
        energy, energy_per_spin = float(energies[-1]), float(sweep_energies[-1])
        be_arr = np.asarray(bond_entropies, dtype=np.float64)
        half_s = float(be_arr[len(be_arr) // 2]) if len(be_arr) > 0 else 0.0
        max_s = float(np.max(be_arr)) if len(be_arr) > 0 else 0.0
        with self._lock:
            cur = dict(self._py_payload)
            if cur.get("kind") == "parameter_scan" and point_index is not None:
                n = len(cur.get("values", ()))
                if 0 <= point_index < n:
                    ens = np.array(cur["energies"], dtype=np.float64, copy=True)
                    eps = np.array(cur["energies_per_spin"], dtype=np.float64, copy=True)
                    gens = np.array(cur["generations"], dtype=np.int32, copy=True)
                    hs = np.array(cur["half_cut_entropies"], dtype=np.float64, copy=True)
                    ms = np.array(cur["max_entropies"], dtype=np.float64, copy=True)
                    bds = np.array(cur["max_bond_dims"], dtype=np.int32, copy=True)
                    sts = list(cur.get("states", ("pending",) * n))

                    if math.isnan(float(ens[point_index])) or energy <= float(ens[point_index]) or trial == 0:
                        ens[point_index] = energy
                        eps[point_index] = energy_per_spin
                        hs[point_index] = half_s
                        ms[point_index] = max_s
                    bds[point_index] = max(int(bds[point_index]), int(max_bond_dim_used))
                    gens[point_index] += 1
                    sts[point_index] = f"sweeping({sweep}/{n_sweeps})"

                    cur["energies"] = _freeze_array(ens)
                    cur["energies_per_spin"] = _freeze_array(eps)
                    cur["generations"] = _freeze_array(gens, dtype=np.int32)
                    cur["half_cut_entropies"] = _freeze_array(hs)
                    cur["max_entropies"] = _freeze_array(ms)
                    cur["max_bond_dims"] = _freeze_array(bds, dtype=np.int32)
                    cur["states"] = tuple(sts)
                    cur["phase"] = f"point_{point_index + 1}/{n}_sweep_{sweep}/{n_sweeps}"
                    cur["active_point_index"] = int(point_index)
            else:
                prev_best = float(cur.get("best_energy_per_spin", float("nan")))
                best_ep = energy_per_spin if math.isnan(prev_best) else min(prev_best, energy_per_spin)
                cur["kind"] = "variational_sweeps"
                cur["status"] = "running"
                cur["phase"] = f"trial_{trial + 1}/{max(1, n_trials)}_sweep_{sweep}/{max(1, n_sweeps)}"
                cur["best_energy_per_spin"] = best_ep
                cur["completed_units"] = int(trial * max(1, n_sweeps) + sweep)
                cur["total_units"] = int(max(1, n_trials) * max(1, n_sweeps))

            cur["backend"] = "python"
            cur["trial"] = int(trial)
            cur["n_trials"] = int(max(1, n_trials))
            cur["sweep"] = int(sweep)
            cur["n_sweeps"] = int(max(1, n_sweeps))
            cur["sweep_energies"] = _freeze_array(sweep_energies, dtype=np.float64)
            cur["bond_entropies"] = _freeze_array(be_arr, dtype=np.float64)
            cur["max_bond_dim_used"] = int(max_bond_dim_used)
            cur["disentangle_moves"] = int(disentangle_moves)
            self._py_commits += 1
            self._py_revision += 1
            self._py_payload = types.MappingProxyType(cur)

    def publish_python_qmc_sweep(
        self,
        *,
        temperatures: Sequence[float],
        completed_sweeps: int,
        thermalization_sweeps: int,
        total_sweeps: int,
        swap_accept_rates: Sequence[float],
        log_zf: Sequence[float],
        running_energy_per_spin: Sequence[float],
    ) -> None:
        self.check_stopped()
        n_t = len(temperatures)
        phase = "measuring" if completed_sweeps > thermalization_sweeps else "thermalizing"
        with self._lock:
            cur = dict(self._py_payload)
            cur["kind"] = "qmc_parallel_tempering"
            cur["backend"] = "python"
            cur["status"] = "running"
            cur["phase"] = phase
            cur["temperatures"] = _freeze_array(temperatures, dtype=np.float64)
            cur["swept_sweeps"] = _freeze_array(np.full(n_t, int(completed_sweeps), dtype=np.int32), dtype=np.int32)
            cur["thermalization_sweeps"] = int(thermalization_sweeps)
            cur["total_sweeps"] = int(total_sweeps)
            cur["swap_accept_rates"] = _freeze_array(swap_accept_rates, dtype=np.float64)
            cur["log_zf"] = _freeze_array(log_zf, dtype=np.float64)
            cur["running_energy_per_spin"] = _freeze_array(running_energy_per_spin, dtype=np.float64)
            cur["completed_units"] = int(completed_sweeps) * max(1, n_t)
            cur["total_units"] = int(total_sweeps) * max(1, n_t)
            self._py_commits += 1
            self._py_revision += 1
            self._py_payload = types.MappingProxyType(cur)

    def publish_python_krylov_step(
        self,
        *,
        sector_dim: int,
        lanczos_iter: int,
        max_iter: int,
        ritz_energy: float,
        residual_norm: float,
        stage: str = "ground_state",
        point_index: int | None = None,
    ) -> None:
        self.check_stopped()
        ritz_energy_per_spin = float(ritz_energy) / max(1, self.spins)
        with self._lock:
            cur = dict(self._py_payload)
            prev_ritz = list(cur.get("ritz_energies", ()))
            prev_ritz.append(ritz_energy_per_spin)
            if cur.get("kind") == "parameter_scan" and point_index is not None:
                n = len(cur.get("values", ()))
                if 0 <= point_index < n:
                    eps = np.array(cur["energies_per_spin"], dtype=np.float64, copy=True)
                    gens = np.array(cur["generations"], dtype=np.int32, copy=True)
                    sts = list(cur.get("states", ("pending",) * n))
                    eps[point_index] = ritz_energy_per_spin
                    gens[point_index] += 1
                    sts[point_index] = f"lanczos({lanczos_iter})"
                    cur["energies_per_spin"] = _freeze_array(eps)
                    cur["generations"] = _freeze_array(gens, dtype=np.int32)
                    cur["states"] = tuple(sts)
                    cur["phase"] = f"point_{point_index + 1}/{n}_lanczos_{lanczos_iter}"
            else:
                cur["kind"] = "krylov_ed"
                cur["status"] = "running"
                cur["phase"] = f"{stage}_iter_{lanczos_iter}"
                cur["completed_units"] = int(lanczos_iter)
                cur["total_units"] = int(max(1, max_iter))
            cur["backend"] = "python"
            cur["stage"] = str(stage)
            cur["sector_dim"] = int(sector_dim)
            cur["lanczos_iter"] = int(lanczos_iter)
            cur["ritz_energies"] = _freeze_array(prev_ritz[-64:], dtype=np.float64)
            cur["residual_norm"] = float(residual_norm)
            self._py_commits += 1
            self._py_revision += 1
            self._py_payload = types.MappingProxyType(cur)

    def init_finite_temperature(
        self,
        temperatures_K: Sequence[float],
        *,
        solver: str,
        total_units: int,
        total_samples: int = 0,
        phase: str = "initializing_cooling",
        backend: str = "python",
    ) -> None:
        t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        n_t = int(t_arr.size)
        self.update_python_payload(
            kind="finite_temperature",
            backend=str(backend),
            solver=str(solver),
            status="running",
            phase=str(phase),
            temperatures_K=_freeze_array(t_arr, dtype=np.float64),
            temperatures=_freeze_array(t_arr, dtype=np.float64),
            internal_energy_per_site_meV=_freeze_array(np.full(n_t, np.nan), dtype=np.float64),
            specific_heat_J_per_mol_K=_freeze_array(np.full(n_t, np.nan), dtype=np.float64),
            entropy_J_per_mol_K=_freeze_array(np.full(n_t, np.nan), dtype=np.float64),
            chi_iso_emu_per_mol=_freeze_array(np.full(n_t, np.nan), dtype=np.float64),
            half_cut_entropies=_freeze_array(np.full(n_t, np.nan), dtype=np.float64),
            max_bond_dims=_freeze_array(np.zeros(n_t, dtype=np.int32), dtype=np.int32),
            completed_samples=_freeze_array(np.zeros(n_t, dtype=np.int32), dtype=np.int32),
            total_samples=int(total_samples),
            states=tuple("pending" for _ in range(n_t)),
            completed_units=0,
            total_units=max(1, int(total_units)),
        )

    def publish_python_finite_temperature(
        self,
        *,
        phase: str,
        completed_units: int,
        total_units: int | None = None,
        temp_index: int | None = None,
        state_label: str | None = None,
        u_per_site_meV: float | Sequence[float] | None = None,
        c_J_mol_K: float | Sequence[float] | None = None,
        s_J_mol_K: float | Sequence[float] | None = None,
        chi_iso_emu_mol: float | Sequence[float] | None = None,
        half_cut_entropy: float | Sequence[float] | None = None,
        max_bond_dim: int | Sequence[int] | None = None,
        sample_count: int | Sequence[int] | None = None,
        backend: str | None = None,
    ) -> None:
        self.check_stopped()
        with self._lock:
            cur = dict(self._py_payload)
            temps = cur.get("temperatures_K", _freeze_array([]))
            n_t = len(temps)
            if n_t == 0:
                return
            u_arr = np.array(cur["internal_energy_per_site_meV"], dtype=np.float64, copy=True)
            c_arr = np.array(cur["specific_heat_J_per_mol_K"], dtype=np.float64, copy=True)
            s_arr = np.array(cur["entropy_J_per_mol_K"], dtype=np.float64, copy=True)
            chi_arr = np.array(cur["chi_iso_emu_per_mol"], dtype=np.float64, copy=True)
            hs_arr = np.array(cur["half_cut_entropies"], dtype=np.float64, copy=True)
            bd_arr = np.array(cur["max_bond_dims"], dtype=np.int32, copy=True)
            cs_arr = np.array(cur["completed_samples"], dtype=np.int32, copy=True)
            sts = list(cur.get("states", ("pending",) * n_t))

            if temp_index is not None and 0 <= int(temp_index) < n_t:
                k = int(temp_index)
                if isinstance(u_per_site_meV, (int, float)):
                    u_arr[k] = float(u_per_site_meV)
                if isinstance(c_J_mol_K, (int, float)):
                    c_arr[k] = float(c_J_mol_K)
                if isinstance(s_J_mol_K, (int, float)):
                    s_arr[k] = float(s_J_mol_K)
                if isinstance(chi_iso_emu_mol, (int, float)):
                    chi_arr[k] = float(chi_iso_emu_mol)
                if isinstance(half_cut_entropy, (int, float)):
                    hs_arr[k] = float(half_cut_entropy)
                if isinstance(max_bond_dim, (int, np.integer)):
                    bd_arr[k] = max(int(bd_arr[k]), int(max_bond_dim))
                if isinstance(sample_count, (int, np.integer)):
                    cs_arr[k] = int(sample_count)
                if state_label is not None:
                    sts[k] = str(state_label)
            else:
                if u_per_site_meV is not None and not isinstance(u_per_site_meV, (int, float)):
                    u_arr[:] = np.asarray(u_per_site_meV, dtype=np.float64).reshape(n_t)
                if c_J_mol_K is not None and not isinstance(c_J_mol_K, (int, float)):
                    c_arr[:] = np.asarray(c_J_mol_K, dtype=np.float64).reshape(n_t)
                if s_J_mol_K is not None and not isinstance(s_J_mol_K, (int, float)):
                    s_arr[:] = np.asarray(s_J_mol_K, dtype=np.float64).reshape(n_t)
                if chi_iso_emu_mol is not None and not isinstance(chi_iso_emu_mol, (int, float)):
                    chi_arr[:] = np.asarray(chi_iso_emu_mol, dtype=np.float64).reshape(n_t)
                if half_cut_entropy is not None and not isinstance(half_cut_entropy, (int, float)):
                    hs_arr[:] = np.asarray(half_cut_entropy, dtype=np.float64).reshape(n_t)
                if max_bond_dim is not None and not isinstance(max_bond_dim, (int, np.integer)):
                    bd_arr[:] = np.asarray(max_bond_dim, dtype=np.int32).reshape(n_t)
                if sample_count is not None and not isinstance(sample_count, (int, np.integer)):
                    cs_arr[:] = np.asarray(sample_count, dtype=np.int32).reshape(n_t)
                if state_label is not None:
                    sts = [str(state_label)] * n_t

            cur["phase"] = str(phase)
            if backend is not None:
                cur["backend"] = str(backend)
            cur["internal_energy_per_site_meV"] = _freeze_array(u_arr)
            cur["specific_heat_J_per_mol_K"] = _freeze_array(c_arr)
            cur["entropy_J_per_mol_K"] = _freeze_array(s_arr)
            cur["chi_iso_emu_per_mol"] = _freeze_array(chi_arr)
            cur["half_cut_entropies"] = _freeze_array(hs_arr)
            cur["max_bond_dims"] = _freeze_array(bd_arr, dtype=np.int32)
            cur["completed_samples"] = _freeze_array(cs_arr, dtype=np.int32)
            cur["states"] = tuple(sts)
            cur["completed_units"] = max(0, int(completed_units))
            if total_units is not None and int(total_units) > 0:
                cur["total_units"] = int(total_units)
            self._py_commits += 1
            self._py_revision += 1
            self._py_payload = types.MappingProxyType(cur)

    def init_finite_temperature_dynamics(
        self,
        temperatures_K: Sequence[float],
        times_meV_inv: Sequence[float],
        *,
        solver: str = "barthel_tfd_dynamics",
        backend: str = "python",
    ) -> None:
        t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        tm_arr = np.asarray(times_meV_inv, dtype=np.float64).reshape(-1)
        n_t = int(t_arr.size)
        n_steps = max(1, int(tm_arr.size))
        self.update_python_payload(
            kind="finite_temperature_dynamics",
            backend=str(backend),
            solver=str(solver),
            status="running",
            phase="cooling_initial_tfd",
            temperatures_K=_freeze_array(t_arr, dtype=np.float64),
            temperatures=_freeze_array(t_arr, dtype=np.float64),
            times_meV_inv=_freeze_array(tm_arr, dtype=np.float64),
            completed_time_steps=_freeze_array(np.zeros(n_t, dtype=np.int32), dtype=np.int32),
            total_time_steps=n_steps,
            local_autocorr_re=_freeze_array(np.full(n_t, np.nan), dtype=np.float64),
            nmr_inv_t1_s_inv=_freeze_array(np.full(n_t, np.nan), dtype=np.float64),
            half_cut_entropies=_freeze_array(np.full(n_t, np.nan), dtype=np.float64),
            max_bond_dims=_freeze_array(np.zeros(n_t, dtype=np.int32), dtype=np.int32),
            states=tuple("pending" for _ in range(n_t)),
            completed_units=0,
            total_units=max(1, n_t * n_steps),
        )

    def publish_python_finite_temperature_dynamics(
        self,
        *,
        phase: str,
        completed_units: int,
        total_units: int | None = None,
        temp_index: int | None = None,
        state_label: str | None = None,
        completed_steps_at_temp: int | None = None,
        local_autocorr_re: float | None = None,
        nmr_inv_t1_s_inv: float | Sequence[float] | None = None,
        half_cut_entropy: float | None = None,
        max_bond_dim: int | None = None,
        backend: str | None = None,
    ) -> None:
        self.check_stopped()
        with self._lock:
            cur = dict(self._py_payload)
            temps = cur.get("temperatures_K", _freeze_array([]))
            n_t = len(temps)
            if n_t == 0:
                return
            cts = np.array(cur["completed_time_steps"], dtype=np.int32, copy=True)
            ac = np.array(cur["local_autocorr_re"], dtype=np.float64, copy=True)
            t1r = np.array(cur["nmr_inv_t1_s_inv"], dtype=np.float64, copy=True)
            hs = np.array(cur["half_cut_entropies"], dtype=np.float64, copy=True)
            bds = np.array(cur["max_bond_dims"], dtype=np.int32, copy=True)
            sts = list(cur.get("states", ("pending",) * n_t))

            if temp_index is not None and 0 <= int(temp_index) < n_t:
                k = int(temp_index)
                if completed_steps_at_temp is not None:
                    cts[k] = int(completed_steps_at_temp)
                if isinstance(local_autocorr_re, (int, float)):
                    ac[k] = float(local_autocorr_re)
                if isinstance(nmr_inv_t1_s_inv, (int, float)):
                    t1r[k] = float(nmr_inv_t1_s_inv)
                if isinstance(half_cut_entropy, (int, float)):
                    hs[k] = float(half_cut_entropy)
                if isinstance(max_bond_dim, (int, np.integer)):
                    bds[k] = max(int(bds[k]), int(max_bond_dim))
                if state_label is not None:
                    sts[k] = str(state_label)
            elif nmr_inv_t1_s_inv is not None and not isinstance(nmr_inv_t1_s_inv, (int, float)):
                t1r[:] = np.asarray(nmr_inv_t1_s_inv, dtype=np.float64).reshape(n_t)
                if state_label is not None:
                    sts = [str(state_label)] * n_t

            cur["phase"] = str(phase)
            if backend is not None:
                cur["backend"] = str(backend)
            cur["completed_time_steps"] = _freeze_array(cts, dtype=np.int32)
            cur["local_autocorr_re"] = _freeze_array(ac)
            cur["nmr_inv_t1_s_inv"] = _freeze_array(t1r)
            cur["half_cut_entropies"] = _freeze_array(hs)
            cur["max_bond_dims"] = _freeze_array(bds, dtype=np.int32)
            cur["states"] = tuple(sts)
            cur["completed_units"] = max(0, int(completed_units))
            if total_units is not None and int(total_units) > 0:
                cur["total_units"] = int(total_units)
            self._py_commits += 1
            self._py_revision += 1
            self._py_payload = types.MappingProxyType(cur)

    def mark_completed(
        self,
        result: Mapping[str, Any] | None = None,
        *,
        certificate_issued: bool | None = None,
    ) -> None:
        self._finished_at = time.time()
        cert_ok = False if certificate_issued is None else bool(certificate_issued)
        updates: Dict[str, Any] = {
            "status": "done",
            "phase": "completed",
            "provisional": False,
        }
        if isinstance(result, Mapping):
            if certificate_issued is None:
                cert_ok = bool(
                    result.get("certificate") is not None
                    or result.get("points") is not None
                    or result.get("comparison") is not None
                )
            obs = result.get("observables")
            if isinstance(obs, Mapping):
                updates["final_scalars"] = _extract_scalar_observables(obs)
                e_final = obs.get("energy_per_spin")
                if isinstance(e_final, (int, float)) and self.take_snapshot().kind == "variational_sweeps":
                    # Sweep energies of unfinished trials can belong to another particle number: keep the returned value
                    updates["best_energy_per_spin"] = float(e_final)
            if isinstance(result.get("points"), list) and result["points"]:
                pts = result["points"]
                pscal: List[Mapping[str, Any]] = []
                for pt in pts:
                    sols = pt.get("runs") or pt.get("solvers") or {}
                    first_sol = next(iter(sols.values()), {}) if isinstance(sols, Mapping) else {}
                    pscal.append(_extract_scalar_observables(first_sol.get("observables")))
                updates["point_scalars"] = tuple(pscal)
        updates["certificate_issued"] = cert_ok
        if self._cpp_handle is not None:
            self._cpp_handle.set_status("done", "completed")
        self.update_python_payload(**updates)

    def mark_stopped(self, reason: str = "stopped_cooperatively") -> None:
        if self._finished_at is None:
            self._finished_at = time.time()
        if self._cpp_handle is not None:
            self._cpp_handle.set_status("stopped", reason)
        self.update_python_payload(
            status="stopped",
            phase=reason,
            provisional=True,
            certificate_issued=False,
        )

    def mark_error(self, error_msg: str) -> None:
        if self._finished_at is None:
            self._finished_at = time.time()
        if self._cpp_handle is not None:
            self._cpp_handle.set_status("error", "failed")
        self.update_python_payload(
            status="error",
            phase="failed",
            provisional=True,
            certificate_issued=False,
            error=str(error_msg),
        )

    def take_snapshot(self) -> RunSnapshot:
        """Captures an O(1) wait-free atomic snapshot combining C++20 `kamestm` and Python CoW state."""
        py_pl = self._py_payload
        py_rev = self._py_revision
        fin_t = self._finished_at
        elapsed = (fin_t if fin_t is not None else time.time()) - self.started_at

        merged: Dict[str, Any] = dict(py_pl)
        merged["run_id"] = self.run_id
        merged["action"] = self.action
        merged["family"] = merged.get("family") or self.family
        merged["solver"] = merged.get("solver") or self.solver
        merged["elapsed_s"] = max(0.0, elapsed)
        merged["stop_requested"] = self.stop_requested

        cpp_commits = 0
        if self._cpp_handle is not None:
            cpp_snap = dict(self._cpp_handle.snapshot_dict())
            cpp_commits = int(cpp_snap.get("stm_commits", 0))
            if cpp_snap.get("kind", "idle") != "idle":
                merged["backend"] = "cpp20_kamestm"
                if self.spins and cpp_snap["kind"] in ("variational_sweeps", "krylov_ed"):
                    for k in ("best_energy_per_spin", "current_energy_per_spin", "sweep_energies", "ritz_energy_per_spin", "ritz_energies"):
                        if k in cpp_snap:
                            cpp_snap[k] = cpp_snap[k] * (cpp_snap["energy_norm_divisor"] / self.spins)
                if cpp_snap["kind"] == "qmc_parallel_tempering" and len(self.temperatures) == len(cpp_snap["temperatures"]):
                    cpp_snap["temperatures"] = _freeze_array(self.temperatures)
                if py_pl.get("status") == "done" and "best_energy_per_spin" in py_pl:
                    cpp_snap.pop("best_energy_per_spin", None)
                for k, v in cpp_snap.items():
                    if k in ("run_id", "family", "solver", "status", "provisional") and py_pl.get("status") in (
                        "done",
                        "stopped",
                        "error",
                    ):
                        continue
                    if k in merged and merged[k] is not None:
                        if v is None:
                            continue
                        try:
                            v_arr = np.asarray(v, dtype=np.float64)
                            m_arr = np.asarray(merged[k], dtype=np.float64)
                            if (
                                m_arr.shape == v_arr.shape
                                and np.any(np.isfinite(m_arr) & ~np.isfinite(v_arr))
                            ):
                                continue
                        except (TypeError, ValueError):
                            pass
                    merged[k] = v
                if py_pl.get("point_scalars"):
                    merged["point_scalars"] = py_pl["point_scalars"]
            else:
                merged.setdefault("backend", "python")
        else:
            merged.setdefault("backend", "python")

        if py_pl.get("status") in ("done", "stopped", "error"):
            merged["status"] = py_pl["status"]
            merged["phase"] = py_pl["phase"]
            merged["provisional"] = py_pl["provisional"]
            merged["certificate_issued"] = py_pl.get("certificate_issued", False)
            if py_pl["status"] == "done" and int(merged.get("total_units", 0)) > 0:
                merged["completed_units"] = int(merged["total_units"])

        total_commits = int(cpp_commits + self._py_commits)
        merged["stm_commits"] = total_commits
        merged["revision"] = int(py_rev + cpp_commits)
        return RunSnapshot(merged)

    def _snapshot_value(self) -> RunSnapshot:
        return self.take_snapshot()

    def list_children(self) -> List[XNodeBase]:
        shot = self.take_snapshot()
        if shot.kind == "parameter_scan":
            return [_PointProxyNode(self, i, f"pt_{i}") for i in range(len(shot.values))]
        if shot.kind == "qmc_parallel_tempering":
            n_t = len(shot.temperatures)
            idxs = sorted({0, n_t // 4, n_t // 2, (3 * n_t) // 4, max(0, n_t - 1)}) if n_t > 6 else list(range(n_t))
            return [_PointProxyNode(self, k, f"rep_{k}") for k in idxs if k < n_t]
        if shot.kind in ("finite_temperature", "finite_temperature_dynamics"):
            n_t = len(shot.temperatures_K)
            return [_PointProxyNode(self, k, f"temp_{k}") for k in range(n_t)]
        return []

    def get_child(self, key: str) -> XNodeBase:
        if key.startswith("pt_"):
            return _PointProxyNode(self, int(key[3:]), key)
        if key.startswith("rep_"):
            return _PointProxyNode(self, int(key[4:]), key)
        if key.startswith("temp_"):
            return _PointProxyNode(self, int(key[5:]), key)
        raise KeyError(f"RunNode {self.run_id!r} has no child {key!r}")


class FolderStmNode(XNodeBase):
    """Thread-safe container node (`Root()["runs"]`, `Root()["jobs"]`, `Root()["scratch"]`)."""

    def __init__(self, name: str, max_entries: int = 128) -> None:
        super().__init__(name)
        self._lock = threading.Lock()
        self._items: Dict[str, XNodeBase] = {}
        self._max_entries = max_entries

    def put(self, key: str, node: XNodeBase) -> None:
        with self._lock:
            if key in self._items:
                del self._items[key]
            self._items[key] = node
            while len(self._items) > self._max_entries:
                oldest = next(iter(self._items))
                del self._items[oldest]

    def list_children(self) -> List[XNodeBase]:
        with self._lock:
            return list(self._items.values())

    def get_child(self, key: str) -> XNodeBase:
        with self._lock:
            if key not in self._items:
                raise KeyError(f"Folder {self._name!r} has no entry {key!r}")
            return self._items[key]

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._items

    def __setitem__(self, key: str, value: Any) -> None:
        if isinstance(value, XNodeBase):
            self.put(str(key), value)
        else:
            with self._lock:
                existing = self._items.get(str(key))
            if isinstance(existing, ValueStmNode):
                existing.set_value(value)
            else:
                self.put(str(key), ValueStmNode(str(key), value))

    def _snapshot_value(self) -> Dict[str, Any]:
        return {"count": len(self.list_children())}


class LabRootNode(XNodeBase):
    """Singleton root of the Equipoise STM hierarchy (`Root()`)."""

    def __init__(self) -> None:
        super().__init__("Root")
        self._lock = threading.Lock()
        self._runs = FolderStmNode("runs", max_entries=128)
        self._jobs = FolderStmNode("jobs", max_entries=128)
        self._scratch = ValueStmNode("scratch", None)
        self._idle_run = RunNode("idle", action="idle", family="", solver="none")
        self._idle_run.update_python_payload(
            kind="idle",
            status="idle",
            phase="no_active_run",
            provisional=False,
            certificate_issued=False,
        )
        self._active_run: RunNode = self._idle_run

    def register_run(self, run_node: RunNode, make_active: bool = True) -> RunNode:
        self._runs.put(run_node.run_id, run_node)
        if make_active:
            with self._lock:
                self._active_run = run_node
        return run_node

    @property
    def active_run(self) -> RunNode:
        with self._lock:
            return self._active_run

    def list_children(self) -> List[XNodeBase]:
        return [self.active_run, self._runs, self._jobs, self._scratch]

    def get_child(self, key: str) -> XNodeBase:
        if key == "active":
            return self.active_run
        if key == "runs":
            return self._runs
        if key == "jobs":
            return self._jobs
        if key == "scratch":
            return self._scratch
        raise KeyError(f"Root has no child {key!r} (expected 'active', 'runs', 'jobs', or 'scratch')")

    def _snapshot_value(self) -> Dict[str, Any]:
        act = self.active_run.take_snapshot()
        return {
            "active_run_id": act.run_id,
            "active_status": act.status,
            "runs_count": len(self._runs.list_children()),
            "jobs_count": len(self._jobs.list_children()),
        }


_GLOBAL_ROOT = LabRootNode()
_TLS_RUN = threading.local()


def Root() -> LabRootNode:  # noqa: N802 - matches KAME Root() global API
    """Returns the process-wide Equipoise STM root node (`Root()["active"]`, `Root()["runs"]`)."""
    return _GLOBAL_ROOT


class TreeSnapshotView:
    """KAME-compatible subtree snapshot returned by `Snapshot(Root())` or `Snapshot(folder_node)`."""

    def __init__(self, root_node: XNodeBase) -> None:
        self._root = root_node
        self._cache: Dict[int, Any] = {}
        self._children_cache: Dict[int, List[XNodeBase]] = {}
        self._capture(root_node, max_depth=4)

    def _capture(self, node: XNodeBase, max_depth: int) -> None:
        nid = id(node)
        if nid in self._cache:
            return
        self._cache[nid] = node._snapshot_value()
        if max_depth > 0:
            ch = node.list_children()
            self._children_cache[nid] = ch
            for c in ch:
                self._capture(c, max_depth - 1)
        else:
            self._children_cache[nid] = []

    def list(self, node: XNodeBase | None = None) -> List[XNodeBase]:
        target = self._root if node is None else node
        if id(target) in self._children_cache:
            return list(self._children_cache[id(target)])
        return target.list_children()

    def __getitem__(self, node: XNodeBase | str) -> Any:
        if isinstance(node, str):
            target = self._root[node]
        else:
            target = node
        if id(target) in self._cache:
            return self._cache[id(target)]
        return target._snapshot_value()

    def __repr__(self) -> str:
        return f"<TreeSnapshotView root={self._root.getName()!r} value={self._cache.get(id(self._root))!r}>"


def Snapshot(node: XNodeBase | None = None) -> Any:  # noqa: N802 - matches KAME Snapshot(node) API
    """
    Captures an atomic, immutable Copy-on-Write snapshot of `node`.

    - `Snapshot(Root()["active"])` or `Snapshot()` (with no arguments) -> `RunSnapshot`
    - `Snapshot(value_node)` -> frozen value (or `TreeSnapshotView` when `node` is `Root()` / folder)
    """
    if node is None:
        return Root().active_run.take_snapshot()
    if isinstance(node, RunNode):
        return node.take_snapshot()
    if isinstance(node, ValueStmNode) and not node.list_children():
        return node._snapshot_value()
    if isinstance(node, _PointProxyNode):
        return node._snapshot_value()
    return TreeSnapshotView(node)


def current_bound_run() -> RunNode | None:
    return getattr(_TLS_RUN, "run_node", None)


def current_shown_run() -> RunNode | None:
    """The bound run, None within `start_state_run()`."""
    return None if getattr(_TLS_RUN, "start_state_run", False) else current_bound_run()


@contextlib.contextmanager
def start_state_run() -> Iterator[None]:
    """The runs inside prepare a start state, with a changed Hamiltonian: the live view does not show their energies."""
    node, outer = current_bound_run(), getattr(_TLS_RUN, "start_state_run", False)
    _TLS_RUN.start_state_run = True
    if _cpp is not None:
        _cpp.set_thread_run_handle(None)
    try:
        yield
    finally:
        _TLS_RUN.start_state_run = outer
        if _cpp is not None and node is not None and not outer:
            _cpp.set_thread_run_handle(node._cpp_handle)


def note_spins(count: int) -> None:
    """The number of spins (or electron modes) of the model that is solved next, by which the live view divides energies "per spin"."""
    node = current_bound_run()
    if node is not None:
        node.spins = int(count)


def note_temperatures(values: Sequence[float]) -> None:
    """The temperatures of the Monte Carlo ladder that is run next, for the live view: the C++ solvers only know `1 / beta` in the unit of their energies."""
    node = current_bound_run()
    if node is not None:
        node.temperatures = tuple(float(t) for t in values)


def current_scan_point_index() -> int | None:
    return getattr(_TLS_RUN, "scan_point_index", None)


@contextlib.contextmanager
def bind_scan_point_index(index: int) -> Iterator[None]:
    prev = getattr(_TLS_RUN, "scan_point_index", None)
    _TLS_RUN.scan_point_index = int(index)
    try:
        yield
    finally:
        _TLS_RUN.scan_point_index = prev


def stm_check_stopped() -> None:
    """Checks cooperative cancellation on the currently bound pure-Python `RunNode`."""
    node = current_bound_run()
    if node is not None:
        node.check_stopped()


def stm_publish_variational_sweep(
    *,
    sweep: int,
    n_sweeps: int,
    energies: Sequence[float],
    spins: int,
    bond_entropies: Sequence[float],
    max_bond_dim_used: int,
    disentangle_moves: int = 0,
    trial: int = 0,
    n_trials: int = 1,
) -> None:
    node = current_shown_run()
    if node is not None:
        node.publish_python_variational_sweep(
            sweep=sweep,
            n_sweeps=n_sweeps,
            energies=energies,
            spins=spins,
            bond_entropies=bond_entropies,
            max_bond_dim_used=max_bond_dim_used,
            disentangle_moves=disentangle_moves,
            trial=trial,
            n_trials=n_trials,
            point_index=current_scan_point_index(),
        )


def stm_publish_qmc_sweep(
    *,
    temperatures: Sequence[float],
    completed_sweeps: int,
    thermalization_sweeps: int,
    total_sweeps: int,
    swap_accept_rates: Sequence[float],
    log_zf: Sequence[float],
    running_energy_per_spin: Sequence[float],
) -> None:
    node = current_bound_run()
    if node is not None:
        node.publish_python_qmc_sweep(
            temperatures=temperatures,
            completed_sweeps=completed_sweeps,
            thermalization_sweeps=thermalization_sweeps,
            total_sweeps=total_sweeps,
            swap_accept_rates=swap_accept_rates,
            log_zf=log_zf,
            running_energy_per_spin=running_energy_per_spin,
        )


def stm_publish_krylov_step(
    *,
    sector_dim: int,
    lanczos_iter: int,
    max_iter: int,
    ritz_energy: float,
    residual_norm: float,
    stage: str = "ground_state",
) -> None:
    node = current_bound_run()
    if node is not None:
        node.publish_python_krylov_step(
            sector_dim=sector_dim,
            lanczos_iter=lanczos_iter,
            max_iter=max_iter,
            ritz_energy=ritz_energy,
            residual_norm=residual_norm,
            stage=stage,
            point_index=current_scan_point_index(),
        )


@contextlib.contextmanager
def bind_async_job_context(
    on_run_started: Callable[[RunNode], None],
    stop_event: threading.Event,
) -> Iterator[None]:
    """Binds an async job callback & stop event on the calling worker thread."""
    prev_cb = getattr(_TLS_RUN, "async_on_run", None)
    prev_ev = getattr(_TLS_RUN, "async_stop_event", None)
    _TLS_RUN.async_on_run = on_run_started
    _TLS_RUN.async_stop_event = stop_event
    try:
        yield
    finally:
        _TLS_RUN.async_on_run = prev_cb
        _TLS_RUN.async_stop_event = prev_ev


@contextlib.contextmanager
def scoped_solver_run(
    *,
    action: str,
    family: str,
    solver: str,
    run_node: RunNode | None = None,
) -> Iterator[Tuple[RunNode, bool]]:
    """
    Manages `RunNode` lifecycle for `run_experiment`, `compare_solvers`, and `scan_parameter`.
    Returns `(node, is_top_level)` and translates C++ `EQUIPOISE_JOB_STOPPED` into `JobStoppedError`.
    A run that ends without an error is completed, also if the solver does not say so (`RunNode.mark_completed`).
    """
    existing = current_bound_run()
    async_stop_ev: threading.Event | None = getattr(_TLS_RUN, "async_stop_event", None)
    async_cb: Callable[[RunNode], None] | None = getattr(_TLS_RUN, "async_on_run", None)

    if run_node is None and existing is not None:
        if async_stop_ev is not None and async_stop_ev.is_set():
            existing.request_stop()
        existing.check_stopped()
        try:
            yield existing, False
        except BaseException as exc:
            if _is_cpp_stopped_exc(exc):
                existing.mark_stopped()
                raise JobStoppedError(f"Run {existing.run_id!r} stopped cooperatively") from exc
            raise
        return

    node = run_node or RunNode(action=action, family=family, solver=solver)
    node.action = action
    if family:
        node.family = family
    if solver:
        node.solver = solver
    if async_cb is not None:
        async_cb(node)
    if async_stop_ev is not None and async_stop_ev.is_set():
        node.request_stop()

    with bind_run(node, register=True, make_active=True):
        node.check_stopped()
        try:
            yield node, True
        except JobStoppedError:
            node.mark_stopped()
            raise
        except BaseException as exc:
            if _is_cpp_stopped_exc(exc):
                node.mark_stopped()
                raise JobStoppedError(f"Run {node.run_id!r} stopped cooperatively") from exc
            node.mark_error(str(exc))
            raise
        if node._py_payload.get("status") not in ("done", "stopped", "error"):
            node.mark_completed()


@contextlib.contextmanager
def bind_run(run_node: RunNode, *, register: bool = True, make_active: bool = True) -> Iterator[RunNode]:
    """Binds `run_node` to the calling Python thread AND C++20 `tls_active_run_handle`."""
    if register:
        Root().register_run(run_node, make_active=make_active)
    prev_py = getattr(_TLS_RUN, "run_node", None)
    prev_cpp = _cpp.get_thread_run_handle() if _cpp is not None else None
    _TLS_RUN.run_node = run_node
    if _cpp is not None:
        _cpp.set_thread_run_handle(run_node._cpp_handle)
    try:
        yield run_node
    finally:
        _TLS_RUN.run_node = prev_py
        if _cpp is not None:
            _cpp.set_thread_run_handle(prev_cpp)


def render_stm_tree(path: str = "", depth: int = 2) -> str:
    """
    Renders a compact KAME-style indented tree (`name (type) = value`) from a wait-free
    `Snapshot(Root())`, safe to call at any moment without acquiring the IPython shell lock.
    """
    max_d = max(1, min(int(depth), 5))
    root = Root()
    target: XNodeBase = root[path] if path.strip("/") else root
    lines: List[str] = []

    def _fmt_node_line(nd: XNodeBase, indent: int, is_active_alias: bool = False) -> None:
        prefix = "  " * indent
        label = "active" if is_active_alias else nd.getName()
        if isinstance(nd, RunNode):
            s = nd.take_snapshot()
            guard = "PROVISIONAL" if s.provisional else "CERTIFIED"
            extra = ""
            if s.kind == "parameter_scan" and len(s.values):
                seeded = int(np.sum(~np.isnan(s.energies_per_spin)))
                extra = f", {s.param_name}: {seeded}/{len(s.values)} pts, coop={int(np.sum(s.coop_improvements))}"
            elif s.kind == "qmc_parallel_tempering" and len(s.swept_sweeps):
                extra = f", sweeps=[{int(np.min(s.swept_sweeps))}..{int(np.max(s.swept_sweeps))}]/{s.total_sweeps}"
            elif s.kind == "variational_sweeps":
                extra = f", sweep={s.sweep}/{s.n_sweeps}, E/P={s.best_energy_per_spin:.6f}"
            elif s.kind == "krylov_ed":
                extra = f", dim={s.sector_dim}, iter={s.lanczos_iter}"
            elif s.kind == "finite_temperature" and len(s.temperatures_K):
                seeded = int(np.sum(~np.isnan(s.internal_energy_per_site_meV)))
                extra = f", T: {seeded}/{len(s.temperatures_K)} pts, max_chi={int(np.max(s.max_bond_dims)) if len(s.max_bond_dims) else 0}"
            elif s.kind == "finite_temperature_dynamics" and len(s.temperatures_K):
                cts = s.completed_time_steps
                extra = f", T={len(s.temperatures_K)} pts, t_steps=[{int(np.min(cts)) if len(cts) else 0}..{int(np.max(cts)) if len(cts) else 0}]/{s.total_time_steps}"
            lines.append(
                f"{prefix}{label} (RunNode:{s.kind}) = [{guard}] status={s.status} phase={s.phase} "
                f"progress={s.completed_units}/{s.total_units} commits={s.stm_commits} "
                f"elapsed={s.elapsed_s:.2f}s{extra}"
            )
        elif isinstance(nd, _PointProxyNode):
            v = nd._snapshot_value()
            if "value" in v:
                ev = v.get("energy_per_spin")
                st = v.get("state", "pending")
                es = f"{ev:.6f}" if isinstance(ev, float) else "pending"
                lines.append(
                    f"{prefix}{label} (ScanPoint) = {v.get('param_name')}={v.get('value')}: "
                    f"E/P={es} [{st}], gen={v.get('stm_generation')}, coop={v.get('coop_improvements')}"
                )
            elif "T" in v:
                ev = v.get("energy_per_spin")
                es = f"{ev:.6f}" if isinstance(ev, float) else "therm"
                lines.append(
                    f"{prefix}{label} (QmcReplica) = T={v.get('T'):.4g}: "
                    f"sweeps={v.get('swept_sweeps')}, hamming={v.get('gs_hamming')}, E/P={es}"
                )
            elif "T_K" in v and "U_meV" in v:
                uv = v.get("U_meV")
                cv = v.get("chi_iso_emu_mol")
                us = f"{uv:.5f} meV" if isinstance(uv, float) else "pending"
                cs = f", chi={cv:.5f}" if isinstance(cv, float) else ""
                lines.append(
                    f"{prefix}{label} (ThermoPoint) = T={v.get('T_K'):.4g} K [{v.get('state')}]: "
                    f"U={us}{cs}, max_chi={v.get('max_bond_dim_used')}"
                )
            elif "T_K" in v and "completed_time_steps" in v:
                t1v = v.get("nmr_inv_t1_s_inv")
                t1s = f", 1/T1={t1v:.4g} s^-1" if isinstance(t1v, float) else ""
                lines.append(
                    f"{prefix}{label} (DynamicsPoint) = T={v.get('T_K'):.4g} K [{v.get('state')}]: "
                    f"steps={v.get('completed_time_steps')}/{v.get('total_time_steps')}{t1s}"
                )
            else:
                lines.append(f"{prefix}{label} (Point) = {v}")
        elif isinstance(nd, FolderStmNode):
            ch = nd.list_children()
            lines.append(f"{prefix}{label} (Folder) = {len(ch)} entries")
        elif isinstance(nd, ValueStmNode):
            val = nd._snapshot_value()
            ch = nd.list_children()
            if ch and val is None:
                lines.append(f"{prefix}{label} (Node) = {len(ch)} children")
            else:
                lines.append(f"{prefix}{label} (ValueNode) = {val!r}")
        elif isinstance(nd, LabRootNode):
            lines.append(f"{prefix}Root (LabRootNode)")
        else:
            lines.append(f"{prefix}{label} ({nd.__class__.__name__})")

    def _walk(nd: XNodeBase, cur_depth: int, indent: int, alias: bool = False) -> None:
        _fmt_node_line(nd, indent, is_active_alias=alias)
        if cur_depth >= max_d:
            return
        if isinstance(nd, LabRootNode):
            _walk(nd.active_run, cur_depth + 1, indent + 1, alias=True)
            for child in (nd._runs, nd._jobs, nd._scratch):
                _walk(child, cur_depth + 1, indent + 1)
        else:
            for child in nd.list_children():
                _walk(child, cur_depth + 1, indent + 1)

    if isinstance(target, LabRootNode):
        _walk(target, 0, 0)
    else:
        _walk(target, 0, 0, alias=(path.strip("/") == "active"))
    return "\n".join(lines)


_MAX_THREADS_REQUESTED: int = 0


def get_effective_threads() -> int:
    """Returns the active C++20 worker-pool thread count (or `1` in pure-Python fallback builds)."""
    if _cpp is not None and hasattr(_cpp, "get_effective_threads"):
        return int(_cpp.get_effective_threads())
    return 1


def set_max_threads(num_threads: int = 0) -> int:
    """
    Sets the maximum thread count used by Equipoise's C++20 parallel backends.

    Passing `0` restores automatic hardware concurrency. Returns the resulting
    effective thread count (`get_effective_threads()`).
    """
    global _MAX_THREADS_REQUESTED
    n = int(num_threads)
    if n < 0:
        raise ValueError("num_threads must be >= 0 (0 restores default hardware concurrency).")
    _MAX_THREADS_REQUESTED = n
    if _cpp is not None and hasattr(_cpp, "set_max_threads"):
        _cpp.set_max_threads(n)
    return get_effective_threads()


@contextlib.contextmanager
def max_threads_context(num_threads: int) -> Iterator[int]:
    """Context manager temporarily overriding `set_max_threads(num_threads)` and restoring the prior limit."""
    prev_req = _MAX_THREADS_REQUESTED
    eff = set_max_threads(num_threads)
    try:
        yield eff
    finally:
        set_max_threads(prev_req)
