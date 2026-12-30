# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
notebook_kernel.py — KAME-Style Embedded Interactive Python/IPython Kernel & `.ipynb`
Notebook Session Manager for the Equipoise Quantum Spin Laboratory MCP Server.

Provides:
  - Persistent in-process interactive namespace with pre-imported `eq` (`equipoise`),
    `np` (`numpy`), `SpinModelSpec`, `Root`, `Snapshot`, `Transaction`, `RunNode`,
    cooperative `sleep(sec)`, and `mcp_checkpoint(progress)`.
  - AST-based IPython-compatible bare-expression evaluation (`execute_code`), per-thread
    stdout/stderr isolation (preventing stdio JSON-RPC corruption), automatic `matplotlib`
    PNG figure capture, and standalone HTML/SVG artifact saving.
  - Background thread execution (`execute_code_async`, `get_result`, `stop_job`) wired to
    Equipoise's `RunNode` & C++20 `kamestm` `StmRunHandleCpp` atomic stop flag so even a
    single-line C++ solver call can be inspected mid-flight via `Snapshot(Root()["active"])`
    and halted cooperatively via `stop_job(job_id)`.
  - Zero-dependency nbformat v4.5 `.ipynb` reader/editor (`notebook_status`,
    `notebook_read`, `notebook_edit`) plus optional ZMQ `ipykernel` attachment when
    `ipykernel` is installed.
"""

from __future__ import annotations

import ast
import base64
import contextlib
from dataclasses import dataclass, field
import io
import json
import os
import pathlib
import sys
import tempfile
import threading
import time
import traceback
import uuid
import warnings
from typing import Any, Callable, Dict, Iterator, List, Mapping, TextIO, Tuple

import numpy as np

import equipoise as eq
from .lab import QuantumLatticeModelSpec, SpinModelSpec
from .stm import (
    JobStoppedError,
    Root,
    RunNode,
    RunSnapshot,
    Snapshot,
    Transaction,
    bind_async_job_context,
    render_stm_tree,
)


class _ThreadLocalCaptureStream(io.TextIOBase):
    """Routes `print()` / stdout / stderr per thread so async workers never corrupt MCP stdio."""

    def __init__(self, fallback: TextIO) -> None:
        super().__init__()
        self._fallback = fallback
        self._tls = threading.local()

    @contextlib.contextmanager
    def capture(self) -> Iterator[io.StringIO]:
        buf = io.StringIO()
        prev = getattr(self._tls, "buf", None)
        self._tls.buf = buf
        try:
            yield buf
        finally:
            self._tls.buf = prev

    def write(self, s: str) -> int:
        buf: io.StringIO | None = getattr(self._tls, "buf", None)
        if buf is not None:
            return buf.write(s)
        return self._fallback.write(s)

    def flush(self) -> None:
        buf: io.StringIO | None = getattr(self._tls, "buf", None)
        if buf is not None:
            buf.flush()
        else:
            self._fallback.flush()


@dataclass
class AsyncKernelJob:
    job_id: str
    code: str
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    status: str = "running"  # "running" | "done" | "stopped" | "error"
    progress: str = ""
    error: str | None = None
    stdout: str = ""
    stderr: str = ""
    result_repr: str | None = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    active_run: RunNode | None = None
    run_history: List[str] = field(default_factory=list)


def _show_repeated_warnings_again() -> None:
    """
    Lets a warning that an earlier cell has shown appear once more. Entering and leaving `catch_warnings` makes Python
    forget what it has shown and keeps the filters, which belong to the user and to all running cells.
    """
    with warnings.catch_warnings():
        pass


def _collect_result_warnings(val: Any) -> List[str]:
    """Extracts ground-state, Fock-cutoff, and unused-input warnings from an Equipoise result mapping."""
    if not isinstance(val, Mapping):
        return []
    out: List[str] = []

    def _add(msg: Any) -> None:
        if isinstance(msg, str) and msg and msg not in out:
            out.append(msg)

    for gw in val.get("geometry_warnings") or ():
        if isinstance(gw, str) and ("are not used by family" in gw or "open boundary is not used" in gw):
            _add(gw)
    obs = val.get("observables")
    if isinstance(obs, Mapping):
        _add(obs.get("ground_state_warning"))
    cert = val.get("certificate")
    if isinstance(cert, Mapping):
        for gw in cert.get("geometry_warnings") or ():
            if isinstance(gw, str) and ("are not used by family" in gw or "open boundary is not used" in gw):
                _add(gw)
        _add(cert.get("ground_state_warning"))
        _add(cert.get("fock_cutoff_warning"))
    runs = val.get("runs")
    if isinstance(runs, Mapping):
        for r in runs.values():
            for w in _collect_result_warnings(r):
                _add(w)
    points = val.get("points")
    if isinstance(points, list):
        for pt in points:
            if isinstance(pt, Mapping):
                for w in _collect_result_warnings(pt):
                    _add(w)
    return out


def _format_value_repr(val: Any, max_chars: int = 12000) -> str:
    header = "".join(f"[WARNING] {w}\n" for w in _collect_result_warnings(val))
    if isinstance(val, RunSnapshot):
        text = f"{val!r}\n{json.dumps(val.summary(), indent=2, ensure_ascii=False)}"
    else:
        text = repr(val)
    if len(text) > max_chars:
        half = max_chars // 2 - 40
        text = f"{text[:half]}\n... [truncated {len(text) - max_chars} chars; slice or summarize in Python] ...\n{text[-half:]}"
    return f"{header}{text}" if header else text


def _normalize_cell_source_lines(source: str | List[str]) -> List[str]:
    if isinstance(source, list):
        text = "".join(str(x) for x in source)
    else:
        text = str(source)
    if not text:
        return []
    return text.splitlines(keepends=True)


def _join_cell_source(source: Any) -> str:
    if isinstance(source, list):
        return "".join(str(x) for x in source)
    return str(source or "")


def _empty_notebook_dict() -> Dict[str, Any]:
    return {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (Equipoise)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


class EmbeddedLabKernel:
    """
    In-process interactive Python/IPython kernel and `.ipynb` session manager modeled on KAME.

    Shares zero-copy process memory with C++20 `kamestm` nodes so `tree`, `lab_status`, and
    `get_result` execute in O(1) wait-free time even while synchronous code or multi-core
    C++20 calculations are actively running.
    """

    def __init__(
        self,
        *,
        workspace_dir: str | pathlib.Path | None = None,
        notebook_path: str | pathlib.Path | None = None,
        plot_dir: str | pathlib.Path | None = None,
        redirect_global_stdio: bool = False,
    ) -> None:
        self.workspace_dir = pathlib.Path(workspace_dir or os.getcwd()).expanduser().resolve()
        env_nb = os.environ.get("EQUIPOISE_NOTEBOOK_PATH")
        if notebook_path is not None:
            nb_p = pathlib.Path(notebook_path).expanduser()
            if not nb_p.is_absolute():
                nb_p = self.workspace_dir / nb_p
            self.default_notebook_path = nb_p.resolve()
        elif env_nb:
            nb_p = pathlib.Path(env_nb).expanduser()
            if not nb_p.is_absolute():
                nb_p = self.workspace_dir / nb_p
            self.default_notebook_path = nb_p.resolve()
        else:
            existing_nbs = sorted(self.workspace_dir.glob("*.ipynb"))
            self.default_notebook_path = (
                existing_nbs[0].resolve()
                if len(existing_nbs) == 1
                else (self.workspace_dir / "equipoise_lab.ipynb").resolve()
            )

        if plot_dir is not None:
            self.plot_dir = pathlib.Path(plot_dir).expanduser().resolve()
        else:
            self.plot_dir = (self.workspace_dir / ".equipoise_mcp" / "plots").resolve()

        self._exec_lock = threading.Lock()
        self._jobs_lock = threading.Lock()
        self._nb_lock = threading.Lock()

        self._kernel_busy = False
        self._running_cell_index: int | None = None
        self._last_started_cell_index: int | None = None
        self._execution_count = 0
        self._plot_counter = 0
        self._zmq_connection_file: str | None = None

        self._jobs: Dict[str, AsyncKernelJob] = {}
        self._tls_job = threading.local()

        self._stdout_proxy = _ThreadLocalCaptureStream(sys.stderr)
        self._stderr_proxy = _ThreadLocalCaptureStream(sys.stderr)
        self._stdio_redirected = False
        if redirect_global_stdio:
            self.install_stdio_guard()

        self.In: List[str] = [""]
        self.Out: Dict[int, Any] = {}
        self.ns: Dict[str, Any] = {
            "__name__": "__main__",
            "eq": eq,
            "equipoise": eq,
            "np": np,
            "SpinModelSpec": SpinModelSpec,
            "QuantumLatticeModelSpec": QuantumLatticeModelSpec,
            "Root": Root,
            "Snapshot": Snapshot,
            "Transaction": Transaction,
            "RunNode": RunNode,
            "JobStoppedError": JobStoppedError,
            "sleep": self.coop_sleep,
            "mcp_checkpoint": self.mcp_checkpoint,
            "In": self.In,
            "Out": self.Out,
        }

    def install_stdio_guard(self) -> None:
        """Redirects Python-level `sys.stdout`/`sys.stderr` through thread-local capture proxies."""
        if not self._stdio_redirected:
            sys.stdout = self._stdout_proxy  # type: ignore[assignment]
            sys.stderr = self._stderr_proxy  # type: ignore[assignment]
            self._stdio_redirected = True

    # ------------------------------------------------------------------
    # Cooperative checkpoint & sleep primitives (pre-imported into kernel)
    # ------------------------------------------------------------------
    def mcp_checkpoint(self, progress: Any = None) -> None:
        """
        Publishes `progress` for the calling `execute_code_async` job and raises
        `JobStoppedError` immediately if `stop_job(job_id)` was requested.
        """
        job: AsyncKernelJob | None = getattr(self._tls_job, "job", None)
        if job is not None:
            if progress is not None:
                msg = str(progress)
                with self._jobs_lock:
                    job.progress = msg
                Root()["jobs"][job.job_id] = {"status": job.status, "progress": msg}
            if job.stop_event.is_set():
                if job.active_run is not None:
                    job.active_run.request_stop()
                raise JobStoppedError(f"Job {job.job_id!r} stopped at mcp_checkpoint")
        elif progress is not None:
            Root()["scratch"]["last_checkpoint"] = str(progress)

    def coop_sleep(self, seconds: float) -> None:
        """Interruptible sleep checking `mcp_checkpoint()` every 20 ms."""
        rem = max(0.0, float(seconds))
        deadline = time.perf_counter() + rem
        while True:
            self.mcp_checkpoint(None)
            now = time.perf_counter()
            if now >= deadline:
                break
            time.sleep(min(0.02, deadline - now))

    # ------------------------------------------------------------------
    # Optional ZMQ ipykernel bridge (when `ipykernel` is installed)
    # ------------------------------------------------------------------
    def try_start_zmq_kernel(self, connection_file: str | pathlib.Path | None = None) -> str | None:
        """
        Optionally exposes `self.ns` over a Jupyter ZMQ connection file when `ipykernel`
        is installed in the host Python environment (`jupyter console --existing <file>`).
        """
        if self._zmq_connection_file is not None:
            return self._zmq_connection_file
        try:
            from ipykernel.kernelapp import IPKernelApp  # type: ignore[import-not-found]
        except Exception:
            return None

        cfile = (
            pathlib.Path(connection_file).expanduser().resolve()
            if connection_file is not None
            else (self.workspace_dir / ".equipoise_mcp" / f"kernel-equipoise-{os.getpid()}.json").resolve()
        )
        cfile.parent.mkdir(parents=True, exist_ok=True)

        ready = threading.Event()
        err_holder: List[str] = []

        def _zmq_thread() -> None:
            try:
                app = IPKernelApp.instance()
                app.connection_file = str(cfile)
                app.initialize(["python", "-f", str(cfile)])
                app.kernel.user_ns = self.ns
                self._zmq_connection_file = str(app.abs_connection_file)
                ready.set()
                app.start()
            except Exception as exc:  # pragma: no cover - environment-dependent ZMQ bind
                err_holder.append(str(exc))
                ready.set()

        th = threading.Thread(target=_zmq_thread, daemon=True, name="equipoise-zmq-ipykernel")
        th.start()
        ready.wait(timeout=3.0)
        if err_holder:
            return None
        return self._zmq_connection_file

    # ------------------------------------------------------------------
    # Code compilation & bare-expression evaluation
    # ------------------------------------------------------------------
    def _eval_ast_in_ns(self, code: str, filename: str) -> Any:
        parsed = ast.parse(code, filename=filename, mode="exec")
        if not parsed.body:
            return None
        if isinstance(parsed.body[-1], ast.Expr):
            prefix_mod = ast.Module(body=parsed.body[:-1], type_ignores=[])
            last_expr = ast.Expression(body=parsed.body[-1].value)
            ast.fix_missing_locations(prefix_mod)
            ast.fix_missing_locations(last_expr)
            if prefix_mod.body:
                exec(compile(prefix_mod, filename, "exec"), self.ns, self.ns)
            return eval(compile(last_expr, filename, "eval"), self.ns, self.ns)
        exec(compile(parsed, filename, "exec"), self.ns, self.ns)
        return None

    def _capture_matplotlib_and_visuals(self, val: Any) -> Tuple[List[Dict[str, Any]], bool]:
        """Captures open `matplotlib` figures (if any) and standalone HTML/SVG return values."""
        images: List[Dict[str, Any]] = []
        drop_val_repr = False

        plt = sys.modules.get("matplotlib.pyplot")
        if plt is not None:
            try:
                fignums = list(plt.get_fignums())
            except Exception:
                fignums = []
            if fignums:
                self.plot_dir.mkdir(parents=True, exist_ok=True)
                for fnum in fignums:
                    fig = plt.figure(fnum)
                    self._plot_counter += 1
                    fname = f"plot_{int(time.time())}_{self._plot_counter:03d}.png"
                    fpath = self.plot_dir / fname
                    buf = io.BytesIO()
                    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
                    png_bytes = buf.getvalue()
                    fpath.write_bytes(png_bytes)
                    images.append(
                        {
                            "mimeType": "image/png",
                            "data": base64.b64encode(png_bytes).decode("ascii"),
                            "path": str(fpath),
                        }
                    )
                    if val is fig:
                        drop_val_repr = True
                    plt.close(fig)

        if isinstance(val, str):
            s_lstrip = val.lstrip()
            if s_lstrip.startswith("<!doctype html") or s_lstrip.startswith("<html") or s_lstrip.startswith("<!DOCTYPE html"):
                self.plot_dir.mkdir(parents=True, exist_ok=True)
                self._plot_counter += 1
                hpath = self.plot_dir / f"explorer_{int(time.time())}_{self._plot_counter:03d}.html"
                hpath.write_text(val, encoding="utf-8")
                images.append({"mimeType": "text/html", "path": str(hpath), "bytes": len(val.encode("utf-8"))})
                drop_val_repr = True
            elif s_lstrip.startswith("<svg"):
                self.plot_dir.mkdir(parents=True, exist_ok=True)
                self._plot_counter += 1
                spath = self.plot_dir / f"figure_{int(time.time())}_{self._plot_counter:03d}.svg"
                spath.write_text(val, encoding="utf-8")
                images.append({"mimeType": "image/svg+xml", "path": str(spath), "bytes": len(val.encode("utf-8"))})
                drop_val_repr = True

        return images, drop_val_repr

    def execute_code(self, code: str, *, cell_index: int | None = None) -> Dict[str, Any]:
        """
        Executes `code` synchronously in the embedded kernel namespace.
        Returns `{"ok", "execution_count", "result", "stdout", "stderr", "plots", "error"}`.
        """
        src = str(code or "")
        with self._exec_lock:
            self._kernel_busy = True
            self._running_cell_index = cell_index
            if cell_index is not None:
                self._last_started_cell_index = cell_index
            self._execution_count += 1
            exec_no = self._execution_count
            self.In.append(src)

            val: Any = None
            err_text: str | None = None

            with self._stdout_proxy.capture() as out_buf, self._stderr_proxy.capture() as err_buf:
                _show_repeated_warnings_again()
                if self._stdio_redirected:
                    try:
                        val = self._eval_ast_in_ns(src, f"<equipoise-cell-{exec_no}>")
                    except Exception:
                        err_text = traceback.format_exc()
                else:
                    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                        try:
                            val = self._eval_ast_in_ns(src, f"<equipoise-cell-{exec_no}>")
                        except Exception:
                            err_text = traceback.format_exc()

                plots, drop_repr = self._capture_matplotlib_and_visuals(val)

            stdout_s = out_buf.getvalue()
            stderr_s = err_buf.getvalue()
            res_repr: str | None = None
            if err_text is None and val is not None and not drop_repr:
                self.ns["_"] = val
                self.Out[exec_no] = val
                res_repr = _format_value_repr(val)

            self._running_cell_index = None
            self._kernel_busy = False

        return {
            "ok": err_text is None,
            "execution_count": exec_no,
            "result": res_repr,
            "stdout": stdout_s,
            "stderr": stderr_s,
            "plots": plots,
            "error": err_text,
        }

    # ------------------------------------------------------------------
    # Asynchronous background execution (`execute_code_async`, `get_result`, `stop_job`)
    # ------------------------------------------------------------------
    def execute_code_async(self, code: str) -> Dict[str, Any]:
        """
        Launches long-running Python code in a background kernel thread while keeping
        `execute_code`, `tree`, `lab_status`, and `get_result` immediately responsive.
        """
        src = str(code or "")
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        job = AsyncKernelJob(job_id=job_id, code=src)
        with self._jobs_lock:
            self._jobs[job_id] = job
        Root()["jobs"][job_id] = {"status": "running", "progress": ""}

        def _on_run_started(run_node: RunNode) -> None:
            with self._jobs_lock:
                job.active_run = run_node
                job.run_history.append(run_node.run_id)
                if job.stop_event.is_set():
                    run_node.request_stop()

        def _worker() -> None:
            self._tls_job.job = job
            try:
                with self._stdout_proxy.capture() as out_buf, self._stderr_proxy.capture() as err_buf:
                    _show_repeated_warnings_again()
                    with bind_async_job_context(_on_run_started, job.stop_event):
                        val = self._eval_ast_in_ns(src, f"<equipoise-async-{job_id}>")
                with self._jobs_lock:
                    job.stdout = out_buf.getvalue()
                    job.stderr = err_buf.getvalue()
                    if val is not None:
                        self.ns[f"_job_{job_id}"] = val
                        job.result_repr = _format_value_repr(val, max_chars=4000)
                    job.status = "done"
                    job.finished_at = time.time()
                Root()["jobs"][job_id] = {"status": "done", "progress": job.progress}
            except JobStoppedError as stop_exc:
                with self._jobs_lock:
                    job.status = "stopped"
                    if not job.progress:
                        job.progress = str(stop_exc)
                    job.finished_at = time.time()
                Root()["jobs"][job_id] = {"status": "stopped", "progress": job.progress}
            except Exception:
                tb = traceback.format_exc()
                with self._jobs_lock:
                    job.status = "error"
                    job.error = tb
                    job.finished_at = time.time()
                Root()["jobs"][job_id] = {"status": "error", "progress": job.progress, "error": tb}
            finally:
                self._tls_job.job = None

        th = threading.Thread(target=_worker, daemon=True, name=f"equipoise-async-{job_id}")
        th.start()
        return {"job_id": job_id, "status": "running"}

    def get_result(self, job_id: str) -> Dict[str, Any]:
        """Returns compact status, latest `mcp_checkpoint` progress, and live STM `RunSnapshot` summary."""
        jid = str(job_id)
        with self._jobs_lock:
            if jid not in self._jobs:
                raise KeyError(f"Unknown job_id {jid!r}")
            job = self._jobs[jid]
            status = job.status
            progress = job.progress
            err = job.error
            started = job.started_at
            finished = job.finished_at
            active_run = job.active_run
            res_repr = job.result_repr
            out_s = job.stdout
            err_s = job.stderr

        elapsed = (finished if finished is not None else time.time()) - started
        payload: Dict[str, Any] = {
            "job_id": jid,
            "status": status,
            "progress": progress,
            "elapsed_s": round(max(0.0, elapsed), 3),
        }
        if active_run is not None:
            payload["run_path"] = f"runs/{active_run.run_id}"
            payload["snapshot"] = active_run.take_snapshot().summary()
        if err_s:
            payload["stderr"] = err_s[-4000:]  # Python warnings end up here
        if status == "done":
            if res_repr is not None:
                payload["result_preview"] = res_repr
            if out_s:
                payload["stdout"] = out_s[-4000:]
        elif status == "error" and err is not None:
            payload["error"] = err
        return payload

    def stop_job(self, job_id: str) -> Dict[str, Any]:
        """
        Requests cooperative stop of `job_id`, tripping both Python `mcp_checkpoint()` and
        any active C++20 `kamestm` / Lanczos / DMRG / QMC solver's atomic stop flag.
        """
        jid = str(job_id)
        with self._jobs_lock:
            if jid not in self._jobs:
                raise KeyError(f"Unknown job_id {jid!r}")
            job = self._jobs[jid]
            job.stop_event.set()
            active_run = job.active_run
            cur_status = job.status
        if active_run is not None:
            active_run.request_stop()
        return {
            "job_id": jid,
            "status": cur_status,
            "stop_requested": True,
            "active_run_id": active_run.run_id if active_run is not None else None,
        }

    # ------------------------------------------------------------------
    # `.ipynb` Notebook tools (`notebook_status`, `notebook_read`, `notebook_edit`)
    # ------------------------------------------------------------------
    def _resolve_nb_path(self, path: str = "") -> pathlib.Path:
        p_str = str(path or "").strip()
        if not p_str:
            return self.default_notebook_path
        p = pathlib.Path(p_str).expanduser()
        if not p.is_absolute():
            p = self.workspace_dir / p
        resolved = p.resolve()
        ws_root = self.workspace_dir.resolve()
        if not resolved.is_relative_to(ws_root):
            raise ValueError(f"Notebook path {resolved} is outside workspace directory {ws_root}.")
        return resolved

    def _load_or_init_nb(self, nb_path: pathlib.Path) -> Dict[str, Any]:
        if not nb_path.exists():
            return _empty_notebook_dict()
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "cells" not in data:
            raise ValueError(f"Invalid .ipynb JSON structure in {nb_path}")
        data.setdefault("nbformat", 4)
        data.setdefault("nbformat_minor", 5)
        data.setdefault("metadata", _empty_notebook_dict()["metadata"])
        return data

    def _atomic_save_nb(self, nb_path: pathlib.Path, nb_data: Mapping[str, Any]) -> None:
        nb_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".equipoise_nb_", suffix=".ipynb", dir=str(nb_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(nb_data, fh, indent=1, ensure_ascii=False)
                fh.write("\n")
            os.replace(tmp_name, nb_path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    def notebook_status(self) -> Dict[str, Any]:
        """Overview of open/bound `.ipynb` notebooks, kernel busy/idle state, and active async jobs."""
        nb_path = self.default_notebook_path
        exists = nb_path.exists()
        cell_cnt = 0
        if exists:
            with self._nb_lock, contextlib.suppress(Exception):
                cell_cnt = len(self._load_or_init_nb(nb_path).get("cells", []))

        with self._jobs_lock:
            running_jobs = [
                {"job_id": j.job_id, "progress": j.progress, "elapsed_s": round(time.time() - j.started_at, 2)}
                for j in self._jobs.values()
                if j.status == "running"
            ]

        act_snap = Root().active_run.take_snapshot()
        return {
            "notebook_path": str(nb_path),
            "exists_on_disk": exists,
            "cell_count": cell_cnt,
            "kernel_busy": self._kernel_busy,
            "running_cell_index": self._running_cell_index,
            "last_started_cell_index": self._last_started_cell_index,
            "execution_count": self._execution_count,
            "running_async_jobs": running_jobs,
            "active_stm_run": act_snap.summary() if act_snap.run_id != "idle" else None,
            "zmq_connection_file": self._zmq_connection_file,
        }

    def notebook_read(self, path: str = "", with_outputs: bool = False) -> Dict[str, Any]:
        """Reads `.ipynb` cells with 0-based indices and optional trimmed outputs."""
        nb_path = self._resolve_nb_path(path)
        with self._nb_lock:
            nb = self._load_or_init_nb(nb_path)
        cells_out: List[Dict[str, Any]] = []
        for idx, cell in enumerate(nb.get("cells", [])):
            entry: Dict[str, Any] = {
                "index": idx,
                "id": cell.get("id", f"cell-{idx}"),
                "cell_type": cell.get("cell_type", "code"),
                "execution_count": cell.get("execution_count"),
                "source": _join_cell_source(cell.get("source", "")),
            }
            if with_outputs and cell.get("cell_type") == "code":
                trimmed_outs: List[str] = []
                for out in cell.get("outputs", []) or []:
                    otype = out.get("output_type", "")
                    if otype == "stream":
                        txt = _join_cell_source(out.get("text", ""))
                        trimmed_outs.append(txt[:1200])
                    elif otype in ("execute_result", "display_data"):
                        data = out.get("data") or {}
                        if "image/png" in data:
                            trimmed_outs.append("[image/png output]")
                        elif "text/plain" in data:
                            trimmed_outs.append(_join_cell_source(data["text/plain"])[:1200])
                    elif otype == "error":
                        trimmed_outs.append(f"{out.get('ename', 'Error')}: {out.get('evalue', '')}")
                entry["outputs"] = trimmed_outs
            cells_out.append(entry)
        return {
            "notebook_path": str(nb_path),
            "exists_on_disk": nb_path.exists(),
            "cell_count": len(cells_out),
            "cells": cells_out,
        }

    def notebook_edit(
        self,
        *,
        path: str = "",
        index: int,
        source: str = "",
        mode: str = "replace",
        cell_type: str = "code",
    ) -> Dict[str, Any]:
        """Replaces, inserts, or deletes a cell in the `.ipynb` on disk via atomic JSON write."""
        if mode not in ("replace", "insert", "delete"):
            raise ValueError(f"Unsupported notebook_edit mode {mode!r} (expected 'replace', 'insert', or 'delete')")
        if cell_type not in ("code", "markdown"):
            raise ValueError(f"Unsupported cell_type {cell_type!r} (expected 'code' or 'markdown')")

        nb_path = self._resolve_nb_path(path)
        with self._nb_lock:
            nb = self._load_or_init_nb(nb_path)
            cells: List[Dict[str, Any]] = list(nb.get("cells", []))
            n = len(cells)

            if self._kernel_busy and self._running_cell_index is not None:
                eff_idx = (n + index) if (index < 0 and mode != "insert") else index
                if eff_idx == self._running_cell_index and mode in ("replace", "delete"):
                    raise RuntimeError(
                        f"Refusing to {mode} cell {eff_idx} while it is actively executing in the kernel."
                    )

            def _make_cell(ctype: str, src_text: str, existing_id: str | None = None) -> Dict[str, Any]:
                cid = existing_id or uuid.uuid4().hex[:8]
                if ctype == "markdown":
                    return {
                        "id": cid,
                        "cell_type": "markdown",
                        "metadata": {},
                        "source": _normalize_cell_source_lines(src_text),
                    }
                return {
                    "id": cid,
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": _normalize_cell_source_lines(src_text),
                }

            if mode == "insert":
                ins_at = n if index < 0 or index > n else index
                cells.insert(ins_at, _make_cell(cell_type, source))
                edited_idx = ins_at
            elif mode == "replace":
                eff = (n + index) if index < 0 else index
                if eff < 0 or eff >= n:
                    raise IndexError(f"Cell index {index} out of range for notebook with {n} cells")
                prev_cell = cells[eff]
                ctype = prev_cell.get("cell_type", cell_type)
                cells[eff] = _make_cell(ctype, source, existing_id=prev_cell.get("id"))
                edited_idx = eff
            else:  # delete
                eff = (n + index) if index < 0 else index
                if eff < 0 or eff >= n:
                    raise IndexError(f"Cell index {index} out of range for notebook with {n} cells")
                cells.pop(eff)
                edited_idx = eff

            nb["cells"] = cells
            self._atomic_save_nb(nb_path, nb)

        return {
            "ok": True,
            "notebook_path": str(nb_path),
            "mode": mode,
            "edited_index": edited_idx,
            "cell_count": len(cells),
            "reload_notice": (
                f"Updated {nb_path.name} on disk ({mode} at cell {edited_idx}). "
                "Please reload the notebook in JupyterLab / VS Code to view the updated cells."
            ),
        }

    def lab_status(self) -> Dict[str, Any]:
        """Non-blocking laboratory & `kamestm`/`kamepoolalloc` telemetry overview (`kame_status` equivalent)."""
        has_cpp = bool(getattr(eq.lab, "HAS_CPP", False))
        pool_stats: Any = None
        if has_cpp:
            with contextlib.suppress(Exception):
                import equipoise_cpp as _cpp  # type: ignore[import-not-found]

                if hasattr(_cpp, "kame_pool_stats"):
                    pool_stats = dict(_cpp.kame_pool_stats())
        nb_stat = self.notebook_status()
        return {
            "equipoise_version": eq.__version__,
            "supported_model_families": 15,
            "cpp20_kamestm_enabled": has_cpp,
            "kamepoolalloc_stats": pool_stats,
            "kernel_busy": nb_stat["kernel_busy"],
            "execution_count": nb_stat["execution_count"],
            "running_async_jobs": nb_stat["running_async_jobs"],
            "active_stm_run": nb_stat["active_stm_run"],
            "notebook_path": nb_stat["notebook_path"],
            "zmq_connection_file": nb_stat["zmq_connection_file"],
        }

    def tree(self, path: str = "", depth: int = 2) -> str:
        """Non-blocking KAME-style indented STM tree rendered via `Snapshot(Root())`."""
        return render_stm_tree(path=path, depth=depth)
