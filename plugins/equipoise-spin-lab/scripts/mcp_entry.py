#!/usr/bin/env python3
# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Self-bootstrapping stdio MCP entrypoint for the Equipoise Quantum Spin Lab plugin.

Resolves `src/` and `cpp/` relative to this repository (even when the plugin folder is
symlinked into `~/.gemini/config/plugins/equipoise-spin-lab`). If the default `python3`
on PATH is a PEP-668 system interpreter without `numpy`, transparently re-execs via `uv`
while preserving `stdin`/`stdout` JSON-RPC pipes.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys


def _find_uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    for candidate in (
        pathlib.Path.home() / ".local" / "bin" / "uv",
        pathlib.Path("/opt/homebrew/bin/uv"),
        pathlib.Path("/usr/local/bin/uv"),
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def main() -> None:
    here = pathlib.Path(__file__).resolve()
    repo_root = here.parents[3]
    src_dir = repo_root / "src"
    cpp_dir = repo_root / "cpp"
    if cpp_dir.is_dir():
        sys.path.insert(0, str(cpp_dir))
    if src_dir.is_dir():
        sys.path.insert(0, str(src_dir))

    try:
        import numpy as _np  # noqa: F401
    except ImportError:
        if "--bootstrapped" not in sys.argv:
            uv_bin = _find_uv()
            if uv_bin is not None:
                probe = subprocess.run(
                    [uv_bin, "run", "--no-project", "--offline", "--with", "numpy", "python3.13", "-c", "import numpy"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if probe.returncode == 0:
                    os.execv(
                        uv_bin,
                        [uv_bin, "run", "--no-project", "--offline", "--with", "numpy", "python3.13", str(here), "--bootstrapped"],
                    )
                os.execv(
                    uv_bin,
                    [uv_bin, "run", "--no-project", "--with", "numpy", "python3", str(here), "--bootstrapped"],
                )
        raise

    from equipoise.mcp_server import serve_stdio

    serve_stdio()


if __name__ == "__main__":
    main()
