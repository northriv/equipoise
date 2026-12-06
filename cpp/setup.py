# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Standalone build script for the optional C++20 + Eigen + pybind11 bonus module."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

HERE = Path(__file__).resolve().parent
os.chdir(HERE)


def _find_eigen_include() -> str:
    env_dir = os.environ.get("EIGEN3_INCLUDE_DIR")
    if env_dir and (Path(env_dir) / "Eigen" / "Dense").exists():
        return env_dir

    candidates = [
        "/opt/homebrew/include/eigen3",
        "/usr/local/include/eigen3",
        "/usr/include/eigen3",
    ]
    conda = os.environ.get("CONDA_PREFIX")
    if conda:
        candidates.insert(0, str(Path(conda) / "include" / "eigen3"))
        candidates.insert(1, str(Path(conda) / "Library" / "include" / "eigen3"))

    for path in candidates:
        if (Path(path) / "Eigen" / "Dense").exists():
            return path

    try:
        out = subprocess.check_output(["pkg-config", "--cflags-only-I", "eigen3"], text=True).strip()
        for tok in out.split():
            if tok.startswith("-I"):
                inc = tok[2:]
                if (Path(inc) / "Eigen" / "Dense").exists():
                    return inc
    except Exception:
        pass
    raise RuntimeError("Eigen3 headers not found. Set EIGEN3_INCLUDE_DIR=/path/to/eigen3.")


eigen_inc = _find_eigen_include()
extra_compile_args = ["-O3"]
extra_link_args: list[str] = []
if os.name == "nt":
    extra_compile_args = ["/O2", "/std:c++20", "/EHsc"]
elif os.uname().sysname == "Darwin":
    extra_compile_args = [
        "-O3",
        "-std=c++20",
        "-fvisibility=hidden",
        "-mmacosx-version-min=11.0",
        "-mcpu=native",
    ]
    extra_link_args = ["-mmacosx-version-min=11.0"]
else:
    extra_compile_args = ["-O3", "-std=c++20", "-fvisibility=hidden", "-march=native"]

setup(
    name="equipoise_cpp",
    version="0.1.0",
    ext_modules=[
        Pybind11Extension(
            "equipoise_cpp",
            ["bindings.cpp"],
            include_dirs=[eigen_inc, "."],
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
            cxx_std=20,
        )
    ],
    cmdclass={"build_ext": build_ext},
)
