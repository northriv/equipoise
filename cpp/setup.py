# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
"""Standalone build script for the optional C++20 + Eigen + kamestm/kamepoolalloc bonus module."""

from __future__ import annotations

import os
import platform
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
define_macros = [
    ("KAMEPOOLALLOC_DYLIB", "1"),
    ("KAMEPOOLALLOC_CONSERVATIVE_INTERCEPT", "1"),
    ("KAMEPOOLALLOC_NO_LIBC_INTERPOSE", "1"),
    ("KAMEPOOLALLOC_EXPLICIT_ONLY", "1"),
]
if platform.system() == "Linux":
    # A CPython extension is always dlopen()ed, and kamepoolalloc's default initial-exec TLS (~27 KiB)
    # does not fit glibc's static-TLS surplus for late-loaded libraries ("cannot allocate memory in
    # static TLS block").  Safe here because the pool never interposes libc malloc (the upstream guard,
    # KAME 8686b091b / INV-22, requires KAMEPOOLALLOC_NO_LIBC_INTERPOSE and no KAMEPOOLALLOC_FULL_INTERCEPT).
    define_macros.append(("KAMEPOOLALLOC_DLOPEN_SAFE_TLS", "1"))
if os.environ.get("EQUIPOISE_PORTABLE_CPP") == "1":
    define_macros.append(("EQUIPOISE_PORTABLE_CPP", "1"))

portable_march = os.environ.get("EQUIPOISE_PORTABLE_MARCH") == "1"
arch = platform.machine().lower()

if os.name == "nt":
    extra_compile_args = ["/O2", "/std:c++20", "/EHsc", "/utf-8"]
elif platform.system() == "Darwin":
    extra_compile_args = [
        "-O3",
        "-std=c++20",
        "-fvisibility=hidden",
        "-fvisibility-inlines-hidden",
        "-mmacosx-version-min=11.0",
    ]
    if not portable_march:
        extra_compile_args.append("-mcpu=native" if arch in ("arm64", "aarch64") else "-march=native")
    if arch in ("x86_64", "amd64"):
        extra_compile_args.append("-mcx16")
    if os.environ.get("EQUIPOISE_PORTABLE_CPP") != "1":
        define_macros.append(("EIGEN_USE_BLAS", "1"))
    extra_link_args = ["-mmacosx-version-min=11.0", "-framework", "Accelerate"]
else:
    extra_compile_args = [
        "-O3",
        "-std=c++20",
        "-pthread",
        "-fvisibility=hidden",
        "-fvisibility-inlines-hidden",
    ]
    if not portable_march:
        extra_compile_args.append("-march=native")
    if arch in ("x86_64", "amd64"):
        extra_compile_args.append("-mcx16")
    extra_link_args = ["-pthread"]

setup(
    name="equipoise_cpp",
    version="0.9.0",
    ext_modules=[
        Pybind11Extension(
            "equipoise_cpp",
            [
                "bindings.cpp",
                "third_party/kamepoolalloc/allocator.cpp",
                "third_party/kamestm/threadlocal.cpp",
                "third_party/kamestm/xthread.cpp",
                "third_party/kamestm/xtime.cpp",
            ],
            depends=[
                "boson_eigen.hpp",
                "broken_symmetry_rpa_eigen.hpp",
                "camps_eigen.hpp",
                "cce_eigen.hpp",
                "classical_mc_eigen.hpp",
                "clifford_eigen.hpp",
                "dmft_eigen.hpp",
                "fermion_camps_eigen.hpp",
                "flex_eigen.hpp",
                "fluctuation_rpa_eigen.hpp",
                "ftlm_tpq_eigen.hpp",
                "impurity_eigen.hpp",
                "jkgamma_eigen.hpp",
                "kame_concurrency.hpp",
                "kitaev_eigen.hpp",
                "kondo_eigen.hpp",
                "lattice_graph_camps_eigen.hpp",
                "mps_dynamics_eigen.hpp",
                "multilayer_hubbard_eigen.hpp",
                "plateaus_eigen.hpp",
                "rixs_raman_eigen.hpp",
                "spin1_eigen.hpp",
                "spin_ice_eigen.hpp",
                "sse_qmc_eigen.hpp",
                "statevector_eigen.hpp",
                "symmetry_eigen.hpp",
                "thermo_eigen.hpp",
                "tj_eigen.hpp",
                "versor_eigen.hpp",
            ],
            include_dirs=[
                eigen_inc,
                ".",
                "third_party/kamepoolalloc",
                "third_party/kamestm",
            ],
            define_macros=define_macros,
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
            cxx_std=20,
        )
    ],
    cmdclass={"build_ext": build_ext},
)
