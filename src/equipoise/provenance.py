# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Provenance records for published results (explorer payloads, `docs/*_results.json`, reports).

- `software_provenance()`: which `equipoise` produced the numbers (version, git commit, dirty flag,
  time stamp, Python / NumPy versions).
- `symmetry_reduction_audit(spec)`: which symmetry reduction `SymmetryReducedSolver` applies to a
  model, and the measured residuals of the reduced solver against the unreduced full-Hilbert-space
  solvers for that same model and size. The record states its own scope: a claim of numerical
  agreement holds only for the model, size and observables that were actually compared.
"""

from __future__ import annotations

import datetime
import pathlib
import platform
import subprocess
from typing import Any, Dict, List, Sequence

import numpy as np

__all__ = ["software_provenance", "symmetry_reduction_audit"]


def _git(repo_root: pathlib.Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def software_provenance() -> Dict[str, Any]:
    """
    JSON-ready record of the software that produced a result.

    `git_commit` is the full SHA of the source checkout this package was imported from, or `None`
    when the package is not running from its own git checkout (e.g. installed from a wheel), in
    which case `equipoise_version` is the only identifier. `git_dirty=True` means the working tree
    had uncommitted changes, so the commit alone does not pin the code. `git_describe` names the
    nearest release tag (e.g. `v0.7.0-3-gabc1234`) when tags are available.
    """
    from . import __version__

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    commit = describe = None
    dirty: bool | None = None
    # Only trust git when this file sits in the equipoise checkout itself (src/equipoise/ layout).
    if (repo_root / ".git").exists() and (repo_root / "pyproject.toml").is_file():
        commit = _git(repo_root, "rev-parse", "HEAD")
        if commit is not None:
            status = _git(repo_root, "status", "--porcelain", "--untracked-files=no")
            dirty = bool(status) if status is not None else None
            describe = _git(repo_root, "describe", "--tags", "--always", "--dirty")
    return {
        "equipoise_version": str(__version__),
        "git_commit": commit,
        "git_dirty": dirty,
        "git_describe": describe,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
    }


def _reduction_description(disc: Any, cert: Any, blocks: Sequence[Any]) -> Dict[str, Any]:
    axis = disc.conserved_u1_axis
    max_degeneracy = max((int(b.degeneracy) for b in blocks), default=1)

    def values(name: str) -> List[Any]:
        return [b.quantum_numbers[name] for b in blocks if name in b.quantum_numbers]

    # Only what the blocks are labelled with: a detected symmetry that the solver does not use is not listed
    # (e.g. SU(2) of a spin-1 chain, whose blocks are S^z sectors, or any symmetry of an unreduced Hilbert space).
    labels: List[str] = []
    if values("total_spin_two_s"):
        labels.append("SU(2) total spin")
    elif values("two_sz"):
        ax_txt = "(" + ", ".join(f"{float(x):+.4f}" for x in axis) + ")" if axis is not None else "?"
        labels.append(f"U(1) spin rotation about n = {ax_txt}")
    if len(set(values("ambient"))) > 1:
        labels.append("Z_2 parities (products of sigma^z)")
    if any(len(k) > 0 for k in values("k_indices")):
        periods = " x ".join(str(int(p)) for p in disc.translation_periods)
        labels.append(f"lattice translations ({periods}, order {int(disc.translation_group_order)})")
    if len(set(values("little_group_irrep"))) > 1:
        labels.append(f"point / spin-space group (order {int(disc.point_or_spin_space_group_order)})")
    if max(values("k_pair_degeneracy"), default=1) > 1:
        labels.append("equal levels at k and -k")
    if max(values("sz_pair_degeneracy"), default=1) > 1 or (disc.hilbert_kind == "spin1" and max_degeneracy > 1):
        labels.append("equal levels at S^z and -S^z")
    return {
        "symmetries_used": labels,
        "continuous_spin_symmetry": str(disc.continuous_spin_symmetry),
        "conserved_u1_axis": [float(x) for x in axis] if axis is not None else None,
        "translation_periods": [int(p) for p in disc.translation_periods],
        "translation_group_order": int(disc.translation_group_order),
        "point_or_spin_space_group_order": int(disc.point_or_spin_space_group_order),
        "time_reversal_conserved": bool(disc.time_reversal_conserved),
        "kramers_sign": int(disc.kramers_sign),
        "representation_scope": str(cert.representation_scope),
        "hilbert_dim": int(cert.original_hilbert_dim),
        "num_blocks": int(cert.num_blocks),
        "largest_block_dim": int(cert.largest_block),
        "dimension_reduction_ratio": float(cert.dimension_reduction_ratio),
        "dimension_sum_verified": bool(cert.dimension_sum_verified),
        # > 1 means some blocks stand for several degenerate copies (spin multiplets, irrep rows,
        # symmetry-paired momenta or magnetization sectors) that are not diagonalized separately.
        "max_block_degeneracy_multiplicity": max_degeneracy,
        "fallback_notes": [str(x) for x in cert.fallback_notes],
    }


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, complex):
        return [float(value.real), float(value.imag)]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _block_table(blocks: Sequence[Any], max_blocks: int, max_matrix_dim: int) -> List[Dict[str, Any]]:
    """
    The Hamiltonian after the reduction, block by block: label, quantum numbers, dimension and how many
    degenerate copies the block stands for. Blocks of dimension `<= max_matrix_dim` also carry the
    matrix itself (`matrix_meV`, as `[real, imag]` pairs when complex) and its eigenvalues.
    """
    rows: List[Dict[str, Any]] = []
    for blk in list(blocks)[: int(max_blocks)]:
        row: Dict[str, Any] = {
            "label": str(blk.label),
            "quantum_numbers": _json_ready(blk.quantum_numbers),
            "dim": int(blk.dim),
            "degeneracy": int(blk.degeneracy),
        }
        if int(blk.dim) <= int(max_matrix_dim):
            h = np.asarray(blk.h_dense_meV)
            row["eigenvalues_meV"] = [float(x) for x in np.linalg.eigvalsh(h)]
            if np.iscomplexobj(h) and float(np.max(np.abs(h.imag))) > 0.0:
                row["matrix_meV"] = [[[float(z.real), float(z.imag)] for z in r] for r in h]
            else:
                row["matrix_meV"] = [[float(np.real(z)) for z in r] for r in h]
        rows.append(row)
    return rows


def symmetry_reduction_audit(
    model_or_spec: Any,
    *,
    temperatures_K: Sequence[float] = (8.0, 25.0),
    compare_against_unreduced: bool = True,
    max_unreduced_hilbert_dim: int = 4096,
    max_listed_blocks: int = 64,
    max_block_matrix_dim: int = 3,
    **verify_kwargs: Any,
) -> Dict[str, Any]:
    """
    JSON-ready audit of the symmetry reduction applied to `model_or_spec`.

    Always reports which reduction is used (`reduction`) and what the Hamiltonian looks like after it
    (`blocks`: label, quantum numbers, dimension and degeneracy of each block, with the matrix itself
    for blocks of dimension `<= max_block_matrix_dim`). When `compare_against_unreduced=True` and
    the full Hilbert space fits (`dim <= max_unreduced_hilbert_dim`), also runs
    `verify_symmetry_reduction_against_unreduced` on this exact model and reports the residuals
    (`comparison`); otherwise `comparison["performed"]` is `False` with the reason, and no numerical
    agreement is claimed. Extra keyword arguments go to the verifier (e.g. `check_dynamics=False`,
    `max_dynamics_reference_GiB=...`).
    """
    from .symmetry import SymmetryReducedSolver, verify_symmetry_reduction_against_unreduced

    temps = [float(t) for t in temperatures_K]
    solver = SymmetryReducedSolver(model_or_spec)
    disc = solver.discovery
    cert = solver.certificate
    reduction = _reduction_description(disc, cert, solver.thermo_decomposition.blocks)
    dim = int(cert.original_hilbert_dim)

    comparison: Dict[str, Any]
    if not compare_against_unreduced:
        comparison = {"performed": False, "reason": "compare_against_unreduced=False"}
    elif dim > int(max_unreduced_hilbert_dim):
        comparison = {
            "performed": False,
            "reason": f"full Hilbert space dim = {dim} exceeds max_unreduced_hilbert_dim = {int(max_unreduced_hilbert_dim)}",
        }
    else:
        ver = verify_symmetry_reduction_against_unreduced(model_or_spec, temperatures_K=temps, **verify_kwargs)
        dyn = ver["dynamics_comparison"]
        comparison = {
            "performed": True,
            "reference": "unreduced full-Hilbert-space exact diagonalization of the same model and size",
            "temperatures_K": temps,
            "spectral_residual_meV": float(ver["spectral_residual_meV"]),
            "internal_energy_residual_meV": float(ver["internal_energy_residual_meV"]),
            "free_energy_residual_meV": float(ver["free_energy_residual_meV"]),
            "specific_heat_residual_J_mol_K": float(ver["specific_heat_residual_J_mol_K"]),
            "kubo_chi_tensor_residual_emu_mol": float(ver["kubo_chi_tensor_residual_emu_mol"]),
            "dynamics_compared": dyn is not None,
            "dynamics_skipped_reason": ver.get("dynamics_skipped_reason"),
            "sqw_tensor_max_abs_diff": float(dyn["sqw_tensor_max_abs_diff"]) if dyn is not None else None,
            "nmr_inv_t1_max_rel_diff": (
                float(dyn["nmr_inv_t1_max_rel_diff_same_broadening"]) if dyn is not None else None
            ),
            "all_exact_within_rounding": bool(ver["all_exact_within_rounding"]),
        }

    if comparison["performed"]:
        compared = "spectrum, thermodynamics, chi tensor" + (
            ", S(q, omega), 1/T1" if comparison["dynamics_compared"] else " (dynamics not compared)"
        )
        scope = (
            f"Reduced and unreduced solvers were compared for this model at N = {int(disc.num_sites)} "
            f"(dim = {dim}): {compared}. The residuals above apply to this model and size only."
        )
    else:
        scope = (
            f"No unreduced reference was run for this model at N = {int(disc.num_sites)} (dim = {dim}); "
            "no numerical agreement with an unreduced calculation is claimed here."
        )

    return {
        "model_family": str(disc.model_family),
        "num_sites": int(disc.num_sites),
        "reduction": reduction,
        "blocks": _block_table(solver.thermo_decomposition.blocks, max_listed_blocks, max_block_matrix_dim),
        "blocks_truncated": len(solver.thermo_decomposition.blocks) > int(max_listed_blocks),
        "comparison": comparison,
        "scope_statement": scope,
        "software": software_provenance(),
    }
