# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Newman superposition model of a crystal field on a `J` multiplet, and its Stark operators from ionic displacements.

Superposition model in operator form: each ligand `L` at `r_L` from the ion adds an axially symmetric term along its
bond,

    `H_CEF = sum_L sum_{k=2,4,6} A_k (R_0 / |r_L|)^{t_k} O_k^0(n_L . J)`,

with `O_k^0(n . J)` the axial Stevens operator with `J_z` replaced by `n . J` (Hutchings normalization), intrinsic
parameters `A_k` [meV] at the reference distance `R_0` and power-law exponents `t_k`. The `A_k` enter linearly, so
`fit_superposition_cef` finds them by least squares against a target crystal-field Hamiltonian (for example one fitted
to spectroscopy or computed ab initio). The target's orientation relative to the real ligand arrangement can be
chosen among rotations about an axis (for instance the rotations that keep the site symmetry).

Stark operators: a static field `E` moves the ions (`u_k = (du_k/dE) E`, e.g. `dfpt.field_induced_displacements`),
the bond vectors change by `u_L - u_ion`, and `D_alpha = dH_CEF / dE_alpha` follows by central differences. The
static polarizability per ion is then the Kubo susceptibility of the `D_alpha`
(`single_ion.static_operator_susceptibility`). This is the ionic (displacement) part only; the electronic
clamped-ion Stark coupling is not included.

Units: positions in Angstrom, energies in meV, fields in whatever unit the displacements are given per (MV/m with
`dfpt.field_induced_displacements`). `J` operators are `spin_matrices(J)` (`Sx, Sy, Sz` along the Cartesian axes of the
positions). Pure NumPy.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .single_ion import spin_matrices, stevens_operators

__all__ = [
    "DEFAULT_SUPERPOSITION_EXPONENTS",
    "SuperpositionCEFFit",
    "axial_stevens_operator",
    "fit_superposition_cef",
    "ligand_shell",
    "rotation_unitary",
    "stark_operators_from_displacements",
    "stevens_coefficients",
    "superposition_cef_hamiltonian",
]

# Common choice for rare-earth halides and oxides (t_2 ~ 7, t_4 ~ t_6 ~ 10); an input, not a law.
DEFAULT_SUPERPOSITION_EXPONENTS: Dict[int, float] = {2: 7.0, 4: 10.0, 6: 10.0}
_RANKS = (2, 4, 6)


def _j_ops(J: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sm = spin_matrices(float(J))
    return sm["Sx"], sm["Sy"], sm["Sz"]


def _traceless(m: np.ndarray) -> np.ndarray:
    return m - np.trace(m) / m.shape[0] * np.eye(m.shape[0])


def axial_stevens_operator(J: float, k: int, direction: Sequence[float]) -> np.ndarray:
    """`O_k^0` (Hutchings) with `J_z` replaced by `n . J` for the unit vector along `direction`; `k = 2, 4, 6`."""
    n = np.asarray(direction, dtype=np.float64).reshape(3)
    nrm = float(np.linalg.norm(n))
    if nrm == 0.0:
        raise ValueError("direction must be nonzero")
    n = n / nrm
    jx, jy, jz = _j_ops(J)
    jn = n[0] * jx + n[1] * jy + n[2] * jz
    x = float(J) * (float(J) + 1.0)
    eye = np.eye(jn.shape[0])
    j2 = jn @ jn
    if k == 2:
        return 3.0 * j2 - x * eye
    j4 = j2 @ j2
    if k == 4:
        return 35.0 * j4 - (30.0 * x - 25.0) * j2 + (3.0 * x * x - 6.0 * x) * eye
    if k == 6:
        return (231.0 * j4 @ j2 - 105.0 * (3.0 * x - 7.0) * j4 + (105.0 * x * x - 525.0 * x + 294.0) * j2
                + (-5.0 * x ** 3 + 40.0 * x * x - 60.0 * x) * eye)
    raise ValueError(f"rank {k} not supported (use 2, 4 or 6)")


def rotation_unitary(J: float, axis: Sequence[float], angle_deg: float) -> np.ndarray:
    """`U = exp(-i angle n . J)` on the `J` multiplet: `U H U^dagger` is `H` rotated by `angle` about `axis`."""
    n = np.asarray(axis, dtype=np.float64).reshape(3)
    n = n / float(np.linalg.norm(n))
    jx, jy, jz = _j_ops(J)
    w, v = np.linalg.eigh(n[0] * jx + n[1] * jy + n[2] * jz)
    return v @ np.diag(np.exp(-1j * math.radians(float(angle_deg)) * w)) @ v.conj().T


def ligand_shell(
    positions_A: np.ndarray,
    lattice_A: np.ndarray,
    center_index: int,
    *,
    rcut_A: float,
    ligand_indices: Sequence[int] | None = None,
    labels: Sequence[str] | None = None,
    ligand_label: str | None = None,
) -> List[Tuple[int, np.ndarray]]:
    """
    `(atom index, vector from the center ion [A])` for every ligand within `rcut_A`, periodic images included
    (`lattice_A` rows are the primitive vectors). Ligands are `ligand_indices`, or the atoms labelled `ligand_label`,
    or all atoms but the center.
    """
    pos = np.asarray(positions_A, dtype=np.float64).reshape(-1, 3)
    lat = np.asarray(lattice_A, dtype=np.float64).reshape(3, 3)
    c = int(center_index)
    if ligand_indices is not None:
        cand = [int(i) for i in ligand_indices]
    elif ligand_label is not None:
        if labels is None:
            raise ValueError("ligand_label needs labels")
        cand = [i for i, lab in enumerate(labels) if lab == ligand_label]
    else:
        cand = [i for i in range(pos.shape[0]) if i != c]
    # Images needed to cover rcut: wrap relative vectors into [-0.5, 0.5) fractional cell first
    inv_lat = np.linalg.inv(lat)
    rec = inv_lat.T
    reach = [int(math.ceil(float(rcut_A) * float(np.linalg.norm(rec[i])))) + 1 for i in range(3)]
    out = []
    for i in cand:
        df0 = (pos[i] - pos[c]) @ inv_lat
        base = (df0 - np.round(df0)) @ lat
        for n in np.ndindex(*(2 * r + 1 for r in reach)):
            shift = (np.array(n) - np.array(reach)) @ lat
            r = base + shift
            d = float(np.linalg.norm(r))
            if 1.0e-8 < d < float(rcut_A):
                out.append((i, r))
    out.sort(key=lambda e: (float(np.linalg.norm(e[1])), e[0]))
    return out


def superposition_cef_hamiltonian(
    J: float,
    ligand_vectors: Sequence[Sequence[float]],
    intrinsic_meV: Mapping[int, float],
    *,
    r0_A: float,
    exponents: Mapping[int, float] = DEFAULT_SUPERPOSITION_EXPONENTS,
) -> np.ndarray:
    """`sum_L sum_k A_k (R_0/|r_L|)^{t_k} O_k^0(n_L . J)` [meV] on the `J` multiplet."""
    dim = int(round(2.0 * float(J) + 1.0))
    h = np.zeros((dim, dim), dtype=np.complex128)
    for r in ligand_vectors:
        r = np.asarray(r, dtype=np.float64).reshape(3)
        dist = float(np.linalg.norm(r))
        for k in _RANKS:
            a_k = float(intrinsic_meV.get(k, 0.0))
            if a_k != 0.0:
                h += a_k * (float(r0_A) / dist) ** float(exponents[k]) * axial_stevens_operator(J, k, r)
    return h


def stevens_coefficients(hamiltonian_meV: np.ndarray, J: float) -> Dict[str, float]:
    """
    `B_kq` [meV] with `H = sum B_kq O_k^q + const` in the basis of `single_ion.stevens_operators` (complete for
    `k = 2, 4, 6`; mind its `q = 3` normalization). Least squares on the traceless parts; a Hamiltonian with odd-rank
    or rank > 6 content leaves a residual.
    """
    ops = {k: v for k, v in stevens_operators(float(J)).items() if not k.endswith("cubic")}
    keys = list(ops)
    mat = np.array([_traceless(ops[k]).reshape(-1) for k in keys]).T
    coef, *_ = np.linalg.lstsq(mat, _traceless(np.asarray(hamiltonian_meV, dtype=np.complex128)).reshape(-1), rcond=None)
    return {k.replace("O", "B", 1): float(np.real(v)) for k, v in zip(keys, coef)}


@dataclass
class SuperpositionCEFFit:
    J: float
    intrinsic_meV: Dict[int, float]            # A_k at r0_A
    exponents: Dict[int, float]                # t_k
    r0_A: float
    rotation_axis: np.ndarray                  # axis of the candidate orientations of the target
    rotation_deg: float                        # the orientation the fit chose
    relative_residual: float                   # |traceless(target_rotated - fit)| / |traceless(target_rotated)|
    residual_by_rotation: Dict[float, float]
    levels_target_meV: np.ndarray
    levels_fit_meV: np.ndarray
    h_target_rotated: np.ndarray               # U h_target U^dagger in the orientation of the ligand arrangement
    h_fit: np.ndarray
    stevens_fit_meV: Dict[str, float]

    def hamiltonian(self, ligand_vectors: Sequence[Sequence[float]]) -> np.ndarray:
        """The fitted superposition model for another ligand arrangement (e.g. displaced ligands)."""
        return superposition_cef_hamiltonian(self.J, ligand_vectors, self.intrinsic_meV, r0_A=self.r0_A,
                                             exponents=self.exponents)


def fit_superposition_cef(
    h_target_meV: np.ndarray,
    ligand_vectors: Sequence[Sequence[float]],
    J: float,
    *,
    exponents: Mapping[int, float] = DEFAULT_SUPERPOSITION_EXPONENTS,
    r0_A: float | None = None,
    rotation_axis: Sequence[float] = (0.0, 0.0, 1.0),
    rotation_angles_deg: Sequence[float] = (0.0,),
) -> SuperpositionCEFFit:
    """
    Least-squares intrinsic parameters `A_k` that reproduce `h_target_meV` for the given ligands. Each candidate
    orientation `U(angle) h_target U^dagger` (rotations about `rotation_axis`) is fitted and the best one kept: a target
    known only up to such a rotation (e.g. Stevens parameters in a frame whose in-plane axis is ambiguous) is then
    placed consistently with the real geometry. `r0_A` defaults to the mean ligand distance.
    """
    h_t = np.asarray(h_target_meV, dtype=np.complex128)
    dim = int(round(2.0 * float(J) + 1.0))
    if h_t.shape != (dim, dim):
        raise ValueError(f"h_target_meV has shape {h_t.shape}, expected {(dim, dim)} for J = {J}")
    ligs = [np.asarray(r, dtype=np.float64).reshape(3) for r in ligand_vectors]
    if not ligs:
        raise ValueError("ligand_vectors must not be empty")
    t = {int(k): float(exponents[k]) for k in _RANKS}
    r0 = float(np.mean([np.linalg.norm(r) for r in ligs])) if r0_A is None else float(r0_A)
    basis = {k: superposition_cef_hamiltonian(J, ligs, {k: 1.0}, r0_A=r0, exponents=t) for k in _RANKS}
    mat = np.array([_traceless(basis[k]).reshape(-1) for k in _RANKS]).T
    norms = np.linalg.norm(mat, axis=0)
    scale = np.array([np.linalg.norm(superposition_cef_hamiltonian(J, ligs[:1], {k: 1.0}, r0_A=r0, exponents=t)) for k in _RANKS])
    blind = norms <= 1.0e-9 * np.maximum(scale, 1.0e-300)  # rank cancelled by the symmetry of the site: A_k is not determined
    if np.any(blind):
        warnings.warn(
            "The CEF of this coordination does not depend on A_k for k = "
            + ", ".join(str(k) for k, b in zip(_RANKS, blind) if b)
            + ": returned as NaN; displaced ligands need a value from elsewhere.",
            stacklevel=2,
        )
    axis = np.asarray(rotation_axis, dtype=np.float64).reshape(3)
    best = None
    res_by: Dict[float, float] = {}
    for ang in rotation_angles_deg:
        u = rotation_unitary(J, axis, float(ang))
        h = u @ h_t @ u.conj().T
        coef, *_ = np.linalg.lstsq(mat, _traceless(h).reshape(-1), rcond=None)
        coef = np.where(blind, float("nan"), np.real(coef))
        fit = sum((coef[i] * basis[k] for i, k in enumerate(_RANKS) if not blind[i]), np.zeros((dim, dim), dtype=np.complex128))
        res = float(np.linalg.norm(_traceless(h) - _traceless(fit)) / max(1.0e-300, float(np.linalg.norm(_traceless(h)))))
        res_by[float(ang)] = res
        if best is None or res < best[1] - 1.0e-9:
            best = (float(ang), res, coef, h, fit)
    assert best is not None
    ang, res, coef, h_rot, fit = best
    lt = np.linalg.eigvalsh(h_t)
    lf = np.linalg.eigvalsh(fit)
    return SuperpositionCEFFit(
        J=float(J), intrinsic_meV={k: float(coef[i]) for i, k in enumerate(_RANKS)}, exponents=t, r0_A=r0,
        rotation_axis=axis / float(np.linalg.norm(axis)), rotation_deg=ang, relative_residual=res,
        residual_by_rotation=res_by, levels_target_meV=lt - lt[0], levels_fit_meV=lf - lf[0], h_target_rotated=h_rot,
        h_fit=fit, stevens_fit_meV=stevens_coefficients(fit, J),
    )


def stark_operators_from_displacements(
    fit: SuperpositionCEFFit,
    ligands: Sequence[Tuple[int, Sequence[float]]],
    displacements_per_field: np.ndarray,
    center_index: int,
    *,
    step: float | None = None,
) -> np.ndarray:
    """
    `D_alpha = dH_CEF / dE_alpha` (shape `(3, dim, dim)`, traceless Hermitian), by central differences of the fitted
    superposition model with the bond vectors moved by `(u_L - u_center) E`. `ligands` are `(atom index, vector)`
    pairs (as from `ligand_shell`) and `displacements_per_field[k, :, alpha]` the displacement of atom `k` per unit
    field along `alpha` (as from `dfpt.field_induced_displacements`, Angstrom per MV/m). `step` is the finite field
    step; the default moves the bonds by `1e-4 * r0_A`, whatever the unit of the field.
    """
    u = np.asarray(displacements_per_field, dtype=np.float64)
    if u.ndim != 3 or u.shape[1:] != (3, 3):
        raise ValueError(f"displacements_per_field must have shape (n_atoms, 3, 3), got {u.shape}")
    c = int(center_index)
    if step is None:
        du_max = max((float(np.max(np.abs(u[int(k)] - u[c]))) for k, _ in ligands), default=0.0)
        h_step = min(1.0, 1.0e-4 * float(fit.r0_A) / du_max) if du_max > 0.0 else 1.0
    else:
        h_step = float(step)
        if h_step <= 0.0:
            raise ValueError("step must be positive")
    out = []
    for al in range(3):
        plus = [np.asarray(r, dtype=np.float64) + (u[k, :, al] - u[c, :, al]) * h_step for k, r in ligands]
        minus = [np.asarray(r, dtype=np.float64) - (u[k, :, al] - u[c, :, al]) * h_step for k, r in ligands]
        dh = (fit.hamiltonian(plus) - fit.hamiltonian(minus)) / (2.0 * h_step)
        out.append(_traceless(0.5 * (dh + dh.conj().T)))
    return np.array(out)
