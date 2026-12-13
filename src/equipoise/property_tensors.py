# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Symmetry-allowed forms of Cartesian property tensors (Neumann's principle).

A rank-`n` tensor `T_{i_1 ... i_n}` that links physical quantities (polarization, fields, magnetization, strain, an
antiferromagnetic order parameter, ...) must be invariant under the symmetry group of the medium or site. Each index
transforms as a **polar** vector (`v -> R v`) or an **axial** vector (`v -> det(R) R v`), and each group element may
carry an extra one-dimensional character `chi(g) = +-1`, for example

* the sublattice parity of a staggered order parameter (`-1` when `g` swaps the two sublattices),
* time reversal in a magnetic point group (`-1` for primed elements, once per time-odd quantity in the product),
* any other one-dimensional representation the coupled quantities transform in.

The projector onto the invariant subspace is `P = |G|^{-1} sum_g chi(g) D(g)` with
`D(g) = D_1(g) (x) ... (x) D_n(g)`; `project_property_tensor` applies it and `invariant_tensor_basis` returns an
orthonormal basis of its range (the independent coefficients). Index pairs that are symmetric by construction (a
dielectric tensor, a strain, a product `M_mu M_nu`) are imposed with `symmetric_index_pairs`.

Operations are `3 x 3` orthogonal matrices in the frame of the tensor; `elasticity.point_group_operations` gives the
crystallographic point groups in their standard frames, or the name of one of those groups can be passed directly.
Pure NumPy.

Example (trilinear magnetoelectric coupling `P_i = lambda_{ijk} M_j N_k` of a two-sublattice antiferromagnet whose
site group is `C_2`, with inversion swapping the sublattices)::

    ops = point_group_operations("C2h")
    chars = [-1.0 if np.linalg.det(r) < 0 else 1.0 for r in ops]   # inversion and the mirror swap A <-> B
    basis = invariant_tensor_basis(ops, ("polar", "axial", "axial"), characters=chars)
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .elasticity import point_group_operations

__all__ = [
    "tensor_representation",
    "property_tensor_projector",
    "project_property_tensor",
    "invariant_tensor_basis",
]

_KINDS = {"polar": "polar", "p": "polar", "vector": "polar", "axial": "axial", "a": "axial", "pseudovector": "axial"}


def _normalize_kinds(kinds: Sequence[str]) -> Tuple[str, ...]:
    out = []
    for k in kinds:
        key = _KINDS.get(str(k).lower())
        if key is None:
            raise ValueError(f"Unknown index kind {k!r}; use 'polar' or 'axial'.")
        out.append(key)
    if not out:
        raise ValueError("kinds must name at least one index")
    return tuple(out)


def _resolve_operations(operations: Sequence[np.ndarray] | str) -> List[np.ndarray]:
    if isinstance(operations, str):
        return point_group_operations(operations)
    ops = [np.asarray(r, dtype=np.float64).reshape(3, 3) for r in operations]
    if not ops:
        raise ValueError("operations must not be empty")
    for r in ops:
        if not np.allclose(r @ r.T, np.eye(3), atol=1.0e-8):
            raise ValueError("every operation must be an orthogonal 3 x 3 matrix")
    return ops


def tensor_representation(rotation: np.ndarray, kinds: Sequence[str]) -> np.ndarray:
    """`D(g) = D_1 (x) ... (x) D_n` acting on the flattened (C-order) tensor; `D_i = R` (polar) or `det(R) R` (axial)."""
    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    det = float(np.sign(np.linalg.det(r)))
    rep = np.ones((1, 1))
    for k in _normalize_kinds(kinds):
        rep = np.kron(rep, r if k == "polar" else det * r)
    return rep


def _symmetrizer(rank: int, pairs: Sequence[Tuple[int, int]], kinds: Tuple[str, ...]) -> np.ndarray:
    dim = 3 ** rank
    ident = tuple(range(rank))
    gens: List[Tuple[int, ...]] = []
    for i, j in pairs:
        i, j = int(i), int(j)
        if not (0 <= i < rank and 0 <= j < rank) or i == j:
            raise ValueError(f"invalid symmetric index pair {(i, j)} for rank {rank}")
        if kinds[i] != kinds[j]:
            raise ValueError(f"symmetric indices {(i, j)} must be of the same kind")
        perm = list(ident)
        perm[i], perm[j] = perm[j], perm[i]
        gens.append(tuple(perm))
    seen = {ident}
    queue = [ident]
    while queue:
        cur = queue.pop()
        for g in gens:
            nxt = tuple(cur[g[k]] for k in range(rank))
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    grid = np.arange(dim, dtype=np.int64).reshape((3,) * rank)
    rows = np.arange(dim, dtype=np.int64)
    s = np.zeros((dim, dim), dtype=np.float64)
    for pi in seen:
        s[rows, np.transpose(grid, pi).reshape(-1)] += 1.0
    return s / float(len(seen))


def property_tensor_projector(
    operations: Sequence[np.ndarray] | str,
    kinds: Sequence[str],
    *,
    characters: Sequence[float] | None = None,
    symmetric_index_pairs: Sequence[Tuple[int, int]] = (),
) -> np.ndarray:
    """
    Projector `(3^n, 3^n)` onto the invariant tensors: `|G|^{-1} sum_g chi(g) D(g)` times the index symmetrizer.

    Raises `ValueError` if `characters` do not form a one-dimensional representation of the group (the average is
    then not a projector) or if the operations are not closed enough for that check to pass.
    """
    ops = _resolve_operations(operations)
    kk = _normalize_kinds(kinds)
    chars = np.ones(len(ops)) if characters is None else np.asarray(characters, dtype=np.float64).reshape(-1)
    if chars.size != len(ops):
        raise ValueError(f"characters has {chars.size} entries for {len(ops)} operations")
    dim = 3 ** len(kk)
    proj = np.zeros((dim, dim))
    for r, c in zip(ops, chars):
        proj += float(c) * tensor_representation(r, kk)
    proj /= float(len(ops))
    if not np.allclose(proj @ proj, proj, atol=1.0e-8):
        raise ValueError(
            "the group average is not a projector: the operations do not form a group or the characters are not a "
            "one-dimensional representation of it"
        )
    if symmetric_index_pairs:
        proj = proj @ _symmetrizer(len(kk), symmetric_index_pairs, kk)
        if not np.allclose(proj @ proj, proj, atol=1.0e-8):
            raise ValueError("the symmetrized group average is not a projector")
    return proj


def project_property_tensor(
    tensor: np.ndarray,
    operations: Sequence[np.ndarray] | str,
    kinds: Sequence[str],
    *,
    characters: Sequence[float] | None = None,
    symmetric_index_pairs: Sequence[Tuple[int, int]] = (),
) -> np.ndarray:
    """The symmetry-allowed part of `tensor` (shape `(3,) * n`): `P T`, with symmetric index pairs symmetrized first."""
    kk = _normalize_kinds(kinds)
    arr = np.asarray(tensor, dtype=np.float64)
    if arr.shape != (3,) * len(kk):
        raise ValueError(f"tensor shape {arr.shape} does not match {len(kk)} indices")
    proj = property_tensor_projector(operations, kk, characters=characters, symmetric_index_pairs=symmetric_index_pairs)
    return (proj @ arr.reshape(-1)).reshape(arr.shape)


def invariant_tensor_basis(
    operations: Sequence[np.ndarray] | str,
    kinds: Sequence[str],
    *,
    characters: Sequence[float] | None = None,
    symmetric_index_pairs: Sequence[Tuple[int, int]] = (),
    tol: float = 1.0e-8,
) -> List[np.ndarray]:
    """
    Orthonormal basis of the invariant tensors (each of shape `(3,) * n`); its length is the number of independent
    coefficients. Deterministic: Gram-Schmidt over the projector's columns in index order, each basis tensor with its
    first nonzero entry positive, so simple groups give tensors with few nonzero entries.
    """
    kk = _normalize_kinds(kinds)
    proj = property_tensor_projector(operations, kk, characters=characters, symmetric_index_pairs=symmetric_index_pairs)
    basis: List[np.ndarray] = []
    for col in range(proj.shape[1]):
        v = proj[:, col].copy()
        for b in basis:
            v -= float(b @ v) * b
        nrm = float(np.linalg.norm(v))
        if nrm > tol:
            v /= nrm
            k = int(np.argmax(np.abs(v) > 1.0e-9))
            if v[k] < 0.0:
                v = -v
            basis.append(v)
    return [b.reshape((3,) * len(kk)) for b in basis]
