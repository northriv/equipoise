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

The same question with each quantity described once, and the answer as readable monomials (`allowed_couplings`)::

    ops = [SymmetryOperation(r, swaps_sublattices=bool(np.linalg.det(r) < 0)) for r in point_group_operations("C2h")]
    E = CoupledQuantity("E")                                     # polar, time-even, uniform
    M = CoupledQuantity("M", kind="axial", time_odd=True)        # also a magnetic field H
    N = CoupledQuantity("N", kind="axial", time_odd=True, staggered=True)
    res = allowed_couplings(ops, [E, M, N], axis_labels=("a", "b", "c*"))
    res.dimension, res.allowed_monomials, res.invariants, res.sign_table
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .elasticity import point_group_operations

__all__ = [
    "tensor_representation",
    "property_tensor_projector",
    "project_property_tensor",
    "invariant_tensor_basis",
    "SymmetryOperation",
    "CoupledQuantity",
    "AllowedCouplings",
    "allowed_couplings",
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
    if not np.all(np.isfinite(chars)) or not np.allclose(np.abs(chars), 1.0, atol=1.0e-8):
        raise ValueError("characters of a 1D representation must be finite with unit modulus |chi(g)| == 1")
    eye3 = np.eye(3, dtype=np.float64)
    has_ident_plus_one = any(
        np.allclose(r, eye3, atol=1.0e-7) and abs(float(c) - 1.0) <= 1.0e-7
        for r, c in zip(ops, chars)
    )
    if not has_ident_plus_one:
        raise ValueError("operations must contain the identity matrix I_3 with character chi(I) == 1")
    stack = np.stack([np.asarray(r, dtype=np.float64) for r in ops])
    for i in range(len(ops)):
        # same[j, k] is True wherever g_i @ g_j matches g_k
        same = np.max(np.abs((stack[i] @ stack)[:, None] - stack[None]), axis=(-2, -1)) <= 1.0e-5
        if not np.all(np.any(same, axis=1)):
            raise ValueError("operations are not closed under matrix multiplication (not a group)")
        if not np.all(np.any(same & (np.abs(chars[i] * chars[:, None] - chars[None, :]) <= 1.0e-6), axis=1)):
            raise ValueError("characters do not satisfy chi(g h) == chi(g) chi(h) (not a 1D representation)")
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


# ----------------------------------------------------------------------------------------------------------------------
# Readable symmetry-allowed couplings between named quantities (E, M, H, N, strain, ...)
# ----------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SymmetryOperation:
    """One element of a (magnetic) point group acting on the coupled quantities.

    `rotation`: orthogonal `3 x 3` matrix in the frame of the quantities. `swaps_sublattices`: the operation exchanges
    the two sublattices of a staggered order parameter (its sign flips). `time_reversal`: a primed (antiunitary)
    element, which flips every time-odd quantity.
    """

    rotation: np.ndarray
    swaps_sublattices: bool = False
    time_reversal: bool = False
    label: str = ""


@dataclass(frozen=True)
class CoupledQuantity:
    """A quantity entering a coupling, with how it transforms.

    `kind`: `"polar"` (`E`, `P`, a displacement) or `"axial"` (`M`, `H`, an antiferromagnetic vector `N`); `rank` 1 for
    a vector, 2 for a second-rank tensor such as a strain (both indices of the same `kind`; `symmetric` imposes
    `T_ij = T_ji`). `time_odd`: odd under time reversal (`M`, `H`, `N`). `staggered`: changes sign under operations that
    swap the sublattices (`N = (S_A - S_B)/2`; `M`, `H`, `E` are uniform).
    """

    name: str
    kind: str = "polar"
    time_odd: bool = False
    staggered: bool = False
    rank: int = 1
    symmetric: bool = True


@dataclass(frozen=True)
class AllowedCouplings:
    """Result of `allowed_couplings`.

    `dimension`: number of independent invariant couplings. `invariants`: a basis of them written as polynomials in
    the components (reduced row-echelon form, leading coefficient 1). `allowed_monomials`: every product of components
    that appears in some invariant. `basis`: orthonormal invariant tensors over the full index space (shape
    `(dimension, 3, ..., 3)`). `sign_table[component][k]`: `+1` / `-1` if operation `k` maps that component onto itself
    up to sign, `None` if it mixes components. `operation_labels`: the labels used in the table.
    """

    dimension: int
    invariants: Tuple[str, ...]
    allowed_monomials: Tuple[str, ...]
    basis: np.ndarray
    sign_table: Dict[str, Tuple[Optional[int], ...]]
    operation_labels: Tuple[str, ...]


def _as_operation(op: Union[SymmetryOperation, np.ndarray, Sequence], k: int) -> SymmetryOperation:
    if isinstance(op, SymmetryOperation):
        r = np.asarray(op.rotation, dtype=np.float64).reshape(3, 3)
        return SymmetryOperation(r, bool(op.swaps_sublattices), bool(op.time_reversal), op.label or f"g{k}")
    if isinstance(op, tuple):
        r = np.asarray(op[0], dtype=np.float64).reshape(3, 3)
        swaps = bool(op[1]) if len(op) > 1 else False
        trev = bool(op[2]) if len(op) > 2 else False
        return SymmetryOperation(r, swaps, trev, str(op[3]) if len(op) > 3 else f"g{k}")
    return SymmetryOperation(np.asarray(op, dtype=np.float64).reshape(3, 3), False, False, f"g{k}")


def _quantity_kinds(q: CoupledQuantity) -> Tuple[str, ...]:
    if int(q.rank) not in (1, 2):
        raise ValueError(f"{q.name}: rank must be 1 or 2")
    return _normalize_kinds([q.kind] * int(q.rank))


def _quantity_sign(q: CoupledQuantity, op: SymmetryOperation) -> float:
    s = 1.0
    if q.time_odd and op.time_reversal:
        s = -s
    if q.staggered and op.swaps_sublattices:
        s = -s
    return s


def _rref(mat: np.ndarray, tol: float) -> np.ndarray:
    a = np.array(mat, dtype=np.float64)
    rows, cols = a.shape
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = r + int(np.argmax(np.abs(a[r:, c])))
        if abs(a[piv, c]) <= tol:
            continue
        a[[r, piv]] = a[[piv, r]]
        a[r] /= a[r, c]
        for i in range(rows):
            if i != r:
                a[i] -= a[i, c] * a[r]
        r += 1
    a = a[:r]
    a[np.abs(a) <= tol] = 0.0
    return a


def _coef(c: float) -> str:
    v = float(np.round(c, 6))
    if abs(v - round(v)) < 1.0e-9:
        return str(int(round(v)))
    return f"{v:.4g}"


def allowed_couplings(
    operations: Sequence[Union[SymmetryOperation, np.ndarray, Tuple]],
    quantities: Sequence[CoupledQuantity],
    *,
    axis_labels: Sequence[str] = ("x", "y", "z"),
    symmetrize_repeated: bool = True,
    tol: float = 1.0e-8,
) -> AllowedCouplings:
    r"""
    Symmetry-allowed couplings `sum c_{ij...} Q1_i Q2_j ...` between the named quantities, as readable monomials.

    Each quantity is described once (`CoupledQuantity`: polar or axial, rank, time parity, uniform or staggered), and
    each operation once (`SymmetryOperation`: rotation, whether it swaps sublattices, whether it is primed). The
    character of the product under an operation is the product of `(-1)` for every time-odd quantity under a primed
    element and every staggered quantity under a sublattice swap; the invariant subspace is then that of
    `property_tensor_projector` (the operations must form a group). A plain matrix in `operations` means an unprimed
    operation that does not swap sublattices; a tuple `(R, swaps, time_reversal[, label])` is also accepted.

    With `symmetrize_repeated`, a quantity listed twice (same `name`, rank 1) is symmetric in its two indices, so a
    dielectric response `E_i E_j` or a biquadratic `E_i E_j M_k M_l` counts `E_a E_b` and `E_b E_a` once.
    """
    ops = [_as_operation(op, k) for k, op in enumerate(operations)]
    if not ops:
        raise ValueError("operations must not be empty")
    qs = list(quantities)
    if not qs:
        raise ValueError("quantities must not be empty")
    labels = [str(a) for a in axis_labels]
    if len(labels) != 3:
        raise ValueError("axis_labels needs three names")
    kinds: List[str] = []
    spans: List[Tuple[int, int]] = []
    for q in qs:
        kq = _quantity_kinds(q)
        spans.append((len(kinds), len(kinds) + len(kq)))
        kinds.extend(kq)
    pairs: List[Tuple[int, int]] = []
    for q, (i0, i1) in zip(qs, spans):
        if q.rank == 2 and q.symmetric:
            pairs.append((i0, i0 + 1))
    groups: List[List[int]] = []       # index positions that are interchangeable in the readable form
    if symmetrize_repeated:
        seen: Dict[str, List[int]] = {}
        for q, (i0, _) in zip(qs, spans):
            if q.rank == 1:
                seen.setdefault(q.name, []).append(i0)
        for name, pos in seen.items():
            if len(pos) > 1:
                groups.append(pos)
                pairs.extend((pos[0], p) for p in pos[1:])
    for q, (i0, _) in zip(qs, spans):
        if q.rank == 2 and q.symmetric:
            groups.append([i0, i0 + 1])
    chars = [float(np.prod([_quantity_sign(q, op) for q in qs])) for op in ops]
    rots = [op.rotation for op in ops]
    basis_list = invariant_tensor_basis(rots, kinds, characters=chars, symmetric_index_pairs=pairs, tol=tol)
    rank = len(kinds)
    dim_full = 3 ** rank
    basis = np.array([b.reshape(-1) for b in basis_list]).reshape((len(basis_list),) + (3,) * rank) if basis_list \
        else np.zeros((0,) + (3,) * rank)

    # canonical monomials: sort the components inside each interchangeable group
    def canon(idx: Tuple[int, ...]) -> Tuple[int, ...]:
        lst = list(idx)
        for g in groups:
            vals = sorted(lst[p] for p in g)
            for p, v in zip(g, vals):
                lst[p] = v
        return tuple(lst)

    keys: List[Tuple[int, ...]] = []
    key_pos: Dict[Tuple[int, ...], int] = {}
    rows: List[np.ndarray] = []
    for flat in range(dim_full):
        idx = tuple(int(v) for v in np.unravel_index(flat, (3,) * rank))
        ck = canon(idx)
        if ck not in key_pos:
            key_pos[ck] = len(keys)
            keys.append(ck)
            rows.append(np.zeros(dim_full))
        rows[key_pos[ck]][flat] = 1.0
    cmat = np.array(rows)

    def monomial(ck: Tuple[int, ...]) -> str:
        parts = []
        for q, (i0, i1) in zip(qs, spans):
            parts.append(f"{q.name}_" + "".join(labels[ck[p]] for p in range(i0, i1)))
        return " ".join(parts)

    if basis_list:
        canon_basis = np.array([cmat @ b.reshape(-1) for b in basis_list])
        red = _rref(canon_basis, tol)
        invariants = []
        for row in red:
            terms = []
            for j in np.nonzero(row)[0]:
                c = float(row[j])
                mag = _coef(abs(c))
                term = monomial(keys[j]) if mag == "1" else f"{mag} {monomial(keys[j])}"
                terms.append(("- " if c < 0 else "+ ") + term)
            s_inv = " ".join(terms)
            invariants.append(s_inv[2:] if s_inv.startswith("+ ") else "-" + s_inv[1:])
        used = np.nonzero(np.max(np.abs(canon_basis), axis=0) > tol)[0]
        monomials = tuple(monomial(keys[j]) for j in used)
    else:
        invariants, monomials = [], tuple()

    sign_table: Dict[str, Tuple[Optional[int], ...]] = {}
    for q in qs:
        kq = _quantity_kinds(q)
        comps = list(np.ndindex(*([3] * len(kq))))
        reps = [_quantity_sign(q, op) * tensor_representation(op.rotation, kq) for op in ops]
        is_sym2 = len(kq) == 2 and bool(q.symmetric)
        for ci, comp in enumerate(comps):
            if is_sym2 and comp[0] > comp[1]:
                continue
            name = f"{q.name}_" + "".join(labels[c] for c in comp)
            if name in sign_table:
                continue
            row: List[Optional[int]] = []
            if is_sym2 and comp[0] != comp[1]:
                ci_swap = 3 * comp[1] + comp[0]
                u_sym = np.zeros(9, dtype=np.float64)
                u_sym[ci] = float(np.sqrt(0.5))
                u_sym[ci_swap] = float(np.sqrt(0.5))
                for rep in reps:
                    img = rep @ u_sym
                    proj = float(np.dot(u_sym, img))
                    if abs(abs(proj) - 1.0) < tol and float(np.linalg.norm(img - np.sign(proj) * u_sym)) < tol:
                        row.append(int(np.sign(proj)))
                    else:
                        row.append(None)
            else:
                for rep in reps:
                    col = rep[:, ci]
                    others = np.delete(col, ci)
                    row.append(
                        int(np.sign(col[ci]))
                        if abs(abs(col[ci]) - 1.0) < tol and np.all(np.abs(others) < tol)
                        else None
                    )
            sign_table[name] = tuple(row)
    return AllowedCouplings(
        dimension=len(basis_list),
        invariants=tuple(invariants),
        allowed_monomials=monomials,
        basis=basis,
        sign_table=sign_table,
        operation_labels=tuple(op.label for op in ops),
    )
