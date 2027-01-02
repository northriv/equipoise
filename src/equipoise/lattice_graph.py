# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
lattice_graph.py — Zero-Overhead Arbitrary Crystal & Graph Generalization
=========================================================================

Decouples lattice geometry generation from Equipoise's high-performance C++20 / BLAS
solver kernels so **any arbitrary spin or correlated-fermion crystal / graph** runs at
identical machine speed to hard-coded lattice families:

1. **Reverse Cuthill–McKee (RCM) 1D MPS Bandwidth Minimization (`reverse_cuthill_mckee_order`)**:
   `O(|V| + |E|)` pseudo-peripheral BFS ordering minimizing 1D MPO/Jordan-Wigner bond span
   `\max_{(u,v)\in E} |\pi(u) - \pi(v)|` without altering eigenvalues or bulk observables.

2. **`CrystalSpinGraph` (`SpinModelSpec(family="custom_spin_lattice", ...)`)**:
   Arbitrary `3x3` bilinear exchange + DM + local/anisotropic Zeeman spin graph (direct finite
   bond list or 1D/2D/3D periodic Bravais unit-cell supercell builder `from_unit_cell`, plus
   presets `square_j1_j2`, `maple_leaf_2d`, `breathing_kagome_2d`, `breathing_pyrochlore_3d`).
   Automatically routes:
     - `U(1)_{S^z}`-conserving graphs directly into `FrustratedSpin2DModel.from_bonds` -> C++20
       `u1_sz_sector_lanczos` (up to `N = 36`, `dim <= 9.4 x 10^7`), `solve_magnetization_plateaus`,
       and `simulate_plateau_nmr_spectrum`;
     - General non-`U(1)` `3x3` Kitaev-Gamma-DM graphs into `PauliSumTable` -> `ED`, 20-coset
       `CAMPS`, `MPS`, `FTLM`, `Purification`, `METTS`, `Barthel` `3x3` `S(q, w; T)` & Moriya
       NMR `1/T_1(T)`, greedy-colored `ClassicalSpinLattice` MC, and Colpa `LinearSpinWaveModel`.

3. **`FermionGraphModel` (`SpinModelSpec(family="custom_fermion_lattice", ...)`)**:
   Arbitrary-graph / multi-orbital correlated fermion Hamiltonian supporting arbitrary hoppings
   `t_{ij,\sigma}`, site/orbital potentials `\varepsilon_{i,\sigma}`, on-site Hubbard `U_i`,
   non-local density `V_{ij} n_i n_j`, and inter-site / Hund spin exchange `J_{ij} S_i \cdot S_j`.
   Executes canonical `(N_\uparrow, N_\downarrow)` Kronecker Lanczos ED via L2-resident BLAS
   `DGEMM` (`H_\uparrow X + X H_\downarrow^T + D_{U,V} \odot X`) and compiles Jordan-Wigner
   `PauliSumTable`s for 12-coset `\mathbb{Z}_2^F` Fermionic `CAMPS`, 4-coset `U(1)_N` `CAMPS`,
   `MPS`, `GaussianOrbitalFrame`, and `SectorDecomposition` finite-`T` Matsubara `G(i\omega_n; T)`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import combinations, product
import math
import os
import time
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Sequence, Tuple

import numpy as np

from .camps import (
    CL2_PARITY_EVEN_FERMION_COSETS,
    CL2_U1_NUMBER_CONSERVING_COSETS,
    CliffordAugmentedMPS,
    PauliSumTable,
)
from .classical_mc import ClassicalSpinLattice, add_up_to
from .fermion import fermion_monomial_hermitian_pauli_terms
from .jkgamma import deduplicate_pauli_terms
from .plateaus import FrustratedSpin2DModel, SpinBond2D, moment_g_tensor
from .stm import scoped_solver_run
from .units import SpecificationNotes, coupling_unit, energy_to_mev, noted_g_tensors, positions_of_sites, single_g_tensor


def _get_graph_camps_cpp() -> Any | None:
    if os.environ.get("EQUIPOISE_PURE_PYTHON", "").strip() in ("1", "true", "TRUE", "yes"):
        return None
    try:
        import equipoise_cpp as _mod  # type: ignore[import-not-found]

        if hasattr(_mod, "GenericSpinGraphCampsCpp") and hasattr(_mod, "FermionGraphCampsCpp"):
            return _mod
    except Exception:
        return None
    return None


# ============================================================================
# 1. Reverse Cuthill-McKee (RCM) 1D Bandwidth Minimization
# ============================================================================


def graph_1d_bandwidth_stats(num_sites: int, edges: Sequence[Tuple[int, int]]) -> Dict[str, float]:
    """Computes max and mean 1D index span `|u - v|` across `edges`."""
    if not edges or num_sites <= 1:
        return {"max_span": 0.0, "mean_span": 0.0}
    spans = [abs(int(u) - int(v)) for u, v in edges if int(u) != int(v)]
    if not spans:
        return {"max_span": 0.0, "mean_span": 0.0}
    return {
        "max_span": float(max(spans)),
        "mean_span": float(sum(spans)) / float(len(spans)),
    }


def reverse_cuthill_mckee_order(
    num_sites: int,
    edges: Sequence[Tuple[int, int]],
    *,
    only_if_improved: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Computes a deterministic Reverse Cuthill-McKee (RCM) 1D vertex ordering in `O(|V| + |E|)`.

    Returns `(mps_to_orig, orig_to_mps, stats)` where:
      - `new_site = orig_to_mps[old_site]`
      - `old_site = mps_to_orig[new_site]`
    If `only_if_improved=True` and RCM does not improve `(max_span, mean_span)` over the input
    indexing, returns the identity permutation.
    """
    n = int(num_sites)
    if n <= 2 or not edges:
        ident = np.arange(n, dtype=np.int64)
        st = graph_1d_bandwidth_stats(n, edges)
        return ident, ident.copy(), {"max_span_before": st["max_span"], "max_span_after": st["max_span"], "reordered": 0.0}

    adj_sets: List[set[int]] = [set() for _ in range(n)]
    clean_edges: List[Tuple[int, int]] = []
    for u_raw, v_raw in edges:
        u, v = int(u_raw), int(v_raw)
        if 0 <= u < n and 0 <= v < n and u != v:
            adj_sets[u].add(v)
            adj_sets[v].add(u)
            clean_edges.append((u, v))

    before = graph_1d_bandwidth_stats(n, clean_edges)
    deg = [len(s) for s in adj_sets]
    adj = [sorted(s, key=lambda x: (deg[x], x)) for s in adj_sets]

    def _bfs_eccentricity(start: int, comp_mask: set[int]) -> Tuple[int, int]:
        dist = {start: 0}
        q: deque[int] = deque([start])
        last_node = start
        max_d = 0
        while q:
            cur = q.popleft()
            d_cur = dist[cur]
            if d_cur > max_d or (d_cur == max_d and deg[cur] < deg[last_node]):
                max_d = d_cur
                last_node = cur
            for nb in adj[cur]:
                if nb in comp_mask and nb not in dist:
                    dist[nb] = d_cur + 1
                    q.append(nb)
        return max_d, last_node

    visited = [False] * n
    cm_order: List[int] = []

    for seed in sorted(range(n), key=lambda x: (deg[x], x)):
        if visited[seed]:
            continue
        # Collect connected component
        comp: List[int] = []
        q0: deque[int] = deque([seed])
        seen_c = {seed}
        while q0:
            c_u = q0.popleft()
            comp.append(c_u)
            for nb in adj[c_u]:
                if nb not in seen_c:
                    seen_c.add(nb)
                    q0.append(nb)

        # George-Liu pseudo-peripheral root finder (up to 4 sweeps)
        root = min(comp, key=lambda x: (deg[x], x))
        ecc, far = _bfs_eccentricity(root, seen_c)
        for _ in range(4):
            ecc_new, far_new = _bfs_eccentricity(far, seen_c)
            if ecc_new <= ecc:
                root = far
                break
            root = far
            ecc, far = ecc_new, far_new

        comp_cm: List[int] = []
        q_cm: deque[int] = deque([root])
        visited[root] = True
        while q_cm:
            u = q_cm.popleft()
            comp_cm.append(u)
            for nb in adj[u]:
                if not visited[nb]:
                    visited[nb] = True
                    q_cm.append(nb)
        comp_cm.reverse()
        cm_order.extend(comp_cm)

    mps_to_orig = np.asarray(cm_order, dtype=np.int64)
    orig_to_mps = np.empty(n, dtype=np.int64)
    orig_to_mps[mps_to_orig] = np.arange(n, dtype=np.int64)

    remapped_edges = [(int(orig_to_mps[u]), int(orig_to_mps[v])) for u, v in clean_edges]
    after = graph_1d_bandwidth_stats(n, remapped_edges)

    improved = (after["max_span"], after["mean_span"]) < (before["max_span"], before["mean_span"])
    if only_if_improved and not improved:
        ident = np.arange(n, dtype=np.int64)
        return (
            ident,
            ident.copy(),
            {
                "max_span_before": before["max_span"],
                "max_span_after": before["max_span"],
                "mean_span_before": before["mean_span"],
                "mean_span_after": before["mean_span"],
                "reordered": 0.0,
            },
        )
    return (
        mps_to_orig,
        orig_to_mps,
        {
            "max_span_before": before["max_span"],
            "max_span_after": after["max_span"],
            "mean_span_before": before["mean_span"],
            "mean_span_after": after["mean_span"],
            "reordered": 1.0,
        },
    )


# ============================================================================
# 2. CrystalSpinGraph — Arbitrary 3x3 Bilinear Spin Crystal & Graph Engine
# ============================================================================


def dm_vector_to_antisymmetric_matrix(dm_vec: Sequence[float]) -> np.ndarray:
    """Maps `D = (Dx, Dy, Dz)` in `D . (S_u x S_v) = S_u^T A_DM S_v` to `3x3` antisymmetric `A_DM`."""
    dx, dy, dz = float(dm_vec[0]), float(dm_vec[1]), float(dm_vec[2])
    return np.array(
        [
            [0.0, dz, -dy],
            [-dz, 0.0, dx],
            [dy, -dx, 0.0],
        ],
        dtype=np.float64,
    )


def without_empty_keys(entry: Any) -> Any:
    """An entry of a list of bonds without the keys that hold `None` (`null` in JSON): they are not given."""
    return {k: v for k, v in entry.items() if v is not None} if isinstance(entry, Mapping) else entry


def parse_spin_bond_entry(entry: Any) -> Tuple[int, int, np.ndarray, str]:
    """
    Normalizes a user/JSON bond specification into `(u, v, J_3x3, kind)`.

    Accepted formats:
      - `(u, v, J_iso_float)`
      - `(u, v, J_3x3_array_or_nested_list)`
      - `(u, v, J_xy, J_z)` or `(u, v, J_xy, J_z, (Dx, Dy, Dz))`
      - `{"u": u, "v": v, "J": 1.0, "Jz": 1.2, "Dm": [0, 0, 0.1], "kind": "nn"}`
      - `{"u": u, "v": v, "J_tensor": [[...], [...], [...]], "kind": "nn"}`
    """
    if isinstance(entry, Mapping):
        entry = without_empty_keys(entry)
        u = int(entry["u"])
        v = int(entry["v"])
        kind = str(entry.get("kind", "nn"))
        if entry.get("J_tensor") is not None:
            j_mat = np.asarray(entry["J_tensor"], dtype=np.float64).reshape(3, 3).copy()
        else:
            j_xy = float(entry.get("J_xy", entry.get("J", 0.0)))
            j_x = float(entry.get("Jx", j_xy))
            j_y = float(entry.get("Jy", j_xy))
            j_z = float(entry.get("Jz", entry.get("J", j_xy)))
            j_mat = np.diag([j_x, j_y, j_z]).astype(np.float64)
            if entry.get("Gamma") is not None:
                gam = float(entry["Gamma"])
                ax = str(entry.get("kitaev_axis", "z")).lower()
                if ax == "x":
                    j_mat[1, 2] += gam
                    j_mat[2, 1] += gam
                elif ax == "y":
                    j_mat[0, 2] += gam
                    j_mat[2, 0] += gam
                else:
                    j_mat[0, 1] += gam
                    j_mat[1, 0] += gam
            if entry.get("K") is not None:
                kv = float(entry["K"])
                ax_i = {"x": 0, "y": 1, "z": 2}[str(entry.get("kitaev_axis", "z")).lower()]
                j_mat[ax_i, ax_i] += kv
        if entry.get("Dm") is not None:
            j_mat = j_mat + dm_vector_to_antisymmetric_matrix(entry["Dm"])
        return u, v, j_mat, kind

    seq = list(entry)
    if len(seq) == 3:
        u, v, third = int(seq[0]), int(seq[1]), seq[2]
        if isinstance(third, (int, float, np.floating)):
            return u, v, float(third) * np.eye(3, dtype=np.float64), "nn"
        if isinstance(third, Mapping):
            d_sub = dict(third)
            d_sub["u"], d_sub["v"] = u, v
            return parse_spin_bond_entry(d_sub)
        return u, v, np.asarray(third, dtype=np.float64).reshape(3, 3).copy(), "nn"
    if len(seq) == 4:
        u, v, j_xy, j_z = int(seq[0]), int(seq[1]), float(seq[2]), float(seq[3])
        return u, v, np.diag([j_xy, j_xy, j_z]).astype(np.float64), "nn"
    if len(seq) == 5:
        u, v, j_xy, j_z, dm = int(seq[0]), int(seq[1]), float(seq[2]), float(seq[3]), seq[4]
        jm = np.diag([j_xy, j_xy, j_z]).astype(np.float64) + dm_vector_to_antisymmetric_matrix(dm)
        return u, v, jm, "nn"
    raise ValueError(f"Unsupported spin bond entry format: {entry!r}")


def _three_components(vectors: Any) -> np.ndarray:
    """Vectors of a chain or a plane with zeros for the missing components."""
    v = np.asarray(vectors, dtype=np.float64)
    return np.pad(v, [(0, 0)] * (v.ndim - 1) + [(0, 3)])[..., :3]


def _are_periodic(bc: Sequence[str] | str, directions: int) -> Tuple[bool, ...]:
    """Whether a lattice is periodic in each of its directions, from one name for all of them or one for each."""
    names = [str(b).strip().lower() for b in ([bc] * directions if isinstance(bc, str) else bc)]
    if len(names) != directions or any(b not in ("periodic", "torus", "ring", "pbc", "open", "obc") for b in names):
        raise ValueError(f"bc must be 'periodic' ('torus', 'ring', 'pbc') or 'open' ('obc'), or one of them for each of {directions} directions, got {bc!r}.")
    return tuple(b not in ("open", "obc") for b in names)


def noted_bonds(info: Mapping[str, Any], positions: Any) -> Tuple[List[Tuple[int, int, np.ndarray, np.ndarray]], np.ndarray]:
    """
    The bonds `(u, v, J, step)` in the `unit_cell_info` of a lattice, those to own copies last, and the changes of the steps since then: these
    follow sites that were moved. A site can be written in any of its copies. The labels of the sublattices, which a user can change, play no part.
    """
    noted = [*info["explicit_bonds"], *(info.get("bonds_to_own_copies") or ())]
    if not noted:
        return [], np.zeros((0, 3))
    sides = np.asarray(info["shape"], dtype=np.float64)[:, None] * _three_components(info["bravais_vectors"])
    periods, places = sides[[b == "periodic" for b in info["bc"]]], _three_components(np.asarray(positions, dtype=np.float64).reshape(len(positions), -1))
    steps = _three_components([bond[3] for bond in noted])
    between = np.array([places[int(bond[1])] - places[int(bond[0])] for bond in noted])
    now = between + (np.rint((steps - between) @ np.linalg.pinv(periods)) @ periods if len(periods) else 0.0)
    unmoved = float(np.max(np.abs(now - steps))) <= 1.0e-9 * float(np.max(np.abs(steps)))
    tensors = (np.asarray(bond[2], dtype=np.float64).reshape(3, 3) for bond in noted)
    return [(int(b[0]), int(b[1]), j, step) for b, j, step in zip(noted, tensors, steps if unmoved else now)], now - steps


def sites_of_unit_cell(info: Mapping[str, Any]) -> np.ndarray | None:
    """The places of the sites (three components) that the notes of `CrystalSpinGraph.from_unit_cell` tell. Those in files of older versions do not."""
    if info.get("sublattices") is None:
        return None
    cells = np.asarray(info["cell_coords"], dtype=np.float64) @ _three_components(info["bravais_vectors"])
    return cells + _three_components(info["sublattice_positions"])[np.asarray(info["sublattices"], dtype=int)]


def _stretched(before: np.ndarray, after: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    The linear map (3 x 3) that leads the rows of `before` nearest to those of `after`, and what is left of each row. It is a rotation times a unit of length
    for what is perpendicular to all of them.
    """
    _, sizes, rows = np.linalg.svd(np.linalg.qr(before, mode="r"))  # the triangle has the lengths and directions of all rows, however many they are
    rank = int(np.sum(sizes > 1.0e-9 * float(np.max(sizes, initial=0.0))))
    if not rank:
        return np.eye(3), before - after
    change = np.linalg.pinv(before, rcond=1.0e-9) @ after
    _, lengths, images = np.linalg.svd(rows[:rank] @ change)
    u, _, v = np.linalg.svd(rows[rank:] @ images[rank:].T)
    change = change + float(np.prod(lengths)) ** (1.0 / rank) * rows[rank:].T @ u @ v @ images[rank:]
    return change, before @ change - after


def _strain(change: np.ndarray) -> float:
    """By how much a linear map (3 x 3) stretches one direction more than another one: zero for a rotation or a reflection, in any unit of length."""
    lengths = np.linalg.svd(change, compute_uv=False)
    return float(lengths[0] / lengths[-1]) - 1.0 if lengths[-1] > 0.0 else math.inf


def _out_of_place(left: np.ndarray, cell: np.ndarray) -> float:
    """
    How far sites are from where they should be (`left`, one in each row), in parts of a cell: of its shortest vector, or of each vector for what is along it
    if this is less. A small part of the distance between the layers of a crystal can be a large one of the distance between two sites of a layer.
    """
    lengths = np.linalg.norm(cell, axis=1)
    shortest = float(np.min(lengths[lengths > 1.0e-9 * np.max(lengths)], initial=math.inf))
    if not math.isfinite(shortest):
        return math.inf
    parts = left @ np.linalg.pinv(cell, rcond=1.0e-9)
    across = float(np.max(np.abs(left - parts @ cell), initial=0.0)) / shortest
    return min(float(np.max(np.abs(left), initial=0.0)) / shortest, float(np.max(np.abs(parts), initial=across)))


def _other_bonds(noted: Sequence[Any], first: np.ndarray, second: np.ndarray, within: float) -> bool:
    """Whether two changes of the displacements (3 x 3 matrices) make different lattices of the `noted` bonds `(u, v, J, step)`. Bonds named twice count twice."""
    bonds: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray]]] = {}
    for u, v, tensor, step in noted:
        j, way = np.asarray(tensor, dtype=np.float64).reshape(3, 3), _three_components(step)
        for pair, j_pair, along in (((int(u), int(v)), j, way), ((int(v), int(u)), j.T, -way)):
            alike = bonds.setdefault(pair, [])
            k = next((k for k, (_, other) in enumerate(alike) if np.max(np.abs(other - along)) < within), len(alike))
            alike[k:] = [(j_pair + alike[k][0], along), *alike[k + 1:]] if k < len(alike) else [(j_pair, along)]
    return any(
        not any(np.max(np.abs(way @ first - other @ second)) < within and np.allclose(j, k) for k, other in alike) for alike in bonds.values() for j, way in alike
    )


class _Reading(NamedTuple):
    """One way in which the sites and the periods of a lattice can come from its unit cell (`unit_cell_with_periods`)."""

    change: np.ndarray  # the linear map (3 x 3) of the cell
    spans: np.ndarray  # the periods, in the order of the cell
    off: float  # how far the sites are from where they should be, in parts of the cell
    in_copies: bool  # some sites are written in other copies than in the cell
    other_unit: int  # the sites look like those of the cell in another unit of length: 1 perhaps, 2 surely
    less_in_copies: bool  # the cell would be strained much less if some sites were written in other copies

    @property
    def strain(self) -> float:
        return _strain(self.change)

    @property
    def misfit(self) -> float:
        return float(np.max([self.strain, self.off]))


def unit_cell_with_periods(
    info: Mapping[str, Any], positions: Any, periods: Sequence[Any], or_of_one_cell: bool = False, given_so: bool = True
) -> Tuple[Dict[str, Any] | None, str, Tuple[int, ...]]:
    """
    The `unit_cell_info` of a lattice for which a user gives `periods`, or the vectors of one cell if this is allowed. If nobody gave them, they are those of
    the lattice as it was made, and `given_so` is False. It is the first of these that fits:

    - the lattice before, if the vectors are its periods as they were, and its sites were not moved along them, or as by a strain that several rows show;
    - the lattice before, if they are its periods in another order or as sums, and the sites are in their places;
    - the lattice turned or mirrored so that these are its periods as before, if its sites fit (much) better then;
    - the lattice turned or in another unit: one linear map leads its periods to the vectors, in their order, and its sites to the positions, or the sites
      alone tell this map, and the vectors are the periods that belong to it, in any order;
    - the lattice before with its sites written in other copies;
    - the lattice stretched or sheared, with the vectors in the order of the cell or, if they are not, as the sites alone tell it.

    In the order of the cell a site can be written in any of its copies. All displacements are changed by the map. If nothing fits, sites that are at most a
    tenth of the cell away from where they should be were moved. The result is None if the periods are others. Of more vectors than the lattice has periods,
    as with the one across a layer, those in the plane of the cell count, then those that are stretched little, then the first ones. If all vectors of one
    cell are given, also those along free ends, their places in the list count first.

    The second value is a word if there is something to say: "mirrored" (the periods are as they were, but the sites were mirrored, turned or
    written in other copies, and some bonds depend on how, or nobody gave the periods), "same" (the lattice before with its periods in another order or as sums, which the sites alone do not show), "turn" (and it can as well have been turned, which some bonds depend on), "order" (only the order of the vectors tells the map), "far" (and it
    stretches the cell a lot), "sheared" (only the sites tell the map, and it is no turn), "sheared far" (and it stretches the cell a lot), "copies" (and it
    were much smaller if some sites are written in other copies), or "moved" (sites that are not those of the cell, or those of a cell in another unit of
    length). The third one are the numbers of the vectors that are the periods.
    """
    cell = _three_components(info["bravais_vectors"])
    given = np.array([_three_components(np.ravel(v)) for v in periods], dtype=np.float64).reshape(-1, 3)
    counts, wraps = np.asarray(info["shape"], dtype=np.float64)[:, None], [b == "periodic" for b in info["bc"]]
    sides, lengths = (counts * cell)[wraps], np.linalg.norm(cell, axis=1)
    longest, shortest = float(np.max(lengths)), float(np.min(lengths[lengths > 0.0], initial=math.inf))
    if len(given) < len(sides) or not np.all(np.isfinite(given)):
        return None, "", ()
    if len(given) and np.linalg.matrix_rank(given, tol=1.0e-9 * float(np.max(np.abs(given)))) < len(given):  # no periods, which is said elsewhere
        return None, "", ()
    now = _three_components(np.asarray(positions, dtype=np.float64).reshape(len(positions), -1))
    places_before = sites_of_unit_cell(info)
    known = places_before is not None
    away = now if places_before is None else places_before
    now, away = now - np.mean(now, axis=0), away - np.mean(away, axis=0)  # no site counts more than the others, whatever their order
    numbers = (counts[wraps], 1.0) if or_of_one_cell else (1.0,)  # how many of the given vectors make the periods
    for number in numbers:
        if np.all(np.abs(given[: len(sides)] - sides / number) < 1.0e-9 * longest) and np.all(np.abs(now - away) < 1.0e-9 * longest):
            return dict(info), "", tuple(range(len(sides)))

    largest = lambda rows: float(np.max(np.abs(rows), initial=0.0))
    unit_of = lambda change: abs(float(np.linalg.det(change))) ** (1.0 / 3.0)
    off = lambda left, change: _out_of_place(left, cell @ change) if unit_of(change) > 0.0 else math.inf  # two rows put into one are no lattice
    rank = lambda rows: int(np.linalg.matrix_rank(rows, tol=1.0e-6 * longest))
    places = len(np.unique(np.round(away / longest, 6), axis=0))
    alone, left = _stretched(away, now)
    shown = off(left, alone) < 1.0e-2 and places > rank(away) + 1 and rank(away) == rank(np.vstack((sides, away)))  # by more sites than needed
    same_form = off(left, alone) < 3.0e-2 and _strain(alone) < 3.0e-2
    beside = away - np.where(wraps, np.asarray(info["cell_coords"], dtype=np.float64), 0.0) @ cell if known else away  # without the cells along the periods
    rows = len(np.unique(np.round((beside - beside[0]) / longest, 6), axis=0))
    in_rows = rows - 1 > rank(np.vstack((sides, away))) - rank(sides)  # more of them than it takes to fix a strain that leaves the periods as they were
    along = np.linalg.pinv(sides) @ sides  # the part of a vector along the periods
    noted = [*(info.get("explicit_bonds") or ()), *(info.get("bonds_to_own_copies") or ())]

    def displaced(change: np.ndarray) -> bool:
        """Whether a map that leaves the periods as they were moves legs or layers along them. Another distance between these does not."""
        moved = (away - away @ along) @ change @ along
        moved = moved - 0.5 * (np.max(moved, axis=0) + np.min(moved, axis=0))  # as seen from the middle: one of two that are moved against each other goes half the way
        return _strain(change) > 3.0e-2 and off(moved, np.eye(3)) > 5.0e-3

    def sums(wanted: np.ndarray, some: np.ndarray, within: float) -> np.ndarray | None:
        """The sums of the vectors `some` that are the vectors `wanted`, if these make the same lattice."""
        whole = np.rint(wanted @ np.linalg.pinv(some))
        return whole if largest(whole @ some - wanted) < within and abs(abs(float(np.linalg.det(whole))) - 1.0) < 1.0e-6 else None

    def other_unit(change: np.ndarray, spans: np.ndarray, sites: np.ndarray) -> int:
        """Whether sites that would be in other copies look like the cell in another unit of length (in angstrom, the periods in nm): 1 perhaps, 2 surely."""
        size, expected = float(np.linalg.norm(now)), float(np.linalg.norm(away @ change))
        if size < 1.5 * expected and expected < 1.5 * size:
            return 0
        if places > 2:
            return 0 if not same_form else 2 if places > 3 or size > 5.0 * expected else 1
        further = size > expected > 0.0 and largest(now - size / expected * away @ change) < 1.0e-2 * size
        return 2 if largest(np.ptp((now - sites) @ np.linalg.pinv(spans), axis=0)) > 2.5 else int(further)

    def as_in_the_cell(spans: np.ndarray) -> np.ndarray:
        """The sites in those copies that the cell had, if the lattice has the periods `spans`."""
        shifts = now @ np.linalg.pinv(spans) - away @ np.linalg.pinv(sides)  # in periods, all with the same fraction if nothing was moved
        sites = now - np.rint(shifts - np.angle(np.mean(np.exp(2.0j * np.pi * shifts), axis=0)) / (2.0 * np.pi)) @ spans
        return sites - np.mean(sites, axis=0)

    def fitted(spans: np.ndarray, number: Any, nearly: bool) -> _Reading | None:
        """
        The map that leads the periods to `spans` and the sites to the positions, or to those copies of them that the cell had. These count if the positions
        do not fit, or fit only a sheared lattice while the copies need no strain: a row at a free end that is written in the next cluster.
        """
        found: _Reading | None = None
        for copies in (False, True):
            sites = as_in_the_cell(spans) if copies else now
            change, left = _stretched(np.vstack((sides / number, away)), np.vstack((spans / number, sites)))
            if largest(left @ np.linalg.pinv(spans / counts[wraps])) < 0.1 if nearly else off(left, change) < 1.0e-2:
                if found is None or _strain(change) < 3.0e-2:
                    found = _Reading(change, spans, off(left, change), copies, other_unit(change, spans, sites) if copies else 0, False)
                elif _strain(change) < 0.1 * found.strain:
                    found = found._replace(less_in_copies=True)
                if found.strain < 3.0e-2:
                    break
        return found

    def of_another_unit(reading: _Reading) -> bool:
        """
        Whether the sites, perhaps relaxed or in other copies, have the form of the cell in another unit of length than the periods. With one cell along a period
        sites that were turned or stretched, or are in another unit, look like rows that were moved, or are further apart. Nobody moves rows so far apart that
        their distance, compared with the periods, is three times that of before, or a third of it. A layer can be buckled that much more: its sites stay where
        they were along the periods, which those in another unit do not.
        """
        across = lambda rows, spans: float(np.linalg.norm(rows - rows @ np.linalg.pinv(spans) @ spans))
        before, after, within = across(away, sides), across(now, reading.spans), 0.1 if reading.strain > 0.5 else 3.0e-2
        if same_form or before < 1.0e-6 * longest or after == 0.0:
            return same_form
        wider = after / before * np.linalg.norm(sides) / np.linalg.norm(reading.spans)
        part, part_before = now @ np.linalg.pinv(reading.spans), away @ np.linalg.pinv(sides)  # along the periods, as they are written
        if not 1.0 / 3.0 < wider < 3.0 and not np.linalg.norm(part - part_before) < 0.5 * np.linalg.norm(part_before):
            return True
        periods = wider * reading.spans  # in the unit of the sites
        change, left = _stretched(np.vstack((sides, away)), np.vstack((periods, as_in_the_cell(periods))))
        return off(left, change) < within and _strain(change) < within

    def turnings(spans: np.ndarray, number: Any) -> List[_Reading]:
        """What fits if the lattice with the periods `spans` was turned or mirrored so that they stay its periods, in every way but the one that leaves it as it is."""
        one_cell = spans / counts[wraps]
        form, squares = one_cell @ one_cell.T, np.sum(one_cell * one_cell, axis=1)
        reach = np.floor(1.02 * math.sqrt(largest(squares)) * np.linalg.norm(np.linalg.pinv(one_cell), axis=0) + 1.0e-6)
        reach = np.minimum(reach, 1 if np.prod(2.0 * reach + 1.0) > 1.0e5 else np.inf).astype(int)
        steps = np.array(list(product(*(range(-n, n + 1) for n in reach))), dtype=np.float64)  # of the cell
        as_long = [steps[np.abs(np.einsum("ki,ij,kj->k", steps, form, steps) / square - 1.0) < 2.0e-2] for square in squares]
        ways = [np.zeros((0, len(spans)))]
        for k, sums_of_cells in enumerate(as_long):  # each side of the cell leads to one of the same length, and the angles between them stay
            angles = np.sqrt(squares[:k] * squares[k])
            ways = [
                np.vstack((way, one)) for way in ways for one in sums_of_cells if largest((way @ form @ one - form[:k, k]) / angles) < 2.0e-2
            ]
        found = []
        for way in ways:
            turned = counts[wraps] * (way @ one_cell)
            if not np.array_equal(way, np.eye(len(spans))) and sums(turned, spans, 1.0e-2 * largest(one_cell)) is not None:
                reading = fitted(turned, number, False)
                found += [reading] if reading is not None and reading.strain < 3.0e-2 and not reading.other_unit else []
        return found

    def doubtful(reading: _Reading, others: Sequence[_Reading]) -> bool:
        """Whether one of the other readings fits as well, without sites in other copies if this one has none, and has other bonds."""
        as_good = [x for x in others if x.misfit < 3.0 * reading.misfit + 1.0e-3 and x.in_copies <= reading.in_copies]
        return any(_other_bonds(noted, reading.change, x.change, 1.0e-2 * shortest) for x in as_good)

    def read(some: np.ndarray, number: Any, nearly: bool) -> Tuple[_Reading, str, bool] | None:
        """What the vectors `some` make of the lattice, a word, and whether it is the lattice before."""
        whole = sums(sides / number, some, 1.0e-2 * longest)
        as_listed = whole is not None and np.array_equal(whole, np.eye(len(sides)))  # the periods as they were
        new = fitted(number * some, number, nearly)
        old = new if as_listed else None if whole is None else fitted(number * (whole @ some), number, nearly)
        as_before = math.inf if old is None else largest([largest(old.change - np.eye(3)), old.off])
        others = turnings(number * (whole @ some), number) if whole is not None and not nearly and (as_before > 1.0e-3 or old.in_copies or not shown) else []
        least = float(np.min([x.misfit for x in others], initial=math.inf))
        # Of the ways to turn it that fit best, the one without sites in other copies counts more, and a rotation more than a mirror image.
        turned = min((x for x in others if x.misfit < 3.0 * least + 1.0e-3), key=lambda x: (x.in_copies, np.linalg.det(x.change) < 0.0, x.misfit), default=None)
        if as_listed:
            kept = old is not None and (not displaced(old.change) or in_rows and not old.in_copies)
            better = turned is not None and not (kept and old.misfit < 3.0 * turned.misfit + 1.0e-3)
            # Vectors that were changed count in the order of the cell, also if a turn needs less strain, unless the sites fit better then.
            in_order = better and kept and largest(some - sides / number) > 1.0e-3 * longest and old.off < 3.0 * turned.off + 1.0e-3
            other_bonds = better and kept and _other_bonds(noted, old.change, turned.change, 1.0e-2 * shortest)
            if better and not in_order:
                return turned, "mirrored" if other_bonds or doubtful(turned, others) else "", False
            if kept:
                mirrored = (as_before > 3.0e-2 or old.in_copies and not given_so) and doubtful(old, others)
                word = "sheared" if displaced(old.change) else "mirrored" if mirrored else "order" if other_bonds else ""
                return old, "moved" if old.other_unit else word, True
        new = None if new is None or new.other_unit == 2 else new
        in_order = new is not None and new.strain < 3.0e-2
        if old is not None and not old.in_copies and not as_listed:
            as_turned = float(np.min([new.misfit if in_order else math.inf, least]))
            if as_before < 3.0 * as_turned + 1.0e-3:  # else the lengths of the vectors tell that they are in the order of the cell
                either = in_order and new.misfit < 3.0 * as_before + 1.0e-3 and not (shown and new.in_copies)  # both readings fit, the sites as they are given do not tell which
                doubt = displaced(old.change) and not in_rows or either and _other_bonds(noted, old.change, new.change, 1.0e-2 * shortest)
                silent = shown or either and not doubtful(old, others)
                return old, "turn" if doubt else "sheared" if displaced(old.change) else "" if silent else "same", True
        as_it_was = old is not None and old.in_copies and turned is not None and turned.in_copies and as_before < 3.0 * turned.misfit + 1.0e-3
        if turned is not None and not in_order and not as_it_was:
            others += [old] if old is not None and not old.other_unit else []  # a layer turned over keeps its periods as they are
            return turned, "turn" if doubtful(turned, others) else "", False
        whose = sums(sides / number @ alone, some, 1.0e-2 * longest * unit_of(alone)) if shown else None
        told = None if whose is None else fitted(number * (whose @ some), number, nearly)
        if told is not None and not in_order and (_strain(alone) < 3.0e-2 or old is None and new is None):
            return told, "" if _strain(alone) < 3.0e-2 else "sheared" if _strain(alone) < 0.5 else "sheared far", False
        if old is not None and not in_order:
            return old, "moved" if old.other_unit or as_listed else "turn" if displaced(old.change) else "same", True
        if new is not None:
            only_unit = largest(new.change / unit_of(new.change) - np.eye(3)) < 1.0e-2
            by_sites, by_periods = shown and not new.in_copies, rank(sides) == rank(np.vstack((sides, away)))
            word = "" if only_unit or by_sites and (by_periods or in_order) else "sheared" if by_sites else "far" if new.strain > 0.5 else "order"
            return new, "moved" if new.other_unit else word, False
        return None

    def changed(change: np.ndarray, spans: np.ndarray, number: Any) -> Dict[str, Any]:
        new_cell, steps = cell @ change, {}
        if number is numbers[-1]:  # the sites tell the periods better than few digits of the vectors of one cell
            new_cell[wraps] = spans / counts[wraps]
        for key in ("explicit_bonds", "bonds_to_own_copies"):
            if info.get(key):
                moved = _three_components([bond[3] for bond in info[key]]) @ change
                steps[key] = [[i, j, tensor, step] for (i, j, tensor, _), step in zip(info[key], moved.tolist())]
        basis = _three_components(info["sublattice_positions"]) @ change
        return {**info, "bravais_vectors": new_cell.tolist(), "sublattice_positions": basis.tolist(), **steps}

    by_index = tuple(k for k, wrap in enumerate(wraps) if wrap)  # in a list of all the vectors of the cell, also of those along free ends
    choices = list(combinations(range(len(given)), len(sides)))
    for nearly in (False, True) if known else ():
        for number in numbers if len(sides) or not nearly else ():
            found = []
            for place, chosen in enumerate(choices):
                some = given[list(chosen)]
                reading = read(some, number, nearly)
                if reading is not None:
                    outside = bool(np.any(np.linalg.norm(some - some @ along, axis=1) > 3.0e-2 * np.linalg.norm(some, axis=1)))
                    in_place = chosen == by_index or len(given) != len(cell) or not or_of_one_cell
                    found.append(((not in_place, outside, reading[0].strain > 0.15, place), chosen, reading))
            if found:
                _, chosen, (best, word, before) = min(found, key=lambda x: x[0])
                word = "copies" if best.less_in_copies and word in ("", "mirrored", "same", "order", "sheared", "moved") else word
                if len(sides) and best.strain > (0.5 if given_so else 3.0e-2) and word in ("", "mirrored", "same", "order", "sheared") and of_another_unit(best):
                    word = "moved"
                if not word and len(sides) and not given_so and best.strain < 3.0e-2 and largest(best.change - np.eye(3)) > 0.1:
                    word = "mirrored"  # turned so that its periods are the same, which nobody gave
                if before and (nearly or largest(best.spans - sides) < 1.0e-9 * longest and largest(best.change - np.eye(3)) < 1.0e-9):
                    return dict(info), "moved" if nearly else word, chosen
                return changed(best.change, best.spans, number), "moved" if nearly else word, chosen
    for number in numbers:
        for chosen in choices:
            if sums(sides / number, given[list(chosen)], 1.0e-2 * longest) is not None:
                return dict(info), "moved" if known else "", chosen
    return None, "", ()


def unit_cell_of_sites(notes: Mapping[str, Any], positions: Any, joined: Sequence[Tuple[int, int]]) -> Tuple[Dict[str, Any], List[Tuple[str, bool]]]:
    """
    What the notes of `CrystalSpinGraph.from_unit_cell` become for a specification with these `positions` of the sites and, if they are given, its periods
    in `notes["periodic_vectors"]` or the vectors of its cell in `notes["lattice_vectors"]`: "unit_cell_info" for this lattice, None if its periods are
    others, and "unit_cell_as_made", the unit cell as it was made, if the lattice has another one. It is always the latter that is read, so that a copy of a
    specification, or a file, tells what was told at first, and its periods can still be put right. For another number of sites only the periods are left.
    The second value tells what was made of the vectors: texts, and whether each of them is a warning. `joined` are the pairs of sites with a bond.
    """
    before = notes.get("unit_cell_as_made") or notes["unit_cell_info"]
    if not all(key in before for key in ("bravais_vectors", "shape", "bc")):
        return {}, []
    if len(before.get("cell_coords") or ()) != len(positions):
        info, given = notes.get("unit_cell_info") or before, notes.get("periodic_vectors")
        kept = [(float(n) * np.asarray(v)).tolist() for v, n, b in zip(info["bravais_vectors"], info["shape"], info["bc"]) if b == "periodic"]
        colors = notes.get("three_color_labels")
        other_colors = {"three_color_labels": None} if colors is not None and np.size(colors) != len(positions) else {}
        text = (
            f"The notes of CrystalSpinGraph.from_unit_cell are about a lattice of {len(before.get('cell_coords') or ())} sites, this one has {len(positions)}. "
            + "Its periods are kept as metadata['periodic_vectors']. " * (given is None)
            + "metadata['lattice_vectors'] are not used. " * (given is None and notes.get("lattice_vectors") is not None)
            + "metadata['three_color_labels'] are left out. " * bool(other_colors)
            + "Each bond leads to the nearest copy of its site, which can be another one for bonds longer than half the lattice."
            + " Those from a site to its own copy, which no list of bonds has, are left out." * bool(before.get("bonds_to_own_copies"))
        )
        return {"unit_cell_info": None, "unit_cell_as_made": None, "periodic_vectors": kept if given is None else given, **other_colors}, [(text, True)]
    key = next((k for k in ("periodic_vectors", "lattice_vectors") if notes.get(k) is not None), None)
    noted = [(float(n) * np.asarray(v)).tolist() for v, n, b in zip(before["bravais_vectors"], before["shape"], before["bc"]) if b == "periodic"]
    listed = [(k, v) for k, v in enumerate(noted if key is None else notes[key], start=1) if np.any(np.asarray(v, dtype=np.float64))]  # zeros: no period
    vectors, pairs = [v for _, v in listed], {frozenset(map(int, bond[:2])) for bond in before.get("explicit_bonds") or ()}
    told: List[Tuple[str, bool]] = []
    if len(vectors) > len(noted) and pairs and any(frozenset(pair) not in pairs for pair in joined):
        cell, word, used = None, "", ()  # a bond that was added can lead along a period that the lattice did not have
    else:
        cell, word, used = unit_cell_with_periods(before, positions, vectors, or_of_one_cell=key == "lattice_vectors", given_so=key is not None)
    if cell is not None and len(vectors) > len(noted):
        free_ends = any(b != "periodic" and n > 1 for b, n in zip(before["bc"], before["shape"]))
        text = (
            f"metadata[{key!r}] has more vectors than this lattice has periods: these are taken from the vectors {[listed[k][0] for k in used]} of the list "
            "(1 is the first one). No bond leads along the others, and they are not used."
            if noted
            else f"This lattice was made with free ends, and no bond leads along the vectors in metadata[{key!r}]. They are not used."
        )
        told.append((text, free_ends and key == "periodic_vectors"))
    elif cell is None and key == "lattice_vectors":
        cell = before
        text = (
            "metadata['lattice_vectors'] are neither the periods of this lattice nor the vectors of its unit cell (metadata['unit_cell_info']), and are not "
            "used. Other periods belong into metadata['periodic_vectors']."
        )
        told.append((text, True))
    elif cell is None:
        text = (
            "metadata['periodic_vectors'] are not the periods of the unit cell that this lattice was made of (metadata['unit_cell_as_made']). They are used all the "
            "same: each bond leads to the nearest copy of its site, which can be another one for bonds longer than half the lattice. "
            + "Those from a site to its own copy, which no list of bonds has, are left out. " * bool(before.get("bonds_to_own_copies"))
            + "CrystalSpinGraph.from_unit_cell notes where each bond leads."
        )
        told.append((text, True))
    if cell is not None and not word and (cell is before or before.get("sublattices") is None) and before.get("explicit_bonds"):
        changes = noted_bonds(cell, positions)[1]  # a file of an older version does not tell the places of the sites
        word = "moved" if _out_of_place(changes, _three_components(cell["bravais_vectors"])) > 1.0e-2 else ""
    if word == "mirrored":
        text = (
            "The sites are in the places of the unit cell (metadata['unit_cell_as_made']) turned or mirrored so that its periods are the same, or in other copies of "
            "it. If the lattice was turned in another way, give its periods as metadata['periodic_vectors'], in the order of the vectors of the unit cell."
        )
        told.append((text, False))
    if word in ("order", "far") and key is not None:
        text = (
            "The site positions alone do not show how this lattice was turned or stretched. "
            f"metadata[{key!r}] were taken in the order of the vectors of its unit cell."
            + " This makes a cell of another form. Are they in that order?" * (word == "far")
        )
        told.append((text, word == "far"))
    elif word == "same" and key is not None:
        text = (
            f"metadata[{key!r}] are those of the unit cell (metadata['unit_cell_info']) in another order, with other signs or as sums, and the sites are in the "
            "places that they had: each bond leads to the same copy of its site as before. If the lattice was turned onto itself, give the vectors in the order "
            "of those of the unit cell."
        )
        told.append((text, False))
    elif word == "turn" and key is not None:
        text = (
            f"metadata[{key!r}] seem to be in another order, or to have other signs, than the vectors of the unit cell (metadata['unit_cell_info']), and the site "
            "positions do not show whether the lattice was turned. Some bonds lead to other copies if it was. Give the vectors in the order of those of the unit "
            "cell, or make the lattice again with CrystalSpinGraph.from_unit_cell."
        )
        told.append((text, True))
    elif word in ("copies", "sheared", "sheared far"):
        text = (
            "The sites fit the unit cell (metadata['unit_cell_as_made']) if it was "
            + ("sheared, and with much less strain if some of them are written in other copies" if word == "copies" else "stretched or sheared")
            + ". They were taken as they are given. If this is not meant, give them in the copies that the unit cell has."
        )
        told.append((text, word != "sheared"))
    elif word and word != "mirrored" and noted:  # without periods the steps of the bonds are those between the sites
        text = (
            (
                "The site positions are not those of the unit cell (metadata['unit_cell_info']), whose periods are kept. If all sites were turned, stretched or are "
                "in another unit, give their periods as metadata['periodic_vectors'] as well, in the order of the vectors of the unit cell, or make the lattice "
                "again with CrystalSpinGraph.from_unit_cell."
            )
            if key is None
            else (
                "The site positions are not those of the unit cell (metadata['unit_cell_info']) with these periods, or they have its form in another unit of length. "
                f"Are they in the units of metadata[{key!r}], and these in the order of the vectors of the unit cell? Each bond leads to the same copy of its site "
                "as before."
            )
        )
        told.append((text, True))
    as_made = cell is not None and all(cell.get(key) == before.get(key) for key in ("bravais_vectors", "sublattice_positions"))
    return {"unit_cell_info": cell, "unit_cell_as_made": None if as_made else before}, told


class CrystalSpinGraph(SpecificationNotes):
    r"""
    General lattice-agnostic bilinear Spin-1/2 crystal / cluster graph:

        H = \sum_{(u < v)} S_u^T J_{uv} S_v - \mu_B \sum_i B \cdot (g S_i) - \sum_i h_{\mathrm{local}, i} \cdot S_i

    with `S^\alpha = \sigma^\alpha / 2`. Compiles with **zero hot-loop overhead** into:
      - `FrustratedSpin2DModel` (when `U(1)_{S^z}` holds -> C++20 `u1_sz_sector_lanczos` up to `N = 36`),
      - `PauliSumTable` & `GenericPauliSpinModel` (`ED`, 20-coset `CAMPS`, `MPS`, `FTLM`, `Purification`,
        `METTS`, `Barthel` `3x3` `S(q, w; T)` & Moriya NMR `1/T_1`),
      - `ClassicalSpinLattice` (vectorized greedy-colored Parallel-Tempering `O(3)` MC),
      - `LinearSpinWaveModel` (Colpa para-unitary LSWT), and
      - JSON-serializable `SpinModelSpec(family="custom_spin_lattice", ...)`.
    """

    unit_cell_info: Dict[str, Any] | None = None  # what `from_unit_cell` notes about the crystal
    unit_cell_as_made: Dict[str, Any] | None = None  # the same before the sites and periods were changed in a specification
    _listed: Sequence[Tuple[int, int, np.ndarray, str]] = ()  # the bonds one by one, if the list named some pairs of sites more than once

    def __init__(
        self,
        num_sites: int,
        bonds: Sequence[Any],
        *,
        site_positions: np.ndarray | Sequence[Sequence[float]] | None = None,
        sublattice_labels: Sequence[int] | np.ndarray | None = None,
        three_color_labels: Sequence[int] | np.ndarray | None = None,
        B_field: Sequence[float] = (0.0, 0.0, 0.0),
        g_tensor: np.ndarray | None = None,
        mu_b: float = 1.0,
        local_fields: np.ndarray | Sequence[Sequence[float]] | None = None,
        vacancy_sites: Sequence[int] = (),
        pinning_field: float = 0.0,
        pinning_sublattice: int = 0,
        optimize_1d_ordering: bool = False,
        has_periodic_wrap_multiedges: bool = False,
        label: str = "custom_spin_lattice",
    ) -> None:
        n_raw = int(num_sites)
        if n_raw < 1:
            raise ValueError(f"num_sites must be >= 1, got {n_raw}")
        self.label = str(label)
        self.mu_b = float(mu_b)
        self.B_field = (float(B_field[0]), float(B_field[1]), float(B_field[2]))
        self.g_tensor = (
            np.eye(3, dtype=np.float64)
            if g_tensor is None
            else np.asarray(g_tensor, dtype=np.float64).reshape(3, 3).copy()
        )
        self.g_tensor_given = g_tensor is not None
        self.pinning_field = float(pinning_field)
        self.pinning_sublattice = int(pinning_sublattice)
        self.vacancy_sites = tuple(sorted({int(v) for v in vacancy_sites}))
        vac_set = set(self.vacancy_sites)
        for v in self.vacancy_sites:
            if not (0 <= v < n_raw):
                raise ValueError(f"vacancy site {v} out of range [0, {n_raw})")

        for name, given, size in (("sublattice_labels", sublattice_labels, 1), ("three_color_labels", three_color_labels, 1), ("local_fields", local_fields, 3)):
            if given is not None and (np.size(given) != size * n_raw or np.shape(given)[:1] not in ((), (n_raw,), (size * n_raw,))):
                one = "one vector with three components" if size == 3 else "one number"
                raise ValueError(f"{name} needs {one} for each of the {n_raw} sites, got a list of the shape {np.shape(given)}.")

        self._has_explicit_site_positions = site_positions is not None
        if site_positions is None:
            pos = np.column_stack([np.arange(n_raw, dtype=np.float64), np.zeros(n_raw, dtype=np.float64)])
        else:
            pos = positions_of_sites(site_positions, n_raw)
            pos = np.column_stack([pos, np.zeros(n_raw, dtype=np.float64)]) if np.ndim(site_positions) == 1 else pos.copy()

        sub_lbl = (
            np.zeros(n_raw, dtype=np.int64)
            if sublattice_labels is None
            else np.asarray(sublattice_labels, dtype=np.int64).reshape(n_raw).copy()
        )
        col_lbl = (
            sub_lbl.copy()
            if three_color_labels is None
            else np.asarray(three_color_labels, dtype=np.int64).reshape(n_raw).copy()
        )
        loc_h = (
            np.zeros((n_raw, 3), dtype=np.float64)
            if local_fields is None
            else np.asarray(local_fields, dtype=np.float64).reshape(n_raw, 3).copy()
        )

        # Merge duplicate bonds into canonical undirected (u < v) pairs
        merged: Dict[Tuple[int, int], Tuple[np.ndarray, str]] = {}
        listed: List[Tuple[int, int, np.ndarray, str]] = []
        multiedge_detected = bool(has_periodic_wrap_multiedges)
        for raw_b in bonds:
            u, v, j_mat, kind = parse_spin_bond_entry(raw_b)
            if not (0 <= u < n_raw and 0 <= v < n_raw):
                raise ValueError(f"Bond ({u}, {v}) out of range [0, {n_raw})")
            if u == v or u in vac_set or v in vac_set:
                continue
            if u < v:
                key, mat_add = (u, v), j_mat
            else:
                key, mat_add = (v, u), j_mat.T
            if float(np.max(np.abs(mat_add))) > 1.0e-15:
                listed.append((*key, mat_add, kind))
            if key in merged:
                multiedge_detected = True
                old_m, old_k = merged[key]
                merged[key] = (old_m + mat_add, old_k)
            else:
                merged[key] = (mat_add.copy(), kind)

        if optimize_1d_ordering and len(merged) > 0:
            mps_to_orig, orig_to_mps, bw_stats = reverse_cuthill_mckee_order(n_raw, list(merged.keys()))
            if bw_stats["reordered"] > 0.5:
                pos = pos[mps_to_orig]
                sub_lbl = sub_lbl[mps_to_orig]
                col_lbl = col_lbl[mps_to_orig]
                loc_h = loc_h[mps_to_orig]
                self.vacancy_sites = tuple(sorted(int(orig_to_mps[v]) for v in self.vacancy_sites))
                remapped: Dict[Tuple[int, int], Tuple[np.ndarray, str]] = {}
                for (u0, v0), (jm0, k0) in merged.items():
                    un, vn = int(orig_to_mps[u0]), int(orig_to_mps[v0])
                    if un < vn:
                        remapped[(un, vn)] = (jm0, k0)
                    else:
                        remapped[(vn, un)] = (jm0.T, k0)
                merged = remapped
                listed = [(*sorted((m, n)), j if m < n else j.T, k) for m, n, j, k in ((int(orig_to_mps[u]), int(orig_to_mps[v]), j, k) for u, v, j, k in listed)]
            self.mps_to_orig = mps_to_orig
            self.orig_to_mps = orig_to_mps
            self.bandwidth_stats = bw_stats
        else:
            ident = np.arange(n_raw, dtype=np.int64)
            bw = graph_1d_bandwidth_stats(n_raw, list(merged.keys()))
            self.mps_to_orig = ident
            self.orig_to_mps = ident.copy()
            self.bandwidth_stats = {
                "max_span_before": bw["max_span"],
                "max_span_after": bw["max_span"],
                "mean_span_before": bw["mean_span"],
                "mean_span_after": bw["mean_span"],
                "reordered": 0.0,
            }

        self.num_sites = n_raw
        self.P = n_raw
        self.optimize_1d_ordering = bool(optimize_1d_ordering)
        self.site_positions = pos
        self.sublattice_labels = sub_lbl
        self.three_color_labels = col_lbl
        self.local_fields = loc_h
        self.has_periodic_wrap_multiedges = multiedge_detected
        self.bonds: List[Tuple[int, int, np.ndarray, str]] = [
            (u, v, jm, kd)
            for (u, v), (jm, kd) in sorted(merged.items())
            if float(np.max(np.abs(jm))) > 1.0e-15
        ]
        if len(listed) > len({bond[:2] for bond in listed}):
            self._listed = sorted(listed, key=lambda bond: bond[:2])

    @property
    def listed_bonds(self) -> List[Tuple[int, int, np.ndarray, str]]:
        """
        The bonds `(u, v, J, kind)` as they were given: a pair of sites that the list names twice has two bonds (in a small periodic cluster they lead
        to two copies). `bonds` has one sum for each pair.
        """
        return list(self._listed) if self._listed and add_up_to(self._listed, self.bonds) else list(self.bonds)

    @property
    def single_bonds(self) -> List[Tuple[int, int, np.ndarray, np.ndarray]] | None:
        """
        The bonds `(u, v, J, step)` of the crystal, each with its displacement from `u` to `v` (three components). `bonds` has one sum for those that
        join the same two sites of a small cluster, and leaves out those from a site to its own copy. None if they are not known: a lattice that was
        given as a list of bonds, or whose bonds were changed afterwards.
        """
        info = self.unit_cell_info
        if not isinstance(info, Mapping) or info.get("explicit_bonds") is None:
            return None
        if len(info["cell_coords"]) != self.num_sites:
            return None
        gone = {*self.vacancy_sites}
        left = [bond for bond in noted_bonds(info, self.site_positions)[0] if bond[0] not in gone and bond[1] not in gone]
        return left if add_up_to(left, self.bonds) else None

    def _take_unit_cell(self, notes: Mapping[str, Any]) -> None:
        """Keeps what `from_unit_cell` noted about the crystal, with its numbers of the sites changed to those of this graph."""
        for name in ("unit_cell_info", "unit_cell_as_made"):
            info = notes.get(name)
            if not isinstance(info, Mapping) or len(info.get("cell_coords") or ()) != self.num_sites:
                continue
            new: Dict[str, Any] = {key: [info[key][int(k)] for k in self.mps_to_orig] for key in ("cell_coords", "sublattices") if info.get(key) is not None}
            for key in ("explicit_bonds", "bonds_to_own_copies"):
                if info.get(key) is not None:
                    new[key] = [[int(self.orig_to_mps[int(u)]), int(self.orig_to_mps[int(v)]), j, step] for u, v, j, step in info[key]]
            setattr(self, name, {**info, **new})

    @property
    def eff_field_uniform(self) -> np.ndarray:
        return self.mu_b * (np.asarray(self.B_field, dtype=np.float64) @ self.g_tensor)

    @property
    def u1_sz_conserved_zero_field(self) -> bool:
        """True iff every bond `J_{uv}` commutes with `S_u^z + S_v^z` (`XXZ + out-of-plane Dz`)."""
        tol = 1.0e-13
        for _, _, jm, _ in self.bonds:
            if abs(float(jm[0, 0] - jm[1, 1])) > tol:
                return False
            if abs(float(jm[0, 1] + jm[1, 0])) > tol:
                return False
            if (
                abs(float(jm[0, 2])) > tol
                or abs(float(jm[2, 0])) > tol
                or abs(float(jm[1, 2])) > tol
                or abs(float(jm[2, 1])) > tol
            ):
                return False
        fields = np.delete(self.local_fields, self.vacancy_sites, axis=0)  # on a removed site a field acts on nothing
        return not np.any(np.abs(fields[:, :2]) > tol)

    @property
    def u1_sz_conserved(self) -> bool:
        ef = self.eff_field_uniform
        return (
            self.u1_sz_conserved_zero_field
            and abs(float(ef[0])) <= 1.0e-13
            and abs(float(ef[1])) <= 1.0e-13
        )

    def moment_g_tensor(self) -> np.ndarray:
        """
        The g tensor of magnetizations and susceptibilities: the one that the specification of this graph names for the moments,
        else the given one, else 2 as for a free electron spin.
        """
        noted = noted_g_tensors(self.spec_metadata)
        return moment_g_tensor(self.g_tensor, self.g_tensor_given) if noted is None else single_g_tensor(noted)

    def _site_total_fields(self) -> np.ndarray:
        """Returns `(num_sites, 3)` total effective magnetic field on each site (zero on vacancies)."""
        out = np.zeros((self.num_sites, 3), dtype=np.float64)
        ef = self.eff_field_uniform
        vac_set = set(self.vacancy_sites)
        for i in range(self.num_sites):
            if i in vac_set:
                continue
            hi = ef + self.local_fields[i]
            if abs(self.pinning_field) > 1.0e-15 and int(self.three_color_labels[i]) == self.pinning_sublattice:
                hi = hi.copy()
                hi[2] += self.pinning_field
            out[i] = hi
        return out

    def _to_cpp_spin_graph_engine(self) -> Any | None:
        cpp_mod = _get_graph_camps_cpp()
        if cpp_mod is None or self.num_sites > 256:
            return None
        bonds_cpp = [(int(u), int(v), np.asarray(jm, dtype=np.float64)) for u, v, jm, _ in self.bonds]
        return cpp_mod.GenericSpinGraphCampsCpp.from_spin_bonds(
            int(self.num_sites), bonds_cpp, self._site_total_fields()
        )

    def run_camps(
        self,
        *,
        method: str = "camps",
        chi_max: int = 24,
        n_sweeps: int = 10,
        n_trials: int = 2,
        compute_variance: bool = True,
        compute_magic: bool = False,
        compute_spin_corr: bool = False,
        seed: int = 42,
        use_cpp: bool = False,
    ) -> Dict[str, Any]:
        """Runs 20-coset `Cl_2` CAMPS (`'camps'`) or 2-site DMRG (`'mps'`) on the arbitrary spin graph."""
        m_norm = method.strip().lower()
        if m_norm not in ("camps", "camps_id", "mps", "dmrg"):
            raise ValueError(
                f"Unknown CrystalSpinGraph.run_camps method={method!r}; "
                "expected one of 'camps', 'camps_id', 'mps', 'dmrg'."
            )
        if self.vacancy_sites:
            vac_set = set(self.vacancy_sites)
            act = [i for i in range(self.num_sites) if i not in vac_set]
            if len(act) < 2:
                raise ValueError("CrystalSpinGraph.run_camps requires at least 2 active non-vacancy spins.")
            s_map = {orig: idx for idx, orig in enumerate(act)}
            c_bonds = [
                (s_map[u], s_map[v], jm)
                for u, v, jm, _ in self.bonds
                if u in s_map and v in s_map
            ]
            sub_g = CrystalSpinGraph(
                len(act),
                c_bonds,
                site_positions=self.site_positions[act],
                sublattice_labels=self.sublattice_labels[act],
                three_color_labels=self.three_color_labels[act],
                B_field=self.B_field,
                g_tensor=self.g_tensor,
                mu_b=self.mu_b,
                local_fields=self.local_fields[act],
                vacancy_sites=(),
                pinning_field=self.pinning_field,
                pinning_sublattice=self.pinning_sublattice,
                optimize_1d_ordering=bool(getattr(self, "optimize_1d_ordering", True)),
                label=self.label,
            )
            sub_res = sub_g.run_camps(
                method=method,
                chi_max=chi_max,
                n_sweeps=n_sweeps,
                n_trials=n_trials,
                compute_variance=compute_variance,
                compute_magic=compute_magic,
                compute_spin_corr=compute_spin_corr,
                seed=seed,
                use_cpp=use_cpp,
            )
            inv_perm = self.orig_to_mps
            if "local_spins" in sub_res:
                ls_act = np.asarray(sub_res["local_spins"], dtype=np.float64)
                ls_full = np.zeros((self.num_sites, 3), dtype=np.float64)
                for idx_a, mps_i in enumerate(act):
                    ls_full[mps_i] = ls_act[idx_a]
                ls_orig = ls_full[inv_perm]
                sub_res["local_spins"] = ls_orig.tolist()
                sub_res["local_sz"] = ls_orig[:, 2].tolist()
            if "spin_corr" in sub_res:
                sc_act = np.asarray(sub_res["spin_corr"], dtype=np.float64)
                sc_full = np.zeros((self.num_sites, self.num_sites), dtype=np.float64)
                for ia, mps_a in enumerate(act):
                    for ib, mps_b in enumerate(act):
                        sc_full[mps_a, mps_b] = sc_act[ia, ib]
                sc_orig = sc_full[np.ix_(inv_perm, inv_perm)]
                sub_res["spin_corr"] = sc_orig.tolist()
            sub_res["n_active_sites"] = len(act)
            sub_res["mps_bandwidth_stats"] = self.bandwidth_stats
            return sub_res
        cpp_mode = 0 if m_norm in ("mps", "dmrg") else 2
        eng = self._to_cpp_spin_graph_engine() if bool(use_cpp) else None
        if eng is not None:
            raw = dict(
                eng.run_camps(
                    chi_max=int(chi_max),
                    n_sweeps=int(n_sweeps),
                    mode=cpp_mode,
                    use_flux_init=False,
                    seed=int(seed),
                    n_trials=int(n_trials),
                    compute_variance=bool(compute_variance),
                    compute_magic=bool(compute_magic),
                    compute_spin_corr=bool(compute_spin_corr),
                )
            )
            inv_perm = self.orig_to_mps
            if "local_spins" in raw:
                ls = np.asarray(raw["local_spins"], dtype=np.float64)[inv_perm]
                raw["local_spins"] = ls.tolist()
                raw["local_sz"] = ls[:, 2].tolist()
            if "spin_corr" in raw:
                sc = np.asarray(raw["spin_corr"], dtype=np.float64)[np.ix_(inv_perm, inv_perm)]
                raw["spin_corr"] = sc.tolist()
            raw["mps_bandwidth_stats"] = self.bandwidth_stats
            raw["backend"] = "cpp20_eigen_spin_graph_dmrg" if cpp_mode == 0 else "cpp20_eigen_20coset_spin_graph_camps"
            return raw

        from .jkgamma import (
            build_pauli_table_squared,
            stabilizer_renyi_entropy_exact_statevector,
            stabilizer_renyi_entropy_mps_markov,
        )
        from .lab import GenericPauliSpinModel

        t0 = time.perf_counter()
        h_tab = self.to_pauli_hamiltonian()
        gen_mod = GenericPauliSpinModel(self.P, h_tab, (), l1=self.P, l2=1)
        base_m = "mps" if cpp_mode == 0 else "camps"
        best_s: CliffordAugmentedMPS | None = None
        best_r: Dict[str, Any] | None = None
        for tr in range(max(1, int(n_trials))):
            slv = CliffordAugmentedMPS(gen_mod, chi_max=int(chi_max), mode=base_m, use_flux_init=False, seed=int(seed) + 997 * tr)
            rr = slv.run(n_sweeps=int(n_sweeps))
            if best_r is None or float(rr["energy"]) < float(best_r["energy"]):
                best_r = rr
                best_s = slv
        assert best_s is not None and best_r is not None
        e0 = float(best_r["energy"])
        var_v: float | None = None
        if compute_variance:
            c0_sq, h2_tab = build_pauli_table_squared(h_tab)
            h2_exp = c0_sq + (float(np.sum(best_s.measure_pauli_table(h2_tab))) if h2_tab.num_terms > 0 else 0.0)
            var_v = max(0.0, h2_exp - e0 * e0)
        m2_v = (
            stabilizer_renyi_entropy_exact_statevector(best_s.to_statevector(), self.P)
            if (compute_magic and self.P <= 10)
            else (stabilizer_renyi_entropy_mps_markov(best_s.tensors, seed=int(seed) + 3333) if compute_magic else float("nan"))
        )
        inv_perm = self.orig_to_mps
        single_terms = [(0.5, [(q_i, ax_c)]) for q_i in range(self.P) for ax_c in ("x", "y", "z")]
        single_vals = best_s.measure_pauli_table(PauliSumTable.from_terms(self.P, single_terms)).reshape(self.P, 3)
        ls_orig = single_vals[inv_perm]
        out: Dict[str, Any] = {
            "energy": e0,
            "energy_per_spin": e0 / float(self.P),
            "energy_variance": var_v,
            "local_spins": ls_orig.tolist(),
            "local_sz": ls_orig[:, 2].tolist(),
            "mx": float(np.mean(ls_orig[:, 0])),
            "my": float(np.mean(ls_orig[:, 1])),
            "mz": float(np.mean(ls_orig[:, 2])),
            "magnetization_m_over_msat": 2.0 * float(np.mean(ls_orig[:, 2])),
            "half_cut_entropy": float(best_r["mps_half_cut_entropy"]),
            "mps_max_entropy": float(best_r["mps_max_entropy"]),
            "num_clifford_gates": int(best_r["num_clifford_gates"]),
            "disentangle_moves": int(best_r["disentangle_moves"]),
            "max_bond_dim_used": int(best_r["max_bond_dim_used"]),
            "effective_pauli_terms": int(best_r["effective_pauli_terms"]),
            "effective_mean_pauli_weight": float(best_r["effective_mean_pauli_weight"]),
            "effective_max_pauli_weight": int(best_r["effective_max_pauli_weight"]),
            "effective_mean_pauli_span": float(best_r["effective_mean_pauli_span"]),
            "effective_max_pauli_span": int(best_r["effective_max_pauli_span"]),
            "magic_m2": m2_v,
            "mps_bandwidth_stats": self.bandwidth_stats,
            "backend": "python_spin_graph_dmrg" if cpp_mode == 0 else "python_20coset_spin_graph_camps",
            "elapsed_s": time.perf_counter() - t0,
        }
        return out

    @classmethod
    def scan_parameter_stm(
        cls,
        point_builder: Callable[[float], "CrystalSpinGraph"],
        param_name: str,
        values: Sequence[float],
        *,
        method: str = "camps",
        chi_max: int = 24,
        n_sweeps: int = 10,
        n_trials: int = 2,
        coop_rounds: int = 1,
        compute_variance: bool = True,
        compute_magic: bool = False,
        compute_spin_corr: bool = False,
        seed: int = 42,
        use_cpp: bool = False,
    ) -> Dict[str, Any]:
        """Lock-free `kamestm` cooperative multi-point CAMPS / DMRG scan across arbitrary `CrystalSpinGraph` trajectories."""
        m_norm = method.strip().lower()
        if m_norm not in ("camps", "camps_id", "mps", "dmrg"):
            raise ValueError(
                f"Unknown CrystalSpinGraph.scan_parameter_stm method={method!r}; "
                "expected one of 'camps', 'camps_id', 'mps', 'dmrg'."
            )
        vals = [float(v) for v in values]
        graphs = [point_builder(v) for v in vals]
        cpp_mode = 0 if m_norm in ("mps", "dmrg") else 2
        cpp_mod = _get_graph_camps_cpp() if bool(use_cpp) else None
        if cpp_mod is not None and all(g.num_sites <= 256 and not g.vacancy_sites for g in graphs):
            cpp_models = [g._to_cpp_spin_graph_engine() for g in graphs]
            with scoped_solver_run(action="scan_parameter", family="custom_spin_lattice", solver=f"spin_graph_{m_norm}_kamestm") as (run_node, _top):
                raw = dict(
                    cpp_mod.GenericSpinGraphCampsCpp.scan_models_stm(
                        param_name=str(param_name),
                        values=np.asarray(vals, dtype=np.float64),
                        models=cpp_models,
                        chi_max=int(chi_max),
                        n_sweeps=int(n_sweeps),
                        mode=cpp_mode,
                        use_flux_init=False,
                        n_trials=int(n_trials),
                        coop_rounds=int(coop_rounds),
                        compute_variance=bool(compute_variance),
                        compute_magic=bool(compute_magic),
                        compute_spin_corr=bool(compute_spin_corr),
                        seed=int(seed),
                    )
                )
                res_list: List[Dict[str, Any]] = []
                for g_i, r_i in zip(graphs, raw["results"]):
                    d_i = dict(r_i)
                    inv_p = g_i.orig_to_mps
                    if "local_spins" in d_i:
                        ls = np.asarray(d_i["local_spins"], dtype=np.float64)[inv_p]
                        d_i["local_spins"] = ls.tolist()
                        d_i["local_sz"] = ls[:, 2].tolist()
                    if "spin_corr" in d_i:
                        sc = np.asarray(d_i["spin_corr"], dtype=np.float64)[np.ix_(inv_p, inv_p)]
                        d_i["spin_corr"] = sc.tolist()
                    d_i["mps_bandwidth_stats"] = g_i.bandwidth_stats
                    res_list.append(d_i)
                raw["results"] = res_list
                raw["backend"] = "cpp20_kamestm_spin_graph_camps"
                if _top:
                    run_node.mark_completed({"param_name": str(param_name), "stm_commits": int(raw["stm_commits"])})
                return raw

        t0 = time.perf_counter()
        use_cpp_point = bool(use_cpp) and cpp_mod is not None
        res_py = [
            g.run_camps(
                method=method,
                chi_max=chi_max,
                n_sweeps=n_sweeps,
                n_trials=n_trials,
                compute_variance=compute_variance,
                compute_magic=compute_magic,
                compute_spin_corr=compute_spin_corr,
                seed=int(seed) + 37 * idx,
                use_cpp=use_cpp_point,
            )
            for idx, g in enumerate(graphs)
        ]
        return {
            "param_name": str(param_name),
            "values": np.asarray(vals, dtype=np.float64),
            "results": res_py,
            "energies": np.array([r["energy"] for r in res_py], dtype=np.float64),
            "energies_per_spin": np.array([r["energy_per_spin"] for r in res_py], dtype=np.float64),
            "half_cut_entropies": np.array([r["half_cut_entropy"] for r in res_py], dtype=np.float64),
            "stm_commits": 0,
            "coop_improvements": 0,
            "backend": "python_spin_graph_camps",
            "wall_time_s": time.perf_counter() - t0,
        }

    def to_pauli_hamiltonian(self) -> PauliSumTable:
        """Compiles `H` into a deduplicated `PauliSumTable` (`S^a = sigma^a / 2`)."""
        axes = ("x", "y", "z")
        terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        for u, v, jm, _ in self.bonds:
            for a_i, ca in enumerate(axes):
                for b_i, cb in enumerate(axes):
                    val = 0.25 * float(jm[a_i, b_i])
                    if abs(val) > 1.0e-15:
                        terms.append((val, [(u, ca), (v, cb)]))
        ef = self.eff_field_uniform
        vac_set = set(self.vacancy_sites)
        for i in range(self.num_sites):
            if i in vac_set:
                continue
            hi = ef + self.local_fields[i]
            if abs(self.pinning_field) > 1.0e-15 and int(self.three_color_labels[i]) == self.pinning_sublattice:
                hi = hi.copy()
                hi[2] += self.pinning_field
            for a_i, ca in enumerate(axes):
                if abs(float(hi[a_i])) > 1.0e-15:
                    terms.append((-0.5 * float(hi[a_i]), [(i, ca)]))
        return deduplicate_pauli_terms(self.num_sites, terms)

    def to_frustrated_2d_model(self) -> FrustratedSpin2DModel:
        """
        Converts a `U(1)_{S^z}`-symmetric `CrystalSpinGraph` (or general `XXZ + DM` graph) directly
        into `FrustratedSpin2DModel.from_bonds`, unlocking C++20 `u1_sz_sector_lanczos` (`N <= 36`),
        `solve_magnetization_plateaus`, and `simulate_plateau_nmr_spectrum` at zero overhead.
        """
        if not self.u1_sz_conserved_zero_field:
            raise ValueError(
                f"CrystalSpinGraph {self.label!r} contains anisotropic non-U(1)_Sz terms "
                "(J_xx != J_yy, symmetric Gamma, in-plane DM, or local_fields along x or y) and cannot be mapped to SpinBond2D."
            )
        sb_list: List[SpinBond2D] = []
        for u, v, jm, kd in self.bonds:
            j_xy = 0.5 * float(jm[0, 0] + jm[1, 1])
            j_z = float(jm[2, 2])
            dz = 0.5 * float(jm[0, 1] - jm[1, 0])
            sb_list.append(SpinBond2D(u=u, v=v, j_xy=j_xy, j_z=j_z, dm_vec=(0.0, 0.0, dz), kind=kd))
        pos2 = self.site_positions[:, :2] if self.site_positions.shape[1] >= 2 else np.column_stack(
            [self.site_positions[:, 0], np.zeros(self.num_sites)]
        )
        model = FrustratedSpin2DModel.from_bonds(
            self.num_sites,
            sb_list,
            site_positions=pos2,
            sublattice_labels=self.sublattice_labels,
            three_color_labels=self.three_color_labels,
            B_field=self.B_field,
            g_tensor=self.g_tensor if self.g_tensor_given else None,
            mu_b=self.mu_b,
            local_hz=self.local_fields[:, 2],
            vacancy_sites=self.vacancy_sites,
            pinning_field=self.pinning_field,
            pinning_sublattice=self.pinning_sublattice,
            has_periodic_wrap_multiedges=self.has_periodic_wrap_multiedges,
            geometry_tag=self.label,
        )
        model.spec_metadata = self.spec_metadata
        if not np.any(self.site_positions[:, 2:]):  # the model has no heights of its sites
            cells = {"unit_cell_info": self.unit_cell_info, "unit_cell_as_made": self.unit_cell_as_made}
            model.spec_metadata = {**self.spec_metadata, **{key: cell for key, cell in cells.items() if cell is not None}}
        return model

    def to_classical_spin_lattice(
        self,
        *,
        spin_length: float = 0.5,
        energy_unit: str | None = None,
        energy_scale_meV: float | None = None,
        field_tesla: Sequence[float] | None = None,
        g_tensor_override: np.ndarray | None = None,
        site_g_tensors: np.ndarray | Sequence[Any] | None = None,
    ) -> ClassicalSpinLattice:
        """
        Converts `CrystalSpinGraph` directly to `ClassicalSpinLattice` (feeding classical MC & LSWT). `energy_unit` is the unit
        of the couplings and `energy_scale_meV` its size, `site_g_tensors` has one g tensor for each site in the order of this
        graph. By default they are those of the specification or of the crystal that the graph comes from.
        """
        from .units import MUB_MEV_PER_T

        energy_unit = coupling_unit(self, energy_unit)
        energy_scale_meV = energy_to_mev(1.0, energy_unit) if energy_scale_meV is None else float(energy_scale_meV)
        noted = noted_g_tensors(self.spec_metadata)
        if site_g_tensors is None and noted is not None and noted.ndim == 3:
            site_g_tensors = noted
        vac_set = set(self.vacancy_sites)
        act = [i for i in range(self.num_sites) if i not in vac_set]
        s_map = {orig: idx for idx, orig in enumerate(act)}
        n_act = len(act)

        g_sites_act: np.ndarray | None = None
        if g_tensor_override is not None:
            g_phys = np.asarray(g_tensor_override, dtype=np.float64).reshape(3, 3)
        elif site_g_tensors is not None:
            g_sites_act = np.asarray(site_g_tensors, dtype=np.float64).reshape(self.num_sites, 3, 3)[act]
            g_phys = np.mean(g_sites_act, axis=0)
        else:
            g_phys = self.moment_g_tensor()

        if field_tesla is not None:
            b_t = np.asarray(field_tesla, dtype=np.float64).reshape(3)
            if g_sites_act is not None:
                h_eff = MUB_MEV_PER_T * np.einsum("a,nab->nb", b_t, g_sites_act)
            else:
                h_base = MUB_MEV_PER_T * (b_t @ g_phys)
                h_eff = np.broadcast_to(h_base[None, :], (n_act, 3)).copy()
        else:
            h_base = energy_scale_meV * self.eff_field_uniform
            h_eff = np.broadcast_to(h_base[None, :], (n_act, 3)).copy()
        for idx_a, orig_i in enumerate(act):
            h_eff[idx_a] += energy_scale_meV * self.local_fields[orig_i]
            if abs(self.pinning_field) > 1.0e-15 and int(self.three_color_labels[orig_i]) == self.pinning_sublattice:
                h_eff[idx_a, 2] += energy_scale_meV * self.pinning_field

        c_bonds = [
            (s_map[u], s_map[v], energy_scale_meV * jm)
            for u, v, jm, _ in self.bonds
            if u in s_map and v in s_map
        ]
        single = self.single_bonds
        return ClassicalSpinLattice(
            n_act,
            c_bonds,
            single_bonds=None if single is None else [(s_map[u], s_map[v], energy_scale_meV * jm, step) for u, v, jm, step in single],
            spin_length=spin_length,
            eff_field_meV=h_eff,
            g_tensor=g_phys,
            g_tensors=g_sites_act,
            site_positions=self.site_positions[act],
            sublattice_labels=self.sublattice_labels[act],
            family=self.label,
            energy_unit=energy_unit,
            energy_scale_meV=energy_scale_meV,
        )

    def to_custom_bonds_json(self) -> List[Dict[str, Any]]:
        """Serializes bonds into compact JSON-safe dicts for `SpinModelSpec.custom_bonds`. Those of a list stay as many as they were."""
        out: List[Dict[str, Any]] = []
        for u, v, jm, kd in self.bonds if self.unit_cell_info is not None else self.listed_bonds:
            out.append(
                {
                    "u": int(u),
                    "v": int(v),
                    "J_tensor": [[float(jm[r, c]) for c in range(3)] for r in range(3)],
                    "kind": str(kd),
                }
            )
        return out

    def to_spec(self, **overrides: Any) -> Any:
        """Wraps this graph into a declarative `SpinModelSpec(family='custom_spin_lattice', ...)`."""
        from .lab import SpinModelSpec

        base: Dict[str, Any] = {
            "family": "custom_spin_lattice",
            "n_sites": self.num_sites,
            "custom_bonds": self.to_custom_bonds_json(),
            "site_positions": self.site_positions.tolist(),
            "sublattice_labels": self.sublattice_labels.tolist(),
            "B_cubic": self.B_field if any(abs(x) > 0.0 for x in self.B_field) else None,
            "mu_b": self.mu_b,
            "vacancy_sites": self.vacancy_sites,
            "pinning_field": self.pinning_field,
            "pinning_sublattice": self.pinning_sublattice,
            "cluster_preset": self.label,
            "boundary": self.spec_metadata.get("boundary"),
            "metadata": self._with_moments(
                {
                    "custom_label": self.label,
                    "three_color_labels": self.three_color_labels.tolist(),
                    "local_fields": self.local_fields.tolist() if float(np.max(np.abs(self.local_fields))) > 0.0 else None,
                    "has_periodic_wrap_multiedges": self.has_periodic_wrap_multiedges,
                    "g_tensor_override": self.g_tensor.tolist() if self.g_tensor_given else None,
                    "unit_cell_info": self.unit_cell_info,
                    "unit_cell_as_made": self.unit_cell_as_made,
                    **{key: note for key, note in self.spec_metadata.items() if key != "boundary"},
                }
            ),
        }
        if "metadata" in overrides:  # notes of the user join those of the lattice
            overrides["metadata"] = {**base["metadata"], **(overrides["metadata"] or {})}
        base.update(overrides)
        return SpinModelSpec.from_dict(base)

    # ------------------------------------------------------------------
    # General 1D/2D/3D Unit-Cell Bravais Supercell Compiler & Crystal Presets
    # ------------------------------------------------------------------

    @classmethod
    def from_unit_cell(
        cls,
        bravais_vectors: Sequence[Sequence[float]],
        sublattice_positions: Sequence[Sequence[float]],
        unit_cell_bonds: Sequence[Tuple[int, int, Sequence[int], Any]],
        *,
        shape: Sequence[int] = (2, 2),
        bc: Sequence[str] | str = "periodic",
        B_field: Sequence[float] = (0.0, 0.0, 0.0),
        g_tensor: np.ndarray | None = None,
        mu_b: float = 1.0,
        vacancy_sites: Sequence[int] = (),
        pinning_field: float = 0.0,
        pinning_sublattice: int = 0,
        optimize_1d_ordering: bool = True,
        label: str = "unit_cell_spin_crystal",
    ) -> "CrystalSpinGraph":
        """
        Compiles an arbitrary 1D/2D/3D Bravais crystal unit cell (`M` sublattices, `D`-dim Bravais vectors)
        into a finite supercell of shape `(L_0, ..., L_{D-1})` with open/periodic boundary conditions per axis.

        Each entry in `unit_cell_bonds` is `(sub_u, sub_v, cell_shift_tuple, j_coupling_or_3x3_or_dict)`
        representing the directed bond `(R, sub_u) -> (R + dR, sub_v)`.

        A periodic bond between equal sublattices whose shift is a multiple of the supercell leads from a site to its own copy. Such bonds are no part
        of the cluster (they would be a constant for spins 1/2). Spin-wave theory, which has the cluster as its magnetic cell, takes them into account.
        """
        a_vecs, taus = (np.atleast_1d(np.asarray(given, dtype=np.float64)) for given in (bravais_vectors, sublattice_positions))
        if not (np.all(np.isfinite(a_vecs)) and np.all(np.isfinite(taus))):
            raise ValueError("bravais_vectors and sublattice_positions must be finite numbers.")
        if a_vecs.ndim == 1:
            a_vecs = a_vecs[None, :]
        a_vecs = positions_of_sites(a_vecs, len(a_vecs), "bravais_vectors")
        if taus.ndim == 1:  # a plain list of numbers, with as many for each sublattice as a vector has
            taus = taus.reshape(-1, a_vecs.shape[1])
        m_sub = len(taus)
        taus = positions_of_sites(taus, m_sub, "sublattice_positions")
        dim_lat, dim_space = len(a_vecs), max(a_vecs.shape[1], taus.shape[1])  # a layer can have positions with a height, and vectors without one
        a_vecs, taus = (np.pad(rows, ((0, 0), (0, dim_space - rows.shape[1]))) for rows in (a_vecs, taus))
        shp = tuple(int(x) for x in shape)
        if len(shp) != dim_lat or any(L < 1 for L in shp) or any(x != L for x, L in zip(shape, shp)):
            raise ValueError(f"shape {tuple(shape)} must match number of Bravais vectors ({dim_lat}) with whole numbers L_k >= 1.")

        bc_norm = tuple("periodic" if wraps else "open" for wraps in _are_periodic(bc, dim_lat))

        # Snake traversal on 2D/3D Bravais cells for locality before optional RCM refinement
        cells: List[Tuple[int, ...]] = []
        if dim_lat == 1:
            cells = [(r0,) for r0 in range(shp[0])]
        elif dim_lat == 2:
            for r0 in range(shp[0]):
                r1_it = range(shp[1]) if (r0 % 2 == 0) else range(shp[1] - 1, -1, -1)
                for r1 in r1_it:
                    cells.append((r0, r1))
        elif dim_lat == 3:
            for r0 in range(shp[0]):
                for r1 in (range(shp[1]) if (r0 % 2 == 0) else range(shp[1] - 1, -1, -1)):
                    for r2 in (range(shp[2]) if ((r0 + r1) % 2 == 0) else range(shp[2] - 1, -1, -1)):
                        cells.append((r0, r1, r2))
        else:
            raise ValueError("from_unit_cell supports 1D, 2D, and 3D Bravais lattices.")

        n_sites = len(cells) * m_sub
        pos = np.zeros((n_sites, dim_space), dtype=np.float64)
        sub_lbl = np.zeros(n_sites, dtype=np.int64)
        cell_map: Dict[Tuple[int, ...], int] = {}
        for c_idx, r_tup in enumerate(cells):
            cell_map[r_tup] = c_idx
            r_vec = np.asarray(r_tup, dtype=np.float64) @ a_vecs
            for s in range(m_sub):
                idx = c_idx * m_sub + s
                pos[idx] = r_vec + taus[s]
                sub_lbl[idx] = s

        compiled_bonds: List[Any] = []
        raw_explicit_bonds: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
        to_own_copies: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
        for sub_u, sub_v, d_r, j_spec in unit_cell_bonds:
            su, sv = int(sub_u), int(sub_v)
            if not (0 <= su < m_sub and 0 <= sv < m_sub):
                raise ValueError(f"A bond of the unit cell joins the sublattices {su} and {sv}, but these are numbered from 0 to {m_sub - 1}.")
            cells_on = np.ravel(np.asarray(d_r, dtype=np.float64))
            if len(cells_on) != dim_lat or not np.all(np.abs(cells_on - np.rint(cells_on)) < 1.0e-6):  # they can be the result of a calculation
                raise ValueError(f"Bond shift {tuple(cells_on.tolist())} must be {dim_lat} whole numbers of cells, one for each Bravais vector.")
            shift = tuple(int(x) for x in np.rint(cells_on))
            _, _, j_mat, kind = parse_spin_bond_entry((0, 1, j_spec))
            dr_vec = np.asarray(shift, dtype=np.float64) @ a_vecs + (taus[sv] - taus[su])
            for r_tup in cells:
                u_site = cell_map[r_tup] * m_sub + su
                target_r: List[int] = []
                valid = True
                for ax in range(dim_lat):
                    nr = r_tup[ax] + shift[ax]
                    if nr < 0 or nr >= shp[ax]:
                        if bc_norm[ax] != "periodic":
                            valid = False
                            break
                        nr %= shp[ax]
                    target_r.append(nr)
                if not valid:
                    continue
                v_site = cell_map[tuple(target_r)] * m_sub + sv
                if u_site == v_site:
                    to_own_copies.append((u_site, v_site, j_mat, dr_vec))
                    continue
                compiled_bonds.append({"u": u_site, "v": v_site, "J_tensor": j_mat, "kind": kind})
                raw_explicit_bonds.append((u_site, v_site, j_mat, dr_vec))

        g_inst = cls(
            n_sites,
            compiled_bonds,
            site_positions=pos,
            sublattice_labels=sub_lbl,
            B_field=B_field,
            g_tensor=g_tensor,
            mu_b=mu_b,
            vacancy_sites=vacancy_sites,
            pinning_field=pinning_field,
            pinning_sublattice=pinning_sublattice,
            optimize_1d_ordering=optimize_1d_ordering,
            label=label,
        )
        info = {
            "bravais_vectors": a_vecs.tolist(),
            "sublattice_positions": taus.tolist(),
            "shape": list(shp),
            "bc": list(bc_norm),
            "cell_coords": [list(r_tup) for r_tup in cells for _ in range(m_sub)],
            "sublattices": list(range(m_sub)) * len(cells),
            "explicit_bonds": [[u_s, v_s, jm.tolist(), dv.tolist()] for u_s, v_s, jm, dv in raw_explicit_bonds],
            "bonds_to_own_copies": [[u_s, v_s, jm.tolist(), dv.tolist()] for u_s, v_s, jm, dv in to_own_copies],
        }
        g_inst._take_unit_cell({"unit_cell_info": info})
        return g_inst

    @classmethod
    def square_j1_j2(
        cls,
        l1: int = 4,
        l2: int = 4,
        *,
        J1: float = 1.0,
        J2: float = 0.5,
        Jz1: float | None = None,
        Jz2: float | None = None,
        Dm_z: float = 0.0,
        bc_x: str = "periodic",
        bc_y: str = "periodic",
        B_field: Sequence[float] = (0.0, 0.0, 0.0),
        optimize_1d_ordering: bool = True,
    ) -> "CrystalSpinGraph":
        """Builds a frustrated 2D `J_1`-`J_2` square lattice (`l1 x l2` sites)."""
        jz1_v = float(J1 if Jz1 is None else Jz1)
        jz2_v = float(J2 if Jz2 is None else Jz2)
        j1_m = np.diag([float(J1), float(J1), jz1_v]) + dm_vector_to_antisymmetric_matrix((0.0, 0.0, Dm_z))
        j2_m = np.diag([float(J2), float(J2), jz2_v])
        uc_bonds: List[Tuple[int, int, Sequence[int], Any]] = [
            (0, 0, (1, 0), {"J_tensor": j1_m, "kind": "nn"}),
            (0, 0, (0, 1), {"J_tensor": j1_m, "kind": "nn"}),
        ]
        if abs(J2) > 1.0e-15 or abs(jz2_v) > 1.0e-15:
            uc_bonds.extend(
                [
                    (0, 0, (1, 1), {"J_tensor": j2_m, "kind": "nnn"}),
                    (0, 0, (1, -1), {"J_tensor": j2_m, "kind": "nnn"}),
                ]
            )
        return cls.from_unit_cell(
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.0, 0.0]],
            uc_bonds,
            shape=(l1, l2),
            bc=(bc_x, bc_y),
            B_field=B_field,
            optimize_1d_ordering=optimize_1d_ordering,
            label=f"square_j1j2_{l1}x{l2}",
        )

    @classmethod
    def maple_leaf_2d(
        cls,
        l1: int = 2,
        l2: int = 1,
        *,
        J_dimer: float = 1.5,
        J_tri: float = 0.4,
        J_hex: float = 0.4,
        bc_x: str = "periodic",
        bc_y: str = "periodic",
        B_field: Sequence[float] = (0.0, 0.0, 0.0),
        optimize_1d_ordering: bool = True,
    ) -> "CrystalSpinGraph":
        """
        Builds the 6-sublattice `z = 5` Archimedian `(3^4.6)` Maple-Leaf lattice (`1/7`-depleted
        triangular lattice, wallpaper group `p6`; exact unit-length NN bonds `|r_ij| == 1`, `8`
        triangles + `1` depleted hexagon per 6-site cell, and Ghosh-Siddharthan-Shastry exact
        product dimer-singlet ground state `E_0 / N = -(3/8) J_dimer` when `J_tri == J_hex == J`
        and `J_dimer >= 2 J`, PRB 106, L180403 [2022]).
        """
        s3 = math.sqrt(3.0)
        # Underlying triangular basis e1 = (1, 0), e2 = (1/2, sqrt(3)/2):
        # sqrt(7) x sqrt(7) Bravais vectors a1 = 2 e1 + e2, a2 = R_{60}(a1) = -e1 + 3 e2 (60 deg, area = 7)
        a1 = [2.5, 0.5 * s3]
        a2 = [0.5, 1.5 * s3]
        taus = [
            [1.0, 0.0],
            [0.5, 0.5 * s3],
            [-0.5, 0.5 * s3],
            [-1.0, 0.0],
            [-0.5, -0.5 * s3],
            [0.5, -0.5 * s3],
        ]
        uc_bonds: List[Tuple[int, int, Sequence[int], Any]] = []
        # 6 intra-cell hexagon perimeter bonds (J_hex, |dr| = 1): degree +2 per site
        for k in range(6):
            uc_bonds.append((k, (k + 1) % 6, (0, 0), {"J": J_hex, "Jz": J_hex, "kind": "hex"}))
        # 3 C6-symmetric disjoint dimer bonds (J_dimer, |dr| = 1): degree +1 per site
        uc_bonds.extend(
            [
                (0, 3, (1, 0), {"J": J_dimer, "Jz": J_dimer, "kind": "dimer"}),
                (1, 4, (0, 1), {"J": J_dimer, "Jz": J_dimer, "kind": "dimer"}),
                (5, 2, (1, -1), {"J": J_dimer, "Jz": J_dimer, "kind": "dimer"}),
            ]
        )
        # 6 inter-cell triangle bonds forming 2 equilateral J_tri triangles/cell (|dr| = 1): degree +2 -> z = 5!
        uc_bonds.extend(
            [
                (0, 2, (1, -1), {"J": J_tri, "Jz": J_tri, "kind": "tri"}),
                (0, 4, (1, 0), {"J": J_tri, "Jz": J_tri, "kind": "tri"}),
                (1, 3, (1, 0), {"J": J_tri, "Jz": J_tri, "kind": "tri"}),
                (1, 5, (0, 1), {"J": J_tri, "Jz": J_tri, "kind": "tri"}),
                (2, 4, (0, 1), {"J": J_tri, "Jz": J_tri, "kind": "tri"}),
                (5, 3, (1, -1), {"J": J_tri, "Jz": J_tri, "kind": "tri"}),
            ]
        )
        return cls.from_unit_cell(
            [a1, a2],
            taus,
            uc_bonds,
            shape=(l1, l2),
            bc=(bc_x, bc_y),
            B_field=B_field,
            optimize_1d_ordering=optimize_1d_ordering,
            label=f"maple_leaf_{l1}x{l2}",
        )

    @classmethod
    def breathing_kagome_2d(
        cls,
        l1: int = 2,
        l2: int = 2,
        *,
        J_up: float = 1.0,
        J_down: float = 0.4,
        Dm_z: float = 0.0,
        bc_x: str = "periodic",
        bc_y: str = "periodic",
        B_field: Sequence[float] = (0.0, 0.0, 0.0),
        optimize_1d_ordering: bool = True,
    ) -> "CrystalSpinGraph":
        """Builds a 2D breathing Kagome lattice with distinct up-triangle `J_up` and down-triangle `J_down`."""
        s3 = math.sqrt(3.0)
        a1 = [1.0, 0.0]
        a2 = [0.5, 0.5 * s3]
        taus = [[0.0, 0.0], [0.5, 0.0], [0.25, 0.25 * s3]]
        ju = np.diag([J_up, J_up, J_up]) + dm_vector_to_antisymmetric_matrix((0.0, 0.0, Dm_z))
        jd = np.diag([J_down, J_down, J_down]) + dm_vector_to_antisymmetric_matrix((0.0, 0.0, Dm_z))
        uc_bonds: List[Tuple[int, int, Sequence[int], Any]] = [
            (0, 1, (0, 0), {"J_tensor": ju, "kind": "up_tri"}),
            (1, 2, (0, 0), {"J_tensor": ju, "kind": "up_tri"}),
            (2, 0, (0, 0), {"J_tensor": ju, "kind": "up_tri"}),
            (1, 0, (1, 0), {"J_tensor": jd, "kind": "down_tri"}),
            (0, 2, (0, -1), {"J_tensor": jd, "kind": "down_tri"}),
            (2, 1, (-1, 1), {"J_tensor": jd, "kind": "down_tri"}),
        ]
        return cls.from_unit_cell(
            [a1, a2],
            taus,
            uc_bonds,
            shape=(l1, l2),
            bc=(bc_x, bc_y),
            B_field=B_field,
            optimize_1d_ordering=optimize_1d_ordering,
            label=f"breathing_kagome_{l1}x{l2}",
        )

    @classmethod
    def breathing_pyrochlore_3d(
        cls,
        l1: int = 1,
        l2: int = 2,
        l3: int = 2,
        *,
        J_A: float = 1.0,
        J_B: float = 0.35,
        bc: Sequence[str] | str = "periodic",
        B_field: Sequence[float] = (0.0, 0.0, 0.0),
        optimize_1d_ordering: bool = True,
    ) -> "CrystalSpinGraph":
        """Builds a 3D 4-sublattice FCC breathing pyrochlore quantum spin lattice (`N = 4 * l1 * l2 * l3`)."""
        a1 = [0.0, 0.5, 0.5]
        a2 = [0.5, 0.0, 0.5]
        a3 = [0.5, 0.5, 0.0]
        taus = [
            [0.0, 0.0, 0.0],
            [0.0, 0.25, 0.25],
            [0.25, 0.0, 0.25],
            [0.25, 0.25, 0.0],
        ]
        uc_bonds: List[Tuple[int, int, Sequence[int], Any]] = [
            # Intra-cell A-tetrahedron
            (0, 1, (0, 0, 0), {"J": J_A, "Jz": J_A, "kind": "tet_A"}),
            (0, 2, (0, 0, 0), {"J": J_A, "Jz": J_A, "kind": "tet_A"}),
            (0, 3, (0, 0, 0), {"J": J_A, "Jz": J_A, "kind": "tet_A"}),
            (1, 2, (0, 0, 0), {"J": J_A, "Jz": J_A, "kind": "tet_A"}),
            (1, 3, (0, 0, 0), {"J": J_A, "Jz": J_A, "kind": "tet_A"}),
            (2, 3, (0, 0, 0), {"J": J_A, "Jz": J_A, "kind": "tet_A"}),
            # Inter-cell B-tetrahedron
            (1, 0, (1, 0, 0), {"J": J_B, "Jz": J_B, "kind": "tet_B"}),
            (2, 0, (0, 1, 0), {"J": J_B, "Jz": J_B, "kind": "tet_B"}),
            (3, 0, (0, 0, 1), {"J": J_B, "Jz": J_B, "kind": "tet_B"}),
            (1, 2, (1, -1, 0), {"J": J_B, "Jz": J_B, "kind": "tet_B"}),
            (1, 3, (1, 0, -1), {"J": J_B, "Jz": J_B, "kind": "tet_B"}),
            (2, 3, (0, 1, -1), {"J": J_B, "Jz": J_B, "kind": "tet_B"}),
        ]
        return cls.from_unit_cell(
            [a1, a2, a3],
            taus,
            uc_bonds,
            shape=(l1, l2, l3),
            bc=bc,
            B_field=B_field,
            optimize_1d_ordering=optimize_1d_ordering,
            label=f"breathing_pyrochlore_{l1}x{l2}x{l3}",
        )


# ============================================================================
# 3. FermionGraphModel — Zero-Overhead BLAS-Kronecker Arbitrary Fermion Graph
# ============================================================================


def _compile_1spin_sector_tables(
    n_orb: int,
    n_part: int,
    hop_bonds: Sequence[Tuple[int, int, float]],
    onsite_pot: np.ndarray,
    same_spin_v: np.ndarray,
    *,
    dense_threshold: int = 2200,
) -> Dict[str, Any]:
    """
    Compiles 1-spin basis bitmasks (`D = comb(n_orb, n_part)`), occupation matrix `Occ` (`D x n_orb`),
    and either an L2-resident dense BLAS matrix `H_1spin` (`D <= dense_threshold`) or vectorized
    sparse `(diag, src, dst, amp)` transitions (`D > dense_threshold`).
    """
    masks = np.array(
        [sum(1 << idx for idx in comb) for comb in combinations(range(n_orb), n_part)],
        dtype=np.int64,
    )
    dim = int(masks.size)
    mask_to_idx: Dict[int, int] = {int(m): idx for idx, m in enumerate(masks)}
    occ = np.zeros((dim, n_orb), dtype=np.float64)
    for o in range(n_orb):
        occ[:, o] = ((masks >> o) & 1).astype(np.float64)

    # Diagonal: sum_i eps_i n_i + sum_{i < j} V_same_{ij} n_i n_j
    # Note: 0.5 * sum_{i != j} V_same_{ij} n_i n_j == 0.5 * sum_k (Occ @ V_same)_k * Occ_k (with zero diag on V_same)
    v_off = same_spin_v.copy()
    np.fill_diagonal(v_off, 0.0)
    diag = occ @ onsite_pot + 0.5 * np.sum((occ @ v_off) * occ, axis=1)

    transitions: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i_raw, j_raw, t_amp in hop_bonds:
        if abs(t_amp) <= 1.0e-15 or i_raw == j_raw:
            continue
        p, q = (int(i_raw), int(j_raw)) if i_raw < j_raw else (int(j_raw), int(i_raw))
        bit_p, bit_q = 1 << p, 1 << q
        between_mask = ((1 << q) - 1) ^ ((1 << (p + 1)) - 1)
        xor_pq = ((masks & bit_p) != 0) ^ ((masks & bit_q) != 0)
        src_idx = np.flatnonzero(xor_pq).astype(np.int64)
        if src_idx.size == 0:
            continue
        src_m = masks[src_idx]
        dst_m = src_m ^ (bit_p | bit_q)
        dst_idx = np.array([mask_to_idx[int(dm)] for dm in dst_m], dtype=np.int64)
        n_between = np.bitwise_count((src_m & between_mask).astype(np.uint64)) & 1
        # Term in H is `-t_amp * (c_p^dag c_q + c_q^dag c_p)`
        vals = np.where(n_between == 1, +float(t_amp), -float(t_amp))
        transitions.append((src_idx, dst_idx, vals))

    dense_h: np.ndarray | None = None
    if dim <= dense_threshold:
        dense_h = np.diag(diag).astype(np.float64)
        for src_idx, dst_idx, vals in transitions:
            dense_h[dst_idx, src_idx] += vals

    return {
        "dim": dim,
        "masks": masks,
        "mask_to_idx": mask_to_idx,
        "occ": occ,
        "diag": diag,
        "transitions": transitions,
        "dense_h": dense_h,
    }


def _build_directed_1p_hop(
    masks: np.ndarray,
    mask_to_idx: Mapping[int, int],
    i_cre: int,
    j_ann: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Directed 1-spin operator `c_{i_cre}^dag c_{j_ann}` (`i_cre != j_ann`) in bitmask basis."""
    bit_c = 1 << int(i_cre)
    bit_a = 1 << int(j_ann)
    valid = ((masks & bit_a) != 0) & ((masks & bit_c) == 0)
    src_idx = np.flatnonzero(valid).astype(np.int64)
    if src_idx.size == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        return empty_i, empty_i, np.zeros(0, dtype=np.float64)
    src_m = masks[src_idx]
    dst_m = (src_m ^ bit_a) | bit_c
    dst_idx = np.array([mask_to_idx[int(dm)] for dm in dst_m], dtype=np.int64)
    lo, hi = (int(i_cre), int(j_ann)) if i_cre < j_ann else (int(j_ann), int(i_cre))
    between_mask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
    n_between = np.bitwise_count((src_m & between_mask).astype(np.uint64)) & 1
    signs = np.where(n_between == 1, -1.0, +1.0)
    return src_idx, dst_idx, signs


class _PenalizedFermionGraphAdapter:
    """Adapter supplying number-penalized Pauli Hamiltonian to `CliffordAugmentedMPS`."""

    def __init__(self, model: "FermionGraphModel", penalty_weight: float) -> None:
        self.P = model.P
        self.l1 = model.P
        self.l2 = 1
        self.jx = 1.0
        self.jy = 1.0
        self.jz = 1.0
        self.hx = 0.0
        self.hy = 0.0
        self.hz = model.hz
        self.allow_lieb_warmup = False
        self.plaquettes: List[List[Tuple[int, str]]] = []
        self._c0, self._h_tab = model.build_pauli_hamiltonian(penalty_weight=penalty_weight)
        self.phys_const, self.phys_table = model.physical_hamiltonian_pauli_table()

    @property
    def const_shift(self) -> float:
        return self._c0

    def hamiltonian_pauli_table(self) -> PauliSumTable:
        return self._h_tab.copy()

    def plaquette_pauli_table(self) -> PauliSumTable:
        return PauliSumTable.from_terms(self.P, [])

    def build_flux_disentangler(self) -> Tuple[List[Any], List[int], List[int]]:
        return [], [], []


class FermionGraphModel(SpecificationNotes):
    r"""
    General Arbitrary-Graph & Multi-Orbital Correlated Fermion Lattice Model:

        H = -\sum_{(i,j),\sigma} t_{ij,\sigma} (c_{i\sigma}^\dagger c_{j\sigma} + \mathrm{h.c.})
            + \sum_{i,\sigma} \varepsilon_{i,\sigma} n_{i\sigma}
            + \sum_i U_i n_{i\uparrow} n_{i\downarrow}
            + \sum_{(i < j)} V_{ij} n_i n_j
            + \sum_{(i < j)} J_{ij} \mathbf{S}_i \cdot \mathbf{S}_j
            + \sum_{(i < j)} J_{ij}^{\mathrm{pair}} (c_{i\uparrow}^\dagger c_{i\downarrow}^\dagger c_{j\downarrow} c_{j\uparrow} + \mathrm{h.c.})
            - h_z \sum_i S_i^z

    Provides:
      - Zero-overhead BLAS-Kronecker `(N_up, N_dn)` (or spinless `N_elec`) sector Lanczos ED
        up to `dim <= 860,000` (with exact `<H^2> - <H>^2` variance, `<S_tot^2>`, spin/charge gaps,
        1-RDM natural-orbital spectrum, and connected density/spin correlations),
      - Optional Reverse Cuthill-McKee orbital ordering minimizing Jordan-Wigner string span,
      - Jordan-Wigner `PauliSumTable` compilation for 12-coset `\mathbb{Z}_2^F` Fermionic `CAMPS`,
        4-coset `U(1)_N` `CAMPS`, `MPS`, `GaussianOrbitalFrame`, and `SectorDecomposition` finite-`T`
        Matsubara Green's functions `G_{ab}(i\omega_n; T)`.
    """

    MAX_SECTOR_ED_DIM: int = 860_000

    def __init__(
        self,
        n_orbitals: int,
        hoppings: Sequence[Any],
        *,
        spinful: bool = True,
        U: float | Sequence[float] = 4.0,
        onsite_potentials: float | Sequence[float] = 0.0,
        density_bonds: Sequence[Tuple[int, int, float]] = (),
        exchange_bonds: Sequence[Tuple[int, int, float]] = (),
        pair_hopping_bonds: Sequence[Tuple[int, int, float]] = (),
        hz: float = 0.0,
        n_up: int | None = None,
        n_down: int | None = None,
        n_elec: int | None = None,
        site_positions: np.ndarray | Sequence[Sequence[float]] | None = None,
        orbital_labels: Sequence[str] | None = None,
        orbital_site_indices: Sequence[int] | None = None,
        orbitals_per_site: int | None = None,
        optimize_1d_ordering: bool = False,
        label: str = "custom_fermion_lattice",
    ) -> None:
        n_orb = int(n_orbitals)
        if n_orb < 2:
            raise ValueError(f"n_orbitals must be >= 2, got {n_orb}")
        self.n_sites = n_orb
        self.n_orbitals = n_orb
        self.spinful = bool(spinful)
        self.P = 2 * n_orb if self.spinful else n_orb
        self.family = "custom_fermion_lattice"
        self.label = str(label)
        self.hz = float(hz) if self.spinful else 0.0

        if isinstance(U, (int, float, np.floating)):
            u_vec = np.full(n_orb, float(U) if self.spinful else 0.0, dtype=np.float64)
        else:
            u_vec = np.asarray(U, dtype=np.float64).reshape(n_orb).copy()
            if not self.spinful:
                u_vec[:] = 0.0

        if isinstance(onsite_potentials, (int, float, np.floating)):
            eps_vec = np.full(n_orb, float(onsite_potentials), dtype=np.float64)
        else:
            eps_vec = np.asarray(onsite_potentials, dtype=np.float64).reshape(n_orb).copy()

        if site_positions is None:
            pos = np.column_stack([np.arange(n_orb, dtype=np.float64), np.zeros(n_orb, dtype=np.float64)])
        else:
            pos = positions_of_sites(site_positions, n_orb)
            pos = np.column_stack([pos, np.zeros(n_orb, dtype=np.float64)]) if np.ndim(site_positions) == 1 else pos.copy()

        orb_lbl = (
            [f"orb_{i}" for i in range(n_orb)]
            if orbital_labels is None
            else [str(x) for x in orbital_labels]
        )

        if orbital_site_indices is not None:
            orb_site_idx = np.asarray(orbital_site_indices, dtype=np.int64).reshape(n_orb).copy()
            n_phys_sites = int(len(np.unique(orb_site_idx)))
            if orbitals_per_site is not None:
                ops_val = int(orbitals_per_site)
                if ops_val < 1:
                    raise ValueError(f"orbitals_per_site must be >= 1, got {ops_val}")
            else:
                ops_val = max(1, int(round(float(n_orb) / float(max(1, n_phys_sites)))))
        elif orbitals_per_site is not None:
            ops_val = int(orbitals_per_site)
            if ops_val < 1 or (n_orb % ops_val) != 0:
                raise ValueError(
                    f"orbitals_per_site={ops_val} must be >= 1 and divide n_orbitals={n_orb}."
                )
            orb_site_idx = np.arange(n_orb, dtype=np.int64) // ops_val
            n_phys_sites = n_orb // ops_val
        else:
            orb_site_idx = np.arange(n_orb, dtype=np.int64)
            n_phys_sites = n_orb
            ops_val = 1

        # Normalize hoppings `(u < v, t_up, t_dn)` where `H_hop = -t * c_u^dag c_v - conj(t) * c_v^dag c_u`
        def _parse_hop_amp(val: Any) -> float | complex:
            if isinstance(val, (list, tuple)) and len(val) == 2:
                z = complex(float(val[0]), float(val[1]))
            else:
                z = complex(val)
            return float(z.real) if abs(z.imag) <= 1.0e-15 else z

        hop_acc: Dict[Tuple[int, int], Tuple[float | complex, float | complex]] = {}
        for h_ent in map(without_empty_keys, hoppings):
            if isinstance(h_ent, Mapping):
                if not {"t", "t_up", "t_down"} & {*h_ent}:
                    raise ValueError(f"The hopping {dict(h_ent)} has no amplitude 't'.")
                u_r, v_r = int(h_ent["u"]), int(h_ent["v"])
                tu = _parse_hop_amp(h_ent.get("t_up", h_ent.get("t", 0.0)))
                td = _parse_hop_amp(h_ent.get("t_down", h_ent.get("t", tu)))
            else:
                seq = list(h_ent)
                if len(seq) not in (3, 4):
                    raise ValueError(f"The hopping {h_ent!r} is not (u, v, t) or (u, v, t_up, t_down).")
                u_r, v_r = int(seq[0]), int(seq[1])
                tu = _parse_hop_amp(seq[2])
                td = _parse_hop_amp(seq[3]) if len(seq) >= 4 else tu
            if not (0 <= u_r < n_orb and 0 <= v_r < n_orb):
                raise ValueError(f"Hopping ({u_r}, {v_r}) out of range [0, {n_orb})")
            if tu != td and (u_r == v_r or not self.spinful):
                raise ValueError(
                    f"The entry {h_ent!r} of the hoppings differs for the two spins; "
                    + ("the potential of an orbital has one value for both." if self.spinful else "these fermions have no spin.")
                )
            if u_r == v_r:
                if isinstance(tu, complex):
                    raise ValueError(f"The entry {h_ent!r} of the hoppings is the potential of an orbital, which must be real.")
                eps_vec[u_r] -= tu
                continue
            if u_r < v_r:
                key = (u_r, v_r)
                tu_c, td_c = tu, td
            else:
                key = (v_r, u_r)
                tu_c = float(tu) if isinstance(tu, float) else np.conj(tu)
                td_c = float(td) if isinstance(td, float) else np.conj(td)
            otu, otd = hop_acc.get(key, (0.0, 0.0))
            hop_acc[key] = (_parse_hop_amp(otu + tu_c), _parse_hop_amp(otd + td_c))

        v_acc: Dict[Tuple[int, int], float] = {}
        for v_ent in map(without_empty_keys, density_bonds):
            if isinstance(v_ent, Mapping):
                u_r, v_r, vv = int(v_ent["u"]), int(v_ent["v"]), float(v_ent.get("V", 0.0))
            else:
                u_r, v_r, vv = int(v_ent[0]), int(v_ent[1]), float(v_ent[2])
            if u_r == v_r or abs(vv) <= 1.0e-15:
                continue
            key = (min(u_r, v_r), max(u_r, v_r))
            v_acc[key] = v_acc.get(key, 0.0) + vv

        j_acc: Dict[Tuple[int, int], float] = {}
        p_acc: Dict[Tuple[int, int], float] = {}
        if self.spinful:
            for j_ent in map(without_empty_keys, exchange_bonds):
                if isinstance(j_ent, Mapping):
                    u_r, v_r, jv = int(j_ent["u"]), int(j_ent["v"]), float(j_ent.get("J", 0.0))
                else:
                    u_r, v_r, jv = int(j_ent[0]), int(j_ent[1]), float(j_ent[2])
                if u_r == v_r or abs(jv) <= 1.0e-15:
                    continue
                key = (min(u_r, v_r), max(u_r, v_r))
                j_acc[key] = j_acc.get(key, 0.0) + jv
            for p_ent in map(without_empty_keys, pair_hopping_bonds):
                if isinstance(p_ent, Mapping):
                    u_r, v_r = int(p_ent["u"]), int(p_ent["v"])
                    pv = float(p_ent.get("J_pair", p_ent.get("J", 0.0)))
                else:
                    u_r, v_r, pv = int(p_ent[0]), int(p_ent[1]), float(p_ent[2])
                if u_r == v_r or abs(pv) <= 1.0e-15:
                    continue
                key = (min(u_r, v_r), max(u_r, v_r))
                p_acc[key] = p_acc.get(key, 0.0) + pv

        all_edges = sorted(set(hop_acc.keys()) | set(v_acc.keys()) | set(j_acc.keys()) | set(p_acc.keys()))
        if optimize_1d_ordering and all_edges:
            mps_to_orig, orig_to_mps, bw_stats = reverse_cuthill_mckee_order(n_orb, all_edges)
            if bw_stats["reordered"] > 0.5:
                u_vec = u_vec[mps_to_orig]
                eps_vec = eps_vec[mps_to_orig]
                pos = pos[mps_to_orig]
                orb_lbl = [orb_lbl[int(i)] for i in mps_to_orig]
                orb_site_idx = orb_site_idx[mps_to_orig]
                new_hops: Dict[Tuple[int, int], Tuple[float | complex, float | complex]] = {}
                for (u, v), (tu_v, td_v) in hop_acc.items():
                    un, vn = int(orig_to_mps[u]), int(orig_to_mps[v])
                    if un < vn:
                        new_hops[(un, vn)] = (tu_v, td_v)
                    else:
                        new_hops[(vn, un)] = (
                            float(tu_v) if isinstance(tu_v, float) else np.conj(tu_v),
                            float(td_v) if isinstance(td_v, float) else np.conj(td_v),
                        )
                hop_acc = new_hops
                v_acc = {
                    (min(int(orig_to_mps[u]), int(orig_to_mps[v])), max(int(orig_to_mps[u]), int(orig_to_mps[v]))): val
                    for (u, v), val in v_acc.items()
                }
                j_acc = {
                    (min(int(orig_to_mps[u]), int(orig_to_mps[v])), max(int(orig_to_mps[u]), int(orig_to_mps[v]))): val
                    for (u, v), val in j_acc.items()
                }
                p_acc = {
                    (min(int(orig_to_mps[u]), int(orig_to_mps[v])), max(int(orig_to_mps[u]), int(orig_to_mps[v]))): val
                    for (u, v), val in p_acc.items()
                }
            self.mps_to_orig = mps_to_orig
            self.orig_to_mps = orig_to_mps
            self.bandwidth_stats = bw_stats
        else:
            ident = np.arange(n_orb, dtype=np.int64)
            bw = graph_1d_bandwidth_stats(n_orb, all_edges)
            self.mps_to_orig = ident
            self.orig_to_mps = ident.copy()
            self.bandwidth_stats = {
                "max_span_before": bw["max_span"],
                "max_span_after": bw["max_span"],
                "mean_span_before": bw["mean_span"],
                "mean_span_after": bw["mean_span"],
                "reordered": 0.0,
            }

        self.U_onsite = u_vec
        self.onsite_potentials = eps_vec
        self.site_positions = pos
        self.orbital_labels = orb_lbl
        self.orbital_site_indices: np.ndarray = orb_site_idx
        self.n_physical_sites: int = int(n_phys_sites)
        self.orbitals_per_site: int = int(ops_val)
        self.twist_phases: Tuple[float, ...] = ()
        self.hop_bonds: List[Tuple[int, int, float | complex, float | complex]] = [
            (u, v, tu, td)
            for (u, v), (tu, td) in sorted(hop_acc.items())
            if max(abs(tu), abs(td)) > 1.0e-15
        ]
        self.has_complex_hoppings: bool = any(
            abs(np.imag(tu)) > 1.0e-15 or abs(np.imag(td)) > 1.0e-15 for _, _, tu, td in self.hop_bonds
        )
        self.density_bonds: List[Tuple[int, int, float]] = [
            (u, v, vv) for (u, v), vv in sorted(v_acc.items()) if abs(vv) > 1.0e-15
        ]
        self.exchange_bonds: List[Tuple[int, int, float]] = [
            (u, v, jv) for (u, v), jv in sorted(j_acc.items()) if abs(jv) > 1.0e-15
        ]
        self.pair_hopping_bonds: List[Tuple[int, int, float]] = [
            (u, v, pv) for (u, v), pv in sorted(p_acc.items()) if abs(pv) > 1.0e-15
        ]

        if self.spinful:
            if n_up is not None and n_down is not None:
                self.n_up = int(n_up)
                self.n_down = int(n_down)
                if n_elec is not None and self.n_up + self.n_down != int(n_elec):
                    raise ValueError(
                        f"Inconsistent (n_up, n_down, n_elec)=({self.n_up}, {self.n_down}, {int(n_elec)})"
                    )
            elif n_up is not None and n_elec is not None:
                self.n_up = int(n_up)
                self.n_down = int(n_elec) - self.n_up
            elif n_down is not None and n_elec is not None:
                self.n_down = int(n_down)
                self.n_up = int(n_elec) - self.n_down
            elif n_up is not None or n_down is not None:
                raise ValueError(
                    "Partial spin-sector specification (only n_up or only n_down without n_elec) is ambiguous; "
                    "specify both n_up and n_down, or specify n_elec."
                )
            elif n_elec is not None:
                ne = int(n_elec)
                self.n_up = (ne + 1) // 2
                self.n_down = ne // 2
            else:
                self.n_up = n_orb // 2
                self.n_down = n_orb // 2
            if not (0 <= self.n_up <= n_orb and 0 <= self.n_down <= n_orb):
                raise ValueError(f"Invalid (n_up, n_down)=({self.n_up}, {self.n_down}) for n_orbitals={n_orb}")
            self.n_elec = self.n_up + self.n_down
        else:
            self.n_elec = int((n_orb // 2) if n_elec is None else n_elec)
            if not (0 <= self.n_elec <= n_orb):
                raise ValueError(f"Invalid n_elec={self.n_elec} for n_orbitals={n_orb}")
            self.n_up = self.n_elec
            self.n_down = 0

        # Duck-typing attributes expected by CliffordAugmentedMPS / lab.py
        self.l1 = self.P
        self.l2 = 1
        self.allow_lieb_warmup = False
        self.plaquettes: List[List[Tuple[int, str]]] = []
        self._phys_pauli_cache: Tuple[float, PauliSumTable] | None = None

    @property
    def sector_dimension(self) -> int:
        if self.spinful:
            return math.comb(self.n_orbitals, self.n_up) * math.comb(self.n_orbitals, self.n_down)
        return math.comb(self.n_orbitals, self.n_elec)

    @property
    def filling(self) -> float:
        return self.n_elec / float(self.n_orbitals)

    @property
    def hole_doping(self) -> float:
        return (1.0 if self.spinful else 0.5) - self.filling

    @property
    def target_fermion_parity(self) -> int:
        return -1 if (self.n_elec & 1) else 1

    def mode_index(self, orb: int, spin: int = 0) -> int:
        return (2 * int(orb) + int(spin)) if self.spinful else int(orb)

    # ------------------------------------------------------------------
    # Jordan-Wigner PauliSumTable Compilation
    # ------------------------------------------------------------------

    def physical_hamiltonian_pauli_table(self) -> Tuple[float, PauliSumTable]:
        """Compiles `(const_shift, H_offdiag_pauli_table)` under orbital-interleaved Jordan-Wigner."""
        if self._phys_pauli_cache is not None:
            return self._phys_pauli_cache[0], self._phys_pauli_cache[1].copy()

        c0 = 0.0
        terms: List[Tuple[float, List[Tuple[int, str]]]] = []

        def _add_n_n(q1: int, q2: int, coeff: float) -> None:
            nonlocal c0
            # n_q1 n_q2 = (1 - Z_q1)(1 - Z_q2) / 4
            c0 += 0.25 * coeff
            terms.append((-0.25 * coeff, [(q1, "z")]))
            terms.append((-0.25 * coeff, [(q2, "z")]))
            terms.append((+0.25 * coeff, [(min(q1, q2), "z"), (max(q1, q2), "z")]))

        def _add_complex_hop_pauli(q_u: int, q_v: int, t_amp: float | complex) -> None:
            nonlocal c0
            tr = float(np.real(t_amp))
            ti = float(np.imag(t_amp))
            if abs(tr) > 1.0e-15:
                dc, dt = fermion_monomial_hermitian_pauli_terms(
                    self.P, [(q_u, True), (q_v, False)], coeff=-2.0 * tr
                )
                c0 += dc
                terms.extend(dt)
            if abs(ti) > 1.0e-15:
                # -t_im * (i c_u^dag c_v - i c_v^dag c_u): in JW (q_u < q_v),
                # i c_u^dag c_v - i c_v^dag c_u = 0.5 * Z_{q_u+1} ... Z_{q_v-1} * (Y_{q_u} X_{q_v} - X_{q_u} Y_{q_v})
                lo, hi = (q_u, q_v) if q_u < q_v else (q_v, q_u)
                sgn_dir = 1.0 if q_u < q_v else -1.0
                mid_z = [(q_m, "z") for q_m in range(lo + 1, hi)]
                w_im = -0.5 * ti * sgn_dir
                terms.append((+w_im, [(lo, "y"), *mid_z, (hi, "x")]))
                terms.append((-w_im, [(lo, "x"), *mid_z, (hi, "y")]))

        if self.spinful:
            for u, v, tu, td in self.hop_bonds:
                for s_i, t_amp in ((0, tu), (1, td)):
                    if abs(t_amp) > 1.0e-15:
                        _add_complex_hop_pauli(2 * u + s_i, 2 * v + s_i, t_amp)
            for i in range(self.n_orbitals):
                eu = float(self.onsite_potentials[i]) - 0.5 * self.hz
                ed = float(self.onsite_potentials[i]) + 0.5 * self.hz
                if abs(eu) > 1.0e-15:
                    c0 += 0.5 * eu
                    terms.append((-0.5 * eu, [(2 * i, "z")]))
                if abs(ed) > 1.0e-15:
                    c0 += 0.5 * ed
                    terms.append((-0.5 * ed, [(2 * i + 1, "z")]))
                ui = float(self.U_onsite[i])
                if abs(ui) > 1.0e-15:
                    _add_n_n(2 * i, 2 * i + 1, ui)

            for u, v, vv in self.density_bonds:
                for su in (0, 1):
                    for sv in (0, 1):
                        _add_n_n(2 * u + su, 2 * v + sv, vv)

            for u, v, jv in self.exchange_bonds:
                # J S_u . S_v = (J/4)(n_{u,up}-n_{u,dn})(n_{v,up}-n_{v,dn}) - (J/2)(c_{u,up}^dag c_{v,up} c_{v,dn}^dag c_{u,dn} + h.c.)
                c_zz = 0.25 * jv
                _add_n_n(2 * u, 2 * v, +c_zz)
                _add_n_n(2 * u + 1, 2 * v + 1, +c_zz)
                _add_n_n(2 * u, 2 * v + 1, -c_zz)
                _add_n_n(2 * u + 1, 2 * v, -c_zz)
                dc_sf, dt_sf = fermion_monomial_hermitian_pauli_terms(
                    self.P,
                    [(2 * u, True), (2 * v, False), (2 * v + 1, True), (2 * u + 1, False)],
                    coeff=-1.0 * jv,
                )
                c0 += dc_sf
                terms.extend(dt_sf)

            for u, v, pv in self.pair_hopping_bonds:
                # J_pair * (c_{u,up}^dag c_{u,dn}^dag c_{v,dn} c_{v,up} + h.c.)
                dc_ph, dt_ph = fermion_monomial_hermitian_pauli_terms(
                    self.P,
                    [(2 * u, True), (2 * u + 1, True), (2 * v + 1, False), (2 * v, False)],
                    coeff=2.0 * pv,
                )
                c0 += dc_ph
                terms.extend(dt_ph)
        else:
            for u, v, tu, _ in self.hop_bonds:
                if abs(tu) > 1.0e-15:
                    _add_complex_hop_pauli(u, v, tu)
            for i in range(self.n_orbitals):
                ei = float(self.onsite_potentials[i])
                if abs(ei) > 1.0e-15:
                    c0 += 0.5 * ei
                    terms.append((-0.5 * ei, [(i, "z")]))
            for u, v, vv in self.density_bonds:
                _add_n_n(u, v, vv)

        h_tab = deduplicate_pauli_terms(self.P, terms)
        self._phys_pauli_cache = (c0, h_tab)
        return c0, h_tab.copy()

    def build_pauli_hamiltonian(self, *, penalty_weight: float = 0.0) -> Tuple[float, PauliSumTable]:
        """Returns `(const_shift, H + penalty_weight * ((N_up - n_up)^2 + (N_dn - n_dn)^2))`."""
        c0, h_phys = self.physical_hamiltonian_pauli_table()
        lam = float(penalty_weight)
        if lam <= 1.0e-15:
            return c0, h_phys

        terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        sw = h_phys.signed_weights()
        for m in range(h_phys.num_terms):
            ops: List[Tuple[int, str]] = []
            for q in range(self.P):
                xb, zb = int(h_phys.x_bits[m, q]), int(h_phys.z_bits[m, q])
                if xb == 1 and zb == 0:
                    ops.append((q, "x"))
                elif xb == 0 and zb == 1:
                    ops.append((q, "z"))
                elif xb == 1 and zb == 1:
                    ops.append((q, "y"))
            terms.append((float(sw[m]), ops))

        def _add_channel_number_penalty(qubits: Sequence[int], n_targ: int) -> None:
            nonlocal c0
            # N = sum_{q in qubits} (1 - Z_q)/2 = (M/2) - (1/2) sum_q Z_q
            # (N - n_targ)^2 = ((M/2 - n_targ) - 0.5 sum_q Z_q)^2
            delta = 0.5 * float(len(qubits)) - float(n_targ)
            c0 += lam * (delta * delta + 0.25 * float(len(qubits)))
            if abs(delta) > 1.0e-15:
                for q in qubits:
                    terms.append((-lam * delta, [(q, "z")]))
            for idx_a in range(len(qubits)):
                for idx_b in range(idx_a + 1, len(qubits)):
                    terms.append((0.5 * lam, [(qubits[idx_a], "z"), (qubits[idx_b], "z")]))

        if self.spinful:
            _add_channel_number_penalty([2 * i for i in range(self.n_orbitals)], self.n_up)
            _add_channel_number_penalty([2 * i + 1 for i in range(self.n_orbitals)], self.n_down)
        else:
            _add_channel_number_penalty(list(range(self.n_orbitals)), self.n_elec)

        return c0, deduplicate_pauli_terms(self.P, terms)

    # ------------------------------------------------------------------
    # Zero-Overhead BLAS-Kronecker Canonical Sector Lanczos ED
    # ------------------------------------------------------------------

    def _solve_sector_lanczos(
        self,
        nu: int,
        nd: int,
        *,
        k_states: int = 1,
        max_iter: int = 200,
        tol: float = 1.0e-12,
        seed: int = 42,
    ) -> Tuple[List[float], List[np.ndarray], Callable[[np.ndarray], np.ndarray], Dict[str, Any]]:
        """Solves `k_states` lowest eigenstates in `(nu, nd)` (or spinless `nu`) sector via BLAS-Kronecker Lanczos."""
        n_orb = self.n_orbitals
        if not self.spinful:
            v_same = np.zeros((n_orb, n_orb), dtype=np.float64)
            for u, v, vv in self.density_bonds:
                v_same[u, v] += vv
                v_same[v, u] += vv
            hops_1 = [(u, v, tu) for u, v, tu, _ in self.hop_bonds]
            t_up = _compile_1spin_sector_tables(n_orb, nu, hops_1, self.onsite_potentials, v_same)
            dim = int(t_up["dim"])
            if dim > self.MAX_SECTOR_ED_DIM:
                raise ValueError(f"Sector dim {dim:,d} exceeds MAX_SECTOR_ED_DIM={self.MAX_SECTOR_ED_DIM:,d}")

            def matvec_sl(v: np.ndarray) -> np.ndarray:
                if t_up["dense_h"] is not None:
                    return t_up["dense_h"] @ v
                y = t_up["diag"] * v
                for s_i, d_i, amp in t_up["transitions"]:
                    y[d_i] += amp * v[s_i]
                return y

            if dim <= 64:
                h_d = t_up["dense_h"]
                assert h_d is not None
                ew, ev = np.linalg.eigh(h_d)
                k = min(k_states, dim)
                return [float(ew[i]) for i in range(k)], [ev[:, i].copy() for i in range(k)], matvec_sl, {"up": t_up}

            evals, evecs = self._run_real_lanczos(dim, matvec_sl, k_states=k_states, max_iter=max_iter, tol=tol, seed=seed)
            return evals, evecs, matvec_sl, {"up": t_up}

        v_same = np.zeros((n_orb, n_orb), dtype=np.float64)
        w_cross = np.diag(self.U_onsite).astype(np.float64)
        for u, v, vv in self.density_bonds:
            v_same[u, v] += vv
            v_same[v, u] += vv
            w_cross[u, v] += vv
            w_cross[v, u] += vv
        for u, v, jv in self.exchange_bonds:
            v_same[u, v] += 0.25 * jv
            v_same[v, u] += 0.25 * jv
            w_cross[u, v] -= 0.25 * jv
            w_cross[v, u] -= 0.25 * jv

        eps_up = self.onsite_potentials - 0.5 * self.hz
        eps_dn = self.onsite_potentials + 0.5 * self.hz
        hops_u = [(u, v, tu) for u, v, tu, _ in self.hop_bonds]
        hops_d = [(u, v, td) for u, v, _, td in self.hop_bonds]

        t_up = _compile_1spin_sector_tables(n_orb, nu, hops_u, eps_up, v_same)
        t_dn = _compile_1spin_sector_tables(n_orb, nd, hops_d, eps_dn, v_same)
        du, dd = int(t_up["dim"]), int(t_dn["dim"])
        dim = du * dd
        if dim > self.MAX_SECTOR_ED_DIM:
            raise ValueError(f"Sector dim {dim:,d} ({du} x {dd}) exceeds MAX_SECTOR_ED_DIM={self.MAX_SECTOR_ED_DIM:,d}")

        d_cross = (t_up["occ"] @ w_cross) @ t_dn["occ"].T  # (du, dd)

        sf_ops: List[Tuple[float, Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
        for u, v, jv in self.exchange_bonds:
            # -(J/2) * (c_{u,up}^dag c_{v,up} * c_{v,dn}^dag c_{u,dn} + c_{v,up}^dag c_{u,up} * c_{u,dn}^dag c_{v,dn})
            up_uv = _build_directed_1p_hop(t_up["masks"], t_up["mask_to_idx"], u, v)
            dn_vu = _build_directed_1p_hop(t_dn["masks"], t_dn["mask_to_idx"], v, u)
            if up_uv[0].size > 0 and dn_vu[0].size > 0:
                sf_ops.append((-0.5 * jv, up_uv, dn_vu))
            up_vu = _build_directed_1p_hop(t_up["masks"], t_up["mask_to_idx"], v, u)
            dn_uv = _build_directed_1p_hop(t_dn["masks"], t_dn["mask_to_idx"], u, v)
            if up_vu[0].size > 0 and dn_uv[0].size > 0:
                sf_ops.append((-0.5 * jv, up_vu, dn_uv))

        for u, v, pv in self.pair_hopping_bonds:
            # +J_pair * (c_{u,up}^dag c_{u,dn}^dag c_{v,dn} c_{v,up} + h.c.)
            # = +J_pair * ((c_{u,up}^dag c_{v,up})(c_{u,dn}^dag c_{v,dn}) + (c_{v,up}^dag c_{u,up})(c_{v,dn}^dag c_{u,dn}))
            up_uv = _build_directed_1p_hop(t_up["masks"], t_up["mask_to_idx"], u, v)
            dn_uv = _build_directed_1p_hop(t_dn["masks"], t_dn["mask_to_idx"], u, v)
            if up_uv[0].size > 0 and dn_uv[0].size > 0:
                sf_ops.append((+pv, up_uv, dn_uv))
            up_vu = _build_directed_1p_hop(t_up["masks"], t_up["mask_to_idx"], v, u)
            dn_vu = _build_directed_1p_hop(t_dn["masks"], t_dn["mask_to_idx"], v, u)
            if up_vu[0].size > 0 and dn_vu[0].size > 0:
                sf_ops.append((+pv, up_vu, dn_vu))

        hu_dense = t_up["dense_h"]
        hd_dense_T = None if t_dn["dense_h"] is None else np.ascontiguousarray(t_dn["dense_h"].T)

        def matvec_sp(vec: np.ndarray) -> np.ndarray:
            x = vec.reshape(du, dd)
            y = d_cross * x
            if hu_dense is not None:
                y = y + (hu_dense @ x)
            else:
                y = y + t_up["diag"][:, None] * x
                for s_i, d_i, amp in t_up["transitions"]:
                    y[d_i, :] += amp[:, None] * x[s_i, :]
            if hd_dense_T is not None:
                y = y + (x @ hd_dense_T)
            else:
                y = y + x * t_dn["diag"][None, :]
                for s_i, d_i, amp in t_dn["transitions"]:
                    y[:, d_i] += x[:, s_i] * amp[None, :]
            for coeff, (su, du_i, sgu), (sd, dd_i, sgd) in sf_ops:
                sub = x[su, :][:, sd]
                upd = (coeff * sgu)[:, None] * sub * sgd[None, :]
                y[np.ix_(du_i, dd_i)] += upd
            return y.reshape(-1)

        if dim <= 64:
            h_full = np.column_stack([matvec_sp(np.eye(dim, dtype=np.float64)[:, k]) for k in range(dim)])
            h_full = 0.5 * (h_full + h_full.T)
            ew, ev = np.linalg.eigh(h_full)
            k = min(k_states, dim)
            return [float(ew[i]) for i in range(k)], [ev[:, i].copy() for i in range(k)], matvec_sp, {"up": t_up, "dn": t_dn}

        evals, evecs = self._run_real_lanczos(dim, matvec_sp, k_states=k_states, max_iter=max_iter, tol=tol, seed=seed)
        return evals, evecs, matvec_sp, {"up": t_up, "dn": t_dn}

    @staticmethod
    def _run_real_lanczos(
        dim: int,
        matvec: Any,
        *,
        k_states: int = 1,
        max_iter: int = 200,
        tol: float = 1.0e-12,
        seed: int = 42,
    ) -> Tuple[List[float], List[np.ndarray]]:
        found_e: List[float] = []
        found_v: List[np.ndarray] = []
        k_req = min(int(k_states), dim)

        for st_i in range(k_req):
            rng = np.random.default_rng(int(seed) + 1009 * st_i)
            v0 = rng.standard_normal(dim)
            for u in found_v:
                v0 -= float(np.dot(u, v0)) * u
            nrm0 = float(np.linalg.norm(v0))
            if nrm0 < 1.0e-14:
                break
            v0 /= nrm0

            m_steps = min(int(max_iter), dim - len(found_v))
            if m_steps <= 0:
                break
            v_basis = np.zeros((m_steps, dim), dtype=np.float64)
            alphas = np.zeros(m_steps, dtype=np.float64)
            betas = np.zeros(m_steps, dtype=np.float64)
            v_basis[0] = v0
            prev_e = float("inf")
            k_used = m_steps

            for j in range(m_steps):
                w = matvec(v_basis[j])
                if j > 0:
                    w -= betas[j - 1] * v_basis[j - 1]
                aj = float(np.dot(v_basis[j], w))
                alphas[j] = aj
                w -= aj * v_basis[j]
                ov = v_basis[: j + 1] @ w
                w -= ov @ v_basis[: j + 1]
                for u in found_v:
                    w -= float(np.dot(u, w)) * u
                bj = float(np.linalg.norm(w))
                if (j >= 10 and (j % 5 == 0)) or bj < 1.0e-13 or j == m_steps - 1:
                    t_mat = np.diag(alphas[: j + 1])
                    if j > 0:
                        ib = np.arange(j)
                        t_mat[ib, ib + 1] = betas[:j]
                        t_mat[ib + 1, ib] = betas[:j]
                    te, tv = np.linalg.eigh(t_mat)
                    cur_e = float(te[0])
                    res_est = bj * abs(float(tv[j, 0]))
                    if bj < 1.0e-13 or (res_est < tol and abs(cur_e - prev_e) < tol) or j == m_steps - 1:
                        k_used = j + 1
                        break
                    prev_e = cur_e
                if j + 1 < m_steps:
                    betas[j] = bj
                    v_basis[j + 1] = w / bj

            t_mat = np.diag(alphas[:k_used])
            if k_used > 1:
                ib = np.arange(k_used - 1)
                t_mat[ib, ib + 1] = betas[: k_used - 1]
                t_mat[ib + 1, ib] = betas[: k_used - 1]
            te, tv = np.linalg.eigh(t_mat)
            psi = tv[:, 0] @ v_basis[:k_used]
            for u in found_v:
                psi -= float(np.dot(u, psi)) * u
            psi /= float(np.linalg.norm(psi))
            found_e.append(float(te[0]))
            found_v.append(psi)

        if len(found_v) >= 2:
            # Rayleigh-Ritz polish across found subspace
            k_f = len(found_v)
            v_mat = np.column_stack(found_v)
            hv_mat = np.column_stack([matvec(v) for v in found_v])
            h_sub = 0.5 * (v_mat.T @ hv_mat + hv_mat.T @ v_mat)
            ew_s, ev_s = np.linalg.eigh(h_sub)
            vecs_new = v_mat @ ev_s
            found_e = [float(ew_s[i]) for i in range(k_f)]
            found_v = [vecs_new[:, i] / float(np.linalg.norm(vecs_new[:, i])) for i in range(k_f)]

        return found_e, found_v

    def _to_cpp_fermion_graph_engine(self) -> Any | None:
        cpp_mod = _get_graph_camps_cpp()
        if cpp_mod is None or self.P > 256:
            return None
        hops_cpp = [(int(u), int(v), complex(tu), complex(td)) for u, v, tu, td in self.hop_bonds]
        dens_cpp = [(int(u), int(v), float(vv)) for u, v, vv in self.density_bonds]
        exch_cpp = [(int(u), int(v), float(jv)) for u, v, jv in self.exchange_bonds]
        pair_cpp = [(int(u), int(v), float(pv)) for u, v, pv in self.pair_hopping_bonds]
        return cpp_mod.FermionGraphCampsCpp(
            n_orbitals=int(self.n_orbitals),
            spinful=bool(self.spinful),
            hop_bonds=hops_cpp,
            u_onsite=[float(x) for x in self.U_onsite],
            onsite_potentials=[float(x) for x in self.onsite_potentials],
            density_bonds=dens_cpp,
            exchange_bonds=exch_cpp,
            pair_hopping_bonds=pair_cpp,
            hz=float(self.hz),
            n_up=int(self.n_up),
            n_down=int(self.n_down),
            n_elec=int(self.n_elec),
            orig_to_mps=[int(x) for x in self.orig_to_mps],
        )

    def charge_components(self) -> List[List[int]]:
        """Groups of orbitals connected by hoppings or pair hoppings; the electron number of each group is conserved."""
        from .lattice_graph_components import charge_components

        return charge_components(self)

    def solve_charge_components(self, **kwargs: Any) -> Dict[str, Any]:
        """
        Ground state of a model whose charge components are decoupled: each component is solved in the
        particle-number sectors near its share and the distribution of the lowest total energy is
        selected (see `equipoise.lattice_graph_components.solve_charge_components`).
        """
        from .lattice_graph_components import solve_charge_components

        return solve_charge_components(self, **kwargs)

    def exact_sector_ed(
        self,
        *,
        compute_gap: bool = True,
        compute_charge_gap: bool = False,
        compute_pair_corr: bool = False,
        seed: int = 42,
        use_cpp: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes canonical BLAS-Kronecker Lanczos ED on the arbitrary fermion graph. If hoppings do not
        connect all orbitals, the result lists the `charge_components` and the electron number the
        ground state puts on each (`component_electron_numbers`).
        """
        from .lattice_graph_components import annotate_result

        res = self._exact_sector_ed_impl(
            compute_gap=compute_gap, compute_charge_gap=compute_charge_gap, compute_pair_corr=compute_pair_corr, seed=seed, use_cpp=use_cpp
        )
        return annotate_result(self, res, fixed_distribution=False)

    def _exact_sector_ed_impl(
        self,
        *,
        compute_gap: bool = True,
        compute_charge_gap: bool = False,
        compute_pair_corr: bool = False,
        seed: int = 42,
        use_cpp: bool = False,
    ) -> Dict[str, Any]:
        eng = self._to_cpp_fermion_graph_engine() if (bool(use_cpp) and self.n_orbitals <= 62) else None
        if eng is not None and self.sector_dimension <= self.MAX_SECTOR_ED_DIM:
            raw = dict(
                eng.exact_sector_ed(
                    compute_gap=bool(compute_gap),
                    compute_charge_gap=bool(compute_charge_gap),
                    compute_pair_corr=bool(compute_pair_corr),
                    seed=int(seed),
                )
            )
            for k_arr in ("orbital_occupancies", "orbital_spin_z", "orbital_double_occupancies", "natural_orbital_occupancies"):
                if k_arr in raw and isinstance(raw[k_arr], np.ndarray):
                    raw[k_arr] = raw[k_arr].tolist()
            for k_mat in ("spin_corr_matrix", "pair_onsite_swave_conn_matrix"):
                if k_mat in raw and isinstance(raw[k_mat], np.ndarray):
                    raw[k_mat] = raw[k_mat].tolist()
            raw["mps_bandwidth_stats"] = self.bandwidth_stats
            raw["backend"] = "cpp20_eigen_kronecker_fermion_graph_lanczos"
            return raw

        if self.has_complex_hoppings:
            raise ValueError(
                "Pure-Python FermionGraphModel.exact_sector_ed requires real hoppings; build equipoise_cpp for complex-gauge Wannier ED."
            )
        t0 = time.perf_counter()
        k_req = 2 if (compute_gap and self.sector_dimension >= 2) else 1
        evals, evecs, matvec, tabs = self._solve_sector_lanczos(
            self.n_up, self.n_down, k_states=k_req, seed=seed
        )
        e0 = float(evals[0])
        psi0 = evecs[0]
        h_psi0 = matvec(psi0)
        variance = max(0.0, float(np.dot(h_psi0, h_psi0)) - e0 * e0)
        intra_gap = float(evals[1] - evals[0]) if len(evals) >= 2 else None

        n_orb = self.n_orbitals
        inv_perm = self.orig_to_mps  # orig -> mps index

        if self.spinful:
            t_up, t_dn = tabs["up"], tabs["dn"]
            du, dd = int(t_up["dim"]), int(t_dn["dim"])
            x0 = psi0.reshape(du, dd)
            prob_up = np.sum(x0 * x0, axis=1)  # (du,)
            prob_dn = np.sum(x0 * x0, axis=0)  # (dd,)
            n_up_mps = prob_up @ t_up["occ"]
            n_dn_mps = prob_dn @ t_dn["occ"]
            dbl_mps = np.einsum("u,ui,uv,vi->i", np.ones(du), t_up["occ"], x0 * x0, t_dn["occ"])

            # 1-RDM rho_up[i, j] = <c_{i,up}^dag c_{j,up}> for natural-orbital spectrum
            rho_up = np.diag(n_up_mps).astype(np.float64)
            rho_dn = np.diag(n_dn_mps).astype(np.float64)
            for i in range(n_orb):
                for j in range(i + 1, n_orb):
                    su, du_i, sgu = _build_directed_1p_hop(t_up["masks"], t_up["mask_to_idx"], i, j)
                    if su.size > 0:
                        val_u = float(np.sum((sgu[:, None] * x0[su, :]) * x0[du_i, :]))
                        rho_up[i, j] = rho_up[j, i] = val_u
                    sd, dd_i, sgd = _build_directed_1p_hop(t_dn["masks"], t_dn["mask_to_idx"], i, j)
                    if sd.size > 0:
                        val_d = float(np.sum((x0[:, sd] * sgd[None, :]) * x0[:, dd_i]))
                        rho_dn[i, j] = rho_dn[j, i] = val_d

            nat_occ = np.sort(np.linalg.eigvalsh(rho_up + rho_dn))[::-1]

            # Exact <S_tot^2> = <S_z^2> + (1/2)<S_+ S_- + S_- S_+>
            sz_val = 0.5 * float(self.n_up - self.n_down)
            # S_- |Psi> maps (nu, nd) -> (nu - 1, nd + 1) or directly via <S_+ S_-> = sum_{i,j} <c_{i,up}^dag c_{i,dn} c_{j,dn}^dag c_{j,up}>:
            # = N_up - sum_i <n_{i,up} n_{i,dn}> - sum_{i != j} <c_{i,up}^dag c_{j,up} c_{j,dn}^dag c_{i,dn}>
            cross_sf = 0.0
            for i in range(n_orb):
                for j in range(i + 1, n_orb):
                    su, du_i, sgu = _build_directed_1p_hop(t_up["masks"], t_up["mask_to_idx"], i, j)
                    sd, dd_i, sgd = _build_directed_1p_hop(t_dn["masks"], t_dn["mask_to_idx"], j, i)
                    if su.size > 0 and sd.size > 0:
                        sub = x0[su, :][:, sd]
                        tgt = x0[du_i, :][:, dd_i]
                        cross_sf += 2.0 * float(np.sum(((sgu[:, None] * sub) * sgd[None, :]) * tgt))
            s_plus_s_minus = float(self.n_up) - float(np.sum(dbl_mps)) - cross_sf
            s_tot_sq = sz_val * (sz_val - 1.0) + s_plus_s_minus

            spin_gap: float | None = None
            if compute_gap and abs(self.hz) < 1.0e-14 and self.n_up == self.n_down and self.n_up < n_orb and self.n_down >= 1:
                sec_t = math.comb(n_orb, self.n_up + 1) * math.comb(n_orb, self.n_down - 1)
                if 1 <= sec_t <= self.MAX_SECTOR_ED_DIM:
                    ev_t, _, _, _ = self._solve_sector_lanczos(self.n_up + 1, self.n_down - 1, k_states=1, seed=seed + 37)
                    diff_sg = float(ev_t[0]) - e0
                    spin_gap = 0.0 if abs(diff_sg) < 1.0e-12 else diff_sg

            charge_gap: float | None = None
            if compute_charge_gap and self.n_up < n_orb and self.n_up >= 1:
                ev_p, _, _, _ = self._solve_sector_lanczos(self.n_up + 1, self.n_down, k_states=1, seed=seed + 71)
                ev_m, _, _, _ = self._solve_sector_lanczos(self.n_up - 1, self.n_down, k_states=1, seed=seed + 97)
                charge_gap = float(ev_p[0] + ev_m[0] - 2.0 * e0)

            n_up_orig = n_up_mps[inv_perm]
            n_dn_orig = n_dn_mps[inv_perm]
            dbl_orig = dbl_mps[inv_perm]
            return {
                "energy": e0,
                "energy_per_site": e0 / float(n_orb),
                "energy_per_spin": e0 / float(self.P),
                "gap": intra_gap,
                "spin_gap": spin_gap,
                "mott_charge_gap": charge_gap,
                "energy_variance": variance,
                "fermion_parity": float(self.target_fermion_parity),
                "particle_number_variance": 0.0,
                "n_elec_expectation": float(self.n_elec),
                "total_spin_s2": max(0.0, s_tot_sq),
                "double_occupancy_mean": float(np.mean(dbl_orig)),
                "orbital_occupancies": (n_up_orig + n_dn_orig).tolist(),
                "orbital_spin_z": (0.5 * (n_up_orig - n_dn_orig)).tolist(),
                "orbital_double_occupancies": dbl_orig.tolist(),
                "natural_orbital_occupancies": nat_occ.tolist(),
                "sector_dimension": self.sector_dimension,
                "mps_bandwidth_stats": self.bandwidth_stats,
                "elapsed_s": time.perf_counter() - t0,
            }

        # Spinless case
        t_up = tabs["up"]
        occ_mps = (psi0 * psi0) @ t_up["occ"]
        occ_orig = occ_mps[inv_perm]
        return {
            "energy": e0,
            "energy_per_site": e0 / float(n_orb),
            "energy_per_spin": e0 / float(self.P),
            "gap": intra_gap,
            "energy_variance": variance,
            "fermion_parity": float(self.target_fermion_parity),
            "particle_number_variance": 0.0,
            "n_elec_expectation": float(self.n_elec),
            "orbital_occupancies": occ_orig.tolist(),
            "sector_dimension": self.sector_dimension,
            "mps_bandwidth_stats": self.bandwidth_stats,
            "elapsed_s": time.perf_counter() - t0,
        }

    # ------------------------------------------------------------------
    # 12-Coset Z_2^F / 4-Coset U(1)_N Fermionic CAMPS & DMRG
    # ------------------------------------------------------------------

    def _build_canonical_seed_mps(self, chi_max: int, rng: np.random.Generator) -> List[np.ndarray]:
        """
        Builds a diversified rank-`K` parity-graded initial MPS strictly inside `(n_up, n_down)`
        (or spinless `n_elec`) so 2-site DMRG never stagnates on distance-2 spinful hops while
        preserving global `Z_2^F` fermion parity to `< 10^-14`.
        """
        k_states = min(max(3, int(chi_max)), 8)
        bitstrings: List[np.ndarray] = []
        for k_i in range(k_states):
            bs = np.zeros(self.P, dtype=np.uint8)
            if self.spinful:
                if k_i == 0:
                    up_s = [int(round((m + 0.5) * self.n_orbitals / max(1, self.n_up) - 0.5)) % self.n_orbitals for m in range(self.n_up)]
                    up_set = list(dict.fromkeys(up_s + list(range(self.n_orbitals))))[: self.n_up]
                    dn_set = list(dict.fromkeys([self.n_orbitals - 1 - x for x in up_set] + list(range(self.n_orbitals))))[: self.n_down]
                else:
                    up_set = rng.choice(self.n_orbitals, size=self.n_up, replace=False).tolist() if self.n_up > 0 else []
                    dn_set = rng.choice(self.n_orbitals, size=self.n_down, replace=False).tolist() if self.n_down > 0 else []
                for s in up_set:
                    bs[2 * int(s)] = 1
                for s in dn_set:
                    bs[2 * int(s) + 1] = 1
            else:
                el_set = rng.choice(self.n_orbitals, size=self.n_elec, replace=False).tolist() if self.n_elec > 0 else []
                for s in el_set:
                    bs[int(s)] = 1
            bitstrings.append(bs)

        amps = rng.normal(size=k_states) + 0.3j * rng.normal(size=k_states)
        amps[0] = 1.5 + 0.0j
        amps /= float(np.linalg.norm(amps))
        cum_par = np.array([np.cumsum(bs, dtype=np.int64) & 1 for bs in bitstrings], dtype=np.int64)

        tensors: List[np.ndarray] = []
        for q in range(self.P):
            dl = 1 if q == 0 else k_states
            dr = 1 if q == self.P - 1 else k_states
            ten = np.zeros((dl, 2, dr), dtype=np.complex128)
            for k_i, bs in enumerate(bitstrings):
                occ_b = int(bs[q])
                rl = 0 if q == 0 else k_i
                rr = 0 if q == self.P - 1 else k_i
                ten[rl, occ_b, rr] += amps[k_i] if q == 0 else 1.0
                if dl > 1 and dr > 1:
                    tp = int(cum_par[k_i, q])
                    partners = [kp for kp in range(dr) if kp != rr and int(cum_par[kp, q]) == tp]
                    if partners:
                        ten[rl, occ_b, partners[k_i % len(partners)]] += 0.02 * (rng.normal() + 0.5j * rng.normal())
            tensors.append(ten)

        for q in range(self.P - 1):
            dl, _, dr = tensors[q].shape
            u_m, sv, vh = np.linalg.svd(tensors[q].reshape(dl * 2, dr), full_matrices=False)
            rk = max(1, min(int(chi_max), len(sv)))
            tensors[q] = u_m[:, :rk].reshape(dl, 2, rk)
            tensors[q + 1] = np.tensordot(np.diag(sv[:rk]) @ vh[:rk, :], tensors[q + 1], axes=([1], [0]))
        tensors[-1] /= max(1.0e-15, float(np.linalg.norm(tensors[-1])))
        return tensors

    def run_camps(
        self,
        *,
        method: str = "camps",
        chi_max: int = 24,
        n_sweeps: int = 8,
        n_trials: int = 2,
        penalty_weight: float | None = None,
        compute_variance: bool = True,
        compute_magic: bool = False,
        compute_pair_corr: bool = False,
        seed: int = 42,
        use_cpp: bool = False,
    ) -> Dict[str, Any]:
        """
        Runs 12-coset `Z_2^F` Fermionic CAMPS (`'camps'`), 4-coset `U(1)_N` (`'camps_u1'`), or `'mps'`.

        If hoppings do not connect all orbitals, the electron number of each connected group is conserved
        and the result is the lowest state of the distribution of the starting state only. The result
        then carries `charge_components`, `component_electron_numbers` and `charge_component_warning`,
        and a `ChargeComponentWarning` is issued; use `solve_charge_components` for decoupled groups.
        """
        from .lattice_graph_components import annotate_result

        res = self._run_camps_impl(
            method=method, chi_max=chi_max, n_sweeps=n_sweeps, n_trials=n_trials, penalty_weight=penalty_weight,
            compute_variance=compute_variance, compute_magic=compute_magic, compute_pair_corr=compute_pair_corr, seed=seed, use_cpp=use_cpp,
        )
        return annotate_result(self, res, fixed_distribution=True)

    def _run_camps_impl(
        self,
        *,
        method: str = "camps",
        chi_max: int = 24,
        n_sweeps: int = 8,
        n_trials: int = 2,
        penalty_weight: float | None = None,
        compute_variance: bool = True,
        compute_magic: bool = False,
        compute_pair_corr: bool = False,
        seed: int = 42,
        use_cpp: bool = False,
    ) -> Dict[str, Any]:
        m_norm = method.strip().lower()
        if m_norm in ("mps", "fermionic_mps", "dmrg"):
            cpp_mode = 0
            base_mode = "mps"
            cosets = None
        elif m_norm in ("camps_u1", "fermionic_camps_u1"):
            cpp_mode = 1
            base_mode = "camps"
            cosets = CL2_U1_NUMBER_CONSERVING_COSETS
        else:
            cpp_mode = 2
            base_mode = "camps"
            cosets = CL2_PARITY_EVEN_FERMION_COSETS

        eng = self._to_cpp_fermion_graph_engine() if bool(use_cpp) else None
        if eng is not None:
            raw = dict(
                eng.run_camps(
                    chi_max=int(chi_max),
                    n_sweeps=int(n_sweeps),
                    mode=cpp_mode,
                    penalty_weight=(-1.0 if penalty_weight is None else float(penalty_weight)),
                    seed=int(seed),
                    n_trials=int(n_trials),
                    compute_variance=bool(compute_variance),
                    compute_magic=bool(compute_magic),
                    compute_pair_corr=bool(compute_pair_corr),
                )
            )
            for k_arr in ("orbital_occupancies", "orbital_spin_z", "orbital_double_occupancies", "natural_orbital_occupancies"):
                if k_arr in raw and isinstance(raw[k_arr], np.ndarray):
                    raw[k_arr] = raw[k_arr].tolist()
            for k_mat in ("spin_corr_matrix", "pair_onsite_swave_conn_matrix"):
                if k_mat in raw and isinstance(raw[k_mat], np.ndarray):
                    raw[k_mat] = raw[k_mat].tolist()
            raw["mps_bandwidth_stats"] = self.bandwidth_stats
            raw["backend"] = (
                "cpp20_eigen_fermion_graph_dmrg"
                if cpp_mode == 0
                else ("cpp20_eigen_4coset_u1_fermion_graph_camps" if cpp_mode == 1 else "cpp20_eigen_12coset_fermion_graph_camps")
            )
            return raw

        t0 = time.perf_counter()

        pot_span = (
            float(np.max(self.onsite_potentials) - np.min(self.onsite_potentials))
            if self.onsite_potentials.size > 0
            else 0.0
        )
        max_scale = max(
            1.0,
            float(np.max(np.abs(self.U_onsite))),
            float(np.max(np.abs(self.onsite_potentials))) if self.onsite_potentials.size > 0 else 0.0,
            pot_span,
            abs(float(self.hz)),
            max((max(abs(tu), abs(td)) for _, _, tu, td in self.hop_bonds), default=1.0),
            max((abs(vv) for _, _, vv in self.density_bonds), default=0.0),
            max((abs(jv) for _, _, jv in self.exchange_bonds), default=0.0),
            max((abs(pv) for _, _, pv in self.pair_hopping_bonds), default=0.0),
        )
        lam = float(6.0 * max_scale if penalty_weight is None else penalty_weight)
        adapter = _PenalizedFermionGraphAdapter(self, penalty_weight=lam)
        c0_phys, h_phys = self.physical_hamiltonian_pauli_table()

        best_e_pen = float("inf")
        best_slv: CliffordAugmentedMPS | None = None
        best_rr: Dict[str, Any] = {}

        for tr in range(max(1, int(n_trials))):
            tr_rng = np.random.default_rng(int(seed) + 997 * tr)
            init_mps = self._build_canonical_seed_mps(int(chi_max), tr_rng)
            slv = CliffordAugmentedMPS(
                adapter,
                chi_max=int(chi_max),
                mode=base_mode,
                use_flux_init=False,
                cosets=cosets,
                init_tensors=init_mps,
                seed=int(seed) + 997 * tr,
            )
            rr = slv.run(n_sweeps=int(n_sweeps))
            e_pen = adapter.const_shift + float(rr["energy"])
            if e_pen < best_e_pen:
                best_e_pen = e_pen
                best_slv = slv
                best_rr = rr

        assert best_slv is not None
        def _exp_tab(tab: PauliSumTable) -> float:
            if tab.num_terms == 0:
                return 0.0
            return float(np.sum(best_slv.measure_pauli_table(tab)))

        e_phys = c0_phys + _exp_tab(h_phys)

        # Fermion parity <(-1)^N> = <prod_q Z_q> and <N> = sum_q (1 - <Z_q>) / 2
        par_tab = PauliSumTable.from_terms(self.P, [(1.0, [(q, "z") for q in range(self.P)])])
        f_parity = _exp_tab(par_tab)
        z_tab = PauliSumTable.from_terms(self.P, [(-0.5, [(q, "z")]) for q in range(self.P)])
        n_exp = 0.5 * float(self.P) + _exp_tab(z_tab)

        var_phys: float | None = None
        if compute_variance and h_phys.num_terms <= 1600:
            from .jkgamma import build_pauli_table_squared

            c_sq, h_sq = build_pauli_table_squared(h_phys)
            e_h0 = e_phys - c0_phys
            var_phys = max(0.0, float(c_sq + _exp_tab(h_sq) - e_h0 * e_h0))

        return {
            "energy": e_phys,
            "energy_per_site": e_phys / float(self.n_orbitals),
            "energy_per_spin": e_phys / float(self.P),
            "penalized_energy": best_e_pen,
            "energy_variance": var_phys,
            "half_cut_entropy": float(best_rr.get("mps_half_cut_entropy", best_rr.get("half_cut_entropy", 0.0))),
            "max_bond_entropy": float(best_rr.get("mps_max_entropy", best_rr.get("max_entropy", 0.0))),
            "max_bond_dim_used": int(best_rr.get("max_bond_dim_used", chi_max)),
            "disentangle_moves": int(best_rr.get("disentangle_moves", 0)),
            "fermion_parity": f_parity,
            "n_elec_expectation": n_exp,
            "particle_number_variance": max(0.0, (best_e_pen - e_phys) / max(1.0e-12, lam)),
            "mps_bandwidth_stats": self.bandwidth_stats,
            "backend": (
                "python_fermion_graph_dmrg"
                if cpp_mode == 0
                else ("python_4coset_u1_fermion_graph_camps" if cpp_mode == 1 else "python_12coset_fermion_graph_camps")
            ),
            "elapsed_s": time.perf_counter() - t0,
        }

    @classmethod
    def scan_parameter_stm(
        cls,
        point_builder: Callable[[float], "FermionGraphModel"],
        param_name: str,
        values: Sequence[float],
        *,
        method: str = "camps",
        chi_max: int = 24,
        n_sweeps: int = 8,
        n_trials: int = 2,
        coop_rounds: int = 1,
        penalty_weight: float | None = None,
        compute_variance: bool = True,
        compute_magic: bool = False,
        compute_pair_corr: bool = False,
        seed: int = 42,
        use_cpp: bool = True,
    ) -> Dict[str, Any]:
        """Lock-free `kamestm` cooperative multi-point CAMPS / DMRG scan across arbitrary `FermionGraphModel` trajectories."""
        vals = [float(v) for v in values]
        graphs = [point_builder(v) for v in vals]
        m_norm = method.strip().lower()
        cpp_mode = 0 if m_norm in ("mps", "fermionic_mps", "dmrg") else (1 if m_norm in ("camps_u1", "fermionic_camps_u1") else 2)
        cpp_mod = _get_graph_camps_cpp() if bool(use_cpp) else None
        if cpp_mod is not None and all(g.P <= 256 for g in graphs):
            cpp_models = [g._to_cpp_fermion_graph_engine() for g in graphs]
            with scoped_solver_run(action="scan_parameter", family="custom_fermion_lattice", solver=f"fermion_graph_{m_norm}_kamestm") as (run_node, _top):
                raw = dict(
                    cpp_mod.FermionGraphCampsCpp.scan_models_stm(
                        param_name=str(param_name),
                        values=np.asarray(vals, dtype=np.float64),
                        models=cpp_models,
                        chi_max=int(chi_max),
                        n_sweeps=int(n_sweeps),
                        mode=cpp_mode,
                        penalty_weight=(-1.0 if penalty_weight is None else float(penalty_weight)),
                        n_trials=int(n_trials),
                        coop_rounds=int(coop_rounds),
                        compute_variance=bool(compute_variance),
                        compute_magic=bool(compute_magic),
                        compute_pair_corr=bool(compute_pair_corr),
                        seed=int(seed),
                    )
                )
                res_list: List[Dict[str, Any]] = []
                for g_i, r_i in zip(graphs, raw["results"]):
                    d_i = dict(r_i)
                    for k_arr in ("orbital_occupancies", "orbital_spin_z", "orbital_double_occupancies", "natural_orbital_occupancies"):
                        if k_arr in d_i and isinstance(d_i[k_arr], np.ndarray):
                            d_i[k_arr] = d_i[k_arr].tolist()
                    for k_mat in ("spin_corr_matrix", "pair_onsite_swave_conn_matrix"):
                        if k_mat in d_i and isinstance(d_i[k_mat], np.ndarray):
                            d_i[k_mat] = d_i[k_mat].tolist()
                    d_i["mps_bandwidth_stats"] = g_i.bandwidth_stats
                    res_list.append(d_i)
                raw["results"] = res_list
                raw["backend"] = "cpp20_kamestm_fermion_graph_camps"
                if _top:
                    run_node.mark_completed({"param_name": str(param_name), "stm_commits": int(raw["stm_commits"])})
                return raw

        t0 = time.perf_counter()
        res_py = [
            g.run_camps(
                method=method,
                chi_max=chi_max,
                n_sweeps=n_sweeps,
                n_trials=n_trials,
                penalty_weight=penalty_weight,
                compute_variance=compute_variance,
                compute_magic=compute_magic,
                compute_pair_corr=compute_pair_corr,
                seed=int(seed) + 37 * idx,
                use_cpp=False,
            )
            for idx, g in enumerate(graphs)
        ]
        return {
            "param_name": str(param_name),
            "values": np.asarray(vals, dtype=np.float64),
            "results": res_py,
            "energies": np.array([r["energy"] for r in res_py], dtype=np.float64),
            "energies_per_spin": np.array([r["energy_per_spin"] for r in res_py], dtype=np.float64),
            "half_cut_entropies": np.array([r["half_cut_entropy"] for r in res_py], dtype=np.float64),
            "stm_commits": 0,
            "coop_improvements": 0,
            "backend": "python_fermion_graph_camps",
            "wall_time_s": time.perf_counter() - t0,
        }

    @classmethod
    def from_wannier_cluster(
        cls,
        wtb: Any,
        kernel: Any | None = None,
        *,
        shape: Sequence[int] = (2, 2),
        bc: Sequence[str] | str = "periodic",
        twist_phases: Sequence[float] | None = None,
        hubbard_u: float | Sequence[float] | None = None,
        density: float | None = None,
        n_up: int | None = None,
        n_down: int | None = None,
        n_elec: int | None = None,
        hz: float = 0.0,
        shift_fermi: bool = True,
        optimize_1d_ordering: bool = True,
        label: str | None = None,
    ) -> "FermionGraphModel":
        """
        Compiles a `(WannierTightBinding, InteractionKernel)` tight-binding and interaction model
        onto a finite 1D/2D/3D cluster `shape` for C++20 CAMPS / DMRG / Kronecker Sector Lanczos ED.
        """
        if bool(getattr(wtb, "spinor", False)):
            raise ValueError("Spinor Wannier Hamiltonians are not supported by spin-collinear FermionGraphModel.")

        shp_raw = tuple(int(x) for x in shape)
        if not (1 <= len(shp_raw) <= 3) or any(x < 1 for x in shp_raw):
            raise ValueError(f"shape must have 1 to 3 positive dimensions, got {shape!r}")
        dim_in = len(shp_raw)
        shp3 = shp_raw + (1,) * (3 - dim_in)

        bc3 = tuple("periodic" if wraps else "open" for wraps in (*_are_periodic(bc, dim_in), False, False)[:3])

        if twist_phases is None:
            phi3 = (0.0, 0.0, 0.0)
        else:
            tp_seq = [float(x) for x in twist_phases]
            if len(tp_seq) != dim_in:
                raise ValueError(f"twist_phases {twist_phases!r} must match len(shape) == {dim_in}")
            phi3 = tuple(tp_seq[ax] if ax < dim_in else 0.0 for ax in range(3))
            for ax in range(dim_in):
                if abs(phi3[ax]) > 1.0e-15 and bc3[ax] != "periodic":
                    raise ValueError(
                        f"twist_phases[{ax}]={phi3[ax]:g} requires periodic boundary conditions along axis {ax}."
                    )

        r_vecs = np.asarray(wtb.r_vectors, dtype=np.int64).reshape(-1, 3)
        h_r = np.asarray(wtb.h_r_meV, dtype=np.complex128) / np.asarray(wtb.ndegen, dtype=np.float64)[:, None, None]
        scale_h = max(float(np.max(np.abs(h_r))), 1.0e-300)
        for ax in range(dim_in, 3):
            out_ax = (r_vecs[:, ax] != 0) & (np.max(np.abs(h_r), axis=(1, 2)) > 1.0e-12 * scale_h)
            if bool(np.any(out_ax)):
                ax_name = ("x", "y", "z")[ax]
                raise ValueError(
                    f"wtb has nonzero R_{ax_name} != 0 hoppings outside {dim_in}D shape={shp_raw!r}; "
                    f"pass at least a {ax + 1}D shape."
                )

        # Snake traversal across 3D cells for initial 1D MPS locality before optional RCM refinement
        cells: List[Tuple[int, int, int]] = []
        for r0 in range(shp3[0]):
            r1_it = range(shp3[1]) if (r0 % 2 == 0) else range(shp3[1] - 1, -1, -1)
            for r1 in r1_it:
                r2_it = range(shp3[2]) if ((r0 + r1) % 2 == 0) else range(shp3[2] - 1, -1, -1)
                for r2 in r2_it:
                    cells.append((r0, r1, r2))
        cell_map = {c: idx for idx, c in enumerate(cells)}
        n_cells = len(cells)
        m_orb = int(wtb.num_wann)
        n_orb = n_cells * m_orb

        def _shift_cell_with_wrap(
            c_tup: Tuple[int, int, int], dr: Sequence[int]
        ) -> Tuple[int, Tuple[int, int, int]] | None:
            tgt: List[int] = []
            wraps: List[int] = []
            for ax in range(3):
                d_ax = int(dr[ax]) if ax < len(dr) else 0
                nr = c_tup[ax] + d_ax
                if nr < 0 or nr >= shp3[ax]:
                    if bc3[ax] != "periodic":
                        return None
                    w_ax = nr // shp3[ax]
                    nr = nr - w_ax * shp3[ax]
                else:
                    w_ax = 0
                tgt.append(nr)
                wraps.append(w_ax)
            return cell_map[(tgt[0], tgt[1], tgt[2])], (wraps[0], wraps[1], wraps[2])

        def _shift_cell(c_tup: Tuple[int, int, int], dr: Sequence[int]) -> int | None:
            res = _shift_cell_with_wrap(c_tup, dr)
            return None if res is None else res[0]

        # Assemble exact Hermitian 1-body cluster matrix H_1 (accumulating periodic multi-edges and Bloch twist phases)
        e_shift = float(getattr(wtb, "fermi_energy_meV", 0.0)) if shift_fermi else 0.0
        h1 = np.zeros((n_orb, n_orb), dtype=np.complex128)
        for c_idx, c_tup in enumerate(cells):
            for r_i in range(r_vecs.shape[0]):
                rv = r_vecs[r_i]
                shifted = _shift_cell_with_wrap(c_tup, (int(rv[0]), int(rv[1]), int(rv[2])))
                if shifted is None:
                    continue
                t_cell, (w0, w1, w2) = shifted
                phase_arg = w0 * phi3[0] + w1 * phi3[1] + w2 * phi3[2]
                blk = h_r[r_i] if abs(phase_arg) <= 1.0e-15 else (h_r[r_i] * np.exp(1j * phase_arg))
                u0, v0 = c_idx * m_orb, t_cell * m_orb
                h1[u0 : u0 + m_orb, v0 : v0 + m_orb] += blk
        h1 = 0.5 * (h1 + h1.conj().T)
        if e_shift != 0.0:
            h1 -= e_shift * np.eye(n_orb, dtype=np.complex128)

        onsite_eps = np.real(np.diag(h1)).astype(np.float64)
        hops_list: List[Tuple[int, int, float | complex]] = []
        for u in range(n_orb):
            for v in range(u + 1, n_orb):
                t_uv = -h1[u, v]
                if abs(t_uv) > 1.0e-14:
                    hops_list.append((u, v, float(t_uv.real) if abs(t_uv.imag) <= 1.0e-14 else complex(t_uv)))

        # Extract local Hubbard / Kanamori and inter-site V / J interactions from InteractionKernel
        if kernel is not None and hubbard_u is not None:
            raise ValueError(
                "Pass either `kernel` or `hubbard_u`, not both (combine Hubbard U and intersite terms into one InteractionKernel)."
            )
        if kernel is None and hubbard_u is not None:
            from .fluctuation_pairing import hubbard_kernel

            kern = hubbard_kernel(wtb.orbital_site_indices, hubbard_u)
        else:
            kern = kernel

        u_cell = np.zeros(m_orb, dtype=np.float64)
        cell_dens_pairs: List[Tuple[int, int, float]] = []
        cell_exch_pairs: List[Tuple[int, int, float]] = []
        cell_pair_hops: List[Tuple[int, int, float]] = []
        intersite_db: List[Tuple[int, int, Tuple[int, ...], float]] = []
        intersite_eb: List[Tuple[int, int, Tuple[int, ...], float]] = []

        if kern is not None:
            pb = kern.pairs
            us_loc = np.asarray(kern.u_spin, dtype=np.complex128)
            uc_loc = np.asarray(kern.u_charge, dtype=np.complex128)
            ub_loc = np.asarray(kern.u_bare, dtype=np.complex128)
            pair_lookup = {(int(pb.first[p]), int(pb.second[p])): p for p in range(pb.size)}

            for a in range(m_orb):
                pa = pair_lookup.get((a, a))
                if pa is not None:
                    u_aa = us_loc[pa, pa]
                    if abs(u_aa.imag) > 1.0e-10:
                        raise ValueError(f"Non-Hermitian diagonal Hubbard U on orbital {a}: {u_aa!r}")
                    u_cell[a] = float(u_aa.real)

            # Audit & extract 2-orbital Kanamori terms (U'_ab, J_H, J_pair) and guard against 3/4-orbital terms
            for ip in range(pb.size):
                a1, b1 = int(pb.first[ip]), int(pb.second[ip])
                for iq in range(pb.size):
                    c1, d1 = int(pb.first[iq]), int(pb.second[iq])
                    u_cbad = us_loc[ip, iq]
                    u_cbda = 0.5 * (uc_loc[ip, iq] + us_loc[ip, iq])
                    if max(abs(u_cbad), abs(u_cbda)) <= 1.0e-11:
                        continue
                    distinct = {a1, b1, c1, d1}
                    if len(distinct) > 2 or max(abs(u_cbad.imag), abs(u_cbda.imag)) > 1.0e-10:
                        raise ValueError(
                            "InteractionKernel contains complex or >=3-orbital off-diagonal Coulomb terms outside "
                            "the real Hubbard/Kanamori (density + spin-exchange + pair-hopping) Hamiltonian space; "
                            "rotate to a real Kanamori gauge before building FermionGraphModel."
                        )

            for a in range(m_orb):
                for b in range(a + 1, m_orb):
                    paa = pair_lookup.get((a, a))
                    pbb = pair_lookup.get((b, b))
                    pab = pair_lookup.get((a, b))
                    pba = pair_lookup.get((b, a))
                    u_prime = 0.0
                    j_hund = 0.0
                    j_pair = 0.0
                    if pbb is not None and paa is not None:
                        u_prime = float(np.real(0.5 * (uc_loc[pbb, paa] + us_loc[pbb, paa])))
                        j_hund = float(np.real(us_loc[pbb, paa]))
                    elif pab is not None:
                        u_prime = float(np.real(us_loc[pab, pab]))
                        j_hund = float(np.real(0.5 * (uc_loc[pab, pab] + us_loc[pab, pab])))
                    if pba is not None and pab is not None:
                        j_pair = float(np.real(us_loc[pba, pab]))
                    v_eff = u_prime - 0.5 * j_hund
                    j_spin_eff = -2.0 * j_hund
                    if abs(v_eff) > 1.0e-14:
                        cell_dens_pairs.append((a, b, v_eff))
                    if abs(j_spin_eff) > 1.0e-14:
                        cell_exch_pairs.append((a, b, j_spin_eff))
                    if abs(j_pair) > 1.0e-14:
                        cell_pair_hops.append((a, b, j_pair))

            # Verify that the extracted real Hubbard/Kanamori parameters reproduce (u_spin, u_charge, u_bare) identically
            u4_rec = np.zeros((m_orb, m_orb, m_orb, m_orb), dtype=np.complex128)
            for a in range(m_orb):
                u4_rec[a, a, a, a] = u_cell[a]
            v_map = {(a, b): vv for a, b, vv in cell_dens_pairs}
            j_map = {(a, b): jv for a, b, jv in cell_exch_pairs}
            p_map = {(a, b): pv for a, b, pv in cell_pair_hops}
            for a in range(m_orb):
                for b in range(a + 1, m_orb):
                    jh_ab = -0.5 * j_map.get((a, b), 0.0)
                    up_ab = v_map.get((a, b), 0.0) + 0.5 * jh_ab
                    jp_ab = p_map.get((a, b), 0.0)
                    u4_rec[a, b, a, b] = up_ab
                    u4_rec[b, a, b, a] = up_ab
                    u4_rec[a, b, b, a] = jh_ab
                    u4_rec[b, a, a, b] = jh_ab
                    u4_rec[a, a, b, b] = jp_ab
                    u4_rec[b, b, a, a] = jp_ab
            us_rec = np.zeros_like(us_loc)
            uc_rec = np.zeros_like(uc_loc)
            ub_rec = np.zeros_like(ub_loc)
            for ip in range(pb.size):
                a1, b1 = int(pb.first[ip]), int(pb.second[ip])
                for iq in range(pb.size):
                    c1, d1 = int(pb.first[iq]), int(pb.second[iq])
                    us_rec[ip, iq] = u4_rec[c1, b1, a1, d1]
                    uc_rec[ip, iq] = 2.0 * u4_rec[c1, b1, d1, a1] - u4_rec[c1, b1, a1, d1]
                    ub_rec[ip, iq] = u4_rec[b1, c1, a1, d1]
            kern_scale = max(
                1.0,
                float(np.max(np.abs(us_loc))) if us_loc.size else 0.0,
                float(np.max(np.abs(uc_loc))) if uc_loc.size else 0.0,
                float(np.max(np.abs(ub_loc))) if ub_loc.size else 0.0,
            )
            rec_err = max(
                float(np.max(np.abs(us_rec - us_loc))) if us_loc.size else 0.0,
                float(np.max(np.abs(uc_rec - uc_loc))) if uc_loc.size else 0.0,
                float(np.max(np.abs(ub_rec - ub_loc))) if ub_loc.size else 0.0,
            )
            if rec_err > 1.0e-10 * kern_scale:
                raise ValueError(
                    "InteractionKernel contains local four-index terms (e.g. correlated hopping or non-Kanamori "
                    f"asymmetry, max residual {rec_err:.3e}) that cannot be represented in FermionGraphModel without loss."
                )

            meta = getattr(kern, "metadata", {}) or {}
            intersite_db = list(meta.get("intersite_density_bonds", ()))
            intersite_eb = list(meta.get("intersite_exchange_bonds", ()))
            for _a_b, _b_b, dr_b, val_b in [*intersite_db, *intersite_eb]:
                if abs(float(val_b)) <= 1.0e-15:
                    continue
                for ax in range(dim_in, len(dr_b)):
                    if int(dr_b[ax]) != 0:
                        ax_name = ("x", "y", "z")[ax] if ax < 3 else str(ax)
                        raise ValueError(
                            f"InteractionKernel has nonzero intersite bond displacement along R_{ax_name} "
                            f"outside {dim_in}D shape={shp_raw!r}; pass at least a {ax + 1}D shape."
                        )
            if getattr(kern, "q_dependent", None) is not None and not (intersite_db or intersite_eb):
                raise ValueError(
                    "kernel has a custom q_dependent callable without intersite bond metadata; build intersite terms "
                    "with with_intersite_terms(...) so real-space cluster bonds are recorded."
                )

        u_vec = np.tile(u_cell, n_cells)
        dens_bonds: List[Tuple[int, int, float]] = []
        exch_bonds: List[Tuple[int, int, float]] = []
        pair_bonds: List[Tuple[int, int, float]] = []
        for c_idx in range(n_cells):
            base = c_idx * m_orb
            for a, b, vv in cell_dens_pairs:
                dens_bonds.append((base + a, base + b, vv))
            for a, b, jv in cell_exch_pairs:
                exch_bonds.append((base + a, base + b, jv))
            for a, b, pv in cell_pair_hops:
                pair_bonds.append((base + a, base + b, pv))

        for c_idx, c_tup in enumerate(cells):
            for a, b, dr, vv in intersite_db:
                if abs(float(vv)) <= 1.0e-15:
                    continue
                t_cell = _shift_cell(c_tup, dr)
                if t_cell is not None:
                    u_g, v_g = c_idx * m_orb + int(a), t_cell * m_orb + int(b)
                    if u_g == v_g:
                        raise ValueError(
                            f"Intersite density bond V={vv} with displacement {dr} wraps onto the same orbital "
                            f"on periodic cluster shape={shp_raw}; increase cluster length along the bond axis to >= 2."
                        )
                    dens_bonds.append((u_g, v_g, float(vv)))
            for a, b, dr, jv in intersite_eb:
                if abs(float(jv)) <= 1.0e-15:
                    continue
                t_cell = _shift_cell(c_tup, dr)
                if t_cell is not None:
                    u_g, v_g = c_idx * m_orb + int(a), t_cell * m_orb + int(b)
                    if u_g == v_g:
                        raise ValueError(
                            f"Intersite exchange bond J={jv} with displacement {dr} wraps onto the same orbital "
                            f"on periodic cluster shape={shp_raw}; increase cluster length along the bond axis to >= 2."
                        )
                    exch_bonds.append((u_g, v_g, float(jv)))

        if n_up is None and n_down is None and n_elec is None and density is not None:
            n_tot_f = float(density) * float(n_cells)
            if abs(n_tot_f - round(n_tot_f)) > 1.0e-6:
                raise ValueError(
                    f"density={density:g} * n_cells={n_cells} = {n_tot_f:g} is not an integer electron count on shape={shp_raw}."
                )
            n_elec = int(round(n_tot_f))

        pos_list: List[List[float]] = []
        lbl_list: List[str] = []
        base_lbls = [str(s) for s in wtb.orbital_labels]
        base_site_ids = [int(s) for s in getattr(wtb, "orbital_site_indices", range(m_orb))]
        uniq_base_sites = sorted(set(base_site_ids))
        base_site_remap = {s: i for i, s in enumerate(uniq_base_sites)}
        n_phys_per_cell = len(uniq_base_sites)
        cluster_site_indices: List[int] = []
        for c_idx, c_tup in enumerate(cells):
            c_tag = "x".join(str(c_tup[ax]) for ax in range(dim_in))
            for a in range(m_orb):
                coord = [float(c_tup[ax]) + 0.08 * float(a) for ax in range(max(2, dim_in))]
                pos_list.append(coord)
                lbl_list.append(f"c{c_tag}_{base_lbls[a]}")
                cluster_site_indices.append(c_idx * n_phys_per_cell + base_site_remap[base_site_ids[a]])

        out_model = cls(
            n_orb,
            hops_list,
            spinful=True,
            U=u_vec,
            onsite_potentials=onsite_eps,
            density_bonds=dens_bonds,
            exchange_bonds=exch_bonds,
            pair_hopping_bonds=pair_bonds,
            hz=hz,
            n_up=n_up,
            n_down=n_down,
            n_elec=n_elec,
            site_positions=np.asarray(pos_list, dtype=np.float64),
            orbital_labels=lbl_list,
            orbital_site_indices=cluster_site_indices,
            optimize_1d_ordering=optimize_1d_ordering,
            label=(f"wannier_cluster_{'x'.join(str(x) for x in shp_raw)}" if label is None else str(label)),
        )
        out_model.twist_phases = tuple(phi3[:dim_in])
        return out_model

    # ------------------------------------------------------------------
    # Serialization to SpinModelSpec & Crystal Presets
    # ------------------------------------------------------------------

    def to_spec(self, **overrides: Any) -> Any:
        """
        Wraps this fermion graph into a declarative `SpinModelSpec(family='custom_fermion_lattice', ...)`. Its field is the
        effective one: `hz` contains the g factor and `mu_b`.
        """
        from .lab import SpinModelSpec

        base: Dict[str, Any] = {
            "family": "custom_fermion_lattice",
            "n_sites": self.n_orbitals,
            "n_up": self.n_up if self.spinful else None,
            "n_down": self.n_down if self.spinful else None,
            "n_elec": self.n_elec,
            "U": float(self.U_onsite[0]) if np.allclose(self.U_onsite, self.U_onsite[0]) else 0.0,
            "B_cubic": (0.0, 0.0, self.hz) if abs(self.hz) > 0.0 else None,
            "site_positions": self.site_positions.tolist(),
            "cluster_preset": self.label,
            "custom_hoppings": [
                {
                    "u": int(u),
                    "v": int(v),
                    "t_up": float(tu) if isinstance(tu, float) else [float(np.real(tu)), float(np.imag(tu))],
                    "t_down": float(td) if isinstance(td, float) else [float(np.real(td)), float(np.imag(td))],
                }
                for u, v, tu, td in self.hop_bonds
            ],
            "custom_bonds": [
                *[{"u": int(u), "v": int(v), "V": float(vv), "kind": "density"} for u, v, vv in self.density_bonds],
                *[{"u": int(u), "v": int(v), "J": float(jv), "kind": "exchange"} for u, v, jv in self.exchange_bonds],
                *[
                    {"u": int(u), "v": int(v), "J_pair": float(pv), "kind": "pair_hopping"}
                    for u, v, pv in self.pair_hopping_bonds
                ],
            ],
            "metadata": {
                "custom_label": self.label,
                "spinful": self.spinful,
                "U_onsite": self.U_onsite.tolist(),
                "onsite_potentials": self.onsite_potentials.tolist(),
                "orbital_labels": list(self.orbital_labels),
                **self.spec_metadata,
            },
        }
        if "metadata" in overrides:  # notes of the user join those of the lattice
            overrides["metadata"] = {**base["metadata"], **(overrides["metadata"] or {})}
        base.update(overrides)
        return SpinModelSpec.from_dict(base)

    @classmethod
    def triangular_hubbard(
        cls,
        l1: int = 3,
        l2: int = 3,
        *,
        t: float = 1.0,
        U: float = 6.0,
        V: float = 0.0,
        J_exch: float = 0.0,
        n_up: int | None = None,
        n_down: int | None = None,
        bc_x: str = "periodic",
        bc_y: str = "periodic",
        optimize_1d_ordering: bool = True,
    ) -> "FermionGraphModel":
        """Builds a 2D Triangular-lattice Hubbard-Heisenberg model (`N_orb = l1 * l2`)."""
        g = CrystalSpinGraph.from_unit_cell(
            [[1.0, 0.0], [0.5, 0.5 * math.sqrt(3.0)]],
            [[0.0, 0.0]],
            [
                (0, 0, (1, 0), 1.0),
                (0, 0, (0, 1), 1.0),
                (0, 0, (1, -1), 1.0),
            ],
            shape=(l1, l2),
            bc=(bc_x, bc_y),
            optimize_1d_ordering=False,
        )
        # Note: if l1==2 or l2==2 periodic wraps merge multi-edges to 2.0 in g.bonds! Preserve exact multi-edge scale:
        hops = [(u, v, float(t) * float(jm[0, 0])) for u, v, jm, _ in g.bonds]
        dens = [(u, v, float(V) * float(jm[0, 0])) for u, v, jm, _ in g.bonds] if abs(V) > 1e-15 else []
        exch = [(u, v, float(J_exch) * float(jm[0, 0])) for u, v, jm, _ in g.bonds] if abs(J_exch) > 1e-15 else []
        return cls(
            g.num_sites,
            hops,
            U=U,
            density_bonds=dens,
            exchange_bonds=exch,
            n_up=n_up,
            n_down=n_down,
            site_positions=g.site_positions,
            optimize_1d_ordering=optimize_1d_ordering,
            label=f"triangular_hubbard_{l1}x{l2}",
        )

    @classmethod
    def kagome_hubbard(
        cls,
        l1: int = 2,
        l2: int = 2,
        *,
        t: float = 1.0,
        U: float = 4.0,
        V: float = 0.0,
        n_up: int | None = None,
        n_down: int | None = None,
        bc_x: str = "periodic",
        bc_y: str = "periodic",
        optimize_1d_ordering: bool = True,
    ) -> "FermionGraphModel":
        """Builds a 2D Kagome flat-band Hubbard model (`N_orb = 3 * l1 * l2`)."""
        g = CrystalSpinGraph.breathing_kagome_2d(
            l1, l2, J_up=1.0, J_down=1.0, bc_x=bc_x, bc_y=bc_y, optimize_1d_ordering=False
        )
        hops = [(u, v, float(t) * float(jm[0, 0])) for u, v, jm, _ in g.bonds]
        dens = [(u, v, float(V) * float(jm[0, 0])) for u, v, jm, _ in g.bonds] if abs(V) > 1e-15 else []
        return cls(
            g.num_sites,
            hops,
            U=U,
            density_bonds=dens,
            n_up=n_up,
            n_down=n_down,
            site_positions=g.site_positions,
            optimize_1d_ordering=optimize_1d_ordering,
            label=f"kagome_hubbard_{l1}x{l2}",
        )

    @classmethod
    def two_orbital_chain_or_ladder(
        cls,
        n_cells: int = 4,
        *,
        t_a: float = 1.0,
        t_b: float = 0.25,
        t_ab: float = 0.15,
        U_a: float = 6.0,
        U_b: float = 6.0,
        U_interorb: float | None = 3.0,
        J_hund: float = -0.8,
        J_pair: float = 0.0,
        kanamori_J_H: float | None = None,
        delta_cf: float = 0.3,
        n_up: int | None = None,
        n_down: int | None = None,
        bc: str = "open",
    ) -> "FermionGraphModel":
        """
        Builds a 2-orbital (`e_g`-like `a = d_{x^2-y^2}`, `b = d_{z^2}`) correlated chain (`N_orb = 2 * n_cells`):
          - **Direct density + Hund spin-exchange parameterization (default, `kanamori_J_H=None`)**:
            `U_a n_{a,up} n_{a,dn} + U_b n_{b,up} n_{b,dn} + U_interorb n_a n_b + J_hund S_a . S_b`
            `+ J_pair (c_{a,up}^dag c_{a,dn}^dag c_{b,dn} c_{b,up} + h.c.)`, where `J_hund` is the direct
            `S_a . S_b` exchange coefficient (`J_hund = -2 J_H < 0` for ferromagnetic Hund coupling `J_H > 0`).
          - **Full rotationally-invariant Kanamori parameterization (`kanamori_J_H = J_H > 0` set)**:
            Uses standard Kanamori `J_H > 0` (`U' = U_interorb` if provided else `0.5*(U_a+U_b) - 2 J_H`),
            setting `(U' - J_H/2) n_a n_b - 2 J_H S_a . S_b + J_H (c_{a,up}^dag c_{a,dn}^dag c_{b,dn} c_{b,up} + h.c.)`
            so parallel-spin & triplet states have energy `U' - J_H`, inter-orbital singlet has `U' + J_H`,
            and pair-coupled double occupancies split into `U - J_H` and `U + J_H`.
        """
        L = int(n_cells)
        n_orb = 2 * L
        hops: List[Tuple[int, int, float]] = []
        dens: List[Tuple[int, int, float]] = []
        exch: List[Tuple[int, int, float]] = []
        pairs: List[Tuple[int, int, float]] = []
        u_vec = np.zeros(n_orb, dtype=np.float64)
        eps_vec = np.zeros(n_orb, dtype=np.float64)
        pos = np.zeros((n_orb, 2), dtype=np.float64)
        lbls: List[str] = []

        if kanamori_J_H is not None:
            jh = float(kanamori_J_H)
            u_p = float(0.5 * (float(U_a) + float(U_b)) - 2.0 * jh if U_interorb is None else U_interorb)
            v_eff = u_p - 0.5 * jh
            j_spin_eff = -2.0 * jh
            j_pair_eff = jh
        else:
            v_eff = float(0.0 if U_interorb is None else U_interorb)
            j_spin_eff = float(J_hund)
            j_pair_eff = float(J_pair)

        for x in range(L):
            oa, ob = 2 * x, 2 * x + 1
            u_vec[oa], u_vec[ob] = float(U_a), float(U_b)
            eps_vec[oa], eps_vec[ob] = 0.0, float(delta_cf)
            pos[oa], pos[ob] = [float(x), 0.0], [float(x), 0.35]
            lbls.extend([f"cell{x}_a", f"cell{x}_b"])
            if abs(v_eff) > 1.0e-15:
                dens.append((oa, ob, v_eff))
            if abs(j_spin_eff) > 1.0e-15:
                exch.append((oa, ob, j_spin_eff))
            if abs(j_pair_eff) > 1.0e-15:
                pairs.append((oa, ob, j_pair_eff))

        n_links = L if (bc.strip().lower() == "periodic" and L >= 3) else (L - 1)
        for x in range(n_links):
            xn = (x + 1) % L
            if abs(t_a) > 1.0e-15:
                hops.append((2 * x, 2 * xn, float(t_a)))
            if abs(t_b) > 1.0e-15:
                hops.append((2 * x + 1, 2 * xn + 1, float(t_b)))
            if abs(t_ab) > 1.0e-15:
                hops.append((2 * x, 2 * xn + 1, float(t_ab)))
                hops.append((2 * x + 1, 2 * xn, float(t_ab)))

        return cls(
            n_orb,
            hops,
            U=u_vec,
            onsite_potentials=eps_vec,
            density_bonds=dens,
            exchange_bonds=exch,
            pair_hopping_bonds=pairs,
            n_up=L if n_up is None else n_up,
            n_down=L if n_down is None else n_down,
            site_positions=pos,
            orbital_labels=lbls,
            optimize_1d_ordering=False,
            label=f"two_orbital_kanamori_L{L}",
        )
