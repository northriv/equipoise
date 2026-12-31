# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Multi-Sublattice Cluster Expansion & Configurational Swap Monte Carlo (`equipoise.cluster_expansion`)
=====================================================================================================

Pure-Python + NumPy (zero `scipy`, `scikit-learn`, `pymatgen`, `ase`, or `icet` runtime dependencies)
engine for multi-sublattice / coupled cation-anion cluster expansion (`CE`) fitting and finite-temperature
configurational Monte Carlo (`MC`) sampling on arbitrary 3D crystal structures (`CrystalStructure`):

1. **Orthonormal Multi-Component Point Basis & Space-Group Cluster Orbits (`build_cluster_space`)**:
   - Constructs Sanchez-Ducastelle-Gratias [Physica A 128, 334 (1984)] zero-mean orthonormal discrete
     point basis functions `\Phi^{(M)}` (`(1/M) \sum_s \phi_\alpha(s) \phi_\beta(s) = \delta_{\alpha\beta}`,
     reducing identically to Ising spins `\phi_1 = (-1, +1)` for `M = 2`) independently on each active
     crystallographic sublattice (`M_u >= 2`), while excluding spectator sublattices (`M_u == 1`).
   - Discovers the exact crystal space group `(M_g, t_g)` of the sublattice-decorated primitive cell in
     pure NumPy and partitions decorated singlets (`1`-body site chemical potentials), pairs (`2`-body up
     to `pair_cutoff_angstrom`), and triplets (`3`-body up to `triplet_cutoff_angstrom`) into exact
     translation- and space-group-invariant orbits `\mathcal{O}_\nu` with exact per-primitive-cell
     multiplicities `m_\nu`.
   - Evaluates intensive orbit correlation vectors `\bar{\Pi}(S)` across arbitrary diagonal or non-diagonal
     (`A_{sc} = P A_{prim}`) periodic supercells (`compute_correlation_vector`).

2. **Regularized ECI Fitting with Identifiability & Held-Out Validation (`fit_cluster_expansion`)**:
   - Fits Effective Cluster Interactions (`ECI`) via SVD-audited Ordinary Least Squares (`"ols"`),
     hierarchy-weighted `L_2` Tikhonov Ridge (`"ridge"` with closed-form Hat-matrix Leave-One-Out
     Cross-Validation `LOOCV` and automatic `"auto"` hyperparameter selection), or cyclical
     coordinate-descent `L_1` LASSO (`"lasso"` with `K`-fold / `LOO` cross-validation).
   - Audits design-matrix rank, residual degrees of freedom (`residual_dof`), condition number,
     unidentified/collinear orbits, and strictly separated `holdout_indices` out-of-sample `RMSE`
     (`ClusterExpansionCertificate`).

3. **Compiled Local-`\Delta E` Canonical Swap & Semi-Grand-Canonical Parallel-Tempering MC**:
   - Compiles all decorated cluster orbits into dense supercell site/pair/triplet lookup tables
     (`CompiledSupercellHamiltonian`) so single-site flips and Kawasaki atom swaps evaluate `\Delta E` in
     `O(z)` array lookups with zero periodic minimum-image double-counting even at `L = 1, 2`.
   - Supports stoichiometry-conserving **Canonical** Kawasaki swaps (both intra-sublattice ordering and
     inter-sublattice site-preference partitioning across compatible sublattices, never swapping cations
     onto anion sites) and chemical-potential-driven **Semi-Grand-Canonical** single-site flips, coupled
     with replica-exchange **Parallel Tempering** across `R` temperatures.
   - Outputs per-temperature internal energy, configurational heat capacity `C_V / k_B`, sublattice-resolved
     species occupancy fractions `<c_{u, s}(T)>` (with block-jackknife standard errors), and shell-resolved
     **Warren-Cowley short-range order (`SRO`)** parameters `\alpha_n^{A,B}(T) = 1 - P_n(B | A) / c_B`.
   - Provides exact microstate enumeration (`exact_configurational_thermodynamics`) on small supercells
     for zero-approximation partition-function and detailed-balance cross-validation.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
import itertools
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np

from .abinitio import CrystalSite, CrystalStructure, _strip_element_symbol
from .phase_stability import KB_EV_PER_K
from .stm import note_temperatures, scoped_solver_run
from .substitutional_lattice import _lattice_search_bounds, resolve_crystal_structure

_GRID_RES: int = 24000
_CE_CPP_MOD: Any = None
_CE_CPP_CHECKED: bool = False


def _try_load_cluster_expansion_cpp() -> Any:
    global _CE_CPP_MOD, _CE_CPP_CHECKED
    if not _CE_CPP_CHECKED:
        _CE_CPP_CHECKED = True
        try:
            import equipoise_cpp as _m  # type: ignore[import-not-found]

            if hasattr(_m, "run_configurational_mc_cpp"):
                _CE_CPP_MOD = _m
        except Exception:
            _CE_CPP_MOD = None
    return _CE_CPP_MOD


def _canonicalize_cell_offset(
    r_int: np.ndarray,
    p_mat: np.ndarray,
    p_mat_inv: np.ndarray,
) -> np.ndarray:
    """Maps an integer primitive-cell offset into the canonical fundamental parallelepiped `[0, 1)^3 @ P`."""
    fc = _wrap_frac_01(np.asarray(r_int, dtype=np.float64) @ p_mat_inv)
    return np.rint(fc @ p_mat.astype(np.float64)).astype(np.int64)


# ============================================================================
# 1. Sanchez-Ducastelle-Gratias Orthonormal Discrete Point Basis
# ============================================================================


def sanchez_point_basis(n_species: int) -> np.ndarray:
    r"""
    Returns the `M x (M - 1)` orthonormal discrete point basis matrix `\Phi^{(M)}`
    [J. M. Sanchez, F. Ducastelle, and D. Gratias, *Physica A* **128**, 334 (1984)]
    satisfying:
      - Zero mean: `\sum_{s=0}^{M-1} \Phi_{s, \alpha} = 0` for all `\alpha = 0 .. M - 2`,
      - Uniform discrete orthonormality: `(1 / M) \Phi^T \Phi = I_{M - 1}`,
      - Binary Ising convention (`M = 2`): `\Phi[:, 0] = [-1.0, +1.0]^T`.
    """
    m = int(n_species)
    if m < 1:
        raise ValueError(f"n_species must be >= 1; got {m}.")
    if m == 1:
        return np.zeros((1, 0), dtype=np.float64)
    x = np.arange(m, dtype=np.float64) - 0.5 * float(m - 1)
    cols: List[np.ndarray] = [np.ones(m, dtype=np.float64)]
    for deg in range(1, m):
        v = np.power(x, deg)
        for prev in cols:
            proj = float(np.dot(v, prev)) / float(m)
            v = v - proj * prev
        norm = math.sqrt(float(np.dot(v, v)) / float(m))
        if norm <= 1.0e-14:
            raise RuntimeError(f"Degenerate orthogonal polynomial basis construction for M={m}.")
        v = v / norm
        if v[-1] < 0.0:
            v = -v
        cols.append(v)
    return np.column_stack(cols[1:])


# ============================================================================
# 2. Sublattice Space-Group Discovery & Cluster Orbit Enumeration
# ============================================================================


@dataclass(frozen=True)
class SublatticeSiteSpec:
    """Allowed chemical species and sublattice assignment for one primitive-cell site."""

    site_index: int
    site_label: str
    sublattice_label: str
    allowed_species: Tuple[str, ...]
    frac_coords: Tuple[float, float, float]

    @property
    def is_active(self) -> bool:
        return len(self.allowed_species) >= 2

    @property
    def num_species(self) -> int:
        return len(self.allowed_species)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "site_index": int(self.site_index),
            "site_label": str(self.site_label),
            "sublattice_label": str(self.sublattice_label),
            "allowed_species": list(self.allowed_species),
            "is_active": self.is_active,
            "frac_coords": [float(c) for c in self.frac_coords],
        }


# A canonical decorated vertex: (prim_site_u, dx, dy, dz, basis_alpha_1based)
DecoratedVertex = Tuple[int, int, int, int, int]
CanonicalDecoratedCluster = Tuple[DecoratedVertex, ...]


@dataclass(frozen=True)
class ClusterOrbit:
    r"""
    One space-group-invariant decorated cluster orbit `\mathcal{O}_\nu` (`\nu = 0` is the empty cluster).

    `multiplicity` (`m_\nu`) is the exact number of translation-inequivalent decorated cluster instances
    per primitive unit cell, so `E_{\mathrm{prim}} = \sum_\nu m_\nu J_\nu \bar{\Pi}_\nu`.
    """

    orbit_index: int
    order: int  # 0 = empty, 1 = singlet, 2 = pair, 3 = triplet
    multiplicity: int
    max_diameter_angstrom: float
    sublattice_labels: Tuple[str, ...]
    basis_functions: Tuple[int, ...]  # 1-based alpha per vertex
    representative: CanonicalDecoratedCluster
    canonical_clusters: Tuple[CanonicalDecoratedCluster, ...]
    label: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "orbit_index": int(self.orbit_index),
            "order": int(self.order),
            "multiplicity": int(self.multiplicity),
            "max_diameter_angstrom": float(self.max_diameter_angstrom),
            "sublattice_labels": list(self.sublattice_labels),
            "basis_functions": list(self.basis_functions),
            "label": str(self.label),
            "representative": [list(v) for v in self.representative],
        }


@dataclass(frozen=True)
class SpaceGroupOperation:
    """Fractional space-group symmetry `f' = f @ rot_frac + trans_frac (mod 1)` with site permutation."""

    rot_frac: np.ndarray  # shape (3, 3) integer unimodular matrix
    trans_frac: np.ndarray  # shape (3,) in [0, 1)
    site_perm: Tuple[int, ...]  # u -> v in primitive cell


def _wrap_frac_01(f: np.ndarray) -> np.ndarray:
    w = np.mod(f, 1.0)
    w[np.abs(w - 1.0) < 1.0e-11] = 0.0
    w[np.abs(w) < 1.0e-11] = 0.0
    return w


def _min_periodic_frac_diff_cart_norm(
    df_frac: np.ndarray,
    lattice_vectors: np.ndarray,
) -> float:
    df = df_frac - np.round(df_frac)
    dcart = df @ lattice_vectors
    return float(np.linalg.norm(dcart))


def _discover_decorated_space_group(
    primitive_cell: CrystalStructure,
    site_tokens: Sequence[Any],
    *,
    symprec_angstrom: float = 1.0e-3,
) -> List[SpaceGroupOperation]:
    """
    Discovers all space-group operations `(M, t)` of `primitive_cell` that preserve `site_tokens[u]`
    in pure NumPy. Works for arbitrary Bravais lattices and skewed primitive cells.
    """
    lat = primitive_cell.lattice_vectors_angstrom
    metric = lat @ lat.T
    n_sites = len(primitive_cell.sites)
    fracs = np.array([s.frac_coords for s in primitive_cell.sites], dtype=np.float64)

    def _find_point_matrices(tol_ang: float) -> List[np.ndarray]:
        row_cands_loc: List[np.ndarray] = []
        max_lat_len = float(np.max(np.linalg.norm(lat, axis=1)))
        for i in range(3):
            target_len = math.sqrt(float(metric[i, i]))
            n1, n2, n3 = _lattice_search_bounds(lat, target_len + 10.0 * tol_ang)
            grid = np.mgrid[-n1 : n1 + 1, -n2 : n2 + 1, -n3 : n3 + 1].reshape(3, -1).T
            carts = grid @ lat
            norms2 = np.einsum("ij,ij->i", carts, carts)
            tol2 = 2.0 * target_len * tol_ang + tol_ang * tol_ang + 1.0e-7
            mask = np.abs(norms2 - metric[i, i]) <= max(tol2, 1.0e-5 * metric[i, i])
            row_cands_loc.append(grid[mask].astype(np.int64))

        pmats: List[np.ndarray] = []
        m_tol = max(1.0e-4, 4.0 * tol_ang * max_lat_len)
        for r0 in row_cands_loc[0]:
            g0 = r0 @ metric
            for r1 in row_cands_loc[1]:
                if abs(float(np.dot(g0, r1)) - float(metric[0, 1])) > m_tol:
                    continue
                g1 = r1 @ metric
                for r2 in row_cands_loc[2]:
                    if (
                        abs(float(np.dot(g0, r2)) - float(metric[0, 2])) > m_tol
                        or abs(float(np.dot(g1, r2)) - float(metric[1, 2])) > m_tol
                    ):
                        continue
                    m = np.vstack((r0, r1, r2))
                    det = int(round(float(np.linalg.det(m))))
                    if abs(det) != 1:
                        continue
                    if float(np.max(np.abs(m @ metric @ m.T - metric))) <= m_tol:
                        pmats.append(m)
        return pmats

    point_mats = _find_point_matrices(float(symprec_angstrom))

    # Pick anchor site u0 from the smallest token equivalence class for minimal translation tests
    token_groups: Dict[Any, List[int]] = {}
    for u, tok in enumerate(site_tokens):
        token_groups.setdefault(tok, []).append(u)
    anchor_tok = min(token_groups.keys(), key=lambda k: len(token_groups[k]))
    u0 = token_groups[anchor_tok][0]
    u0_partners = token_groups[anchor_tok]

    ops: List[SpaceGroupOperation] = []
    seen_perms: set[Tuple[int, ...]] = set()
    for m in point_mats:
        rot_fracs = fracs @ m
        for v0 in u0_partners:
            t = _wrap_frac_01(fracs[v0] - rot_fracs[u0])
            shifted = rot_fracs + t[None, :]
            perm: List[int] = [-1] * n_sites
            used = [False] * n_sites
            valid = True
            for u in range(n_sites):
                tok_u = site_tokens[u]
                found_v = -1
                for v in token_groups[tok_u]:
                    if used[v]:
                        continue
                    if _min_periodic_frac_diff_cart_norm(shifted[u] - fracs[v], lat) <= symprec_angstrom:
                        found_v = v
                        break
                if found_v < 0:
                    valid = False
                    break
                perm[u] = found_v
                used[found_v] = True
            if not valid:
                continue
            key = (tuple(int(x) for x in m.reshape(-1)), tuple(perm))
            if key not in seen_perms:
                seen_perms.add(key)
                ops.append(
                    SpaceGroupOperation(
                        rot_frac=m.copy(),
                        trans_frac=t.copy(),
                        site_perm=tuple(perm),
                    )
                )
    if not ops:
        ops.append(
            SpaceGroupOperation(
                rot_frac=np.eye(3, dtype=np.int64),
                trans_frac=np.zeros(3, dtype=np.float64),
                site_perm=tuple(range(n_sites)),
            )
        )
    # Verify that the discovered operations form a closed finite group (handles coordinate noise cleanly).
    def _is_group_closed(op_list: Sequence[SpaceGroupOperation]) -> bool:
        key_set = {(tuple(int(x) for x in op.rot_frac.reshape(-1)), op.site_perm) for op in op_list}
        for op_a in op_list:
            for op_b in op_list:
                m_ab = op_a.rot_frac @ op_b.rot_frac
                p_ab = tuple(op_b.site_perm[op_a.site_perm[u]] for u in range(n_sites))
                if (tuple(int(x) for x in m_ab.reshape(-1)), p_ab) not in key_set:
                    return False
        return True

    if not _is_group_closed(ops):
        import warnings as _warnings

        closed_ops: Optional[List[SpaceGroupOperation]] = None
        used_tol: Optional[float] = None
        for fac in (2.5, 5.0, 10.0, 0.25, 0.1):
            tol_try = float(symprec_angstrom) * fac
            point_mats_try = _find_point_matrices(tol_try)
            cand_ops: List[SpaceGroupOperation] = []
            cand_seen: set[Tuple[Tuple[int, ...], Tuple[int, ...]]] = set()
            for m in point_mats_try:
                rot_fracs = fracs @ m
                for v0 in u0_partners:
                    t = _wrap_frac_01(fracs[v0] - rot_fracs[u0])
                    shifted = rot_fracs + t[None, :]
                    perm: List[int] = [-1] * n_sites
                    used = [False] * n_sites
                    valid = True
                    for u in range(n_sites):
                        tok_u = site_tokens[u]
                        found_v = -1
                        for v in token_groups[tok_u]:
                            if used[v]:
                                continue
                            if _min_periodic_frac_diff_cart_norm(shifted[u] - fracs[v], lat) <= tol_try:
                                found_v = v
                                break
                        if found_v < 0:
                            valid = False
                            break
                        perm[u] = found_v
                        used[found_v] = True
                    if not valid:
                        continue
                    key = (tuple(int(x) for x in m.reshape(-1)), tuple(perm))
                    if key not in cand_seen:
                        cand_seen.add(key)
                        cand_ops.append(
                            SpaceGroupOperation(
                                rot_frac=m.copy(),
                                trans_frac=t.copy(),
                                site_perm=tuple(perm),
                            )
                        )
            if cand_ops and _is_group_closed(cand_ops):
                closed_ops = cand_ops
                used_tol = tol_try
                break
        if closed_ops is not None and used_tol is not None:
            _warnings.warn(
                f"Space-group operations were not closed at symprec_angstrom={symprec_angstrom:.3e} A "
                f"(likely coordinate noise); closed group recovered at symprec={used_tol:.3e} A "
                f"({len(closed_ops)} operations).",
                UserWarning,
                stacklevel=3,
            )
            ops = closed_ops
        else:
            raise ValueError(
                f"Discovered space-group operations at symprec_angstrom={symprec_angstrom:.3e} A do not form a closed "
                "finite group; symmetrize primitive_cell coordinates or adjust symprec_angstrom."
            )
    return ops


def _canonicalize_decorated_cluster(vertices: Sequence[DecoratedVertex]) -> CanonicalDecoratedCluster:
    """
    Translation- and vertex-permutation-canonical form of a `k`-body decorated cluster.
    """
    if not vertices:
        return ()
    best: Optional[CanonicalDecoratedCluster] = None
    for anchor in vertices:
        ax, ay, az = anchor[1], anchor[2], anchor[3]
        shifted = tuple(sorted((v[0], v[1] - ax, v[2] - ay, v[3] - az, v[4]) for v in vertices))
        if best is None or shifted < best:
            best = shifted
    assert best is not None
    return best


def _transform_decorated_cluster(
    cluster: CanonicalDecoratedCluster,
    op: SpaceGroupOperation,
    prim_fracs: np.ndarray,
) -> CanonicalDecoratedCluster:
    out: List[DecoratedVertex] = []
    m = op.rot_frac
    t = op.trans_frac
    for u, dx, dy, dz, alpha in cluster:
        v = op.site_perm[u]
        f_tot = prim_fracs[u] + np.array([dx, dy, dz], dtype=np.float64)
        f_img = f_tot @ m + t
        r_vec = np.round(f_img - prim_fracs[v]).astype(np.int64)
        out.append((int(v), int(r_vec[0]), int(r_vec[1]), int(r_vec[2]), int(alpha)))
    return _canonicalize_decorated_cluster(out)


@dataclass
class ClusterSpace:
    """
    Symmetry-classified multi-sublattice cluster expansion basis on `primitive_cell`.
    """

    primitive_cell: CrystalStructure
    site_specs: Tuple[SublatticeSiteSpec, ...]
    space_group_ops: Tuple[SpaceGroupOperation, ...]
    orbits: Tuple[ClusterOrbit, ...]
    point_bases: Dict[int, np.ndarray]  # M -> shape (M, M-1)
    pair_cutoff_angstrom: float
    triplet_cutoff_angstrom: float
    symprec_angstrom: float = 1.0e-3

    @property
    def num_orbits(self) -> int:
        return len(self.orbits)

    @property
    def active_site_indices(self) -> Tuple[int, ...]:
        return tuple(s.site_index for s in self.site_specs if s.is_active)

    @property
    def sublattice_names(self) -> Tuple[str, ...]:
        seen: List[str] = []
        for s in self.site_specs:
            if s.is_active and s.sublattice_label not in seen:
                seen.append(s.sublattice_label)
        return tuple(seen)

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "num_primitive_sites": len(self.site_specs),
            "num_active_sites": len(self.active_site_indices),
            "num_space_group_ops": len(self.space_group_ops),
            "num_orbits": len(self.orbits),
            "num_singlet_orbits": sum(1 for o in self.orbits if o.order == 1),
            "num_pair_orbits": sum(1 for o in self.orbits if o.order == 2),
            "num_triplet_orbits": sum(1 for o in self.orbits if o.order == 3),
            "sublattices": [s.to_dict() for s in self.site_specs if s.is_active],
            "orbits": [o.to_dict() for o in self.orbits],
        }


def _resolve_site_species_and_labels(
    prim: CrystalStructure,
    site_species: Sequence[Sequence[str]] | Mapping[int | str, Sequence[str]],
    sublattice_labels: Optional[Sequence[str] | Mapping[int | str, str]] = None,
    *,
    symprec_angstrom: float = 1.0e-3,
) -> Tuple[Tuple[SublatticeSiteSpec, ...], Tuple[SpaceGroupOperation, ...]]:
    n_sites = len(prim.sites)
    allowed_per_site: List[Tuple[str, ...]] = []

    if isinstance(site_species, Mapping):
        for u, s in enumerate(prim.sites):
            elem = _strip_element_symbol(s.element)
            if u in site_species:
                raw = site_species[u]
            elif s.label in site_species:
                raw = site_species[s.label]
            elif s.element in site_species:
                raw = site_species[s.element]
            elif elem in site_species:
                raw = site_species[elem]
            else:
                raw = (elem,)
            sp = tuple(_strip_element_symbol(x) for x in raw)
            if len(sp) == 0:
                raise ValueError(f"Site {u} ({s.label}) cannot have empty allowed_species.")
            if len(set(sp)) != len(sp):
                raise ValueError(f"Duplicate species in allowed_species {sp} on site {u} ({s.label}).")
            allowed_per_site.append(sp)
    else:
        if len(site_species) != n_sites:
            raise ValueError(
                f"site_species sequence length {len(site_species)} must equal primitive site count {n_sites}."
            )
        for u, raw in enumerate(site_species):
            sp = tuple(_strip_element_symbol(x) for x in raw)
            if len(sp) == 0 or len(set(sp)) != len(sp):
                raise ValueError(f"Invalid allowed_species {sp} on site {u}.")
            allowed_per_site.append(sp)

    if not any(len(sp) >= 2 for sp in allowed_per_site):
        raise ValueError("ClusterSpace requires at least one active site with >= 2 allowed species.")

    explicit_labels: Optional[List[str]] = None
    if sublattice_labels is not None:
        explicit_labels = []
        if isinstance(sublattice_labels, Mapping):
            for u, s in enumerate(prim.sites):
                elem = _strip_element_symbol(s.element)
                if u in sublattice_labels:
                    explicit_labels.append(str(sublattice_labels[u]))
                elif s.label in sublattice_labels:
                    explicit_labels.append(str(sublattice_labels[s.label]))
                elif elem in sublattice_labels:
                    explicit_labels.append(str(sublattice_labels[elem]))
                else:
                    explicit_labels.append(str(s.label))
        else:
            if len(sublattice_labels) != n_sites:
                raise ValueError("sublattice_labels length must match primitive_cell.sites.")
            explicit_labels = [str(x) for x in sublattice_labels]

        # Validate that sites sharing an explicit sublattice label share allowed_species
        by_lbl: Dict[str, Tuple[str, ...]] = {}
        for u, lbl in enumerate(explicit_labels):
            if lbl in by_lbl and by_lbl[lbl] != allowed_per_site[u]:
                raise ValueError(
                    f"Sites sharing sublattice_label {lbl!r} must have identical allowed_species: "
                    f"{by_lbl[lbl]} vs {allowed_per_site[u]}."
                )
            by_lbl[lbl] = allowed_per_site[u]
        tokens = [(explicit_labels[u], allowed_per_site[u]) for u in range(n_sites)]
        ops = _discover_decorated_space_group(prim, tokens, symprec_angstrom=symprec_angstrom)
        final_labels = explicit_labels
    else:
        tokens = [allowed_per_site[u] for u in range(n_sites)]
        ops = _discover_decorated_space_group(prim, tokens, symprec_angstrom=symprec_angstrom)
        # Partition primitive sites into Wyckoff equivalence orbits under discovered space group
        parent = list(range(n_sites))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for op in ops:
            for u, v in enumerate(op.site_perm):
                ru, rv = find(u), find(v)
                if ru != rv:
                    parent[max(ru, rv)] = min(ru, rv)

        orbit_members: Dict[int, List[int]] = {}
        for u in range(n_sites):
            orbit_members.setdefault(find(u), []).append(u)

        final_labels = [""] * n_sites
        used_names: set[str] = set()
        for root in sorted(orbit_members.keys()):
            members = orbit_members[root]
            base_lbl = str(prim.sites[members[0]].label)
            cand = base_lbl if base_lbl not in used_names else f"{base_lbl}_sl{root}"
            used_names.add(cand)
            for u in members:
                final_labels[u] = cand

    specs = tuple(
        SublatticeSiteSpec(
            site_index=u,
            site_label=str(prim.sites[u].label),
            sublattice_label=final_labels[u],
            allowed_species=allowed_per_site[u],
            frac_coords=tuple(float(c) for c in _wrap_frac_01(np.asarray(prim.sites[u].frac_coords, dtype=np.float64))),
        )
        for u in range(n_sites)
    )
    return specs, tuple(ops)


def build_cluster_space(
    primitive_cell: CrystalStructure | str | Path,
    site_species: Sequence[Sequence[str]] | Mapping[int | str, Sequence[str]],
    *,
    pair_cutoff_angstrom: float = 6.0,
    triplet_cutoff_angstrom: float = 0.0,
    sublattice_labels: Optional[Sequence[str] | Mapping[int | str, str]] = None,
    symprec_angstrom: float = 1.0e-3,
) -> ClusterSpace:
    """
    Builds a space-group-reduced multi-sublattice `ClusterSpace` on `primitive_cell`.
    """
    if pair_cutoff_angstrom < 0.0 or triplet_cutoff_angstrom < 0.0:
        raise ValueError("Cluster cutoffs must be non-negative.")
    prim = resolve_crystal_structure(primitive_cell, reduce_to_primitive=False)
    specs, ops = _resolve_site_species_and_labels(
        prim,
        site_species,
        sublattice_labels,
        symprec_angstrom=symprec_angstrom,
    )
    lat = prim.lattice_vectors_angstrom
    prim_fracs = np.array([s.frac_coords for s in specs], dtype=np.float64)
    active_sites = [s.site_index for s in specs if s.is_active]

    point_bases: Dict[int, np.ndarray] = {}
    for s in specs:
        if s.num_species not in point_bases:
            point_bases[s.num_species] = sanchez_point_basis(s.num_species)

    def _orbit_group(
        seed_clusters: Iterable[CanonicalDecoratedCluster],
        order: int,
    ) -> List[Tuple[float, CanonicalDecoratedCluster, Tuple[CanonicalDecoratedCluster, ...]]]:
        visited: set[CanonicalDecoratedCluster] = set()
        grouped: List[Tuple[float, CanonicalDecoratedCluster, Tuple[CanonicalDecoratedCluster, ...]]] = []
        for c0 in seed_clusters:
            if c0 in visited:
                continue
            orb_set: set[CanonicalDecoratedCluster] = set()
            for op in ops:
                orb_set.add(_transform_decorated_cluster(c0, op, prim_fracs))
            visited.update(orb_set)
            orb_sorted = tuple(sorted(orb_set))
            rep = orb_sorted[0]
            # Max pair distance in representative
            diam = 0.0
            if order >= 2:
                pts = [
                    (prim_fracs[v[0]] + np.array([v[1], v[2], v[3]], dtype=np.float64)) @ lat
                    for v in rep
                ]
                for a in range(len(pts)):
                    for b in range(a + 1, len(pts)):
                        d = float(np.linalg.norm(pts[b] - pts[a]))
                        if d > diam:
                            diam = d
            grouped.append((diam, rep, orb_sorted))
        grouped.sort(key=lambda item: (round(item[0], 5), item[1]))
        return grouped

    orbits: List[ClusterOrbit] = [
        ClusterOrbit(
            orbit_index=0,
            order=0,
            multiplicity=1,
            max_diameter_angstrom=0.0,
            sublattice_labels=(),
            basis_functions=(),
            representative=(),
            canonical_clusters=((),),
            label="empty",
        )
    ]

    # 1-body singlets
    singlet_seeds: List[CanonicalDecoratedCluster] = []
    for u in active_sites:
        for alpha in range(1, specs[u].num_species):
            singlet_seeds.append(((u, 0, 0, 0, alpha),))
    for _, rep, members in _orbit_group(singlet_seeds, order=1):
        u0, _, _, _, a0 = rep[0]
        sl_lbl = specs[u0].sublattice_label
        idx = len(orbits)
        orbits.append(
            ClusterOrbit(
                orbit_index=idx,
                order=1,
                multiplicity=len(members),
                max_diameter_angstrom=0.0,
                sublattice_labels=(sl_lbl,),
                basis_functions=(a0,),
                representative=rep,
                canonical_clusters=members,
                label=f"singlet:{sl_lbl}[phi{a0}]",
            )
        )

    # Enumerate neighbor active sites around (u, 0, 0, 0) up to max(pair_cutoff, triplet_cutoff)
    max_cut = max(float(pair_cutoff_angstrom), float(triplet_cutoff_angstrom))
    if max_cut > 1.0e-9:
        n1, n2, n3 = _lattice_search_bounds(lat, max_cut)
        shifts = [
            (dx, dy, dz)
            for dx in range(-n1, n1 + 1)
            for dy in range(-n2, n2 + 1)
            for dz in range(-n3, n3 + 1)
        ]

        # Precompute neighbors of (u, 0, 0, 0) within pair & triplet cutoffs
        pair_seeds: set[CanonicalDecoratedCluster] = set()
        triplet_neighbors: Dict[int, List[Tuple[int, int, int, int, np.ndarray]]] = {u: [] for u in active_sites}

        for u in active_sites:
            r_u = prim_fracs[u] @ lat
            for v in active_sites:
                f_v = prim_fracs[v]
                for dx, dy, dz in shifts:
                    if u == v and dx == 0 and dy == 0 and dz == 0:
                        continue
                    r_v = (f_v + np.array([dx, dy, dz], dtype=np.float64)) @ lat
                    dist = float(np.linalg.norm(r_v - r_u))
                    if dist <= pair_cutoff_angstrom + 1.0e-7:
                        for a_u in range(1, specs[u].num_species):
                            for a_v in range(1, specs[v].num_species):
                                pair_seeds.add(
                                    _canonicalize_decorated_cluster(
                                        ((u, 0, 0, 0, a_u), (v, dx, dy, dz, a_v))
                                    )
                                )
                    if triplet_cutoff_angstrom > 1.0e-9 and dist <= triplet_cutoff_angstrom + 1.0e-7:
                        triplet_neighbors[u].append((v, dx, dy, dz, r_v))

        for diam, rep, members in _orbit_group(sorted(pair_seeds), order=2):
            sl_tuple = tuple(specs[v[0]].sublattice_label for v in rep)
            bf_tuple = tuple(v[4] for v in rep)
            idx = len(orbits)
            orbits.append(
                ClusterOrbit(
                    orbit_index=idx,
                    order=2,
                    multiplicity=len(members),
                    max_diameter_angstrom=diam,
                    sublattice_labels=sl_tuple,
                    basis_functions=bf_tuple,
                    representative=rep,
                    canonical_clusters=members,
                    label=f"pair:{diam:.3f}A:{sl_tuple[0]}[phi{bf_tuple[0]}]-{sl_tuple[1]}[phi{bf_tuple[1]}]",
                )
            )

        if triplet_cutoff_angstrom > 1.0e-9:
            triplet_seeds: set[CanonicalDecoratedCluster] = set()
            for u in active_sites:
                nbrs = triplet_neighbors[u]
                n_nb = len(nbrs)
                for p in range(n_nb):
                    v1, dx1, dy1, dz1, r1 = nbrs[p]
                    for q in range(p + 1, n_nb):
                        v2, dx2, dy2, dz2, r2 = nbrs[q]
                        if float(np.linalg.norm(r2 - r1)) > triplet_cutoff_angstrom + 1.0e-7:
                            continue
                        for a0 in range(1, specs[u].num_species):
                            for a1 in range(1, specs[v1].num_species):
                                for a2 in range(1, specs[v2].num_species):
                                    triplet_seeds.add(
                                        _canonicalize_decorated_cluster(
                                            ((u, 0, 0, 0, a0), (v1, dx1, dy1, dz1, a1), (v2, dx2, dy2, dz2, a2))
                                        )
                                    )
            for diam, rep, members in _orbit_group(sorted(triplet_seeds), order=3):
                sl_tuple = tuple(specs[v[0]].sublattice_label for v in rep)
                bf_tuple = tuple(v[4] for v in rep)
                idx = len(orbits)
                orbits.append(
                    ClusterOrbit(
                        orbit_index=idx,
                        order=3,
                        multiplicity=len(members),
                        max_diameter_angstrom=diam,
                        sublattice_labels=sl_tuple,
                        basis_functions=bf_tuple,
                        representative=rep,
                        canonical_clusters=members,
                        label=(
                            f"triplet:{diam:.3f}A:{sl_tuple[0]}[phi{bf_tuple[0]}]-"
                            f"{sl_tuple[1]}[phi{bf_tuple[1]}]-{sl_tuple[2]}[phi{bf_tuple[2]}]"
                        ),
                    )
                )

    # Disambiguate any duplicate orbit labels (e.g. inequivalent O-O pairs at identical distance)
    lbl_counts: Dict[str, int] = {}
    for o in orbits:
        lbl_counts[o.label] = lbl_counts.get(o.label, 0) + 1
    if any(c > 1 for c in lbl_counts.values()):
        lbl_seen: Dict[str, int] = {}
        fixed_orbits: List[ClusterOrbit] = []
        for o in orbits:
            if lbl_counts[o.label] > 1:
                k_occ = lbl_seen.get(o.label, 0) + 1
                lbl_seen[o.label] = k_occ
                fixed_orbits.append(
                    ClusterOrbit(
                        orbit_index=o.orbit_index,
                        order=o.order,
                        multiplicity=o.multiplicity,
                        max_diameter_angstrom=o.max_diameter_angstrom,
                        sublattice_labels=o.sublattice_labels,
                        basis_functions=o.basis_functions,
                        representative=o.representative,
                        canonical_clusters=o.canonical_clusters,
                        label=f"{o.label}#{k_occ}",
                    )
                )
            else:
                fixed_orbits.append(o)
        orbits = fixed_orbits

    return ClusterSpace(
        primitive_cell=prim,
        site_specs=specs,
        space_group_ops=ops,
        orbits=tuple(orbits),
        point_bases=point_bases,
        pair_cutoff_angstrom=float(pair_cutoff_angstrom),
        triplet_cutoff_angstrom=float(triplet_cutoff_angstrom),
        symprec_angstrom=float(symprec_angstrom),
    )


# ============================================================================
# 3. Arbitrary Periodic Supercell Mapping & Correlation Vectors
# ============================================================================


@dataclass
class SupercellMapping:
    """
    Exact mapping between an arbitrary periodic supercell `A_{sc} = P A_{prim}` and `ClusterSpace`.
    """

    cluster_space: ClusterSpace
    template_supercell: CrystalStructure
    supercell_matrix_P: np.ndarray  # shape (3, 3) integer matrix
    num_primitive_cells: int
    sc_to_prim_site: np.ndarray  # shape (N_sc,) int64 -> u in 0..N_prim-1
    sc_prim_cell_offsets: np.ndarray  # shape (N_sc, 3) int64
    cell_translations: np.ndarray  # shape (N_cells, 3) int64
    active_sc_indices: np.ndarray  # shape (N_active_sc,) int64
    _lookup_grid: Dict[Tuple[int, int, int, int], int] = field(default_factory=dict, repr=False)

    def resolve_supercell_site(self, prim_u: int, cell_offset: Sequence[int]) -> int:
        """Maps `(prim_u, R_x, R_y, R_z)` under supercell periodic boundary conditions to `0 .. N_sc - 1`."""
        prim = self.cluster_space.primitive_cell
        f_prim = np.asarray(self.cluster_space.site_specs[prim_u].frac_coords, dtype=np.float64) + np.asarray(
            cell_offset, dtype=np.float64
        )
        r_cart = f_prim @ prim.lattice_vectors_angstrom
        f_sc = _wrap_frac_01(self.template_supercell.cart_to_frac(r_cart))
        gx, gy, gz = (int(round(float(c) * _GRID_RES)) % _GRID_RES for c in f_sc)
        key = (int(prim_u), gx, gy, gz)
        if key in self._lookup_grid:
            return self._lookup_grid[key]
        # Fallback tolerance search if floating rounding straddled a 1/24000 grid boundary
        sc_lat = self.template_supercell.lattice_vectors_angstrom
        best_idx = -1
        best_d = 1.0e30
        for idx, u_cand in enumerate(self.sc_to_prim_site):
            if int(u_cand) != int(prim_u):
                continue
            d = _min_periodic_frac_diff_cart_norm(
                f_sc - np.asarray(self.template_supercell.sites[idx].frac_coords, dtype=np.float64),
                sc_lat,
            )
            if d < best_d:
                best_d = d
                best_idx = idx
        if best_idx < 0 or best_d > max(5.0e-2, 10.0 * self.cluster_space.symprec_angstrom):
            raise ValueError(
                f"Could not wrap primitive site u={prim_u} at offset {tuple(cell_offset)} into supercell "
                f"(closest distance {best_d:.4f} A)."
            )
        self._lookup_grid[key] = best_idx
        return best_idx

    def encode_structure(
        self,
        structure: CrystalStructure,
        *,
        lattice_strain_tol: float = 0.12,
        max_site_disp_angstrom: float = 0.65,
    ) -> np.ndarray:
        """
        Encodes a decorated `CrystalStructure` (ideal or structurally relaxed within `lattice_strain_tol`
        and `max_site_disp_angstrom`) into integer species codes `occ[i] in 0 .. M_{u(i)} - 1` (`0` for spectators).
        """
        if len(structure.sites) != len(self.template_supercell.sites):
            raise ValueError(
                f"Structure site count {len(structure.sites)} does not match supercell {len(self.template_supercell.sites)}."
            )
        sc_lat = self.template_supercell.lattice_vectors_angstrom
        # Cartesian deformation gradient F = sc_lat^{-1} @ structure_lat (invariant under supercell basis changes)
        rel_strain = np.linalg.solve(sc_lat, structure.lattice_vectors_angstrom) - np.eye(3)
        if float(np.max(np.abs(rel_strain))) > float(lattice_strain_tol):
            raise ValueError(
                f"Structure lattice strain {float(np.max(np.abs(rel_strain))):.4f} exceeds "
                f"lattice_strain_tol={lattice_strain_tol:.4f} relative to template supercell."
            )

        occ = np.zeros(len(self.template_supercell.sites), dtype=np.int64)
        used = np.zeros(len(structure.sites), dtype=bool)
        direct_tol = min(0.35, 0.5 * float(max_site_disp_angstrom))
        # Fast direct index match first when sites are already ordered identically
        direct_ok = True
        for i, ts in enumerate(self.template_supercell.sites):
            ss = structure.sites[i]
            d = _min_periodic_frac_diff_cart_norm(
                np.asarray(ss.frac_coords, dtype=np.float64) - np.asarray(ts.frac_coords, dtype=np.float64),
                sc_lat,
            )
            if d > direct_tol:
                direct_ok = False
                break
        if direct_ok:
            for i, ss in enumerate(structure.sites):
                u = int(self.sc_to_prim_site[i])
                spec = self.cluster_space.site_specs[u]
                elem = _strip_element_symbol(ss.element)
                if elem not in spec.allowed_species:
                    raise ValueError(
                        f"Element {elem!r} at supercell site {i} is not in allowed_species "
                        f"{spec.allowed_species} for sublattice {spec.sublattice_label!r}."
                    )
                occ[i] = spec.allowed_species.index(elem)
            return occ

        # General fractional-coordinate matching (supports relaxed ionic displacements)
        t_fracs = np.array([s.frac_coords for s in self.template_supercell.sites], dtype=np.float64)
        for ss in structure.sites:
            sf = np.asarray(ss.frac_coords, dtype=np.float64)
            df = sf[None, :] - t_fracs
            df = df - np.round(df)
            dists = np.linalg.norm(df @ sc_lat, axis=1)
            dists[used] = 1.0e30
            best_i = int(np.argmin(dists))
            if float(dists[best_i]) > float(max_site_disp_angstrom):
                raise ValueError(
                    f"Site {ss.label} ({ss.element}) at frac {ss.frac_coords} has no matching template site "
                    f"(min distance {float(dists[best_i]):.3f} A > {max_site_disp_angstrom:.3f} A)."
                )
            used[best_i] = True
            u = int(self.sc_to_prim_site[best_i])
            spec = self.cluster_space.site_specs[u]
            elem = _strip_element_symbol(ss.element)
            if elem not in spec.allowed_species:
                raise ValueError(
                    f"Element {elem!r} matched to site {best_i} is not in allowed_species "
                    f"{spec.allowed_species} for sublattice {spec.sublattice_label!r}."
                )
            occ[best_i] = spec.allowed_species.index(elem)
        return occ

    def decode_structure(self, occ: Sequence[int], *, formula: str = "") -> CrystalStructure:
        """Converts integer occupancy vector `occ` back into a decorated `CrystalStructure`."""
        arr = np.asarray(occ, dtype=np.int64).reshape(-1)
        if arr.size != len(self.template_supercell.sites):
            raise ValueError("Occupancy length mismatch in decode_structure.")
        sites: List[CrystalSite] = []
        counts: Dict[str, int] = {}
        for i, ts in enumerate(self.template_supercell.sites):
            u = int(self.sc_to_prim_site[i])
            spec = self.cluster_space.site_specs[u]
            code = int(arr[i])
            if code < 0 or code >= spec.num_species:
                raise ValueError(f"Invalid species code {code} on site {i} (M={spec.num_species}).")
            elem = spec.allowed_species[code]
            counts[elem] = counts.get(elem, 0) + 1
            sites.append(
                CrystalSite(
                    index=i,
                    label=f"{elem}{counts[elem]}",
                    element=elem,
                    frac_coords=ts.frac_coords,
                    cart_coords_angstrom=ts.cart_coords_angstrom,
                    is_magnetic=ts.is_magnetic,
                    spin_s=ts.spin_s,
                    local_frame_so3=ts.local_frame_so3.copy(),
                )
            )
        auto_formula = formula or "".join(f"{el}{counts[el]}" for el in sorted(counts.keys()))
        return CrystalStructure(
            lattice_vectors_angstrom=self.template_supercell.lattice_vectors_angstrom.copy(),
            sites=sites,
            formula=auto_formula,
        )


def build_supercell_mapping(
    cluster_space: ClusterSpace,
    supercell_or_dims: CrystalStructure | Tuple[int, int, int] | Sequence[Sequence[int]],
    *,
    lattice_strain_tol: float = 0.12,
    max_site_disp_angstrom: float = 0.65,
) -> SupercellMapping:
    """
    Constructs a `SupercellMapping` either from diagonal dimensions `(L_1, L_2, L_3)`, a `3 x 3` integer
    supercell matrix `P` (`A_{sc} = P A_{prim}`), or an existing (ideal or structurally relaxed)
    `CrystalStructure` supercell.
    """
    prim = cluster_space.primitive_cell
    p_lat = prim.lattice_vectors_angstrom
    p_inv = np.linalg.inv(p_lat)

    if isinstance(supercell_or_dims, CrystalStructure):
        sc_raw = supercell_or_dims
        p_float = sc_raw.lattice_vectors_angstrom @ p_inv
        p_mat = np.round(p_float).astype(np.int64)
        n_cells = abs(int(round(float(np.linalg.det(p_mat)))))
        if n_cells < 1:
            raise ValueError(
                f"Supercell lattice is not a valid integer multiple of primitive_cell lattice: P={p_float.tolist()}."
            )
        rel_strain = np.linalg.solve(p_mat.astype(np.float64), p_float) - np.eye(3)
        if float(np.max(np.abs(rel_strain))) > float(lattice_strain_tol):
            raise ValueError(
                f"Supercell lattice strain {float(np.max(np.abs(rel_strain))):.4f} exceeds "
                f"lattice_strain_tol={lattice_strain_tol:.4f}: P={p_float.tolist()}."
            )
        if len(sc_raw.sites) != n_cells * len(prim.sites):
            raise ValueError(
                f"Supercell site count {len(sc_raw.sites)} != |det(P)| * N_prim ({n_cells} * {len(prim.sites)})."
            )
        # Map every site of sc_raw to canonical (u_prim, R_prim) in [0, 1)^3 @ P using fractional coords
        prim_fracs = np.array([s.frac_coords for s in cluster_space.site_specs], dtype=np.float64)
        sc_to_u = np.zeros(len(sc_raw.sites), dtype=np.int64)
        sc_offsets = np.zeros((len(sc_raw.sites), 3), dtype=np.int64)
        template_sites: List[CrystalSite] = []
        sc_lat = p_mat.astype(np.float64) @ p_lat
        sc_inv = np.linalg.inv(sc_lat)
        p_mat_inv = np.linalg.inv(p_mat.astype(np.float64))
        seen_slots: set[Tuple[int, int, int, int]] = set()

        for i, ss in enumerate(sc_raw.sites):
            f_prim_tot = np.asarray(ss.frac_coords, dtype=np.float64) @ p_mat.astype(np.float64)
            df = f_prim_tot[None, :] - prim_fracs
            r_cand = np.round(df)
            rem = df - r_cand
            dists = np.linalg.norm(rem @ p_lat, axis=1)
            u_best = int(np.argmin(dists))
            if float(dists[u_best]) > float(max_site_disp_angstrom):
                raise ValueError(
                    f"Supercell site {i} ({ss.label}) could not be mapped to any primitive site "
                    f"(min unrelaxed distance {float(dists[u_best]):.3f} A > {max_site_disp_angstrom:.3f} A)."
                )
            r_int = _canonicalize_cell_offset(r_cand[u_best].astype(np.int64), p_mat, p_mat_inv)
            slot_key = (u_best, int(r_int[0]), int(r_int[1]), int(r_int[2]))
            if slot_key in seen_slots:
                raise ValueError(
                    f"Supercell site {i} ({ss.label}) collides onto already-assigned ideal site {slot_key}; "
                    "displacement exceeds unique sublattice basin."
                )
            seen_slots.add(slot_key)
            sc_to_u[i] = u_best
            sc_offsets[i] = r_int
            ideal_cart = (prim_fracs[u_best] + r_int.astype(np.float64)) @ p_lat
            ideal_f_sc = _wrap_frac_01(ideal_cart @ sc_inv)
            ideal_cart_wrapped = ideal_f_sc @ sc_lat
            ps = prim.sites[u_best]
            template_sites.append(
                CrystalSite(
                    index=i,
                    label=ps.label,
                    element=ps.element,
                    frac_coords=(float(ideal_f_sc[0]), float(ideal_f_sc[1]), float(ideal_f_sc[2])),
                    cart_coords_angstrom=(
                        float(ideal_cart_wrapped[0]),
                        float(ideal_cart_wrapped[1]),
                        float(ideal_cart_wrapped[2]),
                    ),
                    is_magnetic=ps.is_magnetic,
                    spin_s=ps.spin_s,
                    local_frame_so3=ps.local_frame_so3.copy(),
                )
            )
        template_sc = CrystalStructure(lattice_vectors_angstrom=sc_lat, sites=template_sites, formula=prim.formula)
    else:
        arr = np.asarray(supercell_or_dims, dtype=np.int64)
        if arr.shape == (3,):
            if np.any(arr < 1):
                raise ValueError(f"Supercell dimensions must be >= 1; got {arr.tolist()}.")
            p_mat = np.diag(arr)
        elif arr.shape == (3, 3):
            p_mat = arr.copy()
        else:
            raise ValueError(f"Expected (L1, L2, L3) or 3x3 integer matrix; got shape {arr.shape}.")

        n_cells = abs(int(round(float(np.linalg.det(p_mat)))))
        if n_cells < 1:
            raise ValueError("Supercell transformation matrix P must have |det(P)| >= 1.")
        sc_lat = p_mat.astype(np.float64) @ p_lat
        sc_inv = np.linalg.inv(sc_lat)

        # Enumerate exact N_cells canonical integer lattice points in [0, 1)^3 @ P
        corners = np.array(list(itertools.product([0, 1], repeat=3)), dtype=np.float64) @ p_mat.astype(np.float64)
        lo = np.floor(np.min(corners, axis=0)).astype(np.int64) - 1
        hi = np.ceil(np.max(corners, axis=0)).astype(np.int64) + 1
        grid = np.mgrid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1].reshape(3, -1).T
        p_mat_inv = np.linalg.inv(p_mat.astype(np.float64))
        f_cells = _wrap_frac_01(grid.astype(np.float64) @ p_mat_inv)
        seen_cell_keys: Dict[Tuple[int, int, int], np.ndarray] = {}
        for r_pt, fc in zip(grid, f_cells):
            ck = (
                int(round(float(fc[0]) * _GRID_RES)) % _GRID_RES,
                int(round(float(fc[1]) * _GRID_RES)) % _GRID_RES,
                int(round(float(fc[2]) * _GRID_RES)) % _GRID_RES,
            )
            if ck not in seen_cell_keys:
                seen_cell_keys[ck] = _canonicalize_cell_offset(r_pt, p_mat, p_mat_inv)
        if len(seen_cell_keys) != n_cells:
            raise RuntimeError(f"Expected {n_cells} primitive cells in supercell P, found {len(seen_cell_keys)}.")
        cell_trans = np.array(
            sorted(seen_cell_keys.values(), key=lambda v: (int(v[0]), int(v[1]), int(v[2]))),
            dtype=np.int64,
        )

        template_sites = []
        sc_to_u_list: List[int] = []
        sc_off_list: List[np.ndarray] = []
        idx = 0
        for r_int in cell_trans:
            for u, ps in enumerate(prim.sites):
                f_prim_tot = np.asarray(cluster_space.site_specs[u].frac_coords, dtype=np.float64) + r_int.astype(
                    np.float64
                )
                cart = f_prim_tot @ p_lat
                f_sc = _wrap_frac_01(cart @ sc_inv)
                cart_wrapped = f_sc @ sc_lat
                template_sites.append(
                    CrystalSite(
                        index=idx,
                        label=ps.label,
                        element=ps.element,
                        frac_coords=(float(f_sc[0]), float(f_sc[1]), float(f_sc[2])),
                        cart_coords_angstrom=(
                            float(cart_wrapped[0]),
                            float(cart_wrapped[1]),
                            float(cart_wrapped[2]),
                        ),
                        is_magnetic=ps.is_magnetic,
                        spin_s=ps.spin_s,
                        local_frame_so3=ps.local_frame_so3.copy(),
                    )
                )
                sc_to_u_list.append(u)
                sc_off_list.append(r_int)
                idx += 1
        sc_to_u = np.array(sc_to_u_list, dtype=np.int64)
        sc_offsets = np.array(sc_off_list, dtype=np.int64)
        template_sc = CrystalStructure(lattice_vectors_angstrom=sc_lat, sites=template_sites, formula=prim.formula)

    cell_translations = sc_offsets[sc_to_u == 0]
    if cell_translations.shape[0] != n_cells:
        raise RuntimeError(
            f"Inconsistent supercell mapping: u=0 appeared {cell_translations.shape[0]} times, expected {n_cells}."
        )

    lookup: Dict[Tuple[int, int, int, int], int] = {}
    for i, ts in enumerate(template_sc.sites):
        gx, gy, gz = (int(round(float(c) * _GRID_RES)) % _GRID_RES for c in ts.frac_coords)
        lookup[(int(sc_to_u[i]), gx, gy, gz)] = i

    active_mask = np.array([cluster_space.site_specs[int(u)].is_active for u in sc_to_u], dtype=bool)
    active_sc_indices = np.nonzero(active_mask)[0].astype(np.int64)

    return SupercellMapping(
        cluster_space=cluster_space,
        template_supercell=template_sc,
        supercell_matrix_P=p_mat,
        num_primitive_cells=n_cells,
        sc_to_prim_site=sc_to_u,
        sc_prim_cell_offsets=sc_offsets,
        cell_translations=cell_translations,
        active_sc_indices=active_sc_indices,
        _lookup_grid=lookup,
    )


def compute_correlation_vector(
    cluster_space: ClusterSpace,
    structure_or_occ: CrystalStructure | Sequence[int],
    *,
    mapping: Optional[SupercellMapping] = None,
    lattice_strain_tol: float = 0.12,
    max_site_disp_angstrom: float = 0.65,
) -> np.ndarray:
    r"""
    Evaluates the intensive orbit correlation vector `\bar{\Pi} \in [-1, +1]^{N_{\mathrm{orbits}}}`
    (`\bar{\Pi}_0 = 1.0`), such that `E_{\mathrm{prim}} = \sum_\nu m_\nu J_\nu \bar{\Pi}_\nu`.
    """
    if isinstance(structure_or_occ, CrystalStructure):
        mp = (
            mapping
            if mapping is not None
            else build_supercell_mapping(
                cluster_space,
                structure_or_occ,
                lattice_strain_tol=lattice_strain_tol,
                max_site_disp_angstrom=max_site_disp_angstrom,
            )
        )
        occ = mp.encode_structure(
            structure_or_occ,
            lattice_strain_tol=lattice_strain_tol,
            max_site_disp_angstrom=max_site_disp_angstrom,
        )
    else:
        if mapping is None:
            raise ValueError("Passing raw occupancy codes requires an explicit SupercellMapping.")
        mp = mapping
        occ = np.asarray(structure_or_occ, dtype=np.int64).reshape(-1)

    n_cells = mp.num_primitive_cells
    specs = cluster_space.site_specs
    pbs = cluster_space.point_bases

    # Pre-evaluate phi_alpha(occ[i]) for every supercell site
    max_alpha = max((s.num_species - 1 for s in specs), default=1)
    phi_vals = np.zeros((len(occ), max_alpha + 1), dtype=np.float64)
    phi_vals[:, 0] = 1.0
    for i, code in enumerate(occ):
        m = specs[int(mp.sc_to_prim_site[i])].num_species
        if m >= 2:
            phi_vals[i, 1:m] = pbs[m][int(code), :]

    corr = np.zeros(cluster_space.num_orbits, dtype=np.float64)
    corr[0] = 1.0
    for orb in cluster_space.orbits[1:]:
        acc = 0.0
        for cl in orb.canonical_clusters:
            for r_cell in mp.cell_translations:
                prod = 1.0
                for u, dx, dy, dz, alpha in cl:
                    sc_idx = mp.resolve_supercell_site(
                        u, (int(r_cell[0]) + dx, int(r_cell[1]) + dy, int(r_cell[2]) + dz)
                    )
                    prod *= float(phi_vals[sc_idx, alpha])
                acc += prod
        corr[orb.orbit_index] = acc / float(orb.multiplicity * n_cells)
    return corr


# ============================================================================
# 4. Regularized ECI Fitting & Identifiability / Held-Out Certificate
# ============================================================================


@dataclass(frozen=True)
class TrainingStructureEntry:
    """One first-principles training/validation configuration and its total energy [eV]."""

    structure: CrystalStructure
    total_energy_eV: float
    label: str = ""
    weight: float = 1.0


@dataclass(frozen=True)
class ClusterExpansionCertificate:
    """Identifiability, residual-DOF, LOOCV, and held-out validation audit for a fitted CE."""

    method: str
    regularization_alpha: float
    num_total_structures: int
    num_train_structures: int
    num_holdout_structures: int
    num_orbits: int
    num_nonzero_orbits: int
    design_matrix_rank: int
    residual_dof: int
    condition_number: float
    unidentified_orbit_indices: Tuple[int, ...]
    train_rmse_meV_per_prim: float
    loocv_rmse_meV_per_prim: float
    holdout_rmse_meV_per_prim: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "regularization_alpha": float(self.regularization_alpha),
            "num_total_structures": int(self.num_total_structures),
            "num_train_structures": int(self.num_train_structures),
            "num_holdout_structures": int(self.num_holdout_structures),
            "num_orbits": int(self.num_orbits),
            "num_nonzero_orbits": int(self.num_nonzero_orbits),
            "design_matrix_rank": int(self.design_matrix_rank),
            "residual_dof": int(self.residual_dof),
            "condition_number": float(self.condition_number),
            "unidentified_orbit_indices": list(self.unidentified_orbit_indices),
            "train_rmse_meV_per_prim": float(self.train_rmse_meV_per_prim),
            "loocv_rmse_meV_per_prim": float(self.loocv_rmse_meV_per_prim),
            "holdout_rmse_meV_per_prim": (
                None if self.holdout_rmse_meV_per_prim is None else float(self.holdout_rmse_meV_per_prim)
            ),
        }


@dataclass
class ClusterExpansionModel:
    r"""
    Fitted multi-sublattice Cluster Expansion (`E_{\mathrm{prim}} = \sum_\nu m_\nu J_\nu \bar{\Pi}_\nu`).
    """

    cluster_space: ClusterSpace
    eci_eV: np.ndarray  # J_nu per single cluster instance [eV]
    multiplicity_weighted_eci_eV: np.ndarray  # w_nu = m_nu * J_nu [eV / primitive cell]
    certificate: ClusterExpansionCertificate
    design_matrix: np.ndarray
    target_energies_eV_per_prim: np.ndarray
    predicted_energies_eV_per_prim: np.ndarray
    train_indices: Tuple[int, ...]
    holdout_indices: Tuple[int, ...]
    defect_host_species: Optional[Dict[str, str]] = None

    def predict_energy_per_prim_eV(
        self,
        structure_or_occ: CrystalStructure | Sequence[int],
        *,
        mapping: Optional[SupercellMapping] = None,
        lattice_strain_tol: float = 0.12,
        max_site_disp_angstrom: float = 0.65,
    ) -> float:
        corr = compute_correlation_vector(
            self.cluster_space,
            structure_or_occ,
            mapping=mapping,
            lattice_strain_tol=lattice_strain_tol,
            max_site_disp_angstrom=max_site_disp_angstrom,
        )
        return float(np.dot(corr, self.multiplicity_weighted_eci_eV))

    def predict_total_energy_eV(
        self,
        structure: CrystalStructure,
        *,
        mapping: Optional[SupercellMapping] = None,
        lattice_strain_tol: float = 0.12,
        max_site_disp_angstrom: float = 0.65,
    ) -> float:
        mp = (
            mapping
            if mapping is not None
            else build_supercell_mapping(
                self.cluster_space,
                structure,
                lattice_strain_tol=lattice_strain_tol,
                max_site_disp_angstrom=max_site_disp_angstrom,
            )
        )
        return float(mp.num_primitive_cells) * self.predict_energy_per_prim_eV(
            structure,
            mapping=mp,
            lattice_strain_tol=lattice_strain_tol,
            max_site_disp_angstrom=max_site_disp_angstrom,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "eci_eV": self.eci_eV.tolist(),
            "multiplicity_weighted_eci_eV": self.multiplicity_weighted_eci_eV.tolist(),
            "orbit_labels": [o.label for o in self.cluster_space.orbits],
            "multiplicities": [o.multiplicity for o in self.cluster_space.orbits],
            "certificate": self.certificate.to_dict(),
        }

    @classmethod
    def from_orbit_eci(
        cls,
        cluster_space: ClusterSpace,
        eci_eV: Sequence[float] | Mapping[int | str, float],
        *,
        method: str = "direct_eci",
        defect_host_species: Optional[Mapping[str, str]] = None,
    ) -> "ClusterExpansionModel":
        """
        Constructs a `ClusterExpansionModel` directly from analytical or externally determined
        Effective Cluster Interactions `J_nu` [eV / cluster instance] without requiring a
        regression fit.

        `eci_eV` may be either:
          - a 1D sequence of length `len(cluster_space.orbits)` ordered by `orbit_index`, or
          - a mapping keyed by `orbit_index` (`int`) or `orbit.label` (`str`), with omitted
            orbits set to `0.0`.
        """
        orbits = cluster_space.orbits
        n_orb = len(orbits)
        eci_arr = np.zeros(n_orb, dtype=np.float64)

        if isinstance(eci_eV, Mapping):
            label_to_indices: Dict[str, List[int]] = {}
            for o in orbits:
                label_to_indices.setdefault(o.label, []).append(o.orbit_index)
            for key, val in eci_eV.items():
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"ECI value for orbit {key!r} must be finite, got {val!r}.")
                if isinstance(key, (int, np.integer)):
                    idx = int(key)
                    if not (0 <= idx < n_orb):
                        raise ValueError(f"Orbit index {idx} out of range [0, {n_orb}).")
                    eci_arr[idx] = fval
                else:
                    skey = str(key)
                    if skey not in label_to_indices:
                        raise ValueError(f"Unknown orbit label {skey!r}; available: {sorted(label_to_indices)}.")
                    idxs = label_to_indices[skey]
                    if len(idxs) > 1:
                        raise ValueError(
                            f"Ambiguous orbit label {skey!r} matches {len(idxs)} inequivalent orbits {idxs}; "
                            "specify orbit indices instead."
                        )
                    eci_arr[idxs[0]] = fval
        else:
            raw = np.asarray(eci_eV, dtype=np.float64).reshape(-1)
            if raw.size != n_orb:
                raise ValueError(f"eci_eV length {raw.size} does not match len(cluster_space.orbits)={n_orb}.")
            if not bool(np.all(np.isfinite(raw))):
                raise ValueError("eci_eV must contain only finite values.")
            eci_arr[:] = raw

        mults = np.array([float(o.multiplicity) for o in orbits], dtype=np.float64)
        w_arr = mults * eci_arr
        n_nonzero = int(np.sum(np.abs(w_arr) > 1.0e-12))
        cert = ClusterExpansionCertificate(
            method=str(method),
            regularization_alpha=0.0,
            num_total_structures=0,
            num_train_structures=0,
            num_holdout_structures=0,
            num_orbits=n_orb,
            num_nonzero_orbits=n_nonzero,
            design_matrix_rank=0,
            residual_dof=0,
            condition_number=1.0,
            unidentified_orbit_indices=(),
            train_rmse_meV_per_prim=0.0,
            loocv_rmse_meV_per_prim=0.0,
            holdout_rmse_meV_per_prim=None,
        )
        return cls(
            cluster_space=cluster_space,
            eci_eV=eci_arr,
            multiplicity_weighted_eci_eV=w_arr,
            certificate=cert,
            design_matrix=np.zeros((0, n_orb), dtype=np.float64),
            target_energies_eV_per_prim=np.zeros(0, dtype=np.float64),
            predicted_energies_eV_per_prim=np.zeros(0, dtype=np.float64),
            train_indices=(),
            holdout_indices=(),
            defect_host_species=(dict(defect_host_species) if defect_host_species is not None else None),
        )

    @classmethod
    def from_sublattice_defect_energies(
        cls,
        cluster_space: ClusterSpace,
        defect_formation_energies_eV: Mapping[str, float],
        *,
        pair_interactions_eV: Optional[Mapping[int | str | Tuple[str, str, float] | Tuple[str, str, float, float], float]] = None,
        reference_energy_eV_per_prim: float = 0.0,
        host_species: Optional[str | Mapping[str, str]] = None,
        defect_species: Optional[str | Mapping[str, str]] = None,
    ) -> "ClusterExpansionModel":
        """
        Analytically constructs a binary point-defect / vacancy lattice-gas `ClusterExpansionModel`
        from per-sublattice isolated defect formation energies `E_f^{(L)}` [eV / defect] and
        optional pairwise defect-defect interaction energies `V_nu` [eV / pair] (`V_nu > 0`
        repulsive, `V_nu < 0` attractive).

        In the binary Sanchez basis (`phi = [-1, +1]` for `[host, defect]`, `Delta phi = +2`):
            J_nu              = V_nu / (Delta s_{L1} * Delta s_{L2})   (= V_nu / 4 for standard order),
            J_{1-body(L)}     = (E_f^{(L)} - sum_{nu in pairs} pair_shift(L, nu)) / Delta s_L,
            J_0               = E_ref_prim - sum_{nu > 0} m_nu * J_nu * Pi_nu^{(pristine)},

        so that:
          - pristine host energy per primitive cell equals `reference_energy_eV_per_prim`,
          - creating one isolated defect on sublattice `L` costs exactly `E_f^{(L)}`,
          - creating two defects connected by pair orbit `nu` costs `E_f^{(L1)} + E_f^{(L2)} + V_nu`.
        """
        specs = cluster_space.site_specs
        basis2 = sanchez_point_basis(2)  # shape (2, 1): [[-1.0], [+1.0]]
        sl_names = cluster_space.sublattice_names
        if not sl_names:
            raise ValueError("cluster_space has no active sublattices.")

        n_sites_per_sl: Dict[str, int] = {}
        s_host: Dict[str, float] = {}
        delta_s: Dict[str, float] = {}
        resolved_host_species: Dict[str, str] = {}
        for sl in sl_names:
            sl_specs = [sp for sp in specs if sp.is_active and sp.sublattice_label == sl]
            n_sites_per_sl[sl] = len(sl_specs)
            allowed = sl_specs[0].allowed_species
            if len(allowed) != 2:
                raise ValueError(
                    f"from_sublattice_defect_energies requires binary active sublattices; "
                    f"sublattice {sl!r} has {len(allowed)} species {allowed!r}."
                )
            if sl not in defect_formation_energies_eV:
                raise ValueError(
                    f"Missing defect_formation_energies_eV entry for active sublattice {sl!r}."
                )
            ef_val = float(defect_formation_energies_eV[sl])
            if not math.isfinite(ef_val):
                raise ValueError(f"Non-finite defect formation energy for sublattice {sl!r}: {ef_val!r}.")

            h_sp = (
                host_species[sl]
                if isinstance(host_species, Mapping) and sl in host_species
                else (host_species if isinstance(host_species, str) else None)
            )
            d_sp = (
                defect_species[sl]
                if isinstance(defect_species, Mapping) and sl in defect_species
                else (defect_species if isinstance(defect_species, str) else None)
            )
            if h_sp is not None:
                h_norm = _strip_element_symbol(h_sp)
                if h_norm not in allowed:
                    raise ValueError(f"host_species {h_sp!r} not in sublattice {sl!r} species {allowed!r}.")
                h_code = allowed.index(h_norm)
                d_code = 1 - h_code
            elif d_sp is not None:
                d_norm = _strip_element_symbol(d_sp)
                if d_norm not in allowed:
                    raise ValueError(f"defect_species {d_sp!r} not in sublattice {sl!r} species {allowed!r}.")
                d_code = allowed.index(d_norm)
                h_code = 1 - d_code
            else:
                h_code, d_code = 0, 1
            if d_sp is not None and allowed[d_code] != _strip_element_symbol(d_sp):
                raise ValueError(
                    f"host_species={h_sp!r} and defect_species={d_sp!r} are inconsistent on {sl!r} ({allowed!r})."
                )
            s_h = float(basis2[h_code, 0])
            s_d = float(basis2[d_code, 0])
            s_host[sl] = s_h
            delta_s[sl] = s_d - s_h
            resolved_host_species[sl] = allowed[h_code]

        orbits = cluster_space.orbits
        n_orb = len(orbits)
        eci = np.zeros(n_orb, dtype=np.float64)

        # 1. Assign pair ECIs from physical defect-defect interaction energies V_nu
        if pair_interactions_eV:
            label_to_idx = {o.label: o.orbit_index for o in orbits}
            for key, v_val in pair_interactions_eV.items():
                v_f = float(v_val)
                if not math.isfinite(v_f):
                    raise ValueError(f"Non-finite pair interaction for {key!r}: {v_val!r}.")
                if isinstance(key, (int, np.integer)):
                    idx = int(key)
                    if not (0 <= idx < n_orb) or orbits[idx].order != 2:
                        raise ValueError(f"Pair orbit index {idx} is invalid or not a 2-body orbit.")
                elif isinstance(key, str):
                    if key not in label_to_idx or orbits[label_to_idx[key]].order != 2:
                        raise ValueError(f"Pair orbit label {key!r} not found among 2-body orbits.")
                    idx = label_to_idx[key]
                elif isinstance(key, tuple) and len(key) in (3, 4):
                    sl_a, sl_b = str(key[0]), str(key[1])
                    d_target = float(key[2])
                    d_tol = float(key[3]) if len(key) == 4 else 0.05
                    target_pair = tuple(sorted((sl_a, sl_b)))
                    matches = [
                        o.orbit_index
                        for o in orbits
                        if o.order == 2
                        and tuple(sorted(o.sublattice_labels)) == target_pair
                        and abs(float(o.max_diameter_angstrom) - d_target) <= d_tol
                    ]
                    if len(matches) != 1:
                        raise ValueError(
                            f"Pair selector {key!r} matched {len(matches)} pair orbits (expected 1): {matches}."
                        )
                    idx = matches[0]
                else:
                    raise ValueError(
                        f"Unsupported pair_interactions_eV key {key!r}; use orbit index, orbit label, "
                        "or (sublattice_a, sublattice_b, distance_angstrom[, tol_angstrom])."
                    )
                orb = orbits[idx]
                l0, l1 = orb.sublattice_labels[0], orb.sublattice_labels[1]
                eci[idx] = v_f / (delta_s[l0] * delta_s[l1])

        # 2. Compute exact per-primitive-site pair-background shift for every active site
        pair_shift_per_site: Dict[int, float] = {u: 0.0 for u, sp in enumerate(specs) if sp.is_active}
        for orb in orbits:
            if orb.order != 2:
                continue
            j_nu = float(eci[orb.orbit_index])
            if abs(j_nu) <= 1.0e-30:
                continue
            for cl in orb.canonical_clusters:
                u0 = int(cl[0][0])
                u1 = int(cl[1][0])
                l0 = specs[u0].sublattice_label
                l1 = specs[u1].sublattice_label
                pair_shift_per_site[u0] += delta_s[l0] * s_host[l1] * j_nu
                pair_shift_per_site[u1] += delta_s[l1] * s_host[l0] * j_nu

        # 3. Solve exact 1-body ECIs for each 1-body orbit (preserving exact per-site E_f)
        for orb in orbits:
            if orb.order != 1:
                continue
            u0 = int(orb.representative[0][0])
            sl = orb.sublattice_labels[0]
            ef_sl = float(defect_formation_energies_eV[sl])
            eci[orb.orbit_index] = (ef_sl - pair_shift_per_site[u0]) / delta_s[sl]

        # 4. Solve exact empty-cluster ECI so pristine host has energy reference_energy_eV_per_prim
        e_pristine_nonempty = 0.0
        for orb in orbits:
            if orb.order == 0:
                continue
            j_nu = float(eci[orb.orbit_index])
            if abs(j_nu) <= 1.0e-30:
                continue
            prod_host = 1.0
            for sl_v in orb.sublattice_labels:
                prod_host *= s_host[sl_v]
            e_pristine_nonempty += float(orb.multiplicity) * j_nu * prod_host
        eci[0] = float(reference_energy_eV_per_prim) - e_pristine_nonempty

        return cls.from_orbit_eci(
            cluster_space,
            eci,
            method="analytic_defect_lattice_gas",
            defect_host_species=resolved_host_species,
        )


def _chemical_potential_orbit_basis(
    cluster_space: ClusterSpace,
) -> Tuple[Tuple[str, ...], np.ndarray, np.ndarray]:
    """
    Constructs the exact analytical Sanchez-basis vectors `G` (`n_orbits x n_active_elems`) such that
    `(corr @ G[:, c])` equals the exact per-primitive-cell count of active element `c`, together with an
    orthonormal basis `Q_chem` of the global chemical-potential subspace `range(G)` (which always spans
    the empty cluster `orbit 0` and all linear species reference shifts `sum_s mu_s N_s`).
    """
    active_elems = tuple(
        sorted({el for spec in cluster_space.site_specs if spec.is_active for el in spec.allowed_species})
    )
    n_orb = cluster_space.num_orbits
    g_mat = np.zeros((n_orb, len(active_elems)), dtype=np.float64)
    for c_idx, el in enumerate(active_elems):
        g_mat[0, c_idx] = sum(
            1.0 / float(spec.num_species)
            for spec in cluster_space.site_specs
            if spec.is_active and el in spec.allowed_species
        )
        for orb in cluster_space.orbits[1:]:
            if orb.order != 1:
                continue
            u0, _, _, _, alpha = orb.representative[0]
            spec = cluster_space.site_specs[u0]
            if el in spec.allowed_species:
                m_u = spec.num_species
                code = spec.allowed_species.index(el)
                g_mat[orb.orbit_index, c_idx] = (
                    float(orb.multiplicity) * float(cluster_space.point_bases[m_u][code, alpha - 1]) / float(m_u)
                )
    if g_mat.shape[1] == 0:
        q_chem = np.zeros((n_orb, 1), dtype=np.float64)
        q_chem[0, 0] = 1.0
        return active_elems, g_mat, q_chem
    u_g, s_g, _ = np.linalg.svd(g_mat, full_matrices=False)
    q_chem = u_g[:, s_g > 1.0e-12]
    return active_elems, g_mat, q_chem


def _solve_ridge_with_analytic_loocv(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    sample_weights: np.ndarray,
    penalty_diag: np.ndarray,
    alpha: float,
    *,
    penalty_matrix: Optional[np.ndarray] = None,
    eval_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """
    Weighted Ridge `min_w ||W^{1/2}(X w - y)||_2^2 + alpha * w^T P_reg w` (`P_reg = Gamma^T Gamma`)
    and exact analytic Hat-matrix LOOCV RMSE [eV/prim].

    When `eval_mask` is provided (boolean mask of non-singleton samples), Hat-matrix LOOCV is
    evaluated strictly on `eval_mask` and returns `nan` if any point in `eval_mask` has
    `1 - H_ii <= 1e-5` (preventing `alpha -> 0` from winning by dropping singular points).
    """
    sw = np.sqrt(np.maximum(1.0e-12, sample_weights))
    xw = x_mat * sw[:, None]
    yw = y_vec * sw
    if alpha <= 0.0:
        w, _, _, _ = np.linalg.lstsq(xw, yw, rcond=1.0e-12)
        pinv_a = np.linalg.pinv(xw.T @ xw, rcond=1.0e-12)
    else:
        reg = float(alpha) * (
            penalty_matrix if penalty_matrix is not None else np.diag(penalty_diag * penalty_diag)
        )
        a_mat = xw.T @ xw + reg
        pinv_a = np.linalg.pinv(a_mat, rcond=1.0e-13)
        w = pinv_a @ (xw.T @ yw)

    # Hat diagonal H_ii = xw_i^T A^+ xw_i
    h_diag = np.einsum("ij,jk,ik->i", xw, pinv_a, xw)
    if eval_mask is not None:
        h_eval = h_diag[eval_mask]
        if h_eval.size == 0 or np.any(1.0 - h_eval <= 1.0e-5):
            return w, float("nan")
        raw_res = (y_vec - x_mat @ w)[eval_mask]
        loo_errs = raw_res / (1.0 - h_eval)
        loocv_rmse = math.sqrt(float(np.average(loo_errs * loo_errs, weights=sample_weights[eval_mask])))
        return w, loocv_rmse
    if np.any(1.0 - h_diag <= 1.0e-5):
        return w, float("nan")
    raw_res = y_vec - x_mat @ w
    loo_errs = raw_res / (1.0 - h_diag)
    loocv_rmse = math.sqrt(float(np.average(loo_errs * loo_errs, weights=sample_weights)))
    return w, loocv_rmse


def _solve_lasso_coordinate_descent(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    sample_weights: np.ndarray,
    penalty_diag: np.ndarray,
    alpha: float,
    *,
    max_iter: int = 250,
    tol: float = 1.0e-11,
    return_diagnostics: bool = False,
) -> Any:
    """
    Pure-NumPy active-set cyclical coordinate descent for weighted LASSO
    (`1/(2N) ||W^{1/2}(X w - y)||_2^2 + alpha * sum_{j>=1} gamma_j |w_j|`)
    with explicit KKT optimality verification.
    """
    n_s, n_p = x_mat.shape
    wt = sample_weights / float(np.sum(sample_weights))
    gram = (x_mat.T * wt[None, :]) @ x_mat
    rhs = x_mat.T @ (wt * y_vec)
    diag_g = np.diag(gram).copy()
    thresh = float(alpha) * np.asarray(penalty_diag, dtype=np.float64)
    if n_p > 0:
        thresh[0] = 0.0

    w = np.zeros(n_p, dtype=np.float64)
    if n_p > 0 and diag_g[0] > 1.0e-15:
        w[0] = float(rhs[0] / diag_g[0])
    grad = gram @ w - rhs

    b_scale = max(1.0, float(np.max(np.abs(rhs)))) if n_p > 0 else 1.0
    kkt_tol = max(1.0e-9, 1.0e-7 * b_scale)
    converged = False
    kkt_viol = 0.0

    for _outer in range(max_iter):
        # Full sweep over all coordinates
        for j in range(n_p):
            cj = float(diag_g[j])
            if cj <= 1.0e-15:
                w[j] = 0.0
                continue
            old_j = float(w[j])
            rho_j = cj * old_j - float(grad[j])
            tj = float(thresh[j])
            if rho_j > tj:
                new_j = (rho_j - tj) / cj
            elif rho_j < -tj:
                new_j = (rho_j + tj) / cj
            else:
                new_j = 0.0
            diff = new_j - old_j
            if diff != 0.0:
                w[j] = new_j
                grad += diff * gram[:, j]

        # Active-set inner sweeps for rapid convergence on correlated/dilute designs
        active = [j for j in range(n_p) if diag_g[j] > 1.0e-15 and (j == 0 or w[j] != 0.0)]
        if active:
            for _inner in range(2500):
                max_change = 0.0
                for j in active:
                    cj = float(diag_g[j])
                    old_j = float(w[j])
                    rho_j = cj * old_j - float(grad[j])
                    tj = float(thresh[j])
                    if rho_j > tj:
                        new_j = (rho_j - tj) / cj
                    elif rho_j < -tj:
                        new_j = (rho_j + tj) / cj
                    else:
                        new_j = 0.0
                    diff = new_j - old_j
                    if diff != 0.0:
                        w[j] = new_j
                        grad += diff * gram[:, j]
                        if abs(diff) > max_change:
                            max_change = abs(diff)
                if max_change <= tol:
                    break

        # Exact gradient refresh and KKT optimality check
        grad = gram @ w - rhs
        kkt_viol = 0.0
        for j in range(n_p):
            if diag_g[j] <= 1.0e-15:
                continue
            tj = float(thresh[j])
            gj = float(grad[j])
            if w[j] > 0.0:
                v = abs(gj + tj)
            elif w[j] < 0.0:
                v = abs(gj - tj)
            else:
                v = max(0.0, abs(gj) - tj)
            if v > kkt_viol:
                kkt_viol = v
        if kkt_viol <= kkt_tol:
            converged = True
            break

    if return_diagnostics:
        return w, converged, kkt_viol
    return w


def _fit_lasso_with_chem_proj(
    x_sub: np.ndarray,
    y_sub: np.ndarray,
    w_sub: np.ndarray,
    penalty_diag: np.ndarray,
    alpha: float,
    q_chem: Optional[np.ndarray],
    *,
    return_diagnostics: bool = False,
) -> Any:
    """
    Projects out unpenalized linear species chemical potentials via Frisch-Waugh-Lovell
    weighted orthogonal projection so composition terms remain strictly unpenalized during LASSO.
    """
    if q_chem is None or q_chem.shape[1] == 0:
        return _solve_lasso_coordinate_descent(
            x_sub, y_sub, w_sub, penalty_diag, alpha, return_diagnostics=return_diagnostics
        )
    wt = w_sub / float(np.sum(w_sub))
    sw = np.sqrt(np.maximum(1.0e-15, wt))
    x_chem = x_sub @ q_chem
    u_c, s_c, _ = np.linalg.svd(x_chem * sw[:, None], full_matrices=False)
    s_tol = 1.0e-12 * (float(s_c[0]) if s_c.size > 0 else 1.0)
    u_c = u_c[:, s_c > s_tol]
    x_w = x_sub * sw[:, None]
    y_w = y_sub * sw
    x_perp = (x_w - u_c @ (u_c.T @ x_w)) / sw[:, None]
    y_perp = (y_w - u_c @ (u_c.T @ y_w)) / sw
    w_int, conv, kkt_v = _solve_lasso_coordinate_descent(
        x_perp, y_perp, w_sub, penalty_diag, alpha, return_diagnostics=True
    )
    c_hat, _, _, _ = np.linalg.lstsq(x_chem * sw[:, None], (y_sub - x_sub @ w_int) * sw, rcond=1.0e-12)
    w_tot = w_int + q_chem @ c_hat
    if return_diagnostics:
        return w_tot, conv, kkt_v
    return w_tot


def fit_cluster_expansion(
    cluster_space: ClusterSpace,
    entries: Sequence[TrainingStructureEntry | Tuple[CrystalStructure, float]],
    *,
    method: Literal["ridge", "lasso", "ols"] = "ridge",
    alpha: float | Literal["auto"] = "auto",
    distance_hierarchy_decay: float = 0.15,
    holdout_indices: Optional[Sequence[int]] = None,
    subtract_composition_reference: bool = True,
    lattice_strain_tol: float = 0.12,
    max_site_disp_angstrom: float = 0.65,
) -> ClusterExpansionModel:
    """
    Fits a `ClusterExpansionModel` from `(CrystalStructure, total_energy_eV)` training configurations,
    auditing design-matrix rank, `residual_dof`, `LOOCV`, and optional strictly held-out `holdout_indices`.

    When `subtract_composition_reference=True` (default), the global species chemical-potential subspace
    `sum_s mu_s N_s` is left strictly unpenalized so raw first-principles total energies (with large
    atomic pseudopotential offsets) are invariant under arbitrary element reference shifts while
    preserving exact Sherman-Morrison Hat-matrix LOOCV parity.
    """
    if len(entries) < 2:
        raise ValueError("fit_cluster_expansion requires at least 2 configurations.")

    parsed: List[TrainingStructureEntry] = []
    for item in entries:
        if isinstance(item, TrainingStructureEntry):
            parsed.append(item)
        else:
            st, en = item
            parsed.append(TrainingStructureEntry(structure=st, total_energy_eV=float(en)))

    n_tot = len(parsed)
    n_orb = cluster_space.num_orbits
    x_all = np.zeros((n_tot, n_orb), dtype=np.float64)
    y_all = np.zeros(n_tot, dtype=np.float64)
    w_sample = np.zeros(n_tot, dtype=np.float64)

    for idx, ent in enumerate(parsed):
        en_v = float(ent.total_energy_eV)
        wt_v = float(ent.weight)
        if not math.isfinite(en_v):
            raise ValueError(f"Training structure {idx} has non-finite total_energy_eV={ent.total_energy_eV!r}.")
        if not math.isfinite(wt_v) or wt_v <= 0.0:
            raise ValueError(f"Training structure {idx} has invalid weight={ent.weight!r}; must be positive finite.")
        mp = build_supercell_mapping(
            cluster_space,
            ent.structure,
            lattice_strain_tol=lattice_strain_tol,
            max_site_disp_angstrom=max_site_disp_angstrom,
        )
        x_all[idx, :] = compute_correlation_vector(
            cluster_space,
            ent.structure,
            mapping=mp,
            lattice_strain_tol=lattice_strain_tol,
            max_site_disp_angstrom=max_site_disp_angstrom,
        )
        y_all[idx] = en_v / float(mp.num_primitive_cells)
        w_sample[idx] = wt_v

    hold_set = {int(i) for i in (holdout_indices or ())}
    if any(i < 0 or i >= n_tot for i in hold_set):
        raise ValueError(f"holdout_indices {sorted(hold_set)} out of range for {n_tot} structures.")
    train_idx = tuple(i for i in range(n_tot) if i not in hold_set)
    hold_idx = tuple(sorted(hold_set))
    if len(train_idx) < 2:
        raise ValueError("Need at least 2 training structures after excluding holdout_indices.")

    x_tr = x_all[list(train_idx), :]
    y_tr = y_all[list(train_idx)]
    w_tr = w_sample[list(train_idx)]

    # SVD rank & identifiability audit on training design matrix
    u_svd, s_vals, vt_svd = np.linalg.svd(x_tr, full_matrices=False)
    s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
    rank_tol = max(1.0e-10, 1.0e-10 * s_max)
    rank = int(np.sum(s_vals > rank_tol))
    cond = float(s_max / s_vals[rank - 1]) if (rank > 0 and rank == min(x_tr.shape)) else math.inf

    # Identify columns with any non-trivial nullspace component (1 - captured > 1e-10)
    unidentified: List[int] = []
    if rank < n_orb:
        # Project onto captured row-space basis V_r (shape rank x n_orb)
        v_r = vt_svd[:rank, :]
        captured = np.sum(v_r * v_r, axis=0)
        for j in range(n_orb):
            if float(captured[j]) < 1.0 - 1.0e-10:
                unidentified.append(j)

    # Cluster-hierarchy penalty weights (0 on empty cluster, growing gently with order & diameter)
    penalty = np.zeros(n_orb, dtype=np.float64)
    for orb in cluster_space.orbits[1:]:
        penalty[orb.orbit_index] = float(orb.order) * math.exp(
            float(distance_hierarchy_decay) * float(orb.max_diameter_angstrom)
        )

    q_chem: Optional[np.ndarray] = None
    penalty_matrix: Optional[np.ndarray] = None
    if subtract_composition_reference:
        _, _, q_chem = _chemical_potential_orbit_basis(cluster_space)
        pi_perp = np.eye(n_orb, dtype=np.float64) - q_chem @ q_chem.T
        gamma_eff = penalty[:, None] * pi_perp
        penalty_matrix = gamma_eff.T @ gamma_eff

    m_low = str(method).strip().lower()
    if m_low == "ols":
        if len(train_idx) < n_orb or rank < n_orb:
            raise ValueError(
                f"OLS cluster expansion is underdetermined (n_train={len(train_idx)}, n_orbits={n_orb}, "
                f"rank={rank}); use method='ridge' or 'lasso', or add training structures."
            )
        chosen_alpha = 0.0
        w_fit, loocv_eV = _solve_ridge_with_analytic_loocv(
            x_tr, y_tr, w_tr, penalty, 0.0, penalty_matrix=penalty_matrix
        )
    elif m_low == "ridge":
        if alpha == "auto":
            grid_alphas = np.logspace(-8, 1, 28)
            # Identify structurally unpenalized singleton points (h_ii == 1 even at max alpha)
            # so every candidate alpha is compared on the exact same non-singleton evaluation mask.
            sw_tr = np.sqrt(np.maximum(1.0e-12, w_tr))
            xw_tr = x_tr * sw_tr[:, None]
            reg_hi = float(grid_alphas[-1]) * (
                penalty_matrix if penalty_matrix is not None else np.diag(penalty * penalty)
            )
            pinv_hi = np.linalg.pinv(xw_tr.T @ xw_tr + reg_hi, rcond=1.0e-13)
            h_hi = np.einsum("ij,jk,ik->i", xw_tr, pinv_hi, xw_tr)
            non_singleton_mask = (1.0 - h_hi) > 1.0e-5
            use_mask = non_singleton_mask if int(np.sum(non_singleton_mask)) >= 2 else None

            best_loo = math.inf
            chosen_alpha = 1.0e-4
            w_fit = np.zeros(n_orb, dtype=np.float64)
            found_valid_loo = False
            for cand_a in grid_alphas:
                w_cand, loo_cand = _solve_ridge_with_analytic_loocv(
                    x_tr,
                    y_tr,
                    w_tr,
                    penalty,
                    float(cand_a),
                    penalty_matrix=penalty_matrix,
                    eval_mask=use_mask,
                )
                if math.isfinite(loo_cand) and loo_cand < best_loo:
                    best_loo = loo_cand
                    chosen_alpha = float(cand_a)
                    w_fit = w_cand
                    found_valid_loo = True
            if not found_valid_loo:
                chosen_alpha = 1.0e-2
                w_fit, best_loo = _solve_ridge_with_analytic_loocv(
                    x_tr, y_tr, w_tr, penalty, chosen_alpha, penalty_matrix=penalty_matrix
                )
            else:
                # Recompute full-set analytic LOOCV for reporting (falls through to explicit LOO if singular)
                _, loocv_full = _solve_ridge_with_analytic_loocv(
                    x_tr, y_tr, w_tr, penalty, chosen_alpha, penalty_matrix=penalty_matrix
                )
                best_loo = loocv_full
            loocv_eV = best_loo
        else:
            chosen_alpha = float(alpha)
            if chosen_alpha < 0.0:
                raise ValueError("Ridge alpha must be >= 0.")
            w_fit, loocv_eV = _solve_ridge_with_analytic_loocv(
                x_tr, y_tr, w_tr, penalty, chosen_alpha, penalty_matrix=penalty_matrix
            )
        # For small training sets, verify LOOCV via explicit (N-1) refits when analytic Hat LOOCV is nan/ill-conditioned
        if (not math.isfinite(loocv_eV)) and len(train_idx) <= 48:
            sq_e_loo = []
            for i_loo in range(len(train_idx)):
                mask_loo = np.ones(len(train_idx), dtype=bool)
                mask_loo[i_loo] = False
                w_i, _ = _solve_ridge_with_analytic_loocv(
                    x_tr[mask_loo], y_tr[mask_loo], w_tr[mask_loo], penalty, chosen_alpha, penalty_matrix=penalty_matrix
                )
                sq_e_loo.append(float((y_tr[i_loo] - float(x_tr[i_loo] @ w_i)) ** 2))
            loocv_eV = math.sqrt(float(np.average(sq_e_loo, weights=w_tr)))
    elif m_low == "lasso":
        if alpha == "auto" and len(train_idx) < 3:
            raise ValueError(
                "LASSO cluster expansion with alpha='auto' requires at least 3 training structures "
                f"(after excluding holdout_indices) so each CV fold has >= 2 training samples; got {len(train_idx)}."
            )

        def _lasso_cv_rmse(cand_a: float) -> float:
            k_folds = min(len(train_idx), 8)
            sq_errs: List[float] = []
            sq_wts: List[float] = []
            for f_id in range(k_folds):
                val_mask = np.arange(len(train_idx)) % k_folds == f_id
                tr_mask = ~val_mask
                if int(np.sum(tr_mask)) < 2:
                    continue
                wf = _fit_lasso_with_chem_proj(
                    x_tr[tr_mask], y_tr[tr_mask], w_tr[tr_mask], penalty, cand_a, q_chem
                )
                err_f = y_tr[val_mask] - x_tr[val_mask] @ wf
                for e_v, wt_v in zip(err_f, w_tr[val_mask]):
                    sq_errs.append(float(e_v * e_v))
                    sq_wts.append(float(wt_v))
            if not sq_wts or float(sum(sq_wts)) <= 0.0:
                return math.nan
            return math.sqrt(float(np.average(sq_errs, weights=sq_wts)))

        if alpha == "auto":
            grid_alphas = np.logspace(-6, -1, 16)
            best_cv = math.inf
            chosen_alpha = 1.0e-4
            for cand_a in grid_alphas:
                cv_val = _lasso_cv_rmse(float(cand_a))
                if cv_val < best_cv:
                    best_cv = cv_val
                    chosen_alpha = float(cand_a)
            loocv_eV = best_cv
        else:
            chosen_alpha = float(alpha)
            if chosen_alpha < 0.0:
                raise ValueError("LASSO alpha must be >= 0.")
            loocv_eV = _lasso_cv_rmse(chosen_alpha)
        w_fit, lasso_conv, lasso_kkt = _fit_lasso_with_chem_proj(
            x_tr, y_tr, w_tr, penalty, chosen_alpha, q_chem, return_diagnostics=True
        )
        if not lasso_conv:
            import warnings as _warnings

            _warnings.warn(
                f"LASSO coordinate descent did not reach KKT optimality tolerance "
                f"(max KKT residual={lasso_kkt:.3e} at alpha={chosen_alpha:.3e}).",
                UserWarning,
                stacklevel=2,
            )
    else:
        raise ValueError(f"Unknown method {method!r}; expected 'ridge', 'lasso', or 'ols'.")

    mults = np.array([o.multiplicity for o in cluster_space.orbits], dtype=np.float64)
    eci_eV = w_fit / mults
    pred_all = x_all @ w_fit
    tr_res = y_tr - pred_all[list(train_idx)]
    train_rmse_eV = math.sqrt(float(np.average(tr_res * tr_res, weights=w_tr)))

    hold_rmse_meV: Optional[float] = None
    if hold_idx:
        h_res = y_all[list(hold_idx)] - pred_all[list(hold_idx)]
        h_wt = w_sample[list(hold_idx)]
        hold_rmse_meV = 1000.0 * math.sqrt(float(np.average(h_res * h_res, weights=h_wt)))

    n_nonzero = int(np.sum(np.abs(w_fit) > 1.0e-12))
    eff_dof_used = min(rank, n_nonzero) if m_low == "lasso" else rank
    res_dof = int(len(train_idx)) - int(eff_dof_used)

    cert = ClusterExpansionCertificate(
        method=m_low,
        regularization_alpha=float(chosen_alpha),
        num_total_structures=n_tot,
        num_train_structures=len(train_idx),
        num_holdout_structures=len(hold_idx),
        num_orbits=n_orb,
        num_nonzero_orbits=n_nonzero,
        design_matrix_rank=rank,
        residual_dof=res_dof,
        condition_number=cond,
        unidentified_orbit_indices=tuple(unidentified),
        train_rmse_meV_per_prim=1000.0 * train_rmse_eV,
        loocv_rmse_meV_per_prim=1000.0 * loocv_eV,
        holdout_rmse_meV_per_prim=hold_rmse_meV,
    )
    return ClusterExpansionModel(
        cluster_space=cluster_space,
        eci_eV=eci_eV,
        multiplicity_weighted_eci_eV=w_fit,
        certificate=cert,
        design_matrix=x_all,
        target_energies_eV_per_prim=y_all,
        predicted_energies_eV_per_prim=pred_all,
        train_indices=train_idx,
        holdout_indices=hold_idx,
    )


# ============================================================================
# 5. Compiled Local-DeltaE Supercell Hamiltonian & Configurational Monte Carlo
# ============================================================================


@dataclass
class CompiledSupercellHamiltonian:
    """
    Precompiled supercell lookup tables collapsing all `1`-, `2`-, and `3`-body decorated orbits
    into `O(z)` per-site local energy tables for fast Configurational Monte Carlo.
    """

    mapping: SupercellMapping
    max_species: int
    const_energy_eV: float
    singlet_table_eV: np.ndarray  # shape (N_sc, M_max)
    pair_sites: np.ndarray  # shape (N_pairs, 2) with i < j
    pair_tables_eV: np.ndarray  # shape (N_pairs, M_max, M_max)
    site_to_pairs: Tuple[Tuple[Tuple[int, int, int], ...], ...]  # site i -> ((pair_id, partner_j, side_0_or_1), ...)
    pair_lookup: Dict[Tuple[int, int], int]
    triplet_sites: np.ndarray  # shape (N_tri, 3) with i < j < k
    triplet_tables_eV: np.ndarray  # shape (N_tri, M_max, M_max, M_max)
    site_to_triplets: Tuple[Tuple[Tuple[int, int, int, int], ...], ...]  # site i -> ((tri_id, pos_012, j, k), ...)
    applied_chemical_potentials_eV: Dict[str, float] = field(default_factory=dict)

    def with_chemical_potentials(self, chemical_potentials_eV: Mapping[str, float]) -> "CompiledSupercellHamiltonian":
        if not chemical_potentials_eV:
            return self
        if self.applied_chemical_potentials_eV:
            raise ValueError(
                "CompiledSupercellHamiltonian already has chemical_potentials_eV baked in "
                f"({self.applied_chemical_potentials_eV}); pass chemical_potentials_eV only once."
            )
        mp = self.mapping
        specs = mp.cluster_space.site_specs
        valid_elems = {el for sp in specs if sp.is_active for el in sp.allowed_species}
        unknown = sorted(set(chemical_potentials_eV.keys()) - valid_elems)
        if unknown:
            raise ValueError(
                f"Unknown species {unknown!r} in chemical_potentials_eV; active species are {sorted(valid_elems)}."
            )
        new_singlet = self.singlet_table_eV.copy()
        for i in range(new_singlet.shape[0]):
            sp = specs[int(mp.sc_to_prim_site[i])].allowed_species
            for code, elem in enumerate(sp):
                if elem in chemical_potentials_eV:
                    new_singlet[i, code] -= float(chemical_potentials_eV[elem])
        return CompiledSupercellHamiltonian(
            mapping=self.mapping,
            max_species=self.max_species,
            const_energy_eV=self.const_energy_eV,
            singlet_table_eV=new_singlet,
            pair_sites=self.pair_sites,
            pair_tables_eV=self.pair_tables_eV,
            site_to_pairs=self.site_to_pairs,
            pair_lookup=self.pair_lookup,
            triplet_sites=self.triplet_sites,
            triplet_tables_eV=self.triplet_tables_eV,
            site_to_triplets=self.site_to_triplets,
            applied_chemical_potentials_eV={str(k): float(v) for k, v in chemical_potentials_eV.items()},
        )

    def total_energy_eV(self, occ: np.ndarray) -> float:
        e = float(self.const_energy_eV) + float(
            np.sum(self.singlet_table_eV[np.arange(occ.size), occ])
        )
        if self.pair_sites.shape[0] > 0:
            p_i = self.pair_sites[:, 0]
            p_j = self.pair_sites[:, 1]
            e += float(
                np.sum(self.pair_tables_eV[np.arange(self.pair_sites.shape[0]), occ[p_i], occ[p_j]])
            )
        if self.triplet_sites.shape[0] > 0:
            t_i = self.triplet_sites[:, 0]
            t_j = self.triplet_sites[:, 1]
            t_k = self.triplet_sites[:, 2]
            e += float(
                np.sum(
                    self.triplet_tables_eV[
                        np.arange(self.triplet_sites.shape[0]), occ[t_i], occ[t_j], occ[t_k]
                    ]
                )
            )
        return e

    def delta_energy_single_flip_eV(self, occ: np.ndarray, site_i: int, new_code: int) -> float:
        old_code = int(occ[site_i])
        if old_code == new_code:
            return 0.0
        de = float(self.singlet_table_eV[site_i, new_code] - self.singlet_table_eV[site_i, old_code])
        p_tabs = self.pair_tables_eV
        for pid, partner_j, side in self.site_to_pairs[site_i]:
            cj = int(occ[partner_j])
            if side == 0:
                de += float(p_tabs[pid, new_code, cj] - p_tabs[pid, old_code, cj])
            else:
                de += float(p_tabs[pid, cj, new_code] - p_tabs[pid, cj, old_code])
        t_tabs = self.triplet_tables_eV
        for tid, pos, s_other1, s_other2 in self.site_to_triplets[site_i]:
            c1 = int(occ[s_other1])
            c2 = int(occ[s_other2])
            if pos == 0:
                de += float(t_tabs[tid, new_code, c1, c2] - t_tabs[tid, old_code, c1, c2])
            elif pos == 1:
                de += float(t_tabs[tid, c1, new_code, c2] - t_tabs[tid, c1, old_code, c2])
            else:
                de += float(t_tabs[tid, c1, c2, new_code] - t_tabs[tid, c1, c2, old_code])
        return de

    def delta_energy_swap_eV(
        self,
        occ: np.ndarray,
        site_i: int,
        new_code_i: int,
        site_j: int,
        new_code_j: int,
    ) -> float:
        r"""
        Exact `O(z)` `\Delta E` for simultaneous update `(occ[i], occ[j]) -> (new_code_i, new_code_j)`
        without mutating `occ` permanently and without double-counting shared pairs/triplets.
        """
        old_i = int(occ[site_i])
        old_j = int(occ[site_j])
        de1 = self.delta_energy_single_flip_eV(occ, site_i, new_code_i)
        occ[site_i] = new_code_i
        de2 = self.delta_energy_single_flip_eV(occ, site_j, new_code_j)
        occ[site_i] = old_i
        occ[site_j] = old_j
        return de1 + de2


def compile_supercell_hamiltonian(
    model_or_space: ClusterExpansionModel | ClusterSpace,
    supercell_or_dims: CrystalStructure | Tuple[int, int, int] | Sequence[Sequence[int]],
    *,
    eci_eV: Optional[Sequence[float]] = None,
    chemical_potentials_eV: Optional[Mapping[str, float]] = None,
) -> CompiledSupercellHamiltonian:
    """
    Precompiles a `ClusterExpansionModel` (or `ClusterSpace` + `eci_eV`) and optional semi-grand-canonical
    species chemical potentials `-sum_s mu_s N_s` into fast supercell interaction tables.
    """
    if isinstance(model_or_space, ClusterExpansionModel):
        cs = model_or_space.cluster_space
        j_vec = np.asarray(model_or_space.eci_eV if eci_eV is None else eci_eV, dtype=np.float64)
    else:
        cs = model_or_space
        if eci_eV is None:
            raise ValueError("eci_eV is required when compiling directly from ClusterSpace.")
        j_vec = np.asarray(eci_eV, dtype=np.float64)

    if j_vec.size != cs.num_orbits:
        raise ValueError(f"eci_eV length {j_vec.size} != num_orbits {cs.num_orbits}.")

    mp = build_supercell_mapping(cs, supercell_or_dims)
    n_sc = len(mp.template_supercell.sites)
    n_cells = mp.num_primitive_cells
    specs = cs.site_specs
    pbs = cs.point_bases
    m_max = max(s.num_species for s in specs)

    const_e = float(n_cells) * float(cs.orbits[0].multiplicity) * float(j_vec[0])
    singlet_tab = np.zeros((n_sc, m_max), dtype=np.float64)

    if chemical_potentials_eV:
        valid_elems = {el for sp in specs if sp.is_active for el in sp.allowed_species}
        unknown = sorted(set(chemical_potentials_eV.keys()) - valid_elems)
        if unknown:
            raise ValueError(
                f"Unknown species {unknown!r} in chemical_potentials_eV; active species are {sorted(valid_elems)}."
            )
        for i in range(n_sc):
            sp = specs[int(mp.sc_to_prim_site[i])].allowed_species
            for code, elem in enumerate(sp):
                if elem in chemical_potentials_eV:
                    singlet_tab[i, code] -= float(chemical_potentials_eV[elem])

    pair_map: Dict[Tuple[int, int], np.ndarray] = {}
    triplet_map: Dict[Tuple[int, int, int], np.ndarray] = {}

    for orb in cs.orbits[1:]:
        j_val = float(j_vec[orb.orbit_index])
        if abs(j_val) <= 1.0e-15:
            continue
        for cl in orb.canonical_clusters:
            for r_cell in mp.cell_translations:
                sc_verts: List[Tuple[int, np.ndarray]] = []
                for u, dx, dy, dz, alpha in cl:
                    sc_idx = mp.resolve_supercell_site(
                        u, (int(r_cell[0]) + dx, int(r_cell[1]) + dy, int(r_cell[2]) + dz)
                    )
                    m_u = specs[u].num_species
                    vec = np.zeros(m_max, dtype=np.float64)
                    vec[:m_u] = pbs[m_u][:, alpha - 1]
                    sc_verts.append((sc_idx, vec))

                # Collapse any periodic self-overlaps in tiny supercells cleanly by grouping identical sc_idx
                by_site: Dict[int, np.ndarray] = {}
                for sc_idx, vec in sc_verts:
                    if sc_idx in by_site:
                        by_site[sc_idx] = by_site[sc_idx] * vec
                    else:
                        by_site[sc_idx] = vec.copy()

                uniq_sites = sorted(by_site.keys())
                k_eff = len(uniq_sites)
                if k_eff == 1:
                    s0 = uniq_sites[0]
                    singlet_tab[s0, :] += j_val * by_site[s0]
                elif k_eff == 2:
                    s0, s1 = uniq_sites[0], uniq_sites[1]
                    key2 = (s0, s1)
                    if key2 not in pair_map:
                        pair_map[key2] = np.zeros((m_max, m_max), dtype=np.float64)
                    pair_map[key2] += j_val * np.outer(by_site[s0], by_site[s1])
                elif k_eff == 3:
                    s0, s1, s2 = uniq_sites[0], uniq_sites[1], uniq_sites[2]
                    key3 = (s0, s1, s2)
                    if key3 not in triplet_map:
                        triplet_map[key3] = np.zeros((m_max, m_max, m_max), dtype=np.float64)
                    triplet_map[key3] += j_val * np.einsum("i,j,k->ijk", by_site[s0], by_site[s1], by_site[s2])

    pair_keys = sorted(pair_map.keys())
    pair_sites = np.array(pair_keys, dtype=np.int64).reshape(-1, 2) if pair_keys else np.zeros((0, 2), dtype=np.int64)
    pair_tables = (
        np.stack([pair_map[k] for k in pair_keys], axis=0)
        if pair_keys
        else np.zeros((0, m_max, m_max), dtype=np.float64)
    )
    pair_lookup = {k: pid for pid, k in enumerate(pair_keys)}
    s2p: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_sc)]
    for pid, (s0, s1) in enumerate(pair_keys):
        s2p[s0].append((pid, s1, 0))
        s2p[s1].append((pid, s0, 1))

    tri_keys = sorted(triplet_map.keys())
    tri_sites = np.array(tri_keys, dtype=np.int64).reshape(-1, 3) if tri_keys else np.zeros((0, 3), dtype=np.int64)
    tri_tables = (
        np.stack([triplet_map[k] for k in tri_keys], axis=0)
        if tri_keys
        else np.zeros((0, m_max, m_max, m_max), dtype=np.float64)
    )
    s2t: List[List[Tuple[int, int, int, int]]] = [[] for _ in range(n_sc)]
    for tid, (s0, s1, s2) in enumerate(tri_keys):
        s2t[s0].append((tid, 0, s1, s2))
        s2t[s1].append((tid, 1, s0, s2))
        s2t[s2].append((tid, 2, s0, s1))

    return CompiledSupercellHamiltonian(
        mapping=mp,
        max_species=m_max,
        const_energy_eV=const_e,
        singlet_table_eV=singlet_tab,
        pair_sites=pair_sites,
        pair_tables_eV=pair_tables,
        site_to_pairs=tuple(tuple(lst) for lst in s2p),
        pair_lookup=pair_lookup,
        triplet_sites=tri_sites,
        triplet_tables_eV=tri_tables,
        site_to_triplets=tuple(tuple(lst) for lst in s2t),
        applied_chemical_potentials_eV={str(k): float(v) for k, v in (chemical_potentials_eV or {}).items()},
    )


def compute_warren_cowley_sro(
    mapping: SupercellMapping,
    occ: Sequence[int],
    *,
    cutoff_angstrom: float = 4.5,
    shell_tol_angstrom: float = 2.0e-2,
) -> List[Dict[str, Any]]:
    r"""
    Computes active-site neighbor-shell **Warren-Cowley short-range order (`SRO`)** parameters
    `\alpha_n^{A,B} = 1 - P_n(B | A) / c_B` across all active sites of `mapping`:
      - `\alpha_n^{A,B} = 0`: uncorrelated random solid solution,
      - `\alpha_n^{A,B} < 0` (`A != B`): short-range `A-B` attraction / ordering,
      - `\alpha_n^{A,B} > 0` (`A != B`): `A-B` repulsion / phase-separation tendency (`A-A` clustering).
    """
    arr = np.asarray(occ, dtype=np.int64).reshape(-1)
    cs = mapping.cluster_space
    sc = mapping.template_supercell
    sc_lat = sc.lattice_vectors_angstrom
    act = mapping.active_sc_indices
    if act.size == 0 or float(cutoff_angstrom) <= 1.0e-7:
        return []

    elem_at_site = [
        cs.site_specs[int(mapping.sc_to_prim_site[int(i)])].allowed_species[int(arr[int(i)])]
        for i in range(len(sc.sites))
    ]
    act_elems = [elem_at_site[int(i)] for i in act]
    uniq_elems = sorted(set(act_elems))
    elem_to_code = {el: idx for idx, el in enumerate(uniq_elems)}
    n_u = len(uniq_elems)

    # Multi-sublattice domain concentrations: on multi-sublattice crystals, random P(B | A) in a shell
    # equals the mean concentration of B on the destination sites' sublattice domains (not global average).
    dom_keys: Dict[Tuple[str, Tuple[str, ...]], int] = {}
    site_dom = np.full(len(sc.sites), -1, dtype=np.int64)
    for i in act:
        ii = int(i)
        sp_i = cs.site_specs[int(mapping.sc_to_prim_site[ii])]
        dk = (sp_i.sublattice_label, sp_i.allowed_species)
        if dk not in dom_keys:
            dom_keys[dk] = len(dom_keys)
        site_dom[ii] = dom_keys[dk]
    n_dom = len(dom_keys)
    dom_conc = np.zeros((n_dom, n_u), dtype=np.float64)
    dom_tot = np.zeros(n_dom, dtype=np.float64)
    for i in act:
        ii = int(i)
        d_i = int(site_dom[ii])
        dom_conc[d_i, elem_to_code[elem_at_site[ii]]] += 1.0
        dom_tot[d_i] += 1.0
    for d_i in range(n_dom):
        if dom_tot[d_i] > 0.0:
            dom_conc[d_i, :] /= dom_tot[d_i]

    # Vectorized periodic active-active neighbor shell enumeration (cached per mapping + cutoff)
    cache_key = (round(float(cutoff_angstrom), 6), round(float(shell_tol_angstrom), 6))
    sro_cache: Dict[Tuple[float, float], List[Tuple[float, np.ndarray, np.ndarray]]] = getattr(
        mapping, "_sro_shell_cache", {}
    )
    if cache_key not in sro_cache:
        n1, n2, n3 = _lattice_search_bounds(sc_lat, cutoff_angstrom)
        act_fracs = np.array([sc.sites[int(i)].frac_coords for i in act], dtype=np.float64)
        base_df = act_fracs[None, :, :] - act_fracs[:, None, :]  # (N_act, N_act, 3)
        all_d: List[np.ndarray] = []
        all_src: List[np.ndarray] = []
        all_dst: List[np.ndarray] = []
        c_lim = float(cutoff_angstrom) + 1.0e-7
        off_diag = ~np.eye(act.size, dtype=bool)
        for dx in range(-n1, n1 + 1):
            for dy in range(-n2, n2 + 1):
                for dz in range(-n3, n3 + 1):
                    shift = np.array([dx, dy, dz], dtype=np.float64)
                    dists = np.linalg.norm((base_df + shift[None, None, :]) @ sc_lat, axis=2)
                    mask = off_diag & (dists > 1.0e-7) & (dists <= c_lim)
                    if np.any(mask):
                        a_idx, b_idx = np.nonzero(mask)
                        all_d.append(dists[a_idx, b_idx])
                        all_src.append(act[a_idx])
                        all_dst.append(act[b_idx])
        shells_cached: List[Tuple[float, np.ndarray, np.ndarray]] = []
        if all_d:
            d_cat = np.concatenate(all_d)
            s_cat = np.concatenate(all_src)
            t_cat = np.concatenate(all_dst)
            order = np.argsort(d_cat)
            d_s = d_cat[order]
            s_s = s_cat[order]
            t_s = t_cat[order]
            start = 0
            r_ref = float(d_s[0])
            for k in range(1, d_s.size):
                if float(d_s[k]) - r_ref > float(shell_tol_angstrom):
                    shells_cached.append((r_ref, s_s[start:k], t_s[start:k]))
                    start = k
                    r_ref = float(d_s[k])
            shells_cached.append((r_ref, s_s[start:], t_s[start:]))
        sro_cache[cache_key] = shells_cached
        try:
            object.__setattr__(mapping, "_sro_shell_cache", sro_cache)
        except Exception:
            pass
    shells_cached = sro_cache[cache_key]

    site_code = np.full(len(sc.sites), -1, dtype=np.int64)
    for i in act:
        ii = int(i)
        site_code[ii] = elem_to_code[elem_at_site[ii]]

    out: List[Dict[str, Any]] = []
    for sh_id, (r_ref, src_arr, dst_arr) in enumerate(shells_cached, start=1):
        sc_codes = site_code[src_arr]
        ds_codes = site_code[dst_arr]
        ds_doms = site_dom[dst_arr]
        by_src_arr = np.bincount(sc_codes, minlength=n_u)
        by_pair_arr = np.bincount(sc_codes * n_u + ds_codes, minlength=n_u * n_u).reshape(n_u, n_u)
        # Expected random pair count E[N(A->B)] = sum_{bonds (i->j) with elem(i)==A} c_{dom(j)}(B)
        exp_pair = np.zeros((n_u, n_u), dtype=np.float64)
        for ia in range(n_u):
            m_a = sc_codes == ia
            if np.any(m_a):
                exp_pair[ia, :] = np.sum(dom_conc[ds_doms[m_a]], axis=0)
        alpha_map: Dict[str, float] = {}
        for ia, ea in enumerate(uniq_elems):
            cnt_a = int(by_src_arr[ia])
            if cnt_a == 0:
                continue
            for ib, eb in enumerate(uniq_elems):
                p_rand = float(exp_pair[ia, ib]) / float(cnt_a)
                if p_rand <= 1.0e-12 or p_rand >= 1.0 - 1.0e-12:
                    continue
                p_b_given_a = float(by_pair_arr[ia, ib]) / float(cnt_a)
                alpha_map[f"{ea}-{eb}"] = 1.0 - (p_b_given_a / p_rand)
        out.append(
            {
                "shell_index": sh_id,
                "distance_angstrom": float(r_ref),
                "directed_pair_count": int(src_arr.size),
                "warren_cowley_alpha": alpha_map,
            }
        )
    return out


def _compute_averaged_warren_cowley_sro(
    mapping: SupercellMapping,
    occ_snapshots: Sequence[np.ndarray] | np.ndarray,
    *,
    cutoff_angstrom: float = 4.5,
    shell_tol_angstrom: float = 2.0e-2,
    n_jackknife_blocks: int = 8,
) -> List[Dict[str, Any]]:
    """Ensemble-averaged Warren-Cowley SRO across MC production snapshots with block-jackknife SEM."""
    snaps = np.asarray(occ_snapshots, dtype=np.int64)
    if snaps.ndim == 1:
        snaps = snaps[None, :]
    n_snaps = int(snaps.shape[0])
    if n_snaps == 0 or float(cutoff_angstrom) <= 1.0e-7 or mapping.active_sc_indices.size == 0:
        return []
    if n_snaps == 1:
        return compute_warren_cowley_sro(
            mapping, snaps[0], cutoff_angstrom=cutoff_angstrom, shell_tol_angstrom=shell_tol_angstrom
        )
    # Prime shell cache once and average per-snapshot SRO tables cleanly
    per_snap = [
        compute_warren_cowley_sro(
            mapping, snaps[k], cutoff_angstrom=cutoff_angstrom, shell_tol_angstrom=shell_tol_angstrom
        )
        for k in range(n_snaps)
    ]
    n_shells = len(per_snap[0])
    out: List[Dict[str, Any]] = []
    for sh_i in range(n_shells):
        base = per_snap[0][sh_i]
        all_keys = sorted({k for ps in per_snap for k in ps[sh_i]["warren_cowley_alpha"].keys()})
        alpha_mean: Dict[str, float] = {}
        alpha_sem: Dict[str, float] = {}
        for key in all_keys:
            vals = np.array(
                [ps[sh_i]["warren_cowley_alpha"][key] for ps in per_snap if key in ps[sh_i]["warren_cowley_alpha"]],
                dtype=np.float64,
            )
            if vals.size == 0:
                continue
            alpha_mean[key] = float(np.mean(vals))
            b = min(max(2, int(n_jackknife_blocks)), int(vals.size))
            if b >= 2 and vals.size >= 2:
                bm = np.mean(vals[: (vals.size // b) * b].reshape(b, -1), axis=1)
                gm = float(np.mean(bm))
                alpha_sem[key] = math.sqrt(float(np.sum((bm - gm) ** 2)) / float(b * (b - 1)))
            else:
                alpha_sem[key] = 0.0
        out.append(
            {
                "shell_index": base["shell_index"],
                "distance_angstrom": base["distance_angstrom"],
                "directed_pair_count": base["directed_pair_count"],
                "warren_cowley_alpha": alpha_mean,
                "warren_cowley_alpha_sem": alpha_sem,
                "num_snapshots": n_snaps,
            }
        )
    return out


@dataclass
class ConfigurationalTemperaturePoint:
    """Thermodynamic averages at one temperature `T` [K] in Configurational Monte Carlo."""

    temperature_K: float
    mean_energy_eV_per_prim: float
    energy_sem_eV_per_prim: float
    heat_capacity_kB_per_prim: float
    acceptance_rate: float
    replica_swap_acceptance_rate: float
    sublattice_occupancies: Dict[str, Dict[str, float]]
    sublattice_occupancy_sems: Dict[str, Dict[str, float]]
    warren_cowley_shells: List[Dict[str, Any]]
    final_structure: CrystalStructure
    free_energy_eV_per_prim: Optional[float] = None
    entropy_kB_per_prim: Optional[float] = None
    energy_tau_int_sweeps: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "temperature_K": float(self.temperature_K),
            "mean_energy_eV_per_prim": float(self.mean_energy_eV_per_prim),
            "energy_sem_eV_per_prim": float(self.energy_sem_eV_per_prim),
            "heat_capacity_kB_per_prim": float(self.heat_capacity_kB_per_prim),
            "acceptance_rate": float(self.acceptance_rate),
            "replica_swap_acceptance_rate": float(self.replica_swap_acceptance_rate),
            "sublattice_occupancies": self.sublattice_occupancies,
            "sublattice_occupancy_sems": self.sublattice_occupancy_sems,
            "warren_cowley_shells": self.warren_cowley_shells,
        }
        if self.free_energy_eV_per_prim is not None:
            out["free_energy_eV_per_prim"] = float(self.free_energy_eV_per_prim)
        if self.entropy_kB_per_prim is not None:
            out["entropy_kB_per_prim"] = float(self.entropy_kB_per_prim)
        if self.energy_tau_int_sweeps is not None:
            out["energy_tau_int_sweeps"] = float(self.energy_tau_int_sweeps)
        return out


@dataclass
class ConfigurationalMCResult:
    """Full multi-temperature Parallel-Tempering Configurational Monte Carlo report."""

    ensemble: str
    temperatures_K: Tuple[float, ...]
    points: Tuple[ConfigurationalTemperaturePoint, ...]
    lowest_energy_eV_per_prim: float
    lowest_energy_structure: CrystalStructure
    max_energy_drift_eV: float
    num_primitive_cells: int
    num_active_sites: int
    infinite_temp_entropy_kB_per_prim: Optional[float] = None
    infinite_temp_mean_energy_eV_per_prim: Optional[float] = None
    stm_commits: int = 0
    backend: str = "python"
    allow_inter_sublattice_swaps: bool = True

    def point_at(self, temperature_K: float) -> ConfigurationalTemperaturePoint:
        return min(self.points, key=lambda p: abs(p.temperature_K - float(temperature_K)))

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "ensemble": self.ensemble,
            "temperatures_K": [float(t) for t in self.temperatures_K],
            "lowest_energy_eV_per_prim": float(self.lowest_energy_eV_per_prim),
            "max_energy_drift_eV": float(self.max_energy_drift_eV),
            "num_primitive_cells": int(self.num_primitive_cells),
            "num_active_sites": int(self.num_active_sites),
            "stm_commits": int(self.stm_commits),
            "backend": str(self.backend),
            "points": [p.to_dict() for p in self.points],
        }
        if self.infinite_temp_entropy_kB_per_prim is not None:
            out["infinite_temp_entropy_kB_per_prim"] = float(self.infinite_temp_entropy_kB_per_prim)
        if self.infinite_temp_mean_energy_eV_per_prim is not None:
            out["infinite_temp_mean_energy_eV_per_prim"] = float(self.infinite_temp_mean_energy_eV_per_prim)
        return out


def build_random_supercell_configuration(
    mapping: SupercellMapping,
    species_counts: Optional[Mapping[str, int]] = None,
    *,
    sublattice_species_counts: Optional[Mapping[str, Mapping[str, int]]] = None,
    seed: int = 0,
) -> np.ndarray:
    """
    Constructs a valid initial occupancy vector `occ` on `mapping` satisfying either:
      - `sublattice_species_counts`: exact per-sublattice atom counts `{sublattice_label: {elem: count}}`,
      - `species_counts`: total atom counts `{elem: count}` across all active sites (placed via greedy
        constrained domain assignment + random shuffling), or
      - uniform random valid species per active site when neither is specified.
    """
    rng = np.random.default_rng(int(seed))
    cs = mapping.cluster_space
    n_sc = len(mapping.template_supercell.sites)
    occ = np.zeros(n_sc, dtype=np.int64)

    if sublattice_species_counts is not None:
        by_sl: Dict[str, List[int]] = {}
        for i in mapping.active_sc_indices:
            sl = cs.site_specs[int(mapping.sc_to_prim_site[int(i)])].sublattice_label
            by_sl.setdefault(sl, []).append(int(i))
        for sl, sites_sl in by_sl.items():
            if sl not in sublattice_species_counts:
                raise ValueError(f"Missing active sublattice {sl!r} in sublattice_species_counts.")
            cmap = sublattice_species_counts[sl]
            if sum(int(v) for v in cmap.values()) != len(sites_sl):
                raise ValueError(
                    f"Sublattice {sl!r} count sum {sum(int(v) for v in cmap.values())} != {len(sites_sl)} sites."
                )
            spec = cs.site_specs[int(mapping.sc_to_prim_site[sites_sl[0]])]
            pool: List[int] = []
            for el, cnt in cmap.items():
                el_clean = _strip_element_symbol(el)
                if el_clean not in spec.allowed_species:
                    raise ValueError(f"Species {el_clean!r} not allowed on sublattice {sl!r}.")
                pool.extend([spec.allowed_species.index(el_clean)] * int(cnt))
            perm = rng.permutation(len(pool))
            for k, site_i in enumerate(sites_sl):
                occ[site_i] = pool[int(perm[k])]
        return occ

    if species_counts is not None:
        rem: Dict[str, int] = {_strip_element_symbol(k): int(v) for k, v in species_counts.items() if int(v) > 0}
        act_list = [int(i) for i in mapping.active_sc_indices]
        if sum(rem.values()) != len(act_list):
            raise ValueError(
                f"Total species_counts sum {sum(rem.values())} must equal active supercell site count {len(act_list)}."
            )
        # Exact bipartite integer max-flow allocation (Species -> SublatticeDomain) so any feasible
        # multi-sublattice composition succeeds with probability 1 for every random seed!
        dom_sites: Dict[Tuple[str, ...], List[int]] = {}
        for site_i in act_list:
            dom = cs.site_specs[int(mapping.sc_to_prim_site[site_i])].allowed_species
            dom_sites.setdefault(dom, []).append(site_i)
        elems_l = sorted(rem.keys())
        doms_l = list(dom_sites.keys())
        n_e = len(elems_l)
        n_d = len(doms_l)
        src_node = 0
        snk_node = 1 + n_e + n_d
        n_nodes = snk_node + 1
        cap: List[Dict[int, int]] = [{} for _ in range(n_nodes)]

        def _add_edge(u_n: int, v_n: int, c_val: int) -> None:
            cap[u_n][v_n] = cap[u_n].get(v_n, 0) + int(c_val)
            cap[v_n].setdefault(u_n, 0)

        for ei, el in enumerate(elems_l):
            _add_edge(src_node, 1 + ei, rem[el])
        for di, dom in enumerate(doms_l):
            _add_edge(1 + n_e + di, snk_node, len(dom_sites[dom]))
        # Randomize edge exploration order so degenerate allocations vary by seed
        edge_pairs = [(ei, di) for ei, el in enumerate(elems_l) for di, dom in enumerate(doms_l) if el in dom]
        for idx_ep in rng.permutation(len(edge_pairs)):
            ei, di = edge_pairs[int(idx_ep)]
            _add_edge(1 + ei, 1 + n_e + di, min(rem[elems_l[ei]], len(dom_sites[doms_l[di]])))

        # Edmonds-Karp integer max-flow
        total_flow = 0
        while True:
            parent = [-1] * n_nodes
            parent[src_node] = src_node
            queue = [src_node]
            q_head = 0
            while q_head < len(queue) and parent[snk_node] == -1:
                cur = queue[q_head]
                q_head += 1
                for nxt, c_rem in cap[cur].items():
                    if c_rem > 0 and parent[nxt] == -1:
                        parent[nxt] = cur
                        queue.append(nxt)
            if parent[snk_node] == -1:
                break
            push = len(act_list)
            v_cur = snk_node
            while v_cur != src_node:
                u_cur = parent[v_cur]
                push = min(push, cap[u_cur][v_cur])
                v_cur = u_cur
            v_cur = snk_node
            while v_cur != src_node:
                u_cur = parent[v_cur]
                cap[u_cur][v_cur] -= push
                cap[v_cur][u_cur] += push
                v_cur = u_cur
            total_flow += push

        if total_flow != len(act_list):
            raise ValueError(
                f"Infeasible species_counts {species_counts} for active sublattice domains {doms_l}."
            )

        for di, dom in enumerate(doms_l):
            pool_d: List[int] = []
            for ei, el in enumerate(elems_l):
                alloc = cap[1 + n_e + di].get(1 + ei, 0)
                if alloc > 0:
                    pool_d.extend([dom.index(el)] * int(alloc))
            sites_d = dom_sites[dom]
            perm = rng.permutation(len(pool_d))
            for k, site_i in enumerate(sites_d):
                occ[site_i] = pool_d[int(perm[k])]
        return occ

    for i in mapping.active_sc_indices:
        m = cs.site_specs[int(mapping.sc_to_prim_site[int(i)])].num_species
        occ[int(i)] = int(rng.integers(0, m))
    return occ


def _canonical_swap_channels(
    mapping: SupercellMapping,
    occ: np.ndarray,
    *,
    allow_inter_sublattice_swaps: bool = True,
) -> List[Tuple[str, str, Optional[str]]]:
    """
    Returns fixed state-invariant swap channels `(elem_a, elem_b, sublattice_filter)` whose allowed site
    domains overlap and both species have `N > 0` in `occ`.

    Because total species counts `{N_s}` (or per-sublattice counts when `allow_inter_sublattice_swaps=False`)
    are strictly conserved along every canonical trajectory, uniform sampling over these channels followed
    by uniform sampling of `i in sites(elem_a)` and `j in sites(elem_b)` has an EXACT symmetric proposal
    probability `q(sigma -> sigma') == q(sigma' -> sigma)`.
    """
    cs = mapping.cluster_space
    act = [int(i) for i in mapping.active_sc_indices]

    if not allow_inter_sublattice_swaps:
        by_sl: Dict[str, set[str]] = {}
        for i in act:
            spec = cs.site_specs[int(mapping.sc_to_prim_site[i])]
            el = spec.allowed_species[int(occ[i])]
            by_sl.setdefault(spec.sublattice_label, set()).add(el)
        channels: List[Tuple[str, str, Optional[str]]] = []
        for sl in sorted(by_sl.keys()):
            present = sorted(by_sl[sl])
            for a_idx in range(len(present)):
                for b_idx in range(a_idx + 1, len(present)):
                    channels.append((present[a_idx], present[b_idx], sl))
        return channels

    present_elems: set[str] = set()
    compat_sites: Dict[str, set[int]] = {}
    for i in act:
        spec = cs.site_specs[int(mapping.sc_to_prim_site[i])]
        present_elems.add(spec.allowed_species[int(occ[i])])
        for el in spec.allowed_species:
            compat_sites.setdefault(el, set()).add(i)

    sorted_present = sorted(present_elems)
    channels = []
    for a_idx in range(len(sorted_present)):
        ea = sorted_present[a_idx]
        for b_idx in range(a_idx + 1, len(sorted_present)):
            eb = sorted_present[b_idx]
            # At least two distinct sites must allow BOTH ea and eb (or cross-compatible pair)
            both = compat_sites.get(ea, set()) & compat_sites.get(eb, set())
            if len(both) >= 2:
                channels.append((ea, eb, None))
    return channels


def _canonical_cyclic3_channels(
    mapping: SupercellMapping,
    occ: np.ndarray,
    *,
    allow_inter_sublattice_swaps: bool = True,
) -> Tuple[List[Tuple[str, str, str]], bool]:
    """
    Detects multi-sublattice species cycles that pairwise swaps alone cannot sample ergodically,
    and returns symmetric 3-site cyclic swap channels `(ea, eb, ec)` (proposing `ea->eb`, `eb->ec`,
    `ec->ea` simultaneously on three sites) plus a flag indicating whether an unresolved cycle of
    length >= 4 still breaks ergodicity.
    """
    if not allow_inter_sublattice_swaps:
        return [], False
    cs = mapping.cluster_space
    sl_names = cs.sublattice_names
    if len(sl_names) < 3:
        return [], False

    act = [int(i) for i in mapping.active_sc_indices]
    present_elems: set[str] = set()
    compat_sites: Dict[str, set[int]] = {}
    sl_sets: Dict[str, set[str]] = {}
    for i in act:
        spec = cs.site_specs[int(mapping.sc_to_prim_site[i])]
        present_elems.add(spec.allowed_species[int(occ[i])])
        sl_sets.setdefault(spec.sublattice_label, set(spec.allowed_species))
        for el in spec.allowed_species:
            compat_sites.setdefault(el, set()).add(i)

    # Intersect allowed sublattice species with species actually present in `occ` so absent
    # candidate species (e.g., unused vacancies or dopants) cannot mask cyclic ergodicity traps.
    for sl in list(sl_sets.keys()):
        sl_sets[sl] = sl_sets[sl] & present_elems

    # Check whether pairwise inter-sublattice swaps (|S_u & S_v| >= 2) have fewer connections than
    # single-species overlaps (|S_u & S_v| >= 1) in a cyclic sublattice graph.
    sl_list = sorted(sl_sets.keys())
    n_sl = len(sl_list)
    adj1 = {u: set() for u in range(n_sl)}
    adj2 = {u: set() for u in range(n_sl)}
    for u in range(n_sl):
        for v in range(u + 1, n_sl):
            ov = len(sl_sets[sl_list[u]] & sl_sets[sl_list[v]])
            if ov >= 1:
                adj1[u].add(v)
                adj1[v].add(u)
            if ov >= 2:
                adj2[u].add(v)
                adj2[v].add(u)

    def _comp_id(adj: Dict[int, set[int]]) -> List[int]:
        cid = [-1] * n_sl
        cur = 0
        for u in range(n_sl):
            if cid[u] >= 0:
                continue
            stack = [u]
            cid[u] = cur
            while stack:
                x = stack.pop()
                for y in adj[x]:
                    if cid[y] < 0:
                        cid[y] = cur
                        stack.append(y)
            cur += 1
        return cid

    c1 = _comp_id(adj1)
    c2 = _comp_id(adj2)
    if len(set(c2)) <= len(set(c1)):
        return [], False

    # Enumerate directed 3-cycles (ea, eb, ec) in both orientations so detailed balance holds exactly.
    sorted_present = sorted(present_elems)
    cyc3: List[Tuple[str, str, str]] = []
    n_el = len(sorted_present)
    for i_a in range(n_el):
        ea = sorted_present[i_a]
        sa = compat_sites.get(ea, set())
        for i_b in range(i_a + 1, n_el):
            eb = sorted_present[i_b]
            sb = compat_sites.get(eb, set())
            sab = sa & sb
            if not sab:
                continue
            for i_c in range(i_b + 1, n_el):
                ec = sorted_present[i_c]
                sc = compat_sites.get(ec, set())
                sbc = sb & sc
                sca = sc & sa
                if sbc and sca:
                    # Both orientations of the 3-cycle (ea->eb->ec->ea and ea->ec->eb->ea)
                    cyc3.append((ea, eb, ec))
                    cyc3.append((ea, ec, eb))

    # Check if 2-swaps + 3-cycles connect all sublattices that lie in a cycle of G_1
    adj23 = {u: set(adj2[u]) for u in range(n_sl)}
    for ea, eb, ec in cyc3:
        involved = [
            u
            for u in range(n_sl)
            if ({ea, eb} <= sl_sets[sl_list[u]])
            or ({eb, ec} <= sl_sets[sl_list[u]])
            or ({ec, ea} <= sl_sets[sl_list[u]])
        ]
        for u in involved:
            for v in involved:
                if u != v:
                    adj23[u].add(v)
    c23 = _comp_id(adj23)
    # Only flag unresolved non-ergodicity if G_1 has a cycle bridging distinct adj23 components
    unresolved = False
    if len(set(c23)) > len(set(c1)):
        # Check if any component of G_1 has a cycle (edges >= vertices)
        for comp_val in set(c1):
            nodes = [u for u in range(n_sl) if c1[u] == comp_val]
            edges = sum(len(adj1[u]) for u in nodes) // 2
            if edges >= len(nodes) and len({c23[u] for u in nodes}) > 1:
                unresolved = True
                break
    return cyc3, unresolved


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = a if a >= b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def _enum_compositions(total: int, allowed_indices: Sequence[int], caps: Sequence[int]) -> Iterable[Tuple[int, ...]]:
    """Yields all tuples of counts on `allowed_indices` summing to `total` with `c_k <= caps[k]`."""
    k_len = len(allowed_indices)
    if k_len == 0:
        if total == 0:
            yield ()
        return
    if k_len == 1:
        if 0 <= total <= caps[allowed_indices[0]]:
            yield (total,)
        return
    idx0 = allowed_indices[0]
    rem_cap = sum(caps[j] for j in allowed_indices[1:])
    lo = max(0, total - rem_cap)
    hi = min(total, caps[idx0])
    for v in range(lo, hi + 1):
        for tail in _enum_compositions(total - v, allowed_indices[1:], caps):
            yield (v,) + tail


def compute_infinite_temperature_reference(
    ham: CompiledSupercellHamiltonian,
    *,
    ensemble: Literal["canonical", "semi_grand_canonical"] = "canonical",
    occ_reference: Optional[Sequence[int]] = None,
    allow_inter_sublattice_swaps: bool = True,
    n_mc_samples: int = 256,
    seed: int = 0,
) -> Dict[str, float]:
    r"""
    Computes the exact finite-size infinite-temperature (`\beta = 0`) configurational entropy
    `S_\infty / (k_B N_{\mathrm{prim}}) = \ln \Omega_\infty / N_{\mathrm{prim}}` and unbiased
    `\beta = 0` internal energy mean & variance for thermodynamic integration:
      - `semi_grand_canonical`: exact analytic `\ln\Omega_\infty = \sum_i \ln M_i` and exact analytic
        `\langle E \rangle_{\beta=0}` from the compiled interaction tables;
      - `canonical` (`allow_inter_sublattice_swaps=False`): exact product of per-sublattice multinomials;
      - `canonical` (`allow_inter_sublattice_swaps=True`): exact multinomial on uniform domains and
        exact log-space contingency-table DP (plus exact backward uniform sampling) on partially
        overlapping multi-sublattice species domains.
    """
    mp = ham.mapping
    cs = mp.cluster_space
    specs = cs.site_specs
    act = [int(i) for i in mp.active_sc_indices]
    n_sc = len(mp.template_supercell.sites)
    n_cells = int(mp.num_primitive_cells)
    ens = str(ensemble).strip().lower()
    rng = np.random.default_rng(int(seed))
    n_samp = max(16, int(n_mc_samples))

    if ens == "semi_grand_canonical":
        log_omega = sum(math.log(float(specs[int(mp.sc_to_prim_site[i])].num_species)) for i in act)
        # Exact analytical beta=0 energy average over independent uniform species on every site
        e_mean_tot = float(ham.const_energy_eV)
        m_of_site = [specs[int(mp.sc_to_prim_site[i])].num_species for i in range(n_sc)]
        for i in range(n_sc):
            m_i = m_of_site[i]
            e_mean_tot += float(np.mean(ham.singlet_table_eV[i, :m_i]))
        for pid in range(ham.pair_sites.shape[0]):
            s0 = int(ham.pair_sites[pid, 0])
            s1 = int(ham.pair_sites[pid, 1])
            e_mean_tot += float(np.mean(ham.pair_tables_eV[pid, : m_of_site[s0], : m_of_site[s1]]))
        for tid in range(ham.triplet_sites.shape[0]):
            s0 = int(ham.triplet_sites[tid, 0])
            s1 = int(ham.triplet_sites[tid, 1])
            s2 = int(ham.triplet_sites[tid, 2])
            e_mean_tot += float(
                np.mean(ham.triplet_tables_eV[tid, : m_of_site[s0], : m_of_site[s1], : m_of_site[s2]])
            )
        e_mean_prim = e_mean_tot / float(n_cells)
        e_draws = np.empty(n_samp, dtype=np.float64)
        occ_buf = np.zeros(n_sc, dtype=np.int64)
        for k in range(n_samp):
            for i in act:
                occ_buf[i] = int(rng.integers(0, m_of_site[i]))
            e_draws[k] = ham.total_energy_eV(occ_buf) / float(n_cells)
        e_var_prim = float(np.var(e_draws - e_draws[0], ddof=1)) if n_samp > 1 else 0.0
        return {
            "entropy_kB_per_prim": float(log_omega / float(n_cells)),
            "mean_energy_eV_per_prim": float(e_mean_prim),
            "energy_var_eV2_per_prim": float(e_var_prim),
        }

    if occ_reference is None:
        raise ValueError("Canonical compute_infinite_temperature_reference requires occ_reference.")
    occ_ref = np.asarray(occ_reference, dtype=np.int64).reshape(-1)

    sl_names = cs.sublattice_names
    sl_sites: Dict[str, List[int]] = {
        sl: [i for i in act if specs[int(mp.sc_to_prim_site[i])].sublattice_label == sl] for sl in sl_names
    }
    sl_species: Dict[str, Tuple[str, ...]] = {
        sl: specs[int(mp.sc_to_prim_site[sl_sites[sl][0]])].allowed_species for sl in sl_names
    }

    if not allow_inter_sublattice_swaps:
        log_omega = 0.0
        sl_pools: Dict[str, np.ndarray] = {}
        for sl in sl_names:
            sites_sl = sl_sites[sl]
            codes = occ_ref[sites_sl]
            sl_pools[sl] = codes.copy()
            cnts = np.bincount(codes, minlength=len(sl_species[sl]))
            log_omega += math.lgamma(len(sites_sl) + 1) - sum(math.lgamma(int(c) + 1) for c in cnts)
        e_draws = np.empty(n_samp, dtype=np.float64)
        occ_buf = occ_ref.copy()
        for k in range(n_samp):
            for sl in sl_names:
                perm_codes = rng.permutation(sl_pools[sl])
                for site_i, c_val in zip(sl_sites[sl], perm_codes):
                    occ_buf[site_i] = int(c_val)
            e_draws[k] = ham.total_energy_eV(occ_buf) / float(n_cells)
        e_shift = e_draws - e_draws[0]
        return {
            "entropy_kB_per_prim": float(log_omega / float(n_cells)),
            "mean_energy_eV_per_prim": float(e_draws[0] + np.mean(e_shift)),
            "energy_var_eV2_per_prim": float(np.var(e_shift, ddof=1)) if n_samp > 1 else 0.0,
        }

    # Partition active sublattices into connected components of overlapping allowed_species
    unvisited = set(sl_names)
    components: List[List[str]] = []
    while unvisited:
        seed_sl = min(unvisited)
        comp = [seed_sl]
        unvisited.remove(seed_sl)
        comp_elems = set(sl_species[seed_sl])
        changed = True
        while changed:
            changed = False
            for cand in sorted(list(unvisited)):
                if set(sl_species[cand]) & comp_elems:
                    comp.append(cand)
                    unvisited.remove(cand)
                    comp_elems |= set(sl_species[cand])
                    changed = True
        components.append(sorted(comp))

    log_omega = 0.0
    comp_samplers: List[Any] = []

    for comp in components:
        comp_elem_counts: Dict[str, int] = {}
        for sl in comp:
            sp_sl = sl_species[sl]
            for site_i in sl_sites[sl]:
                el = sp_sl[int(occ_ref[site_i])]
                comp_elem_counts[el] = comp_elem_counts.get(el, 0) + 1
        present_elems = sorted(el for el, cnt in comp_elem_counts.items() if cnt > 0)
        uniform_domain = all(set(sl_species[sl]) == set(sl_species[comp[0]]) for sl in comp)

        if uniform_domain:
            pooled_sites = [site_i for sl in comp for site_i in sl_sites[sl]]
            pooled_elems = [el for el in present_elems for _ in range(comp_elem_counts[el])]
            log_omega += math.lgamma(len(pooled_sites) + 1) - sum(
                math.lgamma(comp_elem_counts[el] + 1) for el in present_elems
            )
            elem_code_per_site = [
                {el: specs[int(mp.sc_to_prim_site[i])].allowed_species.index(el) for el in present_elems}
                for i in pooled_sites
            ]

            def _sample_uniform(
                occ_arr: np.ndarray,
                _rng: np.random.Generator,
                _sites: List[int] = pooled_sites,
                _elems: List[str] = pooled_elems,
                _cmap: List[Dict[str, int]] = elem_code_per_site,
            ) -> None:
                perm = _rng.permutation(len(_elems))
                for idx_pos, site_i in enumerate(_sites):
                    occ_arr[site_i] = _cmap[idx_pos][_elems[int(perm[idx_pos])]]

            comp_samplers.append(_sample_uniform)
        else:
            # Exact log-space contingency-table DP over partially overlapping sublattices
            k_sp = len(present_elems)
            caps = [comp_elem_counts[el] for el in present_elems]
            m_sl = len(comp)
            sl_sizes = [len(sl_sites[sl]) for sl in comp]
            allowed_idx = [
                [k for k, el in enumerate(present_elems) if el in sl_species[sl]] for sl in comp
            ]
            future_allowed: List[set[int]] = [set() for _ in range(m_sl + 1)]
            for r in range(m_sl - 1, -1, -1):
                future_allowed[r] = future_allowed[r + 1] | set(allowed_idx[r])

            stages: List[Dict[Tuple[int, ...], float]] = [{tuple([0] * (k_sp - 1)): 0.0}]
            stage_transitions: List[Dict[Tuple[int, ...], List[Tuple[Tuple[int, ...], Tuple[int, ...], float]]]] = []
            cum_s = 0
            for r in range(m_sl):
                s_r = sl_sizes[r]
                cum_s += s_r
                rem_cap_after = sum(sl_sizes[r + 1 :])
                fut_set = future_allowed[r + 1]
                next_stage: Dict[Tuple[int, ...], float] = {}
                trans_r: Dict[Tuple[int, ...], List[Tuple[Tuple[int, ...], Tuple[int, ...], float]]] = {}
                lg_sr = math.lgamma(s_r + 1)

                # Pre-enumerate legal sublattice count vectors for sublattice r
                sub_vecs: List[Tuple[Tuple[int, ...], float]] = []
                for sub_t in _enum_compositions(s_r, allowed_idx[r], caps):
                    full_n = [0] * k_sp
                    lw_r = lg_sr
                    for pos_k, cnt_v in zip(allowed_idx[r], sub_t):
                        full_n[pos_k] = cnt_v
                        lw_r -= math.lgamma(cnt_v + 1)
                    sub_vecs.append((tuple(full_n), lw_r))

                for prev_state, prev_lw in stages[r].items():
                    prev_last = (cum_s - s_r) - sum(prev_state)
                    for full_n, lw_r in sub_vecs:
                        ok = True
                        nxt_list = []
                        for k in range(k_sp - 1):
                            nv = prev_state[k] + full_n[k]
                            if nv > caps[k] or (caps[k] - nv) > rem_cap_after or (k not in fut_set and nv != caps[k]):
                                ok = False
                                break
                            nxt_list.append(nv)
                        if not ok:
                            continue
                        nv_last = prev_last + full_n[k_sp - 1]
                        if (
                            nv_last > caps[k_sp - 1]
                            or (caps[k_sp - 1] - nv_last) > rem_cap_after
                            or ((k_sp - 1) not in fut_set and nv_last != caps[k_sp - 1])
                        ):
                            continue
                        nxt_key = tuple(nxt_list)
                        cand_lw = prev_lw + lw_r
                        next_stage[nxt_key] = _logaddexp(next_stage.get(nxt_key, -math.inf), cand_lw)
                        trans_r.setdefault(nxt_key, []).append((prev_state, full_n, cand_lw))
                stages.append(next_stage)
                stage_transitions.append(trans_r)

            target_key = tuple(caps[:-1])
            if target_key not in stages[m_sl]:
                raise ValueError("Infeasible canonical stoichiometry across partially overlapping sublattices.")
            log_omega += stages[m_sl][target_key]

            def _sample_dp(
                occ_arr: np.ndarray,
                _rng: np.random.Generator,
                _comp: List[str] = comp,
                _elems: List[str] = present_elems,
                _trans: List[Dict[Tuple[int, ...], List[Tuple[Tuple[int, ...], Tuple[int, ...], float]]]] = stage_transitions,
                _target: Tuple[int, ...] = target_key,
            ) -> None:
                cur = _target
                chosen_counts: List[Tuple[int, ...]] = [()] * len(_comp)
                for r in range(len(_comp) - 1, -1, -1):
                    opts = _trans[r][cur]
                    if len(opts) == 1:
                        prev_st, n_vec, _ = opts[0]
                    else:
                        lws = np.array([o[2] for o in opts], dtype=np.float64)
                        lws -= float(np.max(lws))
                        probs = np.exp(lws)
                        probs /= float(np.sum(probs))
                        pick = int(_rng.choice(len(opts), p=probs))
                        prev_st, n_vec, _ = opts[pick]
                    chosen_counts[r] = n_vec
                    cur = prev_st
                for r, sl in enumerate(_comp):
                    sites_sl = sl_sites[sl]
                    sp_sl = sl_species[sl]
                    pool_codes: List[int] = []
                    for el, cnt_v in zip(_elems, chosen_counts[r]):
                        if cnt_v > 0:
                            pool_codes.extend([sp_sl.index(el)] * cnt_v)
                    perm = _rng.permutation(len(pool_codes))
                    for idx_p, site_i in enumerate(sites_sl):
                        occ_arr[site_i] = pool_codes[int(perm[idx_p])]

            comp_samplers.append(_sample_dp)

    e_draws = np.empty(n_samp, dtype=np.float64)
    occ_buf = occ_ref.copy()
    for k in range(n_samp):
        for fn in comp_samplers:
            fn(occ_buf, rng)
        e_draws[k] = ham.total_energy_eV(occ_buf) / float(n_cells)
    e_shift = e_draws - e_draws[0]
    return {
        "entropy_kB_per_prim": float(log_omega / float(n_cells)),
        "mean_energy_eV_per_prim": float(e_draws[0] + np.mean(e_shift)),
        "energy_var_eV2_per_prim": float(np.var(e_shift, ddof=1)) if n_samp > 1 else 0.0,
    }


def compute_configurational_free_energy_ti(
    ham: CompiledSupercellHamiltonian,
    mc_result: ConfigurationalMCResult,
    *,
    allow_inter_sublattice_swaps: Optional[bool] = None,
    n_inf_samples: int = 256,
    seed: int = 0,
) -> ConfigurationalMCResult:
    r"""
    Computes finite-temperature Helmholtz free energy `F(T)` and configurational entropy `S(T) / k_B`
    on every point of `mc_result` via monotonicity-guarded cubic-Hermite `\beta`-thermodynamic integration
    anchored at the exact `\beta = 0` reference (`compute_infinite_temperature_reference`):

        \beta F(\beta) = \int_0^\beta \langle E(\beta') \rangle \, d\beta' - S_\infty / k_B.
    """
    if not mc_result.points:
        return mc_result
    eff_inter = (
        bool(mc_result.allow_inter_sublattice_swaps)
        if allow_inter_sublattice_swaps is None
        else bool(allow_inter_sublattice_swaps)
    )
    occ_ref = ham.mapping.encode_structure(mc_result.points[0].final_structure)
    inf_ref = compute_infinite_temperature_reference(
        ham,
        ensemble=mc_result.ensemble,  # type: ignore[arg-type]
        occ_reference=occ_ref,
        allow_inter_sublattice_swaps=eff_inter,
        n_mc_samples=n_inf_samples,
        seed=seed,
    )
    s_inf = float(inf_ref["entropy_kB_per_prim"])
    u_inf = float(inf_ref["mean_energy_eV_per_prim"])
    du_dbeta_0 = -float(ham.mapping.num_primitive_cells) * float(inf_ref["energy_var_eV2_per_prim"])

    # Sort unique temperature indices descending (ascending beta)
    order_desc = sorted(range(len(mc_result.points)), key=lambda i: mc_result.points[i].temperature_K, reverse=True)
    betas = [0.0]
    u_vals = [u_inf]
    u_primes = [du_dbeta_0]
    for idx in order_desc:
        pt = mc_result.points[idx]
        beta_k = 1.0 / (KB_EV_PER_K * float(pt.temperature_K))
        betas.append(beta_k)
        u_vals.append(float(pt.mean_energy_eV_per_prim))
        u_primes.append(-float(pt.heat_capacity_kB_per_prim) / (beta_k * beta_k))

    cum_int = 0.0
    warned_ti = False
    for step in range(1, len(betas)):
        db = betas[step] - betas[step - 1]
        if db > 0.0:
            ua, ub = u_vals[step - 1], u_vals[step]
            pa, pb = u_primes[step - 1], u_primes[step]
            di_trap = 0.5 * db * (ua + ub)
            di_herm = di_trap + (db * db / 12.0) * (pa - pb)
            lo_b = db * min(ua, ub)
            hi_b = db * max(ua, ub)
            di = min(max(di_herm, lo_b), hi_b)
            if not warned_ti and (abs(di_herm - di_trap) > 0.02 or abs(di_herm - di) > 5.0e-3):
                import warnings as _warnings

                t_lo_step = mc_result.points[order_desc[step - 1]].temperature_K
                t_hi_label = (
                    "inf"
                    if step == 1
                    else f"{mc_result.points[order_desc[step - 2]].temperature_K:.1f} K"
                )
                _warnings.warn(
                    f"Thermodynamic integration step [{t_hi_label} -> {t_lo_step:.1f} K] has large "
                    f"quadrature discrepancy ({abs(di_herm - di_trap):.3f} kB/prim); refine temperatures_K.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                warned_ti = True
            cum_int += di
        beta_k = betas[step]
        f_k = (cum_int - s_inf) / beta_k
        s_k = beta_k * (u_vals[step] - f_k)
        if s_k < -1.0e-3 and not warned_ti:
            import warnings as _warnings

            _warnings.warn(
                f"Thermodynamic integration yielded negative configurational entropy S={s_k:.4f} kB/prim "
                f"at T={mc_result.points[order_desc[step - 1]].temperature_K:.1f} K; temperature ladder does not resolve the high-T ordering tail.",
                RuntimeWarning,
                stacklevel=2,
            )
            warned_ti = True
        pt = mc_result.points[order_desc[step - 1]]
        pt.free_energy_eV_per_prim = float(f_k)
        pt.entropy_kB_per_prim = float(s_k)

    mc_result.infinite_temp_entropy_kB_per_prim = s_inf
    mc_result.infinite_temp_mean_energy_eV_per_prim = u_inf
    return mc_result


def _run_configurational_mc_cpp_backend(
    ham: CompiledSupercellHamiltonian,
    occ0: np.ndarray,
    temps: Tuple[float, ...],
    *,
    ens: str,
    allow_inter_sublattice_swaps: bool,
    channels: Sequence[Tuple[str, str, Optional[str]]],
    cyclic3_channels: Sequence[Tuple[str, str, str]] = (),
    sl_names: Tuple[str, ...],
    sl_sites: Mapping[str, np.ndarray],
    sl_species: Mapping[str, Tuple[str, ...]],
    n_equilibration_sweeps: int,
    n_production_sweeps: int,
    sample_interval_sweeps: int,
    swap_interval_sweeps: int,
    enable_parallel_tempering: bool,
    sro_cutoff_angstrom: float,
    n_jackknife_blocks: int,
    seed: int,
    use_stm_wavefront: bool,
    n_threads: int,
) -> Optional[ConfigurationalMCResult]:
    cpp_mod = _try_load_cluster_expansion_cpp()
    if cpp_mod is None:
        return None

    mp = ham.mapping
    cs = mp.cluster_space
    specs = cs.site_specs
    n_sc = int(occ0.size)
    n_cells = int(mp.num_primitive_cells)
    m_max = int(ham.max_species)
    act = np.ascontiguousarray(mp.active_sc_indices, dtype=np.int32)
    n_act = int(act.size)

    # Flatten CSR pair & triplet adjacency for zero-allocation O(z) C++ inner loop
    s2p_offsets = np.zeros(n_sc + 1, dtype=np.int32)
    s2p_pid_l: List[int] = []
    s2p_partner_l: List[int] = []
    s2p_side_l: List[int] = []
    for i in range(n_sc):
        entries_i = ham.site_to_pairs[i]
        s2p_offsets[i + 1] = s2p_offsets[i] + len(entries_i)
        for pid, partner, side in entries_i:
            s2p_pid_l.append(int(pid))
            s2p_partner_l.append(int(partner))
            s2p_side_l.append(int(side))

    s2t_offsets = np.zeros(n_sc + 1, dtype=np.int32)
    s2t_tid_l: List[int] = []
    s2t_pos_l: List[int] = []
    s2t_o1_l: List[int] = []
    s2t_o2_l: List[int] = []
    for i in range(n_sc):
        entries_i = ham.site_to_triplets[i]
        s2t_offsets[i + 1] = s2t_offsets[i] + len(entries_i)
        for tid, pos, o1, o2 in entries_i:
            s2t_tid_l.append(int(tid))
            s2t_pos_l.append(int(pos))
            s2t_o1_l.append(int(o1))
            s2t_o2_l.append(int(o2))

    site_num_sp = np.array([specs[int(mp.sc_to_prim_site[i])].num_species for i in range(n_sc)], dtype=np.int32)
    sl_to_id = {sl: idx for idx, sl in enumerate(sl_names)}
    site_sl_id = np.full(n_sc, -1, dtype=np.int32)
    for sl, arr_s in sl_sites.items():
        site_sl_id[arr_s] = sl_to_id[sl]
    sl_site_counts = np.array([int(sl_sites[sl].size) for sl in sl_names], dtype=np.int32)

    # Canonical swap buckets and element->site-code table
    uniq_elems = sorted({el for spec in specs if spec.is_active for el in spec.allowed_species})
    elem_to_id = {el: idx for idx, el in enumerate(uniq_elems)}
    n_elems = len(uniq_elems)
    site_elem_to_code = np.full((n_sc, max(1, n_elems)), -1, dtype=np.int32)
    for i in range(n_sc):
        for code, el in enumerate(specs[int(mp.sc_to_prim_site[i])].allowed_species):
            if el in elem_to_id:
                site_elem_to_code[i, elem_to_id[el]] = code

    bkt_key_to_id: Dict[Tuple[str, Optional[str]], int] = {}
    bkt_lists: List[List[int]] = []
    chan_bkt_a: List[int] = []
    chan_bkt_b: List[int] = []
    chan_elem_a: List[int] = []
    chan_elem_b: List[int] = []

    if ens == "canonical" and channels:
        # Build only the buckets referenced by active channels
        raw_bkt: Dict[Tuple[str, Optional[str]], List[int]] = {}
        for idx_s in act:
            ii = int(idx_s)
            spec_i = specs[int(mp.sc_to_prim_site[ii])]
            el = spec_i.allowed_species[int(occ0[ii])]
            key = (el, None) if allow_inter_sublattice_swaps else (el, spec_i.sublattice_label)
            raw_bkt.setdefault(key, []).append(ii)
        for ea, eb, sl_flt in channels:
            ka = (ea, sl_flt)
            kb = (eb, sl_flt)
            if ka not in bkt_key_to_id:
                bkt_key_to_id[ka] = len(bkt_lists)
                bkt_lists.append(raw_bkt.get(ka, []))
            if kb not in bkt_key_to_id:
                bkt_key_to_id[kb] = len(bkt_lists)
                bkt_lists.append(raw_bkt.get(kb, []))
            chan_bkt_a.append(bkt_key_to_id[ka])
            chan_bkt_b.append(bkt_key_to_id[kb])
            chan_elem_a.append(elem_to_id[ea])
            chan_elem_b.append(elem_to_id[eb])

    bkt_offsets = np.zeros(len(bkt_lists) + 1, dtype=np.int32)
    bkt_sites_l: List[int] = []
    for bi, bl in enumerate(bkt_lists):
        bkt_offsets[bi + 1] = bkt_offsets[bi] + len(bl)
        bkt_sites_l.extend(bl)

    eff_threads = int(n_threads)
    if eff_threads <= 0 and hasattr(cpp_mod, "get_max_threads"):
        eff_threads = int(cpp_mod.get_max_threads())

    with scoped_solver_run(
        action="run_configurational_mc",
        family="cluster_expansion",
        solver="config_pt_mc_cpp20_stm" if use_stm_wavefront else "config_pt_mc_cpp20_sync",
    ):
        note_temperatures(temps)
        rc = cpp_mod.run_configurational_mc_cpp(
            n_sc=n_sc,
            n_cells=n_cells,
            m_max=m_max,
            const_energy_eV=float(ham.const_energy_eV),
            singlet_table_flat=np.ascontiguousarray(ham.singlet_table_eV, dtype=np.float64).ravel(),
            pair_sites_flat=np.ascontiguousarray(ham.pair_sites, dtype=np.int32).ravel(),
            pair_tables_flat=np.ascontiguousarray(ham.pair_tables_eV, dtype=np.float64).ravel(),
            s2p_offsets=s2p_offsets,
            s2p_pid=np.asarray(s2p_pid_l, dtype=np.int32),
            s2p_partner=np.asarray(s2p_partner_l, dtype=np.int32),
            s2p_side=np.asarray(s2p_side_l, dtype=np.int32),
            tri_sites_flat=np.ascontiguousarray(ham.triplet_sites, dtype=np.int32).ravel(),
            tri_tables_flat=np.ascontiguousarray(ham.triplet_tables_eV, dtype=np.float64).ravel(),
            s2t_offsets=s2t_offsets,
            s2t_tid=np.asarray(s2t_tid_l, dtype=np.int32),
            s2t_pos=np.asarray(s2t_pos_l, dtype=np.int32),
            s2t_other1=np.asarray(s2t_o1_l, dtype=np.int32),
            s2t_other2=np.asarray(s2t_o2_l, dtype=np.int32),
            active_sites=act,
            site_num_species=site_num_sp,
            site_sublattice_id=site_sl_id,
            n_sublattices=len(sl_names),
            sl_site_counts=sl_site_counts,
            occ_init=np.ascontiguousarray(occ0, dtype=np.int32),
            is_canonical=(ens == "canonical"),
            n_elems=max(1, n_elems),
            site_elem_to_code_flat=np.ascontiguousarray(site_elem_to_code, dtype=np.int32).ravel(),
            chan_bkt_a=np.asarray(chan_bkt_a, dtype=np.int32),
            chan_bkt_b=np.asarray(chan_bkt_b, dtype=np.int32),
            chan_elem_a=np.asarray(chan_elem_a, dtype=np.int32),
            chan_elem_b=np.asarray(chan_elem_b, dtype=np.int32),
            bkt_offsets=bkt_offsets,
            bkt_sites=np.asarray(bkt_sites_l, dtype=np.int32),
            temperatures_K=np.ascontiguousarray(temps, dtype=np.float64),
            n_equilibration_sweeps=int(n_equilibration_sweeps),
            n_production_sweeps=int(n_production_sweeps),
            sample_interval_sweeps=max(1, int(sample_interval_sweeps)),
            swap_interval_sweeps=max(1, int(swap_interval_sweeps)),
            enable_parallel_tempering=bool(enable_parallel_tempering),
            n_jackknife_blocks=int(n_jackknife_blocks),
            master_seed=int(seed) & 0xFFFFFFFFFFFFFFFF,
            use_stm_wavefront=bool(use_stm_wavefront),
            n_threads=int(eff_threads),
        )

    mean_e = np.asarray(rc["mean_energy_eV_per_prim"], dtype=np.float64)
    sem_e = np.asarray(rc["energy_sem_eV_per_prim"], dtype=np.float64)
    cv_kb = np.asarray(rc["heat_capacity_kB_per_prim"], dtype=np.float64)
    acc_r = np.asarray(rc["acceptance_rate"], dtype=np.float64)
    pt_r = np.asarray(rc["replica_swap_acceptance_rate"], dtype=np.float64)
    tau_e = np.asarray(rc["energy_tau_int_sweeps"], dtype=np.float64)
    occ_mean = np.asarray(rc["sublattice_occ_mean"], dtype=np.float64)  # (n_t, n_sl, m_max)
    occ_sem = np.asarray(rc["sublattice_occ_sem"], dtype=np.float64)
    final_occs = np.asarray(rc["final_occs"], dtype=np.int64)  # (n_t, n_sc)
    sampled_occs = np.asarray(rc["sampled_occs"], dtype=np.int64) if "sampled_occs" in rc else None
    best_occ = np.asarray(rc["lowest_occ"], dtype=np.int64)

    pts: List[ConfigurationalTemperaturePoint] = []
    for r, t_k in enumerate(temps):
        sl_occ_dict: Dict[str, Dict[str, float]] = {}
        sl_sem_dict: Dict[str, Dict[str, float]] = {}
        for s_idx, sl in enumerate(sl_names):
            sp_tuple = sl_species[sl]
            sl_occ_dict[sl] = {sp_tuple[c]: float(occ_mean[r, s_idx, c]) for c in range(len(sp_tuple))}
            sl_sem_dict[sl] = {sp_tuple[c]: float(occ_sem[r, s_idx, c]) for c in range(len(sp_tuple))}
        if sampled_occs is not None and sampled_occs.ndim == 3 and sampled_occs.shape[1] > 0:
            sro_shells = _compute_averaged_warren_cowley_sro(
                mp, sampled_occs[r], cutoff_angstrom=sro_cutoff_angstrom, n_jackknife_blocks=n_jackknife_blocks
            )
        else:
            sro_shells = compute_warren_cowley_sro(mp, final_occs[r], cutoff_angstrom=sro_cutoff_angstrom)
        pts.append(
            ConfigurationalTemperaturePoint(
                temperature_K=t_k,
                mean_energy_eV_per_prim=float(mean_e[r]),
                energy_sem_eV_per_prim=float(sem_e[r]),
                heat_capacity_kB_per_prim=float(cv_kb[r]),
                acceptance_rate=float(acc_r[r]),
                replica_swap_acceptance_rate=float(pt_r[r]),
                sublattice_occupancies=sl_occ_dict,
                sublattice_occupancy_sems=sl_sem_dict,
                warren_cowley_shells=sro_shells,
                final_structure=mp.decode_structure(final_occs[r]),
                energy_tau_int_sweeps=float(tau_e[r]),
            )
        )

    return ConfigurationalMCResult(
        ensemble=ens,
        temperatures_K=temps,
        points=tuple(pts),
        lowest_energy_eV_per_prim=float(rc["lowest_energy_eV"]) / float(n_cells),
        lowest_energy_structure=mp.decode_structure(best_occ),
        max_energy_drift_eV=float(rc["max_energy_drift_eV"]),
        num_primitive_cells=n_cells,
        num_active_sites=n_act,
        stm_commits=int(rc["stm_commits"]),
        backend="cpp_stm" if (use_stm_wavefront and len(temps) > 1 and int(rc["stm_commits"]) > 0) else "cpp",
        allow_inter_sublattice_swaps=bool(allow_inter_sublattice_swaps),
    )


def run_configurational_mc(
    model_or_hamiltonian: ClusterExpansionModel | CompiledSupercellHamiltonian,
    *,
    supercell_dims: Tuple[int, int, int] | Sequence[Sequence[int]] = (4, 4, 1),
    initial_structure_or_occ: Optional[CrystalStructure | Sequence[int]] = None,
    species_counts: Optional[Mapping[str, int]] = None,
    sublattice_species_counts: Optional[Mapping[str, Mapping[str, int]]] = None,
    temperatures_K: Sequence[float] = (300.0, 600.0, 1000.0, 1500.0),
    ensemble: Literal["canonical", "semi_grand_canonical"] = "canonical",
    chemical_potentials_eV: Optional[Mapping[str, float]] = None,
    allow_inter_sublattice_swaps: bool = True,
    n_equilibration_sweeps: int = 200,
    n_production_sweeps: int = 400,
    sample_interval_sweeps: int = 2,
    swap_interval_sweeps: int = 1,
    enable_parallel_tempering: bool = True,
    sro_cutoff_angstrom: float = 4.5,
    n_jackknife_blocks: int = 8,
    seed: int = 42,
    compute_free_energy: bool = True,
    n_inf_samples: int = 256,
    use_cpp: bool = True,
    use_stm_wavefront: bool = True,
    n_threads: int = 0,
) -> ConfigurationalMCResult:
    """
    Runs multi-temperature Parallel-Tempering Configurational Monte Carlo (`"canonical"` Kawasaki swaps
    or `"semi_grand_canonical"` single-site Glauber/Metropolis flips).

    When `use_cpp=True` and the optional C++20 `equipoise_cpp` module is available, executes the
    barrier-free 1D causal-wavefront `kamestm` STM Parallel-Tempering kernel with strict bitwise
    thread-count invariance; otherwise runs the pure-Python/NumPy fallback. When `compute_free_energy=True`,
    populates `free_energy_eV_per_prim` and `entropy_kB_per_prim` via exact `\beta = 0` anchored
    cubic-Hermite thermodynamic integration.
    """
    temps = tuple(float(t) for t in temperatures_K)
    if not temps or any(not math.isfinite(t) or t <= 0.0 for t in temps):
        raise ValueError("temperatures_K must contain strictly positive finite temperatures [K].")
    ens = str(ensemble).strip().lower()
    if ens not in ("canonical", "semi_grand_canonical"):
        raise ValueError(f"Unsupported ensemble {ensemble!r}; expected 'canonical' or 'semi_grand_canonical'.")

    if isinstance(model_or_hamiltonian, CompiledSupercellHamiltonian):
        ham = model_or_hamiltonian
        if ens == "semi_grand_canonical" and chemical_potentials_eV:
            ham = ham.with_chemical_potentials(chemical_potentials_eV)
    else:
        init_sc = initial_structure_or_occ if isinstance(initial_structure_or_occ, CrystalStructure) else supercell_dims
        ham = compile_supercell_hamiltonian(
            model_or_hamiltonian,
            init_sc,
            chemical_potentials_eV=chemical_potentials_eV if ens == "semi_grand_canonical" else None,
        )

    mp = ham.mapping
    cs = mp.cluster_space
    specs = cs.site_specs
    act = mp.active_sc_indices
    n_act = int(act.size)
    n_cells = mp.num_primitive_cells
    if n_act == 0:
        raise ValueError("No active sites in supercell for Configurational Monte Carlo.")

    if initial_structure_or_occ is not None:
        if isinstance(initial_structure_or_occ, CrystalStructure):
            occ0 = mp.encode_structure(initial_structure_or_occ)
        else:
            occ0 = np.asarray(initial_structure_or_occ, dtype=np.int64).reshape(-1).copy()
    else:
        if ens == "canonical" and species_counts is None and sublattice_species_counts is None:
            import warnings as _warnings

            _warnings.warn(
                "Canonical Monte Carlo called without initial_structure_or_occ, species_counts, or "
                "sublattice_species_counts: alloy composition will be drawn randomly from the RNG seed "
                "and held fixed thereafter. Pass species_counts or sublattice_species_counts explicitly.",
                UserWarning,
                stacklevel=2,
            )
        occ0 = build_random_supercell_configuration(
            mp,
            species_counts=species_counts,
            sublattice_species_counts=sublattice_species_counts,
            seed=seed,
        )

    # Precompute per-site allowed species lookups & sublattice groups
    site_u = mp.sc_to_prim_site
    site_sl = [specs[int(site_u[i])].sublattice_label for i in range(occ0.size)]
    site_allowed = [specs[int(site_u[i])].allowed_species for i in range(occ0.size)]
    site_elem_to_code = [
        {el: code for code, el in enumerate(specs[int(site_u[i])].allowed_species)} for i in range(occ0.size)
    ]
    channels = (
        _canonical_swap_channels(mp, occ0, allow_inter_sublattice_swaps=allow_inter_sublattice_swaps)
        if ens == "canonical"
        else []
    )
    sl_names = cs.sublattice_names
    sl_sites: Dict[str, np.ndarray] = {
        sl: np.array([int(i) for i in act if site_sl[int(i)] == sl], dtype=np.int64) for sl in sl_names
    }
    sl_species: Dict[str, Tuple[str, ...]] = {
        sl: specs[int(site_u[int(sl_sites[sl][0])])].allowed_species for sl in sl_names
    }

    cyclic3_channels: List[Tuple[str, str, str]] = []
    if ens == "canonical":
        cyclic3_channels, unresolved_cycle = _canonical_cyclic3_channels(
            mp,
            occ0,
            allow_inter_sublattice_swaps=allow_inter_sublattice_swaps,
        )
        if unresolved_cycle:
            import warnings as _warnings

            _warnings.warn(
                "Canonical multi-sublattice species graph contains a cycle of length >= 4 that "
                "pairwise and 3-site cyclic swaps cannot sample ergodically; consider semi_grand_canonical "
                "ensemble or fixed per-sublattice compositions.",
                UserWarning,
                stacklevel=2,
            )

    if use_cpp and not cyclic3_channels:
        cpp_res = _run_configurational_mc_cpp_backend(
            ham,
            occ0,
            temps,
            ens=ens,
            allow_inter_sublattice_swaps=allow_inter_sublattice_swaps,
            channels=channels,
            sl_names=sl_names,
            sl_sites=sl_sites,
            sl_species=sl_species,
            n_equilibration_sweeps=n_equilibration_sweeps,
            n_production_sweeps=n_production_sweeps,
            sample_interval_sweeps=sample_interval_sweeps,
            swap_interval_sweeps=swap_interval_sweeps,
            enable_parallel_tempering=enable_parallel_tempering,
            sro_cutoff_angstrom=sro_cutoff_angstrom,
            n_jackknife_blocks=n_jackknife_blocks,
            seed=seed,
            use_stm_wavefront=use_stm_wavefront,
            n_threads=n_threads,
        )
        if cpp_res is not None:
            if compute_free_energy:
                compute_configurational_free_energy_ti(
                    ham,
                    cpp_res,
                    allow_inter_sublattice_swaps=allow_inter_sublattice_swaps,
                    n_inf_samples=n_inf_samples,
                    seed=int(seed) + 7919,
                )
            return cpp_res

    with ExitStack() as _mc_stack:
        _mc_stack.enter_context(
            scoped_solver_run(
                action="run_configurational_mc",
                family="cluster_expansion",
                solver="config_pt_mc_python",
            )
        )
        return _run_configurational_mc_python_body(
            ham=ham,
            occ0=occ0,
            temps=temps,
            ens=ens,
            allow_inter_sublattice_swaps=allow_inter_sublattice_swaps,
            channels=channels,
            cyclic3_channels=cyclic3_channels,
            sl_names=sl_names,
            sl_sites=sl_sites,
            sl_species=sl_species,
            site_sl=site_sl,
            site_allowed=site_allowed,
            site_elem_to_code=site_elem_to_code,
            n_equilibration_sweeps=n_equilibration_sweeps,
            n_production_sweeps=n_production_sweeps,
            sample_interval_sweeps=sample_interval_sweeps,
            swap_interval_sweeps=swap_interval_sweeps,
            enable_parallel_tempering=enable_parallel_tempering,
            sro_cutoff_angstrom=sro_cutoff_angstrom,
            n_jackknife_blocks=n_jackknife_blocks,
            seed=seed,
            compute_free_energy=compute_free_energy,
            n_inf_samples=n_inf_samples,
        )


def _run_configurational_mc_python_body(
    *,
    ham: CompiledSupercellHamiltonian,
    occ0: np.ndarray,
    temps: Tuple[float, ...],
    ens: str,
    allow_inter_sublattice_swaps: bool,
    channels: Sequence[Tuple[str, str, Optional[str]]],
    cyclic3_channels: Sequence[Tuple[str, str, str]] = (),
    sl_names: Tuple[str, ...],
    sl_sites: Mapping[str, np.ndarray],
    sl_species: Mapping[str, Tuple[str, ...]],
    site_sl: Sequence[str],
    site_allowed: Sequence[Tuple[str, ...]],
    site_elem_to_code: Sequence[Mapping[str, int]],
    n_equilibration_sweeps: int,
    n_production_sweeps: int,
    sample_interval_sweeps: int,
    swap_interval_sweeps: int,
    enable_parallel_tempering: bool,
    sro_cutoff_angstrom: float,
    n_jackknife_blocks: int,
    seed: int,
    compute_free_energy: bool,
    n_inf_samples: int,
) -> ConfigurationalMCResult:
    mp = ham.mapping
    act = mp.active_sc_indices
    n_act = int(act.size)
    n_cells = mp.num_primitive_cells
    rng = np.random.default_rng(int(seed))
    n_rep = len(temps)
    betas = np.array([1.0 / (KB_EV_PER_K * t) for t in temps], dtype=np.float64)

    replicas = [occ0.copy() for _ in range(n_rep)]
    energies = np.array([ham.total_energy_eV(rep) for rep in replicas], dtype=np.float64)
    steps_per_sweep = max(1, n_act)

    # Maintain O(1) dynamic species -> site index lists per replica for canonical swaps
    def _build_buckets(occ_arr: np.ndarray) -> Dict[Tuple[str, Optional[str]], List[int]]:
        bkt: Dict[Tuple[str, Optional[str]], List[int]] = {}
        for idx_s in act:
            ii = int(idx_s)
            el = site_allowed[ii][int(occ_arr[ii])]
            bkt.setdefault((el, None), []).append(ii)
            bkt.setdefault((el, site_sl[ii]), []).append(ii)
        return bkt

    buckets = [_build_buckets(rep) for rep in replicas] if ens == "canonical" else []

    acc_moves = np.zeros(n_rep, dtype=np.int64)
    tot_moves = np.zeros(n_rep, dtype=np.int64)
    pt_acc = np.zeros(n_rep, dtype=np.int64)
    pt_tot = np.zeros(n_rep, dtype=np.int64)

    best_e = float(np.min(energies))
    best_occ = replicas[int(np.argmin(energies))].copy()

    e_samples: List[List[float]] = [[] for _ in range(n_rep)]
    occ_samples: List[Dict[str, List[np.ndarray]]] = [
        {sl: [] for sl in sl_names} for _ in range(n_rep)
    ]
    n_prod_est = max(1, (int(n_production_sweeps) + max(1, int(sample_interval_sweeps)) - 1) // max(1, int(sample_interval_sweeps)))
    snap_stride_py = max(1, (n_prod_est + 1023) // 1024)
    occ_snaps_py: List[List[np.ndarray]] = [[] for _ in range(n_rep)]

    total_sweeps = int(n_equilibration_sweeps) + int(n_production_sweeps)
    samp_int = max(1, int(sample_interval_sweeps))
    sw_int = max(1, int(swap_interval_sweeps))

    for sw in range(total_sweeps):
        recording = sw >= int(n_equilibration_sweeps)
        for r in range(n_rep):
            occ_r = replicas[r]
            beta_r = float(betas[r])
            if ens == "canonical":
                n_ch = len(channels)
                n_c3 = len(cyclic3_channels)
                n_tot_ch = n_ch + n_c3
                if n_tot_ch == 0:
                    continue
                bkt_r = buckets[r]
                for _ in range(steps_per_sweep):
                    if recording:
                        tot_moves[r] += 1
                    pick_ch = int(rng.integers(0, n_tot_ch))
                    if pick_ch < n_ch:
                        ea, eb, sl_flt = channels[pick_ch]
                        list_a = bkt_r[(ea, sl_flt)]
                        list_b = bkt_r[(eb, sl_flt)]
                        pos_a = int(rng.integers(0, len(list_a)))
                        pos_b = int(rng.integers(0, len(list_b)))
                        si = list_a[pos_a]
                        sj = list_b[pos_b]
                        code_b_on_i = site_elem_to_code[si].get(eb, -1)
                        code_a_on_j = site_elem_to_code[sj].get(ea, -1)
                        if code_b_on_i < 0 or code_a_on_j < 0:
                            continue
                        de = ham.delta_energy_swap_eV(occ_r, si, code_b_on_i, sj, code_a_on_j)
                        if de <= 0.0 or float(rng.random()) < math.exp(-min(700.0, beta_r * de)):
                            occ_r[si] = code_b_on_i
                            occ_r[sj] = code_a_on_j
                            energies[r] += de
                            list_a[pos_a] = sj
                            list_b[pos_b] = si
                            if recording:
                                acc_moves[r] += 1
                            if energies[r] < best_e:
                                best_e = float(energies[r])
                                best_occ = occ_r.copy()
                    else:
                        ea, eb, ec = cyclic3_channels[pick_ch - n_ch]
                        list_a = bkt_r[(ea, None)]
                        list_b = bkt_r[(eb, None)]
                        list_c = bkt_r[(ec, None)]
                        pos_a = int(rng.integers(0, len(list_a)))
                        pos_b = int(rng.integers(0, len(list_b)))
                        pos_c = int(rng.integers(0, len(list_c)))
                        si = list_a[pos_a]
                        sj = list_b[pos_b]
                        sk = list_c[pos_c]
                        code_b_on_i = site_elem_to_code[si].get(eb, -1)
                        code_c_on_j = site_elem_to_code[sj].get(ec, -1)
                        code_a_on_k = site_elem_to_code[sk].get(ea, -1)
                        if code_b_on_i < 0 or code_c_on_j < 0 or code_a_on_k < 0:
                            continue
                        old_i = int(occ_r[si])
                        old_j = int(occ_r[sj])
                        old_k = int(occ_r[sk])
                        de1 = ham.delta_energy_single_flip_eV(occ_r, si, code_b_on_i)
                        occ_r[si] = code_b_on_i
                        de2 = ham.delta_energy_single_flip_eV(occ_r, sj, code_c_on_j)
                        occ_r[sj] = code_c_on_j
                        de3 = ham.delta_energy_single_flip_eV(occ_r, sk, code_a_on_k)
                        occ_r[sk] = code_a_on_k
                        de = de1 + de2 + de3
                        if de <= 0.0 or float(rng.random()) < math.exp(-min(700.0, beta_r * de)):
                            energies[r] += de
                            list_a[pos_a] = sk
                            list_b[pos_b] = si
                            list_c[pos_c] = sj
                            if recording:
                                acc_moves[r] += 1
                            if energies[r] < best_e:
                                best_e = float(energies[r])
                                best_occ = occ_r.copy()
                        else:
                            occ_r[si] = old_i
                            occ_r[sj] = old_j
                            occ_r[sk] = old_k
            else:
                for _ in range(steps_per_sweep):
                    if recording:
                        tot_moves[r] += 1
                    si = int(act[int(rng.integers(0, n_act))])
                    m_i = len(site_allowed[si])
                    old_c = int(occ_r[si])
                    step_c = int(rng.integers(1, m_i))
                    new_c = (old_c + step_c) % m_i
                    de = ham.delta_energy_single_flip_eV(occ_r, si, new_c)
                    if de <= 0.0 or float(rng.random()) < math.exp(-min(700.0, beta_r * de)):
                        occ_r[si] = new_c
                        energies[r] += de
                        if recording:
                            acc_moves[r] += 1
                        if energies[r] < best_e:
                            best_e = float(energies[r])
                            best_occ = occ_r.copy()

        # Parallel Tempering replica exchange between adjacent temperatures
        if enable_parallel_tempering and n_rep >= 2 and ((sw + 1) % sw_int == 0):
            parity = ((sw + 1) // sw_int) & 1
            for r in range(parity, n_rep - 1, 2):
                if recording:
                    pt_tot[r] += 1
                    pt_tot[r + 1] += 1
                arg = (betas[r] - betas[r + 1]) * (energies[r] - energies[r + 1])
                if arg >= 0.0 or float(rng.random()) < math.exp(max(-700.0, float(arg))):
                    replicas[r], replicas[r + 1] = replicas[r + 1], replicas[r]
                    energies[r], energies[r + 1] = energies[r + 1], energies[r]
                    if ens == "canonical":
                        buckets[r], buckets[r + 1] = buckets[r + 1], buckets[r]
                    if recording:
                        pt_acc[r] += 1
                        pt_acc[r + 1] += 1

        if recording and ((sw - int(n_equilibration_sweeps)) % samp_int == 0):
            s_idx_py = (sw - int(n_equilibration_sweeps)) // samp_int
            for r in range(n_rep):
                e_samples[r].append(float(energies[r]) / float(n_cells))
                occ_r = replicas[r]
                if (s_idx_py % snap_stride_py) == 0:
                    occ_snaps_py[r].append(occ_r.copy())
                for sl in sl_names:
                    m_sl = len(sl_species[sl])
                    cnts = np.bincount(occ_r[sl_sites[sl]], minlength=m_sl).astype(np.float64) / float(
                        sl_sites[sl].size
                    )
                    occ_samples[r][sl].append(cnts)

    max_drift = max(abs(float(energies[r]) - ham.total_energy_eV(replicas[r])) for r in range(n_rep))

    def _block_jackknife_sem(series: np.ndarray, n_blk: int) -> float:
        n_pts = int(series.shape[0])
        b = min(max(2, int(n_blk)), n_pts)
        if b < 2:
            return 0.0
        trimmed = series[: (n_pts // b) * b].reshape(b, -1)
        blk_means = np.mean(trimmed, axis=1)
        grand = float(np.mean(blk_means))
        return math.sqrt(float(np.sum((blk_means - grand) ** 2)) / float(b * (b - 1)))

    pts: List[ConfigurationalTemperaturePoint] = []
    for r, t_k in enumerate(temps):
        es = np.asarray(e_samples[r], dtype=np.float64)
        e_ref0 = float(es[0]) if es.size > 0 else 0.0
        es_shifted = es - e_ref0
        mean_e = e_ref0 + float(np.mean(es_shifted)) if es.size > 0 else 0.0
        sem_e = _block_jackknife_sem(es_shifted, n_jackknife_blocks)
        # Cancellation-safe configurational heat capacity C_V / k_B per primitive cell
        var_e = float(np.var(es_shifted, ddof=1)) if es.size > 1 else 0.0
        cv_kb = float(n_cells) * (float(betas[r]) ** 2) * var_e

        sl_occ_dict: Dict[str, Dict[str, float]] = {}
        sl_sem_dict: Dict[str, Dict[str, float]] = {}
        for sl in sl_names:
            mat = np.stack(occ_samples[r][sl], axis=0)
            sp_tuple = sl_species[sl]
            sl_occ_dict[sl] = {sp_tuple[c]: float(np.mean(mat[:, c])) for c in range(len(sp_tuple))}
            sl_sem_dict[sl] = {
                sp_tuple[c]: _block_jackknife_sem(mat[:, c], n_jackknife_blocks) for c in range(len(sp_tuple))
            }

        sro_shells = _compute_averaged_warren_cowley_sro(
            mp, occ_snaps_py[r] if occ_snaps_py[r] else [replicas[r]], cutoff_angstrom=sro_cutoff_angstrom, n_jackknife_blocks=n_jackknife_blocks
        )
        acc_rate = float(acc_moves[r]) / float(max(1, int(tot_moves[r])))
        pt_rate = float(pt_acc[r]) / float(max(1, int(pt_tot[r])))
        pts.append(
            ConfigurationalTemperaturePoint(
                temperature_K=t_k,
                mean_energy_eV_per_prim=mean_e,
                energy_sem_eV_per_prim=sem_e,
                heat_capacity_kB_per_prim=cv_kb,
                acceptance_rate=acc_rate,
                replica_swap_acceptance_rate=pt_rate,
                sublattice_occupancies=sl_occ_dict,
                sublattice_occupancy_sems=sl_sem_dict,
                warren_cowley_shells=sro_shells,
                final_structure=mp.decode_structure(replicas[r]),
            )
        )

    res = ConfigurationalMCResult(
        ensemble=ens,
        temperatures_K=temps,
        points=tuple(pts),
        lowest_energy_eV_per_prim=best_e / float(n_cells),
        lowest_energy_structure=mp.decode_structure(best_occ),
        max_energy_drift_eV=float(max_drift),
        num_primitive_cells=n_cells,
        num_active_sites=n_act,
        stm_commits=0,
        backend="python",
        allow_inter_sublattice_swaps=bool(allow_inter_sublattice_swaps),
    )
    if compute_free_energy:
        compute_configurational_free_energy_ti(
            ham,
            res,
            allow_inter_sublattice_swaps=allow_inter_sublattice_swaps,
            n_inf_samples=n_inf_samples,
            seed=int(seed) + 7919,
        )
    return res


# ============================================================================
# 6. Exact Microstate Partition-Function Enumeration & Detailed-Balance Audit
# ============================================================================


def exact_configurational_thermodynamics(
    model_or_hamiltonian: ClusterExpansionModel | CompiledSupercellHamiltonian,
    *,
    supercell_dims: Tuple[int, int, int] = (2, 2, 1),
    temperatures_K: Sequence[float] = (300.0, 600.0, 1200.0),
    ensemble: Literal["canonical", "semi_grand_canonical"] = "canonical",
    species_counts: Optional[Mapping[str, int]] = None,
    sublattice_species_counts: Optional[Mapping[str, Mapping[str, int]]] = None,
    chemical_potentials_eV: Optional[Mapping[str, float]] = None,
    sro_cutoff_angstrom: float = 4.5,
    max_states: int = 65536,
) -> Dict[str, Any]:
    r"""
    Exact partition-function sum over all microstates of a small supercell (`\prod_i M_i <= max_states`),
    providing a zero-approximation reference (`exact_reference="exact_enumeration"`) for `<E(T)>`,
    `C_V(T) / k_B`, sublattice occupancies `<c_{u, s}(T)>`, and Warren-Cowley `SRO` `\alpha_n(T)`.
    """
    ens = str(ensemble).strip().lower()
    if ens not in ("canonical", "semi_grand_canonical"):
        raise ValueError(f"Unsupported ensemble {ensemble!r}; expected 'canonical' or 'semi_grand_canonical'.")
    if isinstance(model_or_hamiltonian, CompiledSupercellHamiltonian):
        ham = model_or_hamiltonian
        if ens == "semi_grand_canonical" and chemical_potentials_eV:
            ham = ham.with_chemical_potentials(chemical_potentials_eV)
    else:
        ham = compile_supercell_hamiltonian(
            model_or_hamiltonian,
            supercell_dims,
            chemical_potentials_eV=chemical_potentials_eV if ens == "semi_grand_canonical" else None,
        )

    mp = ham.mapping
    cs = mp.cluster_space
    specs = cs.site_specs
    act = [int(i) for i in mp.active_sc_indices]
    n_cells = mp.num_primitive_cells
    n_sc = len(mp.template_supercell.sites)

    total_space = 1
    ranges: List[ range ] = []
    for i in act:
        m_i = specs[int(mp.sc_to_prim_site[i])].num_species
        total_space *= m_i
        ranges.append(range(m_i))
        if total_space > int(max_states):
            raise ValueError(
                f"Configuration space size exceeds max_states={max_states}; use run_configurational_mc."
            )

    target_global = (
        {_strip_element_symbol(k): int(v) for k, v in species_counts.items() if int(v) > 0}
        if (ens == "canonical" and species_counts is not None)
        else None
    )
    target_sl = (
        {
            str(sl): {_strip_element_symbol(k): int(v) for k, v in cmap.items() if int(v) > 0}
            for sl, cmap in sublattice_species_counts.items()
        }
        if (ens == "canonical" and sublattice_species_counts is not None)
        else None
    )

    sl_names = cs.sublattice_names
    sl_sites: Dict[str, np.ndarray] = {
        sl: np.array([i for i in act if specs[int(mp.sc_to_prim_site[i])].sublattice_label == sl], dtype=np.int64)
        for sl in sl_names
    }
    sl_species: Dict[str, Tuple[str, ...]] = {
        sl: specs[int(mp.sc_to_prim_site[int(sl_sites[sl][0])])].allowed_species for sl in sl_names
    }

    states_occ: List[np.ndarray] = []
    states_e: List[float] = []
    occ_buf = np.zeros(n_sc, dtype=np.int64)

    for tup in itertools.product(*ranges):
        for pos, site_i in enumerate(act):
            occ_buf[site_i] = tup[pos]
        if target_global is not None:
            cnt_g: Dict[str, int] = {}
            for site_i in act:
                el = specs[int(mp.sc_to_prim_site[site_i])].allowed_species[int(occ_buf[site_i])]
                cnt_g[el] = cnt_g.get(el, 0) + 1
            if cnt_g != target_global:
                continue
        if target_sl is not None:
            ok_sl = True
            for sl, sites_arr in sl_sites.items():
                cnt_s: Dict[str, int] = {}
                sp_sl = sl_species[sl]
                for site_i in sites_arr:
                    el = sp_sl[int(occ_buf[int(site_i)])]
                    cnt_s[el] = cnt_s.get(el, 0) + 1
                if cnt_s != target_sl.get(sl, {}):
                    ok_sl = False
                    break
            if not ok_sl:
                continue
        states_occ.append(occ_buf.copy())
        states_e.append(ham.total_energy_eV(occ_buf))

    if not states_occ:
        raise ValueError("No valid microstates match the requested canonical stoichiometry constraints.")

    e_tot_arr = np.array(states_e, dtype=np.float64)
    e_prim_arr = e_tot_arr / float(n_cells)
    e_min_tot = float(np.min(e_tot_arr))

    # Precompute sublattice occupancies and SRO per state
    state_sl_occ: Dict[str, np.ndarray] = {}
    for sl in sl_names:
        m_sl = len(sl_species[sl])
        s_idx = sl_sites[sl]
        mat = np.zeros((len(states_occ), m_sl), dtype=np.float64)
        for st_id, st_occ in enumerate(states_occ):
            mat[st_id, :] = np.bincount(st_occ[s_idx], minlength=m_sl).astype(np.float64) / float(s_idx.size)
        state_sl_occ[sl] = mat

    state_sro = [compute_warren_cowley_sro(mp, st_occ, cutoff_angstrom=sro_cutoff_angstrom) for st_occ in states_occ]

    results_by_T: List[Dict[str, Any]] = []
    for t_k in temperatures_K:
        beta = 1.0 / (KB_EV_PER_K * float(t_k))
        boltz = np.exp(-beta * (e_tot_arr - e_min_tot))
        z_part = float(np.sum(boltz))
        probs = boltz / z_part

        mean_e = float(np.dot(probs, e_prim_arr))
        var_e_tot = float(np.dot(probs, (e_tot_arr - float(np.dot(probs, e_tot_arr))) ** 2))
        cv_kb = (beta * beta * var_e_tot) / float(n_cells)

        sl_dict: Dict[str, Dict[str, float]] = {}
        for sl in sl_names:
            avg_vec = probs @ state_sl_occ[sl]
            sl_dict[sl] = {sl_species[sl][c]: float(avg_vec[c]) for c in range(len(sl_species[sl]))}

        # Thermal-average SRO shells (conditional on non-trivial composition states where alpha^{A,B} is defined)
        sro_avg: List[Dict[str, Any]] = []
        ref_shells = next((sh_list for sh_list in state_sro if sh_list), [])
        if ref_shells:
            for sh_pos, sh_template in enumerate(ref_shells):
                keys = sorted(
                    {
                        k
                        for st_shells in state_sro
                        if sh_pos < len(st_shells)
                        for k in st_shells[sh_pos]["warren_cowley_alpha"].keys()
                    }
                )
                avg_alpha: Dict[str, float] = {}
                for k in keys:
                    num = 0.0
                    den = 0.0
                    for st_id in range(len(states_occ)):
                        amap = state_sro[st_id][sh_pos]["warren_cowley_alpha"]
                        if k in amap:
                            p_w = float(probs[st_id])
                            num += p_w * float(amap[k])
                            den += p_w
                    if den > 0.0:
                        avg_alpha[k] = num / den
                sro_avg.append(
                    {
                        "shell_index": sh_template["shell_index"],
                        "distance_angstrom": sh_template["distance_angstrom"],
                        "warren_cowley_alpha": avg_alpha,
                    }
                )

        free_e = (e_min_tot - math.log(z_part) / beta) / float(n_cells)
        results_by_T.append(
            {
                "temperature_K": float(t_k),
                "mean_energy_eV_per_prim": mean_e,
                "heat_capacity_kB_per_prim": cv_kb,
                "sublattice_occupancies": sl_dict,
                "warren_cowley_shells": sro_avg,
                "free_energy_eV_per_prim": free_e,
                "entropy_kB_per_prim": beta * (mean_e - free_e),
            }
        )

    return {
        "ensemble": ens,
        "num_microstates": len(states_occ),
        "ground_state_energy_eV_per_prim": float(np.min(e_prim_arr)),
        "points": results_by_T,
    }


def audit_canonical_swap_detailed_balance(
    ham: CompiledSupercellHamiltonian,
    species_counts: Mapping[str, int],
    *,
    temperature_K: float = 800.0,
    allow_inter_sublattice_swaps: bool = True,
    max_states: int = 4096,
) -> Dict[str, Any]:
    """
    Builds the exact raw Markov transition matrix `W(sigma -> sigma')` of the canonical swap proposal +
    Metropolis acceptance on all valid canonical microstates and audits raw detailed balance
    `max_{a != b} |P_eq(a) W(a -> b) - P_eq(b) W(b -> a)|` and row stochasticity `max_a |sum_b W(a -> b) - 1|`.
    """
    mp = ham.mapping
    cs = mp.cluster_space
    specs = cs.site_specs
    act = [int(i) for i in mp.active_sc_indices]
    n_sc = len(mp.template_supercell.sites)
    target = {_strip_element_symbol(k): int(v) for k, v in species_counts.items() if int(v) > 0}

    total_space = 1
    ranges = []
    for i in act:
        m_i = specs[int(mp.sc_to_prim_site[i])].num_species
        total_space *= m_i
        ranges.append(range(m_i))
        if total_space > int(max_states):
            raise ValueError(f"State space exceeds max_states={max_states} for exact transition matrix audit.")

    states: List[Tuple[int, ...]] = []
    state_to_id: Dict[Tuple[int, ...], int] = {}
    occ_buf = np.zeros(n_sc, dtype=np.int64)
    energies: List[float] = []

    for tup in itertools.product(*ranges):
        for pos, site_i in enumerate(act):
            occ_buf[site_i] = tup[pos]
        cnt: Dict[str, int] = {}
        for site_i in act:
            el = specs[int(mp.sc_to_prim_site[site_i])].allowed_species[int(occ_buf[site_i])]
            cnt[el] = cnt.get(el, 0) + 1
        if cnt != target:
            continue
        key = tuple(int(x) for x in occ_buf)
        state_to_id[key] = len(states)
        states.append(key)
        energies.append(ham.total_energy_eV(occ_buf))

    n_st = len(states)
    if n_st < 2:
        raise ValueError("Need at least 2 canonical microstates to audit detailed balance.")

    e_arr = np.array(energies, dtype=np.float64)
    beta = 1.0 / (KB_EV_PER_K * float(temperature_K))
    boltz = np.exp(-beta * (e_arr - float(np.min(e_arr))))
    p_eq = boltz / float(np.sum(boltz))

    channels = _canonical_swap_channels(
        mp,
        np.array(states[0], dtype=np.int64),
        allow_inter_sublattice_swaps=allow_inter_sublattice_swaps,
    )
    n_ch = len(channels)
    site_sl = [specs[int(mp.sc_to_prim_site[i])].sublattice_label for i in range(n_sc)]
    site_allowed = [specs[int(mp.sc_to_prim_site[i])].allowed_species for i in range(n_sc)]
    site_elem_to_code = [
        {el: code for code, el in enumerate(specs[int(mp.sc_to_prim_site[i])].allowed_species)} for i in range(n_sc)
    ]

    w_mat = np.zeros((n_st, n_st), dtype=np.float64)
    for a_id, st_key in enumerate(states):
        if n_ch == 0:
            w_mat[a_id, a_id] = 1.0
            continue
        occ_a = np.array(st_key, dtype=np.int64)
        for ea, eb, sl_flt in channels:
            list_a = [
                i
                for i in act
                if site_allowed[i][int(occ_a[i])] == ea and (sl_flt is None or site_sl[i] == sl_flt)
            ]
            list_b = [
                i
                for i in act
                if site_allowed[i][int(occ_a[i])] == eb and (sl_flt is None or site_sl[i] == sl_flt)
            ]
            if not list_a or not list_b:
                w_mat[a_id, a_id] += 1.0 / float(n_ch)
                continue
            q_pair = 1.0 / float(n_ch * len(list_a) * len(list_b))
            for si in list_a:
                for sj in list_b:
                    cb_i = site_elem_to_code[si].get(eb, -1)
                    ca_j = site_elem_to_code[sj].get(ea, -1)
                    if cb_i < 0 or ca_j < 0:
                        w_mat[a_id, a_id] += q_pair
                        continue
                    occ_b = occ_a.copy()
                    occ_b[si] = cb_i
                    occ_b[sj] = ca_j
                    b_id = state_to_id[tuple(int(x) for x in occ_b)]
                    de = float(e_arr[b_id] - e_arr[a_id])
                    acc = 1.0 if de <= 0.0 else math.exp(-min(700.0, beta * de))
                    w_mat[a_id, b_id] += q_pair * acc
                    w_mat[a_id, a_id] += q_pair * (1.0 - acc)

    row_sum_err = float(np.max(np.abs(np.sum(w_mat, axis=1) - 1.0)))
    flux = p_eq[:, None] * w_mat
    db_err = float(np.max(np.abs(flux - flux.T)))
    stationary_err = float(np.max(np.abs(p_eq @ w_mat - p_eq)))
    return {
        "num_states": n_st,
        "max_row_sum_error": row_sum_err,
        "max_detailed_balance_violation": db_err,
        "max_stationary_distribution_error": stationary_err,
        "transition_matrix": w_mat,
        "equilibrium_probabilities": p_eq,
    }


# ============================================================================
# 7. Point-Defect Lattice-Gas CE Factory & Dilute Fermi-Dirac Equilibrium
# ============================================================================


def build_defect_lattice_gas_ce(
    cluster_space: ClusterSpace,
    defect_formation_energies_eV: Mapping[str, float],
    *,
    pair_interactions_eV: Optional[
        Mapping[int | str | Tuple[str, str, float] | Tuple[str, str, float, float], float]
    ] = None,
    reference_energy_eV_per_prim: float = 0.0,
    host_species: Optional[str | Mapping[str, str]] = None,
    defect_species: Optional[str | Mapping[str, str]] = None,
) -> ClusterExpansionModel:
    """
    Convenience wrapper around `ClusterExpansionModel.from_sublattice_defect_energies`
    building an exact binary point-defect / vacancy lattice-gas `ClusterExpansionModel`.
    """
    return ClusterExpansionModel.from_sublattice_defect_energies(
        cluster_space,
        defect_formation_energies_eV,
        pair_interactions_eV=pair_interactions_eV,
        reference_energy_eV_per_prim=reference_energy_eV_per_prim,
        host_species=host_species,
        defect_species=defect_species,
    )


@dataclass(frozen=True)
class DiluteDefectEquilibriumResult:
    """Non-interacting multi-sublattice Fermi-Dirac point-defect equilibrium vs. temperature."""

    temperatures_K: Tuple[float, ...]
    defect_chemical_potentials_eV: Tuple[float, ...]
    sublattice_names: Tuple[str, ...]
    sublattice_multiplicities: Dict[str, float]
    sublattice_formation_energies_eV: Dict[str, float]
    sublattice_defect_fractions: Dict[str, np.ndarray]  # shape (n_T,)
    total_defects_per_prim: np.ndarray  # shape (n_T,)
    configurational_entropy_kB_per_prim: np.ndarray  # shape (n_T,)
    grand_potential_eV_per_prim: np.ndarray  # shape (n_T,)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "temperatures_K": list(self.temperatures_K),
            "defect_chemical_potentials_eV": list(self.defect_chemical_potentials_eV),
            "sublattice_names": list(self.sublattice_names),
            "sublattice_multiplicities": dict(self.sublattice_multiplicities),
            "sublattice_formation_energies_eV": dict(self.sublattice_formation_energies_eV),
            "sublattice_defect_fractions": {
                k: v.tolist() for k, v in self.sublattice_defect_fractions.items()
            },
            "total_defects_per_prim": self.total_defects_per_prim.tolist(),
            "configurational_entropy_kB_per_prim": self.configurational_entropy_kB_per_prim.tolist(),
            "grand_potential_eV_per_prim": self.grand_potential_eV_per_prim.tolist(),
        }


def _extract_isolated_defect_energies_from_ce(
    model: ClusterExpansionModel,
    *,
    host_species: Optional[str | Mapping[str, str]] = None,
    defect_species: Optional[str | Mapping[str, str]] = None,
    return_per_site: bool = False,
) -> Any:
    """
    Invert the binary Sanchez ECI representation to recover exact isolated single-defect
    formation energies `E_f^{(L)}` and site multiplicities `M_L` per primitive cell.
    """
    cs = model.cluster_space
    specs = cs.site_specs
    basis2 = sanchez_point_basis(2)
    sl_names = cs.sublattice_names
    mults: Dict[str, float] = {}
    s_host: Dict[str, float] = {}
    delta_s: Dict[str, float] = {}
    model_host_map = getattr(model, "defect_host_species", None)
    if host_species is None and defect_species is None and model_host_map:
        host_species = model_host_map
    warned_implicit_host = False
    for sl in sl_names:
        sl_specs = [sp for sp in specs if sp.is_active and sp.sublattice_label == sl]
        mults[sl] = float(len(sl_specs))
        allowed = sl_specs[0].allowed_species
        if len(allowed) != 2:
            raise ValueError(
                f"Dilute defect equilibrium extraction requires binary sublattices; {sl!r} has {allowed!r}."
            )
        h_sp = (
            host_species[sl]
            if isinstance(host_species, Mapping) and sl in host_species
            else (host_species if isinstance(host_species, str) else None)
        )
        d_sp = (
            defect_species[sl]
            if isinstance(defect_species, Mapping) and sl in defect_species
            else (defect_species if isinstance(defect_species, str) else None)
        )
        if h_sp is not None:
            h_code = allowed.index(_strip_element_symbol(h_sp))
            d_code = 1 - h_code
        elif d_sp is not None:
            d_code = allowed.index(_strip_element_symbol(d_sp))
            h_code = 1 - d_code
        else:
            h_code, d_code = 0, 1
            if not warned_implicit_host:
                import warnings as _warnings

                _warnings.warn(
                    f"host_species was not recorded on the ClusterExpansionModel or passed to "
                    f"evaluate_dilute_defect_equilibrium; assuming allowed_species[0]={allowed[0]!r} "
                    f"is the host on sublattice {sl!r}. Pass host_species explicitly to avoid ambiguity.",
                    UserWarning,
                    stacklevel=3,
                )
                warned_implicit_host = True
        s_host[sl] = float(basis2[h_code, 0])
        delta_s[sl] = float(basis2[d_code, 0]) - s_host[sl]

    # Exact isolated single-defect formation energy E_f(u) at each active primitive site u across ALL
    # orbit orders (1-body, 2-body, 3-body, ...) in the infinite crystal:
    #   E_f(u) = sum_{nu: order>=1} J_nu * sum_{cl in orb_nu} sum_{r: cl[r].u == u}
    #              (phi_{alpha_r}(d_u) - phi_{alpha_r}(h_u)) * prod_{r' != r} phi_{alpha_{r'}}(h_{v_{r'}})
    ef_by_site: Dict[int, float] = {u: 0.0 for u, sp in enumerate(specs) if sp.is_active}
    for orb in cs.orbits:
        if orb.order == 0:
            continue
        j_nu = float(model.eci_eV[orb.orbit_index])
        if abs(j_nu) <= 1.0e-30:
            continue
        for cl in orb.canonical_clusters:
            k_ord = len(cl)
            for r in range(k_ord):
                u_r = int(cl[r][0])
                l_r = specs[u_r].sublattice_label
                prod_other = 1.0
                for rp in range(k_ord):
                    if rp == r:
                        continue
                    u_p = int(cl[rp][0])
                    prod_other *= s_host[specs[u_p].sublattice_label]
                ef_by_site[u_r] += j_nu * delta_s[l_r] * prod_other

    ef: Dict[str, float] = {}
    ef_per_sl_sites: Dict[str, Tuple[float, ...]] = {}
    for sl in sl_names:
        sl_u = [u for u, sp in enumerate(specs) if sp.is_active and sp.sublattice_label == sl]
        vals_u = tuple(float(ef_by_site[u]) for u in sl_u)
        ef_per_sl_sites[sl] = vals_u
        ef[sl] = float(np.mean(vals_u))
    if return_per_site:
        return ef, mults, ef_per_sl_sites
    return ef, mults


def evaluate_dilute_defect_equilibrium(
    model_or_energies: ClusterExpansionModel | Mapping[str, float],
    temperatures_K: Sequence[float],
    *,
    defect_chemical_potential_eV: float | Sequence[float] = 0.0,
    sublattice_multiplicities: Optional[Mapping[str, float]] = None,
    host_species: Optional[str | Mapping[str, str]] = None,
    defect_species: Optional[str | Mapping[str, str]] = None,
) -> DiluteDefectEquilibriumResult:
    """
    Evaluate exact non-interacting multi-sublattice Fermi-Dirac point-defect equilibrium:

        f_L(T)            = 1 / (1 + exp((E_f^{(L)} - mu_def(T)) / (k_B T))),
        delta(T)          = sum_L M_L * f_L(T),
        S_conf(T) / k_B   = -sum_L M_L * [f_L ln f_L + (1 - f_L) ln(1 - f_L)],
        Omega_dilute(T)   = -k_B T * sum_L M_L * ln(1 + exp(-(E_f^{(L)} - mu_def(T)) / (k_B T))).

    Note on sign convention: `defect_chemical_potential_eV` equals `mu_defect - mu_host`
    (matching `compile_supercell_hamiltonian(..., chemical_potentials_eV=...)`). For a
    vacancy `V_X` in equilibrium with an open `X` gas reservoir at chemical potential
    shift `Delta mu_X(T, p)`, pass `defect_chemical_potential_eV = -Delta mu_X(T, p)` so
    `Delta Omega_L = E_f^{(L)} + Delta mu_X(T, p)`.
    """
    temps = tuple(float(t) for t in temperatures_K)
    if not temps or any((not math.isfinite(t)) or t <= 0.0 for t in temps):
        raise ValueError(f"temperatures_K must be non-empty positive finite values, got {temperatures_K!r}.")
    n_t = len(temps)

    if isinstance(defect_chemical_potential_eV, (int, float, np.floating)):
        mu_seq = tuple(float(defect_chemical_potential_eV) for _ in range(n_t))
    else:
        mu_seq = tuple(float(x) for x in defect_chemical_potential_eV)
        if len(mu_seq) != n_t:
            raise ValueError(
                f"defect_chemical_potential_eV length {len(mu_seq)} must match len(temperatures_K)={n_t}."
            )
    if any(not math.isfinite(m) for m in mu_seq):
        raise ValueError("defect_chemical_potential_eV must contain only finite values.")

    ef_per_sl_sites: Dict[str, Tuple[float, ...]]
    if isinstance(model_or_energies, ClusterExpansionModel):
        ef_map, inferred_mults, ef_per_sl_sites = _extract_isolated_defect_energies_from_ce(
            model_or_energies,
            host_species=host_species,
            defect_species=defect_species,
            return_per_site=True,
        )
        sl_names = tuple(model_or_energies.cluster_space.sublattice_names)
        if sublattice_multiplicities is not None:
            mults = {sl: float(sublattice_multiplicities[sl]) for sl in sl_names}
        else:
            mults = inferred_mults
    else:
        ef_map = {str(k): float(v) for k, v in model_or_energies.items()}
        if not ef_map:
            raise ValueError("model_or_energies mapping must be non-empty.")
        sl_names = tuple(ef_map.keys())
        if sublattice_multiplicities is not None:
            mults = {sl: float(sublattice_multiplicities[sl]) for sl in sl_names}
        else:
            mults = {sl: 1.0 for sl in sl_names}
        ef_per_sl_sites = {sl: (ef_map[sl],) for sl in sl_names}

    for sl in sl_names:
        if not math.isfinite(ef_map[sl]) or any(not math.isfinite(v) for v in ef_per_sl_sites[sl]):
            raise ValueError(f"Non-finite formation energy for sublattice {sl!r}: {ef_map[sl]!r}.")
        if not math.isfinite(mults[sl]) or mults[sl] <= 0.0:
            raise ValueError(f"sublattice_multiplicities[{sl!r}] must be positive finite, got {mults[sl]!r}.")

    fracs: Dict[str, np.ndarray] = {sl: np.zeros(n_t, dtype=np.float64) for sl in sl_names}
    tot_def = np.zeros(n_t, dtype=np.float64)
    s_conf = np.zeros(n_t, dtype=np.float64)
    omega_arr = np.zeros(n_t, dtype=np.float64)

    for idx, (t_k, mu_d) in enumerate(zip(temps, mu_seq)):
        kbt = KB_EV_PER_K * t_k
        for sl in sl_names:
            m_l = mults[sl]
            site_efs = ef_per_sl_sites[sl]
            w_site = m_l / float(len(site_efs))
            sl_def_sum = 0.0
            for ef_u in site_efs:
                d_omega = ef_u - mu_d
                x = d_omega / kbt
                if x >= 0.0:
                    ex = math.exp(-x) if x < 700.0 else 0.0
                    f_u = ex / (1.0 + ex)
                    log_z = math.log1p(ex)
                else:
                    ex = math.exp(x) if x > -700.0 else 0.0
                    f_u = 1.0 / (1.0 + ex)
                    log_z = -x + math.log1p(ex)
                sl_def_sum += w_site * f_u
                if 1.0e-300 < f_u < 1.0 - 1.0e-16:
                    s_conf[idx] += -w_site * (f_u * math.log(f_u) + (1.0 - f_u) * math.log1p(-f_u))
                omega_arr[idx] += -kbt * w_site * log_z
            fracs[sl][idx] = sl_def_sum / m_l
            tot_def[idx] += sl_def_sum

    return DiluteDefectEquilibriumResult(
        temperatures_K=temps,
        defect_chemical_potentials_eV=mu_seq,
        sublattice_names=sl_names,
        sublattice_multiplicities=mults,
        sublattice_formation_energies_eV=ef_map,
        sublattice_defect_fractions=fracs,
        total_defects_per_prim=tot_def,
        configurational_entropy_kB_per_prim=s_conf,
        grand_potential_eV_per_prim=omega_arr,
    )
