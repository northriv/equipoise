# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
CIF Neighbor-Shell Enumeration, Substitutional Disordered Lattices & Nuclear Spin Baths (`F11`)
===============================================================================================

Provides the shared crystallographic structure-to-disorder foundation (`equipoise.substitutional_lattice`)
used across ruby optical spectroscopy (`F8` pair bond geometry, `F10` excitation migration KMC) and
NMR/ODMR (`F19` Cluster-Correlation Expansion nuclear spin baths, `F21` defect pair enumeration):

1. **Neighbor-Shell & Polyhedral Sharing Topology Enumeration (`enumerate_neighbor_shells`)**:
   - Reads any `CrystalStructure` (from `parse_cif_structure`), enumerating periodic cation-cation
     neighbor shells (`1nn`, `2nn`, `3nn`, `4nn`, ...) with exact distance `r_n` [`Angstrom`],
     coordination number `z_n`, `c`-axis polar angle `theta_c_deg`, bridging anion count &
     polyhedral sharing classification (`'face_sharing'` [3 shared anions], `'edge_sharing'`
     [2 shared anions], `'corner_sharing'` [1 shared anion], `'unbridged'` [0 shared anions]),
     and `M-O-M` bridging angles.

2. **Substitutional Disordered Supercell & Exact Binomial Pair Audit (`generate_substitutional_lattice`)**:
   - Generates periodic `(L_1, L_2, L_3)` substitutional lattices at concentration `x` (supporting
     both uncorrelated Bernoulli / fixed-count random substitution and short-range-order `sro_alpha`
     clustering/repulsion) in `O(N_dopants)` memory and time (handling `40x40x40` = `768,000`
     corundum `Al` sites in milliseconds on 1 CPU).
   - Classifies every dopant into isolated single ions, strictly isolated `1nn..K-nn` pairs, and
     `>= 3`-ion clusters, and verifies measured bond & isolated-pair fractions against the exact
     lattice-graph binomial formula `\sum_{B \in \mathrm{shell}\ n} x (1 - x)^{|(N(A) \cup N(B)) \setminus \{A, B\}|}`.

3. **Natural-Abundance Nuclear Spin Bath Generator (`generate_nuclear_spin_bath`)**:
   - Populates surrounding host crystal sites within `cutoff_radius_A` with magnetic nuclear
     isotopes sampled from `NUCLEAR_ISOTOPES` natural abundances (or custom isotopic enrichment),
     feeding directly into `F19` CCE Hahn-echo `T_2` calculations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple
import warnings

import numpy as np

from .abinitio import CrystalStructure, parse_cif_structure
from .resonance import NUCLEAR_ISOTOPES, NuclearIsotope


# ============================================================================
# 1. Built-In Canonical Host Crystal CIFs (Self-Contained 1-CPU Presets)
# ============================================================================

# Corundum alpha-Al2O3: R-3c (No. 167, hexagonal axes), Lewis, Schwarzenbach & Flack, Acta Cryst. A38, 733 (1982)
CORUNDUM_AL2O3_CIF: str = """data_alpha_Al2O3
_symmetry_space_group_name_H-M   'R -3 c'
_cell_length_a   4.7590
_cell_length_b   4.7590
_cell_length_c   12.9910
_cell_angle_alpha   90.0
_cell_angle_beta    90.0
_cell_angle_gamma   120.0
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z'
'-y, x-y, z'
'-x+y, -x, z'
'y, x, -z+1/2'
'x-y, -y, -z+1/2'
'-x, -x+y, -z+1/2'
'-x, -y, -z'
'y, -x+y, -z'
'x-y, x, -z'
'-y, -x, z+1/2'
'-x+y, y, z+1/2'
'x, x-y, z+1/2'
'x+2/3, y+1/3, z+1/3'
'-y+2/3, x-y+1/3, z+1/3'
'-x+y+2/3, -x+1/3, z+1/3'
'y+2/3, x+1/3, -z+5/6'
'x-y+2/3, -y+1/3, -z+5/6'
'-x+2/3, -x+y+1/3, -z+5/6'
'-x+2/3, -y+1/3, -z+1/3'
'y+2/3, -x+y+1/3, -z+1/3'
'x-y+2/3, x+1/3, -z+1/3'
'-y+2/3, -x+1/3, z+5/6'
'-x+y+2/3, y+1/3, z+5/6'
'x+2/3, x-y+1/3, z+5/6'
'x+1/3, y+2/3, z+2/3'
'-y+1/3, x-y+2/3, z+2/3'
'-x+y+1/3, -x+2/3, z+2/3'
'y+1/3, x+2/3, -z+1/6'
'x-y+1/3, -y+2/3, -z+1/6'
'-x+1/3, -x+y+2/3, -z+1/6'
'-x+1/3, -y+2/3, -z+2/3'
'y+1/3, -x+y+2/3, -z+2/3'
'x-y+1/3, x+2/3, -z+2/3'
'-y+1/3, -x+2/3, z+1/6'
'-x+y+1/3, y+2/3, z+1/6'
'x+1/3, x-y+2/3, z+1/6'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Al1 Al 0.00000 0.00000 0.35216 1.0
O1  O  0.30624 0.00000 0.25000 1.0
"""

# Diamond (C, Fd-3m conventional 8-atom cubic cell, a = 3.5668 A)
DIAMOND_CIF: str = """data_diamond
_symmetry_space_group_name_H-M   'P 1'
_cell_length_a   3.5668
_cell_length_b   3.5668
_cell_length_c   3.5668
_cell_angle_alpha   90.0
_cell_angle_beta    90.0
_cell_angle_gamma   90.0
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
C1 C 0.00 0.00 0.00 1.0
C2 C 0.00 0.50 0.50 1.0
C3 C 0.50 0.00 0.50 1.0
C4 C 0.50 0.50 0.00 1.0
C5 C 0.25 0.25 0.25 1.0
C6 C 0.25 0.75 0.75 1.0
C7 C 0.75 0.25 0.75 1.0
C8 C 0.75 0.75 0.25 1.0
"""

# 4H-SiC (P6_3mc, a = 3.0730 A, c = 10.053 A, 8 atoms/cell)
SIC_4H_CIF: str = """data_4H_SiC
_symmetry_space_group_name_H-M   'P 1'
_cell_length_a   3.0730
_cell_length_b   3.0730
_cell_length_c   10.0530
_cell_angle_alpha   90.0
_cell_angle_beta    90.0
_cell_angle_gamma   120.0
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Si1 Si 0.000000 0.000000 0.00000 1.0
Si2 Si 0.000000 0.000000 0.50000 1.0
Si3 Si 0.333333 0.666667 0.25000 1.0
Si4 Si 0.666667 0.333333 0.75000 1.0
C1  C  0.000000 0.000000 0.18750 1.0
C2  C  0.000000 0.000000 0.68750 1.0
C3  C  0.333333 0.666667 0.43750 1.0
C4  C  0.666667 0.333333 0.93750 1.0
"""

# Hexagonal Boron Nitride hBN (P6_3/mmc, a = 2.504 A, c = 6.661 A, 4 atoms/cell)
HBN_CIF: str = """data_hBN
_symmetry_space_group_name_H-M   'P 1'
_cell_length_a   2.5040
_cell_length_b   2.5040
_cell_length_c   6.6610
_cell_angle_alpha   90.0
_cell_angle_beta    90.0
_cell_angle_gamma   120.0
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
B1 B 0.333333 0.666667 0.25000 1.0
B2 B 0.666667 0.333333 0.75000 1.0
N1 N 0.333333 0.666667 0.75000 1.0
N2 N 0.666667 0.333333 0.25000 1.0
"""

# Silicon (Si, Fd-3m conventional 8-atom cubic cell, a = 5.4310 A)
SILICON_CIF: str = """data_silicon
_symmetry_space_group_name_H-M   'P 1'
_cell_length_a   5.4310
_cell_length_b   5.4310
_cell_length_c   5.4310
_cell_angle_alpha   90.0
_cell_angle_beta    90.0
_cell_angle_gamma   90.0
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Si1 Si 0.00 0.00 0.00 1.0
Si2 Si 0.00 0.50 0.50 1.0
Si3 Si 0.50 0.00 0.50 1.0
Si4 Si 0.50 0.50 0.00 1.0
Si5 Si 0.25 0.25 0.25 1.0
Si6 Si 0.25 0.75 0.75 1.0
Si7 Si 0.75 0.25 0.75 1.0
Si8 Si 0.75 0.75 0.25 1.0
"""

_BUILTIN_HOST_CIFS: Dict[str, str] = {
    "corundum": CORUNDUM_AL2O3_CIF,
    "alpha_al2o3": CORUNDUM_AL2O3_CIF,
    "al2o3": CORUNDUM_AL2O3_CIF,
    "ruby_host": CORUNDUM_AL2O3_CIF,
    "diamond": DIAMOND_CIF,
    "4h_sic": SIC_4H_CIF,
    "4h-sic": SIC_4H_CIF,
    "sic": SIC_4H_CIF,
    "hbn": HBN_CIF,
    "h-bn": HBN_CIF,
    "silicon": SILICON_CIF,
    "si": SILICON_CIF,
}


def get_builtin_host_cif(name: str) -> str:
    key = str(name).strip().lower()
    if key not in _BUILTIN_HOST_CIFS:
        raise KeyError(f"Unknown built-in host CIF {name!r}; available: {sorted(_BUILTIN_HOST_CIFS.keys())}")
    return _BUILTIN_HOST_CIFS[key]


def _structure_with_warnings(parsed: Mapping[str, Any]) -> CrystalStructure:
    """The structure of a parsed CIF; what the reader left out or changed is told as a `UserWarning`."""
    for msg in parsed["warnings"]:
        warnings.warn(f"CIF {parsed['data_block'] or 'structure'}: {msg}", UserWarning, stacklevel=3)
    return parsed["structure"]


def resolve_crystal_structure(
    structure_or_cif: CrystalStructure | str | Path,
    *,
    reduce_to_primitive: bool = False,
) -> CrystalStructure:
    """Resolves a `CrystalStructure`, built-in host preset name, `.cif` file path, or inline CIF string."""
    if isinstance(structure_or_cif, CrystalStructure):
        return structure_or_cif
    if isinstance(structure_or_cif, Path):
        txt = structure_or_cif.read_text(encoding="utf-8")
        return _structure_with_warnings(parse_cif_structure(txt, reduce_to_primitive=reduce_to_primitive))
    if isinstance(structure_or_cif, str):
        s = structure_or_cif.strip()
        if s.lower() in _BUILTIN_HOST_CIFS:
            return _structure_with_warnings(parse_cif_structure(_BUILTIN_HOST_CIFS[s.lower()], reduce_to_primitive=reduce_to_primitive))
        if "data_" in s or "_cell_length_a" in s or "_cell.length_a" in s:
            return _structure_with_warnings(parse_cif_structure(s, reduce_to_primitive=reduce_to_primitive))
        p = Path(s)
        if p.exists():
            return _structure_with_warnings(parse_cif_structure(p.read_text(encoding="utf-8"), reduce_to_primitive=reduce_to_primitive))
        raise ValueError(f"Could not resolve {structure_or_cif!r} as preset name, CIF path, or CIF text.")
    raise TypeError(f"Expected CrystalStructure, preset name, or CIF path/text, got {type(structure_or_cif).__name__}.")


# ============================================================================
# 2. Neighbor-Shell & Polyhedral Sharing Topology Enumeration (`F11`)
# ============================================================================


@dataclass(frozen=True)
class NeighborShellInfo:
    """Summary of one crystallographic neighbor shell (`1nn`, `2nn`, ...) on a sublattice (`F11`)."""

    shell_index: int
    distance_A: float
    coordination_number: int
    sharing_topology: str  # "face_sharing", "edge_sharing", "corner_sharing", or "unbridged"
    shared_anion_count: int
    bridging_angles_deg: Tuple[float, ...]
    c_axis_angles_deg: Tuple[float, ...]
    min_c_axis_angle_deg: float
    representative_vector_A: Tuple[float, float, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "shell_index": int(self.shell_index),
            "distance_A": float(self.distance_A),
            "coordination_number": int(self.coordination_number),
            "sharing_topology": str(self.sharing_topology),
            "shared_anion_count": int(self.shared_anion_count),
            "bridging_angles_deg": list(self.bridging_angles_deg),
            "c_axis_angles_deg": list(self.c_axis_angles_deg),
            "min_c_axis_angle_deg": float(self.min_c_axis_angle_deg),
            "representative_vector_A": list(self.representative_vector_A),
        }


def _lattice_search_bounds(lat: np.ndarray, cutoff_A: float) -> Tuple[int, int, int]:
    """Exact supercell integer image bounds `(N1, N2, N3)` enclosing any sphere of radius `cutoff_A`."""
    # Perpendicular plane spacing for lattice row i is 1 / ||(lat^{-1})[:, i]||
    inv_lat = np.linalg.inv(lat)
    col_norms = np.linalg.norm(inv_lat, axis=0)
    return (
        max(1, int(math.ceil(float(cutoff_A) * float(col_norms[0]) + 1.0e-9))),
        max(1, int(math.ceil(float(cutoff_A) * float(col_norms[1]) + 1.0e-9))),
        max(1, int(math.ceil(float(cutoff_A) * float(col_norms[2]) + 1.0e-9))),
    )


def enumerate_neighbor_shells(
    structure_or_cif: CrystalStructure | str | Path,
    center_element: str = "Al",
    *,
    anion_element: str | None = "O",
    max_distance_A: float = 4.2,
    anion_bond_cutoff_A: float = 2.25,
    max_shells: int | None = None,
    c_axis: Sequence[float] = (0.0, 0.0, 1.0),
    distance_tol_A: float = 2.0e-3,
    reduce_to_primitive: bool = False,
) -> Dict[str, Any]:
    """
    Enumerates periodic cation-cation (or site-site) neighbor shells of `center_element` up to
    `max_distance_A` (`F11`), classifying polyhedral connectivity (`face_sharing` [3 shared anions],
    `edge_sharing` [2 shared anions], `corner_sharing` [1 shared anion], or `unbridged` [0]) and
    returning both the human-readable shell table and the complete per-sublattice-site periodic
    offset table for fast `O(N_dopants)` supercell graph construction.
    """
    struct = resolve_crystal_structure(structure_or_cif, reduce_to_primitive=reduce_to_primitive)
    lat = struct.lattice_vectors_angstrom
    c_vec = np.asarray(c_axis, dtype=np.float64).reshape(3)
    c_hat = c_vec / max(1.0e-15, float(np.linalg.norm(c_vec)))

    cat_sites = [s for s in struct.sites if s.element.lower() == str(center_element).strip().lower()]
    if not cat_sites:
        raise ValueError(
            f"Element {center_element!r} not found in structure {struct.formula!r}; "
            f"elements present: {sorted({s.element for s in struct.sites})}."
        )
    n_sub = len(cat_sites)
    cat_carts = np.array([s.cart_coords_angstrom for s in cat_sites], dtype=np.float64)

    # Precompute first-coordination-sphere anions `(anion_site_idx, shift_tuple) -> cart_pos` for each cation
    anion_sites = (
        [s for s in struct.sites if s.element.lower() == str(anion_element).strip().lower()]
        if anion_element is not None
        else []
    )
    anion_carts = np.array([s.cart_coords_angstrom for s in anion_sites], dtype=np.float64) if anion_sites else np.zeros((0, 3))

    b1, b2, b3 = _lattice_search_bounds(lat, float(max_distance_A) + float(anion_bond_cutoff_A))
    shifts_grid = np.array(
        [(i1, i2, i3) for i1 in range(-b1, b1 + 1) for i2 in range(-b2, b2 + 1) for i3 in range(-b3, b3 + 1)],
        dtype=np.int64,
    )
    shift_carts = shifts_grid.astype(np.float64) @ lat  # (N_sh, 3)

    # Cation 0's local anion ligand set: map `(anion_idx, s1, s2, s3) -> cart_A`
    def _anion_ligands_of(cat_pos: np.ndarray, cell_offset: Tuple[int, int, int] = (0, 0, 0)) -> Dict[Tuple[int, int, int, int], np.ndarray]:
        if anion_carts.shape[0] == 0:
            return {}
        out_lig: Dict[Tuple[int, int, int, int], np.ndarray] = {}
        # Search anion images near `cat_pos`
        ba1, ba2, ba3 = _lattice_search_bounds(lat, float(anion_bond_cutoff_A) + 0.1)
        ox, oy, oz = cell_offset
        for di1 in range(ox - ba1, ox + ba1 + 1):
            for di2 in range(oy - ba2, oy + ba2 + 1):
                for di3 in range(oz - ba3, oz + ba3 + 1):
                    sh_c = di1 * lat[0] + di2 * lat[1] + di3 * lat[2]
                    pts = anion_carts + sh_c[None, :]
                    dists = np.linalg.norm(pts - cat_pos[None, :], axis=1)
                    for ia in np.where((dists > 1.0e-5) & (dists <= float(anion_bond_cutoff_A)))[0]:
                        out_lig[(int(ia), int(di1), int(di2), int(di3))] = pts[int(ia)]
        return out_lig

    lig0 = _anion_ligands_of(cat_carts[0], (0, 0, 0))

    # Enumerate all neighbors of all `n_sub` sublattice sites within `max_distance_A`
    bc1, bc2, bc3 = _lattice_search_bounds(lat, float(max_distance_A) + 0.05)
    c_shifts = np.array(
        [(i1, i2, i3) for i1 in range(-bc1, bc1 + 1) for i2 in range(-bc2, bc2 + 1) for i3 in range(-bc3, bc3 + 1)],
        dtype=np.int64,
    )
    c_shift_carts = c_shifts.astype(np.float64) @ lat

    # Group distances from representative site u = 0 first to define canonical shell radii
    raw_u0: List[Tuple[float, int, Tuple[int, int, int], np.ndarray]] = []
    for v_sub in range(n_sub):
        dr_all = (cat_carts[v_sub][None, :] + c_shift_carts) - cat_carts[0][None, :]
        d_all = np.linalg.norm(dr_all, axis=1)
        mask = (d_all > 1.0e-5) & (d_all <= float(max_distance_A) + float(distance_tol_A))
        for idx_s in np.where(mask)[0]:
            d_val = float(d_all[idx_s])
            if d_val <= float(max_distance_A) + 1.0e-9:
                sh_t = (int(c_shifts[idx_s, 0]), int(c_shifts[idx_s, 1]), int(c_shifts[idx_s, 2]))
                raw_u0.append((d_val, v_sub, sh_t, dr_all[idx_s]))

    raw_u0.sort(key=lambda t: t[0])
    shell_clusters: List[List[Tuple[float, int, Tuple[int, int, int], np.ndarray]]] = []
    for item in raw_u0:
        if not shell_clusters or abs(item[0] - shell_clusters[-1][0][0]) > float(distance_tol_A):
            shell_clusters.append([item])
        else:
            shell_clusters[-1].append(item)

    if max_shells is not None:
        shell_clusters = shell_clusters[: int(max_shells)]

    shells_info: List[NeighborShellInfo] = []
    shell_radii: List[float] = []
    for s_idx, grp in enumerate(shell_clusters, start=1):
        r_mean = float(np.mean([g[0] for g in grp]))
        shell_radii.append(r_mean)
        z_coord = len(grp)
        # Analyze polyhedral sharing on first bond of this shell (and verify across shell)
        _, v0, sh0, vec0 = grp[0]
        pos_partner = cat_carts[0] + vec0
        lig_partner = _anion_ligands_of(pos_partner, sh0)
        shared_keys = sorted(set(lig0.keys()) & set(lig_partner.keys()))
        n_shared = len(shared_keys)
        if n_shared >= 3:
            topo = "face_sharing"
        elif n_shared == 2:
            topo = "edge_sharing"
        elif n_shared == 1:
            topo = "corner_sharing"
        else:
            topo = "unbridged"

        bridge_angs: List[float] = []
        for sk in shared_keys:
            p_o = lig0[sk]
            u_a = cat_carts[0] - p_o
            u_b = pos_partner - p_o
            cos_mom = float(np.dot(u_a, u_b)) / max(1.0e-15, float(np.linalg.norm(u_a) * np.linalg.norm(u_b)))
            bridge_angs.append(round(math.degrees(math.acos(max(-1.0, min(1.0, cos_mom)))), 3))

        c_angs: List[float] = []
        for _, _, _, dr_v in grp:
            cos_c = abs(float(np.dot(dr_v, c_hat))) / max(1.0e-15, float(np.linalg.norm(dr_v)))
            # Acute polar angle [0, 90] deg between bond axis and c-axis
            c_angs.append(round(math.degrees(math.acos(max(-1.0, min(1.0, cos_c)))), 3))

        shells_info.append(
            NeighborShellInfo(
                shell_index=s_idx,
                distance_A=r_mean,
                coordination_number=z_coord,
                sharing_topology=topo,
                shared_anion_count=n_shared,
                bridging_angles_deg=tuple(sorted(bridge_angs)),
                c_axis_angles_deg=tuple(sorted(set(c_angs))),
                min_c_axis_angle_deg=min(c_angs),
                representative_vector_A=(float(vec0[0]), float(vec0[1]), float(vec0[2])),
            )
        )

    # Build full per-sublattice-site offset table: offsets_by_sub_and_shell[u][shell_idx] = [(v, d1, d2, d3, dr_vec), ...]
    offsets_by_sub: List[Dict[int, List[Tuple[int, int, int, int, np.ndarray]]]] = [
        {s_i: [] for s_i in range(1, len(shells_info) + 1)} for _ in range(n_sub)
    ]
    if shells_info:
        r_max_keep = shell_radii[-1] + float(distance_tol_A)
        for u_sub in range(n_sub):
            for v_sub in range(n_sub):
                dr_all = (cat_carts[v_sub][None, :] + c_shift_carts) - cat_carts[u_sub][None, :]
                d_all = np.linalg.norm(dr_all, axis=1)
                mask = (d_all > 1.0e-5) & (d_all <= r_max_keep)
                for idx_s in np.where(mask)[0]:
                    dv = float(d_all[idx_s])
                    best_sh = int(np.argmin([abs(dv - sr) for sr in shell_radii]))
                    if abs(dv - shell_radii[best_sh]) <= float(distance_tol_A):
                        offsets_by_sub[u_sub][best_sh + 1].append(
                            (
                                int(v_sub),
                                int(c_shifts[idx_s, 0]),
                                int(c_shifts[idx_s, 1]),
                                int(c_shifts[idx_s, 2]),
                                dr_all[idx_s].copy(),
                            )
                        )

    return {
        "structure": struct,
        "center_element": center_element,
        "anion_element": anion_element,
        "sublattice_sites_per_cell": n_sub,
        "sublattice_cart_coords_A": cat_carts,
        "shells": shells_info,
        "shells_table": [sh.to_dict() for sh in shells_info],
        "offsets_by_sublattice": offsets_by_sub,
    }


# ============================================================================
# 3. Substitutional Disordered Lattice & Pair/Cluster Statistics (`F11`)
# ============================================================================


def _compute_exact_isolated_pair_exponents(
    offsets_by_sub: Sequence[Mapping[int, Sequence[Tuple[int, int, int, int, np.ndarray]]]],
    max_cluster_shell: int,
) -> Dict[str, Any]:
    """
    Computes the exact exclusion-volume neighbor counts on the infinite periodic crystal graph:
      - `z_total_within_cutoff`: total neighbors of one site across shells `1 .. max_cluster_shell`,
      - `isolated_pair_exponents_by_shell[n]`: list of `|(N_{1..K}(A) U N_{1..K}(B)) \\ {A, B}|`
        for each of the `z_n` shell-`n` neighbors `B` of representative site `A = (sub=0, 0, 0, 0)`,
      enabling exact closed-form evaluation of `P_isolated_pair(n; x) = sum_B x (1 - x)^{m_excl(A, B)}`!
    """
    k_max = int(max_cluster_shell)

    def _neighbors_of(sub_u: int, c1: int, c2: int, c3: int) -> set[Tuple[int, int, int, int]]:
        out: set[Tuple[int, int, int, int]] = set()
        for s_idx in range(1, k_max + 1):
            for v_sub, d1, d2, d3, _ in offsets_by_sub[sub_u].get(s_idx, ()):
                out.add((v_sub, c1 + d1, c2 + d2, c3 + d3))
        return out

    site_a = (0, 0, 0, 0)
    nb_a = _neighbors_of(0, 0, 0, 0)
    exponents_by_shell: Dict[int, List[int]] = {}
    for s_idx in range(1, k_max + 1):
        exps: List[int] = []
        for v_sub, d1, d2, d3, _ in offsets_by_sub[0].get(s_idx, ()):
            site_b = (v_sub, d1, d2, d3)
            nb_b = _neighbors_of(v_sub, d1, d2, d3)
            excl_union = (nb_a | nb_b) - {site_a, site_b}
            exps.append(len(excl_union))
        exponents_by_shell[s_idx] = exps

    return {
        "z_total_within_cutoff": len(nb_a),
        "isolated_pair_exponents_by_shell": exponents_by_shell,
    }


def generate_substitutional_lattice(
    structure_or_cif: CrystalStructure | str | Path = "corundum",
    supercell: Tuple[int, int, int] = (12, 12, 4),
    *,
    target_element: str = "Al",
    anion_element: str | None = "O",
    dopant: str = "Cr",
    concentration: float = 0.01,
    max_shell_distance_A: float = 3.70,
    max_cluster_shell: int = 4,
    exact_dopant_count: bool = False,
    sro_alpha_1nn: float = 0.0,
    seed: int = 42,
    reduce_to_primitive: bool = False,
) -> Dict[str, Any]:
    r"""
    Generates a periodic `(L_1, L_2, L_3)` substitutional lattice at dopant fraction `x = concentration`
    (`0 < x < 1`, `F11`), classifies every occupied dopant site into isolated singles, strictly
    isolated `1nn .. max_cluster_shell` pairs, and `>= 3`-ion clusters in `O(N_dopants)` time, and
    compares against the exact analytical random-lattice binomial formulas:
      - Unconditional shell-`n` partners per dopant: `z_n x`,
      - Strictly isolated single-ion fraction: `(1 - x)^{Z_{1..K}}`,
      - Strictly isolated shell-`n` pair member fraction: `\sum_{B \in \mathrm{shell}\ n} x (1 - x)^{m_{\mathrm{excl}}(A, B)}`.

    When `sro_alpha_1nn != 0.0` (Warren-Cowley-like short-range clustering `sro_alpha_1nn > 0` or
    anti-clustering `sro_alpha_1nn < 0`), performs local Kawasaki two-site swaps biasing pair formation
    while strictly conserving total dopant count.
    """
    x = float(concentration)
    if not (0.0 < x < 1.0):
        raise ValueError(f"Substitutional concentration x must satisfy 0 < x < 1, got {x}.")
    l1, l2, l3 = (int(supercell[0]), int(supercell[1]), int(supercell[2]))
    if l1 < 1 or l2 < 1 or l3 < 1:
        raise ValueError(f"Supercell dimensions must be >= 1, got {supercell!r}.")

    sh_data = enumerate_neighbor_shells(
        structure_or_cif,
        target_element,
        anion_element=anion_element,
        max_distance_A=max_shell_distance_A,
        max_shells=max_cluster_shell,
        reduce_to_primitive=reduce_to_primitive,
    )
    struct = sh_data["structure"]
    lat = struct.lattice_vectors_angstrom
    n_sub = int(sh_data["sublattice_sites_per_cell"])
    cat_carts = sh_data["sublattice_cart_coords_A"]
    shells_info: List[NeighborShellInfo] = sh_data["shells"]
    k_eff = min(int(max_cluster_shell), len(shells_info))
    offsets_by_sub = sh_data["offsets_by_sublattice"]

    n_total_sites = l1 * l2 * l3 * n_sub
    rng = np.random.default_rng(int(seed))

    # Sample occupied global site IDs gid in [0, n_total_sites) WITHOUT allocating O(n_total_sites) arrays!
    if exact_dopant_count:
        n_dop = max(1, int(round(x * float(n_total_sites))))
    else:
        n_dop = int(rng.binomial(n_total_sites, x))

    if n_dop == 0:
        occupied_gids = np.zeros(0, dtype=np.int64)
    elif n_dop <= n_total_sites // 5:
        # Fast rejection-free hash sampling in O(n_dop) memory (handles 768,000+ sites effortlessly!)
        chosen: set[int] = set()
        while len(chosen) < n_dop:
            batch = rng.integers(0, n_total_sites, size=(n_dop - len(chosen)) * 2 + 16, dtype=np.int64)
            for g_val in batch:
                chosen.add(int(g_val))
                if len(chosen) >= n_dop:
                    break
        occupied_gids = np.array(sorted(chosen), dtype=np.int64)
    else:
        occupied_gids = np.sort(rng.choice(n_total_sites, size=n_dop, replace=False).astype(np.int64))

    def _decode_gid(gid_val: int) -> Tuple[int, int, int, int]:
        cell_lin, sub_u = divmod(int(gid_val), n_sub)
        c12, c3 = divmod(cell_lin, l3)
        c1, c2 = divmod(c12, l2)
        return c1, c2, c3, sub_u

    def _encode_gid(c1: int, c2: int, c3: int, sub_u: int) -> int:
        return (((c1 % l1) * l2 + (c2 % l2)) * l3 + (c3 % l3)) * n_sub + sub_u

    occ_set: set[int] = {int(g) for g in occupied_gids}

    # Optional correlated substitution (short-range clustering sro_alpha_1nn > 0 or repulsion < 0)
    if abs(float(sro_alpha_1nn)) > 1.0e-12 and 1 < len(occ_set) < (n_total_sites - 1) and k_eff >= 1:
        beta_sro = 2.5 * float(sro_alpha_1nn)
        occ_list = list(occ_set)
        n_swaps = min(4 * len(occ_list), 8000)

        def _local_bond_count(gid_q: int, exclude_gid: int = -1) -> int:
            c1, c2, c3, su = _decode_gid(gid_q)
            cnt = 0
            for s_i in (1, min(2, k_eff)):
                for sv, d1, d2, d3, _ in offsets_by_sub[su][s_i]:
                    nb_g = _encode_gid(c1 + d1, c2 + d2, c3 + d3, sv)
                    if nb_g != exclude_gid and nb_g in occ_set:
                        cnt += 1
            return cnt

        for _ in range(n_swaps):
            idx_pick = int(rng.integers(0, len(occ_list)))
            g_old = occ_list[idx_pick]
            g_new = int(rng.integers(0, n_total_sites))
            if g_new in occ_set:
                continue
            b_old = _local_bond_count(g_old)
            b_new = _local_bond_count(g_new, exclude_gid=g_old)
            delta_b = b_new - b_old
            if delta_b * beta_sro >= 0.0 or float(rng.random()) < math.exp(delta_b * beta_sro):
                occ_set.remove(g_old)
                occ_set.add(g_new)
                occ_list[idx_pick] = g_new
        occupied_gids = np.array(sorted(occ_set), dtype=np.int64)

    m_dop = occupied_gids.size
    gid_to_local: Dict[int, int] = {int(g): idx for idx, g in enumerate(occupied_gids)}

    # Decode Cartesian coordinates in supercell + build dopant adjacency list within shells 1..k_eff
    dopant_coords_A = np.zeros((m_dop, 3), dtype=np.float64)
    dopant_sublattice = np.zeros(m_dop, dtype=np.int64)
    adj_within_k: List[List[Tuple[int, int]]] = [[] for _ in range(m_dop)]  # [(neighbor_local_idx, shell_idx)]
    directed_shell_bonds: Dict[int, int] = {s_i: 0 for s_i in range(1, k_eff + 1)}

    for loc_i, g_val in enumerate(occupied_gids):
        c1, c2, c3, su = _decode_gid(int(g_val))
        dopant_sublattice[loc_i] = su
        dopant_coords_A[loc_i] = cat_carts[su] + c1 * lat[0] + c2 * lat[1] + c3 * lat[2]
        seen_nb: Dict[int, int] = {}
        for s_i in range(1, k_eff + 1):
            for sv, d1, d2, d3, _ in offsets_by_sub[su][s_i]:
                nb_g = _encode_gid(c1 + d1, c2 + d2, c3 + d3, sv)
                if nb_g == int(g_val):
                    continue  # guard tiny 1x1x1 self-image
                nb_loc = gid_to_local.get(nb_g)
                if nb_loc is not None:
                    directed_shell_bonds[s_i] += 1
                    if nb_loc not in seen_nb or s_i < seen_nb[nb_loc]:
                        seen_nb[nb_loc] = s_i
        adj_within_k[loc_i] = [(nb_l, s_min) for nb_l, s_min in seen_nb.items()]

    # Connected components of dopants within shells 1..k_eff -> single (size 1), isolated pair (size 2), cluster (>= 3)
    comp_id = np.full(m_dop, -1, dtype=np.int64)
    site_roles: List[str] = [""] * m_dop
    site_pair_shell = np.zeros(m_dop, dtype=np.int64)
    isolated_pair_members_by_shell: Dict[int, int] = {s_i: 0 for s_i in range(1, k_eff + 1)}
    n_single = 0
    n_cluster_3plus_sites = 0
    n_clusters_3plus = 0
    cid_counter = 0

    for start_i in range(m_dop):
        if comp_id[start_i] >= 0:
            continue
        stack = [start_i]
        comp_id[start_i] = cid_counter
        members = [start_i]
        while stack:
            u = stack.pop()
            for v, _ in adj_within_k[u]:
                if comp_id[v] < 0:
                    comp_id[v] = cid_counter
                    stack.append(v)
                    members.append(v)
        cid_counter += 1

        if len(members) == 1:
            n_single += 1
            site_roles[members[0]] = "single"
        elif len(members) == 2:
            ia, ib = members[0], members[1]
            # Shell connecting ia and ib
            sh_ab = next(s_v for nb_l, s_v in adj_within_k[ia] if nb_l == ib)
            isolated_pair_members_by_shell[sh_ab] += 2
            site_roles[ia] = f"pair_{sh_ab}nn"
            site_roles[ib] = f"pair_{sh_ab}nn"
            site_pair_shell[ia] = sh_ab
            site_pair_shell[ib] = sh_ab
        else:
            n_clusters_3plus += 1
            n_cluster_3plus_sites += len(members)
            for m_idx in members:
                site_roles[m_idx] = "cluster_3plus"

    # Exact analytical random-substitution comparison
    exact_geom = _compute_exact_isolated_pair_exponents(offsets_by_sub, k_eff)
    z_tot_k = int(exact_geom["z_total_within_cutoff"])
    p_single_exact = (1.0 - x) ** z_tot_k
    if m_dop <= 0:
        p_single_fixed = 0.0
    elif n_total_sites - 1 < z_tot_k:
        p_single_fixed = 1.0 if m_dop == 1 else 0.0
    elif n_total_sites - m_dop < z_tot_k:
        p_single_fixed = 0.0
    else:
        p_single_fixed = 1.0
        for j_hg in range(z_tot_k):
            p_single_fixed *= float(n_total_sites - m_dop - j_hg) / float(n_total_sites - 1 - j_hg)

    shell_audit: Dict[int, Dict[str, float]] = {}
    denom_dop = max(1.0, float(m_dop))
    for sh in shells_info[:k_eff]:
        s_i = sh.shell_index
        z_n = sh.coordination_number
        meas_bond_per_dop = float(directed_shell_bonds[s_i]) / denom_dop
        exact_bond_per_dop = float(z_n) * x
        # Binomial 1-sigma on bond fraction per dopant (note each undirected bond is counted twice across M dopants)
        se_bond = math.sqrt(max(1.0e-16, float(z_n) * x * (1.0 - x) * 2.0 / denom_dop))

        exps_s = exact_geom["isolated_pair_exponents_by_shell"][s_i]
        p_iso_pair_exact = float(sum(x * ((1.0 - x) ** m_ex) for m_ex in exps_s))
        meas_iso_pair_frac = float(isolated_pair_members_by_shell[s_i]) / denom_dop
        se_iso_pair = math.sqrt(max(1.0e-16, p_iso_pair_exact * (1.0 - p_iso_pair_exact) * 2.0 / denom_dop))

        shell_audit[s_i] = {
            "coordination_z_n": float(z_n),
            "distance_A": float(sh.distance_A),
            "measured_partners_per_dopant": meas_bond_per_dop,
            "analytical_zn_x": exact_bond_per_dop,
            "analytical_zn_fixed_count": (
                float(z_n) * float(max(0, m_dop - 1)) / float(max(1, n_total_sites - 1))
                if n_total_sites > 1
                else 0.0
            ),
            "partners_1sigma": se_bond,
            "measured_isolated_pair_fraction": meas_iso_pair_frac,
            "analytical_isolated_pair_fraction": p_iso_pair_exact,
            "isolated_pair_1sigma": se_iso_pair,
            "mean_exclusion_exponent": float(np.mean(exps_s)) if exps_s else 0.0,
        }

    supercell_lat = np.array([l1 * lat[0], l2 * lat[1], l3 * lat[2]], dtype=np.float64)
    return {
        "structure": struct,
        "supercell": (l1, l2, l3),
        "supercell_lattice_vectors_A": supercell_lat,
        "target_element": target_element,
        "dopant": dopant,
        "concentration_requested": x,
        "concentration_realized": float(m_dop) / float(n_total_sites),
        "n_sublattice_sites": n_total_sites,
        "n_dopants": int(m_dop),
        "seed": int(seed),
        "sro_alpha_1nn": float(sro_alpha_1nn),
        "shells": shells_info[:k_eff],
        "occupied_gids": occupied_gids,
        "dopant_coords_A": dopant_coords_A,
        "dopant_sublattice": dopant_sublattice,
        "dopant_roles": site_roles,
        "dopant_pair_shell": site_pair_shell,
        "counts": {
            "single": int(n_single),
            "isolated_pairs_by_shell": {s_i: int(isolated_pair_members_by_shell[s_i] // 2) for s_i in range(1, k_eff + 1)},
            "isolated_pair_members_by_shell": {s_i: int(isolated_pair_members_by_shell[s_i]) for s_i in range(1, k_eff + 1)},
            "cluster_3plus_sites": int(n_cluster_3plus_sites),
            "n_clusters_3plus": int(n_clusters_3plus),
        },
        "fractions": {
            "single_measured": float(n_single) / denom_dop,
            "single_analytical": p_single_exact,
            "single_analytical_fixed_count": float(p_single_fixed),
            "analytical_ensemble": "iid_bernoulli_grand_canonical",
            "single_1sigma": math.sqrt(max(1.0e-16, p_single_exact * (1.0 - p_single_exact) / denom_dop)),
            "cluster_3plus_measured": float(n_cluster_3plus_sites) / denom_dop,
        },
        "shell_pair_audit": shell_audit,
    }


# ============================================================================
# 4. Natural-Abundance Nuclear Spin Bath Generator (`F11` -> `F19` CCE)
# ============================================================================


def _isotope_element_symbol(symbol: str) -> str:
    """Extracts the chemical element symbol from an isotope key such as `'13C'` -> `'C'` or `'29Si'` -> `'Si'`."""
    i = 0
    s = str(symbol).strip()
    while i < len(s) and s[i].isdigit():
        i += 1
    return s[i:]


# Group `NUCLEAR_ISOTOPES` by element symbol once for instant natural-abundance sampling
_ISOTOPES_BY_ELEMENT: Dict[str, List[NuclearIsotope]] = {}
for _iso in NUCLEAR_ISOTOPES.values():
    _el_sym = _isotope_element_symbol(_iso.symbol)
    if _el_sym:
        _ISOTOPES_BY_ELEMENT.setdefault(_el_sym, []).append(_iso)


def generate_nuclear_spin_bath(
    structure_or_cif: CrystalStructure | str | Path = "diamond",
    *,
    center_cart_A: Sequence[float] | None = None,
    cutoff_radius_A: float = 22.0,
    min_radius_A: float = 0.25,
    exclude_positions_A: Sequence[Sequence[float]] = (),
    exclude_tol_A: float = 0.25,
    abundance_overrides: Mapping[str, float] | None = None,
    seed: int = 42,
    reduce_to_primitive: bool = False,
) -> Dict[str, Any]:
    """
    Populates crystal lattice sites within `[min_radius_A, cutoff_radius_A]` around a defect center
    `center_cart_A` with magnetic nuclear spins sampled according to natural isotopic abundances
    from `NUCLEAR_ISOTOPES` (`F11` -> `F19` CCE).

    `abundance_overrides` accepts either isotope keys (`{"13C": 0.0107}`, `{"13C": 0.0001}` for
    isotopically purified diamond) or element-level overrides (`{"C": 0.0}`).
    """
    struct = resolve_crystal_structure(structure_or_cif, reduce_to_primitive=reduce_to_primitive)
    lat = struct.lattice_vectors_angstrom
    if center_cart_A is None:
        r_center = np.asarray(struct.sites[0].cart_coords_angstrom, dtype=np.float64)
    else:
        r_center = np.asarray(center_cart_A, dtype=np.float64).reshape(3)

    excl_pts = (
        np.asarray(exclude_positions_A, dtype=np.float64).reshape(-1, 3)
        if len(exclude_positions_A) > 0
        else np.zeros((0, 3), dtype=np.float64)
    )
    overrides = {str(k).strip(): float(v) for k, v in (abundance_overrides or {}).items()}
    # Known spin-0 stable isotopes so overrides like {"12C": 0.99999} or {"28Si": 0.9999}
    # validate cleanly and renormalize the remaining isotopes of that element!
    _SPIN0_NATURAL_ISOTOPES: Dict[str, Dict[str, float]] = {
        "C": {"12C": 0.9893},
        "Si": {"28Si": 0.92223, "30Si": 0.03092},
        "O": {"16O": 0.99757, "18O": 0.00205},
        "S": {"32S": 0.9499, "34S": 0.0425},
        "Ca": {"40Ca": 0.96941, "44Ca": 0.02086},
        "Mg": {"24Mg": 0.7899, "26Mg": 0.1101},
        "Ti": {"46Ti": 0.0825, "48Ti": 0.7372, "50Ti": 0.0518},
        "Zn": {"64Zn": 0.4917, "66Zn": 0.2773, "68Zn": 0.1845},
        "Ge": {"70Ge": 0.2057, "72Ge": 0.2745, "74Ge": 0.3650, "76Ge": 0.0775},
    }
    _ALL_KNOWN_ELEMENTS = set(_ISOTOPES_BY_ELEMENT.keys()) | set(_SPIN0_NATURAL_ISOTOPES.keys())
    _SPIN0_SYM_TO_EL = {sym: el for el, d in _SPIN0_NATURAL_ISOTOPES.items() for sym in d}
    _MAG_SYM_TO_EL = {iso.symbol: el for el, lst in _ISOTOPES_BY_ELEMENT.items() for iso in lst}

    for k_ov, v_ov in overrides.items():
        if not math.isfinite(v_ov) or v_ov < 0.0 or v_ov > 1.0:
            raise ValueError(f"abundance_overrides[{k_ov!r}] = {v_ov} must lie in [0, 1].")
        if k_ov not in _ALL_KNOWN_ELEMENTS and k_ov not in _MAG_SYM_TO_EL and k_ov not in _SPIN0_SYM_TO_EL:
            raise ValueError(f"Unknown isotope or element {k_ov!r} in abundance_overrides.")

    # Build per-element categorical sampling tables [(isotope_obj, prob), ...]
    elem_tables: Dict[str, List[Tuple[NuclearIsotope, float]]] = {}
    for s in struct.sites:
        el = s.element
        if el in elem_tables:
            continue
        if el in overrides:
            target_el = float(overrides[el])
            if target_el <= 0.0:
                elem_tables[el] = []
                continue
        mag_isos = [iso for iso in _ISOTOPES_BY_ELEMENT.get(el, []) if iso.spin > 0.0]
        spin0_map = dict(_SPIN0_NATURAL_ISOTOPES.get(el, {}))
        # Natural abundances of all isotopes (magnetic + spin-0) of this element
        nat_probs: Dict[str, float] = {iso.symbol: max(0.0, float(iso.natural_abundance)) for iso in mag_isos}
        for s0_sym, s0_p in spin0_map.items():
            nat_probs[s0_sym] = s0_p
        # Account for unlisted natural spin-0 isotopes (e.g. Sn, Mo, Cd, Te, ...) so removing one
        # magnetic isotope never dumps its probability exclusively onto the remaining magnetic isotopes.
        sum_nat_listed = sum(nat_probs.values())
        if sum_nat_listed < 1.0 - 1.0e-6:
            nat_probs["__spin0_natural__"] = 1.0 - sum_nat_listed

        ov_for_el = {sym: overrides[sym] for sym in nat_probs if sym in overrides}
        if el in overrides and overrides[el] > 0.0:
            if ov_for_el and abs(sum(ov_for_el.values()) - float(overrides[el])) > 1.0e-6:
                raise ValueError(
                    f"Cannot combine element-level override {el!r} with conflicting isotope-level overrides {sorted(ov_for_el)}."
                )
            if ov_for_el:
                eff_probs = dict(ov_for_el)
            else:
                # Scale total spin-bearing abundance of element `el` to overrides[el], preserving natural
                # relative proportions among magnetic isotopes.
                target_mag = float(overrides[el])
                nat_mag_sum = sum(nat_probs.get(iso.symbol, 0.0) for iso in mag_isos)
                eff_probs = {}
                if nat_mag_sum > 0.0:
                    scale_m = target_mag / nat_mag_sum
                    for iso in mag_isos:
                        eff_probs[iso.symbol] = nat_probs[iso.symbol] * scale_m
        elif ov_for_el:
            sum_ov = sum(ov_for_el.values())
            if sum_ov > 1.0 + 1.0e-9:
                raise ValueError(
                    f"Overridden isotope abundances for element {el!r} sum to {sum_ov:.6f} > 1.0."
                )
            rem_prob = max(0.0, 1.0 - sum_ov)
            un_ov_syms = [sym for sym in nat_probs if sym not in ov_for_el]
            un_ov_nat_sum = sum(nat_probs[sym] for sym in un_ov_syms)
            eff_probs = dict(ov_for_el)
            for sym in un_ov_syms:
                eff_probs[sym] = (rem_prob * (nat_probs[sym] / un_ov_nat_sum)) if un_ov_nat_sum > 0.0 else 0.0
        else:
            eff_probs = dict(nat_probs)

        entries: List[Tuple[NuclearIsotope, float]] = []
        for iso in mag_isos:
            p_iso = max(0.0, min(1.0, float(eff_probs.get(iso.symbol, 0.0))))
            if p_iso > 0.0:
                entries.append((iso, p_iso))
        tot_p = sum(p for _, p in entries)
        if tot_p > 1.0 + 1.0e-9:
            entries = [(iso, p / tot_p) for iso, p in entries]
        elem_tables[el] = entries

    b1, b2, b3 = _lattice_search_bounds(lat, float(cutoff_radius_A) + float(np.max(np.linalg.norm(lat, axis=1))))
    # Center integer shift grid around `r_center`'s fractional cell so displaced centers remain enclosed
    center_cell = np.round(struct.cart_to_frac(r_center)).astype(np.int64)
    rng = np.random.default_rng(int(seed))

    r_cut = float(cutoff_radius_A)
    r_min = float(min_radius_A)

    # Vectorized supercell candidate-site coordinate enumeration (sub-millisecond on 1 CPU)
    g1 = np.arange(int(center_cell[0]) - b1, int(center_cell[0]) + b1 + 1, dtype=np.float64)
    g2 = np.arange(int(center_cell[1]) - b2, int(center_cell[1]) + b2 + 1, dtype=np.float64)
    g3 = np.arange(int(center_cell[2]) - b3, int(center_cell[2]) + b3 + 1, dtype=np.float64)
    c_grid = np.stack(np.meshgrid(g1, g2, g3, indexing="ij"), axis=-1).reshape(-1, 3)  # (N_cells, 3)
    cell_vecs = c_grid @ lat  # (N_cells, 3)
    n_cells = cell_vecs.shape[0]
    n_basis = len(struct.sites)
    basis_carts = np.array([s.cart_coords_angstrom for s in struct.sites], dtype=np.float64)  # (n_basis, 3)
    basis_elems = [s.element for s in struct.sites]

    all_pos = (cell_vecs[:, None, :] + basis_carts[None, :, :]).reshape(-1, 3)
    all_basis_idx = np.tile(np.arange(n_basis, dtype=np.int64), n_cells)
    rel_all = all_pos - r_center[None, :]
    dist_all = np.linalg.norm(rel_all, axis=1)
    in_shell = (dist_all >= r_min) & (dist_all <= r_cut)

    cand_pos = all_pos[in_shell]
    cand_rel = rel_all[in_shell]
    cand_basis = all_basis_idx[in_shell]
    if excl_pts.shape[0] > 0 and cand_pos.shape[0] > 0:
        min_d_excl = np.min(np.linalg.norm(cand_pos[:, None, :] - excl_pts[None, :, :], axis=2), axis=1)
        keep_ex = min_d_excl > float(exclude_tol_A)
        cand_pos = cand_pos[keep_ex]
        cand_rel = cand_rel[keep_ex]
        cand_basis = cand_basis[keep_ex]

    # Deterministically sort candidate lattice sites by (r, x, y, z) so site index 0, 1, ...
    # is shell-ordered and identical across all isotopic realizations!
    if cand_rel.shape[0] > 0:
        cand_d = np.linalg.norm(cand_rel, axis=1)
        cand_ord = np.lexsort(
            (
                np.round(cand_rel[:, 2], 8),
                np.round(cand_rel[:, 1], 8),
                np.round(cand_rel[:, 0], 8),
                np.round(cand_d, 8),
            )
        )
        cand_pos = cand_pos[cand_ord]
        cand_rel = cand_rel[cand_ord]
        cand_basis = cand_basis[cand_ord]

    n_candidate_sites = int(cand_rel.shape[0])
    u_draws = rng.random(n_candidate_sites)

    positions_list: List[np.ndarray] = []
    lattice_site_indices_list: List[int] = []
    isotopes_list: List[str] = []
    elements_list: List[str] = []
    spins_list: List[float] = []
    gammas_mhz_t: List[float] = []
    quad_barns: List[float] = []

    for idx_c in range(n_candidate_sites):
        el_c = basis_elems[int(cand_basis[idx_c])]
        tbl = elem_tables.get(el_c, [])
        if not tbl:
            continue
        u = float(u_draws[idx_c])
        acc = 0.0
        for iso_obj, p_iso in tbl:
            acc += p_iso
            if u < acc:
                positions_list.append(cand_rel[idx_c])
                lattice_site_indices_list.append(int(idx_c))
                isotopes_list.append(iso_obj.symbol)
                elements_list.append(el_c)
                spins_list.append(float(iso_obj.spin))
                gammas_mhz_t.append(float(iso_obj.gamma_MHz_per_T))
                quad_barns.append(float(iso_obj.quadrupole_barn))
                break

    # Sort deterministically by radial distance from defect center
    if positions_list:
        pos_arr = np.asarray(positions_list, dtype=np.float64)
        d_arr = np.linalg.norm(pos_arr, axis=1)
        ord_r = np.argsort(d_arr, kind="mergesort")
        pos_arr = pos_arr[ord_r]
        d_arr = d_arr[ord_r]
        site_idx_arr = np.asarray([lattice_site_indices_list[i] for i in ord_r], dtype=np.int64)
        isotopes_list = [isotopes_list[i] for i in ord_r]
        elements_list = [elements_list[i] for i in ord_r]
        spins_arr = np.asarray([spins_list[i] for i in ord_r], dtype=np.float64)
        gammas_arr = np.asarray([gammas_mhz_t[i] for i in ord_r], dtype=np.float64)
        quads_arr = np.asarray([quad_barns[i] for i in ord_r], dtype=np.float64)
    else:
        pos_arr = np.zeros((0, 3), dtype=np.float64)
        d_arr = np.zeros(0, dtype=np.float64)
        site_idx_arr = np.zeros(0, dtype=np.int64)
        spins_arr = np.zeros(0, dtype=np.float64)
        gammas_arr = np.zeros(0, dtype=np.float64)
        quads_arr = np.zeros(0, dtype=np.float64)

    return {
        "structure": struct,
        "center_cart_A": r_center,
        "cutoff_radius_A": r_cut,
        "seed": int(seed),
        "n_candidate_lattice_sites": n_candidate_sites,
        "n_nuclear_spins": int(pos_arr.shape[0]),
        "lattice_site_indices": site_idx_arr,
        "positions_rel_A": pos_arr,
        "distances_A": d_arr,
        "isotopes": isotopes_list,
        "elements": elements_list,
        "spins": spins_arr,
        "gamma_MHz_per_T": gammas_arr,
        "quadrupole_barn": quads_arr,
    }
