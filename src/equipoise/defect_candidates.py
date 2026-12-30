# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
External DFT-Linked Spin-Defect Candidate Enumeration & Provenance Ingestion (`F21`)
====================================================================================

Implements `DefectStructureBuilder` / `enumerate_defect_candidates` and external first-principles
tool bridges (`Quantum ESPRESSO pw.x` + `QE-GIPAW`, `pymatgen`/`doped` JSON specs, `PyZFS`, and
`WEST`) without reinventing defect charge-state thermodynamics or Freysoldt-Neugebauer-Van de Walle
(`FNV`) finite-size supercell corrections (§4 `F21`, §6):

1. **Crystallographic Host x Defect Enumeration (`enumerate_defect_candidates`)**:
   - Builds periodic `N_1 x N_2 x N_3` supercells from any host preset (`"diamond"`, `"4h-sic"`,
     `"hbn"`, `"silicon"`, `"corundum"`) or CIF (`parse_cif_structure` via `F11`
     `resolve_crystal_structure`) and enumerates:
     - single vacancies (`V_X`),
     - substitutional impurities (`Y_X`),
     - nearest- and next-nearest-neighbor pair complexes (`Y_X - V_Z`, divacancies `V_X - V_Z`,
       classified by shell distance, axial vs basal orientation, and point-group candidate via `F11`),
     - bond-centered split-vacancy complexes (e.g. `D_{3d}` `SiV` in diamond).

2. **Zero-Dependency External DFT Input Decks & Manifests**:
   - `export_defect_qe_inputs`: deterministic `QE 7.x pw.x` supercell SCF input (via
     `abinitio.export_qe_pw_input`, adding `tot_charge` and `tot_magnetization` when needed),
     `QE-GIPAW` `gipaw.x` (`hyperfine` + `efg`) input, and `PyZFS` / `WEST` workflow manifests.
   - `export_doped_defect_spec`: `pymatgen`/`doped`-compatible JSON defect dictionary delegating
     charged-defect chemical-potential thermodynamics and FNV electrostatic corrections to external
     packages.

3. **Mandatory-Provenance Result Ingestion (`parse_pyzfs_output`, `ingest_defect_dft_results`)**:
   - Parses `PyZFS` text / JSON zero-field splitting tensors (`ZeroFieldSplittingData` with
     `source="pyzfs"`), `QE-GIPAW` `.magres` (`parse_magres`) and hyperfine stdout
     (`parse_qe_gipaw_output`), and literature/external transition & ISC rates.
   - **Hard `F21` Provenance Guardrail**: refuses any untagged numerical parameter lacking an
     explicit non-empty `source` and `convention` (`ParameterProvenance`), and bridges ingested
     candidates directly into `F18` (`screen_defect_symmetry`), `F14`/`F20` (`OpticalCycleModel`),
     and `F19` (`CCESpec`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .abinitio import (
    CrystalSite,
    CrystalStructure,
    export_qe_pw_input,
    parse_magres,
    parse_qe_gipaw_output,
)
from .resonance import ParameterProvenance, ZeroFieldSplittingData
from .substitutional_lattice import (
    _lattice_search_bounds,
    enumerate_neighbor_shells,
    resolve_crystal_structure,
)


# ============================================================================
# 1. Defect Candidate Supercell Construction & Enumeration (`F21`)
# ============================================================================


@dataclass
class DefectCandidate:
    """
    A periodic supercell spin-defect candidate generated from `host x defect` enumeration (`F21`).
    """

    candidate_id: str
    host_name: str
    defect_kind: str  # "vacancy", "substitution", "substituent_vacancy_pair", "divacancy", "split_vacancy"
    formula_label: str  # e.g. "N_C-V_C", "V_Si-V_C(axial)", "Si_split-2V_C"
    supercell_dims: Tuple[int, int, int]
    host_unit_cell: CrystalStructure
    defect_supercell: CrystalStructure
    defect_center_cart_A: Tuple[float, float, float]
    primary_axis_cart: Tuple[float, float, float]
    pair_distance_A: float | None = None
    orientation_class: str = "isotropic_or_site"  # "axial_c", "basal_or_tilted", "cubic_111", ...
    candidate_point_group: str = "C1"
    removed_host_sites: Tuple[Dict[str, Any], ...] = ()
    added_impurity_sites: Tuple[Dict[str, Any], ...] = ()
    wyckoff_orbit_id: int = 0
    charge_state_policy: str = "equipoise_native_fnv_and_formation_energy"
    finite_size_correction_policy: str = "equipoise_native_anisotropic_efnv"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "host_name": self.host_name,
            "defect_kind": self.defect_kind,
            "formula_label": self.formula_label,
            "supercell_dims": list(self.supercell_dims),
            "num_supercell_atoms": len(self.defect_supercell.sites),
            "defect_center_cart_A": list(self.defect_center_cart_A),
            "primary_axis_cart": list(self.primary_axis_cart),
            "pair_distance_A": self.pair_distance_A,
            "orientation_class": self.orientation_class,
            "candidate_point_group": self.candidate_point_group,
            "removed_host_sites": list(self.removed_host_sites),
            "added_impurity_sites": list(self.added_impurity_sites),
            "charge_state_policy": self.charge_state_policy,
            "finite_size_correction_policy": self.finite_size_correction_policy,
        }


def _build_pristine_supercell(
    unit_cell: CrystalStructure,
    dims: Tuple[int, int, int],
) -> Tuple[CrystalStructure, List[Tuple[int, Tuple[int, int, int]]]]:
    """
    Expands `unit_cell` into an `n1 x n2 x n3` periodic `CrystalStructure`, returning
    `(supercell, origin_map)` where `origin_map[idx] = (unit_site_idx, (i1, i2, i3))`.
    """
    n1, n2, n3 = int(dims[0]), int(dims[1]), int(dims[2])
    if n1 < 1 or n2 < 1 or n3 < 1:
        raise ValueError(f"Supercell dimensions must be >= 1, got {dims}.")
    u_lat = unit_cell.lattice_vectors_angstrom
    sc_lat = np.array(
        [n1 * u_lat[0], n2 * u_lat[1], n3 * u_lat[2]],
        dtype=np.float64,
    )
    sites_out: List[CrystalSite] = []
    origin_map: List[Tuple[int, Tuple[int, int, int]]] = []
    idx = 0
    for i1 in range(n1):
        for i2 in range(n2):
            for i3 in range(n3):
                for us in unit_cell.sites:
                    f_sc = (
                        (float(us.frac_coords[0]) + i1) / float(n1),
                        (float(us.frac_coords[1]) + i2) / float(n2),
                        (float(us.frac_coords[2]) + i3) / float(n3),
                    )
                    c_sc = np.asarray(f_sc, dtype=np.float64) @ sc_lat
                    sites_out.append(
                        CrystalSite(
                            index=idx,
                            label=f"{us.element}{idx + 1}",
                            element=us.element,
                            frac_coords=f_sc,
                            cart_coords_angstrom=(float(c_sc[0]), float(c_sc[1]), float(c_sc[2])),
                            is_magnetic=us.is_magnetic,
                            spin_s=us.spin_s,
                            local_frame_so3=us.local_frame_so3.copy(),
                        )
                    )
                    origin_map.append((int(us.index), (i1, i2, i3)))
                    idx += 1
    return (
        CrystalStructure(
            lattice_vectors_angstrom=sc_lat,
            sites=sites_out,
            formula=f"{unit_cell.formula}_supercell_{n1}x{n2}x{n3}",
        ),
        origin_map,
    )


# (order, inversions, two-fold rotations, mirrors) -> point group of a pair of sites
_POINT_GROUP_BY_COUNTS: Dict[Tuple[int, int, int, int], str] = {
    (1, 0, 0, 0): "C1", (2, 1, 0, 0): "Ci", (2, 0, 1, 0): "C2", (2, 0, 0, 1): "Cs", (3, 0, 0, 0): "C3",
    (4, 1, 1, 1): "C2h", (4, 0, 1, 2): "C2v", (4, 0, 3, 0): "D2", (6, 1, 0, 0): "S6", (6, 0, 3, 0): "D3",
    (6, 0, 0, 3): "C3v", (6, 0, 0, 1): "C3h", (8, 1, 3, 3): "D2h", (12, 1, 3, 3): "D3d", (12, 0, 3, 4): "D3h",
}  # fmt: skip


def _infer_pair_orientation_and_point_group(
    host_name: str,
    bond_vec_A: np.ndarray,
    same_species_endpoints: bool,
    is_split_vacancy: bool = False,
) -> Tuple[str, str, Tuple[float, float, float]]:
    """Infers canonical orientation label, candidate site point group, and unit symmetry axis."""
    v = np.asarray(bond_vec_A, dtype=np.float64).reshape(3)
    vn = float(np.linalg.norm(v))
    if vn <= 1.0e-12:
        return "site", "C3v", (0.0, 0.0, 1.0)
    u = v / vn
    if u[2] < -1.0e-9 or (abs(u[2]) <= 1.0e-9 and u[0] < 0.0):
        u = -u
    axis_t = (float(u[0]), float(u[1]), float(u[2]))
    h_low = host_name.strip().lower()

    # Check alignment with cubic <111> vs hexagonal/trigonal c = (0, 0, 1) vs in-plane xy
    cos_c = abs(float(u[2]))
    cos_111 = max(
        abs(float(np.dot(u, np.array([s1, s2, s3], dtype=np.float64) / math.sqrt(3.0))))
        for s1 in (-1.0, 1.0)
        for s2 in (-1.0, 1.0)
        for s3 in (-1.0, 1.0)
    )
    if is_split_vacancy:
        if "diamond" in h_low or "silicon" in h_low or cos_111 > 0.995:
            return "cubic_111_inversion", "D3d", axis_t
        return "split_inversion", "C2h", axis_t

    if "diamond" in h_low or h_low in ("si", "silicon"):
        if cos_111 > 0.995:
            return "cubic_111", ("D3d" if same_species_endpoints else "C3v"), axis_t
        return "low_symmetry_chord", ("C2h" if same_species_endpoints else "Cs"), axis_t

    if "hbn" in h_low or "bn" in h_low:
        if cos_c < 0.05:
            return "in_plane_2d", "C2v", axis_t
        return "interlayer_tilted", "Cs", axis_t

    # Hexagonal / trigonal hosts (4H-SiC, corundum, wurtzite, ...)
    if cos_c > 0.995:
        return "axial_c", "C3v", (0.0, 0.0, 1.0)
    return "basal_or_tilted", "Cs", axis_t


def discover_space_group_operations(
    unit_cell: CrystalStructure,
    *,
    symprec_A: float = 1.0e-2,
) -> List[Dict[str, Any]]:
    """
    Discovers all exact crystallographic space-group operations `(W_frac, t_frac, R_cart)` of
    `unit_cell` in pure NumPy (zero `spglib` / `pymatgen` dependency):
      `f' = (f @ W_frac + t_frac) mod 1`,   `r_cart' = r_cart @ R_cart_row + t_frac @ L`.
    """
    lat = unit_cell.lattice_vectors_angstrom
    inv_lat = np.linalg.inv(lat)
    metric = lat @ lat.T
    metric_scale = max(1.0, float(np.max(np.abs(metric))))

    # Enumerate all 3x3 integer matrices W with |det W| == 1 preserving G = L L^T. A row of W is a lattice vector as long as a
    # cell vector, so its integer components are at most |a_i| |b_j| (b_j: reciprocal vector); entries beyond +-1 occur in
    # cells that are not reduced
    reach = [int(math.floor(float(np.max(np.linalg.norm(lat, axis=1))) * float(np.linalg.norm(inv_lat[:, j])) + 1.0e-6)) for j in range(3)]
    grid = np.array(np.meshgrid(*[np.arange(-m, m + 1) for m in reach], indexing="ij"), dtype=np.int64).reshape(3, -1).T
    lengths = np.einsum("ni,ij,nj->n", grid, metric, grid)
    nz_rows = grid[np.min(np.abs(lengths[:, None] - np.diag(metric)[None, :]), axis=1) <= 1.0e-3 * metric_scale]
    lattice_point_ops: List[np.ndarray] = []
    for r0 in nz_rows:
        g00 = float(r0 @ metric @ r0)
        if abs(g00 - float(metric[0, 0])) > 1.0e-3 * metric_scale:
            continue
        for r1 in nz_rows:
            if abs(float(r1 @ metric @ r1) - float(metric[1, 1])) > 1.0e-3 * metric_scale:
                continue
            if abs(float(r0 @ metric @ r1) - float(metric[0, 1])) > 1.0e-3 * metric_scale:
                continue
            for r2 in nz_rows:
                w_cand = np.stack([r0, r1, r2], axis=0).astype(np.float64)
                det_w = round(float(np.linalg.det(w_cand)))
                if abs(det_w) != 1:
                    continue
                if float(np.max(np.abs(w_cand @ metric @ w_cand.T - metric))) <= 1.0e-3 * metric_scale:
                    lattice_point_ops.append(w_cand)

    if not unit_cell.sites:
        return [
            {
                "W_frac": w,
                "t_frac": np.zeros(3, dtype=np.float64),
                "R_cart": (inv_lat @ w @ lat).T,
                "site_permutation": (),
            }
            for w in lattice_point_ops
        ]

    n_sites = len(unit_cell.sites)
    fracs = np.array([s.frac_coords for s in unit_cell.sites], dtype=np.float64) % 1.0
    elems = [s.element for s in unit_cell.sites]
    by_el: Dict[str, List[int]] = {}
    for idx_s, el in enumerate(elems):
        by_el.setdefault(el, []).append(idx_s)
    anchor_el = min(by_el.keys(), key=lambda k: len(by_el[k]))
    anchor_indices = by_el[anchor_el]
    i_ref = anchor_indices[0]
    f_ref = fracs[i_ref]

    ops_out: List[Dict[str, Any]] = []
    for w in lattice_point_ops:
        fw_all = fracs @ w
        fw_ref = f_ref @ w
        for j_cand in anchor_indices:
            t_cand = (fracs[j_cand] - fw_ref) % 1.0
            t_cand = np.where(np.abs(t_cand - 1.0) < 1.0e-9, 0.0, t_cand)
            mapped = (fw_all + t_cand[None, :]) % 1.0
            perm = [-1] * n_sites
            valid = True
            for i_s in range(n_sites):
                same_el_idx = by_el[elems[i_s]]
                df = mapped[i_s][None, :] - fracs[same_el_idx]
                df -= np.round(df)
                d_cart = np.linalg.norm(df @ lat, axis=1)
                best_loc = int(np.argmin(d_cart))
                if float(d_cart[best_loc]) > float(symprec_A):
                    valid = False
                    break
                perm[i_s] = same_el_idx[best_loc]
            if valid and len(set(perm)) == n_sites:
                # Deduplicate identical (W, t mod 1)
                dup = False
                for prev in ops_out:
                    if float(np.max(np.abs(prev["W_frac"] - w))) < 1.0e-7:
                        dt = (prev["t_frac"] - t_cand) % 1.0
                        dt -= np.round(dt)
                        if float(np.linalg.norm(dt @ lat)) <= float(symprec_A):
                            dup = True
                            break
                if not dup:
                    r_row = inv_lat @ w @ lat
                    ops_out.append(
                        {
                            "W_frac": w,
                            "t_frac": t_cand,
                            "R_cart": r_row.T,  # standard column-vector O(3): r_col' = R_cart @ r_col + t_cart
                            "R_cart_row": r_row,
                            "site_permutation": tuple(perm),
                        }
                    )
    return ops_out
def _infer_point_defect_point_group(host_name: str) -> str:
    h_low = host_name.strip().lower()
    if "diamond" in h_low or h_low in ("si", "silicon"):
        return "Td"
    if "hbn" in h_low or "bn" in h_low:
        return "D3h"
    if "sic" in h_low:
        return "C3v"
    if "corundum" in h_low or "al2o3" in h_low:
        return "C3"
    return "C1"


def _apply_supercell_modifications(
    pristine_sc: CrystalStructure,
    *,
    remove_indices: Sequence[int] = (),
    substitutions: Mapping[int, Tuple[str, bool, float]] | None = None,
    extra_sites_cart: Sequence[Tuple[str, np.ndarray, bool, float]] = (),
) -> Tuple[CrystalStructure, Tuple[Dict[str, Any], ...], Tuple[Dict[str, Any], ...]]:
    """
    Constructs a modified `CrystalStructure` by deleting `remove_indices`, replacing elements on
    `substitutions[idx] = (new_el, is_mag, spin_s)`, and appending `extra_sites_cart`.
    """
    rem_set = {int(i) for i in remove_indices}
    sub_map = dict(substitutions or {})
    sc_lat = pristine_sc.lattice_vectors_angstrom
    sc_inv = np.linalg.inv(sc_lat)

    removed_log: List[Dict[str, Any]] = []
    added_log: List[Dict[str, Any]] = []
    new_sites: List[CrystalSite] = []
    out_idx = 0

    for s in pristine_sc.sites:
        if s.index in rem_set:
            removed_log.append(
                {
                    "original_supercell_index": int(s.index),
                    "element": s.element,
                    "frac_coords": list(s.frac_coords),
                    "cart_coords_angstrom": list(s.cart_coords_angstrom),
                }
            )
            continue
        if s.index in sub_map:
            new_el, is_mag, sp_s = sub_map[s.index]
            added_log.append(
                {
                    "kind": "substitution",
                    "replaced_element": s.element,
                    "new_element": str(new_el),
                    "frac_coords": list(s.frac_coords),
                    "cart_coords_angstrom": list(s.cart_coords_angstrom),
                }
            )
            new_sites.append(
                CrystalSite(
                    index=out_idx,
                    label=f"{new_el}{out_idx + 1}",
                    element=str(new_el),
                    frac_coords=s.frac_coords,
                    cart_coords_angstrom=s.cart_coords_angstrom,
                    is_magnetic=bool(is_mag),
                    spin_s=float(sp_s),
                    local_frame_so3=s.local_frame_so3.copy(),
                )
            )
        else:
            new_sites.append(
                CrystalSite(
                    index=out_idx,
                    label=f"{s.element}{out_idx + 1}",
                    element=s.element,
                    frac_coords=s.frac_coords,
                    cart_coords_angstrom=s.cart_coords_angstrom,
                    is_magnetic=s.is_magnetic,
                    spin_s=s.spin_s,
                    local_frame_so3=s.local_frame_so3.copy(),
                )
            )
        out_idx += 1

    for el, cart_v, is_mag, sp_s in extra_sites_cart:
        cv = np.asarray(cart_v, dtype=np.float64).reshape(3)
        fv = np.mod(cv @ sc_inv, 1.0)
        cv_w = fv @ sc_lat
        added_log.append(
            {
                "kind": "interstitial_or_split_center",
                "new_element": str(el),
                "frac_coords": [float(x) for x in fv],
                "cart_coords_angstrom": [float(x) for x in cv_w],
            }
        )
        new_sites.append(
            CrystalSite(
                index=out_idx,
                label=f"{el}{out_idx + 1}",
                element=str(el),
                frac_coords=(float(fv[0]), float(fv[1]), float(fv[2])),
                cart_coords_angstrom=(float(cv_w[0]), float(cv_w[1]), float(cv_w[2])),
                is_magnetic=bool(is_mag),
                spin_s=float(sp_s),
            )
        )
        out_idx += 1

    # Summarize chemical formula cleanly
    counts: Dict[str, int] = {}
    for ns in new_sites:
        counts[ns.element] = counts.get(ns.element, 0) + 1
    formula_str = "".join(f"{el}{cnt}" for el, cnt in sorted(counts.items()))
    return (
        CrystalStructure(
            lattice_vectors_angstrom=sc_lat.copy(),
            sites=new_sites,
            formula=formula_str,
        ),
        tuple(removed_log),
        tuple(added_log),
    )


def enumerate_defect_candidates(
    host_structure_or_cif: CrystalStructure | str | Path = "diamond",
    *,
    host_name: str | None = None,
    supercell: Tuple[int, int, int] = (2, 2, 2),
    vacancies: Sequence[str] = (),
    substitutions: Mapping[str, Sequence[str]] | None = None,
    pair_complexes: Sequence[Mapping[str, Any]] = (),
    split_vacancies: Sequence[Mapping[str, Any]] = (),
    default_spin_s: float = 1.0,
) -> List[DefectCandidate]:
    """
    Enumerates periodic `host x defect` supercell candidates (`DefectStructureBuilder`, `F21`) using
    `parse_cif_structure` (`resolve_crystal_structure`) and `F11` (`enumerate_neighbor_shells`).

    Parameters
    ----------
    host_structure_or_cif:
        Built-in host name (`"diamond"`, `"4h-sic"`, `"hbn"`, `"silicon"`, `"corundum"`), `.cif`
        path, inline CIF text, or `CrystalStructure`.
    vacancies:
        Host elements on which to enumerate single-vacancy candidates (e.g. `["C"]` or `["Si", "C"]`).
    substitutions:
        Mapping `host_element -> [dopant_elements]` (e.g. `{"C": ["N", "Si"], "B": ["C"]}`).
    pair_complexes:
        List of dicts specifying substituent-vacancy or divacancy pairs, e.g.:
          - `{"host_element_1": "C", "defect_1": "N", "host_element_2": "C", "defect_2": "vacancy", "max_distance_A": 2.0}`
          - `{"host_element_1": "Si", "defect_1": "vacancy", "host_element_2": "C", "defect_2": "vacancy", "max_distance_A": 2.2}`
    split_vacancies:
        List of dicts specifying bond-centered split-vacancy complexes (`D_{3d}` `SiV`-type), e.g.:
          - `{"host_element": "C", "dopant": "Si", "max_distance_A": 1.8}`
    """
    unit_cell = resolve_crystal_structure(host_structure_or_cif)
    h_label = (
        str(host_name).strip()
        if host_name is not None
        else (str(host_structure_or_cif).strip() if isinstance(host_structure_or_cif, str) and "\n" not in host_structure_or_cif else (unit_cell.formula or "custom_host"))
    )
    sc_dims = (int(supercell[0]), int(supercell[1]), int(supercell[2]))
    pristine_sc, origin_map = _build_pristine_supercell(unit_cell, sc_dims)
    sc_lat = pristine_sc.lattice_vectors_angstrom
    sc_inv = np.linalg.inv(sc_lat)

    # Central cell index (n1//2, n2//2, n3//2) keeps the defect well inside the supercell box
    c_cell = (sc_dims[0] // 2, sc_dims[1] // 2, sc_dims[2] // 2)
    sc_index_by_u_cell: Dict[Tuple[int, Tuple[int, int, int]], int] = {
        (u_idx, cell_t): sc_i for sc_i, (u_idx, cell_t) in enumerate(origin_map)
    }

    # Exact Wyckoff site orbits under crystal space-group operations (resolving e.g. h vs k sites in 4H-SiC!)
    sg_ops = discover_space_group_operations(unit_cell)
    site_orbit_id: Dict[int, int] = {}
    rep_unit_sites_by_el: Dict[str, List[CrystalSite]] = {}
    next_orb = 0
    for us in unit_cell.sites:
        if us.index in site_orbit_id:
            continue
        orb_members = {int(op["site_permutation"][us.index]) for op in sg_ops} if sg_ops else {us.index}
        for m_idx in orb_members:
            site_orbit_id[m_idx] = next_orb
        rep_unit_sites_by_el.setdefault(us.element, []).append(us)
        next_orb += 1

    candidates: List[DefectCandidate] = []
    pt_pg = _infer_point_defect_point_group(h_label)

    # 1. Single vacancies V_X
    for el_vac in vacancies:
        matches = [k for k in rep_unit_sites_by_el if k.lower() == str(el_vac).strip().lower()]
        if not matches:
            raise ValueError(f"Vacancy target element {el_vac!r} not found in host {h_label!r}.")
        el_canon = matches[0]
        reps = rep_unit_sites_by_el[el_canon]
        for r_i, us in enumerate(reps):
            sc_idx = sc_index_by_u_cell[(us.index, c_cell)]
            sc_site = pristine_sc.sites[sc_idx]
            mod_sc, rem_log, add_log = _apply_supercell_modifications(
                pristine_sc, remove_indices=[sc_idx]
            )
            sfx = f"_site{r_i + 1}" if len(reps) > 1 else ""
            cid = f"{h_label}__V_{el_canon}{sfx}"
            candidates.append(
                DefectCandidate(
                    candidate_id=cid,
                    host_name=h_label,
                    defect_kind="vacancy",
                    formula_label=f"V_{el_canon}{sfx}",
                    supercell_dims=sc_dims,
                    host_unit_cell=unit_cell,
                    defect_supercell=mod_sc,
                    defect_center_cart_A=sc_site.cart_coords_angstrom,
                    primary_axis_cart=(0.0, 0.0, 1.0),
                    pair_distance_A=None,
                    orientation_class="point_site",
                    candidate_point_group=pt_pg,
                    removed_host_sites=rem_log,
                    added_impurity_sites=add_log,
                )
            )

    # 2. Single substitutions Y_X
    for host_el, dopants in (substitutions or {}).items():
        matches = [k for k in rep_unit_sites_by_el if k.lower() == str(host_el).strip().lower()]
        if not matches:
            raise ValueError(f"Substitution target element {host_el!r} not found in host {h_label!r}.")
        el_canon = matches[0]
        reps = rep_unit_sites_by_el[el_canon]
        for dop in dopants:
            dop_s = str(dop).strip()
            for r_i, us in enumerate(reps):
                sc_idx = sc_index_by_u_cell[(us.index, c_cell)]
                sc_site = pristine_sc.sites[sc_idx]
                mod_sc, rem_log, add_log = _apply_supercell_modifications(
                    pristine_sc,
                    substitutions={sc_idx: (dop_s, True, float(default_spin_s))},
                )
                sfx = f"_site{r_i + 1}" if len(reps) > 1 else ""
                cid = f"{h_label}__{dop_s}_{el_canon}{sfx}"
                candidates.append(
                    DefectCandidate(
                        candidate_id=cid,
                        host_name=h_label,
                        defect_kind="substitution",
                        formula_label=f"{dop_s}_{el_canon}{sfx}",
                        supercell_dims=sc_dims,
                        host_unit_cell=unit_cell,
                        defect_supercell=mod_sc,
                        defect_center_cart_A=sc_site.cart_coords_angstrom,
                        primary_axis_cart=(0.0, 0.0, 1.0),
                        pair_distance_A=None,
                        orientation_class="point_site",
                        candidate_point_group=pt_pg,
                        removed_host_sites=rem_log,
                        added_impurity_sites=add_log,
                    )
                )

    def _pair_point_group(idx1: int, idx2: int, dr: np.ndarray, identical_ends: bool) -> str:
        """Point group of a pair of sites from the space-group operations that map the pair onto itself."""
        u1, u2 = origin_map[idx1][0], origin_map[idx2][0]
        found: Dict[Tuple[float, ...], Tuple[int, int]] = {}
        for op in sg_ops:
            perm, r = op["site_permutation"], np.asarray(op["R_cart_row"], dtype=np.float64)
            keep = perm[u1] == u1 and perm[u2] == u2 and float(np.linalg.norm(dr @ r - dr)) <= 2.0e-2
            swap = identical_ends and perm[u1] == u2 and perm[u2] == u1 and float(np.linalg.norm(dr @ r + dr)) <= 2.0e-2
            if keep or swap:
                found[tuple(np.round(r, 3).reshape(-1) + 0.0)] = (round(float(np.linalg.det(r))), round(float(np.trace(r))))
        kinds = list(found.values())
        key = (len(kinds), kinds.count((-1, -3)), kinds.count((1, -1)), kinds.count((-1, 1)))
        return _POINT_GROUP_BY_COUNTS[key]

    # Helper to find periodic minimum-image neighbors in `pristine_sc` from a reference site
    def _supercell_neighbor_pairs(
        el1: str, el2: str, max_dist_A: float, identical_ends: bool = True
    ) -> List[Tuple[int, int, float, np.ndarray, str]]:
        """
        Finds distinct `(sc_idx_1, sc_idx_2, dist_A, dr_A, orient_cls)` pairs anchored in `c_cell`,
        using `F11` `enumerate_neighbor_shells` when `el1 == el2` to verify crystallographic shell radii,
        and deduplicating by `(site1_rep, round(dist_A, 3), orient_cls)`.
        """
        m1_list = [k for k in rep_unit_sites_by_el if k.lower() == el1.strip().lower()]
        if not m1_list:
            raise ValueError(f"Element {el1!r} not found in host {h_label!r}.")
        el1_c = m1_list[0]
        if el1.strip().lower() == el2.strip().lower():
            # Explicitly invoke F11 neighbor shell enumeration to validate shell distances
            _ = enumerate_neighbor_shells(
                unit_cell, center_element=el1_c, anion_element=None, max_distance_A=float(max_dist_A) + 0.1
            )

        out_pairs: List[Tuple[int, int, float, np.ndarray, str]] = []
        seen_bond_orbits: List[Tuple[int, int, np.ndarray]] = []  # (u1_unit, u2_unit, dr_cart)
        for us1 in rep_unit_sites_by_el[el1_c]:
            idx1 = sc_index_by_u_cell[(us1.index, c_cell)]
            p1 = np.asarray(pristine_sc.sites[idx1].cart_coords_angstrom, dtype=np.float64)
            for s2 in pristine_sc.sites:
                if s2.index == idx1 or s2.element.lower() != el2.strip().lower():
                    continue
                df = (np.asarray(s2.cart_coords_angstrom, dtype=np.float64) - p1) @ sc_inv
                df -= np.round(df)
                dr = df @ sc_lat
                dist = float(np.linalg.norm(dr))
                if 0.2 < dist <= float(max_dist_A) + 1.0e-4:
                    u1_id = origin_map[idx1][0]
                    u2_id = origin_map[int(s2.index)][0]
                    # Swapping the ends is a symmetry only if both carry the same defect: N on h with a vacancy on k
                    # differs from N on k with a vacancy on h
                    same_el_pair = identical_ends and el1_c.lower() == s2.element.lower()
                    # Check exact space-group orbit equivalence against already accepted bonds!
                    is_equiv = False
                    for prev_u1, prev_u2, prev_dr in seen_bond_orbits:
                        for op in sg_ops:
                            perm = op["site_permutation"]
                            dr_rot = dr @ op["R_cart_row"]
                            if perm[u1_id] == prev_u1 and perm[u2_id] == prev_u2:
                                if float(np.linalg.norm(dr_rot - prev_dr)) <= 2.0e-2:
                                    is_equiv = True
                                    break
                            if same_el_pair and perm[u2_id] == prev_u1 and perm[u1_id] == prev_u2:
                                if float(np.linalg.norm(-dr_rot - prev_dr)) <= 2.0e-2:
                                    is_equiv = True
                                    break
                        if is_equiv:
                            break
                    if not is_equiv:
                        seen_bond_orbits.append((u1_id, u2_id, dr.copy()))
                        orient_cls, _, _ = _infer_pair_orientation_and_point_group(
                            h_label, dr, same_species_endpoints=same_el_pair
                        )
                        out_pairs.append((idx1, int(s2.index), dist, dr, orient_cls))
        out_pairs.sort(key=lambda x: (round(x[2], 4), x[4]))
        return out_pairs

    # 3. Pair complexes (substituent-vacancy such as NV in diamond / C_B-V_N in hBN, or divacancies V_Si-V_C in 4H-SiC)
    for pc in pair_complexes:
        el1 = str(pc.get("host_element_1", pc.get("site1_element", "C")))
        def1 = str(pc.get("defect_1", "N")).strip()
        el2 = str(pc.get("host_element_2", pc.get("site2_element", el1)))
        def2 = str(pc.get("defect_2", "vacancy")).strip()
        max_d = float(pc.get("max_distance_A", 2.6))

        pairs = _supercell_neighbor_pairs(el1, el2, max_d, identical_ends=def1.lower() == def2.lower())
        for p_ord, (idx1, idx2, dist, dr, _) in enumerate(pairs):
            is_v1 = def1.lower() in ("v", "vac", "vacancy")
            is_v2 = def2.lower() in ("v", "vac", "vacancy")
            rem_list: List[int] = []
            sub_dict: Dict[int, Tuple[str, bool, float]] = {}
            if is_v1:
                rem_list.append(idx1)
                lbl1 = f"V_{pristine_sc.sites[idx1].element}"
            else:
                sub_dict[idx1] = (def1, True, float(default_spin_s))
                lbl1 = f"{def1}_{pristine_sc.sites[idx1].element}"
            if is_v2:
                rem_list.append(idx2)
                lbl2 = f"V_{pristine_sc.sites[idx2].element}"
            else:
                sub_dict[idx2] = (def2, not is_v1 and False or True, float(default_spin_s))
                lbl2 = f"{def2}_{pristine_sc.sites[idx2].element}"

            same_end = lbl1 == lbl2
            orient_cls, pg_cand, ax_t = _infer_pair_orientation_and_point_group(
                h_label, dr, same_species_endpoints=same_end
            )
            pg_cand = _pair_point_group(idx1, idx2, dr, same_end)
            mod_sc, rem_log, add_log = _apply_supercell_modifications(
                pristine_sc, remove_indices=rem_list, substitutions=sub_dict
            )
            p1_c = np.asarray(pristine_sc.sites[idx1].cart_coords_angstrom, dtype=np.float64)
            center_c = p1_c + 0.5 * dr
            kind_str = "divacancy" if (is_v1 and is_v2) else (
                "substituent_vacancy_pair" if (is_v1 or is_v2) else "substitutional_dimer"
            )
            sfx = f"_{orient_cls}_{p_ord + 1}" if len(pairs) > 1 else f"_{orient_cls}"
            cid = f"{h_label}__{lbl1}-{lbl2}{sfx}"
            candidates.append(
                DefectCandidate(
                    candidate_id=cid,
                    host_name=h_label,
                    defect_kind=kind_str,
                    formula_label=f"{lbl1}-{lbl2}({orient_cls})",
                    supercell_dims=sc_dims,
                    host_unit_cell=unit_cell,
                    defect_supercell=mod_sc,
                    defect_center_cart_A=(float(center_c[0]), float(center_c[1]), float(center_c[2])),
                    primary_axis_cart=ax_t,
                    pair_distance_A=dist,
                    orientation_class=orient_cls,
                    candidate_point_group=pg_cand,
                    removed_host_sites=rem_log,
                    added_impurity_sites=add_log,
                )
            )

    # 4. Split-vacancy complexes (e.g. D3d SiV / GeV / SnV in diamond: two adjacent vacancies + bond-center dopant)
    for sv in split_vacancies:
        el_h = str(sv.get("host_element", "C"))
        dop = str(sv.get("dopant", "Si")).strip()
        max_d = float(sv.get("max_distance_A", 2.0))
        pairs = _supercell_neighbor_pairs(el_h, el_h, max_d)
        for p_ord, (idx1, idx2, dist, dr, _) in enumerate(pairs):
            p1_c = np.asarray(pristine_sc.sites[idx1].cart_coords_angstrom, dtype=np.float64)
            mid_c = p1_c + 0.5 * dr
            orient_cls, pg_cand, ax_t = _infer_pair_orientation_and_point_group(
                h_label, dr, same_species_endpoints=True, is_split_vacancy=True
            )
            mod_sc, rem_log, add_log = _apply_supercell_modifications(
                pristine_sc,
                remove_indices=[idx1, idx2],
                extra_sites_cart=[(dop, mid_c, True, 0.5)],
            )
            el_c = pristine_sc.sites[idx1].element
            sfx = f"_{p_ord + 1}" if len(pairs) > 1 else ""
            cid = f"{h_label}__{dop}_split_2V_{el_c}{sfx}"
            candidates.append(
                DefectCandidate(
                    candidate_id=cid,
                    host_name=h_label,
                    defect_kind="split_vacancy",
                    formula_label=f"{dop}_split-2V_{el_c}",
                    supercell_dims=sc_dims,
                    host_unit_cell=unit_cell,
                    defect_supercell=mod_sc,
                    defect_center_cart_A=(float(mid_c[0]), float(mid_c[1]), float(mid_c[2])),
                    primary_axis_cart=ax_t,
                    pair_distance_A=dist,
                    orientation_class=orient_cls,
                    candidate_point_group=pg_cand,
                    removed_host_sites=rem_log,
                    added_impurity_sites=add_log,
                )
            )

    return candidates


class DefectStructureBuilder:
    """
    Object-oriented builder wrapper around `enumerate_defect_candidates` and external DFT exporters
    (`F21`, corresponding to external `DefectStructureBuilder` proposals).
    """

    def __init__(
        self,
        host_structure_or_cif: CrystalStructure | str | Path = "diamond",
        *,
        host_name: str | None = None,
        supercell: Tuple[int, int, int] = (2, 2, 2),
    ) -> None:
        self.host_structure_or_cif = host_structure_or_cif
        self.host_name = host_name
        self.supercell = (int(supercell[0]), int(supercell[1]), int(supercell[2]))

    def enumerate(
        self,
        *,
        vacancies: Sequence[str] = (),
        substitutions: Mapping[str, Sequence[str]] | None = None,
        pair_complexes: Sequence[Mapping[str, Any]] = (),
        split_vacancies: Sequence[Mapping[str, Any]] = (),
        default_spin_s: float = 1.0,
    ) -> List[DefectCandidate]:
        return enumerate_defect_candidates(
            self.host_structure_or_cif,
            host_name=self.host_name,
            supercell=self.supercell,
            vacancies=vacancies,
            substitutions=substitutions,
            pair_complexes=pair_complexes,
            split_vacancies=split_vacancies,
            default_spin_s=default_spin_s,
        )


# ============================================================================
# 2. External Code Input Exporters (`QE pw.x`, `QE-GIPAW`, `PyZFS`, `WEST`, `doped`)
# ============================================================================


def export_defect_qe_inputs(
    candidate: DefectCandidate,
    *,
    charge_state: int = 0,
    spin_multiplicity: int = 3,
    ecutwfc_ry: float = 65.0,
    ecutrho_ry: float = 520.0,
    kgrid: Tuple[int, int, int] = (1, 1, 1),
    pseudopotentials: Mapping[str, str] | None = None,
    prefix: str | None = None,
    pseudo_dir: str = "./pseudo",
    outdir: str = "./tmp",
) -> Dict[str, Any]:
    """
    Generates deterministic external first-principles input decks (`QE pw.x`, `QE-GIPAW gipaw.x`,
    `PyZFS`, and `WEST`) for `candidate` without requiring any external binary or Python package (`F21`).

    Note on scope (§4 `F21`, §6):
      `tot_charge` sets the nominal supercell electron count for external DFT; thermodynamic
      charge-transition levels `epsilon(q1/q2)` and Freysoldt-Neugebauer-Van de Walle (`FNV`)
      finite-size electrostatic corrections are intentionally delegated to `doped` / `pymatgen` /
      external post-processing.
    """
    if int(spin_multiplicity) < 1:
        raise ValueError(f"spin_multiplicity must be >= 1, got {spin_multiplicity}.")
    pref = prefix or re.sub(r"[^A-Za-z0-9_]+", "_", candidate.candidate_id)
    n_unpaired = int(spin_multiplicity) - 1

    # Seed magnetization on impurity site if present, otherwise on the first site near the defect center
    mag_map: Dict[int | str, float] = {}
    if n_unpaired > 0:
        mag_sites = candidate.defect_supercell.magnetic_site_indices
        if mag_sites:
            mag_map[mag_sites[0]] = 0.5
        elif candidate.defect_supercell.sites:
            c_arr = np.asarray(candidate.defect_center_cart_A, dtype=np.float64)
            nearest = min(
                candidate.defect_supercell.sites,
                key=lambda s: float(np.linalg.norm(np.asarray(s.cart_coords_angstrom) - c_arr)),
            )
            mag_map[nearest.index] = 0.4

    # Remember QE-GIPAW two_fermi_energies safeguard: keep unconstrained starting_magnetization under smearing
    # for gipaw.x runs, or use occupations='fixed' with tot_magnetization for insulating PyZFS/WEST wavefunctions!
    pw_scf_txt = export_qe_pw_input(
        candidate.defect_supercell,
        prefix=pref,
        pseudo_dir=pseudo_dir,
        outdir=outdir,
        pseudopotentials=pseudopotentials,
        ecutwfc_ry=ecutwfc_ry,
        ecutrho_ry=ecutrho_ry,
        kgrid=kgrid,
        occupations="fixed" if n_unpaired >= 0 and kgrid == (1, 1, 1) else "smearing",
        site_starting_magnetization=mag_map if mag_map else None,
    )

    # Inject tot_charge (and tot_magnetization when occupations='fixed') into &SYSTEM namelist cleanly
    sys_extras: List[str] = []
    if int(charge_state) != 0:
        sys_extras.append(f"  tot_charge = {float(charge_state):.1f},")
    if n_unpaired > 0 and "occupations = 'fixed'" in pw_scf_txt:
        sys_extras.append(f"  tot_magnetization = {float(n_unpaired):.1f},")
    if sys_extras:
        extra_block = "\n".join(sys_extras)
        pw_scf_txt = pw_scf_txt.replace("&SYSTEM\n", f"&SYSTEM\n{extra_block}\n", 1)

    gipaw_hyperfine_txt = (
        "&INPUTGIPAW\n"
        "  job = 'hyperfine',\n"
        f"  prefix = '{pref}',\n"
        f"  tmp_dir = '{outdir}',\n"
        "  verbosity = 'high',\n"
        "  hfi_output_unit = 'MHz',\n"
        "/\n"
    )
    gipaw_efg_txt = (
        "&INPUTGIPAW\n"
        "  job = 'efg',\n"
        f"  prefix = '{pref}',\n"
        f"  tmp_dir = '{outdir}',\n"
        "  verbosity = 'high',\n"
        f"  file_efg = '{pref}.efg.magres',\n"
        "/\n"
    )
    pyzfs_cmd = f"pyzfs --wfcfmt qexml --path {outdir}/{pref}.save > {pref}.pyzfs.out"
    west_manifest = {
        "west_version_target": ">=5.0",
        "qe_prefix": pref,
        "outdir": outdir,
        "wstat_control": {"wstat_calculation": "S", "n_pdep_eigen": 50},
        "wbse_tddft_note": "Use wbse_init + wbse for spin-conserving / spin-flip excited-state manifolds.",
    }

    return {
        "candidate_id": candidate.candidate_id,
        "charge_state": int(charge_state),
        "spin_multiplicity": int(spin_multiplicity),
        "qe_pw_input": pw_scf_txt,
        "qe_gipaw_hyperfine_input": gipaw_hyperfine_txt,
        "qe_gipaw_efg_input": gipaw_efg_txt,
        "pyzfs_command": pyzfs_cmd,
        "west_manifest": west_manifest,
        "delegated_scope_notice": (
            "Defect formation-energy thermodynamics and finite-size FNV image-charge corrections "
            "are delegated to external packages (e.g. doped / pymatgen-analysis-defects)."
        ),
    }


def export_doped_defect_spec(
    candidate: DefectCandidate,
    *,
    charge_states: Sequence[int] = (-1, 0, 1),
) -> Dict[str, Any]:
    """
    Exports a pure-JSON specification compatible with external `pymatgen` / `doped` defect
    workflows (no `pymatgen` runtime dependency required).
    """
    uc = candidate.host_unit_cell
    sc = candidate.defect_supercell
    return {
        "schema": "equipoise.f21.external_defect_spec.v1",
        "candidate_id": candidate.candidate_id,
        "host_name": candidate.host_name,
        "defect_kind": candidate.defect_kind,
        "formula_label": candidate.formula_label,
        "candidate_point_group": candidate.candidate_point_group,
        "requested_charge_states": [int(q) for q in charge_states],
        "finite_size_correction": "external_FNV_eFNV",
        "host_unit_cell": {
            "lattice_vectors_angstrom": uc.lattice_vectors_angstrom.tolist(),
            "sites": [
                {"element": s.element, "frac_coords": list(s.frac_coords)}
                for s in uc.sites
            ],
        },
        "defect_supercell": {
            "supercell_dims": list(candidate.supercell_dims),
            "lattice_vectors_angstrom": sc.lattice_vectors_angstrom.tolist(),
            "sites": [
                {"element": s.element, "frac_coords": list(s.frac_coords)}
                for s in sc.sites
            ],
        },
        "defect_center_cart_A": list(candidate.defect_center_cart_A),
        "removed_host_sites": list(candidate.removed_host_sites),
        "added_impurity_sites": list(candidate.added_impurity_sites),
    }


# ============================================================================
# 3. External DFT Output Parsers & Mandatory-Provenance Ingestion (`F21`)
# ============================================================================


_ZFS_UNIT_MHZ: Dict[str, float] = {"mhz": 1.0, "ghz": 1.0e3, "cm^-1": 29979.2458, "cm-1": 29979.2458}


def parse_pyzfs_output(
    text_or_data: str | Path | Mapping[str, Any],
    *,
    spin: float = 1.0,
    source: str = "pyzfs",
    reference: str | None = None,
) -> ZeroFieldSplittingData:
    """
    Parses a `PyZFS` stdout log or JSON/dict summary into a `ZeroFieldSplittingData` object
    carrying mandatory `ParameterProvenance` (`source='pyzfs'`, explicit `H_ZFS = S . D . S`
    traceless tensor convention).
    """
    if not str(source).strip():
        raise ValueError("F21 provenance guardrail: parse_pyzfs_output requires a non-empty 'source' tag.")

    if isinstance(text_or_data, Mapping):
        unit = str(text_or_data.get("unit", "MHz"))
        ref = reference if reference is not None else text_or_data.get("reference")
        src = str(text_or_data.get("source", source)).strip()
        if not src:
            raise ValueError("F21 provenance guardrail: empty 'source' in PyZFS mapping.")
        if "D_tensor" in text_or_data or "D_tensor_MHz" in text_or_data:
            mat = text_or_data.get("D_tensor", text_or_data.get("D_tensor_MHz"))
            u_use = "MHz" if "D_tensor_MHz" in text_or_data and "D_tensor" not in text_or_data else unit
            return ZeroFieldSplittingData.from_tensor(
                mat, unit=u_use, spin=spin, source=src, reference=ref
            )
        if "D" in text_or_data or "D_MHz" in text_or_data or "D_GHz" in text_or_data:
            if "D_GHz" in text_or_data:
                e_ghz = text_or_data.get("E_GHz", 1.0e-3 * float(text_or_data.get("E_MHz", 0.0)))
                d_val, e_val, u_use = float(text_or_data["D_GHz"]), float(e_ghz), "GHz"
            elif "D_MHz" in text_or_data:
                e_mhz = text_or_data.get("E_MHz", 1.0e3 * float(text_or_data.get("E_GHz", 0.0)))
                d_val, e_val, u_use = float(text_or_data["D_MHz"]), float(e_mhz), "MHz"
            else:
                d_val, e_val, u_use = float(text_or_data["D"]), float(text_or_data.get("E", 0.0)), unit
            return ZeroFieldSplittingData.from_D_E(
                d_val, e_val, unit=u_use, spin=spin, source=src, reference=ref
            )
        raise ValueError("PyZFS mapping must contain 'D_tensor' / 'D_tensor_MHz' or 'D' / 'D_MHz' / 'D_GHz'.")

    if isinstance(text_or_data, Path):
        txt = text_or_data.read_text(encoding="utf-8")
    else:
        s_in = str(text_or_data)
        p_maybe = Path(s_in)
        if "\n" not in s_in and len(s_in) < 260 and p_maybe.exists():
            txt = p_maybe.read_text(encoding="utf-8")
        else:
            txt = s_in

    s_strip = txt.strip()
    if s_strip.startswith("{"):
        return parse_pyzfs_output(json.loads(s_strip), spin=spin, source=source, reference=reference)

    # 1. Try extracting a 3x3 D tensor block (e.g. "D tensor (MHz):" or "D_ab (MHz)" followed by 3 rows of 3 floats)
    m_hdr = re.search(
        r"D\s*[-_]?\s*tensor[^\n]*?\((MHz|GHz|cm\^-1|cm-1)\)\s*:?\s*\n"
        r"([^\n]+\n[^\n]+\n[^\n]+)",
        txt,
        flags=re.IGNORECASE,
    )
    if m_hdr:
        unit_str = m_hdr.group(1)
        if unit_str.lower() == "cm-1":
            unit_str = "cm^-1"
        rows_raw = m_hdr.group(2).strip().splitlines()
        mat_rows: List[List[float]] = []
        for rln in rows_raw[:3]:
            nums = re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eEdD][-+]?\d+)?", rln)
            if len(nums) >= 3:
                mat_rows.append([float(x.replace("D", "e").replace("d", "e")) for x in nums[-3:]])
        if len(mat_rows) == 3:
            return ZeroFieldSplittingData.from_tensor(
                mat_rows, unit=unit_str, spin=spin, source=source, reference=reference
            )

    # 2. Fallback: scalar D and E lines in PyZFS stdout (e.g. "D = 2915.4 MHz", "E = 0.0 MHz")
    m_d = re.search(
        r"\bD\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eEdD][-+]?\d+)?)\s*(MHz|GHz|cm\^-1|cm-1)\b",
        txt,
        flags=re.IGNORECASE,
    )
    if m_d:
        d_v = float(m_d.group(1).replace("D", "e").replace("d", "e"))
        u_d = m_d.group(2)
        if u_d.lower() == "cm-1":
            u_d = "cm^-1"
        m_e = re.search(
            r"\bE\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eEdD][-+]?\d+)?)\s*(MHz|GHz|cm\^-1|cm-1)?\b",
            txt,
            flags=re.IGNORECASE,
        )
        e_v = float(m_e.group(1).replace("D", "e").replace("d", "e")) if m_e else 0.0
        if m_e and m_e.group(2):
            e_v *= _ZFS_UNIT_MHZ[m_e.group(2).lower()] / _ZFS_UNIT_MHZ[u_d.lower()]
        return ZeroFieldSplittingData.from_D_E(
            d_v, e_v, unit=u_d, spin=spin, source=source, reference=reference
        )

    raise ValueError("Could not locate a 3x3 D tensor or 'D = <value> <unit>' in PyZFS output.")


@dataclass(frozen=True)
class TaggedParameter:
    """
    A numerical or structured parameter carrying mandatory `ParameterProvenance` (`F21`, §3.2).
    """

    value: Any
    provenance: ParameterProvenance

    @classmethod
    def coerce(
        cls,
        raw: Any,
        *,
        param_name: str,
        default_convention: str,
        default_unit: str | None = None,
    ) -> "TaggedParameter":
        """
        Validates that `raw` carries explicit `source` (and `convention`), raising `ValueError`
        if an untagged bare value or a dict without `'source'` is supplied (`F21` gate).
        """
        if isinstance(raw, TaggedParameter):
            return raw
        if isinstance(raw, Mapping):
            if "source" not in raw or raw["source"] is None or not str(raw["source"]).strip():
                raise ValueError(
                    f"F21 provenance guardrail: parameter {param_name!r} is missing a non-empty 'source' tag."
                )
            if "value" not in raw:
                raise ValueError(
                    f"F21 provenance guardrail: parameter mapping for {param_name!r} must include 'value' and 'source'."
                )
            conv = str(raw.get("convention", default_convention)).strip()
            if not conv:
                raise ValueError(
                    f"F21 provenance guardrail: parameter {param_name!r} has an empty 'convention' tag."
                )
            prov = ParameterProvenance(
                source=str(raw["source"]).strip(),
                convention=conv,
                reference=str(raw["reference"]) if raw.get("reference") is not None else None,
                unit=str(raw.get("unit", default_unit)) if raw.get("unit", default_unit) is not None else None,
                notes=str(raw["notes"]) if raw.get("notes") is not None else None,
            )
            return cls(value=raw["value"], provenance=prov)
        raise ValueError(
            f"F21 provenance guardrail: untagged raw value {raw!r} passed for {param_name!r}; "
            "wrap external DFT / literature / assumed parameters as TaggedParameter or "
            "{'value': ..., 'source': '...', 'convention': '...', 'reference': '...'}."
        )

    def to_dict(self) -> Dict[str, Any]:
        val_out = self.value.tolist() if isinstance(self.value, np.ndarray) else self.value
        return {
            "value": val_out,
            "provenance": self.provenance.to_dict(),
        }


@dataclass
class IngestedDefectPackage:
    """
    Provenance-audited spin-defect parameter bundle (`F21`) bridging external DFT outputs
    (`PyZFS`, `QE-GIPAW`, `.magres`, `WEST`, literature priors) into `F18`, `F14`/`F20`, `F19`, and `F22`.
    """

    candidate: DefectCandidate
    charge_state: int
    ground_spin: float
    ground_zfs: ZeroFieldSplittingData | None
    excited_zfs: ZeroFieldSplittingData | None
    g_iso: TaggedParameter | None
    zpl_eV: TaggedParameter | None
    hyperfine_data: Dict[str, Any] | None
    magres_data: Dict[str, Any] | None
    extra_parameters: Dict[str, TaggedParameter] = field(default_factory=dict)
    provenance_ledger: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def assert_complete_provenance(self) -> None:
        """Verifies that every ingested entry in `provenance_ledger` has non-empty `source` and `convention`."""
        if not self.provenance_ledger:
            raise ValueError("F21 provenance guardrail: IngestedDefectPackage contains zero provenance entries.")
        for key, pdict in self.provenance_ledger.items():
            if not str(pdict.get("source", "")).strip() or not str(pdict.get("convention", "")).strip():
                raise ValueError(f"F21 provenance guardrail: incomplete provenance on {key!r}: {pdict!r}")

    def to_symmetry_screening_result(
        self,
        *,
        electronic_states: Sequence[str | Mapping[str, Any]],
        point_group: str | None = None,
        phonon_irreps: Sequence[str] | None = None,
    ) -> Dict[str, Any]:
        """Runs `F18` point-group / double-group selection-rule screening on this candidate."""
        from .defect_screening import screen_defect_symmetry

        pg = point_group or self.candidate.candidate_point_group
        return screen_defect_symmetry(
            pg,
            electronic_states,
            vibronic_irreps=tuple(phonon_irreps or ()),
        )

    def to_cce_spec(
        self,
        *,
        cce_order: int = 2,
        b_field_T: float = 0.05,
        bath_radius_A: float | None = None,
        pair_cutoff_A: float | None = None,
        abundance_overrides: Mapping[str, float] | None = None,
    ) -> Any:
        """Builds an `F19` `CCESpec` directly from the candidate host crystal and symmetry axis."""
        import warnings as _warnings
        from .cce import CCESpec, compute_recommended_cce_bath_params

        ax = np.asarray(self.candidate.primary_axis_cart, dtype=np.float64).reshape(3)
        ax_n = float(np.linalg.norm(ax))
        u_ax = (ax / ax_n) if ax_n > 1.0e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        b_vec = float(b_field_T) * u_ax
        g_val = float(self.g_iso.value) if self.g_iso is not None else 2.0028
        q_ms = (0.0, -1.0) if abs(float(self.ground_spin) - 1.0) < 1.0e-6 else (-0.5, 0.5)

        # Exclude BOTH removed vacancy sites AND substituted impurity sites so no host nucleus
        # remains on a substituted site (e.g. C_B - V_N in hBN).
        excl_coords: List[Tuple[float, float, float]] = []
        for r in self.candidate.removed_host_sites:
            if "cart_coords_angstrom" in r:
                excl_coords.append(tuple(float(x) for x in r["cart_coords_angstrom"]))
        for r in self.candidate.added_impurity_sites:
            if "cart_coords_angstrom" in r:
                excl_coords.append(tuple(float(x) for x in r["cart_coords_angstrom"]))

        uc = self.candidate.host_unit_cell
        rec = compute_recommended_cce_bath_params(
            uc,
            b_field_T=float(b_field_T),
            abundance_overrides=abundance_overrides,
        )
        phys = rec["physics"]
        r_bath = float(bath_radius_A) if bath_radius_A is not None else float(rec["bath_radius_A"])
        r_pair = float(pair_cutoff_A) if pair_cutoff_A is not None else float(rec["pair_cutoff_A"])
        m_pairs = int(rec["max_pairs"])
        t_max_def = float(rec["default_max_time_ms"])

        # Determine host crystal lattice symmetry for nuclear electric quadrupole couplings (I >= 1)
        lat = np.asarray(uc.lattice_vectors_angstrom, dtype=np.float64).reshape(3, 3)
        lens = np.linalg.norm(lat, axis=1)
        a_len, b_len, c_len = float(lens[0]), float(lens[1]), float(lens[2])
        elems = {s.element for s in uc.sites}

        def _angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 <= 1.0e-12 or n2 <= 1.0e-12:
                return 0.0
            cos_t = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
            return math.degrees(math.acos(cos_t))

        alpha_d = _angle_deg(lat[1], lat[2])
        beta_d = _angle_deg(lat[0], lat[2])
        gamma_d = _angle_deg(lat[0], lat[1])

        is_cubic = (
            a_len > 1.0e-9
            and abs(b_len - a_len) / a_len < 0.02
            and abs(c_len - a_len) / a_len < 0.02
            and abs(alpha_d - 90.0) < 2.0
            and abs(beta_d - 90.0) < 2.0
            and abs(gamma_d - 90.0) < 2.0
        )
        is_hbn = (
            elems == {"B", "N"}
            and a_len > 1.0e-9
            and abs(b_len - a_len) / a_len < 0.05
            and (abs(gamma_d - 120.0) < 5.0 or abs(gamma_d - 60.0) < 5.0)
            and abs(alpha_d - 90.0) < 5.0
            and abs(beta_d - 90.0) < 5.0
            and (c_len / a_len) > 1.5
        )

        quad_cq: Dict[str, float] = {}
        quad_ax: Tuple[float, float, float] = (0.0, 0.0, 1.0)
        if is_hbn:
            # Literature hBN axial nuclear quadrupole couplings along c-axis (Onizhuk & Galli 2021)
            quad_cq = {"11B": 2.90, "10B": 6.05, "14N": 0.14}
            c_hat = lat[2] / max(1.0e-12, c_len)
            quad_ax = (float(c_hat[0]), float(c_hat[1]), float(c_hat[2]))
        elif phys["quadrupolar_isotopes"] and not is_cubic:
            _warnings.warn(
                f"Host crystal contains quadrupolar nuclear spins (I >= 1: {phys['quadrupolar_isotopes']}) "
                "with unparameterized nuclear quadrupole couplings (C_Q = 0); supply "
                "quadrupole_cq_MHz_by_isotope for quantitative T2.",
                UserWarning,
                stacklevel=2,
            )

        return CCESpec(
            preset_name=self.candidate.candidate_id,
            structure_or_cif=self.candidate.host_unit_cell,
            center_cart_A=self.candidate.defect_center_cart_A,
            exclude_positions_A=tuple(excl_coords),
            bath_radius_A=r_bath,
            pair_cutoff_A=r_pair,
            max_pairs=m_pairs,
            order=int(cce_order),
            qubit_ms=q_ms,
            g_electron=g_val,
            quantization_axis=(float(u_ax[0]), float(u_ax[1]), float(u_ax[2])),
            b_ext_T=(float(b_vec[0]), float(b_vec[1]), float(b_vec[2])),
            quadrupole_cq_MHz_by_isotope=quad_cq,
            quadrupole_axis=quad_ax,
            default_max_time_ms=t_max_def,
            abundance_overrides=dict(abundance_overrides) if abundance_overrides else None,
        )

    def to_optical_cycle_model(self) -> Any:
        """
        Constructs a 3-manifold (`ground` triplet/multiplet, `excited`, `shelving` singlet)
        `OpticalCycleModel` (`F14` / `F20`) when radiative and ISC rates are supplied in
        `extra_parameters` (with mandatory provenance tags!).
        """
        from .open_system import ElectronicManifold, OpticalCycleModel

        if self.ground_zfs is None:
            raise ValueError("Building an OpticalCycleModel from IngestedDefectPackage requires ground_zfs.")
        g_val = float(self.g_iso.value) if self.g_iso is not None else 2.0028

        def _req_extra(key: str) -> float:
            if key not in self.extra_parameters:
                raise ValueError(
                    f"to_optical_cycle_model requires provenance-tagged {key!r} in extra_parameters."
                )
            return float(self.extra_parameters[key].value)

        k_rad = _req_extra("k_rad_per_us")
        k_isc_ms0 = _req_extra("k_isc_ms0_per_us")
        k_isc_ms1 = _req_extra("k_isc_ms1_per_us")
        k_shelf_ms0 = _req_extra("k_shelf_to_ms0_per_us")
        k_shelf_ms1 = _req_extra("k_shelf_to_ms1_per_us")
        t1_rate = (
            float(self.extra_parameters["spin_T1_rate_per_us"].value)
            if "spin_T1_rate_per_us" in self.extra_parameters
            else 1.0e-3
        )
        gamma_phi = (
            float(self.extra_parameters["dephasing_MHz"].value)
            if "dephasing_MHz" in self.extra_parameters
            else 2.0
        )

        ezfs = (
            self.excited_zfs
            if self.excited_zfs is not None
            else ZeroFieldSplittingData.from_D_E(
                0.5 * self.ground_zfs.D_MHz,
                0.0,
                unit="MHz",
                spin=self.ground_spin,
                source="assumed",
                reference="Scaled from ground ZFS",
            )
        )
        mans = [
            ElectronicManifold(
                name="ground",
                spin=float(self.ground_spin),
                zfs=self.ground_zfs,
                g_tensor=g_val,
                role="ground",
                mw_drive=True,
                source=self.ground_zfs.source,
                reference=self.ground_zfs.reference,
            ),
            ElectronicManifold(
                name="excited",
                spin=float(self.ground_spin),
                zfs=ezfs,
                g_tensor=g_val,
                energy_offset_K=20000.0,
                role="excited",
                mw_drive=False,
                source=ezfs.source,
                reference=ezfs.reference,
            ),
            ElectronicManifold(
                name="shelving",
                spin=0.0,
                energy_offset_K=8000.0,
                role="metastable",
                mw_drive=False,
                source="assumed",
            ),
        ]
        two_s_g = int(round(2.0 * float(self.ground_spin)))
        ms_vals_g = [0.5 * (two_s_g - 2 * k) for k in range(two_s_g + 1)]
        min_abs_ms = min(abs(m) for m in ms_vals_g)
        rates_by_ms_isc = {
            float(m): (k_isc_ms0 if abs(abs(m) - min_abs_ms) <= 1.0e-9 else k_isc_ms1)
            for m in ms_vals_g
        }
        rates_by_ms_shelf = {
            float(m): (k_shelf_ms0 if abs(abs(m) - min_abs_ms) <= 1.0e-9 else k_shelf_ms1)
            for m in ms_vals_g
        }
        transitions = [
            {"from": "ground", "to": "excited", "kind": "optical_pump", "spin_conserving": True},
            {
                "from": "excited",
                "to": "ground",
                "kind": "radiative",
                "rate_per_us": k_rad,
                "spin_conserving": True,
                "emits": "PL",
            },
            {
                "from": "excited",
                "to": "shelving",
                "kind": "isc",
                "rates_by_ms": rates_by_ms_isc,
            },
            {
                "from": "shelving",
                "to": "ground",
                "kind": "isc",
                "rates_by_ms": rates_by_ms_shelf,
            },
        ]
        return OpticalCycleModel(
            manifolds=mans,
            nuclei=(),
            transitions=transitions,
            relaxation={
                "t1_rate_per_us": t1_rate,
                "dephasing_rate_per_us": 2.0 * math.pi * gamma_phi,
            },
            rate_unit="per_us",
            sources=self.provenance_ledger,
        )

    def to_prior_dict_for_odmr_inversion(
        self,
        *,
        zfs_D_sigma_GHz: float = 0.15,
        zfs_E_sigma_GHz: float = 0.05,
        g_sigma: float = 0.01,
        relative_rate_sigma: float = 0.50,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Exports Gaussian prior specifications (`mean`, `sigma`, `provenance`) for `F22`
        `invert_odmr_parameters` directly from the ingested first-principles / literature values.
        """
        priors: Dict[str, Dict[str, Any]] = {}
        if self.ground_zfs is not None:
            priors["zfs_D_GHz"] = {
                "mean": float(self.ground_zfs.D_GHz),
                "sigma": float(zfs_D_sigma_GHz),
                "provenance": self.ground_zfs.provenance.to_dict(),
            }
            priors["zfs_E_GHz"] = {
                "mean": float(self.ground_zfs.E_GHz),
                "sigma": float(zfs_E_sigma_GHz),
                "provenance": self.ground_zfs.provenance.to_dict(),
            }
        if self.g_iso is not None:
            priors["g_iso"] = {
                "mean": float(self.g_iso.value),
                "sigma": float(g_sigma),
                "provenance": self.g_iso.provenance.to_dict(),
            }
        for r_key, tp in self.extra_parameters.items():
            if isinstance(tp.value, (int, float)):
                v_f = float(tp.value)
                priors[r_key] = {
                    "mean": v_f,
                    "sigma": max(1.0e-3, abs(v_f) * float(relative_rate_sigma)),
                    "provenance": tp.provenance.to_dict(),
                }
        return priors


def ingest_defect_dft_results(
    candidate: DefectCandidate,
    *,
    charge_state: int = 0,
    ground_spin: float = 1.0,
    pyzfs_ground: ZeroFieldSplittingData | str | Path | Mapping[str, Any] | None = None,
    pyzfs_excited: ZeroFieldSplittingData | str | Path | Mapping[str, Any] | None = None,
    qe_wfc_ground: str | Path | bytes | None = None,
    unpaired_band_indices: Sequence[int] | None = None,
    spin_up_orbitals: Sequence[np.ndarray] | None = None,
    spin_down_orbitals: Sequence[np.ndarray] = (),
    g_iso: TaggedParameter | Mapping[str, Any] | Any = None,
    zpl_eV: TaggedParameter | Mapping[str, Any] | Any = None,
    qe_gipaw_output: str | Path | Mapping[str, Any] | None = None,
    magres_output: str | Path | Mapping[str, Any] | None = None,
    extra_parameters: Mapping[str, TaggedParameter | Mapping[str, Any] | Any] | None = None,
) -> IngestedDefectPackage:
    """
    Ingests external DFT / literature / assumed defect parameters into an `IngestedDefectPackage`
    while enforcing **mandatory provenance tags** on every parameter (`F21` acceptance criterion).
    """
    ledger: Dict[str, Dict[str, Any]] = {}

    g_zfs: ZeroFieldSplittingData | None = None
    if qe_wfc_ground is not None:
        wfc_d = parse_qe_wfc_dat(
            qe_wfc_ground,
            band_indices=unpaired_band_indices,
        )
        cell_file = np.asarray(wfc_d["lattice_vectors_angstrom"], dtype=np.float64)
        cell_cand = np.asarray(candidate.defect_supercell.lattice_vectors_angstrom, dtype=np.float64)
        g_f, g_c = cell_file @ cell_file.T, cell_cand @ cell_cand.T
        if float(np.max(np.abs(g_f - g_c))) > 0.05 * float(np.max(np.abs(g_c))):
            raise ValueError("qe_wfc_ground was computed in another cell than the supercell of this candidate.")
        orbs_up = [wfc_d["orbitals_by_band"][k] for k in sorted(wfc_d["orbitals_by_band"].keys())]
        if len(orbs_up) != int(round(2.0 * float(ground_spin))):
            raise ValueError(
                f"qe_wfc_ground gives {len(orbs_up)} bands, but spin S = {ground_spin} has {int(round(2.0 * float(ground_spin)))} "
                "unpaired electrons: pass their bands as unpaired_band_indices."
            )
        g_zfs = compute_spin_dipolar_zfs_from_orbitals(
            wfc_d["lattice_vectors_angstrom"],
            orbs_up,
            spin=ground_spin,
        )
        ledger["ground_zfs"] = g_zfs.provenance.to_dict()
    elif spin_up_orbitals is not None:
        g_zfs = compute_spin_dipolar_zfs_from_orbitals(
            candidate.defect_supercell.lattice_vectors_angstrom,
            spin_up_orbitals,
            spin_down_orbitals,
            spin=ground_spin,
        )
        ledger["ground_zfs"] = g_zfs.provenance.to_dict()
    elif pyzfs_ground is not None:
        if isinstance(pyzfs_ground, ZeroFieldSplittingData):
            g_zfs = pyzfs_ground
        elif isinstance(pyzfs_ground, Mapping) and "source" not in pyzfs_ground:
            raise ValueError(
                "F21 provenance guardrail: pyzfs_ground mapping must include an explicit non-empty 'source' tag."
            )
        else:
            g_zfs = parse_pyzfs_output(pyzfs_ground, spin=ground_spin)
        ledger["ground_zfs"] = g_zfs.provenance.to_dict()

    e_zfs: ZeroFieldSplittingData | None = None
    if pyzfs_excited is not None:
        if isinstance(pyzfs_excited, ZeroFieldSplittingData):
            e_zfs = pyzfs_excited
        elif isinstance(pyzfs_excited, Mapping) and "source" not in pyzfs_excited:
            raise ValueError(
                "F21 provenance guardrail: pyzfs_excited mapping must include an explicit non-empty 'source' tag."
            )
        else:
            e_zfs = parse_pyzfs_output(pyzfs_excited, spin=ground_spin, source="pyzfs_excited")
        ledger["excited_zfs"] = e_zfs.provenance.to_dict()

    g_tp: TaggedParameter | None = None
    if g_iso is not None:
        g_tp = TaggedParameter.coerce(
            g_iso,
            param_name="g_iso",
            default_convention="H_Zeeman = +mu_B g_iso B . S",
            default_unit="dimensionless",
        )
        ledger["g_iso"] = g_tp.provenance.to_dict()

    zpl_tp: TaggedParameter | None = None
    if zpl_eV is not None:
        zpl_tp = TaggedParameter.coerce(
            zpl_eV,
            param_name="zpl_eV",
            default_convention="Adiabatic zero-phonon line E_ZPL = E_tot(exc, relaxed) - E_tot(gnd, relaxed)",
            default_unit="eV",
        )
        ledger["zpl_eV"] = zpl_tp.provenance.to_dict()

    hfi_parsed: Dict[str, Any] | None = None
    if qe_gipaw_output is not None:
        if isinstance(qe_gipaw_output, Mapping):
            if not str(qe_gipaw_output.get("source", "")).strip():
                raise ValueError("F21 provenance guardrail: qe_gipaw_output dict requires non-empty 'source'.")
            hfi_parsed = dict(qe_gipaw_output)
        else:
            hfi_parsed = parse_qe_gipaw_output(
                qe_gipaw_output,
                total_spin_S_per_magnetic_ion=float(ground_spin),
                structure=candidate.defect_supercell,
            )
        ledger["hyperfine_couplings"] = ParameterProvenance(
            source=str(hfi_parsed.get("source", "qe_gipaw")),
            convention="H_HFI/h = S . A_MHz . I (QE-GIPAW total = Fermi contact + dipolar)",
            unit="MHz",
        ).to_dict()

    mag_parsed: Dict[str, Any] | None = None
    if magres_output is not None:
        if isinstance(magres_output, Mapping):
            if not str(magres_output.get("source", "")).strip():
                raise ValueError("F21 provenance guardrail: magres_output dict requires non-empty 'source'.")
            mag_parsed = dict(magres_output)
        else:
            mag_parsed = parse_magres(magres_output)
        ledger["magres_tensors"] = ParameterProvenance(
            source=str(mag_parsed.get("source", "qe_gipaw_magres")),
            convention="CCPN .magres v1.0 (EFG V_ab in a.u. -> C_q/nu_Q; shielding sigma_ab in ppm)",
        ).to_dict()

    extra_out: Dict[str, TaggedParameter] = {}
    for k, raw_v in (extra_parameters or {}).items():
        tp = TaggedParameter.coerce(
            raw_v,
            param_name=str(k),
            default_convention=f"Open-system / optical-cycle parameter {k}",
        )
        extra_out[str(k)] = tp
        ledger[str(k)] = tp.provenance.to_dict()

    pkg = IngestedDefectPackage(
        candidate=candidate,
        charge_state=int(charge_state),
        ground_spin=float(ground_spin),
        ground_zfs=g_zfs,
        excited_zfs=e_zfs,
        g_iso=g_tp,
        zpl_eV=zpl_tp,
        hyperfine_data=hfi_parsed,
        magres_data=mag_parsed,
        extra_parameters=extra_out,
        provenance_ledger=ledger,
    )
    pkg.assert_complete_provenance()
    return pkg


# ============================================================================
# 4. Native Pure-NumPy Spin-Spin Dipolar ZFS Solver from QE Orbitals / Cubes
#    (Eliminates external `PyZFS` dependency!)
# ============================================================================

# CODATA 2018 constants:
#   (mu_0 / 4pi) * (mu_B)^2 / (h * 1 A^3 * 1 MHz) = 12995.125732622706 MHz * A^3 (before g_e^2)
_BOHR_TO_A: float = 0.529177210903
_RY_TO_EV: float = 13.605693122994
_E2_OVER_4PI_EPS0_EV_A: float = 2.0 * _RY_TO_EV * _BOHR_TO_A  # 14.39964547842567 eV * A
_DIPOLAR_PREFACTOR_MHZ_A3_PER_G2: float = (
    1.0e-7 * (9.2740100783e-24 ** 2) / (6.62607015e-34 * 1.0e-30 * 1.0e6)
)  # * g_e^2 -> 52041.0315 MHz * A^3


def parse_gaussian_cube(text_or_path: str | Path) -> Dict[str, Any]:
    """
    Parses a standard Gaussian `.cube` volumetric file (as written by Quantum ESPRESSO `pp.x`
    with `output_format = 6` for Kohn-Sham orbitals `|psi|^2` / signed `psi`, spin density
    `plot_num = 6`, or electrostatic potential `plot_num = 11`).

    Note: `.cube` headers store origin and voxel step vectors in **Bohr** (`> 0`) or **Angstrom**
    (`< 0` voxel counts); both conventions are converted to **Angstrom**.
    """
    if isinstance(text_or_path, Path):
        txt = text_or_path.read_text(encoding="utf-8")
    else:
        s_in = str(text_or_path)
        p_maybe = Path(s_in)
        if "\n" not in s_in and len(s_in) < 260 and p_maybe.exists():
            txt = p_maybe.read_text(encoding="utf-8")
        else:
            txt = s_in

    raw_lines = txt.splitlines()
    if len(raw_lines) < 7:
        raise ValueError("Gaussian .cube file requires at least 2 comment lines, 4 header lines, and grid data.")
    # Preserve the 2 mandatory comment lines (which may be blank) before stripping blank lines from header/data.
    lines = [ln.strip() for ln in raw_lines[2:] if ln.strip()]
    if len(lines) < 5:
        raise ValueError("Gaussian .cube file requires 4 header lines and grid data after the 2 comment lines.")

    # Line 0 after comments: n_atoms origin_x origin_y origin_z (if n_atoms < 0, extra MO header line follows atoms!)
    hdr_atoms = lines[0].split()
    n_atoms_raw = int(hdr_atoms[0])
    has_mo_header = n_atoms_raw < 0
    n_atoms = abs(n_atoms_raw)
    origin_raw = np.array([float(hdr_atoms[1]), float(hdr_atoms[2]), float(hdr_atoms[3])], dtype=np.float64)

    nx_list: List[int] = []
    step_vecs = np.zeros((3, 3), dtype=np.float64)
    unit_scales = np.zeros(3, dtype=np.float64)
    for ax in range(3):
        toks = lines[1 + ax].split()
        n_raw = int(toks[0])
        nx_list.append(abs(n_raw))
        sc = _BOHR_TO_A if n_raw > 0 else 1.0
        unit_scales[ax] = sc
        step_vecs[ax] = sc * np.array([float(toks[1]), float(toks[2]), float(toks[3])], dtype=np.float64)

    origin_A = origin_raw * unit_scales[0]
    lattice_A = step_vecs * np.array(nx_list, dtype=np.float64)[:, None]

    atoms: List[Dict[str, Any]] = []
    ptr = 4
    if ptr + n_atoms > len(lines):
        raise ValueError(f"Gaussian .cube header declares {n_atoms} atoms but file ends early.")
    for _ in range(n_atoms):
        at_toks = lines[ptr].split()
        z_num = int(at_toks[0])
        chg = float(at_toks[1])
        pos_A = unit_scales[0] * np.array([float(at_toks[2]), float(at_toks[3]), float(at_toks[4])], dtype=np.float64)
        atoms.append({"atomic_number": z_num, "charge": chg, "cart_coords_angstrom": pos_A})
        ptr += 1

    if has_mo_header:
        n_mo = int(lines[ptr].split()[0])
        # Skip MO index tokens (1 + n_mo integers, possibly wrapped across lines)
        mo_toks_read = len(lines[ptr].split())
        ptr += 1
        while mo_toks_read < 1 + n_mo and ptr < len(lines):
            mo_toks_read += len(lines[ptr].split())
            ptr += 1

    val_str = " ".join(lines[ptr:])
    vals = np.fromstring(val_str, sep=" ", dtype=np.float64)
    n_tot = nx_list[0] * nx_list[1] * nx_list[2]
    if vals.size != n_tot:
        raise ValueError(f"Expected {n_tot} volumetric grid values in .cube, parsed {vals.size}.")
    data_3d = vals.reshape((nx_list[0], nx_list[1], nx_list[2]))
    return {
        "grid_shape": tuple(nx_list),
        "origin_angstrom": origin_A,
        "voxel_vectors_angstrom": step_vecs,
        "lattice_vectors_angstrom": lattice_A,
        "atoms": atoms,
        "data": data_3d,
    }


def parse_qe_wfc_dat(
    wfc_path_or_bytes: str | Path | bytes,
    *,
    band_indices: Sequence[int] | None = None,
    fft_grid: Tuple[int, int, int] | None = None,
    lattice_vectors_angstrom: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Directly parses a Quantum ESPRESSO 6.x / 7.x Fortran unformatted binary wavefunction file
    (`prefix.save/wfc1.dat`, `wfcup1.dat`, `wfcdw1.dat`) in pure Python (`struct` + `np.frombuffer`,
    zero `h5py` / `PyZFS` dependency) and reconstructs selected bands on a 3D real-space FFT grid.

    Supports both full k-point plane-wave spheres (`gamma_only = .FALSE.`) and Hermitian half-spheres
    (`gamma_only = .TRUE.`, populating `C(-G) = C(G)^*`).
    """
    import struct

    raw = (
        wfc_path_or_bytes
        if isinstance(wfc_path_or_bytes, (bytes, bytearray))
        else Path(wfc_path_or_bytes).read_bytes()
    )
    mv = memoryview(raw)
    if len(mv) < 32:
        raise ValueError("QE wfc.dat buffer is too short.")

    # Auto-detect endianness from first Fortran record marker (44 bytes in standard QE write_wfc)
    r0_le = struct.unpack_from("<I", mv, 0)[0]
    endian = "<" if r0_le < 65536 else ">"

    offset = 0

    def _read_record() -> memoryview:
        nonlocal offset
        if offset + 4 > len(mv):
            raise EOFError("Unexpected EOF reading Fortran record header in QE wfc.dat.")
        n_bytes = struct.unpack_from(f"{endian}I", mv, offset)[0]
        offset += 4
        if offset + n_bytes + 4 > len(mv):
            raise ValueError(f"Corrupt Fortran record of length {n_bytes} at byte {offset} in QE wfc.dat.")
        payload = mv[offset : offset + n_bytes]
        offset += n_bytes
        n_trail = struct.unpack_from(f"{endian}I", mv, offset)[0]
        offset += 4
        if n_trail != n_bytes:
            raise ValueError(f"Fortran record marker mismatch ({n_bytes} != {n_trail}) in QE wfc.dat.")
        return payload

    rec1 = _read_record()
    ik, xk1, xk2, xk3, ispin, gamma_int, scalef = struct.unpack(f"{endian}i3dii d".replace(" ", ""), rec1)
    gamma_only = bool(gamma_int != 0)

    rec2 = _read_record()
    ngw, igwx, npol, nbnd = struct.unpack(f"{endian}4i", rec2)

    rec3 = _read_record()
    b_bohr_inv = np.frombuffer(rec3, dtype=f"{endian}f8").reshape(3, 3).astype(np.float64)
    # b_i . a_j = 2 * pi * delta_{ij} => L_bohr = 2 * pi * inv(B)^T
    lat_from_b_A = (2.0 * math.pi * np.linalg.inv(b_bohr_inv).T) * _BOHR_TO_A
    lat_A = (
        np.asarray(lattice_vectors_angstrom, dtype=np.float64).reshape(3, 3)
        if lattice_vectors_angstrom is not None
        else lat_from_b_A
    )

    rec4 = _read_record()
    mill = np.frombuffer(rec4, dtype=f"{endian}i4").reshape(igwx, 3).astype(np.int64)

    if fft_grid is None:
        max_h = np.max(np.abs(mill), axis=0)
        fft_shape = tuple(max(8, 2 * int(m_i) + 4) for m_i in max_h)
    else:
        fft_shape = (int(fft_grid[0]), int(fft_grid[1]), int(fft_grid[2]))
    nx, ny, nz = fft_shape
    vol_A3 = abs(float(np.linalg.det(lat_A)))
    dv_A3 = vol_A3 / float(nx * ny * nz)

    want_bands = set(range(nbnd)) if band_indices is None else {int(b) for b in band_indices}
    orbitals_out: Dict[int, np.ndarray] = {}

    h_pos = mill[:, 0] % nx
    k_pos = mill[:, 1] % ny
    l_pos = mill[:, 2] % nz
    h_neg = (-mill[:, 0]) % nx
    k_neg = (-mill[:, 1]) % ny
    l_neg = (-mill[:, 2]) % nz
    non_zero_g = (mill[:, 0] != 0) | (mill[:, 1] != 0) | (mill[:, 2] != 0)

    for ib in range(nbnd):
        rec_b = _read_record()
        if ib not in want_bands:
            continue
        evc = np.frombuffer(rec_b, dtype=f"{endian}c16").astype(np.complex128) * float(scalef)
        if npol == 1:
            c_grid = np.zeros(fft_shape, dtype=np.complex128)
            c_grid[h_pos, k_pos, l_pos] = evc[:igwx]
            if gamma_only:
                c_grid[h_neg[non_zero_g], k_neg[non_zero_g], l_neg[non_zero_g]] = np.conj(evc[:igwx][non_zero_g])
            # psi(r) = sum_G c(G) exp(+i G.r) corresponds to N_grid * ifftn(c_grid)
            psi_r = np.fft.ifftn(c_grid) * float(nx * ny * nz)
            norm = math.sqrt(max(1.0e-30, float(np.sum(np.abs(psi_r) ** 2)) * dv_A3))
            orbitals_out[ib] = psi_r / norm
        else:
            # Noncollinear 2-component spinor (2, Nx, Ny, Nz)
            spinor_r = np.zeros((2, nx, ny, nz), dtype=np.complex128)
            for ip in range(2):
                sl_ev = evc[ip * igwx : (ip + 1) * igwx]
                c_grid = np.zeros(fft_shape, dtype=np.complex128)
                c_grid[h_pos, k_pos, l_pos] = sl_ev
                spinor_r[ip] = np.fft.ifftn(c_grid) * float(nx * ny * nz)
            norm = math.sqrt(max(1.0e-30, float(np.sum(np.abs(spinor_r) ** 2)) * dv_A3))
            orbitals_out[ib] = spinor_r / norm

    return {
        "ik": int(ik),
        "xk": (float(xk1), float(xk2), float(xk3)),
        "ispin": int(ispin),
        "gamma_only": gamma_only,
        "ngw": int(ngw),
        "igwx": int(igwx),
        "npol": int(npol),
        "nbnd": int(nbnd),
        "fft_grid": fft_shape,
        "lattice_vectors_angstrom": lat_A,
        "orbitals_by_band": orbitals_out,
    }


def _inscribed_sphere_radius_A(lattice_vectors_angstrom: np.ndarray) -> float:
    """Radius `R_c` of the largest Wigner-Seitz sphere inscribed inside the periodic supercell."""
    lat = np.asarray(lattice_vectors_angstrom, dtype=np.float64).reshape(3, 3)
    # half the shortest lattice vector; |m_i| <= |R| / d_i with d_i the plane spacing bounds the search
    reach = np.ceil(np.min(np.linalg.norm(lat, axis=1)) * np.linalg.norm(np.linalg.inv(lat), axis=0) + 1.0e-9).astype(int)
    m = np.stack(np.meshgrid(*(np.arange(-n, n + 1) for n in reach), indexing="ij"), axis=-1).reshape(-1, 3)
    length = np.linalg.norm(m[np.any(m != 0, axis=1)] @ lat, axis=1)
    return 0.5 * float(np.min(length))


def compute_spin_dipolar_zfs_from_orbitals(
    lattice_vectors_angstrom: np.ndarray,
    spin_up_orbitals: Sequence[np.ndarray],
    spin_down_orbitals: Sequence[np.ndarray] = (),
    *,
    spin: float | None = None,
    g_electron: float = 2.00231930436256,
    spherical_cutoff: bool = True,
    cutoff_radius_A: float | None = None,
    include_exchange: bool = True,
    reference: str | None = None,
) -> ZeroFieldSplittingData:
    r"""
    Computes the first-principles electronic spin-spin magnetic dipolar Zero-Field Splitting (`ZFS`)
    tensor `D_{ab}` [in `MHz`] directly from real-space Kohn-Sham orbitals `{\psi_{i\uparrow}(r)}`,
    `{\psi_{j\downarrow}(r)}` on a periodic 3D grid `(N_x, N_y, N_z)` in pure NumPy (replacing
    external `PyZFS`, Rayson & Briddon, PRB 77, 035119 (2008); Ma, Govoni & Galli, npj Comput. Mater.
    6, 85 (2020)):

    $$
    D_{ab} = \frac{1}{4 S (2S - 1)} \frac{\mu_0 (g_e \mu_B)^2}{4\pi h \, \Omega}
             \sum_{\mathbf{G} \neq \mathbf{0}} W_{\mathrm{eff}}(\mathbf{G}) \, \tilde{K}_{ab}(\mathbf{G}; R_c),
    $$

    where `\tilde{K}_{ab}(\mathbf{G}; R_c) = 4\pi [1 - 3 j_1(G R_c)/(G R_c)] (G_a G_b / G^2 - \delta_{ab}/3)`
    truncates periodic supercell image dipole crosstalk outside the inscribed Wigner-Seitz sphere `R_c`.
    Note that in restricted open-shell / unpolarized-core supercells, all doubly-occupied valence
    pairs `(\psi_{n\uparrow} = \psi_{n\downarrow})` cancel identically (`1 + 1 - 1 - 1 = 0`), so
    passing just the `2S` unpaired defect gap orbitals gives the exact open-shell spin-dipolar ZFS!
    """
    lat = np.asarray(lattice_vectors_angstrom, dtype=np.float64).reshape(3, 3)
    vol_A3 = abs(float(np.linalg.det(lat)))
    if vol_A3 <= 1.0e-10:
        raise ValueError("Supercell volume must be positive in compute_spin_dipolar_zfs_from_orbitals.")

    up_list = [np.asarray(psi, dtype=np.complex128) for psi in spin_up_orbitals]
    dw_list = [np.asarray(psi, dtype=np.complex128) for psi in spin_down_orbitals]
    if not up_list and not dw_list:
        raise ValueError("At least one Kohn-Sham orbital is required to compute spin-dipolar ZFS.")

    grid_shape = (up_list[0] if up_list else dw_list[0]).shape
    if len(grid_shape) != 3:
        raise ValueError(f"Expected 3D orbital grid (Nx, Ny, Nz), got shape {grid_shape}.")
    nx, ny, nz = grid_shape
    dv_A3 = vol_A3 / float(nx * ny * nz)

    s_val = 0.5 * abs(float(len(up_list) - len(dw_list))) if spin is None else float(spin)
    if s_val < 0.999:
        raise ValueError(f"Spin-spin ZFS requires total spin S >= 1, got S = {s_val}.")

    # Normalize each orbital so sum |psi|^2 dV == 1
    def _norm_list(lst: List[np.ndarray]) -> List[np.ndarray]:
        out_l: List[np.ndarray] = []
        for arr in lst:
            if arr.shape != grid_shape:
                raise ValueError(f"Mismatched orbital grid shape {arr.shape} != {grid_shape}.")
            nrm = math.sqrt(max(1.0e-30, float(np.sum(np.abs(arr) ** 2)) * dv_A3))
            out_l.append(arr / nrm)
        return out_l

    up_n = _norm_list(up_list)
    dw_n = _norm_list(dw_list)

    # Reciprocal-space wavevectors G = m_1 b_1 + m_2 b_2 + m_3 b_3 [A^-1]
    b_vecs = 2.0 * math.pi * np.linalg.inv(lat).T  # rows b_1, b_2, b_3
    fx = np.round(np.fft.fftfreq(nx) * nx).astype(np.float64)
    fy = np.round(np.fft.fftfreq(ny) * ny).astype(np.float64)
    fz = np.round(np.fft.fftfreq(nz) * nz).astype(np.float64)
    mx, my, mz = np.meshgrid(fx, fy, fz, indexing="ij")
    g_cart = (
        mx[..., None] * b_vecs[0][None, None, None, :]
        + my[..., None] * b_vecs[1][None, None, None, :]
        + mz[..., None] * b_vecs[2][None, None, None, :]
    )  # (Nx, Ny, Nz, 3)
    g2 = np.sum(g_cart * g_cart, axis=-1)
    nz_mask = g2 > 1.0e-18
    g_safe = np.where(nz_mask, np.sqrt(np.maximum(g2, 1.0e-30)), 1.0)

    if spherical_cutoff:
        rc = float(cutoff_radius_A) if cutoff_radius_A is not None else _inscribed_sphere_radius_A(lat)
        x_gr = g_safe * rc
        # 1 - 3 * j_1(x) / x = 1 - 3 * (sin x - x cos x) / x^3 (C^infty, -> x^2 / 5 as x -> 0)
        small_x = x_gr < 1.0e-3
        j1_over_x = np.where(
            small_x,
            (1.0 / 3.0) - (x_gr * x_gr) / 30.0,
            (np.sin(x_gr) - x_gr * np.cos(x_gr)) / np.maximum(x_gr ** 3, 1.0e-30),
        )
        trunc_factor = np.where(nz_mask, 1.0 - 3.0 * j1_over_x, 0.0)
    else:
        trunc_factor = np.where(nz_mask, 1.0, 0.0)

    # Effective pair structure factor W_eff(G) = |c_M(G)|^2 - Exchange(G)
    spin_dens = np.zeros(grid_shape, dtype=np.float64)
    for psi in up_n:
        spin_dens += np.abs(psi) ** 2
    for psi in dw_n:
        spin_dens -= np.abs(psi) ** 2
    c_m = dv_A3 * np.fft.fftn(spin_dens)
    w_eff = np.abs(c_m) ** 2

    if include_exchange:
        for same_spin_orbs in (up_n, dw_n):
            m_orb = len(same_spin_orbs)
            for i in range(m_orb):
                rho_ii = np.abs(same_spin_orbs[i]) ** 2
                c_ii = dv_A3 * np.fft.fftn(rho_ii)
                w_eff -= np.abs(c_ii) ** 2
                for j in range(i + 1, m_orb):
                    rho_ij = np.conj(same_spin_orbs[i]) * same_spin_orbs[j]
                    c_ij = dv_A3 * np.fft.fftn(rho_ij)
                    w_eff -= 2.0 * (np.abs(c_ij) ** 2)

        # chi_ij (J_ij - K_ij) with chi = -1 for opposite spins: closed shells cancel only with their up-down exchange
        for psi_u in up_n:
            for psi_d in dw_n:
                w_eff += 2.0 * np.abs(dv_A3 * np.fft.fftn(np.conj(psi_u) * psi_d)) ** 2

    weight_g = 4.0 * math.pi * trunc_factor * w_eff
    pref_mhz = (
        _DIPOLAR_PREFACTOR_MHZ_A3_PER_G2
        * (float(g_electron) ** 2)
        / (4.0 * s_val * (2.0 * s_val - 1.0) * vol_A3)
    )

    g_hat = g_cart / g_safe[..., None]
    d_mat = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(a, 3):
            kab = g_hat[..., a] * g_hat[..., b] - (1.0 / 3.0 if a == b else 0.0)
            val = pref_mhz * float(np.sum(weight_g[nz_mask] * kab[nz_mask]))
            d_mat[a, b] = val
            d_mat[b, a] = val

    return ZeroFieldSplittingData.from_tensor(
        d_mat,
        unit="MHz",
        spin=s_val,
        source="equipoise_abinitio_ss_zfs",
        reference=reference or "McWeeny-Mizuno reciprocal-space spherical-cutoff spin-dipolar ZFS (native NumPy)",
    )


# ============================================================================
# 5. Native Anisotropic FNV / Kumagai-Oba (`eFNV`) Charged-Defect Finite-Size
#    Correction & Thermodynamic Charge-Transition Levels (Replaces `doped`!)
# ============================================================================


def parse_qe_pw_total_energy_eV(pw_out_text_or_path: str | Path) -> Dict[str, Any]:
    """
    Extracts the final converged Kohn-Sham total energy (`!    total energy = ... Ry` -> `eV`),
    Fermi energy / highest occupied level (`eV`), and total magnetization from a Quantum ESPRESSO
    `pw.x` stdout log.
    """
    if isinstance(pw_out_text_or_path, Path):
        txt = pw_out_text_or_path.read_text(encoding="utf-8")
    else:
        s_in = str(pw_out_text_or_path)
        p_maybe = Path(s_in)
        if "\n" not in s_in and len(s_in) < 260 and p_maybe.exists():
            txt = p_maybe.read_text(encoding="utf-8")
        else:
            txt = s_in

    e_matches = re.findall(
        r"!\s+total\s+energy\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eEdD][-+]?\d+)?)\s*Ry",
        txt,
    )
    if not e_matches:
        raise ValueError("No converged '!    total energy = ... Ry' line found in QE pw.x output.")
    e_ry = float(e_matches[-1].replace("D", "e").replace("d", "e"))

    ef_matches = re.findall(
        r"(?:the\s+Fermi\s+energy\s+is|highest\s+occupied\s+level\s*\(ev\)\s*:)\s*([-+]?\d+(?:\.\d+)?)",
        txt,
        flags=re.IGNORECASE,
    )
    ef_ev = float(ef_matches[-1]) if ef_matches else None

    mag_matches = re.findall(
        r"total\s+magnetization\s*=\s*([-+]?\d+(?:\.\d+)?)\s*Bohr\s+mag/cell",
        txt,
        flags=re.IGNORECASE,
    )
    tot_mag = float(mag_matches[-1]) if mag_matches else None

    return {
        "total_energy_Ry": e_ry,
        "total_energy_eV": e_ry * _RY_TO_EV,
        "fermi_or_homo_eV": ef_ev,
        "total_magnetization_muB": tot_mag,
    }


def _anisotropic_inverse_dielectric_spherical_average(eps_tensor: np.ndarray) -> float:
    """
    Evaluates `(1 / 4pi) int_{S^2} dOmega (u^T eps u)^{-1}` to ~15-digit precision via
    32 x 64 Gauss-Legendre x uniform-azimuth quadrature (`< 0.1 ms` in pure NumPy).
    """
    eps_sym = 0.5 * (eps_tensor + eps_tensor.T)
    evals = np.linalg.eigvalsh(eps_sym)
    if np.any(evals <= 0.0):
        raise ValueError(f"Dielectric tensor must be symmetric positive-definite; eigenvalues = {evals}.")
    if float(np.max(evals) - np.min(evals)) <= 1.0e-12 * float(np.max(evals)):
        return 1.0 / float(np.mean(evals))

    cos_th, w_th = np.polynomial.legendre.leggauss(32)
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phis = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    w_phi = 2.0 * math.pi / 64.0

    ux = sin_th[:, None] * np.cos(phis[None, :])
    uy = sin_th[:, None] * np.sin(phis[None, :])
    uz = np.broadcast_to(cos_th[:, None], ux.shape)
    u = np.stack([ux, uy, uz], axis=-1)  # (32, 64, 3)
    denom = np.einsum("...i,ij,...j->...", u, eps_sym, u)
    integrand = 1.0 / denom
    return float(np.sum(w_th[:, None] * w_phi * integrand)) / (4.0 * math.pi)


def _point_charge_madelung_eV(lat: np.ndarray, eps: np.ndarray, q: int) -> float:
    """
    `E_iso - E_per` of a point charge `q` in a homogeneous anisotropic dielectric: Ewald sum with the splitting charge
    `exp(-G.eps.G / 4 eta^2)`, whose `G -> 0` limit does not depend on the direction (an isotropic Gaussian does not have
    this property, which left a dependence on its width).
    """
    vol, det = abs(float(np.linalg.det(lat))), float(np.linalg.det(eps))
    rec, inv_e = 2.0 * math.pi * np.linalg.inv(lat).T, np.linalg.inv(eps)

    def _vectors(cell: np.ndarray, metric: np.ndarray, r_max: float) -> np.ndarray:
        """Lengths `sqrt(v.metric.v) <= r_max` of all non-zero vectors of the lattice `cell`."""
        dual = np.linalg.inv(cell @ metric @ cell.T)
        reach = [int(math.ceil(r_max * math.sqrt(float(dual[i, i])))) for i in range(3)]
        m = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in reach], indexing="ij"), axis=-1).reshape(-1, 3) @ cell
        d2 = np.einsum("ni,ij,nj->n", m, metric, m)
        return np.sqrt(d2[(d2 > 1.0e-18) & (d2 <= r_max * r_max)])

    eta = math.sqrt(math.pi) * (vol / math.sqrt(det)) ** (-1.0 / 3.0)
    x, k = _vectors(lat, inv_e, 6.0 / eta), _vectors(rec, eps, 12.0 * eta)
    v = sum(math.erfc(eta * float(d)) / float(d) for d in x) / math.sqrt(det)
    v += 4.0 * math.pi / vol * float(np.sum(np.exp(-k * k / (4.0 * eta * eta)) / (k * k)))
    v -= 2.0 * eta / math.sqrt(math.pi * det) + math.pi / (vol * eta * eta)
    return -0.5 * _E2_OVER_4PI_EPS0_EV_A * float(q * q) * v


def compute_fnv_charge_correction(
    lattice_vectors_angstrom: np.ndarray,
    charge_state: int | float,
    dielectric_tensor: float | Sequence[float] | np.ndarray,
    *,
    defect_center_cart_A: Sequence[float] = (0.0, 0.0, 0.0),
    gaussian_width_A: float = 1.0,
    g_shell_max: int = 14,
    defect_potential: np.ndarray | Sequence[float] | None = None,
    bulk_potential: np.ndarray | Sequence[float] | None = None,
    sample_positions_cart_A: np.ndarray | Sequence[Sequence[float]] | None = None,
    potential_unit: str = "V",
    alignment_cutoff_radius_A: float | None = None,
) -> Dict[str, Any]:
    r"""
    Computes the anisotropic Freysoldt-Neugebauer-Van de Walle (`FNV`, PRL 102, 016402 (2009)) /
    Kumagai-Oba (`eFNV`, PRB 89, 195205 (2014)) finite-size electrostatic supercell correction
    `E_corr = E_lat - q * Delta_V` [in `eV`] for a charged point defect `X^q` in pure NumPy:

    1. **Anisotropic Lattice Image-Charge Energy (`E_lat`)**:
       - Evaluates `E_iso^model - E_per^model` for a localized Gaussian charge
         `\rho_m(r) = q (2\pi \sigma_G^2)^{-3/2} \exp(-|r - r_0|^2 / 2\sigma_G^2)` in arbitrary
         `3 x 3` static dielectric tensor `\varepsilon` (scalar `\varepsilon_r`, uniaxial
         `(\varepsilon_\perp, \varepsilon_\perp, \varepsilon_\parallel)`, or full `3 x 3`).
       - When no DFT potential map is provided, includes the analytical `\mathbf{G} \to \mathbf{0}`
         zero-average Gaussian baseline `-2\pi q^2 \sigma_G^2 / (\bar{\varepsilon} \Omega)` so
         `E_lat` equals the exact point-charge anisotropic Madelung energy `\alpha q^2 / (2 \varepsilon L)`
         independently of `\sigma_G`!
    2. **Electrostatic Potential Alignment (`-q * Delta_V`: a rigid shift `+C` of the potential raises `E_tot[q]` by `q C`)**:
       - Supports both Kumagai-Oba atomic-site potentials (`sample_positions_cart_A` shape `(N_atoms, 3)`)
         and 3D volumetric `.cube` grids (from Quantum ESPRESSO `pp.x` `plot_num = 11`).
       - Explicitly handles QE's electron-energy sign convention:
         `potential_unit="V"` (electrostatic potential `+V` in Volts),
         `potential_unit="qe_ry"` (`pp.x plot_num=11` electron energy `-e V` in Rydberg -> `V = -13.605693 * U_Ry`),
         `potential_unit="qe_eV"` (`-e V` in `eV` -> `V = -U_eV`).
    """
    q = float(charge_state)
    lat = np.asarray(lattice_vectors_angstrom, dtype=np.float64).reshape(3, 3)
    vol_A3 = abs(float(np.linalg.det(lat)))
    inv_lat = np.linalg.inv(lat)

    eps_arr = np.asarray(dielectric_tensor, dtype=np.float64)
    if eps_arr.ndim == 0:
        eps_mat = float(eps_arr) * np.eye(3, dtype=np.float64)
    elif eps_arr.size == 3:
        eps_mat = np.diag(eps_arr.reshape(3))
    else:
        eps_mat = eps_arr.reshape(3, 3)
    eps_mat = 0.5 * (eps_mat + eps_mat.T)

    if abs(q) <= 1.0e-12:
        return {
            "charge_state": 0.0,
            "total_correction_eV": 0.0,
            "lattice_energy_eV": 0.0,
            "alignment_correction_eV": 0.0,
            "potential_alignment_V": 0.0,
            "alignment_std_V": 0.0,
            "effective_isotropic_dielectric": 1.0 / _anisotropic_inverse_dielectric_spherical_average(eps_mat),
            "provenance": ParameterProvenance(
                source="equipoise_native_efnv",
                convention="Freysoldt-Neugebauer-Van de Walle / Kumagai-Oba anisotropic eFNV (q = 0 -> 0 eV)",
                unit="eV",
            ).to_dict(),
        }

    sig = float(gaussian_width_A)
    if sig <= 0.05:
        raise ValueError(f"gaussian_width_A must be > 0.05 A, got {sig}.")

    inv_eps_avg = _anisotropic_inverse_dielectric_spherical_average(eps_mat)
    eps_eff = 1.0 / inv_eps_avg

    # 1. Isolated Gaussian self-energy in anisotropic medium
    e_iso_eV = (_E2_OVER_4PI_EPS0_EV_A * (q * q) / (2.0 * math.sqrt(math.pi) * sig)) * inv_eps_avg

    # 2. Periodic Gaussian energy on reciprocal lattice G != 0
    b_vecs = 2.0 * math.pi * inv_lat.T
    rng_m = np.arange(-int(g_shell_max), int(g_shell_max) + 1, dtype=np.float64)
    m1, m2, m3 = np.meshgrid(rng_m, rng_m, rng_m, indexing="ij")
    m_all = np.stack([m1.reshape(-1), m2.reshape(-1), m3.reshape(-1)], axis=-1)
    nz = np.any(m_all != 0.0, axis=1)
    m_nz = m_all[nz]
    g_vecs = m_nz @ b_vecs  # (N_G, 3)
    g2 = np.sum(g_vecs * g_vecs, axis=1)
    g_eps_g = np.einsum("ni,ij,nj->n", g_vecs, eps_mat, g_vecs)

    # Fourier weight (4pi e^2 / Omega) * exp(-sigma^2 G^2) / (G^T eps G)
    pref_4pi = 4.0 * math.pi * _E2_OVER_4PI_EPS0_EV_A / vol_A3
    e_per_eV = 0.5 * pref_4pi * (q * q) * float(np.sum(np.exp(-(sig * sig) * g2) / g_eps_g))

    # G -> 0 Gaussian-vs-point-charge zero-average shift:
    #   lim_{G->0} (1/2)(4pi e^2 / Omega) q^2 [exp(-sigma^2 G^2) - 1] / (G^T eps G)
    #   = - (2pi e^2 q^2 sigma^2 / Omega) * (1/4pi int dOmega / (u^T eps u)) = -2pi e^2 q^2 sigma^2 inv_eps_avg / Omega
    g0_gauss_shift_eV = 2.0 * math.pi * _E2_OVER_4PI_EPS0_EV_A * (q * q) * (sig * sig) * inv_eps_avg / vol_A3

    r0 = np.asarray(defect_center_cart_A, dtype=np.float64).reshape(3)
    u_pot = str(potential_unit).strip().lower()
    if u_pot in ("v", "volt", "volts"):
        pot_to_V = 1.0
    elif u_pot in ("qe_ry", "ry_electron", "pp_ry"):
        pot_to_V = -_RY_TO_EV
    elif u_pot in ("qe_ev", "ev_electron"):
        pot_to_V = -1.0
    else:
        raise ValueError(f"Unsupported potential_unit {potential_unit!r}; expected 'V', 'qe_ry', or 'qe_eV'.")

    delta_v_align = 0.0
    align_std_v = 0.0
    if defect_potential is not None and bulk_potential is not None:
        v_def_V = pot_to_V * np.asarray(defect_potential, dtype=np.float64)
        v_blk_V = pot_to_V * np.asarray(bulk_potential, dtype=np.float64)
        if v_def_V.shape != v_blk_V.shape:
            raise ValueError(f"Mismatched defect_potential {v_def_V.shape} vs bulk_potential {v_blk_V.shape}.")
        dv_dft = v_def_V - v_blk_V

        if sample_positions_cart_A is not None:
            pts = np.asarray(sample_positions_cart_A, dtype=np.float64).reshape(-1, 3)
            dv_flat = dv_dft.reshape(-1)
        elif dv_dft.ndim == 3:
            nx_p, ny_p, nz_p = dv_dft.shape
            fx = np.arange(nx_p, dtype=np.float64) / float(nx_p)
            fy = np.arange(ny_p, dtype=np.float64) / float(ny_p)
            fz = np.arange(nz_p, dtype=np.float64) / float(nz_p)
            gx, gy, gz = np.meshgrid(fx, fy, fz, indexing="ij")
            pts = np.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], axis=-1) @ lat
            dv_flat = dv_dft.reshape(-1)
        else:
            raise ValueError("Provide sample_positions_cart_A when defect_potential is a 1D atomic-site array.")

        # Minimum-image distances from defect center r0 to select far-field plateau region r >= R_cut
        df = (pts - r0[None, :]) @ inv_lat
        df -= np.round(df)
        dr = df @ lat
        dists = np.linalg.norm(dr, axis=1)
        r_ws = _inscribed_sphere_radius_A(lat)
        r_cut = float(alignment_cutoff_radius_A) if alignment_cutoff_radius_A is not None else (0.65 * r_ws)
        far_mask = dists >= r_cut
        if not np.any(far_mask):
            far_mask = dists >= float(np.quantile(dists, 0.75))

        dr_far = dr[far_mask]
        dv_far = dv_flat[far_mask]
        # Evaluate periodic model potential V_per^model(r_far) [in Volts] at far-field points:
        # V_per(r) = (4pi e^2 / Omega) * q * sum_{G!=0} exp(-0.5 sigma^2 G^2) cos(G . dr) / (G^T eps G)
        v_coeff = pref_4pi * q * np.exp(-0.5 * (sig * sig) * g2) / g_eps_g  # (N_G,)
        phases = np.cos(dr_far @ g_vecs.T)  # (N_far, N_G)
        v_model_far = phases @ v_coeff
        diff_far = dv_far - v_model_far
        delta_v_align = float(np.mean(diff_far))
        align_std_v = float(np.std(diff_far))
        # Note: in full FNV (E_iso - E_per) - q * Delta_V, the +-g0_gauss_shift_eV cancels identically!
        e_lat_report = (e_iso_eV - e_per_eV) + g0_gauss_shift_eV
        e_align_report = -q * delta_v_align - g0_gauss_shift_eV
        e_tot_corr = (e_iso_eV - e_per_eV) - q * delta_v_align
    else:
        # Pure point-charge Madelung lattice correction: E_lat,PC = (E_iso - E_per) + 2*pi*q^2*sigma^2 / (eps * Omega)
        e_lat_report = _point_charge_madelung_eV(lat, eps_mat, q)
        e_align_report = 0.0
        e_tot_corr = e_lat_report

    return {
        "charge_state": q,
        "total_correction_eV": float(e_tot_corr),
        "lattice_energy_eV": float(e_lat_report),
        "alignment_correction_eV": float(e_align_report),
        "potential_alignment_V": float(delta_v_align),
        "alignment_std_V": float(align_std_v),
        "effective_isotropic_dielectric": float(eps_eff),
        "gaussian_width_A": sig,
        "provenance": ParameterProvenance(
            source="equipoise_native_efnv",
            convention=(
                "Anisotropic Kumagai-Oba / FNV electrostatic supercell correction "
                "E_corr = (E_iso - E_per) - q * Delta_V [eV]"
            ),
            reference="Freysoldt et al., PRL 102, 016402 (2009); Kumagai & Oba, PRB 89, 195205 (2014)",
            unit="eV",
        ).to_dict(),
    }


def compute_defect_formation_energies(
    *,
    bulk_energy_eV: float,
    vbm_eV: float,
    band_gap_eV: float,
    charge_state_runs: Mapping[int, Mapping[str, Any]],
    chemical_potentials_eV: Mapping[str, float] | None = None,
    fermi_grid_points: int = 101,
) -> Dict[str, Any]:
    r"""
    Computes charged-defect formation energies `E^f[X^q](E_F)` across `E_F \in [0, E_{\mathrm{gap}}]`
    and extracts all thermodynamic charge-transition levels `\varepsilon(q_1 / q_2)` (in `eV` above
    `E_{\mathrm{VBM}}`) directly from Quantum ESPRESSO supercell DFT energies + `compute_fnv_charge_correction`:

    $$
    E^f[X^q](E_F) = E_{\mathrm{tot}}[X^q] - E_{\mathrm{tot}}[\mathrm{bulk}]
                    - \sum_{\alpha} \Delta n_\alpha \mu_\alpha
                    + q (E_{\mathrm{VBM}} + E_F) + E_{\mathrm{corr}}^{\mathrm{FNV}}(q).
    $$

    Each entry `charge_state_runs[q]` accepts:
      - `"total_energy_eV"` (or `"qe_pw_output"` parsed via `parse_qe_pw_total_energy_eV`),
      - `"delta_atoms"`: optional mapping `{element: delta_n}` (`+1` added, `-1` removed relative to bulk),
      - `"fnv_correction_eV"`: precomputed scalar or dict from `compute_fnv_charge_correction` (default `0.0`).
    """
    if float(band_gap_eV) <= 0.0:
        raise ValueError(f"band_gap_eV must be > 0, got {band_gap_eV}.")
    if not charge_state_runs:
        raise ValueError("charge_state_runs must contain at least one charge state.")

    mu_map = {str(k): float(v) for k, v in (chemical_potentials_eV or {}).items()}
    ef_0_by_q: Dict[int, float] = {}
    per_q_details: Dict[int, Dict[str, float]] = {}

    for q_raw, cfg in sorted(charge_state_runs.items(), key=lambda kv: int(kv[0])):
        q = int(q_raw)
        if "total_energy_eV" in cfg and cfg["total_energy_eV"] is not None:
            e_def = float(cfg["total_energy_eV"])
        elif "qe_pw_output" in cfg and cfg["qe_pw_output"] is not None:
            e_def = float(parse_qe_pw_total_energy_eV(cfg["qe_pw_output"])["total_energy_eV"])
        else:
            raise ValueError(f"charge_state_runs[{q}] must provide 'total_energy_eV' or 'qe_pw_output'.")

        fnv_in = cfg.get("fnv_correction_eV", 0.0)
        e_corr = float(fnv_in["total_correction_eV"]) if isinstance(fnv_in, Mapping) else float(fnv_in)

        chem_term = 0.0
        for el, dn in dict(cfg.get("delta_atoms", {}) or {}).items():
            dn_f = float(dn)
            if not math.isfinite(dn_f):
                raise ValueError(f"Non-finite delta_atoms[{el!r}]={dn!r} in charge state q={q}.")
            if abs(dn_f) > 0.0:
                if str(el) not in mu_map:
                    raise ValueError(f"Missing chemical potential mu[{el!r}] for delta_atoms in charge state q={q}.")
                chem_term += dn_f * mu_map[str(el)]

        # Formation energy at E_F = 0 (at VBM)
        ef0 = (e_def - float(bulk_energy_eV)) - chem_term + float(q) * float(vbm_eV) + e_corr
        ef_0_by_q[q] = ef0
        per_q_details[q] = {
            "E_f_at_vbm_eV": ef0,
            "fnv_correction_eV": e_corr,
            "raw_energy_diff_eV": e_def - float(bulk_energy_eV),
        }

    ef_grid = np.linspace(0.0, float(band_gap_eV), max(2, int(fermi_grid_points)))
    q_sorted = sorted(ef_0_by_q.keys(), reverse=True)  # descending slope q
    curves = {q: ef_0_by_q[q] + float(q) * ef_grid for q in q_sorted}
    hull = np.min(np.stack([curves[q] for q in q_sorted], axis=0), axis=0)
    stable_q_grid = np.array(
        [q_sorted[int(np.argmin([ef_0_by_q[q] + float(q) * x for q in q_sorted]))] for x in ef_grid],
        dtype=np.int64,
    )

    # Exact piecewise-linear lower convex hull intersections for thermodynamic transition levels epsilon(q1/q2)
    transitions: List[Dict[str, Any]] = []
    # Sweep E_F from -inf to +inf along lines y_q(x) = ef0_q + q * x (sorted by decreasing slope q)
    hull_lines: List[Tuple[int, float]] = []  # (q, x_left_intersection)
    for q in q_sorted:
        c_q = ef_0_by_q[q]
        while hull_lines:
            q_prev, x_prev = hull_lines[-1]
            # Intersection of (q_prev, ef0_prev) and (q, c_q): ef0_prev + q_prev * x = c_q + q * x
            x_int = (c_q - ef_0_by_q[q_prev]) / float(q_prev - q)
            if x_int <= x_prev + 1.0e-12:
                hull_lines.pop()
            else:
                hull_lines.append((q, x_int))
                break
        if not hull_lines:
            hull_lines.append((q, -float("inf")))

    for idx_h in range(1, len(hull_lines)):
        q1 = hull_lines[idx_h - 1][0]
        q2, eps_tr = hull_lines[idx_h]
        transitions.append(
            {
                "label": f"({q1:+d}/{q2:+d})",
                "q_high": int(q1),
                "q_low": int(q2),
                "level_above_vbm_eV": float(eps_tr),
                "in_band_gap": bool(0.0 <= eps_tr <= float(band_gap_eV)),
                "formation_energy_at_transition_eV": float(ef_0_by_q[q1] + float(q1) * eps_tr),
            }
        )

    return {
        "band_gap_eV": float(band_gap_eV),
        "vbm_eV": float(vbm_eV),
        "fermi_energy_grid_eV": ef_grid,
        "formation_energies_by_q_eV": curves,
        "lower_hull_eV": hull,
        "stable_charge_state_on_grid": stable_q_grid,
        "charge_state_summary": per_q_details,
        "transition_levels": transitions,
        "in_gap_transition_levels": [t for t in transitions if t["in_band_gap"]],
        "provenance": ParameterProvenance(
            source="equipoise_native_dft_thermodynamics",
            convention="Zhang-Northrup charged-defect formation energy E^f[X^q](E_F) with native anisotropic eFNV",
            reference="Freysoldt et al., Rev. Mod. Phys. 86, 253 (2014)",
            unit="eV",
        ).to_dict(),
    }

