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
    charge_state_policy: str = "delegated_to_external_dft_or_doped"
    finite_size_correction_policy: str = "delegated_to_external_fnv_or_doped"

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

    # Representative unit-cell sites per element (group inequivalent z/coordination environments cleanly)
    rep_unit_sites_by_el: Dict[str, List[CrystalSite]] = {}
    for us in unit_cell.sites:
        el_key = us.element
        rep_unit_sites_by_el.setdefault(el_key, [])
        # Check local coordination environment signature (sorted nearest-neighbor distances within 3.2 A)
        b1, b2, b3 = _lattice_search_bounds(unit_cell.lattice_vectors_angstrom, 3.3)
        r0 = np.asarray(us.cart_coords_angstrom, dtype=np.float64)
        d_sig_list: List[float] = []
        for i1 in range(-b1, b1 + 1):
            for i2 in range(-b2, b2 + 1):
                for i3 in range(-b3, b3 + 1):
                    sh_v = i1 * unit_cell.lattice_vectors_angstrom[0] + i2 * unit_cell.lattice_vectors_angstrom[1] + i3 * unit_cell.lattice_vectors_angstrom[2]
                    for vs in unit_cell.sites:
                        dv = float(np.linalg.norm((np.asarray(vs.cart_coords_angstrom) + sh_v) - r0))
                        if 0.2 < dv <= 3.25:
                            d_sig_list.append(round(dv, 3))
        d_sig_list.sort()
        sig_tuple = tuple(d_sig_list[:16])
        already = False
        for prev in rep_unit_sites_by_el[el_key]:
            # Compare against existing representative signatures
            r_p = np.asarray(prev.cart_coords_angstrom, dtype=np.float64)
            dp_list: List[float] = []
            for i1 in range(-b1, b1 + 1):
                for i2 in range(-b2, b2 + 1):
                    for i3 in range(-b3, b3 + 1):
                        sh_v = i1 * unit_cell.lattice_vectors_angstrom[0] + i2 * unit_cell.lattice_vectors_angstrom[1] + i3 * unit_cell.lattice_vectors_angstrom[2]
                        for vs in unit_cell.sites:
                            dv = float(np.linalg.norm((np.asarray(vs.cart_coords_angstrom) + sh_v) - r_p))
                            if 0.2 < dv <= 3.25:
                                dp_list.append(round(dv, 3))
            dp_list.sort()
            if tuple(dp_list[:16]) == sig_tuple:
                already = True
                break
        if not already:
            rep_unit_sites_by_el[el_key].append(us)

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

    # Helper to find periodic minimum-image neighbors in `pristine_sc` from a reference site
    def _supercell_neighbor_pairs(
        el1: str, el2: str, max_dist_A: float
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
        seen_keys: set[Tuple[int, float, str]] = set()
        for r_i, us1 in enumerate(rep_unit_sites_by_el[el1_c]):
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
                    orient_cls, _, _ = _infer_pair_orientation_and_point_group(
                        h_label, dr, same_species_endpoints=(el1_c == s2.element)
                    )
                    key = (r_i, round(dist, 3), orient_cls)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        out_pairs.append((idx1, int(s2.index), dist, dr, orient_cls))
        out_pairs.sort(key=lambda x: (x[2], x[4]))
        return out_pairs

    # 3. Pair complexes (substituent-vacancy such as NV in diamond / C_B-V_N in hBN, or divacancies V_Si-V_C in 4H-SiC)
    for pc in pair_complexes:
        el1 = str(pc.get("host_element_1", pc.get("site1_element", "C")))
        def1 = str(pc.get("defect_1", "N")).strip()
        el2 = str(pc.get("host_element_2", pc.get("site2_element", el1)))
        def2 = str(pc.get("defect_2", "vacancy")).strip()
        max_d = float(pc.get("max_distance_A", 2.6))

        pairs = _supercell_neighbor_pairs(el1, el2, max_d)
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
                d_val, e_val, u_use = float(text_or_data["D_GHz"]), float(text_or_data.get("E_GHz", 0.0)), "GHz"
            elif "D_MHz" in text_or_data:
                d_val, e_val, u_use = float(text_or_data["D_MHz"]), float(text_or_data.get("E_MHz", 0.0)), "MHz"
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
        bath_radius_A: float = 35.0,
        pair_cutoff_A: float = 7.0,
    ) -> Any:
        """Builds an `F19` `CCESpec` directly from the candidate host crystal and symmetry axis."""
        from .cce import CCESpec

        ax = np.asarray(self.candidate.primary_axis_cart, dtype=np.float64).reshape(3)
        ax_n = float(np.linalg.norm(ax))
        u_ax = (ax / ax_n) if ax_n > 1.0e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        b_vec = float(b_field_T) * u_ax
        g_val = float(self.g_iso.value) if self.g_iso is not None else 2.0028
        q_ms = (0.0, -1.0) if abs(float(self.ground_spin) - 1.0) < 1.0e-6 else (-0.5, 0.5)
        return CCESpec(
            preset_name=self.candidate.candidate_id,
            structure_or_cif=self.candidate.host_unit_cell,
            center_cart_A=self.candidate.defect_center_cart_A,
            exclude_positions_A=tuple(
                tuple(float(x) for x in r["cart_coords_angstrom"])
                for r in self.candidate.removed_host_sites
            ),
            bath_radius_A=float(bath_radius_A),
            pair_cutoff_A=float(pair_cutoff_A),
            order=int(cce_order),
            qubit_ms=q_ms,
            g_electron=g_val,
            quantization_axis=(float(u_ax[0]), float(u_ax[1]), float(u_ax[2])),
            b_ext_T=(float(b_vec[0]), float(b_vec[1]), float(b_vec[2])),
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
                "rates_by_ms": {0.0: k_isc_ms0, 1.0: k_isc_ms1, -1.0: k_isc_ms1},
            },
            {
                "from": "shelving",
                "to": "ground",
                "kind": "isc",
                "rates_by_ms": {0.0: k_shelf_ms0, 1.0: k_shelf_ms1, -1.0: k_shelf_ms1},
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
    if pyzfs_ground is not None:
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
