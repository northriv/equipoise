# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Point-Group & Double-Group Defect Symmetry Screening for Optical & Spin-Selective ISC (`F18`)
=============================================================================================

Screens candidate solid-state spin defects from their crystallographic site point group and
electronic state manifold list (`{}^{2S+1}\Gamma`) using `equipoise.single_ion` (`F3` double-group
spin representations) and `equipoise.symmetry` (`SO(3) \to SU(2)` spin-space lifting):

1. **Optical Electric-Dipole (`E1`) & Magnetic-Dipole (`M1`) Selection Rules**:
   - Evaluates exact finite-group character inner products `\langle \Gamma_i | d_\alpha | \Gamma_f \rangle_G`
     for `\pi` (`z` parallel to primary defect axis), `\sigma` (`(x, y)` perpendicular plane), and
     `3D` isotropic polar vectors, automatically enforcing Laporte inversion-parity selection rules
     in centrosymmetric point groups (`D_{3d}`, `O_h`, `D_{4h}`, `C_{2h}`, `C_i`).

2. **Double-Group / Spin-Orbit (`H_{\mathrm{SO}}`) Spin-Selective Intersystem Crossing (`ISC`)**:
   - Lifts each proper/improper point-group element `O_g \in O(3)` to the axial spin rotation
     `R_g = (\det O_g) O_g \in SO(3)` and exact `SU(2)` spin-`S` unitary `D^{(S)}(R_g)` (consistent
     across both integer `S = 1 \leftrightarrow 0` and half-integer `S = 3/2 \leftrightarrow 1/2`
     double-group representations, reusing `_so3_to_su2_spin_half` from `equipoise.symmetry` and
     `spin_matrices` from `equipoise.single_ion`).
   - Partitions spin manifolds into zero-field `|m_s|` sublevels (when preserved by the point group)
     and checks whether first-order `H_{\mathrm{SO}}` (`|\Delta S| \le 1`, total spin-orbit symmetry
     invariant) connects distinct `|m_s|` sublevels differentially to intermediate shelving states
     (differential `ISC`, the necessary symmetry condition for optical spin polarization and ODMR
     contrast). Also diagnoses vibronic (`\Gamma_{\mathrm{vib}}` Jahn-Teller / pseudo-JT) assisted
     pathways when optional phonon irreps are supplied.

3. **Strict Epistemic Binary Verdict (`"excluded"` vs `"candidate_possible"`)**:
   - Symmetry allowability is a **necessary** condition for spin-selective ODMR contrast, never a
     sufficient guarantee of large branching ratios or quantum yield (§4 `F18`). Verdicts are strictly
     `"excluded"` or `"candidate_possible"` (never `"good"` or `"high_contrast"`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .single_ion import spin_matrices
from .symmetry import _so3_to_su2_spin_half


# ============================================================================
# 1. Exact O(3) Point-Group Elements & Irreducible Character Tables
# ============================================================================


def _rot_z(deg: float) -> np.ndarray:
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_axis(axis: Sequence[float], deg: float) -> np.ndarray:
    n = np.asarray(axis, dtype=np.float64).reshape(3)
    n = n / float(np.linalg.norm(n))
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    k = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]], dtype=np.float64)
    return c * np.eye(3) + (1.0 - c) * np.outer(n, n) + s * k


def _refl_normal(normal: Sequence[float]) -> np.ndarray:
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    n = n / float(np.linalg.norm(n))
    return np.eye(3) - 2.0 * np.outer(n, n)


def _generate_matrix_group(generators: Sequence[np.ndarray], tol: float = 1.0e-9) -> List[np.ndarray]:
    """Closes a finite subgroup of `O(3)` from `generators` by breadth-first multiplication."""
    elems: List[np.ndarray] = [np.eye(3, dtype=np.float64)]
    queue: List[np.ndarray] = [np.eye(3, dtype=np.float64)]
    gens = [np.asarray(g, dtype=np.float64).reshape(3, 3) for g in generators]
    while queue:
        cur = queue.pop(0)
        for g in gens:
            prod = cur @ g
            if not any(float(np.max(np.abs(prod - e))) <= tol for e in elems):
                elems.append(prod)
                queue.append(prod)
            if len(elems) > 120:
                raise RuntimeError("Point-group closure exceeded 120 elements; check generators.")
    return elems


@dataclass(frozen=True)
class PointGroupTable:
    name: str
    elements_o3: Tuple[np.ndarray, ...]
    irreps: Mapping[str, np.ndarray]  # irrep_name -> complex128 character vector of length |G|
    centrosymmetric: bool
    axial_z_preserved: bool  # True if every O_g maps z -> +-z (splits |m_s| sublevels at B=0)


def _build_point_group_table(name: str) -> PointGroupTable:
    key = str(name).strip()
    k_low = key.lower().replace("_", "").replace("-", "")

    inv3 = -np.eye(3, dtype=np.float64)
    sig_xz = _refl_normal((0.0, 1.0, 0.0))  # y -> -y (vertical mirror containing z and x)
    sig_yz = _refl_normal((1.0, 0.0, 0.0))  # x -> -x
    sig_xy = _refl_normal((0.0, 0.0, 1.0))  # z -> -z (horizontal mirror)
    c2_x = _rot_axis((1.0, 0.0, 0.0), 180.0)
    c2_y = _rot_axis((0.0, 1.0, 0.0), 180.0)
    c2_z = _rot_z(180.0)
    c3_z = _rot_z(120.0)
    c4_z = _rot_z(90.0)

    if k_low == "c3v":
        # Elements: E, C3+, C3-, 3 sigma_v
        elems = _generate_matrix_group([c3_z, sig_xz])
        # Classify each element by (det, trace)
        chars: Dict[str, List[complex]] = {"A1": [], "A2": [], "E": []}
        for g in elems:
            det = round(float(np.linalg.det(g)))
            tr = float(np.trace(g))
            if det > 0 and abs(tr - 3.0) < 1e-6:  # E
                chars["A1"].append(1.0); chars["A2"].append(1.0); chars["E"].append(2.0)
            elif det > 0:  # 2 C3 (trace = 0)
                chars["A1"].append(1.0); chars["A2"].append(1.0); chars["E"].append(-1.0)
            else:  # 3 sigma_v (det = -1, trace = 1)
                chars["A1"].append(1.0); chars["A2"].append(-1.0); chars["E"].append(0.0)
        canon = "C3v"

    elif k_low == "c3":
        elems = [np.eye(3), c3_z, c3_z @ c3_z]
        # "E" is the real pair E_+ (+) E_- of complex-conjugate 1D irreps (character norm 2, not 1);
        # `_decompose_character` divides by each entry's norm, so a real pair is counted once.
        chars = {
            "A": [1.0, 1.0, 1.0],
            "E": [2.0, -1.0, -1.0],
        }
        canon = "C3"

    elif k_low == "d3d":
        # D3d = C3v x C_i (|G| = 12)
        c3v_t = _build_point_group_table("C3v")
        elems = list(c3v_t.elements_o3) + [inv3 @ g for g in c3v_t.elements_o3]
        # The C3v sigma_v become sigma_d, and i * sigma_d = C2'. An odd irrep built from C3v A1 has
        # chi(sigma_d) = +1, chi(C2') = -1: that is Mulliken A2u (z), so the A labels swap on the odd side.
        odd_name = {"A1": "A2", "A2": "A1", "E": "E"}
        chars = {}
        for base_ir, c_vec in c3v_t.irreps.items():
            chars[f"{base_ir}g"] = list(c_vec) + list(c_vec)
            chars[f"{odd_name[base_ir]}u"] = list(c_vec) + [-x for x in c_vec]
        canon = "D3d"

    elif k_low == "d3h":
        # D3h = C3v x C_s(sigma_h) (|G| = 12): V_B^- in hBN!
        c3v_t = _build_point_group_table("C3v")
        elems = list(c3v_t.elements_o3) + [sig_xy @ g for g in c3v_t.elements_o3]
        # sigma_h * sigma_v = C2'. An odd irrep built from C3v A1 has chi(sigma_v) = +1, chi(C2') = -1:
        # that is Mulliken A2" (z), so the A labels swap on the double-primed side.
        odd_name = {"A1": "A2", "A2": "A1", "E": "E"}
        chars = {}
        for base_ir, c_vec in c3v_t.irreps.items():
            chars[f"{base_ir}'"] = list(c_vec) + list(c_vec)
            chars[f'{odd_name[base_ir]}"'] = list(c_vec) + [-x for x in c_vec]
        canon = "D3h"

    elif k_low == "c2v":
        # Elements: E, C2(z), sigma_v(xz), sigma_v'(yz)
        elems = [np.eye(3), c2_z, sig_xz, sig_yz]
        chars = {
            "A1": [1.0, 1.0, 1.0, 1.0],
            "A2": [1.0, 1.0, -1.0, -1.0],
            "B1": [1.0, -1.0, 1.0, -1.0],  # x
            "B2": [1.0, -1.0, -1.0, 1.0],  # y
        }
        canon = "C2v"

    elif k_low == "c2h":
        elems = [np.eye(3), c2_z, inv3, sig_xy]
        chars = {
            "Ag": [1.0, 1.0, 1.0, 1.0],
            "Bg": [1.0, -1.0, 1.0, -1.0],
            "Au": [1.0, 1.0, -1.0, -1.0],
            "Bu": [1.0, -1.0, -1.0, 1.0],
        }
        canon = "C2h"

    elif k_low in ("cs", "c1h"):
        # Mirror plane sigma_xz (y -> -y)
        elems = [np.eye(3), sig_xz]
        chars = {"A'": [1.0, 1.0], 'A"': [1.0, -1.0]}
        canon = "Cs"

    elif k_low in ("ci", "s2"):
        elems = [np.eye(3), inv3]
        chars = {"Ag": [1.0, 1.0], "Au": [1.0, -1.0]}
        canon = "Ci"

    elif k_low == "d2d":
        # S4 around z = sig_xy @ C4_z, plus C2_x
        s4_z = sig_xy @ c4_z
        elems = _generate_matrix_group([s4_z, c2_x])
        chars = {"A1": [], "A2": [], "B1": [], "B2": [], "E": []}
        for g in elems:
            det = round(float(np.linalg.det(g)))
            tr = round(float(np.trace(g)), 6)
            gzz = round(float(g[2, 2]), 6)
            if det > 0 and abs(tr - 3.0) < 1e-5:  # E
                chars["A1"].append(1); chars["A2"].append(1); chars["B1"].append(1); chars["B2"].append(1); chars["E"].append(2)
            elif det > 0 and abs(gzz - 1.0) < 1e-5:  # C2(z)
                chars["A1"].append(1); chars["A2"].append(1); chars["B1"].append(1); chars["B2"].append(1); chars["E"].append(-2)
            elif det > 0:  # 2 C2' (x, y)
                chars["A1"].append(1); chars["A2"].append(-1); chars["B1"].append(1); chars["B2"].append(-1); chars["E"].append(0)
            elif det < 0 and abs(gzz + 1.0) < 1e-5:  # 2 S4
                chars["A1"].append(1); chars["A2"].append(1); chars["B1"].append(-1); chars["B2"].append(-1); chars["E"].append(0)
            else:  # 2 sigma_d
                chars["A1"].append(1); chars["A2"].append(-1); chars["B1"].append(-1); chars["B2"].append(1); chars["E"].append(0)
        canon = "D2d"

    elif k_low == "c4v":
        elems = _generate_matrix_group([c4_z, sig_xz])
        chars = {"A1": [], "A2": [], "B1": [], "B2": [], "E": []}
        for g in elems:
            det = round(float(np.linalg.det(g)))
            tr = round(float(np.trace(g)), 6)
            if det > 0 and abs(tr - 3.0) < 1e-5:  # E
                chars["A1"].append(1); chars["A2"].append(1); chars["B1"].append(1); chars["B2"].append(1); chars["E"].append(2)
            elif det > 0 and abs(tr + 1.0) < 1e-5:  # C2(z)
                chars["A1"].append(1); chars["A2"].append(1); chars["B1"].append(1); chars["B2"].append(1); chars["E"].append(-2)
            elif det > 0:  # 2 C4(z) (tr = 1)
                chars["A1"].append(1); chars["A2"].append(1); chars["B1"].append(-1); chars["B2"].append(-1); chars["E"].append(0)
            elif abs(float(g[0, 0])) > 0.9 or abs(float(g[1, 1])) > 0.9:  # 2 sigma_v (xz, yz)
                chars["A1"].append(1); chars["A2"].append(-1); chars["B1"].append(1); chars["B2"].append(-1); chars["E"].append(0)
            else:  # 2 sigma_d
                chars["A1"].append(1); chars["A2"].append(-1); chars["B1"].append(-1); chars["B2"].append(1); chars["E"].append(0)
        canon = "C4v"

    elif k_low == "td":
        # Tetrahedral Td (|G| = 24): generated by S4(z) = sig_xy @ C4_z and C3([111])
        s4_z = sig_xy @ c4_z
        c3_111 = _rot_axis((1.0, 1.0, 1.0), 120.0)
        elems = _generate_matrix_group([s4_z, c3_111])
        chars = {"A1": [], "A2": [], "E": [], "T1": [], "T2": []}
        for g in elems:
            det = round(float(np.linalg.det(g)))
            tr = round(float(np.trace(g)), 6)
            # Polar vector (x,y,z) is T2 in Td -> chi_T2(g) = Tr(g), chi_T1(g) = det(g) * Tr(g)!
            chars["T2"].append(tr)
            chars["T1"].append(det * tr)
            chars["A1"].append(1.0)
            chars["A2"].append(float(det))
            if abs(tr - 3.0) < 1e-5:  # E
                chars["E"].append(2.0)
            elif det > 0 and abs(tr) < 1e-5:  # 8 C3
                chars["E"].append(-1.0)
            elif det > 0 and abs(tr + 1.0) < 1e-5:  # 3 C2
                chars["E"].append(2.0)
            else:  # 6 S4 (tr=-1) and 6 sigma_d (tr=+1)
                chars["E"].append(0.0)
        canon = "Td"

    elif k_low == "oh":
        td_t = _build_point_group_table("Td")
        # In Oh = O x C_i: recover proper rotations O = {det(g)*g for g in Td}, then x {I, -I}
        o_proper = [float(round(float(np.linalg.det(g)))) * g for g in td_t.elements_o3]
        elems = o_proper + [inv3 @ g for g in o_proper]
        # In proper group O, T1 is vector Tr(R), A2 has det_Td sign
        o_chars: Dict[str, List[complex]] = {"A1": [], "A2": [], "E": [], "T1": [], "T2": []}
        for idx_g, r_mat in enumerate(o_proper):
            s_sign = float(np.real(td_t.irreps["A2"][idx_g]))  # +1 on E,C3,C2_axis; -1 on C4,C2_diag
            tr_r = float(np.trace(r_mat))
            o_chars["A1"].append(1.0)
            o_chars["A2"].append(s_sign)
            o_chars["E"].append(td_t.irreps["E"][idx_g])
            o_chars["T1"].append(tr_r)
            o_chars["T2"].append(s_sign * tr_r)
        chars = {}
        for ir_nm, cv in o_chars.items():
            chars[f"{ir_nm}g"] = list(cv) + list(cv)
            chars[f"{ir_nm}u"] = list(cv) + [-x for x in cv]
        canon = "Oh"

    else:
        raise ValueError(
            f"Unsupported defect point group {name!r}; supported: "
            "'C3v', 'C3', 'D3d', 'D3h', 'C2v', 'C2h', 'D2d', 'C4v', 'Td', 'Oh', 'Cs', 'Ci'."
        )

    has_inv = any(float(np.max(np.abs(g - inv3))) <= 1.0e-7 for g in elems)
    z_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_pres = all(float(np.linalg.norm(np.cross(g @ z_vec, z_vec))) <= 1.0e-7 for g in elems)
    return PointGroupTable(
        name=canon,
        elements_o3=tuple(elems),
        irreps={k: np.asarray(v, dtype=np.complex128) for k, v in chars.items()},
        centrosymmetric=has_inv,
        axial_z_preserved=z_pres,
    )


_PG_CACHE: Dict[str, PointGroupTable] = {}


def get_point_group_table(name: str) -> PointGroupTable:
    key = str(name).strip().lower().replace("_", "").replace("-", "")
    if key not in _PG_CACHE:
        _PG_CACHE[key] = _build_point_group_table(name)
    return _PG_CACHE[key]


# ============================================================================
# 2. Electronic State Parsing, Spin-Sublevel SU(2) Lifting & Selection Rules
# ============================================================================


@dataclass(frozen=True)
class DefectManifoldSpec:
    """Electronic state manifold `{}^{2S+1}\\Gamma` on a defect site (`F18`)."""

    label: str
    spin: float
    irrep: str
    role: str = "intermediate"  # "ground", "excited", or "intermediate" / "shelving"
    energy_eV: float | None = None


def parse_term_symbol(
    term: str | Mapping[str, Any] | DefectManifoldSpec,
    *,
    default_role: str = "intermediate",
) -> DefectManifoldSpec:
    """
    Parses a spectroscopic defect state such as `'3A2'`, `'^3E'`, `'1A1'`, `'4A2g'`, `'2E\"'`, or a
    dictionary `{"label": "3A2", "spin": 1.0, "irrep": "A2", "role": "ground"}`.
    """
    if isinstance(term, DefectManifoldSpec):
        return term
    if isinstance(term, Mapping):
        if "spin" in term and "irrep" in term:
            sp_v = float(term["spin"])
            ir_v = str(term["irrep"]).strip()
            lbl = str(term.get("label", f"{int(round(2 * sp_v + 1))}{ir_v}"))
            return DefectManifoldSpec(
                label=lbl,
                spin=sp_v,
                irrep=ir_v,
                role=str(term.get("role", default_role)),
                energy_eV=float(term["energy_eV"]) if term.get("energy_eV") is not None else None,
            )
        raw_s = str(term.get("term", term.get("label", "")))
        parsed = parse_term_symbol(raw_s, default_role=str(term.get("role", default_role)))
        return DefectManifoldSpec(
            label=str(term.get("label", parsed.label)),
            spin=parsed.spin,
            irrep=parsed.irrep,
            role=str(term.get("role", default_role)),
            energy_eV=float(term["energy_eV"]) if term.get("energy_eV") is not None else None,
        )

    s = str(term).strip().lstrip("^")
    m = re.match(r"^(\d+)\s*([A-Za-z][A-Za-z0-9'\"_]*)$", s)
    if not m:
        raise ValueError(
            f"Could not parse defect state term symbol {term!r}; expected forms like '3A2', '^3E', '1A1', '4A2g'."
        )
    mult = int(m.group(1))
    if mult < 1:
        raise ValueError(f"Spin multiplicity 2S+1 must be >= 1 in {term!r}.")
    ir_clean = m.group(2).replace("_", "")
    return DefectManifoldSpec(
        label=f"{mult}{ir_clean}",
        spin=0.5 * (mult - 1),
        irrep=ir_clean,
        role=default_role,
    )


def _match_irrep_key(pg: PointGroupTable, irrep: str) -> str:
    s = str(irrep).strip().replace("_", "")
    if s in pg.irreps:
        return s
    for k in pg.irreps.keys():
        if k.lower() == s.lower():
            return k
    raise KeyError(f"Irrep {irrep!r} not found in point group {pg.name}; available: {list(pg.irreps.keys())}.")


def _decompose_character(pg: PointGroupTable, chi: np.ndarray) -> Dict[str, int]:
    """
    Decomposes a character vector `chi` into the entries of `pg.irreps` by group orthogonality,
    `m_i = <chi_i, chi> / <chi_i, chi_i>`. The norm `<chi_i, chi_i>` is 1 for an irrep and 2 for a real pair
    of complex-conjugate 1D irreps (the `E` of `C3`). The result is checked by reconstruction:
    `sum_i m_i chi_i` must equal `chi`, otherwise `ValueError` (e.g. a double-group character).
    """
    n_g = float(len(pg.elements_o3))
    chi_arr = np.asarray(chi, dtype=np.complex128)
    out: Dict[str, int] = {}
    recon = np.zeros_like(chi_arr)
    for ir_name, ir_chi in pg.irreps.items():
        ir_arr = np.asarray(ir_chi, dtype=np.complex128)
        norm = float(np.real(np.sum(np.conj(ir_arr) * ir_arr))) / n_g
        mult_c = np.sum(np.conj(ir_arr) * chi_arr) / n_g / norm
        mult = int(round(float(np.real(mult_c))))
        if mult > 0:
            out[ir_name] = mult
            recon += mult * ir_arr
    if not np.allclose(recon, chi_arr, atol=1e-8):
        raise ValueError(f"character {np.round(chi_arr, 6)} is not a sum of the {pg.name} table entries")
    return out


def _spin_representation_matrices(pg: PointGroupTable, spin_s: float) -> List[np.ndarray]:
    """
    Constructs the `(2S + 1) x (2S + 1)` unitary spin representation `D^{(S)}(R_g)` for every
    `O_g in pg.elements_o3` using the axial rotation `R_g = det(O_g) * O_g in SO(3)` and
    `_so3_to_su2_spin_half(R_g)` from `equipoise.symmetry` + `spin_matrices(S)` from `equipoise.single_ion`.
    """
    two_s = int(round(2.0 * float(spin_s)))
    if two_s == 0:
        return [np.ones((1, 1), dtype=np.complex128) for _ in pg.elements_o3]
    if two_s == 1:
        # Direct SU(2) fundamental lift from equipoise.symmetry
        return [_so3_to_su2_spin_half(float(round(float(np.linalg.det(g)))) * g) for g in pg.elements_o3]

    s_ops = spin_matrices(0.5 * two_s)
    sx, sy, sz = s_ops["Sx"], s_ops["Sy"], s_ops["Sz"]
    out: List[np.ndarray] = []
    for g in pg.elements_o3:
        r_ax = float(round(float(np.linalg.det(g)))) * g
        # Extract exact SU(2) axis-angle from _so3_to_su2_spin_half(r_ax) = cos(th/2) I - i sin(th/2) (n . sigma)
        u2 = _so3_to_su2_spin_half(r_ax)
        c_half = max(-1.0, min(1.0, float(np.real(0.5 * np.trace(u2)))))
        s_half_nx = float(np.imag(-0.5 * (u2[0, 1] + u2[1, 0])))
        s_half_ny = float(np.real(0.5 * (u2[1, 0] - u2[0, 1])))
        s_half_nz = float(np.imag(-0.5 * (u2[0, 0] - u2[1, 1])))
        sh_norm = math.sqrt(s_half_nx ** 2 + s_half_ny ** 2 + s_half_nz ** 2)
        if sh_norm <= 1.0e-12:
            out.append(np.eye(two_s + 1, dtype=np.complex128))
            continue
        theta = 2.0 * math.atan2(sh_norm, c_half)
        nx, ny, nz = s_half_nx / sh_norm, s_half_ny / sh_norm, s_half_nz / sh_norm
        gen = nx * sx + ny * sy + nz * sz
        evals, evecs = np.linalg.eigh(0.5 * (gen + gen.conj().T))
        d_mat = (evecs * np.exp(-1.0j * theta * evals)[None, :]) @ evecs.conj().T
        out.append(d_mat)
    return out


def _partition_spin_sublevels(pg: PointGroupTable, spin_s: float) -> List[Dict[str, Any]]:
    """
    Partitions the `2S + 1` spin basis `{|m_s = +S>, ..., |m_s = -S>}` into point-group-invariant
    zero-field `|m_s|` submanifolds and computes each submanifold's exact spin character vector `chi_spin(g)`.
    """
    two_s = int(round(2.0 * float(spin_s)))
    dim = two_s + 1
    d_mats = _spin_representation_matrices(pg, spin_s)
    # spin_matrices(S) orders basis descending: m_s = +S, S-1, ..., -S
    ms_vals = [0.5 * (two_s - 2 * idx) for idx in range(dim)]

    if two_s == 0:
        return [
            {
                "sublevel": "ms=0",
                "ms_values": [0.0],
                "indices": [0],
                "chi_spin": np.ones(len(pg.elements_o3), dtype=np.complex128),
            }
        ]

    if pg.axial_z_preserved:
        # Group states by |m_s| ascending (e.g. ms=0, ms=+-1 for S=1; |ms|=1/2, |ms|=3/2 for S=3/2)
        abs_groups: Dict[int, List[int]] = {}
        for idx, mv in enumerate(ms_vals):
            abs_two_m = int(round(abs(2.0 * mv)))
            abs_groups.setdefault(abs_two_m, []).append(idx)
        sublevels: List[Dict[str, Any]] = []
        for abs_2m in sorted(abs_groups.keys()):
            idxs = abs_groups[abs_2m]
            if abs_2m == 0:
                lbl = "ms=0"
            elif abs_2m % 2 == 0:
                lbl = f"ms=+-{abs_2m // 2}"
            else:
                lbl = f"ms=+-{abs_2m}/2"
            chi_sub = np.array(
                [np.trace(dm[np.ix_(idxs, idxs)]) for dm in d_mats],
                dtype=np.complex128,
            )
            sublevels.append(
                {
                    "sublevel": lbl,
                    "ms_values": [ms_vals[i] for i in idxs],
                    "indices": idxs,
                    "chi_spin": chi_sub,
                }
            )
        return sublevels

    # Non-axial cubic group (Td, Oh): full (2S+1)-dimensional manifold is unsplit at zero field!
    chi_all = np.array([np.trace(dm) for dm in d_mats], dtype=np.complex128)
    return [
        {
            "sublevel": f"unsplit_S={spin_s:g}",
            "ms_values": ms_vals,
            "indices": list(range(dim)),
            "chi_spin": chi_all,
        }
    ]


# ============================================================================
# 3. Main Defect Symmetry Screener (`screen_defect_symmetry`) & Presets
# ============================================================================


def screen_defect_symmetry(
    point_group: str,
    manifolds: Sequence[str | Mapping[str, Any] | DefectManifoldSpec],
    *,
    vibronic_irreps: Sequence[str] = (),
) -> Dict[str, Any]:
    """
    Evaluates optical `E1`/`M1` selection rules and first-order spin-orbit (`H_SO`) spin-selective
    `ISC` pathways for a defect in `point_group`, returning a strictly binary verdict
    `"excluded"` vs `"candidate_possible"` (`F18`).
    """
    pg = get_point_group_table(point_group)
    parsed_states: List[DefectManifoldSpec] = []
    for idx_m, item in enumerate(manifolds):
        def_role = "ground" if idx_m == 0 else ("excited" if idx_m == 1 else "intermediate")
        st = parse_term_symbol(item, default_role=def_role)
        # Validate irrep against pg
        canon_ir = _match_irrep_key(pg, st.irrep)
        parsed_states.append(
            DefectManifoldSpec(
                label=st.label,
                spin=st.spin,
                irrep=canon_ir,
                role=st.role,
                energy_eV=st.energy_eV,
            )
        )

    if len(parsed_states) < 2:
        raise ValueError("screen_defect_symmetry requires at least 2 manifolds (ground and excited).")

    ground_states = [s for s in parsed_states if s.role == "ground"]
    if not ground_states:
        ground_states = [parsed_states[0]]
    gnd = ground_states[0]

    if not any(isinstance(m, (Mapping, DefectManifoldSpec)) for m in manifolds):
        # Terms given by symbol only: the excited state of the optical cycle is the first one with the spin of the ground state
        first = next((s for s in parsed_states if s is not gnd and abs(s.spin - gnd.spin) < 1.0e-9), None)
        if first is not None:
            parsed_states = [
                s if s is gnd else replace(s, role="excited" if s is first else "intermediate") for s in parsed_states
            ]
    vib_keys = [_match_irrep_key(pg, vir) for vir in vibronic_irreps]
    n_g = float(len(pg.elements_o3))

    # Polar vector (E1) characters and axial vector (M1) characters on G
    chi_e1_xyz = np.array([np.trace(g) for g in pg.elements_o3], dtype=np.complex128)
    chi_e1_z = np.array([g[2, 2] for g in pg.elements_o3], dtype=np.complex128)
    chi_e1_xy = np.array([g[0, 0] + g[1, 1] for g in pg.elements_o3], dtype=np.complex128)
    chi_m1_xyz = np.array(
        [float(round(float(np.linalg.det(g)))) * np.trace(g) for g in pg.elements_o3],
        dtype=np.complex128,
    )

    # 1. Optical transitions between spin-matched manifolds (Delta S == 0)
    optical_transitions: List[Dict[str, Any]] = []
    has_allowed_ground_optical = False
    for i in range(len(parsed_states)):
        for j in range(i + 1, len(parsed_states)):
            si, sj = parsed_states[i], parsed_states[j]
            if abs(si.spin - sj.spin) > 1.0e-9:
                continue
            ci = pg.irreps[si.irrep]
            cj = pg.irreps[sj.irrep]
            ov_xyz = int(round(float(np.real(np.sum(np.conj(ci) * chi_e1_xyz * cj) / n_g))))
            if pg.axial_z_preserved:
                ov_pi = int(round(float(np.real(np.sum(np.conj(ci) * chi_e1_z * cj) / n_g))))
                ov_sig = int(round(float(np.real(np.sum(np.conj(ci) * chi_e1_xy * cj) / n_g))))
            else:
                ov_pi = ov_xyz
                ov_sig = ov_xyz
            ov_m1 = int(round(float(np.real(np.sum(np.conj(ci) * chi_m1_xyz * cj) / n_g))))

            pols: List[str] = []
            if pg.axial_z_preserved:
                if ov_pi > 0:
                    pols.append("pi_z")
                if ov_sig > 0:
                    pols.append("sigma_xy")
            elif ov_xyz > 0:
                pols.append("isotropic_xyz")

            e1_ok = ov_xyz > 0
            if e1_ok and (si.label == gnd.label or sj.label == gnd.label) and ("excited" in (si.role, sj.role) or len(parsed_states) == 2):
                has_allowed_ground_optical = True

            optical_transitions.append(
                {
                    "initial": si.label,
                    "final": sj.label,
                    "spin_conserving": True,
                    "E1_allowed": bool(e1_ok),
                    "allowed_polarizations": pols,
                    "E1_pi_multiplicity": ov_pi,
                    "E1_sigma_multiplicity": ov_sig,
                    "M1_allowed": bool(ov_m1 > 0),
                    "parity_forbidden": bool(pg.centrosymmetric and not e1_ok and si.irrep[-1] == sj.irrep[-1]),
                }
            )

    # 2. Spin-sublevel fine-structure & first-order H_SO ISC pathways (|Delta S| == 1)
    sublevels_by_state: Dict[str, List[Dict[str, Any]]] = {}
    fine_structure_table: Dict[str, List[Dict[str, Any]]] = {}
    for st in parsed_states:
        subs = _partition_spin_sublevels(pg, st.spin)
        sublevels_by_state[st.label] = subs
        c_orb = pg.irreps[st.irrep]
        fs_rows: List[Dict[str, Any]] = []
        for sb in subs:
            chi_tot = c_orb * sb["chi_spin"]
            ir_decomp = _decompose_character(pg, chi_tot) if int(round(2.0 * st.spin)) % 2 == 0 else {}
            fs_rows.append(
                {
                    "sublevel": sb["sublevel"],
                    "ms_values": sb["ms_values"],
                    "spin_orbit_irreps": ir_decomp,
                }
            )
        fine_structure_table[st.label] = fs_rows

    isc_pathways: List[Dict[str, Any]] = []
    any_spin_selective_isc = False
    for i in range(len(parsed_states)):
        for j in range(len(parsed_states)):
            if i == j:
                continue
            si, sj = parsed_states[i], parsed_states[j]
            # Standard electronic ISC changes spin multiplicity by |Delta S| == 1
            if abs(abs(si.spin - sj.spin) - 1.0) > 1.0e-9:
                continue
            # Keep directed canonical ordering: excited -> intermediate, intermediate -> ground, or higher -> lower index
            rank_role = {"excited": 0, "intermediate": 1, "shelving": 1, "ground": 2}
            ri = rank_role.get(si.role, 1)
            rj = rank_role.get(sj.role, 1)
            if (ri > rj) or (ri == rj and i > j):
                continue

            ci = pg.irreps[si.irrep]
            cj = pg.irreps[sj.irrep]
            subs_i = sublevels_by_state[si.label]
            subs_j = sublevels_by_state[sj.label]

            channel_rows: List[Dict[str, Any]] = []
            high_spin_side_sublevels: Dict[str, bool] = {}
            high_spin_vibronic_sublevels: Dict[str, bool] = {}
            high_is_i = si.spin > sj.spin

            for sbi in subs_i:
                for sbj in subs_j:
                    # Exact single- & double-group SOC matrix-element multiplicity:
                    # (1 / |G|) sum_{g in G} (chi_orb_i * chi_spin_i)^* (chi_orb_j * chi_spin_j)
                    ov_soc = int(
                        round(
                            float(
                                np.real(
                                    np.sum(np.conj(ci * sbi["chi_spin"]) * (cj * sbj["chi_spin"])) / n_g
                                )
                            )
                        )
                    )
                    e_allowed = ov_soc > 0
                    vib_enabled_by: List[str] = []
                    for vk in vib_keys:
                        cv = pg.irreps[vk]
                        ov_v = int(
                            round(
                                float(
                                    np.real(
                                        np.sum(np.conj(ci * sbi["chi_spin"]) * cv * (cj * sbj["chi_spin"])) / n_g
                                    )
                                )
                            )
                        )
                        if ov_v > 0:
                            vib_enabled_by.append(vk)

                    hs_lbl = sbi["sublevel"] if high_is_i else sbj["sublevel"]
                    high_spin_side_sublevels[hs_lbl] = high_spin_side_sublevels.get(hs_lbl, False) or e_allowed
                    high_spin_vibronic_sublevels[hs_lbl] = (
                        high_spin_vibronic_sublevels.get(hs_lbl, False) or e_allowed or bool(vib_enabled_by)
                    )
                    channel_rows.append(
                        {
                            "from_sublevel": sbi["sublevel"],
                            "to_sublevel": sbj["sublevel"],
                            "first_order_soc_allowed": e_allowed,
                            "soc_coupling_multiplicity": ov_soc,
                            "vibronic_soc_modes": vib_enabled_by,
                        }
                    )

            # Differential spin selectivity: at least one |m_s| sublevel has first-order electronic SOC
            # allowed while another |m_s| sublevel is first-order electronic SOC forbidden (or distinct
            # coupling multiplicities across >= 2 zero-field sublevels)!
            vals_e = list(high_spin_side_sublevels.values())
            electronic_selective = (len(vals_e) >= 2) and (True in vals_e) and (False in vals_e)
            # Also check if multiple sublevels exist and at least one SOC channel (electronic or vibronic) opens
            any_soc_open = (True in vals_e) or (True in high_spin_vibronic_sublevels.values())
            sublevel_split_and_distinct = False
            if len(high_spin_side_sublevels) >= 2 and any_soc_open:
                # Compare tuple of multiplicities per high-spin sublevel
                mult_sig: Dict[str, Tuple[int, ...]] = {}
                for cr in channel_rows:
                    hl = cr["from_sublevel"] if high_is_i else cr["to_sublevel"]
                    mult_sig[hl] = mult_sig.get(hl, ()) + (int(cr["soc_coupling_multiplicity"]),)
                # Equal multiplicities do not make two rates equal: sublevels that zero-field splitting separates are not
                # related by symmetry, so an open channel is enough for them to differ (e.g. S = 3/2 in C2v, Cs, Ci)
                sublevel_split_and_distinct = len(mult_sig) >= 2

            is_spin_selective = bool(electronic_selective or sublevel_split_and_distinct)
            if is_spin_selective:
                any_spin_selective_isc = True

            isc_pathways.append(
                {
                    "from": si.label,
                    "to": sj.label,
                    "spin_selective_first_order_soc": electronic_selective,
                    "spin_selective_symmetry": is_spin_selective,
                    "high_spin_sublevel_allowability": high_spin_side_sublevels,
                    "channels": channel_rows,
                }
            )

    # 3. Binary Epistemic Exclusion Verdict ("excluded" vs "candidate_possible")
    exclusion_reasons: List[str] = []
    if gnd.spin < 0.5 - 1.0e-9:
        exclusion_reasons.append(f"Ground manifold {gnd.label} has spin S = 0 (no magnetic sublevels for ODMR).")
    if len(sublevels_by_state[gnd.label]) < 2 and gnd.spin >= 1.0 - 1.0e-9:
        exclusion_reasons.append(
            f"Point group {pg.name} preserves cubic isotropy (zero axial ZFS splitting on {gnd.label}; "
            "m_s sublevels are symmetry-equivalent without strain or external field)."
        )
    if not has_allowed_ground_optical:
        exclusion_reasons.append(
            f"No electric-dipole (E1) optical transition is symmetry-allowed out of ground state {gnd.label} in {pg.name}."
        )
    if not any_spin_selective_isc:
        exclusion_reasons.append(
            "No spin-selective first-order spin-orbit (H_SO) intersystem-crossing pathway connects distinct |m_s| sublevels."
        )

    verdict = "excluded" if exclusion_reasons else "candidate_possible"

    return {
        "point_group": pg.name,
        "centrosymmetric": pg.centrosymmetric,
        "axial_z_preserved": pg.axial_z_preserved,
        "manifolds": [
            {"label": s.label, "spin": s.spin, "irrep": s.irrep, "role": s.role}
            for s in parsed_states
        ],
        "fine_structure_sublevels": fine_structure_table,
        "optical_transitions": optical_transitions,
        "isc_pathways": isc_pathways,
        "has_allowed_ground_optical_E1": has_allowed_ground_optical,
        "has_spin_selective_isc": any_spin_selective_isc,
        "verdict": verdict,
        "exclusion_reasons": exclusion_reasons,
        "scope_boundary": "necessary_symmetry_condition_only",
        "disclaimer": (
            "Binary symmetry verdict ('excluded' vs 'candidate_possible'): 'candidate_possible' indicates "
            "only that point-group/double-group selection rules permit optical excitation and differential "
            "SOC-mediated ISC; quantitative ODMR contrast requires finite ISC rates and radiative quantum yield."
        ),
    }


def screen_known_defect_preset(name: str) -> Dict[str, Any]:
    """Convenience presets for standard benchmark defects (`'nv_minus'`, `'hbn_vb_minus'`, `'sic_vsi_minus'`, `'diamond_siv_minus'`, `'td_unstrained_triplet'`)."""
    key = str(name).strip().lower().replace("-", "_")
    if key in ("nv_minus", "diamond_nv_minus", "nv"):
        # NV^- in diamond (C3v): ^3A2 (ground), ^3E (excited), ^1A1 (upper singlet), ^1E (lower singlet)
        return screen_defect_symmetry(
            "C3v",
            [
                {"label": "3A2", "spin": 1.0, "irrep": "A2", "role": "ground"},
                {"label": "3E", "spin": 1.0, "irrep": "E", "role": "excited"},
                {"label": "1A1", "spin": 0.0, "irrep": "A1", "role": "intermediate"},
                {"label": "1E", "spin": 0.0, "irrep": "E", "role": "intermediate"},
            ],
            vibronic_irreps=("E",),
        )
    if key in ("hbn_vb_minus", "vb_minus"):
        # V_B^- in hBN (D3h): ^3A2' (ground), ^3E" / ^3E' (excited; in-plane ^3E' is sigma-allowed!), ^1A1', ^1E'
        return screen_defect_symmetry(
            "D3h",
            [
                {"label": "3A2'", "spin": 1.0, "irrep": "A2'", "role": "ground"},
                {"label": "3E'", "spin": 1.0, "irrep": "E'", "role": "excited"},
                {"label": "1A1'", "spin": 0.0, "irrep": "A1'", "role": "intermediate"},
                {"label": "1E'", "spin": 0.0, "irrep": "E'", "role": "intermediate"},
            ],
            vibronic_irreps=("E'",),
        )
    if key in ("sic_vsi_minus", "vsi_minus"):
        # V_Si^- in 4H-SiC (C3v, half-integer quartet S=3/2!): ^4A2 (ground), ^4E (excited), ^2A1 & ^2E (doublets)
        return screen_defect_symmetry(
            "C3v",
            [
                {"label": "4A2", "spin": 1.5, "irrep": "A2", "role": "ground"},
                {"label": "4E", "spin": 1.5, "irrep": "E", "role": "excited"},
                {"label": "2A1", "spin": 0.5, "irrep": "A1", "role": "intermediate"},
                {"label": "2E", "spin": 0.5, "irrep": "E", "role": "intermediate"},
            ],
        )
    if key in ("diamond_siv_minus", "siv_minus"):
        # SiV^- in diamond (D3d, split-vacancy, S=1/2): ^2Eg (ground), ^2Eu (excited)
        return screen_defect_symmetry(
            "D3d",
            [
                {"label": "2Eg", "spin": 0.5, "irrep": "Eg", "role": "ground"},
                {"label": "2Eu", "spin": 0.5, "irrep": "Eu", "role": "excited"},
            ],
            vibronic_irreps=("Eg",),
        )
    if key in ("td_unstrained_triplet", "cubic_td_triplet"):
        return screen_defect_symmetry(
            "Td",
            [
                {"label": "3A2", "spin": 1.0, "irrep": "A2", "role": "ground"},
                {"label": "3T1", "spin": 1.0, "irrep": "T1", "role": "excited"},
                {"label": "1E", "spin": 0.0, "irrep": "E", "role": "intermediate"},
            ],
        )
    raise KeyError(
        f"Unknown defect symmetry preset {name!r}; available: 'nv_minus', 'hbn_vb_minus', 'sic_vsi_minus', 'diamond_siv_minus', 'td_unstrained_triplet'."
    )
