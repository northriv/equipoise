# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Spin-stress coupling of the diamond NV^- ground state (for anvil-cell, uniaxial and residual stress).

Conventions
-----------
* Stress `sigma` (GPa) in the **cubic crystal frame** {X, Y, Z} = <100>, **tensile positive**:
  hydrostatic pressure `P` is `sigma = -P I` (`hydrostatic_stress_GPa`), uniaxial compression `P` along
  `n` is `sigma = -P n n^T` (`uniaxial_stress_GPa`).
* NV frame of orientation 0 (as in Udvarhelyi et al. 2018 and `p1_bath`): vacancy at the origin,
  nitrogen at `(a/4)(1,1,1)`, `e_z = [111]/sqrt3`, `e_y = [1,-1,0]/sqrt2`, `e_x = e_y x e_z = [-1,-1,2]/sqrt6`
  (`xz` is a {110} mirror plane). Orientations 1-3 (NV along [1-1-1], [-11-1], [-1-11]) are obtained by
  the twofold rotations about X, Y, Z, which map them onto [111]; `nv_frame_axes(k)` gives their axes.

Hamiltonian (hybrid form: spin in the NV frame, stress in the crystal frame; Udvarhelyi et al. 2018,
Eqs. 5-6, which reduce to Barson et al. 2017 without the `N` terms)
---------------------------------------------------------------------------------------------------
$$
H_\sigma / h = M_z S_z^2 - M_x (S_x^2 - S_y^2) + M_y \{S_x, S_y\} + N_x \{S_x, S_z\} + N_y \{S_y, S_z\},
$$
$$
\begin{aligned}
M_z &= a_1 (\sigma_{XX} + \sigma_{YY} + \sigma_{ZZ}) + 2 a_2 (\sigma_{YZ} + \sigma_{ZX} + \sigma_{XY}), \\
M_x &= b (2\sigma_{ZZ} - \sigma_{XX} - \sigma_{YY}) + c (2\sigma_{XY} - \sigma_{YZ} - \sigma_{ZX}), \quad
M_y = \sqrt3 [b (\sigma_{XX} - \sigma_{YY}) + c (\sigma_{YZ} - \sigma_{ZX})], \\
N_x &= d (2\sigma_{ZZ} - \sigma_{XX} - \sigma_{YY}) + e (2\sigma_{XY} - \sigma_{YZ} - \sigma_{ZX}), \quad
N_y = \sqrt3 [d (\sigma_{XX} - \sigma_{YY}) + e (\sigma_{YZ} - \sigma_{ZX})].
\end{aligned}
$$
`M_z` shifts the `m_S = +-1` pair (hydrostatic: `dD/dP = -3 a_1`), `M_perp = sqrt(M_x^2 + M_y^2)` splits it
by `2 M_perp` at B = 0; `N_x, N_y` mix `m_S = 0` with `+-1` (second order, `~N^2/D`, matters only at
tens of GPa). Equivalently `H_sigma = S . Delta D . S` with
`Delta D = [[-M_x, M_y, N_x], [M_y, M_x, N_y], [N_x, N_y, M_z]]`, so stress enters every model as a
change of the ground-state ZFS tensor (`nv_stressed_zfs_tensor_MHz`).

Parameter sets (`NV_STRESS_PARAMETER_SETS`, MHz/GPa, tensile positive)
--------------------------------------------------------------------
* `"experiment"` (default): `a_1 = -4.86(2)` from the hydrostatic `dD/dP = +14.58(6) MHz/GPa`
  (Doherty et al. 2014), `a_2 = +3.7(2)`, `b = +2.3(3)`, `c = -3.5(3)` (Barson et al. 2017, whose
  compression-positive signs are flipped here), `d, e` from DFT (not measured).
* `"hsieh2019"`: as `"experiment"` but `b = +1.47(2)`, `c = -3.42(7)` (refit of Hsieh et al. 2019;
  their NV-frame `alpha_2 = -1.95`, `beta_2 = -4.50` in compression-positive convention).
* `"dft_udvarhelyi2018"`: `a_1 = -2.66`, `a_2 = 2.51`, `b = 1.94`, `c = -2.83`, `d = -0.12`, `e = 0.66`.

The overall sign of (b, c) is not fixed by ODMR splittings alone (it only enters with transverse B);
the relative sign and the DFT agree. Linear response only; the excited state and P1 centers are not
stress-coupled here.

No double counting with first-principles input
---------------------------------------------
Every base ZFS has a reference stress, and only the increment `sigma - sigma_ref` is added
(`stressed_nv_zfs`): the experimental `D` is at sigma = 0; a DFT ZFS of a stressed supercell is at
the stress of that cell (increment 0 if it is the target). A supplied ZFS with stress but no stated
reference is refused. Alternatively `fit_nv_stress_parameters` turns DFT ZFS tensors at several
stresses into couplings that are used with the experimental `D` (Delta method). Bath geometry
(`nv_lattice_deformation`) always follows the total stress: no ZFS contains it.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .resonance import MUB_MHZ_PER_T, ParameterProvenance

__all__ = [
    "NV_STRESS_PARAMETER_SETS",
    "DIAMOND_ELASTIC_CONSTANTS_GPA",
    "NV_ORIENTATIONS_CRYSTAL",
    "nv_frame_axes",
    "hydrostatic_stress_GPa",
    "uniaxial_stress_GPa",
    "diamond_stress_from_strain",
    "diamond_strain_from_stress",
    "nv_stress_couplings_MHz",
    "nv_stress_zfs_tensor_MHz",
    "nv_stressed_zfs_tensor_MHz",
    "nv_stress_hamiltonian_MHz",
    "nv_orientation_lines_MHz",
    "stressed_nv_zfs",
    "fit_nv_stress_parameters",
    "nv_lattice_deformation",
]

_BARSON = "Barson et al., Nano Lett. 17, 1496 (2017)"
_DOHERTY = "Doherty et al., Phys. Rev. Lett. 112, 047601 (2014)"
_UDV = "Udvarhelyi, Shkolnikov, Gali, Burkard & Palyi, Phys. Rev. B 98, 075201 (2018)"
_HSIEH = "Hsieh et al., Science 366, 1349 (2019)"

_CONV = "hybrid form (Udvarhelyi 2018 Eqs. 5-6), crystal-frame stress, tensile positive, MHz/GPa"

NV_STRESS_PARAMETER_SETS: Dict[str, Dict[str, Tuple[float, ParameterProvenance]]] = {
    "experiment": {
        "a1": (-4.86, ParameterProvenance(source="literature", convention=_CONV, reference=_DOHERTY, unit="MHz/GPa",
                                          notes="from hydrostatic dD/dP = +14.58(6) MHz/GPa = -3 a1; +-0.02")),
        "a2": (3.7, ParameterProvenance(source="literature", convention=_CONV, reference=_BARSON, unit="MHz/GPa",
                                        notes="+-0.2; sign flipped from Barson's compression-positive convention")),
        "b": (2.3, ParameterProvenance(source="literature", convention=_CONV, reference=_BARSON, unit="MHz/GPa",
                                       notes="+-0.3; sign flipped from Barson's convention")),
        "c": (-3.5, ParameterProvenance(source="literature", convention=_CONV, reference=_BARSON, unit="MHz/GPa",
                                        notes="+-0.3; sign flipped from Barson's convention")),
        "d": (-0.12, ParameterProvenance(source="dft", convention=_CONV, reference=_UDV, unit="MHz/GPa",
                                         notes="not measured")),
        "e": (0.66, ParameterProvenance(source="dft", convention=_CONV, reference=_UDV, unit="MHz/GPa",
                                        notes="not measured")),
    },
    "hsieh2019": {},
    "dft_udvarhelyi2018": {
        k: (v, ParameterProvenance(source="dft", convention=_CONV, reference=_UDV, unit="MHz/GPa"))
        for k, v in {"a1": -2.66, "a2": 2.51, "b": 1.94, "c": -2.83, "d": -0.12, "e": 0.66}.items()
    },
}
NV_STRESS_PARAMETER_SETS["hsieh2019"] = dict(NV_STRESS_PARAMETER_SETS["experiment"])
NV_STRESS_PARAMETER_SETS["hsieh2019"].update({
    "b": (1.47, ParameterProvenance(source="literature", convention=_CONV, reference=_HSIEH, unit="MHz/GPa",
                                    notes="+-0.02; refit; NV-frame alpha2 = -1.95, beta2 = -4.50 (compression +)")),
    "c": (-3.42, ParameterProvenance(source="literature", convention=_CONV, reference=_HSIEH, unit="MHz/GPa",
                                     notes="+-0.07; refit")),
})

DIAMOND_ELASTIC_CONSTANTS_GPA: Dict[str, Tuple[float, ParameterProvenance]] = {
    name: (val, ParameterProvenance(source="literature", convention="cubic stiffness, Voigt notation", unit="GPa",
                                    reference="McSkimin & Andreatch, J. Appl. Phys. 43, 2944 (1972)"))
    for name, val in {"C11": 1079.0, "C12": 124.0, "C44": 578.0}.items()
}

NV_ORIENTATIONS_CRYSTAL = np.array(
    [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]
) / math.sqrt(3.0)
# Proper rotations (C2 about X, Y, Z) mapping orientation k onto [111].
_ORIENT_ROT = np.array([np.diag(d) for d in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1])], dtype=np.float64)
_E0 = np.vstack([
    np.array([-1.0, -1.0, 2.0]) / math.sqrt(6.0),
    np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0),
    np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0),
])  # rows: NV-frame axes of orientation 0 in crystal coordinates
_NV_G = 2.0028
_D0_MHZ = 2870.0


def _orientation(k: int) -> int:
    k = int(k)
    if k not in (0, 1, 2, 3):
        raise ValueError("nv_orientation must be 0 ([111]), 1 ([1-1-1]), 2 ([-11-1]) or 3 ([-1-11]).")
    return k


def nv_frame_axes(orientation: int = 0) -> np.ndarray:
    """Rows: NV-frame unit vectors (e_x, e_y, e_z) of orientation `orientation`, in crystal coordinates."""
    return _E0 @ _ORIENT_ROT[_orientation(orientation)]


def hydrostatic_stress_GPa(pressure_GPa: float) -> np.ndarray:
    """Hydrostatic pressure P > 0 (compression) -> sigma = -P I."""
    return -float(pressure_GPa) * np.eye(3)


def uniaxial_stress_GPa(pressure_GPa: float, direction: Sequence[float]) -> np.ndarray:
    """Uniaxial compression P > 0 along `direction` (crystal frame) -> sigma = -P n n^T."""
    n = np.asarray(direction, dtype=np.float64).reshape(3)
    n = n / np.linalg.norm(n)
    return -float(pressure_GPa) * np.outer(n, n)


def _voigt_stiffness(c: Mapping[str, float] | None = None) -> np.ndarray:
    cc = {k: v[0] for k, v in DIAMOND_ELASTIC_CONSTANTS_GPA.items()}
    cc.update(dict(c or {}))
    m = np.zeros((6, 6))
    m[:3, :3] = cc["C12"]
    np.fill_diagonal(m[:3, :3], cc["C11"])
    m[3, 3] = m[4, 4] = m[5, 5] = cc["C44"]
    return m


_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def diamond_stress_from_strain(strain: np.ndarray, elastic_constants_GPa: Mapping[str, float] | None = None) -> np.ndarray:
    """Cubic Hooke's law: symmetric strain tensor (crystal frame) -> stress tensor (GPa, tensile positive)."""
    e = np.asarray(strain, dtype=np.float64).reshape(3, 3)
    e = 0.5 * (e + e.T)
    v = np.array([e[i, j] * (1.0 if i == j else 2.0) for i, j in _VOIGT])  # engineering shear
    s = _voigt_stiffness(elastic_constants_GPa) @ v
    out = np.zeros((3, 3))
    for (i, j), x in zip(_VOIGT, s):
        out[i, j] = out[j, i] = x
    return out


def diamond_strain_from_stress(stress_GPa: np.ndarray, elastic_constants_GPa: Mapping[str, float] | None = None) -> np.ndarray:
    """Inverse of `diamond_stress_from_strain`."""
    s = np.asarray(stress_GPa, dtype=np.float64).reshape(3, 3)
    s = 0.5 * (s + s.T)
    v = np.linalg.solve(_voigt_stiffness(elastic_constants_GPa), np.array([s[i, j] for i, j in _VOIGT]))
    out = np.zeros((3, 3))
    for (i, j), x in zip(_VOIGT, v):
        out[i, j] = out[j, i] = x if i == j else 0.5 * x
    return out


def _params(parameters: str | Mapping[str, float]) -> Dict[str, float]:
    if isinstance(parameters, str):
        if parameters not in NV_STRESS_PARAMETER_SETS:
            raise ValueError(f"Unknown stress parameter set {parameters!r}; expected one of {sorted(NV_STRESS_PARAMETER_SETS)}.")
        return {k: v[0] for k, v in NV_STRESS_PARAMETER_SETS[parameters].items()}
    p = {k: float(v) for k, v in dict(parameters).items()}
    missing = {"a1", "a2", "b", "c"} - set(p)
    if missing:
        raise ValueError(f"Custom stress parameters need a1, a2, b, c (d, e optional); missing {sorted(missing)}.")
    p.setdefault("d", 0.0)
    p.setdefault("e", 0.0)
    return p


def nv_stress_couplings_MHz(
    stress_GPa: np.ndarray,
    nv_orientation: int = 0,
    parameters: str | Mapping[str, float] = "experiment",
) -> Dict[str, float]:
    """`M_z, M_x, M_y, N_x, N_y` (MHz) and `M_perp` for crystal-frame stress `stress_GPa` (tensile +)."""
    s = np.asarray(stress_GPa, dtype=np.float64).reshape(3, 3)
    s = 0.5 * (s + s.T)
    r = _ORIENT_ROT[_orientation(nv_orientation)]
    s = r @ s @ r.T  # stress seen by an NV mapped onto [111]
    p = _params(parameters)
    xx, yy, zz = s[0, 0], s[1, 1], s[2, 2]
    yz, zx, xy = s[1, 2], s[2, 0], s[0, 1]
    q1 = 2.0 * zz - xx - yy
    q2 = 2.0 * xy - yz - zx
    r1 = math.sqrt(3.0) * (xx - yy)
    r2 = math.sqrt(3.0) * (yz - zx)
    out = {
        "M_z": p["a1"] * (xx + yy + zz) + 2.0 * p["a2"] * (yz + zx + xy),
        "M_x": p["b"] * q1 + p["c"] * q2,
        "M_y": p["b"] * r1 + p["c"] * r2,
        "N_x": p["d"] * q1 + p["e"] * q2,
        "N_y": p["d"] * r1 + p["e"] * r2,
    }
    out["M_perp"] = math.hypot(out["M_x"], out["M_y"])
    return out


def nv_stress_zfs_tensor_MHz(
    stress_GPa: np.ndarray,
    nv_orientation: int = 0,
    parameters: str | Mapping[str, float] = "experiment",
) -> np.ndarray:
    """`Delta D` (NV frame, MHz) with `H_sigma = S . Delta D . S` (trace = M_z, kept)."""
    m = nv_stress_couplings_MHz(stress_GPa, nv_orientation, parameters)
    return np.array([
        [-m["M_x"], m["M_y"], m["N_x"]],
        [m["M_y"], m["M_x"], m["N_y"]],
        [m["N_x"], m["N_y"], m["M_z"]],
    ])


def nv_stressed_zfs_tensor_MHz(
    stress_GPa: np.ndarray | None,
    nv_orientation: int = 0,
    parameters: str | Mapping[str, float] = "experiment",
    *,
    D_MHz: float = _D0_MHZ,
    E_MHz: float = 0.0,
) -> np.ndarray:
    """Traceless NV ground-state ZFS tensor (NV frame, MHz): `D, E` plus the traceless part of `Delta D`."""
    d0 = np.diag([-D_MHz / 3.0 + E_MHz, -D_MHz / 3.0 - E_MHz, 2.0 * D_MHz / 3.0])
    if stress_GPa is None:
        return d0
    dd = nv_stress_zfs_tensor_MHz(stress_GPa, nv_orientation, parameters)
    return d0 + dd - (np.trace(dd) / 3.0) * np.eye(3)


def nv_stress_hamiltonian_MHz(
    stress_GPa: np.ndarray,
    s_ops: Sequence[np.ndarray],
    nv_orientation: int = 0,
    parameters: str | Mapping[str, float] = "experiment",
) -> np.ndarray:
    """`S . Delta D . S` (MHz) on the space of `s_ops = (S_x, S_y, S_z)` (e.g. NV x 14N)."""
    dd = nv_stress_zfs_tensor_MHz(stress_GPa, nv_orientation, parameters)
    return sum(dd[a, b] * (s_ops[a] @ s_ops[b]) for a in range(3) for b in range(3))


def nv_orientation_lines_MHz(
    stress_GPa: np.ndarray | None,
    b_crystal_T: Sequence[float] = (0.0, 0.0, 0.0),
    *,
    parameters: str | Mapping[str, float] = "experiment",
    D_MHz: float = _D0_MHZ,
    g: float = _NV_G,
) -> List[Dict[str, Any]]:
    """
    m_S = 0 -> +-1 ODMR frequencies of the four NV orientations (no hyperfine) under a crystal-frame
    stress and field: per orientation `{"axis", "lines_MHz", "M_z", "M_perp", ...}`.
    """
    from .single_ion import spin_matrices

    sd = spin_matrices(1.0)
    s = [sd[k] for k in ("Sx", "Sy", "Sz")]
    b = np.asarray(b_crystal_T, dtype=np.float64).reshape(3)
    out = []
    for k in range(4):
        dt = nv_stressed_zfs_tensor_MHz(stress_GPa, k, parameters, D_MHz=D_MHz)
        b_nv = nv_frame_axes(k) @ b
        h = sum(dt[a, c] * (s[a] @ s[c]) for a in range(3) for c in range(3))
        h = h + g * MUB_MHZ_PER_T * sum(b_nv[a] * s[a] for a in range(3))
        w, v = np.linalg.eigh(h)
        i0 = int(np.argmax(np.abs(v[1, :]) ** 2))  # state with the largest m_S = 0 weight
        lines = np.sort(np.delete(w, i0) - w[i0])
        m = (nv_stress_couplings_MHz(stress_GPa, k, parameters) if stress_GPa is not None
             else {"M_z": 0.0, "M_x": 0.0, "M_y": 0.0, "N_x": 0.0, "N_y": 0.0, "M_perp": 0.0})
        out.append({"orientation": k, "axis": NV_ORIENTATIONS_CRYSTAL[k], "lines_MHz": lines,
                    "center_MHz": float(np.mean(lines)), "splitting_MHz": float(lines[1] - lines[0]), **m})
    return out


# ----------------------------------------------------------------------------------------------
# Avoiding double counting with first-principles ZFS
# ----------------------------------------------------------------------------------------------


def stressed_nv_zfs(
    stress_GPa: np.ndarray | None,
    nv_orientation: int = 0,
    parameters: str | Mapping[str, float] = "experiment",
    *,
    base_zfs: Any = None,
    base_reference_stress_GPa: np.ndarray | None = None,
    zfs_D_GHz: float = 2.870,
    zfs_E_GHz: float = 0.0,
) -> Any:
    """
    NV ground-state `ZeroFieldSplittingData` (NV frame) at crystal-frame stress `stress_GPa`.

    Only the stress **increment** `stress_GPa - base_reference_stress_GPa` is added through the
    spin-stress couplings, so a base ZFS that already contains stress is not counted twice:

    * default base (`base_zfs=None`): experimental `D = 2870 MHz` (and `zfs_E_GHz`) at ambient
      conditions, reference stress 0;
    * `base_zfs` given (e.g. a DFT ZFS of a stressed supercell, or a measured ZFS at some load): its
      reference stress must be stated. If it was computed at the target stress, the increment is zero
      and nothing is added. Omitting `base_reference_stress_GPa` with stress applied is refused.
    """
    from .lab import SolverRefusalError
    from .resonance import ZeroFieldSplittingData

    if base_zfs is None:
        base = nv_stressed_zfs_tensor_MHz(None, D_MHz=1.0e3 * float(zfs_D_GHz), E_MHz=1.0e3 * float(zfs_E_GHz))
        ref = np.zeros((3, 3)) if base_reference_stress_GPa is None else np.asarray(base_reference_stress_GPa, float)
        src, refs = "literature", "Doherty et al., Phys. Rep. 528, 1 (2013)"
    else:
        if stress_GPa is not None and base_reference_stress_GPa is None:
            raise SolverRefusalError(
                "A supplied NV ZFS combined with stress_GPa needs base_reference_stress_GPa (the stress at which "
                "that ZFS was computed or measured; zeros for ambient): otherwise stress already contained in it "
                "would be counted twice.",
                {"solver": "stressed_nv_zfs", "eligible": False, "base_zfs_source": getattr(base_zfs, "source", None),
                 "recommended": ["base_reference_stress_GPa=<stress of the DFT cell>",
                                 "or fit couplings with fit_nv_stress_parameters and use the experimental D"]},
            )
        base = np.asarray(base_zfs.D_tensor_MHz, dtype=np.float64)
        ref = np.zeros((3, 3)) if base_reference_stress_GPa is None else np.asarray(base_reference_stress_GPa, float)
        src, refs = str(base_zfs.source), base_zfs.reference
    if stress_GPa is None:
        if base_zfs is not None:
            return base_zfs
        return ZeroFieldSplittingData.from_tensor(base, unit="MHz", spin=1.0, source=src, reference=refs,
                                                  convention="NV^- ground ZFS, NV frame, H = S . D . S")
    inc = np.asarray(stress_GPa, dtype=np.float64).reshape(3, 3) - ref.reshape(3, 3)
    dd = nv_stress_zfs_tensor_MHz(inc, nv_orientation, parameters)
    tensor = base + dd - (np.trace(dd) / 3.0) * np.eye(3)
    pname = parameters if isinstance(parameters, str) else "custom"
    return ZeroFieldSplittingData.from_tensor(
        tensor, unit="MHz", spin=1.0, source=f"{src}+spin_stress[{pname}]",
        reference="; ".join(x for x in (refs, _UDV) if x),
        convention=(f"NV^- ground ZFS, NV frame of orientation {int(nv_orientation)}, H = S . D . S; "
                    "base ZFS + traceless spin-stress Delta D(sigma - sigma_ref), crystal-frame stress, tensile +"),
    )


def fit_nv_stress_parameters(
    stresses_GPa: Sequence[np.ndarray],
    zfs_tensors_MHz: Sequence[np.ndarray],
    *,
    nv_orientation: int = 0,
    fit_N_terms: bool = True,
) -> Dict[str, Any]:
    """
    Least-squares spin-stress couplings `(a1, a2, b, c[, d, e])` from ZFS tensors (NV frame, MHz) computed
    at several crystal-frame stresses (e.g. DFT supercells under load), together with the zero-stress
    intercept tensor. Use the returned `parameters` with the experimental `D` (Delta method): the
    systematic DFT error in `D` itself then cancels, and nothing is counted twice.
    """
    if len(stresses_GPa) != len(zfs_tensors_MHz) or len(stresses_GPa) < 2:
        raise ValueError("Need >= 2 matching (stress, ZFS tensor) pairs.")
    names = ["a1", "a2", "b", "c"] + (["d", "e"] if fit_N_terms else [])
    comp = [(0, 0), (1, 1), (0, 1), (0, 2), (1, 2)]  # independent traceless components (zz = -xx - yy)

    def _traceless_rows(stress: np.ndarray, unit: Dict[str, float]) -> np.ndarray:
        dd = nv_stress_zfs_tensor_MHz(stress, nv_orientation, unit)
        dd = dd - (np.trace(dd) / 3.0) * np.eye(3)
        return np.array([dd[i, j] for i, j in comp])

    rows, rhs = [], []
    for s, d in zip(stresses_GPa, zfs_tensors_MHz):
        d = np.asarray(d, dtype=np.float64).reshape(3, 3)
        d = 0.5 * (d + d.T)
        d = d - (np.trace(d) / 3.0) * np.eye(3)
        cols = []
        for nm in names:
            unit = {k: 0.0 for k in ("a1", "a2", "b", "c", "d", "e")}
            unit[nm] = 1.0
            cols.append(_traceless_rows(s, unit))
        block = np.column_stack(cols + [np.eye(5)])  # + intercept (5 traceless components)
        rows.append(block)
        rhs.append(np.array([d[i, j] for i, j in comp]))
    a = np.vstack(rows)
    y = np.concatenate(rhs)
    sol, *_ = np.linalg.lstsq(a, y, rcond=None)
    resid = y - a @ sol
    _, s_svd, vt_svd = np.linalg.svd(a, full_matrices=True)
    tol_svd = max(a.shape) * np.finfo(float).eps * (float(s_svd[0]) if s_svd.size else 1.0)
    rank = int(np.sum(s_svd > tol_svd))
    undetermined: List[str] = []
    params: Dict[str, float] = {}
    for j, nm in enumerate(names):
        if rank < a.shape[1] and float(np.linalg.norm(vt_svd[rank:, j])) > 1.0e-6:
            params[nm] = float("nan")
            undetermined.append(nm)
        else:
            params[nm] = float(sol[j])
    if undetermined:
        import warnings as _warnings

        _warnings.warn(
            f"fit_nv_stress_parameters design matrix is rank-deficient (rank {rank} < {a.shape[1]}); "
            f"undetermined parameter(s) set to NaN: {undetermined}.",
            UserWarning,
            stacklevel=2,
        )
    params.setdefault("d", 0.0)
    params.setdefault("e", 0.0)
    ic = sol[len(names):]
    intercept = np.zeros((3, 3))
    for (i, j), v in zip(comp, ic):
        intercept[i, j] = intercept[j, i] = v
    intercept[2, 2] = -intercept[0, 0] - intercept[1, 1]
    return {
        "parameters": params,
        "undetermined_parameters": undetermined,
        "zero_stress_zfs_tensor_MHz": intercept,
        "zero_stress_D_MHz": 1.5 * intercept[2, 2],
        "rms_residual_MHz": float(np.sqrt(np.mean(resid**2))),
        "rank": rank,
        "n_unknowns": a.shape[1],
        "provenance": ParameterProvenance(
            source="fit", convention=_CONV + "; fitted to supplied ZFS tensors (NV frame)", unit="MHz/GPa",
            notes="use with the experimental D (Delta method) to avoid counting DFT stress effects twice",
        ).to_dict(),
    }


def nv_lattice_deformation(stress_GPa: np.ndarray | None, nv_orientation: int = 0) -> np.ndarray:
    """
    Deformation gradient `F = I + epsilon` (crystal frame, linear elasticity, diamond stiffness) for the
    stress as seen by an NV mapped onto [111] (orientation `nv_orientation`). Lattice positions scale
    as `r -> F r`. Linear elasticity: at tens of GPa pass an equation-of-state-based `F` instead.
    """
    if stress_GPa is None:
        return np.eye(3)
    r = _ORIENT_ROT[_orientation(nv_orientation)]
    s = r @ (0.5 * (np.asarray(stress_GPa, float) + np.asarray(stress_GPa, float).T)) @ r.T
    return np.eye(3) + diamond_strain_from_stress(s)
