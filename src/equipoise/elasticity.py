# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Linear anisotropic elasticity of host crystals (any crystal system) for stress <-> strain conversion
and lattice deformation under load.

Conventions
-----------
* Voigt order `(xx, yy, zz, yz, xz, xy)` with **engineering** shear strains (`gamma_yz = 2 eps_yz`), so
  `sigma_I = C_IJ e_J`; stress in GPa, **tensile positive** (hydrostatic pressure `P` is `-P I`).
* Each stiffness carries the Cartesian host frame it refers to (`frame`); hexagonal and trigonal hosts
  use `z || c`, `x || a`. For trigonal (corundum) hosts the sign of `C14` depends on which of the two
  inequivalent directions is `+x`: `C14 != 0` requires `x` along a twofold axis, and flipping the sign of
  `C14` corresponds to rotating the frame by 180 deg about `c`.

Presets (`HOST_CRYSTALS`): diamond (cubic, Oh), hBN (hexagonal, D6h), 4H-SiC (hexagonal, C6v) and
alpha-Al2O3 / ruby (trigonal, D3d), each with its point-group operations in the same frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from .resonance import ParameterProvenance

__all__ = [
    "ElasticStiffness",
    "HostCrystal",
    "HOST_CRYSTALS",
    "point_group_operations",
]

_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def _rz(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _close_group(gens: Sequence[np.ndarray]) -> List[np.ndarray]:
    ops = [np.eye(3)]
    frontier = [np.eye(3)]
    while frontier:
        new = []
        for a in frontier:
            for g in gens:
                m = g @ a
                if not any(np.allclose(m, o, atol=1e-9) for o in ops):
                    ops.append(m)
                    new.append(m)
        frontier = new
        if len(ops) > 48:
            raise ValueError("Generators do not close into a finite point group.")
    return ops


_SIGMA_XZ = np.diag([1.0, -1.0, 1.0])  # mirror containing x and z (sigma_v)
_SIGMA_H = np.diag([1.0, 1.0, -1.0])
_C2X = np.diag([1.0, -1.0, -1.0])
_INV = -np.eye(3)
_C3_111 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
_S4Z = _rz(math.pi / 2.0) @ _SIGMA_H

_GENERATORS: Dict[str, List[np.ndarray]] = {
    "C1": [],
    "Ci": [_INV],
    "Cs": [_SIGMA_XZ],
    "C2": [_rz(math.pi)],
    "C2h": [_rz(math.pi), _SIGMA_H],
    "C2v": [_rz(math.pi), _SIGMA_XZ],
    "D2": [_rz(math.pi), _C2X],
    "D2h": [_rz(math.pi), _C2X, _INV],
    "C3": [_rz(2.0 * math.pi / 3.0)],
    "S6": [_rz(2.0 * math.pi / 3.0), _INV],
    "C3v": [_rz(2.0 * math.pi / 3.0), _SIGMA_XZ],
    "D3": [_rz(2.0 * math.pi / 3.0), _C2X],
    "D3d": [_rz(2.0 * math.pi / 3.0), _C2X, _INV],
    "C3h": [_rz(2.0 * math.pi / 3.0), _SIGMA_H],
    "D3h": [_rz(2.0 * math.pi / 3.0), _SIGMA_XZ, _SIGMA_H],
    "S4": [_S4Z],
    "C4": [_rz(math.pi / 2.0)],
    "C4v": [_rz(math.pi / 2.0), _SIGMA_XZ],
    "D2d": [_S4Z, _C2X],
    "D4h": [_rz(math.pi / 2.0), _C2X, _INV],
    "C6": [_rz(math.pi / 3.0)],
    "C6v": [_rz(math.pi / 3.0), _SIGMA_XZ],
    "D6h": [_rz(math.pi / 3.0), _SIGMA_XZ, _SIGMA_H],
    "T": [_C3_111, _rz(math.pi)],
    "Td": [_C3_111, _S4Z],
    "Oh": [_C3_111, _rz(math.pi / 2.0), _INV],
}
_ALIASES = {"C1h": "Cs", "-1": "Ci", "3m": "C3v", "-3m": "D3d", "-6m2": "D3h", "-43m": "Td", "m-3m": "Oh",
            "6mm": "C6v", "6/mmm": "D6h", "3": "C3", "-3": "S6", "C3i": "S6"}


def point_group_operations(name: str) -> List[np.ndarray]:
    """
    Proper and improper rotations of a crystallographic point group in its standard frame: principal
    axis `z`; for groups with vertical mirrors, `xz` is a mirror (`sigma_v`); for dihedral groups `x` is a
    twofold axis; cubic groups (T, Td, Oh) in cubic axes.
    """
    key = _ALIASES.get(str(name), str(name))
    if key not in _GENERATORS:
        raise ValueError(f"Unknown point group {name!r}; known: {sorted(_GENERATORS)}.")
    return _close_group(_GENERATORS[key])


def _voigt_to_tensor(c: np.ndarray) -> np.ndarray:
    t = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(_VOIGT):
        for b, (k, l) in enumerate(_VOIGT):
            for (p, q) in {(i, j), (j, i)}:
                for (r, s) in {(k, l), (l, k)}:
                    t[p, q, r, s] = c[a, b]
    return t


@dataclass
class ElasticStiffness:
    """6x6 Voigt stiffness (GPa) in a stated Cartesian frame, with provenance."""

    voigt_GPa: np.ndarray
    name: str = "custom"
    frame: str = "unspecified Cartesian frame"
    provenance: ParameterProvenance | None = None

    def __post_init__(self):
        c = np.asarray(self.voigt_GPa, dtype=np.float64).reshape(6, 6)
        if not np.allclose(c, c.T, atol=1e-9):
            raise ValueError("Stiffness matrix must be symmetric.")
        if np.min(np.linalg.eigvalsh(c)) <= 0.0:
            raise ValueError("Stiffness matrix must be positive definite (mechanically stable).")
        self.voigt_GPa = c

    # --- constructors -------------------------------------------------------------------------
    @classmethod
    def cubic(cls, C11: float, C12: float, C44: float, **kw) -> "ElasticStiffness":
        c = np.zeros((6, 6))
        c[:3, :3] = C12
        np.fill_diagonal(c[:3, :3], C11)
        c[3, 3] = c[4, 4] = c[5, 5] = C44
        return cls(c, **kw)

    @classmethod
    def hexagonal(cls, C11: float, C12: float, C13: float, C33: float, C44: float, **kw) -> "ElasticStiffness":
        return cls.trigonal(C11, C12, C13, 0.0, C33, C44, **kw)

    @classmethod
    def trigonal(
        cls, C11: float, C12: float, C13: float, C14: float, C33: float, C44: float, C15: float = 0.0, **kw
    ) -> "ElasticStiffness":
        """Trigonal (z || c; C14 needs x along a twofold axis, C15 only for classes 3 and -3)."""
        c = np.zeros((6, 6))
        c[0, 0] = c[1, 1] = C11
        c[2, 2] = C33
        c[0, 1] = c[1, 0] = C12
        c[0, 2] = c[2, 0] = c[1, 2] = c[2, 1] = C13
        c[3, 3] = c[4, 4] = C44
        c[5, 5] = 0.5 * (C11 - C12)
        c[0, 3] = c[3, 0] = C14
        c[1, 3] = c[3, 1] = -C14
        c[4, 5] = c[5, 4] = C14
        c[0, 4] = c[4, 0] = C15
        c[1, 4] = c[4, 1] = -C15
        c[3, 5] = c[5, 3] = -C15
        return cls(c, **kw)

    @classmethod
    def tetragonal(cls, C11, C12, C13, C33, C44, C66, C16: float = 0.0, **kw) -> "ElasticStiffness":
        c = np.zeros((6, 6))
        c[0, 0] = c[1, 1] = C11
        c[2, 2] = C33
        c[0, 1] = c[1, 0] = C12
        c[0, 2] = c[2, 0] = c[1, 2] = c[2, 1] = C13
        c[3, 3] = c[4, 4] = C44
        c[5, 5] = C66
        c[0, 5] = c[5, 0] = C16
        c[1, 5] = c[5, 1] = -C16
        return cls(c, **kw)

    @classmethod
    def orthorhombic(cls, C11, C22, C33, C12, C13, C23, C44, C55, C66, **kw) -> "ElasticStiffness":
        c = np.diag([C11, C22, C33, C44, C55, C66]).astype(np.float64)
        c[0, 1] = c[1, 0] = C12
        c[0, 2] = c[2, 0] = C13
        c[1, 2] = c[2, 1] = C23
        return cls(c, **kw)

    # --- operations ---------------------------------------------------------------------------
    @property
    def tensor(self) -> np.ndarray:
        """Fourth-rank stiffness `C_ijkl` (GPa)."""
        return _voigt_to_tensor(self.voigt_GPa)

    @property
    def compliance_voigt(self) -> np.ndarray:
        return np.linalg.inv(self.voigt_GPa)

    @property
    def bulk_modulus_GPa(self) -> float:
        """Reuss bulk modulus `1 / sum_{i,j<=3} S_ij` (response to hydrostatic pressure)."""
        return 1.0 / float(np.sum(self.compliance_voigt[:3, :3]))

    def stress_from_strain(self, strain: np.ndarray) -> np.ndarray:
        e = np.asarray(strain, dtype=np.float64).reshape(3, 3)
        e = 0.5 * (e + e.T)
        v = np.array([e[i, j] * (1.0 if i == j else 2.0) for i, j in _VOIGT])
        s = self.voigt_GPa @ v
        out = np.zeros((3, 3))
        for (i, j), x in zip(_VOIGT, s):
            out[i, j] = out[j, i] = x
        return out

    def strain_from_stress(self, stress_GPa: np.ndarray) -> np.ndarray:
        s = np.asarray(stress_GPa, dtype=np.float64).reshape(3, 3)
        s = 0.5 * (s + s.T)
        v = np.linalg.solve(self.voigt_GPa, np.array([s[i, j] for i, j in _VOIGT]))
        out = np.zeros((3, 3))
        for (i, j), x in zip(_VOIGT, v):
            out[i, j] = out[j, i] = x if i == j else 0.5 * x
        return out

    def deformation(self, stress_GPa: np.ndarray | None) -> np.ndarray:
        """Deformation gradient `F = I + epsilon` (linear elasticity): positions `r -> F r`."""
        if stress_GPa is None:
            return np.eye(3)
        return np.eye(3) + self.strain_from_stress(stress_GPa)

    def symmetry_residual(self, operations: Sequence[np.ndarray]) -> float:
        """Max |C'_ijkl - C_ijkl| (GPa) over the operations: 0 if the stiffness has that symmetry."""
        t = self.tensor
        return max(
            float(np.max(np.abs(np.einsum("ia,jb,kc,ld,abcd->ijkl", r, r, r, r, t) - t))) for r in operations
        )


@dataclass
class HostCrystal:
    """Host crystal: stiffness and point-group operations in the same Cartesian frame."""

    name: str
    stiffness: ElasticStiffness
    point_group: str
    operations: List[np.ndarray] = field(default_factory=list)
    frame: str = ""

    def __post_init__(self):
        if not self.operations:
            self.operations = point_group_operations(self.point_group)
        res = self.stiffness.symmetry_residual(self.operations)
        if res > 1.0e-6 * max(1.0, float(np.max(np.abs(self.stiffness.voigt_GPa)))):
            raise ValueError(
                f"{self.name}: stiffness is not invariant under {self.point_group} in this frame "
                f"(residual {res:.3g} GPa): check the frame / C14 sign convention."
            )

    def contains(self, op: np.ndarray, tol: float = 1.0e-6) -> bool:
        return any(np.allclose(op, g, atol=tol) for g in self.operations)


def _prov(ref: str, notes: str | None = None) -> ParameterProvenance:
    return ParameterProvenance(source="literature", convention="Voigt stiffness, engineering shear, GPa",
                               reference=ref, unit="GPa", notes=notes)


HOST_CRYSTALS: Dict[str, HostCrystal] = {
    "diamond": HostCrystal(
        "diamond",
        ElasticStiffness.cubic(1079.0, 124.0, 578.0, name="diamond", frame="cubic axes <100>",
                               provenance=_prov("McSkimin & Andreatch, J. Appl. Phys. 43, 2944 (1972)")),
        "Oh", frame="cubic axes <100>",
    ),
    "hBN": HostCrystal(
        "hBN",
        ElasticStiffness.hexagonal(811.0, 169.0, 0.0, 27.0, 7.7, name="hBN", frame="z || c, x || a",
                                   provenance=_prov("Bosak et al., Phys. Rev. B 73, 041402(R) (2006)",
                                                    "inelastic x-ray scattering, room temperature; C13 = 0 +- 3")),
        "D6h", frame="z || c, x || a",
    ),
    "4H-SiC": HostCrystal(
        "4H-SiC",
        ElasticStiffness.hexagonal(501.0, 111.0, 52.0, 553.0, 163.0, name="4H-SiC", frame="z || c, x || a",
                                   provenance=_prov("Kamitani et al., J. Appl. Phys. 82, 3152 (1997)",
                                                    "Brillouin; 6H values, equal to 4H within error")),
        "C6v", frame="z || c, x || a",
    ),
    "Al2O3": HostCrystal(
        "Al2O3",
        ElasticStiffness.trigonal(498.0, 163.0, 117.0, -23.0, 502.0, 147.0, name="alpha-Al2O3",
                                  frame="z || c, x || a (twofold axis)",
                                  provenance=_prov("Gieske & Barsch, phys. stat. sol. (1968), as tabulated by "
                                                   "Duan et al., Am. Mineral. 84, 1961 (1999)",
                                                   "sign of C14 depends on the choice of +x (Tefft 1966)")),
        "D3d", frame="z || c, x || a (twofold axis)",
    ),
}
