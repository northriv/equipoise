# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Symmetry-adapted linear spin-strain / spin-stress coupling for a defect of any site symmetry in any host.

A spin defect's rank-2 spin tensor (the ZFS `D`, or a `g` / hyperfine tensor) changes linearly with the
local strain `epsilon` (or stress `sigma`):

$$
\Delta T_{ab} = \sum_{cd} \Pi_{ab,cd}\, x_{cd}, \qquad x = \epsilon \text{ or } \sigma \text{ (defect frame)}.
$$

`Pi` must be invariant under the defect's site point group `G` (`Pi = rho_T(g) Pi rho_x(g)^T` for every
`g`), so only `n_G` independent couplings remain. They are found here by projecting onto the
`G`-invariant subspace -- no hand-written tables: C3v (NV, axial divacancies) 6, D3h (hBN V_B^-) 4,
C3 (Cr^3+ in Al2O3) 10, Cs 16, Td 2 (traceless ZFS output). The NV-in-diamond model of `nv_stress`
is reproduced as the C3v case (`nv_defect_in_diamond`).

A `DefectInHost` combines the coupling with the host (`elasticity.HostCrystal`: anisotropic stiffness and
point group) and the defect frame in the host frame. It gives the stress-distinct orientations
(cosets of the host group by the site group and inversion), converts host-frame stress to the strain
or stress the coupling is defined for, and adds only the stress **increment** over a stated reference
to a base ZFS (no double counting with first-principles ZFS computed under load).

Coupling constants come from the literature (only NV here), from a fit to first-principles tensors at
several strains (`SpinStrainCoupling.fit`), or from the user. Without them, stress is refused rather
than silently ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .elasticity import HOST_CRYSTALS, HostCrystal, point_group_operations
from .lab import SolverRefusalError
from .resonance import ParameterProvenance, ZeroFieldSplittingData

__all__ = [
    "SpinStrainCoupling",
    "DefectInHost",
    "nv_defect_in_diamond",
    "hbn_vb_defect",
    "ruby_cr3_defect",
    "stressed_ground_zfs",
]

# Orthonormal bases (Frobenius) of symmetric (6) and traceless symmetric (5) 3x3 matrices.
_SYM6: List[np.ndarray] = []
for _i, _j in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
    _m = np.zeros((3, 3))
    _m[_i, _j] = _m[_j, _i] = 1.0
    _SYM6.append(_m / np.linalg.norm(_m))
_TL5: List[np.ndarray] = [np.diag([1.0, -1.0, 0.0]) / math.sqrt(2.0), np.diag([-1.0, -1.0, 2.0]) / math.sqrt(6.0)]
_TL5 += _SYM6[3:]
_LABELS6 = ("xx", "yy", "zz", "yz", "xz", "xy")
_LABELS5 = ("(xx-yy)", "(2zz-xx-yy)", "yz", "xz", "xy")


def _coords(m: np.ndarray, basis: Sequence[np.ndarray]) -> np.ndarray:
    return np.array([float(np.sum(b * m)) for b in basis])


def _from_coords(v: np.ndarray, basis: Sequence[np.ndarray]) -> np.ndarray:
    return sum(float(x) * b for x, b in zip(v, basis))


def _rep(r: np.ndarray, basis: Sequence[np.ndarray]) -> np.ndarray:
    return np.array([[float(np.sum(bk * (r @ bl @ r.T))) for bl in basis] for bk in basis])


def _invariant_basis(ops: Sequence[np.ndarray], out_basis, in_basis) -> List[np.ndarray]:
    """Deterministic orthonormal basis (n_out x n_in matrices) of the G-invariant linear maps."""
    n_o, n_i = len(out_basis), len(in_basis)
    proj = np.zeros((n_o * n_i, n_o * n_i))
    for g in ops:
        proj += np.kron(_rep(g, out_basis), _rep(g, in_basis))
    proj /= len(ops)
    basis: List[np.ndarray] = []
    for col in range(n_o * n_i):
        v = proj[:, col].copy()
        for b in basis:
            v -= float(b @ v) * b
        nrm = float(np.linalg.norm(v))
        if nrm > 1.0e-8:
            v /= nrm
            k = int(np.argmax(np.abs(v) > 1.0e-9))
            if v[k] < 0.0:
                v = -v
            basis.append(v)
    return [b.reshape(n_o, n_i) for b in basis]


@dataclass
class SpinStrainCoupling:
    """
    Linear map from defect-frame strain (or stress) to a change of a rank-2 spin tensor, restricted to
    the maps invariant under the site group.

    `site_group`: point-group name in its standard frame (`elasticity.point_group_operations`) or an
    explicit list of 3x3 operations (defect frame). `variable`: `"strain"` (dimensionless) or
    `"stress"` (GPa, tensile +). `output`: `"traceless"` (ZFS) or `"symmetric"` (g / hyperfine, trace
    kept). `coefficients`: one per basis map (`basis_description()`), in `unit`.
    """

    site_group: str | Sequence[np.ndarray]
    variable: str = "strain"
    output: str = "traceless"
    coefficients: Sequence[float] | None = None
    unit: str = "MHz"
    provenance: ParameterProvenance | None = None
    _ops: List[np.ndarray] = field(default_factory=list, init=False, repr=False)
    _basis: List[np.ndarray] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self):
        if self.variable not in ("strain", "stress"):
            raise ValueError("variable must be 'strain' or 'stress'.")
        if self.output not in ("traceless", "symmetric"):
            raise ValueError("output must be 'traceless' or 'symmetric'.")
        self._ops = (point_group_operations(self.site_group) if isinstance(self.site_group, str)
                     else [np.asarray(g, dtype=np.float64).reshape(3, 3) for g in self.site_group])
        self._basis = _invariant_basis(self._ops, self._out_basis, _SYM6)
        if self.coefficients is not None:
            c = np.asarray(self.coefficients, dtype=np.float64).ravel()
            if c.size != len(self._basis):
                raise ValueError(f"{len(self._basis)} coefficients expected for this site group, got {c.size}.")
            self.coefficients = c

    @property
    def _out_basis(self) -> List[np.ndarray]:
        return _TL5 if self.output == "traceless" else _SYM6

    @property
    def operations(self) -> List[np.ndarray]:
        return list(self._ops)

    @property
    def n_parameters(self) -> int:
        return len(self._basis)

    def basis_description(self) -> List[str]:
        """Each basis map as `sum (out <- in) weight` over orthonormal output/input components."""
        lo = _LABELS5 if self.output == "traceless" else _LABELS6
        out = []
        for b in self._basis:
            terms = [f"{b[i, j]:+.3f} {lo[i]}<-{_LABELS6[j]}" for i in range(b.shape[0]) for j in range(6)
                     if abs(b[i, j]) > 1.0e-9]
            out.append(" ".join(terms))
        return out

    def matrix(self, coefficients: Sequence[float] | None = None) -> np.ndarray:
        c = self.coefficients if coefficients is None else np.asarray(coefficients, dtype=np.float64)
        if c is None:
            raise SolverRefusalError(
                "No spin-strain coupling constants for this defect: fit them to first-principles tensors "
                "(SpinStrainCoupling.fit) or supply literature values.",
                {"solver": "SpinStrainCoupling", "eligible": False, "n_parameters": self.n_parameters},
            )
        return sum(float(ci) * b for ci, b in zip(c, self._basis))

    def delta_tensor(self, x_defect: np.ndarray) -> np.ndarray:
        """Change of the spin tensor (defect frame, `unit`) for defect-frame strain / stress `x_defect`."""
        x = np.asarray(x_defect, dtype=np.float64).reshape(3, 3)
        return _from_coords(self.matrix() @ _coords(0.5 * (x + x.T), _SYM6), self._out_basis)

    def is_invariant(self, linear_map: np.ndarray, tol: float = 1.0e-9) -> bool:
        return all(
            np.allclose(_rep(g, self._out_basis) @ linear_map @ _rep(g, _SYM6).T, linear_map, atol=tol)
            for g in self._ops
        )

    @classmethod
    def from_linear_map(
        cls, site_group, fn: Callable[[np.ndarray], np.ndarray], *, variable: str = "strain",
        output: str = "traceless", unit: str = "MHz", provenance: ParameterProvenance | None = None,
        tolerance: float = 1.0e-8,
    ) -> "SpinStrainCoupling":
        """Coefficients of an existing linear model `fn(x_defect) -> Delta T`; refuses a non-invariant model."""
        tmp = cls(site_group, variable=variable, output=output, unit=unit, provenance=provenance)
        ob = tmp._out_basis
        full = np.column_stack([_coords(np.asarray(fn(b), float), ob) for b in _SYM6])
        coef = np.array([float(np.sum(b * full)) for b in tmp._basis])
        resid = float(np.max(np.abs(full - sum(c * b for c, b in zip(coef, tmp._basis))))) if tmp._basis else 0.0
        if resid > tolerance * max(1.0, float(np.max(np.abs(full)))):
            raise ValueError(f"The supplied model is not invariant under the site group (residual {resid:.3g}).")
        tmp.coefficients = coef
        return tmp

    @classmethod
    def fit(
        cls, site_group, inputs_defect: Sequence[np.ndarray], tensors_defect: Sequence[np.ndarray], *,
        variable: str = "strain", output: str = "traceless", unit: str = "MHz",
    ) -> Dict[str, Any]:
        """
        Least-squares coupling constants and zero-load intercept from spin tensors (defect frame)
        computed at several strains / stresses (defect frame), e.g. DFT supercells. Refuses when the
        load set cannot determine all symmetry-allowed couplings.
        """
        tmp = cls(site_group, variable=variable, output=output, unit=unit)
        ob = tmp._out_basis
        n_o, n_p = len(ob), tmp.n_parameters
        rows, rhs = [], []
        for x, t in zip(inputs_defect, tensors_defect):
            xv = _coords(0.5 * (np.asarray(x, float) + np.asarray(x, float).T), _SYM6)
            t = np.asarray(t, float).reshape(3, 3)
            t = 0.5 * (t + t.T)
            if output == "traceless":
                t = t - (np.trace(t) / 3.0) * np.eye(3)
            rows.append(np.column_stack([b @ xv for b in tmp._basis] + [np.eye(n_o)]))
            rhs.append(_coords(t, ob))
        a = np.vstack(rows)
        y = np.concatenate(rhs)
        rank = int(np.linalg.matrix_rank(a))
        if rank < n_p + n_o:
            raise SolverRefusalError(
                f"{len(rows)} load cases determine only {rank - n_o} of the {n_p} symmetry-allowed couplings; "
                "add strains with other symmetry components.",
                {"solver": "SpinStrainCoupling.fit", "eligible": False, "rank": rank, "n_parameters": n_p},
            )
        sol, *_ = np.linalg.lstsq(a, y, rcond=None)
        tmp.coefficients = sol[:n_p]
        tmp.provenance = ParameterProvenance(
            source="fit", convention=f"symmetry-adapted {variable} coupling of a {output} spin tensor (defect frame)",
            unit=f"{unit}/{'GPa' if variable == 'stress' else 'strain'}",
        )
        return {
            "coupling": tmp,
            "zero_load_tensor": _from_coords(sol[n_p:], ob),
            "rms_residual": float(np.sqrt(np.mean((y - a @ sol) ** 2))),
            "n_parameters": n_p,
        }


@dataclass
class DefectInHost:
    """
    A spin defect with coupling `coupling` (defect frame) at a site of `host` (stiffness + point group).
    `defect_frame`: rows = defect x, y, z axes in the host frame (orientation 0).
    """

    name: str
    host: HostCrystal
    defect_frame: np.ndarray
    coupling: SpinStrainCoupling
    notes: str = ""

    def __post_init__(self):
        e = np.asarray(self.defect_frame, dtype=np.float64).reshape(3, 3)
        if not np.allclose(e @ e.T, np.eye(3), atol=1e-9) or np.linalg.det(e) < 0.0:
            raise ValueError("defect_frame must be a proper rotation (rows: right-handed orthonormal axes).")
        self.defect_frame = e
        for g in self.coupling.operations:
            if not self.host.contains(e.T @ g @ e):
                raise ValueError(
                    f"{self.name}: a site-group operation is not a symmetry of the host {self.host.name} "
                    f"({self.host.point_group}) with this defect frame."
                )
        self._orients = self._orientations()

    def _orientations(self) -> List[np.ndarray]:
        site_host = [self.defect_frame.T @ g @ self.defect_frame for g in self.coupling.operations]
        frames: List[np.ndarray] = []
        for h in self.host.operations:
            if np.linalg.det(h) < 0.0:
                h = -h  # inversion leaves stress and spin tensors unchanged
            f = self.defect_frame @ h.T
            dup = False
            for f0 in frames:
                # orientations h0, h coincide if h0^T h is a site operation of orientation 0 (right coset)
                m = self.defect_frame.T @ f0 @ f.T @ self.defect_frame
                if any(np.allclose(m, s, atol=1e-8) or np.allclose(m, -s, atol=1e-8) for s in site_host):
                    dup = True
                    break
            if not dup:
                frames.append(f)
        return frames

    @property
    def orientations(self) -> List[np.ndarray]:
        """Defect frames (rows: axes in the host frame) of the stress-distinct orientations."""
        return list(self._orients)

    def load_in_defect_frame(self, stress_host_GPa: np.ndarray, orientation: int = 0) -> np.ndarray:
        """Host-frame stress -> the coupling's variable (strain or stress) in the defect frame."""
        s = np.asarray(stress_host_GPa, dtype=np.float64).reshape(3, 3)
        x = self.host.stiffness.strain_from_stress(s) if self.coupling.variable == "strain" else 0.5 * (s + s.T)
        f = self._orients[int(orientation)]
        return f @ x @ f.T

    def delta_tensor(
        self, stress_host_GPa: np.ndarray, orientation: int = 0, reference_stress_host_GPa: np.ndarray | None = None
    ) -> np.ndarray:
        s = np.asarray(stress_host_GPa, dtype=np.float64).reshape(3, 3)
        if reference_stress_host_GPa is not None:
            s = s - np.asarray(reference_stress_host_GPa, dtype=np.float64).reshape(3, 3)
        return self.coupling.delta_tensor(self.load_in_defect_frame(s, orientation))

    def lattice_deformation(self, stress_host_GPa: np.ndarray | None) -> np.ndarray:
        return self.host.stiffness.deformation(stress_host_GPa)

    def stressed_zfs(
        self,
        stress_host_GPa: np.ndarray,
        orientation: int = 0,
        *,
        base_zfs: ZeroFieldSplittingData,
        base_reference_stress_GPa: np.ndarray | None,
    ) -> ZeroFieldSplittingData:
        """
        Base ZFS (defect frame) + coupling x (stress - reference). The reference stress of the base
        must be stated (zeros for an ambient value; the load of a DFT cell otherwise): stress already
        contained in a first-principles ZFS is then not counted twice.
        """
        if self.coupling.output != "traceless":
            raise ValueError("stressed_zfs needs a coupling with output='traceless'.")
        if base_reference_stress_GPa is None:
            raise SolverRefusalError(
                "State the stress at which the base ZFS was obtained (base_reference_stress_GPa; zeros for "
                "ambient): otherwise stress already contained in it could be counted twice.",
                {"solver": "DefectInHost.stressed_zfs", "eligible": False, "defect": self.name},
            )
        dd = self.delta_tensor(stress_host_GPa, orientation, base_reference_stress_GPa)
        return ZeroFieldSplittingData.from_tensor(
            np.asarray(base_zfs.D_tensor_MHz) + dd, unit="MHz", spin=base_zfs.spin,
            source=f"{base_zfs.source}+spin_{self.coupling.variable}",
            reference=base_zfs.reference,
            convention=(f"{self.name} ground ZFS, defect frame of orientation {int(orientation)}, H = S . D . S; "
                        "base + symmetry-adapted coupling x (sigma - sigma_ref), host-frame stress, tensile +"),
        )


def stressed_ground_zfs(
    *,
    spin: float,
    zfs_D_GHz: float,
    zfs_E_GHz: float,
    stress_GPa: np.ndarray | None,
    spin_stress: DefectInHost | None,
    orientation: int = 0,
    ground_zfs: ZeroFieldSplittingData | None = None,
    ground_zfs_reference_stress_GPa: np.ndarray | None = None,
    source: str = "literature",
    reference: str | None = None,
) -> ZeroFieldSplittingData | None:
    """
    Ground-manifold ZFS for presets: `None` (use D, E) without stress or override; the override as is
    without stress; with stress the base (override, or D, E at ambient) plus the stress increment.
    Stress without a coupling model, or an override without its reference stress, is refused.
    """
    if stress_GPa is None:
        return ground_zfs
    if spin_stress is None:
        raise SolverRefusalError(
            "stress_GPa needs spin_stress (a DefectInHost with coupling constants): there are no verified "
            "literature spin-stress couplings for this defect in Equipoise; fit them to DFT "
            "(SpinStrainCoupling.fit) or supply them.",
            {"solver": "stressed_ground_zfs", "eligible": False},
        )
    if ground_zfs is None:
        base = ZeroFieldSplittingData.from_D_E(zfs_D_GHz, zfs_E_GHz, unit="GHz", spin=spin, source=source,
                                               reference=reference)
        ref = np.zeros((3, 3)) if ground_zfs_reference_stress_GPa is None else ground_zfs_reference_stress_GPa
    else:
        base, ref = ground_zfs, ground_zfs_reference_stress_GPa
    return spin_stress.stressed_zfs(stress_GPa, orientation, base_zfs=base, base_reference_stress_GPa=ref)


# ----------------------------------------------------------------------------------------------
# Defect presets
# ----------------------------------------------------------------------------------------------


def nv_defect_in_diamond(parameters: str | Mapping[str, float] = "experiment") -> DefectInHost:
    """NV^- in diamond as the C3v case (stress coupling in MHz/GPa from `nv_stress`)."""
    from .nv_stress import _E0, NV_STRESS_PARAMETER_SETS, nv_stress_zfs_tensor_MHz

    def fn(x_nv: np.ndarray) -> np.ndarray:
        dd = nv_stress_zfs_tensor_MHz(_E0.T @ x_nv @ _E0, 0, parameters)
        return dd - (np.trace(dd) / 3.0) * np.eye(3)

    prov = ParameterProvenance(source="literature", convention="NV^- spin-stress (nv_stress), C3v-projected",
                               reference="; ".join(sorted({v[1].reference for v in NV_STRESS_PARAMETER_SETS["experiment"].values()
                                                          if v[1].reference})),
                               unit="MHz/GPa") if isinstance(parameters, str) else None
    coupling = SpinStrainCoupling.from_linear_map("C3v", fn, variable="stress", unit="MHz", provenance=prov)
    return DefectInHost("NV-", HOST_CRYSTALS["diamond"], _E0, coupling,
                        notes="defect frame: z || [111] (V -> N), x || [-1,-1,2] in the (1-10) mirror")


def hbn_vb_defect(coefficients: Sequence[float] | None = None, *, variable: str = "strain") -> DefectInHost:
    """
    V_B^- in hBN (site D3h, 4 couplings). Defect frame: z || c, x along a V_B-N direction (in a sigma_v,
    a twofold axis), i.e. host y. No verified literature couplings: supply or fit `coefficients`.
    """
    coupling = SpinStrainCoupling("D3h", variable=variable, coefficients=coefficients)
    frame = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return DefectInHost("V_B-", HOST_CRYSTALS["hBN"], frame, coupling,
                        notes="defect frame: z || c, x || V_B-N bond (host y), y = -host x")


def ruby_cr3_defect(coefficients: Sequence[float] | None = None, *, variable: str = "strain") -> DefectInHost:
    """
    Cr^3+ on the Al site of alpha-Al2O3 (site C3, 10 couplings). Defect frame = host frame (z || c,
    x || a twofold axis of the host). No verified literature couplings: supply or fit `coefficients`.
    """
    coupling = SpinStrainCoupling("C3", variable=variable, coefficients=coefficients)
    return DefectInHost("Cr3+:Al2O3", HOST_CRYSTALS["Al2O3"], np.eye(3), coupling,
                        notes="defect frame = host frame (z || c, x || a)")
