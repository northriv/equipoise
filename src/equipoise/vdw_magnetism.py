# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
2D & Multilayer van der Waals Magnetism: Mermin–Wagner Tyablikov/Callen–RPA `T_C / T_N`,
Stacking-Registry Interlayer Switching, Metamagnetic Field Scans & 4-State Exchange Mapping
===========================================================================================

Implements low-dimensional van der Waals magnetic predictors in pure Python + NumPy on top of
`equipoise.lswt.LinearSpinWaveModel`:

1. **Open-Boundary Finite-`N_layer` Slab & Bulk vdW LSWT Builder (`VdWLayerSpec`,
   `VdWInterlayerSpec`, `build_vdw_multilayer_lswt`)**:
   - Builds monolayer, bilayer, trilayer, finite-`N_layer` open-boundary vdW slabs, or 3D
     periodic bulk crystals for `"honeycomb"`, `"triangular"`, and `"square"` magnetic lattices
     with general `3 x 3` intralayer exchange (`J1, J2, J3`, XXZ `Delta`, Kitaev `K`, `Gamma`,
     out-of-plane DM `D_z`), quantum-renormalized single-ion anisotropy (`(1 - 1/(2S))`,
     strictly vanishing at `S = 1/2`), and interlayer coupling `J_perp`.
   - Evaluates stacking-registry sliding exchange `J_perp(Delta r_xy)` (`evaluate_registry_interlayer_exchange`,
     `scan_vdw_interlayer_sliding_energy`) and field-driven metamagnetic layer-flip / spin-flop
     plateaus `M(B)` (`scan_vdw_metamagnetic_field`).

2. **Mermin–Wagner-Compliant Multi-Sublattice Tyablikov / Callen–RPA `T_C / T_N` Solver
   (`callen_brillouin_spin_expectation`, `solve_tyablikov_callen_tc`,
   `scan_tyablikov_magnetization`)**:
   - Solves Callen's exact spin-`S` Green's-function self-consistency (`S = 1/2, 1, 3/2, 2, 5/2, ...`)
     using Colpa para-unitary Bogoliubov modes `(U_q, V_q)` from `LinearSpinWaveModel`.
   - Strictly enforces the Mermin–Wagner theorem in `d <= 2`: gapless isotropic 2D Heisenberg
     ferromagnets and antiferromagnets return `tc_K = 0.0` (`mermin_wagner_disordered = True`).
   - Preserves quantum single-ion renormalization `kappa_u = max(0, 1 - 1/(2 S_u))` in finite-`T`
     decoupling and uses adaptive sub-cell IR refinement around soft 2D magnon minima.

3. **Four-State / Multi-Configuration DFT+SOC Anisotropic Exchange Extractor
   (`SpinConfigEnergySample`, `fit_four_state_anisotropic_exchange`)**:
   - Extracts isotropic, XXZ + SIA, or full `3 x 3` bond exchange tensors `(J, K, Gamma, D, D_SIA)`
     from supercell spin-configuration energies with SVD rank-deficiency guardrails and
     leave-one-out jackknife uncertainties.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Literal, Sequence, Tuple

import numpy as np

from .lswt import CrystalBond, LinearSpinWaveModel
from .single_ion import TRIGONAL_C3_TO_CUBIC_MATRIX
from .units import KB_MEV_PER_K, MUB_MEV_PER_T

__all__ = [
    "VdWLayerSpec",
    "VdWInterlayerSpec",
    "TyablikovResult",
    "SpinConfigEnergySample",
    "build_vdw_multilayer_lswt",
    "evaluate_registry_interlayer_exchange",
    "scan_vdw_interlayer_sliding_energy",
    "scan_vdw_metamagnetic_field",
    "callen_brillouin_spin_expectation",
    "solve_tyablikov_callen_tc",
    "scan_tyablikov_magnetization",
    "fit_four_state_anisotropic_exchange",
]


def _check_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return f


def _validate_spin_s(spin_s: float) -> float:
    s = _check_finite(spin_s, "spin_s")
    if s <= 0.0:
        raise ValueError(f"spin_s must be > 0, got {s}.")
    two_s = 2.0 * s
    if abs(two_s - round(two_s)) > 1.0e-9:
        raise ValueError(f"2 * spin_s must be a positive integer, got spin_s={s}.")
    return 0.5 * float(round(two_s))


@dataclass(frozen=True)
class VdWLayerSpec:
    """Intralayer lattice and spin-Hamiltonian specification for a 2D vdW magnetic layer."""

    lattice: Literal["honeycomb", "triangular", "square"] = "honeycomb"
    spin_s: float = 1.5
    a_angstrom: float = 1.0
    j1_iso_meV: float = -1.0  # < 0 FM, > 0 AFM (Equipoise convention H = sum S_u^T J S_v)
    j1_xxz_delta_meV: float = 0.0  # adds to J_{zz}
    kitaev_K_meV: float = 0.0
    gamma_offdiag_meV: float = 0.0
    j2_iso_meV: float = 0.0
    j3_iso_meV: float = 0.0
    dm_z_meV: float = 0.0
    sia_D_meV: float = 0.0  # D_SIA * (S^z)^2: < 0 easy-axis z, > 0 easy-plane
    sia_E_meV: float = 0.0  # E_SIA * ((S^x)^2 - (S^y)^2)
    g_factor: float = 2.0

    def __post_init__(self) -> None:
        if self.lattice not in ("honeycomb", "triangular", "square"):
            raise ValueError(f"Unsupported lattice {self.lattice!r}; expected 'honeycomb', 'triangular', or 'square'.")
        object.__setattr__(self, "spin_s", _validate_spin_s(self.spin_s))
        a = _check_finite(self.a_angstrom, "a_angstrom")
        if a <= 0.0:
            raise ValueError(f"a_angstrom must be > 0, got {a}.")
        object.__setattr__(self, "a_angstrom", a)
        for fname in (
            "j1_iso_meV",
            "j1_xxz_delta_meV",
            "kitaev_K_meV",
            "gamma_offdiag_meV",
            "j2_iso_meV",
            "j3_iso_meV",
            "dm_z_meV",
            "sia_D_meV",
            "sia_E_meV",
            "g_factor",
        ):
            object.__setattr__(self, fname, _check_finite(getattr(self, fname), fname))
        if self.lattice != "honeycomb":
            unused = [f for f in ("kitaev_K_meV", "gamma_offdiag_meV", "dm_z_meV") if getattr(self, f) != 0.0]
            if unused:
                raise ValueError(f"{', '.join(unused)}: only defined for lattice='honeycomb', got {self.lattice!r}.")


@dataclass(frozen=True)
class VdWInterlayerSpec:
    """Interlayer geometry and exchange coupling between adjacent vdW magnetic layers."""

    c_spacing_angstrom: float = 6.5
    j_perp_iso_meV: float = 0.0  # > 0 A-type interlayer AFM, < 0 interlayer FM
    j_perp_xxz_delta_meV: float = 0.0
    lateral_shift_frac: Tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        c = _check_finite(self.c_spacing_angstrom, "c_spacing_angstrom")
        if c <= 0.0:
            raise ValueError(f"c_spacing_angstrom must be > 0, got {c}.")
        object.__setattr__(self, "c_spacing_angstrom", c)
        object.__setattr__(self, "j_perp_iso_meV", _check_finite(self.j_perp_iso_meV, "j_perp_iso_meV"))
        object.__setattr__(self, "j_perp_xxz_delta_meV", _check_finite(self.j_perp_xxz_delta_meV, "j_perp_xxz_delta_meV"))
        sf = (
            _check_finite(self.lateral_shift_frac[0], "lateral_shift_frac[0]"),
            _check_finite(self.lateral_shift_frac[1], "lateral_shift_frac[1]"),
        )
        object.__setattr__(self, "lateral_shift_frac", sf)


def _kitaev_bond_tensor_c3(bond_type: str, k_mev: float, gam_mev: float) -> np.ndarray:
    """Builds Kitaev-Gamma 3x3 exchange tensor rotated into the 2D `c || z` crystallographic frame."""
    j_cub = np.zeros((3, 3), dtype=np.float64)
    if bond_type == "x":
        j_cub[0, 0] = k_mev
        j_cub[1, 2] = j_cub[2, 1] = gam_mev
    elif bond_type == "y":
        j_cub[1, 1] = k_mev
        j_cub[0, 2] = j_cub[2, 0] = gam_mev
    else:
        j_cub[2, 2] = k_mev
        j_cub[0, 1] = j_cub[1, 0] = gam_mev
    r = TRIGONAL_C3_TO_CUBIC_MATRIX
    return r.T @ j_cub @ r


def _dm_z_matrix(dm_z: float) -> np.ndarray:
    """Antisymmetric matrix `A` such that `S_u^T A S_v = dm_z * (S_u x S_v)_z`."""
    return np.array([[0.0, dm_z, 0.0], [-dm_z, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)


def _monolayer_geometry_and_bonds(
    spec: VdWLayerSpec,
    magnetic_supercell: Literal["primitive", "zigzag_stripy_rect"] = "primitive",
) -> Tuple[np.ndarray, np.ndarray, List[CrystalBond]]:
    """Returns `(lat_2d [2, 3], sublattice_pos [M_cell, 3], bonds)` for a single 2D layer."""
    a = float(spec.a_angstrom)
    j1_base = np.diag([spec.j1_iso_meV, spec.j1_iso_meV, spec.j1_iso_meV + spec.j1_xxz_delta_meV])
    j2_mat = spec.j2_iso_meV * np.eye(3, dtype=np.float64)
    j3_mat = spec.j3_iso_meV * np.eye(3, dtype=np.float64)
    bonds: List[CrystalBond] = []

    if spec.lattice == "square":
        if magnetic_supercell == "primitive" and spec.j1_iso_meV <= 0.0 and spec.j2_iso_meV <= 0.0:
            a1 = np.array([a, 0.0, 0.0], dtype=np.float64)
            a2 = np.array([0.0, a, 0.0], dtype=np.float64)
            pos = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
            bonds.append(CrystalBond(0, 0, a1, j1_base))
            bonds.append(CrystalBond(0, 0, a2, j1_base))
            if abs(spec.j2_iso_meV) > 0.0:
                bonds.append(CrystalBond(0, 0, a1 + a2, j2_mat))
                bonds.append(CrystalBond(0, 0, a1 - a2, j2_mat))
            if abs(spec.j3_iso_meV) > 0.0:
                bonds.append(CrystalBond(0, 0, 2.0 * a1, j3_mat))
                bonds.append(CrystalBond(0, 0, 2.0 * a2, j3_mat))
            return np.stack([a1, a2], axis=0), pos, bonds

        # 2-sublattice checkerboard cell supporting both FM and Neel AFM
        a1 = np.array([a, a, 0.0], dtype=np.float64)
        a2 = np.array([a, -a, 0.0], dtype=np.float64)
        pos = np.array([[0.0, 0.0, 0.0], [a, 0.0, 0.0]], dtype=np.float64)
        for dv in (
            np.array([a, 0.0, 0.0]),
            np.array([-a, 0.0, 0.0]),
            np.array([0.0, a, 0.0]),
            np.array([0.0, -a, 0.0]),
        ):
            bonds.append(CrystalBond(0, 1, dv, j1_base))
        if abs(spec.j2_iso_meV) > 0.0:
            for u in (0, 1):
                bonds.append(CrystalBond(u, u, a1, j2_mat))
                bonds.append(CrystalBond(u, u, a2, j2_mat))
        if abs(spec.j3_iso_meV) > 0.0:
            for u in (0, 1):
                bonds.append(CrystalBond(u, u, np.array([2.0 * a, 0.0, 0.0]), j3_mat))
                bonds.append(CrystalBond(u, u, np.array([0.0, 2.0 * a, 0.0]), j3_mat))
        return np.stack([a1, a2], axis=0), pos, bonds

    if spec.lattice == "triangular":
        a1_p = np.array([a, 0.0, 0.0], dtype=np.float64)
        a2_p = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0], dtype=np.float64)
        if spec.j1_iso_meV <= 0.0 and magnetic_supercell == "primitive":
            pos = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
            for dv in (a1_p, a2_p, a2_p - a1_p):
                bonds.append(CrystalBond(0, 0, dv, j1_base))
            if abs(spec.j2_iso_meV) > 0.0:
                for dv in (a1_p + a2_p, 2.0 * a2_p - a1_p, 2.0 * a1_p - a2_p):
                    bonds.append(CrystalBond(0, 0, dv, j2_mat))
            if abs(spec.j3_iso_meV) > 0.0:
                for dv in (a1_p, a2_p, a2_p - a1_p):
                    bonds.append(CrystalBond(0, 0, 2.0 * dv, j3_mat))
            return np.stack([a1_p, a2_p], axis=0), pos, bonds

        # 3-sublattice sqrt(3) x sqrt(3) cell supporting 120-deg and FM orders
        a1 = a1_p + a2_p
        a2 = 2.0 * a2_p - a1_p
        pos = np.array([np.zeros(3), a1_p, a2_p], dtype=np.float64)
        nn_deltas = [a1_p, a2_p, a2_p - a1_p]
        for u in range(3):
            for dv in nn_deltas:
                # In the 3-sublattice indexing: +a1_p shifts sublattice by +1 mod 3, +a2_p by +2 mod 3,
                # +(a2_p - a1_p) by +1 mod 3
                if np.allclose(dv, a1_p):
                    v = (u + 1) % 3
                elif np.allclose(dv, a2_p):
                    v = (u + 2) % 3
                else:
                    v = (u + 1) % 3
                bonds.append(CrystalBond(u, v, dv, j1_base))
                if abs(spec.j3_iso_meV) > 0.0:
                    bonds.append(CrystalBond(u, (2 * v - u) % 3, 2.0 * dv, j3_mat))
            if abs(spec.j2_iso_meV) > 0.0:
                for dv in (a1_p + a2_p, 2.0 * a2_p - a1_p, 2.0 * a1_p - a2_p):
                    bonds.append(CrystalBond(u, u, dv, j2_mat))
        return np.stack([a1, a2], axis=0), pos, bonds

    # Honeycomb lattice: primitive (M=2) or rectangular 4-sublattice cell (M=4, zig-zag / stripy)
    a1 = np.array([a, 0.0, 0.0], dtype=np.float64)
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0], dtype=np.float64)
    d_z = np.array([0.0, a / math.sqrt(3.0), 0.0], dtype=np.float64)
    d_x = d_z - a2
    d_y = d_z - a2 + a1

    j_x = j1_base + _kitaev_bond_tensor_c3("x", spec.kitaev_K_meV, spec.gamma_offdiag_meV)
    j_y = j1_base + _kitaev_bond_tensor_c3("y", spec.kitaev_K_meV, spec.gamma_offdiag_meV)
    j_z = j1_base + _kitaev_bond_tensor_c3("z", spec.kitaev_K_meV, spec.gamma_offdiag_meV)

    if magnetic_supercell == "primitive":
        pos = np.array([np.zeros(3), d_z], dtype=np.float64)
        bonds.append(CrystalBond(0, 1, d_z, j_z))
        bonds.append(CrystalBond(0, 1, d_x, j_x))
        bonds.append(CrystalBond(0, 1, d_y, j_y))
        if abs(spec.j2_iso_meV) > 0.0 or abs(spec.dm_z_meV) > 0.0:
            # Haldane-like NNN DM orientation: +dm_z on sublattice A along (a1, -a2, a2-a1), -dm_z on B
            nnn_vecs = (a1, -a2, a2 - a1)
            for dv in nnn_vecs:
                bonds.append(CrystalBond(0, 0, dv, j2_mat + _dm_z_matrix(spec.dm_z_meV)))
                bonds.append(CrystalBond(1, 1, dv, j2_mat + _dm_z_matrix(-spec.dm_z_meV)))
        if abs(spec.j3_iso_meV) > 0.0:
            for dv in (d_z - a2 + (d_z - a2 + a1) - d_z, d_z + a1 - a2, d_z - a1 - a2, d_z + a2 - a1):
                pass
            # Exact 3rd-NN A -> B vectors on honeycomb: -2*d_z (wait: d_x + d_y - d_z, etc.)
            for dv in (d_x + d_y - d_z, d_y + d_z - d_x, d_z + d_x - d_y):
                bonds.append(CrystalBond(0, 1, dv, j3_mat))
        return np.stack([a1, a2], axis=0), pos, bonds

    # 4-sublattice rectangular cell: a1_rect = a1, a2_rect = 2*a2 - a1 = (0, sqrt(3)*a, 0)
    # Sites: 0=A(0), 1=B(0), 2=A(a2), 3=B(a2)
    a1_r = a1
    a2_r = 2.0 * a2 - a1
    pos = np.array([np.zeros(3), d_z, a2, a2 + d_z], dtype=np.float64)
    # A(0) -> B(0) via d_z; A(0) -> B(a2 - a2_r = a1 - a2) via d_x; A(0) -> B(a2 - a2_r) via d_y
    bonds.append(CrystalBond(0, 1, d_z, j_z))
    bonds.append(CrystalBond(0, 3, d_x, j_x))
    bonds.append(CrystalBond(0, 3, d_y, j_y))
    # A(a2) -> B(a2) via d_z; A(a2) -> B(0) via d_x and d_y
    bonds.append(CrystalBond(2, 3, d_z, j_z))
    bonds.append(CrystalBond(2, 1, d_x, j_x))
    bonds.append(CrystalBond(2, 1, d_y, j_y))
    if abs(spec.j2_iso_meV) > 0.0 or abs(spec.dm_z_meV) > 0.0:
        ja_p = j2_mat + _dm_z_matrix(spec.dm_z_meV)
        jb_p = j2_mat + _dm_z_matrix(-spec.dm_z_meV)
        bonds.append(CrystalBond(0, 0, a1, ja_p))
        bonds.append(CrystalBond(2, 2, a1, ja_p))
        bonds.append(CrystalBond(1, 1, a1, jb_p))
        bonds.append(CrystalBond(3, 3, a1, jb_p))
        bonds.append(CrystalBond(0, 2, -a2, ja_p))
        bonds.append(CrystalBond(2, 0, -a2, ja_p))
        bonds.append(CrystalBond(0, 2, a2 - a1, ja_p))
        bonds.append(CrystalBond(2, 0, a2 - a1, ja_p))
        bonds.append(CrystalBond(1, 3, -a2, jb_p))
        bonds.append(CrystalBond(3, 1, -a2, jb_p))
        bonds.append(CrystalBond(1, 3, a2 - a1, jb_p))
        bonds.append(CrystalBond(3, 1, a2 - a1, jb_p))
    if abs(spec.j3_iso_meV) > 0.0:
        for dv in (d_x + d_y - d_z, d_y + d_z - d_x, d_z + d_x - d_y):
            # Each 3rd-NN vector on honeycomb connects A(0)->B(0) or A(a2)->B(a2) modulo a2_r
            bonds.append(CrystalBond(0, 1, dv, j3_mat))
            bonds.append(CrystalBond(2, 3, dv, j3_mat))
    return np.stack([a1_r, a2_r], axis=0), pos, bonds


def build_vdw_multilayer_lswt(
    layer_spec: VdWLayerSpec,
    *,
    n_layers: int = 1,
    interlayer_spec: VdWInterlayerSpec | None = None,
    periodic_c: bool = False,
    field_T: Sequence[float] = (0.0, 0.0, 0.0),
    single_ion_renormalization: Literal["coherent_state", "classical_large_s"] = "coherent_state",
    magnetic_supercell: Literal["primitive", "zigzag_stripy_rect"] = "primitive",
) -> LinearSpinWaveModel:
    """
    Constructs a `LinearSpinWaveModel` for an open-boundary finite-`N_layer` vdW slab
    (`periodic_c=False`, 2D periodic) or a 3D periodic bulk vdW crystal (`periodic_c=True`).
    """
    nl = int(n_layers)
    if nl < 1:
        raise ValueError(f"n_layers must be >= 1, got {nl}.")
    ispec = VdWInterlayerSpec() if interlayer_spec is None else interlayer_spec

    lat_2d, pos_mono, bonds_mono = _monolayer_geometry_and_bonds(layer_spec, magnetic_supercell=magnetic_supercell)
    m_cell = int(pos_mono.shape[0])
    m_tot = nl * m_cell

    shift_xy = ispec.lateral_shift_frac[0] * lat_2d[0] + ispec.lateral_shift_frac[1] * lat_2d[1]
    c_step = shift_xy + np.array([0.0, 0.0, ispec.c_spacing_angstrom], dtype=np.float64)

    pos_all = np.zeros((m_tot, 3), dtype=np.float64)
    bonds_all: List[CrystalBond] = []
    for ell in range(nl):
        off = ell * m_cell
        pos_all[off : off + m_cell] = pos_mono + float(ell) * c_step[None, :]
        for b in bonds_mono:
            bonds_all.append(CrystalBond(b.u + off, b.v + off, b.delta_pos.copy(), b.j_meV.copy()))

    j_perp = np.diag([ispec.j_perp_iso_meV, ispec.j_perp_iso_meV, ispec.j_perp_iso_meV + ispec.j_perp_xxz_delta_meV])
    has_jperp = float(np.max(np.abs(j_perp))) > 1.0e-15
    if has_jperp and (nl >= 2 or periodic_c):
        n_links = nl if periodic_c else (nl - 1)
        for ell in range(n_links):
            next_ell = (ell + 1) % nl
            off_u = ell * m_cell
            off_v = next_ell * m_cell
            for u in range(m_cell):
                bonds_all.append(CrystalBond(off_u + u, off_v + u, c_step.copy(), j_perp.copy()))

    if periodic_c:
        lat_vecs = np.stack([lat_2d[0], lat_2d[1], float(nl) * c_step], axis=0)
    else:
        lat_vecs = lat_2d

    k_sia = np.diag([layer_spec.sia_E_meV, -layer_spec.sia_E_meV, layer_spec.sia_D_meV])
    h_eff = layer_spec.g_factor * MUB_MEV_PER_T * np.asarray(field_T, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(h_eff)):
        raise ValueError("field_T must be finite.")

    return LinearSpinWaveModel(
        num_sublattices=m_tot,
        bonds=bonds_all,
        spin_lengths=layer_spec.spin_s,
        sublattice_positions=pos_all,
        lattice_vectors=lat_vecs,
        onsite_anisotropy_meV=k_sia,
        eff_field_meV=h_eff,
        g_tensors=layer_spec.g_factor * np.eye(3, dtype=np.float64),
        single_ion_renormalization=single_ion_renormalization,
        label=f"vdw_{layer_spec.lattice}_{nl}L_{'bulk' if periodic_c else 'slab'}",
    )


def evaluate_registry_interlayer_exchange(
    lateral_shift_xy_A: Sequence[float],
    *,
    d0_A: float = 6.5,
    j_afm0_meV: float = 0.40,
    lambda_afm_A: float = 0.45,
    j_fm0_meV: float = 0.35,
    lambda_fm_A: float = 0.85,
    pair_offsets_xy_A: Sequence[Tuple[float, float]] = ((0.0, 0.0),),
) -> float:
    """
    Evaluates stacking-registry-dependent interlayer exchange `J_perp(Delta r_xy)` [`meV`] from
    competing short-range AFM (`j_afm0_meV > 0`) and longer-range superexchange FM (`j_fm0_meV > 0`)
    channels across interlayer ion-pair offsets (`J_perp > 0` favors A-type AFM; `J_perp < 0` favors FM).
    """
    sx = _check_finite(lateral_shift_xy_A[0], "lateral_shift_xy_A[0]")
    sy = _check_finite(lateral_shift_xy_A[1], "lateral_shift_xy_A[1]")
    d0 = _check_finite(d0_A, "d0_A")
    lam_afm = _check_finite(lambda_afm_A, "lambda_afm_A")
    lam_fm = _check_finite(lambda_fm_A, "lambda_fm_A")
    if d0 <= 0.0 or lam_afm <= 0.0 or lam_fm <= 0.0:
        raise ValueError("d0_A, lambda_afm_A, and lambda_fm_A must be > 0.")
    j_tot = 0.0
    for ox, oy in pair_offsets_xy_A:
        dx = sx + float(ox)
        dy = sy + float(oy)
        dist = math.sqrt(dx * dx + dy * dy + d0 * d0)
        dd = dist - d0
        j_tot += float(j_afm0_meV) * math.exp(-dd / lam_afm) - float(j_fm0_meV) * math.exp(-dd / lam_fm)
    return float(j_tot)


def scan_vdw_interlayer_sliding_energy(
    lateral_shifts_xy_A: Sequence[Sequence[float]],
    *,
    spin_s: float = 1.5,
    d0_A: float = 6.5,
    j_afm0_meV: float = 0.40,
    lambda_afm_A: float = 0.45,
    j_fm0_meV: float = 0.35,
    lambda_fm_A: float = 0.85,
    pair_offsets_xy_A: Sequence[Tuple[float, float]] = ((0.0, 0.0),),
) -> Dict[str, Any]:
    """
    Scans interlayer sliding registries `Delta r_xy`, returning `J_perp(Delta r_xy)`,
    classical bilayer magnetic energy difference `E_FM - E_AFM = 2 * J_perp * S^2` per pair,
    and preferred interlayer order (`"FM"` vs `"A_AFM"`).
    """
    s = _validate_spin_s(spin_s)
    shifts = np.asarray(lateral_shifts_xy_A, dtype=np.float64).reshape(-1, 2)
    j_arr = np.array(
        [
            evaluate_registry_interlayer_exchange(
                sh,
                d0_A=d0_A,
                j_afm0_meV=j_afm0_meV,
                lambda_afm_A=lambda_afm_A,
                j_fm0_meV=j_fm0_meV,
                lambda_fm_A=lambda_fm_A,
                pair_offsets_xy_A=pair_offsets_xy_A,
            )
            for sh in shifts
        ],
        dtype=np.float64,
    )
    de_fm_minus_afm = 2.0 * j_arr * (s * s)
    orders = ["A_AFM" if jv > 0.0 else "FM" for jv in j_arr]
    return {
        "lateral_shifts_xy_A": shifts,
        "j_perp_meV": j_arr,
        "energy_fm_minus_afm_meV": de_fm_minus_afm,
        "preferred_order": orders,
    }


def scan_vdw_metamagnetic_field(
    layer_spec: VdWLayerSpec,
    *,
    n_layers: int = 2,
    interlayer_spec: VdWInterlayerSpec,
    fields_T: Sequence[float],
    field_axis: Sequence[float] = (0.0, 0.0, 1.0),
    single_ion_renormalization: Literal["coherent_state", "classical_large_s"] = "coherent_state",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Sweeps external magnetic field along `field_axis` on an `n_layers` vdW slab, finding the
    global coherent-state ground state, magnetization `M(B)`, layer-resolved `<S_l>`, Γ-point
    magnon gap, and metamagnetic transition fields (spin-flip / spin-flop). `transition_fields_T` lists the
    first-order transitions, where a spin component along the field jumps by more than 0.02 S.
    """
    b_arr = np.asarray(fields_T, dtype=np.float64).reshape(-1)
    if b_arr.size == 0 or not np.all(np.isfinite(b_arr)):
        raise ValueError("fields_T must be a non-empty sequence of finite floats.")
    u_axis = np.asarray(field_axis, dtype=np.float64).reshape(3)
    unorm = float(np.linalg.norm(u_axis))
    if unorm <= 1.0e-12:
        raise ValueError("field_axis must be non-zero.")
    u_axis = u_axis / unorm
    # Construct a transverse unit vector for canted spin-flop initial seeds
    ref_v = np.array([1.0, 0.0, 0.0]) if abs(u_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_perp = np.cross(u_axis, ref_v)
    u_perp /= float(np.linalg.norm(u_perp))

    n_b = int(b_arr.size)
    m_along = np.zeros(n_b, dtype=np.float64)
    e_per_spin = np.zeros(n_b, dtype=np.float64)
    gap_gamma = np.zeros(n_b, dtype=np.float64)
    layer_spins = np.zeros((n_b, int(n_layers), 3), dtype=np.float64)

    def _solve_at(b_val: float, extra: Sequence[np.ndarray], n_restarts: int, seed_i: int) -> Tuple[Any, Dict[str, Any]]:
        b_vec = float(b_val) * u_axis
        mod = build_vdw_multilayer_lswt(
            layer_spec,
            n_layers=n_layers,
            interlayer_spec=interlayer_spec,
            periodic_c=False,
            field_T=b_vec,
            single_ion_renormalization=single_ion_renormalization,
        )
        m_tot = mod.num_sublattices
        m_cell = m_tot // int(n_layers)

        # Structured initial guesses: FM, A-type AFM, canted spin-flop (20, 50, 80 deg), and continuation
        guesses: List[np.ndarray] = []
        fm_g = np.broadcast_to(u_axis[None, :], (m_tot, 3)).copy()
        guesses.append(fm_g)
        afm_g = np.zeros((m_tot, 3), dtype=np.float64)
        for ell in range(int(n_layers)):
            sgn = 1.0 if (ell % 2 == 0) else -1.0
            afm_g[ell * m_cell : (ell + 1) * m_cell] = sgn * u_axis
        guesses.append(afm_g)
        for ang_deg in (20.0, 50.0, 80.0):
            th = math.radians(ang_deg)
            sf_g = np.zeros((m_tot, 3), dtype=np.float64)
            for ell in range(int(n_layers)):
                sgn = 1.0 if (ell % 2 == 0) else -1.0
                sf_g[ell * m_cell : (ell + 1) * m_cell] = math.cos(th) * u_axis + sgn * math.sin(th) * u_perp
            guesses.append(sf_g)
        guesses = list(extra) if len(extra) == 2 else guesses + list(extra)
        return mod, mod.find_classical_ground_state(n_restarts=n_restarts, seed=seed_i, initial_guesses=guesses)

    prev_dirs: np.ndarray | None = None
    all_dirs: List[np.ndarray] = []
    for ib, b_val in enumerate(b_arr):
        mod, gs = _solve_at(float(b_val), [] if prev_dirs is None else [prev_dirs], 8, int(seed) + ib)
        m_tot = mod.num_sublattices
        m_cell = m_tot // int(n_layers)
        dirs = gs["spin_dirs"]
        prev_dirs = dirs
        all_dirs.append(dirs)
        s_vecs = gs["spin_vectors"]
        e_per_spin[ib] = float(gs["energy_per_spin_meV"])
        m_along[ib] = float(layer_spec.g_factor * np.mean(s_vecs @ u_axis))
        for ell in range(int(n_layers)):
            layer_spins[ib, ell] = np.mean(s_vecs[ell * m_cell : (ell + 1) * m_cell], axis=0)

        d0, _, _ = mod.build_dynamical_matrix((0.0, 0.0, 0.0), dirs)
        col0 = mod.colpa_diagonalize(d0)
        gap_gamma[ib] = float(np.min(col0["omega_plus_meV"])) if col0["dynamically_stable"] else float("nan")

    # First-order transitions: a jump of the spin directions that stays when the field interval is halved repeatedly.
    # Continuous canting, the kink at saturation and the rotation in a tilted field shrink with the interval.
    # The mean M is not enough: with a weak anisotropy K the spins turn by 90 degrees at a spin-flop, but M jumps only
    # by sqrt(K / (z J)) of the saturation.
    m_sat = abs(layer_spec.g_factor) * layer_spec.spin_s
    jump_min = 0.02
    transitions: List[float] = []

    def _mid(lo: Tuple[float, float, np.ndarray], hi: Tuple[float, float, np.ndarray]) -> Tuple[float, float, np.ndarray]:
        b_m = 0.5 * (lo[0] + hi[0])
        _, gs_m = _solve_at(b_m, [lo[2], hi[2]], 1, int(seed))
        return b_m, float(layer_spec.g_factor * np.mean(gs_m["spin_vectors"] @ u_axis)), gs_m["spin_dirs"]

    # Sorted per-spin field-axis components (invariant under layer permutation). Mean magnetization alone can
    # miss an early spin-flop because post-flop canting lies on a straight line through M(0) = 0.
    smooth_tol = 0.005

    def _comp(p: Tuple[float, float, np.ndarray]) -> np.ndarray:
        return np.sort(p[2] @ u_axis)

    def _jump(lo: Tuple[float, float, np.ndarray], hi: Tuple[float, float, np.ndarray]) -> float:
        return float(np.max(np.abs(_comp(hi) - _comp(lo))))

    def _locate(lo: Tuple[float, float, np.ndarray], hi: Tuple[float, float, np.ndarray], width_end: float) -> None:
        if _jump(lo, hi) <= jump_min:
            return
        if abs(hi[0] - lo[0]) <= width_end:
            # A true jump keeps its size in a much narrower interval; a fast continuous rotation does not
            full = _jump(lo, hi)
            for _ in range(6):
                mid = _mid(lo, hi)
                lo, hi = (lo, mid) if _jump(lo, mid) >= _jump(mid, hi) else (mid, hi)
            # At B = 0 the field does not select a direction (isotropic magnets): only a jump of M counts there
            at_zero = lo[0] * hi[0] <= 0.0 and abs(hi[1] - lo[1]) <= jump_min * m_sat
            if _jump(lo, hi) >= 0.5 * full and not at_zero:
                transitions.append(0.5 * (lo[0] + hi[0]))
            return
        mid = _mid(lo, hi)
        if float(np.max(np.abs(_comp(mid) - 0.5 * (_comp(lo) + _comp(hi))))) <= smooth_tol:
            return  # linear in the field: continuous canting
        _locate(lo, mid, width_end)
        _locate(mid, hi, width_end)

    if m_sat > 0.0:
        pts = [(float(b_arr[i]), float(m_along[i]), all_dirs[i]) for i in range(n_b)]
        for lo_p, hi_p in zip(pts[:-1], pts[1:]):
            if _jump(lo_p, hi_p) <= jump_min:
                continue
            m_p = _mid(lo_p, hi_p)
            q1, q3 = _mid(lo_p, m_p), _mid(m_p, hi_p)
            d_comp = np.diff(np.array([_comp(p) for p in (lo_p, q1, m_p, q3, hi_p)]), axis=0)
            if float(np.max(np.abs(d_comp - np.mean(d_comp, axis=0)))) <= smooth_tol:
                continue
            w_end = max(abs(hi_p[0] - lo_p[0]) / 64.0, 1.0e-14 * max(1.0, abs(lo_p[0]), abs(hi_p[0])))
            for c_lo, c_hi in ((lo_p, q1), (q1, m_p), (m_p, q3), (q3, hi_p)):
                _locate(c_lo, c_hi, w_end)

    return {
        "fields_T": b_arr,
        "magnetization_muB_per_ion": m_along,
        "energy_per_spin_meV": e_per_spin,
        "magnon_gap_gamma_meV": gap_gamma,
        "layer_mean_spins": layer_spins,
        "transition_fields_T": transitions,
    }


# ============================================================================
# Mermin-Wagner-Compliant Multi-Sublattice Tyablikov / Callen-RPA T_C / T_N
# ============================================================================


def callen_brillouin_spin_expectation(
    spin_s: float,
    phi: float | np.ndarray,
) -> float | np.ndarray:
    r"""
    Exact Callen (1963) spin-`S` Green's-function magnetization as a function of local magnon
    occupation `Phi >= 0`:

        <S^z>(Phi) = [(S - Phi)(1 + Phi)^{2S+1} + (S + 1 + Phi) Phi^{2S+1}]
                     / [(1 + Phi)^{2S+1} - Phi^{2S+1}].

    Uses an exact cancellation-free polynomial ratio in `eps = 1 / Phi` for `Phi >= 1` and
    `r = Phi / (1 + Phi)` for `0 <= Phi < 1`, remaining accurate to machine precision for all
    `Phi in [0, inf)` and obeying `<S^z>(0) = S`, `<S^z>(Phi -> inf) = S(S+1) / (3 Phi)`.
    """
    s = _validate_spin_s(spin_s)
    n = int(round(2.0 * s + 1.0))
    is_scalar = np.ndim(phi) == 0
    arr = np.asarray(phi, dtype=np.float64)
    if np.any(arr < 0.0) or np.any(np.isnan(arr)):
        raise ValueError("phi must be non-negative and non-NaN.")

    out = np.zeros_like(arr, dtype=np.float64)
    small = arr < 1.0
    if np.any(small):
        p = arr[small]
        r = p / (1.0 + p)
        rn = r ** n
        out[small] = ((s - p) + (s + 1.0 + p) * rn) / (1.0 - rn)

    large = ~small
    if np.any(large):
        p = arr[large]
        eps = np.where(np.isinf(p), 0.0, 1.0 / p)
        # Exact binomial coefficients C(n, k)
        num = np.zeros_like(eps, dtype=np.float64)
        den = np.zeros_like(eps, dtype=np.float64)
        for k in range(1, n + 1):
            cnk = float(math.comb(n, k))
            den += cnk * (eps ** (k - 1))
            if k >= 2:
                cnk1 = float(math.comb(n, k + 1)) if (k + 1) <= n else 0.0
                num += (s * cnk - cnk1) * (eps ** (k - 1))
        out[large] = num / den

    return float(out) if is_scalar else out


def _reciprocal_vectors(lattice_vectors: np.ndarray | None, periodic_dim: int | None) -> Tuple[np.ndarray, int]:
    """Returns `(B_rec [d_per, 3], d_per)` where `B_rec @ A^T = 2*pi * I_{d_per}`."""
    if lattice_vectors is None:
        return np.zeros((0, 3), dtype=np.float64), 0
    lv = np.asarray(lattice_vectors, dtype=np.float64)
    if lv.ndim == 1:
        lv = lv.reshape(1, -1)
    rows = [r for r in lv if float(np.linalg.norm(r)) > 1.0e-12]
    d = len(rows) if periodic_dim is None else int(periodic_dim)
    if d == 0 or len(rows) == 0:
        return np.zeros((0, 3), dtype=np.float64), 0
    if d > len(rows):
        raise ValueError(f"Requested periodic_dim={d} exceeds available lattice_vectors ({len(rows)}).")
    a_mat = np.stack(rows[:d], axis=0)  # (d, 3)
    # Moore-Penrose pseudoinverse gives exact reciprocal basis inside the periodic subspace: A @ B^T = 2*pi I_d
    b_rec = (2.0 * math.pi) * np.linalg.pinv(a_mat).T  # (d, 3)
    return b_rec, d


def _normalize_nk_tuple(nk: int | Sequence[int], d: int) -> Tuple[int, ...]:
    if d == 0:
        return ()
    if isinstance(nk, (int, np.integer)):
        n = int(nk)
        if n < 2:
            raise ValueError(f"nk must be >= 2, got {n}.")
        return (n,) * d
    tup = tuple(int(x) for x in nk)
    if len(tup) != d or any(x < 2 for x in tup):
        raise ValueError(f"nk must have length {d} with entries >= 2, got {nk!r}.")
    return tup


def _build_q_grid_and_weights(
    b_rec: np.ndarray,
    nk_tup: Tuple[int, ...],
    *,
    shift_half: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates uniform fractional BZ grid mapped to Cartesian `q` (`[N_q, 3]`) and uniform weights."""
    d = len(nk_tup)
    if d == 0:
        return np.zeros((1, 3), dtype=np.float64), np.ones(1, dtype=np.float64)
    axes = []
    for n in nk_tup:
        grid = (np.arange(n, dtype=np.float64) + (0.5 if shift_half else 0.0)) / float(n)
        # Wrap to [-0.5, 0.5) so soft modes near Gamma are centered cleanly
        grid = np.where(grid >= 0.5, grid - 1.0, grid)
        axes.append(grid)
    mesh = np.meshgrid(*axes, indexing="ij")
    f_pts = np.stack([m.reshape(-1) for m in mesh], axis=1)  # (N_q, d)
    q_cart = f_pts @ b_rec  # (N_q, 3)
    weights = np.full(q_cart.shape[0], 1.0 / float(q_cart.shape[0]), dtype=np.float64)
    return q_cart, weights


def _build_soft_mesh(b_rec: np.ndarray, nk_tup: Tuple[int, ...], q_soft: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Periodic mesh that is dense around the soft point `q_soft`: `f = t - sin(2 pi t) / (2 pi)` along each axis,
    with weight `df/dt = 1 - cos(2 pi t)`. The trapezoidal sum in `t` resolves `1 / (gap + D q^2)` down to
    `|f| ~ 7 / nk^3`; the soft point itself has zero weight and is omitted.
    """
    d = len(nk_tup)
    f0 = (np.asarray(q_soft, dtype=np.float64) @ np.linalg.pinv(b_rec)).reshape(d)
    axes, wts = [], []
    for i, n in enumerate(nk_tup):
        tt = np.arange(1, n, dtype=np.float64) / float(n)
        f = tt - np.sin(2.0 * math.pi * tt) / (2.0 * math.pi)
        axes.append(f0[i] + np.where(f >= 0.5, f - 1.0, f))
        wts.append((1.0 - np.cos(2.0 * math.pi * tt)) / float(n))
    f_pts = np.stack([m.reshape(-1) for m in np.meshgrid(*axes, indexing="ij")], axis=1)
    w = np.ones(1, dtype=np.float64)
    for wi in wts:
        w = np.outer(w, wi).reshape(-1)
    return f_pts @ b_rec, w


def _select_mesh(
    model: LinearSpinWaveModel, n_dirs: np.ndarray, b_rec: np.ndarray, nk_tup: Tuple[int, ...]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Returns `(q, weights, psi0, gap, highest magnon energy)`; dense around the soft point if the gap is small."""
    q_g, w_g = _build_q_grid_and_weights(b_rec, nk_tup, shift_half=False)
    psi0, min_w, max_w, arg = _eval_rpa_psi_and_phi(model, n_dirs, q_g, w_g, temperature_K=None)
    if len(nk_tup) in (2, 3) and min_w < 0.05 * max(0.0, max_w - min_w):
        q_g, w_g = _build_soft_mesh(b_rec, nk_tup, q_g[arg])
    return q_g, w_g, psi0, min_w, max_w


def _auxiliary_rpa_model(base: LinearSpinWaveModel, spin_lengths: np.ndarray) -> LinearSpinWaveModel:
    """
    Constructs an auxiliary `LinearSpinWaveModel` with effective spin lengths `spin_lengths`
    while keeping the quantum-renormalized SIA `onsite_K_eff_meV = (1 - 1/(2S)) K` fixed.
    """
    return LinearSpinWaveModel(
        num_sublattices=base.num_sublattices,
        bonds=base.bonds,
        spin_lengths=spin_lengths,
        sublattice_positions=base.sublattice_positions,
        lattice_vectors=base.lattice_vectors,
        onsite_anisotropy_meV=base.onsite_K_eff_meV,
        eff_field_meV=base.eff_field_meV,
        g_tensors=base.g_tensors,
        single_ion_renormalization="classical_large_s",
        label=base.label,
        energy_scale_meV=base.energy_scale_meV,
    )


def _eval_rpa_psi_and_phi(
    mod: LinearSpinWaveModel,
    spin_dirs: np.ndarray,
    q_pts: np.ndarray,
    weights: np.ndarray,
    *,
    temperature_K: float | None = None,
    omega_floor_meV: float = 1.0e-12,
) -> Tuple[np.ndarray, float, float, int]:
    """
    Evaluates either the linearized high-`T` RPA kernel `Psi_u = sum_{q, nu} w_q (|U|^2/w_+ + |V|^2/w_-)`
    (`temperature_K is None`) or finite-`T` magnon occupation `Phi_u(T)` (`temperature_K > 0`).
    Returns `(vec_u [M], min_omega_meV, max_omega_meV, argmin_q)`.
    """
    comp = mod._compile_local_bond_coefficients(spin_dirs)
    m_sub = mod.num_sublattices
    acc = np.zeros(m_sub, dtype=np.float64)
    min_w = float("inf")
    max_w = 0.0
    argmin_q = 0
    if temperature_K is None:
        beta: float | None = None
    elif float(temperature_K) == 0.0:
        beta = math.inf
    else:
        beta = 1.0 / (KB_MEV_PER_K * float(temperature_K))

    for iq in range(q_pts.shape[0]):
        d_mat, _, _ = mod.build_dynamical_matrix(q_pts[iq], spin_dirs, compiled=comp)
        col = mod.colpa_diagonalize(d_mat)
        wp = col["omega_plus_meV"]
        wm = col["omega_minus_meV"]
        w_loc_min = float(np.min(wp))
        w_loc_max = float(np.max(wp))
        if w_loc_min < min_w:
            min_w = w_loc_min
            argmin_q = iq
        if w_loc_max > max_w:
            max_w = w_loc_max
        if not col["dynamically_stable"]:
            return np.full(m_sub, float("inf")), min_w, max_w, argmin_q
        t_mat = col["T_paraunitary"]
        u_abs2 = np.abs(t_mat[:m_sub, :m_sub]) ** 2
        v_abs2 = np.abs(t_mat[:m_sub, m_sub:]) ** 2
        wq = float(weights[iq])
        if beta is None:
            inv_wp = 1.0 / np.maximum(wp, omega_floor_meV)
            inv_wm = 1.0 / np.maximum(wm, omega_floor_meV)
            acc += wq * (u_abs2 @ inv_wp + v_abs2 @ inv_wm)
        elif math.isinf(beta):
            acc += wq * np.sum(v_abs2, axis=1)
        else:
            nb_p = 1.0 / np.expm1(np.minimum(700.0, beta * np.maximum(wp, omega_floor_meV)))
            nb_m = 1.0 / np.expm1(np.minimum(700.0, beta * np.maximum(wm, omega_floor_meV)))
            acc += wq * (u_abs2 @ nb_p + v_abs2 @ (1.0 + nb_m))
    return acc, min_w, max_w, argmin_q


@dataclass(frozen=True)
class TyablikovResult:
    tc_K: float
    tc_mean_field_K: float
    fluctuation_suppression_ratio: float
    mermin_wagner_disordered: bool
    magnon_gap_meV: float
    magnon_bandwidth_meV: float
    periodic_dim: int
    critical_mode_profile: np.ndarray
    spin_dirs: np.ndarray
    psi_integral_per_meV: np.ndarray


def _percolates_along_reciprocal_axis(model: LinearSpinWaveModel, b_vec: np.ndarray, tol: float = 1.0e-9) -> bool:
    """
    Returns True iff nonzero bonds form at least one closed cycle with non-vanishing phase winding
    along `b_vec` (so `D(q + q_c b_vec)` cannot be gauged back to `D(q)` by a sublattice phase).
    """
    m_sub = int(model.num_sublattices)
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(m_sub)]
    for b in model.bonds:
        if float(np.max(np.abs(b.j_meV))) <= 1.0e-15:
            continue
        d_phase = float(np.dot(b.delta_pos, b_vec))
        u, v = int(b.u), int(b.v)
        adj[u].append((v, d_phase))
        adj[v].append((u, -d_phase))

    phi: List[float | None] = [None] * m_sub
    for root in range(m_sub):
        if phi[root] is not None:
            continue
        phi[root] = 0.0
        stack = [root]
        while stack:
            u = stack.pop()
            pu = phi[u]
            assert pu is not None
            for v, dp in adj[u]:
                pv = phi[v]
                if pv is None:
                    phi[v] = pu + dp
                    stack.append(v)
                elif abs(pv - (pu + dp)) > tol:
                    return True
    return False


def _rpa_mesh_spec(
    model: LinearSpinWaveModel,
    periodic_dim: int | None,
    nk: int | Sequence[int],
) -> Tuple[np.ndarray, int, Tuple[int, ...]]:
    b_rec, dim = _reciprocal_vectors(model.lattice_vectors, periodic_dim)
    shape = _normalize_nk_tuple(nk, dim)
    # Repeating uncoupled planes (or a finite open slab embedded in a 3D supercell) has no dispersion
    # along the stacking reciprocal axis and must remain subject to 2D Mermin-Wagner physics.
    if periodic_dim is None and dim == 3 and not _percolates_along_reciprocal_axis(model, b_rec[2]):
        b_rec, dim = _reciprocal_vectors(model.lattice_vectors, 2)
        shape = shape[:2]
    return b_rec, dim, shape


def solve_tyablikov_callen_tc(
    lswt_model: LinearSpinWaveModel,
    *,
    spin_dirs: np.ndarray | None = None,
    nk: int | Sequence[int] = 48,
    periodic_dim: int | None = None,
    mermin_wagner_gap_tol_meV: float = 1.0e-6,
    max_iter: int = 80,
    tol: float = 1.0e-10,
) -> TyablikovResult:
    """
    Computes the multi-sublattice Tyablikov / Callen–RPA critical temperature `T_C / T_N` [`K`]
    for arbitrary quantum spin `S`, strictly enforcing Mermin–Wagner (`tc_K = 0`) for gapless
    isotropic 1D/2D magnets.
    """
    if spin_dirs is None:
        gs = lswt_model.find_classical_ground_state()
        n_dirs = gs["spin_dirs"]
    else:
        n_dirs = np.asarray(spin_dirs, dtype=np.float64).reshape(lswt_model.num_sublattices, 3)
    lswt_model.audit_stationarity(n_dirs, strict=True)
    _check_finite(mermin_wagner_gap_tol_meV, "mermin_wagner_gap_tol_meV")
    _check_finite(tol, "tol")

    b_rec, d_per, nk_tup = _rpa_mesh_spec(lswt_model, periodic_dim, nk)

    # Use mean-field reference from T=0 local molecular field: k_B T_MF = (S+1)/3 * mean(h_mol . n)
    _, h_mol, _ = lswt_model.coherent_state_energy_and_molecular_field(n_dirs)
    h_long = np.sum(h_mol * n_dirs, axis=1)
    s_arr = lswt_model.spin_lengths.copy()
    tc_mf_K = float(np.mean(((s_arr + 1.0) / 3.0) * np.maximum(0.0, h_long)) / KB_MEV_PER_K)

    # The Gamma-inclusive mesh gives the gap (Mermin-Wagner); the integrals use a mesh fitted to the gap
    q_use, w_use, psi0, min_w, max_w = _select_mesh(lswt_model, n_dirs, b_rec, nk_tup)
    bw = max(0.0, max_w - min_w)
    has_field = float(np.max(np.abs(lswt_model.eff_field_meV))) > 1.0e-9

    if d_per <= 2 and min_w <= float(mermin_wagner_gap_tol_meV) and not has_field:
        return TyablikovResult(
            tc_K=0.0,
            tc_mean_field_K=tc_mf_K,
            fluctuation_suppression_ratio=0.0,
            mermin_wagner_disordered=True,
            magnon_gap_meV=float(min_w),
            magnon_bandwidth_meV=float(bw),
            periodic_dim=d_per,
            critical_mode_profile=np.zeros(lswt_model.num_sublattices, dtype=np.float64),
            spin_dirs=n_dirs,
            psi_integral_per_meV=np.full(lswt_model.num_sublattices, float("inf"), dtype=np.float64),
        )

    if has_field:
        # An external field induces <S^z> > 0 at every temperature; no zero-moment transition exists.
        return TyablikovResult(
            tc_K=math.nan,
            tc_mean_field_K=tc_mf_K,
            fluctuation_suppression_ratio=math.nan,
            mermin_wagner_disordered=False,
            magnon_gap_meV=float(min_w),
            magnon_bandwidth_meV=float(bw),
            periodic_dim=d_per,
            critical_mode_profile=np.full(lswt_model.num_sublattices, math.nan, dtype=np.float64),
            spin_dirs=n_dirs,
            psi_integral_per_meV=psi0,
        )

    # Homogeneous degree-1 Callen-Krein-Rutman fixed point: F_u(m_bar) = S_u(S_u + 1) / (3 Psi_u(m_bar)) = (k_B T_c) m_bar_u
    m_bar = s_arr.copy()
    m_bar /= float(np.mean(m_bar))
    kt_c = 0.0
    psi_cur = psi0
    for _ in range(int(max_iter)):
        aux = _auxiliary_rpa_model(lswt_model, m_bar)
        psi_cur, _, _, _ = _eval_rpa_psi_and_phi(aux, n_dirs, q_use, w_use, temperature_K=None)
        if not np.all(np.isfinite(psi_cur)) or np.any(psi_cur <= 0.0):
            kt_c = 0.0
            break
        f_vec = (s_arr * (s_arr + 1.0)) / (3.0 * psi_cur)
        lam_new = float(np.sum(f_vec) / np.sum(m_bar))
        m_next = f_vec / max(lam_new, 1.0e-300)
        m_next /= float(np.mean(m_next))
        err = float(np.max(np.abs(m_next - m_bar))) + abs(lam_new - kt_c) / max(1.0, abs(lam_new))
        m_bar = m_next
        kt_c = lam_new
        if err <= float(tol):
            break

    tc_K = float(kt_c / KB_MEV_PER_K)
    ratio = float(tc_K / tc_mf_K) if tc_mf_K > 0.0 else 0.0
    return TyablikovResult(
        tc_K=tc_K,
        tc_mean_field_K=tc_mf_K,
        fluctuation_suppression_ratio=ratio,
        mermin_wagner_disordered=False,
        magnon_gap_meV=float(min_w),
        magnon_bandwidth_meV=float(bw),
        periodic_dim=d_per,
        critical_mode_profile=m_bar,
        spin_dirs=n_dirs,
        psi_integral_per_meV=psi_cur,
    )


def scan_tyablikov_magnetization(
    lswt_model: LinearSpinWaveModel,
    temperatures_K: Sequence[float],
    *,
    spin_dirs: np.ndarray | None = None,
    nk: int | Sequence[int] = 24,
    periodic_dim: int | None = None,
    max_iter: int = 120,
    tol: float = 1.0e-7,
) -> Dict[str, Any]:
    """
    Solves the self-consistent finite-temperature Callen–RPA magnetization `m_u(T) = <S_u^z>(T)`
    across `temperatures_K`.
    """
    t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if t_arr.size == 0 or np.any(t_arr < 0.0) or not np.all(np.isfinite(t_arr)):
        raise ValueError("temperatures_K must be non-empty non-negative finite floats.")

    tc_res = solve_tyablikov_callen_tc(lswt_model, spin_dirs=spin_dirs, nk=nk, periodic_dim=periodic_dim)
    n_dirs = tc_res.spin_dirs
    b_rec, d_per, nk_tup = _rpa_mesh_spec(lswt_model, periodic_dim, nk)
    q_pts, weights, _, _, _ = _select_mesh(lswt_model, n_dirs, b_rec, nk_tup)
    _check_finite(tol, "tol")
    s_arr = lswt_model.spin_lengths.copy()
    m_sub = lswt_model.num_sublattices
    has_field = float(np.max(np.abs(lswt_model.eff_field_meV))) > 1.0e-9

    m_out = np.zeros((t_arr.size, m_sub), dtype=np.float64)
    converged = np.ones(t_arr.size, dtype=bool)
    m_cur = s_arr.copy()
    order = np.argsort(t_arr)
    for idx in order:
        tv = float(t_arr[idx])
        if (not has_field) and tv > 0.0 and (tc_res.mermin_wagner_disordered or tv >= tc_res.tc_K):
            m_out[idx] = 0.0
            continue
        # Fixed point m = G(m) with Anderson mixing (plain iteration converges slowly near T_c).
        m_est = np.maximum(m_cur, 0.1 * s_arr)
        hist_m: List[np.ndarray] = []
        hist_r: List[np.ndarray] = []
        done = False
        for _ in range(int(max_iter)):
            aux = _auxiliary_rpa_model(lswt_model, m_est)
            phi_u, _, _, _ = _eval_rpa_psi_and_phi(aux, n_dirs, q_pts, weights, temperature_K=tv)
            if not np.all(np.isfinite(phi_u)):
                m_est = np.full(m_sub, math.nan, dtype=np.float64)
                break
            res = np.array(
                [callen_brillouin_spin_expectation(float(s_arr[u]), float(phi_u[u])) for u in range(m_sub)],
                dtype=np.float64,
            ) - m_est
            hist_m.append(m_est)
            hist_r.append(res)
            m_next = m_est + res
            if len(hist_r) >= 2:
                n_h = min(4, len(hist_r))
                dr = np.array([hist_r[-i] - hist_r[-i - 1] for i in range(1, n_h)]).T
                dm = np.array([hist_m[-i] - hist_m[-i - 1] for i in range(1, n_h)]).T
                gam = np.linalg.lstsq(dr, res, rcond=1.0e-10)[0]
                m_next = m_next - (dm + dr) @ gam
            m_next = np.clip(m_next, 0.2 * m_est, s_arr)
            step = float(np.max(np.abs(m_next - m_est)))
            m_est = m_next
            if step <= float(tol) * float(np.max(s_arr)):
                done = True
                break
        converged[idx] = done
        m_out[idx] = m_est
        if np.all(np.isfinite(m_est)):
            m_cur = m_est.copy()

    return {
        "temperatures_K": t_arr,
        "sublattice_magnetization": m_out,
        "order_parameter_ratio": np.mean(m_out / s_arr[None, :], axis=1),
        "converged": converged,
        "tc_K": tc_res.tc_K,
        "mermin_wagner_disordered": tc_res.mermin_wagner_disordered,
    }


# ============================================================================
# Four-State / Multi-Configuration DFT+SOC Anisotropic Exchange Extractor
# ============================================================================


@dataclass(frozen=True)
class SpinConfigEnergySample:
    """One supercell spin configuration `{S_i}` (magnitude = `S_i`) and its DFT+SOC total energy."""

    spin_vectors: np.ndarray  # shape (N_sites, 3)
    energy: float
    label: str = ""

    def __post_init__(self) -> None:
        sv = np.asarray(self.spin_vectors, dtype=np.float64)
        if sv.ndim != 2 or sv.shape[1] != 3 or not np.all(np.isfinite(sv)):
            raise ValueError(f"spin_vectors must be finite array of shape (N_sites, 3), got {sv.shape}.")
        object.__setattr__(self, "spin_vectors", sv.copy())
        object.__setattr__(self, "energy", _check_finite(self.energy, "energy"))


def fit_four_state_anisotropic_exchange(
    samples: Sequence[SpinConfigEnergySample],
    *,
    mode: Literal["isotropic", "xxz_sia", "full_3x3_target_bond"] = "xxz_sia",
    target_bond: Tuple[int, int] = (0, 1),
    bond_shells: Sequence[Sequence[Tuple[int, int]]] | None = None,
    energy_unit: str = "meV",
    rcond_min: float = 1.0e-10,
) -> Dict[str, Any]:
    """
    Extracts bilinear exchange tensors and single-ion anisotropy `D_SIA (S_i^z)^2` from
    collinear / non-collinear DFT+SOC supercell total energies via linear least squares with
    SVD rank-deficiency guardrails and leave-one-out jackknife uncertainties.
    """
    from .units import energy_to_mev

    if len(samples) < 2:
        raise ValueError("At least 2 SpinConfigEnergySample configurations are required.")
    n_sites = samples[0].spin_vectors.shape[0]
    for s in samples:
        if s.spin_vectors.shape[0] != n_sites:
            raise ValueError("All SpinConfigEnergySample entries must have the same number of sites.")

    y_mev = np.array([energy_to_mev(s.energy, energy_unit) for s in samples], dtype=np.float64)
    n_cfg = len(samples)

    if mode == "full_3x3_target_bond":
        u, v = int(target_bond[0]), int(target_bond[1])
        # Fit E = E0 + sum_{a,b} J_{ab} S_u^a S_v^b + D_SIA * sum_i (S_i^z)^2
        #     + sum_k J_k sum_{(i, j) in shell k} S_i . S_j for background shells given via bond_shells
        shells = [[(int(i), int(j)) for i, j in sh] for sh in (bond_shells or ())]
        if any({i, j} == {u, v} for sh in shells for i, j in sh):
            raise ValueError("bond_shells must not contain target_bond in mode='full_3x3_target_bond'.")
        param_names = ["E0_meV"] + [f"J_{a}{b}_meV" for a in "xyz" for b in "xyz"] + ["D_SIA_meV"]
        param_names += [f"J_iso_shell{k}_meV" for k in range(len(shells))]
        design = np.zeros((n_cfg, len(param_names)), dtype=np.float64)
        for ic, samp in enumerate(samples):
            sv = samp.spin_vectors
            design[ic, 0] = 1.0
            su = sv[u]
            sv_v = sv[v]
            design[ic, 1:10] = np.outer(su, sv_v).reshape(9)
            design[ic, 10] = float(np.sum(sv[:, 2] ** 2))
            for k, sh in enumerate(shells):
                design[ic, 11 + k] = sum(float(np.dot(sv[i], sv[j])) for i, j in sh)
    else:
        if bond_shells is None:
            shells = [[(int(target_bond[0]), int(target_bond[1]))]]
        else:
            shells = [list(sh) for sh in bond_shells]
        if mode == "isotropic":
            param_names = ["E0_meV"] + [f"J_iso_shell{k}_meV" for k in range(len(shells))]
            design = np.zeros((n_cfg, len(param_names)), dtype=np.float64)
            for ic, samp in enumerate(samples):
                sv = samp.spin_vectors
                design[ic, 0] = 1.0
                for k, sh in enumerate(shells):
                    design[ic, 1 + k] = sum(float(np.dot(sv[i], sv[j])) for i, j in sh)
        elif mode == "xxz_sia":
            param_names = ["E0_meV"]
            for k in range(len(shells)):
                param_names.extend([f"J_xy_shell{k}_meV", f"J_zz_shell{k}_meV"])
            param_names.append("D_SIA_meV")
            design = np.zeros((n_cfg, len(param_names)), dtype=np.float64)
            for ic, samp in enumerate(samples):
                sv = samp.spin_vectors
                design[ic, 0] = 1.0
                col = 1
                for sh in shells:
                    design[ic, col] = sum(float(sv[i, 0] * sv[j, 0] + sv[i, 1] * sv[j, 1]) for i, j in sh)
                    design[ic, col + 1] = sum(float(sv[i, 2] * sv[j, 2]) for i, j in sh)
                    col += 2
                design[ic, col] = float(np.sum(sv[:, 2] ** 2))
        else:
            raise ValueError(f"Unsupported mode {mode!r}.")

    n_params = len(param_names)
    if n_cfg < n_params:
        raise ValueError(f"Underdetermined fit: {n_cfg} configurations for {n_params} parameters ({param_names}).")

    svals = np.linalg.svd(design, compute_uv=False)
    s_max = float(svals[0]) if svals.size > 0 else 0.0
    s_min = float(svals[-1]) if svals.size > 0 else 0.0
    if s_max <= 0.0 or (s_min / s_max) < float(rcond_min):
        raise ValueError(
            f"Rank-deficient spin-configuration design matrix for mode={mode!r} "
            f"(s_min/s_max = {s_min / max(s_max, 1.0e-300):.3e} < {rcond_min:.1e}); "
            "add non-collinear/rotated configurations to separate exchange anisotropy from SIA."
        )

    theta, _, _, _ = np.linalg.lstsq(design, y_mev, rcond=None)
    resid = y_mev - design @ theta
    rms_err = float(np.sqrt(np.mean(resid ** 2)))

    # Leave-one-out jackknife uncertainties when overdetermined
    jack_se: Dict[str, float] | None = None
    if n_cfg > n_params:
        loo = []
        for drop in range(n_cfg):
            d_sub = np.delete(design, drop, axis=0)
            y_sub = np.delete(y_mev, drop, axis=0)
            sv_sub = np.linalg.svd(d_sub, compute_uv=False)
            if sv_sub[-1] / max(sv_sub[0], 1.0e-300) >= float(rcond_min):
                th_sub, _, _, _ = np.linalg.lstsq(d_sub, y_sub, rcond=None)
                loo.append(th_sub)
        if len(loo) >= 2:
            loo_arr = np.asarray(loo, dtype=np.float64)
            mean_loo = np.mean(loo_arr, axis=0)
            m_j = float(loo_arr.shape[0])
            se_vec = np.sqrt(((m_j - 1.0) / m_j) * np.sum((loo_arr - mean_loo[None, :]) ** 2, axis=0))
            jack_se = {name: float(se_vec[i]) for i, name in enumerate(param_names)}

    params = {name: float(theta[i]) for i, name in enumerate(param_names)}
    out: Dict[str, Any] = {
        "mode": mode,
        "parameters_meV": params,
        "rms_residual_meV": rms_err,
        "condition_number": float(s_max / s_min),
        "jackknife_se_meV": jack_se,
    }
    if mode == "full_3x3_target_bond":
        j_mat = theta[1:10].reshape(3, 3)
        j_iso = float(np.trace(j_mat) / 3.0)
        a_anti = 0.5 * (j_mat - j_mat.T)
        dm_vec = np.array([a_anti[1, 2], a_anti[2, 0], a_anti[0, 1]], dtype=np.float64)
        out["j_tensor_3x3_meV"] = j_mat
        out["j_iso_meV"] = j_iso
        out["dm_vector_meV"] = dm_vec
        out["d_sia_meV"] = float(theta[10])
    return out
