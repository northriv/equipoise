# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Single-Ion Crystal-Field + Spin-Orbit Solvers & Gauge-Fixed Pseudospin Downfolding
==================================================================================

Implements Stages 1 (`single_ion`) and 2 (`project`) of Equipoise's configurable
microscopic-to-experiment downfolding pipeline in pure Python + NumPy (zero `sympy`
or `scipy` dependencies):

1. **Common Morphism & Provenance Types (`StageKind`, `ProjectionCertificate`,
   `OperatorDictionary`, `StageResult`)**:
   - Explicitly separates exact spectrum-preserving transformations (`exact_solver`,
     `exact_unitary`) from low-energy subspace projections (`subspace_projection`).
   - Carries an `OperatorDictionary` (`V^dag O_micro V`) transforming both the
     Hamiltonian and physical observables (magnetic dipole moment
     `mu = -mu_B (L + g_s S)`, total spin `S`, orbital angular momentum `L`),
     preventing loss of anisotropic `g`-tensors, Zero-Field Splitting (`D_ZFS`),
     and discarded-multiplet **Van Vleck susceptibility** (`chi_VV`).
   - Issues a measured `ProjectionCertificate` recording subspace energy spread,
     excitation gap `Delta_gap`, minimum overlap singular value `sigma_min`,
     leakage weight `w_leak`, and temperature validity window, raising
     `ProjectionRefusalError` when asked to cut through a degenerate multiplet
     (such as projecting a cubic `Gamma_8` quartet into a doublet).

2. **`RareEarthJMultipletCEF` (`4f^1` .. `4f^13`, `Ce3+` .. `Yb3+`)**:
   - Pure-Python Racah factorial Wigner `3j` & `6j` symbols, exact Hund's-rule
     ground-`J` multiplet `(L, S, J, g_J)`, Hutchings (1964) Stevens factors
     `(alpha_J, beta_J, gamma_J)`, spherical tensor operators `J_q^(p)`, Hutchings
     Stevens equivalent operators `O_k^q` (`k = 2, 4, 6`), cubic `(B_4, B_6)` and
     Lea-Leask-Wolf `(W, x)` parametrizations.

3. **`TransitionMetalIonCEF` (`t2g^1` .. `t2g^5` and full 5-orbital `d^1` .. `d^9`)**:
   - Exact second-quantized Fock-space diagonalization over real cubic `d` harmonics
     `{d_yz, d_zx, d_xy, d_{x^2-y^2}, d_{3z^2-r^2}}` (`dim <= 252`), using exact
     `L = 2` angular momentum matrices (automatically enforcing the `t_2g` TP sign
     `P_{t2g} L P_{t2g} = -l_{t2g}`), octahedral `10Dq`, `[111]` trigonal field
     `Delta_trig`, `[001]` tetragonal & orthorhombic fields, single-electron
     spin-orbit coupling `zeta_soc L . S`, and rotationally invariant Coulomb
     interactions (Kanamori `(U, J_H)` on 3-orbital `t2g^n`; `SO(3)`-invariant
     Slater-Condon `(F^0, F^2, F^4)` parameterized by `(U, J_H)` or `(F2, F4)` on
     5-orbital `d^n`).

4. **Canonical Gauge Fixing & Single-Ion Thermodynamics**:
   - Fixes Kramers-doublet (`S_eff = 1/2`) `SU(2)` basis ambiguity via time-reversal
     pairing `|-> = Theta |+>` and `SO(3)` polar decomposition of `L + g_s S`,
     keeping pseudospin axes `(S^x, S^y, S^z)` locked to the cubic `(x, y, z)`
     frame (compatible with `jkgamma.uniaxial_g_tensor_cubic`) while recording both
     signed (`det(g_signed) < 0` for `t2g^5` `j_eff = 1/2`) and positive-chirality
     `g`-tensors.
   - Fixes `S_eff >= 1` (`d_eff >= 3`, e.g. `d^8` `Ni2+` `S = 1`) via `SO(3)`-aligned
     Condon-Shortley spin-projection gauge fixing and extracts the traceless `3 x 3`
     Zero-Field Splitting tensor `D_ZFS` (`H_ZFS = S . D_ZFS . S`, axial `D` &
     rhombic `E`).
   - Evaluates exact zero-field Kubo-Van Vleck linear susceptibility `chi_{ab}(T)`
     (using a smooth `C^infty` divided-difference kernel across Curie and Van Vleck
     regimes), finite-field magnetization `M(B, T)` (with optional self-consistent
     Weiss molecular field), variance specific heat `C(T, B)`, and statistical
     magnetic entropy `S_mag(T, B)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import functools
from itertools import combinations
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .jkgamma import CRYST_TO_CUBIC_MATRIX
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    MEV_TO_INV_CM,
    MEV_TO_K,
    MU_B_PER_ION_TO_EMU_PER_MOL,
    MUB_MEV_PER_T,
    R_GAS_J_PER_MOL_K,
    convert_energy,
    energy_to_mev,
)

# Right-handed orthonormal C3 ([111] = c-axis of corundum/ruby) -> cubic (x, y, z) rotation matrix:
#   col 0 (X_c3) = [1, 1, -2] / sqrt(6)
#   col 1 (Y_c3) = [-1, 1, 0] / sqrt(2)
#   col 2 (Z_c3) = [1, 1, 1]  / sqrt(3)   (trigonal C3 axis || [111])
TRIGONAL_C3_TO_CUBIC_MATRIX: np.ndarray = CRYST_TO_CUBIC_MATRIX.copy()


def direction_c3_to_cubic(theta_deg: float = 0.0, phi_deg: float = 0.0, frame: np.ndarray | None = None) -> np.ndarray:
    """
    Converts spherical angles `(theta_deg, phi_deg)` measured from the trigonal `C_3` (`c || [111]`)
    axis (`theta = 0` along `Z_c3 = [1, 1, 1]/sqrt(3)`; `theta = 90, phi = 0` along
    `X_c3 = [1, 1, -2]/sqrt(6)`; `theta = 90, phi = 90` along `Y_c3 = [-1, 1, 0]/sqrt(2)`)
    into a unit vector `(u_x, u_y, u_z)` in the octahedral cubic `(x, y, z)` frame.
    """
    th = math.radians(float(theta_deg))
    ph = math.radians(float(phi_deg))
    st = math.sin(th)
    v_c3 = np.array([st * math.cos(ph), st * math.sin(ph), math.cos(th)], dtype=np.float64)
    return (TRIGONAL_C3_TO_CUBIC_MATRIX if frame is None else frame) @ v_c3


def _c3_frame(shell: str) -> np.ndarray:
    """Axes (columns) of the C3 frame: the Stevens parameters B43, B63 of a rare-earth ion describe a C3 axis along z; for d ions it is [111]."""
    return np.eye(3) if str(shell).strip().lower() in _RARE_EARTH_ALIASES else TRIGONAL_C3_TO_CUBIC_MATRIX


def field_c3_to_cubic(
    b_mag_T: float,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    frame: np.ndarray | None = None,
) -> Tuple[float, float, float]:
    """
    Converts magnetic field magnitude `b_mag_T` [in `Tesla`] and polar/azimuthal angles
    `(theta_deg, phi_deg)` relative to the trigonal `C_3` (`c || [111]`) axis into cubic `(Bx, By, Bz)`.
    """
    vec = float(b_mag_T) * direction_c3_to_cubic(theta_deg=theta_deg, phi_deg=phi_deg, frame=frame)
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def racah_bc_to_slater_f2_f4(racah_B: float, racah_C: float) -> Tuple[float, float]:
    """
    Converts Racah `d`-shell electrostatic parameters `(B, C)` into Condon-Shortley **unnormalized**
    Slater radial integrals `(F^2, F^4)` (where `F_2 = F^2 / 49`, `F_4 = F^4 / 441`,
    `B = F_2 - 5 F_4`, `C = 35 F_4`):
        `F^2 = 49 * B + 7 * C`,   `F^4 = (63 / 5) * C = 12.6 * C`.
    """
    b_val = float(racah_B)
    c_val = float(racah_C)
    return (49.0 * b_val + 7.0 * c_val, 12.6 * c_val)


def slater_f2_f4_to_racah_bc(slater_F2: float, slater_F4: float) -> Tuple[float, float]:
    """
    Inverse conversion from unnormalized Condon-Shortley Slater integrals `(F^2, F^4)` to Racah `(B, C)`:
        `B = F^2 / 49 - (5 / 441) * F^4`,   `C = (5 / 63) * F^4`.
    """
    f2 = float(slater_F2)
    f4 = float(slater_F4)
    return (f2 / 49.0 - (5.0 / 441.0) * f4, (5.0 / 63.0) * f4)


class ProjectionRefusalError(ValueError):
    """Raised when a downfolding projection violates multiplet-gap or leakage guardrails."""


class StageKind(str, Enum):
    """Distinguishes exact transformations from approximate subspace projections."""

    EXACT_SOLVER = "exact_solver"
    EXACT_UNITARY = "exact_unitary"
    SUBSPACE_PROJECTION = "subspace_projection"
    OBSERVABLE_FORWARD = "observable_forward"


# ============================================================================
# 1. Pure-Python Exact Wigner 3j / 6j Symbols & Angular Momentum Matrices
# ============================================================================


@functools.lru_cache(maxsize=65536)
def _wigner_3j_twice(J1: int, J2: int, J3: int, M1: int, M2: int, M3: int) -> float:
    """Exact Racah factorial formula for Wigner 3j with doubled integer arguments `J_i = 2 j_i`."""
    if M1 + M2 + M3 != 0:
        return 0.0
    if abs(M1) > J1 or abs(M2) > J2 or abs(M3) > J3:
        return 0.0
    if ((J1 + M1) & 1) or ((J2 + M2) & 1) or ((J3 + M3) & 1) or ((J1 + J2 + J3) & 1):
        return 0.0
    if J3 < abs(J1 - J2) or J3 > J1 + J2:
        return 0.0

    a = (J1 + J2 - J3) // 2
    b = (J1 - J2 + J3) // 2
    c = (-J1 + J2 + J3) // 2
    d = (J1 + J2 + J3) // 2 + 1
    e1, e2 = (J1 + M1) // 2, (J1 - M1) // 2
    f1, f2 = (J2 + M2) // 2, (J2 - M2) // 2
    g1, g2 = (J3 + M3) // 2, (J3 - M3) // 2

    u1 = (J2 - J3 - M1) // 2
    u2 = (J1 - J3 + M2) // 2
    t_min = max(0, u1, u2)
    t_max = min(a, e2, f1)
    if t_min > t_max:
        return 0.0

    fact = math.factorial
    log_pref = 0.5 * (
        math.lgamma(a + 1)
        + math.lgamma(b + 1)
        + math.lgamma(c + 1)
        - math.lgamma(d + 1)
        + math.lgamma(e1 + 1)
        + math.lgamma(e2 + 1)
        + math.lgamma(f1 + 1)
        + math.lgamma(f2 + 1)
        + math.lgamma(g1 + 1)
        + math.lgamma(g2 + 1)
    )
    phase_pref = -1.0 if (((J1 - J2 - M3) // 2) & 1) else 1.0
    s = 0.0
    for t in range(t_min, t_max + 1):
        denom = (
            fact(t)
            * fact(a - t)
            * fact(e2 - t)
            * fact(f1 - t)
            * fact(t - u1)
            * fact(t - u2)
        )
        s += (-1.0 if (t & 1) else 1.0) / float(denom)
    return phase_pref * math.exp(log_pref) * s


def wigner_3j(j1: float, j2: float, j3: float, m1: float, m2: float, m3: float) -> float:
    """Computes the exact Wigner 3j symbol `(j1 j2 j3; m1 m2 m3)` for integer or half-integer spins."""
    return _wigner_3j_twice(
        int(round(2.0 * j1)),
        int(round(2.0 * j2)),
        int(round(2.0 * j3)),
        int(round(2.0 * m1)),
        int(round(2.0 * m2)),
        int(round(2.0 * m3)),
    )


@functools.lru_cache(maxsize=32768)
def _wigner_6j_twice(J1: int, J2: int, J3: int, J4: int, J5: int, J6: int) -> float:
    """Exact Racah formula for Wigner 6j `{j1 j2 j3; j4 j5 j6}` with doubled integer arguments."""
    tris = ((J1, J2, J3), (J1, J5, J6), (J4, J2, J6), (J4, J5, J3))
    for a, b, c in tris:
        if ((a + b + c) & 1) or c < abs(a - b) or c > a + b:
            return 0.0

    def _log_tri(a: int, b: int, c: int) -> float:
        return 0.5 * (
            math.lgamma((a + b - c) // 2 + 1)
            + math.lgamma((a - b + c) // 2 + 1)
            + math.lgamma((-a + b + c) // 2 + 1)
            - math.lgamma((a + b + c) // 2 + 2)
        )

    log_pref = sum(_log_tri(a, b, c) for a, b, c in tris)
    t1 = (J1 + J2 + J3) // 2
    t2 = (J1 + J5 + J6) // 2
    t3 = (J4 + J2 + J6) // 2
    t4 = (J4 + J5 + J3) // 2
    q1 = (J1 + J2 + J4 + J5) // 2
    q2 = (J2 + J3 + J5 + J6) // 2
    q3 = (J3 + J1 + J6 + J4) // 2

    k_min = max(t1, t2, t3, t4)
    k_max = min(q1, q2, q3)
    if k_min > k_max:
        return 0.0

    fact = math.factorial
    s = 0.0
    for k in range(k_min, k_max + 1):
        sign = -1.0 if (k & 1) else 1.0
        log_term = (
            math.lgamma(k + 2)
            - math.lgamma(k - t1 + 1)
            - math.lgamma(k - t2 + 1)
            - math.lgamma(k - t3 + 1)
            - math.lgamma(k - t4 + 1)
            - math.lgamma(q1 - k + 1)
            - math.lgamma(q2 - k + 1)
            - math.lgamma(q3 - k + 1)
        )
        s += sign * math.exp(log_pref + log_term)
    return s


def wigner_6j(j1: float, j2: float, j3: float, j4: float, j5: float, j6: float) -> float:
    """Computes the exact Wigner 6j symbol `{j1 j2 j3; j4 j5 j6}`."""
    return _wigner_6j_twice(
        int(round(2.0 * j1)),
        int(round(2.0 * j2)),
        int(round(2.0 * j3)),
        int(round(2.0 * j4)),
        int(round(2.0 * j5)),
        int(round(2.0 * j6)),
    )


def clebsch_gordan(j1: float, j2: float, m1: float, m2: float, j: float, m: float) -> float:
    """Computes `<j1 m1, j2 m2 | j m>`."""
    phase_exp = int(round(j1 - j2 + m))
    phase = -1.0 if (phase_exp & 1) else 1.0
    return phase * math.sqrt(2.0 * j + 1.0) * wigner_3j(j1, j2, j, m1, m2, -m)


def gaunt_ckq(l1: int, l2: int, m1: int, m2: int, k: int, q: int) -> float:
    """Spherical-harmonic matrix element `<l1 m1 | C^(k)_q | l2 m2>` where `C^(k)_q = sqrt(4 pi / (2k+1)) Y_kq`."""
    p1 = -1.0 if (l1 & 1) else 1.0
    p2 = -1.0 if ((l1 - m1) & 1) else 1.0
    return (
        p1
        * p2
        * math.sqrt((2 * l1 + 1) * (2 * l2 + 1))
        * wigner_3j(l1, k, l2, 0, 0, 0)
        * wigner_3j(l1, k, l2, -m1, q, m2)
    )


def spin_matrices(S: float) -> Dict[str, np.ndarray]:
    """
    Constructs standard Condon-Shortley angular momentum matrices `(Sx, Sy, Sz, Splus, Sminus, S2)`
    in descending `m = +S, S-1, ..., -S` order (`dim = 2S + 1`).
    """
    two_s = int(round(2.0 * float(S)))
    if two_s < 0 or abs(two_s - 2.0 * float(S)) > 1e-9:
        raise ValueError(f"Spin S must be a non-negative integer or half-integer, got {S}")
    dim = two_s + 1
    s_val = 0.5 * two_s
    m_vals = np.array([s_val - idx for idx in range(dim)], dtype=np.float64)
    sz = np.diag(m_vals).astype(np.complex128)
    sp = np.zeros((dim, dim), dtype=np.complex128)
    for j in range(1, dim):
        m = m_vals[j]
        sp[j - 1, j] = math.sqrt(max(0.0, s_val * (s_val + 1.0) - m * (m + 1.0)))
    sm = sp.conj().T
    sx = 0.5 * (sp + sm)
    sy = -0.5j * (sp - sm)
    s2 = (s_val * (s_val + 1.0)) * np.eye(dim, dtype=np.complex128)
    return {"Sx": sx, "Sy": sy, "Sz": sz, "Splus": sp, "Sminus": sm, "S2": s2}


def time_reversal_matrix_spin(S: float) -> np.ndarray:
    """
    Returns the unitary part `U_Theta` of time reversal `Theta = U_Theta K` in the standard
    Condon-Shortley `|S, m>` basis (`m = +S .. -S`):
        `Theta |S, m> = (-1)^(S - m) |S, -m>`
    so that `U_Theta op^* U_Theta^dag = -op` for `(Sx, Sy, Sz)`.
    """
    two_s = int(round(2.0 * float(S)))
    dim = two_s + 1
    s_val = 0.5 * two_s
    u_tr = np.zeros((dim, dim), dtype=np.complex128)
    for idx in range(dim):
        m = s_val - idx
        exp_int = int(round(s_val - m))
        sign = -1.0 if (exp_int & 1) else 1.0
        u_tr[dim - 1 - idx, idx] = sign
    return u_tr


# ============================================================================
# 2. Stage, Certificate, and Operator Dictionary Data Structures
# ============================================================================


@dataclass(frozen=True)
class ProjectionCertificate:
    """
    Measured accuracy & validity certificate for a low-energy subspace projection (`V^dag V = I`).
    """

    stage_kind: StageKind
    source_dim: int
    target_dim: int
    effective_spin: float
    subspace_energy_spread_meV: float
    excitation_gap_meV: float
    excitation_gap_K: float
    spread_to_gap_ratio: float
    min_singular_value: float
    leakage_weight: float
    valid_below_temperature_K: float
    passed_guardrail: bool
    warnings: Tuple[str, ...] = ()
    selected_indices: Tuple[int, ...] = ()
    gap_below_meV: float = float("inf")
    gap_above_meV: float = float("inf")
    spread_to_gap_below: float = 0.0
    spread_to_gap_above: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage_kind": self.stage_kind.value,
            "is_exact": self.stage_kind in (StageKind.EXACT_SOLVER, StageKind.EXACT_UNITARY),
            "source_dim": int(self.source_dim),
            "target_dim": int(self.target_dim),
            "effective_spin": float(self.effective_spin),
            "selected_indices": list(self.selected_indices),
            "subspace_energy_spread_meV": float(self.subspace_energy_spread_meV),
            "excitation_gap_meV": float(self.excitation_gap_meV),
            "excitation_gap_K": float(self.excitation_gap_K),
            "gap_below_meV": float(self.gap_below_meV),
            "gap_above_meV": float(self.gap_above_meV),
            "spread_to_gap_ratio": float(self.spread_to_gap_ratio),
            "spread_to_gap_below": float(self.spread_to_gap_below),
            "spread_to_gap_above": float(self.spread_to_gap_above),
            "min_singular_value": float(self.min_singular_value),
            "leakage_weight": float(self.leakage_weight),
            "valid_below_temperature_K": float(self.valid_below_temperature_K),
            "passed_guardrail": bool(self.passed_guardrail),
            "warnings": list(self.warnings),
        }


@dataclass
class OperatorDictionary:
    """
    Carries the gauge-fixed isometric embedding `V: H_eff -> H_micro` (`V^dag V = I`) together
    with projected effective operators and second-order high-energy response tensors.
    """

    effective_spin: float
    isometry: np.ndarray  # shape (D_micro, d_eff)
    effective_operators: Dict[str, np.ndarray]
    g_tensor_signed: np.ndarray  # (L + g_s S)_eff = g_signed @ S_eff
    g_tensor: np.ndarray  # positive-chirality g-tensor (compatible with jkgamma -mu_B B.g.S)
    g_chirality_sign: int  # sign(det(g_signed)) in {-1, 0, +1}
    g_principal_values: Tuple[float, float, float]
    g_honeycomb_ab_c: Tuple[float, float]
    zfs_tensor_meV: np.ndarray  # 3x3 traceless D_ZFS (zeros for S_eff = 1/2)
    zfs_D_meV: float
    zfs_E_meV: float
    van_vleck_chi_ion_muB2_per_meV: np.ndarray  # 3x3 tensor in [mu_B^2 / meV]
    van_vleck_chi_emu_per_mol: np.ndarray  # 3x3 tensor in [emu / mol]
    van_vleck_ion_by_state: np.ndarray | None = None

    def project_operator(self, op_micro: np.ndarray) -> np.ndarray:
        """Maps any microscopic operator `O_micro` (`D x D`) into the gauge-fixed effective space."""
        v = self.isometry
        return v.conj().T @ np.asarray(op_micro, dtype=np.complex128) @ v

    def zeeman_hamiltonian_meV(self, b_tesla: Sequence[float]) -> np.ndarray:
        """
        Exact projected Zeeman Hamiltonian `-mu_eff . B` [in `meV`] for field `B = (Bx, By, Bz)` [in `T`].
        Preserves exact magnetic-moment matrix elements (including `g` chirality and higher multipoles).
        """
        bx, by, bz = (float(b_tesla[0]), float(b_tesla[1]), float(b_tesla[2]))
        ops = self.effective_operators
        return -MUB_MEV_PER_T * (
            bx * ops["mu_x_muB"] + by * ops["mu_y_muB"] + bz * ops["mu_z_muB"]
        )

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "effective_spin": float(self.effective_spin),
            "effective_dim": int(self.isometry.shape[1]),
            "microscopic_dim": int(self.isometry.shape[0]),
            "g_tensor": np.round(self.g_tensor, 10).tolist(),
            "g_tensor_signed": np.round(self.g_tensor_signed, 10).tolist(),
            "g_chirality_sign": int(self.g_chirality_sign),
            "g_principal_values": [float(x) for x in self.g_principal_values],
            "g_honeycomb_ab_c": [float(x) for x in self.g_honeycomb_ab_c],
            "zfs_tensor_meV": np.round(self.zfs_tensor_meV, 10).tolist(),
            "zfs_D_meV": float(self.zfs_D_meV),
            "zfs_E_meV": float(self.zfs_E_meV),
            "van_vleck_chi_ion_muB2_per_meV": np.round(self.van_vleck_chi_ion_muB2_per_meV, 10).tolist(),
            "van_vleck_chi_emu_per_mol": np.round(self.van_vleck_chi_emu_per_mol, 10).tolist(),
            "van_vleck_chi_iso_emu_per_mol": float(np.trace(self.van_vleck_chi_emu_per_mol) / 3.0),
        }


# ============================================================================
# 3. 4f Rare-Earth Hund Ground-J Multiplet CEF Solver
# ============================================================================

_RARE_EARTH_ALIASES: Dict[str, int] = {
    "ce3+": 1,
    "pr4+": 1,
    "f1": 1,
    "4f1": 1,
    "pr3+": 2,
    "f2": 2,
    "4f2": 2,
    "nd3+": 3,
    "f3": 3,
    "4f3": 3,
    "pm3+": 4,
    "f4": 4,
    "4f4": 4,
    "sm3+": 5,
    "f5": 5,
    "4f5": 5,
    "eu3+": 6,
    "f6": 6,
    "4f6": 6,
    "gd3+": 7,
    "eu2+": 7,
    "f7": 7,
    "4f7": 7,
    "tb3+": 8,
    "f8": 8,
    "4f8": 8,
    "dy3+": 9,
    "f9": 9,
    "4f9": 9,
    "ho3+": 10,
    "f10": 10,
    "4f10": 10,
    "er3+": 11,
    "f11": 11,
    "4f11": 11,
    "tm3+": 12,
    "f12": 12,
    "4f12": 12,
    "yb3+": 13,
    "f13": 13,
    "4f13": 13,
}

# Lea-Leask-Wolf (1962) F(4) and F(6) scale factors by ground-multiplet J
_LLW_FACTORS: Dict[float, Tuple[float, float]] = {
    2.5: (60.0, 1.0),
    3.0: (60.0, 1260.0),
    3.5: (60.0, 1260.0),
    4.0: (60.0, 1260.0),
    4.5: (60.0, 2520.0),
    5.5: (60.0, 2520.0),
    6.0: (60.0, 7560.0),
    7.5: (60.0, 13860.0),
    8.0: (60.0, 13860.0),
}


def stevens_operators(J: float) -> Dict[str, np.ndarray]:
    """
    Constructs standard Hutchings (1964) Hermitian Stevens equivalent operators `O_k^q`
    (`k = 2, 4, 6`, `q >= 0` cosine-like and `q < 0` sine-like where standard) on a spin-`J`
    manifold (`dim = 2J + 1`).

    All `2k + 1` operators of each rank are present (`O41`, `O61` and `O65` with their sine partners complete the
    set), so any crystal field within the multiplet decomposes exactly. Note: `O43`, `O4-3`, `O63` and `O6-3` here
    are half of Hutchings' `(1/4)[f(J_z), J_+^3 +- J_-^3]_+`; a coefficient `B_43` from a table in Hutchings'
    normalization enters as `2 B_43` (likewise `B_63`). The q = 1 and q = 5 operators follow Hutchings exactly.
    """
    sm = spin_matrices(J)
    jx, jy, jz = sm["Sx"], sm["Sy"], sm["Sz"]
    jp, jm, j2 = sm["Splus"], sm["Sminus"], sm["S2"]
    dim = jz.shape[0]
    eye = np.eye(dim, dtype=np.complex128)
    jj1 = float(J) * (float(J) + 1.0)

    jz2 = jz @ jz
    jz3 = jz2 @ jz
    jz4 = jz2 @ jz2
    jz6 = jz4 @ jz2
    jp2 = jp @ jp
    jm2 = jm @ jm
    jp3 = jp2 @ jp
    jm3 = jm2 @ jm
    jp4 = jp2 @ jp2
    jm4 = jm2 @ jm2
    jp6 = jp3 @ jp3
    jm6 = jm3 @ jm3

    def _sym(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return 0.5 * (a @ b + b @ a)

    ops: Dict[str, np.ndarray] = {}
    # Rank 2
    ops["O20"] = 3.0 * jz2 - jj1 * eye
    ops["O21"] = _sym(jz, jx)
    ops["O2-1"] = _sym(jz, jy)
    ops["O22"] = 0.5 * (jp2 + jm2)
    ops["O2-2"] = -0.5j * (jp2 - jm2)

    # Rank 4 (Hutchings 1964 Table I)
    ops["O40"] = (
        35.0 * jz4
        - (30.0 * jj1 - 25.0) * jz2
        + (3.0 * jj1 * jj1 - 6.0 * jj1) * eye
    )
    ops["O42"] = _sym(7.0 * jz2 - (jj1 + 5.0) * eye, 0.5 * (jp2 + jm2))
    ops["O4-2"] = _sym(7.0 * jz2 - (jj1 + 5.0) * eye, -0.5j * (jp2 - jm2))
    ops["O43"] = _sym(jz, 0.25 * (jp3 + jm3))
    ops["O4-3"] = _sym(jz, -0.25j * (jp3 - jm3))
    ops["O44"] = 0.5 * (jp4 + jm4)
    ops["O4-4"] = -0.5j * (jp4 - jm4)
    f41 = 7.0 * jz3 - (3.0 * jj1 + 1.0) * jz
    ops["O41"] = _sym(f41, 0.5 * (jp + jm))
    ops["O4-1"] = _sym(f41, -0.5j * (jp - jm))
    ops["O4_cubic"] = ops["O40"] + 5.0 * ops["O44"]

    # Rank 6 (Hutchings 1964 Table I)
    ops["O60"] = (
        231.0 * jz6
        - 105.0 * (3.0 * jj1 - 7.0) * jz4
        + (105.0 * jj1 * jj1 - 525.0 * jj1 + 294.0) * jz2
        + (-5.0 * jj1**3 + 40.0 * jj1 * jj1 - 60.0 * jj1) * eye
    )
    f62 = 33.0 * jz4 - (18.0 * jj1 + 123.0) * jz2 + (jj1 * jj1 + 10.0 * jj1 + 102.0) * eye
    ops["O62"] = _sym(f62, 0.5 * (jp2 + jm2))
    ops["O6-2"] = _sym(f62, -0.5j * (jp2 - jm2))
    f63 = 11.0 * jz3 - (3.0 * jj1 + 59.0) * jz
    ops["O63"] = _sym(f63, 0.25 * (jp3 + jm3))
    ops["O6-3"] = _sym(f63, -0.25j * (jp3 - jm3))
    f64 = 11.0 * jz2 - (jj1 + 38.0) * eye
    ops["O64"] = _sym(f64, 0.5 * (jp4 + jm4))
    ops["O6-4"] = _sym(f64, -0.5j * (jp4 - jm4))
    ops["O66"] = 0.5 * (jp6 + jm6)
    ops["O6-6"] = -0.5j * (jp6 - jm6)
    jz5 = jz4 @ jz
    jp5 = jp4 @ jp
    jm5 = jm4 @ jm
    f61 = 33.0 * jz5 - (30.0 * jj1 - 15.0) * jz3 + (5.0 * jj1 * jj1 - 10.0 * jj1 + 12.0) * jz
    ops["O61"] = _sym(f61, 0.5 * (jp + jm))
    ops["O6-1"] = _sym(f61, -0.5j * (jp - jm))
    ops["O65"] = _sym(jz, 0.5 * (jp5 + jm5))
    ops["O6-5"] = _sym(jz, -0.5j * (jp5 - jm5))
    ops["O6_cubic"] = ops["O60"] - 21.0 * ops["O64"]
    return ops


class RareEarthJMultipletCEF:
    """
    Exact Hund's-rule ground-`J` multiplet Crystal Electric Field solver for `4f^n` (`1 <= n <= 13`),
    modernized from `previousCEF/jmultiplet.py` with pure-Python Wigner `3j`/`6j` algebra.
    """

    def __init__(
        self,
        n4f: int | str,
        *,
        stevens_B_meV: Mapping[str, float] | None = None,
        cubic_B4_meV: float = 0.0,
        cubic_B6_meV: float = 0.0,
        llw_W_meV: float | None = None,
        llw_x: float | None = None,
    ) -> None:
        if isinstance(n4f, str):
            key = n4f.strip().lower()
            if key not in _RARE_EARTH_ALIASES:
                raise ValueError(
                    f"Unknown 4f ion/shell {n4f!r}; expected 'Ce3+'..'Yb3+' or 'f1'..'f13'."
                )
            n = _RARE_EARTH_ALIASES[key]
        else:
            n = int(n4f)
        if not (1 <= n <= 13):
            raise ValueError(f"4f electron count n4f must satisfy 1 <= n4f <= 13, got {n}")
        if n == 6:
            raise ValueError(
                "4f^6 (Eu3+) has Hund ground state J = 0; use excited-J or Van Vleck multiplet model."
            )

        self.n4f = n
        self.S = min(n, 14 - n) / 2.0
        if n < 7:
            self.L = n * (7 - n) / 2.0
            self.J = abs(self.L - self.S)
        elif n == 7:
            self.L = 0.0
            self.J = self.S
        else:
            n_eff = n - 7
            self.L = n_eff * (7 - n_eff) / 2.0
            self.J = self.L + self.S

        self.dim = int(round(2.0 * self.J + 1.0))
        self.g_J = (
            2.0
            if self.J == 0.0
            else (
                1.5
                + (self.S * (self.S + 1.0) - self.L * (self.L + 1.0))
                / (2.0 * self.J * (self.J + 1.0))
            )
        )

        jm = spin_matrices(self.J)
        self.Jx = jm["Sx"]
        self.Jy = jm["Sy"]
        self.Jz = jm["Sz"]
        self.J2 = jm["S2"]
        self.u_time_reversal = time_reversal_matrix_spin(self.J)

        # Within the ground-J multiplet: L + 2S = g_J J, L = (2 - g_J) J, S = (g_J - 1) J
        self.Mx = self.g_J * self.Jx
        self.My = self.g_J * self.Jy
        self.Mz = self.g_J * self.Jz
        self.Lx = (2.0 - self.g_J) * self.Jx
        self.Ly = (2.0 - self.g_J) * self.Jy
        self.Lz = (2.0 - self.g_J) * self.Jz
        self.Sx = (self.g_J - 1.0) * self.Jx
        self.Sy = (self.g_J - 1.0) * self.Jy
        self.Sz = (self.g_J - 1.0) * self.Jz

        self.stevens_ops = stevens_operators(self.J)
        self.alpha_J, self.beta_J, self.gamma_J = self._compute_stevens_factors()

        h_cef = np.zeros((self.dim, self.dim), dtype=np.complex128)
        if cubic_B4_meV != 0.0:
            h_cef = h_cef + float(cubic_B4_meV) * self.stevens_ops["O4_cubic"]
        if cubic_B6_meV != 0.0 and self.J >= 3.0:
            h_cef = h_cef + float(cubic_B6_meV) * self.stevens_ops["O6_cubic"]
        if llw_W_meV is not None and llw_x is not None:
            if self.J not in _LLW_FACTORS:
                raise ValueError(f"Lea-Leask-Wolf factors not tabulated for J = {self.J}")
            f4, f6 = _LLW_FACTORS[self.J]
            w_val, x_val = float(llw_W_meV), float(llw_x)
            b4_llw = w_val * x_val / f4
            h_cef = h_cef + b4_llw * self.stevens_ops["O4_cubic"]
            if self.J >= 3.0:
                b6_llw = w_val * (1.0 - abs(x_val)) / f6
                h_cef = h_cef + b6_llw * self.stevens_ops["O6_cubic"]
        if stevens_B_meV:
            for k_raw, coeff in stevens_B_meV.items():
                op_key = str(k_raw).strip()
                if op_key.startswith("B"):
                    op_key = "O" + op_key[1:]
                if op_key not in self.stevens_ops:
                    raise ValueError(
                        f"Unknown Stevens operator {k_raw!r}; available: {sorted(self.stevens_ops.keys())}"
                    )
                h_cef = h_cef + float(coeff) * self.stevens_ops[op_key]

        self.H_ion_meV = 0.5 * (h_cef + h_cef.conj().T)

    def _compute_stevens_factors(self) -> Tuple[float, float, float]:
        """Computes exact `(alpha_J, beta_J, gamma_J)` Stevens factors via Wigner-Eckart `3j`/`6j`."""
        if self.L == 0.0:
            return (0.0, 0.0, 0.0)
        n = self.n4f
        out: List[float] = []
        scales = {2: 2.0, 4: 8.0, 6: 16.0}
        for k in (2, 4, 6):
            if 2.0 * self.J < k or 2.0 * self.L < k:
                out.append(0.0)
                continue
            m_iter = range(4 - n, 4) if n < 8 else range(-3, n - 10)
            ck0 = sum(gaunt_ckq(3, 3, m, m, k, 0) for m in m_iter)
            cg_val = clebsch_gordan(self.L, k, self.L, 0, self.L, self.L)
            if abs(cg_val) < 1e-15:
                out.append(0.0)
                continue
            ck_ll = ck0 * math.sqrt(2.0 * self.L + 1.0) / cg_val
            phase_exp = int(round(self.J + self.L + self.S + k))
            phase = -1.0 if (phase_exp & 1) else 1.0
            ck_jj = (
                ck_ll
                * (2.0 * self.J + 1.0)
                * phase
                * wigner_6j(self.L, k, self.L, self.J, self.S, self.J)
            )
            c_top = ck_jj * wigner_3j(self.J, k, self.J, -self.J, 0.0, self.J)
            o_top = float(np.real(self.stevens_ops[f"O{k}0"][0, 0]))
            out.append(0.0 if abs(o_top) < 1e-15 else (scales[k] * c_top / o_top))
        return (out[0], out[1], out[2])


# ============================================================================
# 4. 3d / 4d / 5d Transition-Metal Exact Fock-Space CEF + SOC + Coulomb Solver
# ============================================================================

# Real cubic d-orbital order: 0=yz, 1=zx, 2=xy (t2g triplet), 3=x^2-y^2, 4=3z^2-r^2 (eg doublet)
D_ORBITAL_NAMES: Tuple[str, ...] = ("d_yz", "d_zx", "d_xy", "d_x2_y2", "d_3z2_r2")
T2G_ORBITAL_NAMES: Tuple[str, ...] = ("d_yz", "d_zx", "d_xy")

_TM_ION_PRESETS: Dict[str, Tuple[str, int]] = {
    "ti3+": ("d", 1),
    "v4+": ("d", 1),
    "v3+": ("d", 2),
    "v2+": ("d", 3),
    "cr3+": ("d", 3),
    "mn4+": ("d", 3),
    "mn3+": ("d", 4),
    "ru4+": ("t2g", 4),
    "ir5+": ("t2g", 4),
    "os4+": ("t2g", 4),
    "mn2+": ("d", 5),
    "fe3+": ("d", 5),
    "ru3+": ("t2g", 5),
    "ir4+": ("t2g", 5),
    "rh4+": ("t2g", 5),
    "fe2+": ("d", 6),
    "co3+": ("d", 6),
    "co2+": ("d", 7),
    "ni2+": ("d", 8),
    "cu2+": ("d", 9),
}


@functools.lru_cache(maxsize=1)
def _build_d_orbital_basis_and_L() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns `(U_sph_to_real, Lx, Ly, Lz)` for the 5 real cubic `d` orbitals
    `{d_yz, d_zx, d_xy, d_{x^2-y^2}, d_{3z^2-r^2}}` from spherical `|2, m>` (`m = +2.. -2`).
    """
    lm = spin_matrices(2.0)
    lx_s, ly_s, lz_s = lm["Sx"], lm["Sy"], lm["Sz"]
    s2 = 1.0 / math.sqrt(2.0)
    u = np.zeros((5, 5), dtype=np.complex128)
    # 0: d_yz = i/sqrt(2) (|+1> + |-1>)
    u[1, 0] = 1j * s2
    u[3, 0] = 1j * s2
    # 1: d_zx = 1/sqrt(2) (-|+1> + |-1>)
    u[1, 1] = -s2
    u[3, 1] = s2
    # 2: d_xy = -i/sqrt(2) (|+2> - |-2>)
    u[0, 2] = -1j * s2
    u[4, 2] = 1j * s2
    # 3: d_{x^2-y^2} = 1/sqrt(2) (|+2> + |-2>)
    u[0, 3] = s2
    u[4, 3] = s2
    # 4: d_{3z^2-r^2} = |0>
    u[2, 4] = 1.0

    lx = u.conj().T @ lx_s @ u
    ly = u.conj().T @ ly_s @ u
    lz = u.conj().T @ lz_s @ u
    return u, lx, ly, lz


@functools.lru_cache(maxsize=64)
def _slater_condon_real_d_integrals(f0: float, f2: float, f4: float) -> np.ndarray:
    """
    Builds the exact `SO(3)`-invariant 4-index real Coulomb integral tensor `V[a, b, c, d]`
    (`5 x 5 x 5 x 5`) in the real cubic `d`-orbital basis:
        `H_int = 1/2 sum_{a,b,c,d} sum_{s,s'} V[a, b, c, d] c^+_{a,s} c^+_{b,s'} c_{d,s'} c_{c,s}`
    where `V_sph[m1, m2, m3, m4] = sum_{k=0,2,4} F^k c^k(2, m1, m3) c^k(2, m4, m2)`
    and `c^k(2, m, m') = <2 m | C^(k)_{m - m'} | 2 m'>`.
    """
    u, _, _, _ = _build_d_orbital_basis_and_L()
    m_vals = (2, 1, 0, -1, -2)
    f_dict = {0: float(f0), 2: float(f2), 4: float(f4)}
    v_sph = np.zeros((5, 5, 5, 5), dtype=np.float64)
    for i1, m1 in enumerate(m_vals):
        for i3, m3 in enumerate(m_vals):
            q = m1 - m3
            for i2, m2 in enumerate(m_vals):
                for i4, m4 in enumerate(m_vals):
                    if m4 - m2 != q:
                        continue
                    val = 0.0
                    for k, fk in f_dict.items():
                        if abs(q) <= k and fk != 0.0:
                            # <2 m1, 2 m2 | C^k_q(1) (C^k_q(2))^* | 2 m3, 2 m4>
                            #   = <2 m1 | C^k_q | 2 m3> * <2 m4 | C^k_q | 2 m2>
                            c13 = gaunt_ckq(2, 2, m1, m3, k, q)
                            c24 = gaunt_ckq(2, 2, m4, m2, k, q)
                            val += fk * c13 * c24
                    v_sph[i1, i2, i3, i4] = val

    # Transform V_real[a, b, c, d] = sum_{m1..m4} U^*[m1,a] U^*[m2,b] V_sph[m1,m2,m3,m4] U[m3,c] U[m4,d]
    v_c = np.einsum("ia,jb,ijkl,kc,ld->abcd", u.conj(), u.conj(), v_sph, u, u, optimize=True)
    return np.real(v_c).astype(np.float64)


def _kanamori_t2g_integrals(u_val: float, j_hund: float) -> np.ndarray:
    """
    Builds the 3-orbital `t_2g` Kanamori 2-body tensor `V[a, b, c, d]` (`3 x 3 x 3 x 3`) such that:
        `H_Kan = 1/2 sum_{a,b,c,d} sum_{s,s'} V[a, b, c, d] c^+_{a,s} c^+_{b,s'} c_{d,s'} c_{c,s}`
    reproduces exact intra-`t2g` rotational invariance with `U' = U - 2 J_H`:
        - intra-orbital `a == b`: `V[a, a, a, a] = U`
        - inter-orbital density `a != b`: `V[a, b, a, b] = U - 2 J_H`
        - Hund exchange `a != b`: `V[a, b, b, a] = J_H`
        - pair hopping `a != b`: `V[a, a, b, b] = J_H`.
    """
    u_f = float(u_val)
    jh_f = float(j_hund)
    up_f = u_f - 2.0 * jh_f
    v = np.zeros((3, 3, 3, 3), dtype=np.float64)
    for a in range(3):
        v[a, a, a, a] = u_f
        for b in range(3):
            if a != b:
                v[a, b, a, b] = up_f
                v[a, b, b, a] = jh_f
                v[a, a, b, b] = jh_f
    return v


def _fermion_create_sign_and_state(state: int, mode: int) -> Tuple[int, int]:
    """Applies `c^+_mode` to bitmask `state`; returns `(sign, new_state)` or `(0, 0)` if occupied."""
    bit = 1 << mode
    if state & bit:
        return 0, 0
    below_mask = bit - 1
    parity = (state & below_mask).bit_count() & 1
    return (-1 if parity else 1), (state | bit)


def _fermion_annihilate_sign_and_state(state: int, mode: int) -> Tuple[int, int]:
    """Applies `c_mode` to bitmask `state`; returns `(sign, new_state)` or `(0, 0)` if empty."""
    bit = 1 << mode
    if not (state & bit):
        return 0, 0
    below_mask = bit - 1
    parity = (state & below_mask).bit_count() & 1
    return (-1 if parity else 1), (state ^ bit)


@functools.lru_cache(maxsize=1)
def _stk_trigonal_basis_unitary() -> np.ndarray:
    """
    Unitary `5 x 5` transformation `U_trig` (`|cubic> -> |STK_trig>`) whose columns in the real cubic
    basis `{d_yz (xi), d_zx (eta), d_xy (zeta), d_{x^2-y^2} (v), d_{3z^2-r^2} (u)}` are the canonical
    Sugano-Tanabe-Kamimura (1970, Ch. 7, Eq. 7.2) trigonal orbitals `[t2_x0, t2_x+, t2_x-, e_u+, e_u-]`:
      - `|t2 x_0> = (1 / sqrt(3)) (|xi> + |eta> + |zeta>)`
      - `|t2 x_+> = -(1 / sqrt(3)) (omega |xi> + omega^2 |eta> + |zeta>)`
      - `|t2 x_-> = +(1 / sqrt(3)) (omega^2 |xi> + omega |eta> + |zeta>)`
      - `|e  u_+> = -(1 / sqrt(2)) (|u> + i |v>)`
      - `|e  u_-> = +(1 / sqrt(2)) (|u> - i |v>)`,   `omega = exp(+2 pi i / 3)`.
    """
    w = complex(math.cos(2.0 * math.pi / 3.0), math.sin(2.0 * math.pi / 3.0))
    w2 = w.conjugate()
    s3 = 1.0 / math.sqrt(3.0)
    s2 = 1.0 / math.sqrt(2.0)
    x0 = np.array([s3, s3, s3, 0.0, 0.0], dtype=np.complex128)
    xp = np.array([-s3 * w, -s3 * w2, -s3, 0.0, 0.0], dtype=np.complex128)
    xm = np.array([s3 * w2, s3 * w, s3, 0.0, 0.0], dtype=np.complex128)
    # Note: index 3 is d_{x^2-y^2} (v), index 4 is d_{3z^2-r^2} (u)
    up = np.array([0.0, 0.0, 0.0, -1j * s2, -s2], dtype=np.complex128)
    um = np.array([0.0, 0.0, 0.0, -1j * s2, +s2], dtype=np.complex128)
    return np.column_stack([x0, xp, xm, up, um])


def stk_trigonal_cef_matrix(
    trigonal_v: float = 0.0,
    trigonal_v_prime: float = 0.0,
    *,
    n_orb: int = 5,
) -> np.ndarray:
    r"""
    Constructs the real symmetric `n_orb x n_orb` one-electron trigonal crystal-field matrix
    `H_trig(v, v')` along `C_3 || [111]` in the real cubic `d`-orbital basis
    `{d_yz, d_zx, d_xy[, d_{x^2-y^2}, d_{3z^2-r^2}]}`, following Sugano, Tanabe & Kamimura,
    *Multiplets of Transition-Metal Ions in Crystals* (Academic Press, 1970, Ch. 7) and
    Macfarlane, *J. Chem. Phys.* **39**, 3118 (1963) / **47**, 2066 (1967):

      - Intra-`t_2g` splitting (`v`):
          `<t2 x_0 | V_trig | t2 x_0> = +(2 / 3) v`,
          `<t2 x_+- | V_trig | t2 x_+-> = -(1 / 3) v`,
        so `E(a_1[x_0]) - E(e[x_+-]) = +v` (identical in value and sign to `trigonal` / `Delta_trig`
        when `v' = 0`).
      - `t_2g(e)` - `e_g(e)` trigonal mixing (`v'`):
          `<t2 x_+- | V_trig | e u_+-> = <e u_+- | V_trig | t2 x_+-> = v'`,
          `<e  u_+- | V_trig | e u_+-> = 0`.

    Sign check on ruby (`Cr^3+:alpha-Al_2O_3`, `d^3`, `zeta > 0`):
      Macfarlane's ruby parameters `v > 0` (`~ +800 cm^-1`), `v' > 0` (`~ +680 cm^-1`) place
      `^2E(Ebar)` (`R_1`) below `^2E(2Abar)` (`R_2`), `^4T_2(^4E)` below `^4T_2(^4A_1)`, and
      `^4A_2(2Abar, +-3/2)` below `^4A_2(Ebar, +-1/2)` (`2D < 0`, matching `2D_exp = -0.38 cm^-1`).
    """
    v_f = float(trigonal_v)
    vp_f = float(trigonal_v_prime)
    if n_orb == 3:
        if abs(vp_f) > 1.0e-15:
            raise ValueError(
                "trigonal_v_prime mixes t2g(e) and eg(e) orbitals and requires a 5-orbital 'd' shell "
                "(got 3-orbital 't2g' shell)."
            )
        mat3 = np.zeros((3, 3), dtype=np.float64)
        off = v_f / 3.0
        for a in range(3):
            for b in range(3):
                if a != b:
                    mat3[a, b] = off
        return mat3
    if n_orb != 5:
        raise ValueError(f"n_orb must be 3 or 5, got {n_orb}")

    u_trig = _stk_trigonal_basis_unitary()
    h_stk = np.zeros((5, 5), dtype=np.complex128)
    h_stk[0, 0] = (2.0 / 3.0) * v_f
    h_stk[1, 1] = -(1.0 / 3.0) * v_f
    h_stk[2, 2] = -(1.0 / 3.0) * v_f
    h_stk[1, 3] = vp_f
    h_stk[3, 1] = vp_f
    h_stk[2, 4] = vp_f
    h_stk[4, 2] = vp_f
    h_cub = u_trig @ h_stk @ u_trig.conj().T
    return np.real(0.5 * (h_cub + h_cub.conj().T)).astype(np.float64)


@functools.lru_cache(maxsize=1)
def _c3_spherical_d_basis_unitary() -> np.ndarray:
    """
    Returns `5 x 5` unitary `U_c3_sph` whose columns in the real cubic `d` basis
    `{d_yz, d_zx, d_xy, d_{x^2-y^2}, d_{3z^2-r^2}}` are the canonical Condon-Shortley spherical
    harmonics `|l = 2, M>_{C_3}` (`M = +2, +1, 0, -1, -2`) quantized along the trigonal frame
    `(X_c3 = [1,1,-2]/sqrt(6), Y_c3 = [-1,1,0]/sqrt(2), Z_c3 = [1,1,1]/sqrt(3))`:
      - `|2, +2> = +sqrt(2/3) |x_-> + sqrt(1/3) |u_->`
      - `|2, +1> = +sqrt(1/3) |x_+> - sqrt(2/3) |u_+>`
      - `|2,  0> = |x_0>`
      - `|2, -1> = +sqrt(1/3) |x_-> - sqrt(2/3) |u_->`
      - `|2, -2> = -sqrt(2/3) |x_+> - sqrt(1/3) |u_+>`.
    """
    u_trig = _stk_trigonal_basis_unitary()
    s13 = math.sqrt(1.0 / 3.0)
    s23 = math.sqrt(2.0 / 3.0)
    w_trig_to_m = np.zeros((5, 5), dtype=np.complex128)
    # col 0 (M=+2): +sqrt(2/3) x- (idx 2) + sqrt(1/3) u- (idx 4)
    w_trig_to_m[2, 0] = +s23
    w_trig_to_m[4, 0] = +s13
    # col 1 (M=+1): +sqrt(1/3) x+ (idx 1) - sqrt(2/3) u+ (idx 3)
    w_trig_to_m[1, 1] = +s13
    w_trig_to_m[3, 1] = -s23
    # col 2 (M= 0): +1 x0 (idx 0)
    w_trig_to_m[0, 2] = 1.0
    # col 3 (M=-1): +sqrt(1/3) x- (idx 2) - sqrt(2/3) u- (idx 4)
    w_trig_to_m[2, 3] = +s13
    w_trig_to_m[4, 3] = -s23
    # col 4 (M=-2): -sqrt(2/3) x+ (idx 1) - sqrt(1/3) u+ (idx 3)
    w_trig_to_m[1, 4] = -s23
    w_trig_to_m[3, 4] = -s13
    return u_trig @ w_trig_to_m


def c3_spherical_tensor_cef_matrix(
    bkq: Mapping[Any, complex | float],
) -> np.ndarray:
    r"""
    Constructs the `5 x 5` Hermitian one-electron crystal-field matrix in the real cubic `d` basis
    from general `C_3`-frame (`Z_{C_3} || [111]`, `X_{C_3} || [1, 1, -2]`) Wybourne spherical-tensor
    parameters `B^k_q` (`k in {2, 4}`, `q in {0, +3, -3}`, or general `|q| <= k`):
        `H_{CEF} = sum_{k, q} B^k_q C^{(k)}_q(Theta_{C_3}, Phi_{C_3})`,
    enforcing Hermiticity `B^k_{-q} = (-1)^q (B^k_q)^*` (if only `q > 0` is given, `B^k_{-q}` is
    populated automatically; if both `+q` and `-q` are given, non-Hermitian pairs raise `ValueError`).
    Accepts keys such as `'B20'`, `'B40'`, `'B43'`, `'B4-3'`, `'B4_3'`, or `(k, q)` integer tuples.
    """
    parsed: Dict[Tuple[int, int], complex] = {}
    for raw_k, raw_v in bkq.items():
        if isinstance(raw_k, tuple) and len(raw_k) == 2:
            k_i, q_i = int(raw_k[0]), int(raw_k[1])
        else:
            s = str(raw_k).strip().replace("_", "").replace("^", "")
            if s.upper().startswith("B"):
                s = s[1:]
            if len(s) < 2 or not s[0].isdigit():
                raise ValueError(
                    f"Cannot parse C3 spherical-tensor key {raw_k!r}; expected e.g. 'B20', 'B40', 'B43', 'B4-3', or (k, q)."
                )
            k_i = int(s[0])
            q_i = int(s[1:])
        if k_i not in (2, 4) or abs(q_i) > k_i:
            raise ValueError(f"Unsupported d-shell spherical-tensor rank/component (k={k_i}, q={q_i}); expected k in {{2, 4}}, |q| <= k.")
        parsed[(k_i, q_i)] = complex(raw_v)

    full_bkq: Dict[Tuple[int, int], complex] = {}
    for (k_i, q_i), val in parsed.items():
        if q_i == 0:
            if abs(val.imag) > 1.0e-12:
                raise ValueError(f"B^{k_i}_0 must be real for Hermitian H_CEF, got {val!r}.")
            full_bkq[(k_i, 0)] = complex(val.real, 0.0)
        else:
            sign_q = -1.0 if (abs(q_i) & 1) else 1.0
            conj_partner = sign_q * val.conjugate()
            if (k_i, -q_i) in parsed:
                if abs(parsed[(k_i, -q_i)] - conj_partner) > 1.0e-9 * max(1.0, abs(val)):
                    raise ValueError(
                        f"Non-Hermitian C3 B^{k_i}_{{+-{abs(q_i)}}}: B^{k_i}_{-q_i}={parsed[(k_i, -q_i)]!r} "
                        f"!= (-1)^q (B^{k_i}_{q_i})^* = {conj_partner!r}."
                    )
                full_bkq[(k_i, q_i)] = val
            else:
                full_bkq[(k_i, q_i)] = val
                full_bkq[(k_i, -q_i)] = conj_partner

    m_vals = (2, 1, 0, -1, -2)
    h_m = np.zeros((5, 5), dtype=np.complex128)
    for (k_i, q_i), coeff in full_bkq.items():
        if abs(coeff) <= 1.0e-15:
            continue
        for i1, m1 in enumerate(m_vals):
            for i2, m2 in enumerate(m_vals):
                if m1 - m2 == q_i:
                    h_m[i1, i2] += coeff * gaunt_ckq(2, 2, m1, m2, k_i, q_i)

    u_c3_sph = _c3_spherical_d_basis_unitary()
    h_cub = u_c3_sph @ h_m @ u_c3_sph.conj().T
    return 0.5 * (h_cub + h_cub.conj().T)


@functools.lru_cache(maxsize=1)
def _octahedral_group_5d_elements() -> Tuple[Tuple[str, np.ndarray], ...]:
    """
    Generates all 24 exact proper octahedral rotations `g in O`, returning `(class_name, R_5x5)`
    in the real cubic `d`-orbital basis `{d_yz, d_zx, d_xy, d_{x^2-y^2}, d_{3z^2-r^2}}`, where
    `class_name in {'E', '8C3', '3C2', '6C4', '6C2p'}`.
    """
    _, lx, ly, lz = _build_d_orbital_basis_and_L()

    def _exp_l(l_mat: np.ndarray, angle: float) -> np.ndarray:
        w, v = np.linalg.eigh(l_mat)
        u = v @ np.diag(np.exp(-1j * angle * w)) @ v.conj().T
        return np.real(u).astype(np.float64)

    r4z_5 = _exp_l(lz, 0.5 * math.pi)
    r4x_5 = _exp_l(lx, 0.5 * math.pi)
    g4z_3 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    g4x_3 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    elems: List[Tuple[np.ndarray, np.ndarray]] = [(np.eye(3), np.eye(5))]
    queue = [(np.eye(3), np.eye(5))]
    while queue:
        g3, r5 = queue.pop(0)
        for gen3, gen5 in ((g4z_3, r4z_5), (g4x_3, r4x_5)):
            ng3 = gen3 @ g3
            nr5 = gen5 @ r5
            if not any(float(np.max(np.abs(ng3 - eg3))) < 1.0e-8 for eg3, _ in elems):
                elems.append((ng3, nr5))
                queue.append((ng3, nr5))

    classified: List[Tuple[str, np.ndarray]] = []
    for g3, r5 in elems:
        tr = float(np.trace(g3))
        if abs(tr - 3.0) < 1.0e-8:
            cls_name = "E"
        elif abs(tr) < 1.0e-8:
            cls_name = "8C3"
        elif abs(tr - 1.0) < 1.0e-8:
            cls_name = "6C4"
        else:
            # tr == -1: distinguish 3C2 (diagonal axes) vs 6C2' (off-diagonal face axes)
            off_norm = float(np.linalg.norm(g3 - np.diag(np.diag(g3))))
            cls_name = "3C2" if off_norm < 1.0e-8 else "6C2p"
        classified.append((cls_name, r5))
    return tuple(classified)


def _lift_orbital_unitary_to_fock(
    u_orb: np.ndarray,
    basis_states: Tuple[int, ...],
    n_orb: int,
) -> np.ndarray:
    """
    Lifts a single-particle `n_orb x n_orb` orbital matrix `u_orb` (acting identically on spin-up
    and spin-down: `u_orb otimes I_2`) to the `N`-electron Fock space via block-sparse Slater
    compound determinants.
    """
    dim = len(basis_states)
    u_mat = np.asarray(u_orb, dtype=np.complex128)
    out = np.zeros((dim, dim), dtype=np.complex128)

    # Group basis states by (k_up, k_dn)
    sectors: Dict[Tuple[int, int], List[Tuple[int, Tuple[int, ...], Tuple[int, ...], float]]] = {}
    for idx, st in enumerate(basis_states):
        up_orbs = tuple(o for o in range(n_orb) if (st & (1 << (2 * o))))
        dn_orbs = tuple(o for o in range(n_orb) if (st & (1 << (2 * o + 1))))
        swaps = sum(1 for od in dn_orbs for ou in up_orbs if od < ou)
        ph = -1.0 if (swaps & 1) else 1.0
        sectors.setdefault((len(up_orbs), len(dn_orbs)), []).append((idx, up_orbs, dn_orbs, ph))

    def _compound_det_table(k: int) -> Tuple[Dict[Tuple[int, ...], int], np.ndarray]:
        combs = list(combinations(range(n_orb), k))
        c2i = {c: i for i, c in enumerate(combs)}
        m = len(combs)
        if k == 0:
            return c2i, np.ones((1, 1), dtype=np.complex128)
        tab = np.empty((m, m), dtype=np.complex128)
        for i_r, cr in enumerate(combs):
            sub_r = u_mat[cr, :]
            for i_c, cc in enumerate(combs):
                tab[i_r, i_c] = np.linalg.det(sub_r[:, cc])
        return c2i, tab

    comp_cache: Dict[int, Tuple[Dict[Tuple[int, ...], int], np.ndarray]] = {}
    for (k_u, k_d), entries in sectors.items():
        if k_u not in comp_cache:
            comp_cache[k_u] = _compound_det_table(k_u)
        if k_d not in comp_cache:
            comp_cache[k_d] = _compound_det_table(k_d)
        u2i, tab_u = comp_cache[k_u]
        d2i, tab_d = comp_cache[k_d]
        idxs = np.array([e[0] for e in entries], dtype=np.int64)
        iu = np.array([u2i[e[1]] for e in entries], dtype=np.int64)
        idn = np.array([d2i[e[2]] for e in entries], dtype=np.int64)
        phs = np.array([e[3] for e in entries], dtype=np.float64)
        block = (phs[:, None] * phs[None, :]) * tab_u[np.ix_(iu, iu)] * tab_d[np.ix_(idn, idn)]
        out[np.ix_(idxs, idxs)] = block
    return out


@functools.lru_cache(maxsize=24)
def _tm_fock_symmetry_analyzers(subshell: str, n_elec: int) -> Dict[str, Any]:
    """
    Precomputes and caches exact cubic `O_h` term projectors `P_{^{2S+1}Gamma}`, `S^2`, strong-field
    `t_{2g}^k e_g^{N-k}` configuration masks, and the `C_3 || [111]` double-group rotation `U_{C_3}`
    for `(subshell, n_elec)`.
    """
    n_o = 3 if subshell == "t2g" else 5
    n_modes = 2 * n_o
    basis_states = tuple(
        sorted(
            sum(1 << m for m in comb)
            for comb in combinations(range(n_modes), n_elec)
        )
    )
    dim = len(basis_states)

    # 1. Many-body S_x, S_y, S_z, S^2
    s_half = spin_matrices(0.5)
    eye_o = np.eye(n_o, dtype=np.complex128)

    def _lift1(mat_so: np.ndarray) -> np.ndarray:
        out = np.zeros((dim, dim), dtype=np.complex128)
        s2i = {st: i for i, st in enumerate(basis_states)}
        nz = [
            (p, q, complex(mat_so[p, q]))
            for p in range(n_modes)
            for q in range(n_modes)
            if abs(mat_so[p, q]) > 1.0e-15
        ]
        for col, st in enumerate(basis_states):
            for p, q, val in nz:
                if not (st & (1 << q)):
                    continue
                s1, st1 = _fermion_annihilate_sign_and_state(st, q)
                s2, st2 = _fermion_create_sign_and_state(st1, p)
                if s2 != 0:
                    out[s2i[st2], col] += (s1 * s2) * val
        return out

    sx = _lift1(np.kron(eye_o, s_half["Sx"]))
    sy = _lift1(np.kron(eye_o, s_half["Sy"]))
    sz = _lift1(np.kron(eye_o, s_half["Sz"]))
    s2_op = np.real(0.5 * ((sx @ sx + sy @ sy + sz @ sz) + (sx @ sx + sy @ sy + sz @ sz).conj().T))

    # Exact spin projectors P_S via Lagrange polynomial over allowed S values
    max_two_s = min(n_elec, n_modes - n_elec)
    two_s_list = list(range(n_elec & 1, max_two_s + 1, 2))
    s_vals = [0.5 * ts for ts in two_s_list]
    eye_d = np.eye(dim, dtype=np.float64)
    spin_projs: Dict[int, np.ndarray] = {}
    for ts, sv in zip(two_s_list, s_vals):
        lam_s = sv * (sv + 1.0)
        p_s = eye_d.copy()
        for sv_other in s_vals:
            if abs(sv_other - sv) < 1.0e-9:
                continue
            lam_o = sv_other * (sv_other + 1.0)
            p_s = p_s @ ((s2_op - lam_o * eye_d) / (lam_s - lam_o))
        if float(np.trace(p_s)) > 0.5:
            spin_projs[ts + 1] = 0.5 * (p_s + p_s.T)  # key = multiplicity 2S + 1

    # 2. Exact octahedral orbital irrep projectors P_Gamma (Gamma in A1, A2, E, T1, T2)
    # Character table of O across ('E', '8C3', '3C2', '6C4', '6C2p'):
    char_table_O: Dict[str, Tuple[int, Dict[str, float]]] = {
        "A1": (1, {"E": 1.0, "8C3": 1.0, "3C2": 1.0, "6C4": 1.0, "6C2p": 1.0}),
        "A2": (1, {"E": 1.0, "8C3": 1.0, "3C2": 1.0, "6C4": -1.0, "6C2p": -1.0}),
        "E": (2, {"E": 2.0, "8C3": -1.0, "3C2": 2.0, "6C4": 0.0, "6C2p": 0.0}),
        "T1": (3, {"E": 3.0, "8C3": 0.0, "3C2": -1.0, "6C4": 1.0, "6C2p": -1.0}),
        "T2": (3, {"E": 3.0, "8C3": 0.0, "3C2": -1.0, "6C4": -1.0, "6C2p": 1.0}),
    }
    class_sums: Dict[str, np.ndarray] = {
        c: np.zeros((dim, dim), dtype=np.float64) for c in ("E", "8C3", "3C2", "6C4", "6C2p")
    }
    for cls_name, r5 in _octahedral_group_5d_elements():
        r_sub = r5[:n_o, :n_o]
        u_fock = np.real(_lift_orbital_unitary_to_fock(r_sub, basis_states, n_o))
        class_sums[cls_name] += u_fock

    orb_projs: Dict[str, np.ndarray] = {}
    for irrep_name, (d_ir, chars) in char_table_O.items():
        p_g = np.zeros((dim, dim), dtype=np.float64)
        for cls_name, ch_v in chars.items():
            if ch_v != 0.0:
                p_g += ch_v * class_sums[cls_name]
        p_g *= float(d_ir) / 24.0
        p_g = 0.5 * (p_g + p_g.T)
        if float(np.trace(p_g)) > 0.5:
            orb_projs[irrep_name] = p_g

    cubic_term_projs: Dict[str, np.ndarray] = {}
    for mult in sorted(spin_projs.keys(), reverse=True):
        ps = spin_projs[mult]
        for irrep_name in ("A1", "A2", "E", "T1", "T2"):
            if irrep_name not in orb_projs:
                continue
            pt = ps @ orb_projs[irrep_name]
            pt = 0.5 * (pt + pt.T)
            if float(np.trace(pt)) > 0.5:
                cubic_term_projs[f"{mult}{irrep_name}"] = pt

    # 3. Exact C_3 || [111] double-group rotation U_{C_3} = U_orb(C_3^{[111]}) * exp(-i * 2pi/3 * S_{[111]})
    # Using exact 3D space rotation U_orb_5x5[:n_o, :n_o] avoids TP-projection sign inversion on 3-orbital t2g!
    _, lx5, ly5, lz5 = _build_d_orbital_basis_and_L()
    l111_5 = (lx5 + ly5 + lz5) / math.sqrt(3.0)
    w_l5, v_l5 = np.linalg.eigh(l111_5)
    u_c3_orb5 = v_l5 @ np.diag(np.exp(-1j * (2.0 * math.pi / 3.0) * w_l5)) @ v_l5.conj().T
    u_c3_orb_fock = _lift_orbital_unitary_to_fock(u_c3_orb5[:n_o, :n_o], basis_states, n_o)

    s111 = (sx + sy + sz) / math.sqrt(3.0)
    w_s, v_s = np.linalg.eigh(s111)
    u_c3_spin_fock = v_s @ np.diag(np.exp(-1j * (2.0 * math.pi / 3.0) * w_s)) @ v_s.conj().T
    u_c3_full = u_c3_orb_fock @ u_c3_spin_fock

    # 4. Strong-field t2g^k eg^(N-k) configuration masks
    config_masks: Dict[str, np.ndarray] = {}
    if n_o == 5:
        t2g_counts = np.array([(st & 0b111111).bit_count() for st in basis_states], dtype=np.int64)
        for k_t2g in sorted(set(int(x) for x in t2g_counts), reverse=True):
            k_eg = n_elec - k_t2g
            config_masks[f"t2g^{k_t2g} e_g^{k_eg}"] = (t2g_counts == k_t2g)
    else:
        config_masks[f"t2g^{n_elec}"] = np.ones(dim, dtype=bool)

    return {
        "S2": s2_op,
        "cubic_term_projs": cubic_term_projs,
        "u_c3": u_c3_full,
        "u_c3_sq": u_c3_full @ u_c3_full,
        "is_kramers": bool(n_elec & 1),
        "config_masks": config_masks,
    }


class TransitionMetalIonCEF:
    """
    Exact second-quantized Fock-space single-ion solver for `t2g^n` (`1 <= n <= 5`, 6 spin-orbitals)
    and full 5-orbital `d^n` (`1 <= n <= 9`, 10 spin-orbitals, `dim <= 252`).

    Spin-orbital indexing: `mode(orb, spin) = 2 * orb + spin`, where `spin = 0 (up), 1 (down)`
    and `orb` indexes `{d_yz, d_zx, d_xy[, d_{x^2-y^2}, d_{3z^2-r^2}]}`.

    Trigonal crystal-field conventions (`C_3 || [111]`):
      - `trigonal_meV` (`crystal_field['trigonal']` / `Delta_trig`): legacy intra-`t_{2g}`-only
        splitting `(Delta_trig / 3) sum_{a != b in t2g} |a><b|` (`E(a_1) - E(e) = Delta_trig`),
        equivalent to Sugano-Tanabe-Kamimura `v = Delta_trig` with `v' = 0` (no `t_{2g}`-`e_g` mixing).
      - `trigonal_v_meV`, `trigonal_v_prime_meV` (`crystal_field['trigonal_v']`, `trigonal_v_prime`):
        full 5-orbital Sugano-Tanabe-Kamimura (1970, Ch. 7) trigonal field along `C_3 || [111]`,
        where `<t2 x_0 | V | t2 x_0> = +(2/3) v`, `<t2 x_+- | V | t2 x_+-> = -(1/3) v`, and
        `<t2 x_+- | V | e u_+-> = v'` (`t_{2g}(e)` - `e_g(e)` mixing required for `d^3` `^4A_2` ZFS).
      - `c3_bkq_meV` (`crystal_field['Bkq_c3']` / `trigonal_Bkq`): general `C_3`-frame Wybourne
        spherical-tensor parameters `B^k_q` (`k = 2, 4`, `q = 0, +-3`) quantized along `Z_{C_3} || [111]`.
    """

    def __init__(
        self,
        shell: str,
        *,
        ten_Dq_meV: float = 0.0,
        trigonal_meV: float = 0.0,
        trigonal_v_meV: float | None = None,
        trigonal_v_prime_meV: float | None = None,
        c3_bkq_meV: Mapping[Any, complex | float] | None = None,
        tetragonal_t2g_meV: float = 0.0,
        tetragonal_eg_meV: float = 0.0,
        orthorhombic_meV: float = 0.0,
        orbital_energies_meV: Sequence[float] | None = None,
        one_body_cef_matrix_meV: np.ndarray | None = None,
        soc_meV: float = 0.0,
        U_meV: float = 0.0,
        J_hund_meV: float = 0.0,
        slater_F2_meV: float | None = None,
        slater_F4_meV: float | None = None,
        racah_B_meV: float | None = None,
        racah_C_meV: float | None = None,
        f4_over_f2: float = 0.625,
        g_spin: float = 2.0,
        orbital_reduction_k: float = 1.0,
    ) -> None:
        subshell, n_elec = self._parse_shell(shell)
        self.shell_label = str(shell)
        self.subshell = subshell  # "t2g" (3 orbitals) or "d" (5 orbitals)
        self.n_orb = 3 if subshell == "t2g" else 5
        self.n_modes = 2 * self.n_orb
        self.n_elec = n_elec
        self.g_spin = float(g_spin)
        self.orbital_reduction_k = float(orbital_reduction_k)
        if self.orbital_reduction_k < 0.0:
            raise ValueError(f"orbital_reduction_k must be non-negative, got {orbital_reduction_k}.")
        self.ten_Dq_meV = float(ten_Dq_meV)
        self.legacy_trigonal_meV = float(trigonal_meV)

        if trigonal_meV != 0.0 and (trigonal_v_meV is not None or trigonal_v_prime_meV is not None):
            raise ValueError(
                "Cannot specify legacy intra-t2g 'trigonal' ('Delta_trig') simultaneously with "
                "Sugano-Tanabe-Kamimura 'trigonal_v' / 'trigonal_v_prime'; use 'trigonal_v' (which "
                "equals 'trigonal' when 'trigonal_v_prime' == 0) and 'trigonal_v_prime'."
            )

        self.trigonal_v_meV = (
            float(trigonal_v_meV) if trigonal_v_meV is not None else float(trigonal_meV)
        )
        self.trigonal_v_prime_meV = (
            float(trigonal_v_prime_meV) if trigonal_v_prime_meV is not None else 0.0
        )
        self.used_stk_trigonal = (trigonal_v_meV is not None) or (trigonal_v_prime_meV is not None)
        self.c3_bkq_meV: Dict[str, complex] | None = (
            {str(k): complex(v) for k, v in c3_bkq_meV.items()} if c3_bkq_meV else None
        )

        if (racah_B_meV is not None or racah_C_meV is not None) and (
            slater_F2_meV is not None or slater_F4_meV is not None
        ):
            raise ValueError(
                "Cannot specify Racah parameters ('racah_B', 'racah_C') simultaneously with Slater "
                "integrals ('F2', 'F4'); provide either ('racah_B', 'racah_C') or ('F2', 'F4')."
            )
        if (racah_B_meV is None) != (racah_C_meV is None):
            raise ValueError(
                "Both 'racah_B' and 'racah_C' must be supplied together when using Racah electrostatic input."
            )
        if subshell == "t2g" and (
            racah_B_meV is not None
            or racah_C_meV is not None
            or slater_F2_meV is not None
            or slater_F4_meV is not None
        ):
            raise ValueError(
                "Racah ('racah_B', 'racah_C') and 5-orbital Slater ('F2', 'F4') inputs require a full "
                "5-orbital 'd1'..'d9' shell (got 3-orbital 't2g' shell, which uses Kanamori 'U', 'J_hund')."
            )

        # Build canonical Fock sector basis (sorted bitmasks with popcount == n_elec)
        basis_states: List[int] = []
        for comb in combinations(range(self.n_modes), self.n_elec):
            mask = 0
            for m in comb:
                mask |= 1 << m
            basis_states.append(mask)
        basis_states.sort()
        self.basis_states = tuple(basis_states)
        self.dim = len(self.basis_states)
        self._state_to_idx: Dict[int, int] = {st: idx for idx, st in enumerate(self.basis_states)}

        # 1-body angular momentum matrices in {yz, zx, xy[, x2-y2, 3z2-r2]}
        _, lx_full, ly_full, lz_full = _build_d_orbital_basis_and_L()
        n_o = self.n_orb
        self.l1_x = lx_full[:n_o, :n_o]
        self.l1_y = ly_full[:n_o, :n_o]
        self.l1_z = lz_full[:n_o, :n_o]

        # 1-body Crystal Electric Field matrix h_cef (n_orb x n_orb)
        h_orb = np.zeros((n_o, n_o), dtype=np.complex128)
        if n_o == 5 and ten_Dq_meV != 0.0:
            dq10 = float(ten_Dq_meV)
            # Barycenter-conserving octahedral splitting: E(eg) - E(t2g) = 10Dq
            for a in (0, 1, 2):
                h_orb[a, a] -= 0.4 * dq10
            for a in (3, 4):
                h_orb[a, a] += 0.6 * dq10

        if self.used_stk_trigonal:
            h_orb = h_orb + stk_trigonal_cef_matrix(
                self.trigonal_v_meV,
                self.trigonal_v_prime_meV,
                n_orb=n_o,
            )
        elif trigonal_meV != 0.0:
            # Legacy intra-t2g [111] trigonal field on {yz, zx, xy}: (Delta_trig / 3) * sum_{a != b} |a><b|
            # Splits 1-electron E(a_1g) - E(e_g^pi) = Delta_trig (equivalent to STK v = Delta_trig, v' = 0).
            dt = float(trigonal_meV) / 3.0
            for a in range(3):
                for b in range(3):
                    if a != b:
                        h_orb[a, b] += dt

        if c3_bkq_meV:
            if n_o != 5:
                raise ValueError("C3 spherical-tensor crystal field 'Bkq_c3' requires a 5-orbital 'd' shell.")
            h_orb = h_orb + c3_spherical_tensor_cef_matrix(c3_bkq_meV)

        if tetragonal_t2g_meV != 0.0:
            # Tetragonal [001] splitting inside t2g: E(xy) - E(yz, zx) = tetragonal_t2g_meV
            dt2 = float(tetragonal_t2g_meV)
            h_orb[0, 0] -= dt2 / 3.0
            h_orb[1, 1] -= dt2 / 3.0
            h_orb[2, 2] += 2.0 * dt2 / 3.0

        if n_o == 5 and tetragonal_eg_meV != 0.0:
            # Tetragonal [001] splitting inside eg: E(x^2-y^2) - E(3z^2-r^2) = tetragonal_eg_meV
            deg = float(tetragonal_eg_meV)
            h_orb[3, 3] += 0.5 * deg
            h_orb[4, 4] -= 0.5 * deg

        if orthorhombic_meV != 0.0:
            dor = float(orthorhombic_meV)
            h_orb[0, 0] += 0.5 * dor
            h_orb[1, 1] -= 0.5 * dor

        if orbital_energies_meV is not None:
            if len(orbital_energies_meV) != n_o:
                raise ValueError(
                    f"orbital_energies_meV length {len(orbital_energies_meV)} != n_orb ({n_o})"
                )
            for a, e_a in enumerate(orbital_energies_meV):
                h_orb[a, a] += float(e_a)

        if one_body_cef_matrix_meV is not None:
            mat = np.asarray(one_body_cef_matrix_meV, dtype=np.complex128)
            if mat.shape != (n_o, n_o):
                raise ValueError(f"one_body_cef_matrix_meV shape {mat.shape} != ({n_o}, {n_o})")
            h_orb = h_orb + mat

        self.h_cef_1body_meV = 0.5 * (h_orb + h_orb.conj().T)
        self.soc_meV = float(soc_meV)
        self.U_meV = float(U_meV)
        self.J_hund_meV = float(J_hund_meV)

        # Build 1-body spin-orbital matrix h_1body (2*n_orb x 2*n_orb), scaling L by orbital_reduction_k (F5)
        s_half = spin_matrices(0.5)
        h1_so = np.kron(self.h_cef_1body_meV, np.eye(2, dtype=np.complex128))
        if self.soc_meV != 0.0 and self.orbital_reduction_k != 0.0:
            h1_so = h1_so + (self.orbital_reduction_k * self.soc_meV) * (
                np.kron(self.l1_x, s_half["Sx"])
                + np.kron(self.l1_y, s_half["Sy"])
                + np.kron(self.l1_z, s_half["Sz"])
            )
        self.h1_spin_orbital_meV = 0.5 * (h1_so + h1_so.conj().T)

        # Build 2-body Coulomb tensor V[a, b, c, d]
        self.coulomb_parametrization: str
        if subshell == "t2g":
            self.coulomb_parametrization = "kanamori_t2g"
            self.slater_F0_meV = 0.0
            self.slater_F2_meV = 0.0
            self.slater_F4_meV = 0.0
            self.racah_B_meV = 0.0
            self.racah_C_meV = 0.0
            self.v2_orb_meV = _kanamori_t2g_integrals(self.U_meV, self.J_hund_meV)
        else:
            if racah_B_meV is not None and racah_C_meV is not None:
                self.coulomb_parametrization = "racah_BC"
                f2, f4 = racah_bc_to_slater_f2_f4(racah_B_meV, racah_C_meV)
                b_eff, c_eff = float(racah_B_meV), float(racah_C_meV)
            elif slater_F2_meV is not None or slater_F4_meV is not None:
                self.coulomb_parametrization = "slater_F2_F4"
                f2 = float(slater_F2_meV or 0.0)
                f4 = float(slater_F4_meV if slater_F4_meV is not None else f4_over_f2 * f2)
                b_eff, c_eff = slater_f2_f4_to_racah_bc(f2, f4)
            else:
                self.coulomb_parametrization = "hund_JH_ratio"
                # Standard atomic d-shell relation: J_H = (F^2 + F^4) / 14, F^4 / F^2 = f4_over_f2
                f2 = 14.0 * self.J_hund_meV / (1.0 + float(f4_over_f2))
                f4 = float(f4_over_f2) * f2
                b_eff, c_eff = slater_f2_f4_to_racah_bc(f2, f4)
            # Set F^0 = U - (4/49)(F^2 + F^4) so intra-orbital repulsion V[a, a, a, a] == U_meV
            # identically for all 5 real cubic d orbitals {yz, zx, xy, x^2-y^2, 3z^2-r^2}.
            f0 = self.U_meV - (4.0 / 49.0) * (f2 + f4)
            self.slater_F0_meV = float(f0)
            self.slater_F2_meV = float(f2)
            self.slater_F4_meV = float(f4)
            self.racah_B_meV = float(b_eff)
            self.racah_C_meV = float(c_eff)
            self.v2_orb_meV = _slater_condon_real_d_integrals(f0, f2, f4)

        # Lift 1-body operators (L, S, M = L + g_s S) and H_ion to the N-electron Fock space
        eye2 = np.eye(2, dtype=np.complex128)
        eye_o = np.eye(n_o, dtype=np.complex128)
        self.Lx = self._lift_one_body(np.kron(self.l1_x, eye2))
        self.Ly = self._lift_one_body(np.kron(self.l1_y, eye2))
        self.Lz = self._lift_one_body(np.kron(self.l1_z, eye2))
        self.Sx = self._lift_one_body(np.kron(eye_o, s_half["Sx"]))
        self.Sy = self._lift_one_body(np.kron(eye_o, s_half["Sy"]))
        self.Sz = self._lift_one_body(np.kron(eye_o, s_half["Sz"]))
        self.Mx = self.orbital_reduction_k * self.Lx + self.g_spin * self.Sx
        self.My = self.orbital_reduction_k * self.Ly + self.g_spin * self.Sy
        self.Mz = self.orbital_reduction_k * self.Lz + self.g_spin * self.Sz
        self.u_time_reversal = self._build_many_body_time_reversal()

        h_many = self._lift_one_body(self.h1_spin_orbital_meV)
        if np.any(np.abs(self.v2_orb_meV) > 1e-15) and self.n_elec >= 2:
            h_many = h_many + self._lift_two_body_orbital(self.v2_orb_meV)
        self.H_ion_meV = 0.5 * (h_many + h_many.conj().T)

    @staticmethod
    def _parse_shell(shell: str) -> Tuple[str, int]:
        s = str(shell).strip().lower()
        if s in _TM_ION_PRESETS:
            return _TM_ION_PRESETS[s]
        for prefix, max_n in (("t2g", 5), ("3d", 9), ("4d", 9), ("5d", 9), ("d", 9)):
            if s.startswith(prefix) and s[len(prefix) :].isdigit():
                n = int(s[len(prefix) :])
                sub = "t2g" if prefix == "t2g" else "d"
                if not (1 <= n <= max_n):
                    raise ValueError(f"Electron count for {prefix} must be in 1..{max_n}, got {n}")
                return sub, n
        raise ValueError(
            f"Unsupported transition-metal shell {shell!r}; expected 't2g1'..'t2g5', 'd1'..'d9', "
            f"or ion preset {sorted(_TM_ION_PRESETS.keys())}."
        )

    def _lift_one_body(self, mat_so: np.ndarray) -> np.ndarray:
        """Lifts a `2*n_orb x 2*n_orb` spin-orbital matrix `sum_{p,q} t_{pq} c^+_p c_q` to Fock space."""
        out = np.zeros((self.dim, self.dim), dtype=np.complex128)
        nz_pq = [
            (p, q, complex(mat_so[p, q]))
            for p in range(self.n_modes)
            for q in range(self.n_modes)
            if abs(mat_so[p, q]) > 1e-15
        ]
        if not nz_pq:
            return out
        s2i = self._state_to_idx
        for col, st in enumerate(self.basis_states):
            for p, q, val in nz_pq:
                if not (st & (1 << q)):
                    continue
                s1, st1 = _fermion_annihilate_sign_and_state(st, q)
                s2, st2 = _fermion_create_sign_and_state(st1, p)
                if s2 != 0:
                    out[s2i[st2], col] += (s1 * s2) * val
        return out

    def _lift_two_body_orbital(self, v_orb: np.ndarray) -> np.ndarray:
        """
        Lifts `1/2 sum_{a,b,c,d} sum_{s,s'} V[a, b, c, d] c^+_{a,s} c^+_{b,s'} c_{d,s'} c_{c,s}`
        to the `N`-electron Fock sector.
        """
        out = np.zeros((self.dim, self.dim), dtype=np.complex128)
        terms: List[Tuple[int, int, int, int, float]] = []
        n_o = self.n_orb
        for a in range(n_o):
            for b in range(n_o):
                for c in range(n_o):
                    for d in range(n_o):
                        v_val = float(v_orb[a, b, c, d])
                        if abs(v_val) <= 1e-15:
                            continue
                        for s1 in (0, 1):
                            p = 2 * a + s1
                            r = 2 * c + s1
                            for s2 in (0, 1):
                                q = 2 * b + s2
                                u = 2 * d + s2
                                if p == q or r == u:
                                    continue
                                terms.append((p, q, u, r, 0.5 * v_val))
        s2i = self._state_to_idx
        for col, st in enumerate(self.basis_states):
            for p, q, u, r, coeff in terms:
                # Apply c_r, then c_u, then c^+_q, then c^+_p
                bit_r = 1 << r
                bit_u = 1 << u
                if (st & bit_r) == 0 or (st & bit_u) == 0:
                    continue
                sg1, st1 = _fermion_annihilate_sign_and_state(st, r)
                sg2, st2 = _fermion_annihilate_sign_and_state(st1, u)
                sg3, st3 = _fermion_create_sign_and_state(st2, q)
                if sg3 == 0:
                    continue
                sg4, st4 = _fermion_create_sign_and_state(st3, p)
                if sg4 == 0:
                    continue
                out[s2i[st4], col] += (sg1 * sg2 * sg3 * sg4) * coeff
        return out

    def _build_many_body_time_reversal(self) -> np.ndarray:
        """
        Builds the unitary part `U_Theta` of many-electron time reversal `Theta = U_Theta K`
        for real cubic orbitals (`Theta c^+_{a,up} Theta^-1 = +c^+_{a,dn}`,
        `Theta c^+_{a,dn} Theta^-1 = -c^+_{a,up}`).
        """
        u_tr = np.zeros((self.dim, self.dim), dtype=np.complex128)
        s2i = self._state_to_idx
        for col, st in enumerate(self.basis_states):
            # In ascending mode order m_1 < m_2 < ... < m_N:
            # Theta (c^+_{m_1} ... c^+_{m_N} |0>) = (Theta c^+_{m_1} Theta^-1) ... |0>
            cur_state = 0
            cur_sign = 1
            modes = [m for m in range(self.n_modes) if (st & (1 << m))]
            # Apply transformed creation operators from right to left (m_N down to m_1)
            for m in reversed(modes):
                orb = m >> 1
                spin = m & 1
                if spin == 0:
                    # up -> +dn
                    target_m = 2 * orb + 1
                    op_sign = 1
                else:
                    # dn -> -up
                    target_m = 2 * orb
                    op_sign = -1
                sg, cur_state = _fermion_create_sign_and_state(cur_state, target_m)
                cur_sign *= op_sign * sg
            u_tr[s2i[cur_state], col] = float(cur_sign)
        return u_tr


# ============================================================================
# 5. Declarative Single-Ion Solution, Thermodynamics & Gauge-Fixed Projection
# ============================================================================


def _expm1c(x: np.ndarray) -> np.ndarray:
    """Smooth analytic `(exp(x) - 1) / x` with Taylor series near `x = 0` (`C^infty`)."""
    out = np.empty_like(x, dtype=np.float64)
    small = np.abs(x) < 1.0e-6
    xs = x[small]
    out[small] = 1.0 + xs * (0.5 + xs * (1.0 / 6.0 + xs / 24.0))
    xl = x[~small]
    out[~small] = np.expm1(xl) / xl
    return out


def static_operator_susceptibility(
    hamiltonian_meV: np.ndarray,
    operators: Sequence[np.ndarray],
    temperatures_K: Sequence[float] | np.ndarray,
) -> np.ndarray:
    r"""
    Isothermal static susceptibility `\chi_{ab}(T) = \partial <A_a> / \partial h_b` of Hermitian operators `A_a` for
    `H' = H - \sum_b h_b A_b`, from the Lehmann (Kubo) sum in the eigenbasis of `hamiltonian_meV`:

        `\chi_{ab} = \sum_{nm} (p_n - p_m) / (E_m - E_n) Re(<n|A_a|m><m|A_b|n>) - \beta <A_a><A_b>`,

    with the degenerate (`E_n = E_m`, Curie) terms taken by the smooth divided-difference limit `\beta p_n` (the
    same kernel as `SingleIonResult.susceptibility_tensor_vs_T`, overflow-free down to `T -> 0`). Any finite level
    scheme works: a crystal-field multiplet in a magnetic field (pass `H_CEF + Zeeman`), Stark operators
    `D_a = \partial H / \partial E_a`, quadrupoles or strain operators. Units: `meV^{-1}` times the operators' units
    squared. Returns an array `(n_T, n_ops, n_ops)`.
    """
    h = np.asarray(hamiltonian_meV, dtype=np.complex128)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError(f"hamiltonian_meV must be square, got shape {h.shape}")
    if not np.allclose(h, h.conj().T, atol=1.0e-9 * max(1.0, float(np.max(np.abs(h))))):
        raise ValueError("hamiltonian_meV must be Hermitian")
    ops = [np.asarray(a, dtype=np.complex128) for a in operators]
    if not ops:
        raise ValueError("operators must not be empty")
    for a in ops:
        if a.shape != h.shape:
            raise ValueError(f"operator shape {a.shape} does not match the Hamiltonian {h.shape}")
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must be non-empty and strictly positive")
    e_vals, vecs = np.linalg.eigh(h)
    e_vals = np.real(e_vals) - float(np.min(np.real(e_vals)))
    ops_eig = [vecs.conj().T @ a @ vecs for a in ops]
    n_ops = len(ops_eig)
    s_ab = np.empty((n_ops, n_ops) + h.shape, dtype=np.float64)
    for ia in range(n_ops):
        for ib in range(ia, n_ops):
            prod = np.real(ops_eig[ia] * ops_eig[ib].T)
            s_ab[ia, ib] = prod
            s_ab[ib, ia] = prod.T
    diag = np.array([np.real(np.diag(a)) for a in ops_eig])  # (n_ops, dim)
    e_min = np.minimum(e_vals[:, None], e_vals[None, :])
    abs_de = np.abs(e_vals[None, :] - e_vals[:, None])
    out = np.zeros((temps.size, n_ops, n_ops), dtype=np.float64)
    for it, t_k in enumerate(temps):
        beta = 1.0 / (KB_MEV_PER_K * float(t_k))
        boltz = np.exp(-beta * e_vals)
        z_part = float(np.sum(boltz))
        kern = (np.exp(-beta * e_min) / z_part) * beta * _expm1c(-beta * abs_de)
        mean = diag @ (boltz / z_part)
        chi = np.einsum("nm,abnm->ab", kern, s_ab) - beta * np.outer(mean, mean)
        out[it] = 0.5 * (chi + chi.T)
    return out


def _so3_to_su2(rot: np.ndarray) -> np.ndarray:
    """
    Lifts a proper rotation `Q in SO(3)` to `W in SU(2)` satisfying
    `W^dag S_gamma W = sum_beta Q[gamma, beta] S_beta` for `S_alpha = sigma_alpha / 2`.
    """
    q = np.asarray(rot, dtype=np.float64)
    # Quaternion / Shepperd extraction from trace & skew-symmetric part of Q:
    # For W = exp(-i theta/2 n . sigma) = cos(theta/2) I - i sin(theta/2) (n . sigma),
    # W^dag S_gamma W = cos(theta) S_gamma + (1 - cos) n_gamma (n . S) - sin(theta) (n x S)_gamma
    # => Q[gamma, beta] = cos(theta) delta_{gb} + (1 - cos) n_g n_b - sin(theta) sum_a eps_{a g b} n_a
    # => Q[gamma, beta] - Q[beta, gamma] = -2 sin(theta) eps_{a g b} n_a (note eps_{x y z} = +1 => Q[y,z]-Q[z,y] = -2 sin n_x)
    tr = float(np.trace(q))
    cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    theta = math.acos(cos_th)
    if theta < 1.0e-11:
        return np.eye(2, dtype=np.complex128)

    if abs(math.pi - theta) > 1.0e-5:
        denom = 2.0 * math.sin(theta)
        nx = (q[2, 1] - q[1, 2]) / denom
        ny = (q[0, 2] - q[2, 0]) / denom
        nz = (q[1, 0] - q[0, 1]) / denom
    else:
        # Near theta = pi: symmetric part 0.5*(Q + I) = n n^T
        sym = 0.5 * (q + np.eye(3))
        idx = int(np.argmax(np.diag(sym)))
        n_vec = sym[:, idx].copy()
        norm = float(np.linalg.norm(n_vec))
        n_vec = n_vec / max(norm, 1e-15)
        nx, ny, nz = float(n_vec[0]), float(n_vec[1]), float(n_vec[2])

    n_norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / n_norm, ny / n_norm, nz / n_norm

    s_half = spin_matrices(0.5)
    n_dot_sigma = 2.0 * (nx * s_half["Sx"] + ny * s_half["Sy"] + nz * s_half["Sz"])
    c_h = math.cos(0.5 * theta)
    s_h = math.sin(0.5 * theta)
    # Try both +/- theta signs and pick exact match to Q[gamma, beta] = 2 Tr(S_beta W^dag S_gamma W)
    best_w = np.eye(2, dtype=np.complex128)
    best_err = 1.0e9
    s_list = (s_half["Sx"], s_half["Sy"], s_half["Sz"])
    for sgn in (1.0, -1.0):
        w_cand = c_h * np.eye(2, dtype=np.complex128) - 1j * (sgn * s_h) * n_dot_sigma
        q_chk = np.zeros((3, 3), dtype=np.float64)
        for g_idx in range(3):
            op_rot = w_cand.conj().T @ s_list[g_idx] @ w_cand
            for b_idx in range(3):
                q_chk[g_idx, b_idx] = float(2.0 * np.real(np.trace(s_list[b_idx] @ op_rot)))
        err = float(np.max(np.abs(q_chk - q)))
        if err < best_err:
            best_err = err
            best_w = w_cand
    return best_w


@dataclass
class SingleIonSpec:
    """
    Declarative Stage-1 (`single_ion`) specification supporting both `4f^n` rare-earth
    ions (`Ce3+` .. `Yb3+`, `f1` .. `f13`) and `3d/4d/5d` transition-metal ions
    (`t2g1` .. `t2g5`, `d1` .. `d9`, `Ir4+`, `Ru3+`, `Co2+`, `Ni2+`, `Cu2+`, `Fe3+`).
    """

    shell: str
    energy_unit: str = "meV"
    crystal_field: Dict[str, Any] = field(default_factory=dict)
    soc: float = 0.0
    U: float = 0.0
    J_hund: float = 0.0
    g_spin: float = 2.0
    orbital_reduction_k: float = 1.0
    b_field_T: Tuple[float, float, float] | None = None
    b_field_c3_spherical: Tuple[float, float, float] | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SingleIonSpec":
        allowed_keys = {
            "shell",
            "energy_unit",
            "unit",
            "crystal_field",
            "soc",
            "U",
            "J_hund",
            "hund",
            "g_spin",
            "orbital_reduction_k",
            "k_orbital",
            "b_field_T",
            "b_field_c3_spherical",
        }
        unknown_keys = sorted(str(k) for k in data.keys() if k not in allowed_keys)
        if unknown_keys:
            raise ValueError(
                f"Unknown key(s) in SingleIonSpec: {unknown_keys}. "
                f"Supported keys are {sorted(allowed_keys)}."
            )
        unit = str(data.get("energy_unit", data.get("unit", "meV")))
        cf = dict(data.get("crystal_field", {}) or {})
        k_orb = data.get(
            "orbital_reduction_k",
            data.get("k_orbital", cf.get("orbital_reduction_k", cf.get("k_orbital", 1.0))),
        )
        b_t = data.get("b_field_T", None)
        b_c3 = data.get("b_field_c3_spherical", None)
        return cls(
            shell=str(data["shell"]),
            energy_unit=unit,
            crystal_field=cf,
            soc=float(data.get("soc", 0.0)),
            U=float(data.get("U", 0.0)),
            J_hund=float(data.get("J_hund", data.get("hund", 0.0))),
            g_spin=float(data.get("g_spin", 2.0)),
            orbital_reduction_k=float(k_orb),
            b_field_T=None if b_t is None else tuple(float(x) for x in b_t),
            b_field_c3_spherical=None if b_c3 is None else tuple(float(x) for x in b_c3),
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "shell": self.shell,
            "energy_unit": self.energy_unit,
            "crystal_field": dict(self.crystal_field),
            "soc": self.soc,
            "U": self.U,
            "J_hund": self.J_hund,
            "g_spin": self.g_spin,
            "orbital_reduction_k": self.orbital_reduction_k,
        }
        if self.b_field_T is not None:
            out["b_field_T"] = [float(x) for x in self.b_field_T]
        if self.b_field_c3_spherical is not None:
            out["b_field_c3_spherical"] = [float(x) for x in self.b_field_c3_spherical]
        return out

    def analyze(self) -> Dict[str, Any]:
        """Builds and audits the single-ion Hamiltonian conventions, 1-body CEF matrix, and assumption checklist."""
        res = solve_single_ion(self)
        return {
            "spec": self.to_dict(),
            "ion_kind": res.ion_kind,
            "hilbert_space_dim": res.dim,
            "hamiltonian_preview": res.hamiltonian_preview,
            "assumption_checklist": res.assumption_checklist,
            "conventions": res.cef_conventions(),
        }

    @property
    def hamiltonian_preview(self) -> str:
        return solve_single_ion(self).hamiltonian_preview

    def assumption_checklist(self) -> List[Dict[str, Any]]:
        return solve_single_ion(self).assumption_checklist


@dataclass
class SingleIonResult:
    """
    Exact Stage-1 (`single_ion`) eigen-decomposition and thermodynamic response engine.
    """

    spec: SingleIonSpec
    ion_kind: str  # "4f_j_multiplet" or "tm_fock_space"
    model: RareEarthJMultipletCEF | TransitionMetalIonCEF
    energies_meV: np.ndarray  # ascending, shifted so E_0 == 0
    ground_energy_raw_meV: float
    eigenvectors: np.ndarray  # columns |n>, shape (D, D)

    @property
    def dim(self) -> int:
        return int(self.energies_meV.shape[0])

    def ground_degeneracy(self, tol_meV: float = 1.0e-6) -> int:
        return int(np.sum((self.energies_meV - self.energies_meV[0]) <= float(tol_meV)))

    def one_body_cef_matrix(self, unit: str | None = None) -> np.ndarray:
        """
        Returns the `n_orb x n_orb` (`5 x 5` for `d^n`, `3 x 3` for `t2g^n`) one-body crystal-field
        matrix in the real cubic `d`-orbital basis `{d_yz, d_zx, d_xy[, d_{x^2-y^2}, d_{3z^2-r^2}]}`,
        converted to `unit` (defaults to `self.spec.energy_unit`).
        """
        if not isinstance(self.model, TransitionMetalIonCEF):
            raise ValueError("one_body_cef_matrix applies to transition-metal Fock-space ions ('d^n' / 't2g^n').")
        dst_unit = self.spec.energy_unit if unit is None else str(unit)
        scale = convert_energy(1.0, "meV", dst_unit)
        mat = self.model.h_cef_1body_meV * scale
        if float(np.max(np.abs(np.imag(mat)))) < 1.0e-12:
            return np.real(mat).astype(np.float64)
        return mat

    def cef_conventions(self) -> Dict[str, Any]:
        """Returns explicit coordinate-axis, Slater/Racah, and Sugano-Tanabe-Kamimura sign conventions."""
        u = self.spec.energy_unit
        scale = convert_energy(1.0, "meV", u)
        if not isinstance(self.model, TransitionMetalIonCEF):
            mod4f = self.model
            return {
                "ion_kind": self.ion_kind,
                "shell": self.spec.shell,
                "energy_unit": u,
                "J": mod4f.J,
                "L": mod4f.L,
                "S": mod4f.S,
                "g_J": mod4f.g_J,
            }
        mod = self.model
        orb_names = list(D_ORBITAL_NAMES[: mod.n_orb])
        out: Dict[str, Any] = {
            "ion_kind": self.ion_kind,
            "shell": self.spec.shell,
            "subshell": mod.subshell,
            "energy_unit": u,
            "orbital_basis": orb_names,
            "one_body_cef_matrix": self.one_body_cef_matrix(unit=u).tolist(),
            "c3_trigonal_frame": {
                "Z_c3_cubic": [1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)],
                "X_c3_cubic": [1.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0)],
                "Y_c3_cubic": [-1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0],
                "c3_to_cubic_matrix": TRIGONAL_C3_TO_CUBIC_MATRIX.tolist(),
                "stk_sign_convention": (
                    "<t2 x_0 | V_trig | t2 x_0> = +(2/3) v, <t2 x_+- | V_trig | t2 x_+-> = -(1/3) v "
                    "(so E(a_1) - E(e) = +v, matching legacy 'trigonal' when v' = 0), "
                    "<t2 x_+- | V_trig | e u_+-> = v' (Sugano-Tanabe-Kamimura 1970 Ch. 7). "
                    "For d^3 (Cr^3+ in ruby, zeta > 0): v > 0 places ^2E(Ebar = R_1) below ^2E(2Abar = R_2), "
                    "and v' > 0 places ^4A_2(2Abar, +-3/2) below ^4A_2(Ebar, +-1/2) (2D < 0)."
                ),
                "legacy_trigonal_note": (
                    "crystal_field['trigonal'] ('Delta_trig') acts strictly inside the 3-orbital t2g block "
                    "(equivalent to STK v = trigonal with v' = 0, omitting t2g-eg mixing)."
                ),
            },
        }
        if mod.subshell == "d":
            out["slater_racah_convention"] = {
                "parametrization": mod.coulomb_parametrization,
                "slater_definition": (
                    "Unnormalized Condon-Shortley radial integrals F^k (k = 0, 2, 4), NOT reduced F_k "
                    "(F^2 = 49 F_2, F^4 = 441 F_4)."
                ),
                "conversion_formula": "F^2 = 49 * B + 7 * C, F^4 = (63 / 5) * C = 12.6 * C",
                f"F2_{u}": mod.slater_F2_meV * scale,
                f"F4_{u}": mod.slater_F4_meV * scale,
                f"racah_B_{u}": mod.racah_B_meV * scale,
                f"racah_C_{u}": mod.racah_C_meV * scale,
                "F2_meV": mod.slater_F2_meV,
                "F4_meV": mod.slater_F4_meV,
                "racah_B_meV": mod.racah_B_meV,
                "racah_C_meV": mod.racah_C_meV,
            }
        return out

    @property
    def hamiltonian_preview(self) -> str:
        u = self.spec.energy_unit
        scale = convert_energy(1.0, "meV", u)
        if not isinstance(self.model, TransitionMetalIonCEF):
            return (
                f"H_CEF({self.spec.shell}, 4f J={self.model.J:g}, dim={self.dim}, unit={u})"
            )
        mod = self.model
        parts = [
            f"H_ion({self.spec.shell} [{mod.subshell}^{mod.n_elec}], dim={self.dim}, unit={u}) = H_CEF + zeta (L . S) + H_ee"
        ]
        cef_terms = []
        if mod.n_orb == 5 and abs(mod.ten_Dq_meV) > 1.0e-15:
            cef_terms.append(f"10Dq={mod.ten_Dq_meV * scale:.4g} {u}")
        if mod.used_stk_trigonal or abs(mod.trigonal_v_meV) > 1.0e-15 or abs(mod.trigonal_v_prime_meV) > 1.0e-15:
            if mod.used_stk_trigonal:
                cef_terms.append(
                    f"STK_trig(v={mod.trigonal_v_meV * scale:+.4g}, v'={mod.trigonal_v_prime_meV * scale:+.4g} {u}; C3||[111])"
                )
            else:
                cef_terms.append(
                    f"trigonal_t2g_only(Delta_trig={mod.legacy_trigonal_meV * scale:+.4g} {u} [v'=0])"
                )
        if mod.c3_bkq_meV:
            cef_terms.append(f"Bkq_c3={list(mod.c3_bkq_meV.keys())}")
        cef_terms.append(f"zeta={mod.soc_meV * scale:.4g} {u}")
        parts.append("[" + ", ".join(cef_terms) + "]")
        if mod.subshell == "d":
            parts.append(
                f"Slater F^k (unnormalized F^k, NOT reduced F_k; F^2 = 49*B + 7*C, F^4 = 63*C/5): "
                f"B={mod.racah_B_meV * scale:.4g}, C={mod.racah_C_meV * scale:.4g} {u} "
                f"-> F^2={mod.slater_F2_meV * scale:.6g} {u} ({mod.slater_F2_meV:.4f} meV), "
                f"F^4={mod.slater_F4_meV * scale:.6g} {u} ({mod.slater_F4_meV:.4f} meV)"
            )
        else:
            parts.append(
                f"Kanamori t2g: U={mod.U_meV * scale:.4g} {u}, J_H={mod.J_hund_meV * scale:.4g} {u}"
            )
        return " | ".join(parts)

    @property
    def assumption_checklist(self) -> List[Dict[str, Any]]:
        u = self.spec.energy_unit
        scale = convert_energy(1.0, "meV", u)
        cf = self.spec.crystal_field or {}
        items: List[Dict[str, Any]] = []
        if not isinstance(self.model, TransitionMetalIonCEF):
            items.append(
                {
                    "parameter": "4f Stevens operator convention",
                    "resolved_value": f"shell={self.spec.shell}, J={self.model.J:g}, g_J={self.model.g_J:.6f}",
                    "explicitly_specified": True,
                    "confirm_if_ambiguous": "Confirm Hutchings (1964) O_k^q normalization vs Wybourne B^k_q spherical tensors.",
                }
            )
            return items

        mod = self.model
        if mod.subshell == "d":
            items.append(
                {
                    "parameter": "Slater integrals F^k vs reduced F_k & Racah (B, C) conversion",
                    "resolved_value": (
                        f"Convention: unnormalized Condon-Shortley F^k (NOT F_k; F^2 = 49 F_2, F^4 = 441 F_4); "
                        f"formula: F^2 = 49*B + 7*C, F^4 = (63/5)*C; "
                        f"values ({mod.coulomb_parametrization}): B = {mod.racah_B_meV * scale:.6g} {u}, "
                        f"C = {mod.racah_C_meV * scale:.6g} {u} <=> "
                        f"F^2 = {mod.slater_F2_meV * scale:.6g} {u} ({mod.slater_F2_meV:.6g} meV), "
                        f"F^4 = {mod.slater_F4_meV * scale:.6g} {u} ({mod.slater_F4_meV:.6g} meV)"
                    ),
                    "explicitly_specified": bool(
                        {"racah_B", "racah_C", "F2", "F4"} & set(cf.keys()) or abs(self.spec.J_hund) > 0.0
                    ),
                    "confirm_if_ambiguous": (
                        "Verify input uses unnormalized F^k (or racah_B/racah_C) rather than Condon-Shortley "
                        "reduced F_2 = F^2/49, F_4 = F^4/441."
                    ),
                }
            )

        items.append(
            {
                "parameter": "Trigonal crystal-field parameterization (STK v, v' vs intra-t2g 'trigonal')",
                "resolved_value": (
                    f"C_3 || [111]; v = {mod.trigonal_v_meV * scale:+.6g} {u}, "
                    f"v' = {mod.trigonal_v_prime_meV * scale:+.6g} {u} "
                    f"({'Sugano-Tanabe-Kamimura 5-orbital (v, v_prime)' if mod.used_stk_trigonal else 'legacy intra-t2g-only trigonal (v_prime = 0)'}); "
                    "STK matrix elements: <t2 x_0|V|t2 x_0> = +(2/3)v, <t2 x_+-|V|t2 x_+-> = -(1/3)v, "
                    "<t2 x_+-|V|e u_+-> = v'. For d^3 (Cr^3+, zeta > 0), v > 0 puts ^2E(Ebar = R_1) below "
                    "^2E(2Abar = R_2) and v' > 0 yields 2D(^4A_2) < 0 (+-3/2 = 2Abar below +-1/2 = Ebar)."
                ),
                "explicitly_specified": bool(
                    {"trigonal", "Delta_trig", "trigonal_v", "trigonal_v_prime", "Bkq_c3", "trigonal_Bkq"}
                    & set(cf.keys())
                ),
                "confirm_if_ambiguous": (
                    "Note that crystal_field['trigonal'] acts ONLY within t2g (v' = 0) and underestimates "
                    "d^3 ^4A_2 zero-field splitting by ~16x; pass 'trigonal_v' and 'trigonal_v_prime' for "
                    "t2g-eg trigonal mixing."
                ),
            }
        )
        items.append(
            {
                "parameter": "Orbital reduction factor k (covalency scaling on L in SOC & Zeeman)",
                "resolved_value": f"k = {mod.orbital_reduction_k:.6g} (H_SO = k * zeta * L.S, mu = -mu_B * (k * L + g_s * S))",
                "explicitly_specified": abs(mod.orbital_reduction_k - 1.0) > 1.0e-12,
                "confirm_if_ambiguous": "Set orbital_reduction_k < 1 to model covalent orbital angular momentum quenching.",
            }
        )
        return items

    def level_table(self, tol_meV: float = 1.0e-5) -> List[Dict[str, Any]]:
        """
        Groups exact eigenvalues into degenerate multiplets with energies in `meV`, `K`, and `cm^-1`,
        annotating each multiplet with total spin `S` (from `<S^2>`), octahedral `O_h` parent term
        projection weights (`^{2S+1}Gamma`), strong-field `t_{2g}^k e_g^{N-k}` configuration weights,
        and `C_3` (`[111]`) double-group irrep labels (`Ebar`, `2Abar`, `A`, `E`, etc.).
        """
        levels: List[Dict[str, Any]] = []
        if self.dim == 0:
            return levels

        tm_sym: Dict[str, Any] | None = None
        c3_commutes_globally = False
        if isinstance(self.model, TransitionMetalIonCEF):
            tm_sym = _tm_fock_symmetry_analyzers(self.model.subshell, self.model.n_elec)
            u_c3 = tm_sym["u_c3"]
            h_norm = max(1.0, float(np.linalg.norm(self.model.H_ion_meV)))
            comm_err = float(np.linalg.norm(self.model.H_ion_meV @ u_c3 - u_c3 @ self.model.H_ion_meV)) / h_norm
            c3_commutes_globally = comm_err <= 1.0e-8

        start = 0
        for idx in range(1, self.dim + 1):
            if idx == self.dim or (self.energies_meV[idx] - self.energies_meV[start]) > tol_meV:
                deg = int(idx - start)
                e_mean = float(np.mean(self.energies_meV[start:idx]))
                row: Dict[str, Any] = {
                    "multiplet_index": len(levels),
                    "state_indices": list(range(start, idx)),
                    "degeneracy": deg,
                    "energy_meV": e_mean,
                    "energy_K": e_mean * MEV_TO_K,
                    "energy_cm_inv": e_mean * MEV_TO_INV_CM,
                }
                if tm_sym is not None:
                    v_sub = self.eigenvectors[:, start:idx]  # shape (D, deg)
                    s2_mat = tm_sym["S2"]
                    s2_exp = float(np.real(np.trace(v_sub.conj().T @ (s2_mat @ v_sub)))) / float(deg)
                    s2_exp = max(0.0, s2_exp)
                    s_val = 0.5 * (math.sqrt(1.0 + 4.0 * s2_exp) - 1.0)
                    row["spin_S"] = round(s_val, 6)
                    row["spin_S2_expectation"] = s2_exp

                    # Strong-field t2g^k eg^(N-k) configuration weights
                    prob_per_basis = np.sum(np.abs(v_sub) ** 2, axis=1) / float(deg)
                    cfg_w: Dict[str, float] = {}
                    for cfg_lbl, mask in tm_sym["config_masks"].items():
                        w_cfg = float(np.sum(prob_per_basis[mask]))
                        if w_cfg > 1.0e-6:
                            cfg_w[cfg_lbl] = round(w_cfg, 6)
                    row["config_weights"] = cfg_w

                    # Cubic O_h parent term weights ^{2S+1}Gamma
                    cub_w: Dict[str, float] = {}
                    best_term = ""
                    best_term_w = -1.0
                    for term_lbl, p_term in tm_sym["cubic_term_projs"].items():
                        pv = p_term @ v_sub
                        wt = float(np.real(np.sum(np.conj(v_sub) * pv))) / float(deg)
                        wt = max(0.0, wt)
                        if wt > best_term_w:
                            best_term_w = wt
                            best_term = term_lbl
                        if wt >= 1.0e-4:
                            cub_w[term_lbl] = round(wt, 6)
                    row["cubic_parent"] = best_term
                    row["cubic_parent_weights"] = dict(
                        sorted(cub_w.items(), key=lambda kv: kv[1], reverse=True)
                    )

                    # C_3 || [111] double-group irrep classification
                    u_c3 = tm_sym["u_c3"]
                    u_c3_sq = tm_sym["u_c3_sq"]
                    c3_sub = v_sub.conj().T @ (u_c3 @ v_sub)
                    c3_sq_sub = v_sub.conj().T @ (u_c3_sq @ v_sub)
                    closure = float(np.linalg.norm(c3_sub) ** 2) / float(deg)
                    c3_preserved = bool(c3_commutes_globally and abs(closure - 1.0) <= 1.0e-4)
                    row["c3_symmetry_preserved"] = c3_preserved

                    tr1 = complex(np.trace(c3_sub)) / float(deg)
                    tr2 = complex(np.trace(c3_sq_sub)) / float(deg)
                    if tm_sym["is_kramers"]:
                        # Spinor double group of C_3 (U^3 = -I):
                        #   Gamma_4: lam = exp(-i pi/3), Gamma_5: lam = exp(+i pi/3) -> Kramers pair Ebar
                        #   Gamma_6: lam = -1                                       -> Kramers pair 2Abar
                        lam_g4 = complex(0.5, -0.5 * math.sqrt(3.0))
                        lam_g5 = complex(0.5, +0.5 * math.sqrt(3.0))
                        lam_g6 = complex(-1.0, 0.0)
                        w_g4 = max(0.0, float((1.0 + tr1 / lam_g4 + tr2 / (lam_g4 * lam_g4)).real) / 3.0)
                        w_g5 = max(0.0, float((1.0 + tr1 / lam_g5 + tr2 / (lam_g5 * lam_g5)).real) / 3.0)
                        w_g6 = max(0.0, float((1.0 + tr1 / lam_g6 + tr2 / (lam_g6 * lam_g6)).real) / 3.0)
                        w_ebar = min(1.0, w_g4 + w_g5)
                        w_2abar = min(1.0, w_g6)
                        row["c3_irrep_weights"] = {
                            "Ebar": round(w_ebar, 6),
                            "2Abar": round(w_2abar, 6),
                        }
                        if not c3_preserved:
                            c3_lbl = "mixed_C3_broken"
                        elif deg == 1:
                            if w_g6 > 0.9:
                                c3_lbl = "Abar"
                            elif w_g4 >= w_g5:
                                c3_lbl = "Ebar(+1/2)"
                            else:
                                c3_lbl = "Ebar(-1/2)"
                        else:
                            n_eb = int(round(0.5 * deg * w_ebar))
                            n_2a = int(round(0.5 * deg * w_2abar))
                            if 2 * (n_eb + n_2a) == deg and (n_eb > 0 or n_2a > 0):
                                parts_c3 = []
                                if n_eb > 0:
                                    parts_c3.append("Ebar" if n_eb == 1 else f"{n_eb}Ebar")
                                if n_2a > 0:
                                    parts_c3.append("2Abar" if n_2a == 1 else f"{n_2a}(2Abar)")
                                c3_lbl = " + ".join(parts_c3)
                            else:
                                c3_lbl = "Ebar" if w_ebar >= w_2abar else "2Abar"
                        row["c3_irrep"] = c3_lbl
                    else:
                        # Single-valued irreps of C_3 (U^3 = +I): A (lam = +1), E (lam = exp(+-i 2pi/3))
                        lam_a = complex(1.0, 0.0)
                        lam_ep = complex(-0.5, -0.5 * math.sqrt(3.0))
                        lam_em = complex(-0.5, +0.5 * math.sqrt(3.0))
                        w_a = max(0.0, float((1.0 + tr1 / lam_a + tr2 / (lam_a * lam_a)).real) / 3.0)
                        w_ep = max(0.0, float((1.0 + tr1 / lam_ep + tr2 / (lam_ep * lam_ep)).real) / 3.0)
                        w_em = max(0.0, float((1.0 + tr1 / lam_em + tr2 / (lam_em * lam_em)).real) / 3.0)
                        w_e = min(1.0, w_ep + w_em)
                        row["c3_irrep_weights"] = {
                            "A": round(min(1.0, w_a), 6),
                            "E": round(w_e, 6),
                        }
                        if not c3_preserved:
                            c3_lbl = "mixed_C3_broken"
                        elif deg == 1:
                            c3_lbl = "A" if w_a > 0.9 else ("E(+)" if w_ep >= w_em else "E(-)")
                        else:
                            n_a = int(round(deg * w_a))
                            n_e = int(round(0.5 * deg * w_e))
                            if n_a + 2 * n_e == deg and (n_a > 0 or n_e > 0):
                                parts_c3 = []
                                if n_a > 0:
                                    parts_c3.append("A" if n_a == 1 else f"{n_a}A")
                                if n_e > 0:
                                    parts_c3.append("E" if n_e == 1 else f"{n_e}E")
                                c3_lbl = " + ".join(parts_c3)
                            else:
                                c3_lbl = "E" if w_e >= w_a else "A"
                        row["c3_irrep"] = c3_lbl

                    row["label"] = (
                        f"{best_term}({row['c3_irrep']})" if c3_preserved else best_term
                    )
                else:
                    mod4f = self.model
                    row["spin_S"] = float(mod4f.S)
                    row["total_J"] = float(mod4f.J)
                    row["label"] = f"J={mod4f.J:g}[{len(levels)}]"

                levels.append(row)
                start = idx
        return levels

    def susceptibility_tensor_vs_T(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        *,
        molecular_field_K: float | Sequence[float] | None = None,
    ) -> Dict[str, np.ndarray]:
        """
        Computes the exact zero-field linear magnetic susceptibility tensor `chi_{ab}(T)`
        [in `emu / mol`] using the smooth `C^infty` Kubo-Van Vleck divided-difference formula
        (exact across both Curie `E_n == E_m` and Van Vleck `E_n != E_m` transitions).

        If `molecular_field_K` (`theta_MF` in `[K]`, scalar or `(theta_x, theta_y, theta_z)`)
        is provided, applies the standard Weiss molecular-field renormalization
        `chi_MF^{-1} = chi_0^{-1} - lambda_MF`.
        """
        temps = np.asarray(temperatures_K, dtype=np.float64)
        if np.any(temps <= 0.0):
            raise ValueError("All temperatures_K must be strictly positive.")

        v = self.eigenvectors
        m_ops_eig = [
            v.conj().T @ self.model.Mx @ v,
            v.conj().T @ self.model.My @ v,
            v.conj().T @ self.model.Mz @ v,
        ]
        e_vals = self.energies_meV  # E_0 == 0
        # Symmetric non-positive exponent decomposition: K[n, m] = (exp(-beta * min(E_n, E_m)) / Z) * beta * expm1c(-beta * |E_m - E_n|)
        # Since -beta * min(E_n, E_m) <= 0 and -beta * |E_m - E_n| <= 0 always, overflow is impossible even at T -> 0!
        e_min_mat = np.minimum(e_vals[:, None], e_vals[None, :])
        abs_de_mat = np.abs(e_vals[None, :] - e_vals[:, None])

        # Precompute S_ab[n, m] = Re(<n|M_a|m><m|M_b|n>)
        s_ab = np.empty((3, 3, self.dim, self.dim), dtype=np.float64)
        for a in range(3):
            ma = m_ops_eig[a]
            for b in range(a, 3):
                mb = m_ops_eig[b]
                prod = np.real(ma * mb.T)
                s_ab[a, b] = prod
                s_ab[b, a] = prod

        chi_tensors = np.zeros((temps.size, 3, 3), dtype=np.float64)
        for t_idx, t_k in enumerate(temps):
            beta = 1.0 / (KB_MEV_PER_K * float(t_k))
            boltz = np.exp(-beta * e_vals)
            z_part = float(np.sum(boltz))
            weights = boltz / z_part
            p_min = np.exp(-beta * e_min_mat) / z_part
            kern = p_min * beta * _expm1c(-beta * abs_de_mat)
            # Zero-field expectation <M_a>_0 (zero whenever time-reversal holds)
            m0 = [float(np.sum(weights * np.real(np.diag(m_ops_eig[a])))) for a in range(3)]
            chi_ion = np.einsum("nm,abnm->ab", kern, s_ab) - beta * np.outer(m0, m0)
            chi_molar = CHI_ION_MEV_TO_EMU_PER_MOL * 0.5 * (chi_ion + chi_ion.T)
            chi_tensors[t_idx] = chi_molar

        if molecular_field_K is not None:
            # Consistent with previousCEF/jmultiplet.py: H_MF = jmean_K * k_B / (g * mu_B) <J>,
            # or general molar Weiss constant lambda_mol [mol/emu] where chi_MF = (chi_0^-1 - lambda)^-1.
            mf_arr = np.broadcast_to(
                np.asarray(molecular_field_K, dtype=np.float64), (3,)
            )
            # Convert Weiss temperature scale theta_K to molar coupling via high-T Curie scale if 4f,
            # or treat directly as lambda_mol [mol/emu] when passed? To keep units physical & universal:
            # For Curie-Weiss chi = C / (T - theta_CW) = 1 / (chi_0^-1 - theta_CW / C_eff),
            # estimate high-T Curie constant C_inf = lim_{T->inf} T * chi_aa(T):
            m2_trace = [
                float(np.real(np.trace(m_ops_eig[a] @ m_ops_eig[a]))) / float(self.dim)
                for a in range(3)
            ]
            if not isinstance(self.model, RareEarthJMultipletCEF):
                # The full d^n space reaches several eV: its trace is not the Curie constant of the ion below ~1000 K.
                # Take C = T chi_0(T) at room temperature.
                beta_ref = 1.0 / (KB_MEV_PER_K * 300.0)
                b_ref = np.exp(-beta_ref * e_vals)
                k_ref = np.exp(-beta_ref * e_min_mat) / float(np.sum(b_ref)) * _expm1c(-beta_ref * abs_de_mat)
                m2_trace = [float(np.sum(k_ref * s_ab[a, a])) for a in range(3)]
            lam_diag = np.array(
                [
                    (mf_arr[a] / (CHI_ION_MEV_TO_EMU_PER_MOL * m2_trace[a] / KB_MEV_PER_K))
                    if m2_trace[a] > 1e-12
                    else 0.0
                    for a in range(3)
                ],
                dtype=np.float64,
            )
            lam_mat = np.diag(lam_diag)
            for t_idx in range(temps.size):
                c0 = chi_tensors[t_idx]
                chi_tensors[t_idx] = np.linalg.solve(
                    np.eye(3) - c0 @ lam_mat, c0
                )

        chi_iso = np.trace(chi_tensors, axis1=1, axis2=2) / 3.0
        return {
            "temperatures_K": temps,
            "chi_tensor_emu_per_mol": chi_tensors,
            "chi_iso_emu_per_mol": chi_iso,
            "chi_xx_emu_per_mol": chi_tensors[:, 0, 0],
            "chi_yy_emu_per_mol": chi_tensors[:, 1, 1],
            "chi_zz_emu_per_mol": chi_tensors[:, 2, 2],
        }

    def magnetization_vs_field(
        self,
        fields_T: Sequence[float] | np.ndarray,
        temperature_K: float,
        *,
        direction: Sequence[float] = (0.0, 0.0, 1.0),
        direction_c3_deg: Tuple[float, float] | None = None,
    ) -> Dict[str, np.ndarray]:
        """
        Computes exact finite-field magnetization `M(B, T)` [in `mu_B / ion` and `emu / mol`]
        along unit vector `direction` (in cubic `(x, y, z)`) or `direction_c3_deg = (theta_deg, phi_deg)`
        measured from the trigonal `C_3` (`c || [111]`) axis at `temperature_K`.
        """
        t_k = float(temperature_K)
        if t_k <= 0.0:
            raise ValueError(f"temperature_K must be positive, got {t_k}")
        if direction_c3_deg is not None:
            d_vec = direction_c3_to_cubic(float(direction_c3_deg[0]), float(direction_c3_deg[1]), _c3_frame(self.spec.shell))
        else:
            d_vec = np.asarray(direction, dtype=np.float64)
        d_norm = float(np.linalg.norm(d_vec))
        if d_norm < 1e-15:
            raise ValueError("Magnetic-field direction vector must be non-zero.")
        u_hat = d_vec / d_norm

        b_arr = np.asarray(fields_T, dtype=np.float64)
        # Physical dipole operator along u_hat in units of mu_B: mu_u / mu_B = -(u . (L + g_s S))
        mu_u = -(
            u_hat[0] * self.model.Mx + u_hat[1] * self.model.My + u_hat[2] * self.model.Mz
        )
        beta = 1.0 / (KB_MEV_PER_K * t_k)
        m_par = np.zeros(b_arr.size, dtype=np.float64)
        m_vec = np.zeros((b_arr.size, 3), dtype=np.float64)
        mu_xyz = (-self.model.Mx, -self.model.My, -self.model.Mz)

        # Include any static magnetic field already present in self.spec
        b0_vec = np.zeros(3, dtype=np.float64)
        if self.spec.b_field_c3_spherical is not None:
            b0_vec = np.asarray(
                field_c3_to_cubic(
                    float(self.spec.b_field_c3_spherical[0]),
                    float(self.spec.b_field_c3_spherical[1]),
                    float(self.spec.b_field_c3_spherical[2]),
                    _c3_frame(self.spec.shell),
                ),
                dtype=np.float64,
            )
        elif self.spec.b_field_T is not None:
            b0_vec = np.asarray(self.spec.b_field_T, dtype=np.float64)
        h_base = self.model.H_ion_meV
        if float(np.linalg.norm(b0_vec)) > 0.0:
            h_base = h_base + float(MUB_MEV_PER_T) * (
                float(b0_vec[0]) * self.model.Mx
                + float(b0_vec[1]) * self.model.My
                + float(b0_vec[2]) * self.model.Mz
            )

        for idx, b_val in enumerate(b_arr):
            # H(B) = H_base - mu . B_extra = H_base - (MUB_MEV_PER_T * B_extra) * (mu_u / mu_B)
            h_tot = h_base - (MUB_MEV_PER_T * float(b_val)) * mu_u
            w, v = np.linalg.eigh(h_tot)
            w_shift = w - float(w[0])
            boltz = np.exp(-beta * w_shift)
            p = boltz / float(np.sum(boltz))
            # Diagonal expectations <n | mu_alpha | n>
            for a in range(3):
                diag_a = np.real(np.einsum("in,ij,jn->n", v.conj(), mu_xyz[a], v))
                m_vec[idx, a] = float(np.sum(p * diag_a))
            m_par[idx] = float(np.dot(m_vec[idx], u_hat))

        return {
            "fields_T": b_arr,
            "temperature_K": t_k,
            "direction_unit": u_hat,
            "moment_parallel_muB": m_par,
            "moment_vector_muB": m_vec,
            "moment_parallel_emu_per_mol": m_par * MU_B_PER_ION_TO_EMU_PER_MOL,
        }

    def thermodynamics_vs_T(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        *,
        b_field_T: Sequence[float] = (0.0, 0.0, 0.0),
        b_field_c3_spherical: Tuple[float, float, float] | None = None,
    ) -> Dict[str, np.ndarray]:
        """
        Computes exact statistical internal energy `U(T)`, variance specific heat
        `C_mag(T) = N_A Var(E) / (k_B T^2)` [in `J / (mol K)`], and magnetic entropy
        `S_mag(T) = R (ln Z + beta <E>)` [in `J / (mol K)`] without numerical differentiation.
        If `b_field_c3_spherical = (B_mag_T, theta_deg, phi_deg)` is passed, rotates the field
        from the `C_3 || [111]` frame into cubic `(Bx, By, Bz)`.
        """
        temps = np.asarray(temperatures_K, dtype=np.float64)
        if np.any(temps <= 0.0):
            raise ValueError("All temperatures_K must be strictly positive.")

        if b_field_c3_spherical is not None:
            bx, by, bz = field_c3_to_cubic(
                float(b_field_c3_spherical[0]),
                float(b_field_c3_spherical[1]),
                float(b_field_c3_spherical[2]),
                _c3_frame(self.spec.shell),
            )
        else:
            bx, by, bz = float(b_field_T[0]), float(b_field_T[1]), float(b_field_T[2])
        b0_vec = np.zeros(3, dtype=np.float64)
        if self.spec.b_field_c3_spherical is not None:
            b0_vec = np.asarray(
                field_c3_to_cubic(
                    float(self.spec.b_field_c3_spherical[0]),
                    float(self.spec.b_field_c3_spherical[1]),
                    float(self.spec.b_field_c3_spherical[2]),
                    _c3_frame(self.spec.shell),
                ),
                dtype=np.float64,
            )
        elif self.spec.b_field_T is not None:
            b0_vec = np.asarray(self.spec.b_field_T, dtype=np.float64)
        if abs(bx) + abs(by) + abs(bz) > 1e-15:
            bx_tot = float(b0_vec[0]) + bx
            by_tot = float(b0_vec[1]) + by
            bz_tot = float(b0_vec[2]) + bz
            h_tot = self.model.H_ion_meV + MUB_MEV_PER_T * (
                bx_tot * self.model.Mx + by_tot * self.model.My + bz_tot * self.model.Mz
            )
            e_vals = np.linalg.eigvalsh(h_tot)
            e_vals = e_vals - float(e_vals[0])
        else:
            e_vals = self.energies_meV

        u_mev = np.zeros(temps.size, dtype=np.float64)
        c_mol = np.zeros(temps.size, dtype=np.float64)
        s_mol = np.zeros(temps.size, dtype=np.float64)
        for idx, t_k in enumerate(temps):
            beta = 1.0 / (KB_MEV_PER_K * float(t_k))
            boltz = np.exp(-beta * e_vals)
            z_part = float(np.sum(boltz))
            p = boltz / z_part
            e_mean = float(np.sum(p * e_vals))
            # Center before squaring for machine precision at high & low T
            de = e_vals - e_mean
            var_e = float(np.sum(p * (de * de)))
            u_mev[idx] = e_mean
            c_mol[idx] = R_GAS_J_PER_MOL_K * (beta * beta * var_e)
            s_mol[idx] = R_GAS_J_PER_MOL_K * (math.log(z_part) + beta * e_mean)

        return {
            "temperatures_K": temps,
            "internal_energy_meV": u_mev,
            "specific_heat_J_per_mol_K": c_mol,
            "specific_heat_over_T_J_per_mol_K2": c_mol / temps,
            "entropy_J_per_mol_K": s_mol,
        }


def solve_single_ion(spec: SingleIonSpec | Mapping[str, Any]) -> SingleIonResult:
    """
    Executes Stage 1 (`single_ion`): builds and exactly diagonalizes either a `4f^n`
    `RareEarthJMultipletCEF` or a `3d/4d/5d` `TransitionMetalIonCEF` Hamiltonian.
    """
    sp = spec if isinstance(spec, SingleIonSpec) else SingleIonSpec.from_dict(spec)
    unit = sp.energy_unit
    sh_low = sp.shell.strip().lower()
    cf = sp.crystal_field or {}

    if sh_low in _RARE_EARTH_ALIASES:
        ignored_4f: List[str] = []
        if abs(float(sp.g_spin) - 2.0) > 1.0e-12:
            ignored_4f.append(f"g_spin={sp.g_spin}")
        if abs(float(sp.orbital_reduction_k) - 1.0) > 1.0e-12:
            ignored_4f.append(f"orbital_reduction_k={sp.orbital_reduction_k}")
        if abs(float(sp.soc)) > 1.0e-12:
            ignored_4f.append(f"soc={sp.soc}")
        if ignored_4f:
            import warnings as _warnings

            _warnings.warn(
                f"Rare-earth 4f J-multiplet solver ({sp.shell}) uses fixed Russell-Saunders Lande g_J and ignores "
                f"{', '.join(ignored_4f)}.",
                UserWarning,
                stacklevel=2,
            )
        stevens_mev: Dict[str, float] = {}
        for k, v in (cf.get("stevens", {}) or {}).items():
            stevens_mev[str(k)] = energy_to_mev(float(v), unit)
        for k, v in cf.items():
            ks = str(k).strip()
            if ks.startswith(("B2", "B4", "B6", "O2", "O4", "O6")) and ks not in ("B4", "B6"):
                stevens_mev[ks] = energy_to_mev(float(v), unit)
        unknown_4f = sorted(
            str(k)
            for k in cf
            if str(k) not in ("stevens", "B4", "B6", "cubic_B4", "cubic_B6", "W", "llw_W", "x", "llw_x")
            and not (str(k).startswith(("B2", "B4", "B6", "O2", "O4", "O6")))
        )
        if unknown_4f:
            raise ValueError(f"Unknown 4f crystal_field key(s): {unknown_4f}. Use 'stevens' {{'B20': ...}}, 'B4', 'B6', or 'W' and 'x'.")
        b4 = energy_to_mev(float(cf.get("B4", cf.get("cubic_B4", 0.0))), unit)
        b6 = energy_to_mev(float(cf.get("B6", cf.get("cubic_B6", 0.0))), unit)
        llw_w = (
            energy_to_mev(float(cf.get("W", cf.get("llw_W"))), unit)
            if ("W" in cf or "llw_W" in cf) and cf.get("W", cf.get("llw_W")) is not None
            else None
        )
        if llw_w is None and "llw_W" in cf and cf["llw_W"] is not None:
            llw_w = energy_to_mev(float(cf["llw_W"]), unit)
        llw_x = (
            float(cf.get("x", cf.get("llw_x")))
            if ("x" in cf or "llw_x" in cf) and cf.get("x", cf.get("llw_x")) is not None
            else None
        )
        model: RareEarthJMultipletCEF | TransitionMetalIonCEF = RareEarthJMultipletCEF(
            sp.shell,
            stevens_B_meV=stevens_mev,
            cubic_B4_meV=b4,
            cubic_B6_meV=b6,
            llw_W_meV=llw_w,
            llw_x=llw_x,
        )
        ion_kind = "4f_j_multiplet"
    else:
        # Transition-metal d / t2g shell: reject unknown crystal_field keys cleanly
        _KNOWN_D_CF_KEYS = {
            "ten_Dq",
            "10Dq",
            "Dq",
            "trigonal",
            "Delta_trig",
            "trigonal_v",
            "trigonal_v_prime",
            "Bkq_c3",
            "trigonal_Bkq",
            "tetragonal_t2g",
            "tetragonal_eg",
            "tetragonal",
            "orthorhombic",
            "orbital_energies",
            "matrix",
            "F2",
            "F4",
            "racah_B",
            "racah_C",
        }
        unknown_cf = sorted(set(cf.keys()) - _KNOWN_D_CF_KEYS)
        if unknown_cf:
            raise ValueError(
                f"Unknown d-shell crystal_field key(s): {unknown_cf}. "
                f"Allowed keys: {sorted(_KNOWN_D_CF_KEYS)}."
            )
        # Accept either 10Dq (`ten_Dq`, `10Dq`) or `Dq` (where 10Dq = 10 * Dq)
        if "ten_Dq" in cf or "10Dq" in cf:
            dq10 = energy_to_mev(float(cf.get("ten_Dq", cf.get("10Dq", 0.0))), unit)
        elif "Dq" in cf:
            dq10 = 10.0 * energy_to_mev(float(cf["Dq"]), unit)
        else:
            dq10 = 0.0
        trig = energy_to_mev(float(cf.get("trigonal", cf.get("Delta_trig", 0.0))), unit)
        trig_v_opt = (
            energy_to_mev(float(cf["trigonal_v"]), unit)
            if "trigonal_v" in cf and cf["trigonal_v"] is not None
            else None
        )
        trig_vp_opt = (
            energy_to_mev(float(cf["trigonal_v_prime"]), unit)
            if "trigonal_v_prime" in cf and cf["trigonal_v_prime"] is not None
            else None
        )
        raw_bkq_c3 = cf.get("Bkq_c3", cf.get("trigonal_Bkq"))
        bkq_c3_mev: Dict[Any, complex] | None = None
        if raw_bkq_c3 is not None:
            u_scale = energy_to_mev(1.0, unit)
            bkq_c3_mev = {k: complex(v) * u_scale for k, v in dict(raw_bkq_c3).items()}

        tet_t2g = energy_to_mev(
            float(cf.get("tetragonal_t2g", cf.get("tetragonal", 0.0))), unit
        )
        tet_eg = energy_to_mev(
            float(cf.get("tetragonal_eg", cf.get("tetragonal", 0.0))), unit
        )
        ortho = energy_to_mev(float(cf.get("orthorhombic", 0.0)), unit)
        orb_e = (
            [energy_to_mev(float(x), unit) for x in cf["orbital_energies"]]
            if "orbital_energies" in cf and cf["orbital_energies"] is not None
            else None
        )
        cef_mat = (
            np.asarray(cf["matrix"], dtype=np.complex128) * energy_to_mev(1.0, unit)
            if "matrix" in cf and cf["matrix"] is not None
            else None
        )
        f2_opt = (
            energy_to_mev(float(cf["F2"]), unit) if "F2" in cf and cf["F2"] is not None else None
        )
        f4_opt = (
            energy_to_mev(float(cf["F4"]), unit) if "F4" in cf and cf["F4"] is not None else None
        )
        racah_b_opt = (
            energy_to_mev(float(cf["racah_B"]), unit)
            if "racah_B" in cf and cf["racah_B"] is not None
            else None
        )
        racah_c_opt = (
            energy_to_mev(float(cf["racah_C"]), unit)
            if "racah_C" in cf and cf["racah_C"] is not None
            else None
        )
        model = TransitionMetalIonCEF(
            sp.shell,
            ten_Dq_meV=dq10,
            trigonal_meV=trig,
            trigonal_v_meV=trig_v_opt,
            trigonal_v_prime_meV=trig_vp_opt,
            c3_bkq_meV=bkq_c3_mev,
            tetragonal_t2g_meV=tet_t2g,
            tetragonal_eg_meV=tet_eg,
            orthorhombic_meV=ortho,
            orbital_energies_meV=orb_e,
            one_body_cef_matrix_meV=cef_mat,
            soc_meV=energy_to_mev(sp.soc, unit),
            U_meV=energy_to_mev(sp.U, unit),
            J_hund_meV=energy_to_mev(sp.J_hund, unit),
            slater_F2_meV=f2_opt,
            slater_F4_meV=f4_opt,
            racah_B_meV=racah_b_opt,
            racah_C_meV=racah_c_opt,
            g_spin=sp.g_spin,
            orbital_reduction_k=sp.orbital_reduction_k,
        )
        ion_kind = "tm_fock_space"

    h_total = np.asarray(model.H_ion_meV, dtype=np.complex128)
    b_vec_eff: np.ndarray | None = None
    if sp.b_field_c3_spherical is not None and sp.b_field_T is not None:
        b_mag, th_deg, ph_deg = (
            float(sp.b_field_c3_spherical[0]),
            float(sp.b_field_c3_spherical[1]),
            float(sp.b_field_c3_spherical[2]),
        )
        b_c3_vec = b_mag * direction_c3_to_cubic(th_deg, ph_deg, _c3_frame(sp.shell))
        b_cart_vec = np.asarray(sp.b_field_T, dtype=np.float64)
        if float(np.linalg.norm(b_c3_vec - b_cart_vec)) > 1.0e-12:
            raise ValueError(
                f"Conflicting magnetic fields specified in SingleIonSpec: "
                f"b_field_T={tuple(b_cart_vec.tolist())} vs b_field_c3_spherical "
                f"(cubic={tuple(b_c3_vec.tolist())}). Specify only one."
            )
        b_vec_eff = b_cart_vec
    elif sp.b_field_c3_spherical is not None:
        b_mag, th_deg, ph_deg = (
            float(sp.b_field_c3_spherical[0]),
            float(sp.b_field_c3_spherical[1]),
            float(sp.b_field_c3_spherical[2]),
        )
        b_vec_eff = b_mag * direction_c3_to_cubic(th_deg, ph_deg, _c3_frame(sp.shell))
    elif sp.b_field_T is not None:
        b_vec_eff = np.asarray(sp.b_field_T, dtype=np.float64)
    if b_vec_eff is not None and float(np.linalg.norm(b_vec_eff)) > 0.0:
        h_total = h_total + float(MUB_MEV_PER_T) * (
            float(b_vec_eff[0]) * model.Mx
            + float(b_vec_eff[1]) * model.My
            + float(b_vec_eff[2]) * model.Mz
        )
    mean_diag = float(np.real(np.trace(h_total))) / float(model.dim)
    h_centered = h_total - mean_diag * np.eye(model.dim, dtype=np.complex128)
    w_c, v = np.linalg.eigh(h_centered)
    e0 = float(w_c[0]) + mean_diag
    e_rel = np.asarray(w_c - float(w_c[0]), dtype=np.float64)
    return SingleIonResult(
        spec=sp,
        ion_kind=ion_kind,
        model=model,
        energies_meV=e_rel,
        ground_energy_raw_meV=e0,
        eigenvectors=v,
    )


# ============================================================================
# 6. Stage 2 (`project`): Gauge-Fixed Pseudospin Projection, g, ZFS & Van Vleck
# ============================================================================


def _gauge_fix_kramers_doublet(
    v_raw: np.ndarray,
    u_tr: np.ndarray,
    m_ops: Tuple[np.ndarray, np.ndarray, np.ndarray],
    fallback_j_ops: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """
    Canonically gauge-fixes a 2-dimensional Kramers doublet `v_raw` (`D x 2`):
      1. Pairs `|1> = Theta |0> = U_Theta |0>^*` (guaranteed orthogonal because `Theta^2 = -1`
         for half-integer total electron spin / Kramers doublets).
      2. Aligns pseudospin axes `(S^x, S^y, S^z)` with laboratory/cubic `(x, y, z)` via
         `SO(3)` polar decomposition of `G^(0)_{ab} = 2 Re Tr(V^dag M_a V S_b)`, making
         the resulting `g`-tensor symmetric while preserving cubic axis orientation.
    """
    psi0 = v_raw[:, 0].copy()
    psi0 /= max(float(np.linalg.norm(psi0)), 1e-15)
    psi1 = u_tr @ psi0.conj()
    # Verify Kramers orthogonality (<psi0 | Theta psi0> == 0 for Kramers ions); fallback to QR if non-Kramers doublet
    ov = complex(np.vdot(psi0, psi1))
    if abs(ov) < 1.0e-7:
        # A field splits the doublet, and Theta |0> then leaves the span of the two states: keep only its part inside
        psi1 = v_raw @ (v_raw.conj().T @ psi1)
        psi1 = psi1 - complex(np.vdot(psi0, psi1)) * psi0
        psi1 /= max(float(np.linalg.norm(psi1)), 1e-15)
        v_pair = np.column_stack([psi0, psi1])
    else:
        v_pair, _ = np.linalg.qr(v_raw)

    s_half = spin_matrices(0.5)
    s_list = (s_half["Sx"], s_half["Sy"], s_half["Sz"])

    def _extract_g0(v_cur: np.ndarray, ops3: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        g_mat = np.zeros((3, 3), dtype=np.float64)
        for a in range(3):
            m_sub = v_cur.conj().T @ ops3[a] @ v_cur
            for b in range(3):
                g_mat[a, b] = float(2.0 * np.real(np.trace(m_sub @ s_list[b])))
        return g_mat

    g0 = _extract_g0(v_pair, m_ops)
    det_g0 = float(np.linalg.det(g0))
    # If magnetic moment is rank-deficient (e.g. pure Ising g_perp == 0), use fallback J = L + S for axis orientation
    ref_g = g0 if abs(det_g0) > 1.0e-8 else _extract_g0(v_pair, fallback_j_ops)
    det_ref = float(np.linalg.det(ref_g))
    chirality = -1.0 if det_ref < -1.0e-10 else 1.0

    u_svd, _, vt_svd = np.linalg.svd(chirality * ref_g)
    # Enforce proper rotation R in SO(3) (det R == +1)
    if np.linalg.det(u_svd @ vt_svd) < 0.0:
        u_svd = u_svd.copy()
        u_svd[:, 2] *= -1.0
    r_so3 = u_svd @ vt_svd  # chirality * ref_g = P_sym @ r_so3 => ref_g @ r_so3.T = chirality * P_sym (symmetric!)
    w_su2 = _so3_to_su2(r_so3.T)
    return v_pair @ w_su2


def _gauge_fix_general_spin_multiplet(
    v_raw: np.ndarray,
    s_eff: float,
    m_ops: Tuple[np.ndarray, np.ndarray, np.ndarray],
    j_ops: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """
    Canonically gauge-fixes a `(2 S_eff + 1)`-dimensional multiplet (`S_eff >= 1` or `S_eff = 0`)
    to the standard Condon-Shortley `|S_eff, m>` basis (`m = +S_eff .. -S_eff`) along cubic `(x, y, z)`:
      1. Uses `J_z = L_z + S_z` (or `M_z` when stronger) inside `v_raw` to order `m = +S_eff .. -S_eff`.
      2. Fixes relative `U(1)` column phases via `<m - 1 | J_- | m> > 0` (Condon-Shortley),
         choosing the sign of `(J_x, J_y, J_z)` matching positive alignment with `j_ops`.
    """
    d_eff = v_raw.shape[1]
    if d_eff == 1:
        v0 = v_raw[:, :1].copy()
        idx_max = int(np.argmax(np.abs(v0[:, 0])))
        if abs(v0[idx_max, 0]) > 1e-15:
            v0 *= np.conj(v0[idx_max, 0]) / abs(v0[idx_max, 0])
        return v0

    # Choose alignment generator set (prefer J = L + S whose eigenvalues are closest to m = +S.. -S)
    jx_sub = v_raw.conj().T @ j_ops[0] @ v_raw
    jy_sub = v_raw.conj().T @ j_ops[1] @ v_raw
    jz_sub = v_raw.conj().T @ j_ops[2] @ v_raw
    if float(np.linalg.norm(jz_sub)) < 1.0e-8:
        jx_sub = v_raw.conj().T @ m_ops[0] @ v_raw
        jy_sub = v_raw.conj().T @ m_ops[1] @ v_raw
        jz_sub = v_raw.conj().T @ m_ops[2] @ v_raw

    jz_sub = 0.5 * (jz_sub + jz_sub.conj().T)
    evals, evecs = np.linalg.eigh(jz_sub)
    # Sort descending so index 0 -> m = +S_eff, ..., index d_eff - 1 -> m = -S_eff
    order = np.argsort(evals)[::-1]
    u_sub = evecs[:, order].copy()

    jm_sub = jx_sub - 1j * jy_sub
    jm_rot = u_sub.conj().T @ jm_sub @ u_sub
    for k in range(d_eff - 1):
        elem = complex(jm_rot[k + 1, k])
        if abs(elem) > 1.0e-10:
            phase = elem / abs(elem)
            # Since row (k+1) of u_sub.conj().T conjugates u_sub[:, k+1], multiplying u_sub[:, k+1]
            # by +phase multiplies jm_rot[k+1, k] by conj(phase), making it real and positive.
            u_sub[:, k + 1] *= phase
            jm_rot = u_sub.conj().T @ jm_sub @ u_sub

    v_fixed = v_raw @ u_sub
    # Deterministic global U(1) phase on highest-weight state |+S_eff>
    idx_top = int(np.argmax(np.abs(v_fixed[:, 0])))
    if abs(v_fixed[idx_top, 0]) > 1.0e-15:
        v_fixed *= np.conj(v_fixed[idx_top, 0]) / abs(v_fixed[idx_top, 0])
    return v_fixed


def _extract_zfs_tensor(h_eff_meV: np.ndarray, s_eff: float) -> Tuple[np.ndarray, float, float]:
    """
    Projects the traceless part of `h_eff_meV` onto the quadratic spin Hamiltonian
    `H_ZFS = sum_{a,b} D_{ab} S_a S_b` (`Tr(D) = 0`), returning `(D_tensor_3x3, D_axial, E_rhombic)`.
    """
    d_eff = int(round(2.0 * s_eff + 1.0))
    if d_eff < 3:
        return np.zeros((3, 3), dtype=np.float64), 0.0, 0.0

    sm = spin_matrices(s_eff)
    s_list = (sm["Sx"], sm["Sy"], sm["Sz"])
    eye = np.eye(d_eff, dtype=np.complex128)
    ss1 = float(s_eff * (s_eff + 1.0))
    h_trless = h_eff_meV - (np.trace(h_eff_meV) / float(d_eff)) * eye

    # Orthonormalize the 5 independent traceless symmetric rank-2 spin tensors Q_{ab}:
    # Q_{ab} = 1/2 (S_a S_b + S_b S_a) - (S(S+1)/3) delta_{ab} I
    # Under Hilbert-Schmidt inner product: Tr(Q_{ab} Q_{cd}) for S >= 1 has uniform Casimir norm!
    # Specifically, for x != y: Tr(Q_{xy}^2) = S(S+1)(2S+1)(2S-1)(2S+3) / 60.
    norm_xy = ss1 * (2.0 * s_eff + 1.0) * (2.0 * s_eff - 1.0) * (2.0 * s_eff + 3.0) / 60.0
    if norm_xy <= 1.0e-15:
        return np.zeros((3, 3), dtype=np.float64), 0.0, 0.0

    d_mat = np.zeros((3, 3), dtype=np.float64)
    # Off-diagonal components: H_ZFS contains D_{ab} (S_a S_b + S_b S_a) = 2 D_{ab} Q_{ab} for a < b
    for a in range(3):
        for b in range(a + 1, 3):
            q_ab = 0.5 * (s_list[a] @ s_list[b] + s_list[b] @ s_list[a])
            d_ab = float(np.real(np.trace(h_trless @ q_ab))) / (2.0 * norm_xy)
            d_mat[a, b] = d_ab
            d_mat[b, a] = d_ab

    # Diagonal traceless components:
    # O_ax = S_z^2 - S(S+1)/3 I (Tr(O_ax^2) = (4/3) * norm_xy), O_rh = S_x^2 - S_y^2 (Tr(O_rh^2) = 4 * norm_xy)
    o_ax = s_list[2] @ s_list[2] - (ss1 / 3.0) * eye
    o_rh = s_list[0] @ s_list[0] - s_list[1] @ s_list[1]
    d_axial_cubic_z = float(np.real(np.trace(h_trless @ o_ax))) / float(
        np.real(np.trace(o_ax @ o_ax))
    )
    e_rhombic_cubic = float(np.real(np.trace(h_trless @ o_rh))) / float(
        np.real(np.trace(o_rh @ o_rh))
    )
    d_mat[2, 2] = (2.0 / 3.0) * d_axial_cubic_z
    d_mat[0, 0] = -(1.0 / 3.0) * d_axial_cubic_z + e_rhombic_cubic
    d_mat[1, 1] = -(1.0 / 3.0) * d_axial_cubic_z - e_rhombic_cubic

    # Principal-axis ZFS parameters (standard EPR convention: |D_3| >= max(|D_1|, |D_2|), |E/D| <= 1/3)
    eig_d = np.linalg.eigvalsh(d_mat)
    # Sort eigenvalues by absolute magnitude so principal axis 3 has largest |D_i|
    order_abs = np.argsort(np.abs(eig_d))
    d1, d2, d3 = float(eig_d[order_abs[0]]), float(eig_d[order_abs[1]]), float(eig_d[order_abs[2]])
    # Enforce |E| <= |D|/3 by ordering d1, d2 so |d1 - d2| is smaller: (d1 + d2 = -d3 => |d1 - d2| is fixed!)
    # Wait: since d1 + d2 + d3 = 0 and |d3| >= |d1|, |d2|, we automatically have |d1 - d2| <= |d3| => |E/D| <= 1/3!
    d_scalar = 1.5 * d3
    e_scalar = 0.5 * abs(d1 - d2) if d_scalar >= 0.0 else -0.5 * abs(d1 - d2)
    # If already diagonal along cubic z with E == 0, preserve cubic-z sign of D directly
    if float(np.linalg.norm(d_mat - np.diag(np.diag(d_mat)))) < 1.0e-10 and abs(e_rhombic_cubic) < 1.0e-10:
        d_scalar = d_axial_cubic_z
        e_scalar = 0.0
    return d_mat, float(d_scalar), float(e_scalar)


@dataclass
class ProjectedMultipletResult:
    """
    Output of Stage 2 (`project`): gauge-fixed effective pseudospin space, `OperatorDictionary`,
    `ProjectionCertificate`, and (for even-dimension Kramers subspaces such as Ruby `^2E`)
    resolved per-Kramers-doublet effective `g`-tensors (`g_c3_parallel`, `g_c3_perp`).
    """

    ion_result: SingleIonResult
    operator_dictionary: OperatorDictionary
    certificate: ProjectionCertificate
    kramers_doublets: Tuple[Dict[str, Any], ...] = ()

    @property
    def effective_spin(self) -> float:
        return self.operator_dictionary.effective_spin

    @property
    def g_tensor(self) -> np.ndarray:
        return self.operator_dictionary.g_tensor

    @property
    def g_tensor_signed(self) -> np.ndarray:
        return self.operator_dictionary.g_tensor_signed

    def effective_susceptibility_vs_T(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        *,
        include_van_vleck: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Evaluates `chi_{ab}(T)` [in `emu / mol`] of the projected low-energy effective Hamiltonian
        `H_eff` + projected magnetic moment `mu_eff`, optionally adding back the discarded-multiplet
        second-order Van Vleck tensor `chi_VV`.
        """
        temps = np.asarray(temperatures_K, dtype=np.float64)
        od = self.operator_dictionary
        h_eff = od.effective_operators["H_eff_meV"]
        w, u = np.linalg.eigh(h_eff)
        e_vals = np.asarray(w - float(w[0]), dtype=np.float64)
        d_eff = e_vals.size
        m_ops_eig = [
            u.conj().T @ od.effective_operators["Mx"] @ u,
            u.conj().T @ od.effective_operators["My"] @ u,
            u.conj().T @ od.effective_operators["Mz"] @ u,
        ]
        e_min_mat = np.minimum(e_vals[:, None], e_vals[None, :])
        abs_de_mat = np.abs(e_vals[None, :] - e_vals[:, None])
        s_ab = np.empty((3, 3, d_eff, d_eff), dtype=np.float64)
        for a in range(3):
            for b in range(a, 3):
                prod = np.real(m_ops_eig[a] * m_ops_eig[b].T)
                s_ab[a, b] = prod
                s_ab[b, a] = prod

        chi_tensors = np.zeros((temps.size, 3, 3), dtype=np.float64)
        vv_add = od.van_vleck_chi_emu_per_mol if include_van_vleck else np.zeros((3, 3))
        for idx, t_k in enumerate(temps):
            beta = 1.0 / (KB_MEV_PER_K * float(t_k))
            boltz = np.exp(-beta * e_vals)
            z_part = float(np.sum(boltz))
            p = boltz / z_part
            p_min = np.exp(-beta * e_min_mat) / z_part
            kern = p_min * beta * _expm1c(-beta * abs_de_mat)
            m0 = [float(np.sum(p * np.real(np.diag(m_ops_eig[a])))) for a in range(3)]
            chi_ion = np.einsum("nm,abnm->ab", kern, s_ab) - beta * np.outer(m0, m0)
            if include_van_vleck and od.van_vleck_ion_by_state is not None:
                vv_add = CHI_ION_MEV_TO_EMU_PER_MOL * np.einsum("n,nab->ab", p, od.van_vleck_ion_by_state)
            chi_tensors[idx] = (
                CHI_ION_MEV_TO_EMU_PER_MOL * 0.5 * (chi_ion + chi_ion.T) + vv_add
            )

        return {
            "temperatures_K": temps,
            "chi_tensor_emu_per_mol": chi_tensors,
            "chi_iso_emu_per_mol": np.trace(chi_tensors, axis1=1, axis2=2) / 3.0,
        }

    def to_summary_dict(self) -> Dict[str, Any]:
        out = {
            "stage": "project",
            "shell": self.ion_result.spec.shell,
            "ion_kind": self.ion_result.ion_kind,
            "certificate": self.certificate.to_dict(),
            "operators": self.operator_dictionary.to_summary_dict(),
        }
        if self.kramers_doublets:
            out["kramers_doublets"] = [
                {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kd.items() if k != "isometry"}
                for kd in self.kramers_doublets
            ]
        return out


_CUBIC_IRREP_DIM: Dict[str, int] = {"A1": 1, "A2": 1, "E": 2, "T1": 3, "T2": 3}


def _expected_cubic_term_dimension(term_label: str) -> int | None:
    """Returns `(2S + 1) * dim(Gamma)` for a cubic term symbol like `'2E'`, `'4A2'`, `'4T2'`."""
    s = str(term_label).strip()
    if len(s) >= 2 and s[0].isdigit():
        mult = int(s[0])
        irrep = s[1:]
        if irrep in _CUBIC_IRREP_DIM:
            return mult * _CUBIC_IRREP_DIM[irrep]
    return None


def _resolve_subspace_indices(
    ion_result: SingleIonResult,
    keep: Any,
    *,
    degeneracy_tol_meV: float = 1.0e-4,
) -> List[int]:
    """
    Resolves `keep` (legacy `str`/`int`, sequence of indices, or `F4` mapping `{"label": ...}`,
    `{"window": [lo, hi], "unit": ...}`, `{"levels": [...]}`) into sorted unique 0-based eigenstate
    indices `[i_0, ..., i_{d-1}]`.
    """
    if isinstance(keep, (int, np.integer)):
        d_eff = int(keep)
        if d_eff < 1 or d_eff > ion_result.dim:
            raise ProjectionRefusalError(
                f"Requested target dimension d_eff = {d_eff} invalid for single-ion Hilbert space dim = {ion_result.dim}."
            )
        return list(range(d_eff))

    if isinstance(keep, str):
        k_str = keep.strip().lower()
        if k_str in ("lowest_kramers_doublet", "kramers_doublet", "doublet"):
            d_eff = 2
        elif k_str in ("lowest_triplet", "triplet", "spin1"):
            d_eff = 3
        elif k_str in ("lowest_singlet", "singlet"):
            d_eff = 1
        elif k_str in ("lowest_multiplet", "auto"):
            d_eff = ion_result.ground_degeneracy(tol_meV=degeneracy_tol_meV)
        else:
            # Allow shorthand label string if it matches a cubic term / irrep label like "2E" or "4A2"
            return _resolve_subspace_indices(ion_result, {"label": keep}, degeneracy_tol_meV=degeneracy_tol_meV)
        if d_eff < 1 or d_eff > ion_result.dim:
            raise ProjectionRefusalError(
                f"Requested target dimension d_eff = {d_eff} invalid for single-ion Hilbert space dim = {ion_result.dim}."
            )
        return list(range(d_eff))

    if isinstance(keep, Sequence) and not isinstance(keep, (str, bytes)):
        idxs = sorted({int(i) for i in keep})
        if not idxs or idxs[0] < 0 or idxs[-1] >= ion_result.dim:
            raise ProjectionRefusalError(
                f"Level indices {list(keep)!r} out of range for single-ion Hilbert space dim = {ion_result.dim}."
            )
        return idxs

    if isinstance(keep, Mapping):
        if "levels" in keep and keep["levels"] is not None:
            return _resolve_subspace_indices(ion_result, list(keep["levels"]), degeneracy_tol_meV=degeneracy_tol_meV)

        if "window" in keep and keep["window"] is not None:
            win = list(keep["window"])
            if len(win) != 2:
                raise ValueError(f"keep['window'] must be a [low, high] pair, got {win!r}.")
            u_win = str(keep.get("unit", ion_result.spec.energy_unit))
            lo_mev = energy_to_mev(float(win[0]), u_win)
            hi_mev = energy_to_mev(float(win[1]), u_win)
            if lo_mev > hi_mev:
                lo_mev, hi_mev = hi_mev, lo_mev
            idxs = [
                i
                for i, ev in enumerate(ion_result.energies_meV)
                if (lo_mev - 1.0e-9) <= float(ev) <= (hi_mev + 1.0e-9)
            ]
            if not idxs:
                raise ProjectionRefusalError(
                    f"No eigenstates found inside energy window [{win[0]}, {win[1]}] {u_win}."
                )
            return idxs

        if "label" in keep and keep["label"] is not None:
            lbl_raw = str(keep["label"]).strip()
            lbl_low = lbl_raw.lower()
            occurrence = int(keep.get("occurrence", 0))
            if lbl_low == "r1":
                lbl_raw, lbl_low = "2E(Ebar)", "2e(ebar)"
            elif lbl_low == "r2":
                lbl_raw, lbl_low = "2E(2Abar)", "2e(2abar)"

            lt = ion_result.level_table(tol_meV=max(1.0e-5, float(degeneracy_tol_meV)))
            # Case A: Exact full label match (e.g. "2E(Ebar)", "2E(2Abar)", "4A2(Ebar)")
            exact_rows = [r for r in lt if str(r.get("label", "")).lower() == lbl_low]
            if exact_rows:
                if occurrence >= len(exact_rows):
                    raise ProjectionRefusalError(
                        f"Requested occurrence={occurrence} of label {lbl_raw!r}, but only {len(exact_rows)} found."
                    )
                return list(exact_rows[occurrence]["state_indices"])

            # Case B: Cubic parent term match (e.g. "2E", "4A2", "4T2", "2T1") -> group into full spin-orbital term
            parent_rows = [r for r in lt if str(r.get("cubic_parent", "")).lower() == lbl_low]
            if parent_rows:
                target_dim = _expected_cubic_term_dimension(parent_rows[0]["cubic_parent"])
                if target_dim is not None:
                    groups: List[List[int]] = []
                    cur_grp: List[int] = []
                    for pr in parent_rows:
                        cur_grp.extend(pr["state_indices"])
                        if len(cur_grp) >= target_dim:
                            groups.append(sorted(cur_grp[:target_dim]))
                            cur_grp = []
                    if cur_grp:
                        groups.append(sorted(cur_grp))
                    if occurrence >= len(groups):
                        raise ProjectionRefusalError(
                            f"Requested occurrence={occurrence} of cubic term {lbl_raw!r}, only {len(groups)} found."
                        )
                    return groups[occurrence]
                return sorted(idx for pr in parent_rows for idx in pr["state_indices"])

            raise ProjectionRefusalError(
                f"Label {lbl_raw!r} did not match any multiplet in SingleIonResult.level_table(); "
                f"available labels: {[r.get('label') for r in lt[:10]]}."
            )

    raise ValueError(
        f"Unsupported keep specification {keep!r}; expected 'lowest_kramers_doublet', integer d_eff, "
        "{'label': ...}, {'window': [lo, hi], 'unit': ...}, or {'levels': [...]}."
    )


def _extract_kramers_subdoublets(
    ion_result: SingleIonResult,
    idx_keep: Sequence[int],
    *,
    degeneracy_tol_meV: float = 1.0e-4,
) -> Tuple[Dict[str, Any], ...]:
    """
    When `idx_keep` spans one or more Kramers doublets (odd-electron `d^n` or half-integer-`J` `4f`),
    extracts each 2-state Kramers doublet's gauge-fixed `3 x 3` `g`-tensor plus axial `C_3 || [111]`
    `g_c3_parallel` (`g_||`) and `g_c3_perp` (`g_perp`) values (`F4`).
    """
    mod = ion_result.model
    is_kr = (
        (mod.n_elec % 2 == 1)
        if isinstance(mod, TransitionMetalIonCEF)
        else (int(round(2.0 * mod.J)) % 2 == 1)
    )
    if not is_kr or len(idx_keep) < 2 or (len(idx_keep) % 2 != 0):
        return ()

    e_vals = ion_result.energies_meV
    pairs: List[Tuple[int, int]] = []
    for k in range(0, len(idx_keep), 2):
        ia, ib = int(idx_keep[k]), int(idx_keep[k + 1])
        if abs(float(e_vals[ib] - e_vals[ia])) > max(1.0e-3, 5.0 * float(degeneracy_tol_meV)):
            return ()
        pairs.append((ia, ib))

    lt = ion_result.level_table(tol_meV=max(1.0e-5, float(degeneracy_tol_meV)))
    idx_to_row: Dict[int, Dict[str, Any]] = {}
    for r in lt:
        for si in r.get("state_indices", ()):
            idx_to_row[int(si)] = r

    m_ops = (mod.Mx, mod.My, mod.Mz)
    j_ops = (mod.Lx + mod.Sx, mod.Ly + mod.Sy, mod.Lz + mod.Sz)
    sm_half = spin_matrices(0.5)
    s_half_list = (sm_half["Sx"], sm_half["Sy"], sm_half["Sz"])
    r_c3 = _c3_frame(ion_result.spec.shell)  # columns: X_C3, Y_C3, Z_C3 || [111]
    z_c3 = r_c3[:, 2]

    out_kds: List[Dict[str, Any]] = []
    for ia, ib in pairs:
        v_pair_raw = ion_result.eigenvectors[:, [ia, ib]]
        v_kd = _gauge_fix_kramers_doublet(v_pair_raw, mod.u_time_reversal, m_ops, j_ops)
        m_kd = [v_kd.conj().T @ m_ops[a] @ v_kd for a in range(3)]
        g_sig = np.zeros((3, 3), dtype=np.float64)
        for a in range(3):
            for b in range(3):
                # Tr(S_b^2) = (1/2)*(3/2)*2 / 3 = 0.5 for S = 1/2
                g_sig[a, b] = 2.0 * float(np.real(np.trace(m_kd[a] @ s_half_list[b])))
        det_k = float(np.linalg.det(g_sig))
        sgn_k = -1 if det_k < -1.0e-10 else (1 if det_k > 1.0e-10 else (-1 if np.trace(g_sig) < 0 else 1))
        g_pos_k = (-1.0 if sgn_k < 0 else 1.0) * g_sig

        # Exact SU(2)-gauge-invariant Zeeman metric G = g_sig @ g_sig^T in C_3 || [111] frame
        gg_cubic = 0.5 * (g_sig @ g_sig.T + (g_sig @ g_sig.T).T)
        gg_c3 = r_c3.T @ gg_cubic @ r_c3
        g_par = math.sqrt(max(0.0, float(gg_c3[2, 2])))
        g_perp = math.sqrt(max(0.0, 0.5 * float(gg_c3[0, 0] + gg_c3[1, 1])))
        pvals = tuple(float(math.sqrt(max(0.0, x))) for x in np.linalg.eigvalsh(gg_cubic))

        # Also evaluate signed g_parallel along Z_{C_3} || [111] on the J_{C_3, z} >= 0 eigenstate
        mz_c3_sub = z_c3[0] * m_kd[0] + z_c3[1] * m_kd[1] + z_c3[2] * m_kd[2]
        jz_c3_op = z_c3[0] * j_ops[0] + z_c3[1] * j_ops[1] + z_c3[2] * j_ops[2]
        jz_sub = v_kd.conj().T @ jz_c3_op @ v_kd
        wj, uj = np.linalg.eigh(0.5 * (jz_sub + jz_sub.conj().T))
        ket_plus = uj[:, int(np.argmax(wj))]
        g_par_signed = 2.0 * float(np.real(ket_plus.conj().T @ mz_c3_sub @ ket_plus))

        row_meta = idx_to_row.get(ia, {})
        e_mev = 0.5 * float(e_vals[ia] + e_vals[ib])
        out_kds.append(
            {
                "state_indices": (ia, ib),
                "label": str(row_meta.get("label", f"KD[{ia},{ib}]")),
                "cubic_parent": str(row_meta.get("cubic_parent", "")),
                "c3_irrep": str(row_meta.get("c3_irrep", "")),
                "energy_meV": e_mev,
                "energy_cm_inv": e_mev * MEV_TO_INV_CM,
                "energy_K": e_mev * MEV_TO_K,
                "g_c3_parallel": g_par,
                "g_c3_parallel_signed": g_par_signed,
                "g_c3_perp": g_perp,
                "g_principal_values": pvals,
                "g_tensor": g_pos_k,
                "g_tensor_signed": g_sig,
                "isometry": v_kd,
            }
        )
    return tuple(out_kds)


def project_low_energy_multiplet(
    ion_result: SingleIonResult,
    *,
    keep: Any = "lowest_kramers_doublet",
    degeneracy_tol_meV: float = 1.0e-4,
    min_gap_meV: float = 1.0e-4,
    max_spread_to_gap_ratio: float = 0.25,
    strict: bool = True,
) -> ProjectedMultipletResult:
    """
    Executes Stage 2 (`project`): selects an isolated `d_eff`-dimensional multiplet (either ground
    or excited, `F4`) of `ion_result`, enforces **two-sided** multiplet-isolation guardrails (both
    below and above the selected window), applies canonical gauge fixing, constructs the
    `OperatorDictionary` (`g`-tensor, `D_ZFS`, `chi_VV`) and `ProjectionCertificate`, and resolves
    individual Kramers sub-doublet `(g_||, g_perp)` tensors when projecting split Kramers manifolds
    such as Ruby `^2E` (`Ebar` + `2Abar`).

    Supported `keep` specifications:
      - `"lowest_kramers_doublet"` / `"doublet"` / `2`: ground `d_eff = 2` (`S_eff = 1/2`)
      - `"lowest_triplet"` / `"triplet"` / `3`: ground `d_eff = 3` (`S_eff = 1`)
      - `"lowest_singlet"` / `"singlet"` / `1`: ground `d_eff = 1` (`S_eff = 0`)
      - `"lowest_multiplet"` / `"auto"`: automatically detects ground degeneracy
      - integer `d_eff >= 1`: ground `0 .. d_eff - 1`
      - `{"label": "2E"}` / `{"label": "2E(Ebar)"}` / `"2E"`: symmetry-label selection (`F3`/`F4`)
      - `{"window": [14000, 14600], "unit": "cm-1"}`: energy-window selection (`F4`)
      - `{"levels": [4, 5, 6, 7]}` or `[4, 5, 6, 7]`: explicit 0-based eigenstate index selection (`F4`).
    """
    idx_keep = _resolve_subspace_indices(ion_result, keep, degeneracy_tol_meV=degeneracy_tol_meV)
    d_eff = len(idx_keep)
    s_eff = 0.5 * float(d_eff - 1)
    e_vals = ion_result.energies_meV
    e_sel = e_vals[idx_keep]
    e_min_sel = float(np.min(e_sel))
    e_max_sel = float(np.max(e_sel))
    spread = float(e_max_sel - e_min_sel)

    keep_set = set(idx_keep)
    below_gaps = [e_min_sel - float(e_vals[i]) for i in range(ion_result.dim) if i not in keep_set and i < idx_keep[0]]
    above_gaps = [float(e_vals[i]) - e_max_sel for i in range(ion_result.dim) if i not in keep_set and i > idx_keep[-1]]
    internal_unkept = [i for i in range(idx_keep[0], idx_keep[-1] + 1) if i not in keep_set]

    gap_below = min(below_gaps) if below_gaps else float("inf")
    gap_above = min(above_gaps) if above_gaps else float("inf")
    if internal_unkept:
        # Non-contiguous index slice skipped an intermediate state inside [e_min_sel, e_max_sel]!
        min_int = min(min(abs(float(e_vals[i] - ev)) for ev in e_sel) for i in internal_unkept)
        gap_below = min(gap_below, min_int)
        gap_above = min(gap_above, min_int)

    ratio_below = 0.0 if math.isinf(gap_below) else (spread / max(gap_below, 1.0e-15))
    ratio_above = 0.0 if math.isinf(gap_above) else (spread / max(gap_above, 1.0e-15))
    gap = min(gap_below, gap_above)
    ratio = max(ratio_below, ratio_above)

    warnings: List[str] = []
    passed = True
    if not math.isinf(gap_below) and gap_below < float(min_gap_meV):
        passed = False
        msg = (
            f"Lower subspace boundary breaks an almost-degenerate multiplet: gap_below = "
            f"{gap_below:.3e} meV < min_gap_meV ({min_gap_meV:.3e} meV)."
        )
        warnings.append(msg)
        if strict:
            raise ProjectionRefusalError(msg)

    if not math.isinf(gap_above) and gap_above < float(min_gap_meV):
        passed = False
        msg = (
            f"Upper subspace boundary breaks an almost-degenerate multiplet: gap_above = "
            f"{gap_above:.3e} meV < min_gap_meV ({min_gap_meV:.3e} meV)."
        )
        warnings.append(msg)
        if strict:
            raise ProjectionRefusalError(msg)

    if not math.isinf(gap_below) and ratio_below > float(max_spread_to_gap_ratio):
        passed = False
        msg = (
            f"Internal multiplet splitting ({spread:.4f} meV) exceeds {max_spread_to_gap_ratio:.0%} "
            f"of lower excitation gap ({gap_below:.4f} meV); perturbative separation below is poorly controlled."
        )
        warnings.append(msg)
        if strict:
            raise ProjectionRefusalError(msg)

    if not math.isinf(gap_above) and ratio_above > float(max_spread_to_gap_ratio):
        passed = False
        msg = (
            f"Internal multiplet splitting ({spread:.4f} meV) exceeds {max_spread_to_gap_ratio:.0%} "
            f"of upper excitation gap ({gap_above:.4f} meV); perturbative separation above is poorly controlled."
        )
        warnings.append(msg)
        if strict:
            raise ProjectionRefusalError(msg)

    # Canonical gauge fixing of V (D x d_eff)
    v_raw = ion_result.eigenvectors[:, idx_keep]
    mod = ion_result.model
    m_ops = (mod.Mx, mod.My, mod.Mz)
    j_ops = (mod.Lx + mod.Sx, mod.Ly + mod.Sy, mod.Lz + mod.Sz)

    if d_eff == 2:
        v_fixed = _gauge_fix_kramers_doublet(v_raw, mod.u_time_reversal, m_ops, j_ops)
    else:
        v_fixed = _gauge_fix_general_spin_multiplet(v_raw, s_eff, m_ops, j_ops)

    # Effective pseudospin operators S_eff and projected physical operators
    sm_eff = spin_matrices(s_eff)
    s_eff_list = (sm_eff["Sx"], sm_eff["Sy"], sm_eff["Sz"])
    # Shift local eigenvalues relative to e_min_sel (equals 0 when projecting ground multiplet)
    e_local_rel = (e_sel - e_min_sel).astype(np.complex128)
    u_gauge = v_raw.conj().T @ v_fixed
    h_eff_raw = u_gauge.conj().T @ np.diag(e_local_rel) @ u_gauge
    h_eff = 0.5 * (h_eff_raw + h_eff_raw.conj().T)

    mx_eff = v_fixed.conj().T @ mod.Mx @ v_fixed
    my_eff = v_fixed.conj().T @ mod.My @ v_fixed
    mz_eff = v_fixed.conj().T @ mod.Mz @ v_fixed
    m_eff_list = (mx_eff, my_eff, mz_eff)

    tr_sb2 = s_eff * (s_eff + 1.0) * (2.0 * s_eff + 1.0) / 3.0
    g_signed = np.zeros((3, 3), dtype=np.float64)
    if tr_sb2 > 1.0e-15:
        for a in range(3):
            for b in range(3):
                g_signed[a, b] = float(np.real(np.trace(m_eff_list[a] @ s_eff_list[b]))) / tr_sb2

    det_g = float(np.linalg.det(g_signed))
    if abs(det_g) > 1.0e-10:
        g_sign = -1 if det_g < 0.0 else 1
    else:
        tr_g = float(np.trace(g_signed))
        g_sign = -1 if tr_g < -1.0e-10 else (1 if tr_g > 1.0e-10 else 0)
    g_pos = (-1.0 if g_sign < 0 else 1.0) * g_signed

    gg_t = g_signed @ g_signed.T
    g_pvals_sq = np.maximum(0.0, np.linalg.eigvalsh(0.5 * (gg_t + gg_t.T)))
    g_pvals = tuple(float(math.sqrt(x)) for x in g_pvals_sq)

    r_cryst = CRYST_TO_CUBIC_MATRIX
    g_cryst = r_cryst.T @ g_pos @ r_cryst
    g_ab = 0.5 * (abs(float(g_cryst[0, 0])) + abs(float(g_cryst[1, 1])))
    g_c = abs(float(g_cryst[2, 2]))

    zfs_mat, zfs_d, zfs_e = _extract_zfs_tensor(h_eff, s_eff)

    # Second-order Van Vleck susceptibility tensor from all unkept states outside idx_keep
    unkept_idx = [i for i in range(ion_result.dim) if i not in keep_set]
    vv_ion = np.zeros((3, 3), dtype=np.float64)
    if unkept_idx:
        v_high = ion_result.eigenvectors[:, unkept_idx]
        e_low = e_sel
        e_high = e_vals[unkept_idx]
        gs_mask = (e_low - float(e_low[0])) <= max(1.0e-9, float(degeneracy_tol_meV))
        g0_deg = max(1, int(np.sum(gs_mask)))
        v_gs = v_raw[:, gs_mask]
        denom_mat = e_high[None, :] - e_low[gs_mask, None]
        m_lh = [v_gs.conj().T @ m_ops[a] @ v_high for a in range(3)]
        for a in range(3):
            for b in range(a, 3):
                num = np.real(m_lh[a] * np.conj(m_lh[b]))
                val = (2.0 / float(g0_deg)) * float(np.sum(num / denom_mat))
                vv_ion[a, b] = val
                vv_ion[b, a] = val
    vv_molar = CHI_ION_MEV_TO_EMU_PER_MOL * vv_ion
    # The same term for every kept state: the thermal average needs them all once excited kept levels are populated
    vv_states = np.zeros((d_eff, 3, 3), dtype=np.float64)
    if unkept_idx:
        m_all = [v_raw.conj().T @ m_ops[a] @ v_high for a in range(3)]
        inv_de = 1.0 / (e_high[None, :] - e_sel[:, None])
        for a in range(3):
            for b in range(3):
                vv_states[:, a, b] = 2.0 * np.sum(np.real(m_all[a] * np.conj(m_all[b])) * inv_de, axis=1)

    eff_ops: Dict[str, np.ndarray] = {
        "H_eff_meV": h_eff,
        "H_eff_abs_offset_meV": np.array([[e_min_sel]], dtype=np.float64),
        "Sx": sm_eff["Sx"],
        "Sy": sm_eff["Sy"],
        "Sz": sm_eff["Sz"],
        "Mx": mx_eff,
        "My": my_eff,
        "Mz": mz_eff,
        "mu_x_muB": -mx_eff,
        "mu_y_muB": -my_eff,
        "mu_z_muB": -mz_eff,
        "Lx": v_fixed.conj().T @ mod.Lx @ v_fixed,
        "Ly": v_fixed.conj().T @ mod.Ly @ v_fixed,
        "Lz": v_fixed.conj().T @ mod.Lz @ v_fixed,
        "S_phys_x": v_fixed.conj().T @ mod.Sx @ v_fixed,
        "S_phys_y": v_fixed.conj().T @ mod.Sy @ v_fixed,
        "S_phys_z": v_fixed.conj().T @ mod.Sz @ v_fixed,
    }

    op_dict = OperatorDictionary(
        effective_spin=s_eff,
        isometry=v_fixed,
        effective_operators=eff_ops,
        g_tensor_signed=g_signed,
        g_tensor=g_pos,
        g_chirality_sign=g_sign,
        g_principal_values=g_pvals,
        g_honeycomb_ab_c=(float(g_ab), float(g_c)),
        zfs_tensor_meV=zfs_mat,
        zfs_D_meV=zfs_d,
        zfs_E_meV=zfs_e,
        van_vleck_chi_ion_muB2_per_meV=vv_ion,
        van_vleck_chi_emu_per_mol=vv_molar,
        van_vleck_ion_by_state=vv_states[np.argsort(e_sel, kind="stable")],
    )

    is_exact_full = d_eff == ion_result.dim
    gap_k = float("inf") if math.isinf(gap) else (gap * MEV_TO_K)
    valid_t_k = float("inf") if math.isinf(gap_k) else (0.20 * gap_k)
    cert = ProjectionCertificate(
        stage_kind=StageKind.EXACT_UNITARY if is_exact_full else StageKind.SUBSPACE_PROJECTION,
        source_dim=ion_result.dim,
        target_dim=d_eff,
        effective_spin=s_eff,
        subspace_energy_spread_meV=spread,
        excitation_gap_meV=gap,
        excitation_gap_K=gap_k,
        spread_to_gap_ratio=ratio,
        min_singular_value=float(np.min(np.linalg.svd(v_raw.conj().T @ v_fixed, compute_uv=False))),
        leakage_weight=0.0,
        valid_below_temperature_K=valid_t_k,
        passed_guardrail=passed,
        warnings=tuple(warnings),
        selected_indices=tuple(idx_keep),
        gap_below_meV=gap_below,
        gap_above_meV=gap_above,
        spread_to_gap_below=ratio_below,
        spread_to_gap_above=ratio_above,
    )
    kds = _extract_kramers_subdoublets(ion_result, idx_keep, degeneracy_tol_meV=degeneracy_tol_meV)
    return ProjectedMultipletResult(
        ion_result=ion_result,
        operator_dictionary=op_dict,
        certificate=cert,
        kramers_doublets=kds,
    )


def transition_table(
    ion_result: SingleIonResult,
    initial: Any = None,
    final: Any = None,
    *,
    medium: str | None = "air",
    group_multiplets: bool = True,
    degeneracy_tol_meV: float = 1.0e-5,
    min_energy_cm_inv: float = 1.0e-6,
    phenomenological_odd_parity_ed: float | None = None,
) -> List[Dict[str, Any]]:
    """
    Constructs a spectroscopic transition table (`F5`) between `initial` and `final` eigenstates or
    multiplets of `ion_result`:
      - Energies in vacuum `cm^-1`, `meV`, and `K`,
      - Wavelength in `nm` with mandatory explicit `medium='air'` (Edlén 1966) or `'vacuum'`
        (refuses missing/unspecified `medium`),
      - Symmetry labels of initial and final multiplets (`F3`),
      - Magnetic-dipole (`M1`) transition strength `sum_{a=x,y,z} |<f | k L_a + g_s S_a | i>|^2`
        [`mu_B^2`], decomposed into `C_3 || [111]` `pi` (`M_Z`) and `sigma` (`M_X, M_Y`) components,
      - Explicit parity status for electric-dipole (`E1`) `d-d` / `f-f` transitions (parity-forbidden
        within a single `l^N` configuration without odd-parity crystal-field mixing; optionally scaled
        phenomenologically via `phenomenological_odd_parity_ed`).
    """
    from .fitting import vacuum_cm_inv_to_wavelength_nm

    if medium is None or not str(medium).strip():
        raise ValueError(
            "transition_table requires explicit medium='air' or medium='vacuum' for wavelength (nm) output."
        )
    med_str = str(medium).strip().lower()
    if med_str not in ("air", "standard_air", "dry_air", "vacuum", "vac"):
        raise ValueError(f"Unsupported optical medium {medium!r}; expected 'air' or 'vacuum'.")

    lt = ion_result.level_table(tol_meV=degeneracy_tol_meV)
    if not lt:
        return []

    if initial is None:
        # Default to ground cubic term (e.g. all 4 states of ^4A_2 even when split by small ZFS < 5 cm^-1)
        g0 = lt[0]
        if g0.get("cubic_parent"):
            init_idxs = _resolve_subspace_indices(
                ion_result, {"label": g0["cubic_parent"]}, degeneracy_tol_meV=max(1.0e-4, degeneracy_tol_meV)
            )
        else:
            init_idxs = list(g0["state_indices"])
    else:
        init_idxs = _resolve_subspace_indices(ion_result, initial, degeneracy_tol_meV=max(1.0e-4, degeneracy_tol_meV))

    if final is None:
        init_set = set(init_idxs)
        final_idxs = [i for i in range(ion_result.dim) if i not in init_set]
    else:
        final_idxs = _resolve_subspace_indices(ion_result, final, degeneracy_tol_meV=max(1.0e-4, degeneracy_tol_meV))

    v = ion_result.eigenvectors
    mod = ion_result.model
    mx_eig = v.conj().T @ mod.Mx @ v
    my_eig = v.conj().T @ mod.My @ v
    mz_eig = v.conj().T @ mod.Mz @ v

    r_c3 = _c3_frame(ion_result.spec.shell)
    mx_c3 = r_c3[0, 0] * mx_eig + r_c3[1, 0] * my_eig + r_c3[2, 0] * mz_eig
    my_c3 = r_c3[0, 1] * mx_eig + r_c3[1, 1] * my_eig + r_c3[2, 1] * mz_eig
    mz_c3 = r_c3[0, 2] * mx_eig + r_c3[1, 2] * my_eig + r_c3[2, 2] * mz_eig

    ed_status = (
        "phenomenological_odd_parity_cef_parameterized"
        if phenomenological_odd_parity_ed is not None
        else "parity_forbidden_within_pure_lN_configuration (requires odd-parity crystal-field admixture)"
    )

    state_to_mult: Dict[int, Dict[str, Any]] = {}
    for row in lt:
        for si in row["state_indices"]:
            state_to_mult[int(si)] = row

    rows_out: List[Dict[str, Any]] = []
    if group_multiplets:
        init_mults: List[Dict[str, Any]] = []
        seen_im: set[int] = set()
        for ii in init_idxs:
            mr = state_to_mult[ii]
            mi = int(mr["multiplet_index"])
            if mi not in seen_im:
                seen_im.add(mi)
                init_mults.append(mr)

        fin_mults: List[Dict[str, Any]] = []
        seen_fm: set[int] = set()
        for fi in final_idxs:
            mr = state_to_mult[fi]
            mi = int(mr["multiplet_index"])
            if mi not in seen_fm:
                seen_fm.add(mi)
                fin_mults.append(mr)

        init_set = set(init_idxs)
        fin_set = set(final_idxs)
        for im in init_mults:
            i_sub = [i for i in im["state_indices"] if i in init_set]
            for fm in fin_mults:
                if int(fm["multiplet_index"]) == int(im["multiplet_index"]):
                    continue
                f_sub = [f for f in fm["state_indices"] if f in fin_set]
                de_mev = float(fm["energy_meV"] - im["energy_meV"])
                de_cm = abs(de_mev) * MEV_TO_INV_CM
                if de_cm < float(min_energy_cm_inv):
                    continue
                s_pi = float(np.sum(np.abs(mz_c3[np.ix_(f_sub, i_sub)]) ** 2))
                s_sig = float(
                    np.sum(np.abs(mx_c3[np.ix_(f_sub, i_sub)]) ** 2 + np.abs(my_c3[np.ix_(f_sub, i_sub)]) ** 2)
                )
                s_tot = s_pi + s_sig
                lam_nm = float(vacuum_cm_inv_to_wavelength_nm(de_cm, medium=med_str))
                lam_vac = float(vacuum_cm_inv_to_wavelength_nm(de_cm, medium="vacuum"))
                entry: Dict[str, Any] = {
                    "initial_label": str(im["label"]),
                    "final_label": str(fm["label"]),
                    "initial_indices": list(i_sub),
                    "final_indices": list(f_sub),
                    "direction": "absorption" if de_mev >= 0.0 else "emission",
                    "energy_cm_inv": de_cm,
                    "energy_meV": abs(de_mev),
                    "energy_K": abs(de_mev) * MEV_TO_K,
                    "wavelength_nm": lam_nm,
                    "wavelength_medium": "air" if "air" in med_str else "vacuum",
                    "wavelength_vacuum_nm": lam_vac,
                    "m1_strength_muB2": s_tot,
                    "m1_pi_c3_muB2": s_pi,
                    "m1_sigma_c3_muB2": s_sig,
                    "electric_dipole_status": ed_status,
                }
                if phenomenological_odd_parity_ed is not None:
                    # Phenomenological Judd-Ofelt / odd-parity spin-allowed + SOC-borrowed weight
                    entry["e1_phenomenological_strength"] = float(phenomenological_odd_parity_ed) * float(
                        len(i_sub) * len(f_sub)
                    )
                rows_out.append(entry)
    else:
        e_vals = ion_result.energies_meV
        for ii in init_idxs:
            im = state_to_mult[ii]
            for fi in final_idxs:
                if fi == ii:
                    continue
                fm = state_to_mult[fi]
                de_mev = float(e_vals[fi] - e_vals[ii])
                de_cm = abs(de_mev) * MEV_TO_INV_CM
                if de_cm < float(min_energy_cm_inv):
                    continue
                s_pi = float(abs(mz_c3[fi, ii]) ** 2)
                s_sig = float(abs(mx_c3[fi, ii]) ** 2 + abs(my_c3[fi, ii]) ** 2)
                lam_nm = float(vacuum_cm_inv_to_wavelength_nm(de_cm, medium=med_str))
                lam_vac = float(vacuum_cm_inv_to_wavelength_nm(de_cm, medium="vacuum"))
                entry = {
                    "initial_label": f"{im['label']}#{ii}",
                    "final_label": f"{fm['label']}#{fi}",
                    "initial_indices": [ii],
                    "final_indices": [fi],
                    "direction": "absorption" if de_mev >= 0.0 else "emission",
                    "energy_cm_inv": de_cm,
                    "energy_meV": abs(de_mev),
                    "energy_K": abs(de_mev) * MEV_TO_K,
                    "wavelength_nm": lam_nm,
                    "wavelength_medium": "air" if "air" in med_str else "vacuum",
                    "wavelength_vacuum_nm": lam_vac,
                    "m1_strength_muB2": s_pi + s_sig,
                    "m1_pi_c3_muB2": s_pi,
                    "m1_sigma_c3_muB2": s_sig,
                    "electric_dipole_status": ed_status,
                }
                if phenomenological_odd_parity_ed is not None:
                    entry["e1_phenomenological_strength"] = float(phenomenological_odd_parity_ed)
                rows_out.append(entry)

    rows_out.sort(key=lambda r: (r["energy_cm_inv"], r["initial_indices"][0], r["final_indices"][0]))
    return rows_out
