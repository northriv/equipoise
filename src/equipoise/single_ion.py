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
    MEV_TO_K,
    MU_B_PER_ION_TO_EMU_PER_MOL,
    MUB_MEV_PER_T,
    R_GAS_J_PER_MOL_K,
    energy_to_mev,
)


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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage_kind": self.stage_kind.value,
            "is_exact": self.stage_kind in (StageKind.EXACT_SOLVER, StageKind.EXACT_UNITARY),
            "source_dim": int(self.source_dim),
            "target_dim": int(self.target_dim),
            "effective_spin": float(self.effective_spin),
            "subspace_energy_spread_meV": float(self.subspace_energy_spread_meV),
            "excitation_gap_meV": float(self.excitation_gap_meV),
            "excitation_gap_K": float(self.excitation_gap_K),
            "spread_to_gap_ratio": float(self.spread_to_gap_ratio),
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
    "cr3+": ("d", 3),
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


class TransitionMetalIonCEF:
    """
    Exact second-quantized Fock-space single-ion solver for `t2g^n` (`1 <= n <= 5`, 6 spin-orbitals)
    and full 5-orbital `d^n` (`1 <= n <= 9`, 10 spin-orbitals, `dim <= 252`).

    Spin-orbital indexing: `mode(orb, spin) = 2 * orb + spin`, where `spin = 0 (up), 1 (down)`.
    """

    def __init__(
        self,
        shell: str,
        *,
        ten_Dq_meV: float = 0.0,
        trigonal_meV: float = 0.0,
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
        f4_over_f2: float = 0.625,
        g_spin: float = 2.0,
    ) -> None:
        subshell, n_elec = self._parse_shell(shell)
        self.shell_label = str(shell)
        self.subshell = subshell  # "t2g" (3 orbitals) or "d" (5 orbitals)
        self.n_orb = 3 if subshell == "t2g" else 5
        self.n_modes = 2 * self.n_orb
        self.n_elec = n_elec
        self.g_spin = float(g_spin)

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

        if trigonal_meV != 0.0:
            # [111] trigonal field on t2g {yz, zx, xy}: (Delta_trig / 3) * sum_{a != b} |a><b|
            # Splits 1-electron E(a_1g) - E(e_g^pi) = Delta_trig.
            dt = float(trigonal_meV) / 3.0
            for a in range(3):
                for b in range(3):
                    if a != b:
                        h_orb[a, b] += dt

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

        # Build 1-body spin-orbital matrix h_1body (2*n_orb x 2*n_orb)
        s_half = spin_matrices(0.5)
        h1_so = np.kron(self.h_cef_1body_meV, np.eye(2, dtype=np.complex128))
        if self.soc_meV != 0.0:
            h1_so = h1_so + self.soc_meV * (
                np.kron(self.l1_x, s_half["Sx"])
                + np.kron(self.l1_y, s_half["Sy"])
                + np.kron(self.l1_z, s_half["Sz"])
            )
        self.h1_spin_orbital_meV = 0.5 * (h1_so + h1_so.conj().T)

        # Build 2-body Coulomb tensor V[a, b, c, d]
        if subshell == "t2g":
            self.v2_orb_meV = _kanamori_t2g_integrals(self.U_meV, self.J_hund_meV)
        else:
            if slater_F2_meV is not None or slater_F4_meV is not None:
                f2 = float(slater_F2_meV or 0.0)
                f4 = float(slater_F4_meV if slater_F4_meV is not None else f4_over_f2 * f2)
            else:
                # Standard atomic d-shell relation: J_H = (F^2 + F^4) / 14, F^4 / F^2 = f4_over_f2
                f2 = 14.0 * self.J_hund_meV / (1.0 + float(f4_over_f2))
                f4 = float(f4_over_f2) * f2
            # Set F^0 = U - (4/49)(F^2 + F^4) so intra-orbital repulsion V[a, a, a, a] == U_meV
            # identically for all 5 real cubic d orbitals {yz, zx, xy, x^2-y^2, 3z^2-r^2}.
            f0 = self.U_meV - (4.0 / 49.0) * (f2 + f4)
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
        self.Mx = self.Lx + self.g_spin * self.Sx
        self.My = self.Ly + self.g_spin * self.Sy
        self.Mz = self.Lz + self.g_spin * self.Sz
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

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SingleIonSpec":
        unit = str(data.get("energy_unit", data.get("unit", "meV")))
        cf = dict(data.get("crystal_field", {}) or {})
        return cls(
            shell=str(data["shell"]),
            energy_unit=unit,
            crystal_field=cf,
            soc=float(data.get("soc", 0.0)),
            U=float(data.get("U", 0.0)),
            J_hund=float(data.get("J_hund", data.get("hund", 0.0))),
            g_spin=float(data.get("g_spin", 2.0)),
        )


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

    def level_table(self, tol_meV: float = 1.0e-5) -> List[Dict[str, Any]]:
        """Groups exact eigenvalues into degenerate multiplets with energies in `meV` and `K`."""
        levels: List[Dict[str, Any]] = []
        if self.dim == 0:
            return levels
        start = 0
        for idx in range(1, self.dim + 1):
            if idx == self.dim or (self.energies_meV[idx] - self.energies_meV[start]) > tol_meV:
                e_mean = float(np.mean(self.energies_meV[start:idx]))
                levels.append(
                    {
                        "multiplet_index": len(levels),
                        "degeneracy": int(idx - start),
                        "energy_meV": e_mean,
                        "energy_K": e_mean * MEV_TO_K,
                    }
                )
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
    ) -> Dict[str, np.ndarray]:
        """
        Computes exact finite-field magnetization `M(B, T)` [in `mu_B / ion` and `emu / mol`]
        along unit vector `direction` at `temperature_K`.
        """
        t_k = float(temperature_K)
        if t_k <= 0.0:
            raise ValueError(f"temperature_K must be positive, got {t_k}")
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

        for idx, b_val in enumerate(b_arr):
            # H(B) = H_ion - mu . B = H_ion - (MUB_MEV_PER_T * B) * (mu_u / mu_B)
            h_tot = self.model.H_ion_meV - (MUB_MEV_PER_T * float(b_val)) * mu_u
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
    ) -> Dict[str, np.ndarray]:
        """
        Computes exact statistical internal energy `U(T)`, variance specific heat
        `C_mag(T) = N_A Var(E) / (k_B T^2)` [in `J / (mol K)`], and magnetic entropy
        `S_mag(T) = R (ln Z + beta <E>)` [in `J / (mol K)`] without numerical differentiation.
        """
        temps = np.asarray(temperatures_K, dtype=np.float64)
        if np.any(temps <= 0.0):
            raise ValueError("All temperatures_K must be strictly positive.")

        bx, by, bz = float(b_field_T[0]), float(b_field_T[1]), float(b_field_T[2])
        if abs(bx) + abs(by) + abs(bz) > 1e-15:
            h_tot = self.model.H_ion_meV + MUB_MEV_PER_T * (
                bx * self.model.Mx + by * self.model.My + bz * self.model.Mz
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
        stevens_mev: Dict[str, float] = {}
        for k, v in (cf.get("stevens", {}) or {}).items():
            stevens_mev[str(k)] = energy_to_mev(float(v), unit)
        for k, v in cf.items():
            ks = str(k).strip()
            if ks.startswith(("B2", "B4", "B6", "O2", "O4", "O6")) and ks not in ("B4", "B6"):
                stevens_mev[ks] = energy_to_mev(float(v), unit)
        b4 = energy_to_mev(float(cf.get("B4", cf.get("cubic_B4", 0.0))), unit)
        b6 = energy_to_mev(float(cf.get("B6", cf.get("cubic_B6", 0.0))), unit)
        llw_w = (
            energy_to_mev(float(cf["W"]), unit)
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
        # Transition-metal d / t2g shell: accept either 10Dq (`ten_Dq`, `10Dq`) or `Dq` (where 10Dq = 10 * Dq)
        if "ten_Dq" in cf or "10Dq" in cf:
            dq10 = energy_to_mev(float(cf.get("ten_Dq", cf.get("10Dq", 0.0))), unit)
        elif "Dq" in cf:
            dq10 = 10.0 * energy_to_mev(float(cf["Dq"]), unit)
        else:
            dq10 = 0.0
        trig = energy_to_mev(float(cf.get("trigonal", cf.get("Delta_trig", 0.0))), unit)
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
        model = TransitionMetalIonCEF(
            sp.shell,
            ten_Dq_meV=dq10,
            trigonal_meV=trig,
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
            g_spin=sp.g_spin,
        )
        ion_kind = "tm_fock_space"

    mean_diag = float(np.real(np.trace(model.H_ion_meV))) / float(model.dim)
    h_centered = model.H_ion_meV - mean_diag * np.eye(model.dim, dtype=np.complex128)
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
        psi1 = psi1 - ov * psi0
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
    and `ProjectionCertificate`.
    """

    ion_result: SingleIonResult
    operator_dictionary: OperatorDictionary
    certificate: ProjectionCertificate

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
            chi_tensors[idx] = (
                CHI_ION_MEV_TO_EMU_PER_MOL * 0.5 * (chi_ion + chi_ion.T) + vv_add
            )

        return {
            "temperatures_K": temps,
            "chi_tensor_emu_per_mol": chi_tensors,
            "chi_iso_emu_per_mol": np.trace(chi_tensors, axis1=1, axis2=2) / 3.0,
        }

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "stage": "project",
            "shell": self.ion_result.spec.shell,
            "ion_kind": self.ion_result.ion_kind,
            "certificate": self.certificate.to_dict(),
            "operators": self.operator_dictionary.to_summary_dict(),
        }


def project_low_energy_multiplet(
    ion_result: SingleIonResult,
    *,
    keep: str | int = "lowest_kramers_doublet",
    degeneracy_tol_meV: float = 1.0e-4,
    min_gap_meV: float = 1.0e-4,
    max_spread_to_gap_ratio: float = 0.25,
    strict: bool = True,
) -> ProjectedMultipletResult:
    """
    Executes Stage 2 (`project`): selects the low-energy `d_eff`-dimensional multiplet of
    `ion_result`, enforces multiplet-isolation guardrails, applies canonical gauge fixing,
    and constructs the `OperatorDictionary` (`g`-tensor, `D_ZFS`, `chi_VV`) and
    `ProjectionCertificate`.

    Supported `keep` specifications:
      - `"lowest_kramers_doublet"` / `"doublet"` / `2`: `d_eff = 2` (`S_eff = 1/2`)
      - `"lowest_triplet"` / `"triplet"` / `3`: `d_eff = 3` (`S_eff = 1`)
      - `"lowest_singlet"` / `"singlet"` / `1`: `d_eff = 1` (`S_eff = 0` Van Vleck singlet)
      - `"lowest_multiplet"` / `"auto"`: automatically detects ground degeneracy within `degeneracy_tol_meV`
      - integer `d_eff >= 1` (`S_eff = (d_eff - 1) / 2`).
    """
    if isinstance(keep, int):
        d_eff = int(keep)
    else:
        k_str = str(keep).strip().lower()
        if k_str in ("lowest_kramers_doublet", "kramers_doublet", "doublet"):
            d_eff = 2
        elif k_str in ("lowest_triplet", "triplet", "spin1"):
            d_eff = 3
        elif k_str in ("lowest_singlet", "singlet"):
            d_eff = 1
        elif k_str in ("lowest_multiplet", "auto"):
            d_eff = ion_result.ground_degeneracy(tol_meV=degeneracy_tol_meV)
        else:
            raise ValueError(
                f"Unknown keep specification {keep!r}; expected 'lowest_kramers_doublet', "
                f"'lowest_multiplet', 'triplet', 'singlet', or integer d_eff >= 1."
            )

    if d_eff < 1 or d_eff > ion_result.dim:
        raise ProjectionRefusalError(
            f"Requested target dimension d_eff = {d_eff} invalid for single-ion Hilbert space dim = {ion_result.dim}."
        )

    s_eff = 0.5 * float(d_eff - 1)
    e_vals = ion_result.energies_meV
    spread = float(e_vals[d_eff - 1] - e_vals[0])
    gap = float(e_vals[d_eff] - e_vals[d_eff - 1]) if d_eff < ion_result.dim else float("inf")
    ratio = 0.0 if math.isinf(gap) else (spread / max(gap, 1.0e-15))

    warnings: List[str] = []
    passed = True
    if d_eff < ion_result.dim and gap < float(min_gap_meV):
        passed = False
        msg = (
            f"Subspace cut breaks an almost-degenerate multiplet: gap E_{d_eff} - E_{d_eff - 1} = "
            f"{gap:.3e} meV < min_gap_meV ({min_gap_meV:.3e} meV)."
        )
        warnings.append(msg)
        if strict:
            raise ProjectionRefusalError(msg)

    if d_eff < ion_result.dim and ratio > float(max_spread_to_gap_ratio):
        passed = False
        msg = (
            f"Internal multiplet splitting ({spread:.4f} meV) exceeds {max_spread_to_gap_ratio:.0%} "
            f"of excitation gap ({gap:.4f} meV); perturbative separation is poorly controlled."
        )
        warnings.append(msg)
        if strict:
            raise ProjectionRefusalError(msg)

    # Canonical gauge fixing of V (D x d_eff)
    v_raw = ion_result.eigenvectors[:, :d_eff]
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
    # Avoid catastrophic floating-point cancellation of large U * N(N-1)/2 offsets by transforming
    # the already-shifted relative eigenvalues e_vals[:d_eff] via u_gauge = v_raw^dag @ v_fixed:
    u_gauge = v_raw.conj().T @ v_fixed
    h_eff_raw = u_gauge.conj().T @ np.diag(e_vals[:d_eff].astype(np.complex128)) @ u_gauge
    h_eff = 0.5 * (h_eff_raw + h_eff_raw.conj().T)

    mx_eff = v_fixed.conj().T @ mod.Mx @ v_fixed
    my_eff = v_fixed.conj().T @ mod.My @ v_fixed
    mz_eff = v_fixed.conj().T @ mod.Mz @ v_fixed
    m_eff_list = (mx_eff, my_eff, mz_eff)

    # Extract 3x3 g_tensor_signed from Tr(M_a S_b) / Tr(S_b^2)
    # Note: Tr(S_b^2) = S_eff (S_eff + 1) (2 S_eff + 1) / 3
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

    # Principal g-values sqrt(eig(g g^T)) and honeycomb crystallographic (g_ab, g_c*) components
    gg_t = g_signed @ g_signed.T
    g_pvals_sq = np.maximum(0.0, np.linalg.eigvalsh(0.5 * (gg_t + gg_t.T)))
    g_pvals = tuple(float(math.sqrt(x)) for x in g_pvals_sq)

    r_cryst = CRYST_TO_CUBIC_MATRIX
    g_cryst = r_cryst.T @ g_pos @ r_cryst
    g_ab = 0.5 * (abs(float(g_cryst[0, 0])) + abs(float(g_cryst[1, 1])))
    g_c = abs(float(g_cryst[2, 2]))

    # Extract ZFS tensor D_ZFS (non-trivial for S_eff >= 1)
    zfs_mat, zfs_d, zfs_e = _extract_zfs_tensor(h_eff, s_eff)

    # Extract second-order T -> 0 Van Vleck susceptibility tensor from discarded high-energy states (n >= d_eff):
    #   chi_VV^{ab} = (2 / g_0) sum_{m < d_eff, E_m == E_0} sum_{n >= d_eff} Re(<m|M_a|n><n|M_b|m>) / (E_n - E_m)  [mu_B^2 / meV]
    # Weighting strictly over the ground degenerate manifold (g_0 states with E_m - E_0 <= degeneracy_tol_meV)
    # agrees identically with 2 / d_eff for unsplit multiplets while preventing T -> 0 bias if d_eff holds split states.
    vv_ion = np.zeros((3, 3), dtype=np.float64)
    if d_eff < ion_result.dim:
        v_high = ion_result.eigenvectors[:, d_eff:]
        e_low = e_vals[:d_eff]
        e_high = e_vals[d_eff:]
        gs_mask = (e_low - float(e_low[0])) <= max(1.0e-9, float(degeneracy_tol_meV))
        g0_deg = max(1, int(np.sum(gs_mask)))
        # Use raw ground eigenvectors v_raw[:, gs_mask]; Tr_{ground} is unitary-invariant!
        v_gs = v_raw[:, gs_mask]
        denom_mat = e_high[None, :] - e_low[gs_mask, None]  # shape (g0_deg, D - d_eff)
        m_lh = [v_gs.conj().T @ m_ops[a] @ v_high for a in range(3)]
        for a in range(3):
            for b in range(a, 3):
                num = np.real(m_lh[a] * np.conj(m_lh[b]))
                val = (2.0 / float(g0_deg)) * float(np.sum(num / denom_mat))
                vv_ion[a, b] = val
                vv_ion[b, a] = val
    vv_molar = CHI_ION_MEV_TO_EMU_PER_MOL * vv_ion

    eff_ops: Dict[str, np.ndarray] = {
        "H_eff_meV": h_eff,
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
        min_singular_value=1.0,
        leakage_weight=0.0,
        valid_below_temperature_K=valid_t_k,
        passed_guardrail=passed,
        warnings=tuple(warnings),
    )
    return ProjectedMultipletResult(
        ion_result=ion_result,
        operator_dictionary=op_dict,
        certificate=cert,
    )
