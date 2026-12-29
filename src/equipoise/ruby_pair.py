# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Phenomenological Exchange-Coupled `Cr^3+–Cr^3+` Pair Model (`F7`) (`equipoise.ruby_pair`)
=========================================================================================

Implements the phenomenological ground- and excited-state pair Hamiltonians, `N`-line transitions
(exact `\Delta S = 0` Tanabe-Moriya-Sugano exchange-dipole part and optional single-ion part with
`\Delta S = 0, \pm 1`), thermal sublevel occupancies, 1st–4th nearest-neighbor presets
(`RubyPairRegistry`), `RateEquationEngine` (`F9` / `F10`) acceptor thermal occupancy hooks
(§1.1 candidate (b)), and `run_declarative_fit` (`F6`) prediction hooks:

1. **Ground Manifold (`^4A_2 \otimes ^4A_2`, `S_1 = S_2 = 3/2`, 16 states)**:
   $$
   H_{\mathrm{gnd}} = J (\mathbf{S}_1 \cdot \mathbf{S}_2)
     + j (\mathbf{S}_1 \cdot \mathbf{S}_2)^2
     + J_z S_{1z} S_{2z}
     + \sum_{i=1}^{2} D_i \left(S_{iz}^2 - \frac{5}{4}\right)
     + \mu_B \mathbf{B} \cdot (g_1 \mathbf{S}_1 + g_2 \mathbf{S}_2)
   $$
   Under the explicit `+J (\mathbf{S}_1 \cdot \mathbf{S}_2)` sign convention, `J > 0` is
   **antiferromagnetic** (`S = 0` lowest) and `J < 0` is **ferromagnetic** (`S = 3` lowest),
   satisfying Landé's interval rule `E(S) = (J / 2)[S(S + 1) - 15/2]` at `j = D_i = J_z = B = 0`.

2. **Excited Manifold (`(^2E \otimes ^4A_2) \oplus (^4A_2 \otimes ^2E)`, 32 states; or 16-state single-sector)**:
   - Represents the `^2E` orbital doublet by spin-`1/2` pseudospin `\boldsymbol{\tau} = \frac{1}{2}\boldsymbol{\sigma}`
     (`\tau_z = \pm 1/2`), coupled to excited spin `s_e = 1/2` and ground-partner spin `s_g = 3/2`
     (`S^* \in \{1, 2\}`).
   - Includes single-ion `^2E` trigonal+SOC Kramers splitting `\Delta_{2E} (2 \tau_z s_{e,z})`
     (eigenvalues `\pm \Delta_{2E}/2`, separation `\Delta_{2E} \approx 29\ \mathrm{cm}^{-1}`),
     orbital-dependent exchange `(J_a I + J_b \tau_z + J_c \tau_x)(\mathbf{s}_e \cdot \mathbf{s}_g)
     + J_{z,\mathrm{exc}} s_{e,z} s_{g,z} + j_{\mathrm{exc}}(\mathbf{s}_e \cdot \mathbf{s}_g)^2`,
     partner `^4A_2` axial ZFS `D_g (s_{g,z}^2 - 5/4)`, homonuclear exciton resonance transfer
     `(V_{\mathrm{res}} I + V_{\mathrm{res}, z}\tau_z + V_{\mathrm{res}, x}\tau_x)\hat{P}_{\mathrm{ex}}`
     splitting symmetric (`+`) and antisymmetric (`-`) pair states, and Zeeman coupling.

3. **Transition strengths** `W = W_{\mathrm{TMS}} + \frac{5}{4} R\, W_{\mathrm{SI}}`:
   - `W_{\mathrm{TMS}}`: exchange-induced dipole, `\Delta S = 0` only.
   - `W_{\mathrm{SI}}`: single-ion electric dipole of `^4A_2 \leftrightarrow {}^2E` (odd crystal field and
     spin-orbit coupling to first order), a spin tensor of rank 1 on the excited ion, `\Delta S = 0, \pm 1`.
   - `R` (`single_ion_strength`, default 0) is the ratio of the two total strengths over all `16 \times 32`
     state pairs. The strengths are added without interference: exact for `\Delta S = \pm 1` lines between states
     of pure spin and for sums over whole multiplets, an average otherwise.
   - All components `tau` and `q` have the same weight: an unpolarised average, not a statement about single
     polarisations.
   - For a pair whose midpoint is an inversion centre (only `2nn`), the dipole operator is `[T_A, -P_{12} T_A]`:
     `dipole_weight_sym = 0`, `dipole_weight_antisym = 2`. Excited states of exciton parity `-1` then emit only to
     `S = 3, 1`, those of parity `+1` only to `S = 2, 0`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import difflib
import math
import re
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple
import warnings

import numpy as np

from .fitting import vacuum_cm_inv_to_wavelength_nm
from .units import INV_CM_TO_K, MUB_J_PER_T, INV_CM_TO_J, convert_energy


MUB_CM_INV_PER_T: float = MUB_J_PER_T / INV_CM_TO_J  # 0.46686447782909446 cm^-1 / T


# ============================================================================
# 1. Exact Spin Operators & Degenerate-Subspace Quantum-Number Resolution
# ============================================================================


def _spin_matrices(spin_s: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns `(Sx, Sy, Sz)` in descending `m_s = +S, S-1, ..., -S` basis."""
    two_s = int(round(2.0 * float(spin_s)))
    d = two_s + 1
    m_vals = np.array([0.5 * (two_s - 2 * k) for k in range(d)], dtype=np.float64)
    sz = np.diag(m_vals).astype(np.complex128)
    sp = np.zeros((d, d), dtype=np.complex128)
    for k in range(d - 1):
        m_low = m_vals[k + 1]
        sp[k, k + 1] = math.sqrt(float(spin_s) * (float(spin_s) + 1.0) - m_low * (m_low + 1.0))
    sm = sp.conj().T
    sx = 0.5 * (sp + sm)
    sy = -0.5j * (sp - sm)
    return sx, sy, sz


def _simultaneous_resolve_degenerate_eigenspaces(
    evals: np.ndarray,
    evecs: np.ndarray,
    commuting_hermitian_ops: Sequence[np.ndarray],
    *,
    deg_tol: float = 1.0e-9,
) -> np.ndarray:
    """
    Rotates orthonormal eigenvectors within each degenerate energy cluster (without altering the
    exact Hamiltonian eigenvalues `evals`) to simultaneously diagonalize `commuting_hermitian_ops`
    in sequence (e.g. `[P_ex, S_tot^2, S_tot_z]`), so every eigenstate carries clean `(S, M_S, parity)`
    labels even at `B = D = 0`.
    """
    v_out = np.asarray(evecs, dtype=np.complex128).copy()
    n = evals.size

    def _refine_block(cols_start: int, cols_end: int, op_idx: int) -> None:
        if op_idx >= len(commuting_hermitian_ops) or (cols_end - cols_start) <= 1:
            return
        v_sub = v_out[:, cols_start:cols_end]
        op = commuting_hermitian_ops[op_idx]
        sub_mat = 0.5 * (v_sub.conj().T @ op @ v_sub)
        sub_mat = sub_mat + sub_mat.conj().T
        w_sub, u_sub = np.linalg.eigh(sub_mat)
        v_out[:, cols_start:cols_end] = v_sub @ u_sub
        # Partition further by eigenvalues of `op`
        i0 = 0
        m_sub = w_sub.size
        while i0 < m_sub:
            i1 = i0 + 1
            while i1 < m_sub and abs(float(w_sub[i1] - w_sub[i0])) <= 1.0e-7:
                i1 += 1
            _refine_block(cols_start + i0, cols_start + i1, op_idx + 1)
            i0 = i1

    c0 = 0
    while c0 < n:
        c1 = c0 + 1
        while c1 < n and abs(float(evals[c1] - evals[c0])) <= deg_tol:
            c1 += 1
        if (c1 - c0) > 1:
            _refine_block(c0, c1, 0)
        c0 = c1
    return v_out


def _infer_effective_spin_from_s2(s2_val: float) -> float:
    """Maps `<S^2> = S(S + 1)` to `S >= 0` (`S = (-1 + sqrt(1 + 4 <S^2>)) / 2`)."""
    return 0.5 * (-1.0 + math.sqrt(max(0.0, 1.0 + 4.0 * max(0.0, float(s2_val)))))


# Precompute static 16x16 ground and 32x32 (and 16x16) excited operator algebras once at import
_S32_X, _S32_Y, _S32_Z = _spin_matrices(1.5)
_S12_X, _S12_Y, _S12_Z = _spin_matrices(0.5)
_I4 = np.eye(4, dtype=np.complex128)
_I2 = np.eye(2, dtype=np.complex128)

# Ground 16-dimensional basis |m1, m2> (m1, m2 in {+3/2, +1/2, -1/2, -3/2})
# Note: Apple Accelerate BLAS zgemm sets spurious floating-point exception flags on sparse complex
# matmuls even when all inputs/outputs are finite; suppress spurious import-time RuntimeWarnings
# and assert finiteness explicitly.
with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
    _GND_S1 = tuple(np.kron(op, _I4) for op in (_S32_X, _S32_Y, _S32_Z))
    _GND_S2 = tuple(np.kron(_I4, op) for op in (_S32_X, _S32_Y, _S32_Z))
    _GND_S1_DOT_S2 = (
        _GND_S1[0] @ _GND_S2[0] + _GND_S1[1] @ _GND_S2[1] + _GND_S1[2] @ _GND_S2[2]
    )
    _GND_S1_DOT_S2_SQ = _GND_S1_DOT_S2 @ _GND_S1_DOT_S2
    _GND_STOT = tuple(_GND_S1[a] + _GND_S2[a] for a in range(3))
    _GND_STOT_SQ = _GND_STOT[0] @ _GND_STOT[0] + _GND_STOT[1] @ _GND_STOT[1] + _GND_STOT[2] @ _GND_STOT[2]

    # Site permutation P12_gnd |m1, m2> = |m2, m1>
    _GND_P12 = np.zeros((16, 16), dtype=np.complex128)
    for _i1 in range(4):
        for _i2 in range(4):
            _GND_P12[4 * _i2 + _i1, 4 * _i1 + _i2] = 1.0

    # Exact total-spin projectors Pi_S on ground 16-space for S = 0, 1, 2, 3
    _GND_W_S2, _GND_V_S2 = np.linalg.eigh(_GND_STOT_SQ)
    _GND_SPIN_PROJECTORS: Dict[int, np.ndarray] = {}
    for _s_int in (0, 1, 2, 3):
        _target_s2 = float(_s_int * (_s_int + 1))
        _mask_s = np.abs(_GND_W_S2 - _target_s2) < 1.0e-8
        _vs = _GND_V_S2[:, _mask_s]
        _GND_SPIN_PROJECTORS[_s_int] = _vs @ _vs.conj().T

    # Single-sector 16-dimensional excited basis |tau_z, m_e, m_g> (2_tau x 2_{s_e=1/2} x 4_{s_g=3/2} = 16)
    _TAU_X, _TAU_Y, _TAU_Z = _S12_X, _S12_Y, _S12_Z  # eigenvalues +-1/2
    _EXC16_TAU = tuple(np.kron(np.kron(op, _I2), _I4) for op in (_TAU_X, _TAU_Y, _TAU_Z))
    _EXC16_SE = tuple(np.kron(np.kron(_I2, op), _I4) for op in (_S12_X, _S12_Y, _S12_Z))
    _EXC16_SG = tuple(np.kron(np.kron(_I2, _I2), op) for op in (_S32_X, _S32_Y, _S32_Z))
    _EXC16_SE_DOT_SG = (
        _EXC16_SE[0] @ _EXC16_SG[0] + _EXC16_SE[1] @ _EXC16_SG[1] + _EXC16_SE[2] @ _EXC16_SG[2]
    )
    _EXC16_SE_DOT_SG_SQ = _EXC16_SE_DOT_SG @ _EXC16_SE_DOT_SG
    _EXC16_STOT = tuple(_EXC16_SE[a] + _EXC16_SG[a] for a in range(3))
    _EXC16_STOT_SQ = (
        _EXC16_STOT[0] @ _EXC16_STOT[0] + _EXC16_STOT[1] @ _EXC16_STOT[1] + _EXC16_STOT[2] @ _EXC16_STOT[2]
    )

    # Exact total-spin projectors Pi_S on 16-dim excited sector for S* = 1, 2
    _EXC16_W_S2, _EXC16_V_S2 = np.linalg.eigh(_EXC16_STOT_SQ)
    _EXC16_SPIN_PROJECTORS: Dict[int, np.ndarray] = {}
    for _s_int in (1, 2):
        _target_s2 = float(_s_int * (_s_int + 1))
        _mask_s = np.abs(_EXC16_W_S2 - _target_s2) < 1.0e-8
        _vs = _EXC16_V_S2[:, _mask_s]
        _EXC16_SPIN_PROJECTORS[_s_int] = _vs @ _vs.conj().T


def _build_delta_s_zero_transition_operators() -> Dict[Tuple[str, int], np.ndarray]:
    r"""
    Constructs the exact `16_{gnd} x 16_{exc_sector}` `\Delta S = 0, \Delta M_S = 0`
    Tanabe-Moriya-Sugano exchange-dipole transition operator
    `T_{A, tau} = <tau| \otimes (V \cdot S) = <tau| \otimes \sum_{q=-1}^{1} (-1)^q V_q \otimes S_{-q}`
    (combining the `S = 1` and `S = 2` sectors coherently into a single operator) and
    `T_{B, tau} = P_{12,\mathrm{gnd}} T_{A, tau}` for `tau_idx in (0, 1)`.
    """
    s_plus = _S32_X + 1.0j * _S32_Y
    s_minus = _S32_X - 1.0j * _S32_Y
    s_q = {
        1: -s_plus / math.sqrt(2.0),
        0: _S32_Z,
        -1: s_minus / math.sqrt(2.0),
    }
    v_dot_s = np.zeros((16, 8), dtype=np.complex128)
    for q in (-1, 0, 1):
        v_q = np.zeros((4, 2), dtype=np.complex128)
        for me_idx, m_e in enumerate((0.5, -0.5)):
            # Clebsch-Gordan <1/2 m; 1 q|3/2 m+q>: 1 for M = +-3/2, sqrt(2/3) for q = 0, sqrt(1/3) otherwise
            cg2 = 2.0 / 3.0 if q == 0 else (1.0 if q * m_e > 0.0 else 1.0 / 3.0)
            v_q[int(1.5 - (m_e + q)), me_idx] = math.sqrt(cg2)
        v_dot_s += ((-1.0) ** q) * np.kron(v_q, s_q[-q])

    ops_out: Dict[Tuple[str, int, int], np.ndarray] = {}
    for tau_idx in (0, 1):
        t_full_a = np.kron(_I2[tau_idx : tau_idx + 1], v_dot_s)
        for s_tot in (1, 2):
            t_mat_a = t_full_a @ _EXC16_SPIN_PROJECTORS[s_tot]
            ops_out[("A", tau_idx, s_tot)] = t_mat_a
            # Sector B swaps ion 1 <-> ion 2: P12_gnd @ T_A carries exact CG swap sign
            ops_out[("B", tau_idx, s_tot)] = _GND_P12 @ t_mat_a
    return ops_out


def _build_single_ion_transition_operators() -> Dict[Tuple[str, int, int], np.ndarray]:
    r"""
    Constructs the `16_{gnd} x 16_{exc_sector}` single-ion electric-dipole operators `T_{sector, tau, q}`
    for `sector in ('A', 'B')`, `tau_idx in (0, 1)` and `q in (-1, 0, 1)`: a spin tensor of rank 1 on the
    excited ion, `<tau| x V_q x 1_4` with `<3/2 M|V_q|1/2 m> = <1/2 m; 1 q|3/2 M>`.
    Sector B is `P12_gnd @ T_A`, as in `_build_delta_s_zero_transition_operators`.
    """
    ops_out: Dict[Tuple[str, int, int], np.ndarray] = {}
    for q in (-1, 0, 1):
        v_q = np.zeros((4, 2), dtype=np.complex128)
        for me_idx, m_e in enumerate((0.5, -0.5)):
            # Clebsch-Gordan <1/2 m; 1 q|3/2 m+q>: 1 for M = +-3/2, sqrt(2/3) for q = 0, sqrt(1/3) otherwise
            cg2 = 2.0 / 3.0 if q == 0 else (1.0 if q * m_e > 0.0 else 1.0 / 3.0)
            v_q[int(1.5 - (m_e + q)), me_idx] = math.sqrt(cg2)
        for tau_idx in (0, 1):
            t_mat_a = np.kron(np.kron(_I2[tau_idx : tau_idx + 1], v_q), _I4)
            ops_out[("A", tau_idx, q)] = t_mat_a
            ops_out[("B", tau_idx, q)] = _GND_P12 @ t_mat_a
    return ops_out


with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
    _TMS_OPS_16 = _build_delta_s_zero_transition_operators()
    _TMS_COHERENT_OPS_16 = {
        (sec, tau_idx): _TMS_OPS_16[(sec, tau_idx, 1)] + _TMS_OPS_16[(sec, tau_idx, 2)]
        for sec in ("A", "B")
        for tau_idx in (0, 1)
    }
    _SINGLE_ION_OPS_16 = _build_single_ion_transition_operators()

# Total TMS strength over total single-ion strength (80 / 64), so that `single_ion_strength` is their ratio
_SINGLE_ION_NORM: float = 1.25


# ============================================================================
# 2. `RubyPairSpec`, `RubyPairModel`, and `RubyPairRegistry` (`F7`)
# ============================================================================


@dataclass(frozen=True)
class RubyPairSpec:
    """
    Phenomenological exchange-coupled `Cr^3+–Cr^3+` pair parameter specification (`F7`).
    All energetic parameters (`J_cm_inv`, `j_cm_inv`, `D1_cm_inv`, `E0_cm_inv`, `J_a_cm_inv`, ...)
    are given in vacuum wavenumbers [`cm^-1`].
    """

    pair_type: str = "4nn"
    # Ground ^4A_2 x ^4A_2 parameters (+J S1.S2 convention: J > 0 antiferromagnetic, J < 0 ferromagnetic)
    J_cm_inv: float = -6.95
    j_cm_inv: float = 0.10
    Jz_cm_inv: float = 0.0
    D1_cm_inv: float = -0.19
    D2_cm_inv: float | None = None  # defaults to D1_cm_inv when None
    g_ground: float = 1.984
    zfs_traceless: bool = True  # True: D (S_z^2 - 5/4); False: D S_z^2

    # Excited (^2E x ^4A_2) (+) (^4A_2 x ^2E) parameters (aligned with 4nn preset; J_b = V_res_z = 0 for B=0 TR symmetry)
    E0_cm_inv: float = 14398.99
    Delta_2E_cm_inv: float = 29.0
    J_a_cm_inv: float = 27.99
    J_b_cm_inv: float = 0.0
    J_c_cm_inv: float = -58.49
    Jz_exc_cm_inv: float = 0.0
    j_exc_cm_inv: float = 0.0
    Dg_exc_cm_inv: float = -0.19
    homonuclear_resonance: bool = True
    V_res_cm_inv: float = 55.56
    V_res_z_cm_inv: float = 0.0
    V_res_x_cm_inv: float = 33.65
    g_exc_spin: float = 1.98
    g_exc_orb_z: float = 0.46
    # Weights of the dipole operators [T_A, +P12 T_A] and [T_A, -P12 T_A]; (0, 2) if the pair midpoint is an inversion centre
    dipole_weight_sym: float = 1.0
    dipole_weight_antisym: float = 1.0
    # R = total single-ion strength (Delta S = 0, +-1) / total exchange-induced strength (Delta S = 0)
    single_ion_strength: float = 0.0

    # External magnetic field (in Tesla, crystal frame with z || c-axis)
    b_ext_T: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Provenance & convention metadata (§3.2)
    source: str = "empirical_fit_kisliuk_1969"
    convention: str = "H_gnd = +J (S1.S2) + j (S1.S2)^2 + sum_i D_i (S_iz^2 - 5/4); J>0 AFM, J<0 FM"
    reference: str = "Imbusch, Phys. Rev. 153, 326 (1967); Kisliuk et al., Phys. Rev. 184, 367 (1969)"
    notes: str = ""

    def __post_init__(self) -> None:
        for name in ("dipole_weight_sym", "dipole_weight_antisym", "single_ion_strength"):
            raw = getattr(self, name)
            if raw is None or isinstance(raw, bool):
                raise ValueError(f"RubyPairSpec.{name} must be finite and >= 0, got {raw!r}.")
            try:
                val = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"RubyPairSpec.{name} must be finite and >= 0, got {raw!r}.") from exc
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"RubyPairSpec.{name} must be finite and >= 0, got {val!r}.")

    def with_updates(
        self,
        params: Mapping[str, Any] | None = None,
        *,
        strict: bool = True,
        **kwargs: Any,
    ) -> "RubyPairSpec":
        merged: Dict[str, Any] = {}
        if params:
            merged.update(params)
        merged.update(kwargs)
        if not merged:
            return self
        alias_map = {
            "J": "J_cm_inv",
            "j": "j_cm_inv",
            "j_biquadratic": "j_cm_inv",
            "j_biquadratic_cm_inv": "j_cm_inv",
            "Jz": "Jz_cm_inv",
            "D": "D1_cm_inv",
            "D_cm_inv": "D1_cm_inv",
            "D1": "D1_cm_inv",
            "D2": "D2_cm_inv",
            "E0": "E0_cm_inv",
            "E_excited_0": "E0_cm_inv",
            "E_excited_0_cm_inv": "E0_cm_inv",
            "Delta_2E": "Delta_2E_cm_inv",
            "J_a": "J_a_cm_inv",
            "J_b": "J_b_cm_inv",
            "J_c": "J_c_cm_inv",
            "Jz_exc": "Jz_exc_cm_inv",
            "j_exc": "j_exc_cm_inv",
            "Dg_exc": "Dg_exc_cm_inv",
            "V_res": "V_res_cm_inv",
            "V_res_z": "V_res_z_cm_inv",
            "V_res_x": "V_res_x_cm_inv",
        }
        valid_fields = set(self.__dataclass_fields__.keys())
        pt_low = str(self.pair_type).strip().lower()
        pair_suffixes: List[str] = [f"_{self.pair_type}"]
        if pt_low != self.pair_type:
            pair_suffixes.append(f"_{pt_low}")
        if pt_low in ("3nn", "n1", "pair_n1"):
            pair_suffixes.extend(["_3nn", "_N1", "_n1", "_pair_N1", "_pair_n1"])
        elif pt_low in ("4nn", "n2", "pair_n2"):
            pair_suffixes.extend(["_4nn", "_N2", "_n2", "_pair_N2", "_pair_n2"])
        # Deduplicate while preserving longest-first order
        pair_suffixes = sorted(set(pair_suffixes), key=len, reverse=True)

        upd: Dict[str, Any] = {}
        unknown_keys: List[str] = []
        for k, v in merged.items():
            # Also support pair-scoped parameter names like `J_4nn`, `E0_3nn`, `E0_N1`, `E0_N2`
            k_clean = str(k)
            if k_clean not in valid_fields and k_clean not in alias_map:
                for suffix in pair_suffixes:
                    if k_clean.endswith(suffix):
                        cand = k_clean[: -len(suffix)]
                        if cand in valid_fields or cand in alias_map:
                            k_clean = cand
                            break
            target_k = alias_map.get(k_clean, k_clean)
            if target_k in valid_fields:
                if target_k == "D1_cm_inv" and "D" in merged and "D2" not in merged and "D2_cm_inv" not in merged and self.D2_cm_inv is not None:
                    upd["D2_cm_inv"] = float(v)
                upd[target_k] = float(v) if isinstance(getattr(self, target_k), float) and v is not None else v
            else:
                unknown_keys.append(str(k))
        if strict and unknown_keys:
            raise ValueError(
                f"Unknown RubyPairSpec parameter key(s) for pair_type={self.pair_type!r}: {unknown_keys}."
            )
        return replace(self, **upd)

    def with_dynamic_engine_updates(
        self,
        params: Mapping[str, Any] | None = None,
        *,
        ignore_keys: Sequence[str] = (),
    ) -> "RubyPairSpec":
        """
        Applies updates from a rate-engine parameter dictionary that may contain both
        unrelated engine parameters (e.g. `D3`, `f13`, `a2`, `g2`) and pair-scoped or
        pair-field parameters. Ignores unrelated engine parameters and parameters scoped
        to other pair types, while raising `ValueError` for keys that look like misspelt
        parameters of this pair model (e.g. `J_4n` for `pair_type='4nn'`).
        """
        if not params:
            return self
        ignore_set = {ignore_keys} if isinstance(ignore_keys, str) else set(str(x) for x in ignore_keys)
        alias_names = {
            "J", "j", "j_biquadratic", "j_biquadratic_cm_inv", "Jz", "D", "D_cm_inv",
            "D1", "D2", "E0", "E_excited_0", "E_excited_0_cm_inv", "Delta_2E",
            "J_a", "J_b", "J_c", "Jz_exc", "j_exc", "Dg_exc",
            "V_res", "V_res_z", "V_res_x",
        }
        valid_fields = set(self.__dataclass_fields__.keys())
        base_names = valid_fields | alias_names
        pt_low = str(self.pair_type).strip().lower()
        own_suffixes: List[str] = [f"_{self.pair_type}"]
        if pt_low != self.pair_type:
            own_suffixes.append(f"_{pt_low}")
        if pt_low in ("3nn", "n1", "pair_n1"):
            own_suffixes.extend(["_3nn", "_N1", "_n1", "_pair_N1", "_pair_n1"])
        elif pt_low in ("4nn", "n2", "pair_n2"):
            own_suffixes.extend(["_4nn", "_N2", "_n2", "_pair_N2", "_pair_n2"])
        own_suffixes = sorted(set(own_suffixes), key=len, reverse=True)
        other_pair_suffixes = (
            "_1nn", "_2nn", "_3nn", "_4nn", "_N1", "_n1", "_N2", "_n2",
            "_pair_N1", "_pair_n1", "_pair_N2", "_pair_n2",
        )
        all_own_valid = set(base_names)
        for bn in base_names:
            for sfx in own_suffixes:
                all_own_valid.add(f"{bn}{sfx}")
        all_own_valid_lower = {x.lower() for x in all_own_valid}

        accepted: Dict[str, Any] = {}
        suspicious: List[str] = []
        for raw_k, v in params.items():
            k = str(raw_k)
            if k in ignore_set:
                continue
            if k in all_own_valid:
                accepted[k] = v
                continue
            # Ignore parameters cleanly scoped to another known pair type
            if any(
                k.endswith(osfx) and k[: -len(osfx)] in base_names
                for osfx in other_pair_suffixes
            ):
                continue
            # Flag keys that look like misspelt pair parameters:
            # 1) case-only mismatch of a valid RubyPairSpec key (e.g. 'J_exc' for 'j_exc', 'J_4NN' for 'J_4nn')
            # 2) missing underscore before a pair suffix (e.g. 'J4nn', 'E03nn')
            # 3) RubyPairSpec-specific multi-character stem typo (e.g. 'V_resz', 'Jz_ex', 'Dg_ex')
            # 4) <known_pair_base>_<suffix> where <suffix> starts with a pair-index digit ('J_4m') or resembles a pair/unit suffix ('J_4n', 'J_cm')
            # 5) close fuzzy match (len >= 7) to any valid key for this pair
            pair_or_unit_suffixes = (
                "1nn", "2nn", "3nn", "4nn", "n1", "n2", "pair_n1", "pair_n2",
                "cm_inv", "cm", "mev", "mhz",
            )
            k_low = k.lower()
            looks_case_mismatch = k_low in all_own_valid_lower
            looks_missing_underscore = any(
                k_low.endswith(ps) and k[: -len(ps)] in base_names
                for ps in ("1nn", "2nn", "3nn", "4nn", "pair_n1", "pair_n2")
            )
            looks_specific_stem = k.startswith(("V_res", "Jz_ex", "Dg_ex", "j_ex"))
            looks_prefixed = False
            for bn in base_names:
                if k.startswith(f"{bn}_"):
                    sfx = k[len(bn) + 1 :].strip().lower()
                    if sfx and (
                        (sfx[0].isdigit() and len(sfx) >= 2 and any(ch.isalpha() for ch in sfx))
                        or sfx in pair_or_unit_suffixes
                        or bool(difflib.get_close_matches(sfx, pair_or_unit_suffixes, n=1, cutoff=0.6))
                    ):
                        looks_prefixed = True
                        break
            looks_close = len(k) >= 7 and bool(difflib.get_close_matches(k, all_own_valid, n=1, cutoff=0.84))
            if looks_case_mismatch or looks_missing_underscore or looks_specific_stem or looks_prefixed or looks_close:
                suspicious.append(k)
        if suspicious:
            raise ValueError(
                f"Unknown or possibly misspelt RubyPairSpec parameter key(s) for pair_type={self.pair_type!r}: "
                f"{sorted(suspicious)}; rename the parameter(s) or pass non-pair keys via ignore_keys."
            )
        return self.with_updates(accepted, strict=True) if accepted else self


class RubyPairModel:
    """
    Diagonalizes the ground (`16 x 16`) and excited (`32 x 32` or `16 x 16`) `Cr^3+–Cr^3+` pair
    Hamiltonians (`F7`), providing spin/symmetry-labeled energy tables, `N`-line transition
    positions & Boltzmann strengths (exchange-induced `Delta S = 0` part plus, for
    `single_ion_strength > 0`, the single-ion `Delta S = 0, +-1` part), temperature-dependent
    thermal occupancies, `RateEquationEngine` (`F9`/`F10`) acceptor thermal factors, and
    `run_declarative_fit` (`F6`) observables.
    """

    def __init__(self, spec: RubyPairSpec | Mapping[str, Any] | str = "4nn") -> None:
        if isinstance(spec, str):
            self.spec = RubyPairRegistry.get_spec(spec)
        elif isinstance(spec, RubyPairSpec):
            self.spec = spec
        elif isinstance(spec, Mapping):
            base_pt = str(spec.get("pair_type", "custom"))
            base = RubyPairRegistry.get_spec(base_pt) if RubyPairRegistry.has_preset(base_pt) else RubyPairSpec(pair_type=base_pt)
            self.spec = base.with_updates(spec)
        else:
            raise TypeError(f"Expected RubyPairSpec, dict, or preset name, got {type(spec).__name__}.")
        self._cache: Dict[str, Any] | None = None

    @property
    def assumption_checklist(self) -> List[Dict[str, Any]]:
        sp = self.spec
        return [
            {
                "parameter": f"ruby_pair[{sp.pair_type}].exchange_sign_convention",
                "resolved_value": sp.convention,
                "explicitly_specified": True,
                "confirm_if_ambiguous": "+J (S1.S2): J > 0 is antiferromagnetic (S=0 lowest), J < 0 is ferromagnetic (S=3 lowest).",
            },
            {
                "parameter": f"ruby_pair[{sp.pair_type}].zfs_convention",
                "resolved_value": "D_i (S_iz^2 - 5/4) [traceless]" if sp.zfs_traceless else "D_i S_iz^2 [raw]",
                "explicitly_specified": True,
                "confirm_if_ambiguous": "Single-ion axial ZFS baseline shift convention on S=3/2 sites.",
            },
            {
                "parameter": f"ruby_pair[{sp.pair_type}].tau_pseudospin_convention",
                "resolved_value": "tau = sigma / 2 (eigenvalues +-1/2); Kramers term = Delta_2E * (2 tau_z s_{e,z})",
                "explicitly_specified": True,
                "confirm_if_ambiguous": "^2E orbital doublet pseudospin normalization.",
            },
            {
                "parameter": f"ruby_pair[{sp.pair_type}].source",
                "resolved_value": f"{sp.source} ({sp.reference})",
                "explicitly_specified": True,
                "confirm_if_ambiguous": "Provenance of pair Hamiltonian parameters.",
            },
        ]

    def ground_hamiltonian_cm_inv(self) -> np.ndarray:
        sp = self.spec
        d1 = float(sp.D1_cm_inv)
        d2 = float(sp.D1_cm_inv if sp.D2_cm_inv is None else sp.D2_cm_inv)
        shift = 1.25 if sp.zfs_traceless else 0.0
        eye16 = np.eye(16, dtype=np.complex128)
        h = (
            float(sp.J_cm_inv) * _GND_S1_DOT_S2
            + float(sp.j_cm_inv) * _GND_S1_DOT_S2_SQ
            + float(sp.Jz_cm_inv) * (_GND_S1[2] @ _GND_S2[2])
            + d1 * (_GND_S1[2] @ _GND_S1[2] - shift * eye16)
            + d2 * (_GND_S2[2] @ _GND_S2[2] - shift * eye16)
        )
        bx, by, bz = (float(x) for x in sp.b_ext_T)
        if abs(bx) + abs(by) + abs(bz) > 0.0:
            pref = MUB_CM_INV_PER_T * float(sp.g_ground)
            h = h + pref * (bx * _GND_STOT[0] + by * _GND_STOT[1] + bz * _GND_STOT[2])
        return 0.5 * (h + h.conj().T)

    def excited_hamiltonian_cm_inv(self) -> np.ndarray:
        sp = self.spec
        eye16 = np.eye(16, dtype=np.complex128)
        shift_g = 1.25 if sp.zfs_traceless else 0.0
        bx, by, bz = (float(x) for x in sp.b_ext_T)
        if (abs(bx) + abs(by) + abs(bz) <= 1.0e-15) and (
            abs(float(sp.J_b_cm_inv)) > 1.0e-12 or abs(float(sp.V_res_z_cm_inv)) > 1.0e-12
        ):
            warnings.warn(
                "Non-zero J_b_cm_inv or V_res_z_cm_inv breaks zero-field time-reversal symmetry "
                "(tau_z is time-reversal odd under the ^2E Kramers term Delta_2E * 2 tau_z s_{e,z}).",
                UserWarning,
                stacklevel=2,
            )

        # Single-sector 16x16 Hamiltonian H_sec on |tau_z, m_e, m_g>
        exch_orb = (
            float(sp.J_a_cm_inv) * eye16
            + float(sp.J_b_cm_inv) * _EXC16_TAU[2]
            + float(sp.J_c_cm_inv) * _EXC16_TAU[0]
        )
        h16 = (
            float(sp.E0_cm_inv) * eye16
            + float(sp.Delta_2E_cm_inv) * (2.0 * (_EXC16_TAU[2] @ _EXC16_SE[2]))
            + exch_orb @ _EXC16_SE_DOT_SG
            + float(sp.Jz_exc_cm_inv) * (_EXC16_SE[2] @ _EXC16_SG[2])
            + float(sp.j_exc_cm_inv) * _EXC16_SE_DOT_SG_SQ
            + float(sp.Dg_exc_cm_inv) * (_EXC16_SG[2] @ _EXC16_SG[2] - shift_g * eye16)
        )
        bx, by, bz = (float(x) for x in sp.b_ext_T)
        if abs(bx) + abs(by) + abs(bz) > 0.0:
            h16 = h16 + MUB_CM_INV_PER_T * (
                float(sp.g_exc_spin) * (bx * _EXC16_SE[0] + by * _EXC16_SE[1] + bz * _EXC16_SE[2])
                + float(sp.g_ground) * (bx * _EXC16_SG[0] + by * _EXC16_SG[1] + bz * _EXC16_SG[2])
                + float(sp.g_exc_orb_z) * bz * (2.0 * _EXC16_TAU[2])
            )

        if not sp.homonuclear_resonance:
            return 0.5 * (h16 + h16.conj().T)

        # 32x32 homonuclear direct sum H_A (+) H_B + V_res(tau) P_ex
        v16 = (
            float(sp.V_res_cm_inv) * eye16
            + float(sp.V_res_z_cm_inv) * _EXC16_TAU[2]
            + float(sp.V_res_x_cm_inv) * _EXC16_TAU[0]
        )
        h32 = np.zeros((32, 32), dtype=np.complex128)
        h32[:16, :16] = h16
        h32[16:, 16:] = h16
        h32[:16, 16:] = v16
        h32[16:, :16] = v16.conj().T
        return 0.5 * (h32 + h32.conj().T)

    def solve(self) -> Dict[str, Any]:
        if self._cache is not None:
            return self._cache

        sp = self.spec
        h_g = self.ground_hamiltonian_cm_inv()
        eg_raw, vg_raw = np.linalg.eigh(h_g)
        vg = _simultaneous_resolve_degenerate_eigenspaces(
            eg_raw, vg_raw, [_GND_P12, _GND_STOT_SQ, _GND_STOT[2]]
        )

        h_e = self.excited_hamiltonian_cm_inv()
        ee_raw, ve_raw = np.linalg.eigh(h_e)
        if sp.homonuclear_resonance:
            p_ex32 = np.zeros((32, 32), dtype=np.complex128)
            p_ex32[:16, 16:] = np.eye(16, dtype=np.complex128)
            p_ex32[16:, :16] = np.eye(16, dtype=np.complex128)
            s2_32 = np.kron(_I2, _EXC16_STOT_SQ)
            sz_32 = np.kron(_I2, _EXC16_STOT[2])
            tauz_32 = np.kron(_I2, _EXC16_TAU[2])
            ve = _simultaneous_resolve_degenerate_eigenspaces(
                ee_raw, ve_raw, [p_ex32, s2_32, sz_32, tauz_32]
            )
        else:
            p_ex32 = None
            s2_32 = _EXC16_STOT_SQ
            sz_32 = _EXC16_STOT[2]
            tauz_32 = _EXC16_TAU[2]
            ve = _simultaneous_resolve_degenerate_eigenspaces(
                ee_raw, ve_raw, [s2_32, sz_32, tauz_32]
            )

        # Ground level table
        e_g_min = float(eg_raw[0])
        gnd_levels: List[Dict[str, Any]] = []
        gnd_s_weights = np.zeros((16, 4), dtype=np.float64)
        for i in range(16):
            psi = vg[:, i]
            s2_exp = float(np.real(psi.conj().T @ _GND_STOT_SQ @ psi))
            s_eff = _infer_effective_spin_from_s2(s2_exp)
            s_round = int(round(s_eff))
            ms_exp = float(np.real(psi.conj().T @ _GND_STOT[2] @ psi))
            par_exp = float(np.real(psi.conj().T @ _GND_P12 @ psi))
            for s_int in (0, 1, 2, 3):
                gnd_s_weights[i, s_int] = float(np.real(psi.conj().T @ _GND_SPIN_PROJECTORS[s_int] @ psi))
            par_lbl = "sym" if par_exp >= 0.0 else "antisym"
            e_cm = float(eg_raw[i])
            rel_cm = e_cm - e_g_min
            gnd_levels.append(
                {
                    "index": i,
                    "energy_cm_inv": e_cm,
                    "rel_energy_cm_inv": rel_cm,
                    "rel_energy_K": rel_cm * INV_CM_TO_K,
                    "rel_energy_meV": convert_energy(rel_cm, "cm-1", "meV"),
                    "S_eff": s_eff,
                    "S_nearest": s_round,
                    "M_S": ms_exp,
                    "exchange_parity": par_exp,
                    "spin_weights": {s_int: float(gnd_s_weights[i, s_int]) for s_int in (0, 1, 2, 3)},
                    "label": f"4A2x4A2(S={s_round},M_S={ms_exp:+.1f},{par_lbl})",
                }
            )

        # Excited level table
        n_exc = ee_raw.size
        e_e_min = float(ee_raw[0])
        exc_levels: List[Dict[str, Any]] = []
        exc_s_weights = np.zeros((n_exc, 3), dtype=np.float64)  # columns for S* = 1 (idx 1), S* = 2 (idx 2)
        pi_exc_s = {
            s_int: (np.kron(_I2, _EXC16_SPIN_PROJECTORS[s_int]) if sp.homonuclear_resonance else _EXC16_SPIN_PROJECTORS[s_int])
            for s_int in (1, 2)
        }
        kramers_op = np.kron(_I2, 2.0 * (_EXC16_TAU[2] @ _EXC16_SE[2])) if sp.homonuclear_resonance else (2.0 * (_EXC16_TAU[2] @ _EXC16_SE[2]))
        for f in range(n_exc):
            psi_e = ve[:, f]
            s2_exp = float(np.real(psi_e.conj().T @ s2_32 @ psi_e))
            s_eff = _infer_effective_spin_from_s2(s2_exp)
            s_round = int(round(s_eff))
            ms_exp = float(np.real(psi_e.conj().T @ sz_32 @ psi_e))
            kr_exp = float(np.real(psi_e.conj().T @ kramers_op @ psi_e))
            kr_lbl = "Ebar" if kr_exp <= 0.0 else "2Abar"
            if p_ex32 is not None:
                pex_exp = float(np.real(psi_e.conj().T @ p_ex32 @ psi_e))
                pex_lbl = "sym" if pex_exp >= 0.0 else "antisym"
            else:
                pex_exp = 1.0
                pex_lbl = "single"
            for s_int in (1, 2):
                exc_s_weights[f, s_int] = float(np.real(psi_e.conj().T @ pi_exc_s[s_int] @ psi_e))
            e_cm = float(ee_raw[f])
            rel_cm = e_cm - e_e_min
            exc_levels.append(
                {
                    "index": f,
                    "energy_cm_inv": e_cm,
                    "rel_energy_cm_inv": rel_cm,
                    "rel_energy_K": rel_cm * INV_CM_TO_K,
                    "rel_energy_meV": convert_energy(rel_cm, "cm-1", "meV"),
                    "S_eff": s_eff,
                    "S_nearest": s_round,
                    "M_S": ms_exp,
                    "exciton_parity": pex_exp,
                    "exciton_branch": pex_lbl,
                    "kramers_parent": kr_lbl,
                    "spin_weights": {1: float(exc_s_weights[f, 1]), 2: float(exc_s_weights[f, 2])},
                    "label": f"2Ex4A2(S*={s_round},M_S={ms_exp:+.1f},{kr_lbl},{pex_lbl})",
                }
            )

        def _dipole_weights(ta: np.ndarray, tb: np.ndarray) -> np.ndarray:
            if not sp.homonuclear_resonance:
                return np.abs(vg.conj().T @ ta @ ve) ** 2
            m_sym = vg.conj().T @ (np.hstack([ta, tb]) / math.sqrt(2.0)) @ ve
            m_anti = vg.conj().T @ (np.hstack([ta, -tb]) / math.sqrt(2.0)) @ ve
            return float(sp.dipole_weight_sym) * (np.abs(m_sym) ** 2) + float(sp.dipole_weight_antisym) * (
                np.abs(m_anti) ** 2
            )

        # Exact Delta S = 0, Delta M_S = 0 (exchange-induced) transition weight matrix W_dS0[i_gnd, f_exc]
        w_ds0 = np.zeros((16, n_exc), dtype=np.float64)
        for tau_idx in (0, 1):
            w_ds0 += _dipole_weights(_TMS_COHERENT_OPS_16[("A", tau_idx)], _TMS_COHERENT_OPS_16[("B", tau_idx)])

        # Single-ion (Delta S = 0, +-1) weight matrix, added without interference with the exchange-induced part
        w_si = np.zeros((16, n_exc), dtype=np.float64)
        if float(sp.single_ion_strength) > 0.0:
            for tau_idx in (0, 1):
                for q in (-1, 0, 1):
                    w_si += _dipole_weights(_SINGLE_ION_OPS_16[("A", tau_idx, q)], _SINGLE_ION_OPS_16[("B", tau_idx, q)])
            w_si *= _SINGLE_ION_NORM * float(sp.single_ion_strength)

        self._cache = {
            "ground_evals_cm_inv": eg_raw,
            "ground_evecs": vg,
            "ground_levels": gnd_levels,
            "ground_spin_weights": gnd_s_weights,
            "excited_evals_cm_inv": ee_raw,
            "excited_evecs": ve,
            "excited_levels": exc_levels,
            "excited_spin_weights": exc_s_weights,
            "delta_s0_weight_matrix": w_ds0,
            "single_ion_weight_matrix": w_si,
            "transition_weight_matrix": w_ds0 + w_si,
        }
        return self._cache

    def ground_levels(self) -> List[Dict[str, Any]]:
        return list(self.solve()["ground_levels"])

    def excited_levels(self) -> List[Dict[str, Any]]:
        return list(self.solve()["excited_levels"])

    def thermal_populations(
        self,
        temperatures_K: float | Sequence[float] | np.ndarray,
        *,
        side: str = "ground",
    ) -> Dict[str, Any]:
        """
        Computes Boltzmann level occupancies `P_n(T)` and spin-sector occupancies `P_S(T)` across
        `temperatures_K` for `side='ground'` (`S = 0, 1, 2, 3`) or `side='excited'` (`S* = 1, 2`).
        """
        sol = self.solve()
        scalar_in = np.ndim(temperatures_K) == 0
        t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        if np.any(t_arr <= 0.0):
            raise ValueError("temperatures_K must be strictly positive.")

        s_low = str(side).strip().lower()
        if s_low in ("ground", "gnd"):
            evals_cm = sol["ground_evals_cm_inv"]
            sw_mat = sol["ground_spin_weights"]
            s_keys = (0, 1, 2, 3)
        elif s_low in ("excited", "exc"):
            evals_cm = sol["excited_evals_cm_inv"]
            sw_mat = sol["excited_spin_weights"]
            s_keys = (1, 2)
        else:
            raise ValueError(f"side must be 'ground' or 'excited', got {side!r}.")

        de_k = (evals_cm - float(evals_cm[0])) * INV_CM_TO_K
        # Shape: (N_T, N_levels)
        expo = np.minimum(700.0, de_k[None, :] / t_arr[:, None])
        boltz = np.exp(-expo)
        z_part = np.sum(boltz, axis=1, keepdims=True)
        p_lvl = boltz / z_part

        spin_pops: Dict[int, np.ndarray | float] = {}
        for sk in s_keys:
            p_s = p_lvl @ sw_mat[:, sk]
            spin_pops[sk] = float(p_s[0]) if scalar_in else p_s

        return {
            "side": s_low,
            "temperatures_K": float(t_arr[0]) if scalar_in else t_arr,
            "partition_function": float(z_part[0, 0]) if scalar_in else z_part.reshape(-1),
            "level_populations": p_lvl[0] if scalar_in else p_lvl,
            "spin_sector_populations": spin_pops,
        }

    def n_transitions(
        self,
        *,
        temperature_K: float = 4.2,
        medium: str = "air",
        min_weight: float = 1.0e-6,
        group_tol_cm_inv: float | None = 1.0e-4,
    ) -> List[Dict[str, Any]]:
        """
        Returns all `N`-line transitions between the excited and ground pair manifolds, reporting
        vacuum `cm^-1`, `meV`, `K`, explicit `medium` (`'air'` or `'vacuum'`) wavelength in `nm`,
        the total strength `transition_weight` and its two parts `delta_s0_weight` (exchange-induced,
        `Delta S = 0`) and `single_ion_weight` (`Delta S = 0, +-1`; zero for `single_ion_strength = 0`),
        and Boltzmann-weighted emission & absorption intensities (total strength) at `temperature_K`.
        `min_weight` applies to the total strength.

        When `group_tol_cm_inv` is set (default `1e-4 cm^-1`), degenerate `(M_S)` Zeeman/multiplet
        components at identical transition energy are summed into a single spectroscopic line.
        """
        sol = self.solve()
        eg = sol["ground_evals_cm_inv"]
        ee = sol["excited_evals_cm_inv"]
        gl = sol["ground_levels"]
        el = sol["excited_levels"]
        w_mat = sol["transition_weight_matrix"]
        w_ds0 = sol["delta_s0_weight_matrix"]
        w_si = sol["single_ion_weight_matrix"]

        p_gnd = np.asarray(self.thermal_populations(float(temperature_K), side="ground")["level_populations"])
        p_exc = np.asarray(self.thermal_populations(float(temperature_K), side="excited")["level_populations"])

        raw_lines: List[Dict[str, Any]] = []
        for f in range(ee.size):
            for i in range(eg.size):
                w_if = float(w_mat[i, f])
                if w_if < float(min_weight):
                    continue
                wn_cm = float(ee[f] - eg[i])
                if wn_cm <= 0.0:
                    continue
                raw_lines.append(
                    {
                        "ground_index": i,
                        "excited_index": f,
                        "ground_S": int(gl[i]["S_nearest"]),
                        "excited_S": int(el[f]["S_nearest"]),
                        "exciton_branch": str(el[f]["exciton_branch"]),
                        "kramers_parent": str(el[f]["kramers_parent"]),
                        "ground_label": str(gl[i]["label"]),
                        "excited_label": str(el[f]["label"]),
                        "energy_cm_inv": wn_cm,
                        "transition_weight": w_if,
                        "delta_s0_weight": float(w_ds0[i, f]),
                        "single_ion_weight": float(w_si[i, f]),
                        "emission_intensity": float(p_exc[f]) * w_if,
                        "absorption_intensity": float(p_gnd[i]) * w_if,
                    }
                )

        raw_lines.sort(key=lambda d: d["energy_cm_inv"])
        if group_tol_cm_inv is not None and float(group_tol_cm_inv) > 0.0 and raw_lines:
            tol = float(group_tol_cm_inv)
            grouped: List[Dict[str, Any]] = []
            for ln in raw_lines:
                if (
                    grouped
                    and abs(ln["energy_cm_inv"] - grouped[-1]["energy_cm_inv"]) <= tol
                    and ln["ground_S"] == grouped[-1]["ground_S"]
                    and ln["excited_S"] == grouped[-1]["excited_S"]
                    and ln["exciton_branch"] == grouped[-1]["exciton_branch"]
                ):
                    g_prev = grouped[-1]
                    w_tot = g_prev["transition_weight"] + ln["transition_weight"]
                    g_prev["energy_cm_inv"] = (
                        g_prev["energy_cm_inv"] * g_prev["transition_weight"]
                        + ln["energy_cm_inv"] * ln["transition_weight"]
                    ) / max(1.0e-30, w_tot)
                    g_prev["transition_weight"] = w_tot
                    g_prev["delta_s0_weight"] += ln["delta_s0_weight"]
                    g_prev["single_ion_weight"] += ln["single_ion_weight"]
                    g_prev["emission_intensity"] += ln["emission_intensity"]
                    g_prev["absorption_intensity"] += ln["absorption_intensity"]
                    g_prev["multiplicity"] += 1
                else:
                    entry = dict(ln)
                    entry["multiplicity"] = 1
                    grouped.append(entry)
            lines_use = grouped
        else:
            lines_use = [dict(ln, multiplicity=1) for ln in raw_lines]

        out: List[Dict[str, Any]] = []
        for ln in lines_use:
            wn = float(ln["energy_cm_inv"])
            lam_med = float(vacuum_cm_inv_to_wavelength_nm(wn, medium=medium))
            lam_vac = float(vacuum_cm_inv_to_wavelength_nm(wn, medium="vacuum"))
            ln["energy_meV"] = convert_energy(wn, "cm-1", "meV")
            ln["energy_K"] = wn * INV_CM_TO_K
            ln["wavelength_nm"] = lam_med
            ln["wavelength_medium"] = str(medium)
            ln["wavelength_vacuum_nm"] = lam_vac
            out.append(ln)
        return out

    def acceptor_thermal_factor_callable(
        self,
        *,
        allowed_spins: Sequence[int] = (1, 2),
        spin_weights: Mapping[int, float] | None = None,
        floor: float | str = 0.0,
        dynamic_params: bool = False,
        ignore_keys: Sequence[str] = (),
    ) -> Callable[[float, Mapping[str, float]], float]:
        r"""
        Returns a callable `f_acc(T_K, params) -> float` for `RateEquationEngine` (`F9`) and `F10`
        `acceptor_thermal_factor` hooks (§1.1 candidate (b)), evaluating the thermal occupancy of
        `\Delta S = 0`-accessible ground spin sectors (`S \in \{1, 2\}` by default) plus an optional
        SOC-enabled floor `floor` (`float` or parameter name in `params`):
            `f_acc(T) = floor + sum_{S} w_S P_{gnd, S}(T)` (or `(1 - floor) * sum_S w_S P_S + floor`
            when `spin_weights` are normalized to `<= 1`).
        This factor does not use `single_ion_strength`. If it is `> 0`, ground spins `S = 0` and `3` also
        absorb (`Delta S = +-1`); include them through `allowed_spins` or `spin_weights` if needed.
        """
        w_map: Dict[int, float] = (
            {int(k): float(v) for k, v in spin_weights.items()}
            if spin_weights is not None
            else {int(s): 1.0 for s in allowed_spins}
        )

        def _fn(t_k: float, prm: Mapping[str, float]) -> float:
            if isinstance(floor, str):
                if floor not in prm:
                    raise ValueError(
                        f"Named floor parameter {floor!r} not found in params "
                        f"(available keys: {sorted(prm.keys())})."
                    )
                fl_val = float(prm[floor])
            else:
                fl_val = float(floor)
            if dynamic_params:
                ignore = ((floor,) if isinstance(floor, str) else ()) + (
                    (ignore_keys,) if isinstance(ignore_keys, str) else tuple(ignore_keys)
                )
                mod = RubyPairModel(self.spec.with_dynamic_engine_updates(prm, ignore_keys=ignore))
            else:
                mod = self
            sp_pops = mod.thermal_populations(float(t_k), side="ground")["spin_sector_populations"]
            acc = sum(w_s * float(sp_pops.get(s_int, 0.0)) for s_int, w_s in w_map.items())
            return max(0.0, fl_val + (1.0 - fl_val) * acc if spin_weights is None else (fl_val + acc))

        return _fn

    def excited_partition_function_callable(
        self,
        *,
        normalize_at_zero_T: bool = True,
        group_tol_cm_inv: float = 1.0e-3,
        dynamic_params: bool = False,
        ignore_keys: Sequence[str] = (),
    ) -> Callable[[float, Mapping[str, float]], float]:
        r"""
        Returns a callable `z_exc(T_K, params) -> float` evaluating the excited-pair internal
        partition function `Z_{P*}(T) = sum_f exp(-(E_f* - E_0*) / (k_B T))`.

        When `normalize_at_zero_T=True` (default), divides by the lowest excited sublevel
        degeneracy `g_0* = count(E_f* - E_0* <= group_tol_cm_inv)` so `z_exc(T -> 0+) = 1.0`
        and `z_exc(T -> inf) = N_exc / g_0*`.
        """
        tol = float(group_tol_cm_inv)

        def _eval_mod(mod: "RubyPairModel", t_k: float) -> float:
            sol = mod.solve()
            evals_cm = sol["excited_evals_cm_inv"]
            rel_cm = evals_cm - float(evals_cm[0])
            z_raw = float(mod.thermal_populations(float(t_k), side="excited")["partition_function"])
            if not normalize_at_zero_T:
                return z_raw
            g0 = float(np.sum(rel_cm <= tol))
            return z_raw / max(1.0, g0)

        def _fn(t_k: float, prm: Mapping[str, float]) -> float:
            mod = (
                RubyPairModel(self.spec.with_dynamic_engine_updates(prm, ignore_keys=ignore_keys))
                if dynamic_params
                else self
            )
            return _eval_mod(mod, float(t_k))

        return _fn

    def excited_zpl_branching_callable(
        self,
        *,
        window_cm_inv: float = 2.0,
        weight_by_delta_s0: bool = True,
        dynamic_params: bool = False,
        ignore_keys: Sequence[str] = (),
    ) -> Callable[[float, Mapping[str, float]], float]:
        r"""
        Returns a callable `b_zpl(T_K, params) -> float` in `(0, 1]` giving the thermal fraction
        of excited-pair radiative emission originating within `window_cm_inv` above the lowest
        bright excited level. With `weight_by_delta_s0=True` each level is weighted by its total
        strength (exchange-induced plus single-ion part; the argument name predates the second part).
        """
        win = max(0.0, float(window_cm_inv))

        def _eval_mod(mod: "RubyPairModel", t_k: float) -> float:
            sol = mod.solve()
            ee = sol["excited_evals_cm_inv"]
            w_f = (
                np.sum(sol["transition_weight_matrix"], axis=0)
                if weight_by_delta_s0
                else np.ones(ee.size, dtype=np.float64)
            )
            bright = np.where(w_f > 1.0e-8)[0]
            e_bright_0 = float(ee[int(bright[0])]) if bright.size > 0 else float(ee[0])
            in_zpl = (ee - e_bright_0) <= win + 1.0e-12
            p_exc = np.asarray(mod.thermal_populations(float(t_k), side="excited")["level_populations"], dtype=np.float64)
            tot_w = float(np.sum(p_exc * w_f))
            if tot_w <= 1.0e-30:
                return 1.0
            zpl_w = float(np.sum(p_exc[in_zpl] * w_f[in_zpl]))
            return max(0.0, min(1.0, zpl_w / tot_w))

        def _fn(t_k: float, prm: Mapping[str, float]) -> float:
            mod = (
                RubyPairModel(self.spec.with_dynamic_engine_updates(prm, ignore_keys=ignore_keys))
                if dynamic_params
                else self
            )
            return _eval_mod(mod, float(t_k))

        return _fn

    def to_rate_engine_excited_manifold(
        self,
        *,
        base_energy_expr: str = "-D3",
        A_rad_per_s: float = 900.0,
        zpl_channel: str = "N2",
        hot_channel: str | None = None,
        zpl_window_cm_inv: float = 2.0,
        group_tol_cm_inv: float = 1.0e-3,
        energy_unit: str = "K",
    ) -> Dict[str, Dict[str, Any]]:
        """
        Exports the excited-pair manifold as a `RateEquationEngine` `levels[node]["manifold"]`
        dictionary, grouping degenerate levels within `group_tol_cm_inv` and optionally splitting
        narrow zero-phonon-line (`zpl_channel`) vs thermally excited (`hot_channel`) emission.

        When `hot_channel` is provided, per-level radiative rates are scaled proportionally to
        the total transition weights (`w_f = sum_g W_{g,f}`, exchange-induced plus single-ion part),
        normalized to the mean transition weight of the lowest thermally occupied cluster so that
        the low-temperature radiative rate equals `A_rad_per_s` (warning and falling back to the
        lowest bright cluster when the lowest cluster is optically dark, e.g. `2nn` at
        `single_ion_strength=0`). When `hot_channel is None`, all sublevels retain the uniform
        rate `A_rad_per_s` so the total manifold radiative rate remains identically `A_rad_per_s`.
        """
        sol = self.solve()
        ee = sol["excited_evals_cm_inv"]
        e0 = float(ee[0])
        rel_cm = ee - e0
        w_f = np.sum(sol["transition_weight_matrix"], axis=0)
        bright = np.where(w_f > 1.0e-8)[0]
        e_bright_0 = float(ee[int(bright[0])]) if bright.size > 0 else e0
        w_max = float(np.max(w_f)) if w_f.size > 0 else 0.0

        tol = max(0.0, float(group_tol_cm_inv))
        win = max(0.0, float(zpl_window_cm_inv))
        clusters: List[List[int]] = []
        for idx in range(ee.size):
            if not clusters or (float(rel_cm[idx]) - float(rel_cm[clusters[-1][0]])) > tol:
                clusters.append([idx])
            else:
                clusters[-1].append(idx)

        w_ref = 0.0
        if clusters:
            w_low = float(np.mean(w_f[clusters[0]]))
            if w_low > 1.0e-8:
                w_ref = w_low
            else:
                if hot_channel is not None and w_max > 1.0e-12:
                    warnings.warn(
                        "Lowest excited pair cluster is optically dark (w_f <= 1e-8); "
                        "normalizing hot-channel radiative rates to the lowest bright cluster.",
                        UserWarning,
                        stacklevel=2,
                    )
                for idxs_b in clusters:
                    wb = float(np.mean(w_f[idxs_b]))
                    if wb > 1.0e-8:
                        w_ref = wb
                        break
                if w_ref <= 1.0e-12:
                    w_ref = w_max

        cm_to_unit = float(convert_energy(1.0, "cm-1", energy_unit))
        manifold: Dict[str, Dict[str, Any]] = {}
        base_s = str(base_energy_expr).strip()
        for c_idx, idxs in enumerate(clusters):
            mean_rel_cm = float(np.mean(rel_cm[idxs]))
            mean_abs_cm = e0 + mean_rel_cm
            de_unit = mean_rel_cm * cm_to_unit
            e_expr: str = base_s if abs(de_unit) <= 1.0e-12 else f"({base_s}) + {de_unit:.8f}"
            em_ch = (
                str(zpl_channel)
                if (hot_channel is None or (mean_abs_cm - e_bright_0) <= win + 1.0e-12)
                else str(hot_channel)
            )
            if hot_channel is not None:
                a_lvl = float(A_rad_per_s) * (float(np.mean(w_f[idxs])) / w_ref) if w_ref > 1.0e-12 else 0.0
            else:
                a_lvl = float(A_rad_per_s)
            manifold[f"exc_{c_idx}"] = {
                "E": e_expr,
                "degeneracy": float(len(idxs)),
                "A_rad": a_lvl,
                "emits": em_ch,
            }
        return manifold

    def excited_thermodynamics(
        self,
        temperatures_K: float | Sequence[float] | np.ndarray,
        *,
        group_tol_cm_inv: float = 1.0e-3,
    ) -> Dict[str, Any]:
        """
        Computes excited-pair manifold thermodynamics (`Z_exc(T)`, normalized `Z_exc(T)/g_0*`,
        mean excitation energy, free energy, entropy, heat capacity, and spin-sector populations).
        """
        sol = self.solve()
        scalar_in = np.ndim(temperatures_K) == 0
        t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        tp = self.thermal_populations(t_arr, side="excited")
        ee = sol["excited_evals_cm_inv"]
        rel_cm = ee - float(ee[0])
        rel_k = rel_cm * INV_CM_TO_K
        g0 = max(1.0, float(np.sum(rel_cm <= float(group_tol_cm_inv))))
        p_lvl = np.asarray(tp["level_populations"], dtype=np.float64)
        z_arr = np.asarray(tp["partition_function"], dtype=np.float64)
        mean_e_k = p_lvl @ rel_k
        mean_e2_k = p_lvl @ (rel_k ** 2)
        var_e_k = np.maximum(0.0, mean_e2_k - mean_e_k ** 2)
        free_e_k = -t_arr * np.log(np.maximum(1.0e-300, z_arr))
        entropy_kb = np.log(np.maximum(1.0e-300, z_arr)) + mean_e_k / t_arr
        cv_kb = var_e_k / (t_arr ** 2)
        return {
            "temperatures_K": float(t_arr[0]) if scalar_in else t_arr,
            "partition_function": float(z_arr[0]) if scalar_in else z_arr,
            "normalized_partition_function": float(z_arr[0] / g0) if scalar_in else (z_arr / g0),
            "lowest_degeneracy": int(round(g0)),
            "level_populations": p_lvl[0] if scalar_in else p_lvl,
            "spin_sector_populations": {
                k: (float(np.asarray(v)[0]) if scalar_in else np.asarray(v))
                for k, v in tp["spin_sector_populations"].items()
            },
            "mean_rel_energy_K": float(mean_e_k[0]) if scalar_in else mean_e_k,
            "mean_rel_energy_cm_inv": float(mean_e_k[0] / INV_CM_TO_K) if scalar_in else (mean_e_k / INV_CM_TO_K),
            "free_energy_rel_K": float(free_e_k[0]) if scalar_in else free_e_k,
            "entropy_kB": float(entropy_kb[0]) if scalar_in else entropy_kb,
            "heat_capacity_kB": float(cv_kb[0]) if scalar_in else cv_kb,
        }

    def excited_zpl_transition_table(
        self,
        *,
        temperature_K: float = 4.2,
        window_cm_inv: float = 2.0,
        medium: str = "air",
        min_weight: float = 1.0e-6,
        group_tol_cm_inv: float | None = 1.0e-4,
    ) -> List[Dict[str, Any]]:
        """
        Returns the transitions originating within `window_cm_inv` above the lowest bright excited
        level (zero-phonon-line manifold), annotated with `is_zpl` and the total ZPL thermal
        branching fraction at `temperature_K`.
        """
        sol = self.solve()
        ee = sol["excited_evals_cm_inv"]
        w_f = np.sum(sol["transition_weight_matrix"], axis=0)
        bright = np.where(w_f > 1.0e-8)[0]
        e_bright_0 = float(ee[int(bright[0])]) if bright.size > 0 else float(ee[0])
        win = max(0.0, float(window_cm_inv))
        b_zpl = float(self.excited_zpl_branching_callable(window_cm_inv=win)(float(temperature_K), {}))
        lines = self.n_transitions(
            temperature_K=temperature_K,
            medium=medium,
            min_weight=min_weight,
            group_tol_cm_inv=group_tol_cm_inv,
        )
        out: List[Dict[str, Any]] = []
        for ln in lines:
            exc_idx = int(ln["excited_index"])
            if (float(ee[exc_idx]) - e_bright_0) <= win + 1.0e-12:
                entry = dict(ln)
                entry["is_zpl"] = True
                entry["zpl_branching_fraction"] = b_zpl
                out.append(entry)
        return out

    def to_electronic_manifolds(
        self,
        *,
        base_energy_expr: str = "-D3",
        A_rad_per_s: float = 900.0,
        zpl_channel: str = "N2",
        hot_channel: str | None = None,
        zpl_window_cm_inv: float = 2.0,
        group_tol_cm_inv: float = 1.0e-3,
        energy_unit: str = "K",
    ) -> Dict[str, Any]:
        """
        Exports both ground (`^4A_2 x ^4A_2`) and excited (`^2E x ^4A_2`) manifolds in
        `RateEquationEngine`-compatible form.
        """
        sol = self.solve()
        eg = sol["ground_evals_cm_inv"]
        gl = sol["ground_levels"]
        rel_g = eg - float(eg[0])
        tol = max(0.0, float(group_tol_cm_inv))
        g_clusters: List[List[int]] = []
        for idx in range(eg.size):
            if not g_clusters or (float(rel_g[idx]) - float(rel_g[g_clusters[-1][0]])) > tol:
                g_clusters.append([idx])
            else:
                g_clusters[-1].append(idx)
        cm_to_unit = float(convert_energy(1.0, "cm-1", energy_unit))
        g_manifold: Dict[str, Dict[str, Any]] = {}
        for c_idx, idxs in enumerate(g_clusters):
            g_manifold[f"gnd_{c_idx}"] = {
                "E": float(np.mean(rel_g[idxs])) * cm_to_unit,
                "degeneracy": float(len(idxs)),
                "S_nearest": int(gl[idxs[0]]["S_nearest"]),
            }
        exc_manifold = self.to_rate_engine_excited_manifold(
            base_energy_expr=base_energy_expr,
            A_rad_per_s=A_rad_per_s,
            zpl_channel=zpl_channel,
            hot_channel=hot_channel,
            zpl_window_cm_inv=zpl_window_cm_inv,
            group_tol_cm_inv=group_tol_cm_inv,
            energy_unit=energy_unit,
        )
        return {
            "pair_type": self.spec.pair_type,
            "energy_unit": str(energy_unit),
            "ground": g_manifold,
            "excited": exc_manifold,
        }

    def _match_line_or_level_label_cm_inv(self, label: str, *, temperature_K: float = 4.2) -> float:
        """
        Resolves a spectroscopic transition or ground-splitting label to vacuum wavenumber [`cm^-1`]
        for declarative fitting (`F6` `run_declarative_fit`).
        """
        sol = self.solve()
        gl = sol["ground_levels"]
        s = str(label).strip()
        s_low = s.lower()

        # Ground spin-sector average relative energies E_gnd(S) - E_gnd_min
        gnd_by_s: Dict[int, float] = {}
        for s_int in (0, 1, 2, 3):
            eb = [float(r["rel_energy_cm_inv"]) for r in gl if int(r["S_nearest"]) == s_int]
            if eb:
                gnd_by_s[s_int] = float(np.mean(eb))

        # 1) Explicit ground difference: e.g. "gnd(S=2)-gnd(S=1)"
        m_diff = re.match(r"^gnd\(s=([0-3])\)\s*-\s*gnd\(s=([0-3])\)$", s_low)
        if m_diff:
            return gnd_by_s[int(m_diff.group(1))] - gnd_by_s[int(m_diff.group(2))]

        # 2) Single ground multiplet relative energy: "gnd(S=2)"
        m_gnd = re.match(r"^gnd\(s=([0-3])\)$", s_low)
        if m_gnd:
            return gnd_by_s[int(m_gnd.group(1))]

        lines = self.n_transitions(temperature_K=temperature_K, medium="air", min_weight=1.0e-8)
        if not lines:
            raise ValueError(f"No allowed N-transitions found on pair {self.spec.pair_type!r}.")

        # 3) Main / centroid / N1 / N2 lowest-excited dominant emission line
        if s_low in ("n_main", "n_lowest", "n1", "n2", "n_centroid", "n1_c", "n2_c"):
            w_em = np.array([float(ln["emission_intensity"]) for ln in lines], dtype=np.float64)
            e_em = np.array([float(ln["energy_cm_inv"]) for ln in lines], dtype=np.float64)
            if float(np.sum(w_em)) > 1.0e-30:
                if "centroid" in s_low or s_low.endswith("_c"):
                    return float(np.sum(w_em * e_em) / np.sum(w_em))
                return float(lines[int(np.argmax(w_em))]["energy_cm_inv"])
            return float(lines[0]["energy_cm_inv"])

        # 4) Transition terminating on a specific ground S from lowest bright excited manifold:
        #    e.g. "N(gnd:S=2)", "N(S=2)", "N(exc:lowest -> gnd:S=1)", "N(exc:sym -> gnd:S=2)"
        m_tr = re.search(r"s\s*=\s*([0-3])", s_low)
        if m_tr:
            want_s = int(m_tr.group(1))
            want_branch: str | None = None
            if "antisym" in s_low:
                want_branch = "antisym"
            elif "sym" in s_low:
                want_branch = "sym"
            want_kr: str | None = None
            if "2abar" in s_low:
                want_kr = "2Abar"
            elif "ebar" in s_low:
                want_kr = "Ebar"

            cands = [
                ln
                for ln in lines
                if int(ln["ground_S"]) == want_s
                and (want_branch is None or ln["exciton_branch"] == want_branch)
                and (want_kr is None or ln["kramers_parent"] == want_kr)
            ]
            if not cands:
                raise KeyError(f"No N-transition matching label {label!r} on pair {self.spec.pair_type!r}.")
            if "high" in s_low:
                return float(max(cands, key=lambda d: d["energy_cm_inv"])["energy_cm_inv"])
            if "bright" in s_low or "em" in s_low or "low" in s_low:
                # Lowest-energy excited state with a line into `want_s`, strongest line first
                cands_sorted = sorted(cands, key=lambda d: (d["excited_index"], -d["transition_weight"]))
                return float(cands_sorted[0]["energy_cm_inv"])
            cands_sorted = sorted(cands, key=lambda d: (-d["emission_intensity"], d["excited_index"]))
            return float(cands_sorted[0]["energy_cm_inv"])

        raise KeyError(
            f"Unrecognized RubyPairModel label {label!r}; supported forms include "
            "'N_main', 'N1_c', 'N2_c', 'N(S=0)' to 'N(S=3)', 'N(sym,S=2)', 'gnd(S=2)', 'gnd(S=2)-gnd(S=1)'."
        )

    def predict_for_fit(
        self,
        x: Any,
        params: Mapping[str, float],
        *,
        observable: str | None = None,
        labels: Sequence[str] | None = None,
    ) -> np.ndarray:
        """
        Hook for `run_declarative_fit` (`F6`), supporting both spectroscopic level/transition-list
        datasets (`labels` in vacuum `cm^-1`) and temperature-swept datasets (`x = T_K`, predicting
        Boltzmann-weighted `N`-line emission centroids in `cm^-1` or air/vacuum `nm`).
        """
        mod = RubyPairModel(self.spec.with_updates(params, strict=False))
        t_ref = float(params.get("T_ref_K", 4.2))
        if labels is not None:
            return np.array(
                [mod._match_line_or_level_label_cm_inv(str(lb), temperature_K=t_ref) for lb in labels],
                dtype=np.float64,
            )

        t_arr = np.asarray(x, dtype=np.float64).reshape(-1)
        obs = str(observable or "primary_line_cm_inv").strip().lower()
        if obs in ("primary_line_cm_inv", "primary_line_nm_air", "primary_line_nm_vacuum"):
            wn0 = mod._match_line_or_level_label_cm_inv("N_main", temperature_K=t_ref)
            arr_cm = np.full(t_arr.shape, float(wn0), dtype=np.float64)
            if obs == "primary_line_cm_inv":
                return arr_cm
            med = "air" if "air" in obs else "vacuum"
            return np.asarray(vacuum_cm_inv_to_wavelength_nm(arr_cm, medium=med), dtype=np.float64)

        if obs in ("emission_centroid_cm_inv", "emission_centroid_nm_air", "emission_centroid_nm_vacuum"):
            sol = mod.solve()
            eg = sol["ground_evals_cm_inv"]
            ee = sol["excited_evals_cm_inv"]
            w_mat = sol["transition_weight_matrix"]
            wn_mat = ee[None, :] - eg[:, None]  # (16, n_exc)
            p_exc_all = np.asarray(mod.thermal_populations(t_arr, side="excited")["level_populations"])
            if p_exc_all.ndim == 1:
                p_exc_all = p_exc_all[None, :]
            # For each T: sum_{i,f} P_exc(f; T) W_{i,f} wn_{i,f} / sum_{i,f} P_exc(f; T) W_{i,f}
            w_per_f = np.sum(w_mat, axis=0)
            w_wn_per_f = np.sum(w_mat * wn_mat, axis=0)
            num = p_exc_all @ w_wn_per_f
            den = np.maximum(1.0e-30, p_exc_all @ w_per_f)
            cent_cm = num / den
            if obs == "emission_centroid_cm_inv":
                return cent_cm
            med = "air" if "air" in obs else "vacuum"
            return np.asarray(vacuum_cm_inv_to_wavelength_nm(cent_cm, medium=med), dtype=np.float64)

        if obs in ("p_gnd_s0", "p_gnd_s1", "p_gnd_s2", "p_gnd_s3"):
            s_want = int(obs[-1])
            return np.asarray(
                mod.thermal_populations(t_arr, side="ground")["spin_sector_populations"][s_want],
                dtype=np.float64,
            ).reshape(-1)

        raise ValueError(
            f"Unsupported RubyPairModel observable {observable!r}; expected 'emission_centroid_cm_inv', "
            "'emission_centroid_nm_air', 'emission_centroid_nm_vacuum', or 'P_gnd_S{0..3}'."
        )


class RubyPairRegistry:
    """
    Literature parameter presets for 1st–4th nearest-neighbor `Cr^3+–Cr^3+` pairs in ruby
    (`alpha-Al_2O_3:Cr^3+`, §4 F7), with explicit provenance and sign-convention tags (§3.2).
    """

    _PRESETS: Dict[str, RubyPairSpec] = {
        "1nn": RubyPairSpec(
            pair_type="1nn",
            J_cm_inv=240.0,
            j_cm_inv=-10.0,
            D1_cm_inv=-0.19,
            E0_cm_inv=14120.0,
            Delta_2E_cm_inv=29.0,
            J_a_cm_inv=135.0,
            J_b_cm_inv=0.0,
            J_c_cm_inv=0.0,
            V_res_cm_inv=-25.0,
            V_res_x_cm_inv=0.0,
            source="literature",
            reference="Kisliuk et al., Phys. Rev. 184, 367 (1969); Kaplyanskii & Przhevuskii (1967)",
            notes="1st-nn face-sharing pair along c-axis (r ~ 2.65 A, z_1 = 1); strong antiferromagnetic J > 0 (S=0 ground); J_b = 0 for exact B=0 TR symmetry.",
        ),
        "2nn": RubyPairSpec(
            pair_type="2nn",
            J_cm_inv=83.6,
            j_cm_inv=-9.7,
            D1_cm_inv=-0.19,
            E0_cm_inv=13686.5,
            Delta_2E_cm_inv=29.0,
            J_a_cm_inv=-26.0,
            J_b_cm_inv=0.0,
            J_c_cm_inv=-52.0,
            V_res_cm_inv=26.6,
            V_res_x_cm_inv=130.0,
            dipole_weight_sym=0.0,
            dipole_weight_antisym=2.0,
            single_ion_strength=1.0,
            source="empirical_fit_kisliuk_1969",
            reference=(
                "Kisliuk et al., Phys. Rev. 184, 367 (1969), Table III (ground J=83.6, j=-9.7 cm^-1; 4 K emission at "
                "745.2 nm to S=3 and 721.4 nm to S=1) and Table II (4 K absorption at 699.4 nm)"
            ),
            notes=(
                "2nd-nn edge-sharing pair (r ~ 2.79 A, z_2 = 3); antiferromagnetic J=83.6, j=-9.7 cm^-1 (S=0,1,2,3 at "
                "0, 146.65, 381.75, 588.9 cm^-1). The pair midpoint is an inversion centre: dipole weights (0, 2), so "
                "'antisym' levels emit only to S=3, 1 and 'sym' levels only to S=2, 0. Excited parameters chosen on "
                "Tables II and III, not unique: lowest level S*=2 (antisym, 5 states) at 14004.4-14004.8 cm^-1 above S=0, "
                "emitting at 745.2 nm (S=3) and 721.4 nm (S=1); mixed S*=1, 2 (sym) near 14096 cm^-1 (729.0 nm to S=2, "
                "709.2 nm to S=0); S*=1 (sym) at 14294 cm^-1 (699.4 nm to S=0). single_ion_strength = 1 is an "
                "assumption: the data fix neither it nor the intensity ratio 721.4/745.2. 716.1 nm to S=1 is 0.2 nm above the line "
                "of the paper (715.9 nm). Not reproduced: 728.2, 711.9, 702.4, 691.2, 686.5, 685.3, 685.2 nm. "
                "Lines at 77 K that the paper does not list: 723.9, 712.6, 735.7 nm."
            ),
        ),
        "3nn": RubyPairSpec(
            pair_type="3nn",
            J_cm_inv=11.60,
            j_cm_inv=0.12,
            D1_cm_inv=-0.19,
            E0_cm_inv=14256.22,
            Delta_2E_cm_inv=29.0,
            J_a_cm_inv=-56.23,
            J_b_cm_inv=0.0,
            J_c_cm_inv=6.39,
            Jz_exc_cm_inv=3.96,
            Dg_exc_cm_inv=0.97,
            V_res_cm_inv=-7.01,
            V_res_x_cm_inv=-28.69,
            source="empirical_fit_kisliuk_1969",
            reference="Powell et al., J. Appl. Phys. 37, 4973 (1966); Imbusch, Phys. Rev. 153, 326 (1967); Mollenauer & Schawlow, Phys. Rev. 168, 309 (1968); Kisliuk et al., Phys. Rev. 184, 367 (1969) Table I",
            notes=(
                "3rd-nn corner-sharing pair (r ~ 3.18 A, z_3 = 3), N1 (~704.06 nm air, 14199.4 cm^-1 vac) "
                "antiferromagnetic pair: ground S=0,1,2,3 at 0, 10.8, 33.2, 68.5 cm^-1; time-reversal-invariant "
                "excited manifold fitted to Kisliuk et al. (1969) Table I (lowest 5 states at 14233.39-14234.01 cm^-1, "
                "all S*=1 triplet levels within 0.70 cm^-1 of Table I; Dg_exc_cm_inv=0.97 is an effective fit value)."
            ),
        ),
        "4nn": RubyPairSpec(
            pair_type="4nn",
            J_cm_inv=-6.95,
            j_cm_inv=0.10,
            D1_cm_inv=-0.19,
            E0_cm_inv=14398.99,
            Delta_2E_cm_inv=29.0,
            J_a_cm_inv=27.99,
            J_b_cm_inv=0.0,
            J_c_cm_inv=-58.49,
            V_res_cm_inv=55.56,
            V_res_x_cm_inv=33.65,
            source="empirical_fit_kisliuk_1969",
            reference="Powell et al., J. Appl. Phys. 37, 4973 (1966); Imbusch, Phys. Rev. 153, 326 (1967); Mollenauer & Schawlow, Phys. Rev. 168, 309 (1968); Kisliuk et al., Phys. Rev. 184, 367 (1969) Table I",
            notes=(
                "4th-nn corner-sharing pair (r ~ 3.50 A, z_4 = 6); ferromagnetic J < 0 (S=3 ground), "
                "time-reversal-invariant excited manifold empirically fitted to Kisliuk et al. (1969) Table I "
                "(lowest S*=1 at 14299.2 cm^-1 transitioning at N2 = 700.89 nm air; S*=1 levels within <0.5 cm^-1 of Table I)."
            ),
        ),
    }

    _ALIASES: Dict[str, str] = {
        "n1": "3nn",
        "pair_n1": "3nn",
        "n2": "4nn",
        "pair_n2": "4nn",
    }

    @classmethod
    def list_presets(cls) -> Tuple[str, ...]:
        return tuple(cls._PRESETS.keys())

    @classmethod
    def has_preset(cls, name: str) -> bool:
        key = str(name).strip().lower()
        return key in cls._PRESETS or key in cls._ALIASES

    @classmethod
    def get_spec(cls, name: str, **overrides: Any) -> RubyPairSpec:
        key = str(name).strip().lower()
        key = cls._ALIASES.get(key, key)
        if key not in cls._PRESETS:
            raise KeyError(
                f"Unknown RubyPairRegistry preset {name!r}; available: {list(cls._PRESETS.keys())} (aliases: 'N1', 'N2')."
            )
        return cls._PRESETS[key].with_updates(overrides)

    @classmethod
    def get_model(cls, name: str, **overrides: Any) -> RubyPairModel:
        return RubyPairModel(cls.get_spec(name, **overrides))
