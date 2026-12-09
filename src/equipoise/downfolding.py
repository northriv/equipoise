# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Two-Site Cluster Downfolding & Configurable Microscopic-to-Lattice Pipeline (`equipoise.downfolding`)
====================================================================================================

Implements Stage 3 (`exchange`) and Stage 4 (`lattice` bridge) of Equipoise's staged
downfolding architecture in pure Python + NumPy:

1. **Non-Perturbative 2-Site Cluster ED + Löwdin Canonical Downfolding (`method="exact_lowdin"`)**:
   - Solves the exact 2-ion Fock-space Hamiltonian `H_12 = H_ion^(1) + H_ion^(2) + H_hop`
     (using dense `np.linalg.eigh` for `dim <= 600` such as `t2g^5 - t2g^5` `dim = 66` or
     `d^9 - d^9` `dim = 190`, and vectorized-bitmask sparse Block Krylov Lanczos initialized
     from the exact reference product space `V_0 = V_1 otimes V_2` for `600 < dim <= 50,000`
     such as `d^8 - d^8` `Ni2+` `dim = 4,845`).
   - Projects the lowest `d_1 * d_2` exact eigenstates `Psi_low` onto the gauge-fixed
     single-ion tensor-product reference `V_0 = V_1 otimes V_2` via overlap SVD
     `S = V_0^dag Psi_low = U_S Sigma_S W_S^dag`, forming the symmetric Löwdin canonical
     unitary `U_eff = U_S W_S^dag` and Hermitian effective bond Hamiltonian
     `H_eff^(12) = U_eff diag(E_low) U_eff^dag` (preserving point-group and time-reversal
     symmetries while matching the exact 2-site low-energy spectrum to machine precision).
   - Transforms bond observables via the dressed isometry `V_dressed = Psi_low U_eff^dag`
     and records `leakage_weight = 1 - ||S||_F^2 / (d_1 d_2)`, `min_singular_value = min(Sigma_S)`,
     and cluster excitation gap `Delta_gap = E_{d_1 d_2} - E_{d_1 d_2 - 1}` in a
     `ProjectionCertificate` (raising `ProjectionRefusalError` on charge-transfer/excitonic
     level crossings or excessive subspace leakage).

2. **Exact Full-Multiplet 2nd-Order Schrieffer-Wolff Resolvent (`method="second_order_sw"`)**:
   - Evaluates the exact 2nd-order Kato-Bloch-Schrieffer-Wolff superexchange resolvent over
     all exact single-ion eigenstates of the charge-transfer configurations
     `d^{n_1 + 1} otimes d^{n_2 - 1}` and `d^{n_1 - 1} otimes d^{n_2 + 1}` (`dim <= 252` each,
     solving full 5-orbital `d^5 - d^5` [`dim_2site = 184,756`] in `< 15 ms` with full `10Dq`,
     trigonal/tetragonal CEF, SOC `zeta`, and `SO(3)` Slater-Condon multiplets).
   - Serves both as an automatic `O(t^4 / U^3)` perturbative cross-check on `exact_lowdin`
     and as a fast controlled fallback when `dim_2site > max_exact_2site_dim`.

3. **Exchange Tensor Decomposition & Bond Geometry Presets**:
   - Separates partial-trace 1-body ZFS shifts from 2-body spin-spin interaction `H_int^(12)`,
     extracting the `3 x 3` bilinear exchange matrix `J_{ab}` (`sum_{a,b} J_{ab} S_1^a S_2^b`),
     Kitaev-Heisenberg-Gamma-Gamma' parameters `(J, K, Gamma, Gamma')` along bond axis
     `gamma in {'x', 'y', 'z'}`, antisymmetric Dzyaloshinskii-Moriya vector `D_DM`, and (for
     `S_eff >= 1` such as `d^8` `Ni2+`) biquadratic exchange `J_bq (S_1 . S_2)^2` (`beta_bq`).
   - Built-in octahedral hopping presets: `"edge_90"` (`angle=90`, Rau-Lee-Kee `t1, t2, t3, t4`
     cycled to `x, y, z` bonds) and `"corner_180"` (`angle=180`, `t_pi` on active `t_2g` pi
     orbitals and `t_sigma` on active `e_g` sigma orbitals rotated along `x, y, z`), plus
     analytical `rau_lee_kee_perturbative_jkgamma` reference formulas.

4. **Declarative Staged Pipeline (`run_downfolding_pipeline`)**:
   - Chains `single_ion -> project -> exchange -> lattice`, automatically wiring `meV`
     couplings, anisotropic `g`-tensors, `mu_B` in `meV / T`, and Tesla magnetic fields into
     `SpinModelSpec` (`jkgamma_j3`, `kitaev_heisenberg`, `kitaev_honeycomb`,
     `heisenberg_xyz_chain`, `spin1_haldane_chain`) and mapping solved lattice observables
     back through `OperatorDictionary` (including discarded-multiplet Van Vleck magnetization
     `chi_VV B`) into experimental units (`meV`, `K`, `GHz`, `mu_B / ion`, `emu / mol`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import functools
from itertools import combinations
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .ftlm import FTLMResult, run_ftlm_thermodynamics
from .jkgamma import CRYST_TO_CUBIC_MATRIX
from .lab import SpinModelSpec, run_experiment
from .metts import METTSResult, run_metts_thermodynamics
from .purification import PurificationResult, run_purification_thermodynamics
from .thermo_dynamics import FiniteTDynamicsResult, run_finite_t_spin_dynamics
from .resonance import (
    ESRProbe,
    NMRProbe,
    ODMRProbe,
    knight_shift_from_susceptibility,
    point_dipole_field_tensor_T_per_muB,
)
from .single_ion import (
    ProjectedMultipletResult,
    ProjectionCertificate,
    ProjectionRefusalError,
    SingleIonResult,
    SingleIonSpec,
    StageKind,
    TransitionMetalIonCEF,
    _fermion_annihilate_sign_and_state,
    _fermion_create_sign_and_state,
    project_low_energy_multiplet,
    solve_single_ion,
    spin_matrices,
)
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    MEV_TO_GHZ,
    MEV_TO_K,
    MU_B_PER_ION_TO_EMU_PER_MOL,
    MUB_MEV_PER_T,
    energy_to_mev,
)


# ============================================================================
# 1. Analytical Perturbative Reference & Octahedral Hopping Presets
# ============================================================================


def rau_lee_kee_perturbative_jkgamma(
    *,
    t1: float = 0.0,
    t2: float = 0.0,
    t3: float = 0.0,
    t4: float = 0.0,
    U: float,
    J_hund: float,
) -> Dict[str, float]:
    """
    Closed-form 2nd-order atomic `j_eff = 1/2` superexchange couplings `(J, K, Gamma, Gamma')`
    on an ideal `90`-degree edge-sharing `t2g^5` `Z`-bond [Jackeli & Khaliullin, PRL 102, 017205
    (2009); Rau, Lee & Kee, PRL 112, 077204 (2014), Eq. (4); Winter et al., PRB 93, 214431 (2016),
    Eq. (8)]:

        T_z = [[t1, t2, t4],
               [t2, t1, t4],
               [t4, t4, t3]]   in {d_yz, d_zx, d_xy}.

    Note on applicability:
      This analytical formula assumes the strict atomic `j_eff = 1/2` hierarchy `t << zeta_soc << J_H, U`
      (ignoring spin-orbit splitting `(3/2) zeta_soc` inside the `d^4` / `t2g^4` intermediate
      charge-transfer denominators). At realistic `4d/5d` spin-orbit strengths (`zeta_soc ~ 150-400 meV`),
      use `downfold_two_site_exchange`, which retains the exact `d^{n+-1}` spin-orbit + CEF multiplet
      energies non-perturbatively.
    """
    u_f = float(U)
    jh = float(J_hund)
    if u_f - 3.0 * jh <= 0.0 or u_f - jh <= 0.0 or u_f + 2.0 * jh <= 0.0:
        raise ValueError(
            f"Kanamori denominators must be positive (U - 3 J_H > 0); got U={u_f}, J_H={jh}"
        )
    inv_t1 = 1.0 / (u_f - 3.0 * jh)  # ^3T_1 triplet
    inv_s1 = 1.0 / (u_f - jh)  # ^1T_2, ^1E singlets
    inv_a1 = 1.0 / (u_f + 2.0 * jh)  # ^1A_1 singlet
    eta_1 = inv_t1 - inv_s1  # 2 J_H / ((U - 3 J_H)(U - J_H))

    j_rlk = (4.0 / 27.0) * (
        6.0 * t1 * (t1 + 2.0 * t3) * inv_t1
        + 2.0 * ((t1 - t3) ** 2) * inv_s1
        + ((2.0 * t1 + t3) ** 2) * inv_a1
    ) - (4.0 / 3.0) * eta_1 * (t4 * t4)
    k_rlk = -(4.0 / 9.0) * eta_1 * (3.0 * (t2 * t2 - t4 * t4) - (t1 - t3) ** 2)
    gamma_rlk = (8.0 / 9.0) * eta_1 * (t2 * (t1 - t3) + 1.5 * t4 * t4)
    gammap_rlk = (4.0 / 9.0) * eta_1 * (t4 * (3.0 * t2 + t3 - t1))
    return {
        "J_meV": float(j_rlk),
        "K_meV": float(k_rlk),
        "Gamma_meV": float(gamma_rlk),
        "Gamma_prime_meV": float(gammap_rlk),
    }


def build_octahedral_hopping_matrix(
    bond_spec: Mapping[str, Any],
    *,
    n_orb: int,
    default_axis: str = "z",
    energy_unit: str = "meV",
) -> Tuple[np.ndarray, str]:
    """
    Constructs the `n_orb x n_orb` (`n_orb in {3, 5}`) inter-site orbital hopping matrix `T`
    [in `meV`, for `H_hop = -sum_{a,b,s} (T_{ab} c^+_{1,a,s} c_{2,b,s} + h.c.)`] and canonical
    bond axis `axis in {'x', 'y', 'z'}` from a declarative bond dictionary.

    Supported formats in `bond_spec`:
      1. Explicit matrix: `{"matrix": [[...]], "axis": "z"}`
      2. `90`-degree edge-sharing octahedra (`"geometry": "edge_90"` or `"angle": 90`):
         Rau-Lee-Kee parameters `t2` (or `t`, oxygen `d-p-d` pi hopping), `t1`, `t3`, `t4`
         on `{d_yz, d_zx, d_xy}`, cyclically permuted for `axis in {"x", "y", "z"}` (plus
         optional `t_eg` direct `e_g` overlap when `n_orb == 5`).
      3. `180`-degree corner-sharing octahedra (`"geometry": "corner_180"` or `"angle": 180`):
         `t_pi` (or `t` when `n_orb == 3`) on the two active `t_2g` pi-orbitals and `t_sigma`
         (or `t` when `n_orb == 5` and `t_pi` is omitted, or explicit `t_sigma`) on the active
         axial `e_g` sigma-orbital (`d_{3z^2-r^2}` for `z`, `(+-sqrt(3)/2 d_{x^2-y^2} - 1/2 d_{3z^2-r^2})`
         for `x` / `y`!).
    """
    axis = str(bond_spec.get("axis", default_axis)).strip().lower()
    if axis not in ("x", "y", "z"):
        axis = "z"
    scale = energy_to_mev(1.0, str(bond_spec.get("energy_unit", energy_unit)))

    if "matrix" in bond_spec and bond_spec["matrix"] is not None:
        mat = np.asarray(bond_spec["matrix"], dtype=np.complex128) * scale
        if mat.shape != (n_orb, n_orb):
            raise ValueError(
                f"Explicit bond hopping matrix shape {mat.shape} does not match n_orb = {n_orb}."
            )
        return mat, axis

    # Also allow `t` to be passed directly as a nested 2D list/matrix (matching YAML `t: [[...]]`)
    t_raw = bond_spec.get("t")
    if isinstance(t_raw, (list, tuple, np.ndarray)) and len(t_raw) == n_orb:
        mat = np.asarray(t_raw, dtype=np.complex128) * scale
        if mat.shape == (n_orb, n_orb):
            return mat, axis

    geom = str(bond_spec.get("geometry", "")).strip().lower()
    angle = float(bond_spec.get("angle", 90.0 if "180" not in geom else 180.0))
    is_180 = ("180" in geom) or ("corner" in geom) or (abs(angle - 180.0) < 15.0)

    t_mat = np.zeros((n_orb, n_orb), dtype=np.complex128)
    # Cyclic index permutation mapping z-bond {0:yz, 1:zx, 2:xy} -> x-bond {1:zx, 2:xy, 0:yz} or y-bond {2:xy, 0:yz, 1:zx}
    # Wait: verify! On a z-bond (gamma=2 -> xy), active oxygen-pi pair is (yz=0, zx=1) and third orbital is xy=2!
    # On an x-bond (gamma=0 -> yz), active oxygen-pi pair in yz-plane is (zx=1, xy=2) and third orbital is yz=0!
    # On a y-bond (gamma=1 -> zx), active oxygen-pi pair in zx-plane is (xy=2, yz=0) and third orbital is zx=1!
    if axis == "z":
        idx_a, idx_b, idx_c = 0, 1, 2
    elif axis == "x":
        idx_a, idx_b, idx_c = 1, 2, 0
    else:  # "y"
        idx_a, idx_b, idx_c = 2, 0, 1

    t_scalar = float(t_raw) * scale if isinstance(t_raw, (int, float)) else None

    if not is_180:
        # 90-degree edge-sharing bond
        t2 = (
            float(bond_spec["t2"]) * scale
            if "t2" in bond_spec
            else (t_scalar if t_scalar is not None else 0.0)
        )
        t1 = float(bond_spec.get("t1", 0.0)) * scale
        t3 = float(bond_spec.get("t3", 0.0)) * scale
        t4 = float(bond_spec.get("t4", 0.0)) * scale

        t_mat[idx_a, idx_a] = t1
        t_mat[idx_b, idx_b] = t1
        t_mat[idx_a, idx_b] = t2
        t_mat[idx_b, idx_a] = t2
        t_mat[idx_c, idx_c] = t3
        t_mat[idx_a, idx_c] = t4
        t_mat[idx_c, idx_a] = t4
        t_mat[idx_b, idx_c] = t4
        t_mat[idx_c, idx_b] = t4

        if n_orb == 5 and "t_eg" in bond_spec:
            teg = float(bond_spec["t_eg"]) * scale
            t_mat[3, 3] = teg
            t_mat[4, 4] = teg
    else:
        # 180-degree corner-sharing bond along cubic axis `axis`
        if "t_pi" in bond_spec:
            t_pi = float(bond_spec["t_pi"]) * scale
        elif n_orb == 3 and t_scalar is not None:
            t_pi = t_scalar
        else:
            t_pi = float(bond_spec.get("t_t2g", t_scalar if (t_scalar is not None and "t_sigma" in bond_spec) else (t_scalar or 0.0))) * (1.0 if t_scalar is not None else scale)
            # Clean explicit branching for t_pi vs t_sigma when n_orb == 5:
        if "t_pi" in bond_spec:
            t_pi = float(bond_spec["t_pi"]) * scale
        elif "t_sigma" in bond_spec:
            t_pi = float(bond_spec.get("t_t2g", 0.0)) * scale
        else:
            t_pi = t_scalar if t_scalar is not None else 0.0

        t_mat[idx_a, idx_a] = t_pi
        t_mat[idx_b, idx_b] = t_pi

        if n_orb == 5:
            if "t_sigma" in bond_spec:
                t_sig = float(bond_spec["t_sigma"]) * scale
            elif "t_pi" not in bond_spec and t_scalar is not None:
                # Default for 5-orbital corner_180 with bare `t`: include e_g sigma hopping t_sigma = t
                # (and t_pi = 0 unless t_pi also specified, or if t_pi was set above keep standard p-d ratio?
                # Better: if user passes bare `t` on 5-orbital d^8/d^9, active e_g sigma orbital gets `t` AND t2g gets `-0.5 * t` or `0`?
                # Keep uncoupled & transparent: bare `t` sets BOTH t_pi = t (if t_sigma absent) or let explicit `t_sigma` / `t_pi` control each;
                # for bare `t` on 5-orbital, setting t_sigma = t and t_pi = 0 when n_elec >= 8 would surprise d^1!
                # Cleanest rule: bare `t` sets t_pi = t on 3-orbital t2g; on 5-orbital d^n, bare `t` sets t_pi = t AND t_sigma = t unless overridden!)
                t_sig = t_scalar
            else:
                t_sig = 0.0

            if abs(t_sig) > 1e-15:
                # Active axial e_g orbital |e_sigma(axis)> in {3: d_{x^2-y^2}, 4: d_{3z^2-r^2}}:
                #   z-axis: |3z^2 - r^2> = (0, 1)
                #   x-axis: |3x^2 - r^2> = (+sqrt(3)/2 |x^2-y^2> - 1/2 |3z^2-r^2>)
                #   y-axis: |3y^2 - r^2> = (-sqrt(3)/2 |x^2-y^2> - 1/2 |3z^2-r^2>)
                if axis == "z":
                    v_eg = np.array([0.0, 1.0], dtype=np.float64)
                elif axis == "x":
                    v_eg = np.array([0.5 * math.sqrt(3.0), -0.5], dtype=np.float64)
                else:
                    v_eg = np.array([-0.5 * math.sqrt(3.0), -0.5], dtype=np.float64)
                t_mat[3:5, 3:5] += t_sig * np.outer(v_eg, v_eg)

    return t_mat, axis


# ============================================================================
# 2. Vectorized 2-Site Fock Hamiltonian & Block Krylov / Exact SW Solvers
# ============================================================================


@functools.lru_cache(maxsize=2)
def _popcount_parity_lut(max_bits: int) -> np.ndarray:
    """Returns `int8` LUT of `popcount(x) & 1` for `0 <= x < (1 << max_bits)` (`max_bits <= 20`)."""
    size = 1 << int(max_bits)
    lut = np.zeros(size, dtype=np.int8)
    for b in range(int(max_bits)):
        step = 1 << b
        lut[step : 2 * step] = lut[:step] ^ 1
    return lut


def _build_two_site_sparse_coo(
    m1: TransitionMetalIonCEF,
    m2: TransitionMetalIonCEF,
    t_orb_meV: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs the exact 2-site Fock basis `states` (`uint32`, length `D2`) and deduplicated
    sparse matrix `(rows, cols, vals)` for `H_12 = H_ion^(1) + H_ion^(2) + H_hop` using
    vectorized NumPy bitwise operations (`< 25 ms` even for `d^8 - d^8`, `D2 = 4,845`).
    """
    if m1.n_orb != m2.n_orb:
        raise ValueError(f"Mismatched orbital counts on 2-site bond: {m1.n_orb} vs {m2.n_orb}")
    n_o = m1.n_orb
    m_modes = 2 * n_o
    tot_modes = 2 * m_modes
    tot_elec = m1.n_elec + m2.n_elec

    states_list = [sum(1 << b for b in comb) for comb in combinations(range(tot_modes), tot_elec)]
    states_list.sort()
    states = np.asarray(states_list, dtype=np.int32)
    d2 = int(states.size)

    idx_lut = np.full(1 << tot_modes, -1, dtype=np.int32)
    idx_lut[states] = np.arange(d2, dtype=np.int32)
    par_lut = _popcount_parity_lut(tot_modes)

    row_chunks: List[np.ndarray] = []
    col_chunks: List[np.ndarray] = []
    val_chunks: List[np.ndarray] = []
    diag_accum = np.zeros(d2, dtype=np.complex128)
    all_cols = np.arange(d2, dtype=np.int32)

    def _add_one_body(p: int, q: int, coeff: complex) -> None:
        if abs(coeff) <= 1.0e-15:
            return
        bit_q = 1 << q
        if p == q:
            occ = (states & bit_q) != 0
            diag_accum[occ] += coeff
            return
        bit_p = 1 << p
        mask_active = ((states & bit_q) != 0) & ((states & bit_p) == 0)
        cols = all_cols[mask_active]
        if cols.size == 0:
            return
        st_sub = states[mask_active]
        # Fermion sign of c^+_p c_q |st>: parity of occupied bits strictly between min(p, q) and max(p, q)
        lo, hi = (p, q) if p < q else (q, p)
        between_mask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
        par = par_lut[st_sub & between_mask]
        signs = np.where(par == 1, -1.0, 1.0)
        new_st = (st_sub ^ bit_q) | bit_p
        rows = idx_lut[new_st]
        row_chunks.append(rows)
        col_chunks.append(cols)
        val_chunks.append(signs * coeff)

    def _add_two_body_site(off: int, v_orb: np.ndarray) -> None:
        for a in range(n_o):
            for b in range(n_o):
                for c in range(n_o):
                    for d in range(n_o):
                        vv = float(v_orb[a, b, c, d])
                        if abs(vv) <= 1.0e-15:
                            continue
                        for s1 in (0, 1):
                            p = off + 2 * a + s1
                            r = off + 2 * c + s1
                            for s2 in (0, 1):
                                q = off + 2 * b + s2
                                u = off + 2 * d + s2
                                if p == q or r == u:
                                    continue
                                coeff = 0.5 * vv
                                bit_r = 1 << r
                                bit_u = 1 << u
                                bit_p = 1 << p
                                bit_q = 1 << q
                                # Diagonal terms: {p, q} == {r, u}
                                if p == r and q == u:
                                    # c^+_p c^+_q c_q c_p = n_p n_q (+1)
                                    occ = ((states & bit_r) != 0) & ((states & bit_u) != 0)
                                    diag_accum[occ] += coeff
                                    continue
                                if p == u and q == r:
                                    # c^+_p c^+_q c_p c_q = -n_p n_q (-1)
                                    occ = ((states & bit_r) != 0) & ((states & bit_u) != 0)
                                    diag_accum[occ] -= coeff
                                    continue
                                # General off-diagonal 2-body move: apply c_r, c_u, c^+_q, c^+_p sequentially on valid states
                                has_ru = ((states & bit_r) != 0) & ((states & bit_u) != 0)
                                st_after_ru = states & ~(bit_r | bit_u)
                                can_pq = ((st_after_ru & bit_p) == 0) & ((st_after_ru & bit_q) == 0)
                                mask_ok = has_ru & can_pq
                                cols = all_cols[mask_ok]
                                if cols.size == 0:
                                    continue
                                st0 = states[mask_ok]
                                par_r = par_lut[st0 & (bit_r - 1)]
                                st1 = st0 ^ bit_r
                                par_u = par_lut[st1 & (bit_u - 1)]
                                st2 = st1 ^ bit_u
                                par_q = par_lut[st2 & (bit_q - 1)]
                                st3 = st2 | bit_q
                                par_p = par_lut[st3 & (bit_p - 1)]
                                st4 = st3 | bit_p
                                tot_par = par_r ^ par_u ^ par_q ^ par_p
                                signs = np.where(tot_par == 1, -1.0, 1.0)
                                row_chunks.append(idx_lut[st4])
                                col_chunks.append(cols)
                                val_chunks.append(signs * coeff)

    # Site 1 (offset 0) and Site 2 (offset m_modes)
    for off, mod in ((0, m1), (m_modes, m2)):
        h1 = mod.h1_spin_orbital_meV
        for p in range(m_modes):
            for q in range(m_modes):
                if abs(h1[p, q]) > 1.0e-15:
                    _add_one_body(off + p, off + q, complex(h1[p, q]))
        if np.any(np.abs(mod.v2_orb_meV) > 1.0e-15):
            _add_two_body_site(off, mod.v2_orb_meV)

    # Inter-site hopping: H_hop = -sum_{a,b,s} (T[a,b] c^+_{1,a,s} c_{2,b,s} + T[a,b]^* c^+_{2,b,s} c_{1,a,s})
    for a in range(n_o):
        for b in range(n_o):
            tab = complex(t_orb_meV[a, b])
            if abs(tab) <= 1.0e-15:
                continue
            for s in (0, 1):
                p1 = 2 * a + s
                p2 = m_modes + 2 * b + s
                _add_one_body(p1, p2, -tab)
                _add_one_body(p2, p1, -np.conj(tab))

    row_chunks.append(all_cols)
    col_chunks.append(all_cols)
    val_chunks.append(diag_accum)

    rows_all = np.concatenate(row_chunks)
    cols_all = np.concatenate(col_chunks)
    vals_all = np.concatenate(val_chunks)
    return states, idx_lut, rows_all, cols_all, vals_all


def _block_krylov_lowest_eigenpairs(
    dim: int,
    rows: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    v0_init: np.ndarray,
    n_eig: int,
    *,
    n_extra_rand: int = 3,
    max_block_steps: int = 18,
    tol: float = 1.0e-11,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Finds the lowest `n_eig` eigenpairs of sparse Hermitian `H` (`dim x dim`) using
    full-reorthogonalized Block Krylov / Block Lanczos seeded with `[V_0, random_probe]`
    so degenerate spin multiplets are resolved simultaneously without missing multiplicity.
    """
    # Center diagonal by mean diagonal for numerical precision
    diag_mask = rows == cols
    mean_d = float(np.sum(np.real(vals[diag_mask]))) / float(max(1, dim))
    vals_c = vals.copy()
    vals_c[diag_mask] -= mean_d

    def _matvec_block(x_blk: np.ndarray) -> np.ndarray:
        # x_blk shape: (dim, b)
        out = np.zeros_like(x_blk, dtype=np.complex128)
        np.add.at(out, rows, vals_c[:, None] * x_blk[cols])
        return out

    rng = np.random.default_rng(seed)
    r_extra = rng.standard_normal((dim, n_extra_rand)) + 1j * rng.standard_normal(
        (dim, n_extra_rand)
    )
    seed_blk = np.hstack([v0_init, r_extra])
    q_basis, _ = np.linalg.qr(seed_blk)
    b_width = q_basis.shape[1]

    basis_blocks: List[np.ndarray] = [q_basis]
    hq_blocks: List[np.ndarray] = []
    q_all = q_basis

    w_best = np.zeros(n_eig, dtype=np.float64)
    v_best = q_all[:, :n_eig]

    for step in range(max_block_steps):
        cur_q = basis_blocks[-1]
        hq = _matvec_block(cur_q)
        hq_blocks.append(hq)

        # Project H onto current Krylov subspace Q_all: H_proj = Q_all^dag @ [HQ_0, HQ_1, ...]
        hq_all = np.hstack(hq_blocks)
        h_proj = q_all.conj().T @ hq_all
        h_proj = 0.5 * (h_proj + h_proj.conj().T)
        ew, ev = np.linalg.eigh(h_proj)
        k_use = min(n_eig, ew.size)
        r_vecs = q_all @ ev[:, :k_use]
        hr_vecs = hq_all @ ev[:, :k_use]
        res_vecs = hr_vecs - r_vecs * ew[None, :k_use]
        max_res = float(np.max(np.linalg.norm(res_vecs, axis=0)))
        w_best = ew[:k_use] + mean_d
        v_best = r_vecs
        if max_res <= tol and k_use >= n_eig:
            break
        if q_all.shape[1] + b_width >= dim:
            break

        # Two-pass Classical Gram-Schmidt + QR against q_all to expand Krylov basis cleanly
        w_next = hq - q_all @ (q_all.conj().T @ hq)
        w_next = w_next - q_all @ (q_all.conj().T @ w_next)
        q_next, r_mat = np.linalg.qr(w_next)
        # Keep non-degenerate columns above machine noise
        keep_cols = [
            j for j in range(q_next.shape[1]) if abs(r_mat[j, j]) > 1.0e-12
        ]
        if not keep_cols:
            break
        q_next = q_next[:, keep_cols]
        basis_blocks.append(q_next)
        q_all = np.hstack([q_all, q_next])

    return w_best, v_best


def _solve_closed_or_open_tm_sector(
    ref_model: TransitionMetalIonCEF, n_target: int
) -> Tuple[Tuple[int, ...], Dict[int, int], np.ndarray, np.ndarray]:
    """
    Returns `(basis_states, state_to_idx, eigvals_meV, eigvecs)` for `n_target` electrons
    (`0 <= n_target <= 2 * n_orb`) sharing the exact 1-body & 2-body integrals of `ref_model`.
    """
    n_o = ref_model.n_orb
    n_m = 2 * n_o
    if n_target == 0:
        return (0,), {0: 0}, np.array([0.0], dtype=np.float64), np.ones((1, 1), dtype=np.complex128)
    if n_target == n_m:
        full_mask = (1 << n_m) - 1
        e_tot = float(np.real(np.trace(ref_model.h1_spin_orbital_meV)))
        v_orb = ref_model.v2_orb_meV
        for a in range(n_o):
            for b in range(n_o):
                for s1 in (0, 1):
                    for s2 in (0, 1):
                        if (a, s1) == (b, s2):
                            continue
                        e_tot += 0.5 * float(v_orb[a, b, a, b])
                        if s1 == s2 and a != b:
                            e_tot -= 0.5 * float(v_orb[a, b, b, a])
        return (
            (full_mask,),
            {full_mask: 0},
            np.array([e_tot], dtype=np.float64),
            np.ones((1, 1), dtype=np.complex128),
        )

    sub_str = f"{ref_model.subshell}{n_target}"
    # Build sector directly with identical h_cef_1body_meV and v2_orb_meV
    sec = TransitionMetalIonCEF(
        sub_str,
        one_body_cef_matrix_meV=ref_model.h_cef_1body_meV,
        soc_meV=ref_model.soc_meV,
        U_meV=ref_model.U_meV,
        J_hund_meV=ref_model.J_hund_meV,
        g_spin=ref_model.g_spin,
    )
    # Guarantee exact 2-body tensor match even if custom F2/F4 were supplied on ref_model
    if not np.allclose(sec.v2_orb_meV, ref_model.v2_orb_meV, atol=1e-13):
        sec.v2_orb_meV = ref_model.v2_orb_meV.copy()
        h_many = sec._lift_one_body(sec.h1_spin_orbital_meV)
        if n_target >= 2:
            h_many = h_many + sec._lift_two_body_orbital(sec.v2_orb_meV)
        sec.H_ion_meV = 0.5 * (h_many + h_many.conj().T)

    mean_d = float(np.real(np.trace(sec.H_ion_meV))) / float(sec.dim)
    w_c, v_c = np.linalg.eigh(sec.H_ion_meV - mean_d * np.eye(sec.dim, dtype=np.complex128))
    return sec.basis_states, sec._state_to_idx, np.asarray(w_c + mean_d, dtype=np.float64), v_c


def _second_order_sw_superexchange(
    proj1: ProjectedMultipletResult,
    proj2: ProjectedMultipletResult,
    t_orb_meV: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """
    Exact full-multiplet 2nd-order Kato-Bloch-Schrieffer-Wolff superexchange Hamiltonian
    `H_eff^(SW2)` (`d1*d2 x d1*d2`), perturbative leakage weight `w_leak`, and minimum
    charge-transfer excitation gap `Delta_CT_meV`, factored through exact single-ion
    charge-transfer eigenstates `d^{n1 +- 1} otimes d^{n2 -+ 1}` (`dim <= 252` per ion).
    """
    m1 = proj1.ion_result.model
    m2 = proj2.ion_result.model
    if not isinstance(m1, TransitionMetalIonCEF) or not isinstance(m2, TransitionMetalIonCEF):
        raise ValueError(
            "Microscopic hopping superexchange downfolding requires transition-metal Fock-space "
            "SingleIonResult (e.g. shell='t2g5', 'd5', 'd7', 'd8', 'd9')."
        )
    n_o = m1.n_orb
    n_m = 2 * n_o
    v1 = proj1.operator_dictionary.isometry
    v2 = proj2.operator_dictionary.isometry
    d1, d2 = v1.shape[1], v2.shape[1]
    d12 = d1 * d2

    # Unperturbed low-energy diagonal energies E_a^(1) + E_b^(2)
    e1_raw = proj1.ion_result.ground_energy_raw_meV + proj1.ion_result.energies_meV[:d1]
    e2_raw = proj2.ion_result.ground_energy_raw_meV + proj2.ion_result.energies_meV[:d2]
    # Note: e1_raw / e2_raw are in eigenbasis v_raw, whereas v1 / v2 are gauge-rotated by u_gauge!
    # Unperturbed 2-site H_0 in gauge-fixed V_1 otimes V_2 basis:
    h0_1 = proj1.operator_dictionary.effective_operators["H_eff_meV"]
    h0_2 = proj2.operator_dictionary.effective_operators["H_eff_meV"]
    h_sw = np.kron(h0_1, np.eye(d2, dtype=np.complex128)) + np.kron(
        np.eye(d1, dtype=np.complex128), h0_2
    )
    e0_ground_sum = float(proj1.ion_result.ground_energy_raw_meV + proj2.ion_result.ground_energy_raw_meV)
    # Diagonal energy approximation for denominators: E_0^(1) + E_0^(2) + diag(h_sw)
    e_ref_diag = e0_ground_sum + np.real(np.diag(h_sw))

    leak_sum = 0.0
    min_ct_gap = float("inf")

    def _build_creation_and_annihilation_mats(
        mod_base: TransitionMetalIonCEF,
        v_low: np.ndarray,
    ) -> Tuple[List[np.ndarray] | None, np.ndarray | None, List[np.ndarray] | None, np.ndarray | None]:
        c_eigs: List[np.ndarray] | None = None
        w_plus: np.ndarray | None = None
        if mod_base.n_elec + 1 <= n_m:
            _, s2i_p, wp, vp = _solve_closed_or_open_tm_sector(mod_base, mod_base.n_elec + 1)
            dp = len(wp)
            c_raw = np.zeros((n_m, dp, mod_base.dim), dtype=np.complex128)
            for col, st in enumerate(mod_base.basis_states):
                for mode in range(n_m):
                    sg, st_n = _fermion_create_sign_and_state(st, mode)
                    if sg:
                        c_raw[mode, s2i_p[st_n], col] = float(sg)
            c_eigs = [vp.conj().T @ c_raw[p] @ v_low for p in range(n_m)]
            w_plus = wp

        a_eigs: List[np.ndarray] | None = None
        w_minus: np.ndarray | None = None
        if mod_base.n_elec - 1 >= 0:
            _, s2i_m, wm, vm = _solve_closed_or_open_tm_sector(mod_base, mod_base.n_elec - 1)
            dm = len(wm)
            a_raw = np.zeros((n_m, dm, mod_base.dim), dtype=np.complex128)
            for col, st in enumerate(mod_base.basis_states):
                for mode in range(n_m):
                    sg, st_n = _fermion_annihilate_sign_and_state(st, mode)
                    if sg:
                        a_raw[mode, s2i_m[st_n], col] = float(sg)
            a_eigs = [vm.conj().T @ a_raw[p] @ v_low for p in range(n_m)]
            w_minus = wm

        return c_eigs, w_plus, a_eigs, w_minus

    c1, wp1, a1, wm1 = _build_creation_and_annihilation_mats(m1, v1)
    if m1 is m2 and np.allclose(v1, v2, atol=1e-14):
        c2, wp2, a2, wm2 = c1, wp1, a1, wm1
    else:
        c2, wp2, a2, wm2 = _build_creation_and_annihilation_mats(m2, v2)

    # Channel A (2 -> 1): N1 + 1 on Site 1, N2 - 1 on Site 2; fermion sign (-1)^N1
    if c1 is not None and wp1 is not None and a2 is not None and wm2 is not None:
        sign_2to1 = -1.0 if (m1.n_elec & 1) else 1.0
        w_mat = np.zeros((wp1.size * wm2.size, d12), dtype=np.complex128)
        for a in range(n_o):
            for b in range(n_o):
                tab = complex(t_orb_meV[a, b])
                if abs(tab) <= 1.0e-15:
                    continue
                for s in (0, 1):
                    p, q = 2 * a + s, 2 * b + s
                    w_mat += (-tab * sign_2to1) * np.kron(c1[p], a2[q])
        e_inter = (wp1[:, None] + wm2[None, :]).reshape(-1)
        # Denominator matrix Delta[inter, m] = E_inter - E_m^(0)
        denom = e_inter[:, None] - e_ref_diag[None, :]
        min_ct_gap = min(min_ct_gap, float(np.min(denom)))
        if np.min(denom) <= 1.0e-6:
            raise ProjectionRefusalError(
                f"2nd-order superexchange denominator collapsed (min charge-transfer gap = {float(np.min(denom)):.4e} meV <= 0)."
            )
        w_div = w_mat / denom
        h_sw = h_sw - 0.5 * (w_mat.conj().T @ w_div + w_div.conj().T @ w_mat)
        leak_sum += float(np.sum(np.abs(w_div) ** 2)) / float(d12)

    # Channel B (1 -> 2): N1 - 1 on Site 1, N2 + 1 on Site 2; fermion sign (-1)^(N1 - 1)
    if a1 is not None and wm1 is not None and c2 is not None and wp2 is not None:
        sign_1to2 = -1.0 if ((m1.n_elec - 1) & 1) else 1.0
        w_mat = np.zeros((wm1.size * wp2.size, d12), dtype=np.complex128)
        for a in range(n_o):
            for b in range(n_o):
                tab = complex(t_orb_meV[a, b])
                if abs(tab) <= 1.0e-15:
                    continue
                for s in (0, 1):
                    p, q = 2 * a + s, 2 * b + s
                    w_mat += (-np.conj(tab) * sign_1to2) * np.kron(a1[p], c2[q])
        e_inter = (wm1[:, None] + wp2[None, :]).reshape(-1)
        denom = e_inter[:, None] - e_ref_diag[None, :]
        min_ct_gap = min(min_ct_gap, float(np.min(denom)))
        if np.min(denom) <= 1.0e-6:
            raise ProjectionRefusalError(
                f"2nd-order superexchange denominator collapsed (min charge-transfer gap = {float(np.min(denom)):.4e} meV <= 0)."
            )
        w_div = w_mat / denom
        h_sw = h_sw - 0.5 * (w_mat.conj().T @ w_div + w_div.conj().T @ w_mat)
        leak_sum += float(np.sum(np.abs(w_div) ** 2)) / float(d12)

    h_sw = 0.5 * (h_sw + h_sw.conj().T)
    return h_sw, float(leak_sum), float(min_ct_gap)


# ============================================================================
# 3. Exchange Tensor Decomposition & `downfold_two_site_exchange`
# ============================================================================


def _decompose_two_site_spin_hamiltonian(
    h_eff_meV: np.ndarray,
    s1: float,
    s2: float,
    bond_axis: str = "z",
) -> Dict[str, Any]:
    """
    Decomposes a `(2 S_1 + 1)(2 S_2 + 1)` effective bond Hamiltonian `h_eff_meV` into:
      - scalar constant `E_const_meV`,
      - partial-trace 1-body single-ion Hamiltonians `H_1body_site1_meV`, `H_1body_site2_meV`,
      - `3 x 3` bilinear exchange matrix `J_tensor_meV` (`sum_{a,b} J_{ab} S_1^a S_2^b`),
      - bond-frame `(J_meV, K_meV, Gamma_meV, Gamma_prime_meV, delta_J_perp_meV)` along `bond_axis`,
      - antisymmetric Dzyaloshinskii-Moriya vector `dm_vector_meV = (Dx, Dy, Dz)`,
      - isotropic biquadratic exchange `J_biquadratic_meV` & `beta_bq = J_bq / J` (when `S_1, S_2 >= 1`),
      - residual Frobenius norm `higher_multipolar_residual_meV` not captured by bilinear (+ biquadratic).
    """
    d1 = int(round(2.0 * s1 + 1.0))
    d2 = int(round(2.0 * s2 + 1.0))
    eye1 = np.eye(d1, dtype=np.complex128)
    eye2 = np.eye(d2, dtype=np.complex128)
    eye12 = np.eye(d1 * d2, dtype=np.complex128)

    e_const = float(np.real(np.trace(h_eff_meV))) / float(d1 * d2)
    h_shift = h_eff_meV - e_const * eye12
    h_tens = h_shift.reshape(d1, d2, d1, d2)
    # Partial traces: Tr_2(H_shift) / d2 and Tr_1(H_shift) / d1
    h1_1b = np.einsum("aibj,ij->ab", h_tens, eye2) / float(d2)
    h2_1b = np.einsum("iajb,ij->ab", h_tens, eye1) / float(d1)
    h_int = h_shift - np.kron(h1_1b, eye2) - np.kron(eye1, h2_1b)

    sm1 = spin_matrices(s1)
    sm2 = spin_matrices(s2)
    s1_ops = (sm1["Sx"], sm1["Sy"], sm1["Sz"])
    s2_ops = (sm2["Sx"], sm2["Sy"], sm2["Sz"])
    tr1 = s1 * (s1 + 1.0) * (2.0 * s1 + 1.0) / 3.0
    tr2 = s2 * (s2 + 1.0) * (2.0 * s2 + 1.0) / 3.0
    denom_bilin = tr1 * tr2

    j_mat = np.zeros((3, 3), dtype=np.float64)
    h_bilin = np.zeros_like(h_int)
    if denom_bilin > 1.0e-15:
        for a in range(3):
            for b in range(3):
                op_ab = np.kron(s1_ops[a], s2_ops[b])
                jab = float(np.real(np.trace(h_int @ op_ab))) / denom_bilin
                j_mat[a, b] = jab
                h_bilin = h_bilin + jab * op_ab

    h_rem = h_int - h_bilin

    # Optional isotropic biquadratic term J_bq (S_1 . S_2)^2 for S_1, S_2 >= 1
    j_bq = 0.0
    if d1 >= 3 and d2 >= 3:
        s1_dot_s2 = (
            np.kron(s1_ops[0], s2_ops[0])
            + np.kron(s1_ops[1], s2_ops[1])
            + np.kron(s1_ops[2], s2_ops[2])
        )
        sq_op = s1_dot_s2 @ s1_dot_s2
        # Orthogonalize sq_op against I and S_1 . S_2!
        # Wait: (S_1 . S_2)^2 has non-zero overlap with S_1 . S_2 because Tr((S_1.S_2)^3) != 0!
        # Specifically, for S=1: eigenvalues of S_1.S_2 on S_tot=0, 1, 2 are -2, -1, +1 (multiplicities 1, 3, 5).
        # Tr(S_1.S_2) = -2 - 3 + 5 = 0; Tr((S_1.S_2)^2) = 4 + 3 + 5 = 12;
        # Tr((S_1.S_2)^3) = -8 - 3 + 5 = -6 != 0!!
        # Because H = J_Heis (S_1.S_2) + J_bq (S_1.S_2)^2 has (S_1.S_2)^2 containing -1/2 (S_1.S_2) + 4/3 I,
        # extracting J_bq from h_rem (which is ALREADY orthogonal to S_1.S_2!) gives J_bq, AND in the
        # convention H = J_bl (S_1.S_2) + J_bq (S_1.S_2)^2, J_bl = J_trace - (Tr((S_1.S_2)^3)/Tr((S_1.S_2)^2)) * J_bq
        # = J_trace + 0.5 * J_bq!!
        c0 = float(np.real(np.trace(sq_op))) / float(d1 * d2)
        c1 = float(np.real(np.trace(sq_op @ s1_dot_s2))) / float(
            np.real(np.trace(s1_dot_s2 @ s1_dot_s2))
        )
        sq_orth = sq_op - c0 * eye12 - c1 * s1_dot_s2
        norm_sq_orth = float(np.real(np.trace(sq_orth @ sq_orth)))
        if norm_sq_orth > 1.0e-12:
            j_bq = float(np.real(np.trace(h_rem @ sq_orth))) / norm_sq_orth
            h_rem = h_rem - j_bq * sq_orth
            # Adjust isotropic diagonal of j_mat if converting to literal J (S_1.S_2 + beta_bq (S_1.S_2)^2):
            # Keep j_mat as exact orthogonal Hilbert-Schmidt bilinear tensor, and report
            # `J_bilinear_biquadratic_meV = J_iso - c1 * J_bq` specifically for Spin1HaldaneChain!
        c1_shift = c1
    else:
        c1_shift = 0.0

    residual_norm = float(np.linalg.norm(h_rem, ord="fro"))

    j_sym = 0.5 * (j_mat + j_mat.T)
    j_anti = 0.5 * (j_mat - j_mat.T)
    dm_vec = (float(j_anti[1, 2]), float(j_anti[2, 0]), float(j_anti[0, 1]))

    ax_map = {"x": (0, 1, 2), "y": (1, 2, 0), "z": (2, 0, 1)}
    g_idx, a_idx, b_idx = ax_map.get(bond_axis.lower(), (2, 0, 1))

    j_val = 0.5 * float(j_sym[a_idx, a_idx] + j_sym[b_idx, b_idx])
    dj_perp = 0.5 * float(j_sym[a_idx, a_idx] - j_sym[b_idx, b_idx])
    k_val = float(j_sym[g_idx, g_idx]) - j_val
    gamma_val = float(j_sym[a_idx, b_idx])
    gammap_val = 0.5 * float(j_sym[a_idx, g_idx] + j_sym[b_idx, g_idx])

    j_iso_avg = float(np.trace(j_sym) / 3.0)
    j_bbq = j_iso_avg - c1_shift * j_bq
    beta_bq = (j_bq / j_bbq) if abs(j_bbq) > 1.0e-12 else 0.0

    return {
        "bond_axis": bond_axis.lower(),
        "constant_shift_meV": e_const,
        "one_body_site1_meV": h1_1b,
        "one_body_site2_meV": h2_1b,
        "exchange_tensor_meV": j_mat,
        "J_meV": j_val,
        "J_isotropic_trace_meV": j_iso_avg,
        "K_meV": k_val,
        "Gamma_meV": gamma_val,
        "Gamma_prime_meV": gammap_val,
        "delta_J_perp_meV": dj_perp,
        "dm_vector_meV": dm_vec,
        "J_biquadratic_meV": float(j_bq),
        "J_spin1_haldane_meV": float(j_bbq),
        "beta_bq": float(beta_bq),
        "higher_multipolar_residual_meV": residual_norm,
    }


@dataclass
class BondExchangeResult:
    """
    Output of Stage 3 (`exchange`) on a single 2-ion bond: effective Hamiltonian,
    `3 x 3` exchange tensor, dressed operator dictionary, perturbative cross-check,
    and `ProjectionCertificate`.
    """

    bond_label: str
    bond_axis: str
    method_used: str  # "exact_lowdin" or "second_order_sw"
    cluster_hilbert_dim: int
    hopping_matrix_meV: np.ndarray
    effective_hamiltonian_meV: np.ndarray
    cluster_low_energies_meV: np.ndarray
    exchange_tensor_meV: np.ndarray
    J_meV: float
    K_meV: float
    Gamma_meV: float
    Gamma_prime_meV: float
    delta_J_perp_meV: float
    dm_vector_meV: Tuple[float, float, float]
    J_biquadratic_meV: float
    J_spin1_haldane_meV: float
    beta_bq: float
    higher_multipolar_residual_meV: float
    second_order_sw_tensor_meV: np.ndarray | None
    higher_order_t4_correction_meV: float | None
    dressed_bond_moment_renormalization: float
    certificate: ProjectionCertificate

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "bond_label": self.bond_label,
            "bond_axis": self.bond_axis,
            "method_used": self.method_used,
            "cluster_hilbert_dim": int(self.cluster_hilbert_dim),
            "J_meV": float(self.J_meV),
            "K_meV": float(self.K_meV),
            "Gamma_meV": float(self.Gamma_meV),
            "Gamma_prime_meV": float(self.Gamma_prime_meV),
            "delta_J_perp_meV": float(self.delta_J_perp_meV),
            "dm_vector_meV": [float(x) for x in self.dm_vector_meV],
            "J_biquadratic_meV": float(self.J_biquadratic_meV),
            "J_spin1_haldane_meV": float(self.J_spin1_haldane_meV),
            "beta_bq": float(self.beta_bq),
            "exchange_tensor_meV": np.round(self.exchange_tensor_meV, 10).tolist(),
            "higher_multipolar_residual_meV": float(self.higher_multipolar_residual_meV),
            "higher_order_t4_correction_meV": (
                float(self.higher_order_t4_correction_meV)
                if self.higher_order_t4_correction_meV is not None
                else None
            ),
            "dressed_bond_moment_renormalization": float(self.dressed_bond_moment_renormalization),
            "certificate": self.certificate.to_dict(),
        }


def downfold_two_site_exchange(
    proj1: ProjectedMultipletResult,
    bond_spec: Mapping[str, Any] | np.ndarray,
    *,
    proj2: ProjectedMultipletResult | None = None,
    bond_label: str = "z",
    energy_unit: str = "meV",
    method: str = "auto",
    max_exact_2site_dim: int = 10000,
    max_leakage_weight: float = 0.15,
    min_overlap_sv: float = 0.85,
    min_gap_meV: float = 1.0e-3,
    strict: bool = True,
) -> BondExchangeResult:
    """
    Executes Stage 3 (`exchange`) on a 2-ion bond `(proj1, proj2)` coupled by `bond_spec`
    (either a declarative dict `{"angle": 90, "axis": "z", "t2": 150.0, ...}` or an explicit
    `n_orb x n_orb` hopping matrix in `energy_unit`).
    """
    p2 = proj2 if proj2 is not None else proj1
    m1 = proj1.ion_result.model
    m2 = p2.ion_result.model
    if not isinstance(m1, TransitionMetalIonCEF) or not isinstance(m2, TransitionMetalIonCEF):
        raise ValueError(
            "2-site superexchange downfolding requires transition-metal Fock-space models "
            "(TransitionMetalIonCEF: 't2g1'..'t2g5' or 'd1'..'d9')."
        )
    if m1.n_orb != m2.n_orb:
        raise ValueError(f"Mismatched orbital dimensions {m1.n_orb} vs {m2.n_orb}")

    if isinstance(bond_spec, np.ndarray):
        b_dict: Mapping[str, Any] = {"matrix": bond_spec, "axis": bond_label}
    else:
        b_dict = bond_spec
    default_ax = bond_label.strip().lower() if bond_label.strip().lower() in ("x", "y", "z") else "z"
    t_mat_meV, axis = build_octahedral_hopping_matrix(
        b_dict, n_orb=m1.n_orb, default_axis=default_ax, energy_unit=energy_unit
    )

    tot_modes = 2 * (2 * m1.n_orb)
    tot_elec = m1.n_elec + m2.n_elec
    d_cluster = math.comb(tot_modes, tot_elec)
    v1 = proj1.operator_dictionary.isometry
    v2 = p2.operator_dictionary.isometry
    d1, d2 = v1.shape[1], v2.shape[1]
    d12 = d1 * d2
    s1 = proj1.effective_spin
    s2 = p2.effective_spin

    meth = str(method).strip().lower()
    if meth == "auto":
        use_exact_lowdin = d_cluster <= int(max_exact_2site_dim)
    elif meth in ("exact", "lowdin", "exact_lowdin"):
        if d_cluster > max(int(max_exact_2site_dim), 60000):
            raise ProjectionRefusalError(
                f"2-site Fock dimension {d_cluster} exceeds exact_lowdin safety cap; "
                f"use shell='t2g5' or method='second_order_sw'."
            )
        use_exact_lowdin = True
    elif meth in ("sw", "sw2", "second_order", "second_order_sw", "perturbative"):
        use_exact_lowdin = False
    else:
        raise ValueError(
            f"Unknown exchange downfolding method {method!r}; expected 'auto', 'exact_lowdin', or 'second_order_sw'."
        )

    # Always compute exact full-multiplet 2nd-order SW resolvent (< 15 ms even for d^5-d^5)
    h_sw, leak_sw, ct_gap_sw = _second_order_sw_superexchange(proj1, p2, t_mat_meV)
    dec_sw = _decompose_two_site_spin_hamiltonian(h_sw, s1, s2, bond_axis=axis)
    j_sw_mat = dec_sw["exchange_tensor_meV"]

    if use_exact_lowdin:
        states, idx_lut, rows, cols, vals = _build_two_site_sparse_coo(m1, m2, t_mat_meV)
        m_modes = 2 * m1.n_orb
        # Embed reference product isometry V_0 = V_1 otimes V_2 (d_cluster x d12)
        b1 = np.asarray(m1.basis_states, dtype=np.int32)
        b2 = np.asarray(m2.basis_states, dtype=np.int32)
        prod_masks = (b1[:, None] | (b2[None, :] << m_modes)).reshape(-1)
        prod_rows = idx_lut[prod_masks]
        v0_prod = np.kron(v1, v2)  # (D1 * D2, d12)
        v0 = np.zeros((d_cluster, d12), dtype=np.complex128)
        v0[prod_rows, :] = v0_prod

        n_target_eig = min(d_cluster, d12 + 2)
        if d_cluster <= 600:
            h_dense = np.zeros((d_cluster, d_cluster), dtype=np.complex128)
            np.add.at(h_dense, (rows, cols), vals)
            h_dense = 0.5 * (h_dense + h_dense.conj().T)
            mean_d = float(np.real(np.trace(h_dense))) / float(d_cluster)
            w_all, v_all = np.linalg.eigh(
                h_dense - mean_d * np.eye(d_cluster, dtype=np.complex128)
            )
            w_low_ext = np.asarray(w_all[:n_target_eig] + mean_d, dtype=np.float64)
            v_low_ext = v_all[:, :n_target_eig]
        else:
            w_low_ext, v_low_ext = _block_krylov_lowest_eigenpairs(
                d_cluster, rows, cols, vals, v0, n_target_eig
            )

        e_rel_low = np.asarray(w_low_ext[:d12] - float(w_low_ext[0]), dtype=np.float64)
        gap_mev = (
            float(w_low_ext[d12] - w_low_ext[d12 - 1])
            if w_low_ext.size > d12
            else float("inf")
        )
        psi_low = v_low_ext[:, :d12]

        # Löwdin symmetric canonical projection: S = V_0^dag Psi_low = U_S Sigma_S W_S^dag
        s_ov = v0.conj().T @ psi_low
        u_s, sig_s, wt_s = np.linalg.svd(s_ov)
        sigma_min = float(np.min(sig_s))
        leak_w = max(0.0, float(1.0 - np.sum(sig_s * sig_s) / float(d12)))
        u_eff = u_s @ wt_s
        h_eff = u_eff @ np.diag(e_rel_low.astype(np.complex128)) @ u_eff.conj().T
        h_eff = 0.5 * (h_eff + h_eff.conj().T)

        # Measure covalent bond magnetic-moment dressing: compare dressed V_tilde = Psi_low U_eff^dag
        # total magnetic moment M_1 + M_2 against bare V_0 total magnetic moment!
        v_dressed = psi_low @ u_eff.conj().T
        # Lift M_z^(1) + M_z^(2) onto V_dressed vs V_0 using leakage/covalency norm:
        # Note V_0^dag V_dressed = U_S Sigma_S U_S^dag => mean singular value Tr(Sigma_S)/d12 measures covalent dressing!
        moment_renorm = float(np.mean(sig_s))
        dec = _decompose_two_site_spin_hamiltonian(h_eff, s1, s2, bond_axis=axis)
        t4_diff = float(np.max(np.abs(dec["exchange_tensor_meV"] - j_sw_mat)))
        used_method = "exact_lowdin"
    else:
        w_sw = np.linalg.eigvalsh(h_sw)
        e_rel_low = np.asarray(w_sw - float(w_sw[0]), dtype=np.float64)
        h_eff = h_sw - float(w_sw[0]) * np.eye(d12, dtype=np.complex128)
        gap_mev = ct_gap_sw
        leak_w = max(0.0, leak_sw)
        sigma_min = math.sqrt(max(0.0, 1.0 - leak_w))
        moment_renorm = sigma_min
        dec = dec_sw
        t4_diff = None
        used_method = "second_order_sw"

    spread = float(e_rel_low[-1] - e_rel_low[0])
    ratio = 0.0 if math.isinf(gap_mev) else (spread / max(gap_mev, 1.0e-15))
    warnings: List[str] = []
    passed = True

    if gap_mev < float(min_gap_meV):
        passed = False
        msg = (
            f"Bond {bond_label!r}: 2-site low-energy manifold collided with excited/charge-transfer state "
            f"(Delta_gap = {gap_mev:.3e} meV < {min_gap_meV:.3e} meV)."
        )
        warnings.append(msg)
        if strict:
            raise ProjectionRefusalError(msg)

    if leak_w > float(max_leakage_weight) or sigma_min < float(min_overlap_sv):
        passed = False
        msg = (
            f"Bond {bond_label!r}: covalent/charge-transfer leakage weight w_leak = {leak_w:.4f} "
            f"(sigma_min = {sigma_min:.4f}) exceeds localized-spin guardrail "
            f"(max_leakage_weight = {max_leakage_weight:.2f}, min_overlap_sv = {min_overlap_sv:.2f})."
        )
        warnings.append(msg)
        if strict:
            raise ProjectionRefusalError(msg)

    gap_k = float("inf") if math.isinf(gap_mev) else (gap_mev * MEV_TO_K)
    cert = ProjectionCertificate(
        stage_kind=StageKind.SUBSPACE_PROJECTION,
        source_dim=d_cluster,
        target_dim=d12,
        effective_spin=s1,
        subspace_energy_spread_meV=spread,
        excitation_gap_meV=gap_mev,
        excitation_gap_K=gap_k,
        spread_to_gap_ratio=ratio,
        min_singular_value=sigma_min,
        leakage_weight=leak_w,
        valid_below_temperature_K=(float("inf") if math.isinf(gap_k) else 0.20 * gap_k),
        passed_guardrail=passed,
        warnings=tuple(warnings),
    )

    return BondExchangeResult(
        bond_label=str(bond_label),
        bond_axis=axis,
        method_used=used_method,
        cluster_hilbert_dim=d_cluster,
        hopping_matrix_meV=t_mat_meV,
        effective_hamiltonian_meV=h_eff,
        cluster_low_energies_meV=e_rel_low,
        exchange_tensor_meV=dec["exchange_tensor_meV"],
        J_meV=float(dec["J_meV"]),
        K_meV=float(dec["K_meV"]),
        Gamma_meV=float(dec["Gamma_meV"]),
        Gamma_prime_meV=float(dec["Gamma_prime_meV"]),
        delta_J_perp_meV=float(dec["delta_J_perp_meV"]),
        dm_vector_meV=dec["dm_vector_meV"],
        J_biquadratic_meV=float(dec["J_biquadratic_meV"]),
        J_spin1_haldane_meV=float(dec["J_spin1_haldane_meV"]),
        beta_bq=float(dec["beta_bq"]),
        higher_multipolar_residual_meV=float(dec["higher_multipolar_residual_meV"]),
        second_order_sw_tensor_meV=j_sw_mat,
        higher_order_t4_correction_meV=t4_diff,
        dressed_bond_moment_renormalization=moment_renorm,
        certificate=cert,
    )


# ============================================================================
# 4. Stage 4 (`lattice`) Bridge & Declarative Staged Pipeline Runner
# ============================================================================


def build_lattice_spec_from_downfolding(
    projection: ProjectedMultipletResult,
    bonds: Mapping[str, BondExchangeResult],
    lattice_stage: Mapping[str, Any],
) -> SpinModelSpec:
    """
    Translates Stage 2 (`projection`) and Stage 3 (`bonds`) outputs [in `meV`] plus a
    declarative Stage 4 (`lattice_stage`) configuration (with magnetic fields in **Tesla**)
    into a `SpinModelSpec` preserving anisotropic `g`-tensors, `mu_B` (`meV / T`), ZFS,
    and full provenance metadata.
    """
    if not bonds:
        raise ValueError("At least one downfolded bond is required to construct a lattice SpinModelSpec.")

    fam_raw = str(lattice_stage.get("family", "jkgamma_j3")).strip().lower()
    od = projection.operator_dictionary
    s_eff = od.effective_spin
    g_ab, g_c = od.g_honeycomb_ab_c

    # Extract external magnetic field in Tesla (supports B_cubic_T / B_T / B_cryst_T / B_spherical_cryst_T)
    b_cub_t = lattice_stage.get("B_cubic_T", lattice_stage.get("B_T", lattice_stage.get("B_cubic")))
    b_cry_t = lattice_stage.get("B_cryst_T", lattice_stage.get("B_cryst"))
    b_sph_t = lattice_stage.get("B_spherical_cryst_T", lattice_stage.get("B_spherical_cryst"))

    b_cubic_vec_T = np.zeros(3, dtype=np.float64)
    if b_cub_t is not None:
        b_cubic_vec_T = np.asarray(b_cub_t, dtype=np.float64).reshape(3)
    elif b_cry_t is not None:
        b_cubic_vec_T = CRYST_TO_CUBIC_MATRIX @ np.asarray(b_cry_t, dtype=np.float64).reshape(3)
    elif b_sph_t is not None:
        bm, th_d, ph_d = float(b_sph_t[0]), float(b_sph_t[1]), float(b_sph_t[2])
        th, ph = math.radians(th_d), math.radians(ph_d)
        bc = bm * np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
        b_cubic_vec_T = CRYST_TO_CUBIC_MATRIX @ bc

    # Common geometry args forwarded to SpinModelSpec
    geom_kwargs: Dict[str, Any] = {}
    for k in ("l1", "l2", "l3", "n_sites", "boundary", "bc_x", "bc_y", "vacancy_sites", "sz_target"):
        if k in lattice_stage and lattice_stage[k] is not None:
            geom_kwargs[k] = lattice_stage[k]

    nn_bonds = {k: v for k, v in bonds.items() if k.lower() not in ("j3", "third", "3rd")}
    j3_bond = bonds.get("j3", bonds.get("third", bonds.get("3rd")))
    j3_mev = (
        float(j3_bond.J_isotropic_trace_meV if hasattr(j3_bond, "J_isotropic_trace_meV") else j3_bond.J_meV)
        if j3_bond is not None
        else energy_to_mev(
            float(lattice_stage.get("J3", 0.0)),
            str(lattice_stage.get("energy_unit", "meV")),
        )
    )

    rep_bonds = list(nn_bonds.values()) if nn_bonds else list(bonds.values())
    b_rep = rep_bonds[0]

    provenance_meta: Dict[str, Any] = {
        "downfolded_pipeline": True,
        "energy_unit": "meV",
        "field_unit": "T",
        "B_cubic_T": [float(x) for x in b_cubic_vec_T],
        "single_ion_shell": projection.ion_result.spec.shell,
        "projection_certificate": projection.certificate.to_dict(),
        "operator_dictionary": od.to_summary_dict(),
        "exchange_bonds": {k: v.to_summary_dict() for k, v in bonds.items()},
    }

    if fam_raw in (
        "jkgamma_j3",
        "jkgamma",
        "jk_gamma",
        "kitaev_heisenberg",
        "kh",
        "kitaev_honeycomb",
        "kitaev",
        "kitaev_2d",
    ):
        if abs(s_eff - 0.5) > 1.0e-9:
            raise ProjectionRefusalError(
                f"Honeycomb family {fam_raw!r} requires effective spin S_eff = 1/2, got S_eff = {s_eff}."
            )
        j_avg = float(np.mean([b.J_meV for b in rep_bonds]))
        k_avg = float(np.mean([b.K_meV for b in rep_bonds]))
        g_avg = float(np.mean([b.Gamma_meV for b in rep_bonds]))

        spec_kwargs: Dict[str, Any] = {
            "family": fam_raw,
            "J": j_avg,
            "K": k_avg,
            "Gamma": g_avg,
            "J3": j3_mev,
            "g_ab": float(g_ab),
            "g_c": float(g_c),
            "mu_b": float(MUB_MEV_PER_T),
            "metadata": provenance_meta,
            **geom_kwargs,
        }
        # Support bond-directional Kx, Ky, Kz if x, y, z bonds were individually downfolded on kitaev_honeycomb
        if fam_raw in ("kitaev_honeycomb", "kitaev", "kitaev_2d") and all(
            ax in nn_bonds for ax in ("x", "y", "z")
        ):
            spec_kwargs["Kx"] = float(nn_bonds["x"].K_meV)
            spec_kwargs["Ky"] = float(nn_bonds["y"].K_meV)
            spec_kwargs["Kz"] = float(nn_bonds["z"].K_meV)

        if b_cub_t is not None:
            spec_kwargs["B_cubic"] = tuple(float(x) for x in b_cubic_vec_T)
        elif b_cry_t is not None:
            spec_kwargs["B_cryst"] = tuple(float(x) for x in b_cry_t)
        elif b_sph_t is not None:
            spec_kwargs["B_spherical_cryst"] = tuple(float(x) for x in b_sph_t)
        return SpinModelSpec(**spec_kwargs)

    if fam_raw in ("heisenberg_xyz_chain", "heisenberg", "xyz", "heisenberg_chain"):
        if abs(s_eff - 0.5) > 1.0e-9:
            raise ProjectionRefusalError(
                f"Spin-1/2 chain {fam_raw!r} requires S_eff = 1/2, got S_eff = {s_eff}."
            )
        j_ten = b_rep.exchange_tensor_meV
        # Physical Zeeman coupling -mu_B B . (g S) -> effective field h_eff = mu_B (B . g) [meV] with mu_b = 1
        # Wait: use exact -g_signed so heterometallic/chiral sign of H_Z = +mu_B B . g_signed . S = -(-mu_B B . g_signed) . S is exact!
        h_eff_mev = -MUB_MEV_PER_T * (b_cubic_vec_T @ od.g_tensor_signed)
        b_cub_arg = (
            (float(h_eff_mev[0]), float(h_eff_mev[1]), float(h_eff_mev[2]))
            if float(np.linalg.norm(h_eff_mev)) > 1.0e-15
            else None
        )
        return SpinModelSpec(
            family="heisenberg_xyz_chain",
            Jx=float(j_ten[0, 0]),
            Jy=float(j_ten[1, 1]),
            Jz=float(j_ten[2, 2]),
            Dm=tuple(float(x) for x in b_rep.dm_vector_meV),
            B_cubic=b_cub_arg,
            mu_b=1.0,
            metadata=provenance_meta,
            **geom_kwargs,
        )

    if fam_raw in ("spin1_haldane_chain", "spin1", "haldane", "aklt"):
        if abs(s_eff - 1.0) > 1.0e-9:
            raise ProjectionRefusalError(
                f"Spin-1 chain {fam_raw!r} requires S_eff = 1.0 (triplet projection), got S_eff = {s_eff}."
            )
        # Spin1HaldaneChain convention: H = J sum [S_i.S_{i+1} + beta (S_i.S_{i+1})^2] + D sum (S_i^z)^2 - hz sum S_i^z - hx sum S_i^x
        # Matching M_spin = g_pos @ <S> (with H_Zeeman = -mu_B B . g_pos . S):
        h_eff_mev = MUB_MEV_PER_T * (b_cubic_vec_T @ od.g_tensor)
        return SpinModelSpec(
            family="spin1_haldane_chain",
            J=float(b_rep.J_spin1_haldane_meV),
            beta_bq=float(b_rep.beta_bq),
            D_aniso=float(od.zfs_D_meV),
            hx=float(h_eff_mev[0]) if abs(h_eff_mev[0]) > 1.0e-15 else None,
            hz=float(h_eff_mev[2]) if abs(h_eff_mev[2]) > 1.0e-15 else None,
            metadata=provenance_meta,
            **geom_kwargs,
        )

    raise ValueError(
        f"Unsupported downfolding target lattice family {fam_raw!r}; supported spin families: "
        f"'jkgamma_j3', 'kitaev_heisenberg', 'kitaev_honeycomb', 'heisenberg_xyz_chain', 'spin1_haldane_chain'."
    )


@dataclass
class DownfoldingPipelineResult:
    """
    Complete multi-stage execution record for `single_ion -> project -> exchange [-> lattice] [-> observe]`,
    keeping exact stages (`exact_solver`) separated from projections (`subspace_projection`)
    and mapping many-body observables back into physical experimental units via `OperatorDictionary`.
    """

    single_ion: SingleIonResult
    projection: ProjectedMultipletResult
    exchange_bonds: Dict[str, BondExchangeResult]
    lattice_spec: SpinModelSpec | None
    lattice_result: Dict[str, Any] | None
    experimental_observables: Dict[str, Any]
    stage_ledger: List[Dict[str, Any]]
    all_certificates_valid: bool
    warnings: Tuple[str, ...] = ()
    ftlm_result: FTLMResult | None = None
    thermo_result: FTLMResult | PurificationResult | METTSResult | None = None
    observations: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "all_certificates_valid": bool(self.all_certificates_valid),
            "warnings": list(self.warnings),
            "stage_ledger": self.stage_ledger,
            "projection": self.projection.to_summary_dict(),
            "exchange_bonds": {k: v.to_summary_dict() for k, v in self.exchange_bonds.items()},
            "experimental_observables": self.experimental_observables,
            "observations": self.observations,
        }


def _run_stage5_lattice_thermodynamics(
    spec: SpinModelSpec,
    temps_arr: np.ndarray,
    *,
    obs_cfg: Mapping[str, Any],
    compute_susceptibility: bool,
) -> FTLMResult | PurificationResult | METTSResult:
    """
    Dispatches Stage-5 finite-temperature lattice thermodynamics across:
      - `'exact_full'` / `'ftlm'` (Kubo FTLM for `P <= 18` spin-1/2 or `L_active <= 9` Spin-1),
      - `'purification'` (sign-problem-free `d = 2, 3` super-site MPS Purification with Hauschild
        ancilla gauges & bilateral Choi-conjugate frames, automatically chosen by `'auto'` whenever
        `P > 18` or `L_active > 9` exceeds FTLM's statevector ceiling),
      - `'metts'` (pure-state Minimally Entangled Typical Thermal States with Wootters-Fields /
        Pauli MUB collapse and CRN Boltzmann-reweighted Kubo susceptibility).
    """
    ft_cfg = dict(obs_cfg.get("ftlm", {}) or {})
    pu_cfg = dict(obs_cfg.get("purification", {}) or {})
    mt_cfg = dict(obs_cfg.get("metts", {}) or {})

    if "thermo_method" in obs_cfg and obs_cfg["thermo_method"] is not None:
        raw_m = str(obs_cfg["thermo_method"]).strip().lower()
    elif "purification" in obs_cfg and obs_cfg["purification"] is not None:
        raw_m = "purification"
    elif "metts" in obs_cfg and obs_cfg["metts"] is not None:
        raw_m = "metts"
    else:
        raw_m = str(ft_cfg.get("method", obs_cfg.get("ftlm_method", "auto"))).strip().lower()

    if spec.is_spin1:
        n_act = int(spec.resolved_n_sites()) - len(set(int(v) for v in spec.vacancy_sites))
        exceeds_ftlm = n_act > 9
    else:
        exceeds_ftlm = int(spec.P) > 18

    if raw_m == "auto":
        chosen = "purification" if exceeds_ftlm else "ftlm_auto"
    elif raw_m in ("exact_full", "exact", "ftlm"):
        chosen = raw_m
    elif raw_m in ("purification", "mps_purification", "tfd"):
        chosen = "purification"
    elif raw_m == "metts":
        chosen = "metts"
    elif raw_m in ("sector_ftlm", "exact_sector_lehmann", "sector_lehmann", "sector_auto", "sectors"):
        chosen = raw_m
    else:
        raise ValueError(
            f"Unknown Stage-5 thermo_method {raw_m!r}; expected 'auto', 'exact_full', 'ftlm', "
            f"'sector_ftlm', 'exact_sector_lehmann', 'purification', or 'metts'."
        )

    if chosen in ("sector_ftlm", "exact_sector_lehmann", "sector_lehmann", "sector_auto", "sectors"):
        from .sectors import SectorDecomposition, SectorResolvedThermalSolver

        sec_cfg = dict(obs_cfg.get("sector", obs_cfg.get("sectors", {})) or {})
        sym_req = str(sec_cfg.get("symmetry", "auto")).strip().lower()
        if sym_req in ("kitaev_z2_flux", "kitaev_flux", "z2_flux") or (
            sym_req == "auto" and spec.family == "kitaev_honeycomb"
        ):
            decomp = SectorDecomposition.from_kitaev_flux(spec)
        else:
            decomp = SectorDecomposition.from_u1_sz(spec)
        sec_m = (
            "exact_sector_lehmann"
            if chosen in ("exact_sector_lehmann", "sector_lehmann")
            else ("sector_ftlm" if chosen == "sector_ftlm" else "auto")
        )
        return SectorResolvedThermalSolver(decomp).solve(
            temps_arr,
            method=sec_m,
            compute_susceptibility=compute_susceptibility,
            include_van_vleck=True,
            exact_sector_dim_cutoff=int(sec_cfg.get("exact_sector_dim_cutoff", ft_cfg.get("exact_dim_threshold", 128))),
            krylov_dim=int(sec_cfg.get("krylov_dim", ft_cfg.get("n_krylov", 40))),
            n_samples_per_sector=int(sec_cfg.get("n_samples_per_sector", ft_cfg.get("n_samples", 12))),
            n_deflate=int(sec_cfg.get("n_deflate", ft_cfg.get("n_deflate", 4))),
            seed=int(sec_cfg.get("seed", ft_cfg.get("seed", 42))),
        )

    if chosen == "purification":
        chi_p = int(pu_cfg.get("chi_max", obs_cfg.get("thermo_chi_max", 24)))
        gauge_p = str(pu_cfg.get("ancilla_gauge", obs_cfg.get("ancilla_gauge", "auto"))).strip().lower()
        if gauge_p == "auto":
            # Respect U(1) block speedup on U(1)-conserving 1D chains; use Hauschild U(4) on frustrated/2D models
            gauge_p = "hauschild_u1" if (spec.family in ("heisenberg_xyz_chain", "spin1_haldane_chain")) else "hauschild_u4"
            # Fall back cleanly if transverse/DM terms break U(1)
            if spec.family == "heisenberg_xyz_chain" and (
                (spec.Jx is not None and spec.Jy is not None and abs(float(spec.Jx) - float(spec.Jy)) > 1.0e-12)
                or (spec.Dm is not None and any(abs(float(x)) > 1.0e-12 for x in spec.Dm[:2]))
            ):
                gauge_p = "hauschild_u4"
            if spec.family == "spin1_haldane_chain" and spec.hx is not None and abs(float(spec.hx)) > 1.0e-12:
                gauge_p = "hauschild_u4"
        p_frame = pu_cfg.get("physical_frame", obs_cfg.get("physical_frame", None))
        return run_purification_thermodynamics(
            spec,
            temps_arr,
            chi_max=chi_p,
            ancilla_gauge=gauge_p,
            physical_frame=p_frame,
            use_u1_symmetry=pu_cfg.get("use_u1_symmetry", "auto"),
            evolver=str(pu_cfg.get("evolver", "auto")),
            dbeta_max=pu_cfg.get("dbeta_max", None),
            compute_susceptibility=compute_susceptibility,
            use_cpp=bool(pu_cfg.get("use_cpp", obs_cfg.get("use_cpp", True))),
        )

    if chosen == "metts":
        chi_m = int(mt_cfg.get("chi_max", obs_cfg.get("thermo_chi_max", 16)))
        return run_metts_thermodynamics(
            spec,
            temps_arr,
            chi_max=chi_m,
            n_samples=int(mt_cfg.get("n_samples", obs_cfg.get("metts_n_samples", 20))),
            n_warmup=int(mt_cfg.get("n_warmup", obs_cfg.get("metts_n_warmup", 4))),
            n_jackknife_blocks=int(mt_cfg.get("n_jackknife_blocks", 5)),
            evolver=str(mt_cfg.get("evolver", "auto")),
            dbeta_max=mt_cfg.get("dbeta_max", None),
            compute_susceptibility=compute_susceptibility,
            seed=int(mt_cfg.get("seed", 42)),
            use_cpp=bool(mt_cfg.get("use_cpp", obs_cfg.get("use_cpp", True))),
        )

    ft_method = "auto" if chosen == "ftlm_auto" else chosen
    return run_ftlm_thermodynamics(
        spec,
        temps_arr,
        compute_susceptibility=compute_susceptibility,
        method=ft_method,
        exact_dim_threshold=int(ft_cfg.get("exact_dim_threshold", 1024)),
        n_samples=int(ft_cfg.get("n_samples", 20)),
        n_krylov=int(ft_cfg.get("n_krylov", 45)),
        n_deflate=int(ft_cfg.get("n_deflate", 8)),
        seed=int(ft_cfg.get("seed", 42)),
    )


def _execute_observe_stage(
    obs_cfg: Mapping[str, Any],
    *,
    ion_res: SingleIonResult,
    proj_res: ProjectedMultipletResult,
    bonds_out: Mapping[str, BondExchangeResult],
    lat_cfg: Mapping[str, Any] | None,
    lat_spec: SpinModelSpec | None,
    lme_model: Any | None = None,
    exp_obs: Dict[str, Any],
    all_warnings: List[str],
    strict: bool = True,
) -> Tuple[Dict[str, Any], Any | None, Dict[str, Any]]:
    """
    Executes Stage 5 (`stage: "observe"`), converting single-ion or downfolded lattice solutions
    into forward experimental probes:
      - Finite-temperature bulk thermodynamics (`chi_T` + `chi_VV`, `C_T`, `S_T`) via `equipoise.ftlm`
        (or exact full single-ion CEF thermodynamics when no `lattice` stage is requested),
      - Field-swept magnetization `M_H` (`mu_B / ion` and `emu / mol`, including `chi_VV B`),
      - `NMR` / `NQR` Knight-shift `K(T)`, quadrupolar/internal-field lines & Redfield `T_1` modes,
      - `ESR` / `THz-ESR` CW field-swept and frequency-swept spectra,
      - `ODMR` defect quantum-sensor (`NV^-` / `V_B^-`) `Delta PL` contrast spectra.
    """
    raw_quants = obs_cfg.get("quantities", None)
    if raw_quants is not None:
        quants = {str(q).strip().lower() for q in raw_quants}
    else:
        quants = set()
        if "temperatures_K" in obs_cfg or any(k in obs_cfg for k in ("ftlm", "purification", "metts", "thermo_method")):
            quants.update({"chi_t", "c_t", "s_t"})
        if "fields_T" in obs_cfg:
            quants.add("m_h")
        for k_sub in ("nmr", "esr", "odmr", "dynamics"):
            if k_sub in obs_cfg and obs_cfg[k_sub] is not None:
                quants.add(k_sub)

    want_chi = bool(
        {"chi_t", "chi", "susceptibility", "thermodynamics"} & quants
        or ("nmr" in obs_cfg and obs_cfg.get("nmr") and "hyperfine_T_per_muB" in obs_cfg["nmr"])
    )
    want_thermo = bool(
        want_chi or ({"c_t", "s_t", "specific_heat", "entropy"} & quants) or "temperatures_K" in obs_cfg
    )
    want_mh = bool(({"m_h", "magnetization"} & quants) or "fields_T" in obs_cfg)

    obs_out: Dict[str, Any] = {}
    thermo_res: Any | None = None
    chi_tensors_vs_T: np.ndarray | None = None
    temps_arr: np.ndarray | None = None
    is_exact_obs = True
    lme_solved: Any | None = None

    from .multiplet_lattice import audit_cef_projection_cutoff, single_ion_cef_lehmann_response

    # Estimate per-site exchange scale [meV] for Condition D dual CEF cutoff audit
    if lme_model is not None:
        ex_scale_audit = float(lme_model.exchange_scale_per_site_meV)
        retained_d_audit = int(lme_model.d_keep)
    else:
        retained_d_audit = int(proj_res.certificate.target_dim)
        if bonds_out:
            max_bond_norm = max(
                float(np.linalg.norm(b.exchange_tensor_meV, ord=2)) * float(max(0.25, proj_res.effective_spin ** 2))
                for b in bonds_out.values()
            )
            z_est = 3.0 if (lat_spec is not None and lat_spec.family in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3")) else 2.0
            ex_scale_audit = z_est * max_bond_norm
        elif lat_spec is not None:
            j_raw = max(
                abs(float(lat_spec.J or 0.0)),
                abs(float(lat_spec.K or 0.0)),
                abs(float(lat_spec.Jx or 0.0)),
                abs(float(lat_spec.Jz or 0.0)),
            )
            ex_scale_audit = 2.0 * j_raw * float(max(0.25, proj_res.effective_spin ** 2))
        else:
            ex_scale_audit = 0.0

    nmr_cfg_peek = dict(obs_cfg.get("nmr", {}) or {})
    odmr_cfg_peek = dict(obs_cfg.get("odmr", {}) or {})
    want_nmr_t1 = bool(
        nmr_cfg_peek.get("compute_t1", False)
        or nmr_cfg_peek.get("hyperfine_bonds") is not None
        or "t1" in quants
        or "nmr_t1" in quants
    )
    want_dyn = bool(
        ({"dynamics", "sqw", "s_qw", "spin_dynamics"} & quants)
        or ("dynamics" in obs_cfg and obs_cfg["dynamics"] is not None)
        or want_nmr_t1
        or (odmr_cfg_peek.get("standoff_distance_angstrom") is not None and bool(odmr_cfg_peek.get("compute_t1", False)))
    )

    if want_thermo or (lme_model is not None and want_dyn):
        temps_arr = np.asarray(
            obs_cfg.get("temperatures_K", [2.0, 10.0, 50.0, 150.0, 300.0]),
            dtype=np.float64,
        ).reshape(-1)
        cef_audit = audit_cef_projection_cutoff(
            ion_res,
            retained_d_audit if (lat_spec is not None or lme_model is not None) else ion_res.dim,
            temperatures_K=temps_arr,
            exchange_scale_meV=ex_scale_audit,
            offdiag_mixing_meV=(lme_model.offdiag_mixing_meV if lme_model is not None else None),
        )
        obs_out["cef_cutoff_audit"] = cef_audit.to_dict()
        if (lat_spec is not None or lme_model is not None) and cef_audit.warnings:
            for w_msg in cef_audit.warnings:
                all_warnings.append(f"Stage 'observe': {w_msg}")

        if lme_model is not None:
            dyn_cfg_lme = dict(obs_cfg.get("dynamics", {}) or {})
            pu_cfg_lme = dict(obs_cfg.get("purification", {}) or {})
            mt_cfg_lme = dict(obs_cfg.get("metts", {}) or {})
            ft_cfg_lme = dict(obs_cfg.get("ftlm", {}) or {})
            if "thermo_method" in obs_cfg and obs_cfg["thermo_method"] is not None:
                lme_m = str(obs_cfg["thermo_method"])
            elif "purification" in obs_cfg and obs_cfg["purification"] is not None:
                lme_m = "purification"
            elif "metts" in obs_cfg and obs_cfg["metts"] is not None:
                lme_m = "metts"
            else:
                lme_m = "auto"
            chi_lme = int(
                pu_cfg_lme.get(
                    "chi_max",
                    mt_cfg_lme.get("chi_max", obs_cfg.get("thermo_chi_max", 24)),
                )
            )
            iso_lme = (
                str(dyn_cfg_lme.get("nmr_isotope", nmr_cfg_peek.get("isotope", "35Cl")))
                if (want_nmr_t1 or "nmr_isotope" in dyn_cfg_lme)
                else None
            )
            b_dir_lme = np.asarray(
                dyn_cfg_lme.get("field_direction", nmr_cfg_peek.get("b_ext_T", (0.0, 0.0, 1.0))),
                dtype=np.float64,
            ).reshape(3)
            if float(np.linalg.norm(b_dir_lme)) <= 1.0e-12:
                b_dir_lme = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            lme_solved = lme_model.solve(
                temps_arr,
                method=lme_m,
                chi_max=chi_lme,
                ancilla_gauge=str(pu_cfg_lme.get("ancilla_gauge", obs_cfg.get("ancilla_gauge", "hauschild_u4"))),
                evolver=str(pu_cfg_lme.get("evolver", mt_cfg_lme.get("evolver", "auto"))),
                dbeta_max=pu_cfg_lme.get("dbeta_max", mt_cfg_lme.get("dbeta_max", None)),
                krylov_dim=int(ft_cfg_lme.get("n_krylov", 40)),
                n_samples=int(mt_cfg_lme.get("n_samples", ft_cfg_lme.get("n_samples", 16))),
                metts_n_warmup=int(mt_cfg_lme.get("n_warmup", 4)),
                seed=int(mt_cfg_lme.get("seed", ft_cfg_lme.get("seed", 42))),
                unkept_cef_thermal_mode=str(obs_cfg.get("unkept_cef_thermal_mode", "residual_vv_only")),
                strict=strict,
                compute_dynamics=want_dyn,
                dynamics_method=str(dyn_cfg_lme.get("method", "auto")),
                chi_cool=int(dyn_cfg_lme.get("chi_cool", chi_lme)),
                chi_dyn=int(dyn_cfg_lme.get("chi_dyn", max(24, chi_lme))),
                t_max_meV_inv=float(dyn_cfg_lme.get("t_max_meV_inv", 6.0)),
                dt_meV_inv=float(dyn_cfg_lme.get("dt_meV_inv", 0.08)),
                source_sites=dyn_cfg_lme.get("source_sites", "auto"),
                q_vectors=dyn_cfg_lme.get("q_vectors", None),
                omegas_meV=dyn_cfg_lme.get("omegas_meV", None),
                eta_broadening_meV=dyn_cfg_lme.get("eta_broadening_meV", None),
                nmr_isotope=iso_lme,
                hyperfine_bonds=dyn_cfg_lme.get("hyperfine_bonds", nmr_cfg_peek.get("hyperfine_bonds", None)),
                hyperfine_T_per_muB=dyn_cfg_lme.get("hyperfine_T_per_muB", nmr_cfg_peek.get("hyperfine_T_per_muB", None)),
                field_direction=b_dir_lme,
                larmor_freq_MHz=float(dyn_cfg_lme.get("larmor_freq_MHz", nmr_cfg_peek.get("larmor_freq_MHz", 0.0))),
                use_off_diagonal_correlations=bool(dyn_cfg_lme.get("use_off_diagonal_correlations", True)),
                use_cpp=bool(obs_cfg.get("use_cpp", True)),
            )
            thermo_res = lme_solved
            obs_out["thermodynamics"] = lme_solved.to_summary_dict()
            # Zero chi_VV double-counting: lme_solved.chi_kubo_tensor_emu_per_mol == chi_retained + chi_unkept_residual_vv!
            chi_tensors_vs_T = lme_solved.chi_kubo_tensor_emu_per_mol
            if not lme_solved.is_exact:
                is_exact_obs = False
        elif lat_spec is not None:
            thermo_res = _run_stage5_lattice_thermodynamics(
                lat_spec,
                temps_arr,
                obs_cfg=obs_cfg,
                compute_susceptibility=want_chi,
            )
            th_dict = thermo_res.to_summary_dict()
            th_dict["cef_cutoff_audit"] = cef_audit.to_dict()
            obs_out["thermodynamics"] = th_dict
            chi_tensors_vs_T = thermo_res.chi_kubo_tensor_emu_per_mol
            if getattr(thermo_res, "is_exact", thermo_res.method_used == "exact_full") is False:
                is_exact_obs = False
        else:
            # Exact full multi-level single-ion CEF thermodynamics
            chi_ion_d = ion_res.susceptibility_tensor_vs_T(
                temps_arr,
                molecular_field_K=obs_cfg.get("molecular_field_K"),
            )
            cs_ion_d = ion_res.thermodynamics_vs_T(temps_arr)
            chi_tensors_vs_T = chi_ion_d["chi_tensor_emu_per_mol"]
            obs_out["thermodynamics"] = {
                "method_used": "single_ion_exact_cef",
                "temperatures_K": temps_arr.tolist(),
                "chi_iso_emu_per_mol": chi_ion_d["chi_iso_emu_per_mol"].tolist(),
                "chi_xx_emu_per_mol": chi_ion_d["chi_xx_emu_per_mol"].tolist(),
                "chi_yy_emu_per_mol": chi_ion_d["chi_yy_emu_per_mol"].tolist(),
                "chi_zz_emu_per_mol": chi_ion_d["chi_zz_emu_per_mol"].tolist(),
                "specific_heat_J_per_mol_K": cs_ion_d["specific_heat_J_per_mol_K"].tolist(),
                "entropy_J_per_mol_K": cs_ion_d["entropy_J_per_mol_K"].tolist(),
                "cef_cutoff_audit": cef_audit.to_dict(),
            }

    if want_mh:
        fields_arr = np.asarray(obs_cfg.get("fields_T", [0.0, 1.0, 3.0, 7.0]), dtype=np.float64).reshape(-1)
        t_mh = float(obs_cfg.get("field_temperature_K", 2.0))
        d_raw = np.asarray(obs_cfg.get("field_direction", (0.0, 0.0, 1.0)), dtype=np.float64).reshape(3)
        if str(obs_cfg.get("field_frame", "cubic")).strip().lower().startswith("cryst"):
            d_raw = CRYST_TO_CUBIC_MATRIX @ d_raw
        u_dir = d_raw / max(float(np.linalg.norm(d_raw)), 1.0e-15)

        if lme_model is not None:
            from .multiplet_lattice import LocalMultipletExpansion

            m_proj_muB_lme: List[float] = []
            m_vecs_muB_lme: List[List[float]] = []
            for b_val in fields_arr:
                b_vec_cur = float(b_val) * u_dir
                lme_b = LocalMultipletExpansion(
                    lme_model.ion_result,
                    d_keep=lme_model.d_keep,
                    num_sites=lme_model.num_sites,
                    bonds=lme_model.bonds,
                    bond_exchange_ops_meV=lme_model.bond_exchange_ops_meV,
                    site_positions=lme_model.site_positions,
                    applied_field_cubic_T=b_vec_cur,
                    offdiag_mixing_meV=lme_model.offdiag_mixing_meV,
                    degeneracy_tol_meV=lme_model.degeneracy_tol_meV,
                )
                rb_lme = lme_b.solve(
                    np.asarray([t_mh], dtype=np.float64),
                    method=str(obs_cfg.get("thermo_method", "auto")),
                    chi_max=int(obs_cfg.get("thermo_chi_max", 24)),
                    use_cpp=bool(obs_cfg.get("use_cpp", True)),
                )
                if not rb_lme.is_exact:
                    is_exact_obs = False
                # Notice: rb_lme.magnetization_per_site_muB already includes unkept residual VV moment when
                # solved via _solve_mps_multilevel; only add vv_ion_unkept when method_used is exact/ftlm!
                if rb_lme.method_used in ("multilevel_purification", "multilevel_metts"):
                    mv_tot = rb_lme.magnetization_per_site_muB[0]
                else:
                    vv_ion_unkept = rb_lme.chi_unkept_residual_vv_emu_per_mol[0] / CHI_ION_MEV_TO_EMU_PER_MOL
                    mv_tot = rb_lme.magnetization_per_site_muB[0] + vv_ion_unkept @ (MUB_MEV_PER_T * b_vec_cur)
                m_vecs_muB_lme.append([float(mv_tot[0]), float(mv_tot[1]), float(mv_tot[2])])
                m_proj_muB_lme.append(float(np.dot(mv_tot, u_dir)))
            obs_out["magnetization_vs_field"] = {
                "temperature_K": t_mh,
                "direction_cubic": [float(x) for x in u_dir],
                "fields_T": fields_arr.tolist(),
                "M_parallel_muB_per_site": m_proj_muB_lme,
                "M_parallel_emu_per_mol": [x * MU_B_PER_ION_TO_EMU_PER_MOL for x in m_proj_muB_lme],
                "M_vector_muB_per_site": m_vecs_muB_lme,
            }
        elif lat_spec is not None and lat_cfg is not None:
            m_proj_muB: List[float] = []
            m_vecs_muB: List[List[float]] = []
            for b_val in fields_arr:
                l_cfg_b = dict(lat_cfg)
                for k_rm in ("B_cryst_T", "B_cryst", "B_spherical_cryst_T", "B_spherical_cryst", "B_T", "B_cubic"):
                    l_cfg_b.pop(k_rm, None)
                l_cfg_b["B_cubic_T"] = tuple(float(x) for x in (float(b_val) * u_dir))
                sp_b = build_lattice_spec_from_downfolding(proj_res, bonds_out, l_cfg_b)
                th_b = _run_stage5_lattice_thermodynamics(
                    sp_b,
                    np.asarray([t_mh], dtype=np.float64),
                    obs_cfg=obs_cfg,
                    compute_susceptibility=False,
                )
                if th_b.method_used != "exact_full":
                    is_exact_obs = False
                mv = th_b.magnetization_per_site_muB[0]
                m_vecs_muB.append([float(mv[0]), float(mv[1]), float(mv[2])])
                m_proj_muB.append(float(np.dot(mv, u_dir)))
            obs_out["magnetization_vs_field"] = {
                "temperature_K": t_mh,
                "direction_cubic": [float(x) for x in u_dir],
                "fields_T": fields_arr.tolist(),
                "M_parallel_muB_per_site": m_proj_muB,
                "M_parallel_emu_per_mol": [x * MU_B_PER_ION_TO_EMU_PER_MOL for x in m_proj_muB],
                "M_vector_muB_per_site": m_vecs_muB,
            }
        else:
            mh_ion = ion_res.magnetization_vs_field(fields_arr, temperature_K=t_mh, direction=u_dir)
            obs_out["magnetization_vs_field"] = {
                "temperature_K": t_mh,
                "direction_cubic": [float(x) for x in u_dir],
                "fields_T": fields_arr.tolist(),
                "M_parallel_muB_per_site": mh_ion["M_muB_per_ion"].tolist(),
                "M_parallel_emu_per_mol": mh_ion["M_emu_per_mol"].tolist(),
            }

    # Resolve static site magnetic moment [mu_B] from Stage 4 (if any) for internal hyperfine / stray fields
    m_site_muB = np.asarray(
        exp_obs.get("magnetic_moment_total_muB", [0.0, 0.0, 0.0]), dtype=np.float64
    ).reshape(3)

    if ("nmr" in obs_cfg and obs_cfg["nmr"] is not None) or ("nmr" in quants):
        nmr_cfg = dict(obs_cfg.get("nmr", {}) or {})
        iso_sym = str(nmr_cfg.get("isotope", "35Cl"))
        k_ten_active: np.ndarray | None = None
        k_vs_t_list: List[float] | None = None
        k_ten_vs_t_list: List[List[List[float]]] | None = None

        if "knight_shift_tensor" in nmr_cfg and nmr_cfg["knight_shift_tensor"] is not None:
            k_ten_active = np.asarray(nmr_cfg["knight_shift_tensor"], dtype=np.float64)
        elif "hyperfine_T_per_muB" in nmr_cfg and chi_tensors_vs_T is not None:
            a_hf_raw = nmr_cfg["hyperfine_T_per_muB"]
            a_hf_arr = np.asarray(a_hf_raw, dtype=np.float64)
            a_hf_mat = (
                float(a_hf_arr) * np.eye(3)
                if a_hf_arr.ndim == 0
                else (np.diag(a_hf_arr) if a_hf_arr.shape == (3,) else a_hf_arr.reshape(3, 3))
            )
            k_ten_t = knight_shift_from_susceptibility(
                chi_tensors_vs_T,
                a_hf_mat,
                K_orbital=nmr_cfg.get("K_orbital", 0.0),
            )
            k_vs_t_list = (np.trace(k_ten_t, axis1=1, axis2=2) / 3.0).tolist()
            k_ten_vs_t_list = k_ten_t.tolist()
            t_idx = int(nmr_cfg.get("temperature_index", 0))
            k_ten_active = k_ten_t[max(0, min(t_idx, k_ten_t.shape[0] - 1))]

        if "b_int_T" in nmr_cfg and nmr_cfg["b_int_T"] is not None:
            b_int_nmr = np.asarray(nmr_cfg["b_int_T"], dtype=np.float64).reshape(3)
        elif "hyperfine_T_per_muB" in nmr_cfg and float(np.linalg.norm(m_site_muB)) > 1.0e-12:
            a_arr = np.asarray(nmr_cfg["hyperfine_T_per_muB"], dtype=np.float64)
            a_mat = (
                float(a_arr) * np.eye(3)
                if a_arr.ndim == 0
                else (np.diag(a_arr) if a_arr.shape == (3,) else a_arr.reshape(3, 3))
            )
            b_int_nmr = a_mat @ m_site_muB
        else:
            b_int_nmr = np.zeros(3, dtype=np.float64)

        b_ext_nmr = np.asarray(
            nmr_cfg.get("b_ext_T", exp_obs.get("applied_field_cubic_T", (0.0, 0.0, 0.0))),
            dtype=np.float64,
        ).reshape(3)

        nmr_probe = NMRProbe(
            iso_sym,
            nu_Q_MHz=float(nmr_cfg.get("nu_Q_MHz", 0.0)),
            eta=float(nmr_cfg.get("eta", 0.0)),
            K_iso=float(nmr_cfg.get("K_iso", 0.0)),
            K_ax=float(nmr_cfg.get("K_ax", 0.0)),
            K_aniso=float(nmr_cfg.get("K_aniso", 0.0)),
            knight_shift_tensor=k_ten_active,
            efg_rotation=(
                np.asarray(nmr_cfg["efg_rotation"], dtype=np.float64)
                if nmr_cfg.get("efg_rotation") is not None
                else None
            ),
        )
        nmr_trs = nmr_probe.system.transitions(b_ext_T=b_ext_nmr, b_int_T=b_int_nmr)
        t1_info = nmr_probe.system.spin_lattice_relaxation_modes(
            b_ext_T=b_ext_nmr, b_int_T=b_int_nmr
        )
        nmr_summary: Dict[str, Any] = {
            "isotope": nmr_probe.isotope.symbol,
            "spin_I": nmr_probe.isotope.spin,
            "gamma_MHz_per_T": nmr_probe.isotope.gamma_MHz_per_T,
            "natural_abundance": nmr_probe.isotope.natural_abundance,
            "b_ext_T": b_ext_nmr.tolist(),
            "b_int_T": b_int_nmr.tolist(),
            "knight_shift_iso_vs_T": k_vs_t_list,
            "knight_shift_tensor_vs_T": k_ten_vs_t_list,
            "transitions": nmr_trs,
            "t1_relaxation_modes": t1_info["modes"],
        }
        if "freqs_MHz" in nmr_cfg and nmr_cfg["freqs_MHz"] is not None:
            sp_nmr = nmr_probe.system.frequency_spectrum(
                nmr_cfg["freqs_MHz"],
                b_ext_T=b_ext_nmr,
                b_int_T=b_int_nmr,
                powder_orientations=int(nmr_cfg.get("powder_orientations", 0)),
                fwhm_MHz=float(nmr_cfg.get("fwhm_MHz", 0.12)),
            )
            nmr_summary["spectrum"] = {
                "freqs_MHz": sp_nmr["freqs_MHz"].tolist(),
                "intensity": sp_nmr["intensity"].tolist(),
            }
        obs_out["nmr"] = nmr_summary

    if ("esr" in obs_cfg and obs_cfg["esr"] is not None) or ("esr" in quants):
        esr_cfg = dict(obs_cfg.get("esr", {}) or {})
        use_full_esr = bool(esr_cfg.get("full_ion", lme_model is not None))
        esr_probe = (
            ESRProbe.from_full_single_ion(ion_res)
            if use_full_esr
            else ESRProbe.from_projected_multiplet(proj_res)
        )
        t_esr = float(esr_cfg.get("temperature_K", 4.2))
        esr_summary: Dict[str, Any] = {
            "effective_spin": esr_probe.system.primary_spin,
            "temperature_K": t_esr,
        }
        if "freq_GHz" in esr_cfg or "freq_MHz" in esr_cfg or "fields_T" in esr_cfg:
            f_mhz = (
                float(esr_cfg["freq_MHz"])
                if "freq_MHz" in esr_cfg
                else float(esr_cfg.get("freq_GHz", 9.4)) * 1.0e3
            )
            b_sweep = np.asarray(
                esr_cfg.get("fields_T", np.linspace(0.01, 1.20, 160)), dtype=np.float64
            )
            cw = esr_probe.system.field_swept_spectrum(
                f_mhz,
                b_sweep,
                direction=esr_cfg.get("direction", (0.0, 0.0, 1.0)),
                powder_orientations=int(esr_cfg.get("powder_orientations", 0)),
                fwhm_T=float(esr_cfg.get("fwhm_T", 0.01)),
                temperature_K=t_esr,
            )
            esr_summary["field_swept"] = {
                "freq_GHz": cw["freq_GHz"],
                "fields_T": cw["fields_T"].tolist(),
                "intensity": cw["intensity"].tolist(),
                "resonances": cw["resonances"],
            }
        if "freqs_GHz" in esr_cfg or "freqs_MHz" in esr_cfg:
            f_grid_mhz = (
                np.asarray(esr_cfg["freqs_MHz"], dtype=np.float64)
                if "freqs_MHz" in esr_cfg and esr_cfg["freqs_MHz"] is not None
                else np.asarray(esr_cfg["freqs_GHz"], dtype=np.float64) * 1.0e3
            )
            fw = esr_probe.system.frequency_spectrum(
                f_grid_mhz,
                b_ext_T=esr_cfg.get("b_ext_T", (0.0, 0.0, 0.0)),
                powder_orientations=int(esr_cfg.get("powder_orientations", 0)),
                fwhm_MHz=float(esr_cfg.get("fwhm_MHz", 50.0)),
                temperature_K=t_esr,
            )
            esr_summary["frequency_swept"] = {
                "freqs_GHz": fw["freqs_GHz"].tolist(),
                "intensity": fw["intensity"].tolist(),
                "transitions": fw["transitions"],
            }
        obs_out["esr"] = esr_summary

    if ("odmr" in obs_cfg and obs_cfg["odmr"] is not None) or ("odmr" in quants):
        odmr_cfg = dict(obs_cfg.get("odmr", {}) or {})
        defect = str(odmr_cfg.get("defect", "diamond_nv_minus")).strip().lower()
        if defect in ("diamond_nv_minus", "nv_minus", "nv"):
            odmr_probe = ODMRProbe.diamond_nv_minus(
                host_nitrogen=odmr_cfg.get("host_nitrogen", "14N"),
                zfs_E_GHz=float(odmr_cfg.get("zfs_E_GHz", 0.0)),
            )
        elif defect in ("hbn_vb_minus", "vb_minus", "vb"):
            odmr_probe = ODMRProbe.hbn_vb_minus(
                zfs_E_GHz=float(odmr_cfg.get("zfs_E_GHz", 0.050))
            )
        else:
            odmr_probe = ODMRProbe(
                spin=float(odmr_cfg.get("spin", 1.0)),
                zfs_D_GHz=float(odmr_cfg.get("zfs_D_GHz", 2.870)),
                zfs_E_GHz=float(odmr_cfg.get("zfs_E_GHz", 0.0)),
                g_tensor=odmr_cfg.get("g_tensor", 2.0028),
                host_nitrogen=odmr_cfg.get("host_nitrogen", None),
            )
        b_ext_odmr = np.asarray(odmr_cfg.get("b_ext_T", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
        if "b_int_T" in odmr_cfg and odmr_cfg["b_int_T"] is not None:
            b_int_odmr = np.asarray(odmr_cfg["b_int_T"], dtype=np.float64).reshape(3)
        elif "dipole_displacement_angstrom" in odmr_cfg and float(np.linalg.norm(m_site_muB)) > 1.0e-12:
            d_ten = point_dipole_field_tensor_T_per_muB(odmr_cfg["dipole_displacement_angstrom"])
            b_int_odmr = d_ten @ m_site_muB
        else:
            b_int_odmr = np.zeros(3, dtype=np.float64)

        if "freqs_GHz" in odmr_cfg and odmr_cfg["freqs_GHz"] is not None:
            f_odmr_mhz = np.asarray(odmr_cfg["freqs_GHz"], dtype=np.float64) * 1.0e3
        elif "freqs_MHz" in odmr_cfg and odmr_cfg["freqs_MHz"] is not None:
            f_odmr_mhz = np.asarray(odmr_cfg["freqs_MHz"], dtype=np.float64)
        else:
            f_odmr_mhz = np.linspace(2750.0, 2990.0, 241)

        sp_odmr = odmr_probe.system.frequency_spectrum(
            f_odmr_mhz,
            b_ext_T=b_ext_odmr,
            b_int_T=b_int_odmr,
            fwhm_MHz=float(odmr_cfg.get("fwhm_MHz", 1.8)),
        )
        obs_out["odmr"] = {
            "defect": defect,
            "b_ext_T": b_ext_odmr.tolist(),
            "b_stray_int_T": b_int_odmr.tolist(),
            "freqs_GHz": sp_odmr["freqs_GHz"].tolist(),
            "odmr_delta_pl": sp_odmr["odmr_delta_pl"].tolist(),
            "odmr_normalized_pl": sp_odmr["odmr_normalized_pl"].tolist(),
            "transitions": sp_odmr["transitions"],
        }

    dyn_res: Any | None = None
    if lme_solved is not None and want_dyn:
        dyn_res = lme_solved
        obs_out["dynamics"] = {
            "method_used": lme_solved.dynamics_method_used or lme_solved.method_used,
            "is_exact": lme_solved.is_exact,
            "d_keep": lme_solved.d_keep,
            "num_sites": lme_solved.num_sites,
            "temperatures_K": lme_solved.temperatures_K.tolist(),
            "omegas_meV": lme_solved.omegas_meV.tolist() if lme_solved.omegas_meV is not None else [],
            "q_vectors": lme_solved.q_vectors.tolist() if lme_solved.q_vectors is not None else [],
            "sqw_total": lme_solved.sqw_total.tolist() if lme_solved.sqw_total is not None else [],
            "has_full_3x3_sqw_tensor": lme_solved.sqw_tensor is not None,
            "zeroth_moment_sum_rule_rel_error": lme_solved.zeroth_moment_sum_rule_rel_error,
            "kms_detailed_balance_rel_error": lme_solved.kms_detailed_balance_rel_error,
        }
        if "nmr" in obs_out and lme_solved.nmr_inv_t1_s_inv is not None:
            obs_out["nmr"]["t1_temperatures_K"] = lme_solved.temperatures_K.tolist()
            obs_out["nmr"]["inv_t1_vs_T_s_inv"] = lme_solved.nmr_inv_t1_s_inv.tolist()
            obs_out["nmr"]["inv_t1_T_vs_T_s_inv_K_inv"] = (
                lme_solved.nmr_inv_t1_T_s_inv_K_inv.tolist()
                if lme_solved.nmr_inv_t1_T_s_inv_K_inv is not None
                else None
            )
            if lme_solved.nmr_inv_t1_diagonal_only_s_inv is not None:
                obs_out["nmr"]["inv_t1_diagonal_only_vs_T_s_inv"] = (
                    lme_solved.nmr_inv_t1_diagonal_only_s_inv.tolist()
                )
            if lme_solved.nmr_off_diagonal_t1_contribution_s_inv is not None:
                obs_out["nmr"]["inv_t1_off_diagonal_contribution_vs_T_s_inv"] = (
                    lme_solved.nmr_off_diagonal_t1_contribution_s_inv.tolist()
                )
    elif want_dyn and lat_spec is None and lme_model is None:
        dyn_cfg_ion = dict(obs_cfg.get("dynamics", {}) or {})
        t_ion_dyn = (
            temps_arr
            if temps_arr is not None
            else np.asarray(obs_cfg.get("temperatures_K", [5.0, 25.0, 100.0]), dtype=np.float64).reshape(-1)
        )
        ion_leh = single_ion_cef_lehmann_response(
            ion_res,
            t_ion_dyn,
            omegas_meV=dyn_cfg_ion.get("omegas_meV", None),
            eta_broadening_meV=dyn_cfg_ion.get("eta_broadening_meV", None),
        )
        dyn_res = ion_leh
        obs_out["dynamics"] = {
            "method_used": "single_ion_cef_lehmann",
            "is_exact": True,
            "temperatures_K": ion_leh.temperatures_K.tolist(),
            "omegas_meV": ion_leh.omegas_meV.tolist(),
            "sqw_total": ion_leh.sqw_total.tolist(),
            "cef_transitions": list(ion_leh.cef_transitions),
            "zeroth_moment_sum_rule_rel_error": ion_leh.zeroth_moment_sum_rule_rel_error,
            "kms_detailed_balance_rel_error": ion_leh.kms_detailed_balance_rel_error,
        }
    elif want_dyn and lat_spec is not None:
        dyn_cfg = dict(obs_cfg.get("dynamics", {}) or {})
        temps_dyn = (
            np.asarray(dyn_cfg["temperatures_K"], dtype=np.float64).reshape(-1)
            if "temperatures_K" in dyn_cfg and dyn_cfg["temperatures_K"] is not None
            else (
                temps_arr
                if temps_arr is not None
                else np.asarray(obs_cfg.get("temperatures_K", [5.0, 20.0, 80.0]), dtype=np.float64).reshape(-1)
            )
        )
        iso_dyn = (
            str(dyn_cfg.get("nmr_isotope", nmr_cfg_peek.get("isotope", "35Cl")))
            if (want_nmr_t1 or "nmr_isotope" in dyn_cfg or "nmr" in obs_out)
            else None
        )
        hf_bonds_dyn = dyn_cfg.get("hyperfine_bonds", nmr_cfg_peek.get("hyperfine_bonds", None))
        hf_ten_dyn = dyn_cfg.get("hyperfine_T_per_muB", nmr_cfg_peek.get("hyperfine_T_per_muB", None))
        b_dir_dyn = dyn_cfg.get("field_direction", nmr_cfg_peek.get("b_ext_T", (0.0, 0.0, 1.0)))
        b_dir_arr = np.asarray(b_dir_dyn, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(b_dir_arr)) <= 1.0e-12:
            b_dir_arr = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        larmor_mhz = float(dyn_cfg.get("larmor_freq_MHz", nmr_cfg_peek.get("larmor_freq_MHz", 0.0)))
        if larmor_mhz <= 0.0 and iso_dyn is not None and "nmr" in obs_out:
            b_ext_mag = float(np.linalg.norm(obs_out["nmr"]["b_ext_T"]))
            larmor_mhz = abs(float(obs_out["nmr"]["gamma_MHz_per_T"])) * b_ext_mag
        nv_standoff = dyn_cfg.get("nv_standoff_angstrom", odmr_cfg_peek.get("standoff_distance_angstrom", None))

        dyn_res = run_finite_t_spin_dynamics(
            lat_spec,
            temps_dyn,
            omegas_meV=dyn_cfg.get("omegas_meV", None),
            t_max_meV_inv=float(dyn_cfg.get("t_max_meV_inv", 6.0)),
            dt_meV_inv=float(dyn_cfg.get("dt_meV_inv", 0.08)),
            eta_broadening_meV=dyn_cfg.get("eta_broadening_meV", None),
            chi_cool=int(dyn_cfg.get("chi_cool", obs_cfg.get("thermo_chi_max", 24))),
            chi_dyn=int(dyn_cfg.get("chi_dyn", max(24, int(obs_cfg.get("thermo_chi_max", 24))))),
            method=str(dyn_cfg.get("method", "auto")),
            exact_dim_threshold=int(dyn_cfg.get("exact_dim_threshold", 1024)),
            evolver=str(dyn_cfg.get("evolver", "auto")),
            q_vectors=dyn_cfg.get("q_vectors", None),
            source_sites=dyn_cfg.get("source_sites", "auto"),
            nmr_isotope=iso_dyn,
            hyperfine_bonds=hf_bonds_dyn,
            hyperfine_T_per_muB=hf_ten_dyn,
            field_direction=b_dir_arr,
            larmor_freq_MHz=larmor_mhz,
            nv_standoff_angstrom=(float(nv_standoff) if nv_standoff is not None else None),
            use_cpp=bool(dyn_cfg.get("use_cpp", obs_cfg.get("use_cpp", True))),
        )
        if dyn_res.method_used != "exact_lehmann":
            is_exact_obs = False
        obs_out["dynamics"] = dyn_res.to_summary_dict()
        if "nmr" in obs_out and dyn_res.nmr_inv_t1_s_inv is not None:
            obs_out["nmr"]["t1_temperatures_K"] = dyn_res.temperatures_K.tolist()
            obs_out["nmr"]["larmor_freq_MHz"] = dyn_res.nmr_larmor_freq_MHz
            obs_out["nmr"]["inv_t1_vs_T_s_inv"] = dyn_res.nmr_inv_t1_s_inv.tolist()
            obs_out["nmr"]["inv_t1_T_vs_T_s_inv_K_inv"] = (
                dyn_res.nmr_inv_t1_T_s_inv_K_inv.tolist()
                if dyn_res.nmr_inv_t1_T_s_inv_K_inv is not None
                else None
            )
            obs_out["nmr"]["moriya_form_factor_perp"] = (
                dyn_res.nmr_form_factor_perp.tolist()
                if dyn_res.nmr_form_factor_perp is not None
                else None
            )
        if "odmr" in obs_out and dyn_res.nv_relaxation_rate_index is not None:
            obs_out["odmr"]["nv_relaxation_temperatures_K"] = dyn_res.temperatures_K.tolist()
            obs_out["odmr"]["nv_relaxation_rate_index_vs_T"] = dyn_res.nv_relaxation_rate_index.tolist()

    ledger_entry = {
        "stage": "observe",
        "stage_kind": StageKind.OBSERVABLE_FORWARD.value,
        "is_exact": is_exact_obs,
        "thermo_method_used": (getattr(thermo_res, "method_used", None) if thermo_res is not None else None),
        "dynamics_method_used": (getattr(dyn_res, "method_used", "single_ion_cef_lehmann") if dyn_res is not None else None),
        "computed_probes": sorted(obs_out.keys()),
    }
    return obs_out, thermo_res, ledger_entry


def run_downfolding_pipeline(
    stages: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    strict: bool = True,
) -> DownfoldingPipelineResult:
    """
    Executes a declarative list of stages (`single_ion`, `project`, `exchange`, optional `lattice`)
    from a list of stage dicts or `{"pipeline": [...]}` mapping.
    """
    if isinstance(stages, Mapping):
        if "pipeline" not in stages:
            raise ValueError("Mapping argument to run_downfolding_pipeline must contain key 'pipeline'.")
        stage_list = list(stages["pipeline"])
    else:
        stage_list = list(stages)

    by_name: Dict[str, Mapping[str, Any]] = {}
    for st in stage_list:
        nm = str(st.get("stage", "")).strip().lower()
        if not nm:
            raise ValueError(f"Each pipeline entry must specify 'stage', got {st!r}")
        by_name[nm] = st

    if "single_ion" not in by_name:
        raise ValueError("Pipeline must include a 'single_ion' stage.")

    s_ion_cfg = dict(by_name["single_ion"])
    ex_cfg = dict(by_name["exchange"]) if "exchange" in by_name else None
    # Convenience: if `U` or `hund` was supplied on `stage: exchange` while omitted on `single_ion`
    # (as in compact YAML pipelines), propagate `(U, hund)` consistently to `single_ion`!
    if ex_cfg is not None:
        ex_unit = str(ex_cfg.get("energy_unit", s_ion_cfg.get("energy_unit", "meV")))
        ion_unit = str(s_ion_cfg.get("energy_unit", "meV"))
        if float(s_ion_cfg.get("U", 0.0)) == 0.0 and "U" in ex_cfg:
            u_mev = energy_to_mev(float(ex_cfg["U"]), ex_unit)
            s_ion_cfg["U"] = u_mev / energy_to_mev(1.0, ion_unit)
        if (
            float(s_ion_cfg.get("J_hund", s_ion_cfg.get("hund", 0.0))) == 0.0
            and ("hund" in ex_cfg or "J_hund" in ex_cfg)
        ):
            jh_mev = energy_to_mev(float(ex_cfg.get("J_hund", ex_cfg.get("hund", 0.0))), ex_unit)
            s_ion_cfg["J_hund"] = jh_mev / energy_to_mev(1.0, ion_unit)

    ledger: List[Dict[str, Any]] = []
    all_warnings: List[str] = []

    # Stage 1: single_ion (EXACT_SOLVER)
    ion_res = solve_single_ion(s_ion_cfg)
    ledger.append(
        {
            "stage": "single_ion",
            "stage_kind": StageKind.EXACT_SOLVER.value,
            "is_exact": True,
            "shell": ion_res.spec.shell,
            "hilbert_dim": ion_res.dim,
            "ground_degeneracy": ion_res.ground_degeneracy(),
        }
    )

    # Stage 2: project (SUBSPACE_PROJECTION)
    proj_cfg = dict(by_name.get("project", {"keep": "lowest_multiplet"}))
    lat_peek = dict(by_name["lattice"]) if "lattice" in by_name else None
    is_multilevel_cef_lat = bool(
        lat_peek is not None
        and (
            str(lat_peek.get("family", "")).strip().lower() in ("multilevel_cef", "local_multiplet_expansion", "cef_lattice")
            or bool(lat_peek.get("local_multiplet_expansion", False))
        )
    )
    raw_keep = proj_cfg.get("keep", "lowest_kramers_doublet")
    # When Stage 4 uses LocalMultipletExpansion across multiple split CEF multiplets, Stage 2 keeps
    # the ground single multiplet for reference pseudospin diagnostics while Stage 4 retains `raw_keep`
    # explicitly as a multi-level CEF + exchange space!
    stage2_keep = "lowest_multiplet" if is_multilevel_cef_lat else raw_keep
    proj_res = project_low_energy_multiplet(
        ion_res,
        keep=stage2_keep,
        degeneracy_tol_meV=float(proj_cfg.get("degeneracy_tol_meV", 1.0e-4)),
        min_gap_meV=float(proj_cfg.get("min_gap_meV", 1.0e-4)),
        max_spread_to_gap_ratio=float(proj_cfg.get("max_spread_to_gap_ratio", 0.25)),
        strict=strict,
    )
    all_warnings.extend(proj_res.certificate.warnings)
    ledger.append(
        {
            "stage": "project",
            "stage_kind": proj_res.certificate.stage_kind.value,
            "is_exact": proj_res.certificate.stage_kind == StageKind.EXACT_UNITARY,
            "target_dim": proj_res.certificate.target_dim,
            "effective_spin": proj_res.effective_spin,
            "excitation_gap_meV": proj_res.certificate.excitation_gap_meV,
            "passed_guardrail": proj_res.certificate.passed_guardrail,
        }
    )

    # Stage 3: exchange (SUBSPACE_PROJECTION via 2-site downfolding)
    bonds_out: Dict[str, BondExchangeResult] = {}
    if ex_cfg is not None:
        ex_unit = str(ex_cfg.get("energy_unit", ion_res.spec.energy_unit))
        raw_bonds = ex_cfg.get("bonds", {})
        if not isinstance(raw_bonds, Mapping) or not raw_bonds:
            raise ValueError("Stage 'exchange' must specify a non-empty 'bonds' mapping.")
        for b_lbl, b_spec in raw_bonds.items():
            b_res = downfold_two_site_exchange(
                proj_res,
                b_spec,
                bond_label=str(b_lbl),
                energy_unit=ex_unit,
                method=str(ex_cfg.get("method", "auto")),
                max_exact_2site_dim=int(ex_cfg.get("max_exact_2site_dim", 10000)),
                max_leakage_weight=float(ex_cfg.get("max_leakage_weight", 0.15)),
                min_overlap_sv=float(ex_cfg.get("min_overlap_sv", 0.85)),
                min_gap_meV=float(ex_cfg.get("min_gap_meV", 1.0e-3)),
                strict=strict,
            )
            bonds_out[str(b_lbl)] = b_res
            all_warnings.extend(b_res.certificate.warnings)
        ledger.append(
            {
                "stage": "exchange",
                "stage_kind": StageKind.SUBSPACE_PROJECTION.value,
                "is_exact": False,
                "bonds": {
                    k: {
                        "method": v.method_used,
                        "J_meV": v.J_meV,
                        "K_meV": v.K_meV,
                        "Gamma_meV": v.Gamma_meV,
                        "leakage_weight": v.certificate.leakage_weight,
                        "min_singular_value": v.certificate.min_singular_value,
                    }
                    for k, v in bonds_out.items()
                },
            }
        )

    # Stage 4: lattice (EXACT_SOLVER / CERTIFIED VARIATIONAL) + physical observable pullback
    lat_spec: SpinModelSpec | None = None
    lat_res: Dict[str, Any] | None = None
    exp_obs: Dict[str, Any] = {
        "g_tensor": proj_res.g_tensor.tolist(),
        "g_honeycomb_ab_c": list(proj_res.operator_dictionary.g_honeycomb_ab_c),
        "zfs_D_meV": proj_res.operator_dictionary.zfs_D_meV,
        "zfs_E_meV": proj_res.operator_dictionary.zfs_E_meV,
        "van_vleck_chi_iso_emu_per_mol": float(
            np.trace(proj_res.operator_dictionary.van_vleck_chi_emu_per_mol) / 3.0
        ),
    }

    lat_cfg: Dict[str, Any] | None = None
    lme_model: Any | None = None
    if "lattice" in by_name:
        lat_cfg = dict(by_name["lattice"])
        if is_multilevel_cef_lat:
            from .multiplet_lattice import LocalMultipletExpansion

            lme_keep = lat_cfg.get("d_keep", lat_cfg.get("keep", raw_keep))
            n_sites_lme = int(lat_cfg.get("n_sites", lat_cfg.get("sites", 2)))
            bc_lme = str(lat_cfg.get("boundary", "open")).strip().lower()
            b_field_lme = lat_cfg.get("B_cubic_T", lat_cfg.get("B_cubic", (0.0, 0.0, 0.0)))
            if "bonds" in lat_cfg and lat_cfg["bonds"] is not None:
                bonds_lme = [tuple(b) for b in lat_cfg["bonds"]]
            else:
                default_lbl = next(iter(ex_cfg.get("bonds", {"b": None}).keys())) if (ex_cfg and ex_cfg.get("bonds")) else "b"
                bonds_lme = [(i, i + 1, default_lbl) for i in range(max(0, n_sites_lme - 1))]
                if bc_lme in ("periodic", "ring", "torus") and n_sites_lme > 2:
                    bonds_lme.append((n_sites_lme - 1, 0, default_lbl))

            if ex_cfg is not None and ex_cfg.get("bonds") and isinstance(ion_res.model, TransitionMetalIonCEF):
                lme_model = LocalMultipletExpansion.from_fock_downfolding(
                    ion_res,
                    keep=lme_keep,
                    energy_window_meV=lat_cfg.get("energy_window_meV", proj_cfg.get("energy_window_meV", None)),
                    num_sites=n_sites_lme,
                    bonds=bonds_lme,
                    bond_hopping_specs=ex_cfg["bonds"],
                    energy_unit=str(ex_cfg.get("energy_unit", ion_res.spec.energy_unit)),
                    downfold_method=str(ex_cfg.get("method", "auto")),
                    applied_field_cubic_T=b_field_lme,
                )
            else:
                if "bond_j_tensors_meV" in lat_cfg and lat_cfg["bond_j_tensors_meV"] is not None:
                    j_map = dict(lat_cfg["bond_j_tensors_meV"])
                elif "J_exchange_meV" in lat_cfg:
                    lbl0 = bonds_lme[0][2] if bonds_lme else "b"
                    j_map = {lbl0: lat_cfg["J_exchange_meV"]}
                elif bonds_out:
                    j_map = {k: v.exchange_tensor_meV for k, v in bonds_out.items()}
                else:
                    lbl0 = bonds_lme[0][2] if bonds_lme else "b"
                    j_map = {lbl0: float(lat_cfg.get("J", 0.0))}
                lme_model = LocalMultipletExpansion.from_angular_momentum_exchange(
                    ion_res,
                    keep=lme_keep,
                    energy_window_meV=lat_cfg.get("energy_window_meV", proj_cfg.get("energy_window_meV", None)),
                    num_sites=n_sites_lme,
                    bonds=bonds_lme,
                    bond_j_tensors_meV=j_map,
                    generator=str(lat_cfg.get("exchange_generator", "J")),
                    applied_field_cubic_T=b_field_lme,
                )

            exp_obs.update(
                {
                    "lattice_family": "multilevel_cef",
                    "d_keep": lme_model.d_keep,
                    "source_ion_dim": ion_res.dim,
                    "num_sites_or_spins": lme_model.num_sites,
                    "lattice_hilbert_dim": lme_model.lattice_hilbert_dim,
                    "retained_cef_multiplet_commutator_norm_meV": lme_model.retained_cef_multiplet_commutator_norm_meV,
                    "applied_field_cubic_T": lme_model.applied_field_cubic_T.tolist(),
                }
            )
            ledger.append(
                {
                    "stage": "lattice",
                    "stage_kind": (
                        StageKind.EXACT_SOLVER.value
                        if lme_model.d_keep == ion_res.dim
                        else StageKind.SUBSPACE_PROJECTION.value
                    ),
                    "is_exact": bool(lme_model.d_keep == ion_res.dim),
                    "family": "multilevel_cef",
                    "d_keep": lme_model.d_keep,
                    "source_ion_dim": ion_res.dim,
                    "lattice_hilbert_dim": lme_model.lattice_hilbert_dim,
                    "retained_cef_multiplet_commutator_norm_meV": lme_model.retained_cef_multiplet_commutator_norm_meV,
                }
            )
        else:
            lat_spec = build_lattice_spec_from_downfolding(proj_res, bonds_out, lat_cfg)
            if "solver" in lat_cfg and lat_cfg["solver"] is not None:
                solver_name = str(lat_cfg["solver"]).strip()
            else:
                # Default to exact ED for small clusters, automatically upgrading to variational "auto" beyond ED ceiling
                exceeds_ed = (lat_spec.is_spin1 and lat_spec.resolved_n_sites() > 10) or (not lat_spec.is_spin1 and lat_spec.P > 16)
                solver_name = "auto" if exceeds_ed else "ed"
            if solver_name.lower() not in ("none", "skip", "thermo_only"):
                lat_res = run_experiment(
                    lat_spec,
                    solver=solver_name,
                    chi_max=int(lat_cfg.get("chi_max", 24)),
                    n_sweeps=int(lat_cfg.get("n_sweeps", 8)),
                    n_trials=int(lat_cfg.get("n_trials", 2)),
                    compute_gap=bool(lat_cfg.get("compute_gap", True)),
                    use_cpp=bool(lat_cfg.get("use_cpp", True)),
                    seed=int(lat_cfg.get("seed", 42)),
                )
                ob = lat_res["observables"]
                e_mev = float(ob["energy"])
                ep_mev = float(ob.get("energy_per_spin", e_mev / max(1, lat_spec.P)))
                gap_mev = ob.get("gap", ob.get("spin_gap"))

                # Reconstruct physical magnetic moment per ion [mu_B] = mu_spin + mu_Van_Vleck(B)!
                od = proj_res.operator_dictionary
                b_vec_T = np.asarray(lat_spec.metadata.get("B_cubic_T", [0.0, 0.0, 0.0]), dtype=np.float64)
                s_exp = np.zeros(3, dtype=np.float64)
                for m_key in ("magnetization_cubic", "magnetization_xyz", "magnetization"):
                    if isinstance(ob.get(m_key), (list, tuple)) and len(ob[m_key]) == 3:
                        s_exp = np.asarray(ob[m_key], dtype=np.float64)
                        break
                else:
                    if isinstance(ob.get("mean_sz"), (int, float)):
                        s_exp = np.array([0.0, 0.0, float(ob["mean_sz"])], dtype=np.float64)

                mu_spin_muB = od.g_tensor @ s_exp
                mu_vv_muB = od.van_vleck_chi_ion_muB2_per_meV @ (MUB_MEV_PER_T * b_vec_T)
                mu_tot_muB = mu_spin_muB + mu_vv_muB

                exp_obs.update(
                    {
                        "lattice_family": lat_spec.family,
                        "solver": lat_res["solver"],
                        "num_sites_or_spins": int(lat_spec.P),
                        "ground_energy_meV": e_mev,
                        "energy_per_site_meV": ep_mev,
                        "energy_per_site_K": ep_mev * MEV_TO_K,
                        "gap_meV": float(gap_mev) if isinstance(gap_mev, (int, float)) else None,
                        "gap_K": float(gap_mev) * MEV_TO_K if isinstance(gap_mev, (int, float)) else None,
                        "gap_GHz": float(gap_mev) * MEV_TO_GHZ if isinstance(gap_mev, (int, float)) else None,
                        "applied_field_cubic_T": [float(x) for x in b_vec_T],
                        "pseudospin_expectation": [float(x) for x in s_exp],
                        "magnetic_moment_spin_muB": [float(x) for x in mu_spin_muB],
                        "magnetic_moment_van_vleck_muB": [float(x) for x in mu_vv_muB],
                        "magnetic_moment_total_muB": [float(x) for x in mu_tot_muB],
                        "magnetization_total_emu_per_mol": [
                            float(x * MU_B_PER_ION_TO_EMU_PER_MOL) for x in mu_tot_muB
                        ],
                    }
                )
                ledger.append(
                    {
                        "stage": "lattice",
                        "stage_kind": StageKind.EXACT_SOLVER.value if lat_res["solver"] == "ed" else "certified_variational",
                        "is_exact": bool(lat_res["solver"] == "ed"),
                        "family": lat_spec.family,
                        "solver": lat_res["solver"],
                        "energy_per_site_meV": ep_mev,
                        "gap_meV": exp_obs["gap_meV"],
                    }
                )
            else:
                b_vec_T = np.asarray(lat_spec.metadata.get("B_cubic_T", [0.0, 0.0, 0.0]), dtype=np.float64)
                exp_obs.update(
                    {
                        "lattice_family": lat_spec.family,
                        "solver": "skipped_for_thermo",
                        "num_sites_or_spins": int(lat_spec.P),
                        "applied_field_cubic_T": [float(x) for x in b_vec_T],
                    }
                )
                ledger.append(
                    {
                        "stage": "lattice",
                        "stage_kind": "spec_construction_only",
                        "is_exact": True,
                        "family": lat_spec.family,
                        "solver": "none",
                    }
                )

    # Stage 5: observe (OBSERVABLE_FORWARD — FTLM / Sector / MultiLevelCEF / Purification / METTS, M(H), NMR/NQR, ESR, ODMR)
    obs_out: Dict[str, Any] = {}
    thermo_res: Any | None = None
    if "observe" in by_name:
        obs_out, thermo_res, obs_ledger = _execute_observe_stage(
            by_name["observe"],
            ion_res=ion_res,
            proj_res=proj_res,
            bonds_out=bonds_out,
            lat_cfg=lat_cfg,
            lat_spec=lat_spec,
            lme_model=lme_model,
            exp_obs=exp_obs,
            all_warnings=all_warnings,
            strict=strict,
        )
        ledger.append(obs_ledger)

    certs_ok = proj_res.certificate.passed_guardrail and all(
        b.certificate.passed_guardrail for b in bonds_out.values()
    )
    ftlm_compat = thermo_res if isinstance(thermo_res, FTLMResult) else None
    return DownfoldingPipelineResult(
        single_ion=ion_res,
        projection=proj_res,
        exchange_bonds=bonds_out,
        lattice_spec=lat_spec,
        lattice_result=lat_res,
        experimental_observables=exp_obs,
        stage_ledger=ledger,
        all_certificates_valid=certs_ok,
        warnings=tuple(all_warnings),
        ftlm_result=ftlm_compat,
        thermo_result=thermo_res,
        observations=obs_out,
    )
