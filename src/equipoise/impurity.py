# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
impurity.py — Single-Impurity Anderson / Kondo Model (`SingleImpurityAndersonChain`),
Continued-Fraction Lanczos Local Retarded Green's Function `G_f^R(omega + i*eta)`,
and `<S^2>(R)` Distance-Dependence Diagnostics Across Haldane, Tomonaga-Luttinger
Liquid (TLL), and Quantum-Impurity Regimes.

Implements:
  1. `SingleImpurityAndersonChain` (`family = "anderson_impurity_1d"`):
     - Correlated impurity `f`-orbital at site `0` (`eps_f`, `U`, `hz_imp`) hybridized
       (`V_hyb`) with a 1D tight-binding (`U_bath = 0`) or correlated Hubbard TLL
       (`U_bath > 0`) conduction bath on sites `1 .. L - 1`:
         H = eps_f (n_{0,up} + n_{0,dn}) + U n_{0,up} n_{0,dn} - hz_imp S_0^z
             - V_hyb sum_s (c_{0,s}^dag c_{1,s} + c_{1,s}^dag c_{0,s})
             - t sum_{<ij>_bath, s} (c_{i,s}^dag c_{j,s} + h.c.)
             + U_bath sum_{i=1}^{L-1} n_{i,up} n_{i,dn}
             - mu_bath sum_{i=1}^{L-1} (n_{i,up} + n_{i,dn})
       Defaults to the particle-hole symmetric Kondo point `eps_f = -U / 2` when
       `eps_f is None`.
     - Matrix-free canonical `(N_up, N_dn)` sector-projected BLAS Kronecker Lanczos ED
       (`exact_sector_ed`, `dim_sector <= 650,000`), evaluating:
         * Impurity 4-state reduced density matrix `rho_f = Tr_bath |psi_0><psi_0|`
           and impurity entanglement entropy `S_imp = -Tr(rho_f ln rho_f)` (`ln 4` at
           `U = 0` vs `-> ln 2` for a local-moment Kondo singlet),
         * Full `L x L` isotropic spin-correlation matrix `C_{ij} = <S_i . S_j>`,
           site-resolved local moment `<S_i^2>`, impurity-bath spin correlation
           `<S_f . s_r>`, and cumulative Kondo screening-cloud profile
           `<S_cloud(R)^2> = <(S_f + sum_{r=1}^R s_r)^2>` (`R = 0 .. L - 1`),
         * Reorthogonalized tridiagonal / continued-fraction Lanczos local retarded
           Green's function `G_{f,s}^R(omega + i*eta)` and spectral density
           `A_f(omega) = -(1/pi) Im G_f^R(omega + i*eta)` with machine-precision
           0th-moment (`int A(omega) d_omega = 1`) and 1st-moment Hartree
           (`mu_1 = eps_f + U <n_{f,-s}>`) sum-rule audits plus exact `U = 0`
           single-particle resolvent cross-validation.
     - `run_anderson_impurity_camps`: 12-coset parity-even (`Z_2^F`) Fermionic CAMPS,
       4-coset `U(1)_N` CAMPS, and Jordan-Wigner 2-site DMRG (`mps`) evaluating exact
       `<H^2> - <H>^2` variance, `<(-1)^N>`, `<S_i^2>`, `<S_f . s_r>`, and `<S_cloud(R)^2>`.

  2. `SpinHalfXXZChain` & `tll_cft_block_s2_reference`:
     - Canonical `U(1)_{S^z}` bipartite sector Lanczos solver (`dim <= 650,000`, up to
       `L = 20` spins) for 1D Spin-1/2 XXZ / Heisenberg Tomonaga-Luttinger liquids with
       optional non-magnetic site vacancies (`vacancy_sites`) or Eggert-Affleck altered
       impurity bonds (`J_imp` at `impurity_bond`), contrasting:
         * **Gapped `S = 1` Haldane / AKLT phase**: area-law saturation of cumulative
           block spin fluctuations `<S_R^2> -> O(1)` (`3/2 + (1/2)(-1/3)^{R-1}` on AKLT)
           and exponentially localized `S = 1/2` moments nucleated next to a vacancy, vs
         * **Gapless 1D Tomonaga-Luttinger Liquid (TLL)**: logarithmic CFT chord growth
           `<S_R^2>_PBC ~ (3 K_sigma / (2 pi^2)) ln[(L/pi) sin(pi R / L)] + const`
           (half slope `(3 K_sigma / (4 pi^2))` for an open-boundary / vacancy prefix
           block with a single interior entanglement cut) [Song et al., PRB 85, 035409 (2012)].
"""

from __future__ import annotations

from itertools import combinations
import json
import math
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .camps import (
    CL2_PARITY_EVEN_FERMION_COSETS,
    CL2_U1_NUMBER_CONSERVING_COSETS,
    CliffordAugmentedMPS,
    PauliSumTable,
)
from .fermion import _PenalizedFermionPauliAdapter, fermion_monomial_hermitian_pauli_terms, start_state_between_groups
from .jkgamma import build_pauli_table_squared, deduplicate_pauli_terms
from .lattice_graph_components import connected_groups, links_between_groups
from .spin1 import MAX_LOCAL_SECTOR_ED_DIM, Spin1HaldaneChain

try:
    import equipoise_cpp as _cpp  # type: ignore[import-not-found]

    HAS_CPP = True
except ImportError:
    _cpp = None
    HAS_CPP = False


MAX_IMPURITY_SECTOR_ED_DIM = MAX_LOCAL_SECTOR_ED_DIM


def tll_cft_block_s2_reference(
    block_lengths: Sequence[int],
    total_length: int,
    *,
    periodic: bool,
    numerical_s2: Sequence[float] | None = None,
    numerical_sz2: Sequence[float] | None = None,
    delta_xxz: float = 1.0,
    su2_invariant: bool = True,
) -> Dict[str, Any]:
    """
    Computes the CFT / Tomonaga-Luttinger-liquid bipartite spin-fluctuation reference curve
    [H. F. Song et al., Phys. Rev. B 85, 035409 (2012), arXiv:1109.1001]:
      - For a 1D Spin-1/2 XXZ chain (`|Delta| <= 1`), Bethe ansatz gives
        `K_xxz(Delta) = pi / [2 (pi - arccos(Delta))]` (`K_xxz = 1` at `Delta = 0` XX free
        fermions; `K_xxz = 1/2` at `Delta = 1` isotropic SU(2)_1 Heisenberg, identical to the
        gapless spin sector of the 1D repulsive SU(2) Hubbard TLL).
      - Periodic ring (`periodic=True`, 2 interior block boundaries at `0` and `R`):
          `<(S_R^z)^2>_CFT = (K_xxz / pi^2) ln[(L / pi) sin(pi R / L)] + c_z`
      - Open chain / vacancy-adjacent prefix (`periodic=False`, 1 interior cut at bond `R + 1/2`):
          `<(S_R^z)^2>_CFT = (K_xxz / (2 pi^2)) ln[(2(L + 1) / pi) sin(pi (R + 1/2) / (L + 1))] + c_z`
      - When `su2_invariant=True` (`Delta = 1`), `<S_R^2>_CFT = 3 <(S_R^z)^2>_CFT`, with exact
        asymptotic chord-log slope `3 / (2 pi^2) = 0.151981775...` on PBC and
        `3 / (4 pi^2) = 0.075990888...` on OBC.
    The non-universal short-distance constant `c` is fixed by mean-matching over interior
    block lengths `2 <= R <= L - 2` (or all valid `1 <= R <= L - 1` when `L < 5`).
    """
    L = int(total_length)
    d_clamped = max(-0.999999999, min(1.0, float(delta_xxz)))
    k_xxz = 0.5 if su2_invariant else (math.pi / (2.0 * (math.pi - math.acos(d_clamped))))
    n_cuts = 2.0 if periodic else 1.0
    slope_sz2 = (n_cuts * k_xxz) / (2.0 * math.pi * math.pi)
    slope_s2 = 3.0 * slope_sz2 if su2_invariant else None

    chords: List[float | None] = []
    for r in block_lengths:
        ri = int(r)
        if ri <= 0 or ri >= L:
            chords.append(None)
        elif periodic:
            val = (float(L) / math.pi) * math.sin(math.pi * float(ri) / float(L))
            chords.append(math.log(max(1e-12, val)))
        else:
            # Bond-midpoint OBC chord length d_OBC(R) = [2(L+1)/pi] sin[pi(R + 1/2)/(L+1)],
            # invariant under R <-> L - R since (L + 1) - (R + 0.5) == (L - R) + 0.5 [Song et al., PRB 85, 035409 (2012)].
            val = (2.0 * float(L + 1) / math.pi) * math.sin(math.pi * (float(ri) + 0.5) / float(L + 1))
            chords.append(math.log(max(1e-12, val)))

    fit_idx = [idx for idx, r in enumerate(block_lengths) if 2 <= int(r) <= L - 2 and chords[idx] is not None]
    if not fit_idx:
        fit_idx = [idx for idx, c in enumerate(chords) if c is not None]

    def fit_cft_with_staggered(ys_all: Sequence[float], target_slope: float) -> Tuple[List[float], float | None]:
        c_const = float(
            np.mean([float(ys_all[i]) - target_slope * float(chords[i]) for i in fit_idx])  # type: ignore[arg-type]
        )
        smooth_curve = [
            (target_slope * c + c_const) if c is not None else float(ys_all[idx])
            for idx, c in enumerate(chords)
        ]
        sl_fit: float | None = None
        if len(fit_idx) >= 4:
            xs_log = np.array([float(chords[i]) for i in fit_idx], dtype=np.float64)  # type: ignore[arg-type]
            rs_fit = np.array([float(block_lengths[i]) for i in fit_idx], dtype=np.float64)
            ys_fit = np.array([float(ys_all[i]) for i in fit_idx], dtype=np.float64)
            parity = (-1.0) ** rs_fit
            if periodic:
                # Song et al. PRB 85, 035409 (2012): include leading 2k_F parity oscillation (-1)^R / d(R)^{2K}
                d_raw = np.exp(xs_log)
                design = np.column_stack([xs_log, np.ones_like(xs_log), parity / (d_raw ** max(0.5, 2.0 * k_xxz))])
            else:
                # Open boundary: the boundary-induced even/odd alternation does not decay over the chain and
                # its amplitude grows with ln d (for the 16-site Heisenberg chain, even-R and odd-R blocks have
                # slopes 0.045 and 0.003). A decaying staggered term leaves it in the slope and halves the fit;
                # fitting even and odd R separately and averaging the slopes (the (-1)^R and (-1)^R ln d columns)
                # recovers the smooth part (free fermions: 0.0512 vs exact 0.0507 for L = 16 ... 256).
                design = np.column_stack([xs_log, np.ones_like(xs_log), parity, parity * xs_log])
            if len(fit_idx) > design.shape[1] and np.linalg.matrix_rank(design) == design.shape[1]:
                coef, _, _, _ = np.linalg.lstsq(design, ys_fit, rcond=None)
                sl_fit = float(coef[0])
            elif float(np.std(xs_log)) > 1e-9:
                sl_fit = float(np.polyfit(xs_log, ys_fit, 1)[0])
        elif len(fit_idx) >= 3:
            xs_log = np.array([float(chords[i]) for i in fit_idx], dtype=np.float64)  # type: ignore[arg-type]
            ys_fit = np.array([float(ys_all[i]) for i in fit_idx], dtype=np.float64)
            if float(np.std(xs_log)) > 1e-9:
                sl_fit = float(np.polyfit(xs_log, ys_fit, 1)[0])
        return smooth_curve, sl_fit

    sz2_curve: List[float] | None = None
    fitted_slope_sz2: float | None = None
    if numerical_sz2 is not None and len(numerical_sz2) == len(block_lengths) and fit_idx:
        sz2_curve, fitted_slope_sz2 = fit_cft_with_staggered(numerical_sz2, slope_sz2)

    s2_curve: List[float] | None = None
    fitted_slope_s2: float | None = None
    if slope_s2 is not None and numerical_s2 is not None and len(numerical_s2) == len(block_lengths) and fit_idx:
        s2_curve, fitted_slope_s2 = fit_cft_with_staggered(numerical_s2, slope_s2)

    return {
        "tll_luttinger_K_spin": float(k_xxz),
        "tll_cft_log_chord": [float(c) if c is not None else None for c in chords],
        "tll_cft_sz2_slope_analytic": float(slope_sz2),
        "tll_cft_sz2_slope_fitted": fitted_slope_sz2,
        "tll_block_sz2_cft_curve": sz2_curve,
        "tll_cft_s2_slope_analytic": float(slope_s2) if slope_s2 is not None else None,
        "tll_cft_s2_slope_fitted": fitted_slope_s2,
        "tll_block_s2_cft_curve": s2_curve,
    }


def _build_spinless_fermion_basis(n_sites: int, n_part: int) -> Tuple[np.ndarray, Dict[int, int], np.ndarray]:
    """Enumerates all `comb(n_sites, n_part)` bitmasks, mask->index lookup, and `(dim, n_sites)` occupancies."""
    if n_part < 0 or n_part > n_sites:
        return np.zeros(0, dtype=np.int64), {}, np.zeros((0, n_sites), dtype=np.float64)
    masks = np.array(
        [sum(1 << idx for idx in comb) for comb in combinations(range(n_sites), n_part)],
        dtype=np.int64,
    )
    m_map = {int(m): idx for idx, m in enumerate(masks)}
    occ = np.array([[(int(m) >> i) & 1 for i in range(n_sites)] for m in masks], dtype=np.float64)
    return masks, m_map, occ


def _build_weighted_1p_hop_list(
    masks: np.ndarray,
    m_map: Mapping[int, int],
    hop_bonds: Sequence[Tuple[int, int, float]],
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Precomputes sparse 1-particle transitions `(src_idx, dst_idx, weighted_sign)` for
    `-amp * (c_i^dag c_j + c_j^dag c_i)` on a spinless sector basis.
    """
    trans: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if len(masks) == 0:
        return trans
    for i, j, amp in hop_bonds:
        if i == j or abs(amp) < 1e-15:
            continue
        p, q = (i, j) if i < j else (j, i)
        btw_mask = ((1 << q) - 1) ^ ((1 << (p + 1)) - 1)
        bit_p = 1 << p
        bit_q = 1 << q
        # Hop between p and q whenever exactly one of (p, q) is occupied
        valid = np.flatnonzero((((masks & bit_p) != 0) ^ ((masks & bit_q) != 0))).astype(np.int64)
        if len(valid) == 0:
            continue
        sm = masks[valid]
        dm = sm ^ (bit_p | bit_q)
        dst = np.array([m_map[int(x)] for x in dm], dtype=np.int64)
        par = np.bitwise_count((sm & btw_mask).astype(np.uint64)) & 1
        w_sgn = -float(amp) * np.where(par == 1, -1.0, 1.0)
        trans.append((valid, dst, w_sgn))
    return trans


def _lanczos_ground_real_matrix(
    apply_h,
    shape: Tuple[int, int],
    *,
    compute_gap: bool = False,
    max_iter: int = 160,
    tol: float = 1e-12,
    seed: int = 42,
) -> Tuple[float, float | None, np.ndarray]:
    """Real-symmetric Lanczos solver over `(dim_up, dim_dn)` matrices with exact dense shortcut for `dim <= 64`."""
    du, dd = int(shape[0]), int(shape[1])
    dim = du * dd
    if dim == 0:
        raise ValueError("Cannot diagonalize an empty sector.")
    if dim <= 64:
        h_dense = np.zeros((dim, dim), dtype=np.float64)
        e_vec = np.zeros(dim, dtype=np.float64)
        for col in range(dim):
            e_vec[col] = 1.0
            h_dense[:, col] = apply_h(e_vec.reshape(du, dd)).reshape(-1)
            e_vec[col] = 0.0
        h_dense = 0.5 * (h_dense + h_dense.T)
        ev, ec = np.linalg.eigh(h_dense)
        e0 = float(ev[0])
        gap = float(max(0.0, ev[1] - ev[0])) if (compute_gap and dim >= 2) else (0.0 if compute_gap else None)
        return e0, gap, ec[:, 0].reshape(du, dd)

    rng = np.random.default_rng(seed)

    def run_pass(v0_flat: np.ndarray, ortho_flat: np.ndarray | None) -> Tuple[float, np.ndarray]:
        v = v0_flat.copy()
        if ortho_flat is not None:
            v -= float(np.dot(ortho_flat, v)) * ortho_flat
        nrm0 = float(np.linalg.norm(v))
        if nrm0 < 1e-15:
            v = rng.standard_normal(dim)
            if ortho_flat is not None:
                v -= float(np.dot(ortho_flat, v)) * ortho_flat
            nrm0 = float(np.linalg.norm(v))
        v /= nrm0

        n_it = min(int(max_iter), dim - (1 if ortho_flat is not None else 0))
        alphas: List[float] = []
        betas: List[float] = []
        v_prev = np.zeros(dim, dtype=np.float64)
        b_prev = 0.0
        basis_keep: List[np.ndarray] | None = [] if n_it <= 120 and dim <= 250_000 else None

        for it in range(n_it):
            if basis_keep is not None:
                basis_keep.append(v)
            w = apply_h(v.reshape(du, dd)).reshape(-1)
            if it > 0:
                w -= b_prev * v_prev
            if ortho_flat is not None:
                w -= float(np.dot(ortho_flat, w)) * ortho_flat
            a_k = float(np.dot(v, w))
            alphas.append(a_k)
            w -= a_k * v
            if basis_keep is not None and len(basis_keep) >= 2:
                # Full selective reorthogonalization for fast, ghost-free convergence
                b_mat = np.column_stack(basis_keep)
                w -= b_mat @ (b_mat.T @ w)
            if ortho_flat is not None:
                w -= float(np.dot(ortho_flat, w)) * ortho_flat
            b_k = float(np.linalg.norm(w))
            if b_k < tol or it == n_it - 1:
                break
            betas.append(b_k)
            v_prev = v
            v = w / b_k
            b_prev = b_k

        m_k = len(alphas)
        tri = np.diag(np.asarray(alphas, dtype=np.float64))
        for ki, bk in enumerate(betas):
            tri[ki, ki + 1] = bk
            tri[ki + 1, ki] = bk
        ev_t, ec_t = np.linalg.eigh(tri)
        e_low = float(ev_t[0])
        y0 = ec_t[:, 0]

        if basis_keep is not None:
            psi = np.column_stack(basis_keep) @ y0[: len(basis_keep)]
        else:
            v = v0_flat.copy()
            if ortho_flat is not None:
                v -= float(np.dot(ortho_flat, v)) * ortho_flat
            v /= float(np.linalg.norm(v))
            v_prev = np.zeros(dim, dtype=np.float64)
            psi = float(y0[0]) * v
            for ki in range(m_k - 1):
                w = apply_h(v.reshape(du, dd)).reshape(-1)
                if ki > 0:
                    w -= betas[ki - 1] * v_prev
                if ortho_flat is not None:
                    w -= float(np.dot(ortho_flat, w)) * ortho_flat
                w -= alphas[ki] * v
                if ortho_flat is not None:
                    w -= float(np.dot(ortho_flat, w)) * ortho_flat
                nw = float(np.linalg.norm(w))
                if nw < 1e-15:
                    break
                v_prev = v
                v = w / nw
                psi += float(y0[ki + 1]) * v
        psi /= float(np.linalg.norm(psi))
        return e_low, psi

    v_init = rng.standard_normal(dim)
    e0, psi0 = run_pass(v_init, None)
    e0, psi0 = run_pass(psi0 + 1e-7 * rng.standard_normal(dim), None)

    gap: float | None = None
    if compute_gap:
        if dim < 2:
            gap = 0.0
        else:
            _, psi1 = run_pass(rng.standard_normal(dim), psi0)
            hp0 = apply_h(psi0.reshape(du, dd)).reshape(-1)
            hp1 = apply_h(psi1.reshape(du, dd)).reshape(-1)
            h_sub = np.array(
                [[np.dot(psi0, hp0), np.dot(psi0, hp1)], [np.dot(psi1, hp0), np.dot(psi1, hp1)]],
                dtype=np.float64,
            )
            ev2, ec2 = np.linalg.eigh(0.5 * (h_sub + h_sub.T))
            e0 = float(ev2[0])
            gap = float(max(0.0, ev2[1] - ev2[0]))
            psi0 = ec2[0, 0] * psi0 + ec2[1, 0] * psi1
            psi0 /= float(np.linalg.norm(psi0))

    return e0, gap, psi0.reshape(du, dd)


def _lanczos_spectral_poles(
    apply_h,
    seed_mat: np.ndarray,
    *,
    e0: float,
    is_addition: bool,
    n_poles: int = 80,
    tol: float = 1e-13,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes exact Lehmann/Krylov spectral poles `(pole_omegas, pole_weights)` from the
    unnormalized excitation vector `seed_mat` (`c^dag |psi_0>` if `is_addition=True`, else `c |psi_0>`):
      - `sum(pole_weights) == ||seed_mat||_F^2` to machine precision,
      - `pole_omegas = +(E_m^{(+)} - E_0)` for particle addition (`is_addition=True`),
      - `pole_omegas = -(E_m^{(-)} - E_0) = E_0 - E_m^{(-)}` for hole removal (`is_addition=False`).
    Uses full Krylov reorthogonalization so zero ghost poles appear even at `n_poles ~ 100`.
    """
    du, dd = seed_mat.shape
    dim = du * dd
    v_flat = seed_mat.reshape(-1).astype(np.float64, copy=True)
    norm_sq = float(np.dot(v_flat, v_flat))
    if dim == 0 or norm_sq < 1e-28:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    v = v_flat / math.sqrt(norm_sq)
    m_max = min(int(n_poles), dim)
    alphas: List[float] = []
    betas: List[float] = []
    basis: List[np.ndarray] = []
    v_prev = np.zeros(dim, dtype=np.float64)
    b_prev = 0.0

    for it in range(m_max):
        basis.append(v)
        w = apply_h(v.reshape(du, dd)).reshape(-1)
        if it > 0:
            w -= b_prev * v_prev
        a_k = float(np.dot(v, w))
        alphas.append(a_k)
        w -= a_k * v
        if len(basis) >= 2:
            b_mat = np.column_stack(basis)
            w -= b_mat @ (b_mat.T @ w)
        b_k = float(np.linalg.norm(w))
        if b_k < tol or it == m_max - 1:
            break
        betas.append(b_k)
        v_prev = v
        v = w / b_k
        b_prev = b_k

    tri = np.diag(np.asarray(alphas, dtype=np.float64))
    for ki, bk in enumerate(betas):
        tri[ki, ki + 1] = bk
        tri[ki + 1, ki] = bk
    ev_t, ec_t = np.linalg.eigh(tri)
    weights = norm_sq * (ec_t[0, :] ** 2)
    omegas = (ev_t - float(e0)) if is_addition else (float(e0) - ev_t)
    keep = weights > 1e-16
    return omegas[keep], weights[keep]


class SingleImpurityAndersonChain:
    r"""
    1D Single-Impurity Anderson Model (SIAM) / Kondo Impurity coupled to a 1D tight-binding
    or correlated Hubbard Tomonaga-Luttinger-liquid conduction bath:

        H = eps_f (n_{0,up} + n_{0,dn}) + U n_{0,up} n_{0,dn} - hz_imp S_0^z
            - V_hyb sum_{s in {up,dn}} (c_{0,s}^dag c_{1,s} + c_{1,s}^dag c_{0,s})
            - t sum_{<ij>_bath, s} (c_{i,s}^dag c_{j,s} + h.c.)
            + U_bath sum_{i=1}^{L-1} n_{i,up} n_{i,dn}
            - mu_bath sum_{i=1}^{L-1} (n_{i,up} + n_{i,dn})

    Site `0` is the localized impurity `f`-orbital; sites `1 .. L - 1` form the `L_bath = L - 1`
    conduction bath (`bc = 'open'` Wilson/chain geometry by default, or `'periodic'` closing bath
    sites `L - 1` and `1`). When `eps_f is None`, defaults to the particle-hole symmetric point
    `eps_f = -U / 2`.
    """

    def __init__(
        self,
        n_sites: int = 8,
        *,
        bc: str = "open",
        t: float = 1.0,
        V_hyb: float = 0.5,
        U: float = 4.0,
        eps_f: float | None = None,
        U_bath: float = 0.0,
        mu_bath: float = 0.0,
        hz_imp: float = 0.0,
        hz: float = 0.0,
        n_up: int | None = None,
        n_down: int | None = None,
        n_elec: int | None = None,
    ) -> None:
        if int(n_sites) < 2:
            raise ValueError(f"SingleImpurityAndersonChain requires n_sites >= 2 (1 impurity + >=1 bath), got {n_sites}")
        if int(n_sites) > 62:
            raise ValueError(f"SingleImpurityAndersonChain n_sites={n_sites} exceeds 62-orbital bitmask limit.")
        self.n_sites = int(n_sites)
        self.n_bath = self.n_sites - 1
        bc_norm = str(bc).strip().lower()
        if bc_norm in ("periodic", "torus", "pbc", "ring"):
            self.periodic_bath = True
            self.bc = "periodic"
        elif bc_norm in ("open", "obc"):
            self.periodic_bath = False
            self.bc = "open"
        else:
            raise ValueError(f"Unknown boundary condition bc={bc!r}; expected 'open' or 'periodic'.")
        self.t = float(t)
        self.V_hyb = float(V_hyb)
        self.U = float(U)
        self.eps_f = (-0.5 * self.U) if (eps_f is None) else float(eps_f)
        self.U_bath = float(U_bath)
        self.mu_bath = float(mu_bath)
        self.hz_imp = float(hz_imp)
        self.hz = float(hz)

        if n_up is not None and n_down is not None:
            self.n_up = int(n_up)
            self.n_down = int(n_down)
            if n_elec is not None and int(n_elec) != self.n_up + self.n_down:
                raise ValueError(
                    f"Inconsistent particle counts: n_up={self.n_up}, n_down={self.n_down}, n_elec={n_elec}"
                )
        elif n_up is not None and n_elec is not None:
            self.n_up = int(n_up)
            self.n_down = int(n_elec) - self.n_up
        elif n_down is not None and n_elec is not None:
            self.n_down = int(n_down)
            self.n_up = int(n_elec) - self.n_down
        elif n_up is not None or n_down is not None:
            raise ValueError(
                "Partial spin-sector specification (only n_up or only n_down without n_elec) is ambiguous"
            )
        elif n_elec is not None:
            ne = int(n_elec)
            self.n_up = (ne + 1) // 2
            self.n_down = ne // 2
        else:
            self.n_up = (self.n_sites + 1) // 2
            self.n_down = self.n_sites // 2
        if not (0 <= self.n_up <= self.n_sites and 0 <= self.n_down <= self.n_sites):
            raise ValueError(
                f"Invalid spin sector (n_up={self.n_up}, n_down={self.n_down}) for L={self.n_sites} sites"
            )
        self.n_elec = self.n_up + self.n_down
        self.P = 2 * self.n_sites

    @property
    def sector_dimension(self) -> int:
        return int(math.comb(self.n_sites, self.n_up) * math.comb(self.n_sites, self.n_down))

    @property
    def target_fermion_parity(self) -> int:
        return 1 if (self.n_elec % 2 == 0) else -1

    @property
    def is_particle_hole_symmetric(self) -> bool:
        return (
            not self.periodic_bath
            and abs(self.eps_f + 0.5 * self.U) < 1e-11
            and abs(self.U_bath) < 1e-12
            and abs(self.mu_bath) < 1e-12
            and abs(self.hz_imp) < 1e-12
            and abs(self.hz) < 1e-12
            and self.n_elec == self.n_sites
        )

    @property
    def hybridization_gamma0(self) -> float:
        """Wide-band band-center hybridization scale `Gamma_0 = V_hyb^2 / max(|t|, 1e-12)`."""
        return (self.V_hyb * self.V_hyb) / max(abs(self.t), 1e-12)

    def hop_bonds(self) -> List[Tuple[int, int, float]]:
        bonds: List[Tuple[int, int, float]] = []
        if abs(self.V_hyb) > 0.0:
            bonds.append((0, 1, self.V_hyb))
        for i in range(1, self.n_sites - 1):
            if abs(self.t) > 0.0:
                bonds.append((i, i + 1, self.t))
        if self.periodic_bath and self.n_bath >= 3 and abs(self.t) > 0.0:
            bonds.append((1, self.n_sites - 1, self.t))
        return bonds

    def charge_components(self) -> List[List[int]]:
        """Groups of sites connected by hopping; the electron number of each group is conserved."""
        return connected_groups(self.n_sites, [bond[:2] for bond in self.hop_bonds()])

    def single_particle_hamiltonian(self, spin: str = "up") -> np.ndarray:
        """Constructs the `L x L` single-particle matrix `h_{1p}` (exact at `U = U_bath = 0`)."""
        L = self.n_sites
        h1 = np.zeros((L, L), dtype=np.float64)
        sgn_z = 1.0 if spin == "up" else -1.0
        h1[0, 0] = self.eps_f - 0.5 * sgn_z * (self.hz_imp + self.hz)
        for i in range(1, L):
            h1[i, i] = -self.mu_bath - 0.5 * sgn_z * self.hz
        for i, j, amp in self.hop_bonds():
            h1[i, j] -= amp
            h1[j, i] -= amp
        return h1

    def exact_noninteracting_impurity_gf(
        self,
        omega_grid: np.ndarray,
        *,
        eta: float = 0.08,
        spin: str = "up",
    ) -> np.ndarray:
        """Exact `U = U_bath = 0` single-particle resolvent `G_{00}^{(0)}(omega + i*eta) = [(omega + i*eta)I - h_{1p}]_{00}^{-1}`."""
        h1 = self.single_particle_hamiltonian(spin=spin)
        ev, ec = np.linalg.eigh(h1)
        w0 = ec[0, :] ** 2
        z = omega_grid.astype(np.complex128) + 1j * float(eta)
        return np.sum(w0[None, :] / (z[:, None] - ev[None, :]), axis=1)

    def _build_sector_operator(self, nu: int, nd: int):
        L = self.n_sites
        u_masks, u_map, u_occ = _build_spinless_fermion_basis(L, nu)
        d_masks, d_map, d_occ = _build_spinless_fermion_basis(L, nd)
        du, dd = len(u_masks), len(d_masks)
        hops = self.hop_bonds()
        u_trans = _build_weighted_1p_hop_list(u_masks, u_map, hops)
        d_trans = _build_weighted_1p_hop_list(d_masks, d_map, hops)

        # Diagonal terms: separate 1-body spin-up + 1-body spin-down + 2-body Hubbard U_i n_{i,up} n_{i,dn}
        hz0 = self.hz_imp + self.hz
        v_up = (self.eps_f - 0.5 * hz0) * u_occ[:, 0]
        v_dn = (self.eps_f + 0.5 * hz0) * d_occ[:, 0]
        if (abs(self.mu_bath) > 1e-15 or abs(self.hz) > 1e-15) and L > 1:
            v_up = v_up + (-self.mu_bath - 0.5 * self.hz) * np.sum(u_occ[:, 1:], axis=1)
            v_dn = v_dn + (-self.mu_bath + 0.5 * self.hz) * np.sum(d_occ[:, 1:], axis=1)

        u_vec = np.zeros(L, dtype=np.float64)
        u_vec[0] = self.U
        if abs(self.U_bath) > 1e-15 and L > 1:
            u_vec[1:] = self.U_bath
        has_u = float(np.max(np.abs(u_vec))) > 1e-15
        # Precompute `(du, dd)` diagonal matrix if du * dd <= 800,000 (6.4 MB)
        diag_mat = (
            v_up[:, None]
            + v_dn[None, :]
            + ((u_occ * u_vec[None, :]) @ d_occ.T if has_u else 0.0)
        )

        def apply_h(psi_mat: np.ndarray) -> np.ndarray:
            out = diag_mat * psi_mat
            for src, dst, ws in u_trans:
                np.add.at(out, dst, ws[:, None] * psi_mat[src, :])
            for src, dst, ws in d_trans:
                # Transpose view avoids 2D column scatter overhead
                np.add.at(out.T, dst, ws[:, None] * psi_mat.T[src, :])
            return out

        return {
            "du": du,
            "dd": dd,
            "u_masks": u_masks,
            "u_map": u_map,
            "u_occ": u_occ,
            "d_masks": d_masks,
            "d_map": d_map,
            "d_occ": d_occ,
            "apply_h": apply_h,
        }

    @staticmethod
    def _classify_impurity_regime(
        *,
        U: float,
        gamma0: float,
        hz_imp: float,
        imp_s2: float,
        singlet_sum: float,
        imp_occ: float,
    ) -> str:
        if abs(U) < 1e-9:
            return "free_resonant_level"
        if abs(hz_imp) > 0.25 * max(gamma0, 0.1):
            return "zeeman_polarized_local_moment"
        if abs(imp_occ - 1.0) > 0.30:
            return "mixed_valence_regime"
        if imp_s2 >= 0.48 and singlet_sum <= -0.25:
            return "kondo_local_moment_singlet"
        return "weak_to_intermediate_correlated_impurity"

    @staticmethod
    def _estimate_screening_half_radius(
        cum_s2: Sequence[float],
        imp_s2: float,
    ) -> float | None:
        """Linearly interpolates the distance `R_{1/2}` where `<S_cloud(R)^2>` falls below `0.5 * <S_f^2>`."""
        if len(cum_s2) < 2 or imp_s2 <= 1e-9:
            return None
        target = 0.5 * float(imp_s2)
        if float(cum_s2[-1]) > target:
            return None
        prev = float(cum_s2[0])
        for r in range(1, len(cum_s2)):
            cur = float(cum_s2[r])
            if cur <= target:
                denom = max(1e-12, prev - cur)
                frac = max(0.0, min(1.0, (prev - target) / denom))
                return float((r - 1) + frac)
            prev = cur
        return None

    def exact_sector_ed(
        self,
        *,
        compute_gap: bool = True,
        compute_spectral: bool = True,
        omega_min: float | None = None,
        omega_max: float | None = None,
        num_omega: int = 241,
        eta: float = 0.12,
        lanczos_poles: int = 80,
        max_iter: int = 160,
        tol: float = 1e-12,
        seed: int = 42,
        use_cpp: bool = True,
    ) -> Dict[str, Any]:
        """
        Matrix-free canonical `(N_up, N_dn)` sector Lanczos ED (`dim <= 650,000`) with exact
        Kondo screening-cloud `<S^2>(R)` profile and continued-fraction local retarded Green's function.
        """
        dim = self.sector_dimension
        if dim > MAX_IMPURITY_SECTOR_ED_DIM:
            raise ValueError(
                f"Anderson impurity sector dimension {dim:,} exceeds {MAX_IMPURITY_SECTOR_ED_DIM:,}; "
                "use 12-coset Fermionic CAMPS (`camps`) or DMRG (`mps`)."
            )

        w_bound = max(4.0 * max(abs(self.t), 0.25), 0.85 * abs(self.U) + 2.5 * max(abs(self.t), abs(self.V_hyb), 0.25))
        w_min = (-w_bound) if (omega_min is None) else float(omega_min)
        w_max = (+w_bound) if (omega_max is None) else float(omega_max)

        eng = None
        if use_cpp and HAS_CPP and hasattr(_cpp, "AndersonImpurityCpp"):
            if abs(self.hz) <= 1e-15:
                eng = _cpp.AndersonImpurityCpp(
                    self.n_sites,
                    self.periodic_bath,
                    self.t,
                    self.V_hyb,
                    self.U,
                    self.eps_f,
                    self.U_bath,
                    self.mu_bath,
                    self.hz_imp,
                    self.n_up,
                    self.n_down,
                )
            else:
                try:
                    eng = _cpp.AndersonImpurityCpp(
                        self.n_sites,
                        self.periodic_bath,
                        self.t,
                        self.V_hyb,
                        self.U,
                        self.eps_f,
                        self.U_bath,
                        self.mu_bath,
                        self.hz_imp,
                        self.n_up,
                        self.n_down,
                        self.hz,
                    )
                except TypeError:
                    eng = None
        if eng is not None:
            cpp_res = dict(
                eng.exact_sector_ed(
                    bool(compute_gap),
                    bool(compute_spectral),
                    float(w_min),
                    float(w_max),
                    int(num_omega),
                    float(eta),
                    int(lanczos_poles),
                    int(max_iter),
                    float(tol),
                    int(seed),
                )
            )
            # Convert Eigen vectors to plain lists and attach non-interacting resolvent error if U == U_bath == 0
            for k_arr in (
                "local_density",
                "local_sz",
                "local_double_occupancy",
                "local_s2_profile",
                "impurity_spin_corr",
                "cumulative_screening_s2",
                "block_s2_profile",
                "block_sz2_profile",
                "omega_grid",
                "spectral_A_imp",
                "spectral_A_up",
                "spectral_A_down",
                "greens_re_imp",
                "greens_im_imp",
            ):
                if k_arr in cpp_res and isinstance(cpp_res[k_arr], np.ndarray):
                    cpp_res[k_arr] = cpp_res[k_arr].tolist()
            if compute_spectral and abs(self.U) < 1e-12 and abs(self.U_bath) < 1e-12 and "omega_grid" in cpp_res:
                w_arr = np.asarray(cpp_res["omega_grid"], dtype=np.float64)
                g0_up = self.exact_noninteracting_impurity_gf(w_arr, eta=eta, spin="up")
                g0_dn = self.exact_noninteracting_impurity_gf(w_arr, eta=eta, spin="down")
                g0_avg = 0.5 * (g0_up + g0_dn)
                g_num = np.asarray(cpp_res["greens_re_imp"], dtype=np.float64) + 1j * np.asarray(
                    cpp_res["greens_im_imp"], dtype=np.float64
                )
                cpp_res["noninteracting_gf_max_error"] = float(np.max(np.abs(g_num - g0_avg)))
            return cpp_res

        t0 = time.perf_counter()
        L = self.n_sites
        sec = self._build_sector_operator(self.n_up, self.n_down)
        apply_h = sec["apply_h"]
        du, dd = sec["du"], sec["dd"]
        u_masks, u_map, u_occ = sec["u_masks"], sec["u_map"], sec["u_occ"]
        d_masks, d_map, d_occ = sec["d_masks"], sec["d_map"], sec["d_occ"]

        e0, gap, psi_mat = _lanczos_ground_real_matrix(
            apply_h, (du, dd), compute_gap=compute_gap, max_iter=max_iter, tol=tol, seed=seed
        )
        h_psi = apply_h(psi_mat)
        e0 = float(np.sum(psi_mat * h_psi))
        r_mat = h_psi - e0 * psi_mat
        e_var = max(0.0, float(np.sum(r_mat * r_mat)))
        conv_ed = bool(e_var <= max(1e-10, 1e-8 * max(1.0, e0 * e0)))

        spin_gap: float | None = None
        if (
            compute_gap
            and self.n_up == self.n_down
            and self.n_up < L
            and self.n_down > 0
            and abs(self.hz_imp) < 1e-12
            and abs(self.hz) < 1e-12
        ):
            dim_s1 = math.comb(L, self.n_up + 1) * math.comb(L, self.n_down - 1)
            if dim_s1 <= 200_000:
                sec_s1 = self._build_sector_operator(self.n_up + 1, self.n_down - 1)
                e0_s1, _, _ = _lanczos_ground_real_matrix(
                    sec_s1["apply_h"],
                    (sec_s1["du"], sec_s1["dd"]),
                    compute_gap=False,
                    max_iter=max_iter,
                    tol=tol,
                    seed=seed + 19,
                )
                spin_gap = float(max(0.0, e0_s1 - e0))

        # Half-chain spatial entanglement entropy (cut at L // 2) + Impurity entanglement entropy (cut after site 0)
        def spatial_cut_entropy(l_cut: int) -> Tuple[float, List[float]]:
            low_m = (1 << l_cut) - 1
            u_l = u_masks & low_m
            u_r = u_masks >> l_cut
            d_l = d_masks & low_m
            d_r = d_masks >> l_cut
            nu_r = np.bitwise_count(u_r.astype(np.uint64)) & 1
            nd_l = np.bitwise_count(d_l.astype(np.uint64)) & 1
            bip_sgn = np.where((nu_r[:, None] & nd_l[None, :]) == 1, -1.0, 1.0)
            l_keys = (u_l[:, None] | (d_l[None, :] << l_cut)).reshape(-1)
            r_keys = (u_r[:, None] | (d_r[None, :] << (L - l_cut))).reshape(-1)
            _, l_inv = np.unique(l_keys, return_inverse=True)
            _, r_inv = np.unique(r_keys, return_inverse=True)
            b_mat = np.zeros((int(np.max(l_inv)) + 1, int(np.max(r_inv)) + 1), dtype=np.float64)
            b_mat[l_inv, r_inv] = (bip_sgn * psi_mat).reshape(-1)
            sv = np.linalg.svd(b_mat, compute_uv=False)
            p_sv = np.sort(sv * sv)[::-1]
            p_pos = p_sv[p_sv > 1e-16]
            return float(-np.sum(p_pos * np.log(p_pos))), [float(x) for x in p_sv[:8]]

        s_imp, imp_schmidt = spatial_cut_entropy(1)
        s_half, half_schmidt = spatial_cut_entropy(max(1, L // 2))

        # Densities, double occupancies, and full L x L spin correlation matrix C_{ij} = <S_i . S_j>
        psi_sq = psi_mat * psi_mat
        prob_u = np.sum(psi_sq, axis=1)
        prob_d = np.sum(psi_sq, axis=0)
        n_up_sites = prob_u @ u_occ
        n_dn_sites = prob_d @ d_occ
        local_density = (n_up_sites + n_dn_sites).tolist()
        local_sz = (0.5 * (n_up_sites - n_dn_sites)).tolist()

        uu_corr = (u_occ.T * prob_u[None, :]) @ u_occ
        dd_corr = (d_occ.T * prob_d[None, :]) @ d_occ
        ud_corr = u_occ.T @ psi_sq @ d_occ
        dbl_sites = np.diag(ud_corr)
        local_s2 = (0.75 * (n_up_sites + n_dn_sites - 2.0 * dbl_sites)).tolist()

        # Impurity 4-state probabilities: |0>, |up>, |dn>, |up,dn>
        p_dbl_0 = float(dbl_sites[0])
        p_up_only_0 = max(0.0, float(n_up_sites[0]) - p_dbl_0)
        p_dn_only_0 = max(0.0, float(n_dn_sites[0]) - p_dbl_0)
        p_emp_0 = max(0.0, 1.0 - p_up_only_0 - p_dn_only_0 - p_dbl_0)

        zz_mat = 0.25 * (uu_corr - ud_corr - ud_corr.T + dd_corr)
        ss_mat = zz_mat.copy()
        for i in range(L):
            zz_mat[i, i] = 0.25 * float(n_up_sites[i] + n_dn_sites[i] - 2.0 * dbl_sites[i])
            ss_mat[i, i] = float(local_s2[i])

        def build_1p_hop(masks: np.ndarray, m_map: Mapping[int, int], j_cre: int, i_ann: int):
            p, q = (i_ann, j_cre) if i_ann < j_cre else (j_cre, i_ann)
            btw = ((1 << q) - 1) ^ ((1 << (p + 1)) - 1)
            v = np.flatnonzero(((masks & (1 << i_ann)) != 0) & ((masks & (1 << j_cre)) == 0)).astype(np.int64)
            if len(v) == 0:
                empty = np.zeros(0, dtype=np.int64)
                return empty, empty, np.zeros(0, dtype=np.float64)
            sm = masks[v]
            dm = (sm ^ (1 << i_ann)) | (1 << j_cre)
            dst = np.array([m_map[int(x)] for x in dm], dtype=np.int64)
            par = np.bitwise_count((sm & btw).astype(np.uint64)) & 1
            sgn = np.where(par == 1, -1.0, 1.0)
            return v, dst, sgn

        u_1p = {(i, j): build_1p_hop(u_masks, u_map, i, j) for i in range(L) for j in range(L) if i != j}
        d_1p = {(j, i): build_1p_hop(d_masks, d_map, j, i) for i in range(L) for j in range(L) if i != j}

        # Transverse spin correlation: <S_i^+ S_j^-> = -<c_{i,up}^dag c_{j,up} c_{j,dn}^dag c_{i,dn}> for i != j
        for i in range(L):
            for j in range(i + 1, L):
                su, du_i, sgu = u_1p[(i, j)]
                sd, dd_i, sgd = d_1p[(j, i)]
                if len(su) == 0 or len(sd) == 0:
                    sp_sm = 0.0
                else:
                    # Contraction sum_{a,b} sgu[a] * sgd[b] * psi[du_i[a], dd_i[b]] * psi[su[a], sd[b]]
                    # written as trace/Frobenius product without allocating large outer arrays
                    sub_src = psi_mat[np.ix_(su, sd)] * sgu[:, None]
                    sub_dst = psi_mat[np.ix_(du_i, dd_i)] * sgd[None, :]
                    sp_sm = -float(np.sum(sub_dst * sub_src))
                # <S_i^x S_j^x + S_i^y S_j^y> = 0.5 * (<S_i^+ S_j^-> + <S_i^- S_j^+>) = sp_sm (real)
                ss_mat[i, j] = zz_mat[i, j] + sp_sm
                ss_mat[j, i] = ss_mat[i, j]

        imp_spin_corr = [float(ss_mat[0, r]) for r in range(L)]
        singlet_sum = float(np.sum(ss_mat[0, 1:]))
        cum_s2 = [float(np.sum(ss_mat[: r + 1, : r + 1])) for r in range(L)]
        cum_sz2 = [float(np.sum(zz_mat[: r + 1, : r + 1])) for r in range(L)]
        imp_s2 = float(local_s2[0])
        r_half = self._estimate_screening_half_radius(cum_s2, imp_s2)

        res: Dict[str, Any] = {
            "energy": e0,
            "energy_per_site": e0 / float(L),
            "energy_per_spin": e0 / float(self.P),
            "energy_variance": e_var,
            "converged": conv_ed,
            "gap": gap,
            "spin_gap": spin_gap,
            "half_cut_entropy": s_half,
            "impurity_entanglement_entropy": s_imp,
            "impurity_schmidt_spectrum": imp_schmidt,
            "entanglement_spectrum": half_schmidt,
            "fermion_parity": float(self.target_fermion_parity),
            "fermion_parity_error": 0.0,
            "n_up_expectation": float(self.n_up),
            "n_down_expectation": float(self.n_down),
            "n_elec_expectation": float(self.n_elec),
            "particle_number_variance": 0.0,
            "sector_dimension": dim,
            "hybridization_gamma0": self.hybridization_gamma0,
            "eps_f": self.eps_f,
            "impurity_occupancy": float(local_density[0]),
            "impurity_double_occupancy": p_dbl_0,
            "impurity_state_probabilities": {
                "empty": p_emp_0,
                "up": p_up_only_0,
                "down": p_dn_only_0,
                "double": p_dbl_0,
            },
            "impurity_s2": imp_s2,
            "impurity_bath_singlet_sum": singlet_sum,
            "total_spin_s2": float(cum_s2[-1]),
            "kondo_screening_half_radius": r_half,
            "distances": list(range(L)),
            "block_lengths": list(range(1, L + 1)),
            "local_density": local_density,
            "local_sz": local_sz,
            "local_double_occupancy": [float(x) for x in dbl_sites],
            "local_s2_profile": local_s2,
            "impurity_spin_corr": imp_spin_corr,
            "cumulative_screening_s2": cum_s2,
            "block_s2_profile": cum_s2,
            "block_sz2_profile": cum_sz2,
            "regime_diagnosis": self._classify_impurity_regime(
                U=self.U,
                gamma0=self.hybridization_gamma0,
                hz_imp=self.hz_imp + self.hz,
                imp_s2=imp_s2,
                singlet_sum=singlet_sum,
                imp_occ=float(local_density[0]),
            ),
        }

        if compute_spectral:
            omega_grid = np.linspace(w_min, w_max, max(11, int(num_omega)), dtype=np.float64)
            z_grid = omega_grid.astype(np.complex128) + 1j * float(eta)
            low_win = max(2.0 * float(eta), min(0.6 * max(self.hybridization_gamma0, 0.15), 0.25 * max(abs(self.U), 1.0)))

            def eval_channel_gf(spin_ch: str) -> Tuple[np.ndarray, float, float, float]:
                poles_om: List[np.ndarray] = []
                poles_wt: List[np.ndarray] = []
                if spin_ch == "up":
                    # Particle addition c_{0,up}^dag |psi_0> in (n_up + 1, n_down)
                    if self.n_up < L:
                        sec_p = self._build_sector_operator(self.n_up + 1, self.n_down)
                        valid = np.flatnonzero((u_masks & 1) == 0).astype(np.int64)
                        dst = np.array([sec_p["u_map"][int(m | 1)] for m in u_masks[valid]], dtype=np.int64)
                        # Site 0 has zero occupied sites to its left -> sign is identically +1!
                        seed_p = np.zeros((sec_p["du"], dd), dtype=np.float64)
                        seed_p[dst, :] = psi_mat[valid, :]
                        om_p, wt_p = _lanczos_spectral_poles(
                            sec_p["apply_h"], seed_p, e0=e0, is_addition=True, n_poles=lanczos_poles
                        )
                        poles_om.append(om_p)
                        poles_wt.append(wt_p)
                    # Hole removal c_{0,up} |psi_0> in (n_up - 1, n_down)
                    if self.n_up > 0:
                        sec_m = self._build_sector_operator(self.n_up - 1, self.n_down)
                        valid = np.flatnonzero((u_masks & 1) != 0).astype(np.int64)
                        dst = np.array([sec_m["u_map"][int(m ^ 1)] for m in u_masks[valid]], dtype=np.int64)
                        seed_m = np.zeros((sec_m["du"], dd), dtype=np.float64)
                        seed_m[dst, :] = psi_mat[valid, :]
                        om_m, wt_m = _lanczos_spectral_poles(
                            sec_m["apply_h"], seed_m, e0=e0, is_addition=False, n_poles=lanczos_poles
                        )
                        poles_om.append(om_m)
                        poles_wt.append(wt_m)
                else:
                    up_par_sgn = -1.0 if (self.n_up % 2 == 1) else 1.0
                    if self.n_down < L:
                        sec_p = self._build_sector_operator(self.n_up, self.n_down + 1)
                        valid = np.flatnonzero((d_masks & 1) == 0).astype(np.int64)
                        dst = np.array([sec_p["d_map"][int(m | 1)] for m in d_masks[valid]], dtype=np.int64)
                        seed_p = np.zeros((du, sec_p["dd"]), dtype=np.float64)
                        seed_p[:, dst] = up_par_sgn * psi_mat[:, valid]
                        om_p, wt_p = _lanczos_spectral_poles(
                            sec_p["apply_h"], seed_p, e0=e0, is_addition=True, n_poles=lanczos_poles
                        )
                        poles_om.append(om_p)
                        poles_wt.append(wt_p)
                    if self.n_down > 0:
                        sec_m = self._build_sector_operator(self.n_up, self.n_down - 1)
                        valid = np.flatnonzero((d_masks & 1) != 0).astype(np.int64)
                        dst = np.array([sec_m["d_map"][int(m ^ 1)] for m in d_masks[valid]], dtype=np.int64)
                        seed_m = np.zeros((du, sec_m["dd"]), dtype=np.float64)
                        seed_m[:, dst] = up_par_sgn * psi_mat[:, valid]
                        om_m, wt_m = _lanczos_spectral_poles(
                            sec_m["apply_h"], seed_m, e0=e0, is_addition=False, n_poles=lanczos_poles
                        )
                        poles_om.append(om_m)
                        poles_wt.append(wt_m)

                all_om = np.concatenate(poles_om) if poles_om else np.zeros(0, dtype=np.float64)
                all_wt = np.concatenate(poles_wt) if poles_wt else np.zeros(0, dtype=np.float64)
                g_ret = np.sum(all_wt[None, :] / (z_grid[:, None] - all_om[None, :]), axis=1)
                w_sum = float(np.sum(all_wt))
                m1 = float(np.sum(all_om * all_wt))
                # Part of the broadened lines between -low_win and low_win, whatever the frequency grid resolves.
                inside = np.arctan((low_win - all_om) / float(eta)) + np.arctan((low_win + all_om) / float(eta))
                return g_ret, w_sum, m1, float(np.sum(all_wt * inside)) / math.pi

            g_up, wsum_up, m1_up, low_up = eval_channel_gf("up")
            if self.n_up == self.n_down and abs(self.hz_imp) < 1e-13 and abs(self.hz) < 1e-13:
                g_dn, wsum_dn, m1_dn, low_dn = g_up, wsum_up, m1_up, low_up
            else:
                g_dn, wsum_dn, m1_dn, low_dn = eval_channel_gf("down")

            g_avg = 0.5 * (g_up + g_dn)
            a_up = (-1.0 / math.pi) * np.imag(g_up)
            a_dn = (-1.0 / math.pi) * np.imag(g_dn)
            a_avg = 0.5 * (a_up + a_dn)

            hz0_eff = self.hz_imp + self.hz
            m1_up_exact = (self.eps_f - 0.5 * hz0_eff) + self.U * float(n_dn_sites[0])
            m1_dn_exact = (self.eps_f + 0.5 * hz0_eff) + self.U * float(n_up_sites[0])
            m1_avg = 0.5 * (m1_up + m1_dn)
            m1_avg_exact = 0.5 * (m1_up_exact + m1_dn_exact)

            idx0 = int(np.argmin(np.abs(omega_grid)))
            a0_val = float(a_avg[idx0])
            pos_sat_mask = omega_grid >= max(0.25 * abs(self.U), low_win)
            if np.any(pos_sat_mask) and abs(self.U) > 1e-9:
                pos_sub_w = omega_grid[pos_sat_mask]
                pos_sub_a = a_avg[pos_sat_mask]
                sat_idx = int(np.argmax(pos_sub_a))
                sat_omega = float(pos_sub_w[sat_idx])
                sat_amax = float(pos_sub_a[sat_idx])
            else:
                sat_omega = None
                sat_amax = None

            nonint_err: float | None = None
            if abs(self.U) < 1e-12 and abs(self.U_bath) < 1e-12:
                g0_avg = 0.5 * (
                    self.exact_noninteracting_impurity_gf(omega_grid, eta=eta, spin="up")
                    + self.exact_noninteracting_impurity_gf(omega_grid, eta=eta, spin="down")
                )
                nonint_err = float(np.max(np.abs(g_avg - g0_avg)))

            res.update(
                {
                    "spectral_eta": float(eta),
                    "omega_grid": omega_grid.tolist(),
                    "spectral_A_imp": a_avg.tolist(),
                    "spectral_A_up": a_up.tolist(),
                    "spectral_A_down": a_dn.tolist(),
                    "greens_re_imp": np.real(g_avg).tolist(),
                    "greens_im_imp": np.imag(g_avg).tolist(),
                    "spectral_weight_sum": 0.5 * (wsum_up + wsum_dn),
                    "spectral_first_moment": m1_avg,
                    "spectral_first_moment_exact": m1_avg_exact,
                    "spectral_first_moment_error": abs(m1_avg - m1_avg_exact),
                    "kondo_peak_A0": a0_val,
                    "kondo_low_energy_window": low_win,
                    "kondo_low_energy_weight": 0.5 * (low_up + low_dn),
                    "hubbard_satellite_omega_pos": sat_omega,
                    "hubbard_satellite_A_max": sat_amax,
                    "noninteracting_gf_max_error": nonint_err,
                }
            )

        res["elapsed_s"] = time.perf_counter() - t0
        return res

    # ------------------------------------------------------------------
    # Jordan-Wigner Pauli Hamiltonian & 12-Coset Parity-Even Fermionic CAMPS
    # ------------------------------------------------------------------
    def build_pauli_hamiltonian(self, *, penalty_weight: float = 0.0) -> Tuple[float, PauliSumTable]:
        """
        Compiles `H_SIAM` (+ optional canonical-sector penalty `Lambda * [(N_up - n_up)^2 + (N_dn - n_dn)^2]`,
        which vanishes identically on the target `(n_up, n_down)` subspace) into `(const_shift, PauliSumTable)`
        using interleaved site-spin ordering `(0^, 0v, 1^, 1v, ..., (L-1)^, (L-1)v)`.
        """
        P = self.P
        c0_tot = 0.0
        raw_terms: List[Tuple[float, List[Tuple[int, str]]]] = []

        def add_monomial(ops: Sequence[Tuple[int, bool]], coeff: float) -> None:
            nonlocal c0_tot
            if abs(coeff) < 1e-15:
                return
            c_sh, t_list = fermion_monomial_hermitian_pauli_terms(P, ops, coeff=coeff)
            c0_tot += c_sh
            raw_terms.extend(t_list)

        # Impurity on-site level, Zeeman, and Hubbard U
        hz0 = self.hz_imp + self.hz
        add_monomial([(0, True), (0, False)], self.eps_f - 0.5 * hz0)
        add_monomial([(1, True), (1, False)], self.eps_f + 0.5 * hz0)
        if abs(self.U) > 1e-15:
            add_monomial([(0, True), (0, False), (1, True), (1, False)], self.U)

        # Bath chemical potential, uniform Zeeman hz, & optional bath Hubbard U_bath
        eb_up = -self.mu_bath - 0.5 * self.hz
        eb_dn = -self.mu_bath + 0.5 * self.hz
        for i in range(1, self.n_sites):
            qu, qd = 2 * i, 2 * i + 1
            if abs(eb_up) > 1e-15:
                add_monomial([(qu, True), (qu, False)], eb_up)
            if abs(eb_dn) > 1e-15:
                add_monomial([(qd, True), (qd, False)], eb_dn)
            if abs(self.U_bath) > 1e-15:
                add_monomial([(qu, True), (qu, False), (qd, True), (qd, False)], self.U_bath)

        # Hopping terms (-2 * amp * 0.5 * (c_i^dag c_j + c_j^dag c_i))
        for i, j, amp in self.hop_bonds():
            for sp in (0, 1):
                qi, qj = 2 * i + sp, 2 * j + sp
                add_monomial([(qi, True), (qj, False)], -2.0 * amp)

        if penalty_weight > 0.0:
            lam = float(penalty_weight)
            # n_q = (1 - Z_q) / 2 => sum_{i} n_{i,s} - N_s = (L/2 - N_s) - (1/2) sum_i Z_{2i+s}
            for sp, n_targ in ((0, self.n_up), (1, self.n_down)):
                alpha = 0.5 * float(self.n_sites) - float(n_targ)
                c0_tot += lam * (alpha * alpha + 0.25 * float(self.n_sites))
                for i in range(self.n_sites):
                    qi = 2 * i + sp
                    if abs(alpha) > 1e-15:
                        raw_terms.append((-lam * alpha, [(qi, "z")]))
                    for j in range(i + 1, self.n_sites):
                        qj = 2 * j + sp
                        raw_terms.append((0.5 * lam, [(qi, "z"), (qj, "z")]))

        tab = deduplicate_pauli_terms(P, raw_terms)
        return float(c0_tot), tab


def run_anderson_impurity_camps(
    model: SingleImpurityAndersonChain,
    *,
    method: str = "camps",
    chi_max: int = 24,
    n_sweeps: int = 8,
    n_trials: int = 2,
    penalty_weight: float | None = None,
    compute_variance: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Solves `SingleImpurityAndersonChain` via 12-coset parity-even (`Z_2^F`) Fermionic CAMPS
    (`method='camps'`), 4-coset `U(1)_N` CAMPS (`method='camps_u1'`), or Jordan-Wigner 2-site
    DMRG (`method='mps'`), evaluating exact unpenalized `<H^2> - <H>^2` variance, global
    fermion parity `<(-1)^N>`, `<S_i^2>`, `<S_f . s_r>`, and `<S_cloud(R)^2>`.
    """
    t0 = time.perf_counter()
    L = model.n_sites
    P = model.P
    m_norm = str(method).strip().lower()
    if m_norm in ("mps", "dmrg", "fermionic_mps"):
        camps_mode = "mps"
        cosets = CL2_PARITY_EVEN_FERMION_COSETS
        space_lbl = "none_standard_jw_mps"
    elif m_norm in ("camps_u1", "fermionic_camps_u1"):
        camps_mode = "camps"
        cosets = CL2_U1_NUMBER_CONSERVING_COSETS
        space_lbl = "4_coset_u1_number_conserving"
    elif m_norm in ("camps", "fermionic_camps"):
        camps_mode = "camps"
        cosets = CL2_PARITY_EVEN_FERMION_COSETS
        space_lbl = "12_coset_z2f_parity_even"
    else:
        raise ValueError(
            f"Unknown method {method!r} for run_anderson_impurity_camps; expected 'camps', 'camps_u1', or 'mps'."
        )

    e_scale = max(
        abs(model.t)
        + abs(model.V_hyb)
        + abs(model.U)
        + abs(model.eps_f)
        + abs(model.mu_bath)
        + abs(model.U_bath)
        + abs(model.hz_imp)
        + abs(model.hz),
        1.0,
    )
    lam = max(10.0, 6.0 * e_scale) if (penalty_weight is None) else float(penalty_weight)

    c0_phys, tab_phys = model.build_pauli_hamiltonian(penalty_weight=0.0)
    c0_opt, tab_opt = model.build_pauli_hamiltonian(penalty_weight=lam)
    adapter = _PenalizedFermionPauliAdapter(P, tab_opt, phys_table=tab_phys, phys_const=c0_phys)
    tot_trials = max(1, int(n_trials))
    adapter.n_trials = tot_trials

    def build_parity_graded_seed_mps(
        tr_rng: np.random.Generator,
        imp_occ: Tuple[int, int] | None = None,
    ) -> List[np.ndarray]:
        # A fixed impurity needs more starting states: two-site updates cannot reach a cut sector that none of them has
        k_states = min(max(3, int(chi_max)), 8 if imp_occ is None else 32)
        bitstrings: List[np.ndarray] = []

        if imp_occ is not None:
            iu, idn = int(imp_occ[0]), int(imp_occ[1])
            bath_sites = list(range(1, L))
            rem_u = model.n_up - iu
            rem_d = model.n_down - idn
            b1 = np.zeros(P, dtype=np.uint8)
            b1[0] = iu
            b1[1] = idn
            # Staggered bath spins, as in the coupled chain (all up spins on one side is a poor start: sweeps get stuck)
            for x in (bath_sites[0::2] + bath_sites[1::2])[:rem_u]:
                b1[2 * x] = 1
            for x in (bath_sites[1::2] + bath_sites[0::2][::-1])[:rem_d]:
                b1[2 * x + 1] = 1
            bitstrings.append(b1)
            while len(bitstrings) < k_states:
                bk = np.zeros(P, dtype=np.uint8)
                bk[0] = iu
                bk[1] = idn
                if rem_u > 0:
                    for x in tr_rng.choice(bath_sites, size=rem_u, replace=False):
                        bk[2 * int(x)] = 1
                if rem_d > 0:
                    for x in tr_rng.choice(bath_sites, size=rem_d, replace=False):
                        bk[2 * int(x) + 1] = 1
                bitstrings.append(bk)
        else:
            # 1. Impurity singly occupied (up) + staggered bath spins
            b1 = np.zeros(P, dtype=np.uint8)
            u_sites = list(range(0, L, 2))[: model.n_up]
            for x in range(L):
                if len(u_sites) == model.n_up:
                    break
                if x not in u_sites:
                    u_sites.append(x)
            d_sites = list(range(1, L, 2))[: model.n_down]
            for x in range(L - 1, -1, -1):
                if len(d_sites) == model.n_down:
                    break
                if x not in d_sites:
                    d_sites.append(x)
            for x in u_sites:
                b1[2 * x] = 1
            for x in d_sites:
                b1[2 * x + 1] = 1
            bitstrings.append(b1)

            # 2. Opposite-spin Kondo singlet partner (impurity down, bath neighbor up)
            if model.n_up == model.n_down:
                b2 = np.zeros(P, dtype=np.uint8)
                for x in range(L):
                    b2[2 * x] = b1[2 * x + 1]
                    b2[2 * x + 1] = b1[2 * x]
                bitstrings.append(b2)

            while len(bitstrings) < k_states:
                bk = np.zeros(P, dtype=np.uint8)
                for x in tr_rng.choice(L, size=model.n_up, replace=False):
                    bk[2 * int(x)] = 1
                for x in tr_rng.choice(L, size=model.n_down, replace=False):
                    bk[2 * int(x) + 1] = 1
                bitstrings.append(bk)

        k_act = len(bitstrings)
        amps = tr_rng.normal(size=k_act) + 0.25j * tr_rng.normal(size=k_act)
        amps[0] = 1.4 + 0.0j
        if imp_occ is None and k_act >= 2 and model.n_up == model.n_down:
            amps[1] = 1.4 + 0.0j
        amps /= float(np.linalg.norm(amps))

        cum_par = np.array([np.cumsum(bs, dtype=np.int64) & 1 for bs in bitstrings], dtype=np.int64)
        tensors: List[np.ndarray] = []
        for q in range(P):
            dl = 1 if q == 0 else k_act
            dr = 1 if q == P - 1 else k_act
            ten = np.zeros((dl, 2, dr), dtype=np.complex128)
            for k_i, bs in enumerate(bitstrings):
                occ_b = int(bs[q])
                rl = 0 if q == 0 else k_i
                rr = 0 if q == P - 1 else k_i
                ten[rl, occ_b, rr] += amps[k_i] if q == 0 else 1.0
                if dl > 1 and dr > 1 and (imp_occ is None or q >= 2):
                    tp = int(cum_par[k_i, q])
                    partners = [kp for kp in range(dr) if kp != rr and int(cum_par[kp, q]) == tp]
                    if partners:
                        ten[rl, occ_b, partners[k_i % len(partners)]] += 0.02 * (
                            tr_rng.normal() + 0.4j * tr_rng.normal()
                        )
            tensors.append(ten)
        # Right-canonicalize MPS (matching C++ impurity_eigen.hpp and Left->Right first sweep in CliffordAugmentedMPS.run)
        for q in range(P - 1, 0, -1):
            dl, _, dr = tensors[q].shape
            u_m, sv, vh = np.linalg.svd(tensors[q].reshape(dl, 2 * dr), full_matrices=False)
            rk = max(1, min(int(chi_max), len(sv)))
            tensors[q] = vh[:rk, :].reshape(rk, 2, dr)
            tensors[q - 1] = np.tensordot(tensors[q - 1], u_m[:, :rk] @ np.diag(sv[:rk]), axes=([2], [0]))
        nrm0 = float(np.linalg.norm(tensors[0]))
        if nrm0 > 1.0e-15:
            tensors[0] = tensors[0] / nrm0
        return tensors

    # At V_hyb == 0 the impurity is disconnected from the bath, so 2-site sweeps cannot move electrons across the
    # zero-hopping link: evaluate every valid (n_imp_up, n_imp_dn) partition and keep the lowest energy.
    imp_partitions: List[Tuple[int, int] | None] = [None]
    if abs(float(model.V_hyb)) <= 1.0e-12:
        valid_parts = [
            (iu, idn)
            for iu in (0, 1)
            for idn in (0, 1)
            if 0 <= model.n_up - iu <= L - 1 and 0 <= model.n_down - idn <= L - 1
        ]
        if len(valid_parts) >= 2:
            imp_partitions = list(valid_parts)

    runs = [(p_idx, part, tr_idx, False) for p_idx, part in enumerate(imp_partitions) for tr_idx in range(tot_trials)]
    links = links_between_groups(model.charge_components())
    if links not in ([], [(0, 1)]):  # without hopping in the bath, its sites keep their electrons as well
        runs.append((len(imp_partitions), None, 0, True))
    best_solver: CliffordAugmentedMPS | None = None
    best_e_opt = float("inf")
    best_res_opt: Dict[str, Any] = {}
    for p_idx, part, tr_idx, between_groups in runs:
        adapter.trial_idx = tr_idx
        tr_seed = int(seed) + 1009 * tr_idx + 7919 * p_idx
        init_mps = build_parity_graded_seed_mps(np.random.default_rng(tr_seed), imp_occ=part)
        if between_groups:
            modes = [(2 * i + s, 2 * j + s) for i, j in links for s in (0, 1)]
            largest = max(abs(v) for v in (model.t, model.V_hyb, model.U, model.eps_f, model.mu_bath, model.U_bath, model.hz_imp, model.hz))
            init_mps = start_state_between_groups(tab_opt, modes, largest, chi_max=int(chi_max), seed=tr_seed)
        solver = CliffordAugmentedMPS(
            adapter,
            chi_max=int(chi_max),
            mode=camps_mode,
            use_flux_init=False,
            seed=tr_seed,
            init_tensors=init_mps,
            cosets=cosets,
        )
        r_opt = solver.run(n_sweeps=int(n_sweeps), polish_sweeps=2)
        e_cand = float(r_opt["energy"]) + c0_opt
        if e_cand < best_e_opt:
            best_e_opt = e_cand
            best_solver = solver
            best_res_opt = r_opt

    assert best_solver is not None
    e_phys = c0_phys + float(np.sum(best_solver.measure_pauli_table(tab_phys)))
    var_phys: float | None = None
    if compute_variance:
        c2, tab_sq = build_pauli_table_squared(tab_phys)
        e_sq = (
            (c0_phys * c0_phys)
            + 2.0 * c0_phys * (e_phys - c0_phys)
            + c2
            + float(np.sum(best_solver.measure_pauli_table(tab_sq)))
        )
        var_phys = max(0.0, float(e_sq - e_phys * e_phys))

    def eval_raw_obs(raw_paulis: Sequence[Tuple[float, List[Tuple[int, str]]]], c_shift: float = 0.0) -> float:
        tb = deduplicate_pauli_terms(P, list(raw_paulis))
        if tb.num_terms == 0:
            return float(c_shift)
        return float(c_shift + float(np.sum(best_solver.measure_pauli_table(tb))))

    # Global fermion parity (-1)^N = prod_{q=0}^{P-1} Z_q
    f_par = eval_raw_obs([(1.0, [(q, "z") for q in range(P)])])

    # Local occupations n_{i,s} = (1 - Z_{2i+s}) / 2 and double occupancies n_{i,up} n_{i,dn}
    n_up_sites = np.zeros(L, dtype=np.float64)
    n_dn_sites = np.zeros(L, dtype=np.float64)
    dbl_sites = np.zeros(L, dtype=np.float64)
    for i in range(L):
        qu, qd = 2 * i, 2 * i + 1
        zu = eval_raw_obs([(1.0, [(qu, "z")])])
        zd = eval_raw_obs([(1.0, [(qd, "z")])])
        zuzd = eval_raw_obs([(1.0, [(qu, "z"), (qd, "z")])])
        n_up_sites[i] = 0.5 * (1.0 - zu)
        n_dn_sites[i] = 0.5 * (1.0 - zd)
        dbl_sites[i] = 0.25 * (1.0 - zu - zd + zuzd)

    local_density = (n_up_sites + n_dn_sites).tolist()
    local_sz = (0.5 * (n_up_sites - n_dn_sites)).tolist()
    local_s2 = (0.75 * (n_up_sites + n_dn_sites - 2.0 * dbl_sites)).tolist()

    # Full L x L spin correlation matrix C_{ij} = <S_i . S_j>
    zz_mat = np.zeros((L, L), dtype=np.float64)
    ss_mat = np.zeros((L, L), dtype=np.float64)
    for i in range(L):
        zz_mat[i, i] = 0.25 * float(n_up_sites[i] + n_dn_sites[i] - 2.0 * dbl_sites[i])
        ss_mat[i, i] = float(local_s2[i])
        qu_i, qd_i = 2 * i, 2 * i + 1
        for j in range(i + 1, L):
            qu_j, qd_j = 2 * j, 2 * j + 1
            # S_i^z S_j^z = (1/16) (Z_{qd_i} - Z_{qu_i}) (Z_{qd_j} - Z_{qu_j})
            zz_ij = eval_raw_obs(
                [
                    (+0.0625, [(qu_i, "z"), (qu_j, "z")]),
                    (-0.0625, [(qu_i, "z"), (qd_j, "z")]),
                    (-0.0625, [(qd_i, "z"), (qu_j, "z")]),
                    (+0.0625, [(qd_i, "z"), (qd_j, "z")]),
                ]
            )
            # 0.5 * (S_i^+ S_j^- + S_i^- S_j^+) = 0.5 * (c_{i,u}^dag c_{i,d} c_{j,d}^dag c_{j,u} + h.c.)
            c_sh, t_xy = fermion_monomial_hermitian_pauli_terms(
                P,
                [(qu_i, True), (qd_i, False), (qd_j, True), (qu_j, False)],
                coeff=1.0,
            )
            xy_ij = eval_raw_obs(t_xy, c_shift=c_sh)
            zz_mat[i, j] = zz_mat[j, i] = zz_ij
            ss_mat[i, j] = ss_mat[j, i] = zz_ij + xy_ij

    # Particle number variance Var(N)
    n_tot_exp = float(np.sum(n_up_sites + n_dn_sites))
    n2_terms: List[Tuple[float, List[Tuple[int, str]]]] = []
    for p_i in range(P):
        n2_terms.append((-0.5 * float(P), [(p_i, "z")]))
        for p_j in range(p_i + 1, P):
            n2_terms.append((0.5, [(p_i, "z"), (p_j, "z")]))
    n2_exp = eval_raw_obs(n2_terms, c_shift=0.25 * float(P * P + P))
    n_var = max(0.0, n2_exp - n_tot_exp * n_tot_exp)

    imp_spin_corr = [float(ss_mat[0, r]) for r in range(L)]
    singlet_sum = float(np.sum(ss_mat[0, 1:]))
    cum_s2 = [float(np.sum(ss_mat[: r + 1, : r + 1])) for r in range(L)]
    cum_sz2 = [float(np.sum(zz_mat[: r + 1, : r + 1])) for r in range(L)]
    imp_s2 = float(local_s2[0])
    r_half = SingleImpurityAndersonChain._estimate_screening_half_radius(cum_s2, imp_s2)

    p_dbl_0 = float(dbl_sites[0])
    p_up_only_0 = max(0.0, float(n_up_sites[0]) - p_dbl_0)
    p_dn_only_0 = max(0.0, float(n_dn_sites[0]) - p_dbl_0)
    p_emp_0 = max(0.0, 1.0 - p_up_only_0 - p_dn_only_0 - p_dbl_0)
    p_probs = [p for p in (p_emp_0, p_up_only_0, p_dn_only_0, p_dbl_0) if p > 1e-16]
    # Diagonal bound / estimate when C mixes impurity & bath; exact when single-site RDM is diagonal in (n_up, n_dn)
    s_imp_est = float(-sum(p * math.log(p) for p in p_probs))

    bond_ent_list = [float(x) for x in best_solver.bond_entropies]
    half_bond_idx_siam = max(0, min(len(bond_ent_list) - 1, 2 * (L // 2) - 1)) if bond_ent_list else 0
    s_half_mps = bond_ent_list[half_bond_idx_siam] if bond_ent_list else float(best_res_opt["mps_half_cut_entropy"])

    return {
        "energy": float(e_phys),
        "energy_per_site": float(e_phys) / float(L),
        "energy_per_spin": float(e_phys) / float(P),
        "energy_variance": (None if var_phys is None else float(var_phys)),
        "gap": None,
        "spin_gap": None,
        "half_cut_entropy": float(s_half_mps),
        "max_entropy": float(best_res_opt.get("mps_max_entropy", max(bond_ent_list, default=0.0))),
        "bond_entropies": bond_ent_list,
        "n_trials": tot_trials,
        "sweep_energies": [float(x) + c0_opt for x in best_res_opt.get("sweep_energies", [])],
        "impurity_entanglement_entropy": s_imp_est,
        "fermion_parity": float(f_par),
        "fermion_parity_error": abs(float(f_par) - float(model.target_fermion_parity)),
        "n_up_expectation": float(np.sum(n_up_sites)),
        "n_down_expectation": float(np.sum(n_dn_sites)),
        "n_elec_expectation": n_tot_exp,
        "particle_number_variance": n_var,
        "sector_dimension": model.sector_dimension,
        "num_clifford_gates": len(best_solver.clifford_gates),
        "clifford_gates": [[str(g[0]), int(g[1]), int(g[2])] for g in best_solver.clifford_gates],
        "disentangle_moves": int(best_res_opt.get("disentangle_moves", 0)),
        "max_bond_dim_used": int(best_res_opt.get("max_bond_dim_used", chi_max)),
        "mps_max_entropy": float(best_res_opt.get("mps_max_entropy", 0.0)),
        "effective_pauli_terms": int(best_res_opt.get("effective_pauli_terms", tab_phys.num_terms)),
        "effective_mean_pauli_weight": float(best_res_opt.get("effective_mean_pauli_weight", 0.0)),
        "effective_max_pauli_weight": int(best_res_opt.get("effective_max_pauli_weight", 0)),
        "effective_mean_pauli_span": float(best_res_opt.get("effective_mean_pauli_span", 0.0)),
        "effective_max_pauli_span": int(best_res_opt.get("effective_max_pauli_span", 0)),
        "clifford_coset_space": space_lbl,
        "hybridization_gamma0": model.hybridization_gamma0,
        "eps_f": model.eps_f,
        "impurity_occupancy": float(local_density[0]),
        "impurity_double_occupancy": p_dbl_0,
        "impurity_state_probabilities": {
            "empty": p_emp_0,
            "up": p_up_only_0,
            "down": p_dn_only_0,
            "double": p_dbl_0,
        },
        "impurity_s2": imp_s2,
        "impurity_bath_singlet_sum": singlet_sum,
        "total_spin_s2": float(cum_s2[-1]),
        "kondo_screening_half_radius": r_half,
        "distances": list(range(L)),
        "block_lengths": list(range(1, L + 1)),
        "local_density": local_density,
        "local_sz": local_sz,
        "local_double_occupancy": [float(x) for x in dbl_sites],
        "local_s2_profile": local_s2,
        "impurity_spin_corr": imp_spin_corr,
        "cumulative_screening_s2": cum_s2,
        "block_s2_profile": cum_s2,
        "block_sz2_profile": cum_sz2,
        "regime_diagnosis": SingleImpurityAndersonChain._classify_impurity_regime(
            U=model.U,
            gamma0=model.hybridization_gamma0,
            hz_imp=model.hz_imp + model.hz,
            imp_s2=imp_s2,
            singlet_sum=singlet_sum,
            imp_occ=float(local_density[0]),
        ),
        "elapsed_s": time.perf_counter() - t0,
    }


class SpinHalfXXZChain:
    r"""
    Canonical `U(1)_{S^z}` sector-projected 1D Spin-1/2 XXZ / Heisenberg Tomonaga-Luttinger-liquid
    solver (`dim <= 650,000`, up to `L = 20` spins in `2^20` Hilbert space) with optional
    non-magnetic site vacancies (`vacancy_sites`) or Eggert-Affleck impurity bond (`J_imp`):

        H = sum_{<ij>} J_{ij} [ S_i^x S_j^x + S_i^y S_j^y + Delta S_i^z S_j^z ] - hz sum_i S_i^z

    Evaluates exact `<S_i . S_j>`, block spin fluctuations `<S_R^2>` and `<(S_R^z)^2>`, and the
    parameter-free CFT / Bethe-ansatz chord-logarithm reference [Song et al., PRB 85, 035409 (2012)].
    """

    def __init__(
        self,
        n_sites: int = 12,
        *,
        bc: str = "periodic",
        J: float = 1.0,
        delta: float = 1.0,
        hz: float = 0.0,
        sz_twice_target: int | None = None,
        vacancy_sites: Sequence[int] = (),
        impurity_bond: int | None = None,
        J_imp: float | None = None,
    ) -> None:
        if int(n_sites) < 2:
            raise ValueError(f"SpinHalfXXZChain requires n_sites >= 2, got {n_sites}")
        self.n_sites = int(n_sites)
        bc_norm = str(bc).strip().lower()
        if bc_norm in ("periodic", "torus", "pbc", "ring"):
            self.periodic = True
            self.bc = "periodic"
        elif bc_norm in ("open", "obc"):
            self.periodic = False
            self.bc = "open"
        else:
            raise ValueError(f"Unknown boundary condition bc={bc!r}; expected 'open' or 'periodic'.")
        self.J = float(J)
        self.delta = float(delta)
        self.hz = float(hz)
        self.vacancy_sites = tuple(sorted({int(v) for v in vacancy_sites}))
        for v in self.vacancy_sites:
            if v < 0 or v >= self.n_sites:
                raise ValueError(f"vacancy site {v} out of range [0, {self.n_sites})")
        if (impurity_bond is None) != (J_imp is None):
            raise ValueError("impurity_bond and J_imp must either both be provided or both be None.")
        self.impurity_bond = None if impurity_bond is None else int(impurity_bond)
        self.J_imp = None if J_imp is None else float(J_imp)
        if self.impurity_bond is not None:
            max_b = self.n_sites if self.periodic else (self.n_sites - 1)
            if not (0 <= self.impurity_bond < max_b):
                raise ValueError(f"impurity_bond {self.impurity_bond} out of range [0, {max_b})")

        n_active = self.n_sites - len(self.vacancy_sites)
        if sz_twice_target is None:
            self.sz_twice_target = 0 if (n_active % 2 == 0) else 1
        else:
            self.sz_twice_target = int(sz_twice_target)
        if (n_active - self.sz_twice_target) % 2 != 0 or abs(self.sz_twice_target) > n_active:
            raise ValueError(
                f"Incompatible 2*S_tot^z = {self.sz_twice_target} for {n_active} active spin-1/2 sites"
            )
        self.n_up_active = (n_active + self.sz_twice_target) // 2

    def exact_sector_ed(
        self,
        *,
        compute_gap: bool = False,
        max_iter: int = 160,
        tol: float = 1e-12,
        seed: int = 42,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        L = self.n_sites
        vac_set = set(self.vacancy_sites)
        active_sites = [i for i in range(L) if i not in vac_set]
        n_act = len(active_sites)
        site_to_act = {s: idx for idx, s in enumerate(active_sites)}
        dim = int(math.comb(n_act, self.n_up_active))
        if dim > MAX_IMPURITY_SECTOR_ED_DIM:
            raise ValueError(f"Spin-1/2 XXZ sector dim {dim:,} exceeds {MAX_IMPURITY_SECTOR_ED_DIM:,}")

        masks = np.array(
            [sum(1 << idx for idx in comb) for comb in combinations(range(n_act), self.n_up_active)],
            dtype=np.int64,
        )
        m_map = {int(m): idx for idx, m in enumerate(masks)}
        sz_occ = np.array(
            [[0.5 if ((int(m) >> p) & 1) else -0.5 for p in range(n_act)] for m in masks],
            dtype=np.float64,
        )

        # Build active bonds (i_orig, j_orig, J_bond)
        raw_bonds = [(i, i + 1) for i in range(L - 1)]
        if self.periodic and L > 2:
            raw_bonds.append((0, L - 1))
        bonds: List[Tuple[int, int, float]] = []
        for b_idx, (i, j) in enumerate(raw_bonds):
            if i in vac_set or j in vac_set:
                continue
            jb = self.J_imp if (self.impurity_bond is not None and b_idx == self.impurity_bond and self.J_imp is not None) else self.J
            if abs(jb) > 1e-15:
                bonds.append((site_to_act[i], site_to_act[j], float(jb)))

        diag_h = np.zeros(dim, dtype=np.float64)
        if abs(self.hz) > 1e-15 and n_act > 0:
            diag_h -= self.hz * np.sum(sz_occ, axis=1)
        flip_ops: List[Tuple[np.ndarray, np.ndarray, float]] = []
        for ai, aj, jb in bonds:
            diag_h += (jb * self.delta) * (sz_occ[:, ai] * sz_occ[:, aj])
            bi, bj = 1 << ai, 1 << aj
            valid = np.flatnonzero((((masks & bi) != 0) ^ ((masks & bj) != 0))).astype(np.int64)
            if len(valid) > 0:
                dst = np.array([m_map[int(m ^ (bi | bj))] for m in masks[valid]], dtype=np.int64)
                # 0.5 * J * (S_i^+ S_j^- + S_i^- S_j^+) has matrix element +0.5 * J (no Jordan-Wigner string for spins!)
                flip_ops.append((valid, dst, 0.5 * jb))

        def apply_h(v_mat: np.ndarray) -> np.ndarray:
            v = v_mat.reshape(-1)
            out = diag_h * v
            for src, dst, w in flip_ops:
                np.add.at(out, dst, w * v[src])
            return out.reshape(dim, 1)

        e0, gap, psi_col = _lanczos_ground_real_matrix(
            apply_h, (dim, 1), compute_gap=compute_gap, max_iter=max_iter, tol=tol, seed=seed
        )
        psi = psi_col.reshape(-1)
        prob = psi * psi

        # Full L x L spin correlations (0 on vacancy sites)
        local_sz = [0.0] * L
        local_s2 = [0.0] * L
        zz_mat = np.zeros((L, L), dtype=np.float64)
        ss_mat = np.zeros((L, L), dtype=np.float64)

        zz_act = (sz_occ.T * prob[None, :]) @ sz_occ
        for ai, s_i in enumerate(active_sites):
            local_sz[s_i] = float(prob @ sz_occ[:, ai])
            local_s2[s_i] = 0.75
            zz_mat[s_i, s_i] = 0.25
            ss_mat[s_i, s_i] = 0.75
            bi = 1 << ai
            for aj in range(ai + 1, n_act):
                s_j = active_sites[aj]
                bj = 1 << aj
                zz_val = float(zz_act[ai, aj])
                # 0.5 * <S_i^+ S_j^- + S_i^- S_j^+>
                valid = np.flatnonzero((((masks & bi) != 0) ^ ((masks & bj) != 0))).astype(np.int64)
                if len(valid) > 0:
                    dst = np.array([m_map[int(m ^ (bi | bj))] for m in masks[valid]], dtype=np.int64)
                    xy_val = 0.5 * float(np.dot(psi[dst], psi[valid]))
                else:
                    xy_val = 0.0
                zz_mat[s_i, s_j] = zz_mat[s_j, s_i] = zz_val
                ss_mat[s_i, s_j] = ss_mat[s_j, s_i] = zz_val + xy_val

        # Block spin squared <S_R^2> vs block length R = 1 .. n_act
        start_site = ((self.vacancy_sites[0] + 1) % L) if self.vacancy_sites else 0
        ordered_act = [
            (start_site + k) % L for k in range(L) if ((start_site + k) % L) not in vac_set
        ]
        block_lengths = list(range(1, len(ordered_act) + 1))
        has_effective_imp_bond = (
            self.impurity_bond is not None
            and self.J_imp is not None
            and abs(self.J_imp - self.J) > 1e-12
        )
        is_clean_ring = self.periodic and not vac_set and not has_effective_imp_bond
        block_s2: List[float] = []
        block_sz2: List[float] = []
        for r_len in block_lengths:
            if is_clean_ring:
                s2_vals = []
                sz2_vals = []
                for s0 in range(L):
                    idx_b = [(s0 + k) % L for k in range(r_len)]
                    s2_vals.append(float(np.sum(ss_mat[np.ix_(idx_b, idx_b)])))
                    sz2_vals.append(float(np.sum(zz_mat[np.ix_(idx_b, idx_b)])))
                block_s2.append(float(np.mean(s2_vals)))
                block_sz2.append(float(np.mean(sz2_vals)))
            else:
                idx_b = ordered_act[:r_len]
                block_s2.append(float(np.sum(ss_mat[np.ix_(idx_b, idx_b)])))
                block_sz2.append(float(np.sum(zz_mat[np.ix_(idx_b, idx_b)])))

        # Two-point <S_a . S_{a + r}>: averaged over a clean ring, otherwise from the first site a of the chain that is
        # left. On a ring that is the site behind the first removed one. Distances to removed sites do not appear.
        if is_clean_ring:
            dists = list(range(1, n_act // 2 + 1))
            spin_dot_r = [float(np.mean([ss_mat[i, (i + r) % L] for i in range(L)])) for r in dists]
        else:
            s_ref = (ordered_act if self.periodic else active_sites)[0]
            dists = sorted((s_dst - s_ref) % L for s_dst in active_sites if s_dst != s_ref)
            spin_dot_r = [float(ss_mat[s_ref, (s_ref + r) % L]) for r in dists]

        delta_eff = self.delta if self.J >= 0.0 else -self.delta
        vac_ok = (
            len(vac_set) == 0
            or (
                len(vac_set) == 1
                and (self.periodic or next(iter(vac_set)) in (0, L - 1))
            )
        )
        cft_in_domain = (
            not has_effective_imp_bond
            and vac_ok
            and abs(self.J) > 1e-12
            and (-1.0 + 1e-12 < delta_eff <= 1.0 + 1e-12)
            and abs(self.hz) <= 1e-12
            and abs(self.sz_twice_target) <= (n_act % 2)
        )
        su2_inv = (self.J > 1e-12) and abs(self.delta - 1.0) < 1e-11 and abs(self.hz) < 1e-12
        if cft_in_domain:
            cft_ref = tll_cft_block_s2_reference(
                block_lengths,
                n_act,
                periodic=is_clean_ring,
                numerical_s2=block_s2,
                numerical_sz2=block_sz2,
                delta_xxz=delta_eff,
                su2_invariant=su2_inv,
            )
            cft_ref["tll_cft_domain_valid"] = True
        else:
            cft_ref = {
                "tll_cft_domain_valid": False,
                "tll_luttinger_K_bethe": None,
                "tll_cft_sz2_slope_analytic": None,
                "tll_cft_s2_slope_analytic": None,
                "tll_cft_block_sz2_curve": None,
                "tll_cft_block_s2_curve": None,
            }

        out: Dict[str, Any] = {
            "energy": e0,
            "energy_per_site": e0 / float(max(1, n_act)),
            "energy_per_spin": e0 / float(max(1, n_act)),
            "gap": gap,
            "sector_dimension": dim,
            "n_active_sites": n_act,
            "vacancy_sites": list(self.vacancy_sites),
            "local_sz": local_sz,
            "local_s2_profile": local_s2,
            "distances": dists,
            "spin_dot_corr": spin_dot_r,
            "block_lengths": block_lengths,
            "block_s2_profile": block_s2,
            "block_sz2_profile": block_sz2,
            "elapsed_s": time.perf_counter() - t0,
        }
        out.update(cft_ref)
        return out


def compare_haldane_tll_kondo_s2_profiles(
    *,
    l_haldane: int = 12,
    l_tll_spin: int = 16,
    l_hubbard: int = 10,
    l_siam: int = 10,
    u_kondo: float = 6.0,
    v_hyb: float = 0.45,
    use_cpp: bool = True,
    l_tll: int | None = None,
    l_kondo: int | None = None,
) -> Dict[str, Any]:
    """
    Computes a unified multi-regime `<S^2>(R)` distance-dependence benchmark contrasting:
      1. Gapped `S = 1` AKLT & Heisenberg Haldane chains (clean ring + ring severed by a
         non-magnetic site vacancy, demonstrating `<S_R^2> -> O(1)` area-law saturation and
         exponentially localized `S = 1/2` vacancy edge modes),
      2. Gapless 1D Tomonaga-Luttinger liquids (`S = 1/2` SU(2)_1 Heisenberg ring, `S = 1/2`
         XX free-fermion ring, vacancy-severed Heisenberg chain, and 1D repulsive Hubbard TLL,
         demonstrating logarithmic CFT chord growth `~ ln[(L/pi) sin(pi R / L)]`),
      3. 1D Single-Impurity Anderson / Kondo model (`U_f = 0` resonant level vs `U_f = u_kondo`
         Kondo local-moment singlet screening cloud `<S_cloud(R)^2>: 0.75 -> 0` + `A_f(omega)`).
    """
    from .fermion import FermionicLatticeModel

    if l_tll is not None:
        l_tll_spin = int(l_tll)
    if l_kondo is not None:
        l_siam = int(l_kondo)

    # 1. Spin-1 AKLT & Heisenberg Haldane (clean periodic + periodic with non-magnetic vacancy at site 0)
    aklt_clean = Spin1HaldaneChain(n_sites=l_haldane, bc="periodic", beta_bq=1.0 / 3.0).exact_sector_ed(
        compute_gap=False
    )
    heis_clean = Spin1HaldaneChain(n_sites=l_haldane, bc="periodic", beta_bq=0.0).exact_sector_ed(
        compute_gap=False
    )
    # Severing an (l_haldane + 1)-site periodic ring with 1 non-magnetic vacancy at site 0
    # leaves an even-length l_haldane active Spin-1 Haldane segment with two fractionalized S=1/2 ends!
    l_vac_ring = l_haldane + 1 if (l_haldane % 2 == 0) else l_haldane
    heis_vac_sz0 = Spin1HaldaneChain(
        n_sites=l_vac_ring, bc="periodic", beta_bq=0.0, vacancy_sites=[0], sz_target=0
    ).exact_sector_ed(compute_gap=False)
    heis_vac_sz1 = Spin1HaldaneChain(
        n_sites=l_vac_ring, bc="periodic", beta_bq=0.0, vacancy_sites=[0], sz_target=1
    ).exact_sector_ed(compute_gap=False)

    # 2. 1D Tomonaga-Luttinger Liquids (Spin-1/2 Heisenberg & XX + 1D Repulsive Hubbard)
    tll_heis_pbc = SpinHalfXXZChain(n_sites=l_tll_spin, bc="periodic", delta=1.0).exact_sector_ed()
    tll_xx_pbc = SpinHalfXXZChain(n_sites=l_tll_spin, bc="periodic", delta=0.0).exact_sector_ed()
    tll_heis_vac = SpinHalfXXZChain(
        n_sites=l_tll_spin + 1, bc="periodic", delta=1.0, vacancy_sites=[0]
    ).exact_sector_ed()
    hub_tll = FermionicLatticeModel(
        "hubbard_1d", n_sites=l_hubbard, bc="periodic", t=1.0, U=4.0, n_up=l_hubbard // 2, n_down=l_hubbard // 2
    ).exact_sector_ed(compute_gap=False)

    # 3. Single-Impurity Anderson / Kondo Screening Cloud & Local Spectral Function A_f(omega)
    siam_free = SingleImpurityAndersonChain(n_sites=l_siam, t=1.0, V_hyb=v_hyb, U=0.0).exact_sector_ed(
        compute_gap=False, compute_spectral=True, eta=0.12, use_cpp=use_cpp
    )
    siam_kondo = SingleImpurityAndersonChain(n_sites=l_siam, t=1.0, V_hyb=v_hyb, U=u_kondo).exact_sector_ed(
        compute_gap=False, compute_spectral=True, eta=0.12, use_cpp=use_cpp
    )

    return {
        "haldane": {
            "aklt_pbc": aklt_clean,
            "heisenberg_pbc": heis_clean,
            "heisenberg_vacancy_sz0": heis_vac_sz0,
            "heisenberg_vacancy_sz1": heis_vac_sz1,
        },
        "tll": {
            "spin_half_heisenberg_pbc": tll_heis_pbc,
            "spin_half_xx_pbc": tll_xx_pbc,
            "spin_half_heisenberg_vacancy": tll_heis_vac,
            "hubbard_1d_pbc": hub_tll,
        },
        "siam": {
            "u0_resonant_level": siam_free,
            "u6_kondo_singlet": siam_kondo,
        },
    }


def render_haldane_tll_kondo_s2_html(payload: Mapping[str, Any], *, title: str | None = None) -> str:
    """
    Renders a standalone zero-CDN interactive HTML explorer plotting `<S^2>(R)` distance
    dependence across Haldane (`S = 1` AKLT & Heisenberg, clean & vacancy), Tomonaga-Luttinger
    Liquid (`S = 1/2` Heisenberg/XX & 1D Hubbard + CFT chord logarithm), and Anderson/Kondo
    Impurity (`<S_cloud(R)^2>` & Lanczos retarded spectral function `A_f(omega)`).
    """
    ttl = title or "One-Dimensional Quantum Chains: Haldane Gap, Luttinger Liquid, and a Magnetic Impurity"
    data_json = json.dumps(payload, separators=(",", ":"))
    from .explorer_nav import explorer_nav_html

    nav_block = explorer_nav_html("haldane_tll_kondo_s2_explorer.html", "    ")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Equipoise — {ttl}</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --fg: #0f172a; --muted: #475569;
    --border: #e2e8f0; --accent: #2563eb;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #0b1120; --card: #111827; --fg: #f1f5f9; --muted: #94a3b8;
      --border: #1e293b; --accent: #60a5fa;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 22px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--fg);
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ font-size: 1.32rem; margin: 0 0 6px; }}
  .sub {{ font-size: 0.88rem; color: var(--muted); margin-bottom: 16px; line-height: 1.5; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .btn {{
    border: 1px solid var(--border); background: var(--card); color: var(--fg);
    padding: 7px 13px; border-radius: 8px; font-size: 0.83rem; cursor: pointer; font-weight: 500;
  }}
  .btn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; margin-bottom: 14px;
  }}
  canvas {{ width: 100%; height: 360px; display: block; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.81rem; margin-top: 10px; color: var(--muted); }}
  .sw {{ display: inline-block; width: 12px; height: 3px; vertical-align: middle; margin-right: 5px; border-radius: 2px; }}
  .readout {{
    margin-top: 10px; padding: 9px 12px; border-radius: 8px; border: 1px solid var(--border);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem;
  }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }}
  .kpi-title {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi-val {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.92rem; margin-top: 5px; line-height: 1.55; }}
  .eq-topbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding-bottom: 12px; margin-bottom: 16px; border-bottom: 1px solid var(--border);
  }}
  .eq-nav {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; font-size: 12px; }}
  .eq-nav a, .eq-actions a {{
    text-decoration: none; color: var(--muted); padding: 4px 9px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--card); font-weight: 500;
  }}
  .eq-nav a:hover, .eq-actions a:hover {{ color: var(--fg); border-color: var(--accent); }}
  .eq-nav a.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .eq-actions {{ display: flex; align-items: center; gap: 6px; font-size: 12px; }}
  .eq-spec-box {{
    margin-bottom: 14px; border: 1px solid var(--border); border-radius: 11px;
    background: var(--card); overflow: hidden;
  }}
  .eq-spec-box > summary {{
    cursor: pointer; padding: 9px 14px; font-size: 0.82rem; font-weight: 700;
    color: var(--fg); display: flex; flex-wrap: wrap; align-items: center;
    justify-content: space-between; gap: 8px; list-style: none;
  }}
  .eq-spec-box > summary::-webkit-details-marker {{ display: none; }}
  .eq-spec-box[open] > summary {{ border-bottom: 1px solid var(--border); }}
  .eq-spec-badge {{
    font-size: 0.72rem; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    padding: 2px 8px; border-radius: 999px; border: 1px solid var(--border); color: var(--accent);
  }}
  .eq-spec-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 10px; padding: 11px 14px; font-size: 0.76rem; line-height: 1.5; color: var(--muted);
  }}
  .eq-spec-item {{
    border: 1px solid var(--border); border-radius: 8px; padding: 8px 11px;
    background: rgba(127, 127, 127, 0.04);
  }}
  .eq-spec-item strong {{ color: var(--fg); }}
  .eq-spec-title {{
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.03em; color: var(--accent); margin-bottom: 4px;
  }}
  .eq-spec-box code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.73rem;
    padding: 1px 4px; border-radius: 4px; border: 1px solid var(--border); color: var(--fg);
  }}
  .cap {{ margin-top: 12px; font-size: 0.86rem; line-height: 1.55; }}
  .cap h3 {{ margin: 0 0 4px; font-size: 0.98rem; }}
  .cap p {{ margin: 0 0 6px; opacity: 0.85; }}
  .method {{ margin: 8px 0 0; padding: 7px 9px; font-size: 0.76rem; line-height: 1.5; opacity: 0.9; border-left: 3px solid #2563eb; background: rgba(127,127,127,0.08); border-radius: 0 6px 6px 0; }}
  .method b {{ font-weight: 700; margin-right: 3px; }}
  .method b:not(:first-child) {{ margin-left: 8px; }}
  .method {{ margin: 8px 0 0; padding: 7px 9px; font-size: 0.72rem; line-height: 1.5; color: var(--muted, #8b98a9); border-left: 3px solid var(--accent, #38bdf8); background: rgba(127,127,127,0.08); border-radius: 0 6px 6px 0; text-align: left; }}
  .method b {{ color: var(--text, inherit); font-weight: 600; margin-right: 3px; }}
  .method b:not(:first-child) {{ margin-left: 8px; }}
  .mtable {{ width: 100%; border-collapse: collapse; font-size: 0.76rem; }}
  .mtable th, .mtable td {{ text-align: left !important; vertical-align: top; padding: 6px 8px; border-bottom: 1px solid rgba(127,127,127,0.25); }}
  .mtable td {{ color: var(--muted, #8b98a9); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="eq-topbar">
    {nav_block}
    <div class="eq-actions">
      <a href="https://github.com/northriv/equipoise" target="_blank" rel="noopener">GitHub Repository ↗</a>
    </div>
  </div>
  <h1>{ttl}</h1>
  <div class="sub">
    How far do spin correlations reach? Views 1 to 3 contrast the gapped spin-1 Haldane chain, whose free ends carry spin-1/2, with gapless chains where fluctuations grow logarithmically. Views 4 and 5 show a single magnetic impurity in a metal: its screening cloud and its spectral function. Under each plot the model and the calculation are stated.
  </div>
  <details class="eq-spec-box" open>
      <summary>
        <span>▾ Which calculation produced which view</span>
        <span class="eq-spec-badge">physics in the panel text · method in this table</span>
      </summary>
      <div style="padding: 10px 14px 12px;">
        <table class="mtable">
          <tr><th>Tab / panel</th><th>Model</th><th>Method</th><th>Exact or approximate</th></tr>
          <tr><td>1 · block spin</td><td>Spin-1 AKLT and Heisenberg rings (10 sites), spin-1 ring with a vacancy (11), spin-1/2 Heisenberg ring (16), Hubbard ring (10)</td><td>Exact ground state in the block of fixed total <code>S^z</code> or fixed electron numbers</td><td>Exact for these sizes</td></tr>
          <tr><td>2 · S^z fluctuations</td><td>Spin-1/2 XX and Heisenberg rings (16 sites), with and without a vacancy</td><td>Same; compared with the conformal-field-theory formula</td><td>Exact for 16 sites</td></tr>
          <tr><td>3 · vacancy</td><td>Spin-1 Heisenberg ring with one non-magnetic site (11 sites)</td><td>Same</td><td>Exact for 11 sites</td></tr>
          <tr><td>4 · screening cloud</td><td>Single-impurity Anderson model, 10-site chain</td><td>Same</td><td>Exact for the finite chain</td></tr>
          <tr><td>5 · spectral function</td><td>Single-impurity Anderson model, 10-site chain</td><td>Exact ground state; Lanczos continued fraction with broadening</td><td>Exact for the finite chain; broadened</td></tr>
        </table>
        <details style="margin-top: 10px;">
          <summary style="cursor: pointer; font-size: 12px; color: var(--muted);">Numerical checks behind these panels</summary>
          <p style="font-size: 11.8px; color: var(--muted); margin: 8px 0 0;">On the 10-site ring the AKLT block spin is close to its analytic infinite-chain value (difference in the third digit), and the impurity spectral function satisfies its sum rules; the numbers are in the cards below the plot. Blocks of fixed <code>S^z</code> or electron number are the only symmetry reduction. The spin-1/2 chain code was compared with an unreduced diagonalization at 12 sites (see <code>docs/explorer_reduction_audit.json</code>); the sizes shown here were not. Code: <code>equipoise.impurity, equipoise.spin1, equipoise.fermion</code>.</p>
        </details>
      </div>
    </details>
  <div class="tabs" id="tabs"></div>
  <div class="card">
    <canvas id="plot"></canvas>
    <div class="legend" id="legend"></div>
    <div class="readout" id="readout">Hover over plot points to inspect exact values.</div>
    <div class="cap" id="cap"></div>
  </div>
  <div class="grid" id="cards"></div>
</div>
<script>
const DATA = {data_json};
const VIEWS = [
  {{ id: "block_s2", label: "1. Block spin: gapped versus gapless chain", title: "Total spin of a block of R sites, ⟨S<sub>R</sub>²⟩", desc: "In a gapped Haldane chain correlations are short-ranged, so the fluctuating spin of a block comes only from its two ends and saturates (at 3/2 for the AKLT state: one effective spin-1/2 at each cut). In a gapless chain (Luttinger liquid) it keeps growing logarithmically with the block size, following the conformal-field-theory formula (dashed).", method: "<div class=\\"method\\"><b>Model</b> spin-1 AKLT and Heisenberg rings (10 sites), spin-1 ring with one site removed (11 sites), spin-1/2 Heisenberg ring (16 sites), Hubbard ring (10 sites, U/t = 4). <b>Method</b> exact ground state by Lanczos in the block of fixed total <i>S<sup>z</sup></i> (spins) or fixed N<sub>↑</sub>, N<sub>↓</sub> (electrons). <b>Status</b> exact for these sizes; the logarithmic growth can be followed over a few sites only. <b>Code</b> <code>impurity.compare_haldane_tll_kondo_s2_profiles</code></div>" }},
  {{ id: "tll_sz2", label: "2. Gapless chain: fluctuations of S^z in a block", title: "Variance of the block magnetization, ⟨(S<sub>R</sub><sup>z</sup>)²⟩, against field theory", desc: "For a Luttinger liquid the variance grows as (K/π²) ln[(L/π) sin(πR/L)], so its slope measures the Luttinger parameter K: 1 for the XX chain, 1/2 for the Heisenberg chain. A vacancy turns the ring into an open chain, where a block has a single cut and half the slope.", method: "<div class=\\"method\\"><b>Model</b> spin-1/2 XX and Heisenberg rings (16 sites), Heisenberg ring with one vacancy. <b>Method</b> exact ground state by Lanczos in the block of fixed total <i>S<sup>z</sup></i> (spins) or fixed N<sub>↑</sub>, N<sub>↓</sub> (electrons). <b>Status</b> exact for 16 sites; compared with the asymptotic field-theory formula. <b>Code</b> <code>impurity.compare_haldane_tll_kondo_s2_profiles</code></div>" }},
  {{ id: "vacancy_edge", label: "3. Haldane chain with a missing site: spin-1/2 at the ends", title: "Magnetization ⟨S<sub>i</sub><sup>z</sup>⟩ around a vacancy in the spin-1 chain", desc: "Removing a site cuts the ring. Each free end of a Haldane chain carries an effective spin-1/2; in the state with total S<sup>z</sup> = 1 the two end spins are aligned, and the magnetization summed outward from the vacancy approaches +1/2 on each side.", method: "<div class=\\"method\\"><b>Model</b> spin-1 Heisenberg ring of 11 sites with one non-magnetic site, total S<sup>z</sup> = 1. <b>Method</b> exact ground state by Lanczos in the block of fixed total <i>S<sup>z</sup></i> (spins) or fixed N<sub>↑</sub>, N<sub>↓</sub> (electrons). <b>Status</b> exact for 11 sites; the correlation length is comparable to the chain length. <b>Code</b> <code>impurity.compare_haldane_tll_kondo_s2_profiles</code></div>" }},
  {{ id: "kondo_cloud", label: "4. Magnetic impurity: screening cloud", title: "Spin of the impurity together with the first R bath sites", desc: "A magnetic impurity (U<sub>f</sub> = 6) binds the conduction electrons into a singlet. Adding bath sites to the block lowers its total spin from the local moment toward zero, which shows over what distance the moment is screened. The non-interacting level (U<sub>f</sub> = 0) is shown for comparison. This is single-impurity physics; the lattice of moments is on the <a href=\\"./kondo_doniach_pam_explorer.html\\">Kondo lattice page</a>.", method: "<div class=\\"method\\"><b>Model</b> single-impurity Anderson model: one correlated level attached to a 10-site chain. <b>Method</b> exact ground state by Lanczos in the block of fixed total <i>S<sup>z</sup></i> (spins) or fixed N<sub>↑</sub>, N<sub>↓</sub> (electrons). <b>Status</b> exact for the finite chain; the true Kondo cloud is much longer than 10 sites. <b>Code</b> <code>impurity.compare_haldane_tll_kondo_s2_profiles</code></div>" }},
  {{ id: "spectral_aw", label: "5. Magnetic impurity: spectral function", title: "Impurity spectral function A<sub>f</sub>(ω)", desc: "With interaction (U<sub>f</sub> = 6, ε<sub>f</sub> = −3), spectral weight splits into Hubbard sidebands while two finite-size L = 10 poles at ω = ±0.043 t merge under the η = 0.12 t Lorentzian broadening into a central peak (a finite-chain feature rather than a thermodynamically resolved Kondo resonance). Without interaction (U<sub>f</sub> = 0), the finite 10-site chain shows a dip at ω = 0 between two main peaks near ±0.17 t and weaker discrete bath peaks further out.", method: "<div class=\\"method\\"><b>Model</b> same single-impurity Anderson model (U<sub>f</sub> = 6, ε<sub>f</sub> = −3; and U<sub>f</sub> = 0). <b>Method</b> exact ground state; local Green's function by Lanczos continued fraction with Lorentzian broadening η = 0.12 t. <b>Status</b> exact for the 10-site chain; central structure reflects finite bath level spacing and η broadening. <b>Code</b> <code>impurity.SingleImpurityAndersonChain.exact_sector_ed</code></div>" }}
];
let curView = 0;
let hoverX = null;
const tabsEl = document.getElementById("tabs");
const canvas = document.getElementById("plot");
const legendEl = document.getElementById("legend");
const readoutEl = document.getElementById("readout");
const cardsEl = document.getElementById("cards");

function isDark() {{ return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches; }}
function pal() {{
  return isDark()
    ? {{ fg: "#f1f5f9", muted: "#94a3b8", grid: "#1e293b" }}
    : {{ fg: "#0f172a", muted: "#475569", grid: "#e2e8f0" }};
}}

function getSeries() {{
  const h = DATA.haldane, t = DATA.tll, s = DATA.siam;
  if (curView === 0) {{
    return {{
      xLabel: "Block size R (sites)",
      yLabel: "Cumulative Block Spin ⟨S_R²⟩",
      series: [
        {{ name: "S=1 AKLT PBC (area-law -> 3/2)", col: "#2563eb", dash: [], xs: h.aklt_pbc.block_lengths, ys: h.aklt_pbc.block_s2_profile }},
        {{ name: "AKLT Analytic 3/2 + (1/2)(-1/3)^(R-1)", col: "#93c5fd", dash: [4,4], xs: h.aklt_pbc.block_lengths.slice(0,-1), ys: h.aklt_pbc.aklt_block_s2_asymptotic.slice(0,-1) }},
        {{ name: "S=1 Heisenberg Haldane PBC", col: "#0d9488", dash: [], xs: h.heisenberg_pbc.block_lengths, ys: h.heisenberg_pbc.block_s2_profile }},
        {{ name: "S=1 Heisenberg + Vacancy (OBC prefix)", col: "#14b8a6", dash: [5,3], xs: h.heisenberg_vacancy_sz0.block_lengths, ys: h.heisenberg_vacancy_sz0.block_s2_profile }},
        {{ name: "S=1/2 Heisenberg TLL PBC (log growth)", col: "#e11d48", dash: [], xs: t.spin_half_heisenberg_pbc.block_lengths, ys: t.spin_half_heisenberg_pbc.block_s2_profile }},
        {{ name: "CFT SU(2)_1 TLL (3/2π²) ln[(L/π)sin(πR/L)]", col: "#fb7185", dash: [4,4], xs: t.spin_half_heisenberg_pbc.block_lengths.slice(0,-1), ys: t.spin_half_heisenberg_pbc.tll_block_s2_cft_curve.slice(0,-1) }},
        {{ name: "1D Hubbard TLL (U/t=4, PBC)", col: "#d97706", dash: [], xs: t.hubbard_1d_pbc.block_lengths, ys: t.hubbard_1d_pbc.block_s2_profile }}
      ]
    }};
  }}
  if (curView === 1) {{
    return {{
      xLabel: "Block size R (sites)",
      yLabel: "Longitudinal Fluctuation ⟨(S_R^z)²⟩",
      series: [
        {{ name: "S=1/2 XX TLL (Δ=0, K=1) PBC", col: "#7c3aed", dash: [], xs: t.spin_half_xx_pbc.block_lengths.slice(0,-1), ys: t.spin_half_xx_pbc.block_sz2_profile.slice(0,-1) }},
        {{ name: "CFT K=1: (1/π²) ln[(L/π)sin(πR/L)]", col: "#c4b5fd", dash: [4,4], xs: t.spin_half_xx_pbc.block_lengths.slice(0,-1), ys: t.spin_half_xx_pbc.tll_block_sz2_cft_curve.slice(0,-1) }},
        {{ name: "S=1/2 Heisenberg TLL (Δ=1, K=1/2) PBC", col: "#e11d48", dash: [], xs: t.spin_half_heisenberg_pbc.block_lengths.slice(0,-1), ys: t.spin_half_heisenberg_pbc.block_sz2_profile.slice(0,-1) }},
        {{ name: "CFT K=1/2: (1/2π²) ln[(L/π)sin(πR/L)]", col: "#fda4af", dash: [4,4], xs: t.spin_half_heisenberg_pbc.block_lengths.slice(0,-1), ys: t.spin_half_heisenberg_pbc.tll_block_sz2_cft_curve.slice(0,-1) }},
        {{ name: "S=1/2 Heisenberg + Vacancy (1-cut half slope 1/4π²)", col: "#0284c7", dash: [], xs: t.spin_half_heisenberg_vacancy.block_lengths.slice(0,-1), ys: t.spin_half_heisenberg_vacancy.block_sz2_profile.slice(0,-1) }},
        {{ name: "CFT OBC 1-Cut: (1/4π²) ln[(2L/π)sin(πR/L)]", col: "#7dd3fc", dash: [4,4], xs: t.spin_half_heisenberg_vacancy.block_lengths.slice(0,-1), ys: t.spin_half_heisenberg_vacancy.tll_block_sz2_cft_curve.slice(0,-1) }}
      ]
    }};
  }}
  if (curView === 2) {{
    const sz1 = h.heisenberg_vacancy_sz1.local_sz;
    const cumSz = [];
    let acc = 0;
    for (let i = 1; i < sz1.length; i++) {{ acc += sz1[i]; cumSz.push(acc); }}
    return {{
      xLabel: "Site index i (site 0 = non-magnetic S=0 vacancy)",
      yLabel: "Vacancy-Nucleated Edge Spin Profile",
      series: [
        {{ name: "Local ⟨S_i^z⟩ around Vacancy (S_tot^z = +1)", col: "#2563eb", dash: [], xs: sz1.map((_, i) => i), ys: sz1 }},
        {{ name: "Cumulative Moment Σ_{{r=1..R}} ⟨S_r^z⟩ (-> +0.5 each end)", col: "#e11d48", dash: [5,3], xs: cumSz.map((_, i) => i + 1), ys: cumSz }}
      ]
    }};
  }}
  if (curView === 3) {{
    return {{
      xLabel: "Distance R from Impurity (R = 0 is bare f-orbital)",
      yLabel: "Screening Cloud ⟨S_cloud(R)²⟩ & ⟨S_f · s_R⟩",
      series: [
        {{ name: "Kondo Regime (U_f=6): ⟨(S_f + Σ_{{r≤R}} s_r)²⟩ (0.7274 -> 0)", col: "#e11d48", dash: [], xs: s.u6_kondo_singlet.distances, ys: s.u6_kondo_singlet.cumulative_screening_s2 }},
        {{ name: "Free Level (U_f=0): ⟨(S_f + Σ_{{r≤R}} s_r)²⟩ (0.375 -> 0)", col: "#2563eb", dash: [5,3], xs: s.u0_resonant_level.distances, ys: s.u0_resonant_level.cumulative_screening_s2 }},
        {{ name: "Kondo Impurity-Bath Spin Corr ⟨S_f · s_R⟩ (R ≥ 1)", col: "#0d9488", dash: [], xs: s.u6_kondo_singlet.distances.slice(1), ys: s.u6_kondo_singlet.impurity_spin_corr.slice(1) }}
      ]
    }};
  }}
  return {{
    xLabel: "Frequency ω / t (relative to Fermi level ω = 0)",
    yLabel: "Impurity Spectral Density A_f(ω)",
    series: [
      {{ name: "Correlated SIAM (U_f=6, ε_f=-3): Hubbard Sidebands + Broadened Finite-Chain Central Peak", col: "#e11d48", dash: [], xs: s.u6_kondo_singlet.omega_grid, ys: s.u6_kondo_singlet.spectral_A_imp }},
      {{ name: "Non-Interacting Resonant Level (U_f=0, ε_f=0)", col: "#2563eb", dash: [5,3], xs: s.u0_resonant_level.omega_grid, ys: s.u0_resonant_level.spectral_A_imp }}
    ]
  }};
}}

function draw() {{
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(300, canvas.clientWidth), h = 380;
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const p = pal();
  const cfg = getSeries();
  const padL = 78, padR = 24, padT = 22, padB = 48;
  const pw = w - padL - padR, ph = h - padT - padB;

  const allX = cfg.series.flatMap(sr => sr.xs);
  const allY = cfg.series.flatMap(sr => sr.ys.filter(v => v != null));
  const xMin = Math.min(...allX), xMax = Math.max(...allX);
  const yMin0 = Math.min(0, ...allY), yMax0 = Math.max(...allY);
  const ySpan = Math.max(1e-6, yMax0 - yMin0);
  const y0 = yMin0 - 0.07 * ySpan, y1 = yMax0 + 0.09 * ySpan;
  const mapX = x => padL + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * pw;
  const mapY = y => padT + ph - ((y - y0) / (y1 - y0)) * ph;

  ctx.strokeStyle = p.grid; ctx.lineWidth = 1;
  ctx.font = "13px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = p.muted;
  for (let g = 0; g <= 5; g++) {{
    const yv = y0 + (g / 5) * (y1 - y0);
    const yy = mapY(yv);
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(yv.toFixed(3), padL - 8, yy + 4.5);
  }}
  if (y0 < 0 && y1 > 0) {{
    ctx.strokeStyle = p.muted; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(padL, mapY(0)); ctx.lineTo(padL + pw, mapY(0)); ctx.stroke();
    ctx.setLineDash([]);
  }}
  const nTicks = 8;
  for (let k = 0; k <= nTicks; k++) {{
    const xv = xMin + (k / nTicks) * (xMax - xMin);
    ctx.textAlign = "center";
    ctx.fillText(curView === 4 ? xv.toFixed(2) : (Number.isInteger(xv) ? String(xv) : xv.toFixed(1)), mapX(xv), padT + ph + 20);
  }}
  ctx.fillStyle = p.fg;
  ctx.font = "600 14px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(cfg.xLabel, padL + pw / 2, padT + ph + 41);
  if (cfg.yLabel) {{
    ctx.save();
    ctx.translate(16, padT + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(cfg.yLabel, 0, 0);
    ctx.restore();
  }}

  cfg.series.forEach(sr => {{
    ctx.strokeStyle = sr.col; ctx.lineWidth = 2.2; ctx.setLineDash(sr.dash || []);
    ctx.beginPath();
    sr.xs.forEach((xv, i) => {{
      const px = mapX(xv), py = mapY(sr.ys[i]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }});
    ctx.stroke(); ctx.setLineDash([]);
    if (sr.xs.length <= 36) {{
      sr.xs.forEach((xv, i) => {{
        ctx.beginPath(); ctx.arc(mapX(xv), mapY(sr.ys[i]), 3.0, 0, Math.PI * 2);
        ctx.fillStyle = sr.col; ctx.fill();
      }});
    }}
  }});

  legendEl.innerHTML = cfg.series.map(sr =>
    `<span><span class="sw" style="background:${{sr.col}}"></span>${{sr.name}}</span>`
  ).join("");

  if (hoverX !== null) {{
    const xv = Math.max(xMin, Math.min(xMax, hoverX));
    const px = mapX(xv);
    ctx.strokeStyle = p.fg; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + ph); ctx.stroke(); ctx.setLineDash([]);
    const parts = [`x ≈ ${{xv.toFixed(3)}}`];
    cfg.series.forEach(sr => {{
      let bestI = 0, bestD = Infinity;
      sr.xs.forEach((sx, idx) => {{ const d = Math.abs(sx - xv); if (d < bestD) {{ bestD = d; bestI = idx; }} }});
      parts.push(`${{sr.name.split(" (")[0]}}: ${{sr.ys[bestI].toFixed(4)}}`);
    }});
    readoutEl.textContent = parts.join("  |  ");
  }}
}}

function renderTabsAndCards() {{
  tabsEl.innerHTML = "";
  VIEWS.forEach((v, i) => {{
    const b = document.createElement("button");
    b.className = "btn" + (i === curView ? " active" : "");
    b.textContent = v.label;
    b.onclick = () => {{ curView = i; hoverX = null; renderTabsAndCards(); draw(); }};
    tabsEl.appendChild(b);
  }});
  document.getElementById("cap").innerHTML = "<h3>" + VIEWS[curView].title + "</h3><p>" + VIEWS[curView].desc + "</p>" + VIEWS[curView].method;
  const h = DATA.haldane, t = DATA.tll, s = DATA.siam;
  cardsEl.innerHTML = `
    <div class="card">
      <div class="kpi-title">Spin-1 Haldane chain: key numbers</div>
      <div class="kpi-val">
        AKLT ⟨S_R²⟩(R=4): <b>${{h.aklt_pbc.block_s2_profile[3].toFixed(5)}}</b> (analytic 40/27 = 1.48148)<br/>
        Heisenberg PBC ⟨S_R²⟩(R=6): <b>${{h.heisenberg_pbc.block_s2_profile[5].toFixed(5)}}</b><br/>
        Vacancy site ⟨S_0²⟩ = <b>${{h.heisenberg_vacancy_sz1.local_s2_profile[0].toFixed(2)}}</b>, neighbor ⟨S_1^z⟩ = <b>+${{h.heisenberg_vacancy_sz1.local_sz[1].toFixed(4)}}</b>
      </div>
    </div>
    <div class="card">
      <div class="kpi-title">Gapless chains: fitted slopes against field theory</div>
      <div class="kpi-val">
        XX (K=1) slope: <b>${{(t.spin_half_xx_pbc.tll_cft_sz2_slope_fitted ?? 0).toFixed(5)}}</b> (1/π² = 0.10132)<br/>
        Heisenberg ⟨S_R²⟩ slope: <b>${{(t.spin_half_heisenberg_pbc.tll_cft_s2_slope_fitted ?? 0).toFixed(5)}}</b> (3/2π² = 0.15198)<br/>
        Vacancy 1-cut ⟨S_R²⟩ slope: <b>${{(t.spin_half_heisenberg_vacancy.tll_cft_s2_slope_fitted ?? 0).toFixed(5)}}</b> (3/4π² = 0.07599)
      </div>
    </div>
    <div class="card">
      <div class="kpi-title">Magnetic impurity: moment, screening and sum rules</div>
      <div class="kpi-val">
        U_f=6 ⟨S_f²⟩ = <b>${{s.u6_kondo_singlet.impurity_s2.toFixed(4)}}</b> (vs 0.375 at U_f=0), Σ⟨S_f·s_r⟩ = <b>${{s.u6_kondo_singlet.impurity_bath_singlet_sum.toFixed(4)}}</b><br/>
        Spectral ∫A(ω)dω = <b>${{s.u6_kondo_singlet.spectral_weight_sum.toFixed(8)}}</b>, |Δμ₁| = <b>${{s.u6_kondo_singlet.spectral_first_moment_error.toExponential(2)}}</b><br/>
        U_f=0 exact G⁰(ω) max error = <b>${{(s.u0_resonant_level.noninteracting_gf_max_error ?? 0).toExponential(2)}}</b>
      </div>
    </div>`;
}}

canvas.addEventListener("mousemove", e => {{
  const r = canvas.getBoundingClientRect();
  const cfg = getSeries();
  const allX = cfg.series.flatMap(sr => sr.xs);
  const xMin = Math.min(...allX), xMax = Math.max(...allX);
  const frac = Math.max(0, Math.min(1, (e.clientX - r.left - 78) / Math.max(1, r.width - 78 - 24)));
  hoverX = xMin + frac * (xMax - xMin);
  draw();
}});
window.addEventListener("resize", draw);
renderTabsAndCards();
draw();
</script>
</body>
</html>
"""
