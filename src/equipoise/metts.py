# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Minimally Entangled Typical Thermal States (METTS) & Purification Crossover (`equipoise.metts`)
===============================================================================================

Implements pure-state Minimally Entangled Typical Thermal States (White, Phys. Rev. Lett. 102,
190601 (2009), arXiv:0902.4475; Stoudenmire & White, New J. Phys. 12, 055026 (2010),
arXiv:1002.1305) for frustrated Spin-1/2 (`d = 2`) and Spin-1 (`d = 3`) lattice models
(`SpinModelSpec`) in pure Python + NumPy:

1. **Pure `N`-Site MPS Cooling (`chi ~ chi_GS`, Local Dimension `d` Instead of `d^2`)**:
   - Unlike TFD Purification — which doubles the degrees of freedom (`d^2` super-sites) and
     approaches `|E_0>_phys (x) |E_0^*>_anc` at low temperature (`chi ~ chi_GS^2` without ancilla
     disentangling) — each METTS trajectory evolves a **single pure `N`-site MPS** `|phi_k(beta)> =
     exp(-beta H / 2) |i_k> / ||exp(-beta H / 2) |i_k>||` from a `chi = 1` Classical Product State
     (CPS) `|i_k>`, requiring only ground-state-like bond dimensions `chi ~ chi_GS` as `T -> 0`.
   - Uses 2nd-order Strang TEBD for nearest-neighbor 1D chains and hybrid 2nd-order complex-step
     Zaletel `W^I` MPO zip-up + 2-site Krylov TDVP (`hybrid_w1_tdvp2`) for arbitrary-range / 2D
     cylinder models (`kitaev_honeycomb`, `jkgamma_j3`, `J3 != 0`).

2. **Ergodic Multi-Basis CPS Born Collapse (`O(N * chi^2 * d)`)**:
   - Collapses each right-canonical `|phi_k(beta)>` sequentially via exact conditional Born
     probabilities `p(m_r | m_0 .. m_{r-1})`, strictly switching per-site bases among complete
     Mutually Unbiased Bases (`X / Y / Z` Pauli MUBs for `d = 2`; complete `d + 1 = 4`
     Wootters-Fields Weyl-Heisenberg MUBs for `d = 3` Spin-1, satisfying `|<b | b'>|^2 = 1/3`)
     to eliminate Ising / `|Sz = 0>` autocorrelation freezeout while preserving the exact thermal
     stationary density matrix `rho(beta) = e^{-beta H} / Z(beta)` at every step.

3. **`[H, M_a] != 0`-Safe Common-Random-Number (CRN) Reweighted Kubo Susceptibility & Block Jackknife**:
   - Evaluates exact `[H, M_b] == 0` axes at zero extra cost via `<phi_k | M_a M_b | phi_k>`.
   - For `[H, M_b] != 0` axes, cools the **identical sampled CPS `|i_k>`** under `H_0 +- mu_B dB_b M_b`
     and combines state polarization `<phi_k(+-dB) | M_a | phi_k(+-dB)>` with exact Boltzmann
     norm-ratio reweighting `r_k(+-dB) = ||e^{-beta H(+-dB)/2} |i_k>||^2 / ||e^{-beta H_0/2} |i_k>||^2`:
     capturing **both Curie weight derivatives and Van Vleck state derivatives** with Common-Random-Number
     shot-noise cancellation and zero statistical variance in the `T -> 0` gapped Van Vleck limit!
   - Reports bias-corrected Block-Jackknife 1-sigma statistical uncertainties across `U(T)`,
     `C_mag(T)`, `<M(T)>`, and `chi_{ab}^Kubo(T)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import warnings
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .ftlm import _jackknife_mean_and_se
from .lab import SpinModelSpec
from .purification import (
    PurificationResult,
    _ExtractedPhysicalHamiltonian,
    _build_nn_bond_hamiltonians,
    _build_zaletel_w1_propagator_mpo,
    _exp_hermitian_gate,
    _ext_to_cpp_ham_dict,
    _extract_purification_hamiltonian,
    _infinite_temperature_energy_meV,
    _krylov_exp_hermitian,
    _spec_is_time_reversal_symmetric,
    run_purification_thermodynamics,
)
from .spin1 import LocalOperatorMPO, canonicalize_mps_right, safe_svd
from .stm import scoped_solver_run, stm_check_stopped
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    MUB_MEV_PER_T,
    R_GAS_J_PER_MOL_K,
    energy_to_mev,
)

try:
    import equipoise_cpp as _cpp  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - pure-Python fallback
    _cpp = None


# ============================================================================
# 1. Orthonormal Local Collapse Bases (`d = 2` Pauli MUBs & `d = 3` Spin-1)
# ============================================================================


def _is_odd_prime(n: int) -> bool:
    if n < 3 or (n % 2) == 0:
        return False
    r = int(math.isqrt(n))
    for f in range(3, r + 1, 2):
        if (n % f) == 0:
            return False
    return True


def _local_collapse_bases(d: int) -> Tuple[np.ndarray, ...]:
    """
    Returns a tuple of `d x d` unitary matrices `B` whose columns `B[:, m]` form exact
    Mutually Unbiased Bases (MUBs, `B^dag B = I_d` and `|<b_m | b'_{m'}>|^2 == 1 / d`
    identically for every distinct pair of bases!) for arbitrary local Hilbert dimension `d >= 2`:
      - `d == 2`: complete `d + 1 = 3` Pauli MUBs (`Z, X, Y`),
      - `d == 4`: complete `d + 1 = 5` two-qubit stabilizer MUBs (`I_4`, `H (x) H`,
        `(S H) (x) (S H)`, `(I (x) S) CZ (H (x) H)`, `(S (x) I) CZ (H (x) H)`),
      - odd prime `d >= 3` (`d in {3, 5, 7, 11, ...}`): complete `d + 1` Wootters-Fields
        Weyl-Heisenberg MUBs (`I_d` plus `d` quadratic-phase Fourier bases
        `d^{-1/2} exp(2 pi i (a s^2 + s m) / d)` for `a = 0 .. d - 1`),
      - composite even/odd `d >= 6` (`d = 6, 8, 9, 10, ...`): 3 exact Landsberg-Schaar
        quadratic Gauss-sum MUBs (`I_d`, DFT `F_d`, and chirped DFT `G_d`).
    """
    if d < 2:
        return (np.eye(max(1, int(d)), dtype=np.complex128),)
    if d == 2:
        rt2 = 1.0 / math.sqrt(2.0)
        b_z = np.eye(2, dtype=np.complex128)
        b_x = np.array([[rt2, rt2], [rt2, -rt2]], dtype=np.complex128)
        b_y = np.array([[rt2, rt2], [1.0j * rt2, -1.0j * rt2]], dtype=np.complex128)
        return (b_z, b_x, b_y)
    if d == 4:
        rt2 = 1.0 / math.sqrt(2.0)
        h1 = np.array([[rt2, rt2], [rt2, -rt2]], dtype=np.complex128)
        s1 = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
        i2 = np.eye(2, dtype=np.complex128)
        cz = np.diag(np.array([1.0, 1.0, 1.0, -1.0], dtype=np.complex128))
        hh = np.kron(h1, h1)
        b0 = np.eye(4, dtype=np.complex128)
        b1 = hh
        b2 = np.kron(s1 @ h1, s1 @ h1)
        b3 = np.kron(i2, s1) @ cz @ hh
        b4 = np.kron(s1, i2) @ cz @ hh
        return (b0, b1, b2, b3, b4)
    if _is_odd_prime(d):
        inv_rtd = 1.0 / math.sqrt(float(d))
        s_idx = np.arange(d, dtype=np.int64)[:, None]
        m_idx = np.arange(d, dtype=np.int64)[None, :]
        bases_p: List[np.ndarray] = [np.eye(d, dtype=np.complex128)]
        for a in range(d):
            phase = (2.0 * math.pi / float(d)) * ((a * (s_idx * s_idx) + s_idx * m_idx) % d)
            bases_p.append(inv_rtd * np.exp(1.0j * phase))
        return tuple(bases_p)

    # General composite d >= 6 (even or odd): parity-adjusted quadratic Gauss-sum bases
    # (for even d, exp(i pi s^2 / d) is periodic mod d and avoids the zero overlap of exp(2 pi i s^2 / d)),
    # explicitly verified at runtime for unitarity and mutual unbiasedness |<b_i | b'_j>|^2 == 1/d
    # across every basis and vector pair (falling back cleanly to verified unitary bases `{I_d, F_d}` if ever violated).
    inv_rtd = 1.0 / math.sqrt(float(d))
    b_id = np.eye(d, dtype=np.complex128)
    idx = np.arange(d, dtype=np.float64)
    sm_grid = np.outer(idx, idx)
    b_ft = inv_rtd * np.exp((2.0j * math.pi / float(d)) * sm_grid)
    s_sq = (idx * idx)[:, None]
    if (d % 2) == 0:
        b_chirp = inv_rtd * np.exp((1.0j * math.pi / float(d)) * (s_sq + 2.0 * sm_grid))
    else:
        b_chirp = inv_rtd * np.exp((2.0j * math.pi / float(d)) * (s_sq + sm_grid))

    cand = (b_id, b_ft, b_chirp)
    eye_d = np.eye(d, dtype=np.complex128)
    mub_ok = True
    for i_b, bi in enumerate(cand):
        if not np.allclose(bi.conj().T @ bi, eye_d, atol=1.0e-10):
            mub_ok = False
            break
        for j_b in range(i_b + 1, len(cand)):
            ov_sq = np.abs(bi.conj().T @ cand[j_b]) ** 2
            if not np.allclose(ov_sq, 1.0 / float(d), atol=1.0e-10):
                mub_ok = False
                break
        if not mub_ok:
            break
    return cand if mub_ok else (b_id, b_ft)


def _cps_vectors_to_mps(site_kets: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Wraps `N` unit-norm `d`-vectors into a `chi = 1` pure-state MPS `[A_0, ..., A_{N-1}]`."""
    return [ np.asarray(v, dtype=np.complex128).reshape(1, -1, 1).copy() for v in site_kets ]


def _collapse_pure_mps_to_cps(
    mps_tensors: Sequence[np.ndarray],
    site_bases: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """
    Collapses an arbitrary-`d` pure MPS into a Classical Product State `|i_{k+1}>` by exact
    sequential conditional Born sampling in `O(N * chi^2 * d)` time.
    """
    rc = canonicalize_mps_right(mps_tensors)
    n = len(rc)
    collapsed: List[np.ndarray] = []
    # Current tensor after contracting collapsed left sites: shape `(d_k, chi_{k+1})`
    cur = rc[0][0, :, :]  # (d_0, chi_1)
    for k in range(n):
        b_mat = site_bases[k]  # (d, d), columns are basis kets |b_m>
        # Project onto <b_m|: proj[m, r] = sum_s B_{s, m}^* cur[s, r]
        proj = b_mat.conj().T @ cur  # (d, chi_{k+1})
        probs = np.real(np.sum(proj * proj.conj(), axis=1))
        probs = np.maximum(0.0, probs)
        p_sum = float(np.sum(probs))
        if p_sum <= 1.0e-30:
            probs = np.full(b_mat.shape[1], 1.0 / float(b_mat.shape[1]), dtype=np.float64)
        else:
            probs = probs / p_sum
        m_pick = int(rng.choice(b_mat.shape[1], p=probs))
        collapsed.append(b_mat[:, m_pick].copy())

        if k < n - 1:
            vec_r = proj[m_pick, :]
            nrm_r = float(np.linalg.norm(vec_r))
            if nrm_r > 1.0e-30:
                vec_r = vec_r / nrm_r
            # Contract vec_r(chi_{k+1}) with rc[k + 1](chi_{k+1}, d_{k+1}, chi_{k+2}) -> (d_{k+1}, chi_{k+2})
            cur = np.tensordot(vec_r, rc[k + 1], axes=([0], [0]))
    return collapsed


# ============================================================================
# 2. Pure-State `N`-Site MPS Cooling Kernels (`TEBD` & `Hybrid W^I + TDVP2`)
# ============================================================================


def _svd_split_pure_two_site(
    theta_4: np.ndarray,
    *,
    chi_max: int,
    direction: str,
    svd_cutoff: float = 1.0e-13,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Splits pure 2-site `theta_4` `(chi_L, d, d, chi_R)` into `(A_L, A_R, norm_factor, vn_entropy)`."""
    cl, d, _, cr = theta_4.shape
    mat = theta_4.reshape(cl * d, d * cr)
    raw_norm = float(np.linalg.norm(mat))
    if raw_norm <= 1.0e-30:
        raise RuntimeError("Pure METTS state collapsed to zero norm during cooling.")
    mat = mat / raw_norm
    u_m, sv, vh_m = safe_svd(mat)
    keep = max(1, min(int(chi_max), int(np.sum(sv > svd_cutoff * float(sv[0])))))
    u_k = u_m[:, :keep]
    s_k = sv[:keep]
    vh_k = vh_m[:keep, :]
    s_norm = float(np.linalg.norm(s_k))
    s_unit = s_k / s_norm
    p_sch = s_unit * s_unit
    nz = p_sch[p_sch > 1.0e-16]
    s_vn = float(-np.sum(nz * np.log(nz)))

    if direction == "right":
        a_l = u_k.reshape(cl, d, keep)
        a_r = (s_unit[:, None] * vh_k).reshape(keep, d, cr)
    else:
        a_l = (u_k * s_unit[None, :]).reshape(cl, d, keep)
        a_r = vh_k.reshape(keep, d, cr)
    return a_l, a_r, raw_norm * s_norm, s_vn


def _pure_tebd_strang_sweep(
    tensors: List[np.ndarray],
    gates_half: Sequence[np.ndarray],
    *,
    chi_max: int,
) -> Tuple[float, np.ndarray]:
    """One symmetric `L -> R` + `R -> L` Strang TEBD sweep on pure `3`-axis MPS tensors `(cl, d, cr)`."""
    n = len(tensors)
    log_norm = 0.0
    ents = np.zeros(n - 1, dtype=np.float64)

    for i in range(n - 1):
        theta = np.tensordot(tensors[i], tensors[i + 1], axes=([2], [0]))  # (cl, pL, pR, cr)
        th_g = np.einsum("pqrs,lrst->lpqt", gates_half[i], theta)
        a_l, a_r, nrm_s, s_vn = _svd_split_pure_two_site(th_g, chi_max=chi_max, direction="right")
        tensors[i] = a_l
        tensors[i + 1] = a_r
        log_norm += math.log(nrm_s)
        ents[i] = s_vn

    for i in range(n - 2, -1, -1):
        theta = np.tensordot(tensors[i], tensors[i + 1], axes=([2], [0]))
        th_g = np.einsum("pqrs,lrst->lpqt", gates_half[i], theta)
        a_l, a_r, nrm_s, s_vn = _svd_split_pure_two_site(th_g, chi_max=chi_max, direction="left")
        tensors[i] = a_l
        tensors[i + 1] = a_r
        log_norm += math.log(nrm_s)
        ents[i] = s_vn

    return log_norm, ents


def _pure_w1_zipup_and_compress(
    tensors: List[np.ndarray],
    w_prop: Sequence[np.ndarray],
    *,
    chi_max: int,
) -> Tuple[float, np.ndarray]:
    """Stoudenmire-White zip-up application of `w_prop` `(wl, p_out, p_in, wr)` to pure MPS `(cl, p_in, cr)`."""
    n = len(tensors)
    log_norm = 0.0
    chi_zip = max(8, 2 * int(chi_max))
    cur_list: List[np.ndarray] = []
    carry_3 = np.ones((1, 1, 1), dtype=np.complex128)  # (cz, wl, cl)

    for k in range(n):
        ak = tensors[k]  # (cl, p_in, cr)
        wk = w_prop[k]   # (wl, p_out, p_in, wr)
        cz = carry_3.shape[0]
        d = ak.shape[1]
        wr = wk.shape[3]
        cr = ak.shape[2]
        t1 = np.tensordot(carry_3, ak, axes=([2], [0]))          # (cz, wl, p_in, cr)
        t2 = np.tensordot(t1, wk, axes=([1, 2], [0, 2]))         # (cz, cr, p_out, wr)
        fused = t2.transpose(0, 2, 3, 1).reshape(cz, d, wr * cr)
        if k < n - 1:
            mat = fused.reshape(cz * d, wr * cr)
            nrm = float(np.linalg.norm(mat))
            if nrm <= 1.0e-30:
                raise RuntimeError("Zero norm in pure METTS W^I zip-up.")
            mat = mat / nrm
            log_norm += math.log(nrm)
            if min(mat.shape) <= chi_zip:
                q_m, r_m = np.linalg.qr(mat, mode="reduced")
                kp = q_m.shape[1]
                cur_list.append(q_m.reshape(cz, d, kp))
                carry_3 = r_m.reshape(kp, wr, cr)
            else:
                u_m, sv, vh_m = safe_svd(mat)
                kp = min(chi_zip, sv.size)
                s_k = sv[:kp]
                sn = float(np.linalg.norm(s_k))
                log_norm += math.log(sn)
                cur_list.append(u_m[:, :kp].reshape(cz, d, kp))
                carry_3 = ((s_k / sn)[:, None] * vh_m[:kp, :]).reshape(kp, wr, cr)
        else:
            nrm = float(np.linalg.norm(fused))
            if nrm <= 1.0e-30:
                raise RuntimeError("Zero norm at end of pure METTS W^I zip-up.")
            log_norm += math.log(nrm)
            cur_list.append(fused / nrm)

    ents = np.zeros(n - 1, dtype=np.float64)
    for i in range(n - 2, -1, -1):
        theta = np.tensordot(cur_list[i], cur_list[i + 1], axes=([2], [0]))
        a_l, a_r, nrm_s, s_vn = _svd_split_pure_two_site(theta, chi_max=chi_max, direction="left")
        log_norm += math.log(nrm_s)
        ents[i] = s_vn
        cur_list[i] = a_l
        cur_list[i + 1] = a_r

    for k in range(n):
        tensors[k] = cur_list[k]
    return log_norm, ents


def _pure_w1_complex_2nd_order_sweep(
    tensors: List[np.ndarray],
    mpo: LocalOperatorMPO,
    *,
    dtau_total: float,
    chi_max: int,
) -> Tuple[float, np.ndarray]:
    a1 = 0.5 * (1.0 + 1.0j) * float(dtau_total)
    a2 = 0.5 * (1.0 - 1.0j) * float(dtau_total)
    w_p1 = _build_zaletel_w1_propagator_mpo(mpo, a1)
    w_p2 = _build_zaletel_w1_propagator_mpo(mpo, a2)
    dl1, _ = _pure_w1_zipup_and_compress(
        tensors, w_p1, chi_max=max(chi_max, min(2 * chi_max, chi_max + 6))
    )
    dl2, ents2 = _pure_w1_zipup_and_compress(tensors, w_p2, chi_max=chi_max)
    return dl1 + dl2, ents2


def _pure_update_left_env(l_env: np.ndarray, a_left: np.ndarray, w_mpo: np.ndarray) -> np.ndarray:
    t1 = np.tensordot(l_env, a_left.conj(), axes=([0], [0]))  # (wl, kl, s, br)
    t2 = np.tensordot(t1, w_mpo, axes=([0, 2], [0, 1]))       # (kl, br, s', wr)
    return np.tensordot(t2, a_left, axes=([0, 2], [0, 1]))    # (br, wr, kr)


def _pure_update_right_env(r_env: np.ndarray, a_right: np.ndarray, w_mpo: np.ndarray) -> np.ndarray:
    t1 = np.tensordot(r_env, a_right.conj(), axes=([0], [2]))  # (wr, kr, bl, s)
    t2 = np.tensordot(t1, w_mpo, axes=([0, 3], [3, 1]))        # (kr, bl, wl, s')
    return np.tensordot(t2, a_right, axes=([0, 3], [2, 1]))    # (bl, wl, kl)


def _pure_apply_two_site_heff(
    l_env: np.ndarray,
    w_l: np.ndarray,
    w_r: np.ndarray,
    r_env: np.ndarray,
    theta_4: np.ndarray,
) -> np.ndarray:
    t1 = np.tensordot(l_env, theta_4, axes=([2], [0]))     # (bl, wl, pL', pR', kr)
    t2 = np.tensordot(t1, w_l, axes=([1, 2], [0, 2]))      # (bl, pR', kr, pL, wm)
    t3 = np.tensordot(t2, w_r, axes=([4, 1], [0, 2]))      # (bl, kr, pL, pR, wr)
    return np.tensordot(t3, r_env, axes=([4, 1], [1, 2]))  # (bl, pL, pR, br)


def _pure_apply_one_site_heff(
    l_env: np.ndarray,
    w_c: np.ndarray,
    r_env: np.ndarray,
    c_3: np.ndarray,
) -> np.ndarray:
    t1 = np.tensordot(l_env, c_3, axes=([2], [0]))         # (bl, wl, p', kr)
    t2 = np.tensordot(t1, w_c, axes=([1, 2], [0, 2]))      # (bl, kr, p, wr)
    return np.tensordot(t2, r_env, axes=([3, 1], [1, 2]))  # (bl, p, br)


def _pure_tdvp2_symmetric_sweep(
    tensors: List[np.ndarray],
    mpo: LocalOperatorMPO,
    *,
    dtau_total: float,
    chi_max: int,
) -> Tuple[float, np.ndarray]:
    n = len(tensors)
    dt_half = 0.5 * float(dtau_total)
    log_norm = 0.0
    ents = np.zeros(n - 1, dtype=np.float64)

    r_envs = [np.ones((1, 1, 1), dtype=np.complex128) for _ in range(n + 1)]
    for k in range(n - 1, 0, -1):
        r_envs[k] = _pure_update_right_env(r_envs[k + 1], tensors[k], mpo.tensors[k])
    l_envs = [np.ones((1, 1, 1), dtype=np.complex128) for _ in range(n + 1)]

    for i in range(n - 1):
        theta = np.tensordot(tensors[i], tensors[i + 1], axes=([2], [0]))
        le, wl, wr, re = l_envs[i], mpo.tensors[i], mpo.tensors[i + 1], r_envs[i + 2]
        th_ev, dl2 = _krylov_exp_hermitian(
            lambda x, le=le, wl=wl, wr=wr, re=re: _pure_apply_two_site_heff(le, wl, wr, re, x),
            theta,
            dt_half,
        )
        log_norm += dl2
        a_l, a_r, nrm_s, s_vn = _svd_split_pure_two_site(th_ev, chi_max=chi_max, direction="right")
        log_norm += math.log(nrm_s)
        ents[i] = s_vn
        tensors[i] = a_l
        l_envs[i + 1] = _pure_update_left_env(l_envs[i], a_l, mpo.tensors[i])
        if i < n - 2:
            le1, wc1, re1 = l_envs[i + 1], mpo.tensors[i + 1], r_envs[i + 2]
            a_rb, dl1 = _krylov_exp_hermitian(
                lambda x, le1=le1, wc1=wc1, re1=re1: _pure_apply_one_site_heff(le1, wc1, re1, x),
                a_r,
                -dt_half,
            )
            log_norm += dl1
            tensors[i + 1] = a_rb
        else:
            tensors[i + 1] = a_r

    for i in range(n - 2, -1, -1):
        theta = np.tensordot(tensors[i], tensors[i + 1], axes=([2], [0]))
        le, wl, wr, re = l_envs[i], mpo.tensors[i], mpo.tensors[i + 1], r_envs[i + 2]
        th_ev, dl2 = _krylov_exp_hermitian(
            lambda x, le=le, wl=wl, wr=wr, re=re: _pure_apply_two_site_heff(le, wl, wr, re, x),
            theta,
            dt_half,
        )
        log_norm += dl2
        a_l, a_r, nrm_s, s_vn = _svd_split_pure_two_site(th_ev, chi_max=chi_max, direction="left")
        log_norm += math.log(nrm_s)
        ents[i] = s_vn
        tensors[i + 1] = a_r
        r_envs[i + 1] = _pure_update_right_env(r_envs[i + 2], a_r, mpo.tensors[i + 1])
        if i > 0:
            le1, wc1, re1 = l_envs[i], mpo.tensors[i], r_envs[i + 1]
            a_lb, dl1 = _krylov_exp_hermitian(
                lambda x, le1=le1, wc1=wc1, re1=re1: _pure_apply_one_site_heff(le1, wc1, re1, x),
                a_l,
                -dt_half,
            )
            log_norm += dl1
            tensors[i] = a_lb
        else:
            tensors[i] = a_l

    return log_norm, ents


def _pure_expectation_one_body_sum_and_cov(
    mps: Sequence[np.ndarray],
    ops_a: Sequence[np.ndarray],
    ops_b: Sequence[np.ndarray] | None = None,
) -> Tuple[float, float]:
    b_list = ops_a if ops_b is None else ops_b
    n = len(mps)
    d = mps[0].shape[1]
    id_d = np.eye(d, dtype=np.complex128)
    env = np.ones((1, 1, 1), dtype=np.complex128)
    for k in range(n):
        oa = ops_a[k]
        ob = b_list[k]
        oab = oa @ ob
        if k == 0:
            w = np.zeros((1, d, d, 4), dtype=np.complex128)
            w[0, :, :, 0] = id_d
            w[0, :, :, 1] = oa
            w[0, :, :, 2] = ob
            w[0, :, :, 3] = oab
        elif k == n - 1:
            w = np.zeros((4, d, d, 2), dtype=np.complex128)
            w[0, :, :, 0] = oa
            w[1, :, :, 0] = id_d
            w[0, :, :, 1] = oab
            w[1, :, :, 1] = ob
            w[2, :, :, 1] = oa
            w[3, :, :, 1] = id_d
        else:
            w = np.zeros((4, d, d, 4), dtype=np.complex128)
            w[0, :, :, 0] = id_d
            w[0, :, :, 1] = oa
            w[0, :, :, 2] = ob
            w[0, :, :, 3] = oab
            w[1, :, :, 1] = id_d
            w[1, :, :, 3] = ob
            w[2, :, :, 2] = id_d
            w[2, :, :, 3] = oa
            w[3, :, :, 3] = id_d
        ak = mps[k]
        t1 = np.tensordot(env, ak.conj(), axes=([0], [0]))
        t2 = np.tensordot(t1, w, axes=([0, 2], [0, 1]))
        env = np.tensordot(t2, ak, axes=([0, 2], [0, 1]))
    return float(np.real(env[0, 0, 0])), float(np.real(env[0, 1, 0]))


def _cool_cps_to_metts(
    ext: _ExtractedPhysicalHamiltonian,
    cps_kets: Sequence[np.ndarray],
    beta_meV_inv: float,
    *,
    chi_max: int,
    evolver: str,
    dbeta_max: float | None = None,
    precomputed_bond_hs: Sequence[np.ndarray] | None = None,
) -> Tuple[List[np.ndarray], float, np.ndarray]:
    """
    Cools CPS `|i>` to `|phi(beta)> = exp(-(beta / 2) H) |i> / ||...||`, returning
    `(mps_tensors, log_psi_norm = ln ||exp(-(beta / 2) H) |i>||, bond_entropies)`.
    """
    tensors = _cps_vectors_to_mps(cps_kets)
    n = ext.num_sites
    d = ext.local_space.dim
    db_cap = float(dbeta_max) if dbeta_max is not None else (0.08 / ext.energy_scale_typical_meV)
    use_tebd = evolver in ("tebd", "tebd2")
    bond_hs = (
        list(precomputed_bond_hs)
        if precomputed_bond_hs is not None
        else (_build_nn_bond_hamiltonians(ext) if use_tebd else [])
    )

    beta_cur = 0.0
    log_norm = 0.0
    ents = np.zeros(n - 1, dtype=np.float64)
    cached_tau = -1.0
    gates_half: List[np.ndarray] = []
    n_steps_done = 0

    while beta_cur < float(beta_meV_inv) - 1.0e-15:
        if use_tebd:
            if beta_cur * ext.energy_scale_typical_meV <= 2.5:
                step_cap = db_cap
            else:
                step_cap = min(2.5 * db_cap, max(db_cap, 0.05 * beta_cur))
        else:
            if beta_cur * ext.energy_scale_typical_meV <= 1.2:
                step_cap = db_cap
            else:
                step_cap = min(12.0 * db_cap, max(db_cap, 0.14 * beta_cur))
        rem = float(beta_meV_inv) - beta_cur
        if rem <= 1.25 * step_cap:
            db_step = rem
        else:
            n_rem = max(1, int(math.ceil(rem / step_cap)))
            db_step = min(step_cap, rem / float(n_rem))
        dtau = 0.5 * db_step

        if use_tebd:
            if abs(dtau - cached_tau) > 1.0e-15:
                gates_half = [_exp_hermitian_gate(hb, 0.5 * dtau).reshape(d, d, d, d) for hb in bond_hs]
                cached_tau = dtau
            dl, ents = _pure_tebd_strang_sweep(tensors, gates_half, chi_max=chi_max)
            log_norm += dl
        elif evolver == "w1_mpo" or (
            evolver == "hybrid_w1_tdvp2"
            and (n_steps_done < 2 or beta_cur * ext.energy_scale_typical_meV < 0.14)
        ):
            w1_sub = max(1, int(math.ceil(dtau * ext.energy_scale_typical_meV / 0.03)))
            for _ in range(w1_sub):
                dl, ents = _pure_w1_complex_2nd_order_sweep(
                    tensors, ext.mpo_meV, dtau_total=dtau / float(w1_sub), chi_max=chi_max
                )
                log_norm += dl
        else:
            dl, ents = _pure_tdvp2_symmetric_sweep(
                tensors, ext.mpo_meV, dtau_total=dtau, chi_max=chi_max
            )
            log_norm += dl

        beta_cur += db_step
        n_steps_done += 1

    return tensors, log_norm, ents


# ============================================================================
# 3. Public `METTSResult`, `run_metts_thermodynamics` & Crossover Comparison
# ============================================================================


@dataclass
class METTSResult:
    """
    Finite-temperature METTS thermodynamic & Kubo magnetic susceptibility profiles with
    Block-Jackknife 1-sigma statistical uncertainties.
    """

    evolver_used: str
    num_sites: int
    local_dim: int
    chi_max: int
    n_samples: int
    n_warmup: int
    temperatures_K: np.ndarray
    internal_energy_per_site_meV: np.ndarray
    internal_energy_err_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    specific_heat_err_J_per_mol_K: np.ndarray
    entropy_J_per_mol_K: np.ndarray  # NaN if single isolated T without high-T integration
    entropy_err_J_per_mol_K: np.ndarray
    magnetization_per_site_muB: np.ndarray  # shape (n_T, 3)
    magnetization_err_muB: np.ndarray  # shape (n_T, 3)
    chi_kubo_tensor_emu_per_mol: np.ndarray  # shape (n_T, 3, 3)
    chi_kubo_tensor_err_emu_per_mol: np.ndarray  # shape (n_T, 3, 3)
    chi_iso_emu_per_mol: np.ndarray
    chi_iso_err_emu_per_mol: np.ndarray
    van_vleck_chi_added_emu_per_mol: np.ndarray  # shape (3, 3)
    mean_half_cut_entropies: np.ndarray
    mean_max_bond_entropies: np.ndarray
    max_bond_dims_used: np.ndarray
    kubo_axes_methods: Tuple[str, str, str]
    wall_time_s: float
    backend_used: str = "python"
    # Part of `entropy_err_J_per_mol_K` from the beta-quadrature (trapezoid minus Hermite estimate)
    entropy_quadrature_err_J_per_mol_K: np.ndarray | None = None
    entropy_note: str | None = None
    specific_heat_bias_corrected_J_per_mol_K: np.ndarray | None = None
    specific_heat_jackknife_bias_J_per_mol_K: np.ndarray | None = None

    @property
    def method_used(self) -> str:
        return "metts"

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method_used": "metts",
            "backend_used": self.backend_used,
            "evolver_used": self.evolver_used,
            "num_sites": int(self.num_sites),
            "local_dim": int(self.local_dim),
            "chi_max": int(self.chi_max),
            "n_samples": int(self.n_samples),
            "n_warmup": int(self.n_warmup),
            "temperatures_K": self.temperatures_K.tolist(),
            "internal_energy_per_site_meV": self.internal_energy_per_site_meV.tolist(),
            "internal_energy_err_meV": self.internal_energy_err_meV.tolist(),
            "specific_heat_J_per_mol_K": self.specific_heat_J_per_mol_K.tolist(),
            "specific_heat_err_J_per_mol_K": self.specific_heat_err_J_per_mol_K.tolist(),
            "entropy_J_per_mol_K": [
                None if math.isnan(float(x)) else float(x) for x in self.entropy_J_per_mol_K
            ],
            "entropy_err_J_per_mol_K": [
                None if math.isnan(float(x)) else float(x) for x in self.entropy_err_J_per_mol_K
            ],
            "entropy_note": self.entropy_note,
            "chi_iso_emu_per_mol": self.chi_iso_emu_per_mol.tolist(),
            "chi_iso_err_emu_per_mol": self.chi_iso_err_emu_per_mol.tolist(),
            "chi_xx_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 0, 0].tolist(),
            "chi_yy_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 1, 1].tolist(),
            "chi_zz_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 2, 2].tolist(),
            "magnetization_per_site_muB": self.magnetization_per_site_muB.tolist(),
            "mean_half_cut_entropies": self.mean_half_cut_entropies.tolist(),
            "mean_max_bond_entropies": self.mean_max_bond_entropies.tolist(),
            "max_bond_dims_used": self.max_bond_dims_used.tolist(),
            "van_vleck_chi_iso_added_emu_per_mol": float(
                np.trace(self.van_vleck_chi_added_emu_per_mol) / 3.0
            ),
            "wall_time_s": float(self.wall_time_s),
        }


def run_metts_thermodynamics(
    spec: Any,
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    chi_max: int = 16,
    n_samples: int = 24,
    n_warmup: int = 4,
    n_jackknife_blocks: int = 8,
    evolver: str = "auto",
    dbeta_max: float | None = None,
    energy_unit: str | None = None,
    g_tensor: np.ndarray | None = None,
    van_vleck_chi_emu_per_mol: np.ndarray | None = None,
    include_metadata_van_vleck: bool = True,
    compute_susceptibility: bool = True,
    finite_field_delta_T: float | None = None,
    use_cpp: bool = True,
    seed: int = 42,
) -> METTSResult:
    """
    Evaluates low-to-intermediate temperature thermodynamics (`U(T)`, `C_mag(T)`, `<M(T)>`, and
    `[H, M_a] != 0`-safe CRN-reweighted Kubo `chi_{ab}(T)`) via pure-state METTS Markov sampling
    with Block-Jackknife 1-sigma statistical uncertainties.
    """
    t0 = time.perf_counter()
    is_custom_lme = hasattr(spec, "to_extracted_purification_hamiltonian")
    sp = spec if (is_custom_lme or isinstance(spec, SpinModelSpec)) else SpinModelSpec.from_dict(dict(spec))
    fam_label = str(getattr(sp, "family", "multilevel_cef"))
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or not np.all(np.isfinite(temps)) or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must be a non-empty array of finite strictly positive temperatures [K].")
    if int(n_samples) < 2:
        raise ValueError("METTS requires n_samples >= 2 for Block-Jackknife uncertainty estimation.")

    from .purification import _warn_if_tj_grand_canonical_ignores_filling

    _warn_if_tj_grand_canonical_ignores_filling(sp, "run_metts_thermodynamics")

    if energy_unit is not None:
        e_unit = str(energy_unit)
    elif not is_custom_lme and isinstance(sp.metadata, Mapping) and "energy_unit" in sp.metadata:
        e_unit = str(sp.metadata["energy_unit"])
    else:
        e_unit = "meV"
    e_scale = energy_to_mev(1.0, e_unit)

    ext0 = _extract_purification_hamiltonian(
        sp,
        energy_scale_meV=e_scale,
        g_tensor_override=g_tensor,
        van_vleck_chi_override=van_vleck_chi_emu_per_mol,
        include_metadata_van_vleck=include_metadata_van_vleck,
    )
    n_sites = ext0.num_sites
    d = ext0.local_space.dim
    bases = _local_collapse_bases(d)
    n_bases = len(bases)

    ev_low = str(evolver).strip().lower()
    if ev_low == "auto":
        ev_used = "tebd" if ext0.is_nearest_neighbor_1d else "hybrid_w1_tdvp2"
    elif ev_low in ("tebd", "tebd2", "w1_mpo", "tdvp2", "hybrid_w1_tdvp2"):
        if ev_low.startswith("tebd") and not ext0.is_nearest_neighbor_1d:
            raise ValueError(f"TEBD requires nearest-neighbor 1D interactions (got {fam_label!r}).")
        if ev_low == "tdvp2" and not ext0.is_nearest_neighbor_1d:
            warnings.warn(
                f"METTS collapses to chi=1 product states where pure 2-site TDVP projects out non-nearest-neighbor "
                f"1D couplings on {fam_label!r}; upgrading evolver='tdvp2' to 'hybrid_w1_tdvp2' (initial W^I MPO "
                "subspace enrichment before 2-site TDVP steps).",
                UserWarning,
                stacklevel=2,
            )
            ev_used = "hybrid_w1_tdvp2"
        else:
            ev_used = ev_low
    else:
        raise ValueError(f"Unknown evolver {evolver!r}.")

    bond_hs0 = _build_nn_bond_hamiltonians(ext0) if ev_used.startswith("tebd") else None
    tr_sym = _spec_is_time_reversal_symmetric(sp)

    # Determine Kubo axis modes
    axes_methods: List[str] = ["skipped", "skipped", "skipped"]
    if compute_susceptibility:
        for b_ax in range(3):
            if ext0.mag_commutes_with_h[b_ax] and len(ext0.mag_site_ops_muB[b_ax]) == n_sites:
                axes_methods[b_ax] = "commuting_exact_covariance"
            else:
                axes_methods[b_ax] = (
                    "crn_reweighted_trs_kubo" if tr_sym else "crn_reweighted_centered_kubo"
                )

    n_t = temps.size
    u_site = np.zeros(n_t, dtype=np.float64)
    u_err = np.zeros(n_t, dtype=np.float64)
    c_mol = np.zeros(n_t, dtype=np.float64)
    c_err = np.zeros(n_t, dtype=np.float64)
    c_bc = np.zeros(n_t, dtype=np.float64)
    c_jk_bias = np.zeros(n_t, dtype=np.float64)
    mag_site = np.zeros((n_t, 3), dtype=np.float64)
    mag_err = np.zeros((n_t, 3), dtype=np.float64)
    chi_ten = np.zeros((n_t, 3, 3), dtype=np.float64) if compute_susceptibility else np.full((n_t, 3, 3), np.nan, dtype=np.float64)
    chi_ten_err = np.zeros((n_t, 3, 3), dtype=np.float64) if compute_susceptibility else np.full((n_t, 3, 3), np.nan, dtype=np.float64)
    chi_iso = np.zeros(n_t, dtype=np.float64) if compute_susceptibility else np.full(n_t, np.nan, dtype=np.float64)
    chi_iso_err = np.zeros(n_t, dtype=np.float64) if compute_susceptibility else np.full(n_t, np.nan, dtype=np.float64)
    half_s_mean = np.zeros(n_t, dtype=np.float64)
    max_s_mean = np.zeros(n_t, dtype=np.float64)
    max_chi_used = np.zeros(n_t, dtype=np.int64)

    n_samp = int(n_samples)
    n_warm = max(1, int(n_warmup))
    n_blk = max(2, min(int(n_jackknife_blocks), n_samp))
    can_use_cpp = bool(use_cpp and _cpp is not None and hasattr(_cpp, "run_metts_step"))
    backend_str = "cpp20_kamestm" if can_use_cpp else "python"
    tot_stm_units = n_t * (n_warm + n_samp)
    ham0_cpp = _ext_to_cpp_ham_dict(ext0, include_bond_hs=ev_used.startswith("tebd")) if can_use_cpp else None

    with scoped_solver_run(
        action="run_metts_thermodynamics",
        family=fam_label,
        solver="metts",
    ) as (run_node, is_top):
        if is_top:
            run_node.init_finite_temperature(
                temps,
                solver="metts",
                total_units=tot_stm_units,
                total_samples=n_samp,
                phase="metts_warmup",
                backend=backend_str,
            )
            if can_use_cpp and run_node._cpp_handle is not None:
                run_node._cpp_handle.init_finite_temperature(
                    temps.tolist(), "metts_warmup", tot_stm_units, n_samp
                )

        for t_idx, t_k in enumerate(temps):
            rng = np.random.default_rng(int(seed) + 7919 * t_idx)
            beta = 1.0 / (KB_MEV_PER_K * float(t_k))
            kt = 1.0 / beta

            m_scale_muB = [1.0, 1.0, 1.0]
            for b_ax in range(3):
                if len(ext0.mag_site_ops_muB[b_ax]) > 0:
                    ms = max(float(np.linalg.norm(m_op, ord=2)) for m_op in ext0.mag_site_ops_muB[b_ax])
                    if ms > 1.0e-12:
                        m_scale_muB[b_ax] = ms
            if finite_field_delta_T is not None:
                db_T_axes = [float(finite_field_delta_T)] * 3
            else:
                e_ref = min(kt, ext0.energy_scale_typical_meV)
                db_T_axes = [
                    max(
                        1.0e-12,
                        min(0.04, 0.035 * e_ref / (2.0 * MUB_MEV_PER_T * max(1.0e-3, m_scale_muB[b_ax]))),
                    )
                    for b_ax in range(3)
                ]
            pert_exts: Dict[Tuple[int, int], Tuple[_ExtractedPhysicalHamiltonian, str, List[np.ndarray] | None]] = {}
            pert_keys_cpp: List[Tuple[int, int]] = []
            pert_hams_cpp: List[Dict[str, Any]] = []
            pert_evs_cpp: List[str] = []
            if compute_susceptibility:
                for b_ax in range(3):
                    if axes_methods[b_ax] == "commuting_exact_covariance":
                        continue
                    for sgn in (+1, -1):
                        b_vec = [0.0, 0.0, 0.0]
                        b_vec[b_ax] = float(sgn) * db_T_axes[b_ax]
                        ext_b = _extract_purification_hamiltonian(
                            sp,
                            energy_scale_meV=e_scale,
                            g_tensor_override=g_tensor,
                            van_vleck_chi_override=van_vleck_chi_emu_per_mol,
                            include_metadata_van_vleck=include_metadata_van_vleck,
                            extra_field_cubic_T=b_vec,
                        )
                        ev_b = "tebd" if (ev_used.startswith("tebd") and ext_b.is_nearest_neighbor_1d) else "hybrid_w1_tdvp2"
                        if can_use_cpp:
                            pert_keys_cpp.append((int(b_ax), int(sgn)))
                            pert_hams_cpp.append(_ext_to_cpp_ham_dict(ext_b, include_bond_hs=(ev_b == "tebd")))
                            pert_evs_cpp.append(ev_b)
                        else:
                            bhs_b = _build_nn_bond_hamiltonians(ext_b) if ev_b == "tebd" else None
                            pert_exts[(b_ax, sgn)] = (ext_b, ev_b, bhs_b)

            prev_b_idx = [int(rng.integers(0, n_bases)) for _ in range(n_sites)]
            cps_cur = [
                bases[prev_b_idx[s_i]][:, int(rng.integers(0, d))].copy()
                for s_i in range(n_sites)
            ]

            raw_vecs: List[np.ndarray] = []
            hs_list: List[float] = []
            ms_list: List[float] = []
            mchi_val = 1

            def _est_fn(avg: np.ndarray) -> np.ndarray:
                e_m = float(avg[0])
                var_e = max(0.0, float(avg[1]) - e_m * e_m)
                u_s = e_m / float(n_sites)
                c_s = (R_GAS_J_PER_MOL_K / float(n_sites)) * (beta * beta * var_e)
                m_m = avg[2:5]
                mag_s = (m_m / float(n_sites)) + ext0.mu_vv_per_site_muB

                chi_t = np.zeros((3, 3), dtype=np.float64)
                if compute_susceptibility:
                    mm_avg = avg[5:14].reshape(3, 3)
                    for b_ax in range(3):
                        if axes_methods[b_ax] != "commuting_exact_covariance":
                            denom_mev_b = 2.0 * MUB_MEV_PER_T * db_T_axes[b_ax] * float(n_sites)
                            rp_m = max(1.0e-12, float(avg[14 + b_ax]))
                            rm_m = max(1.0e-12, float(avg[26 + b_ax]))
                            mp_vec = avg[17 + 3 * b_ax : 20 + 3 * b_ax] / rp_m
                            mm_vec = avg[29 + 3 * b_ax : 32 + 3 * b_ax] / rm_m
                            chi_t[:, b_ax] = CHI_ION_MEV_TO_EMU_PER_MOL * ((mp_vec - mm_vec) / denom_mev_b)
                    for b_ax in range(3):
                        if axes_methods[b_ax] == "commuting_exact_covariance":
                            for a_ax in range(3):
                                if axes_methods[a_ax] == "commuting_exact_covariance":
                                    cov_ab = float(mm_avg[a_ax, b_ax] - m_m[a_ax] * m_m[b_ax])
                                    if a_ax == b_ax:
                                        cov_ab = max(0.0, cov_ab)
                                    chi_t[a_ax, b_ax] = CHI_ION_MEV_TO_EMU_PER_MOL * (beta * cov_ab / float(n_sites))
                                else:
                                    chi_t[a_ax, b_ax] = chi_t[b_ax, a_ax]
                    chi_t = 0.5 * (chi_t + chi_t.T) + ext0.van_vleck_chi_emu_per_mol
                chi_i = float(np.trace(chi_t) / 3.0)
                return np.concatenate([[u_s, c_s, chi_i], mag_s, chi_t.reshape(9)])

            for step in range(n_warm + n_samp):
                stm_check_stopped()
                next_b_idx = [
                    (prev_b_idx[s_i] + 1 + int(rng.integers(0, max(1, n_bases - 1)))) % n_bases
                    for s_i in range(n_sites)
                ]
                if step % 4 == 0:
                    # One common basis for all sites: with independent choices some sites are always measured along the
                    # easy axis and keep the sign of the magnetisation (no ergodicity for easy-axis ferromagnets). Not at
                    # every step, because it doubles the scatter for isotropic antiferromagnets
                    next_b_idx = [next_b_idx[0]] * n_sites
                site_b = [bases[b_i] for b_i in next_b_idx]
                prev_b_idx = next_b_idx
                do_meas = step >= n_warm

                if can_use_cpp:
                    u_draws = rng.random(n_sites).tolist()
                    step_d = _cpp.run_metts_step(
                        ham0_cpp,
                        pert_keys_cpp,
                        pert_hams_cpp,
                        ev_used,
                        pert_evs_cpp,
                        cps_cur,
                        float(beta),
                        int(chi_max),
                        float(dbeta_max) if dbeta_max is not None else -1.0,
                        bool(do_meas),
                        site_b,
                        u_draws,
                    )
                    cps_cur = [np.asarray(v, dtype=np.complex128).copy() for v in step_d["next_cps"]]
                    if do_meas:
                        raw_vecs.append(np.asarray(step_d["rec38"], dtype=np.float64))
                        hs_list.append(float(step_d["half_s"]))
                        ms_list.append(float(step_d["max_s"]))
                        mchi_val = max(mchi_val, int(step_d["max_chi"]))
                else:
                    mps0, ln_nrm0, ents0 = _cool_cps_to_metts(
                        ext0,
                        cps_cur,
                        beta,
                        chi_max=int(chi_max),
                        evolver=ev_used,
                        dbeta_max=dbeta_max,
                        precomputed_bond_hs=bond_hs0,
                    )
                    if do_meas:
                        rec = np.zeros(38, dtype=np.float64)
                        e1 = ext0.mpo_meV.expectation(mps0)
                        e2 = ext0.mpo_meV.expectation_squared(mps0)
                        rec[0] = e1
                        rec[1] = e2
                        m_vec = np.zeros(3, dtype=np.float64)
                        mm_mat = np.zeros((3, 3), dtype=np.float64)
                        for a_i in range(3):
                            ma, ma2 = _pure_expectation_one_body_sum_and_cov(mps0, ext0.mag_site_ops_muB[a_i])
                            m_vec[a_i] = ma
                            mm_mat[a_i, a_i] = ma2
                        for a_i in range(3):
                            for b_i in range(a_i + 1, 3):
                                if ext0.mag_commutes_with_h[a_i] or ext0.mag_commutes_with_h[b_i]:
                                    _, mab = _pure_expectation_one_body_sum_and_cov(
                                        mps0, ext0.mag_site_ops_muB[a_i], ext0.mag_site_ops_muB[b_i]
                                    )
                                    mm_mat[a_i, b_i] = mab
                                    mm_mat[b_i, a_i] = mab
                        rec[2:5] = m_vec
                        rec[5:14] = mm_mat.reshape(9)

                        if compute_susceptibility:
                            for b_ax in range(3):
                                if axes_methods[b_ax] == "commuting_exact_covariance":
                                    continue
                                ext_p, ev_p, bhs_p = pert_exts[(b_ax, +1)]
                                ext_m, ev_m, bhs_m = pert_exts[(b_ax, -1)]
                                mps_p, ln_p, _ = _cool_cps_to_metts(
                                    ext_p, cps_cur, beta, chi_max=int(chi_max), evolver=ev_p, dbeta_max=dbeta_max, precomputed_bond_hs=bhs_p
                                )
                                mps_m, ln_m, _ = _cool_cps_to_metts(
                                    ext_m, cps_cur, beta, chi_max=int(chi_max), evolver=ev_m, dbeta_max=dbeta_max, precomputed_bond_hs=bhs_m
                                )
                                rp = math.exp(max(-60.0, min(60.0, 2.0 * (ln_p - ln_nrm0))))
                                rm = math.exp(max(-60.0, min(60.0, 2.0 * (ln_m - ln_nrm0))))
                                rec[14 + b_ax] = rp
                                rec[26 + b_ax] = rm
                                for a_i in range(3):
                                    mp_a, _ = _pure_expectation_one_body_sum_and_cov(mps_p, ext_p.mag_site_ops_muB[a_i])
                                    mm_a, _ = _pure_expectation_one_body_sum_and_cov(mps_m, ext_m.mag_site_ops_muB[a_i])
                                    rec[17 + 3 * b_ax + a_i] = rp * mp_a
                                    rec[29 + 3 * b_ax + a_i] = rm * mm_a

                        raw_vecs.append(rec)
                        hs_list.append(float(ents0[(n_sites - 1) // 2]))
                        ms_list.append(float(np.max(ents0)))
                        mchi_val = max(mchi_val, max(int(t.shape[2]) for t in mps0[:-1]))

                    cps_cur = _collapse_pure_mps_to_cps(mps0, site_b, rng)

                if is_top:
                    done_u = t_idx * (n_warm + n_samp) + step + 1
                    cur_cnt = len(raw_vecs)
                    if cur_cnt > 0:
                        run_est = _est_fn(np.mean(np.stack(raw_vecs, axis=0), axis=0))
                        u_run = float(run_est[0])
                        c_run = float(run_est[1])
                        chi_run = float(run_est[2]) if compute_susceptibility else float("nan")
                        hs_run = float(np.mean(hs_list))
                        st_lbl = "done" if cur_cnt == n_samp else f"sampling({cur_cnt}/{n_samp})"
                        ph_lbl = f"T_{t_k:.3g}K_sample_{cur_cnt}/{n_samp}"
                    else:
                        u_run = float("nan")
                        c_run = float("nan")
                        chi_run = float("nan")
                        hs_run = float("nan")
                        st_lbl = f"warmup({step + 1}/{n_warm})"
                        ph_lbl = f"T_{t_k:.3g}K_warmup_{step + 1}/{n_warm}"
                    run_node.publish_python_finite_temperature(
                        phase=ph_lbl,
                        completed_units=done_u,
                        total_units=tot_stm_units,
                        temp_index=t_idx,
                        state_label=st_lbl,
                        u_per_site_meV=(None if math.isnan(u_run) else u_run),
                        c_J_mol_K=(None if math.isnan(c_run) else c_run),
                        chi_iso_emu_mol=(None if math.isnan(chi_run) else chi_run),
                        half_cut_entropy=(None if math.isnan(hs_run) else hs_run),
                        max_bond_dim=mchi_val,
                        sample_count=cur_cnt,
                        backend=backend_str,
                    )
                    if can_use_cpp and run_node._cpp_handle is not None:
                        run_node._cpp_handle.publish_finite_temperature_point(
                            ph_lbl,
                            done_u,
                            tot_stm_units,
                            t_idx,
                            st_lbl,
                            u_run,
                            c_run,
                            float("nan"),
                            chi_run,
                            hs_run,
                            mchi_val,
                            cur_cnt,
                        )

            arr_all = np.stack(raw_vecs, axis=0)
            splits = [sp_blk for sp_blk in np.array_split(arr_all, n_blk, axis=0) if sp_blk.shape[0] > 0]
            n_tot_blk = int(arr_all.shape[0])
            tot_sum = np.sum(arr_all, axis=0)
            est_full = _est_fn(tot_sum / float(n_tot_blk))
            g_cnt = len(splits)
            if g_cnt < 2:
                se_full = np.zeros_like(est_full)
                theta_j = est_full.copy()
            else:
                # Busing-Meijer-Leeden (1999) unequal-block delete-m_g jackknife:
                # point estimate `est_full` uses the unweighted full-sample mean (independent of block count),
                # while SE and finite-sample bias account for exact block sizes m_g.
                pseudo_list: List[np.ndarray] = []
                h_vals: List[float] = []
                m_vals: List[int] = []
                for sp_blk in splits:
                    m_g = int(sp_blk.shape[0])
                    if m_g >= n_tot_blk:
                        continue
                    loo_mean_g = (tot_sum - np.sum(sp_blk, axis=0)) / float(n_tot_blk - m_g)
                    loo_est_g = _est_fn(loo_mean_g)
                    h_g = float(n_tot_blk) / float(m_g)
                    pseudo_list.append(h_g * est_full - (h_g - 1.0) * loo_est_g)
                    h_vals.append(h_g)
                    m_vals.append(m_g)
                g_eff = len(pseudo_list)
                if g_eff < 2:
                    se_full = np.zeros_like(est_full)
                    theta_j = est_full.copy()
                else:
                    theta_j = sum((float(m_g) / float(n_tot_blk)) * pv for m_g, pv in zip(m_vals, pseudo_list))
                    var_jk = sum(
                        ((pv - theta_j) ** 2) / max(1.0e-12, h_g - 1.0)
                        for h_g, pv in zip(h_vals, pseudo_list)
                    ) / float(g_eff)
                    se_full = np.sqrt(np.maximum(0.0, var_jk))

            u_site[t_idx] = est_full[0]
            u_err[t_idx] = se_full[0]
            c_mol[t_idx] = est_full[1]
            c_err[t_idx] = se_full[1]
            c_bc[t_idx] = float(theta_j[1])
            c_jk_bias[t_idx] = float(est_full[1] - theta_j[1])
            if compute_susceptibility:
                chi_iso[t_idx] = est_full[2]
                chi_iso_err[t_idx] = se_full[2]
                chi_ten[t_idx] = est_full[6:15].reshape(3, 3)
                chi_ten_err[t_idx] = se_full[6:15].reshape(3, 3)
            mag_site[t_idx] = est_full[3:6]
            mag_err[t_idx] = se_full[3:6]
            half_s_mean[t_idx] = float(np.mean(hs_list))
            max_s_mean[t_idx] = float(np.mean(ms_list))
            max_chi_used[t_idx] = mchi_val

        # Entropy `S / (N k_B) = ln d + beta u(beta) - int_0^beta u(b') db'` when the grid reaches high T
        # (`beta_min * E_typ <= 0.45`). The integral uses cubic Hermite quadrature with the measured slope
        # `du/dbeta = -(C / N k_B) / beta^2`; the trapezoid-minus-Hermite difference is kept as a quadrature
        # error estimate and added to the error bar. The result is NOT clipped at zero: a negative entropy
        # is a visible sign that the temperature grid is too coarse.
        s_mol = np.full(n_t, np.nan, dtype=np.float64)
        s_err = np.full(n_t, np.nan, dtype=np.float64)
        s_quad = np.full(n_t, np.nan, dtype=np.float64)
        entropy_note: str | None = None
        if n_t >= 2:
            betas_all = 1.0 / (KB_MEV_PER_K * temps)
            ord_b = np.argsort(betas_all)
            b_sorted = betas_all[ord_b]
            u_sorted = u_site[ord_b]
            u_se_sorted = u_err[ord_b]
            du_sorted = -(c_mol[ord_b] / R_GAS_J_PER_MOL_K) / b_sorted**2  # du/dbeta per site
            if b_sorted[0] * ext0.energy_scale_typical_meV <= 0.45:
                u_inf = _infinite_temperature_energy_meV(ext0) / float(n_sites)
                int_u = np.zeros(n_t, dtype=np.float64)
                int_var = np.zeros(n_t, dtype=np.float64)
                quad_err = np.zeros(n_t, dtype=np.float64)
                # [0, beta_0]: quadratic through u(0) = u_inf, u(beta_0) and u'(beta_0) (exact for quadratics)
                b0 = float(b_sorted[0])
                c2 = (du_sorted[0] * b0 - (u_sorted[0] - u_inf)) / b0**2
                c1 = du_sorted[0] - 2.0 * c2 * b0
                int_u[0] = u_inf * b0 + 0.5 * c1 * b0**2 + c2 * b0**3 / 3.0
                quad_err[0] = abs(int_u[0] - 0.5 * b0 * (u_inf + u_sorted[0]))
                int_var[0] = (0.5 * b0 * u_se_sorted[0]) ** 2
                for k_i in range(1, n_t):
                    db_k = b_sorted[k_i] - b_sorted[k_i - 1]
                    seg_trap = 0.5 * db_k * (u_sorted[k_i - 1] + u_sorted[k_i])
                    seg_herm = seg_trap + (db_k**2 / 12.0) * (du_sorted[k_i - 1] - du_sorted[k_i])
                    int_u[k_i] = int_u[k_i - 1] + seg_herm
                    quad_err[k_i] = quad_err[k_i - 1] + abs(seg_herm - seg_trap)
                    int_var[k_i] = int_var[k_i - 1] + (0.5 * db_k) ** 2 * (
                        u_se_sorted[k_i - 1] ** 2 + u_se_sorted[k_i] ** 2
                    )
                s_sorted = R_GAS_J_PER_MOL_K * (math.log(float(d)) - int_u + b_sorted * u_sorted)
                se_sorted = R_GAS_J_PER_MOL_K * np.sqrt(int_var + (b_sorted * u_se_sorted) ** 2 + quad_err**2)
                # A quadrature error above a quarter of the full range R ln d leaves the entropy undetermined.
                too_coarse = quad_err > 0.25 * math.log(float(d))
                if np.any(too_coarse):
                    s_sorted = np.where(too_coarse, np.nan, s_sorted)
                    t_bad = sorted(float(1.0 / (KB_MEV_PER_K * b)) for b in b_sorted[too_coarse])
                    entropy_note = (
                        f"entropy set to NaN at T = {', '.join(f'{t:.4g}' for t in t_bad)} K: the beta grid is too coarse "
                        "(quadrature error > R ln(d) / 4); add temperatures between these and the next higher one."
                    )
                inv_b = np.argsort(ord_b)
                s_mol = s_sorted[inv_b]
                s_err = se_sorted[inv_b]
                s_quad = (R_GAS_J_PER_MOL_K * quad_err)[inv_b]

        elapsed = time.perf_counter() - t0
        res = METTSResult(
            evolver_used=ev_used,
            num_sites=n_sites,
            local_dim=d,
            chi_max=int(chi_max),
            n_samples=n_samp,
            n_warmup=n_warm,
            temperatures_K=temps.copy(),
            internal_energy_per_site_meV=u_site,
            internal_energy_err_meV=u_err,
            specific_heat_J_per_mol_K=c_mol,
            specific_heat_err_J_per_mol_K=c_err,
            entropy_J_per_mol_K=s_mol,
            entropy_err_J_per_mol_K=s_err,
            magnetization_per_site_muB=mag_site,
            magnetization_err_muB=mag_err,
            chi_kubo_tensor_emu_per_mol=chi_ten,
            chi_kubo_tensor_err_emu_per_mol=chi_ten_err,
            chi_iso_emu_per_mol=chi_iso,
            chi_iso_err_emu_per_mol=chi_iso_err,
            van_vleck_chi_added_emu_per_mol=ext0.van_vleck_chi_emu_per_mol.copy(),
            mean_half_cut_entropies=half_s_mean,
            mean_max_bond_entropies=max_s_mean,
            max_bond_dims_used=max_chi_used,
            kubo_axes_methods=(axes_methods[0], axes_methods[1], axes_methods[2]),
            wall_time_s=elapsed,
            backend_used=backend_str,
            entropy_quadrature_err_J_per_mol_K=s_quad,
            entropy_note=entropy_note,
            specific_heat_bias_corrected_J_per_mol_K=c_bc,
            specific_heat_jackknife_bias_J_per_mol_K=c_jk_bias,
        )
        if is_top:
            run_node.publish_python_finite_temperature(
                phase="completed",
                completed_units=tot_stm_units,
                total_units=tot_stm_units,
                state_label="done",
                u_per_site_meV=u_site,
                c_J_mol_K=c_mol,
                s_J_mol_K=s_mol,
                chi_iso_emu_mol=(chi_iso if compute_susceptibility else None),
                half_cut_entropy=half_s_mean,
                max_bond_dim=max_chi_used,
                sample_count=np.full(n_t, n_samp, dtype=np.int32),
                backend=backend_str,
            )
            run_node.mark_completed(res.to_summary_dict(), certificate_issued=True)
        return res


def compare_purification_and_metts(
    spec: Any,
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    purification_chi_max: int = 20,
    metts_chi_max: int = 10,
    metts_n_samples: int = 20,
    metts_n_warmup: int = 4,
    ancilla_gauge: str = "hauschild_u4",
    physical_frame: Any = None,
    compute_susceptibility: bool = True,
    use_cpp: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Head-to-head finite-temperature crossover benchmark comparing TFD Purification (`d^2` super-sites,
    zero statistical variance, single high-to-low-T sweep) against pure-state METTS (`d` sites,
    `chi ~ chi_GS` low-T bond compression with Block-Jackknife 1-sigma error bars).
    """
    from .ftlm import run_ftlm_thermodynamics

    is_custom_lme = hasattr(spec, "to_extracted_purification_hamiltonian")
    sp = spec if (is_custom_lme or isinstance(spec, SpinModelSpec)) else SpinModelSpec.from_dict(dict(spec))
    fam_label = str(getattr(sp, "family", "multilevel_cef"))
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)

    pu: PurificationResult = run_purification_thermodynamics(
        sp,
        temps,
        chi_max=int(purification_chi_max),
        ancilla_gauge=ancilla_gauge,
        physical_frame=physical_frame,
        compute_susceptibility=compute_susceptibility,
        use_cpp=use_cpp,
    )
    mt: METTSResult = run_metts_thermodynamics(
        sp,
        temps,
        chi_max=int(metts_chi_max),
        n_samples=int(metts_n_samples),
        n_warmup=int(metts_n_warmup),
        compute_susceptibility=compute_susceptibility,
        use_cpp=use_cpp,
        seed=seed,
    )

    exact_ref = None
    if is_custom_lme:
        if int(getattr(sp, "lattice_hilbert_dim", 10 ** 9)) <= 1024 and hasattr(sp, "solve"):
            exact_ref = sp.solve(temps, method="exact_lehmann", include_residual_van_vleck=True)
    else:
        dim_full = (3 ** sp.resolved_n_sites()) if sp.is_spin1 else (1 << min(30, sp.P))
        if (sp.is_spin1 and sp.resolved_n_sites() <= 6) or (not sp.is_spin1 and sp.P <= 10 and dim_full <= 1024):
            exact_ref = run_ftlm_thermodynamics(
                sp, temps, method="exact_full", compute_susceptibility=compute_susceptibility
            )

    per_temp: List[Dict[str, Any]] = []
    for idx, t_k in enumerate(temps):
        row: Dict[str, Any] = {
            "temperature_K": float(t_k),
            "purification_U_meV": float(pu.internal_energy_per_site_meV[idx]),
            "metts_U_meV": float(mt.internal_energy_per_site_meV[idx]),
            "metts_U_err_meV": float(mt.internal_energy_err_meV[idx]),
            "purification_S_EE_half": float(pu.half_cut_entropies[idx]),
            "metts_S_EE_half": float(mt.mean_half_cut_entropies[idx]),
            "entropy_compression_ratio_purif_over_metts": (
                float(pu.half_cut_entropies[idx]) / max(1.0e-9, float(mt.mean_half_cut_entropies[idx]))
            ),
            "purification_chi_used": int(pu.max_bond_dims_used[idx]),
            "metts_chi_used": int(mt.max_bond_dims_used[idx]),
        }
        if compute_susceptibility:
            row["purification_chi_iso_emu_mol"] = float(pu.chi_iso_emu_per_mol[idx])
            row["metts_chi_iso_emu_mol"] = float(mt.chi_iso_emu_per_mol[idx])
            row["metts_chi_iso_err_emu_mol"] = float(mt.chi_iso_err_emu_per_mol[idx])
        if exact_ref is not None:
            row["exact_U_meV"] = float(exact_ref.internal_energy_per_site_meV[idx])
            row["purification_abs_U_err_meV"] = abs(
                float(pu.internal_energy_per_site_meV[idx] - exact_ref.internal_energy_per_site_meV[idx])
            )
            row["metts_abs_U_err_meV"] = abs(
                float(mt.internal_energy_per_site_meV[idx] - exact_ref.internal_energy_per_site_meV[idx])
            )
            if compute_susceptibility:
                row["exact_chi_iso_emu_mol"] = float(exact_ref.chi_iso_emu_per_mol[idx])
        per_temp.append(row)

    return {
        "family": fam_label,
        "num_sites": pu.num_sites,
        "purification_wall_time_s": float(pu.wall_time_s),
        "metts_wall_time_s": float(mt.wall_time_s),
        "purification": pu,
        "metts": mt,
        "exact_reference": exact_ref,
        "temperature_table": per_temp,
    }
