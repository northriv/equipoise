# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
kondo.py — 1D Kondo-Heisenberg Lattice (`KondoLatticeChain`) & 1D Periodic Anderson Model
(`PeriodicAndersonChain`): Canonical Sector Lanczos ED, Orbital-Resolved Continued-Fraction
Spectral Functions `A_c(omega), A_f(omega)`, and Bond-Selective `Z_2^F` Hybrid Fermion-Spin CAMPS.

Implements:
  1. Bond-Selective `Z_2^F` Hybrid Fermion-Spin Clifford Quotient (`(12, 4, 4)` cosets):
     For cell-interleaved hybrid ordering `(3i, 3i+1, 3i+2) = (c_{i,up}, c_{i,dn}, S_{f,i})`,
     conduction-fermion parity `(-1)^{N_c} = prod_{i=0}^{L-1} Z_{3i} Z_{3i+1}` is strictly
     preserved (`[w, (-1)^{N_c}] = 0`, zero non-local Jordan-Wigner string spreading) by:
       - FF bonds `(3i, 3i+1)`: `12` cosets of `Stab_{Cl_2}(+Z_0 Z_1) / (Stab(Z_0) x Stab(Z_1))`
         (`CL2_PARITY_EVEN_FERMION_COSETS`),
       - FS bonds `(3i+1, 3i+2)`: `4` cosets of `Stab_{Cl_2}(+Z_0 I_1) / (Stab(Z_0) x Cl_1)`
         (`CL2_FERMION_SPIN_FS_COSETS`),
       - SF bonds `(3i+2, 3i+3)`: `4` cosets of `Stab_{Cl_2}(+I_0 Z_1) / (Cl_1 x Stab(Z_1))`
         (`CL2_SPIN_FERMION_SF_COSETS`).
     Every local Kondo Bell singlet `(|up_c Down_f> - |dn_c Up_f>)/sqrt(2)` is disentangled
     to an exact `chi = 1` (`S_EE = 0`) product state by `FS` + `FF` Clifford moves.

  2. `KondoLatticeChain` (`family = "kondo_lattice_1d"`):
       H = -t sum_{<ij>, s} (c_{i,s}^dag c_{j,s} + h.c.)
           + J_K sum_{i=0}^{L-1} s_{c,i} . S_{f,i}
           + J_H sum_{<ij>} S_{f,i} . S_{f,j}
           + U_c sum_{i=0}^{L-1} n_{c,i,up} n_{c,i,dn}
           - hz sum_{i=0}^{L-1} (s_{c,i}^z + S_{f,i}^z)
     - Canonical `(N_c, 2 S_tot^z)` block-decomposed real-symmetric Lanczos ED
       (`exact_sector_ed`, `dim <= 800,000`, up to `L = 8` unit cells / `P = 24` qubits in
       `8^8 = 16,777,216` Hilbert space), supporting both integer and half-integer `S_tot^z`
       (`two_sz = int(round(2 * S_tot^z))`), exact `<S_tot^2>`, spin gap `Delta_s`, half-filling
       Kondo-insulator charge gap `Delta_c`, Doniach `<s_c . S_f>` vs `<S_{f,i} . S_{f,i+1}>`
       competition, momentum structure factors `S_ff(q), S_cc(q), S_tot(q)`, and unit-cell
       block spin fluctuations `<S_{tot, R}^2>, <S_{f, R}^2>`.
     - `run_kondo_lattice_camps`: Hybrid `(12, 4, 4)` `Z_2^F` CAMPS vs standard 2-site DMRG (`mps`).

  3. `PeriodicAndersonChain` (`family = "periodic_anderson_1d"`):
       H = -t sum_{<ij>, s} (c_{i,s}^dag c_{j,s} + h.c.)
           - t_f sum_{<ij>, s} (f_{i,s}^dag f_{j,s} + h.c.)
           - V_hyb sum_{i, s} (c_{i,s}^dag f_{i,s} + f_{i,s}^dag c_{i,s})
           + eps_f sum_{i, s} n_{f,i,s}
           + U sum_{i=0}^{L-1} n_{f,i,up} n_{f,i,dn}
           - hz sum_{i=0}^{L-1} (s_{c,i}^z + s_{f,i}^z)
     - Canonical `(N_up, N_dn)` BLAS Kronecker Lanczos ED (`dim <= 860,000`, up to `L = 6`
       unit cells / `P = 24` spin-orbitals at half-filling `dim = 853,776`) + continued-fraction
       orbital-resolved retarded Green's functions and spectral densities `A_c(omega), A_f(omega)`
       resolving the Kondo hybridization coherence gap around `omega = 0` alongside `+-U/2`
       Hubbard bands, with exact sum-rule audits and Schrieffer-Wolff (`J_K^SW = 8 V_hyb^2 / U`)
       mapping to `KondoLatticeChain`.
     - `run_periodic_anderson_camps`: 12-coset parity-even `Z_2^F` Fermionic CAMPS vs `mps`.

References:
  - J. R. Schrieffer and P. A. Wolff, Phys. Rev. 149, 491 (1966) [doi:10.1103/PhysRev.149.491].
  - S. Doniach, Physica B+C 91, 231 (1977) [doi:10.1016/0378-4363(77)90190-5].
  - M. Sigrist, H. Tsunetsugu, K. Ueda, and T. M. Rice, Phys. Rev. B 46, 13838 (1992)
    [doi:10.1103/PhysRevB.46.13838].
  - H. Tsunetsugu, M. Sigrist, and K. Ueda, Rev. Mod. Phys. 69, 809 (1997)
    [doi:10.1103/RevModPhys.69.809].
  - M. Oshikawa, Phys. Rev. Lett. 84, 3370 (2000) [arXiv:cond-mat/0002392].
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
    CliffordGate,
    PauliSumTable,
    TwoQubitCliffordCoset,
    _gate_unitary_2q,
    _mul_f2_4x4,
    _symp_mat_2q_for_gates,
)
from .fermion import _PenalizedFermionPauliAdapter, fermion_monomial_hermitian_pauli_terms, start_state_between_groups
from .jkgamma import build_pauli_table_squared, deduplicate_pauli_terms
from .lattice_graph_components import connected_groups, links_between_groups

try:
    import equipoise_cpp as _cpp  # type: ignore[import-not-found]

    HAS_CPP = True
except ImportError:
    _cpp = None
    HAS_CPP = False


MAX_KONDO_SECTOR_ED_DIM = 800_000
MAX_PAM_SECTOR_ED_DIM = 860_000


def _build_cl2_hybrid_fermion_spin_cosets() -> Tuple[
    Tuple[TwoQubitCliffordCoset, ...],
    Tuple[TwoQubitCliffordCoset, ...],
]:
    """
    Constructs the exact 4-element left-coset spaces for fermion-spin (`FS`) and
    spin-fermion (`SF`) nearest-neighbor bonds:
      - `FS` (`qubit 0 = fermion`, `qubit 1 = spin`):
        `Stab_{Cl_2}(+Z_0 I_1) / (Stab_{Cl_1}(Z_0) x Cl_1)` -> `48 / (2 * 6) = 4` cosets.
      - `SF` (`qubit 0 = spin`, `qubit 1 = fermion`):
        `Stab_{Cl_2}(+I_0 Z_1) / (Cl_1 x Stab_{Cl_1}(Z_1))` -> `48 / (6 * 2) = 4` cosets.
    Every representative `w` strictly satisfies `w^dag (Z_0 I_1) w == +Z_0 I_1` (for `FS`) or
    `w^dag (I_0 Z_1) w == +I_0 Z_1` (for `SF`), commuting identically with global fermion parity.
    """
    local_gens: List[CliffordGate] = [("H", 0, -1), ("S", 0, -1), ("H", 1, -1), ("S", 1, -1)]
    all_gens: List[CliffordGate] = local_gens + [("CX", 0, 1), ("CX", 1, 0)]

    id_key = _symp_mat_2q_for_gates([])
    seen_sp4: Dict[Tuple[int, ...], Tuple[Tuple[CliffordGate, ...], np.ndarray]] = {
        id_key: ((), np.eye(4, dtype=np.complex128))
    }
    queue: List[Tuple[int, ...]] = [id_key]
    head = 0
    while head < len(queue):
        cur_k = queue[head]
        head += 1
        cur_seq, cur_u = seen_sp4[cur_k]
        for g in all_gens:
            nxt_seq = cur_seq + (g,)
            nxt_k = _symp_mat_2q_for_gates(nxt_seq)
            if nxt_k not in seen_sp4:
                nxt_u = cur_u @ _gate_unitary_2q(*g)
                seen_sp4[nxt_k] = (nxt_seq, nxt_u)
                queue.append(nxt_k)

    def _extract_cosets(fermion_qubit: int) -> Tuple[TwoQubitCliffordCoset, ...]:
        z_row_idx = 2 if fermion_qubit == 0 else 3
        v_target = np.array([0, 0, 1, 0] if fermion_qubit == 0 else [0, 0, 0, 1], dtype=np.uint8)
        z_mat = (
            np.kron(np.diag([1.0, -1.0]), np.eye(2)).astype(np.complex128)
            if fermion_qubit == 0
            else np.kron(np.eye(2), np.diag([1.0, -1.0])).astype(np.complex128)
        )
        flip_gate: CliffordGate = ("X", fermion_qubit, -1)
        flip_u = (
            np.kron(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128), np.eye(2, dtype=np.complex128))
            if fermion_qubit == 0
            else np.kron(np.eye(2, dtype=np.complex128), np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128))
        )

        stab_keys: List[Tuple[int, ...]] = []
        local_sub: set[Tuple[int, ...]] = set()
        for k in queue:
            m = np.array(k, dtype=np.uint8).reshape(4, 4)
            if np.array_equal(m[z_row_idx], v_target):
                stab_keys.append(k)
                is_local = (
                    m[0, 1] == 0
                    and m[0, 3] == 0
                    and m[2, 1] == 0
                    and m[2, 3] == 0
                    and m[1, 0] == 0
                    and m[1, 2] == 0
                    and m[3, 0] == 0
                    and m[3, 2] == 0
                )
                if is_local:
                    local_sub.add(k)
        if len(stab_keys) != 48 or len(local_sub) != 12:
            raise RuntimeError(
                f"Expected (48, 12) hybrid stabilizer/local elements for q_f={fermion_qubit}, got ({len(stab_keys)}, {len(local_sub)})"
            )

        out: List[TwoQubitCliffordCoset] = []
        visited: set[Tuple[int, ...]] = set()
        for k in stab_keys:
            canon = min(_mul_f2_4x4(k, loc_k) for loc_k in local_sub)
            if canon in visited:
                continue
            visited.add(canon)
            seq, u_mat = seen_sp4[k]
            if float(np.real(np.trace((u_mat.conj().T @ z_mat @ u_mat) @ z_mat))) < 0.0:
                seq = seq + (flip_gate,)
                u_mat = u_mat @ flip_u
            if float(np.linalg.norm(u_mat.conj().T @ z_mat @ u_mat - z_mat)) > 1e-12:
                raise RuntimeError("Hybrid Clifford coset failed strict +Z_fermion preservation")
            out.append(TwoQubitCliffordCoset(gates=seq, unitary=u_mat, unitary_dag=u_mat.conj().T.copy()))
        if len(out) != 4:
            raise RuntimeError(f"Expected 4 hybrid cosets for q_f={fermion_qubit}, got {len(out)}")
        return tuple(out)

    return _extract_cosets(0), _extract_cosets(1)


CL2_FERMION_SPIN_FS_COSETS, CL2_SPIN_FERMION_SF_COSETS = _build_cl2_hybrid_fermion_spin_cosets()


def build_kondo_hybrid_bond_cosets(n_cells: int) -> Tuple[Tuple[TwoQubitCliffordCoset, ...], ...]:
    """
    Returns the `(3*L - 1)` bond-selective `Z_2^F`-preserving Clifford coset schedule for
    `KondoLatticeChain` with cell-interleaved qubits `(3i, 3i+1, 3i+2) = (c_{i,up}, c_{i,dn}, f_i)`:
      - `k % 3 == 0` (`(c_{i,up}, c_{i,dn})`): 12 parity-even fermionic cosets (`FF`),
      - `k % 3 == 1` (`(c_{i,dn}, f_i)`): 4 fermion-spin cosets (`FS`),
      - `k % 3 == 2` (`(f_i, c_{i+1,up})`): 4 spin-fermion cosets (`SF`).
    """
    L = int(n_cells)
    p = 3 * L
    out: List[Tuple[TwoQubitCliffordCoset, ...]] = []
    for k in range(max(0, p - 1)):
        rem = k % 3
        if rem == 0:
            out.append(CL2_PARITY_EVEN_FERMION_COSETS)
        elif rem == 1:
            out.append(CL2_FERMION_SPIN_FS_COSETS)
        else:
            out.append(CL2_SPIN_FERMION_SF_COSETS)
    return tuple(out)


def _comb_states(n_bits: int, k_ones: int) -> Tuple[np.ndarray, Dict[int, int]]:
    if n_bits > 62:
        raise ValueError(f"n_bits={n_bits} exceeds 62-bit occupation bitmask limit.")
    if k_ones < 0 or k_ones > n_bits:
        return np.zeros(0, dtype=np.int64), {}
    if k_ones == 0:
        return np.array([0], dtype=np.int64), {0: 0}
    states = [sum(1 << b for b in comb) for comb in combinations(range(n_bits), k_ones)]
    states.sort()
    arr = np.asarray(states, dtype=np.int64)
    idx_map = {int(s): idx for idx, s in enumerate(states)}
    return arr, idx_map


def _build_fermion_hop_csr(
    n_sites: int,
    states: np.ndarray,
    idx_map: Mapping[int, int],
    bonds: Sequence[Tuple[int, int, float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds a symmetric CSR hopping matrix `T` (`-amp * (c_i^dag c_j + c_j^dag c_i)`) on `states`."""
    dim = len(states)
    indptr = np.zeros(dim + 1, dtype=np.int32)
    cols_list: List[int] = []
    vals_list: List[float] = []
    _ = n_sites
    for r in range(dim):
        m = int(states[r])
        row_entries: Dict[int, float] = {}
        for i, j, amp in bonds:
            if abs(amp) <= 1e-15 or i == j:
                continue
            bi = (m >> i) & 1
            bj = (m >> j) & 1
            if bi == bj:
                continue
            lo, hi = (i, j) if i < j else (j, i)
            between_mask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
            par = (m & between_mask).bit_count() & 1
            sgn = -1.0 if par else 1.0
            m_new = m ^ (1 << i) ^ (1 << j)
            c_idx = idx_map[m_new]
            row_entries[c_idx] = row_entries.get(c_idx, 0.0) - float(amp) * sgn
        for c_idx in sorted(row_entries.keys()):
            v = row_entries[c_idx]
            if abs(v) > 1e-15:
                cols_list.append(c_idx)
                vals_list.append(v)
        indptr[r + 1] = len(cols_list)
    return (
        indptr,
        np.asarray(cols_list, dtype=np.int32),
        np.asarray(vals_list, dtype=np.float64),
    )


def _build_spin_flip_csr(
    states: np.ndarray,
    idx_map: Mapping[int, int],
    bonds: Sequence[Tuple[int, int, float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds the off-diagonal Heisenberg exchange matrix `(J_H / 2)(S_i^+ S_j^- + S_i^- S_j^+)` on `states`."""
    dim = len(states)
    indptr = np.zeros(dim + 1, dtype=np.int32)
    cols_list: List[int] = []
    vals_list: List[float] = []
    for r in range(dim):
        m = int(states[r])
        row_entries: Dict[int, float] = {}
        for i, j, j_val in bonds:
            if abs(j_val) <= 1e-15 or i == j:
                continue
            bi = (m >> i) & 1
            bj = (m >> j) & 1
            if bi == bj:
                continue
            m_new = m ^ (1 << i) ^ (1 << j)
            c_idx = idx_map[m_new]
            row_entries[c_idx] = row_entries.get(c_idx, 0.0) + 0.5 * float(j_val)
        for c_idx in sorted(row_entries.keys()):
            v = row_entries[c_idx]
            if abs(v) > 1e-15:
                cols_list.append(c_idx)
                vals_list.append(v)
        indptr[r + 1] = len(cols_list)
    return (
        indptr,
        np.asarray(cols_list, dtype=np.int32),
        np.asarray(vals_list, dtype=np.float64),
    )


def _csr_left_matmul_add(
    indptr: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    x_2d: np.ndarray,
    out_2d: np.ndarray,
) -> None:
    """Accumulates `out_2d += A_csr @ x_2d` in-place for `x_2d` of shape `(dim, K)`."""
    if len(vals) == 0:
        return
    dim = len(indptr) - 1
    for r in range(dim):
        p0, p1 = int(indptr[r]), int(indptr[r + 1])
        if p0 == p1:
            continue
        if p1 - p0 == 1:
            out_2d[r] += vals[p0] * x_2d[cols[p0]]
        else:
            out_2d[r] += vals[p0:p1] @ x_2d[cols[p0:p1]]


def _reorth_real_lanczos_lowest(
    matvec_fn,
    dim: int,
    *,
    num_eigs: int = 2,
    max_iter: int = 160,
    tol: float = 1e-11,
    seed: int = 42,
    return_diagnostics: bool = False,
) -> Tuple[Any, ...]:
    """
    Real-symmetric thick-restart full-reorthogonalized Lanczos eigensolver returning
    `(evals, evecs, iters)` (or `(evals, evecs, iters, var0, converged)` when `return_diagnostics=True`).
    Switches to exact dense `np.linalg.eigh` automatically when `dim <= 512`.
    """
    k_req = min(max(1, int(num_eigs)), dim)
    if dim == 0:
        raise ValueError("Sector dimension is 0")
    if dim <= 512:
        eye = np.eye(dim, dtype=np.float64)
        h_mat = np.column_stack([matvec_fn(eye[:, c]) for c in range(dim)])
        h_mat = 0.5 * (h_mat + h_mat.T)
        ev, ec = np.linalg.eigh(h_mat)
        if return_diagnostics:
            return ev[:k_req].copy(), ec[:, :k_req].T.copy(), dim, 0.0, True
        return ev[:k_req].copy(), ec[:, :k_req].T.copy(), dim

    rng = np.random.default_rng(seed)
    max_matvecs = max(2000, int(max_iter) * 12)
    m_chunk = min(max(60, min(int(max_iter), 120), k_req + 12), dim)
    k_keep = min(max(k_req + 8, 12), max(k_req + 1, m_chunk // 3))
    V = np.zeros((m_chunk, dim), dtype=np.float64)
    T = np.zeros((m_chunk, m_chunk), dtype=np.float64)

    v0 = rng.normal(size=dim)
    v0 /= float(np.linalg.norm(v0))
    V[0] = v0
    prev_e0 = float("inf")
    prev_e1 = float("inf")
    j_start = 0
    total_mv = 0
    converged_flag = False
    k_used = m_chunk

    while total_mv < max_matvecs:
        k_used = m_chunk
        last_bj = 0.0
        for j in range(j_start, m_chunk):
            w = matvec_fn(V[j])
            total_mv += 1
            ov1 = V[: j + 1] @ w
            w -= ov1 @ V[: j + 1]
            ov2 = V[: j + 1] @ w
            w -= ov2 @ V[: j + 1]
            ov_tot = ov1 + ov2
            T[: j + 1, j] = ov_tot
            T[j, : j + 1] = ov_tot
            bj = float(np.linalg.norm(w))
            last_bj = bj

            if bj < 1e-12:
                if j + 1 < k_req and j + 1 < m_chunk:
                    v_new = rng.normal(size=dim)
                    v_new -= (V[: j + 1] @ v_new) @ V[: j + 1]
                    v_new -= (V[: j + 1] @ v_new) @ V[: j + 1]
                    n_new = float(np.linalg.norm(v_new))
                    if n_new > 1e-12:
                        V[j + 1] = v_new / n_new
                        continue
                k_used = j + 1
                converged_flag = True
                break

            if (j >= max(16, j_start + 5, k_req + 4) and ((j - j_start) % 5 == 0)) or j == m_chunk - 1 or total_mv >= max_matvecs:
                t_sub = 0.5 * (T[: j + 1, : j + 1] + T[: j + 1, : j + 1].T)
                te, tv = np.linalg.eigh(t_sub)
                cur_e0 = float(te[0])
                cur_e1 = float(te[1]) if (k_req >= 2 and len(te) >= 2) else cur_e0
                res0 = bj * abs(float(tv[j, 0]))
                res1 = bj * abs(float(tv[j, 1])) if (k_req >= 2 and len(te) >= 2) else 0.0
                if (
                    max(res0, res1) < tol
                    and abs(cur_e0 - prev_e0) < max(tol, 1e-11)
                    and abs(cur_e1 - prev_e1) < max(tol, 1e-11)
                ):
                    k_used = j + 1
                    converged_flag = True
                    break
                prev_e0 = cur_e0
                prev_e1 = cur_e1
                if total_mv >= max_matvecs:
                    k_used = j + 1
                    break

            if j + 1 < m_chunk:
                T[j, j + 1] = bj
                T[j + 1, j] = bj
                V[j + 1] = w / bj

        if converged_flag or total_mv >= max_matvecs or last_bj < 1e-12 or m_chunk >= dim:
            if m_chunk >= dim or last_bj < 1e-12:
                converged_flag = True
            break

        t_sub = 0.5 * (T[:m_chunk, :m_chunk] + T[:m_chunk, :m_chunk].T)
        te, tv = np.linalg.eigh(t_sub)
        kk = min(k_keep, m_chunk - 2)
        V_keep = tv[:, :kk].T @ V[:m_chunk]
        for r in range(kk):
            for p in range(r):
                V_keep[r] -= float(np.dot(V_keep[p], V_keep[r])) * V_keep[p]
            V_keep[r] /= float(np.linalg.norm(V_keep[r]))
        V[:kk] = V_keep
        v_next = w / last_bj
        v_next -= (V[:kk] @ v_next) @ V[:kk]
        n_vn = float(np.linalg.norm(v_next))
        if n_vn < 1e-12:
            k_used = kk
            converged_flag = True
            break
        V[kk] = v_next / n_vn
        T.fill(0.0)
        for r in range(kk):
            T[r, r] = float(te[r])
        j_start = kk

    t_sub = 0.5 * (T[:k_used, :k_used] + T[:k_used, :k_used].T)
    te, tv = np.linalg.eigh(t_sub)
    k_out = min(k_req, k_used)
    evecs = (tv[:, :k_out].T @ V[:k_used]).copy()
    for r in range(k_out):
        nrm = float(np.linalg.norm(evecs[r]))
        if nrm > 0.0:
            evecs[r] /= nrm
    evals_out = te[:k_out].copy()
    h_psi0 = matvec_fn(evecs[0])
    e0_exact = float(np.dot(evecs[0], h_psi0))
    evals_out[0] = e0_exact
    r0 = h_psi0 - e0_exact * evecs[0]
    var0 = max(0.0, float(np.dot(r0, r0)))
    conv_final = bool(converged_flag and var0 <= max(1e-10, 1e-8 * max(1.0, e0_exact * e0_exact)))
    if return_diagnostics:
        return evals_out, evecs, total_mv, var0, conv_final
    return evals_out, evecs, total_mv


def _lanczos_poles_real(
    matvec_fn,
    phi: np.ndarray,
    e0: float,
    *,
    is_addition: bool,
    n_lanczos: int = 80,
    tol: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes Lehmann poles `(poles_omega, weights)` from a normalized/unnormalized excitation seed
    `phi` (`c^dag |psi_0>` when `is_addition=True`, `c |psi_0>` when `is_addition=False`).
    """
    norm2 = float(np.dot(phi, phi))
    if norm2 <= 1e-15 or len(phi) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    dim = len(phi)
    m_steps = min(max(1, int(n_lanczos)), dim)
    V = np.zeros((m_steps, dim), dtype=np.float64)
    alphas = np.zeros(m_steps, dtype=np.float64)
    betas = np.zeros(m_steps, dtype=np.float64)
    V[0] = phi / math.sqrt(norm2)
    k_used = m_steps

    for j in range(m_steps):
        w = matvec_fn(V[j])
        if j > 0:
            w -= betas[j - 1] * V[j - 1]
        aj = float(np.dot(V[j], w))
        alphas[j] = aj
        w -= aj * V[j]
        if j > 0:
            ov = V[: j + 1] @ w
            w -= ov @ V[: j + 1]
            ov2 = V[: j + 1] @ w
            w -= ov2 @ V[: j + 1]
        bj = float(np.linalg.norm(w))
        if bj < max(tol, 1e-12) or j == m_steps - 1:
            k_used = j + 1
            break
        betas[j] = bj
        V[j + 1] = w / bj

    t_mat = np.diag(alphas[:k_used])
    if k_used > 1:
        ib = np.arange(k_used - 1)
        t_mat[ib, ib + 1] = betas[: k_used - 1]
        t_mat[ib + 1, ib] = betas[: k_used - 1]
    te, tv = np.linalg.eigh(t_mat)
    weights = norm2 * (tv[0, :] ** 2)
    poles = (te - float(e0)) if is_addition else (float(e0) - te)
    return poles.astype(np.float64), weights.astype(np.float64)


class KondoLatticeChain:
    r"""
    1D Kondo-Heisenberg Lattice Model (`family = "kondo_lattice_1d"`) on `L = n_sites` unit cells
    (`P = 3 * L` spin-1/2 qubits: `2 * L` conduction spin-orbitals + `L` localized `S = 1/2` moments):

      `H = -t sum_{<ij>, s} (c_{i,s}^dag c_{j,s} + h.c.)`
          `+ J_K sum_{i=0}^{L-1} s_{c,i} . S_{f,i}`
          `+ J_H sum_{<ij>} S_{f,i} . S_{f,j}`
          `+ U_c sum_{i=0}^{L-1} n_{c,i,up} n_{c,i,dn}`
          `- hz sum_{i=0}^{L-1} (s_{c,i}^z + S_{f,i}^z)`

    Each localized `f`-spin satisfies `S_{f,i}^2 == 3/4` identically (no local charge fluctuation).
    Total spin projection `S_tot^z` can be integer or half-integer (`2 S_tot^z == L + N_c (mod 2)`),
    stored internally as `two_sz = int(round(2 * S_tot^z))`.
    """

    MAX_SECTOR_ED_DIM = MAX_KONDO_SECTOR_ED_DIM

    def __init__(
        self,
        n_sites: int = 4,
        *,
        bc: str = "open",
        t: float = 1.0,
        J_K: float = 2.0,
        J_H: float = 0.0,
        U_c: float = 0.0,
        hz: float = 0.0,
        n_elec: int | None = None,
        two_sz: int | None = None,
        sz_target: float | None = None,
    ):
        self.n_sites = int(n_sites)
        if self.n_sites < 2:
            raise ValueError(f"KondoLatticeChain requires n_sites >= 2 (got {self.n_sites})")
        bc_norm = str(bc).strip().lower()
        if bc_norm in ("periodic", "pbc", "ring", "torus"):
            self.bc = "periodic"
        elif bc_norm in ("open", "obc"):
            self.bc = "open"
        else:
            raise ValueError(f"bc must be 'open' or 'periodic' (got {bc!r})")

        self.t = float(t)
        self.J_K = float(J_K)
        self.J_H = float(J_H)
        self.U_c = float(U_c)
        self.hz = float(hz)

        self.n_elec = self.n_sites if n_elec is None else int(n_elec)
        if self.n_elec < 0 or self.n_elec > 2 * self.n_sites:
            raise ValueError(f"n_elec must satisfy 0 <= n_elec <= {2 * self.n_sites} (got {self.n_elec})")

        parity_req = (self.n_sites + self.n_elec) & 1
        if two_sz is not None:
            tsz = int(two_sz)
        elif sz_target is not None:
            tsz_cand = int(round(2.0 * float(sz_target)))
            # When default sz_target=0 is inherited from SpinModelSpec on an odd-(L + N_c) doped sector,
            # automatically promote 0 -> +1 (S_tot^z = +1/2) only if sz_target == 0 and parity is odd;
            # reject genuinely incompatible non-zero targets.
            if (tsz_cand & 1) != parity_req:
                if abs(float(sz_target)) < 1e-12 and parity_req == 1:
                    tsz = 1
                else:
                    raise ValueError(
                        f"Incompatible spin projection 2*S_tot^z = {tsz_cand} for L={self.n_sites}, N_c={self.n_elec} "
                        f"(requires 2*S_tot^z == {parity_req} mod 2)"
                    )
            else:
                tsz = tsz_cand
        else:
            tsz = 1 if parity_req == 1 else 0

        max_two_sz = self.n_sites + min(self.n_elec, 2 * self.n_sites - self.n_elec)
        if (tsz & 1) != parity_req or abs(tsz) > max_two_sz:
            raise ValueError(
                f"Invalid two_sz={tsz} for L={self.n_sites}, N_c={self.n_elec} "
                f"(requires parity {parity_req} and |two_sz| <= {max_two_sz})"
            )
        self.two_sz = int(tsz)
        self.sz_target = 0.5 * float(self.two_sz)
        self.P = 3 * self.n_sites

    def bonds(self) -> List[Tuple[int, int]]:
        L = self.n_sites
        out = [(i, i + 1) for i in range(L - 1)]
        if self.bc == "periodic" and L > 2:
            out.append((L - 1, 0))
        return out

    def charge_components(self) -> List[List[int]]:
        """Groups of sites connected by hopping; the number of conduction electrons of each group is conserved."""
        return connected_groups(self.n_sites, self.bonds() if abs(self.t) > 1e-15 else [])

    def sector_blocks_spec(self, n_elec: int | None = None, two_sz: int | None = None) -> List[Tuple[int, int, int, int]]:
        """
        Returns `[(n_u, n_d, n_f_up, block_dim), ...]` partitioning `(N_c, two_sz)`:
          `n_u + n_d = N_c` and `(n_u - n_d) + (2 * n_f_up - L) = two_sz`
          `=> n_f_up = (L + N_c + two_sz) // 2 - n_u`.
        """
        L = self.n_sites
        nc = self.n_elec if n_elec is None else int(n_elec)
        tsz = self.two_sz if two_sz is None else int(two_sz)
        if nc < 0 or nc > 2 * L:
            return []
        num = L + nc + tsz
        if (num & 1) != 0:
            return []
        half_sum = num // 2
        blocks: List[Tuple[int, int, int, int]] = []
        for n_u in range(max(0, nc - L), min(L, nc) + 1):
            n_d = nc - n_u
            n_f = half_sum - n_u
            if 0 <= n_f <= L:
                bdim = math.comb(L, n_u) * math.comb(L, n_d) * math.comb(L, n_f)
                if bdim > 0:
                    blocks.append((n_u, n_d, n_f, bdim))
        return blocks

    @property
    def sector_dimension(self) -> int:
        return sum(b[3] for b in self.sector_blocks_spec())

    def build_pauli_hamiltonian(
        self,
        *,
        penalty_weight: float = 0.0,
    ) -> Tuple[PauliSumTable, float]:
        """
        Constructs `(pauli_table, const_shift)` on `P = 3 * L` qubits `(c_{i,up}, c_{i,dn}, f_i)`
        such that `H = const_shift * I + pauli_table`.
        When `penalty_weight > 0`, adds `Lambda_N (N_c - n_elec)^2 + Lambda_S (S_tot^z - sz_target)^2`
        (which vanishes identically on the target `(N_c, S_tot^z)` sector) so unconstrained
        variational solvers (`CAMPS`, `MPS`) converge directly inside the target sector.
        """
        L = self.n_sites
        p = 3 * L
        c0 = 0.0
        raw_terms: List[Tuple[float, List[Tuple[int, str]]]] = []

        def _remap_fermion_mode(m: int) -> int:
            return 3 * (m // 2) + (m % 2)

        def _add_fermion_monomial(ops_2l: Sequence[Tuple[int, bool]], coeff: float) -> None:
            nonlocal c0
            if abs(coeff) <= 1e-15:
                return
            sh, t_list = fermion_monomial_hermitian_pauli_terms(2 * L, ops_2l, coeff=coeff)
            c0 += sh
            for w, paulis in t_list:
                raw_terms.append((w, [(_remap_fermion_mode(q), ax) for q, ax in paulis]))

        # 1. Conduction hopping -t sum_{<ij>, s} (c_{i,s}^dag c_{j,s} + h.c.)
        for i, j in self.bonds():
            for s in (0, 1):
                # fermion_monomial_hermitian_pauli_terms returns coeff * 0.5 * (O + O^dag), so pass -2*t
                _add_fermion_monomial([(2 * i + s, True), (2 * j + s, False)], -2.0 * self.t)

        # 2. On-site conduction Hubbard U_c n_{i,up} n_{i,dn}
        if abs(self.U_c) > 1e-15:
            for i in range(L):
                _add_fermion_monomial(
                    [(2 * i, True), (2 * i, False), (2 * i + 1, True), (2 * i + 1, False)],
                    self.U_c,
                )

        # 3. Local Kondo exchange J_K s_{c,i} . S_{f,i}
        #    s_{c,i}^x = (X_{3i} X_{3i+1} + Y_{3i} Y_{3i+1}) / 4
        #    s_{c,i}^y = (X_{3i} Y_{3i+1} - Y_{3i} X_{3i+1}) / 4
        #    s_{c,i}^z = (-Z_{3i} + Z_{3i+1}) / 4,   S_{f,i}^alpha = sigma_{3i+2}^alpha / 2
        if abs(self.J_K) > 1e-15:
            jk8 = 0.125 * self.J_K
            for i in range(L):
                qu, qd, qf = 3 * i, 3 * i + 1, 3 * i + 2
                raw_terms.append((jk8, [(qu, "x"), (qd, "x"), (qf, "x")]))
                raw_terms.append((jk8, [(qu, "y"), (qd, "y"), (qf, "x")]))
                raw_terms.append((jk8, [(qu, "x"), (qd, "y"), (qf, "y")]))
                raw_terms.append((-jk8, [(qu, "y"), (qd, "x"), (qf, "y")]))
                raw_terms.append((-jk8, [(qu, "z"), (qf, "z")]))
                raw_terms.append((jk8, [(qd, "z"), (qf, "z")]))

        # 4. Inter-site f-f Heisenberg RKKY / superexchange J_H S_{f,i} . S_{f,j}
        if abs(self.J_H) > 1e-15:
            jh4 = 0.25 * self.J_H
            for i, j in self.bonds():
                qfi, qfj = 3 * i + 2, 3 * j + 2
                for ax in ("x", "y", "z"):
                    raw_terms.append((jh4, [(qfi, ax), (qfj, ax)]))

        # 5. External Zeeman field -hz sum_i (s_{c,i}^z + S_{f,i}^z)
        if abs(self.hz) > 1e-15:
            for i in range(L):
                qu, qd, qf = 3 * i, 3 * i + 1, 3 * i + 2
                # s_c^z = (-Z_u + Z_d)/4, S_f^z = +Z_f / 2
                raw_terms.append((0.25 * self.hz, [(qu, "z")]))
                raw_terms.append((-0.25 * self.hz, [(qd, "z")]))
                raw_terms.append((-0.5 * self.hz, [(qf, "z")]))

        # 6. Optional exact sector penalty Lambda * [(N_c - n_elec)^2 + (2 S_tot^z - two_sz)^2 / 4]
        lam = float(penalty_weight)
        if lam > 1e-15:
            # N_c = L - 0.5 sum_{q in F} Z_q  =>  N_c - n_elec = (L - n_elec) - 0.5 sum_{q in F} Z_q
            ferm_qs = [3 * i + s for i in range(L) for s in (0, 1)]
            dn_const = float(L - self.n_elec)
            c0 += lam * (dn_const * dn_const + 0.25 * len(ferm_qs))
            if abs(dn_const) > 1e-15:
                for q in ferm_qs:
                    raw_terms.append((-lam * dn_const, [(q, "z")]))
            for idx_a in range(len(ferm_qs)):
                for idx_b in range(idx_a + 1, len(ferm_qs)):
                    raw_terms.append((0.5 * lam, [(ferm_qs[idx_a], "z"), (ferm_qs[idx_b], "z")]))

            # 2 S_tot^z = sum_i (-0.5 Z_{3i} + 0.5 Z_{3i+1} + Z_{3i+2})
            # Add lam * (S_tot^z - sz_target)^2 = (lam / 4) * (2 S_tot^z - two_sz)^2
            sz2_terms: List[Tuple[int, float]] = []
            for i in range(L):
                sz2_terms.append((3 * i, -0.5))
                sz2_terms.append((3 * i + 1, 0.5))
                sz2_terms.append((3 * i + 2, 1.0))
            ds = -float(self.two_sz)
            lam_s = 0.25 * lam
            c0 += lam_s * (ds * ds + sum(c * c for _, c in sz2_terms))
            if abs(ds) > 1e-15:
                for q, c in sz2_terms:
                    raw_terms.append((2.0 * lam_s * ds * c, [(q, "z")]))
            for a_i in range(len(sz2_terms)):
                qa, ca = sz2_terms[a_i]
                for b_i in range(a_i + 1, len(sz2_terms)):
                    qb, cb = sz2_terms[b_i]
                    raw_terms.append((2.0 * lam_s * ca * cb, [(qa, "z"), (qb, "z")]))

        tab = deduplicate_pauli_terms(p, raw_terms)
        return tab, float(c0)

    def _solve_sector_lanczos_py(
        self,
        n_elec: int,
        two_sz: int,
        *,
        num_eigs: int = 2,
        max_iter: int = 160,
        tol: float = 1e-11,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], int]:
        """Builds block-decomposed CSR + spin-flip structures for `(n_elec, two_sz)` and solves via Lanczos."""
        L = self.n_sites
        spec_blocks = self.sector_blocks_spec(n_elec, two_sz)
        tot_dim = sum(b[3] for b in spec_blocks)
        if tot_dim == 0:
            raise ValueError(f"Empty sector (N_c={n_elec}, 2*S_tot^z={two_sz}) for L={L}")
        if tot_dim > self.MAX_SECTOR_ED_DIM:
            raise ValueError(
                f"KondoLatticeChain sector dimension {tot_dim:,d} exceeds MAX_SECTOR_ED_DIM={self.MAX_SECTOR_ED_DIM:,d}"
            )

        hop_bonds = [(i, j, self.t) for i, j in self.bonds()]
        heis_bonds = [(i, j, self.J_H) for i, j in self.bonds()]

        blocks: List[Dict[str, Any]] = []
        offset = 0
        nu_to_bidx: Dict[int, int] = {}

        for b_idx, (n_u, n_d, n_f, bdim) in enumerate(spec_blocks):
            st_u, map_u = _comb_states(L, n_u)
            st_d, map_d = _comb_states(L, n_d)
            st_f, map_f = _comb_states(L, n_f)
            du, dd, df = len(st_u), len(st_d), len(st_f)

            tu_ptr, tu_col, tu_val = _build_fermion_hop_csr(L, st_u, map_u, hop_bonds)
            td_ptr, td_col, td_val = _build_fermion_hop_csr(L, st_d, map_d, hop_bonds)
            hf_ptr, hf_col, hf_val = _build_spin_flip_csr(st_f, map_f, heis_bonds)

            # Precompute bit matrices (dim_x, L) in float64 for fast diagonal & observable evaluation
            bits_u = ((st_u[:, None] >> np.arange(L)[None, :]) & 1).astype(np.float64)
            bits_d = ((st_d[:, None] >> np.arange(L)[None, :]) & 1).astype(np.float64)
            sz_f = (((st_f[:, None] >> np.arange(L)[None, :]) & 1).astype(np.float64) - 0.5)  # +-0.5

            # Diagonal energy V_diag(iu, id, if)
            # 1) Uc * sum_i u_i d_i  (du, dd)
            v_cd = np.zeros((du, dd), dtype=np.float64)
            if abs(self.U_c) > 1e-15:
                v_cd += self.U_c * (bits_u @ bits_d.T)
            # 2) J_H * sum_<ij> S_{f,i}^z S_{f,j}^z (df,)
            v_f = np.zeros(df, dtype=np.float64)
            if abs(self.J_H) > 1e-15:
                for i, j in self.bonds():
                    v_f += self.J_H * (sz_f[:, i] * sz_f[:, j])
            # 3) J_K * sum_i 0.5*(u_i - d_i) * S_{f,i}^z
            v_diag = v_cd[:, :, None] + v_f[None, None, :]
            if abs(self.J_K) > 1e-15:
                # sc_z[iu, id, i] = 0.5 * (u_i - d_i)
                sc_z = 0.5 * (bits_u[:, None, :] - bits_d[None, :, :])
                v_diag = v_diag + self.J_K * np.einsum("udi,fi->udf", sc_z, sz_f)
            if abs(self.hz) > 1e-15:
                v_diag = v_diag - 0.5 * self.hz * float(two_sz)

            nu_to_bidx[n_u] = b_idx
            blocks.append(
                {
                    "n_u": n_u,
                    "n_d": n_d,
                    "n_f": n_f,
                    "du": du,
                    "dd": dd,
                    "df": df,
                    "offset": offset,
                    "bdim": bdim,
                    "st_u": st_u,
                    "st_d": st_d,
                    "st_f": st_f,
                    "map_u": map_u,
                    "map_d": map_d,
                    "map_f": map_f,
                    "bits_u": bits_u,
                    "bits_d": bits_d,
                    "sz_f": sz_f,
                    "tu": (tu_ptr, tu_col, tu_val),
                    "td": (td_ptr, td_col, td_val),
                    "hf": (hf_ptr, hf_col, hf_val),
                    "v_diag": v_diag.reshape(-1),
                }
            )
            offset += bdim

        # Precompute transverse Kondo spin-flip index tables between b(n_u) <-> b(n_u + 1)
        # Operator: (J_K / 2) sum_i (c_{i,up}^dag c_{i,dn} S_{f,i}^- + h.c.)
        # From block b_lo (n_u) -> b_hi (n_u + 1):
        #   requires bit i of st_u == 0, bit i of st_d == 1, bit i of st_f == 1 (S_f^z = +1/2 -> -1/2).
        kondo_couplings: List[Tuple[int, int, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]] = []
        if abs(self.J_K) > 1e-15 or True:
            # Always precompute single-site maps so C_cf transverse correlators work even when J_K == 0!
            for n_u, b_lo_idx in sorted(nu_to_bidx.items()):
                if (n_u + 1) not in nu_to_bidx:
                    continue
                b_hi_idx = nu_to_bidx[n_u + 1]
                b_lo = blocks[b_lo_idx]
                b_hi = blocks[b_hi_idx]
                nu_sign = -1.0 if (n_u & 1) else 1.0
                site_maps = []
                for i in range(L):
                    bit = 1 << i
                    low_mask = bit - 1
                    # Up transition: bit i 0 -> 1
                    u_src = np.flatnonzero((b_lo["st_u"] & bit) == 0).astype(np.int32)
                    u_dst = np.array([b_hi["map_u"][int(b_lo["st_u"][r]) ^ bit] for r in u_src], dtype=np.int32)
                    u_sgn = np.array(
                        [-1.0 if ((int(b_lo["st_u"][r]) & low_mask).bit_count() & 1) else 1.0 for r in u_src],
                        dtype=np.float64,
                    ) * nu_sign
                    # Down transition: bit i 1 -> 0
                    d_src = np.flatnonzero((b_lo["st_d"] & bit) != 0).astype(np.int32)
                    d_dst = np.array([b_hi["map_d"][int(b_lo["st_d"][r]) ^ bit] for r in d_src], dtype=np.int32)
                    d_sgn = np.array(
                        [-1.0 if ((int(b_lo["st_d"][r]) & low_mask).bit_count() & 1) else 1.0 for r in d_src],
                        dtype=np.float64,
                    )
                    # f-spin transition at site j (for Hamiltonian j == i; store per-site f_src/f_dst on blocks too!)
                    f_src = np.flatnonzero((b_lo["st_f"] & bit) != 0).astype(np.int32)
                    f_dst = np.array([b_hi["map_f"][int(b_lo["st_f"][r]) ^ bit] for r in f_src], dtype=np.int32)
                    site_maps.append((u_src, u_dst, u_sgn, d_src, d_dst, d_sgn, f_src, f_dst))
                kondo_couplings.append((b_lo_idx, b_hi_idx, site_maps))

        jk_half = 0.5 * self.J_K

        def matvec(vec: np.ndarray) -> np.ndarray:
            out = np.empty_like(vec)
            for b in blocks:
                sl = slice(b["offset"], b["offset"] + b["bdim"])
                du, dd, df = b["du"], b["dd"], b["df"]
                v_sub = vec[sl]
                w_sub = b["v_diag"] * v_sub
                w3 = w_sub.reshape(du, dd, df)
                v3 = v_sub.reshape(du, dd, df)

                # Up hopping along axis 0: (du, dd*df)
                _csr_left_matmul_add(*b["tu"], v3.reshape(du, dd * df), w3.reshape(du, dd * df))

                # Down hopping along axis 1: transpose (dd, du, df) -> (dd, du*df)
                if len(b["td"][2]) > 0:
                    v_d = np.transpose(v3, (1, 0, 2)).reshape(dd, du * df)
                    w_d = np.zeros_like(v_d)
                    _csr_left_matmul_add(*b["td"], v_d, w_d)
                    w3 += np.transpose(w_d.reshape(dd, du, df), (1, 0, 2))

                # f-f Heisenberg flip along axis 2: transpose (df, du*dd)
                if len(b["hf"][2]) > 0:
                    v_f2 = v3.reshape(du * dd, df).T.copy()
                    w_f2 = np.zeros_like(v_f2)
                    _csr_left_matmul_add(*b["hf"], v_f2, w_f2)
                    w3 += w_f2.T.reshape(du, dd, df)

                out[sl] = w3.reshape(-1)

            if abs(jk_half) > 1e-15:
                for b_lo_idx, b_hi_idx, site_maps in kondo_couplings:
                    b_lo = blocks[b_lo_idx]
                    b_hi = blocks[b_hi_idx]
                    v_lo = vec[b_lo["offset"] : b_lo["offset"] + b_lo["bdim"]].reshape(
                        b_lo["du"], b_lo["dd"], b_lo["df"]
                    )
                    v_hi = vec[b_hi["offset"] : b_hi["offset"] + b_hi["bdim"]].reshape(
                        b_hi["du"], b_hi["dd"], b_hi["df"]
                    )
                    w_lo = out[b_lo["offset"] : b_lo["offset"] + b_lo["bdim"]].reshape(
                        b_lo["du"], b_lo["dd"], b_lo["df"]
                    )
                    w_hi = out[b_hi["offset"] : b_hi["offset"] + b_hi["bdim"]].reshape(
                        b_hi["du"], b_hi["dd"], b_hi["df"]
                    )
                    for u_src, u_dst, u_sgn, d_src, d_dst, d_sgn, f_src, f_dst in site_maps:
                        if len(u_src) == 0 or len(d_src) == 0 or len(f_src) == 0:
                            continue
                        sgn_ud = (jk_half * u_sgn[:, None]) * d_sgn[None, :]
                        sub_lo = v_lo[np.ix_(u_src, d_src, f_src)]
                        w_hi[np.ix_(u_dst, d_dst, f_dst)] += sgn_ud[:, :, None] * sub_lo
                        sub_hi = v_hi[np.ix_(u_dst, d_dst, f_dst)]
                        w_lo[np.ix_(u_src, d_src, f_src)] += sgn_ud[:, :, None] * sub_hi

            return out

        evals, evecs, iters, var0, conv0 = _reorth_real_lanczos_lowest(
            matvec,
            tot_dim,
            num_eigs=num_eigs,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
            return_diagnostics=True,
        )
        for b in blocks:
            b["_kondo_couplings"] = kondo_couplings
        return evals, evecs, blocks, iters, var0, conv0

    def exact_sector_ed(
        self,
        *,
        compute_gap: bool = True,
        compute_charge_gap: bool = True,
        max_iter: int = 160,
        tol: float = 1e-11,
        seed: int = 42,
        use_cpp: bool = True,
    ) -> Dict[str, Any]:
        """
        Solves the canonical `(n_elec, two_sz)` sector of `KondoLatticeChain` via exact
        block-decomposed Lanczos ED (`dim <= 800,000`), evaluating:
          - Ground energy `energy`, `energy_per_cell`, `intra_sector_gap`,
          - Inter-sector `spin_gap` (`E_0(N_c, two_sz + 2) - E_0(N_c, two_sz)` when `hz == 0`)
            and half-filling `charge_gap` `E_0(L+1, +1/2) + E_0(L-1, +1/2) - 2 E_0(L, 0)`,
          - Full `L x L` spin-correlation matrices `C_ff`, `C_cc`, `C_cf`, exact total spin
            `<S_tot^2>` (`effective_total_spin_S`), local Kondo singlet `<s_c . S_f>`,
            nearest-neighbor RKKY `<S_{f,i} . S_{f,i+1}>`, momentum structure factors
            `S_ff(q), S_cc(q), S_tot(q)`, conduction `n_c(k)`, unit-cell block spin fluctuations
            `<S_{tot, R}^2>, <S_{f, R}^2>`, and exact half-chain bipartite entanglement entropy.
        """
        t0 = time.perf_counter()
        L = self.n_sites
        sec_dim = self.sector_dimension
        if sec_dim > self.MAX_SECTOR_ED_DIM:
            raise ValueError(
                f"KondoLatticeChain sector dimension {sec_dim:,d} exceeds MAX_SECTOR_ED_DIM={self.MAX_SECTOR_ED_DIM:,d}"
            )

        if use_cpp and HAS_CPP and hasattr(_cpp, "KondoLatticeCpp"):
            cpp_mod = _cpp.KondoLatticeCpp(
                L,
                self.bc == "periodic",
                self.t,
                self.J_K,
                self.J_H,
                self.U_c,
                self.hz,
                self.n_elec,
                self.two_sz,
            )
            res_cpp = {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in dict(
                    cpp_mod.exact_sector_ed(
                        bool(compute_gap),
                        bool(compute_charge_gap),
                        int(max_iter),
                        float(tol),
                        int(seed),
                    )
                ).items()
            }
            res_cpp["backend"] = "cpp20_eigen_lanczos"
            res_cpp["elapsed_s"] = time.perf_counter() - t0
            return self._augment_postprocessed_observables(res_cpp)

        evals, evecs, blocks, iters, var_h, conv_ed = self._solve_sector_lanczos_py(
            self.n_elec,
            self.two_sz,
            num_eigs=2 if compute_gap else 1,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
        )
        e0 = float(evals[0])
        e1_intra = float(evals[1]) if len(evals) >= 2 else None
        intra_gap = (e1_intra - e0) if e1_intra is not None else None
        psi0 = evecs[0]

        # Inter-sector spin gap: compare against two_sz + 2 (when valid and hz == 0)
        spin_gap: float | None = None
        max_tsz = L + min(self.n_elec, 2 * L - self.n_elec)
        if compute_gap and abs(self.hz) < 1e-14 and abs(self.two_sz) + 2 <= max_tsz:
            tsz_next = abs(self.two_sz) + 2
            if self.sector_blocks_spec(self.n_elec, tsz_next):
                ev_sp, _, _, _, _, _ = self._solve_sector_lanczos_py(
                    self.n_elec,
                    tsz_next,
                    num_eigs=1,
                    max_iter=max_iter,
                    tol=tol,
                    seed=seed + 17,
                )
                spin_gap = float(ev_sp[0]) - e0

        # Quasi-particle / Kondo-insulator charge gap E_0(N+1) + E_0(N-1) - 2 E_0(N) using minimal-|S_z| ground energies
        charge_gap: float | None = None
        if compute_charge_gap and 1 <= self.n_elec <= 2 * L - 1 and abs(self.hz) < 1e-14:
            tsz_pm = 0 if ((L + self.n_elec + 1) % 2 == 0) else 1
            tsz_0 = 0 if ((L + self.n_elec) % 2 == 0) else 1
            dim_p = sum(b[3] for b in self.sector_blocks_spec(self.n_elec + 1, tsz_pm))
            dim_m = sum(b[3] for b in self.sector_blocks_spec(self.n_elec - 1, tsz_pm))
            dim_0 = sum(b[3] for b in self.sector_blocks_spec(self.n_elec, tsz_0))
            if 0 < dim_p <= self.MAX_SECTOR_ED_DIM and 0 < dim_m <= self.MAX_SECTOR_ED_DIM and 0 < dim_0 <= self.MAX_SECTOR_ED_DIM:
                if abs(self.two_sz) == tsz_0:
                    e0_min_sz = e0
                else:
                    ev_0, _, _, _, _, _ = self._solve_sector_lanczos_py(
                        self.n_elec, tsz_0, num_eigs=1, max_iter=max_iter, tol=tol, seed=seed + 23
                    )
                    e0_min_sz = float(ev_0[0])
                ev_p, _, _, _, _, _ = self._solve_sector_lanczos_py(
                    self.n_elec + 1, tsz_pm, num_eigs=1, max_iter=max_iter, tol=tol, seed=seed + 31
                )
                ev_m, _, _, _, _, _ = self._solve_sector_lanczos_py(
                    self.n_elec - 1, tsz_pm, num_eigs=1, max_iter=max_iter, tol=tol, seed=seed + 47
                )
                charge_gap = float(ev_p[0]) + float(ev_m[0]) - 2.0 * e0_min_sz

        # Evaluate full L x L correlation matrices C_ff, C_cc, C_cf, local densities, n_c(k), and S_EE
        n_c_profile = np.zeros(L, dtype=np.float64)
        double_occ_c = np.zeros(L, dtype=np.float64)
        sz_c_profile = np.zeros(L, dtype=np.float64)
        sz_f_profile = np.zeros(L, dtype=np.float64)

        c_ff = np.zeros((L, L), dtype=np.float64)
        c_cc = np.zeros((L, L), dtype=np.float64)
        c_cf = np.zeros((L, L), dtype=np.float64)
        one_rdm_c = np.zeros((L, L), dtype=np.float64)  # sum_s <c_{i,s}^dag c_{j,s}>

        for b in blocks:
            sl = slice(b["offset"], b["offset"] + b["bdim"])
            du, dd, df = b["du"], b["dd"], b["df"]
            p3 = psi0[sl].reshape(du, dd, df)
            p2 = p3 * p3
            w_u = np.sum(p2, axis=(1, 2))  # (du,)
            w_d = np.sum(p2, axis=(0, 2))  # (dd,)
            w_f = np.sum(p2, axis=(0, 1))  # (df,)
            w_ud = np.sum(p2, axis=2)  # (du, dd)
            w_uf = np.sum(p2, axis=1)  # (du, df)
            w_df = np.sum(p2, axis=0)  # (dd, df)

            bu, bd, szf = b["bits_u"], b["bits_d"], b["sz_f"]
            nu_vec = w_u @ bu
            nd_vec = w_d @ bd
            n_c_profile += nu_vec + nd_vec
            sz_c_profile += 0.5 * (nu_vec - nd_vec)
            sz_f_profile += w_f @ szf
            for i in range(L):
                double_occ_c[i] += float(bu[:, i] @ w_ud @ bd[:, i])
                one_rdm_c[i, i] += float(nu_vec[i] + nd_vec[i])

            # 1. C_ff = <S_{f,i} . S_{f,j}> via reduced density matrix rho_f (df x df)
            p_flat_f = p3.reshape(du * dd, df)
            rho_f = p_flat_f.T @ p_flat_f  # (df, df)
            c_ff += (szf.T * w_f[None, :]) @ szf
            for i in range(L):
                for j in range(i + 1, L):
                    # Off-diagonal 0.5 * <(S_i^+ S_j^- + S_i^- S_j^+)>
                    bit_i, bit_j = 1 << i, 1 << j
                    val_ij = 0.0
                    for rf in range(df):
                        mf = int(b["st_f"][rf])
                        bi = (mf >> i) & 1
                        bj = (mf >> j) & 1
                        if bi != bj:
                            cf = b["map_f"][mf ^ bit_i ^ bit_j]
                            val_ij += 0.5 * float(rho_f[rf, cf])
                    c_ff[i, j] += val_ij
                    c_ff[j, i] += val_ij

            # 2. C_cc diagonal z-part + local <s_{c,i}^2> + off-diagonal transverse spin & 1-RDM
            # <s_{c,i}^z s_{c,j}^z> = 0.25 * <(u_i - d_i)(u_j - d_j)>
            uu = (bu.T * w_u[None, :]) @ bu
            dd_m = (bd.T * w_d[None, :]) @ bd
            ud = bu.T @ w_ud @ bd
            c_cc += 0.25 * (uu + dd_m - ud - ud.T)

            # Conduction 1-RDM via rho_u (du x du) and rho_d (dd x dd)
            rho_u = p3.reshape(du, dd * df) @ p3.reshape(du, dd * df).T
            p_d_mat = np.transpose(p3, (1, 0, 2)).reshape(dd, du * df)
            rho_d = p_d_mat @ p_d_mat.T

            for i in range(L):
                c_cc[i, i] += 0.5 * float(nu_vec[i] + nd_vec[i] - 2.0 * (bu[:, i] @ w_ud @ bd[:, i]))
                for j in range(i + 1, L):
                    lo, hi = i, j
                    bmask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
                    bit_ij = (1 << i) ^ (1 << j)

                    # <c_{i,up}^dag c_{j,up}>
                    hop_u_rows: List[int] = []
                    hop_u_cols: List[int] = []
                    hop_u_sgns: List[float] = []
                    for ru in range(du):
                        mu = int(b["st_u"][ru])
                        if ((mu >> j) & 1) == 1 and ((mu >> i) & 1) == 0:
                            cu = b["map_u"][mu ^ bit_ij]
                            sgn = -1.0 if ((mu & bmask).bit_count() & 1) else 1.0
                            hop_u_rows.append(cu)
                            hop_u_cols.append(ru)
                            hop_u_sgns.append(sgn)
                    rdm_u_ij = sum(s * float(rho_u[r_i, c_i]) for r_i, c_i, s in zip(hop_u_rows, hop_u_cols, hop_u_sgns))

                    hop_d_rows: List[int] = []
                    hop_d_cols: List[int] = []
                    hop_d_sgns: List[float] = []
                    for rd in range(dd):
                        md = int(b["st_d"][rd])
                        if ((md >> i) & 1) == 1 and ((md >> j) & 1) == 0:
                            # c_{j,dn}^dag c_{i,dn}: annihilate i, create j
                            cd = b["map_d"][md ^ bit_ij]
                            sgn = -1.0 if ((md & bmask).bit_count() & 1) else 1.0
                            hop_d_rows.append(cd)
                            hop_d_cols.append(rd)
                            hop_d_sgns.append(sgn)
                    rdm_d_ji = sum(s * float(rho_d[r_i, c_i]) for r_i, c_i, s in zip(hop_d_rows, hop_d_cols, hop_d_sgns))
                    one_rdm_c[i, j] += rdm_u_ij + rdm_d_ji
                    one_rdm_c[j, i] += rdm_u_ij + rdm_d_ji

                    # Transverse <0.5 * (s_{c,i}^+ s_{c,j}^- + s_{c,i}^- s_{c,j}^+)>
                    # Since s_{c,i}^+ s_{c,j}^- = -(c_{i,up}^dag c_{j,up})(c_{j,dn}^dag c_{i,dn}) for i != j:
                    if hop_u_rows and hop_d_rows:
                        hr_u = np.asarray(hop_u_rows, dtype=np.int32)
                        hc_u = np.asarray(hop_u_cols, dtype=np.int32)
                        hs_u = np.asarray(hop_u_sgns, dtype=np.float64)
                        hr_d = np.asarray(hop_d_rows, dtype=np.int32)
                        hc_d = np.asarray(hop_d_cols, dtype=np.int32)
                        hs_d = np.asarray(hop_d_sgns, dtype=np.float64)
                        bra_sub = p3[np.ix_(hr_u, hr_d, np.arange(df))]
                        ket_sub = p3[np.ix_(hc_u, hc_d, np.arange(df))]
                        val_cc = -float(np.sum((hs_u[:, None, None] * hs_d[None, :, None]) * bra_sub * ket_sub))
                        c_cc[i, j] += val_cc
                        c_cc[j, i] += val_cc

            # 3. C_cf diagonal z-part <s_{c,i}^z S_{f,j}^z>
            c_cf += 0.5 * (bu.T @ w_uf @ szf - bd.T @ w_df @ szf)

        # 3b. C_cf transverse part 0.5 * <(s_{c,i}^+ S_{f,j}^- + s_{c,i}^- S_{f,j}^+)> across n_u <-> n_u + 1
        kondo_couplings = blocks[0].get("_kondo_couplings", [])
        for b_lo_idx, b_hi_idx, site_maps in kondo_couplings:
            b_lo = blocks[b_lo_idx]
            b_hi = blocks[b_hi_idx]
            p_lo = psi0[b_lo["offset"] : b_lo["offset"] + b_lo["bdim"]].reshape(
                b_lo["du"], b_lo["dd"], b_lo["df"]
            )
            p_hi = psi0[b_hi["offset"] : b_hi["offset"] + b_hi["bdim"]].reshape(
                b_hi["du"], b_hi["dd"], b_hi["df"]
            )
            for i in range(L):
                u_src, u_dst, u_sgn, d_src, d_dst, d_sgn, _, _ = site_maps[i]
                if len(u_src) == 0 or len(d_src) == 0:
                    continue
                sgn_ud = (u_sgn[:, None]) * d_sgn[None, :]
                for j in range(L):
                    _, _, _, _, _, _, f_src_j, f_dst_j = site_maps[j]
                    if len(f_src_j) == 0:
                        continue
                    sub_lo = p_lo[np.ix_(u_src, d_src, f_src_j)]
                    sub_hi = p_hi[np.ix_(u_dst, d_dst, f_dst_j)]
                    c_cf[i, j] += float(np.sum(sgn_ud[:, :, None] * sub_lo * sub_hi))

        for i in range(L):
            c_ff[i, i] = 0.75

        # Exact half-chain bipartite entanglement entropy across unit-cell cut L_A = L // 2
        half_cut_entropy = self._compute_half_chain_entropy(psi0, blocks)

        res: Dict[str, Any] = {
            "family": "kondo_lattice_1d",
            "n_sites": L,
            "num_qubits": self.P,
            "boundary": self.bc,
            "t": self.t,
            "J_K": self.J_K,
            "J_H": self.J_H,
            "U_c": self.U_c,
            "hz": self.hz,
            "n_elec": self.n_elec,
            "two_sz": self.two_sz,
            "sz_target": self.sz_target,
            "sector_dimension": sec_dim,
            "lanczos_iterations": int(iters),
            "energy": e0,
            "ground_energy": e0,
            "energy_per_cell": e0 / float(L),
            "energy_per_spin": e0 / float(self.P),
            "first_excited_energy": e1_intra,
            "intra_sector_gap": intra_gap,
            "spin_gap": spin_gap,
            "charge_gap": charge_gap,
            "gap": spin_gap if spin_gap is not None else intra_gap,
            "conduction_density_profile": n_c_profile.tolist(),
            "conduction_double_occupancy_profile": double_occ_c.tolist(),
            "conduction_sz_profile": sz_c_profile.tolist(),
            "f_spin_sz_profile": sz_f_profile.tolist(),
            "c_ff_matrix": c_ff.tolist(),
            "c_cc_matrix": c_cc.tolist(),
            "c_cf_matrix": c_cf.tolist(),
            "conduction_one_rdm": one_rdm_c.tolist(),
            "half_cut_entropy": half_cut_entropy,
            "energy_variance": float(var_h),
            "converged": bool(conv_ed),
            "backend": "python_numpy_lanczos",
            "elapsed_s": time.perf_counter() - t0,
        }
        return self._augment_postprocessed_observables(res)

    def _compute_half_chain_entropy(self, psi0: np.ndarray, blocks: Sequence[Dict[str, Any]]) -> float:
        """Exact von Neumann entanglement entropy across unit-cell cut `L_A = L // 2` (`3 * L_A` qubits)."""
        L = self.n_sites
        la = L // 2
        lb = L - la
        mask_a = (1 << la) - 1

        # Partition by conserved left-half charges (N_{c,A}, 2*S_A^z)
        sub_blocks: Dict[Tuple[int, int], Dict[Tuple[int, int], List[Tuple[int, int, float]]]] = {}
        left_maps: Dict[Tuple[int, int], Dict[int, int]] = {}
        right_maps: Dict[Tuple[int, int], Dict[int, int]] = {}

        for b in blocks:
            sl = slice(b["offset"], b["offset"] + b["bdim"])
            du, dd, df = b["du"], b["dd"], b["df"]
            p3 = psi0[sl].reshape(du, dd, df)
            st_u, st_d, st_f = b["st_u"], b["st_d"], b["st_f"]
            n_u_tot = int(b["n_u"])

            ua_arr = st_u & mask_a
            ub_arr = st_u >> la
            nua_arr = np.array([int(x).bit_count() for x in ua_arr], dtype=np.int32)

            da_arr = st_d & mask_a
            db_arr = st_d >> la
            nda_arr = np.array([int(x).bit_count() for x in da_arr], dtype=np.int32)

            fa_arr = st_f & mask_a
            fb_arr = st_f >> la
            nfa_arr = np.array([int(x).bit_count() for x in fa_arr], dtype=np.int32)

            for iu in range(du):
                ua, ub, nua = int(ua_arr[iu]), int(ub_arr[iu]), int(nua_arr[iu])
                nub = n_u_tot - nua
                for id_ in range(dd):
                    da, db, nda = int(da_arr[id_]), int(db_arr[id_]), int(nda_arr[id_])
                    # Reordering (up_A up_B)(dn_A dn_B) -> (up_A dn_A)(up_B dn_B) gives (-1)^{n_{d,A} * n_{u,B}}
                    sgn_swap = -1.0 if ((nda * nub) & 1) else 1.0
                    nc_a = nua + nda
                    row_slice = p3[iu, id_, :]
                    nz_f = np.flatnonzero(np.abs(row_slice) > 1e-16)
                    for if_ in nz_f:
                        amp = sgn_swap * float(row_slice[if_])
                        fa, fb, nfa = int(fa_arr[if_]), int(fb_arr[if_]), int(nfa_arr[if_])
                        tsz_a = (nua - nda) + (2 * nfa - la)
                        key = (nc_a, tsz_a)
                        code_a = (ua << (2 * la)) | (da << la) | fa
                        code_b = (ub << (2 * lb)) | (db << lb) | fb
                        lm = left_maps.setdefault(key, {})
                        rm = right_maps.setdefault(key, {})
                        ia = lm.setdefault(code_a, len(lm))
                        ib = rm.setdefault(code_b, len(rm))
                        sb = sub_blocks.setdefault(key, {})
                        sb_list = sb.setdefault((0, 0), [])
                        sb_list.append((ia, ib, amp))

        s_vn = 0.0
        for key, sb in sub_blocks.items():
            entries = sb[(0, 0)]
            nr, nc_m = len(left_maps[key]), len(right_maps[key])
            mat = np.zeros((nr, nc_m), dtype=np.float64)
            for ia, ib, amp in entries:
                mat[ia, ib] += amp
            sv = np.linalg.svd(mat, compute_uv=False)
            p_sv = sv * sv
            p_pos = p_sv[p_sv > 1e-15]
            s_vn -= float(np.sum(p_pos * np.log(p_pos)))
        return float(s_vn)

    def _augment_postprocessed_observables(self, res: Dict[str, Any]) -> Dict[str, Any]:
        """Populates derived total-spin, Doniach, momentum-space, block-`<S^2>(R)`, and phase diagnostics."""
        L = self.n_sites
        c_ff = np.asarray(res["c_ff_matrix"], dtype=np.float64)
        c_cc = np.asarray(res["c_cc_matrix"], dtype=np.float64)
        c_cf = np.asarray(res["c_cf_matrix"], dtype=np.float64)
        c_tot = c_cc + c_cf + c_cf.T + c_ff

        total_spin_s2 = float(np.sum(c_tot))
        # Clamp tiny negative numerical roundoff around 0
        total_spin_s2_clamped = max(0.0, total_spin_s2)
        s_eff = 0.5 * (-1.0 + math.sqrt(1.0 + 4.0 * total_spin_s2_clamped))

        local_kondo_profile = np.diag(c_cf).copy()
        mean_local_kondo = float(np.mean(local_kondo_profile))

        bonds = self.bonds()
        nn_ff_vals = [float(c_ff[i, j]) for i, j in bonds]
        mean_nn_ff = float(np.mean(nn_ff_vals)) if nn_ff_vals else 0.0

        # Distance-resolved profiles from cell 0 (for r = 0 .. L-1)
        f_spin_corr_r0 = [float(c_ff[0, r]) for r in range(L)]
        cf_spin_corr_r0 = [float(c_cf[0, r]) for r in range(L)]

        # Unit-cell block spin fluctuations <S_{tot, R}^2> and <S_{f, R}^2> for R = 1 .. L
        block_lengths = list(range(1, L + 1))
        block_s2_tot = [float(np.sum(c_tot[:r, :r])) for r in block_lengths]
        block_s2_f = [float(np.sum(c_ff[:r, :r])) for r in block_lengths]

        # Momentum grid q_m = 2*pi*m / L (m = 0 .. L // 2)
        q_grid: List[float] = []
        s_ff_q: List[float] = []
        s_cc_q: List[float] = []
        s_tot_q: List[float] = []
        nk_c: List[float] = []
        one_rdm = np.asarray(res.get("conduction_one_rdm", np.zeros((L, L))), dtype=np.float64)
        coords = np.arange(L, dtype=np.float64)
        dr = coords[:, None] - coords[None, :]
        for m in range(L // 2 + 1):
            qv = (2.0 * math.pi * float(m)) / float(L)
            cos_mat = np.cos(qv * dr)
            q_grid.append(qv)
            s_ff_q.append(float(np.sum(c_ff * cos_mat)) / float(L))
            s_cc_q.append(float(np.sum(c_cc * cos_mat)) / float(L))
            s_tot_q.append(float(np.sum(c_tot * cos_mat)) / float(L))
            if one_rdm.shape == (L, L):
                nk_c.append(0.5 * float(np.sum(one_rdm * cos_mat)) / float(L))

        # Phase classification grounded strictly in state-dependent observables (solver-independent)
        nc = self.n_elec
        if abs(self.J_K) < 1e-12 and abs(self.J_H) < 1e-12:
            phase = "decoupled_band_and_free_f_moments"
        elif nc == L:
            if mean_local_kondo < -0.25 and abs(mean_local_kondo) >= 1.15 * abs(mean_nn_ff):
                phase = "kondo_insulator"
            elif mean_nn_ff < -0.20:
                phase = "rkky_antiferromagnetic_correlated_regime"
            else:
                phase = "weak_coupling_doniach_crossover"
        else:
            # Doped Kondo lattice (N_c != L): check Tsunetsugu-Sigrist-Ueda ferromagnetism!
            n_unpaired = abs(L - nc)
            s_min = 0.5 if ((L + nc) % 2 == 1) else 0.0
            s_fm_max = 0.5 * float(n_unpaired)
            s2_fm_max = s_fm_max * (s_fm_max + 1.0)
            if s_fm_max > s_min + 0.4 and total_spin_s2_clamped >= 0.75 * s2_fm_max and mean_nn_ff > -0.05:
                phase = "ferromagnetic_kondo_metal"
            elif s_eff >= max(0.9, s_min + 0.4) and mean_nn_ff > 0.0:
                phase = "partially_polarized_kondo_metal"
            elif mean_nn_ff < -0.15:
                phase = "antiferromagnetic_kondo_metal"
            else:
                phase = "heavy_fermion_tll_paramagnet"

        stag = (-1.0) ** np.arange(L, dtype=np.float64)
        s_ff_qpi_exact = float((stag @ c_ff @ stag) / float(L))
        cg_val = res.get("charge_gap")
        res.update(
            {
                "quasiparticle_gap": (0.5 * float(cg_val)) if cg_val is not None else None,
                "total_spin_s2": total_spin_s2_clamped,
                "effective_total_spin_S": s_eff,
                "local_kondo_singlet_profile": local_kondo_profile.tolist(),
                "mean_local_kondo_singlet": mean_local_kondo,
                "mean_nn_f_spin_corr": mean_nn_ff,
                "f_spin_corr_from_0": f_spin_corr_r0,
                "cf_spin_corr_from_0": cf_spin_corr_r0,
                "block_lengths": block_lengths,
                "block_total_s2_profile": block_s2_tot,
                "block_f_s2_profile": block_s2_f,
                "momentum_q_grid": q_grid,
                "s_ff_structure_factor": s_ff_q,
                "s_cc_structure_factor": s_cc_q,
                "s_tot_structure_factor": s_tot_q,
                "conduction_momentum_nk": nk_c,
                "s_ff_q0": s_ff_q[0],
                "s_ff_qpi": s_ff_qpi_exact,
                "phase_diagnosis": phase,
            }
        )
        return res


def run_kondo_lattice_camps(
    model: KondoLatticeChain,
    *,
    method: str = "camps",
    chi_max: int = 24,
    n_sweeps: int = 8,
    n_trials: int = 2,
    penalty_weight: float | None = None,
    compute_variance: bool = True,
    seed: int = 42,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Variational 2-site solver for `KondoLatticeChain` (`P = 3 * L` qubits):
      - `method = "camps"`: Bond-selective `(12, 4, 4)` `Z_2^F`-preserving Hybrid Fermion-Spin
        Clifford-Augmented MPS, disentangling intra-cell Kondo Bell singlets to `chi = 1`
        while strictly commuting with `(-1)^{N_c}` (`|<(-1)^{N_c}>| == 1`).
      - `method = "mps"`: Standard hybrid Jordan-Wigner 2-site DMRG (`C = I`).
    """
    t0 = time.perf_counter()
    m_low = str(method).strip().lower()
    if m_low in ("dmrg", "mps"):
        m_norm = "mps"
    elif m_low in ("camps", "hybrid_camps"):
        m_norm = "camps"
    else:
        raise ValueError(f"Unsupported KondoLatticeChain variational method {method!r} (expected 'camps' or 'mps')")

    L = model.n_sites
    tot_trials = max(1, int(n_trials))
    lam = (
        float(penalty_weight)
        if penalty_weight is not None
        else max(6.0, 2.5 * (abs(model.t) + abs(model.J_K) + abs(model.J_H) + abs(model.U_c) + abs(model.hz) + 1.0))
    )

    links = links_between_groups(model.charge_components())
    if use_cpp and HAS_CPP and hasattr(_cpp, "KondoLatticeCpp") and not links:  # the C++ solver has no start state for sites without hopping
        cpp_mod = _cpp.KondoLatticeCpp(
            L,
            model.bc == "periodic",
            model.t,
            model.J_K,
            model.J_H,
            model.U_c,
            model.hz,
            model.n_elec,
            model.two_sz,
        )
        best_raw: Dict[str, Any] | None = None
        best_pen = float("inf")
        best_tr_seed = int(seed)
        for tr in range(tot_trials):
            cand = dict(
                cpp_mod.run_camps(
                    m_norm,
                    int(chi_max),
                    int(n_sweeps),
                    float(lam),
                    bool(compute_variance) if tot_trials == 1 else False,
                    int(seed) + 1009 * tr,
                )
            )
            pen_e = float(cand.get("penalized_energy", cand.get("energy", float("inf"))))
            if pen_e < best_pen:
                best_pen = pen_e
                best_raw = cand
                best_tr_seed = int(seed) + 1009 * tr
        if tot_trials > 1 and compute_variance and best_raw is not None:
            best_raw = dict(
                cpp_mod.run_camps(
                    m_norm,
                    int(chi_max),
                    int(n_sweeps),
                    float(lam),
                    True,
                    best_tr_seed,
                )
            )
        assert best_raw is not None
        res_cpp = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in best_raw.items()}
        res_cpp["n_trials"] = tot_trials
        res_cpp["backend"] = f"cpp20_hybrid_{m_norm}"
        res_cpp["elapsed_s"] = time.perf_counter() - t0
        return model._augment_postprocessed_observables(res_cpp)

    h_phys, c_phys = model.build_pauli_hamiltonian(penalty_weight=0.0)
    h_pen, c_pen = model.build_pauli_hamiltonian(penalty_weight=lam)

    # Construct initial canonical product state inside (n_elec, two_sz):
    # Pick first valid block (n_u, n_d, n_f_up) near balanced conduction spin and stagger sites
    blocks_spec = model.sector_blocks_spec()
    if not blocks_spec:
        raise ValueError("Target (n_elec, two_sz) sector is empty")
    best_blk = min(blocks_spec, key=lambda b: abs(b[0] - b[1]))
    n_u0, n_d0, n_f0, _ = best_blk

    occ_bits = np.zeros(model.P, dtype=np.int32)
    # Place n_u0 up electrons, n_d0 down electrons evenly; f-spin qubit |0> is S_f^z=+1/2, |1> is S_f^z=-1/2!
    for k in range(n_u0):
        cell = (k * L) // max(1, n_u0)
        while occ_bits[3 * cell] == 1:
            cell = (cell + 1) % L
        occ_bits[3 * cell] = 1
    for k in range(n_d0):
        cell = (L - 1 - (k * L) // max(1, n_d0)) % L
        while occ_bits[3 * cell + 1] == 1:
            cell = (cell + 1) % L
        occ_bits[3 * cell + 1] = 1
    n_f_dn = L - n_f0
    # Prefer pairing up-conduction cells (occ_bits[3*cell]==1, occ_bits[3*cell+1]==0) with down f-spins
    # (occ_bits[3*cell+2]=1) so each singly-occupied cell starts in S_cell^z = 0 (Kondo singlet sector) even at t = 0!
    preferred_f_dn = [c for c in range(L) if occ_bits[3 * c] == 1 and occ_bits[3 * c + 1] == 0]
    fallback_f_dn = [c for c in range(L) if c not in preferred_f_dn]
    for c in (preferred_f_dn + fallback_f_dn)[:n_f_dn]:
        occ_bits[3 * c + 2] = 1

    adapter = _PenalizedFermionPauliAdapter(model.P, h_pen, phys_table=h_phys, phys_const=c_phys)
    bond_cosets = build_kondo_hybrid_bond_cosets(L) if m_norm == "camps" else None
    chi0 = min(int(chi_max), 4)
    dims = [1] + [min(chi0, 1 << min(k, model.P - k, 8)) for k in range(1, model.P)] + [1]
    solver: CliffordAugmentedMPS | None = None
    run_out: Dict[str, Any] | None = None
    best_pen_py = float("inf")
    for tr in range(tot_trials + bool(links)):
        tr_seed = int(seed) + 1009 * tr
        rng = np.random.default_rng(tr_seed)
        init_tensors: List[np.ndarray] = []
        for q in range(model.P):
            dl, dr = dims[q], dims[q + 1]
            ten = 3e-2 * (rng.normal(size=(dl, 2, dr)) + 1j * rng.normal(size=(dl, 2, dr)))
            ten[0, int(occ_bits[q]), 0] += 1.0
            init_tensors.append(ten)
        if tr == tot_trials:
            modes = [(3 * i + s, 3 * j + s) for i, j in links for s in (0, 1)]
            largest = max(abs(v) for v in (model.t, model.J_K, model.J_H, model.U_c, model.hz))
            init_tensors = start_state_between_groups(h_pen, modes, largest, chi_max=int(chi_max), seed=tr_seed)
        slv = CliffordAugmentedMPS(
            adapter,  # type: ignore[arg-type]
            chi_max=int(chi_max),
            mode="camps" if m_norm == "camps" else "mps",
            use_flux_init=False,
            seed=tr_seed,
            init_tensors=init_tensors,
            bond_cosets=bond_cosets,
        )
        rr = slv.run(n_sweeps=int(n_sweeps), polish_sweeps=1 if int(n_sweeps) >= 3 else 0)
        if float(rr["energy"]) < best_pen_py:
            best_pen_py = float(rr["energy"])
            solver = slv
            run_out = rr
    assert solver is not None and run_out is not None

    # Evaluate physical <H>, <N_c>, <2 S_tot^z>, <(-1)^{N_c}>, and full correlation matrices C_ff, C_cc, C_cf
    # Note: solver.measure_pauli_table(tab) already multiplies each row by tab.signed_weights()!
    e_phys = float(c_phys + np.sum(solver.measure_pauli_table(h_phys)))

    energy_variance: float | None = None
    if compute_variance and model.P <= 30 and h_phys.num_terms <= 240:
        c_sq, h_sq = build_pauli_table_squared(h_phys)
        exp_h_minus_c_sq = float(c_sq + np.sum(solver.measure_pauli_table(h_sq)))
        # <(H - c_phys)^2> - <H - c_phys>^2 == <H^2> - <H>^2
        e_no_c = e_phys - c_phys
        energy_variance = max(0.0, exp_h_minus_c_sq - e_no_c * e_no_c)

    # Single-qubit <Z_q> + fermion parity <prod_i Z_{3i} Z_{3i+1}>
    z_terms: List[Tuple[float, Sequence[Tuple[int, str]]]] = [(1.0, [(q, "z")]) for q in range(model.P)]
    ferm_par_ops = [(3 * i + s, "z") for i in range(L) for s in (0, 1)]
    z_terms.append((1.0, ferm_par_ops))
    z_vals = solver.measure_pauli_table(PauliSumTable.from_terms(model.P, z_terms))
    zq = z_vals[: model.P]
    ferm_parity = float(z_vals[model.P])

    n_u_prof = 0.5 * (1.0 - zq[0::3])
    n_d_prof = 0.5 * (1.0 - zq[1::3])
    n_c_prof = n_u_prof + n_d_prof
    sz_c_prof = 0.5 * (n_u_prof - n_d_prof)
    sz_f_prof = 0.5 * zq[2::3]
    measured_nc = float(np.sum(n_c_prof))
    measured_two_sz = float(2.0 * np.sum(sz_c_prof + sz_f_prof))

    # Measure C_ff, C_cc, C_cf via batched PauliSumTable
    corr_terms: List[Tuple[float, Sequence[Tuple[int, str]]]] = []
    meta_ff: List[Tuple[int, int, float, int]] = []
    for i in range(L):
        for j in range(i + 1, L):
            for ax in ("x", "y", "z"):
                idx_t = len(corr_terms)
                corr_terms.append((1.0, [(3 * i + 2, ax), (3 * j + 2, ax)]))
                meta_ff.append((i, j, 0.25, idx_t))

    meta_cf: List[Tuple[int, int, float, int]] = []
    jk_axes = [
        ("x", "x", "x", 0.125),
        ("y", "y", "x", 0.125),
        ("x", "y", "y", 0.125),
        ("y", "x", "y", -0.125),
    ]
    for i in range(L):
        qu, qd = 3 * i, 3 * i + 1
        for j in range(L):
            qf = 3 * j + 2
            for a0, a1, af, cf_w in jk_axes:
                idx_t = len(corr_terms)
                corr_terms.append((1.0, [(qu, a0), (qd, a1), (qf, af)]))
                meta_cf.append((i, j, cf_w, idx_t))
            idx_zu = len(corr_terms)
            corr_terms.append((1.0, [(qu, "z"), (qf, "z")]))
            meta_cf.append((i, j, -0.125, idx_zu))
            idx_zd = len(corr_terms)
            corr_terms.append((1.0, [(qd, "z"), (qf, "z")]))
            meta_cf.append((i, j, 0.125, idx_zd))

    # Double occupancy <n_{i,up} n_{i,dn}> via <Z_{3i} Z_{3i+1}>
    meta_docc: List[Tuple[int, int]] = []
    for i in range(L):
        idx_t = len(corr_terms)
        corr_terms.append((1.0, [(3 * i, "z"), (3 * i + 1, "z")]))
        meta_docc.append((i, idx_t))

    # C_cc[i, j] and conduction 1-RDM sum_s Re <c_{i,s}^dag c_{j,s}> for i < j via fermion_monomial_hermitian_pauli_terms
    meta_cc: List[Tuple[int, int, float, int]] = []
    meta_1rdm: List[Tuple[int, int, float, int]] = []
    for i in range(L):
        for j in range(i + 1, L):
            for sp in (0, 1):
                _, t_hop = fermion_monomial_hermitian_pauli_terms(
                    2 * L,
                    [(2 * i + sp, True), (2 * j + sp, False)],
                    coeff=1.0,
                )
                for w_p, paulis in t_hop:
                    idx_t = len(corr_terms)
                    corr_terms.append((1.0, [(3 * (q // 2) + (q % 2), ax) for q, ax in paulis]))
                    meta_1rdm.append((i, j, w_p, idx_t))
            # s_{c,i} . s_{c,j} = 0.5*(c_{i,u}^dag c_{i,d} c_{j,d}^dag c_{j,u} + h.c.) + 0.25*(n_{i,u}-n_{i,d})(n_{j,u}-n_{j,d})
            _, t_tr = fermion_monomial_hermitian_pauli_terms(
                2 * L,
                [(2 * i, True), (2 * i + 1, False), (2 * j + 1, True), (2 * j, False)],
                coeff=1.0,
            )
            for w_p, paulis in t_tr:
                idx_t = len(corr_terms)
                corr_terms.append((1.0, [(3 * (q // 2) + (q % 2), ax) for q, ax in paulis]))
                meta_cc.append((i, j, w_p, idx_t))
            for su, sgn_u in ((0, 1.0), (1, -1.0)):
                for sd, sgn_d in ((0, 1.0), (1, -1.0)):
                    # n_a = (1 - Z_a)/2 => (n_{i,u} - n_{i,d})(n_{j,u} - n_{j,d}) = 0.25 * (-Z_{3i}+Z_{3i+1})(-Z_{3j}+Z_{3j+1})
                    idx_t = len(corr_terms)
                    corr_terms.append((1.0, [(3 * i + su, "z"), (3 * j + sd, "z")]))
                    meta_cc.append((i, j, 0.0625 * sgn_u * sgn_d, idx_t))

    c_vals = solver.measure_pauli_table(PauliSumTable.from_terms(model.P, corr_terms))

    c_ff = np.zeros((L, L), dtype=np.float64)
    np.fill_diagonal(c_ff, 0.75)
    for i, j, w_c, idx_t in meta_ff:
        v = w_c * float(c_vals[idx_t])
        c_ff[i, j] += v
        c_ff[j, i] += v

    c_cf = np.zeros((L, L), dtype=np.float64)
    for i, j, w_c, idx_t in meta_cf:
        c_cf[i, j] += w_c * float(c_vals[idx_t])

    double_occ_c = np.zeros(L, dtype=np.float64)
    for i, idx_t in meta_docc:
        zz = float(c_vals[idx_t])
        double_occ_c[i] = 0.25 * (1.0 - float(zq[3 * i]) - float(zq[3 * i + 1]) + zz)

    c_cc = np.zeros((L, L), dtype=np.float64)
    for i in range(L):
        c_cc[i, i] = 0.75 * float(n_c_prof[i] - 2.0 * double_occ_c[i])
    for i, j, w_c, idx_t in meta_cc:
        v = w_c * float(c_vals[idx_t])
        c_cc[i, j] += v
        c_cc[j, i] += v

    one_rdm_c = np.diag(np.asarray(n_c_prof, dtype=np.float64)).copy()
    for i, j, w_c, idx_t in meta_1rdm:
        v = w_c * float(c_vals[idx_t])
        one_rdm_c[i, j] += v
        one_rdm_c[j, i] += v

    bond_ent = np.maximum(0.0, np.asarray(run_out["mps_bond_entropies"], dtype=np.float64))
    ff_ent = bond_ent[0::3]
    fs_ent = bond_ent[1::3]
    sf_ent = bond_ent[2::3]
    half_bond_idx = max(0, min(len(bond_ent) - 1, 3 * (L // 2) - 1))

    res: Dict[str, Any] = {
        "family": "kondo_lattice_1d",
        "method": m_norm,
        "n_sites": L,
        "num_qubits": model.P,
        "boundary": model.bc,
        "t": model.t,
        "J_K": model.J_K,
        "J_H": model.J_H,
        "U_c": model.U_c,
        "hz": model.hz,
        "n_elec": model.n_elec,
        "two_sz": model.two_sz,
        "sz_target": model.sz_target,
        "chi_max": int(chi_max),
        "n_sweeps": int(n_sweeps),
        "n_trials": tot_trials,
        "penalty_weight": lam,
        "energy": e_phys,
        "ground_energy": e_phys,
        "penalized_energy": float(c_pen + float(run_out["energy"])),
        "energy_per_cell": e_phys / float(L),
        "energy_per_spin": e_phys / float(model.P),
        "energy_variance": energy_variance,
        "measured_n_elec": measured_nc,
        "measured_two_sz": measured_two_sz,
        "fermion_parity_expectation": ferm_parity,
        "conduction_density_profile": n_c_prof.tolist(),
        "conduction_double_occupancy_profile": double_occ_c.tolist(),
        "conduction_sz_profile": sz_c_prof.tolist(),
        "f_spin_sz_profile": sz_f_prof.tolist(),
        "c_ff_matrix": c_ff.tolist(),
        "c_cc_matrix": c_cc.tolist(),
        "c_cf_matrix": c_cf.tolist(),
        "conduction_one_rdm": one_rdm_c.tolist(),
        "mps_bond_entropies": bond_ent.tolist(),
        "mean_intra_cell_ff_entropy": float(np.mean(ff_ent)) if len(ff_ent) > 0 else 0.0,
        "mean_intra_cell_fs_entropy": float(np.mean(fs_ent)) if len(fs_ent) > 0 else 0.0,
        "mean_inter_cell_sf_entropy": float(np.mean(sf_ent)) if len(sf_ent) > 0 else 0.0,
        "mps_max_entropy": max(0.0, float(run_out["mps_max_entropy"])),
        "half_cut_entropy": float(bond_ent[half_bond_idx]) if len(bond_ent) > 0 else 0.0,
        "num_clifford_gates": int(run_out["num_clifford_gates"]),
        "clifford_gates": [[str(g[0]), int(g[1]), int(g[2])] for g in solver.clifford_gates],
        "disentangle_moves": int(run_out["disentangle_moves"]),
        "max_bond_dim_used": int(run_out["max_bond_dim_used"]),
        "effective_pauli_terms": int(run_out["effective_pauli_terms"]),
        "effective_mean_pauli_weight": float(run_out["effective_mean_pauli_weight"]),
        "effective_max_pauli_weight": int(run_out["effective_max_pauli_weight"]),
        "effective_mean_pauli_span": float(run_out["effective_mean_pauli_span"]),
        "effective_max_pauli_span": int(run_out["effective_max_pauli_span"]),
        "backend": f"python_hybrid_{m_norm}",
        "elapsed_s": time.perf_counter() - t0,
    }
    return model._augment_postprocessed_observables(res)


class PeriodicAndersonChain:
    r"""
    1D Periodic Anderson Model (`family = "periodic_anderson_1d"`) on `L = n_sites` unit cells
    (`2 * L` spatial orbitals: conduction `c_i` at orbital `2*i`, localized correlated `f_i` at
    orbital `2*i + 1`; `P = 4 * L` spin-orbitals `(c_{i,up}, c_{i,dn}, f_{i,up}, f_{i,dn})`):

      `H = -t sum_{<ij>, s} (c_{i,s}^dag c_{j,s} + h.c.)`
          `- t_f sum_{<ij>, s} (f_{i,s}^dag f_{j,s} + h.c.)`
          `- V_hyb sum_{i, s} (c_{i,s}^dag f_{i,s} + f_{i,s}^dag c_{i,s})`
          `+ eps_f sum_{i, s} n_{f,i,s}`
          `+ U sum_{i=0}^{L-1} n_{f,i,up} n_{f,i,dn}`
          `- hz sum_{i=0}^{L-1} (s_{c,i}^z + s_{f,i}^z)`

    Defaults to the symmetric Kondo-insulator / heavy-fermion point `eps_f = -U / 2` and
    half-filling `n_up = L, n_down = L` (`2` electrons per unit cell) when omitted.
    In the local-moment Schrieffer-Wolff regime (`eps_f < 0 < eps_f + U`, `V_hyb << U`),
    maps onto `KondoLatticeChain` with effective Kondo exchange
      `J_K^SW = 2 * V_hyb^2 * (1 / (-eps_f) + 1 / (eps_f + U))`  (`= 8 * V_hyb^2 / U` at `eps_f = -U/2`).
    """

    MAX_SECTOR_ED_DIM = MAX_PAM_SECTOR_ED_DIM

    def __init__(
        self,
        n_sites: int = 4,
        *,
        bc: str = "open",
        t: float = 1.0,
        t_f: float = 0.0,
        V_hyb: float = 0.6,
        U: float = 6.0,
        eps_f: float | None = None,
        hz: float = 0.0,
        n_up: int | None = None,
        n_down: int | None = None,
        n_elec: int | None = None,
    ):
        self.n_sites = int(n_sites)
        if self.n_sites < 2:
            raise ValueError(f"PeriodicAndersonChain requires n_sites >= 2 (got {self.n_sites})")
        bc_norm = str(bc).strip().lower()
        if bc_norm in ("periodic", "pbc", "ring", "torus"):
            self.bc = "periodic"
        elif bc_norm in ("open", "obc"):
            self.bc = "open"
        else:
            raise ValueError(f"bc must be 'open' or 'periodic' (got {bc!r})")

        self.t = float(t)
        self.t_f = float(t_f)
        self.V_hyb = float(V_hyb)
        self.U = float(U)
        self.eps_f = (-0.5 * self.U) if eps_f is None else float(eps_f)
        self.hz = float(hz)
        self.n_orbitals = 2 * self.n_sites
        if self.n_orbitals > 62:
            raise ValueError(f"PeriodicAndersonChain n_orbitals={self.n_orbitals} exceeds 62-orbital bitmask limit.")
        self.P = 4 * self.n_sites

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
            # Default: half-filling (2 electrons per unit cell => N_up = L, N_dn = L)
            self.n_up = self.n_sites
            self.n_down = self.n_sites

        if not (0 <= self.n_up <= self.n_orbitals and 0 <= self.n_down <= self.n_orbitals):
            raise ValueError(
                f"(n_up, n_down)=({self.n_up}, {self.n_down}) out of range for 2*L={self.n_orbitals} orbitals"
            )
        self.n_elec = self.n_up + self.n_down

    def bonds(self) -> List[Tuple[int, int]]:
        L = self.n_sites
        out = [(i, i + 1) for i in range(L - 1)]
        if self.bc == "periodic" and L > 2:
            out.append((L - 1, 0))
        return out

    def charge_components(self) -> List[List[int]]:
        """Groups of orbitals (`2 i` for c, `2 i + 1` for f of cell `i`) connected by hopping; the electron number of each group is conserved."""
        hops = [(self.t, [(2 * i, 2 * j) for i, j in self.bonds()]), (self.t_f, [(2 * i + 1, 2 * j + 1) for i, j in self.bonds()]),
                (self.V_hyb, [(2 * i, 2 * i + 1) for i in range(self.n_sites)])]
        return connected_groups(self.n_orbitals, [b for amp, bonds in hops if abs(amp) > 1e-15 for b in bonds])

    @property
    def sector_dimension(self) -> int:
        return math.comb(self.n_orbitals, self.n_up) * math.comb(self.n_orbitals, self.n_down)

    @property
    def schrieffer_wolff_J_K(self) -> float | None:
        if self.eps_f < -1e-12 and (self.eps_f + self.U) > 1e-12:
            return float(2.0 * (self.V_hyb ** 2) * (1.0 / (-self.eps_f) + 1.0 / (self.eps_f + self.U)))
        return None

    def single_particle_matrix(self, spin: int = 0) -> np.ndarray:
        """Returns the `(2*L, 2*L)` single-particle tight-binding + hybridization matrix for `spin in {0 (up), 1 (dn)}`."""
        norb = self.n_orbitals
        h1 = np.zeros((norb, norb), dtype=np.float64)
        sz_sgn = 0.5 if int(spin) == 0 else -0.5
        for i in range(self.n_sites):
            co, fo = 2 * i, 2 * i + 1
            h1[co, co] = -self.hz * sz_sgn
            h1[fo, fo] = self.eps_f - self.hz * sz_sgn
            h1[co, fo] = -self.V_hyb
            h1[fo, co] = -self.V_hyb
        for i, j in self.bonds():
            ci, cj = 2 * i, 2 * j
            fi, fj = 2 * i + 1, 2 * j + 1
            h1[ci, cj] -= self.t
            h1[cj, ci] -= self.t
            if abs(self.t_f) > 1e-15:
                h1[fi, fj] -= self.t_f
                h1[fj, fi] -= self.t_f
        return h1

    def free_fermion_spectral_reference(
        self,
        omega_grid: np.ndarray,
        *,
        eta: float = 0.12,
        probe_cell: int | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact `U = 0` spin-averaged local spectral densities `(A_c^free(omega), A_f^free(omega))`."""
        L = self.n_sites
        p_cell = (0 if self.bc == "periodic" else (L // 2)) if probe_cell is None else int(probe_cell)
        co, fo = 2 * p_cell, 2 * p_cell + 1
        om = np.asarray(omega_grid, dtype=np.float64)
        ac = np.zeros_like(om)
        af = np.zeros_like(om)
        for s in (0, 1):
            ev, ec = np.linalg.eigh(self.single_particle_matrix(s))
            wc = ec[co, :] ** 2
            wf = ec[fo, :] ** 2
            denom = 1.0 / (om[:, None] + 1j * float(eta) - ev[None, :])
            gc = denom @ wc
            gf = denom @ wf
            ac += -0.5 * np.imag(gc) / math.pi
            af += -0.5 * np.imag(gf) / math.pi
        return ac, af

    def build_pauli_hamiltonian(self, *, penalty_weight: float = 0.0) -> Tuple[PauliSumTable, float]:
        """Constructs `(pauli_table, const_shift)` on `P = 4 * L` spin-orbitals `(c_{i,up}, c_{i,dn}, f_{i,up}, f_{i,dn})`."""
        L = self.n_sites
        p = self.P
        c0 = 0.0
        raw_terms: List[Tuple[float, List[Tuple[int, str]]]] = []

        def _add_mono(ops: Sequence[Tuple[int, bool]], coeff: float) -> None:
            nonlocal c0
            if abs(coeff) <= 1e-15:
                return
            sh, t_list = fermion_monomial_hermitian_pauli_terms(p, ops, coeff=coeff)
            c0 += sh
            raw_terms.extend(t_list)

        for i, j in self.bonds():
            for s in (0, 1):
                _add_mono([(4 * i + s, True), (4 * j + s, False)], -2.0 * self.t)
                if abs(self.t_f) > 1e-15:
                    _add_mono([(4 * i + 2 + s, True), (4 * j + 2 + s, False)], -2.0 * self.t_f)

        for i in range(L):
            for s in (0, 1):
                sz_sgn = 0.5 if s == 0 else -0.5
                _add_mono([(4 * i + s, True), (4 * i + 2 + s, False)], -2.0 * self.V_hyb)
                if abs(self.hz) > 1e-15:
                    _add_mono([(4 * i + s, True), (4 * i + s, False)], -self.hz * sz_sgn)
                ef_s = self.eps_f - self.hz * sz_sgn
                if abs(ef_s) > 1e-15:
                    _add_mono([(4 * i + 2 + s, True), (4 * i + 2 + s, False)], ef_s)
            if abs(self.U) > 1e-15:
                _add_mono([(4 * i + 2, True), (4 * i + 2, False), (4 * i + 3, True), (4 * i + 3, False)], self.U)

        lam = float(penalty_weight)
        if lam > 1e-15:
            # Conserve N_up and N_dn separately: lam * [(N_up - n_up)^2 + (N_dn - n_down)^2]
            for s, n_targ in ((0, self.n_up), (1, self.n_down)):
                qs = [2 * o + s for o in range(self.n_orbitals)]
                d_c = float(0.5 * len(qs) - n_targ)
                c0 += lam * (d_c * d_c + 0.25 * len(qs))
                if abs(d_c) > 1e-15:
                    for q in qs:
                        raw_terms.append((-lam * d_c, [(q, "z")]))
                for ia in range(len(qs)):
                    for ib in range(ia + 1, len(qs)):
                        raw_terms.append((0.5 * lam, [(qs[ia], "z"), (qs[ib], "z")]))

        return deduplicate_pauli_terms(p, raw_terms), float(c0)

    def _build_sector_ops_py(self, n_u: int, n_d: int) -> Dict[str, Any]:
        norb = self.n_orbitals
        L = self.n_sites
        st_u, map_u = _comb_states(norb, n_u)
        st_d, map_d = _comb_states(norb, n_d)
        du, dd = len(st_u), len(st_d)

        hop_bonds: List[Tuple[int, int, float]] = []
        for i in range(L):
            hop_bonds.append((2 * i, 2 * i + 1, self.V_hyb))
        for i, j in self.bonds():
            hop_bonds.append((2 * i, 2 * j, self.t))
            if abs(self.t_f) > 1e-15:
                hop_bonds.append((2 * i + 1, 2 * j + 1, self.t_f))

        tu_ptr, tu_col, tu_val = _build_fermion_hop_csr(norb, st_u, map_u, hop_bonds)
        td_ptr, td_col, td_val = _build_fermion_hop_csr(norb, st_d, map_d, hop_bonds)

        bits_u = ((st_u[:, None] >> np.arange(norb)[None, :]) & 1).astype(np.float64)
        bits_d = ((st_d[:, None] >> np.arange(norb)[None, :]) & 1).astype(np.float64)
        f_cols = np.arange(1, norb, 2)
        fu = bits_u[:, f_cols]  # (du, L)
        fd = bits_d[:, f_cols]  # (dd, L)

        diag_u = self.eps_f * np.sum(fu, axis=1) - 0.5 * self.hz * float(n_u)
        diag_d = self.eps_f * np.sum(fd, axis=1) + 0.5 * self.hz * float(n_d)
        v_diag = diag_u[:, None] + diag_d[None, :]
        if abs(self.U) > 1e-15:
            v_diag = v_diag + self.U * (fu @ fd.T)

        # If du <= 924, dense T_u / T_d BLAS GEMM is extraordinarily fast when dim = du*dd <= 860,000;
        # Wait: at L=6, du = 924 -> 924x924 float64 is only 6.8 MB and `T_u @ Psi + Psi @ T_d.T` uses Apple Accelerate dgemm!
        use_dense_t = max(du, dd) <= 1024
        t_u_dense: np.ndarray | None = None
        t_d_dense: np.ndarray | None = None
        if use_dense_t:
            t_u_dense = np.zeros((du, du), dtype=np.float64)
            for r in range(du):
                p0, p1 = int(tu_ptr[r]), int(tu_ptr[r + 1])
                if p1 > p0:
                    t_u_dense[r, tu_col[p0:p1]] = tu_val[p0:p1]
            t_d_dense = np.zeros((dd, dd), dtype=np.float64)
            for r in range(dd):
                p0, p1 = int(td_ptr[r]), int(td_ptr[r + 1])
                if p1 > p0:
                    t_d_dense[r, td_col[p0:p1]] = td_val[p0:p1]

        v_flat = v_diag.reshape(-1)

        def matvec(vec: np.ndarray) -> np.ndarray:
            out = (v_flat * vec).reshape(du, dd)
            x2 = vec.reshape(du, dd)
            if t_u_dense is not None and t_d_dense is not None:
                out += t_u_dense @ x2
                out += x2 @ t_d_dense.T
            else:
                _csr_left_matmul_add(tu_ptr, tu_col, tu_val, x2, out)
                x2_t = x2.T.copy()
                w_t = np.zeros_like(x2_t)
                _csr_left_matmul_add(td_ptr, td_col, td_val, x2_t, w_t)
                out += w_t.T
            return out.reshape(-1)

        return {
            "du": du,
            "dd": dd,
            "dim": du * dd,
            "st_u": st_u,
            "st_d": st_d,
            "map_u": map_u,
            "map_d": map_d,
            "bits_u": bits_u,
            "bits_d": bits_d,
            "matvec": matvec,
        }

    def _apply_mode_operator_py(
        self,
        psi_2d: np.ndarray,
        src_ops: Dict[str, Any],
        dst_ops: Dict[str, Any],
        orbital: int,
        spin: int,
        is_creation: bool,
    ) -> np.ndarray:
        """
        Applies `c_{orbital, spin}^dag` (`is_creation=True`) or `c_{orbital, spin}` to `psi_2d (du, dd)`
        in spin-separated basis `|m_u> |m_d> = U^dag(m_u) D^dag(m_d) |0>`.
        Notice `c_{o, dn}^{(dag)}` crosses `n_u` spin-up creation operators (`(-1)^{n_u}`)!
        """
        bit = 1 << int(orbital)
        low_mask = bit - 1
        du_dst, dd_dst = dst_ops["du"], dst_ops["dd"]
        out = np.zeros((du_dst, dd_dst), dtype=np.float64)

        if int(spin) == 0:
            st_u = src_ops["st_u"]
            map_u_dst = dst_ops["map_u"]
            want_bit = 0 if is_creation else 1
            rows_src = np.flatnonzero(((st_u & bit) != 0) == bool(want_bit))
            for r in rows_src:
                m = int(st_u[r])
                r_dst = map_u_dst[m ^ bit]
                sgn = -1.0 if ((m & low_mask).bit_count() & 1) else 1.0
                out[r_dst, :] += sgn * psi_2d[r, :]
        else:
            st_d = src_ops["st_d"]
            map_d_dst = dst_ops["map_d"]
            # Count n_u from first basis state of src_ops
            n_u = int(src_ops["st_u"][0]).bit_count() if src_ops["du"] > 0 else 0
            nu_sgn = -1.0 if (n_u & 1) else 1.0
            want_bit = 0 if is_creation else 1
            cols_src = np.flatnonzero(((st_d & bit) != 0) == bool(want_bit))
            for c in cols_src:
                m = int(st_d[c])
                c_dst = map_d_dst[m ^ bit]
                sgn = (-1.0 if ((m & low_mask).bit_count() & 1) else 1.0) * nu_sgn
                out[:, c_dst] += sgn * psi_2d[:, c]
        return out.reshape(-1)

    def exact_sector_ed(
        self,
        *,
        compute_gap: bool = True,
        compute_spectral: bool = True,
        n_lanczos_spectral: int = 80,
        omega_min: float | None = None,
        omega_max: float | None = None,
        n_omega: int = 321,
        eta: float = 0.12,
        probe_cell: int | None = None,
        max_iter: int = 160,
        tol: float = 1e-11,
        seed: int = 42,
        use_cpp: bool = True,
    ) -> Dict[str, Any]:
        """
        Solves `PeriodicAndersonChain` in canonical `(n_up, n_down)` sector (`dim <= 860,000`),
        computing ground-state spin/hybridization correlations AND orbital-resolved retarded
        Green's functions / spectral densities `A_c(omega), A_f(omega)` via continued-fraction
        Lanczos on `probe_cell` (`0` on PBC, `L // 2` on OBC).
        """
        t0 = time.perf_counter()
        L = self.n_sites
        sec_dim = self.sector_dimension
        if sec_dim == 0 or sec_dim > self.MAX_SECTOR_ED_DIM:
            raise ValueError(
                f"PeriodicAndersonChain sector dimension {sec_dim:,d} exceeds MAX_SECTOR_ED_DIM={self.MAX_SECTOR_ED_DIM:,d}"
            )

        w_bound = max(5.0, 2.6 * abs(self.t) + 0.65 * abs(self.U) + abs(self.eps_f) + 2.0 * abs(self.V_hyb) + 1.5)
        w_min = -w_bound if omega_min is None else float(omega_min)
        w_max = w_bound if omega_max is None else float(omega_max)
        p_cell = (0 if self.bc == "periodic" else (L // 2)) if probe_cell is None else int(probe_cell)
        if not (0 <= p_cell < L):
            raise ValueError(f"probe_cell={p_cell} out of range 0 .. {L - 1}")

        if use_cpp and HAS_CPP and hasattr(_cpp, "PeriodicAndersonCpp"):
            cpp_mod = _cpp.PeriodicAndersonCpp(
                L,
                self.bc == "periodic",
                self.t,
                self.t_f,
                self.V_hyb,
                self.U,
                self.eps_f,
                self.hz,
                self.n_up,
                self.n_down,
            )
            res_cpp = {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in dict(
                    cpp_mod.exact_sector_ed(
                        bool(compute_gap),
                        bool(compute_spectral),
                        int(n_lanczos_spectral),
                        float(w_min),
                        float(w_max),
                        int(n_omega),
                        float(eta),
                        int(p_cell),
                        int(max_iter),
                        float(tol),
                        int(seed),
                    )
                ).items()
            }
            res_cpp["backend"] = "cpp20_eigen_lanczos"
            res_cpp["elapsed_s"] = time.perf_counter() - t0
            return self._augment_postprocessed_observables(res_cpp)

        ops0 = self._build_sector_ops_py(self.n_up, self.n_down)
        evals, evecs, iters, var_h, conv_ed = _reorth_real_lanczos_lowest(
            ops0["matvec"],
            ops0["dim"],
            num_eigs=2 if compute_gap else 1,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
            return_diagnostics=True,
        )
        e0 = float(evals[0])
        e1_intra = float(evals[1]) if len(evals) >= 2 else None
        intra_gap = (e1_intra - e0) if e1_intra is not None else None
        psi0 = evecs[0]
        du, dd = ops0["du"], ops0["dd"]
        p2d = psi0.reshape(du, dd)

        # Inter-sector spin gap: (n_up + 1, n_down - 1) when n_up == n_down and hz == 0
        spin_gap: float | None = None
        if (
            compute_gap
            and abs(self.hz) < 1e-14
            and self.n_up == self.n_down
            and self.n_up + 1 <= self.n_orbitals
            and self.n_down >= 1
        ):
            dim_sp = math.comb(self.n_orbitals, self.n_up + 1) * math.comb(self.n_orbitals, self.n_down - 1)
            if dim_sp <= self.MAX_SECTOR_ED_DIM:
                ops_sp = self._build_sector_ops_py(self.n_up + 1, self.n_down - 1)
                ev_sp, _, _ = _reorth_real_lanczos_lowest(
                    ops_sp["matvec"], ops_sp["dim"], num_eigs=1, max_iter=max_iter, tol=tol, seed=seed + 19
                )
                spin_gap = float(ev_sp[0]) - e0

        # Local densities, double occupancy, <S_{f,i}^2>, <s_{c,i} . s_{f,i}>, LxL C_ff, C_cc, C_cf
        p_sq = p2d * p2d
        w_u = np.sum(p_sq, axis=1)
        w_d = np.sum(p_sq, axis=0)
        bu, bd = ops0["bits_u"], ops0["bits_d"]

        occ_u = w_u @ bu
        occ_d = w_d @ bd
        nc_prof = (occ_u[0::2] + occ_d[0::2]).copy()
        nf_prof = (occ_u[1::2] + occ_d[1::2]).copy()
        docc_c = np.array([float(bu[:, 2 * i] @ p_sq @ bd[:, 2 * i]) for i in range(L)], dtype=np.float64)
        docc_f = np.array([float(bu[:, 2 * i + 1] @ p_sq @ bd[:, 2 * i + 1]) for i in range(L)], dtype=np.float64)
        sf2_prof = 0.75 * (nf_prof - 2.0 * docc_f)

        # Full 2L x 2L orbital spin correlation matrix C_orb[a, b] = <S_a . S_b>
        norb = self.n_orbitals
        uu = (bu.T * w_u[None, :]) @ bu
        dd_m = (bd.T * w_d[None, :]) @ bd
        ud = bu.T @ p_sq @ bd
        c_orb = 0.25 * (uu + dd_m - ud - ud.T)
        for a in range(norb):
            docc_a = float(bu[:, a] @ p_sq @ bd[:, a])
            c_orb[a, a] = 0.75 * float(occ_u[a] + occ_d[a] - 2.0 * docc_a)

        # Transverse spin correlations for a < b: 0.5 * <(S_a^+ S_b^- + S_a^- S_b^+)>
        # S_a^+ S_b^- = -(c_{a,up}^dag c_{b,up})(c_{b,dn}^dag c_{a,dn})
        st_u, st_d = ops0["st_u"], ops0["st_d"]
        map_u, map_d = ops0["map_u"], ops0["map_d"]
        hyb_prof = np.zeros(L, dtype=np.float64)
        rho_u = p2d @ p2d.T
        rho_d = p2d.T @ p2d

        for a in range(norb):
            for b in range(a + 1, norb):
                bmask = ((1 << b) - 1) ^ ((1 << (a + 1)) - 1)
                bit_ab = (1 << a) ^ (1 << b)

                hu_dst: List[int] = []
                hu_src: List[int] = []
                hu_sgn: List[float] = []
                for ru in range(du):
                    mu = int(st_u[ru])
                    if ((mu >> b) & 1) == 1 and ((mu >> a) & 1) == 0:
                        hu_dst.append(map_u[mu ^ bit_ab])
                        hu_src.append(ru)
                        hu_sgn.append(-1.0 if ((mu & bmask).bit_count() & 1) else 1.0)

                hd_dst: List[int] = []
                hd_src: List[int] = []
                hd_sgn: List[float] = []
                for rd in range(dd):
                    md = int(st_d[rd])
                    if ((md >> a) & 1) == 1 and ((md >> b) & 1) == 0:
                        hd_dst.append(map_d[md ^ bit_ab])
                        hd_src.append(rd)
                        hd_sgn.append(-1.0 if ((md & bmask).bit_count() & 1) else 1.0)

                if a % 2 == 0 and b == a + 1:
                    cell_i = a // 2
                    hyb_u = sum(s * float(rho_u[rd_i, rs_i]) for rd_i, rs_i, s in zip(hu_dst, hu_src, hu_sgn))
                    hyb_d = sum(s * float(rho_d[rd_i, rs_i]) for rd_i, rs_i, s in zip(hd_dst, hd_src, hd_sgn))
                    hyb_prof[cell_i] = hyb_u + hyb_d

                if hu_dst and hd_dst:
                    ru_d = np.asarray(hu_dst, dtype=np.int32)
                    ru_s = np.asarray(hu_src, dtype=np.int32)
                    su_v = np.asarray(hu_sgn, dtype=np.float64)
                    rd_d = np.asarray(hd_dst, dtype=np.int32)
                    rd_s = np.asarray(hd_src, dtype=np.int32)
                    sd_v = np.asarray(hd_sgn, dtype=np.float64)
                    val_ab = -float(np.sum((su_v[:, None] * sd_v[None, :]) * p2d[np.ix_(ru_d, rd_d)] * p2d[np.ix_(ru_s, rd_s)]))
                    c_orb[a, b] += val_ab
                    c_orb[b, a] += val_ab

        c_cc = c_orb[0::2, 0::2].copy()
        c_ff = c_orb[1::2, 1::2].copy()
        c_cf = c_orb[0::2, 1::2].copy()

        # Exact half-chain bipartite entanglement entropy across unit-cell cut L_A = L // 2
        la_orb = 2 * (L // 2)
        mask_a = (1 << la_orb) - 1
        ua_arr = st_u & mask_a
        ub_arr = st_u >> la_orb
        nua_arr = np.array([int(x).bit_count() for x in ua_arr], dtype=np.int32)
        da_arr = st_d & mask_a
        db_arr = st_d >> la_orb
        nda_arr = np.array([int(x).bit_count() for x in da_arr], dtype=np.int32)

        sub_mats: Dict[Tuple[int, int], List[Tuple[int, int, float]]] = {}
        l_map_s: Dict[Tuple[int, int], Dict[int, int]] = {}
        r_map_s: Dict[Tuple[int, int], Dict[int, int]] = {}
        lb_orb = norb - la_orb
        for iu in range(du):
            ua, ub, nua = int(ua_arr[iu]), int(ub_arr[iu]), int(nua_arr[iu])
            nub = self.n_up - nua
            nz_d = np.flatnonzero(np.abs(p2d[iu, :]) > 1e-16)
            for id_ in nz_d:
                da, db, nda = int(da_arr[id_]), int(db_arr[id_]), int(nda_arr[id_])
                sgn_sw = -1.0 if ((nda * nub) & 1) else 1.0
                key = (nua, nda)
                ca = (ua << la_orb) | da
                cb = (ub << lb_orb) | db
                lm = l_map_s.setdefault(key, {})
                rm = r_map_s.setdefault(key, {})
                ia = lm.setdefault(ca, len(lm))
                ib = rm.setdefault(cb, len(rm))
                sub_mats.setdefault(key, []).append((ia, ib, sgn_sw * float(p2d[iu, id_])))
        half_cut_entropy = 0.0
        for key, entries in sub_mats.items():
            mat = np.zeros((len(l_map_s[key]), len(r_map_s[key])), dtype=np.float64)
            for ia, ib, amp in entries:
                mat[ia, ib] += amp
            sv = np.linalg.svd(mat, compute_uv=False)
            ps = sv * sv
            ps = ps[ps > 1e-15]
            half_cut_entropy -= float(np.sum(ps * np.log(ps)))

        # Continued-fraction orbital-resolved retarded spectral functions A_c(omega), A_f(omega)
        omega_grid: List[float] = []
        spec_ac: List[float] = []
        spec_af: List[float] = []
        sum_rule_c: float | None = None
        sum_rule_f: float | None = None
        qp_pole_gap_c: float | None = None
        qp_pole_gap_f: float | None = None
        free_err_max: float | None = None

        if compute_spectral:
            om = np.linspace(w_min, w_max, max(11, int(n_omega)), dtype=np.float64)
            omega_grid = om.tolist()
            gc_tot = np.zeros_like(om, dtype=np.complex128)
            gf_tot = np.zeros_like(om, dtype=np.complex128)
            w_tot_c = 0.0
            w_tot_f = 0.0
            poles_c_pos: List[float] = []
            poles_c_neg: List[float] = []
            poles_f_pos: List[float] = []
            poles_f_neg: List[float] = []

            # Build adjacent particle/hole sector operators once and reuse for both c and f orbitals!
            adj_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}

            def _get_adj(nu_t: int, nd_t: int) -> Dict[str, Any] | None:
                if not (0 <= nu_t <= norb and 0 <= nd_t <= norb):
                    return None
                d_adj = math.comb(norb, nu_t) * math.comb(norb, nd_t)
                if d_adj == 0 or d_adj > self.MAX_SECTOR_ED_DIM * 2:
                    return None
                if (nu_t, nd_t) not in adj_cache:
                    adj_cache[(nu_t, nd_t)] = self._build_sector_ops_py(nu_t, nd_t)
                return adj_cache[(nu_t, nd_t)]

            spins_to_eval = [0] if (self.n_up == self.n_down and abs(self.hz) < 1e-14) else [0, 1]
            spin_w = 1.0 if len(spins_to_eval) == 1 else 0.5

            for s in spins_to_eval:
                for is_add in (True, False):
                    nu_t = self.n_up + (1 if (s == 0 and is_add) else (-1 if (s == 0 and not is_add) else 0))
                    nd_t = self.n_down + (1 if (s == 1 and is_add) else (-1 if (s == 1 and not is_add) else 0))
                    adj = _get_adj(nu_t, nd_t)
                    if adj is None:
                        continue
                    for is_f_orb in (False, True):
                        orb_idx = 2 * p_cell + (1 if is_f_orb else 0)
                        phi = self._apply_mode_operator_py(p2d, ops0, adj, orb_idx, s, is_add)
                        poles, weights = _lanczos_poles_real(
                            adj["matvec"],
                            phi,
                            e0,
                            is_addition=is_add,
                            n_lanczos=n_lanczos_spectral,
                            tol=tol,
                        )
                        if len(poles) == 0:
                            continue
                        g_contrib = (1.0 / (om[:, None] + 1j * float(eta) - poles[None, :])) @ weights
                        if is_f_orb:
                            gf_tot += spin_w * g_contrib
                            w_tot_f += spin_w * float(np.sum(weights))
                            sig_p = poles[weights > 1e-4]
                            if is_add:
                                poles_f_pos.extend(float(x) for x in sig_p)
                            else:
                                poles_f_neg.extend(float(x) for x in sig_p)
                        else:
                            gc_tot += spin_w * g_contrib
                            w_tot_c += spin_w * float(np.sum(weights))
                            sig_p = poles[weights > 1e-4]
                            if is_add:
                                poles_c_pos.extend(float(x) for x in sig_p)
                            else:
                                poles_c_neg.extend(float(x) for x in sig_p)

            ac_arr = (-np.imag(gc_tot) / math.pi).astype(np.float64)
            af_arr = (-np.imag(gf_tot) / math.pi).astype(np.float64)
            spec_ac = ac_arr.tolist()
            spec_af = af_arr.tolist()
            sum_rule_c = float(w_tot_c)
            sum_rule_f = float(w_tot_f)
            if poles_c_pos and poles_c_neg:
                qp_pole_gap_c = float(min(poles_c_pos) - max(poles_c_neg))
            if poles_f_pos and poles_f_neg:
                qp_pole_gap_f = float(min(poles_f_pos) - max(poles_f_neg))
            if abs(self.U) < 1e-13:
                ac_ref, af_ref = self.free_fermion_spectral_reference(om, eta=eta, probe_cell=p_cell)
                free_err_max = float(max(np.max(np.abs(ac_arr - ac_ref)), np.max(np.abs(af_arr - af_ref))))

        res: Dict[str, Any] = {
            "family": "periodic_anderson_1d",
            "n_sites": L,
            "n_orbitals": self.n_orbitals,
            "num_qubits": self.P,
            "boundary": self.bc,
            "t": self.t,
            "t_f": self.t_f,
            "V_hyb": self.V_hyb,
            "U": self.U,
            "eps_f": self.eps_f,
            "hz": self.hz,
            "n_up": self.n_up,
            "n_down": self.n_down,
            "n_elec": self.n_elec,
            "sector_dimension": sec_dim,
            "lanczos_iterations": int(iters),
            "energy": e0,
            "ground_energy": e0,
            "energy_per_cell": e0 / float(L),
            "energy_per_spin": e0 / float(self.P),
            "first_excited_energy": e1_intra,
            "intra_sector_gap": intra_gap,
            "spin_gap": spin_gap,
            "gap": spin_gap if spin_gap is not None else intra_gap,
            "schrieffer_wolff_J_K": self.schrieffer_wolff_J_K,
            "conduction_density_profile": nc_prof.tolist(),
            "f_density_profile": nf_prof.tolist(),
            "conduction_double_occupancy_profile": docc_c.tolist(),
            "f_double_occupancy_profile": docc_f.tolist(),
            "mean_f_double_occupancy": float(np.mean(docc_f)),
            "f_local_moment_s2_profile": sf2_prof.tolist(),
            "mean_f_local_moment_s2": float(np.mean(sf2_prof)),
            "cf_hybridization_profile": hyb_prof.tolist(),
            "mean_cf_hybridization": float(np.mean(hyb_prof)),
            "c_ff_matrix": c_ff.tolist(),
            "c_cc_matrix": c_cc.tolist(),
            "c_cf_matrix": c_cf.tolist(),
            "half_cut_entropy": float(half_cut_entropy),
            "energy_variance": float(var_h),
            "converged": bool(conv_ed),
            "probe_cell": p_cell,
            "spectral_eta": float(eta) if compute_spectral else None,
            "omega_grid": omega_grid,
            "spectral_A_c": spec_ac,
            "spectral_A_f": spec_af,
            "spectral_sum_rule_c": sum_rule_c,
            "spectral_sum_rule_f": sum_rule_f,
            "quasiparticle_pole_gap_c": qp_pole_gap_c,
            "quasiparticle_pole_gap_f": qp_pole_gap_f,
            "free_fermion_spectral_max_error": free_err_max,
            "backend": "python_numpy_lanczos",
            "elapsed_s": time.perf_counter() - t0,
        }
        return self._augment_postprocessed_observables(res)

    def _augment_postprocessed_observables(self, res: Dict[str, Any]) -> Dict[str, Any]:
        L = self.n_sites
        c_ff = np.asarray(res["c_ff_matrix"], dtype=np.float64)
        c_cc = np.asarray(res["c_cc_matrix"], dtype=np.float64)
        c_cf = np.asarray(res["c_cf_matrix"], dtype=np.float64)
        c_tot = c_cc + c_cf + c_cf.T + c_ff

        total_spin_s2 = max(0.0, float(np.sum(c_tot)))
        s_eff = 0.5 * (-1.0 + math.sqrt(1.0 + 4.0 * total_spin_s2))
        local_kondo_prof = np.diag(c_cf).copy()
        mean_local_kondo = float(np.mean(local_kondo_prof))
        bonds = self.bonds()
        mean_nn_ff = float(np.mean([c_ff[i, j] for i, j in bonds])) if bonds else 0.0

        block_lengths = list(range(1, L + 1))
        block_s2_tot = [float(np.sum(c_tot[:r, :r])) for r in block_lengths]
        block_s2_f = [float(np.sum(c_ff[:r, :r])) for r in block_lengths]

        q_grid: List[float] = []
        s_ff_q: List[float] = []
        s_tot_q: List[float] = []
        coords = np.arange(L, dtype=np.float64)
        dr = coords[:, None] - coords[None, :]
        for m in range(L // 2 + 1):
            qv = (2.0 * math.pi * float(m)) / float(L)
            cos_mat = np.cos(qv * dr)
            q_grid.append(qv)
            s_ff_q.append(float(np.sum(c_ff * cos_mat)) / float(L))
            s_tot_q.append(float(np.sum(c_tot * cos_mat)) / float(L))

        # Spectral zero-frequency hybridization pseudogap diagnostics
        om = res.get("omega_grid")
        ac = res.get("spectral_A_c")
        af = res.get("spectral_A_f")
        ac_zero: float | None = None
        af_zero: float | None = None
        if om is not None and ac is not None and af is not None and len(om) > 0 and len(ac) > 0 and len(af) > 0:
            idx0 = int(np.argmin(np.abs(np.asarray(om, dtype=np.float64))))
            ac_zero = float(ac[idx0])
            af_zero = float(af[idx0])

        mean_sf2 = float(res.get("mean_f_local_moment_s2", float(np.mean(np.diag(c_ff)))))
        mean_f_docc = float(res.get("mean_f_double_occupancy", 0.25))
        if abs(self.V_hyb) < 1e-12:
            phase = "decoupled_conduction_and_hubbard_f_orbitals"
        elif self.n_elec == 2 * L:
            if mean_sf2 >= 0.50 and mean_local_kondo <= -0.15:
                phase = "kondo_insulator_local_moment_regime"
            elif mean_sf2 >= 0.55 and mean_f_docc < 0.08:
                phase = "local_moment_weak_hybridization_insulator"
            else:
                phase = "mixed_valence_hybridization_insulator"
        else:
            phase = "doped_heavy_fermion_metallic_regime"

        stag = (-1.0) ** np.arange(L, dtype=np.float64)
        s_ff_qpi_exact = float((stag @ c_ff @ stag) / float(L))
        res.update(
            {
                "total_spin_s2": total_spin_s2,
                "effective_total_spin_S": s_eff,
                "local_kondo_singlet_profile": local_kondo_prof.tolist(),
                "mean_local_kondo_singlet": mean_local_kondo,
                "mean_nn_f_spin_corr": mean_nn_ff,
                "block_lengths": block_lengths,
                "block_total_s2_profile": block_s2_tot,
                "block_f_s2_profile": block_s2_f,
                "momentum_q_grid": q_grid,
                "s_ff_structure_factor": s_ff_q,
                "s_tot_structure_factor": s_tot_q,
                "s_ff_q0": s_ff_q[0],
                "s_ff_qpi": s_ff_qpi_exact,
                "spectral_A_c_zero": ac_zero,
                "spectral_A_f_zero": af_zero,
                "phase_diagnosis": phase,
            }
        )
        return res


def run_periodic_anderson_camps(
    model: PeriodicAndersonChain,
    *,
    method: str = "camps",
    chi_max: int = 24,
    n_sweeps: int = 8,
    n_trials: int = 2,
    penalty_weight: float | None = None,
    compute_variance: bool = True,
    seed: int = 42,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Variational 2-site solver for `PeriodicAndersonChain` (`P = 4 * L` spin-orbitals):
      - `method = "camps"`: 12-coset parity-even (`Z_2^F`) Fermionic CAMPS.
      - `method = "camps_u1"`: 4-coset `U(1)_N` number-conserving Fermionic CAMPS.
      - `method = "mps"`: Standard Jordan-Wigner 2-site DMRG (`C = I`).
    """
    t0 = time.perf_counter()
    m_low = str(method).strip().lower()
    if m_low in ("mps", "dmrg"):
        m_norm = "mps"
    elif m_low in ("camps_u1", "u1_camps"):
        m_norm = "camps_u1"
    elif m_low == "camps":
        m_norm = "camps"
    else:
        raise ValueError(f"Unsupported PeriodicAndersonChain variational method {method!r}")

    L = model.n_sites
    tot_trials = max(1, int(n_trials))
    lam = (
        float(penalty_weight)
        if penalty_weight is not None
        else max(
            6.0,
            2.5 * (abs(model.t) + abs(model.t_f) + abs(model.V_hyb) + 0.5 * abs(model.U) + abs(model.eps_f + 0.5 * model.U) + abs(model.hz)),
        )
    )

    links = links_between_groups(model.charge_components())
    if use_cpp and HAS_CPP and hasattr(_cpp, "PeriodicAndersonCpp") and not links:  # the C++ solver has no start state for groups without hopping
        cpp_mod = _cpp.PeriodicAndersonCpp(
            L,
            model.bc == "periodic",
            model.t,
            model.t_f,
            model.V_hyb,
            model.U,
            model.eps_f,
            model.hz,
            model.n_up,
            model.n_down,
        )
        best_raw_p: Dict[str, Any] | None = None
        best_pen_p = float("inf")
        best_tr_seed_p = int(seed)
        for tr in range(tot_trials):
            cand_p = dict(
                cpp_mod.run_camps(
                    m_norm,
                    int(chi_max),
                    int(n_sweeps),
                    float(lam),
                    bool(compute_variance) if tot_trials == 1 else False,
                    int(seed) + 1009 * tr,
                )
            )
            pen_ep = float(cand_p.get("penalized_energy", cand_p.get("energy", float("inf"))))
            if pen_ep < best_pen_p:
                best_pen_p = pen_ep
                best_raw_p = cand_p
                best_tr_seed_p = int(seed) + 1009 * tr
        if tot_trials > 1 and compute_variance and best_raw_p is not None:
            best_raw_p = dict(
                cpp_mod.run_camps(
                    m_norm,
                    int(chi_max),
                    int(n_sweeps),
                    float(lam),
                    True,
                    best_tr_seed_p,
                )
            )
        assert best_raw_p is not None
        res_cpp = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in best_raw_p.items()}
        res_cpp["n_trials"] = tot_trials
        res_cpp["backend"] = f"cpp20_fermion_{m_norm}"
        res_cpp["elapsed_s"] = time.perf_counter() - t0
        return model._augment_postprocessed_observables(res_cpp)

    h_phys, c_phys = model.build_pauli_hamiltonian(penalty_weight=0.0)
    h_pen, c_pen = model.build_pauli_hamiltonian(penalty_weight=lam)

    # Seed state inside (n_up, n_down): place singly occupied f-spins with alternating Neel order first!
    occ_bits = np.zeros(model.P, dtype=np.int32)
    rem_u, rem_d = model.n_up, model.n_down
    for i in range(L):
        if i % 2 == 0 and rem_u > 0:
            occ_bits[4 * i + 2] = 1
            rem_u -= 1
        elif i % 2 == 1 and rem_d > 0:
            occ_bits[4 * i + 3] = 1
            rem_d -= 1
    for i in range(L):
        if i % 2 == 1 and rem_u > 0:
            occ_bits[4 * i] = 1
            rem_u -= 1
        if i % 2 == 0 and rem_d > 0:
            occ_bits[4 * i + 1] = 1
            rem_d -= 1
    for o in range(model.n_orbitals):
        if rem_u > 0 and occ_bits[2 * o] == 0:
            occ_bits[2 * o] = 1
            rem_u -= 1
        if rem_d > 0 and occ_bits[2 * o + 1] == 0:
            occ_bits[2 * o + 1] = 1
            rem_d -= 1

    cosets = (
        CL2_PARITY_EVEN_FERMION_COSETS
        if m_norm == "camps"
        else (CL2_U1_NUMBER_CONSERVING_COSETS if m_norm == "camps_u1" else None)
    )
    adapter = _PenalizedFermionPauliAdapter(model.P, h_pen, phys_table=h_phys, phys_const=c_phys)
    chi0 = min(int(chi_max), 4)
    dims = [1] + [min(chi0, 1 << min(k, model.P - k, 8)) for k in range(1, model.P)] + [1]
    solver: CliffordAugmentedMPS | None = None
    run_out: Dict[str, Any] | None = None
    best_pen_py = float("inf")
    for tr in range(tot_trials + bool(links)):
        tr_seed = int(seed) + 1009 * tr
        rng = np.random.default_rng(tr_seed)
        init_tensors: List[np.ndarray] = []
        for q in range(model.P):
            dl, dr = dims[q], dims[q + 1]
            ten = 1e-3 * (rng.normal(size=(dl, 2, dr)) + 1j * rng.normal(size=(dl, 2, dr)))
            ten[0, int(occ_bits[q]), 0] = 1.0
            init_tensors.append(ten)
        if tr == tot_trials:
            modes = [(2 * a + s, 2 * b + s) for a, b in links for s in (0, 1)]
            largest = max(abs(v) for v in (model.t, model.t_f, model.V_hyb, model.U, model.eps_f, model.hz))
            init_tensors = start_state_between_groups(h_pen, modes, largest, chi_max=int(chi_max), seed=tr_seed)
        slv = CliffordAugmentedMPS(
            adapter,  # type: ignore[arg-type]
            chi_max=int(chi_max),
            mode="camps" if m_norm in ("camps", "camps_u1") else "mps",
            use_flux_init=False,
            seed=tr_seed,
            init_tensors=init_tensors,
            cosets=cosets,
        )
        rr = slv.run(n_sweeps=int(n_sweeps), polish_sweeps=1 if int(n_sweeps) >= 3 else 0)
        if float(rr["energy"]) < best_pen_py:
            best_pen_py = float(rr["energy"])
            solver = slv
            run_out = rr
    assert solver is not None and run_out is not None

    e_phys = float(c_phys + np.sum(solver.measure_pauli_table(h_phys)))
    energy_variance: float | None = None
    if compute_variance and model.P <= 28 and h_phys.num_terms <= 240:
        c_sq, h_sq = build_pauli_table_squared(h_phys)
        exp_sq = float(c_sq + np.sum(solver.measure_pauli_table(h_sq)))
        e_nc = e_phys - c_phys
        energy_variance = max(0.0, exp_sq - e_nc * e_nc)

    z_terms: List[Tuple[float, Sequence[Tuple[int, str]]]] = [(1.0, [(q, "z")]) for q in range(model.P)]
    z_terms.append((1.0, [(q, "z") for q in range(model.P)]))
    z_vals = solver.measure_pauli_table(PauliSumTable.from_terms(model.P, z_terms))
    zq = z_vals[: model.P]
    ferm_par = float(z_vals[model.P])

    occ_q = 0.5 * (1.0 - zq)
    nc_prof = occ_q[0::4] + occ_q[1::4]
    nf_prof = occ_q[2::4] + occ_q[3::4]

    # Measure orbital spin correlations C_orb[a, b]
    norb = model.n_orbitals
    corr_terms: List[Tuple[float, Sequence[Tuple[int, str]]]] = []
    meta_docc: List[Tuple[int, int]] = []
    for o in range(norb):
        idx_t = len(corr_terms)
        corr_terms.append((1.0, [(2 * o, "z"), (2 * o + 1, "z")]))
        meta_docc.append((o, idx_t))

    meta_1rdm_pam: List[Tuple[int, int, float, int]] = []
    for i in range(L):
        for j in range(i + 1, L):
            for sp in (0, 1):
                _, t_1r = fermion_monomial_hermitian_pauli_terms(
                    model.P,
                    [(4 * i + sp, True), (4 * j + sp, False)],
                    coeff=1.0,
                )
                for w_p, paulis in t_1r:
                    idx_t = len(corr_terms)
                    corr_terms.append((1.0, paulis))
                    meta_1rdm_pam.append((i, j, w_p, idx_t))

    meta_orb: List[Tuple[int, int, float, int]] = []
    for a in range(norb):
        for b in range(a + 1, norb):
            _, t_tr = fermion_monomial_hermitian_pauli_terms(
                model.P,
                [(2 * a, True), (2 * a + 1, False), (2 * b + 1, True), (2 * b, False)],
                coeff=1.0,
            )
            for w_p, paulis in t_tr:
                idx_t = len(corr_terms)
                corr_terms.append((1.0, paulis))
                meta_orb.append((a, b, w_p, idx_t))
            for sa, sgn_a in ((0, 1.0), (1, -1.0)):
                for sb, sgn_b in ((0, 1.0), (1, -1.0)):
                    idx_t = len(corr_terms)
                    corr_terms.append((1.0, [(2 * a + sa, "z"), (2 * b + sb, "z")]))
                    meta_orb.append((a, b, 0.0625 * sgn_a * sgn_b, idx_t))

    c_vals = solver.measure_pauli_table(PauliSumTable.from_terms(model.P, corr_terms))
    docc_orb = np.zeros(norb, dtype=np.float64)
    for o, idx_t in meta_docc:
        docc_orb[o] = 0.25 * (1.0 - float(zq[2 * o]) - float(zq[2 * o + 1]) + float(c_vals[idx_t]))

    c_orb = np.zeros((norb, norb), dtype=np.float64)
    for o in range(norb):
        n_o = float(occ_q[2 * o] + occ_q[2 * o + 1])
        c_orb[o, o] = 0.75 * (n_o - 2.0 * float(docc_orb[o]))
    for a, b, w_c, idx_t in meta_orb:
        v = w_c * float(c_vals[idx_t])
        c_orb[a, b] += v
        c_orb[b, a] += v

    docc_c = docc_orb[0::2].copy()
    docc_f = docc_orb[1::2].copy()
    sf2_prof = np.diag(c_orb)[1::2].copy()
    c_cc = c_orb[0::2, 0::2].copy()
    c_ff = c_orb[1::2, 1::2].copy()
    c_cf = c_orb[0::2, 1::2].copy()
    one_rdm_c = np.diag(np.asarray(nc_prof, dtype=np.float64)).copy()
    for i, j, w_c, idx_t in meta_1rdm_pam:
        v = w_c * float(c_vals[idx_t])
        one_rdm_c[i, j] += v
        one_rdm_c[j, i] += v
    bond_ent = np.maximum(0.0, np.asarray(run_out["mps_bond_entropies"], dtype=np.float64))
    half_bond_idx_pam = max(0, min(len(bond_ent) - 1, 4 * (L // 2) - 1))

    res: Dict[str, Any] = {
        "family": "periodic_anderson_1d",
        "method": m_norm,
        "n_sites": L,
        "n_orbitals": norb,
        "num_qubits": model.P,
        "boundary": model.bc,
        "t": model.t,
        "t_f": model.t_f,
        "V_hyb": model.V_hyb,
        "U": model.U,
        "eps_f": model.eps_f,
        "hz": model.hz,
        "n_up": model.n_up,
        "n_down": model.n_down,
        "n_elec": model.n_elec,
        "chi_max": int(chi_max),
        "n_sweeps": int(n_sweeps),
        "n_trials": tot_trials,
        "penalty_weight": lam,
        "energy": e_phys,
        "ground_energy": e_phys,
        "penalized_energy": float(c_pen + float(run_out["energy"])),
        "energy_per_cell": e_phys / float(L),
        "energy_per_spin": e_phys / float(model.P),
        "energy_variance": energy_variance,
        "measured_n_elec": float(np.sum(occ_q)),
        "fermion_parity_expectation": ferm_par,
        "schrieffer_wolff_J_K": model.schrieffer_wolff_J_K,
        "conduction_density_profile": nc_prof.tolist(),
        "f_density_profile": nf_prof.tolist(),
        "conduction_double_occupancy_profile": docc_c.tolist(),
        "f_double_occupancy_profile": docc_f.tolist(),
        "mean_f_double_occupancy": float(np.mean(docc_f)),
        "f_local_moment_s2_profile": sf2_prof.tolist(),
        "mean_f_local_moment_s2": float(np.mean(sf2_prof)),
        "c_ff_matrix": c_ff.tolist(),
        "c_cc_matrix": c_cc.tolist(),
        "c_cf_matrix": c_cf.tolist(),
        "conduction_one_rdm": one_rdm_c.tolist(),
        "mps_bond_entropies": bond_ent.tolist(),
        "mps_max_entropy": max(0.0, float(run_out["mps_max_entropy"])),
        "half_cut_entropy": float(bond_ent[half_bond_idx_pam]) if len(bond_ent) > 0 else 0.0,
        "num_clifford_gates": int(run_out["num_clifford_gates"]),
        "clifford_gates": [[str(g[0]), int(g[1]), int(g[2])] for g in solver.clifford_gates],
        "disentangle_moves": int(run_out["disentangle_moves"]),
        "max_bond_dim_used": int(run_out["max_bond_dim_used"]),
        "effective_pauli_terms": int(run_out["effective_pauli_terms"]),
        "effective_mean_pauli_weight": float(run_out["effective_mean_pauli_weight"]),
        "effective_max_pauli_weight": int(run_out["effective_max_pauli_weight"]),
        "effective_mean_pauli_span": float(run_out["effective_mean_pauli_span"]),
        "effective_max_pauli_span": int(run_out["effective_max_pauli_span"]),
        "backend": f"python_fermion_{m_norm}",
        "elapsed_s": time.perf_counter() - t0,
    }
    return model._augment_postprocessed_observables(res)


def render_kondo_doniach_pam_html(
    payload: Mapping[str, Any],
    *,
    title: str = "Kondo Lattice and Heavy Fermions in One Dimension: Screening, Ferromagnetism and the Periodic Anderson Model",
) -> str:
    """
    Renders a standalone zero-CDN interactive 4-tab HTML/Canvas explorer for:
      1. Half-filled Doniach competition (`J_K / t` vs `J_H / t`: local Kondo singlet vs RKKY AFM & gaps),
      2. Doped Kondo lattice (`N_c < L`: Tsunetsugu-Sigrist-Ueda kinetic ferromagnetism vs heavy-fermion TLL & `<S_{tot,R}^2>`),
      3. Periodic Anderson Model (`A_c(omega), A_f(omega)` Kondo hybridization coherence gap & Schrieffer-Wolff `PAM -> KLM` convergence),
      4. Bond-selective `(12, 4, 4)` `Z_2^F` Hybrid Fermion-Spin CAMPS vs standard 2-site DMRG (`mps`) bond-entropy profile.
    """
    data_json = json.dumps(payload, ensure_ascii=False)
    safe_title = (
        str(title)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    from .explorer_nav import explorer_nav_html

    nav_block = explorer_nav_html("kondo_doniach_pam_explorer.html", "    ")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Equipoise — {safe_title}</title>
<style>
  :root {{
    --bg: #0b1020;
    --panel: #131a2e;
    --panel-2: #19233d;
    --border: #28365c;
    --text: #e8eefc;
    --muted: #9fb0d6;
    --accent: #5eead4;
    --accent2: #60a5fa;
    --warn: #fbbf24;
    --rose: #fb7185;
    --violet: #c084fc;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: radial-gradient(circle at 15% 0%, #16213e 0%, var(--bg) 60%);
    color: var(--text);
    line-height: 1.5;
  }}
  header {{
    padding: 20px 28px 14px;
    border-bottom: 1px solid var(--border);
    background: rgba(13, 19, 36, 0.88);
  }}
  header h1 {{
    margin: 0 0 6px;
    font-size: 1.32rem;
    letter-spacing: 0.01em;
  }}
  header p {{
    margin: 0;
    color: var(--muted);
    font-size: 0.9rem;
  }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    padding: 12px 28px;
    border-bottom: 1px solid var(--border);
    background: rgba(19, 26, 46, 0.78);
  }}
  .tab-btn {{
    background: var(--panel-2);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 0.86rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .tab-btn:hover {{ color: var(--text); border-color: var(--accent2); }}
  .tab-btn.active {{
    background: linear-gradient(135deg, rgba(94, 234, 212, 0.18), rgba(96, 165, 250, 0.18));
    color: var(--accent);
    border-color: var(--accent);
  }}
  main {{
    max-width: 1380px;
    margin: 0 auto;
    padding: 20px 28px 36px;
  }}
  .tab-pane {{ display: none; }}
  .tab-pane.active {{ display: block; }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
  }}
  @media (max-width: 960px) {{
    .grid-2 {{ grid-template-columns: 1fr; }}
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.24);
  }}
  .card h2 {{
    margin: 0 0 6px;
    font-size: 1.02rem;
    color: var(--accent);
  }}
  .card p.sub {{
    margin: 0 0 12px;
    font-size: 0.83rem;
    color: var(--muted);
  }}
  canvas {{
    width: 100%;
    height: 340px;
    display: block;
    background: #0d1326;
    border: 1px solid #202c4d;
    border-radius: 8px;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 14px;
    margin-bottom: 14px;
    padding: 10px 14px;
    background: var(--panel-2);
    border-radius: 10px;
    border: 1px solid var(--border);
  }}
  .controls label {{
    font-size: 0.84rem;
    color: var(--muted);
    font-weight: 600;
  }}
  .controls input[type="range"] {{
    width: 220px;
    accent-color: var(--accent);
  }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 10px;
    margin-top: 12px;
  }}
  .kpi {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 12px;
  }}
  .kpi .k {{ font-size: 0.75rem; color: var(--muted); }}
  .kpi .v {{ font-size: 0.98rem; font-weight: 700; color: var(--text); margin-top: 2px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 8px;
    font-size: 0.79rem;
    color: var(--muted);
  }}
  .dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: middle;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    margin-top: 10px;
  }}
  th, td {{
    padding: 7px 10px;
    border-bottom: 1px solid var(--border);
    text-align: right;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  th {{ color: var(--accent); background: rgba(25, 35, 61, 0.7); font-family: inherit; }}
  th:first-child, td:first-child {{ text-align: left; }}
  .eq-topbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding-bottom: 12px; margin-bottom: 14px; border-bottom: 1px solid var(--border);
  }}
  .eq-nav {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; font-size: 12px; }}
  .eq-nav a, .eq-actions a {{
    text-decoration: none; color: var(--muted); padding: 4px 9px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--panel); font-weight: 500;
  }}
  .eq-nav a:hover, .eq-actions a:hover {{ color: var(--text); border-color: var(--accent2); }}
  .eq-nav a.active {{
    background: linear-gradient(135deg, rgba(94, 234, 212, 0.2), rgba(96, 165, 250, 0.2));
    color: var(--accent); border-color: var(--accent);
  }}
  .eq-actions {{ display: flex; align-items: center; gap: 6px; font-size: 12px; }}
  .eq-spec-box {{
    margin-top: 12px; border: 1px solid var(--border); border-radius: 10px;
    background: var(--panel); overflow: hidden;
  }}
  .eq-spec-box > summary {{
    cursor: pointer; padding: 8px 14px; font-size: 0.82rem; font-weight: 700;
    color: var(--text); display: flex; flex-wrap: wrap; align-items: center;
    justify-content: space-between; gap: 8px; list-style: none;
  }}
  .eq-spec-box > summary::-webkit-details-marker {{ display: none; }}
  .eq-spec-box[open] > summary {{ border-bottom: 1px solid var(--border); }}
  .eq-spec-badge {{
    font-size: 0.72rem; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    padding: 2px 8px; border-radius: 999px; border: 1px solid var(--border); color: var(--accent);
  }}
  .eq-spec-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
    gap: 10px; padding: 10px 14px; font-size: 0.76rem; line-height: 1.5; color: var(--muted);
  }}
  .eq-spec-item {{
    border: 1px solid var(--border); border-radius: 8px; padding: 8px 11px;
    background: var(--panel-2);
  }}
  .eq-spec-item strong {{ color: var(--text); }}
  .eq-spec-title {{
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.03em; color: var(--accent); margin-bottom: 4px;
  }}
  .eq-spec-box code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.73rem;
    padding: 1px 4px; border-radius: 4px; border: 1px solid var(--border); color: var(--text);
  }}
  .method {{ margin: 8px 0 0; padding: 7px 9px; font-size: 0.72rem; line-height: 1.5; color: var(--muted, #8b98a9); border-left: 3px solid var(--accent, #38bdf8); background: rgba(127,127,127,0.08); border-radius: 0 6px 6px 0; text-align: left; }}
  .method b {{ color: var(--text, inherit); font-weight: 600; margin-right: 3px; }}
  .method b:not(:first-child) {{ margin-left: 8px; }}
  .mtable {{ width: 100%; border-collapse: collapse; font-size: 0.76rem; }}
  .mtable th, .mtable td {{ text-align: left !important; vertical-align: top; padding: 6px 8px; border-bottom: 1px solid rgba(127,127,127,0.25); }}
  .mtable td {{ color: var(--muted, #8b98a9); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
  .xform {{ margin: 10px 0 0; padding: 9px 11px; font-size: 0.76rem; line-height: 1.6; border: 1px dashed rgba(127,127,127,0.4); border-radius: 8px; color: var(--muted, var(--muted-foreground, #8b98a9)); text-align: left; }}
  .xform b {{ color: var(--text, var(--fg, var(--foreground, inherit))); }}
  .xform .eqn {{ display: block; margin: 4px 0 4px 14px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--text, var(--fg, var(--foreground, inherit))); }}
</style>
</head>
<body>
<header>
  <div class="eq-topbar">
    {nav_block}
    <div class="eq-actions">
      <a href="https://github.com/northriv/equipoise" target="_blank" rel="noopener">GitHub Repository ↗</a>
    </div>
  </div>
  <h1>{safe_title}</h1>
  <p>Local moments coupled to conduction electrons: when do they form Kondo singlets, when do they order, and how does the periodic Anderson model reduce to the Kondo lattice? Each panel states under the figure which model and which calculation produced it. Tab 4 is a benchmark of numerical methods.</p>
  <details class="eq-spec-box" open>
      <summary>
        <span>▾ Which calculation produced which panel</span>
        <span class="eq-spec-badge">physics in the panel text · method in this table</span>
      </summary>
      <div style="padding: 10px 14px 12px;">
        <table class="mtable">
          <tr><th>Tab / panel</th><th>Model</th><th>Method</th><th>Exact or approximate</th></tr>
          <tr><td>1 · both panels</td><td>Kondo–Heisenberg lattice at half filling, 6 unit cells, open ends</td><td>Exact ground state in the block of fixed electron number and total <code>S^z</code></td><td>Exact for the finite chain</td></tr>
          <tr><td>2 · both panels</td><td>Kondo lattice, 4 electrons on 6 unit cells</td><td>Same</td><td>Exact for the finite chain</td></tr>
          <tr><td>3 · spectra</td><td>Periodic Anderson model at half filling, 4 unit cells</td><td>Exact ground state; Lanczos continued fraction for the local Green's function</td><td>Exact for 4 unit cells; broadened levels</td></tr>
          <tr><td>3 · Kondo limit</td><td>Periodic Anderson model and Kondo lattice, 4 unit cells</td><td>Exact ground states compared</td><td>Exact for the finite chain</td></tr>
          <tr><td>4 · benchmark</td><td>Kondo lattice, 6 and 10 unit cells</td><td>Variational matrix-product states with and without Clifford transformations</td><td>Variational; method comparison, not physics</td></tr>
        </table>
        <details style="margin-top: 10px;">
          <summary style="cursor: pointer; font-size: 12px; color: var(--muted);">Numerical checks behind these panels</summary>
          <p style="font-size: 11.8px; color: var(--muted); margin: 8px 0 0;">Blocks of fixed electron number and spin projection are the only symmetry reduction; no comparison with an unreduced diagonalization has been run for these fermionic chains (see <code>docs/explorer_reduction_audit.json</code>). Code: <code>equipoise.kondo</code>.</p>
        </details>
      </div>
    </details>
</header>

<div class="tabs">
  <button class="tab-btn active" data-tab="tab-doniach">1. Kondo screening versus magnetic correlations</button>
  <button class="tab-btn" data-tab="tab-doped">2. Doped Kondo lattice: ferromagnetism</button>
  <button class="tab-btn" data-tab="tab-pam">3. Periodic Anderson model: spectra and the Kondo limit</button>
  <button class="tab-btn" data-tab="tab-camps">4. Method benchmark</button>
</div>

<main>
  <section id="tab-doniach" class="tab-pane active">
    <div class="controls">
      <label for="doniach-slider">Select Doniach scan point:</label>
      <input type="range" id="doniach-slider" min="0" max="0" value="0" />
      <span id="doniach-label" style="font-family:monospace;color:var(--accent);font-weight:700;"></span>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Kondo singlets versus antiferromagnetic correlations</h2>
        <p class="sub">A local moment can either bind the conduction electron on its own site into a singlet (&langle;s<sub>c</sub> &middot; S<sub>f</sub>&rangle; &rarr; &minus;3/4) or correlate antiferromagnetically with the neighbouring moments. A larger Kondo coupling J<sub>K</sub> favours the first, exchange J<sub>H</sub> between moments the second: Doniach's competition. Spin and charge gaps are shown for the same points.</p>
        <canvas id="cv-doniach-corr"></canvas>
        <div class="legend">
          <span><i class="dot" style="background:#5eead4"></i>&minus;&langle;s<sub>c,i</sub> &middot; S<sub>f,i</sub>&rangle; (local Kondo singlet)</span>
          <span><i class="dot" style="background:#fb7185"></i>&minus;&langle;S<sub>f,i</sub> &middot; S<sub>f,i+1</sub>&rangle; (inter-site RKKY/AFM)</span>
          <span><i class="dot" style="background:#fbbf24"></i>Spin gap &Delta;<sub>s</sub> / t</span>
          <span><i class="dot" style="background:#c084fc"></i>Charge gap &Delta;<sub>c</sub> / t</span>
        </div>
        <div class="method"><b>Model</b> one-dimensional Kondo–Heisenberg lattice at half filling, 6 unit cells, open ends. <b>Method</b> exact ground state by Lanczos in the block of fixed electron number and total <code>S^z</code>. <b>Status</b> exact for the finite chain. A chain has no true long-range order; this is a crossover between correlation regimes. <b>Code</b> <code>kondo.KondoLatticeChain.exact_sector_ed</code></div>
      </div>
      <div class="card">
        <h2>Spin structure factor of the local moments S<sub>ff</sub>(q)</h2>
        <p class="sub">The peak at q = &pi; measures antiferromagnetic correlations between the moments. It is suppressed as Kondo singlets screen them.</p>
        <canvas id="cv-doniach-sq"></canvas>
        <div class="kpi-row" id="kpi-doniach"></div>
        <div class="method"><b>Model</b> one-dimensional Kondo–Heisenberg lattice at half filling, 6 unit cells, open ends. <b>Method</b> exact ground state by Lanczos in the block of fixed electron number and total <code>S^z</code>. <b>Status</b> exact for the finite chain. <b>Code</b> <code>kondo.KondoLatticeChain.exact_sector_ed</code></div>
      </div>
    </div>
  </section>

  <section id="tab-doped" class="tab-pane">
    <div class="controls">
      <label for="doped-slider">Select J_K / t point (doped N_c &lt; L):</label>
      <input type="range" id="doped-slider" min="0" max="0" value="0" />
      <span id="doped-label" style="font-family:monospace;color:var(--accent);font-weight:700;"></span>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Ferromagnetism of the doped Kondo lattice</h2>
        <p class="sub">With fewer conduction electrons than moments, strong Kondo coupling makes the ground state ferromagnetic: the total spin jumps from zero to (L &minus; N<sub>c</sub>)/2 (Tsunetsugu, Sigrist and Ueda). Antiferromagnetic exchange J<sub>H</sub> between the moments works against it.</p>
        <canvas id="cv-doped-s2"></canvas>
        <div class="legend">
          <span><i class="dot" style="background:#5eead4"></i>&langle;S<sub>tot</sub><sup>2</sup>&rangle; (J<sub>H</sub> = 0)</span>
          <span><i class="dot" style="background:#60a5fa"></i>S<sub>ff</sub>(q = 0) Bragg weight</span>
          <span><i class="dot" style="background:#fb7185"></i>&langle;S<sub>tot</sub><sup>2</sup>&rangle; (with AFM J<sub>H</sub> &gt; 0)</span>
        </div>
        <div class="method"><b>Model</b> Kondo lattice with 4 conduction electrons on 6 unit cells, open ends. <b>Method</b> exact ground state by Lanczos in the block of fixed electron number and total <code>S^z</code>. <b>Status</b> exact for the finite chain. <b>Code</b> <code>kondo.KondoLatticeChain.exact_sector_ed</code></div>
      </div>
      <div class="card">
        <h2>Spin of a block of R unit cells, &langle;S<sub>tot, R</sub><sup>2</sup>&rangle;</h2>
        <p class="sub">On this 6-cell chain (N<sub>c</sub> = 4), the ferromagnetic state (J<sub>K</sub> = 4, S<sub>tot</sub> = 1) rises from 0.19 at R = 1 to S(S+1) = 2.0 at R = 6 (roughly as R<sup>1.3</sup> rather than asymptotic R<sup>2</sup>); for R = 1–4 cells its block spin is smaller than in the weakly coupled paramagnetic state (J<sub>K</sub> = 0.5, S<sub>tot</sub> = 0), whose unscreened moments only cancel across the full chain.</p>
        <canvas id="cv-doped-block"></canvas>
        <div class="kpi-row" id="kpi-doped"></div>
        <div class="method"><b>Model</b> same doped chain. <b>Method</b> exact ground state by Lanczos in the block of fixed electron number and total <code>S^z</code>. <b>Status</b> exact for the finite chain. <b>Code</b> <code>kondo.KondoLatticeChain.exact_sector_ed</code></div>
      </div>
    </div>
  </section>

  <section id="tab-pam" class="tab-pane">
    <div class="controls">
      <label for="pam-slider">Select Periodic Anderson V<sub>hyb</sub> / U<sub>f</sub> regime:</label>
      <input type="range" id="pam-slider" min="0" max="0" value="0" />
      <span id="pam-label" style="font-family:monospace;color:var(--accent);font-weight:700;"></span>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Spectral functions of the conduction and f electrons</h2>
        <p class="sub">On this 4-cell open chain at half filling, finite-size level spacing already creates a 1.24 t conduction gap at V<sub>hyb</sub> = 0; turning on hybridization initially narrows the local pole spacing (1.03, 0.87, 1.06 t at V<sub>hyb</sub> = 0.45, 0.80, 1.15 t; opening a gap from zero requires a long chain), while the f electrons display Hubbard sidebands near &plusmn;U<sub>f</sub>/2.</p>
        <canvas id="cv-pam-spec"></canvas>
        <div class="legend">
          <span><i class="dot" style="background:#60a5fa"></i>Conduction A<sub>c</sub>(&omega;)</span>
          <span><i class="dot" style="background:#fb7185"></i>Correlated f-orbital A<sub>f</sub>(&omega;)</span>
        </div>
        <div class="kpi-row" id="kpi-pam"></div>
        <div class="method"><b>Model</b> periodic Anderson model at half filling, 4 unit cells, open ends. <b>Method</b> exact ground state in the block of fixed N<sub>&uarr;</sub>, N<sub>&darr;</sub>; local Green's function by Lanczos continued fraction. <b>Status</b> exact for 4 unit cells; the discrete levels are broadened. <b>Code</b> <code>kondo.PeriodicAndersonChain.exact_sector_ed</code></div>
      </div>
      <div class="card">
        <h2>From the Anderson model to the Kondo lattice</h2>
        <p class="sub">When U<sub>f</sub> is increased at fixed J<sub>K</sub> = 8 V<sub>hyb</sub><sup>2</sup> / U<sub>f</sub>, double occupancy of the f level disappears (&langle;S<sub>f</sub><sup>2</sup>&rangle; &rarr; 3/4) and the correlations approach those of the Kondo lattice with that J<sub>K</sub> (Schrieffer–Wolff mapping).</p>
        <canvas id="cv-pam-sw"></canvas>
        <div id="sw-table-wrap"></div>
        <div class="method"><b>Model</b> periodic Anderson model and Kondo lattice, 4 unit cells. <b>Method</b> exact ground states of both models compared. <b>Status</b> exact for the finite chain. <b>Code</b> <code>kondo.PeriodicAndersonChain.exact_sector_ed, kondo.KondoLatticeChain.exact_sector_ed</code></div>
      </div>
    </div>
  </section>

  <section id="tab-camps" class="tab-pane">
    <div class="grid-2">
      <div class="card">
        <h2>Benchmark: entanglement across each bond in two representations</h2>
        <p class="sub">This tab compares numerical representations, not physics. A matrix-product state needs entanglement <i>ln 2</i> across the bond inside each Kondo singlet; a preceding Clifford basis change on selected bonds removes it while keeping the fermion parity.</p>
        <canvas id="cv-camps-ent"></canvas>
        <div class="legend">
          <span><i class="dot" style="background:#5eead4"></i>Hybrid (12, 4, 4) Z<sub>2</sub><sup>F</sup> CAMPS</span>
          <span><i class="dot" style="background:#fb7185"></i>Standard 2-Site DMRG (MPS, C = I)</span>
        </div>
        <div class="xform"><b>What the basis change does to one Kondo cell.</b> Three qubits per cell: conduction electron with spin up (0) and down (1), written as occupations, and the local moment (2). Before, the Kondo exchange is
        <span class="eqn">J<sub>K</sub> s<sub>c</sub>&middot;S<sub>f</sub> = (J<sub>K</sub>/8) [ &minus;Z0 Z2 + Z1 Z2 + X0 X1 X2 + X0 Y1 Y2 &minus; Y0 X1 Y2 + Y0 Y1 X2 ]</span>
        For decoupled cells the solver learns four gates per cell (three controlled-NOTs and a Hadamard), after which
        <span class="eqn">(J<sub>K</sub>/8) [ Z0 &minus; Z1 + Z2 &minus; Z0 Z2 + Z1 Z2 &minus; Z0 Z1 Z2 ]</span>
        Every term is diagonal, so the eight basis states of a cell are eigenstates: one with energy &minus;3J<sub>K</sub>/4 (the Kondo singlet, now a product state), three with +J<sub>K</sub>/4 (the triplet), four with 0 (conduction site empty or doubly occupied). Hopping between cells becomes four-qubit products that connect these classical configurations. Reproduce with <code>examples/camps_transformed_hamiltonians.py</code>.</div>
        <div class="method"><b>Model</b> Kondo lattice chains of 6 and 10 unit cells. <b>Method</b> variational matrix-product state with and without Clifford transformations (bond dimension 24). <b>Status</b> variational; compared with exact diagonalization where available. <b>Code</b> <code>kondo.run_kondo_lattice_camps</code></div>
      </div>
      <div class="card">
        <h2>Benchmark: variational energies against exact diagonalization</h2>
        <p class="sub">Energy, entanglement and conserved quantum numbers of the two variational representations, next to the exact result.</p>
        <div class="kpi-row" id="kpi-camps"></div>
        <div id="camps-table-wrap" style="margin-top:12px;"></div>
        <div class="method"><b>Model</b> same chains. <b>Method</b> as on the left. <b>Status</b> variational versus exact. <b>Code</b> <code>kondo.run_kondo_lattice_camps</code></div>
      </div>
    </div>
  </section>
</main>

<script>
const DATA = {data_json};

document.querySelectorAll('.tab-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(btn.dataset.tab).classList.add('active');
    renderAll();
  }});
}});

function setupCanvas(id) {{
  const cv = document.getElementById(id);
  const dpr = window.devicePixelRatio || 1;
  const rect = cv.getBoundingClientRect();
  const w = Math.max(320, rect.width || 560);
  const h = Math.max(240, rect.height || 310);
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return {{ ctx, w, h }};
}}

function drawAxes(ctx, w, h, pad, xMin, xMax, yMin, yMax, xLabel, yLabel) {{
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  ctx.strokeStyle = '#253358';
  ctx.lineWidth = 1;
  ctx.font = '13px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillStyle = '#93a5cf';

  for (let i = 0; i <= 4; i++) {{
    const yv = yMin + (yMax - yMin) * (i / 4);
    const py = pad.t + ph * (1 - i / 4);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
    ctx.textAlign = 'right';
    ctx.fillText(yv.toFixed(2), pad.l - 8, py + 4.5);
  }}
  for (let i = 0; i <= 4; i++) {{
    const xv = xMin + (xMax - xMin) * (i / 4);
    const px = pad.l + pw * (i / 4);
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
    ctx.textAlign = 'center';
    ctx.fillText(xv.toFixed(2), px, pad.t + ph + 19);
  }}
  if (yMin < 0 && yMax > 0) {{
    const zy = pad.t + ph * (1 - (0 - yMin) / (yMax - yMin));
    ctx.strokeStyle = '#3b4e82';
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(pad.l, zy); ctx.lineTo(pad.l + pw, zy); ctx.stroke();
    ctx.setLineDash([]);
  }}
  ctx.fillStyle = '#cbd5f5';
  ctx.font = "600 14px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.textAlign = 'center';
  ctx.fillText(xLabel, pad.l + pw / 2, h - 7);
  ctx.save();
  ctx.translate(16, pad.t + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();
  return {{
    x: v => pad.l + pw * ((v - xMin) / Math.max(1e-12, xMax - xMin)),
    y: v => pad.t + ph * (1 - (v - yMin) / Math.max(1e-12, yMax - yMin)),
    pw, ph
  }};
}}

function plotLine(ctx, map, xs, ys, color, width = 2.2, points = true) {{
  if (!xs || !ys || xs.length === 0) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < xs.length; i++) {{
    if (ys[i] === null || ys[i] === undefined || Number.isNaN(ys[i])) continue;
    const px = map.x(xs[i]), py = map.y(ys[i]);
    if (!started) {{ ctx.moveTo(px, py); started = true; }}
    else ctx.lineTo(px, py);
  }}
  ctx.stroke();
  if (points) {{
    ctx.fillStyle = color;
    for (let i = 0; i < xs.length; i++) {{
      if (ys[i] === null || ys[i] === undefined || Number.isNaN(ys[i])) continue;
      ctx.beginPath();
      ctx.arc(map.x(xs[i]), map.y(ys[i]), 3.2, 0, 2 * Math.PI);
      ctx.fill();
    }}
  }}
}}

function renderDoniach() {{
  const pts = DATA.doniach_scan || [];
  if (!pts.length) return;
  const sl = document.getElementById('doniach-slider');
  sl.max = pts.length - 1;
  const idx = Math.min(pts.length - 1, Math.max(0, parseInt(sl.value || '0', 10)));
  const cur = pts[idx];
  const xAxisName = DATA.doniach_x_label || 'J_K / t';
  document.getElementById('doniach-label').textContent =
    `J_K=${{cur.J_K.toFixed(2)}}, J_H=${{cur.J_H.toFixed(2)}} | phase: ${{cur.phase_diagnosis}}`;

  const xs = pts.map(p => p.x_val);
  const kondoMag = pts.map(p => -p.mean_local_kondo_singlet);
  const rkkyMag = pts.map(p => -p.mean_nn_f_spin_corr);
  const spGap = pts.map(p => p.spin_gap);
  const chGap = pts.map(p => p.charge_gap);
  const allVals = [...kondoMag, ...rkkyMag, ...spGap.filter(v => v !== null), ...chGap.filter(v => v !== null)];
  const yMax = Math.max(0.85, ...allVals) * 1.08;
  const yMin = Math.min(-0.05, ...allVals);

  const c1 = setupCanvas('cv-doniach-corr');
  const pad = {{ l: 74, r: 22, t: 20, b: 46 }};
  const m1 = drawAxes(c1.ctx, c1.w, c1.h, pad, Math.min(...xs), Math.max(...xs), yMin, yMax, xAxisName, 'Magnitude / Gap');
  plotLine(c1.ctx, m1, xs, kondoMag, '#5eead4');
  plotLine(c1.ctx, m1, xs, rkkyMag, '#fb7185');
  plotLine(c1.ctx, m1, xs, spGap, '#fbbf24');
  plotLine(c1.ctx, m1, xs, chGap, '#c084fc');

  const vx = m1.x(cur.x_val);
  c1.ctx.strokeStyle = 'rgba(255,255,255,0.45)';
  c1.ctx.setLineDash([3, 3]);
  c1.ctx.beginPath(); c1.ctx.moveTo(vx, pad.t); c1.ctx.lineTo(vx, c1.h - pad.b); c1.ctx.stroke();
  c1.ctx.setLineDash([]);

  const c2 = setupCanvas('cv-doniach-sq');
  const qNorm = cur.momentum_q_grid.map(q => q / Math.PI);
  const sqMax = Math.max(1.0, ...pts.flatMap(p => p.s_ff_structure_factor)) * 1.08;
  const m2 = drawAxes(c2.ctx, c2.w, c2.h, pad, 0.0, 1.0, 0.0, sqMax, 'Momentum q / pi', 'S_ff(q)');
  if (pts.length > 1) {{
    plotLine(c2.ctx, m2, pts[0].momentum_q_grid.map(q => q / Math.PI), pts[0].s_ff_structure_factor, 'rgba(159,176,214,0.45)', 1.5, false);
  }}
  plotLine(c2.ctx, m2, qNorm, cur.s_ff_structure_factor, '#60a5fa', 2.6, true);

  document.getElementById('kpi-doniach').innerHTML = [
    ['<s_c . S_f>', cur.mean_local_kondo_singlet.toFixed(4)],
    ['<S_{{f,i}}.S_{{f,i+1}}>', cur.mean_nn_f_spin_corr.toFixed(4)],
    ['Spin gap Delta_s', cur.spin_gap !== null ? cur.spin_gap.toFixed(4) : 'n/a'],
    ['Charge gap Delta_c', cur.charge_gap !== null ? cur.charge_gap.toFixed(4) : 'n/a'],
    ['S_ff(pi)', cur.s_ff_qpi.toFixed(4)],
    ['<S_tot^2>', cur.total_spin_s2.toFixed(4)],
  ].map(([k, v]) => `<div class="kpi"><div class="k">${{k}}</div><div class="v">${{v}}</div></div>`).join('');
}}

function renderDoped() {{
  const pts = DATA.doped_scan || [];
  const ptsJh = DATA.doped_jh_scan || [];
  if (!pts.length) return;
  const sl = document.getElementById('doped-slider');
  sl.max = pts.length - 1;
  const idx = Math.min(pts.length - 1, Math.max(0, parseInt(sl.value || '0', 10)));
  const cur = pts[idx];
  document.getElementById('doped-label').textContent =
    `L=${{cur.n_sites}}, N_c=${{cur.n_elec}}, J_K=${{cur.J_K.toFixed(2)}} | <S_tot^2>=${{cur.total_spin_s2.toFixed(3)}} (S=${{cur.effective_total_spin_S.toFixed(2)}}) | ${{cur.phase_diagnosis}}`;

  const xs = pts.map(p => p.J_K);
  const s2Vals = pts.map(p => p.total_spin_s2);
  const sq0Vals = pts.map(p => p.s_ff_q0);
  const s2Jh = ptsJh.map(p => p.total_spin_s2);
  const yMax = Math.max(2.2, ...s2Vals, ...sq0Vals, ...s2Jh) * 1.1;

  const c1 = setupCanvas('cv-doped-s2');
  const pad = {{ l: 74, r: 22, t: 20, b: 46 }};
  const m1 = drawAxes(c1.ctx, c1.w, c1.h, pad, Math.min(...xs), Math.max(...xs), -0.05, yMax, 'J_K / t', '<S_tot^2> & S_ff(0)');
  plotLine(c1.ctx, m1, xs, s2Vals, '#5eead4', 2.4, true);
  plotLine(c1.ctx, m1, xs, sq0Vals, '#60a5fa', 2.0, true);
  if (ptsJh.length) {{
    plotLine(c1.ctx, m1, ptsJh.map(p => p.J_K), s2Jh, '#fb7185', 2.0, true);
  }}
  const vx = m1.x(cur.J_K);
  c1.ctx.strokeStyle = 'rgba(255,255,255,0.45)';
  c1.ctx.setLineDash([3, 3]);
  c1.ctx.beginPath(); c1.ctx.moveTo(vx, pad.t); c1.ctx.lineTo(vx, c1.h - pad.b); c1.ctx.stroke();
  c1.ctx.setLineDash([]);

  const c2 = setupCanvas('cv-doped-block');
  const bMax = Math.max(0.8, ...pts.flatMap(p => p.block_total_s2_profile)) * 1.1;
  const m2 = drawAxes(c2.ctx, c2.w, c2.h, pad, 1, cur.n_sites, 0.0, bMax, 'Block size R (unit cells)', '<S_{{tot, R}}^2>');
  plotLine(c2.ctx, m2, pts[0].block_lengths, pts[0].block_total_s2_profile, 'rgba(159,176,214,0.5)', 1.6, false);
  plotLine(c2.ctx, m2, cur.block_lengths, cur.block_total_s2_profile, '#5eead4', 2.5, true);

  document.getElementById('kpi-doped').innerHTML = [
    ['<S_tot^2>', cur.total_spin_s2.toFixed(4)],
    ['Effective S_tot', cur.effective_total_spin_S.toFixed(3)],
    ['<s_c . S_f>', cur.mean_local_kondo_singlet.toFixed(4)],
    ['S_ff(q = 0)', cur.s_ff_q0.toFixed(4)],
    ['S_ff(q = pi)', cur.s_ff_qpi.toFixed(4)],
    ['E_0 / L', cur.energy_per_cell.toFixed(5)],
  ].map(([k, v]) => `<div class="kpi"><div class="k">${{k}}</div><div class="v">${{v}}</div></div>`).join('');
}}

function renderPAM() {{
  const specs = DATA.pam_spectral || [];
  if (!specs.length) return;
  const sl = document.getElementById('pam-slider');
  sl.max = specs.length - 1;
  const idx = Math.min(specs.length - 1, Math.max(0, parseInt(sl.value || '0', 10)));
  const cur = specs[idx];
  document.getElementById('pam-label').textContent =
    `${{cur.label}} | V_hyb=${{cur.V_hyb.toFixed(2)}}, U_f=${{cur.U.toFixed(1)}}, J_K^SW=${{cur.schrieffer_wolff_J_K ? cur.schrieffer_wolff_J_K.toFixed(3) : 'n/a'}}`;

  const om = cur.omega_grid;
  const ac = cur.spectral_A_c;
  const af = cur.spectral_A_f;
  const yMax = Math.max(0.5, ...ac, ...af) * 1.08;
  const c1 = setupCanvas('cv-pam-spec');
  const pad = {{ l: 74, r: 22, t: 20, b: 46 }};
  const m1 = drawAxes(c1.ctx, c1.w, c1.h, pad, om[0], om[om.length - 1], 0.0, yMax, 'Frequency omega / t', 'A_c(omega), A_f(omega)');
  plotLine(c1.ctx, m1, om, ac, '#60a5fa', 2.1, false);
  plotLine(c1.ctx, m1, om, af, '#fb7185', 2.1, false);
  const x0 = m1.x(0.0);
  c1.ctx.strokeStyle = 'rgba(251,191,36,0.5)';
  c1.ctx.setLineDash([4, 4]);
  c1.ctx.beginPath(); c1.ctx.moveTo(x0, pad.t); c1.ctx.lineTo(x0, c1.h - pad.b); c1.ctx.stroke();
  c1.ctx.setLineDash([]);

  document.getElementById('kpi-pam').innerHTML = [
    ['Local 1-cell pole spacing Delta_qp^c', cur.quasiparticle_pole_gap_c !== null ? cur.quasiparticle_pole_gap_c.toFixed(4) : 'n/a'],
    ['<S_f^2> (3/4 limit)', cur.mean_f_local_moment_s2.toFixed(4)],
    ['<s_c . S_f>', cur.mean_local_kondo_singlet.toFixed(4)],
    ['Sum rule int A_c, A_f', `${{cur.spectral_sum_rule_c.toFixed(4)}} / ${{cur.spectral_sum_rule_f.toFixed(4)}}`],
  ].map(([k, v]) => `<div class="kpi"><div class="k">${{k}}</div><div class="v">${{v}}</div></div>`).join('');

  const sw = DATA.sw_convergence || [];
  if (sw.length) {{
    const c2 = setupCanvas('cv-pam-sw');
    const uVals = sw.map(r => r.U_f);
    const pamK = sw.map(r => -r.pam_kondo_singlet);
    const klmK = sw.map(r => -r.klm_kondo_singlet);
    const sf2 = sw.map(r => r.pam_sf2);
    const m2 = drawAxes(c2.ctx, c2.w, c2.h, pad, Math.min(...uVals), Math.max(...uVals), 0.2, 0.82, 'U_f / t (at fixed J_K^SW)', '<S_f^2> & -<s_c . S_f>');
    plotLine(c2.ctx, m2, uVals, sf2, '#fbbf24', 2.1, true);
    plotLine(c2.ctx, m2, uVals, pamK, '#fb7185', 2.3, true);
    plotLine(c2.ctx, m2, uVals, klmK, '#5eead4', 2.0, false);

    const rows = sw.map(r => `<tr>
      <td>${{r.U_f.toFixed(1)}}</td>
      <td>${{r.V_hyb.toFixed(4)}}</td>
      <td>${{r.pam_sf2.toFixed(4)}}</td>
      <td>${{r.pam_kondo_singlet.toFixed(4)}}</td>
      <td>${{r.klm_kondo_singlet.toFixed(4)}}</td>
      <td>${{r.pam_spin_gap.toFixed(4)}} / ${{r.klm_spin_gap.toFixed(4)}}</td>
    </tr>`).join('');
    document.getElementById('sw-table-wrap').innerHTML = `<table>
      <thead><tr><th>U_f</th><th>V_hyb</th><th>&langle;S_f^2&rangle;_PAM</th><th>&langle;s_c&middot;S_f&rangle;_PAM</th><th>&langle;s_c&middot;S_f&rangle;_KLM</th><th>&Delta;_s (PAM / KLM)</th></tr></thead>
      <tbody>${{rows}}</tbody>
    </table>`;
  }}
}}

function renderCAMPS() {{
  const cb = DATA.camps_benchmark;
  if (!cb) return;
  const entC = cb.camps.mps_bond_entropies || [];
  const entM = cb.mps.mps_bond_entropies || [];
  const bonds = entC.map((_, i) => i + 1);
  const yMax = Math.max(0.75, ...entC, ...entM) * 1.12;
  const c1 = setupCanvas('cv-camps-ent');
  const pad = {{ l: 74, r: 22, t: 20, b: 46 }};
  const m1 = drawAxes(c1.ctx, c1.w, c1.h, pad, 1, Math.max(2, bonds.length), 0.0, yMax, 'Hybrid bond index k (FF=3i+1, FS=3i+2, SF=3i+3)', 'Bond S_EE(k)');
  plotLine(c1.ctx, m1, bonds, entM, '#fb7185', 2.2, true);
  plotLine(c1.ctx, m1, bonds, entC, '#5eead4', 2.4, true);

  const eEd = cb.ed ? cb.ed.energy : null;
  document.getElementById('kpi-camps').innerHTML = [
    ['Exact Sector ED E_0', eEd !== null ? eEd.toFixed(6) : 'n/a'],
    ['Hybrid CAMPS E_0', cb.camps.energy.toFixed(6)],
    ['2-Site DMRG (MPS) E_0', cb.mps.energy.toFixed(6)],
    ['CAMPS max S_EE vs MPS', `${{cb.camps.mps_max_entropy.toFixed(4)}} vs ${{cb.mps.mps_max_entropy.toFixed(4)}}`],
    ['Conserved <(-1)^{{N_c}}>', cb.camps.fermion_parity_expectation.toFixed(6)],
    ['Clifford gates / moves', `${{cb.camps.num_clifford_gates}} / ${{cb.camps.disentangle_moves}}`],
  ].map(([k, v]) => `<div class="kpi"><div class="k">${{k}}</div><div class="v">${{v}}</div></div>`).join('');

  document.getElementById('camps-table-wrap').innerHTML = `<table>
    <thead><tr><th>Solver</th><th>Energy E_0</th><th>|&Delta;E_0|</th><th>Mean FF S_EE</th><th>Mean FS S_EE</th><th>Mean SF S_EE</th><th>&langle;s_c&middot;S_f&rangle;</th></tr></thead>
    <tbody>
      ${{cb.ed ? `<tr><td>Sector ED (exact)</td><td>${{cb.ed.energy.toFixed(6)}}</td><td>0.00e+00</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>${{cb.ed.mean_local_kondo_singlet.toFixed(5)}}</td></tr>` : ''}}
      <tr><td>Hybrid (12,4,4) CAMPS</td><td>${{cb.camps.energy.toFixed(6)}}</td><td>${{eEd !== null ? Math.abs(cb.camps.energy - eEd).toExponential(2) : '&mdash;'}}</td><td>${{cb.camps.mean_intra_cell_ff_entropy.toFixed(4)}}</td><td>${{cb.camps.mean_intra_cell_fs_entropy.toFixed(4)}}</td><td>${{cb.camps.mean_inter_cell_sf_entropy.toFixed(4)}}</td><td>${{cb.camps.mean_local_kondo_singlet.toFixed(5)}}</td></tr>
      <tr><td>2-Site DMRG (MPS)</td><td>${{cb.mps.energy.toFixed(6)}}</td><td>${{eEd !== null ? Math.abs(cb.mps.energy - eEd).toExponential(2) : '&mdash;'}}</td><td>${{cb.mps.mean_intra_cell_ff_entropy.toFixed(4)}}</td><td>${{cb.mps.mean_intra_cell_fs_entropy.toFixed(4)}}</td><td>${{cb.mps.mean_inter_cell_sf_entropy.toFixed(4)}}</td><td>${{cb.mps.mean_local_kondo_singlet.toFixed(5)}}</td></tr>
    </tbody>
  </table>`;
}}

function renderAll() {{
  renderDoniach();
  renderDoped();
  renderPAM();
  renderCAMPS();
}}

['doniach-slider', 'doped-slider', 'pam-slider'].forEach(id => {{
  const el = document.getElementById(id);
  if (el) el.addEventListener('input', renderAll);
}});
window.addEventListener('resize', renderAll);
renderAll();
</script>
</body>
</html>
"""
