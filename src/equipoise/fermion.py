# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
fermion.py — Sector-Projected Fermionic Exact Diagonalization & 12-Coset Parity-Even
Fermionic Clifford-Augmented Matrix Product States (`FermionicCAMPS`) for Correlated
Electrons and Superconducting Pair-Correlation Diagnostics.

Implements:
  1. Exact Jordan-Wigner symbolic fermion-to-Pauli operator compiler
     (`fermion_monomial_hermitian_pauli_terms`) enforcing canonical anticommutation
     relations `{c_p, c_q^dag} = delta_{pq}`, `{c_p, c_q} = 0` for arbitrary overlapping
     indices and open/periodic boundary conditions without `2^P` matrix allocation.
  2. `FermionicLatticeModel` covering three canonical correlated-fermion families:
     - `'hubbard_1d'`: 1D spinful Hubbard / extended `t-t'-U-V-h_z` chain or ring
       (`L` spatial sites, `P = 2*L` spin-orbitals `(0^, 0v, 1^, 1v, ...)`, canonical
       sector `(N_up, N_down)`).
     - `'hubbard_2d'`: 2-leg ladder / 2D cylinder or open/torus `L_x x L_y` spinful
       Hubbard model (`t` leg hopping, `t_perp` rung hopping, `t'` plaquette diagonal
       hopping, `U`, `V`, `h_z`) with rung-singlet, leg-singlet, rung-leg `d_{x^2-y^2}`
       cross-orientation sign-reversal, on-site `s`-wave, and Luther-Emery spin-gap
       diagnostics.
     - `'tv_chain_1d'`: 1D spinless `t-V-V'` fermion chain or ring (`L` spatial sites,
       `P = L` modes, canonical sector `N_elec`, matching the CAGMPS benchmark of
       Yosprakob, Tu, Okubo, Okunishi & Kim [arXiv:2510.04164]).
  3. Matrix-free canonical sector-projected Lanczos ED (`exact_sector_ed`) scaling up to
     `dim_sector <= 650,000` (e.g. `6 x 2` 2-hole-doped 2D Hubbard ladder in `2^24` Fock
     space with `dim = 627,264`, or `L = 18` spinless `t-V`), cross-checked to machine
     precision against full Jordan-Wigner Pauli tables.
  4. `run_fermionic_camps`: Grassmann-even / `Z_2^F` fermion-parity-preserving 12-coset
     Clifford-Augmented MPS (`fermionic_camps`), `U(1)_N` number-conserving 4-coset CAMPS
     (`fermionic_camps_u1`), and standard 2-site DMRG (`fermionic_mps`), evaluating exact
     unpenalized `H^2` variance, particle-number variance `Var(N)`, global fermion parity
     `<(-1)^N>`, `TV = 0` magic `M_2`, and Wick-subtracted connected superconducting pair
     correlations `P_alpha^{conn}(r)` in polynomial `O(L^2 * chi^3)` time.
"""

from __future__ import annotations

from itertools import combinations
import math
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .camps import (
    CL2_PARITY_EVEN_FERMION_COSETS,
    CL2_U1_NUMBER_CONSERVING_COSETS,
    CliffordAugmentedMPS,
    PauliSumTable,
)
from .jkgamma import (
    _PAULI_MUL_G,
    build_pauli_table_squared,
    deduplicate_pauli_terms,
    stabilizer_renyi_entropy_exact_statevector,
    stabilizer_renyi_entropy_mps_markov,
)
from .stm import stm_check_stopped, stm_publish_krylov_step
from .units import SpecificationNotes


def _mul_complex_pauli_dicts(
    a: Dict[Tuple[bytes, bytes], complex],
    b: Dict[Tuple[bytes, bytes], complex],
    num_qubits: int,
) -> Dict[Tuple[bytes, bytes], complex]:
    """Multiplies two linear combinations of P-qubit Pauli strings symbolically."""
    out: Dict[Tuple[bytes, bytes], complex] = {}
    for (xa_b, za_b), ca in a.items():
        if abs(ca) < 1e-16:
            continue
        xa = np.frombuffer(xa_b, dtype=np.uint8)
        za = np.frombuffer(za_b, dtype=np.uint8)
        code_a = xa | (za << 1)
        for (xb_b, zb_b), cb in b.items():
            if abs(cb) < 1e-16:
                continue
            xb = np.frombuffer(xb_b, dtype=np.uint8)
            zb = np.frombuffer(zb_b, dtype=np.uint8)
            code_b = xb | (zb << 1)
            g_sum = int(np.sum(_PAULI_MUL_G[code_a, code_b])) & 3
            phase = (1.0, 1.0j, -1.0, -1.0j)[g_sum]
            xc = (xa ^ xb).tobytes()
            zc = (za ^ zb).tobytes()
            key = (xc, zc)
            val = out.get(key, 0.0j) + ca * cb * phase
            if abs(val) < 1e-15:
                out.pop(key, None)
            else:
                out[key] = val
    _ = num_qubits
    return out


def _single_fermion_pauli_dict(num_qubits: int, mode: int, is_creation: bool) -> Dict[Tuple[bytes, bytes], complex]:
    """
    Returns Jordan-Wigner Pauli representation of `c_mode^dag` (`is_creation=True`) or `c_mode`:
      `c_q^dag = Z_0 ... Z_{q-1} * 0.5 * (X_q - i Y_q)`
      `c_q     = Z_0 ... Z_{q-1} * 0.5 * (X_q + i Y_q)`
    with `|0> <-> n_q = 0 (Z_q = +1)` and `|1> <-> n_q = 1 (Z_q = -1)`.
    """
    q = int(mode)
    x1 = np.zeros(num_qubits, dtype=np.uint8)
    z1 = np.zeros(num_qubits, dtype=np.uint8)
    z1[:q] = 1
    x1[q] = 1

    x2 = x1.copy()
    z2 = z1.copy()
    z2[q] = 1  # (x=1, z=1) -> Y_q

    return {
        (x1.tobytes(), z1.tobytes()): 0.5 + 0.0j,
        (x2.tobytes(), z2.tobytes()): (-0.5j if is_creation else +0.5j),
    }


def fermion_monomial_hermitian_pauli_terms(
    num_qubits: int,
    ops: Sequence[Tuple[int, bool]],
    coeff: float = 1.0,
) -> Tuple[float, List[Tuple[float, List[Tuple[int, str]]]]]:
    """
    Expands the Hermitian operator `coeff * 0.5 * (O + O^dag)` where `O = prod_{(q, is_dag) in ops} c_q^{(dag)}`
    into `(identity_const_shift, [(weight, [(q, 'x'|'y'|'z'), ...]), ...])`.
    Handles arbitrary coinciding mode indices and Jordan-Wigner parity strings automatically.
    """
    id_key = (bytes(num_qubits), bytes(num_qubits))
    acc: Dict[Tuple[bytes, bytes], complex] = {id_key: 1.0 + 0.0j}
    for mode, is_dag in ops:
        f_op = _single_fermion_pauli_dict(num_qubits, int(mode), bool(is_dag))
        acc = _mul_complex_pauli_dicts(acc, f_op, num_qubits)

    # Since every Pauli string P_m is Hermitian, 0.5 * (sum c_m P_m + (sum c_m P_m)^dag) = sum Re(c_m) P_m!
    c0 = 0.0
    terms: List[Tuple[float, List[Tuple[int, str]]]] = []
    for (xb, zb), cv in acc.items():
        w = float(coeff) * float(np.real(cv))
        if abs(w) < 1e-14:
            continue
        if xb == id_key[0] and zb == id_key[1]:
            c0 += w
            continue
        xa = np.frombuffer(xb, dtype=np.uint8)
        za = np.frombuffer(zb, dtype=np.uint8)
        p_list: List[Tuple[int, str]] = []
        for q in range(num_qubits):
            x_bit = int(xa[q])
            z_bit = int(za[q])
            if x_bit and z_bit:
                p_list.append((q, "y"))
            elif x_bit:
                p_list.append((q, "x"))
            elif z_bit:
                p_list.append((q, "z"))
        terms.append((w, p_list))
    return c0, terms


def _lanczos_hermitian_sector(
    matvec_fn,
    dim: int,
    *,
    compute_gap: bool = True,
    max_iter: int = 200,
    tol: float = 1e-12,
    seed: int = 42,
    return_diagnostics: bool = False,
) -> Tuple[Any, ...]:
    """Thick-restart reorthogonalized Lanczos + 2x2 Rayleigh-Ritz gap solver on a canonical fermion sector."""
    if dim <= 0:
        raise ValueError("Sector Hilbert space dimension must be >= 1")
    if dim == 1:
        v1 = np.array([1.0 + 0.0j], dtype=np.complex128)
        e0 = float(np.real(np.vdot(v1, matvec_fn(v1))))
        if return_diagnostics:
            return e0, None, v1, 0.0, True, 1
        return e0, None, v1
    if dim <= 256:
        eye = np.eye(dim, dtype=np.complex128)
        h_mat = np.column_stack([matvec_fn(eye[:, c]) for c in range(dim)])
        h_mat = 0.5 * (h_mat + h_mat.conj().T)
        ev, ec = np.linalg.eigh(h_mat)
        e0 = float(ev[0])
        gap = float(max(0.0, ev[1] - ev[0])) if (compute_gap and dim >= 2) else None
        if return_diagnostics:
            return e0, gap, ec[:, 0].copy(), 0.0, True, dim
        return e0, gap, ec[:, 0].copy()

    max_matvecs = max(2000, int(max_iter) * 10)

    def run_pass(v_start: np.ndarray, orth_to: np.ndarray | None = None) -> Tuple[float, np.ndarray, bool, int]:
        v0 = v_start.copy()
        if orth_to is not None:
            v0 -= np.vdot(orth_to, v0) * orth_to
        v0 /= float(np.linalg.norm(v0))
        eff_dim = dim - (1 if orth_to is not None else 0)
        m_chunk = min(max(60, min(int(max_iter), 120)), eff_dim)
        k_keep = min(12, max(2, m_chunk // 4))
        V = np.zeros((m_chunk, dim), dtype=np.complex128)
        T = np.zeros((m_chunk, m_chunk), dtype=np.complex128)
        V[0] = v0
        j_start = 0
        total_mv = 0
        prev_e = float("inf")
        converged_pass = False
        best_e = float("inf")
        best_psi = v0.copy()

        while total_mv < max_matvecs:
            k_used = m_chunk
            last_bj = 0.0
            for j in range(j_start, m_chunk):
                if (total_mv & 7) == 0:
                    stm_check_stopped()
                w = matvec_fn(V[j])
                total_mv += 1
                if orth_to is not None:
                    w -= np.vdot(orth_to, w) * orth_to
                # Full two-pass Gram-Schmidt orthogonalization against V[:j+1]
                ov1 = V[: j + 1].conj() @ w
                w -= ov1 @ V[: j + 1]
                ov2 = V[: j + 1].conj() @ w
                w -= ov2 @ V[: j + 1]
                ov_tot = ov1 + ov2
                T[: j + 1, j] = ov_tot
                T[j, : j + 1] = np.conj(ov_tot)
                T[j, j] = float(np.real(T[j, j]))
                if orth_to is not None:
                    w -= np.vdot(orth_to, w) * orth_to
                bj = float(np.linalg.norm(w))
                last_bj = bj
                if (j >= max(10, j_start + 5) and (j - j_start) % 5 == 0) or bj < 1e-13 or j == m_chunk - 1 or total_mv >= max_matvecs:
                    t_sub = 0.5 * (T[: j + 1, : j + 1] + T[: j + 1, : j + 1].conj().T)
                    te, tv = np.linalg.eigh(t_sub)
                    cur_e = float(te[0])
                    res = bj * abs(complex(tv[j, 0]))
                    if orth_to is None:
                        stm_publish_krylov_step(
                            sector_dim=dim,
                            lanczos_iter=total_mv,
                            max_iter=max_matvecs,
                            ritz_energy_per_spin=cur_e,
                            residual_norm=res,
                        )
                    if bj < 1e-13 or (res < tol and abs(cur_e - prev_e) < max(tol, 1e-11)):
                        k_used = j + 1
                        best_e = cur_e
                        best_psi = tv[:, 0] @ V[:k_used]
                        best_psi /= float(np.linalg.norm(best_psi))
                        converged_pass = True
                        break
                    prev_e = cur_e
                    if total_mv >= max_matvecs:
                        k_used = j + 1
                        best_e = cur_e
                        best_psi = tv[:, 0] @ V[:k_used]
                        best_psi /= float(np.linalg.norm(best_psi))
                        break
                if j + 1 < m_chunk:
                    T[j, j + 1] = bj
                    T[j + 1, j] = bj
                    V[j + 1] = w / bj
            if converged_pass or total_mv >= max_matvecs or last_bj < 1e-13 or m_chunk >= eff_dim:
                if not converged_pass:
                    t_sub = 0.5 * (T[:k_used, :k_used] + T[:k_used, :k_used].conj().T)
                    te, tv = np.linalg.eigh(t_sub)
                    best_e = float(te[0])
                    best_psi = tv[:, 0] @ V[:k_used]
                    best_psi /= float(np.linalg.norm(best_psi))
                    if m_chunk >= eff_dim or last_bj < 1e-13:
                        converged_pass = True
                break
            # Thick restart: keep lowest k_keep Ritz vectors + normalized residual vector
            t_sub = 0.5 * (T[:m_chunk, :m_chunk] + T[:m_chunk, :m_chunk].conj().T)
            te, tv = np.linalg.eigh(t_sub)
            kk = min(k_keep, m_chunk - 2)
            V_keep = tv[:, :kk].T @ V[:m_chunk]
            # Re-orthonormalize V_keep via QR-like Gram-Schmidt for numerical safety
            for r in range(kk):
                for p in range(r):
                    V_keep[r] -= np.vdot(V_keep[p], V_keep[r]) * V_keep[p]
                V_keep[r] /= float(np.linalg.norm(V_keep[r]))
            V[:kk] = V_keep
            v_next = w / last_bj
            if orth_to is not None:
                v_next -= np.vdot(orth_to, v_next) * orth_to
            ov_n = V[:kk].conj() @ v_next
            v_next -= ov_n @ V[:kk]
            n_vn = float(np.linalg.norm(v_next))
            if n_vn < 1e-13:
                best_e = float(te[0])
                best_psi = V[0].copy()
                converged_pass = True
                break
            V[kk] = v_next / n_vn
            T.fill(0.0)
            for r in range(kk):
                T[r, r] = float(te[r])
            j_start = kk
        return best_e, best_psi, converged_pass, total_mv

    rng = np.random.default_rng(seed)
    v_init0 = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    e0, psi0, conv0, mv0 = run_pass(v_init0)
    total_mv = mv0
    if not compute_gap:
        h0 = matvec_fn(psi0)
        e0_exact = float(np.real(np.vdot(psi0, h0)))
        r0 = h0 - e0_exact * psi0
        var0 = max(0.0, float(np.real(np.vdot(r0, r0))))
        conv_all = bool(conv0 and var0 <= max(1e-10, 1e-8 * max(1.0, e0_exact * e0_exact)))
        if return_diagnostics:
            return e0_exact, None, psi0, var0, conv_all, total_mv
        return e0_exact, None, psi0

    v_init1 = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    _, psi1, conv1, mv1 = run_pass(v_init1, orth_to=psi0)
    total_mv += mv1
    psi1 -= np.vdot(psi0, psi1) * psi0
    n1 = float(np.linalg.norm(psi1))
    if n1 < 1e-13:
        h0 = matvec_fn(psi0)
        e0_exact = float(np.real(np.vdot(psi0, h0)))
        r0 = h0 - e0_exact * psi0
        var0 = max(0.0, float(np.real(np.vdot(r0, r0))))
        conv_all = bool(conv0 and var0 <= max(1e-10, 1e-8 * max(1.0, e0_exact * e0_exact)))
        if return_diagnostics:
            return e0_exact, 0.0, psi0, var0, conv_all, total_mv
        return e0_exact, 0.0, psi0
    psi1 /= n1
    h0 = matvec_fn(psi0)
    h1 = matvec_fn(psi1)
    h_sub = np.array(
        [
            [np.vdot(psi0, h0), np.vdot(psi0, h1)],
            [np.vdot(psi1, h0), np.vdot(psi1, h1)],
        ],
        dtype=np.complex128,
    )
    h_sub = 0.5 * (h_sub + h_sub.conj().T)
    ev2, ec2 = np.linalg.eigh(h_sub)
    psi_best = ec2[0, 0] * psi0 + ec2[1, 0] * psi1
    psi_best /= float(np.linalg.norm(psi_best))
    h_best = ec2[0, 0] * h0 + ec2[1, 0] * h1
    e0_exact = float(np.real(np.vdot(psi_best, h_best)))
    r0 = h_best - e0_exact * psi_best
    var0 = max(0.0, float(np.real(np.vdot(r0, r0))))
    conv_all = bool(conv0 and conv1 and var0 <= max(1e-10, 1e-8 * max(1.0, e0_exact * e0_exact)))
    if return_diagnostics:
        return e0_exact, float(max(0.0, ev2[1] - ev2[0])), psi_best, var0, conv_all, total_mv
    return e0_exact, float(max(0.0, ev2[1] - ev2[0])), psi_best


def _build_spinless_hop_transitions(
    n_sites: int,
    n_part: int,
    hop_bonds: Sequence[Tuple[int, int, float]],
    *,
    vacancy_sites: Sequence[int] = (),
) -> Tuple[np.ndarray, Dict[int, int], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """
    Enumerates the `comb(n_active, n_part)` bitmasks (bit `i` = occupation of site `i`, ordered
    `0 .. n_sites-1`, excluding `vacancy_sites`) and precomputes vectorized index/sign arrays for all hopping bonds.
    """
    vac_set = {int(v) for v in (vacancy_sites or ())}
    free_sites = [i for i in range(n_sites) if i not in vac_set]
    masks = np.array(
        [sum(1 << idx for idx in comb) for comb in combinations(free_sites, n_part)],
        dtype=np.int64,
    )
    mask_to_idx: Dict[int, int] = {int(m): idx for idx, m in enumerate(masks)}

    transitions: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i_raw, j_raw, amp in hop_bonds:
        if abs(amp) < 1e-15 or i_raw == j_raw or int(i_raw) in vac_set or int(j_raw) in vac_set:
            continue
        p, q = (int(i_raw), int(j_raw)) if i_raw < j_raw else (int(j_raw), int(i_raw))
        bit_p = 1 << p
        bit_q = 1 << q
        between_mask = ((1 << q) - 1) ^ ((1 << (p + 1)) - 1)
        # Valid when exactly one of (p, q) is occupied
        xor_pq = ((masks & bit_p) != 0) ^ ((masks & bit_q) != 0)
        src_idx = np.flatnonzero(xor_pq).astype(np.int64)
        if len(src_idx) == 0:
            continue
        src_m = masks[src_idx]
        dst_m = src_m ^ (bit_p | bit_q)
        dst_idx = np.array([mask_to_idx[int(dm)] for dm in dst_m], dtype=np.int64)
        # Jordan-Wigner parity of occupied sites strictly between p and q
        n_between = np.bitwise_count((src_m & between_mask).astype(np.uint64)) & 1
        signs = np.where(n_between == 1, -float(amp), float(amp))
        transitions.append((src_idx, dst_idx, signs))

    return masks, mask_to_idx, transitions


class FermionicLatticeModel(SpecificationNotes):
    """
    Unified 1D & 2D ladder/cylinder strongly correlated fermionic lattice model
    (`hubbard_1d`, `hubbard_2d`, or `tv_chain_1d`) providing both exact canonical
    sector-projected Lanczos ED and Jordan-Wigner Pauli tables for 12-coset
    Grassmann-even `FermionicCAMPS` [Yosprakob et al., arXiv:2510.04164].
    """

    MAX_SECTOR_ED_DIM: int = 650_000

    def __init__(
        self,
        family: str = "hubbard_1d",
        n_sites: int = 6,
        *,
        bc: str = "open",
        l1: int | None = None,
        l2: int | None = None,
        bc_x: str | None = None,
        bc_y: str | None = None,
        t: float = 1.0,
        t_perp: float | None = None,
        t_prime: float = 0.0,
        U: float = 4.0,
        V: float = 0.0,
        V_prime: float = 0.0,
        hz: float = 0.0,
        n_up: int | None = None,
        n_down: int | None = None,
        n_elec: int | None = None,
        impurity_site: int | None = None,
        V_imp: float = 0.0,
        vacancy_sites: Sequence[int] = (),
    ):
        fam = family.strip().lower()
        if fam not in ("hubbard_1d", "hubbard_2d", "tv_chain_1d"):
            raise ValueError(f"Unsupported fermionic family {family!r}")

        self.family = fam
        self.is_2d = fam == "hubbard_2d"
        self.spinful = fam in ("hubbard_1d", "hubbard_2d")

        bc_norm = bc.strip().lower()
        if self.is_2d:
            if bc_norm not in ("open", "periodic", "torus", "cylinder", "periodic_x"):
                raise ValueError("For hubbard_2d, bc must be 'open', 'cylinder', 'periodic'/'torus', or 'periodic_x'")
            self.lx = int(l1) if l1 is not None else max(2, int(n_sites) // 2)
            self.ly = int(l2) if l2 is not None else 2
            if self.lx < 2 or self.ly < 2:
                raise ValueError(f"hubbard_2d requires l1 >= 2 and l2 >= 2, got ({self.lx}, {self.ly})")
            self.n_sites = self.lx * self.ly
            bx = bc_x.strip().lower() if bc_x is not None else ("periodic" if bc_norm in ("periodic", "torus", "periodic_x") else "open")
            by = bc_y.strip().lower() if bc_y is not None else ("periodic" if bc_norm in ("periodic", "torus", "cylinder") else "open")
            if bx not in ("open", "periodic") or by not in ("open", "periodic"):
                raise ValueError(f"bc_x and bc_y must be 'open' or 'periodic', got ({bx!r}, {by!r})")
            self.bc_x = bx
            self.bc_y = by
            self.periodic_x = bx == "periodic"
            self.periodic_y = by == "periodic"
            if self.periodic_x and self.periodic_y:
                self.bc = "periodic"
            elif self.periodic_y:
                self.bc = "cylinder"
            elif self.periodic_x:
                self.bc = "periodic_x"
            else:
                self.bc = "open"
        else:
            if n_sites < 2:
                raise ValueError("n_sites must be >= 2")
            if bc_norm not in ("open", "periodic"):
                raise ValueError("bc must be 'open' or 'periodic'")
            self.lx = int(n_sites)
            self.ly = 1
            self.n_sites = int(n_sites)
            self.bc = bc_norm
            self.bc_x = bc_norm
            self.bc_y = "open"
            self.periodic_x = bc_norm == "periodic"
            self.periodic_y = False

        self.P = 2 * self.n_sites if self.spinful else self.n_sites
        self.t = float(t)
        if self.is_2d:
            self.t_perp = float(self.t if (t_perp is None or math.isnan(float(t_perp))) else t_perp)
        else:
            self.t_perp = 0.0
        self.t_prime = float(t_prime)
        self.U = float(U) if self.spinful else 0.0
        self.V = float(V)
        self.V_prime = float(V_prime)
        self.hz = float(hz) if self.spinful else 0.0
        self.impurity_site = None if impurity_site is None else int(impurity_site)
        if self.impurity_site is not None and not (0 <= self.impurity_site < self.n_sites):
            raise ValueError(f"impurity_site {self.impurity_site} out of range [0, {self.n_sites})")
        self.V_imp = float(V_imp)
        vac_clean = sorted({int(v) for v in (vacancy_sites or ())})
        for v_s in vac_clean:
            if not (0 <= v_s < self.n_sites):
                raise ValueError(f"vacancy site {v_s} out of range [0, {self.n_sites})")
        self.vacancy_sites: Tuple[int, ...] = tuple(vac_clean)
        n_active = self.n_sites - len(self.vacancy_sites)
        if n_active < 1:
            raise ValueError("Cannot remove all sites as vacancy_sites.")

        if self.n_sites > 62:
            raise ValueError(f"n_sites={self.n_sites} exceeds 62-orbital bitmask limit for FermionicLatticeModel.")
        if self.spinful:
            if n_up is not None and n_down is not None:
                self.n_up = int(n_up)
                self.n_down = int(n_down)
                if n_elec is not None and int(n_elec) != self.n_up + self.n_down:
                    raise ValueError(
                        f"Inconsistent particle counts: n_up={self.n_up}, n_down={self.n_down}, n_elec={n_elec}."
                    )
            elif n_up is not None and n_elec is not None:
                self.n_up = int(n_up)
                self.n_down = int(n_elec) - self.n_up
            elif n_down is not None and n_elec is not None:
                self.n_down = int(n_down)
                self.n_up = int(n_elec) - self.n_down
            elif n_up is not None or n_down is not None:
                raise ValueError(
                    "Partial spin-sector specification (only n_up or only n_down without n_elec) is ambiguous; "
                    "specify both n_up and n_down, or pair with n_elec."
                )
            elif n_elec is not None:
                ne = int(n_elec)
                self.n_up = (ne + 1) // 2
                self.n_down = ne // 2
            else:
                self.n_up = n_active // 2
                self.n_down = n_active // 2
            if not (0 <= self.n_up <= n_active and 0 <= self.n_down <= n_active):
                raise ValueError(f"Invalid (n_up, n_down)=({self.n_up}, {self.n_down}) for n_active_sites={n_active}")
            self.n_elec = self.n_up + self.n_down
        else:
            if n_up is not None or n_down is not None:
                raise ValueError(
                    "n_up and n_down are not valid for spinless tv_chain_1d; specify n_elec instead."
                )
            self.n_elec = int(n_active // 2 if n_elec is None else n_elec)
            if not (0 <= self.n_elec <= n_active):
                raise ValueError(f"Invalid n_elec={self.n_elec} for n_active_sites={n_active}")
            self.n_up = self.n_elec
            self.n_down = 0

        # Duck-typing attributes for CliffordAugmentedMPS
        self.l1 = self.P
        self.l2 = 1
        self.jx = abs(self.t) if abs(self.t) > 0 else 1.0
        self.jy = self.jx
        self.jz = max(abs(self.U), abs(self.V), 1.0)
        self.hx = 0.0
        self.hy = 0.0
        self.hz_eff = self.hz
        self.allow_lieb_warmup = False
        self.plaquettes: List[List[Tuple[int, str]]] = []

        self._phys_cache: Tuple[float, PauliSumTable] | None = None
        self._corr_cache: Dict[str, Any] | None = None

    @property
    def n_remaining_sites(self) -> int:
        """Sites that can hold an electron; energies, doping and double occupancy per site count only these."""
        return self.n_sites - len(self.vacancy_sites)

    @property
    def sector_dimension(self) -> int:
        n_act = self.n_remaining_sites
        if self.spinful:
            return math.comb(n_act, self.n_up) * math.comb(n_act, self.n_down)
        return math.comb(n_act, self.n_elec)

    @property
    def hole_doping(self) -> float:
        """Hole doping `delta` relative to half-filling (`1` fermion/site for Hubbard, `0.5` for spinless `t-V`)."""
        if self.spinful:
            return 1.0 - (self.n_elec / float(self.n_remaining_sites))
        return 0.5 - (self.n_elec / float(self.n_remaining_sites))

    @property
    def target_fermion_parity(self) -> int:
        return -1 if (self.n_elec & 1) else 1

    def site_index(self, x: int, y: int = 0) -> int:
        """Maps 2D lattice coordinate `(x, y)` to rung-major 1D spatial site index `x * ly + y`."""
        return int(x) * self.ly + int(y)

    def leg_bonds(self) -> List[Tuple[int, int]]:
        """Nearest-neighbor bonds along the longitudinal `x` (leg) axis (hopping `t`, interaction `V`)."""
        if not self.is_2d:
            return self.nn_bonds()
        x_lim = self.lx if (self.periodic_x and self.lx >= 3) else (self.lx - 1)
        bonds: List[Tuple[int, int]] = []
        for x in range(x_lim):
            xn = (x + 1) % self.lx
            for y in range(self.ly):
                bonds.append((x * self.ly + y, xn * self.ly + y))
        return bonds

    def rung_bonds(self) -> List[Tuple[int, int]]:
        """Nearest-neighbor bonds along the transverse `y` (rung) axis (hopping `t_perp`, interaction `V`)."""
        if not self.is_2d:
            return []
        y_lim = self.ly if (self.periodic_y and self.ly >= 3) else (self.ly - 1)
        bonds: List[Tuple[int, int]] = []
        for x in range(self.lx):
            for y in range(y_lim):
                yn = (y + 1) % self.ly
                bonds.append((x * self.ly + y, x * self.ly + yn))
        return bonds

    def nn_bonds(self) -> List[Tuple[int, int]]:
        if self.is_2d:
            return self.leg_bonds() + self.rung_bonds()
        L = self.n_sites
        bonds = [(i, i + 1) for i in range(L - 1)]
        if self.bc == "periodic" and L >= 3:
            bonds.append((L - 1, 0))
        return bonds

    def nnn_bonds(self) -> List[Tuple[int, int]]:
        if self.is_2d:
            x_lim = self.lx if (self.periodic_x and self.lx >= 3) else (self.lx - 1)
            y_lim = self.ly if (self.periodic_y and self.ly >= 3) else (self.ly - 1)
            diag_bonds: List[Tuple[int, int]] = []
            for x in range(x_lim):
                xn = (x + 1) % self.lx
                for y in range(y_lim):
                    yn = (y + 1) % self.ly
                    diag_bonds.append((x * self.ly + y, xn * self.ly + yn))
                    diag_bonds.append((x * self.ly + yn, xn * self.ly + y))
            return diag_bonds
        L = self.n_sites
        if L < 3:
            return []
        bonds = [(i, i + 2) for i in range(L - 2)]
        if self.bc == "periodic" and (L == 3 or L >= 5):
            bonds.append((L - 2, 0))
            bonds.append((L - 1, 1))
        return bonds

    def _2d_pair_geometry(self) -> Dict[str, Any]:
        """Returns canonical 2D site, rung, leg, and non-overlapping rung-leg cross pair lists by column distance `r`."""
        lx, ly = self.lx, self.ly
        per_x = self.periodic_x and lx >= 3
        y_lim = ly if (self.periodic_y and ly >= 3) else (ly - 1)
        x_lim = lx if per_x else (lx - 1)

        max_rx = (lx // 2) + 1 if per_x else lx
        site_pairs: Dict[int, List[Tuple[int, int]]] = {}
        rung_pairs: Dict[int, List[Tuple[Tuple[int, int], Tuple[int, int]]]] = {}
        for r in range(max_rx):
            x0_lim = lx if per_x else (lx - r)
            s_list: List[Tuple[int, int]] = []
            r_list: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
            for x0 in range(x0_lim):
                x1 = (x0 + r) % lx
                for y in range(ly):
                    s_list.append((x0 * ly + y, x1 * ly + y))
                for y in range(y_lim):
                    yn = (y + 1) % ly
                    r_list.append(((x0 * ly + y, x0 * ly + yn), (x1 * ly + y, x1 * ly + yn)))
            site_pairs[r] = s_list
            rung_pairs[r] = r_list

        max_r_leg = (x_lim // 2) + 1 if (per_x and x_lim >= 3) else x_lim
        leg_pairs: Dict[int, List[Tuple[Tuple[int, int], Tuple[int, int]]]] = {}
        for r in range(max_r_leg):
            xb_lim = x_lim if per_x else (x_lim - r)
            l_list: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
            for x0 in range(xb_lim):
                x1 = (x0 + r) % lx
                x0n = (x0 + 1) % lx
                x1n = (x1 + 1) % lx
                for y in range(ly):
                    l_list.append(((x0 * ly + y, x0n * ly + y), (x1 * ly + y, x1n * ly + y)))
            leg_pairs[r] = l_list

        # Strictly non-overlapping rung <-> leg cross-orientation pairs (for d_{x^2 - y^2} sign-reversal check)
        max_rc = min(lx - 2, lx // 2) if per_x else max(0, lx - 2)
        cross_pairs: Dict[int, List[Tuple[Tuple[int, int], Tuple[int, int]]]] = {}
        for r in range(1, max_rc + 1):
            xc_lim = lx if per_x else (lx - 1 - r)
            c_list: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
            for x0 in range(xc_lim):
                for yr in range(y_lim):
                    yrn = (yr + 1) % ly
                    co_legs = (yr,) if yr == yrn else (yr, yrn)
                    # Forward: rung at column x0 -> leg starting at column (x0 + r)
                    xl = (x0 + r) % lx
                    xln = (xl + 1) % lx
                    b_rung_0 = (x0 * ly + yr, x0 * ly + yrn)
                    for yl in co_legs:
                        c_list.append((b_rung_0, (xl * ly + yl, xln * ly + yl)))
                    # Reflected: leg starting at column x0 -> rung at column (x0 + 1 + r)
                    x0n = (x0 + 1) % lx
                    xr = (x0 + 1 + r) % lx
                    b_rung_r = (xr * ly + yr, xr * ly + yrn)
                    for yl in co_legs:
                        c_list.append(((x0 * ly + yl, x0n * ly + yl), b_rung_r))
            cross_pairs[r] = c_list

        return {
            "site_pairs": site_pairs,
            "rung_pairs": rung_pairs,
            "leg_pairs": leg_pairs,
            "cross_pairs": cross_pairs,
        }

    def physical_hamiltonian_pauli_table(self) -> Tuple[float, PauliSumTable]:
        """
        Constructs `(const_shift, H_phys_offdiag)` such that `H_phys = const_shift * I + H_phys_offdiag`
        under site-interleaved Jordan-Wigner mapping (`q = 2*i + sigma` for Hubbard, `q = i` for `t-V`).
        """
        if self._phys_cache is not None:
            return self._phys_cache[0], self._phys_cache[1].copy()

        c0 = 0.0
        terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        vac_set = set(self.vacancy_sites)

        if self.spinful:
            hop_list: List[Tuple[int, int, float]] = []
            if self.is_2d:
                if abs(self.t) > 1e-15:
                    for i, j in self.leg_bonds():
                        if i not in vac_set and j not in vac_set:
                            hop_list.append((i, j, self.t))
                if abs(self.t_perp) > 1e-15:
                    for i, j in self.rung_bonds():
                        if i not in vac_set and j not in vac_set:
                            hop_list.append((i, j, self.t_perp))
            else:
                if abs(self.t) > 1e-15:
                    for i, j in self.nn_bonds():
                        if i not in vac_set and j not in vac_set:
                            hop_list.append((i, j, self.t))

            for i, j, t_amp in hop_list:
                for s in (0, 1):
                    dc, dt = fermion_monomial_hermitian_pauli_terms(
                        self.P, [(2 * i + s, True), (2 * j + s, False)], coeff=-2.0 * t_amp
                    )
                    c0 += dc
                    terms.extend(dt)

            if abs(self.V) > 1e-15:
                for i, j in self.nn_bonds():
                    # V * (n_{i,up} + n_{i,dn}) * (n_{j,up} + n_{j,dn}), n_q = 0.5 * (I - Z_q)
                    for sa in (0, 1):
                        for sb in (0, 1):
                            qa, qb = 2 * i + sa, 2 * j + sb
                            c0 += 0.25 * self.V
                            terms.append((-0.25 * self.V, [(qa, "z")]))
                            terms.append((-0.25 * self.V, [(qb, "z")]))
                            terms.append((+0.25 * self.V, [(qa, "z"), (qb, "z")]))

            if abs(self.t_prime) > 1e-15:
                for i, j in self.nnn_bonds():
                    if i in vac_set or j in vac_set:
                        continue
                    for s in (0, 1):
                        dc, dt = fermion_monomial_hermitian_pauli_terms(
                            self.P, [(2 * i + s, True), (2 * j + s, False)], coeff=-2.0 * self.t_prime
                        )
                        c0 += dc
                        terms.extend(dt)

            if abs(self.V_prime) > 1e-15:
                for i, j in self.nnn_bonds():
                    for sa in (0, 1):
                        for sb in (0, 1):
                            qa, qb = 2 * i + sa, 2 * j + sb
                            c0 += 0.25 * self.V_prime
                            terms.append((-0.25 * self.V_prime, [(qa, "z")]))
                            terms.append((-0.25 * self.V_prime, [(qb, "z")]))
                            terms.append((+0.25 * self.V_prime, [(qa, "z"), (qb, "z")]))

            if abs(self.U) > 1e-15:
                for i in range(self.n_sites):
                    qu, qd = 2 * i, 2 * i + 1
                    c0 += 0.25 * self.U
                    terms.append((-0.25 * self.U, [(qu, "z")]))
                    terms.append((-0.25 * self.U, [(qd, "z")]))
                    terms.append((+0.25 * self.U, [(qu, "z"), (qd, "z")]))

            if abs(self.hz) > 1e-15:
                # -0.5 * hz * (n_{i,up} - n_{i,dn}) = +0.25 * hz * (Z_{2i} - Z_{2i+1})
                for i in range(self.n_sites):
                    terms.append((+0.25 * self.hz, [(2 * i, "z")]))
                    terms.append((-0.25 * self.hz, [(2 * i + 1, "z")]))

            if self.impurity_site is not None and abs(self.V_imp) > 1e-15:
                # V_imp * (n_{imp,up} + n_{imp,dn}) = V_imp * (1 - 0.5 Z_{2*imp} - 0.5 Z_{2*imp+1})
                imp = int(self.impurity_site)
                c0 += self.V_imp
                terms.append((-0.5 * self.V_imp, [(2 * imp, "z")]))
                terms.append((-0.5 * self.V_imp, [(2 * imp + 1, "z")]))
        else:
            for i, j in self.nn_bonds():
                if abs(self.t) > 1e-15 and i not in vac_set and j not in vac_set:
                    dc, dt = fermion_monomial_hermitian_pauli_terms(
                        self.P, [(i, True), (j, False)], coeff=-2.0 * self.t
                    )
                    c0 += dc
                    terms.extend(dt)
                if abs(self.V) > 1e-15 and i not in vac_set and j not in vac_set:
                    # V * (n_i - 1/2)*(n_j - 1/2) = V * (-0.5 Z_i)*(-0.5 Z_j) = +0.25 * V * Z_i Z_j
                    terms.append((+0.25 * self.V, [(i, "z"), (j, "z")]))

            for i, j in self.nnn_bonds():
                if abs(self.t_prime) > 1e-15 and i not in vac_set and j not in vac_set:
                    dc, dt = fermion_monomial_hermitian_pauli_terms(
                        self.P, [(i, True), (j, False)], coeff=-2.0 * self.t_prime
                    )
                    c0 += dc
                    terms.extend(dt)
                if abs(self.V_prime) > 1e-15 and i not in vac_set and j not in vac_set:
                    terms.append((+0.25 * self.V_prime, [(i, "z"), (j, "z")]))

            if self.impurity_site is not None and abs(self.V_imp) > 1e-15:
                imp = int(self.impurity_site)
                c0 += 0.5 * self.V_imp
                terms.append((-0.5 * self.V_imp, [(imp, "z")]))

        tab = deduplicate_pauli_terms(self.P, terms)
        self._phys_cache = (c0, tab)
        return c0, tab.copy()

    def sector_penalized_pauli_table(self, penalty_scale: float | None = None) -> Tuple[float, PauliSumTable]:
        """
        Adds the exact block-diagonal canonical sector penalty `Lambda * sum_s (N_s - N_s^target)^2`,
        which vanishes identically (`=== 0`) on the target sector while lifting every other sector by `>= +Lambda`.
        """
        c_phys, h_phys = self.physical_hamiltonian_pauli_table()
        lam = (
            float(penalty_scale)
            if penalty_scale is not None
            else max(
                10.0,
                6.0
                * (
                    abs(self.t)
                    + abs(self.t_perp)
                    + abs(self.t_prime)
                    + abs(self.U)
                    + abs(self.V)
                    + abs(self.V_prime)
                    + abs(self.hz)
                    + abs(self.V_imp)
                    + 1.0
                ),
            )
        )

        # Extract raw terms from h_phys + add quadratic Z_q Z_{q'} penalty terms
        terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        sw = h_phys.signed_weights()
        for m in range(h_phys.num_terms):
            ops_m: List[Tuple[int, str]] = []
            for q in range(self.P):
                xb = int(h_phys.x_bits[m, q])
                zb = int(h_phys.z_bits[m, q])
                if xb and zb:
                    ops_m.append((q, "y"))
                elif xb:
                    ops_m.append((q, "x"))
                elif zb:
                    ops_m.append((q, "z"))
            terms.append((float(sw[m]), ops_m))

        c_tot = c_phys
        vac_set = set(self.vacancy_sites)
        free_sites = [i for i in range(self.n_sites) if i not in vac_set]
        if self.spinful:
            groups = [([2 * i for i in free_sites], self.n_up), ([2 * i + 1 for i in free_sites], self.n_down)]
            for v_s in self.vacancy_sites:
                for q_v in (2 * v_s, 2 * v_s + 1):
                    c_tot += 0.5 * lam
                    terms.append((-0.5 * lam, [(q_v, "z")]))
        else:
            groups = [(list(free_sites), self.n_elec)]
            for v_s in self.vacancy_sites:
                c_tot += 0.5 * lam
                terms.append((-0.5 * lam, [(v_s, "z")]))

        for qubits, n_target in groups:
            lg = len(qubits)
            delta = 0.5 * lg - float(n_target)
            # (delta - 0.5 sum_q Z_q)^2 = delta^2 + 0.25*lg - delta * sum_q Z_q + 0.5 * sum_{a<b} Z_a Z_b
            c_tot += lam * (delta * delta + 0.25 * lg)
            for idx_a, qa in enumerate(qubits):
                if abs(delta) > 1e-15:
                    terms.append((-lam * delta, [(qa, "z")]))
                for qb in qubits[idx_a + 1 :]:
                    terms.append((0.5 * lam, [(qa, "z"), (qb, "z")]))

        return c_tot, deduplicate_pauli_terms(self.P, terms)

    def _build_correlation_pauli_catalog(self) -> Dict[str, Any]:
        """
        Builds a single batched `PauliSumTable` evaluating all 1-body `<c_a^dag c_b>`,
        2-body density/spin, and 4-body superconducting pair correlators `<Delta_a^dag(i+r) Delta_a(i)>`
        in one vectorized `O(R * P * chi^3)` pass of `measure_pauli_table`!
        """
        if self._corr_cache is not None:
            return self._corr_cache

        rows_terms: List[List[Tuple[float, List[Tuple[int, str]]]]] = []
        rows_c0: List[float] = []

        def register_hermitian_monomial(ops: Sequence[Tuple[int, bool]], coeff: float = 1.0) -> int:
            c0, t_list = fermion_monomial_hermitian_pauli_terms(self.P, ops, coeff=coeff)
            idx = len(rows_c0)
            rows_c0.append(c0)
            rows_terms.append(t_list)
            return idx

        L = self.n_sites
        catalog: Dict[str, Any] = {"spinful": self.spinful, "L": L}

        if self.spinful:
            # 1. Single-particle Green's function G_sigma(i, j) = Re <c_{i,s}^dag c_{j,s}> (i <= j)
            g_up_idx: Dict[Tuple[int, int], int] = {}
            g_dn_idx: Dict[Tuple[int, int], int] = {}
            for i in range(L):
                for j in range(i, L):
                    g_up_idx[(i, j)] = register_hermitian_monomial([(2 * i, True), (2 * j, False)], coeff=1.0)
                    g_dn_idx[(i, j)] = register_hermitian_monomial([(2 * i + 1, True), (2 * j + 1, False)], coeff=1.0)
            catalog["g_up"] = g_up_idx
            catalog["g_dn"] = g_dn_idx

            def reg_bond_singlet(b_src: Tuple[int, int], b_dst: Tuple[int, int]):
                i0, i1 = b_src
                j0, j1 = b_dst
                sub_t: List[Tuple[float, int]] = [
                    (+0.5, register_hermitian_monomial([(2 * j1, True), (2 * j0 + 1, True), (2 * i0 + 1, False), (2 * i1, False)], 1.0)),
                    (-0.5, register_hermitian_monomial([(2 * j1, True), (2 * j0 + 1, True), (2 * i0, False), (2 * i1 + 1, False)], 1.0)),
                    (-0.5, register_hermitian_monomial([(2 * j1 + 1, True), (2 * j0, True), (2 * i0 + 1, False), (2 * i1, False)], 1.0)),
                    (+0.5, register_hermitian_monomial([(2 * j1 + 1, True), (2 * j0, True), (2 * i0, False), (2 * i1 + 1, False)], 1.0)),
                ]
                return (b_src, b_dst, sub_t)

            def reg_bond_triplet(b_src: Tuple[int, int], b_dst: Tuple[int, int]):
                i0, i1 = b_src
                j0, j1 = b_dst
                idx_tp = register_hermitian_monomial(
                    [(2 * j0, True), (2 * j1, True), (2 * i1, False), (2 * i0, False)],
                    1.0,
                )
                return (b_src, b_dst, idx_tp)

            if self.is_2d:
                geom = self._2d_pair_geometry()
                catalog["geom_2d"] = geom

                swave_pairs_2d: Dict[int, List[Tuple[int, int, int]]] = {}
                for r, s_list in geom["site_pairs"].items():
                    swave_pairs_2d[r] = [
                        (
                            i,
                            j,
                            register_hermitian_monomial(
                                [(2 * j, True), (2 * j + 1, True), (2 * i + 1, False), (2 * i, False)],
                                coeff=1.0,
                            ),
                        )
                        for i, j in s_list
                    ]
                catalog["swave_pairs"] = swave_pairs_2d

                rung_singlet: Dict[int, Any] = {}
                rung_triplet: Dict[int, Any] = {}
                for r, r_list in geom["rung_pairs"].items():
                    rung_singlet[r] = [reg_bond_singlet(bs, bd) for bs, bd in r_list]
                    rung_triplet[r] = [reg_bond_triplet(bs, bd) for bs, bd in r_list]
                catalog["bond_singlet"] = rung_singlet
                catalog["bond_triplet"] = rung_triplet
                catalog["leg_singlet"] = {
                    r: [reg_bond_singlet(bs, bd) for bs, bd in l_list] for r, l_list in geom["leg_pairs"].items()
                }
                catalog["cross_singlet"] = {
                    r: [reg_bond_singlet(bs, bd) for bs, bd in c_list] for r, c_list in geom["cross_pairs"].items()
                }
            else:
                # 2. On-site singlet s-wave pair: Delta_{s,i} = c_{i,dn} c_{i,up}
                swave_pairs: Dict[int, List[Tuple[int, int, int]]] = {}
                max_r_site = (L // 2) + 1 if self.bc == "periodic" else L
                for r in range(max_r_site):
                    entries: List[Tuple[int, int, int]] = []
                    i_max = L if self.bc == "periodic" else (L - r)
                    for i in range(i_max):
                        j = (i + r) % L
                        idx = register_hermitian_monomial(
                            [(2 * j, True), (2 * j + 1, True), (2 * i + 1, False), (2 * i, False)],
                            coeff=1.0,
                        )
                        entries.append((i, j, idx))
                    swave_pairs[r] = entries
                catalog["swave_pairs"] = swave_pairs

                # 3. Nearest-neighbor bond singlet & triplet p-wave (m_s = 0 & up-up)
                bonds = self.nn_bonds()
                nb = len(bonds)
                max_rb = (nb // 2) + 1 if (self.bc == "periodic" and nb >= 3) else nb
                bond_singlet: Dict[int, Any] = {}
                bond_triplet: Dict[int, Any] = {}
                for r in range(max_rb):
                    b_max = nb if self.bc == "periodic" else (nb - r)
                    bond_singlet[r] = [reg_bond_singlet(bonds[b0], bonds[(b0 + r) % nb]) for b0 in range(b_max)]
                    bond_triplet[r] = [reg_bond_triplet(bonds[b0], bonds[(b0 + r) % nb]) for b0 in range(b_max)]
                catalog["bond_singlet"] = bond_singlet
                catalog["bond_triplet"] = bond_triplet

            # 4. Density-density <n_i n_j>, spin <S_i^z S_j^z>, and transverse spin 0.5*<S_i^+ S_j^- + S_i^- S_j^+>
            z1_idx = {q: register_hermitian_monomial([(q, True), (q, False)], 1.0) for q in range(self.P)}
            nn_idx: Dict[Tuple[int, int], int] = {}
            for q1 in range(self.P):
                for q2 in range(q1, self.P):
                    nn_idx[(q1, q2)] = register_hermitian_monomial([(q1, True), (q1, False), (q2, True), (q2, False)], 1.0)
            sxy_idx: Dict[Tuple[int, int], int] = {}
            for i in range(L):
                for j in range(i + 1, L):
                    sxy_idx[(i, j)] = register_hermitian_monomial(
                        [(2 * i, True), (2 * i + 1, False), (2 * j + 1, True), (2 * j, False)],
                        1.0,
                    )
            catalog["n1"] = z1_idx
            catalog["n2"] = nn_idx
            catalog["sxy"] = sxy_idx
        else:
            # Spinless 1D t-V model
            g_idx: Dict[Tuple[int, int], int] = {}
            for i in range(L):
                for j in range(i, L):
                    g_idx[(i, j)] = register_hermitian_monomial([(i, True), (j, False)], 1.0)
            catalog["g"] = g_idx

            bonds = self.nn_bonds()
            nb = len(bonds)
            max_rb = (nb // 2) + 1 if (self.bc == "periodic" and nb >= 3) else nb
            pwave_pairs: Dict[int, List[Tuple[Tuple[int, int], Tuple[int, int], int]]] = {}
            for r in range(max_rb):
                pw_list = []
                b_max = nb if self.bc == "periodic" else (nb - r)
                for b0 in range(b_max):
                    i0, i1 = bonds[b0]
                    j0, j1 = bonds[(b0 + r) % nb]
                    idx_pw = register_hermitian_monomial([(j0, True), (j1, True), (i1, False), (i0, False)], 1.0)
                    pw_list.append(((i0, i1), (j0, j1), idx_pw))
                pwave_pairs[r] = pw_list
            catalog["pwave_pairs"] = pwave_pairs

            n1_idx = {i: register_hermitian_monomial([(i, True), (i, False)], 1.0) for i in range(L)}
            n2_idx: Dict[Tuple[int, int], int] = {}
            for i in range(L):
                for j in range(i, L):
                    n2_idx[(i, j)] = register_hermitian_monomial([(i, True), (i, False), (j, True), (j, False)], 1.0)
            catalog["n1"] = n1_idx
            catalog["n2"] = n2_idx

        # Deduplicate unique non-identity Pauli strings across all registered rows for 1-shot evaluation
        unique_map: Dict[Tuple[bytes, bytes], int] = {}
        u_x: List[np.ndarray] = []
        u_z: List[np.ndarray] = []
        row_decompositions: List[List[Tuple[int, float]]] = []
        for t_list in rows_terms:
            decomp: List[Tuple[int, float]] = []
            for w, p_ops in t_list:
                xv = np.zeros(self.P, dtype=np.uint8)
                zv = np.zeros(self.P, dtype=np.uint8)
                for q, ch in p_ops:
                    if ch == "x":
                        xv[q] = 1
                    elif ch == "z":
                        zv[q] = 1
                    else:
                        xv[q] = 1
                        zv[q] = 1
                key = (xv.tobytes(), zv.tobytes())
                if key not in unique_map:
                    unique_map[key] = len(u_x)
                    u_x.append(xv)
                    u_z.append(zv)
                decomp.append((unique_map[key], float(w)))
            row_decompositions.append(decomp)

        m_u = len(u_x)
        if m_u > 0:
            batched_tab = PauliSumTable(
                self.P,
                np.stack(u_x, axis=0),
                np.stack(u_z, axis=0),
                np.zeros(m_u, dtype=np.uint8),
                np.ones(m_u, dtype=np.float64),
            )
        else:
            batched_tab = PauliSumTable.from_terms(self.P, [])

        catalog["rows_c0"] = np.array(rows_c0, dtype=np.float64)
        catalog["row_decompositions"] = row_decompositions
        catalog["batched_pauli_table"] = batched_tab
        self._corr_cache = catalog
        return catalog

    def _assemble_correlations_from_row_expectations(self, row_vals: np.ndarray) -> Dict[str, Any]:
        """Computes raw and Wick-subtracted connected pair, density, and spin correlation profiles."""
        cat = self._build_correlation_pauli_catalog()
        L = self.n_sites

        def n2_val(q1: int, q2: int) -> float:
            a, b = (q1, q2) if q1 <= q2 else (q2, q1)
            return float(row_vals[cat["n2"][(a, b)]])

        if self.spinful:
            def g_up(i: int, j: int) -> float:
                a, b = (i, j) if i <= j else (j, i)
                return float(row_vals[cat["g_up"][(a, b)]])

            def g_dn(i: int, j: int) -> float:
                a, b = (i, j) if i <= j else (j, i)
                return float(row_vals[cat["g_dn"][(a, b)]])

            n_up_sites = [float(row_vals[cat["n1"][2 * i]]) for i in range(L)]
            n_dn_sites = [float(row_vals[cat["n1"][2 * i + 1]]) for i in range(L)]
            local_density = [n_up_sites[i] + n_dn_sites[i] for i in range(L)]
            dbl_sites = [float(n2_val(2 * i, 2 * i + 1)) for i in range(L)]
            local_s2 = [0.75 * (local_density[i] - 2.0 * dbl_sites[i]) for i in range(L)]
            n_up_tot = float(sum(n_up_sites))
            n_dn_tot = float(sum(n_dn_sites))
            n_tot = n_up_tot + n_dn_tot
            n_tot_sq = 0.0
            for q1 in range(self.P):
                for q2 in range(self.P):
                    n_tot_sq += n2_val(q1, q2)
            var_n = max(0.0, n_tot_sq - n_tot * n_tot)
            double_occ = float(sum(dbl_sites)) / float(self.n_remaining_sites)

            # 1. On-site singlet s-wave pair correlations (raw & connected)
            sw_r = sorted(cat["swave_pairs"].keys())
            sw_raw: List[float] = []
            sw_conn: List[float] = []
            for r in sw_r:
                raw_acc = []
                conn_acc = []
                for i, j, idx in cat["swave_pairs"][r]:
                    rv = float(row_vals[idx])
                    # Disconnected Wick product: <c_{j,up}^dag c_{i,up}> * <c_{j,dn}^dag c_{i,dn}>
                    disc = g_up(j, i) * g_dn(j, i)
                    raw_acc.append(rv)
                    conn_acc.append(rv - disc)
                sw_raw.append(float(np.mean(raw_acc)))
                sw_conn.append(float(np.mean(conn_acc)))

            def eval_singlet_map(pair_map: Dict[int, Any]) -> Tuple[List[int], List[float], List[float]]:
                dists = sorted(pair_map.keys())
                raw_out: List[float] = []
                conn_out: List[float] = []
                for r in dists:
                    ra, ca = [], []
                    for (i0, i1), (j0, j1), sub_t in pair_map[r]:
                        rv = sum(w * float(row_vals[idx]) for w, idx in sub_t)
                        disc = 0.5 * (
                            g_up(j1, i1) * g_dn(j0, i0)
                            + g_dn(j1, i0) * g_up(j0, i1)
                            + g_up(j1, i0) * g_dn(j0, i1)
                            + g_dn(j1, i1) * g_up(j0, i0)
                        )
                        ra.append(rv)
                        ca.append(rv - disc)
                    raw_out.append(float(np.mean(ra)) if ra else 0.0)
                    conn_out.append(float(np.mean(ca)) if ca else 0.0)
                return dists, raw_out, conn_out

            # 2. Bond singlet & triplet p-wave pair correlations (raw & connected)
            bs_r, bs_raw, bs_conn = eval_singlet_map(cat["bond_singlet"])
            tp_raw: List[float] = []
            tp_conn: List[float] = []
            for r in bs_r:
                tp_ra, tp_ca = [], []
                for (i0, i1), (j0, j1), idx_tp in cat["bond_triplet"][r]:
                    rv = float(row_vals[idx_tp])
                    disc_tp = g_up(j0, i0) * g_up(j1, i1) - g_up(j0, i1) * g_up(j1, i0)
                    tp_ra.append(rv)
                    tp_ca.append(rv - disc_tp)
                tp_raw.append(float(np.mean(tp_ra)) if tp_ra else 0.0)
                tp_conn.append(float(np.mean(tp_ca)) if tp_ca else 0.0)

            def site_pair_dens_sz(i: int, j: int) -> Tuple[float, float]:
                ni = n_up_sites[i] + n_dn_sites[i]
                nj = n_up_sites[j] + n_dn_sites[j]
                ninj = (
                    n2_val(2 * i, 2 * j)
                    + n2_val(2 * i, 2 * j + 1)
                    + n2_val(2 * i + 1, 2 * j)
                    + n2_val(2 * i + 1, 2 * j + 1)
                )
                sisj = 0.25 * (
                    n2_val(2 * i, 2 * j)
                    - n2_val(2 * i, 2 * j + 1)
                    - n2_val(2 * i + 1, 2 * j)
                    + n2_val(2 * i + 1, 2 * j + 1)
                )
                return ninj - ni * nj, sisj

            # 3. Connected density & spin_zz correlations
            dens_conn: List[float] = []
            spin_zz: List[float] = []
            if self.is_2d:
                site_pairs_2d = cat["geom_2d"]["site_pairs"]
                for r in sw_r:
                    dc_a, sz_a = [], []
                    for i, j in site_pairs_2d[r]:
                        d_ij, s_ij = site_pair_dens_sz(i, j)
                        dc_a.append(d_ij)
                        sz_a.append(s_ij)
                    dens_conn.append(float(np.mean(dc_a)))
                    spin_zz.append(float(np.mean(sz_a)))

                leg_r, leg_raw, leg_conn = eval_singlet_map(cat["leg_singlet"])
                cross_r, cross_raw, cross_conn = eval_singlet_map(cat["cross_singlet"])
                rung_sz_vals = [site_pair_dens_sz(i, j)[1] for i, j in self.rung_bonds()]
                mean_rung_sz = float(np.mean(rung_sz_vals)) if rung_sz_vals else 0.0

                s_sw_nl = float(sum(sw_conn[1:])) if len(sw_conn) > 1 else 0.0
                s_rung_nl = float(sum(bs_conn[1:])) if len(bs_conn) > 1 else 0.0
                s_leg_nl = float(sum(leg_conn[2:])) if len(leg_conn) > 2 else 0.0
                s_cross_nl = float(sum(cross_conn)) if len(cross_conn) > 0 else 0.0
                s_tp_nl = float(sum(tp_conn[1:])) if len(tp_conn) > 1 else 0.0
                is_doped_2d = abs(self.hole_doping) > 1e-6
                has_coupled_rungs = abs(self.t_perp) >= 0.35 * max(1e-9, abs(self.t))
                d_wave_rev = bool(is_doped_2d and has_coupled_rungs and s_rung_nl > 1e-2 and s_cross_nl < -1e-2)

                channels = {
                    "d_wave_rung_singlet": s_rung_nl if d_wave_rev else 0.0,
                    "rung_singlet": s_rung_nl,
                    "rung_leg_cross_singlet": s_cross_nl,
                    "leg_singlet": s_leg_nl,
                    "onsite_singlet_s_wave": s_sw_nl,
                    "rung_triplet_p_wave": s_tp_nl,
                }
                is_nonint = abs(self.U) <= 1e-12 and abs(self.V) <= 1e-12 and abs(self.V_prime) <= 1e-12
                max_conn_2d = max(
                    [0.0]
                    + [abs(x) for x in sw_conn]
                    + [abs(x) for x in bs_conn]
                    + [abs(x) for x in leg_conn]
                    + [abs(x) for x in tp_conn]
                )
                if is_nonint:
                    if max_conn_2d <= 1e-6:
                        dom_ch = "none_free_fermion (non-interacting; connected pair correlations vanish identically)"
                    else:
                        dom_ch = (
                            "none_free_fermion_degenerate (non-interacting open-shell ground state; "
                            "connected pair correlations are non-zero in an individual degenerate eigenstate)"
                        )
                elif not is_doped_2d and self.U > 1e-9 and mean_rung_sz < -0.08 and double_occ < 0.22:
                    dom_ch = "mott_rung_singlet_insulator (half_filled)"
                elif not is_doped_2d and self.U > 1e-9 and double_occ < 0.22 and not has_coupled_rungs:
                    dom_ch = "mott_insulator_decoupled_chains (half_filled)"
                elif not has_coupled_rungs and s_sw_nl <= 5e-3:
                    dom_ch = "weak_rung_coupling"
                elif d_wave_rev and s_rung_nl >= max(s_sw_nl, s_tp_nl, s_leg_nl):
                    dom_ch = "d_wave_rung_singlet"
                else:
                    rung_lbl = "extended_s_wave_rung_singlet" if s_cross_nl > 1e-3 else "short_range_rung_singlet"
                    cand_map = {
                        rung_lbl: s_rung_nl,
                        "leg_bond_singlet": s_leg_nl,
                        "onsite_singlet_s_wave": s_sw_nl,
                        "rung_triplet_p_wave": s_tp_nl,
                    }
                    sorted_c = sorted(cand_map.items(), key=lambda kv: kv[1], reverse=True)
                    dom_ch = sorted_c[0][0]
                    if sorted_c[0][1] <= 5e-3:
                        dom_ch = "none_enhancing (repulsive / normal / Mott-SDW regime)"
                    elif len(sorted_c) > 1 and abs(sorted_c[0][1] - sorted_c[1][1]) <= 1e-9:
                        dom_ch = "degenerate_or_inconclusive"

                vac_set_2d = set(self.vacancy_sites)
                nn_ss_2d = []
                for bi, bj in self.nn_bonds():
                    if bi in vac_set_2d or bj in vac_set_2d:
                        continue
                    _, sz_ij = site_pair_dens_sz(bi, bj)
                    key_sxy = (min(bi, bj), max(bi, bj))
                    sxy_ij = float(row_vals[cat["sxy"][key_sxy]]) if "sxy" in cat and key_sxy in cat["sxy"] else 0.0
                    nn_ss_2d.append(sz_ij + sxy_ij)
                mean_nn_spin_dot_2d = float(np.mean(nn_ss_2d)) if nn_ss_2d else None

                return {
                    "n_up_expectation": n_up_tot,
                    "n_down_expectation": n_dn_tot,
                    "n_elec_expectation": n_tot,
                    "particle_number_variance": var_n,
                    "hole_doping": 1.0 - n_tot / float(self.n_remaining_sites),
                    "double_occupancy": double_occ,
                    "local_density": local_density,
                    "local_s2_profile": local_s2,
                    "mean_rung_sz_corr": mean_rung_sz,
                    "mean_nn_spin_dot": mean_nn_spin_dot_2d,
                    "pair_distances": sw_r,
                    "density_distances": sw_r,
                    "pair_swave_raw": sw_raw,
                    "pair_swave_conn": sw_conn,
                    "bond_pair_distances": bs_r,
                    "pair_rung_singlet_raw": bs_raw,
                    "pair_rung_singlet_conn": bs_conn,
                    "pair_bond_singlet_raw": bs_raw,
                    "pair_bond_singlet_conn": bs_conn,
                    "leg_pair_distances": leg_r,
                    "pair_leg_singlet_raw": leg_raw,
                    "pair_leg_singlet_conn": leg_conn,
                    "cross_pair_distances": cross_r,
                    "pair_rung_leg_cross_raw": cross_raw,
                    "pair_rung_leg_cross_conn": cross_conn,
                    "pair_triplet_pwave_raw": tp_raw,
                    "pair_triplet_pwave_conn": tp_conn,
                    "density_corr_conn": dens_conn,
                    "spin_zz_corr": spin_zz,
                    "pair_swave_conn_nonlocal_sum": s_sw_nl,
                    "pair_rung_singlet_conn_nonlocal_sum": s_rung_nl,
                    "pair_bond_singlet_conn_nonlocal_sum": s_rung_nl,
                    "pair_leg_singlet_conn_nonlocal_sum": s_leg_nl,
                    "pair_rung_leg_cross_conn_sum": s_cross_nl,
                    "pair_triplet_pwave_conn_nonlocal_sum": s_tp_nl,
                    "d_wave_sign_reversal_verified": d_wave_rev,
                    "integrated_nonlocal_pair_conn": channels,
                    "dominant_pairing_candidate": dom_ch,
                }

            for r in sw_r:
                dc_a, sz_a = [], []
                i_max = L if self.bc == "periodic" else (L - r)
                for i in range(i_max):
                    j = (i + r) % L
                    d_ij, s_ij = site_pair_dens_sz(i, j)
                    dc_a.append(d_ij)
                    sz_a.append(s_ij)
                dens_conn.append(float(np.mean(dc_a)))
                spin_zz.append(float(np.mean(sz_a)))

            # Non-overlapping integrated connected pair susceptibility (r >= 1 for on-site, r >= 2 for bond)
            s_sw_nl = float(sum(sw_conn[1:])) if len(sw_conn) > 1 else 0.0
            s_bs_nl = float(sum(bs_conn[2:])) if len(bs_conn) > 2 else 0.0
            s_tp_nl = float(sum(tp_conn[2:])) if len(tp_conn) > 2 else 0.0
            channels = {
                "onsite_singlet_s_wave": s_sw_nl,
                "bond_singlet_extended_s_d": s_bs_nl,
                "bond_triplet_p_wave": s_tp_nl,
            }
            max_conn_1d = max(
                [0.0]
                + [abs(x) for x in sw_conn]
                + [abs(x) for x in bs_conn]
                + [abs(x) for x in tp_conn]
            )
            if abs(self.U) <= 1e-12 and abs(self.V) <= 1e-12 and abs(self.V_prime) <= 1e-12:
                if max_conn_1d <= 1e-6:
                    dom_ch = "none_free_fermion (non-interacting; connected pair correlations vanish identically)"
                else:
                    dom_ch = (
                        "none_free_fermion_degenerate (non-interacting open-shell ground state; "
                        "connected pair correlations are non-zero in an individual degenerate eigenstate)"
                    )
            else:
                sorted_c = sorted(channels.items(), key=lambda kv: kv[1], reverse=True)
                dom_ch = sorted_c[0][0]
                if sorted_c[0][1] <= 1e-4:
                    dom_ch = "none_enhancing (repulsive / normal / SDW-CDW regime)"
                elif len(sorted_c) > 1 and abs(sorted_c[0][1] - sorted_c[1][1]) <= 1e-9:
                    dom_ch = "degenerate_or_inconclusive"

            # Full 1D isotropic spin correlation matrix C_{ij} = <S_i . S_j> & cumulative block <S_R^2>
            zz_mat = np.zeros((L, L), dtype=np.float64)
            ss_mat = np.zeros((L, L), dtype=np.float64)
            for i in range(L):
                zz_mat[i, i] = 0.25 * (local_density[i] - 2.0 * dbl_sites[i])
                ss_mat[i, i] = local_s2[i]
                for j in range(i + 1, L):
                    _, sz_ij = site_pair_dens_sz(i, j)
                    sxy_ij = float(row_vals[cat["sxy"][(i, j)]])
                    zz_mat[i, j] = zz_mat[j, i] = sz_ij
                    ss_mat[i, j] = ss_mat[j, i] = sz_ij + sxy_ij

            is_clean_ring = (self.bc == "periodic") and (self.impurity_site is None or abs(self.V_imp) < 1e-14)
            start_s = ((int(self.impurity_site) + 1) % L) if (self.impurity_site is not None and abs(self.V_imp) >= 1e-14) else 0
            block_lengths = list(range(1, L + 1))
            block_s2: List[float] = []
            block_sz2: List[float] = []
            for r_len in block_lengths:
                if is_clean_ring:
                    block_s2.append(
                        float(np.mean([np.sum(ss_mat[np.ix_([(s0 + k) % L for k in range(r_len)], [(s0 + k) % L for k in range(r_len)])]) for s0 in range(L)]))
                    )
                    block_sz2.append(
                        float(np.mean([np.sum(zz_mat[np.ix_([(s0 + k) % L for k in range(r_len)], [(s0 + k) % L for k in range(r_len)])]) for s0 in range(L)]))
                    )
                else:
                    idx_b = [(start_s + k) % L for k in range(r_len)]
                    block_s2.append(float(np.sum(ss_mat[np.ix_(idx_b, idx_b)])))
                    block_sz2.append(float(np.sum(zz_mat[np.ix_(idx_b, idx_b)])))

            spin_dot = []
            for r in sw_r:
                i_max = L if self.bc == "periodic" else (L - r)
                spin_dot.append(float(np.mean([ss_mat[i, (i + r) % L] for i in range(i_max)])))

            from .impurity import tll_cft_block_s2_reference

            cft_ref = tll_cft_block_s2_reference(
                block_lengths,
                L,
                periodic=is_clean_ring,
                numerical_s2=block_s2,
                numerical_sz2=block_sz2,
                delta_xxz=1.0,
                su2_invariant=(abs(self.hz) < 1e-12 and self.n_up == self.n_down),
            )

            out_1d: Dict[str, Any] = {
                "n_up_expectation": n_up_tot,
                "n_down_expectation": n_dn_tot,
                "n_elec_expectation": n_tot,
                "particle_number_variance": var_n,
                "hole_doping": 1.0 - n_tot / float(self.n_remaining_sites),
                "double_occupancy": double_occ,
                "local_density": local_density,
                "local_s2_profile": local_s2,
                "pair_distances": sw_r,
                "density_distances": sw_r,
                "pair_swave_raw": sw_raw,
                "pair_swave_conn": sw_conn,
                "bond_pair_distances": bs_r,
                "pair_bond_singlet_raw": bs_raw,
                "pair_bond_singlet_conn": bs_conn,
                "pair_triplet_pwave_raw": tp_raw,
                "pair_triplet_pwave_conn": tp_conn,
                "density_corr_conn": dens_conn,
                "spin_zz_corr": spin_zz,
                "spin_dot_corr": spin_dot,
                "block_lengths": block_lengths,
                "block_s2_profile": block_s2,
                "block_sz2_profile": block_sz2,
                "pair_swave_conn_nonlocal_sum": s_sw_nl,
                "pair_bond_singlet_conn_nonlocal_sum": s_bs_nl,
                "pair_triplet_pwave_conn_nonlocal_sum": s_tp_nl,
                "integrated_nonlocal_pair_conn": channels,
                "dominant_pairing_candidate": dom_ch,
            }
            out_1d.update(cft_ref)
            return out_1d

        # Spinless 1D t-V model
        def g_sl(i: int, j: int) -> float:
            a, b = (i, j) if i <= j else (j, i)
            return float(row_vals[cat["g"][(a, b)]])

        n_sites_v = [float(row_vals[cat["n1"][i]]) for i in range(L)]
        n_tot = float(sum(n_sites_v))
        n_tot_sq = 0.0
        for i in range(L):
            for j in range(L):
                n_tot_sq += n2_val(i, j)
        var_n = max(0.0, n_tot_sq - n_tot * n_tot)

        pw_r = sorted(cat["pwave_pairs"].keys())
        pw_raw: List[float] = []
        pw_conn: List[float] = []
        for r in pw_r:
            ra, ca = [], []
            for (i0, i1), (j0, j1), idx_pw in cat["pwave_pairs"][r]:
                rv = float(row_vals[idx_pw])
                disc = g_sl(j0, i0) * g_sl(j1, i1) - g_sl(j0, i1) * g_sl(j1, i0)
                ra.append(rv)
                ca.append(rv - disc)
            pw_raw.append(float(np.mean(ra)))
            pw_conn.append(float(np.mean(ca)))

        max_r_site = (L // 2) + 1 if self.bc == "periodic" else L
        site_r = list(range(max_r_site))
        dens_conn = []
        for r in site_r:
            dc_a = []
            i_max = L if self.bc == "periodic" else (L - r)
            for i in range(i_max):
                j = (i + r) % L
                dc_a.append(n2_val(i, j) - n_sites_v[i] * n_sites_v[j])
            dens_conn.append(float(np.mean(dc_a)))

        s_pw_nl = float(sum(pw_conn[2:])) if len(pw_conn) > 2 else 0.0
        max_conn_sl = max([0.0] + [abs(x) for x in pw_conn])
        if abs(self.V) <= 1e-12 and abs(self.V_prime) <= 1e-12:
            if max_conn_sl <= 1e-6:
                dom_ch = "none_free_fermion (non-interacting; connected pair correlations vanish identically)"
            else:
                dom_ch = (
                    "none_free_fermion_degenerate (non-interacting open-shell ground state; "
                    "connected pair correlations are non-zero in an individual degenerate eigenstate)"
                )
        else:
            dom_ch = "spinless_triplet_p_wave" if s_pw_nl > 1e-4 else "none_enhancing (Luttinger / CDW regime)"
        return {
            "n_elec_expectation": n_tot,
            "particle_number_variance": var_n,
            "hole_doping": 0.5 - n_tot / float(self.n_remaining_sites),
            "pair_distances": pw_r,
            "bond_pair_distances": pw_r,
            "pair_triplet_pwave_raw": pw_raw,
            "pair_triplet_pwave_conn": pw_conn,
            "density_distances": site_r,
            "density_corr_conn": dens_conn,
            "pair_triplet_pwave_conn_nonlocal_sum": s_pw_nl,
            "integrated_nonlocal_pair_conn": {"spinless_triplet_p_wave": s_pw_nl},
            "dominant_pairing_candidate": dom_ch,
        }

    def exact_sector_ed(
        self,
        *,
        compute_gap: bool = True,
        compute_magic: bool = False,
        max_iter: int = 200,
        tol: float = 1e-12,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Matrix-free canonical sector-projected Lanczos Exact Diagonalization directly inside the
        `comb(L, N_up) * comb(L, N_down)` (or `comb(L, N_elec)`) Fock subspace (up to `dim <= 650,000`).
        """
        dim = self.sector_dimension
        if dim > self.MAX_SECTOR_ED_DIM:
            raise ValueError(
                f"Canonical sector dimension {dim:,d} exceeds {self.MAX_SECTOR_ED_DIM:,d} limit; use fermionic_camps."
            )
        t0 = time.perf_counter()
        L = self.n_sites

        hop_bonds: List[Tuple[int, int, float]] = []
        if self.is_2d:
            if abs(self.t) > 1e-15:
                for i, j in self.leg_bonds():
                    hop_bonds.append((i, j, -self.t))
            if abs(self.t_perp) > 1e-15:
                for i, j in self.rung_bonds():
                    hop_bonds.append((i, j, -self.t_perp))
        else:
            if abs(self.t) > 1e-15:
                for i, j in self.nn_bonds():
                    hop_bonds.append((i, j, -self.t))
        for i, j in self.nnn_bonds():
            if abs(self.t_prime) > 1e-15:
                hop_bonds.append((i, j, -self.t_prime))

        if self.spinful:
            v_bonds = self.nn_bonds() if abs(self.V) > 1e-15 else []
            vp_bonds = self.nnn_bonds() if abs(self.V_prime) > 1e-15 else []

            def solve_spinful_sector(
                nu_cnt: int,
                nd_cnt: int,
                want_gap: bool,
                sub_seed: int,
            ):
                um, _, ut = _build_spinless_hop_transitions(L, nu_cnt, hop_bonds, vacancy_sites=self.vacancy_sites)
                dm, _, dt = _build_spinless_hop_transitions(L, nd_cnt, hop_bonds, vacancy_sites=self.vacancy_sites)
                du_loc = len(um)
                dd_loc = len(dm)
                uo = np.array([[(int(m) >> i) & 1 for i in range(L)] for m in um], dtype=np.float64)
                do = np.array([[(int(m) >> i) & 1 for i in range(L)] for m in dm], dtype=np.float64)
                dmat = np.zeros((du_loc, dd_loc), dtype=np.float64)
                if abs(self.U) > 1e-15:
                    dmat += self.U * (uo @ do.T)
                if abs(self.hz) > 1e-15:
                    dmat -= 0.5 * self.hz * (float(nu_cnt - nd_cnt))
                if self.impurity_site is not None and abs(self.V_imp) > 1e-15:
                    imp_s = int(self.impurity_site)
                    dmat += self.V_imp * (uo[:, imp_s][:, None] + do[:, imp_s][None, :])
                if v_bonds:
                    for bi, bj in v_bonds:
                        dmat += self.V * (
                            (uo[:, bi] * uo[:, bj])[:, None]
                            + (do[:, bi] * do[:, bj])[None, :]
                            + np.outer(uo[:, bi], do[:, bj])
                            + np.outer(uo[:, bj], do[:, bi])
                        )
                if vp_bonds:
                    for bi, bj in vp_bonds:
                        dmat += self.V_prime * (
                            (uo[:, bi] * uo[:, bj])[:, None]
                            + (do[:, bi] * do[:, bj])[None, :]
                            + np.outer(uo[:, bi], do[:, bj])
                            + np.outer(uo[:, bj], do[:, bi])
                        )

                def mv_fn(v_flat: np.ndarray) -> np.ndarray:
                    pmat = v_flat.reshape(du_loc, dd_loc)
                    out = dmat * pmat
                    for src, dst, sgn in ut:
                        np.add.at(out, dst, sgn[:, None] * pmat[src, :])
                    for src, dst, sgn in dt:
                        np.add.at(out.T, dst, sgn[:, None] * pmat[:, src].T)
                    return out.reshape(-1)

                e_sub, g_sub, psi_sub, var_sub, conv_sub, mv_sub = _lanczos_hermitian_sector(
                    mv_fn,
                    du_loc * dd_loc,
                    compute_gap=want_gap,
                    max_iter=max_iter,
                    tol=tol,
                    seed=sub_seed,
                    return_diagnostics=True,
                )
                return e_sub, g_sub, psi_sub.reshape(du_loc, dd_loc), um, dm, uo, do, var_sub, conv_sub, mv_sub

            e0, gap, psi_mat, u_masks, d_masks, u_occ, d_occ, var_h, conv_ed, lanczos_mv = solve_spinful_sector(
                self.n_up, self.n_down, compute_gap, seed
            )

            # Triplet spin gap Delta_spin = E_0(N_up + 1, N_down - 1) - E_0(N_up, N_down) for S_z = 0 ladders/cylinders
            spin_gap: float | None = None
            n_act = self.n_remaining_sites
            if (
                self.is_2d
                and compute_gap
                and self.n_up == self.n_down
                and 0 < self.n_up < n_act
                and abs(self.hz) < 1e-14
            ):
                dim_s1 = math.comb(n_act, self.n_up + 1) * math.comb(n_act, self.n_down - 1)
                if dim_s1 <= 120_000:
                    e0_s1, _, _, _, _, _, _, _, _, _ = solve_spinful_sector(
                        self.n_up + 1, self.n_down - 1, False, seed + 17
                    )
                    spin_gap = float(max(0.0, e0_s1 - e0))

            # For P <= 14, embed into full 2^P interleaved Jordan-Wigner statevector (testing batched Pauli catalog);
            # for P > 14 (e.g. 4x2 P=16, L=10 P=20, 6x2 P=24), evaluate directly in the canonical sector!
            if self.P <= 14:
                full_psi = np.zeros(1 << self.P, dtype=np.complex128)
                u_bit_pos = np.array([1 << (self.P - 1 - (2 * i)) for i in range(L)], dtype=np.int64)
                d_bit_pos = np.array([1 << (self.P - 1 - (2 * i + 1)) for i in range(L)], dtype=np.int64)
                u_full_idx = (u_occ.astype(np.int64) @ u_bit_pos)[:, None]
                d_full_idx = (d_occ.astype(np.int64) @ d_bit_pos)[None, :]
                tri_upper = np.triu(np.ones((L, L), dtype=np.int64), k=1)
                swap_par = ((u_occ.astype(np.int64) @ tri_upper.T) @ d_occ.astype(np.int64).T) & 1
                swap_sgn = np.where(swap_par == 1, -1.0, 1.0)
                full_psi[(u_full_idx | d_full_idx).reshape(-1)] = (swap_sgn * psi_mat).reshape(-1)

                cut = self.P // 2
                sv = np.linalg.svd(full_psi.reshape(1 << cut, 1 << (self.P - cut)), compute_uv=False)
                p_sv = (sv * sv)[sv * sv > 1e-15]
                s_half = -float(np.sum(p_sv * np.log(p_sv)))
                magic_m2 = (
                    stabilizer_renyi_entropy_exact_statevector(full_psi, self.P)
                    if (compute_magic and self.P <= 10)
                    else float("nan")
                )

                cat = self._build_correlation_pauli_catalog()
                b_tab: PauliSumTable = cat["batched_pauli_table"]
                u_exp = np.zeros(b_tab.num_terms, dtype=np.float64)
                for m in range(b_tab.num_terms):
                    sub = PauliSumTable(self.P, b_tab.x_bits[m : m + 1], b_tab.z_bits[m : m + 1], b_tab.signs[m : m + 1], np.ones(1))
                    u_exp[m] = float(np.real(np.vdot(full_psi, sub.apply_to_statevector(full_psi))))
                row_vals = cat["rows_c0"].copy()
                for r_i, decomp in enumerate(cat["row_decompositions"]):
                    for uid, w in decomp:
                        row_vals[r_i] += w * u_exp[uid]
                corr = self._assemble_correlations_from_row_expectations(row_vals)
            else:
                half_modes = self.P // 2
                l_u = (half_modes + 1) // 2
                l_d = half_modes // 2
                u_l = u_masks & ((1 << l_u) - 1)
                u_r = u_masks >> l_u
                d_l = d_masks & ((1 << l_d) - 1)
                d_r = d_masks >> l_d
                nu_r = np.bitwise_count(u_r.astype(np.uint64)) & 1
                nd_l = np.bitwise_count(d_l.astype(np.uint64)) & 1
                bip_sgn = np.where((nu_r[:, None] & nd_l[None, :]) == 1, -1.0, 1.0)
                left_keys = (u_l[:, None] | (d_l[None, :] << l_u)).reshape(-1)
                right_keys = (u_r[:, None] | (d_r[None, :] << (L - l_u))).reshape(-1)
                _, l_inv = np.unique(left_keys, return_inverse=True)
                _, r_inv = np.unique(right_keys, return_inverse=True)
                bip_mat = np.zeros((int(np.max(l_inv)) + 1, int(np.max(r_inv)) + 1), dtype=np.complex128)
                bip_mat[l_inv, r_inv] = (bip_sgn * psi_mat).reshape(-1)
                sv = np.linalg.svd(bip_mat, compute_uv=False)
                p_sv = (sv * sv)[sv * sv > 1e-15]
                s_half = -float(np.sum(p_sv * np.log(p_sv)))
                magic_m2 = float("nan")
                corr = self._evaluate_spinful_sector_correlations_direct(psi_mat, u_masks, d_masks, u_occ, d_occ)

            res: Dict[str, Any] = {
                "energy": e0,
                "energy_per_site": e0 / self.n_remaining_sites,
                "energy_per_spin": e0 / (2 * self.n_remaining_sites),
                "energy_variance": float(var_h),
                "converged": bool(conv_ed),
                "lanczos_iterations": int(lanczos_mv),
                "gap": gap,
                "spin_gap": spin_gap,
                "half_cut_entropy": s_half,
                "fermion_parity": float(self.target_fermion_parity),
                "sector_dimension": dim,
                "magic_m2": magic_m2,
                "elapsed_s": time.perf_counter() - t0,
            }
            res.update(corr)
            return res

        # Spinless 1D t-V sector ED
        masks, mask_to_idx, trans = _build_spinless_hop_transitions(
            L, self.n_elec, hop_bonds, vacancy_sites=self.vacancy_sites
        )
        occ = np.array([[(int(m) >> i) & 1 for i in range(L)] for m in masks], dtype=np.float64)
        vac_set_ed = set(self.vacancy_sites)
        diag_v = np.zeros(dim, dtype=np.float64)
        if abs(self.V) > 1e-15:
            for i, j in self.nn_bonds():
                if i not in vac_set_ed and j not in vac_set_ed:
                    diag_v += self.V * (occ[:, i] - 0.5) * (occ[:, j] - 0.5)
        if abs(self.V_prime) > 1e-15:
            for i, j in self.nnn_bonds():
                if i not in vac_set_ed and j not in vac_set_ed:
                    diag_v += self.V_prime * (occ[:, i] - 0.5) * (occ[:, j] - 0.5)
        if self.impurity_site is not None and abs(self.V_imp) > 1e-15:
            diag_v += self.V_imp * occ[:, int(self.impurity_site)]

        def matvec_sl(v_vec: np.ndarray) -> np.ndarray:
            out = diag_v * v_vec
            for src, dst, sgn in trans:
                np.add.at(out, dst, sgn * v_vec[src])
            return out

        e0, gap, psi_sec, var_h, conv_ed, lanczos_mv = _lanczos_hermitian_sector(
            matvec_sl,
            dim,
            compute_gap=compute_gap,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
            return_diagnostics=True,
        )

        l_half = L // 2
        low_mask = (1 << l_half) - 1
        _, l_inv = np.unique(masks & low_mask, return_inverse=True)
        _, r_inv = np.unique(masks >> l_half, return_inverse=True)
        bip_mat = np.zeros((int(np.max(l_inv)) + 1, int(np.max(r_inv)) + 1), dtype=np.complex128)
        bip_mat[l_inv, r_inv] = psi_sec
        sv = np.linalg.svd(bip_mat, compute_uv=False)
        p_sv = (sv * sv)[sv * sv > 1e-15]
        s_half = -float(np.sum(p_sv * np.log(p_sv)))

        if self.P <= 18:
            full_psi = np.zeros(1 << self.P, dtype=np.complex128)
            bit_pos = np.array([1 << (self.P - 1 - i) for i in range(L)], dtype=np.int64)
            full_idx = occ.astype(np.int64) @ bit_pos
            full_psi[full_idx] = psi_sec
            magic_m2 = (
                stabilizer_renyi_entropy_exact_statevector(full_psi, self.P)
                if (compute_magic and self.P <= 10)
                else float("nan")
            )
            cat = self._build_correlation_pauli_catalog()
            b_tab = cat["batched_pauli_table"]
            u_exp = np.zeros(b_tab.num_terms, dtype=np.float64)
            for m in range(b_tab.num_terms):
                sub = PauliSumTable(self.P, b_tab.x_bits[m : m + 1], b_tab.z_bits[m : m + 1], b_tab.signs[m : m + 1], np.ones(1))
                u_exp[m] = float(np.real(np.vdot(full_psi, sub.apply_to_statevector(full_psi))))
            row_vals = cat["rows_c0"].copy()
            for r_i, decomp in enumerate(cat["row_decompositions"]):
                for uid, w in decomp:
                    row_vals[r_i] += w * u_exp[uid]
            corr = self._assemble_correlations_from_row_expectations(row_vals)
        else:
            magic_m2 = float("nan")
            corr = self._evaluate_spinless_sector_correlations_direct(psi_sec, masks, mask_to_idx, occ)

        res = {
            "energy": e0,
            "energy_per_site": e0 / self.n_remaining_sites,
            "energy_per_spin": e0 / self.n_remaining_sites,
            "energy_variance": float(var_h),
            "converged": bool(conv_ed),
            "lanczos_iterations": int(lanczos_mv),
            "gap": gap,
            "spin_gap": None,
            "half_cut_entropy": s_half,
            "fermion_parity": float(self.target_fermion_parity),
            "sector_dimension": dim,
            "magic_m2": magic_m2,
            "elapsed_s": time.perf_counter() - t0,
        }
        res.update(corr)
        return res

    def _evaluate_spinful_sector_correlations_direct(
        self,
        psi_mat: np.ndarray,
        u_masks: np.ndarray,
        d_masks: np.ndarray,
        u_occ: np.ndarray,
        d_occ: np.ndarray,
    ) -> Dict[str, Any]:
        """Direct canonical-sector 1-body, 2-body, and 4-body pair correlation evaluator for arbitrary `P`."""
        L = self.n_sites
        u_map = {int(m): idx for idx, m in enumerate(u_masks)}
        d_map = {int(m): idx for idx, m in enumerate(d_masks)}
        psi_sq = np.abs(psi_mat) ** 2
        prob_u = np.sum(psi_sq, axis=1)
        prob_d = np.sum(psi_sq, axis=0)
        n_up_sites = (prob_u @ u_occ).tolist()
        n_dn_sites = (prob_d @ d_occ).tolist()

        # Exact 2-body density correlations <n_{i,s} n_{j,s'}>
        uu_corr = (u_occ.T * prob_u[None, :]) @ u_occ  # (L, L)
        dd_corr = (d_occ.T * prob_d[None, :]) @ d_occ  # (L, L)
        ud_corr = u_occ.T @ psi_sq @ d_occ  # (L, L)
        dbl_sites_arr = np.diag(ud_corr)
        local_density_arr = np.asarray(n_up_sites, dtype=np.float64) + np.asarray(n_dn_sites, dtype=np.float64)
        local_s2_list = (0.75 * (local_density_arr - 2.0 * dbl_sites_arr)).tolist()
        local_density_list = local_density_arr.tolist()
        double_occ = float(np.trace(ud_corr)) / float(self.n_remaining_sites)

        def site_pair_dens_sz(i: int, j: int) -> Tuple[float, float]:
            ni = n_up_sites[i] + n_dn_sites[i]
            nj = n_up_sites[j] + n_dn_sites[j]
            ninj = float(uu_corr[i, j] + ud_corr[i, j] + ud_corr[j, i] + dd_corr[i, j])
            sisj = 0.25 * float(uu_corr[i, j] - ud_corr[i, j] - ud_corr[j, i] + dd_corr[i, j])
            return ninj - ni * nj, sisj

        # Precompute 1-body transition index/sign tuples (src_idx, dst_idx, sgn) for all (j_cre, i_ann)
        u_hops_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        d_hops_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        g_up_mat = np.zeros((L, L), dtype=np.float64)
        g_dn_mat = np.zeros((L, L), dtype=np.float64)

        def build_1p_op(masks: np.ndarray, m_map: Dict[int, int], j_cre: int, i_ann: int):
            if j_cre == i_ann:
                v = np.flatnonzero((masks & (1 << i_ann)) != 0).astype(np.int64)
                return v, v, np.ones(len(v), dtype=np.float64)
            p, q = (i_ann, j_cre) if i_ann < j_cre else (j_cre, i_ann)
            btw = ((1 << q) - 1) ^ ((1 << (p + 1)) - 1)
            v = np.flatnonzero(((masks & (1 << i_ann)) != 0) & ((masks & (1 << j_cre)) == 0)).astype(np.int64)
            if len(v) == 0:
                empty = np.zeros(0, dtype=np.int64)
                return empty, empty, np.zeros(0, dtype=np.float64)
            sm = masks[v]
            dm = (sm ^ (1 << i_ann)) | (1 << j_cre)
            dst_raw = [m_map.get(int(x), -1) for x in dm]
            keep_m = np.array([d >= 0 for d in dst_raw], dtype=bool)
            if not np.any(keep_m):
                empty = np.zeros(0, dtype=np.int64)
                return empty, empty, np.zeros(0, dtype=np.float64)
            v = v[keep_m]
            sm = sm[keep_m]
            dst = np.array([d for d in dst_raw if d >= 0], dtype=np.int64)
            par = np.bitwise_count((sm & btw).astype(np.uint64)) & 1
            sgn = np.where(par == 1, -1.0, 1.0)
            return v, dst, sgn

        for j in range(L):
            for i in range(L):
                su, du_i, sgu = build_1p_op(u_masks, u_map, j, i)
                sd, dd_i, sgd = build_1p_op(d_masks, d_map, j, i)
                u_hops_cache[(j, i)] = (su, du_i, sgu)
                d_hops_cache[(j, i)] = (sd, dd_i, sgd)
                if j == i:
                    g_up_mat[j, i] = n_up_sites[i]
                    g_dn_mat[j, i] = n_dn_sites[i]
                else:
                    g_up_mat[j, i] = (
                        float(np.real(np.sum(sgu[:, None] * np.conj(psi_mat[du_i, :]) * psi_mat[su, :])))
                        if len(su) > 0
                        else 0.0
                    )
                    g_dn_mat[j, i] = (
                        float(np.real(np.sum(sgd[None, :] * np.conj(psi_mat[:, dd_i]) * psi_mat[:, sd])))
                        if len(sd) > 0
                        else 0.0
                    )

        def eval_up_dn_prod(ju: int, iu: int, jd: int, id_s: int) -> float:
            su, du_i, sgu = u_hops_cache[(ju, iu)]
            sd, dd_i, sgd = d_hops_cache[(jd, id_s)]
            if len(su) == 0 or len(sd) == 0:
                return 0.0
            return float(
                np.real(
                    np.sum(
                        np.outer(sgu, sgd)
                        * np.conj(psi_mat[np.ix_(du_i, dd_i)])
                        * psi_mat[np.ix_(su, sd)]
                    )
                )
            )

        def eval_singlet_pair_list(pairs: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]]) -> Tuple[float, float]:
            if not pairs:
                return 0.0, 0.0
            ra, ca = [], []
            for (i0, i1), (j0, j1) in pairs:
                rv = 0.5 * (
                    eval_up_dn_prod(j1, i1, j0, i0)
                    + eval_up_dn_prod(j0, i0, j1, i1)
                    + eval_up_dn_prod(j1, i0, j0, i1)
                    + eval_up_dn_prod(j0, i1, j1, i0)
                )
                disc = 0.5 * (
                    g_up_mat[j1, i1] * g_dn_mat[j0, i0]
                    + g_dn_mat[j1, i0] * g_up_mat[j0, i1]
                    + g_up_mat[j1, i0] * g_dn_mat[j0, i1]
                    + g_dn_mat[j1, i1] * g_up_mat[j0, i0]
                )
                ra.append(rv)
                ca.append(rv - disc)
            return float(np.mean(ra)), float(np.mean(ca))

        def eval_triplet_pair_list(pairs: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]]) -> Tuple[float, float]:
            if not pairs:
                return 0.0, 0.0
            ra, ca = [], []
            for (i0, i1), (j0, j1) in pairs:
                if i0 == i1 or j0 == j1:
                    rv = 0.0
                else:
                    v0 = np.flatnonzero(((u_masks & (1 << i0)) != 0) & ((u_masks & (1 << i1)) != 0)).astype(np.int64)
                    if len(v0) == 0:
                        rv = 0.0
                    else:
                        m0 = u_masks[v0]
                        s1 = np.where((np.bitwise_count((m0 & ((1 << i0) - 1)).astype(np.uint64)) & 1) == 1, -1.0, 1.0)
                        m1 = m0 ^ (1 << i0)
                        s2 = np.where((np.bitwise_count((m1 & ((1 << i1) - 1)).astype(np.uint64)) & 1) == 1, -1.0, 1.0)
                        m2 = m1 ^ (1 << i1)
                        keep = ((m2 & (1 << j1)) == 0) & ((m2 & (1 << j0)) == 0)
                        if not np.any(keep):
                            rv = 0.0
                        else:
                            vk = v0[keep]
                            m2k = m2[keep]
                            s12 = (s1 * s2)[keep]
                            s3 = np.where(
                                (np.bitwise_count((m2k & ((1 << j1) - 1)).astype(np.uint64)) & 1) == 1, -1.0, 1.0
                            )
                            m3k = m2k | (1 << j1)
                            s4 = np.where(
                                (np.bitwise_count((m3k & ((1 << j0) - 1)).astype(np.uint64)) & 1) == 1, -1.0, 1.0
                            )
                            m4k = m3k | (1 << j0)
                            dst_raw = [u_map.get(int(x), -1) for x in m4k]
                            keep_d = np.array([d >= 0 for d in dst_raw], dtype=bool)
                            if not np.any(keep_d):
                                rv = 0.0
                            else:
                                dst_k = np.array([d for d in dst_raw if d >= 0], dtype=np.int64)
                                sg_tot = (s12 * s3 * s4)[keep_d]
                                vk_f = vk[keep_d]
                                rv = float(np.real(np.sum(sg_tot[:, None] * np.conj(psi_mat[dst_k, :]) * psi_mat[vk_f, :])))
                disc = float(g_up_mat[j0, i0] * g_up_mat[j1, i1] - g_up_mat[j0, i1] * g_up_mat[j1, i0])
                ra.append(rv)
                ca.append(rv - disc)
            return float(np.mean(ra)), float(np.mean(ca))

        if self.is_2d:
            geom = self._2d_pair_geometry()
            sw_r = sorted(geom["site_pairs"].keys())
            sw_raw, sw_conn, dens_conn, spin_zz = [], [], [], []
            for r in sw_r:
                s_ra, s_ca, dc_a, sz_a = [], [], [], []
                for i, j in geom["site_pairs"][r]:
                    rv = eval_up_dn_prod(j, i, j, i)
                    disc = float(g_up_mat[j, i] * g_dn_mat[j, i])
                    s_ra.append(rv)
                    s_ca.append(rv - disc)
                    d_ij, s_ij = site_pair_dens_sz(i, j)
                    dc_a.append(d_ij)
                    sz_a.append(s_ij)
                sw_raw.append(float(np.mean(s_ra)))
                sw_conn.append(float(np.mean(s_ca)))
                dens_conn.append(float(np.mean(dc_a)))
                spin_zz.append(float(np.mean(sz_a)))

            bs_r = sorted(geom["rung_pairs"].keys())
            bs_raw, bs_conn, tp_raw, tp_conn = [], [], [], []
            for r in bs_r:
                bra, bca = eval_singlet_pair_list(geom["rung_pairs"][r])
                tra, tca = eval_triplet_pair_list(geom["rung_pairs"][r])
                bs_raw.append(bra)
                bs_conn.append(bca)
                tp_raw.append(tra)
                tp_conn.append(tca)

            leg_r = sorted(geom["leg_pairs"].keys())
            leg_raw, leg_conn = [], []
            for r in leg_r:
                lra, lca = eval_singlet_pair_list(geom["leg_pairs"][r])
                leg_raw.append(lra)
                leg_conn.append(lca)

            cross_r = sorted(geom["cross_pairs"].keys())
            cross_raw, cross_conn = [], []
            for r in cross_r:
                cra, cca = eval_singlet_pair_list(geom["cross_pairs"][r])
                cross_raw.append(cra)
                cross_conn.append(cca)

            rung_sz_vals = [site_pair_dens_sz(i, j)[1] for i, j in self.rung_bonds()]
            mean_rung_sz = float(np.mean(rung_sz_vals)) if rung_sz_vals else 0.0

            s_sw_nl = float(sum(sw_conn[1:])) if len(sw_conn) > 1 else 0.0
            s_rung_nl = float(sum(bs_conn[1:])) if len(bs_conn) > 1 else 0.0
            s_leg_nl = float(sum(leg_conn[2:])) if len(leg_conn) > 2 else 0.0
            s_cross_nl = float(sum(cross_conn)) if len(cross_conn) > 0 else 0.0
            s_tp_nl = float(sum(tp_conn[1:])) if len(tp_conn) > 1 else 0.0
            is_doped_2d = abs(self.hole_doping) > 1e-6
            has_coupled_rungs = abs(self.t_perp) >= 0.35 * max(1e-9, abs(self.t))
            d_wave_rev = bool(is_doped_2d and has_coupled_rungs and s_rung_nl > 1e-2 and s_cross_nl < -1e-2)

            channels = {
                "d_wave_rung_singlet": s_rung_nl if d_wave_rev else 0.0,
                "rung_singlet": s_rung_nl,
                "rung_leg_cross_singlet": s_cross_nl,
                "leg_singlet": s_leg_nl,
                "onsite_singlet_s_wave": s_sw_nl,
                "rung_triplet_p_wave": s_tp_nl,
            }
            is_nonint = abs(self.U) <= 1e-12 and abs(self.V) <= 1e-12 and abs(self.V_prime) <= 1e-12
            max_conn_2d = max(
                [0.0]
                + [abs(x) for x in sw_conn]
                + [abs(x) for x in bs_conn]
                + [abs(x) for x in leg_conn]
                + [abs(x) for x in tp_conn]
            )
            if is_nonint:
                if max_conn_2d <= 1e-6:
                    dom_ch = "none_free_fermion (non-interacting; connected pair correlations vanish identically)"
                else:
                    dom_ch = (
                        "none_free_fermion_degenerate (non-interacting open-shell ground state; "
                        "connected pair correlations are non-zero in an individual degenerate eigenstate)"
                    )
            elif not is_doped_2d and self.U > 1e-9 and mean_rung_sz < -0.08 and double_occ < 0.22:
                dom_ch = "mott_rung_singlet_insulator (half_filled)"
            elif not is_doped_2d and self.U > 1e-9 and double_occ < 0.22 and not has_coupled_rungs:
                dom_ch = "mott_insulator_decoupled_chains (half_filled)"
            elif not has_coupled_rungs and s_sw_nl <= 5e-3:
                dom_ch = "weak_rung_coupling"
            elif d_wave_rev and s_rung_nl >= max(s_sw_nl, s_tp_nl, s_leg_nl):
                dom_ch = "d_wave_rung_singlet"
            else:
                rung_lbl = "extended_s_wave_rung_singlet" if s_cross_nl > 1e-3 else "short_range_rung_singlet"
                cand_map = {
                    rung_lbl: s_rung_nl,
                    "leg_bond_singlet": s_leg_nl,
                    "onsite_singlet_s_wave": s_sw_nl,
                    "rung_triplet_p_wave": s_tp_nl,
                }
                sorted_c = sorted(cand_map.items(), key=lambda kv: kv[1], reverse=True)
                dom_ch = sorted_c[0][0]
                if sorted_c[0][1] <= 5e-3:
                    dom_ch = "none_enhancing (repulsive / normal / Mott-SDW regime)"
                elif len(sorted_c) > 1 and abs(sorted_c[0][1] - sorted_c[1][1]) <= 1e-9:
                    dom_ch = "degenerate_or_inconclusive"

            zz_mat_2d = 0.25 * (uu_corr - ud_corr - ud_corr.T + dd_corr)
            vac_set_2d = set(self.vacancy_sites)
            nn_ss_2d = [
                float(zz_mat_2d[bi, bj]) - eval_up_dn_prod(bi, bj, bj, bi)
                for bi, bj in self.nn_bonds()
                if bi not in vac_set_2d and bj not in vac_set_2d
            ]
            mean_nn_spin_dot_2d = float(np.mean(nn_ss_2d)) if nn_ss_2d else None

            return {
                "n_up_expectation": float(self.n_up),
                "n_down_expectation": float(self.n_down),
                "n_elec_expectation": float(self.n_elec),
                "particle_number_variance": 0.0,
                "hole_doping": self.hole_doping,
                "double_occupancy": double_occ,
                "local_density": local_density_list,
                "local_s2_profile": local_s2_list,
                "mean_rung_sz_corr": mean_rung_sz,
                "mean_nn_spin_dot": mean_nn_spin_dot_2d,
                "pair_distances": sw_r,
                "density_distances": sw_r,
                "pair_swave_raw": sw_raw,
                "pair_swave_conn": sw_conn,
                "bond_pair_distances": bs_r,
                "pair_rung_singlet_raw": bs_raw,
                "pair_rung_singlet_conn": bs_conn,
                "pair_bond_singlet_raw": bs_raw,
                "pair_bond_singlet_conn": bs_conn,
                "leg_pair_distances": leg_r,
                "pair_leg_singlet_raw": leg_raw,
                "pair_leg_singlet_conn": leg_conn,
                "cross_pair_distances": cross_r,
                "pair_rung_leg_cross_raw": cross_raw,
                "pair_rung_leg_cross_conn": cross_conn,
                "pair_triplet_pwave_raw": tp_raw,
                "pair_triplet_pwave_conn": tp_conn,
                "density_corr_conn": dens_conn,
                "spin_zz_corr": spin_zz,
                "pair_swave_conn_nonlocal_sum": s_sw_nl,
                "pair_rung_singlet_conn_nonlocal_sum": s_rung_nl,
                "pair_bond_singlet_conn_nonlocal_sum": s_rung_nl,
                "pair_leg_singlet_conn_nonlocal_sum": s_leg_nl,
                "pair_rung_leg_cross_conn_sum": s_cross_nl,
                "pair_triplet_pwave_conn_nonlocal_sum": s_tp_nl,
                "d_wave_sign_reversal_verified": d_wave_rev,
                "integrated_nonlocal_pair_conn": channels,
                "dominant_pairing_candidate": dom_ch,
            }

        # 1D Hubbard direct canonical-sector correlations
        max_r = (L // 2) + 1 if self.bc == "periodic" else L
        sw_r = list(range(max_r))
        sw_raw, sw_conn, dens_conn, spin_zz = [], [], [], []
        for r in sw_r:
            ra, ca, dc_a, sz_a = [], [], [], []
            i_max = L if self.bc == "periodic" else (L - r)
            for i in range(i_max):
                j = (i + r) % L
                rv = eval_up_dn_prod(j, i, j, i)
                disc = float(g_up_mat[j, i] * g_dn_mat[j, i])
                ra.append(rv)
                ca.append(rv - disc)
                d_ij, s_ij = site_pair_dens_sz(i, j)
                dc_a.append(d_ij)
                sz_a.append(s_ij)
            sw_raw.append(float(np.mean(ra)))
            sw_conn.append(float(np.mean(ca)))
            dens_conn.append(float(np.mean(dc_a)))
            spin_zz.append(float(np.mean(sz_a)))

        bonds = self.nn_bonds()
        nb = len(bonds)
        max_rb = (nb // 2) + 1 if (self.bc == "periodic" and nb >= 3) else nb
        bs_r = list(range(max_rb))
        bs_raw, bs_conn, tp_raw, tp_conn = [], [], [], []
        for r in bs_r:
            b_max = nb if self.bc == "periodic" else (nb - r)
            plist = [(bonds[b0], bonds[(b0 + r) % nb]) for b0 in range(b_max)]
            bra, bca = eval_singlet_pair_list(plist)
            tra, tca = eval_triplet_pair_list(plist)
            bs_raw.append(bra)
            bs_conn.append(bca)
            tp_raw.append(tra)
            tp_conn.append(tca)

        s_sw_nl = float(sum(sw_conn[1:])) if len(sw_conn) > 1 else 0.0
        s_bs_nl = float(sum(bs_conn[2:])) if len(bs_conn) > 2 else 0.0
        s_tp_nl = float(sum(tp_conn[2:])) if len(tp_conn) > 2 else 0.0
        channels = {
            "onsite_singlet_s_wave": s_sw_nl,
            "bond_singlet_extended_s_d": s_bs_nl,
            "bond_triplet_p_wave": s_tp_nl,
        }
        max_conn_1d = max(
            [0.0]
            + [abs(x) for x in sw_conn]
            + [abs(x) for x in bs_conn]
            + [abs(x) for x in tp_conn]
        )
        if abs(self.U) <= 1e-12 and abs(self.V) <= 1e-12 and abs(self.V_prime) <= 1e-12:
            if max_conn_1d <= 1e-6:
                dom_ch = "none_free_fermion (non-interacting; connected pair correlations vanish identically)"
            else:
                dom_ch = (
                    "none_free_fermion_degenerate (non-interacting open-shell ground state; "
                    "connected pair correlations are non-zero in an individual degenerate eigenstate)"
                )
        else:
            sorted_c = sorted(channels.items(), key=lambda kv: kv[1], reverse=True)
            dom_ch = sorted_c[0][0]
            if sorted_c[0][1] <= 1e-4:
                dom_ch = "none_enhancing (repulsive / normal / SDW-CDW regime)"
            elif len(sorted_c) > 1 and abs(sorted_c[0][1] - sorted_c[1][1]) <= 1e-9:
                dom_ch = "degenerate_or_inconclusive"

        zz_mat = 0.25 * (uu_corr - ud_corr - ud_corr.T + dd_corr)
        ss_mat = zz_mat.copy()
        for i in range(L):
            zz_mat[i, i] = 0.25 * float(local_density_arr[i] - 2.0 * dbl_sites_arr[i])
            ss_mat[i, i] = float(local_s2_list[i])
            for j in range(i + 1, L):
                # <S_i^+ S_j^-> = -<c_{i,up}^dag c_{j,up} c_{j,dn}^dag c_{i,dn}>
                sp_sm = -eval_up_dn_prod(i, j, j, i)
                ss_mat[i, j] = ss_mat[j, i] = float(zz_mat[i, j]) + sp_sm

        is_clean_ring = (self.bc == "periodic") and (self.impurity_site is None or abs(self.V_imp) < 1e-14)
        start_s = ((int(self.impurity_site) + 1) % L) if (self.impurity_site is not None and abs(self.V_imp) >= 1e-14) else 0
        block_lengths = list(range(1, L + 1))
        block_s2_d: List[float] = []
        block_sz2_d: List[float] = []
        for r_len in block_lengths:
            if is_clean_ring:
                block_s2_d.append(
                    float(np.mean([np.sum(ss_mat[np.ix_([(s0 + k) % L for k in range(r_len)], [(s0 + k) % L for k in range(r_len)])]) for s0 in range(L)]))
                )
                block_sz2_d.append(
                    float(np.mean([np.sum(zz_mat[np.ix_([(s0 + k) % L for k in range(r_len)], [(s0 + k) % L for k in range(r_len)])]) for s0 in range(L)]))
                )
            else:
                idx_b = [(start_s + k) % L for k in range(r_len)]
                block_s2_d.append(float(np.sum(ss_mat[np.ix_(idx_b, idx_b)])))
                block_sz2_d.append(float(np.sum(zz_mat[np.ix_(idx_b, idx_b)])))

        spin_dot_d = []
        for r in sw_r:
            i_max = L if self.bc == "periodic" else (L - r)
            spin_dot_d.append(float(np.mean([ss_mat[i, (i + r) % L] for i in range(i_max)])))

        from .impurity import tll_cft_block_s2_reference

        cft_ref_d = tll_cft_block_s2_reference(
            block_lengths,
            L,
            periodic=is_clean_ring,
            numerical_s2=block_s2_d,
            numerical_sz2=block_sz2_d,
            delta_xxz=1.0,
            su2_invariant=(abs(self.hz) < 1e-12 and self.n_up == self.n_down),
        )

        out_dir: Dict[str, Any] = {
            "n_up_expectation": float(self.n_up),
            "n_down_expectation": float(self.n_down),
            "n_elec_expectation": float(self.n_elec),
            "particle_number_variance": 0.0,
            "hole_doping": self.hole_doping,
            "double_occupancy": double_occ,
            "local_density": local_density_list,
            "local_s2_profile": local_s2_list,
            "pair_distances": sw_r,
            "density_distances": sw_r,
            "pair_swave_raw": sw_raw,
            "pair_swave_conn": sw_conn,
            "bond_pair_distances": bs_r,
            "pair_bond_singlet_raw": bs_raw,
            "pair_bond_singlet_conn": bs_conn,
            "pair_triplet_pwave_raw": tp_raw,
            "pair_triplet_pwave_conn": tp_conn,
            "density_corr_conn": dens_conn,
            "spin_zz_corr": spin_zz,
            "spin_dot_corr": spin_dot_d,
            "block_lengths": block_lengths,
            "block_s2_profile": block_s2_d,
            "block_sz2_profile": block_sz2_d,
            "pair_swave_conn_nonlocal_sum": s_sw_nl,
            "pair_bond_singlet_conn_nonlocal_sum": s_bs_nl,
            "pair_triplet_pwave_conn_nonlocal_sum": s_tp_nl,
            "integrated_nonlocal_pair_conn": channels,
            "dominant_pairing_candidate": dom_ch,
        }
        out_dir.update(cft_ref_d)
        return out_dir

    def _evaluate_spinless_sector_correlations_direct(
        self,
        psi_sec: np.ndarray,
        masks: np.ndarray,
        m_map: Dict[int, int],
        occ: np.ndarray,
    ) -> Dict[str, Any]:
        """Direct canonical-sector spinless `p`-wave pair correlation evaluator for `P > 18`."""
        L = self.n_sites
        probs = np.abs(psi_sec) ** 2
        n_sites_v = (probs @ occ).tolist()

        def g_1p(j: int, i: int) -> float:
            if i == j:
                return float(n_sites_v[i])
            p, q = (i, j) if i < j else (j, i)
            btw = ((1 << q) - 1) ^ ((1 << (p + 1)) - 1)
            val = np.flatnonzero(((masks & (1 << i)) != 0) & ((masks & (1 << j)) == 0))
            if len(val) == 0:
                return 0.0
            sm = masks[val]
            d_raw = [m_map.get(int((m ^ (1 << i)) | (1 << j)), -1) for m in sm]
            keep_g = np.array([d >= 0 for d in d_raw], dtype=bool)
            if not np.any(keep_g):
                return 0.0
            val = val[keep_g]
            sm = sm[keep_g]
            d_idx = np.array([d for d in d_raw if d >= 0], dtype=np.int64)
            sgn = np.where((np.bitwise_count((sm & btw).astype(np.uint64)) & 1) == 1, -1.0, 1.0)
            return float(np.real(np.sum(sgn * np.conj(psi_sec[d_idx]) * psi_sec[val])))

        bonds = self.nn_bonds()
        nb = len(bonds)
        max_rb = (nb // 2) + 1 if (self.bc == "periodic" and nb >= 3) else nb
        pw_r = list(range(max_rb))
        pw_raw, pw_conn = [], []
        for r in pw_r:
            ra, ca = [], []
            b_max = nb if self.bc == "periodic" else (nb - r)
            for b0 in range(b_max):
                i0, i1 = bonds[b0]
                j0, j1 = bonds[(b0 + r) % nb]
                # Apply c_{i0} then c_{i1}, then c_{j1}^dag then c_{j0}^dag on bitstrings
                acc = 0.0
                for idx_s, m0 in enumerate(masks):
                    m_int = int(m0)
                    if not ((m_int & (1 << i0)) and (m_int & (1 << i1))):
                        continue
                    # Annihilate i0: count occupied below i0
                    s1 = -1.0 if (int(m_int & ((1 << i0) - 1)).bit_count() & 1) else 1.0
                    m1 = m_int ^ (1 << i0)
                    # Annihilate i1
                    s2 = -1.0 if (int(m1 & ((1 << i1) - 1)).bit_count() & 1) else 1.0
                    m2 = m1 ^ (1 << i1)
                    if (m2 & (1 << j1)) or (m2 & (1 << j0)) or j0 == j1:
                        continue
                    # Create j1
                    s3 = -1.0 if (int(m2 & ((1 << j1) - 1)).bit_count() & 1) else 1.0
                    m3 = m2 | (1 << j1)
                    # Create j0
                    s4 = -1.0 if (int(m3 & ((1 << j0) - 1)).bit_count() & 1) else 1.0
                    m4 = m3 | (1 << j0)
                    idx_d = m_map.get(m4, -1)
                    if idx_d < 0:
                        continue
                    acc += float(np.real((s1 * s2 * s3 * s4) * np.conj(psi_sec[idx_d]) * psi_sec[idx_s]))
                disc = g_1p(j0, i0) * g_1p(j1, i1) - g_1p(j0, i1) * g_1p(j1, i0)
                ra.append(acc)
                ca.append(acc - disc)
            pw_raw.append(float(np.mean(ra)))
            pw_conn.append(float(np.mean(ca)))

        s_pw_nl = float(sum(pw_conn[2:])) if len(pw_conn) > 2 else 0.0
        max_conn_sl = max([0.0] + [abs(x) for x in pw_conn])
        return {
            "n_elec_expectation": float(self.n_elec),
            "particle_number_variance": 0.0,
            "hole_doping": self.hole_doping,
            "pair_distances": pw_r,
            "bond_pair_distances": pw_r,
            "pair_triplet_pwave_raw": pw_raw,
            "pair_triplet_pwave_conn": pw_conn,
            "pair_triplet_pwave_conn_nonlocal_sum": s_pw_nl,
            "integrated_nonlocal_pair_conn": {"spinless_triplet_p_wave": s_pw_nl},
            "dominant_pairing_candidate": (
                (
                    "none_free_fermion (non-interacting; connected pair correlations vanish identically)"
                    if max_conn_sl <= 1e-6
                    else "none_free_fermion_degenerate (non-interacting open-shell ground state; "
                    "connected pair correlations are non-zero in an individual degenerate eigenstate)"
                )
                if (abs(self.V) <= 1e-12 and abs(self.V_prime) <= 1e-12)
                else ("spinless_triplet_p_wave" if s_pw_nl > 1e-4 else "none_enhancing (Luttinger / CDW regime)")
            ),
        }

    def _hopping_components(self) -> List[List[int]]:
        """Sites connected by hopping (more than one piece when a vacancy cuts a chain)."""
        vac = set(self.vacancy_sites)
        bonds = list(self.nn_bonds()) + (list(self.nnn_bonds()) if abs(self.t_prime) > 1e-15 else [])
        left = [x for x in range(self.n_sites) if x not in vac]
        comps: List[List[int]] = []
        while left:
            comp = {left[0]}
            while True:
                more = {b for a, b in [*bonds, *[(j, i) for i, j in bonds]] if a in comp and b not in vac} - comp
                if not more:
                    break
                comp |= more
            comps.append(sorted(comp))
            left = [x for x in left if x not in comp]
        return comps

    def _particle_partitions(self, comps: List[List[int]]) -> List[Tuple[Tuple[int, ...], ...]]:
        """All ways to share the particles (per spin species) among the pieces. Hopping cannot change them."""
        import itertools

        def split(total: int) -> List[Tuple[int, ...]]:
            return [p for p in itertools.product(*[range(min(len(c), total) + 1) for c in comps]) if sum(p) == total]

        return list(itertools.product(*[split(n) for n in ((self.n_up, self.n_down) if self.spinful else (self.n_elec,))]))

    def _build_sector_seed_mps_tensors(
        self, chi_max: int, rng: np.random.Generator, partition: Tuple[Tuple[int, ...], ...] | None = None
    ) -> List[np.ndarray]:
        """
        Builds a diversified initial MPS directly inside the target canonical `(N_up, N_down)` or `N_elec`
        Fock sector by summing `K = min(max(3, chi_max), 8)` distinct physical Slater configurations
        (uniform, paired/clustered, staggered, and random bitstrings) plus tiny `2e-2` parity-even
        pair fluctuations so 2-site DMRG never stagnates on distance-2 spinful hops!
        """
        L = self.n_sites
        P = self.P
        vac_set = set(self.vacancy_sites)
        free_sites = [x for x in range(L) if x not in vac_set]
        n_free = len(free_sites)
        k_states = min(max(3, int(chi_max)), 8)
        bitstrings: List[np.ndarray] = []

        # Detect disconnected hopping components (e.g. when a vacancy cuts a chain into pieces)
        adj_c: Dict[int, List[int]] = {s: [] for s in free_sites}
        for u_b, v_b in self.nn_bonds():
            if u_b in adj_c and v_b in adj_c:
                adj_c[u_b].append(v_b)
                adj_c[v_b].append(u_b)
        if abs(self.t_prime) > 1e-15:
            for u_b, v_b in self.nnn_bonds():
                if u_b in adj_c and v_b in adj_c:
                    adj_c[u_b].append(v_b)
                    adj_c[v_b].append(u_b)
        comps: List[List[int]] = []
        seen_c: set[int] = set()
        for s0 in free_sites:
            if s0 in seen_c:
                continue
            comp: List[int] = []
            stack = [s0]
            seen_c.add(s0)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in adj_c[cur]:
                    if nb not in seen_c:
                        seen_c.add(nb)
                        stack.append(nb)
            comps.append(sorted(comp))

        if len(comps) >= 2:
            def _enum_parts(sizes: List[int], total: int, cap: int = 32) -> List[Tuple[int, ...]]:
                out_p: List[Tuple[int, ...]] = []
                def _rec(idx: int, rem: int, cur: List[int]) -> None:
                    if len(out_p) >= cap:
                        return
                    if idx == len(sizes) - 1:
                        if 0 <= rem <= sizes[idx]:
                            out_p.append(tuple(cur + [rem]))
                        return
                    hi = min(sizes[idx], rem)
                    for k in range(hi + 1):
                        _rec(idx + 1, rem - k, cur + [k])
                _rec(0, total, [])
                return out_p

            c_sizes = [len(c) for c in comps]
            max_comp_states = max(k_states, min(int(chi_max), 24))
            if self.spinful:
                u_parts = _enum_parts(c_sizes, self.n_up, cap=16)
                d_parts = _enum_parts(c_sizes, self.n_down, cap=16)
                for up_t in u_parts:
                    if len(bitstrings) >= max_comp_states:
                        break
                    for dn_t in d_parts:
                        if len(bitstrings) >= max_comp_states:
                            break
                        b_p = np.zeros(P, dtype=np.uint8)
                        for ci, comp in enumerate(comps):
                            for s_u in comp[: up_t[ci]]:
                                b_p[2 * s_u] = 1
                            for s_d in comp[len(comp) - dn_t[ci] :]:
                                b_p[2 * s_d + 1] = 1
                        bitstrings.append(b_p)
            else:
                e_parts = _enum_parts(c_sizes, self.n_elec, cap=max_comp_states)
                for ep_t in e_parts:
                    if len(bitstrings) >= max_comp_states:
                        break
                    b_p = np.zeros(P, dtype=np.uint8)
                    for ci, comp in enumerate(comps):
                        for s_e in comp[: ep_t[ci]]:
                            b_p[s_e] = 1
                    bitstrings.append(b_p)

        def spread_positions(n_tot: int, count: int) -> List[int]:
            if count <= 0:
                return []
            if count >= n_tot:
                return list(range(n_tot))
            return sorted({min(n_tot - 1, int(round((m + 0.5) * n_tot / count - 0.5))) for m in range(count)})

        if self.spinful:
            # 1. Uniformly spread staggered spins (good for repulsive Hubbard)
            b1 = np.zeros(P, dtype=np.uint8)
            u_idx = spread_positions(n_free, self.n_up)
            while len(u_idx) < self.n_up:
                for ix in range(n_free):
                    if ix not in u_idx:
                        u_idx.append(ix)
                        if len(u_idx) == self.n_up:
                            break
            u_pos = [free_sites[ix] for ix in u_idx]
            d_idx_seed = [((n_free - 1 - ix) % n_free) for ix in spread_positions(n_free, self.n_down)]
            d_set: List[int] = []
            for ix in d_idx_seed + list(range(n_free)):
                if len(d_set) == self.n_down:
                    break
                if free_sites[ix] not in d_set:
                    d_set.append(free_sites[ix])
            for x in u_pos:
                b1[2 * x] = 1
            for x in d_set:
                b1[2 * x + 1] = 1
            bitstrings.append(b1)

            # 2. On-site Cooper-paired double-occupancy seed (good for attractive U < 0 Hubbard!)
            b2 = np.zeros(P, dtype=np.uint8)
            n_pairs = min(self.n_up, self.n_down)
            pair_idx = spread_positions(n_free, n_pairs)
            while len(pair_idx) < n_pairs:
                for ix in range(n_free):
                    if ix not in pair_idx:
                        pair_idx.append(ix)
                        if len(pair_idx) == n_pairs:
                            break
            pair_sites = [free_sites[ix] for ix in pair_idx]
            for x in pair_sites:
                b2[2 * x] = 1
                b2[2 * x + 1] = 1
            rem_u = self.n_up - n_pairs
            rem_d = self.n_down - n_pairs
            for x in free_sites:
                if rem_u > 0 and b2[2 * x] == 0:
                    b2[2 * x] = 1
                    rem_u -= 1
                if rem_d > 0 and b2[2 * x + 1] == 0:
                    b2[2 * x + 1] = 1
                    rem_d -= 1
            bitstrings.append(b2)

            # 2b. For 2D ladders/cylinders, add opposite-spin rung-singlet seeds (crucial for repulsive d-wave!)
            if self.is_2d and len(bitstrings) < k_states:
                disjoint_rungs = [
                    (x * self.ly + 2 * yb, x * self.ly + 2 * yb + 1)
                    for x in range(self.lx)
                    for yb in range(self.ly // 2)
                    if (x * self.ly + 2 * yb) not in vac_set and (x * self.ly + 2 * yb + 1) not in vac_set
                ]
                n_r_act = min(self.n_up, self.n_down, len(disjoint_rungs))
                r_sel = spread_positions(len(disjoint_rungs), n_r_act)
                while len(r_sel) < n_r_act:
                    for idx_r in range(len(disjoint_rungs)):
                        if idx_r not in r_sel:
                            r_sel.append(idx_r)
                            if len(r_sel) == n_r_act:
                                break
                for flip_phase in (0, 1):
                    if len(bitstrings) >= k_states and flip_phase == 1:
                        break
                    br = np.zeros(P, dtype=np.uint8)
                    used_u, used_d = 0, 0
                    for m_idx, r_idx in enumerate(r_sel):
                        s0, s1 = disjoint_rungs[r_idx]
                        if ((m_idx + flip_phase) & 1) == 0:
                            br[2 * s0] = 1
                            br[2 * s1 + 1] = 1
                        else:
                            br[2 * s0 + 1] = 1
                            br[2 * s1] = 1
                        used_u += 1
                        used_d += 1
                    for x in free_sites:
                        if used_u < self.n_up and br[2 * x] == 0:
                            br[2 * x] = 1
                            used_u += 1
                        if used_d < self.n_down and br[2 * x + 1] == 0:
                            br[2 * x + 1] = 1
                            used_d += 1
                    if self.U > 0.0 and flip_phase == 0:
                        bitstrings.insert(0, br)
                    else:
                        bitstrings.append(br)

            # 3..K: Random canonical bitstrings
            while len(bitstrings) < k_states:
                bk = np.zeros(P, dtype=np.uint8)
                for x in rng.choice(free_sites, size=self.n_up, replace=False):
                    bk[2 * int(x)] = 1
                for x in rng.choice(free_sites, size=self.n_down, replace=False):
                    bk[2 * int(x) + 1] = 1
                bitstrings.append(bk)
        else:
            b1 = np.zeros(P, dtype=np.uint8)
            pos1_idx = spread_positions(n_free, self.n_elec)
            while len(pos1_idx) < self.n_elec:
                for ix in range(n_free):
                    if ix not in pos1_idx:
                        pos1_idx.append(ix)
                        if len(pos1_idx) == self.n_elec:
                            break
            for ix in pos1_idx:
                b1[free_sites[ix]] = 1
            bitstrings.append(b1)
            while len(bitstrings) < k_states:
                bk = np.zeros(P, dtype=np.uint8)
                for x in rng.choice(free_sites, size=self.n_elec, replace=False):
                    bk[int(x)] = 1
                bitstrings.append(bk)

        if partition is not None:  # seeds with a fixed number of particles on every disconnected piece
            comps = self._hopping_components()
            bitstrings = []
            for _ in range(k_states):
                bk = np.zeros(P, dtype=np.uint8)
                for sp_i, counts in enumerate(partition):
                    for comp, cnt in zip(comps, counts):
                        for x in rng.choice(comp, size=cnt, replace=False):
                            bk[2 * int(x) + sp_i if self.spinful else int(x)] = 1
                bitstrings.append(bk)

        # Build direct-sum rank-K MPS with random complex amplitudes
        n_states = len(bitstrings)
        amps = rng.normal(size=n_states) + 0.3j * rng.normal(size=n_states)
        amps[0] = 1.5 + 0.0j
        amps /= float(np.linalg.norm(amps))

        # Precompute cumulative Z_2^F fermion parity mod 2 up to each mode q so off-diagonal
        # bond-mixing strictly preserves global fermion parity (-1)^N to machine precision (~1e-15)!
        cum_par = np.array([np.cumsum(bs, dtype=np.int64) & 1 for bs in bitstrings], dtype=np.int64)

        tensors: List[np.ndarray] = []
        for q in range(P):
            dl = 1 if q == 0 else n_states
            dr = 1 if q == P - 1 else n_states
            ten = np.zeros((dl, 2, dr), dtype=np.complex128)
            for k_i, bs in enumerate(bitstrings):
                occ_b = int(bs[q])
                rl = 0 if q == 0 else k_i
                rr = 0 if q == P - 1 else k_i
                w = amps[k_i] if q == 0 else 1.0
                ten[rl, occ_b, rr] += w
                # Tiny parity-graded off-diagonal bond-mixing (2e-2) only between channels sharing the exact
                # same cumulative Z_2^F parity after mode q, preventing any odd-parity leakage!
                if dl > 1 and dr > 1:
                    target_p = int(cum_par[k_i, q])
                    partners = [kp for kp in range(dr) if kp != rr and int(cum_par[kp, q]) == target_p]
                    if partners:
                        kp_sel = partners[k_i % len(partners)]
                        ten[rl, occ_b, kp_sel] += 0.02 * (rng.normal() + 0.5j * rng.normal())
            tensors.append(ten)

        # Compress via left-to-right + right-to-left SVD to max bond dim chi_max
        for q in range(P - 1):
            dl, _, dr = tensors[q].shape
            u, sv, vh = np.linalg.svd(tensors[q].reshape(dl * 2, dr), full_matrices=False)
            rk = max(1, min(int(chi_max), len(sv)))
            tensors[q] = u[:, :rk].reshape(dl, 2, rk)
            tensors[q + 1] = np.tensordot(np.diag(sv[:rk]) @ vh[:rk, :], tensors[q + 1], axes=([1], [0]))
        return tensors


class _PenalizedFermionPauliAdapter:
    """Adapter passing `H_penalized` (plus optional unpenalized `phys_table`) to `CliffordAugmentedMPS`."""

    def __init__(
        self,
        num_qubits: int,
        h_table: PauliSumTable,
        *,
        phys_table: PauliSumTable | None = None,
        phys_const: float = 0.0,
    ):
        self.P = int(num_qubits)
        self._h = h_table.copy()
        self.phys_table = phys_table.copy() if phys_table is not None else None
        self.phys_const = float(phys_const)
        self.trial_idx = 0
        self.n_trials = 1
        self.plaquettes: List[List[Tuple[int, str]]] = []
        self.l1 = self.P
        self.l2 = 1
        self.jx = 1.0
        self.jy = 1.0
        self.jz = 1.0
        self.hx = 0.0
        self.hy = 0.0
        self.hz = 0.0
        self.allow_lieb_warmup = False

    def hamiltonian_pauli_table(self) -> PauliSumTable:
        return self._h.copy()

    def plaquette_pauli_table(self) -> PauliSumTable:
        return PauliSumTable.from_terms(self.P, [])

    def build_flux_disentangler(self):
        return [], [], []


def run_fermionic_camps(
    model: FermionicLatticeModel,
    *,
    chi_max: int = 20,
    mode: str = "fermionic_camps",
    n_sweeps: int = 10,
    n_trials: int = 2,
    polish_sweeps: int = 2,
    compute_variance: bool = True,
    compute_magic: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Runs 12-coset Grassmann-even / `Z_2^F` parity-preserving Fermionic CAMPS (`mode="fermionic_camps"`,
    [Yosprakob et al., arXiv:2510.04164]), 4-coset `U(1)_N` number-conserving CAMPS
    (`mode="fermionic_camps_u1"`), or standard Jordan-Wigner 2-site DMRG (`mode="fermionic_mps"`).

    All reported energies, variances `sigma_H^2`, particle numbers, and Wick-subtracted connected
    pair correlation profiles `P_alpha^{conn}(r)` are evaluated strictly on the unpenalized
    physical Hamiltonian `H_phys`.
    """
    m_low = mode.strip().lower()
    if m_low in ("fermionic_camps", "camps", "cagmps"):
        camps_mode = "camps"
        cosets = CL2_PARITY_EVEN_FERMION_COSETS
        coset_label = "parity_even_12_cosets"
    elif m_low in ("fermionic_camps_u1", "camps_u1"):
        camps_mode = "camps"
        cosets = CL2_U1_NUMBER_CONSERVING_COSETS
        coset_label = "u1_number_conserving_4_cosets"
    elif m_low in ("fermionic_mps", "mps", "dmrg"):
        camps_mode = "mps"
        cosets = CL2_PARITY_EVEN_FERMION_COSETS
        coset_label = "identity_mps_baseline"
    else:
        raise ValueError(f"Unknown fermionic variational mode {mode!r}")

    t0 = time.perf_counter()
    c_phys, h_phys = model.physical_hamiltonian_pauli_table()
    _, h_pen = model.sector_penalized_pauli_table()
    adapter = _PenalizedFermionPauliAdapter(model.P, h_pen, phys_table=h_phys, phys_const=c_phys)

    best_solver: CliffordAugmentedMPS | None = None
    best_pen_e = float("inf")
    best_run_info: Dict[str, Any] | None = None
    tot_trials = max(1, int(n_trials))
    adapter.n_trials = tot_trials

    # Pieces without hopping between them (a chain cut by a vacancy): the sweeps cannot move particles from one piece to
    # another, so every way to share the particles is tried in a short run and the best ones are solved in full.
    partitions: List[Any] = [None]
    comps = model._hopping_components()
    if len(comps) >= 2:
        scan: List[Tuple[float, Any]] = []
        for p_i, part in enumerate(model._particle_partitions(comps)):
            rng = np.random.default_rng(int(seed) + 7919 * (p_i + 1))
            chi_s = min(int(chi_max), 16)
            slv = CliffordAugmentedMPS(
                adapter, chi_max=chi_s, mode="mps", use_flux_init=False, seed=int(seed) + p_i,
                init_tensors=model._build_sector_seed_mps_tensors(chi_s, rng, part), cosets=CL2_PARITY_EVEN_FERMION_COSETS,
            )
            scan.append((float(slv.run(n_sweeps=min(int(n_sweeps), 4), polish_sweeps=0)["energy"]), part))
        partitions = [p for _, p in sorted(scan, key=lambda x: x[0])[:3]]

    for tr in range(tot_trials * len(partitions)):
        adapter.trial_idx = tr // len(partitions)
        tr_seed = int(seed) + 1009 * tr
        rng = np.random.default_rng(tr_seed)
        # Every trial starts in a freshly diversified Z_2^F parity-graded canonical multi-Slater seed MPS
        init_ten = model._build_sector_seed_mps_tensors(chi_max, rng, partitions[tr % len(partitions)])
        slv = CliffordAugmentedMPS(
            adapter,
            chi_max=chi_max,
            mode=camps_mode,
            use_flux_init=False,
            seed=tr_seed,
            init_tensors=init_ten,
            cosets=cosets,
        )
        rr = slv.run(n_sweeps=n_sweeps, polish_sweeps=polish_sweeps)
        if float(rr["energy"]) < best_pen_e:
            best_pen_e = float(rr["energy"])
            best_solver = slv
            best_run_info = rr

    assert best_solver is not None and best_run_info is not None

    # 1. Exact unpenalized physical energy <Psi | H_phys | Psi>
    e_phys = c_phys + float(np.sum(best_solver.measure_pauli_table(h_phys)))

    # 2. Exact unpenalized physical variance <Psi | H_phys^2 | Psi> - <Psi | H_phys | Psi>^2
    var_phys: float | None = None
    if compute_variance:
        # (c_phys * I + H_off)^2 = c_phys^2 * I + 2 * c_phys * H_off + H_off^2
        c0_sq, h_off_sq = build_pauli_table_squared(h_phys)
        h_off_exp = e_phys - c_phys
        h2_exp = (c_phys * c_phys) + (2.0 * c_phys * h_off_exp) + c0_sq + float(np.sum(best_solver.measure_pauli_table(h_off_sq)))
        var_phys = max(0.0, h2_exp - e_phys * e_phys)

    # 3. Exact global fermion parity <(-1)^N> = <Z_0 Z_1 ... Z_{P-1}>
    par_tab = PauliSumTable.from_terms(model.P, [(1.0, [(q, "z") for q in range(model.P)])])
    fermion_parity = float(np.sum(best_solver.measure_pauli_table(par_tab)))

    # 4. Batched 1-body, 2-body, and 4-body Wick-subtracted connected pair correlations in O(R * P * chi^3)
    cat = model._build_correlation_pauli_catalog()
    b_tab: PauliSumTable = cat["batched_pauli_table"]
    u_exp = best_solver.measure_pauli_table(b_tab) if b_tab.num_terms > 0 else np.zeros(0, dtype=np.float64)
    row_vals = cat["rows_c0"].copy()
    for r_i, decomp in enumerate(cat["row_decompositions"]):
        for uid, w in decomp:
            row_vals[r_i] += w * float(u_exp[uid])
    corr = model._assemble_correlations_from_row_expectations(row_vals)

    # 5. Stabilizer Renyi Entropy (magic M_2)
    if compute_magic:
        if model.P <= 10:
            magic_m2 = stabilizer_renyi_entropy_exact_statevector(best_solver.to_statevector(), model.P)
        else:
            magic_m2 = stabilizer_renyi_entropy_mps_markov(best_solver.tensors, seed=int(seed) + 4447)
    else:
        magic_m2 = float("nan")

    res: Dict[str, Any] = {
        "energy": e_phys,
        "energy_per_site": e_phys / model.n_remaining_sites,
        "energy_per_spin": e_phys / ((2 if model.spinful else 1) * model.n_remaining_sites),
        "energy_variance": var_phys,
        "half_cut_entropy": float(best_run_info["mps_half_cut_entropy"]),
        "bond_entropies": [float(x) for x in best_solver.bond_entropies],
        "fermion_parity": fermion_parity,
        "fermion_parity_error": abs(fermion_parity - float(model.target_fermion_parity)),
        "disentangle_moves": int(best_run_info["disentangle_moves"]),
        "num_clifford_gates": len(best_solver.clifford_gates),
        "clifford_gates": [[str(g[0]), int(g[1]), int(g[2])] for g in best_solver.clifford_gates],
        "mps_max_entropy": float(best_run_info["mps_max_entropy"]),
        "max_bond_dim_used": int(best_run_info["max_bond_dim_used"]),
        "effective_pauli_terms": int(best_run_info["effective_pauli_terms"]),
        "effective_mean_pauli_weight": float(best_run_info["effective_mean_pauli_weight"]),
        "effective_max_pauli_weight": int(best_run_info["effective_max_pauli_weight"]),
        "effective_mean_pauli_span": float(best_run_info["effective_mean_pauli_span"]),
        "effective_max_pauli_span": int(best_run_info["effective_max_pauli_span"]),
        "coset_group": coset_label,
        "num_cosets": len(cosets) if camps_mode == "camps" else 1,
        "chi_max": int(chi_max),
        "magic_m2": magic_m2,
        "elapsed_s": time.perf_counter() - t0,
    }
    res.update(corr)
    is_nonint = abs(model.U) <= 1e-12 and abs(model.V) <= 1e-12 and abs(model.V_prime) <= 1e-12
    if (
        not is_nonint
        and var_phys is not None
        and var_phys > 0.05 * max(1.0, abs(e_phys))
        and not str(res.get("dominant_pairing_candidate", "")).startswith("none")
    ):
        res["dominant_pairing_candidate"] = "mps_truncated_inconclusive"
    return res
