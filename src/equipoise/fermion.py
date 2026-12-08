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
  2. `FermionicLatticeModel` covering two canonical correlated-fermion families:
     - `'hubbard_1d'`: 1D spinful Hubbard / extended `t-t'-U-V-h_z` chain or ring
       (`L` spatial sites, `P = 2*L` spin-orbitals `(0^, 0v, 1^, 1v, ...)`, canonical
       sector `(N_up, N_down)`).
     - `'tv_chain_1d'`: 1D spinless `t-V-V'` fermion chain or ring (`L` spatial sites,
       `P = L` modes, canonical sector `N_elec`, matching the CAGMPS benchmark of
       Yosprakob, Tu, Okubo, Okunishi & Kim [arXiv:2510.04164]).
  3. Matrix-free canonical sector-projected Lanczos ED (`exact_sector_ed`) scaling up to
     `dim_sector <= 300,000` (e.g. `L = 12` doped spinful Hubbard `2^24` Fock space or
     `L = 18` spinless `t-V`), cross-checked to machine precision against full Jordan-Wigner
     Pauli tables.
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
) -> Tuple[float, float | None, np.ndarray]:
    """2-pass reorthogonalized Lanczos + 2x2 Rayleigh-Ritz gap solver on a canonical fermion sector."""
    if dim <= 0:
        raise ValueError("Sector Hilbert space dimension must be >= 1")
    if dim == 1:
        v1 = np.array([1.0 + 0.0j], dtype=np.complex128)
        e0 = float(np.real(np.vdot(v1, matvec_fn(v1))))
        return e0, None, v1
    if dim <= 256:
        eye = np.eye(dim, dtype=np.complex128)
        h_mat = np.column_stack([matvec_fn(eye[:, c]) for c in range(dim)])
        h_mat = 0.5 * (h_mat + h_mat.conj().T)
        ev, ec = np.linalg.eigh(h_mat)
        e0 = float(ev[0])
        gap = float(max(0.0, ev[1] - ev[0])) if (compute_gap and dim >= 2) else None
        return e0, gap, ec[:, 0].copy()

    def run_pass(v_start: np.ndarray, orth_to: np.ndarray | None = None) -> Tuple[float, np.ndarray]:
        v0 = v_start.copy()
        if orth_to is not None:
            v0 -= np.vdot(orth_to, v0) * orth_to
        v0 /= float(np.linalg.norm(v0))
        m_steps = min(int(max_iter), dim - (1 if orth_to is not None else 0))
        V = np.zeros((m_steps, dim), dtype=np.complex128)
        alphas = np.zeros(m_steps, dtype=np.float64)
        betas = np.zeros(m_steps, dtype=np.float64)
        V[0] = v0
        k_used = m_steps
        prev_e = float("inf")
        for j in range(m_steps):
            w = matvec_fn(V[j])
            if orth_to is not None:
                w -= np.vdot(orth_to, w) * orth_to
            if j > 0:
                w -= betas[j - 1] * V[j - 1]
            aj = float(np.real(np.vdot(V[j], w)))
            alphas[j] = aj
            w -= aj * V[j]
            if orth_to is not None:
                w -= np.vdot(orth_to, w) * orth_to
            if j > 0:
                ov = V[: j + 1].conj() @ w
                w -= ov @ V[: j + 1]
            bj = float(np.linalg.norm(w))
            if (j >= 10 and j % 5 == 0) or bj < 1e-13 or j == m_steps - 1:
                t_mat = np.diag(alphas[: j + 1])
                if j > 0:
                    ib = np.arange(j)
                    t_mat[ib, ib + 1] = betas[:j]
                    t_mat[ib + 1, ib] = betas[:j]
                te, tv = np.linalg.eigh(t_mat)
                cur_e = float(te[0])
                res = bj * abs(float(tv[j, 0]))
                if bj < 1e-13 or (res < tol and abs(cur_e - prev_e) < tol) or j == m_steps - 1:
                    k_used = j + 1
                    break
                prev_e = cur_e
            if j + 1 < m_steps:
                betas[j] = bj
                V[j + 1] = w / bj
        t_mat = np.diag(alphas[:k_used])
        if k_used > 1:
            ib = np.arange(k_used - 1)
            t_mat[ib, ib + 1] = betas[: k_used - 1]
            t_mat[ib + 1, ib] = betas[: k_used - 1]
        te, tv = np.linalg.eigh(t_mat)
        psi = tv[:, 0] @ V[:k_used]
        psi /= float(np.linalg.norm(psi))
        return float(te[0]), psi

    rng = np.random.default_rng(seed)
    v_init0 = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    e0, psi0 = run_pass(v_init0)
    if not compute_gap:
        return e0, None, psi0

    v_init1 = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    _, psi1 = run_pass(v_init1, orth_to=psi0)
    psi1 -= np.vdot(psi0, psi1) * psi0
    n1 = float(np.linalg.norm(psi1))
    if n1 < 1e-13:
        return e0, 0.0, psi0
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
    return float(ev2[0]), float(max(0.0, ev2[1] - ev2[0])), psi_best


def _build_spinless_hop_transitions(
    n_sites: int,
    n_part: int,
    hop_bonds: Sequence[Tuple[int, int, float]],
) -> Tuple[np.ndarray, Dict[int, int], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """
    Enumerates the `comb(n_sites, n_part)` bitmasks (bit `i` = occupation of site `i`, ordered
    `0 .. n_sites-1`) and precomputes vectorized index/sign arrays for all hopping bonds.
    """
    masks = np.array(
        [sum(1 << idx for idx in comb) for comb in combinations(range(n_sites), n_part)],
        dtype=np.int64,
    )
    mask_to_idx: Dict[int, int] = {int(m): idx for idx, m in enumerate(masks)}

    transitions: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i_raw, j_raw, amp in hop_bonds:
        if abs(amp) < 1e-15 or i_raw == j_raw:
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


class FermionicLatticeModel:
    """
    Unified 1D strongly correlated fermionic lattice model (`hubbard_1d` or `tv_chain_1d`)
    providing both exact canonical sector-projected Lanczos ED and Jordan-Wigner Pauli tables
    for 12-coset Grassmann-even `FermionicCAMPS` [Yosprakob et al., arXiv:2510.04164].
    """

    def __init__(
        self,
        family: str = "hubbard_1d",
        n_sites: int = 6,
        *,
        bc: str = "open",
        t: float = 1.0,
        t_prime: float = 0.0,
        U: float = 4.0,
        V: float = 0.0,
        V_prime: float = 0.0,
        hz: float = 0.0,
        n_up: int | None = None,
        n_down: int | None = None,
        n_elec: int | None = None,
    ):
        fam = family.strip().lower()
        if fam not in ("hubbard_1d", "tv_chain_1d"):
            raise ValueError(f"Unsupported fermionic family {family!r}")
        if n_sites < 2:
            raise ValueError("n_sites must be >= 2")
        if bc not in ("open", "periodic"):
            raise ValueError("bc must be 'open' or 'periodic'")

        self.family = fam
        self.n_sites = int(n_sites)
        self.spinful = fam == "hubbard_1d"
        self.P = 2 * self.n_sites if self.spinful else self.n_sites
        self.bc = bc
        self.t = float(t)
        self.t_prime = float(t_prime)
        self.U = float(U) if self.spinful else 0.0
        self.V = float(V)
        self.V_prime = float(V_prime)
        self.hz = float(hz) if self.spinful else 0.0

        if self.spinful:
            if n_up is not None and n_down is not None:
                self.n_up = int(n_up)
                self.n_down = int(n_down)
            elif n_elec is not None:
                ne = int(n_elec)
                self.n_up = (ne + 1) // 2
                self.n_down = ne // 2
            else:
                self.n_up = self.n_sites // 2
                self.n_down = self.n_sites // 2
            if not (0 <= self.n_up <= self.n_sites and 0 <= self.n_down <= self.n_sites):
                raise ValueError(f"Invalid (n_up, n_down)=({self.n_up}, {self.n_down}) for n_sites={self.n_sites}")
            self.n_elec = self.n_up + self.n_down
        else:
            self.n_elec = int(self.n_sites // 2 if n_elec is None else n_elec)
            if not (0 <= self.n_elec <= self.n_sites):
                raise ValueError(f"Invalid n_elec={self.n_elec} for n_sites={self.n_sites}")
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
    def sector_dimension(self) -> int:
        if self.spinful:
            return math.comb(self.n_sites, self.n_up) * math.comb(self.n_sites, self.n_down)
        return math.comb(self.n_sites, self.n_elec)

    @property
    def hole_doping(self) -> float:
        """Hole doping `delta` relative to half-filling (`1` fermion/site for Hubbard, `0.5` for spinless `t-V`)."""
        if self.spinful:
            return 1.0 - (self.n_elec / float(self.n_sites))
        return 0.5 - (self.n_elec / float(self.n_sites))

    @property
    def target_fermion_parity(self) -> int:
        return -1 if (self.n_elec & 1) else 1

    def nn_bonds(self) -> List[Tuple[int, int]]:
        L = self.n_sites
        bonds = [(i, i + 1) for i in range(L - 1)]
        if self.bc == "periodic" and L >= 3:
            bonds.append((L - 1, 0))
        return bonds

    def nnn_bonds(self) -> List[Tuple[int, int]]:
        L = self.n_sites
        if L < 3:
            return []
        bonds = [(i, i + 2) for i in range(L - 2)]
        if self.bc == "periodic" and L >= 5:
            bonds.append((L - 2, 0))
            bonds.append((L - 1, 1))
        elif self.bc == "periodic" and L == 4:
            bonds.append((2, 0))
            bonds.append((3, 1))
        return bonds

    def physical_hamiltonian_pauli_table(self) -> Tuple[float, PauliSumTable]:
        """
        Constructs `(const_shift, H_phys_offdiag)` such that `H_phys = const_shift * I + H_phys_offdiag`
        under site-interleaved Jordan-Wigner mapping (`q = 2*i + sigma` for Hubbard, `q = i` for `t-V`).
        """
        if self._phys_cache is not None:
            return self._phys_cache[0], self._phys_cache[1].copy()

        c0 = 0.0
        terms: List[Tuple[float, List[Tuple[int, str]]]] = []

        if self.spinful:
            for i, j in self.nn_bonds():
                if abs(self.t) > 1e-15:
                    for s in (0, 1):
                        dc, dt = fermion_monomial_hermitian_pauli_terms(
                            self.P, [(2 * i + s, True), (2 * j + s, False)], coeff=-2.0 * self.t
                        )
                        c0 += dc
                        terms.extend(dt)
                if abs(self.V) > 1e-15:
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
                    for s in (0, 1):
                        dc, dt = fermion_monomial_hermitian_pauli_terms(
                            self.P, [(2 * i + s, True), (2 * j + s, False)], coeff=-2.0 * self.t_prime
                        )
                        c0 += dc
                        terms.extend(dt)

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
        else:
            for i, j in self.nn_bonds():
                if abs(self.t) > 1e-15:
                    dc, dt = fermion_monomial_hermitian_pauli_terms(
                        self.P, [(i, True), (j, False)], coeff=-2.0 * self.t
                    )
                    c0 += dc
                    terms.extend(dt)
                if abs(self.V) > 1e-15:
                    # V * (n_i - 1/2)*(n_j - 1/2) = V * (-0.5 Z_i)*(-0.5 Z_j) = +0.25 * V * Z_i Z_j
                    terms.append((+0.25 * self.V, [(i, "z"), (j, "z")]))

            for i, j in self.nnn_bonds():
                if abs(self.t_prime) > 1e-15:
                    dc, dt = fermion_monomial_hermitian_pauli_terms(
                        self.P, [(i, True), (j, False)], coeff=-2.0 * self.t_prime
                    )
                    c0 += dc
                    terms.extend(dt)
                if abs(self.V_prime) > 1e-15:
                    terms.append((+0.25 * self.V_prime, [(i, "z"), (j, "z")]))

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
            else max(10.0, 6.0 * (abs(self.t) + abs(self.t_prime) + abs(self.U) + abs(self.V) + abs(self.V_prime) + 1.0))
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
        if self.spinful:
            groups = [([2 * i for i in range(self.n_sites)], self.n_up), ([2 * i + 1 for i in range(self.n_sites)], self.n_down)]
        else:
            groups = [(list(range(self.n_sites)), self.n_elec)]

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
                    sc = 1.0 if i == j else 2.0  # 0.5*(c_i^dag c_j + c_j^dag c_i) * 2 = Re <c_i^dag c_j> * 2? Wait:
                    # 0.5*(c_i^dag c_j + h.c.) IS Re(<c_i^dag c_j>) directly for coeff=1.0!
                    _ = sc
                    g_up_idx[(i, j)] = register_hermitian_monomial([(2 * i, True), (2 * j, False)], coeff=1.0)
                    g_dn_idx[(i, j)] = register_hermitian_pauli_alias = register_hermitian_monomial([(2 * i + 1, True), (2 * j + 1, False)], coeff=1.0)
                    _ = register_hermitian_pauli_alias
            catalog["g_up"] = g_up_idx
            catalog["g_dn"] = g_dn_idx

            # 2. On-site singlet s-wave pair: Delta_{s,i} = c_{i,dn} c_{i,up} -> <c_{j,up}^dag c_{j,dn}^dag c_{i,dn} c_{i,up}>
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
            bond_singlet: Dict[int, List[Tuple[Tuple[int, int], Tuple[int, int], List[Tuple[float, int]]]]] = {}
            bond_triplet: Dict[int, List[Tuple[Tuple[int, int], Tuple[int, int], int]]] = {}
            for r in range(max_rb):
                bs_list = []
                bt_list = []
                b_max = nb if self.bc == "periodic" else (nb - r)
                for b0 in range(b_max):
                    i0, i1 = bonds[b0]
                    j0, j1 = bonds[(b0 + r) % nb]
                    # Bond singlet: Delta_{bs, b} = (c_{i0,dn} c_{i1,up} - c_{i0,up} c_{i1,dn}) / sqrt(2)
                    # Delta_{bs, b'}^dag Delta_{bs, b} = 0.5 * (A_++ - A_+- - A_-+ + A_--)
                    sub_terms: List[Tuple[float, int]] = [
                        (+0.5, register_hermitian_monomial([(2 * j1, True), (2 * j0 + 1, True), (2 * i0 + 1, False), (2 * i1, False)], 1.0)),
                        (-0.5, register_hermitian_monomial([(2 * j1, True), (2 * j0 + 1, True), (2 * i0, False), (2 * i1 + 1, False)], 1.0)),
                        (-0.5, register_hermitian_monomial([(2 * j1 + 1, True), (2 * j0, True), (2 * i0 + 1, False), (2 * i1, False)], 1.0)),
                        (+0.5, register_hermitian_monomial([(2 * j1 + 1, True), (2 * j0, True), (2 * i0, False), (2 * i1 + 1, False)], 1.0)),
                    ]
                    bs_list.append(((i0, i1), (j0, j1), sub_terms))
                    # Spin-polarized triplet p-wave: Delta_{p, b} = c_{i1, up} c_{i0, up}
                    idx_tp = register_hermitian_monomial(
                        [(2 * j0, True), (2 * j1, True), (2 * i1, False), (2 * i0, False)],
                        1.0,
                    )
                    bt_list.append(((i0, i1), (j0, j1), idx_tp))
                bond_singlet[r] = bs_list
                bond_triplet[r] = bt_list
            catalog["bond_singlet"] = bond_singlet
            catalog["bond_triplet"] = bond_triplet

            # 4. Density-density <n_i n_j> and spin <S_i^z S_j^z> via <Z_q> and <Z_q Z_{q'}>
            z1_idx = {q: register_hermitian_monomial([(q, True), (q, False)], 1.0) for q in range(self.P)}
            nn_idx: Dict[Tuple[int, int], int] = {}
            for q1 in range(self.P):
                for q2 in range(q1, self.P):
                    nn_idx[(q1, q2)] = register_hermitian_monomial([(q1, True), (q1, False), (q2, True), (q2, False)], 1.0)
            catalog["n1"] = z1_idx
            catalog["n2"] = nn_idx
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
            n_up_tot = float(sum(n_up_sites))
            n_dn_tot = float(sum(n_dn_sites))
            n_tot = n_up_tot + n_dn_tot
            n_tot_sq = 0.0
            for q1 in range(self.P):
                for q2 in range(self.P):
                    n_tot_sq += n2_val(q1, q2)
            var_n = max(0.0, n_tot_sq - n_tot * n_tot)
            double_occ = float(np.mean([n2_val(2 * i, 2 * i + 1) for i in range(L)]))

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

            # 2. Bond singlet & triplet p-wave pair correlations (raw & connected)
            bs_r = sorted(cat["bond_singlet"].keys())
            bs_raw: List[float] = []
            bs_conn: List[float] = []
            tp_raw: List[float] = []
            tp_conn: List[float] = []
            for r in bs_r:
                bs_ra, bs_ca = [], []
                for (i0, i1), (j0, j1), sub_t in cat["bond_singlet"][r]:
                    rv = sum(w * float(row_vals[idx]) for w, idx in sub_t)
                    # Wick expansion of 0.5 * <(c_{j1,u}^dag c_{j0,d}^dag - c_{j1,d}^dag c_{j0,u}^dag)(c_{i0,d} c_{i1,u} - c_{i0,u} c_{i1,d})>
                    disc = 0.5 * (
                        g_up(j1, i1) * g_dn(j0, i0)
                        + g_dn(j1, i0) * g_up(j0, i1)
                        + g_up(j1, i0) * g_dn(j0, i1)
                        + g_dn(j1, i1) * g_up(j0, i0)
                    )
                    bs_ra.append(rv)
                    bs_ca.append(rv - disc)
                bs_raw.append(float(np.mean(bs_ra)))
                bs_conn.append(float(np.mean(bs_ca)))

                tp_ra, tp_ca = [], []
                for (i0, i1), (j0, j1), idx_tp in cat["bond_triplet"][r]:
                    rv = float(row_vals[idx_tp])
                    # Wick expansion of <c_{j0,u}^dag c_{j1,u}^dag c_{i1,u} c_{i0,u}>:
                    disc_tp = g_up(j0, i0) * g_up(j1, i1) - g_up(j0, i1) * g_up(j1, i0)
                    tp_ra.append(rv)
                    tp_ca.append(rv - disc_tp)
                tp_raw.append(float(np.mean(tp_ra)))
                tp_conn.append(float(np.mean(tp_ca)))

            # 3. Connected density & spin_zz correlations
            dens_conn: List[float] = []
            spin_zz: List[float] = []
            for r in sw_r:
                dc_a, sz_a = [], []
                i_max = L if self.bc == "periodic" else (L - r)
                for i in range(i_max):
                    j = (i + r) % L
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
                    dc_a.append(ninj - ni * nj)
                    sz_a.append(sisj)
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
            dom_ch = max(channels, key=lambda k: channels[k])
            if channels[dom_ch] <= 1e-4:
                dom_ch = "none_enhancing (repulsive / normal / SDW-CDW regime)"

            return {
                "n_up_expectation": n_up_tot,
                "n_down_expectation": n_dn_tot,
                "n_elec_expectation": n_tot,
                "particle_number_variance": var_n,
                "hole_doping": 1.0 - n_tot / float(L),
                "double_occupancy": double_occ,
                "pair_distances": sw_r,
                "pair_swave_raw": sw_raw,
                "pair_swave_conn": sw_conn,
                "bond_pair_distances": bs_r,
                "pair_bond_singlet_raw": bs_raw,
                "pair_bond_singlet_conn": bs_conn,
                "pair_triplet_pwave_raw": tp_raw,
                "pair_triplet_pwave_conn": tp_conn,
                "density_corr_conn": dens_conn,
                "spin_zz_corr": spin_zz,
                "pair_swave_conn_nonlocal_sum": s_sw_nl,
                "pair_bond_singlet_conn_nonlocal_sum": s_bs_nl,
                "pair_triplet_pwave_conn_nonlocal_sum": s_tp_nl,
                "integrated_nonlocal_pair_conn": channels,
                "dominant_pairing_candidate": dom_ch,
            }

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
        dom_ch = "spinless_triplet_p_wave" if s_pw_nl > 1e-4 else "none_enhancing (Luttinger / CDW regime)"
        return {
            "n_elec_expectation": n_tot,
            "particle_number_variance": var_n,
            "hole_doping": 0.5 - n_tot / float(L),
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
        `comb(L, N_up) * comb(L, N_down)` (or `comb(L, N_elec)`) Fock subspace.
        """
        dim = self.sector_dimension
        if dim > 300_000:
            raise ValueError(f"Canonical sector dimension {dim:,d} exceeds 300,000 limit; use fermionic_camps.")
        t0 = time.perf_counter()
        L = self.n_sites

        hop_bonds: List[Tuple[int, int, float]] = []
        for i, j in self.nn_bonds():
            if abs(self.t) > 1e-15:
                hop_bonds.append((i, j, -self.t))
        for i, j in self.nnn_bonds():
            if abs(self.t_prime) > 1e-15:
                hop_bonds.append((i, j, -self.t_prime))

        if self.spinful:
            u_masks, _, u_trans = _build_spinless_hop_transitions(L, self.n_up, hop_bonds)
            d_masks, _, d_trans = _build_spinless_hop_transitions(L, self.n_down, hop_bonds)
            du = len(u_masks)
            dd = len(d_masks)

            # Diagonal interaction matrix V_diag(iu, id) of shape (du, dd)
            u_occ = np.array([[(int(m) >> i) & 1 for i in range(L)] for m in u_masks], dtype=np.float64)  # (du, L)
            d_occ = np.array([[(int(m) >> i) & 1 for i in range(L)] for m in d_masks], dtype=np.float64)  # (dd, L)
            diag_mat = np.zeros((du, dd), dtype=np.float64)
            if abs(self.U) > 1e-15:
                diag_mat += self.U * (u_occ @ d_occ.T)
            if abs(self.hz) > 1e-15:
                diag_mat -= 0.5 * self.hz * (np.sum(u_occ, axis=1)[:, None] - np.sum(d_occ, axis=1)[None, :])
            if abs(self.V) > 1e-15:
                for i, j in self.nn_bonds():
                    # (n_{i,u} + n_{i,d}) * (n_{j,u} + n_{j,d})
                    diag_mat += self.V * (
                        (u_occ[:, i] * u_occ[:, j])[:, None]
                        + (d_occ[:, i] * d_occ[:, j])[None, :]
                        + np.outer(u_occ[:, i], d_occ[:, j])
                        + np.outer(u_occ[:, j], d_occ[:, i])
                    )

            def matvec(v_flat: np.ndarray) -> np.ndarray:
                psi_mat = v_flat.reshape(du, dd)
                out = diag_mat * psi_mat
                for src, dst, sgn in u_trans:
                    np.add.at(out, dst, sgn[:, None] * psi_mat[src, :])
                for src, dst, sgn in d_trans:
                    np.add.at(out.T, dst, sgn[:, None] * psi_mat[:, src].T)
                return out.reshape(-1)

            e0, gap, psi_sec = _lanczos_hermitian_sector(
                matvec, dim, compute_gap=compute_gap, max_iter=max_iter, tol=tol, seed=seed
            )
            psi_mat = psi_sec.reshape(du, dd)

            # Evaluate half-chain entanglement entropy & correlations
            # For P <= 18, embed into full 2^P interleaved Jordan-Wigner statevector (with exact fermion-swap sign!)
            # so batched Pauli expectations & half-cut S_EE are 100% bit-for-bit aligned with CAMPS!
            if self.P <= 18:
                full_psi = np.zeros(1 << self.P, dtype=np.complex128)
                # Interleaved bit index: qubit q = 2*i + s corresponds to bit (P - 1 - q) in statevector
                u_bit_pos = np.array([1 << (self.P - 1 - (2 * i)) for i in range(L)], dtype=np.int64)
                d_bit_pos = np.array([1 << (self.P - 1 - (2 * i + 1)) for i in range(L)], dtype=np.int64)
                u_full_idx = (u_occ.astype(np.int64) @ u_bit_pos)[:, None]  # (du, 1)
                d_full_idx = (d_occ.astype(np.int64) @ d_bit_pos)[None, :]  # (1, dd)
                # Fermion swap sign between |u>_up |d>_dn (all up before all down) and interleaved (0u,0d,1u,1d,...):
                # Moving each occupied d_i left past occupied u_j with j > i gives (-1)^{sum_{i < j} d_i u_j}!
                tri_upper = np.triu(np.ones((L, L), dtype=np.int64), k=1)  # (i < j)
                swap_par = ((u_occ.astype(np.int64) @ tri_upper.T) @ d_occ.astype(np.int64).T) & 1  # (du, dd)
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
                # Direct sector-basis evaluation for P > 18 (e.g. L = 10, 12 -> P = 20, 24!)
                # Exact half-mode cut P // 2 in interleaved Fock space (works for both even and odd L)
                half_modes = self.P // 2
                l_u = (half_modes + 1) // 2
                l_d = half_modes // 2
                u_l = u_masks & ((1 << l_u) - 1)
                u_r = u_masks >> l_u
                d_l = d_masks & ((1 << l_d) - 1)
                d_r = d_masks >> l_d
                # Swap phase factors into (left | right) mode bipartition:
                # Moving d_l past u_r flips sign by (-1)^{popcount(d_l) * popcount(u_r)}!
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
                "energy_per_site": e0 / L,
                "energy_per_spin": e0 / self.P,
                "energy_variance": 0.0,
                "gap": gap,
                "half_cut_entropy": s_half,
                "fermion_parity": float(self.target_fermion_parity),
                "sector_dimension": dim,
                "magic_m2": magic_m2,
                "elapsed_s": time.perf_counter() - t0,
            }
            res.update(corr)
            return res

        # Spinless 1D t-V sector ED
        masks, mask_to_idx, trans = _build_spinless_hop_transitions(L, self.n_elec, hop_bonds)
        occ = np.array([[(int(m) >> i) & 1 for i in range(L)] for m in masks], dtype=np.float64)
        diag_v = np.zeros(dim, dtype=np.float64)
        if abs(self.V) > 1e-15:
            for i, j in self.nn_bonds():
                diag_v += self.V * (occ[:, i] - 0.5) * (occ[:, j] - 0.5)
        if abs(self.V_prime) > 1e-15:
            for i, j in self.nnn_bonds():
                diag_v += self.V_prime * (occ[:, i] - 0.5) * (occ[:, j] - 0.5)

        def matvec_sl(v_vec: np.ndarray) -> np.ndarray:
            out = diag_v * v_vec
            for src, dst, sgn in trans:
                np.add.at(out, dst, sgn * v_vec[src])
            return out

        e0, gap, psi_sec = _lanczos_hermitian_sector(
            matvec_sl, dim, compute_gap=compute_gap, max_iter=max_iter, tol=tol, seed=seed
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
            "energy_per_site": e0 / L,
            "energy_per_spin": e0 / self.P,
            "energy_variance": 0.0,
            "gap": gap,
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
        """Direct canonical-sector pair & density correlation evaluator for `P > 18` (`L >= 10`)."""
        L = self.n_sites
        u_map = {int(m): idx for idx, m in enumerate(u_masks)}
        d_map = {int(m): idx for idx, m in enumerate(d_masks)}
        prob_u = np.sum(np.abs(psi_mat) ** 2, axis=1)
        prob_d = np.sum(np.abs(psi_mat) ** 2, axis=0)
        n_up_sites = (prob_u @ u_occ).tolist()
        n_dn_sites = (prob_d @ d_occ).tolist()
        double_occ = float(np.sum((np.abs(psi_mat) ** 2) * (u_occ @ d_occ.T)) / L)

        def hop_1p(masks: np.ndarray, m_map: Dict[int, int], is_up: bool, j: int, i: int) -> float:
            if i == j:
                return float(n_up_sites[i] if is_up else n_dn_sites[i])
            p, q = (i, j) if i < j else (j, i)
            between = ((1 << q) - 1) ^ ((1 << (p + 1)) - 1)
            valid = np.flatnonzero(((masks & (1 << i)) != 0) & ((masks & (1 << j)) == 0))
            if len(valid) == 0:
                return 0.0
            sm = masks[valid]
            dm = (sm ^ (1 << i)) | (1 << j)
            d_idx = np.array([m_map[int(x)] for x in dm], dtype=np.int64)
            par = np.bitwise_count((sm & between).astype(np.uint64)) & 1
            sgn = np.where(par == 1, -1.0, 1.0)
            if is_up:
                return float(np.real(np.sum(sgn[:, None] * np.conj(psi_mat[d_idx, :]) * psi_mat[valid, :])))
            return float(np.real(np.sum(sgn[None, :] * np.conj(psi_mat[:, d_idx]) * psi_mat[:, valid])))

        max_r = (L // 2) + 1 if self.bc == "periodic" else L
        sw_r = list(range(max_r))
        sw_raw, sw_conn = [], []
        for r in sw_r:
            ra, ca = [], []
            i_max = L if self.bc == "periodic" else (L - r)
            for i in range(i_max):
                j = (i + r) % L
                if i == j:
                    rv = float(np.sum((np.abs(psi_mat) ** 2) * np.outer(u_occ[:, i], d_occ[:, i])))
                else:
                    p, q = (i, j) if i < j else (j, i)
                    btw = ((1 << q) - 1) ^ ((1 << (p + 1)) - 1)
                    vu = np.flatnonzero(((u_masks & (1 << i)) != 0) & ((u_masks & (1 << j)) == 0))
                    vd = np.flatnonzero(((d_masks & (1 << i)) != 0) & ((d_masks & (1 << j)) == 0))
                    if len(vu) == 0 or len(vd) == 0:
                        rv = 0.0
                    else:
                        du_i = np.array([u_map[int((m ^ (1 << i)) | (1 << j))] for m in u_masks[vu]], dtype=np.int64)
                        dd_i = np.array([d_map[int((m ^ (1 << i)) | (1 << j))] for m in d_masks[vd]], dtype=np.int64)
                        su = np.where((np.bitwise_count((u_masks[vu] & btw).astype(np.uint64)) & 1) == 1, -1.0, 1.0)
                        sd = np.where((np.bitwise_count((d_masks[vd] & btw).astype(np.uint64)) & 1) == 1, -1.0, 1.0)
                        rv = float(
                            np.real(
                                np.sum(
                                    np.outer(su, sd)
                                    * np.conj(psi_mat[np.ix_(du_i, dd_i)])
                                    * psi_mat[np.ix_(vu, vd)]
                                )
                            )
                        )
                disc = hop_1p(u_masks, u_map, True, j, i) * hop_1p(d_masks, d_map, False, j, i)
                ra.append(rv)
                ca.append(rv - disc)
            sw_raw.append(float(np.mean(ra)))
            sw_conn.append(float(np.mean(ca)))

        s_sw_nl = float(sum(sw_conn[1:])) if len(sw_conn) > 1 else 0.0
        dom_ch = "onsite_singlet_s_wave" if s_sw_nl > 1e-4 else "none_enhancing (repulsive / normal / SDW-CDW regime)"
        return {
            "n_up_expectation": float(self.n_up),
            "n_down_expectation": float(self.n_down),
            "n_elec_expectation": float(self.n_elec),
            "particle_number_variance": 0.0,
            "hole_doping": self.hole_doping,
            "double_occupancy": double_occ,
            "pair_distances": sw_r,
            "pair_swave_raw": sw_raw,
            "pair_swave_conn": sw_conn,
            "pair_swave_conn_nonlocal_sum": s_sw_nl,
            "integrated_nonlocal_pair_conn": {"onsite_singlet_s_wave": s_sw_nl},
            "dominant_pairing_candidate": dom_ch,
        }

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
            d_idx = np.array([m_map[int((m ^ (1 << i)) | (1 << j))] for m in sm], dtype=np.int64)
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
                    idx_d = m_map[m4]
                    acc += float(np.real((s1 * s2 * s3 * s4) * np.conj(psi_sec[idx_d]) * psi_sec[idx_s]))
                disc = g_1p(j0, i0) * g_1p(j1, i1) - g_1p(j0, i1) * g_1p(j1, i0)
                ra.append(acc)
                ca.append(acc - disc)
            pw_raw.append(float(np.mean(ra)))
            pw_conn.append(float(np.mean(ca)))

        s_pw_nl = float(sum(pw_conn[2:])) if len(pw_conn) > 2 else 0.0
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
            "dominant_pairing_candidate": "spinless_triplet_p_wave" if s_pw_nl > 1e-4 else "none_enhancing (Luttinger / CDW regime)",
        }

    def _build_sector_seed_mps_tensors(self, chi_max: int, rng: np.random.Generator) -> List[np.ndarray]:
        """
        Builds a diversified initial MPS directly inside the target canonical `(N_up, N_down)` or `N_elec`
        Fock sector by summing `K = min(max(3, chi_max), 8)` distinct physical Slater configurations
        (uniform, paired/clustered, staggered, and random bitstrings) plus tiny `2e-2` parity-even
        pair fluctuations so 2-site DMRG never stagnates on distance-2 spinful hops!
        """
        L = self.n_sites
        P = self.P
        k_states = min(max(3, int(chi_max)), 8)
        bitstrings: List[np.ndarray] = []

        def spread_positions(n_tot: int, count: int) -> List[int]:
            if count <= 0:
                return []
            if count >= n_tot:
                return list(range(n_tot))
            return sorted({min(n_tot - 1, int(round((m + 0.5) * n_tot / count - 0.5))) for m in range(count)})

        if self.spinful:
            # 1. Uniformly spread staggered spins (good for repulsive Hubbard)
            b1 = np.zeros(P, dtype=np.uint8)
            u_pos = spread_positions(L, self.n_up)
            while len(u_pos) < self.n_up:
                for x in range(L):
                    if x not in u_pos:
                        u_pos.append(x)
                        if len(u_pos) == self.n_up:
                            break
            d_pos = [((L - 1 - x) % L) for x in spread_positions(L, self.n_down)]
            d_set: List[int] = []
            for x in d_pos + list(range(L)):
                if len(d_set) == self.n_down:
                    break
                if x not in d_set:
                    d_set.append(x)
            for x in u_pos:
                b1[2 * x] = 1
            for x in d_set:
                b1[2 * x + 1] = 1
            bitstrings.append(b1)

            # 2. On-site Cooper-paired double-occupancy seed (good for attractive U < 0 Hubbard!)
            b2 = np.zeros(P, dtype=np.uint8)
            n_pairs = min(self.n_up, self.n_down)
            pair_sites = spread_positions(L, n_pairs)
            while len(pair_sites) < n_pairs:
                for x in range(L):
                    if x not in pair_sites:
                        pair_sites.append(x)
                        if len(pair_sites) == n_pairs:
                            break
            for x in pair_sites:
                b2[2 * x] = 1
                b2[2 * x + 1] = 1
            rem_u = self.n_up - n_pairs
            rem_d = self.n_down - n_pairs
            for x in range(L):
                if rem_u > 0 and b2[2 * x] == 0:
                    b2[2 * x] = 1
                    rem_u -= 1
                if rem_d > 0 and b2[2 * x + 1] == 0:
                    b2[2 * x + 1] = 1
                    rem_d -= 1
            bitstrings.append(b2)

            # 3..K: Random canonical bitstrings
            while len(bitstrings) < k_states:
                bk = np.zeros(P, dtype=np.uint8)
                for x in rng.choice(L, size=self.n_up, replace=False):
                    bk[2 * int(x)] = 1
                for x in rng.choice(L, size=self.n_down, replace=False):
                    bk[2 * int(x) + 1] = 1
                bitstrings.append(bk)
        else:
            b1 = np.zeros(P, dtype=np.uint8)
            pos1 = spread_positions(L, self.n_elec)
            while len(pos1) < self.n_elec:
                for x in range(L):
                    if x not in pos1:
                        pos1.append(x)
                        if len(pos1) == self.n_elec:
                            break
            for x in pos1:
                b1[x] = 1
            bitstrings.append(b1)
            while len(bitstrings) < k_states:
                bk = np.zeros(P, dtype=np.uint8)
                for x in rng.choice(L, size=self.n_elec, replace=False):
                    bk[int(x)] = 1
                bitstrings.append(bk)

        # Build direct-sum rank-K MPS with random complex amplitudes
        amps = rng.normal(size=k_states) + 0.3j * rng.normal(size=k_states)
        amps[0] = 1.5 + 0.0j
        amps /= float(np.linalg.norm(amps))

        # Precompute cumulative Z_2^F fermion parity mod 2 up to each mode q so off-diagonal
        # bond-mixing strictly preserves global fermion parity (-1)^N to machine precision (~1e-15)!
        cum_par = np.array([np.cumsum(bs, dtype=np.int64) & 1 for bs in bitstrings], dtype=np.int64)

        tensors: List[np.ndarray] = []
        for q in range(P):
            dl = 1 if q == 0 else k_states
            dr = 1 if q == P - 1 else k_states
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
    """Adapter passing `H_penalized` to `CliffordAugmentedMPS`."""

    def __init__(self, num_qubits: int, h_table: PauliSumTable):
        self.P = int(num_qubits)
        self._h = h_table.copy()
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
    adapter = _PenalizedFermionPauliAdapter(model.P, h_pen)

    best_solver: CliffordAugmentedMPS | None = None
    best_pen_e = float("inf")
    best_run_info: Dict[str, Any] | None = None

    for tr in range(max(1, int(n_trials))):
        tr_seed = int(seed) + 1009 * tr
        rng = np.random.default_rng(tr_seed)
        # Every trial starts in a freshly diversified Z_2^F parity-graded canonical multi-Slater seed MPS
        init_ten = model._build_sector_seed_mps_tensors(chi_max, rng)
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
        "energy_per_site": e_phys / model.n_sites,
        "energy_per_spin": e_phys / model.P,
        "energy_variance": var_phys,
        "half_cut_entropy": float(best_run_info["mps_half_cut_entropy"]),
        "bond_entropies": [float(x) for x in best_solver.bond_entropies],
        "fermion_parity": fermion_parity,
        "fermion_parity_error": abs(fermion_parity - float(model.target_fermion_parity)),
        "disentangle_moves": int(best_run_info["disentangle_moves"]),
        "num_clifford_gates": len(best_solver.clifford_gates),
        "coset_group": coset_label,
        "num_cosets": len(cosets) if camps_mode == "camps" else 1,
        "chi_max": int(chi_max),
        "magic_m2": magic_m2,
        "elapsed_s": time.perf_counter() - t0,
    }
    res.update(corr)
    return res
