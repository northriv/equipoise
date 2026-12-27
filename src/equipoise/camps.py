# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
camps.py — Clifford Circuits Augmented Matrix Product States (CAMPS) & Flux-Syndrome
Stabilizer Disentangling for the Magnetic-Field Kitaev Honeycomb Model.

Implements:
  1. `PauliSumTable`: Bit-level weighted Hermitian Pauli-string representation
     `H_eff = C^dag H C = sum_m w_m (-1)^{s_m} P_m` with exact mod-4 Clifford conjugation,
     avoiding MPO bond-dimension blowup under non-local Clifford transformations.
  2. `build_kitaev_flux_disentangler` (`C_flux`): Analytical symplectic stabilizer circuit
     mapping all independent hexagonal plaquette operators `W_p -> +Z_{q_p}`, decoupling
     the Z_2 gauge-loop entanglement (`~P/2` qubits collapse to `|0>` at zero field) and
     reducing flux measurements under magnetic fields to single-site `<Z_{q_p}>` readouts.
  3. `CliffordAugmentedMPS` (`CAMPS`): Unified 2-site DMRG + 20-coset `Cl_2 / (Cl_1 x Cl_1)`
     two-qubit Clifford disentangler (`|\psi> = C |\phi_MPS(chi)>`), supporting direct
     head-to-head comparison across `"mps"`, `"flux_mps"`, and `"camps"` modes.
  4. `KitaevMagneticHoneycomb`: Torus / cylinder / open-flake Kitaev honeycomb model in an
     arbitrary Zeeman field `H = H_K - sum_i h . sigma_i`, including matrix-free `2^P`
     Lanczos exact diagonalization (`P <= 18`) and exact zero-field Majorana benchmarks.

References:
  - X. Qian, J. Huang, and M. Qin, Phys. Rev. Lett. 133, 170402 (2024) [arXiv:2405.09217].
  - X. Li, X. Qian, and M. Qin, Phys. Rev. B (2026) [doi:10.1103/7tdt-kx4l, arXiv:2511.20261].
  - A. Kitaev, Ann. Phys. 321, 2 (2006) [arXiv:cond-mat/0506438].
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .stm import (
    current_bound_run,
    stm_check_stopped,
    stm_publish_krylov_step,
    stm_publish_variational_sweep,
)

CliffordGate = Tuple[str, int, int]

# Single-qubit Pauli matrices indexed by (x, z): (0,0)=I, (1,0)=X, (0,1)=Z, (1,1)=Y
_PAULI_MATS = np.array(
    [
        [[1.0, 0.0], [0.0, 1.0]],  # 0: I (x=0, z=0)
        [[0.0, 1.0], [1.0, 0.0]],  # 1: X (x=1, z=0)
        [[1.0, 0.0], [0.0, -1.0]],  # 2: Z (x=0, z=1)
        [[0.0, -1.0j], [1.0j, 0.0]],  # 3: Y (x=1, z=1)
    ],
    dtype=np.complex128,
)

_PAULI_2Q_MATS = np.empty((16, 4, 4), dtype=np.complex128)
for _p0 in range(4):
    for _p1 in range(4):
        _PAULI_2Q_MATS[(_p0 << 2) | _p1] = np.kron(_PAULI_MATS[_p0], _PAULI_MATS[_p1])


def _pauli_code(x_bit: int, z_bit: int) -> int:
    return int(x_bit) | (int(z_bit) << 1)


@dataclass(frozen=True)
class TwoQubitCliffordCoset:
    """Representative `w` of a left coset `w (Cl_1 x Cl_1)` in `Cl_2` (`20` total)."""

    gates: Tuple[CliffordGate, ...]
    unitary: np.ndarray  # (4, 4) complex128 unitary w
    unitary_dag: np.ndarray  # (4, 4) complex128 w^dag


def _gate_unitary_2q(op: str, q0: int, q1: int) -> np.ndarray:
    h1 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    s1 = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
    sdg1 = np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)
    i1 = np.eye(2, dtype=np.complex128)
    if op in ("H", "S", "SDG"):
        g = h1 if op == "H" else (s1 if op == "S" else sdg1)
        return np.kron(g, i1) if q0 == 0 else np.kron(i1, g)
    if op == "CX":
        if q0 == 0 and q1 == 1:
            return np.array(
                [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
                dtype=np.complex128,
            )
        if q0 == 1 and q1 == 0:
            return np.array(
                [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]],
                dtype=np.complex128,
            )
    raise ValueError(f"Unsupported 2-qubit generator gate: {(op, q0, q1)}")


def _symp_mat_2q_for_gates(gates: Sequence[CliffordGate]) -> Tuple[int, ...]:
    """Returns the 4x4 F_2 symplectic matrix of Heisenberg action `P -> U^dag P U` on `(X0, X1, Z0, Z1)`."""
    x = np.array([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=np.uint8)
    z = np.array([[0, 0], [0, 0], [1, 0], [0, 1]], dtype=np.uint8)
    s = np.zeros(4, dtype=np.uint8)
    tab = PauliSumTable(2, x, z, s, np.ones(4, dtype=np.float64))
    tab.conjugate_gates_in_place(gates, adjoint=True)
    mat = np.hstack([tab.x_bits, tab.z_bits]).reshape(-1)
    return tuple(int(v) for v in mat)


def _mul_f2_4x4(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    ma = np.array(a, dtype=np.uint8).reshape(4, 4)
    mb = np.array(b, dtype=np.uint8).reshape(4, 4)
    mc = (ma @ mb) & 1
    return tuple(int(v) for v in mc.reshape(-1))


def _build_cl2_entangling_cosets() -> Tuple[TwoQubitCliffordCoset, ...]:
    """
    Enumerates `Sp(4, F_2)` (`720` symplectic transformations) by shortest gate depth and
    quotients by local single-qubit Cliffords `Sp(2, F_2) x Sp(2, F_2)` (`36` transformations),
    producing the exact `20` entanglement-distinct 2-qubit Clifford coset representatives.
    """
    local_gens: List[CliffordGate] = [("H", 0, -1), ("S", 0, -1), ("H", 1, -1), ("S", 1, -1)]
    all_gens: List[CliffordGate] = local_gens + [("CX", 0, 1), ("CX", 1, 0)]

    id_key = _symp_mat_2q_for_gates([])
    local_sub: set[Tuple[int, ...]] = {id_key}
    q_loc: List[List[CliffordGate]] = [[]]
    head = 0
    while head < len(q_loc):
        seq = q_loc[head]
        head += 1
        for g in local_gens:
            nxt = seq + [g]
            k = _symp_mat_2q_for_gates(nxt)
            if k not in local_sub:
                local_sub.add(k)
                q_loc.append(nxt)
    if len(local_sub) != 36:
        raise RuntimeError(f"Expected 36 local Sp(2)xSp(2) elements, got {len(local_sub)}")

    # Note: `_symp_mat_2q_for_gates(u)` computes S(u) for `P -> u^dag P u`.
    # Replacing `u -> u * L` (`L in Cl_1 x Cl_1`) maps `u^dag P u -> L^dag (u^dag P u) L`,
    # i.e. `S(u * L) = S(u) @ S(L)` (Wait: row `r` of S(u) is image of basis Pauli `e_r` under u^dag . u;
    # applying L^dag . L after u^dag . u multiplies row `r` on the RIGHT by S(L): `S(u*L) = S(u) @ S(L)`!).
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
    if len(seen_sp4) != 720:
        raise RuntimeError(f"Expected 720 Sp(4, F_2) elements, got {len(seen_sp4)}")

    cosets: List[TwoQubitCliffordCoset] = []
    visited_cosets: set[Tuple[int, ...]] = set()
    # Process in BFS order so each coset gets a minimal-depth circuit (with identity first).
    for k in queue:
        canon = min(_mul_f2_4x4(k, loc_k) for loc_k in local_sub)
        if canon not in visited_cosets:
            visited_cosets.add(canon)
            seq, u_mat = seen_sp4[k]
            cosets.append(
                TwoQubitCliffordCoset(
                    gates=seq,
                    unitary=u_mat,
                    unitary_dag=u_mat.conj().T.copy(),
                )
            )
    if len(cosets) != 20:
        raise RuntimeError(f"Expected 20 Cl_2/(Cl_1 x Cl_1) cosets, got {len(cosets)}")
    return tuple(cosets)


class PauliSumTable:
    """
    Weighted sum of `M` Hermitian `P`-qubit Pauli strings:
      `H = sum_{m=0}^{M-1} weights[m] * (-1)^{signs[m]} * bigotimes_{q=0}^{P-1} sigma_q^{(x[m,q], z[m,q])}`
    where `(0,0)=I, (1,0)=X, (0,1)=Z, (1,1)=Y`.
    """

    def __init__(
        self,
        num_qubits: int,
        x_bits: np.ndarray,
        z_bits: np.ndarray,
        signs: np.ndarray,
        weights: np.ndarray,
    ):
        self.num_qubits = int(num_qubits)
        self.x_bits = np.asarray(x_bits, dtype=np.uint8).copy()
        self.z_bits = np.asarray(z_bits, dtype=np.uint8).copy()
        self.signs = (np.asarray(signs, dtype=np.uint8) & 1).copy()
        self.weights = np.asarray(weights, dtype=np.float64).copy()
        m = len(self.weights)
        if self.x_bits.shape != (m, self.num_qubits) or self.z_bits.shape != (m, self.num_qubits):
            raise ValueError("x_bits and z_bits must have shape (M, num_qubits)")
        if self.signs.shape != (m,):
            raise ValueError("signs must have shape (M,)")

    @property
    def num_terms(self) -> int:
        return int(len(self.weights))

    def copy(self) -> "PauliSumTable":
        return PauliSumTable(self.num_qubits, self.x_bits, self.z_bits, self.signs, self.weights)

    @classmethod
    def from_terms(cls, num_qubits: int, terms: Sequence[Tuple[float, Sequence[Tuple[int, str]]]]) -> "PauliSumTable":
        """Builds a `PauliSumTable` from `(weight, [(qubit, 'x'|'y'|'z'), ...])` terms on distinct sites."""
        m = len(terms)
        x = np.zeros((m, num_qubits), dtype=np.uint8)
        z = np.zeros((m, num_qubits), dtype=np.uint8)
        s = np.zeros(m, dtype=np.uint8)
        w = np.zeros(m, dtype=np.float64)
        for idx, (coeff, ops) in enumerate(terms):
            val = float(coeff)
            if val < 0.0:
                s[idx] = 1
                w[idx] = -val
            else:
                w[idx] = val
            for q, ch in ops:
                qi = int(q)
                if not (0 <= qi < num_qubits):
                    raise ValueError(f"Qubit index {qi} out of range [0, {num_qubits}) in PauliSumTable.from_terms")
                c_low = ch.lower()
                if x[idx, qi] or z[idx, qi]:
                    raise ValueError(f"Duplicate qubit {qi} inside single Pauli term")
                if c_low == "x":
                    x[idx, qi] = 1
                elif c_low == "z":
                    z[idx, qi] = 1
                elif c_low == "y":
                    x[idx, qi] = 1
                    z[idx, qi] = 1
                else:
                    raise ValueError(f"Unknown Pauli axis {ch!r}")
        return cls(num_qubits, x, z, s, w)

    def signed_weights(self) -> np.ndarray:
        return np.where(self.signs == 1, -self.weights, self.weights)

    def to_terms(self, *, tol: float = 1.0e-12, combine: bool = True) -> List[Tuple[float, Tuple[Tuple[int, str], ...]]]:
        """
        Readable form of the operator: `[(coefficient, ((qubit, 'X'|'Y'|'Z'), ...)), ...]`, sorted by
        the number of qubits a term acts on, then by qubit. Identical Pauli strings are added together
        when `combine=True`, and terms with `|coefficient| <= tol` are dropped. The empty tuple is the
        identity. `PauliSumTable.from_terms(num_qubits, table.to_terms())` rebuilds the same operator.
        """
        letters = {(1, 0): "X", (0, 1): "Z", (1, 1): "Y"}
        sw = self.signed_weights()
        acc: Dict[Tuple[Tuple[int, str], ...], float] = {}
        order: List[Tuple[Tuple[int, str], ...]] = []
        out: List[Tuple[float, Tuple[Tuple[int, str], ...]]] = []
        for m_i in range(self.num_terms):
            ops = tuple(
                (int(q), letters[(int(self.x_bits[m_i, q]), int(self.z_bits[m_i, q]))])
                for q in range(self.num_qubits)
                if self.x_bits[m_i, q] or self.z_bits[m_i, q]
            )
            if not combine:
                out.append((float(sw[m_i]), ops))
            elif ops in acc:
                acc[ops] += float(sw[m_i])
            else:
                acc[ops] = float(sw[m_i])
                order.append(ops)
        if combine:
            out = [(acc[ops], ops) for ops in order]
        out = [(c, ops) for c, ops in out if abs(c) > float(tol)]
        out.sort(key=lambda t: (len(t[1]), tuple(q for q, _ in t[1]), tuple(ch for _, ch in t[1])))
        return out

    def format(self, *, max_terms: int | None = 40, tol: float = 1.0e-12, digits: int = 6, one_based: bool = False) -> str:
        """
        One term per line, e.g. `+0.250000  Z0 Z1`. `max_terms` limits the number of lines (the largest
        `|coefficient|` are kept and the number of omitted terms is stated); `one_based=True` numbers
        qubits from 1. Use it to read a Hamiltonian before and after a frame change, for example
        `CliffordFrame.from_camps_solver(solver).transform_pauli_table(h)[1].format()`.
        """
        terms = self.to_terms(tol=tol)
        shown = terms
        omitted = 0
        if max_terms is not None and len(terms) > int(max_terms):
            keep = sorted(terms, key=lambda t: -abs(t[0]))[: int(max_terms)]
            keep_set = {ops for _, ops in keep}
            shown = [t for t in terms if t[1] in keep_set]
            omitted = len(terms) - len(shown)
        off = 1 if one_based else 0
        lines = []
        for coeff, ops in shown:
            body = " ".join(f"{ch}{q + off}" for q, ch in ops) if ops else "I"
            lines.append(f"{coeff:+.{int(digits)}f}  {body}")
        if omitted:
            lines.append(f"... {omitted} more terms with smaller |coefficient| ({len(terms)} in total)")
        return "\n".join(lines) if lines else "0"

    def conjugate_gate_in_place(self, op: str, q0: int, q1: int = -1, *, adjoint: bool = True) -> None:
        """
        Updates every Pauli string `P_m` in-place:
          - `adjoint=True` (Heisenberg): `P_m <- U^dag P_m U`
          - `adjoint=False` (Schrodinger): `P_m <- U P_m U^dag`
        """
        x = self.x_bits
        z = self.z_bits
        s = self.signs
        if op == "H":
            xq = x[:, q0].copy()
            zq = z[:, q0].copy()
            s ^= xq & zq
            x[:, q0] = zq
            z[:, q0] = xq
        elif op in ("S", "SDG"):
            heis_s = (op == "S" and adjoint) or (op == "SDG" and not adjoint)
            xq = x[:, q0]
            zq = z[:, q0]
            if heis_s:
                # S^dag X S = -Y, S^dag Y S = +X, S^dag Z S = +Z
                s ^= xq & (np.uint8(1) ^ zq)
            else:
                # S X S^dag = +Y, S Y S^dag = -X, S Z S^dag = +Z
                s ^= xq & zq
            z[:, q0] = zq ^ xq
        elif op == "X":
            s ^= z[:, q0]
        elif op == "Z":
            s ^= x[:, q0]
        elif op == "Y":
            s ^= x[:, q0] ^ z[:, q0]
        elif op == "CX":
            c, t = int(q0), int(q1)
            xc = x[:, c]
            zc = z[:, c]
            xt = x[:, t]
            zt = z[:, t]
            s ^= xc & zt & (xt ^ zc ^ np.uint8(1))
            x[:, t] = xt ^ xc
            z[:, c] = zc ^ zt
        else:
            raise ValueError(f"Unsupported Clifford gate {op!r}")

    def conjugate_gates_in_place(self, gates: Sequence[CliffordGate], *, adjoint: bool = True) -> None:
        if adjoint:
            for op, q0, q1 in gates:
                self.conjugate_gate_in_place(op, q0, q1, adjoint=True)
        else:
            for op, q0, q1 in reversed(gates):
                self.conjugate_gate_in_place(op, q0, q1, adjoint=False)

    def apply_to_statevector(self, psi: np.ndarray) -> np.ndarray:
        """Applies `H |psi>` on a `2^P` statevector (`P <= 18`) in matrix-free `O(M * 2^P)` time."""
        p = self.num_qubits
        dim = 1 << p
        vec = np.asarray(psi, dtype=np.complex128).reshape(dim)
        idx = np.arange(dim, dtype=np.uint32)
        out = np.zeros(dim, dtype=np.complex128)
        sw = self.signed_weights()
        for m in range(self.num_terms):
            wm = float(sw[m])
            if wm == 0.0:
                continue
            x_mask = 0
            z_mask = 0
            n_y = 0
            xm = self.x_bits[m]
            zm = self.z_bits[m]
            for q in range(p):
                xb = int(xm[q])
                zb = int(zm[q])
                if xb or zb:
                    bit = 1 << (p - 1 - q)
                    if xb:
                        x_mask |= bit
                    if zb:
                        z_mask |= bit
                    if xb and zb:
                        n_y += 1
            phase = wm * ((-1j) ** (n_y & 3))
            z_par = np.bitwise_count(idx & np.uint32(z_mask)) & 1
            z_sgn = np.where(z_par == 1, -1.0, 1.0)
            out += phase * z_sgn * vec[idx ^ np.uint32(x_mask)]
        return out


def _build_cl2_fermionic_cosets() -> Tuple[Tuple[TwoQubitCliffordCoset, ...], Tuple[TwoQubitCliffordCoset, ...]]:
    """
    Constructs the Grassmann-even / fermion-parity-preserving (`[w, Z_0 Z_1] = 0`) 2-mode Clifford
    coset hierarchy under Jordan-Wigner [Yosprakob et al., arXiv:2510.04164]:
      1. `parity_even_12`: All `48 / 4 = 12` inequivalent 2-site Clifford representatives in
         `Stab_{Sp(4, F_2)}(Z_0 Z_1) / (Stab_{Sp(2)}(Z_0) x Stab_{Sp(2)}(Z_1))`, every one of which
         satisfies `w^dag (Z_0 Z_1) w = +Z_0 Z_1` (strictly preserving global fermion parity `(-1)^N`
         AND leaving all distant Jordan-Wigner strings `... Z_k Z_{k+1} ...` strictly invariant).
      2. `u1_conserving_4`: The `4`-element subset that additionally commutes with two-mode particle
         number `n_0 + n_1 = I - 0.5*(Z_0 + Z_1)` (`I`, `CZ`, `SWAP`, `fSWAP`).
    """
    all_gens: List[CliffordGate] = [
        ("H", 0, -1),
        ("S", 0, -1),
        ("H", 1, -1),
        ("S", 1, -1),
        ("CX", 0, 1),
        ("CX", 1, 0),
    ]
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

    v_zz = np.array([0, 0, 1, 1], dtype=np.uint8)
    stab_keys: List[Tuple[int, ...]] = []
    local_par_sub: set[Tuple[int, ...]] = set()
    for k in queue:
        m = np.array(k, dtype=np.uint8).reshape(4, 4)
        if np.array_equal((m[2] ^ m[3]) & 1, v_zz):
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
                local_par_sub.add(k)
    if len(stab_keys) != 48 or len(local_par_sub) != 4:
        raise RuntimeError(f"Expected 48 Stab(Z0Z1) and 4 local parity elements, got {len(stab_keys)}, {len(local_par_sub)}")

    zz_mat = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.complex128)
    n_mat = np.diag([0.0, 1.0, 1.0, 2.0]).astype(np.complex128)
    x0_gate: CliffordGate = ("X", 0, -1)
    x0_u = np.kron(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128), np.eye(2, dtype=np.complex128))

    parity_even_12: List[TwoQubitCliffordCoset] = []
    u1_conserving_4: List[TwoQubitCliffordCoset] = []
    visited: set[Tuple[int, ...]] = set()
    for k in stab_keys:
        canon = min(_mul_f2_4x4(k, loc_k) for loc_k in local_par_sub)
        if canon in visited:
            continue
        visited.add(canon)
        seq, u_mat = seen_sp4[k]
        # Enforce strict Grassmann-evenness w^dag (Z_0 Z_1) w == +Z_0 Z_1 (never -Z_0 Z_1)
        if float(np.real(np.trace((u_mat.conj().T @ zz_mat @ u_mat) @ zz_mat))) < 0.0:
            seq = seq + (x0_gate,)
            u_mat = u_mat @ x0_u
        coset = TwoQubitCliffordCoset(gates=seq, unitary=u_mat, unitary_dag=u_mat.conj().T.copy())
        parity_even_12.append(coset)
        if float(np.linalg.norm(u_mat.conj().T @ n_mat @ u_mat - n_mat)) < 1e-12:
            u1_conserving_4.append(coset)

    if len(parity_even_12) != 12 or len(u1_conserving_4) != 4:
        raise RuntimeError(f"Expected (12, 4) fermionic cosets, got ({len(parity_even_12)}, {len(u1_conserving_4)})")
    return tuple(parity_even_12), tuple(u1_conserving_4)


CL2_ENTANGLING_COSETS: Tuple[TwoQubitCliffordCoset, ...] = _build_cl2_entangling_cosets()
CL2_PARITY_EVEN_FERMION_COSETS, CL2_U1_NUMBER_CONSERVING_COSETS = _build_cl2_fermionic_cosets()


def apply_clifford_gates_statevector(
    psi: np.ndarray,
    num_qubits: int,
    gates: Sequence[CliffordGate],
    *,
    inverse: bool = False,
) -> np.ndarray:
    """Applies a Clifford circuit `C |psi>` (`C = g_0 g_1 ... g_{L-1}`, or `C^dag |psi>` if `inverse=True`)."""
    p = int(num_qubits)
    arr = np.asarray(psi, dtype=np.complex128).reshape((2,) * p).copy()
    inv_s2 = 1.0 / math.sqrt(2.0)
    # Since C = g_0 g_1 ... g_{L-1}, C |psi> applies g_{L-1} first down to g_0;
    # C^dag |psi> = g_{L-1}^dag ... g_0^dag |psi> applies g_0^dag first up to g_{L-1}^dag.
    seq = list(gates) if inverse else list(reversed(gates))
    for op, q0, q1 in seq:
        eff_op = op
        if inverse:
            if op == "S":
                eff_op = "SDG"
            elif op == "SDG":
                eff_op = "S"
        arr = np.moveaxis(arr, q0, 0)
        if eff_op == "H":
            a0 = arr[0].copy()
            a1 = arr[1].copy()
            arr[0] = (a0 + a1) * inv_s2
            arr[1] = (a0 - a1) * inv_s2
            arr = np.moveaxis(arr, 0, q0)
        elif eff_op == "S":
            arr[1] *= 1.0j
            arr = np.moveaxis(arr, 0, q0)
        elif eff_op == "SDG":
            arr[1] *= -1.0j
            arr = np.moveaxis(arr, 0, q0)
        elif eff_op == "X":
            a0 = arr[0].copy()
            arr[0] = arr[1]
            arr[1] = a0
            arr = np.moveaxis(arr, 0, q0)
        elif eff_op == "Z":
            arr[1] *= -1.0
            arr = np.moveaxis(arr, 0, q0)
        elif eff_op == "Y":
            a0 = arr[0].copy()
            arr[0] = -1.0j * arr[1]
            arr[1] = 1.0j * a0
            arr = np.moveaxis(arr, 0, q0)
        elif eff_op == "CX":
            arr = np.moveaxis(arr, 0, q0)
            arr = np.moveaxis(arr, (q0, q1), (0, 1))
            tmp = arr[1, 0].copy()
            arr[1, 0] = arr[1, 1]
            arr[1, 1] = tmp
            arr = np.moveaxis(arr, (0, 1), (q0, q1))
        else:
            raise ValueError(f"Unsupported gate {eff_op!r}")
    return arr.reshape(1 << p)


def build_stabilizer_disentangler(
    stabilizers: PauliSumTable,
    *,
    preferred_qubits: Sequence[int] | None = None,
) -> Tuple[List[CliffordGate], List[int], List[int]]:
    """
    Given a `PauliSumTable` of mutually commuting Hermitian Pauli strings `W_0, ..., W_{M-1}`,
    extracts a maximal linearly independent subset `indep_rows` and constructs an exact Clifford
    circuit `C_flux` (as `(op, q0, q1)` gates) such that:
      `C_flux^dag W_{indep_rows[k]} C_flux = +Z_{target_qubits[k]}` for all `k`.

    Returns `(gates, target_qubits, indep_rows)`.
    """
    p = stabilizers.num_qubits
    m = stabilizers.num_terms
    work = stabilizers.copy()
    x = work.x_bits
    z = work.z_bits
    comm = ((x.astype(np.int32) @ z.astype(np.int32).T) + (z.astype(np.int32) @ x.astype(np.int32).T)) & 1
    if np.any(comm != 0):
        raise ValueError("Input stabilizer Pauli strings do not pairwise commute")

    q_order = list(range(p)) if preferred_qubits is None else [int(q) for q in preferred_qubits]
    used_mask = np.zeros(p, dtype=bool)
    target_qubits: List[int] = []
    indep_rows: List[int] = []
    gates: List[CliffordGate] = []

    def emit(op: str, q0: int, q1: int = -1) -> None:
        gates.append((op, int(q0), int(q1)))
        work.conjugate_gate_in_place(op, int(q0), int(q1), adjoint=True)

    for r in range(m):
        piv_q = -1
        for q in q_order:
            if not used_mask[q] and (work.x_bits[r, q] or work.z_bits[r, q]):
                piv_q = q
                break
        if piv_q < 0:
            # Linearly dependent on already-diagonalized {+Z_{q_0}, ..., +Z_{q_{k-1}}} (e.g. prod W_p = +I on T^2)
            continue

        # (a) Convert support on unused `piv_q` to `X_{piv_q}`
        if work.x_bits[r, piv_q] == 0 and work.z_bits[r, piv_q] == 1:
            emit("H", piv_q)
        elif work.x_bits[r, piv_q] == 1 and work.z_bits[r, piv_q] == 1:
            emit("S", piv_q)  # S^dag Y S = +X

        # (b) Clear support on all other UNUSED qubits using CX(piv_q -> q_other)
        for q in range(p):
            if q == piv_q or used_mask[q]:
                continue
            xb = int(work.x_bits[r, q])
            zb = int(work.z_bits[r, q])
            if xb == 0 and zb == 0:
                continue
            if xb == 0 and zb == 1:
                emit("H", q)
            elif xb == 1 and zb == 1:
                emit("S", q)
            emit("CX", piv_q, q)

        # (c) Turn X_{piv_q} into Z_{piv_q}
        emit("H", piv_q)

        # (d) Clear residual Z_{q_prev} on already-used qubits via CX(q_prev -> piv_q),
        #     which leaves +Z_{q_prev} untouched!
        for q_prev in target_qubits:
            if work.z_bits[r, q_prev]:
                emit("CX", q_prev, piv_q)

        # (e) Fix sign so C_flux^dag W_r C_flux == +Z_{piv_q}
        if work.signs[r] == 1:
            emit("X", piv_q)

        used_mask[piv_q] = True
        target_qubits.append(piv_q)
        indep_rows.append(r)

    return gates, target_qubits, indep_rows


class KitaevMagneticHoneycomb:
    """
    2D Kitaev honeycomb compass model in an external Zeeman magnetic field:
      `H = -sum_{<a,b>_alpha} J_alpha sigma_a^alpha sigma_b^alpha - sum_i (h_x sigma_i^x + h_y sigma_i^y + h_z sigma_i^z)`
    supporting torus `("periodic", "periodic")`, cylinder `("open", "periodic")`, and open-flake
    `("open", "open")` boundary conditions (`P = 2 * l1 * l2` spins).

    Note on sign convention:
      - `jx = jy = jz = +1.0`: Ferromagnetic (FM) Kitaev coupling (`-sum sigma^alpha sigma^alpha`).
      - `jx = jy = jz = -1.0`: Antiferromagnetic (AFM) Kitaev coupling (`+sum sigma^alpha sigma^alpha`),
        which exhibits the field-induced intermediate gapless QSL regime for `h || [111]`.
      Both FM and AFM share the exact vortex-free `W_p = +1` ground-state sector at `h = 0`.
    """

    def __init__(
        self,
        l1: int = 3,
        l2: int = 2,
        *,
        jx: float = 1.0,
        jy: float = 1.0,
        jz: float = 1.0,
        h_field: Sequence[float] = (0.0, 0.0, 0.0),
        bc_x: str = "periodic",
        bc_y: str = "periodic",
    ):
        if l1 < 2 or l2 < 2:
            raise ValueError("l1 and l2 must each be >= 2")
        if bc_x not in ("periodic", "open") or bc_y not in ("periodic", "open"):
            raise ValueError("bc_x and bc_y must be 'periodic' or 'open'")
        if len(h_field) != 3:
            raise ValueError("h_field must have 3 components (hx, hy, hz)")
        self.l1 = int(l1)
        self.l2 = int(l2)
        self.P = 2 * self.l1 * self.l2
        self.jx = float(jx)
        self.jy = float(jy)
        self.jz = float(jz)
        self.hx, self.hy, self.hz = float(h_field[0]), float(h_field[1]), float(h_field[2])
        self.bc_x = bc_x
        self.bc_y = bc_y

        self.bonds: List[Tuple[int, int, str, float]] = []
        self._bond_map: Dict[Tuple[int, int], int] = {}
        for r1 in range(self.l1):
            for r2 in range(self.l2):
                a = self.site_index(r1, r2, 0)
                if self.bc_x == "periodic" or (r1 + 1 < self.l1):
                    b = self.site_index(r1 + 1, r2, 1)
                    self._add_bond(a, b, "x", self.jx)
                if self.bc_y == "periodic" or (r2 + 1 < self.l2):
                    b = self.site_index(r1, r2 + 1, 1)
                    self._add_bond(a, b, "y", self.jy)
                b_z = self.site_index(r1, r2, 1)
                self._add_bond(a, b_z, "z", self.jz)

        self.plaquettes: List[List[Tuple[int, str]]] = []
        self.plaquette_coords: List[Tuple[int, int]] = []
        r1_max = self.l1 if self.bc_x == "periodic" else (self.l1 - 1)
        r2_max = self.l2 if self.bc_y == "periodic" else (self.l2 - 1)
        for r1 in range(r1_max):
            for r2 in range(r2_max):
                self.plaquette_coords.append((r1, r2))
                self.plaquettes.append(
                    [
                        (self.site_index(r1, r2, 0), "z"),
                        (self.site_index(r1 + 1, r2, 1), "y"),
                        (self.site_index(r1 + 1, r2, 0), "x"),
                        (self.site_index(r1 + 1, r2 + 1, 1), "z"),
                        (self.site_index(r1, r2 + 1, 0), "y"),
                        (self.site_index(r1, r2 + 1, 1), "x"),
                    ]
                )

    def _add_bond(self, a: int, b: int, ch: str, jv: float) -> None:
        idx = len(self.bonds)
        self.bonds.append((a, b, ch, jv))
        self._bond_map[(a, b)] = idx

    def site_index(self, r1: int, r2: int, sublattice: int) -> int:
        return 2 * (((r1 % self.l1) * self.l2) + (r2 % self.l2)) + int(sublattice)

    @staticmethod
    def field_111(h_mag: float) -> Tuple[float, float, float]:
        """Returns `(hx, hy, hz) = (h_mag, h_mag, h_mag) / sqrt(3)` with Euclidean norm `|h| = |h_mag|`."""
        c = float(h_mag) / math.sqrt(3.0)
        return (c, c, c)

    def hamiltonian_pauli_table(self) -> PauliSumTable:
        """Constructs the exact `PauliSumTable` for `H = H_K + H_B` (`M <= 4.5 * P` terms)."""
        terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        for a, b, ch, jv in self.bonds:
            if jv != 0.0:
                terms.append((-jv, [(a, ch), (b, ch)]))
        for q in range(self.P):
            if self.hx != 0.0:
                terms.append((-self.hx, [(q, "x")]))
            if self.hy != 0.0:
                terms.append((-self.hy, [(q, "y")]))
            if self.hz != 0.0:
                terms.append((-self.hz, [(q, "z")]))
        return PauliSumTable.from_terms(self.P, terms)

    def plaquette_pauli_table(self) -> PauliSumTable:
        """Returns all closed hexagonal plaquette operators `W_p` as a `PauliSumTable`."""
        return PauliSumTable.from_terms(self.P, [(1.0, ops) for ops in self.plaquettes])

    def build_flux_disentangler(self) -> Tuple[List[CliffordGate], List[int], List[int]]:
        """
        Builds the analytical stabilizer disentangler `C_flux` mapping every independent
        hexagonal plaquette `W_p -> +Z_{q_p}`.
        """
        if not self.plaquettes:
            return [], [], []
        return build_stabilizer_disentangler(self.plaquette_pauli_table())

    def zero_field_majorana_ground_energy(self) -> float:
        """
        Computes the exact zero-field (`h = 0`) ground-state energy via Kitaev's free-Majorana reduction.

        - Torus: delegated to `KitaevHoneycombModel.physical_ground_state_energy` (fermion-parity
          projection in every gauge sector; the unprojected flux-free minimum is wrong on, e.g., 2 x 2).
        - Open or cylinder boundaries: unpaired boundary gauge Majoranas make both parities physical, so the
          flux-free sector minimized over the holonomy of each periodic direction is used without projection.
        """
        if self.bc_x == "periodic" and self.bc_y == "periodic":
            from .kitaev import KitaevHoneycombModel

            kh = KitaevHoneycombModel(self.l1, self.l2, jx=float(self.jx), jy=float(self.jy), jz=float(self.jz))
            return float(kh.physical_ground_state_energy()["energy"])
        twists_x = (1, -1) if self.bc_x == "periodic" else (1,)
        twists_y = (1, -1) if self.bc_y == "periodic" else (1,)
        sgn_j = -1.0  # Flipping all link signs if J < 0 preserves W_p = (-1)^6 = +1
        best_e = float("inf")
        for wx in twists_x:
            for wy in twists_y:
                for base_u in (1.0, sgn_j):
                    k_mat = np.zeros((self.P, self.P), dtype=np.float64)
                    for a, b, ch, jv in self.bonds:
                        r1_a = (a // 2) // self.l2
                        r2_a = (a // 2) % self.l2
                        u_e = base_u
                        if self.bc_x == "periodic" and ch == "x" and r1_a == self.l1 - 1:
                            u_e *= float(wx)
                        if self.bc_y == "periodic" and ch == "y" and r2_a == self.l2 - 1:
                            u_e *= float(wy)
                        val = jv * u_e
                        k_mat[a, b] += val
                        k_mat[b, a] -= val
                    ev = np.linalg.eigvalsh(1j * k_mat)
                    e0 = -float(np.sum(ev[self.P // 2 :]))
                    if e0 < best_e:
                        best_e = e0
        return best_e

    def exact_ground_state_ed(
        self,
        *,
        max_iter: int = 220,
        tol: float = 1e-12,
        seed: int = 42,
    ) -> Dict[str, object]:
        """
        Matrix-free `2^P` Lanczos exact diagonalization (`P <= 18`) for arbitrary magnetic field `h`.
        Returns `energy`, `statevector`, `plaquette_fluxes`, `mean_flux`, `magnetization`, and
        `bipartite_entropies` (von Neumann entanglement entropy across cuts `1 .. P-1`).
        """
        if self.P > 18:
            raise ValueError(f"Exact 2^P Lanczos ED supports P <= 18 (got P={self.P})")
        h_tab = self.hamiltonian_pauli_table()
        dim = 1 << self.P
        rng = np.random.default_rng(seed)

        if self.P <= 10:
            # Full exact Hermitian diagonalization for tiny P <= 10
            eye = np.eye(dim, dtype=np.complex128)
            h_dense = np.column_stack([h_tab.apply_to_statevector(eye[:, c]) for c in range(dim)])
            evals, evecs = np.linalg.eigh(h_dense)
            e0 = float(evals[0])
            psi0 = evecs[:, 0].copy()
        else:
            # 2-pass Thick-Restart / Reorthogonalized Lanczos for 10 < P <= 18
            v0 = rng.normal(size=dim) + 1j * rng.normal(size=dim)
            # Project onto W_p = +1 seed component mixed with random noise so h=0 lands cleanly without missing h!=0
            v0 /= np.linalg.norm(v0)
            m_steps = min(int(max_iter), dim)
            V = np.zeros((m_steps, dim), dtype=np.complex128)
            alphas = np.zeros(m_steps, dtype=np.float64)
            betas = np.zeros(m_steps, dtype=np.float64)
            V[0] = v0
            prev_e = float("inf")
            k_used = m_steps
            for j in range(m_steps):
                w = h_tab.apply_to_statevector(V[j])
                if j > 0:
                    w -= betas[j - 1] * V[j - 1]
                aj = float(np.real(np.vdot(V[j], w)))
                alphas[j] = aj
                w -= aj * V[j]
                # Full Gram-Schmidt reorthogonalization against Ritz ghosting
                if j > 0:
                    ov = V[: j + 1].conj() @ w
                    w -= ov @ V[: j + 1]
                bj = float(np.linalg.norm(w))
                if (j >= 12 and (j % 5 == 0)) or bj < 1e-13 or j == m_steps - 1:
                    t_mat = np.diag(alphas[: j + 1])
                    if j > 0:
                        idx_b = np.arange(j)
                        t_mat[idx_b, idx_b + 1] = betas[:j]
                        t_mat[idx_b + 1, idx_b] = betas[:j]
                    te, tv = np.linalg.eigh(t_mat)
                    cur_e = float(te[0])
                    res_est = bj * abs(float(tv[j, 0]))
                    stm_publish_krylov_step(
                        sector_dim=dim,
                        lanczos_iter=j + 1,
                        max_iter=m_steps,
                        ritz_energy_per_spin=cur_e / max(1, self.P),
                        residual_norm=res_est,
                    )
                    if bj < 1e-13 or (res_est < tol and abs(cur_e - prev_e) < tol):
                        k_used = j + 1
                        break
                    prev_e = cur_e
                if j + 1 < m_steps:
                    betas[j] = bj
                    V[j + 1] = w / bj
            t_mat = np.diag(alphas[:k_used])
            if k_used > 1:
                idx_b = np.arange(k_used - 1)
                t_mat[idx_b, idx_b + 1] = betas[: k_used - 1]
                t_mat[idx_b + 1, idx_b] = betas[: k_used - 1]
            te, tv = np.linalg.eigh(t_mat)
            e0 = float(te[0])
            psi0 = tv[:, 0] @ V[:k_used]
            psi0 /= np.linalg.norm(psi0)

        w_tab = self.plaquette_pauli_table()
        fluxes = np.zeros(len(self.plaquettes), dtype=np.float64)
        for p_idx in range(len(self.plaquettes)):
            sub_t = PauliSumTable(
                self.P,
                w_tab.x_bits[p_idx : p_idx + 1],
                w_tab.z_bits[p_idx : p_idx + 1],
                w_tab.signs[p_idx : p_idx + 1],
                np.ones(1, dtype=np.float64),
            )
            fluxes[p_idx] = float(np.real(np.vdot(psi0, sub_t.apply_to_statevector(psi0))))

        mag = np.zeros(3, dtype=np.float64)
        for ax_i, ax_ch in enumerate(("x", "y", "z")):
            m_tab = PauliSumTable.from_terms(self.P, [(1.0 / self.P, [(q, ax_ch)]) for q in range(self.P)])
            mag[ax_i] = float(np.real(np.vdot(psi0, m_tab.apply_to_statevector(psi0))))

        entropies = np.zeros(self.P - 1, dtype=np.float64)
        for cut in range(1, self.P):
            mat_c = psi0.reshape(1 << cut, 1 << (self.P - cut))
            sv = np.linalg.svd(mat_c, compute_uv=False)
            p_sv = sv * sv
            p_sv = p_sv[p_sv > 1e-15]
            entropies[cut - 1] = -float(np.sum(p_sv * np.log(p_sv)))

        return {
            "energy": e0,
            "energy_per_spin": e0 / self.P,
            "statevector": psi0,
            "plaquette_fluxes": fluxes,
            "mean_flux": float(np.mean(fluxes)) if len(fluxes) > 0 else float("nan"),
            "magnetization": mag,
            "mag_111": float(np.sum(mag)) / math.sqrt(3.0),
            "bipartite_entropies": entropies,
            "half_cut_entropy": float(entropies[self.P // 2 - 1]),
        }


def _lanczos_2site(
    matvec_fn,
    v_init: np.ndarray,
    *,
    max_iter: int = 24,
    tol: float = 1e-11,
) -> Tuple[float, np.ndarray]:
    """Short reorthogonalized Hermitian Lanczos solver for 2-site DMRG / CAMPS local updates."""
    v0 = v_init.reshape(-1).astype(np.complex128, copy=True)
    nrm = float(np.linalg.norm(v0))
    if nrm < 1e-14:
        v0 = np.ones_like(v0)
        nrm = float(np.linalg.norm(v0))
    v0 /= nrm
    dim = len(v0)
    if dim <= 16:
        eye = np.eye(dim, dtype=np.complex128)
        h_loc = np.column_stack([matvec_fn(eye[:, c].reshape(v_init.shape)).reshape(-1) for c in range(dim)])
        h_loc = 0.5 * (h_loc + h_loc.conj().T)
        ev, ec = np.linalg.eigh(h_loc)
        return float(ev[0]), ec[:, 0].reshape(v_init.shape)

    m_steps = min(int(max_iter), dim)
    V = np.zeros((m_steps, dim), dtype=np.complex128)
    alphas = np.zeros(m_steps, dtype=np.float64)
    betas = np.zeros(m_steps, dtype=np.float64)
    V[0] = v0
    k_used = m_steps
    prev_e = float("inf")

    for j in range(m_steps):
        w = matvec_fn(V[j].reshape(v_init.shape)).reshape(-1)
        if j > 0:
            w -= betas[j - 1] * V[j - 1]
        aj = float(np.real(np.vdot(V[j], w)))
        alphas[j] = aj
        w -= aj * V[j]
        if j > 0:
            ov = V[: j + 1].conj() @ w
            w -= ov @ V[: j + 1]
        bj = float(np.linalg.norm(w))
        if bj < 1e-13 or j >= 4:
            t_mat = np.diag(alphas[: j + 1])
            if j > 0:
                ib = np.arange(j)
                t_mat[ib, ib + 1] = betas[:j]
                t_mat[ib + 1, ib] = betas[:j]
            te, tv = np.linalg.eigh(t_mat)
            cur_e = float(te[0])
            res_est = bj * abs(float(tv[j, 0]))
            if bj < 1e-13 or (res_est < tol and abs(cur_e - prev_e) < tol) or j == m_steps - 1:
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
    vec = tv[:, 0] @ V[:k_used]
    vec /= np.linalg.norm(vec)
    return float(te[0]), vec.reshape(v_init.shape)


def pauli_table_locality_stats(h_tab: "PauliSumTable") -> Dict[str, float | int]:
    """
    Evaluates Pauli term count `M`, amplitude-weighted mean/max Pauli weight, and
    amplitude-weighted mean/max 1D MPS qubit span `max(q) - min(q)`.
    """
    m = int(h_tab.num_terms)
    if m == 0:
        return {
            "pauli_num_terms": 0,
            "mean_pauli_weight": 0.0,
            "max_pauli_weight": 0,
            "mean_pauli_span": 0.0,
            "max_pauli_span": 0,
        }
    supp = (h_tab.x_bits | h_tab.z_bits) != 0
    weights = np.sum(supp, axis=1)
    w_abs = np.abs(h_tab.weights)
    w_sum = float(np.sum(w_abs))
    spans = np.zeros(m, dtype=np.int32)
    for r in range(m):
        qs = np.flatnonzero(supp[r])
        if len(qs) >= 2:
            spans[r] = int(qs[-1] - qs[0])
    mean_w = float(np.dot(w_abs, weights) / w_sum) if w_sum > 0.0 else float(np.mean(weights))
    mean_s = float(np.dot(w_abs, spans) / w_sum) if w_sum > 0.0 else float(np.mean(spans))
    return {
        "pauli_num_terms": m,
        "mean_pauli_weight": mean_w,
        "max_pauli_weight": int(np.max(weights)),
        "mean_pauli_span": mean_s,
        "max_pauli_span": int(np.max(spans)),
    }


class CliffordAugmentedMPS:
    r"""
    Pure Python + NumPy Clifford Circuits Augmented Matrix Product States (`CAMPS`) solver:
      `|\psi> = C |\phi_MPS(chi)>`
    optimizing `H_eff = C^dag H C` directly in rank-1 `PauliSumTable` form without MPO blowup.

    Modes:
      - `"mps"`: Standard spin-basis 2-site DMRG (`C = I`).
      - `"flux_mps"`: Analytical `C_flux` plaquette stabilizer disentangler + 2-site DMRG.
      - `"camps"`: Analytical `C_flux` (when `use_flux_init=True`) + variational 2-site DMRG
        with 20-coset `Cl_2 / (Cl_1 x Cl_1)` entanglement minimization at every bond update.
    """

    def __init__(
        self,
        model: KitaevMagneticHoneycomb,
        *,
        chi_max: int = 16,
        mode: str = "camps",
        use_flux_init: bool = True,
        svd_cutoff: float = 1e-12,
        seed: int = 42,
        init_clifford_gates: Sequence[CliffordGate] | None = None,
        init_tensors: Sequence[np.ndarray] | None = None,
        cosets: Sequence[TwoQubitCliffordCoset] | None = None,
        bond_cosets: Sequence[Sequence[TwoQubitCliffordCoset]] | None = None,
    ):
        if mode not in ("mps", "flux_mps", "camps"):
            raise ValueError("mode must be 'mps', 'flux_mps', or 'camps'")
        if chi_max < 1:
            raise ValueError("chi_max must be >= 1")
        self.model = model
        self.P = model.P
        self.chi_max = int(chi_max)
        self.mode = mode
        self.cosets: Tuple[TwoQubitCliffordCoset, ...] = tuple(cosets) if cosets is not None else CL2_ENTANGLING_COSETS
        if bond_cosets is not None:
            bc_tuple = tuple(tuple(bc) for bc in bond_cosets)
            if len(bc_tuple) != max(0, self.P - 1):
                raise ValueError(f"bond_cosets must have length P - 1 = {max(0, self.P - 1)}, got {len(bc_tuple)}")
            self.bond_cosets: Tuple[Tuple[TwoQubitCliffordCoset, ...], ...] | None = bc_tuple
        else:
            self.bond_cosets = None
        self.use_flux_init = bool(use_flux_init) if mode == "camps" else (mode == "flux_mps")
        self.svd_cutoff = float(svd_cutoff)
        self.rng = np.random.default_rng(seed)
        self._warm_started = (init_clifford_gates is not None) or (init_tensors is not None)

        self.h_eff = model.hamiltonian_pauli_table()
        self.clifford_gates: List[CliffordGate] = []
        self.flux_qubits: List[int] = []

        if init_clifford_gates is not None:
            self.clifford_gates = list(init_clifford_gates)
            self.h_eff.conjugate_gates_in_place(self.clifford_gates, adjoint=True)
        elif self.use_flux_init:
            f_gates, f_qubits, _ = model.build_flux_disentangler()
            self.clifford_gates.extend(f_gates)
            self.flux_qubits = list(f_qubits)
            self.h_eff.conjugate_gates_in_place(f_gates, adjoint=True)

        if init_tensors is not None:
            raw = [np.array(t, dtype=np.complex128, copy=True) for t in init_tensors]
            for q in range(self.P - 1, 0, -1):
                dl, _, dr = raw[q].shape
                mat = raw[q].reshape(dl, 2 * dr)
                u, s, vh = np.linalg.svd(mat, full_matrices=False)
                rk = len(s)
                raw[q] = vh[:rk].reshape(rk, 2, dr)
                raw[q - 1] = np.tensordot(raw[q - 1], u[:, :rk] * s[None, :rk], axes=([2], [0]))
            raw[0] /= float(np.linalg.norm(raw[0]))
            self.tensors = raw
        else:
            self.tensors = self._init_right_canonical_mps()
        self.bond_entropies = np.zeros(self.P - 1, dtype=np.float64)
        self.energy: float = float("nan")
        self.disentangle_moves: int = 0

    def _init_right_canonical_mps(self) -> List[np.ndarray]:
        """
        Initializes a right-canonical MPS (`sum_s B_s B_s^dag = I`) where analytically decoupled
        flux qubits `q in self.flux_qubits` start strongly biased toward `|0>` (`W_p = +1` Lieb
        sector) while matter qubits carry random `chi_init` superpositions so 2-site DMRG immediately
        explores the full active bond space without getting trapped in rank-1 subspaces.
        """
        flux_set = set(self.flux_qubits)
        strict_lieb_seed = (
            bool(getattr(self.model, "allow_lieb_warmup", True))
            and (int(getattr(self.model, "l1", 1)) >= 3 or int(getattr(self.model, "l2", 1)) >= 3)
        )
        chi0 = min(self.chi_max, 4)
        dims = [1]
        for k in range(1, self.P):
            max_exact = 1 << min(k, self.P - k, 10)
            dims.append(min(chi0, max_exact))
        dims.append(1)

        raw: List[np.ndarray] = []
        for q in range(self.P):
            dl, dr = dims[q], dims[q + 1]
            if q in flux_set and strict_lieb_seed:
                # Start strictly inside Lieb's vortex-free W_p = +1 sector (|0> on Z_{q_p}) on L >= 3 honeycombs;
                # off-diagonal H_B terms and unpinned sweeps freely dress visons for h != 0.
                t = np.zeros((dl, 2, dr), dtype=np.complex128)
                for a in range(min(dl, dr)):
                    t[a, 0, a] = 1.0
            else:
                t = 0.25 * (self.rng.normal(size=(dl, 2, dr)) + 1j * self.rng.normal(size=(dl, 2, dr)))
                inv_s2 = 1.0 / math.sqrt(2.0)
                for a in range(min(dl, dr)):
                    t[a, 0, a] += inv_s2
                    t[a, 1, a] += inv_s2
            raw.append(t)

        # Right-canonicalize from P-1 down to 1 via QR/SVD
        for q in range(self.P - 1, 0, -1):
            dl, _, dr = raw[q].shape
            mat = raw[q].reshape(dl, 2 * dr)
            u, s, vh = np.linalg.svd(mat, full_matrices=False)
            rk = len(s)
            raw[q] = vh[:rk].reshape(rk, 2, dr)
            raw[q - 1] = np.tensordot(raw[q - 1], u[:, :rk] * s[None, :rk], axes=([2], [0]))
        nrm = float(np.linalg.norm(raw[0]))
        raw[0] /= nrm
        return raw

    def _contract_left_step(self, l_prev: np.ndarray, a_ten: np.ndarray, q: int) -> np.ndarray:
        """Updates `L_env` `(M, dl, dl) -> (M, dr, dr)` across left-canonical tensor `a_ten (dl, 2, dr)`."""
        m = self.h_eff.num_terms
        dr = a_ten.shape[2]
        l_next = np.zeros((m, dr, dr), dtype=np.complex128)
        codes = self.h_eff.x_bits[:, q].astype(np.int32) | (self.h_eff.z_bits[:, q].astype(np.int32) << 1)
        a_conj = a_ten.conj()
        for p_code in range(4):
            idx = np.flatnonzero(codes == p_code)
            if len(idx) == 0:
                continue
            # Op_s,s' applied to ket a_ten: O_a[dl, s, dr] = sum_{s'} P_{s, s'} A[dl, s', dr]
            if p_code == 0:
                oa = a_ten
            elif p_code == 1:  # X
                oa = a_ten[:, ::-1, :]
            elif p_code == 2:  # Z
                oa = a_ten.copy()
                oa[:, 1, :] *= -1.0
            else:  # Y
                oa = np.empty_like(a_ten)
                oa[:, 0, :] = -1.0j * a_ten[:, 1, :]
                oa[:, 1, :] = 1.0j * a_ten[:, 0, :]
            # L_next[m, b', b] = sum_{a', a, s} A*[a', s, b'] L_prev[m, a', a] OA[a, s, b]
            # Step 1: tmp[m, a', s, b] = sum_a L_prev[m, a', a] OA[a, s, b]
            oa_flat = oa.reshape(oa.shape[0], 2 * dr)
            tmp = (l_prev[idx] @ oa_flat).reshape(len(idx), a_ten.shape[0], 2, dr)
            a_dag_flat = a_conj.reshape(a_ten.shape[0] * 2, dr).T  # (dr, dl*2)
            l_next[idx] = a_dag_flat[None, :, :] @ tmp.reshape(len(idx), a_ten.shape[0] * 2, dr)
        return l_next

    def _contract_right_step(self, r_next: np.ndarray, b_ten: np.ndarray, q: int) -> np.ndarray:
        """Updates `R_env` `(M, dr, dr) -> (M, dl, dl)` across right-canonical tensor `b_ten (dl, 2, dr)`."""
        m = self.h_eff.num_terms
        dl, _, dr = b_ten.shape
        r_prev = np.zeros((m, dl, dl), dtype=np.complex128)
        codes = self.h_eff.x_bits[:, q].astype(np.int32) | (self.h_eff.z_bits[:, q].astype(np.int32) << 1)
        b_conj = b_ten.conj()
        for p_code in range(4):
            idx = np.flatnonzero(codes == p_code)
            if len(idx) == 0:
                continue
            if p_code == 0:
                ob = b_ten
            elif p_code == 1:
                ob = b_ten[:, ::-1, :]
            elif p_code == 2:
                ob = b_ten.copy()
                ob[:, 1, :] *= -1.0
            else:
                ob = np.empty_like(b_ten)
                ob[:, 0, :] = -1.0j * b_ten[:, 1, :]
                ob[:, 1, :] = 1.0j * b_ten[:, 0, :]
            # R_prev[m, a', a] = sum_{b', b, s} B*[a', s, b'] OB[a, s, b] R_next[m, b, b']
            # Wait: let's check index convention!
            # Total expectation: <phi| P |phi> = sum A*_{a',s,b'} L_{a',a} (O A)_{a,s,b} R_{b', b}
            # so R[b', b] has bra index b' FIRST and ket index b SECOND!
            # Then R_prev[a', a] = sum_{s, b', b} B*[a', s, b'] R_next[b', b] OB[a, s, b]
            # Let tmp[m, a', s, b] = sum_{b'} B*[a', s, b'] R_next[m, b', b]
            bc_flat = b_conj.reshape(dl * 2, dr)  # (dl*2, dr)
            # (dl*2, dr) @ (K, dr, dr) -> (K, dl*2, dr)
            tmp = np.matmul(bc_flat[None, :, :], r_next[idx]).reshape(len(idx), dl, 2, dr)
            # sum_{s, b} tmp[m, a', s, b] * OB[a, s, b]
            tmp_flat = tmp.reshape(len(idx), dl, 2 * dr)
            ob_flat = ob.reshape(dl, 2 * dr).T  # (2*dr, dl)
            r_prev[idx] = np.matmul(tmp_flat, ob_flat[None, :, :])
        return r_prev

    def _make_2site_matvec(self, k: int, l_k: np.ndarray, r_k2: np.ndarray):
        """
        Builds a fast batched 2-site effective Hamiltonian operator on bond `(k, k+1)` by
        collapsing pure-left-identity and pure-right-identity Pauli strings per `(p_k, p_{k+1})`.
        """
        sw = self.h_eff.signed_weights()
        x = self.h_eff.x_bits
        z = self.h_eff.z_bits
        dl = l_k.shape[1]
        dr = r_k2.shape[1]

        if k == 0:
            left_is_id = np.ones(len(sw), dtype=bool)
        else:
            left_is_id = np.all((x[:, :k] | z[:, :k]) == 0, axis=1)
        if k + 2 >= self.P:
            right_is_id = np.ones(len(sw), dtype=bool)
        else:
            right_is_id = np.all((x[:, k + 2 :] | z[:, k + 2 :]) == 0, axis=1)

        c0 = x[:, k].astype(np.int32) | (z[:, k].astype(np.int32) << 1)
        c1 = x[:, k + 1].astype(np.int32) | (z[:, k + 1].astype(np.int32) << 1)
        pair_code = (c0 << 2) | c1

        pure_diag_4x4 = np.zeros((4, 4), dtype=np.complex128)
        left_collapsed: List[Tuple[int, np.ndarray]] = []
        right_collapsed: List[Tuple[int, np.ndarray]] = []
        general_groups: List[Tuple[int, np.ndarray, np.ndarray]] = []

        for pc in range(16):
            mask_pc = (pair_code == pc) & (sw != 0.0)
            if not np.any(mask_pc):
                continue
            m_both = mask_pc & left_is_id & right_is_id
            if np.any(m_both):
                pure_diag_4x4 += float(np.sum(sw[m_both])) * _PAULI_2Q_MATS[pc]

            m_lid = mask_pc & left_is_id & (~right_is_id)
            if np.any(m_lid):
                r_sum = np.tensordot(sw[m_lid], r_k2[m_lid], axes=([0], [0]))  # (dr, dr) bra=b', ket=b
                right_collapsed.append((pc, r_sum.T.copy()))  # (ket=b, bra=b') for Theta @ r_sum.T

            m_rid = mask_pc & (~left_is_id) & right_is_id
            if np.any(m_rid):
                l_sum = np.tensordot(sw[m_rid], l_k[m_rid], axes=([0], [0]))  # (dl, dl) bra=a', ket=a
                left_collapsed.append((pc, l_sum))

            m_gen = mask_pc & (~left_is_id) & (~right_is_id)
            if np.any(m_gen):
                idx_g = np.flatnonzero(m_gen)
                w_l = sw[idx_g, None, None] * l_k[idx_g]
                r_t = np.transpose(r_k2[idx_g], (0, 2, 1)).copy()
                general_groups.append((pc, w_l, r_t))

        has_pure = bool(np.any(np.abs(pure_diag_4x4) > 0.0))

        def apply_2q_pauli(theta_4: np.ndarray, pc: int) -> np.ndarray:
            # theta_4 shape: (dl, 4, dr)
            p_mat = _PAULI_2Q_MATS[pc]
            return np.einsum("st,atb->asb", p_mat, theta_4)

        def matvec(theta: np.ndarray) -> np.ndarray:
            th4 = theta.reshape(dl, 4, dr)
            out = np.zeros_like(th4)
            if has_pure:
                out += np.einsum("st,atb->asb", pure_diag_4x4, th4)
            for pc, r_sum_t in right_collapsed:
                p_th = apply_2q_pauli(th4, pc)
                out += p_th @ r_sum_t
            for pc, l_sum in left_collapsed:
                p_th = apply_2q_pauli(th4, pc)
                out += (l_sum @ p_th.reshape(dl, 4 * dr)).reshape(dl, 4, dr)
            for pc, w_l, r_t in general_groups:
                p_th = apply_2q_pauli(th4, pc)  # (dl, 4, dr)
                # (G, dl, dl) @ (dl, 4*dr) -> (G, dl, 4*dr) -> (G, dl*4, dr) @ (G, dr, dr)
                tmp = np.matmul(w_l, p_th.reshape(dl, 4 * dr)[None, :, :]).reshape(len(w_l), dl * 4, dr)
                res = np.matmul(tmp, r_t).reshape(len(w_l), dl, 4, dr)
                out += np.sum(res, axis=0)
            return out.reshape(dl, 2, 2, dr)

        return matvec

    def _cosets_for_bond(self, k: int | None = None) -> Tuple[TwoQubitCliffordCoset, ...]:
        if k is not None and self.bond_cosets is not None:
            return self.bond_cosets[int(k)]
        return self.cosets

    def _select_optimal_cl2_coset(
        self, theta: np.ndarray, k: int | None = None
    ) -> Tuple[int, np.ndarray, float]:
        """
        Evaluates all entanglement-distinct 2-qubit Clifford cosets `w` active on bond `(k | k+1)`
        on `theta (dl, 2, 2, dr)` via `theta'(w) = w^dag theta`, selecting `w*` that minimizes
        truncation weight + von Neumann entanglement entropy across the `(k | k+1)` cut.
        """
        dl, _, _, dr = theta.shape
        th_mid = theta.reshape(dl, 4, dr)
        best_idx = 0
        best_score = float("inf")
        best_entropy = 0.0
        best_th = theta
        active_cosets = self._cosets_for_bond(k)

        for idx, coset in enumerate(active_cosets):
            if idx == 0:
                cand4 = th_mid
            else:
                cand4 = np.einsum("st,atb->asb", coset.unitary_dag, th_mid)
            mat = cand4.reshape(dl * 2, 2 * dr)
            # Gram eigenvalues give exact Schmidt probabilities p_i = sigma_i^2 much faster than full SVD
            if mat.shape[0] <= mat.shape[1]:
                gram = mat @ mat.conj().T
            else:
                gram = mat.conj().T @ mat
            ev = np.linalg.eigvalsh(gram)
            ev = np.maximum(ev[::-1], 0.0)
            tot = float(np.sum(ev))
            if tot <= 0.0:
                continue
            p = ev / tot
            p_pos = p[p > 1e-15]
            s_vn = -float(np.sum(p_pos * np.log(p_pos)))
            trunc_err = float(np.sum(p[self.chi_max :])) if len(p) > self.chi_max else 0.0
            # Prioritize minimizing finite-chi SVD truncation loss first, breaking ties by von Neumann entropy.
            score = 1000.0 * trunc_err + s_vn
            if idx == 0:
                best_score = score
                best_entropy = s_vn
                best_th = cand4.reshape(dl, 2, 2, dr)
            elif score < best_score - 1e-9:
                best_score = score
                best_entropy = s_vn
                best_idx = idx
                best_th = cand4.reshape(dl, 2, 2, dr)

        return best_idx, best_th, best_entropy

    def _remap_two_qubit_gates(self, gates_2q: Sequence[CliffordGate], q_left: int, q_right: int) -> List[CliffordGate]:
        q_map = (int(q_left), int(q_right))
        out: List[CliffordGate] = []
        for op, a, b in gates_2q:
            ga = q_map[a]
            gb = q_map[b] if b >= 0 else -1
            out.append((op, ga, gb))
        return out

    def _split_2site_tensor(
        self, theta: np.ndarray, direction: str
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        dl, _, _, dr = theta.shape
        mat = theta.reshape(dl * 2, 2 * dr)
        u, s, vh = np.linalg.svd(mat, full_matrices=False)
        nrm = float(np.linalg.norm(s))
        if nrm > 0.0:
            s = s / nrm
        p = s * s
        p_pos = p[p > 1e-15]
        s_vn = -float(np.sum(p_pos * np.log(p_pos)))

        keep = int(np.sum(s > self.svd_cutoff))
        keep = max(1, min(keep, self.chi_max, len(s)))
        u_k = u[:, :keep]
        s_k = s[:keep]
        s_k /= float(np.linalg.norm(s_k))
        vh_k = vh[:keep, :]

        if direction == "right":
            a_left = u_k.reshape(dl, 2, keep)
            b_right = (s_k[:, None] * vh_k).reshape(keep, 2, dr)
        else:
            a_left = (u_k * s_k[None, :]).reshape(dl, 2, keep)
            b_right = vh_k.reshape(keep, 2, dr)
        return a_left, b_right, s_vn

    def run(
        self,
        *,
        n_sweeps: int = 8,
        tol: float = 1e-9,
        lanczos_iter: int = 24,
        polish_sweeps: int = 1,
    ) -> Dict[str, object]:
        """
        Executes `n_sweeps` full left-right-left 2-site DMRG / CAMPS sweeps.
        Notice that applying a 2-qubit Clifford `w_{k, k+1}` at bond `(k, k+1)` modifies
        `H_eff` ONLY on columns `(k, k+1)`, leaving all cached environments `L_env[0..k]`
        and `R_env[k+2..P]` completely valid with zero environment rebuild!
        """
        m = self.h_eff.num_terms
        l_envs: List[np.ndarray] = [np.ones((m, 1, 1), dtype=np.complex128)] + [
            np.empty((0, 0, 0), dtype=np.complex128) for _ in range(self.P)
        ]
        r_envs: List[np.ndarray] = [
            np.empty((0, 0, 0), dtype=np.complex128) for _ in range(self.P)
        ] + [np.ones((m, 1, 1), dtype=np.complex128)]

        for q in range(self.P - 1, 0, -1):
            r_envs[q] = self._contract_right_step(r_envs[q + 1], self.tensors[q], q)

        prev_energy = float("inf")
        total_sweeps = max(1, int(n_sweeps))
        n_polish = min(max(0, int(polish_sweeps)), total_sweeps - 1) if self.mode == "camps" else 0
        flux_set = set(self.flux_qubits)
        # On Sweep 0 (when total_sweeps >= 2, flux frame is active on L >= 3 lattices, and |h| is in/near
        # the QSL regime rather than deep high-field polarization), relax matter fermions inside W_p = +1 first.
        j_scale = max(1e-9, (abs(self.model.jx) + abs(self.model.jy) + abs(self.model.jz)) / 3.0)
        h_mag = math.sqrt(self.model.hx ** 2 + self.model.hy ** 2 + self.model.hz ** 2)
        lieb_warmup = (
            (not self._warm_started)
            and bool(getattr(self.model, "allow_lieb_warmup", True))
            and self.use_flux_init
            and total_sweeps >= 2
            and (self.model.l1 >= 3 or self.model.l2 >= 3)
            and (h_mag <= 0.55 * j_scale)
        )
        sweep_energies: List[float] = []
        phys_sweep_ep: List[float] = []

        for sw in range(total_sweeps):
            stm_check_stopped()
            pin_flux_sw0 = lieb_warmup and (sw == 0)
            allow_cl2 = (self.mode == "camps") and (not pin_flux_sw0) and (sw < total_sweeps - n_polish)

            # Half-sweep 1: Left -> Right (k = 0 .. P-2)
            for k in range(self.P - 1):
                if (k & 3) == 0:
                    stm_check_stopped()
                theta_init = np.tensordot(self.tensors[k], self.tensors[k + 1], axes=([2], [0]))
                mv = self._make_2site_matvec(k, l_envs[k], r_envs[k + 2])
                if pin_flux_sw0 and ((k in flux_set) or ((k + 1) in flux_set)):
                    k0_flx = k in flux_set
                    k1_flx = (k + 1) in flux_set

                    def proj_flux(th: np.ndarray) -> np.ndarray:
                        out = th.copy()
                        if k0_flx:
                            out[:, 1, :, :] = 0.0
                        if k1_flx:
                            out[:, :, 1, :] = 0.0
                        return out

                    theta_init = proj_flux(theta_init)
                    e_loc, theta_opt = _lanczos_2site(
                        lambda x, _mv=mv, _pf=proj_flux: _pf(_mv(_pf(x))),
                        theta_init,
                        max_iter=lanczos_iter,
                    )
                    theta_opt = proj_flux(theta_opt)
                else:
                    e_loc, theta_opt = _lanczos_2site(mv, theta_init, max_iter=lanczos_iter)
                self.energy = e_loc

                if allow_cl2:
                    c_idx, theta_opt, _ = self._select_optimal_cl2_coset(theta_opt, k=k)
                    if c_idx != 0:
                        g2 = self._remap_two_qubit_gates(self._cosets_for_bond(k)[c_idx].gates, k, k + 1)
                        self.clifford_gates.extend(g2)
                        self.h_eff.conjugate_gates_in_place(g2, adjoint=True)
                        self.disentangle_moves += 1

                a_k, b_k1, s_vn = self._split_2site_tensor(theta_opt, "right")
                self.tensors[k] = a_k
                self.tensors[k + 1] = b_k1
                self.bond_entropies[k] = s_vn
                l_envs[k + 1] = self._contract_left_step(l_envs[k], a_k, k)

            # Half-sweep 2: Right -> Left (k = P-2 .. 0)
            for k in range(self.P - 2, -1, -1):
                if (k & 3) == 0:
                    stm_check_stopped()
                theta_init = np.tensordot(self.tensors[k], self.tensors[k + 1], axes=([2], [0]))
                mv = self._make_2site_matvec(k, l_envs[k], r_envs[k + 2])
                if pin_flux_sw0 and ((k in flux_set) or ((k + 1) in flux_set)):
                    k0_flx = k in flux_set
                    k1_flx = (k + 1) in flux_set

                    def proj_flux_rl(th: np.ndarray) -> np.ndarray:
                        out = th.copy()
                        if k0_flx:
                            out[:, 1, :, :] = 0.0
                        if k1_flx:
                            out[:, :, 1, :] = 0.0
                        return out

                    theta_init = proj_flux_rl(theta_init)
                    e_loc, theta_opt = _lanczos_2site(
                        lambda x, _mv=mv, _pf=proj_flux_rl: _pf(_mv(_pf(x))),
                        theta_init,
                        max_iter=lanczos_iter,
                    )
                    theta_opt = proj_flux_rl(theta_opt)
                else:
                    e_loc, theta_opt = _lanczos_2site(mv, theta_init, max_iter=lanczos_iter)
                self.energy = e_loc

                if allow_cl2:
                    c_idx, theta_opt, _ = self._select_optimal_cl2_coset(theta_opt, k=k)
                    if c_idx != 0:
                        g2 = self._remap_two_qubit_gates(self._cosets_for_bond(k)[c_idx].gates, k, k + 1)
                        self.clifford_gates.extend(g2)
                        self.h_eff.conjugate_gates_in_place(g2, adjoint=True)
                        self.disentangle_moves += 1

                a_k, b_k1, s_vn = self._split_2site_tensor(theta_opt, "left")
                self.tensors[k] = a_k
                self.tensors[k + 1] = b_k1
                self.bond_entropies[k] = s_vn
                if k > 0:
                    r_envs[k + 1] = self._contract_right_step(r_envs[k + 2], b_k1, k + 1)
                else:
                    r_envs[1] = self._contract_right_step(r_envs[2], b_k1, 1)

            sweep_energies.append(self.energy)
            if current_bound_run() is not None:
                phys_tab = getattr(self.model, "phys_table", None)
                if phys_tab is not None:
                    e_phys_now = float(getattr(self.model, "phys_const", 0.0)) + float(
                        np.sum(self.measure_pauli_table(phys_tab))
                    )
                else:
                    e_phys_now = float(self.energy)
                ep_now = e_phys_now / max(1, self.P)
                phys_sweep_ep.append(ep_now)
                stm_publish_variational_sweep(
                    sweep=sw + 1,
                    n_sweeps=total_sweeps,
                    energy=e_phys_now,
                    energy_per_spin=ep_now,
                    sweep_energies=phys_sweep_ep,
                    bond_entropies=self.bond_entropies,
                    max_bond_dim_used=max(int(t.shape[2]) for t in self.tensors[:-1]),
                    disentangle_moves=self.disentangle_moves,
                    trial=int(getattr(self.model, "trial_idx", 0)),
                    n_trials=int(getattr(self.model, "n_trials", 1)),
                )
            if sw >= 2 and not allow_cl2 and abs(self.energy - prev_energy) < tol:
                break
            prev_energy = self.energy

        # Re-evaluate true variational expectation value <phi_final | H | phi_final> on the truncated MPS
        self.energy = float(np.sum(self.measure_pauli_table(self.model.hamiltonian_pauli_table())))
        fluxes = self.measure_pauli_table(self.model.plaquette_pauli_table())
        mag = np.zeros(3, dtype=np.float64)
        for ax_i, ax_ch in enumerate(("x", "y", "z")):
            m_tab = PauliSumTable.from_terms(self.P, [(1.0, [(q, ax_ch)]) for q in range(self.P)])
            mag[ax_i] = float(np.mean(self.measure_pauli_table(m_tab)))

        phys_tab_ref = getattr(self.model, "phys_table", None)
        if phys_tab_ref is not None:
            h_phys_eff = phys_tab_ref.copy()
            if self.clifford_gates:
                h_phys_eff.conjugate_gates_in_place(self.clifford_gates, adjoint=True)
            eff_loc = pauli_table_locality_stats(h_phys_eff)
        else:
            eff_loc = pauli_table_locality_stats(self.h_eff)

        return {
            "energy": self.energy,
            "energy_per_spin": self.energy / self.P,
            "sweep_energies": np.array(sweep_energies, dtype=np.float64),
            "mps_bond_entropies": self.bond_entropies.copy(),
            "mps_half_cut_entropy": float(self.bond_entropies[self.P // 2 - 1]),
            "mps_max_entropy": float(np.max(self.bond_entropies)),
            "plaquette_fluxes": fluxes,
            "mean_flux": float(np.mean(fluxes)) if len(fluxes) > 0 else float("nan"),
            "magnetization": mag,
            "mag_111": float(np.sum(mag)) / math.sqrt(3.0),
            "num_clifford_gates": len(self.clifford_gates),
            "disentangle_moves": self.disentangle_moves,
            "max_bond_dim_used": max(int(t.shape[2]) for t in self.tensors[:-1]),
            "effective_pauli_terms": int(eff_loc["pauli_num_terms"]),
            "effective_mean_pauli_weight": float(eff_loc["mean_pauli_weight"]),
            "effective_max_pauli_weight": int(eff_loc["max_pauli_weight"]),
            "effective_mean_pauli_span": float(eff_loc["mean_pauli_span"]),
            "effective_max_pauli_span": int(eff_loc["max_pauli_span"]),
        }

    def measure_pauli_table(self, obs_table: PauliSumTable) -> np.ndarray:
        """
        Evaluates exact expectation values `<psi | P_r | psi> = <phi_MPS | (C^dag P_r C) | phi_MPS>`
        for each row `r` of `obs_table` in `O(R * P * chi^3)` time.
        """
        if obs_table.num_terms == 0:
            return np.zeros(0, dtype=np.float64)
        conj_obs = obs_table.copy()
        conj_obs.conjugate_gates_in_place(self.clifford_gates, adjoint=True)
        r_cnt = conj_obs.num_terms
        cur = np.ones((r_cnt, 1, 1), dtype=np.complex128)
        for q in range(self.P):
            ten = self.tensors[q]
            t_conj = ten.conj()
            dl, _, dr = ten.shape
            nxt = np.zeros((r_cnt, dr, dr), dtype=np.complex128)
            codes = conj_obs.x_bits[:, q].astype(np.int32) | (conj_obs.z_bits[:, q].astype(np.int32) << 1)
            for p_code in range(4):
                idx = np.flatnonzero(codes == p_code)
                if len(idx) == 0:
                    continue
                if p_code == 0:
                    ot = ten
                elif p_code == 1:
                    ot = ten[:, ::-1, :]
                elif p_code == 2:
                    ot = ten.copy()
                    ot[:, 1, :] *= -1.0
                else:
                    ot = np.empty_like(ten)
                    ot[:, 0, :] = -1.0j * ten[:, 1, :]
                    ot[:, 1, :] = 1.0j * ten[:, 0, :]
                tmp = (cur[idx] @ ot.reshape(dl, 2 * dr)).reshape(len(idx), dl, 2, dr)
                tc_flat = t_conj.reshape(dl * 2, dr).T
                nxt[idx] = tc_flat[None, :, :] @ tmp.reshape(len(idx), dl * 2, dr)
            cur = nxt
        vals = np.real(cur[:, 0, 0]) * conj_obs.signed_weights()
        return vals

    def to_statevector(self) -> np.ndarray:
        """Reconstructs the exact `2^P` physical statevector `|psi> = C |phi_MPS>` (`P <= 18`)."""
        if self.P > 18:
            raise ValueError("Statevector reconstruction requires P <= 18")
        psi = self.tensors[0].reshape(1, 2, self.tensors[0].shape[2])
        for q in range(1, self.P):
            psi = np.tensordot(psi, self.tensors[q], axes=([2], [0]))
            psi = psi.reshape(1, 1 << (q + 1), self.tensors[q].shape[2])
        phi_vec = psi.reshape(1 << self.P)
        return apply_clifford_gates_statevector(phi_vec, self.P, self.clifford_gates, inverse=False)


def refine_excited_gap_with_pauli_probes(
    model: Any,
    clifford_gates: Sequence[CliffordGate],
    tensors0_in: Sequence[np.ndarray],
    e0: float,
    *,
    chi_max: int = 16,
    n_sweeps: int = 6,
    lanczos_iter: int = 24,
    tol: float = 1e-8,
    cur_best_e1: float = float("inf"),
    cur_best_ov: float = 1.0,
) -> Tuple[float, float]:
    """
    Probes single-qubit `X_q, Y_q, Z_q` and nearest-neighbor `X_q X_{q+1}` Pauli-flipped excitations
    of `|Phi_0>` in the fixed Clifford frame `H_eff = C^dag H C` with rank-1 penalty `w_pen |Phi_0><Phi_0|`,
    entering orthogonal 1-vison flux sectors, global Z_2 parity cat sectors, and magnon sectors that
    random seeds can miss when `[H_eff, Z_{q*}] = 0`.
    """
    p = int(model.P)
    if p < 2:
        return cur_best_e1, cur_best_ov

    tensors0 = [np.array(t, dtype=np.complex128, copy=True) for t in tensors0_in]
    ov00 = np.ones((1, 1), dtype=np.complex128)
    for q in range(p):
        t0 = tensors0[q]
        dl, _, dr = t0.shape
        ov00 = t0.conj().reshape(dl * 2, dr).T @ (ov00 @ t0.reshape(dl, 2 * dr)).reshape(dl * 2, dr)
    tensors0[0] /= math.sqrt(max(float(np.real(ov00[0, 0])), 1e-30))

    h_phys_tab = model.hamiltonian_pauli_table()
    h_eff = h_phys_tab.copy()
    if clifford_gates:
        h_eff.conjugate_gates_in_place(clifford_gates, adjoint=True)

    def eval_seed_energy(ts: List[np.ndarray]) -> float:
        slv_tmp = CliffordAugmentedMPS(
            model,
            chi_max=chi_max,
            mode="mps",
            use_flux_init=False,
            init_clifford_gates=clifford_gates,
            init_tensors=ts,
        )
        return float(np.sum(slv_tmp.measure_pauli_table(h_phys_tab)))

    cands: List[Tuple[float, List[np.ndarray]]] = []
    for q in range(p):
        tx = [t.copy() for t in tensors0]
        tx[q] = tx[q][:, [1, 0], :]
        cands.append((eval_seed_energy(tx), tx))

        ty = [t.copy() for t in tensors0]
        ty_q = np.empty_like(ty[q])
        ty_q[:, 0, :] = -1.0j * ty[q][:, 1, :]
        ty_q[:, 1, :] = 1.0j * ty[q][:, 0, :]
        ty[q] = ty_q
        cands.append((eval_seed_energy(ty), ty))

        tz = [t.copy() for t in tensors0]
        tz[q][:, 1, :] *= -1.0
        cands.append((eval_seed_energy(tz), tz))

        if q + 1 < p:
            txx = [t.copy() for t in tensors0]
            txx[q] = txx[q][:, [1, 0], :]
            txx[q + 1] = txx[q + 1][:, [1, 0], :]
            cands.append((eval_seed_energy(txx), txx))

    cands.sort(key=lambda item: item[0])
    n_probe = min(len(cands), 3 * p if p <= 12 else 8)
    best_e1 = float(cur_best_e1)
    best_ov = float(cur_best_ov)
    w_pen = max(20.0, 2.5 * abs(float(e0)))

    for _, init_ts in cands[:n_probe]:
        solver1 = CliffordAugmentedMPS(
            model,
            chi_max=chi_max,
            mode="mps",
            use_flux_init=False,
            init_clifford_gates=clifford_gates,
            init_tensors=init_ts,
        )
        solver1.h_eff = h_eff.copy()
        m = solver1.h_eff.num_terms
        l_envs: List[np.ndarray] = [np.ones((m, 1, 1), dtype=np.complex128)] + [
            np.empty((0, 0, 0), dtype=np.complex128) for _ in range(p)
        ]
        r_envs: List[np.ndarray] = [
            np.empty((0, 0, 0), dtype=np.complex128) for _ in range(p)
        ] + [np.ones((m, 1, 1), dtype=np.complex128)]
        ov_l: List[np.ndarray] = [np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)]
        ov_r: List[np.ndarray] = [np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)]

        def step_ov_l(ol: np.ndarray, q_idx: int) -> np.ndarray:
            t0, t1 = tensors0[q_idx], solver1.tensors[q_idx]
            d0l, _, d0r = t0.shape
            d1l, _, d1r = t1.shape
            tmp = (ol @ t1.reshape(d1l, 2 * d1r)).reshape(d0l * 2, d1r)
            return t0.conj().reshape(d0l * 2, d0r).T @ tmp

        def step_ov_r(or_nxt: np.ndarray, q_idx: int) -> np.ndarray:
            t0, t1 = tensors0[q_idx], solver1.tensors[q_idx]
            d0l, _, d0r = t0.shape
            d1l, _, d1r = t1.shape
            tmp0 = (t0.conj().reshape(d0l * 2, d0r) @ or_nxt).reshape(d0l, 2 * d1r)
            return tmp0 @ t1.reshape(d1l, 2 * d1r).T

        for q_idx in range(p - 1, 0, -1):
            r_envs[q_idx] = solver1._contract_right_step(r_envs[q_idx + 1], solver1.tensors[q_idx], q_idx)
        for q_idx in range(p - 1, -1, -1):
            ov_r[q_idx] = step_ov_r(ov_r[q_idx + 1], q_idx)

        if float(abs(ov_r[0][0, 0])) > 0.999999:
            continue

        cur_e1 = float("inf")
        prev_e1 = float("inf")

        def build_phi0_loc(k_idx: int) -> np.ndarray:
            th0 = np.tensordot(tensors0[k_idx], tensors0[k_idx + 1], axes=([2], [0]))
            tmp = np.tensordot(ov_l[k_idx].conj().T, th0, axes=([1], [0]))
            return np.tensordot(tmp, ov_r[k_idx + 2].conj(), axes=([3], [0]))

        for sw in range(max(1, int(n_sweeps))):
            for k_idx in range(p - 1):
                th_init = np.tensordot(solver1.tensors[k_idx], solver1.tensors[k_idx + 1], axes=([2], [0]))
                phi0_loc = build_phi0_loc(k_idx)
                th_init = th_init - np.vdot(phi0_loc, th_init) * phi0_loc
                mv_base = solver1._make_2site_matvec(k_idx, l_envs[k_idx], r_envs[k_idx + 2])
                cur_e1, th_opt = _lanczos_2site(
                    lambda x, _mv=mv_base, _p0=phi0_loc: _mv(x) + (w_pen * np.vdot(_p0, x)) * _p0,
                    th_init,
                    max_iter=lanczos_iter,
                )
                ak, bk1, _ = solver1._split_2site_tensor(th_opt, "right")
                solver1.tensors[k_idx] = ak
                solver1.tensors[k_idx + 1] = bk1
                l_envs[k_idx + 1] = solver1._contract_left_step(l_envs[k_idx], ak, k_idx)
                ov_l[k_idx + 1] = step_ov_l(ov_l[k_idx], k_idx)

            for k_idx in range(p - 2, -1, -1):
                th_init = np.tensordot(solver1.tensors[k_idx], solver1.tensors[k_idx + 1], axes=([2], [0]))
                phi0_loc = build_phi0_loc(k_idx)
                th_init = th_init - np.vdot(phi0_loc, th_init) * phi0_loc
                mv_base = solver1._make_2site_matvec(k_idx, l_envs[k_idx], r_envs[k_idx + 2])
                cur_e1, th_opt = _lanczos_2site(
                    lambda x, _mv=mv_base, _p0=phi0_loc: _mv(x) + (w_pen * np.vdot(_p0, x)) * _p0,
                    th_init,
                    max_iter=lanczos_iter,
                )
                ak, bk1, _ = solver1._split_2site_tensor(th_opt, "left")
                solver1.tensors[k_idx] = ak
                solver1.tensors[k_idx + 1] = bk1
                r_envs[k_idx + 1] = solver1._contract_right_step(r_envs[k_idx + 2], bk1, k_idx + 1)
                ov_r[k_idx + 1] = step_ov_r(ov_r[k_idx + 2], k_idx + 1)

            if sw >= 2 and abs(cur_e1 - prev_e1) < tol:
                break
            prev_e1 = cur_e1

        ov_final = float(abs(step_ov_r(ov_r[1], 0)[0, 0]))
        e1_pure = float(np.sum(solver1.measure_pauli_table(h_phys_tab)))
        if ov_final < 0.05 and (best_ov >= 0.05 or e1_pure < best_e1):
            best_e1 = e1_pure
            best_ov = ov_final

    return best_e1, best_ov
