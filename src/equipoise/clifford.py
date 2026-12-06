# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
clifford.py — Koenig-Smolin Exact Uniform Sp(2P, F_2) Sampler & Stabilizer Syndrome Projector.
"""

from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

import numpy as np


def _pauli_g_phase_rows(x1: np.ndarray, z1: np.ndarray, x2: np.ndarray, z2: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x1, dtype=np.int32)
    m_y = (x1 == 1) & (z1 == 1)
    m_x = (x1 == 1) & (z1 == 0)
    m_z = (x1 == 0) & (z1 == 1)
    out = np.where(m_y, z2 - x2, out)
    out = np.where(m_x, z2 * (2 * x2 - 1), out)
    out = np.where(m_z, x2 * (1 - 2 * z2), out)
    return out


def _symp_ip_vec(a: np.ndarray, b: np.ndarray, m: int) -> int:
    return int(np.sum((a[:m] & b[m:]) ^ (a[m:] & b[:m])) & 1)


def _transvections_mapping_e0f0(x: np.ndarray, z: np.ndarray, m: int) -> List[np.ndarray]:
    """Koenig-Smolin (2014) symplectic Householder transvections mapping (e_0, f_0) -> (x, z)."""
    e0 = np.zeros(2 * m, dtype=np.uint8)
    f0 = np.zeros(2 * m, dtype=np.uint8)
    e0[0] = 1
    f0[m] = 1
    tvs: List[np.ndarray] = []
    if _symp_ip_vec(e0, x, m) == 1:
        tvs.append(e0 ^ x)
    elif not np.array_equal(x, e0):
        w = f0.copy()
        if _symp_ip_vec(f0, x, m) == 0:
            for j in range(1, m):
                if x[m + j] == 1:
                    w[j] = 1
                    break
                if x[j] == 1:
                    w[m + j] = 1
                    break
        tvs.append(e0 ^ w)
        tvs.append(w ^ x)

    f_cur = f0.copy()
    for h in tvs:
        if _symp_ip_vec(f_cur, h, m) == 1:
            f_cur = f_cur ^ h
    if not np.array_equal(f_cur, z):
        if _symp_ip_vec(f_cur, z, m) == 1:
            tvs.append(f_cur ^ z)
        else:
            tvs.append(x ^ f_cur ^ z)
            tvs.append(x.copy())
    return tvs


def canonicalize_stabilizer_rref(G: np.ndarray, s: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Reduces a commuting stabilizer generator set `(G | s)` to unique canonical RREF over F_2."""
    G_w = G.astype(np.uint8, copy=True)
    s_w = s.astype(np.uint8, copy=True)
    rows = G_w.shape[0]
    r_piv = 0
    for col in range(2 * n):
        if r_piv >= rows:
            break
        nz = np.flatnonzero(G_w[r_piv:, col])
        if len(nz) == 0:
            continue
        sw = r_piv + int(nz[0])
        if sw != r_piv:
            G_w[[r_piv, sw]] = G_w[[sw, r_piv]]
            s_w[[r_piv, sw]] = s_w[[sw, r_piv]]
        elim = np.flatnonzero(G_w[:, col])
        elim = elim[elim != r_piv]
        if len(elim) > 0:
            wp, sp = G_w[r_piv], int(s_w[r_piv])
            gs = np.sum(_pauli_g_phase_rows(G_w[elim, :n], G_w[elim, n:], wp[:n], wp[n:]), axis=1)
            s_w[elim] ^= np.uint8(sp) ^ (((gs & 3) == 2).astype(np.uint8))
            G_w[elim] ^= wp[None, :]
        r_piv += 1
    zero_rows = np.all(G_w == 0, axis=1)
    if np.any(s_w[zero_rows] != 0):
        raise ValueError("Contradictory stabilizer (-I in span)")
    keep = ~zero_rows
    return G_w[keep], s_w[keep]


def _affine_flag_from_canonical_rref(
    G_c: np.ndarray, s_c: np.ndarray, perm_arr: np.ndarray, c_arr: np.ndarray
) -> np.ndarray:
    """Computes argmin_{x in A_psi} (x[perm_arr] ^ c_arr)_lex via reverse-column RREF on pure-Z stabilizers."""
    n = G_c.shape[0]
    z_only = np.flatnonzero(np.all(G_c[:, :n] == 0, axis=1))
    m = len(z_only)
    if m == 0:
        x_out = np.zeros(n, dtype=np.uint8)
        x_out[perm_arr] = c_arr
        return x_out

    z_perm = G_c[z_only, n:][:, perm_arr]
    rhs = (s_c[z_only] ^ ((z_perm @ c_arr) & 1)).astype(np.uint8)

    n_words = (n + 63) >> 6
    pad_bits = (n_words << 6) - n
    if pad_bits > 0:
        z_pad = np.pad(z_perm, ((0, 0), (0, pad_bits)), constant_values=0)
    else:
        z_pad = np.ascontiguousarray(z_perm)
    words = np.ascontiguousarray(np.packbits(z_pad, axis=1, bitorder="little")).view(np.uint64).copy()

    piv_col_for_row: List[Tuple[int, int]] = []
    rk = 0
    for col in range(n - 1, -1, -1):
        if rk >= m:
            break
        w_idx = col >> 6
        mask = np.uint64(1 << (col & 63))
        nz = np.flatnonzero(words[rk:, w_idx] & mask)
        if len(nz) == 0:
            continue
        sw = rk + int(nz[0])
        if sw != rk:
            words[[rk, sw]] = words[[sw, rk]]
            rhs[[rk, sw]] = rhs[[sw, rk]]
        elim = np.flatnonzero(words[:, w_idx] & mask)
        elim = elim[elim != rk]
        if len(elim) > 0:
            words[elim] ^= words[rk]
            rhs[elim] ^= rhs[rk]
        piv_col_for_row.append((rk, col))
        rk += 1

    y = np.zeros(n, dtype=np.uint8)
    for r_idx, col_idx in piv_col_for_row:
        y[col_idx] = rhs[r_idx]
    x_out = np.zeros(n, dtype=np.uint8)
    x_out[perm_arr] = y ^ c_arr
    return x_out


def affine_flag_born_pin(
    tableau: np.ndarray,
    perm: Sequence[int] | np.ndarray | None = None,
    c_mask: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """
    O(P^3) order- and history-invariant Born pinning on computational-basis support `A_psi`.

    Selects the unique bitstring `x*(|psi>) = argmin_{x in A_psi} (x[perm] ^ c_mask)_lex`
    via reverse-column RREF on the pure-Z subgroup of `|psi>`:
      1. Invariant under stabilizer generator basis transformations `GL(P, F_2)`.
      2. Satisfies Chernoff subset consistency (`x*(A) in B subseteq A => x*(B) == x*(A)`),
         so sequential Z-measurements in any qubit order yield identical joint outcomes.
      3. Uniformly varying `c_mask` over `{0, 1}^P` reproduces exact Born probabilities (`TV == 0`).
    """
    if not isinstance(tableau, np.ndarray) or tableau.ndim != 2:
        raise TypeError("tableau must be a 2D integer numpy.ndarray")
    n = tableau.shape[0]
    G_c, s_c = SymplecticCliffordSimulator.validate_tableau(tableau, n)

    if perm is None:
        perm_arr = np.arange(n, dtype=np.int64)
    else:
        perm_arr = np.asarray(perm, dtype=np.int64)
        if perm_arr.shape != (n,) or not np.array_equal(np.sort(perm_arr), np.arange(n, dtype=np.int64)):
            raise ValueError(f"perm must be a permutation of range({n})")

    if c_mask is None:
        c_arr = np.zeros(n, dtype=np.uint8)
    else:
        c_arr = np.asarray(c_mask, dtype=np.uint8)
        if c_arr.shape != (n,) or np.any((c_arr != 0) & (c_arr != 1)):
            raise ValueError(f"c_mask must be a 1D binary array of length {n}")

    return _affine_flag_from_canonical_rref(G_c, s_c, perm_arr, c_arr)


def _measure_single_z_rref_o_n2(
    G_c: np.ndarray, s_c: np.ndarray, piv_cols: np.ndarray, q: int, coin_bit: int
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """
    Updates canonical RREF `(G_c, s_c, piv_cols)` under projective Z_q measurement in O(n^2) worst-case time
    (and O(log n) time when Z_q is deterministic), avoiding O(n^3) full RREF recomputation per step.
    """
    n = G_c.shape[0]
    anticomm = np.flatnonzero(G_c[:, q])
    if len(anticomm) == 0:
        # In canonical RREF, +-Z_q in S_Z appears directly as the unique unit pivot row at column n + q.
        r_det = int(np.searchsorted(piv_cols, n + q))
        return int(s_c[r_det]), G_c, s_c, piv_cols

    bit = int(coin_bit) & 1
    G = G_c.copy()
    s = s_c.copy()
    piv = int(anticomm[-1])  # Largest X-pivot among anticommuting rows preserves all other X-pivots.
    if len(anticomm) > 1:
        others = anticomm[:-1]
        wp, sp = G[piv], int(s[piv])
        gs = np.sum(_pauli_g_phase_rows(G[others, :n], G[others, n:], wp[:n], wp[n:]), axis=1)
        s[others] ^= np.uint8(sp) ^ (((gs & 3) == 2).astype(np.uint8))
        G[others] ^= wp[None, :]

    keep = np.ones(n, dtype=bool)
    keep[piv] = False
    G_rem = G[keep]
    s_rem = s[keep]
    piv_rem = piv_cols[keep]

    pos_zq = int(np.searchsorted(piv_rem, n + q))
    displaced = pos_zq < (n - 1) and int(piv_rem[pos_zq]) == (n + q)

    # Eliminate column n + q using new stabilizer (0 | e_q | bit); X_q == 0 in all G_rem so g-phase == 0.
    has_zq = np.flatnonzero(G_rem[:, n + q])
    if len(has_zq) > 0:
        s_rem[has_zq] ^= np.uint8(bit)
        G_rem[has_zq, n + q] = 0

    new_z_row = np.zeros(2 * n, dtype=np.uint8)
    new_z_row[n + q] = 1
    new_z_s = np.uint8(bit)

    if not displaced:
        G_out = np.insert(G_rem, pos_zq, new_z_row, axis=0)
        s_out = np.insert(s_rem, pos_zq, new_z_s, axis=0)
        piv_out = np.insert(piv_rem, pos_zq, n + q)
        return bit, G_out, s_out, piv_out

    # At most one pure-Z row had its leading 1 at n + q; re-reduce it against pure-Z pivots in O(n^2).
    d_vec = G_rem[pos_zq].copy()
    d_s = int(s_rem[pos_zq])
    G_other = np.delete(G_rem, pos_zq, axis=0)
    s_other = np.delete(s_rem, pos_zq, axis=0)
    piv_other = np.delete(piv_rem, pos_zq)

    ins1 = int(np.searchsorted(piv_other, n + q))
    G_other = np.insert(G_other, ins1, new_z_row, axis=0)
    s_other = np.insert(s_other, ins1, new_z_s, axis=0)
    piv_other = np.insert(piv_other, ins1, n + q)

    z_start = int(np.searchsorted(piv_other, n))
    for r in range(z_start, len(piv_other)):
        p_col = int(piv_other[r])
        if d_vec[p_col] == 1:
            d_s ^= int(s_other[r])
            d_vec ^= G_other[r]

    new_piv = int(np.argmax(d_vec))
    elim = np.flatnonzero(G_other[:, new_piv])
    if len(elim) > 0:
        gs = np.sum(_pauli_g_phase_rows(G_other[elim, :n], G_other[elim, n:], d_vec[:n], d_vec[n:]), axis=1)
        s_other[elim] ^= np.uint8(d_s) ^ (((gs & 3) == 2).astype(np.uint8))
        G_other[elim] ^= d_vec[None, :]

    ins2 = int(np.searchsorted(piv_other, new_piv))
    G_out = np.insert(G_other, ins2, d_vec, axis=0)
    s_out = np.insert(s_other, ins2, np.uint8(d_s), axis=0)
    piv_out = np.insert(piv_other, ins2, new_piv)
    return bit, G_out, s_out, piv_out


class SymplecticCliffordSimulator:
    """
    Aaronson-Gottesman-style binary symplectic stabilizer simulator (`F_2^{P x (2P+1)}`;
    stabilizer rows only, no destabilizers, measurement by F_2 Gaussian elimination)
    with Koenig-Smolin exact uniform `Sp(2P, F_2)` sampling (`TV == 0`) and single-pass
    RREF projective ancilla syndrome measurement (supporting Born-pinned `coin_fn`).
    """

    def __init__(self, num_data: int = 16, num_syndrome: int = 128):
        if not isinstance(num_data, int) or isinstance(num_data, bool) or num_data < 1 or num_data > 4096:
            raise ValueError("num_data must be an integer in [1, 4096]")
        if not isinstance(num_syndrome, int) or isinstance(num_syndrome, bool) or num_syndrome < 1 or num_syndrome > 4096:
            raise ValueError("num_syndrome must be an integer in [1, 4096]")
        if num_data + num_syndrome > 4096:
            raise ValueError("Total spin count P = num_data + num_syndrome must be <= 4096")
        self.num_data = num_data
        self.num_syndrome = num_syndrome
        self.P = num_data + num_syndrome

    @staticmethod
    def pack_tableau(tableau: np.ndarray) -> bytes:
        if not isinstance(tableau, np.ndarray) or tableau.ndim != 2 or tableau.shape[1] != 2 * tableau.shape[0] + 1:
            raise TypeError("tableau must have shape (n, 2*n + 1)")
        if not np.all((tableau == 0) | (tableau == 1)):
            raise ValueError("tableau entries must be binary {0, 1}")
        return np.packbits(tableau.astype(np.uint8).reshape(-1), bitorder="little").tobytes()

    @staticmethod
    def unpack_tableau(packed: bytes, num_qubits: int) -> np.ndarray:
        if type(packed) is not bytes:
            raise TypeError("packed must be bytes")
        total_bits = num_qubits * (2 * num_qubits + 1)
        expected_bytes = (total_bits + 7) // 8
        if len(packed) != expected_bytes:
            raise ValueError("Invalid packed tableau length")
        bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")
        if np.any(bits[total_bits:] != 0):
            raise ValueError("Non-zero padding bits in packed tableau")
        return bits[:total_bits].reshape(num_qubits, 2 * num_qubits + 1).astype(np.uint8, copy=True)

    @staticmethod
    def computational_basis_tableau(bits: List[int] | np.ndarray) -> np.ndarray:
        b = np.asarray(bits, dtype=np.uint8)
        if b.ndim != 1 or len(b) < 1 or np.any((b != 0) & (b != 1)):
            raise ValueError("bits must be a 1D binary array")
        n = len(b)
        tab = np.zeros((n, 2 * n + 1), dtype=np.uint8)
        for i in range(n):
            tab[i, n + i] = 1
            tab[i, 2 * n] = b[i]
        return tab

    @staticmethod
    def bell_pairs_tableau(num_qubits: int) -> np.ndarray:
        if num_qubits < 2 or num_qubits % 2 != 0:
            raise ValueError("num_qubits must be even >= 2")
        G = np.zeros((num_qubits, 2 * num_qubits), dtype=np.uint8)
        s = np.zeros(num_qubits, dtype=np.uint8)
        for k in range(num_qubits // 2):
            a, b = 2 * k, 2 * k + 1
            G[2 * k, a], G[2 * k, b] = 1, 1
            G[2 * k + 1, num_qubits + a], G[2 * k + 1, num_qubits + b] = 1, 1
        G_c, s_c = canonicalize_stabilizer_rref(G, s, num_qubits)
        return np.hstack([G_c, s_c[:, None]])

    @staticmethod
    def apply_pauli_operator(tableau: np.ndarray, x_ops: np.ndarray, z_ops: np.ndarray) -> np.ndarray:
        n = tableau.shape[0]
        xe = np.asarray(x_ops, dtype=np.uint8)
        ze = np.asarray(z_ops, dtype=np.uint8)
        G = tableau[:, : 2 * n].astype(np.uint8, copy=True)
        s = tableau[:, 2 * n].astype(np.uint8, copy=True)
        s ^= (((G[:, :n] @ ze) ^ (G[:, n:] @ xe)) & 1).astype(np.uint8)
        G_c, s_c = canonicalize_stabilizer_rref(G, s, n)
        return np.hstack([G_c, s_c[:, None]])

    @staticmethod
    def validate_tableau(tableau: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
        if not isinstance(tableau, np.ndarray) or np.issubdtype(tableau.dtype, np.bool_) or not np.issubdtype(tableau.dtype, np.integer):
            raise TypeError("tableau must be an integer numpy.ndarray")
        if tableau.shape != (n, 2 * n + 1):
            raise TypeError(f"tableau must have shape ({n}, {2 * n + 1})")
        if not np.all((tableau == 0) | (tableau == 1)):
            raise ValueError("tableau entries must be binary {0, 1}")
        G = tableau[:, : 2 * n].astype(np.uint8, copy=True)
        s = tableau[:, 2 * n].astype(np.uint8, copy=True)
        G_i = G.astype(np.int32)
        comm = ((G_i[:, :n] @ G_i[:, n:].T) + (G_i[:, n:] @ G_i[:, :n].T)) & 1
        if np.any(comm != 0):
            raise ValueError("Generators do not pairwise commute")
        G_c, s_c = canonicalize_stabilizer_rref(G, s, n)
        if G_c.shape[0] != n:
            raise ValueError("Stabilizer generators are not full rank")
        return G_c, s_c

    def sample_clifford_circuit(self, rng: np.random.Generator) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Samples an exact uniform P-qubit Clifford operator `(pauli_bits, transvections)` (`TV == 0`)."""
        P = self.P
        pauli_bits = rng.integers(0, 2, size=2 * P, dtype=np.uint8)
        transvections: List[np.ndarray] = []
        for k in range(P - 1, -1, -1):
            m = P - k
            if 2 * m <= 52:
                val = int(rng.integers(1, 1 << (2 * m), dtype=np.int64))
                x_sub = np.array([(val >> i) & 1 for i in range(2 * m)], dtype=np.uint8)
            else:
                while True:
                    x_sub = rng.integers(0, 2, size=2 * m, dtype=np.uint8)
                    if np.any(x_sub != 0):
                        break
            ox = np.concatenate([x_sub[m:], x_sub[:m]])
            j_piv = int(np.argmax(ox))
            free_bits = rng.integers(0, 2, size=2 * m - 1, dtype=np.uint8)
            z_sub = np.zeros(2 * m, dtype=np.uint8)
            if j_piv > 0:
                z_sub[:j_piv] = free_bits[:j_piv]
            if j_piv + 1 < 2 * m:
                z_sub[j_piv + 1 :] = free_bits[j_piv:]
            z_sub[j_piv] = np.uint8(1 ^ (int(np.sum(ox & z_sub)) & 1))
            for h_sub in _transvections_mapping_e0f0(x_sub, z_sub, m):
                h_full = np.zeros(2 * P, dtype=np.uint8)
                h_full[k:P] = h_sub[:m]
                h_full[P + k : 2 * P] = h_sub[m:]
                transvections.append(h_full)
        return pauli_bits, transvections

    def encode_with_ancillas(
        self, data_tableau: np.ndarray, circuit: Tuple[np.ndarray, List[np.ndarray]]
    ) -> np.ndarray:
        G_d, s_d = self.validate_tableau(data_tableau, self.num_data)
        pauli_bits, transvections = circuit
        P, nd = self.P, self.num_data
        G = np.zeros((P, 2 * P), dtype=np.uint8)
        s = np.zeros(P, dtype=np.uint8)
        G[:nd, :nd] = G_d[:, :nd]
        G[:nd, P : P + nd] = G_d[:, nd:]
        s[:nd] = s_d
        for t_i in range(self.num_syndrome):
            G[nd + t_i, P + nd + t_i] = 1

        s ^= (((G[:, :P] @ pauli_bits[P:]) ^ (G[:, P:] @ pauli_bits[:P])) & 1).astype(np.uint8)
        for h in transvections:
            ips = ((G[:, :P] @ h[P:]) ^ (G[:, P:] @ h[:P])) & 1
            ac = np.flatnonzero(ips)
            if len(ac) > 0:
                gs = np.sum(_pauli_g_phase_rows(G[ac, :P], G[ac, P:], h[:P], h[P:]), axis=1)
                s[ac] ^= (((gs - 1) & 3) == 2).astype(np.uint8)
                G[ac] ^= h[None, :]
        G_c, s_c = canonicalize_stabilizer_rref(G, s, P)
        return np.hstack([G_c, s_c[:, None]])

    @staticmethod
    def affine_flag_born_pin(
        tableau: np.ndarray,
        perm: Sequence[int] | np.ndarray | None = None,
        c_mask: Sequence[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        return affine_flag_born_pin(tableau, perm=perm, c_mask=c_mask)

    @classmethod
    def measure_z(
        cls,
        tableau: np.ndarray,
        qubits: int | Sequence[int] | np.ndarray,
        coin_source: Tuple[Sequence[int] | np.ndarray | None, Sequence[int] | np.ndarray | None]
        | Callable[[bytes, int], int]
        | np.random.Generator
        | None = None,
    ) -> Tuple[int | np.ndarray, np.ndarray]:
        """
        Projectively measures `qubits` in the computational Z basis on an n-qubit stabilizer tableau
        in O(n^3) total time across an entire P-qubit trajectory (O(n^3) initial RREF/pin + O(n^2)
        incremental canonical-RREF update per random collapse, O(log n) per deterministic readout).

        - `coin_source = (perm, c_mask)`: order- and history-invariant affine-flag Born pinning
          (requires a fixed coordinate priority `perm` independent of the measurement order `qubits`).
        - `coin_source = callable(canon_rref_bytes, qubit) -> bit`: per-step canonical-RREF hash callback.
        - `coin_source = np.random.Generator`: standard i.i.d. Born sampling.
        - `coin_source = None`: deterministic-only mode (raises ValueError if outcome is random).
        """
        if not isinstance(tableau, np.ndarray) or tableau.ndim != 2:
            raise TypeError("tableau must be a 2D integer numpy.ndarray")
        n = tableau.shape[0]
        G_c, s_c = cls.validate_tableau(tableau, n)
        piv_cols = np.argmax(G_c, axis=1)

        scalar_query = isinstance(qubits, (int, np.integer)) and not isinstance(qubits, bool)
        q_list = [int(qubits)] if scalar_query else [int(q) for q in qubits]
        for q in q_list:
            if q < 0 or q >= n:
                raise ValueError(f"Measured qubit {q} out of range [0, {n})")

        flag_mode = isinstance(coin_source, tuple)
        x_star_pinned: np.ndarray | None = None
        if flag_mode:
            if len(coin_source) != 2:
                raise ValueError("Tuple coin_source must be (perm, c_mask)")
            perm_in, cmask_in = coin_source
            perm_arr = np.arange(n, dtype=np.int64) if perm_in is None else np.asarray(perm_in, dtype=np.int64)
            if perm_arr.shape != (n,) or not np.array_equal(np.sort(perm_arr), np.arange(n, dtype=np.int64)):
                raise ValueError(f"perm must be a permutation of range({n})")
            c_arr = np.zeros(n, dtype=np.uint8) if cmask_in is None else np.asarray(cmask_in, dtype=np.uint8)
            if c_arr.shape != (n,) or np.any((c_arr != 0) & (c_arr != 1)):
                raise ValueError(f"c_mask must be a 1D binary array of length {n}")
            # By Chernoff subset consistency (x*(A') == x*(A)), a single O(n^3) evaluation suffices for all steps!
            x_star_pinned = _affine_flag_from_canonical_rref(G_c, s_c, perm_arr, c_arr)

        outcomes = np.empty(len(q_list), dtype=np.uint8)
        for idx, q in enumerate(q_list):
            if not np.any(G_c[:, q]):
                det_bit, G_c, s_c, piv_cols = _measure_single_z_rref_o_n2(G_c, s_c, piv_cols, q, 0)
                outcomes[idx] = det_bit
                continue

            if flag_mode:
                assert x_star_pinned is not None
                coin_bit = int(x_star_pinned[q])
            elif isinstance(coin_source, np.random.Generator):
                coin_bit = int(coin_source.integers(0, 2))
            elif callable(coin_source):
                packed = cls.pack_tableau(np.hstack([G_c, s_c[:, None]]))
                coin_bit = int(coin_source(packed, q)) & 1
            elif coin_source is None:
                raise ValueError(f"Qubit {q} has non-deterministic Z outcome and coin_source is None")
            else:
                raise TypeError("Unsupported coin_source type")

            bit, G_c, s_c, piv_cols = _measure_single_z_rref_o_n2(G_c, s_c, piv_cols, q, coin_bit)
            outcomes[idx] = bit

        post_tab = np.hstack([G_c, s_c[:, None]])
        return (int(outcomes[0]) if scalar_query else outcomes), post_tab

    def project_ancilla_syndromes(
        self,
        encoded_tableau: np.ndarray,
        circuit: Tuple[np.ndarray, List[np.ndarray]],
        coin_source: Tuple[Sequence[int] | np.ndarray | None, Sequence[int] | np.ndarray | None]
        | Callable[[bytes, int], np.ndarray]
        | np.random.Generator
        | None = None,
    ) -> Tuple[bool, float, int | None, np.ndarray]:
        """
        Inverts `circuit` and performs projective `|0>` syndrome measurement on all ancillas.
        - If `coin_source` is `(perm, c_mask)`, uses order-invariant affine-flag Born pinning.
        - If `coin_source` is a `Callable[[canonical_rref_bytes, k], bits]`, uses state-hash Born pinning.
        - If `coin_source` is a `np.random.Generator`, samples `k` i.i.d. Born coins from `rng`.
        - If `coin_source` is `None`, accepts iff `prob == 1.0` (`k == 0`).
        Returns `(accepted, acceptance_prob, num_random_ancillas_or_None, post_data_tableau)`.
        """
        G_c, s_c = self.validate_tableau(encoded_tableau, self.P)
        canon_rref_bytes = self.pack_tableau(np.hstack([G_c, s_c[:, None]]))
        G, s = G_c.copy(), s_c.copy()
        pauli_bits, transvections = circuit
        P, nd = self.P, self.num_data

        for h in reversed(transvections):
            ips = ((G[:, :P] @ h[P:]) ^ (G[:, P:] @ h[:P])) & 1
            ac = np.flatnonzero(ips)
            if len(ac) > 0:
                gs = np.sum(_pauli_g_phase_rows(G[ac, :P], G[ac, P:], h[:P], h[P:]), axis=1)
                s[ac] ^= (((gs + 1) & 3) == 2).astype(np.uint8)
                G[ac] ^= h[None, :]
        s ^= (((G[:, :P] @ pauli_bits[P:]) ^ (G[:, P:] @ pauli_bits[:P])) & 1).astype(np.uint8)

        inv_pre_meas = np.hstack([G.copy(), s[:, None]]) if isinstance(coin_source, tuple) else None

        rand_ancillas = 0
        for q in range(nd, P):
            anticomm = np.flatnonzero(G[:, q])
            if len(anticomm) > 0:
                rand_ancillas += 1
                piv = int(anticomm[0])
                wp, sp = G[piv].copy(), int(s[piv])
                others = anticomm[1:]
                if len(others) > 0:
                    gs = np.sum(_pauli_g_phase_rows(G[others, :P], G[others, P:], wp[:P], wp[P:]), axis=1)
                    s[others] ^= np.uint8(sp) ^ (((gs & 3) == 2).astype(np.uint8))
                    G[others] ^= wp[None, :]
                G[piv] = 0
                G[piv, P + q] = 1
                s[piv] = 0

        col_order = list(range(nd)) + list(range(P, P + nd)) + list(range(nd, P)) + list(range(P + nd, 2 * P))
        G_w, s_w = G.copy(), s.copy()
        r_piv = 0
        for col in col_order:
            if r_piv >= P:
                break
            nz = np.flatnonzero(G_w[r_piv:, col])
            if len(nz) == 0:
                continue
            sw = r_piv + int(nz[0])
            if sw != r_piv:
                G_w[[r_piv, sw]] = G_w[[sw, r_piv]]
                s_w[[r_piv, sw]] = s_w[[sw, r_piv]]
            elim = np.flatnonzero(G_w[:, col])
            elim = elim[elim != r_piv]
            if len(elim) > 0:
                wp, sp = G_w[r_piv], int(s_w[r_piv])
                gs = np.sum(_pauli_g_phase_rows(G_w[elim, :P], G_w[elim, P:], wp[:P], wp[P:]), axis=1)
                s_w[elim] ^= np.uint8(sp) ^ (((gs & 3) == 2).astype(np.uint8))
                G_w[elim] ^= wp[None, :]
            r_piv += 1

        if np.any(s_w[nd:] != 0):
            return False, 0.0, None, np.zeros((nd, 2 * nd + 1), dtype=np.uint8)

        rec_data = np.hstack([G_w[:nd, :nd], G_w[:nd, P : P + nd], s_w[:nd, None]])
        prob = float(2.0 ** (-rand_ancillas))
        if rand_ancillas == 0:
            return True, 1.0, 0, rec_data
        if coin_source is None:
            return False, prob, rand_ancillas, rec_data
        if isinstance(coin_source, tuple):
            perm_in, cmask_in = coin_source
            x_star = affine_flag_born_pin(inv_pre_meas, perm=perm_in, c_mask=cmask_in)
            return bool(np.all(x_star[nd:] == 0)), prob, rand_ancillas, rec_data
        if isinstance(coin_source, np.random.Generator):
            coins = coin_source.integers(0, 2, size=rand_ancillas, dtype=np.uint8)
        else:
            coins = np.asarray(coin_source(canon_rref_bytes, rand_ancillas), dtype=np.uint8)
        return bool(np.all(coins == 0)), prob, rand_ancillas, rec_data
