# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
clifford.py — Koenig-Smolin Exact Uniform Sp(2P, F_2) Sampler & Stabilizer Syndrome Projector.
"""

from __future__ import annotations

from typing import Callable, List, Tuple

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


class SymplecticCliffordSimulator:
    """
    Aaronson-Gottesman-style binary symplectic stabilizer simulator (`F_2^{P x (2P+1)}`;
    stabilizer rows only, no destabilizers, measurement by F_2 Gaussian elimination)
    with Koenig-Smolin exact uniform `Sp(2P, F_2)` sampling (`TV == 0`) and single-pass
    RREF projective ancilla syndrome measurement (supporting Born-pinned `coin_fn`).
    """

    def __init__(self, num_data: int = 16, num_syndrome: int = 128):
        if not isinstance(num_data, int) or isinstance(num_data, bool) or num_data < 1 or num_data > 256:
            raise ValueError("num_data must be an integer in [1, 256]")
        if not isinstance(num_syndrome, int) or isinstance(num_syndrome, bool) or num_syndrome < 1 or num_syndrome > 512:
            raise ValueError("num_syndrome must be an integer in [1, 512]")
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

    def project_ancilla_syndromes(
        self,
        encoded_tableau: np.ndarray,
        circuit: Tuple[np.ndarray, List[np.ndarray]],
        coin_source: Callable[[bytes, int], np.ndarray] | np.random.Generator | None = None,
    ) -> Tuple[bool, float, int | None, np.ndarray]:
        """
        Inverts `circuit` and performs projective `|0>` syndrome measurement on all ancillas.
        - If `coin_source` is a `Callable[[canonical_rref_bytes, k], bits]`, implements
          **Born pinning** (*state-class-bound Born sampling* invariant under GL(P, F_2) row ops).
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
        if isinstance(coin_source, np.random.Generator):
            coins = coin_source.integers(0, 2, size=rand_ancillas, dtype=np.uint8)
        else:
            coins = np.asarray(coin_source(canon_rref_bytes, rand_ancillas), dtype=np.uint8)
        return bool(np.all(coins == 0)), prob, rand_ancillas, rec_data
