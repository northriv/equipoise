# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
statevector.py — Non-Clifford XYZ Expander Scrambler & Multi-Basis Ancilla Syndrome Simulator.
"""

from __future__ import annotations

import math
from typing import Callable, Tuple

import numpy as np


def apply_1q_gate(psi: np.ndarray, p_tot: int, site: int, g: np.ndarray) -> np.ndarray:
    t = psi.reshape((2,) * p_tot)
    m = np.moveaxis(t, site, 0).reshape(2, -1)
    return np.moveaxis((g @ m).reshape((2,) * p_tot), 0, site).reshape(-1)


def apply_2q_gate(psi: np.ndarray, p_tot: int, s1: int, s2: int, g: np.ndarray) -> np.ndarray:
    t = psi.reshape((2,) * p_tot)
    m = np.moveaxis(t, (s1, s2), (0, 1)).reshape(4, -1)
    return np.moveaxis((g @ m).reshape((2,) * p_tot), (0, 1), (s1, s2)).reshape(-1)


class QuantumExpanderSimulator:
    """
    Statevector quantum scrambler (`P <= 18` qubits) combining:
      1. 6-state stabilizer ancillas `{|0>, |1>, |+>, |->, |+i>, |-i>}`
      2. Exact integer Pauli 1-design twirl `X^a Z^b`
      3. 16 symmetry-breaking (`U(1)` and `Z_2`) 2-qubit XYZ entanglers (`depth = 24`)
      4. Born-rule projective ancilla measurement (supporting state-class-bound `threshold_fn`).
    """

    def __init__(self, num_data: int = 4, num_ancillas: int = 8, depth: int = 24):
        if num_data < 1 or num_ancillas < 2 or (num_data + num_ancillas) % 2 != 0 or (num_data + num_ancillas) > 18:
            raise ValueError("Require num_data >= 1, num_ancillas >= 2, and even total qubits <= 18")
        if depth < 2 or depth > 64:
            raise ValueError("depth must be in [2, 64]")
        self.num_data = int(num_data)
        self.num_ancillas = int(num_ancillas)
        self.P = self.num_data + self.num_ancillas
        self.depth = int(depth)

        inv_s2 = 1.0 / math.sqrt(2.0)
        self._H = np.array([[inv_s2, inv_s2], [inv_s2, -inv_s2]], dtype=np.complex128)
        self._S = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
        self._ANCILLA_CLIFFORDS = (
            np.eye(2, dtype=np.complex128),
            self._H,
            self._S @ self._H,
        )
        self._T_POWERS = [
            np.array([[1.0, 0.0], [0.0, np.exp(1j * k * math.pi / 4.0)]], dtype=np.complex128)
            for k in range(8)
        ]
        self._PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        self._PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

        self._ENTANGLERS = []
        theta_minus_vals = (math.pi / 6.0, math.pi / 4.0, math.pi / 3.0, 5.0 * math.pi / 12.0)
        gamma_plus_delta = (
            (0.23, 0.31, 0.19),
            (0.41, -0.29, -0.27),
            (0.59, 0.47, 0.33),
            (0.73, -0.38, -0.21),
        )
        for tm in theta_minus_vals:
            cm, sm = math.cos(tm), -1j * math.sin(tm)
            for gamma, tp, delta in gamma_plus_delta:
                cp, sp = math.cos(tp), -1j * math.sin(tp)
                ez_p, ez_m = np.exp(-1j * gamma), np.exp(+1j * gamma)
                u_xyz = np.array(
                    [
                        [ez_p * cp, 0.0, 0.0, ez_p * sp],
                        [0.0, ez_m * cm, ez_m * sm, 0.0],
                        [0.0, ez_m * sm, ez_m * cm, 0.0],
                        [ez_p * sp, 0.0, 0.0, ez_p * cp],
                    ],
                    dtype=np.complex128,
                )
                cd, sd = math.cos(delta), -1j * math.sin(delta)
                rx_i = np.kron(np.array([[cd, sd], [sd, cd]], dtype=np.complex128), np.eye(2, dtype=np.complex128))
                self._ENTANGLERS.append(rx_i @ u_xyz)

    def sample_circuit(self, rng: np.random.Generator):
        ancilla_bases = rng.integers(0, 3, size=self.num_ancillas, dtype=np.int64)
        twirl_bits = rng.integers(0, 4, size=self.P, dtype=np.int64)
        perm_init = [int(x) for x in rng.permutation(self.P)]
        layers = []
        for _ in range(self.depth):
            p_m = rng.permutation(self.P)
            matching = [(int(p_m[2 * k]), int(p_m[2 * k + 1])) for k in range(self.P // 2)]
            t_idx = rng.integers(0, 8, size=self.P, dtype=np.int64)
            e_idx = rng.integers(0, len(self._ENTANGLERS), size=len(matching), dtype=np.int64)
            layers.append((matching, t_idx, e_idx))
        return ancilla_bases, twirl_bits, perm_init, layers

    def forward_circuit(self, psi_data: np.ndarray, circuit) -> np.ndarray:
        if not isinstance(psi_data, np.ndarray) or not np.issubdtype(psi_data.dtype, np.inexact):
            raise TypeError("psi_data must be a floating or complexfloating numpy.ndarray")
        if psi_data.shape != (1 << self.num_data,) or not np.all(np.isfinite(psi_data)):
            raise ValueError("Invalid psi_data")
        if abs(float(np.linalg.norm(psi_data)) - 1.0) > 1e-9:
            raise ValueError("psi_data must be unit-normalized")

        ancilla_bases, twirl_bits, perm_init, layers = circuit
        psi = np.zeros(1 << self.P, dtype=np.complex128)
        psi[:: (1 << self.num_ancillas)] = psi_data

        for t_i in range(self.num_ancillas):
            b_sel = int(ancilla_bases[t_i])
            if b_sel != 0:
                psi = apply_1q_gate(psi, self.P, self.num_data + t_i, self._ANCILLA_CLIFFORDS[b_sel])

        psi = psi.reshape((2,) * self.P).transpose(perm_init).reshape(-1)
        for i in range(self.P):
            qb = int(twirl_bits[i])
            if qb & 1:
                psi = apply_1q_gate(psi, self.P, i, self._PAULI_Z)
            if qb & 2:
                psi = apply_1q_gate(psi, self.P, i, self._PAULI_X)

        for matching, t_idx, e_idx in layers:
            for i in range(self.P):
                g1 = self._T_POWERS[int(t_idx[i])] @ self._H
                psi = apply_1q_gate(psi, self.P, i, g1)
            for idx, (u, v) in enumerate(matching):
                psi = apply_2q_gate(psi, self.P, u, v, self._ENTANGLERS[int(e_idx[idx])])
        return psi

    def ancilla_zero_probability(self, psi_scrambled: np.ndarray, circuit) -> Tuple[float, np.ndarray]:
        if not isinstance(psi_scrambled, np.ndarray) or not np.issubdtype(psi_scrambled.dtype, np.complexfloating):
            raise TypeError("psi_scrambled must be a complexfloating numpy.ndarray")
        if psi_scrambled.shape != (1 << self.P,):
            raise TypeError(f"psi_scrambled must have shape ({1 << self.P},)")
        if not np.all(np.isfinite(psi_scrambled)) or abs(float(np.linalg.norm(psi_scrambled)) - 1.0) > 1e-7:
            raise ValueError("psi_scrambled must be finite and unit-normalized")

        ancilla_bases, twirl_bits, perm_init, layers = circuit
        psi = psi_scrambled.astype(np.complex128, copy=True)

        for matching, t_idx, e_idx in reversed(layers):
            for idx in range(len(matching) - 1, -1, -1):
                u, v = matching[idx]
                psi = apply_2q_gate(psi, self.P, u, v, self._ENTANGLERS[int(e_idx[idx])].conj().T)
            for i in range(self.P - 1, -1, -1):
                g1 = self._T_POWERS[int(t_idx[i])] @ self._H
                psi = apply_1q_gate(psi, self.P, i, g1.conj().T)

        for i in range(self.P - 1, -1, -1):
            qb = int(twirl_bits[i])
            if qb & 2:
                psi = apply_1q_gate(psi, self.P, i, self._PAULI_X)
            if qb & 1:
                psi = apply_1q_gate(psi, self.P, i, self._PAULI_Z)

        inv_perm = [0] * self.P
        for new_pos, old_pos in enumerate(perm_init):
            inv_perm[old_pos] = new_pos
        psi = psi.reshape((2,) * self.P).transpose(inv_perm).reshape(-1)

        for t_i in range(self.num_ancillas - 1, -1, -1):
            b_sel = int(ancilla_bases[t_i])
            if b_sel != 0:
                psi = apply_1q_gate(psi, self.P, self.num_data + t_i, self._ANCILLA_CLIFFORDS[b_sel].conj().T)

        grid = psi.reshape((1 << self.num_data, 1 << self.num_ancillas))
        prob = float(np.sum(np.abs(grid[:, 0]) ** 2))
        post = grid[:, 0] / math.sqrt(prob) if prob > 1e-300 else np.zeros(1 << self.num_data, dtype=np.complex128)
        return prob, post

    @staticmethod
    def canonical_state_bytes(psi: np.ndarray) -> bytes:
        """Canonicalizes `-0.0 -> +0.0` in little-endian IEEE-754 `complex128` (`<c16`)."""
        return np.ascontiguousarray(np.asarray(psi, dtype=np.complex128) + (0.0 + 0.0j), dtype="<c16").tobytes()

    def project_ancillas(
        self,
        psi_scrambled: np.ndarray,
        circuit,
        threshold_source: Callable[[bytes], float] | np.random.Generator | None = None,
        tol: float = 1e-7,
    ) -> Tuple[bool, float, np.ndarray]:
        prob, post = self.ancilla_zero_probability(psi_scrambled, circuit)
        if threshold_source is None:
            return (1.0 - prob <= tol), prob, post
        if prob >= 1.0 - 1e-12:
            return True, prob, post
        if prob <= 1e-300:
            return False, prob, post
        if isinstance(threshold_source, np.random.Generator):
            u_rand = float(threshold_source.random())
        else:
            u_rand = float(threshold_source(self.canonical_state_bytes(psi_scrambled)))
        return (u_rand < prob), prob, post
