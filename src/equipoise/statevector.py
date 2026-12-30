# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
statevector.py — Pure-Exchange Zero-Field Floquet Spin Simulator (Heisenberg RVB, XYZ,
Dzyaloshinskii-Moriya Kramers CSE) & Symmetry-Breaking Expander Syndrome Simulator.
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


def kramers_doublet_splittings(levels: np.ndarray, *, periodic_2pi: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pairs sorted eigenlevels into Kramers doublets (resolving the `+-pi` branch cut on `S^1` when
    `periodic_2pi=True`) and returns `(doublet_centers, intra_doublet_splittings)`.
    """
    arr = np.asarray(levels)
    if arr.ndim != 1 or len(arr) < 2 or (len(arr) % 2) != 0:
        raise ValueError("Kramers doublet pairing requires a 1D array with an even number of levels >= 2")
    raw = np.angle(arr) if np.iscomplexobj(arr) else arr.astype(np.float64)
    if not periodic_2pi:
        vals = np.sort(raw)
        return 0.5 * (vals[0::2] + vals[1::2]), vals[1::2] - vals[0::2]

    vals = np.sort(np.mod(raw + math.pi, 2.0 * math.pi) - math.pi)
    split_a = vals[1::2] - vals[0::2]
    vals_b = np.empty_like(vals)
    vals_b[:-1] = vals[1:]
    vals_b[-1] = vals[0] + 2.0 * math.pi
    split_b = vals_b[1::2] - vals_b[0::2]
    if float(np.max(split_b)) < float(np.max(split_a)):
        raw_centers = np.mod(0.5 * (vals_b[0::2] + vals_b[1::2]) + math.pi, 2.0 * math.pi) - math.pi
        order = np.argsort(raw_centers)
        return raw_centers[order], split_b[order]
    return 0.5 * (vals[0::2] + vals[1::2]), split_a


def adjacent_gap_ratio(
    levels: np.ndarray,
    *,
    periodic_2pi: bool | None = None,
    kramers_doublets: bool = False,
    kramers_tol: float = 1e-8,
) -> float:
    """
    `levels` are eigenphases on the circle (`periodic_2pi=True`) or energies on the line (`False`); by default, complex
    eigenvalues and real levels that fit in one turn are taken as phases, and a wider real spectrum as energies.

    Computes the Oganesyan-Huse / Atas et al. mean adjacent level-spacing ratio `<r>`:
      - Integrable (Poisson)                  : <r> ~= 0.3863
      - Chaotic circular orthogonal (COE)     : <r> ~= 0.5295
      - Chaotic circular unitary (CUE)        : <r> ~= 0.5996
      - Chaotic circular symplectic (CSE)     : <r> ~= 0.6744 (requires `kramers_doublets=True`)

    When `kramers_doublets=False`, exact degeneracies are NOT stripped (yielding `<r> -> 0` as a
    diagnostic of unresolved symmetry or Kramers degeneracy). When `kramers_doublets=True`, levels
    are verified to form Kramers pairs within `kramers_tol` (branch-cut-safe on `S^1`) and collapsed
    to doublet centers before computing consecutive gap ratios.
    """
    if periodic_2pi is None:
        lv = np.asarray(levels)
        periodic_2pi = bool(np.iscomplexobj(lv) or lv.size == 0 or float(np.ptp(lv)) <= 2.0 * math.pi)
    if kramers_doublets:
        vals, splits = kramers_doublet_splittings(levels, periodic_2pi=periodic_2pi)
        max_split = float(np.max(splits))
        if max_split > kramers_tol:
            raise ValueError(
                f"Spectrum violates Kramers degeneracy: max intra-doublet splitting {max_split:.3e} > {kramers_tol:.1e}"
            )
    else:
        arr = np.asarray(levels)
        raw = np.angle(arr) if np.iscomplexobj(arr) else arr.astype(np.float64)
        vals = np.sort(np.mod(raw + math.pi, 2.0 * math.pi) - math.pi) if periodic_2pi else np.sort(raw)

    if periodic_2pi:
        if len(vals) < 3:
            raise ValueError("Need at least 3 distinct levels (or Kramers doublets) on S^1")
        spacings = np.diff(np.append(vals, vals[0] + 2.0 * math.pi))
        s_left, s_right = spacings, np.roll(spacings, -1)
    else:
        spacings = np.diff(vals)
        if len(spacings) < 2:
            raise ValueError("Need at least 3 distinct levels (or Kramers doublets) to compute adjacent gap ratios")
        s_left, s_right = spacings[:-1], spacings[1:]
    numer = np.minimum(s_left, s_right)
    denom = np.maximum(s_left, s_right)
    ratios = np.where(denom > 0.0, numer / np.where(denom > 0.0, denom, 1.0), 0.0)
    return float(np.mean(ratios))


def _apply_2q_cols(mat: np.ndarray, p_tot: int, s1: int, s2: int, g: np.ndarray) -> np.ndarray:
    """Applies a 2-spin gate `g` to sites `(s1, s2)` across all columns of `mat` (shape `(2^P, D)`)."""
    d_cols = mat.shape[1]
    t = mat.reshape((2,) * p_tot + (d_cols,))
    m = np.moveaxis(t, (s1, s2), (0, 1)).reshape(4, -1)
    return np.moveaxis((g @ m).reshape((2,) * p_tot + (d_cols,)), (0, 1), (s1, s2)).reshape(1 << p_tot, d_cols)


class ExchangeSpinSimulator:
    """
    Zero-field (`B = 0`) pure 2-spin exchange Floquet simulator supporting:
      - `"heisenberg"` : Isotropic SU(2) exchange `J (X X + Y Y + Z Z)` conserving `(S_tot^2, S_tot^z)`
                         and evolving valence-bond dimers inside the Resonating Valence Bond (RVB)
                         singlet subspace (`S_tot = 0`), immune to collective SU(2) field rotations.
      - `"xyz"`        : Anisotropic symmetric exchange `J_x XX + J_y YY + J_z ZZ` conserving the
                         Klein four-group `Z_2 x Z_2 = {I, prod X, prod Y, prod Z}` (realizing COE
                         for `palindromic=True` and CUE for `palindromic=False` inside each sector).
      - `"xyz_dm"`     : Symmetric `XYZ` + antisymmetric Dzyaloshinskii-Moriya spin-orbit exchange
                         `D . (sigma_i x sigma_j)` (`B = 0`, Kramers time-reversal invariant; realizes
                         exact Kramers doublets and Dyson CSE `<r> ~= 0.674` at odd `P` when `palindromic=True`).
    """

    _SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    _SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    _SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    _XX = np.kron(_SX, _SX)
    _YY = np.kron(_SY, _SY)
    _ZZ = np.kron(_SZ, _SZ)
    _DMX = np.kron(_SY, _SZ) - np.kron(_SZ, _SY)
    _DMY = np.kron(_SZ, _SX) - np.kron(_SX, _SZ)
    _DMZ = np.kron(_SX, _SY) - np.kron(_SY, _SX)

    def __init__(
        self,
        num_data: int = 4,
        num_ancillas: int = 6,
        depth: int = 8,
        interaction: str = "heisenberg",
        palindromic: bool = False,
    ):
        if num_data < 1 or num_ancillas < 0 or (num_ancillas % 2) != 0:
            raise ValueError("Require num_data >= 1 and even num_ancillas >= 0")
        p_tot = num_data + num_ancillas
        if p_tot < 2 or p_tot > 18:
            raise ValueError("Total spin count P must be in [2, 18]")
        if depth < 1 or depth > 64:
            raise ValueError("depth must be in [1, 64]")
        if interaction not in ("heisenberg", "xyz", "xyz_dm"):
            raise ValueError("interaction must be 'heisenberg', 'xyz', or 'xyz_dm'")

        self.num_data = int(num_data)
        self.num_ancillas = int(num_ancillas)
        self.P = p_tot
        self.depth = int(depth)
        self.interaction = interaction
        self.palindromic = bool(palindromic)
        self._cached_sym_basis: np.ndarray | None = None

    @staticmethod
    def singlet_dimer_state(num_spins: int) -> np.ndarray:
        """Constructs the product of spin-0 valence-bond singlets `(|01> - |10>)/sqrt(2)`."""
        if num_spins == 0:
            return np.array([1.0 + 0.0j], dtype=np.complex128)
        if num_spins < 2 or (num_spins % 2) != 0:
            raise ValueError("singlet_dimer_state requires an even number of spins >= 2")
        dimer = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)
        state = dimer
        for _ in range(num_spins // 2 - 1):
            state = np.kron(state, dimer)
        return state

    @classmethod
    def _bond_unitary(cls, interaction: str, params: np.ndarray) -> np.ndarray:
        if interaction == "heisenberg":
            j = float(params[0])
            ep = np.exp(-1j * j)
            c2, s2 = math.cos(2.0 * j), -1j * math.sin(2.0 * j)
            g = np.array(
                [
                    [ep, 0.0, 0.0, 0.0],
                    [0.0, np.conj(ep) * c2, np.conj(ep) * s2, 0.0],
                    [0.0, np.conj(ep) * s2, np.conj(ep) * c2, 0.0],
                    [0.0, 0.0, 0.0, ep],
                ],
                dtype=np.complex128,
            )
            return g
        if interaction == "xyz":
            jx, jy, jz = float(params[0]), float(params[1]), float(params[2])
            ep = np.exp(-1j * (jx - jy + jz))
            em = np.exp(-1j * (-jx + jy + jz))
            fp = np.exp(-1j * (jx + jy - jz))
            fm = np.exp(-1j * (-jx - jy - jz))
            ce, se = 0.5 * (ep + em), 0.5 * (ep - em)
            cf, sf = 0.5 * (fp + fm), 0.5 * (fp - fm)
            return np.array(
                [
                    [ce, 0.0, 0.0, se],
                    [0.0, cf, sf, 0.0],
                    [0.0, sf, cf, 0.0],
                    [se, 0.0, 0.0, ce],
                ],
                dtype=np.complex128,
            )
        jx, jy, jz, dx, dy, dz = (float(x) for x in params)
        h_mat = (
            jx * cls._XX
            + jy * cls._YY
            + jz * cls._ZZ
            + dx * cls._DMX
            + dy * cls._DMY
            + dz * cls._DMZ
        )
        vals, vecs = np.linalg.eigh(h_mat)
        return (vecs * np.exp(-1j * vals)) @ vecs.conj().T

    def sample_circuit(self, rng: np.random.Generator) -> list[list[Tuple[int, int, np.ndarray]]]:
        """Samples zero-field 2-spin exchange layers (palindromically symmetrized if `palindromic=True`)."""
        base_layers: list[list[Tuple[int, int, np.ndarray]]] = []
        for _ in range(self.depth):
            perm = rng.permutation(self.P)
            bonds: list[Tuple[int, int, np.ndarray]] = []
            for k in range(self.P // 2):
                u, v = int(perm[2 * k]), int(perm[2 * k + 1])
                if self.interaction == "heisenberg":
                    pars = rng.uniform(0.2, 1.2, size=1)
                elif self.interaction == "xyz":
                    pars = rng.uniform(0.2, 1.1, size=3)
                else:
                    pars = np.concatenate([rng.uniform(0.2, 0.9, size=3), rng.uniform(-0.6, 0.6, size=3)])
                bonds.append((u, v, self._bond_unitary(self.interaction, pars)))
            base_layers.append(bonds)
        if not self.palindromic:
            return base_layers
        mirror = [list(reversed(bonds)) for bonds in reversed(base_layers)]
        return base_layers + mirror

    def evolve_state(self, psi: np.ndarray, circuit, *, inverse: bool = False) -> np.ndarray:
        out = np.asarray(psi, dtype=np.complex128).copy()
        if out.shape != (1 << self.P,):
            raise ValueError(f"psi must have shape ({1 << self.P},)")
        if not inverse:
            for bonds in circuit:
                for u, v, g in bonds:
                    out = apply_2q_gate(out, self.P, u, v, g)
        else:
            for bonds in reversed(circuit):
                for u, v, g in reversed(bonds):
                    out = apply_2q_gate(out, self.P, u, v, g.conj().T)
        return out

    def forward_with_singlet_ancillas(self, psi_data: np.ndarray, circuit) -> np.ndarray:
        """Couples `psi_data` with `num_ancillas // 2` spin-0 singlet dimers and evolves under pure exchange."""
        d_arr = np.asarray(psi_data, dtype=np.complex128)
        if d_arr.shape != (1 << self.num_data,) or abs(float(np.linalg.norm(d_arr)) - 1.0) > 1e-9:
            raise ValueError("psi_data must be a unit-normalized statevector of length 2**num_data")
        anc_singlet = self.singlet_dimer_state(self.num_ancillas)
        psi_init = np.kron(d_arr, anc_singlet)
        return self.evolve_state(psi_init, circuit, inverse=False)

    def project_singlet_ancillas(self, psi_evolved: np.ndarray, circuit) -> Tuple[float, np.ndarray]:
        """Time-reverses `circuit` and projects ancilla pairs back onto the spin-0 singlet dimer product."""
        psi_back = self.evolve_state(psi_evolved, circuit, inverse=True)
        grid = psi_back.reshape(1 << self.num_data, 1 << self.num_ancillas)
        anc_singlet = self.singlet_dimer_state(self.num_ancillas)
        amps = grid @ np.conj(anc_singlet)
        prob = float(np.sum(np.abs(amps) ** 2))
        post = amps / math.sqrt(prob) if prob > 1e-300 else np.zeros(1 << self.num_data, dtype=np.complex128)
        return prob, post

    def _symmetry_basis(self) -> np.ndarray:
        if self._cached_sym_basis is not None:
            return self._cached_sym_basis
        dim = 1 << self.P
        idx = np.arange(dim)
        if self.interaction == "xyz_dm":
            # 3-axis Dzyaloshinskii-Moriya spin-orbit exchange breaks all unitary spin symmetries.
            basis = np.eye(dim, dtype=np.complex128)
        elif self.interaction == "xyz" and (self.P % 2) == 0:
            # Even P: project onto Klein Z_2 x Z_2 sector (Pi_Z = +1, Pi_X = +1) of dimension 2^(P - 2).
            mask = dim - 1
            reps = idx[(np.bitwise_count(idx) % 2 == 0) & (idx < (idx ^ mask))]
            basis = np.zeros((dim, len(reps)), dtype=np.complex128)
            inv_s2 = 1.0 / math.sqrt(2.0)
            basis[reps, np.arange(len(reps))] = inv_s2
            basis[reps ^ mask, np.arange(len(reps))] = inv_s2
        elif self.interaction == "xyz":
            # Odd P: {Pi_X, Pi_Z} = 0 forces 2-fold parity degeneracy; project onto Pi_Z = +1 (dim 2^(P - 1)).
            reps = idx[np.bitwise_count(idx) % 2 == 0]
            basis = np.zeros((dim, len(reps)), dtype=np.complex128)
            basis[reps, np.arange(len(reps))] = 1.0
        else:
            # Isotropic Heisenberg: project onto minimal total spin S_tot = 0 (even P, RVB singlets)
            # or S_tot = 1/2 (odd P) inside S_tot^z = (P - 2 * (P // 2)) / 2.
            reps = idx[np.bitwise_count(idx) == (self.P // 2)]
            m = len(reps)
            pos_map = {int(x): i for i, x in enumerate(reps)}
            s2 = np.zeros((m, m), dtype=np.float64)
            sz_val = 0.5 * (self.P - 2 * (self.P // 2))
            for col, x in enumerate(reps):
                s2[col, col] += 0.75 * self.P
                for i in range(self.P):
                    bi = (int(x) >> i) & 1
                    for j in range(i + 1, self.P):
                        bj = (int(x) >> j) & 1
                        if bi == bj:
                            s2[col, col] += 0.5
                        else:
                            y = int(x) ^ (1 << i) ^ (1 << j)
                            s2[pos_map[y], col] += 1.0
                            s2[col, col] -= 0.5
            evals, evecs = np.linalg.eigh(s2)
            sec_vecs = evecs[:, np.abs(evals - sz_val * (sz_val + 1.0)) < 1e-8]
            basis = np.zeros((dim, sec_vecs.shape[1]), dtype=np.complex128)
            basis[reps, :] = sec_vecs
        self._cached_sym_basis = basis
        return basis

    def floquet_operator(self, circuit, *, resolve_symmetry: bool = False) -> np.ndarray:
        """
        Constructs the exact Floquet unitary `U_F` (for `P <= 12`), either on the full `2^P` Hilbert
        space (`resolve_symmetry=False`) or projected onto an irreducible unitary symmetry block.
        """
        if self.P > 12:
            raise ValueError("Exact Floquet operator construction requires P <= 12")
        basis = self._symmetry_basis() if resolve_symmetry else np.eye(1 << self.P, dtype=np.complex128)
        evolved = basis.copy()
        for bonds in circuit:
            for u, v, g in bonds:
                evolved = _apply_2q_cols(evolved, self.P, u, v, g)
        return evolved if not resolve_symmetry else (basis.conj().T @ evolved)

    def floquet_time_reversal_error(self, circuit) -> float:
        """
        Computes `||Theta U_F Theta^{-1} - U_F^{-1}||_F / sqrt(2^P)` under physical spin-1/2
        time reversal `Theta = (i sigma^y)^{otimes P} K` (`Theta^2 = (-1)^P I`).
        Even when every step Hamiltonian is `Theta`-invariant, Floquet time-reversal
        `Theta U_F Theta^{-1} = U_F^{-1}` holds (`~0`) for symmetric/palindromic cycles
        and is generically broken (`O(1)`) by chiral step ordering.
        """
        u_f = self.floquet_operator(circuit, resolve_symmetry=False)
        dim = 1 << self.P
        signs = np.where((np.bitwise_count(np.arange(dim)) & 1) == 1, -1.0, 1.0)
        u_tr = (signs[:, None] * np.conj(u_f[::-1, ::-1])) * signs[None, :]
        return float(np.linalg.norm(u_tr - u_f.conj().T) / math.sqrt(float(dim)))

    def floquet_eigenphases(self, circuit, *, resolve_symmetry: bool = True) -> np.ndarray:
        """
        Computes sorted Floquet eigenphases in `(-pi, pi]`, projecting onto an irreducible unitary
        symmetry sector when `resolve_symmetry=True` so unitary multiplet degeneracies do not mask
        Wigner-Dyson level repulsion (antiunitary Kramers doublets at odd `P` are preserved).
        """
        u_sec = self.floquet_operator(circuit, resolve_symmetry=resolve_symmetry)
        return np.sort(np.angle(np.linalg.eigvals(u_sec)))
