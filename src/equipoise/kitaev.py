# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
kitaev.py — Abelian Z_2 Kitaev Toric Code (Stabilizer) & (Non-)Abelian Kitaev Honeycomb Spin Liquid.

Provides:
  1. `KitaevToricCode`      : Exact Pauli stabilizer realization on an `Lx x Ly` torus (`P = 2 Lx Ly`
                              link spins), featuring closed-loop condensate sampling via `affine_flag_born_pin`
                              (`TV == 0`), Abelian `e`-`m` mutual braiding (`-1`), and exact Kitaev-Preskill
                              topological entanglement entropy (`S_topo = -1` bit = `-ln 2`).
  2. `KitaevHoneycombModel` : Static (`H_K + H_kappa`) and zero-field chiral 3-step 2-spin Floquet
                              (`U_z U_y U_x`) Kitaev honeycomb spin-1/2 models across Abelian (`nu = 0`)
                              and Non-Abelian Ising anyon (`nu = +-1`) phases, including pi-flux vison
                              Majorana zero modes, microscopic Kato adiabatic 4-vortex non-Abelian braiding,
                              and exact `2^P` spin-space vs `P x P` Majorana cross-checks.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .clifford import (
    SymplecticCliffordSimulator,
    _pauli_g_phase_rows,
    affine_flag_born_pin,
    canonicalize_stabilizer_rref,
)
from .stm import (
    stm_check_stopped,
    stm_publish_qmc_sweep,
)


def _gf2_rank(mat: np.ndarray) -> int:
    a = mat.astype(np.uint8, copy=True)
    m, n = a.shape
    r = 0
    for col in range(n):
        if r >= m:
            break
        nz = np.flatnonzero(a[r:, col])
        if len(nz) == 0:
            continue
        sw = r + int(nz[0])
        if sw != r:
            a[[r, sw]] = a[[sw, r]]
        elim = np.flatnonzero(a[:, col])
        elim = elim[elim != r]
        if len(elim) > 0:
            a[elim] ^= a[r]
        r += 1
    return r


def spinor_fock_lift_so4(o_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Lifts an orthogonal Majorana zero-mode holonomy `O in SO(4)` to the exact 2-fermion Spin(4)
    Fock operator `U_fock = exp(-1/4 sum_{a,b} (log O)_{ab} gamma_a gamma_b) in SU(4)` satisfying
    exact Heisenberg covariance `U_fock^dag gamma_a U_fock = sum_b O_{ba} gamma_b` and fermion-parity
    conservation `[U_fock, -gamma_1 gamma_2 gamma_3 gamma_4] = 0`.

    Returns `(U_fock_4x4, U_phys_even_2x2, U_phys_odd_2x2)`, where `U_phys_even_2x2` and
    `U_phys_odd_2x2` are the physical Z_2-gauge-parity-projected 2-state topological qubit gates.
    """
    o_arr = np.asarray(o_mat, dtype=np.float64)
    if o_arr.shape != (4, 4):
        raise ValueError("o_mat must have shape (4, 4)")
    sym = 0.5 * (o_arr + o_arr.T)
    skew = 0.5 * (o_arr - o_arr.T)
    c_vals, q_vecs = np.linalg.eigh(sym)
    log_a = np.zeros((4, 4), dtype=np.float64)
    used = np.zeros(4, dtype=bool)
    for idx in range(4):
        if used[idx]:
            continue
        # Compare angles, not cosines: near pi the cosines of clearly different angles agree to 1e-6
        ang = np.arccos(np.clip(c_vals, -1.0, 1.0))
        grp = np.flatnonzero((~used) & (np.abs(ang - ang[idx]) < 1e-6))
        used[grp] = True
        q_g = q_vecs[:, grp]
        c_mean = float(np.clip(np.mean(c_vals[grp]), -1.0, 1.0))
        if c_mean > 1.0 - 1e-12:
            continue
        if c_mean < -1.0 + 1e-12:
            for p in range(0, len(grp), 2):
                u_v, v_v = q_g[:, p], q_g[:, p + 1]
                log_a += math.pi * (np.outer(v_v, u_v) - np.outer(u_v, v_v))
            continue
        theta = math.acos(c_mean)
        log_a += q_g @ ((theta / math.sin(theta)) * (q_g.T @ skew @ q_g)) @ q_g.T

    i2 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    gammas = [np.kron(sx, i2), np.kron(sy, i2), np.kron(sz, sx), np.kron(sz, sy)]
    gen = np.zeros((4, 4), dtype=np.complex128)
    for a in range(4):
        for b in range(a + 1, 4):
            gen += 0.5 * log_a[a, b] * (gammas[a] @ gammas[b])
    evals, evecs = np.linalg.eigh(1j * gen)
    u_fock = (evecs * np.exp(1j * evals)) @ evecs.conj().T
    even_idx = [0, 3]
    odd_idx = [1, 2]
    return u_fock, u_fock[np.ix_(even_idx, even_idx)], u_fock[np.ix_(odd_idx, odd_idx)]


class KitaevToricCode:
    """
    Kitaev's Abelian `Z_2` Toric Code `H = -J_e sum_v A_v - J_m sum_p B_p` on an `Lx x Ly` square torus
    (`P = 2 * Lx * Ly` link spins), represented exactly in the Pauli stabilizer formalism.
    """

    def __init__(self, lx: int = 6, ly: int = 6):
        if lx < 2 or ly < 2:
            raise ValueError("Toric code torus dimensions (lx, ly) must each be >= 2")
        self.lx = int(lx)
        self.ly = int(ly)
        self.P = 2 * self.lx * self.ly

    def h_link(self, x: int, y: int) -> int:
        """Index of the horizontal link outgoing right from vertex `(x, y)`."""
        return 2 * (((x % self.lx) * self.ly) + (y % self.ly))

    def v_link(self, x: int, y: int) -> int:
        """Index of the vertical link outgoing up from vertex `(x, y)`."""
        return 2 * (((x % self.lx) * self.ly) + (y % self.ly)) + 1

    def star_links(self, x: int, y: int) -> List[int]:
        return [self.h_link(x, y), self.h_link(x - 1, y), self.v_link(x, y), self.v_link(x, y - 1)]

    def plaquette_links(self, x: int, y: int) -> List[int]:
        return [self.h_link(x, y), self.v_link(x + 1, y), self.h_link(x, y + 1), self.v_link(x, y)]

    def ground_state_tableau(
        self, *, logical_basis: str = "Z", sector: Tuple[int, int] = (0, 0)
    ) -> np.ndarray:
        """
        Constructs the canonical RREF stabilizer tableau of one of the 4 topological torus ground states:
          - `logical_basis="Z"`: simultaneous eigenstate of non-contractible direct Z-loops `(W_x^Z, W_y^Z)`
          - `logical_basis="X"`: simultaneous eigenstate of non-contractible dual X-loops `(W_x^X, W_y^X)`
        with eigenvalues `((-1)**sector[0], (-1)**sector[1])`.
        """
        if logical_basis not in ("Z", "X"):
            raise ValueError("logical_basis must be 'Z' or 'X'")
        sx, sy = int(sector[0]) & 1, int(sector[1]) & 1
        P = self.P
        G = np.zeros((P, 2 * P), dtype=np.uint8)
        s = np.zeros(P, dtype=np.uint8)
        row = 0

        for x in range(self.lx):
            for y in range(self.ly):
                if x == self.lx - 1 and y == self.ly - 1:
                    continue
                for q in self.star_links(x, y):
                    G[row, q] = 1
                row += 1

        for x in range(self.lx):
            for y in range(self.ly):
                if x == self.lx - 1 and y == self.ly - 1:
                    continue
                for q in self.plaquette_links(x, y):
                    G[row, P + q] = 1
                row += 1

        if logical_basis == "Z":
            for x in range(self.lx):
                G[row, P + self.h_link(x, 0)] = 1
            s[row] = sx
            row += 1
            for y in range(self.ly):
                G[row, P + self.v_link(0, y)] = 1
            s[row] = sy
        else:
            for x in range(self.lx):
                G[row, self.v_link(x, 0)] = 1
            s[row] = sx
            row += 1
            for y in range(self.ly):
                G[row, self.h_link(0, y)] = 1
            s[row] = sy

        G_c, s_c = canonicalize_stabilizer_rref(G, s, P)
        return np.hstack([G_c, s_c[:, None]])

    def pauli_expectation(self, tableau: np.ndarray, x_ops: np.ndarray, z_ops: np.ndarray) -> int:
        """
        Computes the exact expectation value `(+1, -1, or 0)` of a Hermitian Pauli string `(x_ops, z_ops)`
        with zero overall `i` phase (`x_ops . z_ops == 0 mod 2`, e.g., pure-X or pure-Z loop/star/plaquette).
        """
        P = self.P
        xe = np.asarray(x_ops, dtype=np.uint8)
        ze = np.asarray(z_ops, dtype=np.uint8)
        if int(np.sum(xe & ze) & 1) != 0:
            raise ValueError("pauli_expectation requires a Hermitian Pauli string with even Y weight")
        G_c, s_c = SymplecticCliffordSimulator.validate_tableau(tableau, P)
        anti = ((G_c[:, :P] @ ze) ^ (G_c[:, P:] @ xe)) & 1
        if np.any(anti != 0):
            return 0
        # Decompose `(xe | ze)` in canonical RREF rows via unique pivot columns.
        rem_x = xe.copy()
        rem_z = ze.copy()
        acc_x = np.zeros(P, dtype=np.uint8)
        acc_z = np.zeros(P, dtype=np.uint8)
        acc_s = 0
        for r in range(P):
            row_vec = G_c[r]
            piv = int(np.argmax(row_vec))
            bit = rem_x[piv] if piv < P else rem_z[piv - P]
            if bit:
                gs = int(np.sum(_pauli_g_phase_rows(acc_x, acc_z, row_vec[:P], row_vec[P:])))
                acc_s ^= int(s_c[r]) ^ int((gs & 3) == 2)
                acc_x ^= row_vec[:P]
                acc_z ^= row_vec[P:]
                rem_x ^= row_vec[:P]
                rem_z ^= row_vec[P:]
        return -1 if acc_s else 1

    def apply_e_string(self, tableau: np.ndarray, direct_links: Sequence[int]) -> np.ndarray:
        """Applies `prod_{l in direct_links} sigma_l^z`, creating/moving `e`-charges at path endpoints."""
        x_ops = np.zeros(self.P, dtype=np.uint8)
        z_ops = np.zeros(self.P, dtype=np.uint8)
        for q in direct_links:
            z_ops[int(q)] ^= 1
        return SymplecticCliffordSimulator.apply_pauli_operator(tableau, x_ops, z_ops)

    def apply_m_string(self, tableau: np.ndarray, dual_crossed_links: Sequence[int]) -> np.ndarray:
        """Applies `prod_{l in dual_crossed_links} sigma_l^x`, creating/moving `m`-vortices on the dual lattice."""
        x_ops = np.zeros(self.P, dtype=np.uint8)
        z_ops = np.zeros(self.P, dtype=np.uint8)
        for q in dual_crossed_links:
            x_ops[int(q)] ^= 1
        return SymplecticCliffordSimulator.apply_pauli_operator(tableau, x_ops, z_ops)

    def syndromes(self, tableau: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns `(star_A_eigenvalues, plaquette_B_eigenvalues)` as `(lx, ly)` arrays in `{+1, -1}`."""
        stars = np.zeros((self.lx, self.ly), dtype=np.int8)
        plaqs = np.zeros((self.lx, self.ly), dtype=np.int8)
        zeros = np.zeros(self.P, dtype=np.uint8)
        for x in range(self.lx):
            for y in range(self.ly):
                xs = np.zeros(self.P, dtype=np.uint8)
                xs[self.star_links(x, y)] = 1
                stars[x, y] = self.pauli_expectation(tableau, xs, zeros)
                zp = np.zeros(self.P, dtype=np.uint8)
                zp[self.plaquette_links(x, y)] = 1
                plaqs[x, y] = self.pauli_expectation(tableau, zeros, zp)
        return stars, plaqs

    def sample_closed_loop_config(
        self,
        tableau: np.ndarray,
        *,
        perm: Sequence[int] | np.ndarray | None = None,
        c_mask: Sequence[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Samples a Z-basis closed-loop configuration from Kitaev's loop condensate via `affine_flag_born_pin`."""
        return affine_flag_born_pin(tableau, perm=perm, c_mask=c_mask)

    def sample_closed_loop_config_graph(
        self,
        *,
        logical_basis: str = "Z",
        sector: Tuple[int, int] = (0, 0),
        perm: Sequence[int] | np.ndarray | None = None,
        c_mask: Sequence[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Exact `O(P alpha(P))` graphic-matroid / homology-pseudoforest Born pinning on the 2D Toric Code,
        scaling seamlessly to `P >= 10,000` link spins without constructing a `P x (2P+1)` dense tableau.
        Produces the exact bit-for-bit identical output to `affine_flag_born_pin(ground_state_tableau(...))`
        for every site priority `perm`, mask `c_mask`, logical basis `{'Z', 'X'}`, and homology `sector`.
        """
        if logical_basis not in ("Z", "X"):
            raise ValueError("logical_basis must be 'Z' or 'X'")
        P = self.P
        v_cnt = self.lx * self.ly
        perm_arr = np.arange(P, dtype=np.int64) if perm is None else np.asarray(perm, dtype=np.int64)
        c_arr = np.zeros(P, dtype=np.uint8) if c_mask is None else np.asarray(c_mask, dtype=np.uint8)
        if perm_arr.shape != (P,) or c_arr.shape != (P,):
            raise ValueError(f"perm and c_mask must have shape ({P},)")

        cells = np.arange(v_cnt, dtype=np.int64)
        xs = cells // self.ly
        ys = cells % self.ly
        u_dual = np.empty(P, dtype=np.int64)
        v_dual = np.empty(P, dtype=np.int64)
        omega = np.zeros(P, dtype=np.uint8)

        u_dual[0::2] = cells
        v_dual[0::2] = xs * self.ly + ((ys - 1) % self.ly)
        omega[0::2] = np.where(ys == 0, 1, 0).astype(np.uint8)
        u_dual[1::2] = cells
        v_dual[1::2] = ((xs - 1) % self.lx) * self.ly + ys
        omega[1::2] = np.where(xs == 0, 2, 0).astype(np.uint8)

        parent = np.arange(v_cnt, dtype=np.int64)
        pot = np.zeros(v_cnt, dtype=np.uint8)

        def find_uf(x: int) -> Tuple[int, int]:
            path: List[int] = []
            cur = x
            while parent[cur] != cur:
                path.append(cur)
                cur = int(parent[cur])
            root = cur
            acc = 0
            for node in reversed(path):
                acc ^= int(pot[node])
                pot[node] = acc
                parent[node] = root
            return root, acc

        use_z = logical_basis == "Z"
        hom_pivots: List[Tuple[int, int]] = []
        hom_basis: List[int] = []
        tree_edges: List[Tuple[int, int, int]] = []
        x_out = np.zeros(P, dtype=np.uint8)
        x_out[perm_arr] = c_arr

        for i in range(P - 1, -1, -1):
            e = int(perm_arr[i])
            u = int(u_dual[e])
            v = int(v_dual[e])
            ru, pu = find_uf(u)
            rv, pv = find_uf(v)
            w_e = int(omega[e])
            if ru != rv:
                parent[ru] = rv
                pot[ru] = np.uint8(pu ^ pv ^ w_e)
                tree_edges.append((u, v, e))
            elif use_z and len(hom_pivots) < 2:
                cyc_w = pu ^ pv ^ w_e
                res = cyc_w
                for b in hom_basis:
                    if (res ^ b) < res:
                        res ^= b
                if res != 0:
                    hom_pivots.append((e, cyc_w))
                    hom_basis.append(res)
                    hom_basis.sort(reverse=True)

        tree_adj: List[List[Tuple[int, int]]] = [[] for _ in range(v_cnt)]
        for u, v, e in tree_edges:
            tree_adj[u].append((v, e))
            tree_adj[v].append((u, e))

        order_bfs = [0]
        p_node = np.full(v_cnt, -1, dtype=np.int64)
        p_edge = np.full(v_cnt, -1, dtype=np.int64)
        p_node[0] = 0
        head = 0
        while head < len(order_bfs):
            cur = order_bfs[head]
            head += 1
            for nb, e in tree_adj[cur]:
                if p_node[nb] == -1:
                    p_node[nb] = cur
                    p_edge[nb] = e
                    order_bfs.append(nb)

        def solve_tree(x_vec: np.ndarray) -> None:
            for _, _, e_t in tree_edges:
                x_vec[e_t] = 0
            deg_par = np.zeros(v_cnt, dtype=np.uint8)
            nz_e = np.flatnonzero(x_vec)
            np.bitwise_xor.at(deg_par, u_dual[nz_e], 1)
            np.bitwise_xor.at(deg_par, v_dual[nz_e], 1)
            for idx_n in range(v_cnt - 1, 0, -1):
                nd = order_bfs[idx_n]
                if deg_par[nd]:
                    pe = int(p_edge[nd])
                    x_vec[pe] = 1
                    deg_par[p_node[nd]] ^= 1

        if use_z:
            for e_h, _ in hom_pivots:
                x_out[e_h] = 0
        solve_tree(x_out)

        if use_z:
            nz_cur = np.flatnonzero(x_out)
            cur_w = int(np.bitwise_xor.reduce(omega[nz_cur])) if len(nz_cur) > 0 else 0
            target_w = (int(sector[0]) & 1) | ((int(sector[1]) & 1) << 1)
            need = cur_w ^ target_w
            if need != 0:
                (e1, h1), (e2, h2) = hom_pivots[0], hom_pivots[1]
                for a1 in (0, 1):
                    for a2 in (0, 1):
                        if ((a1 * h1) ^ (a2 * h2)) == need:
                            x_out[e1] = a1
                            x_out[e2] = a2
                            break
                solve_tree(x_out)
        return x_out

    def verify_closed_loop_config(self, bits: np.ndarray) -> Tuple[bool, Tuple[int, int]]:
        """
        Checks that a Z-basis bitstring `bits` has zero `Z_2` flux on all `Lx * Ly` plaquettes
        (`sum_{l in p} bits[l] == 0 mod 2`, i.e., forms closed dual loops) and returns `(is_closed, (w_x, w_y))`.
        """
        b = np.asarray(bits, dtype=np.uint8)
        for x in range(self.lx):
            for y in range(self.ly):
                if int(np.sum(b[self.plaquette_links(x, y)]) & 1) != 0:
                    return False, (0, 0)
        wx = int(np.sum([b[self.h_link(x, 0)] for x in range(self.lx)]) & 1)
        wy = int(np.sum([b[self.v_link(0, y)] for y in range(self.ly)]) & 1)
        return True, (wx, wy)

    @staticmethod
    def entanglement_entropy_bits(tableau: np.ndarray, region: Sequence[int]) -> int:
        """
        Exact bipartite von Neumann entanglement entropy `S_2(R)` (in base-2 bits) of a stabilizer state:
        `S_2(R) = rank_{F_2}(G_{complement(R)}) + |R| - P`.
        """
        P = tableau.shape[0]
        G_c, _ = SymplecticCliffordSimulator.validate_tableau(tableau, P)
        reg_set = {int(q) for q in region}
        comp = [q for q in range(P) if q not in reg_set]
        if len(comp) == 0 or len(reg_set) == 0:
            return 0
        cols = comp + [P + q for q in comp]
        return _gf2_rank(G_c[:, cols]) + len(reg_set) - P

    def kitaev_preskill_topological_entropy(self, tableau: np.ndarray, *, margin: float = 1.0) -> int:
        """
        Computes the exact Kitaev-Preskill disk tripartition topological entanglement entropy
        `S_topo = S(A) + S(B) + S(C) - S(AB) - S(BC) - S(CA) + S(ABC)` in bits (`-1` for `Z_2` topological order).
        Requires `lx >= 6` and `ly >= 6`; `margin` deforms the contractible disk `ABC` to verify
        area-law cancellation and boundary-shape invariance.
        """
        if self.lx < 6 or self.ly < 6:
            raise ValueError("Kitaev-Preskill contractible disk tripartition requires lx >= 6 and ly >= 6")
        reg_a: List[int] = []
        reg_b: List[int] = []
        reg_c: List[int] = []
        x_lo, x_hi = float(margin), float(self.lx) - float(margin) - 0.5
        y_lo, y_hi = float(margin), float(self.ly) - float(margin) - 0.5
        if x_hi - x_lo < 2.5 or y_hi - y_lo < 2.5:
            raise ValueError("margin is too large for contractible disk tripartition on this torus")
        x_mid = 0.5 * (x_lo + x_hi) + 0.05
        y_mid = 0.5 * (y_lo + y_hi) + 0.05
        for x in range(self.lx):
            for y in range(self.ly):
                for q, mx, my in [
                    (self.h_link(x, y), x + 0.5, float(y)),
                    (self.v_link(x, y), float(x), y + 0.5),
                ]:
                    if x_lo <= mx <= x_hi and y_lo <= my <= y_hi:
                        if my < y_mid:
                            reg_a.append(q)
                        elif mx < x_mid:
                            reg_b.append(q)
                        else:
                            reg_c.append(q)
        s = self.entanglement_entropy_bits
        return (
            s(tableau, reg_a)
            + s(tableau, reg_b)
            + s(tableau, reg_c)
            - s(tableau, reg_a + reg_b)
            - s(tableau, reg_b + reg_c)
            - s(tableau, reg_c + reg_a)
            + s(tableau, reg_a + reg_b + reg_c)
        )


class KitaevHoneycombModel:
    """
    Kitaev's spin-1/2 honeycomb compass model (`Ann. Phys. 321, 2 (2006)`) on an `L1 x L2` torus
    (`P = 2 * L1 * L2` spins):
      `H = -sum_{alpha in {x,y,z}} J_alpha sum_{<ij>_alpha} sigma_i^alpha sigma_j^alpha`
      `    - kappa sum_{<<ijk>>} sigma_i^alpha sigma_j^gamma sigma_k^beta`
    together with zero-field (`B = 0`, `kappa = 0`) 3-step Floquet 2-spin exchange evolution
    `U_F = U_z(tau) U_y(tau) U_x(tau)`.

    Supports both Abelian (`nu = 0`, gapped `A`-phase) and Non-Abelian Ising (`nu = +-1`, `B + kappa`
    or chiral Floquet) phases, pi-flux vison Majorana zero modes, microscopic Kato adiabatic 4-vortex
    braiding, and exact `2^P` spin-space cross-checks at small `P`.
    """

    def __init__(
        self,
        l1: int = 12,
        l2: int = 12,
        *,
        jx: float = 1.0,
        jy: float = 1.0,
        jz: float = 1.0,
        kappa: float = 0.0,
    ):
        if l1 < 2 or l2 < 2:
            raise ValueError("Honeycomb torus dimensions (l1, l2) must each be >= 2")
        self.l1 = int(l1)
        self.l2 = int(l2)
        self.P = 2 * self.l1 * self.l2
        self.jx = float(jx)
        self.jy = float(jy)
        self.jz = float(jz)
        self.kappa = float(kappa)

        self.bonds: List[Tuple[int, int, str, float]] = []
        self.bonds_by_type: Dict[str, List[Tuple[int, int, int]]] = {"x": [], "y": [], "z": []}
        self._bond_map: Dict[Tuple[int, int], int] = {}
        adj: Dict[int, Dict[str, int]] = {q: {} for q in range(self.P)}

        for r1 in range(self.l1):
            for r2 in range(self.l2):
                a = self.site_index(r1, r2, 0)
                for ch, b, j_val in [
                    ("x", self.site_index(r1 + 1, r2, 1), self.jx),
                    ("y", self.site_index(r1, r2 + 1, 1), self.jy),
                    ("z", self.site_index(r1, r2, 1), self.jz),
                ]:
                    b_idx = len(self.bonds)
                    self.bonds.append((a, b, ch, j_val))
                    self.bonds_by_type[ch].append((a, b, b_idx))
                    self._bond_map[(a, b)] = b_idx
                    adj[a][ch] = b
                    adj[b][ch] = a

        self._b_a = np.array([a for a, _, _, _ in self.bonds], dtype=np.int64)
        self._b_b = np.array([b for _, b, _, _ in self.bonds], dtype=np.int64)
        self._b_j = np.array([jv for _, _, _, jv in self.bonds], dtype=np.float64)

        nnn_i, nnn_k, nnn_e1, nnn_e2 = [], [], [], []
        for j in range(self.P):
            for al, be in [("x", "y"), ("y", "z"), ("z", "x")]:
                i, k = adj[j][al], adj[j][be]
                e1 = self._bond_map[(j, i)] if (j, i) in self._bond_map else self._bond_map[(i, j)]
                e2 = self._bond_map[(j, k)] if (j, k) in self._bond_map else self._bond_map[(k, j)]
                nnn_i.append(i)
                nnn_k.append(k)
                nnn_e1.append(e1)
                nnn_e2.append(e2)
        self._nnn_i = np.array(nnn_i, dtype=np.int64)
        self._nnn_k = np.array(nnn_k, dtype=np.int64)
        self._nnn_e1 = np.array(nnn_e1, dtype=np.int64)
        self._nnn_e2 = np.array(nnn_e2, dtype=np.int64)
        self._adj = adj

    def site_index(self, r1: int, r2: int, sublattice: int) -> int:
        """Returns spin index (`sublattice=0` for A, `1` for B) in unit cell `(r1 mod l1, r2 mod l2)`."""
        return 2 * (((r1 % self.l1) * self.l2) + (r2 % self.l2)) + int(sublattice)

    def uniform_flux_bonds(self, twist: Tuple[int, int] = (1, 1)) -> np.ndarray:
        """Returns `Z_2` link variables `u_e in {+1, -1}` for the vortex-free `W_p = +1` sector."""
        wx, wy = float(twist[0]), float(twist[1])
        u = np.ones(len(self.bonds), dtype=np.float64)
        for idx, (a, _, ch, _) in enumerate(self.bonds):
            r1_a = (a // 2) // self.l2
            r2_a = (a // 2) % self.l2
            if ch == "x" and r1_a == self.l1 - 1:
                u[idx] *= wx
            if ch == "y" and r2_a == self.l2 - 1:
                u[idx] *= wy
        return u

    def _dual_edge_bond_index(self, p_a: Tuple[int, int], p_b: Tuple[int, int]) -> int:
        r1, r2 = p_a[0] % self.l1, p_a[1] % self.l2
        q1, q2 = p_b[0] % self.l1, p_b[1] % self.l2
        if (q1 - r1) % self.l1 == 0 and (q2 - r2) % self.l2 == (self.l2 - 1):
            return self._bond_map[(self.site_index(r1, r2, 0), self.site_index(r1 + 1, r2, 1))]
        if (q1 - r1) % self.l1 == 0 and (q2 - r2) % self.l2 == 1:
            return self._bond_map[(self.site_index(q1, q2, 0), self.site_index(q1 + 1, q2, 1))]
        if (q1 - r1) % self.l1 == (self.l1 - 1) and (q2 - r2) % self.l2 == 0:
            return self._bond_map[(self.site_index(r1, r2, 0), self.site_index(r1, r2 + 1, 1))]
        if (q1 - r1) % self.l1 == 1 and (q2 - r2) % self.l2 == 0:
            return self._bond_map[(self.site_index(q1, q2, 0), self.site_index(q1, q2 + 1, 1))]
        raise ValueError(f"Plaquettes {p_a} and {p_b} do not share an x- or y-bond")

    def _shortest_dual_path(self, p_start: Tuple[int, int], p_end: Tuple[int, int]) -> List[Tuple[int, int]]:
        r1, r2 = p_start[0] % self.l1, p_start[1] % self.l2
        q1, q2 = p_end[0] % self.l1, p_end[1] % self.l2
        path = [(r1, r2)]
        while r1 != q1:
            step = 1 if (q1 - r1) % self.l1 < (r1 - q1) % self.l1 else -1
            r1 = (r1 + step) % self.l1
            path.append((r1, r2))
        while r2 != q2:
            step = 1 if (q2 - r2) % self.l2 < (r2 - q2) % self.l2 else -1
            r2 = (r2 + step) % self.l2
            path.append((r1, r2))
        return path

    def insert_vortex_pair(
        self, u_vec: np.ndarray, p_start: Tuple[int, int], p_end: Tuple[int, int]
    ) -> np.ndarray:
        """Flips `Z_2` link signs along a dual lattice path, inserting pi-flux visons at `(p_start, p_end)`."""
        out = np.asarray(u_vec, dtype=np.float64).copy()
        path = self._shortest_dual_path(p_start, p_end)
        for m in range(len(path) - 1):
            out[self._dual_edge_bond_index(path[m], path[m + 1])] *= -1.0
        return out

    def plaquette_fluxes(self, u_vec: np.ndarray) -> np.ndarray:
        """Returns the `(l1, l2)` array of `Z_2` hexagonal plaquette fluxes `W_p in {+1, -1}`."""
        u = np.asarray(u_vec, dtype=np.float64)
        w = np.ones((self.l1, self.l2), dtype=np.float64)
        for r1 in range(self.l1):
            for r2 in range(self.l2):
                edges = [
                    (self.site_index(r1, r2, 0), self.site_index(r1 + 1, r2, 1)),
                    (self.site_index(r1 + 1, r2, 0), self.site_index(r1 + 1, r2, 1)),
                    (self.site_index(r1 + 1, r2, 0), self.site_index(r1 + 1, r2 + 1, 1)),
                    (self.site_index(r1, r2 + 1, 0), self.site_index(r1 + 1, r2 + 1, 1)),
                    (self.site_index(r1, r2 + 1, 0), self.site_index(r1, r2 + 1, 1)),
                    (self.site_index(r1, r2, 0), self.site_index(r1, r2 + 1, 1)),
                ]
                prod_val = 1.0
                for e in edges:
                    prod_val *= u[self._bond_map[e]]
                w[r1, r2] = prod_val
        return w

    def majorana_matrix(self, u_vec: np.ndarray, *, kappa: float | None = None) -> np.ndarray:
        """Constructs the `P x P` real skew-symmetric Majorana coupling matrix `K(u)` (`H = sum_{m<n} K_{mn} i c_m c_n`)."""
        u = np.asarray(u_vec, dtype=np.float64)
        kap = self.kappa if kappa is None else float(kappa)
        K = np.zeros((self.P, self.P), dtype=np.float64)
        ju = self._b_j * u
        K[self._b_a, self._b_b] += ju
        K[self._b_b, self._b_a] -= ju
        if kap != 0.0:
            w = kap * u[self._nnn_e1] * u[self._nnn_e2]
            np.add.at(K, (self._nnn_i, self._nnn_k), w)
            np.add.at(K, (self._nnn_k, self._nnn_i), -w)
        return K

    def majorana_spectrum(self, u_vec: np.ndarray, *, kappa: float | None = None) -> np.ndarray:
        """Returns sorted eigenvalues of `i K(u)` (`P` particle-hole-symmetric Majorana levels `+-eps_q`)."""
        return np.linalg.eigvalsh(1j * self.majorana_matrix(u_vec, kappa=kappa))

    def chern_number(
        self,
        *,
        nk: int = 31,
        floquet_tau: float | None = None,
        floquet_order: str = "xyz",
    ) -> int:
        """
        Computes the Fukui-Hatsugai-Suzuki gauge-invariant Majorana spectral Chern number `nu in Z`:
          - Abelian `A`-phase (`|J_z| > |J_x| + |J_y|`)         : `nu = 0`
          - Non-Abelian Ising phase (`B + kappa` or chiral `U_F`): `nu = +-1`
        If `floquet_tau` is given, evaluates the effective Floquet Bloch band of pure 2-spin exchange
        (`kappa = 0`, `B = 0`) driven in bond order `floquet_order` (e.g. `"xyz"` vs `"zyx"`).
        """
        if nk < 7:
            raise ValueError("nk must be >= 7")
        if floquet_tau is None and self.kappa == 0.0:
            return 0  # time-reversal symmetric (gapless or toric-code phase); the flux of a Dirac point is rounding noise
        n_k = int(nk)
        nu_prev: int | None = None
        while True:
            flux, _ = self._bloch_berry_flux(n_k, floquet_tau=floquet_tau, floquet_order=floquet_order)
            nu = int(np.rint(float(np.sum(flux))))
            if nu_prev == nu and float(np.max(np.abs(flux))) < 0.25:
                return nu
            if n_k > 1000:
                warnings.warn("Chern number not converged on the finest mesh: the Majorana gap is too small.", stacklevel=2)
                return nu
            nu_prev, n_k = nu, 2 * n_k

    def _bloch_berry_flux(
        self, nk: int, *, floquet_tau: float | None = None, floquet_order: str = "xyz"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Berry flux / 2 pi of the lower band through every plaquette of an `nk x nk` mesh and its mean band energy. The Bloch
        matrix is the lattice transform of `i K(u)` (`majorana_matrix`), so `nu` has the sign of `kappa` (Kitaev 2006), and
        for a drive the one of the effective Hamiltonian `i log(U) / (2 tau)`.
        """
        k = 2.0 * math.pi * np.arange(nk) / nk
        k1, k2 = np.meshgrid(k, k, indexing="ij")
        e1, e2 = np.exp(1j * k1), np.exp(1j * k2)
        h = np.zeros((nk, nk, 2, 2), dtype=np.complex128)
        if floquet_tau is None:
            f = self.jz + self.jx * e1 + self.jy * e2
            d = -2.0 * self.kappa * (np.sin(k1 - k2) + np.sin(k2) - np.sin(k1))
            h[..., 0, 0], h[..., 0, 1], h[..., 1, 0], h[..., 1, 1] = d, 1j * f, -1j * np.conj(f), -d
        else:
            j_lookup = {"x": self.jx, "y": self.jy, "z": self.jz}
            u_k = np.broadcast_to(np.eye(2, dtype=np.complex128), h.shape)
            for ch in floquet_order:
                ph = {"z": np.ones_like(e1), "x": e1, "y": e2}[ch]
                c, s = math.cos(2.0 * floquet_tau * j_lookup[ch]), math.sin(2.0 * floquet_tau * j_lookup[ch])
                step = np.zeros_like(h)
                step[..., 0, 0], step[..., 0, 1], step[..., 1, 0], step[..., 1, 1] = c, -s * ph, s * np.conj(ph), c
                u_k = step @ u_k
            h = 0.5j * (u_k - np.conj(np.swapaxes(u_k, -1, -2)))
        ev, vs = np.linalg.eigh(h)
        v = vs[..., 0]
        v_i, v_j = np.roll(v, -1, axis=0), np.roll(v, -1, axis=1)
        v_ij = np.roll(v_i, -1, axis=1)
        # Curvature for the true atom positions: B sits at -(a1 + a2) / 3 from the A site of its cell. Without this phase the
        # thermal average depends on the choice of the cell (kappa_xy would change when the crystal is rotated by 120 degrees).
        step = np.array([1.0, np.exp(2j * math.pi / (3.0 * nk))])
        v_i, v_j, v_ij = v_i * step, v_j * step, v_ij * step * step
        dot = lambda a, b: np.sum(np.conj(a) * b, axis=-1)
        flux = np.angle(dot(v, v_i) * dot(v_i, v_ij) * dot(v_ij, v_j) * dot(v_j, v)) / (2.0 * math.pi)
        e = ev[..., 1]
        e_i = np.roll(e, -1, axis=0)
        return flux, 0.25 * (e + e_i + np.roll(e, -1, axis=1) + np.roll(e_i, -1, axis=1))

    def floquet_majorana_propagator(
        self,
        u_vec: np.ndarray,
        tau: float,
        *,
        order: str = "xyz",
        palindromic: bool = False,
    ) -> np.ndarray:
        """
        Constructs the exact `SO(P)` Majorana propagator for zero-field 2-spin Kitaev bond driving
        `exp(i tau J_alpha sum_{<ab>_alpha} sigma_a^alpha sigma_b^alpha)` (`B = 0`, `kappa = 0`).
        """
        u = np.asarray(u_vec, dtype=np.float64)
        j_lookup = {"x": self.jx, "y": self.jy, "z": self.jz}

        def step_rot(ch: str, dt: float) -> np.ndarray:
            R = np.eye(self.P, dtype=np.float64)
            theta = 2.0 * dt * j_lookup[ch]
            c, s = math.cos(theta), math.sin(theta)
            for a, b, b_idx in self.bonds_by_type[ch]:
                ub = u[b_idx]
                R[a, a] = c
                R[b, b] = c
                R[a, b] = -ub * s
                R[b, a] = ub * s
            return R

        if not palindromic:
            R_tot = np.eye(self.P, dtype=np.float64)
            for ch in order:
                R_tot = step_rot(ch, tau) @ R_tot
            return R_tot
        if len(order) != 3:
            raise ValueError("palindromic=True requires a 3-bond order such as 'xyz'")
        r0 = step_rot(order[0], 0.5 * tau)
        r1 = step_rot(order[1], 0.5 * tau)
        r2 = step_rot(order[2], tau)
        return r0 @ r1 @ r2 @ r1 @ r0

    def floquet_winding_numbers(
        self,
        tau: float,
        *,
        order: str = "xyz",
        nk: int = 22,
        nt_seg: int = 10,
    ) -> Tuple[int, int]:
        """
        Computes the Rudner-Lindner-Berg-Levin (`Phys. Rev. X 3, 031005 (2013)`) 3-torus
        micromotion winding numbers `(W_0, W_pi) in Z x Z` for the `0`- and `pi`-quasienergy gaps
        of the zero-field 2-spin Floquet Honeycomb drive (`W_pi - W_0 == chern_number`).
        Distinguishes conventional chiral Floquet phases (`W_0 = +-1, W_pi = 0`) from anomalous
        chiral Floquet phases (`W_0 = W_pi = +-1`, where band Chern number `nu_F = 0` vanishes
        yet both `0` and `pi` gaps host topological edge and vortex Majorana modes).
        """
        if nk < 8 or nt_seg < 4:
            raise ValueError("Require nk >= 8 and nt_seg >= 4 for 3-torus winding integration")
        ks = np.linspace(0.0, 2.0 * math.pi, nk, endpoint=False)
        j_map = {"x": self.jx, "y": self.jy, "z": self.jz}
        n_steps_forward = len(order) * nt_seg

        def eval_winding(gap_phase: float) -> int:
            u_grid = np.zeros((nk, nk, n_steps_forward + nt_seg, 2, 2), dtype=np.complex128)
            for i, k1 in enumerate(ks):
                e1 = np.exp(1j * k1)
                for j, k2 in enumerate(ks):
                    e2 = np.exp(1j * k2)
                    cur = np.eye(2, dtype=np.complex128)
                    t_idx = 0
                    for ch in order:
                        ph = 1.0 if ch == "z" else (e1 if ch == "x" else e2)
                        for m in range(nt_seg):
                            th = 2.0 * (m / nt_seg) * tau * j_map[ch]
                            c, s = math.cos(th), math.sin(th)
                            step = np.array([[c, -s * ph], [s * np.conj(ph), c]], dtype=np.complex128)
                            u_grid[i, j, t_idx] = step @ cur
                            t_idx += 1
                        th_full = 2.0 * tau * j_map[ch]
                        cf, sf = math.cos(th_full), math.sin(th_full)
                        cur = np.array([[cf, -sf * ph], [sf * np.conj(ph), cf]], dtype=np.complex128) @ cur

                    h_skew = 0.5j * (cur - cur.conj().T)
                    _, v_h = np.linalg.eigh(h_skew)
                    lams = np.array([np.vdot(v_h[:, 0], cur @ v_h[:, 0]), np.vdot(v_h[:, 1], cur @ v_h[:, 1])])
                    raw_eps = -np.angle(lams)
                    phis = gap_phase + np.mod(raw_eps - gap_phase, 2.0 * math.pi)
                    for m in range(nt_seg):
                        s_frac = 1.0 - (m / nt_seg)
                        u_grid[i, j, t_idx] = (v_h * np.exp(-1j * s_frac * phis)) @ v_h.conj().T
                        t_idx += 1

            u_dag = u_grid.conj().transpose(0, 1, 2, 4, 3)
            a1 = 0.5 * np.einsum("ijkab,ijkbc->ijkac", u_dag, np.roll(u_grid, -1, axis=0) - np.roll(u_grid, 1, axis=0))
            a2 = 0.5 * np.einsum("ijkab,ijkbc->ijkac", u_dag, np.roll(u_grid, -1, axis=1) - np.roll(u_grid, 1, axis=1))
            a3 = 0.5 * np.einsum("ijkab,ijkbc->ijkac", u_dag, np.roll(u_grid, -1, axis=2) - np.roll(u_grid, 1, axis=2))
            comm23 = np.einsum("ijkab,ijkbc->ijkac", a2, a3) - np.einsum("ijkab,ijkbc->ijkac", a3, a2)
            tr_sum = np.sum(np.einsum("ijkab,ijkba->ijk", a1, comm23))
            return int(np.rint(float(np.real(3.0 * tr_sum / (24.0 * math.pi**2)))))

        return eval_winding(0.0), eval_winding(math.pi)

    def braid_four_vortices_kato(
        self,
        *,
        kappa: float = 0.25,
        n_interp: int = 8,
        detour_offset: Tuple[int, int] | None = None,
        return_min_gap: bool = False,
    ):
        """
        Performs microscopic real-space Kato adiabatic parallel transport of 4 pi-flux vortices
        on the honeycomb torus (`l1, l2 >= 12`) directly from the `P x P` Majorana Hamiltonian `K(u)`
        by continuously interpolating bond variables `u_e(theta) = cos(theta)` along lattice exchange
        paths and accumulating instantaneous 4-zero-mode projectors `P_4(theta)` via polar parallel
        transport `V <- P_4 polar(P_4^T V)` (no hardcoded Ivanov matrices are used).

        Returns `(zero_mode_energies, O_12, O_23)` (or `(..., min_adiabatic_gap)` if `return_min_gap=True`),
        with global Z_2 site-gauge sign canonically fixed by stationary spectator-vortex trace (`Tr(O) > 0`).
        """
        if self.l1 < 12 or self.l2 < 12:
            raise ValueError("Well-separated 4-vortex microscopic braiding requires l1 >= 12 and l2 >= 12")
        s1, s2 = (self.l1 - 2) // 2, (self.l2 - 2) // 2
        v1, v2, v3, v4 = (2, 2), (2, 2 + s2), (2 + s1, 2 + s2), (2 + s1, 2)
        u0 = self.uniform_flux_bonds()
        u0 = self.insert_vortex_pair(u0, v1, v2)
        u0 = self.insert_vortex_pair(u0, v3, v4)

        mid = self.P // 2
        ev0, ec0 = np.linalg.eigh(1j * self.majorana_matrix(u0, kappa=kappa))
        zm_evals = ev0[mid - 2 : mid + 2]
        min_gap = float(ev0[mid + 2] - ev0[mid + 1])
        uc0 = ec0[:, mid - 2 : mid + 2]
        v_init, _, _ = np.linalg.svd(np.column_stack([np.real(uc0), np.imag(uc0)]), full_matrices=False)
        v_init = v_init[:, :4]

        def hop(u_cur: np.ndarray, v_cur: np.ndarray, pa: Tuple[int, int], pb: Tuple[int, int]):
            nonlocal min_gap
            e_idx = self._dual_edge_bond_index(pa, pb)
            u_orig = u_cur[e_idx]
            u_w = u_cur.copy()
            v_w = v_cur.copy()
            for s in range(1, n_interp + 1):
                u_w[e_idx] = u_orig * math.cos(math.pi * s / n_interp)
                ev, ec = np.linalg.eigh(1j * self.majorana_matrix(u_w, kappa=kappa))
                min_gap = min(min_gap, float(ev[mid + 2] - ev[mid + 1]))
                uc = ec[:, mid - 2 : mid + 2]
                p4, _, _ = np.linalg.svd(np.column_stack([np.real(uc), np.imag(uc)]), full_matrices=False)
                p4 = p4[:, :4]
                au, _, avt = np.linalg.svd(p4.T @ v_w)
                v_w = p4 @ (au @ avt)
            u_w[e_idx] = -u_orig
            return u_w, v_w

        def site_gauge(u_ref: np.ndarray, u_end: np.ndarray) -> np.ndarray:
            tau = np.zeros(self.P, dtype=np.float64)
            tau[0] = 1.0
            stack = [0]
            nbrs: Dict[int, List[Tuple[int, float]]] = {q: [] for q in range(self.P)}
            for idx_b, (a, b, _, _) in enumerate(self.bonds):
                r = 1.0 if (u_ref[idx_b] * u_end[idx_b]) > 0 else -1.0
                nbrs[a].append((b, r))
                nbrs[b].append((a, r))
            while stack:
                q = stack.pop()
                for nb, r in nbrs[q]:
                    if tau[nb] == 0.0:
                        tau[nb] = tau[q] * r
                        stack.append(nb)
                    elif tau[nb] != tau[q] * r:
                        raise RuntimeError("Non-trivial homology winding in vortex exchange loop")
            return tau

        def exchange(legs: List[Tuple[Tuple[int, int], Tuple[int, int]]]) -> np.ndarray:
            u_c, v_c = u0.copy(), v_init.copy()
            for pa, pb in legs:
                pth = self._shortest_dual_path(pa, pb)
                for m in range(len(pth) - 1):
                    u_c, v_c = hop(u_c, v_c, pth[m], pth[m + 1])
            tau = site_gauge(u0, u_c)
            o_raw = v_init.T @ (tau[:, None] * v_c)
            return -o_raw if float(np.trace(o_raw)) < 0.0 else o_raw

        if detour_offset is None:
            off1, off2 = max(3, s1 // 2), max(3, s2 // 2)
        else:
            off1, off2 = int(detour_offset[0]), int(detour_offset[1])
        aux12 = ((2 - off1) % self.l1, 2 + s2 // 2)
        aux23 = (2 + s1 // 2, (2 + s2 + off2) % self.l2)
        o_12 = exchange([(v1, aux12), (v2, v1), (aux12, v2)])
        o_23 = exchange([(v2, aux23), (v3, v2), (aux23, v3)])
        if return_min_gap:
            return zm_evals, o_12, o_23, min_gap
        return zm_evals, o_12, o_23

    def exact_spin_flux_free_check(self, *, rng_seed: int = 7) -> Tuple[float, float, float]:
        """
        For small honeycomb tori (`P <= 12`, e.g. `2x2` or `2x3`), projects the full `2^P` spin
        Hilbert space onto `W_p = +1` for all plaquettes and returns:
          `(spin_ground_energy, majorana_ground_energy, max_plaquette_commutator_norm)`.
        """
        if self.P > 12:
            raise ValueError("Exact 2^P spin-space cross-check requires P <= 12 (e.g. l1=2, l2=2 or l1=2, l2=3)")
        dim = 1 << self.P
        idx = np.arange(dim)

        def apply_pauli_cols(mat: np.ndarray, ops: List[Tuple[int, str]]) -> np.ndarray:
            x_mask = 0
            z_mask = 0
            phase = 1.0 + 0.0j
            for q, ch in ops:
                bit = 1 << (self.P - 1 - q)
                if ch == "x":
                    x_mask |= bit
                elif ch == "z":
                    z_mask |= bit
                else:
                    x_mask |= bit
                    z_mask |= bit
                    phase *= 1j
            signs = np.where((np.bitwise_count(idx & z_mask) & 1) == 1, -1.0, 1.0)
            return phase * signs[:, None] * mat[idx ^ x_mask]

        def apply_h_cols(mat: np.ndarray) -> np.ndarray:
            out = np.zeros_like(mat)
            for a, b, ch, jv in self.bonds:
                if jv != 0.0:
                    out -= jv * apply_pauli_cols(mat, [(a, ch), (b, ch)])
            if self.kappa != 0.0:
                for j in range(self.P):
                    for al, be, ga in [("x", "y", "z"), ("y", "z", "x"), ("z", "x", "y")]:
                        out -= self.kappa * apply_pauli_cols(mat, [(self._adj[j][al], al), (j, ga), (self._adj[j][be], be)])
            return out

        plaq_ops: List[List[Tuple[int, str]]] = []
        for r1 in range(self.l1):
            for r2 in range(self.l2):
                plaq_ops.append(
                    [
                        (self.site_index(r1, r2, 0), "z"),
                        (self.site_index(r1 + 1, r2, 1), "y"),
                        (self.site_index(r1 + 1, r2, 0), "x"),
                        (self.site_index(r1 + 1, r2 + 1, 1), "z"),
                        (self.site_index(r1, r2 + 1, 0), "y"),
                        (self.site_index(r1, r2 + 1, 1), "x"),
                    ]
                )

        target_dim = 1 << (self.P - (self.l1 * self.l2 - 1))
        rng = np.random.default_rng(rng_seed)
        v_sub = rng.normal(size=(dim, target_dim + 8)) + 1j * rng.normal(size=(dim, target_dim + 8))
        for ops_w in plaq_ops:
            v_sub = 0.5 * (v_sub + apply_pauli_cols(v_sub, ops_w))
        u_svd, s_svd, _ = np.linalg.svd(v_sub, full_matrices=False)
        basis = u_svd[:, s_svd > 1e-6]

        # Check [H, W_p] = 0 on random probe vectors across all plaquettes
        probe = rng.normal(size=(dim, 4)) + 1j * rng.normal(size=(dim, 4))
        probe /= np.linalg.norm(probe, axis=0, keepdims=True)
        hp = apply_h_cols(probe)
        max_comm = 0.0
        for ops_w in plaq_ops:
            diff = apply_h_cols(apply_pauli_cols(probe, ops_w)) - apply_pauli_cols(hp, ops_w)
            max_comm = max(max_comm, float(np.linalg.norm(diff)))

        h_sec = basis.conj().T @ apply_h_cols(basis)
        e_spin = float(np.linalg.eigvalsh(h_sec)[0])

        e_maj = float("inf")
        for wx in (1, -1):
            for wy in (1, -1):
                eps = self.majorana_spectrum(self.uniform_flux_bonds(twist=(wx, wy)))
                e_maj = min(e_maj, -float(np.sum(eps[self.P // 2 :])))
        return e_spin, e_maj, max_comm

    def lowest_physical_twist(self) -> Tuple[int, int]:
        """
        Boundary twist of the vortex-free state that `|Psi_0>` stands for: the lowest Majorana vacuum whose fermion parity
        the gauge projection allows. A vacuum of the wrong parity, or with zero modes, is not a state of the spins.
        """
        best: Tuple[float, Tuple[int, int]] | None = None
        for tw in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            u = self.uniform_flux_bonds(twist=tw)
            eps = self.majorana_spectrum(u)[self.P // 2 :]
            if float(np.min(eps)) > 1.0e-9 * float(np.max(eps)) and self._sector_parity_sign(u) > 0.0:
                if best is None or -float(np.sum(eps)) < best[0] - 1.0e-12:
                    best = (-float(np.sum(eps)), tw)
        if best is None:
            raise ValueError("No vortex-free Majorana vacuum of this cluster is a state of the spins; pass `twist` explicitly.")
        return best[1]

    def dynamical_spin_correlations(
        self,
        times: Sequence[float] | np.ndarray,
        *,
        bond_type: str = "z",
        twist: Tuple[int, int] | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes Knolle-Kovrizhin-Chalker-Moessner (`Phys. Rev. Lett. 112, 207203 (2014)`) exact
        real-time dynamical spin correlations `<Psi_0 | e^{i H t} sigma_a^alpha e^{-i H t} sigma_b^alpha | Psi_0>`
        via the Bogoliubov 2-vison flux-quench determinant between the vortex-free Majorana Hamiltonian
        `K(u_0)` and the two-pi-flux Hamiltonian `K(u_1)` with bond `e_0 = (a, b)_alpha` flipped.

        Returns `(S_aa(t), S_ab(t), loschmidt_2vison(t))` as complex128 arrays over `times`
        (monotonically non-decreasing `t >= 0` starting near `0` for continuous square-root branch tracking).
        All spin correlations beyond the single nearest-neighbor `alpha`-bond vanish identically (`S_{a,far}(t) == 0`).
        """
        if bond_type not in ("x", "y", "z"):
            raise ValueError("bond_type must be 'x', 'y', or 'z'")
        t_arr = np.asarray(times, dtype=np.float64)
        if t_arr.ndim != 1 or len(t_arr) < 1 or not np.all(np.isfinite(t_arr)) or np.any(t_arr < 0.0):
            raise ValueError("times must be a non-empty 1D array of finite non-negative times")
        a0, b0, b_idx0 = self.bonds_by_type[bond_type][0]
        if twist is None:
            twist = self.lowest_physical_twist()
        u0 = self.uniform_flux_bonds(twist=twist)
        u1 = u0.copy()
        u1[b_idx0] *= -1.0

        k0 = self.majorana_matrix(u0)
        k1 = self.majorana_matrix(u1)
        ev0, ec0 = np.linalg.eigh(1j * k0)
        ev0_pos = ev0[self.P // 2 :]
        w_pos = ec0[:, self.P // 2 :]
        ev1, ec1 = np.linalg.eigh(1j * k1)

        s_aa = np.zeros(len(t_arr), dtype=np.complex128)
        s_ab = np.zeros(len(t_arr), dtype=np.complex128)
        losch = np.zeros(len(t_arr), dtype=np.complex128)
        ww_dag = w_pos @ w_pos.conj().T

        # The phase is followed in steps of the inverse of the energies, so that all energies can be scaled together.
        largest = max(abs(self.jx), abs(self.jy), abs(self.jz), abs(self.kappa)) or 1.0
        spec_scale = max(
            largest,
            float(np.max(np.abs(ev1))) if ev1.size else 0.0,
            float(np.max(np.abs(ev0_pos))) if ev0_pos.size else 0.0,
        )
        dt_phase = min(0.05 / largest, 0.25 / (2.0 * spec_scale))
        nodal_warned = False

        def _eval_x_det(t_val: float) -> Tuple[np.ndarray, np.ndarray, complex, float]:
            r1_n = np.real((ec1 * np.exp(2j * ev1 * t_val)) @ ec1.conj().T)
            xd = w_pos.conj().T @ r1_n @ w_pos
            ph_h = np.exp(-1j * ev0_pos * t_val)
            xt = (ph_h[:, None] * xd) * ph_h[None, :]
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                sd, lad = np.linalg.slogdet(xt)
            return r1_n, xd, complex(sd), float(lad)

        def _advance_phase(t_a: float, t_b: float, half_a: float, depth: int = 0) -> Tuple[float, float, np.ndarray, np.ndarray]:
            nonlocal nodal_warned
            if t_b <= t_a + 1.0e-15:
                r1_n, xd, sd, lad = _eval_x_det(t_b)
                if (abs(sd) == 0.0 or not math.isfinite(lad) or lad < -60.0) and not nodal_warned:
                    nodal_warned = True
                    warnings.warn(
                        "Kitaev dynamical_spin_correlations: Loschmidt determinant near nodal zero; "
                        "square-root phase branch is ill-conditioned.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                ang = math.atan2(sd.imag, sd.real)
                diff = (ang - 2.0 * half_a + math.pi) % (2.0 * math.pi) - math.pi
                return half_a + 0.5 * diff, lad, r1_n, xd

            n_sub = max(1, int(math.ceil((t_b - t_a) / dt_phase))) if depth == 0 else 4
            t_prev = t_a
            h_cur = half_a
            r1_last = np.empty((0, 0), dtype=np.float64)
            xd_last = np.empty((0, 0), dtype=np.complex128)
            lad_last = 0.0
            for j_s in range(1, n_sub + 1):
                t_s = t_a + (t_b - t_a) * (float(j_s) / float(n_sub))
                r1_n, xd, sd, lad = _eval_x_det(t_s)
                if (abs(sd) == 0.0 or not math.isfinite(lad) or lad < -60.0) and not nodal_warned:
                    nodal_warned = True
                    warnings.warn(
                        "Kitaev dynamical_spin_correlations: Loschmidt determinant near nodal zero; "
                        "square-root phase branch is ill-conditioned.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                ang = math.atan2(sd.imag, sd.real)
                diff = (ang - 2.0 * h_cur + math.pi) % (2.0 * math.pi) - math.pi
                if abs(diff) > 0.5 * math.pi and depth < 5 and (t_s - t_prev) > 1.0e-6 / largest:
                    h_cur, lad_last, r1_last, xd_last = _advance_phase(t_prev, t_s, h_cur, depth=depth + 1)
                else:
                    h_cur = h_cur + 0.5 * diff
                    lad_last = lad
                    r1_last = r1_n
                    xd_last = xd
                t_prev = t_s
            return h_cur, lad_last, r1_last, xd_last

        order = np.argsort(t_arr, kind="stable")
        t_cur = 0.0
        prev_half = 0.0
        for idx_t in order:
            t = float(t_arr[idx_t])
            prev_half, logabsdet, r1_neg, x_dag = _advance_phase(t_cur, t, prev_half)
            t_cur = t
            c_amp = np.exp(1j * prev_half) * (math.exp(0.5 * logabsdet) if math.isfinite(logabsdet) else 0.0)
            losch[idx_t] = c_amp

            y_dag = w_pos.conj().T @ r1_neg @ np.conj(w_pos)
            f_mat = np.linalg.solve(x_dag, y_dag)
            g0 = 2.0 * (ww_dag - w_pos @ f_mat.T @ w_pos.T)
            g_t = c_amp * (g0 @ r1_neg.T)
            s_aa[idx_t] = g_t[a0, a0]
            s_ab[idx_t] = -1j * u0[b_idx0] * g_t[a0, b0]
        return s_aa, s_ab, losch

    def exact_spin_dynamical_correlation_check(
        self, times: Sequence[float] | np.ndarray, *, bond_type: str = "z"
    ) -> Tuple[float, float, float]:
        """
        Cross-checks `dynamical_spin_correlations` against exact `2^P` spin Hilbert-space time
        evolution (`P <= 10`, e.g. `2x2` torus), returning:
          `(max_err_S_aa, max_err_S_ab, max_non_nn_S_afar)`.
        """
        if self.P > 10:
            raise ValueError("Exact full-spectrum 2^P spin dynamical check requires P <= 10 (e.g. l1=2, l2=2)")
        t_arr = np.asarray(times, dtype=np.float64)
        dim = 1 << self.P
        idx = np.arange(dim)

        def apply_pauli_cols(mat: np.ndarray, ops: List[Tuple[int, str]]) -> np.ndarray:
            x_mask = 0
            z_mask = 0
            phase = 1.0 + 0.0j
            for q, ch in ops:
                bit = 1 << (self.P - 1 - q)
                if ch == "x":
                    x_mask |= bit
                elif ch == "z":
                    z_mask |= bit
                else:
                    x_mask |= bit
                    z_mask |= bit
                    phase *= 1j
            signs = np.where((np.bitwise_count(idx & z_mask) & 1) == 1, -1.0, 1.0)
            return phase * signs[:, None] * mat[idx ^ x_mask]

        eye = np.eye(dim, dtype=np.complex128)
        h_spin = np.zeros((dim, dim), dtype=np.complex128)
        for a, b, ch, jv in self.bonds:
            h_spin -= jv * apply_pauli_cols(eye, [(a, ch), (b, ch)])
        if self.kappa != 0.0:
            for j in range(self.P):
                for al, be, ga in [("x", "y", "z"), ("y", "z", "x"), ("z", "x", "y")]:
                    h_spin -= self.kappa * apply_pauli_cols(eye, [(self._adj[j][al], al), (j, ga), (self._adj[j][be], be)])

        evals_s, evecs_s = np.linalg.eigh(h_spin)
        e0_spin = float(evals_s[0])
        psi0 = evecs_s[:, 0:1]

        best_tw: Tuple[int, int] | None = None
        for wx in (1, -1):
            for wy in (1, -1):
                u_tw = self.uniform_flux_bonds(twist=(wx, wy))
                ev_m = self.majorana_spectrum(u_tw)
                e_bcs = -float(np.sum(ev_m[self.P // 2 :]))
                e_proj = self.projected_sector_ground_energy(u_tw)
                if abs(e_bcs - e0_spin) < 1.0e-7 and abs(e_proj - e0_spin) < 1.0e-7:
                    best_tw = (wx, wy)
                    break
            if best_tw is not None:
                break
        if best_tw is None:
            raise ValueError(
                f"No uniform-flux BCS vacuum sector matches the exact spin ground-state energy "
                f"E0={e0_spin:.8f} (ground state lies in a vortexful or odd-parity sector on this small torus)."
            )

        s_aa_m, s_ab_m, _ = self.dynamical_spin_correlations(t_arr, bond_type=bond_type, twist=best_tw)
        a0, b0, _ = self.bonds_by_type[bond_type][0]
        far_site = next(q for q in range(self.P) if q not in (a0, b0))
        sa_psi = apply_pauli_cols(psi0, [(a0, bond_type)])[:, 0]
        sb_psi = apply_pauli_cols(psi0, [(b0, bond_type)])[:, 0]
        sf_psi = apply_pauli_cols(psi0, [(far_site, bond_type)])[:, 0]

        err_aa = 0.0
        err_ab = 0.0
        max_far = 0.0
        for idx_t, t in enumerate(t_arr):
            u_t = (evecs_s * np.exp(-1j * evals_s * float(t))) @ evecs_s.conj().T
            ph = np.exp(1j * e0_spin * float(t))
            c_aa = ph * np.vdot(sa_psi, u_t @ sa_psi)
            c_ab = ph * np.vdot(sa_psi, u_t @ sb_psi)
            c_af = ph * np.vdot(sa_psi, u_t @ sf_psi)
            err_aa = max(err_aa, float(abs(c_aa - s_aa_m[idx_t])))
            err_ab = max(err_ab, float(abs(c_ab - s_ab_m[idx_t])))
            max_far = max(max_far, float(abs(c_af)))
        return err_aa, err_ab, max_far

    def propagate_chiral_edge_packet(
        self,
        t: float,
        *,
        center_r1: int = 4,
        vacancy_r1: int | None = None,
        subgap_cutoff: float = 0.75,
    ) -> Tuple[float, float, float]:
        """
        Evolves a sub-gap Majorana boundary wavepacket `v(t) = exp(2 K_cyl t) v(0)` on an open
        cylinder (`r1` periodic of circumference `l1`, `r2 in {0, ..., l2-1}` open, with an optional
        Willans-Chalker-Moessner site vacancy on the `r2 = 0` boundary at `vacancy_r1`).

        Returns `(norm_v_t, boundary_retention_weight, signed_circumferential_shift)`.
        """
        if self.l1 < 8 or self.l2 < 4:
            raise ValueError("Cylinder chiral edge propagation requires l1 >= 8 and l2 >= 4")
        vac_site = self.site_index(vacancy_r1, 0, 1) if vacancy_r1 is not None else None
        bonds_c: List[Tuple[int, int, float]] = []
        adj_c: Dict[int, Dict[str, int]] = {q: {} for q in range(self.P)}
        for r1 in range(self.l1):
            for r2 in range(self.l2):
                a = self.site_index(r1, r2, 0)
                cand = [
                    ("x", self.site_index(r1 + 1, r2, 1), self.jx),
                    ("z", self.site_index(r1, r2, 1), self.jz),
                ]
                if r2 + 1 < self.l2:
                    cand.append(("y", self.site_index(r1, r2 + 1, 1), self.jy))
                for ch, b, jv in cand:
                    if vac_site is not None and (a == vac_site or b == vac_site):
                        continue
                    bonds_c.append((a, b, jv))
                    adj_c[a][ch] = b
                    adj_c[b][ch] = a

        k_cyl = np.zeros((self.P, self.P), dtype=np.float64)
        for a, b, jv in bonds_c:
            k_cyl[a, b] += jv
            k_cyl[b, a] -= jv
        if self.kappa != 0.0:
            for j in range(self.P):
                for al, be in [("x", "y"), ("y", "z"), ("z", "x")]:
                    if al in adj_c[j] and be in adj_c[j]:
                        i, k = adj_c[j][al], adj_c[j][be]
                        k_cyl[i, k] += self.kappa
                        k_cyl[k, i] -= self.kappa

        ev, ec = np.linalg.eigh(1j * k_cyl)
        seed = np.zeros(self.P, dtype=np.float64)
        c_r1 = center_r1 % self.l1
        for r1 in range(self.l1):
            d = min((r1 - c_r1) % self.l1, (c_r1 - r1) % self.l1)
            seed[self.site_index(r1, 0, 1)] = math.exp(-0.5 * (d / 1.5) ** 2)
        if vac_site is not None:
            seed[vac_site] = 0.0

        sub = np.abs(ev) < float(subgap_cutoff)
        if not np.any(sub):
            v0 = seed / np.linalg.norm(seed)
        else:
            v0 = np.real(ec[:, sub] @ (ec[:, sub].conj().T @ seed))
            if vac_site is not None:
                v0[vac_site] = 0.0
            nrm = float(np.linalg.norm(v0))
            v0 = (seed / np.linalg.norm(seed)) if nrm < 1e-8 else (v0 / nrm)

        v_t = np.real((ec * np.exp(-2j * ev * float(t))) @ (ec.conj().T @ v0))
        prob = v_t**2
        edge_mask = np.array([((q // 2) % self.l2) <= 2 for q in range(self.P)])
        edge_ret = float(np.sum(prob[edge_mask]))
        angs = np.array([2.0 * math.pi * ((q // 2) // self.l2) / self.l1 for q in range(self.P)])
        z_mean = complex(np.sum(prob[edge_mask] * np.exp(1j * angs[edge_mask])))
        r1_final = (math.atan2(z_mean.imag, z_mean.real) * self.l1 / (2.0 * math.pi)) % self.l1
        shift = ((r1_final - float(c_r1) + 0.5 * self.l1) % self.l1) - 0.5 * self.l1
        return float(np.linalg.norm(v_t)), edge_ret, float(shift)

    def co_tree_bond_indices(self) -> np.ndarray:
        """
        Returns the `N_cell + 1` (`= l1 * l2 + 1`) independent `Z_2` co-tree bond indices after
        fixing a spanning tree of `P - 1` bonds to `+1`, eliminating the `2^{P-1}` redundant
        site-gauge degeneracy on the honeycomb torus.
        """
        parent = list(range(self.P))

        def find_root(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        cotree: List[int] = []
        for b_idx, (a, b, _, _) in enumerate(self.bonds):
            ra, rb = find_root(a), find_root(b)
            if ra != rb:
                parent[ra] = rb
            else:
                cotree.append(b_idx)
        return np.array(cotree, dtype=np.int64)

    def _parity_projection_base_sign(self) -> float:
        """
        Computes the exact fermion-reordering sign `s_0(l1, l2) in {+1, -1}` connecting the physical
        site gauge projector `prod_j (b_j^x b_j^y b_j^z c_j) = +1` to `(prod_e u_e) * sgn(det M(u))`
        on an arbitrary `l1 x l2` honeycomb torus (`kappa == 0`).
        """
        n_cell = self.P // 2
        slot: Dict[Tuple[int, str], int] = {}
        pos = 0
        for j in range(self.P):
            for tag in ("x", "y", "z", "c"):
                slot[(j, tag)] = pos
                pos += 1
        perm: List[int] = []
        for a, b, ch, _ in self.bonds:
            perm.extend([slot[(a, ch)], slot[(b, ch)]])
        for r in range(n_cell):
            perm.append(slot[(2 * r, "c")])
        for r in range(n_cell):
            perm.append(slot[(2 * r + 1, "c")])
        inv = 0
        for i in range(len(perm)):
            pi = perm[i]
            for j in range(i + 1, len(perm)):
                if pi > perm[j]:
                    inv += 1
        pair_interleave = (n_cell * (n_cell - 1)) // 2
        return -1.0 if ((inv + n_cell + pair_interleave) & 1) else 1.0

    def thermal_hall_conductance(
        self,
        temperatures: Sequence[float] | np.ndarray,
        *,
        nk: int = 51,
    ) -> np.ndarray:
        """
        Computes the 2D Majorana thermal Hall conductance `kappa_xy(T) / T` in units of the thermal
        conductance quantum `kappa_0 / T = pi * k_B^2 / (6 * hbar)` within the vortex-free ground-state
        sector via the Sumiyoshi-Fujimoto / Nasu-Yoshitake-Motome BdG Berry-curvature formula:
          `(kappa_xy / T) / (kappa_0 / T) = (1 / 2) * sum_k (Phi_plaq(k) / 2pi) * [1 - (6 / pi^2) c_2(f(2 eps(k) / T))]`.

        As `T -> 0+` in a gapped phase, converges to the half-integer quantized value `nu / 2 = +-0.5`
        in the Non-Abelian Ising chiral spin liquid (`kappa != 0` in the `B` phase) and `0.0` in the
        Abelian Toric-Code `A` phase.
        """
        if nk < 9:
            raise ValueError("nk must be >= 9")
        t_arr = np.asarray(temperatures, dtype=np.float64)
        if t_arr.ndim != 1 or np.any(t_arr <= 0.0):
            raise ValueError("temperatures must be a 1D array of strictly positive values")

        if self.kappa == 0.0:
            return np.zeros(t_arr.size, dtype=np.float64)  # time reversal
        n_k = int(nk)
        out = self._thermal_hall_on_mesh(t_arr, n_k)
        while True:
            n_k *= 2
            finer = self._thermal_hall_on_mesh(t_arr, n_k)
            change = float(np.max(np.abs(finer - out)))
            out = finer
            if change < 1.0e-3:
                return out
            if n_k > 1000:
                warnings.warn(
                    f"kappa_xy / T still changes by {change:.1e} on the finest mesh: the Majorana gap is too small.", stacklevel=2
                )
                return out

    def _thermal_hall_on_mesh(self, t_arr: np.ndarray, nk: int) -> np.ndarray:
        berry_plaq, eps_plaq = self._bloch_berry_flux(nk)

        gl_nodes, gl_weights = np.polynomial.legendre.leggauss(40)
        u_q = 0.5 * (gl_nodes + 1.0)
        w_q = 0.5 * gl_weights
        u_q3 = u_q**3
        du_q = 3.0 * (u_q**2) * w_q
        inv_pi2_6 = 6.0 / (math.pi**2)

        out = np.zeros(len(t_arr), dtype=np.float64)
        for idx_t, temp in enumerate(t_arr):
            x = np.clip(2.0 * eps_plaq / float(temp), 0.0, 700.0)
            f_occ = 1.0 / (np.exp(x) + 1.0)
            # Vectorized Gauss-Legendre on t = f * u^3 in (0, f]
            t_pts = f_occ[..., None] * u_q3[None, None, :]
            t_pts = np.clip(t_pts, 1e-300, 1.0 - 1e-15)
            integrand = (np.log((1.0 - t_pts) / t_pts) ** 2) * (f_occ[..., None] * du_q[None, None, :])
            c2_val = np.sum(integrand, axis=-1)
            weight = 1.0 - inv_pi2_6 * c2_val
            out[idx_t] = 0.5 * float(np.sum(berry_plaq * weight))
        return out

    def dynamical_structure_factor(
        self,
        omegas: Sequence[float] | np.ndarray,
        *,
        t_max: float | None = None,
        n_times: int = 400,
        eta: float | None = None,
        bond_type: str = "z",
        twist: Tuple[int, int] | None = None,
    ) -> Dict[str, np.ndarray | float]:
        """
        Computes Knolle-Kovrizhin-Chalker-Moessner (`Phys. Rev. Lett. 112, 207203 (2014)`) frequency-domain
        dynamical spin structure factors from the exact 2-vison Bogoliubov flux-quench determinant:
          - `s_q0`       : `S^{alpha,alpha}(q = 0, omega) = (1 / pi) Re int_0^{t_max} dt e^{i(omega + i eta)t} [S_aa(t) + S_ab(t)]`
          - `s_local`    : `S_loc^{alpha,alpha}(omega)    = (1 / pi) Re int_0^{t_max} dt e^{i(omega + i eta)t} S_aa(t)`
                           (satisfies exact spectral sum rule `int_{-inf}^{+inf} S_loc(omega) d omega == 1`)
          - `two_vison_gap`: exact 2-vison excitation threshold `Delta_{2v} = E_0(2-vison) - E_0(0-vison)`.

        Frequencies and `eta` are in the unit of the couplings, times in its inverse. Defaults: `t_max = 50 / J` and `eta = 0.08 J` for the
        largest coupling J of `jx`, `jy`, `jz`, `kappa`, so that the spectrum in units of J stays the same. With only `eta` given the window
        reaches to `4 / eta`, but at least to the shorter one of 50 and `50 / J`; with only `t_max` given the default broadening is as narrow
        as the window allows, `4 / t_max`, but between 0.08 and `0.08 J`.
        The integral takes steps finer than `t_max / (n_times - 1)` where that step could not tell a line at `omega` from one at
        `omega + 2 pi / step`; `times` and the correlations in time are returned for the `n_times` times.
        """
        w_arr = np.asarray(omegas, dtype=np.float64)
        if w_arr.ndim != 1 or len(w_arr) < 1 or not np.all(np.isfinite(w_arr)):
            raise ValueError("omegas must be a non-empty 1D array of finite numbers")
        factor = max(abs(self.jx), abs(self.jy), abs(self.jz), abs(self.kappa)) or 1.0
        if t_max is not None and not 0.0 < float(t_max) < math.inf or eta is not None and not 0.0 < float(eta) < math.inf or n_times < 8:
            raise ValueError("Require finite t_max > 0, n_times >= 8, and finite eta > 0")
        if eta is None:
            narrow, wide = sorted((0.08, 0.08 * factor))
            eta = 0.08 * factor if t_max is None else min(wide, max(narrow, 4.0 / float(t_max)))
        if t_max is None:
            t_max = max(min(50.0, 50.0 / factor), 4.0 / float(eta))

        if twist is None:
            twist = self.lowest_physical_twist()
        _, _, b_idx0 = self.bonds_by_type[bond_type][0]
        u0 = self.uniform_flux_bonds(twist=twist)
        u1 = u0.copy()
        u1[b_idx0] *= -1.0
        ev0 = self.majorana_spectrum(u0)
        ev1 = self.majorana_spectrum(u1)
        e0_0 = -float(np.sum(ev0[self.P // 2 :]))
        e0_1 = -float(np.sum(ev1[self.P // 2 :]))
        two_vison_gap = float(e0_1 - e0_0)

        # A sum over steps dt gives every line also at a distance of 2 pi / dt: keep these images away from the frequencies asked for.
        # The lines reach up to three fermions of the largest energies above the gap (states of five and more carry no visible weight).
        highest = two_vison_gap + 2.0 * float(np.sum(np.sort(ev1)[-3:]))
        reach = max(highest, float(np.max(w_arr))) - min(0.0, float(np.min(w_arr))) + 50.0 * float(eta)
        parts = max(1, int(math.ceil(float(t_max) / (int(n_times) - 1) * reach / (2.0 * math.pi) - 1.0e-9)))
        times = np.linspace(0.0, float(t_max), parts * (int(n_times) - 1) + 1)
        s_aa, s_ab, losch = self.dynamical_spin_correlations(times, bond_type=bond_type, twist=twist)

        damp = np.exp(-float(eta) * times)
        phase_mat = np.exp(1j * np.outer(w_arr, times)) * damp[None, :]
        # Trapezoidal weights along [0, t_max]
        dt = float(times[1] - times[0])
        trap_w = np.full(len(times), dt, dtype=np.float64)
        trap_w[0] *= 0.5
        trap_w[-1] *= 0.5

        s_local = np.real(phase_mat @ (s_aa * trap_w)) / math.pi
        s_q0 = np.real(phase_mat @ ((s_aa + s_ab) * trap_w)) / math.pi
        return {
            "omegas": w_arr,
            "s_q0": s_q0,
            "s_local": s_local,
            "two_vison_gap": two_vison_gap,
            "times": times[::parts],
            "s_aa_t": s_aa[::parts],
            "s_ab_t": s_ab[::parts],
            "loschmidt_2vison": losch[::parts],
        }

    @staticmethod
    def _pfaffian_sign(a_mat: np.ndarray) -> float:
        """Sign of the Pfaffian of a real skew-symmetric matrix (Parlett-Reid with pivoting); 0.0 if singular."""
        a = np.array(a_mat, dtype=np.float64, copy=True)
        n = a.shape[0]
        if n % 2:
            return 0.0
        scale = float(np.max(np.abs(a))) if a.size else 0.0
        sgn = 1.0
        for k in range(0, n - 1, 2):
            kp = k + 1 + int(np.argmax(np.abs(a[k + 1 :, k])))
            if kp != k + 1:
                a[[k + 1, kp], :] = a[[kp, k + 1], :]
                a[:, [k + 1, kp]] = a[:, [kp, k + 1]]
                sgn = -sgn
            piv = float(a[k, k + 1])
            if abs(piv) <= 1e-13 * max(scale, 1e-300):
                return 0.0
            sgn *= 1.0 if piv > 0.0 else -1.0
            if k + 2 < n:
                tau = a[k, k + 2 :] / piv
                a[k + 2 :, k + 2 :] += np.outer(tau, a[k + 2 :, k + 1]) - np.outer(a[k + 2 :, k + 1], tau)
        return sgn

    def _sector_parity_sign(
        self, u_vec: np.ndarray, m_blk: np.ndarray | None = None, *, sv: np.ndarray | None = None
    ) -> float:
        """
        Fermion parity `(-1)^F` that physical states must have in gauge sector `u`:
        `s = s_0 * prod(u) * sgn Pf K(u)` (the projector `D_j = +1`). With the sites interleaved A, B, A, B, ...
        `Pf K(u) = det M(u)` at `kappa = 0` (`M = K[0::2, 1::2]`), which is the form used by
        `thermodynamics_exact_sectors`; for `kappa != 0` the Pfaffian of the full `K(u)` is used.
        Returns 0.0 when `K(u)` is singular (a zero mode: both parities have the same energy).
        """
        u = np.asarray(u_vec, dtype=np.float64)
        if self.kappa != 0.0:
            sign_pf = self._pfaffian_sign(self.majorana_matrix(u))
        else:
            if m_blk is None:
                m_blk = self.majorana_matrix(u, kappa=0.0)[0::2, 1::2]
            sv_arr = np.linalg.svd(m_blk, compute_uv=False) if sv is None else np.asarray(sv, dtype=np.float64)
            zero_tol = (
                float(max(1, sv_arr.size))
                * float(np.finfo(np.float64).eps)
                * max(1.0, float(np.max(sv_arr)) if sv_arr.size else 1.0)
            )
            if sv_arr.size == 0 or float(np.min(sv_arr)) <= zero_tol:
                return 0.0
            log_sv_sum = float(np.sum(np.log(sv_arr)))
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                sign_det, logabs = np.linalg.slogdet(m_blk)
            if (
                sign_det == 0.0
                or not math.isfinite(float(logabs))
                or abs(float(logabs) - log_sv_sum) > 1.0e-6 * max(1.0, abs(log_sv_sum))
            ):
                q_mat, r_mat = np.linalg.qr(m_blk)
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    s_q, _ = np.linalg.slogdet(q_mat)
                sign_det = float(np.real(s_q)) * float(np.prod(np.where(np.real(np.diag(r_mat)) >= 0.0, 1.0, -1.0)))
            sign_pf = 0.0 if sign_det == 0.0 else float(sign_det)
        if sign_pf == 0.0:
            return 0.0
        return self._parity_projection_base_sign() * float(np.prod(u)) * float(sign_pf)

    def projected_sector_ground_energy(self, u_vec: np.ndarray) -> float:
        """
        Lowest PHYSICAL energy in gauge sector `u`: the Majorana BCS energy `-sum eps` if its fermion
        parity is allowed, otherwise `-sum eps + 2 min(eps)` (one Bogoliubov quasiparticle).
        """
        u = np.asarray(u_vec, dtype=np.float64)
        if self.kappa != 0.0:
            eps = np.linalg.eigvalsh(1j * self.majorana_matrix(u))[self.P // 2 :]
            m_blk = None
            sv_arg = None
        else:
            m_blk = self.majorana_matrix(u, kappa=0.0)[0::2, 1::2]
            eps = np.linalg.svd(m_blk, compute_uv=False)
            sv_arg = eps
        e_bcs = -float(np.sum(eps))
        s_par = self._sector_parity_sign(u, m_blk, sv=sv_arg)
        if s_par >= 0.0:  # BCS vacuum has (-1)^F = +1; s = 0 means a zero mode, both parities degenerate
            return e_bcs
        return e_bcs + 2.0 * float(np.min(eps))

    def physical_ground_state_energy(self, *, all_flux_sectors: bool | None = None) -> Dict[str, Any]:
        """
        Exact physical ground-state energy of the Kitaev model on the `l1 x l2` torus (any `kappa`),
        with the fermion-parity projection applied in every gauge sector.

        - `all_flux_sectors=True` (default when `l1 * l2 <= 12`): minimum over all `2^{N_cell + 1}`
          flux + homology sectors. This is exact for the model.
        - `all_flux_sectors=False` (default for larger tori): flux-free sector with its four homology
          twists only. Lieb's theorem makes this exact in the thermodynamic limit, but NOT on every
          small torus: on the 3 x 3 torus with `jx = jy = 0.5, jz = 2` the ground state carries flux
          (mean `W_p = 1/9`), so the result then reports `sectors_searched = "flux_free_homology_only"`.

        Taking the minimum of the UNPROJECTED BCS energies instead can fall below the true ground state
        (same 3 x 3 torus: -1.03496 per site against the exact -1.03385).
        """
        n_cell = self.l1 * self.l2
        full = (n_cell <= 12) if all_flux_sectors is None else bool(all_flux_sectors)
        if full and n_cell > 16:
            raise ValueError("all_flux_sectors=True requires l1 * l2 <= 16 (2^(N_cell + 1) sectors)")
        best_e = math.inf
        best_u: np.ndarray | None = None
        best_label = ""
        n_sectors = 0
        if full:
            cotree = self.co_tree_bond_indices()
            for mask in range(1 << len(cotree)):
                u = np.ones(len(self.bonds), dtype=np.float64)
                for k, b_idx in enumerate(cotree):
                    if (mask >> k) & 1:
                        u[int(b_idx)] = -1.0
                e_s = self.projected_sector_ground_energy(u)
                n_sectors += 1
                if e_s < best_e - 1e-12:
                    best_e, best_u, best_label = e_s, u, f"cotree_mask={mask}"
        else:
            for wx in (1, -1):
                for wy in (1, -1):
                    u = self.uniform_flux_bonds(twist=(wx, wy))
                    e_s = self.projected_sector_ground_energy(u)
                    n_sectors += 1
                    if e_s < best_e - 1e-12:
                        best_e, best_u, best_label = e_s, u, f"flux_free_twist=({wx:+d},{wy:+d})"
        assert best_u is not None
        return {
            "energy": float(best_e),
            "energy_per_spin": float(best_e) / float(self.P),
            "mean_flux": float(np.mean(self.plaquette_fluxes(best_u))),
            "sector": best_label,
            "n_sectors_searched": int(n_sectors),
            "sectors_searched": "all_flux_and_homology" if full else "flux_free_homology_only",
            "parity_projected": True,
        }

    @staticmethod
    def _projected_sector_moments_asc(
        eps_asc: np.ndarray,
        s_par: float,
        beta: float,
    ) -> Tuple[float, float, float, float]:
        """
        Exact overflow/cancellation-free physical fermion-parity-projected sector moments
        `(log_Z_phys, <H>_u, Var_u(H), S_fermion_u)` for ascending non-negative Bogoliubov
        mode energies `0 <= eps_asc[0] <= ... <= eps_asc[N-1]` and required parity `s_par`.
        """
        n_m = int(eps_asc.size)
        if n_m == 0:
            return 0.0, 0.0, 0.0, 0.0
        ep0 = max(0.0, float(eps_asc[0]))
        w0 = 2.0 * ep0
        e_bcs = -float(np.sum(eps_asc))

        e0, e1, e2 = 1.0, 0.0, 0.0
        o0, o1, o2 = 1.0, 0.0, 0.0
        log_scale = 0.0
        scale_down = 2.0 ** -256
        log_up = 256.0 * math.log(2.0)

        for m in range(1, n_m):
            ep_m = max(ep0, float(eps_asc[m]))
            wm = 2.0 * ep_m
            sig = wm + w0
            dlt = max(0.0, wm - w0)
            b_sig = beta * sig
            b_dlt = beta * dlt
            zm = 0.0 if b_sig > 709.0 else math.exp(-b_sig)
            ym = 0.0 if b_dlt > 709.0 else math.exp(-b_dlt)

            ne0 = e0 + zm * o0
            ne1 = e1 + zm * (o1 + sig * o0)
            ne2 = e2 + zm * (o2 + 2.0 * sig * o1 + sig * sig * o0)

            no0 = o0 + ym * e0
            no1 = o1 + ym * (e1 + dlt * e0)
            no2 = o2 + ym * (e2 + 2.0 * dlt * e1 + dlt * dlt * e0)

            if ne0 > 1.0e100 or no0 > 1.0e100:
                ne0 *= scale_down
                ne1 *= scale_down
                ne2 *= scale_down
                no0 *= scale_down
                no1 *= scale_down
                no2 *= scale_down
                log_scale += log_up
            e0, e1, e2 = ne0, ne1, ne2
            o0, o1, o2 = no0, no1, no2

        if s_par < -0.5:
            log_z = -beta * (e_bcs + w0) + log_scale + math.log(max(o0, 1.0e-300))
            dh_mean = o1 / o0
            e_mean = (e_bcs + w0) + dh_mean
            var_h = max(0.0, (o2 / o0) - dh_mean * dh_mean)
        else:
            log_z = -beta * e_bcs + log_scale + math.log(max(e0, 1.0e-300))
            dh_mean = e1 / e0
            e_mean = e_bcs + dh_mean
            var_h = max(0.0, (e2 / e0) - dh_mean * dh_mean)
        sf = max(0.0, log_z + beta * e_mean)
        return log_z, e_mean, var_h, sf

    def thermodynamics_exact_sectors(
        self,
        temperatures: Sequence[float] | np.ndarray,
        *,
        parity_projection: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Exact finite-temperature thermodynamics by summing over all `2^{N_cell + 1}` gauge-inequivalent
        `Z_2` co-tree flux+homology sectors (`l1 * l2 <= 10`, up to `P = 20` spins).
        When `parity_projection=True`, applies the exact physical fermion-parity projection `D_j = +1`,
        matching full `2^P` spin-space exact diagonalization to machine precision.
        """
        n_cell = self.l1 * self.l2
        if n_cell > 10:
            raise ValueError("Exact 2^{N_cell + 1} sector enumeration requires l1 * l2 <= 10")

        t_arr = np.asarray(temperatures, dtype=np.float64)
        if t_arr.ndim != 1 or np.any(t_arr <= 0.0):
            raise ValueError("temperatures must be a 1D array of strictly positive values")

        cotree = self.co_tree_bond_indices()
        n_sec = 1 << len(cotree)
        all_eps = np.zeros((n_sec, n_cell), dtype=np.float64)
        s_signs = np.zeros(n_sec, dtype=np.float64)
        flux_means = np.zeros(n_sec, dtype=np.float64)

        for mask in range(n_sec):
            u = np.ones(len(self.bonds), dtype=np.float64)
            for k, b_idx in enumerate(cotree):
                if (mask >> k) & 1:
                    u[int(b_idx)] = -1.0
            flux_means[mask] = float(np.mean(self.plaquette_fluxes(u)))
            k_mat = self.majorana_matrix(u)
            if self.kappa == 0.0:
                m_blk = k_mat[0::2, 1::2]
                eps = np.sort(np.linalg.svd(m_blk, compute_uv=False))
                all_eps[mask] = eps
                if parity_projection and float(eps[0]) > 1e-12:
                    s_signs[mask] = self._sector_parity_sign(u, m_blk)
            else:
                eps = np.sort(np.maximum(0.0, np.linalg.eigvalsh(1j * k_mat)[n_cell:]))
                all_eps[mask] = eps
                if parity_projection and float(eps[0]) > 1e-12:
                    s_signs[mask] = self._sector_parity_sign(u)

        e_per_spin = np.zeros(len(t_arr), dtype=np.float64)
        cv_per_spin = np.zeros(len(t_arr), dtype=np.float64)
        s_per_spin = np.zeros(len(t_arr), dtype=np.float64)
        w_avg = np.zeros(len(t_arr), dtype=np.float64)

        for idx_t, temp in enumerate(t_arr):
            beta = 1.0 / float(temp)
            if parity_projection:
                lz_arr = np.zeros(n_sec, dtype=np.float64)
                e1_arr = np.zeros(n_sec, dtype=np.float64)
                e2_arr = np.zeros(n_sec, dtype=np.float64)
                for mask in range(n_sec):
                    lz_m, em_m, vh_m, _ = self._projected_sector_moments_asc(
                        all_eps[mask], float(s_signs[mask]), beta
                    )
                    lz_arr[mask] = lz_m
                    e1_arr[mask] = em_m
                    e2_arr[mask] = em_m * em_m + vh_m
                shift = float(np.max(lz_arr))
                w_sec = np.exp(lz_arr - shift)
                w_e1 = w_sec * e1_arr
                w_e2 = w_sec * e2_arr
                z_sum = float(np.sum(w_sec))
                log_z_phys = shift + math.log(z_sum)
            else:
                be = beta * all_eps
                log_zc = np.sum(be + np.log1p(np.exp(-2.0 * be)), axis=1)
                shift = float(np.max(log_zc))
                zc = np.exp(log_zc - shift)
                th = np.tanh(be)
                e1_c = -np.sum(all_eps * th, axis=1)
                c_diag_c = np.sum((all_eps / np.cosh(np.clip(be, 0.0, 300.0))) ** 2, axis=1)
                e2_c = e1_c**2 + c_diag_c
                # Divide redundant 2^{N_cell + 1} / 2^{N_cell} topological factor so S(inf)/P == ln(2)
                w_sec = 0.5 * zc
                w_e1 = 0.5 * zc * e1_c
                w_e2 = 0.5 * zc * e2_c
                z_sum = float(np.sum(w_sec))
                log_z_phys = shift + math.log(z_sum)

            e_mean = float(np.sum(w_e1)) / z_sum
            e2_mean = float(np.sum(w_e2)) / z_sum
            e_per_spin[idx_t] = e_mean / self.P
            cv_per_spin[idx_t] = (beta * beta * max(0.0, e2_mean - e_mean * e_mean)) / self.P
            s_per_spin[idx_t] = (log_z_phys + beta * e_mean) / self.P
            w_avg[idx_t] = float(np.sum(w_sec * flux_means)) / z_sum

        return {
            "temperatures": t_arr,
            "energy_per_spin": e_per_spin,
            "specific_heat_per_spin": cv_per_spin,
            "entropy_per_spin": s_per_spin,
            "mean_flux": w_avg,
        }

    def thermodynamics_majorana_qmc(
        self,
        temperatures: Sequence[float] | np.ndarray,
        *,
        n_therm: int = 80,
        n_sweeps: int = 200,
        swap_interval: int = 2,
        rng: np.random.Generator | None = None,
    ) -> Dict[str, np.ndarray]:
        """
        Majorana quantum Monte Carlo at the requested temperatures (see `_majorana_qmc_on_grid`). The entropy is the integral
        of `C / T` from high temperature, so the replicas run on a denser ladder that reaches `10 J`; `swap_acceptance_rate`
        and `min_swap_rate` refer to that ladder, whose temperatures are returned as `replica_temperatures`.
        """
        t_req = np.asarray(temperatures, dtype=np.float64)
        if t_req.ndim != 1 or len(t_req) < 2 or np.any(t_req <= 0.0):
            raise ValueError("temperatures must be a 1D array of >= 2 strictly positive values")
        knots = np.unique(np.append(t_req, max(float(np.max(t_req)), 10.0 * max(abs(self.jx), abs(self.jy), abs(self.jz)))))
        ladder = [knots[:1]]
        for lo, hi in zip(knots[:-1], knots[1:]):
            n_seg = max(1, int(math.ceil(math.log(hi / lo) / math.log(1.25))))
            ladder.append(lo * (hi / lo) ** (np.arange(1, n_seg + 1) / n_seg))
        t_all = np.concatenate(ladder)
        full = self._majorana_qmc_on_grid(t_all, n_therm=n_therm, n_sweeps=n_sweeps, swap_interval=swap_interval, rng=rng)
        # ln Z(beta) = P ln 2 - int_0^beta E d beta with cubic Hermite steps (dE/d beta = -C / beta^2): the energies carry far
        # less noise than C, and the narrow flux peak of C at low temperature is not missed.
        beta = 1.0 / t_all[::-1]
        e_b, de_b = full["energy_per_spin"][::-1], -full["specific_heat_per_spin"][::-1] / beta**2
        h = np.diff(beta)
        steps = 0.5 * h * (e_b[:-1] + e_b[1:]) + h**2 * (de_b[:-1] - de_b[1:]) / 12.0
        log_z = math.log(2.0) - np.cumsum(np.concatenate(([0.5 * beta[0] * e_b[0]], steps)))
        full["entropy_per_spin"] = (log_z + beta * e_b)[::-1]
        pick = np.array([int(np.argmin(np.abs(t_all - t))) for t in t_req], dtype=np.int64)
        per_t = {k: v for k, v in full.items() if isinstance(v, np.ndarray) and len(v) == len(t_all)}
        return {**full, **{k: v[pick] for k, v in per_t.items()}, "temperatures": t_req.copy(), "replica_temperatures": t_all}

    def _majorana_qmc_on_grid(
        self,
        temperatures: Sequence[float] | np.ndarray,
        *,
        n_therm: int = 80,
        n_sweeps: int = 200,
        swap_interval: int = 2,
        rng: np.random.Generator | None = None,
    ) -> Dict[str, np.ndarray]:
        """
        Sign-problem-free Nasu-Udagawa-Motome (`Phys. Rev. Lett. 113, 197205 (2014)`) Finite-Temperature
        Majorana Quantum Monte Carlo with exact `Z_F`-ratio Replica Exchange (Parallel Tempering) over
        the `N_cell + 1` gauge-inequivalent `Z_2` co-tree bonds.

        Uses a real half-sized `(P/2) x (P/2)` bipartite SVD solver when `kappa == 0` and real symmetric
        `K(u)^T K(u)` eigenvalues when `kappa != 0`. Returns sorted temperature arrays together with:
          - `energy_per_spin`
          - `specific_heat_per_spin` (resolving both low-T vison peak `T_L` and high-T Majorana peak `T_H`)
          - `entropy_per_spin` (exhibiting the fractionalized `(1/2) ln 2` spin-liquid plateau)
          - `itinerant_entropy_per_spin`
          - `mean_flux` (`<W_p>(T)` jumping from `0 -> +1` across `T_L`)
          - `energy_err`, `specific_heat_err`, `mean_flux_err` (binned Jackknife over `min(10, n_sweeps)` bins;
            they do not capture bias from a chain trapped in one flux sector)
          - `acceptance_rate` (single-bond flips per temperature), `swap_acceptance_rate` (per adjacent
            sorted-temperature pair), and `min_swap_rate`.
        """
        if rng is None:
            rng = np.random.default_rng(42)
        t_in = np.asarray(temperatures, dtype=np.float64)
        if t_in.ndim != 1 or len(t_in) < 2 or np.any(t_in <= 0.0):
            raise ValueError("temperatures must be a 1D array of >= 2 strictly positive values")
        order_idx = np.argsort(t_in)
        t_arr = t_in[order_idx]
        n_t = len(t_arr)
        betas = 1.0 / t_arr
        n_cell = self.P // 2
        cotree = self.co_tree_bond_indices()
        n_co = len(cotree)
        cotree_set = {int(b) for b in cotree}
        tree_adj: List[List[Tuple[int, int]]] = [[] for _ in range(self.P)]
        for b_id, (a, b, _, _) in enumerate(self.bonds):
            if b_id not in cotree_set:
                tree_adj[a].append((b, b_id))
                tree_adj[b].append((a, b_id))

        def gauge_fix_to_tree(u_raw: np.ndarray) -> np.ndarray:
            tau = np.zeros(self.P, dtype=np.float64)
            for q in range(self.P):
                if tau[q] != 0.0:
                    continue
                tau[q] = 1.0
                stk = [q]
                while stk:
                    cur = stk.pop()
                    for nb, e_id in tree_adj[cur]:
                        if tau[nb] == 0.0:
                            tau[nb] = tau[cur] * (1.0 if u_raw[e_id] > 0.0 else -1.0)
                            stk.append(nb)
            out_u = u_raw.copy()
            for b_id, (a, b, _, _) in enumerate(self.bonds):
                out_u[b_id] = u_raw[b_id] * tau[a] * tau[b]
            return out_u

        s0_par = self._parity_projection_base_sign()

        def spectrum_and_parity(u_vec: np.ndarray) -> Tuple[np.ndarray, float]:
            k_mat = self.majorana_matrix(u_vec)
            if self.kappa == 0.0:
                m_blk = k_mat[0::2, 1::2]
                eps = np.sort(np.linalg.svd(m_blk, compute_uv=False))
                if float(eps[0]) <= 1e-12:
                    return eps, 0.0
                sign_det, logabs = np.linalg.slogdet(m_blk)
                if sign_det == 0.0 or not np.isfinite(logabs):
                    return eps, 0.0
                return eps, s0_par * float(np.prod(u_vec)) * float(sign_det)
            ev2 = np.linalg.eigvalsh(k_mat.T @ k_mat)
            eps = np.sort(np.sqrt(np.maximum(ev2[0::2], 0.0)))
            if float(eps[0]) <= 1e-12:
                return eps, 0.0
            sign_pf = self._pfaffian_sign(k_mat)
            if sign_pf == 0.0:
                return eps, 0.0
            return eps, s0_par * float(np.prod(u_vec)) * float(sign_pf)

        def log_zf(eps: np.ndarray, s_par: float, beta: float) -> float:
            lz, _, _, _ = self._projected_sector_moments_asc(eps, s_par, beta)
            return lz

        # Precompute the 4 gauge-fixed flux-free boundary twists and non-trivial homology multipliers
        u_twists: List[np.ndarray] = []
        best_e0 = math.inf
        u_gs = np.ones(len(self.bonds), dtype=np.float64)
        for wx in (1, -1):
            for wy in (1, -1):
                ug = gauge_fix_to_tree(self.uniform_flux_bonds(twist=(wx, wy)))
                u_twists.append(ug)
                eg = self.projected_sector_ground_energy(ug)
                if eg < best_e0:
                    best_e0 = eg
                    u_gs = ug.copy()
        hom_mults = [ut for ut in u_twists[1:]]
        if n_co <= 8:
            for mask in range(1 << n_co):
                u_enum = np.ones(len(self.bonds), dtype=np.float64)
                for ci in range(n_co):
                    if (mask >> ci) & 1:
                        u_enum[int(cotree[ci])] = -1.0
                eg = self.projected_sector_ground_energy(u_enum)
                if eg < best_e0 - 1.0e-13:
                    best_e0 = eg
                    u_gs = u_enum.copy()

        # Initialize low-T replicas in parity-projected ground twist and warmer replicas with increasing random flips
        u_reps = np.broadcast_to(u_gs[None, :], (n_t, len(self.bonds))).copy()
        for k in range(n_t):
            flip_prob = 0.5 * (k / max(n_t - 1, 1)) ** 2
            if flip_prob > 0.0:
                if hom_mults and rng.random() < 0.75:
                    u_reps[k] *= hom_mults[int(rng.integers(0, len(hom_mults)))]
                flips = rng.random(n_co) < flip_prob
                u_reps[k, cotree[flips]] *= -1.0
        sp_init = [spectrum_and_parity(u_reps[k]) for k in range(n_t)]
        eps_reps = [ep for ep, _ in sp_init]
        spar_reps = [sp for _, sp in sp_init]
        lzf_reps = [log_zf(eps_reps[k], spar_reps[k], float(betas[k])) for k in range(n_t)]

        sum_e = np.zeros(n_t, dtype=np.float64)
        sum_e2 = np.zeros(n_t, dtype=np.float64)
        sum_cdiag = np.zeros(n_t, dtype=np.float64)
        sum_sf = np.zeros(n_t, dtype=np.float64)
        sum_w = np.zeros(n_t, dtype=np.float64)
        n_meas = max(int(n_sweeps), 0)
        ser_e = np.zeros((n_t, n_meas), dtype=np.float64)
        ser_cdiag = np.zeros((n_t, n_meas), dtype=np.float64)
        ser_w = np.zeros((n_t, n_meas), dtype=np.float64)
        flip_accepts = np.zeros(n_t, dtype=np.int64)
        flip_trials = np.zeros(n_t, dtype=np.int64)
        swap_accepts = np.zeros(max(n_t - 1, 0), dtype=np.int64)
        swap_trials = np.zeros(max(n_t - 1, 0), dtype=np.int64)

        total_sweeps = int(n_therm) + int(n_sweeps)
        pub_stride = max(1, total_sweeps // 40)
        for sw in range(total_sweeps):
            stm_check_stopped()
            for k in range(n_t):
                beta_k = float(betas[k])
                perm_co = rng.permutation(n_co)
                for c_i in perm_co:
                    b_idx = int(cotree[c_i])
                    u_reps[k, b_idx] *= -1.0
                    eps_new, spar_new = spectrum_and_parity(u_reps[k])
                    lzf_new = log_zf(eps_new, spar_new, beta_k)
                    d_log = lzf_new - lzf_reps[k]
                    flip_trials[k] += 1
                    if d_log >= 0.0 or math.log(max(float(rng.random()), 1e-300)) < d_log:
                        eps_reps[k] = eps_new
                        spar_reps[k] = spar_new
                        lzf_reps[k] = lzf_new
                        flip_accepts[k] += 1
                    else:
                        u_reps[k, b_idx] *= -1.0

                if hom_mults:
                    hm = hom_mults[int(rng.integers(0, len(hom_mults)))]
                    u_cand = u_reps[k] * hm
                    eps_hm, spar_hm = spectrum_and_parity(u_cand)
                    lzf_hm = log_zf(eps_hm, spar_hm, beta_k)
                    d_hm = lzf_hm - lzf_reps[k]
                    if d_hm >= 0.0 or math.log(max(float(rng.random()), 1e-300)) < d_hm:
                        u_reps[k] = u_cand
                        eps_reps[k] = eps_hm
                        spar_reps[k] = spar_hm
                        lzf_reps[k] = lzf_hm

                if n_co >= 2:
                    ci1 = int(rng.integers(0, n_co))
                    ci2_raw = int(rng.integers(0, n_co - 1))
                    ci2 = ci2_raw + 1 if ci2_raw >= ci1 else ci2_raw
                    b1, b2 = int(cotree[ci1]), int(cotree[ci2])
                    u_cand = u_reps[k].copy()
                    u_cand[b1] *= -1.0
                    u_cand[b2] *= -1.0
                    eps_pr, spar_pr = spectrum_and_parity(u_cand)
                    lzf_pr = log_zf(eps_pr, spar_pr, beta_k)
                    d_pr = lzf_pr - lzf_reps[k]
                    if d_pr >= 0.0 or math.log(max(float(rng.random()), 1e-300)) < d_pr:
                        u_reps[k] = u_cand
                        eps_reps[k] = eps_pr
                        spar_reps[k] = spar_pr
                        lzf_reps[k] = lzf_pr

            if swap_interval > 0 and ((sw + 1) % int(swap_interval) == 0):
                parity = (sw // int(swap_interval)) & 1
                for k in range(parity, n_t - 1, 2):
                    ba, bb = float(betas[k]), float(betas[k + 1])
                    lzf_ab = log_zf(eps_reps[k + 1], spar_reps[k + 1], ba)
                    lzf_ba = log_zf(eps_reps[k], spar_reps[k], bb)
                    d_swap = (lzf_ab + lzf_ba) - (lzf_reps[k] + lzf_reps[k + 1])
                    swap_trials[k] += 1
                    if d_swap >= 0.0 or math.log(max(float(rng.random()), 1e-300)) < d_swap:
                        swap_accepts[k] += 1
                        u_reps[[k, k + 1]] = u_reps[[k + 1, k]]
                        eps_reps[k], eps_reps[k + 1] = eps_reps[k + 1], eps_reps[k]
                        spar_reps[k], spar_reps[k + 1] = spar_reps[k + 1], spar_reps[k]
                        lzf_reps[k], lzf_reps[k + 1] = lzf_ab, lzf_ba

            if sw >= int(n_therm):
                for k in range(n_t):
                    beta_k = float(betas[k])
                    _, ef, var_h, sf = self._projected_sector_moments_asc(
                        eps_reps[k], spar_reps[k], beta_k
                    )
                    cdiag = beta_k * beta_k * var_h
                    sum_e[k] += ef
                    sum_e2[k] += ef * ef
                    sum_cdiag[k] += cdiag
                    sum_sf[k] += sf
                    w_now = float(np.mean(self.plaquette_fluxes(u_reps[k])))
                    sum_w[k] += w_now
                    i_meas = sw - int(n_therm)
                    ser_e[k, i_meas] = ef
                    ser_cdiag[k, i_meas] = cdiag
                    ser_w[k, i_meas] = w_now

            if sw == 0 or (sw + 1) == total_sweeps or ((sw + 1) % pub_stride == 0):
                rates = (
                    np.where(swap_trials > 0, swap_accepts / np.maximum(swap_trials, 1), np.nan)
                    if len(swap_trials)
                    else np.zeros(0, dtype=np.float64)
                )
                n_m_done = max(0, (sw + 1) - int(n_therm))
                run_ep = (
                    (sum_e / (n_m_done * self.P))
                    if n_m_done > 0
                    else np.full(n_t, np.nan, dtype=np.float64)
                )
                stm_publish_qmc_sweep(
                    temperatures=t_arr,
                    completed_sweeps=sw + 1,
                    thermalization_sweeps=int(n_therm),
                    total_sweeps=total_sweeps,
                    swap_accept_rates=rates,
                    log_zf=lzf_reps,
                    running_energy_per_spin=run_ep,
                )

        inv_n = 1.0 / max(int(n_sweeps), 1)
        e_mean = sum_e * inv_n
        e2_mean = sum_e2 * inv_n
        cdiag_mean = sum_cdiag * inv_n
        cv_s = ((betas**2) * np.maximum(e2_mean - e_mean**2, 0.0) + cdiag_mean) / self.P
        e_s = e_mean / self.P
        sf_s = (sum_sf * inv_n) / self.P
        w_s = sum_w * inv_n

        # Thermodynamic entropy integration from T_max downward with high-T second-cumulant tail
        s_s = np.zeros(n_t, dtype=np.float64)
        s_s[-1] = math.log(2.0) + 0.5 * e_s[-1] / float(t_arr[-1])
        log_t = np.log(t_arr)
        for k in range(n_t - 2, -1, -1):
            d_lnt = float(log_t[k + 1] - log_t[k])
            s_s[k] = s_s[k + 1] - 0.5 * (cv_s[k] + cv_s[k + 1]) * d_lnt

        # Binned Jackknife errors (bins of consecutive sweeps; fewer than 2 bins leaves the errors undefined)
        n_bins = min(10, n_meas)
        e_err = np.full(n_t, np.nan)
        cv_err = np.full(n_t, np.nan)
        w_err = np.full(n_t, np.nan)
        if n_bins >= 2:
            bin_len = n_meas // n_bins
            n_used = bin_len * n_bins
            shape = (n_t, n_bins, bin_len)
            b_e = ser_e[:, :n_used].reshape(shape).sum(axis=2)
            b_e2 = (ser_e[:, :n_used] ** 2).reshape(shape).sum(axis=2)
            b_c = ser_cdiag[:, :n_used].reshape(shape).sum(axis=2)
            b_w = ser_w[:, :n_used].reshape(shape).sum(axis=2)
            n_loo = float(n_used - bin_len)
            loo_e = (b_e.sum(axis=1, keepdims=True) - b_e) / n_loo
            loo_e2 = (b_e2.sum(axis=1, keepdims=True) - b_e2) / n_loo
            loo_c = (b_c.sum(axis=1, keepdims=True) - b_c) / n_loo
            loo_w = (b_w.sum(axis=1, keepdims=True) - b_w) / n_loo
            loo_cv = ((betas[:, None] ** 2) * np.maximum(loo_e2 - loo_e**2, 0.0) + loo_c) / self.P
            jk_scale = (n_bins - 1.0) / n_bins

            def jk_err(loo: np.ndarray) -> np.ndarray:
                return np.sqrt(jk_scale * np.sum((loo - loo.mean(axis=1, keepdims=True)) ** 2, axis=1))

            e_err = jk_err(loo_e / self.P)
            cv_err = jk_err(loo_cv)
            w_err = jk_err(loo_w)

        acc_rate = flip_accepts / np.maximum(flip_trials, 1)
        swap_rate = np.where(swap_trials > 0, swap_accepts / np.maximum(swap_trials, 1), np.nan)
        min_swap = float(np.nanmin(swap_rate)) if np.any(swap_trials > 0) else None

        inv_ord = np.argsort(order_idx)
        return {
            "temperatures": t_arr[inv_ord],
            "energy_per_spin": e_s[inv_ord],
            "specific_heat_per_spin": cv_s[inv_ord],
            "entropy_per_spin": s_s[inv_ord],
            "itinerant_entropy_per_spin": sf_s[inv_ord],
            "mean_flux": w_s[inv_ord],
            "energy_err": e_err[inv_ord],
            "specific_heat_err": cv_err[inv_ord],
            "mean_flux_err": w_err[inv_ord],
            "acceptance_rate": acc_rate[inv_ord],
            "swap_acceptance_rate": swap_rate,
            "min_swap_rate": min_swap,
        }
