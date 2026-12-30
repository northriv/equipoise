# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
kitaev3d.py — 3D Kitaev Z_2 Toric Code (T^3 Stabilizer Gauge Theory) & 3D Hyperhoneycomb (10,3)b
Kitaev Spin Liquid (1D Majorana Nodal Ring -> 3D Majorana Weyl Nodes & Real-Time Vison Quench).
"""

from __future__ import annotations

import math
import warnings
from collections import deque
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .kitaev import KitaevHoneycombModel

from .clifford import (
    SymplecticCliffordSimulator,
    _pauli_g_phase_rows,
    affine_flag_born_pin,
    canonicalize_stabilizer_rref,
)


class KitaevToricCode3D:
    """
    3D Kitaev `Z_2` Toric Code (`H = -J_e sum_v A_v - J_m sum_p B_p`) on an `Lx x Ly x Lz`
    3-torus `T^3` (`P = 3 * Lx * Ly * Lz` link spins, default `4x4x3 -> P = 144` spins):
      - Point-like `e` charges (`6`-link vertex stars `A_v`)
      - Closed-loop `m` flux strings (`4`-link square plaquettes `B_p` obeying 6-face cube
        Bianchi / Gauss identities `prod_{p in boundary(c)} B_p == +I`, forbidding monopoles)
      - `2^3 = 8` topological ground states labeled by 1D Wilson `Z`-loops or 2D 't Hooft `X`-membranes
      - Point-around-loop Hopf linking braiding phase (`+1` unlinked -> `-1` linked)
    """

    def __init__(self, lx: int = 4, ly: int = 4, lz: int = 3):
        if lx < 2 or ly < 2 or lz < 2:
            raise ValueError("3D toric code dimensions (lx, ly, lz) must each be >= 2")
        self.lx = int(lx)
        self.ly = int(ly)
        self.lz = int(lz)
        self.num_vertices = self.lx * self.ly * self.lz
        self.P = 3 * self.num_vertices

    def _v_idx(self, x: int, y: int, z: int) -> int:
        return (((x % self.lx) * self.ly) + (y % self.ly)) * self.lz + (z % self.lz)

    def x_link(self, x: int, y: int, z: int) -> int:
        return 3 * self._v_idx(x, y, z)

    def y_link(self, x: int, y: int, z: int) -> int:
        return 3 * self._v_idx(x, y, z) + 1

    def z_link(self, x: int, y: int, z: int) -> int:
        return 3 * self._v_idx(x, y, z) + 2

    def star_links(self, x: int, y: int, z: int) -> List[int]:
        return [
            self.x_link(x, y, z),
            self.x_link(x - 1, y, z),
            self.y_link(x, y, z),
            self.y_link(x, y - 1, z),
            self.z_link(x, y, z),
            self.z_link(x, y, z - 1),
        ]

    def plaquette_xy(self, x: int, y: int, z: int) -> List[int]:
        return [self.x_link(x, y, z), self.y_link(x + 1, y, z), self.x_link(x, y + 1, z), self.y_link(x, y, z)]

    def plaquette_yz(self, x: int, y: int, z: int) -> List[int]:
        return [self.y_link(x, y, z), self.z_link(x, y + 1, z), self.y_link(x, y, z + 1), self.z_link(x, y, z)]

    def plaquette_zx(self, x: int, y: int, z: int) -> List[int]:
        return [self.z_link(x, y, z), self.x_link(x, y, z + 1), self.z_link(x + 1, y, z), self.x_link(x, y, z)]

    def ground_state_tableau(
        self,
        *,
        logical_basis: str = "Z",
        sector: Tuple[int, int, int] = (0, 0, 0),
    ) -> np.ndarray:
        """
        Constructs the canonical RREF stabilizer tableau of any of the `2^3 = 8` topological ground
        states on `T^3`:
          - `logical_basis="Z"`: eigenstates of 1D electric Wilson loops `(W_x^Z, W_y^Z, W_z^Z)`
          - `logical_basis="X"`: eigenstates of 2D dual 't Hooft membranes `(M_{yz}^X, M_{zx}^X, M_{xy}^X)`
        """
        if logical_basis not in ("Z", "X"):
            raise ValueError("logical_basis must be 'Z' or 'X'")
        sx, sy, sz = int(sector[0]) & 1, int(sector[1]) & 1, int(sector[2]) & 1
        P = self.P
        rows_g: List[np.ndarray] = []
        rows_s: List[int] = []

        for x in range(self.lx):
            for y in range(self.ly):
                for z in range(self.lz):
                    rs = np.zeros(2 * P, dtype=np.uint8)
                    rs[self.star_links(x, y, z)] = 1
                    rows_g.append(rs)
                    rows_s.append(0)
                    for pl in (self.plaquette_xy(x, y, z), self.plaquette_yz(x, y, z), self.plaquette_zx(x, y, z)):
                        rp = np.zeros(2 * P, dtype=np.uint8)
                        for q in pl:
                            rp[P + q] = 1
                        rows_g.append(rp)
                        rows_s.append(0)

        if logical_basis == "Z":
            loops = [
                ([self.x_link(x, 0, 0) for x in range(self.lx)], sx),
                ([self.y_link(0, y, 0) for y in range(self.ly)], sy),
                ([self.z_link(0, 0, z) for z in range(self.lz)], sz),
            ]
            for links, bit in loops:
                rl = np.zeros(2 * P, dtype=np.uint8)
                for q in links:
                    rl[P + q] = 1
                rows_g.append(rl)
                rows_s.append(bit)
        else:
            membranes = [
                ([self.x_link(0, y, z) for y in range(self.ly) for z in range(self.lz)], sx),
                ([self.y_link(x, 0, z) for x in range(self.lx) for z in range(self.lz)], sy),
                ([self.z_link(x, y, 0) for x in range(self.lx) for y in range(self.ly)], sz),
            ]
            for links, bit in membranes:
                rm = np.zeros(2 * P, dtype=np.uint8)
                rm[links] = 1
                rows_g.append(rm)
                rows_s.append(bit)

        G_c, s_c = canonicalize_stabilizer_rref(
            np.asarray(rows_g, dtype=np.uint8), np.asarray(rows_s, dtype=np.uint8), P
        )
        if G_c.shape[0] != P:
            raise RuntimeError(f"Expected full stabilizer rank {P}, got {G_c.shape[0]}")
        return np.hstack([G_c, s_c[:, None]])

    def pauli_expectation(self, tableau: np.ndarray, x_ops: np.ndarray, z_ops: np.ndarray) -> int:
        P = self.P
        xe = np.asarray(x_ops, dtype=np.uint8)
        ze = np.asarray(z_ops, dtype=np.uint8)
        if int(np.sum(xe & ze) & 1) != 0:
            raise ValueError("pauli_expectation requires a Hermitian Pauli string with even Y weight")
        G_c, s_c = SymplecticCliffordSimulator.validate_tableau(tableau, P)
        anti = ((G_c[:, :P] @ ze) ^ (G_c[:, P:] @ xe)) & 1
        if np.any(anti != 0):
            return 0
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

    def apply_m_membrane_patch(self, tableau: np.ndarray, crossed_links: Sequence[int]) -> np.ndarray:
        """Applies `prod_{l in crossed_links} sigma_l^x`, nucleating a closed 1D `m`-flux loop on `boundary*(patch)`."""
        x_ops = np.zeros(self.P, dtype=np.uint8)
        z_ops = np.zeros(self.P, dtype=np.uint8)
        for q in crossed_links:
            x_ops[int(q)] ^= 1
        return SymplecticCliffordSimulator.apply_pauli_operator(tableau, x_ops, z_ops)

    def verify_cube_bianchi_law(self, tableau: np.ndarray) -> Tuple[bool, int]:
        """
        Verifies the 3D `Z_2` magnetic Gauss / Bianchi law `prod_{p in boundary(cube)} B_p == +1`
        across all `Lx * Ly * Lz` elementary cubes and returns `(all_cubes_monopole_free, num_flipped_plaquettes)`.
        """
        zeros = np.zeros(self.P, dtype=np.uint8)

        def eval_p(links: List[int]) -> int:
            zp = np.zeros(self.P, dtype=np.uint8)
            zp[links] = 1
            return self.pauli_expectation(tableau, zeros, zp)

        b_xy = np.zeros((self.lx, self.ly, self.lz), dtype=np.int8)
        b_yz = np.zeros((self.lx, self.ly, self.lz), dtype=np.int8)
        b_zx = np.zeros((self.lx, self.ly, self.lz), dtype=np.int8)
        for x in range(self.lx):
            for y in range(self.ly):
                for z in range(self.lz):
                    b_xy[x, y, z] = eval_p(self.plaquette_xy(x, y, z))
                    b_yz[x, y, z] = eval_p(self.plaquette_yz(x, y, z))
                    b_zx[x, y, z] = eval_p(self.plaquette_zx(x, y, z))

        for x in range(self.lx):
            for y in range(self.ly):
                for z in range(self.lz):
                    cube_prod = (
                        int(b_xy[x, y, z])
                        * int(b_xy[x, y, (z + 1) % self.lz])
                        * int(b_yz[x, y, z])
                        * int(b_yz[(x + 1) % self.lx, y, z])
                        * int(b_zx[x, y, z])
                        * int(b_zx[x, (y + 1) % self.ly, z])
                    )
                    if cube_prod != 1:
                        return False, -1
        flipped = int(np.sum(b_xy == -1) + np.sum(b_yz == -1) + np.sum(b_zx == -1))
        return True, flipped

    def sample_flat_z2_connection(
        self,
        tableau: np.ndarray,
        *,
        perm: Sequence[int] | np.ndarray | None = None,
        c_mask: Sequence[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Samples a flat 3D `Z_2` gauge configuration (`B_p == +1` everywhere) via `affine_flag_born_pin`."""
        return affine_flag_born_pin(tableau, perm=perm, c_mask=c_mask)

    def verify_flat_z2_connection(self, bits: np.ndarray) -> Tuple[bool, Tuple[int, int, int]]:
        b = np.asarray(bits, dtype=np.uint8)
        for x in range(self.lx):
            for y in range(self.ly):
                for z in range(self.lz):
                    for pl in (self.plaquette_xy(x, y, z), self.plaquette_yz(x, y, z), self.plaquette_zx(x, y, z)):
                        if int(np.sum(b[pl]) & 1) != 0:
                            return False, (0, 0, 0)
        wx = int(np.sum([b[self.x_link(x, 0, 0)] for x in range(self.lx)]) & 1)
        wy = int(np.sum([b[self.y_link(0, y, 0)] for y in range(self.ly)]) & 1)
        wz = int(np.sum([b[self.z_link(0, 0, z)] for z in range(self.lz)]) & 1)
        return True, (wx, wy, wz)


class KitaevHyperhoneycomb3D:
    """
    3D Hyperhoneycomb `(10, 3)b` Kitaev Spin Liquid (`beta-Li_2IrO_3` trivalent lattice;
    Mandal & Surendran 2009; Hermanns, O'Brien & Trebst 2015) on an `L1 x L2 x L3` 3-torus
    (`4` sites per unit cell, `P = 4 * L1 * L2 * L3` spins):
      - Elementary conserved `Z_2` flux loops of length `10` (`shortest_loop_girth() == 10`)
      - Time-reversal symmetric `kappa = 0`: gapless **1D Majorana nodal ring** in 3D k-space
        (when each of `|J_x|, |J_y|, |J_z|` is below the sum of the other two) vs gapped 3D `Z_2` loop-gas phase
      - Time-reversal broken (`kappa != 0` or zero-field chiral 3-step 2-spin Floquet `U_z U_y U_x`):
        **3D Majorana Weyl spin liquid** with quantized 2D slice Chern jumps `C(k_1) : 0 <-> +-1`
      - Exact real-time dynamical spin correlations `<sigma_a^alpha(t) sigma_b^alpha(0)>` via
        3D vison-loop quench (a flipped `x` or `y` bond changes 6 decagons, a `z` bond 8) Bogoliubov determinants
    """

    # Canonical unit-cell displacements (sub_a in {0, 2} -> sub_b in {1, 3}, (dn1, dn2, dn3), bond_type)
    _UNIT_BONDS: List[Tuple[int, int, Tuple[int, int, int], str]] = [
        (0, 1, (0, 0, 0), "z"),
        (2, 3, (0, 0, 0), "z"),
        (0, 3, (0, 0, 0), "x"),
        (0, 3, (1, 0, 0), "y"),
        (2, 1, (0, 0, 1), "x"),
        (2, 1, (0, 1, 1), "y"),
    ]

    # Four elementary 10-bond decagonal plaquettes per unit cell (dn1, dn2, dn3, local_bond_slot)
    _DECAGON_TEMPLATES: List[List[Tuple[int, int, int, int]]] = [
        [(0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 0, 3), (0, 0, 0, 4), (0, 0, 1, 0), (0, 0, 1, 3), (1, 0, 0, 1), (1, 0, 0, 4), (1, 0, 1, 0), (1, 0, 1, 2)],
        [(0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 0, 3), (0, 0, 0, 5), (0, 1, 1, 0), (0, 1, 1, 3), (1, 0, 0, 1), (1, 0, 0, 5), (1, 1, 1, 0), (1, 1, 1, 2)],
        [(0, 0, 0, 4), (0, 0, 0, 5), (0, 0, 1, 0), (0, 0, 1, 1), (0, 0, 1, 2), (0, 0, 1, 5), (0, 1, 1, 0), (0, 1, 1, 1), (0, 1, 1, 2), (0, 1, 1, 4)],
        [(0, 0, 0, 4), (0, 0, 0, 5), (0, 0, 1, 0), (0, 0, 1, 3), (0, 1, 1, 0), (0, 1, 1, 3), (1, 0, 1, 1), (1, 0, 1, 5), (1, 1, 1, 1), (1, 1, 1, 4)],
    ]

    def __init__(
        self,
        l1: int = 5,
        l2: int = 5,
        l3: int = 5,
        *,
        jx: float = 1.0,
        jy: float = 1.0,
        jz: float = 1.0,
        kappa: float = 0.0,
    ):
        if l1 < 2 or l2 < 2 or l3 < 2:
            raise ValueError("Hyperhoneycomb 3-torus dimensions (l1, l2, l3) must each be >= 2")
        self.l1 = int(l1)
        self.l2 = int(l2)
        self.l3 = int(l3)
        self.P = 4 * self.l1 * self.l2 * self.l3
        self.jx = float(jx)
        self.jy = float(jy)
        self.jz = float(jz)
        self.kappa = float(kappa)

        j_map = {"x": self.jx, "y": self.jy, "z": self.jz}
        self.bonds: List[Tuple[int, int, str, float]] = []
        self.bonds_by_type: Dict[str, List[Tuple[int, int, int]]] = {"x": [], "y": [], "z": []}
        self._bond_map: Dict[Tuple[int, int], int] = {}
        adj: Dict[int, Dict[str, int]] = {q: {} for q in range(self.P)}

        # 3D Cartesian site positions for the ideal (10,3)b hyperhoneycomb lattice (4 sites/cell, d_NN = 1, 120 deg angles)
        s3 = math.sqrt(3.0)
        a1_3d = np.array([s3, 0.0, 0.0], dtype=np.float64)
        a2_3d = np.array([0.0, s3, 0.0], dtype=np.float64)
        a3_3d = np.array([-0.5 * s3, -0.5 * s3, 3.0], dtype=np.float64)
        taus_3d = (
            np.array([0.5 * s3, 0.0, 1.0], dtype=np.float64),
            np.array([0.5 * s3, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 2.5], dtype=np.float64),
            np.array([0.0, 0.0, 1.5], dtype=np.float64),
        )
        self.positions = np.zeros((self.P, 3), dtype=np.float64)
        for n1 in range(self.l1):
            for n2 in range(self.l2):
                for n3 in range(self.l3):
                    base_p = n1 * a1_3d + n2 * a2_3d + n3 * a3_3d
                    for s_i in range(4):
                        self.positions[self.site_index(n1, n2, n3, s_i)] = base_p + taus_3d[s_i]

        for n1 in range(self.l1):
            for n2 in range(self.l2):
                for n3 in range(self.l3):
                    for sub_a, sub_b, (d1, d2, d3), ch in self._UNIT_BONDS:
                        a = self.site_index(n1, n2, n3, sub_a)
                        b = self.site_index(n1 + d1, n2 + d2, n3 + d3, sub_b)
                        b_idx = len(self.bonds)
                        jv = j_map[ch]
                        self.bonds.append((a, b, ch, jv))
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

        # Precompute unit-cell NNN displacements for fast 4x4 Bloch evaluation
        lb = 4
        adj_unit: Dict[Tuple[int, int, int, int], Dict[str, Tuple[int, int, int, int]]] = {}
        for n1 in range(-1, 2):
            for n2 in range(-1, 2):
                for n3 in range(-1, 2):
                    for s_i in range(4):
                        adj_unit[(n1, n2, n3, s_i)] = {}
        for n1 in range(-1, 2):
            for n2 in range(-1, 2):
                for n3 in range(-1, 2):
                    for sa, sb_sub, (d1, d2, d3), ch in self._UNIT_BONDS:
                        ka = (n1, n2, n3, sa)
                        kb = (n1 + d1, n2 + d2, n3 + d3, sb_sub)
                        if ka in adj_unit:
                            adj_unit[ka][ch] = kb
                        if kb in adj_unit:
                            adj_unit[kb][ch] = ka
        self._bloch_nnn: List[Tuple[int, int, int, int, int]] = []
        for sub_j in range(4):
            qj = (0, 0, 0, sub_j)
            for al, be in [("x", "y"), ("y", "z"), ("z", "x")]:
                i1, i2, i3, sub_i = adj_unit[qj][al]
                k1, k2, k3, sub_k = adj_unit[qj][be]
                self._bloch_nnn.append((sub_i, sub_k, k1 - i1, k2 - i2, k3 - i3))
        _ = lb

    def site_index(self, n1: int, n2: int, n3: int, sublattice: int) -> int:
        c = (((n1 % self.l1) * self.l2) + (n2 % self.l2)) * self.l3 + (n3 % self.l3)
        return 4 * c + int(sublattice)

    def shortest_loop_girth(self) -> int:
        """Computes the shortest closed cycle length through an elementary z-bond (`10` on `(10,3)b` when `l_i >= 4`)."""
        u0, v0, _, _ = self.bonds[0]
        dist = {u0: 0}
        q_bfs = deque([u0])
        while q_bfs:
            cur = q_bfs.popleft()
            for nb in self._adj[cur].values():
                if (cur == u0 and nb == v0) or (cur == v0 and nb == u0):
                    continue
                if nb not in dist:
                    dist[nb] = dist[cur] + 1
                    q_bfs.append(nb)
        return dist[v0] + 1

    def bloch_matrix(
        self,
        k1: float,
        k2: float,
        k3: float,
        *,
        floquet_tau: float | None = None,
        floquet_order: str = "xyz",
    ) -> np.ndarray:
        """
        Returns the `4 x 4` Hermitian Majorana Bloch Hamiltonian `H_Bloch(k1, k2, k3)` (or effective
        Floquet Bloch kernel `0.5j * (U_F^dag - U_F)` for zero-field 2-spin exchange when `floquet_tau` is set).
        """
        j_map = {"x": self.jx, "y": self.jy, "z": self.jz}
        if floquet_tau is not None:
            u_tot = np.eye(4, dtype=np.complex128)
            for ch in floquet_order:
                th = 2.0 * float(floquet_tau) * j_map[ch]
                c, s = math.cos(th), math.sin(th)
                step = np.zeros((4, 4), dtype=np.complex128)
                for sa, sb_sub, (d1, d2, d3), b_ch in self._UNIT_BONDS:
                    if b_ch != ch:
                        continue
                    ph = np.exp(1j * (k1 * d1 + k2 * d2 + k3 * d3))
                    step[sa, sa] = c
                    step[sb_sub, sb_sub] = c
                    step[sa, sb_sub] = -s * ph
                    step[sb_sub, sa] = s * np.conj(ph)
                u_tot = step @ u_tot
            return 0.5j * (u_tot - u_tot.conj().T)  # i log(U): the sign for which kappa_eff > 0 acts as kappa > 0

        h = np.zeros((4, 4), dtype=np.complex128)
        for sa, sb_sub, (d1, d2, d3), ch in self._UNIT_BONDS:
            jv = j_map[ch]
            ph = np.exp(1j * (k1 * d1 + k2 * d2 + k3 * d3))
            h[sa, sb_sub] += 1j * jv * ph
            h[sb_sub, sa] -= 1j * jv * np.conj(ph)
        if self.kappa != 0.0:
            for si, sk, dd1, dd2, dd3 in self._bloch_nnn:
                ph = np.exp(1j * (k1 * dd1 + k2 * dd2 + k3 * dd3))
                h[si, sk] += 1j * self.kappa * ph
                h[sk, si] -= 1j * self.kappa * np.conj(ph)
        return h

    def slice_chern_profile(
        self,
        *,
        axis: int = 0,
        k_slices: Sequence[float] | np.ndarray | None = None,
        nk: int = 21,
        floquet_tau: float | None = None,
        floquet_order: str = "xyz",
    ) -> List[int]:
        """
        Evaluates the 2-band non-Abelian Fukui-Hatsugai-Suzuki Chern number `C(k_axis) in Z` across
        2D slices perpendicular to `axis in {0, 1, 2}`. In the 3D Majorana Weyl spin liquid phase,
        `C(k_1)` and `C(k_2)` jump by `+-1` whenever the slice sweeps past a Weyl node.
        """
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1, or 2")
        if k_slices is None:
            k_slices = np.linspace(0.15, 2.0 * math.pi - 0.15, 12)
        if floquet_tau is None and self.kappa == 0.0:
            return [0] * len(k_slices)  # time-reversal symmetric; the flux of a nodal ring is rounding noise
        ks = np.linspace(0.0, 2.0 * math.pi, nk, endpoint=False)
        out: List[int] = []
        for kv in k_slices:
            vecs = np.zeros((nk, nk, 4, 2), dtype=np.complex128)
            for i, ka in enumerate(ks):
                for j, kb in enumerate(ks):
                    args = (kv, ka, kb) if axis == 0 else ((ka, kv, kb) if axis == 1 else (ka, kb, kv))
                    _, vs = np.linalg.eigh(
                        self.bloch_matrix(float(args[0]), float(args[1]), float(args[2]), floquet_tau=floquet_tau, floquet_order=floquet_order)
                    )
                    vecs[i, j] = vs[:, :2]
            flux = 0.0
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                for i in range(nk):
                    ip = (i + 1) % nk
                    for j in range(nk):
                        jp = (j + 1) % nk
                        u1 = np.linalg.det(vecs[i, j].conj().T @ vecs[ip, j])
                        u2 = np.linalg.det(vecs[ip, j].conj().T @ vecs[ip, jp])
                        u3 = np.linalg.det(vecs[ip, jp].conj().T @ vecs[i, jp])
                        u4 = np.linalg.det(vecs[i, jp].conj().T @ vecs[i, j])
                        flux += float(np.angle(u1 * u2 * u3 * u4))
            out.append(int(np.rint(flux / (2.0 * math.pi))))
        return out

    def majorana_matrix(self, u_vec: np.ndarray | None = None) -> np.ndarray:
        u = np.ones(len(self.bonds), dtype=np.float64) if u_vec is None else np.asarray(u_vec, dtype=np.float64)
        k_mat = np.zeros((self.P, self.P), dtype=np.float64)
        ju = self._b_j * u
        k_mat[self._b_a, self._b_b] += ju
        k_mat[self._b_b, self._b_a] -= ju
        if self.kappa != 0.0:
            w = self.kappa * u[self._nnn_e1] * u[self._nnn_e2]
            np.add.at(k_mat, (self._nnn_i, self._nnn_k), w)
            np.add.at(k_mat, (self._nnn_k, self._nnn_i), -w)
        return k_mat

    def plaquette_10_fluxes(self, u_vec: np.ndarray | None = None) -> np.ndarray:
        """
        Evaluates all `4 * l1 * l2 * l3` elementary 10-bond decagonal `Z_2` flux loops `W_{10} in {+1, -1}`
        on the `(10, 3)b` hyperhoneycomb 3-torus.
        """
        u = np.ones(len(self.bonds), dtype=np.float64) if u_vec is None else np.asarray(u_vec, dtype=np.float64)
        out = np.ones((self.l1, self.l2, self.l3, 4), dtype=np.float64)
        for n1 in range(self.l1):
            for n2 in range(self.l2):
                for n3 in range(self.l3):
                    for t_idx, tmpl in enumerate(self._DECAGON_TEMPLATES):
                        prod_val = 1.0
                        for d1, d2, d3, sl in tmpl:
                            c = ((((n1 + d1) % self.l1) * self.l2 + ((n2 + d2) % self.l2)) * self.l3) + ((n3 + d3) % self.l3)
                            prod_val *= u[6 * c + sl]
                        out[n1, n2, n3, t_idx] = prod_val
        return out

    def uniform_flux_bonds(self, twist: Tuple[int, int, int] = (1, 1, 1)) -> np.ndarray:
        """Flux-free gauge with boundary signs `twist` on the bonds that wrap around the three torus directions."""
        u = np.ones(len(self.bonds), dtype=np.float64)
        dims = (self.l1, self.l2, self.l3)
        b_idx = 0
        for n in np.ndindex(*dims):
            for _, _, d, _ in self._UNIT_BONDS:
                for ax in range(3):
                    if n[ax] + d[ax] >= dims[ax]:
                        u[b_idx] *= float(twist[ax])
                b_idx += 1
        return u

    def _parity_base_sign(self) -> float:
        """Sign `s_0` of the projector `prod_j b^x_j b^y_j b^z_j c_j = +1` in `(-1)^F = s_0 prod(u) sgn det M(u)`."""
        order: List[int] = []
        slot = {"x": 0, "y": 1, "z": 2}
        for a, b, ch, _ in self.bonds:
            order += [4 * a + slot[ch], 4 * b + slot[ch]]
        order += [4 * j + 3 for j in range(0, self.P, 2)] + [4 * j + 3 for j in range(1, self.P, 2)]
        sign, seen = 1, [False] * len(order)
        for i in range(len(order)):
            length, q = 0, i
            while not seen[q]:
                seen[q], q, length = True, order[q], length + 1
            if length and length % 2 == 0:
                sign = -sign
        n = self.P // 2
        phase = (-1j) ** ((4 * n) % 4) * (-1) ** ((n * (n - 1) // 2 + n) % 2)
        return float(sign) * float(np.real(phase))

    def lowest_physical_twist(self) -> Tuple[int, int, int]:
        """Twist of the lowest flux-free Majorana vacuum without zero modes whose fermion parity the projector allows."""
        best: Tuple[float, Tuple[int, int, int]] | None = None
        base = self._parity_base_sign()
        for tw in [(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]:
            u = self.uniform_flux_bonds(tw)
            k_mat = self.majorana_matrix(u)
            eps = np.linalg.eigvalsh(1j * k_mat)[self.P // 2 :]
            if float(np.min(eps)) <= 1.0e-9 * float(np.max(eps)):
                continue
            # With the sites interleaved A, B, A, B, ... Pf K = det M at kappa = 0
            pf = KitaevHoneycombModel._pfaffian_sign(k_mat) if self.kappa != 0.0 else float(np.linalg.slogdet(k_mat[0::2, 1::2])[0])
            if base * float(np.prod(u)) * pf > 0.0 and (best is None or -float(np.sum(eps)) < best[0] - 1.0e-12):
                best = (-float(np.sum(eps)), tw)
        if best is None:
            raise ValueError("No flux-free Majorana vacuum of this cluster is a state of the spins; pass `twist` explicitly.")
        return best[1]

    def _physical_energy(self, u_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        """Lowest energy of the spins in the flux sector of `u_vec`, and the Majorana energies `eps >= 0`."""
        k_mat = self.majorana_matrix(u_vec)
        eps = np.linalg.eigvalsh(1j * k_mat)[self.P // 2 :]
        e_vac = -float(np.sum(eps))
        if float(eps[0]) <= 1.0e-9 * float(eps[-1]):
            return e_vac, eps  # with a zero mode both fermion parities have the vacuum energy
        # With the sites interleaved A, B, A, B, ... Pf K = det M at kappa = 0
        pf = KitaevHoneycombModel._pfaffian_sign(k_mat) if self.kappa != 0.0 else float(np.linalg.slogdet(k_mat[0::2, 1::2])[0])
        allowed = self._parity_base_sign() * float(np.prod(u_vec)) * pf > 0.0
        return (e_vac if allowed else e_vac + 2.0 * float(eps[0])), eps

    def physical_ground_state(self, *, n_random: int = 24, seed: int = 0) -> Dict[str, Any]:
        """
        Lowest state of the spins (fermion parity as the projector demands) over the eight boundary twists of the
        flux-free sector and, for `P <= 64`, over flux sectors reached by single-bond descent from random gauge fields.
        On such small tori loops around the torus are shorter than the decagons, and a sector with fluxes can be lowest.
        """
        best_u: np.ndarray | None = None
        best_e, best_eps = math.inf, np.zeros(0)
        starts = [self.uniform_flux_bonds((a, b, c)) for a in (1, -1) for b in (1, -1) for c in (1, -1)]
        cands = list(starts)
        local = self.P <= 64
        if local:
            rng = np.random.default_rng(seed)
            n_b = len(self.bonds)
            starts += [rng.choice([-1.0, 1.0], size=n_b) for _ in range(int(n_random))]
            for u in starts:
                u, e_now = u.copy(), math.inf
                while True:
                    flips = u[None, :] * (1.0 - 2.0 * np.eye(n_b))
                    e_flip = np.sum(np.abs(np.linalg.eigvalsh(1j * np.stack([self.majorana_matrix(v) for v in flips]))), axis=1) * -0.5
                    j = int(np.argmin(e_flip))
                    if e_flip[j] >= e_now - 1.0e-10:
                        break
                    e_now, u = float(e_flip[j]), flips[j]
                cands.append(u)
        for u in cands:
            e, eps = self._physical_energy(u)
            if e < best_e - 1.0e-10:
                best_u, best_e, best_eps = u, e, eps
        assert best_u is not None
        return {
            "energy": best_e,
            "u_vec": best_u,
            "min_positive_majorana_energy": float(best_eps[0]),
            "mean_flux": float(np.mean(self.plaquette_10_fluxes(best_u))),
            "sectors_searched": "flux_free_twists_and_local_flux_descent" if local else "flux_free_twists",
        }

    def dynamical_spin_correlations(
        self,
        times: Sequence[float] | np.ndarray,
        *,
        bond_type: str = "z",
        twist: Tuple[int, int, int] | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes exact real-time 3D dynamical spin correlations `<sigma_a^alpha(t) sigma_b^alpha(0)>`
        and the 3D vison-loop quantum-quench Loschmidt echo `<Phi_0 | e^{i E_0 t} e^{-i H_1 t} | Phi_0>`.
        """
        if bond_type not in ("x", "y", "z"):
            raise ValueError("bond_type must be 'x', 'y', or 'z'")
        t_arr = np.asarray(times, dtype=np.float64)
        if t_arr.ndim != 1 or len(t_arr) < 1 or not np.all(np.isfinite(t_arr)) or np.any(t_arr < 0.0):
            raise ValueError("times must be a non-empty 1D array of finite non-negative times")
        a0, b0, b_idx0 = self.bonds_by_type[bond_type][0]
        u0 = self.uniform_flux_bonds(self.lowest_physical_twist() if twist is None else twist)
        u1 = u0.copy()
        u1[b_idx0] *= -1.0

        ev0, ec0 = np.linalg.eigh(1j * self.majorana_matrix(u0))
        ev0_pos = ev0[self.P // 2 :]
        w_pos = ec0[:, self.P // 2 :]
        ev1, ec1 = np.linalg.eigh(1j * self.majorana_matrix(u1))

        s_aa = np.zeros(len(t_arr), dtype=np.complex128)
        s_ab = np.zeros(len(t_arr), dtype=np.complex128)
        losch = np.zeros(len(t_arr), dtype=np.complex128)
        ww_dag = w_pos @ w_pos.conj().T

        spec_scale = max(
            1.0,
            float(np.max(np.abs(ev1))) if ev1.size else 0.0,
            float(np.max(np.abs(ev0_pos))) if ev0_pos.size else 0.0,
        )
        dt_phase = min(0.05, 0.25 / (2.0 * spec_scale))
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
                        "Kitaev3D dynamical_spin_correlations: Loschmidt determinant near nodal zero; "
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
                        "Kitaev3D dynamical_spin_correlations: Loschmidt determinant near nodal zero; "
                        "square-root phase branch is ill-conditioned.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                ang = math.atan2(sd.imag, sd.real)
                diff = (ang - 2.0 * h_cur + math.pi) % (2.0 * math.pi) - math.pi
                if abs(diff) > 0.5 * math.pi and depth < 5 and (t_s - t_prev) > 1.0e-6:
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
