# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
multilayer_hubbard.py — Multilayer (Bilayer & Trilayer) 2D Hubbard / Hubbard-Heisenberg
Superconductivity Laboratory (`family = "multilayer_hubbard_2d"`):
  - Stacked 2D planes `L_x x L_y x L_z` (`L_z = n_layers >= 2`: `L_z = 2` Bilayer for
    cuprates and pressurized Ruddlesden-Popper nickelates such as `La_3Ni_2O_7`; `L_z = 3`
    Trilayer with Outer Planes `OP` `l in {0, 2}` and Inner Plane `IP` `l = 1` for
    layer-differentiation / self-doping physics).
  - Vertical-rung-major site ordering `s(x, y, l) = (x * L_y + y) * L_z + l` (`P = 2 * N_sites`
    spin-orbitals `(2*s = up, 2*s + 1 = down)`), placing vertical interlayer dimers on adjacent
    MPS bonds so 12-coset Grassmann-even (`Z_2^F`) Fermionic CAMPS directly disentangles
    interlayer bonding / singlet entanglement.
  - Real-symmetric Kronecker `(N_up, N_down)` BLAS/CSR Lanczos Exact Diagonalization
    (`dim_sector <= 860,000`, solving genuine 2D `3 x 2 x 2` bilayers and `2 x 2 x 3` trilayers
    of `P = 24` spin-orbitals in a `4^12 = 16,777,216` Fock space in seconds even in pure Python).
  - Exact 4-point Wick-subtracted connected superconducting pair-correlation diagnostics
    (vanishing identically to machine zero at `U = J_perp = V_perp = V_intra = 0`):
      * Site-disjoint non-local interlayer vertical-rung singlet pairing `P_perp^{conn}(r != r')`
        and exact bonding (`k_z = 0`) vs antibonding (`k_z = pi`) `s_+-`-wave interband
        pair-scattering diagnostics (`P_{BB}^{conn}`, `P_{AA}^{conn}`, `P_{BA}^{conn} < 0`).
      * Site-disjoint intralayer parallel vs orthogonal (`x` vs `y`) bond-singlet sign-reversal
        and plaquette `d_{x^2-y^2}` (`B_{1g}`) vs extended-`s` (`A_{1g}`) diagnostics.
      * Trilayer (`L_z = 3`) inner- vs outer-plane self-doping `(n_OP, n_IP)`, mirror-symmetry
        audit `|n_0 - n_2|`, layer-resolved AFM spin correlations, and OP/IP pairing channels.
"""

from __future__ import annotations

import json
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
from .fermion import _PenalizedFermionPauliAdapter, fermion_monomial_hermitian_pauli_terms, start_state_between_groups
from .jkgamma import build_pauli_table_squared, deduplicate_pauli_terms
from .lattice_graph_components import connected_groups, links_between_groups
from .stm import stm_check_stopped, stm_publish_krylov_step
from .units import SpecificationNotes

try:
    import equipoise_cpp as _cpp  # type: ignore

    HAS_CPP = hasattr(_cpp, "MultilayerHubbardCpp")
except Exception:  # pragma: no cover
    _cpp = None
    HAS_CPP = False

MAX_MULTILAYER_SECTOR_ED_DIM = 860_000


def _gosper_masks(n_sites: int, k_particles: int) -> Tuple[np.ndarray, Dict[int, int]]:
    """Enumerates all `binom(n_sites, k_particles)` bitmasks in ascending lexicographic order."""
    if k_particles < 0 or k_particles > n_sites:
        return np.zeros(0, dtype=np.int32), {}
    if k_particles == 0:
        return np.array([0], dtype=np.int32), {0: 0}
    dim = math.comb(n_sites, k_particles)
    states = np.empty(dim, dtype=np.int32)
    idx_map: Dict[int, int] = {}
    cur = (1 << k_particles) - 1
    lim = 1 << n_sites
    pos = 0
    while cur < lim:
        states[pos] = cur
        idx_map[cur] = pos
        pos += 1
        c = cur & -cur
        r = cur + c
        cur = (((r ^ cur) >> 2) // c) | r
    return states, idx_map


def _build_spin_hop_csr(
    states: np.ndarray,
    idx_map: Dict[int, int],
    hop_bonds: Sequence[Tuple[int, int, float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds CSR sparse matrix for single-spin hopping `-sum_{(a,b,t_ab)} t_ab (c_a^dag c_b + c_b^dag c_a)`."""
    dim = len(states)
    indptr = np.zeros(dim + 1, dtype=np.int32)
    cols: List[int] = []
    vals: List[float] = []
    active = [(int(a), int(b), float(amp)) for a, b, amp in hop_bonds if abs(amp) > 1e-15 and int(a) != int(b)]
    if not active:
        return indptr, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)

    masks_between: List[Tuple[int, int, float, int]] = []
    for a, b, amp in active:
        lo, hi = (a, b) if a < b else (b, a)
        btw = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
        masks_between.append((a, b, amp, btw))

    for r in range(dim):
        m = int(states[r])
        row_acc: Dict[int, float] = {}
        for a, b, amp, btw in masks_between:
            ba = (m >> a) & 1
            bb = (m >> b) & 1
            if ba == bb:
                continue
            sgn = -1.0 if ((m & btw).bit_count() & 1) else 1.0
            c_idx = idx_map[m ^ (1 << a) ^ (1 << b)]
            row_acc[c_idx] = row_acc.get(c_idx, 0.0) - amp * sgn
        for c_idx in sorted(row_acc):
            v = row_acc[c_idx]
            if abs(v) > 1e-15:
                cols.append(c_idx)
                vals.append(v)
        indptr[r + 1] = len(cols)
    return indptr, np.asarray(cols, dtype=np.int32), np.asarray(vals, dtype=np.float64)


def _csr_left_matmul(
    indptr: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    x_mat: np.ndarray,
    out: np.ndarray,
) -> None:
    """Accumulates `out += A_csr @ x_mat` for symmetric real CSR `A_csr` (`du <= 1024`)."""
    if len(vals) == 0:
        return
    # Convert small symmetric CSR (du <= 924) once or use row slices; caller caches dense or row groups.
    for r in range(len(indptr) - 1):
        s, e = int(indptr[r]), int(indptr[r + 1])
        if e > s:
            out[r] += vals[s:e] @ x_mat[cols[s:e]]


def _reorth_real_lanczos(
    matvec_fn,
    dim: int,
    *,
    num_eigs: int = 1,
    max_iter: int = 180,
    tol: float = 1e-11,
    seed: int = 42,
) -> Tuple[np.ndarray, List[np.ndarray], int]:
    """Full-reorthogonalization real-symmetric Lanczos solver with 2-pass Rayleigh-Ritz gap refinement."""
    if dim <= 0:
        raise ValueError("Empty Hilbert-space sector")
    k_req = max(1, min(int(num_eigs), dim))
    if dim <= 64:
        eye = np.eye(dim, dtype=np.float64)
        h_dense = np.column_stack([matvec_fn(eye[:, j]) for j in range(dim)])
        h_dense = 0.5 * (h_dense + h_dense.T)
        ev, ec = np.linalg.eigh(h_dense)
        return ev[:k_req].copy(), [ec[:, i].copy() for i in range(k_req)], dim

    def single_pass(v_init: np.ndarray, orth_vecs: Sequence[np.ndarray]) -> Tuple[float, np.ndarray, int]:
        v0 = v_init.astype(np.float64, copy=True)
        for u in orth_vecs:
            v0 -= float(np.dot(u, v0)) * u
        nrm = float(np.linalg.norm(v0))
        if nrm < 1e-14:
            v0 = np.ones(dim, dtype=np.float64)
            for u in orth_vecs:
                v0 -= float(np.dot(u, v0)) * u
            nrm = float(np.linalg.norm(v0))
        v0 /= nrm

        m_max = min(int(max_iter), dim - len(orth_vecs))
        V = np.empty((m_max, dim), dtype=np.float64)
        alphas = np.zeros(m_max, dtype=np.float64)
        betas = np.zeros(m_max, dtype=np.float64)
        V[0] = v0
        prev_e = float("inf")
        k_used = m_max
        for j in range(m_max):
            if (j & 7) == 0:
                stm_check_stopped()
            w = matvec_fn(V[j])
            if j > 0:
                w -= betas[j - 1] * V[j - 1]
            aj = float(np.dot(V[j], w))
            alphas[j] = aj
            w -= aj * V[j]
            # Twice-is-enough Gram-Schmidt reorthogonalization
            ov = V[: j + 1] @ w
            w -= ov @ V[: j + 1]
            for u in orth_vecs:
                w -= float(np.dot(u, w)) * u
            bj = float(np.linalg.norm(w))
            if (j >= 10 and j % 5 == 0) or bj < 1e-13 or j == m_max - 1:
                t_sub = np.diag(alphas[: j + 1])
                if j > 0:
                    idx = np.arange(j)
                    t_sub[idx, idx + 1] = betas[:j]
                    t_sub[idx + 1, idx] = betas[:j]
                te, tv = np.linalg.eigh(t_sub)
                cur_e = float(te[0])
                res_est = bj * abs(float(tv[j, 0]))
                if not orth_vecs:
                    stm_publish_krylov_step(
                        sector_dim=dim,
                        lanczos_iter=j + 1,
                        max_iter=m_max,
                        ritz_energy=cur_e,
                        residual_norm=res_est,
                    )
                if bj < 1e-13 or (res_est < tol and abs(cur_e - prev_e) < tol) or j == m_max - 1:
                    k_used = j + 1
                    break
                prev_e = cur_e
            if j + 1 < m_max:
                betas[j] = bj
                V[j + 1] = w / bj

        t_mat = np.diag(alphas[:k_used])
        if k_used > 1:
            idx = np.arange(k_used - 1)
            t_mat[idx, idx + 1] = betas[: k_used - 1]
            t_mat[idx + 1, idx] = betas[: k_used - 1]
        te, tv = np.linalg.eigh(t_mat)
        psi = tv[:, 0] @ V[:k_used]
        psi /= float(np.linalg.norm(psi))
        return float(te[0]), psi, k_used

    rng = np.random.default_rng(seed)
    e0, psi0, it0 = single_pass(rng.normal(size=dim), ())
    if k_req == 1:
        return np.array([e0], dtype=np.float64), [psi0], it0

    _, psi1, it1 = single_pass(rng.normal(size=dim), (psi0,))
    psi1 -= float(np.dot(psi0, psi1)) * psi0
    n1 = float(np.linalg.norm(psi1))
    if n1 < 1e-13:
        return np.array([e0, e0], dtype=np.float64), [psi0, psi0.copy()], it0 + it1
    psi1 /= n1
    h0 = matvec_fn(psi0)
    h1 = matvec_fn(psi1)
    h_rr = np.array(
        [[np.dot(psi0, h0), np.dot(psi0, h1)], [np.dot(psi1, h0), np.dot(psi1, h1)]],
        dtype=np.float64,
    )
    h_rr = 0.5 * (h_rr + h_rr.T)
    ev2, ec2 = np.linalg.eigh(h_rr)
    v0_r = ec2[0, 0] * psi0 + ec2[1, 0] * psi1
    v1_r = ec2[0, 1] * psi0 + ec2[1, 1] * psi1
    v0_r /= float(np.linalg.norm(v0_r))
    v1_r /= float(np.linalg.norm(v1_r))
    return ev2.copy(), [v0_r, v1_r], it0 + it1


class MultilayerHubbardModel(SpecificationNotes):
    r"""
    Multilayer (Bilayer `n_layers = 2` & Trilayer `n_layers = 3`) 2D Spinful Hubbard /
    Hubbard-Heisenberg Model (`family = "multilayer_hubbard_2d"`) on an `L_x x L_y x L_z`
    stacked 2D lattice (`N_sites = L_x * L_y * L_z`, `P = 2 * N_sites` spin-orbitals):

      `H = -sum_{l=0}^{L_z-1} sum_{<r,r'>_xy, s} t_{rr'} (c_{r,l,s}^dag c_{r',l,s} + h.c.)`
          `- t' sum_{l=0}^{L_z-1} sum_{<<r,r'>>_xy, s} (c_{r,l,s}^dag c_{r',l,s} + h.c.)`
          `- t_perp sum_{l=0}^{L_z-2} sum_{r, s} (c_{r,l,s}^dag c_{r,l+1,s} + h.c.)`
          `+ U sum_{r, l} n_{r,l,up} n_{r,l,dn}`
          `+ J_perp sum_{l=0}^{L_z-2} sum_r S_{r,l} . S_{r,l+1}`
          `+ V_perp sum_{l=0}^{L_z-2} sum_r n_{r,l} n_{r,l+1}`
          `+ V_intra sum_{l=0}^{L_z-1} sum_{<r,r'>_xy} n_{r,l} n_{r',l}`
          `+ sum_{l=0}^{L_z-1} eps_l sum_{r, s} n_{r,l,s}`
          `- hz sum_{r, l} S_{r,l}^z`
          `- sum_{l=0}^{L_z-1} h_l sum_r S_{r,l}^z`   (`layer_fields`, default all zero)

    Site ordering is vertical-rung-major: `s(x, y, l) = (x * L_y + y) * L_z + l` with
    spin-orbitals `(2*s = up, 2*s + 1 = down)`. Adjacent layers at fixed `(x, y)` sit on
    consecutive spatial sites so 12-coset `Z_2^F` Fermionic CAMPS directly disentangles
    interlayer dimer / `s_+-` bonding-antibonding entanglement along vertical rungs.
    """

    MAX_SECTOR_ED_DIM = MAX_MULTILAYER_SECTOR_ED_DIM

    def __init__(
        self,
        lx: int = 2,
        ly: int = 2,
        n_layers: int = 2,
        *,
        bc_x: str = "open",
        bc_y: str = "open",
        t: float = 1.0,
        t_prime: float = 0.0,
        t_perp: float = 1.0,
        U: float = 6.0,
        J_perp: float = 0.0,
        V_perp: float = 0.0,
        V_intra: float = 0.0,
        delta_eps_inner: float = 0.0,
        layer_potentials: Sequence[float] | None = None,
        hz: float = 0.0,
        n_up: int | None = None,
        n_down: int | None = None,
        n_elec: int | None = None,
        layer_fields: Sequence[float] | None = None,
    ):
        self.lx = int(lx)
        self.ly = int(ly)
        self.n_layers = int(n_layers)
        if self.lx < 2 or self.ly < 1:
            raise ValueError(f"MultilayerHubbardModel requires lx >= 2 and ly >= 1 (got {self.lx} x {self.ly})")
        if self.n_layers < 2 or self.n_layers > 6:
            raise ValueError(f"MultilayerHubbardModel requires 2 <= n_layers <= 6 (got {self.n_layers})")

        def _norm_bc(b: str) -> str:
            s = str(b).strip().lower()
            if s in ("periodic", "pbc", "torus", "ring"):
                return "periodic"
            if s in ("open", "obc"):
                return "open"
            raise ValueError(f"Boundary condition must be 'open' or 'periodic' (got {b!r})")

        self.bc_x = _norm_bc(bc_x)
        self.bc_y = _norm_bc(bc_y)
        self.periodic_x = self.bc_x == "periodic"
        self.periodic_y = self.bc_y == "periodic"

        self.t = float(t)
        self.t_prime = float(t_prime)
        self.t_perp = float(t_perp)
        self.U = float(U)
        self.J_perp = float(J_perp)
        self.V_perp = float(V_perp)
        self.V_intra = float(V_intra)
        self.delta_eps_inner = float(delta_eps_inner)
        self.hz = float(hz)
        # Layer-resolved Zeeman fields `-h_l S^z` (e.g. `(+h, -h)` probes the layer-odd spin response).
        # Only the Python ED / Pauli paths know them; the C++ engine is bypassed when any is nonzero.
        if layer_fields is not None and len(layer_fields) != int(n_layers):
            raise ValueError(f"layer_fields length ({len(layer_fields)}) must equal n_layers ({int(n_layers)})")
        self.layer_fields: Tuple[float, ...] = (
            tuple(0.0 for _ in range(int(n_layers))) if layer_fields is None else tuple(float(v) for v in layer_fields)
        )
        self.has_layer_fields = bool(any(abs(v) > 1e-15 for v in self.layer_fields))

        if layer_potentials is not None:
            if len(layer_potentials) != self.n_layers:
                raise ValueError(
                    f"layer_potentials length ({len(layer_potentials)}) must equal n_layers ({self.n_layers})"
                )
            self.layer_potentials: Tuple[float, ...] = tuple(
                float(v) + (self.delta_eps_inner if (0 < ell < self.n_layers - 1) else 0.0)
                for ell, v in enumerate(layer_potentials)
            )
        else:
            # Outer planes l in {0, L_z - 1} at 0.0; inner planes 0 < l < L_z - 1 at +delta_eps_inner
            pots = [
                (self.delta_eps_inner if (0 < ell < self.n_layers - 1) else 0.0)
                for ell in range(self.n_layers)
            ]
            self.layer_potentials = tuple(pots)

        # Potential of the inner layers minus that of the outer ones, as it acts
        inner = self.layer_potentials[1:-1]
        self.inner_minus_outer = float(np.mean(inner) - 0.5 * (self.layer_potentials[0] + self.layer_potentials[-1])) if inner else 0.0

        self.n_plane_sites = self.lx * self.ly
        self.n_sites = self.n_plane_sites * self.n_layers
        self.P = 2 * self.n_sites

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
            ne_def = self.n_sites  # half-filling default
            self.n_up = (ne_def + 1) // 2
            self.n_down = ne_def // 2

        if not (0 <= self.n_up <= self.n_sites and 0 <= self.n_down <= self.n_sites):
            raise ValueError(
                f"Invalid electron counts (n_up={self.n_up}, n_down={self.n_down}) for N_sites={self.n_sites}"
            )
        self.n_elec = self.n_up + self.n_down

    @property
    def family(self) -> str:
        return "multilayer_hubbard_2d"

    @property
    def num_qubits(self) -> int:
        return self.P

    @property
    def filling(self) -> float:
        return float(self.n_elec) / float(self.n_sites)

    @property
    def hole_doping(self) -> float:
        return 1.0 - self.filling

    @property
    def sector_dimension(self) -> int:
        return math.comb(self.n_sites, self.n_up) * math.comb(self.n_sites, self.n_down)

    def site_index(self, x: int, y: int, layer: int) -> int:
        return ((int(x) % self.lx) * self.ly + (int(y) % self.ly)) * self.n_layers + int(layer)

    def site_coords(self, s: int) -> Tuple[int, int, int]:
        col, layer = divmod(int(s), self.n_layers)
        x, y = divmod(col, self.ly)
        return x, y, layer

    def mode_index(self, site: int, spin: int) -> int:
        col, layer = divmod(int(site), self.n_layers)
        return (2 * col + int(spin)) * self.n_layers + layer

    def intralayer_nn_bonds(self) -> List[Tuple[int, int, int, str]]:
        """Returns deduplicated undirected in-plane bonds `(s_a, s_b, layer, 'x'|'y')`."""
        seen: set[Tuple[int, int]] = set()
        out: List[Tuple[int, int, int, str]] = []
        nx_max = self.lx if (self.periodic_x and self.lx > 2) else (self.lx - 1)
        ny_max = self.ly if (self.periodic_y and self.ly > 2) else (self.ly - 1)
        for ell in range(self.n_layers):
            for x in range(nx_max):
                x2 = (x + 1) % self.lx
                if x2 == x:
                    continue
                for y in range(self.ly):
                    a, b = self.site_index(x, y, ell), self.site_index(x2, y, ell)
                    key = (a, b) if a < b else (b, a)
                    if key not in seen:
                        seen.add(key)
                        out.append((key[0], key[1], ell, "x"))
            if self.ly >= 2:
                for x in range(self.lx):
                    for y in range(ny_max):
                        y2 = (y + 1) % self.ly
                        if y2 == y:
                            continue
                        a, b = self.site_index(x, y, ell), self.site_index(x, y2, ell)
                        key = (a, b) if a < b else (b, a)
                        if key not in seen:
                            seen.add(key)
                            out.append((key[0], key[1], ell, "y"))
        return out

    def intralayer_nnn_bonds(self) -> List[Tuple[int, int, int]]:
        """Returns deduplicated undirected plaquette diagonal NNN bonds `(s_a, s_b, layer)`."""
        if self.ly < 2:
            return []
        seen: set[Tuple[int, int]] = set()
        out: List[Tuple[int, int, int]] = []
        nx_max = self.lx if (self.periodic_x and self.lx > 2) else (self.lx - 1)
        ny_max = self.ly if (self.periodic_y and self.ly > 2) else (self.ly - 1)
        for ell in range(self.n_layers):
            for x in range(nx_max):
                x2 = (x + 1) % self.lx
                for y in range(ny_max):
                    y2 = (y + 1) % self.ly
                    for a, b in (
                        (self.site_index(x, y, ell), self.site_index(x2, y2, ell)),
                        (self.site_index(x2, y, ell), self.site_index(x, y2, ell)),
                    ):
                        if a == b:
                            continue
                        key = (a, b) if a < b else (b, a)
                        if key not in seen:
                            seen.add(key)
                            out.append((key[0], key[1], ell))
        return out

    def interlayer_vertical_rungs(self) -> List[Tuple[int, int, int, int, int]]:
        """Returns vertical interlayer rungs `(s_lo, s_hi, x, y, layer_lo)` for `layer_lo = 0 .. L_z - 2`."""
        out: List[Tuple[int, int, int, int, int]] = []
        for x in range(self.lx):
            for y in range(self.ly):
                for ell in range(self.n_layers - 1):
                    out.append((self.site_index(x, y, ell), self.site_index(x, y, ell + 1), x, y, ell))
        return out

    def charge_components(self) -> List[List[int]]:
        """Groups of sites connected by hopping; the electron number of each group is conserved."""
        hops = [(self.t, self.intralayer_nn_bonds()), (self.t_prime, self.intralayer_nnn_bonds()), (self.t_perp, self.interlayer_vertical_rungs())]
        return connected_groups(self.n_sites, [b[:2] for amp, bonds in hops if abs(amp) > 1e-15 for b in bonds])

    def plaquettes_2x2(self) -> List[Dict[str, Any]]:
        """Returns all elementary `2 x 2` in-plane square plaquettes per layer `(bx0, bx1, by0, by1)`."""
        if self.ly < 2:
            return []
        nx_p = self.lx if (self.periodic_x and self.lx > 2) else (self.lx - 1)
        ny_p = self.ly if (self.periodic_y and self.ly > 2) else (self.ly - 1)
        out: List[Dict[str, Any]] = []
        for ell in range(self.n_layers):
            for x in range(nx_p):
                x1 = (x + 1) % self.lx
                for y in range(ny_p):
                    y1 = (y + 1) % self.ly
                    s00 = self.site_index(x, y, ell)
                    s10 = self.site_index(x1, y, ell)
                    s01 = self.site_index(x, y1, ell)
                    s11 = self.site_index(x1, y1, ell)
                    out.append(
                        {
                            "x": x,
                            "y": y,
                            "layer": ell,
                            "sites": (s00, s10, s01, s11),
                            "x_bonds": ((min(s00, s10), max(s00, s10)), (min(s01, s11), max(s01, s11))),
                            "y_bonds": ((min(s00, s01), max(s00, s01)), (min(s10, s11), max(s10, s11))),
                        }
                    )
        return out

    # ------------------------------------------------------------------
    # Jordan-Wigner Pauli Hamiltonian compiler (for CAMPS / symmetry checks)
    # ------------------------------------------------------------------
    def build_pauli_hamiltonian(self, *, penalty_weight: float = 0.0) -> Tuple[float, PauliSumTable]:
        """
        Compiles `H + penalty_weight * ((N_up - n_up)^2 + (N_down - n_down)^2)` into a deduplicated
        Jordan-Wigner `PauliSumTable` (`|0> <-> n_q = 0, Z_q = +1`; `|1> <-> n_q = 1, Z_q = -1`).
        """
        p = self.P
        c0 = 0.0
        terms: List[Tuple[float, List[Tuple[int, str]]]] = []

        # 1. Hopping terms: intralayer NN (-t), intralayer NNN (-t'), interlayer vertical (-t_perp)
        hop_list: List[Tuple[int, int, float]] = []
        if abs(self.t) > 1e-15:
            for a, b, _, _ in self.intralayer_nn_bonds():
                hop_list.append((a, b, self.t))
        if abs(self.t_prime) > 1e-15:
            for a, b, _ in self.intralayer_nnn_bonds():
                hop_list.append((a, b, self.t_prime))
        if abs(self.t_perp) > 1e-15:
            for a, b, _, _, _ in self.interlayer_vertical_rungs():
                hop_list.append((a, b, self.t_perp))

        for a, b, amp in hop_list:
            for spin in (0, 1):
                qa, qb = self.mode_index(a, spin), self.mode_index(b, spin)
                sh, t_list = fermion_monomial_hermitian_pauli_terms(p, [(qa, True), (qb, False)], coeff=-2.0 * amp)
                c0 += sh
                terms.extend(t_list)

        # 2. On-site Hubbard U * n_{s,up} * n_{s,dn}, layer potentials eps_l, and Zeeman -hz * S_s^z
        for s in range(self.n_sites):
            qu, qd = self.mode_index(s, 0), self.mode_index(s, 1)
            _, _, ell = self.site_coords(s)
            eps_l = self.layer_potentials[ell]
            if abs(self.U) > 1e-15:
                # n_u n_d = 0.25 * (1 - Z_u - Z_d + Z_u Z_d)
                c0 += 0.25 * self.U
                terms.append((-0.25 * self.U, [(qu, "z")]))
                terms.append((-0.25 * self.U, [(qd, "z")]))
                terms.append((+0.25 * self.U, [(qu, "z"), (qd, "z")]))
            if abs(eps_l) > 1e-15:
                # eps_l * (n_u + n_d) = eps_l * (1 - 0.5 Z_u - 0.5 Z_d)
                c0 += eps_l
                terms.append((-0.5 * eps_l, [(qu, "z")]))
                terms.append((-0.5 * eps_l, [(qd, "z")]))
            h_tot = self.hz + self.layer_fields[ell]
            if abs(h_tot) > 1e-15:
                # -h * 0.5 * (n_u - n_d) = -h * 0.25 * (-Z_u + Z_d)
                terms.append((+0.25 * h_tot, [(qu, "z")]))
                terms.append((-0.25 * h_tot, [(qd, "z")]))

        # 3. Interlayer & intralayer density interactions: n_a n_b = (1 - 0.5 Z_{au} - 0.5 Z_{ad})(1 - 0.5 Z_{bu} - 0.5 Z_{bd})
        def _add_density_density(sa: int, sb: int, v_amp: float) -> None:
            nonlocal c0
            if abs(v_amp) <= 1e-15:
                return
            qau, qad = self.mode_index(sa, 0), self.mode_index(sa, 1)
            qbu, qbd = self.mode_index(sb, 0), self.mode_index(sb, 1)
            c0 += v_amp
            for q in (qau, qad, qbu, qbd):
                terms.append((-0.5 * v_amp, [(q, "z")]))
            for qa in (qau, qad):
                for qb in (qbu, qbd):
                    terms.append((+0.25 * v_amp, [(qa, "z"), (qb, "z")]))

        if abs(self.V_perp) > 1e-15:
            for sa, sb, _, _, _ in self.interlayer_vertical_rungs():
                _add_density_density(sa, sb, self.V_perp)
        if abs(self.V_intra) > 1e-15:
            for sa, sb, _, _ in self.intralayer_nn_bonds():
                _add_density_density(sa, sb, self.V_intra)

        # 4. Interlayer Heisenberg spin exchange: J_perp * S_a . S_b
        if abs(self.J_perp) > 1e-15:
            for sa, sb, _, _, _ in self.interlayer_vertical_rungs():
                qau, qad = self.mode_index(sa, 0), self.mode_index(sa, 1)
                qbu, qbd = self.mode_index(sb, 0), self.mode_index(sb, 1)
                # S_a^z S_b^z = (1/16) (-Z_au + Z_ad)(-Z_bu + Z_bd)
                w_zz = self.J_perp / 16.0
                terms.append((+w_zz, [(qau, "z"), (qbu, "z")]))
                terms.append((-w_zz, [(qau, "z"), (qbd, "z")]))
                terms.append((-w_zz, [(qad, "z"), (qbu, "z")]))
                terms.append((+w_zz, [(qad, "z"), (qbd, "z")]))
                # 0.5 * J_perp * (S_a^+ S_b^- + S_b^+ S_a^-) = J_perp * 0.5 * (c_au^dag c_ad c_bd^dag c_bu + h.c.)
                sh, t_list = fermion_monomial_hermitian_pauli_terms(
                    p,
                    [(qau, True), (qad, False), (qbd, True), (qbu, False)],
                    coeff=self.J_perp,
                )
                c0 += sh
                terms.extend(t_list)

        # 5. Optional quadratic canonical-sector penalty: lam * ((N_up - n_up)^2 + (N_down - n_down)^2)
        lam = float(penalty_weight)
        if lam > 1e-15:
            for spin, n_targ in ((0, self.n_up), (1, self.n_down)):
                qs = [self.mode_index(s, spin) for s in range(self.n_sites)]
                alpha = 0.5 * float(self.n_sites) - float(n_targ)
                # (alpha - 0.5 sum_s Z_s)^2 = alpha^2 + 0.25*N_sites - alpha sum_s Z_s + 0.5 sum_{i<j} Z_i Z_j
                c0 += lam * (alpha * alpha + 0.25 * float(self.n_sites))
                if abs(alpha) > 1e-15:
                    for q in qs:
                        terms.append((-lam * alpha, [(q, "z")]))
                for i in range(len(qs)):
                    for j in range(i + 1, len(qs)):
                        terms.append((0.5 * lam, [(qs[i], "z"), (qs[j], "z")]))

        tab = deduplicate_pauli_terms(p, terms)
        return float(c0), tab

    def physical_hamiltonian_pauli_table(self) -> Tuple[float, PauliSumTable]:
        return self.build_pauli_hamiltonian(penalty_weight=0.0)

    # ------------------------------------------------------------------
    # Real-Symmetric Kronecker (N_up, N_down) Sector Lanczos ED
    # ------------------------------------------------------------------
    def _build_sector_ops_py(self, nu: int, nd: int) -> Dict[str, Any]:
        ns = self.n_sites
        st_u, map_u = _gosper_masks(ns, nu)
        st_d, map_d = _gosper_masks(ns, nd)
        du, dd = len(st_u), len(st_d)
        dim = du * dd

        hop_bonds: List[Tuple[int, int, float]] = []
        if abs(self.t) > 1e-15:
            for a, b, _, _ in self.intralayer_nn_bonds():
                hop_bonds.append((a, b, self.t))
        if abs(self.t_prime) > 1e-15:
            for a, b, _ in self.intralayer_nnn_bonds():
                hop_bonds.append((a, b, self.t_prime))
        if abs(self.t_perp) > 1e-15:
            for a, b, _, _, _ in self.interlayer_vertical_rungs():
                hop_bonds.append((a, b, self.t_perp))

        tu_ptr, tu_col, tu_val = _build_spin_hop_csr(st_u, map_u, hop_bonds)
        td_ptr, td_col, td_val = _build_spin_hop_csr(st_d, map_d, hop_bonds)

        # For du, dd <= 924 (e.g. binom(12, 6) = 924, 924^2 * 8 B = 6.5 MiB), dense BLAS GEMM
        # in NumPy/Accelerate evaluates 924 x 924 @ 924 x 924 in ~1.2 ms!
        use_blas_dense = max(du, dd) <= 960
        tu_dense: np.ndarray | None = None
        td_dense: np.ndarray | None = None
        if use_blas_dense:
            tu_dense = np.zeros((du, du), dtype=np.float64)
            for r in range(du):
                s, e = int(tu_ptr[r]), int(tu_ptr[r + 1])
                if e > s:
                    tu_dense[r, tu_col[s:e]] = tu_val[s:e]
            td_dense = np.zeros((dd, dd), dtype=np.float64)
            for r in range(dd):
                s, e = int(td_ptr[r]), int(td_ptr[r + 1])
                if e > s:
                    td_dense[r, td_col[s:e]] = td_val[s:e]

        bits_u = ((st_u[:, None] >> np.arange(ns)[None, :]) & 1).astype(np.float64)
        bits_d = ((st_d[:, None] >> np.arange(ns)[None, :]) & 1).astype(np.float64)

        eps_vec = np.array([self.layer_potentials[self.site_coords(s)[2]] for s in range(ns)], dtype=np.float64)
        h_vec = np.array([self.layer_fields[self.site_coords(s)[2]] for s in range(ns)], dtype=np.float64)
        eu = bits_u @ (eps_vec - 0.5 * h_vec) - 0.5 * self.hz * float(nu)
        ed = bits_d @ (eps_vec + 0.5 * h_vec) + 0.5 * self.hz * float(nd)

        # Intra-spin density terms (V_perp, V_intra, J_perp S^z S^z)
        v_bonds: List[Tuple[int, int, float, float]] = []  # (a, b, coeff_same_spin, coeff_opp_spin)
        for sa, sb, _, _, _ in self.interlayer_vertical_rungs():
            if abs(self.V_perp) > 1e-15 or abs(self.J_perp) > 1e-15:
                v_bonds.append((sa, sb, self.V_perp + 0.25 * self.J_perp, self.V_perp - 0.25 * self.J_perp))
        if abs(self.V_intra) > 1e-15:
            for sa, sb, _, _ in self.intralayer_nn_bonds():
                v_bonds.append((sa, sb, self.V_intra, self.V_intra))

        for sa, sb, c_same, _ in v_bonds:
            if abs(c_same) > 1e-15:
                eu = eu + c_same * (bits_u[:, sa] * bits_u[:, sb])
                ed = ed + c_same * (bits_d[:, sa] * bits_d[:, sb])

        v_diag = eu[:, None] + ed[None, :]
        if abs(self.U) > 1e-15:
            v_diag = v_diag + self.U * (bits_u @ bits_d.T)
        for sa, sb, _, c_opp in v_bonds:
            if abs(c_opp) > 1e-15:
                v_diag = v_diag + c_opp * (
                    np.outer(bits_u[:, sa], bits_d[:, sb]) + np.outer(bits_u[:, sb], bits_d[:, sa])
                )

        # Precompute transverse J_perp spin-exchange index tables:
        # 0.5 * J_perp * (S_a^+ S_b^- + S_a^- S_b^+) = -0.5 * J_perp * [(c_au^dag c_bu)(c_bd^dag c_ad) + (c_bu^dag c_au)(c_ad^dag c_bd)]
        jperp_swaps: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        if abs(self.J_perp) > 1e-15:
            for sa, sb, _, _, _ in self.interlayer_vertical_rungs():
                lo, hi = (sa, sb) if sa < sb else (sb, sa)
                btw = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
                for src_s, dst_s in ((sa, sb), (sb, sa)):
                    # Up hops src_s -> dst_s; Down hops dst_s -> src_s
                    u_valid = np.flatnonzero(((st_u >> src_s) & 1 == 1) & ((st_u >> dst_s) & 1 == 0))
                    d_valid = np.flatnonzero(((st_d >> dst_s) & 1 == 1) & ((st_d >> src_s) & 1 == 0))
                    if len(u_valid) == 0 or len(d_valid) == 0:
                        continue
                    u_dst = np.array(
                        [map_u[int(st_u[i]) ^ (1 << src_s) ^ (1 << dst_s)] for i in u_valid],
                        dtype=np.int32,
                    )
                    d_dst = np.array(
                        [map_d[int(st_d[j]) ^ (1 << dst_s) ^ (1 << src_s)] for j in d_valid],
                        dtype=np.int32,
                    )
                    u_sgn = np.array(
                        [-1.0 if ((int(st_u[i]) & btw).bit_count() & 1) else 1.0 for i in u_valid],
                        dtype=np.float64,
                    )
                    d_sgn = np.array(
                        [-1.0 if ((int(st_d[j]) & btw).bit_count() & 1) else 1.0 for j in d_valid],
                        dtype=np.float64,
                    )
                    # Total amplitude -0.5 * J_perp * u_sgn[:, None] * d_sgn[None, :]
                    amp_ud = (-0.5 * self.J_perp) * np.outer(u_sgn, d_sgn)
                    jperp_swaps.append((u_valid, u_dst, d_valid, d_dst, amp_ud))

        def matvec(vec: np.ndarray) -> np.ndarray:
            x = vec.reshape(du, dd)
            y = v_diag * x
            if use_blas_dense:
                assert tu_dense is not None and td_dense is not None
                y = y + (tu_dense @ x) + (x @ td_dense.T)
            else:
                _csr_left_matmul(tu_ptr, tu_col, tu_val, x, y)
                yt = np.zeros((dd, du), dtype=np.float64)
                _csr_left_matmul(td_ptr, td_col, td_val, x.T, yt)
                y = y + yt.T
            if jperp_swaps:
                for u_src, u_dst, d_src, d_dst, amp_ud in jperp_swaps:
                    sub = x[np.ix_(u_src, d_src)] * amp_ud
                    y[np.ix_(u_dst, d_dst)] += sub
            return y.reshape(-1)

        return {
            "du": du,
            "dd": dd,
            "dim": dim,
            "st_u": st_u,
            "st_d": st_d,
            "map_u": map_u,
            "map_d": map_d,
            "bits_u": bits_u,
            "bits_d": bits_d,
            "matvec": matvec,
        }

    def exact_sector_ed(
        self,
        *,
        compute_gap: bool = True,
        compute_charge_gap: bool = False,
        max_iter: int = 240,
        tol: float = 1e-11,
        seed: int = 42,
        use_cpp: bool = True,
    ) -> Dict[str, Any]:
        """
        Solves `MultilayerHubbardModel` in the canonical `(n_up, n_down)` sector (`dim <= 860,000`),
        evaluating layer-resolved fillings/double-occupancies/spin correlations, spin gap, and
        all 4-point Wick-subtracted interlayer `s_+-` & intralayer `d_{x^2-y^2}` pair correlations.
        """
        if use_cpp and HAS_CPP and not self.has_layer_fields:
            eng = _cpp.MultilayerHubbardCpp(
                self.lx,
                self.ly,
                self.n_layers,
                self.periodic_x,
                self.periodic_y,
                self.t,
                self.t_prime,
                self.t_perp,
                self.U,
                self.J_perp,
                self.V_perp,
                self.V_intra,
                list(self.layer_potentials),
                self.hz,
                self.n_up,
                self.n_down,
            )
            raw = dict(
                eng.exact_sector_ed(
                    compute_gap=bool(compute_gap),
                    compute_charge_gap=bool(compute_charge_gap),
                    max_iter=int(max_iter),
                    tol=float(tol),
                    seed=int(seed),
                )
            )
            return self._augment_derived_diagnostics(raw)

        t0 = time.perf_counter()
        if self.sector_dimension > self.MAX_SECTOR_ED_DIM:
            raise ValueError(
                f"MultilayerHubbardModel sector dimension {self.sector_dimension:,d} exceeds "
                f"MAX_SECTOR_ED_DIM={self.MAX_SECTOR_ED_DIM:,d}; use solver='camps' or 'mps'."
            )

        ops0 = self._build_sector_ops_py(self.n_up, self.n_down)
        from .kondo import _reorth_real_lanczos_lowest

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
        intra_gap = float(max(0.0, evals[1] - e0)) if (compute_gap and len(evals) >= 2) else None
        p2d = evecs[0].reshape(ops0["du"], ops0["dd"])

        # Inter-sector triplet spin gap: E_0(n_up + 1, n_down - 1) - E_0(n_up, n_down) when n_up == n_down and hz == 0
        spin_gap: float | None = None
        if (
            compute_gap
            and abs(self.hz) < 1e-14
            and not self.has_layer_fields
            and self.n_up == self.n_down
            and self.n_up + 1 <= self.n_sites
            and self.n_down >= 1
        ):
            dim_sp = math.comb(self.n_sites, self.n_up + 1) * math.comb(self.n_sites, self.n_down - 1)
            if dim_sp <= self.MAX_SECTOR_ED_DIM:
                ops_sp = self._build_sector_ops_py(self.n_up + 1, self.n_down - 1)
                ev_sp, _, _ = _reorth_real_lanczos_lowest(
                    ops_sp["matvec"], ops_sp["dim"], num_eigs=1, max_iter=max_iter, tol=tol, seed=seed + 19
                )
                spin_gap = float(ev_sp[0]) - e0

        charge_gap: float | None = None
        if compute_charge_gap and self.n_elec >= 1 and self.n_elec + 1 <= 2 * self.n_sites:
            has_field = (abs(self.hz) > 1e-14) or self.has_layer_fields
            if has_field:
                def _min_energy_for_n(n_tot: int, seed_off: int) -> float | None:
                    best_e: float | None = None
                    u_lo = max(0, n_tot - self.n_sites)
                    u_hi = min(self.n_sites, n_tot)
                    for nu_s in range(u_lo, u_hi + 1):
                        nd_s = n_tot - nu_s
                        dim_s = math.comb(self.n_sites, nu_s) * math.comb(self.n_sites, nd_s)
                        if dim_s > self.MAX_SECTOR_ED_DIM:
                            return None
                        if nu_s == self.n_up and nd_s == self.n_down:
                            es_val = e0
                        else:
                            op_s = self._build_sector_ops_py(nu_s, nd_s)
                            ev_s, _, _ = _reorth_real_lanczos_lowest(
                                op_s["matvec"],
                                op_s["dim"],
                                num_eigs=1,
                                max_iter=max_iter,
                                tol=tol,
                                seed=seed + seed_off + 7 * nu_s,
                            )
                            es_val = float(ev_s[0])
                        if best_e is None or es_val < best_e:
                            best_e = es_val
                    return best_e

                e_n = _min_energy_for_n(self.n_elec, 23)
                e_p = _min_energy_for_n(self.n_elec + 1, 131)
                e_m = _min_energy_for_n(self.n_elec - 1, 237)
                if e_n is not None and e_p is not None and e_m is not None:
                    charge_gap = float(e_p + e_m - 2.0 * e_n)
            else:
                # Zero-field SU(2) symmetric case: minimal-|S_z| ground energies E_0(N+1) + E_0(N-1) - 2 E_0(N)
                nu_0 = (self.n_elec + 1) // 2
                nd_0 = self.n_elec // 2
                nu_p = (self.n_elec + 2) // 2
                nd_p = (self.n_elec + 1) // 2
                nu_m = self.n_elec // 2
                nd_m = (self.n_elec - 1) // 2
                if (
                    0 <= nu_0 <= self.n_sites
                    and 0 <= nd_0 <= self.n_sites
                    and 0 <= nu_p <= self.n_sites
                    and 0 <= nd_p <= self.n_sites
                    and 0 <= nu_m <= self.n_sites
                    and 0 <= nd_m <= self.n_sites
                ):
                    dim_0 = math.comb(self.n_sites, nu_0) * math.comb(self.n_sites, nd_0)
                    dim_p = math.comb(self.n_sites, nu_p) * math.comb(self.n_sites, nd_p)
                    dim_m = math.comb(self.n_sites, nu_m) * math.comb(self.n_sites, nd_m)
                    if max(dim_0, dim_p, dim_m) <= self.MAX_SECTOR_ED_DIM:
                        if (self.n_up == nu_0 and self.n_down == nd_0) or (
                            self.n_up == nd_0 and self.n_down == nu_0
                        ):
                            e0_min_sz = e0
                        else:
                            op_0 = self._build_sector_ops_py(nu_0, nd_0)
                            ev_0, _, _ = _reorth_real_lanczos_lowest(
                                op_0["matvec"], op_0["dim"], num_eigs=1, max_iter=max_iter, tol=tol, seed=seed + 23
                            )
                            e0_min_sz = float(ev_0[0])
                        op_p = self._build_sector_ops_py(nu_p, nd_p)
                        op_m = self._build_sector_ops_py(nu_m, nd_m)
                        ev_p, _, _ = _reorth_real_lanczos_lowest(op_p["matvec"], op_p["dim"], num_eigs=1, max_iter=max_iter, tol=tol, seed=seed + 31)
                        ev_m, _, _ = _reorth_real_lanczos_lowest(op_m["matvec"], op_m["dim"], num_eigs=1, max_iter=max_iter, tol=tol, seed=seed + 37)
                        charge_gap = float(ev_p[0]) + float(ev_m[0]) - 2.0 * e0_min_sz

        obs = self._evaluate_sector_wavefunction_observables(ops0, p2d)
        obs.update(
            {
                "family": "multilayer_hubbard_2d",
                "method": "ed",
                "lx": self.lx,
                "ly": self.ly,
                "n_layers": self.n_layers,
                "n_sites": self.n_sites,
                "num_qubits": self.P,
                "bc_x": self.bc_x,
                "bc_y": self.bc_y,
                "t": self.t,
                "t_prime": self.t_prime,
                "t_perp": self.t_perp,
                "U": self.U,
                "J_perp": self.J_perp,
                "V_perp": self.V_perp,
                "V_intra": self.V_intra,
                "delta_eps_inner": self.inner_minus_outer,
                "layer_potentials": list(self.layer_potentials),
                "hz": self.hz,
                "n_up": self.n_up,
                "n_down": self.n_down,
                "n_elec": self.n_elec,
                "filling": self.filling,
                "hole_doping": self.hole_doping,
                "sector_dimension": self.sector_dimension,
                "lanczos_iterations": int(iters),
                "energy": e0,
                "ground_energy": e0,
                "energy_per_site": e0 / float(self.n_sites),
                "energy_per_spin": e0 / float(self.P),
                "energy_variance": float(var_h),
                "converged": bool(conv_ed),
                "intra_sector_gap": intra_gap,
                "spin_gap": spin_gap,
                "charge_gap": charge_gap,
                "gap": spin_gap if spin_gap is not None else intra_gap,
                "backend": "python_multilayer_kronecker_lanczos",
                "elapsed_s": time.perf_counter() - t0,
            }
        )
        return self._augment_derived_diagnostics(obs)

    def _evaluate_sector_wavefunction_observables(
        self,
        ops0: Dict[str, Any],
        p2d: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Evaluates exact 1-RDMs `G_up, G_dn`, full `N_sites x N_sites` spin & density correlations,
        half-lattice entanglement entropy, and all Wick-subtracted connected pair channels in BLAS.
        """
        ns = self.n_sites
        st_u, st_d = ops0["st_u"], ops0["st_d"]
        map_u, map_d = ops0["map_u"], ops0["map_d"]
        bu, bd = ops0["bits_u"], ops0["bits_d"]
        du, dd = ops0["du"], ops0["dd"]

        p_sq = p2d * p2d
        w_u = np.sum(p_sq, axis=1)
        w_d = np.sum(p_sq, axis=0)

        occ_u = w_u @ bu
        occ_d = w_d @ bd
        site_density = occ_u + occ_d
        site_sz = 0.5 * (occ_u - occ_d)
        site_docc = np.array([float(bu[:, s] @ p_sq @ bd[:, s]) for s in range(ns)], dtype=np.float64)

        # Precompute single-spin 1-particle transition maps `A_{ab}^{(sigma)} = c_{a,sigma}^dag c_{b,sigma}`:
        # For a != b, maps row `r_b` (with bit b=1, bit a=0) to `r_a` with Jordan-Wigner sign.
        u_trans: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        d_trans: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for a in range(ns):
            for b in range(ns):
                if a == b:
                    idx_u = np.flatnonzero((st_u >> a) & 1)
                    u_trans[(a, a)] = (idx_u, idx_u, np.ones(len(idx_u), dtype=np.float64))
                    idx_d = np.flatnonzero((st_d >> a) & 1)
                    d_trans[(a, a)] = (idx_d, idx_d, np.ones(len(idx_d), dtype=np.float64))
                else:
                    lo, hi = (a, b) if a < b else (b, a)
                    btw = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
                    src_u = np.flatnonzero(((st_u >> b) & 1 == 1) & ((st_u >> a) & 1 == 0))
                    dst_u = np.array([map_u[int(st_u[i]) ^ (1 << a) ^ (1 << b)] for i in src_u], dtype=np.int32)
                    sgn_u = np.array(
                        [-1.0 if ((int(st_u[i]) & btw).bit_count() & 1) else 1.0 for i in src_u],
                        dtype=np.float64,
                    )
                    u_trans[(a, b)] = (src_u, dst_u, sgn_u)

                    src_d = np.flatnonzero(((st_d >> b) & 1 == 1) & ((st_d >> a) & 1 == 0))
                    dst_d = np.array([map_d[int(st_d[j]) ^ (1 << a) ^ (1 << b)] for j in src_d], dtype=np.int32)
                    sgn_d = np.array(
                        [-1.0 if ((int(st_d[j]) & btw).bit_count() & 1) else 1.0 for j in src_d],
                        dtype=np.float64,
                    )
                    d_trans[(a, b)] = (src_d, dst_d, sgn_d)

        # 1. Exact spin-resolved 1-RDMs G_up[a, b] = <c_{a,up}^dag c_{b,up}>, G_dn[a, b] = <c_{a,dn}^dag c_{b,dn}>
        g_up = np.zeros((ns, ns), dtype=np.float64)
        g_dn = np.zeros((ns, ns), dtype=np.float64)
        np.fill_diagonal(g_up, occ_u)
        np.fill_diagonal(g_dn, occ_d)
        for a in range(ns):
            for b in range(a + 1, ns):
                su, du_idx, sgn_u = u_trans[(a, b)]
                if len(su) > 0:
                    # sum_{r in su, col} sgn_u[r] * p2d[du_idx[r], col] * p2d[su[r], col]
                    v_u = float(np.sum(sgn_u * np.sum(p2d[du_idx] * p2d[su], axis=1)))
                    g_up[a, b] = v_u
                    g_up[b, a] = v_u
                sd, dd_idx, sgn_d = d_trans[(a, b)]
                if len(sd) > 0:
                    v_d = float(np.sum(sgn_d * np.sum(p2d[:, dd_idx] * p2d[:, sd], axis=0)))
                    g_dn[a, b] = v_d
                    g_dn[b, a] = v_d

        # Helper to evaluate exact 4-fermion expectation < (c_{a,up}^dag c_{c,up}) (c_{b,dn}^dag c_{d,dn}) >
        # via a single submatrix dot product (zero du x dd allocation!):
        #   <psi | A_{ac}^{(up)} x A_{bd}^{(dn)} | psi>
        #   = sum_{k, l} sgn_u[k] * sgn_d[l] * p2d[dst_u[k], dst_d[l]] * p2d[src_u[k], src_d[l]]
        #   = sgn_u @ ((p2d[dst_u][:, dst_d] * p2d[src_u][:, src_d]) @ sgn_d)
        four_pt_cache: Dict[Tuple[int, int, int, int], float] = {}

        def eval_ud_4pt(a: int, c: int, b: int, d: int) -> float:
            key = (a, c, b, d)
            if key in four_pt_cache:
                return four_pt_cache[key]
            # Symmetry under simultaneous (a<->c, b<->d) Hermitian conjugation in real wavefunction
            rev = (c, a, d, b)
            if rev in four_pt_cache:
                four_pt_cache[key] = four_pt_cache[rev]
                return four_pt_cache[rev]
            su, du_idx, sgn_u = u_trans[(a, c)]
            sd, dd_idx, sgn_d = d_trans[(b, d)]
            if len(su) == 0 or len(sd) == 0:
                four_pt_cache[key] = 0.0
                return 0.0
            lhs = p2d[du_idx][:, dd_idx]
            rhs = p2d[su][:, sd]
            val = float(sgn_u @ ((lhs * rhs) @ sgn_d))
            four_pt_cache[key] = val
            return val

        def singlet_pair_corr(a: int, b: int, c: int, d: int) -> Tuple[float, float, float]:
            """
            Returns `(raw, wick, conn)` for `<Delta_{ab}^dag Delta_{cd}>` where
            `Delta_{ab} = (c_{a,up} c_{b,dn} - c_{a,dn} c_{b,up}) / sqrt(2)`.
            """
            raw = 0.5 * (
                eval_ud_4pt(a, c, b, d)
                + eval_ud_4pt(a, d, b, c)
                + eval_ud_4pt(b, c, a, d)
                + eval_ud_4pt(b, d, a, c)
            )
            wick = 0.5 * (
                g_up[a, c] * g_dn[b, d]
                + g_up[a, d] * g_dn[b, c]
                + g_up[b, c] * g_dn[a, d]
                + g_up[b, d] * g_dn[a, c]
            )
            return raw, wick, raw - wick

        # 2. Full N_sites x N_sites isotropic spin correlation matrix <S_a . S_b>
        uu = (bu.T * w_u[None, :]) @ bu
        dd_m = (bd.T * w_d[None, :]) @ bd
        ud = bu.T @ p_sq @ bd
        spin_corr = 0.25 * (uu + dd_m - ud - ud.T)
        for s in range(ns):
            spin_corr[s, s] = 0.75 * float(site_density[s] - 2.0 * site_docc[s])
        for a in range(ns):
            for b in range(a + 1, ns):
                # 0.5 * <(S_a^+ S_b^- + S_a^- S_b^+)> = -0.5 * (<c_au^dag c_bu c_bd^dag c_ad> + <c_bu^dag c_au c_ad^dag c_bd>)
                # Note real wavefunction => both terms equal -eval_ud_4pt(a, b, b, a)
                xy = -eval_ud_4pt(a, b, b, a)
                spin_corr[a, b] += xy
                spin_corr[b, a] += xy

        # 3. Non-local on-site s-wave connected pair sum: (1/N_sites) sum_{a != b} (<c_au^dag c_bu c_ad^dag c_bd> - G_u(a,b)G_d(a,b))
        onsite_swave_nonlocal_sum = 0.0
        for a in range(ns):
            for b in range(a + 1, ns):
                conn_ab = eval_ud_4pt(a, b, a, b) - g_up[a, b] * g_dn[a, b]
                onsite_swave_nonlocal_sum += 2.0 * conn_ab
        onsite_swave_nonlocal_sum /= float(ns)

        # 4. Interlayer vertical-rung singlet (s_+-) correlation matrix & site-disjoint non-local profiles
        v_rungs = self.interlayer_vertical_rungs()
        n_vr = len(v_rungs)
        vr_mat_conn = np.zeros((n_vr, n_vr), dtype=np.float64)
        vr_mat_raw = np.zeros((n_vr, n_vr), dtype=np.float64)
        for i in range(n_vr):
            sa, sb, _, _, _ = v_rungs[i]
            for j in range(i, n_vr):
                sc, sd_s, _, _, _ = v_rungs[j]
                raw_v, _, conn_v = singlet_pair_corr(sa, sb, sc, sd_s)
                vr_mat_raw[i, j] = vr_mat_raw[j, i] = raw_v
                vr_mat_conn[i, j] = vr_mat_conn[j, i] = conn_v

        # 5. For Bilayer (n_layers == 2), exact Bonding (k_z = 0) / Antibonding (k_z = pi) s_+- band-pair diagnostics:
        #    Delta_{B,r} = c_{B,r,up} c_{B,r,dn}, Delta_{A,r} = c_{A,r,up} c_{A,r,dn}
        #    with c_{B/A,r,s} = (c_{r,0,s} +- c_{r,1,s}) / sqrt(2):
        #    Notice: Delta_{B,r} - Delta_{A,r} = (c_{r,0,up} c_{r,1,dn} - c_{r,0,dn} c_{r,1,up}) = sqrt(2) * Delta_perp(r)!
        #    And Delta_{B,r} + Delta_{A,r} = c_{r,0,up} c_{r,0,dn} + c_{r,1,up} c_{r,1,dn} = Delta_{s,r0} + Delta_{s,r1}!
        band_pair_stats = self._compute_bilayer_band_pairing_from_site_corrs(
            eval_ud_4pt, g_up, g_dn
        )

        # 6. Intralayer bond-singlet correlation matrix (for all in-plane NN bonds across layers)
        in_bonds = self.intralayer_nn_bonds()
        n_ib = len(in_bonds)
        ib_mat_conn = np.zeros((n_ib, n_ib), dtype=np.float64)
        for i in range(n_ib):
            sa, sb, _, _ = in_bonds[i]
            for j in range(i, n_ib):
                sc, sd_s, _, _ = in_bonds[j]
                _, _, conn_v = singlet_pair_corr(sa, sb, sc, sd_s)
                ib_mat_conn[i, j] = ib_mat_conn[j, i] = conn_v

        # 7. Exact half-system von Neumann entanglement entropy across s < N_sites // 2
        half_cut_entropy = self._compute_half_cut_entropy(p2d, st_u, st_d)

        out = {
            "site_density": site_density.tolist(),
            "site_sz": site_sz.tolist(),
            "site_double_occupancy": site_docc.tolist(),
            "spin_corr_matrix": spin_corr.tolist(),
            "pair_onsite_swave_nonlocal_sum": float(onsite_swave_nonlocal_sum),
            "pair_interlayer_rung_matrix_conn": vr_mat_conn.tolist(),
            "pair_interlayer_rung_matrix_raw": vr_mat_raw.tolist(),
            "pair_intralayer_bond_matrix_conn": ib_mat_conn.tolist(),
            "half_cut_entropy": half_cut_entropy,
        }
        out.update(band_pair_stats)
        return out

    def _compute_bilayer_band_pairing_from_site_corrs(
        self,
        eval_ud_4pt_fn,
        g_up: np.ndarray,
        g_dn: np.ndarray,
    ) -> Dict[str, Any]:
        """
        For `n_layers == 2`, evaluates exact non-local (`r != r'`) connected band-pair sums
        `P_{BB}^{conn}`, `P_{AA}^{conn}`, and interband `P_{BA}^{conn}` (`< 0` for `s_+-` pairing)
        using `Delta_{B,r} = 0.5*(Delta_{s,r0} + Delta_{s,r1} + sqrt(2)*Delta_perp(r))` and
              `Delta_{A,r} = 0.5*(Delta_{s,r0} + Delta_{s,r1} - sqrt(2)*Delta_perp(r))`.
        """
        if self.n_layers != 2:
            return {
                "pair_band_BB_nonlocal_sum": None,
                "pair_band_AA_nonlocal_sum": None,
                "pair_band_BA_interband_nonlocal_sum": None,
                "pair_spm_band_contrast_nonlocal_sum": None,
            }

        # Precompute for every column r = (x, y) -> sites (s0, s1) and r' != r -> (t0, t1):
        # Define connected `C_ud(a, b; c, d) = <c_{a,up}^dag c_{c,up} c_{b,dn}^dag c_{d,dn}> - G_up(a,c)*G_dn(b,d)`
        cols = [(x, y, self.site_index(x, y, 0), self.site_index(x, y, 1)) for x in range(self.lx) for y in range(self.ly)]
        n_col = len(cols)
        if n_col < 2:
            return {
                "pair_band_BB_nonlocal_sum": 0.0,
                "pair_band_AA_nonlocal_sum": 0.0,
                "pair_band_BA_interband_nonlocal_sum": 0.0,
                "pair_spm_band_contrast_nonlocal_sum": 0.0,
            }

        def c_conn(a: int, b: int, c: int, d: int) -> float:
            return float(eval_ud_4pt_fn(a, c, b, d) - g_up[a, c] * g_dn[b, d])

        sum_bb = 0.0
        sum_aa = 0.0
        sum_ba = 0.0
        # c_{B,r,s} = (c_{r0,s} + c_{r1,s})/sqrt(2), c_{A,r,s} = (c_{r0,s} - c_{r1,s})/sqrt(2)
        # => Delta_{alpha, r} = c_{alpha, r, up} c_{alpha, r, dn} = 0.5 * sum_{l1, l2 in {0,1}} sgn_alpha(l1)*sgn_alpha(l2) c_{r,l1,up} c_{r,l2,dn}
        sgns = {"B": (1.0, 1.0), "A": (1.0, -1.0)}
        for i in range(n_col):
            _, _, s0, s1 = cols[i]
            s_pair = (s0, s1)
            for j in range(n_col):
                if i == j:
                    continue
                _, _, t0, t1 = cols[j]
                t_pair = (t0, t1)
                for b_lhs, b_rhs, target in (("B", "B", "BB"), ("A", "A", "AA"), ("B", "A", "BA")):
                    sl = sgns[b_lhs]
                    sr = sgns[b_rhs]
                    acc = 0.0
                    for l1 in (0, 1):
                        for l2 in (0, 1):
                            for m1 in (0, 1):
                                for m2 in (0, 1):
                                    acc += 0.25 * sl[l1] * sl[l2] * sr[m1] * sr[m2] * c_conn(
                                        s_pair[l1], s_pair[l2], t_pair[m1], t_pair[m2]
                                    )
                    if target == "BB":
                        sum_bb += acc
                    elif target == "AA":
                        sum_aa += acc
                    else:
                        sum_ba += acc

        norm = float(n_col)
        p_bb = sum_bb / norm
        p_aa = sum_aa / norm
        p_ba = sum_ba / norm
        # Exact identity check: <(Delta_B - Delta_A)_r^dag (Delta_B - Delta_A)_{r'}> = P_BB + P_AA - 2 P_BA = 2 * P_perp(r, r')!
        return {
            "pair_band_BB_nonlocal_sum": float(p_bb),
            "pair_band_AA_nonlocal_sum": float(p_aa),
            "pair_band_BA_interband_nonlocal_sum": float(p_ba),
            "pair_spm_band_contrast_nonlocal_sum": float(p_bb + p_aa - 2.0 * p_ba),
        }

    def _compute_half_cut_entropy(
        self,
        p2d: np.ndarray,
        st_u: np.ndarray,
        st_d: np.ndarray,
    ) -> float:
        """Exact von Neumann entanglement entropy across whole-site half cut s < N_sites // 2."""
        la = self.n_sites // 2
        if la <= 0 or la >= self.n_sites:
            return 0.0
        lb = self.n_sites - la
        mask_a = (1 << la) - 1
        du, dd = p2d.shape
        ua_arr = st_u & mask_a
        ub_arr = st_u >> la
        nua_arr = np.array([int(x).bit_count() for x in ua_arr], dtype=np.int32)
        da_arr = st_d & mask_a
        db_arr = st_d >> la
        nda_arr = np.array([int(x).bit_count() for x in da_arr], dtype=np.int32)

        blocks: Dict[Tuple[int, int], List[Tuple[int, int, float]]] = {}
        l_maps: Dict[Tuple[int, int], Dict[int, int]] = {}
        r_maps: Dict[Tuple[int, int], Dict[int, int]] = {}
        nu_tot = self.n_up

        for iu in range(du):
            ua, ub, nua = int(ua_arr[iu]), int(ub_arr[iu]), int(nua_arr[iu])
            nub = nu_tot - nua
            row = p2d[iu]
            nz_d = np.flatnonzero(np.abs(row) > 1e-16)
            for id_ in nz_d:
                da, db, nda = int(da_arr[id_]), int(db_arr[id_]), int(nda_arr[id_])
                sgn = -1.0 if ((nda * nub) & 1) else 1.0
                key = (nua, nda)
                ca = (ua << la) | da
                cb = (ub << lb) | db
                lm = l_maps.setdefault(key, {})
                rm = r_maps.setdefault(key, {})
                ia = lm.setdefault(ca, len(lm))
                ib = rm.setdefault(cb, len(rm))
                blocks.setdefault(key, []).append((ia, ib, sgn * float(row[id_])))

        s_vn = 0.0
        for key, entries in blocks.items():
            mat = np.zeros((len(l_maps[key]), len(r_maps[key])), dtype=np.float64)
            for ia, ib, amp in entries:
                mat[ia, ib] += amp
            sv = np.linalg.svd(mat, compute_uv=False)
            p_sv = sv * sv
            p_pos = p_sv[p_sv > 1e-15]
            s_vn -= float(np.sum(p_pos * np.log(p_pos)))
        return float(s_vn)

    def _augment_derived_diagnostics(self, res: Dict[str, Any]) -> Dict[str, Any]:
        """Computes layer-resolved fillings, self-doping, site-disjoint pairing channels, and regime labels."""
        site_n = np.asarray(res["site_density"], dtype=np.float64)
        site_docc = np.asarray(res["site_double_occupancy"], dtype=np.float64)
        spin_corr = np.asarray(res["spin_corr_matrix"], dtype=np.float64)
        vr_conn = np.asarray(res["pair_interlayer_rung_matrix_conn"], dtype=np.float64)
        ib_conn = np.asarray(res["pair_intralayer_bond_matrix_conn"], dtype=np.float64)

        total_spin_s2 = max(0.0, float(np.sum(spin_corr)))
        s_eff = 0.5 * (-1.0 + math.sqrt(1.0 + 4.0 * total_spin_s2))

        # 1. Layer-resolved averages (l = 0 .. n_layers - 1)
        layer_densities: List[float] = []
        layer_hole_dopings: List[float] = []
        layer_double_occ: List[float] = []
        layer_local_moment_s2: List[float] = []
        layer_nn_spin_corr: List[float] = []

        in_bonds = self.intralayer_nn_bonds()
        for ell in range(self.n_layers):
            l_sites = [self.site_index(x, y, ell) for x in range(self.lx) for y in range(self.ly)]
            nl = float(np.mean(site_n[l_sites]))
            dl = float(np.mean(site_docc[l_sites]))
            layer_densities.append(nl)
            layer_hole_dopings.append(1.0 - nl)
            layer_double_occ.append(dl)
            layer_local_moment_s2.append(0.75 * (nl - 2.0 * dl))
            lb = [(a, b) for a, b, b_l, _ in in_bonds if b_l == ell]
            layer_nn_spin_corr.append(float(np.mean([spin_corr[a, b] for a, b in lb])) if lb else 0.0)

        # Trilayer / multilayer inner-vs-outer differentiation
        outer_density = 0.5 * (layer_densities[0] + layer_densities[-1])
        outer_mirror_asym = abs(layer_densities[0] - layer_densities[-1])
        if self.n_layers >= 3:
            inner_density = float(np.mean(layer_densities[1:-1]))
            inner_outer_diff = inner_density - outer_density
        else:
            inner_density = None
            inner_outer_diff = 0.0

        # 2. Interlayer vertical-rung spin correlations & site-disjoint non-local interlayer s_+- pairing
        v_rungs = self.interlayer_vertical_rungs()
        interlayer_spin_corrs = [float(spin_corr[sa, sb]) for sa, sb, _, _, _ in v_rungs]
        mean_interlayer_spin = float(np.mean(interlayer_spin_corrs)) if interlayer_spin_corrs else 0.0
        mean_intralayer_spin = float(np.mean([spin_corr[a, b] for a, b, _, _ in in_bonds])) if in_bonds else 0.0

        disjoint_vr_vals: List[float] = []
        disjoint_vr_nn_vals: List[float] = []
        vr_by_r: Dict[int, List[float]] = {}
        n_vr = len(v_rungs)
        nonlocal_vr_sum = 0.0
        for i in range(n_vr):
            sa, sb, xi, yi, li = v_rungs[i]
            set_i = {sa, sb}
            for j in range(i + 1, n_vr):
                sc, sd_s, xj, yj, lj = v_rungs[j]
                if set_i & {sc, sd_s}:
                    continue  # skip site-sharing adjacent-layer rungs at the same (x, y) in trilayers
                v = float(vr_conn[i, j])
                disjoint_vr_vals.append(v)
                nonlocal_vr_sum += 2.0 * v
                dx = min(abs(xi - xj), self.lx - abs(xi - xj)) if self.periodic_x else abs(xi - xj)
                dy = min(abs(yi - yj), self.ly - abs(yi - yj)) if self.periodic_y else abs(yi - yj)
                dist = dx + dy + abs(li - lj)
                if dist > 0:
                    vr_by_r.setdefault(dist, []).append(v)
                if (dx + dy) == 1 and li == lj:
                    disjoint_vr_nn_vals.append(v)

        nonlocal_vr_sum = nonlocal_vr_sum / float(max(1, n_vr))
        mean_vr_disjoint = float(np.mean(disjoint_vr_vals)) if disjoint_vr_vals else 0.0
        mean_vr_nn = float(np.mean(disjoint_vr_nn_vals)) if disjoint_vr_nn_vals else mean_vr_disjoint
        vr_r_keys = sorted(vr_by_r.keys())
        vr_r_profile = [float(np.mean(vr_by_r[r])) for r in vr_r_keys]

        # 3. Intralayer site-disjoint parallel vs orthogonal (d_{x^2-y^2} sign-reversal) bond-singlet pairing
        n_ib = len(in_bonds)
        par_same_layer: List[float] = []
        perp_same_layer: List[float] = []
        par_by_r: Dict[int, List[float]] = {}
        perp_by_r: Dict[int, List[float]] = {}
        layer_par_vals: List[List[float]] = [[] for _ in range(self.n_layers)]
        layer_perp_vals: List[List[float]] = [[] for _ in range(self.n_layers)]
        for i in range(n_ib):
            sa, sb, li, ori_i = in_bonds[i]
            xi, yi, _ = self.site_coords(sa)
            set_i = {sa, sb}
            for j in range(i + 1, n_ib):
                sc, sd_s, lj, ori_j = in_bonds[j]
                if li != lj or (set_i & {sc, sd_s}):
                    continue  # strictly same-layer AND site-disjoint (4 distinct sites!)
                xj, yj, _ = self.site_coords(sc)
                dx = min(abs(xi - xj), self.lx - abs(xi - xj)) if self.periodic_x else abs(xi - xj)
                dy = min(abs(yi - yj), self.ly - abs(yi - yj)) if self.periodic_y else abs(yi - yj)
                dist = max(1, dx + dy)
                v = float(ib_conn[i, j])
                if ori_i == ori_j:
                    par_same_layer.append(v)
                    layer_par_vals[li].append(v)
                    par_by_r.setdefault(dist, []).append(v)
                else:
                    perp_same_layer.append(v)
                    layer_perp_vals[li].append(v)
                    perp_by_r.setdefault(dist, []).append(v)

        mean_intra_par = float(np.mean(par_same_layer)) if par_same_layer else 0.0
        mean_intra_perp = float(np.mean(perp_same_layer)) if perp_same_layer else 0.0
        par_r_keys = sorted(par_by_r.keys())
        par_r_prof = [float(np.mean(par_by_r[r])) for r in par_r_keys]
        perp_r_keys = sorted(perp_by_r.keys())
        perp_r_prof = [float(np.mean(perp_by_r[r])) for r in perp_r_keys]

        # 4. Plaquette d_{x^2-y^2} (B_{1g}) vs extended-s (A_{1g}) connected pairing (both intra-plaquette
        #    site-disjoint opposite-edge projection and full plaquette connected form factor)
        bond_to_idx: Dict[Tuple[int, int], int] = {(a, b): k for k, (a, b, _, _) in enumerate(in_bonds)}
        plaqs = self.plaquettes_2x2()
        plaq_dwave_vals: List[float] = []
        plaq_exts_vals: List[float] = []
        plaq_disjoint_dwave_vals: List[float] = []
        layer_plaq_dwave: List[List[float]] = [[] for _ in range(self.n_layers)]
        for pq in plaqs:
            bx0, bx1 = pq["x_bonds"]
            by0, by1 = pq["y_bonds"]
            if bx0 not in bond_to_idx or bx1 not in bond_to_idx or by0 not in bond_to_idx or by1 not in bond_to_idx:
                continue
            ix0, ix1 = bond_to_idx[bx0], bond_to_idx[bx1]
            iy0, iy1 = bond_to_idx[by0], bond_to_idx[by1]
            idxs = (ix0, ix1, iy0, iy1)
            d_sgns = (+0.5, +0.5, -0.5, -0.5)
            s_sgns = (+0.5, +0.5, +0.5, +0.5)
            pd_full = 0.0
            ps_full = 0.0
            for a_i in range(4):
                for b_i in range(4):
                    c_val = float(ib_conn[idxs[a_i], idxs[b_i]])
                    pd_full += d_sgns[a_i] * d_sgns[b_i] * c_val
                    ps_full += s_sgns[a_i] * s_sgns[b_i] * c_val
            # Strictly site-disjoint opposite-edge parallel average: 0.5 * (P(bx0, bx1) + P(by0, by1))
            pd_disj = 0.5 * (float(ib_conn[ix0, ix1]) + float(ib_conn[iy0, iy1]))
            plaq_dwave_vals.append(pd_full)
            plaq_exts_vals.append(ps_full)
            plaq_disjoint_dwave_vals.append(pd_disj)
            layer_plaq_dwave[int(pq["layer"])].append(pd_disj)

        # Effective intralayer d-wave non-local score:
        #   On >= 3x2 planes where site-disjoint perpendicular bonds exist:
        #     `dwave_nonlocal_score = 0.5 * (mean_intra_par - mean_intra_perp)` (> 0 when par > 0 and perp < 0!)
        #   On 2x2 planes (where every x-bond shares a corner with every y-bond):
        #     uses opposite-edge site-disjoint parallel singlet correlation `mean_intra_par`.
        has_disjoint_perp = len(perp_same_layer) > 0
        intralayer_dwave_sign_reversal = bool(
            has_disjoint_perp and mean_intra_par > 1e-4 and mean_intra_perp < -1e-4
        )
        dwave_nonlocal_score = (
            0.5 * (mean_intra_par - mean_intra_perp) if has_disjoint_perp else mean_intra_par
        )

        layer_dwave_disjoint = [
            (float(np.mean(vals)) if vals else 0.0) for vals in layer_plaq_dwave
        ]

        # Regime & dominant short-range pairing symmetry classification
        is_noninteracting = (
            abs(self.U) < 1e-12
            and abs(self.J_perp) < 1e-12
            and abs(self.V_perp) < 1e-12
            and abs(self.V_intra) < 1e-12
        )
        p_swave = float(res["pair_onsite_swave_nonlocal_sum"])
        p_bb = res.get("pair_band_BB_nonlocal_sum")
        p_aa = res.get("pair_band_AA_nonlocal_sum")
        p_ba = res.get("pair_band_BA_interband_nonlocal_sum")
        spm_sign_verified = bool(
            not is_noninteracting
            and p_ba is not None
            and p_bb is not None
            and p_aa is not None
            and float(p_ba) < -1e-5
            and max(float(p_bb), float(p_aa)) > 1e-5
            and (float(p_bb) + float(p_aa)) > 0.0
        )
        if is_noninteracting:
            dominant_channel = "noninteracting_wick_zero"
        elif self.U < -1e-9 and p_swave > max(mean_vr_nn, dwave_nonlocal_score):
            dominant_channel = "attractive_onsite_swave"
        elif abs(self.hole_doping) < 1e-9 and self.U > 0.0:
            if mean_interlayer_spin < -0.45:
                dominant_channel = "half_filled_interlayer_rung_singlet_insulator"
            else:
                dominant_channel = "half_filled_multilayer_antiferromagnetic_mott"
        elif mean_vr_nn > max(1e-4, dwave_nonlocal_score) and spm_sign_verified:
            dominant_channel = "interlayer_singlet_spm_wave_dominant"
        elif mean_vr_nn > max(1e-4, dwave_nonlocal_score):
            dominant_channel = "interlayer_singlet_dominant"
        elif intralayer_dwave_sign_reversal or (not has_disjoint_perp and dwave_nonlocal_score > max(1e-4, mean_vr_nn)):
            dominant_channel = "intralayer_dwave_bond_singlet_dominant"
        elif mean_interlayer_spin < -0.35 and mean_vr_nn <= 1e-4:
            dominant_channel = "overdimerized_rung_singlet_regime"
        else:
            dominant_channel = "correlated_multilayer_crossover"
        for arr_k in (
            "site_density",
            "site_sz",
            "site_double_occupancy",
            "mps_bond_entropies",
            "spin_corr_matrix",
            "pair_interlayer_rung_matrix_conn",
            "pair_interlayer_rung_matrix_raw",
            "pair_intralayer_bond_matrix_conn",
        ):
            if arr_k in res and isinstance(res[arr_k], np.ndarray):
                res[arr_k] = res[arr_k].tolist()

        res.update(
            {
                "fermion_parity": float(
                    res.get("fermion_parity_expectation", 1.0 if (self.n_elec % 2 == 0) else -1.0)
                ),
                "n_elec_expectation": float(res.get("measured_n_elec", float(self.n_elec))),
                "total_spin_s2": total_spin_s2,
                "effective_total_spin_S": s_eff,
                "layer_densities": layer_densities,
                "layer_occupancies": layer_densities,
                "layer_hole_dopings": layer_hole_dopings,
                "layer_double_occupancies": layer_double_occ,
                "layer_local_moment_s2": layer_local_moment_s2,
                "layer_nn_spin_corr": layer_nn_spin_corr,
                "outer_plane_density": outer_density,
                "inner_plane_density": inner_density,
                "inner_outer_density_diff": inner_outer_diff,
                "outer_layer_mirror_asymmetry": outer_mirror_asym,
                "mean_intralayer_nn_spin_corr": mean_intralayer_spin,
                "mean_interlayer_rung_spin_corr": mean_interlayer_spin,
                "interlayer_spin_dot_mean": mean_interlayer_spin,
                "pair_interband_BA_conn": p_ba,
                "pair_interlayer_local_rung_mean": float(np.mean(np.diag(vr_conn))) if n_vr > 0 else 0.0,
                "pair_interlayer_nonlocal_disjoint_mean": mean_vr_disjoint,
                "pair_interlayer_nonlocal_nn_mean": mean_vr_nn,
                "pair_interlayer_nonlocal_sum": nonlocal_vr_sum,
                "pair_interlayer_distances": vr_r_keys,
                "interlayer_pair_distances": vr_r_keys,
                "pair_interlayer_by_distance": vr_r_profile,
                "pair_interlayer_profile_conn": vr_r_profile,
                "pair_intralayer_parallel_disjoint_mean": mean_intra_par,
                "pair_intralayer_perp_disjoint_mean": mean_intra_perp,
                "intralayer_parallel_distances": par_r_keys,
                "pair_intralayer_parallel_profile_conn": par_r_prof,
                "intralayer_perp_distances": perp_r_keys,
                "pair_intralayer_perp_profile_conn": perp_r_prof,
                "has_site_disjoint_perp_bonds": has_disjoint_perp,
                "intralayer_dwave_sign_reversal": intralayer_dwave_sign_reversal,
                "intralayer_d_wave_sign_reversal_verified": intralayer_dwave_sign_reversal,
                "s_pm_sign_reversal_verified": spm_sign_verified,
                "pair_intralayer_dwave_nonlocal_score": dwave_nonlocal_score,
                "pair_plaquette_dwave_conn_mean": float(np.mean(plaq_dwave_vals)) if plaq_dwave_vals else 0.0,
                "pair_plaquette_ext_s_conn_mean": float(np.mean(plaq_exts_vals)) if plaq_exts_vals else 0.0,
                "layer_pair_dwave_disjoint_mean": layer_dwave_disjoint,
                "dominant_pairing_regime": dominant_channel,
                "dominant_pairing_candidate": dominant_channel,
            }
        )
        return res


# ============================================================================
# 12-Coset Z_2^F / 4-Coset U(1)_N Fermionic CAMPS & 2-Site DMRG for Multilayers
# ============================================================================
def _build_multilayer_camps_seed_states(model: MultilayerHubbardModel, chi_max: int, seed: int) -> List[List[int]]:
    """Builds `K = min(max(4, chi_max), 8)` parity-exact canonical `(n_up, n_down)` Slater seeds for multilayer CAMPS/MPS."""
    ns = model.n_sites
    p = model.P
    k_states = min(max(4, int(chi_max)), 8)
    up_order: List[int] = []
    dn_order: List[int] = []
    for s in range(ns):
        x, y, ell = model.site_coords(s)
        if ((x + y + ell) & 1) == 0:
            up_order.append(s)
        else:
            dn_order.append(s)
    up_full = up_order + [s for s in dn_order]
    dn_full = dn_order + [s for s in up_order]

    def _bits_from_sites(u_sites: Sequence[int], d_sites: Sequence[int]) -> List[int]:
        bits = [0] * p
        for s in u_sites:
            bits[model.mode_index(s, 0)] = 1
        for s in d_sites:
            bits[model.mode_index(s, 1)] = 1
        return bits

    col_u_a = [col * model.n_layers + ((col) % model.n_layers) for col in range(model.n_plane_sites)]
    col_d_a = [col * model.n_layers + ((col + 1) % model.n_layers) for col in range(model.n_plane_sites)]
    col_u_b = [col * model.n_layers + ((col + 1) % model.n_layers) for col in range(model.n_plane_sites)]
    col_d_b = [col * model.n_layers + ((col) % model.n_layers) for col in range(model.n_plane_sites)]
    rem_u_a = col_u_a + [s for s in range(ns) if s not in col_u_a]
    rem_d_a = col_d_a + [s for s in range(ns) if s not in col_d_a]
    rem_u_b = col_u_b + [s for s in range(ns) if s not in col_u_b]
    rem_d_b = col_d_b + [s for s in range(ns) if s not in col_d_b]

    seeds: List[List[int]] = [
        _bits_from_sites(up_full[: model.n_up], dn_full[: model.n_down]),
        _bits_from_sites(dn_full[: model.n_up], up_full[: model.n_down]),
        _bits_from_sites(rem_u_a[: model.n_up], rem_d_a[: model.n_down]),
        _bits_from_sites(rem_u_b[: model.n_up], rem_d_b[: model.n_down]),
    ]
    rng = np.random.default_rng(seed + 131)
    while len(seeds) < k_states:
        u_pick = rng.choice(ns, size=model.n_up, replace=False).tolist() if model.n_up > 0 else []
        d_pick = rng.choice(ns, size=model.n_down, replace=False).tolist() if model.n_down > 0 else []
        seeds.append(_bits_from_sites(u_pick, d_pick))
    return seeds[:k_states]


def _build_multilayer_multi_slater_tensors(
    p: int,
    basis_states: Sequence[Sequence[int]],
    chi_max: int,
    seed: int,
) -> List[np.ndarray]:
    """
    Builds parity-graded multi-Slater initial MPS tensors in the exact canonical `(n_up, n_down)`
    sector with tiny cumulative-`Z_2^F`-preserving off-diagonal mixing (`0.025`) so 2-site DMRG /
    CAMPS never stagnates on multi-qubit hops while keeping `<(-1)^N> == (-1)^{N_elec}` exact!
    """
    k = len(basis_states)
    rng = np.random.default_rng(seed + 509)
    amps = rng.normal(size=k) + 0.3j * rng.normal(size=k)
    amps[0] = 1.5 + 0.0j
    amps /= float(np.linalg.norm(amps))
    cum_par = np.array([np.cumsum(st, dtype=np.int64) & 1 for st in basis_states], dtype=np.int64)

    tensors: List[np.ndarray] = []
    for q in range(p):
        dl = 1 if q == 0 else k
        dr = 1 if q == p - 1 else k
        ten = np.zeros((dl, 2, dr), dtype=np.complex128)
        for m, st in enumerate(basis_states):
            occ_b = int(st[q])
            rl = 0 if q == 0 else m
            rr = 0 if q == p - 1 else m
            ten[rl, occ_b, rr] += amps[m] if q == 0 else 1.0
            if dl > 1 and dr > 1:
                tp = int(cum_par[m, q])
                partners = [kp for kp in range(dr) if kp != rr and int(cum_par[kp, q]) == tp]
                if partners:
                    kp_sel = partners[m % len(partners)]
                    ten[rl, occ_b, kp_sel] += 0.025 * (rng.normal() + 0.5j * rng.normal())
        tensors.append(ten)

    for q in range(p - 1):
        dl, _, dr = tensors[q].shape
        u, sv, vh = np.linalg.svd(tensors[q].reshape(dl * 2, dr), full_matrices=False)
        rk = max(1, min(int(chi_max), len(sv)))
        tensors[q] = u[:, :rk].reshape(dl, 2, rk)
        tensors[q + 1] = np.tensordot(np.diag(sv[:rk]) @ vh[:rk, :], tensors[q + 1], axes=([1], [0]))
    return tensors


def run_multilayer_hubbard_camps(
    model: MultilayerHubbardModel,
    *,
    method: str = "camps",
    chi_max: int = 32,
    n_sweeps: int = 8,
    n_trials: int = 1,
    penalty_weight: float | None = None,
    compute_variance: bool = True,
    seed: int = 42,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Runs 12-coset Grassmann-even (`Z_2^F`) Fermionic CAMPS (`method='camps'`),
    4-coset `U(1)_N` Fermionic CAMPS (`method='camps_u1'`), or standard 2-site DMRG (`method='mps'`)
    on `MultilayerHubbardModel`, evaluating unpenalized `<H>`, `<H^2> - <H>^2`, `<(-1)^N>`,
    layer-resolved fillings/spin correlations, and Wick-subtracted `s_+-` & `d`-wave pair channels.
    """
    m_raw = str(method).strip().lower()
    if m_raw in ("camps", "fermionic_camps", "cagmps"):
        m_norm = "camps"
        cpp_mode = 2
    elif m_raw in ("camps_u1", "fermionic_camps_u1"):
        m_norm = "camps_u1"
        cpp_mode = 1
    elif m_raw in ("mps", "dmrg", "fermionic_mps"):
        m_norm = "mps"
        cpp_mode = 0
    else:
        raise ValueError(f"Unsupported multilayer solver method {method!r} (use 'camps', 'camps_u1', or 'mps')")

    links = links_between_groups(model.charge_components())
    if use_cpp and HAS_CPP and not model.has_layer_fields and not links:  # the C++ solver has no start state for groups without hopping between them
        eng = _cpp.MultilayerHubbardCpp(
            model.lx,
            model.ly,
            model.n_layers,
            model.periodic_x,
            model.periodic_y,
            model.t,
            model.t_prime,
            model.t_perp,
            model.U,
            model.J_perp,
            model.V_perp,
            model.V_intra,
            list(model.layer_potentials),
            model.hz,
            model.n_up,
            model.n_down,
        )
        raw_cpp = dict(
            eng.run_camps(
                chi_max=int(chi_max),
                n_sweeps=int(n_sweeps),
                mode=int(cpp_mode),
                penalty_weight=-1.0 if penalty_weight is None else float(penalty_weight),
                compute_variance=bool(compute_variance),
                seed=int(seed),
                n_trials=int(max(1, n_trials)),
            )
        )
        return model._augment_derived_diagnostics(raw_cpp)

    t0 = time.perf_counter()
    max_abs_lp = max((abs(float(v)) for v in model.layer_potentials), default=0.0)
    max_abs_lf = max((abs(float(v)) for v in model.layer_fields), default=0.0)
    scale = max(
        1.0,
        abs(model.t)
        + abs(model.t_prime)
        + abs(model.t_perp)
        + abs(model.U)
        + abs(model.J_perp)
        + abs(model.V_perp)
        + abs(model.V_intra)
        + abs(model.hz)
        + max_abs_lp
        + max_abs_lf,
    )
    lam = float(penalty_weight) if penalty_weight is not None else max(10.0, 6.0 * scale)

    c_phys, h_phys = model.physical_hamiltonian_pauli_table()
    c_pen, h_pen = model.build_pauli_hamiltonian(penalty_weight=lam)
    gen_model = _PenalizedFermionPauliAdapter(model.P, h_pen, phys_table=h_phys, phys_const=c_phys)

    cosets = (
        CL2_PARITY_EVEN_FERMION_COSETS
        if m_norm == "camps"
        else (CL2_U1_NUMBER_CONSERVING_COSETS if m_norm == "camps_u1" else None)
    )
    camps_mode = "mps" if m_norm == "mps" else "camps"

    best_solver: CliffordAugmentedMPS | None = None
    best_out: Dict[str, Any] | None = None
    tot_trials = max(1, int(n_trials))
    gen_model.n_trials = tot_trials
    for tr in range(tot_trials + bool(links)):
        gen_model.trial_idx = min(tr, tot_trials - 1)
        tr_seed = int(seed) + 1009 * tr
        seeds_b = _build_multilayer_camps_seed_states(model, int(chi_max), tr_seed)
        rot_seeds = seeds_b[tr % len(seeds_b) :] + seeds_b[: tr % len(seeds_b)]
        init_ten = _build_multilayer_multi_slater_tensors(model.P, rot_seeds, int(chi_max), tr_seed)
        if tr == tot_trials:
            modes = [(model.mode_index(i, s), model.mode_index(j, s)) for i, j in links for s in (0, 1)]
            largest = max(abs(v) for v in (model.t, model.t_prime, model.t_perp, model.U, model.J_perp, model.V_perp, model.V_intra, model.hz, max_abs_lp, max_abs_lf))
            init_ten = start_state_between_groups(h_pen, modes, largest, chi_max=int(chi_max), seed=tr_seed)
        slv = CliffordAugmentedMPS(
            gen_model,  # type: ignore[arg-type]
            chi_max=int(chi_max),
            mode=camps_mode,
            use_flux_init=False,
            init_tensors=init_ten,
            cosets=cosets,
            seed=tr_seed,
        )
        out_tr = slv.run(n_sweeps=int(n_sweeps), polish_sweeps=(2 if int(n_sweeps) >= 4 else 0))
        if best_out is None or float(out_tr["energy"]) < float(best_out["energy"]):
            best_out = out_tr
            best_solver = slv

    assert best_solver is not None and best_out is not None
    # Note: CliffordAugmentedMPS.measure_pauli_table already multiplies each row by signed_weights()!
    e_no_shift = float(np.sum(best_solver.measure_pauli_table(h_phys)))
    e_phys = float(c_phys + e_no_shift)

    energy_variance: float | None = None
    if compute_variance and model.P <= 28 and h_phys.num_terms <= 260:
        c2, h2_tab = build_pauli_table_squared(h_phys)
        h2_val = c2 + float(np.sum(best_solver.measure_pauli_table(h2_tab)))
        energy_variance = max(0.0, float(h2_val - e_no_shift * e_no_shift))

    # Batch-evaluate all 1-RDM, spin, and 4-point pair observables via PauliSumTable
    obs_pauli = _measure_multilayer_observables_on_camps(model, best_solver)

    bond_ent = np.maximum(0.0, np.asarray(best_out["mps_bond_entropies"], dtype=np.float64))
    # Classify MPS bonds under column-spin-grouped ordering `q(col, spin, layer) = (2*col + spin)*L_z + layer`:
    #   - intra-rung same-spin interlayer bonds: `q % L_z < L_z - 1` (adjacent layers of same spin in same column!)
    #   - intra-column spin-cut bonds: `q % (2 * L_z) == L_z - 1` (between up block and down block of same column)
    #   - inter-column in-plane bonds: `q % (2 * L_z) == 2 * L_z - 1` (between adjacent `(x, y)` columns)
    intra_rung_bonds: List[float] = []
    inter_col_bonds: List[float] = []
    lz = model.n_layers
    for q in range(len(bond_ent)):
        rem = q % (2 * lz)
        if rem < lz - 1 or (lz <= rem < 2 * lz - 1):
            intra_rung_bonds.append(float(bond_ent[q]))
        elif rem == 2 * lz - 1:
            inter_col_bonds.append(float(bond_ent[q]))

    la_ml = model.n_sites // 2
    if la_ml <= 0 or la_ml >= model.n_sites or len(bond_ent) == 0:
        s_half_ml = 0.0 if (la_ml <= 0 or la_ml >= model.n_sites) else float(best_out["mps_half_cut_entropy"])
    elif la_ml % lz == 0:
        half_bond_idx_ml = max(0, min(len(bond_ent) - 1, (la_ml // lz) * 2 * lz - 1))
        s_half_ml = float(bond_ent[half_bond_idx_ml])
    elif m_norm == "mps" and lz <= 4:
        # Exact whole-site half-cut entropy across sites 0..la_ml-1 via mixed-canonical contraction
        # of the central column [q0, q1) with exact fermionic Koszul swap sign (-1)^(n_uB * n_dA).
        col_cut = la_ml // lz
        r_rem = la_ml % lz
        q0 = col_cut * 2 * lz
        q1 = q0 + 2 * lz
        t_work = [np.asarray(t, dtype=np.complex128).copy() for t in best_solver.tensors]
        for q in range(q0):
            dl_q, _, dr_q = t_work[q].shape
            q_mat, r_mat = np.linalg.qr(t_work[q].reshape(dl_q * 2, dr_q), mode="reduced")
            t_work[q] = q_mat.reshape(dl_q, 2, q_mat.shape[1])
            t_work[q + 1] = np.tensordot(r_mat, t_work[q + 1], axes=([1], [0]))
        for q in range(model.P - 1, q1 - 1, -1):
            dl_q, _, dr_q = t_work[q].shape
            q_mat, r_mat = np.linalg.qr(t_work[q].reshape(dl_q, 2 * dr_q).T, mode="reduced")
            rk_q = q_mat.shape[1]
            t_work[q] = q_mat.T.reshape(rk_q, 2, dr_q)
            t_work[q - 1] = np.tensordot(t_work[q - 1], r_mat.T, axes=([2], [0]))
        chi_l = t_work[q0].shape[0]
        chi_r = t_work[q1 - 1].shape[2]
        dim_l = 1 << (2 * r_rem)
        dim_r = 1 << (2 * (lz - r_rem))
        m_cut = np.zeros((chi_l * dim_l, chi_r * dim_r), dtype=np.complex128)
        for mask in range(1 << (2 * lz)):
            prod = t_work[q0][:, mask & 1, :]
            for k_b in range(1, 2 * lz):
                prod = prod @ t_work[q0 + k_b][:, (mask >> k_b) & 1, :]
            idx_l = 0
            idx_r = 0
            n_ub = 0
            n_da = 0
            for l_i in range(r_rem):
                bu = (mask >> l_i) & 1
                bd = (mask >> (lz + l_i)) & 1
                idx_l |= (bu << l_i) | (bd << (r_rem + l_i))
                n_da += bd
            for l_i in range(r_rem, lz):
                bu = (mask >> l_i) & 1
                bd = (mask >> (lz + l_i)) & 1
                lr_i = l_i - r_rem
                idx_r |= (bu << lr_i) | (bd << ((lz - r_rem) + lr_i))
                n_ub += bu
            sgn = -1.0 if ((n_ub * n_da) & 1) else 1.0
            m_cut[idx_l * chi_l : (idx_l + 1) * chi_l, idx_r * chi_r : (idx_r + 1) * chi_r] += sgn * prod
        sv = np.linalg.svd(m_cut, compute_uv=False)
        probs = sv * sv
        p_sum = float(np.sum(probs))
        if p_sum > 1.0e-30:
            probs = probs / p_sum
            probs = probs[probs > 1.0e-15]
            s_half_ml = max(0.0, float(-np.sum(probs * np.log(probs))))
        else:
            s_half_ml = 0.0
    else:
        col_cut = max(1, model.n_plane_sites // 2)
        half_bond_idx_ml = max(0, min(len(bond_ent) - 1, col_cut * 2 * lz - 1))
        s_half_ml = float(bond_ent[half_bond_idx_ml])

    res: Dict[str, Any] = {
        "family": "multilayer_hubbard_2d",
        "method": m_norm,
        "lx": model.lx,
        "ly": model.ly,
        "n_layers": model.n_layers,
        "n_sites": model.n_sites,
        "num_qubits": model.P,
        "bc_x": model.bc_x,
        "bc_y": model.bc_y,
        "t": model.t,
        "t_prime": model.t_prime,
        "t_perp": model.t_perp,
        "U": model.U,
        "J_perp": model.J_perp,
        "V_perp": model.V_perp,
        "V_intra": model.V_intra,
        "delta_eps_inner": model.inner_minus_outer,
        "layer_potentials": list(model.layer_potentials),
        "hz": model.hz,
        "n_up": model.n_up,
        "n_down": model.n_down,
        "n_elec": model.n_elec,
        "filling": model.filling,
        "hole_doping": model.hole_doping,
        "chi_max": int(chi_max),
        "n_sweeps": int(n_sweeps),
        "penalty_weight": lam,
        "energy": e_phys,
        "ground_energy": e_phys,
        "penalized_energy": float(c_pen + float(best_out["energy"])),
        "energy_per_site": e_phys / float(model.n_sites),
        "energy_per_spin": e_phys / float(model.P),
        "energy_variance": energy_variance,
        "mps_bond_entropies": bond_ent.tolist(),
        "mps_max_entropy": max(0.0, float(best_out["mps_max_entropy"])),
        "half_cut_entropy": s_half_ml,
        "mean_interlayer_bond_entropy": float(np.mean(intra_rung_bonds)) if intra_rung_bonds else 0.0,
        "mean_intercolumn_bond_entropy": float(np.mean(inter_col_bonds)) if inter_col_bonds else 0.0,
        "num_clifford_gates": int(best_out["num_clifford_gates"]),
        "clifford_gates": [[str(g[0]), int(g[1]), int(g[2])] for g in best_solver.clifford_gates],
        "disentangle_moves": int(best_out["disentangle_moves"]),
        "max_bond_dim_used": int(best_out["max_bond_dim_used"]),
        "effective_pauli_terms": int(best_out["effective_pauli_terms"]),
        "effective_mean_pauli_weight": float(best_out["effective_mean_pauli_weight"]),
        "effective_max_pauli_weight": int(best_out["effective_max_pauli_weight"]),
        "effective_mean_pauli_span": float(best_out["effective_mean_pauli_span"]),
        "effective_max_pauli_span": int(best_out["effective_max_pauli_span"]),
        "backend": f"python_multilayer_12coset_{m_norm}" if m_norm == "camps" else f"python_multilayer_{m_norm}",
        "elapsed_s": time.perf_counter() - t0,
    }
    res.update(obs_pauli)
    return model._augment_derived_diagnostics(res)


def _measure_multilayer_observables_on_camps(
    model: MultilayerHubbardModel,
    solver: CliffordAugmentedMPS,
) -> Dict[str, Any]:
    """Evaluates 1-RDMs, spin correlations, and Wick-subtracted multilayer pair channels in one batched Pauli pass."""
    ns = model.n_sites
    p = model.P

    # Collect deduplicated elementary Pauli strings across all required operators
    pauli_key_to_idx: Dict[Tuple[Tuple[int, str], ...], int] = {}
    unique_terms: List[Tuple[float, List[Tuple[int, str]]]] = []

    def register_decomp(c0_shift: float, t_list: Sequence[Tuple[float, List[Tuple[int, str]]]]) -> Tuple[float, List[Tuple[int, float]]]:
        entries: Dict[int, float] = {}
        for w, plist in t_list:
            if abs(w) <= 1e-15:
                continue
            key = tuple(sorted((int(q), str(ch)) for q, ch in plist))
            if not key:
                c0_shift += float(w)
                continue
            idx = pauli_key_to_idx.get(key)
            if idx is None:
                idx = len(unique_terms)
                pauli_key_to_idx[key] = idx
                unique_terms.append((1.0, [(q, ch) for q, ch in key]))
            entries[idx] = entries.get(idx, 0.0) + float(w)
        return float(c0_shift), [(idx, w) for idx, w in entries.items() if abs(w) > 1e-15]

    # 1. Single-Z, Z_u Z_d double occupancy, and global fermion parity prod_q Z_q
    z1_specs = [register_decomp(0.0, [(1.0, [(q, "z")])]) for q in range(p)]
    docc_specs = [
        register_decomp(0.0, [(1.0, [(model.mode_index(s, 0), "z"), (model.mode_index(s, 1), "z")])])
        for s in range(ns)
    ]
    parity_spec = register_decomp(0.0, [(1.0, [(q, "z") for q in range(p)])])

    # 2. Spin-resolved 1-RDMs G_up(a, b), G_dn(a, b) for a < b
    g_up_specs: Dict[Tuple[int, int], Tuple[float, List[Tuple[int, float]]]] = {}
    g_dn_specs: Dict[Tuple[int, int], Tuple[float, List[Tuple[int, float]]]] = {}
    for a in range(ns):
        for b in range(a + 1, ns):
            c0_u, tl_u = fermion_monomial_hermitian_pauli_terms(
                p, [(model.mode_index(a, 0), True), (model.mode_index(b, 0), False)], coeff=1.0
            )
            g_up_specs[(a, b)] = register_decomp(c0_u, tl_u)
            c0_d, tl_d = fermion_monomial_hermitian_pauli_terms(
                p, [(model.mode_index(a, 1), True), (model.mode_index(b, 1), False)], coeff=1.0
            )
            g_dn_specs[(a, b)] = register_decomp(c0_d, tl_d)

    # 3. Spin correlation off-diagonals <S_a . S_b> for a < b
    spin_zz_specs: Dict[Tuple[int, int], List[Tuple[float, Tuple[float, List[Tuple[int, float]]]]]] = {}
    spin_xy_specs: Dict[Tuple[int, int], Tuple[float, List[Tuple[int, float]]]] = {}
    for a in range(ns):
        for b in range(a + 1, ns):
            zz_list = []
            for sa, sg_a in ((0, -1.0), (1, +1.0)):
                for sb, sg_b in ((0, -1.0), (1, +1.0)):
                    zz_list.append(
                        (
                            0.0625 * sg_a * sg_b,
                            register_decomp(
                                0.0, [(1.0, [(model.mode_index(a, sa), "z"), (model.mode_index(b, sb), "z")])]
                            ),
                        )
                    )
            spin_zz_specs[(a, b)] = zz_list
            c0_xy, tl_xy = fermion_monomial_hermitian_pauli_terms(
                p,
                [
                    (model.mode_index(a, 0), True),
                    (model.mode_index(a, 1), False),
                    (model.mode_index(b, 1), True),
                    (model.mode_index(b, 0), False),
                ],
                coeff=1.0,
            )
            spin_xy_specs[(a, b)] = register_decomp(c0_xy, tl_xy)

    # 4. Cached 4-fermion expectation specs `0.5 * ((c_au^dag c_cu)(c_bd^dag c_dd) + h.c.)`
    four_pt_specs: Dict[Tuple[int, int, int, int], Tuple[float, List[Tuple[int, float]]]] = {}

    def get_4pt_spec(a: int, c: int, b: int, d: int) -> Tuple[float, List[Tuple[int, float]]]:
        key = (a, c, b, d)
        if key in four_pt_specs:
            return four_pt_specs[key]
        rev = (c, a, d, b)
        if rev in four_pt_specs:
            four_pt_specs[key] = four_pt_specs[rev]
            return four_pt_specs[rev]
        c0_4, tl_4 = fermion_monomial_hermitian_pauli_terms(
            p,
            [
                (model.mode_index(a, 0), True),
                (model.mode_index(c, 0), False),
                (model.mode_index(b, 1), True),
                (model.mode_index(d, 1), False),
            ],
            coeff=1.0,
        )
        sp = register_decomp(c0_4, tl_4)
        four_pt_specs[key] = sp
        return sp

    # Register on-site s-wave, vertical interlayer rungs, bilayer band pairs, and intralayer NN bonds
    for a in range(ns):
        for b in range(a + 1, ns):
            get_4pt_spec(a, b, a, b)

    v_rungs = model.interlayer_vertical_rungs()
    for i in range(len(v_rungs)):
        sa, sb, _, _, _ = v_rungs[i]
        for j in range(i, len(v_rungs)):
            sc, sd_s, _, _, _ = v_rungs[j]
            for x1, x2, y1, y2 in ((sa, sc, sb, sd_s), (sa, sd_s, sb, sc), (sb, sc, sa, sd_s), (sb, sd_s, sa, sc)):
                get_4pt_spec(x1, x2, y1, y2)

    if model.n_layers == 2:
        cols = [(model.site_index(x, y, 0), model.site_index(x, y, 1)) for x in range(model.lx) for y in range(model.ly)]
        for i, s_pair in enumerate(cols):
            for j, t_pair in enumerate(cols):
                if i == j:
                    continue
                for l1 in (0, 1):
                    for l2 in (0, 1):
                        for m1 in (0, 1):
                            for m2 in (0, 1):
                                get_4pt_spec(s_pair[l1], t_pair[m1], s_pair[l2], t_pair[m2])

    in_bonds = model.intralayer_nn_bonds()
    for i in range(len(in_bonds)):
        sa, sb, _, _ = in_bonds[i]
        for j in range(i, len(in_bonds)):
            sc, sd_s, _, _ = in_bonds[j]
            for x1, x2, y1, y2 in ((sa, sc, sb, sd_s), (sa, sd_s, sb, sc), (sb, sc, sa, sd_s), (sb, sd_s, sa, sc)):
                get_4pt_spec(x1, x2, y1, y2)

    # Single batched Pauli measurement pass across the MPS!
    vals = solver.measure_pauli_table(PauliSumTable.from_terms(p, unique_terms))

    def eval_spec(sp: Tuple[float, List[Tuple[int, float]]]) -> float:
        c0_s, lst = sp
        return float(c0_s + sum(w * float(vals[idx]) for idx, w in lst))

    zq = np.array([eval_spec(sp) for sp in z1_specs], dtype=np.float64)
    occ_u = np.array([0.5 * (1.0 - zq[model.mode_index(s, 0)]) for s in range(ns)], dtype=np.float64)
    occ_d = np.array([0.5 * (1.0 - zq[model.mode_index(s, 1)]) for s in range(ns)], dtype=np.float64)
    site_density = occ_u + occ_d
    site_sz = 0.5 * (occ_u - occ_d)
    site_docc = np.array(
        [
            0.25 * (1.0 - zq[model.mode_index(s, 0)] - zq[model.mode_index(s, 1)] + eval_spec(docc_specs[s]))
            for s in range(ns)
        ],
        dtype=np.float64,
    )
    ferm_parity = eval_spec(parity_spec)

    g_up = np.zeros((ns, ns), dtype=np.float64)
    g_dn = np.zeros((ns, ns), dtype=np.float64)
    np.fill_diagonal(g_up, occ_u)
    np.fill_diagonal(g_dn, occ_d)
    for (a, b), sp_u in g_up_specs.items():
        vu = eval_spec(sp_u)
        g_up[a, b] = g_up[b, a] = vu
    for (a, b), sp_d in g_dn_specs.items():
        vd = eval_spec(sp_d)
        g_dn[a, b] = g_dn[b, a] = vd

    spin_corr = np.zeros((ns, ns), dtype=np.float64)
    for s in range(ns):
        spin_corr[s, s] = 0.75 * float(site_density[s] - 2.0 * site_docc[s])
    for a in range(ns):
        for b in range(a + 1, ns):
            v_zz = sum(w_c * eval_spec(sp_z) for w_c, sp_z in spin_zz_specs[(a, b)])
            v_xy = eval_spec(spin_xy_specs[(a, b)])
            spin_corr[a, b] = spin_corr[b, a] = v_zz + v_xy

    def eval_4pt_val(a: int, c: int, b: int, d: int) -> float:
        return eval_spec(get_4pt_spec(a, c, b, d))

    def singlet_corr(a: int, b: int, c: int, d: int) -> Tuple[float, float]:
        raw = 0.5 * (
            eval_4pt_val(a, c, b, d)
            + eval_4pt_val(a, d, b, c)
            + eval_4pt_val(b, c, a, d)
            + eval_4pt_val(b, d, a, c)
        )
        wick = 0.5 * (
            g_up[a, c] * g_dn[b, d]
            + g_up[a, d] * g_dn[b, c]
            + g_up[b, c] * g_dn[a, d]
            + g_up[b, d] * g_dn[a, c]
        )
        return raw, raw - wick

    onsite_swave = 0.0
    for a in range(ns):
        for b in range(a + 1, ns):
            onsite_swave += 2.0 * (eval_4pt_val(a, b, a, b) - g_up[a, b] * g_dn[a, b])
    onsite_swave /= float(ns)

    n_vr = len(v_rungs)
    vr_conn = np.zeros((n_vr, n_vr), dtype=np.float64)
    vr_raw = np.zeros((n_vr, n_vr), dtype=np.float64)
    for i in range(n_vr):
        sa, sb, _, _, _ = v_rungs[i]
        for j in range(i, n_vr):
            sc, sd_s, _, _, _ = v_rungs[j]
            rv, cv = singlet_corr(sa, sb, sc, sd_s)
            vr_raw[i, j] = vr_raw[j, i] = rv
            vr_conn[i, j] = vr_conn[j, i] = cv

    n_ib = len(in_bonds)
    ib_conn = np.zeros((n_ib, n_ib), dtype=np.float64)
    for i in range(n_ib):
        sa, sb, _, _ = in_bonds[i]
        for j in range(i, len(in_bonds)):
            sc, sd_s, _, _ = in_bonds[j]
            _, cv = singlet_corr(sa, sb, sc, sd_s)
            ib_conn[i, j] = ib_conn[j, i] = cv

    band_stats = model._compute_bilayer_band_pairing_from_site_corrs(eval_4pt_val, g_up, g_dn)
    out = {
        "measured_n_up": float(np.sum(occ_u)),
        "measured_n_down": float(np.sum(occ_d)),
        "measured_n_elec": float(np.sum(site_density)),
        "fermion_parity_expectation": float(ferm_parity),
        "site_density": site_density.tolist(),
        "site_sz": site_sz.tolist(),
        "site_double_occupancy": site_docc.tolist(),
        "spin_corr_matrix": spin_corr.tolist(),
        "pair_onsite_swave_nonlocal_sum": float(onsite_swave),
        "pair_interlayer_rung_matrix_conn": vr_conn.tolist(),
        "pair_interlayer_rung_matrix_raw": vr_raw.tolist(),
        "pair_intralayer_bond_matrix_conn": ib_conn.tolist(),
    }
    out.update(band_stats)
    return out


# ============================================================================
# Standalone Zero-CDN 4-Tab Interactive HTML Explorer
# ============================================================================
def _json_clean_recursive(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean_recursive(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean_recursive(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return _json_clean_recursive(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def render_multilayer_hubbard_html(payload: Dict[str, Any]) -> str:
    """
    Renders a standalone zero-CDN 4-tab interactive HTML/Canvas explorer covering:
      1. Bilayer `t_perp / t` Crossover: Intralayer `d_{x^2-y^2}` vs Interlayer `s_+-` Pairing Dome & Band Contrast
      2. Pressurized Nickelate `La_3Ni_2O_7`-Inspired Bilayer `J_perp / t` Sweep (`3 x 2 x 2`, `P = 24`)
      3. 2D Trilayer (`2 x 2 x 3`, `P = 24`) Inner- vs Outer-Plane Self-Doping & Layer-Resolved Pairing
      4. Vertical-Rung 12-Coset `Z_2^F` Fermionic CAMPS vs 2-Site DMRG (`MPS`) Entanglement Disentangling
    """
    data_json = json.dumps(_json_clean_recursive(payload), separators=(",", ":"))
    template = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Equipoise — Pairing in Bilayer and Trilayer Hubbard Models</title>
<style>
  :root {
    --bg: #0b1020;
    --panel: #131b31;
    --panel-2: #18233f;
    --border: #263459;
    --text: #e6ecff;
    --muted: #98a8d4;
    --accent: #5eead4;
    --spm: #38bdf8;
    --dwave: #f472b6;
    --warn: #fbbf24;
    --ip: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 0 0 40px;
    background: radial-gradient(circle at 15% 0%, #162244 0%, var(--bg) 62%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.5;
  }
  header {
    padding: 20px 26px 15px;
    border-bottom: 1px solid var(--border);
    background: rgba(12, 18, 36, 0.9);
  }
  h1 { font-size: 1.38rem; margin: 0 0 6px; letter-spacing: 0.2px; }
  .subtitle { color: var(--muted); font-size: 0.9rem; margin: 0; }
  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    padding: 12px 26px;
    border-bottom: 1px solid var(--border);
    background: rgba(19, 27, 49, 0.82);
  }
  .tab-btn {
    background: var(--panel-2);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 0.86rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.16s ease;
  }
  .tab-btn:hover { color: var(--text); border-color: var(--spm); }
  .tab-btn.active {
    background: linear-gradient(135deg, rgba(94, 234, 212, 0.18), rgba(56, 189, 248, 0.18));
    color: var(--accent);
    border-color: var(--accent);
    box-shadow: 0 0 14px rgba(94, 234, 212, 0.14);
  }
  .container {
    max-width: 1360px;
    margin: 0 auto;
    padding: 18px 26px 0;
  }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 14px;
    margin-bottom: 14px;
    padding: 10px 14px;
    background: var(--panel-2);
    border-radius: 10px;
    border: 1px solid var(--border);
  }
  .controls label {
    font-size: 0.84rem;
    color: var(--muted);
    font-weight: 600;
  }
  .controls input[type="range"] {
    width: 220px;
    max-width: 100%;
    accent-color: var(--accent);
  }
  .controls .readout {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.85rem;
    color: var(--accent);
    font-weight: 700;
  }
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 10px;
    margin-bottom: 16px;
  }
  .kpi {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 9px 12px;
    min-width: 0;
  }
  .kpi .k { font-size: 0.75rem; color: var(--muted); }
  .kpi .v {
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--text);
    margin-top: 2px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 16px;
  }
  @media (max-width: 960px) {
    .grid-2 { grid-template-columns: 1fr; }
    header, .tabs, .container { padding-left: 16px; padding-right: 16px; }
  }
  .card {
    background: rgba(19, 27, 49, 0.94);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    min-width: 0;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
  }
  .card h3 { margin: 0 0 6px; font-size: 1.01rem; color: var(--accent); }
  .card p { margin: 0 0 10px; font-size: 0.83rem; color: var(--muted); }
  canvas {
    width: 100%;
    height: 335px;
    display: block;
    background: #0d1428;
    border: 1px solid #1e2a4a;
    border-radius: 8px;
  }
  .table-wrap { width: 100%; overflow-x: auto; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    margin-top: 6px;
  }
  th, td {
    padding: 7px 9px;
    border-bottom: 1px solid #1f2b4c;
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    white-space: nowrap;
  }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--accent); font-weight: 600; background: rgba(15, 23, 45, 0.72); font-family: inherit; }
  tr.selected-row { background: rgba(94, 234, 212, 0.11); }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    background: rgba(56, 189, 248, 0.15);
    color: var(--spm);
    border: 1px solid rgba(56, 189, 248, 0.35);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }
  .badge.dwave {
    background: rgba(244, 114, 182, 0.15);
    color: var(--dwave);
    border-color: rgba(244, 114, 182, 0.35);
  }
  .badge.dimer {
    background: rgba(251, 191, 36, 0.15);
    color: var(--warn);
    border-color: rgba(251, 191, 36, 0.35);
  }
  .note {
    max-width: 1360px;
    margin: 18px auto 0;
    padding: 12px 26px;
  }
  .note-inner {
    padding: 12px 16px;
    border-radius: 10px;
    background: rgba(24, 35, 63, 0.55);
    border: 1px solid var(--border);
    font-size: 0.81rem;
    color: var(--muted);
  }
  .eq-topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding-bottom: 12px; margin-bottom: 14px; border-bottom: 1px solid var(--border);
  }
  .eq-nav { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; font-size: 12px; }
  .eq-nav a, .eq-actions a {
    text-decoration: none; color: var(--muted); padding: 4px 9px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--panel); font-weight: 500;
  }
  .eq-nav a:hover, .eq-actions a:hover { color: var(--text); border-color: var(--spm); }
  .eq-nav a.active {
    background: linear-gradient(135deg, rgba(94, 234, 212, 0.2), rgba(56, 189, 248, 0.2));
    color: var(--accent); border-color: var(--accent);
  }
  .eq-actions { display: flex; align-items: center; gap: 6px; font-size: 12px; }
  .eq-spec-box {
    margin-top: 12px; border: 1px solid var(--border); border-radius: 10px;
    background: var(--panel); overflow: hidden;
  }
  .eq-spec-box > summary {
    cursor: pointer; padding: 8px 14px; font-size: 0.82rem; font-weight: 700;
    color: var(--text); display: flex; flex-wrap: wrap; align-items: center;
    justify-content: space-between; gap: 8px; list-style: none;
  }
  .eq-spec-box > summary::-webkit-details-marker { display: none; }
  .eq-spec-box[open] > summary { border-bottom: 1px solid var(--border); }
  .eq-spec-badge {
    font-size: 0.72rem; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    padding: 2px 8px; border-radius: 999px; border: 1px solid var(--border); color: var(--accent);
  }
  .eq-spec-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
    gap: 10px; padding: 10px 14px; font-size: 0.76rem; line-height: 1.5; color: var(--muted);
  }
  .eq-spec-item {
    border: 1px solid var(--border); border-radius: 8px; padding: 8px 11px;
    background: var(--panel-2);
  }
  .eq-spec-item strong { color: var(--text); }
  .eq-spec-title {
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.03em; color: var(--accent); margin-bottom: 4px;
  }
  .eq-spec-box code {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.73rem;
    padding: 1px 4px; border-radius: 4px; border: 1px solid var(--border); color: var(--text);
  }
  .method { margin: 8px 0 0; padding: 7px 9px; font-size: 0.72rem; line-height: 1.5; color: var(--muted, #8b98a9); border-left: 3px solid var(--accent, #38bdf8); background: rgba(127,127,127,0.08); border-radius: 0 6px 6px 0; text-align: left; }
  .method b { color: var(--text, inherit); font-weight: 600; margin-right: 3px; }
  .method b:not(:first-child) { margin-left: 8px; }
  .mtable { width: 100%; border-collapse: collapse; font-size: 0.76rem; }
  .mtable th, .mtable td { text-align: left !important; vertical-align: top; padding: 6px 8px; border-bottom: 1px solid rgba(127,127,127,0.25); }
  .mtable td { color: var(--muted, #8b98a9); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
  .xform { margin: 10px 0 0; padding: 9px 11px; font-size: 0.76rem; line-height: 1.6; border: 1px dashed rgba(127,127,127,0.4); border-radius: 8px; color: var(--muted, var(--muted-foreground, #8b98a9)); text-align: left; }
  .xform b { color: var(--text, var(--fg, var(--foreground, inherit))); }
  .xform .eqn { display: block; margin: 4px 0 4px 14px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--text, var(--fg, var(--foreground, inherit))); }
</style>
</head>
<body>
<header>
  <div class="eq-topbar">
    __EQ_NAV__
    <div class="eq-actions">
      <a href="https://github.com/northriv/equipoise" target="_blank" rel="noopener">GitHub Repository ↗</a>
    </div>
  </div>
  <h1>Pairing in Bilayer and Trilayer Hubbard Models</h1>
  <p class="subtitle">How do interlayer hopping and interlayer exchange change the pairing symmetry of a doped bilayer, and how do carriers and pairing distribute between the planes of a trilayer? Each panel states under the figure which model and which calculation produced it. Tab 4 is a benchmark of numerical methods.</p>
  <details class="eq-spec-box" open>
      <summary>
        <span>▾ Which calculation produced which panel</span>
        <span class="eq-spec-badge">physics in the panel text · method in this table</span>
      </summary>
      <div style="padding: 10px 14px 12px;">
        <table class="mtable">
          <tr><th>Tab / panel</th><th>Model</th><th>Method</th><th>Exact or approximate</th></tr>
          <tr><td>1 · all panels</td><td>Doped bilayer Hubbard model, 3×2×2 cluster, 5↑ + 5↓</td><td>Exact ground state in the block of fixed N<sub>↑</sub>, N<sub>↓</sub> (627,264 states)</td><td>Exact for 12 sites</td></tr>
          <tr><td>2 · all panels</td><td>Same with interlayer exchange J<sub>⊥</sub>, 4↑ + 4↓</td><td>Same (245,025 states)</td><td>Exact for 12 sites; minimal model</td></tr>
          <tr><td>3 · all panels</td><td>Doped trilayer Hubbard model, 2×2×3 cluster, 5↑ + 5↓</td><td>Same (627,264 states)</td><td>Exact for 12 sites</td></tr>
          <tr><td>4 · benchmark</td><td>Bilayer clusters up to 4×2×2 (16 sites)</td><td>Variational matrix-product states with and without Clifford transformations</td><td>Variational; method comparison, not physics</td></tr>
        </table>
        <details style="margin-top: 10px;">
          <summary style="cursor: pointer; font-size: 12px; color: var(--muted);">Numerical checks behind these panels</summary>
          <p style="font-size: 11.8px; color: var(--muted); margin: 8px 0 0;">All pair correlations have the free-electron (Wick) part subtracted and vanish to <code>10⁻¹⁴</code> at <code>U = J_⊥ = 0</code>. Blocks of fixed N<sub>↑</sub>, N<sub>↓</sub> are the only symmetry reduction; no comparison with an unreduced diagonalization has been run for these clusters. Code: <code>equipoise.multilayer_hubbard</code>.</p>
        </details>
      </div>
    </details>
</header>

<div class="tabs">
  <button class="tab-btn active" onclick="switchTab(0)">1. Bilayer: pairing versus interlayer hopping</button>
  <button class="tab-btn" onclick="switchTab(1)">2. Bilayer with interlayer exchange</button>
  <button class="tab-btn" onclick="switchTab(2)">3. Trilayer: inner and outer planes</button>
  <button class="tab-btn" onclick="switchTab(3)">4. Method benchmark</button>
</div>

<div class="container">
  <div class="tab-pane active" id="pane-0">
    <div class="controls">
      <label for="sl-tperp">Inspect bilayer t<sub>⊥</sub>/t point:</label>
      <input type="range" id="sl-tperp" min="0" max="0" value="2" oninput="onSliderChange()" />
      <span class="readout" id="lbl-tperp"></span>
    </div>
    <div class="kpi-row" id="kpi-tperp"></div>
    <div class="grid-2">
      <div class="card">
        <h3>Pairing correlations versus interlayer hopping t<sub>⊥</sub>/t</h3>
        <p>Pair correlations with the free-electron contribution subtracted, so that only pairing caused by the interaction remains (the result is zero without interaction). Interlayer singlet pairing is strongest at intermediate hopping, around t<sub>⊥</sub>/t = 1.25, and falls again when the two layers lock into rung dimers.</p>
        <canvas id="cv-tperp-pair"></canvas>
        <div class="method"><b>Model</b> doped bilayer Hubbard model, 3×2×2 cluster (12 sites), open boundaries, 5↑ + 5↓ electrons. <b>Method</b> exact ground state by Lanczos in the block of fixed N<sub>↑</sub>, N<sub>↓</sub>. <b>Status</b> exact for 12 sites. A cluster of this size shows short-range pairing tendencies, not superconducting order. <b>Code</b> <code>multilayer_hubbard.MultilayerHubbardModel.exact_sector_ed</code></div>
      </div>
      <div class="card">
        <h3>Relative sign of pairing on the bonding and antibonding bands, and the spin gap</h3>
        <p>A negative pair correlation between the bonding (k<sub>z</sub> = 0) and antibonding (k<sub>z</sub> = π) bands indicates opposite-sign pair amplitudes on the two bands (s<sub>±</sub>-like sign reversal). At intermediate and large t<sub>⊥</sub>/t this accompanies antiferromagnetic rung correlations and a growing spin gap, whereas at weak coupling (t<sub>⊥</sub>/t = 0.25) P<sub>BA</sub> is already negative (−0.025) while the rung spin correlation is slightly positive (+0.0175).</p>
        <canvas id="cv-tperp-band"></canvas>
        <div class="method"><b>Model</b> doped bilayer Hubbard model, 3×2×2 cluster (12 sites), open boundaries, 5↑ + 5↓ electrons. <b>Method</b> exact ground state by Lanczos in the block of fixed N<sub>↑</sub>, N<sub>↓</sub>. <b>Status</b> exact for 12 sites. A cluster of this size shows short-range pairing tendencies, not superconducting order. <b>Code</b> <code>multilayer_hubbard.MultilayerHubbardModel.exact_sector_ed</code></div>
      </div>
    </div>
    <div class="card">
      <h3>Numbers behind the two plots</h3>
      <p>Ground-state values at each t<sub>⊥</sub>/t.</p>
      <div class="table-wrap" id="tbl-tperp"></div>
      <div class="method"><b>Model</b> doped bilayer Hubbard model, 3×2×2 cluster (12 sites), open boundaries, 5↑ + 5↓ electrons. <b>Method</b> exact ground state by Lanczos in the block of fixed N<sub>↑</sub>, N<sub>↓</sub>. Block dimension 627,264. <b>Status</b> exact for 12 sites. <b>Code</b> <code>multilayer_hubbard.MultilayerHubbardModel.exact_sector_ed</code></div>
    </div>
  </div>

  <div class="tab-pane" id="pane-1">
    <div class="controls">
      <label for="sl-jperp">Inspect bilayer J<sub>⊥</sub>/t point:</label>
      <input type="range" id="sl-jperp" min="0" max="0" value="0" oninput="onSliderChange()" />
      <span class="readout" id="lbl-jperp"></span>
    </div>
    <div class="kpi-row" id="kpi-jperp"></div>
    <div class="grid-2">
      <div class="card">
        <h3>From in-plane d-wave pairing to interlayer singlets as J<sub>⊥</sub> grows</h3>
        <p>At J<sub>⊥</sub> = 0 the pair correlations on parallel and perpendicular in-plane bonds have opposite signs, the d<sub>x²−y²</sub> pattern. Increasing the interlayer exchange strengthens singlet pairing between the layers instead. Strong interlayer exchange is the feature that motivates this model for pressurized La₃Ni₂O₇.</p>
        <canvas id="cv-jperp-pair"></canvas>
        <div class="method"><b>Model</b> doped bilayer Hubbard model with an added interlayer exchange J<sub>⊥</sub>, 3×2×2 cluster, 4↑ + 4↓ electrons. <b>Method</b> exact ground state by Lanczos in the block of fixed N<sub>↑</sub>, N<sub>↓</sub>. <b>Status</b> exact for 12 sites. A cluster of this size shows short-range pairing tendencies, not superconducting order. A minimal model, not a material-specific calculation. <b>Code</b> <code>multilayer_hubbard.MultilayerHubbardModel.exact_sector_ed</code></div>
      </div>
      <div class="card">
        <h3>Spin correlations and spin gap versus J<sub>⊥</sub></h3>
        <p>The spin correlation across a rung grows and the spin gap opens (from 0.04 to 0.90) as singlets form on the rungs.</p>
        <canvas id="cv-jperp-spin"></canvas>
        <div class="method"><b>Model</b> doped bilayer Hubbard model with an added interlayer exchange J<sub>⊥</sub>, 3×2×2 cluster, 4↑ + 4↓ electrons. <b>Method</b> exact ground state by Lanczos in the block of fixed N<sub>↑</sub>, N<sub>↓</sub>. <b>Status</b> exact for 12 sites. A cluster of this size shows short-range pairing tendencies, not superconducting order. <b>Code</b> <code>multilayer_hubbard.MultilayerHubbardModel.exact_sector_ed</code></div>
      </div>
    </div>
    <div class="card">
      <h3>Numbers behind the two plots</h3>
      <p>Ground-state values at each J<sub>⊥</sub>/t.</p>
      <div class="table-wrap" id="tbl-jperp"></div>
      <div class="method"><b>Model</b> doped bilayer Hubbard model with an added interlayer exchange J<sub>⊥</sub>, 3×2×2 cluster, 4↑ + 4↓ electrons. <b>Method</b> exact ground state by Lanczos in the block of fixed N<sub>↑</sub>, N<sub>↓</sub>. Block dimension 245,025. <b>Status</b> exact for 12 sites. <b>Code</b> <code>multilayer_hubbard.MultilayerHubbardModel.exact_sector_ed</code></div>
    </div>
  </div>

  <div class="tab-pane" id="pane-2">
    <div class="controls">
      <label for="sl-tri">Inspect trilayer Δε<sub>IP</sub>/t offset:</label>
      <input type="range" id="sl-tri" min="0" max="0" value="0" oninput="onSliderChange()" />
      <span class="readout" id="lbl-tri"></span>
    </div>
    <div class="kpi-row" id="kpi-tri"></div>
    <div class="grid-2">
      <div class="card">
        <h3>Trilayer: how the carriers distribute between inner and outer planes</h3>
        <p>Electron densities on the two outer planes (equal by mirror symmetry) and on the inner plane. With equal site energies the inner plane, which has two neighbouring planes, ends up with more holes. Trilayer cuprates show the opposite (fewer holes on the inner plane), which in this model corresponds to a lower site energy on the inner plane (Nishiguchi et al. 2017, 2018).</p>
        <canvas id="cv-tri-dens"></canvas>
        <div class="method"><b>Model</b> doped trilayer Hubbard model, 2×2×3 cluster (12 sites), 5↑ + 5↓ electrons. <b>Method</b> exact ground state by Lanczos in the block of fixed N<sub>↑</sub>, N<sub>↓</sub>. <b>Status</b> exact for 12 sites. A cluster of this size shows short-range pairing tendencies, not superconducting order. <b>Code</b> <code>multilayer_hubbard.MultilayerHubbardModel.exact_sector_ed</code></div>
      </div>
      <div class="card">
        <h3>Spin correlations and pairing, plane by plane</h3>
        <p>Across most of the Δε<sub>IP</sub>/t scan, the plane closer to half filling tends to have stronger antiferromagnetic correlations and the more doped plane stronger pairing, though on this 12-site cluster each trend inverts at one of the five points (at Δε<sub>IP</sub>/t = −0.4 the inner plane is closer to half filling yet has weaker AFM, −0.22 vs −0.27; at Δε<sub>IP</sub> = 0 the inner plane has more holes yet weaker pairing, 0.006 vs 0.012).</p>
        <canvas id="cv-tri-pair"></canvas>
        <div class="method"><b>Model</b> doped trilayer Hubbard model, 2×2×3 cluster (12 sites), 5↑ + 5↓ electrons. <b>Method</b> exact ground state by Lanczos in the block of fixed N<sub>↑</sub>, N<sub>↓</sub>. <b>Status</b> exact for 12 sites. A cluster of this size shows short-range pairing tendencies, not superconducting order. <b>Code</b> <code>multilayer_hubbard.MultilayerHubbardModel.exact_sector_ed</code></div>
      </div>
    </div>
    <div class="card">
      <h3>Numbers behind the two plots</h3>
      <p>Ground-state values of the trilayer scan.</p>
      <div class="table-wrap" id="tbl-trilayer"></div>
      <div class="method"><b>Model</b> doped trilayer Hubbard model, 2×2×3 cluster (12 sites), 5↑ + 5↓ electrons. <b>Method</b> exact ground state by Lanczos in the block of fixed N<sub>↑</sub>, N<sub>↓</sub>. Block dimension 627,264. <b>Status</b> exact for 12 sites. <b>Code</b> <code>multilayer_hubbard.MultilayerHubbardModel.exact_sector_ed</code></div>
    </div>
  </div>

  <div class="tab-pane" id="pane-3">
    <div class="kpi-row" id="kpi-camps"></div>
    <div class="grid-2">
      <div class="card">
        <h3>Benchmark: entanglement across each bond in two representations (4×2×2 cluster)</h3>
        <p>This tab compares numerical representations, not physics. When the two sites of a rung are neighbours in the one-dimensional ordering, a Clifford basis change removes most of the rung entanglement on the 2×1×2 dimer; on the coupled 2×2×2 and 4×2×2 clusters it lowers mean rung entanglement more modestly (by about 11% and 9%, respectively).</p>
        <canvas id="cv-camps-ent"></canvas>
        <div class="xform"><b>What the basis change does to one rung.</b> Two qubits: the orbitals of the two layers on one rung, for one spin. Before, the interlayer hopping is
        <span class="eqn">&minus;t<sub>⊥</sub> (c<sub>1</sub><sup>†</sup> c<sub>2</sub> + h.c.) = &minus;(t<sub>⊥</sub>/2) (X0 X1 + Y0 Y1)</span>
        For decoupled rungs the solver learns a controlled-NOT, a Hadamard and a controlled-NOT, after which
        <span class="eqn">&minus;(t<sub>⊥</sub>/2) (Z0 &minus; Z1)</span>
        The new qubits are the occupations of the bonding and antibonding orbitals of the rung, and the hopping is diagonal. With in-plane hopping and interaction switched on (t = 1, t<sub>⊥</sub> = 2, U = 4 on the 2×1×2 cluster) the transformed Hamiltonian has terms acting on up to eight qubits and is no longer readable; the gates then only lower the entanglement on average. Reproduce with <code>examples/camps_transformed_hamiltonians.py</code>.</div>
        <div class="method"><b>Model</b> bilayer Hubbard clusters 2×1×2, 2×2×2 and 4×2×2. <b>Method</b> variational matrix-product state with and without Clifford transformations that conserve fermion parity; exact diagonalization for the two smaller clusters. <b>Status</b> variational. <b>Code</b> <code>multilayer_hubbard (camps_benchmarks)</code></div>
      </div>
      <div class="card">
        <h3>Benchmark: entanglement reduction for three cluster sizes</h3>
        <p>Mean entanglement on the rung bonds and the largest bond entanglement, with and without the basis change.</p>
        <canvas id="cv-camps-bar"></canvas>
        <div class="method"><b>Model</b> bilayer Hubbard clusters 2×1×2, 2×2×2 and 4×2×2. <b>Method</b> variational matrix-product state with and without Clifford transformations that conserve fermion parity; exact diagonalization for the two smaller clusters. <b>Status</b> variational. <b>Code</b> <code>multilayer_hubbard (camps_benchmarks)</code></div>
      </div>
    </div>
    <div class="card">
      <h3>Benchmark: energies against exact diagonalization</h3>
      <p>Variational energies of the two representations next to the exact result where one exists.</p>
      <div class="table-wrap" id="tbl-camps"></div>
      <div class="method"><b>Model</b> bilayer Hubbard clusters 2×1×2, 2×2×2 and 4×2×2. <b>Method</b> variational matrix-product state with and without Clifford transformations that conserve fermion parity; exact diagonalization for the two smaller clusters. <b>Status</b> variational versus exact. <b>Code</b> <code>multilayer_hubbard (camps_benchmarks)</code></div>
    </div>
  </div>
</div>

<div class="note">
  <div class="note-inner">
    <strong>Scientific Scope &amp; Guardrails:</strong> All pair correlations subtract exact 4-point singlet Wick contractions G<sub>↑</sub>G<sub>↓</sub> so every channel vanishes identically (&lt; 10⁻¹⁵) at U = J<sub>⊥</sub> = 0, and non-local pairing metrics strictly restrict to site-disjoint 4-site bond pairs. Finite clusters (2×2×2, 3×2×2, 2×2×3, 4×2×2) diagnose short-range pairing-channel competition (d<sub>x²−y²</sub> vs interlayer s<sub>±</sub>), rung-singlet spin-gap opening, and OP/IP charge self-doping at T = 0; establishing thermodynamic 2D BKT superfluid stiffness or off-diagonal long-range order (ODLRO) requires finite-size distance-decay scaling across larger planar areas L<sub>x</sub> × L<sub>y</sub>.
  </div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;

function getTperpScan() {
  return DATA.bilayer_tperp_scan || DATA.bilayer_scan || [];
}
function getJperpScan() {
  return DATA.bilayer_jperp_3x2x2_scan || [];
}
function getTrilayerScan() {
  return DATA.trilayer_scan || [];
}
function normalizeCampsBenchmarks() {
  const raw = DATA.camps_benchmarks || [];
  const out = [];
  raw.forEach(item => {
    if (item && item.method) {
      out.push(item);
    } else if (item && (item.camps || item.mps || item.ed)) {
      ['ed', 'camps', 'mps'].forEach(m => {
        if (item[m]) {
          out.push(Object.assign({}, item[m], { label: item.label || 'Cluster', method: m }));
        }
      });
    }
  });
  return out;
}

let activeTab = 0;

function switchTab(idx) {
  activeTab = idx;
  document.querySelectorAll('.tab-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
  document.querySelectorAll('.tab-pane').forEach((p, i) => p.classList.toggle('active', i === idx));
  requestAnimationFrame(renderAll);
}

function badgeClass(regime) {
  const s = String(regime || '');
  if (s.includes('dwave') || s.includes('d_wave')) return 'badge dwave';
  if (s.includes('overdimerized') || s.includes('dimer')) return 'badge dimer';
  return 'badge';
}

function setupCanvas(id) {
  const cv = document.getElementById(id);
  if (!cv) return null;
  const dpr = window.devicePixelRatio || 1;
  const rect = cv.getBoundingClientRect();
  const w = Math.max(320, rect.width || cv.parentElement?.clientWidth || 560);
  const h = Math.max(230, rect.height || 300);
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawLineChart(id, xs, series, xLabel, highlightIdx) {
  const s = setupCanvas(id);
  if (!s || !xs || xs.length === 0) return;
  const { ctx, w, h } = s;
  const pad = { l: 74, r: 22, t: 34, b: 48 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  let ymin = Infinity;
  let ymax = -Infinity;
  series.forEach(sr => sr.ys.forEach(v => {
    if (v !== null && v !== undefined && isFinite(v)) {
      ymin = Math.min(ymin, v);
      ymax = Math.max(ymax, v);
    }
  }));
  if (!isFinite(ymin)) { ymin = -0.1; ymax = 0.1; }
  if (ymin === ymax) { ymin -= 0.05; ymax += 0.05; }
  const span = Math.max(1e-6, ymax - ymin);
  ymin -= 0.10 * span;
  ymax += 0.14 * span;

  const xmin = Math.min(...xs);
  const xmax = Math.max(...xs);
  const xspan = Math.max(1e-6, xmax - xmin);
  const xpx = x => xs.length === 1 ? pad.l + pw / 2 : pad.l + ((x - xmin) / xspan) * pw;
  const ypx = y => pad.t + (1 - (y - ymin) / (ymax - ymin)) * ph;

  ctx.strokeStyle = '#1f2d50';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const yv = ymin + (g / 4) * (ymax - ymin);
    const py = ypx(yv);
    ctx.beginPath();
    ctx.moveTo(pad.l, py);
    ctx.lineTo(w - pad.r, py);
    ctx.stroke();
    ctx.fillStyle = '#8fa2d4';
    ctx.font = '13px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'right';
    ctx.fillText(Math.abs(yv) < 0.05 ? yv.toFixed(4) : yv.toFixed(3), pad.l - 8, py + 4.5);
  }
  if (ymin <= 0 && ymax >= 0) {
    ctx.strokeStyle = '#3b4e7d';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, ypx(0));
    ctx.lineTo(w - pad.r, ypx(0));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  if (highlightIdx !== undefined && highlightIdx >= 0 && highlightIdx < xs.length) {
    const hx = xpx(xs[highlightIdx]);
    ctx.strokeStyle = 'rgba(94, 234, 212, 0.35)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(hx, pad.t);
    ctx.lineTo(hx, h - pad.b);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const maxTicks = xs.length > 14 ? 8 : xs.length;
  const step = Math.max(1, Math.ceil(xs.length / maxTicks));
  xs.forEach((xv, idx) => {
    if (idx % step !== 0 && idx !== xs.length - 1) return;
    ctx.fillStyle = '#8fa2d4';
    ctx.font = '13px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    const lbl = Number.isInteger(xv) ? String(xv) : Number(xv).toFixed(2);
    ctx.fillText(lbl, xpx(xv), h - pad.b + 19);
  });

  series.forEach(sr => {
    ctx.strokeStyle = sr.color;
    ctx.lineWidth = 2.25;
    ctx.beginPath();
    let started = false;
    sr.ys.forEach((yv, i) => {
      if (yv === null || yv === undefined || !isFinite(yv)) return;
      const px = xpx(xs[i]);
      const py = ypx(yv);
      if (!started) { ctx.moveTo(px, py); started = true; }
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    sr.ys.forEach((yv, i) => {
      if (yv === null || yv === undefined || !isFinite(yv)) return;
      const isSel = i === highlightIdx;
      ctx.fillStyle = sr.color;
      ctx.beginPath();
      ctx.arc(xpx(xs[i]), ypx(yv), isSel ? 5.5 : (xs.length > 16 ? 2.8 : 3.8), 0, 2 * Math.PI);
      ctx.fill();
      if (isSel) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
    });
  });

  let lx = pad.l + 4;
  series.forEach(sr => {
    ctx.fillStyle = sr.color;
    ctx.fillRect(lx, 9, 12, 3);
    ctx.fillStyle = '#dbe5ff';
    ctx.font = '600 13px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(sr.label, lx + 16, 16);
    lx += ctx.measureText(sr.label).width + 28;
  });

  ctx.fillStyle = '#cbd5f5';
  ctx.font = '600 14px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(xLabel, pad.l + pw / 2, h - 7);
}

function drawGroupedBars(id, groups, series, xLabel) {
  const s = setupCanvas(id);
  if (!s || !groups.length) return;
  const { ctx, w, h } = s;
  const pad = { l: 70, r: 22, t: 34, b: 54 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  let ymax = 0.1;
  series.forEach(sr => sr.ys.forEach(v => {
    if (v !== null && v !== undefined && isFinite(v)) ymax = Math.max(ymax, v);
  }));
  ymax *= 1.15;
  const ypx = y => pad.t + (1 - y / ymax) * ph;

  ctx.strokeStyle = '#1f2d50';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const yv = (g / 4) * ymax;
    const py = ypx(yv);
    ctx.beginPath();
    ctx.moveTo(pad.l, py);
    ctx.lineTo(w - pad.r, py);
    ctx.stroke();
    ctx.fillStyle = '#8fa2d4';
    ctx.font = '13px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'right';
    ctx.fillText(yv.toFixed(2), pad.l - 8, py + 4.5);
  }

  const gw = pw / groups.length;
  const bw = Math.min(26, (gw * 0.72) / Math.max(1, series.length));
  groups.forEach((gName, gi) => {
    const cx = pad.l + (gi + 0.5) * gw;
    const startX = cx - (series.length * bw) / 2;
    series.forEach((sr, si) => {
      const val = Math.max(0, sr.ys[gi] ?? 0);
      const bx = startX + si * bw + 1;
      const by = ypx(val);
      ctx.fillStyle = sr.color;
      ctx.fillRect(bx, by, Math.max(4, bw - 2), h - pad.b - by);
    });
    ctx.fillStyle = '#9fb0dc';
    ctx.font = '600 13px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(gName, cx, h - pad.b + 20);
  });

  let lx = pad.l + 4;
  series.forEach(sr => {
    ctx.fillStyle = sr.color;
    ctx.fillRect(lx, 8, 12, 12);
    ctx.fillStyle = '#dbe5ff';
    ctx.font = '600 13px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(sr.label, lx + 16, 18);
    lx += ctx.measureText(sr.label).width + 26;
  });

  ctx.fillStyle = '#cbd5f5';
  ctx.font = '600 14px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(xLabel, pad.l + pw / 2, h - 7);
}

function kpiHtml(items) {
  return items.map(it => `<div class="kpi"><div class="k">${it.k}</div><div class="v">${it.v}</div></div>`).join('');
}

function initSliders() {
  const tp = getTperpScan();
  const slTp = document.getElementById('sl-tperp');
  if (slTp && tp.length) {
    slTp.max = String(tp.length - 1);
    slTp.value = String(Math.min(2, tp.length - 1));
  }
  const jp = getJperpScan();
  const slJp = document.getElementById('sl-jperp');
  if (slJp && jp.length) {
    slJp.max = String(jp.length - 1);
    slJp.value = '0';
  }
  const tr = getTrilayerScan();
  const slTr = document.getElementById('sl-tri');
  if (slTr && tr.length) {
    slTr.max = String(tr.length - 1);
    slTr.value = '0';
  }
}

function onSliderChange() {
  renderTables();
  renderAll();
}

function renderKpis() {
  const tp = getTperpScan();
  const iTp = Number(document.getElementById('sl-tperp')?.value || 0);
  if (tp[iTp]) {
    const r = tp[iTp];
    document.getElementById('lbl-tperp').textContent = `t_perp / t = ${r.t_perp.toFixed(2)} (${r.dominant_pairing_regime})`;
    const wickP = DATA.wick_zero_check ? Number(DATA.wick_zero_check.pair_interlayer_nonlocal_nn_mean || 0).toExponential(2) : '0.00e+00';
    document.getElementById('kpi-tperp').innerHTML = kpiHtml([
      { k: 'Ground Energy E₀ / N', v: r.energy_per_site.toFixed(6) },
      { k: 'Interlayer s± P_⊥^conn(NN)', v: (r.pair_interlayer_nonlocal_nn_mean >= 0 ? '+' : '') + r.pair_interlayer_nonlocal_nn_mean.toFixed(5) },
      { k: 'Intralayer (P_∥, P_⊥)', v: `${r.pair_intralayer_parallel_disjoint_mean.toFixed(4)}, ${r.pair_intralayer_perp_disjoint_mean.toFixed(4)}` },
      { k: 'Interband P_BA^conn (k_z=0/π)', v: (r.pair_band_BA_interband_nonlocal_sum ?? 0).toFixed(5) },
      { k: 'Spin Gap Δ_s / t', v: (r.spin_gap ?? 0).toFixed(4) },
      { k: 'U=0 Wick Residual Check', v: wickP }
    ]);
  }

  const jp = getJperpScan();
  const iJp = Number(document.getElementById('sl-jperp')?.value || 0);
  if (jp[iJp]) {
    const r = jp[iJp];
    document.getElementById('lbl-jperp').textContent = `J_perp / t = ${r.J_perp.toFixed(2)} (${r.dominant_pairing_regime})`;
    document.getElementById('kpi-jperp').innerHTML = kpiHtml([
      { k: 'Ground Energy E₀ / N', v: r.energy_per_site.toFixed(6) },
      { k: 'Interlayer s± P_⊥^conn(NN)', v: (r.pair_interlayer_nonlocal_nn_mean >= 0 ? '+' : '') + r.pair_interlayer_nonlocal_nn_mean.toFixed(5) },
      { k: 'Intralayer d-wave (par, perp)', v: `${r.pair_intralayer_parallel_disjoint_mean.toFixed(4)}, ${r.pair_intralayer_perp_disjoint_mean.toFixed(4)}` },
      { k: 'Rung Spin ⟨S₀·S₁⟩_⊥', v: r.mean_interlayer_rung_spin_corr.toFixed(4) },
      { k: 'Triplet Spin Gap Δ_s / t', v: (r.spin_gap ?? 0).toFixed(4) }
    ]);
  }

  const tr = getTrilayerScan();
  const iTr = Number(document.getElementById('sl-tri')?.value || 0);
  if (tr[iTr]) {
    const r = tr[iTr];
    const regimeTag = r.delta_eps_inner < 0 ? 'Cuprate-like n_IP > n_OP' : (r.delta_eps_inner === 0 ? 'Bare kinetic open-z' : 'Hole-enriched IP');
    document.getElementById('lbl-tri').textContent = `Δε_IP / t = ${(r.delta_eps_inner >= 0 ? '+' : '') + r.delta_eps_inner.toFixed(2)} (${regimeTag})`;
    document.getElementById('kpi-tri').innerHTML = kpiHtml([
      { k: 'Outer Plane Filling n_OP (ℓ=0,2)', v: r.outer_plane_density.toFixed(4) },
      { k: 'Inner Plane Filling n_IP (ℓ=1)', v: (r.inner_plane_density ?? 0).toFixed(4) },
      { k: 'Mirror Asymmetry |n₀ − n₂|', v: r.outer_layer_mirror_asymmetry.toExponential(2) },
      { k: 'AFM Spin ⟨S·S⟩ (OP vs IP)', v: `${r.layer_nn_spin_corr[0].toFixed(4)} / ${r.layer_nn_spin_corr[1].toFixed(4)}` },
      { k: 'Disjoint Pair P_d (OP vs IP)', v: `${r.layer_pair_dwave_disjoint_mean[0].toFixed(5)} / ${r.layer_pair_dwave_disjoint_mean[1].toFixed(5)}` }
    ]);
  }

  const cb = normalizeCampsBenchmarks();
  const stm = DATA.kamestm_scan_summary;
  const p32c = cb.find(r => String(r.label || '').includes('4×2×2') && r.method === 'camps');
  const p32m = cb.find(r => String(r.label || '').includes('4×2×2') && r.method === 'mps');
  const kpiCampsEl = document.getElementById('kpi-camps');
  if (kpiCampsEl) {
    const items = [];
    if (p32c && p32m) {
      items.push({ k: '4×2×2 (P=32) CAMPS E₀/N', v: `${p32c.energy_per_site.toFixed(6)} (vs MPS ${p32m.energy_per_site.toFixed(6)})` });
      items.push({ k: '4×2×2 Rung S_EE(rung)', v: `${(p32c.mean_interlayer_bond_entropy ?? 0).toFixed(4)} (MPS ${(p32m.mean_interlayer_bond_entropy ?? 0).toFixed(4)})` });
      items.push({ k: '4×2×2 Fermion Parity ⟨(−1)^N⟩', v: (p32c.fermion_parity_expectation ?? 1.0).toFixed(6) });
    }
    if (stm) {
      items.push({ k: 'kamestm Cooperative Scan', v: `${stm.stm_commits} commits in ${Number(stm.wall_time_s).toFixed(2)}s` });
    }
    kpiCampsEl.innerHTML = kpiHtml(items);
  }
}

function renderTables() {
  const tp = getTperpScan();
  const iTp = Number(document.getElementById('sl-tperp')?.value || 0);
  if (tp.length) {
    let h = '<table><thead><tr><th>t<sub>⊥</sub>/t</th><th>E₀/N</th><th>⟨S₀·S₁⟩<sub>⊥</sub></th><th>Δ<sub>s</sub></th><th>P<sub>⊥</sub><sup>conn</sup>(NN)</th><th>P<sub>∥,par</sub><sup>conn</sup></th><th>P<sub>∥,perp</sub><sup>conn</sup></th><th>P<sub>BA</sub><sup>conn</sup> (s<sub>±</sub>)</th><th>Regime</th></tr></thead><tbody>';
    tp.forEach((r, idx) => {
      const cls = idx === iTp ? ' class="selected-row"' : '';
      h += `<tr${cls}><td>${r.t_perp.toFixed(2)}</td><td>${r.energy_per_site.toFixed(6)}</td><td>${r.mean_interlayer_rung_spin_corr.toFixed(4)}</td><td>${(r.spin_gap ?? 0).toFixed(4)}</td><td>${r.pair_interlayer_nonlocal_nn_mean.toFixed(5)}</td><td>${r.pair_intralayer_parallel_disjoint_mean.toFixed(5)}</td><td>${r.pair_intralayer_perp_disjoint_mean.toFixed(5)}</td><td>${(r.pair_band_BA_interband_nonlocal_sum ?? 0).toFixed(5)}</td><td><span class="${badgeClass(r.dominant_pairing_regime)}">${r.dominant_pairing_regime}</span></td></tr>`;
    });
    document.getElementById('tbl-tperp').innerHTML = h + '</tbody></table>';
  }

  const jp = getJperpScan();
  const iJp = Number(document.getElementById('sl-jperp')?.value || 0);
  if (jp.length) {
    let h = '<table><thead><tr><th>J<sub>⊥</sub>/t</th><th>E₀/N</th><th>⟨S₀·S₁⟩<sub>⊥</sub></th><th>Δ<sub>s</sub></th><th>P<sub>⊥</sub><sup>conn</sup>(NN)</th><th>P<sub>∥,par</sub><sup>conn</sup></th><th>P<sub>∥,perp</sub><sup>conn</sup></th><th>P<sub>BA</sub><sup>conn</sup></th><th>Regime</th></tr></thead><tbody>';
    jp.forEach((r, idx) => {
      const cls = idx === iJp ? ' class="selected-row"' : '';
      h += `<tr${cls}><td>${r.J_perp.toFixed(2)}</td><td>${r.energy_per_site.toFixed(6)}</td><td>${r.mean_interlayer_rung_spin_corr.toFixed(4)}</td><td>${(r.spin_gap ?? 0).toFixed(4)}</td><td>${r.pair_interlayer_nonlocal_nn_mean.toFixed(5)}</td><td>${r.pair_intralayer_parallel_disjoint_mean.toFixed(5)}</td><td>${r.pair_intralayer_perp_disjoint_mean.toFixed(5)}</td><td>${(r.pair_band_BA_interband_nonlocal_sum ?? 0).toFixed(5)}</td><td><span class="${badgeClass(r.dominant_pairing_regime)}">${r.dominant_pairing_regime}</span></td></tr>`;
    });
    document.getElementById('tbl-jperp').innerHTML = h + '</tbody></table>';
  }

  const tr = getTrilayerScan();
  const iTr = Number(document.getElementById('sl-tri')?.value || 0);
  if (tr.length) {
    let h = '<table><thead><tr><th>Δε<sub>IP</sub>/t</th><th>E₀/N</th><th>n<sub>OP</sub> (ℓ=0,2)</th><th>n<sub>IP</sub> (ℓ=1)</th><th>|n₀−n₂|</th><th>⟨S·S⟩<sub>OP</sub></th><th>⟨S·S⟩<sub>IP</sub></th><th>P<sub>d,OP</sub><sup>conn</sup></th><th>P<sub>d,IP</sub><sup>conn</sup></th></tr></thead><tbody>';
    tr.forEach((r, idx) => {
      const cls = idx === iTr ? ' class="selected-row"' : '';
      const sOp = (r.layer_nn_spin_corr && r.layer_nn_spin_corr[0] !== undefined) ? r.layer_nn_spin_corr[0].toFixed(4) : '0.0000';
      const sIp = (r.layer_nn_spin_corr && r.layer_nn_spin_corr[1] !== undefined) ? r.layer_nn_spin_corr[1].toFixed(4) : '0.0000';
      const pOp = (r.layer_pair_dwave_disjoint_mean && r.layer_pair_dwave_disjoint_mean[0] !== undefined) ? r.layer_pair_dwave_disjoint_mean[0].toFixed(5) : '0.00000';
      const pIp = (r.layer_pair_dwave_disjoint_mean && r.layer_pair_dwave_disjoint_mean[1] !== undefined) ? r.layer_pair_dwave_disjoint_mean[1].toFixed(5) : '0.00000';
      h += `<tr${cls}><td>${(r.delta_eps_inner >= 0 ? '+' : '') + r.delta_eps_inner.toFixed(2)}</td><td>${r.energy_per_site.toFixed(6)}</td><td>${r.outer_plane_density.toFixed(4)}</td><td>${(r.inner_plane_density ?? 0).toFixed(4)}</td><td>${r.outer_layer_mirror_asymmetry.toExponential(2)}</td><td>${sOp}</td><td>${sIp}</td><td>${pOp}</td><td>${pIp}</td></tr>`;
    });
    document.getElementById('tbl-trilayer').innerHTML = h + '</tbody></table>';
  }

  const cb = normalizeCampsBenchmarks();
  if (cb.length) {
    let h = '<table><thead><tr><th>Cluster (Qubits)</th><th>Method</th><th>E₀/N</th><th>S<sub>EE</sub><sup>max</sup></th><th>S<sub>EE</sub>(rung)</th><th>⟨(−1)<sup>N</sup>⟩</th><th>P<sub>⊥</sub><sup>conn</sup>(NN)</th></tr></thead><tbody>';
    cb.forEach(r => {
      const parity = r.fermion_parity_expectation ?? r.fermion_parity ?? 1.0;
      const sRung = r.mean_interlayer_bond_entropy !== undefined && r.mean_interlayer_bond_entropy !== null ? r.mean_interlayer_bond_entropy.toFixed(4) : '—';
      h += `<tr><td>${r.label || 'Cluster'}</td><td><span class="badge">${String(r.method || '').toUpperCase()}</span></td><td>${r.energy_per_site.toFixed(6)}</td><td>${(r.mps_max_entropy ?? r.half_cut_entropy ?? 0).toFixed(4)}</td><td>${sRung}</td><td>${Number(parity).toFixed(6)}</td><td>${(r.pair_interlayer_nonlocal_nn_mean ?? 0).toFixed(5)}</td></tr>`;
    });
    document.getElementById('tbl-camps').innerHTML = h + '</tbody></table>';
  }
}

function renderAll() {
  renderKpis();

  const tp = getTperpScan();
  const iTp = Number(document.getElementById('sl-tperp')?.value || 0);
  if (tp.length) {
    const xs = tp.map(r => r.t_perp);
    drawLineChart('cv-tperp-pair', xs, [
      { label: 'Interlayer s± P_⊥(NN)', color: '#38bdf8', ys: tp.map(r => r.pair_interlayer_nonlocal_nn_mean) },
      { label: 'Intralayer P_∥(par)', color: '#f472b6', ys: tp.map(r => r.pair_intralayer_parallel_disjoint_mean) },
      { label: 'Intralayer P_⊥(perp)', color: '#fbbf24', ys: tp.map(r => r.pair_intralayer_perp_disjoint_mean) }
    ], 'Interlayer hopping t_perp / t (3×2×2 doped bilayer, U/t = 8)', iTp);
    drawLineChart('cv-tperp-band', xs, [
      { label: 'Interband P_BA (s± < 0)', color: '#5eead4', ys: tp.map(r => r.pair_band_BA_interband_nonlocal_sum) },
      { label: 'Rung spin ⟨S₀·S₁⟩_⊥', color: '#a78bfa', ys: tp.map(r => r.mean_interlayer_rung_spin_corr) },
      { label: 'Spin gap Δ_s / t', color: '#fb923c', ys: tp.map(r => r.spin_gap) }
    ], 'Interlayer hopping t_perp / t', iTp);
  }

  const jp = getJperpScan();
  const iJp = Number(document.getElementById('sl-jperp')?.value || 0);
  if (jp.length) {
    const xs = jp.map(r => r.J_perp);
    drawLineChart('cv-jperp-pair', xs, [
      { label: 'Interlayer s± P_⊥(NN)', color: '#38bdf8', ys: jp.map(r => r.pair_interlayer_nonlocal_nn_mean) },
      { label: 'Intralayer par (>0)', color: '#f472b6', ys: jp.map(r => r.pair_intralayer_parallel_disjoint_mean) },
      { label: 'Intralayer perp (<0 d-wave)', color: '#fbbf24', ys: jp.map(r => r.pair_intralayer_perp_disjoint_mean) }
    ], 'Interlayer superexchange J_perp / t (3×2×2, P=24, δ=1/3)', iJp);
    drawLineChart('cv-jperp-spin', xs, [
      { label: 'Interlayer ⟨S₀·S₁⟩_⊥', color: '#38bdf8', ys: jp.map(r => r.mean_interlayer_rung_spin_corr) },
      { label: 'Intralayer ⟨S_i·S_j⟩_xy', color: '#f472b6', ys: jp.map(r => r.mean_intralayer_nn_spin_corr) },
      { label: 'Spin gap Δ_s / t', color: '#5eead4', ys: jp.map(r => r.spin_gap) }
    ], 'Interlayer superexchange J_perp / t (3×2×2, P=24)', iJp);
  }

  const tr = getTrilayerScan();
  const iTr = Number(document.getElementById('sl-tri')?.value || 0);
  if (tr.length) {
    const xs = tr.map(r => r.delta_eps_inner);
    drawLineChart('cv-tri-dens', xs, [
      { label: 'Outer Plane n_OP (ℓ=0,2)', color: '#38bdf8', ys: tr.map(r => r.outer_plane_density) },
      { label: 'Inner Plane n_IP (ℓ=1)', color: '#a78bfa', ys: tr.map(r => r.inner_plane_density) }
    ], 'Inner-plane potential offset Δε_IP / t (2×2×3 Trilayer, P=24)', iTr);
    drawLineChart('cv-tri-pair', xs, [
      { label: 'OP pair P_d(OP)', color: '#38bdf8', ys: tr.map(r => (r.layer_pair_dwave_disjoint_mean || [])[0] ?? 0) },
      { label: 'IP pair P_d(IP)', color: '#a78bfa', ys: tr.map(r => (r.layer_pair_dwave_disjoint_mean || [])[1] ?? 0) },
      { label: 'OP AFM −⟨S·S⟩/10', color: '#5eead4', ys: tr.map(r => -0.1 * ((r.layer_nn_spin_corr || [])[0] ?? 0)) },
      { label: 'IP AFM −⟨S·S⟩/10', color: '#fbbf24', ys: tr.map(r => -0.1 * ((r.layer_nn_spin_corr || [])[1] ?? 0)) }
    ], 'Inner-plane potential offset Δε_IP / t (2×2×3 Trilayer, P=24)', iTr);
  }

  const ent = DATA.camps_bond_profile || null;
  if (ent && ent.camps && ent.mps) {
    const bs = ent.camps.map((_, i) => i + 1);
    drawLineChart('cv-camps-ent', bs, [
      { label: '12-Coset Z₂F CAMPS S_EE(b)', color: '#5eead4', ys: ent.camps },
      { label: 'Standard 2-Site DMRG (MPS) S_EE(b)', color: '#f472b6', ys: ent.mps }
    ], 'MPS bond index b across 4×2×2 (P = 32, vertical-rung-major ordering)');
  }

  const cb = normalizeCampsBenchmarks();
  if (cb.length) {
    const labelsSeen = [];
    cb.forEach(r => {
      if ((r.method === 'camps' || r.method === 'mps') && !labelsSeen.includes(r.label)) {
        labelsSeen.push(r.label);
      }
    });
    if (labelsSeen.length) {
      const shortNames = labelsSeen.map(l => {
        if (l.includes('U=0')) return '2×1×2 (U=0)';
        if (l.includes('U=6')) return '2×1×2 (U=6)';
        if (l.includes('2×2×2')) return '2×2×2 (P=16)';
        if (l.includes('4×2×2')) return '4×2×2 (P=32)';
        return l.slice(0, 14);
      });
      const findVal = (lbl, meth, key) => {
        const rec = cb.find(r => r.label === lbl && r.method === meth);
        return rec ? (rec[key] ?? rec.mps_max_entropy ?? 0) : 0;
      };
      drawGroupedBars('cv-camps-bar', shortNames, [
        { label: 'CAMPS S_EE(rung)', color: '#5eead4', ys: labelsSeen.map(l => findVal(l, 'camps', 'mean_interlayer_bond_entropy')) },
        { label: 'MPS S_EE(rung)', color: '#f472b6', ys: labelsSeen.map(l => findVal(l, 'mps', 'mean_interlayer_bond_entropy')) },
        { label: 'CAMPS S_EE^max', color: '#38bdf8', ys: labelsSeen.map(l => findVal(l, 'camps', 'mps_max_entropy')) },
        { label: 'MPS S_EE^max', color: '#fbbf24', ys: labelsSeen.map(l => findVal(l, 'mps', 'mps_max_entropy')) }
      ], 'Bilayer cluster benchmark (vertical-rung & peak MPS entanglement)');
    }
  }
}

window.addEventListener('resize', () => requestAnimationFrame(renderAll));
initSliders();
renderTables();
renderAll();
requestAnimationFrame(renderAll);
</script>
</body>
</html>
"""
    from .explorer_nav import explorer_nav_html

    template = template.replace("__EQ_NAV__", explorer_nav_html("multilayer_hubbard_sc_explorer.html", "    "))
    return template.replace("__PAYLOAD_JSON__", data_json)
