# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Generalized Local Hilbert Spaces (d >= 2), Exact Compressed FSA Matrix Product Operators,
Bipartite U(1)-Sector Lanczos Exact Diagonalization, and Spin-1 Haldane / AKLT Chains
=========================================================================================

Extends Equipoise beyond qubit / Pauli-string (d = 2) representations to arbitrary finite
local Hilbert spaces (`LocalHilbertSpace`, d >= 2: Spin-1 qutrits d = 3, general Spin-S
d = 2S + 1, occupation-truncated Bosons d = n_max + 1, and heterogeneous per-site lattices)
without forcing artificial qubit encodings:

1. `LocalHilbertSpace` & `LocalOperatorMPO`:
   - Declarative local state spaces with optional integer U(1) quantum numbers (e.g., S^z
     for Spin-S or particle occupation n for Bosons) and named local d x d operators.
   - Finite-state-automaton (FSA) Matrix Product Operator (`LocalOperatorMPO`) builder for
     arbitrary 1-site and 2-site interactions (automatically SVD-decomposed into minimal
     operator-Schmidt rank R <= d^2) plus O(1)-channel quadratic U(1) sector targeting
     `Lambda * (sum_i Q_i - Q_target)^2` (adding only +1 to MPO bond dimension D_H for
     any system size L) and exact O(L) contraction of `<psi|H^2|psi>` for machine-checked
     `ValidationCertificate` energy variance `sigma_H^2 = <H^2> - <H>^2`.

2. Bipartite Block-Structured Canonical U(1) Sector Lanczos ED (`Spin1HaldaneChain.exact_sector_ed`):
   - Splits L sites into left/right halves (L_A = L // 2, L_B = L - L_A) grouped by U(1)
     half-charge q_A (with q_B = Q_target - q_A), eliminating O(log dim) binary searches in
     favor of O(1) dense block Kronecker contractions `H_A @ Psi + Psi @ H_B^T + H_AB(Psi)`.
   - Scales up to canonical sector dimension `dim_sector <= 650,000` (e.g., L = 14 Spin-1
     sites in a 3^14 = 4,782,969 Hilbert space, S_tot^z = 0 sector dim = 616,227) and
     extracts the exact half-chain Schmidt entanglement spectrum directly from the `(q_A, q_B)`
     blocks in milliseconds.

3. `Spin1HaldaneChain` & Analytical AKLT Cross-Validation (`aklt_exact_mps_tensors`):
   - Solves the Spin-1 bilinear-biquadratic chain with single-ion anisotropy and fields:
       H = sum_{<ij>} J [ S_i . S_j + beta_bq (S_i . S_j)^2 ]
           + D sum_i (S_i^z)^2 - hz sum_i S_i^z - hx sum_i S_i^x - hy sum_i S_i^y
   - Evaluates all 5 Symmetry-Protected Topological (SPT) Haldane / AKLT diagnostics:
     * Haldane bulk excitation gap `haldane_gap` (PBC: E_0(S^z=1) - E_0(S^z=0);
       OBC: E_0(S^z=2) - min(E_0(S^z=0), E_0(S^z=1)) above the 4-fold open-edge manifold),
     * Kennedy-Tasaki fractionalized Spin-1/2 open-edge singlet-triplet splitting
       `edge_triplet_splitting = |E_0(S^z=1) - E_0(S^z=0)|` and localized end-spin accumulation
       `edge_spin_left`, `edge_spin_right` (`-> +1/2` each in the S_tot^z = +1 edge state),
     * den Nijs-Rommelse nonlocal string order parameter
       `O_str^z(i, j) = -< S_i^z exp(i * pi * sum_{k=i+1}^{j-1} S_k^z) S_j^z >`
       (`= 4/9` at the AKLT point beta_bq = 1/3, `~ 0.3743` at beta_bq = 0, `-> 0` in Large-D),
     * Pollmann-Turner-Berg-Oshikawa half-chain entanglement spectrum `{p_alpha}` and
       even-fold SPT doublet pairing diagnostic `spt_entanglement_doublet_splitting`,
     * Exact analytical `chi = 2` AKLT Matrix Product State (`aklt_exact_mps_tensors`,
       `E_0 = -(2/3) * J * N_bonds`, `sigma_H^2 = 0`) cross-validation.

References:
  - F. D. M. Haldane, Phys. Lett. A 93, 464 (1983); Phys. Rev. Lett. 50, 1153 (1983).
  - I. Affleck, T. Kennedy, E. H. Lieb, and H. Tasaki, Phys. Rev. Lett. 59, 799 (1987);
    Commun. Math. Phys. 115, 477 (1988).
  - M. den Nijs and K. Rommelse, Phys. Rev. B 40, 4709 (1989).
  - T. Kennedy and H. Tasaki, Phys. Rev. B 45, 304 (1992).
  - S. R. White and D. A. Huse, Phys. Rev. B 48, 3844 (1993).
  - F. Pollmann, E. Berg, A. M. Turner, and M. Oshikawa, Phys. Rev. B 81, 064439 (2010),
    arXiv:0910.1811.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .lattice_graph_components import EXTRA_HOPPING, links_between_groups, with_sites
from .stm import (
    current_bound_run,
    stm_check_stopped,
    stm_publish_variational_sweep,
)


MAX_LOCAL_SECTOR_ED_DIM = 650_000
#: The exact spin-1 solver enumerates all states of each half of the numbering, whatever the sector: at most 15 sites.
MAX_SPIN1_HALF_DIM = 3 ** 15
#: Levels closer than this to the ground energy, relative to it (at least 1), belong to the ground state.
DEGENERATE = 1.0e-7
#: The level above the ground state is given if a sector holds fewer ground states than this.
MAX_GROUND_STATES = 16


def _gram_qr_svd_tall(
    a: np.ndarray,
    *,
    force_gram_eigh: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Unconditionally convergent fallback SVD for `a` of shape `(m, n)` with `m >= n` when
    LAPACK `?gesdd` (`np.linalg.svd`) raises `LinAlgError("SVD did not converge")`.
    Combines QR preconditioning (`a = Q_0 R_0`), retry on triangular `R_0`, and Hermitian
    Gram `eigh(R_0^dag R_0)` followed by two Golub-Kahan `URV` QR sweeps so both `U` and `Vh`
    are strictly isometric to machine precision without squared-condition-number singular-value loss.
    """
    m, n = a.shape
    scale = float(np.max(np.abs(a)))
    if not math.isfinite(scale) or scale <= 0.0:
        return np.eye(m, n, dtype=a.dtype), np.zeros(n, dtype=np.float64), np.eye(n, n, dtype=a.dtype)
    a_s = a / scale
    q0, r0 = np.linalg.qr(a_s, mode="reduced")
    if not force_gram_eigh:
        try:
            ur, sr, vhr = np.linalg.svd(r0, full_matrices=False)
            return q0 @ ur, np.asarray(sr, dtype=np.float64) * scale, vhr
        except np.linalg.LinAlgError:
            pass

    gram = r0.conj().T @ r0
    gram = 0.5 * (gram + gram.conj().T)
    _, v_cols = np.linalg.eigh(gram)
    v_cols = v_cols[:, ::-1]
    b0 = r0 @ v_cols
    qu1, ra = np.linalg.qr(b0, mode="reduced")
    qv1, rb = np.linalg.qr(ra.conj().T, mode="reduced")
    qu2, r_fin = np.linalg.qr(rb.conj().T, mode="reduced")

    u_sub = qu1 @ qu2
    v_tot = v_cols @ qv1
    d_fin = np.diag(r_fin)
    sv_raw = np.abs(d_fin).astype(np.float64)
    phases = np.ones(n, dtype=a_s.dtype)
    nz = sv_raw > 0.0
    phases[nz] = d_fin[nz] / sv_raw[nz]
    u_tot = (q0 @ u_sub) * phases[None, :]
    vh_tot = v_tot.conj().T
    order = np.argsort(sv_raw)[::-1]
    return u_tot[:, order], sv_raw[order] * scale, vh_tot[order, :]


def safe_svd(mat: np.ndarray, *, force_fallback: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Drop-in replacement for `np.linalg.svd(mat, full_matrices=False)` with automatic fallback
    to QR-preconditioned Hermitian Gram `eigh` + `URV` refinement if LAPACK `gesdd` fails to converge.
    """
    arr = np.asarray(mat)
    if not np.issubdtype(arr.dtype, np.inexact):
        arr = arr.astype(np.float64)
    if not force_fallback:
        try:
            return np.linalg.svd(arr, full_matrices=False)
        except np.linalg.LinAlgError:
            pass
    m, n = arr.shape
    if m < n:
        u_t, sv_t, vh_t = _gram_qr_svd_tall(arr.conj().T, force_gram_eigh=force_fallback)
        return vh_t.conj().T, sv_t, u_t.conj().T
    return _gram_qr_svd_tall(arr, force_gram_eigh=force_fallback)


@dataclass(frozen=True)
class LocalHilbertSpace:
    """
    Finite local Hilbert space of dimension `dim >= 2` for a single lattice site, with optional
    integer-scaled `U(1)` quantum numbers (`u1_charges`, e.g., `(+1, 0, -1)` for Spin-1 `S^z` or
    `(0, 1, ..., n_max)` for occupation-truncated Bosons) and standard `dim x dim` local operators.
    """

    kind: str
    dim: int
    basis_labels: Tuple[str, ...]
    u1_charges: Tuple[int, ...] | None
    u1_scale: float
    operators: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        if self.dim < 2:
            raise ValueError(f"LocalHilbertSpace.dim must be >= 2, got {self.dim}")
        if len(self.basis_labels) != self.dim:
            raise ValueError("basis_labels length must equal dim")
        if self.u1_charges is not None and len(self.u1_charges) != self.dim:
            raise ValueError("u1_charges length must equal dim")
        for name, mat in self.operators.items():
            arr = np.asarray(mat, dtype=np.complex128)
            if arr.shape != (self.dim, self.dim):
                raise ValueError(f"Operator {name!r} has shape {arr.shape}, expected {(self.dim, self.dim)}")

    def op(self, name: str) -> np.ndarray:
        if name == "I":
            return np.eye(self.dim, dtype=np.complex128)
        return np.asarray(self.operators[name], dtype=np.complex128)

    @classmethod
    def spin_s(cls, two_s: int) -> "LocalHilbertSpace":
        """Constructs the `(2S + 1)`-dimensional local space for spin `S = two_s / 2` (`two_s >= 1`)."""
        if two_s < 1:
            raise ValueError(f"two_s = 2*S must be >= 1, got {two_s}")
        d = two_s + 1
        s_val = 0.5 * float(two_s)
        # Basis ordered from m = +S down to -S (matching standard |+1>, |0>, |-1> for S = 1)
        m_vals = [s_val - float(k) for k in range(d)]
        sz = np.diag(np.asarray(m_vals, dtype=np.complex128))
        sp = np.zeros((d, d), dtype=np.complex128)
        for k in range(1, d):
            m_low = m_vals[k]
            sp[k - 1, k] = math.sqrt(max(0.0, s_val * (s_val + 1.0) - m_low * (m_low + 1.0)))
        sm = sp.conj().T
        sx = 0.5 * (sp + sm)
        sy = -0.5j * (sp - sm)
        sz2 = sz @ sz
        exp_ipi_sz = np.diag(np.exp(1.0j * math.pi * np.asarray(m_vals, dtype=np.float64))).astype(np.complex128)
        if two_s % 2 == 0:
            # Integer spin: S^z eigenvalues are already integers (u1_scale = 1.0)
            charges = tuple(int(round(m)) for m in m_vals)
            u1_scale = 1.0
            labels = tuple(f"+{c}" if c > 0 else str(c) for c in charges)
        else:
            # Half-integer spin: store 2*S^z as integers (u1_scale = 0.5)
            charges = tuple(int(round(2.0 * m)) for m in m_vals)
            u1_scale = 0.5
            labels = tuple(f"+{c}/2" if c > 0 else f"{c}/2" for c in charges)
        kind = "spin_half" if two_s == 1 else ("spin_1" if two_s == 2 else f"spin_{two_s}_half")
        return cls(
            kind=kind,
            dim=d,
            basis_labels=labels,
            u1_charges=charges,
            u1_scale=u1_scale,
            operators={
                "I": np.eye(d, dtype=np.complex128),
                "Sx": sx,
                "Sy": sy,
                "Sz": sz,
                "Sp": sp,
                "Sm": sm,
                "Sz2": sz2,
                "exp_ipi_Sz": exp_ipi_sz,
            },
        )

    @classmethod
    def spin_1(cls) -> "LocalHilbertSpace":
        """Canonical qutrit (`d = 3`) Spin-1 local Hilbert space (`|+1>, |0>, |-1>`)."""
        return cls.spin_s(2)

    @classmethod
    def spin_half(cls) -> "LocalHilbertSpace":
        """Canonical qubit (`d = 2`) Spin-1/2 local Hilbert space (`|+1/2>, |-1/2>`)."""
        return cls.spin_s(1)

    @classmethod
    def boson(cls, n_max: int = 3) -> "LocalHilbertSpace":
        """Occupation-truncated Boson local Hilbert space (`d = n_max + 1`, `|0>, |1>, ..., |n_max>`)."""
        if n_max < 1:
            raise ValueError(f"Boson truncation n_max must be >= 1, got {n_max}")
        d = int(n_max) + 1
        b = np.zeros((d, d), dtype=np.complex128)
        for n in range(1, d):
            b[n - 1, n] = math.sqrt(float(n))
        bdag = b.conj().T
        n_op = np.diag(np.arange(d, dtype=np.complex128))
        nn_minus_1 = n_op @ (n_op - np.eye(d, dtype=np.complex128))
        return cls(
            kind="boson",
            dim=d,
            basis_labels=tuple(str(n) for n in range(d)),
            u1_charges=tuple(range(d)),
            u1_scale=1.0,
            operators={
                "I": np.eye(d, dtype=np.complex128),
                "b": b,
                "bdag": bdag,
                "n": n_op,
                "n_n_minus_1": nn_minus_1,
            },
        )


def decompose_two_site_operator(
    op_ij: np.ndarray,
    d_i: int,
    d_j: int,
    tol: float = 1e-13,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Exact operator-Schmidt SVD decomposition of a `(d_i * d_j) x (d_i * d_j)` two-site operator
    into a minimal sum `sum_{r=1}^R A_i^{(r)} (x) B_j^{(r)}` with `R <= min(d_i^2, d_j^2)`.
    """
    mat = np.asarray(op_ij, dtype=np.complex128).reshape(d_i, d_j, d_i, d_j)
    # Permute (s_i, s_j, s_i', s_j') -> (s_i, s_i', s_j, s_j')
    reord = mat.transpose(0, 2, 1, 3).reshape(d_i * d_i, d_j * d_j)
    u, sv, vh = safe_svd(reord)
    terms: List[Tuple[np.ndarray, np.ndarray]] = []
    for r, s_val in enumerate(sv):
        if float(s_val) <= tol:
            continue
        root_s = math.sqrt(float(s_val))
        a_op = (root_s * u[:, r]).reshape(d_i, d_i)
        b_op = (root_s * vh[r, :]).reshape(d_j, d_j)
        terms.append((a_op, b_op))
    return terms


@dataclass
class LocalOperatorMPO:
    """
    Exact Finite-State-Automaton Matrix Product Operator `W[0], ..., W[L-1]` over arbitrary
    site dimensions `(d_0, ..., d_{L-1})`, where `W[i]` has shape `(D_L, d_i, d_i, D_R)` with
    `D_0 = 1` and `D_L = 1`.
    """

    spaces: Tuple[LocalHilbertSpace, ...]
    tensors: List[np.ndarray]

    @property
    def num_sites(self) -> int:
        return len(self.spaces)

    @property
    def max_bond_dim(self) -> int:
        return max(max(int(w.shape[0]), int(w.shape[3])) for w in self.tensors)

    @classmethod
    def build(
        cls,
        spaces: Sequence[LocalHilbertSpace],
        onsite_ops: Mapping[int, np.ndarray],
        two_site_ops: Sequence[Tuple[int, int, np.ndarray]],
        *,
        constant_shift: float = 0.0,
        u1_penalty_weight: float = 0.0,
        u1_target_charge_int: int | None = None,
    ) -> "LocalOperatorMPO":
        """
        Builds an exact, zero-approximation FSA MPO for `c_0 I + sum_i h_i + sum_{i<j} h_{ij}`,
        optionally adding the O(1)-channel quadratic U(1) sector penalty
        `Lambda * (sum_i Q_i - Q_target)^2` (+1 MPO virtual channel for any L).
        """
        sp_tup = tuple(spaces)
        n = len(sp_tup)
        if n < 2:
            raise ValueError("LocalOperatorMPO requires at least 2 sites")

        h1: List[np.ndarray] = [
            np.zeros((sp_tup[i].dim, sp_tup[i].dim), dtype=np.complex128) for i in range(n)
        ]
        if abs(constant_shift) > 0.0:
            h1[0] = h1[0] + float(constant_shift) * np.eye(sp_tup[0].dim, dtype=np.complex128)
        for idx, mat in onsite_ops.items():
            h1[int(idx)] = h1[int(idx)] + np.asarray(mat, dtype=np.complex128)

        # Decompose every 2-site interaction (i < j) into minimal operator-Schmidt terms
        # Each flight record is (i_start, j_end, A_op, B_op)
        flights: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
        for i_raw, j_raw, mat2 in two_site_ops:
            i, j = int(i_raw), int(j_raw)
            if i == j:
                raise ValueError("two_site_ops requires i != j")
            if i > j:
                d_i, d_j = sp_tup[i].dim, sp_tup[j].dim
                # Swap tensor factors (i, j) -> (j, i)
                m_perm = (
                    np.asarray(mat2, dtype=np.complex128)
                    .reshape(d_i, d_j, d_i, d_j)
                    .transpose(1, 0, 3, 2)
                    .reshape(d_j * d_i, d_j * d_i)
                )
                i, j, mat2 = j, i, m_perm
            for a_op, b_op in decompose_two_site_operator(mat2, sp_tup[i].dim, sp_tup[j].dim):
                flights.append((i, j, a_op, b_op))

        use_u1_pen = (
            u1_penalty_weight > 0.0
            and u1_target_charge_int is not None
            and all(s.u1_charges is not None for s in sp_tup)
        )
        q_ops: List[np.ndarray] = []
        if use_u1_pen:
            lam = float(u1_penalty_weight)
            q_targ = float(u1_target_charge_int)
            h1[0] = h1[0] + (lam * q_targ * q_targ) * np.eye(sp_tup[0].dim, dtype=np.complex128)
            for k in range(n):
                qk = np.diag(np.asarray(sp_tup[k].u1_charges, dtype=np.complex128))
                q_ops.append(qk)
                h1[k] = h1[k] + lam * (qk @ qk - (2.0 * q_targ) * qk)

        # Determine active channels across each internal bond cut b in {1, ..., n - 1}
        # Channel indices on bond b (between site b-1 and site b):
        #   0 : 'completed' (propagates I to right end)
        #   1 .. K_b : in-flight 2-site terms with i_start <= b - 1 and j_end >= b
        #   (+1 optional U(1) running-sum channel if use_u1_pen)
        #   last : 'start' (propagates I from left end)
        active_flights_at_cut: List[List[int]] = [[] for _ in range(n + 1)]
        for f_id, (i_s, j_e, _, _) in enumerate(flights):
            for b in range(i_s + 1, j_e + 1):
                active_flights_at_cut[b].append(f_id)

        def bond_layout(b: int) -> Tuple[int, Dict[int, int], int | None, int | None]:
            if b == 0:
                return 1, {}, None, 0
            if b == n:
                return 1, {}, None, None
            f_map: Dict[int, int] = {}
            nxt = 1
            for f_id in active_flights_at_cut[b]:
                f_map[f_id] = nxt
                nxt += 1
            u1_ch: int | None = None
            if use_u1_pen:
                u1_ch = nxt
                nxt += 1
            start_ch = nxt
            return nxt + 1, f_map, u1_ch, start_ch

        tensors: List[np.ndarray] = []
        for k in range(n):
            d_k = sp_tup[k].dim
            id_k = np.eye(d_k, dtype=np.complex128)
            dim_l, fmap_l, u1_l, start_l = bond_layout(k)
            dim_r, fmap_r, u1_r, start_r = bond_layout(k + 1)
            w = np.zeros((dim_l, d_k, d_k, dim_r), dtype=np.complex128)

            # 1. Propagate 'completed' (row 0 when k > 0 -> col 0)
            if k > 0:
                w[0, :, :, 0] += id_k
            # 2. Propagate 'start' (row start_l -> col start_r when k < n - 1) + onsite h1[k] -> col 0
            assert start_l is not None
            if start_r is not None:
                w[start_l, :, :, start_r] += id_k
            w[start_l, :, :, 0] += h1[k]

            # 3. 2-site flights launching at k, passing through k, or closing at k
            for f_id, (i_s, j_e, a_op, b_op) in enumerate(flights):
                if i_s == k:
                    w[start_l, :, :, fmap_r[f_id]] += a_op
                elif i_s < k < j_e:
                    w[fmap_l[f_id], :, :, fmap_r[f_id]] += id_k
                elif j_e == k:
                    w[fmap_l[f_id], :, :, 0] += b_op

            # 4. O(1)-channel quadratic U(1) penalty: 2 * Lambda * sum_{i < j} Q_i Q_j
            if use_u1_pen:
                lam = float(u1_penalty_weight)
                if u1_r is not None:
                    w[start_l, :, :, u1_r] += (2.0 * lam) * q_ops[k]
                if u1_l is not None and u1_r is not None:
                    w[u1_l, :, :, u1_r] += id_k
                if u1_l is not None:
                    w[u1_l, :, :, 0] += q_ops[k]

            tensors.append(w)

        return cls(spaces=sp_tup, tensors=tensors)

    @property
    def max_bond_dim(self) -> int:
        """Maximum MPO virtual bond dimension `max_k D_k`."""
        if not self.tensors:
            return 1
        return max(max(int(w.shape[0]), int(w.shape[3])) for w in self.tensors)

    def compress_fsa_internal(self, tol: float = 1.0e-13) -> "LocalOperatorMPO":
        """
        Exact rank-revealing L->R + R->L SVD compression acting exclusively on the
        internal ('in-flight', `1 .. D_k - 2`) virtual channels of an FSA MPO while
        strictly preserving channel `0` ('completed' `I`) and channel `D_k - 1`
        ('start' `I`).

        Preserving the exact boundary channels guarantees compatibility with Zaletel's
        2nd-order complex-step `W^I` MPO propagator while reducing 2D lattice and
        `t-J` (+ 3-site correlated hopping) MPO bond dimensions by `2x--6x`.
        """
        n = len(self.tensors)
        if n < 2:
            return self
        ws = [np.array(w, dtype=np.complex128, copy=True) for w in self.tensors]
        if ws[0].shape[0] != 1 or ws[-1].shape[3] != 1:
            return self

        # Verify strict FSA boundary channel invariants before touching internal block
        for k in range(n):
            d_k = self.spaces[k].dim
            id_k = np.eye(d_k, dtype=np.complex128)
            dl, _, _, dr = ws[k].shape
            if k > 0:
                if dl < 2:
                    return self
                if float(np.linalg.norm(ws[k][0, :, :, 0] - id_k)) > 1.0e-12:
                    return self
                if dr > 1 and float(np.linalg.norm(ws[k][0, :, :, 1:])) > 1.0e-12:
                    return self
            if k < n - 1:
                if dr < 2:
                    return self
                s_row = 0 if k == 0 else (dl - 1)
                if float(np.linalg.norm(ws[k][s_row, :, :, dr - 1] - id_k)) > 1.0e-12:
                    return self
                if s_row > 0 and float(np.linalg.norm(ws[k][:s_row, :, :, dr - 1])) > 1.0e-12:
                    return self

        # 1. Left-to-right orthogonalization of internal channels `1 .. dr - 2`
        for k in range(n - 1):
            w_l = ws[k]
            w_r = ws[k + 1]
            dl, d_l, _, dr = w_l.shape
            _, d_r, _, dr_next = w_r.shape
            m = dr - 2
            if m <= 0:
                continue
            l_start = 0 if k == 0 else 1
            r_end = 1 if (k + 1 == n - 1) else (dr_next - 1)

            a_blk = w_l[l_start:dl, :, :, 1 : dr - 1].reshape((dl - l_start) * d_l * d_l, m)
            a_norm = float(np.linalg.norm(a_blk))
            if a_norm <= 1.0e-30:
                keep = 0
                u_k = np.zeros((a_blk.shape[0], 0), dtype=np.complex128)
                r_mat = np.zeros((0, m), dtype=np.complex128)
            else:
                u_m, sv, vh_m = safe_svd(a_blk)
                thresh = float(tol) * float(sv[0])
                keep = int(np.sum(sv > thresh))
                u_k = u_m[:, :keep]
                r_mat = (sv[:keep, None] * vh_m[:keep, :])

            new_dr = keep + 2
            w_l_new = np.zeros((dl, d_l, d_l, new_dr), dtype=np.complex128)
            w_l_new[:, :, :, 0] = w_l[:, :, :, 0]
            if keep > 0:
                w_l_new[l_start:dl, :, :, 1 : keep + 1] = u_k.reshape(dl - l_start, d_l, d_l, keep)
            w_l_new[:, :, :, new_dr - 1] = w_l[:, :, :, dr - 1]

            b_blk = w_r[1 : dr - 1, :, :, :r_end].reshape(m, d_r * d_r * r_end)
            b_new = (r_mat @ b_blk).reshape(keep, d_r, d_r, r_end) if keep > 0 else None

            w_r_new = np.zeros((new_dr, d_r, d_r, dr_next), dtype=np.complex128)
            w_r_new[0, :, :, :] = w_r[0, :, :, :]
            if keep > 0 and b_new is not None:
                w_r_new[1 : keep + 1, :, :, :r_end] = b_new
            w_r_new[new_dr - 1, :, :, :] = w_r[dr - 1, :, :, :]

            ws[k] = w_l_new
            ws[k + 1] = w_r_new

        # 2. Right-to-left SVD rank truncation of internal channels `1 .. dl - 2`
        for k in range(n - 1, 0, -1):
            w_l = ws[k - 1]
            w_r = ws[k]
            dl_prev, d_l, _, dr = w_l.shape
            dl, d_r, _, dr_next = w_r.shape
            m = dl - 2
            if m <= 0:
                continue
            l_start = 0 if (k - 1 == 0) else 1
            r_end = 1 if (k == n - 1) else (dr_next - 1)

            b_blk = w_r[1 : dl - 1, :, :, :r_end].reshape(m, d_r * d_r * r_end)
            b_norm = float(np.linalg.norm(b_blk))
            if b_norm <= 1.0e-30:
                keep = 0
                l_mat = np.zeros((m, 0), dtype=np.complex128)
                vh_k = np.zeros((0, b_blk.shape[1]), dtype=np.complex128)
            else:
                u_m, sv, vh_m = safe_svd(b_blk)
                thresh = float(tol) * float(sv[0])
                keep = int(np.sum(sv > thresh))
                l_mat = u_m[:, :keep] * sv[None, :keep]
                vh_k = vh_m[:keep, :]

            new_dl = keep + 2
            w_r_new = np.zeros((new_dl, d_r, d_r, dr_next), dtype=np.complex128)
            w_r_new[0, :, :, :] = w_r[0, :, :, :]
            if keep > 0:
                w_r_new[1 : keep + 1, :, :, :r_end] = vh_k.reshape(keep, d_r, d_r, r_end)
            w_r_new[new_dl - 1, :, :, :] = w_r[dl - 1, :, :, :]

            a_blk = w_l[l_start:dl_prev, :, :, 1 : dr - 1].reshape((dl_prev - l_start) * d_l * d_l, m)
            a_new = (a_blk @ l_mat).reshape(dl_prev - l_start, d_l, d_l, keep) if keep > 0 else None

            w_l_new = np.zeros((dl_prev, d_l, d_l, new_dl), dtype=np.complex128)
            w_l_new[:, :, :, 0] = w_l[:, :, :, 0]
            if keep > 0 and a_new is not None:
                w_l_new[l_start:dl_prev, :, :, 1 : keep + 1] = a_new
            w_l_new[:, :, :, new_dl - 1] = w_l[:, :, :, dr - 1]

            ws[k - 1] = w_l_new
            ws[k] = w_r_new

        return LocalOperatorMPO(spaces=self.spaces, tensors=ws)

    def expectation(self, mps_tensors: Sequence[np.ndarray]) -> float:
        """Exact O(L * chi^3 * D_H * d) expectation value `<psi | H | psi>`."""
        # env shape: (bra_chi, mpo_D, ket_chi)
        env = np.ones((1, 1, 1), dtype=np.complex128)
        for a, w in zip(mps_tensors, self.tensors):
            # env(a_l, w_l, k_l), a*(a_l, s, a_r) -> t1(w_l, k_l, s, a_r)
            t1 = np.tensordot(env, a.conj(), axes=([0], [0]))
            # t1(w_l, k_l, s, a_r), w(w_l, s, s', w_r) -> t2(k_l, a_r, s', w_r)
            t2 = np.tensordot(t1, w, axes=([0, 2], [0, 1]))
            # t2(k_l, a_r, s', w_r), a(k_l, s', k_r) -> env(a_r, w_r, k_r)
            env = np.tensordot(t2, a, axes=([0, 2], [0, 1]))
        return float(np.real(env[0, 0, 0]))

    def expectation_squared(self, mps_tensors: Sequence[np.ndarray]) -> float:
        """
        Exact O(L * chi^3 * D_H^2 * d) contraction of `<psi | H^2 | psi>` with zero truncation
        or statistical sampling error, certifying energy variance `sigma_H^2 = <H^2> - <H>^2`.
        """
        # env shape: (bra_chi, w1_D, w2_D, ket_chi)
        env = np.ones((1, 1, 1, 1), dtype=np.complex128)
        for a, w in zip(mps_tensors, self.tensors):
            # env(a_l, u_l, v_l, k_l), a*(a_l, s, a_r) -> t1(u_l, v_l, k_l, s, a_r)
            t1 = np.tensordot(env, a.conj(), axes=([0], [0]))
            # t1(u_l, v_l, k_l, s, a_r), w1(u_l, s, s_m, u_r) -> t2(v_l, k_l, a_r, s_m, u_r)
            t2 = np.tensordot(t1, w, axes=([0, 3], [0, 1]))
            # t2(v_l, k_l, a_r, s_m, u_r), w2(v_l, s_m, s', v_r) -> t3(k_l, a_r, u_r, s', v_r)
            t3 = np.tensordot(t2, w, axes=([0, 3], [0, 1]))
            # t3(k_l, a_r, u_r, s', v_r), a(k_l, s', k_r) -> env(a_r, u_r, v_r, k_r)
            env = np.tensordot(t3, a, axes=([0, 3], [0, 1]))
        return float(np.real(env[0, 0, 0, 0]))

    def to_dense_matrix(self) -> np.ndarray:
        """Reconstructs the explicit `(prod_i d_i) x (prod_i d_i)` matrix (for small-L exact unit tests)."""
        tot_d = 1
        for sp in self.spaces:
            tot_d *= sp.dim
        if tot_d > 4096:
            raise ValueError(f"to_dense_matrix is intended for small-L tests (dim={tot_d} > 4096)")
        cur = self.tensors[0]  # (1, d0, d0, D1)
        acc = cur[0]  # (d0, d0, D1)
        d_acc = self.spaces[0].dim
        for k in range(1, len(self.tensors)):
            wk = self.tensors[k]  # (Dk, dk, dk, D_{k+1})
            dk = self.spaces[k].dim
            # acc(r_prev, c_prev, Dk), wk(Dk, rk, ck, D_next) -> (r_prev, c_prev, rk, ck, D_next)
            nxt = np.tensordot(acc, wk, axes=([2], [0]))
            acc = nxt.transpose(0, 2, 1, 3, 4).reshape(d_acc * dk, d_acc * dk, wk.shape[3])
            d_acc *= dk
        return acc[:, :, 0]


def canonicalize_mps_right(tensors: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Right-canonicalizes and normalizes an arbitrary-`d` MPS `[M_0, ..., M_{L-1}]`."""
    out = [np.asarray(t, dtype=np.complex128).copy() for t in tensors]
    for k in range(len(out) - 1, 0, -1):
        cl, d_k, cr = out[k].shape
        mat = out[k].reshape(cl, d_k * cr)
        # RQ via QR on conjugate transpose
        q_h, r_h = np.linalg.qr(mat.conj().T, mode="reduced")
        q = q_h.conj().T
        r = r_h.conj().T
        new_bond = q.shape[0]
        out[k] = q.reshape(new_bond, d_k, cr)
        cl_prev, d_prev, _ = out[k - 1].shape
        out[k - 1] = (out[k - 1].reshape(cl_prev * d_prev, cl) @ r).reshape(cl_prev, d_prev, new_bond)
    nrm = float(np.linalg.norm(out[0]))
    if nrm > 0.0:
        out[0] = out[0] / nrm
    return out


def mps_schmidt_spectrum_at_cut(tensors: Sequence[np.ndarray], cut: int | None = None) -> np.ndarray:
    """
    Computes the exact normalized Schmidt entanglement eigenvalues `p_0 >= p_1 >= ...`
    (`sum p_alpha = 1`) across bond `(cut - 1, cut)` of an arbitrary-`d` MPS.
    """
    n = len(tensors)
    c_idx = (n // 2) if cut is None else int(cut)
    c_idx = max(1, min(n - 1, c_idx))
    rc = canonicalize_mps_right(tensors)
    # Sweep left-canonical QR from 0 up to c_idx - 1
    cur = rc[0]
    for k in range(c_idx - 1):
        cl, d_k, cr = cur.shape
        q, r = np.linalg.qr(cur.reshape(cl * d_k, cr), mode="reduced")
        _, d_nxt, cr_nxt = rc[k + 1].shape
        cur = (r @ rc[k + 1].reshape(cr, d_nxt * cr_nxt)).reshape(r.shape[0], d_nxt, cr_nxt)
    cl, d_c, cr = cur.shape
    _, sv, _ = safe_svd(cur.reshape(cl * d_c, cr))
    p = np.real(sv * sv).astype(np.float64)
    s_tot = float(np.sum(p))
    if s_tot > 0.0:
        p /= s_tot
    return np.sort(p)[::-1]


def mps_inner_product(bra_tensors: Sequence[np.ndarray], ket_tensors: Sequence[np.ndarray]) -> complex:
    """Exact `<bra | ket>` overlap between two arbitrary-`d` MPS states on the same lattice."""
    env = np.ones((1, 1), dtype=np.complex128)
    for b, k in zip(bra_tensors, ket_tensors):
        t1 = np.tensordot(env, b.conj(), axes=([0], [0]))  # (k_l, s, b_r)
        env = np.tensordot(t1, k, axes=([0, 1], [0, 1]))   # (b_r, k_r)
    return complex(env[0, 0])


def mpo_matrix_element(
    mpo: LocalOperatorMPO,
    bra_tensors: Sequence[np.ndarray],
    ket_tensors: Sequence[np.ndarray],
) -> complex:
    """Exact `<bra | H | ket>` matrix element between two arbitrary-`d` MPS states."""
    env = np.ones((1, 1, 1), dtype=np.complex128)
    for b, w, k in zip(bra_tensors, mpo.tensors, ket_tensors):
        t1 = np.tensordot(env, b.conj(), axes=([0], [0]))          # (w_l, k_l, s, b_r)
        t2 = np.tensordot(t1, w, axes=([0, 2], [0, 1]))            # (k_l, b_r, s', w_r)
        env = np.tensordot(t2, k, axes=([0, 2], [0, 1]))           # (b_r, w_r, k_r)
    return complex(env[0, 0, 0])


def mps_expectation_product_ops(
    tensors: Sequence[np.ndarray],
    site_ops: Mapping[int, np.ndarray],
) -> float:
    """Evaluates `<psi | prod_k O_k | psi>` for sparse local operators `site_ops` in O(L * chi^3 * d)."""
    env = np.ones((1, 1), dtype=np.complex128)
    for idx, a in enumerate(tensors):
        t1 = np.tensordot(env, a.conj(), axes=([0], [0]))  # (k_l, s, a_r)
        if idx in site_ops:
            op = np.asarray(site_ops[idx], dtype=np.complex128)
            # t1(k_l, s, a_r), op(s, s') -> t_op(k_l, a_r, s')
            t_op = np.tensordot(t1, op, axes=([1], [0]))
            env = np.tensordot(t_op, a, axes=([0, 2], [0, 1]))
        else:
            env = np.tensordot(t1, a, axes=([0, 1], [0, 1]))
    return float(np.real(env[0, 0]))


def aklt_exact_mps_tensors(
    n_sites: int,
    *,
    bc: str = "open",
    edge_sz_sector: int = 1,
) -> List[np.ndarray]:
    """
    Constructs the exact analytical Valence-Bond-Solid (VBS) AKLT Matrix Product State (`beta_bq = 1/3`):
      A^{(+1)} = +sqrt(2/3) sigma^+,  A^{(0)} = -sqrt(1/3) sigma^z,  A^{(-1)} = -sqrt(2/3) sigma^-

    - For `bc == "open"` (`OBC`):
      * `edge_sz_sector == +1` (`<0| A...A |1>`, `chi = 2`): unique `S_tot^z = +1` ground state with
        both emergent Spin-1/2 edges polarized `+1/2` (`E_0 = -2/3 * J * (L - 1)` and exact `{1/2, 1/2}`
        Schmidt entanglement spectrum at every even `L`).
      * `edge_sz_sector == -1` (`<1| A...A |0>`, `chi = 2`): unique `S_tot^z = -1` ground state.
      * `edge_sz_sector == 0` (`Tr(I_2 * A...A)` embedded as open `chi = 4` MPS `A^{(m)} (x) I_2`):
        exact `S_tot = 0` global SU(2)-singlet open-chain AKLT ground state (`E_0 = -2/3 * J * (L - 1)`).
    - For `bc == "periodic"` (`PBC`):
      * `Tr(A^{(m_0)} ... A^{(m_{L-1})})` embedded as an open-boundary `chi = 4` MPS (`A^{(m)} (x) I_2`
        closed with Maximally Entangled Bell pairs at both ends), realizing the unique `S_tot = 0`
        periodic-ring AKLT ground state (`E_0 = -2/3 * J * L` for all `L >= 3`; two sites share one bond).
    """
    if n_sites < 2:
        raise ValueError("AKLT chain requires n_sites >= 2")
    a_bulk = np.zeros((2, 3, 2), dtype=np.complex128)
    # m = +1 (index 0): +sqrt(2/3) [[0, 1], [0, 0]]
    a_bulk[0, 0, 1] = math.sqrt(2.0 / 3.0)
    # m = 0  (index 1): -sqrt(1/3) [[1, 0], [0, -1]]
    a_bulk[0, 1, 0] = -math.sqrt(1.0 / 3.0)
    a_bulk[1, 1, 1] = +math.sqrt(1.0 / 3.0)
    # m = -1 (index 2): -sqrt(2/3) [[0, 0], [1, 0]]
    a_bulk[1, 2, 0] = -math.sqrt(2.0 / 3.0)

    is_pbc = bc.strip().lower() in ("periodic", "torus", "pbc", "ring")
    if not is_pbc and edge_sz_sector in (+1, -1):
        u_l = np.array([1.0, 0.0], dtype=np.complex128) if edge_sz_sector == +1 else np.array([0.0, 1.0], dtype=np.complex128)
        v_r = np.array([0.0, 1.0], dtype=np.complex128) if edge_sz_sector == +1 else np.array([1.0, 0.0], dtype=np.complex128)
        tensors: List[np.ndarray] = []
        t0 = np.einsum("a,asb->sb", u_l, a_bulk)[None, :, :]
        tensors.append(t0)
        for _ in range(1, n_sites - 1):
            tensors.append(a_bulk.copy())
        if n_sites == 2:
            t_last = np.einsum("asb,b->as", tensors[0][0][None, :, :], v_r)[:, :, None]
            # Wait: for n_sites == 2, fold v_r into site 1
            tensors = [t0, np.einsum("asb,b->as", a_bulk, v_r)[:, :, None]]
        else:
            tensors.append(np.einsum("asb,b->as", a_bulk, v_r)[:, :, None])
        return canonicalize_mps_right(tensors)

    # Trace state Tr(A^{(m_0)} ... A^{(m_{L-1})}) represented as exact chi = 4 open MPS:
    # A_4^{(m)} = A_bulk^{(m)} (x) I_2, contracted with |Bell> = (|00> + |11>) at both ends.
    a4 = np.zeros((4, 3, 4), dtype=np.complex128)
    for s in range(3):
        a4[:, s, :] = np.kron(a_bulk[:, s, :], np.eye(2, dtype=np.complex128))
    bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128)
    tensors4: List[np.ndarray] = [np.einsum("a,asb->sb", bell, a4)[None, :, :]]
    for _ in range(1, n_sites - 1):
        tensors4.append(a4.copy())
    tensors4.append(np.einsum("asb,b->as", a4, bell)[:, :, None])
    return canonicalize_mps_right(tensors4)


def _lanczos_two_site_mpo_ground(
    l_env: np.ndarray,
    w_i: np.ndarray,
    w_ip1: np.ndarray,
    r_env: np.ndarray,
    theta_init: np.ndarray,
    max_iter: int = 28,
    tol: float = 1e-10,
    ortho_phi: np.ndarray | None = None,
    ortho_weight: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """Matrix-free Lanczos ground-state solver for 2-site MPO DMRG on arbitrary `(d_i, d_{i+1})`."""
    shape_4 = theta_init.shape
    dim_th = int(theta_init.size)
    phi_flat = (
        ortho_phi.reshape(dim_th).astype(np.complex128, copy=False)
        if (ortho_phi is not None and ortho_weight > 0.0)
        else None
    )

    def apply_h_eff(vec_flat: np.ndarray) -> np.ndarray:
        th = vec_flat.reshape(shape_4)  # (a_l, s1, s2, a_r)
        # l_env(b_l, u_l, a_l), th(a_l, s1, s2, a_r) -> t1(b_l, u_l, s1, s2, a_r)
        t1 = np.tensordot(l_env, th, axes=([2], [0]))
        # t1(b_l, u_l, s1, s2, a_r), w_i(u_l, s1_out, s1, u_m) -> t2(b_l, s2, a_r, s1_out, u_m)
        t2 = np.tensordot(t1, w_i, axes=([1, 2], [0, 2]))
        # t2(b_l, s2, a_r, s1_out, u_m), w_ip1(u_m, s2_out, s2, u_r) -> t3(b_l, a_r, s1_out, s2_out, u_r)
        t3 = np.tensordot(t2, w_ip1, axes=([4, 1], [0, 2]))
        # t3(b_l, a_r, s1_out, s2_out, u_r), r_env(b_r, u_r, a_r) -> out(b_l, s1_out, s2_out, b_r)
        t4 = np.tensordot(t3, r_env, axes=([4, 1], [1, 2]))
        out = t4.transpose(0, 1, 2, 3).reshape(dim_th)
        if phi_flat is not None:
            out = out + (ortho_weight * np.vdot(phi_flat, vec_flat)) * phi_flat
        return out

    v0 = theta_init.reshape(dim_th).astype(np.complex128, copy=True)
    n0 = float(np.linalg.norm(v0))
    if n0 < 1e-14:
        v0 = np.ones(dim_th, dtype=np.complex128) / math.sqrt(float(dim_th))
    else:
        v0 /= n0

    n_steps = min(max_iter, dim_th)
    basis: List[np.ndarray] = [v0]
    alphas: List[float] = []
    betas: List[float] = []

    w = apply_h_eff(v0)
    a0 = float(np.real(np.vdot(v0, w)))
    alphas.append(a0)
    w = w - a0 * v0

    for _ in range(1, n_steps):
        b_val = float(np.linalg.norm(w))
        if b_val < tol:
            break
        v_next = w / b_val
        # Full reorthogonalization against small Krylov basis (<= 28 vectors)
        for prev in basis:
            v_next = v_next - np.vdot(prev, v_next) * prev
        n_v = float(np.linalg.norm(v_next))
        if n_v < 1e-13:
            break
        v_next /= n_v
        betas.append(b_val)
        basis.append(v_next)
        w = apply_h_eff(v_next) - b_val * basis[-2]
        ak = float(np.real(np.vdot(v_next, w)))
        alphas.append(ak)
        w = w - ak * v_next

    m_k = len(alphas)
    tri = np.diag(np.asarray(alphas, dtype=np.float64))
    for k_i, bk in enumerate(betas):
        tri[k_i, k_i + 1] = bk
        tri[k_i + 1, k_i] = bk
    evals, evecs = np.linalg.eigh(tri)
    e_min = float(evals[0])
    coeffs = evecs[:, 0]
    best = np.zeros(dim_th, dtype=np.complex128)
    for c_k, vk in zip(coeffs, basis[:m_k]):
        best += float(c_k) * vk
    nb = float(np.linalg.norm(best))
    if nb > 0.0:
        best /= nb
    return e_min, best.reshape(shape_4)


def run_local_dmrg_mps(
    mpo_opt: LocalOperatorMPO,
    *,
    mpo_phys: LocalOperatorMPO | None = None,
    chi_max: int = 32,
    n_sweeps: int = 10,
    seed_tensors_list: Sequence[Sequence[np.ndarray]] | None = None,
    n_random_trials: int = 1,
    lanczos_iter: int = 28,
    svd_cutoff: float = 1e-12,
    tol: float = 1e-10,
    compute_variance: bool = True,
    seed: int = 42,
    ortho_mps: Sequence[np.ndarray] | None = None,
    ortho_weight: float = 0.0,
) -> Dict[str, Any]:
    """
    General arbitrary-`d` (`d_i >= 2`) 2-site DMRG / MPS ground-state optimizer over `LocalOperatorMPO`.
    Optimizes `mpo_opt` (which may include an exact sector-targeting penalty vanishing on the target
    `U(1)` sector) and evaluates the physical energy `E`, variance `sigma_H^2 = <H_phys^2> - E^2`,
    and Schmidt entanglement spectrum on `mpo_phys` (`mpo_opt` if `mpo_phys` is `None`).
    """
    t0 = time.perf_counter()
    phys = mpo_opt if mpo_phys is None else mpo_phys
    spaces = mpo_opt.spaces
    n = len(spaces)
    chi_cap = max(2, int(chi_max))
    rng = np.random.default_rng(int(seed))

    candidates: List[List[np.ndarray]] = []
    if seed_tensors_list is not None:
        for st in seed_tensors_list:
            candidates.append(canonicalize_mps_right(st))

    chi_init = min(chi_cap, 8)
    for _ in range(max(1 if not candidates else 0, int(n_random_trials))):
        rand_mps: List[np.ndarray] = []
        for k in range(n):
            cl = 1 if k == 0 else chi_init
            cr = 1 if k == n - 1 else chi_init
            dk = spaces[k].dim
            re = rng.standard_normal((cl, dk, cr))
            im = rng.standard_normal((cl, dk, cr)) * 0.15
            rand_mps.append((re + 1.0j * im).astype(np.complex128))
        candidates.append(canonicalize_mps_right(rand_mps))

    best_energy = float("inf")
    best_mps: List[np.ndarray] | None = None
    best_sweeps: List[float] = []
    best_entropies: List[float] = []

    def push_left(l_env: np.ndarray, a_k: np.ndarray, w_k: np.ndarray) -> np.ndarray:
        # l_env(b_l, u_l, k_l), a_k*(b_l, s_out, b_r) -> t1(u_l, k_l, s_out, b_r)
        t1 = np.tensordot(l_env, a_k.conj(), axes=([0], [0]))
        # t1(u_l, k_l, s_out, b_r), w_k(u_l, s_out, s_in, u_r) -> t2(k_l, b_r, s_in, u_r)
        t2 = np.tensordot(t1, w_k, axes=([0, 2], [0, 1]))
        # t2(k_l, b_r, s_in, u_r), a_k(k_l, s_in, k_r) -> (b_r, u_r, k_r)
        return np.tensordot(t2, a_k, axes=([0, 2], [0, 1]))

    def push_right(r_env: np.ndarray, b_k: np.ndarray, w_k: np.ndarray) -> np.ndarray:
        # r_env(b_r, u_r, k_r), b_k*(b_l, s_out, b_r) -> t1(u_r, k_r, b_l, s_out)
        t1 = np.tensordot(r_env, b_k.conj(), axes=([0], [2]))
        # t1(u_r, k_r, b_l, s_out), w_k(u_l, s_out, s_in, u_r) -> t2(k_r, b_l, u_l, s_in)
        t2 = np.tensordot(t1, w_k, axes=([0, 3], [3, 1]))
        # t2(k_r, b_l, u_l, s_in), b_k(k_l, s_in, k_r) -> (b_l, u_l, k_l)
        return np.tensordot(t2, b_k, axes=([0, 3], [2, 1]))

    w_list = mpo_opt.tensors
    use_ortho = ortho_mps is not None and float(ortho_weight) > 0.0
    ow = float(ortho_weight) if use_ortho else 0.0
    ref_mps = [np.asarray(t, dtype=np.complex128) for t in ortho_mps] if use_ortho else None
    ref_two: List[np.ndarray] = []
    if ref_mps is not None:
        for i in range(n - 1):
            ref_two.append(np.tensordot(ref_mps[i], ref_mps[i + 1], axes=([2], [0])))

    def push_ov_left(ov_l: np.ndarray, b_k: np.ndarray, a_k: np.ndarray) -> np.ndarray:
        t1 = np.tensordot(ov_l, b_k.conj(), axes=([0], [0]))  # (a_l, s, b_r)
        return np.tensordot(t1, a_k, axes=([0, 1], [0, 1]))   # (b_r, a_r)

    def push_ov_right(ov_r: np.ndarray, b_k: np.ndarray, a_k: np.ndarray) -> np.ndarray:
        t1 = np.tensordot(b_k.conj(), ov_r, axes=([2], [0]))  # (b_l, s, a_r)
        return np.tensordot(t1, a_k, axes=([1, 2], [1, 2]))   # (b_l, a_l)

    for tr_idx, init_mps in enumerate(candidates):
        mps = [t.copy() for t in init_mps]
        r_envs: List[np.ndarray] = [np.zeros((1, 1, 1), dtype=np.complex128) for _ in range(n + 1)]
        r_envs[n] = np.ones((1, 1, 1), dtype=np.complex128)
        for k in range(n - 1, 0, -1):
            r_envs[k] = push_right(r_envs[k + 1], mps[k], w_list[k])
        l_envs: List[np.ndarray] = [np.zeros((1, 1, 1), dtype=np.complex128) for _ in range(n + 1)]
        l_envs[0] = np.ones((1, 1, 1), dtype=np.complex128)

        ov_l_envs: List[np.ndarray] = [np.ones((1, 1), dtype=np.complex128) for _ in range(n + 1)]
        ov_r_envs: List[np.ndarray] = [np.ones((1, 1), dtype=np.complex128) for _ in range(n + 1)]
        if ref_mps is not None:
            for k in range(n - 1, 0, -1):
                ov_r_envs[k] = push_ov_right(ov_r_envs[k + 1], ref_mps[k], mps[k])

        sweep_energies: List[float] = []
        phys_sweep_ep: List[float] = []
        bond_entropies = [0.0 for _ in range(n - 1)]
        prev_e = float("inf")
        tot_sw = max(1, int(n_sweeps))

        for sw in range(tot_sw):
            stm_check_stopped()
            # Left-to-right half-sweep
            e_last = prev_e
            for i in range(n - 1):
                if (i & 3) == 0:
                    stm_check_stopped()
                theta0 = np.tensordot(mps[i], mps[i + 1], axes=([2], [0]))  # (cl, di, dip1, cr)
                cl, di, dip1, cr = theta0.shape
                phi_i: np.ndarray | None = None
                if ref_mps is not None:
                    p1 = np.tensordot(ov_l_envs[i].conj(), ref_two[i], axes=([0], [0]))
                    phi_i = np.tensordot(p1, ov_r_envs[i + 2].conj(), axes=([3], [0]))
                e_last, theta = _lanczos_two_site_mpo_ground(
                    l_envs[i],
                    w_list[i],
                    w_list[i + 1],
                    r_envs[i + 2],
                    theta0,
                    max_iter=lanczos_iter,
                    ortho_phi=phi_i,
                    ortho_weight=ow,
                )
                u, sv, vh = safe_svd(theta.reshape(cl * di, dip1 * cr))
                keep = min(chi_cap, len(sv))
                while keep > 1 and float(sv[keep - 1]) < svd_cutoff:
                    keep -= 1
                u_k = u[:, :keep]
                sv_k = sv[:keep]
                nrm_s = float(np.linalg.norm(sv_k))
                if nrm_s > 0.0:
                    sv_k = sv_k / nrm_s
                vh_k = vh[:keep, :]
                p_b = np.real(sv_k * sv_k)
                bond_entropies[i] = float(-np.sum(p_b[p_b > 1e-16] * np.log(p_b[p_b > 1e-16])))
                mps[i] = u_k.reshape(cl, di, keep)
                mps[i + 1] = (sv_k[:, None] * vh_k).reshape(keep, dip1, cr)
                l_envs[i + 1] = push_left(l_envs[i], mps[i], w_list[i])
                if ref_mps is not None:
                    ov_l_envs[i + 1] = push_ov_left(ov_l_envs[i], ref_mps[i], mps[i])

            # Right-to-left half-sweep
            for i in range(n - 2, -1, -1):
                if (i & 3) == 0:
                    stm_check_stopped()
                theta0 = np.tensordot(mps[i], mps[i + 1], axes=([2], [0]))
                cl, di, dip1, cr = theta0.shape
                phi_i = None
                if ref_mps is not None:
                    p1 = np.tensordot(ov_l_envs[i].conj(), ref_two[i], axes=([0], [0]))
                    phi_i = np.tensordot(p1, ov_r_envs[i + 2].conj(), axes=([3], [0]))
                e_last, theta = _lanczos_two_site_mpo_ground(
                    l_envs[i],
                    w_list[i],
                    w_list[i + 1],
                    r_envs[i + 2],
                    theta0,
                    max_iter=lanczos_iter,
                    ortho_phi=phi_i,
                    ortho_weight=ow,
                )
                u, sv, vh = safe_svd(theta.reshape(cl * di, dip1 * cr))
                keep = min(chi_cap, len(sv))
                while keep > 1 and float(sv[keep - 1]) < svd_cutoff:
                    keep -= 1
                u_k = u[:, :keep]
                sv_k = sv[:keep]
                nrm_s = float(np.linalg.norm(sv_k))
                if nrm_s > 0.0:
                    sv_k = sv_k / nrm_s
                vh_k = vh[:keep, :]
                p_b = np.real(sv_k * sv_k)
                bond_entropies[i] = float(-np.sum(p_b[p_b > 1e-16] * np.log(p_b[p_b > 1e-16])))
                mps[i] = (u_k * sv_k[None, :]).reshape(cl, di, keep)
                mps[i + 1] = vh_k.reshape(keep, dip1, cr)
                r_envs[i + 1] = push_right(r_envs[i + 2], mps[i + 1], w_list[i + 1])
                if ref_mps is not None:
                    ov_r_envs[i + 1] = push_ov_right(ov_r_envs[i + 2], ref_mps[i + 1], mps[i + 1])

            sweep_energies.append(float(e_last))
            if current_bound_run() is not None:
                e_phys_sw = float(phys.expectation(mps)) if mpo_phys is not None else float(e_last)
                ep_sw = e_phys_sw / max(1, n)
                phys_sweep_ep.append(ep_sw)
                stm_publish_variational_sweep(
                    sweep=sw + 1,
                    n_sweeps=tot_sw,
                    energy=e_phys_sw,
                    energy_per_spin=ep_sw,
                    sweep_energies=phys_sweep_ep,
                    bond_entropies=bond_entropies,
                    max_bond_dim_used=max(int(t.shape[2]) for t in mps[:-1]),
                    disentangle_moves=0,
                    trial=tr_idx,
                    n_trials=len(candidates),
                )
            if sw >= 1 and abs(e_last - prev_e) < tol:
                break
            prev_e = e_last

        mps = canonicalize_mps_right(mps)
        e_opt_final = float(mpo_opt.expectation(mps))
        if ref_mps is not None:
            e_opt_final += ow * (abs(mps_inner_product(ref_mps, mps)) ** 2)
        if e_opt_final < best_energy:
            best_energy = e_opt_final
            best_mps = mps
            best_sweeps = sweep_energies
            best_entropies = bond_entropies

    assert best_mps is not None
    e_phys = phys.expectation(best_mps)
    var_phys = max(0.0, phys.expectation_squared(best_mps) - e_phys * e_phys) if compute_variance else None
    schmidt_half = mps_schmidt_spectrum_at_cut(best_mps, cut=n // 2)
    p_pos = schmidt_half[schmidt_half > 1e-16]
    s_half = float(-np.sum(p_pos * np.log(p_pos)))
    max_b = max(max(int(t.shape[0]), int(t.shape[2])) for t in best_mps)

    return {
        "energy": float(e_phys),
        "energy_opt": float(best_energy),
        "energy_per_site": float(e_phys) / float(n),
        "energy_variance": float(var_phys) if var_phys is not None else None,
        "mps_tensors": best_mps,
        "sweep_energies": best_sweeps,
        "bond_entropies": best_entropies,
        "half_cut_entropy": s_half,
        "entanglement_spectrum": [float(x) for x in schmidt_half[:12]],
        "max_bond_dim_used": max_b,
        "chi_max": chi_cap,
        "elapsed_s": time.perf_counter() - t0,
    }


def _spt_doublet_splitting_from_spectrum(spec: Sequence[float]) -> float:
    """
    Evaluates leading Schmidt-pair degeneracy splitting `|p_0 - p_1|` for Pollmann-Turner-Berg-Oshikawa
    SPT entanglement-spectrum doublet diagnosis (`0` in the uncoupled-edge Haldane/AKLT SPT state vs
    `O(1)` in the trivial Large-D singleton state).
    """
    if len(spec) == 0:
        return 0.0
    if len(spec) == 1:
        return float(spec[0])
    return abs(float(spec[0]) - float(spec[1]))


class Spin1HaldaneChain:
    """
    Spin-1 (`d = 3`, qutrit) Bilinear-Biquadratic Chain with Single-Ion Anisotropy and Magnetic Fields:
      H = sum_{<ij>} J [ S_i . S_j + beta_bq (S_i . S_j)^2 ]
          + D sum_{i=0}^{L-1} (S_i^z)^2 - hz sum_{i=0}^{L-1} S_i^z - hx sum_{i=0}^{L-1} S_i^x - hy sum_{i=0}^{L-1} S_i^y

    Special Physical Regimes:
      - `beta_bq = 0.0, D = 0.0`: Spin-1 antiferromagnetic Heisenberg Haldane chain
        (`Delta_Haldane / J ~ 0.41048`, `O_str^z ~ 0.3743`, fractionalized Spin-1/2 open edge states).
      - `beta_bq = 1/3, D = 0.0`: Integrable Affleck-Kennedy-Lieb-Tasaki (AKLT) Valence-Bond-Solid point
        (exact `chi = 2` MPS ground state, `E_0 / (J * N_bonds) = -2/3`, `O_str^z = 4/9 = 0.444444...`,
        exact 4-fold open-chain ground-state degeneracy `Delta_edge = 0`, exact `{1/2, 1/2}` Schmidt spectrum).
      - `D / J > 0.97` (`beta_bq = 0`): Trivial Large-D phase (`|0, 0, ..., 0>` crossover, `O_str^z -> 0`,
        gapped non-degenerate `p_0 ~ 1` singleton entanglement spectrum, no Spin-1/2 edge modes).
      - `D / J < -0.31` (`beta_bq = 0`): Spontaneous Z_2 Ising Neel AFM phase (`|<S_i^z S_j^z>| -> O(1)`).
    """

    def __init__(
        self,
        n_sites: int = 8,
        *,
        bc: str = "open",
        J: float = 1.0,
        beta_bq: float = 0.0,
        D: float = 0.0,
        hz: float = 0.0,
        hx: float = 0.0,
        hy: float = 0.0,
        sz_target: int | None = 0,
        vacancy_sites: Sequence[int] = (),
        g: float | None = 2.0,
    ) -> None:
        self.g = None if g is None else float(g)  # of the total moment along z alone: `hz`, `hx`, `hy` are energies
        if n_sites < 2:
            raise ValueError(f"Spin1HaldaneChain requires n_sites >= 2, got {n_sites}")
        self.n_sites = int(n_sites)
        self.periodic = bc.strip().lower() in ("periodic", "torus", "pbc", "ring") and self.n_sites > 2  # two sites share one bond
        self.bc = "periodic" if self.periodic else "open"
        self.J = float(J)
        self.beta_bq = float(beta_bq)
        self.D = float(D)
        self.hz = float(hz)
        self.hx = float(hx)
        self.hy = float(hy)
        self.sz_target = None if sz_target is None else int(sz_target)
        self.vacancy_sites = tuple(sorted({int(v) for v in vacancy_sites}))
        for v in self.vacancy_sites:
            if v < 0 or v >= self.n_sites:
                raise ValueError(f"vacancy site {v} out of range [0, {self.n_sites})")
        n_active = self.n_sites - len(self.vacancy_sites)
        if self.sz_target is not None and abs(self.sz_target) > max(0, n_active):
            raise ValueError(f"|sz_target| = {abs(self.sz_target)} exceeds max active S_tot^z = {n_active}")

        self.local_space = LocalHilbertSpace.spin_1()
        self.spaces = tuple(self.local_space for _ in range(self.n_sites))

    def total_moment_muB(self, local_sz: Sequence[float]) -> float | None:
        """Total magnetic moment along z in `mu_B`: `g sum_i <S_i^z>`, or None if no such `g` exists (`g=None`)."""
        return None if self.g is None else self.g * float(sum(float(x) for x in local_sz))

    @property
    def local_dim(self) -> int:
        return 3

    @property
    def u1_sz_conserved(self) -> bool:
        return self.sz_target is not None and abs(self.hx) < 1e-14 and abs(self.hy) < 1e-14

    @property
    def is_aklt_coupling(self) -> bool:
        return (
            self.J > 0.0
            and abs(self.beta_bq - (1.0 / 3.0)) < 1e-11
            and abs(self.D) < 1e-12
            and abs(self.hz) < 1e-12
            and abs(self.hx) < 1e-12
            and abs(self.hy) < 1e-12
        )

    @property
    def is_aklt_point(self) -> bool:
        return self.is_aklt_coupling and len(self.vacancy_sites) == 0

    @property
    def has_open_ends(self) -> bool:
        return (not self.periodic) or (len(self.vacancy_sites) > 0)

    def _vacancy_onsite_3x3(self) -> np.ndarray:
        """Pins a non-magnetic S=0 vacancy site to dummy |m=0> with zero ground-state energy shift."""
        pen = 1000.0 * max(1.0, abs(self.J), abs(self.D), abs(self.hz), abs(self.hx), abs(self.hy))
        return pen * self.local_space.op("Sz2")

    def bonds(self) -> List[Tuple[int, int]]:
        vac_set = set(self.vacancy_sites)
        b = [(i, i + 1) for i in range(self.n_sites - 1) if i not in vac_set and (i + 1) not in vac_set]
        if self.periodic and 0 not in vac_set and (self.n_sites - 1) not in vac_set:
            b.append((0, self.n_sites - 1))
        return b

    def bond_operator_9x9(self) -> np.ndarray:
        """Constructs the `9 x 9` Spin-1 bilinear-biquadratic bond operator `J [S_i.S_j + beta_bq (S_i.S_j)^2]`."""
        sx = self.local_space.op("Sx")
        sy = self.local_space.op("Sy")
        sz = self.local_space.op("Sz")
        ss = np.kron(sx, sx) + np.kron(sy, sy) + np.kron(sz, sz)
        h2 = self.J * (ss + self.beta_bq * (ss @ ss))
        return 0.5 * (h2 + h2.conj().T)

    def onsite_operator_3x3(self) -> np.ndarray:
        """Constructs the `3 x 3` single-site operator `D (S^z)^2 - hz S^z - hx S^x - hy S^y`."""
        sz = self.local_space.op("Sz")
        sz2 = self.local_space.op("Sz2")
        sx = self.local_space.op("Sx")
        sy = self.local_space.op("Sy")
        h1 = self.D * sz2 - self.hz * sz - self.hx * sx - self.hy * sy
        return 0.5 * (h1 + h1.conj().T)

    def build_mpo(
        self, *, u1_penalty_weight: float = 0.0, sz_sector: int | None = None, links: Sequence[Tuple[int, int, float]] | None = None
    ) -> LocalOperatorMPO:
        """
        The Hamiltonian, with a penalty for other sectors than `sz_sector`. With `links`, the chain of the remaining sites alone, with an additional
        exchange `x S_i.S_j` for each entry `(i, j, x)`.
        """
        h1_mat = self.onsite_operator_3x3()
        vac_set = set(self.vacancy_sites)
        vac_mat = self._vacancy_onsite_3x3()
        at = {i: k for k, i in enumerate(i for i in range(self.n_sites) if links is None or i not in vac_set)}
        onsite: Dict[int, np.ndarray] = {}
        for i, k in at.items():
            if i in vac_set:
                onsite[k] = vac_mat
            elif float(np.linalg.norm(h1_mat)) > 0.0:
                onsite[k] = h1_mat
        h2_mat = self.bond_operator_9x9()
        two_site = [(at[i], at[j], h2_mat) for i, j in sorted(self.bonds())] if float(np.linalg.norm(h2_mat)) > 0.0 else []
        spins = [self.local_space.op(name) for name in ("Sx", "Sy", "Sz")]
        two_site += [(at[i], at[j], x * sum(np.kron(op, op) for op in spins)) for i, j, x in links or ()]
        q_targ = (self.sz_target if sz_sector is None else int(sz_sector)) if (u1_penalty_weight > 0.0 and self.u1_sz_conserved) else None
        return LocalOperatorMPO.build(
            [self.spaces[i] for i in at],
            onsite,
            two_site,
            u1_penalty_weight=u1_penalty_weight if q_targ is not None else 0.0,
            u1_target_charge_int=q_targ,
        )

    @staticmethod
    def trinomial_sector_dim(n_sites: int, sz_val: int) -> int:
        """Exact canonical `S_tot^z = sz_val` sector dimension (coefficient of `x^{sz_val}` in `(x^{-1}+1+x)^L`)."""
        if abs(sz_val) > n_sites:
            return 0
        # Dynamic programming over L sites
        dp = np.zeros(2 * n_sites + 1, dtype=object)  # exact integers: 3^40 is beyond int64
        dp[n_sites] = 1
        for _ in range(n_sites):
            nxt = np.zeros_like(dp)
            nxt[:-2] += dp[1:-1] if False else 0  # explicit below
            for idx in range(2 * n_sites + 1):
                cnt = int(dp[idx])
                if cnt == 0:
                    continue
                if idx - 1 >= 0:
                    nxt[idx - 1] += cnt
                nxt[idx] += cnt
                if idx + 1 <= 2 * n_sites:
                    nxt[idx + 1] += cnt
            dp = nxt
        return int(dp[n_sites + sz_val])

    @property
    def half_dimensions(self) -> Tuple[int, int]:
        """Number of states of the remaining sites in the first and in the second half of the numbering."""
        n_a = self.n_sites // 2
        in_a = sum(1 for i in range(n_a) if i not in self.vacancy_sites)
        return int(3 ** in_a), int(3 ** (self.n_sites - len(self.vacancy_sites) - in_a))

    @property
    def sector_dimension(self) -> int:
        """Number of states of the sites that are left, in the sector `S_tot^z = sz_target` if `S^z` is conserved."""
        n_act = self.n_sites - len(self.vacancy_sites)
        if self.u1_sz_conserved:
            return self.trinomial_sector_dim(n_act, self.sz_target)
        return int(3 ** n_act)

    # ------------------------------------------------------------------
    # Observables on an arbitrary-chi MPS (shared by DMRG & exact AKLT)
    # ------------------------------------------------------------------
    def evaluate_mps_observables(self, mps_tensors: Sequence[np.ndarray]) -> Dict[str, Any]:
        """
        Evaluates Spin-1 Haldane / AKLT physical observables on `mps_tensors` in polynomial `O(L^2 * chi^3)` time:
          - Local `<S_i^z>` profile, total `<S_tot^z>`, `Var(S_tot^z)`, left/right half spin accumulations
          - Spin-spin correlations `<S_i^z S_j^z>` and isotropic `<S_i . S_j>`
          - den Nijs-Rommelse nonlocal string order parameter `O_str^z(i, j)` & bulk reference value
          - Half-chain Schmidt entanglement spectrum & SPT doublet splitting
        """
        n = self.n_sites
        mps = canonicalize_mps_right(mps_tensors)
        sz_op = self.local_space.op("Sz")
        sx_op = self.local_space.op("Sx")
        sy_op = self.local_space.op("Sy")
        str_mid_op = self.local_space.op("exp_ipi_Sz")

        local_sz = [mps_expectation_product_ops(mps, {i: sz_op}) for i in range(n)]

        # Efficient O(L^2 * chi^3) sweep for all pairs (i < j) of:
        #   O_str^z(i, j) = -< S_i^z (prod_{k=i+1}^{j-1} exp(i*pi*S_k^z)) S_j^z >
        #   <S_i^z S_j^z>, <S_i^x S_j^x>, <S_i^y S_j^y>
        # Since right-canonical MPS satisfies sum_s A_s A_s^dag = I on the right of site j!
        # Wait: let's precompute exact left identity environments L_id[i] (since right of j is already I_chi!)
        l_id: List[np.ndarray] = [np.ones((1, 1), dtype=np.complex128)]
        for k in range(n):
            ak = mps[k]
            t1 = np.tensordot(l_id[k], ak.conj(), axes=([0], [0]))
            l_id.append(np.tensordot(t1, ak, axes=([0, 1], [0, 1])))

        def step_op(env_2: np.ndarray, ak: np.ndarray, op: np.ndarray | None) -> np.ndarray:
            t1 = np.tensordot(env_2, ak.conj(), axes=([0], [0]))  # (k_l, s, a_r)
            if op is not None:
                t2 = np.tensordot(t1, op, axes=([1], [0]))        # (k_l, a_r, s')
                return np.tensordot(t2, ak, axes=([0, 2], [0, 1]))
            return np.tensordot(t1, ak, axes=([0, 1], [0, 1]))

        str_mat = np.zeros((n, n), dtype=np.float64)
        zz_mat = np.zeros((n, n), dtype=np.float64)
        ss_mat = np.zeros((n, n), dtype=np.float64)
        sz2_op = self.local_space.op("Sz2")
        for i in range(n):
            diag_zz = mps_expectation_product_ops(mps, {i: sz2_op})
            zz_mat[i, i] = diag_zz
            ss_mat[i, i] = 2.0  # S(S+1) = 2 for Spin-1

            env_str = step_op(l_id[i], mps[i], -sz_op)
            env_zz = step_op(l_id[i], mps[i], sz_op)
            env_xx = step_op(l_id[i], mps[i], sx_op)
            env_yy = step_op(l_id[i], mps[i], sy_op)
            for j in range(i + 1, n):
                # Close at site j (right of j is right-canonical => trace of env_closed!)
                c_str = float(np.real(np.trace(step_op(env_str, mps[j], sz_op))))
                c_zz = float(np.real(np.trace(step_op(env_zz, mps[j], sz_op))))
                c_xx = float(np.real(np.trace(step_op(env_xx, mps[j], sx_op))))
                c_yy = float(np.real(np.trace(step_op(env_yy, mps[j], sy_op))))
                str_mat[i, j] = c_str
                str_mat[j, i] = c_str
                zz_mat[i, j] = c_zz
                zz_mat[j, i] = c_zz
                ss_mat[i, j] = c_xx + c_yy + c_zz
                ss_mat[j, i] = ss_mat[i, j]
                if j < n - 1:
                    env_str = step_op(env_str, mps[j], str_mid_op)
                    env_zz = step_op(env_zz, mps[j], None)
                    env_xx = step_op(env_xx, mps[j], None)
                    env_yy = step_op(env_yy, mps[j], None)

        if self.periodic and self.vacancy_sites:
            # A ring without one site is an open chain: the string between sites on both sides of the first removed one
            # runs through the end of the numbering, not over the gap.
            for i in range(self.vacancy_sites[0]):
                for j in range(self.vacancy_sites[0] + 1, n):
                    ops = {k: str_mid_op for k in range(n) if k < i or k > j}
                    str_mat[i, j] = str_mat[j, i] = float(np.real(mps_expectation_product_ops(mps, {**ops, i: -sz_op, j: sz_op})))

        for v in self.vacancy_sites:
            local_sz[v] = 0.0
            zz_mat[v, :] = 0.0
            zz_mat[:, v] = 0.0
            ss_mat[v, :] = 0.0
            ss_mat[:, v] = 0.0
            str_mat[v, :] = 0.0
            str_mat[:, v] = 0.0
        sz_tot = float(sum(local_sz))
        sz_var = max(0.0, float(np.sum(zz_mat)) - sz_tot * sz_tot)
        return self._package_correlation_summaries(
            local_sz=local_sz,
            sz_tot=sz_tot,
            sz_var=sz_var,
            str_mat=str_mat,
            zz_mat=zz_mat,
            ss_mat=ss_mat,
        )

    def _chain_left(self) -> List[int]:
        """
        The sites in their order along the chain that is left: a ring is cut at its first removed site, and removed
        sites at the ends do not belong to the chain. Removed sites inside keep their place.
        """
        n, gone = self.n_sites, set(self.vacancy_sites)
        start = (self.vacancy_sites[0] + 1) % n if (self.periodic and gone) else 0
        chain = [(start + k) % n for k in range(n)]
        while chain and chain[0] in gone:
            chain.pop(0)
        while chain and chain[-1] in gone:
            chain.pop()
        return chain

    def _pieces(self) -> List[List[int]]:
        """The connected parts of the chain, each with its sites in their order along the chain. A ring without removed sites is one part."""
        gone, pieces = set(self.vacancy_sites), [[]]
        for site in self._chain_left():
            if site in gone:
                pieces.append([])
            else:
                pieces[-1].append(site)
        return [piece for piece in pieces if piece]

    def _package_correlation_summaries(
        self,
        *,
        local_sz: List[float],
        sz_tot: float,
        sz_var: float,
        str_mat: np.ndarray,
        zz_mat: np.ndarray,
        ss_mat: np.ndarray,
    ) -> Dict[str, Any]:
        n = self.n_sites
        gone = set(self.vacancy_sites)
        is_clean_ring = self.periodic and not gone
        chain = self._chain_left()
        m = len(chain)
        edge_left, edge_right = (float(sum(local_sz[i] for i in part)) for part in (chain[: m // 2], chain[m // 2 :]))
        distances: List[int] = []
        str_r: List[float] = []
        zz_r: List[float] = []
        stag_zz_r: List[float] = []
        ss_r: List[float] = []

        # Averages over the pairs of sites that are left, `r` places apart along the chain. On a ring the pairs start
        # at 0 .. n - 1 - r, so the string runs along the unambiguous open arc. On open chains with six or more sites
        # the first and the last one are left out if there are other pairs.
        margin = 0 if (is_clean_ring or m < 6) else 1
        for r in range(1, ((n // 2) if is_clean_ring else (m - 1)) + 1):
            pairs = [(k, k + r) for k in range(m - r) if chain[k] not in gone and chain[k + r] not in gone]
            pairs = [(k, l) for k, l in pairs if k >= margin and l < m - margin] or pairs
            if not pairs:
                continue
            distances.append(r)
            m_str, m_zz, m_ss = (float(np.mean([mat[chain[k], chain[l]] for k, l in pairs])) for mat in (str_mat, zz_mat, ss_mat))
            str_r.append(m_str)
            zz_r.append(m_zz)
            stag_zz_r.append(((-1.0) ** r) * m_zz)
            ss_r.append(m_ss)

        # Bulk string order reference pair:
        #   - Periodic: antipodal separation (0, n // 2) averaged over all chord starts 0 .. n - 1 - n // 2
        #   - Open: interior bulk window (n // 4, n - 1 - n // 4) eliminating open Spin-1/2 edge modes; of the longest
        #     piece if removed sites cut the chain, because there are no correlations between two pieces
        local_s2 = [0.0 if (i in gone) else 2.0 for i in range(n)]
        start_site = ((self.vacancy_sites[0] + 1) % n) if self.vacancy_sites else 0
        ordered_active = [
            (start_site + k) % n for k in range(n) if ((start_site + k) % n) not in gone
        ]
        block_lengths = list(range(1, len(ordered_active) + 1))
        block_s2: List[float] = []
        block_sz2: List[float] = []
        for r_len in block_lengths:
            if is_clean_ring:
                s2_acc = []
                sz2_acc = []
                for s0 in range(n):
                    idx_b = [(s0 + k) % n for k in range(r_len)]
                    s2_acc.append(float(np.sum(ss_mat[np.ix_(idx_b, idx_b)])))
                    sz2_acc.append(float(np.sum(zz_mat[np.ix_(idx_b, idx_b)])))
                block_s2.append(float(np.mean(s2_acc)))
                block_sz2.append(float(np.mean(sz2_acc)))
            else:
                idx_b = ordered_active[:r_len]
                block_s2.append(float(np.sum(ss_mat[np.ix_(idx_b, idx_b)])))
                block_sz2.append(float(np.sum(zz_mat[np.ix_(idx_b, idx_b)])))

        aklt_s2_asymp = (
            [1.5 + 0.5 * ((-1.0 / 3.0) ** (r_len - 1)) for r_len in block_lengths]
            if self.is_aklt_coupling
            else None
        )

        if is_clean_ring:
            r_b = max(1, n // 2)
            i_b, j_b = 0, r_b
            str_bulk = float(np.mean([str_mat[i, i + r_b] for i in range(n - r_b)]))
            stag_zz_bulk = ((-1.0) ** r_b) * float(np.mean([zz_mat[i, i + r_b] for i in range(n - r_b)]))
        elif len(longest := max(self._pieces(), key=len, default=[0])) > 1:
            m_act = len(longest)
            i_b = longest[(m_act // 4) if m_act >= 6 else 0]
            j_b = longest[(m_act - 1 - (m_act // 4)) if m_act >= 6 else (m_act - 1)]
            str_bulk = float(str_mat[i_b, j_b])
            stag_zz_bulk = ((-1.0) ** abs(chain.index(j_b) - chain.index(i_b))) * float(zz_mat[i_b, j_b])
        else:  # free spins
            i_b, j_b, str_bulk, stag_zz_bulk = longest[0], longest[0], 0.0, 0.0

        pkg: Dict[str, Any] = {
            "vacancy_sites": list(self.vacancy_sites),
            "local_sz": [float(x) for x in local_sz],
            "local_s2_profile": local_s2,
            "total_sz": sz_tot,
            "sz_variance": sz_var,
            "edge_spin_left": edge_left,
            "edge_spin_right": edge_right,
            "distances": distances,
            "string_order_corr": str_r,
            "string_order_bulk": str_bulk,
            "string_order_window": [int(i_b), int(j_b)],
            "spin_zz_corr": zz_r,
            "staggered_zz_corr": stag_zz_r,
            "staggered_zz_bulk": stag_zz_bulk,
            "spin_dot_corr": ss_r,
            "block_lengths": block_lengths,
            "block_s2_profile": block_s2,
            "block_sz2_profile": block_sz2,
        }
        if aklt_s2_asymp is not None:
            pkg["aklt_block_s2_asymptotic"] = aklt_s2_asymp
        return pkg

    # ------------------------------------------------------------------
    # Bipartite Block-Structured U(1) Canonical Sector Lanczos ED
    # ------------------------------------------------------------------
    def _solve_bipartite_sector_lanczos(
        self,
        sz_sec: int | None,
        *,
        compute_intra_gap: bool = False,
        max_iter: int = 160,
        tol: float = 1e-12,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Solves the exact ground state (and optional 1st excited state) in canonical `S_tot^z = sz_sec`
        (or full `3^L` space if `sz_sec is None`) via O(1)-indexed bipartite `(L_A, L_B)` Kronecker blocks. Only the
        states of the `L` sites that are left are enumerated; a removed site stays in `m = 0`.
        """
        n = self.n_sites
        n_a = n // 2
        n_b = n - n_a
        vac_set = set(self.vacancy_sites)
        d_a, d_b = self.half_dimensions
        n_act = n - len(vac_set)
        size = int(3 ** n_act) if sz_sec is None else self.trinomial_sector_dim(n_act, int(sz_sec))
        if size > MAX_LOCAL_SECTOR_ED_DIM:
            raise ValueError(
                f"Spin-1 sector dimension {size:,} exceeds MAX_LOCAL_SECTOR_ED_DIM = {MAX_LOCAL_SECTOR_ED_DIM:,}; use 2-site DMRG/MPS."
            )
        if max(d_a, d_b) > MAX_SPIN1_HALF_DIM:
            raise ValueError(
                f"The exact Spin-1 solver would enumerate {max(d_a, d_b):,} states of one half of the numbering, more "
                f"than {MAX_SPIN1_HALF_DIM:,}; use 2-site DMRG/MPS."
            )

        def decode_digits_and_sz(n_sub: int, d_sub: int, site_offset: int) -> Tuple[np.ndarray, np.ndarray, List[int]]:
            digits = np.ones((d_sub, n_sub), dtype=np.int8)
            sz_arr = np.zeros(d_sub, dtype=np.int64)
            strides = [0] * n_sub
            rem = np.arange(d_sub, dtype=np.int64)
            stride = 1
            for pos in range(n_sub - 1, -1, -1):
                if site_offset + pos in vac_set:
                    continue
                digits[:, pos] = (rem % 3).astype(np.int8)
                # Spin-1 basis: digit 0 -> m = +1, digit 1 -> m = 0, digit 2 -> m = -1 (m = 1 - digit)
                sz_arr += 1 - digits[:, pos]
                rem //= 3
                strides[pos] = stride
                stride *= 3
            return digits, sz_arr, strides

        dig_a, q_a_all, strides_a = decode_digits_and_sz(n_a, d_a, 0)
        dig_b, q_b_all, strides_b = decode_digits_and_sz(n_b, d_b, n_a)

        if sz_sec is not None:
            a_by_q: Dict[int, np.ndarray] = {}
            b_by_q: Dict[int, np.ndarray] = {}
            for qv in range(-n_a, n_a + 1):
                idx_q = np.nonzero(q_a_all == qv)[0]
                if len(idx_q) > 0:
                    a_by_q[qv] = idx_q
            for qv in range(-n_b, n_b + 1):
                idx_q = np.nonzero(q_b_all == qv)[0]
                if len(idx_q) > 0:
                    b_by_q[qv] = idx_q
            blocks: List[Tuple[int, int, np.ndarray, np.ndarray, int, int]] = []
            tot_dim = 0
            for qa in sorted(a_by_q.keys()):
                qb = int(sz_sec) - qa
                if qb in b_by_q:
                    ca = a_by_q[qa]
                    cb = b_by_q[qb]
                    sz_blk = int(len(ca) * len(cb))
                    blocks.append((qa, qb, ca, cb, tot_dim, tot_dim + sz_blk))
                    tot_dim += sz_blk
        else:
            ca_all = np.arange(d_a, dtype=np.int64)
            cb_all = np.arange(d_b, dtype=np.int64)
            tot_dim = d_a * d_b
            blocks = [(0, 0, ca_all, cb_all, 0, tot_dim)]

        if tot_dim == 0:
            raise ValueError(f"Empty sector S_tot^z = {sz_sec} for L = {n_act}")

        rank_a = -np.ones(d_a, dtype=np.int32)
        rank_b = -np.ones(d_b, dtype=np.int32)
        blk_idx_by_qa: Dict[int, int] = {}
        for b_i, (qa, qb, ca, cb, _, _) in enumerate(blocks):
            rank_a[ca] = np.arange(len(ca), dtype=np.int32)
            rank_b[cb] = np.arange(len(cb), dtype=np.int32)
            blk_idx_by_qa[qa] = b_i

        # Build half-chain operators H_A (on sites 0 .. n_a - 1), H_B (on sites n_a .. n - 1), and cross-cut bonds
        h1_mat = self.onsite_operator_3x3()
        h2_mat = self.bond_operator_9x9()
        bond_acc: Dict[Tuple[int, int], np.ndarray] = {}
        for i, j in self.bonds():
            key = (min(i, j), max(i, j))
            bond_acc[key] = bond_acc.get(key, np.zeros((9, 9), dtype=np.complex128)) + h2_mat

        def build_sub_sparse(
            n_sub: int,
            d_sub: int,
            dig_sub: np.ndarray,
            strides_sub: List[int],
            site_offset: int,
        ) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray, complex]]]:
            diag_sub = np.zeros(d_sub, dtype=np.float64)
            off_trans: List[Tuple[np.ndarray, np.ndarray, complex]] = []
            # 1-site terms
            for loc_p in range(n_sub):
                if site_offset + loc_p in vac_set:
                    continue
                s_cur = dig_sub[:, loc_p]
                for s_val in range(3):
                    mask = s_cur == s_val
                    if np.any(mask):
                        diag_sub[mask] += float(np.real(h1_mat[s_val, s_val]))
                    for s_dst in range(3):
                        if s_dst == s_val:
                            continue
                        amp = complex(h1_mat[s_dst, s_val])
                        if abs(amp) > 1e-15:
                            src = np.nonzero(mask)[0]
                            if len(src) > 0:
                                dst = src + (s_dst - s_val) * strides_sub[loc_p]
                                off_trans.append((dst, src, amp))
            # Intra-half 2-site bonds
            for (gi, gj), bmat in bond_acc.items():
                if site_offset <= gi < site_offset + n_sub and site_offset <= gj < site_offset + n_sub:
                    pi, pj = gi - site_offset, gj - site_offset
                    si_col, sj_col = dig_sub[:, pi], dig_sub[:, pj]
                    for si in range(3):
                        for sj in range(3):
                            col_idx = 3 * si + sj
                            mask = (si_col == si) & (sj_col == sj)
                            if not np.any(mask):
                                continue
                            diag_sub[mask] += float(np.real(bmat[col_idx, col_idx]))
                            src = np.nonzero(mask)[0]
                            for si_d in range(3):
                                for sj_d in range(3):
                                    row_idx = 3 * si_d + sj_d
                                    if row_idx == col_idx:
                                        continue
                                    amp = complex(bmat[row_idx, col_idx])
                                    if abs(amp) > 1e-15:
                                        dst = src + (si_d - si) * strides_sub[pi] + (sj_d - sj) * strides_sub[pj]
                                        off_trans.append((dst, src, amp))
            return diag_sub, off_trans

        diag_a_full, off_a_full = build_sub_sparse(n_a, d_a, dig_a, strides_a, 0)
        diag_b_full, off_b_full = build_sub_sparse(n_b, d_b, dig_b, strides_b, n_a)

        # Restrict intra-A and intra-B transitions onto each block for fast dense-slice updates
        intra_a_ops: List[List[Tuple[int, np.ndarray, np.ndarray, complex]]] = [[] for _ in blocks]
        intra_b_ops: List[List[Tuple[int, np.ndarray, np.ndarray, complex]]] = [[] for _ in blocks]
        for b_i, (qa, qb, ca, cb, _, _) in enumerate(blocks):
            in_a = np.zeros(d_a, dtype=bool)
            in_a[ca] = True
            for dst_c, src_c, amp in off_a_full:
                sel = in_a[src_c]
                if not np.any(sel):
                    continue
                s_sub = src_c[sel]
                d_sub = dst_c[sel]
                if sz_sec is None:
                    intra_a_ops[0].append((0, rank_a[d_sub], rank_a[s_sub], amp))
                else:
                    # Group by destination q_a (intra-A bond conserves q_a when hx == 0!)
                    qa_d = int(q_a_all[d_sub[0]])
                    if qa_d in blk_idx_by_qa:
                        b_dst = blk_idx_by_qa[qa_d]
                        if b_dst == b_i:
                            intra_a_ops[b_i].append((b_dst, rank_a[d_sub], rank_a[s_sub], amp))
            in_b = np.zeros(d_b, dtype=bool)
            in_b[cb] = True
            for dst_c, src_c, amp in off_b_full:
                sel = in_b[src_c]
                if not np.any(sel):
                    continue
                s_sub = src_c[sel]
                d_sub = dst_c[sel]
                if sz_sec is None:
                    intra_b_ops[0].append((0, rank_b[d_sub], rank_b[s_sub], amp))
                else:
                    qb_d = int(q_b_all[d_sub[0]])
                    qa_needed = int(sz_sec) - qb_d
                    if qa_needed in blk_idx_by_qa and qa_needed == qa:
                        intra_b_ops[b_i].append((b_i, rank_b[d_sub], rank_b[s_sub], amp))

        # Cross-cut bonds: gi < n_a <= gj
        cross_bonds = [(gi, gj - n_a, bmat) for (gi, gj), bmat in bond_acc.items() if gi < n_a <= gj]
        # Diagonal cross-cut contributions + off-diagonal block-to-block submatrix updates
        cross_diag_by_blk: List[List[Tuple[np.ndarray, np.ndarray, float]]] = [[] for _ in blocks]
        cross_off_ops: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, complex]] = []
        for pi, pj, bmat in cross_bonds:
            for b_src, (qa, qb, ca, cb, _, _) in enumerate(blocks):
                si_blk = dig_a[ca, pi]
                sj_blk = dig_b[cb, pj]
                for si in range(3):
                    rows_s = np.nonzero(si_blk == si)[0]
                    if len(rows_s) == 0:
                        continue
                    ca_s = ca[rows_s]
                    for sj in range(3):
                        cols_s = np.nonzero(sj_blk == sj)[0]
                        if len(cols_s) == 0:
                            continue
                        cb_s = cb[cols_s]
                        col_idx = 3 * si + sj
                        d_val = float(np.real(bmat[col_idx, col_idx]))
                        if abs(d_val) > 1e-15:
                            cross_diag_by_blk[b_src].append((rows_s, cols_s, d_val))
                        for si_d in range(3):
                            for sj_d in range(3):
                                row_idx = 3 * si_d + sj_d
                                if row_idx == col_idx:
                                    continue
                                amp = complex(bmat[row_idx, col_idx])
                                if abs(amp) <= 1e-15:
                                    continue
                                if sz_sec is not None:
                                    # Check U(1) conservation (1 - si_d) + (1 - sj_d) == (1 - si) + (1 - sj)
                                    if (si_d + sj_d) != (si + sj):
                                        continue
                                    qa_dst = qa + (si - si_d)
                                    if qa_dst not in blk_idx_by_qa:
                                        continue
                                    b_dst = blk_idx_by_qa[qa_dst]
                                else:
                                    b_dst = 0
                                ca_d = ca_s + (si_d - si) * strides_a[pi]
                                cb_d = cb_s + (sj_d - sj) * strides_b[pj]
                                rows_d = rank_a[ca_d]
                                cols_d = rank_b[cb_d]
                                cross_off_ops.append((b_dst, b_src, rows_d, cols_d, rows_s, cols_s, amp))

        # Precompute flat diagonal vector across tot_dim
        diag_flat = np.zeros(tot_dim, dtype=np.float64)
        for b_i, (_, _, ca, cb, lo, hi) in enumerate(blocks):
            blk_d = diag_a_full[ca][:, None] + diag_b_full[cb][None, :]
            for rs, cs, dv in cross_diag_by_blk[b_i]:
                blk_d[np.ix_(rs, cs)] += dv
            diag_flat[lo:hi] = blk_d.ravel()

        is_real = abs(float(np.linalg.norm(np.imag(h1_mat)))) < 1e-15 and all(
            abs(float(np.linalg.norm(np.imag(m)))) < 1e-15 for m in bond_acc.values()
        )
        vec_dtype = np.float64 if is_real else np.complex128

        def matvec(v: np.ndarray) -> np.ndarray:
            out = (diag_flat * v).astype(vec_dtype, copy=False)
            for b_i, (_, _, ca, cb, lo, hi) in enumerate(blocks):
                nr, nc = len(ca), len(cb)
                v_blk = v[lo:hi].reshape(nr, nc)
                o_blk = out[lo:hi].reshape(nr, nc)
                for _, rd, rs, amp in intra_a_ops[b_i]:
                    c_val = float(np.real(amp)) if is_real else amp
                    np.add.at(o_blk, rd, c_val * v_blk[rs, :])
                for _, cd, cs, amp in intra_b_ops[b_i]:
                    c_val = float(np.real(amp)) if is_real else amp
                    # Transpose view for fast axis-0 np.add.at on columns
                    np.add.at(o_blk.T, cd, c_val * v_blk[:, cs].T)
            for b_dst, b_src, rd, cd, rs, cs, amp in cross_off_ops:
                _, _, ca_s, cb_s, lo_s, hi_s = blocks[b_src]
                _, _, ca_d, cb_d, lo_d, hi_d = blocks[b_dst]
                v_s = v[lo_s:hi_s].reshape(len(ca_s), len(cb_s))
                o_d = out[lo_d:hi_d].reshape(len(ca_d), len(cb_d))
                c_val = float(np.real(amp)) if is_real else amp
                o_d[np.ix_(rd, cd)] += c_val * v_s[np.ix_(rs, cs)]
            return out

        if tot_dim <= 64:
            # Exact dense matrix diagonalization for tiny sectors
            h_dense = np.zeros((tot_dim, tot_dim), dtype=vec_dtype)
            for col in range(tot_dim):
                ek = np.zeros(tot_dim, dtype=vec_dtype)
                ek[col] = 1.0
                h_dense[:, col] = matvec(ek)
            evals, evecs = np.linalg.eigh(h_dense)
            e0 = float(evals[0])
            psi0 = evecs[:, 0]
            e1 = float(evals[1]) if (compute_intra_gap and tot_dim >= 2) else None
            next_level = next((float(e) for e in evals if e - e0 > DEGENERATE * max(1.0, abs(e0))), None) if compute_intra_gap else None
        else:
            # 2-pass Lanczos (zero M x tot_dim Krylov storage overhead!)
            rng = np.random.default_rng(int(seed))
            v_start = rng.standard_normal(tot_dim).astype(vec_dtype)
            v_start /= float(np.linalg.norm(v_start))

            def run_two_pass_lanczos(v_init: np.ndarray, ortho_to: Sequence[np.ndarray] = ()) -> Tuple[float, np.ndarray]:
                def rest(w: np.ndarray) -> np.ndarray:
                    for known in ortho_to:
                        w = w - np.vdot(known, w) * known
                    return w

                v = rest(v_init.copy())
                v /= float(np.linalg.norm(v))
                v_prev = np.zeros_like(v)
                alphas: List[float] = []
                betas: List[float] = []
                b_prev = 0.0
                n_it = min(max_iter, tot_dim - len(ortho_to))
                for it in range(n_it):
                    w = matvec(v)
                    if it > 0:
                        w = w - b_prev * v_prev
                    w = rest(w)
                    a_k = float(np.real(np.vdot(v, w)))
                    alphas.append(a_k)
                    w = rest(w - a_k * v)
                    b_k = float(np.linalg.norm(w))
                    if b_k < tol or it == n_it - 1:
                        break
                    betas.append(b_k)
                    v_prev = v
                    v = w / b_k
                    b_prev = b_k

                m_k = len(alphas)
                tri = np.diag(np.asarray(alphas, dtype=np.float64))
                for ki, bk in enumerate(betas):
                    tri[ki, ki + 1] = bk
                    tri[ki + 1, ki] = bk
                ev_t, ec_t = np.linalg.eigh(tri)
                e_low = float(ev_t[0])
                y = ec_t[:, 0]

                # Pass 2: reconstruct eigenvector in O(tot_dim) memory
                v = rest(v_init.copy())
                v /= float(np.linalg.norm(v))
                v_prev = np.zeros_like(v)
                psi = float(y[0]) * v
                for ki in range(m_k - 1):
                    w = matvec(v)
                    if ki > 0:
                        w = w - betas[ki - 1] * v_prev
                    w = rest(w)
                    w = rest(w - alphas[ki] * v)
                    n_w = float(np.linalg.norm(w))
                    if n_w < 1e-15:
                        break
                    v_prev = v
                    v = w / n_w
                    psi = psi + float(y[ki + 1]) * v
                psi /= float(np.linalg.norm(psi))
                return e_low, psi

            e0, psi0 = run_two_pass_lanczos(v_start)
            # Polish once for machine-precision residual
            e0, psi0 = run_two_pass_lanczos(psi0 + 1e-6 * rng.standard_normal(tot_dim).astype(vec_dtype))
            e1 = next_level = None
            if compute_intra_gap and tot_dim >= 2:
                v1_init = rng.standard_normal(tot_dim).astype(vec_dtype)
                _, psi1 = run_two_pass_lanczos(v1_init, ortho_to=(psi0,))
                # 2x2 Rayleigh-Ritz subspace projection
                h_psi0 = matvec(psi0)
                h_psi1 = matvec(psi1)
                h_sub = np.array(
                    [
                        [np.vdot(psi0, h_psi0), np.vdot(psi0, h_psi1)],
                        [np.vdot(psi1, h_psi0), np.vdot(psi1, h_psi1)],
                    ],
                    dtype=np.complex128,
                )
                ev2, ec2 = np.linalg.eigh(0.5 * (h_sub + h_sub.conj().T))
                e0 = float(ev2[0])
                e1 = next_level = float(ev2[1])
                psi0, psi1 = (ec2[0, k] * psi0 + ec2[1, k] * psi1 for k in (0, 1))
                psi0, psi1 = ((np.real(v) if is_real else v) / float(np.linalg.norm(v)) for v in (psi0, psi1))
                ground = [psi0, psi1]
                while next_level - e0 <= DEGENERATE * max(1.0, abs(e0)):  # another ground state of this sector
                    if len(ground) == MAX_GROUND_STATES:
                        next_level = math.nan
                        break
                    next_level, psi_k = run_two_pass_lanczos(rng.standard_normal(tot_dim).astype(vec_dtype), ortho_to=ground)
                    ground.append(psi_k)

        h_psi0 = matvec(psi0)
        e_check = float(np.real(np.vdot(psi0, h_psi0)))
        var_e = max(0.0, float(np.real(np.vdot(h_psi0, h_psi0))) - e_check * e_check)

        # Exact half-chain Schmidt entanglement spectrum across (n_a, n_b)!
        if sz_sec is not None:
            sv_sq_list: List[np.ndarray] = []
            for _, _, ca, cb, lo, hi in blocks:
                blk_m = psi0[lo:hi].reshape(len(ca), len(cb))
                sv = np.linalg.svd(blk_m, compute_uv=False)
                sv_sq_list.append(np.real(sv * sv))
            p_all = np.concatenate(sv_sq_list) if sv_sq_list else np.array([1.0])
        else:
            sv = np.linalg.svd(psi0.reshape(d_a, d_b), compute_uv=False)
            p_all = np.real(sv * sv)
        p_all = np.sort(p_all)[::-1]
        p_sum = float(np.sum(p_all))
        if p_sum > 0.0:
            p_all /= p_sum
        p_pos = p_all[p_all > 1e-16]
        s_half = float(-np.sum(p_pos * np.log(p_pos)))

        return {
            "energy": e_check,
            "first_excited_intra": e1,
            # The first level above the energy; `first_excited_intra` can be a second ground state. NaN if there are too many of them.
            "next_level_intra": next_level,
            "energy_variance": var_e,
            "psi0": psi0,
            "blocks": blocks,
            "dig_a": dig_a,
            "dig_b": dig_b,
            "rank_a": rank_a,
            "rank_b": rank_b,
            "blk_idx_by_qa": blk_idx_by_qa,
            "strides_a": strides_a,
            "strides_b": strides_b,
            "half_cut_entropy": s_half,
            "entanglement_spectrum": [float(x) for x in p_all[:12]],
            "sector_dimension": tot_dim,
        }

    def _evaluate_bipartite_sector_observables(self, sol: Mapping[str, Any], sz_sec: int | None) -> Dict[str, Any]:
        """Evaluates all local, spin-spin, and nonlocal string correlations directly on `(q_A, q_B)` blocks."""
        n = self.n_sites
        n_a = n // 2
        n_b = n - n_a
        psi0: np.ndarray = sol["psi0"]
        blocks = sol["blocks"]
        dig_a: np.ndarray = sol["dig_a"]
        dig_b: np.ndarray = sol["dig_b"]
        rank_a: np.ndarray = sol["rank_a"]
        rank_b: np.ndarray = sol["rank_b"]
        blk_idx_by_qa: Mapping[int, int] = sol["blk_idx_by_qa"]
        strides_a: List[int] = sol["strides_a"]
        strides_b: List[int] = sol["strides_b"]

        # Diagonal factors in Spin-1 basis (digit 0 -> +1, 1 -> 0, 2 -> -1):
        #   Sz(d) = 1 - d
        #   exp(i*pi*Sz)(d) = -1 if d != 1 else +1
        sz_dig_a = (1 - dig_a).astype(np.float64)
        sz_dig_b = (1 - dig_b).astype(np.float64)
        par_dig_a = np.where(dig_a == 1, 1.0, -1.0)
        par_dig_b = np.where(dig_b == 1, 1.0, -1.0)

        prob_blocks: List[np.ndarray] = []
        row_w: List[np.ndarray] = []
        col_w: List[np.ndarray] = []
        for _, _, ca, cb, lo, hi in blocks:
            pb = np.abs(psi0[lo:hi].reshape(len(ca), len(cb))) ** 2
            prob_blocks.append(pb)
            row_w.append(np.sum(pb, axis=1))
            col_w.append(np.sum(pb, axis=0))

        local_sz = [0.0 for _ in range(n)]
        for p in range(n_a):
            local_sz[p] = float(sum(np.dot(sz_dig_a[ca, p], rw) for (_, _, ca, _, _, _), rw in zip(blocks, row_w)))
        for p in range(n_b):
            local_sz[n_a + p] = float(sum(np.dot(sz_dig_b[cb, p], cw) for (_, _, _, cb, _, _), cw in zip(blocks, col_w)))

        str_mat = np.zeros((n, n), dtype=np.float64)
        zz_mat = np.zeros((n, n), dtype=np.float64)
        xy_mat = np.zeros((n, n), dtype=np.float64)

        for i in range(n):
            if i < n_a:
                zz_mat[i, i] = float(sum(np.dot(sz_dig_a[ca, i] ** 2, rw) for (_, _, ca, _, _, _), rw in zip(blocks, row_w)))
            else:
                p = i - n_a
                zz_mat[i, i] = float(sum(np.dot(sz_dig_b[cb, p] ** 2, cw) for (_, _, _, cb, _, _), cw in zip(blocks, col_w)))

        # A ring without one site is an open chain: the string between sites on both sides of the first removed one runs
        # through the end of the numbering, not over the gap. It is the string over the gap times the parity of all sites.
        gap_at = self.vacancy_sites[0] if (self.periodic and self.vacancy_sites) else n
        prob_par = [
            pb * np.outer(np.prod(par_dig_a[ca], axis=1), np.prod(par_dig_b[cb], axis=1)) if gap_at < n else pb
            for (_, _, ca, cb, _, _), pb in zip(blocks, prob_blocks)
        ]
        row_par = [np.sum(pb, axis=1) for pb in prob_par]
        col_par = [np.sum(pb, axis=0) for pb in prob_par]

        # All diagonal pair correlators <S_i^z S_j^z> and string order O_str^z(i, j)
        for i in range(n):
            for j in range(i + 1, n):
                over_gap = i < gap_at < j
                if j < n_a:
                    val_zz = 0.0
                    val_str = 0.0
                    for (_, _, ca, _, _, _), rw, rs in zip(blocks, row_w, row_par if over_gap else row_w):
                        zz_f = sz_dig_a[ca, i] * sz_dig_a[ca, j]
                        val_zz += float(np.dot(zz_f, rw))
                        mid = np.prod(par_dig_a[ca, i + 1 : j], axis=1) if (j > i + 1) else 1.0
                        val_str += float(np.dot(-zz_f * mid, rs))
                elif i >= n_a:
                    pi, pj = i - n_a, j - n_a
                    val_zz = 0.0
                    val_str = 0.0
                    for (_, _, _, cb, _, _), cw, cs in zip(blocks, col_w, col_par if over_gap else col_w):
                        zz_f = sz_dig_b[cb, pi] * sz_dig_b[cb, pj]
                        val_zz += float(np.dot(zz_f, cw))
                        mid = np.prod(par_dig_b[cb, pi + 1 : pj], axis=1) if (pj > pi + 1) else 1.0
                        val_str += float(np.dot(-zz_f * mid, cs))
                else:
                    pi, pj = i, j - n_a
                    val_zz = 0.0
                    val_str = 0.0
                    for (
                        (_, _, ca, cb, _, _),
                        pb,
                        ps,
                    ) in zip(blocks, prob_blocks, prob_par if over_gap else prob_blocks):
                        fa_zz = sz_dig_a[ca, pi]
                        fb_zz = sz_dig_b[cb, pj]
                        val_zz += float(fa_zz @ (pb @ fb_zz))
                        mid_a = np.prod(par_dig_a[ca, pi + 1 : n_a], axis=1) if (n_a > pi + 1) else 1.0
                        mid_b = np.prod(par_dig_b[cb, 0:pj], axis=1) if (pj > 0) else 1.0
                        val_str += float((-fa_zz * mid_a) @ (ps @ (fb_zz * mid_b)))
                zz_mat[i, j] = zz_mat[j, i] = val_zz
                str_mat[i, j] = str_mat[j, i] = val_str

        # Off-diagonal transverse <S_i^x S_j^x + S_i^y S_j^y> = Re(<S_i^+ S_j^->)
        # Note: S^- lowers m -> m-1 (digit s -> s+1 with factor sqrt(2) for s in {0, 1});
        #       S^+ raises m -> m+1 (digit s -> s-1 with factor sqrt(2) for s in {1, 2}).
        # So S_i^+ S_j^- maps (s_i in {1,2}, s_j in {0,1}) -> (s_i - 1, s_j + 1) with amplitude (sqrt(2)*sqrt(2) = 2.0)!
        # Therefore <S_i^x S_j^x + S_i^y S_j^y> = 0.5 * (<S_i^+ S_j^-> + <S_i^- S_j^+>) = Re(<S_i^+ S_j^->)!
        for i in range(n):
            for j in range(i + 1, n):
                if i in self.vacancy_sites or j in self.vacancy_sites:
                    continue
                acc_sp_sm = 0.0j
                if j < n_a:
                    for b_i, (_, _, ca, cb, lo, hi) in enumerate(blocks):
                        v_blk = psi0[lo:hi].reshape(len(ca), len(cb))
                        si_c, sj_c = dig_a[ca, i], dig_a[ca, j]
                        sel = ((si_c == 1) | (si_c == 2)) & ((sj_c == 0) | (sj_c == 1))
                        if not np.any(sel):
                            continue
                        rs = np.nonzero(sel)[0]
                        ca_d = ca[rs] - strides_a[i] + strides_a[j]
                        rd = rank_a[ca_d]
                        valid = rd >= 0
                        if np.any(valid):
                            acc_sp_sm += 2.0 * np.vdot(v_blk[rd[valid], :], v_blk[rs[valid], :])
                elif i >= n_a:
                    pi, pj = i - n_a, j - n_a
                    for b_i, (_, _, ca, cb, lo, hi) in enumerate(blocks):
                        v_blk = psi0[lo:hi].reshape(len(ca), len(cb))
                        si_c, sj_c = dig_b[cb, pi], dig_b[cb, pj]
                        sel = ((si_c == 1) | (si_c == 2)) & ((sj_c == 0) | (sj_c == 1))
                        if not np.any(sel):
                            continue
                        cs = np.nonzero(sel)[0]
                        cb_d = cb[cs] - strides_b[pi] + strides_b[pj]
                        cd = rank_b[cb_d]
                        valid = cd >= 0
                        if np.any(valid):
                            acc_sp_sm += 2.0 * np.vdot(v_blk[:, cd[valid]], v_blk[:, cs[valid]])
                else:
                    pi, pj = i, j - n_a
                    for b_src, (qa, _, ca, cb, lo_s, hi_s) in enumerate(blocks):
                        b_dst = blk_idx_by_qa.get(qa + 1, -1) if (sz_sec is not None) else 0
                        if b_dst < 0:
                            continue
                        _, _, ca_dst_all, cb_dst_all, lo_d, hi_d = blocks[b_dst]
                        v_s = psi0[lo_s:hi_s].reshape(len(ca), len(cb))
                        v_d = psi0[lo_d:hi_d].reshape(len(ca_dst_all), len(cb_dst_all))
                        si_c, sj_c = dig_a[ca, pi], dig_b[cb, pj]
                        rs = np.nonzero((si_c == 1) | (si_c == 2))[0]
                        cs = np.nonzero((sj_c == 0) | (sj_c == 1))[0]
                        if len(rs) == 0 or len(cs) == 0:
                            continue
                        rd = rank_a[ca[rs] - strides_a[pi]]
                        cd = rank_b[cb[cs] + strides_b[pj]]
                        acc_sp_sm += 2.0 * np.vdot(v_d[np.ix_(rd, cd)], v_s[np.ix_(rs, cs)])
                xy_val = float(np.real(acc_sp_sm))
                xy_mat[i, j] = xy_mat[j, i] = xy_val

        ss_mat = zz_mat + xy_mat
        for i in range(n):
            ss_mat[i, i] = 2.0
        for v in self.vacancy_sites:
            local_sz[v] = 0.0
            zz_mat[v, :] = 0.0
            zz_mat[:, v] = 0.0
            ss_mat[v, :] = 0.0
            ss_mat[:, v] = 0.0
            str_mat[v, :] = 0.0
            str_mat[:, v] = 0.0
        sz_tot = float(sum(local_sz))
        sz_var = max(0.0, float(np.sum(zz_mat)) - sz_tot * sz_tot)

        return self._package_correlation_summaries(
            local_sz=local_sz,
            sz_tot=sz_tot,
            sz_var=sz_var,
            str_mat=str_mat,
            zz_mat=zz_mat,
            ss_mat=ss_mat,
        )

    def exact_sector_ed(
        self,
        *,
        compute_gap: bool = True,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Matrix-free canonical `S_tot^z` sector-projected Lanczos ED (`dim <= 650,000`, up to `L = 14`
        Spin-1 sites in a `3^14 = 4,782,969` Hilbert space).

        When `compute_gap=True` and `hx == 0, hz == 0, sz_target == 0`:
          - Evaluates `E_0(S^z = 0)` (+ intra-sector `E_1(S^z = 0)`), `E_0(S^z = 1)`, and on open chains
            `E_0(S^z = 2)` (when `L >= 2` and `dim(S^z=2) <= 200,000`), directly resolving:
            * **Periodic Ring (`PBC`)**: `haldane_gap = E_0(S^z = 1) - E_0(S^z = 0)`.
            * **Open Chain (`OBC`)**:
              - `edge_triplet_splitting = |E_0(S^z = 1) - E_0(S^z = 0)|` (`0.0` at AKLT, `~ exp(-L/xi)` in Haldane),
              - `haldane_gap = E_0(S^z = 2) - min(E_0(S^z = 0), E_0(S^z = 1))` (bulk magnon gap above 4-fold edge manifold);
                of a chain that removed sites cut into pieces, the smallest one of the pieces,
              - `edge_sz_profile`, `edge_spin_left`, `edge_spin_right` (`-> +1/2` each in `S^z = +1`),
              - `spt_entanglement_spectrum_sz1` & `spt_entanglement_doublet_splitting` (exact 2-fold pairing in `S^z = +1`).
        """
        t0 = time.perf_counter()
        sz_arg = self.sz_target if self.u1_sz_conserved else None
        sol0 = self._solve_bipartite_sector_lanczos(
            sz_arg, compute_intra_gap=compute_gap, seed=seed
        )
        obs = self._evaluate_bipartite_sector_observables(sol0, sz_arg)

        e0 = float(sol0["energy"])
        intra_gap = (
            max(0.0, float(sol0["first_excited_intra"]) - e0)
            if (sol0["first_excited_intra"] is not None)
            else None
        )
        haldane_gap: float | None = intra_gap
        if not self.u1_sz_conserved and sol0["next_level_intra"] is not None:  # all states: ground states are not excitations
            haldane_gap = None if math.isnan(sol0["next_level_intra"]) else float(sol0["next_level_intra"]) - e0
        edge_splitting: float | None = None
        edge_sz_profile: List[float] | None = None
        edge_spin_l_sz1: float | None = None
        edge_spin_r_sz1: float | None = None
        spt_spec_sz1: List[float] | None = None
        spt_doublet_split = _spt_doublet_splitting_from_spectrum(sol0["entanglement_spectrum"])

        if (
            compute_gap
            and self.u1_sz_conserved
            and self.sz_target == 0
            and abs(self.hz) < 1e-14
            and (self.n_sites - len(self.vacancy_sites)) >= 2
            and self.trinomial_sector_dim(self.n_sites - len(self.vacancy_sites), 1) <= 220_000
        ):
            sol1 = self._solve_bipartite_sector_lanczos(1, compute_intra_gap=False, seed=seed + 101)
            e_sz1 = float(sol1["energy"])
            if not self.has_open_ends:
                cand = [e_sz1 - e0]
                if intra_gap is not None:
                    cand.append(intra_gap)
                haldane_gap = float(min(cand))
            else:
                edge_splitting = abs(e_sz1 - e0)
                obs1 = self._evaluate_bipartite_sector_observables(sol1, 1)
                edge_sz_profile = obs1["local_sz"]
                edge_spin_l_sz1 = float(obs1["edge_spin_left"])
                edge_spin_r_sz1 = float(obs1["edge_spin_right"])
                spt_spec_sz1 = sol1["entanglement_spectrum"]
                if (self.n_sites - len(self.vacancy_sites)) % 2 == 0:
                    spt_doublet_split = _spt_doublet_splitting_from_spectrum(spt_spec_sz1)
                if len(self._pieces()) == 1 and self.trinomial_sector_dim(self.n_sites - len(self.vacancy_sites), 2) <= 220_000:
                    sol2 = self._solve_bipartite_sector_lanczos(2, compute_intra_gap=False, seed=seed + 203)
                    haldane_gap = float(sol2["energy"]) - min(e0, e_sz1)
                else:
                    haldane_gap = intra_gap

        aklt_e_diff: float | None = None
        if self.is_aklt_coupling:
            e_aklt_exact = -(2.0 / 3.0) * self.J * float(len(self.bonds()))
            aklt_e_diff = abs(e0 - e_aklt_exact)

        n_act = max(1, self.n_sites - len(self.vacancy_sites))
        res: Dict[str, Any] = {
            "family": "spin1_haldane_chain",
            "local_dim": 3,
            "num_sites": self.n_sites,
            "bc": self.bc,
            "sector_dimension": int(sol0["sector_dimension"]),
            "energy": e0,
            "energy_per_spin": e0 / float(n_act),
            "energy_per_bond": e0 / float(max(1, len(self.bonds()))),
            "energy_variance": float(sol0["energy_variance"]),
            "gap": haldane_gap,
            "haldane_gap": haldane_gap,
            "intra_sector_gap": intra_gap,
            "edge_triplet_splitting": edge_splitting,
            "half_cut_entropy": float(sol0["half_cut_entropy"]),
            "entanglement_spectrum": sol0["entanglement_spectrum"],
            "spt_entanglement_spectrum_sz1": spt_spec_sz1,
            "spt_entanglement_doublet_splitting": spt_doublet_split,
            "aklt_exact_energy_abs_error": aklt_e_diff,
            "magnetic_moment_total_muB": self.total_moment_muB(obs.get("local_sz", ())),
            **obs,
        }
        if edge_sz_profile is not None:
            res["edge_polarized_sz_profile"] = edge_sz_profile
            res["edge_spin_left_polarized"] = edge_spin_l_sz1
            res["edge_spin_right_polarized"] = edge_spin_r_sz1
        res["phase_diagnosis"] = self._classify_spin1_regime(res)
        self.compare_with_other_sectors(res, seed=seed)
        res["phase_diagnosis"] = self._classify_spin1_regime(res)
        res["elapsed_s"] = time.perf_counter() - t0
        return res

    def _fast_sector_ground_energy(self, m: int, *, seed: int = 42) -> float:
        """Fast exact ground energy in canonical S^z = m sector (uses C++ Spin1HaldaneCpp when available)."""
        if not self.vacancy_sites and abs(self.hy) < 1e-14:
            try:
                import equipoise_cpp as _s1_cpp  # type: ignore

                if hasattr(_s1_cpp, "Spin1HaldaneCpp"):
                    eng = _s1_cpp.Spin1HaldaneCpp(
                        self.n_sites,
                        self.periodic,
                        self.J,
                        self.beta_bq,
                        self.D,
                        self.hz,
                        self.hx,
                        int(m),
                    )
                    return float(eng.exact_sector_ed(compute_gap=False, seed=int(seed))["energy"])
            except Exception:
                pass
        sol_m = self._solve_bipartite_sector_lanczos(int(m), compute_intra_gap=False, seed=int(seed))
        return float(sol_m["energy"])

    def compare_with_other_sectors(self, obs: Dict[str, Any], *, seed: int = 42) -> None:
        """
        The sector solvers stay in `sz_target`. Compares the reported energy against all
        tractable `S^z_tot` sectors (`0 <= |m| <= n_act`, using `E(-m) = E(+m) + 2*hz*m`),
        flags `obs` in place when a lower sector exists or when sectors could not be verified,
        and fixes field / large-D excitation gaps.
        """
        if not self.u1_sz_conserved or obs.get("energy") is None or "ground_state_missed" in obs:
            return
        n_act = self.n_sites - len(self.vacancy_sites)
        if n_act <= 0:
            return
        e0 = float(obs["energy"])
        is_mps = ("chi_max" in obs) or ("max_bond_dim_used" in obs) or ("sweep_energies" in obs)
        sz0 = int(self.sz_target or 0)

        e_pol = len(self.bonds()) * self.J * (1.0 + self.beta_bq) + n_act * self.D
        levels: Dict[int, float] = {m: e_pol - self.hz * m for m in (-n_act, n_act)}
        unchecked: List[int] = []
        max_check_dim = 220_000
        # Guard against O(3^(L/2)) bipartite memory allocation on long chains (V18-21 / X2-3):
        # only run exact sector Lanczos checks for chains up to 20 active sites. For longer
        # MPS chains with nonzero target sector, field, negative D, or FM coupling, probe nearby
        # S^z sectors with lightweight MPS without re-entering sector comparison.
        max_exact_n = 20
        mps_probe_sectors: set[int] = set()
        if n_act > max_exact_n and is_mps and (sz0 != 0 or abs(self.hz) > 1.0e-12 or self.D < 0.0 or self.J < 0.0):
            for cand in (0, abs(sz0) - 1, abs(sz0) + 1):
                if 0 <= cand < n_act and cand != abs(sz0):
                    mps_probe_sectors.add(int(cand))

        for m in range(0, n_act):
            dim_m = self.trinomial_sector_dim(n_act, m)
            if not is_mps and m == abs(sz0):
                e_m = e0 if sz0 >= 0 else (e0 - 2.0 * self.hz * m)
                levels[m] = e_m
                if m > 0:
                    levels[-m] = e_m + 2.0 * self.hz * m
            elif n_act <= max_exact_n and dim_m <= max_check_dim:
                e_m = self._fast_sector_ground_energy(m, seed=seed + 17 * m)
                levels[m] = e_m
                if m > 0:
                    levels[-m] = e_m + 2.0 * self.hz * m
            elif m in mps_probe_sectors:
                probe_m = copy.copy(self)
                probe_m.sz_target = m
                probe_res = run_spin1_mps(
                    probe_m,
                    chi_max=12,
                    n_sweeps=2,
                    n_trials=1,
                    compute_gap=False,
                    compute_variance=False,
                    _compare_sectors=False,
                    seed=seed + 17 * m,
                )
                e_m = float(probe_res["energy"])
                levels[m] = e_m
                if m > 0:
                    levels[-m] = e_m + 2.0 * self.hz * m
            else:
                unchecked.append(m)
                if m > 0:
                    unchecked.append(-m)

        # Reference energy for the target sector: when MPS is used and sz0 was solved exactly,
        # compare other exact sector energies against the exact energy of sz0 (V16-48) so MPS
        # truncation error near a level crossing does not trigger a false positive.
        if is_mps and sz0 in levels:
            e_ref_target = levels[sz0]
            tol = 1.0e-6 * max(1.0, abs(e_ref_target))
        else:
            e_ref_target = e0
            var_v = float(obs.get("energy_variance") or 0.0)
            tol = max(1.0e-6 * max(1.0, abs(e0)), (2.0 * math.sqrt(max(0.0, var_v))) if is_mps else 0.0)

        best = min(levels, key=lambda m: levels[m])
        if levels[best] < e_ref_target - tol:
            obs["ground_state_missed"] = True
            if not unchecked:
                obs["lowest_sz_sector"] = int(best)
                obs["ground_state_warning"] = (
                    f"The energy {e0:.6f} belongs to the sector S^z = {sz0}, but the sector S^z = {best} "
                    f"has the lower energy {levels[best]:.6f}: set sz_target={best} to get the ground state. No gap is given."
                )
            else:
                obs["lowest_sz_sector"] = None
                obs["unchecked_sz_sectors"] = sorted(unchecked)
                obs["ground_state_warning"] = (
                    f"The energy {e0:.6f} belongs to the sector S^z = {sz0}, and a lower energy {levels[best]:.6f} "
                    f"was found in sector S^z = {best} (other sectors {sorted(unchecked)} were not checked). No gap is given."
                )
            obs["gap"] = None
            obs["haldane_gap"] = None
            return

        obs["ground_state_missed"] = False
        if unchecked and abs(self.hz) > 1e-12:
            obs["unchecked_sz_sectors"] = sorted(unchecked)
            obs["ground_state_warning"] = (
                f"Sectors S^z in {sorted(unchecked)} exceeded the exact-check dimension limit ({max_check_dim:,d}) "
                f"and were not verified; in hz={self.hz:.4f}, the global ground state may lie in an unchecked S^z sector."
            )

        # Fix V16-42 / V16-44 / V18-24: when all S^z sectors are known, determine the true
        # lowest excitation gap above e_ref_target from ALL S^z sectors (including |m - sz0| >= 2
        # and open-chain S^z = 1 excitations regardless of phase label).
        if obs.get("gap") is not None or (
            obs.get("sector_dimension") == 1 and "intra_sector_gap" in obs
        ):
            if (len(self._pieces()) > 1 or n_act == 1) and not (unchecked and abs(self.hz) > 1e-14):
                obs["gap"], obs["haldane_gap"] = self._gaps_of_pieces(chi_max=int(obs.get("chi_max") or 32), seed=seed)
                if sz0 != 0:
                    obs["haldane_gap"] = obs["gap"]
            elif not unchecked:
                if is_mps and obs.get("intra_sector_gap") is None and self.trinomial_sector_dim(n_act, abs(sz0)) <= max_check_dim:
                    # The MPS run gives one state per sector; the second level of its own sector can be the lowest
                    # excitation (S^z = 0 member of the edge triplet for D < 0).
                    sol_in = self._solve_bipartite_sector_lanczos(sz0, compute_intra_gap=True, seed=seed + 311)
                    if sol_in["first_excited_intra"] is not None:
                        obs["intra_sector_gap"] = max(0.0, float(sol_in["first_excited_intra"]) - float(sol_in["energy"]))
                all_ex: List[float] = [
                    float(levels[m] - e_ref_target) for m in levels if m != sz0
                ]
                if obs.get("intra_sector_gap") is not None:
                    all_ex.append(float(obs["intra_sector_gap"]))
                deg_tol = DEGENERATE * max(1.0, abs(e_ref_target))
                # Of a sector that holds a ground state as well, the next level counts. Without a field and `D` the sector S^z = 0
                # contains a state of every multiplet, and otherwise the levels of S^z = -m are those of S^z = m.
                shared = {0} if abs(self.hz) + abs(self.D) < 1.0e-14 else {abs(m) for m in levels if levels[m] - e_ref_target <= deg_tol}
                for m in sorted(shared - ({abs(sz0)} if (obs.get("intra_sector_gap") or 0.0) > deg_tol else set())):
                    sol_m = self._solve_bipartite_sector_lanczos(m, compute_intra_gap=True, seed=seed + 419 + m)
                    if sol_m["next_level_intra"] is not None:
                        all_ex.append(float(sol_m["next_level_intra"]) - float(sol_m["energy"]))
                pos_ex = [g for g in all_ex if g > deg_tol]
                if not pos_ex or any(math.isnan(g) for g in all_ex):  # no level above the ground energy, or not known
                    obs["gap"] = None
                else:
                    obs["gap"] = float(min(pos_ex))
                # `haldane_gap` of an open chain without a field stays the bulk gap E0(2) - min(E0(0), E0(1));
                # only in the large-D phase (no edge spins) is it the lowest excitation itself.
                phase_now = obs.get("phase_diagnosis") or self._classify_spin1_regime(obs)
                if all_ex and (
                    abs(self.hz) > 1e-14
                    or not self.has_open_ends
                    or sz0 != 0
                    or phase_now == "trivial_large_d_or_polarized"
                ):
                    obs["haldane_gap"] = obs["gap"]
            elif abs(self.hz) > 1e-14:
                obs["gap"] = None
                obs["haldane_gap"] = None

    def _gaps_of_pieces(self, *, chi_max: int, seed: int) -> Tuple[float | None, float | None]:
        """
        `gap` and `haldane_gap` of a chain that removed sites cut into pieces: the smallest ones of the pieces, because a level of
        the whole is a sum of their levels. `None` if that of a piece is not known, or if there is no level above the ground energy.
        """
        first: List[float | None] = []
        bulk: List[float | None] = []
        for length in sorted({len(piece) for piece in self._pieces()}):
            if length == 1:  # a free spin, which has no bulk
                levels = np.linalg.eigvalsh(self.onsite_operator_3x3())
                first += [min(float(e - levels[0]) for e in levels if e - levels[0] > DEGENERATE)] if levels[-1] - levels[0] > DEGENERATE else []
                continue
            piece = Spin1HaldaneChain(length, bc="open", J=self.J, beta_bq=self.beta_bq, D=self.D, hz=self.hz, sz_target=0)
            for _ in range(2):  # in a field the second time in the sector of the lowest level
                if self.trinomial_sector_dim(length, 0) <= 220_000:
                    res = piece.exact_sector_ed(seed=seed)
                else:
                    res = run_spin1_mps(piece, chi_max=chi_max, compute_gap=True, compute_variance=False, seed=seed)
                if not res.get("ground_state_missed") or res.get("lowest_sz_sector") is None:
                    break
                piece.sz_target = int(res["lowest_sz_sector"])
            first.append(res["gap"])
            bulk.append(res["haldane_gap"])
        gap = None if None in first else min(first, default=None)
        return gap, (None if not bulk or None in bulk else min(bulk))

    def exact_aklt_observables(self) -> Dict[str, Any]:
        """Evaluates exact observables on the analytical `chi = 2` (`OBC`) / `chi = 4` (`PBC`) AKLT MPS."""
        if not self.is_aklt_point:
            raise ValueError(
                "Analytical AKLT MPS applies only at beta_bq = 1/3, D = 0, hz = 0, hx = 0, J > 0."
            )
        if abs(int(self.sz_target or 0)) > (0 if self.periodic else 1):
            raise ValueError("The AKLT ground states have |S^z| <= 1 (open chain) or S^z = 0 (ring); use the ED or MPS solver.")
        t0 = time.perf_counter()
        mpo_phys = self.build_mpo()
        edge_sec = 0 if (self.periodic or self.sz_target == 0) else (1 if self.sz_target > 0 else -1)
        mps = aklt_exact_mps_tensors(self.n_sites, bc=self.bc, edge_sz_sector=edge_sec)
        e_phys = mpo_phys.expectation(mps)
        var_phys = max(0.0, mpo_phys.expectation_squared(mps) - e_phys * e_phys)
        obs = self.evaluate_mps_observables(mps)
        spec0 = [float(x) for x in mps_schmidt_spectrum_at_cut(mps, cut=self.n_sites // 2)[:12]]
        p_pos = np.asarray([x for x in spec0 if x > 1e-16], dtype=np.float64)
        s_half = float(-np.sum(p_pos * np.log(p_pos)))

        spt_spec_sz1: List[float] | None = None
        edge_sz_profile: List[float] | None = None
        edge_spin_l_sz1: float | None = None
        edge_spin_r_sz1: float | None = None
        doublet_split = _spt_doublet_splitting_from_spectrum(spec0)
        if not self.periodic:
            mps_sz1 = aklt_exact_mps_tensors(self.n_sites, bc="open", edge_sz_sector=1)
            obs1 = self.evaluate_mps_observables(mps_sz1)
            edge_sz_profile = obs1["local_sz"]
            edge_spin_l_sz1 = float(obs1["edge_spin_left"])
            edge_spin_r_sz1 = float(obs1["edge_spin_right"])
            spt_spec_sz1 = [float(x) for x in mps_schmidt_spectrum_at_cut(mps_sz1, cut=self.n_sites // 2)[:12]]
            if self.n_sites % 2 == 0:
                doublet_split = _spt_doublet_splitting_from_spectrum(spt_spec_sz1)

        e_exact = -(2.0 / 3.0) * self.J * float(len(self.bonds()))
        n_act = max(1, self.n_sites - len(self.vacancy_sites))
        res: Dict[str, Any] = {
            "family": "spin1_haldane_chain",
            "local_dim": 3,
            "num_sites": self.n_sites,
            "bc": self.bc,
            "energy": e_phys,
            "energy_per_spin": e_phys / float(n_act),
            "energy_per_bond": e_phys / float(len(self.bonds())),
            "energy_variance": var_phys,
            "gap": None,
            "haldane_gap": None,
            "edge_triplet_splitting": 0.0 if not self.periodic else None,
            "half_cut_entropy": s_half,
            "entanglement_spectrum": spec0,
            "spt_entanglement_spectrum_sz1": spt_spec_sz1,
            "spt_entanglement_doublet_splitting": doublet_split,
            "aklt_exact_energy_abs_error": abs(e_phys - e_exact),
            "aklt_exact_mps_fidelity": 1.0,
            "max_bond_dim_used": max(max(int(t.shape[0]), int(t.shape[2])) for t in mps),
            **obs,
        }
        if edge_sz_profile is not None:
            res["edge_polarized_sz_profile"] = edge_sz_profile
            res["edge_spin_left_polarized"] = edge_spin_l_sz1
            res["edge_spin_right_polarized"] = edge_spin_r_sz1
        res["phase_diagnosis"] = "haldane_spt_aklt_point"
        res["elapsed_s"] = time.perf_counter() - t0
        return res

    def _build_dmrg_seed_mps_list(self, sz_sec: int | None) -> List[List[np.ndarray]]:
        """Builds physically informed AKLT-VBS, Neel, and Large-D seed MPS candidates."""
        seeds: List[List[np.ndarray]] = []
        # 1. AKLT VBS seed in matching edge sector (only when no site vacancies pin m = 0)
        edge_sec = 0 if (self.periodic or sz_sec is None or sz_sec == 0) else (1 if sz_sec > 0 else -1)
        if not self.vacancy_sites and (sz_sec is None or abs(sz_sec) <= 1):
            seeds.append(aklt_exact_mps_tensors(self.n_sites, bc=self.bc, edge_sz_sector=edge_sec))
        # 2. Product state in target S_tot^z sector (Neel |+1, -1, +1, -1...> or Large-D |0, 0, ...>)
        vac_set = set(self.vacancy_sites)
        act_sites = [i for i in range(self.n_sites) if i not in vac_set]
        prod_states = [1 for _ in range(self.n_sites)]  # all |0> (Sz = 0)
        if sz_sec is None or sz_sec == 0:
            neel = [1 for _ in range(self.n_sites)]
            for k_idx, s_i in enumerate(act_sites):
                neel[s_i] = 0 if (k_idx % 2 == 0) else 2
            if len(act_sites) % 2 == 1 and act_sites:
                neel[act_sites[-1]] = 1
            for cfg in (prod_states, neel):
                t_list = []
                for s_idx in cfg:
                    v = np.zeros((1, 3, 1), dtype=np.complex128)
                    v[0, s_idx, 0] = 1.0
                    t_list.append(v)
                seeds.append(t_list)
        else:
            rem = int(sz_sec)
            cfg = [1 for _ in range(self.n_sites)]
            for i in act_sites:
                if rem > 0:
                    cfg[i] = 0
                    rem -= 1
                elif rem < 0:
                    cfg[i] = 2
                    rem += 1
            t_list = []
            for s_idx in cfg:
                v = np.zeros((1, 3, 1), dtype=np.complex128)
                v[0, s_idx, 0] = 1.0
                t_list.append(v)
            seeds.append(t_list)
        return seeds

    def _start_states(self, sz_sec: int | None, penalty: float, *, chi_max: int, seed: int) -> List[List[np.ndarray]]:
        """
        The start states of a run in the sector `sz_sec`. The parts of a chain without exchange between them each conserve their S^z, which the sweeps
        then cannot change. For them one more start state: short runs with a weak extra exchange between neighbouring parts, which is taken down to zero.
        """
        seeds = self._build_dmrg_seed_mps_list(sz_sec)
        links = links_between_groups(self._pieces())
        if links and sz_sec is not None:
            largest = max(abs(self.J), abs(self.J * self.beta_bq), abs(self.D), abs(self.hz))
            starts: List[List[np.ndarray]] = []  # first a random state
            for x in EXTRA_HOPPING:
                mpo = self.build_mpo(u1_penalty_weight=penalty, sz_sector=sz_sec, links=[(i, j, x * largest) for i, j in links])
                run = run_local_dmrg_mps(
                    mpo, chi_max=min(int(chi_max), 16), n_sweeps=3, seed_tensors_list=starts, n_random_trials=0, compute_variance=False, seed=seed
                )
                starts = [run["mps_tensors"]]
            seeds.append(with_sites(starts[0], self.vacancy_sites, state=1))  # the removed sites again, in the state m = 0
        return seeds

    def _classify_spin1_regime(self, obs: Mapping[str, Any]) -> str:
        if self.beta_bq == 0.0 and self.J > 0.0 and self.D > 0.97 * self.J:
            # Large-D side of the transition of the uniform chain: the string order of a short chain is still sizable there
            return "trivial_large_d_or_polarized"
        o_str = float(obs.get("string_order_bulk", 0.0))
        stag_zz = float(obs.get("staggered_zz_bulk", 0.0))
        aklt_err = obs.get("aklt_exact_energy_abs_error")
        if aklt_err is not None and float(aklt_err) < 1e-8:
            return "haldane_spt_aklt_point"
        if stag_zz > 0.38 and stag_zz >= 0.75 * max(1e-12, o_str):
            return "ising_neel_afm"
        if o_str > 0.035:
            return "haldane_spt"
        return "trivial_large_d_or_polarized"


def run_spin1_mps(
    model: Spin1HaldaneChain,
    *,
    chi_max: int = 32,
    n_sweeps: int = 10,
    n_trials: int = 2,
    compute_gap: bool = False,
    compute_variance: bool = True,
    u1_penalty_weight: float = 20.0,
    _compare_sectors: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Runs 2-site DMRG / MPS on `Spin1HaldaneChain` (`d = 3`, `L <= 64`) with exact FSA MPO
    `<H^2> - <H>^2` variance certificate, string order `O_str^z`, SPT entanglement spectrum,
    optional multi-sector gap (`S_tot^z = 0, 1, 2`), and automatic AKLT fidelity check at `beta_bq = 1/3`.
    """
    t0 = time.perf_counter()
    mpo_phys = model.build_mpo()
    bw_ub = (
        2.0
        * float(model.n_sites)
        * (
            abs(model.J) * (2.0 + 4.0 * abs(model.beta_bq))
            + abs(model.D)
            + abs(model.hz)
            + abs(model.hx)
            + abs(model.hy)
        )
        + 2.0
    )
    pen_w = (
        max(float(u1_penalty_weight), 1.5 * bw_ub)
        if (model.u1_sz_conserved and float(u1_penalty_weight) > 0.0)
        else 0.0
    )
    mpo_opt0 = model.build_mpo(u1_penalty_weight=pen_w, sz_sector=model.sz_target) if pen_w > 0.0 else mpo_phys
    seeds0 = model._start_states(model.sz_target if model.u1_sz_conserved else None, pen_w, chi_max=chi_max, seed=seed)

    dmrg0 = run_local_dmrg_mps(
        mpo_opt0,
        mpo_phys=mpo_phys,
        chi_max=chi_max,
        n_sweeps=n_sweeps,
        seed_tensors_list=seeds0,
        n_random_trials=max(1, int(n_trials)),
        compute_variance=compute_variance,
        seed=seed,
    )
    mps0 = dmrg0["mps_tensors"]
    obs0 = model.evaluate_mps_observables(mps0)
    e0 = float(dmrg0["energy"])

    haldane_gap: float | None = None
    intra_gap: float | None = None
    edge_splitting: float | None = None
    edge_sz_profile: List[float] | None = None
    edge_spin_l_sz1: float | None = None
    edge_spin_r_sz1: float | None = None
    spt_spec_sz1: List[float] | None = None
    doublet_split = _spt_doublet_splitting_from_spectrum(dmrg0["entanglement_spectrum"])

    if (
        compute_gap
        and model.u1_sz_conserved
        and model.sz_target == 0
        and abs(model.hz) < 1e-14
        and model.n_sites >= 2
    ):
        sec_pen = max(20.0, pen_w, 1.5 * bw_ub)
        mpo_opt1 = model.build_mpo(u1_penalty_weight=sec_pen, sz_sector=1)
        dmrg1 = run_local_dmrg_mps(
            mpo_opt1,
            mpo_phys=mpo_phys,
            chi_max=chi_max,
            n_sweeps=n_sweeps,
            seed_tensors_list=model._start_states(1, sec_pen, chi_max=chi_max, seed=seed),
            n_random_trials=max(1, int(n_trials)),
            compute_variance=False,
            seed=seed + 101,
        )
        e_sz1 = float(dmrg1["energy"])
        if not model.has_open_ends:
            exc_pen = max(40.0, 2.5 * bw_ub, 2.0 * sec_pen)
            mpo_exc0 = model.build_mpo(u1_penalty_weight=exc_pen, sz_sector=0)
            exc_seeds = list(model._build_dmrg_seed_mps_list(0))
            vac_set = set(model.vacancy_sites)
            act_sites = [i for i in range(model.n_sites) if i not in vac_set]
            if len(act_sites) >= 2:
                rev_neel = [1 for _ in range(model.n_sites)]
                for k_idx, s_i in enumerate(act_sites):
                    rev_neel[s_i] = 2 if (k_idx % 2 == 0) else 0
                if len(act_sites) % 2 == 1:
                    rev_neel[act_sites[-1]] = 1
                pair_exc = [1 for _ in range(model.n_sites)]
                pair_exc[act_sites[0]] = 0
                pair_exc[act_sites[1]] = 2
                for cfg in (rev_neel, pair_exc):
                    t_list = []
                    for s_idx in cfg:
                        v = np.zeros((1, 3, 1), dtype=np.complex128)
                        v[0, s_idx, 0] = 1.0
                        t_list.append(v)
                    exc_seeds.append(t_list)
            dmrg_exc0 = run_local_dmrg_mps(
                mpo_exc0,
                mpo_phys=mpo_phys,
                chi_max=chi_max,
                n_sweeps=max(int(n_sweeps), 12),
                seed_tensors_list=exc_seeds,
                n_random_trials=max(2, int(n_trials)),
                compute_variance=False,
                seed=seed + 307,
                ortho_mps=mps0,
                ortho_weight=exc_pen,
            )
            mps1_sz0 = dmrg_exc0["mps_tensors"]
            ov01 = mps_inner_product(mps0, mps1_sz0)
            nrm_sq = 1.0 - abs(ov01) ** 2
            if nrm_sq > 1e-8:
                h11 = float(dmrg_exc0["energy"])
                h01 = mpo_matrix_element(mpo_phys, mps0, mps1_sz0)
                e1_tilde = (h11 - 2.0 * float(np.real(np.conj(ov01) * h01)) + (abs(ov01) ** 2) * e0) / nrm_sq
                h01_ortho = (h01 - ov01 * e0) / math.sqrt(nrm_sq)
                h_sub = np.array([[e0, h01_ortho], [np.conj(h01_ortho), e1_tilde]], dtype=np.complex128)
                ev2 = np.linalg.eigvalsh(0.5 * (h_sub + h_sub.conj().T))
                e1_sz0 = float(ev2[1])
                intra_gap = max(0.0, e1_sz0 - e0)
                haldane_gap = float(min(e_sz1 - e0, intra_gap))
            else:
                haldane_gap = float(e_sz1 - e0)
        else:
            edge_splitting = abs(e_sz1 - e0)
            obs1 = model.evaluate_mps_observables(dmrg1["mps_tensors"])
            edge_sz_profile = obs1["local_sz"]
            edge_spin_l_sz1 = float(obs1["edge_spin_left"])
            edge_spin_r_sz1 = float(obs1["edge_spin_right"])
            spt_spec_sz1 = dmrg1["entanglement_spectrum"]
            if (model.n_sites - len(model.vacancy_sites)) % 2 == 0:
                doublet_split = _spt_doublet_splitting_from_spectrum(spt_spec_sz1)
            if (model.n_sites - len(model.vacancy_sites)) >= 2:
                mpo_opt2 = model.build_mpo(u1_penalty_weight=sec_pen, sz_sector=2)
                dmrg2 = run_local_dmrg_mps(
                    mpo_opt2,
                    mpo_phys=mpo_phys,
                    chi_max=chi_max,
                    n_sweeps=n_sweeps,
                    seed_tensors_list=model._start_states(2, sec_pen, chi_max=chi_max, seed=seed),
                    n_random_trials=max(1, int(n_trials)),
                    compute_variance=False,
                    seed=seed + 203,
                )
                haldane_gap = float(dmrg2["energy"]) - min(e0, e_sz1)

    aklt_e_diff: float | None = None
    aklt_fidelity: float | None = None
    if model.is_aklt_coupling:
        e_aklt_exact = -(2.0 / 3.0) * model.J * float(len(model.bonds()))
        aklt_e_diff = abs(e0 - e_aklt_exact)
        if model.is_aklt_point and (model.periodic or (model.u1_sz_conserved and model.sz_target in (+1, -1))):
            edge_sec = 0 if model.periodic else model.sz_target
            aklt_ref = aklt_exact_mps_tensors(model.n_sites, bc=model.bc, edge_sz_sector=edge_sec)
            ov = abs(mps_inner_product(aklt_ref, mps0))
            aklt_fidelity = float(min(1.0, ov * ov))

    n_act = max(1, model.n_sites - len(model.vacancy_sites))
    res: Dict[str, Any] = {
        "family": "spin1_haldane_chain",
        "local_dim": 3,
        "num_sites": model.n_sites,
        "bc": model.bc,
        "energy": e0,
        "energy_per_spin": e0 / float(n_act),
        "energy_per_bond": e0 / float(max(1, len(model.bonds()))),
        "energy_variance": dmrg0["energy_variance"],
        "gap": haldane_gap,
        "haldane_gap": haldane_gap,
        "intra_sector_gap": intra_gap,
        "edge_triplet_splitting": edge_splitting,
        "half_cut_entropy": float(dmrg0["half_cut_entropy"]),
        "entanglement_spectrum": dmrg0["entanglement_spectrum"],
        "spt_entanglement_spectrum_sz1": spt_spec_sz1,
        "spt_entanglement_doublet_splitting": doublet_split,
        "aklt_exact_energy_abs_error": aklt_e_diff,
        "aklt_exact_mps_fidelity": aklt_fidelity,
        "sweep_energies": dmrg0["sweep_energies"],
        "bond_entropies": dmrg0["bond_entropies"],
        "max_bond_dim_used": int(dmrg0["max_bond_dim_used"]),
        "chi_max": int(dmrg0["chi_max"]),
        "magnetic_moment_total_muB": model.total_moment_muB(obs0.get("local_sz", ())),
        **obs0,
    }
    if edge_sz_profile is not None:
        res["edge_polarized_sz_profile"] = edge_sz_profile
        res["edge_spin_left_polarized"] = edge_spin_l_sz1
        res["edge_spin_right_polarized"] = edge_spin_r_sz1
    res["phase_diagnosis"] = model._classify_spin1_regime(res)
    if _compare_sectors:
        model.compare_with_other_sectors(res, seed=seed)
    res["phase_diagnosis"] = model._classify_spin1_regime(res)
    res["elapsed_s"] = time.perf_counter() - t0
    return res
