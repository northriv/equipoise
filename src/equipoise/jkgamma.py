# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
jkgamma.py — Magnetic-Field Extended Kitaev Honeycomb Model (`J-K-Gamma-J3 + B.g.S`)
and Clifford-Augmented MPS (`CAMPS`) Ground-State & Excitation Response Engine.

Implements the spin-1/2 (`S^alpha = sigma^alpha / 2`) honeycomb Hamiltonian:

    H = sum_{<ij>_gamma} [ J S_i . S_j + K S_i^gamma S_j^gamma
                           + Gamma (S_i^alpha S_j^beta + S_i^beta S_j^alpha) ]
        + J3 sum_{<ij>_3} S_i . S_j
        - mu_B sum_i B . (g_i S_i)

with:
  - Arbitrary magnetic-field vector `B` (in cubic spin axes `(x, y, z)` or honeycomb
    crystallographic axes `(a || [11-2], b || [-110], c* || [111])`) and uniaxial or
    general `3 x 3` `g`-tensor `g_i`,
  - Deduplicated rank-1 `PauliSumTable` representation (`M <= 15 P`, zero MPO bond-dimension
    blowup under arbitrary non-local Clifford transformations `C^dag H C`) and exact
    commuting-pair `H^2` table for machine-precision energy variance `sigma_H^2 = <H^2> - <H>^2`,
  - Sublattice-resolved Néel (`q = 0` staggered) and 3-domain `M`-point zigzag magnetic
    structure factors alongside literal Euclidean `S(q)`, plaquette flux `<W_p>` and
    flux-flux correlations `<W_p W_{p'}>`,
  - Exact (`P <= 10` fast Pauli transfer) and 2D-ergodic MPS Pauli-Markov (`P > 10`)
    2nd Stabilizer Rényi Entropy (`M_2`, Clifford-invariant non-stabilizerness / magic),
  - Deflated 2-pass `2^P` Lanczos exact diagonalization (`E_0, E_1, Delta = E_1 - E_0`) and
    continued-fraction dynamical spin structure factor `S(q, omega; B)` (`P <= 18`),
  - 3-mode CAMPS comparison (`"mps"`, `"camps_id"`, `"camps_flux"`), penalty-projected
    variational first-excited gap `Delta_CAMPS`, and bidirectional adiabatic field scanning.
"""

from __future__ import annotations

import math
import time
import tracemalloc
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .camps import (
    CliffordAugmentedMPS,
    CliffordGate,
    PauliSumTable,
    _lanczos_2site,
    build_stabilizer_disentangler,
)

# Orthonormal right-handed crystallographic basis columns [a_hat, b_hat, c*_hat] in Kitaev cubic (x, y, z) coordinates:
#   a_hat  = [1, 1, -2] / sqrt(6)   (in-plane zigzag-chain axis, perpendicular to z-bond)
#   b_hat  = [-1, 1, 0] / sqrt(2)   (in-plane armchair axis, parallel to projected z-bond)
#   c*_hat = [1, 1, 1]  / sqrt(3)   (out-of-plane honeycomb normal)
CRYST_TO_CUBIC_MATRIX = np.array(
    [
        [1.0 / math.sqrt(6.0), -1.0 / math.sqrt(2.0), 1.0 / math.sqrt(3.0)],
        [1.0 / math.sqrt(6.0), 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(3.0)],
        [-2.0 / math.sqrt(6.0), 0.0, 1.0 / math.sqrt(3.0)],
    ],
    dtype=np.float64,
)

# 16-entry single-qubit Pauli multiplication phase exponent LUT g(c1, c2) in {-1, 0, +1}
# where code c = x | (z << 1): 0=I, 1=X, 2=Z, 3=Y, and sigma^{c1} sigma^{c2} = i^{g(c1,c2)} sigma^{c1 ^ c2}.
_PAULI_MUL_G = np.array(
    [
        [0, 0, 0, 0],   # I * (I, X, Z, Y)
        [0, 0, -1, 1],  # X * (I, X, Z->-iY, Y->+iZ)
        [0, 1, 0, -1],  # Z * (I, X->+iY, Z, Y->-iX)
        [0, -1, 1, 0],  # Y * (I, X->-iZ, Z->+iX, Y)
    ],
    dtype=np.int8,
)


def uniaxial_g_tensor_cubic(g_ab: float = 2.0, g_c: float = 2.0) -> np.ndarray:
    """
    Constructs the `3 x 3` `g`-tensor in Kitaev cubic spin coordinates `(x, y, z)`
    from in-plane `g_ab` and out-of-plane (`c* || [111]`) `g_c`:
        `g_cubic = R @ diag(g_ab, g_ab, g_c) @ R^T`.
    """
    g_diag = np.diag([float(g_ab), float(g_ab), float(g_c)])
    return CRYST_TO_CUBIC_MATRIX @ g_diag @ CRYST_TO_CUBIC_MATRIX.T


def field_cryst_to_cubic(b_mag: float, theta_deg: float = 0.0, phi_deg: float = 0.0) -> Tuple[float, float, float]:
    """
    Converts spherical magnetic-field coordinates `(B, theta_deg, phi_deg)` in the honeycomb
    crystallographic frame (`theta = 0` along `c* || [111]`; `theta = 90, phi = 0` along
    `a || [11-2]`; `theta = 90, phi = 90` along `b || [-110]`) into cubic `(Bx, By, Bz)`.
    """
    th = math.radians(float(theta_deg))
    ph = math.radians(float(phi_deg))
    b_cryst = float(b_mag) * np.array(
        [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)],
        dtype=np.float64,
    )
    b_cub = CRYST_TO_CUBIC_MATRIX @ b_cryst
    return (float(b_cub[0]), float(b_cub[1]), float(b_cub[2]))


def deduplicate_pauli_terms(
    num_qubits: int, terms: Sequence[Tuple[float, Sequence[Tuple[int, str]]]], tol: float = 1e-15
) -> PauliSumTable:
    """Merges duplicate Hermitian Pauli strings by summing their real coefficients."""
    p = int(num_qubits)
    accum: Dict[Tuple[Tuple[int, str], ...], float] = {}
    for coeff, ops in terms:
        c = float(coeff)
        if abs(c) <= tol:
            continue
        # Canonicalize single-string ops (assuming distinct sites per term)
        key = tuple(sorted((int(q), str(ch).lower()) for q, ch in ops if str(ch).lower() != "i"))
        accum[key] = accum.get(key, 0.0) + c
    merged: List[Tuple[float, List[Tuple[int, str]]]] = [
        (val, list(key)) for key, val in accum.items() if abs(val) > tol
    ]
    return PauliSumTable.from_terms(p, merged)


def build_pauli_table_squared(h_tab: PauliSumTable, tol: float = 1e-15) -> Tuple[float, PauliSumTable]:
    """
    Computes the exact Hermitian operator square `H^2 = const_shift * I + H2_offdiag`
    of a Hermitian `PauliSumTable` `H = sum_m c_m P_m`:
      - Diagonal terms contribute `sum_m c_m^2 * I`,
      - Anti-commuting pairs `{P_m, P_n} = 0` cancel identically (`c_m c_n (P_m P_n + P_n P_m) = 0`),
      - Commuting pairs `[P_m, P_n] = 0` satisfy `P_m P_n = +/- P_{mn}` and are deduplicated by bitstring.
    """
    p = h_tab.num_qubits
    m = h_tab.num_terms
    if m == 0:
        return 0.0, PauliSumTable.from_terms(p, [])
    sw = h_tab.signed_weights()
    const_shift = float(np.sum(sw * sw))
    codes = (h_tab.x_bits.astype(np.int8) | (h_tab.z_bits.astype(np.int8) << 1))  # (M, P)

    accum: Dict[bytes, Tuple[np.ndarray, np.ndarray, float]] = {}
    for i in range(m):
        ci = sw[i]
        if abs(ci) <= tol:
            continue
        code_i = codes[i]
        g_mat = _PAULI_MUL_G[code_i[None, :], codes[i + 1 :]]  # (M-1-i, P)
        g_sum = np.sum(g_mat, axis=1) & 3
        comm_rel = np.flatnonzero((g_sum & 1) == 0)
        for rel in comm_rel:
            j = i + 1 + int(rel)
            cj = sw[j]
            if abs(cj) <= tol:
                continue
            sgn = -1.0 if g_sum[rel] == 2 else 1.0
            val = 2.0 * ci * cj * sgn
            xb = h_tab.x_bits[i] ^ h_tab.x_bits[j]
            zb = h_tab.z_bits[i] ^ h_tab.z_bits[j]
            if not (np.any(xb) or np.any(zb)):
                const_shift += val
                continue
            key = xb.tobytes() + zb.tobytes()
            if key in accum:
                px, pz, pv = accum[key]
                accum[key] = (px, pz, pv + val)
            else:
                accum[key] = (xb, zb, val)

    rows_x: List[np.ndarray] = []
    rows_z: List[np.ndarray] = []
    signs: List[int] = []
    weights: List[float] = []
    for xb, zb, val in accum.values():
        if abs(val) > tol:
            rows_x.append(xb)
            rows_z.append(zb)
            signs.append(1 if val < 0.0 else 0)
            weights.append(abs(val))
    if not rows_x:
        return const_shift, PauliSumTable.from_terms(p, [])
    return const_shift, PauliSumTable(
        p,
        np.vstack(rows_x).astype(np.uint8),
        np.vstack(rows_z).astype(np.uint8),
        np.array(signs, dtype=np.uint8),
        np.array(weights, dtype=np.float64),
    )


def stabilizer_renyi_entropy_exact_statevector(psi: np.ndarray, num_qubits: int) -> float:
    """
    Exact 2nd Stabilizer Rényi Entropy `M_2(|psi>) = -ln(2^{-P} sum_{P_a} <psi|P_a|psi>^4)`
    in `O(P * 4^P)` time via fast tensorized 1-qubit Pauli transfer (`P <= 11`).
    """
    p = int(num_qubits)
    if p > 11:
        raise ValueError(f"Exact O(P * 4^P) SRE supports num_qubits <= 11 (got {p})")
    vec = np.asarray(psi, dtype=np.complex128).reshape(-1)
    vec = vec / np.linalg.norm(vec)
    # Build density matrix rho[s_0..s_{P-1}, t_0..t_{P-1}] -> interleave axes into (4, 4, ..., 4)
    rho = np.outer(vec, vec.conj()).reshape((2,) * (2 * p))
    perm: List[int] = []
    for q in range(p):
        perm.extend([q, p + q])
    tensor = np.transpose(rho, perm).reshape((4,) * p)
    # 1-qubit trace map: (rho_00, rho_01, rho_10, rho_11) -> (Tr(rho I), Tr(rho X), Tr(rho Y), Tr(rho Z))
    t1 = np.array(
        [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 1.0j, -1.0j, 0.0],
            [1.0, 0.0, 0.0, -1.0],
        ],
        dtype=np.complex128,
    )
    for ax in range(p):
        tensor = np.tensordot(t1, tensor, axes=([1], [ax]))
        tensor = np.moveaxis(tensor, 0, ax)
    exp_vals = np.real(tensor).reshape(-1)
    m2_arg = float(np.sum(exp_vals ** 4)) / float(1 << p)
    return float(max(0.0, -math.log(max(m2_arg, 1e-300))))


def stabilizer_renyi_entropy_mps_markov(
    tensors: Sequence[np.ndarray],
    *,
    bond_pairs: Sequence[Tuple[int, int]] = (),
    n_therm: int = 0,
    n_samples: int = 2048,
    seed: int = 42,
) -> float:
    """
    Computes the Clifford-invariant 2nd Stabilizer Rényi Entropy `M_2(C |Phi_MPS>) == M_2(|Phi_MPS>)`
    via Identity-Stratified Exact Zero-Bias (`TV = 0`, i.i.d.) Right-Canonical Perfect Pauli Sampling
    [Lami & Collura, Phys. Rev. Lett. 131, 180401 (2023)] in `O(P * chi^3)` per sample:
      - Right-canonicalizes and normalizes `tensors` at entry (100% scale-invariant),
      - Exploits `0.5 * sum_{c in {I,X,Z,Y}} ||L_{q+1}(..., c)||_F^2 == ||L_q(...)||_F^2` to draw
        exact i.i.d. Pauli strings without burn-in (`n_therm` ignored) or multi-site ergodicity traps,
      - Analytically stratifies out the deterministic identity string `I^{otimes P}` (`2^{-P}`).
    """
    del bond_pairs, n_therm
    p = len(tensors)
    if p == 0:
        return 0.0

    # 1. Right-canonicalize and normalize input MPS so sum_s B_s B_s^dag = I_{chi_q} and <Phi|Phi> = 1
    rc = [np.asarray(t, dtype=np.complex128).copy() for t in tensors]
    for q in range(p - 1, 0, -1):
        dl, _, dr = rc[q].shape
        u, sv, vh = np.linalg.svd(rc[q].reshape(dl, 2 * dr), full_matrices=False)
        rk = max(1, len(sv))
        rc[q] = vh[:rk].reshape(rk, 2, dr)
        rc[q - 1] = np.tensordot(rc[q - 1], u[:, :rk] * sv[None, :rk], axes=([2], [0]))
    norm0 = float(np.linalg.norm(rc[0]))
    if norm0 <= 1e-30:
        raise ValueError("MPS state must have non-zero norm")
    rc[0] /= norm0

    total_samples = max(1, int(n_samples))
    rng = np.random.default_rng(seed)
    chunk_max = 256
    sq_non_id_sum = 0.0
    done = 0

    while done < total_samples:
        b_sz = min(chunk_max, total_samples - done)
        l_batch = np.ones((b_sz, 1, 1), dtype=np.complex128)
        still_id = np.ones(b_sz, dtype=bool)

        for q in range(p):
            ten = rc[q]
            b0 = ten[:, 0, :]
            b1 = ten[:, 1, :]
            b0h = b0.conj().T
            b1h = b1.conj().T

            t0 = l_batch @ b0
            t1 = l_batch @ b1
            a00 = b0h[None, :, :] @ t0
            a11 = b1h[None, :, :] @ t1
            a01 = b0h[None, :, :] @ t1
            a10 = b1h[None, :, :] @ t0

            cands = np.stack(
                [a00 + a11, a01 + a10, a00 - a11, 1.0j * (a10 - a01)],
                axis=1,
            )
            wts = 0.5 * np.sum((cands.real ** 2) + (cands.imag ** 2), axis=(2, 3))
            # Condition on P_a != I^{otimes P} with zero rejection
            atom_id = 2.0 ** (-(p - q))
            wts[still_id, 0] = np.maximum(0.0, wts[still_id, 0] - atom_id)

            w_sum = np.sum(wts, axis=1, keepdims=True)
            probs = wts / np.maximum(w_sum, 1e-300)
            cdf = np.cumsum(probs, axis=1)
            u_draw = rng.random((b_sz, 1))
            picks = np.clip(np.sum(u_draw > cdf, axis=1), 0, 3)

            l_batch = cands[np.arange(b_sz), picks]
            still_id &= (picks == 0)

        sq_chunk = (l_batch[:, 0, 0].real ** 2) + (l_batch[:, 0, 0].imag ** 2)
        sq_non_id_sum += float(np.sum(sq_chunk))
        done += b_sz

    p_id = 2.0 ** (-p)
    xi_est = p_id + (1.0 - p_id) * (sq_non_id_sum / float(total_samples))
    return float(max(0.0, -math.log(max(xi_est, 1e-300))))


stabilizer_renyi_entropy_mps_perfect = stabilizer_renyi_entropy_mps_markov


class JKGammaJ3Honeycomb:
    r"""
    Spin-1/2 (`S^alpha = sigma^alpha / 2`) extended Kitaev honeycomb model in an external
    magnetic field:

        H = sum_{<ij>_gamma} [ J S_i . S_j + K S_i^gamma S_j^gamma
                               + Gamma (S_i^alpha S_j^beta + S_i^beta S_j^alpha) ]
            + J3 sum_{<ij>_3} S_i . S_j
            - mu_B sum_i B . (g_i S_i)

    Supports arbitrary `K`, `J`, `Gamma`, `J3` (positive or negative, with `K > 0` as the
    antiferromagnetic Kitaev reference), arbitrary `B = (Bx, By, Bz)` in cubic spin axes
    (or via `field_cryst_to_cubic`), and uniform `(3, 3)` or site-resolved `(P, 3, 3)` `g_tensor`.
    """

    # Honeycomb Euclidean geometry (NN bond length = 1):
    #   delta_z = (0, 1), delta_x = (-sqrt(3)/2, -1/2), delta_y = (+sqrt(3)/2, -1/2)
    #   a1 = delta_x - delta_z = (-sqrt(3)/2, -3/2), a2 = delta_y - delta_z = (+sqrt(3)/2, -3/2)
    A1_VEC = np.array([-0.5 * math.sqrt(3.0), -1.5], dtype=np.float64)
    A2_VEC = np.array([0.5 * math.sqrt(3.0), -1.5], dtype=np.float64)
    DELTA_Z_VEC = np.array([0.0, 1.0], dtype=np.float64)

    # Reciprocal Bravais basis b1, b2 satisfying a_mu . b_nu = 2 pi delta_{mu, nu}:
    #   b1 = 2 pi (-1/sqrt(3), -1/3), b2 = 2 pi (+1/sqrt(3), -1/3)
    B1_RECIP = 2.0 * math.pi * np.array([-1.0 / math.sqrt(3.0), -1.0 / 3.0], dtype=np.float64)
    B2_RECIP = 2.0 * math.pi * np.array([1.0 / math.sqrt(3.0), -1.0 / 3.0], dtype=np.float64)

    def __init__(
        self,
        l1: int = 3,
        l2: int = 3,
        *,
        J: float = 0.0,
        K: float = 1.0,
        Kx: float | None = None,
        Ky: float | None = None,
        Kz: float | None = None,
        Gamma: float = 0.0,
        J3: float = 0.0,
        B_field: Sequence[float] = (0.0, 0.0, 0.0),
        g_tensor: np.ndarray | None = None,
        mu_b: float = 1.0,
        bc_x: str = "open",
        bc_y: str = "periodic",
    ):
        if l1 < 2 or l2 < 2:
            raise ValueError("l1 and l2 must each be >= 2")
        if bc_x not in ("periodic", "open") or bc_y not in ("periodic", "open"):
            raise ValueError("bc_x and bc_y must be 'periodic' or 'open'")
        if len(B_field) != 3:
            raise ValueError("B_field must have 3 components (Bx, By, Bz)")

        self.l1 = int(l1)
        self.l2 = int(l2)
        self.P = 2 * self.l1 * self.l2
        self.J = float(J)
        self.K = float(K)
        self.Kx = float(K if Kx is None else Kx)
        self.Ky = float(K if Ky is None else Ky)
        self.Kz = float(K if Kz is None else Kz)
        self.Gamma = float(Gamma)
        self.J3 = float(J3)
        self.B_field = np.asarray(B_field, dtype=np.float64).reshape(3)
        self.mu_b = float(mu_b)
        self.bc_x = bc_x
        self.bc_y = bc_y

        self.g_tensor_given = g_tensor is not None  # else magnetic moments use 2 as for a free electron spin
        if g_tensor is None:
            self.g_tensors = np.broadcast_to(np.eye(3, dtype=np.float64), (self.P, 3, 3)).copy()
        else:
            gt = np.asarray(g_tensor, dtype=np.float64)
            if gt.shape == (3, 3):
                self.g_tensors = np.broadcast_to(gt, (self.P, 3, 3)).copy()
            elif gt.shape == (self.P, 3, 3):
                self.g_tensors = gt.copy()
            else:
                raise ValueError("g_tensor must have shape (3, 3) or (P, 3, 3)")

        # Effective site-resolved Zeeman coupling h_eff_i = mu_B * (g_i^T B) such that
        # -mu_B B . (g_i S_i) = -h_eff_i . S_i = -0.5 * h_eff_i . sigma_i
        self.h_eff_sites = self.mu_b * np.einsum("a,iab->ib", self.B_field, self.g_tensors)

        mean_h_pauli = 0.5 * np.mean(self.h_eff_sites, axis=0)
        # Compatibility attributes for CliffordAugmentedMPS warmup scale inspection
        self.jx = -0.25 * self.Kx
        self.jy = -0.25 * self.Ky
        self.jz = -0.25 * self.Kz
        self.hx, self.hy, self.hz = float(mean_h_pauli[0]), float(mean_h_pauli[1]), float(mean_h_pauli[2])
        non_k_scale = abs(self.J) + abs(self.Gamma) + abs(self.J3)
        self.allow_lieb_warmup = non_k_scale <= 0.20 * max(abs(self.K), 1e-12)

        # Nearest-neighbor bonds: (a, b, flavor)
        self.nn_bonds: List[Tuple[int, int, str]] = []
        for r1 in range(self.l1):
            for r2 in range(self.l2):
                a = self.site_index(r1, r2, 0)
                if self.bc_x == "periodic" or (r1 + 1 < self.l1):
                    self.nn_bonds.append((a, self.site_index(r1 + 1, r2, 1), "x"))
                if self.bc_y == "periodic" or (r2 + 1 < self.l2):
                    self.nn_bonds.append((a, self.site_index(r1, r2 + 1, 1), "y"))
                self.nn_bonds.append((a, self.site_index(r1, r2, 1), "z"))

        # Third-nearest-neighbor bonds across hexagon diameters:
        #   (+1, +1): opposite to z-bond (delta_r = -2 delta_z, length 2)
        #   (-1, +1): opposite to x-bond (delta_r = -2 delta_x, length 2)
        #   (+1, -1): opposite to y-bond (delta_r = -2 delta_y, length 2)
        self.j3_bonds: List[Tuple[int, int]] = []
        for r1 in range(self.l1):
            for r2 in range(self.l2):
                a = self.site_index(r1, r2, 0)
                for dr1, dr2 in ((1, 1), (-1, 1), (1, -1)):
                    nr1, nr2 = r1 + dr1, r2 + dr2
                    if self.bc_x == "open" and not (0 <= nr1 < self.l1):
                        continue
                    if self.bc_y == "open" and not (0 <= nr2 < self.l2):
                        continue
                    self.j3_bonds.append((a, self.site_index(nr1, nr2, 1)))

        # Closed hexagonal plaquettes W_p = sigma_0^z sigma_1^y sigma_2^x sigma_3^z sigma_4^y sigma_5^x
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

        # Precompute site real-space positions and magnetic pattern signs
        self.positions = np.zeros((self.P, 2), dtype=np.float64)
        self.sign_neel = np.zeros(self.P, dtype=np.float64)
        self.sign_zigzag = np.zeros((3, self.P), dtype=np.float64)  # [0]=x-zz, [1]=y-zz, [2]=z-zz
        self.sign_stripy = np.zeros((3, self.P), dtype=np.float64)  # [0]=x-st, [1]=y-st, [2]=z-st
        for r1 in range(self.l1):
            for r2 in range(self.l2):
                cell_pos = r1 * self.A1_VEC + r2 * self.A2_VEC
                for s in (0, 1):
                    q = self.site_index(r1, r2, s)
                    self.positions[q] = cell_pos + (self.DELTA_Z_VEC if s == 1 else 0.0)
                    sn = 1.0 if s == 0 else -1.0
                    self.sign_neel[q] = sn
                    self.sign_zigzag[0, q] = -1.0 if (r1 & 1) else 1.0
                    self.sign_zigzag[1, q] = -1.0 if (r2 & 1) else 1.0
                    self.sign_zigzag[2, q] = -1.0 if ((r1 + r2 + s) & 1) else 1.0
                    self.sign_stripy[0, q] = sn * self.sign_zigzag[0, q]
                    self.sign_stripy[1, q] = sn * self.sign_zigzag[1, q]
                    self.sign_stripy[2, q] = sn * self.sign_zigzag[2, q]

        self._h_table_cache: PauliSumTable | None = None
        self._h2_cache: Tuple[float, PauliSumTable] | None = None

    def site_index(self, r1: int, r2: int, sublattice: int) -> int:
        return 2 * (((r1 % self.l1) * self.l2) + (r2 % self.l2)) + int(sublattice)

    def all_bond_pairs(self) -> List[Tuple[int, int]]:
        seen = set()
        out: List[Tuple[int, int]] = []
        for a, b, _ in self.nn_bonds:
            pair = (min(a, b), max(a, b))
            if pair not in seen:
                seen.add(pair)
                out.append(pair)
        for a, b in self.j3_bonds:
            pair = (min(a, b), max(a, b))
            if pair not in seen:
                seen.add(pair)
                out.append(pair)
        return out

    def hamiltonian_pauli_table(self) -> PauliSumTable:
        """Constructs the deduplicated `PauliSumTable` (`M <= 15 P` Hermitian Pauli terms)."""
        if self._h_table_cache is not None:
            return self._h_table_cache.copy()

        off_map = {"x": ("y", "z"), "y": ("z", "x"), "z": ("x", "y")}
        terms: List[Tuple[float, List[Tuple[int, str]]]] = []

        k_map = {"x": self.Kx, "y": self.Ky, "z": self.Kz}
        for a, b, gamma in self.nn_bonds:
            alpha, beta = off_map[gamma]
            kg = k_map[gamma]
            if self.J + kg != 0.0:
                terms.append((0.25 * (self.J + kg), [(a, gamma), (b, gamma)]))
            if self.J != 0.0:
                terms.append((0.25 * self.J, [(a, alpha), (b, alpha)]))
                terms.append((0.25 * self.J, [(a, beta), (b, beta)]))
            if self.Gamma != 0.0:
                terms.append((0.25 * self.Gamma, [(a, alpha), (b, beta)]))
                terms.append((0.25 * self.Gamma, [(a, beta), (b, alpha)]))

        if self.J3 != 0.0:
            c3 = 0.25 * self.J3
            for a, b in self.j3_bonds:
                for ch in ("x", "y", "z"):
                    terms.append((c3, [(a, ch), (b, ch)]))

        for q in range(self.P):
            hx, hy, hz = self.h_eff_sites[q]
            if hx != 0.0:
                terms.append((-0.5 * float(hx), [(q, "x")]))
            if hy != 0.0:
                terms.append((-0.5 * float(hy), [(q, "y")]))
            if hz != 0.0:
                terms.append((-0.5 * float(hz), [(q, "z")]))

        self._h_table_cache = deduplicate_pauli_terms(self.P, terms)
        return self._h_table_cache.copy()

    def hamiltonian_squared_pauli_table(self) -> Tuple[float, PauliSumTable]:
        """Returns `(const_shift, H2_offdiag)` such that `H^2 = const_shift * I + H2_offdiag`."""
        if self._h2_cache is None:
            self._h2_cache = build_pauli_table_squared(self.hamiltonian_pauli_table())
        c0, tab = self._h2_cache
        return c0, tab.copy()

    def plaquette_pauli_table(self) -> PauliSumTable:
        return PauliSumTable.from_terms(self.P, [(1.0, ops) for ops in self.plaquettes])

    def plaquette_pair_pauli_table(self) -> Tuple[List[Tuple[int, int]], PauliSumTable]:
        """Builds all `<W_p W_{p'}>` (`p < p'`) product Pauli operators."""
        w_tab = self.plaquette_pauli_table()
        n_p = w_tab.num_terms
        pairs: List[Tuple[int, int]] = []
        if n_p < 2:
            return pairs, PauliSumTable.from_terms(self.P, [])
        codes = (w_tab.x_bits.astype(np.int8) | (w_tab.z_bits.astype(np.int8) << 1))
        rows_x: List[np.ndarray] = []
        rows_z: List[np.ndarray] = []
        signs: List[int] = []
        for p1 in range(n_p):
            for p2 in range(p1 + 1, n_p):
                g_sum = int(np.sum(_PAULI_MUL_G[codes[p1], codes[p2]])) & 3
                if g_sum & 1:
                    raise RuntimeError("Plaquette operators W_p and W_{p'} must commute!")
                sgn = int(w_tab.signs[p1]) ^ int(w_tab.signs[p2]) ^ (1 if g_sum == 2 else 0)
                pairs.append((p1, p2))
                rows_x.append(w_tab.x_bits[p1] ^ w_tab.x_bits[p2])
                rows_z.append(w_tab.z_bits[p1] ^ w_tab.z_bits[p2])
                signs.append(sgn)
        tab = PauliSumTable(
            self.P,
            np.vstack(rows_x).astype(np.uint8),
            np.vstack(rows_z).astype(np.uint8),
            np.array(signs, dtype=np.uint8),
            np.ones(len(pairs), dtype=np.float64),
        )
        return pairs, tab

    def spin_observables_pauli_tables(self) -> Tuple[PauliSumTable, List[Tuple[int, int]], PauliSumTable]:
        """
        Returns `(single_spin_table, ij_pairs, spin_dot_pair_table)` where:
          - `single_spin_table` has `3 P` rows for `S_i^x, S_i^y, S_i^z` (`weight = 0.5`),
          - `spin_dot_pair_table` has `3 * P*(P-1)/2` rows for `S_i^alpha S_j^alpha` (`i < j`, `weight = 0.25`).
        """
        s1_terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        for q in range(self.P):
            for ch in ("x", "y", "z"):
                s1_terms.append((0.5, [(q, ch)]))

        pairs: List[Tuple[int, int]] = []
        s2_terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        for i in range(self.P):
            for j in range(i + 1, self.P):
                pairs.append((i, j))
                for ch in ("x", "y", "z"):
                    s2_terms.append((0.25, [(i, ch), (j, ch)]))
        return (
            PauliSumTable.from_terms(self.P, s1_terms),
            pairs,
            PauliSumTable.from_terms(self.P, s2_terms),
        )

    def summarize_correlations(
        self,
        local_spins: np.ndarray,
        spin_corr: np.ndarray,
        fluxes: np.ndarray,
        flux_corr: np.ndarray,
        *,
        spin_corr_axes: np.ndarray | None = None,
    ) -> Dict[str, object]:
        """Computes Néel, 3-domain zigzag, 3-domain stripy, FM, Euclidean `S(q)`, and flux summaries."""
        s_vec = np.asarray(local_spins, dtype=np.float64).reshape(self.P, 3)
        c_mat = np.asarray(spin_corr, dtype=np.float64).reshape(self.P, self.P)
        c_conn = c_mat - (s_vec @ s_vec.T)

        s_neel = float(self.sign_neel @ c_mat @ self.sign_neel) / self.P
        s_neel_conn = float(self.sign_neel @ c_conn @ self.sign_neel) / self.P

        s_zz = np.array(
            [float(self.sign_zigzag[d] @ c_mat @ self.sign_zigzag[d]) / self.P for d in range(3)],
            dtype=np.float64,
        )
        s_zz_conn = np.array(
            [float(self.sign_zigzag[d] @ c_conn @ self.sign_zigzag[d]) / self.P for d in range(3)],
            dtype=np.float64,
        )
        s_st = np.array(
            [float(self.sign_stripy[d] @ c_mat @ self.sign_stripy[d]) / self.P for d in range(3)],
            dtype=np.float64,
        )
        s_st_conn = np.array(
            [float(self.sign_stripy[d] @ c_conn @ self.sign_stripy[d]) / self.P for d in range(3)],
            dtype=np.float64,
        )
        s_fm = float(np.sum(c_mat)) / self.P
        s_fm_conn = float(np.sum(c_conn)) / self.P
        denom_bragg = float(max(1, self.P - 1))

        zz_star_sq = sum(max(0.0, (float(s_zz[d]) - 0.75) / denom_bragg) for d in range(3))
        st_star_sq = sum(max(0.0, (float(s_st[d]) - 0.75) / denom_bragg) for d in range(3))
        if spin_corr_axes is not None:
            c_ax = np.asarray(spin_corr_axes, dtype=np.float64).reshape(3, self.P, self.P)
            s_zz_locked = sum(
                float(self.sign_zigzag[d] @ c_ax[d] @ self.sign_zigzag[d]) / self.P for d in range(3)
            )
            s_st_locked = sum(
                float(self.sign_stripy[d] @ c_ax[d] @ self.sign_stripy[d]) / self.P for d in range(3)
            )
            zz_bragg_sq = max(zz_star_sq, max(0.0, (s_zz_locked - 0.75) / denom_bragg))
            st_bragg_sq = max(st_star_sq, max(0.0, (s_st_locked - 0.75) / denom_bragg))
        else:
            s_zz_locked = float(np.max(s_zz))
            s_st_locked = float(np.max(s_st))
            zz_bragg_sq = zz_star_sq
            st_bragg_sq = st_star_sq

        # Literal Euclidean S(q) = (1/P) sum_{ij} exp(i q . (r_i - r_j)) <S_i . S_j>
        # High-symmetry BZ points: M1 = 0.5*b1, M2 = 0.5*b2, M3 = 0.5*(b1+b2), Gamma' = b1 + b2
        q_points = {
            "Gamma": np.zeros(2, dtype=np.float64),
            "M1": 0.5 * self.B1_RECIP,
            "M2": 0.5 * self.B2_RECIP,
            "M3": 0.5 * (self.B1_RECIP + self.B2_RECIP),
            "K": (2.0 * self.B1_RECIP + self.B2_RECIP) / 3.0,
            "Gamma_prime": self.B1_RECIP + self.B2_RECIP,
        }
        sq_euclid: Dict[str, float] = {}
        sq_euclid_conn: Dict[str, float] = {}
        for name, qv in q_points.items():
            ph = np.exp(1.0j * (self.positions @ qv))
            sq_euclid[name] = float(np.real(np.vdot(ph, c_mat @ ph))) / self.P
            sq_euclid_conn[name] = float(np.real(np.vdot(ph, c_conn @ ph))) / self.P

        mag_mean = np.mean(s_vec, axis=0)
        b_norm = float(np.linalg.norm(self.B_field))
        mag_parallel = float(np.dot(mag_mean, self.B_field) / b_norm) if b_norm > 1e-15 else 0.0

        n_p = len(fluxes)
        f_conn = flux_corr - np.outer(fluxes, fluxes) if n_p > 0 else np.zeros((0, 0), dtype=np.float64)
        # Nearest-neighbor plaquette flux-flux correlation
        nn_ff_vals: List[float] = []
        nn_ff_conn_vals: List[float] = []
        coord_to_idx = {coord: idx for idx, coord in enumerate(self.plaquette_coords)}
        for idx_p, (r1, r2) in enumerate(self.plaquette_coords):
            for dr1, dr2 in ((1, 0), (0, 1), (1, -1)):
                nr1 = (r1 + dr1) % self.l1 if self.bc_x == "periodic" else (r1 + dr1)
                nr2 = (r2 + dr2) % self.l2 if self.bc_y == "periodic" else (r2 + dr2)
                nb = coord_to_idx.get((nr1, nr2), -1)
                if nb >= 0 and nb != idx_p:
                    nn_ff_vals.append(float(flux_corr[idx_p, nb]))
                    nn_ff_conn_vals.append(float(f_conn[idx_p, nb]))

        return {
            "local_spins": s_vec,
            "magnetization": mag_mean,
            "mag_parallel": mag_parallel,
            "mag_c_star": float(np.dot(mag_mean, CRYST_TO_CUBIC_MATRIX[:, 2])),
            "spin_corr": c_mat,
            "spin_corr_conn": c_conn,
            "s_neel": s_neel,
            "s_neel_conn": s_neel_conn,
            "m_neel": math.sqrt(max(0.0, s_neel_conn) / self.P),
            "m_neel_bragg": math.sqrt(max(0.0, (s_neel - 0.75) / denom_bragg)),
            "s_zigzag_xyz": s_zz,
            "s_zigzag_conn_xyz": s_zz_conn,
            "s_zigzag_max": float(np.max(s_zz)),
            "s_zigzag_conn_max": float(np.max(s_zz_conn)),
            "s_zigzag_locked": s_zz_locked,
            "m_zigzag": math.sqrt(max(0.0, float(np.max(s_zz_conn))) / self.P),
            "m_zigzag_bragg": math.sqrt(zz_bragg_sq),
            "s_stripy_xyz": s_st,
            "s_stripy_conn_xyz": s_st_conn,
            "s_stripy_max": float(np.max(s_st)),
            "s_stripy_conn_max": float(np.max(s_st_conn)),
            "s_stripy_locked": s_st_locked,
            "m_stripy": math.sqrt(max(0.0, float(np.max(s_st_conn))) / self.P),
            "m_stripy_bragg": math.sqrt(st_bragg_sq),
            "s_fm": s_fm,
            "s_fm_conn": s_fm_conn,
            "m_fm": math.sqrt(max(0.0, s_fm) / self.P),
            "m_fm_conn": math.sqrt(max(0.0, s_fm_conn) / self.P),
            "m_fm_bragg": math.sqrt(max(0.0, (s_fm - 0.75) / denom_bragg)),
            "sq_euclidean": sq_euclid,
            "sq_euclidean_conn": sq_euclid_conn,
            "plaquette_fluxes": fluxes,
            "mean_flux": float(np.mean(fluxes)) if n_p > 0 else float("nan"),
            "flux_corr": flux_corr,
            "flux_corr_conn": f_conn,
            "nn_flux_corr": float(np.mean(nn_ff_vals)) if nn_ff_vals else float("nan"),
            "nn_flux_corr_conn": float(np.mean(nn_ff_conn_vals)) if nn_ff_conn_vals else float("nan"),
        }

    def structure_factor_euclidean(self, q_vec: Sequence[float], spin_corr: np.ndarray) -> float:
        """Evaluates literal `S(q) = (1/P) sum_{ij} exp(i q . (r_i - r_j)) <S_i . S_j>` at arbitrary 2D `q_vec`."""
        qv = np.asarray(q_vec, dtype=np.float64).reshape(2)
        c_mat = np.asarray(spin_corr, dtype=np.float64).reshape(self.P, self.P)
        ph = np.exp(1.0j * (self.positions @ qv))
        return float(np.real(np.vdot(ph, c_mat @ ph))) / self.P

    def build_flux_disentangler(self) -> Tuple[List[CliffordGate], List[int], List[int]]:
        if not self.plaquettes:
            return [], [], []
        return build_stabilizer_disentangler(self.plaquette_pauli_table())

    def zero_field_majorana_ground_state(self, k_by_channel: Dict[str, float] | None = None) -> Dict[str, object]:
        """
        Exact free-Majorana ground state of `H_K = sum_{<ij>_gamma} (K_gamma / 4) sigma_i^gamma sigma_j^gamma`
        (`J = Gamma = J3 = B = 0`; `k_by_channel` defaults to `K` on every bond).

        - Torus (`bc_x = bc_y = periodic`): delegated to `KitaevHoneycombModel.physical_ground_state_energy`,
          which applies the fermion-parity projection in every gauge sector. Without it the 2 x 2 torus
          comes out 0.0143 |K| per spin too high and the 3 x 3 anisotropic torus falls below the exact
          ground state.
        - Open or cylinder boundaries: the boundary sites carry unpaired gauge Majoranas, so both fermion
          parities are physical and no projection is needed; minimum over the flux-free sector and the
          holonomy of each periodic direction.
        """
        k_scale = max(1.0, abs(self.K), abs(self.Kx), abs(self.Ky), abs(self.Kz))
        tol = 1e-12 * k_scale
        if abs(self.J) > tol or abs(self.Gamma) > tol or abs(self.J3) > tol or np.linalg.norm(self.B_field) > tol:
            raise ValueError("Exact free-Majorana solution holds only at J = Gamma = J3 = B = 0")
        k_ch = {"x": self.Kx, "y": self.Ky, "z": self.Kz} if k_by_channel is None else {c: float(k_by_channel[c]) for c in "xyz"}
        if self.bc_x == "periodic" and self.bc_y == "periodic":
            from .kitaev import KitaevHoneycombModel

            kh = KitaevHoneycombModel(self.l1, self.l2, jx=-0.25 * k_ch["x"], jy=-0.25 * k_ch["y"], jz=-0.25 * k_ch["z"])
            return dict(kh.physical_ground_state_energy())
        twists_x = (1, -1) if self.bc_x == "periodic" else (1,)
        twists_y = (1, -1) if self.bc_y == "periodic" else (1,)
        best_e = float("inf")
        for wx in twists_x:
            for wy in twists_y:
                for base_u in (1.0, -1.0):
                    k_mat = np.zeros((self.P, self.P), dtype=np.float64)
                    for a, b, ch in self.nn_bonds:
                        r1_a = (a // 2) // self.l2
                        r2_a = (a // 2) % self.l2
                        u_e = base_u
                        if self.bc_x == "periodic" and ch == "x" and r1_a == self.l1 - 1:
                            u_e *= float(wx)
                        if self.bc_y == "periodic" and ch == "y" and r2_a == self.l2 - 1:
                            u_e *= float(wy)
                        val = -0.25 * k_ch[ch] * u_e
                        k_mat[a, b] += val
                        k_mat[b, a] -= val
                    ev = np.linalg.eigvalsh(1j * k_mat)
                    e0 = -float(np.sum(ev[self.P // 2 :]))
                    best_e = min(best_e, e0)
        return {
            "energy": best_e,
            "energy_per_spin": best_e / float(self.P),
            "mean_flux": 1.0,
            "sector": "flux_free_open_boundary",
            "sectors_searched": "flux_free_homology_only",
            "parity_projected": False,
            "parity_projection_needed": False,
        }

    def zero_field_majorana_ground_energy(self) -> float:
        """
        Exact free-Majorana ground-state energy at `J = Gamma = J3 = B = 0`:
            `H_K = (K / 4) sum_{<ij>_gamma} sigma_i^gamma sigma_j^gamma`,
        parity-projected on the torus (see `zero_field_majorana_ground_state`).
        """
        return float(self.zero_field_majorana_ground_state()["energy"])

    def _lanczos_lowest_state(
        self,
        h_tab: PauliSumTable,
        *,
        ortho_states: Sequence[np.ndarray] = (),
        max_iter: int = 200,
        tol: float = 1e-12,
        seed: int = 42,
    ) -> Tuple[float, np.ndarray]:
        dim = 1 << self.P
        rng = np.random.default_rng(seed)
        v0 = rng.normal(size=dim) + 1.0j * rng.normal(size=dim)
        for u in ortho_states:
            v0 -= np.vdot(u, v0) * u
        v0 /= np.linalg.norm(v0)

        m_steps = min(int(max_iter), dim - len(ortho_states))
        V = np.zeros((m_steps, dim), dtype=np.complex128)
        alphas = np.zeros(m_steps, dtype=np.float64)
        betas = np.zeros(m_steps, dtype=np.float64)
        V[0] = v0
        prev_e = float("inf")
        k_used = m_steps

        for j in range(m_steps):
            w = h_tab.apply_to_statevector(V[j])
            for u in ortho_states:
                w -= np.vdot(u, w) * u
            if j > 0:
                w -= betas[j - 1] * V[j - 1]
            aj = float(np.real(np.vdot(V[j], w)))
            alphas[j] = aj
            w -= aj * V[j]
            if j > 0:
                ov = V[: j + 1].conj() @ w
                w -= ov @ V[: j + 1]
            for u in ortho_states:
                w -= np.vdot(u, w) * u
            bj = float(np.linalg.norm(w))
            if (j >= 12 and (j % 5 == 0)) or bj < 1e-13 or j == m_steps - 1:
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
        psi = tv[:, 0] @ V[:k_used]
        for u in ortho_states:
            psi -= np.vdot(u, psi) * u
        psi /= np.linalg.norm(psi)
        return float(te[0]), psi

    def exact_lanczos_ed(
        self,
        *,
        compute_gap: bool = True,
        compute_magic: bool = True,
        max_iter: int = 220,
        tol: float = 1e-12,
        seed: int = 42,
    ) -> Dict[str, object]:
        """
        Deflated 2-pass `2^P` Lanczos exact diagonalization (`P <= 18`) returning ground-state
        energy `E_0`, exact first-excited energy `E_1` & gap `Delta = E_1 - E_0` (safe even for
        degenerate ground states), energy variance `sigma_H^2`, Néel & zigzag structure factors,
        `<W_p>`, `<W_p W_{p'}>`, entanglement entropies, and SRE magic `M_2`.
        """
        if self.P > 18:
            raise ValueError(f"Exact 2^P Lanczos ED supports P <= 18 (got P={self.P})")
        h_tab = self.hamiltonian_pauli_table()
        dim = 1 << self.P

        if self.P <= 10:
            eye = np.eye(dim, dtype=np.complex128)
            hd = np.column_stack([h_tab.apply_to_statevector(eye[:, c]) for c in range(dim)])
            evals, evecs = np.linalg.eigh(hd)
            e0 = float(evals[0])
            e1 = float(evals[1])
            psi0 = evecs[:, 0].copy()
        else:
            e0, psi0 = self._lanczos_lowest_state(h_tab, max_iter=max_iter, tol=tol, seed=seed)
            if compute_gap:
                e1, psi1 = self._lanczos_lowest_state(
                    h_tab, ortho_states=[psi0], max_iter=max_iter, tol=tol, seed=seed + 1009
                )
                psi1 = psi1 - psi0 * np.vdot(psi0, psi1)
                n1 = float(np.linalg.norm(psi1))
                if n1 > 1e-13:
                    psi1 = psi1 / n1
                    h0 = h_tab.apply_to_statevector(psi0)
                    h1 = h_tab.apply_to_statevector(psi1)
                    h01 = complex(np.vdot(psi0, h1))
                    h2 = np.array(
                        [[float(np.real(np.vdot(psi0, h0))), h01], [np.conj(h01), float(np.real(np.vdot(psi1, h1)))]],
                        dtype=np.complex128,
                    )
                    ev2, vec2 = np.linalg.eigh(h2)
                    e0 = float(ev2[0])
                    e1 = float(ev2[1])
                    psi0 = vec2[0, 0] * psi0 + vec2[1, 0] * psi1
                    psi0 = psi0 / float(np.linalg.norm(psi0))
            else:
                e1 = float("nan")

        h_psi = h_tab.apply_to_statevector(psi0)
        variance = max(0.0, float(np.real(np.vdot(h_psi, h_psi))) - e0 * e0)

        def eval_table_sv(tab: PauliSumTable) -> np.ndarray:
            out = np.zeros(tab.num_terms, dtype=np.float64)
            for r in range(tab.num_terms):
                sub = PauliSumTable(
                    self.P,
                    tab.x_bits[r : r + 1],
                    tab.z_bits[r : r + 1],
                    tab.signs[r : r + 1],
                    tab.weights[r : r + 1],
                )
                out[r] = float(np.real(np.vdot(psi0, sub.apply_to_statevector(psi0))))
            return out

        s1_tab, ij_pairs, s2_tab = self.spin_observables_pauli_tables()
        s1_vals = eval_table_sv(s1_tab).reshape(self.P, 3)
        s2_vals = eval_table_sv(s2_tab).reshape(len(ij_pairs), 3)
        c_axes = np.zeros((3, self.P, self.P), dtype=np.float64)
        for ax in range(3):
            np.fill_diagonal(c_axes[ax], 0.25)
        for p_idx, (i, j) in enumerate(ij_pairs):
            for ax in range(3):
                c_axes[ax, i, j] = float(s2_vals[p_idx, ax])
                c_axes[ax, j, i] = float(s2_vals[p_idx, ax])
        c_mat = np.sum(c_axes, axis=0)

        w_tab = self.plaquette_pauli_table()
        fluxes = eval_table_sv(w_tab)
        n_p = len(fluxes)
        f_mat = np.eye(n_p, dtype=np.float64)
        if n_p >= 2:
            f_pairs, f_tab = self.plaquette_pair_pauli_table()
            f_vals = eval_table_sv(f_tab)
            for idx_f, (p1, p2) in enumerate(f_pairs):
                f_mat[p1, p2] = f_vals[idx_f]
                f_mat[p2, p1] = f_vals[idx_f]

        corr_summary = self.summarize_correlations(s1_vals, c_mat, fluxes, f_mat, spin_corr_axes=c_axes)

        entropies = np.zeros(self.P - 1, dtype=np.float64)
        for cut in range(1, self.P):
            mat_c = psi0.reshape(1 << cut, 1 << (self.P - cut))
            sv = np.linalg.svd(mat_c, compute_uv=False)
            p_sv = sv * sv
            p_sv = p_sv[p_sv > 1e-15]
            entropies[cut - 1] = -float(np.sum(p_sv * np.log(p_sv)))

        magic_m2 = float("nan")
        if compute_magic and self.P <= 10:
            magic_m2 = stabilizer_renyi_entropy_exact_statevector(psi0, self.P)

        res: Dict[str, object] = {
            "energy": e0,
            "energy_per_spin": e0 / self.P,
            "first_excited_energy": e1,
            "gap": (e1 - e0) if compute_gap else float("nan"),
            "energy_variance": variance,
            "statevector": psi0,
            "bipartite_entropies": entropies,
            "half_cut_entropy": float(entropies[self.P // 2 - 1]),
            "magic_m2": magic_m2,
        }
        res.update(corr_summary)
        return res

    def dynamical_structure_factor_ed(
        self,
        omegas: Sequence[float],
        *,
        pattern: str = "neel",
        q_vec: Sequence[float] | None = None,
        eta: float = 0.05,
        n_krylov: int = 80,
        ed_result: Dict[str, object] | None = None,
        seed: int = 42,
    ) -> Dict[str, object]:
        """
        Computes the exact zero-temperature dynamical spin structure factor (`P <= 18`):
            `S(q, omega) = sum_{alpha in {x,y,z}} -(1/pi) Im <Psi_0| O_q^alpha^dag (omega + E_0 - H + i eta)^{-1} O_q^alpha |Psi_0>`
        via Lanczos spectral decomposition of `O_q^alpha |Psi_0>`, where `O_q^alpha` is the
        connected spin fluctuation operator `(1/sqrt(P)) sum_j phase_j (S_j^alpha - <S_j^alpha>)`.
        Supports `pattern in ("neel", "zigzag_x", "zigzag_y", "zigzag_z", "euclidean")`.
        """
        if self.P > 18:
            raise ValueError("Exact dynamical structure factor requires P <= 18")
        if ed_result is None:
            ed_result = self.exact_lanczos_ed(compute_gap=False, compute_magic=False, seed=seed)

        e0 = float(ed_result["energy"])
        psi0 = np.asarray(ed_result["statevector"], dtype=np.complex128)
        s_loc = np.asarray(ed_result["local_spins"], dtype=np.float64)
        w_grid = np.asarray(omegas, dtype=np.float64)
        h_tab = self.hamiltonian_pauli_table()

        if pattern == "neel":
            phases = self.sign_neel.astype(np.complex128)
        elif pattern == "zigzag_x":
            phases = self.sign_zigzag[0].astype(np.complex128)
        elif pattern == "zigzag_y":
            phases = self.sign_zigzag[1].astype(np.complex128)
        elif pattern == "zigzag_z":
            phases = self.sign_zigzag[2].astype(np.complex128)
        elif pattern == "stripy_x":
            phases = self.sign_stripy[0].astype(np.complex128)
        elif pattern == "stripy_y":
            phases = self.sign_stripy[1].astype(np.complex128)
        elif pattern == "stripy_z":
            phases = self.sign_stripy[2].astype(np.complex128)
        elif pattern == "fm":
            phases = np.ones(self.P, dtype=np.complex128)
        elif pattern == "euclidean":
            if q_vec is None:
                raise ValueError("q_vec must be provided when pattern == 'euclidean'")
            qv = np.asarray(q_vec, dtype=np.float64).reshape(2)
            phases = np.exp(1.0j * (self.positions @ qv))
        else:
            raise ValueError(f"Unsupported pattern: {pattern!r}")

        sqw_total = np.zeros_like(w_grid, dtype=np.float64)
        sqw_components = np.zeros((3, len(w_grid)), dtype=np.float64)
        static_weight = 0.0
        inv_sp = 1.0 / math.sqrt(self.P)

        for ax_i, ax_ch in enumerate(("x", "y", "z")):
            # Apply O_q^alpha = (1/sqrt(P)) sum_j phase_j (0.5 sigma_j^alpha - <S_j^alpha> I) to |psi0>
            chi = np.zeros_like(psi0)
            for q in range(self.P):
                op_q = PauliSumTable.from_terms(self.P, [(0.5, [(q, ax_ch)])])
                s_psi = op_q.apply_to_statevector(psi0) - s_loc[q, ax_i] * psi0
                chi += (inv_sp * phases[q]) * s_psi

            norm_sq = float(np.real(np.vdot(chi, chi)))
            static_weight += norm_sq
            if norm_sq <= 1e-15:
                continue

            m_st = min(int(n_krylov), 1 << self.P)
            V = np.zeros((m_st, len(psi0)), dtype=np.complex128)
            al = np.zeros(m_st, dtype=np.float64)
            be = np.zeros(m_st, dtype=np.float64)
            V[0] = chi / math.sqrt(norm_sq)
            k_used = m_st

            for j in range(m_st):
                w = h_tab.apply_to_statevector(V[j])
                if j > 0:
                    w -= be[j - 1] * V[j - 1]
                aj = float(np.real(np.vdot(V[j], w)))
                al[j] = aj
                w -= aj * V[j]
                if j > 0:
                    ov = V[: j + 1].conj() @ w
                    w -= ov @ V[: j + 1]
                bj = float(np.linalg.norm(w))
                if bj < 1e-13 or j == m_st - 1:
                    k_used = j + 1
                    break
                be[j] = bj
                V[j + 1] = w / bj

            t_mat = np.diag(al[:k_used])
            if k_used > 1:
                ib = np.arange(k_used - 1)
                t_mat[ib, ib + 1] = be[: k_used - 1]
                t_mat[ib + 1, ib] = be[: k_used - 1]
            te, tv = np.linalg.eigh(t_mat)
            poles = te - e0
            weights = norm_sq * (np.abs(tv[0, :]) ** 2)
            # Lorentzian broadening -(1/pi) Im 1/(omega - pole + i eta) = (eta/pi) / ((omega - pole)^2 + eta^2)
            diff = w_grid[:, None] - poles[None, :]
            spec = (weights[None, :] * (eta / math.pi) / (diff * diff + eta * eta)).sum(axis=1)
            sqw_components[ax_i] = spec
            sqw_total += spec

        return {
            "omegas": w_grid,
            "sqw": sqw_total,
            "sqw_xyz": sqw_components,
            "static_sum_rule": static_weight,
        }


def _solve_excited_mps_in_fixed_clifford_frame(
    solver0: CliffordAugmentedMPS,
    *,
    chi_max: int,
    n_sweeps: int = 8,
    lanczos_iter: int = 24,
    tol: float = 1e-8,
    seed: int = 1337,
) -> Tuple[float, float]:
    """
    Computes the variational first-excited energy `E_1` inside the fixed ground-state Clifford
    frame `C_0` (`H_eff = C_0^dag H C_0`) by penalty-projected 2-site DMRG on
    `H_eff + w_pen |Phi_0><Phi_0|`, returning `(E_1, |<Phi_0 | Phi_1>|)`.
    """
    p = solver0.P
    tensors0 = [t.copy() for t in solver0.tensors]
    # Ensure tensors0 is strictly normalized
    ov00 = np.ones((1, 1), dtype=np.complex128)
    for q in range(p):
        t0 = tensors0[q]
        dl, _, dr = t0.shape
        ov00 = t0.conj().reshape(dl * 2, dr).T @ (ov00 @ t0.reshape(dl, 2 * dr)).reshape(dl * 2, dr)
    tensors0[0] /= math.sqrt(max(float(np.real(ov00[0, 0])), 1e-30))

    solver1 = CliffordAugmentedMPS(
        solver0.model,
        chi_max=chi_max,
        mode="mps",
        use_flux_init=False,
        seed=seed,
    )
    solver1.h_eff = solver0.h_eff.copy()
    solver1.clifford_gates = list(solver0.clifford_gates)

    m = solver1.h_eff.num_terms
    l_envs: List[np.ndarray] = [np.ones((m, 1, 1), dtype=np.complex128)] + [
        np.empty((0, 0, 0), dtype=np.complex128) for _ in range(p)
    ]
    r_envs: List[np.ndarray] = [
        np.empty((0, 0, 0), dtype=np.complex128) for _ in range(p)
    ] + [np.ones((m, 1, 1), dtype=np.complex128)]
    ov_l: List[np.ndarray] = [np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)]
    ov_r: List[np.ndarray] = [np.ones((1, 1), dtype=np.complex128) for _ in range(p + 1)]

    def step_ov_l(ol: np.ndarray, q: int) -> np.ndarray:
        t0, t1 = tensors0[q], solver1.tensors[q]
        d0l, _, d0r = t0.shape
        d1l, _, d1r = t1.shape
        tmp = (ol @ t1.reshape(d1l, 2 * d1r)).reshape(d0l * 2, d1r)
        return t0.conj().reshape(d0l * 2, d0r).T @ tmp

    def step_ov_r(or_nxt: np.ndarray, q: int) -> np.ndarray:
        t0, t1 = tensors0[q], solver1.tensors[q]
        d0l, _, d0r = t0.shape
        d1l, _, d1r = t1.shape
        tmp0 = (t0.conj().reshape(d0l * 2, d0r) @ or_nxt).reshape(d0l, 2 * d1r)
        return tmp0 @ t1.reshape(d1l, 2 * d1r).T

    for q in range(p - 1, 0, -1):
        r_envs[q] = solver1._contract_right_step(r_envs[q + 1], solver1.tensors[q], q)
    for q in range(p - 1, -1, -1):
        ov_r[q] = step_ov_r(ov_r[q + 1], q)

    w_pen = max(20.0, 2.5 * abs(float(solver0.energy)))
    cur_e1 = float("inf")
    prev_e1 = float("inf")

    def build_phi0_loc(k: int) -> np.ndarray:
        th0 = np.tensordot(tensors0[k], tensors0[k + 1], axes=([2], [0]))  # (d0l, 2, 2, d0r)
        # phi0_loc[a1, s0, s1, c1] = sum_{a0, c0} ov_L[k]*[a0, a1] th0[a0, s0, s1, c0] ov_R[k+2]*[c0, c1]
        tmp = np.tensordot(ov_l[k].conj().T, th0, axes=([1], [0]))  # (d1l, 2, 2, d0r)
        return np.tensordot(tmp, ov_r[k + 2].conj(), axes=([3], [0]))  # (d1l, 2, 2, d1r)

    for sw in range(max(1, int(n_sweeps))):
        for k in range(p - 1):
            th_init = np.tensordot(solver1.tensors[k], solver1.tensors[k + 1], axes=([2], [0]))
            phi0_loc = build_phi0_loc(k)
            th_init = th_init - np.vdot(phi0_loc, th_init) * phi0_loc
            mv_base = solver1._make_2site_matvec(k, l_envs[k], r_envs[k + 2])
            cur_e1, th_opt = _lanczos_2site(
                lambda x, _mv=mv_base, _p0=phi0_loc: _mv(x) + (w_pen * np.vdot(_p0, x)) * _p0,
                th_init,
                max_iter=lanczos_iter,
            )
            ak, bk1, _ = solver1._split_2site_tensor(th_opt, "right")
            solver1.tensors[k] = ak
            solver1.tensors[k + 1] = bk1
            l_envs[k + 1] = solver1._contract_left_step(l_envs[k], ak, k)
            ov_l[k + 1] = step_ov_l(ov_l[k], k)

        for k in range(p - 2, -1, -1):
            th_init = np.tensordot(solver1.tensors[k], solver1.tensors[k + 1], axes=([2], [0]))
            phi0_loc = build_phi0_loc(k)
            th_init = th_init - np.vdot(phi0_loc, th_init) * phi0_loc
            mv_base = solver1._make_2site_matvec(k, l_envs[k], r_envs[k + 2])
            cur_e1, th_opt = _lanczos_2site(
                lambda x, _mv=mv_base, _p0=phi0_loc: _mv(x) + (w_pen * np.vdot(_p0, x)) * _p0,
                th_init,
                max_iter=lanczos_iter,
            )
            ak, bk1, _ = solver1._split_2site_tensor(th_opt, "left")
            solver1.tensors[k] = ak
            solver1.tensors[k + 1] = bk1
            r_envs[k + 1] = solver1._contract_right_step(r_envs[k + 2], bk1, k + 1)
            ov_r[k + 1] = step_ov_r(ov_r[k + 2], k + 1)

        if sw >= 2 and abs(cur_e1 - prev_e1) < tol:
            break
        prev_e1 = cur_e1

    ov_final = step_ov_r(ov_r[1], 0)
    overlap = float(abs(ov_final[0, 0]))
    # Evaluate exact post-truncation Rayleigh quotient <Psi_1 | H | Psi_1> = <Phi_1 | H_eff | Phi_1>
    h_phys_tab = solver0.model.hamiltonian_pauli_table()
    e1_pure = float(np.sum(solver1.measure_pauli_table(h_phys_tab)))
    return e1_pure, overlap


def run_jkgamma_camps(
    model: JKGammaJ3Honeycomb,
    *,
    chi_max: int = 16,
    mode: str = "camps_flux",
    n_sweeps: int = 10,
    polish_sweeps: int = 2,
    lanczos_iter: int = 24,
    tol: float = 1e-9,
    n_trials: int = 1,
    seed: int = 42,
    warm_start: Tuple[Sequence[CliffordGate], Sequence[np.ndarray]] | None = None,
    compute_variance: bool = True,
    compute_gap: bool = False,
    compute_magic: bool = False,
    track_memory: bool = False,
) -> Dict[str, object]:
    """
    Runs multi-trial Rayleigh-Ritz variational ground-state search on `JKGammaJ3Honeycomb`
    for `mode in ("mps", "camps_id", "camps_flux", "flux_mps")` and evaluates full spin/flux
    correlations, energy variance `sigma_H^2`, optional excited gap `Delta_CAMPS`, and magic `M_2`.
    """
    mode_map = {
        "mps": ("mps", False),
        "flux_mps": ("flux_mps", True),
        "camps_id": ("camps", False),
        "camps_flux": ("camps", True),
    }
    if mode not in mode_map:
        raise ValueError(f"mode must be one of {tuple(mode_map.keys())}")
    base_mode, use_flux = mode_map[mode]

    was_tracing = False
    if track_memory:
        was_tracing = tracemalloc.is_tracing()
        if was_tracing:
            tracemalloc.reset_peak()
        else:
            tracemalloc.start()
    t0 = time.perf_counter()

    h_phys = model.hamiltonian_pauli_table()
    trials = max(1, int(n_trials))
    best_solver: CliffordAugmentedMPS | None = None
    best_raw: Dict[str, object] | None = None
    best_e_post = float("inf")

    candidates: List[Tuple[int, Tuple[Sequence[CliffordGate], Sequence[np.ndarray]] | None]] = [
        (seed + 1009 * t, None) for t in range(trials)
    ]
    if warm_start is not None:
        candidates.append((seed + 99991, warm_start))

    for c_seed, ws in candidates:
        init_g, init_t = (ws[0], ws[1]) if ws is not None else (None, None)
        sw_cnt = max(4, (n_sweeps + 1) // 2) if ws is not None else n_sweeps
        solver = CliffordAugmentedMPS(
            model,
            chi_max=chi_max,
            mode=base_mode,
            use_flux_init=use_flux,
            seed=c_seed,
            init_clifford_gates=init_g,
            init_tensors=init_t,
        )
        raw = solver.run(
            n_sweeps=sw_cnt,
            tol=tol,
            lanczos_iter=lanczos_iter,
            polish_sweeps=polish_sweeps,
        )
        # Strict post-truncation Rayleigh-Ritz variational energy E = <Psi | H | Psi>
        e_post = float(np.sum(solver.measure_pauli_table(h_phys)))
        solver.energy = e_post
        raw["energy"] = e_post
        raw["energy_per_spin"] = e_post / model.P
        if best_raw is None or e_post < best_e_post:
            best_solver = solver
            best_raw = raw
            best_e_post = e_post

    assert best_solver is not None and best_raw is not None
    e0 = best_e_post

    # Full spin & flux correlation matrices
    s1_tab, ij_pairs, s2_tab = model.spin_observables_pauli_tables()
    s1_vals = best_solver.measure_pauli_table(s1_tab).reshape(model.P, 3)
    s2_vals = best_solver.measure_pauli_table(s2_tab).reshape(len(ij_pairs), 3)
    c_axes = np.zeros((3, model.P, model.P), dtype=np.float64)
    for ax in range(3):
        np.fill_diagonal(c_axes[ax], 0.25)
    for p_idx, (i, j) in enumerate(ij_pairs):
        for ax in range(3):
            c_axes[ax, i, j] = float(s2_vals[p_idx, ax])
            c_axes[ax, j, i] = float(s2_vals[p_idx, ax])
    c_mat = np.sum(c_axes, axis=0)

    fluxes = np.asarray(best_raw["plaquette_fluxes"], dtype=np.float64)
    n_p = len(fluxes)
    f_mat = np.eye(n_p, dtype=np.float64)
    if n_p >= 2:
        f_pairs, f_tab = model.plaquette_pair_pauli_table()
        f_vals = best_solver.measure_pauli_table(f_tab)
        for idx_f, (p1, p2) in enumerate(f_pairs):
            f_mat[p1, p2] = f_vals[idx_f]
            f_mat[p2, p1] = f_vals[idx_f]

    corr_summary = model.summarize_correlations(s1_vals, c_mat, fluxes, f_mat, spin_corr_axes=c_axes)

    variance = float("nan")
    if compute_variance:
        c0_sq, h2_tab = model.hamiltonian_squared_pauli_table()
        h2_exp = c0_sq + float(np.sum(best_solver.measure_pauli_table(h2_tab)))
        variance = max(0.0, h2_exp - e0 * e0)

    e1_var = float("nan")
    gap_var = float("nan")
    ov_exc = float("nan")
    if compute_gap:
        e_scale = max(1.0e-12, abs(e0))
        e1_var, ov_exc = _solve_excited_mps_in_fixed_clifford_frame(
            best_solver,
            chi_max=chi_max,
            n_sweeps=max(6, n_sweeps - 2),
            lanczos_iter=lanczos_iter,
            seed=seed + 7777,
        )
        for extra_off in (15551, 23339):
            e1_c, ov_c = _solve_excited_mps_in_fixed_clifford_frame(
                best_solver,
                chi_max=chi_max,
                n_sweeps=max(6, n_sweeps - 2),
                lanczos_iter=lanczos_iter,
                seed=seed + extra_off,
            )
            if ov_c < 0.05 and (ov_exc >= 0.05 or e1_c < e1_var):
                e1_var, ov_exc = e1_c, ov_c
        raw_gap = e1_var - e0
        gap_var = raw_gap if raw_gap < -1e-7 * e_scale else max(0.0, raw_gap)

    magic_m2 = float("nan")
    if compute_magic:
        if model.P <= 10:
            magic_m2 = stabilizer_renyi_entropy_exact_statevector(best_solver.to_statevector(), model.P)
        else:
            magic_m2 = stabilizer_renyi_entropy_mps_markov(
                best_solver.tensors,
                seed=seed + 3333,
            )

    elapsed_s = time.perf_counter() - t0
    peak_mem_bytes = 0
    if track_memory:
        _, peak_mem_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

    out: Dict[str, object] = dict(best_raw)
    out.update(corr_summary)
    out["mag_111"] = float(corr_summary["mag_c_star"])
    out["mode"] = mode
    out["energy_variance"] = variance
    out["first_excited_energy"] = e1_var
    out["gap"] = gap_var
    if compute_gap:
        e_sc_g = max(1.0e-12, abs(e0))
        out["gap_is_upper_bound"] = bool(
            math.isfinite(variance)
            and math.isfinite(gap_var)
            and gap_var >= 0.0
            and variance <= 1.0e-4 * max(gap_var * gap_var, 1.0e-12 * e_sc_g * e_sc_g)
        )
        if math.isfinite(gap_var) and gap_var < -1e-7 * e_sc_g:
            out["ground_state_missed"] = True
    out["excited_overlap"] = ov_exc
    out["magic_m2"] = magic_m2
    out["elapsed_s"] = elapsed_s
    out["peak_memory_bytes"] = int(peak_mem_bytes)
    out["warm_state"] = (list(best_solver.clifford_gates), [t.copy() for t in best_solver.tensors])
    return out
