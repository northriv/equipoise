# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
3D Pyrochlore Nearest-Neighbor & Ewald Dipolar Spin Ice Deterministic Concurrent Monte Carlo (CMC),
Pauling Residual Entropy, Magnetic Monopole Density, `[111]` Kagome-Ice Plateau, and `[h, h, l]`
Neutron Pinch-Point Scattering Engine (`equipoise.spin_ice`)
=============================================================================================

Implements KAME-style schedule-invariant **Deterministic Concurrent Monte Carlo (CMC)** for rare-earth
pyrochlore local-`<111>` Ising spin-ice magnets (`\mathrm{Dy_2Ti_2O_7}`, `\mathrm{Ho_2Ti_2O_7}`):

    H / k_B = -J \sum_{<i,j>} (\mathbf{S}_i \cdot \mathbf{S}_j)
              + D r_{\mathrm{nn}}^3 \sum_{i < j} \left[
                    \frac{\mathbf{S}_i \cdot \mathbf{S}_j}{|\mathbf{r}_{ij}|^3}
                    - \frac{3(\mathbf{S}_i \cdot \mathbf{r}_{ij})(\mathbf{S}_j \cdot \mathbf{r}_{ij})}{|\mathbf{r}_{ij}|^5}
                \right]_{\mathrm{Ewald}}
              - \frac{\mu_{\mathrm{eff}} \mu_B}{k_B} \sum_i (\mathbf{B} \cdot \hat{\mathbf{d}}_{\mu(i)}) \sigma_i,

where `\mathbf{S}_i = \sigma_i \hat{\mathbf{d}}_{\mu(i)}` (`\sigma_i \in \{+1, -1\}`) points along the
four local tetrahedral `<111>` axes (`\hat{\mathbf{d}}_\mu \cdot \hat{\mathbf{d}}_\nu = -1/3` for `\mu \neq \nu`,
nearest-neighbor effective ice coupling `J_{\mathrm{eff}} = J / 3 + 5 D / 3 > 0`).

Key capabilities & guardrails:
1. **Barrier-Free `kamestm` 1D Causal-Wavefront Parallel Tempering (`TV == 0` Determinism)**:
   - Keyed 64-bit `SplitMix64` random streams per `(temperature_slot, sweep)` combined with
     `deterministic_swap_uniform(master_seed, epoch, bond)` produce **bit-for-bit identical**
     thermodynamic trajectories (`max |dE| == 0.0`) across multi-threaded lock-free `kamestm`
     causal-wavefront execution, single-threaded synchronous execution, and pure-Python fallback.
2. **Overcoming Slow Spin-Ice Relaxation (Reversible Short-Loop Worm + Discrete-Geometric BKL)**:
   - Reversible Melko-Barkema `2-in-2-out` short-loop worm updates tunnel directly across the
     exponentially degenerate Pauling ice manifold without creating `4 J_{\mathrm{eff}}` monopole pairs.
   - Exact discrete-geometric residence-time BKL jumps accelerate low-`T` single-spin monopole
     trials in `O(1)` while realizing the identical discrete Markov kernel `P_BKL == P_Metropolis`.
3. **Exact `2^{16} = 65,536` Partition-Function & Ewald `\alpha`-Invariance Audits**:
   - Exact full-enumeration Boltzmann partition function on the `1 x 1 x 1` conventional cubic
     pyrochlore torus (`N = 16` spins, 8 tetrahedra, all 6 neighbors per site distinct) plus
     14-digit Ewald splitting-parameter `\alpha`-invariance verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Literal, Mapping, Sequence, Tuple

import numpy as np

from .stm import _cpp, scoped_solver_run
from .units import (
    CURIE_CONSTANT_FACTOR_EMU_K_PER_MOL,
    KB_MEV_PER_K,
    MUB_MEV_PER_T,
    R_GAS_J_PER_MOL_K,
)


_U64_MASK = 0xFFFFFFFFFFFFFFFF
_ERFC_VEC = np.vectorize(math.erfc, otypes=[np.float64])

# Experimental isotropic transferred hyperfine coupling at the tetrahedral-center 17O(1) (8a) site
# of Dy2Ti2O7 determined from zero-field spin-ice NMR (19.64 MHz observed vs ~25.06 MHz pure dipolar;
# G. Sala, ..., K. Kitagawa, M. Takigawa et al., Phys. Rev. Lett. 108, 217203 [2012]; legacy KAME montecarlo.h).
DY2TI2O7_O1_TRANSFERRED_HYPERFINE_T_PER_MUB: float = (
    (-25.06 + 19.64) / (5.7718497 * 10.0 * (4.0 / math.sqrt(3.0)))
)

# Canonical rare-earth pyrochlore spin-ice presets (den Hertog & Gingras, PRL 84, 3430 [2000];
# Bramwell & Gingras, Science 294, 1495 [2001]; Melko & Gingras, JPCM 16, R1277 [2004];
# Yavors'kii, Fennell, Gingras & Bramwell, PRL 101, 037204 [2008])
SPIN_ICE_MATERIAL_PRESETS: Dict[str, Dict[str, Any]] = {
    "dy2ti2o7": {
        "name": "Dy2Ti2O7 (Dipolar Spin Ice, J = -3.72 K, D = 1.41 K, J_eff = 1.11 K)",
        "J_global_K": -3.72,
        "J2_global_K": 0.0,
        "J3a_global_K": 0.0,
        "J3b_global_K": 0.0,
        "D_dipolar_K": 1.41,
        "mu_eff_muB": 10.0,
        "lattice_a_angstrom": 10.124,
    },
    "dy2ti2o7_gdsm": {
        "name": "Dy2Ti2O7 (Generalized Dipolar Spin Ice g-DSM, Yavors'kii et al. PRL 101, 037204 [2008])",
        "J_global_K": -3.41,
        "J2_global_K": 0.14,
        "J3a_global_K": -0.025,
        "J3b_global_K": -0.025,
        "D_dipolar_K": 1.3224,
        "mu_eff_muB": 9.87,
        "lattice_a_angstrom": 10.12,
    },
    "ho2ti2o7": {
        "name": "Ho2Ti2O7 (Dipolar Spin Ice, J = -1.56 K, D = 1.41 K, J_eff = 1.83 K)",
        "J_global_K": -1.56,
        "J2_global_K": 0.0,
        "J3a_global_K": 0.0,
        "J3b_global_K": 0.0,
        "D_dipolar_K": 1.41,
        "mu_eff_muB": 10.0,
        "lattice_a_angstrom": 10.100,
    },
    "nn_spin_ice": {
        "name": "Nearest-Neighbor Pyrochlore Spin Ice (J_nn = 1.00 K, D = 0)",
        "J_global_K": 3.00,
        "J2_global_K": 0.0,
        "J3a_global_K": 0.0,
        "J3b_global_K": 0.0,
        "D_dipolar_K": 0.0,
        "mu_eff_muB": 10.0,
        "lattice_a_angstrom": 10.124,
    },
}

# Local <111> tetrahedral Ising unit vectors pointing OUT of up-tetrahedra (and INTO down-tetrahedra)
PYROCHLORE_EASY_AXES: np.ndarray = (1.0 / math.sqrt(3.0)) * np.array(
    [
        [-1.0, -1.0, -1.0],
        [-1.0, +1.0, +1.0],
        [+1.0, -1.0, +1.0],
        [+1.0, +1.0, -1.0],
    ],
    dtype=np.float64,
)

_FCC_OFFSETS: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ],
    dtype=np.float64,
)

_PYRO_BASIS: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.25, 0.25],
        [0.25, 0.0, 0.25],
        [0.25, 0.25, 0.0],
    ],
    dtype=np.float64,
)


# Energy changes [K] up to this value count as zero (accepted without a random number) in the single-spin, BKL, and
# loop updates. Exact ties (dE = 0) are common in small cells; the couplings carry rounding of 1e-16 that depends on
# the number of BLAS threads, and the sign of such a dE must not decide whether a random number is drawn. Same value
# in `cpp/spin_ice_eigen.hpp`.
_DE_TIE_K = 1.0e-10


def _positive_temperatures(temperatures_K: Any, name: str = "temperatures_K") -> np.ndarray:
    t = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if t.size == 0 or not np.all(np.isfinite(t) & (t > 0.0)):
        raise ValueError(f"All {name} must be finite and strictly positive.")
    return t


def _deterministic_swap_uniform_py(master_seed: int, epoch: int, bond: int) -> float:
    """Bit-for-bit match to `equipoise::deterministic_swap_uniform` in `cpp/kame_concurrency.hpp`."""
    z = (
        (int(master_seed) & _U64_MASK)
        ^ ((int(epoch) * 0x9E3779B97F4A7C15) & _U64_MASK)
        ^ (((int(bond) + 1) * 0xBF58476D1CE4E5B9) & _U64_MASK)
    ) & _U64_MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    z = (z ^ (z >> 31)) & _U64_MASK
    u = float(z >> 11) * (1.0 / 9007199254740992.0)
    return 1.0e-300 if u <= 1.0e-300 else u


class _PySpinIceSplitMix64:
    """Bit-for-bit match to `equipoise::SpinIceSplitMix64` in `cpp/spin_ice_eigen.hpp`."""

    __slots__ = ("state",)

    def __init__(self, master_seed: int, slot_id: int, sweep_id: int) -> None:
        self.state = (
            (int(master_seed) & _U64_MASK)
            ^ ((int(slot_id) * 0x9E3779B97F4A7C15) & _U64_MASK)
            ^ (((int(sweep_id) + 1) * 0xD1B54A32D192ED03) & _U64_MASK)
        ) & _U64_MASK
        self.next_u64()

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _U64_MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
        return (z ^ (z >> 31)) & _U64_MASK

    def next_uniform_open(self) -> float:
        u = float(self.next_u64() >> 11) * (1.0 / 9007199254740992.0)
        return 1.0e-300 if u <= 1.0e-300 else u

    def next_index(self, n: int) -> int:
        return int(self.next_u64() % int(n))

    def next_bit(self) -> int:
        return int((self.next_u64() >> 63) & 1)


def _parse_demag_factor(demag_factor: float | Sequence[float]) -> np.ndarray:
    if isinstance(demag_factor, (int, float, np.number)):
        nd_3 = np.full(3, float(demag_factor), dtype=np.float64)
    else:
        nd_3 = np.asarray(demag_factor, dtype=np.float64).reshape(3).copy()
    if not np.all(np.isfinite(nd_3)) or np.any(nd_3 < 0.0):
        raise ValueError(f"demag_factor must be finite and non-negative, got {demag_factor!r}")
    return nd_3


def _pyrochlore_cell_basis_16() -> Tuple[np.ndarray, np.ndarray]:
    """Returns `(basis_pos_16, easy_axes_16)` for the 16 A-sites in one conventional cubic cell."""
    pos_16 = np.zeros((16, 3), dtype=np.float64)
    axes_16 = np.zeros((16, 3), dtype=np.float64)
    idx = 0
    for f_id in range(4):
        for mu in range(4):
            pos_16[idx] = _FCC_OFFSETS[f_id] + _PYRO_BASIS[mu]
            axes_16[idx] = PYROCHLORE_EASY_AXES[mu]
            idx += 1
    return pos_16, axes_16


def _expand_translation_kernel_to_dense(kernel: np.ndarray) -> np.ndarray:
    """Expands an O(N) translation kernel of shape `(Lx, Ly, Lz, 16, 16)` to dense `(16V, 16V)`."""
    lx, ly, lz = int(kernel.shape[0]), int(kernel.shape[1]), int(kernel.shape[2])
    n_cells = lx * ly * lz
    ix = np.arange(lx, dtype=np.int64)
    iy = np.arange(ly, dtype=np.int64)
    iz = np.arange(lz, dtype=np.int64)
    gx, gy, gz = np.meshgrid(ix, iy, iz, indexing="ij")
    cx = gx.reshape(-1)
    cy = gy.reshape(-1)
    cz = gz.reshape(-1)
    dx = (cx[:, None] - cx[None, :]) % lx
    dy = (cy[:, None] - cy[None, :]) % ly
    dz = (cz[:, None] - cz[None, :]) % lz
    # kernel[dx, dy, dz] has shape (V, V, 16, 16) -> transpose to (V, 16, V, 16) -> reshape (16V, 16V)
    dense = np.transpose(kernel[dx, dy, dz], (0, 2, 1, 3)).reshape(16 * n_cells, 16 * n_cells)
    return np.ascontiguousarray(dense, dtype=np.float64)


def build_ewald_dipolar_kernel_K(
    lx: int,
    ly: int | None = None,
    lz: int | None = None,
    D_dipolar_K: float = 1.41,
    *,
    demag_factor: float | Sequence[float] = 0.0,
    alpha: float | None = None,
    n_real_cut: int | None = None,
    n_recip_cut: int | None = None,
) -> Tuple[np.ndarray, float]:
    r"""
    Computes the O(N)-memory translation-invariant 3D periodic Ewald-summed dipolar Ising coupling
    kernel `K^{\mathrm{dip}}[\Delta c_x, \Delta c_y, \Delta c_z, p, q]` [`K`] of shape
    `(L_x, L_y, L_z, 16, 16)` together with the per-spin constant
    `e_{\mathrm{const, per\_spin}}` [`K`]: the energy of a moment with its own periodic images,
    `-\frac{2\pi}{3V} D r_{\mathrm{nn}}^3` (tin-foil), plus the demagnetization self term below.

    Exploits Bravais supercell periodicity so that `L = 8` (`N = 8,192` spins) requires only
    `512 * 16 * 16 = 131,072` doubles (`1.05 MB`) instead of `8,192^2` (`537 MB`).

    When `demag_factor` `\mathbf{N}_d \neq \mathbf{0}` (e.g., `1/3` for a spherical crystal in
    vacuum or `(N_x, N_y, N_z)` for an ellipsoid), adds the macroscopic `\mathbf{G} = \mathbf{0}`
    shape-demagnetization energy:
        E_{\mathrm{demag}} / k_B = +\frac{1}{2} D r_{\mathrm{nn}}^3 \frac{4\pi}{V}
            \sum_{i,j} \sigma_i \sigma_j (\hat{\mathbf{d}}_i \cdot \mathbf{N}_d \hat{\mathbf{d}}_j),
    splitting `i != j` into `K^{\mathrm{dip}}` and `i == j` (`\sigma_i^2 \equiv 1`) into
    a contribution to `e_{\mathrm{const, per\_spin}}` of `+\frac{1}{2} D r_{\mathrm{nn}}^3 \frac{4\pi}{V} \frac{\mathrm{Tr}\,\mathbf{N}_d}{3}`,
    so `E_{\mathrm{demag}}(\mathbf{M} = \mathbf{0}) \equiv 0` to machine precision.
    """
    lx_i = int(lx)
    ly_i = int(lx_i if ly is None else ly)
    lz_i = int(lx_i if lz is None else lz)
    if lx_i < 1 or ly_i < 1 or lz_i < 1:
        raise ValueError(f"Supercell dimensions must be >= 1, got ({lx_i}, {ly_i}, {lz_i})")
    nd_3 = _parse_demag_factor(demag_factor)

    d_val = float(D_dipolar_K)
    if not math.isfinite(d_val):
        raise ValueError(f"D_dipolar_K must be finite, got {D_dipolar_K!r}.")
    if alpha is not None and (not math.isfinite(float(alpha)) or float(alpha) <= 0.0):
        raise ValueError(f"alpha must be finite and positive, got {alpha!r}.")
    if abs(d_val) <= 1.0e-15:
        return np.zeros((lx_i, ly_i, lz_i, 16, 16), dtype=np.float64), 0.0

    lx_f, ly_f, lz_f = float(lx_i), float(ly_i), float(lz_i)
    vol = lx_f * ly_f * lz_f
    l_min = min(lx_f, ly_f, lz_f)
    l_max = max(lx_f, ly_f, lz_f)
    al = float(2.8 / l_min) if alpha is None else float(alpha)
    nr = max(3, int(math.ceil(4.8 / (al * l_min))) + 1) if n_real_cut is None else int(n_real_cut)
    ng = max(6, int(math.ceil(12.0 * al * l_max / (2.0 * math.pi)))) if n_recip_cut is None else int(n_recip_cut)

    r_nn3 = (math.sqrt(2.0) / 4.0) ** 3
    pref_dip = d_val * r_nn3
    two_al_sqrtpi = 2.0 * al / math.sqrt(math.pi)

    pos_16, axes_16 = _pyrochlore_cell_basis_16()
    dd_dot = axes_16 @ axes_16.T  # (16, 16)

    # All V = lx * ly * lz cell displacement vectors delta_c in [0, Lx) x [0, Ly) x [0, Lz)
    gx, gy, gz = np.meshgrid(
        np.arange(lx_i, dtype=np.float64),
        np.arange(ly_i, dtype=np.float64),
        np.arange(lz_i, dtype=np.float64),
        indexing="ij",
    )
    dc_vecs = np.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], axis=1)  # (V, 3)
    n_cells = dc_vecs.shape[0]
    box_arr = np.array([lx_f, ly_f, lz_f], dtype=np.float64)

    # Minimum-image pair displacement dr_min[dc, p, q, 3] in [-L/2, L/2]^3
    dr_raw = dc_vecs[:, None, None, :] + (pos_16[None, :, None, :] - pos_16[None, None, :, :])  # (V, 16, 16, 3)
    dr_min = dr_raw - np.round(dr_raw / box_arr[None, None, None, :]) * box_arr[None, None, None, :]
    m_real = np.zeros((n_cells, 16, 16), dtype=np.float64)

    # 1. Real-space lattice sum over n in [-nr, nr]^3 (only O(V * 256) pairs!)
    for nx in range(-nr, nr + 1):
        for ny in range(-nr, nr + 1):
            for nz in range(-nr, nr + 1):
                shift = np.array([nx * lx_f, ny * ly_f, nz * lz_f], dtype=np.float64)
                r_vec = dr_min + shift[None, None, None, :]
                r2 = np.sum(r_vec * r_vec, axis=3)
                is_origin_shift = (nx == 0 and ny == 0 and nz == 0)
                if is_origin_shift:
                    r2[0, np.arange(16), np.arange(16)] = 1.0
                r_abs = np.sqrt(r2)
                if float(np.min(r_abs)) * al > 5.8:
                    continue
                erfc_ar = _ERFC_VEC(al * r_abs)
                exp_ar2 = np.exp(-(al * al) * r2)
                b_r = erfc_ar / (r2 * r_abs) + two_al_sqrtpi * exp_ar2 / r2
                c_r = (3.0 * erfc_ar / (r2 * r2 * r_abs)) + two_al_sqrtpi * (
                    3.0 / (r2 * r2) + (2.0 * al * al) / r2
                ) * exp_ar2
                di_r = np.einsum("pa,cpqa->cpq", axes_16, r_vec)
                dj_r = np.einsum("qa,cpqa->cpq", axes_16, r_vec)
                contrib = dd_dot[None, :, :] * b_r - (di_r * dj_r) * c_r
                if is_origin_shift:
                    contrib[0, np.arange(16), np.arange(16)] = 0.0
                m_real += contrib

    # 2. Reciprocal-space sum over G != 0 via BLAS-3 (V, M_G) @ (M_G, 256)
    gx_1d = (2.0 * math.pi / lx_f) * np.arange(-ng, ng + 1, dtype=np.float64)
    gy_1d = (2.0 * math.pi / ly_f) * np.arange(-ng, ng + 1, dtype=np.float64)
    gz_1d = (2.0 * math.pi / lz_f) * np.arange(-ng, ng + 1, dtype=np.float64)
    mgx, mgy, mgz = np.meshgrid(gx_1d, gy_1d, gz_1d, indexing="ij")
    g_vecs = np.stack([mgx.reshape(-1), mgy.reshape(-1), mgz.reshape(-1)], axis=1)
    g2 = np.sum(g_vecs * g_vecs, axis=1)
    g2_cut = (2.0 * al * 5.6) ** 2
    mask = (g2 > 1.0e-14) & (g2 <= g2_cut)
    g_keep = g_vecs[mask]
    g2_keep = g2[mask]

    weights_g = (4.0 * math.pi / vol) * np.exp(-g2_keep / (4.0 * al * al)) / g2_keep  # (M_G,)
    f_pg = (axes_16 @ g_keep.T) * np.exp(1.0j * (pos_16 @ g_keep.T)) * np.sqrt(weights_g)[None, :]  # (16, M_G)
    pair_pq_g = (f_pg[:, None, :] * f_pg.conj()[None, :, :]).reshape(256, -1)  # (256, M_G)
    cell_phase = np.exp(1.0j * (dc_vecs @ g_keep.T))  # (V, M_G)
    m_recip = np.real(cell_phase @ pair_pq_g.T).reshape(n_cells, 16, 16)

    # Interaction of every moment with its own periodic images (tin-foil Ewald, sigma_i^2 == 1): the trace of the
    # self tensor is -4 pi / V, so its <111> projection is -4 pi / (3 V) for every orthorhombic supercell.
    e_const_per_spin_K = -0.5 * pref_dip * (4.0 * math.pi / (3.0 * vol))

    # 3. G = 0 macroscopic shape-demagnetizing energy term (+(4 pi / V) d_p . N_d d_q)
    m_demag = np.zeros((16, 16), dtype=np.float64)
    if float(np.max(nd_3)) > 0.0:
        d_nd_d = (axes_16 * nd_3[None, :]) @ axes_16.T  # (16, 16)
        m_demag = (4.0 * math.pi / vol) * d_nd_d
        # Diagonal self-term (i == j, sigma_i^2 == 1): 0.5 * pref_dip * (4pi/V) * mean_p(d_p . N_d d_p)
        e_const_per_spin_K += 0.5 * pref_dip * (4.0 * math.pi / vol) * (float(np.sum(nd_3)) / 3.0)

    k_tot = pref_dip * (m_real + m_recip + m_demag[None, :, :]).reshape(lx_i, ly_i, lz_i, 16, 16)
    # Enforce exact lattice-inversion symmetry K[dc, p, q] == K[-dc mod L, q, p] and zero self-diagonal
    neg_ix = (-np.arange(lx_i)) % lx_i
    neg_iy = (-np.arange(ly_i)) % ly_i
    neg_iz = (-np.arange(lz_i)) % lz_i
    k_rev = np.transpose(k_tot[np.ix_(neg_ix, neg_iy, neg_iz)], (0, 1, 2, 4, 3))
    k_tot = 0.5 * (k_tot + k_rev)
    k_tot[0, 0, 0, np.arange(16), np.arange(16)] = 0.0
    return np.ascontiguousarray(k_tot, dtype=np.float64), float(e_const_per_spin_K)


def _build_pyrochlore_exchange_kernels_K(
    lx: int,
    ly: int,
    lz: int,
    *,
    J_nn_K: float,
    J2_global_K: float = 0.0,
    J3a_global_K: float = 0.0,
    J3b_global_K: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Constructs O(N) translation-invariant exchange coupling kernels `(kernel_nn_K, kernel_exch_K,
    exch_const_per_spin_K)` of shape `(lx, ly, lz, 16, 16)` for nearest-neighbor `J_1` (`z_1 = 6`),
    2nd-neighbor `J_2` (`z_2 = 12`), and the two symmetry-inequivalent 3rd-neighbor pyrochlore
    shells `J_3a` (`z_3a = 6`, midpoint on an A-site chain) and `J_3b` (`z_3b = 6`, midpoint on a
    16d B-site hexagon center), under `H_exch / k_B = -sum_a J_a sum_{<ij>_a} (S_i . S_j)`.
    """
    pos_16, _ = _pyrochlore_cell_basis_16()
    b4 = np.round(4.0 * pos_16).astype(np.int64)  # (16, 3) in {0, 1, 2, 3}
    a_map: Dict[Tuple[int, int, int], int] = {
        (int(b4[p, 0]), int(b4[p, 1]), int(b4[p, 2])): p for p in range(16)
    }
    b_set = {
        (int((b4[p, 0] + 2) % 4), int((b4[p, 1] + 2) % 4), int((b4[p, 2] + 2) % 4))
        for p in range(16)
    }

    j2_glob = float(J2_global_K)
    j3a_glob = float(J3a_global_K)
    j3b_glob = float(J3b_global_K)

    k_nn = np.zeros((lx, ly, lz, 16, 16), dtype=np.float64)
    k_ex = np.zeros((lx, ly, lz, 16, 16), dtype=np.float64)
    e_const_self_sum = 0.0

    for p in range(16):
        bp = b4[p]
        for vx in range(-2, 3):
            for vy in range(-2, 3):
                for vz in range(-2, 3):
                    r2 = vx * vx + vy * vy + vz * vz
                    if r2 not in (2, 6, 8):
                        continue
                    wx = int(bp[0]) - vx
                    wy = int(bp[1]) - vy
                    wz = int(bp[2]) - vz
                    q_key = (wx % 4, wy % 4, wz % 4)
                    if q_key not in a_map:
                        continue
                    q = a_map[q_key]
                    bq = b4[q]
                    # Cell offset c_q of site q relative to cell (0,0,0) of site p:
                    # w = 4 * c_q + b_q  =>  delta_c = (0 - c_q) mod L = (-c_q) mod L
                    cq_x = (wx - int(bq[0])) // 4
                    cq_y = (wy - int(bq[1])) // 4
                    cq_z = (wz - int(bq[2])) // 4
                    dx = (-cq_x) % lx
                    dy = (-cq_y) % ly
                    dz = (-cq_z) % lz
                    dd = 1.0 if p % 4 == q % 4 else -1.0 / 3.0  # d_p . d_q of the <111> axes, without rounding

                    if r2 == 2:
                        w_val = float(J_nn_K)  # == -J_1 d_p . d_q, d_p . d_q = -1/3
                        if dx == 0 and dy == 0 and dz == 0 and q == p:
                            e_const_self_sum += 0.5 * w_val
                        else:
                            k_nn[dx, dy, dz, p, q] += w_val
                            k_ex[dx, dy, dz, p, q] += w_val
                    elif r2 == 6:
                        if abs(j2_glob) > 0.0:
                            w_val = -j2_glob * dd
                            if dx == 0 and dy == 0 and dz == 0 and q == p:
                                e_const_self_sum += 0.5 * w_val
                            else:
                                k_ex[dx, dy, dz, p, q] += w_val
                    elif r2 == 8:
                        mid_key = (
                            (int(bp[0]) - vx // 2) % 4,
                            (int(bp[1]) - vy // 2) % 4,
                            (int(bp[2]) - vz // 2) % 4,
                        )
                        if mid_key in a_map:
                            w_val = -j3a_glob * dd
                        elif mid_key in b_set:
                            w_val = -j3b_glob * dd
                        else:
                            continue
                        if abs(w_val) > 0.0:
                            if dx == 0 and dy == 0 and dz == 0 and q == p:
                                e_const_self_sum += 0.5 * w_val
                            else:
                                k_ex[dx, dy, dz, p, q] += w_val

    return k_nn, k_ex, float(e_const_self_sum / 16.0)


def build_ewald_dipolar_matrix_K(
    positions: np.ndarray,
    easy_axes: np.ndarray,
    box_lengths: Sequence[float],
    D_dipolar_K: float,
    *,
    demag_factor: float | Sequence[float] = 0.0,
    alpha: float | None = None,
    n_real_cut: int | None = None,
    n_recip_cut: int | None = None,
) -> np.ndarray:
    r"""
    Computes the exact 3D periodic Ewald-summed dipolar Ising interaction matrix `M_{ij}^{\mathrm{dip}}` [`K`]
    with optional macroscopic shape-demagnetization factor `demag_factor` (`0.0` = conducting "tin-foil"
    default, `1/3` = sphere in vacuum, or `(N_x, N_y, N_z)` ellipsoid) in cubic unit-cell units
    (`r_{\mathrm{nn}} = \sqrt{2} / 4`):

        M_{ij}^{\mathrm{dip}} = D r_{\mathrm{nn}}^3 (-\hat{\mathbf{d}}_i \cdot \nabla_i)(\hat{\mathbf{d}}_j \cdot \nabla_j) \psi_{\mathrm{Ewald}}(\mathbf{r}_i - \mathbf{r}_j)
                              = D r_{\mathrm{nn}}^3 \left[
                                  \sum_{\mathbf{n} \in \mathbb{Z}^3} \Big( (\hat{\mathbf{d}}_i \cdot \hat{\mathbf{d}}_j) B(R) - (\hat{\mathbf{d}}_i \cdot \mathbf{R})(\hat{\mathbf{d}}_j \cdot \mathbf{R}) C(R) \Big)
                                  + \frac{4\pi}{V} \sum_{\mathbf{G} \neq \mathbf{0}} \frac{(\hat{\mathbf{d}}_i \cdot \mathbf{G})(\hat{\mathbf{d}}_j \cdot \mathbf{G})}{G^2} e^{-G^2 / (4\alpha^2)} \cos(\mathbf{G} \cdot \mathbf{r}_{ij})
                                  + \frac{4\pi}{V} (\hat{\mathbf{d}}_i \cdot \mathbf{N}_d \hat{\mathbf{d}}_j)
                                \right]
    for `i != j` (`M_{ii} == 0`). Mathematically invariant to Ewald parameter `\alpha > 0`!
    """
    nd_3 = _parse_demag_factor(demag_factor)
    d_val = float(D_dipolar_K)
    if not math.isfinite(d_val):
        raise ValueError(f"D_dipolar_K must be finite, got {D_dipolar_K!r}.")
    if alpha is not None and (not math.isfinite(float(alpha)) or float(alpha) <= 0.0):
        raise ValueError(f"alpha must be finite and positive, got {alpha!r}.")
    n_s = positions.shape[0]
    if abs(d_val) <= 1.0e-15:
        return np.zeros((n_s, n_s), dtype=np.float64)

    lx, ly, lz = float(box_lengths[0]), float(box_lengths[1]), float(box_lengths[2])
    if not (math.isfinite(lx) and math.isfinite(ly) and math.isfinite(lz) and lx > 0.0 and ly > 0.0 and lz > 0.0):
        raise ValueError(f"box_lengths must be finite and positive, got {box_lengths!r}.")
    vol = lx * ly * lz
    l_min = min(lx, ly, lz)
    al = float(2.8 / l_min) if alpha is None else float(alpha)
    # Ensure erfc(al * R_cut) < 10^-15  =>  al * R_cut >= 4.2
    nr = max(3, int(math.ceil(4.5 / (al * l_min)))) if n_real_cut is None else int(n_real_cut)
    # Ensure exp(-G_cut^2 / (4 al^2)) < 10^-15 => G_cut >= 2 * al * 6.0
    l_max = max(lx, ly, lz)
    ng = max(6, int(math.ceil(12.0 * al * l_max / (2.0 * math.pi)))) if n_recip_cut is None else int(n_recip_cut)

    r_nn3 = (math.sqrt(2.0) / 4.0) ** 3
    pref_dip = d_val * r_nn3
    two_al_sqrtpi = 2.0 * al / math.sqrt(math.pi)

    # Pairwise displacement tensor dr[i, j, 3] = r_i - r_j
    dr_base = positions[:, None, :] - positions[None, :, :]  # (N, N, 3)
    dd_dot = easy_axes @ easy_axes.T  # (N, N)
    m_ewald = np.zeros((n_s, n_s), dtype=np.float64)

    # 1. Real-space lattice sum over n in [-nr, nr]^3
    for nx in range(-nr, nr + 1):
        for ny in range(-nr, nr + 1):
            for nz in range(-nr, nr + 1):
                shift = np.array([nx * lx, ny * ly, nz * lz], dtype=np.float64)
                r_vec = dr_base + shift[None, None, :]
                r2 = np.sum(r_vec * r_vec, axis=2)
                if nx == 0 and ny == 0 and nz == 0:
                    np.fill_diagonal(r2, 1.0)  # mask diagonal
                r_abs = np.sqrt(r2)
                # Spherical pruning for speed when al * r_min > 5.2
                if float(np.min(r_abs)) * al > 5.5:
                    continue
                erfc_ar = _ERFC_VEC(al * r_abs)
                exp_ar2 = np.exp(-(al * al) * r2)
                b_r = erfc_ar / (r2 * r_abs) + two_al_sqrtpi * exp_ar2 / r2
                c_r = (3.0 * erfc_ar / (r2 * r2 * r_abs)) + two_al_sqrtpi * (
                    3.0 / (r2 * r2) + (2.0 * al * al) / r2
                ) * exp_ar2
                di_r = np.einsum("ia,ija->ij", easy_axes, r_vec)
                dj_r = np.einsum("ja,ija->ij", easy_axes, r_vec)
                contrib = dd_dot * b_r - (di_r * dj_r) * c_r
                if nx == 0 and ny == 0 and nz == 0:
                    np.fill_diagonal(contrib, 0.0)
                m_ewald += contrib

    # 2. Reciprocal-space sum over G = 2 pi (mx/Lx, my/Ly, mz/Lz) != 0
    # Use structure-factor outer product:
    #   sum_{G != 0} (4 pi / V) (e^{-G^2/(4 al^2)} / G^2) Re[ (d_i . G e^{i G.r_i}) (d_j . G e^{-i G.r_j}) ]!
    # That reduces O(N^2 * N_G) -> O(N * N_G)!!
    gx_1d = (2.0 * math.pi / lx) * np.arange(-ng, ng + 1, dtype=np.float64)
    gy_1d = (2.0 * math.pi / ly) * np.arange(-ng, ng + 1, dtype=np.float64)
    gz_1d = (2.0 * math.pi / lz) * np.arange(-ng, ng + 1, dtype=np.float64)
    gx, gy, gz = np.meshgrid(gx_1d, gy_1d, gz_1d, indexing="ij")
    g_vecs = np.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], axis=1)
    g2 = np.sum(g_vecs * g_vecs, axis=1)
    # Filter 0 < G^2 <= (2 * al * 6.0)^2
    g2_cut = (2.0 * al * 5.6) ** 2
    mask = (g2 > 1.0e-14) & (g2 <= g2_cut)
    g_keep = g_vecs[mask]  # (M_G, 3)
    g2_keep = g2[mask]  # (M_G,)

    weights_g = (4.0 * math.pi / vol) * np.exp(-g2_keep / (4.0 * al * al)) / g2_keep  # (M_G,)
    d_dot_g = easy_axes @ g_keep.T  # (N, M_G)
    phase_ir = np.exp(1.0j * (positions @ g_keep.T))  # (N, M_G)
    f_ig = d_dot_g * phase_ir * np.sqrt(weights_g)[None, :]  # (N, M_G)
    recip_mat = np.real(f_ig @ f_ig.conj().T)
    np.fill_diagonal(recip_mat, 0.0)

    demag_mat = np.zeros((n_s, n_s), dtype=np.float64)
    if float(np.max(nd_3)) > 0.0:
        demag_mat = (4.0 * math.pi / vol) * ((easy_axes * nd_3[None, :]) @ easy_axes.T)
        np.fill_diagonal(demag_mat, 0.0)

    m_tot = pref_dip * (m_ewald + recip_mat + demag_mat)
    m_tot = 0.5 * (m_tot + m_tot.T)
    np.fill_diagonal(m_tot, 0.0)
    return m_tot


class PyrochloreSpinIceModel:
    """
    3D Cubic FCC Pyrochlore Nearest-Neighbor, Further-Neighbor (`J_2, J_{3a}, J_{3b}`), &
    3D Ewald Dipolar (with optional shape demagnetization `N_d`) Spin-Ice Lattice & Deterministic
    CMC Solver (`N = 16 L_x L_y L_z` spins, `N_tet = 8 L_x L_y L_z` corner-sharing tetrahedra).

    Uses an O(N)-memory translation-invariant coupling kernel `(L_x, L_y, L_z, 16, 16)` so large
    supercells (`L = 8`, `N = 8,192+`) run without O(N^2) matrix allocation; dense `m_*_K`
    matrices remain available as lazy properties for backward compatibility.
    """

    def __init__(
        self,
        lx: int = 2,
        ly: int | None = None,
        lz: int | None = None,
        *,
        J_global_K: float | None = None,
        D_dipolar_K: float | None = None,
        J_nn_override_K: float | None = None,
        J2_global_K: float | None = None,
        J3a_global_K: float | None = None,
        J3b_global_K: float | None = None,
        demag_factor: float | Sequence[float] = 0.0,
        field_tesla: Sequence[float] = (0.0, 0.0, 0.0),
        mu_eff_muB: float | None = None,
        lattice_a_angstrom: float | None = None,
        material_preset: str | None = None,
        ewald_alpha: float | None = None,
    ) -> None:
        j2_val = 0.0 if J2_global_K is None else float(J2_global_K)
        j3a_val = 0.0 if J3a_global_K is None else float(J3a_global_K)
        j3b_val = 0.0 if J3b_global_K is None else float(J3b_global_K)
        if material_preset is not None:
            key = str(material_preset).strip().lower().replace("-", "_")
            if key not in SPIN_ICE_MATERIAL_PRESETS:
                raise ValueError(
                    f"Unknown material_preset={material_preset!r}; supported: {sorted(SPIN_ICE_MATERIAL_PRESETS)}"
                )
            p_cfg = SPIN_ICE_MATERIAL_PRESETS[key]
            J_global_K = float(p_cfg["J_global_K"]) if J_global_K is None else float(J_global_K)
            D_dipolar_K = float(p_cfg["D_dipolar_K"]) if D_dipolar_K is None else float(D_dipolar_K)
            mu_eff_muB = float(p_cfg["mu_eff_muB"]) if mu_eff_muB is None else float(mu_eff_muB)
            lattice_a_angstrom = (
                float(p_cfg["lattice_a_angstrom"]) if lattice_a_angstrom is None else float(lattice_a_angstrom)
            )
            if J2_global_K is None:
                j2_val = float(p_cfg.get("J2_global_K", 0.0))
            if J3a_global_K is None:
                j3a_val = float(p_cfg.get("J3a_global_K", 0.0))
            if J3b_global_K is None:
                j3b_val = float(p_cfg.get("J3b_global_K", 0.0))
            self.preset_name = str(p_cfg["name"])
        else:
            J_global_K = -3.72 if J_global_K is None else float(J_global_K)
            D_dipolar_K = 1.41 if D_dipolar_K is None else float(D_dipolar_K)
            mu_eff_muB = 10.0 if mu_eff_muB is None else float(mu_eff_muB)
            lattice_a_angstrom = 10.124 if lattice_a_angstrom is None else float(lattice_a_angstrom)
            self.preset_name = "custom_pyrochlore_spin_ice"

        self.lx = int(lx)
        self.ly = int(lx if ly is None else ly)
        self.lz = int(lx if lz is None else lz)
        if self.lx < 1 or self.ly < 1 or self.lz < 1:
            raise ValueError(f"Supercell dimensions must be >= 1, got ({self.lx}, {self.ly}, {self.lz})")

        self.J_global_K = float(J_global_K)
        self.J2_global_K = float(j2_val)
        self.J3a_global_K = float(j3a_val)
        self.J3b_global_K = float(j3b_val)
        self.D_dipolar_K = float(D_dipolar_K)
        self.demag_factor = _parse_demag_factor(demag_factor)
        self.J_nn_K = float(self.J_global_K / 3.0 if J_nn_override_K is None else J_nn_override_K)
        self.D_nn_K = (5.0 / 3.0) * self.D_dipolar_K
        self.J_eff_K = self.J_nn_K + self.D_nn_K
        self.mu_eff_muB = float(mu_eff_muB)
        self.lattice_a_angstrom = float(lattice_a_angstrom)
        self.field_tesla = np.asarray(field_tesla, dtype=np.float64).reshape(3).copy()
        for name in (
            "J_global_K", "J2_global_K", "J3a_global_K", "J3b_global_K", "D_dipolar_K", "J_nn_K", "mu_eff_muB",
            "lattice_a_angstrom", "field_tesla",
        ):
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name} must be finite, got {getattr(self, name)!r}.")
        if self.mu_eff_muB <= 0.0:
            raise ValueError(f"mu_eff_muB must be strictly positive, got {self.mu_eff_muB!r}.")
        if self.lattice_a_angstrom <= 0.0:
            raise ValueError(f"lattice_a_angstrom must be strictly positive, got {self.lattice_a_angstrom!r}.")
        if ewald_alpha is not None and (not math.isfinite(float(ewald_alpha)) or float(ewald_alpha) <= 0.0):
            raise ValueError(f"ewald_alpha must be finite and positive, got {ewald_alpha!r}.")

        # Build 16 * Lx * Ly * Lz sites, 4 * Lx * Ly * Lz up-tetrahedra, 4 * Lx * Ly * Lz down-tetrahedra
        n_cells = self.lx * self.ly * self.lz
        n_fcc = 4 * n_cells
        self.n_spins = 16 * n_cells
        self.n_tet = 8 * n_cells

        positions = np.zeros((self.n_spins, 3), dtype=np.float64)
        sublattices = np.zeros(self.n_spins, dtype=np.int64)
        easy_axes = np.zeros((self.n_spins, 3), dtype=np.float64)

        # Map exact fractional coordinates * 4 (integer grid mod (4 Lx, 4 Ly, 4 Lz)) -> site index!
        gx, gy, gz = 4 * self.lx, 4 * self.ly, 4 * self.lz
        coord_to_site: Dict[Tuple[int, int, int], int] = {}
        fcc_origins_int: List[Tuple[int, int, int]] = []

        site_id = 0
        for ix in range(self.lx):
            for iy in range(self.ly):
                for iz in range(self.lz):
                    cell_vec = np.array([float(ix), float(iy), float(iz)], dtype=np.float64)
                    for f_id in range(4):
                        f_pos = cell_vec + _FCC_OFFSETS[f_id]
                        fx_i = int(round(4.0 * f_pos[0])) % gx
                        fy_i = int(round(4.0 * f_pos[1])) % gy
                        fz_i = int(round(4.0 * f_pos[2])) % gz
                        fcc_origins_int.append((fx_i, fy_i, fz_i))
                        for mu in range(4):
                            pos = f_pos + _PYRO_BASIS[mu]
                            positions[site_id] = pos
                            sublattices[site_id] = mu
                            easy_axes[site_id] = PYROCHLORE_EASY_AXES[mu]
                            px = (fx_i + int(round(4.0 * _PYRO_BASIS[mu, 0]))) % gx
                            py_i = (fy_i + int(round(4.0 * _PYRO_BASIS[mu, 1]))) % gy
                            pz = (fz_i + int(round(4.0 * _PYRO_BASIS[mu, 2]))) % gz
                            coord_to_site[(px, py_i, pz)] = site_id
                            site_id += 1

        self.positions = positions
        self.sublattices = sublattices
        self.easy_axes = easy_axes
        self.box_lengths = (float(self.lx), float(self.ly), float(self.lz))

        # First n_fcc tetrahedra are UP-tetrahedra; next n_fcc are DOWN-tetrahedra
        tet_spins: List[Tuple[int, int, int, int]] = []
        spin_tets_list: List[List[int]] = [[-1, -1] for _ in range(self.n_spins)]

        basis_int = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
        for t_up_id, (fx_i, fy_i, fz_i) in enumerate(fcc_origins_int):
            sp4 = tuple(
                coord_to_site[((fx_i + bx) % gx, (fy_i + by) % gy, (fz_i + bz) % gz)]
                for (bx, by, bz) in basis_int
            )
            tet_spins.append(sp4)  # type: ignore[arg-type]
            for s in sp4:
                spin_tets_list[s][0] = t_up_id

        for idx_dn, (fx_i, fy_i, fz_i) in enumerate(fcc_origins_int):
            t_dn_id = n_fcc + idx_dn
            sp4_dn = tuple(
                coord_to_site[((fx_i - bx) % gx, (fy_i - by) % gy, (fz_i - bz) % gz)]
                for (bx, by, bz) in basis_int
            )
            tet_spins.append(sp4_dn)  # type: ignore[arg-type]
            for s in sp4_dn:
                spin_tets_list[s][1] = t_dn_id

        self.tet_spins: List[Tuple[int, int, int, int]] = tet_spins
        self.spin_tets: List[Tuple[int, int]] = [(st[0], st[1]) for st in spin_tets_list]

        # Build O(N)-memory translation-invariant exchange & Ewald dipolar kernels [K]
        self.kernel_nn_K, self.kernel_exch_K, exch_const_per_spin = _build_pyrochlore_exchange_kernels_K(
            self.lx,
            self.ly,
            self.lz,
            J_nn_K=self.J_nn_K,
            J2_global_K=self.J2_global_K,
            J3a_global_K=self.J3a_global_K,
            J3b_global_K=self.J3b_global_K,
        )
        self.kernel_dipolar_K, dip_const_per_spin = build_ewald_dipolar_kernel_K(
            self.lx,
            self.ly,
            self.lz,
            self.D_dipolar_K,
            demag_factor=self.demag_factor,
            alpha=ewald_alpha,
        )
        self.kernel_total_K = np.ascontiguousarray(self.kernel_exch_K + self.kernel_dipolar_K, dtype=np.float64)
        self.e_const_per_spin_K = float(exch_const_per_spin + dip_const_per_spin)
        self.e_const_K = float(self.n_spins) * self.e_const_per_spin_K
        # Pre-transposed flat kernel for C++20 kernel CMC: ((q * n_cells + dc) << 4) + p
        self._kernel_q_dc_p_K = np.ascontiguousarray(
            np.transpose(self.kernel_total_K, (4, 0, 1, 2, 3)), dtype=np.float64
        ).reshape(-1)

        self._m_nn_K_cache: np.ndarray | None = None
        self._m_exch_K_cache: np.ndarray | None = None
        self._m_dipolar_K_cache: np.ndarray | None = None
        self._m_total_K_cache: np.ndarray | None = None

        # Local Zeeman h_i [K] in -sum_i h_i sigma_i
        mub_over_kb = MUB_MEV_PER_T / KB_MEV_PER_K  # 0.671713816... K / (mu_B * T)
        self.h_zeeman_K = (self.mu_eff_muB * mub_over_kb) * (self.easy_axes @ self.field_tesla)

    @property
    def m_nn_K(self) -> np.ndarray:
        if self._m_nn_K_cache is None:
            self._m_nn_K_cache = _expand_translation_kernel_to_dense(self.kernel_nn_K)
        return self._m_nn_K_cache

    @property
    def m_exch_K(self) -> np.ndarray:
        if self._m_exch_K_cache is None:
            self._m_exch_K_cache = _expand_translation_kernel_to_dense(self.kernel_exch_K)
        return self._m_exch_K_cache

    @property
    def m_dipolar_K(self) -> np.ndarray:
        if self._m_dipolar_K_cache is None:
            self._m_dipolar_K_cache = _expand_translation_kernel_to_dense(self.kernel_dipolar_K)
        return self._m_dipolar_K_cache

    @property
    def m_total_K(self) -> np.ndarray:
        if self._m_total_K_cache is None:
            self._m_total_K_cache = _expand_translation_kernel_to_dense(self.kernel_total_K)
        return self._m_total_K_cache

    def _matvec_kernel_total(self, sig_f: np.ndarray) -> np.ndarray:
        """Exact O(N log N) periodic convolution `M_total @ sig_f` via 3D FFT (zero O(N^2) allocation)."""
        return self._matvec_kernel(self.kernel_total_K, sig_f)

    def _matvec_kernel(self, kernel: np.ndarray, sig_f: np.ndarray) -> np.ndarray:
        """`_matvec_kernel_total` for any translation kernel of shape `(lx, ly, lz, 16, 16)`."""
        sig_4d = np.asarray(sig_f, dtype=np.float64).reshape(self.lx, self.ly, self.lz, 16)
        fft_sig = np.fft.rfftn(sig_4d, axes=(0, 1, 2))
        fft_k = np.fft.rfftn(kernel, axes=(0, 1, 2))
        fft_out = np.einsum("xyzpq,xyzq->xyzp", fft_k, fft_sig)
        return np.fft.irfftn(fft_out, s=(self.lx, self.ly, self.lz), axes=(0, 1, 2)).reshape(self.n_spins)

    def audit_ewald_alpha_invariance(
        self,
        alpha_a: float | None = None,
        alpha_b: float | None = None,
    ) -> Dict[str, Any]:
        """Verifies that the 3D Ewald dipolar coupling kernel is invariant to splitting `\alpha`."""
        l_min = min(self.box_lengths)
        a1 = float(2.1 / l_min) if alpha_a is None else float(alpha_a)
        a2 = float(3.4 / l_min) if alpha_b is None else float(alpha_b)
        d_probe = max(1.0, abs(self.D_dipolar_K))
        k1, _ = build_ewald_dipolar_kernel_K(
            self.lx, self.ly, self.lz, d_probe, demag_factor=self.demag_factor, alpha=a1
        )
        k2, _ = build_ewald_dipolar_kernel_K(
            self.lx, self.ly, self.lz, d_probe, demag_factor=self.demag_factor, alpha=a2
        )
        max_diff = float(np.max(np.abs(k1 - k2)))
        return {
            "alpha_a": a1,
            "alpha_b": a2,
            "max_abs_diff_K": max_diff,
            "ewald_invariant": bool(max_diff < 1.0e-11),
        }

    # ------------------------------------------------------------------
    # Exact 2^16 = 65,536 Full-Enumeration Boltzmann Reference (L = 1x1x1)
    # ------------------------------------------------------------------

    def exact_partition_function_thermodynamics(
        self,
        temperatures_K: Sequence[float],
    ) -> Dict[str, Any]:
        """
        Exact full-Hilbert-space (`2^{16} = 65,536` states on `1 x 1 x 1` cubic cell) Boltzmann
        partition function reference for machine-precision validation of deterministic CMC!
        """
        if self.n_spins > 20:
            raise ValueError(
                f"Exact full-enumeration partition function is restricted to n_spins <= 20 (got {self.n_spins}); "
                "use run_cmc() for larger pyrochlore supercells."
            )
        n_s = self.n_spins
        n_states = 1 << n_s
        ints = np.arange(n_states, dtype=np.uint32)[:, None]
        bits = (ints >> np.arange(n_s, dtype=np.uint32)[None, :]) & 1
        sigmas = np.where(bits == 0, 1.0, -1.0)  # (2^N, N)

        # Energy E(sigma) = 0.5 * sum_{i,j} sigma_i M_{ij} sigma_j - sum_i h_i sigma_i + e_const_K
        ms = sigmas @ self.m_total_K  # (2^N, N)
        energies = 0.5 * np.sum(sigmas * ms, axis=1) - (sigmas @ self.h_zeeman_K) + self.e_const_K  # (2^N,)
        e_min = float(np.min(energies))
        gs_deg = int(np.sum(np.abs(energies - e_min) < 1.0e-9))

        # Tetrahedron ice-rule & monopole counts per microstate
        ice_frac = np.zeros(n_states, dtype=np.float64)
        m1_frac = np.zeros(n_states, dtype=np.float64)
        m2_frac = np.zeros(n_states, dtype=np.float64)
        for sp4 in self.tet_spins:
            tsum = np.abs(sigmas[:, sp4[0]] + sigmas[:, sp4[1]] + sigmas[:, sp4[2]] + sigmas[:, sp4[3]])
            ice_frac += (tsum < 0.5).astype(np.float64)
            m1_frac += ((tsum > 1.5) & (tsum < 2.5)).astype(np.float64)
            m2_frac += (tsum > 3.5).astype(np.float64)
        ice_frac /= float(self.n_tet)
        m1_frac /= float(self.n_tet)
        m2_frac /= float(self.n_tet)

        mag_vecs = (sigmas @ self.easy_axes) / float(n_s)  # (2^N, 3)
        sub_mags = np.stack(
            [np.mean(sigmas[:, self.sublattices == mu], axis=1) for mu in range(4)],
            axis=1,
        )  # (2^N, 4)

        b_norm = float(np.linalg.norm(self.field_tesla))
        has_b = b_norm > 1.0e-12
        b_hat = (self.field_tesla / b_norm) if has_b else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        chi_molar_scale = 3.0 * (self.mu_eff_muB ** 2) * CURIE_CONSTANT_FACTOR_EMU_K_PER_MOL

        t_arr = _positive_temperatures(temperatures_K)
        e_per_spin = np.zeros_like(t_arr)
        cv_per_spin = np.zeros_like(t_arr)
        s_per_spin = np.zeros_like(t_arr)
        ice_out = np.zeros_like(t_arr)
        m1_out = np.zeros_like(t_arr)
        m2_out = np.zeros_like(t_arr)
        mag_out = np.zeros((t_arr.size, 3), dtype=np.float64)
        sub_out = np.zeros((t_arr.size, 4), dtype=np.float64)
        chi_tensor_out = np.zeros((t_arr.size, 3, 3), dtype=np.float64)
        chi_iso_out = np.zeros_like(t_arr)
        chi_par_out = np.zeros_like(t_arr)

        for it, t_val in enumerate(t_arr):
            beta = 1.0 / float(t_val)
            shifted = -beta * (energies - e_min)
            w = np.exp(np.maximum(-700.0, shifted))
            z_sh = float(np.sum(w))
            p = w / z_sh
            e_mean = float(np.sum(p * energies))
            e2_mean = float(np.sum(p * (energies - e_mean) ** 2))
            e_per_spin[it] = e_mean / float(n_s)
            cv_per_spin[it] = beta * beta * e2_mean / float(n_s)
            # Exact Gibbs entropy S / (N k_B) = (ln Z + beta <E>) / N
            ln_z = math.log(z_sh) - beta * e_min
            s_per_spin[it] = (ln_z + beta * e_mean) / float(n_s)
            ice_out[it] = float(np.sum(p * ice_frac))
            m1_out[it] = float(np.sum(p * m1_frac))
            m2_out[it] = float(np.sum(p * m2_frac))
            m_mean = p @ mag_vecs
            mag_out[it] = m_mean
            sub_out[it] = p @ sub_mags
            dm = mag_vecs - m_mean[None, :]
            cov_m = (dm * p[:, None]).T @ dm
            chi_t = beta * float(n_s) * cov_m
            chi_tensor_out[it] = chi_t
            chi_iso_out[it] = float(np.trace(chi_t)) / 3.0
            chi_par_out[it] = float(b_hat @ chi_t @ b_hat) if has_b else chi_iso_out[it]

        return {
            "n_spins": n_s,
            "ground_energy_per_spin_K": e_min / float(n_s),
            "ground_state_degeneracy": gs_deg,
            "exact_residual_entropy_per_spin_kB": math.log(max(1, gs_deg)) / float(n_s),
            "pauling_estimate_kB": 0.5 * math.log(1.5),
            "temperatures_K": t_arr.tolist(),
            "energy_per_spin_K": e_per_spin.tolist(),
            "specific_heat_per_spin_kB": cv_per_spin.tolist(),
            "entropy_per_spin_kB": s_per_spin.tolist(),
            "ice_rule_fraction": ice_out.tolist(),
            "single_monopole_density": m1_out.tolist(),
            "double_monopole_density": m2_out.tolist(),
            "magnetization_vec_per_spin": mag_out.tolist(),
            "sublattice_magnetization_per_spin": sub_out.tolist(),
            "chi_spin_tensor_per_K": chi_tensor_out.tolist(),
            "chi_iso_per_K": chi_iso_out.tolist(),
            "chi_parallel_per_K": chi_par_out.tolist(),
            "chi_tensor_emu_per_mol_spin": (chi_molar_scale * chi_tensor_out).tolist(),
            "chi_iso_emu_per_mol_spin": (chi_molar_scale * chi_iso_out).tolist(),
            "chi_parallel_emu_per_mol_spin": (chi_molar_scale * chi_par_out).tolist(),
        }

    # ------------------------------------------------------------------
    # Pure-Python Bit-for-Bit Deterministic CMC Fallback + C++20 Dispatcher
    # ------------------------------------------------------------------

    def _run_cmc_python(
        self,
        t_desc: np.ndarray,
        *,
        n_therm: int,
        n_meas: int,
        chunk_sweeps: int,
        loop_moves_per_sweep: int,
        enable_loop_updates: bool,
        enable_bkl_low_t: bool,
        record_low_t_corr: bool,
        dense_low_t_corr: bool = True,
        max_corr_snapshots: int = 128,
        master_seed: int,
        snapshot_stride: int = 0,
        max_snapshots_per_T: int = 64,
        initial_sigmas: np.ndarray | None = None,
    ) -> Dict[str, Any]:
        """Pure-Python deterministic O(N)-kernel CMC matching `cpp/spin_ice_eigen.hpp` bit-for-bit."""
        t0 = time.perf_counter()
        n_s = self.n_spins
        n_tet = self.n_tet
        n_half = n_tet // 2
        n_t = int(t_desc.size)
        lx, ly, lz = self.lx, self.ly, self.lz
        total_sweeps = max(1, int(n_therm) + int(n_meas))
        eff_chunk = max(1, int(chunk_sweeps))
        n_bins = 10
        betas = 1.0 / t_desc

        # Precompute cell indices for O(N) column lookup without O(N^2) matrix allocation
        gx_c, gy_c, gz_c = np.meshgrid(
            np.arange(lx, dtype=np.int64),
            np.arange(ly, dtype=np.int64),
            np.arange(lz, dtype=np.int64),
            indexing="ij",
        )
        cx_all = gx_c.reshape(-1)
        cy_all = gy_c.reshape(-1)
        cz_all = gz_c.reshape(-1)
        k_tot = self.kernel_total_K  # (lx, ly, lz, 16, 16)

        def kernel_col(j_idx: int) -> np.ndarray:
            cj = j_idx >> 4
            qj = j_idx & 15
            dx = (cx_all - int(cx_all[cj])) % lx
            dy = (cy_all - int(cy_all[cj])) % ly
            dz = (cz_all - int(cz_all[cj])) % lz
            return k_tot[dx, dy, dz, :, qj].reshape(n_s)

        def kernel_entry(i_idx: int, j_idx: int) -> float:
            ci, pi = i_idx >> 4, i_idx & 15
            cj, qj = j_idx >> 4, j_idx & 15
            dx = (int(cx_all[ci]) - int(cx_all[cj])) % lx
            dy = (int(cy_all[ci]) - int(cy_all[cj])) % ly
            dz = (int(cz_all[ci]) - int(cz_all[cj])) % lz
            return float(k_tot[dx, dy, dz, pi, qj])

        # Initialize replicas identically to C++20
        sigmas: List[np.ndarray] = []
        fields: List[np.ndarray] = []
        tet_sums: List[List[int]] = []
        energies: List[float] = []
        sub_sums: List[List[int]] = []

        init_arr: np.ndarray | None = None
        if initial_sigmas is not None:
            arr = np.asarray(initial_sigmas, dtype=np.int8)
            if arr.ndim == 1 and arr.size == n_s:
                init_arr = np.where(arr >= 0, np.int8(1), np.int8(-1))
            elif arr.ndim == 2 and arr.shape == (n_t, n_s):
                init_arr = np.where(arr >= 0, np.int8(1), np.int8(-1))
            else:
                raise ValueError(
                    f"initial_sigmas must have shape ({n_s},) or ({n_t}, {n_s}), got {arr.shape}"
                )

        init_seed_base = (int(master_seed) ^ 0xA5A5F0F012345678) & _U64_MASK
        for k in range(n_t):
            if init_arr is not None:
                sig = (init_arr if init_arr.ndim == 1 else init_arr[k]).copy()
            else:
                irng = _PySpinIceSplitMix64(init_seed_base, k, 0)
                sig = np.array([1 if irng.next_bit() == 0 else -1 for _ in range(n_s)], dtype=np.int8)
            sv = sig.astype(np.float64)
            # Summed column by column like the C++ engine (not by FFT): degenerate models need the same rounding.
            m_sv = np.zeros(n_s, dtype=np.float64)
            for j_sp in range(n_s):
                m_sv += sv[j_sp] * kernel_col(j_sp)
            fld = m_sv - self.h_zeeman_K
            en = 0.5 * float(sv @ m_sv) - float(self.h_zeeman_K @ sv) + self.e_const_K
            ts = [int(sig[sp4[0]]) + int(sig[sp4[1]]) + int(sig[sp4[2]]) + int(sig[sp4[3]]) for sp4 in self.tet_spins]
            ss = [int(np.sum(sig[mu::4], dtype=np.int64)) for mu in range(4)]
            sigmas.append(sig)
            fields.append(fld)
            tet_sums.append(ts)
            energies.append(en)
            sub_sums.append(ss)

        bin_cnt = np.zeros((n_t, n_bins), dtype=np.float64)
        bin_e1 = np.zeros((n_t, n_bins), dtype=np.float64)
        bin_e2 = np.zeros((n_t, n_bins), dtype=np.float64)
        bin_ice = np.zeros((n_t, n_bins), dtype=np.float64)
        bin_m1 = np.zeros((n_t, n_bins), dtype=np.float64)
        bin_m2 = np.zeros((n_t, n_bins), dtype=np.float64)
        bin_mag = np.zeros((n_t, n_bins, 3), dtype=np.float64)
        bin_mag_outer = np.zeros((n_t, n_bins, 3, 3), dtype=np.float64)
        bin_sub = np.zeros((n_t, n_bins, 4), dtype=np.float64)

        total_single_flips = 0
        total_bkl_jumps = 0
        total_loop_attempts = 0
        total_loop_accepts = 0
        use_dense_corr = bool(record_low_t_corr and dense_low_t_corr)
        use_snap_corr = bool(record_low_t_corr and (not dense_low_t_corr) and int(max_corr_snapshots) > 0)
        corr_sum = np.zeros((n_s, n_s), dtype=np.float64) if use_dense_corr else None
        corr_samples = 0
        low_t_corr_snaps: List[np.ndarray] = []
        corr_snap_stride = max(1, -(-int(n_meas) // max(1, int(max_corr_snapshots)))) if use_snap_corr else 1
        sampled_sigmas: List[List[np.ndarray]] = [[] for _ in range(n_t)]

        swap_acc = np.zeros(max(0, n_t - 1), dtype=np.float64)
        swap_att = np.zeros(max(0, n_t - 1), dtype=np.float64)
        pos_in_path = [-1] * n_tet
        tet_spins = self.tet_spins
        spin_tets = self.spin_tets
        sub_axes = PYROCHLORE_EASY_AXES  # (4, 3)

        b_norm = float(np.linalg.norm(self.field_tesla))
        has_field_dir = b_norm > 1.0e-12
        b_hat = (self.field_tesla / b_norm) if has_field_dir else np.array([0.0, 0.0, 1.0], dtype=np.float64)

        def flip_spin(k_slot: int, idx: int) -> None:
            sig_k = sigmas[k_slot]
            fld_k = fields[k_slot]
            old_s = int(sig_k[idx])
            de = -2.0 * float(old_s) * float(fld_k[idx])
            sig_k[idx] = -old_s
            energies[k_slot] += de
            fld_k -= (2.0 * float(old_s)) * kernel_col(idx)
            ds = -2 * old_s
            t0_i, t1_i = spin_tets[idx]
            tet_sums[k_slot][t0_i] += ds
            tet_sums[k_slot][t1_i] += ds
            sub_sums[k_slot][idx & 3] += ds

        num_epochs = (total_sweeps + eff_chunk - 1) // eff_chunk
        for epoch in range(num_epochs):
            sw_base = epoch * eff_chunk
            sw_end = min(sw_base + eff_chunk, total_sweeps)
            for k_idx in range(n_t):
                beta = float(betas[k_idx])
                for sw in range(sw_base, sw_end):
                    rng = _PySpinIceSplitMix64(master_seed, k_idx, sw)
                    sig_k = sigmas[k_idx]
                    fld_k = fields[k_idx]
                    ts_k = tet_sums[k_idx]

                    use_bkl_now = False
                    p_buf: np.ndarray | None = None
                    sum_p = 0.0
                    if enable_bkl_low_t:
                        de_all = -2.0 * sig_k.astype(np.float64) * fld_k
                        p_buf = np.where(
                            de_all <= _DE_TIE_K,
                            1.0,
                            np.exp(-np.minimum(700.0, beta * np.maximum(0.0, de_all))),
                        )
                        sum_p = float(np.sum(p_buf))
                        if sum_p < 0.25:
                            use_bkl_now = True

                    if use_bkl_now and p_buf is not None:
                        trials_rem = n_s
                        while trials_rem > 0:
                            p_acc = sum_p / float(n_s)
                            if p_acc <= 1.0e-300:
                                total_bkl_jumps += trials_rem
                                break
                            wait_steps = 0
                            if p_acc < 1.0 - 1.0e-15:
                                u_w = rng.next_uniform_open()
                                denom = math.log1p(-p_acc)
                                wait_d = math.floor(math.log(u_w) / denom) if denom < 0.0 else 0.0
                                wait_steps = int(max(0.0, wait_d)) if wait_d < float(trials_rem) else trials_rem
                            if wait_steps >= trials_rem:
                                total_bkl_jumps += trials_rem
                                break
                            total_bkl_jumps += wait_steps
                            trials_rem -= wait_steps + 1

                            target = rng.next_uniform_open() * sum_p
                            csum = 0.0
                            chosen = n_s - 1
                            for i in range(n_s):
                                csum += float(p_buf[i])
                                if target <= csum:
                                    chosen = i
                                    break
                            flip_spin(k_idx, chosen)
                            total_single_flips += 1
                            if trials_rem > 0:
                                de_all = -2.0 * sig_k.astype(np.float64) * fld_k
                                p_buf = np.where(
                                    de_all <= _DE_TIE_K,
                                    1.0,
                                    np.exp(-np.minimum(700.0, beta * np.maximum(0.0, de_all))),
                                )
                                sum_p = float(np.sum(p_buf))
                    else:
                        for _ in range(n_s):
                            idx = rng.next_index(n_s)
                            de = -2.0 * float(sig_k[idx]) * float(fld_k[idx])
                            if de <= _DE_TIE_K or rng.next_uniform_open() < math.exp(-min(700.0, beta * de)):
                                flip_spin(k_idx, idx)
                                total_single_flips += 1

                    # 2. Short-loop worm updates
                    if enable_loop_updates and loop_moves_per_sweep > 0:
                        for _ in range(loop_moves_per_sweep):
                            total_loop_attempts += 1
                            t_start = rng.next_index(n_tet)
                            orient = 1 if rng.next_bit() == 0 else -1
                            if ts_k[t_start] != 0:
                                continue
                            path_tets: List[int] = []
                            path_spins: List[int] = []
                            t_cur = t_start
                            loop_start_pos = -1
                            aborted = False
                            while True:
                                if ts_k[t_cur] != 0:
                                    aborted = True
                                    break
                                pos_in_path[t_cur] = len(path_tets)
                                path_tets.append(t_cur)
                                eta_t = 1 if t_cur < n_half else -1
                                want_s = orient * eta_t
                                cands: List[int] = []
                                for sp_id in tet_spins[t_cur]:
                                    if int(sig_k[sp_id]) == want_s:
                                        cands.append(sp_id)
                                if len(cands) != 2:
                                    aborted = True
                                    break
                                exit_sp = cands[rng.next_bit()]
                                path_spins.append(exit_sp)
                                a0, a1 = spin_tets[exit_sp]
                                t_next = a1 if a0 == t_cur else a0
                                prev_p = pos_in_path[t_next]
                                if prev_p >= 0:
                                    loop_start_pos = prev_p
                                    break
                                t_cur = t_next

                            for tv in path_tets:
                                pos_in_path[tv] = -1
                            if aborted or loop_start_pos < 0:
                                continue
                            cyc = path_spins[loop_start_pos:]
                            if len(cyc) < 4:
                                continue
                            de_loop = 0.0
                            for sa in cyc:
                                de_loop -= 2.0 * float(sig_k[sa]) * float(fld_k[sa])
                            for ia in range(len(cyc)):
                                sa = cyc[ia]
                                s_a_v = float(sig_k[sa])
                                for ib in range(ia + 1, len(cyc)):
                                    sb = cyc[ib]
                                    de_loop += 4.0 * kernel_entry(sa, sb) * s_a_v * float(sig_k[sb])
                            if de_loop <= _DE_TIE_K or rng.next_uniform_open() < math.exp(-min(700.0, beta * de_loop)):
                                for sa in cyc:
                                    flip_spin(k_idx, sa)
                                total_loop_accepts += 1

                    # 3. Measurement
                    if sw >= n_therm and n_meas > 0:
                        m_idx = sw - n_therm
                        b_id = min(n_bins - 1, (m_idx * n_bins) // max(1, n_meas))
                        en_k = energies[k_idx]
                        bin_cnt[k_idx, b_id] += 1.0
                        bin_e1[k_idx, b_id] += en_k
                        bin_e2[k_idx, b_id] += en_k * en_k
                        n_ice = sum(1 for s in ts_k if s == 0)
                        n_m1 = sum(1 for s in ts_k if abs(s) == 2)
                        n_m2 = sum(1 for s in ts_k if abs(s) == 4)
                        bin_ice[k_idx, b_id] += float(n_ice) / float(n_tet)
                        bin_m1[k_idx, b_id] += float(n_m1) / float(n_tet)
                        bin_m2[k_idx, b_id] += float(n_m2) / float(n_tet)
                        ss_arr = np.asarray(sub_sums[k_idx], dtype=np.float64)
                        m_vec = (ss_arr @ sub_axes) / float(n_s)
                        bin_mag[k_idx, b_id] += m_vec
                        bin_mag_outer[k_idx, b_id] += np.outer(m_vec, m_vec)
                        bin_sub[k_idx, b_id] += ss_arr / float(n_s // 4)
                        if record_low_t_corr and k_idx == n_t - 1:
                            if use_dense_corr and corr_sum is not None:
                                sv_f = sig_k.astype(np.float64)
                                corr_sum += np.outer(sv_f, sv_f)
                                corr_samples += 1
                            elif (
                                use_snap_corr
                                and (m_idx % corr_snap_stride == 0)
                                and len(low_t_corr_snaps) < int(max_corr_snapshots)
                            ):
                                low_t_corr_snaps.append(sig_k.copy())
                        if (
                            snapshot_stride > 0
                            and (m_idx % int(snapshot_stride) == 0)
                            and len(sampled_sigmas[k_idx]) < int(max_snapshots_per_T)
                        ):
                            sampled_sigmas[k_idx].append(sig_k.copy())

            # Replica-exchange boundary
            if sw_end < total_sweeps and eff_chunk < total_sweeps and n_t > 1:
                parity = epoch & 1
                for b in range(parity, n_t - 1, 2):
                    ea, eb = energies[b], energies[b + 1]
                    d_sw = float(betas[b] - betas[b + 1]) * (ea - eb)
                    if sw_end > n_therm:
                        swap_att[b] += 1.0
                    u_sw = _deterministic_swap_uniform_py(master_seed, epoch, b)
                    if d_sw >= 0.0 or math.log(u_sw) < d_sw:
                        sigmas[b], sigmas[b + 1] = sigmas[b + 1], sigmas[b]
                        fields[b], fields[b + 1] = fields[b + 1], fields[b]
                        tet_sums[b], tet_sums[b + 1] = tet_sums[b + 1], tet_sums[b]
                        energies[b], energies[b + 1] = energies[b + 1], energies[b]
                        sub_sums[b], sub_sums[b + 1] = sub_sums[b + 1], sub_sums[b]
                        if sw_end > n_therm:
                            swap_acc[b] += 1.0

        e_ps = np.zeros(n_t, dtype=np.float64)
        e_err = np.zeros(n_t, dtype=np.float64)
        cv_ps = np.zeros(n_t, dtype=np.float64)
        cv_err = np.zeros(n_t, dtype=np.float64)
        ice_f = np.zeros(n_t, dtype=np.float64)
        m1_f = np.zeros(n_t, dtype=np.float64)
        m2_f = np.zeros(n_t, dtype=np.float64)
        mag_v = np.zeros((n_t, 3), dtype=np.float64)
        mag_err = np.zeros(n_t, dtype=np.float64)
        sub_v = np.zeros((n_t, 4), dtype=np.float64)
        chi_t = np.zeros((n_t, 3, 3), dtype=np.float64)
        chi_iso = np.zeros(n_t, dtype=np.float64)
        chi_iso_err = np.zeros(n_t, dtype=np.float64)
        chi_par = np.zeros(n_t, dtype=np.float64)
        chi_par_err = np.zeros(n_t, dtype=np.float64)

        for k in range(n_t):
            tot_n = float(np.sum(bin_cnt[k]))
            if tot_n <= 0.0:
                continue
            beta = float(betas[k])
            e1_m = float(np.sum(bin_e1[k])) / tot_n
            e2_m = float(np.sum(bin_e2[k])) / tot_n
            e_ps[k] = e1_m / float(n_s)
            cv_ps[k] = max(0.0, beta * beta * (e2_m - e1_m * e1_m) / float(n_s))
            ice_f[k] = float(np.sum(bin_ice[k])) / tot_n
            m1_f[k] = float(np.sum(bin_m1[k])) / tot_n
            m2_f[k] = float(np.sum(bin_m2[k])) / tot_n
            m_mean = np.sum(bin_mag[k], axis=0) / tot_n
            mag_v[k] = m_mean
            sub_v[k] = np.sum(bin_sub[k], axis=0) / tot_n
            m2_mat = np.sum(bin_mag_outer[k], axis=0) / tot_n
            chi_k = beta * float(n_s) * (m2_mat - np.outer(m_mean, m_mean))
            chi_t[k] = chi_k
            chi_iso[k] = max(0.0, float(np.trace(chi_k)) / 3.0)
            chi_par[k] = max(0.0, float(b_hat @ chi_k @ b_hat)) if has_field_dir else chi_iso[k]

            jk_e, jk_c, jk_m, jk_ci, jk_cp = [], [], [], [], []
            for b in range(n_bins):
                if bin_cnt[k, b] <= 0.0:
                    continue
                n_rem = tot_n - float(bin_cnt[k, b])
                if n_rem <= 0.0:
                    continue
                e1_j = (float(np.sum(bin_e1[k])) - float(bin_e1[k, b])) / n_rem
                e2_j = (float(np.sum(bin_e2[k])) - float(bin_e2[k, b])) / n_rem
                mj = (np.sum(bin_mag[k], axis=0) - bin_mag[k, b]) / n_rem
                m2_j = (np.sum(bin_mag_outer[k], axis=0) - bin_mag_outer[k, b]) / n_rem
                chi_j = beta * float(n_s) * (m2_j - np.outer(mj, mj))
                ci_j = max(0.0, float(np.trace(chi_j)) / 3.0)
                cp_j = max(0.0, float(b_hat @ chi_j @ b_hat)) if has_field_dir else ci_j
                jk_e.append(e1_j / float(n_s))
                jk_c.append(max(0.0, beta * beta * (e2_j - e1_j * e1_j) / float(n_s)))
                jk_m.append(float(mj @ b_hat) if has_field_dir else float(np.linalg.norm(mj)))
                jk_ci.append(ci_j)
                jk_cp.append(cp_j)
            if len(jk_e) >= 2:
                m_jk = float(len(jk_e))
                e_err[k] = math.sqrt(((m_jk - 1.0) / m_jk) * float(np.sum((np.asarray(jk_e) - np.mean(jk_e)) ** 2)))
                cv_err[k] = math.sqrt(((m_jk - 1.0) / m_jk) * float(np.sum((np.asarray(jk_c) - np.mean(jk_c)) ** 2)))
                mag_err[k] = math.sqrt(((m_jk - 1.0) / m_jk) * float(np.sum((np.asarray(jk_m) - np.mean(jk_m)) ** 2)))
                chi_iso_err[k] = math.sqrt(((m_jk - 1.0) / m_jk) * float(np.sum((np.asarray(jk_ci) - np.mean(jk_ci)) ** 2)))
                chi_par_err[k] = math.sqrt(((m_jk - 1.0) / m_jk) * float(np.sum((np.asarray(jk_cp) - np.mean(jk_cp)) ** 2)))

        sw_rates = np.where(swap_att > 0.0, swap_acc / np.maximum(1.0, swap_att), 0.0)
        if use_dense_corr and corr_sum is not None and corr_samples > 0:
            corr_out: np.ndarray | None = corr_sum / float(corr_samples)
            low_t_snaps_out: np.ndarray | None = None
        elif use_snap_corr and len(low_t_corr_snaps) > 0:
            low_t_snaps_out = np.asarray(low_t_corr_snaps, dtype=np.int8)
            corr_out = low_t_snaps_out
        else:
            corr_out = None
            low_t_snaps_out = None

        return {
            "n_spins": n_s,
            "n_tet": n_tet,
            "n_temp": n_t,
            "stm_commits": 0,
            "total_single_flips": total_single_flips,
            "total_bkl_jumps": total_bkl_jumps,
            "total_loop_attempts": total_loop_attempts,
            "total_loop_accepts": total_loop_accepts,
            "elapsed_s": time.perf_counter() - t0,
            "energy_per_spin_K": e_ps,
            "energy_err_K": e_err,
            "specific_heat_per_spin_kB": cv_ps,
            "specific_heat_err_kB": cv_err,
            "ice_rule_fraction": ice_f,
            "single_monopole_density": m1_f,
            "double_monopole_density": m2_f,
            "magnetization_vec_per_spin": mag_v,
            "mag_parallel_err": mag_err,
            "sublattice_magnetization_per_spin": sub_v,
            "chi_spin_tensor_per_K": chi_t,
            "chi_iso_per_K": chi_iso,
            "chi_iso_err_per_K": chi_iso_err,
            "chi_parallel_per_K": chi_par,
            "chi_parallel_err_per_K": chi_par_err,
            "swap_accept_rate": sw_rates,
            "spin_corr_low_T": corr_out,
            "low_t_corr_sigmas": low_t_snaps_out,
            "final_sigmas_all_T": np.asarray(sigmas, dtype=np.int8),
            "final_low_T_sigma": sigmas[-1].astype(int).tolist(),
            "sampled_sigmas_per_T": sampled_sigmas if snapshot_stride > 0 else None,
            "backend": "python_deterministic_spin_ice_cmc",
        }

    def run_cmc(
        self,
        temperatures_K: Sequence[float] | None = None,
        *,
        n_therm: int = 500,
        n_meas: int = 1500,
        chunk_sweeps: int = 10,
        loop_moves_per_sweep: int = 4,
        enable_loop_updates: bool = True,
        enable_bkl_low_t: bool = True,
        use_stm_wavefront: bool = True,
        record_low_t_corr: bool = True,
        dense_low_t_corr: bool | None = None,
        max_corr_snapshots: int = 128,
        snapshot_stride: int = 0,
        max_snapshots_per_T: int = 64,
        initial_sigmas: np.ndarray | None = None,
        use_cpp: bool = True,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Runs KAME-style schedule-invariant Deterministic Concurrent Monte Carlo (CMC) across
        `temperatures_K` (automatically sorted high-`T` -> low-`T` for thermodynamic entropy
        integration from `ln 2`).

        Uses the O(N)-memory C++20 translation-kernel backend (`run_spin_ice_cmc_kernel`) by default,
        including when `snapshot_stride > 0`. For `dense_low_t_corr=None`, automatically records the
        dense `(N, N)` correlation matrix for `n_spins <= 512` and compact `(M_snap, N)` `int8`
        snapshots for larger supercells (`L >= 4`, `N >= 1,024`) to avoid O(N^2) memory exhaustion.
        """
        if int(snapshot_stride) < 0:
            raise ValueError(f"snapshot_stride must be non-negative, got {snapshot_stride}.")
        if int(max_snapshots_per_T) < 0:
            raise ValueError(f"max_snapshots_per_T must be non-negative, got {max_snapshots_per_T}.")

        if int(n_meas) < 1 or int(n_therm) < 0:
            raise ValueError(f"n_meas must be at least 1 and n_therm at least 0, got {n_meas} and {n_therm}.")

        if temperatures_K is None:
            # 28-replica grid spanning 60 K down to 0.15 K for accurate Ramirez entropy integration
            t_grid = np.geomspace(60.0, 0.15, 28, dtype=np.float64)
        else:
            t_grid = np.sort(_positive_temperatures(temperatures_K))[::-1].copy()

        want_snaps = (int(snapshot_stride) > 0) and (int(max_snapshots_per_T) > 0)
        eff_dense_corr = (self.n_spins <= 512) if dense_low_t_corr is None else bool(dense_low_t_corr)

        b_norm = float(np.linalg.norm(self.field_tesla))
        has_field_dir = b_norm > 1.0e-12
        b_hat = (self.field_tesla / b_norm) if has_field_dir else np.array([0.0, 0.0, 1.0], dtype=np.float64)

        init_flat: List[int] = []
        if initial_sigmas is not None:
            arr_init = np.asarray(initial_sigmas, dtype=np.int8)
            if arr_init.ndim == 1 and arr_init.size == self.n_spins:
                init_flat = np.where(arr_init >= 0, np.int8(1), np.int8(-1)).tolist()
            elif arr_init.ndim == 2 and arr_init.shape == (t_grid.size, self.n_spins):
                init_flat = np.where(arr_init >= 0, np.int8(1), np.int8(-1)).reshape(-1).tolist()
            else:
                raise ValueError(
                    f"initial_sigmas must have shape ({self.n_spins},) or ({t_grid.size}, {self.n_spins}), "
                    f"got {arr_init.shape}"
                )

        # The random numbers depend only on (seed, slot, sweep). A run that starts from given configurations gets its
        # own stream, derived from the seed and the configurations; otherwise a run continued with the same seed
        # would repeat the random numbers (and soon the configurations) of the run it continues.
        master_seed = int(seed) & _U64_MASK
        if init_flat:
            digest = hashlib.sha256(master_seed.to_bytes(8, "little") + np.asarray(init_flat, dtype=np.int8).tobytes())
            master_seed = int.from_bytes(digest.digest()[:8], "little")

        force_py = os.environ.get("EQUIPOISE_PURE_PYTHON", "0") == "1"
        can_cpp_kernel = bool(
            use_cpp and (not force_py) and (_cpp is not None) and hasattr(_cpp, "run_spin_ice_cmc_kernel")
        )

        with scoped_solver_run(action="run_spin_ice_cmc", family="pyrochlore_spin_ice", solver="spin_ice_cmc"):
            if can_cpp_kernel:
                assert _cpp is not None
                raw = _cpp.run_spin_ice_cmc_kernel(
                    lx=self.lx,
                    ly=self.ly,
                    lz=self.lz,
                    kernel_q_dc_p_K=self._kernel_q_dc_p_K,
                    e_const_K=self.e_const_K,
                    h_zeeman_K=self.h_zeeman_K,
                    easy_axes=self.easy_axes,
                    field_hat=b_hat,
                    has_field_dir=has_field_dir,
                    tet_spins=[list(t) for t in self.tet_spins],
                    spin_tets=[list(s) for s in self.spin_tets],
                    temperatures_K=t_grid,
                    n_therm=int(n_therm),
                    n_meas=int(n_meas),
                    chunk_sweeps=int(chunk_sweeps),
                    loop_moves_per_sweep=int(loop_moves_per_sweep),
                    enable_loop_updates=bool(enable_loop_updates),
                    enable_bkl_low_t=bool(enable_bkl_low_t),
                    use_stm_wavefront=bool(use_stm_wavefront),
                    record_low_t_corr=bool(record_low_t_corr),
                    dense_low_t_corr=bool(eff_dense_corr),
                    max_corr_snapshots=int(max_corr_snapshots),
                    snapshot_stride=int(snapshot_stride) if want_snaps else 0,
                    max_snapshots_per_T=int(max_snapshots_per_T),
                    initial_sigmas_flat=init_flat,
                    master_seed=master_seed,
                )
            else:
                raw = self._run_cmc_python(
                    t_grid,
                    n_therm=int(n_therm),
                    n_meas=int(n_meas),
                    chunk_sweeps=int(chunk_sweeps),
                    loop_moves_per_sweep=int(loop_moves_per_sweep),
                    enable_loop_updates=bool(enable_loop_updates),
                    enable_bkl_low_t=bool(enable_bkl_low_t),
                    record_low_t_corr=bool(record_low_t_corr),
                    dense_low_t_corr=bool(eff_dense_corr),
                    max_corr_snapshots=int(max_corr_snapshots),
                    master_seed=master_seed,
                    snapshot_stride=int(snapshot_stride) if want_snaps else 0,
                    max_snapshots_per_T=int(max_snapshots_per_T),
                    initial_sigmas=initial_sigmas,
                )

        cv = np.asarray(raw["specific_heat_per_spin_kB"], dtype=np.float64)
        e_arr = np.asarray(raw["energy_per_spin_K"], dtype=np.float64)
        e_err_arr = np.asarray(raw["energy_err_K"], dtype=np.float64)
        # First-moment energy-conserving logarithmic-mean entropy integration downward from Tr(H - E_const) == 0:
        #   High-T 1/T^2 tail: e(T) - e_const ~ -A/T => S(T_0)/k_B = ln 2 + (e(T_0) - e_const) / (2 T_0).
        #   Interval [T_k, T_{k-1}]: Delta S_k = [e(T_{k-1}) - e(T_k)] / T_log_mean(T_{k-1}, T_k).
        entropy_kB = np.zeros_like(t_grid)
        entropy_err_kB = np.zeros_like(t_grid)
        ln_t = np.log(t_grid)
        inv_t_lmean = np.zeros(t_grid.size, dtype=np.float64)
        inv_2t0 = 1.0 / (2.0 * float(t_grid[0]))
        entropy_kB[0] = math.log(2.0) + (float(e_arr[0]) - self.e_const_per_spin_K) * inv_2t0
        entropy_err_kB[0] = abs(inv_2t0) * float(e_err_arr[0])
        for k in range(1, t_grid.size):
            d_lnt = float(ln_t[k - 1] - ln_t[k])
            dt_val = float(t_grid[k - 1] - t_grid[k])
            t_lmean = (dt_val / d_lnt) if abs(d_lnt) > 1.0e-12 else float(t_grid[k])
            inv_t_lmean[k] = 1.0 / t_lmean
            de_val = float(e_arr[k - 1] - e_arr[k])
            entropy_kB[k] = entropy_kB[k - 1] - de_val * inv_t_lmean[k]
            # Exact linear coefficients d(S_k)/d(e_j) for quadrature error propagation over j = 0..k
            var_s = ((inv_2t0 - inv_t_lmean[1]) * float(e_err_arr[0])) ** 2
            for j_i in range(1, k):
                c_kj = inv_t_lmean[j_i] - inv_t_lmean[j_i + 1]
                var_s += (c_kj * float(e_err_arr[j_i])) ** 2
            var_s += (inv_t_lmean[k] * float(e_err_arr[k])) ** 2
            entropy_err_kB[k] = math.sqrt(max(0.0, var_s))

        mag_vec = np.asarray(raw["magnetization_vec_per_spin"], dtype=np.float64)
        if has_field_dir:
            mag_proj = mag_vec @ b_hat
        else:
            mag_proj = np.linalg.norm(mag_vec, axis=1)

        sub_mag = np.asarray(raw["sublattice_magnetization_per_spin"], dtype=np.float64)
        chi_spin_tensor = np.asarray(raw["chi_spin_tensor_per_K"], dtype=np.float64)
        chi_iso_per_K = np.asarray(raw["chi_iso_per_K"], dtype=np.float64)
        chi_iso_err_per_K = np.asarray(raw["chi_iso_err_per_K"], dtype=np.float64)
        chi_par_per_K = np.asarray(raw["chi_parallel_per_K"], dtype=np.float64)
        chi_par_err_per_K = np.asarray(raw["chi_parallel_err_per_K"], dtype=np.float64)
        chi_molar_scale = 3.0 * (self.mu_eff_muB ** 2) * CURIE_CONSTANT_FACTOR_EMU_K_PER_MOL

        raw_corr = raw.get("spin_corr_low_T")
        if raw_corr is None:
            corr_out_arr: np.ndarray | None = None
        else:
            corr_arr_np = np.asarray(raw_corr)
            corr_out_arr = corr_arr_np if corr_arr_np.dtype == np.int8 else np.asarray(corr_arr_np, dtype=np.float64)

        warnings: List[str] = []
        if float(t_grid[0]) < 15.0 * max(1.0, abs(self.J_eff_K)):
            warnings.append(
                f"Highest temperature T_max = {float(t_grid[0]):.2f} K is below 15 * |J_eff|; "
                "extend T_max >= 40 K for quantitative Ramirez high-T entropy integration."
            )
        if not enable_loop_updates and float(t_grid[-1]) < max(0.5, abs(self.J_eff_K)):
            warnings.append(
                "enable_loop_updates=False below T ~ J_eff: single-spin flips suffer severe "
                "exp(-4 J_eff / T) spin-ice freezing inside the Pauling manifold."
            )

        return {
            "preset_name": self.preset_name,
            "supercell": (self.lx, self.ly, self.lz),
            "n_spins": self.n_spins,
            "n_tetrahedra": self.n_tet,
            "J_global_K": self.J_global_K,
            "J2_global_K": self.J2_global_K,
            "J3a_global_K": self.J3a_global_K,
            "J3b_global_K": self.J3b_global_K,
            "D_dipolar_K": self.D_dipolar_K,
            "demag_factor": self.demag_factor.tolist(),
            "J_nn_K": self.J_nn_K,
            "D_nn_K": self.D_nn_K,
            "J_eff_K": self.J_eff_K,
            "field_tesla": self.field_tesla.tolist(),
            "temperatures_K": t_grid.tolist(),
            "energy_per_spin_K": e_arr.tolist(),
            "energy_err_K": np.asarray(raw["energy_err_K"], dtype=np.float64).tolist(),
            "specific_heat_per_spin_kB": cv.tolist(),
            "specific_heat_J_per_mol_K": (cv * R_GAS_J_PER_MOL_K).tolist(),
            "specific_heat_over_T_J_per_mol_K2": ((cv * R_GAS_J_PER_MOL_K) / t_grid).tolist(),
            "specific_heat_err_kB": np.asarray(raw["specific_heat_err_kB"], dtype=np.float64).tolist(),
            "entropy_per_spin_kB": entropy_kB.tolist(),
            "entropy_err_per_spin_kB": entropy_err_kB.tolist(),
            "entropy_J_per_mol_K": (entropy_kB * R_GAS_J_PER_MOL_K).tolist(),
            "entropy_err_J_per_mol_K": (entropy_err_kB * R_GAS_J_PER_MOL_K).tolist(),
            "pauling_entropy_kB": 0.5 * math.log(1.5),
            "low_T_residual_entropy_kB": float(entropy_kB[-1]),
            "low_T_residual_entropy_err_kB": float(entropy_err_kB[-1]),
            "ice_rule_fraction": np.asarray(raw["ice_rule_fraction"], dtype=np.float64).tolist(),
            "single_monopole_density": np.asarray(raw["single_monopole_density"], dtype=np.float64).tolist(),
            "double_monopole_density": np.asarray(raw["double_monopole_density"], dtype=np.float64).tolist(),
            "magnetization_vec_per_spin": mag_vec.tolist(),
            "magnetization_parallel_per_spin": mag_proj.tolist(),
            "magnetization_parallel_muB_per_spin": (self.mu_eff_muB * mag_proj).tolist(),
            "mag_parallel_err": np.asarray(raw["mag_parallel_err"], dtype=np.float64).tolist(),
            "sublattice_magnetization_per_spin": sub_mag.tolist(),
            "sublattice_magnetization_muB_per_spin": (self.mu_eff_muB * sub_mag).tolist(),
            "chi_spin_tensor_per_K": chi_spin_tensor.tolist(),
            "chi_iso_per_K": chi_iso_per_K.tolist(),
            "chi_iso_err_per_K": chi_iso_err_per_K.tolist(),
            "chi_parallel_per_K": chi_par_per_K.tolist(),
            "chi_parallel_err_per_K": chi_par_err_per_K.tolist(),
            "chi_tensor_emu_per_mol_spin": (chi_molar_scale * chi_spin_tensor).tolist(),
            "chi_iso_emu_per_mol_spin": (chi_molar_scale * chi_iso_per_K).tolist(),
            "chi_iso_err_emu_per_mol_spin": (chi_molar_scale * chi_iso_err_per_K).tolist(),
            "chi_parallel_emu_per_mol_spin": (chi_molar_scale * chi_par_per_K).tolist(),
            "chi_parallel_err_emu_per_mol_spin": (chi_molar_scale * chi_par_err_per_K).tolist(),
            "swap_accept_rate": np.asarray(raw["swap_accept_rate"], dtype=np.float64).tolist(),
            "spin_corr_low_T": corr_out_arr,
            "final_sigmas_all_T": np.asarray(raw["final_sigmas_all_T"], dtype=np.int8),
            "final_low_T_sigma": list(raw["final_low_T_sigma"]),
            "sampled_sigmas_per_T": raw.get("sampled_sigmas_per_T") if want_snaps else None,
            "stm_commits": int(raw["stm_commits"]),
            "total_single_flips": int(raw["total_single_flips"]),
            "total_bkl_jumps": int(raw["total_bkl_jumps"]),
            "total_loop_attempts": int(raw["total_loop_attempts"]),
            "total_loop_accepts": int(raw["total_loop_accepts"]),
            "backend": str(raw["backend"]),
            "elapsed_s": float(raw["elapsed_s"]),
            "warnings": warnings,
        }

    def compute_hhl_pinch_point_map(
        self,
        spin_corr: np.ndarray | Dict[str, Any],
        *,
        h_range: Tuple[float, float] = (-2.5, 2.5),
        l_range: Tuple[float, float] = (-2.5, 2.5),
        n_grid: int = 51,
        polarized_sf: bool = True,
    ) -> Dict[str, Any]:
        r"""
        Evaluates the diffuse neutron-scattering intensity `I(\mathbf{Q})` in the `[h, h, l]`
        scattering plane (`\mathbf{Q} = 2\pi (h, h, l)` in reciprocal lattice units of the
        conventional cubic cell `a_c = 1`), resolving the signature bow-tie dipolar **pinch points**
        at `(0, 0, 2)`, `(1, 1, 1)`, and `(2, 2, 0)`.

        Accepts either:
          - a dense `(N, N)` spin correlation matrix `<\sigma_i \sigma_j>`,
          - a compact `(M_snap, N)` snapshot array (`int8` or `float64`) for O(M_snap * N) memory,
          - a single `(N,)` spin configuration, or
          - a `run_cmc()` result dictionary (uses `spin_corr_low_T` or `final_low_T_sigma`).
        """
        if isinstance(spin_corr, dict):
            src = spin_corr.get("spin_corr_low_T")
            if src is None:
                src = spin_corr.get("final_low_T_sigma")
            if src is None:
                raise ValueError("CMC result dict contains neither 'spin_corr_low_T' nor 'final_low_T_sigma'.")
            arr = np.asarray(src)
        else:
            arr = np.asarray(spin_corr)

        is_dense = (arr.ndim == 2 and arr.shape == (self.n_spins, self.n_spins) and arr.dtype != np.int8)
        if is_dense:
            corr = np.asarray(arr, dtype=np.float64)
            snaps_f: np.ndarray | None = None
        else:
            if arr.ndim == 1 and arr.size == self.n_spins:
                snaps_f = arr.astype(np.float64).reshape(1, self.n_spins)
            elif arr.ndim == 2 and arr.shape[1] == self.n_spins:
                snaps_f = arr.astype(np.float64)
            else:
                raise ValueError(
                    f"spin_corr must have shape ({self.n_spins}, {self.n_spins}), (M_snap, {self.n_spins}), "
                    f"or ({self.n_spins},), got {arr.shape}"
                )
            corr = None

        h_vals = np.linspace(float(h_range[0]), float(h_range[1]), int(n_grid), dtype=np.float64)
        l_vals = np.linspace(float(l_range[0]), float(l_range[1]), int(n_grid), dtype=np.float64)
        hh, ll = np.meshgrid(h_vals, l_vals, indexing="ij")
        q_grid = (2.0 * math.pi) * np.stack([hh.reshape(-1), hh.reshape(-1), ll.reshape(-1)], axis=1)  # (M_q, 3)
        n_q = q_grid.shape[0]
        q_norm = np.linalg.norm(q_grid, axis=1)
        q_hat = np.where(q_norm[:, None] > 1.0e-12, q_grid / np.maximum(1.0e-12, q_norm[:, None]), np.array([[0.0, 0.0, 1.0]]))

        e_z_perp = np.array([1.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
        intensity_flat = np.zeros(n_q, dtype=np.float64)

        # Process Q-points in batches to bound memory while using fast BLAS-3 GEMM
        q_batch = 64
        for q0 in range(0, n_q, q_batch):
            q1 = min(n_q, q0 + q_batch)
            qb = q_grid[q0:q1]  # (B, 3)
            qhb = q_hat[q0:q1]
            qnb = q_norm[q0:q1]
            phases = np.exp(-1.0j * (qb @ self.positions.T))  # (B, N)

            if polarized_sf:
                e_sf = np.cross(e_z_perp[None, :], qhb)  # (B, 3)
                e_sf = np.where(qnb[:, None] > 1.0e-12, e_sf, np.array([[0.0, 0.0, 1.0]]))
                proj = (e_sf @ self.easy_axes.T) * phases  # (B, N)
                if corr is not None:
                    vals = np.real(np.sum(np.conj(proj) * (proj @ corr), axis=1)) / float(self.n_spins)
                else:
                    assert snaps_f is not None
                    amp = proj @ snaps_f.T  # (B, M_snap)
                    vals = np.mean(np.abs(amp) ** 2, axis=1) / float(self.n_spins)
            else:
                vals = np.zeros(q1 - q0, dtype=np.float64)
                if corr is not None:
                    for ax in range(3):
                        # d_perp[b, i, ax] = d[i, ax] - (d[i] . q_hat[b]) * q_hat[b, ax]
                        d_dot_qh = qhb @ self.easy_axes.T  # (B, N)
                        mask_nz = (qnb > 1.0e-12)[:, None]
                        d_perp_ax = self.easy_axes[None, :, ax] - np.where(mask_nz, d_dot_qh * qhb[:, ax : ax + 1], 0.0)
                        v_ax = d_perp_ax * phases
                        vals += np.real(np.sum(np.conj(v_ax) * (v_ax @ corr), axis=1))
                    vals /= float(self.n_spins)
                else:
                    assert snaps_f is not None
                    # Compute S_vec[b, m, ax] = sum_i e^{-i Q.r_i} d_{i, ax} sigma_{m, i}
                    # Then |S_perp|^2 = |S|^2 - |q_hat . S|^2!
                    s_vec = np.zeros((q1 - q0, snaps_f.shape[0], 3), dtype=np.complex128)
                    for ax in range(3):
                        s_vec[:, :, ax] = (phases * self.easy_axes[None, :, ax]) @ snaps_f.T
                    s_tot2 = np.sum(np.abs(s_vec) ** 2, axis=2)  # (B, M_snap)
                    s_par = np.einsum("ba,bma->bm", qhb, s_vec)
                    s_perp2 = np.where((qnb > 1.0e-12)[:, None], np.maximum(0.0, s_tot2 - np.abs(s_par) ** 2), s_tot2)
                    vals = np.mean(s_perp2, axis=1) / float(self.n_spins)

            intensity_flat[q0:q1] = np.maximum(0.0, vals)

        return {
            "h_rlu": h_vals.tolist(),
            "l_rlu": l_vals.tolist(),
            "polarized_sf": bool(polarized_sf),
            "intensity": intensity_flat.reshape(h_vals.size, l_vals.size).tolist(),
        }

    def _snapshots_from_input(self, sigmas: np.ndarray | Dict[str, Any], *, allow_corr: bool) -> np.ndarray:
        """
        Spin configurations `(M, N)` from a configuration, a stack of configurations or a `run_cmc()` result.

        A dense correlation matrix `C = <sigma sigma^T>` (what `run_cmc` stores for `N <= 512`) is not a stack of
        configurations. With `allow_corr` it is returned as rows `sqrt(r lambda_k) v_k` of its eigenvectors, whose
        average of `|F(row)|^2` is the exact average over all measured configurations; otherwise it is refused.
        For a result dictionary without `allow_corr` the sampled configurations are used, then the final one.
        """
        n = self.n_spins

        def is_corr(x: np.ndarray, *, from_corr_slot: bool = False) -> bool:
            if x.shape != (n, n) or x.dtype == np.int8 or not np.issubdtype(x.dtype, np.floating):
                return False
            if from_corr_slot:
                return True
            if not bool(np.all(np.abs(x) == 1.0)):
                return True
            # Rank-1 outer product sigma_0 @ sigma_0.T at T -> 0: symmetric, unit diagonal, rank 1.
            return bool(
                np.array_equal(x, x.T)
                and np.all(np.diag(x) == 1.0)
                and np.array_equal(x, np.outer(x[0], x[0]))
            )

        from_corr_slot = False
        if isinstance(sigmas, dict):
            src = sigmas.get("spin_corr_low_T")
            if src is not None:
                arr_c = np.asarray(src)
                if is_corr(arr_c, from_corr_slot=True):
                    if allow_corr:
                        from_corr_slot = True
                    else:
                        src = None
            if src is None:
                sampled = sigmas.get("sampled_sigmas_per_T")
                if sampled is not None and len(sampled) > 0 and len(sampled[-1]) > 0:
                    src = np.asarray(sampled[-1])
            if src is None:
                src = sigmas.get("final_low_T_sigma")
            if src is None:
                raise ValueError("Input dict must contain snapshot array or 'final_low_T_sigma'.")
            arr = np.asarray(src)
        else:
            arr = np.asarray(sigmas)
        if is_corr(arr, from_corr_slot=from_corr_slot):
            if not allow_corr:
                raise ValueError("a spin correlation matrix does not define local fields; pass spin configurations.")
            lam, vec = np.linalg.eigh(0.5 * (arr + arr.T).astype(np.float64))
            keep = lam > 1.0e-12 * max(1.0e-300, float(lam[-1]))
            return np.sqrt(float(np.sum(keep)) * lam[keep])[:, None] * vec[:, keep].T
        arr = arr.astype(np.float64)
        if arr.ndim == 1 and arr.size == n:
            return arr.reshape(1, n)
        if arr.ndim == 2 and arr.shape[1] == n:
            return arr
        raise ValueError(f"sigmas must have shape ({n},) or (M_snap, {n}), got {arr.shape}")

    def compute_3d_fft_structure_factor(
        self,
        sigmas: np.ndarray | Dict[str, Any],
        *,
        q_zones: int = 2,
    ) -> Dict[str, Any]:
        r"""
        Computes the exact 3D periodic magnetic structure factor `S_{\perp}(\mathbf{Q})` across
        commensurate reciprocal lattice vectors `\mathbf{Q} = 2\pi (n_x/L_x, n_y/L_y, n_z/L_z)`
        for `n_\alpha \in [-q_{\mathrm{zones}} L_\alpha, q_{\mathrm{zones}} L_\alpha)` in
        O(M_{\mathrm{snap}} N \log N) time using 3D FFT over the 16-site conventional cubic basis
        (generalizing KAME's `MonteCarlo::write3DFFT` to multi-snapshot ensemble averages).
        """
        snaps = self._snapshots_from_input(sigmas, allow_corr=True)

        m_snap = snaps.shape[0]
        lx, ly, lz = self.lx, self.ly, self.lz
        qz = max(1, int(q_zones))
        pos_16, axes_16 = _pyrochlore_cell_basis_16()

        # 3D FFT over Bravais cells: shape (M_snap, Lx, Ly, Lz, 16)
        snaps_5d = snaps.reshape(m_snap, lx, ly, lz, 16)
        # Note: np.fft.fftn computes sum_c exp(-2pi i (kx cx/Lx + ky cy/Ly + kz cz/Lz))
        s_hat = np.fft.fftn(snaps_5d, axes=(1, 2, 3))  # (M_snap, Lx, Ly, Lz, 16)

        nx_grid = np.arange(-qz * lx, qz * lx, dtype=np.int64)
        ny_grid = np.arange(-qz * ly, qz * ly, dtype=np.int64)
        nz_grid = np.arange(-qz * lz, qz * lz, dtype=np.int64)
        h_rlu = nx_grid / float(lx)
        k_rlu = ny_grid / float(ly)
        l_rlu = nz_grid / float(lz)

        # Wrap indices mod (Lx, Ly, Lz) for Bravais FFT lookup
        ix_mod = nx_grid % lx
        iy_mod = ny_grid % ly
        iz_mod = nz_grid % lz

        s_perp_3d = np.zeros((nx_grid.size, ny_grid.size, nz_grid.size), dtype=np.float64)
        s_tot_3d = np.zeros((nx_grid.size, ny_grid.size, nz_grid.size), dtype=np.float64)

        ky_2pi = 2.0 * math.pi * k_rlu
        kz_2pi = 2.0 * math.pi * l_rlu
        qy_g, qz_g = np.meshgrid(ky_2pi, kz_2pi, indexing="ij")  # (Ny, Nz)
        phase_y = np.exp(-1.0j * np.outer(ky_2pi, pos_16[:, 1]))  # (Ny, 16)
        phase_z = np.exp(-1.0j * np.outer(kz_2pi, pos_16[:, 2]))  # (Nz, 16)
        phase_yz = phase_y[:, None, :] * phase_z[None, :, :]  # (Ny, Nz, 16)

        for ix_i, hx in enumerate(h_rlu):
            qx_val = 2.0 * math.pi * float(hx)
            phase_x = np.exp(-1.0j * qx_val * pos_16[:, 0])  # (16,)
            phase_xyz = phase_yz * phase_x[None, None, :]  # (Ny, Nz, 16)
            # Slice s_hat[:, ix_mod, iy_mod, iz_mod, :] -> (M_snap, Ny, Nz, 16)
            sh_slice = s_hat[:, int(ix_mod[ix_i]), :, :, :][:, iy_mod, :, :][:, :, iz_mod, :]
            # Multiply by basis phase and project onto axes_16: (M_snap, Ny, Nz, 3)
            m_q = np.einsum("myzp,yzp,pa->myza", sh_slice, phase_xyz, axes_16)
            m2 = np.sum(np.abs(m_q) ** 2, axis=3)  # (M_snap, Ny, Nz)
            q_vec_yz = np.stack([np.full_like(qy_g, qx_val), qy_g, qz_g], axis=2)  # (Ny, Nz, 3)
            q2 = np.sum(q_vec_yz * q_vec_yz, axis=2)  # (Ny, Nz)
            q_dot_m = np.einsum("yza,myza->myz", q_vec_yz, m_q)
            m_perp2 = np.where(q2[None, :, :] > 1.0e-14, np.maximum(0.0, m2 - (np.abs(q_dot_m) ** 2) / np.maximum(1.0e-14, q2[None, :, :])), m2)
            s_tot_3d[ix_i] = np.mean(m2, axis=0) / float(self.n_spins)
            s_perp_3d[ix_i] = np.mean(m_perp2, axis=0) / float(self.n_spins)

        return {
            "h_rlu": h_rlu.tolist(),
            "k_rlu": k_rlu.tolist(),
            "l_rlu": l_rlu.tolist(),
            "n_snapshots": m_snap,
            "s_perp_3d": s_perp_3d,
            "s_total_3d": s_tot_3d,
        }

    def compute_local_fields(
        self,
        sigmas: np.ndarray | Dict[str, Any],
        *,
        site: str = "b_site",
        demag_factor: float | Sequence[float] | None = None,
        x_48f: float = 0.329,
        A_tr_T_per_muB: float = 0.0,
        include_external_field: bool = True,
    ) -> Dict[str, Any]:
        r"""
        Evaluates exact 3D periodic Ewald local magnetic fields `\mathbf{B}_{\mathrm{loc}}` [T]
        at crystallographic probe sites for one or more spin configurations in O(M_{\mathrm{snap}} N \log N)
        time via 3D FFT (supporting `L = 8+` supercells without dense `(N_p, 3, N_s)` allocation).

        Supported `site` choices (covering all legacy KAME CMC probes):
          - `"b_site"` / `"16d"` / `"ti"` / `"sn"`: non-magnetic pyrochlore B-site (`16d`, 16/cell)
          - `"tet_center"` / `"8a"` / `"8b"` / `"o1_8a"`: tetrahedral-center oxygen (`8a`/`8b`, 8/cell)
          - `"bridging_48f"` / `"48f"` / `"o2_48f"`: bridging framework oxygen (`48f`, 48/cell)
          - `"a_site"` / `"16c"` / `"r_site"`: magnetic A-site internal exchange + dipolar field (`16c`, 16/cell)
        """
        snaps = self._snapshots_from_input(sigmas, allow_corr=False)

        nd_use: float | Sequence[float] = self.demag_factor if demag_factor is None else demag_factor
        key = str(site).strip().lower().replace("-", "_").replace(" ", "")
        b_ext = self.field_tesla if include_external_field else np.zeros(3, dtype=np.float64)

        if key in ("a_site", "16c", "r_site", "dy", "ho", "spin"):
            # Internal effective field along each A-site easy axis:
            # H = 0.5 sum_{i,j} sigma_i M_{ij} sigma_j - sum_i h_i sigma_i
            # => B_eff_along_d_i = -(sum_j M_{ij} sigma_j) / (mu_eff * mu_B / k_B) + (B_ext . d_i)
            from .resonance import DIPOLE_T_ANG3_PER_MUB

            mub_over_kb = MUB_MEV_PER_T / KB_MEV_PER_K
            scale_T_per_K = 1.0 / (self.mu_eff_muB * mub_over_kb)
            if abs(float(A_tr_T_per_muB)) > 0.0:
                raise ValueError("A_tr_T_per_muB does not apply to site='a_site'.")
            # Along the easy axis: the field conjugate to the spin (exchange + dipolar), as it enters the energy.
            nd_vec = _parse_demag_factor(nd_use)
            kernel = self.kernel_total_K
            if not np.array_equal(nd_vec, self.demag_factor):
                k_dip, _ = build_ewald_dipolar_kernel_K(
                    self.lx, self.ly, self.lz, self.D_dipolar_K, demag_factor=nd_vec
                )
                kernel = self.kernel_exch_K + k_dip
            # Across the easy axis: the dipolar field of the other moments (Ising exchange has no such component).
            pos_16, _ = _pyrochlore_cell_basis_16()
            b_dip = _evaluate_periodic_probe_fields_fft_T(self, pos_16, snaps, demag_factor=nd_vec, exclude_self=True)
            b_dip *= (self.D_dipolar_K * (math.sqrt(2.0) / 4.0) ** 3 * scale_T_per_K) / (
                DIPOLE_T_ANG3_PER_MUB * self.mu_eff_muB / self.lattice_a_angstrom**3
            )
            b_vec = b_dip - np.einsum("mia,ia->mi", b_dip, self.easy_axes)[:, :, None] * self.easy_axes[None, :, :]
            for m in range(snaps.shape[0]):
                h_int_K = -self._matvec_kernel(kernel, snaps[m])  # internal local field [K] along +d_i
                b_vec[m] += (scale_T_per_K * h_int_K)[:, None] * self.easy_axes + b_ext[None, :]
            b_mag = np.linalg.norm(b_vec, axis=2)
            return {
                "site": "a_site_16c",
                "n_sites": self.n_spins,
                "n_snapshots": snaps.shape[0],
                "fields_T": b_vec,
                "field_magnitudes_T": b_mag,
                "mean_field_magnitude_T": float(np.mean(b_mag)),
                "std_field_magnitude_T": float(np.std(b_mag)),
            }

        if key in ("b_site", "16d", "ti", "sn", "ti_16d", "sn_16d"):
            basis_pos = build_pyrochlore_b_sites(self)["basis_positions_16"]
            site_label = "b_site_16d"
            nn_indices: np.ndarray | None = None
            if abs(float(A_tr_T_per_muB)) > 0.0:
                nn_indices = build_pyrochlore_b_sites(self)["b_site_nn6_a"]
            b_dip = _evaluate_periodic_probe_fields_fft_T(
                self,
                basis_pos,
                snaps,
                demag_factor=nd_use,
            )
            # Reorder cell-major (M, V, 16, 3) -> (M, 16*V, 3) matches build_pyrochlore_b_sites ordering
            b_tot = b_dip + b_ext[None, None, :]
        elif key in ("tet_center", "tetrahedral_center", "8a", "8b", "o1_8a", "o2_8b", "o_prime"):
            # Cell-0 basis of 8 tetrahedral centers: 4 up-tet centers, then 4 down-tet centers (unwrapped so cell-c shifts match build_pyrochlore_oxygen_sites)
            q_shift = np.array([0.125, 0.125, 0.125], dtype=np.float64)
            basis_up = _FCC_OFFSETS + q_shift[None, :]
            basis_dn = _FCC_OFFSETS - q_shift[None, :]
            basis_8 = np.vstack([basis_up, basis_dn])  # (8, 3)
            b_cell = _evaluate_periodic_probe_fields_fft_T(
                self,
                basis_8,
                snaps,
                demag_factor=nd_use,
            )  # (M, V*8, 3) -> reshape (M, V, 8, 3)
            n_cells = self.lx * self.ly * self.lz
            b_c = b_cell.reshape(snaps.shape[0], n_cells, 8, 3)
            # Match build_pyrochlore_oxygen_sites ordering: all up-tets (V*4) then all down-tets (V*4)
            b_up = b_c[:, :, :4, :].reshape(snaps.shape[0], 4 * n_cells, 3)
            b_dn = b_c[:, :, 4:, :].reshape(snaps.shape[0], 4 * n_cells, 3)
            b_tot = np.concatenate([b_up, b_dn], axis=1) + b_ext[None, None, :]
            site_label = "tet_center_8a_8b"
            nn_indices = np.asarray(self.tet_spins, dtype=np.int64) if abs(float(A_tr_T_per_muB)) > 0.0 else None
        elif key in ("bridging_48f", "48f", "o2_48f", "o1_48f"):
            dlt = float(x_48f) - 0.125
            b48_list: List[np.ndarray] = []
            for f_off in _FCC_OFFSETS:
                for c_base in (np.array([0.625, 0.625, 0.625]), np.array([0.375, 0.375, 0.375])):
                    c_ti = f_off + c_base
                    for ax in range(3):
                        for pm in (-1.0, +1.0):
                            v = c_ti.copy()
                            v[ax] += pm * dlt
                            b48_list.append(v)
            basis_48 = np.asarray(b48_list, dtype=np.float64)
            b_tot = _evaluate_periodic_probe_fields_fft_T(
                self,
                basis_48,
                snaps,
                demag_factor=nd_use,
            ) + b_ext[None, None, :]
            site_label = "bridging_48f"
            nn_indices = (
                build_pyrochlore_oxygen_sites(self, x_48f=x_48f)["bridging_48f_nn2_dy"]
                if abs(float(A_tr_T_per_muB)) > 0.0
                else None
            )
        else:
            raise ValueError(
                f"Unsupported probe site={site!r}; use 'b_site' (16d), 'tet_center' (8a/8b), "
                "'bridging_48f' (48f), or 'a_site' (16c)."
            )

        if nn_indices is not None and abs(float(A_tr_T_per_muB)) > 0.0:
            thf_scale = float(A_tr_T_per_muB) * self.mu_eff_muB
            # b_thf[m, p, a] = thf_scale * sum_{k in nn[p]} sigma[m, k] * easy_axes[k, a]
            # nn_indices shape (N_p, z)
            sig_nn = snaps[:, nn_indices]  # (M, N_p, z)
            ax_nn = self.easy_axes[nn_indices]  # (N_p, z, 3)
            b_tot = b_tot + thf_scale * np.einsum("mpz,pza->mpa", sig_nn, ax_nn)

        b_mag = np.linalg.norm(b_tot, axis=2)
        return {
            "site": site_label,
            "n_sites": int(b_tot.shape[1]),
            "n_snapshots": int(snaps.shape[0]),
            "fields_T": b_tot,
            "field_magnitudes_T": b_mag,
            "mean_field_magnitude_T": float(np.mean(b_mag)),
            "std_field_magnitude_T": float(np.std(b_mag)),
        }

    def simulate_17o_nmr(
        self,
        temperatures_K: Sequence[float] = (0.35, 1.0, 2.5, 8.0),
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Convenience method forwarding `self` directly to `simulate_spin_ice_17o_nmr(self, ...)`."""
        return simulate_spin_ice_17o_nmr(self, temperatures_K=temperatures_K, **kwargs)


def scan_kagome_ice_111_field(
    fields_tesla: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00),
    *,
    lx: int = 2,
    material_preset: str = "dy2ti2o7",
    temperature_K: float = 0.30,
    n_therm: int = 1500,
    n_meas: int = 1500,
    loop_moves_per_sweep: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Scans magnetic field `B || [111]` across the 2D **Kagome-Ice `3.33 mu_B/ion` (`(1/3) mu_eff`)
    plateau** and the Sakakibara liquid-gas-type monopole metamagnetic jump to `5.00 mu_B/ion`
    (`(1/2) mu_eff`, `3-in-1-out / 1-in-3-out`) saturation.

    Notes:
      - `entropy_at_temperature_kB` (and its backward-compatible alias `residual_entropy_kB`) reports
        the thermodynamic entropy `S(temperature_K) / k_B` integrated downward from `T_max >= 60 K`
        with 1-sigma propagated uncertainty `entropy_err_kB` (`residual_entropy_err_kB`).
    """
    b_hat = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)
    t_target = float(temperature_K)
    # 16-temperature PT ladder anchored at T_max >= 60 K for accurate Ramirez high-T entropy integration
    t_ladder = np.geomspace(max(60.0, 30.0 * t_target), t_target, 16, dtype=np.float64)

    scan_warnings: List[str] = []
    if int(n_therm) < 800:
        import warnings as _warnings

        msg_th = (
            f"n_therm={int(n_therm)} < 800 in scan_kagome_ice_111_field: short thermalization can "
            "underestimate the Kagome-ice residual entropy; use n_therm >= 1500 for quantitative entropy."
        )
        scan_warnings.append(msg_th)
        _warnings.warn(msg_th, UserWarning, stacklevel=2)

    points: List[Dict[str, Any]] = []
    max_cv_target = 0.0
    for ib, b_mag in enumerate(fields_tesla):
        b_vec = float(b_mag) * b_hat
        mod = PyrochloreSpinIceModel(lx=lx, material_preset=material_preset, field_tesla=b_vec)
        res = mod.run_cmc(
            t_ladder,
            n_therm=n_therm,
            n_meas=n_meas,
            chunk_sweeps=10,
            loop_moves_per_sweep=loop_moves_per_sweep,
            record_low_t_corr=False,
            seed=int(seed + 101 * ib),
        )
        m_par = (
            float(np.asarray(res["magnetization_vec_per_spin"][-1], dtype=np.float64) @ b_hat)
            if abs(float(b_mag)) <= 1.0e-12
            else float(res["magnetization_parallel_per_spin"][-1])
        )
        s_t = float(res["low_T_residual_entropy_kB"])
        s_err = float(res["low_T_residual_entropy_err_kB"])
        cv_t = float(res["specific_heat_per_spin_kB"][-1])
        max_cv_target = max(max_cv_target, cv_t)
        points.append(
            {
                "B_111_T": float(b_mag),
                "M_111_over_mu_eff": m_par,
                "M_111_muB_per_ion": float(mod.mu_eff_muB * m_par),
                "M_err_over_mu_eff": float(res["mag_parallel_err"][-1]),
                "ice_rule_fraction": float(res["ice_rule_fraction"][-1]),
                "single_monopole_density": float(res["single_monopole_density"][-1]),
                "specific_heat_at_temperature_kB": cv_t,
                "entropy_at_temperature_kB": s_t,
                "entropy_err_kB": s_err,
                "residual_entropy_kB": s_t,
                "residual_entropy_err_kB": s_err,
            }
        )

    if max_cv_target > 0.05:
        msg_cv = (
            f"Specific heat C_v(T={t_target:.3g} K) reaches {max_cv_target:.3f} k_B/spin (> 0.05): "
            "residual_entropy_kB reports finite-temperature S(temperature_K)/k_B rather than T -> 0 residual entropy."
        )
        scan_warnings.append(msg_cv)

    return {
        "material_preset": material_preset,
        "supercell": (lx, lx, lx),
        "temperature_K": t_target,
        "kagome_ice_plateau_theory_over_mu_eff": 1.0 / 3.0,
        "saturation_111_theory_over_mu_eff": 0.5,
        "points": points,
        "warnings": scan_warnings,
    }


def render_lswt_spin_ice_html(output_path: str | os.PathLike[str] | None = None) -> str:
    """
    Loads (and optionally writes to `output_path`) the zero-CDN standalone interactive HTML/Canvas
    explorer `docs/spin_ice_explorer.html` on pyrochlore dipolar spin ice (`equipoise.spin_ice`). The
    spin-wave panels that used to share this page are in `docs/spin_wave_explorer.html`.
    """
    from pathlib import Path

    repo_html = Path(__file__).resolve().parents[2] / "docs" / "spin_ice_explorer.html"
    if not repo_html.is_file():
        raise FileNotFoundError(f"Interactive HTML explorer not found at {repo_html}")
    html_text = repo_html.read_text(encoding="utf-8")
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(html_text, encoding="utf-8")
    return html_text



# ============================================================================
# Site-Selective Pyrochlore 17O NMR Engine: Tetrahedral-Center (8a/8b) & Bridging 48f O(2)/O(1)
# ============================================================================


def build_ewald_dipolar_field_tensor_T(
    probe_positions: np.ndarray,
    spin_positions: np.ndarray,
    easy_axes: np.ndarray,
    box_lengths: Sequence[float],
    *,
    mu_eff_muB: float = 10.0,
    lattice_a_angstrom: float = 10.124,
    demag_factor: float | Sequence[float] = 1.0 / 3.0,
    alpha: float | None = None,
    n_real_cut: int | None = None,
    n_recip_cut: int | None = None,
    exclude_self: bool = False,
) -> np.ndarray:
    r"""
    Computes the exact 3D periodic Ewald-summed magnetic dipolar field tensor
    `\mathbf{F}_{\mathrm{Ewald}}[p, \alpha, j]` [in **Tesla**] at `N_p` non-coincident probe
    coordinates `probe_positions` (in cubic unit-cell units `a`) generated by `N_s` local-`<111>`
    Ising moments `\boldsymbol{\mu}_j = \mu_{\mathrm{eff}} \sigma_j \hat{\mathbf{d}}_j`:

        `\mathbf{B}_{\mathrm{dip}}(\mathbf{r}_p) = \sum_{j=0}^{N_s - 1} \mathbf{F}_{\mathrm{Ewald}}[p, :, j] \, \sigma_j`.

    Mathematically invariant to the Ewald splitting parameter `\alpha > 0` (`< 10^{-14} T`).
    Note that the standard 3D Ewald sum `f_real + f_recip(G != 0)` corresponds to zero internal
    demagnetizing field ("tin-foil" boundary condition `N_d = 0`), which already includes the
    Lorentz cavity field `+(1/3)\mu_0\mathbf{M}`. Subtracting the shape demagnetizing field
    `-N_d \mu_0 \mathbf{M}` (`f_macro = -(4\pi / V) N_d`) cancels the Lorentz cavity field for a
    spherical crystal in vacuum (`demag_factor = 1/3`, default, matching open-space spherical cutoff
    summation and Sala, ..., Kitagawa, Takigawa et al., Phys. Rev. Lett. 108, 217203 [2012]).
    """
    from .resonance import DIPOLE_T_ANG3_PER_MUB

    r_p = np.asarray(probe_positions, dtype=np.float64).reshape(-1, 3)
    r_s = np.asarray(spin_positions, dtype=np.float64).reshape(-1, 3)
    d_ax = np.asarray(easy_axes, dtype=np.float64).reshape(r_s.shape[0], 3)
    n_p, n_s = r_p.shape[0], r_s.shape[0]

    lx, ly, lz = float(box_lengths[0]), float(box_lengths[1]), float(box_lengths[2])
    vol = lx * ly * lz
    l_min = min(lx, ly, lz)
    l_max = max(lx, ly, lz)
    al = float(2.8 / l_min) if alpha is None else float(alpha)
    nr = max(3, int(math.ceil(4.6 / (al * l_min)))) if n_real_cut is None else int(n_real_cut)
    ng = max(6, int(math.ceil(12.2 * al * l_max / (2.0 * math.pi)))) if n_recip_cut is None else int(n_recip_cut)

    dr_base = r_p[:, None, :] - r_s[None, :, :]  # (N_p, N_s, 3)
    # Minimum-image coincidence guardrail
    box_arr = np.array([lx, ly, lz], dtype=np.float64)
    dr_min_img = dr_base - np.round(dr_base / box_arr[None, None, :]) * box_arr[None, None, :]
    coincident = np.linalg.norm(dr_min_img, axis=2) < 1.0e-6
    if exclude_self:
        # Probe on a spin: that spin itself is left out (its periodic images are kept).
        dr_base = np.where(coincident[:, :, None], 0.0, dr_base)
    elif bool(np.any(coincident)):
        raise ValueError("probe_positions must not coincide with magnetic spin_positions.")

    two_al_sqrtpi = 2.0 * al / math.sqrt(math.pi)
    f_real = np.zeros((n_p, 3, n_s), dtype=np.float64)

    # 1. Real-space lattice sum
    for nx in range(-nr, nr + 1):
        for ny in range(-nr, nr + 1):
            for nz in range(-nr, nr + 1):
                shift = np.array([nx * lx, ny * ly, nz * lz], dtype=np.float64)
                r_vec = dr_base + shift[None, None, :]  # (N_p, N_s, 3)
                r2 = np.sum(r_vec * r_vec, axis=2)
                self_pair = coincident & (nx == 0 and ny == 0 and nz == 0)
                r2 = np.where(self_pair, 1.0, r2)
                r_abs = np.sqrt(r2)
                if float(np.min(r_abs)) * al > 5.6:
                    continue
                erfc_ar = _ERFC_VEC(al * r_abs)
                exp_ar2 = np.exp(-(al * al) * r2)
                b_r = erfc_ar / (r2 * r_abs) + two_al_sqrtpi * exp_ar2 / r2
                b_r = np.where(self_pair, -4.0 * al**3 / (3.0 * math.sqrt(math.pi)), b_r)
                c_r = (3.0 * erfc_ar / (r2 * r2 * r_abs)) + two_al_sqrtpi * (
                    3.0 / (r2 * r2) + (2.0 * al * al) / r2
                ) * exp_ar2
                dj_r = np.einsum("ja,pja->pj", d_ax, r_vec)  # (N_p, N_s)
                f_real += (c_r * dj_r)[:, None, :] * np.transpose(r_vec, (0, 2, 1)) - b_r[:, None, :] * d_ax.T[None, :, :]

    # 2. Reciprocal-space sum factorized via O((N_p + N_s) * M_G) outer product
    gx_1d = (2.0 * math.pi / lx) * np.arange(-ng, ng + 1, dtype=np.float64)
    gy_1d = (2.0 * math.pi / ly) * np.arange(-ng, ng + 1, dtype=np.float64)
    gz_1d = (2.0 * math.pi / lz) * np.arange(-ng, ng + 1, dtype=np.float64)
    gx, gy, gz = np.meshgrid(gx_1d, gy_1d, gz_1d, indexing="ij")
    g_vecs = np.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], axis=1)
    g2 = np.sum(g_vecs * g_vecs, axis=1)
    g2_cut = (2.0 * al * 5.7) ** 2
    mask = (g2 > 1.0e-14) & (g2 <= g2_cut)
    g_keep = g_vecs[mask]
    g2_keep = g2[mask]

    sqrt_w = np.sqrt((4.0 * math.pi / vol) * np.exp(-g2_keep / (4.0 * al * al)) / g2_keep)
    phase_p = np.exp(1.0j * (r_p @ g_keep.T)) * sqrt_w[None, :]  # (N_p, M_G)
    phi_pag = phase_p[:, None, :] * g_keep.T[None, :, :]  # (N_p, 3, M_G)
    psi_jg = (d_ax @ g_keep.T) * np.exp(1.0j * (r_s @ g_keep.T)) * sqrt_w[None, :]  # (N_s, M_G)
    f_recip = -np.real(np.einsum("pag,jg->paj", phi_pag, psi_jg.conj()))

    # 3. G = 0 macroscopic shape-demagnetizing boundary term:
    # `f_real + f_recip(G != 0)` already contains the +(1/3) mu_0 M Lorentz cavity contribution (N_d = 0
    # tin-foil limit), so the shape demagnetizing field enters as -N_d mu_0 M (cancelling the Lorentz
    # cavity field at N_d = 1/3 for a spherical crystal in open space).
    nd_3 = _parse_demag_factor(demag_factor)
    f_macro = (-(4.0 * math.pi / vol) * nd_3)[None, :, None] * d_ax.T[None, :, :]

    pref_tesla = (DIPOLE_T_ANG3_PER_MUB * float(mu_eff_muB)) / (float(lattice_a_angstrom) ** 3)
    return pref_tesla * (f_real + f_recip + f_macro)


def build_pyrochlore_oxygen_sites(
    model: PyrochloreSpinIceModel,
    *,
    x_48f: float = 0.329,
) -> Dict[str, Any]:
    r"""
    Constructs exact 3D periodic coordinates, nearest-neighbor `R^{3+}` indices, and local `C_{2v}`
    electric-field-gradient (EFG) principal-axis rotation matrices `R_{\mathrm{EFG}} \in SO(3)` for
    both distinct oxygen Wyckoff orbits of cubic pyrochlore `R_2\mathrm{Ti_2O_7}` (`Fd\bar{3}m`, No. 227):

    - **Tetrahedral-Center Oxygen (`tet_center`, `8 L_x L_y L_z` sites, `1 / f.u.`)**:
      Sits at the `T_d` center of every `R_4` tetrahedron (`r_{R-O} = (\sqrt{3}/8) a \approx 2.192 \text{ \AA}`,
      `\nu_Q == 0` by cubic `T_d` point symmetry).
      *Crystallographic naming note*: denoted **`O(1)` (`8a`)** in Origin Choice 1 [G. Sala, ..., K. Kitagawa,
      M. Takigawa et al., Phys. Rev. Lett. 108, 217203 (2012)] and **`O(2)` / `O'` (`8b`)** in International
      Tables Origin Choice 2 [`R_2\mathrm{Ti_2O(1)_6O(2)_1}`].
    - **Framework Bridging Oxygen (`bridging_48f`, `48 L_x L_y L_z` sites, `6 / f.u.`)**:
      Coordinated by **2 `R^{3+}` ions** (`r_{R-O} \approx 2.490 \text{ \AA}` at `x_{48f} = 0.329`) and
      **2 `\mathrm{Ti}^{4+}` ions** (`r_{\mathrm{Ti-O}} \approx 1.960 \text{ \AA}`) with `C_{2v}` (`mm2`)
      symmetry (`\nu_Q \neq 0, \eta \in [0, 1]`). Denoted **`O(2)` (`48f`)** in Origin Choice 1 [Sala et al. 2012]
      and **`O(1)` (`48f`)** in Origin Choice 2.
    """
    xf = float(x_48f)
    if not (0.28 <= xf <= 0.375):
        raise ValueError(f"Pyrochlore 48f positional parameter x_48f must lie in [0.28, 0.375], got {xf}")

    box = np.array(model.box_lengths, dtype=np.float64)

    # 1. 8 * Lx * Ly * Lz tetrahedral-center oxygen sites (ordered identically to model.tet_spins: up then down)
    fcc_cells: List[np.ndarray] = []
    for ix in range(model.lx):
        for iy in range(model.ly):
            for iz in range(model.lz):
                cell_v = np.array([float(ix), float(iy), float(iz)], dtype=np.float64)
                for f_off in _FCC_OFFSETS:
                    fcc_cells.append(cell_v + f_off)

    pos_tet = np.zeros((model.n_tet, 3), dtype=np.float64)
    n_half = model.n_tet // 2
    q_shift = np.array([0.125, 0.125, 0.125], dtype=np.float64)
    for idx_f, f_pos in enumerate(fcc_cells):
        pos_tet[idx_f] = (f_pos + q_shift) % box
        pos_tet[n_half + idx_f] = (f_pos - q_shift) % box
    nn4_tet = np.array(model.tet_spins, dtype=np.int64)  # (N_tet, 4)

    # 2. 48 * Lx * Ly * Lz bridging 48f oxygen sites + Ti sublattice for exact C_{2v} EFG principal axes
    ti_list: List[np.ndarray] = []
    for f_pos in fcc_cells:
        for b_off in _PYRO_BASIS:
            ti_list.append((f_pos + 0.5 + b_off) % box)
    ti_pos = np.asarray(ti_list, dtype=np.float64)

    dlt = xf - 0.125
    pos_48f_list: List[np.ndarray] = []
    c2_axes_list: List[np.ndarray] = []
    for f_pos in fcc_cells:
        for c_base in (np.array([0.625, 0.625, 0.625]), np.array([0.375, 0.375, 0.375])):
            c_ti = f_pos + c_base
            for ax in range(3):
                for pm in (-1.0, +1.0):
                    v = c_ti.copy()
                    v[ax] += pm * dlt
                    pos_48f_list.append(v % box)
                    e_c2 = np.zeros(3, dtype=np.float64)
                    e_c2[ax] = pm
                    c2_axes_list.append(e_c2)

    pos_48f = np.asarray(pos_48f_list, dtype=np.float64)
    c2_axes = np.asarray(c2_axes_list, dtype=np.float64)
    n_48f = pos_48f.shape[0]

    # Nearest 2 Dy and nearest 2 Ti of the 48 sites of cell (0, 0, 0) -> exact C_{2v} EFG rotation R_EFG in SO(3).
    # All other cells follow by translation (the full distance table would need O(N^2) memory, 20 GB at L = 8).
    pos_cell = pos_48f[:48]
    dr_dy = model.positions[None, :, :] - pos_cell[:, None, :]
    dr_dy -= np.round(dr_dy / box[None, None, :]) * box[None, None, :]
    dist_dy = np.linalg.norm(dr_dy, axis=2)
    nn2_cell = np.argsort(dist_dy, axis=1)[:, :2]  # (48, 2)

    dr_ti = ti_pos[None, :, :] - pos_cell[:, None, :]
    dr_ti -= np.round(dr_ti / box[None, None, :]) * box[None, None, :]
    dist_ti = np.linalg.norm(dr_ti, axis=2)
    nn2_ti = np.argsort(dist_ti, axis=1)[:, :2]  # (48, 2)

    n_cells = model.lx * model.ly * model.lz
    cells = np.stack(np.unravel_index(np.arange(n_cells), (model.lx, model.ly, model.lz)), axis=1)  # (V, 3)
    shifted = cells[:, None, None, :] + cells[nn2_cell // 16][None, :, :, :]  # (V, 48, 2, 3)
    shifted %= np.array([model.lx, model.ly, model.lz])
    nn2_dy = (
        16 * ((shifted[..., 0] * model.ly + shifted[..., 1]) * model.lz + shifted[..., 2]) + nn2_cell[None, :, :] % 16
    ).reshape(n_48f, 2)

    efg_cell = np.zeros((48, 3, 3), dtype=np.float64)
    for p in range(48):
        t0, t1 = int(nn2_ti[p, 0]), int(nn2_ti[p, 1])
        chord_ti = dr_ti[p, t1] - dr_ti[p, t0]
        ez = chord_ti / max(1.0e-15, float(np.linalg.norm(chord_ti)))  # major EFG axis along short Ti-O-Ti chord
        ey = c2_axes[p]  # local C_2 symmetry axis (orthogonal to chord_ti by Fd-3m symmetry!)
        ey = ey - float(np.dot(ey, ez)) * ez
        ey /= max(1.0e-15, float(np.linalg.norm(ey)))
        ex = np.cross(ey, ez)  # along Dy-Dy chord, guaranteeing det(R_EFG) == +1
        efg_cell[p] = np.column_stack([ex, ey, ez])
    efg_rot_48f = np.tile(efg_cell, (n_cells, 1, 1))

    r_dy_tet_ang = float(np.linalg.norm(
        (model.positions[nn4_tet[0, 0]] - pos_tet[0]) - np.round((model.positions[nn4_tet[0, 0]] - pos_tet[0]) / box) * box
    )) * model.lattice_a_angstrom
    r_dy_48f_ang = float(dist_dy[0, nn2_dy[0, 0]]) * model.lattice_a_angstrom
    r_ti_48f_ang = float(dist_ti[0, nn2_ti[0, 0]]) * model.lattice_a_angstrom

    return {
        "x_48f": xf,
        "tet_center_positions": pos_tet,
        "tet_center_nn4_dy": nn4_tet,
        "tet_center_dy_distance_angstrom": r_dy_tet_ang,
        "bridging_48f_positions": pos_48f,
        "bridging_48f_nn2_dy": nn2_dy,
        "bridging_48f_efg_rotations": efg_rot_48f,
        "bridging_48f_dy_distance_angstrom": r_dy_48f_ang,
        "bridging_48f_ti_distance_angstrom": r_ti_48f_ang,
    }


def _resolve_oxygen_site_mode(oxygen_site: str) -> str:
    key = str(oxygen_site).strip().lower().replace("-", "_").replace(" ", "")
    if key in ("both", "all", "enriched_crystal", "o1_and_o2"):
        return "both"
    if key in ("tet_center", "tetrahedral_center", "8a", "8b", "o_prime", "o'", "o1_8a", "o2_8b", "o1_sala", "o2_oc2"):
        return "tet_center"
    if key in ("48f", "bridging_48f", "o2_48f", "o1_48f", "o2_sala", "o1_oc2", "o(2)", "o2"):
        return "bridging_48f"
    raise ValueError(
        f"Unsupported oxygen_site={oxygen_site!r}; use 'both', 'bridging_48f' (48f O(2) in Sala et al. PRL 2012), "
        "or 'tet_center' (8a/8b tetrahedral center: O(1) in Sala et al. PRL 2012 / O(2) in Origin Choice 2)."
    )


def _eval_spin52_quadrupolar_transitions_MHz(
    b_tot_T: np.ndarray,
    efg_rots: np.ndarray,
    *,
    gamma_MHz_per_T: float,
    nu_Q_MHz: float,
    eta: float,
    rf_direction: Sequence[float] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized exact `6 x 6` (`I = 5/2`) Zeeman + rotated `C_{2v}` electric-quadrupole solver for a
    batch of `N_batch` `^{17}O` sites (`b_tot_T` shape `(N_batch, 3)`, `efg_rots` shape `(N_batch, 3, 3)`).
    Returns `(transition_freqs_MHz, transition_weights)` each of shape `(N_batch, 15)` over all `a < b`.
    """
    from .single_ion import spin_matrices

    n_b = b_tot_T.shape[0]
    s_ops = spin_matrices(2.5)
    ix, iy, iz = s_ops["Sx"], s_ops["Sy"], s_ops["Sz"]
    # Rotate magnetic field into each site's local EFG principal-axis frame: B_pas = R_EFG^T @ B_tot
    b_pas = np.einsum("pji,pj->pi", efg_rots, b_tot_T)  # (N_b, 3)

    hq_pas = (float(nu_Q_MHz) / 6.0) * (
        3.0 * (iz @ iz) - 8.75 * np.eye(6, dtype=np.complex128) + float(eta) * ((ix @ ix) - (iy @ iy))
    )
    gam = float(gamma_MHz_per_T)
    h_batch = (
        hq_pas[None, :, :]
        - gam
        * (
            b_pas[:, 0, None, None] * ix[None, :, :]
            + b_pas[:, 1, None, None] * iy[None, :, :]
            + b_pas[:, 2, None, None] * iz[None, :, :]
        )
    )
    evals, evecs = np.linalg.eigh(h_batch)  # (N_b, 6), (N_b, 6, 6)

    # Precompute matrix elements of Ix, Iy, Iz in eigenbasis: M_alpha = V^dag I_alpha V
    mx = np.einsum("pia,ij,pjb->pab", evecs.conj(), ix, evecs)
    my = np.einsum("pia,ij,pjb->pab", evecs.conj(), iy, evecs)
    mz = np.einsum("pia,ij,pjb->pab", evecs.conj(), iz, evecs)

    pair_a, pair_b = np.triu_indices(6, k=1)  # 15 upper-triangle transitions
    freqs_15 = np.abs(evals[:, pair_b] - evals[:, pair_a])  # (N_b, 15)

    if rf_direction is not None:
        e_rf = np.asarray(rf_direction, dtype=np.float64).reshape(3)
        e_rf /= max(1.0e-15, float(np.linalg.norm(e_rf)))
        erf_pas = np.einsum("pji,j->pi", efg_rots, e_rf)  # (N_b, 3)
        m_rf = (
            erf_pas[:, 0, None] * mx[:, pair_a, pair_b]
            + erf_pas[:, 1, None] * my[:, pair_a, pair_b]
            + erf_pas[:, 2, None] * mz[:, pair_a, pair_b]
        )
        weights_15 = np.abs(m_rf) ** 2
    else:
        # Powder / perpendicular-coil average: 0.5 * (|I_x|^2 + |I_y|^2 + |I_z|^2 - |b_hat . I|^2)
        b_norm = np.linalg.norm(b_pas, axis=1, keepdims=True)
        b_hat = np.where(b_norm > 1.0e-12, b_pas / np.maximum(1.0e-12, b_norm), np.array([[0.0, 0.0, 1.0]]))
        m_par = (
            b_hat[:, 0, None] * mx[:, pair_a, pair_b]
            + b_hat[:, 1, None] * my[:, pair_a, pair_b]
            + b_hat[:, 2, None] * mz[:, pair_a, pair_b]
        )
        tot_i2 = (
            np.abs(mx[:, pair_a, pair_b]) ** 2
            + np.abs(my[:, pair_a, pair_b]) ** 2
            + np.abs(mz[:, pair_a, pair_b]) ** 2
        )
        weights_15 = 0.5 * np.maximum(0.0, tot_i2 - np.abs(m_par) ** 2)

    # Normalize transition weights: when an explicit rf_direction is given, divide by the
    # pure-Zeeman perpendicular-coil total weight sum_{m} |<m|I_x|m-1>|^2 = 35/4 = 8.75 so
    # a coil parallel to the local quantization axis properly suppresses the NMR signal.
    if rf_direction is not None:
        weights_norm = weights_15 / 8.75
    else:
        w_sum = np.sum(weights_15, axis=1, keepdims=True)
        weights_norm = np.where(w_sum > 1.0e-15, weights_15 / np.maximum(1.0e-15, w_sum), 0.0)
    return freqs_15, weights_norm


def build_pyrochlore_b_sites(model: PyrochloreSpinIceModel) -> Dict[str, Any]:
    r"""
    Constructs exact 3D periodic coordinates and nearest-neighbor 6-`A`-site coordination lists
    for the non-magnetic pyrochlore `16d` B-site (`Ti^{4+}` / `Sn^{4+}` in `R_2B_2O_7`, `16 L_x L_y L_z`
    sites shifted by `(1/2, 1/2, 1/2)` relative to the `16c` magnetic `A`-sites).
    """
    box = np.array(model.box_lengths, dtype=np.float64)
    pos_16_a, _ = _pyrochlore_cell_basis_16()
    basis_b_16 = (pos_16_a + 0.5) % 1.0

    b_pos = np.zeros((model.n_spins, 3), dtype=np.float64)
    idx = 0
    for ix in range(model.lx):
        for iy in range(model.ly):
            for iz in range(model.lz):
                cell_v = np.array([float(ix), float(iy), float(iz)], dtype=np.float64)
                b_pos[idx : idx + 16] = (cell_v[None, :] + basis_b_16) % box[None, :]
                idx += 16

    # Build exact 6-NN A-site index table using O(N) quarter-cell integer lookup (no O(N^2) distance matrix)
    gx, gy, gz = 4 * model.lx, 4 * model.ly, 4 * model.lz
    a_coord = np.round(4.0 * model.positions).astype(np.int64)
    a_lookup: Dict[Tuple[int, int, int], int] = {
        (int(a_coord[i, 0]) % gx, int(a_coord[i, 1]) % gy, int(a_coord[i, 2]) % gz): i
        for i in range(model.n_spins)
    }
    b_coord = np.round(4.0 * b_pos).astype(np.int64)
    nn6 = np.zeros((model.n_spins, 6), dtype=np.int64)
    # Every 16d B-site has 6 nearest A-sites at quarter-cell displacement r^2 = 2 (r = sqrt(2)/4 * a)
    nn_vecs = [
        (vx, vy, vz)
        for vx in (-1, 0, 1)
        for vy in (-1, 0, 1)
        for vz in (-1, 0, 1)
        if vx * vx + vy * vy + vz * vz == 2
    ]
    for p in range(model.n_spins):
        bx, by, bz = int(b_coord[p, 0]), int(b_coord[p, 1]), int(b_coord[p, 2])
        found: List[int] = []
        for vx, vy, vz in nn_vecs:
            key = ((bx + vx) % gx, (by + vy) % gy, (bz + vz) % gz)
            if key in a_lookup:
                found.append(a_lookup[key])
        nn6[p] = found[:6]

    r_ab_ang = (math.sqrt(2.0) / 4.0) * model.lattice_a_angstrom
    return {
        "basis_positions_16": basis_b_16,
        "b_site_positions": b_pos,
        "b_site_nn6_a": nn6,
        "b_site_a_distance_angstrom": r_ab_ang,
    }


def _evaluate_periodic_probe_fields_fft_T(
    model: PyrochloreSpinIceModel,
    probe_basis_positions: np.ndarray,
    sigmas: np.ndarray,
    *,
    demag_factor: float | Sequence[float] = 1.0 / 3.0,
    exclude_self: bool = False,
) -> np.ndarray:
    r"""
    Evaluates exact 3D periodic Ewald dipolar fields `\mathbf{B}_{\mathrm{dip}}(\mathbf{c}_a, u)` [T]
    at all `V \cdot M_p` periodic replicas of `M_p` cell-0 probe positions `probe_basis_positions`
    for `M_snap` spin configurations `sigmas` of shape `(M_snap, N_spins)` in O(M_snap N log N) time.

    Returns array of shape `(M_snap, V * M_p, 3)` ordered cell-major `(ix, iy, iz, u)`.
    Matches dense `build_ewald_dipolar_field_tensor_T @ sigma` to machine precision (`< 10^{-13} T`)
    while using only `M_p * 3 * N_spins` doubles (`9.44 MB` for `48f` at `L = 8` vs `4.83 GB` dense).
    """
    basis_p = np.asarray(probe_basis_positions, dtype=np.float64).reshape(-1, 3)
    m_p = basis_p.shape[0]
    lx, ly, lz = model.lx, model.ly, model.lz
    n_cells = lx * ly * lz
    snaps = np.asarray(sigmas, dtype=np.float64).reshape(-1, model.n_spins)
    m_snap = snaps.shape[0]

    # Compute exact Ewald field tensor ONLY for cell-0 probe basis (M_p, 3, N_spins)
    f0 = build_ewald_dipolar_field_tensor_T(
        basis_p,
        model.positions,
        model.easy_axes,
        model.box_lengths,
        mu_eff_muB=model.mu_eff_muB,
        lattice_a_angstrom=model.lattice_a_angstrom,
        demag_factor=demag_factor,
        exclude_self=exclude_self,
    )
    # Reshape to (M_p, 3, Lx, Ly, Lz, 16)
    f0_6d = f0.reshape(m_p, 3, lx, ly, lz, 16)
    # Cross-correlation B(c_a, u) = sum_{c_b, q} F0[u, :, (c_b - c_a) mod L, q] * sigma(c_b, q)
    # By FFT correlation theorem: FFT(B)[k] = conj(FFT(F0)[k]) * FFT(sigma)[k]!
    fft_f0_conj = np.conj(np.fft.rfftn(f0_6d, axes=(2, 3, 4)))  # (M_p, 3, Lx, Ly, Lz//2+1, 16)
    snaps_5d = snaps.reshape(m_snap, lx, ly, lz, 16)
    fft_sig = np.fft.rfftn(snaps_5d, axes=(1, 2, 3))  # (M_snap, Lx, Ly, Lz//2+1, 16)

    # Contract over basis index q=0..15 -> (M_snap, Lx, Ly, Lz//2+1, M_p, 3)
    fft_b = np.einsum("uaxyzq,mxyzq->mxyzua", fft_f0_conj, fft_sig)
    b_real = np.fft.irfftn(fft_b, s=(lx, ly, lz), axes=(1, 2, 3))  # (M_snap, Lx, Ly, Lz, M_p, 3)
    return np.ascontiguousarray(b_real.reshape(m_snap, n_cells * m_p, 3), dtype=np.float64)


def save_spin_ice_checkpoint(
    path: str | os.PathLike[str],
    model: PyrochloreSpinIceModel,
    result: Dict[str, Any],
) -> Path:
    """Saves spin-ice CMC replica spin configurations and metadata to a compact `.npz` checkpoint."""
    out_p = Path(path)
    if out_p.suffix != ".npz":  # numpy appends it anyway
        out_p = out_p.with_name(out_p.name + ".npz")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    final_all = result.get("final_sigmas_all_T")
    if final_all is None:
        final_all = np.asarray(result["final_low_T_sigma"], dtype=np.int8).reshape(1, -1)
    else:
        final_all = np.asarray(final_all, dtype=np.int8)
    meta = {
        "preset_name": model.preset_name,
        "supercell": [model.lx, model.ly, model.lz],
        "J_global_K": model.J_global_K,
        "J2_global_K": model.J2_global_K,
        "J3a_global_K": model.J3a_global_K,
        "J3b_global_K": model.J3b_global_K,
        "D_dipolar_K": model.D_dipolar_K,
        "demag_factor": model.demag_factor.tolist(),
        "field_tesla": model.field_tesla.tolist(),
        "mu_eff_muB": model.mu_eff_muB,
        "lattice_a_angstrom": model.lattice_a_angstrom,
        "temperatures_K": list(result["temperatures_K"]),
    }
    np.savez_compressed(
        out_p,
        final_sigmas_all_T=final_all,
        temperatures_K=np.asarray(result["temperatures_K"], dtype=np.float64),
        metadata_json=np.array(json.dumps(meta)),
    )
    return out_p


def load_spin_ice_checkpoint(path: str | os.PathLike[str]) -> Dict[str, Any]:
    """Loads a `.npz` spin-ice CMC checkpoint created by `save_spin_ice_checkpoint`."""
    in_p = Path(path)
    if in_p.suffix != ".npz" and not in_p.exists():
        in_p = in_p.with_name(in_p.name + ".npz")
    with np.load(in_p, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"].item()))
        sigmas = np.asarray(data["final_sigmas_all_T"], dtype=np.int8)
        temps = np.asarray(data["temperatures_K"], dtype=np.float64)
    return {
        "metadata": meta,
        "temperatures_K": temps.tolist(),
        "final_sigmas_all_T": sigmas,
    }


def simulate_spin_ice_17o_nmr(
    model: PyrochloreSpinIceModel | None = None,
    *,
    temperatures_K: Sequence[float] = (0.35, 1.0, 2.5, 8.0),
    oxygen_site: str = "both",
    material_preset: str = "dy2ti2o7",
    lx: int = 2,
    field_tesla: Sequence[float] | None = None,
    x_48f: float = 0.329,
    A_tr_tet_T_per_muB: float = 0.0,
    A_tr_48f_T_per_muB: float = 0.0,
    nu_Q_48f_MHz: float = 0.85,
    eta_48f: float = 0.35,
    demag_factor: float | Sequence[float] | None = None,
    rf_direction: Sequence[float] | None = None,
    fwhm_MHz: float = 0.35,
    freqs_MHz: Sequence[float] | np.ndarray | None = None,
    n_freq_points: int = 361,
    n_therm: int = 350,
    n_meas: int = 960,
    n_snapshots_per_T: int = 32,
    loop_moves_per_sweep: int = 4,
    monopole_attempt_tau0_s: float = 1.0e-11,
    orbach_cef_gap_K: float = 240.0,
    orbach_tau0_s: float = 2.5e-12,
    use_cpp: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    r"""
    Site-selective `^{17}\mathrm{O}` (`I = 5/2`, `\gamma / 2\pi = -5.77185 \text{ MHz/T}`) NMR
    forward-probe simulator on 3D Pyrochlore Spin Ice (`\mathrm{Dy_2Ti_2O_7}`, `\mathrm{Ho_2Ti_2O_7}`),
    coupling KAME-style schedule-invariant Deterministic CMC spin-ice / monopole ensembles directly
    to exact 3D periodic Ewald dipolar + transferred hyperfine fields and `6 \times 6` (`I = 5/2`)
    quadrupolar diagonalization:

    - **Tetrahedral-Center Site (`tet_center`, `8a` `O(1)` in Sala, ..., Kitagawa, Takigawa et al.,
      PRL 108, 217203 [2012] / `8b` `O(2)` in `Fd\bar{3}m` Origin Choice 2, `1 / f.u.`, `\nu_Q = 0`)**:
      Resolves the high-field `2-in-2-out` ice-rule `<100>` peak (`4.068 T` bare 4-spin nearest-neighbor
      dipole, reinforced by correlated 3D Ewald ice-rule loops to `~4.33 T` / `~24.97 MHz`),
      the discrete `\sqrt{3}/2 = 86.6%` lower-field `3-in-1-out` magnetic-monopole `<111>` satellite
      (`3.523 T` bare 4-spin, `~3.69 T` / `~21.3 MHz` full 3D Ewald), the `0 T` double-monopole peak,
      and the `~4.5–5×` `1/r^2` magnetic Coulomb internal-field broadening `\sigma_{|B|, \mathrm{ice}}(T)`
      of `2-in-2-out` tetrahedra.
    - **Framework Bridging Site (`bridging_48f`, `48f` `O(2)` in Sala et al. PRL 2012 / `O(1)` in
      Origin Choice 2, `6 / f.u.`, `C_{2v}` EFG `\nu_Q \neq 0, \eta \neq 0`)**:
      Resolves the `2 : 1` ice-rule bimodal split between antiparallel `in-out` `R_2` pairs (weight `4/6`:
      bare nearest-neighbor 2-spin field `|B_{\mathrm{nn2}}| \approx 0.501 T`, screened by further-neighbor
      3D Ewald ice-rule flux to `|B_{\mathrm{Ewald}}| \approx 0.17–0.18 T` at `0.35 K`) and parallel
      `in-in / out-out` `R_2` pairs (weight `2/6`: bare 2-spin `|B_{\mathrm{nn2}}| \approx 1.158 T`,
      3D Ewald `|B_{\mathrm{Ewald}}| \approx 0.79–0.80 T` at `0.35 K`), together with exact `6 \times 6`
      `I = 5/2` quadrupolar satellite splittings under zero or arbitrary external vector magnetic field `\mathbf{B}_{\mathrm{ext}}`.
    - **Bloembergen-Purcell-Pound (BPP) Monopole + CEF-Orbach `1 / T_1(T)`**:
      Combines the CMC transverse internal-field variance `\langle \delta B_\perp^2 \rangle_T` with
      activated monopole hopping and high-`T` crystal-field Orbach spin flips [K. Kitagawa et al.,
      Phys. Rev. B 77, 214403 (2008)].
    """
    from .resonance import get_nuclear_isotope

    site_mode = _resolve_oxygen_site_mode(oxygen_site)
    if demag_factor is None:
        # The shape used in the Monte Carlo run; a sphere when no model is given.
        demag_factor = 1.0 / 3.0 if model is None else model.demag_factor
    demag_factor = _parse_demag_factor(demag_factor)
    if model is None:
        b_init = (0.0, 0.0, 0.0) if field_tesla is None else tuple(float(x) for x in field_tesla)
        mod = PyrochloreSpinIceModel(
            lx=lx,
            material_preset=material_preset,
            demag_factor=demag_factor,
            field_tesla=b_init,
        )
    else:
        mod = model
        if field_tesla is not None:
            b_override = np.asarray(field_tesla, dtype=np.float64).reshape(3)
            if not np.allclose(b_override, mod.field_tesla, atol=1.0e-12):
                mod = PyrochloreSpinIceModel(
                    lx=mod.lx,
                    ly=mod.ly,
                    lz=mod.lz,
                    J_global_K=mod.J_global_K,
                    J2_global_K=mod.J2_global_K,
                    J3a_global_K=mod.J3a_global_K,
                    J3b_global_K=mod.J3b_global_K,
                    D_dipolar_K=mod.D_dipolar_K,
                    J_nn_override_K=mod.J_nn_K,
                    demag_factor=mod.demag_factor,
                    field_tesla=b_override,
                    mu_eff_muB=mod.mu_eff_muB,
                    lattice_a_angstrom=mod.lattice_a_angstrom,
                )

    iso = get_nuclear_isotope("17O")
    gamma_17o = float(iso.gamma_MHz_per_T)  # -5.7718497 MHz / T
    abs_gamma = abs(gamma_17o)

    t_req = _positive_temperatures(temperatures_K)
    # Augment with high-T Parallel-Tempering anchor replicas if max(T) < 12 K so low-T ice states thermalize thoroughly!
    t_anchors = [24.0, 12.0, 6.0, 3.0] if float(np.max(t_req)) < 10.0 else []
    t_union = np.unique(np.round(np.concatenate([t_req, np.asarray(t_anchors, dtype=np.float64)]), 8))
    t_desc = np.sort(t_union)[::-1].copy()
    req_indices_in_desc = [int(np.argmin(np.abs(t_desc - tv))) for tv in t_req]

    n_snaps = max(4, int(n_snapshots_per_T))
    n_meas_eff = max(int(n_meas), n_snaps * 10)
    stride = max(1, n_meas_eff // n_snaps)

    raw_cmc = mod.run_cmc(
        t_desc,
        n_therm=int(n_therm),
        n_meas=n_meas_eff,
        chunk_sweeps=10,
        loop_moves_per_sweep=int(loop_moves_per_sweep),
        enable_loop_updates=True,
        enable_bkl_low_t=True,
        record_low_t_corr=False,
        snapshot_stride=stride,
        max_snapshots_per_T=n_snaps,
        use_cpp=bool(use_cpp),
        seed=int(seed),
    )
    snaps_all = raw_cmc["sampled_sigmas_per_T"]
    assert snaps_all is not None

    oxy = build_pyrochlore_oxygen_sites(mod, x_48f=x_48f)
    b_ext_vec = mod.field_tesla.copy()

    # Collect transitions & internal-field distributions at each requested temperature via O(N log N) 3D FFT
    do_tet = site_mode in ("both", "tet_center")
    do_48f = site_mode in ("both", "bridging_48f")

    tet_records: List[Dict[str, Any]] = []
    b48_records: List[Dict[str, Any]] = []
    max_freq_seen = abs_gamma * (float(np.linalg.norm(b_ext_vec)) + 6.0)

    n_half = mod.n_tet // 2
    eta_tet_sign = np.where(np.arange(mod.n_tet) < n_half, 1, -1)

    for k_desc in req_indices_in_desc:
        sig_stack = np.asarray(snaps_all[k_desc], dtype=np.float64)  # (M_snap, N_spins)
        m_snap = sig_stack.shape[0]

        if do_tet:
            b_tet = mod.compute_local_fields(
                sig_stack,
                site="tet_center",
                demag_factor=demag_factor,
                A_tr_T_per_muB=A_tr_tet_T_per_muB,
                include_external_field=True,
            )["fields_T"]
            b_tet_mag = np.linalg.norm(b_tet, axis=2)  # (M_snap, N_tet)
            nu_tet = abs_gamma * b_tet_mag
            max_freq_seen = max(max_freq_seen, float(np.max(nu_tet)) + 3.0)

            # Transverse RF coil polarization weight sin^2(theta_rf) = 1 - (e_rf . b_hat)^2
            if rf_direction is not None:
                e_rf_vec = np.asarray(rf_direction, dtype=np.float64).reshape(3)
                e_rf_vec = e_rf_vec / max(1.0e-15, float(np.linalg.norm(e_rf_vec)))
                b_hat_all = np.where(
                    b_tet_mag[:, :, None] > 1.0e-12,
                    b_tet / np.maximum(1.0e-12, b_tet_mag[:, :, None]),
                    np.array([[[0.0, 0.0, 1.0]]]),
                )
                cos_rf = np.einsum("mta,a->mt", b_hat_all, e_rf_vec)
                w_tet_rf: np.ndarray | None = np.maximum(0.0, 1.0 - cos_rf * cos_rf)
            else:
                w_tet_rf = None

            # Classify every tetrahedron by local monopole charge |Q_t| in {0 (2-in-2-out), 1 (monopole), 2 (double)}
            nn4 = oxy["tet_center_nn4_dy"]
            tet_sum = np.sum(sig_stack[:, nn4], axis=2) * eta_tet_sign[None, :]  # in {-4, -2, 0, +2, +4}
            abs_q = np.abs(np.round(0.5 * tet_sum)).astype(np.int64)

            ice_mask = abs_q == 0
            mono_mask = abs_q == 1
            dbl_mask = abs_q == 2
            ice_b_vals = b_tet_mag[ice_mask]
            mono_b_vals = b_tet_mag[mono_mask]

            # Transverse snapshot-to-snapshot field variance <delta B_perp^2>_T for BPP 1/T_1
            b_mean_t = np.mean(b_tet, axis=0)  # (N_tet, 3)
            bn_t = np.linalg.norm(b_mean_t, axis=1, keepdims=True)
            b_hat_t = np.where(bn_t > 1.0e-9, b_mean_t / np.maximum(1.0e-9, bn_t), np.array([[0.0, 0.0, 1.0]]))
            db_vec = b_tet - b_mean_t[None, :, :]
            db_par = np.einsum("mta,ta->mt", db_vec, b_hat_t)
            db_perp2 = float(np.mean(np.sum(db_vec * db_vec, axis=2) - db_par * db_par))

            tet_records.append(
                {
                    "nu_all": nu_tet.reshape(-1),
                    "w_all": None if w_tet_rf is None else w_tet_rf.reshape(-1),
                    "nu_ice": nu_tet[ice_mask],
                    "w_ice": None if w_tet_rf is None else w_tet_rf[ice_mask],
                    "nu_mono": nu_tet[mono_mask],
                    "w_mono": None if w_tet_rf is None else w_tet_rf[mono_mask],
                    "nu_dbl": nu_tet[dbl_mask],
                    "w_dbl": None if w_tet_rf is None else w_tet_rf[dbl_mask],
                    "total_count": int(m_snap * mod.n_tet),
                    "ice_fraction": float(np.mean(ice_mask)),
                    "monopole_fraction": float(np.mean(mono_mask)),
                    "double_monopole_fraction": float(np.mean(dbl_mask)),
                    "mean_B_ice_T": float(np.mean(ice_b_vals)) if ice_b_vals.size > 0 else float("nan"),
                    "std_B_ice_coulomb_T": float(np.std(ice_b_vals)) if ice_b_vals.size > 0 else 0.0,
                    "mean_B_monopole_T": float(np.mean(mono_b_vals)) if mono_b_vals.size > 0 else float("nan"),
                    "db_perp2_T2": max(0.0, db_perp2),
                    "mean_omega_rad_s": 2.0 * math.pi * 1.0e6 * float(np.mean(nu_tet)),
                }
            )

        if do_48f:
            b_48 = mod.compute_local_fields(
                sig_stack,
                site="bridging_48f",
                demag_factor=demag_factor,
                x_48f=x_48f,
                A_tr_T_per_muB=A_tr_48f_T_per_muB,
                include_external_field=True,
            )["fields_T"]  # (M_snap, N_48f, 3)
            n_48 = b_48.shape[1]
            b_48_flat = b_48.reshape(m_snap * n_48, 3)
            rots_rep = np.tile(oxy["bridging_48f_efg_rotations"], (m_snap, 1, 1))
            freqs15, weights15 = _eval_spin52_quadrupolar_transitions_MHz(
                b_48_flat,
                rots_rep,
                gamma_MHz_per_T=gamma_17o,
                nu_Q_MHz=nu_Q_48f_MHz,
                eta=eta_48f,
                rf_direction=rf_direction,
            )
            max_freq_seen = max(max_freq_seen, float(np.max(freqs15)) + 3.0)

            # Classify each 48f site by whether its 2 nearest Dy spins are antiparallel (in-out) or parallel (in-in/out-out):
            # Note: the 2 nearest Dy of every 48f belong to the SAME tetrahedron, so sigma_0 * sigma_1 == -1 is in-out!
            nn2 = oxy["bridging_48f_nn2_dy"]
            prod_pair = (sig_stack[:, nn2[:, 0]] * sig_stack[:, nn2[:, 1]]).reshape(-1)  # -1 (in-out) or +1 (in-in/out-out)
            anti_mask = prod_pair < 0.0
            par_mask = ~anti_mask
            b_48_mag = np.linalg.norm(b_48_flat, axis=1)

            b48_mean = np.mean(b_48, axis=0)
            bn48 = np.linalg.norm(b48_mean, axis=1, keepdims=True)
            b48_hat = np.where(bn48 > 1.0e-9, b48_mean / np.maximum(1.0e-9, bn48), np.array([[0.0, 0.0, 1.0]]))
            db48 = b_48 - b48_mean[None, :, :]
            db48_par = np.einsum("mpa,pa->mp", db48, b48_hat)
            db48_perp2 = float(np.mean(np.sum(db48 * db48, axis=2) - db48_par * db48_par))

            b48_records.append(
                {
                    "freqs15": freqs15,
                    "weights15": weights15,
                    "anti_mask": anti_mask,
                    "par_mask": par_mask,
                    "antiparallel_in_out_fraction": float(np.mean(anti_mask)),
                    "parallel_in_in_fraction": float(np.mean(par_mask)),
                    "mean_B_antiparallel_T": float(np.mean(b_48_mag[anti_mask])) if np.any(anti_mask) else float("nan"),
                    "mean_B_parallel_T": float(np.mean(b_48_mag[par_mask])) if np.any(par_mask) else float("nan"),
                    "db_perp2_T2": max(0.0, db48_perp2),
                    "mean_omega_rad_s": 2.0 * math.pi * 1.0e6 * max(0.5, float(np.sum(freqs15 * weights15) / max(1, m_snap * n_48))),
                }
            )

    sigma_f = max(1.0e-4, float(fwhm_MHz)) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    if freqs_MHz is None:
        f_max = max(12.0, round(max_freq_seen, 1))
        min_pts = int(math.ceil(f_max / max(1.0e-4, 0.25 * sigma_f))) + 1
        f_grid = np.linspace(0.0, f_max, max(101, int(n_freq_points), min_pts))
    else:
        f_grid = np.asarray(freqs_MHz, dtype=np.float64).reshape(-1)
    inv_g_norm = 1.0 / (math.sqrt(2.0 * math.pi) * sigma_f)

    def _kde_1d(vals: np.ndarray, weights: np.ndarray | None, denom_total: float) -> np.ndarray:
        if vals.size == 0 or denom_total <= 0.0:
            return np.zeros_like(f_grid)
        vf = vals.reshape(-1)
        wf = np.ones(vf.size, dtype=np.float64) if weights is None else weights.reshape(-1).astype(np.float64, copy=False)
        # Fast O(N_lines + N_grid * N_kern) linear-binned histogram + single Gaussian convolution
        # whenever f_grid is uniformly spaced with df <= 0.5 * sigma_f (W33-6).
        if f_grid.size >= 4:
            diffs = np.diff(f_grid)
            df = float(diffs[0])
            if df > 0.0 and df <= 0.5 * sigma_f and bool(np.allclose(diffs, df, rtol=1.0e-5, atol=1.0e-12)):
                half_w = int(math.ceil(5.5 * sigma_f / df))
                n_grid = int(f_grid.size)
                n_pad = n_grid + 2 * half_w
                f0_pad = float(f_grid[0]) - half_w * df
                pos = (vf - f0_pad) / df
                idx0 = np.floor(pos).astype(np.int64)
                frac = pos - idx0
                hist = np.zeros(n_pad, dtype=np.float64)
                m0 = (idx0 >= 0) & (idx0 < n_pad)
                if np.any(m0):
                    np.add.at(hist, idx0[m0], wf[m0] * (1.0 - frac[m0]))
                idx1 = idx0 + 1
                m1 = (idx1 >= 0) & (idx1 < n_pad)
                if np.any(m1):
                    np.add.at(hist, idx1[m1], wf[m1] * frac[m1])
                kx = np.arange(-half_w, half_w + 1, dtype=np.float64) * (df / sigma_f)
                kern_1d = np.exp(-0.5 * (kx * kx))
                conv_full = np.convolve(hist, kern_1d, mode="same")
                acc = conv_full[half_w : half_w + n_grid]
                return inv_g_norm * (acc / float(denom_total))
        # Fallback for non-uniform or coarse custom frequency grids
        acc = np.zeros_like(f_grid)
        step = 4096
        for start in range(0, vf.size, step):
            end = min(vf.size, start + step)
            d_chunk = (f_grid[None, :] - vf[start:end, None]) / sigma_f
            kern = np.exp(-0.5 * (d_chunk * d_chunk))
            acc += wf[start:end] @ kern
        return inv_g_norm * (acc / float(denom_total))

    # Assemble per-temperature outputs + BPP monopole/Orbach 1/T_1(T)
    gamma_rad_s_T = 2.0 * math.pi * 1.0e6 * abs_gamma
    out_per_T: List[Dict[str, Any]] = []

    for m_i, tv in enumerate(t_req):
        k_desc = req_indices_in_desc[m_i]
        rho_m1 = max(1.0e-8, float(raw_cmc["single_monopole_density"][k_desc]))
        # Spin correlation rate 1 / tau_c(T) = rho_monopole(T) / tau_0 + exp(-Delta_CEF / T) / tau_Orbach
        inv_tau_c = (rho_m1 / float(monopole_attempt_tau0_s)) + (
            math.exp(-min(700.0, float(orbach_cef_gap_K) / float(tv))) / float(orbach_tau0_s)
        )
        tau_c_s = 1.0 / max(1.0e-30, inv_tau_c)

        entry: Dict[str, Any] = {
            "temperature_K": float(tv),
            "ice_rule_fraction": float(raw_cmc["ice_rule_fraction"][k_desc]),
            "single_monopole_density": float(raw_cmc["single_monopole_density"][k_desc]),
            "double_monopole_density": float(raw_cmc["double_monopole_density"][k_desc]),
            "spin_correlation_time_tau_c_s": tau_c_s,
        }

        sp_tet_tot = np.zeros_like(f_grid)
        sp_48_tot = np.zeros_like(f_grid)

        if do_tet:
            tr = tet_records[m_i]
            n_tot_tet = float(tr["total_count"])
            sp_tet_tot = _kde_1d(tr["nu_all"], tr["w_all"], n_tot_tet)
            sp_tet_ice = _kde_1d(tr["nu_ice"], tr["w_ice"], n_tot_tet)
            sp_tet_mono = _kde_1d(tr["nu_mono"], tr["w_mono"], n_tot_tet)
            sp_tet_dbl = _kde_1d(tr["nu_dbl"], tr["w_dbl"], n_tot_tet)
            w_tet = tr["mean_omega_rad_s"]
            t1_rate_tet = 0.5 * (gamma_rad_s_T ** 2) * tr["db_perp2_T2"] * (2.0 * tau_c_s / (1.0 + (w_tet * tau_c_s) ** 2))
            entry["tet_center_8a_8b"] = {
                "spectrum_total": sp_tet_tot.tolist(),
                "spectrum_ice_rule_2in2out": sp_tet_ice.tolist(),
                "spectrum_monopole_3in1out": sp_tet_mono.tolist(),
                "spectrum_double_monopole_4in0out": sp_tet_dbl.tolist(),
                "mean_B_ice_rule_T": tr["mean_B_ice_T"],
                "coulomb_broadening_std_B_ice_T": tr["std_B_ice_coulomb_T"],
                "mean_B_monopole_T": tr["mean_B_monopole_T"],
                "bpp_inv_t1_s_inv": float(t1_rate_tet),
            }

        if do_48f:
            br = b48_records[m_i]
            n_sites_snap = float(br["freqs15"].shape[0])
            sp_48_tot = _kde_1d(br["freqs15"], br["weights15"], n_sites_snap)
            am = br["anti_mask"]
            pm = br["par_mask"]
            sp_48_anti = _kde_1d(br["freqs15"][am], br["weights15"][am], n_sites_snap)
            sp_48_par = _kde_1d(br["freqs15"][pm], br["weights15"][pm], n_sites_snap)
            w_48 = br["mean_omega_rad_s"]
            t1_rate_48 = 0.5 * (gamma_rad_s_T ** 2) * br["db_perp2_T2"] * (2.0 * tau_c_s / (1.0 + (w_48 * tau_c_s) ** 2))
            entry["bridging_48f"] = {
                "spectrum_total": sp_48_tot.tolist(),
                "spectrum_antiparallel_in_out": sp_48_anti.tolist(),
                "spectrum_parallel_in_in_out_out": sp_48_par.tolist(),
                "antiparallel_in_out_fraction": br["antiparallel_in_out_fraction"],
                "parallel_in_in_fraction": br["parallel_in_in_fraction"],
                "mean_B_antiparallel_T": br["mean_B_antiparallel_T"],
                "mean_B_parallel_T": br["mean_B_parallel_T"],
                "bpp_inv_t1_s_inv": float(t1_rate_48),
            }

        if do_tet and do_48f:
            # Stoichiometric R_2Ti_2O(48f)_6 O(8a/8b)_1 combined crystal spectrum (1 : 6 site ratio)
            entry["spectrum_stoichiometric_1_to_6"] = ((sp_tet_tot + 6.0 * sp_48_tot) / 7.0).tolist()

        out_per_T.append(entry)

    # Analytical nearest-neighbor dipole reference scales at tetrahedral center & 48f
    from .resonance import DIPOLE_T_ANG3_PER_MUB

    b1_tet_dip = (2.0 * DIPOLE_T_ANG3_PER_MUB * mod.mu_eff_muB) / (oxy["tet_center_dy_distance_angstrom"] ** 3)
    b_tet_22_nn = (4.0 / math.sqrt(3.0)) * (b1_tet_dip + float(A_tr_tet_T_per_muB) * mod.mu_eff_muB)
    b_tet_31_nn = 2.0 * (b1_tet_dip + float(A_tr_tet_T_per_muB) * mod.mu_eff_muB)

    return {
        "preset_name": mod.preset_name,
        "isotope": "17O",
        "nuclear_spin_I": 2.5,
        "gamma_MHz_per_T": gamma_17o,
        "oxygen_site_mode": site_mode,
        "crystallographic_site_convention_note": (
            "In Fd-3m Origin Choice 1 [G. Sala, ..., K. Kitagawa, M. Takigawa et al., PRL 108, 217203 (2012)], "
            "O(1) is the 8a tetrahedral center inside Dy4 (1/f.u., nu_Q=0) and O(2) is the 48f Dy2Ti2 bridging "
            "site (6/f.u., nu_Q!=0). In International Tables Origin Choice 2 [Dy2Ti2O(1)_6 O(2)_1], the labels "
            "are reversed (O(1)=48f, O(2)=8b tetrahedral center). Both sites are simulated explicitly here."
        ),
        "supercell": (mod.lx, mod.ly, mod.lz),
        "lattice_a_angstrom": mod.lattice_a_angstrom,
        "x_48f": oxy["x_48f"],
        "tet_center_dy_distance_angstrom": oxy["tet_center_dy_distance_angstrom"],
        "bridging_48f_dy_distance_angstrom": oxy["bridging_48f_dy_distance_angstrom"],
        "bridging_48f_ti_distance_angstrom": oxy["bridging_48f_ti_distance_angstrom"],
        "field_tesla": b_ext_vec.tolist(),
        "demag_factor": demag_factor.tolist(),
        "nu_Q_48f_MHz": float(nu_Q_48f_MHz),
        "eta_48f": float(eta_48f),
        "nn_tet_2in2out_field_T": b_tet_22_nn,
        "nn_tet_3in1out_monopole_field_T": b_tet_31_nn,
        "nn_monopole_to_ice_ratio": math.sqrt(3.0) / 2.0,
        "freqs_MHz": f_grid.tolist(),
        "results_per_T": out_per_T,
    }
