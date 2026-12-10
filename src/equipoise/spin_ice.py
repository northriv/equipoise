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
import math
import os
import time
from typing import Any, Dict, List, Literal, Mapping, Sequence, Tuple

import numpy as np

from .stm import _cpp, scoped_solver_run
from .units import KB_MEV_PER_K, MUB_MEV_PER_T, R_GAS_J_PER_MOL_K


_U64_MASK = 0xFFFFFFFFFFFFFFFF
_ERFC_VEC = np.vectorize(math.erfc, otypes=[np.float64])

# Canonical rare-earth pyrochlore spin-ice presets (den Hertog & Gingras, PRL 84, 3430 [2000];
# Bramwell & Gingras, Science 294, 1495 [2001]; Melko & Gingras, JPCM 16, R1277 [2004])
SPIN_ICE_MATERIAL_PRESETS: Dict[str, Dict[str, Any]] = {
    "dy2ti2o7": {
        "name": "Dy2Ti2O7 (Dipolar Spin Ice, J = -3.72 K, D = 1.41 K, J_eff = 1.11 K)",
        "J_global_K": -3.72,
        "D_dipolar_K": 1.41,
        "mu_eff_muB": 10.0,
        "lattice_a_angstrom": 10.124,
    },
    "ho2ti2o7": {
        "name": "Ho2Ti2O7 (Dipolar Spin Ice, J = -1.56 K, D = 1.41 K, J_eff = 1.83 K)",
        "J_global_K": -1.56,
        "D_dipolar_K": 1.41,
        "mu_eff_muB": 10.0,
        "lattice_a_angstrom": 10.100,
    },
    "nn_spin_ice": {
        "name": "Nearest-Neighbor Pyrochlore Spin Ice (J_nn = 1.00 K, D = 0)",
        "J_global_K": 3.00,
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


def build_ewald_dipolar_matrix_K(
    positions: np.ndarray,
    easy_axes: np.ndarray,
    box_lengths: Sequence[float],
    D_dipolar_K: float,
    *,
    alpha: float | None = None,
    n_real_cut: int | None = None,
    n_recip_cut: int | None = None,
) -> np.ndarray:
    r"""
    Computes the exact 3D periodic Ewald-summed dipolar Ising interaction matrix `M_{ij}^{\mathrm{dip}}` [`K`]
    with conducting ("tin-foil", `N_{\mathrm{demag}} = 0`) boundary condition in cubic unit-cell units
    (`r_{\mathrm{nn}} = \sqrt{2} / 4`):

        M_{ij}^{\mathrm{dip}} = D r_{\mathrm{nn}}^3 (-\hat{\mathbf{d}}_i \cdot \nabla_i)(\hat{\mathbf{d}}_j \cdot \nabla_j) \psi_{\mathrm{Ewald}}(\mathbf{r}_i - \mathbf{r}_j)
                              = D r_{\mathrm{nn}}^3 \left[
                                  \sum_{\mathbf{n} \in \mathbb{Z}^3} \Big( (\hat{\mathbf{d}}_i \cdot \hat{\mathbf{d}}_j) B(R) - (\hat{\mathbf{d}}_i \cdot \mathbf{R})(\hat{\mathbf{d}}_j \cdot \mathbf{R}) C(R) \Big)
                                  + \frac{4\pi}{V} \sum_{\mathbf{G} \neq \mathbf{0}} \frac{(\hat{\mathbf{d}}_i \cdot \mathbf{G})(\hat{\mathbf{d}}_j \cdot \mathbf{G})}{G^2} e^{-G^2 / (4\alpha^2)} \cos(\mathbf{G} \cdot \mathbf{r}_{ij})
                                \right]
    for `i != j` (`M_{ii} == 0`). Mathematically invariant to Ewald parameter `\alpha > 0`!
    """
    d_val = float(D_dipolar_K)
    n_s = positions.shape[0]
    if abs(d_val) <= 1.0e-15:
        return np.zeros((n_s, n_s), dtype=np.float64)

    lx, ly, lz = float(box_lengths[0]), float(box_lengths[1]), float(box_lengths[2])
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

    m_tot = pref_dip * (m_ewald + recip_mat)
    m_tot = 0.5 * (m_tot + m_tot.T)
    np.fill_diagonal(m_tot, 0.0)
    return m_tot


class PyrochloreSpinIceModel:
    """
    3D Cubic FCC Pyrochlore Nearest-Neighbor & Ewald Dipolar Spin-Ice Lattice & Deterministic CMC
    Solver (`N = 16 L_x L_y L_z` spins, `N_tet = 8 L_x L_y L_z` corner-sharing tetrahedra).
    """

    def __init__(
        self,
        lx: int = 2,
        ly: int | None = None,
        lz: int | None = None,
        *,
        J_global_K: float = -3.72,
        D_dipolar_K: float = 1.41,
        J_nn_override_K: float | None = None,
        field_tesla: Sequence[float] = (0.0, 0.0, 0.0),
        mu_eff_muB: float = 10.0,
        material_preset: str | None = None,
        ewald_alpha: float | None = None,
    ) -> None:
        if material_preset is not None:
            key = str(material_preset).strip().lower().replace("-", "_")
            if key not in SPIN_ICE_MATERIAL_PRESETS:
                raise ValueError(
                    f"Unknown material_preset={material_preset!r}; supported: {sorted(SPIN_ICE_MATERIAL_PRESETS)}"
                )
            p_cfg = SPIN_ICE_MATERIAL_PRESETS[key]
            J_global_K = float(p_cfg["J_global_K"])
            D_dipolar_K = float(p_cfg["D_dipolar_K"])
            mu_eff_muB = float(p_cfg["mu_eff_muB"])
            self.preset_name = str(p_cfg["name"])
        else:
            self.preset_name = "custom_pyrochlore_spin_ice"

        self.lx = int(lx)
        self.ly = int(lx if ly is None else ly)
        self.lz = int(lx if lz is None else lz)
        if self.lx < 1 or self.ly < 1 or self.lz < 1:
            raise ValueError(f"Supercell dimensions must be >= 1, got ({self.lx}, {self.ly}, {self.lz})")

        self.J_global_K = float(J_global_K)
        self.D_dipolar_K = float(D_dipolar_K)
        self.J_nn_K = float(self.J_global_K / 3.0 if J_nn_override_K is None else J_nn_override_K)
        self.D_nn_K = (5.0 / 3.0) * self.D_dipolar_K
        self.J_eff_K = self.J_nn_K + self.D_nn_K
        self.mu_eff_muB = float(mu_eff_muB)
        self.field_tesla = np.asarray(field_tesla, dtype=np.float64).reshape(3).copy()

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

        # Build nearest-neighbor Ising matrix M_nn [K]
        m_nn = np.zeros((self.n_spins, self.n_spins), dtype=np.float64)
        for sp4 in self.tet_spins:
            for a in range(4):
                for b in range(a + 1, 4):
                    u, v = sp4[a], sp4[b]
                    m_nn[u, v] += self.J_nn_K
                    m_nn[v, u] += self.J_nn_K
        self.m_nn_K = m_nn

        # Add 3D Ewald-summed dipolar matrix M_dip [K] when D_dipolar_K != 0
        self.m_dipolar_K = build_ewald_dipolar_matrix_K(
            self.positions,
            self.easy_axes,
            self.box_lengths,
            self.D_dipolar_K,
            alpha=ewald_alpha,
        )
        self.m_total_K = self.m_nn_K + self.m_dipolar_K

        # Local Zeeman h_i [K] in -sum_i h_i sigma_i
        mub_over_kb = MUB_MEV_PER_T / KB_MEV_PER_K  # 0.671713816... K / (mu_B * T)
        self.h_zeeman_K = (self.mu_eff_muB * mub_over_kb) * (self.easy_axes @ self.field_tesla)

    def audit_ewald_alpha_invariance(
        self,
        alpha_a: float | None = None,
        alpha_b: float | None = None,
    ) -> Dict[str, Any]:
        """Verifies that the 3D Ewald dipolar coupling matrix is invariant to splitting `\alpha`."""
        l_min = min(self.box_lengths)
        a1 = float(2.1 / l_min) if alpha_a is None else float(alpha_a)
        a2 = float(3.4 / l_min) if alpha_b is None else float(alpha_b)
        m1 = build_ewald_dipolar_matrix_K(self.positions, self.easy_axes, self.box_lengths, max(1.0, abs(self.D_dipolar_K)), alpha=a1)
        m2 = build_ewald_dipolar_matrix_K(self.positions, self.easy_axes, self.box_lengths, max(1.0, abs(self.D_dipolar_K)), alpha=a2)
        max_diff = float(np.max(np.abs(m1 - m2)))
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

        # Energy E(sigma) = 0.5 * sum_{i,j} sigma_i M_{ij} sigma_j - sum_i h_i sigma_i
        ms = sigmas @ self.m_total_K  # (2^N, N)
        energies = 0.5 * np.sum(sigmas * ms, axis=1) - (sigmas @ self.h_zeeman_K)  # (2^N,)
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

        t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        e_per_spin = np.zeros_like(t_arr)
        cv_per_spin = np.zeros_like(t_arr)
        s_per_spin = np.zeros_like(t_arr)
        ice_out = np.zeros_like(t_arr)
        m1_out = np.zeros_like(t_arr)
        m2_out = np.zeros_like(t_arr)
        mag_out = np.zeros((t_arr.size, 3), dtype=np.float64)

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
            mag_out[it] = p @ mag_vecs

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
        master_seed: int,
    ) -> Dict[str, Any]:
        """Pure-Python deterministic CMC matching `cpp/spin_ice_eigen.hpp` bit-for-bit."""
        t0 = time.perf_counter()
        n_s = self.n_spins
        n_tet = self.n_tet
        n_half = n_tet // 2
        n_t = int(t_desc.size)
        total_sweeps = max(1, int(n_therm) + int(n_meas))
        eff_chunk = max(1, int(chunk_sweeps))
        n_bins = 10
        betas = 1.0 / t_desc

        # Initialize replicas identically to C++20
        sigmas: List[np.ndarray] = []
        fields: List[np.ndarray] = []
        tet_sums: List[List[int]] = []
        energies: List[float] = []

        init_seed_base = (int(master_seed) ^ 0xA5A5F0F012345678) & _U64_MASK
        for k in range(n_t):
            irng = _PySpinIceSplitMix64(init_seed_base, k, 0)
            sig = np.array([1 if irng.next_bit() == 0 else -1 for _ in range(n_s)], dtype=np.int8)
            sv = sig.astype(np.float64)
            fld = self.m_total_K @ sv - self.h_zeeman_K
            en = 0.5 * float(sv @ (self.m_total_K @ sv)) - float(self.h_zeeman_K @ sv)
            ts = [int(sig[sp4[0]]) + int(sig[sp4[1]]) + int(sig[sp4[2]]) + int(sig[sp4[3]]) for sp4 in self.tet_spins]
            sigmas.append(sig)
            fields.append(fld)
            tet_sums.append(ts)
            energies.append(en)

        bin_cnt = np.zeros((n_t, n_bins), dtype=np.float64)
        bin_e1 = np.zeros((n_t, n_bins), dtype=np.float64)
        bin_e2 = np.zeros((n_t, n_bins), dtype=np.float64)
        bin_ice = np.zeros((n_t, n_bins), dtype=np.float64)
        bin_m1 = np.zeros((n_t, n_bins), dtype=np.float64)
        bin_m2 = np.zeros((n_t, n_bins), dtype=np.float64)
        bin_mag = np.zeros((n_t, n_bins, 3), dtype=np.float64)

        total_single_flips = 0
        total_bkl_jumps = 0
        total_loop_attempts = 0
        total_loop_accepts = 0
        corr_sum = np.zeros((n_s, n_s), dtype=np.float64)
        corr_samples = 0

        swap_acc = np.zeros(max(0, n_t - 1), dtype=np.float64)
        swap_att = np.zeros(max(0, n_t - 1), dtype=np.float64)
        pos_in_path = [-1] * n_tet
        m_mat = self.m_total_K
        tet_spins = self.tet_spins
        spin_tets = self.spin_tets
        easy_axes = self.easy_axes

        def flip_spin(k_slot: int, idx: int) -> None:
            sig_k = sigmas[k_slot]
            fld_k = fields[k_slot]
            old_s = int(sig_k[idx])
            de = -2.0 * float(old_s) * float(fld_k[idx])
            sig_k[idx] = -old_s
            energies[k_slot] += de
            fld_k -= (2.0 * float(old_s)) * m_mat[:, idx]
            ds = -2 * old_s
            t0_i, t1_i = spin_tets[idx]
            tet_sums[k_slot][t0_i] += ds
            tet_sums[k_slot][t1_i] += ds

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
                        p_buf = np.where(de_all <= 0.0, 1.0, np.exp(-np.minimum(700.0, beta * np.maximum(0.0, de_all))))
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
                                wait_steps = int(math.floor(math.log(u_w) / denom)) if denom < 0.0 else 0
                                if wait_steps < 0:
                                    wait_steps = 0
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
                                    de_all <= 0.0,
                                    1.0,
                                    np.exp(-np.minimum(700.0, beta * np.maximum(0.0, de_all))),
                                )
                                sum_p = float(np.sum(p_buf))
                    else:
                        for _ in range(n_s):
                            idx = rng.next_index(n_s)
                            de = -2.0 * float(sig_k[idx]) * float(fld_k[idx])
                            if de <= 0.0 or rng.next_uniform_open() < math.exp(-min(700.0, beta * de)):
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
                                    de_loop += 4.0 * float(m_mat[sa, sb]) * s_a_v * float(sig_k[sb])
                            if de_loop <= 1.0e-13 or rng.next_uniform_open() < math.exp(-min(700.0, beta * de_loop)):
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
                        sv_f = sig_k.astype(np.float64)
                        bin_mag[k_idx, b_id] += (sv_f @ easy_axes) / float(n_s)
                        if record_low_t_corr and k_idx == n_t - 1:
                            corr_sum += np.outer(sv_f, sv_f)
                            corr_samples += 1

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
            mag_v[k] = np.sum(bin_mag[k], axis=0) / tot_n

            jk_e, jk_c, jk_m = [], [], []
            for b in range(n_bins):
                if bin_cnt[k, b] <= 0.0:
                    continue
                n_rem = tot_n - float(bin_cnt[k, b])
                if n_rem <= 0.0:
                    continue
                e1_j = (float(np.sum(bin_e1[k])) - float(bin_e1[k, b])) / n_rem
                e2_j = (float(np.sum(bin_e2[k])) - float(bin_e2[k, b])) / n_rem
                mj = (np.sum(bin_mag[k], axis=0) - bin_mag[k, b]) / n_rem
                jk_e.append(e1_j / float(n_s))
                jk_c.append(max(0.0, beta * beta * (e2_j - e1_j * e1_j) / float(n_s)))
                jk_m.append(float(np.linalg.norm(mj)))
            if len(jk_e) >= 2:
                m_jk = float(len(jk_e))
                e_err[k] = math.sqrt(((m_jk - 1.0) / m_jk) * float(np.sum((np.asarray(jk_e) - np.mean(jk_e)) ** 2)))
                cv_err[k] = math.sqrt(((m_jk - 1.0) / m_jk) * float(np.sum((np.asarray(jk_c) - np.mean(jk_c)) ** 2)))
                mag_err[k] = math.sqrt(((m_jk - 1.0) / m_jk) * float(np.sum((np.asarray(jk_m) - np.mean(jk_m)) ** 2)))

        sw_rates = np.where(swap_att > 0.0, swap_acc / np.maximum(1.0, swap_att), 0.0)
        corr_out = (corr_sum / float(corr_samples)) if (record_low_t_corr and corr_samples > 0) else None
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
            "swap_accept_rate": sw_rates,
            "spin_corr_low_T": corr_out,
            "final_low_T_sigma": sigmas[-1].astype(int).tolist(),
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
        use_cpp: bool = True,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Runs KAME-style schedule-invariant Deterministic Concurrent Monte Carlo (CMC) across
        `temperatures_K` (automatically sorted high-`T` -> low-`T` for thermodynamic entropy
        integration from `ln 2`).
        """
        if temperatures_K is None:
            # 28-replica grid spanning 60 K down to 0.15 K for accurate Ramirez entropy integration
            t_grid = np.geomspace(60.0, 0.15, 28, dtype=np.float64)
        else:
            t_raw = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
            if np.any(t_raw <= 0.0):
                raise ValueError("All temperatures_K must be strictly positive.")
            t_grid = np.sort(t_raw)[::-1].copy()

        force_py = os.environ.get("EQUIPOISE_PURE_PYTHON", "0") == "1"
        can_cpp = bool(use_cpp and (not force_py) and (_cpp is not None) and hasattr(_cpp, "run_spin_ice_cmc"))

        with scoped_solver_run(action="run_spin_ice_cmc", family="pyrochlore_spin_ice", solver="spin_ice_cmc"):
            if can_cpp:
                assert _cpp is not None
                raw = _cpp.run_spin_ice_cmc(
                    m_mat_K=self.m_total_K,
                    h_zeeman_K=self.h_zeeman_K,
                    easy_axes=self.easy_axes,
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
                    master_seed=int(seed),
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
                    master_seed=int(seed),
                )

        cv = np.asarray(raw["specific_heat_per_spin_kB"], dtype=np.float64)
        e_arr = np.asarray(raw["energy_per_spin_K"], dtype=np.float64)
        # First-moment energy-conserving logarithmic-mean entropy integration downward from Tr(H) == 0:
        #   High-T 1/T^2 tail: e(T) ~ -A/T => S(inf) - S(T_0) = -e(T_0) / (2 T_0), so S(T_0)/k_B = ln 2 + e(T_0)/(2 T_0).
        #   Interval [T_k, T_{k-1}]: Delta S_k = [e(T_{k-1}) - e(T_k)] / T_log_mean(T_{k-1}, T_k),
        # which strictly conserves int C_v dT == e(T_0) - e(T_min) across arbitrarily sharp C_v peaks!
        entropy_kB = np.zeros_like(t_grid)
        ln_t = np.log(t_grid)
        entropy_kB[0] = math.log(2.0) + float(e_arr[0]) / (2.0 * float(t_grid[0]))
        for k in range(1, t_grid.size):
            d_lnt = float(ln_t[k - 1] - ln_t[k])
            dt_val = float(t_grid[k - 1] - t_grid[k])
            t_lmean = (dt_val / d_lnt) if abs(d_lnt) > 1.0e-12 else float(t_grid[k])
            de_val = float(e_arr[k - 1] - e_arr[k])
            entropy_kB[k] = entropy_kB[k - 1] - de_val / t_lmean

        mag_vec = np.asarray(raw["magnetization_vec_per_spin"], dtype=np.float64)
        b_norm = float(np.linalg.norm(self.field_tesla))
        if b_norm > 1.0e-12:
            b_hat = self.field_tesla / b_norm
            mag_proj = mag_vec @ b_hat
        else:
            mag_proj = np.linalg.norm(mag_vec, axis=1)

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
            "D_dipolar_K": self.D_dipolar_K,
            "J_nn_K": self.J_nn_K,
            "D_nn_K": self.D_nn_K,
            "J_eff_K": self.J_eff_K,
            "field_tesla": self.field_tesla.tolist(),
            "temperatures_K": t_grid.tolist(),
            "energy_per_spin_K": np.asarray(raw["energy_per_spin_K"], dtype=np.float64).tolist(),
            "energy_err_K": np.asarray(raw["energy_err_K"], dtype=np.float64).tolist(),
            "specific_heat_per_spin_kB": cv.tolist(),
            "specific_heat_J_per_mol_K": (cv * R_GAS_J_PER_MOL_K).tolist(),
            "specific_heat_err_kB": np.asarray(raw["specific_heat_err_kB"], dtype=np.float64).tolist(),
            "entropy_per_spin_kB": entropy_kB.tolist(),
            "entropy_J_per_mol_K": (entropy_kB * R_GAS_J_PER_MOL_K).tolist(),
            "pauling_entropy_kB": 0.5 * math.log(1.5),
            "low_T_residual_entropy_kB": float(entropy_kB[-1]),
            "ice_rule_fraction": np.asarray(raw["ice_rule_fraction"], dtype=np.float64).tolist(),
            "single_monopole_density": np.asarray(raw["single_monopole_density"], dtype=np.float64).tolist(),
            "double_monopole_density": np.asarray(raw["double_monopole_density"], dtype=np.float64).tolist(),
            "magnetization_vec_per_spin": mag_vec.tolist(),
            "magnetization_parallel_per_spin": mag_proj.tolist(),
            "magnetization_parallel_muB_per_spin": (self.mu_eff_muB * mag_proj).tolist(),
            "mag_parallel_err": np.asarray(raw["mag_parallel_err"], dtype=np.float64).tolist(),
            "swap_accept_rate": np.asarray(raw["swap_accept_rate"], dtype=np.float64).tolist(),
            "spin_corr_low_T": (
                None
                if raw["spin_corr_low_T"] is None
                else np.asarray(raw["spin_corr_low_T"], dtype=np.float64)
            ),
            "final_low_T_sigma": list(raw["final_low_T_sigma"]),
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
        spin_corr: np.ndarray,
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
        at `(0, 0, 2)`, `(1, 1, 1)`, and `(2, 2, 0)`:

          - When `polarized_sf=True` (Fennell et al. Science 326, 415 [2009] spin-flip channel
            with neutron polarization `\mathbf{P}_n \parallel [1, -1, 0]` perpendicular to `[h, h, l]`):
            projects onto the in-plane magnetic component perpendicular to both `\mathbf{Q}` and `[1, -1, 0]`,
            eliminating the smooth `[1, -1, 0]` non-spin-flip background so the nodal pinch-point
            singularities stand out with maximum contrast!
          - When `polarized_sf=False`: evaluates full unpolarized magnetic dipole intensity
            `sum_{i,j} e^{-i Q.(r_i - r_j)} [d_i^perp(Q) . d_j^perp(Q)] <sigma_i sigma_j>`.
        """
        corr = np.asarray(spin_corr, dtype=np.float64).reshape(self.n_spins, self.n_spins)
        h_vals = np.linspace(float(h_range[0]), float(h_range[1]), int(n_grid), dtype=np.float64)
        l_vals = np.linspace(float(l_range[0]), float(l_range[1]), int(n_grid), dtype=np.float64)

        e_z_perp = np.array([1.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
        intensity = np.zeros((h_vals.size, l_vals.size), dtype=np.float64)

        for ih, hv in enumerate(h_vals):
            for il, lv in enumerate(l_vals):
                q_vec = (2.0 * math.pi) * np.array([hv, hv, lv], dtype=np.float64)
                qn = float(np.linalg.norm(q_vec))
                phases = np.exp(-1.0j * (self.positions @ q_vec))  # (N,)
                if polarized_sf:
                    if qn > 1.0e-12:
                        q_hat = q_vec / qn
                        # Unit vector in [h, h, l] plane perpendicular to Q: e_sf = e_z_perp x q_hat
                        e_sf = np.cross(e_z_perp, q_hat)
                    else:
                        e_sf = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    proj = (self.easy_axes @ e_sf) * phases  # (N,)
                    val = float(np.real(np.conj(proj) @ (corr @ proj))) / float(self.n_spins)
                else:
                    if qn > 1.0e-12:
                        q_hat = q_vec / qn
                        d_perp = self.easy_axes - np.outer(self.easy_axes @ q_hat, q_hat)  # (N, 3)
                    else:
                        d_perp = self.easy_axes
                    amp_3 = d_perp * phases[:, None]  # (N, 3)
                    val = 0.0
                    for ax in range(3):
                        v_ax = amp_3[:, ax]
                        val += float(np.real(np.conj(v_ax) @ (corr @ v_ax)))
                    val /= float(self.n_spins)
                intensity[ih, il] = max(0.0, val)

        return {
            "h_rlu": h_vals.tolist(),
            "l_rlu": l_vals.tolist(),
            "polarized_sf": bool(polarized_sf),
            "intensity": intensity.tolist(),
        }


def scan_kagome_ice_111_field(
    fields_tesla: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00),
    *,
    lx: int = 2,
    material_preset: str = "dy2ti2o7",
    temperature_K: float = 0.30,
    n_therm: int = 250,
    n_meas: int = 750,
    loop_moves_per_sweep: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Scans magnetic field `B || [111]` across the 2D **Kagome-Ice `3.33 mu_B/ion` (`(1/3) mu_eff`)
    plateau** and the Sakakibara liquid-gas-type monopole metamagnetic jump to `5.00 mu_B/ion`
    (`(1/2) mu_eff`, `3-in-1-out / 1-in-3-out`) saturation.
    """
    b_hat = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)
    t_target = float(temperature_K)
    # Short 8-temperature PT ladder down to t_target so every field point thermalizes cleanly
    t_ladder = np.geomspace(max(20.0, 12.0 * t_target), t_target, 8, dtype=np.float64)

    points: List[Dict[str, Any]] = []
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
        points.append(
            {
                "B_111_T": float(b_mag),
                "M_111_over_mu_eff": m_par,
                "M_111_muB_per_ion": float(mod.mu_eff_muB * m_par),
                "M_err_over_mu_eff": float(res["mag_parallel_err"][-1]),
                "ice_rule_fraction": float(res["ice_rule_fraction"][-1]),
                "single_monopole_density": float(res["single_monopole_density"][-1]),
                "residual_entropy_kB": float(res["low_T_residual_entropy_kB"]),
            }
        )

    return {
        "material_preset": material_preset,
        "supercell": (lx, lx, lx),
        "temperature_K": t_target,
        "kagome_ice_plateau_theory_over_mu_eff": 1.0 / 3.0,
        "saturation_111_theory_over_mu_eff": 0.5,
        "points": points,
    }


def render_lswt_spin_ice_html(output_path: str | os.PathLike[str] | None = None) -> str:
    """
    Loads (and optionally writes to `output_path`) the zero-CDN standalone interactive HTML/Canvas
    explorer `docs/lswt_spin_ice_explorer.html` covering General Non-Collinear Linear Spin-Wave
    Theory (`equipoise.lswt`) and 3D Pyrochlore Dipolar Spin Ice Deterministic CMC (`equipoise.spin_ice`).
    """
    from pathlib import Path

    repo_html = Path(__file__).resolve().parents[2] / "docs" / "lswt_spin_ice_explorer.html"
    if not repo_html.is_file():
        raise FileNotFoundError(f"Interactive HTML explorer not found at {repo_html}")
    html_text = repo_html.read_text(encoding="utf-8")
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(html_text, encoding="utf-8")
    return html_text
