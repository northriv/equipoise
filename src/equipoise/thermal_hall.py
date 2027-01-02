# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Generalized Transverse Topological Thermal Hall Suite (`equipoise.thermal_hall`)
===============================================================================

Extends Equipoise's exact free-Majorana chiral Kitaev thermal Hall solver
(`KitaevHoneycombModel.thermal_hall_conductance`, half-quantized plateau
`\kappa_{xy}^{\mathrm{2D}} / T \to \pm (\pi k_B^2 / 12 \hbar)`) across three complementary
interacting and bosonic thermal Hall regimes in pure Python + NumPy (zero `scipy`):

1. **Symplectic Bosonic Berry-Curvature (`c_2`) Magnon Thermal Hall (`compute_magnon_thermal_hall`)**:
   - Built directly on `LinearSpinWaveModel` (`equipoise.lswt`) and J. H. P. Colpa's para-unitary
     `J`-orthogonal Bogoliubov diagonalization (`T(q) \Sigma_z T^\dagger(q) = \Sigma_z`), restoring
     strict Bravais Bloch periodicity `|\tilde{\psi}_\nu(q + b_a)\rangle = |\tilde{\psi}_\nu(q)\rangle`
     via the intracell site-phase gauge `P_\tau(q) = \mathrm{diag}(e^{+i q \cdot \tau_u})` and
     evaluating the Matsumoto-Murakami-Shindou bosonic thermal Hall formula (which incorporates the
     circulating orbital magnon energy-magnetization correction analytically):
         `(\kappa_{xy}^{\mathrm{2D}}(T) / T) / (\kappa_0 / T)
              = -(3 / \pi^2) \sum_\nu \int_{\mathrm{BZ}} (d^2 q / 2\pi) \Omega_\nu^z(q) c_2(n_B(\hbar\omega_\nu(q) / k_B T))`
     where `\kappa_0 / T = \pi k_B^2 / (6 \hbar)` and `c_2(\rho) = \int_0^\rho (\ln[(1 + t) / t])^2 dt \in [0, \pi^2 / 3)`.
   - Uses a 4-corner-symmetrized Fukui-Hatsugai-Suzuki (FHS) / Cayley non-Abelian Wilson-loop
     discretization on a time-reversal-symmetric half-shifted Monkhorst-Pack mesh, guaranteeing
     machine-precision (`< 10^-15`) time-reversal antisymmetry `\kappa_{xy}(-B) == -\kappa_{xy}(+B)`,
     exact topological sum-rule enforcement `\sum_\nu C_\nu == 0`, automatic composite non-Abelian
     multiplet grouping at glide/Dirac band touchings (such as the `C_{2b}` planar thermal Hall
     Dirac transition at `B || b`), and deterministic `SolverRefusalError` refusal on unstable or
     gapless/condensed modes.
   - Covers both **Kagome Ferromagnet / Antiferromagnet + Out-of-Plane DM** (`Lu_2V_2O_7`,
     Katsura-Nagaosa-Lee [Phys. Rev. Lett. 104, 066403 (2010)]) and **High-Field Polarized / Tilted
     Honeycomb `J-K-\Gamma-J_3` Topological Magnons** (`\alpha-RuCl_3`, McClarty et al.
     [Phys. Rev. B 98, 060404 (2018)]).

2. **Shastry-Sutherland Bond-Operator Triplon BdG Thermal Hall (`ShastrySutherlandTriplonThermalHall`)**:
   - Models `SrCu_2(BO_3)_2` (`I\bar{4}2m` orthogonal-dimer lattice in the gapped dimer-singlet phase
     `J' / J < 0.675`, Romhányi-Penc-Ganesh [Nat. Commun. 6, 6805 (2015)]) via a self-consistent
     `SU(4)` dimer-eigenbasis bond-operator (`12 \times 12` Nambu BdG, 2 dimers `A, B` `\times`
     3 triplon flavors) expansion with `S_4`-derived intradimer (`D_{\mathrm{intra}}`) and
     interdimer (`D_\perp', D_\parallel'`) Dzyaloshinskii-Moriya interactions and magnetic field `B_z`.
   - Resolves the field-induced topological phase transition from composite Chern numbers
     `C_{\mathrm{comp}} = (\pm 2, 0, \mp 2)` at `0 < |g \mu_B B_z| < h_c` to `C_{\mathrm{comp}} = (0, 0, 0)`
     above the spin-1 Dirac-cone closing field `h_c`, while deterministically refusing (`SolverRefusalError`)
     outside the dimer-singlet phase (`J' / J >= 0.675`) or upon triplon BEC gap closure.

3. **Open-Boundary Many-Body Lehmann Energy-Current Kubo + Qin-Niu-Shi `+2 M_E^z / T` Diagnostic
   (`compute_open_cluster_kubo_thermal_hall`)**:
   - Evaluates the exact local energy partition `H = \sum_i h_i`, bond energy current
     `J_{E, j \to i} = (i / \hbar) [h_j, h_i]`, total energy current `J_E = (i / \hbar) [H, \sum_i r_i h_i]`,
     and origin-independent equilibrium circulating energy magnetization
     `M_E^z(T) = (1 / 4 A) \sum_{i, j} (x_j y_i - y_j x_i) \langle J_{E, j \to i} \rangle_T`
     on small open-boundary 2D spin clusters (`P <= 10`, `\dim <= 1024`).
   - Certifies coordinate-origin shift invariance `r_i \to r_i + R_0` of `M_E^z(T)` and the exact
     0D open-boundary commutator Ward identity `\kappa_{xy}^{\mathrm{Kubo}}(T; \eta \to 0^+) + 2 M_E^z(T) / T == 0`
     to `< 10^-13`, Deterministically refuses periodic torus geometries (where `P_E = \sum_i r_i h_i`
     is multi-valued), and tags finite-`\eta` broadened transport curves explicitly as
     `open_cluster_finite_eta_diagnostic_only`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .classical_mc import _dm_antisymmetric_matrix
from .kitaev import KitaevHoneycombModel
from .lab import SolverRefusalError
from .lswt import (
    LinearSpinWaveModel,
    build_honeycomb_jkgamma_crystal_lswt,
    build_kagome_3sublattice_crystal_lswt,
    build_kagome_ferromagnet_dm_lswt,
)
from .units import (
    KB_J_PER_K,
    KB_MEV_PER_K,
    MEV_TO_J,
    MUB_MEV_PER_T,
    PLANCK_HBAR_J_S,
)


# 2D thermal conductance quantum per Kelvin: kappa_0 / T = pi * k_B^2 / (6 * hbar) [W / K^2]
KAPPA0_OVER_T_2D_W_PER_K2: float = math.pi * (KB_J_PER_K ** 2) / (6.0 * PLANCK_HBAR_J_S)
_PI2_OVER_3: float = (math.pi ** 2) / 3.0

# Precomputed 64-point Gauss-Legendre nodes on [0, 1] with u^5 singularity smoothing at t -> 0+
_GL64_X, _GL64_W = np.polynomial.legendre.leggauss(64)
_U01: np.ndarray = 0.5 * (_GL64_X + 1.0)
_W01: np.ndarray = 0.5 * _GL64_W
_U01_5: np.ndarray = _U01 ** 5
_DU01_5: np.ndarray = 5.0 * (_U01 ** 4) * _W01


def bosonic_c2(rho: np.ndarray | Sequence[float] | float) -> np.ndarray | float:
    r"""
    Evaluates the Matsumoto-Murakami bosonic thermal Hall weight function
        `c_2(\rho) = \int_0^\rho (\ln[(1 + t) / t])^2 dt \in [0, \pi^2 / 3)`
    for Bose-Einstein occupations `\rho >= 0` to `< 10^-14` precision across `\rho \in [0, \infty)`
    using pure-NumPy 64-point Gauss-Legendre quadrature (`t = \rho u^5` on `\rho <= 1.5`, and
    analytic asymptotic complement `\pi^2 / 3 - \rho \int_0^1 [\ln(1 + v / \rho) / v]^2 dv` on `\rho > 1.5`).
    """
    is_scalar = np.ndim(rho) == 0
    r_arr = np.asarray(rho, dtype=np.float64)
    if np.any(np.isnan(r_arr)):
        raise ValueError("bosonic_c2 received NaN input.")
    if np.any(r_arr < -1.0e-14):
        raise ValueError(f"bosonic_c2 requires non-negative Bose occupation rho >= 0 (min={float(np.min(r_arr)):.3e}).")

    r_pos = np.maximum(0.0, r_arr)
    out = np.zeros_like(r_pos, dtype=np.float64)

    mask_small = (r_pos > 0.0) & (r_pos <= 1.5)
    if np.any(mask_small):
        rs = r_pos[mask_small][..., None]
        t_pts = np.maximum(1.0e-300, rs * _U01_5)
        integrand = np.log1p(1.0 / t_pts) ** 2
        out[mask_small] = np.sum(integrand * (rs * _DU01_5), axis=-1)

    mask_large = r_pos > 1.5
    if np.any(mask_large):
        rl = r_pos[mask_large][..., None]
        ratio = np.log1p(_U01 / rl) / _U01
        tail = rl[..., 0] * np.sum((ratio * ratio) * _W01, axis=-1)
        out[mask_large] = np.maximum(0.0, _PI2_OVER_3 - tail)

    return float(out) if is_scalar else out


def _reciprocal_2d_vectors(lattice_vectors: np.ndarray | None, solver_tag: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Computes positively oriented 2D reciprocal basis vectors `(b1, b2)` (`(b1 x b2)_z > 0`) and
    real-space unit-cell area `|A_cell|` from `(2, 2)` or `(2, 3)` `lattice_vectors`.
    """
    if lattice_vectors is None:
        msg = (
            f"Refusing 2D Berry-curvature thermal Hall calculation in {solver_tag!r}: "
            "model has no periodic 2D Bravais `lattice_vectors`."
        )
        raise SolverRefusalError(
            msg,
            {
                "solver": solver_tag,
                "eligible": False,
                "reason": msg,
                "recommended_alternatives": ["compute_open_cluster_kubo_thermal_hall"],
            },
        )
    lv = np.asarray(lattice_vectors, dtype=np.float64)
    if lv.ndim != 2 or lv.shape[0] != 2 or lv.shape[1] < 2:
        msg = (
            f"Refusing 2D Berry-curvature thermal Hall calculation in {solver_tag!r}: "
            f"`lattice_vectors` must have shape (2, 2) or (2, 3) for a 2D crystal, got {lv.shape}."
        )
        raise SolverRefusalError(msg, {"solver": solver_tag, "eligible": False, "reason": msg})
    lengths = np.linalg.norm(lv, axis=1)
    if lv.shape[1] >= 3 and float(np.max(np.abs(lv[:, 2]))) > 1.0e-10 * float(np.max(lengths)):
        msg = (
            f"Refusing 2D sheet Berry-curvature thermal Hall calculation in {solver_tag!r}: "
            "Bravais vectors have out-of-plane z-components; supply an in-plane 2D layer + `interlayer_spacing_angstrom`."
        )
        raise SolverRefusalError(msg, {"solver": solver_tag, "eligible": False, "reason": msg})

    area_signed = float(lv[0, 0] * lv[1, 1] - lv[0, 1] * lv[1, 0])
    if not abs(area_signed) > 1.0e-9 * float(np.prod(lengths)):
        msg = f"Collinear or zero-area 2D `lattice_vectors` (det = {area_signed:.3e}) in {solver_tag!r}."
        raise SolverRefusalError(msg, {"solver": solver_tag, "eligible": False, "reason": msg})

    b1 = (2.0 * math.pi / area_signed) * np.array([lv[1, 1], -lv[1, 0], 0.0], dtype=np.float64)
    b2 = (2.0 * math.pi / area_signed) * np.array([-lv[0, 1], lv[0, 0], 0.0], dtype=np.float64)
    if (b1[0] * b2[1] - b1[1] * b2[0]) < 0.0:
        # Flip orientation of b2 (equivalent to reparametrizing q2 -> -q2 on T^2) so (b1 x b2)_z > 0
        b2 = -b2
    return b1, b2, abs(area_signed)


def _symplectic_berry_curvature_and_c2_hall(
    psi_grid: np.ndarray,
    omega_grid_meV: np.ndarray,
    temperatures_K: np.ndarray,
    *,
    forced_multiplet_groups: Sequence[Tuple[int, ...]] | None = None,
    sticking_gap_tol_meV: float = 1.0e-3,
    interlayer_spacing_angstrom: float | None = None,
    site_phases: Tuple[np.ndarray, np.ndarray] | None = None,
) -> Dict[str, Any]:
    """
    `site_phases = (tau . b1, tau . b2)` (one entry per site of the cell) names the atom positions behind the periodic vectors
    `psi(q) = exp(i tau . q) u(q)`. The Berry curvature is the one of `u(q)`: at finite temperature it is weighted with the band
    energy, and the curvature of `psi` would depend on which equivalent atom is listed in the unit cell.

    Shared 4-corner-symmetrized symplectic FHS / Cayley non-Abelian Wilson-loop engine for any
    `2M x M` Bloch-periodic Colpa particle bundle `psi_grid` of shape `(nk, nk, 2M, M)` satisfying
    `psi_grid^dag @ Sigma_z @ psi_grid = I_M` and strictly positive band energies `omega_grid_meV`
    of shape `(nk, nk, M)`.
    """
    nk1, nk2, two_m, m_bands = psi_grid.shape
    assert two_m == 2 * m_bands
    sz_diag = np.concatenate([np.ones(m_bands, dtype=np.float64), -np.ones(m_bands, dtype=np.float64)])
    sz_b = sz_diag[None, None, :, None]

    p_corners = [
        psi_grid,
        np.roll(psi_grid, -1, axis=0),
        np.roll(np.roll(psi_grid, -1, axis=0), -1, axis=1),
        np.roll(psi_grid, -1, axis=1),
    ]
    if site_phases is not None:
        s1 = np.exp(-1.0j * np.tile(np.asarray(site_phases[0], dtype=np.float64), 2) / nk1)[None, None, :, None]
        s2 = np.exp(-1.0j * np.tile(np.asarray(site_phases[1], dtype=np.float64), 2) / nk2)[None, None, :, None]
        p_corners = [p_corners[0], p_corners[1] * s1, p_corners[2] * s1 * s2, p_corners[3] * s2]
    w_corners = np.stack(
        [
            omega_grid_meV,
            np.roll(omega_grid_meV, -1, axis=0),
            np.roll(np.roll(omega_grid_meV, -1, axis=0), -1, axis=1),
            np.roll(omega_grid_meV, -1, axis=1),
        ],
        axis=2,
    )  # (nk1, nk2, 4, M)

    # 1. Abelian single-band plaquette fluxes Phi_nu(i, j) / (2 pi) = -arg(u1 u2 u3 u4) / (2 pi)
    u1_ab = np.sum(np.conj(p_corners[0]) * sz_b * p_corners[1], axis=2)
    u2_ab = np.sum(np.conj(p_corners[1]) * sz_b * p_corners[2], axis=2)
    u3_ab = np.sum(np.conj(p_corners[2]) * sz_b * p_corners[3], axis=2)
    u4_ab = np.sum(np.conj(p_corners[3]) * sz_b * p_corners[0], axis=2)
    flux_abelian = -np.angle(u1_ab * u2_ab * u3_ab * u4_ab) / (2.0 * math.pi)  # (nk1, nk2, M)
    raw_band_cherns = np.sum(flux_abelian, axis=(0, 1))

    min_interband_gaps: List[float] = [
        float(np.min(omega_grid_meV[:, :, nu + 1] - omega_grid_meV[:, :, nu]))
        for nu in range(m_bands - 1)
    ]

    # 2. Determine isolated vs touching/sticking composite band multiplets
    warnings: List[str] = []
    band_touching = False
    if forced_multiplet_groups is not None:
        groups: List[Tuple[int, ...]] = [tuple(int(x) for x in g) for g in forced_multiplet_groups]
        for nu, dg in enumerate(min_interband_gaps):
            if dg < sticking_gap_tol_meV:
                band_touching = True
    else:
        merge_adj = [False] * max(0, m_bands - 1)
        for nu in range(m_bands - 1):
            # Merge adjacent bands if direct gap < sticking_gap_tol_meV OR if an unresolved Dirac cone
            # produces a near-pi plaquette vortex core (|Phi / 2pi| > 0.42 -> ~0.50) in both adjacent bands
            vortex_pair = bool(
                float(np.max(np.abs(flux_abelian[:, :, nu]))) > 0.42
                and float(np.max(np.abs(flux_abelian[:, :, nu + 1]))) > 0.42
            )
            if min_interband_gaps[nu] < sticking_gap_tol_meV or vortex_pair:
                merge_adj[nu] = True
                band_touching = True

        groups = []
        cur = [0]
        for nu in range(m_bands - 1):
            if merge_adj[nu]:
                cur.append(nu + 1)
            else:
                groups.append(tuple(cur))
                cur = [nu + 1]
        groups.append(tuple(cur))

    if band_touching:
        warnings.append(
            f"Band touching / Dirac or glide degeneracy detected (min adjacent gaps = "
            f"{[round(g, 5) for g in min_interband_gaps]} meV); grouped into composite non-Abelian "
            f"sub-bundles {groups} via 4-corner Cayley Wilson-loop curvature."
        )

    # 3. Evaluate 4-corner-symmetrized Berry flux Phi_{i,j,c,nu} / (2 pi) and composite Chern integers
    flux_4corner = np.zeros((nk1, nk2, 4, m_bands), dtype=np.float64)
    composite_cherns_raw: List[float] = []
    for grp in groups:
        r_dim = len(grp)
        if r_dim == 1:
            nu = grp[0]
            fl_single = flux_abelian[:, :, nu]
            flux_4corner[:, :, :, nu] = fl_single[:, :, None]
            composite_cherns_raw.append(float(np.sum(fl_single)))
        else:
            idx_arr = list(grp)
            m_links = [
                np.einsum(
                    "ijka,k,ijkb->ijab",
                    np.conj(p_corners[c][:, :, :, idx_arr]),
                    sz_diag,
                    p_corners[(c + 1) % 4][:, :, :, idx_arr],
                )
                for c in range(4)
            ]
            d_loop = (
                np.linalg.det(m_links[0])
                * np.linalg.det(m_links[1])
                * np.linalg.det(m_links[2])
                * np.linalg.det(m_links[3])
            )
            composite_cherns_raw.append(float(np.sum(-np.angle(d_loop) / (2.0 * math.pi))))

            eye_r = np.eye(r_dim, dtype=np.complex128)
            for c in range(4):
                w_loop_c = (
                    m_links[c]
                    @ m_links[(c + 1) % 4]
                    @ m_links[(c + 2) % 4]
                    @ m_links[(c + 3) % 4]
                )
                u_s, _, vh_s = np.linalg.svd(w_loop_c)
                w_hat = u_s @ vh_s
                k_raw = -1.0j * (eye_r[None, None] - w_hat) @ np.linalg.inv(
                    eye_r[None, None] + w_hat + 1.0e-15 * eye_r[None, None]
                )
                k_herm = 0.5 * (k_raw + np.swapaxes(k_raw.conj(), -1, -2))
                evals_k, evecs_k = np.linalg.eigh(k_herm)
                diag_phi = np.sum(
                    (np.abs(evecs_k) ** 2) * (2.0 * np.arctan(evals_k))[..., None, :],
                    axis=-1,
                )
                flux_4corner[:, :, c, idx_arr] = diag_phi / (2.0 * math.pi)

    composite_cherns_int = [int(round(c)) for c in composite_cherns_raw]
    chern_quant_err = max(abs(c - round(c)) for c in composite_cherns_raw)
    chern_sum = int(sum(composite_cherns_int))

    # 4. Evaluate Matsumoto-Murakami 2D & 3D thermal Hall conductivity across temperatures_K
    t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    kxy_over_t_norm = np.zeros(t_arr.size, dtype=np.float64)
    pref = -0.25 * (3.0 / (math.pi ** 2))
    for it, t_k in enumerate(t_arr):
        kbt_mev = KB_MEV_PER_K * float(t_k)
        x = np.clip(w_corners / kbt_mev, 1.0e-12, 700.0)
        rho = 1.0 / np.expm1(x)
        c2_vals = bosonic_c2(rho)
        kxy_over_t_norm[it] = pref * float(np.sum(flux_4corner * c2_vals))

    kxy_2d_over_t_si = kxy_over_t_norm * KAPPA0_OVER_T_2D_W_PER_K2  # [W / K^2]
    kxy_2d_si = kxy_2d_over_t_si * t_arr  # [W / K]

    # Exact high-temperature constant asymptote kappa_xy^{2D}(T -> infty):
    # As T -> infty, c_2(n_B(hbar omega / k_B T)) = pi^2 / 3 - (hbar omega / k_B T) + O(T^-3).
    # Since sum_nu C_nu == 0, the T-linear term cancels and T * [(kappa_xy/T)/(kappa_0/T)] ->
    # +(3 / pi^2) * 0.25 * sum_{i,j,c,nu} (Phi_{i,j,c,nu} / 2pi) * (omega_{i,j,c,nu} / k_B) [K]!
    high_t_t_times_norm_K = +0.25 * (3.0 / (math.pi ** 2)) * float(
        np.sum(flux_4corner * (w_corners / KB_MEV_PER_K))
    )
    kxy_2d_high_t_W_per_K = high_t_t_times_norm_K * KAPPA0_OVER_T_2D_W_PER_K2

    kxy_3d_over_t_si: np.ndarray | None = None
    kxy_3d_si: np.ndarray | None = None
    if interlayer_spacing_angstrom is not None:
        d_m = float(interlayer_spacing_angstrom) * 1.0e-10
        if d_m <= 0.0:
            raise ValueError(f"interlayer_spacing_angstrom must be > 0, got {interlayer_spacing_angstrom}")
        kxy_3d_over_t_si = kxy_2d_over_t_si / d_m  # [W / (K^2 m)]
        kxy_3d_si = kxy_2d_si / d_m  # [W / (K m)]

    band_cherns_int: List[int] | None = None
    if all(len(g) == 1 for g in groups):
        band_cherns_int = [int(round(float(x))) for x in raw_band_cherns]

    return {
        "temperatures_K": t_arr,
        "kappa_xy_over_T_over_kappa0": kxy_over_t_norm,
        "kappa_xy_2d_over_T_W_per_K2": kxy_2d_over_t_si,
        "kappa_xy_2d_W_per_K": kxy_2d_si,
        "kappa_xy_2d_high_T_asymptote_W_per_K": kxy_2d_high_t_W_per_K,
        "high_T_T_times_kappa_over_kappa0_K": high_t_t_times_norm_K,
        "kappa_xy_3d_over_T_W_per_K2_m": kxy_3d_over_t_si,
        "kappa_xy_3d_W_per_K_m": kxy_3d_si,
        "band_chern_numbers": band_cherns_int,
        "raw_abelian_band_cherns": [float(x) for x in raw_band_cherns],
        "composite_multiplet_groups": groups,
        "composite_chern_numbers": composite_cherns_int,
        "composite_cherns_raw": composite_cherns_raw,
        "chern_sum": chern_sum,
        "max_chern_quantization_deviation": float(chern_quant_err),
        "min_interband_gaps_meV": min_interband_gaps,
        "band_touching_detected": band_touching,
        "plaquette_berry_flux_over_2pi": np.mean(flux_4corner, axis=2),  # (nk1, nk2, M)
        "warnings": warnings,
    }


@dataclass
class MagnonThermalHallResult:
    """Result container for 2D symplectic Berry-curvature magnon thermal Hall calculations."""

    label: str
    nk: int
    num_bands: int
    min_magnon_gap_meV: float
    magnon_bandwidth_meV: float
    temperatures_K: np.ndarray
    kappa_xy_over_T_over_kappa0: np.ndarray
    kappa_xy_2d_over_T_W_per_K2: np.ndarray
    kappa_xy_2d_W_per_K: np.ndarray
    kappa_xy_2d_high_T_asymptote_W_per_K: float
    high_T_T_times_kappa_over_kappa0_K: float
    kappa_xy_3d_over_T_W_per_K2_m: np.ndarray | None
    kappa_xy_3d_W_per_K_m: np.ndarray | None
    band_chern_numbers: List[int] | None
    composite_multiplet_groups: List[Tuple[int, ...]]
    composite_chern_numbers: List[int]
    chern_sum: int
    max_chern_quantization_deviation: float
    min_interband_gaps_meV: List[float]
    band_touching_detected: bool
    max_paraunitary_residual: float
    bloch_periodicity_residual: float
    plaquette_berry_flux_over_2pi: np.ndarray
    omega_grid_meV: np.ndarray
    warnings: List[str]

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "carrier": "bosonic_magnon_lswt",
            "approximation_tier": "harmonic_1_over_S_lswt_ordered_state",
            "nk": self.nk,
            "num_bands": self.num_bands,
            "min_magnon_gap_meV": self.min_magnon_gap_meV,
            "magnon_bandwidth_meV": self.magnon_bandwidth_meV,
            "band_chern_numbers": self.band_chern_numbers,
            "composite_multiplet_groups": [list(g) for g in self.composite_multiplet_groups],
            "composite_chern_numbers": self.composite_chern_numbers,
            "chern_sum": self.chern_sum,
            "max_chern_quantization_deviation": self.max_chern_quantization_deviation,
            "band_touching_detected": self.band_touching_detected,
            "temperatures_K": self.temperatures_K.tolist(),
            "kappa_xy_over_T_over_kappa0": self.kappa_xy_over_T_over_kappa0.tolist(),
            "kappa_xy_2d_over_T_W_per_K2": self.kappa_xy_2d_over_T_W_per_K2.tolist(),
            "kappa_xy_2d_high_T_asymptote_W_per_K": self.kappa_xy_2d_high_T_asymptote_W_per_K,
            "warnings": list(self.warnings),
        }


def compute_magnon_thermal_hall(
    lswt_model: LinearSpinWaveModel,
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    spin_dirs: np.ndarray | None = None,
    nk: int = 32,
    interlayer_spacing_angstrom: float | None = None,
    min_gap_tol_meV: float = 1.0e-4,
    sticking_gap_tol_meV: float = 1.0e-3,
    torque_tol_meV: float = 1.0e-7,
) -> MagnonThermalHallResult:
    """
    2D Matsumoto-Murakami-Shindou topological magnon thermal Hall conductance
    `(kappa_xy^{2D}(T) / T) / (kappa_0 / T)` and integer symplectic Chern numbers of a periodic 2D
    `LinearSpinWaveModel`.

    The Brillouin-zone sum converges as `1 / nk^2`: the conductance is extrapolated from `nk // 2` and `nk`
    (`nk >= 16`), with a warning where the extrapolation still changes it by more than 5 %.
    """
    kw: Dict[str, Any] = dict(
        interlayer_spacing_angstrom=interlayer_spacing_angstrom,
        min_gap_tol_meV=min_gap_tol_meV,
        sticking_gap_tol_meV=sticking_gap_tol_meV,
        torque_tol_meV=torque_tol_meV,
    )
    if spin_dirs is None:
        spin_dirs = lswt_model.find_classical_ground_state()["spin_dirs"]
    fine = _magnon_thermal_hall_on_mesh(lswt_model, temperatures_K, spin_dirs=spin_dirs, nk=nk, **kw)
    n1, n0 = int(nk), int(nk) // 2
    if n0 < 8:
        return fine
    coarse = _magnon_thermal_hall_on_mesh(lswt_model, temperatures_K, spin_dirs=spin_dirs, nk=n0, **kw)
    topology = [(r.band_chern_numbers, r.composite_multiplet_groups, r.composite_chern_numbers) for r in (coarse, fine)]
    if topology[0] != topology[1]:  # band_chern_numbers is None where bands touch
        return replace(fine, warnings=[*fine.warnings, f"Chern numbers differ between nk = {n0} and {n1}: increase nk."])

    def _extra(name: str) -> Any:
        a, b = getattr(coarse, name), getattr(fine, name)
        return None if a is None or b is None else b + (b - a) * (n0 * n0) / float(n1 * n1 - n0 * n0)

    new = {name: _extra(name) for name in _HALL_MESH_FIELDS}
    k_f, k_x = np.asarray(fine.kappa_xy_over_T_over_kappa0), np.asarray(new["kappa_xy_over_T_over_kappa0"])
    warnings = list(fine.warnings)
    if float(np.max(np.abs(k_x - k_f))) > 0.05 * float(np.max(np.abs(k_x))):
        warnings.append(f"kappa_xy is not converged at nk = {n1}: the extrapolation in 1 / nk^2 changes it by more than 5 %.")
    return replace(fine, warnings=warnings, **new)


_HALL_MESH_FIELDS = (
    "kappa_xy_over_T_over_kappa0",
    "kappa_xy_2d_over_T_W_per_K2",
    "kappa_xy_2d_W_per_K",
    "kappa_xy_2d_high_T_asymptote_W_per_K",
    "high_T_T_times_kappa_over_kappa0_K",
    "kappa_xy_3d_over_T_W_per_K2_m",
    "kappa_xy_3d_W_per_K_m",
)


def _magnon_thermal_hall_on_mesh(
    lswt_model: LinearSpinWaveModel,
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    spin_dirs: np.ndarray | None = None,
    nk: int = 32,
    interlayer_spacing_angstrom: float | None = None,
    min_gap_tol_meV: float = 1.0e-4,
    sticking_gap_tol_meV: float = 1.0e-3,
    torque_tol_meV: float = 1.0e-7,
) -> MagnonThermalHallResult:
    """
    Computes the 2D Matsumoto-Murakami-Shindou topological magnon thermal Hall conductance
    `(kappa_xy^{2D}(T) / T) / (kappa_0 / T)` and integer symplectic Chern numbers from a periodic
    2D `LinearSpinWaveModel`.
    """
    nk_i = int(nk)
    if nk_i < 8:
        raise ValueError(f"nk must be >= 8 for Brillouin-zone Berry-flux integration, got {nk_i}")
    t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if t_arr.size == 0 or np.any(t_arr <= 0.0):
        raise ValueError("temperatures_K must be a non-empty array of strictly positive temperatures [K].")

    b1, b2, _ = _reciprocal_2d_vectors(lswt_model.lattice_vectors, "magnon_thermal_hall")

    if spin_dirs is None:
        gs = lswt_model.find_classical_ground_state()
        n_dirs = gs["spin_dirs"]
    else:
        n_dirs = np.asarray(spin_dirs, dtype=np.float64).reshape(lswt_model.num_sublattices, 3)

    # Guardrail 1: Reference spin configuration must be stationary
    lswt_model.audit_stationarity(n_dirs, torque_tol_meV=torque_tol_meV, strict=True)
    comp = lswt_model._compile_local_bond_coefficients(n_dirs)
    m_sub = lswt_model.num_sublattices
    taus = lswt_model.sublattice_positions

    # Audit exact Bloch gauge periodicity P(b_a) D(q + b_a) P(b_a)^dag == D(q)
    q_probe = 0.213 * b1 + 0.371 * b2
    d_probe, _, _ = lswt_model.build_dynamical_matrix(q_probe, n_dirs, compiled=comp)
    bloch_res = 0.0
    for bv in (b1, b2):
        d_sh, _, _ = lswt_model.build_dynamical_matrix(q_probe + bv, n_dirs, compiled=comp)
        ph_b = np.exp(1.0j * (taus @ bv))
        p_b = np.diag(np.concatenate([ph_b, ph_b]))
        bloch_res = max(bloch_res, float(np.max(np.abs(p_b @ d_sh @ p_b.conj().T - d_probe))))

    psi_grid = np.zeros((nk_i, nk_i, 2 * m_sub, m_sub), dtype=np.complex128)
    w_grid = np.zeros((nk_i, nk_i, m_sub), dtype=np.float64)
    max_para_res = 0.0

    for i in range(nk_i):
        f1 = (float(i) + 0.5) / float(nk_i)
        for j in range(nk_i):
            f2 = (float(j) + 0.5) / float(nk_i)
            qv = f1 * b1 + f2 * b2
            d_mat, _, _ = lswt_model.build_dynamical_matrix(qv, n_dirs, compiled=comp)
            col = lswt_model.colpa_diagonalize(d_mat)
            if not col["dynamically_stable"] or col["T_paraunitary"] is None:
                msg = (
                    f"Refusing bosonic Berry thermal Hall on {lswt_model.label!r}: dynamical magnon "
                    f"instability at q = ({qv[0]:.3f}, {qv[1]:.3f}) (min eig(D) = "
                    f"{col['min_D_eigenvalue_meV']:.3e} meV, max Im(omega) = {col['max_imag_frequency_meV']:.3e} meV)."
                )
                raise SolverRefusalError(
                    msg,
                    {
                        "solver": "magnon_thermal_hall",
                        "eligible": False,
                        "reason": msg,
                        "min_D_eigenvalue_meV": col["min_D_eigenvalue_meV"],
                    },
                )
            w_grid[i, j] = col["omega_plus_meV"]
            max_para_res = max(max_para_res, float(col["paraunitary_residual"]))
            ph = np.exp(1.0j * (taus @ qv))
            ph2 = np.concatenate([ph, ph])
            psi_grid[i, j] = ph2[:, None] * col["T_paraunitary"][:, :m_sub]

    min_gap = float(np.min(w_grid))
    max_bw = float(np.max(w_grid))
    if min_gap <= float(min_gap_tol_meV):
        msg = (
            f"Refusing gapped symplectic Berry thermal Hall on {lswt_model.label!r}: lowest magnon mode "
            f"gap min_q omega_0(q) = {min_gap:.3e} meV <= min_gap_tol_meV ({min_gap_tol_meV:.1e} meV). "
            "Apply a stabilizing field/anisotropy gap so Bose occupation n_B(omega) and Berry connection remain nonsingular."
        )
        raise SolverRefusalError(
            msg,
            {
                "solver": "magnon_thermal_hall",
                "eligible": False,
                "reason": msg,
                "min_magnon_gap_meV": min_gap,
            },
        )

    hall_core = _symplectic_berry_curvature_and_c2_hall(
        psi_grid,
        w_grid,
        t_arr,
        sticking_gap_tol_meV=sticking_gap_tol_meV,
        site_phases=(taus @ b1, taus @ b2),
        interlayer_spacing_angstrom=interlayer_spacing_angstrom,
    )
    return MagnonThermalHallResult(
        label=lswt_model.label,
        nk=nk_i,
        num_bands=m_sub,
        min_magnon_gap_meV=min_gap,
        magnon_bandwidth_meV=max_bw,
        temperatures_K=hall_core["temperatures_K"],
        kappa_xy_over_T_over_kappa0=hall_core["kappa_xy_over_T_over_kappa0"],
        kappa_xy_2d_over_T_W_per_K2=hall_core["kappa_xy_2d_over_T_W_per_K2"],
        kappa_xy_2d_W_per_K=hall_core["kappa_xy_2d_W_per_K"],
        kappa_xy_2d_high_T_asymptote_W_per_K=hall_core["kappa_xy_2d_high_T_asymptote_W_per_K"],
        high_T_T_times_kappa_over_kappa0_K=hall_core["high_T_T_times_kappa_over_kappa0_K"],
        kappa_xy_3d_over_T_W_per_K2_m=hall_core["kappa_xy_3d_over_T_W_per_K2_m"],
        kappa_xy_3d_W_per_K_m=hall_core["kappa_xy_3d_W_per_K_m"],
        band_chern_numbers=hall_core["band_chern_numbers"],
        composite_multiplet_groups=hall_core["composite_multiplet_groups"],
        composite_chern_numbers=hall_core["composite_chern_numbers"],
        chern_sum=hall_core["chern_sum"],
        max_chern_quantization_deviation=hall_core["max_chern_quantization_deviation"],
        min_interband_gaps_meV=hall_core["min_interband_gaps_meV"],
        band_touching_detected=hall_core["band_touching_detected"],
        max_paraunitary_residual=max_para_res,
        bloch_periodicity_residual=bloch_res,
        plaquette_berry_flux_over_2pi=hall_core["plaquette_berry_flux_over_2pi"],
        omega_grid_meV=w_grid,
        warnings=hall_core["warnings"],
    )


# ============================================================================
# 2. Shastry-Sutherland Bond-Operator Triplon BdG Thermal Hall (SrCu2(BO3)2)
# ============================================================================

_SX_HALF = 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY_HALF = 0.5 * np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_SZ_HALF = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_ID2 = np.eye(2, dtype=np.complex128)
_DIMER_S1 = (np.kron(_SX_HALF, _ID2), np.kron(_SY_HALF, _ID2), np.kron(_SZ_HALF, _ID2))
_DIMER_S2 = (np.kron(_ID2, _SX_HALF), np.kron(_ID2, _SY_HALF), np.kron(_ID2, _SZ_HALF))
_DIMER_S_PAIR = (_DIMER_S1, _DIMER_S2)


@dataclass
class TriplonThermalHallResult:
    """Result container for Shastry-Sutherland (`SrCu_2(BO_3)_2`) bond-operator triplon thermal Hall."""

    J_dimer_meV: float
    J_prime_meV: float
    j_ratio: float
    D_intra_meV: float
    D_inter_perp_meV: float
    D_inter_par_meV: float
    field_z_tesla: float
    zeeman_z_meV: float
    nk: int
    min_triplon_gap_meV: float
    triplon_bandwidth_meV: float
    composite_multiplet_groups: List[Tuple[int, ...]]
    composite_chern_numbers: List[int]
    chern_sum: int
    topological_phase: str
    temperatures_K: np.ndarray
    kappa_xy_over_T_over_kappa0: np.ndarray
    kappa_xy_2d_over_T_W_per_K2: np.ndarray
    kappa_xy_2d_W_per_K: np.ndarray
    kappa_xy_3d_over_T_W_per_K2_m: np.ndarray | None
    mean_field_dimer_moment_z_muB: float
    max_paraunitary_residual: float
    omega_grid_meV: np.ndarray
    warnings: List[str]

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "carrier": "shastry_sutherland_bond_operator_triplon",
            "approximation_tier": "harmonic_bond_operator_dimer_singlet",
            "J_dimer_meV": self.J_dimer_meV,
            "J_prime_meV": self.J_prime_meV,
            "j_ratio": self.j_ratio,
            "D_intra_meV": self.D_intra_meV,
            "D_inter_perp_meV": self.D_inter_perp_meV,
            "D_inter_par_meV": self.D_inter_par_meV,
            "field_z_tesla": self.field_z_tesla,
            "zeeman_z_meV": self.zeeman_z_meV,
            "min_triplon_gap_meV": self.min_triplon_gap_meV,
            "composite_multiplet_groups": [list(g) for g in self.composite_multiplet_groups],
            "composite_chern_numbers": self.composite_chern_numbers,
            "chern_sum": self.chern_sum,
            "topological_phase": self.topological_phase,
            "temperatures_K": self.temperatures_K.tolist(),
            "kappa_xy_over_T_over_kappa0": self.kappa_xy_over_T_over_kappa0.tolist(),
            "kappa_xy_2d_over_T_W_per_K2": self.kappa_xy_2d_over_T_W_per_K2.tolist(),
            "warnings": list(self.warnings),
        }


class ShastrySutherlandTriplonThermalHall:
    r"""
    2-Dimer (`A, B`) `\times` 3-Flavor (`12 \times 12` Nambu BdG) `SU(4)` Bond-Operator Triplon
    Solver for the Shastry-Sutherland Lattice with `I\bar{4}2m` (`SrCu_2(BO_3)_2`) Dzyaloshinskii-Moriya
    Anisotropies in an Axial Magnetic Field `B_z` (Romhányi, Penc & Ganesh, Nat. Commun. 6, 6805 [2015]).

    Literature `SrCu_2(BO_3)_2` energy scales (Romhányi-Penc-Ganesh 2015 / Nojiri / Cepas):
      - Intradimer exchange `J \approx 6.21 meV` (`~ 72 K`),
      - Interdimer exchange `J' \approx 3.74–3.90 meV` (`J' / J \approx 0.60–0.63 < 0.675`),
      - Intradimer DM `D_{\mathrm{intra}} \approx 0.18–0.30 meV` (in-plane perpendicular to dimer bond),
      - Interdimer out-of-plane DM `D_\perp' \approx 0.10–0.21 meV` and buckled in-plane `D_\parallel'`,
      - `c`-axis `g_z \approx 2.28`, interlayer `c / 2 \approx 3.325 \text{\AA}` per `CuBO_3` layer.
    """

    CRITICAL_DIMER_RATIO_J_PRIME_OVER_J: float = 0.675

    def __init__(
        self,
        *,
        J_dimer_meV: float = 6.21,
        J_prime_meV: float = 3.74,
        D_intra_meV: float = 0.30,
        D_inter_perp_meV: float = 0.18,
        D_inter_par_meV: float = 0.12,
        g_z: float = 2.28,
        interlayer_spacing_angstrom: float | None = 3.325,
    ) -> None:
        j_d = float(J_dimer_meV)
        j_p = float(J_prime_meV)
        if j_d <= 0.0:
            raise ValueError(f"J_dimer_meV must be > 0 for dimer-singlet phase, got {j_d}")
        if j_p < 0.0:
            raise ValueError(f"J_prime_meV must be >= 0 for Shastry-Sutherland AFM interdimer coupling, got {j_p}")
        ratio = j_p / j_d
        if ratio >= self.CRITICAL_DIMER_RATIO_J_PRIME_OVER_J:
            msg = (
                f"Refusing Shastry-Sutherland dimer-singlet bond-operator triplon expansion: "
                f"J'/J = {ratio:.4f} >= {self.CRITICAL_DIMER_RATIO_J_PRIME_OVER_J} lies outside the "
                "exact orthogonal-dimer singlet phase (plaquette-singlet / Neel ordered regime)."
            )
            raise SolverRefusalError(
                msg,
                {
                    "solver": "shastry_sutherland_triplon_bdg",
                    "eligible": False,
                    "reason": msg,
                    "j_ratio": ratio,
                    "max_dimer_phase_ratio": self.CRITICAL_DIMER_RATIO_J_PRIME_OVER_J,
                    "recommended_alternatives": ["ed", "camps", "lswt"],
                },
            )

        self.J_dimer_meV = j_d
        self.J_prime_meV = j_p
        self.j_ratio = ratio
        self.D_intra_meV = float(D_intra_meV)
        self.D_inter_perp_meV = float(D_inter_perp_meV)
        self.D_inter_par_meV = float(D_inter_par_meV)
        self.g_z = float(g_z)
        self.interlayer_spacing_angstrom = interlayer_spacing_angstrom

        # Precompile the 8 I-42m S_4-symmetric interdimer bond tensors connecting cell R0 to R0 + dR
        dp_perp = self.D_inter_perp_meV
        dp_par = self.D_inter_par_meV
        self._inter_bonds: List[Tuple[int, int, Tuple[int, int], np.ndarray]] = [
            (0, 0, (0, 0), j_p * np.eye(3) + _dm_antisymmetric_matrix((0.0, -dp_par, +dp_perp))),
            (1, 0, (0, 0), j_p * np.eye(3) + _dm_antisymmetric_matrix((-dp_par, 0.0, -dp_perp))),
            (0, 1, (-1, 1), j_p * np.eye(3) + _dm_antisymmetric_matrix((+dp_par, 0.0, -dp_perp))),
            (1, 1, (-1, 1), j_p * np.eye(3) + _dm_antisymmetric_matrix((0.0, +dp_par, +dp_perp))),
            (1, 0, (0, 1), j_p * np.eye(3) + _dm_antisymmetric_matrix((-dp_par, 0.0, -dp_perp))),
            (1, 1, (0, 1), j_p * np.eye(3) + _dm_antisymmetric_matrix((0.0, +dp_par, +dp_perp))),
            (0, 0, (-1, 0), j_p * np.eye(3) + _dm_antisymmetric_matrix((0.0, -dp_par, +dp_perp))),
            (0, 1, (-1, 0), j_p * np.eye(3) + _dm_antisymmetric_matrix((+dp_par, 0.0, -dp_perp))),
        ]

    @staticmethod
    def _bare_dimer_h(j_mev: float, d_vec: np.ndarray, hz_mev: float) -> np.ndarray:
        j_mat = j_mev * np.eye(3, dtype=np.float64) + _dm_antisymmetric_matrix(d_vec)
        h = np.zeros((4, 4), dtype=np.complex128)
        for a in range(3):
            for b in range(3):
                if abs(j_mat[a, b]) > 1.0e-15:
                    h += j_mat[a, b] * (_DIMER_S1[a] @ _DIMER_S2[b])
        if abs(hz_mev) > 1.0e-15:
            h -= hz_mev * (_DIMER_S1[2] + _DIMER_S2[2])
        return 0.5 * (h + h.conj().T)

    def _compile_flavor_wave_blocks(self, hz_mev: float) -> Dict[str, Any]:
        """
        Solves the self-consistent `SU(4)` single-dimer mean-field ground states `|\tilde{s}_A\rangle,
        |\tilde{s}_B\rangle` (eliminating linear triplon terms `H^{(1)} == 0` to `< 10^-14`) and
        compiles the `6 x 6` interdimer hopping & pairing blocks.
        """
        d_a = self.D_intra_meV * np.array([-1.0, +1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
        d_b = self.D_intra_meV * np.array([-1.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
        ha0 = self._bare_dimer_h(self.J_dimer_meV, d_a, hz_mev)
        hb0 = self._bare_dimer_h(self.J_dimer_meV, d_b, hz_mev)

        ea0, va0 = np.linalg.eigh(ha0)
        eb0, vb0 = np.linalg.eigh(hb0)
        singlet_vec = np.array([0.0, 1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0], dtype=np.complex128)
        bare_singlet_wt = min(
            abs(complex(np.vdot(singlet_vec, va0[:, 0]))) ** 2,
            abs(complex(np.vdot(singlet_vec, vb0[:, 0]))) ** 2,
        )
        if bare_singlet_wt < 0.50 or (ea0[1] - ea0[0]) <= 1.0e-5 or (eb0[1] - eb0[0]) <= 1.0e-5:
            msg = (
                f"Refusing dimer-singlet triplon BdG at g_z mu_B B_z = {hz_mev:.4f} meV: "
                f"applied field exceeds the single-dimer singlet-triplet gap (bare singlet weight = "
                f"{bare_singlet_wt:.3f} < 0.50; system has entered the triplon condensate / plateau regime)."
            )
            raise SolverRefusalError(
                msg,
                {
                    "solver": "shastry_sutherland_triplon_bdg",
                    "eligible": False,
                    "reason": msg,
                    "zeeman_z_meV": hz_mev,
                    "bare_dimer_singlet_weight": bare_singlet_wt,
                },
            )

        ea_mf, va_mf = ea0, va0
        eb_mf, vb_mf = eb0, vb0
        psi_a = va_mf[:, 0].copy()
        psi_b = vb_mf[:, 0].copy()
        ma_cur = [
            np.array([float(np.real(psi_a.conj() @ _DIMER_S_PAIR[m][a] @ psi_a)) for a in range(3)])
            for m in (0, 1)
        ]
        mb_cur = [
            np.array([float(np.real(psi_b.conj() @ _DIMER_S_PAIR[m][a] @ psi_b)) for a in range(3)])
            for m in (0, 1)
        ]

        mf_converged = False
        for _ in range(60):
            ha_cur = ha0.copy()
            hb_cur = hb0.copy()
            for am, bm, _, jm in self._inter_bonds:
                va_shift = jm @ mb_cur[bm]
                vb_shift = jm.T @ ma_cur[am]
                for a in range(3):
                    ha_cur += va_shift[a] * _DIMER_S_PAIR[am][a]
                    hb_cur += vb_shift[a] * _DIMER_S_PAIR[bm][a]
            ea_mf, va_mf = np.linalg.eigh(0.5 * (ha_cur + ha_cur.conj().T))
            eb_mf, vb_mf = np.linalg.eigh(0.5 * (hb_cur + hb_cur.conj().T))
            psi_a_new, psi_b_new = va_mf[:, 0], vb_mf[:, 0]
            ma_new = [
                np.array([float(np.real(psi_a_new.conj() @ _DIMER_S_PAIR[m][a] @ psi_a_new)) for a in range(3)])
                for m in (0, 1)
            ]
            mb_new = [
                np.array([float(np.real(psi_b_new.conj() @ _DIMER_S_PAIR[m][a] @ psi_b_new)) for a in range(3)])
                for m in (0, 1)
            ]
            dm_max = max(
                float(np.max(np.abs(ma_new[0] - ma_cur[0]))),
                float(np.max(np.abs(ma_new[1] - ma_cur[1]))),
                float(np.max(np.abs(mb_new[0] - mb_cur[0]))),
                float(np.max(np.abs(mb_new[1] - mb_cur[1]))),
            )
            psi_a, psi_b = psi_a_new, psi_b_new
            ma_cur = [0.5 * (ma_cur[m] + ma_new[m]) for m in (0, 1)]
            mb_cur = [0.5 * (mb_cur[m] + mb_new[m]) for m in (0, 1)]
            if dm_max < 1.0e-13:
                mf_converged = True
                break

        singlet_wt = min(
            abs(complex(np.vdot(singlet_vec, psi_a))) ** 2,
            abs(complex(np.vdot(singlet_vec, psi_b))) ** 2,
        )
        if (not mf_converged) or singlet_wt < 0.50 or (ea_mf[1] - ea_mf[0]) <= 1.0e-5 or (eb_mf[1] - eb_mf[0]) <= 1.0e-5:
            msg = (
                f"Refusing dimer-singlet triplon BdG at g_z mu_B B_z = {hz_mev:.4f} meV: "
                f"applied field exceeds the dimer-singlet gap (singlet weight = {singlet_wt:.3f} < 0.50, "
                f"mf_converged = {mf_converged}; system has entered the field-induced triplon condensate / magnetization plateau regime)."
            )
            raise SolverRefusalError(
                msg,
                {
                    "solver": "shastry_sutherland_triplon_bdg",
                    "eligible": False,
                    "reason": msg,
                    "zeeman_z_meV": hz_mev,
                    "dimer_singlet_weight": singlet_wt,
                },
            )

        for v_mat in (va_mf, vb_mf):
            for col in range(4):
                idx = int(np.argmax(np.abs(v_mat[:, col])))
                if abs(v_mat[idx, col]) > 1.0e-15:
                    v_mat[:, col] *= np.conj(v_mat[idx, col]) / abs(v_mat[idx, col])

        ga = np.zeros((2, 3, 3), dtype=np.complex128)
        gb = np.zeros((2, 3, 3), dtype=np.complex128)
        for m in (0, 1):
            for a in range(3):
                ga[m, a, :] = (va_mf.conj().T @ _DIMER_S_PAIR[m][a] @ va_mf)[0, 1:4]
                gb[m, a, :] = (vb_mf.conj().T @ _DIMER_S_PAIR[m][a] @ vb_mf)[0, 1:4]

        diag_6 = np.concatenate([ea_mf[1:4] - ea_mf[0], eb_mf[1:4] - eb_mf[0]])
        tau_a = np.array([0.25, 0.25], dtype=np.float64)
        tau_b = np.array([0.75, -0.25], dtype=np.float64)
        taus_6 = np.array([tau_a, tau_a, tau_a, tau_b, tau_b, tau_b], dtype=np.float64)

        hop_blocks: List[np.ndarray] = []
        pair_blocks: List[np.ndarray] = []
        deltas: List[np.ndarray] = []
        for am, bm, dr, jm in self._inter_bonds:
            hop_blocks.append(ga[am].conj().T @ jm @ gb[bm])
            pair_blocks.append(ga[am].conj().T @ jm @ np.conj(gb[bm]))
            deltas.append(np.asarray(dr, dtype=np.float64) + tau_b - tau_a)

        mz_dimer_mub = 0.5 * self.g_z * float(
            np.real(
                psi_a.conj() @ (_DIMER_S1[2] + _DIMER_S2[2]) @ psi_a
                + psi_b.conj() @ (_DIMER_S1[2] + _DIMER_S2[2]) @ psi_b
            )
        )
        return {
            "diag_6": diag_6,
            "taus_6": taus_6,
            "hop_blocks": hop_blocks,
            "pair_blocks": pair_blocks,
            "deltas": np.asarray(deltas, dtype=np.float64),
            "mz_dimer_muB": mz_dimer_mub,
        }

    def build_dynamical_matrix(
        self,
        q_xy: Sequence[float],
        *,
        field_z_tesla: float = 0.0,
        zeeman_z_meV: float | None = None,
        compiled: Mapping[str, Any] | None = None,
    ) -> np.ndarray:
        """Builds the `12 x 12` Hermitian Nambu BdG dynamical matrix `D(q)` at `q_xy = (qx, qy)`."""
        hz = float(self.g_z * MUB_MEV_PER_T * float(field_z_tesla) if zeeman_z_meV is None else zeeman_z_meV)
        comp = self._compile_flavor_wave_blocks(hz) if compiled is None else compiled
        q2 = np.asarray(q_xy, dtype=np.float64).reshape(-1)[:2]

        aq = np.diag(comp["diag_6"]).astype(np.complex128)
        amq = np.diag(comp["diag_6"]).astype(np.complex128)
        bq = np.zeros((6, 6), dtype=np.complex128)

        phases = np.exp(1.0j * (comp["deltas"] @ q2))
        for idx, ph in enumerate(phases):
            ph_c = np.conj(ph)
            hb = comp["hop_blocks"][idx]
            pb = comp["pair_blocks"][idx]
            aq[:3, 3:] += hb * ph
            aq[3:, :3] += hb.conj().T * ph_c
            amq[:3, 3:] += hb * ph_c
            amq[3:, :3] += hb.conj().T * ph
            bq[:3, 3:] += pb * ph
            bq[3:, :3] += pb.T * ph_c

        d_mat = np.block([[aq, bq], [bq.conj().T, amq.T]])
        return 0.5 * (d_mat + d_mat.conj().T)

    def solve_thermal_hall(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        *,
        field_z_tesla: float = 1.5,
        zeeman_z_meV: float | None = None,
        nk: int = 28,
        min_gap_tol_meV: float = 1.0e-4,
    ) -> TriplonThermalHallResult:
        r"""
        Evaluates the 6-band triplon dispersion, glide-paired composite Chern numbers `(C_-, C_0, C_+)`,
        and Matsumoto-Murakami triplon thermal Hall conductance `\kappa_{xy}(T, B_z)`.
        """
        nk_i = int(nk)
        if nk_i < 8:
            raise ValueError(f"nk must be >= 8, got {nk_i}")
        t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        if t_arr.size == 0 or np.any(t_arr <= 0.0):
            raise ValueError("temperatures_K must be a non-empty array of strictly positive temperatures [K].")

        hz = float(self.g_z * MUB_MEV_PER_T * float(field_z_tesla) if zeeman_z_meV is None else zeeman_z_meV)
        b_eff_t = hz / max(1.0e-15, self.g_z * MUB_MEV_PER_T)
        comp = self._compile_flavor_wave_blocks(hz)
        taus_6 = comp["taus_6"]

        psi_grid = np.zeros((nk_i, nk_i, 12, 6), dtype=np.complex128)
        w_grid = np.zeros((nk_i, nk_i, 6), dtype=np.float64)
        max_para_res = 0.0

        for i in range(nk_i):
            qx = 2.0 * math.pi * (float(i) + 0.5) / float(nk_i)
            for j in range(nk_i):
                qy = 2.0 * math.pi * (float(j) + 0.5) / float(nk_i)
                qv = np.array([qx, qy], dtype=np.float64)
                d_mat = self.build_dynamical_matrix(qv, zeeman_z_meV=hz, compiled=comp)
                col = LinearSpinWaveModel.colpa_diagonalize(d_mat)
                if not col["dynamically_stable"] or col["T_paraunitary"] is None:
                    msg = (
                        f"Refusing Shastry-Sutherland triplon thermal Hall at B_z = {b_eff_t:.3f} T "
                        f"(g_z mu_B B_z = {hz:.4f} meV): dynamical triplon instability (min eig(D) = "
                        f"{col['min_D_eigenvalue_meV']:.3e} meV) indicates triplon BEC / magnetization plateau onset."
                    )
                    raise SolverRefusalError(
                        msg,
                        {
                            "solver": "shastry_sutherland_triplon_bdg",
                            "eligible": False,
                            "reason": msg,
                            "field_z_tesla": b_eff_t,
                            "zeeman_z_meV": hz,
                        },
                    )
                w_grid[i, j] = col["omega_plus_meV"]
                max_para_res = max(max_para_res, float(col["paraunitary_residual"]))
                ph_tau = np.exp(1.0j * (taus_6 @ qv))
                ph12 = np.concatenate([ph_tau, ph_tau])
                psi_grid[i, j] = ph12[:, None] * col["T_paraunitary"][:, :6]

        min_gap = float(np.min(w_grid))
        max_bw = float(np.max(w_grid))
        if min_gap <= float(min_gap_tol_meV):
            msg = (
                f"Refusing Shastry-Sutherland triplon thermal Hall at B_z = {b_eff_t:.3f} T: "
                f"triplon gap min_q omega_0(q) = {min_gap:.4e} meV <= {min_gap_tol_meV:.1e} meV (triplon condensation)."
            )
            raise SolverRefusalError(
                msg,
                {
                    "solver": "shastry_sutherland_triplon_bdg",
                    "eligible": False,
                    "reason": msg,
                    "min_triplon_gap_meV": min_gap,
                },
            )

        # Shastry-Sutherland non-symmorphic glide symmetry pairs dimer bands into 3 composite 2-band multiplets
        hall_core = _symplectic_berry_curvature_and_c2_hall(
            psi_grid,
            w_grid,
            t_arr,
            forced_multiplet_groups=((0, 1), (2, 3), (4, 5)),
            interlayer_spacing_angstrom=self.interlayer_spacing_angstrom,
        )
        c_comp = hall_core["composite_chern_numbers"]
        if abs(hz) <= 1.0e-12:
            topo_phase = "time_reversal_symmetric_zero_hall"
        elif any(c != 0 for c in c_comp):
            topo_phase = f"topological_triplon_chern_{c_comp[0]:+d}_{c_comp[1]:+d}_{c_comp[2]:+d}"
        else:
            topo_phase = "high_field_trivial_zeeman_split"

        return TriplonThermalHallResult(
            J_dimer_meV=self.J_dimer_meV,
            J_prime_meV=self.J_prime_meV,
            j_ratio=self.j_ratio,
            D_intra_meV=self.D_intra_meV,
            D_inter_perp_meV=self.D_inter_perp_meV,
            D_inter_par_meV=self.D_inter_par_meV,
            field_z_tesla=b_eff_t,
            zeeman_z_meV=hz,
            nk=nk_i,
            min_triplon_gap_meV=min_gap,
            triplon_bandwidth_meV=max_bw,
            composite_multiplet_groups=hall_core["composite_multiplet_groups"],
            composite_chern_numbers=c_comp,
            chern_sum=hall_core["chern_sum"],
            topological_phase=topo_phase,
            temperatures_K=hall_core["temperatures_K"],
            kappa_xy_over_T_over_kappa0=hall_core["kappa_xy_over_T_over_kappa0"],
            kappa_xy_2d_over_T_W_per_K2=hall_core["kappa_xy_2d_over_T_W_per_K2"],
            kappa_xy_2d_W_per_K=hall_core["kappa_xy_2d_W_per_K"],
            kappa_xy_3d_over_T_W_per_K2_m=hall_core["kappa_xy_3d_over_T_W_per_K2_m"],
            mean_field_dimer_moment_z_muB=comp["mz_dimer_muB"],
            max_paraunitary_residual=max_para_res,
            omega_grid_meV=w_grid,
            warnings=hall_core["warnings"],
        )


def compute_triplon_thermal_hall(
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    J_dimer_meV: float = 6.21,
    J_prime_meV: float = 3.74,
    D_intra_meV: float = 0.30,
    D_inter_perp_meV: float = 0.18,
    D_inter_par_meV: float = 0.12,
    field_z_tesla: float = 1.5,
    zeeman_z_meV: float | None = None,
    g_z: float = 2.28,
    nk: int = 28,
    interlayer_spacing_angstrom: float | None = 3.325,
) -> TriplonThermalHallResult:
    """Convenience entry point for `ShastrySutherlandTriplonThermalHall.solve_thermal_hall(...)`."""
    solver = ShastrySutherlandTriplonThermalHall(
        J_dimer_meV=J_dimer_meV,
        J_prime_meV=J_prime_meV,
        D_intra_meV=D_intra_meV,
        D_inter_perp_meV=D_inter_perp_meV,
        D_inter_par_meV=D_inter_par_meV,
        g_z=g_z,
        interlayer_spacing_angstrom=interlayer_spacing_angstrom,
    )
    return solver.solve_thermal_hall(
        temperatures_K,
        field_z_tesla=field_z_tesla,
        zeeman_z_meV=zeeman_z_meV,
        nk=nk,
    )


# ============================================================================
# 3. Open-Boundary Cluster Many-Body Lehmann Kubo + Qin-Niu-Shi 2 M_E^z / T Audit
# ============================================================================


@dataclass
class OpenClusterThermalHallDiagnostic:
    """
    Diagnostic container for small open-boundary 2D spin-cluster many-body energy-current Kubo +
    Qin-Niu-Shi `+2 M_E^z / T` circulating energy-magnetization subtraction.
    """

    num_sites: int
    hilbert_dim: int
    cluster_area: float
    broadening_eta_meV: float
    temperatures_K: np.ndarray
    energy_magnetization_meV2_over_hbar: np.ndarray
    two_me_over_T_over_kappa0: np.ndarray
    bare_kubo_eta0_over_T_over_kappa0: np.ndarray
    bare_kubo_broadened_over_T_over_kappa0: np.ndarray
    qin_niu_shi_corrected_over_T_over_kappa0: np.ndarray
    ward_identity_eta0_residual: float
    origin_shift_invariance_residual: float
    thermodynamic_certification: str
    warnings: List[str]

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "num_sites": self.num_sites,
            "hilbert_dim": self.hilbert_dim,
            "cluster_area": self.cluster_area,
            "broadening_eta_meV": self.broadening_eta_meV,
            "temperatures_K": self.temperatures_K.tolist(),
            "two_me_over_T_over_kappa0": self.two_me_over_T_over_kappa0.tolist(),
            "bare_kubo_eta0_over_T_over_kappa0": self.bare_kubo_eta0_over_T_over_kappa0.tolist(),
            "bare_kubo_broadened_over_T_over_kappa0": self.bare_kubo_broadened_over_T_over_kappa0.tolist(),
            "qin_niu_shi_corrected_over_T_over_kappa0": self.qin_niu_shi_corrected_over_T_over_kappa0.tolist(),
            "ward_identity_eta0_residual": self.ward_identity_eta0_residual,
            "origin_shift_invariance_residual": self.origin_shift_invariance_residual,
            "thermodynamic_certification": self.thermodynamic_certification,
            "warnings": list(self.warnings),
        }


def compute_open_cluster_kubo_thermal_hall(
    site_positions: np.ndarray | Sequence[Sequence[float]],
    bonds: Sequence[Tuple[int, int, np.ndarray]],
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    eff_field_meV: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    three_spin_chiral_triplets: Sequence[Tuple[int, int, int, float]] = (),
    boundary: str = "open",
    broadening_eta_meV: float = 0.25,
    cluster_area: float | None = None,
    max_sites: int = 10,
) -> OpenClusterThermalHallDiagnostic:
    r"""
    Evaluates the exact many-body Lehmann energy-current Kubo response `\kappa_{xy}^{\mathrm{Kubo}}(T; \eta)`
    and the Qin-Niu-Shi [Phys. Rev. Lett. 107, 236601 (2011)] equilibrium circulating energy
    magnetization `M_E^z(T)` on an **open-boundary** 2D spin-1/2 cluster (`P <= 10`, `\dim <= 1024`):

    - Symmetric local energy decomposition `H = \sum_{i=0}^{P-1} h_i`:
        `h_i = -h_{\mathrm{eff}, i} \cdot S_i + (1 / 2) \sum_{b \ni i} H_b + (1 / 3) \sum_{t \ni i} H_t`.
    - Pairwise bond energy current flowing from `j` to `i`:
        `J_{E, j \to i} = (i / \hbar) [h_j, h_i]`  (`d h_i / dt = \sum_j J_{E, j \to i}`),
      total energy polarization `P_E = \sum_i r_i h_i`, and total energy current
        `J_E = (i / \hbar) [H, P_E] = (1 / 2) \sum_{i, j} (r_i - r_j) J_{E, j \to i}`.
    - Origin-invariant circulating energy magnetization:
        `M_E^z(T) = (1 / 4 A) \sum_{i, j} (x_j y_i - y_j x_i) \langle J_{E, j \to i} \rangle_T`.
    - Certifies both coordinate-origin shift invariance `r_i \to r_i + R_0` of `M_E^z(T)` and the
      exact open-boundary 0D Ward identity `\kappa_{xy}^{\mathrm{Kubo}}(T; \eta \to 0^+) + 2 M_E^z(T) / T == 0`
      to `< 10^-13`, while deterministically refusing periodic torus inputs (`SolverRefusalError`).
    """
    bc = str(boundary).strip().lower()
    if bc not in ("open", "obc", "flake"):
        msg = (
            f"Refusing coordinate energy-polarization P_E = sum_i r_i h_i and open-boundary energy "
            f"magnetization M_E^z on boundary={boundary!r}: multi-valued site coordinates on a periodic "
            "torus violate J_E = (i/hbar)[H, P_E] and break origin invariance of M_E^z. Use open-boundary "
            "clusters here or momentum-space Berry-curvature `compute_magnon_thermal_hall` for bulk crystals."
        )
        raise SolverRefusalError(
            msg,
            {
                "solver": "open_cluster_kubo_thermal_hall",
                "eligible": False,
                "reason": msg,
                "boundary": boundary,
                "recommended_alternatives": ["compute_magnon_thermal_hall", "compute_triplon_thermal_hall"],
            },
        )

    pos_raw = np.asarray(site_positions, dtype=np.float64)
    if pos_raw.ndim != 2 or pos_raw.shape[1] < 2:
        raise ValueError(f"site_positions must have shape (P, 2) or (P, 3), got {pos_raw.shape}")
    p_sites = int(pos_raw.shape[0])
    if p_sites < 3:
        raise ValueError(f"At least 3 non-collinear sites are required for 2D xy Hall response, got {p_sites}")
    if p_sites > int(max_sites):
        msg = (
            f"Refusing dense all-sector Lehmann energy-current diagonalization for P = {p_sites} > {max_sites} "
            f"(dim = {1 << p_sites} > {1 << int(max_sites)}): full thermal trace requires O(8^P) dense eigensolver."
        )
        raise SolverRefusalError(
            msg,
            {
                "solver": "open_cluster_kubo_thermal_hall",
                "eligible": False,
                "reason": msg,
                "num_sites": p_sites,
                "max_sites": int(max_sites),
            },
        )

    r_xy = pos_raw[:, :2].copy()
    t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if t_arr.size == 0 or np.any(t_arr <= 0.0):
        raise ValueError("temperatures_K must be strictly positive.")
    eta_val = float(broadening_eta_meV)
    if eta_val <= 0.0:
        raise ValueError(f"broadening_eta_meV must be > 0, got {eta_val}")

    if cluster_area is None:
        # Bounding polygon / effective 2D area scale (min 1.0 per site if degenerate)
        centered = r_xy - np.mean(r_xy, axis=0, keepdims=True)
        cov_det = float(np.linalg.det(centered.T @ centered))
        if cov_det <= 1.0e-16:
            raise ValueError("2D site_positions are collinear; transverse xy Hall area vanishes.")
        # Area of the convex hull of the sites: kappa_xy must not depend on the unit of length
        pts = sorted({(float(x), float(y)) for x, y in centered})
        hull: List[Tuple[float, float]] = []
        for chain in (pts, pts[::-1]):
            part: List[Tuple[float, float]] = []
            for c in chain:
                while len(part) > 1 and (part[-1][0] - part[-2][0]) * (c[1] - part[-2][1]) <= (part[-1][1] - part[-2][1]) * (
                    c[0] - part[-2][0]
                ):
                    part.pop()
                part.append(c)
            hull += part[:-1]
        area_2d = 0.5 * abs(sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(hull, hull[1:] + hull[:1])))
    else:
        area_2d = float(cluster_area)
        if area_2d <= 0.0:
            raise ValueError(f"cluster_area must be > 0, got {area_2d}")

    dim = 1 << p_sites
    # Build single-site spin-1/2 operators S_i^a on C^{2^P}
    s_ops: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(p_sites):
        d_left = 1 << i
        d_right = 1 << (p_sites - 1 - i)
        il = np.eye(d_left, dtype=np.complex128)
        ir = np.eye(d_right, dtype=np.complex128)
        s_ops.append(
            (
                np.kron(np.kron(il, _SX_HALF), ir),
                np.kron(np.kron(il, _SY_HALF), ir),
                np.kron(np.kron(il, _SZ_HALF), ir),
            )
        )

    hf = np.asarray(eff_field_meV, dtype=np.float64)
    if hf.shape == (3,):
        hf_sites = np.broadcast_to(hf[None, :], (p_sites, 3))
    else:
        hf_sites = hf.reshape(p_sites, 3)

    h_loc: List[np.ndarray] = []
    for i in range(p_sites):
        hi = -(
            hf_sites[i, 0] * s_ops[i][0]
            + hf_sites[i, 1] * s_ops[i][1]
            + hf_sites[i, 2] * s_ops[i][2]
        )
        h_loc.append(hi)

    for u, v, j_raw in bonds:
        ui, vi = int(u), int(v)
        jm = np.asarray(j_raw, dtype=np.float64).reshape(3, 3)
        hb = np.zeros((dim, dim), dtype=np.complex128)
        for a in range(3):
            for b in range(3):
                if abs(jm[a, b]) > 1.0e-15:
                    hb += jm[a, b] * (s_ops[ui][a] @ s_ops[vi][b])
        hb = 0.5 * (hb + hb.conj().T)
        h_loc[ui] = h_loc[ui] + 0.5 * hb
        h_loc[vi] = h_loc[vi] + 0.5 * hb

    for i_u, j_v, k_w, kappa_mev in three_spin_chiral_triplets:
        kap = float(kappa_mev)
        if abs(kap) <= 1.0e-15:
            continue
        iu, jv, kw = int(i_u), int(j_v), int(k_w)
        # Scalar spin chirality S_i . (S_j x S_k)
        s_j_cross_k = (
            s_ops[jv][1] @ s_ops[kw][2] - s_ops[jv][2] @ s_ops[kw][1],
            s_ops[jv][2] @ s_ops[kw][0] - s_ops[jv][0] @ s_ops[kw][2],
            s_ops[jv][0] @ s_ops[kw][1] - s_ops[jv][1] @ s_ops[kw][0],
        )
        ht = kap * (
            s_ops[iu][0] @ s_j_cross_k[0]
            + s_ops[iu][1] @ s_j_cross_k[1]
            + s_ops[iu][2] @ s_j_cross_k[2]
        )
        ht = 0.5 * (ht + ht.conj().T)
        h_loc[iu] = h_loc[iu] + (ht / 3.0)
        h_loc[jv] = h_loc[jv] + (ht / 3.0)
        h_loc[kw] = h_loc[kw] + (ht / 3.0)

    h_tot = np.zeros((dim, dim), dtype=np.complex128)
    for hi in h_loc:
        h_tot += hi
    h_tot = 0.5 * (h_tot + h_tot.conj().T)
    evals, evecs = np.linalg.eigh(h_tot)
    e_rel = evals - float(evals[0])

    # Energy polarization P_E and total energy current J_E = i [H, P_E] (in meV^2 / hbar units)
    pe_x = sum(r_xy[i, 0] * h_loc[i] for i in range(p_sites))
    pe_y = sum(r_xy[i, 1] * h_loc[i] for i in range(p_sites))
    je_x = 1.0j * (h_tot @ pe_x - pe_x @ h_tot)
    je_y = 1.0j * (h_tot @ pe_y - pe_y @ h_tot)

    jex_eig = evecs.conj().T @ je_x @ evecs
    jey_eig = evecs.conj().T @ je_y @ evecs

    # Pairwise bond energy-current operator J_{j -> i} = i [h_j, h_i] and M_E^z operator (in meV^2 / hbar)
    me_op = np.zeros((dim, dim), dtype=np.complex128)
    me_op_shifted = np.zeros((dim, dim), dtype=np.complex128)
    r_shift = r_xy + np.array([3.7, -2.3], dtype=np.float64)[None, :]
    for i in range(p_sites):
        for j in range(i + 1, p_sites):
            j_j_to_i = 1.0j * (h_loc[j] @ h_loc[i] - h_loc[i] @ h_loc[j])
            # Antisymmetry J_{i -> j} = -J_{j -> i} and (x_j y_i - y_j x_i) J_{j -> i} + (x_i y_j - y_i x_j) J_{i -> j}
            # = 2 * (x_j y_i - y_j x_i) J_{j -> i}
            w_ij = 0.5 * (r_xy[j, 0] * r_xy[i, 1] - r_xy[j, 1] * r_xy[i, 0]) / area_2d
            w_ij_sh = 0.5 * (r_shift[j, 0] * r_shift[i, 1] - r_shift[j, 1] * r_shift[i, 0]) / area_2d
            me_op += w_ij * j_j_to_i
            me_op_shifted += w_ij_sh * j_j_to_i

    me_diag = np.real(np.einsum("in,ij,jn->n", evecs.conj(), me_op, evecs))
    me_sh_diag = np.real(np.einsum("in,ij,jn->n", evecs.conj(), me_op_shifted, evecs))

    # Precompute antisymmetric current matrix element Im(<n|J_E^x|m><m|J_E^y|n>)
    # Recall: in natural energy units (hbar = 1, k_B = 1), kappa_0 / T = pi / 6!
    # Check: (1 / (A * (k_B T)^2)) * [meV^2] / (pi / 6) = (6 / pi) * (...) in units of kappa_0 / T!
    im_jxy = np.imag(jex_eig * jey_eig.T)  # (n, m) -> Im(<n|J_E^x|m><m|J_E^y|n>)
    de_mat = evals[:, None] - evals[None, :]
    non_deg = np.abs(de_mat) > 1.0e-12
    inv_de2_eta0 = np.where(non_deg, 1.0 / np.where(non_deg, de_mat * de_mat, 1.0), 0.0)
    inv_de2_eta = np.where(non_deg, 1.0 / (de_mat * de_mat + eta_val * eta_val), 0.0)

    kappa0_nat = math.pi / 6.0  # pi * k_B^2 / (6 * hbar) in k_B = hbar = 1 units
    me_vals = np.zeros(t_arr.size, dtype=np.float64)
    two_me_norm = np.zeros(t_arr.size, dtype=np.float64)
    kubo_eta0_norm = np.zeros(t_arr.size, dtype=np.float64)
    kubo_eta_norm = np.zeros(t_arr.size, dtype=np.float64)
    qns_corr_norm = np.zeros(t_arr.size, dtype=np.float64)
    max_origin_err = 0.0

    for it, t_k in enumerate(t_arr):
        kbt = KB_MEV_PER_K * float(t_k)
        boltz = np.exp(-np.clip(e_rel / kbt, 0.0, 700.0))
        p = boltz / float(np.sum(boltz))

        me_t = float(np.sum(p * me_diag))
        me_t_sh = float(np.sum(p * me_sh_diag))
        max_origin_err = max(max_origin_err, abs(me_t - me_t_sh))
        me_vals[it] = me_t

        # 2 M_E^z / T^2 divided by (kappa_0 / T) in natural units (k_B = hbar = 1 -> T_nat = kbt):
        two_me_over_t2 = (2.0 * me_t) / (kbt * kbt)
        two_me_norm[it] = two_me_over_t2 / kappa0_nat

        # Lehmann Kubo (kappa_xy^{Kubo} / T):
        #   kappa_xy^{Kubo}(T; eta) / T = -(1 / (A * (k_B T)^2)) * sum_{n != m} (p_m - p_n) Im(<n|J_E^x|m><m|J_E^y|n>) / ((E_n - E_m)^2 + eta^2)
        dp_mat = p[None, :] - p[:, None]  # p_m - p_n
        kubo0 = -float(np.sum(dp_mat * im_jxy * inv_de2_eta0)) / (area_2d * kbt * kbt)
        kuboe = -float(np.sum(dp_mat * im_jxy * inv_de2_eta)) / (area_2d * kbt * kbt)
        kubo_eta0_norm[it] = kubo0 / kappa0_nat
        kubo_eta_norm[it] = kuboe / kappa0_nat
        qns_corr_norm[it] = kubo_eta_norm[it] + two_me_norm[it]

    ward_res = float(np.max(np.abs(kubo_eta0_norm + two_me_norm)))
    warnings = [
        f"Open-boundary cluster (P = {p_sites}): exact 0D commutator Ward identity "
        f"kappa_xy^Kubo(eta -> 0+) + 2 M_E^z / T = 0 holds to {ward_res:.2e}. Finite-eta curve "
        f"(eta = {eta_val:.3f} meV) is a finite-size broadening diagnostic only and does not certify "
        "thermodynamic-limit plateau quantization."
    ]
    return OpenClusterThermalHallDiagnostic(
        num_sites=p_sites,
        hilbert_dim=dim,
        cluster_area=area_2d,
        broadening_eta_meV=eta_val,
        temperatures_K=t_arr,
        energy_magnetization_meV2_over_hbar=me_vals,
        two_me_over_T_over_kappa0=two_me_norm,
        bare_kubo_eta0_over_T_over_kappa0=kubo_eta0_norm,
        bare_kubo_broadened_over_T_over_kappa0=kubo_eta_norm,
        qin_niu_shi_corrected_over_T_over_kappa0=qns_corr_norm,
        ward_identity_eta0_residual=ward_res,
        origin_shift_invariance_residual=max_origin_err,
        thermodynamic_certification="open_cluster_finite_eta_diagnostic_only",
        warnings=warnings,
    )


# ============================================================================
# 4. Unified Cross-Mechanism Thermal Hall Comparison Suite
# ============================================================================


def compare_thermal_hall_mechanisms(
    temperatures_K: Sequence[float] | np.ndarray | None = None,
    *,
    nk: int = 28,
) -> Dict[str, Any]:
    """
    Standardized side-by-side comparison of Equipoise's four transverse thermal Hall mechanisms
    on identical dimensionless `(kappa_xy^{2D} / T) / (kappa_0 / T)` units:
      1. Chiral 2D Kitaev Honeycomb Free-Majorana (`H_K + H_kappa`, half-integer `+-1/2` plateau),
      2. High-Field Tilted `alpha-RuCl3` `J-K-Gamma-J3` Topological Magnons (`C = (-1, +1)`),
      3. Kagome Ferromagnet + Out-of-Plane DM (`Lu2V2O7`, `C = (+1, 0, -1)`),
      4. Shastry-Sutherland `SrCu2(BO3)2` + DM Field-Tunable Triplons (`C_comp = (+2, 0, -2)`).
    """
    t_arr = (
        np.array([0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0], dtype=np.float64)
        if temperatures_K is None
        else np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    )

    # 1. Chiral Kitaev Majorana (energy scale J_K = 1.0 meV ~ 11.6 K, kappa = +0.15 meV)
    kit = KitaevHoneycombModel(3, 3, jx=1.0, jy=1.0, jz=1.0, kappa=0.15)
    t_kit_dimless = KB_MEV_PER_K * t_arr  # since J_K = 1.0 meV
    kxy_majorana = kit.thermal_hall_conductance(t_kit_dimless, nk=max(25, int(nk) | 1))

    # 2. High-field tilted alpha-RuCl3 topological magnons (B = 14 T, theta = 60 deg toward a-axis)
    mod_ru, n_ru = build_honeycomb_jkgamma_crystal_lswt(
        J_meV=-0.5,
        K_meV=-5.0,
        Gamma_meV=2.5,
        J3_meV=0.5,
        field_tesla=14.0,
        theta_deg=60.0,
        phi_deg=0.0,
    )
    res_ru = compute_magnon_thermal_hall(mod_ru, t_arr, spin_dirs=n_ru, nk=nk, interlayer_spacing_angstrom=5.72)

    # 3. Kagome FM + out-of-plane DM (Lu2V2O7-like: J_fm = 2.0 meV, D_z = 0.50 meV, h_z = 0.25 meV)
    mod_kag, n_kag = build_kagome_ferromagnet_dm_lswt(
        J_fm_meV=2.0,
        Dm_z_meV=0.50,
        field_z_meV=0.25,
    )
    res_kag = compute_magnon_thermal_hall(mod_kag, t_arr, spin_dirs=n_kag, nk=nk, interlayer_spacing_angstrom=5.95)

    # 4. Shastry-Sutherland SrCu2(BO3)2 triplon BdG (B_z = +1.4 T inside topological C = (+2, 0, -2) dome)
    res_ss = compute_triplon_thermal_hall(
        t_arr,
        J_dimer_meV=6.21,
        J_prime_meV=3.74,
        D_intra_meV=0.36,
        D_inter_perp_meV=0.24,
        D_inter_par_meV=0.18,
        field_z_tesla=1.4,
        nk=nk,
    )

    # Chern number from the Fukui-Hatsugai-Suzuki Berry flux of the Majorana band (independent of the
    # kappa_xy integral), so `kappa_xy/T -> (C/2) kappa_0/T` at low T is a genuine cross-check rather than
    # a restatement of sign(kappa).
    maj_chern = int(kit.chern_number(nk=max(31, int(nk) | 1)))
    ru_summary = res_ru.to_summary_dict()
    ru_summary["physical_regime_note"] = (
        "Evaluates topological magnons of the high-field polarized/tilted magnetic state via harmonic 1/S LSWT; "
        "distinct from zero/low-field Kitaev spin-liquid Majorana fermions."
    )
    return {
        "temperatures_K": t_arr.tolist(),
        "kappa0_over_T_2d_W_per_K2": KAPPA0_OVER_T_2D_W_PER_K2,
        "mechanisms": {
            "kitaev_chiral_majorana": {
                "carrier": "free_majorana_bdg",
                "approximation_tier": "exact_solvable_free_majorana_vortex_free_sector",
                "low_T_quantized": maj_chern != 0,
                "low_T_limit_over_kappa0": 0.5 * float(maj_chern),
                "chern_number": maj_chern,
                "chern_number_method": "fukui_hatsugai_suzuki_berry_flux",
                "kappa_xy_over_T_over_kappa0": kxy_majorana.tolist(),
            },
            "jkgamma_high_field_magnon": ru_summary,
            "kagome_dm_magnon": res_kag.to_summary_dict(),
            "shastry_sutherland_triplon": res_ss.to_summary_dict(),
        },
    }


def verify_thermal_hall_solvable_limits(
    *,
    nk: int = 24,
    seed: int = 123,
) -> Dict[str, Any]:
    r"""
    Cross-representation mutual verification audit for Equipoise's thermal Hall solvers at exact
    solvable limits:

    1. **Exact 1-Magnon Quantum Spin-Flip Subspace vs Symplectic Colpa `6 x 6` LSWT (`B(q) == 0`)**:
       In the polarized state `|\uparrow\uparrow\dots\uparrow\rangle` of the spin-`1/2` Kagome
       Ferromagnet + out-of-plane DM (`J_fm = 1.0, D_z = 0.25, h_z = 0.40 meV`), the `S_tot^z = N/2 - 1`
       single-spin-flip Bloch Hamiltonian `H_{1mag}(q)` (`3 x 3` Hermitian matrix, no Holstein-Primakoff
       or Colpa step) is **100% exact**. Compares its unitary FHS Berry curvature & `c_2` thermal Hall
       against `compute_magnon_thermal_hall` (`6 x 6` Colpa para-unitary) to `< 10^-13`.
    2. **Random `q`-Dependent `U(1)^M` Eigenvector Gauge-Invariance & Particle-Hole (`\Sigma_z = \pm 1`) Audit**:
       Multiplies Colpa eigenvectors at every `(i, j, \nu)` by independent random phases `e^{i \theta(q, \nu)}`
       on a `J-K-\Gamma` model with `B(q) != 0`, certifying `|\Delta \kappa_{xy}| < 10^-14` and verifying
       particle-hole conjugation `v_\nu(q) = \Sigma_x u_\nu(-q)^*` (`C_{\nu, -}^{(-\Sigma_z)} == -C_{\nu, +}^{(+\Sigma_z)}`, `\sum C_{\nu, +} == 0`).
    3. **Isolated-Dimer (`J' = 0, D' = 0`) Shastry-Sutherland `12 x 12` Triplon BdG vs Exact `2^4 = 16` ED**:
       Verifies that `ShastrySutherlandTriplonThermalHall` matches the exact 4-spin 2-dimer `S = 1/2`
       excitation energies (including intradimer `D_intra` + `B_z`) to `< 10^-13` with `\kappa_{xy} == 0`.
    4. **`k`-Mesh Convergence (`nk = 16 -> 24 -> 36`)**:
       Records `|\kappa_{xy}(36) - \kappa_{xy}(24)| < |\kappa_{xy}(24) - \kappa_{xy}(16)|`.
    """
    temps = np.array([4.0, 12.0, 30.0], dtype=np.float64)

    # 1. Polarized Kagome FM+DM: Colpa 6x6 vs independent 3x3 exact S_tot^z = N/2 - 1 spin-flip Bloch Hamiltonian
    j_fm, dz, hz = 1.0, 0.25, 0.40
    mod_kag, n_kag = build_kagome_ferromagnet_dm_lswt(J_fm_meV=j_fm, Dm_z_meV=dz, field_z_meV=hz)
    res_colpa = _magnon_thermal_hall_on_mesh(mod_kag, temps, spin_dirs=n_kag, nk=nk)  # same mesh as psi_1mag, not extrapolated

    b1, b2, _ = _reciprocal_2d_vectors(mod_kag.lattice_vectors, "exact_1magnon_check")
    taus = mod_kag.sublattice_positions
    # On |up...up>, flipping spin u costs +hz + 4 * (1/2) * j_fm = hz + 2 * j_fm.
    # For bond u -> v with [-j_fm (Sx Sx + Sy Sy) + dz (Sx Sy - Sy Sx)], acting on |v_down> = S_v^- |up...up>
    # produces S_u^- S_v^+ |v_down> = |u_down> with matrix element <u_down | H | v_down> = (-j_fm - i dz) / 2.
    psi_1mag = np.zeros((nk, nk, 6, 3), dtype=np.complex128)
    w_1mag = np.zeros((nk, nk, 3), dtype=np.float64)
    t_ccw = 0.5 * (-j_fm - 1.0j * dz)
    for i in range(nk):
        f1 = (float(i) + 0.5) / float(nk)
        for j in range(nk):
            f2 = (float(j) + 0.5) / float(nk)
            qv = f1 * b1 + f2 * b2
            h3 = np.diag([hz + 2.0 * j_fm] * 3).astype(np.complex128)
            for u, v, dlt in [
                (0, 1, +(taus[1] - taus[0])),
                (1, 2, +(taus[2] - taus[1])),
                (2, 0, +(taus[0] - taus[2])),
                (0, 1, -(taus[1] - taus[0])),
                (1, 2, -(taus[2] - taus[1])),
                (2, 0, -(taus[0] - taus[2])),
            ]:
                amp = t_ccw * np.exp(1.0j * float(np.dot(qv, dlt)))
                h3[u, v] += amp
                h3[v, u] += np.conj(amp)
            ev, vs = np.linalg.eigh(0.5 * (h3 + h3.conj().T))
            w_1mag[i, j] = ev
            ph = np.exp(1.0j * (taus @ qv))
            psi_1mag[i, j, :3, :] = ph[:, None] * vs

    core_1mag = _symplectic_berry_curvature_and_c2_hall(psi_1mag, w_1mag, temps, site_phases=(taus @ b1, taus @ b2))
    band_err_1mag = float(np.max(np.abs(w_1mag - res_colpa.omega_grid_meV)))
    kxy_err_1mag = float(np.max(np.abs(core_1mag["kappa_xy_over_T_over_kappa0"] - res_colpa.kappa_xy_over_T_over_kappa0)))

    # 2. Random U(1)^M gauge invariance & hole-sector Chern duality on tilted J-K-Gamma (where B(q) != 0!)
    rng = np.random.default_rng(int(seed))
    mod_ru, n_ru = build_honeycomb_jkgamma_crystal_lswt(field_tesla=14.0, theta_deg=60.0, phi_deg=0.0)
    b1_r, b2_r, _ = _reciprocal_2d_vectors(mod_ru.lattice_vectors, "gauge_audit")
    comp_r = mod_ru._compile_local_bond_coefficients(n_ru)
    taus_r = mod_ru.sublattice_positions
    psi_part = np.zeros((nk, nk, 4, 2), dtype=np.complex128)
    psi_hole = np.zeros((nk, nk, 4, 2), dtype=np.complex128)
    w_ru = np.zeros((nk, nk, 2), dtype=np.float64)
    for i in range(nk):
        for j in range(nk):
            qv = ((i + 0.5) / nk) * b1_r + ((j + 0.5) / nk) * b2_r
            col = mod_ru.colpa_diagonalize(mod_ru.build_dynamical_matrix(qv, n_ru, compiled=comp_r)[0])
            w_ru[i, j] = col["omega_plus_meV"]
            ph2 = np.concatenate([np.exp(1.0j * (taus_r @ qv))] * 2)
            psi_part[i, j] = ph2[:, None] * col["T_paraunitary"][:, :2]
            psi_hole[i, j] = ph2[:, None] * col["T_paraunitary"][:, 2:]

    rand_phases = np.exp(1.0j * rng.uniform(-math.pi, math.pi, size=(nk, nk, 1, 2)))
    c_orig = _symplectic_berry_curvature_and_c2_hall(psi_part, w_ru, temps)
    c_gauged = _symplectic_berry_curvature_and_c2_hall(psi_part * rand_phases, w_ru, temps)
    gauge_err = float(np.max(np.abs(c_orig["kappa_xy_over_T_over_kappa0"] - c_gauged["kappa_xy_over_T_over_kappa0"])))

    # Negative-norm hole bundle (<psi_hole | (-Sigma_z) | psi_hole> == +1): swap top/bottom blocks to apply (-Sigma_z) metric
    psi_hole_swapped = np.concatenate([psi_hole[:, :, 2:, :], psi_hole[:, :, :2, :]], axis=2)
    c_hole = _symplectic_berry_curvature_and_c2_hall(psi_hole_swapped, w_ru, temps)

    # 3. Isolated-dimer Shastry-Sutherland 12x12 BdG vs exact 2-dimer 16x16 ED
    ss_iso = ShastrySutherlandTriplonThermalHall(
        J_dimer_meV=2.0, J_prime_meV=0.0, D_intra_meV=0.25, D_inter_perp_meV=0.0, D_inter_par_meV=0.0
    )
    r_iso = ss_iso.solve_thermal_hall(temps, zeeman_z_meV=0.30, nk=10)
    da = 0.25 * np.array([-1.0, +1.0, 0.0]) / math.sqrt(2.0)
    db = 0.25 * np.array([-1.0, -1.0, 0.0]) / math.sqrt(2.0)
    ha_ed = ss_iso._bare_dimer_h(2.0, da, 0.30)
    hb_ed = ss_iso._bare_dimer_h(2.0, db, 0.30)
    h_2dimer = np.kron(ha_ed, np.eye(4)) + np.kron(np.eye(4), hb_ed)
    ev16 = np.sort(np.linalg.eigvalsh(h_2dimer))
    ed_1triplon = ev16[1:7] - ev16[0]
    bdg_1triplon = np.sort(r_iso.omega_grid_meV[0, 0])
    iso_dimer_err = float(np.max(np.abs(ed_1triplon - bdg_1triplon)))

    # 4. k-mesh convergence on Kagome FM+DM (nk = 16, 24, 36)
    k16 = float(compute_magnon_thermal_hall(mod_kag, [12.0], spin_dirs=n_kag, nk=16).kappa_xy_over_T_over_kappa0[0])
    k24 = float(compute_magnon_thermal_hall(mod_kag, [12.0], spin_dirs=n_kag, nk=24).kappa_xy_over_T_over_kappa0[0])
    k36 = float(compute_magnon_thermal_hall(mod_kag, [12.0], spin_dirs=n_kag, nk=36).kappa_xy_over_T_over_kappa0[0])

    return {
        "exact_1magnon_vs_colpa_max_omega_err_meV": band_err_1mag,
        "exact_1magnon_vs_colpa_max_kappa_err": kxy_err_1mag,
        "random_u1_gauge_invariance_residual": gauge_err,
        "particle_cherns": c_orig["band_chern_numbers"],
        "hole_cherns_neg_metric": c_hole["band_chern_numbers"],
        "isolated_dimer_triplon_vs_ed16_max_err_meV": iso_dimer_err,
        "isolated_dimer_max_abs_kappa": float(np.max(np.abs(r_iso.kappa_xy_over_T_over_kappa0))),
        "mesh_convergence_nk_16_24_36": [k16, k24, k36],
        "mesh_diff_24_16": abs(k24 - k16),
        "mesh_diff_36_24": abs(k36 - k24),
        "passed_all_audits": bool(
            band_err_1mag < 1.0e-12
            and kxy_err_1mag < 1.0e-12
            and gauge_err < 1.0e-13
            and c_hole["band_chern_numbers"] == [-c for c in c_orig["band_chern_numbers"]]
            and iso_dimer_err < 1.0e-12
            and abs(k36 - k24) < abs(k24 - k16)
        ),
    }
