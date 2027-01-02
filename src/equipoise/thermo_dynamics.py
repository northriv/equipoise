# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Finite-Temperature Real-Time Dynamical Spin Structure Factor & NMR `1/T_1` Engine (`equipoise.thermo_dynamics`)
==============================================================================================================

Implements finite-temperature dynamical magnetic response `S_{ab}(q, omega; T)`, dissipative
susceptibility `chi''_{ab}(q, omega; T)`, and SI-calibrated nuclear spin-lattice relaxation rate
`1 / T_1(T)` [`s^-1`] & `1 / (T_1 T)(T)` [`(s * K)^-1`] for 1D and 2D Equipoise spin models
(`SpinModelSpec`), in pure Python + NumPy with automatic C++20 `Eigen` + `kamestm` kernel
acceleration (`equipoise_cpp.evolve_barthel_wightman_correlator`):

1. **Barthel-Karrasch-Bardarson-Moore Ancilla-Backwards Real-Time TFD Evolution**:
   - Prepares the canonical-Choi-gauge thermofield-double purification
         `|Psi(beta)> = Z(beta)^{-1/2} (exp(-beta H_phys / 2) (x) I_anc) |TFD(0)>`
     (`ancilla_gauge="none"`, ensuring exact stationarity `L |Psi(beta)> == 0` under the
     two-sided Liouvillian `L = H_phys (x) I_anc - I_phys (x) H_anc^*` so ancilla backwards
     evolution cancels redundant thermal spectator entanglement growth!
     Refs: T. Barthel, U. Schollwöck & S. R. White, Phys. Rev. B 79, 245101 (2009),
     `arXiv:0901.2342`; C. Karrasch, J. H. Bardarson & J. E. Moore, Phys. Rev. Lett. 108,
     227206 (2012), `arXiv:1111.4508`).
   - Evolves `|Phi_{r0,a}(t)> = exp(-i L t) (O_{r0,a,phys} (x) I_anc) |Psi(beta)>` for `t >= 0`
     and measures all target sites `j = 0 .. N-1` in one `O(N * chi^3 * d^2)` overlap sweep,
     yielding the **exact connected Wightman spacetime correlator**:
         `G^W_{j a, r0 a}(t; T) = (1 / Z) Tr[exp(-beta H / 2) dO_{j,a}(t) exp(-beta H / 2) dO_{r0,a}(0)]`
     where `dO_{j,a} = O_{j,a} - <O_{j,a}>_T` removes any field-induced static Bragg peak `<O>_T^2 delta(omega)`.

2. **Exact Detailed Balance, Fluctuation-Dissipation Theorem & Deconvolved Kubo Sum Rule**:
   - Converts the time-windowed (`W(t) = exp(-0.5 * (eta * t)^2)`) spatial-temporal Fourier transform
     `G^W_a(q, omega; T) = int_{-t_max}^{+t_max} dt exp(+i omega t) W(t) G^W_a(q, t; T)`
     into the physical dynamical structure factor and dissipative susceptibility:
         `S_a(q, omega; T)     = exp(+beta * omega / 2) * G^W_a(q, omega; T)`,
         `chi''_a(q, omega; T) = sinh(beta * omega / 2) * G^W_a(q, omega; T)`,
     satisfying exact detailed balance `S(q, -omega; T) = exp(-beta * omega) S(-q, +omega; T)` and
     the fluctuation-dissipation theorem `S(q, omega; T) = [2 / (1 - exp(-beta * omega))] chi''(q, omega; T)`,
     plus a Gaussian-deconvolved Kramers-Kronig Kubo static susceptibility sum-rule audit.

3. **Exact Lehmann Small-Cluster Reference (`method="exact_lehmann"`, `dim <= 1,024`)**:
   - Full-spectrum finite-temperature Lehmann solver evaluating exact `G^W(t; T)`, `S(q, omega; T)`,
     `chi''(q, omega; T)`, and `1 / T_1(T)` for machine-precision cross-validation.

4. **Direct SI-Calibrated Moriya NMR `1 / T_1(T)` [`s^-1`] & `NV^-` Relaxometry**:
   - Couples the magnetic-moment dynamical structure factor `S_{m,a}(q, omega_0; T)` [`mu_B^2 / meV`]
     to any isotope in `equipoise.resonance.NUCLEAR_ISOTOPES` through real-space transferred hyperfine
     bonds `{(delta_r, A_delta [T / mu_B])}`:
         `A(q) = sum_delta A_delta exp(-i q . delta)`,
         `S_{B_perp}(omega_0; T) [T^2 / meV] = (1 / N_q) sum_q Re Tr[P_perp A(q) S_m(q, omega_0; T) A(q)^dag]`,
         `1 / T_1(T) [s^-1] = 0.5 * gamma_rad^2 * hbar_[meV*s] * S_{B_perp}(omega_0; T)`,
     capturing both activated spin-gap suppression (`Haldane`, `Large-D`, dimerized chains) and
     geometric Moriya antiferromagnetic form-factor filtering (`1 + cos q` bridging-site cancellation).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Mapping, NamedTuple, Sequence, Tuple

import numpy as np

from .ftlm import _build_spin1_operators, _build_spin_half_operators
from .jkgamma import CRYST_TO_CUBIC_MATRIX, JKGammaJ3Honeycomb
from .lab import SpinModelSpec, _DefaultFloat, _boundary_parts, _spec_active_local_fields
from .spin1 import LocalOperatorMPO
from .purification import (
    _ExtractedPhysicalHamiltonian,
    _apply_mpo_zipup_and_compress,
    _build_nn_bond_hamiltonians,
    _build_zaletel_w1_propagator_mpo,
    _cool_single_trajectory,
    _ext_to_cpp_ham_dict,
    _extract_purification_hamiltonian,
    _slow_couplings,
    _svd_split_super_two_site,
)
from .resonance import get_nuclear_isotope, nv_stray_field_t1_rate
from .single_ion import spin_matrices
from .stm import _cpp, scoped_solver_run, stm_check_stopped
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    MEV_TO_J,
    MEV_TO_MHZ,
    PLANCK_HBAR_J_S,
    coupling_unit,
    energy_to_mev,
    read_observable,
)

# Exact reduced Planck constant in [meV * s]: hbar = 6.582119569...e-13 meV * s
HBAR_MEV_S: float = PLANCK_HBAR_J_S / MEV_TO_J

# 16-point Gauss-Legendre nodes & weights on [0, 1] for exact deconvolved Kubo sum-rule integration
_GL16_X_RAW, _GL16_W_RAW = np.polynomial.legendre.leggauss(16)
_GL16_U01: np.ndarray = 0.5 * (_GL16_X_RAW + 1.0)
_GL16_W01: np.ndarray = 0.5 * _GL16_W_RAW


# ============================================================================
# 1. Lattice Coordinates, Momentum Grids, and Source-Site Selection
# ============================================================================


def _extract_lattice_geometry(
    spec: Any,
    num_sites: int,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]:
    """
    Returns `(positions, default_q_vectors, auto_source_sites)` for `spec`:
      - `1D` chains (`heisenberg_xyz_chain`, `spin1_haldane_chain`, or 1D `LocalMultipletExpansion`):
        `positions` shape `(N, 1)` (`0 .. N-1` omitting vacancies for Spin-1),
        `default_q_vectors` shape `(N_q, 1)` uniformly spanning `[0, 2 pi)` (`periodic`)
        or `[-pi, +pi)` (`N_q = max(N, 16)` for smooth `q`-averaging),
        `auto_source_sites` = `all` if `N <= 6`, else 2 reflection-symmetric center sites `(N//2 - 1, N//2)`
        for even `N` (or `(N//2,)` for odd `N`).
      - `2D` honeycomb (`jkgamma_j3`):
        `positions` shape `(P, 2)` from `JKGammaJ3Honeycomb.positions`,
        `default_q_vectors` shape `(L1 * L2, 2)` reciprocal Bravais mesh `(m1 / L1) b1 + (m2 / L2) b2`,
        `auto_source_sites` = `all` if `P <= 6`, else the 2 sublattice sites `(s=0, s=1)` of the
        central unit cell `(l1 // 2, l2 // 2)` (exact on periodic tori, symmetric on cylinders!).
    """
    if hasattr(spec, "extract_lattice_geometry"):
        return spec.extract_lattice_geometry()
    fam = getattr(spec, "family", None)
    if fam in ("jkgamma_j3", "kitaev_honeycomb", "kitaev_heisenberg"):
        l1 = int(spec.l1)
        l2 = int(spec.l2)
        bc_x = str(spec.bc_x)
        bc_y = str(spec.bc_y)
        hc = JKGammaJ3Honeycomb(l1=l1, l2=l2, K=1.0, bc_x=bc_x, bc_y=bc_y)
        vac_hc = set(int(v) for v in (getattr(spec, "vacancy_sites", None) or ()))
        pos_full_hc = hc.positions.copy()
        if vac_hc and pos_full_hc.shape[0] > num_sites:
            pos = np.asarray(
                [pos_full_hc[i] for i in range(pos_full_hc.shape[0]) if i not in vac_hc],
                dtype=np.float64,
            ).reshape(num_sites, 2)
        else:
            pos = pos_full_hc
        qs_list: List[np.ndarray] = []
        n1_q = l1 if bc_x == "periodic" else max(l1, 4)
        n2_q = l2 if bc_y == "periodic" else max(l2, 4)
        # Span 3 Brillouin zones along b1 so sublattice phase sum exp(i q . tau) vanishes identically
        # (since b1 . tau = +-2*pi/3), making q-averaged S(q) match exact local autocorrelation!
        for m1 in range(3 * n1_q):
            for m2 in range(n2_q):
                q_vec = (float(m1) / float(n1_q)) * hc.B1_RECIP + (float(m2) / float(n2_q)) * hc.B2_RECIP
                qs_list.append(q_vec)
        q_default = np.asarray(qs_list, dtype=np.float64)
        if vac_hc or num_sites <= 6 or bc_x != "periodic" or bc_y != "periodic":
            srcs = tuple(range(num_sites))
        else:
            c1, c2 = l1 // 2, l2 // 2
            srcs = (hc.site_index(c1, c2, 0), hc.site_index(c1, c2, 1))
        return pos, q_default, srcs

    if getattr(spec, "is_frustrated_2d_spin", False):
        fm2 = spec.to_frustrated_2d_model()
        vac = set(int(v) for v in (fm2.vacancy_sites or ()))
        act = [i for i in range(fm2.n_sites) if i not in vac]
        pos = np.asarray(fm2.site_positions[act], dtype=np.float64).reshape(num_sites, -1)
        l1_f = max(1, int(fm2.l1))
        l2_f = max(1, int(fm2.l2))
        if fam in ("triangular_2d", "kagome_2d"):
            a1 = np.array([1.0, 0.0], dtype=np.float64)
            a2 = np.array([0.5, 0.5 * math.sqrt(3.0)], dtype=np.float64)
            b_mat = 2.0 * math.pi * np.linalg.inv(np.vstack([a1, a2])).T
            b1_r, b2_r = b_mat[0], b_mat[1]
            n_cell_sites = 1 if fam == "triangular_2d" else 3
        else:
            # shastry_sutherland_2d: 2x2 square unit cell with 4 sites per cell
            b1_r = np.array([math.pi, 0.0], dtype=np.float64)
            b2_r = np.array([0.0, math.pi], dtype=np.float64)
            n_cell_sites = 4
        if (
            fam == "triangular_2d"
            and fm2.cluster_preset in ("bernu_12", "tilted_12", "bernu_21", "tilted_21")
        ) or (fam == "kagome_2d" and _cells_of_a_tilted_cluster(fm2.cluster_preset) is not None):
            # Tilted C_6-symmetric tori: enumerate exact reciprocal superlattice points
            # q = n1 G1 + n2 G2 modulo primitive reciprocal vectors (b1_r, b2_r).
            if _cells_of_a_tilted_cluster(fm2.cluster_preset) == 12:
                # T_1 = 2 a1 + 2 a2, T_2 = -2 a1 + 4 a2 (det = 12)
                t_int = np.array([[2, 2], [-2, 4]], dtype=np.float64)
            else:
                # T_1 = 4 a1 + 1 a2, T_2 = -1 a1 + 5 a2 (det = 21)
                t_int = np.array([[4, 1], [-1, 5]], dtype=np.float64)
            n_det_t = int(round(abs(float(np.linalg.det(t_int)))))
            t_cart = t_int @ np.vstack([a1, a2])  # rows T1, T2 in Cartesian coordinates
            g_cart = 2.0 * math.pi * np.linalg.inv(t_cart).T  # rows G1, G2: G_i . T_j = 2 pi delta_ij
            b_prim_inv = np.linalg.inv(np.vstack([b1_r, b2_r]))
            seen_q: Dict[Tuple[int, int], np.ndarray] = {}
            rng_lim = n_det_t
            for n1_i in range(-rng_lim, rng_lim + 1):
                for n2_i in range(-rng_lim, rng_lim + 1):
                    qv = float(n1_i) * g_cart[0] + float(n2_i) * g_cart[1]
                    frac = qv @ b_prim_inv
                    frac_mod = frac - np.floor(frac + 1.0e-9)
                    key = (int(round(frac_mod[0] * 1e6)), int(round(frac_mod[1] * 1e6)))
                    if key not in seen_q:
                        seen_q[key] = frac_mod[0] * b1_r + frac_mod[1] * b2_r
                        if len(seen_q) >= n_det_t:
                            break
                if len(seen_q) >= n_det_t:
                    break
            q_default = np.asarray(list(seen_q.values()), dtype=np.float64)
            q0_i = int(np.argmin(np.linalg.norm(q_default, axis=1)))
            if q0_i != 0:
                q_default[[0, q0_i]] = q_default[[q0_i, 0]]
        else:
            n1_q = l1_f if fm2.bc_x == "periodic" else max(l1_f, 4)
            n2_q = l2_f if fm2.bc_y == "periodic" else max(l2_f, 4)
            bz_mult = 2 if fam in ("kagome_2d", "shastry_sutherland_2d") else 1
            qs_list = [
                (float(m1) / float(n1_q)) * b1_r + (float(m2) / float(n2_q)) * b2_r
                for m1 in range(bz_mult * n1_q)
                for m2 in range(bz_mult * n2_q)
            ]
            q_default = np.asarray(qs_list, dtype=np.float64)
        if num_sites <= max(12, n_cell_sites * 2):
            srcs = tuple(range(num_sites))
        else:
            # Full central unit cell so sublattice-inequivalent sites are averaged uniformly
            center_xy = np.mean(pos, axis=0)
            dists = np.linalg.norm(pos - center_xy[None, :], axis=1)
            srcs = tuple(sorted(int(i) for i in np.argsort(dists)[:n_cell_sites]))
        return pos, q_default, srcs

    if fam == "hyperhoneycomb_3d":
        from .lab import KitaevHyperhoneycomb3D

        hh = KitaevHyperhoneycomb3D(int(spec.l1), int(spec.l2), int(spec.l3))
        vac_hh = {int(v) for v in (getattr(spec, "vacancy_sites", ()) or ())}
        if hasattr(hh, "positions") and hh.positions is not None:
            act_hh = [i for i in range(hh.P) if i not in vac_hh]
            pos = np.asarray(hh.positions, dtype=np.float64)[act_hh].reshape(num_sites, 3)
        else:
            # Canonical 4-site (10,3)b orthorhombic unit-cell coordinates
            l1_h, l2_h, l3_h = int(spec.l1), int(spec.l2), int(spec.l3)
            basis_4 = np.array(
                [[0.0, 0.0, 0.0], [0.5, 0.5, 0.25], [0.5, 0.5, 0.75], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            pts_h = []
            for x in range(l1_h):
                for y in range(l2_h):
                    for z in range(l3_h):
                        for s in range(4):
                            pts_h.append(np.array([2.0 * x, 2.0 * y, 2.0 * z]) + basis_4[s])
            pts_kept = [pts_h[i] for i in range(len(pts_h)) if i not in vac_hh]
            pos = np.asarray(pts_kept[:num_sites], dtype=np.float64).reshape(num_sites, 3)
        s3 = math.sqrt(3.0)
        a1_3d = np.array([s3, 0.0, 0.0], dtype=np.float64)
        a2_3d = np.array([0.0, s3, 0.0], dtype=np.float64)
        a3_3d = np.array([-0.5 * s3, -0.5 * s3, 3.0], dtype=np.float64)
        b_hh = 2.0 * math.pi * np.linalg.inv(np.vstack([a1_3d, a2_3d, a3_3d])).T
        l1_hh = max(1, int(spec.l1))
        l2_hh = max(1, int(spec.l2))
        l3_hh = max(1, int(spec.l3))
        q_default = np.asarray(
            [
                (float(m1) / float(l1_hh)) * b_hh[0]
                + (float(m2) / float(l2_hh)) * b_hh[1]
                + (float(m3) / float(l3_hh)) * b_hh[2]
                for m1 in range(l1_hh)
                for m2 in range(l2_hh)
                for m3 in range(l3_hh)
            ],
            dtype=np.float64,
        )
        srcs = tuple(range(num_sites)) if num_sites <= 8 else (0, 1, 2, 3)
        return pos, q_default, srcs

    if fam == "tj_lattice" or type(spec).__name__ == "TJLatticeModel":
        tjm = spec.to_tj_model() if hasattr(spec, "to_tj_model") else spec
        pos_full = np.asarray(tjm.positions, dtype=np.float64).reshape(num_sites, -1)
        complete = tjm.lattice  # with its removed sites: they do not change the wave vectors that fit
        lx, ly, nl = int(complete.lx), int(complete.ly), int(complete.n_layers)
        spans_tj = np.ptp(pos_full, axis=0) if pos_full.shape[0] > 1 else np.zeros(pos_full.shape[1], dtype=np.float64)
        has_z_tj = pos_full.shape[1] >= 3 and float(spans_tj[2]) > 1.0e-8 * float(np.max(spans_tj))
        has_y_tj = pos_full.shape[1] >= 2 and float(spans_tj[1]) > 1.0e-8 * float(np.max(spans_tj))
        if nl > 1 or has_z_tj:
            pos = pos_full[:, :3]
            qx = 2.0 * math.pi * np.arange(max(2, lx), dtype=np.float64) / float(max(2, lx))
            qy = 2.0 * math.pi * np.arange(max(2, ly), dtype=np.float64) / float(max(2, ly))
            qz = np.array([0.0, math.pi], dtype=np.float64)
            gx, gy, gz = np.meshgrid(qx, qy, qz, indexing="ij")
            q_default = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        elif ly > 1 or has_y_tj:
            pos = pos_full[:, :2]
            if ly > 1:
                qx = 2.0 * math.pi * np.arange(max(2, lx), dtype=np.float64) / float(max(2, lx))
                qy = 2.0 * math.pi * np.arange(max(2, ly), dtype=np.float64) / float(max(2, ly))
            else:
                qx = np.linspace(-math.pi, math.pi, 4, endpoint=False)
                qy = np.linspace(-math.pi, math.pi, 4, endpoint=False)
            gx, gy = np.meshgrid(qx, qy, indexing="ij")
            q_default = np.column_stack([gx.ravel(), gy.ravel()])
            q0_i = int(np.argmin(np.linalg.norm(q_default, axis=1)))
            if q0_i != 0:
                q_default[[0, q0_i]] = q_default[[q0_i, 0]]
        else:
            pos = pos_full[:, :1]
            nq = max(num_sites, 16) if str(complete.bc_x) != "periodic" else max(2, lx)
            q_1d = 2.0 * math.pi * np.arange(nq, dtype=np.float64) / float(nq)
            q_1d = np.where(q_1d > math.pi + 1.0e-12, q_1d - 2.0 * math.pi, q_1d)
            q_default = q_1d.reshape(nq, 1)
        srcs = tuple(range(num_sites)) if num_sites <= 8 else (num_sites // 2 - 1, num_sites // 2)
        return pos, q_default, srcs

    if fam in ("custom_spin_lattice", "custom_fermion_lattice") and getattr(spec, "site_positions", None):
        pos_raw = np.asarray(spec.site_positions, dtype=np.float64)
        vac = set(int(v) for v in (getattr(spec, "vacancy_sites", None) or ()))
        if vac and pos_raw.shape[0] > num_sites:
            pos_raw = np.asarray([pos_raw[i] for i in range(pos_raw.shape[0]) if i not in vac], dtype=np.float64)
        if num_sites == 2 * pos_raw.shape[0]:  # the two modes of each site of electrons with spin
            pos_raw = np.repeat(pos_raw, 2, axis=0)
        pos_d = pos_raw.reshape(num_sites, -1)
        if fam == "custom_spin_lattice" and getattr(spec, "optimize_1d_ordering", False) and not vac:
            try:
                g_ord = spec.to_spin_graph()
                m2o = getattr(g_ord, "mps_to_orig", None)
                if m2o is not None and len(m2o) == num_sites:
                    pos_d = pos_d[np.asarray(m2o, dtype=np.int64)]
            except Exception:
                pass
        s_dim = pos_d.shape[1]
        # Build symmetric reciprocal grid spanning [-pi, pi) across active spatial axes
        spans = np.ptp(pos_d, axis=0)
        q_axes = [
            np.linspace(-math.pi, math.pi, 4, endpoint=False) if float(spans[ax]) > 1.0e-8 * float(np.max(spans)) else np.array([0.0])
            for ax in range(s_dim)
        ]
        grids = np.meshgrid(*q_axes, indexing="ij")
        q_default = np.column_stack([g.reshape(-1) for g in grids])
        # Put q = 0 first so q_vectors[0] == 0 for Kubo sum rule!
        q0_i = int(np.argmin(np.linalg.norm(q_default, axis=1)))
        if q0_i != 0:
            q_default[[0, q0_i]] = q_default[[q0_i, 0]]
        srcs = tuple(range(num_sites)) if num_sites <= 6 else (num_sites // 2 - 1, num_sites // 2)
        return pos_d, q_default, srcs

    # 1D chains (accounting for optional vacancies)
    supported_1d = {
        "heisenberg_xyz_chain",
        "spin1_haldane_chain",
        "bose_hubbard_1d",
        "hubbard_1d",
        "tv_chain_1d",
        "kondo_lattice_1d",
        "periodic_anderson_1d",
        "anderson_impurity_1d",
        "local_multiplet",
        "custom_spin_lattice",
        "custom_fermion_lattice",
    }
    if fam is not None and fam not in supported_1d:
        raise ValueError(f"No site positions are known for family={fam!r}: momentum-resolved spin dynamics are not available for it.")
    if fam in ("custom_spin_lattice", "custom_fermion_lattice") and not getattr(spec, "site_positions", None):
        import warnings as _warnings

        _warnings.warn(
            f"{fam} has no site_positions; falling back to placeholder 1D coordinates [0, 1, ..., {num_sites - 1}] "
            "for momentum-space phases exp(i q . r).",
            UserWarning,
            stacklevel=3,
        )
    is_ring_1d = str(spec.bc_x) == "periodic"
    n_ring = num_sites
    if getattr(spec, "vacancy_sites", None):
        n_full = n_ring = int(spec.resolved_n_sites())  # the wave vectors of a ring are those of all its sites
        vac = set(int(v) for v in spec.vacancy_sites)
        coords = [float(i) for i in range(n_full) if i not in vac]
        if len(coords) == num_sites:
            pos = np.asarray(coords, dtype=np.float64).reshape(num_sites, 1)
        elif 2 * len(coords) == num_sites:
            pos = np.asarray([c for c in coords for _ in (0, 1)], dtype=np.float64).reshape(num_sites, 1)
        elif 2 * n_full == num_sites:
            pos = np.asarray([float(i) for i in range(n_full) for _ in (0, 1)], dtype=np.float64).reshape(num_sites, 1)
        else:
            pos = np.arange(num_sites, dtype=np.float64).reshape(num_sites, 1)
    else:
        pos = np.arange(num_sites, dtype=np.float64).reshape(num_sites, 1)

    nq = n_ring if (is_ring_1d and n_ring >= 4) else max(num_sites, 16)
    # Full 1D Brillouin zone [-pi, +pi) ordered starting at q = 0 so q_vectors[0] == 0!
    m_grid = np.arange(nq, dtype=np.float64)
    q_1d = (2.0 * math.pi * m_grid / float(nq))
    q_1d = np.where(q_1d > math.pi + 1.0e-12, q_1d - 2.0 * math.pi, q_1d)
    q_default = q_1d.reshape(nq, 1)

    if is_ring_1d and not (spec.is_spin1 and spec.vacancy_sites):
        srcs = (0,)
    elif num_sites <= 6:
        srcs = tuple(range(num_sites))
    else:
        if num_sites % 2 == 0:
            srcs = (num_sites // 2 - 1, num_sites // 2)
        else:
            srcs = (num_sites // 2,)
    return pos, q_default, srcs


def _resolve_component_indices(components: Sequence[str | int]) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
    axis_map = {"x": 0, "y": 1, "z": 2, "0": 0, "1": 1, "2": 2}
    names = ("x", "y", "z")
    out_names: List[str] = []
    out_idxs: List[int] = []
    for c in components:
        key = str(c).strip().lower()
        if key not in axis_map:
            raise ValueError(f"Unsupported spin/moment component {c!r}; expected subset of ('x', 'y', 'z').")
        ax = axis_map[key]
        if ax not in out_idxs:
            out_idxs.append(ax)
            out_names.append(names[ax])
    if not out_idxs:
        raise ValueError("components must contain at least one axis from ('x', 'y', 'z').")
    return tuple(out_names), tuple(out_idxs)


def _is_translation_invariant_cluster(spec: Any, num_sites: int) -> bool:
    """Return True iff the cluster is translation-invariant (no vacancies, periodic BCs, uniform graph)."""
    if getattr(spec, "vacancy_sites", None):
        return False
    if isinstance(spec, SpinModelSpec) and _spec_active_local_fields(spec) is not None:
        return False
    if abs(float(getattr(spec, "pinning_field", 0.0) or 0.0)) > 1.0e-12:
        return False
    fam = getattr(spec, "family", None)
    if fam in ("custom_spin_lattice", "custom_fermion_lattice", "ab_initio_material"):
        return False
    if fam == "tj_lattice" or type(spec).__name__ == "TJLatticeModel":
        # The model object knows the number of its layers and the potential of each site, in whatever way they were given. Its `bc_x` is
        # "custom" if it is a list of bonds or what is left of a lattice.
        model = spec.to_tj_model() if isinstance(spec, SpinModelSpec) else spec
        alike = model.n_layers == 1 and float(np.ptp(model.site_potentials)) <= 1.0e-12
        return alike and model.bc_x == "periodic" and (model.ly == 1 or model.bc_y == "periodic")
    bc_x = str(getattr(spec, "bc_x", "open")).strip().lower()
    bc_y = str(getattr(spec, "bc_y", "open")).strip().lower()
    if fam in ("jkgamma_j3", "kitaev_honeycomb", "kitaev_heisenberg", "triangular_2d", "kagome_2d", "shastry_sutherland_2d"):
        return _is_periodic(bc_x) and _is_periodic(bc_y)
    if fam == "hyperhoneycomb_3d":
        return True
    return _is_periodic(bc_x)


def _all_q_commensurate_with_periods(
    qs: np.ndarray,
    period_vecs: Sequence[np.ndarray],
    tol: float = 1.0e-5,
) -> bool:
    """Returns True iff every wave vector q in `qs` satisfies exp(i q . L) == 1 for all period vectors L."""
    if not period_vecs:
        return True
    q_arr = np.asarray(qs, dtype=np.float64)
    if q_arr.ndim == 1:
        q_arr = q_arr[:, None]
    if q_arr.size == 0:
        return True
    for pv in period_vecs:
        pv_a = np.asarray(pv, dtype=np.float64).reshape(-1)
        d_min = min(q_arr.shape[1], pv_a.size)
        if d_min <= 0:
            continue
        frac = (q_arr[:, :d_min] @ pv_a[:d_min]) / (2.0 * math.pi)
        if float(np.max(np.abs(frac - np.rint(frac)))) > tol:
            return False
    return True


def _resolve_source_sites(
    spec: Any,
    num_sites: int,
    source_sites: Sequence[int] | str,
    auto_srcs: Tuple[int, ...],
    *,
    warn_non_ti_subset: bool = True,
    q_vectors: np.ndarray | None = None,
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """
    Resolves `source_sites` into `(compact_srcs, reported_srcs)`.

    - On non-translation-invariant clusters (vacancies, open chains/cylinders, custom graphs)
      or when any requested `q_vectors` is not commensurate with the cluster's periodic boundary
      conditions, `source_sites="auto"` defaults to ALL active sites for accurate spectra.
    - Explicit integer `source_sites` on vacancy-diluted or `optimize_1d_ordering=True` models are
      interpreted in the original user site numbering, and `reported_srcs` preserves that numbering.
    """
    vac_set = set(int(v) for v in (getattr(spec, "vacancy_sites", None) or ()))
    if vac_set:
        fam_s = getattr(spec, "family", None)
        if getattr(spec, "is_frustrated_2d_spin", False) and hasattr(spec, "to_frustrated_2d_model"):
            n_orig = int(spec.to_frustrated_2d_model().n_sites)
        elif getattr(spec, "is_custom_spin_lattice", False):
            sp_pos = getattr(spec, "site_positions", None)
            n_orig = (
                len(sp_pos)
                if sp_pos
                else (int(spec.resolved_n_sites()) if hasattr(spec, "resolved_n_sites") else (num_sites + len(vac_set)))
            )
        elif fam_s in ("jkgamma_j3", "kitaev_honeycomb", "kitaev_heisenberg"):
            n_orig = 2 * int(spec.l1) * int(spec.l2)
        elif fam_s == "hyperhoneycomb_3d":
            n_orig = 4 * int(spec.l1) * int(spec.l2) * int(spec.l3)
        elif hasattr(spec, "resolved_n_sites"):
            n_orig = int(spec.resolved_n_sites())
        else:
            n_orig = num_sites + len(vac_set)
        active_orig = [i for i in range(n_orig) if i not in vac_set]
        if len(active_orig) != num_sites:
            n_cand = num_sites + len(vac_set)
            cand_orig = [i for i in range(n_cand) if i not in vac_set]
            if len(cand_orig) == num_sites:
                n_orig = n_cand
                active_orig = cand_orig
            else:
                n_orig = num_sites
                active_orig = list(range(num_sites))
        orig_to_compact = {orig: comp for comp, orig in enumerate(active_orig)}
    elif getattr(spec, "family", None) == "custom_spin_lattice" and getattr(spec, "optimize_1d_ordering", False):
        n_orig = num_sites
        active_orig = list(range(num_sites))
        try:
            g_ord = spec.to_spin_graph()
            m2o = getattr(g_ord, "mps_to_orig", None)
            if m2o is not None and len(m2o) == num_sites:
                active_orig = [int(x) for x in m2o]
        except Exception:
            pass
        orig_to_compact = {orig: comp for comp, orig in enumerate(active_orig)}
    else:
        n_orig = num_sites
        active_orig = list(range(num_sites))
        orig_to_compact = {i: i for i in range(num_sites)}

    is_ti = _is_translation_invariant_cluster(spec, num_sites)
    q_comm = True
    if is_ti and q_vectors is not None:
        q_arr_chk = np.asarray(q_vectors, dtype=np.float64)
        q_dim_chk = 1 if q_arr_chk.ndim == 1 else int(q_arr_chk.shape[1])
        p_vecs_chk = _get_cluster_period_vectors(spec, num_sites, q_dim_chk)
        q_comm = _all_q_commensurate_with_periods(q_arr_chk, p_vecs_chk)
    explicit_subset = False
    if isinstance(source_sites, str):
        s_low = source_sites.strip().lower()
        if s_low == "all":
            srcs_compact = tuple(range(num_sites))
        elif s_low in ("auto", "unit_cell"):
            srcs_compact = auto_srcs if (is_ti and q_comm) else tuple(range(num_sites))
        elif s_low == "center":
            srcs_compact = (num_sites // 2,)
            explicit_subset = not is_ti and len(srcs_compact) < num_sites
        else:
            raise ValueError(f"Unknown source_sites mode {source_sites!r}")
    else:
        raw_list = [int(s) for s in source_sites]
        if not raw_list:
            raise ValueError("source_sites must not be empty.")
        mapped: List[int] = []
        for s_orig in raw_list:
            if s_orig in vac_set:
                raise ValueError(
                    f"source_sites index {s_orig} is a vacancy site (vacancy_sites={sorted(vac_set)})."
                )
            if s_orig not in orig_to_compact:
                raise ValueError(f"source_sites index {s_orig} out of range [0, {n_orig}).")
            mapped.append(orig_to_compact[s_orig])
        srcs_compact = tuple(mapped)
        explicit_subset = not is_ti and len(set(srcs_compact)) < num_sites

    reported_srcs = tuple(active_orig[c] for c in srcs_compact)
    if explicit_subset and warn_non_ti_subset:
        import warnings as _warnings

        _warnings.warn(
            f"Using a proper subset of source_sites={reported_srcs} on a non-translation-invariant "
            f"cluster ({num_sites} active sites): S(q, omega) reflects the source-site-averaged "
            "correlator rather than the full cluster average and may clip negative local spectral weight.",
            UserWarning,
            stacklevel=3,
        )
    return srcs_compact, reported_srcs


def _rotation_to_spin_axes(spec: Any) -> np.ndarray | None:
    """
    Rotation from the axes of the positions and wave vectors to the spin axes, None where they are the same. The spins of the Kitaev models have
    the cubic axes of their octahedra, and every bond is perpendicular to the axis that it is named after.

    On the hyperhoneycomb lattice this is exact for the z bonds only: its ideal positions have chains at right angles, those between regular
    octahedra meet at arccos(1/3) = 70.5 degrees. The x and y bonds deviate from it by 4.6 degrees.
    """
    fam = getattr(spec, "family", None)
    if fam in ("jkgamma_j3", "kitaev_honeycomb", "kitaev_heisenberg"):
        return CRYST_TO_CUBIC_MATRIX.copy()
    if fam == "hyperhoneycomb_3d":
        a, c = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0), np.array([0.0, 0.0, 1.0])
        return np.array([(a + c) / math.sqrt(2.0), (c - a) / math.sqrt(2.0), np.cross(a, c)])
    return None


class _Lattice(NamedTuple):
    """Where the lattice of a cluster ends and where it repeats itself, in the coordinates of its site positions."""

    sites: int  # removed ones included
    spans: np.ndarray | None = None  # one row for each direction: the vector from an end of the lattice to the other; None if they are not known
    periodic: Tuple[bool, ...] = ()  # whether the lattice repeats itself after this vector
    remark: str = ""  # what the user should know about the periods of a lattice with own positions
    positions: np.ndarray | None = None  # those of all sites, removed ones included, of a lattice with own positions
    cell: np.ndarray | None = None  # one row for each direction: the translations that keep every bond are sums of these; None if not known

    @property
    def periods(self) -> List[np.ndarray]:
        return [] if self.spans is None else [v.copy() for v, wraps in zip(self.spans, self.periodic) if wraps]


def _is_periodic(boundary: Any) -> bool:
    return str(boundary).strip().lower() in ("periodic", "pbc", "ring", "torus")


def _lattice_of(spec: Any, num_sites: int, spatial_dim: int, q_vectors: np.ndarray | None = None) -> _Lattice:
    """
    The lattice of a model. Lattices with own site positions have the periods of `metadata["unit_cell_info"]` (`CrystalSpinGraph.from_unit_cell`)
    or `metadata["periodic_vectors"]` (an empty list: none). Without these a ring of equal distances shows its period, and any other lattice may
    have that for which `q_vectors` (only those that the user gave) is a complete mesh.
    """
    fam = getattr(spec, "family", None)
    sites = int(spec.resolved_n_sites()) if isinstance(spec, SpinModelSpec) else num_sites
    wraps = [_is_periodic(getattr(spec, key, "open")) for key in ("bc_x", "bc_y")]
    counts = [int(getattr(spec, key, 1) or 1) for key in ("l1", "l2")]
    s3 = math.sqrt(3.0)
    if fam in ("jkgamma_j3", "kitaev_honeycomb", "kitaev_heisenberg"):
        cells = [JKGammaJ3Honeycomb.A1_VEC, JKGammaJ3Honeycomb.A2_VEC]
    elif fam in ("triangular_2d", "kagome_2d"):
        cells = [np.array([1.0, 0.0]), np.array([0.5, 0.5 * s3])]
        tilted = {12: [[2, 2], [-2, 4]], 21: [[4, 1], [-1, 5]]}.get(_cells_of_a_tilted_cluster(getattr(spec, "cluster_preset", None)))
        if tilted is not None:
            return _Lattice(sites, np.array(tilted) @ np.array(cells), (True, True), cell=np.array(cells))
    elif fam == "shastry_sutherland_2d":
        cells = [np.array([2.0, 0.0]), np.array([0.0, 2.0])]
    elif fam == "hyperhoneycomb_3d":
        cells = [np.array([s3, 0.0, 0.0]), np.array([0.0, s3, 0.0]), np.array([-0.5 * s3, -0.5 * s3, 3.0])]
        wraps, counts = [True] * 3, [int(spec.l1), int(spec.l2), int(spec.l3)]
    elif fam == "tj_lattice" or type(spec).__name__ == "TJLatticeModel":
        model = spec.to_tj_model() if isinstance(spec, SpinModelSpec) else spec
        complete = model._complete_lattice or model  # with its removed sites
        counts, sites = [int(complete.lx), int(complete.ly)], int(complete.n_sites)
        wraps = [_is_periodic(complete.bc_x), _is_periodic(complete.bc_y) and counts[1] > 1]  # one row does not repeat itself
        steps = [np.diff(np.reshape(complete.positions, (*counts, -1, 3)), axis=k).reshape(-1, 3)[:, :spatial_dim] for k in (0, 1)]
        if complete.custom_mode or any(len(x) and float(np.max(np.ptp(x, axis=0))) > 1.0e-6 * float(np.max(np.abs(x))) for x in steps):
            positions = np.asarray(complete.positions, dtype=np.float64)[:, :spatial_dim]
            return _lattice_of_own_positions(spec, positions, _strengths_of_own_bonds(complete), q_vectors)
        cells = [x[0] if len(x) else unit for x, unit in zip(steps, np.eye(spatial_dim))]
    elif fam in ("heisenberg_xyz_chain", "spin1_haldane_chain"):
        cells, counts = [np.eye(spatial_dim)[0]], [sites]
    elif fam in ("custom_spin_lattice", "multilevel_cef"):
        raw = getattr(spec, "site_positions", None)
        positions = np.asarray(np.arange(sites) if raw is None else raw, dtype=np.float64).reshape(sites, -1)
        return _lattice_of_own_positions(spec, positions, _strengths_of_own_bonds(spec), q_vectors)
    else:
        return _Lattice(sites)
    return _Lattice(sites, np.array([float(n) * cell for cell, n in zip(cells, counts)]), tuple(wraps[: len(cells)]), cell=np.array(cells))


def _cells_of_a_tilted_cluster(preset: str | None) -> int | None:
    from .plateaus import KAGOME_36_PRESETS

    return {"bernu_12": 12, "tilted_12": 12, "bernu_21": 21, "tilted_21": 21, **{name: 12 for name in KAGOME_36_PRESETS}}.get(preset)


def _lattice_of_own_positions(
    spec: Any, positions: np.ndarray, bonds: Sequence[Tuple[int, int, float]], q_vectors: np.ndarray | None
) -> _Lattice:
    sites = len(positions)

    def with_columns(vectors: Any) -> np.ndarray:
        return np.array([np.pad(np.ravel(v), (0, 3))[: positions.shape[1]] for v in vectors], dtype=np.float64)

    notes = getattr(spec, "metadata", getattr(spec, "spec_metadata", None))
    notes = notes if isinstance(notes, Mapping) else {}
    unit = notes.get("unit_cell_info")
    if isinstance(unit, Mapping) and all(key in unit for key in ("bravais_vectors", "shape", "bc")):
        lengths = np.asarray(unit["shape"], dtype=np.float64)[:, None]
        cell = with_columns(unit["bravais_vectors"])
        return _Lattice(sites, cell * lengths, tuple(_is_periodic(b) for b in unit["bc"]), positions=positions, cell=cell)
    ends, inner_lengths, weaker = _bonds_that_join_ends(positions, bonds)
    if notes.get("periodic_vectors") is not None:
        spans = _read_periods(notes["periodic_vectors"], positions)
        return _Lattice(sites, spans, (True,) * len(spans), _doubt_about_periods(spans, positions, ends), positions)
    said = getattr(spec, "boundary", None)
    if not len(ends) or (said is not None and "periodic" not in _boundary_parts(said).values()):  # the user says that the ends are free
        return _Lattice(sites, positions=positions)
    along = ends[0] / np.linalg.norm(ends[0])
    x = np.sort(positions @ along)
    beside = positions - positions[0] - np.outer((positions - positions[0]) @ along, along)
    if float(np.ptp(np.diff(x))) < 1.0e-6 * float(np.ptp(x)) and float(np.max(np.abs(beside))) < 1.0e-6 * float(np.ptp(x)):
        remark = (
            "A bond joins the ends of this row of sites, which is taken as a ring, although this bond is weaker than all others between "
            "neighbours. An empty list as metadata['periodic_vectors'] says that the ends are free."
        )
        ring = with_columns([(np.ptp(x) + x[1] - x[0]) * along])  # of equal distances
        return _Lattice(sites, ring, (True,), remark if weaker else "", positions)
    spans = np.zeros((0, positions.shape[1])) if q_vectors is None else _periods_of_a_mesh(q_vectors, positions.shape[1])
    if len(spans):
        nearest, shortest = _distances_of_copies(positions, spans)
        # With the right periods a bond between two ends is as short as one inside.
        short = _lengths_to_the_nearest_copy(ends, spans)
        as_inside = np.min(np.abs(short[:, None] / inner_lengths - 1.0), axis=1) < 0.05
        if nearest > 0.5 * shortest and bool(np.all(as_inside & (short < 0.7 * np.linalg.norm(ends, axis=1)))):
            return _Lattice(sites, with_columns(spans), (True,) * len(spans), positions=positions)
    remark = (
        "Bonds seem to join the ends of this cluster, and its periods are not known. The rate of the sensor is that of a cluster with free ends. "
        "If they lead to the next copies of the cluster, give its periods as metadata['periodic_vectors'] (in the units of the site positions; an "
        "empty list says that the ends are free), or the complete mesh of its wave vectors as q_vectors."
    )
    return _Lattice(sites, remark=remark, positions=positions)


def _short_periods(periods: np.ndarray) -> np.ndarray:
    """Periods (one in each row) that are sums of the given ones and make the same lattice: none gets shorter if another one is added to it."""
    short = np.array(periods, dtype=np.float64)
    for _ in range(100):
        before = short.copy()
        for i, j in np.ndindex(len(short), len(short)):
            if i != j:
                short[i] -= np.rint(float(short[i] @ short[j]) / float(short[j] @ short[j])) * short[j]
        if np.array_equal(short, before):
            break
    return short


def _lengths_to_the_nearest_copy(steps: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Length of each step between two sites of a cluster, or of a shorter one that differs from it by periods (one in each row)."""
    periods = _short_periods(periods)
    near = steps - np.rint(steps @ np.linalg.pinv(periods)) @ periods
    around = (np.array(list(np.ndindex(*(3,) * len(periods)))) - 1) @ periods
    return np.min(np.linalg.norm(near[:, None] - around[None], axis=2), axis=1)


def _bonds_to_the_nearest_copies(
    bonds: Sequence[Sequence[Any]], positions: np.ndarray, periods: np.ndarray
) -> List[Tuple[int, int, np.ndarray, np.ndarray]]:
    """
    Bonds `(u, v, J, step)` with their displacements from `u` to `v`, from bonds `(u, v, J, ...)` that only name two sites of a cluster. Each leads
    to the nearest copy of `v` by the periods (one in each row), and is shared equally between copies that are equally near.
    """
    if len(periods):
        periods = _short_periods(periods)
        inverse, around = np.linalg.pinv(periods), (np.array(list(np.ndindex(*(5,) * len(periods)))) - 2) @ periods
    found: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
    for bond in bonds:
        u, v, j_mat = int(bond[0]), int(bond[1]), np.asarray(bond[2], dtype=np.float64)
        step = positions[v] - positions[u]
        copies = step - np.rint(step @ inverse) @ periods + around if len(periods) else step[None, :]
        lengths = np.linalg.norm(copies, axis=1)
        near = copies[lengths <= (1.0 + 1.0e-3) * np.min(lengths) + 1.0e-9 * np.max(lengths)]  # also if the positions are given with few digits
        found += [(u, v, j_mat / len(near), copy) for copy in near]
    return found


def _periods_in_space(spec: Any) -> Tuple[np.ndarray, bool, str]:
    """
    The periods of a custom spin lattice, one in each row with three components, whether its bonds show that there are others, and a question to the
    user if the periods do not seem to fit the site positions. Sites in a plane or in a row can have a period across it, which no site position shows.
    """
    sites = int(spec.resolved_n_sites())
    raw = np.asarray(np.arange(sites) if spec.site_positions is None else spec.site_positions, dtype=np.float64).reshape(sites, -1)
    lattice = _lattice_of_own_positions(spec, np.pad(raw, ((0, 0), (0, 3)))[:, :3], _strengths_of_own_bonds(spec), None)
    notes = spec.metadata if isinstance(spec.metadata, Mapping) else {}
    said_to_be_periodic = spec.boundary is not None and "periodic" in _boundary_parts(spec.boundary).values()
    said_to_be_periodic = said_to_be_periodic or bool(notes.get("has_periodic_wrap_multiedges", False))
    periods, columns = np.array(lattice.periods, dtype=np.float64).reshape(-1, 3), raw.shape[1]
    counts = np.abs(periods) > 1.0e-9 * float(np.max(np.abs(periods), initial=0.0))
    if np.any(np.any(counts[:, :columns], axis=1) & np.any(counts[:, columns:], axis=1)):
        raise ValueError(
            f"metadata['periodic_vectors'] has components that the site positions (with {columns}) do not have, got {periods.tolist()}."
        )
    known = lattice.spans is not None
    return periods, not known and (bool(lattice.remark) or said_to_be_periodic), lattice.remark if known else ""


def _smallest_distance(positions: np.ndarray, places: np.ndarray, copies: np.ndarray, sites: np.ndarray, known: float) -> float:
    """
    The smallest distance between one of the `places` (of all sites) and one of the `copies` (of the `sites`), or the `known` one if none is smaller.
    Sites with one and the same position (several spins at one place) are not compared. Only places in neighbouring cubes are.
    """
    corner = np.min(copies, axis=0) - known
    cubes, own = (np.floor((x - corner) / known).astype(np.int64) for x in (copies, places))  # with edges as long as the known distance
    number = np.append(1, np.cumprod(np.maximum(np.max(cubes, axis=0), np.max(own, axis=0))[:-1] + 2))
    order = np.argsort(cubes @ number)
    filled, smallest = (cubes @ number)[order], known
    for step in np.ndindex(*(3,) * len(corner)):
        wanted = (own + np.array(step) - 1) @ number
        first = np.searchsorted(filled, wanted)
        count = np.searchsorted(filled, wanted, side="right") - first
        place, copy = np.repeat(np.arange(len(places)), count), order[np.repeat(first - np.cumsum(count) + count, count) + np.arange(np.sum(count))]
        others = np.linalg.norm(positions[sites[copy]] - positions[place], axis=1) > 1.0e-9 * known
        smallest = float(np.min(np.linalg.norm(copies[copy] - places[place], axis=1)[others], initial=smallest))
    return smallest


def _distances_of_copies(positions: np.ndarray, periods: np.ndarray) -> Tuple[float, float]:
    """The smallest distance between two places of a cluster and its copies by the periods, and that between two places of the cluster itself."""
    some = positions[:: max(1, len(positions) // 30)]
    lengths = np.linalg.norm(some[:, None] - positions[None], axis=2)
    shortest = float(np.min(lengths[lengths > 1.0e-9 * np.max(lengths, initial=0.0)], initial=math.inf))
    if math.isfinite(shortest):
        shortest = _smallest_distance(positions, positions, positions, np.arange(len(positions)), shortest)
    if not len(periods):
        return shortest, shortest
    periods = _short_periods(periods)
    inverse = np.linalg.pinv(periods)
    around = (np.array(list(np.ndindex(*(5,) * len(periods)))) - 2) @ periods
    nearest = min(shortest, float(np.min(np.linalg.norm(around, axis=1)[np.any(around != 0.0, axis=1)])))
    home = positions - np.floor(positions @ inverse) @ periods
    reach = nearest * np.linalg.norm(inverse, axis=0) + 1.0e-9  # of a neighbour beyond the first cell, in periods
    moves = np.array(list(np.ndindex(*(2 * int(x) + 3 for x in reach)))) - np.array([int(x) + 1 for x in reach])
    copies = (home[:, None] + (moves @ periods)[None]).reshape(-1, positions.shape[1])
    near = np.flatnonzero(np.all(np.abs(copies @ inverse - 0.5) <= 0.5 + reach, axis=1))
    return _smallest_distance(positions, home, copies[near], near // len(moves), nearest), shortest


def _read_periods(vectors: Any, positions: np.ndarray, key: str = "periodic_vectors") -> np.ndarray:
    """The periods that a user gives for a cluster with own site positions, one in each row, with the columns of these. Impossible ones are refused."""
    name, columns = f"metadata[{key!r}]", positions.shape[1]
    rows = [np.ravel(np.asarray(v, dtype=np.float64)) for v in vectors]
    spans = np.array([np.pad(row, (0, max(0, 3 - row.size))) for row in rows if row.size <= 3]).reshape(-1, 3)
    size = float(np.max(np.abs(spans), initial=0.0))
    if len(spans) < len(rows) or not math.isfinite(size) or (len(spans) and np.linalg.matrix_rank(spans, tol=1.0e-9 * size) < len(spans)):
        raise ValueError(f"{name} must be independent vectors with one to three finite components, none of them zero, got {[row.tolist() for row in rows]}.")
    if np.any(np.abs(spans[:, columns:]) > 1.0e-9 * size):
        raise ValueError(f"{name} has components that the site positions (with {columns}) do not have, got {[row.tolist() for row in rows]}.")
    spans = spans[:, :columns]
    if len(spans):
        nearest, shortest = _distances_of_copies(positions, spans)
        if nearest < 1.0e-6 * min(shortest, size):
            raise ValueError(f"{name}: with these periods two sites of the cluster have the same place. Are they in the units of the site positions?")
    return spans


def _doubt_about_periods(periods: np.ndarray, positions: np.ndarray, ends: np.ndarray) -> str:
    """A question to the user if the given periods make sites lie side by side, or leave the bonds between the `ends` of the cluster long."""
    if not len(periods):
        return ""
    nearest, shortest = _distances_of_copies(positions, periods)
    long = int(np.sum(_lengths_to_the_nearest_copy(ends, periods) > 0.99 * np.linalg.norm(ends, axis=1))) if len(ends) else 0
    if nearest < 0.5 * shortest:
        seen = f"copies of its sites are only {nearest:.3g} apart, those in the cluster at least {shortest:.3g}"
    elif long:
        seen = f"{long} of its bonds are as long as the cluster and do not lead to a nearer copy"
    else:
        return ""
    return (
        f"With the periods of this cluster in metadata['periodic_vectors'] {seen}. Are they in the units of the site positions? "
        "(They can be right if the sites are written in different copies of the cluster.)"
    )


def _strengths_of_own_bonds(spec: Any) -> List[Tuple[int, int, float]]:
    """The bonds `(site, site, strength)` of a lattice with own positions, of a lattice of ions, or of a t-J model."""
    if hasattr(spec, "bond_exchange_ops_meV"):
        size = {name: float(np.ptp(np.linalg.eigvalsh(op))) for name, op in spec.bond_exchange_ops_meV.items()}
        return [(u, v, size[name]) for u, v, name in spec.bonds]
    if hasattr(spec, "hop_bonds"):
        largest: Dict[Tuple[int, int], float] = {}
        for u, v, x in (*spec.hop_bonds, *spec.exchange_bonds):
            largest[(u, v)] = max(largest.get((u, v), 0.0), abs(float(x)))
        return [(u, v, x) for (u, v), x in largest.items()]
    from .lattice_graph import parse_spin_bond_entry

    return [(int(u), int(v), float(np.linalg.norm(j))) for u, v, j, _ in map(parse_spin_bond_entry, getattr(spec, "custom_bonds", None) or ())]


def _bonds_shortened_by_periods(positions: np.ndarray, steps: Sequence[np.ndarray], kinds: Sequence[float]) -> List[bool]:
    """
    Which of these displacements of bonds are longer than others of the same kind, if periods make each of them as short: translations that bring no
    site near another one, every one for two bonds or more. None if there are no such periods.
    """
    bonds, (different, kind_of) = np.asarray(steps), np.unique(kinds, return_inverse=True)
    lengths = np.linalg.norm(bonds, axis=1)
    shortest = np.full(len(different), np.inf)  # of each kind
    np.minimum.at(shortest, kind_of, lengths)
    usual = shortest[kind_of]
    longer = lengths > 1.25 * usual
    left, periods = np.flatnonzero(longer), np.zeros((0, positions.shape[1]))
    if not len(left):
        return [False] * len(bonds)
    apart = 0.9 * min(float(np.min(lengths)), _distances_of_copies(positions, periods)[1])
    while len(left) and len(periods) < positions.shape[1]:
        alike = bonds[(kind_of == kind_of[left[0]]) & ~longer]
        most, best = np.zeros(len(left), dtype=bool), None
        for period in np.unique(np.round((np.concatenate((alike, -alike)) - bonds[left[0]]) / apart, 9), axis=0) * apart:
            moved = np.minimum(*(np.linalg.norm(bonds[left] + sign * period, axis=1) for sign in (1.0, -1.0)))
            shortened, together = moved < 1.25 * usual[left], np.vstack((periods, period))
            if np.sum(shortened) > max(1, np.sum(most)) and np.linalg.svd(together, compute_uv=False)[-1] > 1.0e-3 * apart:
                if _distances_of_copies(positions, together)[0] >= apart:
                    most, best = shortened, together
        if best is None:
            break
        left, periods = left[~most], best
    return [bool(x) and not len(left) for x in longer]


def _bonds_that_join_ends(positions: np.ndarray, bonds: Sequence[Tuple[int, int, float]]) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Displacements of the bonds that join two ends of a cluster, one in each row, the lengths of the others, and whether the first ones are all
    weaker than every other bond between neighbours. Such a bond is as long as the cluster or as its own row of sites, longer than others, and
    about as strong as the others or as the weakest of those that hold the cluster together (pairs of spins in a ring). Of three sites in a row
    the first and the last can also have a weaker coupling of their own. In small crystals (2 x 2 x 2 cells of an fcc lattice) no bond is so long,
    but where all sites are alike and some bonds are longer than others of the same strength, these lead to copies of the cluster. So they do if
    periods make them as short as the others (strips of a honeycomb lattice, whose rows are not straight).
    """
    steps = [(u, positions[v] - positions[u], strength) for u, v, strength in bonds if strength > 1.0e-12]
    nothing = 1.0e-9 * float(np.max([np.linalg.norm(step) for _, step, _ in steps], initial=0.0))
    steps = [(u, step, float(np.linalg.norm(step)), strength) for u, step, strength in steps if np.linalg.norm(step) > nothing]
    shortest = float(np.min([length for _, _, length, _ in steps])) if steps else 0.0
    typical = float(np.median([strength for _, _, length, strength in steps if length <= 1.25 * shortest])) if steps else 0.0
    least = (1.0 - 1.0e-6) * typical
    if len(positions) > 3:
        group, weakest = np.arange(len(positions)), typical
        for u, v, strength in sorted(bonds, key=lambda bond: -bond[2]):
            if strength > 1.0e-12 and group[u] != group[v]:
                group[group == group[v]], weakest = group[u], strength
        least = min(0.5 * typical, (1.0 - 1.0e-6) * weakest)
    ends, others, strongest = [], [], 0.0
    for u, step, length, strength in steps:
        is_end = length >= 1.8 * shortest and strength >= least
        if is_end:
            along = (positions - positions[u]) @ step / length
            row = np.sort(along[np.linalg.norm(positions - positions[u] - np.outer(along, step / length), axis=1) < 0.1 * shortest])
            whole_row = len(row) > 2 and row[0] > -0.1 * shortest and row[-1] < length + 0.1 * shortest
            is_end = whole_row or length >= 0.9 * float(np.ptp(along))
        (ends if is_end else others).append(step)
        strongest = max(strongest, strength) if is_end else strongest
    if steps and not ends and len(positions) > 4:
        at_a_site: List[List[float]] = [[] for _ in positions]
        for u, v, strength in bonds:
            for k in {u, v} if strength > 1.0e-12 else ():
                at_a_site[k].append(round(strength / typical, 6))
        if all(sorted(x) == sorted(at_a_site[0]) for x in at_a_site):
            longer = [length > 1.25 * shortest and strength >= (1.0 - 1.0e-6) * typical for _, _, length, strength in steps]
        else:
            longer = _bonds_shortened_by_periods(positions, [step for _, step, _, _ in steps], [round(strength / typical, 6) for *_, strength in steps])
        ends, others = ([step for (_, step, _, _), is_long in zip(steps, longer) if is_long == x] for x in (True, False))
    weaker = 0.0 < strongest < (1.0 - 1.0e-6) * min((strength for _, _, length, strength in steps if length <= 1.25 * shortest), default=0.0)
    return np.array(ends).reshape(-1, positions.shape[1]), np.array([np.linalg.norm(x) for x in others]), weaker


def _periods_of_a_mesh(q_vectors: np.ndarray, spatial_dim: int) -> np.ndarray:
    """The translations in the plane (or along the chain) for which a list of wave vectors is a uniform mesh, one in each row."""
    from .resonance import _infer_2d_lattice_basis

    none = np.zeros((0, spatial_dim))
    qs = np.asarray(q_vectors, dtype=np.float64)[:, :2]
    size = float(np.max(np.abs(qs), initial=0.0)) or 1.0
    qs = np.unique(np.round(qs / size, 9), axis=0) * size
    steps = qs - qs[0]
    lengths = np.linalg.norm(steps, axis=1)
    if len(qs) < 2:
        return none
    along = steps[int(np.argmax(lengths))] / np.max(lengths)
    if float(np.max(np.abs(steps - np.outer(steps @ along, along)))) < 1.0e-6 * np.max(lengths):  # on one line
        x = np.sort(steps @ along)
        number = np.round((x - x[0]) / np.min(np.diff(x)))
        step = float(np.polyfit(number, x, 1)[0])
        if np.max(np.abs((x - np.mean(x)) / step - (number - np.mean(number)))) > 2.5e-2:
            return none
        periods = (2.0 * math.pi / step) * along[None, :]
    else:
        try:
            basis = _infer_2d_lattice_basis(qs)
        except ValueError:  # no uniform mesh
            return none
        if basis is None:
            return none
        periods = 2.0 * math.pi * np.linalg.inv(np.array(basis[:2])).T
    return np.pad(periods, ((0, 0), (0, max(0, spatial_dim - periods.shape[1]))))[:, :spatial_dim]


def _get_cluster_period_vectors(spec: Any, num_sites: int, spatial_dim: int) -> List[np.ndarray]:
    """Translations that map the periodic cluster onto itself, one for each periodic direction, in the coordinates of its site positions."""
    return _lattice_of(spec, num_sites, spatial_dim).periods


def _match_hyperfine_bonds_to_sites(
    pos: np.ndarray,
    s0: int,
    bonds_list: Sequence[Tuple[Sequence[float], Any]],
    period_vecs: Sequence[np.ndarray],
    g_spin_mat: np.ndarray | None = None,
    *,
    near: float,
    require_all_bonds: bool = False,
) -> Tuple[float, List[Tuple[int, np.ndarray]]]:
    """
    Maps real-space hyperfine bonds `(delta_k, A_k)` anchored at site `s0` to active site indices
    `(j_k, A_k_eff)` using exact Cartesian + periodic-image matching, and says how far the sites are from the ends of the bonds at most.
    Places closer than `near` are the same one. A bond to a place with several spins couples the nucleus to each of them.
    """
    s_dim = pos.shape[1]
    r0 = pos[int(s0)]
    periods = np.array([np.pad(np.ravel(v), (0, 3))[:s_dim] for v in period_vecs], dtype=np.float64).reshape(-1, s_dim)

    matched: Dict[int, np.ndarray] = {}
    all_matched, misfit = True, 0.0
    for delta_raw, a_raw in bonds_list:
        d_vec = np.asarray(delta_raw, dtype=np.float64).reshape(-1)
        if d_vec.size > s_dim:
            if float(np.linalg.norm(d_vec[s_dim:])) > 1.0e-2 * near:
                all_matched = False
                continue
            d_use = d_vec[:s_dim]
        elif d_vec.size < s_dim:
            d_use = np.pad(d_vec, (0, s_dim - d_vec.size))
        else:
            d_use = d_vec
        if isinstance(a_raw, (int, float)):
            a_mat = float(a_raw) * np.eye(3, dtype=np.float64)
        else:
            arr = np.asarray(a_raw, dtype=np.float64)
            a_mat = np.diag(arr) if arr.shape == (3,) else arr.reshape(3, 3)
        if g_spin_mat is not None:
            a_mat = a_mat @ g_spin_mat

        away = _lengths_to_the_nearest_copy(pos - (r0 + d_use), periods)
        at_its_end = np.flatnonzero(away < near).tolist()
        for j in at_its_end:
            matched[j] = matched[j] + a_mat if j in matched else a_mat.copy()
        all_matched = all_matched and bool(at_its_end)
        misfit = max(misfit, float(np.min(away))) if at_its_end else misfit
    if require_all_bonds and not all_matched:
        return math.inf, []
    return misfit, sorted(matched.items(), key=lambda kv: kv[0])


def _last_digit(numbers: np.ndarray, length: float) -> float:
    """The largest power of ten, up to `length`, of which all `numbers` are whole multiples. 0 if they have more than seven digits behind that of `length`."""
    values = np.asarray(numbers, dtype=np.float64) / length
    first = math.floor(math.log10(length))
    for digit in (10.0 ** (first - k) / length for k in range(8)):
        if np.all(np.abs(values / digit - np.rint(values / digit)) < 1.0e-3):
            return digit * length
    return 0.0


def _resolve_hyperfine_site_clusters(
    pos: np.ndarray,
    source_sites: Sequence[int],
    num_sites: int,
    hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]],
    period_vecs: Sequence[np.ndarray],
    g_spin_mat: np.ndarray | None = None,
    *,
    explicit_source_sites: bool = False,
) -> List[List[Tuple[int, np.ndarray]]]:
    """
    Resolves real-space hyperfine bond clusters `[(site_j, A_eff), ...]` for each nuclear anchor:
      1. Empty `hyperfine_bonds` -> `[[]]` (explicit zero hyperfine coupling).
      2. Spin-site-anchored (`delta_k = r_{spin, k} - r_{spin, s0}`): all bonds match for every `s0`.
      3. Explicitly requested on-site nucleus (`explicit_source_sites=True` with an on-site `delta=0`
         bond) at a boundary or next to a vacancy: keeps all existing coupled neighbors of each `s0`
         instead of silently averaging other interior sites.
      4. Ligand/interstitial-anchored (`delta_k = r_{spin, k} - r_{ligand}`): subtracts `delta_0` in
         full coordinates so out-of-plane ligand offsets cancel identically and collects every site
         `j0` where all relative bonds match active spin sites.
      5. Refuses bonds that fit at no place of the cluster, and bonds to different places that are all at one site (in another unit of length).
    The bonds fit at a place if they lead to sites within 5 % of the shortest distance of two sites. If they fit better at other places, by more than 0.1 %
    or the error of positions with few digits (three units of the last one, at most 1 %), only these count: between two sites at the other distance of a lattice
    with two slightly different ones there is another nucleus. A warning says so, also if the digits do not tell one from the other. A place with several spins
    (an ion made of them) has one nucleus.
    """
    import warnings as _warnings

    bonds_seq = list(hyperfine_bonds)
    if len(bonds_seq) == 0:
        return [[]]

    periods = np.array([np.pad(np.ravel(v), (0, 3))[: pos.shape[1]] for v in period_vecs], dtype=np.float64).reshape(-1, pos.shape[1])
    shortest = _distances_of_copies(pos, periods)[0]
    if not math.isfinite(shortest):  # one place only
        shortest = float(np.max([np.linalg.norm(np.ravel(d_k)) for d_k, _ in bonds_seq])) or 1.0
    near = 0.05 * shortest  # closer places are the same one, in any unit of length and also if they are given with few digits
    ends = np.array([np.pad(np.ravel(d_k), (0, 3))[:3] for d_k, _ in bonds_seq], dtype=np.float64)
    if 1.0e-12 * shortest < float(np.max(np.linalg.norm(ends - ends[0], axis=1))) < near:
        raise ValueError(
            f"The hyperfine_bonds lead to different places that are closer than {near:.3g}, 1/20 of the shortest distance of two sites. "
            "Their displacements are in the units of the site positions."
        )

    def one_at_each_place(sites: Sequence[int]) -> List[int]:
        places = pos[list(sites)]
        return [int(site) for k, site in enumerate(sites) if not np.any(np.linalg.norm(places[:k] - places[k], axis=1) < near)]

    def nuclei(sites: Sequence[int], bonds: Sequence[Tuple[Any, Any]], all_bonds: bool = True) -> List[Tuple[float, List[Tuple[int, np.ndarray]]]]:
        return [_match_hyperfine_bonds_to_sites(pos, s, bonds, period_vecs, g_spin_mat=g_spin_mat, near=near, require_all_bonds=all_bonds) for s in sites]

    everywhere, source_sites = one_at_each_place(range(int(num_sites))), one_at_each_place(source_sites)
    at_sources = nuclei(source_sites, bonds_seq)
    if at_sources and all(found for _, found in at_sources):
        best = min(misfit for misfit, _ in nuclei(everywhere, bonds_seq))
        if max(misfit for misfit, _ in at_sources) < best + (1.0e-2 if explicit_source_sites else 1.0e-3) * shortest:
            return [found for _, found in at_sources]

    has_onsite_bond = any(
        float(np.linalg.norm(np.asarray(d_k, dtype=np.float64).reshape(-1))) <= 1.0e-4 * near
        for d_k, _ in bonds_seq
    )
    if explicit_source_sites and has_onsite_bond and len(source_sites) > 0:
        partial = [(misfit, found) for misfit, found in nuclei(source_sites, bonds_seq, all_bonds=False) if found]
        if partial:
            furthest = max(misfit for misfit, _ in partial)
            if furthest > 1.01e-2 * shortest:
                _warnings.warn(
                    f"Next to the given source_sites the sites that belong to the hyperfine_bonds are up to {furthest:.2g} away from the ends of these bonds.",
                    UserWarning,
                    stacklevel=3,
                )
            return [found for _, found in partial]

    d0_full = np.asarray(bonds_seq[0][0], dtype=np.float64).reshape(-1)
    rel_bonds = [
        (np.asarray(d_k, dtype=np.float64).reshape(-1) - d0_full, a_k)
        for d_k, a_k in bonds_seq
    ]
    places = [(misfit, found) for misfit, found in nuclei(everywhere, rel_bonds) if found]
    if not places:
        raise ValueError(
            "No place in this lattice has a site at the end of each of the hyperfine_bonds. Their displacements are in the units of the site positions."
        )
    best, rounding = min(misfit for misfit, _ in places), 3.0 * _last_digit(pos, shortest)  # an error of the bonds is the same at all places
    fitting = [(misfit, found) for misfit, found in places if misfit < best + max(1.0e-3, min(rounding / shortest, 1.0e-2)) * (1.0 - 1.0e-6) * shortest]
    unequal = max(misfit for misfit, _ in fitting)
    if len(fitting) < len(places):
        _warnings.warn(
            f"The hyperfine_bonds fit at {len(fitting)} places of this lattice, and nearly, within {max(misfit for misfit, _ in places):.2g}, at "
            f"{len(places) - len(fitting)} more, which are taken for other nuclei and left out. If all are of the same kind, give the positions and the "
            "displacements with more digits.",
            UserWarning,
            stacklevel=3,
        )
    if unequal > best + 1.0e-3 * shortest:
        _warnings.warn(
            f"The hyperfine_bonds fit at {len(fitting)} places of this lattice, at some of them only within {unequal:.2g}, which their last digits can explain. "
            "These are taken for nuclei of the same kind. If they are not, give the positions and the displacements with more digits.",
            UserWarning,
            stacklevel=3,
        )
    return [found for _, found in fitting]


def _lookup_ti_spacetime_corr(
    st_ten: np.ndarray, pos: np.ndarray, lattice: _Lattice | None, src_to_idx: Mapping[int, int], j_a: int, j_b: int, *, is_ti: bool
) -> np.ndarray | None:
    """
    Looks up `C(r_{j_a}, t; r_{j_b}, 0)` from `st_ten` `(n_T, 3, 3, n_src, n_steps, n_sites)`. In a translation-invariant cluster a stored
    source stands for every site that differs from it by a translation of the lattice, which has to keep the bonds: the sites alone
    do not show it (those of a Shastry-Sutherland lattice form a square lattice, its dimers do not). `None` if no source does.
    """
    if j_b in src_to_idx:
        return st_ten[:, :, :, src_to_idx[j_b], :, j_a]
    if not is_ti or lattice is None or lattice.cell is None:
        return None
    sources = list(src_to_idx)
    steps = pos[sources] - pos[j_b]
    alike = np.flatnonzero(_lengths_to_the_nearest_copy(steps, lattice.cell) < 1.0e-2 * np.max(np.abs(lattice.cell)))  # also with few digits
    if not len(alike):
        return None
    moved = _lengths_to_the_nearest_copy(pos[j_a] + steps[alike[0]] - pos, np.array(lattice.periods))
    return st_ten[:, :, :, src_to_idx[sources[alike[0]]], :, int(np.argmin(moved))]


def _field_at_a_nucleus(
    places: Sequence[Sequence[Tuple[int, np.ndarray]]],
    st_ten: np.ndarray,
    pos: np.ndarray,
    lattice: _Lattice | None,
    sources: Sequence[int],
    *,
    is_ti: bool,
) -> np.ndarray:
    """
    Correlations `(n_T, 3, 3, n_steps)` of the hyperfine field at a nucleus, mean over its `places`, from those between the sites and the source
    sites of a run.
    """
    number, total = {int(s): i for i, s in enumerate(sources)}, np.zeros((*st_ten.shape[:3], st_ten.shape[4]), dtype=np.complex128)
    for place in places:
        for j_a, a_mat in place:
            for j_b, b_mat in place:
                pair = _lookup_ti_spacetime_corr(st_ten, pos, lattice, number, j_a, j_b, is_ti=is_ti)
                if pair is None:
                    raise ValueError(
                        "A nucleus with these hyperfine_bonds feels sites for which the source sites of this run do not stand. Repeat the run with "
                        "source_sites='all'."
                    )
                total += np.einsum("pa,tabs,qb->tpqs", a_mat, pair, b_mat)
    return total / float(len(places))


def _sites_are_alike(positions: np.ndarray, lattice: _Lattice) -> bool | None:
    """Whether translations lead from each site of a cluster without removed sites to every other one, or None if its unit cell is not known."""
    if lattice.cell is None or lattice.spans is None:
        return None
    size = float(np.max(np.abs(lattice.cell)))
    if any(not wraps and np.max(np.abs(span - step)) > 1.0e-5 * size for span, step, wraps in zip(lattice.spans, lattice.cell, lattice.periodic)):
        return False  # free ends
    return bool(np.all(_lengths_to_the_nearest_copy(positions - positions[0], lattice.cell) < 1.0e-2 * size))


def _bonds_to_several_sites(hyperfine_bonds: Sequence[Tuple[Any, Any]]) -> bool:
    ends = [np.ravel(np.asarray(delta, dtype=np.float64)) for delta, _ in hyperfine_bonds]
    size = float(np.max([np.max(np.abs(end), initial=0.0) for end in ends], initial=0.0))
    return any(float(np.max(np.abs(end - ends[0]))) > 1.0e-6 * size for end in ends[1:])


def _refuse_a_mean_over_other_sites(
    q_vectors: np.ndarray, pos: np.ndarray | None, num_sites: int, lattice: _Lattice | None, hyperfine_bonds: Sequence[Tuple[Any, Any]], *, is_ti: bool
) -> None:
    """
    `S(q)` is a mean over the sites. It gives the rate of a nucleus if the wave vectors are a complete mesh and the nucleus feels one site, or if
    translations of the lattice lead from each site to every other one.
    """
    alike = pos is None or (lattice is not None and _sites_are_alike(pos, lattice))
    if (
        not is_ti
        or not (alike or not _bonds_to_several_sites(hyperfine_bonds))
        or not _is_complete_reciprocal_mesh(q_vectors, pos, num_sites, period_vecs=None if lattice is None else lattice.periods)
    ):
        raise ValueError(
            "The rate of a nucleus with these hyperfine_bonds needs the correlations between the sites in space, which this result does not have. "
            "S(q) is enough only on a complete mesh of wave vectors, and for a nucleus that feels several sites only if all sites are alike."
        )


def _is_complete_reciprocal_mesh(
    q_vectors: np.ndarray,
    pos: np.ndarray | None,
    num_sites: int,
    *,
    period_vecs: Sequence[np.ndarray] | None = None,
) -> bool:
    """Checks whether `q_vectors` forms a complete uniform reciprocal mesh so `(1/N_q) sum_q exp(i q . (r_j - r_0)) == 0`."""
    qs = np.asarray(q_vectors, dtype=np.float64)
    if qs.ndim == 1:
        qs = qs[:, None]
    if qs.shape[0] < num_sites:
        return False
    if period_vecs and not _all_q_commensurate_with_periods(qs, period_vecs):
        return False
    if pos is not None and pos.shape[0] == num_sites:
        d_use = min(qs.shape[1], pos.shape[1])
        r0 = pos[0, :d_use]
        size = float(np.max(np.abs(pos[:, :d_use] - r0)))
        for j in range(1, num_sites):
            dr = pos[j, :d_use] - r0
            if float(np.linalg.norm(dr)) <= 1.0e-8 * size:
                continue
            avg_phase = complex(np.mean(np.exp(1.0j * (qs[:, :d_use] @ dr))))
            if abs(avg_phase) > 1.0e-3:
                return False
        return True
    # Fallback 1D check when positions are unavailable: check (1/N_q) sum_q exp(i q * m) == 0 for m = 1..num_sites-1
    if qs.shape[1] == 1:
        for m in range(1, num_sites):
            avg_phase = complex(np.mean(np.exp(1.0j * float(m) * qs[:, 0])))
            if abs(avg_phase) > 1.0e-3:
                return False
    return True


def _read_q_vectors(q_vectors: Any, dim: int, columns: int | None = None) -> np.ndarray:
    """
    Wave vectors of a lattice with `dim` coordinates as an array `(N_q, columns)` (default: `dim` columns).

    Missing components are 0, and components without a column have no effect. A plain list of numbers is a list of
    wave vectors for a chain (`dim == 1`), and one wave vector of two or three numbers for any other lattice.
    """
    qs = np.asarray(q_vectors, dtype=np.float64)
    if qs.ndim == 1:
        if dim == 1:
            qs = qs[:, None]
        elif qs.size in (2, 3):
            qs = qs[None, :]
    if qs.ndim != 2:
        raise ValueError(
            f"q_vectors of shape {qs.shape} is ambiguous for a {dim}D lattice; pass a 2D array of shape (N_q, {dim})."
        )
    if not np.all(np.isfinite(qs)):
        raise ValueError("q_vectors must contain only finite values.")
    out = np.zeros((qs.shape[0], dim if columns is None else columns), dtype=np.float64)
    shared = min(out.shape[1], qs.shape[1])
    out[:, :shared] = qs[:, :shared]
    return out


def _scale_q_vectors_to_inv_angstrom(spec: Any, qs: np.ndarray) -> np.ndarray:
    """
    Converts `q_vectors` to physical inverse-Angstrom units [`A^-1`] for NV stray-field filtering.
    Raises `ValueError` if the model lacks physical Angstrom geometry or has ambiguous non-orthogonal scaling.
    """
    sp_meta = getattr(spec, "metadata", None)
    fam = str(getattr(spec, "family", "") or "")
    has_user_pos = bool(getattr(spec, "site_positions", None)) and fam in ("custom_spin_lattice", "custom_fermion_lattice")
    has_pos_angstrom = (
        hasattr(spec, "structure")
        or (isinstance(sp_meta, Mapping) and sp_meta.get("positions_angstrom") is not None)
        or (fam == "ab_initio_material")
        or (has_user_pos and isinstance(sp_meta, Mapping) and (
            sp_meta.get("material_name") is not None
            or sp_meta.get("lattice_vectors_angstrom") is not None
        ))
    )
    lat_raw = sp_meta.get("lattice_vectors_angstrom", None) if isinstance(sp_meta, Mapping) else None
    if not has_pos_angstrom and lat_raw is None:
        raise ValueError(
            "nv_standoff_angstrom requires a model with physical Angstrom crystal geometry "
            "(e.g. from AbInitioMaterialModel / downfolding or metadata['lattice_vectors_angstrom']); "
            "refusing on dimensionless spin lattice."
        )
    qs_arr = np.asarray(qs, dtype=np.float64)
    if qs_arr.ndim == 1:
        qs_arr = qs_arr[:, None]
    if has_pos_angstrom:
        return qs_arr
    lat = np.asarray(lat_raw, dtype=np.float64)
    d = qs_arr.shape[1]
    if lat.ndim != 2 or lat.shape[0] < d:
        raise ValueError(
            f"metadata['lattice_vectors_angstrom'] shape {lat.shape} is incompatible with {d}D momentum vectors."
        )
    norms = np.linalg.norm(lat[:d], axis=1)
    if np.any(norms <= 0.0) or not np.all(np.isfinite(norms)):
        raise ValueError("metadata['lattice_vectors_angstrom'] must have strictly positive finite vector lengths.")
    # Package primitive lattice vector lengths (dimensionless coordinates used by _extract_lattice_geometry):
    #   honeycomb: |a1| = |a2| = sqrt(3); shastry_sutherland_2d: |a1| = |a2| = 2.0; others: 1.0
    if fam in ("jkgamma_j3", "kitaev_honeycomb", "kitaev_heisenberg"):
        pkg_norms = np.full(d, math.sqrt(3.0), dtype=np.float64)
    elif fam == "shastry_sutherland_2d":
        pkg_norms = np.full(d, 2.0, dtype=np.float64)
    elif fam == "hyperhoneycomb_3d":
        pkg_3 = np.array([math.sqrt(3.0), math.sqrt(3.0), math.sqrt(10.5)], dtype=np.float64)
        pkg_norms = pkg_3[:d]
    else:
        pkg_norms = np.ones(d, dtype=np.float64)
    scale_ratios = pkg_norms / norms
    if d == 1:
        return qs_arr * float(scale_ratios[0])
    if float(np.max(norms) - np.min(norms)) <= 2.0e-3 * float(np.max(norms)) and float(np.max(pkg_norms) - np.min(pkg_norms)) <= 1.0e-9:
        return qs_arr * float(pkg_norms[0] / float(np.mean(norms)))
    gram = lat[:d] @ lat[:d].T
    off_diag = gram - np.diag(np.diag(gram))
    if float(np.max(np.abs(off_diag))) <= 1.0e-6 * float(np.max(norms) ** 2):
        return qs_arr * scale_ratios[None, :]
    raise ValueError(
        "Ambiguous non-orthogonal unequal lattice_vectors_angstrom for dimensionless lattice NV q-scaling; "
        "provide metadata['positions_angstrom'] in Angstroms."
    )


def _static_susceptibility(
    correlator: np.ndarray, times_meV_inv: np.ndarray, temperatures_K: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Static susceptibility `chi = int_0^beta d tau <A(-i tau) A^dag>` from `C(t) = <A(t) A^dag>` of shape `(n_T, ..., n_times)`, `t >= 0`,
    and an estimate of its error.

    The fluctuation-dissipation theorem in time: `chi = int dt K(t) Re C(t)`, `K` being the transform of `2 tanh(beta w / 2) / w`. No
    broadening enters. The weights are exact for lines below pi / dt. `K(t)` falls off like `exp(-pi t / beta)`; if the times end before,
    `C` is continued with its mean, which is exact for a conserved moment (`C` constant in time). The error is estimated as the part of
    the integral of `K` behind the last time `W`, times the distance of `C` from this mean: its root mean square in the window or, for
    lines slower than the window, the drift of `C` continued like `t^2` to the time `W + beta / pi` (at most the largest `|C|` from there).
    """
    n = int(times_meV_inv.size)
    values = np.real(correlator)
    if n < 2:
        chi = values[..., 0] / (KB_MEV_PER_K * temperatures_K.reshape((-1,) + (1,) * (values.ndim - 2)))
        return chi, np.zeros_like(chi)
    dt = float(times_meV_inv[1] - times_meV_inv[0])

    def trapezoidal(points: int) -> np.ndarray:
        weights = np.full(points, 1.0 / (points - 1))
        weights[[0, -1]] *= 0.5
        return weights

    mean, part = trapezoidal(n), trapezoidal(n // 2 + 1)
    average = values @ mean
    spread = np.sqrt((values - average[..., None]) ** 2 @ mean)
    drift = np.abs(values[..., n - part.size :] @ part - values[..., : part.size] @ part)  # c W^2 / 2 for C = C(0) + c t^2
    farthest = np.max(np.abs(values), axis=-1) + np.abs(average)
    chi, error = np.empty(values.shape[:-1]), np.empty(values.shape[:-1])
    for ti, beta in enumerate(1.0 / (KB_MEV_PER_K * temperatures_K)):
        m = 2 ** math.ceil(math.log2(max(4 * n, min(20.0 * beta / dt, 2.0**20))))  # frequencies 0 ... pi / dt
        x = np.maximum(0.5 * beta * np.linspace(0.0, math.pi / dt, m + 1), 1.0e-12)
        weights = np.fft.irfft(beta * np.tanh(x) / x, 2 * m)[:n]
        weights[1:] *= 2.0
        behind = beta - float(np.sum(weights))  # all weights together are beta
        chi[ti] = values[ti] @ (weights + behind * mean)
        later = 1.0 + beta / (math.pi * (n - 1) * dt)
        error[ti] = abs(behind) * np.maximum(spread[ti], np.minimum(2.0 * (later**2 - 1.0 / 3.0) * drift[ti], farthest[ti]))
    return chi, error


def _warn_if_the_times_are_short_for_chi(
    correlator: np.ndarray, times_meV_inv: np.ndarray, temperatures_K: np.ndarray, caller_name: str
) -> None:
    """
    Warn where the estimated error of the static susceptibility (`_static_susceptibility`) is above 3 % of its largest component.

    On 2,000 random clusters of two to five spins (T = 0.02 J to 4 J, windows from 0.4 / J to 30 / J; half of them were not used to choose
    the estimate) the true error stayed below 3 % wherever this warning did not come.
    """
    chi, error = _static_susceptibility(correlator, times_meV_inv, temperatures_K)
    components = tuple(range(1, chi.ndim))
    size = np.max(np.abs(chi), axis=components)
    relative = np.where(size > 1.0e-12, np.max(error, axis=components) / np.maximum(size, 1.0e-300), 0.0)
    worst = int(np.argmax(relative))
    if relative[worst] <= 0.03:
        return
    import warnings as _warnings

    _warnings.warn(
        f"{caller_name}: the times up to {float(times_meV_inv[-1]):.3g} meV^-1 are short for the temperature "
        f"{float(temperatures_K[worst]):.4g} K: chi_kubo_sum_rule_emu_per_mol may be wrong by {100.0 * float(relative[worst]):.0f} %. "
        "Use a longer t_max_meV_inv, or method='exact_lehmann' for a small cluster.",
        UserWarning,
        stacklevel=3,
    )


def _is_its_mirror_in_time(ext: _ExtractedPhysicalHamiltonian, ops_xyz: Sequence[Sequence[np.ndarray]]) -> bool:
    """
    Whether <A_i(t) B_j> and <B_j(t) A_i> are equal up to a sign for all sites i, j and all operators of `ops_xyz`. This is so if time
    reversal, alone or with a half turn about the spin axis x, y or z, leaves the Hamiltonian unchanged and each of the operators up to its
    sign, and for an isotropic exchange with fields in one direction. False if it is not known (ions).
    """
    local = getattr(ext.local_space, "operators", None) or {}
    if any(name not in local for name in ("Sx", "Sy", "Sz")):
        return False
    spin = [np.asarray(local[name], dtype=np.complex128) for name in ("Sx", "Sy", "Sz")]
    one = np.eye(int(ext.local_space.dim), dtype=np.complex128)
    on_site = [op for op in ext.onsite_ops_meV.values() if np.any(op)]
    on_pair = [op for op in ext.two_site_ops_meV.values() if np.any(op)]
    only_mpo = ext.largest_coupling_meV is not None  # t-J: the terms are stated only in the MPO
    if only_mpo and ext.site_levels_meV == 0.0:
        return True

    def vanishes(op: np.ndarray, against: np.ndarray) -> bool:
        return float(np.max(np.abs(op))) <= 1.0e-10 * float(np.max(np.abs(against)))

    def half_turn(x: np.ndarray) -> np.ndarray:
        w, u = np.linalg.eigh(x)
        return (u * np.exp(-1j * math.pi * w)) @ u.conj().T

    def sign(op: np.ndarray, turn: np.ndarray) -> float:
        mirrored = turn @ np.conj(op) @ turn.conj().T
        return next((s for s in (1.0, -1.0) if vanishes(mirrored - s * op, op)), 0.0)

    # Complex conjugation reverses only S_y, with a half turn about z only S_x, about x only S_z, and about y all three.
    for turn in (one,) if only_mpo else (one, *(half_turn(x) for x in spin)):
        if (
            (not only_mpo or all(vanishes(np.imag(w), w) for w in ext.mpo_meV.tensors))
            and all(sign(op, turn) > 0.0 for op in on_site)
            and all(sign(op, np.kron(turn, turn)) > 0.0 for op in on_pair)
            and all(math.prod(sign(op, turn) for op in ops) > 0.0 for _, ops in ext.multi_site_flights_meV)
            and all(sign(op, turn) != 0.0 for ops in ops_xyz for op in ops if np.any(op))
        ):
            return True
    if only_mpo or ext.multi_site_flights_meV:
        return False
    fields = np.array([[float(np.real(np.trace(x @ op) / np.trace(x @ x))) for x in spin] for op in on_site]).reshape(-1, 3)
    along = fields[np.argmax(np.linalg.norm(fields, axis=1))] if on_site else np.zeros(3)
    return (
        all(vanishes(op - np.trace(op) / len(one) * one - sum(h * x for h, x in zip(field, spin)), op) for field, op in zip(fields, on_site))
        and float(np.max(np.abs(np.cross(fields, along)), initial=0.0)) <= 1.0e-10 * float(along @ along)
        and all(vanishes(op @ total - total @ op, op) for op in on_pair for total in (np.kron(x, one) + np.kron(one, x) for x in spin))
    )


def _warn_if_sources_are_too_few_for_chi(
    ext: _ExtractedPhysicalHamiltonian, ops_xyz: Sequence[Sequence[np.ndarray]], sources: Sequence[int], cell: Sequence[int], caller_name: str
) -> None:
    """
    Warn where the times of the chosen source sites do not give their static susceptibility: it contains <S_i(t) S_j> and <S_j(t) S_i>, and
    only the first one is known if j is a source and i is not. `cell`: the default sources, from which every site follows by a translation
    (without translations all sites). They give both.
    """
    if len(set(cell)) == 1 or set(cell) <= set(sources) or _is_its_mirror_in_time(ext, ops_xyz):
        return
    import warnings as _warnings

    _warnings.warn(
        f"{caller_name}: chi_kubo_sum_rule_emu_per_mol comes from the times of the chosen source sites alone. That is exact only if "
        "<S_i(t) S_j> = <S_j(t) S_i> for every pair of sites, which is not ensured for this model (fields or exchange in several "
        "directions). Use source_sites='auto', or method='exact_lehmann' for a small cluster.",
        UserWarning,
        stacklevel=3,
    )


class _Unrelaxed(NamedTuple):
    """A spin that nothing in the model relaxes."""

    site: int
    directions: np.ndarray  # (3, 3), the projector on the components of its magnetic moment that keep sharp lines
    below: float  # [meV] the first level that was left out: the spin relaxes through it at temperatures that reach there


_SlowCouplings = Tuple[float, float, Tuple[_Unrelaxed, ...], int]


def _slow_couplings_of_low_levels(ext: _ExtractedPhysicalHamiltonian) -> _SlowCouplings:
    """
    The weakest coupling J [meV] between the low levels of the sites that decides how fast the spins relax, the weakest one between groups
    of more than eight sites (`_slow_couplings`), the sites that nothing relaxes: without any coupling, or Ising-like without
    anything that changes the component that the exchange contains, and the number of sites of the largest coupled group.

    Of every site, the levels count that lie no higher above the lowest one than the exchange reaches (at least the lowest two), so the
    result does not depend on crystal-field levels far above. J is that of J S_i.S_j, or the largest component of an anisotropic exchange.
    Where a spin feels almost only one component (Ising-like), this component changes only by the second largest one, or by a field or a
    splitting of the site across it, unless the field along it is stronger than all of its exchange fields. If nothing changes it (less
    than a thousandth of J), no broadening is the right one: the exchange counts like an isotropic one. Up to 1e-6 meV nothing counts
    as a coupling, as in `_EnergyScales`: it is what rounding leaves of an exchange that vanishes between the low levels.

    The other components of such an Ising-like spin turn in the exchange field of its neighbours. That gives sharp lines only if nothing
    changes the neighbours either.
    """
    d, n_sites = int(ext.local_space.dim), int(ext.num_sites)
    levels = {site: np.linalg.eigh(op) for site, op in ext.onsite_ops_meV.items()}
    seen = np.zeros((n_sites, d * d, d * d), dtype=np.complex128)  # the site operators that the couplings contain, with their weights
    strongest, exchange_field, n_low = np.zeros(n_sites), np.zeros(n_sites), np.full(n_sites, 2)
    bonds: List[Tuple[Tuple[int, ...], float]] = []

    def add(sites: Sequence[int], strength: float, dims: Sequence[int], parts: Sequence[np.ndarray]) -> None:
        if strength <= 1.0e-6:
            return
        for site, m, part in zip(sites, dims, parts):
            strongest[site] = max(strongest[site], strength)
            exchange_field[site] += strength * math.prod(0.5 * (k - 1) for other, k in zip(sites, dims) if other != site)
            n_low[site] = max(n_low[site], m)
            seen[site] += part.T @ part.conj()
        bonds.append((tuple(int(s) for s in sites), strength))

    for pair, op in ext.two_site_ops_meV.items():
        reach = float(np.ptp(np.linalg.eigvalsh(op)))
        kept = []
        for site in pair:
            e, v = levels.get(site, (np.zeros(d), np.eye(d, dtype=np.complex128)))
            kept.append(v[:, e - e[0] <= max(reach, float(e[1] - e[0])) * (1.0 + 1.0e-9)])
        dims = [v.shape[1] for v in kept]
        low = np.kron(*kept)
        parts = (low.conj().T @ op @ low).reshape(dims * 2).transpose(0, 2, 1, 3).reshape(dims[0] ** 2, dims[1] ** 2)
        for side, m in enumerate(dims):  # without the part that is the same for every state of the other site
            one = np.eye(m).reshape(-1) / math.sqrt(m)
            parts = parts - (np.outer(one, one @ parts) if side == 0 else np.outer(parts @ one, one))
        u, s, vh = np.linalg.svd(parts, full_matrices=False)
        norm = math.prod(math.sqrt(m * (m * m - 1) / 12.0) for m in dims)  # Tr(S^a S^a) of spins with as many levels
        rows = (u.T.reshape(-1, dims[0], dims[0]), vh.reshape(-1, dims[1], dims[1]))
        add(
            pair,
            float(s[0]) / norm,
            dims,
            [(s / norm)[:, None] * np.einsum("am,kmn,bn->kab", v, a, v.conj()).reshape(-1, d * d) for v, a in zip(kept, rows)],
        )
    for sites, ops in ext.multi_site_flights_meV:
        strength = 2.0 * math.prod(float(np.linalg.norm(op, ord=2)) for op in ops) / (0.5 * d * (d - 1))
        free = [op - np.eye(d) * np.trace(op) / d for op in ops]
        add(sites, strength, [d] * len(sites), [strength * op.reshape(1, -1) / max(float(np.linalg.norm(op)), 1.0e-300) for op in free])

    slow, between, free, largest = _slow_couplings(n_sites, bonds)
    constant: Dict[int, np.ndarray] = {}  # the operator of an Ising-like site that nothing changes
    for site in map(int, np.flatnonzero(strongest > 0.0)):
        weights, operators = np.linalg.eigh(seen[site])
        changes = float(strongest[site]) * math.sqrt(max(0.0, float(weights[-2] / weights[-1])))
        across = 0.0
        if site in ext.onsite_ops_meV:
            strong, own = operators[:, -1].reshape(d, d), ext.onsite_ops_meV[site]  # `strong` has the norm 1
            across = float(np.linalg.norm(own @ strong - strong @ own))
            along = abs(np.vdot(strong, own)) / math.sqrt(n_low[site] * (n_low[site] ** 2 - 1) / 12.0)
            if along <= exchange_field[site]:
                changes = max(changes, across)
        if changes > 1.0e-3 * strongest[site]:
            slow = min(slow, changes)
        elif across <= 1.0e-3 * strongest[site]:
            constant[site] = operators[:, -1].reshape(d, d)
    unrelaxed = [_Unrelaxed(site, np.eye(3), math.inf) for site in free]
    for site, op in constant.items():
        directions, group = np.eye(3), {other for sites, _ in bonds if site in sites for other in sites}
        if not group <= constant.keys():
            group = {site}
            moment = np.real([np.vdot(op, operators_of_axis[site]) for operators_of_axis in ext.mag_site_ops_muB])
            directions = np.outer(moment, moment) / max(float(moment @ moment), 1.0e-12)
        left_out = [float(levels[s][0][n_low[s]] - levels[s][0][0]) for s in group if s in levels and n_low[s] < d]
        unrelaxed.append(_Unrelaxed(site, directions, min(left_out, default=math.inf)))
    return slow, between, tuple(unrelaxed), largest


@dataclass(frozen=True)
class _EnergyScales:
    """Energies [meV] that decide which times a real-time run has to resolve."""

    coupling: float  # the largest coupling J between sites, for any bond that of the J S_i.S_j whose levels span as much
    levels: float  # the largest distance between the levels of one site: crystal field, single-ion term, magnetic field
    highest: float  # 99.9 % of the weight of a spin operator of one site lies below this frequency
    typical: float  # the scale of the default frequency range
    slow: float  # the weakest coupling that decides how fast the spins relax (`_slow_couplings`); 0 if nothing couples them
    between: float = 0.0  # the weakest coupling between groups of more than eight spins; 0 if there are no such groups
    unrelaxed: Tuple[_Unrelaxed, ...] = ()  # the spins that nothing relaxes
    group: int = 1  # how many spins the largest coupled group has

    @property
    def factor(self) -> float:
        """
        The time grids of the signatures are made for a largest coupling J of 1 meV; for another one all times are divided by this factor.

        It is J / meV. Where a single site has levels far above a small J it stays at `levels / 75`: the default step follows the levels,
        and the default window then takes about 1000 steps at most.
        """
        if self.coupling <= 1.0e-6:
            return 1.0
        return max(self.coupling, min(1.0, self.levels / 75.0))

    @property
    def slow_couplings(self) -> _SlowCouplings:
        return self.slow, self.between, self.unrelaxed, self.group

    @classmethod
    def of(cls, ext: Any) -> "_EnergyScales":
        two_site, on_site, products = ext.two_site_ops_meV, ext.onsite_ops_meV, ext.multi_site_flights_meV
        if ext.largest_coupling_meV is not None:
            # The t-J model states only its largest hopping or exchange t; 8 t is the bandwidth of the square lattice.
            largest, levels = float(ext.largest_coupling_meV), float(ext.site_levels_meV)
            return cls(
                coupling=largest,
                levels=levels,
                highest=8.0 * largest + levels,
                typical=max(largest, levels),
                slow=float(ext.slow_couplings_meV[0]),
                between=float(ext.slow_couplings_meV[1]),
                unrelaxed=tuple(_Unrelaxed(site, np.eye(3), math.inf) for site in ext.slow_couplings_meV[2]),
                group=int(ext.slow_couplings_meV[3]),
            )
        at_site = [0.0] * int(ext.num_sites)
        largest = 0.0
        spans = [(pair, float(np.ptp(np.linalg.eigvalsh(op)))) for pair, op in two_site.items()]
        spans += [(sites, 2.0 * math.prod(float(np.linalg.norm(op, ord=2)) for op in ops)) for sites, ops in products]
        for sites, span in spans:
            largest = max(largest, span)
            for site in sites:
                at_site[int(site)] += span
        levels = 0.0
        for site, op in on_site.items():
            span = float(np.ptp(np.linalg.eigvalsh(op)))
            levels = max(levels, span)
            at_site[int(site)] += span
        d = int(ext.local_space.dim)
        # S_i.S_j spans s (2 s + 1) = d (d - 1) / 2. The factor 1.5 was measured on twelve small spin lattices (0.5 to 1.48).
        coupling = largest / (0.5 * d * (d - 1))
        slow, between, unrelaxed, group = _slow_couplings_of_low_levels(ext)
        return cls(
            coupling=coupling,
            levels=levels,
            highest=1.5 * max(at_site),
            typical=float(ext.energy_scale_typical_meV),
            slow=min(coupling, slow),
            between=min(coupling, between),
            unrelaxed=unrelaxed,
            group=group,
        )

    def time_grid(
        self,
        t_max: float,
        dt: float,
        eta: float | None,
        omegas: Any = None,
        *,
        rate: bool = False,
        span: float | None = None,
    ) -> Tuple[float, float, float | None, float | None]:
        """
        Time window and step [meV^-1] and broadening [meV] of a run: `(t_max, dt, eta, eta_rate)`, `eta_rate` being that of 1 / T1.

        A given number is kept. The defaults of the signatures (`_DefaultFloat`) hold for a largest coupling J of 1 meV. For another J
        the window and the step are divided by J / meV and the broadening is multiplied by it, so that the spectrum in units of J stays
        the same. With one fixed step the lines of a large J above pi / dt appear at wrong frequencies; with one fixed window the lines of
        a small J merge into one and the relaxation rates are those of the broadening.

        If the broadening eta was given, the window is 3 / eta, but between the default for J = 1 meV and that for the actual J. With a
        given window a small J does not make the other defaults coarser or narrower than the window allows. The step also resolves the
        levels of a single site, and it keeps the copies of the lines at a distance of 2 pi / dt away from the frequencies `omegas` [meV].

        A relaxation rate (`rate`) is the weight at zero frequency. Where the couplings differ it is decided by the weak ones (`slow`), and
        with the broadening of the largest one it is too small. The default window then follows `slow`, as far as 1000 steps for the default
        frequencies reach, and so does `eta_rate`; the spectrum keeps its own broadening. `span` [meV] is the highest frequency of an exact
        solution, whose step has to keep the copies of the lines away but nothing else.
        """
        factor, signature_window, signature_eta = self.factor, float(t_max), eta
        for name, value in (("t_max_meV_inv", t_max), ("dt_meV_inv", dt)):
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{name} must be finite and strictly positive, got {value!r}.")
        if eta is not None and not (math.isfinite(float(eta)) and float(eta) > 0.0):
            raise ValueError(f"eta_broadening_meV must be finite and strictly positive, got {eta!r}.")
        given_eta = eta is not None and not isinstance(eta, _DefaultFloat)
        given_window = not isinstance(t_max, _DefaultFloat)
        if isinstance(eta, _DefaultFloat):
            eta = float(eta) * (max(factor, min(1.0, 6.0 / float(t_max))) if given_window else factor)
        if not given_window:
            shorter, longer = sorted((float(t_max), float(t_max) / factor))
            if given_eta:
                t_max = min(max(3.0 / float(eta), shorter), longer)
            else:
                t_max = float(t_max) / factor
        default_step, asked = isinstance(dt, _DefaultFloat), _largest_frequency(omegas)
        step = float(dt)
        if default_step:
            step /= factor
            if factor < 1.0 and (given_window or given_eta):
                step = min(step, max(float(dt), float(t_max) / 100.0))
            if self.levels > 0.0:
                step = min(step, 0.6 / self.levels)
        longest = step  # without the frequencies asked for: how far 1000 steps reach must not depend on them
        if default_step and omegas is not None:
            width = float(eta) if eta is not None else 2.6 / float(t_max)
            step = min(step, 2.0 * math.pi / (self.highest + asked + 10.0 * width))
        eta_rate = eta
        wanted = signature_window / min(factor, self.slow) if self.slow > 1.0e-6 else 0.0
        if rate and not given_window and not given_eta and wanted > 1.000001 * float(t_max):
            if eta is None:
                eta = 2.6 / float(t_max)
            if default_step and span is not None:
                usual = max(6.0 * factor, 1.35 * span)
                longest, step = (
                    max(x, min(wanted / 100.0, math.pi / shown, 2.0 * math.pi / (span + shown + 10.0 * float(eta))))
                    for x, shown in ((longest, usual), (step, asked or usual))
                )
            window = min(wanted, max(float(t_max), min(1000.0 * longest, 10000.0 * step)))
            eta_rate = (2.6 if signature_eta is None else float(signature_eta) * signature_window) / window
            t_max = window
        return float(t_max), float(step), eta, eta_rate

    def trotter_substeps(self, dt: float) -> int:
        """Into how many parts a step of the TEBD evolution is divided, so that its splitting error stays near 1 % of the signal or below."""
        return max(1, int(math.ceil(max(self.coupling * float(dt) / 0.16, self.levels * float(dt) / 0.6) - 1.0e-9)))


class _Resolution(NamedTuple):
    """
    How far the broadening eta sets a relaxation rate, one value for every temperature (NaN where the rate is zero).

    `exponent` is d ln(rate) / d ln(eta): 0 where the broadening does not matter, -1 for a sharp line at the frequency of the rate, and above
    zero where the rate comes from the tails of lines at other frequencies. `sharp` is the exponent relative to that of a sharp line, which is
    smaller than 1 if the times end early. `finer` is the rate from a spectrum with a finer resolution relative to this one.
    """

    exponent: np.ndarray
    sharp: np.ndarray
    finer: np.ndarray


def _weights_of_the_times(times_meV_inv: np.ndarray, eta_meV: float) -> np.ndarray:
    """Weights of `2 int_0^t_max dt exp(-(eta t)^2 / 2) C(t)`: with them the real part of C(t) gives its spectrum at w = 0, broadened by eta."""
    weights = 2.0 * float(times_meV_inv[1] - times_meV_inv[0]) * np.exp(-0.5 * (eta_meV * times_meV_inv) ** 2)
    weights[[0, -1]] *= 0.5
    return weights


def _resolution_of_a_rate(signal: np.ndarray, times_meV_inv: np.ndarray, eta_meV: float) -> _Resolution:
    """
    The resolution of the rates that are the integrals of `signal` `(n_T, n_times)` with the Gaussian window of `eta_meV`: the real part of
    the correlation function of the fluctuating field, turned to the frequency of the rate.

    `finer` comes from the same times. The spectrum of the field is positive, and with this the times limit the weight that a line at the
    frequency of the rate can have: 1 / (1^T C^-1 1) with the matrix C_kl = signal[|k - l|] (Christoffel function; the estimate of Capon,
    Proc. IEEE 57, 1408 (1969)), here by the recursion of Levinson. Where the spectrum is smooth this is the same rate. A line beside this
    frequency leaves (almost) nothing, also if the Gaussian reaches from one to the other. 1 % of noise is added to C.
    """
    dt = float(times_meV_inv[1] - times_meV_inv[0])
    n = min(times_meV_inv.size, int(math.ceil(6.0 / (eta_meV * dt))) + 1)  # later times have no weight in the rate
    signal = np.asarray(signal, dtype=np.float64)[:, :n]
    weights, of_broader = (_weights_of_the_times(times_meV_inv[:n], x * eta_meV) for x in (1.0, 1.25))
    now = signal @ weights
    fluctuates = signal[:, 0] > 0.0  # without a fluctuating field, zero is right
    exponent = np.where(fluctuates, _log_slope(now, signal @ of_broader, 1.25), 0.0)
    sharp = exponent / _log_slope(np.sum(weights), np.sum(of_broader), 1.25)
    c = signal[fluctuates] / signal[fluctuates, :1]
    left = np.full(len(c), 1.01)  # what the earlier times leave open of the next one
    filters, inverse, used, going = np.ones((len(c), 1)), 1.0 / left, np.ones(len(c)), np.ones(len(c), dtype=bool)
    for k in range(1, n):
        step = np.where(going, -np.sum(filters * c[:, k:0:-1], axis=1) / left, 0.0)
        filters = np.pad(filters, ((0, 0), (0, 1))) + step[:, None] * np.pad(filters, ((0, 0), (0, 1)))[:, ::-1]
        going &= step**2 < 1.0  # no positive spectrum has such times (noise): the earlier ones count
        left = np.where(going, left * (1.0 - step**2), left)
        inverse += np.where(going, np.sum(filters, axis=1) ** 2 / left, 0.0)
        used += going
    finer = np.zeros(len(signal))
    finer[fluctuates] = signal[fluctuates, 0] * used * dt / inverse
    return _Resolution(exponent, sharp, np.where(now > 0.0, finer / np.where(now > 0.0, now, 1.0), np.nan))


def _resolution_of_lines(rate: np.ndarray, broader: np.ndarray, finer: np.ndarray) -> _Resolution:
    """The resolution of rates from the lines themselves, where the times do not end: from 1.25 and 1 / 3 of their broadening."""
    exponent = _log_slope(rate, broader, 1.25)
    return _Resolution(exponent, -exponent, np.where(rate > 0.0, finer / np.where(rate > 0.0, rate, 1.0), np.nan))


def _warn_if_the_broadening_sets_the_rate(
    resolution: _Resolution,
    temperatures_K: np.ndarray,
    eta: float,
    couplings: _SlowCouplings,
    caller_name: str,
    *,
    seen: np.ndarray | None = None,
    sites: Sequence[int] | None = None,
    quantity: str = "the relaxation rate 1 / T1",
    stacklevel: int = 3,
) -> str | None:
    """
    Warn that 1 / T1 with a default broadening `eta` [meV] is a property of the broadening. Returns the text of the warning, or None.

    The resolution is measured, for every temperature. The warning comes
    - if the rate is that of sharp lines at its frequency: `sharp` above 0.73. This is so for pairs, triangles, rings of four or five and
      tetrahedra (0.75 to 1). For chains of four spins or more and rings of six or more at T >= J it is 0.1 to 0.6. Where no more than
      three spins are coupled to each other it always comes: of 2,792 rates of random pairs and triples, 1 % stay within a factor of 1.3
      for eta / 2, eta / 3.3 and eta / 5.
    - if it is that of the tails of lines at other frequencies, as in a gapped system at low temperature or if a field shifts all lines by
      about eta: `finer` below 0.7 or an exponent above 0.7.
    - if it is what the end of the times leaves of such lines: zero, or an exponent below -1.05.
    On 2,476 rates of random clusters of four to eight spins (own levels, not those that the limits were chosen on) it comes for 80 % of the
    rates that fall below one half with eta / 2 or eta / 3.3, for 34 % of those that rise above twice their value, and for 7 % of those that
    change by less than a factor of 1.3. So no warning does not mean that the broadening has no influence.

    The warning also comes when `eta` is larger than one of `couplings` (`_EnergyScales.slow_couplings`). Larger than the first one, which
    decides the rate: for a ring of eight spins at T = 5 J the rate with eta = J is a third smaller than with eta = J / 3, with eta = 3 J
    it is 3.4 times smaller. Larger than the second one, that between chains or layers of more than eight spins: for two rings of six at
    T >= J with a coupling of J / 10 between them the rate with eta = J / 3 is 3.5 to 5 times smaller than with eta = J / 30.

    The third one has the spins that nothing relaxes. Their part of the rate is that of the broadening alone, whatever the exponent: for
    spins without exchange it passes through zero where the broadening reaches the lines at the field. They count if they are among the
    `sites` whose fluctuations the rate contains (`None`: all), if the weights `seen` (3, 3) of the components of a magnetic moment in the
    rate (`None`: all alike) contain the components that do not relax, and at temperatures of less than a fifth of the first level that was
    left out (e^-5 = 0.7 % of the spins are there).
    """
    slow, between, unrelaxed, group = couplings
    weights, thermal = np.eye(3) if seen is None else np.asarray(seen), KB_MEV_PER_K * np.asarray(temperatures_K, dtype=np.float64)
    counted = [x for x in unrelaxed if (sites is None or x.site in sites) and np.sum(weights * x.directions) > 1.0e-3 * np.trace(weights)]
    alone = np.sum(np.reshape([5.0 * thermal < x.below for x in counted], (len(counted), thermal.size)), axis=0)
    exponent, sharp, finer = (np.where(np.isnan(x), fill, x) for x, fill in zip(resolution, (-9.0, 0.0, 1.0)))
    ended = exponent < -1.05  # the rate is zero or falls with eta faster than any line
    tails = ~ended & ((finer < 0.7) | (exponent > 0.7))
    lines = ~ended & ~tails & ((sharp > 0.73) | (group <= 3))
    lines, tails, ended = (x & (alone == 0) for x in (lines, tails, ended))
    alone = np.where(np.isfinite(resolution.exponent), alone, 0.0)  # a rate of zero far away from all lines of these spins is right
    unresolved = 0.0 < slow < float(eta)

    def advice_for(coupling: float, verb: str) -> str:
        width = float(f"{0.3 * coupling:.2g}")
        times = _rounded(3.0 / width, 2, up=True)  # a shorter window would be another, larger broadening
        return f"about {coupling:.3g} meV: {verb} eta_broadening_meV of about {width:.2g}, with t_max_meV_inv of at least {times:g}."

    texts = []
    if np.any(alone):
        reason = " (no exchange with another one, or only an Ising exchange with nothing across its axis)"
        advice = "Give the width of their levels in the material as eta_broadening_meV, or leave these spins out if others decide the rate."
        if any(math.isfinite(x.below) for x in counted):
            reason = " within their lowest levels (only an Ising exchange there, with nothing across its axis)"
            advice = "Compare several smaller values of eta_broadening_meV, or give the width of these levels in the material."
        texts.append(
            f"{caller_name}: nothing in the model relaxes {int(np.max(alone))} of its spins{reason}. Their part of {quantity} is set by the "
            f"default broadening eta = {float(eta):.3g} meV, not by the model. {advice}"
        )
    kind = max((lines, tails, ended), key=np.count_nonzero)  # what most of the temperatures have
    if unresolved or np.any(kind):
        worst = int(np.argmax(np.where(kind, np.abs(exponent), -1.0) if np.any(kind) else np.abs(exponent)))
        dependence = f"it changes like eta^({float(exponent[worst]):.2g})."
        advice = (
            "The sharp levels of a small group of spins decide the rate. Compare larger clusters and several values of eta_broadening_meV, "
            "with t_max_meV_inv of at least 3 / eta."
        )
        if lines[worst] and sharp[worst] <= 0.73:
            dependence = "only a few lines lie near the frequency of the rate."
        if tails[worst]:
            dependence = "most of it is the tails of lines at higher frequencies."
            advice = "Compare several smaller values of eta_broadening_meV, with t_max_meV_inv so that the product of both is 2.6 or more."
        elif ended[worst]:
            dependence = "no line lies near the frequency of the rate (about zero)."
            advice = (
                "This is what the end of the time window leaves of the other lines. Use t_max_meV_inv and eta_broadening_meV with a product "
                "of 5 or more."
            )
        if unresolved or (lines[worst] and 0.0 < slow < 2.0 * float(eta)):
            advice = "The couplings that decide the rate are " + advice_for(slow, "use an")
        texts.append(
            f"{caller_name}: {quantity} is set by the default broadening eta = {float(eta):.3g} meV, not by the model: at "
            f"T = {float(temperatures_K[worst]):.4g} K {dependence} {advice}"
        )
    elif 0.0 < between < float(eta):
        texts.append(
            f"{caller_name}: the default broadening eta = {float(eta):.3g} meV of {quantity} does not resolve the couplings "
            "between the chains or layers of this lattice. They can make 1 / T1 larger, above all between chains at high temperature. "
            "They are " + advice_for(between, "compare with an")
        )
    if not texts:
        return None
    import warnings as _warnings

    for text in texts:
        _warnings.warn(text, UserWarning, stacklevel=stacklevel)
    return " ".join(texts)


def _default_frequencies(reach: float, eta: float, highest: float, caller_name: str, *, at_least: int = 241) -> np.ndarray:
    """
    The default frequencies [meV] of a spectrum: `at_least` from -reach to reach, more if their distance is above 0.4 eta. With a larger
    one a line of the width `eta` can fall between two of them, or one of them on its top counts for too much weight.

    There are at most 4001. Where more were needed (levels far apart in a high field, weak couplings), the range ends at 1.35 `highest`,
    the frequency below which nearly the whole weight lies. Where their distance is above 1.5 eta even then, a warning says so: the sum over
    a line is wrong by 0.03 % at 1.5 eta, 1.4 % at 2 eta and 22 % at 3 eta.
    """
    needed = 2.0 * float(reach) / (0.4 * float(eta))
    if needed > 4000.0:
        reach = min(float(reach), max(1.35 * float(highest), 800.0 * float(eta)))
        needed = 2.0 * float(reach) / (0.4 * float(eta))
    omegas = np.linspace(-reach, reach, min(4001, max(at_least, int(math.ceil(needed)) | 1)), dtype=np.float64)
    distance = float(omegas[1] - omegas[0])
    if distance > 1.5 * float(eta):
        import warnings as _warnings

        _warnings.warn(
            f"{caller_name}: the {omegas.size} default frequencies up to {reach:.3g} meV are {distance:.2g} meV apart, "
            f"{distance / float(eta):.2g} times the broadening eta = {float(eta):.3g} meV: lines fall between them, and sums over them are "
            "wrong. Give omegas_meV near the lines of interest, or a larger eta_broadening_meV.",
            UserWarning,
            stacklevel=3,
        )
    return omegas


def _largest_frequency(omegas: Any) -> float:
    """The largest |w| of a list of frequencies; 0 if there is none (`None`)."""
    values = np.abs(np.asarray([] if omegas is None else omegas, dtype=np.float64).reshape(-1))
    return float(np.max(values, initial=0.0, where=np.isfinite(values)))


def _first_disturbing_frequency(dt: float, omegas: Any, eta: float) -> float:
    """
    With a time step `dt` a line at w appears at w - 2 pi / dt as well. From this |w| on, such a copy with its width `eta` (three times)
    reaches the frequencies `omegas` that were asked for, or without them (`None`) the default ones, which end at pi / dt or before.
    """
    limit = math.pi / float(dt)
    return limit if omegas is None else max(0.0, 2.0 * limit - _largest_frequency(omegas) - 3.0 * float(eta))


def _rounded(value: float, digits: int, *, up: bool) -> float:
    """`value` > 0 with this number of significant digits, rounded up or down: a limit in a piece of advice that can be taken as it stands."""
    unit = 10.0 ** (math.floor(math.log10(value)) + 1 - digits)
    steps = math.ceil(value / unit - 1.0e-9) if up else math.floor(value / unit + 1.0e-9)
    return float(f"{steps * unit:.{digits}g}")


def _warn_if_the_times_are_short_for_eta(eta: float, times_meV_inv: np.ndarray, caller_name: str, *, stacklevel: int = 3) -> None:
    """Warn if the times end before the Gaussian of a given broadening has fallen to 1 %, which is at eta * t_max = 3."""
    t_max = float(times_meV_inv[-1])
    if float(eta) * (t_max + float(times_meV_inv[1])) >= 3.0:  # a window chosen for a given eta is 3 / eta, in whole steps
        return
    import warnings as _warnings

    _warnings.warn(
        f"{caller_name}: eta_broadening_meV * t_max_meV_inv = {float(eta) * t_max:.3g} < 3.0 (eta={float(eta):.3g} meV, t_max={t_max:.3g} "
        "meV^-1); finite-time truncation broadens peaks and introduces oscillatory/negative tails "
        f"(recommend t_max_meV_inv >= {_rounded(3.0 / float(eta), 3, up=True):g}).",
        UserWarning,
        stacklevel=stacklevel,
    )


def _warn_if_lines_are_folded(
    dt: float,
    highest: float,
    caller_name: str,
    *,
    eta: float,
    weight: float | None = None,
    omegas: Any = None,
    stacklevel: int = 3,
) -> None:
    """
    Warn where copies of lines at wrong frequencies (`_first_disturbing_frequency`) reach the frequencies of the result. The spectrum reaches
    up to about `highest` (estimated from the couplings), or the fraction `weight` of its weight does so (known in the exact solution).
    """
    first = _first_disturbing_frequency(dt, omegas, eta)
    if (highest <= first) if weight is None else (weight <= 1.0e-3):
        return
    import warnings as _warnings

    limit, asked = math.pi / float(dt), _largest_frequency(omegas)
    if asked > limit:
        seen = f"omegas_meV reaches to {asked:.3g} meV; the spectrum there is a copy of that at lower frequencies"
    else:
        reach = f"reaches up to about {highest:.3g} meV"
        if weight is not None:
            reach = f"has {100.0 * weight:.2g} % of its weight above {first:.3g} meV"
        seen = f"the spectrum {reach}; such lines appear at wrong frequencies"
    needed = 2.0 * math.pi / max(highest + (highest if omegas is None else asked + 3.0 * float(eta)), 1.0e-12)
    _warnings.warn(
        f"{caller_name}: with dt_meV_inv={float(dt):.3g} only frequencies up to pi / dt = {limit:.3g} meV are resolved, but {seen}. "
        f"Use dt_meV_inv <= {_rounded(needed, 3, up=False):g}.",
        UserWarning,
        stacklevel=stacklevel,
    )


def _g_tensor_of_spin_observable(model: Any, g_tensor: np.ndarray | None, is_mag_obs: bool) -> np.ndarray | None:
    """The g tensor that turns spin correlations into those of the moments, for NMR and sensors; None if they are of the moments."""
    if is_mag_obs:
        return None
    if g_tensor is not None:
        return np.asarray(g_tensor, dtype=np.float64).reshape(3, 3)
    return model.moment_g_tensor() if hasattr(model, "moment_g_tensor") else 2.0 * np.eye(3, dtype=np.float64)


def _build_local_observable_site_ops(
    spec: SpinModelSpec,
    ext: _ExtractedPhysicalHamiltonian,
    *,
    observable: str,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    Returns `(ops_x, ops_y, ops_z)` where each `ops_alpha` is a list of `N` `(d x d)` Hermitian matrices:
      - `observable == "magnetic_moment"`: `m_{j,alpha} = (g_j S_j)_alpha` [in `mu_B`]
        (requires `IdentityFrame` so site operators remain strictly 1-body),
      - `observable == "spin"`: bare dimensionless spin operators `S_{j,alpha}` (`S = 1/2` or `S = 1`) on the axes of the
        specification.
    """
    n = ext.num_sites
    d = ext.local_space.dim
    if read_observable(observable) == "magnetic_moment":
        if all(len(ext.mag_site_ops_muB[a]) == n for a in range(3)):
            return (
                [m.copy() for m in ext.mag_site_ops_muB[0]],
                [m.copy() for m in ext.mag_site_ops_muB[1]],
                [m.copy() for m in ext.mag_site_ops_muB[2]],
            )
        raise ValueError(
            "Local real-time correlation engine requires 1-body local magnetic-moment operators "
            "(physical_frame must be None / IdentityFrame)."
        )
    ops_loc = getattr(ext.local_space, "operators", None) or {}
    if "Sx" in ops_loc and "Sy" in ops_loc and "Sz" in ops_loc:
        sx = np.asarray(ops_loc["Sx"], dtype=np.complex128)
        sy = np.asarray(ops_loc["Sy"], dtype=np.complex128)
        sz = np.asarray(ops_loc["Sz"], dtype=np.complex128)
    else:
        spin_s = 0.5 * float(d - 1)
        sm = spin_matrices(spin_s)
        sx, sy, sz = sm["Sx"], sm["Sy"], sm["Sz"]
    _ = spec
    if ext.spin_frame is not None:
        sx, sy, sz = (row[0] * sx + row[1] * sy + row[2] * sz for row in ext.spin_frame)
    return (
        [sx.copy() for _ in range(n)],
        [sy.copy() for _ in range(n)],
        [sz.copy() for _ in range(n)],
    )


def _g_tensors_of_the_sites(model: Any, ext: _ExtractedPhysicalHamiltonian) -> np.ndarray | None:
    """
    The tensors `g` of the magnetic moments `m_a = sum_b g_ab S_b` of the sites, in the order of the calculation: shape `(n_sites, 3, 3)`. None
    for the levels of an ion, whose moments are not of this form.
    """
    if not hasattr(model, "moment_g_tensor"):
        return None
    moments, spins = (np.swapaxes(_build_local_observable_site_ops(model, ext, observable=name), 0, 1) for name in ("magnetic_moment", "spin"))
    return np.real(np.einsum("naij,nbji->nab", moments, spins) / np.einsum("nbij,nbji->nb", spins, spins)[:, None, :])


# ============================================================================
# 2. Pure-Python Barthel Real-Time Super-MPS Evolution Fallback Engine
# ============================================================================


def _measure_all_sites_super_overlap_python(
    psi_bra: Sequence[np.ndarray],
    phi_ket: Sequence[np.ndarray],
    site_ops_a: Sequence[np.ndarray],
) -> np.ndarray:
    """
    Evaluates `<Psi_bra | (A_{j,phys} (x) I_anc) | Phi_ket>` for ALL `j = 0 .. N-1` in a single
    `O(N * chi^3 * d^2)` left/right overlap-environment pass!
    """
    n = len(psi_bra)
    r_ov: List[np.ndarray] = [np.ones((1, 1), dtype=np.complex128) for _ in range(n + 1)]
    for k in range(n - 1, 0, -1):
        # b(bl, p, a, br), r_ov[k+1](br, kr) -> t1(bl, p, a, kr)
        t1 = np.tensordot(psi_bra[k].conj(), r_ov[k + 1], axes=([3], [0]))
        # t1(bl, p, a, kr), kt(kl, p, a, kr) -> r_ov[k](bl, kl)
        r_ov[k] = np.tensordot(t1, phi_ket[k], axes=([1, 2, 3], [1, 2, 3]))

    vals = np.zeros(n, dtype=np.complex128)
    l_ov = np.ones((1, 1), dtype=np.complex128)
    for j in range(n):
        # l_ov(bl, kl), b*(bl, pb, a, br) -> lb(kl, pb, a, br)
        lb = np.tensordot(l_ov, psi_bra[j].conj(), axes=([0], [0]))
        # Apply op_a(pb, pk) on physical index
        lb_op = np.tensordot(lb, site_ops_a[j], axes=([1], [0]))  # (kl, a, br, pk)
        mid = np.tensordot(lb_op, phi_ket[j], axes=([0, 3, 1], [0, 1, 2]))  # (br, kr)
        vals[j] = np.sum(mid * r_ov[j + 1])
        if j < n - 1:
            l_ov = np.tensordot(lb, phi_ket[j], axes=([0, 1, 2], [0, 1, 2]))  # (br, kr)
    return vals


def _measure_multi_axes_sites_super_overlap_python(
    psi_bra: Sequence[np.ndarray],
    phi_ket: Sequence[np.ndarray],
    ops_axes: Sequence[Sequence[np.ndarray]],
) -> np.ndarray:
    """
    Evaluates `<Psi_bra | (A_{j, alpha, phys} (x) I_anc) | Phi_ket>` across ALL target axes
    `alpha = 0 .. n_axes-1` and ALL sites `j = 0 .. N-1` in a SINGLE `r_ov / l_ov` pass!
    Returns `vals` of shape `(n_axes, N)` `complex128`.
    """
    n = len(psi_bra)
    n_ax = len(ops_axes)
    r_ov: List[np.ndarray] = [np.ones((1, 1), dtype=np.complex128) for _ in range(n + 1)]
    for k in range(n - 1, 0, -1):
        t1 = np.tensordot(psi_bra[k].conj(), r_ov[k + 1], axes=([3], [0]))
        r_ov[k] = np.tensordot(t1, phi_ket[k], axes=([1, 2, 3], [1, 2, 3]))

    vals = np.zeros((n_ax, n), dtype=np.complex128)
    l_ov = np.ones((1, 1), dtype=np.complex128)
    for j in range(n):
        lb = np.tensordot(l_ov, psi_bra[j].conj(), axes=([0], [0]))
        for ax in range(n_ax):
            lb_op = np.tensordot(lb, ops_axes[ax][j], axes=([1], [0]))
            mid = np.tensordot(lb_op, phi_ket[j], axes=([0, 3, 1], [0, 1, 2]))
            vals[ax, j] = np.sum(mid * r_ov[j + 1])
        if j < n - 1:
            l_ov = np.tensordot(lb, phi_ket[j], axes=([0, 1, 2], [0, 1, 2]))
    return vals


def _update_left_super_mpo_env_py(
    l_env: np.ndarray,
    a_site: np.ndarray,
    w_mpo: np.ndarray,
    *,
    on_ancilla: bool = False,
) -> np.ndarray:
    t1 = np.tensordot(l_env, a_site.conj(), axes=([0], [0]))  # (wl, kl, p, anc, br)
    if not on_ancilla:
        t2 = np.tensordot(t1, w_mpo, axes=([0, 2], [0, 1]))  # (kl, anc, br, p', wr)
        return np.tensordot(t2, a_site, axes=([0, 3, 1], [0, 1, 2]))  # (br, wr, kr)
    t2 = np.tensordot(t1, w_mpo, axes=([0, 3], [0, 1]))  # (kl, p, br, anc', wr)
    return np.tensordot(t2, a_site, axes=([0, 1, 3], [0, 1, 2]))  # (br, wr, kr)


def _update_right_super_mpo_env_py(
    r_env: np.ndarray,
    a_site: np.ndarray,
    w_mpo: np.ndarray,
    *,
    on_ancilla: bool = False,
) -> np.ndarray:
    t1 = np.tensordot(a_site.conj(), r_env, axes=([3], [0]))  # (bl, p, anc, wr, kr)
    if not on_ancilla:
        t2 = np.tensordot(w_mpo, t1, axes=([1, 3], [1, 3]))  # (wl, p', bl, anc, kr)
        return np.tensordot(t2, a_site, axes=([1, 3, 4], [1, 2, 3])).transpose(1, 0, 2)  # (bl, wl, kl)
    t2 = np.tensordot(w_mpo, t1, axes=([1, 3], [2, 3]))  # (wl, anc', bl, p, kr)
    return np.tensordot(t2, a_site, axes=([3, 1, 4], [1, 2, 3])).transpose(1, 0, 2)  # (bl, wl, kl)


def _apply_two_site_super_heff_py(
    l_env: np.ndarray,
    w_l: np.ndarray,
    w_r: np.ndarray,
    r_env: np.ndarray,
    theta_6: np.ndarray,
    *,
    on_ancilla: bool = False,
) -> np.ndarray:
    # theta_6: (kl, pL, aL, pR, aR, kr)
    t1 = np.tensordot(l_env, theta_6, axes=([2], [0]))  # (bl, wl, pL, aL, pR, aR, kr)
    if not on_ancilla:
        t2 = np.tensordot(t1, w_l, axes=([1, 2], [0, 2]))  # (bl, aL, pR, aR, kr, pL', wm)
        t3 = np.tensordot(t2, w_r, axes=([6, 2], [0, 2]))  # (bl, aL, aR, kr, pL', pR', wr)
        t4 = np.tensordot(t3, r_env, axes=([6, 3], [1, 2]))  # (bl, aL, aR, pL', pR', br)
        return t4.transpose(0, 3, 1, 4, 2, 5)
    t2 = np.tensordot(t1, w_l, axes=([1, 3], [0, 2]))  # (bl, pL, pR, aR, kr, aL', wm)
    t3 = np.tensordot(t2, w_r, axes=([6, 3], [0, 2]))  # (bl, pL, pR, kr, aL', aR', wr)
    t4 = np.tensordot(t3, r_env, axes=([6, 3], [1, 2]))  # (bl, pL, pR, aL', aR', br)
    return t4.transpose(0, 1, 3, 2, 4, 5)


def _apply_one_site_super_heff_py(
    l_env: np.ndarray,
    w_c: np.ndarray,
    r_env: np.ndarray,
    c_4: np.ndarray,
    *,
    on_ancilla: bool = False,
) -> np.ndarray:
    t1 = np.tensordot(l_env, c_4, axes=([2], [0]))  # (bl, wl, p, a, kr)
    if not on_ancilla:
        t2 = np.tensordot(t1, w_c, axes=([1, 2], [0, 2]))  # (bl, a, kr, p', wr)
        t3 = np.tensordot(t2, r_env, axes=([4, 2], [1, 2]))  # (bl, a, p', br)
        return t3.transpose(0, 2, 1, 3)
    t2 = np.tensordot(t1, w_c, axes=([1, 3], [0, 2]))  # (bl, p, kr, a', wr)
    t3 = np.tensordot(t2, r_env, axes=([4, 2], [1, 2]))  # (bl, p, a', br)
    return t3


def _krylov_exp_unitary_hermitian_py(
    matvec_fn: Any,
    vec0: np.ndarray,
    dt_real: float,
    *,
    max_krylov: int = 12,
    tol: float = 1.0e-11,
) -> Tuple[np.ndarray, float]:
    """
    Computes `(vec_out / ||vec_out||, ln ||vec_out||)` for `vec_out = exp(-i * dt_real * L_eff) vec0`
    where `L_eff` is Hermitian (`dt_real` may be positive for forward 2-site or negative for backward 1-site).
    """
    orig_shape = vec0.shape
    v = vec0.reshape(-1).astype(np.complex128)
    nrm0 = float(np.linalg.norm(v))
    if nrm0 <= 1.0e-30:
        return vec0.copy(), -1.0e30
    q_cols: List[np.ndarray] = [v / nrm0]
    alphas: List[float] = []
    betas: List[float] = []

    m_lim = min(int(max_krylov), v.size)
    for step in range(m_lim):
        q_cur = q_cols[-1]
        w = matvec_fn(q_cur.reshape(orig_shape)).reshape(-1)
        if step > 0:
            w = w - betas[-1] * q_cols[-2]
        a_k = float(np.real(np.vdot(q_cur, w)))
        alphas.append(a_k)
        if step == m_lim - 1:
            break
        q_mat = np.column_stack(q_cols)
        w = w - q_mat @ (q_mat.conj().T @ w)
        w = w - q_mat @ (q_mat.conj().T @ w)
        b_k = float(np.linalg.norm(w))
        if b_k <= tol:
            break
        betas.append(b_k)
        q_cols.append(w / b_k)

    k_act = len(alphas)
    t_tri = np.diag(np.asarray(alphas, dtype=np.float64))
    if betas:
        b_arr = np.asarray(betas[: k_act - 1], dtype=np.float64)
        t_tri += np.diag(b_arr, k=1) + np.diag(b_arr, k=-1)
    ew, u_t = np.linalg.eigh(t_tri)
    phases = np.exp(-1j * float(dt_real) * ew)
    weights = u_t @ (phases * u_t[0, :].conj())
    out_flat = np.column_stack(q_cols[:k_act]) @ weights
    out_nrm = float(np.linalg.norm(out_flat))
    if out_nrm > 1.0e-30:
        out_flat = out_flat / out_nrm
    return out_flat.reshape(orig_shape), math.log(max(nrm0 * out_nrm, 1.0e-300))


def _w1_ancilla_zipup_super_sweep_py(
    tensors: List[np.ndarray],
    w_anc_tensors: Sequence[np.ndarray],
    *,
    chi_max: int,
) -> float:
    """Applies a Zaletel `W^I` MPO `[W_0, ..., W_{N-1}]` purely on the ancilla legs of `tensors`."""
    n = len(tensors)
    d = tensors[0].shape[1]
    log_norm = 0.0
    carry = np.ones((1, 1, 1), dtype=np.complex128)  # (c_old, wl, bl_prev)
    applied: List[np.ndarray] = []
    for i in range(n):
        t1 = np.tensordot(carry, tensors[i], axes=([2], [0]))  # (c_old, wl, p, anc, br)
        t2 = np.tensordot(t1, w_anc_tensors[i], axes=([1, 3], [0, 2]))  # (c_old, p, br, anc', wr)
        t3 = t2.transpose(0, 1, 3, 4, 2)  # (c_old, p, anc', wr, br)
        c_old = t3.shape[0]
        wr, br = t3.shape[3], t3.shape[4]
        if i < n - 1:
            mat = t3.reshape(c_old * d * d, wr * br)
            nrm = float(np.linalg.norm(mat))
            mat = mat / nrm
            log_norm += math.log(nrm)
            q_mat, r_mat = np.linalg.qr(mat, mode="reduced")
            k_new = q_mat.shape[1]
            applied.append(q_mat.reshape(c_old, d, d, k_new))
            carry = r_mat.reshape(k_new, wr, br)
        else:
            last = t3.reshape(c_old, d, d, wr * br)
            nrm = float(np.linalg.norm(last))
            applied.append(last / nrm)
            log_norm += math.log(nrm)

    for i in range(n - 2, -1, -1):
        theta_6 = np.tensordot(applied[i], applied[i + 1], axes=([3], [0]))
        al, ar, nrm_s, _, _ = _svd_split_super_two_site(theta_6, chi_max=chi_max, direction="left")
        applied[i] = al
        applied[i + 1] = ar
        log_norm += math.log(nrm_s)
    tensors[:] = applied
    return log_norm


def _evolve_barthel_wightman_correlator_python(
    ext: _ExtractedPhysicalHamiltonian,
    tfd_beta_state: Sequence[np.ndarray],
    *,
    source_site: int,
    source_op_b: np.ndarray,
    target_site_ops_a: Sequence[np.ndarray],
    dt_meV_inv: float,
    n_steps: int,
    n_sub: int = 1,
    chi_max: int,
    evolver: str,
    on_step_cb: Any = None,
    multi_target_ops_xyz: Sequence[Sequence[np.ndarray]] | None = None,
    diag_axis_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Pure-Python reference implementation of `evolve_barthel_wightman_correlator_cpp`.
    The two-site gates of TEBD are applied `n_sub` times per step, with `dt_meV_inv / n_sub`.
    Returns `(wightman_spacetime[(n_steps + 1, N)], half_cut_entropies[(n_steps + 1,)],
    max_bond_dims[(n_steps + 1,)], wightman_spacetime_axes[(n_ax, n_steps + 1, N) | None])`.
    """
    n = ext.num_sites
    d = ext.local_space.dim
    phi = [t.copy() for t in tfd_beta_state]
    # Apply B_{source,phys} (x) I_anc to site `source_site`
    phi[source_site] = np.einsum("pq,lqar->lpar", source_op_b, phi[source_site])

    out_gw = np.zeros((n_steps + 1, n), dtype=np.complex128)
    out_gw_axes = (
        np.zeros((len(multi_target_ops_xyz), n_steps + 1, n), dtype=np.complex128)
        if multi_target_ops_xyz is not None
        else None
    )
    out_hs = np.zeros(n_steps + 1, dtype=np.float64)
    out_chi = np.ones(n_steps + 1, dtype=np.int64)

    # Measure exact t = 0 overlap directly on un-truncated |Phi(0)> before right-to-left chi_max canonicalization
    if multi_target_ops_xyz is not None and out_gw_axes is not None:
        out_gw_axes[:, 0, :] = _measure_multi_axes_sites_super_overlap_python(
            tfd_beta_state, phi, multi_target_ops_xyz
        )
        out_gw[0] = out_gw_axes[int(diag_axis_idx), 0, :]
    else:
        out_gw[0] = _measure_all_sites_super_overlap_python(tfd_beta_state, phi, target_site_ops_a)

    log_phi_norm = 0.0
    for i in range(n - 2, -1, -1):
        th6 = np.tensordot(phi[i], phi[i + 1], axes=([3], [0]))
        if float(np.linalg.norm(th6)) <= 1.0e-30:
            return out_gw, out_hs, out_chi, out_gw_axes
        al, ar, nrm_s, _, _ = _svd_split_super_two_site(
            th6, chi_max=int(chi_max), direction="left"
        )
        phi[i] = al
        phi[i + 1] = ar
        log_phi_norm += math.log(nrm_s)

    out_chi[0] = max((int(phi[k].shape[3]) for k in range(n - 1)), default=1)

    use_tebd = evolver.startswith("tebd")
    bond_hs = _build_nn_bond_hamiltonians(ext) if use_tebd else []
    gates_phys: List[np.ndarray] = []
    gates_anc: List[np.ndarray] = []
    if use_tebd:
        for hb in bond_hs:
            ew, vecs = np.linalg.eigh(hb)
            gp = (vecs * np.exp(-0.5j * dt_meV_inv / n_sub * ew)[None, :]) @ vecs.conj().T
            ew_a, vecs_a = np.linalg.eigh(hb.conj())
            ga = (vecs_a * np.exp(+0.5j * dt_meV_inv / n_sub * ew_a)[None, :]) @ vecs_a.conj().T
            gates_phys.append(gp)
            gates_anc.append(ga)

    mpo_phys = ext.mpo_meV.tensors
    mpo_anc = [w.conj() for w in mpo_phys]
    mpo_anc_obj = LocalOperatorMPO(tensors=mpo_anc, spaces=ext.mpo_meV.spaces)
    ents = np.zeros(max(1, n - 1), dtype=np.float64)

    for step in range(1, n_steps + 1):
        stm_check_stopped()
        if use_tebd:
            for _ in range(n_sub):
                for i in range(n - 1):
                    th6 = np.tensordot(phi[i], phi[i + 1], axes=([3], [0]))  # (cl, pL, aL, pR, aR, cr)
                    cl, cr = th6.shape[0], th6.shape[5]
                    th_p = np.einsum("abcd,lcmdnr->lambnr", gates_phys[i].reshape(d, d, d, d), th6)
                    th_pa = np.einsum("abcd,lpcqdr->lpaqbr", gates_anc[i].reshape(d, d, d, d), th_p)
                    al, ar, nrm_s, s_vn, _ = _svd_split_super_two_site(
                        th_pa.reshape(cl, d, d, d, d, cr), chi_max=chi_max, direction="right"
                    )
                    phi[i], phi[i + 1] = al, ar
                    log_phi_norm += math.log(nrm_s)
                    ents[i] = s_vn
                for i in range(n - 2, -1, -1):
                    th6 = np.tensordot(phi[i], phi[i + 1], axes=([3], [0]))
                    cl, cr = th6.shape[0], th6.shape[5]
                    th_p = np.einsum("abcd,lcmdnr->lambnr", gates_phys[i].reshape(d, d, d, d), th6)
                    th_pa = np.einsum("abcd,lpcqdr->lpaqbr", gates_anc[i].reshape(d, d, d, d), th_p)
                    al, ar, nrm_s, s_vn, _ = _svd_split_super_two_site(
                        th_pa.reshape(cl, d, d, d, d, cr), chi_max=chi_max, direction="left"
                    )
                    phi[i], phi[i + 1] = al, ar
                    log_phi_norm += math.log(nrm_s)
                    ents[i] = s_vn
        else:
            cur_chi = max((int(phi[k].shape[3]) for k in range(n - 1)), default=1)
            if cur_chi < min(chi_max, 4):
                w1_sub = max(1, int(math.ceil(dt_meV_inv * ext.energy_scale_typical_meV / 0.04)))
                sdt = dt_meV_inv / float(w1_sub)
                for _ in range(w1_sub):
                    wp1 = _build_zaletel_w1_propagator_mpo(ext.mpo_meV, complex(-0.5 * sdt, +0.5 * sdt))
                    wp2 = _build_zaletel_w1_propagator_mpo(ext.mpo_meV, complex(+0.5 * sdt, +0.5 * sdt))
                    wa1 = _build_zaletel_w1_propagator_mpo(mpo_anc_obj, complex(-0.5 * sdt, -0.5 * sdt))
                    wa2 = _build_zaletel_w1_propagator_mpo(mpo_anc_obj, complex(+0.5 * sdt, -0.5 * sdt))
                    dl1, _, _ = _apply_mpo_zipup_and_compress(
                        phi, wp1, chi_max=min(2 * chi_max, chi_max + 6), ancilla_gauge="none",
                        u1_anc_sectors=None, n_disentangle_iters=0
                    )
                    dl2, _, _ = _apply_mpo_zipup_and_compress(
                        phi, wp2, chi_max=chi_max, ancilla_gauge="none",
                        u1_anc_sectors=None, n_disentangle_iters=0
                    )
                    dl3 = _w1_ancilla_zipup_super_sweep_py(phi, wa1, chi_max=min(2 * chi_max, chi_max + 6))
                    dl4 = _w1_ancilla_zipup_super_sweep_py(phi, wa2, chi_max=chi_max)
                    log_phi_norm += dl1 + dl2 + dl3 + dl4
            else:
                # 2-site symmetric Barthel Liouvillian TDVP: L = H_phys (x) I_anc - I_phys (x) H_anc^*
                dt_half = 0.5 * dt_meV_inv
                r_phys = [np.ones((1, 1, 1), dtype=np.complex128) for _ in range(n + 1)]
                r_anc = [np.ones((1, 1, 1), dtype=np.complex128) for _ in range(n + 1)]
                for k in range(n - 1, 0, -1):
                    r_phys[k] = _update_right_super_mpo_env_py(r_phys[k + 1], phi[k], mpo_phys[k], on_ancilla=False)
                    r_anc[k] = _update_right_super_mpo_env_py(r_anc[k + 1], phi[k], mpo_anc[k], on_ancilla=True)
                l_phys = [np.ones((1, 1, 1), dtype=np.complex128) for _ in range(n + 1)]
                l_anc = [np.ones((1, 1, 1), dtype=np.complex128) for _ in range(n + 1)]

                for i in range(n - 1):
                    th0 = np.tensordot(phi[i], phi[i + 1], axes=([3], [0]))

                    def _mv_2s_r(th_in: np.ndarray, idx: int = i) -> np.ndarray:
                        hp = _apply_two_site_super_heff_py(
                            l_phys[idx], mpo_phys[idx], mpo_phys[idx + 1], r_phys[idx + 2], th_in, on_ancilla=False
                        )
                        ha = _apply_two_site_super_heff_py(
                            l_anc[idx], mpo_anc[idx], mpo_anc[idx + 1], r_anc[idx + 2], th_in, on_ancilla=True
                        )
                        return hp - ha

                    th_ev, dl = _krylov_exp_unitary_hermitian_py(_mv_2s_r, th0, +dt_half)
                    log_phi_norm += dl
                    al, ar, nrm_s, s_vn, _ = _svd_split_super_two_site(th_ev, chi_max=chi_max, direction="right")
                    log_phi_norm += math.log(nrm_s)
                    ents[i] = s_vn
                    phi[i] = al
                    l_phys[i + 1] = _update_left_super_mpo_env_py(l_phys[i], phi[i], mpo_phys[i], on_ancilla=False)
                    l_anc[i + 1] = _update_left_super_mpo_env_py(l_anc[i], phi[i], mpo_anc[i], on_ancilla=True)
                    if i < n - 2:
                        def _mv_1s_r(c_in: np.ndarray, idx: int = i) -> np.ndarray:
                            hp1 = _apply_one_site_super_heff_py(
                                l_phys[idx + 1], mpo_phys[idx + 1], r_phys[idx + 2], c_in, on_ancilla=False
                            )
                            ha1 = _apply_one_site_super_heff_py(
                                l_anc[idx + 1], mpo_anc[idx + 1], r_anc[idx + 2], c_in, on_ancilla=True
                            )
                            return hp1 - ha1

                        ar, dl_b = _krylov_exp_unitary_hermitian_py(_mv_1s_r, ar, -dt_half)
                        log_phi_norm += dl_b
                    phi[i + 1] = ar

                for i in range(n - 2, -1, -1):
                    th0 = np.tensordot(phi[i], phi[i + 1], axes=([3], [0]))

                    def _mv_2s_l(th_in: np.ndarray, idx: int = i) -> np.ndarray:
                        hp = _apply_two_site_super_heff_py(
                            l_phys[idx], mpo_phys[idx], mpo_phys[idx + 1], r_phys[idx + 2], th_in, on_ancilla=False
                        )
                        ha = _apply_two_site_super_heff_py(
                            l_anc[idx], mpo_anc[idx], mpo_anc[idx + 1], r_anc[idx + 2], th_in, on_ancilla=True
                        )
                        return hp - ha

                    th_ev, dl = _krylov_exp_unitary_hermitian_py(_mv_2s_l, th0, +dt_half)
                    log_phi_norm += dl
                    al, ar, nrm_s, s_vn, _ = _svd_split_super_two_site(th_ev, chi_max=chi_max, direction="left")
                    log_phi_norm += math.log(nrm_s)
                    ents[i] = s_vn
                    phi[i + 1] = ar
                    r_phys[i + 1] = _update_right_super_mpo_env_py(
                        r_phys[i + 2], phi[i + 1], mpo_phys[i + 1], on_ancilla=False
                    )
                    r_anc[i + 1] = _update_right_super_mpo_env_py(
                        r_anc[i + 2], phi[i + 1], mpo_anc[i + 1], on_ancilla=True
                    )
                    if i > 0:
                        def _mv_1s_l(c_in: np.ndarray, idx: int = i) -> np.ndarray:
                            hp1 = _apply_one_site_super_heff_py(
                                l_phys[idx], mpo_phys[idx], r_phys[idx + 1], c_in, on_ancilla=False
                            )
                            ha1 = _apply_one_site_super_heff_py(
                                l_anc[idx], mpo_anc[idx], r_anc[idx + 1], c_in, on_ancilla=True
                            )
                            return hp1 - ha1

                        al, dl_b = _krylov_exp_unitary_hermitian_py(_mv_1s_l, al, -dt_half)
                        log_phi_norm += dl_b
                    phi[i] = al

        amp = math.exp(log_phi_norm)
        if multi_target_ops_xyz is not None and out_gw_axes is not None:
            out_gw_axes[:, step, :] = amp * _measure_multi_axes_sites_super_overlap_python(
                tfd_beta_state, phi, multi_target_ops_xyz
            )
            out_gw[step] = out_gw_axes[int(diag_axis_idx), step, :]
        else:
            out_gw[step] = amp * _measure_all_sites_super_overlap_python(tfd_beta_state, phi, target_site_ops_a)
        out_hs[step] = float(ents[(n - 1) // 2]) if n > 1 else 0.0
        out_chi[step] = max((int(phi[k].shape[3]) for k in range(n - 1)), default=1)
        if on_step_cb is not None:
            on_step_cb(step, float(np.real(out_gw[step, source_site])), float(out_hs[step]), int(out_chi[step]))

    return out_gw, out_hs, out_chi, out_gw_axes


# ============================================================================
# 3. Result Dataclass, Time-Frequency Conversion, and SI Moriya NMR `1 / T_1`
# ============================================================================


def _project_hermitian_3x3_psd(mat_batch: np.ndarray) -> np.ndarray:
    """Projects a batch `(..., 3, 3)` of complex matrices onto Hermitian positive-semidefinite matrices."""
    herm = 0.5 * (mat_batch + np.swapaxes(mat_batch.conj(), -1, -2))
    ew, ev = np.linalg.eigh(herm)
    ew_pos = np.maximum(0.0, ew)
    return np.einsum("...ik,...k,...jk->...ij", ev, ew_pos, ev.conj())


def _refuse_two_kinds_of_hyperfine_couplings(hyperfine_bonds: Any, hyperfine_T_per_muB: Any) -> None:
    if hyperfine_bonds is not None and hyperfine_T_per_muB is not None:
        raise ValueError(
            "Give hyperfine_bonds or hyperfine_T_per_muB, not both. With hyperfine_bonds the coupling of the nucleus to the moment of its own site "
            "is a bond with zero displacement."
        )


def _read_hyperfine_couplings(
    hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None, hyperfine_T_per_muB: Any, field_direction: Sequence[float], spatial_dim: int
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    """
    The displacements and hyperfine tensors [T / mu_B] of the moments that a nucleus feels (without bonds the one of its own site), the projector
    across the static field, and the weight of the components of a single moment in the rate [T^2 / mu_B^2].
    """
    _refuse_two_kinds_of_hyperfine_couplings(hyperfine_bonds, hyperfine_T_per_muB)
    given = hyperfine_bonds
    if given is None:
        given = [(np.zeros(spatial_dim), 1.0 if hyperfine_T_per_muB is None else hyperfine_T_per_muB)]
    along = np.asarray(field_direction, dtype=np.float64).reshape(3)
    along = along / max(float(np.linalg.norm(along)), 1.0e-15)
    across, seen, strength = np.eye(3) - np.outer(along, along), np.zeros((3, 3)), 0.0
    bonds = []
    for step, coupling in given:
        step, coupling = (np.asarray(x, dtype=np.float64) for x in (step, coupling))
        if step.size != spatial_dim:
            raise ValueError(f"Hyperfine bond displacement dim {step.size} != q_vectors spatial dim {spatial_dim}.")
        tensor = coupling.reshape(3, 3) if coupling.size == 9 else coupling * np.eye(3)
        seen += tensor.T @ across @ tensor
        strength += float(np.sum(tensor * tensor))
        bonds.append((step.reshape(-1), tensor))
    return bonds, across, seen if np.trace(seen) > 1.0e-12 * strength else np.zeros((3, 3))  # a field along the static one: only rounding is left


def _compute_si_moriya_nmr_t1(
    *,
    temperatures_K: np.ndarray,
    omegas_meV: np.ndarray,
    q_vectors: np.ndarray,
    components: Sequence[str],
    wightman_qt_3: np.ndarray | None,  # shape (n_T, 3, n_q, n_steps + 1) or None when evaluating from S(q, w)
    times_meV_inv: np.ndarray,
    eta_meV: float,
    sqw_3_at_w0: np.ndarray | None = None,  # optional diagonal shape (n_T, 3, n_q) [mu_B^2 / meV]
    wightman_tensor_qt_33: np.ndarray | None = None,  # full 3x3 shape (n_T, 3, 3, n_q, n_steps + 1)
    wightman_loc_tensor_33: np.ndarray | None = None,  # optional direct on-site 3x3 shape (n_T, 3, 3, n_steps + 1)
    wightman_hyperfine_field_33: np.ndarray | None = None,  # optional direct real-space C^B_{ab}(t) (n_T, 3, 3, n_steps + 1)
    sqw_tensor_33_at_w0: np.ndarray | None = None,  # optional full 3x3 shape (n_T, 3, 3, n_q) [mu_B^2 / meV]
    use_off_diagonal_correlations: bool = True,
    isotope: str = "63Cu",
    hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None = None,
    hyperfine_T_per_muB: Any = None,
    field_direction: Sequence[float] = (0.0, 0.0, 1.0),
    larmor_freq_MHz: float = 0.0,
    g_tensor_for_spin_obs: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Evaluates the SI-unit-converted nuclear spin-lattice relaxation rate `1 / T_1(T)` [`s^-1`]
    and `1 / (T_1 T)(T)` [`(s * K)^-1`] using the **full 3x3 Hermitian PSD dynamical moment
    correlation tensor** `S_{m, ab}(q, omega_0; T)` (including off-diagonal `xy, yz, zx` cross
    correlations from DM interactions, Kitaev-`Gamma` exchange, tilted CEF `g`-tensors, and
    tilted external fields):
        `S_{B_perp}(omega_0; T) [T^2 / meV] = (1 / N_q) sum_q Re Tr[P_perp A(q) S_m(q, omega_0; T) A(q)^dag]`,
        `1 / T_1(T) [s^-1] = 0.5 * gamma_rad^2 * HBAR_MEV_S * S_{B_perp}(omega_0; T)`.

    Also computes `inv_t1_diagonal_only_s_inv` (omitting `alpha != beta` cross-terms) and
    `off_diagonal_contribution_s_inv` (`inv_t1_s_inv - inv_t1_diagonal_only_s_inv`) for direct audit.
    Note: on finite clusters with discrete excitation poles, low-frequency spectral weight near
    `omega_0 -> 0` depends on `(N, eta_meV)`, requiring `(N, eta)` extrapolation for absolute values.
    `resolution` (`_Resolution`) tells how much; it is None where only spectra are given. `form_factor_of_one_moment` [T^2 / mu_B^2] is the
    (3, 3) weight of the components of a single moment in the rate, `sum_delta A_delta^T P_perp A_delta`.
    """
    iso = get_nuclear_isotope(isotope)
    qs = np.asarray(q_vectors, dtype=np.float64)
    if qs.ndim == 1:
        qs = qs[:, None]
    n_q, spatial_dim = qs.shape
    _ = int(temperatures_K.size)

    bonds_list, p_perp, seen = _read_hyperfine_couplings(hyperfine_bonds, hyperfine_T_per_muB, field_direction, spatial_dim)
    g_spin_mat = (
        np.asarray(g_tensor_for_spin_obs, dtype=np.float64).reshape(3, 3)
        if g_tensor_for_spin_obs is not None
        else None
    )
    a_q = np.zeros((n_q, 3, 3), dtype=np.complex128)
    for d_vec, a_mat in bonds_list:
        if g_spin_mat is not None:
            a_mat = a_mat @ g_spin_mat
        phase = np.exp(+1j * (qs @ d_vec))
        a_q += phase[:, None, None] * a_mat[None, :, :]

    # Isotropic reference form factor Tr(P_perp @ A(q) @ A(q)^dag)
    aa_dag = np.einsum("qab,qcb->qac", a_q, a_q.conj())
    f_perp_iso = np.real(np.einsum("ab,qba->q", p_perp, aa_dag))

    # Full 3x3 Hermitian PSD form-factor matrix W_q = A(q)^dag @ P_perp @ A(q) [shape (n_q, 3, 3)]
    pa = np.einsum("ab,qbc->qac", p_perp, a_q)
    w_q_mat = np.einsum("qca,qcb->qab", a_q.conj(), pa)  # (n_q, 3, 3) Hermitian PSD
    w_q_comp = np.maximum(0.0, np.real(np.diagonal(w_q_mat, axis1=1, axis2=2)))  # (n_q, 3)

    omega0_meV = abs(float(larmor_freq_MHz)) / MEV_TO_MHZ
    has_full_tensor = (sqw_tensor_33_at_w0 is not None) or (wightman_tensor_qt_33 is not None)
    _ = omegas_meV, components

    # The correlation function of the hyperfine field across the static one, with all components and with the diagonal ones only. No clipping of
    # single q-points: on open or inhomogeneous clusters, cross-site terms cancel only in the average over q.
    full: np.ndarray | None = None  # (n_T, n_times)
    diagonal: np.ndarray | None = None
    if wightman_hyperfine_field_33 is not None:
        # Directly in real space, C^B_{ab}(t) = sum_{j,j'} (A_j C_{j,j'}(t) A_{j'}^T)_{ab}: exact on any cluster (custom graphs, vacancies,
        # several sublattices, open chains, rings).
        full = np.einsum("ba,tabs->ts", p_perp, wightman_hyperfine_field_33)
        diagonal = np.einsum("a,taas->ts", np.diag(p_perp), wightman_hyperfine_field_33)
    elif hyperfine_bonds is None and wightman_loc_tensor_33 is not None:
        full = np.einsum("ba,tabs->ts", w_q_mat[0], wightman_loc_tensor_33)  # q-independent A_0^dag P_perp A_0
        diagonal = np.einsum("a,taas->ts", w_q_comp[0], wightman_loc_tensor_33)
    elif wightman_tensor_qt_33 is not None or wightman_qt_3 is not None:
        if wightman_tensor_qt_33 is not None:  # Tr[W_q C(q, t)] = sum_{a, b} W_{q, ba} C_{ab}(q, t)
            full = np.einsum("qba,tabqs->ts", w_q_mat, wightman_tensor_qt_33) / n_q
        if wightman_qt_3 is not None:
            diagonal = np.einsum("qa,taqs->ts", w_q_comp, wightman_qt_3) / n_q
        else:
            diagonal = np.einsum("qa,taaqs->ts", w_q_comp, wightman_tensor_qt_33) / n_q
        if full is None:
            full = diagonal

    resolution: _Resolution | None = None
    if full is not None and diagonal is not None:
        full, diagonal = (np.real(x * np.exp(1j * omega0_meV * times_meV_inv)) for x in (full, diagonal))
        s_b_perp_full, s_b_perp_diag = (np.maximum(0.0, x @ _weights_of_the_times(times_meV_inv, eta_meV)) for x in (full, diagonal))
        resolution = _resolution_of_a_rate(full if use_off_diagonal_correlations else diagonal, times_meV_inv, eta_meV)
    elif sqw_3_at_w0 is not None or sqw_tensor_33_at_w0 is not None:
        tensor = None if sqw_tensor_33_at_w0 is None else np.asarray(sqw_tensor_33_at_w0, dtype=np.complex128)
        parts = np.real(np.einsum("taaq->taq", tensor)) if sqw_3_at_w0 is None else np.asarray(sqw_3_at_w0, dtype=np.float64)
        s_b_perp_diag = np.maximum(0.0, np.einsum("qa,taq->t", w_q_comp, parts) / n_q)
        s_b_perp_full = s_b_perp_diag if tensor is None else np.maximum(0.0, np.real(np.einsum("qba,tabq->t", w_q_mat, tensor)) / n_q)
    else:
        raise ValueError("Either wightman_qt_3 / wightman_tensor_qt_33 or sqw_3_at_w0 / sqw_tensor_33_at_w0 is required.")

    s_b_perp = s_b_perp_full if bool(use_off_diagonal_correlations) else s_b_perp_diag
    gamma_rad_s_T = 2.0 * math.pi * 1.0e6 * float(iso.gamma_MHz_per_T)
    pref_si = 0.5 * (gamma_rad_s_T * gamma_rad_s_T) * HBAR_MEV_S
    inv_t1 = pref_si * s_b_perp
    inv_t1_diag = pref_si * s_b_perp_diag
    inv_t1_full = pref_si * s_b_perp_full
    inv_t1_t = inv_t1 / temperatures_K
    return {
        "isotope": iso.symbol,
        "spin_I": iso.spin,
        "gamma_MHz_per_T": iso.gamma_MHz_per_T,
        "larmor_freq_MHz": float(larmor_freq_MHz),
        "omega0_meV": omega0_meV,
        "used_full_3x3_tensor": bool(use_off_diagonal_correlations and has_full_tensor),
        "form_factor_perp": f_perp_iso,
        "mean_form_factor_perp": float(np.mean(f_perp_iso)),
        "form_factor_of_one_moment": seen,
        "transverse_field_noise_T2_per_meV": s_b_perp,
        "inv_t1_s_inv": inv_t1,
        "inv_t1_T_s_inv_K_inv": inv_t1_t,
        "inv_t1_diagonal_only_s_inv": inv_t1_diag,
        "inv_t1_full_tensor_s_inv": inv_t1_full,
        "off_diagonal_contribution_s_inv": inv_t1_full - inv_t1_diag,
        "resolution": resolution,
    }


def _log_slope(rate: np.ndarray, broader: np.ndarray, ratio: float) -> np.ndarray:
    """`d ln(rate) / d ln(eta)` from the rates with the broadenings eta and `ratio * eta`; NaN where a rate is zero."""
    a, b = np.asarray(rate, dtype=np.float64), np.asarray(broader, dtype=np.float64)
    good = (a > 0.0) & (b > 0.0)
    return np.where(good, np.log(np.where(good, b, 1.0) / np.where(good, a, 1.0)) / math.log(ratio), np.nan)


_NV_INDEX = "the NV relaxation index"


def _nv_rates(
    spec: Any, q_vectors: np.ndarray, wightman_qt: np.ndarray, times_meV_inv: np.ndarray, eta_meV: float, standoff_angstrom: float
) -> Tuple[np.ndarray, _Resolution]:
    """
    The NV relaxation index at every temperature, from `S(q, w = 0)` summed over the components of `wightman_qt` `(n_T, n_c, n_q, n_times)`
    and broadened by `eta_meV`, and its resolution (as for 1 / T1).
    """
    q_inv_angstrom = _scale_q_vectors_to_inv_angstrom(spec, q_vectors)

    def index(elastic: np.ndarray) -> float:
        return float(nv_stray_field_t1_rate(q_inv_angstrom, elastic, standoff_angstrom)["nv_relaxation_rate_index"])

    signal = np.real(wightman_qt)
    elastic = np.sum(np.maximum(0.0, signal @ _weights_of_the_times(times_meV_inv, eta_meV)), axis=1)
    rates = np.array([index(x) for x in elastic], dtype=np.float64)
    weights = np.array([index(x) for x in np.eye(len(q_inv_angstrom))])  # the index is linear in S(q)
    return rates, _resolution_of_a_rate(np.einsum("q,tcqs->ts", weights, signal), times_meV_inv, eta_meV)


_SAVED_WITHOUT_ITS_LATTICE = "This result knows its sites, but not where its lattice repeats itself: an older version has saved it. Repeat the run."


@dataclass
class FiniteTDynamicsResult:
    """
    Finite-temperature dynamical spin/magnetic-moment correlation result (`S(q, omega; T)`,
    `chi''(q, omega; T)`, `source_sites`-pinned FDT Kubo sum rule, and SI-unit-converted Moriya
    NMR `1 / T_1(T)` [`s^-1`]).

    Notes:
      - `chi_kubo_sum_rule_emu_per_mol` integrates the `q = 0` FDT sum rule of the `source_sites`-averaged
        correlator `(1 / |S|) sum_{r0 in S} sum_j C_{j, r0}(t; T)` (plus `vv_diag` when `observable='magnetic_moment'`).
        On a translation-invariant ring all sites are equivalent and this estimates bulk `chi_{aa}(T)` up to
        finite-`t_max` / Gaussian window `eta_broadening_meV` bias; on an open or inhomogeneous cluster with a
        single `source_site` (`source_sites='auto'` or `'center'`), it yields the site-pinned local susceptibility
        `chi_{r0, tot}(T)` rather than the uniform bulk average (pass `source_sites='all'` or use
        `run_purification_thermodynamics` / `run_ftlm_thermodynamics` for uniform bulk `chi(T)`).
      - `nmr_inv_t1_s_inv` converts the **full 3x3 Hermitian PSD moment correlation tensor**
        `S_{ab}(q, omega_0; T)` (including off-diagonal `xy, yz, zx` terms) to exact SI units (`s^-1`)
        while also exposing `nmr_inv_t1_diagonal_only_s_inv` and `nmr_off_diagonal_t1_contribution_s_inv`,
        carrying finite-cluster `(N, eta_broadening_meV)` resolution dependence near `omega_0 -> 0`.
    """

    method_used: str
    backend_used: str
    observable: str
    num_sites: int
    local_dim: int
    chi_cool: int
    chi_dyn: int
    evolver_used: str
    temperatures_K: np.ndarray
    times_meV_inv: np.ndarray
    omegas_meV: np.ndarray
    q_vectors: np.ndarray
    source_sites: Tuple[int, ...]
    components: Tuple[str, ...]
    eta_broadening_meV: float
    wightman_qt: np.ndarray  # (n_T, n_comp, n_q, n_steps + 1) complex128
    wightman_local_t: np.ndarray  # (n_T, n_comp, n_steps + 1) complex128
    wightman_spacetime: np.ndarray  # (n_T, n_comp, n_sources, n_steps + 1, num_sites) complex128
    wightman_qw: np.ndarray  # (n_T, n_comp, n_q, n_omega) float64
    sqw_components: np.ndarray  # (n_T, n_comp, n_q, n_omega) float64
    sqw_total: np.ndarray  # (n_T, n_q, n_omega) float64
    chi_imag_components: np.ndarray  # (n_T, n_comp, n_q, n_omega) float64
    chi_kubo_sum_rule_emu_per_mol: np.ndarray  # (n_T, n_comp) float64
    detailed_balance_max_rel_error: float
    half_cut_entropy_max: np.ndarray  # (n_T,) float64
    max_bond_dim_used: np.ndarray  # (n_T,) int64
    wightman_tensor_qt: np.ndarray | None = None  # (n_T, 3, 3, n_q, n_steps + 1) complex128
    wightman_tensor_spacetime: np.ndarray | None = None  # (n_T, 3, 3, n_sources, n_steps + 1, num_sites) complex128
    sqw_tensor: np.ndarray | None = None  # (n_T, 3, 3, n_q, n_omega) complex128 Hermitian PSD
    chi_imag_tensor: np.ndarray | None = None  # (n_T, 3, 3, n_q, n_omega) complex128
    chi_kubo_sum_rule_tensor_emu_per_mol: np.ndarray | None = None  # (n_T, 3, 3) float64
    tensor_kms_antisym_error: float | None = None
    nmr_isotope: str | None = None
    nmr_larmor_freq_MHz: float = 0.0
    nmr_form_factor_perp: np.ndarray | None = None
    nmr_inv_t1_s_inv: np.ndarray | None = None
    nmr_inv_t1_T_s_inv_K_inv: np.ndarray | None = None
    nmr_inv_t1_diagonal_only_s_inv: np.ndarray | None = None
    nmr_off_diagonal_t1_contribution_s_inv: np.ndarray | None = None
    nv_relaxation_rate_index: np.ndarray | None = None
    elapsed_s: float = 0.0
    _wightman_qt_full3: np.ndarray | None = None  # cached 3-axis (n_T, 3, n_q, n_steps + 1)
    _wightman_tensor_qt_full33: np.ndarray | None = None  # cached 3x3 (n_T, 3, 3, n_q, n_steps + 1)
    _wightman_loc_tensor33: np.ndarray | None = None  # cached on-site 3x3 (n_T, 3, 3, n_steps + 1), mean over sites
    _resolved_g_tensor: np.ndarray | None = None
    _site_positions: np.ndarray | None = None
    _lattice: _Lattice | None = None
    _is_ti_cluster: bool = False
    _lattice_to_spin_rotation: np.ndarray | None = None  # from the axes of q to the spin axes (None: the same axes)
    _compact_source_sites: Tuple[int, ...] | None = None
    # Column k on the last axis of `wightman_spacetime` and `wightman_tensor_spacetime` is the site `site_numbers[k]`
    # of the full lattice (vacancies are left out; `optimize_1d_ordering` changes the order).
    site_numbers: Tuple[int, ...] | None = None
    # Broadening of 1 / T1 and of the NV index. It is narrower than that of the spectrum where weak couplings decide the rate.
    nmr_eta_broadening_meV: float | None = None
    # With a default broadening: the weak couplings that matter for the relaxation rates (`_EnergyScales`), for the warning of `compute_nmr_t1`
    _slow_couplings_meV: _SlowCouplings | None = None
    # Static susceptibility at every q (Hermitian in ab, without the Van Vleck part), its estimated error, and its part without the elastic
    # line (the limit w -> 0 of the response), each (n_T, 3, 3, n_q)
    _chi_static_tensor: Tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    _wightman_tensor_neg_qt: np.ndarray | None = None  # C_{ab}(-q, t; T) in the shape of `wightman_tensor_qt`, for `_response_in_time`
    # For `cluster_perturbation_susceptibility`, whatever the observable: `_g_tensors_of_the_sites`, and the Van Vleck susceptibility in emu/mol
    _site_g_tensors: np.ndarray | None = None
    _van_vleck_chi_emu_per_mol: np.ndarray | None = None

    @property
    def _eta_of_the_rates(self) -> float:
        """Broadening [meV] of the rates of the run, or that of the spectrum if the run was made without a rate."""
        return float(self.eta_broadening_meV if self.nmr_eta_broadening_meV is None else self.nmr_eta_broadening_meV)

    @property
    def _sources_of_the_rates(self) -> Tuple[int, ...]:
        """The source sites, as columns of the time functions. The mean over them is the mean over the sites of the lattice."""
        return tuple(self.source_sites if self._compact_source_sites is None else self._compact_source_sites)

    def _rates_in_space(self, weights: np.ndarray, omegas_meV: Sequence[float]) -> Tuple[np.ndarray, List[_Resolution]] | None:
        """
        Relaxation rates `sum_{j, a, b} M_ab(j, s) S_ab(j, s; w)`, mean over the source sites s, with the broadening of `compute_nmr_t1`, for the
        weights `(n_rates, 3, 3, n_sites, n_sources)` and the frequency of each rate. Shape `(n_rates, n_T)`, and the resolution of each rate.
        None if the run has no time functions of all pairs of components in space.
        """
        in_space = self.wightman_tensor_spacetime
        if in_space is None:
            return None
        in_space = in_space[:, :, :, : weights.shape[-1]]
        turn = np.exp(1j * np.multiply.outer(np.asarray(omegas_meV, dtype=np.float64), self.times_meV_inv))
        signals = np.real(np.einsum("kabjs,Tabstj->kTt", weights, in_space, optimize=True) * turn[:, None]) / weights.shape[-1]
        return self._rates_of_signals(signals)

    def _rates_of_kernels(self, kernels: np.ndarray, omegas_meV: Sequence[float]) -> Tuple[np.ndarray, List[_Resolution]] | None:
        """The same as `_rates_in_space` for rates `sum_q Tr[K(q) S(q, w)]` with the kernels `(n_rates, n_q, 3, 3)`."""
        if self.wightman_tensor_qt is None:
            return None
        turn = np.exp(1j * np.multiply.outer(np.asarray(omegas_meV, dtype=np.float64), self.times_meV_inv))
        return self._rates_of_signals(np.real(np.einsum("kqba,tabqs->kts", kernels, self.wightman_tensor_qt) * turn[:, None]))

    def _rates_of_signals(self, signals: np.ndarray) -> Tuple[np.ndarray, List[_Resolution]]:
        rates = np.maximum(0.0, signals @ _weights_of_the_times(self.times_meV_inv, self._eta_of_the_rates))
        return rates, [_resolution_of_a_rate(x, self.times_meV_inv, self._eta_of_the_rates) for x in signals]

    def compute_nmr_t1(
        self,
        isotope: str = "63Cu",
        *,
        hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None = None,
        hyperfine_T_per_muB: Any = None,
        field_direction: Sequence[float] = (0.0, 0.0, 1.0),
        larmor_freq_MHz: float = 0.0,
        use_off_diagonal_correlations: bool = True,
    ) -> Dict[str, Any]:
        """
        Projects this dynamical correlation result onto any nuclear isotope and real-space
        transferred hyperfine form factor `A(q) = sum_delta A_delta exp(+i q . delta)` without
        re-running real-time evolution (contracting the full 3x3 `S_{ab}(q, omega_0; T)` tensor
        by default when available, or diagonal-only when `use_off_diagonal_correlations=False`).

        The broadening is that of the rates of the run (`nmr_eta_broadening_meV`), or that of the spectrum if the run was made without a
        rate. Where weak couplings decide the rate, give the run a rate (`nmr_isotope`), so that its default times follow them.
        """
        out = self._nmr_t1(
            isotope,
            hyperfine_bonds=hyperfine_bonds,
            hyperfine_T_per_muB=hyperfine_T_per_muB,
            field_direction=field_direction,
            larmor_freq_MHz=larmor_freq_MHz,
            use_off_diagonal_correlations=use_off_diagonal_correlations,
        )
        if self._slow_couplings_meV is not None:
            _warn_if_the_broadening_sets_the_rate(
                out["resolution"],
                self.temperatures_K,
                self._eta_of_the_rates,
                self._slow_couplings_meV,
                "compute_nmr_t1",
                seen=out["form_factor_of_one_moment"],
                sites=self._compact_source_sites if hyperfine_bonds is None else None,
            )
        return out

    def _nmr_t1(
        self,
        isotope: str,
        *,
        hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None = None,
        hyperfine_T_per_muB: Any = None,
        field_direction: Sequence[float] = (0.0, 0.0, 1.0),
        larmor_freq_MHz: float = 0.0,
        use_off_diagonal_correlations: bool = True,
    ) -> Dict[str, Any]:
        """`compute_nmr_t1` without its warning."""
        is_mag_obs = read_observable(self.observable) == "magnetic_moment"
        g_spin = None if is_mag_obs else (
            self._resolved_g_tensor if self._resolved_g_tensor is not None else 2.0 * np.eye(3, dtype=np.float64)
        )
        if self._wightman_qt_full3 is not None:
            w3 = self._wightman_qt_full3
        else:
            # Verify all required transverse spin components perpendicular to field_direction are present!
            b_vec = np.asarray(field_direction, dtype=np.float64).reshape(3)
            b_hat = b_vec / max(float(np.linalg.norm(b_vec)), 1.0e-15)
            p_perp = np.eye(3, dtype=np.float64) - np.outer(b_hat, b_hat)
            present_axes = set(str(c).strip().lower() for c in self.components)
            ax_names = ("x", "y", "z")
            missing = [
                ax_names[a]
                for a in range(3)
                if float(np.linalg.norm(p_perp[:, a])) > 1.0e-12 and ax_names[a] not in present_axes
            ]
            if missing:
                raise ValueError(
                    f"Cannot compute NMR 1/T_1 for field_direction={tuple(field_direction)}: "
                    f"required transverse spin components {missing} are missing from computed components {self.components}."
                )
            n_t, _, n_q, n_st = self.wightman_qt.shape
            w3 = np.zeros((n_t, 3, n_q, n_st), dtype=np.complex128)
            ax_map = {"x": 0, "y": 1, "z": 2}
            for idx_c, cname in enumerate(self.components):
                w3[:, ax_map[cname]] = self.wightman_qt[:, idx_c]
        w33 = (
            self._wightman_tensor_qt_full33
            if self._wightman_tensor_qt_full33 is not None
            else self.wightman_tensor_qt
        )
        loc33 = self._wightman_loc_tensor33
        if loc33 is None and hyperfine_bonds is None:
            if self.wightman_local_t is not None and (not use_off_diagonal_correlations or w33 is None):
                n_t_loc, _, n_st_loc = self.wightman_local_t.shape
                loc33 = np.zeros((n_t_loc, 3, 3, n_st_loc), dtype=np.complex128)
                ax_map_loc = {"x": 0, "y": 1, "z": 2}
                for idx_c, cname in enumerate(self.components):
                    c_ax = ax_map_loc.get(str(cname).strip().lower())
                    if c_ax is not None:
                        loc33[:, c_ax, c_ax, :] = self.wightman_local_t[:, idx_c, :]
            elif not _is_complete_reciprocal_mesh(self.q_vectors, self._site_positions, int(self.num_sites)):
                raise ValueError(
                    "On-site NMR 1/T_1 requires either the cached on-site correlation tensor "
                    "or a complete Brillouin-zone q-mesh."
                )

        hf_field_33: np.ndarray | None = None
        if hyperfine_bonds is not None:
            positions, lattice, is_ti = self._site_positions, self._lattice, bool(self._is_ti_cluster)
            if positions is not None:
                if lattice is None:
                    raise ValueError(_SAVED_WITHOUT_ITS_LATTICE)
                sources = self._sources_of_the_rates
                places = _resolve_hyperfine_site_clusters(
                    positions,
                    sources,
                    int(self.num_sites),
                    hyperfine_bonds,
                    lattice.periods,
                    g_spin_mat=g_spin,
                    explicit_source_sites=(len(sources) == 1 and not is_ti),
                )
                if self.wightman_tensor_spacetime is not None:
                    hf_field_33 = _field_at_a_nucleus(places, self.wightman_tensor_spacetime, positions, lattice, sources, is_ti=is_ti)
            if hf_field_33 is None:
                _refuse_a_mean_over_other_sites(self.q_vectors, positions, int(self.num_sites), lattice, hyperfine_bonds, is_ti=is_ti)
        return _compute_si_moriya_nmr_t1(
            temperatures_K=self.temperatures_K,
            omegas_meV=self.omegas_meV,
            q_vectors=self.q_vectors,
            components=("x", "y", "z"),
            wightman_qt_3=w3,
            wightman_tensor_qt_33=w33,
            wightman_loc_tensor_33=loc33,
            wightman_hyperfine_field_33=hf_field_33,
            use_off_diagonal_correlations=use_off_diagonal_correlations,
            times_meV_inv=self.times_meV_inv,
            eta_meV=self._eta_of_the_rates,
            isotope=isotope,
            hyperfine_bonds=hyperfine_bonds,
            hyperfine_T_per_muB=hyperfine_T_per_muB,
            field_direction=field_direction,
            larmor_freq_MHz=larmor_freq_MHz,
            g_tensor_for_spin_obs=g_spin,
        )

    def to_summary_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "method_used": self.method_used,
            "backend_used": self.backend_used,
            "observable": self.observable,
            "num_sites": self.num_sites,
            "local_dim": self.local_dim,
            "chi_cool": self.chi_cool,
            "chi_dyn": self.chi_dyn,
            "evolver_used": self.evolver_used,
            "temperatures_K": self.temperatures_K.tolist(),
            "omegas_meV": self.omegas_meV.tolist(),
            "q_vectors": self.q_vectors.tolist(),
            "source_sites": list(self.source_sites),
            "site_numbers": None if self.site_numbers is None else list(self.site_numbers),
            "components": list(self.components),
            "eta_broadening_meV": self.eta_broadening_meV,
            "sqw_total": self.sqw_total.tolist(),
            "chi_kubo_sum_rule_emu_per_mol": self.chi_kubo_sum_rule_emu_per_mol.tolist(),
            "detailed_balance_max_rel_error": self.detailed_balance_max_rel_error,
            "half_cut_entropy_max": self.half_cut_entropy_max.tolist(),
            "max_bond_dim_used": self.max_bond_dim_used.tolist(),
            "elapsed_s": round(self.elapsed_s, 4),
        }
        if self.chi_kubo_sum_rule_tensor_emu_per_mol is not None:
            out["chi_kubo_sum_rule_tensor_emu_per_mol"] = self.chi_kubo_sum_rule_tensor_emu_per_mol.tolist()
            out["has_full_3x3_sqw_tensor"] = self.sqw_tensor is not None
            out["tensor_kms_antisym_error"] = self.tensor_kms_antisym_error
        if self.nmr_inv_t1_s_inv is not None:
            out["nmr_t1"] = {
                "isotope": self.nmr_isotope,
                "larmor_freq_MHz": self.nmr_larmor_freq_MHz,
                "eta_broadening_meV": self.nmr_eta_broadening_meV,
                "form_factor_perp": (
                    self.nmr_form_factor_perp.tolist() if self.nmr_form_factor_perp is not None else None
                ),
                "inv_t1_s_inv": self.nmr_inv_t1_s_inv.tolist(),
                "inv_t1_T_s_inv_K_inv": (
                    self.nmr_inv_t1_T_s_inv_K_inv.tolist()
                    if self.nmr_inv_t1_T_s_inv_K_inv is not None
                    else None
                ),
                "inv_t1_diagonal_only_s_inv": (
                    self.nmr_inv_t1_diagonal_only_s_inv.tolist()
                    if self.nmr_inv_t1_diagonal_only_s_inv is not None
                    else None
                ),
                "off_diagonal_contribution_s_inv": (
                    self.nmr_off_diagonal_t1_contribution_s_inv.tolist()
                    if self.nmr_off_diagonal_t1_contribution_s_inv is not None
                    else None
                ),
            }
        if self.nv_relaxation_rate_index is not None:
            out["nv_relaxation_rate_index"] = self.nv_relaxation_rate_index.tolist()
        return out


# ============================================================================
# 4. Shared Wightman(t) -> S(q, omega; T) & Deconvolved Kubo Sum-Rule Converter
# ============================================================================


def _same_for_the_cluster(q_vectors: np.ndarray, wanted: np.ndarray, positions: np.ndarray | None) -> np.ndarray:
    """
    For each row of `wanted` the index of the wave vector with the same correlations, -1 if there is none: the one that gives the sites the same phases,
    which have no unit of length, relative to the first site. Without `positions`, those of a lattice with the constant 1.
    """
    places = np.vstack((np.zeros(q_vectors.shape[1]), np.eye(q_vectors.shape[1]))) if positions is None else np.asarray(positions, dtype=np.float64)
    steps = (places - places[0]).T
    phases, others = np.exp(1.0j * (q_vectors @ steps)), np.exp(1.0j * (wanted @ steps))
    mixed = np.exp(1.0j * np.arange(steps.shape[1]) ** 2) / steps.shape[1]  # makes one number of a row: only rows with nearly the same one are compared
    keys, looked_for, found = (phases @ mixed).real, (others @ mixed).real, np.full(len(wanted), -1, dtype=np.int64)
    order = np.argsort(keys, kind="stable")
    first, last = (np.searchsorted(keys[order], looked_for + shift) for shift in (-2.0e-7, 2.0e-7))
    for k in np.flatnonzero(last > first):
        some = np.sort(order[first[k] : last[k]])
        apart = np.max(np.abs(phases[some] - others[k]), axis=1)
        if np.min(apart) <= 1.0e-7:
            found[k] = some[np.argmin(apart)]
    return found


def _broadened_kms_residual(
    wightman_qt: np.ndarray,  # (n_T, n_c, n_q, n_st) greater correlator C(q, t >= 0; T)
    temperatures_K: np.ndarray,
    times_meV_inv: np.ndarray,
    omegas_meV: np.ndarray,
    q_vectors: np.ndarray,
    eta_meV: float,
    positions: np.ndarray | None = None,
) -> float:
    """
    Detailed balance tested on the RAW (unclipped) spectra, not on a quantity built to satisfy it.

    With the Gaussian time window `exp(-(eta t)^2 / 2)` the spectrum is the exact one convolved with a
    Gaussian of width `eta`, and KMS `S(-q, -w) = exp(-beta w) S(q, w)` becomes, exactly,
        `S_eta(-q, -(v + d)) = exp(-beta v) S_eta(q, v - d)`,   `d = beta eta^2 / 2`.
    Both sides are evaluated directly from `C(q, t)` at the shifted frequencies (no interpolation) for
    `v >= 0`, so the factor never amplifies. Returns `max |lhs - rhs| / max_w |S(q, w)|` over all `T` and
    components and every `q` whose `-q` is on the list. The residual is zero for an exact thermal correlator
    with a window that has decayed by `t_max`; it grows with the window truncation `exp(-(eta t_max)^2 / 2)`
    and with any error of the real-time evolution or of the thermal state.
    """
    n_t, n_c, n_q, n_st = wightman_qt.shape
    partner = _same_for_the_cluster(q_vectors, -q_vectors, positions)
    if not np.any(partner >= 0) or n_st < 2:
        return float("nan")
    dt = float(times_meV_inv[1] - times_meV_inv[0])
    trap_w = np.full(n_st, 2.0 * dt, dtype=np.float64)
    trap_w[0] = dt
    trap_w[-1] = dt
    w_win = np.exp(-0.5 * ((eta_meV * times_meV_inv) ** 2)) * trap_w
    v_raw = np.asarray(omegas_meV, dtype=np.float64)
    if v_raw.size == 0:
        return 0.0
    v = v_raw[v_raw >= 0.0]
    if v.size == 0:
        v = np.abs(v_raw)
    exp_grid = np.exp(+1j * np.outer(times_meV_inv, omegas_meV))
    worst_rel = 0.0
    for ti, t_k in enumerate(np.asarray(temperatures_K, dtype=np.float64)):
        beta = 1.0 / (KB_MEV_PER_K * float(t_k))
        d_sh = 0.5 * beta * eta_meV * eta_meV
        c_w = wightman_qt[ti] * w_win[None, None, :]
        s_grid = np.real(c_w @ exp_grid)
        s_lhs = np.real(c_w @ np.exp(-1j * np.outer(times_meV_inv, v + d_sh)))
        s_rhs = np.real(c_w @ np.exp(+1j * np.outer(times_meV_inv, v - d_sh)))
        damp = np.exp(-beta * v)
        for iq in range(n_q):
            jq = int(partner[iq])
            if jq < 0:
                continue
            scale = float(np.max(np.abs(s_grid[:, iq, :])))
            if scale <= 1.0e-300:
                continue
            diff = float(np.max(np.abs(s_lhs[:, jq, :] - damp[None, :] * s_rhs[:, iq, :])))
            worst_rel = max(worst_rel, diff / scale)
    return float(worst_rel)


def _wightman_time_to_frequency_spectra(
    *,
    wightman_qt: np.ndarray,  # (n_T, n_comp, n_q, n_steps + 1): physical greater correlator C(q, t; T) = <dO_q(t) dO_q^dag(0)>_T
    temperatures_K: np.ndarray,
    times_meV_inv: np.ndarray,
    omegas_meV: np.ndarray,
    q_vectors: np.ndarray,
    eta_meV: float,
    vv_diag_emu_per_mol: np.ndarray,  # (n_comp,)
    wightman_neg_qt: np.ndarray | None = None,  # optional exact C(-q, t; T) of shape (n_T, n_comp, n_q, n_steps + 1)
    positions: np.ndarray | None = None,  # of the sites
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Transforms the physical greater real-time correlator
        `C_{aa}(q, t >= 0; T) = (1 / Z) Tr[exp(-beta H) dO_{q,a}(t) dO_{q,a}^dag(0)]`
    into `(wightman_qw, sqw_components, chi_imag_components, chi_kubo_sum_rule_emu_per_mol,
    detailed_balance_max_rel_error)` WITHOUT any `exp(+beta * omega / 2)` noise amplification!

    Key exact identities:
      1. For `A = dO_{q,a}`, `(Tr[rho A(t) A^dag(0)])^* == Tr[rho A(-t) A^dag(0)]`, so
         `C_{aa}(+q, -t; T) == (C_{aa}(+q, +t; T))^*` at the **same** `+q`!
      2. Therefore:
             `S_{aa}(q, omega; T) = 2 Re int_0^{t_max} dt W(t) exp(+i omega t) C_{aa}(q, t; T)`
         directly, with zero exponential overflow at low `T` or high `omega`!
      3. By the Fluctuation-Dissipation Theorem,
             `chi''_{aa}(q, omega; T) = 0.5 * [S_{aa}(q, +omega; T) - S_{aa}(-q, -omega; T)]`,
             `G^W_{aa}(q, omega; T)   = exp(-beta * omega / 2) * S_{aa}(q, omega; T)`
         (evaluated safely as `sqrt(S(q, +w) * S(-q, -w))` or damped by `exp(-beta*w/2)`).

    The static susceptibility at `q = 0` (NaN if `q = 0` is absent) comes from the times, not from the broadened spectrum
    (`_static_susceptibility`). On clusters with local source sites it can be negative.
    """
    n_t, n_c, n_q, n_st = wightman_qt.shape

    neg_q_idx = _same_for_the_cluster(q_vectors, -q_vectors, positions)
    found_neg_q = neg_q_idx >= 0
    if wightman_neg_qt is None and not bool(np.all(found_neg_q)):
        raise ValueError(
            "Cannot evaluate chi''(q, omega) without -q correlators: q_vectors is missing -q partners "
            "and wightman_neg_qt was not provided."
        )

    win = np.exp(-0.5 * ((eta_meV * times_meV_inv) ** 2))
    dt = float(times_meV_inv[1] - times_meV_inv[0]) if n_st > 1 else 1.0
    trap_w = np.full(n_st, 2.0 * dt, dtype=np.float64)
    trap_w[0] = dt
    if n_st > 1:
        trap_w[-1] = dt
    w_win = win * trap_w  # (n_st,)

    exp_pos = np.exp(+1j * np.outer(times_meV_inv, omegas_meV))  # (n_st, n_w)
    exp_neg = np.conj(exp_pos)  # exp(-1j * t * w), independent of whether -w is in omegas_meV!
    w_qt_win = wightman_qt * w_win[None, None, None, :]
    sqw_raw = np.real(w_qt_win @ exp_pos)
    sqw_comp = np.maximum(0.0, sqw_raw)

    # chi''(q, w; T) = 0.5 * (S(q, w; T) - S(-q, -w; T))
    if wightman_neg_qt is not None:
        w_neg_qt_win = wightman_neg_qt * w_win[None, None, None, :]
        sqw_neg_qw = np.maximum(0.0, np.real(w_neg_qt_win @ exp_neg))
    else:
        sqw_neg_w = np.maximum(0.0, np.real(w_qt_win @ exp_neg))
        sqw_neg_qw = sqw_neg_w[:, :, neg_q_idx, :]
    chi_im = 0.5 * (sqw_comp - sqw_neg_qw)
    # Symmetric Wightman spectrum G^W(q, w; T) = sqrt(S(q, +w; T) * S(-q, -w; T)) (100% overflow-free!)
    gw_sym = np.sqrt(np.maximum(0.0, sqw_comp * sqw_neg_qw))

    q0_idx = int(_same_for_the_cluster(q_vectors, np.zeros((1, q_vectors.shape[1])), positions)[0])
    chi_sum_emu = np.full((n_t, n_c), np.nan, dtype=np.float64)
    if q0_idx >= 0:
        chi_ion, _ = _static_susceptibility(wightman_qt[:, :, q0_idx, :], times_meV_inv, temperatures_K)
        chi_sum_emu = CHI_ION_MEV_TO_EMU_PER_MOL * chi_ion + np.asarray(vv_diag_emu_per_mol, dtype=np.float64)

    # Detailed balance on the raw spectra (the antisymmetry of chi'' = (S(q, w) - S(-q, -w)) / 2 that was
    # reported here before holds by construction and could not fail).
    kms_err = _broadened_kms_residual(wightman_qt, temperatures_K, times_meV_inv, omegas_meV, q_vectors, float(eta_meV), positions)

    return gw_sym, sqw_comp, chi_im, chi_sum_emu, kms_err


def _tensor_spectrum(wightman_tensor_qt: np.ndarray, times_meV_inv: np.ndarray, omegas_meV: np.ndarray, eta_meV: float) -> np.ndarray:
    """
    `S_{ab}(q, w; T)` of shape `(n_T, 3, 3, n_q, n_omega)`, Hermitian and positive semidefinite, from `C_{ab}(q, t >= 0; T)` of shape
    `(n_T, 3, 3, n_q, n_times)` with the Gaussian broadening `eta_meV`.
    """
    n_st = int(times_meV_inv.size)
    step = np.full(n_st, float(times_meV_inv[1] - times_meV_inv[0]) if n_st > 1 else 0.5, dtype=np.float64)
    if n_st > 1:
        step[[0, -1]] *= 0.5
    window = np.exp(-0.5 * (eta_meV * times_meV_inv) ** 2) * step
    one_sided = (wightman_tensor_qt * window) @ np.exp(1j * np.outer(times_meV_inv, omegas_meV))
    one_sided = one_sided.transpose(0, 3, 4, 1, 2)  # (n_T, n_q, n_omega, 3, 3)
    return _project_hermitian_3x3_psd(one_sided + np.swapaxes(one_sided.conj(), -1, -2)).transpose(0, 3, 4, 1, 2)


def _steps_of_the_times(times_meV_inv: np.ndarray) -> np.ndarray:
    """Weights of an integral from zero to the last time: trapezoids with Gregory's corrections at the ends (error of the order step^4)."""
    n = int(times_meV_inv.size)
    steps = np.full(n, float(times_meV_inv[1] - times_meV_inv[0]) if n > 1 else 0.5, dtype=np.float64)
    if n > 6:
        steps[[0, 1, 2, -3, -2, -1]] *= [3.0 / 8.0, 7.0 / 6.0, 23.0 / 24.0, 23.0 / 24.0, 7.0 / 6.0, 3.0 / 8.0]
    elif n > 1:
        steps[[0, -1]] *= 0.5
    return steps


def _response_in_time(wightman_tensor_qt: np.ndarray, wightman_tensor_neg_qt: np.ndarray) -> np.ndarray:
    """
    Response without broadening `X_{ab}(q, t; T) = i [C_{ab}(q, t) - C_{ab}(-q, t)^*]`, from `C(q, t)` and `C(-q, t)` of shape
    `(n_T, 3, 3, n_q, n_times)`: `chi_{ab}(q, z) = int_0^inf dt exp(i z t) X_{ab}(q, t)` for `Im z > 0`.
    """
    return 1.0j * (wightman_tensor_qt - np.conj(wightman_tensor_neg_qt))


def _with_detailed_balance(
    wightman_tensor_qt: np.ndarray, wightman_tensor_neg_qt: np.ndarray, times_meV_inv: np.ndarray, temperatures_K: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    `C_{ab}(q, t)` and `C_{ab}(-q, t)`, both `(n_T, 3, 3, n_q, n_times)`, of a run with statistical noise, with exact detailed balance at the
    temperatures T > 5 / t_max.

    `chi''` and every response come from the commutator `<[A(t), B]>`, the difference of two correlations that are equal up to a part of the
    order of w / T. At high temperature it is smaller than their noise. The mean of both, the anticommutator `G(t)`, has no such problem,
    and the fluctuation-dissipation theorem gives the rest: `S(w) = G(w) [1 + tanh(w / 2 T)]`. For this, G has to be known for a few 1 / T
    before and behind each time. Behind the last time it is continued by its reflection in the last point, which fades into the mean.
    On exact runs of several hundred random clusters at T > 5 / t_max this changed S by less than 0.4 % and chi'' by less than 1 % with
    eta * t_max = 2.6, and each of them by up to 4 % with 1.3.
    """
    n = int(times_meV_inv.size)
    out, out_neg = wightman_tensor_qt.copy(), wightman_tensor_neg_qt.copy()
    if n < 3:
        return out, out_neg
    half_w = math.pi * np.fft.fftfreq(4 * (n - 1), float(times_meV_inv[1] - times_meV_inv[0]))  # w / 2, with the sign of exp(-i w t)
    half_w[2 * (n - 1)] = 0.0  # the largest frequency stands for both signs
    fade = np.cos(0.5 * math.pi * np.arange(1, n) / (n - 1)) ** 2
    for ti, temperature in enumerate(KB_MEV_PER_K * np.asarray(temperatures_K, dtype=np.float64)):
        if temperature * float(times_meV_inv[-1]) <= 5.0:
            continue
        for iq in range(out.shape[3]):
            g = 0.5 * (out[ti, :, :, iq] + np.conj(out_neg[ti, :, :, iq]))
            mean = np.mean(g, axis=-1, keepdims=True)
            mean = 0.5 * (mean + np.conj(np.swapaxes(mean, 0, 1)))
            g = np.concatenate([g, fade * (2.0 * g[..., -1:] - g[..., -2::-1]) + (1.0 - fade) * mean], axis=-1)  # 0 ... 2 t_max
            g = np.concatenate([g, np.conj(np.swapaxes(g[..., -2:0:-1], 0, 1))], axis=-1)  # G(-t) is the Hermitian conjugate of G(t)
            spectrum, factor = np.fft.fft(g, axis=-1), np.tanh(-half_w / temperature)
            out[ti, :, :, iq] = np.fft.ifft(spectrum * (1.0 + factor), axis=-1)[..., :n]
            out_neg[ti, :, :, iq] = np.conj(np.fft.ifft(spectrum * (1.0 - factor), axis=-1)[..., :n])
    return out, out_neg


def _wightman_tensor_time_to_frequency_spectra(
    *,
    wightman_tensor_qt: np.ndarray,  # (n_T, 3, 3, n_q, n_steps + 1) complex128
    temperatures_K: np.ndarray,
    times_meV_inv: np.ndarray,
    omegas_meV: np.ndarray,
    q_vectors: np.ndarray,
    eta_meV: float,
    vv_tensor_emu_per_mol: np.ndarray,  # (3, 3) float64
    wightman_tensor_neg_qt: np.ndarray | None = None,  # optional exact C_{ab}(-q, t; T)
    positions: np.ndarray | None = None,  # of the sites
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Transforms the full 3x3 real-time physical greater correlation tensor
        `C_{ab}(q, t >= 0; T) = (1 / Z) Tr[e^{-beta H} dO_{q, a}(t) dO_{q, b}^dag(0)]`
    into `(sqw_tensor, chi_imag_tensor, chi_kubo_sum_rule_tensor_emu_per_mol, tensor_kms_antisym_error, chi_static)`
    using the exact off-diagonal conjugate-transpose time-reversal identity:
        `C_{ab}(+q, -t; T) == (C_{ba}(+q, +t; T))^*`!

    Hence the two-sided Fourier integral `int_{-t_max}^{+t_max} dt W(t) e^{+i w t} C_{ab}(q, t; T)`
    equals `F_{ab}(q, w; T) + (F_{ba}(q, w; T))^*` where `F_{ab}` is the one-sided `[0, t_max]`
    half-endpoint trapezoidal Fourier integral — strictly Hermitian at every `(T, q, w)` and
    projected onto 3x3 Hermitian positive-semidefinite matrices `S(q, w; T) >= 0`!

    `chi_static` holds the static susceptibility at every q, a Hermitian matrix in ab, its estimated error, and its part without the elastic
    line, each `(n_T, 3, 3, n_q)`, in the unit of the correlations per meV and without the Van Vleck part. Its imaginary part is not zero
    for clusters without inversion, for instance with a Dzyaloshinskii-Moriya exchange. It comes from the times (`_static_susceptibility`),
    because the broadening of the spectrum raises the part of lines at a few times its width, by up to 28 %.
    """
    n_t, _, _, n_q, _ = wightman_tensor_qt.shape

    neg_q_idx = _same_for_the_cluster(q_vectors, -q_vectors, positions)
    found_neg_q = neg_q_idx >= 0
    if wightman_tensor_neg_qt is None and not bool(np.all(found_neg_q)):
        raise ValueError(
            "Cannot evaluate tensor chi''(q, omega) without -q correlators: q_vectors is missing -q partners "
            "and wightman_tensor_neg_qt was not provided."
        )

    # Full 3x3 dissipative susceptibility tensor:
    # chi''_{ab}(q, +w; T) = 0.5 * [S_{ab}(q, +w; T) - S_{ba}(-q, -w; T)]
    # One temperature after the other: on the way a spectrum takes several times the memory of the result.
    sqw_ten = np.empty(wightman_tensor_qt.shape[:-1] + (int(np.size(omegas_meV)),), dtype=np.complex128)
    chi_im_ten = np.empty_like(sqw_ten)
    for ti in range(n_t):
        here = slice(ti, ti + 1)
        sqw_ten[here] = _tensor_spectrum(wightman_tensor_qt[here], times_meV_inv, omegas_meV, eta_meV)
        if wightman_tensor_neg_qt is not None:
            sqw_neg = _tensor_spectrum(wightman_tensor_neg_qt[here], times_meV_inv, -omegas_meV, eta_meV)
        else:
            sqw_neg = _tensor_spectrum(wightman_tensor_qt[here], times_meV_inv, -omegas_meV, eta_meV)[:, :, :, neg_q_idx, :]
        chi_im_ten[here] = 0.5 * (sqw_ten[here] - np.swapaxes(sqw_neg, 1, 2))

    # Static isothermal susceptibility. With detailed balance, S_{ba}(-q, -w) = exp(-beta w) S_{ab}(q, w), it is the integral of
    # [S_{ab}(q, w) + S_{ba}(-q, -w)] tanh(beta w / 2) / w, and in time the second term is the conjugate of C_{ab}(-q, t). The real
    # part is symmetric in ab: the mean over q and -q and over ab and ba. The imaginary part is antisymmetric in ab and in q.
    static = _static_susceptibility(wightman_tensor_qt, times_meV_inv, temperatures_K)
    if wightman_tensor_neg_qt is not None:
        static_neg = _static_susceptibility(wightman_tensor_neg_qt, times_meV_inv, temperatures_K)
        odd = np.imag(wightman_tensor_qt - wightman_tensor_neg_qt)
    else:
        static_neg = (static[0][..., neg_q_idx], static[1][..., neg_q_idx])
        odd = np.imag(wightman_tensor_qt - wightman_tensor_qt[:, :, :, neg_q_idx, :])
    chi_even, error_even = (0.25 * (x + y + np.swapaxes(x + y, 1, 2)) for x, y in zip(static, static_neg))
    chi_odd, error_odd = _static_susceptibility(0.25 * (odd - np.swapaxes(odd, 1, 2)), times_meV_inv, temperatures_K)
    chi_static, chi_static_error = chi_even + 1.0j * chi_odd, np.hypot(error_even, error_odd)

    # Its part without the elastic line: the mean of int_0^t X over the window, with an elastic line that is not negative
    neg_qt = wightman_tensor_qt[:, :, :, neg_q_idx, :] if wightman_tensor_neg_qt is None else wightman_tensor_neg_qt
    fall = np.cos(0.5 * math.pi * np.linspace(0.0, 1.0, int(times_meV_inv.size))) ** 2
    moving = _response_in_time(wightman_tensor_qt, neg_qt) @ (fall * _steps_of_the_times(times_meV_inv))
    elastic = np.moveaxis(chi_static - 0.5 * (moving + np.swapaxes(moving.conj(), 1, 2)), 3, 1)
    chi_moving = chi_static - np.moveaxis(_project_hermitian_3x3_psd(elastic), 1, 3)

    # The same at q = 0, with the Van Vleck part
    q0_idx = int(_same_for_the_cluster(q_vectors, np.zeros((1, q_vectors.shape[1])), positions)[0])
    chi_ten_emu = np.full((n_t, 3, 3), np.nan, dtype=np.float64)
    if q0_idx >= 0:
        vv_33 = np.asarray(vv_tensor_emu_per_mol, dtype=np.float64).reshape(3, 3)
        chi_ten_emu = CHI_ION_MEV_TO_EMU_PER_MOL * chi_even[..., q0_idx] + vv_33

    # Detailed balance of the diagonal components on the raw spectra (the former chi'' antisymmetry was an identity).
    diag_qt = np.stack([wightman_tensor_qt[:, a, a] for a in range(3)], axis=1)
    fdt_ten_err = _broadened_kms_residual(diag_qt, temperatures_K, times_meV_inv, omegas_meV, q_vectors, float(eta_meV), positions)

    return sqw_ten, chi_im_ten, chi_ten_emu, fdt_ten_err, (chi_static, chi_static_error, chi_moving)


# ============================================================================
# 5. Exact Full-Spectrum Lehmann Solver (`dim <= 1,024`)
# ============================================================================


def _kubo_kernel(levels: np.ndarray, beta: float) -> np.ndarray:
    """`(p_n - p_m) / (E_m - E_n)`, `beta (p_n + p_m) / 2` for equal levels: with it, `sum_nm K_nm A_nm B_mn` is a static susceptibility."""
    weights = np.exp(-beta * (levels - levels.min()))
    p = weights / np.sum(weights)
    distance = levels[None, :] - levels[:, None]
    near = np.abs(distance) * beta < 1.0e-7
    return np.where(near, 0.5 * beta * (p[:, None] + p[None, :]), (p[:, None] - p[None, :]) / np.where(near, 1.0, distance))


def _sum_over_levels(weights: np.ndarray, levels_n: np.ndarray, levels_m: np.ndarray, times: np.ndarray) -> np.ndarray:
    """
    `sum_{n m} weights[..., n, m] exp(i (E_n - E_m) t)` for every time, shape `(..., n_times)`, without an array of times x levels x levels.
    """
    phases_n = np.exp(1j * np.outer(levels_n, times))
    phases_m = np.exp(-1j * np.outer(levels_m, times))
    return np.sum(phases_n * (weights @ phases_m), axis=-2)


def exact_lehmann_dynamical_spin_correlations(
    spec: Any,
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    t_max_meV_inv: float = _DefaultFloat(8.0),
    dt_meV_inv: float = _DefaultFloat(0.08),
    eta_broadening_meV: float | None = None,
    q_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
    source_sites: Sequence[int] | str = "auto",
    components: Sequence[str | int] = ("x", "y", "z"),
    observable: str = "magnetic_moment",
    energy_unit: str | None = None,
    g_tensor: np.ndarray | None = None,
    nmr_isotope: str | None = None,
    hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None = None,
    hyperfine_T_per_muB: Any = None,
    field_direction: Sequence[float] = (0.0, 0.0, 1.0),
    larmor_freq_MHz: float = 0.0,
    use_off_diagonal_correlations: bool = True,
    nv_standoff_angstrom: float | None = None,
) -> FiniteTDynamicsResult:
    """
    Exact full-spectrum (`dim <= 4,096`) Lehmann finite-temperature dynamical spin/moment
    correlation engine evaluating exact connected 3x3 `C_{ab}(q, t; T)`, `S_{ab}(q, omega; T)`,
    `chi''_{ab}(q, omega; T)`, and SI-unit-converted tensorial Moriya NMR `1 / T_1(T)` [`s^-1`].
    The time window, step and broadening are read as in `run_finite_t_spin_dynamics`.
    """
    _refuse_two_kinds_of_hyperfine_couplings(hyperfine_bonds, hyperfine_T_per_muB)
    t0 = time.perf_counter()
    observable = read_observable(observable)
    is_custom_lme = hasattr(spec, "to_extracted_purification_hamiltonian")
    sp = spec if is_custom_lme else SpinModelSpec.of(spec)
    if getattr(sp, "family", None) == "tj_lattice" or type(sp).__name__ == "TJLatticeModel":
        raise ValueError("The sum over exact levels has no t-J models. Use run_finite_t_spin_dynamics(..., method='barthel_tfd').")
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must be a non-empty array of strictly positive temperatures [K].")

    e_unit = coupling_unit(sp, energy_unit)
    e_scale = energy_to_mev(1.0, e_unit)

    ext = _extract_purification_hamiltonian(sp, energy_scale_meV=e_scale, g_tensor_override=g_tensor)
    n_sites = ext.num_sites
    d = ext.local_space.dim
    dim_full = d ** n_sites
    if dim_full > 4096:
        raise ValueError(
            f"exact_lehmann_dynamical_spin_correlations limited to dim <= 4,096 (got dim = {dim_full}); "
            f"use run_finite_t_spin_dynamics(..., method='barthel_tfd')."
        )

    if hasattr(sp, "build_dense_hamiltonian_meV"):
        h_dense = sp.build_dense_hamiltonian_meV()
    elif sp.is_spin1:
        _, _, _, _, build_dense = _build_spin1_operators(sp, energy_scale_meV=e_scale, g_tensor_override=g_tensor)
        assert build_dense is not None
        h_dense = build_dense()
    else:
        _, _, _, _, build_dense = _build_spin_half_operators(sp, energy_scale_meV=e_scale, g_tensor_override=g_tensor)
        assert build_dense is not None
        h_dense = build_dense()
    mean_d = float(np.real(np.trace(h_dense))) / float(dim_full)
    h_sh = h_dense - mean_d * np.eye(dim_full, dtype=h_dense.dtype)
    if float(np.max(np.abs(np.imag(h_sh)))) <= 1.0e-15:
        w_eig, v_r = np.linalg.eigh(np.real(h_sh))
        v_eig = v_r.astype(np.complex128)
    else:
        try:
            w_eig, v_eig = np.linalg.eigh(h_sh)
        except np.linalg.LinAlgError:
            a_r, b_i = np.real(h_sh), np.imag(h_sh)
            w2, u2 = np.linalg.eigh(np.block([[a_r, -b_i], [b_i, a_r]]))
            w_eig = w2[0::2]
            v_eig = u2[:dim_full, 0::2] + 1.0j * u2[dim_full:, 0::2]
    e_raw = np.asarray(w_eig + mean_d, dtype=np.float64)
    e_rel = e_raw - float(e_raw[0])
    spectral_span = float(e_rel[-1] - e_rel[0])

    pos, q_def, auto_srcs = _extract_lattice_geometry(sp, n_sites)
    qs = _read_q_vectors(q_def if q_vectors is None else q_vectors, pos.shape[1])
    has_nmr_req_pre = nmr_isotope is not None or hyperfine_bonds is not None or hyperfine_T_per_muB is not None
    explicit_src_ex = not isinstance(source_sites, str)
    srcs, reported_srcs_ex = _resolve_source_sites(
        sp,
        n_sites,
        source_sites,
        auto_srcs,
        warn_non_ti_subset=(not has_nmr_req_pre),
        q_vectors=qs,
    )
    lattice_ex = _lattice_of(sp, n_sites, pos.shape[1], None if q_vectors is None else qs)
    period_vecs_ex = lattice_ex.periods
    is_ti_ex = _is_translation_invariant_cluster(sp, n_sites)

    comp_names, comp_idxs = _resolve_component_indices(components)
    need_all3 = (
        len(comp_idxs) == 3
        or nmr_isotope is not None
        or hyperfine_bonds is not None
        or hyperfine_T_per_muB is not None
    )
    active_axes = (0, 1, 2) if need_all3 else comp_idxs
    ops_xyz = _build_local_observable_site_ops(sp, ext, observable=observable)

    scales = _EnergyScales.of(ext)
    default_eta = eta_broadening_meV is None or isinstance(eta_broadening_meV, _DefaultFloat)
    default_times = default_eta and isinstance(t_max_meV_inv, _DefaultFloat)
    t_max_meV_inv, dt_meV_inv, eta_broadening_meV, eta_rate = scales.time_grid(
        t_max_meV_inv,
        dt_meV_inv,
        eta_broadening_meV,
        omegas_meV,
        rate=has_nmr_req_pre or nv_standoff_angstrom is not None,
        span=spectral_span,
    )
    n_steps = max(1, int(round(t_max_meV_inv / dt_meV_inv)))
    times = np.arange(n_steps + 1, dtype=np.float64) * dt_meV_inv
    t_tot = float(times[-1])
    if eta_broadening_meV is not None:
        eta_val = float(eta_broadening_meV)
        if not default_times:
            _warn_if_the_times_are_short_for_eta(eta_val, times, "finite-T spin dynamics")
    else:
        eta_val = 2.6 / max(t_tot, 0.5 / max(1.0, scales.factor))
    eta_rate = eta_val if eta_rate is None else float(eta_rate)
    if omegas_meV is None:
        w_lim = min(max(6.0 * scales.factor, 1.35 * spectral_span), math.pi / dt_meV_inv)
        omegas = _default_frequencies(w_lim, eta_val, scales.highest, "finite-T spin dynamics (exact_lehmann)")
    else:
        omegas = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(omegas)):
            raise ValueError("omegas_meV must contain only finite values.")

    # Precompute site operators in eigenbasis: O_{j, alpha}^{(eig)} = V^dag (I_{d^j} x O_{j,a} x I_{d^{N-1-j}}) V
    site_ops_eig: Dict[Tuple[int, int], np.ndarray] = {}
    for ax in active_axes:
        for j in range(n_sites):
            op_loc = ops_xyz[ax][j]
            d_left = d ** j
            d_right = d ** (n_sites - 1 - j)
            v_reshaped = v_eig.reshape(d_left, d, d_right, dim_full)
            ov = np.einsum("pq,lqrn->lprn", op_loc, v_reshaped).reshape(dim_full, dim_full)
            site_ops_eig[(ax, j)] = v_eig.conj().T @ ov

    n_t = int(temps.size)
    n_q = int(qs.shape[0])
    n_src = len(srcs)
    gw_spacetime_map: Dict[int, np.ndarray] = {
        ax: np.zeros((n_t, n_src, n_steps + 1, n_sites), dtype=np.complex128) for ax in active_axes
    }
    gw_qt_map: Dict[int, np.ndarray] = {
        ax: np.zeros((n_t, n_q, n_steps + 1), dtype=np.complex128) for ax in active_axes
    }
    gw_loc_map: Dict[int, np.ndarray] = {
        ax: np.zeros((n_t, n_steps + 1), dtype=np.complex128) for ax in active_axes
    }
    gw_ten_st = (
        np.zeros((n_t, 3, 3, n_src, n_steps + 1, n_sites), dtype=np.complex128) if need_all3 else None
    )
    gw_ten_qt = np.zeros((n_t, 3, 3, n_q, n_steps + 1), dtype=np.complex128) if need_all3 else None

    phases_pos_arr = np.stack(
        [np.exp(-1j * (qs @ (pos - pos[r0][None, :]).T)) for r0 in srcs],
        axis=0,
    )  # (n_src, n_q, N)
    phases_neg_arr = np.conj(phases_pos_arr)
    gw_qt_neg_map: Dict[int, np.ndarray] = {
        ax: np.zeros((n_t, n_q, n_steps + 1), dtype=np.complex128) for ax in active_axes
    }
    gw_ten_neg_qt = np.zeros((n_t, 3, 3, n_q, n_steps + 1), dtype=np.complex128) if need_all3 else None
    # Static susceptibility of every site with every source: the whole, and the part of the pairs of levels that are not equal
    static_st, moving_st = (np.zeros((n_t, 3, 3, n_src, n_sites), dtype=np.complex128) for _ in range(2))
    unequal = np.abs(e_rel[None, :] - e_rel[:, None]) > 1.0e-9 * float(np.max(e_rel))

    for ti, t_k in enumerate(temps):
        stm_check_stopped()
        beta = 1.0 / (KB_MEV_PER_K * float(t_k))
        boltz = np.exp(-beta * e_rel)
        p_n = boltz / float(np.sum(boltz))
        p_mat = p_n[:, None]  # (dim, 1)
        kubo = _kubo_kernel(e_rel, beta)

        exp_vals_ax: Dict[int, np.ndarray] = {
            ax: np.array(
                [float(np.sum(p_n * np.real(np.diag(site_ops_eig[(ax, j)])))) for j in range(n_sites)],
                dtype=np.float64,
            )
            for ax in active_axes
        }

        if need_all3 and gw_ten_st is not None and gw_ten_qt is not None and gw_ten_neg_qt is not None:
            for b_ax in (0, 1, 2):
                for s_i, r0 in enumerate(srcs):
                    b_mat = site_ops_eig[(b_ax, r0)]
                    c_nm = p_mat * b_mat.T  # p_n * <m | B_{r0, b} | n>
                    k_nm = (kubo * b_mat.T).reshape(-1)
                    k_moving = k_nm * unequal.reshape(-1)
                    for a_ax in (0, 1, 2):
                        disc_vec = exp_vals_ax[a_ax] * exp_vals_ax[b_ax][r0]
                        static_st[ti, a_ax, b_ax, s_i] = [site_ops_eig[(a_ax, j)].reshape(-1) @ k_nm for j in range(n_sites)] - beta * disc_vec
                        moving_st[ti, a_ax, b_ax, s_i] = [site_ops_eig[(a_ax, j)].reshape(-1) @ k_moving for j in range(n_sites)]
                        vals_tj = (
                            np.stack([_sum_over_levels(site_ops_eig[(a_ax, j)] * c_nm, e_rel, e_rel, times) for j in range(n_sites)], axis=1)
                            - disc_vec[None, :]
                        )
                        gw_ten_st[ti, a_ax, b_ax, s_i] = vals_tj
                        if a_ax == b_ax:
                            gw_spacetime_map[a_ax][ti, s_i] = vals_tj

            gw_ten_qt[ti] = np.einsum("sqj,abstj->abqt", phases_pos_arr, gw_ten_st[ti]) / float(n_src)
            gw_ten_neg_qt[ti] = np.einsum("sqj,abstj->abqt", phases_neg_arr, gw_ten_st[ti]) / float(n_src)
            for ax in (0, 1, 2):
                gw_qt_map[ax][ti] = gw_ten_qt[ti, ax, ax]
                gw_qt_neg_map[ax][ti] = gw_ten_neg_qt[ti, ax, ax]
        else:
            for ax in active_axes:
                exp_vals = exp_vals_ax[ax]
                for s_i, r0 in enumerate(srcs):
                    b_mat = site_ops_eig[(ax, r0)]
                    c_nm = p_mat * b_mat.T
                    disc_vec = exp_vals * exp_vals[r0]
                    k_nm = (kubo * b_mat.T).reshape(-1)
                    static_st[ti, ax, ax, s_i] = [site_ops_eig[(ax, j)].reshape(-1) @ k_nm for j in range(n_sites)] - beta * disc_vec
                    gw_spacetime_map[ax][ti, s_i] = (
                        np.stack([_sum_over_levels(site_ops_eig[(ax, j)] * c_nm, e_rel, e_rel, times) for j in range(n_sites)], axis=1)
                        - disc_vec[None, :]
                    )

                gw_qt_map[ax][ti] = np.einsum("sqj,stj->qt", phases_pos_arr, gw_spacetime_map[ax][ti]) / float(n_src)
                gw_qt_neg_map[ax][ti] = np.einsum("sqj,stj->qt", phases_neg_arr, gw_spacetime_map[ax][ti]) / float(n_src)

        for ax in active_axes:
            gw_loc_map[ax][ti] = np.mean(
                np.stack([gw_spacetime_map[ax][ti, s_i, :, s] for s_i, s in enumerate(srcs)], axis=0),
                axis=0,
            )

    folded, first_disturbing = 0.0, _first_disturbing_frequency(dt_meV_inv, omegas_meV, eta_val)
    if spectral_span > first_disturbing:
        above = np.abs(e_rel[:, None] - e_rel[None, :]) > first_disturbing
        for t_k in temps:
            boltz = np.exp(-e_rel / (KB_MEV_PER_K * float(t_k)))
            p_n = boltz / float(np.sum(boltz))
            for ax in active_axes:
                for r0 in srcs:
                    weights = p_n[:, None] * np.abs(site_ops_eig[(ax, r0)]) ** 2
                    elastic = float(np.real(np.dot(p_n, np.diag(site_ops_eig[(ax, r0)])))) ** 2
                    whole = float(np.sum(weights)) - elastic
                    if whole > 1.0e-12:
                        folded = min(1.0, max(folded, float(np.sum(weights[above])) / whole))
    _warn_if_lines_are_folded(
        dt_meV_inv, spectral_span, "finite-T spin dynamics (exact_lehmann)", eta=eta_val, weight=folded, omegas=omegas_meV
    )

    gw_qt_sel = np.stack([gw_qt_map[ax] for ax in comp_idxs], axis=1)
    gw_qt_neg_sel = np.stack([gw_qt_neg_map[ax] for ax in comp_idxs], axis=1)
    gw_loc_sel = np.stack([gw_loc_map[ax] for ax in comp_idxs], axis=1)
    gw_st_sel = np.stack([gw_spacetime_map[ax] for ax in comp_idxs], axis=1)

    is_mag_obs = observable == "magnetic_moment"
    vv_full33 = np.asarray(ext.van_vleck_chi_emu_per_mol, dtype=np.float64).reshape(3, 3) if is_mag_obs else np.zeros((3, 3))
    vv_diag = np.array([float(vv_full33[ax, ax]) for ax in comp_idxs], dtype=np.float64)
    gw_qw, sqw_c, chi_im, chi_sum, db_err = _wightman_time_to_frequency_spectra(
        wightman_qt=gw_qt_sel,
        temperatures_K=temps,
        times_meV_inv=times,
        omegas_meV=omegas,
        q_vectors=qs,
        eta_meV=eta_val,
        vv_diag_emu_per_mol=vv_diag,
        wightman_neg_qt=gw_qt_neg_sel,
        positions=pos,
    )
    sqw_tot = np.sum(sqw_c, axis=1)

    sqw_ten_out: np.ndarray | None = None
    chi_im_ten_out: np.ndarray | None = None
    chi_sum_ten_out: np.ndarray | None = None
    ten_kms_err: float | None = None
    chi_static: Tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if need_all3 and gw_ten_qt is not None:
        sqw_ten_out, chi_im_ten_out, chi_sum_ten_out, ten_kms_err, chi_static = _wightman_tensor_time_to_frequency_spectra(
            wightman_tensor_qt=gw_ten_qt,
            temperatures_K=temps,
            times_meV_inv=times,
            omegas_meV=omegas,
            q_vectors=qs,
            eta_meV=eta_val,
            vv_tensor_emu_per_mol=vv_full33,
            wightman_tensor_neg_qt=gw_ten_neg_qt,
            positions=pos,
        )

    # The static susceptibility directly from the levels, so that neither the window nor the broadening enters
    static_q, moving_q = (np.einsum("sqj,tabsj->tabq", phases_pos_arr, x) / float(n_src) for x in (static_st, moving_st))
    if chi_static is not None:
        static_hermitian, moving_hermitian = (0.5 * (x + np.swapaxes(x.conj(), 1, 2)) for x in (static_q, moving_q))
        chi_static = (static_hermitian, np.zeros((n_t, 3, 3, n_q)), moving_hermitian)
    q0_idx_ex = int(_same_for_the_cluster(qs, np.zeros((1, qs.shape[1])), pos)[0])
    if q0_idx_ex >= 0:
        chi_q0 = CHI_ION_MEV_TO_EMU_PER_MOL * np.real(static_q[..., q0_idx_ex]) + vv_full33
        for ci, ax in enumerate(comp_idxs):
            chi_sum[:, ci] = chi_q0[:, ax, ax]
        if chi_sum_ten_out is not None:
            chi_sum_ten_out = chi_q0

    w3_full = np.stack([gw_qt_map[a] for a in (0, 1, 2)], axis=1) if need_all3 else None
    has_nmr_req = nmr_isotope is not None or hyperfine_bonds is not None or hyperfine_T_per_muB is not None
    nmr_iso_out: str | None = None
    nmr_ff: np.ndarray | None = None
    nmr_t1: np.ndarray | None = None
    nmr_t1t: np.ndarray | None = None
    nmr_t1_diag: np.ndarray | None = None
    nmr_t1_off: np.ndarray | None = None
    g_resolved = _g_tensor_of_spin_observable(sp, g_tensor, is_mag_obs)
    gw_loc_ten_ex = (
        np.mean(
            np.stack([gw_ten_st[:, :, :, si, :, s] for si, s in enumerate(srcs)], axis=0),
            axis=0,
        )
        if gw_ten_st is not None
        else None
    )
    gw_hf_field_ex: np.ndarray | None = None
    if has_nmr_req and hyperfine_bonds is not None and need_all3:
        g_spin_ex = g_resolved
        clusters_ex = _resolve_hyperfine_site_clusters(
            pos,
            srcs,
            n_sites,
            hyperfine_bonds,
            period_vecs_ex,
            g_spin_mat=g_spin_ex,
            explicit_source_sites=explicit_src_ex,
        )
        hf_acc = np.zeros((n_t, 3, 3, n_steps + 1), dtype=np.complex128)
        for matched_s0 in clusters_ex:
            b_eig = [np.zeros((dim_full, dim_full), dtype=np.complex128) for _ in range(3)]
            for j_m, a_mat in matched_s0:
                for p_ax in range(3):
                    for q_ax in range(3):
                        if abs(float(a_mat[p_ax, q_ax])) > 1.0e-15:
                            b_eig[p_ax] = b_eig[p_ax] + float(a_mat[p_ax, q_ax]) * site_ops_eig[(q_ax, j_m)]
            for ti, t_k in enumerate(temps):
                beta = 1.0 / (KB_MEV_PER_K * float(t_k))
                boltz = np.exp(-beta * e_rel)
                p_vec = boltz / float(np.sum(boltz))
                p_mat = p_vec[:, None]
                b_means = [float(np.real(np.dot(p_vec, np.diag(b_eig[p_ax])))) for p_ax in range(3)]
                for a_ax in range(3):
                    for b_ax in range(3):
                        ab_prod = p_mat * b_eig[a_ax] * b_eig[b_ax].T
                        hf_acc[ti, a_ax, b_ax] += _sum_over_levels(ab_prod, e_rel, e_rel, times) - b_means[a_ax] * b_means[b_ax]
        gw_hf_field_ex = hf_acc / float(len(clusters_ex))
    told: str | None = None  # the warning about the broadening: one for 1 / T1 and the index
    if has_nmr_req and w3_full is not None:
        t1_d = _compute_si_moriya_nmr_t1(
            temperatures_K=temps,
            omegas_meV=omegas,
            q_vectors=qs,
            components=("x", "y", "z"),
            wightman_qt_3=w3_full,
            wightman_tensor_qt_33=gw_ten_qt,
            wightman_loc_tensor_33=gw_loc_ten_ex,
            wightman_hyperfine_field_33=gw_hf_field_ex,
            use_off_diagonal_correlations=use_off_diagonal_correlations,
            times_meV_inv=times,
            eta_meV=eta_rate,
            isotope=str(nmr_isotope or "63Cu"),
            hyperfine_bonds=hyperfine_bonds,
            hyperfine_T_per_muB=hyperfine_T_per_muB,
            field_direction=field_direction,
            larmor_freq_MHz=larmor_freq_MHz,
            g_tensor_for_spin_obs=g_resolved,
        )
        if default_eta:
            told = _warn_if_the_broadening_sets_the_rate(
                t1_d["resolution"],
                temps,
                eta_rate,
                scales.slow_couplings,
                "finite-T spin dynamics (exact_lehmann)",
                seen=t1_d["form_factor_of_one_moment"],
                sites=srcs if hyperfine_bonds is None else None,
            )
        nmr_iso_out = t1_d["isotope"]
        nmr_ff = t1_d["form_factor_perp"]
        nmr_t1 = t1_d["inv_t1_s_inv"]
        nmr_t1t = t1_d["inv_t1_T_s_inv_K_inv"]
        nmr_t1_diag = t1_d["inv_t1_diagonal_only_s_inv"]
        nmr_t1_off = t1_d["off_diagonal_contribution_s_inv"]

    nv_rates: np.ndarray | None = None
    if nv_standoff_angstrom is not None:
        nv_rates, nv_resolution = _nv_rates(sp, qs, gw_qt_sel, times, eta_rate, float(nv_standoff_angstrom))
        if default_eta and told is None:
            _warn_if_the_broadening_sets_the_rate(
                nv_resolution, temps, eta_rate, scales.slow_couplings, "finite-T spin dynamics (exact_lehmann)", sites=srcs, quantity=_NV_INDEX
            )

    return FiniteTDynamicsResult(
        method_used="exact_lehmann",
        backend_used="python_exact_ed",
        observable=observable,
        num_sites=n_sites,
        local_dim=d,
        chi_cool=dim_full,
        chi_dyn=dim_full,
        evolver_used="exact_spectral",
        temperatures_K=temps,
        times_meV_inv=times,
        omegas_meV=omegas,
        q_vectors=qs,
        source_sites=reported_srcs_ex,
        components=comp_names,
        eta_broadening_meV=eta_val,
        nmr_eta_broadening_meV=(eta_rate if nmr_t1 is not None or nv_rates is not None else None),
        wightman_qt=gw_qt_sel,
        wightman_local_t=gw_loc_sel,
        wightman_spacetime=gw_st_sel,
        wightman_qw=gw_qw,
        sqw_components=sqw_c,
        sqw_total=sqw_tot,
        chi_imag_components=chi_im,
        chi_kubo_sum_rule_emu_per_mol=chi_sum,
        detailed_balance_max_rel_error=db_err,
        half_cut_entropy_max=np.zeros(n_t, dtype=np.float64),
        max_bond_dim_used=np.full(n_t, dim_full, dtype=np.int64),
        wightman_tensor_qt=gw_ten_qt,
        wightman_tensor_spacetime=gw_ten_st,
        sqw_tensor=sqw_ten_out,
        chi_imag_tensor=chi_im_ten_out,
        chi_kubo_sum_rule_tensor_emu_per_mol=chi_sum_ten_out,
        tensor_kms_antisym_error=ten_kms_err,
        nmr_isotope=nmr_iso_out,
        nmr_larmor_freq_MHz=float(larmor_freq_MHz),
        nmr_form_factor_perp=nmr_ff,
        nmr_inv_t1_s_inv=nmr_t1,
        nmr_inv_t1_T_s_inv_K_inv=nmr_t1t,
        nmr_inv_t1_diagonal_only_s_inv=nmr_t1_diag,
        nmr_off_diagonal_t1_contribution_s_inv=nmr_t1_off,
        nv_relaxation_rate_index=nv_rates,
        elapsed_s=time.perf_counter() - t0,
        _wightman_qt_full3=w3_full,
        _wightman_tensor_qt_full33=gw_ten_qt,
        _wightman_loc_tensor33=gw_loc_ten_ex,
        _resolved_g_tensor=g_resolved,
        _site_g_tensors=_g_tensors_of_the_sites(sp, ext),
        _van_vleck_chi_emu_per_mol=np.array(ext.van_vleck_chi_emu_per_mol, dtype=np.float64),
        _site_positions=pos.copy(),
        _lattice=lattice_ex,
        _lattice_to_spin_rotation=_rotation_to_spin_axes(sp),
        _slow_couplings_meV=(scales.slow_couplings if default_eta else None),
        _chi_static_tensor=chi_static,
        _wightman_tensor_neg_qt=gw_ten_neg_qt,
        _is_ti_cluster=is_ti_ex,
        _compact_source_sites=srcs,
        site_numbers=_resolve_source_sites(sp, n_sites, "all", ())[1],
    )


# ============================================================================
# 6. Main Finite-Temperature Spin Dynamics & NMR `1 / T_1(T)` Driver
# ============================================================================


def run_finite_t_spin_dynamics(
    spec: Any,
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    t_max_meV_inv: float = _DefaultFloat(8.0),
    dt_meV_inv: float = _DefaultFloat(0.08),
    eta_broadening_meV: float | None = None,
    chi_cool: int = 24,
    chi_dyn: int = 32,
    method: str = "auto",
    exact_dim_threshold: int = 256,
    evolver: str = "auto",
    dbeta_max: float | None = None,
    q_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
    source_sites: Sequence[int] | str = "auto",
    components: Sequence[str | int] = ("x", "y", "z"),
    observable: str = "magnetic_moment",
    energy_unit: str | None = None,
    g_tensor: np.ndarray | None = None,
    nmr_isotope: str | None = None,
    hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None = None,
    hyperfine_T_per_muB: Any = None,
    field_direction: Sequence[float] = (0.0, 0.0, 1.0),
    larmor_freq_MHz: float = 0.0,
    use_off_diagonal_correlations: bool = True,
    nv_standoff_angstrom: float | None = None,
    use_cpp: bool = True,
) -> FiniteTDynamicsResult:
    """
    Computes finite-temperature dynamical spin / magnetic-moment structure factors
    `S_{ab}(q, omega; T)` (including full 3x3 off-diagonal `xy, yz, zx` correlations at near-zero
    extra overhead when all 3 axes are active), dissipative susceptibilities `chi''_{ab}(q, omega; T)`,
    and SI-unit-converted tensorial nuclear spin-lattice relaxation rates `1 / T_1(T)` [`s^-1`].

    - `method`:
      * `"auto"`: uses exact full-spectrum Lehmann (`"exact_lehmann"`) when `d^N <= exact_dim_threshold`
        (default `256`), and Barthel ancilla-backwards TFD MPS real-time evolution (`"barthel_tfd"`)
        for all larger 1D chains, 2D cylinders, and multi-level `LocalMultipletExpansion` lattices.
      * `"barthel_tfd"`: forces super-site TFD real-time evolution (automatically accelerated in
        C++20 `equipoise_cpp` when available and `use_cpp=True`), strictly capping bond dimensions
        at `chi_dyn`.
      * `"exact_lehmann"`: forces exact dense Lehmann diagonalization (`dim <= 4,096`).
    - Time grid: `t_max_meV_inv` is the time window, `dt_meV_inv` the step and `eta_broadening_meV` the Gaussian broadening
      (default 2.6 / window). The defaults hold for a largest coupling J of 1 meV; for another J the window and the step are divided by
      J / meV, so that the spectrum in units of J stays the same. The default step is also at most 0.6 / D, where D is the largest
      distance between the levels of one site (crystal field, single-ion term, magnetic field), and short enough for the frequencies
      `omegas_meV`. If D is more than 75 J and J is below 1 meV, the default window stops at 600 / D (about 1000 steps), and the default
      broadening is larger than J: give `t_max_meV_inv` to resolve J. With a given broadening the window is 3 / eta, between the default for
      1 meV and that for J. Given numbers are used as they are; warnings say when the spectrum reaches above pi / dt, and when the times
      end before 3 / eta, so that the lines do not get the broadening that was given.
    - `1 / T_1` and the NV index are decided by the weight at zero frequency. Where the couplings differ (pairs of spins with a strong
      coupling between weakly coupled ones, a strong Ising part and a weak transverse one) this is a matter of the weak couplings J'. By
      default the window then grows to 8 / J' (at most 1000 steps) and the rates have their own broadening `nmr_eta_broadening_meV`; the
      spectra keep that of J. A warning says if the default broadening decides the rate and not the model: if it comes from a few sharp
      lines, from the tails of lines at higher frequencies or from the end of the times, and always for two or three coupled spins.
    - Physical caveats:
      * On open/inhomogeneous clusters, `chi_kubo_sum_rule_emu_per_mol` reflects the `source_sites`-pinned
        susceptibility `(1/|S|) sum_{r0 in S} chi_{r0, tot}(T)`; pass `source_sites="all"` or use `run_purification_thermodynamics` for
        uniform bulk `chi(T)`. It is an integral over the times, without broadening; a warning says if they end too early for the temperature.
      * `nmr_inv_t1_s_inv` applies exact SI unit conversion (`0.5 * gamma_n^2 * hbar`) to the full 3x3
        `S_{ab}(q, omega_0; T)` tensor (`use_off_diagonal_correlations=True`, also reporting
        `nmr_inv_t1_diagonal_only_s_inv` and `nmr_off_diagonal_t1_contribution_s_inv`) and carries
        finite-cluster `(N, eta_broadening_meV)` broadening sensitivity on discrete spectra.
    """
    _refuse_two_kinds_of_hyperfine_couplings(hyperfine_bonds, hyperfine_T_per_muB)
    t0 = time.perf_counter()
    observable = read_observable(observable)
    is_custom_lme = hasattr(spec, "to_extracted_purification_hamiltonian")
    sp = spec if is_custom_lme else SpinModelSpec.of(spec)
    temps_in = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps_in.size == 0 or not np.all(np.isfinite(temps_in)) or np.any(temps_in <= 0.0):
        raise ValueError("temperatures_K must be a non-empty array of finite strictly positive temperatures [K].")

    from .purification import _warn_if_tj_grand_canonical_ignores_filling

    _warn_if_tj_grand_canonical_ignores_filling(sp, "run_finite_t_spin_dynamics")

    e_unit = coupling_unit(sp, energy_unit)
    e_scale = energy_to_mev(1.0, e_unit)

    ext = _extract_purification_hamiltonian(sp, energy_scale_meV=e_scale, g_tensor_override=g_tensor)
    n_sites = ext.num_sites
    d = ext.local_space.dim

    meth = str(method).strip().lower()
    is_tj_dyn = (getattr(sp, "family", None) == "tj_lattice") or (type(sp).__name__ == "TJLatticeModel")
    if meth == "auto":
        use_lehmann = (not is_tj_dyn) and (n_sites <= 12) and ((d ** n_sites) <= int(exact_dim_threshold))
    elif meth in ("exact_lehmann", "exact", "lehmann", "ed"):
        use_lehmann = True
    elif meth in ("barthel_tfd", "barthel", "tfd", "purification_realtime"):
        use_lehmann = False
    else:
        raise ValueError(f"Unknown dynamics method {method!r}; expected 'auto', 'barthel_tfd', or 'exact_lehmann'.")

    if use_lehmann:
        return exact_lehmann_dynamical_spin_correlations(
            sp,
            temps_in,
            omegas_meV=omegas_meV,
            t_max_meV_inv=t_max_meV_inv,
            dt_meV_inv=dt_meV_inv,
            eta_broadening_meV=eta_broadening_meV,
            q_vectors=q_vectors,
            source_sites=source_sites,
            components=components,
            observable=observable,
            energy_unit=e_unit,
            g_tensor=g_tensor,
            nmr_isotope=nmr_isotope,
            hyperfine_bonds=hyperfine_bonds,
            hyperfine_T_per_muB=hyperfine_T_per_muB,
            field_direction=field_direction,
            larmor_freq_MHz=larmor_freq_MHz,
            use_off_diagonal_correlations=use_off_diagonal_correlations,
            nv_standoff_angstrom=nv_standoff_angstrom,
        )

    ev_low = str(evolver).strip().lower()
    if ev_low == "auto":
        ev_used = "tebd" if ext.is_nearest_neighbor_1d else "tdvp2"
    elif ev_low in ("tebd", "tebd2", "tdvp2", "hybrid_w1_tdvp2"):
        if ev_low.startswith("tebd") and not ext.is_nearest_neighbor_1d:
            raise ValueError("TEBD real-time evolution requires a nearest-neighbor 1D chain; use evolver='tdvp2'.")
        ev_used = "tebd" if ev_low.startswith("tebd") else "tdvp2"
    else:
        raise ValueError(f"Unsupported real-time evolver {evolver!r}; expected 'auto', 'tebd', or 'tdvp2'.")

    pos, q_def, auto_srcs = _extract_lattice_geometry(sp, n_sites)
    qs = _read_q_vectors(q_def if q_vectors is None else q_vectors, pos.shape[1])
    has_nmr_req = nmr_isotope is not None or hyperfine_bonds is not None or hyperfine_T_per_muB is not None
    explicit_src_tfd = not isinstance(source_sites, str)
    srcs, reported_srcs_tfd = _resolve_source_sites(
        sp,
        n_sites,
        source_sites,
        auto_srcs,
        warn_non_ti_subset=(not has_nmr_req),
        q_vectors=qs,
    )
    # `srcs` is already the unit cell on a translation-invariant cluster and every site on any other one.
    lattice_tfd = _lattice_of(sp, n_sites, pos.shape[1], None if q_vectors is None else qs)
    is_ti_tfd = _is_translation_invariant_cluster(sp, n_sites)

    comp_names, comp_idxs = _resolve_component_indices(components)
    need_all3 = (len(comp_idxs) == 3) or has_nmr_req
    active_axes = (0, 1, 2) if need_all3 else comp_idxs
    ops_xyz = _build_local_observable_site_ops(sp, ext, observable=observable)
    _warn_if_sources_are_too_few_for_chi(
        ext, [ops_xyz[a] for a in comp_idxs], srcs, auto_srcs if is_ti_tfd else range(n_sites), "finite-T spin dynamics"
    )

    scales = _EnergyScales.of(ext)
    default_eta = eta_broadening_meV is None or isinstance(eta_broadening_meV, _DefaultFloat)
    default_times = default_eta and isinstance(t_max_meV_inv, _DefaultFloat)
    t_max_meV_inv, dt_meV_inv, eta_broadening_meV, eta_rate = scales.time_grid(
        t_max_meV_inv, dt_meV_inv, eta_broadening_meV, omegas_meV, rate=has_nmr_req or nv_standoff_angstrom is not None
    )
    # A coarse step given for the output is divided for the evolution with two-site gates, whose splitting error grows as its square.
    n_sub = scales.trotter_substeps(dt_meV_inv) if ev_used == "tebd" else 1
    n_steps = max(1, int(round(t_max_meV_inv / dt_meV_inv)))
    times = np.arange(n_steps + 1, dtype=np.float64) * dt_meV_inv
    t_tot = float(times[-1])
    if eta_broadening_meV is not None:
        eta_val = float(eta_broadening_meV)
        if not default_times:
            _warn_if_the_times_are_short_for_eta(eta_val, times, "finite-T spin dynamics")
    else:
        eta_val = 2.6 / max(t_tot, 0.5 / max(1.0, scales.factor))
    eta_rate = eta_val if eta_rate is None else float(eta_rate)
    _warn_if_lines_are_folded(dt_meV_inv, scales.highest, "finite-T spin dynamics", eta=eta_val, omegas=omegas_meV)

    if omegas_meV is None:
        w_lim = min(max(6.0 * scales.factor, 4.5 * scales.typical, scales.highest), math.pi / dt_meV_inv)
        omegas = _default_frequencies(w_lim, eta_val, scales.highest, "finite-T spin dynamics")
    else:
        omegas = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(omegas)):
            raise ValueError("omegas_meV must contain only finite values.")

    can_use_cpp = bool(
        use_cpp
        and _cpp is not None
        and hasattr(_cpp, "cool_purification_with_saved_states")
        and hasattr(_cpp, "evolve_barthel_wightman_correlator")
    )
    backend_str = "cpp20_kamestm" if can_use_cpp else "python"

    # Sort betas ascending so ONE canonical-Choi-gauge (`ancilla_gauge="none"`) cooling pass prepares ALL |Psi(beta_m)>!
    betas_in = 1.0 / (KB_MEV_PER_K * temps_in)
    order_asc = np.argsort(betas_in)
    betas_asc = betas_in[order_asc]
    inv_order = np.argsort(order_asc)
    asc_to_orig = [int(x) for x in order_asc]

    n_t = int(temps_in.size)
    n_q = int(qs.shape[0])
    n_src = len(srcs)
    n_runs_per_t = len(active_axes) * n_src
    tot_stm_units = max(1, n_t * n_runs_per_t * n_steps)

    fam_label = getattr(sp, "family", "multilevel_cef")
    with scoped_solver_run(
        action="run_finite_t_spin_dynamics",
        family=str(fam_label),
        solver="barthel_tfd",
    ) as (run_node, is_top):
        if is_top:
            run_node.init_finite_temperature_dynamics(
                temps_in,
                times,
                solver="barthel_tfd",
                backend=backend_str,
            )
            run_node.publish_python_finite_temperature_dynamics(
                phase="cooling_canonical_choi_tfd",
                completed_units=0,
                total_units=tot_stm_units,
                backend=backend_str,
            )
            if can_use_cpp and run_node._cpp_handle is not None:
                times_of_steps = np.arange(n_steps * n_sub + 1, dtype=np.float64) * (dt_meV_inv / n_sub)
                run_node._cpp_handle.init_finite_temperature_dynamics(
                    temps_in.tolist(), times_of_steps.tolist(), "cooling_canonical_choi_tfd", tot_stm_units * n_sub
                )

        ev_cool = "tebd" if ext.is_nearest_neighbor_1d else "hybrid_w1_tdvp2"
        ham_cpp_dict = _ext_to_cpp_ham_dict(ext, include_bond_hs=ext.is_nearest_neighbor_1d) if can_use_cpp else {}

        # Step 1: Prepare canonical Choi-gauge TFD states |Psi(beta_m)> (`ancilla_gauge="none"` MANDATORY for L|Psi>=0!)
        if can_use_cpp:
            cool_raw = _cpp.cool_purification_with_saved_states(
                ham_cpp_dict,
                betas_asc.tolist(),
                int(chi_cool),
                ev_cool,
                "none",
                float(dbeta_max) if dbeta_max is not None else -1.0,
                0,
            )
            saved_tfd_asc: List[List[np.ndarray]] = [
                [np.asarray(t, dtype=np.complex128) for t in st_list]
                for st_list in cool_raw["saved_states"]
            ]
        else:
            cool_py = _cool_single_trajectory(
                ext,
                betas_asc,
                chi_max=int(chi_cool),
                evolver=ev_cool,
                ancilla_gauge="none",
                use_u1_symmetry=False,
                dbeta_max=dbeta_max,
                n_disentangle_iters=0,
                measure_energy_and_c=False,
                save_states=True,
            )
            saved_tfd_asc = cool_py["saved_states"]

        gw_spacetime_map: Dict[int, np.ndarray] = {
            ax: np.zeros((n_t, n_src, n_steps + 1, n_sites), dtype=np.complex128) for ax in active_axes
        }
        gw_qt_map: Dict[int, np.ndarray] = {
            ax: np.zeros((n_t, n_q, n_steps + 1), dtype=np.complex128) for ax in active_axes
        }
        gw_loc_map: Dict[int, np.ndarray] = {
            ax: np.zeros((n_t, n_steps + 1), dtype=np.complex128) for ax in active_axes
        }
        gw_ten_st = (
            np.zeros((n_t, 3, 3, n_src, n_steps + 1, n_sites), dtype=np.complex128) if need_all3 else None
        )
        gw_ten_qt = np.zeros((n_t, 3, 3, n_q, n_steps + 1), dtype=np.complex128) if need_all3 else None
        hs_max_arr = np.zeros(n_t, dtype=np.float64)
        chi_max_arr = np.ones(n_t, dtype=np.int64)

        units_done = 0
        # Measure static thermal site expectations <O_{j, alpha}>_T at t = 0 for all temperatures first
        static_means_by_asc: List[Dict[int, np.ndarray]] = []
        meas_static_axes = (0, 1, 2) if need_all3 else active_axes
        for asc_i in range(n_t):
            psi_b = saved_tfd_asc[asc_i]
            if need_all3:
                m3 = np.real(_measure_multi_axes_sites_super_overlap_python(psi_b, psi_b, ops_xyz))
                static_means_by_asc.append({0: m3[0], 1: m3[1], 2: m3[2]})
            else:
                static_means_by_asc.append(
                    {
                        ax: np.real(_measure_all_sites_super_overlap_python(psi_b, psi_b, ops_xyz[ax]))
                        for ax in meas_static_axes
                    }
                )

        if can_use_cpp and hasattr(_cpp, "evolve_barthel_batch_parallel"):
            # Execute ALL (temperature, spin-axis, source-site) Barthel trajectories in parallel across CPU cores!
            task_quads: List[List[int]] = []
            task_meta: List[Tuple[int, int, int, int]] = []
            for asc_i in range(n_t):
                orig_ti = asc_to_orig[asc_i]
                for ax in active_axes:
                    for s_i, r0 in enumerate(srcs):
                        task_quads.append([int(asc_i), int(orig_ti), int(ax), int(r0)])
                        task_meta.append((asc_i, orig_ti, ax, s_i))

            cpp_batch = _cpp.evolve_barthel_batch_parallel(
                ham_cpp_dict,
                saved_tfd_asc,
                [ops_xyz[0], ops_xyz[1], ops_xyz[2]],
                task_quads,
                dt_meV_inv / n_sub,
                int(n_steps * n_sub),
                int(chi_dyn),
                ev_used,
            )
            for (asc_i, orig_ti, ax, s_i), cpp_res in zip(task_meta, cpp_batch):
                r0 = srcs[s_i]
                gw_raw = np.asarray(cpp_res["wightman_spacetime"], dtype=np.complex128)[::n_sub]
                hs_tr = np.asarray(cpp_res["half_cut_entropies"], dtype=np.float64)[::n_sub]
                chi_tr = np.asarray(cpp_res["max_bond_dims"], dtype=np.int64)[::n_sub]
                hs_max_arr[orig_ti] = max(hs_max_arr[orig_ti], float(np.max(hs_tr)))
                chi_max_arr[orig_ti] = max(int(chi_max_arr[orig_ti]), int(np.max(chi_tr)))
                disc = static_means_by_asc[asc_i][ax][None, :] * float(static_means_by_asc[asc_i][ax][r0])
                gw_spacetime_map[ax][orig_ti, s_i] = gw_raw - disc
                if need_all3 and gw_ten_st is not None and "wightman_spacetime_axes" in cpp_res:
                    axes_raw_list = cpp_res["wightman_spacetime_axes"]
                    for a_tgt in (0, 1, 2):
                        g_ab_raw = np.asarray(axes_raw_list[a_tgt], dtype=np.complex128)[::n_sub]
                        disc_ab = static_means_by_asc[asc_i][a_tgt][None, :] * float(
                            static_means_by_asc[asc_i][ax][r0]
                        )
                        gw_ten_st[orig_ti, a_tgt, ax, s_i] = g_ab_raw - disc_ab
            units_done = tot_stm_units
            if is_top:
                for orig_ti in range(n_t):
                    r0_rep = srcs[0]
                    ax_rep = active_axes[0]
                    run_node.publish_python_finite_temperature_dynamics(
                        phase="barthel_parallel_realtime",
                        completed_units=tot_stm_units,
                        total_units=tot_stm_units,
                        temp_index=orig_ti,
                        state_label="done",
                        completed_steps_at_temp=n_steps,
                        local_autocorr_re=float(np.real(gw_spacetime_map[ax_rep][orig_ti, 0, -1, r0_rep])),
                        half_cut_entropy=float(hs_max_arr[orig_ti]),
                        max_bond_dim=int(chi_max_arr[orig_ti]),
                        backend=backend_str,
                    )
        else:
            # Pure-Python sequential Barthel real-time evolution across temperatures, spin axes, and source sites
            for asc_i in range(n_t):
                stm_check_stopped()
                orig_ti = asc_to_orig[asc_i]
                psi_beta = saved_tfd_asc[asc_i]
                static_means = static_means_by_asc[asc_i]

                for run_k, (ax, (s_i, r0)) in enumerate(
                    [(ax_v, (si_v, r0_v)) for ax_v in active_axes for si_v, r0_v in enumerate(srcs)]
                ):
                    ph_lbl = f"barthel_T{temps_in[orig_ti]:.3g}K_ax{ax}_src{r0}"
                    pub_this = bool(is_top and (run_k == n_runs_per_t - 1))

                    def _py_step_cb(step_m: int, ac_re: float, hs_v: float, bd_v: int) -> None:
                        if is_top and (step_m == n_steps or (step_m & 3) == 0):
                            run_node.publish_python_finite_temperature_dynamics(
                                phase=ph_lbl,
                                completed_units=units_done + step_m,
                                total_units=tot_stm_units,
                                temp_index=orig_ti,
                                state_label=("evolving" if step_m < n_steps else "done"),
                                completed_steps_at_temp=(step_m if pub_this else None),
                                local_autocorr_re=ac_re,
                                half_cut_entropy=hs_v,
                                max_bond_dim=bd_v,
                                backend="python",
                            )

                    gw_raw, hs_tr, chi_tr, gw_axes_raw = _evolve_barthel_wightman_correlator_python(
                        ext,
                        psi_beta,
                        source_site=int(r0),
                        source_op_b=ops_xyz[ax][r0],
                        target_site_ops_a=ops_xyz[ax],
                        dt_meV_inv=dt_meV_inv,
                        n_steps=int(n_steps),
                        n_sub=n_sub,
                        chi_max=int(chi_dyn),
                        evolver=ev_used,
                        on_step_cb=_py_step_cb,
                        multi_target_ops_xyz=(ops_xyz if need_all3 else None),
                        diag_axis_idx=int(ax),
                    )

                    units_done += n_steps
                    hs_max_arr[orig_ti] = max(hs_max_arr[orig_ti], float(np.max(hs_tr)))
                    chi_max_arr[orig_ti] = max(int(chi_max_arr[orig_ti]), int(np.max(chi_tr)))

                    disc = static_means[ax][None, :] * float(static_means[ax][r0])
                    gw_spacetime_map[ax][orig_ti, s_i] = gw_raw - disc
                    if need_all3 and gw_ten_st is not None and gw_axes_raw is not None:
                        for a_tgt in (0, 1, 2):
                            disc_ab = static_means[a_tgt][None, :] * float(static_means[ax][r0])
                            gw_ten_st[orig_ti, a_tgt, ax, s_i] = gw_axes_raw[a_tgt] - disc_ab

        # Spatial Fourier transform: C_{ab}(q, t) = (1 / N_src) sum_{s} sum_j exp(-i q . (R_j - R_{r_s})) C_{ja, r_s b}(t)
        phases_pos_tfd = np.stack(
            [np.exp(-1j * (qs @ (pos - pos[r0][None, :]).T)) for r0 in srcs],
            axis=0,
        )  # (n_src, n_q, N)
        phases_neg_tfd = np.conj(phases_pos_tfd)
        gw_qt_neg_map: Dict[int, np.ndarray] = {
            ax: np.zeros((n_t, n_q, n_steps + 1), dtype=np.complex128) for ax in active_axes
        }
        gw_ten_neg_qt = np.zeros((n_t, 3, 3, n_q, n_steps + 1), dtype=np.complex128) if need_all3 else None
        for orig_ti in range(n_t):
            for ax in active_axes:
                gw_qt_map[ax][orig_ti] = (
                    np.einsum("sqj,stj->qt", phases_pos_tfd, gw_spacetime_map[ax][orig_ti]) / float(n_src)
                )
                gw_qt_neg_map[ax][orig_ti] = (
                    np.einsum("sqj,stj->qt", phases_neg_tfd, gw_spacetime_map[ax][orig_ti]) / float(n_src)
                )
                gw_loc_map[ax][orig_ti] = np.mean(
                    np.stack([gw_spacetime_map[ax][orig_ti, s_i, :, srcs[s_i]] for s_i in range(n_src)], axis=0),
                    axis=0,
                )
            if need_all3 and gw_ten_st is not None and gw_ten_qt is not None and gw_ten_neg_qt is not None:
                gw_ten_qt[orig_ti] = np.einsum("sqj,abstj->abqt", phases_pos_tfd, gw_ten_st[orig_ti]) / float(n_src)
                gw_ten_neg_qt[orig_ti] = np.einsum("sqj,abstj->abqt", phases_neg_tfd, gw_ten_st[orig_ti]) / float(n_src)

        _ = inv_order
        gw_qt_sel = np.stack([gw_qt_map[ax] for ax in comp_idxs], axis=1)
        gw_qt_neg_sel = np.stack([gw_qt_neg_map[ax] for ax in comp_idxs], axis=1)
        gw_loc_sel = np.stack([gw_loc_map[ax] for ax in comp_idxs], axis=1)
        gw_st_sel = np.stack([gw_spacetime_map[ax] for ax in comp_idxs], axis=1)

        is_mag_obs = observable == "magnetic_moment"
        vv_full33 = (
            np.asarray(ext.van_vleck_chi_emu_per_mol, dtype=np.float64).reshape(3, 3)
            if is_mag_obs
            else np.zeros((3, 3), dtype=np.float64)
        )
        vv_diag = np.array([float(vv_full33[ax, ax]) for ax in comp_idxs], dtype=np.float64)
        gw_qw, sqw_c, chi_im, chi_sum, db_err = _wightman_time_to_frequency_spectra(
            wightman_qt=gw_qt_sel,
            temperatures_K=temps_in,
            times_meV_inv=times,
            omegas_meV=omegas,
            q_vectors=qs,
            eta_meV=eta_val,
            vv_diag_emu_per_mol=vv_diag,
            wightman_neg_qt=gw_qt_neg_sel,
            positions=pos,
        )
        sqw_tot = np.sum(sqw_c, axis=1)

        sqw_ten_out: np.ndarray | None = None
        chi_im_ten_out: np.ndarray | None = None
        chi_sum_ten_out: np.ndarray | None = None
        ten_kms_err: float | None = None
        chi_static: Tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        if need_all3 and gw_ten_qt is not None:
            sqw_ten_out, chi_im_ten_out, chi_sum_ten_out, ten_kms_err, chi_static = _wightman_tensor_time_to_frequency_spectra(
                wightman_tensor_qt=gw_ten_qt,
                temperatures_K=temps_in,
                times_meV_inv=times,
                omegas_meV=omegas,
                q_vectors=qs,
                eta_meV=eta_val,
                vv_tensor_emu_per_mol=vv_full33,
                wightman_tensor_neg_qt=gw_ten_neg_qt,
                positions=pos,
            )

        w3_full = np.stack([gw_qt_map[a] for a in (0, 1, 2)], axis=1) if need_all3 else None
        nmr_iso_out: str | None = None
        nmr_ff: np.ndarray | None = None
        nmr_t1: np.ndarray | None = None
        nmr_t1t: np.ndarray | None = None
        nmr_t1_diag: np.ndarray | None = None
        nmr_t1_off: np.ndarray | None = None
        g_resolved_tfd = _g_tensor_of_spin_observable(sp, g_tensor, is_mag_obs)
        q0_tfd = int(_same_for_the_cluster(qs, np.zeros((1, qs.shape[1])), pos)[0])
        if q0_tfd >= 0:
            _warn_if_the_times_are_short_for_chi(gw_qt_sel[:, :, q0_tfd], times, temps_in, "run_finite_t_spin_dynamics (barthel_tfd)")
        gw_loc_ten_tfd = (
            np.mean(
                np.stack([gw_ten_st[:, :, :, si, :, s] for si, s in enumerate(srcs)], axis=0),
                axis=0,
            )
            if gw_ten_st is not None
            else None
        )
        gw_hf_field_tfd: np.ndarray | None = None
        if has_nmr_req and hyperfine_bonds is not None and gw_ten_st is not None:
            clusters_tfd = _resolve_hyperfine_site_clusters(
                pos, srcs, n_sites, hyperfine_bonds, lattice_tfd.periods, g_spin_mat=g_resolved_tfd, explicit_source_sites=explicit_src_tfd
            )
            gw_hf_field_tfd = _field_at_a_nucleus(clusters_tfd, gw_ten_st, pos, lattice_tfd, srcs, is_ti=is_ti_tfd)
        told: str | None = None  # the warning about the broadening: one for 1 / T1 and the index
        if has_nmr_req and w3_full is not None:
            t1_d = _compute_si_moriya_nmr_t1(
                temperatures_K=temps_in,
                omegas_meV=omegas,
                q_vectors=qs,
                components=("x", "y", "z"),
                wightman_qt_3=w3_full,
                wightman_tensor_qt_33=gw_ten_qt,
                wightman_loc_tensor_33=gw_loc_ten_tfd,
                wightman_hyperfine_field_33=gw_hf_field_tfd,
                use_off_diagonal_correlations=use_off_diagonal_correlations,
                times_meV_inv=times,
                eta_meV=eta_rate,
                isotope=str(nmr_isotope or "63Cu"),
                hyperfine_bonds=hyperfine_bonds,
                hyperfine_T_per_muB=hyperfine_T_per_muB,
                field_direction=field_direction,
                larmor_freq_MHz=larmor_freq_MHz,
                g_tensor_for_spin_obs=g_resolved_tfd,
            )
            if default_eta:
                told = _warn_if_the_broadening_sets_the_rate(
                    t1_d["resolution"],
                    temps_in,
                    eta_rate,
                    scales.slow_couplings,
                    "finite-T spin dynamics",
                    seen=t1_d["form_factor_of_one_moment"],
                    sites=srcs if hyperfine_bonds is None else None,
                )
            nmr_iso_out = t1_d["isotope"]
            nmr_ff = t1_d["form_factor_perp"]
            nmr_t1 = t1_d["inv_t1_s_inv"]
            nmr_t1t = t1_d["inv_t1_T_s_inv_K_inv"]
            nmr_t1_diag = t1_d["inv_t1_diagonal_only_s_inv"]
            nmr_t1_off = t1_d["off_diagonal_contribution_s_inv"]

        nv_rates: np.ndarray | None = None
        if nv_standoff_angstrom is not None:
            nv_rates, nv_resolution = _nv_rates(sp, qs, gw_qt_sel, times, eta_rate, float(nv_standoff_angstrom))
            if default_eta and told is None:
                _warn_if_the_broadening_sets_the_rate(
                    nv_resolution, temps_in, eta_rate, scales.slow_couplings, "finite-T spin dynamics", sites=srcs, quantity=_NV_INDEX
                )

        if is_top:
            if can_use_cpp and run_node._cpp_handle is not None:
                for orig_ti in range(n_t):
                    r0_rep = srcs[0]
                    ax_rep = active_axes[0]
                    t1_val = float(nmr_t1[orig_ti]) if nmr_t1 is not None else float("nan")
                    run_node._cpp_handle.publish_finite_temperature_dynamics_step(
                        "completed",
                        tot_stm_units * n_sub,
                        tot_stm_units * n_sub,
                        int(orig_ti),
                        "done",
                        int(n_steps * n_sub + 1),
                        float(np.real(gw_spacetime_map[ax_rep][orig_ti, 0, -1, r0_rep])),
                        t1_val,
                        float(hs_max_arr[orig_ti]),
                        int(chi_max_arr[orig_ti]),
                    )
            for orig_ti in range(n_t):
                run_node.publish_python_finite_temperature_dynamics(
                    phase="completed",
                    completed_units=tot_stm_units,
                    total_units=tot_stm_units,
                    temp_index=orig_ti,
                    state_label="done",
                    completed_steps_at_temp=int(n_steps + 1),
                    nmr_inv_t1_s_inv=(float(nmr_t1[orig_ti]) if nmr_t1 is not None else None),
                    half_cut_entropy=float(hs_max_arr[orig_ti]),
                    max_bond_dim=int(chi_max_arr[orig_ti]),
                    backend=backend_str,
                )
            run_node.mark_completed(certificate_issued=True)

    return FiniteTDynamicsResult(
        method_used="barthel_tfd",
        backend_used=backend_str,
        observable=observable,
        num_sites=n_sites,
        local_dim=d,
        chi_cool=int(chi_cool),
        chi_dyn=int(chi_dyn),
        evolver_used=ev_used,
        temperatures_K=temps_in,
        times_meV_inv=times,
        omegas_meV=omegas,
        q_vectors=qs,
        source_sites=reported_srcs_tfd,
        components=comp_names,
        eta_broadening_meV=eta_val,
        nmr_eta_broadening_meV=(eta_rate if nmr_t1 is not None or nv_rates is not None else None),
        wightman_qt=gw_qt_sel,
        wightman_local_t=gw_loc_sel,
        wightman_spacetime=gw_st_sel,
        wightman_qw=gw_qw,
        sqw_components=sqw_c,
        sqw_total=sqw_tot,
        chi_imag_components=chi_im,
        chi_kubo_sum_rule_emu_per_mol=chi_sum,
        detailed_balance_max_rel_error=db_err,
        half_cut_entropy_max=hs_max_arr,
        max_bond_dim_used=chi_max_arr,
        wightman_tensor_qt=gw_ten_qt,
        wightman_tensor_spacetime=gw_ten_st,
        sqw_tensor=sqw_ten_out,
        chi_imag_tensor=chi_im_ten_out,
        chi_kubo_sum_rule_tensor_emu_per_mol=chi_sum_ten_out,
        tensor_kms_antisym_error=ten_kms_err,
        nmr_isotope=nmr_iso_out,
        nmr_larmor_freq_MHz=float(larmor_freq_MHz),
        nmr_form_factor_perp=nmr_ff,
        nmr_inv_t1_s_inv=nmr_t1,
        nmr_inv_t1_T_s_inv_K_inv=nmr_t1t,
        nmr_inv_t1_diagonal_only_s_inv=nmr_t1_diag,
        nmr_off_diagonal_t1_contribution_s_inv=nmr_t1_off,
        nv_relaxation_rate_index=nv_rates,
        elapsed_s=time.perf_counter() - t0,
        _wightman_qt_full3=w3_full,
        _wightman_tensor_qt_full33=gw_ten_qt,
        _wightman_loc_tensor33=gw_loc_ten_tfd,
        _resolved_g_tensor=g_resolved_tfd,
        _site_g_tensors=_g_tensors_of_the_sites(sp, ext),
        _van_vleck_chi_emu_per_mol=np.array(ext.van_vleck_chi_emu_per_mol, dtype=np.float64),
        _site_positions=pos.copy(),
        _lattice=lattice_tfd,
        _lattice_to_spin_rotation=_rotation_to_spin_axes(sp),
        _slow_couplings_meV=(scales.slow_couplings if default_eta else None),
        _chi_static_tensor=chi_static,
        _wightman_tensor_neg_qt=gw_ten_neg_qt,
        _is_ti_cluster=is_ti_tfd,
        _compact_source_sites=srcs,
        site_numbers=_resolve_source_sites(sp, n_sites, "all", ())[1],
    )


_ = CRYST_TO_CUBIC_MATRIX
