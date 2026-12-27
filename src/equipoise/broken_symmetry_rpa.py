# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Broken-symmetry Spin-Density-Wave (SDW) / Antiferromagnetic Metal Self-Consistent
Hartree-Fock & Collective-Mode Generalized RPA Engine (`equipoise.broken_symmetry_rpa`).

Whereas `fluctuation_pairing`, `fluctuation_dynamic`, and `fluctuation_flex` operate in the
paramagnetic normal state (`alpha_S < 1`), this module solves the ordered magnetic metal or
Slater/Mott-Slater insulator state (`T < T_SDW` or `alpha_S >= 1`) on arbitrary multi-orbital
`WannierTightBinding` + `InteractionKernel` (single-band Hubbard or multi-orbital Kanamori
`U, U', J_H`) across arbitrary commensurate magnetic supercells `(L_1, L_2, L_3)`:

  1. **Commensurate Supercell Folding & Exact Ku-Berlijn-Lee Bloch Unfolding**:
     Expands an `M`-orbital primitive `WannierTightBinding` + `InteractionKernel` onto an
     `N_cell = L_1 * L_2 * L_3` magnetic supercell (`build_magnetic_supercell_wannier`),
     preserving the exact sublattice translation map `R_s` so supercell eigenstates and
     collective spin susceptibilities unfold back into the primitive 1st Brillouin zone
     with exact Bloch spectral weights `W_{nu, sigma}(k)` (`sum_nu W_{nu, sigma}(k) == M`).

  2. **Self-Consistent Spin-Polarized Multi-Orbital Hartree-Fock (`run_sdw_hartree_fock`)**:
     Iterates the spin-resolved pair density matrices `n^sigma_P = <c^dag_{P1, sigma} c_{P2, sigma}>`
     (`sigma in {up, dn}`) with Pulay/DIIS acceleration at fixed electron density per primitive cell:
       `Sigma^HF_{sigma, Q2 Q1} = sum_P U^c_{Q P} (n^0_P - n^ref_P) - sgn(sigma) sum_P U^s_{Q P} m^z_P`
     where `n^0_P = (n^up_P + n^dn_P) / 2` and `m^z_P = (n^up_P - n^dn_P) / 2 = <S^z_P>`.
     Certifies thermodynamic condensation energy `Delta F = F_SDW - F_PM <= 0`, extracts site/orbital
     ordered moments `m_s` [`mu_B`] and charge disproportionation, reconstructs unfolded primitive-BZ
     ARPES `A(k, omega)` and Fermi pockets, and maps `{m_s}` through `3 x 3` hyperfine tensors `A_{ns}`
     directly to sublattice nuclear internal fields `B_int` and NQR/zero-field NMR lineshapes.

  3. **Collective-Mode Generalized Broken-Symmetry RPA (`compute_sdw_generalized_rpa`)**:
     Evaluates both the **transverse spin-flip (`+-`, `-+`)** and **coupled `2P x 2P` longitudinal
     spin-charge (`up, dn` -> `zz, cc, zc`)** dynamical RPA susceptibilities around the converged
     SDW state, unfolding onto physical primitive-BZ dynamical spin structure factors `Im chi^{+-}(q, w)`
     and `Im chi^{zz}(q, w)`:
       - Satisfies the **Ward-Takahashi Goldstone theorem** to machine precision: at the magnetic
         ordering wavevector (`q_super = 0`, `omega = 0`), `(I - chi_0^{+-}(0, 0) U^s) m^z_SDW == 0`,
         yielding an exact gapless Goldstone spin-wave pole (`lambda_Goldstone == 1`).
       - Diagnoses commensurate/incommensurate transverse instabilities (`max_{q != 0} lambda^{+-}(q, 0) > 1`)
         whenever an assumed magnetic supercell is unstable toward a competing wavevector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
import warnings
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .abinitio import WannierTightBinding
from .fluctuation_pairing import (
    InteractionKernel,
    PairBasis,
    same_site_pairs,
)
from .resonance import simulate_nqr_internal_field_spectrum

__all__ = [
    "MagneticSupercellModel",
    "SDWHartreeFockResult",
    "SDWUnfoldedARPESResult",
    "SDWGeneralizedRPAResult",
    "build_magnetic_supercell_wannier",
    "run_sdw_hartree_fock",
    "audit_sdw_goldstone_mode",
    "compute_sdw_generalized_rpa",
    "predict_sdw_nuclear_fields",
    "simulate_sdw_nqr_spectrum",
]


def _try_load_sdw_cpp() -> Any:
    try:
        import equipoise_cpp as _cpp  # type: ignore

        if hasattr(_cpp, "compute_sdw_lindhard_rpa_cpp"):
            return _cpp
    except Exception:
        pass
    return None


def _fermi_dirac(x: np.ndarray) -> np.ndarray:
    u = np.clip(x, -500.0, 500.0)
    return 0.5 * (1.0 - np.tanh(0.5 * u))


def _grand_potential_per_k(xi: np.ndarray, kT: float) -> float:
    """`-kT * mean_k sum_n ln(1 + exp(-xi_{k, n} / kT))` overflow-free."""
    x = xi / float(kT)
    # `-ln(1 + exp(-x)) = min(0, x) - ln(1 + exp(-|x|))`
    term = np.minimum(0.0, x) - np.log1p(np.exp(-np.abs(x)))
    return float(kT) * float(np.sum(term)) / float(xi.shape[0])


def _normalize_supercell(supercell: Sequence[int]) -> Tuple[int, int, int]:
    sc = tuple(int(x) for x in supercell)
    if len(sc) == 2:
        sc = (sc[0], sc[1], 1)
    if len(sc) != 3 or any(x < 1 for x in sc):
        raise ValueError(f"supercell must be 2 or 3 positive integers (got {supercell!r}).")
    return (sc[0], sc[1], sc[2])


def _normalize_nk3(nk: int | Sequence[int], has_3d: bool) -> Tuple[int, int, int]:
    if isinstance(nk, (int, np.integer)):
        n = int(nk)
        if n < 1:
            raise ValueError("nk must be >= 1.")
        return (n, n, n if has_3d else 1)
    tup = tuple(int(x) for x in nk)
    if len(tup) == 2:
        return (tup[0], tup[1], 1)
    if len(tup) == 3:
        return (tup[0], tup[1], tup[2])
    raise ValueError(f"nk must be int, 2-tuple, or 3-tuple (got {nk!r}).")


def _mesh_k3(nk3: Tuple[int, int, int]) -> np.ndarray:
    n1, n2, n3 = nk3
    g1 = np.arange(n1, dtype=np.float64) / float(n1)
    g2 = np.arange(n2, dtype=np.float64) / float(n2)
    g3 = np.arange(n3, dtype=np.float64) / float(n3)
    k1, k2, k3 = np.meshgrid(g1, g2, g3, indexing="ij")
    return np.stack([k1, k2, k3], axis=-1).reshape(-1, 3)


def _bloch_eval_3d(wtb: WannierTightBinding, k_frac: np.ndarray) -> np.ndarray:
    """Evaluates `H(k) = sum_R (H_R / ndegen_R) exp(2*pi*i k . R)` at `k_frac[(N_k, 3)]`."""
    r_vecs = np.asarray(wtb.r_vectors, dtype=np.float64)
    ndeg = np.maximum(1.0, np.asarray(wtb.ndegen, dtype=np.float64))
    hr = np.asarray(wtb.h_r_meV, dtype=np.complex128) / ndeg[:, None, None]
    phases = np.exp((2.0j * math.pi) * (np.asarray(k_frac, dtype=np.float64) @ r_vecs.T))  # (N_k, N_R)
    hk = np.einsum("kr,rab->kab", phases, hr)
    return 0.5 * (hk + np.conj(np.swapaxes(hk, -1, -2)))


@dataclass
class MagneticSupercellModel:
    """Commensurate `(L_1, L_2, L_3)` supercell expansion of a primitive `WannierTightBinding` + `InteractionKernel`."""

    wtb_prim: WannierTightBinding
    kernel_prim: InteractionKernel
    supercell: Tuple[int, int, int]
    n_cells: int
    cell_offsets: np.ndarray  # (N_cell, 3) integer offsets `r_s in [0..L1-1] x [0..L2-1] x [0..L3-1]`
    wtb_super: WannierTightBinding
    kernel_super: InteractionKernel
    prim_num_orb: int
    prim_num_sites: int


def build_magnetic_supercell_wannier(
    wtb: WannierTightBinding,
    kernel: InteractionKernel,
    supercell: Sequence[int] = (2, 2, 1),
) -> MagneticSupercellModel:
    """
    Folds an `M`-orbital primitive `WannierTightBinding` and local `InteractionKernel` onto a
    commensurate `(L_1, L_2, L_3)` magnetic supercell (`N_cell * M` orbitals), preserving exact
    Bravais hopping matrix elements (`R_prim = R_super * L + r_dest - r_src`).
    """
    if bool(getattr(wtb, "spinor", False)):
        raise ValueError(
            "Spinor WannierTightBinding models (spinor=True) already contain both spin projections "
            "and are not supported by collinear two-spin SDW Hartree-Fock."
        )
    if kernel.q_dependent is not None:
        raise ValueError("build_magnetic_supercell_wannier currently supports local InteractionKernel (q_dependent=None).")
    l1, l2, l3 = _normalize_supercell(supercell)
    L_arr = np.array([l1, l2, l3], dtype=np.int64)
    n_cells = int(l1 * l2 * l3)
    m_prim = int(wtb.num_wann)

    offsets: List[Tuple[int, int, int]] = [
        (i1, i2, i3) for i1 in range(l1) for i2 in range(l2) for i3 in range(l3)
    ]
    off_arr = np.array(offsets, dtype=np.int64)  # (N_cell, 3)
    off_lookup = {offsets[s]: s for s in range(n_cells)}

    r_prim = np.asarray(wtb.r_vectors, dtype=np.int64)
    ndeg = np.maximum(1, np.asarray(wtb.ndegen, dtype=np.int64))
    hr_prim = np.asarray(wtb.h_r_meV, dtype=np.complex128) / ndeg[:, None, None]

    m_sup = n_cells * m_prim
    blocks_sup: Dict[Tuple[int, int, int], np.ndarray] = {}
    for s_src, r_src in enumerate(offsets):
        r_src_v = np.array(r_src, dtype=np.int64)
        for ir in range(r_prim.shape[0]):
            h_mat = hr_prim[ir]
            if float(np.max(np.abs(h_mat))) <= 1.0e-16:
                continue
            r_tot = r_src_v + r_prim[ir]
            R_sup = tuple(int(r_tot[d] // L_arr[d]) for d in range(3))
            r_dst = tuple(int(r_tot[d] % L_arr[d]) for d in range(3))
            s_dst = off_lookup[r_dst]
            if R_sup not in blocks_sup:
                blocks_sup[R_sup] = np.zeros((m_sup, m_sup), dtype=np.complex128)
            # `<w_{r_src, a} | H | w_{R_sup * L + r_dst, b}> = H_{a, b}(R_sup * L + r_dst - r_src) = H_{a, b}(R_prim)`
            r0, r1 = s_src * m_prim, (s_src + 1) * m_prim
            c0, c1 = s_dst * m_prim, (s_dst + 1) * m_prim
            blocks_sup[R_sup][r0:r1, c0:c1] += h_mat

    if (0, 0, 0) not in blocks_sup:
        blocks_sup[(0, 0, 0)] = np.zeros((m_sup, m_sup), dtype=np.complex128)
    r_keys = sorted(blocks_sup.keys())

    prim_sites = [int(x) for x in wtb.orbital_site_indices]
    uniq_prim_sites = sorted(set(prim_sites))
    prim_site_rank = {st: idx for idx, st in enumerate(uniq_prim_sites)}
    n_prim_sites = len(uniq_prim_sites)

    sup_sites: List[int] = []
    sup_labels: List[str] = []
    for s_idx, r_off in enumerate(offsets):
        tag = f"({r_off[0]},{r_off[1]},{r_off[2]})"
        for a in range(m_prim):
            sup_sites.append(s_idx * n_prim_sites + prim_site_rank[prim_sites[a]])
            lbl_a = wtb.orbital_labels[a] if a < len(wtb.orbital_labels) else f"orb{a}"
            sup_labels.append(f"{lbl_a}@{tag}")

    wtb_super = WannierTightBinding(
        num_wann=m_sup,
        r_vectors=np.array(r_keys, dtype=np.int64),
        ndegen=np.ones(len(r_keys), dtype=np.int64),
        h_r_meV=np.array([blocks_sup[rk] for rk in r_keys], dtype=np.complex128),
        orbital_site_indices=sup_sites,
        orbital_labels=sup_labels,
        fermi_energy_meV=float(wtb.fermi_energy_meV),
    )

    # Replicate `kernel` block-diagonally across the `N_cell` supercell copies
    pb_prim = kernel.pairs
    p_prim = pb_prim.size
    pb_sup = same_site_pairs(sup_sites)
    # Build exact mapping from `(cell s, prim pair p)` to supercell pair index in `pb_sup`
    sup_pair_lookup = {(int(pb_sup.first[i]), int(pb_sup.second[i])): i for i in range(pb_sup.size)}
    u_s_sup = np.zeros((pb_sup.size, pb_sup.size), dtype=np.float64)
    u_c_sup = np.zeros((pb_sup.size, pb_sup.size), dtype=np.float64)
    u_b_sup = np.zeros((pb_sup.size, pb_sup.size), dtype=np.float64)
    for s_idx in range(n_cells):
        base = s_idx * m_prim
        idx_map = [
            sup_pair_lookup[(base + int(pb_prim.first[p]), base + int(pb_prim.second[p]))]
            for p in range(p_prim)
        ]
        ix = np.ix_(idx_map, idx_map)
        u_s_sup[ix] = np.real(kernel.u_spin)
        u_c_sup[ix] = np.real(kernel.u_charge)
        u_b_sup[ix] = np.real(kernel.u_bare)

    kernel_super = InteractionKernel(
        pairs=pb_sup,
        u_spin=u_s_sup,
        u_charge=u_c_sup,
        u_bare=u_b_sup,
        description=f"{kernel.description} [{l1}x{l2}x{l3} supercell]",
        metadata=dict(kernel.metadata),
    )
    return MagneticSupercellModel(
        wtb_prim=wtb,
        kernel_prim=kernel,
        supercell=(l1, l2, l3),
        n_cells=n_cells,
        cell_offsets=off_arr,
        wtb_super=wtb_super,
        kernel_super=kernel_super,
        prim_num_orb=m_prim,
        prim_num_sites=n_prim_sites,
    )


def _solve_mu_two_spin(eps_up: np.ndarray, eps_dn: np.ndarray, kT: float, target_electrons_super: float) -> float:
    kT_f = float(kT)
    e_min = float(min(np.min(eps_up), np.min(eps_dn)))
    e_max = float(max(np.max(eps_up), np.max(eps_dn)))
    lo_init = e_min - 45.0 * kT_f
    hi_init = e_max + 45.0 * kT_f
    nk = float(eps_up.shape[0])

    # Bracket from both below and above so insulating gaps (where Fermi tails hit float64 floor)
    # place mu at the exact mid-gap (preserving particle-hole symmetry mu = U/2 at half-filling).
    n_tol = 1.0e-13 * max(1.0, float(target_electrons_super))

    lo = lo_init
    hi = hi_init
    for _ in range(180):
        mid = 0.5 * (lo + hi)
        n_cur = float(np.sum(_fermi_dirac((eps_up - mid) / kT_f)) + np.sum(_fermi_dirac((eps_dn - mid) / kT_f))) / nk
        if n_cur < target_electrons_super - n_tol:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-14 * max(1.0, abs(mid)):
            break
    mu_lo = 0.5 * (lo + hi)

    lo = lo_init
    hi = hi_init
    for _ in range(180):
        mid = 0.5 * (lo + hi)
        n_cur = float(np.sum(_fermi_dirac((eps_up - mid) / kT_f)) + np.sum(_fermi_dirac((eps_dn - mid) / kT_f))) / nk
        if n_cur <= target_electrons_super + n_tol:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-14 * max(1.0, abs(mid)):
            break
    mu_hi = 0.5 * (lo + hi)
    return 0.5 * (mu_lo + mu_hi)


def _pair_expectation_from_bands(
    xi_km: np.ndarray,
    evecs_kam: np.ndarray,
    kT: float,
    pairs: PairBasis,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes `D[a, b] = <c^dag_b c_a> = (1/N_k) sum_{k, m} U[a, m] f(xi_{k,m}) U*[b, m]`
    and pair vector `n_P = <c^dag_{P1} c_{P2}> = D[P2, P1]`.
    """
    occ = _fermi_dirac(xi_km / float(kT))  # (N_k, M)
    # `D[a, b] = mean_k sum_m U[k, a, m] * occ[k, m] * conj(U[k, b, m])`
    u_w = evecs_kam * occ[:, None, :]
    dmat = np.einsum("kam,kbm->ab", u_w, np.conj(evecs_kam)) / float(xi_km.shape[0])
    dmat = 0.5 * (dmat + np.conj(dmat.T))
    n_pair = dmat[pairs.second, pairs.first]
    return dmat, n_pair


def _pair_vec_to_hermitian(vec_q: np.ndarray, pairs: PairBasis, m_orb: int) -> np.ndarray:
    out = np.zeros((m_orb, m_orb), dtype=np.complex128)
    np.add.at(out, (pairs.second, pairs.first), vec_q)
    return 0.5 * (out + np.conj(out.T))


class _RealPulayDiis:
    """Pulay DIIS accelerator on concatenated real state vectors."""

    def __init__(self, max_hist: int = 6) -> None:
        self.max_hist = int(max_hist)
        self.xs: List[np.ndarray] = []
        self.rs: List[np.ndarray] = []

    def step(self, x_in: np.ndarray, x_out: np.ndarray, mixing: float) -> np.ndarray:
        r = x_out - x_in
        if self.max_hist <= 1:
            return x_in + float(mixing) * r
        self.xs.append(x_out.copy())
        self.rs.append(r.copy())
        if len(self.xs) > self.max_hist:
            self.xs.pop(0)
            self.rs.pop(0)
        k = len(self.xs)
        if k < 2:
            return x_in + float(mixing) * r
        b_mat = np.ones((k + 1, k + 1), dtype=np.float64)
        b_mat[k, k] = 0.0
        diag_scale = max(1.0e-30, float(np.mean([abs(float(np.dot(r_i, r_i))) for r_i in self.rs])))
        for i in range(k):
            for j in range(i, k):
                val = float(np.dot(self.rs[i], self.rs[j]))
                b_mat[i, j] = val
                b_mat[j, i] = val
            b_mat[i, i] += 1.0e-13 * diag_scale
        rhs = np.zeros(k + 1, dtype=np.float64)
        rhs[k] = 1.0
        try:
            c = np.linalg.solve(b_mat, rhs)[:k]
            if not np.all(np.isfinite(c)) or float(np.max(np.abs(c))) > 20.0:
                return x_in + float(mixing) * r
            x_extrap = sum((float(c[i]) * self.xs[i] for i in range(k)), np.zeros_like(x_out))
            r_extrap = sum((float(c[i]) * self.rs[i] for i in range(k)), np.zeros_like(r))
            return x_extrap - (1.0 - float(mixing)) * r_extrap
        except np.linalg.LinAlgError:
            return x_in + float(mixing) * r


def _build_seed_moments_per_orbital(
    sup: MagneticSupercellModel,
    pattern: str,
    seed_amplitude: float,
    initial_moments: Sequence[float] | np.ndarray | None,
) -> np.ndarray:
    m_sup = int(sup.wtb_super.num_wann)
    m_prim = int(sup.prim_num_orb)
    if initial_moments is not None:
        arr = np.asarray(initial_moments, dtype=np.float64).reshape(-1)
        if arr.size == m_sup:
            return arr.copy()
        if arr.size == sup.n_cells:
            return np.repeat(arr, m_prim)
        if arr.size == sup.n_cells * sup.prim_num_sites:
            sites = sup.wtb_super.orbital_site_indices
            return np.array([arr[int(s)] for s in sites], dtype=np.float64)
        raise ValueError(
            f"initial_moments length {arr.size} must equal supercell orbitals ({m_sup}), "
            f"supercell sites ({sup.n_cells * sup.prim_num_sites}), or n_cells ({sup.n_cells})."
        )

    pat = str(pattern).strip().lower()
    amp = float(seed_amplitude)
    if abs(amp) <= 1.0e-15:
        return np.zeros(m_sup, dtype=np.float64)
    l1, l2, l3 = sup.supercell
    n_prim_sites = int(sup.prim_num_sites)
    if pat in ("neel", "checkerboard", "afm_2d", "g_type"):
        r_vecs = np.asarray(sup.wtb_prim.r_vectors, dtype=np.int64)
        hr = np.asarray(sup.wtb_prim.h_r_meV, dtype=np.complex128)
        active_axes = [
            ax
            for ax in range(3)
            if np.any((r_vecs[:, ax] != 0) & (np.max(np.abs(hr), axis=(1, 2)) > 1.0e-12))
        ]
        if not active_axes:
            if (l1 % 2 != 0) and (l2 % 2 != 0) and (l3 % 2 != 0):
                raise ValueError(
                    f"Magnetic pattern {pattern!r} is not commensurate with supercell {sup.supercell}: "
                    "at least one supercell dimension must be even."
                )
        else:
            odd_active = [ax for ax in active_axes if int(sup.supercell[ax]) % 2 != 0]
            if odd_active:
                raise ValueError(
                    f"Magnetic pattern {pattern!r} is not commensurate with supercell {sup.supercell}: "
                    f"hopping-connected periodic axis/axes {odd_active} have odd supercell length."
                )
    elif pat in ("stripe_x", "collinear_x", "pi_0"):
        if l1 % 2 != 0:
            raise ValueError(
                f"Magnetic pattern {pattern!r} is not commensurate with supercell {sup.supercell}: "
                "L1 must be a multiple of 2."
            )
    elif pat in ("stripe_y", "collinear_y", "0_pi"):
        if l2 % 2 != 0:
            raise ValueError(
                f"Magnetic pattern {pattern!r} is not commensurate with supercell {sup.supercell}: "
                "L2 must be a multiple of 2."
            )
    elif pat in ("stripe_yz", "0_pi_pi"):
        if (l2 % 2 != 0) and (l3 % 2 != 0):
            raise ValueError(
                f"Magnetic pattern {pattern!r} is not commensurate with supercell {sup.supercell}: "
                "L2 or L3 must be a multiple of 2."
            )
    elif pat in ("double_stripe", "up_up_dn_dn_x", "spin_charge_stripe_x", "up_0_dn_0"):
        if l1 % 4 != 0:
            raise ValueError(
                f"Magnetic pattern {pattern!r} is not commensurate with supercell {sup.supercell}: "
                "L1 must be a multiple of 4."
            )
    elif pat in ("bilayer_afm", "sublattice_afm"):
        if n_prim_sites < 2 and (l1 % 2 != 0) and (l2 % 2 != 0) and (l3 % 2 != 0):
            raise ValueError(
                f"Magnetic pattern {pattern!r} is not commensurate with supercell {sup.supercell} "
                f"and prim_num_sites={n_prim_sites}."
            )
    elif pat not in ("ferromagnetic", "fm"):
        raise ValueError(
            f"Unknown magnetic seed pattern {pattern!r}; expected 'neel', 'stripe_x', 'stripe_y', "
            "'stripe_yz', 'double_stripe', 'spin_charge_stripe_x', 'bilayer_afm', or 'ferromagnetic'."
        )

    out = np.zeros(m_sup, dtype=np.float64)
    prim_sites = sup.wtb_prim.orbital_site_indices
    for s_idx in range(sup.n_cells):
        rx, ry, rz = (int(x) for x in sup.cell_offsets[s_idx])
        if pat in ("neel", "checkerboard", "afm_2d", "g_type"):
            sgn_cell = -1.0 if ((rx + ry + rz) % 2 == 1) else 1.0
        elif pat in ("stripe_x", "collinear_x", "pi_0"):
            sgn_cell = -1.0 if (rx % 2 == 1) else 1.0
        elif pat in ("stripe_y", "collinear_y", "0_pi"):
            sgn_cell = -1.0 if (ry % 2 == 1) else 1.0
        elif pat in ("stripe_yz", "0_pi_pi"):
            sgn_cell = -1.0 if ((ry + rz) % 2 == 1) else 1.0
        elif pat in ("double_stripe", "up_up_dn_dn_x"):
            sgn_cell = 1.0 if ((rx % 4) in (0, 1)) else -1.0
        elif pat in ("spin_charge_stripe_x", "up_0_dn_0"):
            mod4 = rx % 4
            sgn_cell = 1.0 if mod4 == 0 else (-1.0 if mod4 == 2 else 0.0)
        elif pat in ("ferromagnetic", "fm"):
            sgn_cell = 1.0
        elif pat in ("bilayer_afm", "sublattice_afm"):
            sgn_cell = -1.0 if ((rx + ry + rz) % 2 == 1) else 1.0
        for a in range(m_prim):
            sgn_orb = sgn_cell * (-1.0 if (pat in ("bilayer_afm", "sublattice_afm") and (int(prim_sites[a]) % 2 == 1)) else 1.0)
            out[s_idx * m_prim + a] = amp * sgn_orb
    return out


def _classify_sdw_pattern(
    sup: MagneticSupercellModel,
    site_moments_muB: np.ndarray,
    order_threshold_muB: float,
    requested_pattern: str,
) -> str:
    """Classify the actual converged magnetic pattern from `site_moments_muB`."""
    m = np.asarray(site_moments_muB, dtype=np.float64).reshape(-1)
    if m.size == 0 or float(np.max(np.abs(m))) <= float(order_threshold_muB):
        return "paramagnetic"
    m_norm = m / float(np.linalg.norm(m))

    n_prim_sites = int(sup.prim_num_sites)
    candidates = [
        str(requested_pattern),
        "neel",
        "stripe_x",
        "stripe_y",
        "stripe_yz",
        "double_stripe",
        "spin_charge_stripe_x",
        "bilayer_afm",
        "ferromagnetic",
    ]
    seen: set[str] = set()
    best_pat = "custom_sdw"
    best_sim = -1.0
    for cand in candidates:
        key = cand.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            orb_ref = _build_seed_moments_per_orbital(sup, cand, 1.0, None)
        except ValueError:
            continue
        site_ref = np.zeros(m.size, dtype=np.float64)
        for a, st in enumerate(sup.wtb_super.orbital_site_indices):
            site_ref[int(st)] += float(orb_ref[a])
        rn = float(np.linalg.norm(site_ref))
        if rn <= 1.0e-12:
            continue
        sim = abs(float(np.dot(m_norm, site_ref / rn)))
        if sim > 0.995 and cand == str(requested_pattern):
            return str(requested_pattern)
        if sim > best_sim:
            best_sim = sim
            best_pat = cand
    return best_pat if best_sim > 0.99 else "custom_sdw"


def _infer_prim_site_positions_frac(wtb_prim: WannierTightBinding) -> np.ndarray:
    """
    Infers fractional intra-cell site positions `tau_u` (`(N_prim_sites, 3)`) from the periodic
    hopping graph of `wtb_prim` via harmonic (spring) embedding minimizing
    `sum_{u != v, R} ||H_{uv}(R)||_F * ||tau_v + R - tau_u||^2` with `tau_0 = 0`.
    """
    prim_sites = [int(x) for x in wtb_prim.orbital_site_indices]
    uniq_sites = sorted(set(prim_sites))
    n_sites = len(uniq_sites)
    if n_sites <= 1:
        return np.zeros((max(1, n_sites), 3), dtype=np.float64)

    site_rank = {st: idx for idx, st in enumerate(uniq_sites)}
    orbs_by_rank: List[List[int]] = [[] for _ in range(n_sites)]
    for orb_i, st in enumerate(prim_sites):
        orbs_by_rank[site_rank[st]].append(orb_i)

    r_vecs = np.asarray(wtb_prim.r_vectors, dtype=np.float64)
    ndeg = np.maximum(1.0, np.asarray(wtb_prim.ndegen, dtype=np.float64))
    hr = np.asarray(wtb_prim.h_r_meV, dtype=np.complex128) / ndeg[:, None, None]

    lap = np.zeros((n_sites, n_sites), dtype=np.float64)
    rhs = np.zeros((n_sites, 3), dtype=np.float64)
    for ir in range(r_vecs.shape[0]):
        rv = r_vecs[ir]
        h_mat = hr[ir]
        for u in range(n_sites):
            ou = orbs_by_rank[u]
            for v in range(n_sites):
                if u == v:
                    continue
                ov = orbs_by_rank[v]
                blk = h_mat[np.ix_(ou, ov)]
                w = float(np.linalg.norm(blk))
                if w <= 1.0e-12:
                    continue
                lap[u, u] += w
                lap[u, v] -= w
                rhs[u] += w * rv

    tau = np.zeros((n_sites, 3), dtype=np.float64)
    sub_lap = lap[1:, 1:]
    if float(np.max(np.abs(sub_lap))) > 1.0e-12:
        sol, _, _, _ = np.linalg.lstsq(sub_lap, rhs[1:], rcond=1.0e-12)
        tau[1:] = sol
    return tau


@dataclass
class SDWUnfoldedARPESResult:
    """Primitive-BZ Ku-Berlijn-Lee Bloch-unfolded ARPES spectral function of a broken-symmetry SDW state."""

    k_points_prim_frac: np.ndarray  # (N_k, 3)
    omegas: np.ndarray  # (N_w,)
    eta_broadening: float
    arpes_total: np.ndarray  # (N_k, N_w) summed over `sigma in {up, dn}`
    arpes_up: np.ndarray  # (N_k, N_w)
    arpes_dn: np.ndarray  # (N_k, N_w)
    unfolded_weights_up: np.ndarray  # (N_k, M_super)
    unfolded_weights_dn: np.ndarray  # (N_k, M_super)
    band_energies_up: np.ndarray  # (N_k, M_super) `xi_{k, nu, up} = E - mu`
    band_energies_dn: np.ndarray  # (N_k, M_super)
    weight_sum_rule_max_error: float  # `max_k |sum_nu W_{nu, sigma}(k) - M_prim|`


@dataclass
class SDWHartreeFockResult:
    """Self-consistent broken-symmetry collinear SDW / magnetic metal Hartree-Fock solution."""

    supercell_model: MagneticSupercellModel
    pattern: str
    double_counting: str
    nk_super: Tuple[int, int, int]
    kT: float
    mu: float
    paramagnetic_mu: float
    density_per_prim_cell: float
    g_factor: float
    converged: bool
    symmetry_broken: bool
    iterations: int
    self_consistency_residual: float
    free_energy_per_prim_cell: float
    paramagnetic_free_energy_per_prim_cell: float
    condensation_energy_per_prim_cell: float
    sigma_charge_super: np.ndarray  # (M_sup, M_sup)
    delta_spin_super: np.ndarray  # (M_sup, M_sup) exchange splitting `U^s m^z` (`Sigma_up = Sigma_c - Delta_z`)
    density_matrix_up: np.ndarray  # (M_sup, M_sup)
    density_matrix_dn: np.ndarray  # (M_sup, M_sup)
    n0_pair: np.ndarray  # (P_sup,) `(n^up_P + n^dn_P) / 2`
    nref_pair: np.ndarray  # (P_sup,)
    mz_pair: np.ndarray  # (P_sup,) `(n^up_P - n^dn_P) / 2`
    orbital_occupations_total: np.ndarray  # (M_sup,) `n_{a, up} + n_{a, dn}`
    orbital_moments_muB: np.ndarray  # (M_sup,) `g * <S^z_a> = (g / 2) (n_{a, up} - n_{a, dn})`
    site_occupations_total: np.ndarray  # (N_cell * N_prim_sites,)
    site_moments_muB: np.ndarray  # (N_cell * N_prim_sites,)
    max_site_moment_muB: float
    sdw_exchange_gap_max: float
    indirect_gap: float
    is_metallic: bool
    xi_up: np.ndarray  # (N_k_sup, M_sup)
    xi_dn: np.ndarray  # (N_k_sup, M_sup)
    evecs_up: np.ndarray  # (N_k_sup, M_sup, M_sup)
    evecs_dn: np.ndarray  # (N_k_sup, M_sup, M_sup)
    history: List[Dict[str, float]] = field(default_factory=list)
    elapsed_s: float = 0.0

    def unfolded_arpes(
        self,
        k_points_prim_frac: Sequence[Sequence[float]] | np.ndarray,
        omegas: Sequence[float] | np.ndarray,
        *,
        eta_broadening: float = 0.06,
    ) -> SDWUnfoldedARPESResult:
        """
        Computes the exact Ku-Berlijn-Lee (PRL 104, 216401) Bloch-unfolded ARPES spectral function
        `A(k, omega)` at arbitrary primitive-cell fractional wavevectors `k_points_prim_frac`
        (`(N_k, 2)` or `(N_k, 3)`).
        """
        k_raw = np.asarray(k_points_prim_frac, dtype=np.float64)
        if k_raw.ndim == 1:
            k_raw = k_raw[None, :]
        if k_raw.shape[1] == 2:
            k_prim = np.column_stack([k_raw, np.zeros(k_raw.shape[0], dtype=np.float64)])
        elif k_raw.shape[1] == 3:
            k_prim = k_raw.copy()
        else:
            raise ValueError("k_points_prim_frac must have 2 or 3 columns.")

        w_grid = np.asarray(omegas, dtype=np.float64).reshape(-1)
        eta = max(1.0e-6, float(eta_broadening))
        sup = self.supercell_model
        L_vec = np.array(sup.supercell, dtype=np.float64)
        k_sup = k_prim * L_vec[None, :]  # supercell fractional momentum `k_tilde = (L1*kx, L2*ky, L3*kz)`

        hk0 = _bloch_eval_3d(sup.wtb_super, k_sup)
        h_up = hk0 + (self.sigma_charge_super - self.delta_spin_super)[None, :, :]
        h_dn = hk0 + (self.sigma_charge_super + self.delta_spin_super)[None, :, :]
        e_up, u_up = np.linalg.eigh(0.5 * (h_up + np.conj(np.swapaxes(h_up, -1, -2))))
        e_dn, u_dn = np.linalg.eigh(0.5 * (h_dn + np.conj(np.swapaxes(h_dn, -1, -2))))
        xi_u = e_up - float(self.mu)
        xi_d = e_dn - float(self.mu)

        # Ku-Berlijn-Lee unfolding onto primitive Bloch state `psi_{k_prim}(s) = exp(+2*pi*i k_prim . r_s) / sqrt(N_cell)`:
        # `<psi_{k_prim}, a | u_nu> = (1 / sqrt(N_cell)) sum_s exp(-2*pi*i k_prim . r_s) u_nu(s, a)`
        n_k = k_prim.shape[0]
        n_c = int(sup.n_cells)
        m_p = int(sup.prim_num_orb)
        m_s = n_c * m_p
        # `phase_ks[ik, s] = exp(-2*pi*i k_prim[ik] . cell_offsets[s]) / sqrt(N_cell)`
        phase_ks = np.exp((-2.0j * math.pi) * (k_prim @ sup.cell_offsets.astype(np.float64).T)) / math.sqrt(float(n_c))

        u_up_4 = u_up.reshape(n_k, n_c, m_p, m_s)
        u_dn_4 = u_dn.reshape(n_k, n_c, m_p, m_s)
        proj_up = np.einsum("ks,ksam->kam", phase_ks, u_up_4)
        proj_dn = np.einsum("ks,ksam->kam", phase_ks, u_dn_4)
        w_up = np.sum(np.abs(proj_up) ** 2, axis=1)  # (N_k, M_super)
        w_dn = np.sum(np.abs(proj_dn) ** 2, axis=1)
        sr_err = float(
            max(
                np.max(np.abs(np.sum(w_up, axis=1) - float(m_p))),
                np.max(np.abs(np.sum(w_dn, axis=1) - float(m_p))),
            )
        )

        lor_u = (eta / math.pi) / (((w_grid[None, None, :] - xi_u[:, :, None]) ** 2) + eta * eta)
        lor_d = (eta / math.pi) / (((w_grid[None, None, :] - xi_d[:, :, None]) ** 2) + eta * eta)
        akw_up = np.einsum("km,kmw->kw", w_up, lor_u)
        akw_dn = np.einsum("km,kmw->kw", w_dn, lor_d)
        return SDWUnfoldedARPESResult(
            k_points_prim_frac=k_prim,
            omegas=w_grid.copy(),
            eta_broadening=eta,
            arpes_total=akw_up + akw_dn,
            arpes_up=akw_up,
            arpes_dn=akw_dn,
            unfolded_weights_up=w_up,
            unfolded_weights_dn=w_dn,
            band_energies_up=xi_u,
            band_energies_dn=xi_d,
            weight_sum_rule_max_error=sr_err,
        )


def run_sdw_hartree_fock(
    wtb: WannierTightBinding,
    kernel: InteractionKernel,
    *,
    supercell: Sequence[int] = (2, 2, 1),
    pattern: str = "neel",
    initial_moments: Sequence[float] | np.ndarray | None = None,
    seed_amplitude: float = 0.35,
    kT: float = 0.04,
    density: float = 1.0,
    nk_super: int | Sequence[int] = 12,
    double_counting: str = "full",  # "full" (bare model) or "relative" (subtract non-interacting charge HF)
    g_factor: float = 2.0,
    mixing: float = 0.45,
    diis_history: int = 6,
    max_iter: int = 160,
    tol: float = 1.0e-10,
    order_threshold_muB: float = 1.0e-4,
    external_zeeman_super: Tuple[np.ndarray, np.ndarray] | None = None,
) -> SDWHartreeFockResult:
    """
    Solves the self-consistent broken-symmetry collinear Spin-Density-Wave (SDW) Hartree-Fock equations
    on a commensurate `(L_1, L_2, L_3)` supercell at fixed electron density `density` per primitive cell.
    """
    t0 = time.perf_counter()
    if float(kT) <= 0.0:
        raise ValueError("kT must be positive.")
    dc = str(double_counting).strip().lower()
    if dc not in ("full", "relative"):
        raise ValueError("double_counting must be 'full' or 'relative'.")

    sup = build_magnetic_supercell_wannier(wtb, kernel, supercell=supercell)
    m_sup = int(sup.wtb_super.num_wann)
    m_prim = int(sup.prim_num_orb)
    target_n_sup = float(density) * float(sup.n_cells)
    if not (0.0 < target_n_sup < 2.0 * float(m_sup)):
        raise ValueError(f"density must lie in (0, {2 * m_prim}) electrons per primitive cell.")

    has_3d = bool(np.any(np.asarray(sup.wtb_super.r_vectors)[:, 2] != 0)) or sup.supercell[2] > 1
    nk3 = _normalize_nk3(nk_super, has_3d)
    k_mesh = _mesh_k3(nk3)
    hk0 = _bloch_eval_3d(sup.wtb_super, k_mesh)  # (N_k, M_sup, M_sup)

    pb = sup.kernel_super.pairs
    u_c = np.real(sup.kernel_super.u_charge)
    u_s = np.real(sup.kernel_super.u_spin)

    h_ext_up = np.zeros((m_sup, m_sup), dtype=np.complex128)
    h_ext_dn = np.zeros((m_sup, m_sup), dtype=np.complex128)
    if external_zeeman_super is not None:
        h_ext_up = np.asarray(external_zeeman_super[0], dtype=np.complex128)
        h_ext_dn = np.asarray(external_zeeman_super[1], dtype=np.complex128)

    # 1. Solve non-interacting & paramagnetic Hartree-Fock reference on the identical supercell k-mesh
    eps0, ev0 = np.linalg.eigh(hk0)
    mu0 = _solve_mu_two_spin(eps0, eps0, kT, target_n_sup)
    _, n_nonint = _pair_expectation_from_bands(eps0 - mu0, ev0, kT, pb)

    if dc == "relative":
        nref_pair = n_nonint.copy()
        n0_pm = n_nonint.copy()
        mu_pm = mu0
        eps_pm = eps0
    else:
        nref_pair = np.zeros(pb.size, dtype=np.complex128)
        # Converge paramagnetic (`m^z = 0`) charge HF for exact condensation energy `F_SDW - F_PM`
        n0_pm = n_nonint.copy()
        diis_pm = _RealPulayDiis(max_hist=max(1, diis_history))
        mu_pm = mu0
        eps_pm = eps0
        for _ in range(max_iter):
            sig_c_pm = _pair_vec_to_hermitian(u_c @ n0_pm, pb, m_sup)
            eps_pm, ev_pm = np.linalg.eigh(hk0 + sig_c_pm[None, :, :])
            mu_pm = _solve_mu_two_spin(eps_pm, eps_pm, kT, target_n_sup)
            _, n0_new = _pair_expectation_from_bands(eps_pm - mu_pm, ev_pm, kT, pb)
            if float(np.max(np.abs(n0_new - n0_pm))) <= tol:
                n0_pm = n0_new
                break
            x_in = np.concatenate([np.real(n0_pm), np.imag(n0_pm)])
            x_out = np.concatenate([np.real(n0_new), np.imag(n0_new)])
            x_nxt = diis_pm.step(x_in, x_out, mixing)
            n0_pm = x_nxt[: pb.size] + 1j * x_nxt[pb.size :]

    # Stationary variational Hartree-Fock Helmholtz free energy per primitive cell:
    #   `E_HF[D] = Tr(H_0 (D_up + D_dn)) + (n0 - nref)^dag U^c (n0 - nref) - mz^dag U^s mz`,
    #   `Tr(Sigma_up D_up + Sigma_dn D_dn) = 2 n0^dag U^c (n0 - nref) - 2 mz^dag U^s mz`,
    # hence `F_HF = Omega_band + mu * N_tot - (n0^dag U^c n0 - nref^dag U^c nref) + mz^dag U^s mz`.
    def _variational_free_energy_per_prim(
        xi_u_loc: np.ndarray,
        xi_d_loc: np.ndarray,
        mu_loc: float,
        n0_loc: np.ndarray,
        mz_loc: np.ndarray,
    ) -> float:
        om_b = _grand_potential_per_k(xi_u_loc, kT) + _grand_potential_per_k(xi_d_loc, kT)
        dc_charge = float(np.real(np.vdot(n0_loc, u_c @ n0_loc) - np.vdot(nref_pair, u_c @ nref_pair)))
        dc_spin = float(np.real(np.vdot(mz_loc, u_s @ mz_loc)))
        f_sup = om_b + float(mu_loc) * target_n_sup - dc_charge + dc_spin
        return f_sup / float(sup.n_cells)

    f_pm = _variational_free_energy_per_prim(
        eps_pm - mu_pm, eps_pm - mu_pm, mu_pm, n0_pm, np.zeros(pb.size, dtype=np.complex128)
    )

    # 2. Seed broken-symmetry spin polarization `mz_pair` on diagonal `(a, a)` orbital pairs
    seed_orb = _build_seed_moments_per_orbital(sup, pattern, seed_amplitude, initial_moments)
    diag_idx = pb.density_indices()
    mz_seed = np.zeros(pb.size, dtype=np.complex128)
    mz_seed[diag_idx] = 0.5 * seed_orb  # `<S^z_a> = m_a / 2` for `g = 2`

    def _run_scf_candidate(dh: int, mix_val: float, max_it_val: int, mz_init: np.ndarray) -> Dict[str, Any]:
        n0_c = n0_pm.copy()
        mz_c = mz_init.copy()
        diis_loc = _RealPulayDiis(max_hist=max(1, int(dh)))
        hist_loc: List[Dict[str, float]] = []
        conv_loc = False
        res_loc = float("inf")
        sig_c_loc = np.zeros((m_sup, m_sup), dtype=np.complex128)
        del_s_loc = np.zeros((m_sup, m_sup), dtype=np.complex128)
        it_loc = 0
        p_sz = pb.size

        for it in range(1, int(max_it_val) + 1):
            it_loc = it
            sig_c_loc = _pair_vec_to_hermitian(u_c @ (n0_c - nref_pair), pb, m_sup)
            del_s_loc = _pair_vec_to_hermitian(u_s @ mz_c, pb, m_sup)

            h_up = hk0 + (sig_c_loc - del_s_loc + h_ext_up)[None, :, :]
            h_dn = hk0 + (sig_c_loc + del_s_loc + h_ext_dn)[None, :, :]
            eps_u, ev_u_l = np.linalg.eigh(0.5 * (h_up + np.conj(np.swapaxes(h_up, -1, -2))))
            eps_d, ev_d_l = np.linalg.eigh(0.5 * (h_dn + np.conj(np.swapaxes(h_dn, -1, -2))))
            mu_l = _solve_mu_two_spin(eps_u, eps_d, kT, target_n_sup)
            xi_u_l = eps_u - mu_l
            xi_d_l = eps_d - mu_l

            _, n_u_l = _pair_expectation_from_bands(xi_u_l, ev_u_l, kT, pb)
            _, n_d_l = _pair_expectation_from_bands(xi_d_l, ev_d_l, kT, pb)
            n0_new = 0.5 * (n_u_l + n_d_l)
            mz_new = 0.5 * (n_u_l - n_d_l)

            res_loc = float(max(np.max(np.abs(n0_new - n0_c)), np.max(np.abs(mz_new - mz_c))))
            max_m = float(g_factor) * float(np.max(np.abs(np.real(mz_new[diag_idx]))))
            hist_loc.append({"iter": float(it), "residual": res_loc, "max_orb_moment_muB": max_m, "mu": float(mu_l)})
            if res_loc <= float(tol):
                n0_c = n0_new
                mz_c = mz_new
                sig_c_loc = _pair_vec_to_hermitian(u_c @ (n0_c - nref_pair), pb, m_sup)
                del_s_loc = _pair_vec_to_hermitian(u_s @ mz_c, pb, m_sup)
                conv_loc = True
                break

            x_in = np.concatenate([np.real(n0_c), np.imag(n0_c), np.real(mz_c), np.imag(mz_c)])
            x_out = np.concatenate([np.real(n0_new), np.imag(n0_new), np.real(mz_new), np.imag(mz_new)])
            x_nxt = diis_loc.step(x_in, x_out, mix_val)
            n0_c = x_nxt[0:p_sz] + 1j * x_nxt[p_sz : 2 * p_sz]
            mz_c = x_nxt[2 * p_sz : 3 * p_sz] + 1j * x_nxt[3 * p_sz : 4 * p_sz]

        # Final exact evaluation at `(sig_c_loc, del_s_loc)` so eigenstates match potentials to machine precision
        h_up = hk0 + (sig_c_loc - del_s_loc + h_ext_up)[None, :, :]
        h_dn = hk0 + (sig_c_loc + del_s_loc + h_ext_dn)[None, :, :]
        eps_u, ev_u_l = np.linalg.eigh(0.5 * (h_up + np.conj(np.swapaxes(h_up, -1, -2))))
        eps_d, ev_d_l = np.linalg.eigh(0.5 * (h_dn + np.conj(np.swapaxes(h_dn, -1, -2))))
        mu_l = _solve_mu_two_spin(eps_u, eps_d, kT, target_n_sup)
        xi_u_l = eps_u - mu_l
        xi_d_l = eps_d - mu_l
        dm_u_l, n_u_l = _pair_expectation_from_bands(xi_u_l, ev_u_l, kT, pb)
        dm_d_l, n_d_l = _pair_expectation_from_bands(xi_d_l, ev_d_l, kT, pb)
        f_loc = _variational_free_energy_per_prim(xi_u_l, xi_d_l, mu_l, 0.5 * (n_u_l + n_d_l), 0.5 * (n_u_l - n_d_l))
        return {
            "converged": conv_loc,
            "iterations": it_loc,
            "residual": res_loc,
            "free_energy": f_loc,
            "sig_c": sig_c_loc,
            "del_s": del_s_loc,
            "mu": mu_l,
            "xi_u": xi_u_l,
            "xi_d": xi_d_l,
            "ev_u": ev_u_l,
            "ev_d": ev_d_l,
            "dm_u": dm_u_l,
            "dm_d": dm_d_l,
            "n_u": n_u_l,
            "n_d": n_d_l,
            "history": hist_loc,
        }

    def _consider_candidate(cand: Dict[str, Any]) -> None:
        nonlocal best
        if cand["converged"] and (
            (not best["converged"]) or (cand["free_energy"] < best["free_energy"] - 1.0e-10)
        ):
            best = cand
        elif (not best["converged"]) and (not cand["converged"]) and cand["residual"] < best["residual"]:
            best = cand

    cand_primary = _run_scf_candidate(diis_history, mixing, max_iter, mz_seed)
    best = cand_primary
    if int(diis_history) > 1 and int(max_iter) >= 10:
        # Compare against damped linear mixing to prevent DIIS from collapsing to the paramagnetic
        # or a higher-free-energy saddle point.
        _consider_candidate(_run_scf_candidate(1, min(float(mixing), 0.45), max_iter, mz_seed))
    if int(max_iter) >= 10 and initial_moments is None and float(np.max(np.abs(mz_seed))) > 1.0e-12:
        # Also test a high-moment seed (for deep local minima such as double stripes) and a
        # zero-moment paramagnetic seed so the returned solution minimizes the variational free energy.
        hi_amp = max(0.90, 2.0 * abs(float(seed_amplitude)))
        mz_high = mz_seed * (hi_amp / max(abs(float(seed_amplitude)), 1.0e-12))
        _consider_candidate(_run_scf_candidate(diis_history, mixing, max_iter, mz_high))
        if int(diis_history) > 1:
            _consider_candidate(_run_scf_candidate(1, min(float(mixing), 0.45), max_iter, mz_high))
        mz_zero = np.zeros_like(mz_seed)
        _consider_candidate(_run_scf_candidate(1, min(float(mixing), 0.5), min(int(max_iter), 20), mz_zero))

    converged = bool(best["converged"])
    it_used = int(best["iterations"])
    res_norm = float(best["residual"])
    f_sdw = float(best["free_energy"])
    sig_c = best["sig_c"]
    del_s = best["del_s"]
    mu_cur = float(best["mu"])
    xi_u = best["xi_u"]
    xi_d = best["xi_d"]
    ev_u = best["ev_u"]
    ev_d = best["ev_d"]
    dm_u = best["dm_u"]
    dm_d = best["dm_d"]
    n_u = best["n_u"]
    n_d = best["n_d"]
    history = best["history"]

    orb_occ = np.real(np.diagonal(dm_u) + np.diagonal(dm_d))
    orb_mom = float(g_factor) * 0.5 * np.real(np.diagonal(dm_u) - np.diagonal(dm_d))

    n_sites_sup = int(sup.n_cells * sup.prim_num_sites)
    site_occ = np.zeros(n_sites_sup, dtype=np.float64)
    site_mom = np.zeros(n_sites_sup, dtype=np.float64)
    for a, st in enumerate(sup.wtb_super.orbital_site_indices):
        site_occ[int(st)] += float(orb_occ[a])
        site_mom[int(st)] += float(orb_mom[a])

    max_site_m = float(np.max(np.abs(site_mom))) if site_mom.size > 0 else 0.0
    sym_broken = bool(max_site_m > float(order_threshold_muB))
    resolved_pattern = _classify_sdw_pattern(sup, site_mom, order_threshold_muB, str(pattern))

    # Estimate indirect gap around Fermi level `xi = 0`: if any band crosses 0 or max(xi < 0) >= min(xi > 0), metallic!
    all_xi = np.concatenate([xi_u.reshape(-1), xi_d.reshape(-1)])
    occ_vals = all_xi[all_xi <= 0.0]
    emp_vals = all_xi[all_xi > 0.0]
    ind_gap = float(np.min(emp_vals) - np.max(occ_vals)) if (occ_vals.size > 0 and emp_vals.size > 0) else 0.0
    # Check if band dispersion spans across `E_F` (`min_k xi_{k, n} < 0 < max_k xi_{k, n}` for any band `(n, sigma)`)
    crosses_ef = False
    for xi_s in (xi_u, xi_d):
        if np.any((np.min(xi_s, axis=0) < -1.0e-5) & (np.max(xi_s, axis=0) > 1.0e-5)):
            crosses_ef = True
    is_met = bool(crosses_ef or ind_gap <= 2.0 * float(kT))

    return SDWHartreeFockResult(
        supercell_model=sup,
        pattern=resolved_pattern,
        double_counting=dc,
        nk_super=nk3,
        kT=float(kT),
        mu=float(mu_cur),
        paramagnetic_mu=float(mu_pm),
        density_per_prim_cell=float(density),
        g_factor=float(g_factor),
        converged=converged,
        symmetry_broken=sym_broken,
        iterations=it_used,
        self_consistency_residual=res_norm,
        free_energy_per_prim_cell=f_sdw,
        paramagnetic_free_energy_per_prim_cell=f_pm,
        condensation_energy_per_prim_cell=f_sdw - f_pm,
        sigma_charge_super=sig_c,
        delta_spin_super=del_s,
        density_matrix_up=dm_u,
        density_matrix_dn=dm_d,
        n0_pair=0.5 * (n_u + n_d),
        nref_pair=nref_pair,
        mz_pair=0.5 * (n_u - n_d),
        orbital_occupations_total=orb_occ,
        orbital_moments_muB=orb_mom,
        site_occupations_total=site_occ,
        site_moments_muB=site_mom,
        max_site_moment_muB=max_site_m,
        sdw_exchange_gap_max=float(np.max(np.abs(del_s))),
        indirect_gap=0.0 if crosses_ef else max(0.0, ind_gap),
        is_metallic=is_met,
        xi_up=xi_u,
        xi_dn=xi_d,
        evecs_up=ev_u,
        evecs_dn=ev_d,
        history=history,
        elapsed_s=time.perf_counter() - t0,
    )


def _lindhard_static_weights(xi_a: np.ndarray, xi_b: np.ndarray, kT: float) -> np.ndarray:
    """Exact `-(f(xi_a) - f(xi_b)) / (xi_a - xi_b) >= 0` with smooth `xi_a -> xi_b` derivative limit."""
    d = xi_a - xi_b
    fa = _fermi_dirac(xi_a / float(kT))
    fb = _fermi_dirac(xi_b / float(kT))
    fm = _fermi_dirac(0.5 * (xi_a + xi_b) / float(kT))
    deriv = fm * (1.0 - fm) / float(kT)
    small = np.abs(d) < (1.0e-5 * float(kT))
    d_safe = np.where(small, 1.0, d)
    return np.where(small, deriv, -(fa - fb) / d_safe)


def _compute_bare_bubble_py(
    xi_a: np.ndarray,  # (N_k, M)
    ev_a: np.ndarray,  # (N_k, M, M)
    xi_b_shifted: np.ndarray,  # (N_k, M) at `k + q`
    ev_b_shifted: np.ndarray,  # (N_k, M, M) at `k + q`
    pairs: PairBasis,
    kT: float,
    omegas: np.ndarray,  # (N_w,)
    eta: float,
    include_exact_static: bool = False,
) -> Tuple[np.ndarray, np.ndarray | None]:
    """
    Precomputed-vertex BLAS evaluation of `(chi_0)_{P Q}(q, omega + i*eta)` across all `omegas`
    (plus exact `eta = 0, omega = 0` static matrix when `include_exact_static=True`):
      `A[P, (k, m, n)] = conj(U_a[k, P1, m]) * U_b[k+q, P2, n]`
      `chi_0(z) = (A * c(z)[None, :]) @ A.conj().T`!
    """
    nk = int(xi_a.shape[0])
    inv_nk = 1.0 / float(nk)
    p_sz = pairs.size

    fa = _fermi_dirac(xi_a / float(kT))[:, :, None]  # (N_k, M, 1)
    fb = _fermi_dirac(xi_b_shifted / float(kT))[:, None, :]  # (N_k, 1, M)
    df = (fa - fb).reshape(-1)  # (N_k * M * M,)
    dxi = (xi_a[:, :, None] - xi_b_shifted[:, None, :]).reshape(-1)

    u1_conj = np.conj(ev_a[:, pairs.first, :])  # (N_k, P, M)
    u2 = ev_b_shifted[:, pairs.second, :]  # (N_k, P, M)
    # Build `(P, N_k * M * M)` vertex matrix
    a_full = np.transpose(u1_conj[:, :, :, None] * u2[:, :, None, :], (1, 0, 2, 3)).reshape(p_sz, -1)

    chi_static: np.ndarray | None = None
    if include_exact_static:
        w_st = _lindhard_static_weights(xi_a[:, :, None], xi_b_shifted[:, None, :], kT).reshape(-1) * inv_nk
        keep_st = w_st > 1.0e-15
        if np.any(keep_st):
            a_st = a_full[:, keep_st] * np.sqrt(w_st[keep_st])[None, :]
            chi_static = a_st @ np.conj(a_st.T)
        else:
            chi_static = np.zeros((p_sz, p_sz), dtype=np.complex128)

    if omegas.size == 0:
        return np.zeros((0, p_sz, p_sz), dtype=np.complex128), chi_static

    keep = np.abs(df) > 1.0e-14
    if not np.any(keep):
        return np.zeros((omegas.size, p_sz, p_sz), dtype=np.complex128), chi_static

    a_act = a_full[:, keep]  # (P, N_act)
    a_act_dag = np.conj(a_act.T)  # (N_act, P)
    df_act = (-inv_nk) * df[keep]
    dxi_act = dxi[keep]

    out = np.zeros((omegas.size, p_sz, p_sz), dtype=np.complex128)
    z_grid = omegas.astype(np.complex128) + 1j * float(eta)
    for iw in range(omegas.size):
        cw = df_act / (z_grid[iw] + dxi_act)
        out[iw] = (a_act * cw[None, :]) @ a_act_dag
    return out, chi_static


def _shift_k_mesh_arrays(
    xi: np.ndarray,
    evecs: np.ndarray,
    nk3: Tuple[int, int, int],
    s_idx: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    n1, n2, n3 = nk3
    m = xi.shape[1]
    xi_r = np.roll(xi.reshape(n1, n2, n3, m), shift=(-s_idx[0], -s_idx[1], -s_idx[2]), axis=(0, 1, 2)).reshape(-1, m)
    ev_r = np.roll(evecs.reshape(n1, n2, n3, m, m), shift=(-s_idx[0], -s_idx[1], -s_idx[2]), axis=(0, 1, 2)).reshape(-1, m, m)
    return xi_r, ev_r


def audit_sdw_goldstone_mode(
    hf_result: SDWHartreeFockResult,
    *,
    tol: float = 1.0e-6,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Audits the exact Ward-Takahashi Goldstone theorem on a converged collinear SDW state:
      `(I - chi_0^{+-}(q_super = 0, omega = 0) U^s_super) m^z_SDW == 0`.

    Also verifies longitudinal local thermodynamic stability (`min Re eig(I + X0_diag V_long) > 0`).
    """
    if not hf_result.symmetry_broken:
        return {
            "eligible": False,
            "symmetry_broken": False,
            "passed": False,
            "reason": "State is paramagnetic (m^z == 0); SU(2) spin rotation is unbroken so no Goldstone mode exists.",
        }

    sup = hf_result.supercell_model
    pb = sup.kernel_super.pairs
    u_s = np.real(sup.kernel_super.u_spin)
    u_c = np.real(sup.kernel_super.u_charge)

    cpp_mod = _try_load_sdw_cpp() if bool(use_cpp) else None
    if cpp_mod is not None:
        d_cpp = cpp_mod.compute_sdw_lindhard_rpa_cpp(
            xi_up=np.ascontiguousarray(hf_result.xi_up, dtype=np.float64),
            evecs_up=np.ascontiguousarray(hf_result.evecs_up, dtype=np.complex128),
            xi_dn=np.ascontiguousarray(hf_result.xi_dn, dtype=np.float64),
            evecs_dn=np.ascontiguousarray(hf_result.evecs_dn, dtype=np.complex128),
            nk3=list(hf_result.nk_super),
            q_shifts=[[0, 0, 0]],
            pair_first=[int(x) for x in pb.first],
            pair_second=[int(x) for x in pb.second],
            u_spin=np.ascontiguousarray(u_s, dtype=np.float64),
            u_charge=np.ascontiguousarray(u_c, dtype=np.float64),
            kT=float(hf_result.kT),
            omegas=np.zeros(0, dtype=np.float64),
            eta=0.05,
            include_static=True,
        )
        chi0_pm_0 = np.asarray(d_cpp["chi0_pm_static"][0], dtype=np.complex128)
        chi0_uu_0 = np.asarray(d_cpp["chi0_uu_static"][0], dtype=np.complex128)
        chi0_dd_0 = np.asarray(d_cpp["chi0_dd_static"][0], dtype=np.complex128)
    else:
        _, chi0_pm_0 = _compute_bare_bubble_py(
            hf_result.xi_up,
            hf_result.evecs_up,
            hf_result.xi_dn,
            hf_result.evecs_dn,
            pb,
            hf_result.kT,
            np.zeros(0, dtype=np.float64),
            0.05,
            include_exact_static=True,
        )
        _, chi0_uu_0 = _compute_bare_bubble_py(
            hf_result.xi_up,
            hf_result.evecs_up,
            hf_result.xi_up,
            hf_result.evecs_up,
            pb,
            hf_result.kT,
            np.zeros(0, dtype=np.float64),
            0.05,
            include_exact_static=True,
        )
        _, chi0_dd_0 = _compute_bare_bubble_py(
            hf_result.xi_dn,
            hf_result.evecs_dn,
            hf_result.xi_dn,
            hf_result.evecs_dn,
            pb,
            hf_result.kT,
            np.zeros(0, dtype=np.float64),
            0.05,
            include_exact_static=True,
        )
    assert chi0_pm_0 is not None and chi0_uu_0 is not None and chi0_dd_0 is not None

    p_sz = pb.size
    m_vec = hf_result.mz_pair
    m_norm = max(1.0e-30, float(np.linalg.norm(m_vec)))
    denom_pm = np.eye(p_sz, dtype=np.complex128) - (chi0_pm_0 @ u_s)
    wt_res = float(np.linalg.norm(denom_pm @ m_vec)) / m_norm

    eigs_pm = np.linalg.eigvals(chi0_pm_0 @ u_s)
    idx_closest = int(np.argmin(np.abs(eigs_pm - 1.0)))
    lam_goldstone = float(np.real(eigs_pm[idx_closest]))
    lam_max_trans = float(np.max(np.real(eigs_pm)))

    # Coupled `2P x 2P` longitudinal denominator `I_{2P} + diag(X0_uu, X0_dd) V_long`
    v_diag = 0.5 * (u_c - u_s)
    v_off = 0.5 * (u_c + u_s)
    v_long = np.block([[v_diag, v_off], [v_off, v_diag]])
    x0_diag = np.block(
        [
            [chi0_uu_0, np.zeros((p_sz, p_sz), dtype=np.complex128)],
            [np.zeros((p_sz, p_sz), dtype=np.complex128), chi0_dd_0],
        ]
    )
    denom_long = np.eye(2 * p_sz, dtype=np.complex128) + (x0_diag @ v_long)
    min_long_eig = float(np.min(np.real(np.linalg.eigvals(denom_long))))

    tol_eff = float(tol)
    trans_q0_stable = bool(lam_max_trans <= 1.0 + tol_eff)
    passed = bool(
        hf_result.converged
        and wt_res <= tol_eff
        and abs(lam_goldstone - 1.0) <= tol_eff
        and trans_q0_stable
        and min_long_eig > 1.0e-6
    )
    return {
        "eligible": bool(hf_result.converged),
        "converged": bool(hf_result.converged),
        "symmetry_broken": True,
        "ward_takahashi_rel_residual": wt_res,
        "goldstone_stoner_eigenvalue": lam_goldstone,
        "goldstone_eigenvalue_error": abs(lam_goldstone - 1.0),
        "max_transverse_q0_eigenvalue": lam_max_trans,
        "transverse_q0_locally_stable": trans_q0_stable,
        "min_longitudinal_denominator_eigenvalue": min_long_eig,
        "longitudinal_locally_stable": bool(min_long_eig > 1.0e-6),
        "tolerance": tol_eff,
        "passed": passed,
    }


@dataclass
class SDWGeneralizedRPAResult:
    """
    Primitive-BZ unfolded collective-mode Generalized RPA dynamical spin & charge susceptibilities
    in a broken-symmetry SDW state (`Im chi^{+-}(q, omega)`, `Im chi^{zz}(q, omega)`, `Im chi^{cc}(q, omega)`).
    """

    q_points_prim_frac: np.ndarray  # (N_q, 3)
    q_shifts_super: np.ndarray  # (N_q, 3) integer mesh shifts on `nk_super`
    omegas: np.ndarray  # (N_w,)
    eta_broadening: float
    chi_transverse_pm_phys: np.ndarray  # (N_q, N_w) complex `chi^{+-}_phys(q, w + i*eta)` (`<S^+ S^->` convention: `(1/2)(chi^{+-} + chi^{-+})` = `2 chi^{xx}`)
    chi_transverse_xx_imag: np.ndarray  # (N_q, N_w) `Im chi^{xx}_phys(q, w) >= 0` for `w > 0`
    chi_longitudinal_zz_imag: np.ndarray  # (N_q, N_w) `Im chi^{zz}_phys(q, w) >= 0` for `w > 0`
    chi_charge_cc_imag: np.ndarray  # (N_q, N_w) `Im chi^{cc}_phys(q, w) >= 0` for `w > 0`
    bare_transverse_xx_imag: np.ndarray  # (N_q, N_w) unenhanced bare SDW Lindhard `Im chi_0^{xx}(q, w)`
    static_max_transverse_eigenvalues: np.ndarray  # (N_q,) `max Re eig(chi_0^{+-}(q_super, 0) U^s)`
    goldstone_audit: Dict[str, Any]
    transverse_commensurate_instability: bool
    competing_instability_q_prim: Tuple[float, float, float] | None
    backend_used: str
    elapsed_s: float


def compute_sdw_generalized_rpa(
    hf_result: SDWHartreeFockResult,
    q_points_prim_frac: Sequence[Sequence[float]] | np.ndarray,
    omegas: Sequence[float] | np.ndarray,
    *,
    eta_broadening: float = 0.05,
    instability_tol: float = 1.0e-3,
    prim_site_positions_frac: Sequence[Sequence[float]] | np.ndarray | None = None,
    use_cpp: bool = True,
) -> SDWGeneralizedRPAResult:
    """
    Computes the primitive-BZ unfolded Generalized Broken-Symmetry RPA dynamical susceptibilities:
      - Transverse spin-wave (Goldstone magnon) channel: `chi^{xx}(q, w) = (1/4)[chi^{+-}(q, w) + chi^{-+}(q, w)]`,
      - Coupled `2P x 2P` longitudinal spin/amplitude & charge channels: `chi^{zz}(q, w)` and `chi^{cc}(q, w)`.

    Notes on mesh quantization: each primitive `q_prim` maps to supercell fractional `q_super = L * q_prim`,
    which is snapped to the nearest grid point on `hf_result.nk_super` (raises `ValueError` if `q_super` does
    not lie on the `nk_super` mesh within `1e-6`, preventing silent momentum aliasing!).
    """
    t0 = time.perf_counter()
    sup = hf_result.supercell_model
    pb = sup.kernel_super.pairs
    p_sz = pb.size
    u_s = np.real(sup.kernel_super.u_spin)
    u_c = np.real(sup.kernel_super.u_charge)
    nk3 = hf_result.nk_super

    q_raw = np.asarray(q_points_prim_frac, dtype=np.float64)
    if q_raw.ndim == 1:
        q_raw = q_raw[None, :]
    if q_raw.shape[1] == 2:
        q_prim = np.column_stack([q_raw, np.zeros(q_raw.shape[0], dtype=np.float64)])
    elif q_raw.shape[1] == 3:
        q_prim = q_raw.copy()
    else:
        raise ValueError("q_points_prim_frac must have 2 or 3 columns.")

    w_grid = np.asarray(omegas, dtype=np.float64).reshape(-1)
    eta = max(1.0e-6, float(eta_broadening))
    n_q = q_prim.shape[0]
    n_w = w_grid.size

    L_vec = np.array(sup.supercell, dtype=np.float64)
    nk_vec = np.array(nk3, dtype=np.float64)
    q_sup_mesh = (q_prim * L_vec[None, :]) * nk_vec[None, :]
    q_shifts = np.rint(q_sup_mesh).astype(np.int64)
    if float(np.max(np.abs(q_sup_mesh - q_shifts))) > 1.0e-5:
        raise ValueError(
            "All requested primitive q_points_prim_frac must be commensurate with `supercell * nk_super` "
            f"(supercell={sup.supercell}, nk_super={nk3}); choose q = m / (L * nk_super)."
        )
    q_shifts_mod = np.column_stack([q_shifts[:, d] % nk3[d] for d in range(3)])

    # Deduplicate supercell shifts so folded wavevectors (e.g. `q` and `q + Q_SDW`) share one supercell solve!
    uniq_map: Dict[Tuple[int, int, int], int] = {}
    uniq_shifts: List[List[int]] = []
    q_to_uniq = np.zeros(n_q, dtype=np.int64)
    for iq in range(n_q):
        key = (int(q_shifts_mod[iq, 0]), int(q_shifts_mod[iq, 1]), int(q_shifts_mod[iq, 2]))
        if key not in uniq_map:
            uniq_map[key] = len(uniq_shifts)
            uniq_shifts.append([key[0], key[1], key[2]])
        q_to_uniq[iq] = uniq_map[key]
    n_uq = len(uniq_shifts)

    cpp_mod = _try_load_sdw_cpp() if bool(use_cpp) else None
    backend = "python_numpy"

    if cpp_mod is not None:
        backend = "cpp20_eigen"
        d_cpp = cpp_mod.compute_sdw_lindhard_rpa_cpp(
            xi_up=np.ascontiguousarray(hf_result.xi_up, dtype=np.float64),
            evecs_up=np.ascontiguousarray(hf_result.evecs_up, dtype=np.complex128),
            xi_dn=np.ascontiguousarray(hf_result.xi_dn, dtype=np.float64),
            evecs_dn=np.ascontiguousarray(hf_result.evecs_dn, dtype=np.complex128),
            nk3=list(nk3),
            q_shifts=uniq_shifts,
            pair_first=[int(x) for x in pb.first],
            pair_second=[int(x) for x in pb.second],
            u_spin=np.ascontiguousarray(u_s, dtype=np.float64),
            u_charge=np.ascontiguousarray(u_c, dtype=np.float64),
            kT=float(hf_result.kT),
            omegas=np.ascontiguousarray(w_grid, dtype=np.float64),
            eta=eta,
            include_static=True,
        )
        rpa_pm_u = np.asarray(d_cpp["rpa_pm"], dtype=np.complex128)  # (N_uq, N_w, P, P)
        rpa_mp_u = np.asarray(d_cpp["rpa_mp"], dtype=np.complex128)
        bare_pm_u = np.asarray(d_cpp["bare_pm"], dtype=np.complex128)
        bare_mp_u = np.asarray(d_cpp["bare_mp"], dtype=np.complex128)
        rpa_zz_u = np.asarray(d_cpp["rpa_zz"], dtype=np.complex128)
        rpa_cc_u = np.asarray(d_cpp["rpa_cc"], dtype=np.complex128)
        chi0_pm_st_u = np.asarray(d_cpp["chi0_pm_static"], dtype=np.complex128)  # (N_uq, P, P)
    else:
        rpa_pm_u = np.zeros((n_uq, n_w, p_sz, p_sz), dtype=np.complex128)
        rpa_mp_u = np.zeros((n_uq, n_w, p_sz, p_sz), dtype=np.complex128)
        bare_pm_u = np.zeros((n_uq, n_w, p_sz, p_sz), dtype=np.complex128)
        bare_mp_u = np.zeros((n_uq, n_w, p_sz, p_sz), dtype=np.complex128)
        rpa_zz_u = np.zeros((n_uq, n_w, p_sz, p_sz), dtype=np.complex128)
        rpa_cc_u = np.zeros((n_uq, n_w, p_sz, p_sz), dtype=np.complex128)
        chi0_pm_st_u = np.zeros((n_uq, p_sz, p_sz), dtype=np.complex128)

        eye_p = np.eye(p_sz, dtype=np.complex128)
        eye_2p = np.eye(2 * p_sz, dtype=np.complex128)
        v_diag = 0.5 * (u_c - u_s)
        v_off = 0.5 * (u_c + u_s)
        v_long = np.block([[v_diag, v_off], [v_off, v_diag]])

        for iu, sh in enumerate(uniq_shifts):
            s_tup = (sh[0], sh[1], sh[2])
            xi_u_q, ev_u_q = _shift_k_mesh_arrays(hf_result.xi_up, hf_result.evecs_up, nk3, s_tup)
            xi_d_q, ev_d_q = _shift_k_mesh_arrays(hf_result.xi_dn, hf_result.evecs_dn, nk3, s_tup)

            c_pm, st_pm = _compute_bare_bubble_py(
                hf_result.xi_up, hf_result.evecs_up, xi_d_q, ev_d_q, pb, hf_result.kT, w_grid, eta, include_exact_static=True
            )
            c_mp, _ = _compute_bare_bubble_py(
                hf_result.xi_dn, hf_result.evecs_dn, xi_u_q, ev_u_q, pb, hf_result.kT, w_grid, eta, include_exact_static=False
            )
            c_uu, _ = _compute_bare_bubble_py(
                hf_result.xi_up, hf_result.evecs_up, xi_u_q, ev_u_q, pb, hf_result.kT, w_grid, eta, include_exact_static=False
            )
            c_dd, _ = _compute_bare_bubble_py(
                hf_result.xi_dn, hf_result.evecs_dn, xi_d_q, ev_d_q, pb, hf_result.kT, w_grid, eta, include_exact_static=False
            )
            assert st_pm is not None
            chi0_pm_st_u[iu] = st_pm
            bare_pm_u[iu] = c_pm
            bare_mp_u[iu] = c_mp

            for iw in range(n_w):
                rpa_pm_u[iu, iw] = np.linalg.solve(eye_p - c_pm[iw] @ u_s, c_pm[iw])
                rpa_mp_u[iu, iw] = np.linalg.solve(eye_p - c_mp[iw] @ u_s, c_mp[iw])
                x0_2p = np.zeros((2 * p_sz, 2 * p_sz), dtype=np.complex128)
                x0_2p[:p_sz, :p_sz] = c_uu[iw]
                x0_2p[p_sz:, p_sz:] = c_dd[iw]
                chi_2p = np.linalg.solve(eye_2p + x0_2p @ v_long, x0_2p)
                cuu_r = chi_2p[:p_sz, :p_sz]
                cud_r = chi_2p[:p_sz, p_sz:]
                cdu_r = chi_2p[p_sz:, :p_sz]
                cdd_r = chi_2p[p_sz:, p_sz:]
                # Physical `<S^z S^z>` (`S^z = (n_up - n_dn)/2`) and `<n n>` (`n = n_up + n_dn`):
                rpa_zz_u[iu, iw] = 0.25 * (cuu_r + cdd_r - cud_r - cdu_r)
                rpa_cc_u[iu, iw] = cuu_r + cdd_r + cud_r + cdu_r

    # Sublattice Fourier unfolding onto primitive-BZ physical susceptibility:
    # With `c^{prim}_{k_prim, a} = (1 / sqrt(N_cell)) sum_s exp(-2*pi*i k_prim . r_s) c_{k_sup, (s, a)}`,
    # same-site density/spin bilinears `(c^{prim}_{k_prim, a})^dag c^{prim}_{k_prim + q_prim, a}` carry phase
    # `exp(-2*pi*i q_prim . r_s)` on leg `P = (sa, sa)`, so contracting `v_form^dag @ chi_super @ v_form` with
    # `v_form[(sa, sa)] = exp(+2*pi*i q_prim . r_s) / sqrt(N_cell)` yields `<O(q_prim) O(-q_prim)> / N_prim`.
    n_c = int(sup.n_cells)
    m_p = int(sup.prim_num_orb)
    diag_pairs = pb.density_indices()  # length `M_sup = N_cell * M_prim`

    chi_pm_phys = np.zeros((n_q, n_w), dtype=np.complex128)
    chi_xx_im = np.zeros((n_q, n_w), dtype=np.float64)
    chi_zz_im = np.zeros((n_q, n_w), dtype=np.float64)
    chi_cc_im = np.zeros((n_q, n_w), dtype=np.float64)
    bare_xx_im = np.zeros((n_q, n_w), dtype=np.float64)
    max_st_eigs = np.zeros(n_q, dtype=np.float64)

    uq_max_eig = np.array(
        [float(np.max(np.real(np.linalg.eigvals(chi0_pm_st_u[iu] @ u_s)))) for iu in range(n_uq)],
        dtype=np.float64,
    )

    instab = False
    competing_q: Tuple[float, float, float] | None = None
    best_excess = 0.0

    # Intra-cell sublattice/site fractional positions `tau_a` for multi-site primitive cells
    prim_sites_list = [int(x) for x in sup.wtb_prim.orbital_site_indices]
    uniq_prim_sites = sorted(set(prim_sites_list))
    prim_site_rank = {st: idx for idx, st in enumerate(uniq_prim_sites)}
    if prim_site_positions_frac is not None:
        tau_sites = np.asarray(prim_site_positions_frac, dtype=np.float64)
        if tau_sites.ndim == 1:
            tau_sites = tau_sites[None, :]
        if tau_sites.shape[1] == 2:
            tau_sites = np.column_stack([tau_sites, np.zeros(tau_sites.shape[0], dtype=np.float64)])
    else:
        if len(uniq_prim_sites) >= 2:
            warnings.warn(
                "Multi-site primitive cell has >= 2 sites but prim_site_positions_frac was not supplied; "
                "inferring intra-cell site positions from hoppings is ambiguous (including interlayer heights) "
                "and may violate total-spin conservation at finite q. Pass prim_site_positions_frac explicitly.",
                UserWarning,
                stacklevel=2,
            )
        tau_sites = _infer_prim_site_positions_frac(sup.wtb_prim)
    tau_orb = np.array([tau_sites[prim_site_rank[prim_sites_list[a]]] for a in range(m_p)], dtype=np.float64)

    for iq in range(n_q):
        iu = int(q_to_uniq[iq])
        max_st_eigs[iq] = uq_max_eig[iu]
        if uq_max_eig[iu] > 1.0 + float(instability_tol):
            instab = True
            if uq_max_eig[iu] - 1.0 > best_excess:
                best_excess = uq_max_eig[iu] - 1.0
                competing_q = (float(q_prim[iq, 0]), float(q_prim[iq, 1]), float(q_prim[iq, 2]))

        # Form-factor vector `v_form[P]` of length `P_sup` supported on `diag_pairs` `(s, a)`,
        # including both supercell offset `r_s` and intra-cell sublattice position `tau_a`.
        ph_s = np.exp((2.0j * math.pi) * (sup.cell_offsets.astype(np.float64) @ q_prim[iq])) / math.sqrt(float(n_c))
        ph_a = np.exp((2.0j * math.pi) * (tau_orb @ q_prim[iq]))
        v_form = np.zeros(p_sz, dtype=np.complex128)
        for s_idx in range(n_c):
            v_form[diag_pairs[s_idx * m_p : (s_idx + 1) * m_p]] = ph_s[s_idx] * ph_a
        v_conj = np.conj(v_form)

        cpm = np.einsum("p,wpq,q->w", v_conj, rpa_pm_u[iu], v_form)
        cmp = np.einsum("p,wpq,q->w", v_conj, rpa_mp_u[iu], v_form)
        bpm = np.einsum("p,wpq,q->w", v_conj, bare_pm_u[iu], v_form)
        bmp = np.einsum("p,wpq,q->w", v_conj, bare_mp_u[iu], v_form)
        czz = np.einsum("p,wpq,q->w", v_conj, rpa_zz_u[iu], v_form)
        ccc = np.einsum("p,wpq,q->w", v_conj, rpa_cc_u[iu], v_form)

        chi_pm_phys[iq] = cpm
        # Note `S^x = (S^+ + S^-) / 2` -> `chi^{xx} = (1 / 4) (chi^{+-} + chi^{-+})`, so in the paramagnetic limit `chi^{xx} == chi^{zz}`!
        chi_xx_im[iq] = 0.25 * np.imag(cpm + cmp)
        bare_xx_im[iq] = 0.25 * np.imag(bpm + bmp)
        chi_zz_im[iq] = np.imag(czz)
        chi_cc_im[iq] = np.imag(ccc)

    g_audit = audit_sdw_goldstone_mode(hf_result, use_cpp=use_cpp)
    return SDWGeneralizedRPAResult(
        q_points_prim_frac=q_prim,
        q_shifts_super=q_shifts_mod,
        omegas=w_grid.copy(),
        eta_broadening=eta,
        chi_transverse_pm_phys=chi_pm_phys,
        chi_transverse_xx_imag=chi_xx_im,
        chi_longitudinal_zz_imag=chi_zz_im,
        chi_charge_cc_imag=chi_cc_im,
        bare_transverse_xx_imag=bare_xx_im,
        static_max_transverse_eigenvalues=max_st_eigs,
        goldstone_audit=g_audit,
        transverse_commensurate_instability=instab,
        competing_instability_q_prim=competing_q,
        backend_used=backend,
        elapsed_s=time.perf_counter() - t0,
    )


def predict_sdw_nuclear_fields(
    hf_result: SDWHartreeFockResult,
    hyperfine_bonds: Sequence[Tuple[Sequence[int], int, np.ndarray | Sequence[Sequence[float]] | float]],
    *,
    moment_direction: Sequence[float] = (1.0, 0.0, 0.0),
    dedup_tol_T: float = 1.0e-6,
) -> Dict[str, Any]:
    """
    Maps the self-consistent sublattice magnetic moments `{m_{s, site}}` [`mu_B`] of `hf_result`
    through `3 x 3` hyperfine coupling tensors `A_j` [`T / mu_B`] to compute the local nuclear
    internal fields `B_int` across all `N_cell` magnetic sublattices.

    Parameters
    ----------
    hyperfine_bonds :
        Sequence of `(delta_R_prim, prim_site_index, A_tensor_T_per_muB)` relative to a reference
        nuclear site in primitive cell `(0, 0, 0)`, where `delta_R_prim = (dx, dy, dz)` is the
        integer primitive-cell offset to the coupled magnetic ion `prim_site_index in [0..N_prim_sites-1]`,
        and `A_tensor_T_per_muB` is either a scalar isotropic coupling (`T / mu_B`) or a `3 x 3` tensor.
    moment_direction :
        3D unit vector in crystal/EFG coordinates along which the collinear SDW moments point.
    """
    sup = hf_result.supercell_model
    e_hat = np.asarray(moment_direction, dtype=np.float64).reshape(3)
    en = float(np.linalg.norm(e_hat))
    if en <= 1.0e-12:
        raise ValueError("moment_direction must be non-zero.")
    e_hat = e_hat / en

    l1, l2, l3 = sup.supercell
    n_p_sites = int(sup.prim_num_sites)
    off_lookup = {tuple(int(x) for x in sup.cell_offsets[s]): s for s in range(sup.n_cells)}

    parsed_bonds: List[Tuple[np.ndarray, int, np.ndarray]] = []
    for d_r, p_site, a_raw in hyperfine_bonds:
        dr_arr = np.zeros(3, dtype=np.int64)
        dr_in = [int(x) for x in d_r]
        dr_arr[: min(3, len(dr_in))] = dr_in[: min(3, len(dr_in))]
        ps = int(p_site)
        if not (0 <= ps < n_p_sites):
            raise ValueError(f"prim_site_index {ps} out of range [0, {n_p_sites - 1}].")
        if isinstance(a_raw, (int, float, np.floating, np.integer)):
            a_mat = float(a_raw) * np.eye(3, dtype=np.float64)
        else:
            a_mat = np.asarray(a_raw, dtype=np.float64).reshape(3, 3)
        parsed_bonds.append((dr_arr, ps, a_mat))

    fields_by_cell = np.zeros((sup.n_cells, 3), dtype=np.float64)
    for s_nuc in range(sup.n_cells):
        r_nuc = sup.cell_offsets[s_nuc]
        b_vec = np.zeros(3, dtype=np.float64)
        for dr_arr, ps, a_mat in parsed_bonds:
            r_ion = (
                int((r_nuc[0] + dr_arr[0]) % l1),
                int((r_nuc[1] + dr_arr[1]) % l2),
                int((r_nuc[2] + dr_arr[2]) % l3),
            )
            s_ion = off_lookup[r_ion]
            m_scalar = float(hf_result.site_moments_muB[s_ion * n_p_sites + ps])
            b_vec += a_mat @ (m_scalar * e_hat)
        fields_by_cell[s_nuc] = b_vec

    # Group crystallographically equivalent cells into distinct internal-field components `(weight, B_int_T)`
    clusters: List[Tuple[int, np.ndarray]] = []
    for s_nuc in range(sup.n_cells):
        bv = fields_by_cell[s_nuc]
        matched = False
        for ci, (cnt, b_ref) in enumerate(clusters):
            if float(np.linalg.norm(bv - b_ref)) <= float(dedup_tol_T):
                clusters[ci] = (cnt + 1, (cnt * b_ref + bv) / float(cnt + 1))
                matched = True
                break
        if not matched:
            clusters.append((1, bv.copy()))

    components = [(float(cnt) / float(sup.n_cells), b_ref.copy()) for cnt, b_ref in clusters]
    comp_mags = [float(np.linalg.norm(bv)) for _, bv in components]
    uniq_mags: List[float] = []
    for mg in sorted(comp_mags):
        if not uniq_mags or abs(mg - uniq_mags[-1]) > float(dedup_tol_T):
            uniq_mags.append(mg)
    return {
        "n_cells": int(sup.n_cells),
        "moment_direction": e_hat,
        "fields_by_cell_T": fields_by_cell,
        "field_magnitudes_by_cell_T": np.linalg.norm(fields_by_cell, axis=1),
        "components": components,
        "component_field_magnitudes_T": comp_mags,
        "distinct_field_magnitudes_T": uniq_mags,
    }


def simulate_sdw_nqr_spectrum(
    hf_result: SDWHartreeFockResult,
    freqs_MHz: Sequence[float] | np.ndarray,
    hyperfine_bonds: Sequence[Tuple[Sequence[int], int, np.ndarray | Sequence[Sequence[float]] | float]],
    *,
    moment_direction: Sequence[float] = (1.0, 0.0, 0.0),
    isotope: str | None = None,
    spin: float | None = None,
    gamma_MHz_per_T: float | None = None,
    nu_Q_MHz: float = 0.0,
    eta_fixed: float = 0.0,
    efg_rotation: np.ndarray | None = None,
    field_spread_sigma: float = 0.0,
    fwhm_MHz: float = 0.12,
    lineshape: str = "lorentzian",
) -> Dict[str, Any]:
    """
    End-to-end forward simulation from a self-consistent `SDWHartreeFockResult` through `3 x 3`
    hyperfine tensors `A_{ns}` to the multi-sublattice internal-field NQR / zero-field NMR spectrum.
    """
    hf_map = predict_sdw_nuclear_fields(
        hf_result, hyperfine_bonds, moment_direction=moment_direction
    )
    spec = simulate_nqr_internal_field_spectrum(
        freqs_MHz,
        isotope=isotope,
        spin=spin,
        gamma_MHz_per_T=gamma_MHz_per_T,
        nu_Q_MHz=nu_Q_MHz,
        eta_fixed=eta_fixed,
        efg_rotation=efg_rotation,
        components=[(w, bv.tolist()) for w, bv in hf_map["components"]],
        field_spread_sigma=field_spread_sigma,
        fwhm_MHz=fwhm_MHz,
        lineshape=lineshape,
    )
    out = dict(spec)
    out["sublattice_fields"] = hf_map
    return out
