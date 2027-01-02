# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
tj_model.py — No-Double-Occupancy (`d = 3`) `t-J` & Multilayer `t-t_perp-J-J_perp` Doped
Correlated Electron Engine (`family = "tj_lattice"`)
=========================================================================================

Implements the Gutzwiller-projected no-double-occupancy (`n_i <= 1`, local Hilbert space
`d = 3`: `{|0>, |up>, |dn>}`) `t-J`, `t-t'-J-J'-V`, and multilayer (bilayer & trilayer)
`t-t_perp-J-J_perp` models across 1D chains, 2D ladders/cylinders/tori, multilayer planes
(`L_x x L_y x L_z` with vertical-rung-major ordering matching `MultilayerHubbardModel`),
and arbitrary custom bond graphs:

.. math::
    H_{t\text{-}J} =
      -\sum_{\langle ij\rangle,\sigma} t_{ij}\left(\tilde{c}^\dagger_{i\sigma}\tilde{c}_{j\sigma}
      + \tilde{c}^\dagger_{j\sigma}\tilde{c}_{i\sigma}\right)
      + \sum_{\langle ij\rangle} J_{ij}\left(\mathbf{S}_i \cdot \mathbf{S}_j
      - \frac{\alpha_{nn}}{4} n_i n_j\right)
      + \sum_{\langle ij\rangle} V_{ij} n_i n_j
      + \sum_i \left(\epsilon_i n_i - h_i^z S_i^z - h^x S_i^x\right)
      + H_{3\text{-site}},

with optional full 2nd-order Schrieffer-Wolff 3-site correlated hopping (`include_three_site=True`):

.. math::
    H_{3\text{-site}} =
      -\lambda_3 \sum_j \sum_{\substack{i \neq k \\ (i \sim j,\; k \sim j)}}
      \frac{t_{ij} t_{jk}}{U_{\mathrm{eff}}}
      \sum_\sigma \left(
        \tilde{c}^\dagger_{i\sigma} n_{j\bar{\sigma}} \tilde{c}_{k\sigma}
        - \tilde{c}^\dagger_{i\bar{\sigma}} S_j^{\sigma\bar{\sigma}} \tilde{c}_{k\sigma}
      \right),

where :math:`\tilde{c}_{i\sigma} = (1 - n_{i\bar{\sigma}}) c_{i\sigma}`,
:math:`S_j^{\uparrow\downarrow} = S_j^+`, and :math:`S_j^{\downarrow\uparrow} = S_j^-`.

Core Solvers & Diagnostics:
---------------------------
1. **Combinadic-Factored `(D_occ, D_spin)` Canonical `(N_up, N_down)` Lanczos ED**
   (`TJLatticeModel.exact_sector_ed`, accelerated in multi-core C++20 via `cpp/tj_eigen.hpp`):
   Factors the no-double-occupancy sector dimension
   :math:`\dim = \binom{N}{N_e}\binom{N_e}{N_\uparrow} = \frac{N!}{N_h!\,N_\uparrow!\,N_\downarrow!}`
   into contiguous `(occ_idx, spin_idx)` coordinates in the site-ordered Gutzwiller basis,
   where fermionic Jordan-Wigner signs depend *solely* on `m_occ`, reducing `4x4` 2-hole 2D square
   and `4x2x2` 2-hole bilayer sectors from `1.31 x 10^8` (Hubbard) to `411,840` states.
2. **Graded Jordan-Wigner `d = 3` Finite-State-Automaton MPO 2-Site DMRG / MPS**
   (`build_graded_tj_mpo`, `TJLatticeModel.run_dmrg`, accelerated in C++20 `run_real_fsa_dmrg_cpp`):
   Exact real-valued `d = 3` FSA MPO propagating `F_r = (-1)^{n_r} = diag(1, -1, -1)` across
   2-site and 3-site fermionic flights with 2-channel quadratic `(N_tot, 2*Sz)` targeting,
   multi-configuration `(N_up, N_down)` superposition initialization, White subspace density-matrix
   mixing, and exact `O(N)` `<H^2> - <H>^2` variance certification (`N = 24..48+`).
3. **4-Point Wick-Subtracted Superconducting Pairing & 2-Hole Pair-Binding Energy**
   (`compute_tj_pair_binding`):
   Site-disjoint intralayer (`d_{x^2-y^2}` vs `s_ext`) and interlayer (`s_+-`: `P_{BB}^{conn}`,
   `P_{AA}^{conn}`, `P_{BA}^{conn}`) singlet pairing plus canonical 2-hole pair-binding energy
   :math:`\Delta_{\mathrm{pair}} = [E_0(2\text{h}) - E_0(0\text{h})] - 2[E_0(1\text{h}) - E_0(0\text{h})]`.
4. **Finite-Temperature `cTPQ`/`mTPQ`/Exact Gibbs & Eskes-Meinders-Sawatzky Mott Spectral Sum Rules**
   (`run_tj_thermodynamics`, `compute_tj_dynamical_response`, and `Purification`/`METTS` integration):
   Audits both dynamical spin/charge structure factors `S(q, w), N(q, w)` and the anomalous doped
   Mott addition spectral-weight transfer :math:`\frac{1}{N}\sum_{\mathbf{k},\sigma}\int\frac{d\omega}{2\pi}A^+_\sigma(\mathbf{k},\omega) = 2x`
   alongside removal weight :math:`1 - x`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .lattice_graph_components import EXTRA_HOPPING, connected_groups, links_between_groups
from .spin1 import LocalHilbertSpace, LocalOperatorMPO, safe_svd
from .stm import (
    start_state_run,
    stm_check_stopped,
    stm_publish_krylov_step,
    stm_publish_variational_sweep,
)
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    MUB_MEV_PER_T,
    R_GAS_J_PER_MOL_K,
    SpecificationNotes,
    coupling_unit,
    energy_to_mev,
    field_in_tesla,
    is_bohr_magneton,
    positions_of_sites,
    shortest_distance,
    van_vleck_part,
)

try:
    import equipoise_cpp as _cpp  # type: ignore

    HAS_TJ_CPP = hasattr(_cpp, "solve_tj_lanczos_ed_cpp")
    HAS_TJ_DMRG_CPP = hasattr(_cpp, "run_real_fsa_dmrg_cpp")
except Exception:  # pragma: no cover
    _cpp = None
    HAS_TJ_CPP = False
    HAS_TJ_DMRG_CPP = False


MAX_TJ_SECTOR_ED_DIM_PY = 1_500_000
MAX_TJ_SECTOR_ED_DIM_CPP = 12_000_000


# ============================================================================
# 1. Local `d = 3` Gutzwiller Space (`|0>, |up>, |dn>`) & Graded JW FSA MPO
# ============================================================================


def local_tj_space() -> LocalHilbertSpace:
    """
    Canonical no-double-occupancy `d = 3` local Hilbert space with basis `("0", "up", "dn")`
    and `U(1)_{Sz}` integer-scaled charges `2 * S^z = (0, +1, -1)` (`u1_scale = 0.5`).
    """
    eye3 = np.eye(3, dtype=np.complex128)
    f_par = np.diag(np.array([1.0, -1.0, -1.0], dtype=np.complex128))
    n_op = np.diag(np.array([0.0, 1.0, 1.0], dtype=np.complex128))
    n_hole = np.diag(np.array([1.0, 0.0, 0.0], dtype=np.complex128))
    n_up = np.diag(np.array([0.0, 1.0, 0.0], dtype=np.complex128))
    n_dn = np.diag(np.array([0.0, 0.0, 1.0], dtype=np.complex128))
    sz = np.diag(np.array([0.0, 0.5, -0.5], dtype=np.complex128))
    sp = np.zeros((3, 3), dtype=np.complex128)
    sp[1, 2] = 1.0
    sm = sp.conj().T
    sx = 0.5 * (sp + sm)
    sy = -0.5j * (sp - sm)

    cdag_up = np.zeros((3, 3), dtype=np.complex128)
    cdag_up[1, 0] = 1.0
    c_up = cdag_up.conj().T

    cdag_dn = np.zeros((3, 3), dtype=np.complex128)
    cdag_dn[2, 0] = 1.0
    c_dn = cdag_dn.conj().T

    return LocalHilbertSpace(
        kind="tj_site",
        dim=3,
        basis_labels=("0", "up", "dn"),
        u1_charges=(0, 1, -1),
        u1_scale=0.5,
        operators={
            "I": eye3,
            "F": f_par,
            "n": n_op,
            "n_hole": n_hole,
            "n_up": n_up,
            "n_dn": n_dn,
            "Sx": sx,
            "Sy": sy,
            "Sz": sz,
            "Sp": sp,
            "Sm": sm,
            "c_up": c_up,
            "cdag_up": cdag_up,
            "c_dn": c_dn,
            "cdag_dn": cdag_dn,
        },
    )


def build_canonical_tj_tfd_super_mps(
    n_sites: int,
    n_elec: int,
) -> Tuple[List[np.ndarray], float]:
    """
    Constructs the exact, analytically right-orthonormal (`A_k A_k^H == I`) and unit-norm
    canonical-`N_e` thermofield-double super-MPS `|TFD_{N_e}(0)>` on `d = 3` (`|0>, |up>, |dn>`),
    with exact bond dimension `max_k chi_k = min(N_e, N - N_e) + 1` and exact infinite-temperature
    log partition function `ln Z_0 = ln[comb(N, N_e) * 2^{N_e}]`.
    """
    n = int(n_sites)
    ne = int(n_elec)
    if n < 1:
        raise ValueError(f"n_sites must be >= 1, got {n}")
    if not (0 <= ne <= n):
        raise ValueError(f"n_elec={ne} out of no-double-occupancy range [0, {n}]")

    ln_z0 = (
        math.lgamma(n + 1)
        - math.lgamma(ne + 1)
        - math.lgamma(n - ne + 1)
        + float(ne) * math.log(2.0)
    )

    def _q_bounds(k_idx: int) -> Tuple[int, int]:
        return max(0, ne - (n - k_idx)), min(k_idx, ne)

    tensors: List[np.ndarray] = []
    for k in range(n):
        q_lo, q_hi = _q_bounds(k)
        qn_lo, qn_hi = _q_bounds(k + 1)
        cl = q_hi - q_lo + 1
        cr = qn_hi - qn_lo + 1
        ak = np.zeros((cl, 3, 3, cr), dtype=np.complex128)
        m_rem = n - k
        for q in range(q_lo, q_hi + 1):
            r_rem = ne - q
            row = q - q_lo
            if r_rem < m_rem:
                # Hole (s = 0): conditional probability (m_rem - r_rem) / m_rem
                p0 = float(m_rem - r_rem) / float(m_rem)
                ak[row, 0, 0, q - qn_lo] = math.sqrt(p0)
            if r_rem > 0:
                # Spin up (s = 1) or spin down (s = 2): conditional probability r_rem / (2 * m_rem) each
                p_spin = float(r_rem) / float(2 * m_rem)
                amp_s = math.sqrt(p_spin)
                col1 = (q + 1) - qn_lo
                ak[row, 1, 1, col1] = amp_s
                ak[row, 2, 2, col1] = amp_s
        tensors.append(ak)
    return tensors, float(ln_z0)


def build_fixed_sector_tj_tfd_super_mps(
    n_sites: int,
    n_up: int,
    n_down: int,
) -> Tuple[List[np.ndarray], float]:
    """
    Constructs the exact, analytically right-orthonormal unit-norm `(n_up, n_down)` canonical
    TFD super-MPS `|TFD_{n_up, n_down}(0)>` with `ln Z_0 = ln[comb(N, N_e) * comb(N_e, n_up)]`.
    """
    n = int(n_sites)
    nu = int(n_up)
    nd = int(n_down)
    ne = nu + nd
    if n < 1 or nu < 0 or nd < 0 or ne > n:
        raise ValueError(f"Invalid fixed sector (n_up={nu}, n_down={nd}) on n_sites={n}")

    ln_z0 = (
        math.lgamma(n + 1)
        - math.lgamma(nu + 1)
        - math.lgamma(nd + 1)
        - math.lgamma(n - ne + 1)
    )

    def _valid_states(k_idx: int) -> List[Tuple[int, int]]:
        m_rem = n - k_idx
        out: List[Tuple[int, int]] = []
        for qu in range(max(0, nu - m_rem), min(k_idx, nu) + 1):
            for qd in range(max(0, nd - m_rem), min(k_idx - qu, nd) + 1):
                if (nu - qu) + (nd - qd) <= m_rem:
                    out.append((qu, qd))
        return out

    states_by_k = [_valid_states(k) for k in range(n + 1)]
    maps_by_k = [{st: idx for idx, st in enumerate(sts)} for sts in states_by_k]
    tensors: List[np.ndarray] = []
    for k in range(n):
        sts_l = states_by_k[k]
        mp_r = maps_by_k[k + 1]
        ak = np.zeros((len(sts_l), 3, 3, len(mp_r)), dtype=np.complex128)
        m_rem = n - k
        for row, (qu, qd) in enumerate(sts_l):
            ru = nu - qu
            rd = nd - qd
            rh = m_rem - ru - rd
            if rh > 0:
                ak[row, 0, 0, mp_r[(qu, qd)]] = math.sqrt(float(rh) / float(m_rem))
            if ru > 0:
                ak[row, 1, 1, mp_r[(qu + 1, qd)]] = math.sqrt(float(ru) / float(m_rem))
            if rd > 0:
                ak[row, 2, 2, mp_r[(qu, qd + 1)]] = math.sqrt(float(rd) / float(m_rem))
        tensors.append(ak)
    return tensors, float(ln_z0)


def _gosper_bitmasks(n_bits: int, k_set: int) -> Tuple[np.ndarray, Dict[int, int]]:
    """Enumerates all `comb(n_bits, k_set)` ascending integer bitmasks and an `O(1)` dict index."""
    if k_set < 0 or k_set > n_bits:
        return np.zeros(0, dtype=np.int32), {}
    if k_set == 0:
        return np.array([0], dtype=np.int32), {0: 0}
    dim = math.comb(n_bits, k_set)
    out = np.empty(dim, dtype=np.int32)
    mp: Dict[int, int] = {}
    cur = (1 << k_set) - 1
    lim = 1 << n_bits
    pos = 0
    while cur < lim:
        out[pos] = cur
        mp[cur] = pos
        pos += 1
        c = cur & -cur
        r = cur + c
        cur = (((r ^ cur) >> 2) // c) | r
    return out, mp


def _build_spin_bit_move_map(
    spin_masks: np.ndarray,
    spin_map: Dict[int, int],
    n_e: int,
) -> Dict[Tuple[int, int], np.ndarray]:
    """
    For `0 <= r_src, r_dst < n_e`, precomputes the permutation `perm[spin_idx] = spin_idx_new`
    obtained by removing bit `r_src` from `s_mask` and inserting that same bit at `r_dst`.
    """
    d_spin = len(spin_masks)
    ident = np.arange(d_spin, dtype=np.int32)
    perms: Dict[Tuple[int, int], np.ndarray] = {}
    for r_src in range(n_e):
        low_src_mask = (1 << r_src) - 1
        for r_dst in range(n_e):
            if r_src == r_dst:
                perms[(r_src, r_dst)] = ident
                continue
            low_dst_mask = (1 << r_dst) - 1
            arr = np.empty(d_spin, dtype=np.int32)
            for idx in range(d_spin):
                sm = int(spin_masks[idx])
                bit_v = (sm >> r_src) & 1
                # Remove bit r_src -> (n_e - 1)-bit word
                rem = (sm & low_src_mask) | ((sm >> (r_src + 1)) << r_src)
                # Insert bit_v at r_dst -> n_e-bit word
                ins = (rem & low_dst_mask) | (bit_v << r_dst) | ((rem >> r_dst) << (r_dst + 1))
                arr[idx] = spin_map[ins]
            perms[(r_src, r_dst)] = arr
    return perms


# ============================================================================
# 2. `TJLatticeModel` — 1D, 2D, Multilayer (`L_x x L_y x L_z`) & Custom Graphs
# ============================================================================


class TJLatticeModel(SpecificationNotes):
    """
    No-double-occupancy (`d = 3`) `t-J` / multilayer `t-t_perp-J-J_perp` model with optional
    2nd-order Schrieffer-Wolff 3-site correlated hopping (`include_three_site=True`).

    Site indexing matches `MultilayerHubbardModel` (`vertical-rung-major`):
        `s(x, y, l) = (x * ly + y) * n_layers + l`,
    so for `n_layers == 1` (`2D` or `1D` when `ly == 1`), `s(x, y, 0) = x * ly + y`.
    """

    MAX_SECTOR_ED_DIM_PY = MAX_TJ_SECTOR_ED_DIM_PY
    MAX_SECTOR_ED_DIM_CPP = MAX_TJ_SECTOR_ED_DIM_CPP

    def __init__(
        self,
        lx: int = 4,
        ly: int = 1,
        n_layers: int = 1,
        *,
        bc_x: str = "open",
        bc_y: str = "open",
        t: float = 1.0,
        t_prime: float = 0.0,
        t_perp: float | None = None,
        J: float | None = None,
        J_prime: float = 0.0,
        J_perp: float | None = None,
        V_intra: float = 0.0,
        V_perp: float | None = None,
        alpha_nn: float = 1.0,
        include_three_site: bool = False,
        U_parent: float | None = None,
        three_site_scale: float = 1.0,
        delta_eps_inner: float = 0.0,
        layer_potentials: Sequence[float] | None = None,
        layer_fields: Sequence[float] | None = None,
        site_potentials: Sequence[float] | None = None,
        mu: float = 0.0,
        hz: float = 0.0,
        hx: float = 0.0,
        n_up: int | None = None,
        n_down: int | None = None,
        n_elec: int | None = None,
        n_holes: int | None = None,
        custom_hop_bonds: Sequence[Tuple[int, int, float]] | None = None,
        custom_exchange_bonds: Sequence[Tuple[int, int, float]] | None = None,
        custom_density_bonds: Sequence[Tuple[int, int, float]] | None = None,
        n_sites_override: int | None = None,
        site_positions: Sequence[Sequence[float]] | None = None,
        label: str | None = None,
    ) -> None:
        from .lab import SolverRefusalError

        self.custom_mode = custom_hop_bonds is not None or custom_exchange_bonds is not None
        self._complete_lattice: TJLatticeModel | None = None  # the lattice or list of bonds that this is what is left of (`_mark_as_left`)
        if self.custom_mode:
            if n_sites_override is not None:
                ns = int(n_sites_override)
            else:
                max_idx = 1
                for blist in (custom_hop_bonds or (), custom_exchange_bonds or (), custom_density_bonds or ()):
                    for u_i, v_i, _ in blist:
                        max_idx = max(max_idx, int(u_i), int(v_i))
                ns = max_idx + 1
            if ns < 2:
                raise ValueError(f"TJLatticeModel requires at least 2 sites, got {ns}")
            self.lx = ns
            self.ly = 1
            self.n_layers = 1
            self.n_sites = ns
            self.bc_x = "custom"
            self.bc_y = "open"
        else:
            if int(lx) < 1 or int(ly) < 1 or int(n_layers) < 1:
                raise ValueError(f"Invalid TJLatticeModel dimensions ({lx}, {ly}, {n_layers})")
            if int(lx) * int(ly) * int(n_layers) < 2:
                raise ValueError("TJLatticeModel requires at least 2 total sites")
            self.lx = int(lx)
            self.ly = int(ly)
            self.n_layers = int(n_layers)
            self.n_sites = self.lx * self.ly * self.n_layers
            bcx_norm = str(bc_x).strip().lower()
            bcy_norm = str(bc_y).strip().lower()
            if bcx_norm in ("periodic", "pbc", "torus", "ring"):
                self.bc_x = "periodic"
            elif bcx_norm in ("open", "obc"):
                self.bc_x = "open"
            else:
                raise ValueError(f"Unknown boundary condition bc_x={bc_x!r}; expected 'open' or 'periodic'.")
            if bcy_norm in ("periodic", "pbc", "torus", "cylinder", "ring"):
                self.bc_y = "periodic"
            elif bcy_norm in ("open", "obc"):
                self.bc_y = "open"
            else:
                raise ValueError(f"Unknown boundary condition bc_y={bc_y!r}; expected 'open' or 'periodic'.")

        self.t = float(t)
        self.t_prime = float(t_prime)
        self._explicit_t_perp = t_perp is not None
        self.t_perp = 0.0 if t_perp is None else float(t_perp)
        self._explicit_J = J is not None
        self.J = 0.4 if J is None else float(J)
        self.J_prime = float(J_prime)
        self._explicit_J_perp = J_perp is not None
        self.J_perp = 0.0 if J_perp is None else float(J_perp)
        self.V_intra = float(V_intra)
        self._explicit_V_perp = V_perp is not None
        self.V_perp = 0.0 if V_perp is None else float(V_perp)
        self.alpha_nn = float(alpha_nn)
        self.include_three_site = bool(include_three_site)
        self.three_site_scale = float(three_site_scale)
        self.U_parent_input = None if U_parent is None else float(U_parent)
        self.delta_eps_inner = float(delta_eps_inner)
        self.mu = float(mu)
        self.hz = float(hz)
        self.hx = float(hx)
        self.label = str(label or ("tj_custom" if self.custom_mode else f"tj_{self.lx}x{self.ly}x{self.n_layers}"))

        # Build deduplicated undirected hopping, Heisenberg exchange, and density-density bond tables first
        # so custom-graph 3-site U_eff can be derived directly from actual graph (t_ij, J_ij) bonds.
        self._custom_hop_in = list(custom_hop_bonds) if custom_hop_bonds is not None else None
        self._custom_exch_in = list(custom_exchange_bonds) if custom_exchange_bonds is not None else None
        self._custom_dens_in = list(custom_density_bonds) if custom_density_bonds is not None else None
        self.hop_bonds, self.exchange_bonds, self.density_bonds = self._compile_two_site_bonds()
        self._derived_custom_exchange = False
        if self.custom_mode and self.U_parent_input is not None and self.U_parent_input > 0.0:
            if self._custom_exch_in is None:
                self._derived_custom_exchange = True
            elif len(self.hop_bonds) > 0 and len(self.exchange_bonds) == len(self.hop_bonds):
                u_p = self.U_parent_input
                self._derived_custom_exchange = all(
                    u1 == u2
                    and v1 == v2
                    and abs(j_uv - 4.0 * (t_uv * t_uv) / u_p) <= 1.0e-12 * max(1.0, abs(j_uv))
                    for (u1, v1, t_uv), (u2, v2, j_uv) in zip(self.hop_bonds, self.exchange_bonds)
                )

        # Resolve U_eff for 3-site correlated hopping `-(lambda_3 * t_ij * t_jk / U_eff)`
        if self.include_three_site and abs(self.three_site_scale) > 1.0e-15:
            if self.U_parent_input is not None:
                if self.U_parent_input <= 0.0:
                    raise SolverRefusalError(
                        f"TJLatticeModel with include_three_site=True requires U_parent > 0 (got {self.U_parent_input}).",
                        {"reason": "invalid_u_parent", "U_parent": self.U_parent_input},
                    )
                self.U_eff: float | None = self.U_parent_input
            elif self.custom_mode:
                exch_map = {(u, v): j_uv for u, v, j_uv in self.exchange_bonds}
                u_cands: List[float] = []
                for u, v, t_uv in self.hop_bonds:
                    if abs(t_uv) <= 1.0e-14:
                        continue
                    j_uv = exch_map.get((u, v), 0.0)
                    if j_uv <= 1.0e-14:
                        raise SolverRefusalError(
                            "Custom-graph TJLatticeModel with include_three_site=True requires explicit U_parent > 0 "
                            f"or positive J_ij > 0 on every hopping bond (missing/non-positive J on bond ({u}, {v})).",
                            {"reason": "ambiguous_three_site_u_eff", "bond": (u, v)},
                        )
                    u_cands.append(4.0 * (t_uv * t_uv) / j_uv)
                if not u_cands:
                    raise SolverRefusalError(
                        "Custom-graph TJLatticeModel with include_three_site=True requires U_parent > 0 or non-empty hopping/exchange bonds.",
                        {"reason": "ambiguous_three_site_u_eff"},
                    )
                if max(u_cands) - min(u_cands) > 1.0e-5 * max(u_cands):
                    raise SolverRefusalError(
                        "Custom-graph TJLatticeModel has non-uniform 4*t_ij^2/J_ij across bonds; pass explicit U_parent > 0.",
                        {"reason": "nonuniform_three_site_u_eff", "u_min": min(u_cands), "u_max": max(u_cands)},
                    )
                self.U_eff = float(np.mean(u_cands))
            else:
                if self.J > 1.0e-14 and abs(self.t) > 1.0e-14:
                    self.U_eff = 4.0 * (self.t * self.t) / self.J
                elif self.J_perp > 1.0e-14 and abs(self.t_perp) > 1.0e-14:
                    self.U_eff = 4.0 * (self.t_perp * self.t_perp) / self.J_perp
                else:
                    raise SolverRefusalError(
                        "TJLatticeModel with include_three_site=True requires either explicit U_parent > 0 "
                        "or positive superexchange J = 4 t^2 / U > 0 so U_eff is uniquely defined.",
                        {"reason": "ambiguous_three_site_u_eff", "J": self.J, "t": self.t},
                    )
        else:
            self.U_eff = self.U_parent_input

        # Layer and site potentials
        self._explicit_layer_potentials = layer_potentials is not None
        if layer_potentials is not None:
            if len(layer_potentials) != self.n_layers:
                raise ValueError(f"layer_potentials length {len(layer_potentials)} != n_layers {self.n_layers}")
            self.layer_potentials = tuple(float(v) for v in layer_potentials)
        elif self.n_layers == 3 and abs(self.delta_eps_inner) > 1.0e-15:
            self.layer_potentials = (0.0, float(self.delta_eps_inner), 0.0)
        else:
            self.layer_potentials = tuple(0.0 for _ in range(self.n_layers))

        if layer_fields is not None:
            if len(layer_fields) != self.n_layers:
                raise ValueError(f"layer_fields length {len(layer_fields)} != n_layers {self.n_layers}")
            self.layer_fields = tuple(float(v) for v in layer_fields)
        else:
            self.layer_fields = tuple(0.0 for _ in range(self.n_layers))

        self._orig_site_indices = list(range(self.n_sites))
        eps_site = np.zeros(self.n_sites, dtype=np.float64)
        hz_site = np.full(self.n_sites, self.hz, dtype=np.float64)
        for s in range(self.n_sites):
            _, _, ell = self.site_coords(s)
            eps_site[s] += self.layer_potentials[ell] - self.mu
            hz_site[s] += self.layer_fields[ell]
        self._raw_site_potentials: Tuple[float, ...] | None = None
        if site_potentials is not None:
            if len(site_potentials) != self.n_sites:
                raise ValueError(f"site_potentials length {len(site_potentials)} != n_sites {self.n_sites}")
            self._raw_site_potentials = tuple(float(x) for x in site_potentials)
            eps_site += np.asarray(site_potentials, dtype=np.float64)
        self.site_potentials = eps_site
        self.site_hz = hz_site

        # Canonical `(n_up, n_down)` resolution under `n_up + n_down <= n_sites`!
        ne_spec: int | None = None
        if n_holes is not None:
            nh = int(n_holes)
            if not (0 <= nh <= self.n_sites):
                raise ValueError(f"n_holes={nh} out of range [0, {self.n_sites}]")
            ne_spec = self.n_sites - nh
        if n_elec is not None:
            ne_arg = int(n_elec)
            if ne_arg < 0 or ne_arg > self.n_sites:
                raise SolverRefusalError(
                    f"No-double-occupancy t-J model forbids n_elec={ne_arg} outside [0, {self.n_sites}] (n_i <= 1).",
                    {"reason": "no_double_occupancy_violation", "n_elec": ne_arg, "n_sites": self.n_sites},
                )
            if ne_spec is not None and ne_arg != ne_spec:
                raise ValueError(f"Conflicting n_elec={ne_arg} and n_holes={n_holes} on n_sites={self.n_sites}.")
            ne_spec = ne_arg

        if n_up is not None and n_down is not None:
            nu, nd = int(n_up), int(n_down)
            if ne_spec is not None and (nu + nd) != ne_spec:
                raise ValueError(f"Conflicting n_up + n_down = {nu + nd} != target n_elec = {ne_spec}.")
        elif n_up is not None:
            nu = int(n_up)
            nd = (ne_spec - nu) if ne_spec is not None else min(nu, self.n_sites - nu)
        elif n_down is not None:
            nd = int(n_down)
            nu = (ne_spec - nd) if ne_spec is not None else min(nd, self.n_sites - nd)
        elif ne_spec is not None:
            nu = (ne_spec + (ne_spec & 1)) // 2
            nd = ne_spec - nu
        else:
            # Default: slight hole doping (~2 holes for N >= 6, 1 hole for N in {3..5}, half-filled for N = 2)
            default_nh = 2 if self.n_sites >= 6 else (1 if self.n_sites >= 3 else 0)
            ne = self.n_sites - default_nh
            nu = (ne + (ne & 1)) // 2
            nd = ne - nu

        if nu < 0 or nd < 0 or (nu + nd) > self.n_sites:
            raise SolverRefusalError(
                f"Invalid no-double-occupancy sector (n_up={nu}, n_down={nd}) on n_sites={self.n_sites}: "
                f"requires n_up >= 0, n_down >= 0, and n_up + n_down <= {self.n_sites}.",
                {"reason": "no_double_occupancy_violation", "n_up": nu, "n_down": nd, "n_sites": self.n_sites},
            )
        self.n_up = nu
        self.n_down = nd
        self.n_elec = nu + nd
        self.n_holes = self.n_sites - self.n_elec

        # Site positions
        self._has_explicit_positions = site_positions is not None
        if site_positions is not None:
            pos_arr = positions_of_sites(site_positions, self.n_sites)
            self.positions = np.pad(pos_arr, ((0, 0), (0, max(0, 3 - pos_arr.shape[1]))))  # x, y, z also for a planar cluster
        else:
            coords = np.zeros((self.n_sites, 3), dtype=np.float64)
            for s in range(self.n_sites):
                x, y, ell = self.site_coords(s)
                coords[s] = (float(x), float(y), float(ell))
            self.positions = coords

        self.three_site_triples = self._compile_three_site_triples()

    @classmethod
    def from_custom_graph(
        cls,
        n_sites: int,
        hop_bonds: Sequence[Tuple[int, int, float]],
        exchange_bonds: Sequence[Tuple[int, int, float]] | None = None,
        *,
        density_bonds: Sequence[Tuple[int, int, float]] | None = None,
        U_parent: float | None = None,
        include_three_site: bool = False,
        three_site_scale: float = 1.0,
        alpha_nn: float = 1.0,
        site_potentials: Sequence[float] | None = None,
        mu: float = 0.0,
        hz: float = 0.0,
        hx: float = 0.0,
        n_up: int | None = None,
        n_down: int | None = None,
        n_elec: int | None = None,
        n_holes: int | None = None,
        site_positions: Sequence[Sequence[float]] | None = None,
        label: str = "tj_custom_graph",
    ) -> "TJLatticeModel":
        """
        Builds a `TJLatticeModel` on an arbitrary graph (e.g., triangular, kagome, or clusters).
        If `exchange_bonds` is omitted and `U_parent > 0` is given, sets `J_ij = 4 t_ij^2 / U_parent`.
        """
        hops = [(int(u), int(v), float(t_uv)) for u, v, t_uv in hop_bonds]
        exchs = (
            None
            if exchange_bonds is None
            else [(int(u), int(v), float(j_uv)) for u, v, j_uv in exchange_bonds]
        )
        return cls(
            n_sites_override=int(n_sites),
            custom_hop_bonds=hops,
            custom_exchange_bonds=exchs,
            custom_density_bonds=density_bonds,
            U_parent=U_parent,
            include_three_site=include_three_site,
            three_site_scale=three_site_scale,
            alpha_nn=alpha_nn,
            site_potentials=site_potentials,
            mu=mu,
            hz=hz,
            hx=hx,
            n_up=n_up,
            n_down=n_down,
            n_elec=n_elec,
            n_holes=n_holes,
            site_positions=site_positions,
            label=label,
        )

    @property
    def P(self) -> int:
        return self.n_sites

    # The Dm of the specification that this object was made from: the object itself has no such term.
    dm_left_out: Tuple[float, float, float] | None = None

    # The object has its transverse field along x. S = spin_frame S' gives the spins on the axes of the specification from those
    # of the object (a rotation about z); None stands for the same axes.
    spin_frame: np.ndarray | None = None

    # The inputs of the specification for the field and the g tensors, and the field (hx, hz) on the spins that they give.
    spec_field: Tuple[Dict[str, Any], Tuple[float, float]] | None = None

    def _given_field(self) -> Dict[str, Any]:
        """The inputs of the specification for the field, as long as this object has the field that they give; otherwise empty."""
        inputs, on_spins = self.spec_field or ({"B_cubic": ()}, None)
        return inputs if on_spins == (self.hx, self.hz) and any(inputs["B_cubic"]) else {}

    def _refuse_dm(self, function: str) -> None:
        if self.dm_left_out is not None:
            raise ValueError(
                f"Dzyaloshinskii-Moriya interaction Dm = {self.dm_left_out} is not supported by {function}; "
                "use run_experiment(spec, solver='ed') for exact t-J + Dm ground-state ED."
            )

    @property
    def local_dim(self) -> int:
        return 3

    @property
    def filling(self) -> float:
        return float(self.n_elec) / float(self.n_sites)

    @property
    def hole_doping(self) -> float:
        return 1.0 - self.filling

    @property
    def occ_dimension(self) -> int:
        return math.comb(self.n_sites, self.n_elec)

    @property
    def spin_dimension(self) -> int:
        return math.comb(self.n_elec, self.n_up)

    @property
    def sector_dimension(self) -> int:
        return self.occ_dimension * self.spin_dimension

    @property
    def u1_conserved(self) -> bool:
        return abs(self.hx) <= 1.0e-15

    def site_index(self, x: int, y: int, layer: int = 0) -> int:
        return ((int(x) * self.ly) + int(y)) * self.n_layers + int(layer)

    def site_coords(self, s: int) -> Tuple[int, int, int]:
        ell = int(s) % self.n_layers
        rem = int(s) // self.n_layers
        y = rem % self.ly
        x = rem // self.ly
        return x, y, ell

    def _mark_as_left(self, lattice: "TJLatticeModel", sites: Sequence[int]) -> None:
        """This list of bonds is what is left of `lattice` without its other sites: `sites[k]` is the old number of site `k`."""
        self._complete_lattice, self._orig_site_indices = lattice, [int(site) for site in sites]

    @property
    def lattice(self) -> "TJLatticeModel":
        """The complete lattice if sites were removed from it, otherwise the model itself, also if it is what is left of a list of bonds."""
        of = self._complete_lattice
        return self if of is None or of.custom_mode else of

    def _stated_couplings(self) -> Dict[str, float | None]:
        """The couplings of the (complete) lattice, those of the rungs of a ladder as they act. `None` for a list of bonds, which has them on each bond."""
        of = self.lattice
        out: Dict[str, float | None] = {
            name: None if of.custom_mode else getattr(of, name) for name in ("t", "t_prime", "t_perp", "J", "J_prime", "J_perp", "V_intra", "V_perp")
        }
        if of.n_layers == 1 and of.ly == 2:
            for rung, leg in (("t_perp", "t"), ("J_perp", "J"), ("V_perp", "V_intra")):
                out[rung] = getattr(of, rung if getattr(of, f"_explicit_{rung}") else leg)
        return out

    def _bonds_left(self, bonds: Sequence[Tuple[Any, ...]]) -> List[Tuple[Any, ...]]:
        """Those `bonds` of the complete lattice that connect two of the sites that are left, with their numbers here."""
        number = {site: k for k, site in enumerate(self._orig_site_indices)}
        return [(number[a], number[b], *rest) for a, b, *rest in bonds if a in number and b in number]

    def sites_of_layers(self) -> List[List[int]]:
        """The sites of each layer, without removed ones."""
        n_layers = self.lattice.n_layers
        sites = range(self.n_sites) if self.lattice is self else self._orig_site_indices
        return [[k for k, site in enumerate(sites) if site % n_layers == layer] for layer in range(n_layers)]

    def _signs_of_sublattices(self) -> np.ndarray | None:
        """
        +1 and -1 for the sites of the two sublattices of the order at (pi, pi[, pi]). In a list of bonds with positions, the places tell them if the sites are
        in rows along x, y and z, counted one by one, and the nearest sites get opposite signs. If they are not, or some rows are further apart than others, as
        those of pairs of sites, the exchange comes first if it joins all sites and has no odd ring, as that of a honeycomb lattice. `None` if neither does.
        """
        if self._complete_lattice is not None:
            signs = self._complete_lattice._signs_of_sublattices()
            return None if signs is None else signs[self._orig_site_indices]
        if not self.custom_mode:
            return np.array([(-1.0) ** sum(self.site_coords(s)) for s in range(self.n_sites)])
        if not self._has_explicit_positions:
            return None
        nearest, rows, even = shortest_distance(self.positions), np.zeros(self.positions.shape, dtype=int), True
        for axis, along in enumerate(self.positions.T):  # layers and rungs can be at any distance
            order, apart = np.argsort(along), np.diff(np.sort(along))
            rows[order[1:], axis] = np.cumsum(apart > 0.05 * nearest)
            apart = apart[apart > 0.05 * nearest]
            even = even and bool(np.max(apart, initial=0.0) < 1.5 * np.min(apart, initial=math.inf))
        by_places = (-1.0) ** np.sum(rows, axis=1)
        neighbours = np.abs(np.linalg.norm(self.positions[:, None] - self.positions, axis=2) / nearest - 1.0) < 0.05
        in_rows = math.isfinite(nearest) and np.prod(np.max(rows, axis=0) + 1) <= 2 * self.n_sites and bool(np.all(np.outer(by_places, by_places)[neighbours] < 0.0))
        if in_rows and even:
            return by_places
        bonds = [(u, v) for u, v, value in self.exchange_bonds if value] or [(u, v) for u, v, value in self.hop_bonds if value]
        signs, known = np.zeros(self.n_sites), 0
        signs[0] = 1.0
        while np.count_nonzero(signs) > known:  # along the bonds, from one site to the next
            known = np.count_nonzero(signs)
            for u, v in bonds:
                signs[u], signs[v] = signs[u] or -signs[v], signs[v] or -signs[u]
        joined = known == self.n_sites and all(signs[u] != signs[v] for u, v in bonds)
        return signs if joined else by_places if in_rows else None

    def _density_of_layers(self, density: np.ndarray) -> Tuple[List[float | None], Dict[str, float | None]]:
        """Electrons per site of each layer (`None` without sites) and, for three layers, how they differ between the outer and the inner ones."""

        def mean(sites: Sequence[int]) -> float | None:
            return float(np.mean(density[list(sites)])) if len(sites) else None

        layers = self.sites_of_layers()
        per_layer = [mean(sites) for sites in layers]
        if len(layers) != 3:
            return per_layer, {}
        outer, inner = mean(layers[0] + layers[2]), per_layer[1]
        return per_layer, {
            "density_outer_plane": outer,
            "density_inner_plane": inner,
            "self_doping_op_minus_ip": None if outer is None or inner is None else outer - inner,
            "mirror_asymmetry_abs": None if None in (per_layer[0], per_layer[2]) else abs(per_layer[0] - per_layer[2]),
        }

    def intralayer_nn_bonds(self) -> List[Tuple[int, int, int, str]]:
        """Returns `(s_a, s_b, layer, direction in {'x', 'y'})` for structured lattices, also if sites were removed from them."""
        if self.lattice is not self:
            return self._bonds_left(self.lattice.intralayer_nn_bonds())
        if self.custom_mode:
            return [(u, v, 0, "bond") for u, v, _ in self.hop_bonds]
        bonds: List[Tuple[int, int, int, str]] = []
        seen: set[Tuple[int, int]] = set()
        for ell in range(self.n_layers):
            for x in range(self.lx):
                nx_list: List[int] = []
                if x + 1 < self.lx:
                    nx_list.append(x + 1)
                elif self.bc_x == "periodic" and self.lx > 2:
                    nx_list.append(0)
                elif self.bc_x == "periodic" and self.lx == 2 and x == 0:
                    nx_list.append(1)
                for nx in nx_list:
                    for y in range(self.ly):
                        a, b = self.site_index(x, y, ell), self.site_index(nx, y, ell)
                        key = (min(a, b), max(a, b))
                        if a != b and key not in seen:
                            seen.add(key)
                            bonds.append((key[0], key[1], ell, "x"))
            if self.ly >= 2:
                for y in range(self.ly):
                    ny_list: List[int] = []
                    if y + 1 < self.ly:
                        ny_list.append(y + 1)
                    elif self.bc_y == "periodic" and self.ly > 2:
                        ny_list.append(0)
                    elif self.bc_y == "periodic" and self.ly == 2 and y == 0:
                        ny_list.append(1)
                    for ny in ny_list:
                        for x in range(self.lx):
                            a, b = self.site_index(x, y, ell), self.site_index(x, ny, ell)
                            key = (min(a, b), max(a, b))
                            if a != b and key not in seen:
                                seen.add(key)
                                bonds.append((key[0], key[1], ell, "y"))
        return bonds

    def intralayer_nnn_bonds(self) -> List[Tuple[int, int, int]]:
        """
        Next-nearest-neighbor bonds:
          - For 1D chains (`ly == 1`): range-2 along `x` (`x -> x + 2`).
          - For 2D planes (`ly >= 2`): plaquette diagonals `(x +- 1, y + 1)`.
        """
        if self.lattice is not self:
            return self._bonds_left(self.lattice.intralayer_nnn_bonds())
        if self.custom_mode:
            return []
        bonds: List[Tuple[int, int, int]] = []
        seen: set[Tuple[int, int]] = set()
        if self.ly == 1:
            for ell in range(self.n_layers):
                for x in range(self.lx):
                    nx = x + 2
                    if nx >= self.lx:
                        if self.bc_x == "periodic" and self.lx >= 3:
                            nx %= self.lx
                        else:
                            continue
                    a, b = self.site_index(x, 0, ell), self.site_index(nx, 0, ell)
                    key = (min(a, b), max(a, b))
                    if a != b and key not in seen:
                        seen.add(key)
                        bonds.append((key[0], key[1], ell))
            return bonds

        if self.lx < 2:
            return []
        for ell in range(self.n_layers):
            for x in range(self.lx):
                for y in range(self.ly):
                    ny = y + 1
                    if ny >= self.ly:
                        if self.bc_y == "periodic" and self.ly > 2:
                            ny = 0
                        else:
                            continue
                    for dx in (+1, -1):
                        nx = x + dx
                        if nx < 0 or nx >= self.lx:
                            if self.bc_x == "periodic" and self.lx > 2:
                                nx %= self.lx
                            else:
                                continue
                        a, b = self.site_index(x, y, ell), self.site_index(nx, ny, ell)
                        key = (min(a, b), max(a, b))
                        if a != b and key not in seen:
                            seen.add(key)
                            bonds.append((key[0], key[1], ell))
        return bonds

    def interlayer_vertical_rungs(self) -> List[Tuple[int, int, int, int, int]]:
        """Returns `(s_low, s_high, x, y, low_layer)` for adjacent layers `(l, l + 1)`."""
        if self.lattice is not self:
            return self._bonds_left(self.lattice.interlayer_vertical_rungs())
        if self.custom_mode or self.n_layers < 2:
            return []
        rungs: List[Tuple[int, int, int, int, int]] = []
        for x in range(self.lx):
            for y in range(self.ly):
                for ell in range(self.n_layers - 1):
                    rungs.append((self.site_index(x, y, ell), self.site_index(x, y, ell + 1), x, y, ell))
        return rungs

    def _compile_two_site_bonds(
        self,
    ) -> Tuple[List[Tuple[int, int, float]], List[Tuple[int, int, float]], List[Tuple[int, int, float]]]:
        hop_acc: Dict[Tuple[int, int], float] = {}
        exch_acc: Dict[Tuple[int, int], float] = {}
        dens_acc: Dict[Tuple[int, int], float] = {}

        def _add(acc: Dict[Tuple[int, int], float], u: int, v: int, val: float) -> None:
            if u == v or abs(val) <= 1.0e-15:
                return
            key = (u, v) if u < v else (v, u)
            acc[key] = acc.get(key, 0.0) + float(val)

        if self.custom_mode:
            for u, v, val in self._custom_hop_in or ():
                _add(hop_acc, int(u), int(v), float(val))
            if self._custom_exch_in is None:
                if self.U_parent_input is not None and self.U_parent_input > 0.0:
                    u_val = float(self.U_parent_input)
                    for (u, v), t_uv in hop_acc.items():
                        _add(exch_acc, u, v, 4.0 * (t_uv * t_uv) / u_val)
            else:
                for u, v, val in self._custom_exch_in:
                    _add(exch_acc, int(u), int(v), float(val))
            for u, v, val in self._custom_dens_in or ():
                _add(dens_acc, int(u), int(v), float(val))
        else:
            # Note: for single-layer 2-leg ladder (`n_layers == 1, ly == 2`) when explicit `t_perp` / `J_perp` / `V_perp`
            # is supplied, use the explicitly supplied rung parameter (even when 0.0!); otherwise default to `t` / `J` / `V_intra`.
            use_ladder_y_perp = (
                self.n_layers == 1
                and self.ly == 2
                and (self._explicit_t_perp or self._explicit_J_perp or self._explicit_V_perp)
            )
            for a, b, _, direction in self.intralayer_nn_bonds():
                if use_ladder_y_perp and direction == "y":
                    t_b = self.t_perp if self._explicit_t_perp else self.t
                    j_b = self.J_perp if self._explicit_J_perp else self.J
                    v_b = self.V_perp if self._explicit_V_perp else self.V_intra
                else:
                    t_b, j_b, v_b = self.t, self.J, self.V_intra
                _add(hop_acc, a, b, t_b)
                _add(exch_acc, a, b, j_b)
                _add(dens_acc, a, b, v_b)

            for a, b, _ in self.intralayer_nnn_bonds():
                _add(hop_acc, a, b, self.t_prime)
                _add(exch_acc, a, b, self.J_prime)

            for a, b, _, _, _ in self.interlayer_vertical_rungs():
                _add(hop_acc, a, b, self.t_perp)
                _add(exch_acc, a, b, self.J_perp)
                _add(dens_acc, a, b, self.V_perp)

        hops = [(k[0], k[1], val) for k, val in sorted(hop_acc.items()) if abs(val) > 1.0e-15]
        exchs = [(k[0], k[1], val) for k, val in sorted(exch_acc.items()) if abs(val) > 1.0e-15]
        dens = [(k[0], k[1], val) for k, val in sorted(dens_acc.items()) if abs(val) > 1.0e-15]
        return hops, exchs, dens

    def _compile_three_site_triples(self) -> List[Tuple[int, int, int, float]]:
        """
        Compiles undirected 3-site correlated-hopping wedges `(i, j, k, g_ijk)` with `i < k`,
        middle site `j not in {i, k}`, and `g_ijk = three_site_scale * (t_ij * t_jk / U_eff)`,
        representing the Hermitian pair of ordered processes `(k -> j -> i) + (i -> j -> k)`.
        """
        if not self.include_three_site or self.U_eff is None or abs(self.three_site_scale) <= 1.0e-15:
            return []
        inv_u = self.three_site_scale / float(self.U_eff)
        nbrs: List[List[Tuple[int, float]]] = [[] for _ in range(self.n_sites)]
        for u, v, t_uv in self.hop_bonds:
            nbrs[u].append((v, t_uv))
            nbrs[v].append((u, t_uv))
        triples: List[Tuple[int, int, int, float]] = []
        for j in range(self.n_sites):
            nb_j = nbrs[j]
            m = len(nb_j)
            for p in range(m):
                i_s, t_ij = nb_j[p]
                for q in range(p + 1, m):
                    k_s, t_jk = nb_j[q]
                    if i_s == k_s:
                        continue
                    g_val = (t_ij * t_jk) * inv_u
                    if abs(g_val) <= 1.0e-15:
                        continue
                    lo, hi = (i_s, k_s) if i_s < k_s else (k_s, i_s)
                    triples.append((lo, j, hi, float(g_val)))
        triples.sort(key=lambda x: (x[0], x[1], x[2]))
        return triples

    def to_spec(self) -> Any:
        """
        This model as a `SpinModelSpec`. A model that comes from a specification gets back the field, `mu_b` and the g tensor that are
        given there. Otherwise the field is the effective one: `hx` and `hz` contain the g tensor and `mu_b`. What is left of a lattice
        without some of its sites becomes that lattice with `vacancy_sites`, unless the order of the sites was changed.
        """
        self._refuse_dm("TJLatticeModel.to_spec")
        from .lab import SpinModelSpec

        of, sites = self, list(range(self.n_sites))  # the lattice, and which of its sites are here
        if self.lattice is not self and self._orig_site_indices == sorted(self._orig_site_indices):
            of, sites = self.lattice, self._orig_site_indices
        meta: Dict[str, Any] = dict(self.spec_metadata)
        if of._raw_site_potentials is not None:
            meta["onsite_potentials"] = list(of._raw_site_potentials)
        layer_f = np.array([of.layer_fields[of.site_coords(k)[2]] for k in sites], dtype=np.float64)
        hz_out = self.hz
        if np.array_equal(self.site_hz, self.hz + layer_f):
            if np.any(layer_f):
                meta["layer_fields"] = [float(x) for x in of.layer_fields]
        elif float(np.ptp(self.site_hz)) <= 1.0e-13 * float(np.max(np.abs(self.site_hz))):
            hz_out = float(self.site_hz[0])
        else:  # e.g. layer fields after a change of the order of the sites: a specification has no field for each site of such a cluster
            raise ValueError(
                f"The fields along z differ from site to site ({[round(float(x), 6) for x in self.site_hz]}); a t-J specification "
                "can only hold a uniform field and fields of whole layers."
            )
        frame = np.eye(3, dtype=np.float64) if self.spin_frame is None else np.asarray(self.spin_frame, dtype=np.float64)
        field_out = dict(self._given_field()) if hz_out == self.hz else {}
        if field_out:
            meta = {**{key: value for key, value in meta.items() if key != "moment_g_tensor"}, **field_out.pop("metadata")}
        elif abs(self.hx) > 0.0 or abs(hz_out) > 0.0:
            field_out = {"B_cubic": tuple(float(x) for x in frame @ np.array([self.hx, 0.0, hz_out], dtype=np.float64))}
        numbers = {"n_up": self.n_up, "n_down": self.n_down, "n_elec": self.n_elec}
        if self.hx != 0.0 and self.n_up - self.n_down in (0, 1):  # the usual numbers; in a field along x only their sum counts
            numbers = {"n_elec": self.n_elec}
        if of.custom_mode:
            custom_bonds_out: List[Any] = []
            if not self._derived_custom_exchange:
                meta["custom_tj_mode"] = True
                custom_bonds_out.extend((int(u), int(v), float(j)) for u, v, j in self.exchange_bonds)
            custom_bonds_out.extend(
                {"kind": "density", "u": int(u), "v": int(v), "V": float(d)} for u, v, d in self.density_bonds
            )
            spec_kw_c: Dict[str, Any] = {
                "family": "tj_lattice",
                "n_sites": self.n_sites,
                "mu": self.mu,
                "alpha_nn": self.alpha_nn,
                "include_three_site": self.include_three_site,
                "three_site_scale": self.three_site_scale,
                **numbers,
                "custom_hoppings": [(int(u), int(v), float(tv)) for u, v, tv in self.hop_bonds],
                "custom_bonds": custom_bonds_out,
                "cluster_preset": self.label,
            }
            if self.U_parent_input is not None and (self.include_three_site or self._derived_custom_exchange):
                spec_kw_c["U_parent"] = self.U_parent_input
            if self._has_explicit_positions or not np.array_equal(self.positions[:, 0], np.arange(self.n_sites)):  # e.g. after a removed site
                spec_kw_c["site_positions"] = self.positions.tolist()
            return SpinModelSpec(**spec_kw_c, **field_out, metadata=meta)

        spec_kw: Dict[str, Any] = {
            "family": "tj_lattice",
            "l1": of.lx,
            "l2": of.ly,
            "n_layers": of.n_layers,
            "bc_x": of.bc_x,
            "bc_y": of.bc_y,
            "t": of.t,
            "t_prime": of.t_prime,
            "J_prime": of.J_prime,
            "V_intra": of.V_intra,
            "alpha_nn": of.alpha_nn,
            "include_three_site": of.include_three_site,
            "three_site_scale": of.three_site_scale,
            "delta_eps_inner": of.delta_eps_inner,
            "mu": self.mu,
            **numbers,
        }
        if len(sites) < of.n_sites:
            spec_kw["vacancy_sites"] = sorted(set(range(of.n_sites)) - set(sites))
        if of._explicit_J:
            spec_kw["J"] = of.J
        if of.n_layers >= 2 or of._explicit_t_perp:
            spec_kw["t_perp"] = of.t_perp
        if of.n_layers >= 2 or of._explicit_J_perp:
            spec_kw["J_perp"] = of.J_perp
        if of.n_layers >= 2 or of._explicit_V_perp:
            spec_kw["V_perp"] = of.V_perp
        if of.U_parent_input is not None and of.include_three_site:
            spec_kw["U_parent"] = of.U_parent_input
        if of._explicit_layer_potentials:
            spec_kw["layer_potentials"] = list(of.layer_potentials)
        if of._has_explicit_positions:
            spec_kw["site_positions"] = of.positions.tolist()
        return SpinModelSpec(**spec_kw, **field_out, metadata=meta)

    # ------------------------------------------------------------------
    # Graded Jordan-Wigner `d = 3` Finite-State-Automaton MPO Builder
    # ------------------------------------------------------------------
    def build_mpo(
        self,
        *,
        penalty_weight: float = 0.0,
        target_n_elec: int | None = None,
        target_two_sz: int | None = None,
        real_dtype: bool = False,
    ) -> LocalOperatorMPO:
        """
        Builds the exact zero-approximation `d = 3` Finite-State-Automaton MPO for `H_{t-J}`
        (including arbitrary-range 2-site hopping, Heisenberg exchange, density interactions,
        and 3-site correlated hopping `H_{3-site}`), optionally adding 2 virtual channels for
        `penalty_weight * [ (N_tot - N_target)^2 + (2*S_tot^z - 2*Sz_target)^2 ]`.
        """
        sp = local_tj_space()
        n = self.n_sites
        dtype = np.float64 if real_dtype else np.complex128

        def _op(name: str) -> np.ndarray:
            return np.real(sp.op(name)).astype(dtype) if real_dtype else sp.op(name).astype(dtype)

        id3 = _op("I")
        f3 = _op("F")
        n3 = _op("n")
        nu3 = _op("n_up")
        nd3 = _op("n_dn")
        sx3 = _op("Sx")
        sz3 = _op("Sz")
        sp3 = _op("Sp")
        sm3 = _op("Sm")
        cu = _op("c_up")
        cdu = _op("cdag_up")
        cd = _op("c_dn")
        cdd = _op("cdag_dn")
        two_sz3 = np.round(2.0 * np.real(sp.op("Sz"))).astype(dtype)

        h1: List[np.ndarray] = [np.zeros((3, 3), dtype=dtype) for _ in range(n)]
        for k in range(n):
            if abs(self.site_potentials[k]) > 1.0e-15:
                h1[k] = h1[k] + float(self.site_potentials[k]) * n3
            if abs(self.site_hz[k]) > 1.0e-15:
                h1[k] = h1[k] - float(self.site_hz[k]) * sz3
            if abs(self.hx) > 1.0e-15:
                h1[k] = h1[k] - float(self.hx) * sx3

        # Unified flight table:
        #   - 2-point flight: (p0, -1, p2, Op0, Mid02, Zero3, Zero3, Op2)
        #   - 3-point flight: (p0, p1, p2, Op0, Mid01, Op1,   Mid12, Op2)  with p0 < p1 < p2
        z3 = np.zeros((3, 3), dtype=dtype)
        flights: List[Tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        # 1. 2-site Gutzwiller fermionic hopping: -t_ab (cdag_{a,s} (prod F) c_{b,s} + c_{a,s} (prod F) cdag_{b,s})
        for a, b, t_ab in self.hop_bonds:
            # (a < b guaranteed by _compile_two_site_bonds)
            amp = -float(t_ab)
            flights.append((a, -1, b, amp * cdu, f3, z3, z3, cu))
            flights.append((a, -1, b, amp * cu, f3, z3, z3, cdu))
            flights.append((a, -1, b, amp * cdd, f3, z3, z3, cd))
            flights.append((a, -1, b, amp * cd, f3, z3, z3, cdd))

        # 2. 2-site bosonic spin exchange + density-density interactions (propagate I_r on intermediate sites)
        nn_map: Dict[Tuple[int, int], float] = {}
        for a, b, j_ab in self.exchange_bonds:
            jv = float(j_ab)
            # J * (Sz_a Sz_b + 0.5 * (Sp_a Sm_b + Sm_a Sp_b))
            flights.append((a, -1, b, jv * sz3, id3, z3, z3, sz3))
            flights.append((a, -1, b, (0.5 * jv) * sp3, id3, z3, z3, sm3))
            flights.append((a, -1, b, (0.5 * jv) * sm3, id3, z3, z3, sp3))
            if abs(self.alpha_nn) > 1.0e-15:
                nn_map[(a, b)] = nn_map.get((a, b), 0.0) - 0.25 * self.alpha_nn * jv
        for a, b, v_ab in self.density_bonds:
            nn_map[(a, b)] = nn_map.get((a, b), 0.0) + float(v_ab)
        for (a, b), v_tot in sorted(nn_map.items()):
            if abs(v_tot) > 1.0e-15:
                flights.append((a, -1, b, float(v_tot) * n3, id3, z3, z3, n3))

        # 3. 3-site correlated hopping wedges (i < k, middle site j):
        #    -g_ijk sum_s [ (cdag_{i,s} n_{j,-s} c_{k,s} + cdag_{k,s} n_{j,-s} c_{i,s})
        #                 - (cdag_{i,-s} S_j^{s,-s} c_{k,s} + cdag_{k,s} S_j^{-s,s} c_{i,-s}) ]
        for a, j, c, g_val in self.three_site_triples:
            # Four Hermitian terms for (a < c) and bosonic B_j at middle site j:
            # Each term has form `coeff * Ferm_a * Bos_j * Ferm_c` with JW string `F` strictly between `(a, c)`.
            term_specs = [
                # s = up: -g (cdag_{a,up} n_{j,dn} c_{c,up} + c_{a,up} n_{j,dn} cdag_{c,up})
                (-g_val, cdu, nd3, cu),
                (-g_val, cu, nd3, cdu),
                # s = dn: -g (cdag_{a,dn} n_{j,up} c_{c,dn} + c_{a,dn} n_{j,up} cdag_{c,dn})
                (-g_val, cdd, nu3, cd),
                (-g_val, cd, nu3, cdd),
                # s = up spin-flip: +g (cdag_{a,dn} Sp_j c_{c,up} + c_{a,up} Sm_j cdag_{c,dn})
                # Wait: (cdag_{a,dn} Sp_j c_{c,up})^dag = cdag_{c,up} Sm_j c_{a,dn} -> on site a < c: c_{a,dn} ... cdag_{c,up}!
                (+g_val, cdd, sp3, cu),
                (+g_val, cd, sm3, cdu),
                # s = dn spin-flip: +g (cdag_{a,up} Sm_j c_{c,dn} + c_{a,up} Sp_j cdag_{c,dn})
                (+g_val, cdu, sm3, cd),
                (+g_val, cu, sp3, cdd),
            ]
            for coeff, fa, bj, fc in term_specs:
                if j < a:
                    # p0 = j < p1 = a < p2 = c: I on (j, a), F on (a, c)
                    flights.append((j, a, c, coeff * bj, id3, fa, f3, fc))
                elif a < j < c:
                    # p0 = a < p1 = j < p2 = c: F on (a, j) and (j, c), and F_j @ bj on site j!
                    flights.append((a, j, c, coeff * fa, f3, f3 @ bj, f3, fc))
                else:
                    # p0 = a < p1 = c < p2 = j: F on (a, c), I on (c, j)
                    flights.append((a, c, j, coeff * fa, f3, fc, id3, bj))

        lam = float(penalty_weight)
        lam_n = lam
        lam_sz = lam if self.u1_conserved else 0.0
        use_pen_n = lam_n > 1.0e-15
        use_pen_sz = lam_sz > 1.0e-15
        ne_targ = float(self.n_elec if target_n_elec is None else int(target_n_elec))
        sz2_targ = float((self.n_up - self.n_down) if target_two_sz is None else int(target_two_sz))
        if use_pen_n:
            h1[0] = h1[0] + (lam_n * (ne_targ * ne_targ)) * id3
            for k in range(n):
                h1[k] = h1[k] + lam_n * (n3 @ n3 - (2.0 * ne_targ) * n3)
        if use_pen_sz:
            h1[0] = h1[0] + (lam_sz * (sz2_targ * sz2_targ)) * id3
            for k in range(n):
                h1[k] = h1[k] + lam_sz * (two_sz3 @ two_sz3 - (2.0 * sz2_targ) * two_sz3)

        active_at_cut: List[List[int]] = [[] for _ in range(n + 1)]
        for fid, (p0, _, p2, *_rest) in enumerate(flights):
            for b in range(p0 + 1, p2 + 1):
                active_at_cut[b].append(fid)

        def _bond_layout(b: int) -> Tuple[int, Dict[int, int], int | None, int | None, int | None]:
            if b == 0:
                return 1, {}, None, None, 0
            if b == n:
                return 1, {}, None, None, None
            f_map: Dict[int, int] = {}
            nxt = 1
            for fid in active_at_cut[b]:
                f_map[fid] = nxt
                nxt += 1
            ch_n: int | None = None
            ch_sz: int | None = None
            if use_pen_n:
                ch_n = nxt
                nxt += 1
            if use_pen_sz:
                ch_sz = nxt
                nxt += 1
            start_ch = nxt
            return nxt + 1, f_map, ch_n, ch_sz, start_ch

        tensors: List[np.ndarray] = []
        for k in range(n):
            dim_l, fmap_l, chn_l, chs_l, start_l = _bond_layout(k)
            dim_r, fmap_r, chn_r, chs_r, start_r = _bond_layout(k + 1)
            w = np.zeros((dim_l, 3, 3, dim_r), dtype=dtype)

            if k > 0:
                w[0, :, :, 0] += id3
            assert start_l is not None
            if start_r is not None:
                w[start_l, :, :, start_r] += id3
            w[start_l, :, :, 0] += h1[k]

            for fid, (p0, p1, p2, op0, mid01, op1, mid12, op2) in enumerate(flights):
                if k == p0:
                    w[start_l, :, :, fmap_r[fid]] += op0
                elif p0 < k < p2:
                    if p1 < 0:
                        w[fmap_l[fid], :, :, fmap_r[fid]] += mid01
                    elif k < p1:
                        w[fmap_l[fid], :, :, fmap_r[fid]] += mid01
                    elif k == p1:
                        w[fmap_l[fid], :, :, fmap_r[fid]] += op1
                    else:
                        w[fmap_l[fid], :, :, fmap_r[fid]] += mid12
                elif k == p2:
                    w[fmap_l[fid], :, :, 0] += op2

            if use_pen_n:
                if chn_r is not None:
                    w[start_l, :, :, chn_r] += (2.0 * lam_n) * n3
                if chn_l is not None and chn_r is not None:
                    w[chn_l, :, :, chn_r] += id3
                if chn_l is not None:
                    w[chn_l, :, :, 0] += n3
            if use_pen_sz:
                if chs_r is not None:
                    w[start_l, :, :, chs_r] += (2.0 * lam_sz) * two_sz3
                if chs_l is not None and chs_r is not None:
                    w[chs_l, :, :, chs_r] += id3
                if chs_l is not None:
                    w[chs_l, :, :, 0] += two_sz3

            tensors.append(w)

        return LocalOperatorMPO(spaces=tuple(sp for _ in range(n)), tensors=tensors)

    def permuted_sites(self, mps_to_orig: Sequence[int]) -> "TJLatticeModel":
        """
        Returns an isomorphic `custom_mode` `TJLatticeModel` whose 1D site indices `0 .. N - 1`
        correspond to `[mps_to_orig[0], ..., mps_to_orig[N - 1]]` of `self` (e.g. from RCM ordering),
        preserving all 2-site hoppings, exchanges, densities, 3-site correlated-hopping wedges,
        site potentials (with `mu` already included), fields, and positions. The bonds of a lattice remain its
        in-plane bonds and rungs.
        """
        n = self.n_sites
        m2o = [int(x) for x in mps_to_orig]
        if len(m2o) != n or sorted(m2o) != list(range(n)):
            raise ValueError("mps_to_orig must be a valid permutation of range(n_sites).")
        o2m = [0] * n
        for new_i, old_i in enumerate(m2o):
            o2m[old_i] = new_i

        p_hops = [(o2m[u], o2m[v], val) for u, v, val in self.hop_bonds]
        p_exch = [(o2m[u], o2m[v], val) for u, v, val in self.exchange_bonds]
        p_dens = [(o2m[u], o2m[v], val) for u, v, val in self.density_bonds]
        p_pots = [float(self.site_potentials[m2o[new_i]]) for new_i in range(n)]
        perm_mod = TJLatticeModel(
            t=self.t,
            t_prime=self.t_prime,
            t_perp=self.t_perp,
            J=self.J,
            J_prime=self.J_prime,
            J_perp=self.J_perp,
            V_intra=self.V_intra,
            V_perp=self.V_perp,
            alpha_nn=self.alpha_nn,
            include_three_site=self.include_three_site,
            U_parent=self.U_eff,
            three_site_scale=self.three_site_scale,
            site_potentials=p_pots,
            mu=0.0,
            hz=self.hz,
            hx=self.hx,
            n_up=self.n_up,
            n_down=self.n_down,
            custom_hop_bonds=p_hops,
            custom_exchange_bonds=p_exch,
            custom_density_bonds=p_dens,
            n_sites_override=n,
            site_positions=self.positions[m2o],
            label=f"{self.label}_rcm",
        )
        perm_mod._has_explicit_positions = self._has_explicit_positions or not self.custom_mode
        perm_mod._complete_lattice = self._complete_lattice if self.custom_mode else self
        perm_mod._orig_site_indices = [self._orig_site_indices[old_i] for old_i in m2o]
        perm_mod.site_hz = np.asarray([float(self.site_hz[m2o[new_i]]) for new_i in range(n)], dtype=np.float64)
        perm_mod.dm_left_out, perm_mod.spin_frame = self.dm_left_out, self.spin_frame
        perm_mod.spec_field, perm_mod.spec_metadata = self.spec_field, self.spec_metadata
        return perm_mod

    def applied_field_tesla(self, energy_scale_meV: float, g_tensors: np.ndarray) -> np.ndarray:
        """The uniform applied field in T on the axes of the magnetic moments, whose g tensor is given."""
        given = self._given_field()
        if given and is_bohr_magneton(float(energy_scale_meV) * float(given.get("mu_b", 1.0))):
            return np.array(given["B_cubic"], dtype=np.float64)
        on_spins = float(energy_scale_meV) * np.array([self.hx, 0.0, self.hz])
        if self.spin_frame is not None:
            on_spins = np.asarray(self.spin_frame, dtype=np.float64) @ on_spins
        return field_in_tesla(on_spins, g_tensors, self.spec_metadata.get("B_cubic_T"))

    def to_extracted_purification_hamiltonian(
        self,
        *,
        energy_scale_meV: float = 1.0,
        g_tensor_override: np.ndarray | None = None,
        van_vleck_chi_override: np.ndarray | None = None,
        include_metadata_van_vleck: bool = True,
        physical_frame: Any = None,
        extra_field_cubic_T: Sequence[float] | None = None,
        optimize_1d_ordering: bool | str = False,
        compress_mpo: bool = True,
        fixed_mps_to_orig: Sequence[int] | None = None,
    ) -> Any:
        """
        Hooks `TJLatticeModel` directly into `run_purification_thermodynamics`,
        `run_metts_thermodynamics`, and `run_finite_t_spin_dynamics` (grand-canonical `mu` ensemble),
        with optional Reverse Cuthill-McKee (`optimize_1d_ordering`) and FSA internal MPO compression.
        """
        self._refuse_dm("TJLatticeModel.to_extracted_purification_hamiltonian")
        from .frames import IdentityFrame
        from .purification import _ExtractedPhysicalHamiltonian, _slow_couplings

        if physical_frame is not None and not isinstance(physical_frame, IdentityFrame):
            if not (isinstance(physical_frame, str) and physical_frame.strip().lower() in ("identity", "none", "id")):
                raise ValueError("Qubit physical UnitaryFrame is only supported on d = 2 spin-1/2 models.")

        sp = local_tj_space()
        n = self.n_sites
        used_rcm = False
        mps_to_orig_tup = tuple(range(n))
        orig_to_mps_tup = tuple(range(n))
        ord_mode = (
            optimize_1d_ordering.strip().lower()
            if isinstance(optimize_1d_ordering, str)
            else ("rcm" if bool(optimize_1d_ordering) else "none")
        )
        if fixed_mps_to_orig is not None:
            m2o_l = [int(x) for x in fixed_mps_to_orig]
            o2m_l = [0] * n
            for new_i, old_i in enumerate(m2o_l):
                o2m_l[old_i] = new_i
            mps_to_orig_tup = tuple(m2o_l)
            orig_to_mps_tup = tuple(o2m_l)
            used_rcm = any(m2o_l[i] != i for i in range(n))
        elif ord_mode in ("auto", "rcm", "true"):
            from .lattice_graph import reverse_cuthill_mckee_order

            edges: List[Tuple[int, int]] = []
            for u, v, _ in self.hop_bonds:
                edges.append((int(u), int(v)))
            for u, v, _ in self.exchange_bonds:
                edges.append((int(u), int(v)))
            for u, v, _ in self.density_bonds:
                edges.append((int(u), int(v)))
            for a_s, j_s, c_s, _ in self.three_site_triples:
                edges.append((int(a_s), int(j_s)))
                edges.append((int(j_s), int(c_s)))
            m2o_arr, o2m_arr, rcm_stats = reverse_cuthill_mckee_order(
                n, edges, only_if_improved=(ord_mode == "auto")
            )
            mps_to_orig_tup = tuple(int(x) for x in m2o_arr.tolist())
            orig_to_mps_tup = tuple(int(x) for x in o2m_arr.tolist())
            used_rcm = bool(rcm_stats.get("reordered", 0.0) > 0.5) or any(
                mps_to_orig_tup[i] != i for i in range(n)
            )
        elif ord_mode not in ("none", "false", "identity", "lex"):
            raise ValueError(
                f"Unknown optimize_1d_ordering {optimize_1d_ordering!r}; expected 'auto', 'rcm', True, or False."
            )

        work_mod = self.permuted_sites(mps_to_orig_tup) if any(mps_to_orig_tup[i] != i for i in range(n)) else self

        escale = float(energy_scale_meV)
        g_axes = self.moment_g_tensor() if g_tensor_override is None else np.asarray(g_tensor_override, dtype=np.float64).reshape(3, 3)
        vv_molar, mu_vv_site = van_vleck_part(
            self, energy_scale_meV=escale, g_tensors=g_axes, chi_override=van_vleck_chi_override, use_metadata=include_metadata_van_vleck
        )
        # The moments M_a = sum_b g_ab S_b on the axes of the specification, written with the spins S = spin_frame S' of this object
        g_mat = g_axes if self.spin_frame is None else g_axes @ np.asarray(self.spin_frame, dtype=np.float64)
        sx, sy, sz = sp.op("Sx"), sp.op("Sy"), sp.op("Sz")
        mag_ops: Tuple[List[np.ndarray], ...] = ([], [], [])
        for alpha in range(3):
            m_loc = g_mat[alpha, 0] * sx + g_mat[alpha, 1] * sy + g_mat[alpha, 2] * sz
            mag_ops[alpha].extend([m_loc.copy() for _ in range(n)])

        db_vec = (
            np.asarray(extra_field_cubic_T, dtype=np.float64).reshape(3)
            if extra_field_cubic_T is not None
            else np.zeros(3, dtype=np.float64)
        )
        mpo_base = work_mod.build_mpo(penalty_weight=0.0, real_dtype=False)
        scaled_tensors = [w.copy() for w in mpo_base.tensors]
        # Scale every newly launched Hamiltonian path on row `start_l` of site `k` (`cols 0 .. end_col - 1`)
        # while strictly preserving `w[start_l, :, :, start_r] == I_3` for Zaletel W^I and FSA compression.
        for k in range(n):
            start_l = 0 if k == 0 else (scaled_tensors[k].shape[0] - 1)
            end_col = 1 if k == n - 1 else (scaled_tensors[k].shape[3] - 1)
            scaled_tensors[k][start_l, :, :, :end_col] *= escale
        if float(np.linalg.norm(db_vec)) > 0.0:
            for k in range(n):
                start_l = 0 if k == 0 else (scaled_tensors[k].shape[0] - 1)
                zeem = np.zeros((3, 3), dtype=np.complex128)
                for alpha in range(3):
                    if abs(db_vec[alpha]) > 0.0:
                        zeem = zeem - (MUB_MEV_PER_T * float(db_vec[alpha])) * mag_ops[alpha][k]
                scaled_tensors[k][start_l, :, :, 0] += zeem

        # Exact beta = 0 infinite-temperature trace mean Tr(H_meV) / 3^N for trapezoidal ln Z integration:
        # Tr(n_i)/3 = 2/3, Tr(S_i^alpha)/3 = 0, Tr(n_i n_j)/9 = 4/9, and hopping / 3-site terms are traceless.
        u_beta0 = (2.0 / 3.0) * float(np.sum(work_mod.site_potentials))
        for _, _, j_ab in work_mod.exchange_bonds:
            u_beta0 -= (4.0 / 9.0) * 0.25 * work_mod.alpha_nn * float(j_ab)
        for _, _, v_ab in work_mod.density_bonds:
            u_beta0 += (4.0 / 9.0) * float(v_ab)
        u_beta0_mev = escale * u_beta0

        mpo_raw = LocalOperatorMPO(spaces=mpo_base.spaces, tensors=scaled_tensors)
        d_mpo_raw = mpo_raw.max_bond_dim
        mpo_mev = mpo_raw.compress_fsa_internal() if compress_mpo else mpo_raw
        d_mpo_comp = mpo_mev.max_bond_dim
        # Hopping and exchange are isotropic, so M_a = g_a . S_tot commutes with H exactly when the row g_a of the g tensor is
        # parallel to the field h_i (here in meV) on every site.
        h_sites = escale * np.column_stack([np.full(n, self.hx), np.zeros(n), self.site_hz]) + MUB_MEV_PER_T * (db_vec @ g_mat)
        # The largest hopping or exchange sets the steps in the inverse temperature, or half the largest energy of one site (chemical
        # potential, layer potentials, field) or of the density interactions. With the steps of J alone the susceptibility was 1 to 13 %
        # wrong for |mu| = 20 J, and the specific heat of three sites 25 % for V = 20 J.
        largest = escale * max((abs(x) for bonds in (work_mod.hop_bonds, work_mod.exchange_bonds) for *_, x in bonds), default=0.0)
        of_a_site = float(np.max(np.abs(escale * np.asarray(self.site_potentials)) + 0.5 * np.linalg.norm(h_sites, axis=1)))
        of_densities = escale * max((abs(v) for *_, v in work_mod.density_bonds), default=0.0)
        e_typ = max(0.25, largest, 0.5 * escale, 0.5 * of_a_site, 0.5 * of_densities)
        tol_h = 1.0e-13 * e_typ
        has_hx = bool(np.any(np.abs(h_sites[:, :2]) > tol_h))
        mag_comm = tuple(
            bool(np.max(np.abs(np.cross(g_mat[alpha], h_sites))) <= tol_h * float(np.linalg.norm(g_mat[alpha])))
            for alpha in range(3)
        )
        return _ExtractedPhysicalHamiltonian(
            num_sites=n,
            local_space=sp,
            const_shift_meV=u_beta0_mev,
            onsite_ops_meV={},
            two_site_ops_meV={},
            multi_site_flights_meV=[],
            mpo_meV=mpo_mev,
            mag_site_ops_muB=mag_ops,  # type: ignore[arg-type]
            mag_mpos_muB=(None, None, None),
            mag_commutes_with_h=mag_comm,  # type: ignore[arg-type]
            is_nearest_neighbor_1d=False,
            conserves_u1_sz=bool(not has_hx),
            energy_scale_typical_meV=e_typ,
            van_vleck_chi_emu_per_mol=vv_molar,
            mu_vv_per_site_muB=mu_vv_site,
            physical_frame=None,
            spin_frame=self.spin_frame,
            used_rcm_ordering=used_rcm,
            mps_to_orig=mps_to_orig_tup,
            orig_to_mps=orig_to_mps_tup,
            mpo_bond_dim_raw=d_mpo_raw,
            mpo_bond_dim_compressed=d_mpo_comp,
            largest_coupling_meV=largest,
            slow_couplings_meV=_slow_couplings(
                n, [((a, b), escale * abs(x)) for bonds in (work_mod.hop_bonds, work_mod.exchange_bonds) for a, b, x in bonds]
            ),
            site_levels_meV=float(np.max(np.linalg.norm(h_sites, axis=1))),
        )

    # ------------------------------------------------------------------
    # Combinadic-Factored `(D_occ, D_spin)` Canonical Sector Operator
    # ------------------------------------------------------------------
    def _build_sector_operator_py(self, nu: int, nd: int) -> Dict[str, Any]:
        ns = self.n_sites
        ne = int(nu) + int(nd)
        occ_masks, occ_map = _gosper_bitmasks(ns, ne)
        spin_masks, spin_map = _gosper_bitmasks(ne, int(nu))
        d_occ = len(occ_masks)
        d_spin = len(spin_masks)
        dim = d_occ * d_spin

        if dim == 0:
            raise ValueError(f"Empty t-J sector (n_up={nu}, n_down={nd}) on n_sites={ns}")

        spin_moves = _build_spin_bit_move_map(spin_masks, spin_map, ne) if ne > 0 else {}
        spin_bits = (
            ((spin_masks[:, None] >> np.arange(ne, dtype=np.int32)[None, :]) & 1).astype(np.float64)
            if ne > 0
            else np.zeros((d_spin, 0), dtype=np.float64)
        )
        # sz_slots[s_idx, r] = +0.5 if bit r is 1 (up) else -0.5 (down)
        sz_slots = spin_bits - 0.5 if ne > 0 else np.zeros((d_spin, 0), dtype=np.float64)

        # Precompute per-occupancy compressed slot tables and transition records
        e_occ_base = np.zeros(d_occ, dtype=np.float64)
        occ_site_to_slot = np.full((d_occ, ns), -1, dtype=np.int16)
        for oi in range(d_occ):
            m = int(occ_masks[oi])
            slot = 0
            e_val = 0.0
            for s in range(ns):
                if (m >> s) & 1:
                    occ_site_to_slot[oi, s] = slot
                    slot += 1
                    e_val += float(self.site_potentials[s])
            e_occ_base[oi] = e_val

        for a, b, v_ab in self.density_bonds:
            both = ((occ_masks >> a) & 1 == 1) & ((occ_masks >> b) & 1 == 1)
            e_occ_base[both] += float(v_ab)
        if abs(self.alpha_nn) > 1.0e-15:
            for a, b, j_ab in self.exchange_bonds:
                both = ((occ_masks >> a) & 1 == 1) & ((occ_masks >> b) & 1 == 1)
                e_occ_base[both] -= 0.25 * self.alpha_nn * float(j_ab)

        # Spin-flip lookup inside fixed `ne`: `flip_pair[(r1, r2)]` maps `s_idx` with opposite bits `(r1, r2)`
        flip_pair_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

        def _get_flip_pair(r1: int, r2: int) -> Tuple[np.ndarray, np.ndarray]:
            key = (r1, r2) if r1 < r2 else (r2, r1)
            if key in flip_pair_cache:
                return flip_pair_cache[key]
            b1 = (spin_masks >> key[0]) & 1
            b2 = (spin_masks >> key[1]) & 1
            valid = np.flatnonzero(b1 != b2).astype(np.int32)
            xmask = (1 << key[0]) | (1 << key[1])
            dst = np.array([spin_map[int(spin_masks[i]) ^ xmask] for i in valid], dtype=np.int32)
            flip_pair_cache[key] = (valid, dst)
            return valid, dst

        # 3-site spin transition cache for `(r_j, r_k, r_dst_in_new_occ)`
        three_spin_cache: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        def _get_three_spin_maps(r_j: int, r_k: int, r_dst: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            key = (r_j, r_k, r_dst)
            if key in three_spin_cache:
                return three_spin_cache[key]
            bj = (spin_masks >> r_j) & 1
            bk = (spin_masks >> r_k) & 1
            valid = np.flatnonzero(bj != bk).astype(np.int32)
            low_k = (1 << r_k) - 1
            low_dst = (1 << r_dst) - 1
            # Site j's position in the `(ne - 1)`-bit intermediate word after removing bit `r_k`
            rj_rem = r_j if r_j < r_k else (r_j - 1)
            dst_keep = np.empty(len(valid), dtype=np.int32)
            dst_flip = np.empty(len(valid), dtype=np.int32)
            for idx_v, si in enumerate(valid):
                sm = int(spin_masks[si])
                sig = (sm >> r_k) & 1  # spin at k; site j currently has `1 - sig`
                rem = (sm & low_k) | ((sm >> (r_k + 1)) << r_k)
                # Branch 1 (spin-preserving): insert `sig` at `r_dst`, leaving j as `1 - sig`
                ins1 = (rem & low_dst) | (sig << r_dst) | ((rem >> r_dst) << (r_dst + 1))
                dst_keep[idx_v] = spin_map[ins1]
                # Branch 2 (spin-flipping): flip j in `rem` (`1 - sig -> sig`) and insert `1 - sig` at `r_dst`
                rem_f = rem ^ (1 << rj_rem)
                ins2 = (rem_f & low_dst) | ((1 - sig) << r_dst) | ((rem_f >> r_dst) << (r_dst + 1))
                dst_flip[idx_v] = spin_map[ins2]
            three_spin_cache[key] = (valid, dst_keep, dst_flip)
            return valid, dst_keep, dst_flip

        # Precompute per-`oi` magnetic bonds, 2-site hops, and 3-site hops
        exch_per_occ: List[List[Tuple[int, int, float]]] = [[] for _ in range(d_occ)]
        for a, b, j_ab in self.exchange_bonds:
            jv = float(j_ab)
            for oi in range(d_occ):
                ra = int(occ_site_to_slot[oi, a])
                rb = int(occ_site_to_slot[oi, b])
                if ra >= 0 and rb >= 0:
                    exch_per_occ[oi].append((ra, rb, jv))

        hop_per_occ: List[List[Tuple[int, int, int, float]]] = [[] for _ in range(d_occ)]
        for a, b, t_ab in self.hop_bonds:
            lo, hi = (a, b) if a < b else (b, a)
            btw = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
            for src_s, dst_s in ((a, b), (b, a)):
                for oi in range(d_occ):
                    m = int(occ_masks[oi])
                    if ((m >> src_s) & 1) and not ((m >> dst_s) & 1):
                        m_new = (m ^ (1 << src_s)) | (1 << dst_s)
                        oi_dst = occ_map[m_new]
                        r_src = int(occ_site_to_slot[oi, src_s])
                        r_dst = int(occ_site_to_slot[oi_dst, dst_s])
                        sgn = -1.0 if ((m & btw).bit_count() & 1) else 1.0
                        hop_per_occ[oi].append((oi_dst, r_src, r_dst, -float(t_ab) * sgn))

        three_per_occ: List[List[Tuple[int, int, int, int, float]]] = [[] for _ in range(d_occ)]
        for i_s, j_s, k_s, g_val in self.three_site_triples:
            btw_ik = ((1 << k_s) - 1) ^ ((1 << (i_s + 1)) - 1)
            for src_s, dst_s in ((k_s, i_s), (i_s, k_s)):
                for oi in range(d_occ):
                    m = int(occ_masks[oi])
                    if ((m >> src_s) & 1) and ((m >> j_s) & 1) and not ((m >> dst_s) & 1):
                        m_new = (m ^ (1 << src_s)) | (1 << dst_s)
                        oi_dst = occ_map[m_new]
                        r_j = int(occ_site_to_slot[oi, j_s])
                        r_k = int(occ_site_to_slot[oi, src_s])
                        r_dst = int(occ_site_to_slot[oi_dst, dst_s])
                        sgn = -1.0 if ((m & btw_ik).bit_count() & 1) else 1.0
                        three_per_occ[oi].append((oi_dst, r_j, r_k, r_dst, float(g_val) * sgn))

        has_zeeman = bool(np.any(np.abs(self.site_hz) > 1.0e-15))
        zeeman_occ_slots: List[np.ndarray] = []
        if has_zeeman and ne > 0:
            for oi in range(d_occ):
                m = int(occ_masks[oi])
                occ_sites = [s for s in range(ns) if (m >> s) & 1]
                zeeman_occ_slots.append(self.site_hz[occ_sites])

        def matvec(vec: np.ndarray) -> np.ndarray:
            x = np.asarray(vec, dtype=np.float64).reshape(d_occ, d_spin)
            y = e_occ_base[:, None] * x
            if has_zeeman and ne > 0:
                for oi in range(d_occ):
                    y[oi] -= (sz_slots @ zeeman_occ_slots[oi]) * x[oi]

            for oi in range(d_occ):
                x_row = x[oi]
                for ra, rb, jv in exch_per_occ[oi]:
                    y[oi] += (jv * sz_slots[:, ra] * sz_slots[:, rb]) * x_row
                    v_idx, d_idx = _get_flip_pair(ra, rb)
                    if len(v_idx) > 0:
                        y[oi, d_idx] += (0.5 * jv) * x_row[v_idx]

                for oi_dst, r_src, r_dst, amp in hop_per_occ[oi]:
                    if r_src == r_dst:
                        y[oi_dst] += amp * x_row
                    else:
                        perm = spin_moves[(r_src, r_dst)]
                        y[oi_dst, perm] += amp * x_row

                for oi_dst, r_j, r_k, r_dst, g_sgn in three_per_occ[oi]:
                    v_idx, dk, df = _get_three_spin_maps(r_j, r_k, r_dst)
                    if len(v_idx) > 0:
                        xv = x_row[v_idx]
                        y[oi_dst, dk] -= g_sgn * xv
                        y[oi_dst, df] += g_sgn * xv
            return y.reshape(-1)

        def build_dense() -> np.ndarray:
            h4 = np.zeros((d_occ, d_spin, d_occ, d_spin), dtype=np.float64)
            spin_arange = np.arange(d_spin, dtype=np.int32)
            for oi in range(d_occ):
                diag_spin = np.full(d_spin, float(e_occ_base[oi]), dtype=np.float64)
                if has_zeeman and ne > 0:
                    diag_spin = diag_spin - (sz_slots @ zeeman_occ_slots[oi])
                for ra, rb, jv in exch_per_occ[oi]:
                    diag_spin = diag_spin + (jv * sz_slots[:, ra] * sz_slots[:, rb])
                    v_idx, d_idx = _get_flip_pair(ra, rb)
                    if len(v_idx) > 0:
                        h4[oi, d_idx, oi, v_idx] += 0.5 * jv
                h4[oi, spin_arange, oi, spin_arange] += diag_spin
                for oi_dst, r_src, r_dst, amp in hop_per_occ[oi]:
                    if r_src == r_dst:
                        h4[oi_dst, spin_arange, oi, spin_arange] += amp
                    else:
                        perm = spin_moves[(r_src, r_dst)]
                        h4[oi_dst, perm, oi, spin_arange] += amp
                for oi_dst, r_j, r_k, r_dst, g_sgn in three_per_occ[oi]:
                    v_idx, dk, df = _get_three_spin_maps(r_j, r_k, r_dst)
                    if len(v_idx) > 0:
                        h4[oi_dst, dk, oi, v_idx] -= g_sgn
                        h4[oi_dst, df, oi, v_idx] += g_sgn
            hm = h4.reshape(dim, dim)
            return 0.5 * (hm + hm.T)

        return {
            "nu": int(nu),
            "nd": int(nd),
            "ne": ne,
            "d_occ": d_occ,
            "d_spin": d_spin,
            "dim": dim,
            "occ_masks": occ_masks,
            "occ_map": occ_map,
            "spin_masks": spin_masks,
            "spin_map": spin_map,
            "spin_bits": spin_bits,
            "sz_slots": sz_slots,
            "occ_site_to_slot": occ_site_to_slot,
            "spin_moves": spin_moves,
            "matvec": matvec,
            "build_dense": build_dense,
        }

    # ------------------------------------------------------------------
    # Exact Observables, 1-RDM, Spin/Hole Correlations & 4-Point Pairing
    # ------------------------------------------------------------------
    def _evaluate_wavefunction_observables_py(
        self,
        ops: Dict[str, Any],
        psi_vec: np.ndarray,
        *,
        compute_pairing: bool = True,
    ) -> Dict[str, Any]:
        ns = self.n_sites
        ne = ops["ne"]
        d_occ, d_spin = ops["d_occ"], ops["d_spin"]
        occ_masks = ops["occ_masks"]
        occ_map = ops["occ_map"]
        spin_masks = ops["spin_masks"]
        spin_map = ops["spin_map"]
        spin_bits = ops["spin_bits"]
        sz_slots = ops["sz_slots"]
        occ_site_to_slot = ops["occ_site_to_slot"]
        spin_moves = ops["spin_moves"]

        psi = np.asarray(psi_vec, dtype=np.float64).reshape(d_occ, d_spin)
        psi_sq = psi * psi
        w_occ = np.sum(psi_sq, axis=1)

        occ_u = np.zeros(ns, dtype=np.float64)
        occ_d = np.zeros(ns, dtype=np.float64)
        hole_corr = np.zeros((ns, ns), dtype=np.float64)
        spin_zz = np.zeros((ns, ns), dtype=np.float64)
        spin_corr = np.zeros((ns, ns), dtype=np.float64)

        occ_bits_mat = ((occ_masks[:, None] >> np.arange(ns, dtype=np.int32)[None, :]) & 1).astype(np.float64)
        hole_bits_mat = 1.0 - occ_bits_mat
        site_density = w_occ @ occ_bits_mat
        site_hole = 1.0 - site_density
        hole_corr = (hole_bits_mat.T * w_occ[None, :]) @ hole_bits_mat

        if ne > 0:
            for oi in range(d_occ):
                p2 = psi_sq[oi]
                if float(np.sum(p2)) <= 1.0e-30:
                    continue
                m = int(occ_masks[oi])
                occ_sites = [s for s in range(ns) if (m >> s) & 1]
                u_slot_avg = p2 @ spin_bits
                for r_idx, s in enumerate(occ_sites):
                    occ_u[s] += float(u_slot_avg[r_idx])
                    occ_d[s] += float(w_occ[oi] - u_slot_avg[r_idx])

                # Diagonal Sz_a Sz_b and transverse 0.5 * (Sp_a Sm_b + Sm_a Sp_b)
                sz_cov = (sz_slots.T * p2[None, :]) @ sz_slots
                for ra, sa in enumerate(occ_sites):
                    spin_zz[sa, sa] += 0.25 * float(w_occ[oi])
                    spin_corr[sa, sa] += 0.75 * float(w_occ[oi])
                    for rb in range(ra + 1, len(occ_sites)):
                        sb = occ_sites[rb]
                        zz_v = float(sz_cov[ra, rb])
                        spin_zz[sa, sb] += zz_v
                        spin_zz[sb, sa] += zz_v
                        spin_corr[sa, sb] += zz_v
                        spin_corr[sb, sa] += zz_v

                        b1 = (spin_masks >> ra) & 1
                        b2 = (spin_masks >> rb) & 1
                        valid = np.flatnonzero(b1 != b2)
                        if len(valid) > 0:
                            xmask = (1 << ra) | (1 << rb)
                            dst = np.array([spin_map[int(spin_masks[i]) ^ xmask] for i in valid], dtype=np.int32)
                            xy_v = 0.5 * float(np.dot(psi[oi, dst], psi[oi, valid]))
                            spin_corr[sa, sb] += xy_v
                            spin_corr[sb, sa] += xy_v

        site_sz = 0.5 * (occ_u - occ_d)
        hole_corr_conn = hole_corr - np.outer(site_hole, site_hole)

        # Spin-resolved 1-RDMs G_up[a, b] = <cdag_{a,up} c_{b,up}>, G_dn[a, b] = <cdag_{a,dn} c_{b,dn}>
        g_up = np.diag(occ_u.copy())
        g_dn = np.diag(occ_d.copy())
        if ne > 0:
            for a in range(ns):
                for b in range(a + 1, ns):
                    btw = ((1 << b) - 1) ^ ((1 << (a + 1)) - 1)
                    vu = 0.0
                    vd = 0.0
                    for oi in range(d_occ):
                        m = int(occ_masks[oi])
                        if ((m >> b) & 1) and not ((m >> a) & 1):
                            m_new = (m ^ (1 << b)) | (1 << a)
                            oi_dst = occ_map[m_new]
                            r_src = int(occ_site_to_slot[oi, b])
                            r_dst = int(occ_site_to_slot[oi_dst, a])
                            sgn = -1.0 if ((m & btw).bit_count() & 1) else 1.0
                            perm = spin_moves[(r_src, r_dst)]
                            prod = psi[oi_dst, perm] * psi[oi]
                            is_up = spin_bits[:, r_src]
                            vu += sgn * float(np.dot(prod, is_up))
                            vd += sgn * float(np.dot(prod, 1.0 - is_up))
                    g_up[a, b] = g_up[b, a] = vu
                    g_dn[a, b] = g_dn[b, a] = vd

        out: Dict[str, Any] = {
            "site_density": site_density.tolist(),
            "site_hole_density": site_hole.tolist(),
            "site_sz": site_sz.tolist(),
            "site_double_occupancy": [0.0] * ns,
            "double_occupancy_mean": 0.0,
            "spin_zz_matrix": spin_zz.tolist(),
            "spin_corr_matrix": spin_corr.tolist(),
            "hole_corr_matrix": hole_corr.tolist(),
            "hole_corr_connected_matrix": hole_corr_conn.tolist(),
            "one_rdm_up": g_up.tolist(),
            "one_rdm_dn": g_dn.tolist(),
        }

        # Half-system bipartite von Neumann entanglement entropy across s < ns // 2
        out["half_cut_entropy"] = self._compute_half_cut_entropy_py(ops, psi)

        if compute_pairing:
            out.update(self._evaluate_pairing_observables_ed_py(ops, psi, g_up, g_dn))
        return out

    def _compute_half_cut_entropy_py(self, ops: Dict[str, Any], psi: np.ndarray) -> float:
        ns = self.n_sites
        n_left = ns // 2
        if n_left <= 0 or n_left >= ns:
            return 0.0
        ne = ops["ne"]
        occ_masks = ops["occ_masks"]
        spin_masks = ops["spin_masks"]
        d_occ, d_spin = psi.shape
        low_mask = (1 << n_left) - 1

        # Group full states `(oi, si)` by conserved `(n_up_L, n_dn_L)` and `(left_ternary_state, right_ternary_state)`
        blocks: Dict[Tuple[int, int], Tuple[Dict[int, int], Dict[int, int], List[Tuple[int, int, float]]]] = {}
        for oi in range(d_occ):
            m = int(occ_masks[oi])
            m_l = m & low_mask
            m_r = m >> n_left
            ne_l = m_l.bit_count()
            low_s_mask = (1 << ne_l) - 1
            for si in range(d_spin):
                amp = float(psi[oi, si])
                if abs(amp) <= 1.0e-16:
                    continue
                sm = int(spin_masks[si])
                sm_l = sm & low_s_mask
                sm_r = sm >> ne_l
                nu_l = sm_l.bit_count()
                key_q = (ne_l, nu_l)
                key_l = (m_l << (ne_l + 1)) | sm_l
                key_r = (m_r << (ne - ne_l + 1)) | sm_r
                if key_q not in blocks:
                    blocks[key_q] = ({}, {}, [])
                map_l, map_r, entries = blocks[key_q]
                il = map_l.setdefault(key_l, len(map_l))
                ir = map_r.setdefault(key_r, len(map_r))
                entries.append((il, ir, amp))

        ent = 0.0
        for map_l, map_r, entries in blocks.values():
            mat = np.zeros((len(map_l), len(map_r)), dtype=np.float64)
            for il, ir, amp in entries:
                mat[il, ir] += amp
            _, sv, _ = safe_svd(mat)
            p = sv * sv
            nz = p[p > 1.0e-16]
            ent -= float(np.sum(nz * np.log(nz)))
        return max(0.0, ent)

    def _evaluate_pairing_observables_ed_py(
        self,
        ops: Dict[str, Any],
        psi: np.ndarray,
        g_up: np.ndarray,
        g_dn: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Evaluates exact 4-point Wick-subtracted singlet pair correlations
        `<Delta_{ab}^dag Delta_{cd}> - Wick` by projecting `Delta_{ab} |Psi>` into the
        `(N_up - 1, N_down - 1)` sector and taking the Gram inner product `Phi @ Phi^T`.
        """
        nu, nd, ne = ops["nu"], ops["nd"], ops["ne"]
        in_bonds = self.intralayer_nn_bonds()
        v_rungs = self.interlayer_vertical_rungs()

        if nu < 1 or nd < 1:
            return self._summarize_pairing_matrices(
                in_bonds,
                np.zeros((len(in_bonds), len(in_bonds)), dtype=np.float64),
                np.zeros((len(in_bonds), len(in_bonds)), dtype=np.float64),
                v_rungs,
                np.zeros((len(v_rungs), len(v_rungs)), dtype=np.float64),
                np.zeros((len(v_rungs), len(v_rungs)), dtype=np.float64),
                g_up,
                g_dn,
            )

        ns = self.n_sites
        occ_masks = ops["occ_masks"]
        spin_masks = ops["spin_masks"]
        occ_site_to_slot = ops["occ_site_to_slot"]
        d_occ, d_spin = psi.shape

        ne_m2 = ne - 2
        _, occ_m2_map = _gosper_bitmasks(ns, ne_m2)
        _, spin_m2_map = _gosper_bitmasks(ne_m2, nu - 1)
        d_occ_m2 = math.comb(ns, ne_m2)
        d_spin_m2 = math.comb(ne_m2, nu - 1)
        dim_m2 = d_occ_m2 * d_spin_m2

        # Collect all unique undirected candidate bonds `(a < b)` needed for intralayer + interlayer pairing
        cand_bonds: List[Tuple[int, int]] = []
        bond_to_cid: Dict[Tuple[int, int], int] = {}
        for a, b, *_ in in_bonds:
            key = (a, b) if a < b else (b, a)
            if key not in bond_to_cid:
                bond_to_cid[key] = len(cand_bonds)
                cand_bonds.append(key)
        for a, b, *_ in v_rungs:
            key = (a, b) if a < b else (b, a)
            if key not in bond_to_cid:
                bond_to_cid[key] = len(cand_bonds)
                cand_bonds.append(key)

        if not cand_bonds or dim_m2 == 0:
            return self._summarize_pairing_matrices(
                in_bonds,
                np.zeros((len(in_bonds), len(in_bonds)), dtype=np.float64),
                np.zeros((len(in_bonds), len(in_bonds)), dtype=np.float64),
                v_rungs,
                np.zeros((len(v_rungs), len(v_rungs)), dtype=np.float64),
                np.zeros((len(v_rungs), len(v_rungs)), dtype=np.float64),
                g_up,
                g_dn,
            )

        # Precompute spin-pair removal table `rem2[(r_a, r_b)] -> (valid_si, dst_si_m2, singlet_sign)`
        # For `r_a < r_b`: removing bits `r_a` and `r_b` from `s_mask`:
        #   Delta_{ab} = -(1/sqrt(2)) (c_{a,up} (prod F) c_{b,dn} - c_{a,dn} (prod F) c_{b,up})
        #   gives +1/sqrt(2) if (bit_a=1, bit_b=0) and -1/sqrt(2) if (bit_a=0, bit_b=1) (overall -1 cancels in Gram!).
        inv_rt2 = 1.0 / math.sqrt(2.0)
        rem2_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        def _get_rem2(ra: int, rb: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            # Assume ra < rb
            key = (ra, rb)
            if key in rem2_cache:
                return rem2_cache[key]
            ba = (spin_masks >> ra) & 1
            bb = (spin_masks >> rb) & 1
            valid = np.flatnonzero(ba != bb).astype(np.int32)
            low_b = (1 << rb) - 1
            low_a = (1 << ra) - 1
            dst = np.empty(len(valid), dtype=np.int32)
            sgn = np.empty(len(valid), dtype=np.float64)
            for idx_v, si in enumerate(valid):
                sm = int(spin_masks[si])
                sgn[idx_v] = inv_rt2 if ((sm >> ra) & 1) else -inv_rt2
                # Remove higher bit `rb` first, then lower bit `ra`!
                t1 = (sm & low_b) | ((sm >> (rb + 1)) << rb)
                t2 = (t1 & low_a) | ((t1 >> (ra + 1)) << ra)
                dst[idx_v] = spin_m2_map[t2]
            rem2_cache[key] = (valid, dst, sgn)
            return valid, dst, sgn

        phi = np.zeros((len(cand_bonds), dim_m2), dtype=np.float64)
        for cid, (a, b) in enumerate(cand_bonds):
            # a < b guaranteed
            btw = ((1 << b) - 1) ^ ((1 << (a + 1)) - 1)
            phi_row = phi[cid].reshape(d_occ_m2, d_spin_m2)
            for oi in range(d_occ):
                ra = int(occ_site_to_slot[oi, a])
                rb = int(occ_site_to_slot[oi, b])
                if ra < 0 or rb < 0:
                    continue
                m = int(occ_masks[oi])
                m_m2 = m ^ (1 << a) ^ (1 << b)
                oi_m2 = occ_m2_map[m_m2]
                jw = -1.0 if ((m & btw).bit_count() & 1) else 1.0
                v_idx, dst_s, s_sgn = _get_rem2(ra, rb)
                if len(v_idx) > 0:
                    np.add.at(phi_row[oi_m2], dst_s, jw * (s_sgn * psi[oi, v_idx]))

        gram_raw = phi @ phi.T

        def _wick_singlet(a: int, b: int, c: int, d: int) -> float:
            return 0.5 * (
                g_up[a, c] * g_dn[b, d]
                + g_up[a, d] * g_dn[b, c]
                + g_up[b, c] * g_dn[a, d]
                + g_up[b, d] * g_dn[a, c]
            )

        n_ib = len(in_bonds)
        ib_raw = np.zeros((n_ib, n_ib), dtype=np.float64)
        ib_conn = np.zeros((n_ib, n_ib), dtype=np.float64)
        for i in range(n_ib):
            sa, sb, *_ = in_bonds[i]
            ci = bond_to_cid[(sa, sb) if sa < sb else (sb, sa)]
            for j in range(i, n_ib):
                sc, sd, *_ = in_bonds[j]
                cj = bond_to_cid[(sc, sd) if sc < sd else (sd, sc)]
                rv = float(gram_raw[ci, cj])
                cv = rv - float(_wick_singlet(sa, sb, sc, sd))
                ib_raw[i, j] = ib_raw[j, i] = rv
                ib_conn[i, j] = ib_conn[j, i] = cv

        n_vr = len(v_rungs)
        vr_raw = np.zeros((n_vr, n_vr), dtype=np.float64)
        vr_conn = np.zeros((n_vr, n_vr), dtype=np.float64)
        for i in range(n_vr):
            sa, sb, *_ = v_rungs[i]
            ci = bond_to_cid[(sa, sb) if sa < sb else (sb, sa)]
            for j in range(i, n_vr):
                sc, sd, *_ = v_rungs[j]
                cj = bond_to_cid[(sc, sd) if sc < sd else (sd, sc)]
                rv = float(gram_raw[ci, cj])
                cv = rv - float(_wick_singlet(sa, sb, sc, sd))
                vr_raw[i, j] = vr_raw[j, i] = rv
                vr_conn[i, j] = vr_conn[j, i] = cv

        return self._summarize_pairing_matrices(in_bonds, ib_raw, ib_conn, v_rungs, vr_raw, vr_conn, g_up, g_dn)

    def _summarize_pairing_matrices(
        self,
        in_bonds: Sequence[Tuple[int, int, int, str]],
        ib_raw: np.ndarray,
        ib_conn: np.ndarray,
        v_rungs: Sequence[Tuple[int, int, int, int, int]],
        vr_raw: np.ndarray,
        vr_conn: np.ndarray,
        g_up: np.ndarray,
        g_dn: np.ndarray,
        g_ud: np.ndarray | None = None,
        g_du: np.ndarray | None = None,
    ) -> Dict[str, Any]:
        lattice = self.lattice
        # 1. Site-disjoint intralayer parallel vs perpendicular bond-singlet pairing (`d_{x^2-y^2}` vs `s_ext`)
        par_vals: List[float] = []
        perp_vals: List[float] = []
        disjoint_vals: List[float] = []
        n_ib = len(in_bonds)
        for i in range(n_ib):
            sa, sb, li, diri = in_bonds[i]
            for j in range(i + 1, n_ib):
                sc, sd, lj, dirj = in_bonds[j]
                if li != lj:
                    continue
                if len({sa, sb, sc, sd}) < 4:
                    continue
                cv = float(ib_conn[i, j])
                disjoint_vals.append(cv)
                if diri == dirj:
                    par_vals.append(cv)
                elif {diri, dirj} == {"x", "y"}:
                    perp_vals.append(cv)

        par_mean = float(np.mean(par_vals)) if par_vals else 0.0
        perp_mean = float(np.mean(perp_vals)) if perp_vals else 0.0
        d_wave_score = par_mean - perp_mean

        # 2. Site-disjoint interlayer vertical-rung singlet pairing & Bilayer Bonding/Antibonding `s_+-` scattering
        n_vr = len(v_rungs)
        vr_nonlocal_all: List[float] = []
        vr_nonlocal_nn: List[float] = []
        for i in range(n_vr):
            sa, sb, xi, yi, li = v_rungs[i]
            for j in range(i + 1, n_vr):
                sc, sd, xj, yj, lj = v_rungs[j]
                if li != lj or len({sa, sb, sc, sd}) < 4:
                    continue
                cv = float(vr_conn[i, j])
                vr_nonlocal_all.append(cv)
                dx = abs(xi - xj)
                dy = abs(yi - yj)
                if lattice.bc_x == "periodic" and lattice.lx > 2:
                    dx = min(dx, lattice.lx - dx)
                if lattice.bc_y == "periodic" and lattice.ly > 2:
                    dy = min(dy, lattice.ly - dy)
                if dx + dy == 1:
                    vr_nonlocal_nn.append(cv)

        vr_nn_mean = float(np.mean(vr_nonlocal_nn)) if vr_nonlocal_nn else (
            float(np.mean(vr_nonlocal_all)) if vr_nonlocal_all else 0.0
        )

        # Bilayer (`n_layers == 2`) exact `k_z = 0` (Bonding) vs `k_z = pi` (Antibonding) `s_+-` pair scattering:
        # On the no-double-occupancy space `P_0`, on-site `Delta_{s, r, l} == 0`, so raw
        # `<Delta_{B,r}^dag Delta_{B,r'}> = +0.5 * vr_raw[r, r']` and `<Delta_{B,r}^dag Delta_{A,r'}> = -0.5 * vr_raw[r, r']`,
        # while the Wick term uses the exact band 1-RDMs `G_{B/A}^sigma(r, r')`!
        p_bb_conn = 0.0
        p_aa_conn = 0.0
        p_ba_conn = 0.0
        if lattice.n_layers == 2 and n_vr >= 2:
            for i in range(n_vr):
                r0_i, r1_i, *_ = v_rungs[i]
                for j in range(n_vr):
                    if i == j:
                        continue
                    r0_j, r1_j, *_ = v_rungs[j]
                    raw_perp = float(vr_raw[i, j])
                    gb_u = 0.5 * (g_up[r0_i, r0_j] + g_up[r0_i, r1_j] + g_up[r1_i, r0_j] + g_up[r1_i, r1_j])
                    gb_d = 0.5 * (g_dn[r0_i, r0_j] + g_dn[r0_i, r1_j] + g_dn[r1_i, r0_j] + g_dn[r1_i, r1_j])
                    ga_u = 0.5 * (g_up[r0_i, r0_j] - g_up[r0_i, r1_j] - g_up[r1_i, r0_j] + g_up[r1_i, r1_j])
                    ga_d = 0.5 * (g_dn[r0_i, r0_j] - g_dn[r0_i, r1_j] - g_dn[r1_i, r0_j] + g_dn[r1_i, r1_j])
                    gba_u = 0.5 * (g_up[r0_i, r0_j] - g_up[r0_i, r1_j] + g_up[r1_i, r0_j] - g_up[r1_i, r1_j])
                    gba_d = 0.5 * (g_dn[r0_i, r0_j] - g_dn[r0_i, r1_j] + g_dn[r1_i, r0_j] - g_dn[r1_i, r1_j])
                    if g_ud is not None and g_du is not None:
                        gb_ud = 0.5 * (g_ud[r0_i, r0_j] + g_ud[r0_i, r1_j] + g_ud[r1_i, r0_j] + g_ud[r1_i, r1_j])
                        gb_du = 0.5 * (g_du[r0_i, r0_j] + g_du[r0_i, r1_j] + g_du[r1_i, r0_j] + g_du[r1_i, r1_j])
                        ga_ud = 0.5 * (g_ud[r0_i, r0_j] - g_ud[r0_i, r1_j] - g_ud[r1_i, r0_j] + g_ud[r1_i, r1_j])
                        ga_du = 0.5 * (g_du[r0_i, r0_j] - g_du[r0_i, r1_j] - g_du[r1_i, r0_j] + g_du[r1_i, r1_j])
                        gba_ud = 0.5 * (g_ud[r0_i, r0_j] - g_ud[r0_i, r1_j] + g_ud[r1_i, r0_j] - g_ud[r1_i, r1_j])
                        gba_du = 0.5 * (g_du[r0_i, r0_j] - g_du[r0_i, r1_j] + g_du[r1_i, r0_j] - g_du[r1_i, r1_j])
                    else:
                        gb_ud = gb_du = ga_ud = ga_du = gba_ud = gba_du = 0.0

                    p_bb_conn += 0.5 * raw_perp - (gb_u * gb_d - gb_ud * gb_du)
                    p_aa_conn += 0.5 * raw_perp - (ga_u * ga_d - ga_ud * ga_du)
                    p_ba_conn += -0.5 * raw_perp - (gba_u * gba_d - gba_ud * gba_du)
            norm_r = float(n_vr)
            p_bb_conn /= norm_r
            p_aa_conn /= norm_r
            p_ba_conn /= norm_r

        # Layer-resolved densities & Trilayer OP/IP self-doping diagnostics
        layer_densities, trilayer_diag = self._density_of_layers(np.diag(g_up) + np.diag(g_dn))

        return {
            "pair_intralayer_bond_matrix_raw": ib_raw.tolist(),
            "pair_intralayer_bond_matrix_conn": ib_conn.tolist(),
            "pair_intralayer_disjoint_mean": float(np.mean(disjoint_vals)) if disjoint_vals else 0.0,
            "pair_intralayer_parallel_disjoint_mean": par_mean,
            "pair_intralayer_perp_disjoint_mean": perp_mean,
            "pair_dwave_minus_sext_score": d_wave_score,
            "d_wave_sign_reversal": bool(len(par_vals) > 0 and len(perp_vals) > 0 and par_mean > 0.0 and perp_mean < 0.0),
            "pair_interlayer_rung_matrix_raw": vr_raw.tolist(),
            "pair_interlayer_rung_matrix_conn": vr_conn.tolist(),
            "pair_interlayer_nonlocal_nn_mean": vr_nn_mean,
            "pair_interlayer_nonlocal_all_mean": float(np.mean(vr_nonlocal_all)) if vr_nonlocal_all else 0.0,
            "pair_interband_BB_conn": float(p_bb_conn),
            "pair_interband_AA_conn": float(p_aa_conn),
            "pair_interband_BA_conn": float(p_ba_conn),
            "spm_interband_sign_reversal": bool(lattice.n_layers == 2 and p_ba_conn < -1.0e-6 and vr_nn_mean > 1.0e-6),
            "layer_densities": layer_densities,
            **trilayer_diag,
        }

    # ------------------------------------------------------------------
    # Solver 1: Exact Canonical `(N_up, N_down)` Lanczos ED
    # ------------------------------------------------------------------
    def _pack_cpp_args(self) -> Dict[str, Any]:
        hb = np.asarray([[u, v] for u, v, _ in self.hop_bonds], dtype=np.int32).reshape(-1, 2)
        ht = np.asarray([val for _, _, val in self.hop_bonds], dtype=np.float64)
        eb = np.asarray([[u, v] for u, v, _ in self.exchange_bonds], dtype=np.int32).reshape(-1, 2)
        ej = np.asarray([val for _, _, val in self.exchange_bonds], dtype=np.float64)
        db = np.asarray([[u, v] for u, v, _ in self.density_bonds], dtype=np.int32).reshape(-1, 2)
        dv = np.asarray([val for _, _, val in self.density_bonds], dtype=np.float64)
        tb = np.asarray([[i, j, k] for i, j, k, _ in self.three_site_triples], dtype=np.int32).reshape(-1, 3)
        tg = np.asarray([g for _, _, _, g in self.three_site_triples], dtype=np.float64)
        return {
            "n_sites": int(self.n_sites),
            "hop_bonds": hb,
            "hop_amps": ht,
            "exch_bonds": eb,
            "exch_amps": ej,
            "dens_bonds": db,
            "dens_amps": dv,
            "alpha_nn": float(self.alpha_nn),
            "three_triples": tb,
            "three_amps": tg,
            "site_potentials": np.asarray(self.site_potentials, dtype=np.float64),
            "site_hz": np.asarray(self.site_hz, dtype=np.float64),
        }

    def exact_sector_ed(
        self,
        *,
        compute_gap: bool = True,
        compute_spin_gap: bool = True,
        compute_pairing: bool = True,
        max_iter: int = 200,
        tol: float = 1.0e-11,
        seed: int = 42,
        use_cpp: bool = True,
    ) -> Dict[str, Any]:
        """
        Solves the canonical `(n_up, n_down)` no-double-occupancy sector via combinadic-factored
        `(D_occ, D_spin)` real-symmetric Lanczos ED.
        """
        self._refuse_dm("TJLatticeModel.exact_sector_ed")
        from .lab import SolverRefusalError
        from .multilayer_hubbard import _reorth_real_lanczos

        if not self.u1_conserved:
            raise SolverRefusalError(
                "TJLatticeModel.exact_sector_ed requires conserved (N_up, N_down) (hx == 0); "
                "use run_dmrg / solver='mps' when transverse field hx != 0.",
                {"reason": "broken_u1_sz", "hx": self.hx},
            )

        t0 = time.perf_counter()
        can_cpp = bool(use_cpp and HAS_TJ_CPP)
        max_dim = self.MAX_SECTOR_ED_DIM_CPP if can_cpp else self.MAX_SECTOR_ED_DIM_PY
        if self.sector_dimension > max_dim:
            raise SolverRefusalError(
                f"TJLatticeModel sector dimension {self.sector_dimension:,d} exceeds limit {max_dim:,d}; "
                f"use run_dmrg / solver='mps'.",
                {"reason": "sector_dimension_exceeded", "sector_dimension": self.sector_dimension, "max_dim": max_dim},
            )

        backend_used = "python_numpy"
        if can_cpp:
            backend_used = "cpp20_kamestm"
            cargs = self._pack_cpp_args()
            in_bonds = self.intralayer_nn_bonds()
            v_rungs = self.interlayer_vertical_rungs()
            cand_bonds: List[Tuple[int, int]] = []
            bond_to_cid: Dict[Tuple[int, int], int] = {}
            for a, b, *_ in in_bonds:
                key = (a, b) if a < b else (b, a)
                if key not in bond_to_cid:
                    bond_to_cid[key] = len(cand_bonds)
                    cand_bonds.append(key)
            for a, b, *_ in v_rungs:
                key = (a, b) if a < b else (b, a)
                if key not in bond_to_cid:
                    bond_to_cid[key] = len(cand_bonds)
                    cand_bonds.append(key)
            pair_arr = np.asarray(cand_bonds, dtype=np.int32).reshape(-1, 2)

            cpp_res = _cpp.solve_tj_lanczos_ed_cpp(
                cargs["n_sites"],
                int(self.n_up),
                int(self.n_down),
                cargs["hop_bonds"],
                cargs["hop_amps"],
                cargs["exch_bonds"],
                cargs["exch_amps"],
                cargs["dens_bonds"],
                cargs["dens_amps"],
                cargs["alpha_nn"],
                cargs["three_triples"],
                cargs["three_amps"],
                cargs["site_potentials"],
                cargs["site_hz"],
                pair_arr if compute_pairing else np.zeros((0, 2), dtype=np.int32),
                bool(compute_gap),
                int(max_iter),
                float(tol),
                int(seed),
            )
            e0 = float(cpp_res["energy"])
            e_var = float(cpp_res["energy_variance"])
            intra_gap = float(cpp_res["intra_gap"]) if bool(cpp_res["has_intra_gap"]) else None
            iters_used = int(cpp_res["lanczos_iters"])

            g_up = np.asarray(cpp_res["one_rdm_up"], dtype=np.float64)
            g_dn = np.asarray(cpp_res["one_rdm_dn"], dtype=np.float64)
            site_density = np.asarray(cpp_res["site_density"], dtype=np.float64)
            site_hole = 1.0 - site_density
            hole_corr = np.asarray(cpp_res["hole_corr_matrix"], dtype=np.float64)
            obs: Dict[str, Any] = {
                "site_density": site_density.tolist(),
                "site_hole_density": site_hole.tolist(),
                "site_sz": np.asarray(cpp_res["site_sz"], dtype=np.float64).tolist(),
                "site_double_occupancy": [0.0] * self.n_sites,
                "double_occupancy_mean": 0.0,
                "spin_zz_matrix": np.asarray(cpp_res["spin_zz_matrix"], dtype=np.float64).tolist(),
                "spin_corr_matrix": np.asarray(cpp_res["spin_corr_matrix"], dtype=np.float64).tolist(),
                "hole_corr_matrix": hole_corr.tolist(),
                "hole_corr_connected_matrix": (hole_corr - np.outer(site_hole, site_hole)).tolist(),
                "one_rdm_up": g_up.tolist(),
                "one_rdm_dn": g_dn.tolist(),
                "half_cut_entropy": float(cpp_res["half_cut_entropy"]),
            }
            if compute_pairing:
                gram_raw = np.asarray(cpp_res["pair_gram_raw"], dtype=np.float64)

                def _wick_s(a: int, b: int, c: int, d: int) -> float:
                    return 0.5 * (
                        g_up[a, c] * g_dn[b, d]
                        + g_up[a, d] * g_dn[b, c]
                        + g_up[b, c] * g_dn[a, d]
                        + g_up[b, d] * g_dn[a, c]
                    )

                n_ib = len(in_bonds)
                ib_raw = np.zeros((n_ib, n_ib), dtype=np.float64)
                ib_conn = np.zeros((n_ib, n_ib), dtype=np.float64)
                for i in range(n_ib):
                    sa, sb, *_ = in_bonds[i]
                    ci = bond_to_cid[(sa, sb) if sa < sb else (sb, sa)]
                    for j in range(i, n_ib):
                        sc, sd, *_ = in_bonds[j]
                        cj = bond_to_cid[(sc, sd) if sc < sd else (sd, sc)]
                        rv = float(gram_raw[ci, cj]) if gram_raw.size > 0 else 0.0
                        ib_raw[i, j] = ib_raw[j, i] = rv
                        ib_conn[i, j] = ib_conn[j, i] = rv - _wick_s(sa, sb, sc, sd)

                n_vr = len(v_rungs)
                vr_raw = np.zeros((n_vr, n_vr), dtype=np.float64)
                vr_conn = np.zeros((n_vr, n_vr), dtype=np.float64)
                for i in range(n_vr):
                    sa, sb, *_ = v_rungs[i]
                    ci = bond_to_cid[(sa, sb) if sa < sb else (sb, sa)]
                    for j in range(i, n_vr):
                        sc, sd, *_ = v_rungs[j]
                        cj = bond_to_cid[(sc, sd) if sc < sd else (sd, sc)]
                        rv = float(gram_raw[ci, cj]) if gram_raw.size > 0 else 0.0
                        vr_raw[i, j] = vr_raw[j, i] = rv
                        vr_conn[i, j] = vr_conn[j, i] = rv - _wick_s(sa, sb, sc, sd)

                obs.update(self._summarize_pairing_matrices(in_bonds, ib_raw, ib_conn, v_rungs, vr_raw, vr_conn, g_up, g_dn))
        else:
            ops0 = self._build_sector_operator_py(self.n_up, self.n_down)
            evals, evecs, iters_used = _reorth_real_lanczos(
                ops0["matvec"],
                ops0["dim"],
                num_eigs=2 if compute_gap else 1,
                max_iter=max_iter,
                tol=tol,
                seed=seed,
            )
            e0 = float(evals[0])
            psi0 = evecs[0]
            h_psi0 = ops0["matvec"](psi0)
            e_var = max(0.0, float(np.dot(h_psi0, h_psi0) - e0 * e0))
            intra_gap = float(max(0.0, evals[1] - e0)) if (compute_gap and len(evals) >= 2) else None
            obs = self._evaluate_wavefunction_observables_py(ops0, psi0, compute_pairing=compute_pairing)

        # Optional inter-sector triplet spin gap E_0(n_up + 1, n_down - 1) - E_0(n_up, n_down)
        spin_gap: float | None = None
        if (
            compute_spin_gap
            and not np.any(np.abs(self.site_hz) > 1.0e-14)
            and self.n_up == self.n_down
            and self.n_down >= 1
            and (self.n_elec <= self.n_sites)
        ):
            dim_sp = self.occ_dimension * math.comb(self.n_elec, self.n_up + 1)
            if dim_sp > 0 and dim_sp <= max_dim:
                if can_cpp:
                    cargs = self._pack_cpp_args()
                    sp_res = _cpp.solve_tj_lanczos_ed_cpp(
                        cargs["n_sites"],
                        int(self.n_up + 1),
                        int(self.n_down - 1),
                        cargs["hop_bonds"],
                        cargs["hop_amps"],
                        cargs["exch_bonds"],
                        cargs["exch_amps"],
                        cargs["dens_bonds"],
                        cargs["dens_amps"],
                        cargs["alpha_nn"],
                        cargs["three_triples"],
                        cargs["three_amps"],
                        cargs["site_potentials"],
                        cargs["site_hz"],
                        np.zeros((0, 2), dtype=np.int32),
                        False,
                        int(max_iter),
                        float(tol),
                        int(seed + 19),
                    )
                    spin_gap = float(sp_res["energy"]) - e0
                else:
                    ops_sp = self._build_sector_operator_py(self.n_up + 1, self.n_down - 1)
                    ev_sp, _, _ = _reorth_real_lanczos(
                        ops_sp["matvec"], ops_sp["dim"], num_eigs=1, max_iter=max_iter, tol=tol, seed=seed + 19
                    )
                    spin_gap = float(ev_sp[0]) - e0

        return self._finalize_result_dict(
            obs,
            method="ed",
            backend_used=backend_used,
            energy=e0,
            energy_variance=e_var,
            intra_gap=intra_gap,
            spin_gap=spin_gap,
            lanczos_iters=iters_used,
            elapsed_s=time.perf_counter() - t0,
        )

    # ------------------------------------------------------------------
    # Solver 2: Graded Jordan-Wigner `d = 3` FSA-MPO 2-Site DMRG / MPS
    # ------------------------------------------------------------------
    def _build_multi_config_initial_mps_real(
        self,
        rng: np.random.Generator,
        chi_max: int,
        n_configs: int = 8,
    ) -> List[np.ndarray]:
        """
        Builds a right-canonicalized real MPS of shape `(chi_L, 3, chi_R)` initialized as an
        equal-norm superposition of `n_configs` distinct `(n_up, n_down)` product configurations
        (delocalized holes + alternating antiferromagnetic spins). Where no hopping connects two groups of
        sites, these configurations need not hold the distribution of the electrons in the ground state:
        `run_dmrg` then adds the start state of `_start_state_between_groups`.
        """
        ns = self.n_sites
        m_cfg = max(1, min(int(n_configs), max(2, int(chi_max))))
        configs: List[List[int]] = []

        # Config 0: holes spaced evenly across the lattice, alternating up/down spins on occupied sites
        hole_pos0 = set(
            np.linspace(0, ns - 1, self.n_holes, dtype=int).tolist() if self.n_holes > 0 else []
        )
        while len(hole_pos0) < self.n_holes:
            for s in range(ns):
                if s not in hole_pos0:
                    hole_pos0.add(s)
                    if len(hole_pos0) == self.n_holes:
                        break
        cfg0 = [0] * ns
        u_rem, d_rem = self.n_up, self.n_down
        turn_up = True
        for s in range(ns):
            if s in hole_pos0:
                cfg0[s] = 0
            elif (turn_up and u_rem > 0) or d_rem == 0:
                cfg0[s] = 1
                u_rem -= 1
                turn_up = False
            else:
                cfg0[s] = 2
                d_rem -= 1
                turn_up = True
        configs.append(cfg0)

        base_pool = [0] * self.n_holes + [1] * self.n_up + [2] * self.n_down
        for ci in range(m_cfg - 1):
            if self.u1_conserved:
                perm = base_pool.copy()
            else:
                nu_c = ci % (self.n_elec + 1)
                perm = [0] * self.n_holes + [1] * nu_c + [2] * (self.n_elec - nu_c)
            rng.shuffle(perm)
            configs.append(perm)

        k_sum = len(configs)
        weights = rng.uniform(0.5, 1.0, size=k_sum)
        weights /= np.linalg.norm(weights)

        mps: List[np.ndarray] = []
        for s in range(ns):
            dl = 1 if s == 0 else k_sum
            dr = 1 if s == ns - 1 else k_sum
            a = np.zeros((dl, 3, dr), dtype=np.float64)
            for c_i, cfg in enumerate(configs):
                st = cfg[s]
                if s == 0 and s == ns - 1:
                    a[0, st, 0] += float(weights[c_i])
                elif s == 0:
                    a[0, st, c_i] = float(weights[c_i])
                elif s == ns - 1:
                    a[c_i, st, 0] = 1.0
                else:
                    a[c_i, st, c_i] = 1.0
            mps.append(a)

        # Right-canonicalize + compress via QR/SVD
        for k in range(ns - 1, 0, -1):
            cl, _, cr = mps[k].shape
            mat = mps[k].reshape(cl, 3 * cr)
            u, sv, vh = safe_svd(mat)
            keep = max(1, int(np.sum(sv > 1.0e-13)))
            keep = min(keep, int(chi_max))
            mps[k] = vh[:keep, :].reshape(keep, 3, cr)
            mps[k - 1] = np.tensordot(mps[k - 1], u[:, :keep] * sv[None, :keep], axes=([2], [0]))
        nrm = float(np.linalg.norm(mps[0]))
        if nrm > 0.0:
            mps[0] /= nrm
        return mps

    def charge_components(self) -> List[List[int]]:
        """
        Groups of sites connected by hopping; the electron number of each group is conserved. Without holes no electron can move: then the groups that
        the exchange connects, which conserve their spin.
        """
        bonds = self.hop_bonds if self.n_up + self.n_down < self.n_sites else self.exchange_bonds
        return connected_groups(self.n_sites, [bond[:2] for bond in bonds])

    def _start_state_between_groups(
        self, start: List[np.ndarray], solve: Callable[..., Tuple[Any, ...]], penalty_weight: float, scale: float
    ) -> List[np.ndarray]:
        """
        A start state for groups of sites that exchange no electrons, and that also keep their spin where no exchange connects them: the sweeps cannot
        change the share of a group. Short runs with a weak extra hopping and exchange between neighbouring groups, which is taken down to zero.
        """
        model = copy.copy(self)
        links = links_between_groups(self.charge_components())
        for x in EXTRA_HOPPING:
            extra = [(i, j, x * scale) for i, j in links]
            model.hop_bonds, model.exchange_bonds = [*self.hop_bonds, *extra], [*self.exchange_bonds, *extra]
            mpo = model.build_mpo(penalty_weight=penalty_weight, real_dtype=True)
            stm_check_stopped()
            with start_state_run():
                start = solve(mpo, mpo, [start], 3, False)[0]
        return start

    def run_dmrg(
        self,
        *,
        chi_max: int = 48,
        n_sweeps: int = 10,
        n_trials: int = 2,
        penalty_weight: float | None = None,
        mixer_noise: float = 1.0e-3,
        compute_variance: bool = True,
        compute_pairing: bool = True,
        seed: int = 42,
        use_cpp: bool = True,
    ) -> Dict[str, Any]:
        """
        Solves `TJLatticeModel` via 2-site `d = 3` graded Jordan-Wigner FSA-MPO DMRG (`solver="mps"`),
        enforcing `(N_tot, 2*Sz)` conservation when `hx == 0` via 2-channel quadratic penalty +
        White density-matrix subspace mixing, and certifying `<H_phys^2> - <H_phys>^2` on the
        unpenalized physical MPO.
        """
        self._refuse_dm("TJLatticeModel.run_dmrg")
        t0 = time.perf_counter()
        max_hop = max((abs(v) for _, _, v in self.hop_bonds), default=0.0)
        max_exch = max((abs(v) for _, _, v in self.exchange_bonds), default=0.0)
        max_dens = max((abs(v) for _, _, v in self.density_bonds), default=0.0)
        max_pot = float(np.max(np.abs(self.site_potentials))) if self.n_sites > 0 else 0.0
        max_hz = float(np.max(np.abs(self.site_hz))) if self.n_sites > 0 else 0.0
        e_scale = max(1.0e-9, max_hop, max_exch, max_dens, max_pot, max_hz, abs(self.hx))
        if penalty_weight is None:
            lam = 8.0 * e_scale
        else:
            lam = float(penalty_weight)

        mpo_phys = self.build_mpo(penalty_weight=0.0, real_dtype=True)
        mpo_opt = self.build_mpo(penalty_weight=lam, real_dtype=True) if lam > 1.0e-15 else mpo_phys

        rng = np.random.default_rng(int(seed))
        nt = max(1, int(n_trials))
        init_mps_list = [
            self._build_multi_config_initial_mps_real(rng, chi_max=int(chi_max), n_configs=min(10, max(4, int(chi_max))))
            for _ in range(nt)
        ]

        can_cpp = bool(use_cpp and HAS_TJ_DMRG_CPP)
        backend_used = "cpp20_kamestm" if can_cpp else "python_numpy"

        def solve(opt: LocalOperatorMPO, phys: LocalOperatorMPO, starts: List[List[np.ndarray]], sweeps: int, variance: bool) -> Tuple[Any, ...]:
            """The best state of the runs from `starts`, its energy and variance, the energies of its sweeps and the largest bond dimension."""
            if not can_cpp:
                return self._run_dmrg_py(
                    opt, phys, starts, chi_max=int(chi_max), n_sweeps=sweeps, mixer_noise=float(mixer_noise), compute_variance=variance
                )
            out = _cpp.run_real_fsa_dmrg_cpp(
                [np.ascontiguousarray(w, dtype=np.float64) for w in opt.tensors],
                [np.ascontiguousarray(w, dtype=np.float64) for w in phys.tensors],
                [[np.ascontiguousarray(a, dtype=np.float64) for a in mps0] for mps0 in starts],
                int(chi_max),
                sweeps,
                float(mixer_noise),
                variance,
                int(seed),
            )
            return (
                [np.asarray(a, dtype=np.float64) for a in out["mps_tensors"]],
                float(out["energy"]),
                float(out["energy_variance"]) if variance else None,
                np.asarray(out["sweep_energies"], dtype=np.float64).tolist(),
                int(out["max_bond_dim_used"]),
            )

        if len(self.charge_components()) > 1:
            init_mps_list.append(self._start_state_between_groups(init_mps_list[0], solve, lam, e_scale))
        best_mps, e_phys, e_var, sweep_energies, max_chi_used = solve(mpo_opt, mpo_phys, init_mps_list, int(n_sweeps), bool(compute_variance))

        obs = self._evaluate_mps_observables_real(best_mps, compute_pairing=compute_pairing)
        obs["sweep_energies"] = sweep_energies
        obs["max_bond_dim_used"] = int(max_chi_used)
        obs["chi_max"] = int(chi_max)
        obs["mpo_max_bond_dim"] = int(mpo_phys.max_bond_dim)

        n_meas = float(np.sum(obs["site_density"]))
        sz2_meas = 2.0 * float(np.sum(obs["site_sz"]))
        obs["measured_n_elec"] = n_meas
        obs["measured_two_sz"] = sz2_meas
        obs["charge_sector_leakage"] = abs(n_meas - float(self.n_elec))
        obs["spin_sector_leakage"] = abs(sz2_meas - float(self.n_up - self.n_down)) if self.u1_conserved else 0.0

        return self._finalize_result_dict(
            obs,
            method="mps",
            backend_used=backend_used,
            energy=e_phys,
            energy_variance=e_var,
            intra_gap=None,
            spin_gap=None,
            lanczos_iters=int(n_sweeps),
            elapsed_s=time.perf_counter() - t0,
        )

    def _run_dmrg_py(
        self,
        mpo_opt: LocalOperatorMPO,
        mpo_phys: LocalOperatorMPO,
        init_mps_list: Sequence[List[np.ndarray]],
        *,
        chi_max: int,
        n_sweeps: int,
        mixer_noise: float,
        compute_variance: bool,
    ) -> Tuple[List[np.ndarray], float, float, List[float], int]:
        ns = self.n_sites
        w_opt = [np.real(w).astype(np.float64) for w in mpo_opt.tensors]

        # Pre-extract sparse non-zero `(u_l, u_r, s_out, s_in, val)` entries for fast pure-Python FSA contractions
        w_sparse: List[List[Tuple[int, int, int, int, float]]] = []
        for wk in w_opt:
            ul_arr, so_arr, si_arr, ur_arr = np.nonzero(np.abs(wk) > 1.0e-15)
            w_sparse.append(
                [
                    (int(ul), int(ur), int(so), int(si), float(wk[ul, so, si, ur]))
                    for ul, so, si, ur in zip(ul_arr, so_arr, si_arr, ur_arr)
                ]
            )

        merged_2site: List[List[Tuple[int, int, int, int, float]]] = []
        for b in range(ns - 1):
            by_um: Dict[int, List[Tuple[int, int, int, float]]] = {}
            for ul2, ur2, so2, si2, v2 in w_sparse[b + 1]:
                by_um.setdefault(ul2, []).append((ur2, so2, si2, v2))
            acc2: Dict[Tuple[int, int, int, int], float] = {}
            for ul1, um1, so1, si1, v1 in w_sparse[b]:
                for ur2, so2, si2, v2 in by_um.get(um1, ()):
                    vv = v1 * v2
                    if abs(vv) > 1.0e-15:
                        key2 = (ul1, ur2, so1 * 3 + so2, si1 * 3 + si2)
                        acc2[key2] = acc2.get(key2, 0.0) + vv
            merged_2site.append([(k[0], k[1], k[2], k[3], val) for k, val in acc2.items() if abs(val) > 1.0e-15])

        def _push_left(l_env: np.ndarray, a_k: np.ndarray, k_site: int) -> np.ndarray:
            cr = a_k.shape[2]
            nxt = np.zeros((w_opt[k_site].shape[3], cr, cr), dtype=np.float64)
            for ul, ur, so, si, val in w_sparse[k_site]:
                le = l_env[ul]
                if float(np.sum(le * le)) <= 1.0e-30:
                    continue
                nxt[ur] += val * (a_k[:, so, :].T @ le @ a_k[:, si, :])
            return nxt

        def _push_right(r_env: np.ndarray, b_k: np.ndarray, k_site: int) -> np.ndarray:
            cl = b_k.shape[0]
            nxt = np.zeros((w_opt[k_site].shape[0], cl, cl), dtype=np.float64)
            for ul, ur, so, si, val in w_sparse[k_site]:
                re = r_env[ur]
                if float(np.sum(re * re)) <= 1.0e-30:
                    continue
                nxt[ul] += val * (b_k[:, so, :] @ re @ b_k[:, si, :].T)
            return nxt

        def _two_site_eig(l_env: np.ndarray, b_idx: int, r_env: np.ndarray, th0: np.ndarray) -> np.ndarray:
            cl, _, _, cr = th0.shape
            dim2 = cl * 9 * cr
            terms_b = merged_2site[b_idx]

            def _mv(v_flat: np.ndarray) -> np.ndarray:
                th = v_flat.reshape(cl, 9, cr)
                out_th = np.zeros((cl, 9, cr), dtype=np.float64)
                for ul, ur, pout, pin, val in terms_b:
                    out_th[:, pout, :] += val * (l_env[ul] @ th[:, pin, :] @ r_env[ur].T)
                return out_th.reshape(-1)

            if dim2 <= 36:
                eye = np.eye(dim2, dtype=np.float64)
                hd = np.column_stack([_mv(eye[:, i]) for i in range(dim2)])
                hd = 0.5 * (hd + hd.T)
                _, vecs = np.linalg.eigh(hd)
                return vecs[:, 0].reshape(cl, 3, 3, cr)

            v0 = th0.reshape(-1).copy()
            nrm = float(np.linalg.norm(v0))
            v0 = (v0 / nrm) if nrm > 1.0e-14 else (np.ones(dim2, dtype=np.float64) / math.sqrt(dim2))
            m_k = min(28, dim2)
            V = np.empty((m_k, dim2), dtype=np.float64)
            al = np.zeros(m_k, dtype=np.float64)
            be = np.zeros(m_k, dtype=np.float64)
            V[0] = v0
            k_act = m_k
            for j in range(m_k):
                w = _mv(V[j])
                if j > 0:
                    w -= be[j - 1] * V[j - 1]
                aj = float(np.dot(V[j], w))
                al[j] = aj
                w -= aj * V[j]
                ov = V[: j + 1] @ w
                w -= ov @ V[: j + 1]
                bj = float(np.linalg.norm(w))
                if bj < 1.0e-12 or j == m_k - 1:
                    k_act = j + 1
                    break
                be[j] = bj
                V[j + 1] = w / bj
            tsub = np.diag(al[:k_act])
            if k_act > 1:
                idx = np.arange(k_act - 1)
                tsub[idx, idx + 1] = be[: k_act - 1]
                tsub[idx + 1, idx] = be[: k_act - 1]
            _, tv = np.linalg.eigh(tsub)
            out_v = tv[:, 0] @ V[:k_act]
            out_v /= max(1.0e-30, float(np.linalg.norm(out_v)))
            return out_v.reshape(cl, 3, 3, cr)

        def _split_with_mixer(
            th4: np.ndarray,
            env_mix: np.ndarray,
            k_site: int,
            *,
            go_right: bool,
            mix_amp: float,
        ) -> Tuple[np.ndarray, np.ndarray]:
            cl, _, _, cr = th4.shape
            mat = th4.reshape(cl * 3, 3 * cr)
            if mix_amp <= 1.0e-15:
                u, sv, vh = safe_svd(mat)
                keep = min(int(chi_max), len(sv), max(1, int(np.sum(sv > 1.0e-13))))
                sv_k = sv[:keep]
                sv_k /= max(1.0e-30, float(np.linalg.norm(sv_k)))
                if go_right:
                    return u[:, :keep].reshape(cl, 3, keep), (sv_k[:, None] * vh[:keep, :]).reshape(keep, 3, cr)
                return (u[:, :keep] * sv_k[None, :]).reshape(cl, 3, keep), vh[:keep, :].reshape(keep, 3, cr)

            w_site = w_opt[k_site]
            if go_right:
                rho = mat @ mat.T
                p_ch = np.zeros((w_site.shape[3], cl, 3, 3 * cr), dtype=np.float64)
                th_s = th4.reshape(cl, 3, 3 * cr)
                for ul, ur, so, si, val in w_sparse[k_site]:
                    le = env_mix[ul]
                    if float(np.sum(le * le)) <= 1.0e-30:
                        continue
                    p_ch[ur, :, so, :] += val * (le @ th_s[:, si, :])
                p_ch_flat = p_ch.reshape(w_site.shape[3], cl * 3, 3 * cr)
                for vr in range(p_ch_flat.shape[0]):
                    pv = p_ch_flat[vr]
                    n2 = float(np.sum(pv * pv))
                    if n2 > 1.0e-24:
                        rho += (mix_amp / p_ch_flat.shape[0]) * (pv @ pv.T) / n2
                rho = 0.5 * (rho + rho.T)
                ew, ev = np.linalg.eigh(rho)
                order = np.argsort(ew)[::-1]
                ew = ew[order]
                ev = ev[:, order]
                keep = min(int(chi_max), ev.shape[1], max(1, int(np.sum(ew > 1.0e-15))))
                u_keep = ev[:, :keep]
                b_right = u_keep.T @ mat
                nrm = float(np.linalg.norm(b_right))
                if nrm > 0.0:
                    b_right /= nrm
                return u_keep.reshape(cl, 3, keep), b_right.reshape(keep, 3, cr)
            else:
                rho = mat.T @ mat
                p_ch = np.zeros((w_site.shape[0], cl * 3, 3, cr), dtype=np.float64)
                th_s = th4.reshape(cl * 3, 3, cr)
                for ul, ur, so, si, val in w_sparse[k_site]:
                    re = env_mix[ur]
                    if float(np.sum(re * re)) <= 1.0e-30:
                        continue
                    p_ch[ul, :, so, :] += val * (th_s[:, si, :] @ re.T)
                p_ch_flat = p_ch.reshape(w_site.shape[0], cl * 3, 3 * cr)
                for ul in range(p_ch_flat.shape[0]):
                    pv = p_ch_flat[ul]
                    n2 = float(np.sum(pv * pv))
                    if n2 > 1.0e-24:
                        rho += (mix_amp / p_ch_flat.shape[0]) * (pv.T @ pv) / n2
                rho = 0.5 * (rho + rho.T)
                ew, ev = np.linalg.eigh(rho)
                order = np.argsort(ew)[::-1]
                ew = ew[order]
                ev = ev[:, order]
                keep = min(int(chi_max), ev.shape[1], max(1, int(np.sum(ew > 1.0e-15))))
                vh_keep = ev[:, :keep].T
                a_left = mat @ vh_keep.T
                nrm = float(np.linalg.norm(a_left))
                if nrm > 0.0:
                    a_left /= nrm
                return a_left.reshape(cl, 3, keep), vh_keep.reshape(keep, 3, cr)

        best_e_opt = float("inf")
        best_mps: List[np.ndarray] = []
        best_sweeps: List[float] = []

        for t_idx, mps_init in enumerate(init_mps_list):
            mps = [a.copy() for a in mps_init]
            r_envs: List[np.ndarray] = [np.ones((1, 1, 1), dtype=np.float64) for _ in range(ns + 1)]
            for k in range(ns - 1, 0, -1):
                r_envs[k] = _push_right(r_envs[k + 1], mps[k], k)
            l_envs: List[np.ndarray] = [np.ones((1, 1, 1), dtype=np.float64) for _ in range(ns + 1)]

            sw_hist: List[float] = []
            n_sw = max(2, int(n_sweeps))
            for sw in range(n_sw):
                stm_check_stopped()
                # Decay White mixer smoothly to 0 over the first 60% of sweeps; final sweeps are pure 2-site DMRG!
                mix_cur = (
                    float(mixer_noise) * (0.2 ** sw)
                    if (sw < max(1, (3 * n_sw) // 5))
                    else 0.0
                )
                for b in range(ns - 1):
                    th0 = np.tensordot(mps[b], mps[b + 1], axes=([2], [0]))
                    th_opt = _two_site_eig(l_envs[b], b, r_envs[b + 2], th0)
                    al, br = _split_with_mixer(th_opt, l_envs[b], b, go_right=True, mix_amp=mix_cur)
                    mps[b], mps[b + 1] = al, br
                    l_envs[b + 1] = _push_left(l_envs[b], mps[b], b)

                for b in range(ns - 2, -1, -1):
                    th0 = np.tensordot(mps[b], mps[b + 1], axes=([2], [0]))
                    th_opt = _two_site_eig(l_envs[b], b, r_envs[b + 2], th0)
                    al, br = _split_with_mixer(th_opt, r_envs[b + 2], b + 1, go_right=False, mix_amp=mix_cur)
                    mps[b], mps[b + 1] = al, br
                    r_envs[b + 1] = _push_right(r_envs[b + 2], mps[b + 1], b + 1)

                r_envs[0] = _push_right(r_envs[1], mps[0], 0)
                e_sw = float(r_envs[0][0, 0, 0])
                sw_hist.append(e_sw)
                max_chi_now = max((int(mps[k].shape[2]) for k in range(ns - 1)), default=1)
                stm_publish_variational_sweep(
                    trial=t_idx,
                    n_trials=len(init_mps_list),
                    sweep=sw + 1,
                    n_sweeps=n_sw,
                    energies=sw_hist,
                    spins=ns,
                    bond_entropies=[],
                    max_bond_dim_used=max_chi_now,
                )

            if sw_hist[-1] < best_e_opt:
                best_e_opt = sw_hist[-1]
                best_mps = mps
                best_sweeps = sw_hist

        mps_c = [a.astype(np.complex128) for a in best_mps]
        e_phys = float(np.real(mpo_phys.expectation(mps_c)))
        e_var = 0.0
        if compute_variance:
            h2_phys = float(np.real(mpo_phys.expectation_squared(mps_c)))
            e_var = max(0.0, h2_phys - e_phys * e_phys)
        max_chi = max((int(best_mps[k].shape[2]) for k in range(ns - 1)), default=1)
        return best_mps, e_phys, e_var, best_sweeps, max_chi

    def _evaluate_mps_observables_real(
        self,
        mps_in: Sequence[np.ndarray],
        *,
        compute_pairing: bool = True,
    ) -> Dict[str, Any]:
        ns = self.n_sites
        sp = local_tj_space()
        mps = [np.asarray(a, dtype=np.float64) for a in mps_in]

        # First left-canonicalize 0..ns-2, then right-canonicalize ns-1..1 so the singular values
        # at mid_cut are the exact bipartite Schmidt spectrum (not trivial identity norms).
        mps_rc = [a.copy() for a in mps]
        for k in range(ns - 1):
            cl, _, cr = mps_rc[k].shape
            u, sv, vh = safe_svd(mps_rc[k].reshape(cl * 3, cr))
            keep = max(1, int(np.sum(sv > 1.0e-14)))
            mps_rc[k] = u[:, :keep].reshape(cl, 3, keep)
            mps_rc[k + 1] = np.tensordot(sv[:keep, None] * vh[:keep, :], mps_rc[k + 1], axes=([1], [0]))
        half_cut_entropy = 0.0
        mid_cut = ns // 2
        for k in range(ns - 1, 0, -1):
            cl, _, cr = mps_rc[k].shape
            u, sv, vh = safe_svd(mps_rc[k].reshape(cl, 3 * cr))
            keep = len(sv)
            mps_rc[k] = vh[:keep, :].reshape(keep, 3, cr)
            mps_rc[k - 1] = np.tensordot(mps_rc[k - 1], u[:, :keep] * sv[None, :keep], axes=([2], [0]))
            if k == mid_cut:
                nrm_sv = float(np.linalg.norm(sv))
                if nrm_sv > 0.0:
                    p = (sv / nrm_sv) ** 2
                    nz = p[p > 1.0e-16]
                    half_cut_entropy = max(0.0, float(-np.sum(nz * np.log(nz))))
        nrm0 = float(np.linalg.norm(mps_rc[0]))
        if nrm0 > 0.0:
            mps_rc[0] /= nrm0
        mps = mps_rc

        id3 = np.eye(3, dtype=np.float64)
        f3 = np.real(sp.op("F")).astype(np.float64)
        n3 = np.real(sp.op("n")).astype(np.float64)
        nh3 = np.real(sp.op("n_hole")).astype(np.float64)
        sz3 = np.real(sp.op("Sz")).astype(np.float64)
        sp3 = np.real(sp.op("Sp")).astype(np.float64)
        sm3 = np.real(sp.op("Sm")).astype(np.float64)
        cu = np.real(sp.op("c_up")).astype(np.float64)
        cdu = np.real(sp.op("cdag_up")).astype(np.float64)
        cd = np.real(sp.op("c_dn")).astype(np.float64)
        cdd = np.real(sp.op("cdag_dn")).astype(np.float64)

        # Precompute identity left/right overlap environments (`l_id[k]` after k sites, `r_id[k]` from k..ns-1)
        l_id: List[np.ndarray] = [np.ones((1, 1), dtype=np.float64) for _ in range(ns + 1)]
        for k in range(ns):
            l_id[k + 1] = np.einsum("bl,bsr,lsq->rq", l_id[k], mps[k], mps[k], optimize=True)
        r_id: List[np.ndarray] = [np.ones((1, 1), dtype=np.float64) for _ in range(ns + 1)]
        for k in range(ns - 1, -1, -1):
            r_id[k] = np.einsum("bsr,rq,lsq->bl", mps[k], r_id[k + 1], mps[k], optimize=True)

        def _step_op(env: np.ndarray, k: int, op_k: np.ndarray) -> np.ndarray:
            return np.einsum("bl,bsr,st,ltq->rq", env, mps[k], op_k, mps[k], optimize=True)

        def _eval_chain_ops(site_op_pairs: Sequence[Tuple[int, np.ndarray]], *, mid_parity_ranges: Sequence[Tuple[int, int]] = ()) -> float:
            # `site_op_pairs` has distinct site indices; builds full per-site operator list on `[min_s .. max_s]`
            op_dict: Dict[int, np.ndarray] = {}
            for s_idx, mat in site_op_pairs:
                op_dict[s_idx] = (op_dict[s_idx] @ mat) if s_idx in op_dict else mat.copy()
            s_lo = min(op_dict)
            s_hi = max(op_dict)
            for a_p, b_p in mid_parity_ranges:
                lo_p, hi_p = (a_p, b_p) if a_p < b_p else (b_p, a_p)
                s_lo = min(s_lo, lo_p)
                s_hi = max(s_hi, hi_p)
                for r in range(lo_p + 1, hi_p):
                    op_dict[r] = (f3 @ op_dict[r]) if r in op_dict else f3
            env = l_id[s_lo]
            for k in range(s_lo, s_hi + 1):
                env = _step_op(env, k, op_dict.get(k, id3))
            return float(np.sum(env * r_id[s_hi + 1]))

        site_density = np.zeros(ns, dtype=np.float64)
        site_sz = np.zeros(ns, dtype=np.float64)
        site_sp = np.zeros(ns, dtype=np.float64)
        site_sm = np.zeros(ns, dtype=np.float64)
        for k in range(ns):
            site_density[k] = _eval_chain_ops([(k, n3)])
            site_sz[k] = _eval_chain_ops([(k, sz3)])
            site_sp[k] = _eval_chain_ops([(k, sp3)])
            site_sm[k] = _eval_chain_ops([(k, sm3)])
        site_hole = 1.0 - site_density
        occ_u = 0.5 * site_density + site_sz
        occ_d = 0.5 * site_density - site_sz

        g_up = np.diag(occ_u.copy())
        g_dn = np.diag(occ_d.copy())
        g_ud = np.diag(site_sp.copy())
        g_du = np.diag(site_sm.copy())
        hole_corr = np.diag(site_hole.copy())
        spin_zz = np.diag(0.25 * site_density)
        spin_corr = np.diag(0.75 * site_density)

        # O(N^2) sweeping 2-point contractions for `G_up`, `G_dn`, `G_ud`, `G_du`, `hole_corr`, `spin_zz`, `spin_corr`
        for a in range(ns):
            env_nh = _step_op(l_id[a], a, nh3)
            env_sz = _step_op(l_id[a], a, sz3)
            env_sp = _step_op(l_id[a], a, sp3)
            env_sm = _step_op(l_id[a], a, sm3)
            env_cdu = _step_op(l_id[a], a, cdu)
            env_cdd = _step_op(l_id[a], a, cdd)
            for b in range(a + 1, ns):
                hv = float(np.sum(_step_op(env_nh, b, nh3) * r_id[b + 1]))
                zz = float(np.sum(_step_op(env_sz, b, sz3) * r_id[b + 1]))
                pm = float(np.sum(_step_op(env_sp, b, sm3) * r_id[b + 1]))
                mp = float(np.sum(_step_op(env_sm, b, sp3) * r_id[b + 1]))
                gu = float(np.sum(_step_op(env_cdu, b, cu) * r_id[b + 1]))
                gd = float(np.sum(_step_op(env_cdd, b, cd) * r_id[b + 1]))
                gud = float(np.sum(_step_op(env_cdu, b, cd) * r_id[b + 1]))
                gdu = float(np.sum(_step_op(env_cdd, b, cu) * r_id[b + 1]))

                hole_corr[a, b] = hole_corr[b, a] = hv
                spin_zz[a, b] = spin_zz[b, a] = zz
                spin_corr[a, b] = spin_corr[b, a] = zz + 0.5 * (pm + mp)
                g_up[a, b] = g_up[b, a] = gu
                g_dn[a, b] = g_dn[b, a] = gd
                g_ud[a, b] = gud
                g_du[b, a] = gud
                g_du[a, b] = gdu
                g_ud[b, a] = gdu

                if b + 1 < ns:
                    env_nh = _step_op(env_nh, b, id3)
                    env_sz = _step_op(env_sz, b, id3)
                    env_sp = _step_op(env_sp, b, id3)
                    env_sm = _step_op(env_sm, b, id3)
                    env_cdu = _step_op(env_cdu, b, f3)
                    env_cdd = _step_op(env_cdd, b, f3)

        out: Dict[str, Any] = {
            "site_density": site_density.tolist(),
            "site_hole_density": site_hole.tolist(),
            "site_sz": site_sz.tolist(),
            "site_double_occupancy": [0.0] * ns,
            "double_occupancy_mean": 0.0,
            "spin_zz_matrix": spin_zz.tolist(),
            "spin_corr_matrix": spin_corr.tolist(),
            "hole_corr_matrix": hole_corr.tolist(),
            "hole_corr_connected_matrix": (hole_corr - np.outer(site_hole, site_hole)).tolist(),
            "one_rdm_up": g_up.tolist(),
            "one_rdm_dn": g_dn.tolist(),
            "one_rdm_up_dn": g_ud.tolist(),
            "one_rdm_dn_up": g_du.tolist(),
            "half_cut_entropy": half_cut_entropy,
        }

        if compute_pairing:
            in_bonds = self.intralayer_nn_bonds()
            v_rungs = self.interlayer_vertical_rungs()

            # Apply `Delta_{ab}` (`a < b`) directly as a rank-2 MPO / two local contractions to `|mps>`
            # and compute exact MPS overlaps `<Phi_{ab} | Phi_{cd}>`!
            cand_bonds: List[Tuple[int, int]] = []
            bond_to_cid: Dict[Tuple[int, int], int] = {}
            for a, b, *_ in in_bonds:
                key = (a, b) if a < b else (b, a)
                if key not in bond_to_cid:
                    bond_to_cid[key] = len(cand_bonds)
                    cand_bonds.append(key)
            for a, b, *_ in v_rungs:
                key = (a, b) if a < b else (b, a)
                if key not in bond_to_cid:
                    bond_to_cid[key] = len(cand_bonds)
                    cand_bonds.append(key)

            def _apply_two_site_op_mps(a: int, b: int, op_a: np.ndarray, op_b: np.ndarray) -> List[np.ndarray]:
                out_m = [t.copy() for t in mps]
                out_m[a] = np.einsum("pq,lqr->lpr", op_a, out_m[a])
                for r in range(a + 1, b):
                    out_m[r] = np.einsum("pq,lqr->lpr", f3, out_m[r])
                out_m[b] = np.einsum("pq,lqr->lpr", op_b, out_m[b])
                return out_m

            def _mps_overlap(ma: Sequence[np.ndarray], mb: Sequence[np.ndarray]) -> float:
                env = np.ones((1, 1), dtype=np.float64)
                for k in range(ns):
                    env = np.einsum("bl,bsr,lsq->rq", env, ma[k], mb[k], optimize=True)
                return float(env[0, 0])

            # Represent `Delta_{ab}|mps> = (1/sqrt(2))(|psi^{(1)}_{ab}> - |psi^{(2)}_{ab}>)` without bond growth!
            pair_branches: List[Tuple[List[np.ndarray], List[np.ndarray]]] = []
            for a, b in cand_bonds:
                m1 = _apply_two_site_op_mps(a, b, cu, cd)
                m2 = _apply_two_site_op_mps(a, b, cd, cu)
                pair_branches.append((m1, m2))

            nc = len(cand_bonds)
            gram_raw = np.zeros((nc, nc), dtype=np.float64)
            for i in range(nc):
                m1_i, m2_i = pair_branches[i]
                for j in range(i, nc):
                    m1_j, m2_j = pair_branches[j]
                    val = 0.5 * (
                        _mps_overlap(m1_i, m1_j)
                        - _mps_overlap(m1_i, m2_j)
                        - _mps_overlap(m2_i, m1_j)
                        + _mps_overlap(m2_i, m2_j)
                    )
                    gram_raw[i, j] = gram_raw[j, i] = val

            def _wick_s(a: int, b: int, c: int, d: int) -> float:
                return 0.5 * (
                    g_up[a, c] * g_dn[b, d]
                    + g_up[a, d] * g_dn[b, c]
                    + g_up[b, c] * g_dn[a, d]
                    + g_up[b, d] * g_dn[a, c]
                    - g_ud[a, c] * g_du[b, d]
                    - g_ud[a, d] * g_du[b, c]
                    - g_ud[b, c] * g_du[a, d]
                    - g_ud[b, d] * g_du[a, c]
                )

            n_ib = len(in_bonds)
            ib_raw = np.zeros((n_ib, n_ib), dtype=np.float64)
            ib_conn = np.zeros((n_ib, n_ib), dtype=np.float64)
            for i in range(n_ib):
                sa, sb, *_ = in_bonds[i]
                ci = bond_to_cid[(sa, sb) if sa < sb else (sb, sa)]
                for j in range(i, n_ib):
                    sc, sd, *_ = in_bonds[j]
                    cj = bond_to_cid[(sc, sd) if sc < sd else (sd, sc)]
                    rv = float(gram_raw[ci, cj])
                    ib_raw[i, j] = ib_raw[j, i] = rv
                    ib_conn[i, j] = ib_conn[j, i] = rv - _wick_s(sa, sb, sc, sd)

            n_vr = len(v_rungs)
            vr_raw = np.zeros((n_vr, n_vr), dtype=np.float64)
            vr_conn = np.zeros((n_vr, n_vr), dtype=np.float64)
            for i in range(n_vr):
                sa, sb, *_ = v_rungs[i]
                ci = bond_to_cid[(sa, sb) if sa < sb else (sb, sa)]
                for j in range(i, n_vr):
                    sc, sd, *_ = v_rungs[j]
                    cj = bond_to_cid[(sc, sd) if sc < sd else (sd, sc)]
                    rv = float(gram_raw[ci, cj])
                    vr_raw[i, j] = vr_raw[j, i] = rv
                    vr_conn[i, j] = vr_conn[j, i] = rv - _wick_s(sa, sb, sc, sd)

            out.update(
                self._summarize_pairing_matrices(
                    in_bonds, ib_raw, ib_conn, v_rungs, vr_raw, vr_conn, g_up, g_dn, g_ud, g_du
                )
            )

        return out

    def _finalize_result_dict(
        self,
        obs: Dict[str, Any],
        *,
        method: str,
        backend_used: str,
        energy: float,
        energy_variance: float | None,
        intra_gap: float | None,
        spin_gap: float | None,
        lanczos_iters: int,
        elapsed_s: float,
    ) -> Dict[str, Any]:
        spin_corr = np.asarray(obs["spin_corr_matrix"], dtype=np.float64)
        hole_conn = np.asarray(obs["hole_corr_connected_matrix"], dtype=np.float64)

        in_bonds = self.intralayer_nn_bonds()
        v_rungs = self.interlayer_vertical_rungs()
        nn_spin = float(np.mean([spin_corr[a, b] for a, b, *_ in in_bonds])) if in_bonds else 0.0
        rung_spin = float(np.mean([spin_corr[a, b] for a, b, *_ in v_rungs])) if v_rungs else 0.0
        nn_hole_conn = float(np.mean([hole_conn[a, b] for a, b, *_ in in_bonds])) if in_bonds else 0.0
        rung_hole_conn = float(np.mean([hole_conn[a, b] for a, b, *_ in v_rungs])) if v_rungs else 0.0

        # Staggered AFM structure factor S(pi, pi[, pi])
        signs = self._signs_of_sublattices()
        s_afm = None if signs is None else float(signs @ spin_corr @ signs) / float(self.n_sites)

        # Layer-resolved densities & trilayer OP/IP self-doping diagnostics (always available even when compute_pairing=False)
        layer_dens, trilayer_extra = self._density_of_layers(np.asarray(obs["site_density"], dtype=np.float64))
        if trilayer_extra:
            trilayer_extra["outer_layer_density"] = trilayer_extra["density_outer_plane"]
            trilayer_extra["inner_layer_density"] = trilayer_extra["density_inner_plane"]

        gap_primary = spin_gap if spin_gap is not None else intra_gap
        res: Dict[str, Any] = {
            "family": "tj_lattice",
            "method": str(method),
            "backend_used": str(backend_used),
            "local_dim": 3,
            "lx": self.lattice.lx,
            "ly": self.lattice.ly,
            "n_layers": self.lattice.n_layers,
            "n_sites": self.n_sites,
            "num_sites": self.n_sites,
            "bc_x": self.lattice.bc_x,
            "bc_y": self.lattice.bc_y,
            **self._stated_couplings(),
            "alpha_nn": self.alpha_nn,
            "include_three_site": self.include_three_site,
            "three_site_scale": self.three_site_scale,
            "U_eff": self.U_eff,
            "num_three_site_wedges": len(self.three_site_triples),
            "hz": self.hz,
            "hx": self.hx,
            "n_up": self.n_up,
            "n_down": self.n_down,
            "n_elec": self.n_elec,
            "n_holes": self.n_holes,
            "filling": self.filling,
            "hole_doping": self.hole_doping,
            "occ_dimension": self.occ_dimension,
            "spin_dimension": self.spin_dimension,
            "sector_dimension": self.sector_dimension,
            "energy": float(energy),
            "energy_per_site": float(energy) / float(self.n_sites),
            "energy_per_spin": float(energy) / float(self.n_sites),
            "energy_variance": None if energy_variance is None else float(energy_variance),
            "energy_variance_per_site2": (
                None if energy_variance is None else float(energy_variance) / float(self.n_sites * self.n_sites)
            ),
            "gap": gap_primary,
            "intra_sector_gap": intra_gap,
            "spin_gap": spin_gap,
            "mean_intralayer_nn_spin_corr": nn_spin,
            "mean_interlayer_rung_spin_corr": rung_spin,
            "mean_intralayer_nn_hole_corr_conn": nn_hole_conn,
            "mean_interlayer_rung_hole_corr_conn": rung_hole_conn,
            "staggered_afm_structure_factor": s_afm,
            "layer_densities": layer_dens,
            "lanczos_iters": int(lanczos_iters),
            "elapsed_s": float(elapsed_s),
            **trilayer_extra,
        }
        res.update(obs)
        return res


# ============================================================================
# 3. 2-Hole Pair-Binding Energy, Finite-T `cTPQ`/`mTPQ`, & Dynamical Response
# ============================================================================


def compute_tj_pair_binding(
    model_or_spec: TJLatticeModel | Any,
    *,
    solver: str = "auto",
    chi_max: int = 48,
    n_sweeps: int = 10,
    seed: int = 42,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates the canonical 2-hole pair-binding energy relative to the undoped (`N_h = 0`) state:
        `Delta_pair = [E_0(2 holes) - E_0(0 holes)] - 2 * [E_0(1 hole) - E_0(0 holes)]`
                    `= E_0(N - 2) + E_0(N) - 2 * E_0(N - 1)`.
    `Delta_pair < 0` signals a bound hole pair (attractive pairing glue, e.g. 2-leg/bilayer
    `J_perp` rung singlets or 2D `t-J` plaquettes), whereas `Delta_pair > 0` indicates hole repulsion.
    All energies are in the unit of the couplings of the model.
    """
    base = model_or_spec.to_tj_model() if hasattr(model_or_spec, "to_tj_model") else model_or_spec
    if not isinstance(base, TJLatticeModel):
        raise TypeError("Expected TJLatticeModel or SpinModelSpec(family='tj_lattice')")
    base._refuse_dm("compute_tj_pair_binding")
    ns = base.n_sites
    if ns < 2:
        raise ValueError("compute_tj_pair_binding requires n_sites >= 2")

    def _clone_with_sector(nu: int, nd: int) -> TJLatticeModel:
        if base.custom_mode:
            cloned = TJLatticeModel.from_custom_graph(
                ns,
                base.hop_bonds,
                None if base._derived_custom_exchange else base.exchange_bonds,
                density_bonds=base.density_bonds,
                U_parent=(base.U_parent_input if base.U_parent_input is not None else base.U_eff),
                include_three_site=base.include_three_site,
                three_site_scale=base.three_site_scale,
                alpha_nn=base.alpha_nn,
                site_potentials=base._raw_site_potentials,
                mu=base.mu,
                hz=base.hz,
                hx=base.hx,
                n_up=nu,
                n_down=nd,
                site_positions=(base.positions if base._has_explicit_positions else None),
                label=base.label,
            )
            cloned.site_hz = base.site_hz.copy()
            if base._complete_lattice is not None:
                cloned._mark_as_left(base._complete_lattice, base._orig_site_indices)
            return cloned
        return TJLatticeModel(
            lx=base.lx,
            ly=base.ly,
            n_layers=base.n_layers,
            bc_x=base.bc_x,
            bc_y=base.bc_y,
            t=base.t,
            t_prime=base.t_prime,
            t_perp=(base.t_perp if base._explicit_t_perp else None),
            J=(base.J if base._explicit_J else None),
            J_prime=base.J_prime,
            J_perp=(base.J_perp if base._explicit_J_perp else None),
            V_intra=base.V_intra,
            V_perp=(base.V_perp if base._explicit_V_perp else None),
            alpha_nn=base.alpha_nn,
            include_three_site=base.include_three_site,
            U_parent=base.U_parent_input,
            three_site_scale=base.three_site_scale,
            delta_eps_inner=base.delta_eps_inner,
            layer_potentials=(base.layer_potentials if base._explicit_layer_potentials else None),
            layer_fields=base.layer_fields,
            site_potentials=base._raw_site_potentials,
            mu=base.mu,
            hz=base.hz,
            hx=base.hx,
            n_up=nu,
            n_down=nd,
            site_positions=(base.positions if base._has_explicit_positions else None),
            label=base.label,
        )

    energies: Dict[int, float] = {}
    results: Dict[int, Dict[str, Any]] = {}
    slv = str(solver).strip().lower()
    if slv not in ("auto", "ed", "mps", "dmrg"):
        raise ValueError(f"Unknown solver={solver!r} in compute_tj_pair_binding; expected 'auto', 'ed', or 'mps'.")
    has_sz_field = bool(np.any(np.abs(base.site_hz) > 1.0e-15))
    max_ed = base.MAX_SECTOR_ED_DIM_CPP if (use_cpp and HAS_TJ_CPP) else base.MAX_SECTOR_ED_DIM_PY
    for nh in (0, 1, 2):
        ne = ns - nh
        if base.u1_conserved and has_sz_field:
            cand_sectors = [(nu_c, ne - nu_c) for nu_c in range(ne + 1)]
        else:
            nu_def = (ne + (ne & 1)) // 2
            cand_sectors = [(nu_def, ne - nu_def)]
        max_cand_dim = max(math.comb(ns, ne) * math.comb(ne, nu_c) for nu_c, _ in cand_sectors)
        use_ed_here = slv == "ed" or (slv == "auto" and base.u1_conserved and max_cand_dim <= max_ed)

        if len(cand_sectors) == 1:
            m_h = _clone_with_sector(*cand_sectors[0])
            if use_ed_here:
                r_h = m_h.exact_sector_ed(
                    compute_gap=False,
                    compute_spin_gap=(nh in (0, 2)),
                    compute_pairing=(nh == 2),
                    seed=seed + 13 * nh,
                    use_cpp=use_cpp,
                )
            else:
                r_h = m_h.run_dmrg(
                    chi_max=chi_max,
                    n_sweeps=n_sweeps,
                    compute_variance=True,
                    compute_pairing=(nh == 2),
                    seed=seed + 13 * nh,
                    use_cpp=use_cpp,
                )
        else:
            best_e = float("inf")
            best_sec = cand_sectors[0]
            best_res: Dict[str, Any] | None = None
            for s_idx, (nu_c, nd_c) in enumerate(cand_sectors):
                m_c = _clone_with_sector(nu_c, nd_c)
                if use_ed_here:
                    r_c = m_c.exact_sector_ed(
                        compute_gap=False,
                        compute_spin_gap=False,
                        compute_pairing=False,
                        seed=seed + 13 * nh + 97 * s_idx,
                        use_cpp=use_cpp,
                    )
                else:
                    r_c = m_c.run_dmrg(
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        compute_variance=(nh != 2),
                        compute_pairing=False,
                        seed=seed + 13 * nh + 97 * s_idx,
                        use_cpp=use_cpp,
                    )
                if float(r_c["energy"]) < best_e:
                    best_e = float(r_c["energy"])
                    best_sec = (nu_c, nd_c)
                    best_res = r_c
            if nh == 2:
                m_best = _clone_with_sector(*best_sec)
                if use_ed_here:
                    r_h = m_best.exact_sector_ed(
                        compute_gap=False,
                        compute_spin_gap=False,
                        compute_pairing=True,
                        seed=seed + 13 * nh,
                        use_cpp=use_cpp,
                    )
                else:
                    r_h = m_best.run_dmrg(
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        compute_variance=True,
                        compute_pairing=True,
                        seed=seed + 13 * nh,
                        use_cpp=use_cpp,
                    )
                    if best_res is not None and float(best_res["energy"]) < float(r_h["energy"]) - 1.0e-9:
                        r_h["energy"] = float(best_res["energy"])
                        r_h["energy_per_site"] = float(best_res["energy"]) / float(ns)
                        r_h["energy_per_spin"] = float(best_res["energy"]) / float(ns)
            else:
                assert best_res is not None
                r_h = best_res
        energies[nh] = float(r_h["energy"])
        results[nh] = r_h

    e0, e1, e2 = energies[0], energies[1], energies[2]
    delta_pair = (e2 - e0) - 2.0 * (e1 - e0)
    return {
        "n_sites": ns,
        "energy_0_holes": e0,
        "energy_1_hole": e1,
        "energy_2_holes": e2,
        "single_hole_addition_energy": e1 - e0,
        "two_hole_addition_energy": e2 - e0,
        "pair_binding_energy": float(delta_pair),
        "is_bound_pair": bool(delta_pair < -1.0e-8),
        "spin_gap_0_holes": results[0].get("spin_gap"),
        "spin_gap_2_holes": results[2].get("spin_gap"),
        "results_by_holes": results,
    }


@dataclass(frozen=True)
class TJThermodynamicsResult:
    """Finite-temperature canonical or grand-canonical `TJLatticeModel` thermodynamics (`Exact Gibbs`, `cTPQ`, or `Purification`)."""

    method: str
    ensemble: str
    backend_used: str
    num_sites: int
    temperatures_K: np.ndarray
    betas_meV_inv: np.ndarray
    internal_energy_per_site_meV: np.ndarray
    internal_energy_per_site_err_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    specific_heat_err_J_per_mol_K: np.ndarray
    chi_spin_zz_emu_per_mol: np.ndarray
    chi_spin_zz_err_emu_per_mol: np.ndarray
    pair_intralayer_parallel_conn: np.ndarray
    pair_intralayer_perp_conn: np.ndarray
    pair_interlayer_rung_conn: np.ndarray
    wall_time_s: float
    entropy_J_per_mol_K: np.ndarray | None = None
    free_energy_per_site_meV: np.ndarray | None = None
    electron_density_per_site: np.ndarray | None = None
    half_cut_entropies: np.ndarray | None = None
    max_bond_dims_used: np.ndarray | None = None
    mpo_bond_dim_raw: int | None = None
    mpo_bond_dim_compressed: int | None = None
    used_rcm_ordering: bool = False
    converged: bool = True
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "method": self.method,
            "ensemble": self.ensemble,
            "backend_used": self.backend_used,
            "num_sites": int(self.num_sites),
            "temperatures_K": self.temperatures_K.tolist(),
            "betas_meV_inv": self.betas_meV_inv.tolist(),
            "internal_energy_per_site_meV": self.internal_energy_per_site_meV.tolist(),
            "internal_energy_per_site_err_meV": self.internal_energy_per_site_err_meV.tolist(),
            "specific_heat_J_per_mol_K": self.specific_heat_J_per_mol_K.tolist(),
            "specific_heat_err_J_per_mol_K": self.specific_heat_err_J_per_mol_K.tolist(),
            "chi_spin_zz_emu_per_mol": self.chi_spin_zz_emu_per_mol.tolist(),
            "chi_spin_zz_err_emu_per_mol": self.chi_spin_zz_err_emu_per_mol.tolist(),
            "pair_intralayer_parallel_conn": self.pair_intralayer_parallel_conn.tolist(),
            "pair_intralayer_perp_conn": self.pair_intralayer_perp_conn.tolist(),
            "pair_interlayer_rung_conn": self.pair_interlayer_rung_conn.tolist(),
            "wall_time_s": float(self.wall_time_s),
            "used_rcm_ordering": bool(self.used_rcm_ordering),
            "converged": bool(self.converged),
            "warnings": list(self.warnings),
        }
        if self.entropy_J_per_mol_K is not None:
            d["entropy_J_per_mol_K"] = self.entropy_J_per_mol_K.tolist()
        if self.free_energy_per_site_meV is not None:
            d["free_energy_per_site_meV"] = self.free_energy_per_site_meV.tolist()
        if self.electron_density_per_site is not None:
            d["electron_density_per_site"] = self.electron_density_per_site.tolist()
        if self.half_cut_entropies is not None:
            d["half_cut_entropies"] = self.half_cut_entropies.tolist()
        if self.max_bond_dims_used is not None:
            d["max_bond_dims_used"] = self.max_bond_dims_used.tolist()
        if self.mpo_bond_dim_raw is not None:
            d["mpo_bond_dim_raw"] = int(self.mpo_bond_dim_raw)
        if self.mpo_bond_dim_compressed is not None:
            d["mpo_bond_dim_compressed"] = int(self.mpo_bond_dim_compressed)
        return d


def _compile_jw_product_interval(
    ops_seq: Sequence[Tuple[int, np.ndarray]],
    f3: np.ndarray,
    id3: np.ndarray,
) -> Tuple[int, List[np.ndarray]]:
    """
    Compiles an ordered product of single-site Jordan-Wigner fermion mode actions
    `[(s_1, gamma_1), ..., (s_m, gamma_m)]` (with even `m in {2, 4}`) on 1D MPS indices
    into an exact contiguous tensor-product interval `(s_lo, [M_{s_lo}, ..., M_{s_hi}])`,
    where every site outside `[s_lo, s_hi]` is identically `I_3` (`F^m == I_3`).
    """
    s_lo = min(int(s) for s, _ in ops_seq)
    s_hi = max(int(s) for s, _ in ops_seq)
    mats: List[np.ndarray] = []
    for r in range(s_lo, s_hi + 1):
        cur = id3
        for s_k, g_k in ops_seq:
            sk = int(s_k)
            a_rk = f3 if r < sk else (g_k if r == sk else id3)
            cur = cur @ a_rk
        mats.append(cur)
    return s_lo, mats


def _run_tj_purification_thermodynamics_impl(
    base: TJLatticeModel,
    temps: np.ndarray,
    *,
    ens_norm: str,
    energy_scale_meV: float,
    g_tensor: np.ndarray,
    chi_max: int,
    ancilla_gauge: str,
    evolver: str,
    dbeta_max: float | None,
    n_disentangle_iters: int,
    optimize_1d_ordering: bool | str,
    compress_mpo: bool,
    compute_pairing: bool,
    finite_field_delta_T: float | None,
    use_cpp: bool,
    t0: float,
) -> TJThermodynamicsResult:
    from .lab import SolverRefusalError
    from .purification import (
        _cool_single_trajectory,
        _cpp as _purif_cpp,
        _ext_to_cpp_ham_dict,
        evaluate_super_product_strings_batch,
    )

    ns = base.n_sites
    nt = len(temps)
    escale = float(energy_scale_meV)
    betas_in = 1.0 / (KB_MEV_PER_K * temps)
    order_asc = np.argsort(betas_in, kind="stable")
    inv_order = np.argsort(order_asc)
    betas_asc = betas_in[order_asc]
    asc_to_orig = [int(x) for x in order_asc]

    if ens_norm == "fixed_sector" and not base.u1_conserved:
        raise SolverRefusalError(
            "ensemble='fixed_sector' requires U(1)_Sz conservation (hx == 0); use ensemble='canonical_n' "
            "or 'grand_canonical' with method='purification' when hx != 0.",
            {"reason": "broken_u1_sz_fixed_sector", "hx": base.hx},
        )

    ext0 = base.to_extracted_purification_hamiltonian(
        energy_scale_meV=escale,
        g_tensor_override=g_tensor,
        optimize_1d_ordering=optimize_1d_ordering,
        compress_mpo=compress_mpo,
    )

    gauge_in = str(ancilla_gauge).strip().lower()
    super_site_dq: Tuple[int, ...] | None = None
    init_bond_charges: List[np.ndarray] | None = None
    if ens_norm == "canonical_n":
        init_tensors, init_ln_z0 = build_canonical_tj_tfd_super_mps(ns, base.n_elec)
        u1_ch_anc = (0, 1, 1)  # Conserves ancilla electron number n(a_L) + n(a_R) even when hx != 0!
        gauge_used = "hauschild_u1" if gauge_in == "auto" else gauge_in
        if gauge_used in ("hauschild", "hauschild_u4"):
            # Upgrade automatically to electron-number-conserving U(1)xU(4)xU(4) Hauschild gauge
            gauge_used = "hauschild_u1"
        q_phys = (0, 1, 1)
        if gauge_used in ("none", "identity", "hauschild_u1"):
            m_pack = ns + 1
            super_site_dq = tuple(m_pack * q_phys[p] + q_phys[a] for p in range(3) for a in range(3))
            init_bond_charges = [
                np.array(
                    [(m_pack + 1) * q for q in range(max(0, base.n_elec - (ns - k)), min(k, base.n_elec) + 1)],
                    dtype=np.int64,
                )
                for k in range(ns + 1)
            ]
        else:
            super_site_dq = tuple(q_phys[p] for p in range(3) for a in range(3))
            init_bond_charges = [
                np.array(
                    [q for q in range(max(0, base.n_elec - (ns - k)), min(k, base.n_elec) + 1)],
                    dtype=np.int64,
                )
                for k in range(ns + 1)
            ]
    elif ens_norm == "fixed_sector":
        init_tensors, init_ln_z0 = build_fixed_sector_tj_tfd_super_mps(ns, base.n_up, base.n_down)
        u1_ch_anc = (0, 1001, 999)  # Conserves both ancilla (N_up, N_down) simultaneously!
        gauge_used = "hauschild_u1" if gauge_in in ("auto", "hauschild", "hauschild_u4") else gauge_in
        b_pack = ns + 1
        q_site = (0, b_pack, 1)
        nu_f, nd_f = int(base.n_up), int(base.n_down)

        def _valid_fs_states(k_idx: int) -> List[Tuple[int, int]]:
            m_rem = ns - k_idx
            out_s: List[Tuple[int, int]] = []
            for qu in range(max(0, nu_f - m_rem), min(k_idx, nu_f) + 1):
                for qd in range(max(0, nd_f - m_rem), min(k_idx - qu, nd_f) + 1):
                    if (nu_f - qu) + (nd_f - qd) <= m_rem:
                        out_s.append((qu, qd))
            return out_s

        if gauge_used in ("none", "identity", "hauschild_u1"):
            m_pack = ns * b_pack + 1
            super_site_dq = tuple(m_pack * q_site[p] + q_site[a] for p in range(3) for a in range(3))
            init_bond_charges = [
                np.array([(m_pack + 1) * (b_pack * qu + qd) for qu, qd in _valid_fs_states(k)], dtype=np.int64)
                for k in range(ns + 1)
            ]
        else:
            super_site_dq = tuple(q_site[p] for p in range(3) for a in range(3))
            init_bond_charges = [
                np.array([b_pack * qu + qd for qu, qd in _valid_fs_states(k)], dtype=np.int64)
                for k in range(ns + 1)
            ]
    else:
        init_tensors, init_ln_z0 = None, None
        u1_ch_anc = (0, 1, -1)
        gauge_used = "hauschild_u4" if gauge_in in ("auto", "hauschild") else gauge_in

    sp_anc = LocalHilbertSpace(
        kind=ext0.local_space.kind,
        dim=3,
        basis_labels=ext0.local_space.basis_labels,
        u1_charges=u1_ch_anc,
        u1_scale=ext0.local_space.u1_scale,
        operators=ext0.local_space.operators,
    )
    ext0.local_space = sp_anc
    ext0.init_tensors = init_tensors
    ext0.init_ln_z0 = init_ln_z0
    ext0.super_site_dq = super_site_dq
    ext0.init_bond_charges = init_bond_charges

    ev_in = str(evolver).strip().lower()
    if ev_in == "auto":
        ev_used = "hybrid_tdvp"
    elif ev_in in ("w1_mpo", "tdvp2", "tdvp1", "hybrid_w1_tdvp2", "hybrid_tdvp", "hybrid_w1_tdvp2_tdvp1"):
        ev_used = ev_in
    else:
        raise ValueError(
            f"Unknown t-J purification evolver {evolver!r}; expected 'auto', 'hybrid_tdvp', "
            f"'hybrid_w1_tdvp2', 'tdvp2', 'tdvp1', or 'w1_mpo'."
        )

    # Check if S_tot^z commutes with H; if hx != 0, evaluate Kubo chi_zz via centered finite-field +-dB_z
    need_ff_kubo = not bool(ext0.mag_commutes_with_h[2])
    has_z_bias = bool(np.any(np.abs(base.site_hz) > 1.0e-15))
    kt_min = 1.0 / float(betas_asc[-1])
    db_T = (
        float(finite_field_delta_T)
        if finite_field_delta_T is not None
        else max(
            0.015,
            min(
                0.04,
                0.04 * min(kt_min, ext0.energy_scale_typical_meV) / (max(1.0, float(np.linalg.norm(g_tensor[2]))) * MUB_MEV_PER_T),
            ),
        )
    )

    traj_exts: List[Tuple[str, Any]] = [("base", ext0)]
    if need_ff_kubo:
        ext_pz = base.to_extracted_purification_hamiltonian(
            energy_scale_meV=escale,
            g_tensor_override=g_tensor,
            extra_field_cubic_T=(0.0, 0.0, +db_T),
            compress_mpo=compress_mpo,
            fixed_mps_to_orig=ext0.mps_to_orig,
        )
        ext_pz.local_space = sp_anc
        ext_pz.init_tensors = init_tensors
        ext_pz.init_ln_z0 = init_ln_z0
        ext_pz.super_site_dq = super_site_dq
        ext_pz.init_bond_charges = init_bond_charges
        traj_exts.append(("plus_z", ext_pz))
        if has_z_bias:
            ext_mz = base.to_extracted_purification_hamiltonian(
                energy_scale_meV=escale,
                g_tensor_override=g_tensor,
                extra_field_cubic_T=(0.0, 0.0, -db_T),
                compress_mpo=compress_mpo,
                fixed_mps_to_orig=ext0.mps_to_orig,
            )
            ext_mz.local_space = sp_anc
            ext_mz.init_tensors = init_tensors
            ext_mz.init_ln_z0 = init_ln_z0
            ext_mz.super_site_dq = super_site_dq
            ext_mz.init_bond_charges = init_bond_charges
            traj_exts.append(("minus_z", ext_mz))

    cpp_gauges = ("none", "standard", "identity", "hauschild_u4", "hauschild_u1")
    can_cpp = bool(
        use_cpp
        and _purif_cpp is not None
        and hasattr(_purif_cpp, "run_purification_trajectories_parallel")
        and gauge_used in cpp_gauges
    )
    backend_str = "cpp20_kamestm" if can_cpp else "python_numpy"

    traj_out: Dict[str, Dict[str, Any]] = {}
    if can_cpp:
        ham_dicts = [_ext_to_cpp_ham_dict(ex, include_bond_hs=False) for _, ex in traj_exts]
        n_tr = len(traj_exts)
        raw_list = _purif_cpp.run_purification_trajectories_parallel(
            ham_dicts,
            betas_asc.tolist(),
            int(chi_max),
            [ev_used] * n_tr,
            [gauge_used] * n_tr,
            [False] * n_tr,
            [int(q) for q in u1_ch_anc],
            float(dbeta_max) if dbeta_max is not None else -1.0,
            int(n_disentangle_iters),
            asc_to_orig,
            True,  # save_base_states
        )
        for (tag, _), rd in zip(traj_exts, raw_list):
            traj_out[tag] = rd
    else:
        for tag, ex in traj_exts:
            traj_out[tag] = _cool_single_trajectory(
                ex,
                betas_asc,
                chi_max=int(chi_max),
                evolver=ev_used,
                ancilla_gauge=gauge_used,
                use_u1_symmetry=False,
                dbeta_max=dbeta_max,
                n_disentangle_iters=int(n_disentangle_iters),
                measure_energy_and_c=(tag == "base"),
                save_states=(tag == "base"),
            )

    base_tr = traj_out["base"]
    ln_z_asc = np.asarray(base_tr["ln_z"], dtype=np.float64)
    u_tot_asc = np.asarray(base_tr["u_tot"], dtype=np.float64)
    var_h_asc = np.asarray(base_tr["var_h"], dtype=np.float64)
    mag_tot_asc = np.asarray(base_tr["mag_tot"], dtype=np.float64)
    cov_comm_asc = np.asarray(base_tr["cov_comm"], dtype=np.float64)
    half_s_asc = np.asarray(base_tr["half_s"], dtype=np.float64)
    max_chi_asc = np.asarray(base_tr["max_chi"], dtype=np.int64)
    saved_states_asc = base_tr["saved_states"]

    if not need_ff_kubo:
        chi_zz_asc = CHI_ION_MEV_TO_EMU_PER_MOL * (betas_asc * cov_comm_asc[:, 2, 2] / float(ns))
    else:
        mp_z = np.asarray(traj_out["plus_z"]["mag_tot"], dtype=np.float64)[:, 2]
        if has_z_bias:
            mm_z = np.asarray(traj_out["minus_z"]["mag_tot"], dtype=np.float64)[:, 2]
            chi_zz_asc = CHI_ION_MEV_TO_EMU_PER_MOL * ((mp_z - mm_z) / (2.0 * MUB_MEV_PER_T * db_T * float(ns)))
        else:
            m0_z = mag_tot_asc[:, 2]
            chi_zz_asc = CHI_ION_MEV_TO_EMU_PER_MOL * ((mp_z - m0_z) / (MUB_MEV_PER_T * db_T * float(ns)))

    # Measure thermal site occupations + 1-RDM + 4-point Wick-subtracted site-disjoint pairing
    id3 = sp_anc.op("I")
    f3 = sp_anc.op("F")
    nu3 = sp_anc.op("n_up")
    nd3 = sp_anc.op("n_dn")
    cu = sp_anc.op("c_up")
    cdu = sp_anc.op("cdag_up")
    cd = sp_anc.op("c_dn")
    cdd = sp_anc.op("cdag_dn")
    o2m = ext0.orig_to_mps if ext0.orig_to_mps is not None else tuple(range(ns))

    in_bonds = base.intralayer_nn_bonds() if compute_pairing else []
    v_rungs = base.interlayer_vertical_rungs() if compute_pairing else []
    par_pairs = [
        (i, j)
        for i in range(len(in_bonds))
        for j in range(i + 1, len(in_bonds))
        if in_bonds[i][2] == in_bonds[j][2]
        and len({in_bonds[i][0], in_bonds[i][1], in_bonds[j][0], in_bonds[j][1]}) == 4
        and in_bonds[i][3] == in_bonds[j][3]
    ]
    perp_pairs = [
        (i, j)
        for i in range(len(in_bonds))
        for j in range(i + 1, len(in_bonds))
        if in_bonds[i][2] == in_bonds[j][2]
        and len({in_bonds[i][0], in_bonds[i][1], in_bonds[j][0], in_bonds[j][1]}) == 4
        and {in_bonds[i][3], in_bonds[j][3]} == {"x", "y"}
    ]
    rung_pairs = [
        (i, j)
        for i in range(len(v_rungs))
        for j in range(i + 1, len(v_rungs))
        if v_rungs[i][4] == v_rungs[j][4]
        and len({v_rungs[i][0], v_rungs[i][1], v_rungs[j][0], v_rungs[j][1]}) == 4
    ]

    q_starts: List[int] = []
    q_ops: List[List[np.ndarray]] = []

    # 1. On-site n_{s_orig, up} and n_{s_orig, dn} (`2 * ns` single-site queries)
    idx_nu = [0] * ns
    idx_nd = [0] * ns
    for s_orig in range(ns):
        s_mps = int(o2m[s_orig])
        idx_nu[s_orig] = len(q_starts)
        q_starts.append(s_mps)
        q_ops.append([nu3])
        idx_nd[s_orig] = len(q_starts)
        q_starts.append(s_mps)
        q_ops.append([nd3])

    # 2. Needed off-diagonal 1-RDM elements `(p < q)` (including spin-flip terms for hx != 0)
    #    and unique 4-point bond pairs `((a, b), (c, d))`
    rdm_pair_idx: Dict[Tuple[int, int], Tuple[int, int, int, int]] = {}
    quad_idx: Dict[Tuple[int, int, int, int], Tuple[int, int, int, int]] = {}

    def _register_quad(a_o: int, b_o: int, c_o: int, d_o: int) -> Tuple[int, int, int, int]:
        ab = (a_o, b_o) if a_o < b_o else (b_o, a_o)
        cd_p = (c_o, d_o) if c_o < d_o else (d_o, c_o)
        q_key = (ab[0], ab[1], cd_p[0], cd_p[1]) if ab <= cd_p else (cd_p[0], cd_p[1], ab[0], ab[1])
        for p_s in (q_key[0], q_key[1]):
            for q_s in (q_key[2], q_key[3]):
                if p_s != q_s:
                    pk = (p_s, q_s) if p_s < q_s else (q_s, p_s)
                    if pk not in rdm_pair_idx:
                        np_m, nq_m = int(o2m[pk[0]]), int(o2m[pk[1]])
                        s0_u, ops_u = _compile_jw_product_interval([(np_m, cdu), (nq_m, cu)], f3, id3)
                        iu = len(q_starts)
                        q_starts.append(s0_u)
                        q_ops.append(ops_u)
                        s0_d, ops_d = _compile_jw_product_interval([(np_m, cdd), (nq_m, cd)], f3, id3)
                        id_q = len(q_starts)
                        q_starts.append(s0_d)
                        q_ops.append(ops_d)
                        s0_ud, ops_ud = _compile_jw_product_interval([(np_m, cdu), (nq_m, cd)], f3, id3)
                        iud = len(q_starts)
                        q_starts.append(s0_ud)
                        q_ops.append(ops_ud)
                        s0_du, ops_du = _compile_jw_product_interval([(np_m, cdd), (nq_m, cu)], f3, id3)
                        idu = len(q_starts)
                        q_starts.append(s0_du)
                        q_ops.append(ops_du)
                        rdm_pair_idx[pk] = (iu, id_q, iud, idu)
        if q_key not in quad_idx:
            na, nb, nc, nd_m = int(o2m[q_key[0]]), int(o2m[q_key[1]]), int(o2m[q_key[2]]), int(o2m[q_key[3]])
            branches = (
                [(nb, cdd), (na, cdu), (nc, cu), (nd_m, cd)],
                [(nb, cdd), (na, cdu), (nc, cd), (nd_m, cu)],
                [(nb, cdu), (na, cdd), (nc, cu), (nd_m, cd)],
                [(nb, cdu), (na, cdd), (nc, cd), (nd_m, cu)],
            )
            b_ids: List[int] = []
            for br_seq in branches:
                s0_b, ops_b = _compile_jw_product_interval(br_seq, f3, id3)
                b_ids.append(len(q_starts))
                q_starts.append(s0_b)
                q_ops.append(ops_b)
            quad_idx[q_key] = (b_ids[0], b_ids[1], b_ids[2], b_ids[3])
        return q_key

    par_quad_keys = [_register_quad(in_bonds[i][0], in_bonds[i][1], in_bonds[j][0], in_bonds[j][1]) for i, j in par_pairs]
    perp_quad_keys = [_register_quad(in_bonds[i][0], in_bonds[i][1], in_bonds[j][0], in_bonds[j][1]) for i, j in perp_pairs]
    rung_quad_keys = [_register_quad(v_rungs[i][0], v_rungs[i][1], v_rungs[j][0], v_rungs[j][1]) for i, j in rung_pairs]

    batch_vals_asc = np.real(
        evaluate_super_product_strings_batch(saved_states_asc, q_starts, q_ops, use_cpp=use_cpp)
    )

    dens_asc = np.zeros(nt, dtype=np.float64)
    p_fill = 0.0 if compute_pairing else float("nan")
    p_par_asc = np.full(nt, p_fill, dtype=np.float64)
    p_perp_asc = np.full(nt, p_fill, dtype=np.float64)
    p_rung_asc = np.full(nt, p_fill, dtype=np.float64)

    for m_idx in range(nt):
        row_v = batch_vals_asc[m_idx]
        occ_u_m = np.array([row_v[idx_nu[s]] for s in range(ns)], dtype=np.float64)
        occ_d_m = np.array([row_v[idx_nd[s]] for s in range(ns)], dtype=np.float64)
        dens_asc[m_idx] = float(np.mean(occ_u_m + occ_d_m))

        if par_quad_keys or perp_quad_keys or rung_quad_keys:
            def _gu(p_s: int, q_s: int) -> float:
                if p_s == q_s:
                    return float(occ_u_m[p_s])
                pk = (p_s, q_s) if p_s < q_s else (q_s, p_s)
                return float(row_v[rdm_pair_idx[pk][0]])

            def _gd(p_s: int, q_s: int) -> float:
                if p_s == q_s:
                    return float(occ_d_m[p_s])
                pk = (p_s, q_s) if p_s < q_s else (q_s, p_s)
                return float(row_v[rdm_pair_idx[pk][1]])

            def _gud(p_s: int, q_s: int) -> float:
                if p_s == q_s:
                    return 0.0
                if p_s < q_s:
                    return float(row_v[rdm_pair_idx[(p_s, q_s)][2]])
                return float(row_v[rdm_pair_idx[(q_s, p_s)][3]])

            def _gdu(p_s: int, q_s: int) -> float:
                if p_s == q_s:
                    return 0.0
                if p_s < q_s:
                    return float(row_v[rdm_pair_idx[(p_s, q_s)][3]])
                return float(row_v[rdm_pair_idx[(q_s, p_s)][2]])

            def _eval_conn_quad(qk: Tuple[int, int, int, int]) -> float:
                b0, b1, b2, b3 = quad_idx[qk]
                raw4 = 0.5 * float(row_v[b0] - row_v[b1] - row_v[b2] + row_v[b3])
                a_o, b_o, c_o, d_o = qk
                wick4 = 0.5 * (
                    _gu(a_o, c_o) * _gd(b_o, d_o)
                    + _gu(a_o, d_o) * _gd(b_o, c_o)
                    + _gu(b_o, c_o) * _gd(a_o, d_o)
                    + _gu(b_o, d_o) * _gd(a_o, c_o)
                    - _gud(a_o, c_o) * _gdu(b_o, d_o)
                    - _gud(a_o, d_o) * _gdu(b_o, c_o)
                    - _gud(b_o, c_o) * _gdu(a_o, d_o)
                    - _gud(b_o, d_o) * _gdu(a_o, c_o)
                )
                return raw4 - wick4

            if par_quad_keys:
                p_par_asc[m_idx] = float(np.mean([_eval_conn_quad(qk) for qk in par_quad_keys]))
            if perp_quad_keys:
                p_perp_asc[m_idx] = float(np.mean([_eval_conn_quad(qk) for qk in perp_quad_keys]))
            if rung_quad_keys:
                p_rung_asc[m_idx] = float(np.mean([_eval_conn_quad(qk) for qk in rung_quad_keys]))

    ln_z = ln_z_asc[inv_order]
    u_tot = u_tot_asc[inv_order]
    var_h = var_h_asc[inv_order]
    u_site = u_tot / float(ns)
    f_site = (-ln_z / betas_in) / float(ns)
    cv_mol = (R_GAS_J_PER_MOL_K / float(ns)) * (betas_in * betas_in * var_h)
    s_mol = (R_GAS_J_PER_MOL_K / float(ns)) * np.maximum(0.0, ln_z + betas_in * u_tot)
    chi_sat = max_chi_asc[inv_order] >= int(chi_max)
    purif_warnings: List[str] = []
    if np.any(chi_sat):
        import warnings as _warnings

        w_msg = (
            f"t-J purification reached bond-dimension cap chi_max={chi_max}; "
            "low-temperature energy, specific heat, and connected pair correlations may carry truncation error."
        )
        purif_warnings.append(w_msg)
        _warnings.warn(w_msg, UserWarning, stacklevel=2)
    z_err = np.where(chi_sat, float("nan"), 0.0)

    return TJThermodynamicsResult(
        method="purification",
        ensemble=ens_norm,
        backend_used=backend_str,
        num_sites=ns,
        temperatures_K=temps,
        betas_meV_inv=betas_in,
        internal_energy_per_site_meV=u_site,
        internal_energy_per_site_err_meV=z_err,
        specific_heat_J_per_mol_K=cv_mol,
        specific_heat_err_J_per_mol_K=z_err.copy(),
        chi_spin_zz_emu_per_mol=chi_zz_asc[inv_order],
        chi_spin_zz_err_emu_per_mol=z_err.copy(),
        pair_intralayer_parallel_conn=p_par_asc[inv_order],
        pair_intralayer_perp_conn=p_perp_asc[inv_order],
        pair_interlayer_rung_conn=p_rung_asc[inv_order],
        wall_time_s=time.perf_counter() - t0,
        entropy_J_per_mol_K=s_mol,
        free_energy_per_site_meV=f_site,
        electron_density_per_site=dens_asc[inv_order],
        half_cut_entropies=half_s_asc[inv_order],
        max_bond_dims_used=max_chi_asc[inv_order],
        mpo_bond_dim_raw=int(ext0.mpo_bond_dim_raw),
        mpo_bond_dim_compressed=int(ext0.mpo_bond_dim_compressed),
        used_rcm_ordering=bool(ext0.used_rcm_ordering),
        converged=not bool(np.any(chi_sat)),
        warnings=tuple(purif_warnings),
    )


def run_tj_thermodynamics(
    model_or_spec: TJLatticeModel | Any,
    temperatures_K: Sequence[float],
    *,
    method: str = "auto",
    ensemble: str = "canonical_n",
    energy_scale_meV: float | None = None,
    g_z: float | None = None,
    n_samples: int = 8,
    n_deflate: int = 4,
    seed: int = 42,
    chi_max: int = 72,
    ancilla_gauge: str = "auto",
    evolver: str = "auto",
    dbeta_max: float | None = None,
    n_disentangle_iters: int = 5,
    optimize_1d_ordering: bool | str = "auto",
    compress_mpo: bool = True,
    compute_pairing: bool = True,
    finite_field_delta_T: float | None = None,
    use_cpp: bool = True,
) -> TJThermodynamicsResult:
    """
    Computes finite-temperature thermodynamics and temperature-dependent 4-point Wick-subtracted
    superconducting pair correlations for `TJLatticeModel`:
      - `ensemble="canonical_n"`: sums over all `S^z` sectors `(n_up, n_dn)` with fixed `n_up + n_dn == model.n_elec`
        (so magnetic susceptibility `chi_spin_zz` includes thermal singlet-triplet spin excitations!),
      - `ensemble="fixed_sector"`: restricts strictly to `(model.n_up, model.n_down)`,
      - `ensemble="grand_canonical"`: sums over all `0 <= n_up + n_dn <= n_sites` weighted by `model.mu`.
      - `method="exact_gibbs"` (exact full diagonalization per sector, default when `max_sector_dim <= 1,600`),
        `method="ctpq"` ($O(D)$-memory Bessel-Chebyshev canonical TPQ with Jackknife 1-sigma errors),
        or `method="purification"` (sign-problem-free C++20 RCM + FSA-compressed imaginary-time TDVP
        thermofield-double MPS purification up to `N = 24--48` sites, also supporting `hx != 0`!).

    `g_z` enters `chi_spin_zz`; by default it is the z row of the g tensor that the specification gives (also for an object made
    from it), otherwise 2. In a field, a z row with in-plane entries needs `method="purification"`. `energy_scale_meV` is the
    couplings' unit in meV; by default it follows from `energy_unit` in the metadata of the specification, otherwise it is 1.
    """
    from .lab import SolverRefusalError
    from .tpq import _estimate_spectral_bounds_3term_py, _scaled_bessel_i_series_py

    base = model_or_spec.to_tj_model() if hasattr(model_or_spec, "to_tj_model") else model_or_spec
    if not isinstance(base, TJLatticeModel):
        raise TypeError("Expected TJLatticeModel or SpinModelSpec(family='tj_lattice')")
    base._refuse_dm("run_tj_thermodynamics")
    # chi_zz = row chi_S row^T with the z row of the g tensor. Without a field chi_S is isotropic and only the length of the row enters.
    g_tensor = base.moment_g_tensor() if g_z is None else float(g_z) * np.eye(3, dtype=np.float64)
    g_z = float(np.linalg.norm(g_tensor[2]))
    in_field = not base.u1_conserved or bool(np.any(np.abs(base.site_hz) > 1.0e-15))
    tilted_moment = in_field and bool(np.any(np.abs(g_tensor[2, :2]) > 1.0e-12 * g_z))
    if not tilted_moment:
        g_tensor = g_z * np.eye(3, dtype=np.float64)

    t0 = time.perf_counter()
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or not np.all(np.isfinite(temps)) or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must be non-empty, finite, and strictly positive.")
    escale = energy_to_mev(1.0, coupling_unit(base)) if energy_scale_meV is None else float(energy_scale_meV)
    betas = 1.0 / (KB_MEV_PER_K * temps)
    order_asc = np.argsort(betas)
    betas_asc = betas[order_asc]
    nt = len(temps)
    ns = base.n_sites

    ens_norm = str(ensemble).strip().lower()
    sectors: List[Tuple[int, int]] = []
    if ens_norm in ("fixed_sector", "fixed_sz"):
        sectors = [(base.n_up, base.n_down)]
        ens_norm = "fixed_sector"
    elif ens_norm in ("canonical", "canonical_n", "fixed_n"):
        ne = base.n_elec
        sectors = [(nu, ne - nu) for nu in range(ne + 1)]
        ens_norm = "canonical_n"
    elif ens_norm in ("grand_canonical", "grand", "gc"):
        for ne in range(ns + 1):
            for nu in range(ne + 1):
                sectors.append((nu, ne - nu))
        ens_norm = "grand_canonical"
    else:
        raise ValueError(f"Unknown ensemble {ensemble!r}; expected 'canonical_n', 'fixed_sector', or 'grand_canonical'.")

    m_norm = str(method).strip().lower()
    if m_norm == "auto":
        if not base.u1_conserved or tilted_moment:
            m_norm = "purification"
        else:
            max_dim = max(math.comb(ns, nu + nd) * math.comb(nu + nd, nu) for nu, nd in sectors)
            max_ed_lim = MAX_TJ_SECTOR_ED_DIM_CPP if (use_cpp and HAS_TJ_CPP) else MAX_TJ_SECTOR_ED_DIM_PY
            if max_dim <= 1600:
                m_norm = "exact_gibbs"
            elif max_dim <= max_ed_lim:
                m_norm = "ctpq"
            else:
                m_norm = "purification"

    if tilted_moment and (m_norm != "purification" or ens_norm == "fixed_sector"):
        raise SolverRefusalError(
            f"The z row of the g tensor {[float(x) for x in g_tensor[2]]} has in-plane entries, so in a field the moment along z does not "
            "conserve S^z: use method='purification' with ensemble='canonical_n' or 'grand_canonical', or give g_z.",
            {"reason": "moment_along_z_breaks_u1_sz", "g_z_row": [float(x) for x in g_tensor[2]], "method": m_norm},
        )

    if m_norm == "purification":
        return _run_tj_purification_thermodynamics_impl(
            base,
            temps,
            ens_norm=ens_norm,
            energy_scale_meV=escale,
            g_tensor=g_tensor,
            chi_max=chi_max,
            ancilla_gauge=ancilla_gauge,
            evolver=evolver,
            dbeta_max=dbeta_max,
            n_disentangle_iters=n_disentangle_iters,
            optimize_1d_ordering=optimize_1d_ordering,
            compress_mpo=compress_mpo,
            compute_pairing=compute_pairing,
            finite_field_delta_T=finite_field_delta_T,
            use_cpp=use_cpp,
            t0=t0,
        )

    if not base.u1_conserved:
        raise SolverRefusalError(
            "run_tj_thermodynamics with 'exact_gibbs' or 'ctpq' requires U(1) conservation (hx == 0); "
            "use method='purification' when hx != 0.",
            {"reason": "broken_u1_sz", "hx": base.hx, "method": m_norm},
        )

    if m_norm == "exact_gibbs":
        # Exact full spectrum across sectors + ensemble-averaged 1-RDM Wick-subtracted pairing
        sec_evals: List[np.ndarray] = []
        sec_sz_tot: List[float] = []
        sec_g_up: List[np.ndarray] = []
        sec_g_dn: List[np.ndarray] = []
        sec_par_raw: List[np.ndarray] = []
        sec_perp_raw: List[np.ndarray] = []
        sec_rung_raw: List[np.ndarray] = []

        in_bonds = base.intralayer_nn_bonds()
        v_rungs = base.interlayer_vertical_rungs()
        par_pairs = [
            (i, j)
            for i in range(len(in_bonds))
            for j in range(i + 1, len(in_bonds))
            if in_bonds[i][2] == in_bonds[j][2]
            and len({in_bonds[i][0], in_bonds[i][1], in_bonds[j][0], in_bonds[j][1]}) == 4
            and in_bonds[i][3] == in_bonds[j][3]
        ]
        perp_pairs = [
            (i, j)
            for i in range(len(in_bonds))
            for j in range(i + 1, len(in_bonds))
            if in_bonds[i][2] == in_bonds[j][2]
            and len({in_bonds[i][0], in_bonds[i][1], in_bonds[j][0], in_bonds[j][1]}) == 4
            and {in_bonds[i][3], in_bonds[j][3]} == {"x", "y"}
        ]
        rung_pairs = [
            (i, j)
            for i in range(len(v_rungs))
            for j in range(i + 1, len(v_rungs))
            if v_rungs[i][4] == v_rungs[j][4]
            and len({v_rungs[i][0], v_rungs[i][1], v_rungs[j][0], v_rungs[j][1]}) == 4
        ]

        for nu, nd in sectors:
            ops_s = base._build_sector_operator_py(nu, nd)
            ds = ops_s["dim"]
            eye = np.eye(ds, dtype=np.float64)
            h_mat = np.column_stack([ops_s["matvec"](eye[:, j]) for j in range(ds)])
            h_mat = 0.5 * (h_mat + h_mat.T) * escale
            ew, ev = np.linalg.eigh(h_mat)
            sec_evals.append(ew)
            sec_sz_tot.append(0.5 * float(nu - nd))

            gu_e = np.zeros((ds, ns, ns), dtype=np.float64)
            gd_e = np.zeros((ds, ns, ns), dtype=np.float64)
            pr_e = np.zeros(ds, dtype=np.float64)
            pe_e = np.zeros(ds, dtype=np.float64)
            ru_e = np.zeros(ds, dtype=np.float64)
            for m_i in range(ds):
                ob_m = base._evaluate_wavefunction_observables_py(
                    ops_s, ev[:, m_i], compute_pairing=bool(par_pairs or perp_pairs or rung_pairs)
                )
                gu_e[m_i] = np.asarray(ob_m["one_rdm_up"], dtype=np.float64)
                gd_e[m_i] = np.asarray(ob_m["one_rdm_dn"], dtype=np.float64)
                if par_pairs or perp_pairs:
                    ibr = np.asarray(ob_m["pair_intralayer_bond_matrix_raw"], dtype=np.float64)
                    if par_pairs:
                        pr_e[m_i] = float(np.mean([ibr[a, b] for a, b in par_pairs]))
                    if perp_pairs:
                        pe_e[m_i] = float(np.mean([ibr[a, b] for a, b in perp_pairs]))
                if rung_pairs:
                    vrr = np.asarray(ob_m["pair_interlayer_rung_matrix_raw"], dtype=np.float64)
                    ru_e[m_i] = float(np.mean([vrr[a, b] for a, b in rung_pairs]))
            sec_g_up.append(gu_e)
            sec_g_dn.append(gd_e)
            sec_par_raw.append(pr_e)
            sec_perp_raw.append(pe_e)
            sec_rung_raw.append(ru_e)

        e_min = min(float(ew[0]) for ew in sec_evals)
        u_out = np.zeros(nt, dtype=np.float64)
        f_out = np.zeros(nt, dtype=np.float64)
        s_out = np.zeros(nt, dtype=np.float64)
        dens_out = np.zeros(nt, dtype=np.float64)
        cv_out = np.zeros(nt, dtype=np.float64)
        chi_out = np.zeros(nt, dtype=np.float64)
        p_par_out = np.zeros(nt, dtype=np.float64)
        p_perp_out = np.zeros(nt, dtype=np.float64)
        p_rung_out = np.zeros(nt, dtype=np.float64)

        for ti in range(nt):
            bt = float(betas[ti])
            z_sum = 0.0
            e_sum = 0.0
            e2_sum = 0.0
            sz_sum = 0.0
            sz2_sum = 0.0
            gu_th = np.zeros((ns, ns), dtype=np.float64)
            gd_th = np.zeros((ns, ns), dtype=np.float64)
            pr_th = 0.0
            pe_th = 0.0
            ru_th = 0.0
            for si, ew in enumerate(sec_evals):
                w = np.exp(-bt * (ew - e_min))
                zw = float(np.sum(w))
                z_sum += zw
                e_sum += float(np.dot(w, ew))
                e2_sum += float(np.dot(w, ew * ew))
                szt = sec_sz_tot[si]
                sz_sum += zw * szt
                sz2_sum += zw * (szt * szt)
                gu_th += np.tensordot(w, sec_g_up[si], axes=([0], [0]))
                gd_th += np.tensordot(w, sec_g_dn[si], axes=([0], [0]))
                pr_th += float(np.dot(w, sec_par_raw[si]))
                pe_th += float(np.dot(w, sec_perp_raw[si]))
                ru_th += float(np.dot(w, sec_rung_raw[si]))

            ln_z_ti = math.log(z_sum) - bt * e_min
            e_avg = e_sum / z_sum
            e2_avg = e2_sum / z_sum
            var_e = max(0.0, e2_avg - e_avg * e_avg)
            u_out[ti] = e_avg / float(ns)
            f_out[ti] = (-ln_z_ti / bt) / float(ns)
            s_out[ti] = (R_GAS_J_PER_MOL_K / float(ns)) * max(0.0, ln_z_ti + bt * e_avg)
            cv_out[ti] = (KB_MEV_PER_K * bt * bt * var_e / float(ns)) * (R_GAS_J_PER_MOL_K / KB_MEV_PER_K)
            sz_avg = sz_sum / z_sum
            var_sz = max(0.0, sz2_sum / z_sum - sz_avg * sz_avg)
            chi_ion = bt * (float(g_z) ** 2) * var_sz / float(ns)
            chi_out[ti] = CHI_ION_MEV_TO_EMU_PER_MOL * chi_ion

            gu_th /= z_sum
            gd_th /= z_sum
            dens_out[ti] = float(np.trace(gu_th + gd_th)) / float(ns)

            def _w_th(a: int, b: int, c: int, d: int) -> float:
                return 0.5 * (
                    gu_th[a, c] * gd_th[b, d]
                    + gu_th[a, d] * gd_th[b, c]
                    + gu_th[b, c] * gd_th[a, d]
                    + gu_th[b, d] * gd_th[a, c]
                )

            if par_pairs:
                w_par = float(np.mean([_w_th(in_bonds[i][0], in_bonds[i][1], in_bonds[j][0], in_bonds[j][1]) for i, j in par_pairs]))
                p_par_out[ti] = (pr_th / z_sum) - w_par
            if perp_pairs:
                w_perp = float(np.mean([_w_th(in_bonds[i][0], in_bonds[i][1], in_bonds[j][0], in_bonds[j][1]) for i, j in perp_pairs]))
                p_perp_out[ti] = (pe_th / z_sum) - w_perp
            if rung_pairs:
                w_rung = float(np.mean([_w_th(v_rungs[i][0], v_rungs[i][1], v_rungs[j][0], v_rungs[j][1]) for i, j in rung_pairs]))
                p_rung_out[ti] = (ru_th / z_sum) - w_rung

        z_err = np.zeros(nt, dtype=np.float64)
        return TJThermodynamicsResult(
            method="exact_gibbs",
            ensemble=ens_norm,
            backend_used="python_numpy",
            num_sites=ns,
            temperatures_K=temps,
            betas_meV_inv=betas,
            internal_energy_per_site_meV=u_out,
            internal_energy_per_site_err_meV=z_err,
            specific_heat_J_per_mol_K=cv_out,
            specific_heat_err_J_per_mol_K=z_err.copy(),
            chi_spin_zz_emu_per_mol=chi_out,
            chi_spin_zz_err_emu_per_mol=z_err.copy(),
            pair_intralayer_parallel_conn=p_par_out,
            pair_intralayer_perp_conn=p_perp_out,
            pair_interlayer_rung_conn=p_rung_out,
            wall_time_s=time.perf_counter() - t0,
            entropy_J_per_mol_K=s_out,
            free_energy_per_site_meV=f_out,
            electron_density_per_site=dens_out,
        )

    if m_norm != "ctpq":
        raise ValueError(f"Unknown method {method!r}; expected 'auto', 'exact_gibbs', 'ctpq', or 'purification'.")

    # Bessel-Chebyshev multi-sector `cTPQ` (`O(D)` memory, with optional low-eigenstate deflation
    # and Leave-One-Out Jackknife 1-sigma errors)
    nr = max(2, int(n_samples))
    n_def_req = max(0, int(n_deflate))
    rng = np.random.default_rng(int(seed))
    # Track per-(sample, temp) and per-temp exact-deflated maximum log-weights for log-sum-exp stabilization
    log_z_samp = np.full((nr, nt), -np.inf, dtype=np.float64)
    log_z_exact = np.full(nt, -np.inf, dtype=np.float64)
    sec_records: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    exact_records: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    in_bonds = base.intralayer_nn_bonds()
    v_rungs = base.interlayer_vertical_rungs()
    par_pairs = [
        (i, j)
        for i in range(len(in_bonds))
        for j in range(i + 1, len(in_bonds))
        if in_bonds[i][2] == in_bonds[j][2]
        and len({in_bonds[i][0], in_bonds[i][1], in_bonds[j][0], in_bonds[j][1]}) == 4
        and in_bonds[i][3] == in_bonds[j][3]
    ]
    perp_pairs = [
        (i, j)
        for i in range(len(in_bonds))
        for j in range(i + 1, len(in_bonds))
        if in_bonds[i][2] == in_bonds[j][2]
        and len({in_bonds[i][0], in_bonds[i][1], in_bonds[j][0], in_bonds[j][1]}) == 4
        and {in_bonds[i][3], in_bonds[j][3]} == {"x", "y"}
    ]
    rung_pairs = [
        (i, j)
        for i in range(len(v_rungs))
        for j in range(i + 1, len(v_rungs))
        if v_rungs[i][4] == v_rungs[j][4]
        and len({v_rungs[i][0], v_rungs[i][1], v_rungs[j][0], v_rungs[j][1]}) == 4
    ]

    can_cpp = bool(use_cpp and HAS_TJ_CPP and hasattr(_cpp, "apply_tj_hamiltonian_cpp"))
    cargs = base._pack_cpp_args() if can_cpp else {}
    backend_used = "cpp20_kamestm" if can_cpp else "python_numpy"

    for nu, nd in sectors:
        ops_s = base._build_sector_operator_py(nu, nd)
        ds = ops_s["dim"]
        szt = 0.5 * float(nu - nd)

        if can_cpp and ds >= 64:
            def _mv_mev(v_in: np.ndarray, _nu: int = nu, _nd: int = nd) -> np.ndarray:
                v_re = np.real(v_in).astype(np.float64, copy=False)
                out_re = _cpp.apply_tj_hamiltonian_cpp(
                    cargs["n_sites"],
                    int(_nu),
                    int(_nd),
                    cargs["hop_bonds"],
                    cargs["hop_amps"],
                    cargs["exch_bonds"],
                    cargs["exch_amps"],
                    cargs["dens_bonds"],
                    cargs["dens_amps"],
                    cargs["alpha_nn"],
                    cargs["three_triples"],
                    cargs["three_amps"],
                    cargs["site_potentials"],
                    cargs["site_hz"],
                    v_re,
                )
                return escale * out_re
        else:
            def _mv_mev(v_in: np.ndarray, _op: Any = ops_s["matvec"]) -> np.ndarray:
                return escale * _op(np.real(v_in).astype(np.float64, copy=False))

        l_lo, l_hi = _estimate_spectral_bounds_3term_py(
            lambda z: _mv_mev(np.real(z)).astype(np.complex128), ds, rng, n_steps=min(28, ds)
        )
        c_mid = 0.5 * (l_lo + l_hi)
        hw = max(0.5, 0.5 * (l_hi - l_lo))

        # Optional low-eigenstate deflation per sector (exact low-T Boltzmann weights + orthogonal-complement cTPQ)
        v_def: np.ndarray | None = None
        e_def = np.zeros(0, dtype=np.float64)
        k_def = min(n_def_req, ds)
        if k_def > 0:
            if ds <= max(32, 2 * k_def):
                eye_s = np.eye(ds, dtype=np.float64)
                h_s = np.column_stack([_mv_mev(eye_s[:, j]) for j in range(ds)])
                h_s = 0.5 * (h_s + h_s.T)
                ew_s, ev_s = np.linalg.eigh(h_s)
                e_def = ew_s
                v_def = ev_s
            else:
                m_lan = min(ds, max(36, 6 * k_def))
                q_mat = np.zeros((ds, m_lan), dtype=np.float64)
                alpha_l = np.zeros(m_lan, dtype=np.float64)
                beta_l = np.zeros(max(0, m_lan - 1), dtype=np.float64)
                v0 = rng.standard_normal(ds)
                v0 /= max(1.0e-30, float(np.linalg.norm(v0)))
                q_mat[:, 0] = v0
                m_eff = 0
                for j_l in range(m_lan):
                    w_l = _mv_mev(q_mat[:, j_l])
                    if j_l > 0:
                        w_l = w_l - beta_l[j_l - 1] * q_mat[:, j_l - 1]
                    al_j = float(np.dot(q_mat[:, j_l], w_l))
                    alpha_l[j_l] = al_j
                    w_l = w_l - al_j * q_mat[:, j_l]
                    # Full reorthogonalization (two passes for numerical stability)
                    if j_l > 0:
                        proj = q_mat[:, : j_l + 1].T @ w_l
                        w_l = w_l - q_mat[:, : j_l + 1] @ proj
                        proj2 = q_mat[:, : j_l + 1].T @ w_l
                        w_l = w_l - q_mat[:, : j_l + 1] @ proj2
                    m_eff = j_l + 1
                    if j_l + 1 < m_lan:
                        bn = float(np.linalg.norm(w_l))
                        if bn <= 1.0e-12 * max(1.0, hw):
                            break
                        beta_l[j_l] = bn
                        q_mat[:, j_l + 1] = w_l / bn
                if m_eff > 0:
                    t_mat = np.diag(alpha_l[:m_eff])
                    if m_eff > 1:
                        off = beta_l[: m_eff - 1]
                        t_mat += np.diag(off, 1) + np.diag(off, -1)
                    ew_t, ev_t = np.linalg.eigh(t_mat)
                    kept_v: List[np.ndarray] = []
                    for j_k in range(min(k_def, m_eff)):
                        vj = q_mat[:, :m_eff] @ ev_t[:, j_k]
                        nrm_v = float(np.linalg.norm(vj))
                        if nrm_v <= 1.0e-15:
                            continue
                        vj /= nrm_v
                        res = float(np.linalg.norm(_mv_mev(vj) - ew_t[j_k] * vj))
                        if res <= 1.0e-5 * max(1.0, hw):
                            kept_v.append(vj)
                    if kept_v:
                        v_raw = np.column_stack(kept_v)
                        v_def, _ = np.linalg.qr(v_raw, mode="reduced")
                        hv_def = np.column_stack([_mv_mev(v_def[:, j]) for j in range(v_def.shape[1])])
                        h_sub = 0.5 * (v_def.T @ hv_def + (v_def.T @ hv_def).T)
                        e_def, u_sub = np.linalg.eigh(h_sub)
                        v_def = v_def @ u_sub

        k_keep = int(e_def.size)
        if k_keep > 0 and v_def is not None:
            gu_d = np.zeros((k_keep, ns, ns), dtype=np.float64)
            gd_d = np.zeros((k_keep, ns, ns), dtype=np.float64)
            pr_d = np.zeros(k_keep, dtype=np.float64)
            pe_d = np.zeros(k_keep, dtype=np.float64)
            ru_d = np.zeros(k_keep, dtype=np.float64)
            for m_i in range(k_keep):
                ob_m = base._evaluate_wavefunction_observables_py(
                    ops_s, v_def[:, m_i], compute_pairing=bool(par_pairs or perp_pairs or rung_pairs)
                )
                gu_d[m_i] = np.asarray(ob_m["one_rdm_up"], dtype=np.float64)
                gd_d[m_i] = np.asarray(ob_m["one_rdm_dn"], dtype=np.float64)
                if par_pairs or perp_pairs:
                    ibr = np.asarray(ob_m["pair_intralayer_bond_matrix_raw"], dtype=np.float64)
                    if par_pairs:
                        pr_d[m_i] = float(np.mean([ibr[a, b] for a, b in par_pairs]))
                    if perp_pairs:
                        pe_d[m_i] = float(np.mean([ibr[a, b] for a, b in perp_pairs]))
                if rung_pairs:
                    vrr = np.asarray(ob_m["pair_interlayer_rung_matrix_raw"], dtype=np.float64)
                    ru_d[m_i] = float(np.mean([vrr[a, b] for a, b in rung_pairs]))
            exact_records.append((szt, e_def, gu_d, gd_d, pr_d, pe_d, ru_d))
            e_min_d = float(np.min(e_def))
            log_z_exact = np.maximum(log_z_exact, -betas * e_min_d)

        dim_rem = ds - k_keep
        if dim_rem <= 0:
            continue

        logw_rt = np.zeros((nr, nt), dtype=np.float64)
        e1_rt = np.zeros((nr, nt), dtype=np.float64)
        e2_rt = np.zeros((nr, nt), dtype=np.float64)
        gu_rt = np.zeros((nr, nt, ns, ns), dtype=np.float64)
        gd_rt = np.zeros((nr, nt, ns, ns), dtype=np.float64)
        pr_rt = np.zeros((nr, nt), dtype=np.float64)
        pe_rt = np.zeros((nr, nt), dtype=np.float64)
        ru_rt = np.zeros((nr, nt), dtype=np.float64)

        for r_i in range(nr):
            psi = rng.standard_normal(ds)
            if v_def is not None:
                psi = psi - v_def @ (v_def.T @ psi)
            psi /= max(1.0e-30, float(np.linalg.norm(psi)))
            # Recall <0|0> = 1 in the orthogonal complement implies Tr_rem(e^{-beta H}) ~ dim_rem * <0|e^{-beta H}|0>
            log_norm_acc = 0.5 * math.log(float(dim_rem))
            b_prev = 0.0
            for step_i, idx_orig in enumerate(order_asc):
                bt_cur = float(betas_asc[step_i])
                d_bt = bt_cur - b_prev
                b_prev = bt_cur
                if d_bt > 1.0e-15:
                    # Substep Chebyshev propagation so alpha_sub = 0.5 * d_sub * hw <= 2.5 (prevents low-T overflow)
                    alpha_tot = 0.5 * d_bt * hw
                    n_sub = max(1, int(math.ceil(alpha_tot / 2.5)))
                    d_sub = d_bt / float(n_sub)
                    alpha_sub = 0.5 * d_sub * hw
                    coeffs = _scaled_bessel_i_series_py(alpha_sub)
                    for _ in range(n_sub):
                        t_km2 = psi
                        out_p = coeffs[0] * t_km2
                        if len(coeffs) > 1:
                            t_km1 = (_mv_mev(t_km2) - c_mid * t_km2) / hw
                            out_p = out_p - (2.0 * coeffs[1]) * t_km1
                            for k_c in range(2, len(coeffs)):
                                t_k = (2.0 / hw) * (_mv_mev(t_km1) - c_mid * t_km1) - t_km2
                                sgn_k = -1.0 if (k_c & 1) else 1.0
                                out_p = out_p + (2.0 * sgn_k * coeffs[k_c]) * t_k
                                t_km2, t_km1 = t_km1, t_k
                        if v_def is not None:
                            out_p = out_p - v_def @ (v_def.T @ out_p)
                        nrm_p = max(1.0e-300, float(np.linalg.norm(out_p)))
                        psi = out_p / nrm_p
                        log_norm_acc += -0.5 * d_sub * (c_mid - hw) + math.log(nrm_p)

                h_psi = _mv_mev(psi)
                logw_rt[r_i, idx_orig] = 2.0 * log_norm_acc
                e1_rt[r_i, idx_orig] = float(np.dot(psi, h_psi))
                e2_rt[r_i, idx_orig] = float(np.dot(h_psi, h_psi))
                ob = base._evaluate_wavefunction_observables_py(
                    ops_s, psi, compute_pairing=bool(par_pairs or perp_pairs or rung_pairs)
                )
                gu_rt[r_i, idx_orig] = np.asarray(ob["one_rdm_up"], dtype=np.float64)
                gd_rt[r_i, idx_orig] = np.asarray(ob["one_rdm_dn"], dtype=np.float64)
                if par_pairs or perp_pairs:
                    ibr = np.asarray(ob["pair_intralayer_bond_matrix_raw"], dtype=np.float64)
                    if par_pairs:
                        pr_rt[r_i, idx_orig] = float(np.mean([ibr[a, b] for a, b in par_pairs]))
                    if perp_pairs:
                        pe_rt[r_i, idx_orig] = float(np.mean([ibr[a, b] for a, b in perp_pairs]))
                if rung_pairs:
                    vrr = np.asarray(ob["pair_interlayer_rung_matrix_raw"], dtype=np.float64)
                    ru_rt[r_i, idx_orig] = float(np.mean([vrr[a, b] for a, b in rung_pairs]))

        log_z_samp = np.maximum(log_z_samp, logw_rt)
        sec_records.append((szt, logw_rt, e1_rt, e2_rt, gu_rt, gd_rt, pr_rt, pe_rt, ru_rt))

    # Leave-One-Out Jackknife across `nr` cTPQ realizations (combining exact deflated eigenstates + stochastic complement)
    def _eval_subset(mask_r: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u_v = np.zeros(nt, dtype=np.float64)
        cv_v = np.zeros(nt, dtype=np.float64)
        ch_v = np.zeros(nt, dtype=np.float64)
        pp_v = np.zeros(nt, dtype=np.float64)
        pe_v = np.zeros(nt, dtype=np.float64)
        pr_v = np.zeros(nt, dtype=np.float64)
        nr_sub = max(1, int(np.sum(mask_r)))
        for ti in range(nt):
            bt = float(betas[ti])
            lmax_s = float(np.max(log_z_samp[mask_r, ti])) if sec_records else -np.inf
            lmax_e = float(log_z_exact[ti]) if exact_records else -np.inf
            lmax = max(lmax_s, lmax_e)
            z_s = 0.0
            e1_s = 0.0
            e2_s = 0.0
            sz1_s = 0.0
            sz2_s = 0.0
            gu_s = np.zeros((ns, ns), dtype=np.float64)
            gd_s = np.zeros((ns, ns), dtype=np.float64)
            par_s = 0.0
            perp_s = 0.0
            rung_s = 0.0
            for szt, e_d, gu_d, gd_d, pr_d, pe_d, ru_d in exact_records:
                w_d = np.exp(-bt * e_d - lmax)
                ws = float(np.sum(w_d))
                z_s += ws
                e1_s += float(np.dot(w_d, e_d))
                e2_s += float(np.dot(w_d, e_d * e_d))
                sz1_s += ws * szt
                sz2_s += ws * (szt * szt)
                gu_s += np.tensordot(w_d, gu_d, axes=([0], [0]))
                gd_s += np.tensordot(w_d, gd_d, axes=([0], [0]))
                par_s += float(np.dot(w_d, pr_d))
                perp_s += float(np.dot(w_d, pe_d))
                rung_s += float(np.dot(w_d, ru_d))
            for szt, lw, e1, e2, gu, gd, pr, pe, ru in sec_records:
                w_r = np.exp(lw[mask_r, ti] - lmax) / float(nr_sub)
                ws = float(np.sum(w_r))
                z_s += ws
                e1_s += float(np.dot(w_r, e1[mask_r, ti]))
                e2_s += float(np.dot(w_r, e2[mask_r, ti]))
                sz1_s += ws * szt
                sz2_s += ws * (szt * szt)
                gu_s += np.tensordot(w_r, gu[mask_r, ti], axes=([0], [0]))
                gd_s += np.tensordot(w_r, gd[mask_r, ti], axes=([0], [0]))
                par_s += float(np.dot(w_r, pr[mask_r, ti]))
                perp_s += float(np.dot(w_r, pe[mask_r, ti]))
                rung_s += float(np.dot(w_r, ru[mask_r, ti]))
            ea = e1_s / z_s
            ve = max(0.0, e2_s / z_s - ea * ea)
            u_v[ti] = ea / float(ns)
            cv_v[ti] = (KB_MEV_PER_K * bt * bt * ve / float(ns)) * (R_GAS_J_PER_MOL_K / KB_MEV_PER_K)
            sza = sz1_s / z_s
            vsz = max(0.0, sz2_s / z_s - sza * sza)
            ch_v[ti] = CHI_ION_MEV_TO_EMU_PER_MOL * (bt * (float(g_z) ** 2) * vsz / float(ns))

            gu_s /= z_s
            gd_s /= z_s

            def _wt(a: int, b: int, c: int, d: int) -> float:
                return 0.5 * (
                    gu_s[a, c] * gd_s[b, d]
                    + gu_s[a, d] * gd_s[b, c]
                    + gu_s[b, c] * gd_s[a, d]
                    + gu_s[b, d] * gd_s[a, c]
                )

            if par_pairs:
                pp_v[ti] = (par_s / z_s) - float(np.mean([_wt(in_bonds[i][0], in_bonds[i][1], in_bonds[j][0], in_bonds[j][1]) for i, j in par_pairs]))
            if perp_pairs:
                pe_v[ti] = (perp_s / z_s) - float(np.mean([_wt(in_bonds[i][0], in_bonds[i][1], in_bonds[j][0], in_bonds[j][1]) for i, j in perp_pairs]))
            if rung_pairs:
                pr_v[ti] = (rung_s / z_s) - float(np.mean([_wt(v_rungs[i][0], v_rungs[i][1], v_rungs[j][0], v_rungs[j][1]) for i, j in rung_pairs]))
        return u_v, cv_v, ch_v, pp_v, pe_v, pr_v

    full_mask = np.ones(nr, dtype=bool)
    u_full, cv_full, ch_full, pp_full, pe_full, pr_full = _eval_subset(full_mask)
    jk_u = np.zeros((nr, nt), dtype=np.float64)
    jk_cv = np.zeros((nr, nt), dtype=np.float64)
    jk_ch = np.zeros((nr, nt), dtype=np.float64)
    for r_i in range(nr):
        m_sub = full_mask.copy()
        m_sub[r_i] = False
        jk_u[r_i], jk_cv[r_i], jk_ch[r_i], _, _, _ = _eval_subset(m_sub)
    fac = float(nr - 1) / float(nr)
    u_err = np.sqrt(fac * np.sum((jk_u - np.mean(jk_u, axis=0, keepdims=True)) ** 2, axis=0))
    cv_err = np.sqrt(fac * np.sum((jk_cv - np.mean(jk_cv, axis=0, keepdims=True)) ** 2, axis=0))
    ch_err = np.sqrt(fac * np.sum((jk_ch - np.mean(jk_ch, axis=0, keepdims=True)) ** 2, axis=0))

    return TJThermodynamicsResult(
        method="ctpq",
        ensemble=ens_norm,
        backend_used=backend_used,
        num_sites=ns,
        temperatures_K=temps,
        betas_meV_inv=betas,
        internal_energy_per_site_meV=u_full,
        internal_energy_per_site_err_meV=u_err,
        specific_heat_J_per_mol_K=cv_full,
        specific_heat_err_J_per_mol_K=cv_err,
        chi_spin_zz_emu_per_mol=ch_full,
        chi_spin_zz_err_emu_per_mol=ch_err,
        pair_intralayer_parallel_conn=pp_full,
        pair_intralayer_perp_conn=pe_full,
        pair_interlayer_rung_conn=pr_full,
        wall_time_s=time.perf_counter() - t0,
    )


def compute_tj_dynamical_response(
    model_or_spec: TJLatticeModel | Any,
    q_vectors: Sequence[Sequence[float]],
    omegas_meV: Sequence[float],
    *,
    channel: str = "spin_z",
    eta_broadening_meV: float = 0.08,
    eta_meV: float | None = None,
    max_krylov: int = 100,
    seed: int = 42,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates zero-temperature continued-fraction Lanczos dynamical response on `TJLatticeModel`:
      - `channel="spin_z"`: longitudinal dynamical spin structure factor `S^{zz}(q, omega)`
        (`O_q = N^{-1/2} sum_r e^{-i q.R_r} (S_r^z - <S_r^z>)`),
      - `channel="charge"`: dynamical hole/charge structure factor `N(q, omega)`
        (`O_q = N^{-1/2} sum_r e^{-i q.R_r} (n_r - <n_r>)`),
      - `channel="electron_removal"` (`A^-_up(k, omega)` photoemission / ARPES in `(n_up - 1, n_dn)`),
      - `channel="electron_addition"` (`A^+_up(k, omega)` inverse photoemission in `(n_up + 1, n_dn)`),
      - `channel="single_particle"` (computes BOTH `A^-_up` and `A^+_up` across all spins and certifies
        the Eskes-Meinders-Sawatzky doped Mott spectral-weight transfer sum rules:
        `sum_s <int dw/(2pi) A^-_s> == 1 - x` and `sum_s <int dw/(2pi) A^+_s> == 2*x`!).

    All energies are in meV. The couplings are converted from the `energy_unit` in the metadata of the specification.
    """
    from .lab import SolverRefusalError
    from .multilayer_hubbard import _reorth_real_lanczos
    from .thermo_dynamics import _read_q_vectors

    base = model_or_spec.to_tj_model() if hasattr(model_or_spec, "to_tj_model") else model_or_spec
    if not isinstance(base, TJLatticeModel):
        raise TypeError("Expected TJLatticeModel or SpinModelSpec(family='tj_lattice')")
    base._refuse_dm("compute_tj_dynamical_response")
    if not base.u1_conserved:
        raise SolverRefusalError(
            "compute_tj_dynamical_response requires U(1) conservation (hx == 0).",
            {"reason": "broken_u1_sz", "hx": base.hx},
        )

    is_chain = not np.ptp(base.positions[:, 1:], axis=0).any()
    q_arr = _read_q_vectors(q_vectors, 1 if is_chain else 3, 3)
    nq = q_arr.shape[0]
    w_grid = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
    eta = max(1.0e-6, float(eta_meV if eta_meV is not None else eta_broadening_meV))
    ns = base.n_sites
    escale = energy_to_mev(1.0, coupling_unit(base))  # `H`, `e0` and the Krylov spectra are in the unit of the couplings

    can_cpp = bool(use_cpp and HAS_TJ_CPP and hasattr(_cpp, "apply_tj_hamiltonian_cpp"))
    cargs = base._pack_cpp_args() if can_cpp else {}

    # Ground state manifold {|Psi_0^(g)>} in `(n_up, n_down)` via exact dense eigh (`dim0 <= 2048`)
    # or orthogonal-subspace-projected full-reorthogonalization Lanczos (`dim0 > 2048`, up to `max_deg = 16`).
    ops0 = base._build_sector_operator_py(base.n_up, base.n_down)
    dim0 = int(ops0["dim"])
    if dim0 <= 2048:
        h_mat0 = ops0["build_dense"]()
        ew0_all, ev0_all = np.linalg.eigh(h_mat0)
        e0 = float(ew0_all[0])
        deg_tol = 1.0e-6 * max(1.0, abs(e0))
        gs_vecs_flat = [ev0_all[:, k].copy() for k in range(dim0) if float(ew0_all[k]) <= e0 + deg_tol]
    else:
        if can_cpp:
            def _mv0_real(vr_in: np.ndarray) -> np.ndarray:
                return np.asarray(
                    _cpp.apply_tj_hamiltonian_cpp(
                        cargs["n_sites"],
                        int(base.n_up),
                        int(base.n_down),
                        cargs["hop_bonds"],
                        cargs["hop_amps"],
                        cargs["exch_bonds"],
                        cargs["exch_amps"],
                        cargs["dens_bonds"],
                        cargs["dens_amps"],
                        cargs["alpha_nn"],
                        cargs["three_triples"],
                        cargs["three_amps"],
                        cargs["site_potentials"],
                        cargs["site_hz"],
                        np.ascontiguousarray(vr_in, dtype=np.float64),
                    ),
                    dtype=np.float64,
                )
        else:
            _mv0_real = ops0["matvec"]

        gs_vecs_flat = []
        e0 = float("inf")
        deg_tol = 1.0e-6
        max_deg_probe = min(16, dim0)
        m_lan_max = max(240, int(max_krylov))
        for k_deg in range(max_deg_probe):
            u_orth = np.stack(gs_vecs_flat, axis=0) if gs_vecs_flat else None  # (k_found, dim0)
            m_lim = min(m_lan_max, dim0 - len(gs_vecs_flat))
            if m_lim <= 0:
                break
            rng_k = np.random.default_rng(int(seed) + 1009 * k_deg)
            v0 = rng_k.standard_normal(dim0)
            if u_orth is not None:
                v0 = v0 - (u_orth @ v0) @ u_orth
                v0 = v0 - (u_orth @ v0) @ u_orth
            nrm0 = float(np.linalg.norm(v0))
            if nrm0 <= 1.0e-12:
                break
            v0 /= nrm0

            v_basis = np.empty((m_lim, dim0), dtype=np.float64)
            al_vec = np.zeros(m_lim, dtype=np.float64)
            be_vec = np.zeros(m_lim, dtype=np.float64)
            v_basis[0] = v0
            prev_e = float("inf")
            k_used = m_lim
            for j in range(m_lim):
                if (j & 7) == 0:
                    stm_check_stopped()
                w = _mv0_real(v_basis[j])
                if u_orth is not None:
                    w = w - (u_orth @ w) @ u_orth
                if j > 0:
                    w = w - be_vec[j - 1] * v_basis[j - 1]
                aj = float(np.dot(v_basis[j], w))
                al_vec[j] = aj
                w = w - aj * v_basis[j]
                # Full twice-is-enough reorthogonalization against Krylov basis AND all found ground vectors
                w = w - (v_basis[: j + 1] @ w) @ v_basis[: j + 1]
                if u_orth is not None:
                    w = w - (u_orth @ w) @ u_orth
                w = w - (v_basis[: j + 1] @ w) @ v_basis[: j + 1]
                if u_orth is not None:
                    w = w - (u_orth @ w) @ u_orth
                bj = float(np.linalg.norm(w))
                if (j >= 10 and j % 5 == 0) or bj < 1.0e-13 or j == m_lim - 1:
                    t_sub = np.diag(al_vec[: j + 1])
                    if j > 0:
                        idx_t = np.arange(j)
                        t_sub[idx_t, idx_t + 1] = be_vec[:j]
                        t_sub[idx_t + 1, idx_t] = be_vec[:j]
                    te_sub, tv_sub = np.linalg.eigh(t_sub)
                    cur_e = float(te_sub[0])
                    res_est = bj * abs(float(tv_sub[j, 0]))
                    scale_e = max(1.0, abs(cur_e))
                    if bj < 1.0e-13 or (res_est <= 1.0e-11 * scale_e and abs(cur_e - prev_e) <= 1.0e-12 * scale_e) or j == m_lim - 1:
                        k_used = j + 1
                        break
                    prev_e = cur_e
                if j + 1 < m_lim:
                    be_vec[j] = bj
                    v_basis[j + 1] = w / bj

            t_fin = np.diag(al_vec[:k_used])
            if k_used > 1:
                idx_f = np.arange(k_used - 1)
                t_fin[idx_f, idx_f + 1] = be_vec[: k_used - 1]
                t_fin[idx_f + 1, idx_f] = be_vec[: k_used - 1]
            _, tv_fin = np.linalg.eigh(t_fin)
            vk = tv_fin[:, 0] @ v_basis[:k_used]
            if u_orth is not None:
                vk = vk - (u_orth @ vk) @ u_orth
                vk = vk - (u_orth @ vk) @ u_orth
            nk = float(np.linalg.norm(vk))
            if nk <= 1.0e-10:
                break
            vk /= nk
            ek_true = float(np.dot(vk, _mv0_real(vk)))
            if k_deg == 0:
                e0 = ek_true
                deg_tol = 1.0e-6 * max(1.0, abs(e0))
                gs_vecs_flat = [vk]
            elif ek_true < e0 - deg_tol:
                e0 = ek_true
                deg_tol = 1.0e-6 * max(1.0, abs(e0))
                gs_vecs_flat = [vk]
            elif ek_true <= e0 + deg_tol:
                gs_vecs_flat.append(vk)
            else:
                break
        if len(gs_vecs_flat) > 1:
            q_gs, _ = np.linalg.qr(np.column_stack(gs_vecs_flat), mode="reduced")
            gs_vecs_flat = [q_gs[:, c].copy() for c in range(q_gs.shape[1])]
        _ = _reorth_real_lanczos
    gs_deg = max(1, len(gs_vecs_flat))
    gs_psis = [v.reshape(ops0["d_occ"], ops0["d_spin"]) for v in gs_vecs_flat]
    psi0 = gs_psis[0]
    if gs_deg > 1:
        import warnings as _warnings

        _warnings.warn(
            f"t-J ground state is {gs_deg}-fold degenerate (E0={escale * e0:.6f} meV); "
            "averaging dynamical response over the full degenerate ground manifold.",
            UserWarning,
            stacklevel=2,
        )

    def _make_complex_mv(nu_t: int, nd_t: int) -> Tuple[Dict[str, Any], Callable[[np.ndarray], np.ndarray]]:
        ops_t = ops0 if (nu_t == base.n_up and nd_t == base.n_down) else base._build_sector_operator_py(nu_t, nd_t)
        if can_cpp and ops_t["dim"] >= 64:
            def _cmv(vc: np.ndarray) -> np.ndarray:
                vr = np.ascontiguousarray(np.real(vc), dtype=np.float64)
                vi = np.ascontiguousarray(np.imag(vc), dtype=np.float64)
                yr = _cpp.apply_tj_hamiltonian_cpp(
                    cargs["n_sites"], int(nu_t), int(nd_t),
                    cargs["hop_bonds"], cargs["hop_amps"], cargs["exch_bonds"], cargs["exch_amps"],
                    cargs["dens_bonds"], cargs["dens_amps"], cargs["alpha_nn"],
                    cargs["three_triples"], cargs["three_amps"], cargs["site_potentials"], cargs["site_hz"], vr,
                )
                if float(np.max(np.abs(vi))) <= 1.0e-30:
                    return yr.astype(np.complex128)
                yi = _cpp.apply_tj_hamiltonian_cpp(
                    cargs["n_sites"], int(nu_t), int(nd_t),
                    cargs["hop_bonds"], cargs["hop_amps"], cargs["exch_bonds"], cargs["exch_amps"],
                    cargs["dens_bonds"], cargs["dens_amps"], cargs["alpha_nn"],
                    cargs["three_triples"], cargs["three_amps"], cargs["site_potentials"], cargs["site_hz"], vi,
                )
                return yr + 1j * yi
            return ops_t, _cmv
        return ops_t, lambda vc: ops_t["matvec"](np.real(vc)) + 1j * ops_t["matvec"](np.imag(vc))

    def _continued_fraction_spectrum(
        mv_c: Callable[[np.ndarray], np.ndarray],
        phi_vec: np.ndarray,
        *,
        sign_omega: float = +1.0,
    ) -> Tuple[np.ndarray, float]:
        norm2 = float(np.real(np.vdot(phi_vec, phi_vec)))
        if norm2 <= 1.0e-28 or len(phi_vec) == 0:
            return np.zeros_like(w_grid), 0.0
        dim_t = len(phi_vec)
        m_k = min(int(max_krylov), dim_t)
        V = np.empty((m_k, dim_t), dtype=np.complex128)
        al = np.zeros(m_k, dtype=np.float64)
        be = np.zeros(m_k, dtype=np.float64)
        V[0] = phi_vec / math.sqrt(norm2)
        k_act = m_k
        for j in range(m_k):
            w = mv_c(V[j])
            if j > 0:
                w = w - be[j - 1] * V[j - 1]
            aj = float(np.real(np.vdot(V[j], w)))
            al[j] = aj
            w = w - aj * V[j]
            ov = np.conj(V[: j + 1]) @ w
            w = w - ov @ V[: j + 1]
            bj = float(np.linalg.norm(w))
            if bj <= 1.0e-12 or j == m_k - 1:
                k_act = j + 1
                break
            be[j] = bj
            V[j + 1] = w / bj
        tsub = np.diag(al[:k_act])
        if k_act > 1:
            idx = np.arange(k_act - 1)
            tsub[idx, idx + 1] = be[: k_act - 1]
            tsub[idx + 1, idx] = be[: k_act - 1]
        ew, u_t = np.linalg.eigh(tsub)
        poles = sign_omega * escale * (ew - e0)
        weights = norm2 * (np.abs(u_t[0, :]) ** 2)
        # Lorentzian `2 * eta / ((w - pole)^2 + eta^2)` integrates over `dw / (2*pi)` to 1!
        diff = w_grid[:, None] - poles[None, :]
        spec = (2.0 * eta / (diff * diff + eta * eta)) @ weights
        return spec, norm2

    ch = str(channel).strip().lower()
    phases = np.exp(-1j * (q_arr @ base.positions.T)) / math.sqrt(float(ns))  # (nq, ns)

    if ch in ("spin_z", "sz", "charge", "density"):
        _, mv0_c = _make_complex_mv(base.n_up, base.n_down)
        occ_masks = ops0["occ_masks"]
        sz_slots = ops0["sz_slots"]
        occ_site_to_slot = ops0["occ_site_to_slot"]
        d_occ, d_spin = psi0.shape
        is_sz = ch in ("spin_z", "sz")

        sqw = np.zeros((nq, len(w_grid)), dtype=np.float64)
        static_sq = np.zeros(nq, dtype=np.float64)
        occ_bits = ((occ_masks[:, None] >> np.arange(ns, dtype=np.int32)[None, :]) & 1).astype(np.float64)
        # Compute basis-invariant ensemble-averaged static expectations across the full degenerate manifold
        mean_n_ens = np.zeros(ns, dtype=np.float64)
        mean_sz_ens = np.zeros(ns, dtype=np.float64)
        for psi_g in gs_psis:
            w_occ = np.sum(psi_g * psi_g, axis=1)
            mean_n_ens += (w_occ @ occ_bits) / float(gs_deg)
            if ops0["ne"] > 0:
                for oi in range(d_occ):
                    p2 = psi_g[oi] * psi_g[oi]
                    for s in range(ns):
                        r = int(occ_site_to_slot[oi, s])
                        if r >= 0:
                            mean_sz_ens[s] += float(p2 @ sz_slots[:, r]) / float(gs_deg)
        for psi_g in gs_psis:
            for iq in range(nq):
                ph = phases[iq]
                phi = np.zeros((d_occ, d_spin), dtype=np.complex128)
                if is_sz:
                    shift = complex(np.dot(ph, mean_sz_ens))
                    for oi in range(d_occ):
                        op_row = np.full(d_spin, -shift, dtype=np.complex128)
                        for s in range(ns):
                            r = int(occ_site_to_slot[oi, s])
                            if r >= 0:
                                op_row += ph[s] * sz_slots[:, r]
                        phi[oi] = op_row * psi_g[oi]
                else:
                    shift = complex(np.dot(ph, mean_n_ens))
                    op_occ = (occ_bits @ ph) - shift
                    phi = op_occ[:, None] * psi_g
                spec_g, st_g = _continued_fraction_spectrum(mv0_c, phi.reshape(-1), sign_omega=+1.0)
                sqw[iq] += spec_g / float(gs_deg)
                static_sq[iq] += st_g / float(gs_deg)

        out_dyn: Dict[str, Any] = {
            "channel": "spin_z" if is_sz else "charge",
            "q_vectors": q_arr.tolist(),
            "omegas_meV": w_grid.tolist(),
            "intensity": sqw,
            "static_structure_factor": static_sq,
            "ground_energy": escale * e0,
            "gs_degeneracy": gs_deg,
        }
        out_dyn["sqw" if is_sz else "nqw"] = sqw
        return out_dyn

    # Single-particle Gutzwiller removal `c_{k,s}` and/or addition `cdag_{k,s}`
    def _apply_gutzwiller_c(
        iq_phase: np.ndarray, *, spin_up: bool, create: bool, psi_state: np.ndarray | None = None
    ) -> Tuple[np.ndarray, int, int]:
        psi_in = psi0 if psi_state is None else psi_state
        nu_new = base.n_up + (1 if (spin_up and create) else (-1 if (spin_up and not create) else 0))
        nd_new = base.n_down + (1 if ((not spin_up) and create) else (-1 if ((not spin_up) and not create) else 0))
        if nu_new < 0 or nd_new < 0 or (nu_new + nd_new) > ns:
            return np.zeros(0, dtype=np.complex128), nu_new, nd_new
        ne_old = ops0["ne"]
        ne_new = nu_new + nd_new
        _, occ_new_map = _gosper_bitmasks(ns, ne_new)
        _, spin_new_map = _gosper_bitmasks(ne_new, nu_new)
        d_occ_n = math.comb(ns, ne_new)
        d_spin_n = math.comb(ne_new, nu_new)
        phi_out = np.zeros((d_occ_n, d_spin_n), dtype=np.complex128)

        occ_masks = ops0["occ_masks"]
        spin_masks = ops0["spin_masks"]
        occ_site_to_slot = ops0["occ_site_to_slot"]
        target_bit = 1 if spin_up else 0

        if not create:
            # Removal `sum_s conj(phase_s) \tilde{c}_{s, sigma} |Psi_0>` (note c_k = N^{-1/2} sum_r e^{-ik.r} c_r!)
            rem_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            for r_s in range(ne_old):
                bs = (spin_masks >> r_s) & 1
                valid = np.flatnonzero(bs == target_bit).astype(np.int32)
                low_m = (1 << r_s) - 1
                dst = np.array(
                    [spin_new_map[(int(spin_masks[i]) & low_m) | ((int(spin_masks[i]) >> (r_s + 1)) << r_s)] for i in valid],
                    dtype=np.int32,
                )
                rem_cache[r_s] = (valid, dst)

            for oi in range(ops0["d_occ"]):
                m = int(occ_masks[oi])
                for s in range(ns):
                    r_s = int(occ_site_to_slot[oi, s])
                    if r_s < 0:
                        continue
                    # Number of occupied sites strictly to the left of `s` is literally `r_s`!
                    jw = -1.0 if (r_s & 1) else 1.0
                    oi_n = occ_new_map[m ^ (1 << s)]
                    v_idx, dst_s = rem_cache[r_s]
                    if len(v_idx) > 0:
                        phi_out[oi_n, dst_s] += (iq_phase[s] * jw) * psi_in[oi, v_idx]
        else:
            # Addition `sum_s phase_s \tilde{c}^\dagger_{s, sigma} |Psi_0>` (`c_k^dag = N^{-1/2} sum_r e^{+ik.r} c_r^dag`)
            ins_cache: Dict[int, np.ndarray] = {}
            for r_ins in range(ne_new):
                low_m = (1 << r_ins) - 1
                ins_cache[r_ins] = np.array(
                    [
                        spin_new_map[(int(spin_masks[i]) & low_m) | (target_bit << r_ins) | ((int(spin_masks[i]) >> r_ins) << (r_ins + 1))]
                        for i in range(ops0["d_spin"])
                    ],
                    dtype=np.int32,
                )

            for oi in range(ops0["d_occ"]):
                m = int(occ_masks[oi])
                for s in range(ns):
                    if (m >> s) & 1:
                        continue
                    r_ins = (m & ((1 << s) - 1)).bit_count()
                    jw = -1.0 if (r_ins & 1) else 1.0
                    oi_n = occ_new_map[m | (1 << s)]
                    dst_s = ins_cache[r_ins]
                    phi_out[oi_n, dst_s] += (np.conj(iq_phase[s]) * jw) * psi_in[oi]

        return phi_out.reshape(-1), nu_new, nd_new

    if ch in ("electron_removal", "removal", "pes", "arpes"):
        a_minus = np.zeros((nq, len(w_grid)), dtype=np.float64)
        w_minus = np.zeros(nq, dtype=np.float64)
        mv_m = _make_complex_mv(base.n_up - 1, base.n_down)[1] if base.n_up >= 1 else None
        for psi_g in gs_psis:
            for iq in range(nq):
                phi_v, _, _ = _apply_gutzwiller_c(phases[iq], spin_up=True, create=False, psi_state=psi_g)
                if mv_m is not None and phi_v.size > 0:
                    sm_g, wm_g = _continued_fraction_spectrum(mv_m, phi_v, sign_omega=-1.0)
                    a_minus[iq] += sm_g / float(gs_deg)
                    w_minus[iq] += wm_g / float(gs_deg)
        return {
            "channel": "electron_removal",
            "q_vectors": q_arr.tolist(),
            "omegas_meV": w_grid.tolist(),
            "spectral_function": a_minus,
            "integrated_weight_per_k": w_minus,
            "ground_energy": escale * e0,
            "gs_degeneracy": gs_deg,
        }

    if ch in ("electron_addition", "addition", "ipes"):
        a_plus = np.zeros((nq, len(w_grid)), dtype=np.float64)
        w_plus = np.zeros(nq, dtype=np.float64)
        mv_p = _make_complex_mv(base.n_up + 1, base.n_down)[1] if (base.n_elec + 1 <= ns) else None
        for psi_g in gs_psis:
            for iq in range(nq):
                phi_v, _, _ = _apply_gutzwiller_c(phases[iq], spin_up=True, create=True, psi_state=psi_g)
                if mv_p is not None and phi_v.size > 0:
                    sp_g, wp_g = _continued_fraction_spectrum(mv_p, phi_v, sign_omega=+1.0)
                    a_plus[iq] += sp_g / float(gs_deg)
                    w_plus[iq] += wp_g / float(gs_deg)
        return {
            "channel": "electron_addition",
            "q_vectors": q_arr.tolist(),
            "omegas_meV": w_grid.tolist(),
            "spectral_function": a_plus,
            "integrated_weight_per_k": w_plus,
            "ground_energy": escale * e0,
            "gs_degeneracy": gs_deg,
        }

    if ch in ("single_particle", "mott_spectral_transfer", "a_total"):
        a_rem = np.zeros((nq, len(w_grid)), dtype=np.float64)
        a_add = np.zeros((nq, len(w_grid)), dtype=np.float64)
        w_rem = np.zeros(nq, dtype=np.float64)
        w_add = np.zeros(nq, dtype=np.float64)

        for spin_up in (True, False):
            nu_m = base.n_up - (1 if spin_up else 0)
            nd_m = base.n_down - (0 if spin_up else 1)
            mv_m = _make_complex_mv(nu_m, nd_m)[1] if (nu_m >= 0 and nd_m >= 0) else None
            nu_p = base.n_up + (1 if spin_up else 0)
            nd_p = base.n_down + (0 if spin_up else 1)
            mv_p = _make_complex_mv(nu_p, nd_p)[1] if (nu_p + nd_p <= ns) else None
            for psi_g in gs_psis:
                for iq in range(nq):
                    if mv_m is not None:
                        pm, _, _ = _apply_gutzwiller_c(phases[iq], spin_up=spin_up, create=False, psi_state=psi_g)
                        sm, wm = _continued_fraction_spectrum(mv_m, pm, sign_omega=-1.0)
                        a_rem[iq] += sm / float(gs_deg)
                        w_rem[iq] += wm / float(gs_deg)
                    if mv_p is not None:
                        pp, _, _ = _apply_gutzwiller_c(phases[iq], spin_up=spin_up, create=True, psi_state=psi_g)
                        sp_v, wp = _continued_fraction_spectrum(mv_p, pp, sign_omega=+1.0)
                        a_add[iq] += sp_v / float(gs_deg)
                        w_add[iq] += wp / float(gs_deg)

        x_hole = base.hole_doping
        return {
            "channel": "single_particle",
            "q_vectors": q_arr.tolist(),
            "omegas_meV": w_grid.tolist(),
            "spectral_removal": a_rem,
            "spectral_addition": a_add,
            "spectral_total": a_rem + a_add,
            "removal_weight_per_k": w_rem,
            "addition_weight_per_k": w_add,
            "mean_removal_weight_per_site": float(np.mean(w_rem)),
            "mean_addition_weight_per_site": float(np.mean(w_add)),
            "expected_mott_removal_weight_1_minus_x": 1.0 - x_hole,
            "expected_mott_addition_weight_2x": 2.0 * x_hole,
            "expected_mott_total_weight_1_plus_x": 1.0 + x_hole,
            "ground_energy": escale * e0,
            "gs_degeneracy": gs_deg,
        }

    raise ValueError(
        f"Unknown channel {channel!r}; expected 'spin_z', 'charge', 'electron_removal', 'electron_addition', or 'single_particle'."
    )
