# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Finite-Temperature Matrix Product State Purification & Ancilla-Gauge Benchmark (`equipoise.purification`)
=========================================================================================================

Implements sign-problem-free finite-temperature thermofield-double (TFD) MPS purification for
frustrated quantum spin-1/2 (`d = 2`) and Spin-1 (`d = 3`) lattice models (`SpinModelSpec`) in
pure Python + NumPy:

1. **Fused Super-Site Thermofield Double (`chi = 1` at `beta = 0`, Zero Intra-Site Bond Waste)**:
   - Pairs each physical site `p_i` (`dim = d`) with an adjacent ancilla `a_i` (`dim = d`) inside a
     4-axis super-site tensor `A[i]` of shape `(chi_L, d_phys, d_anc, chi_R)`.
   - At infinite temperature (`beta = 0`), `|TFD(0)> = (x)_{i=0}^{N-1} d^{-1/2} sum_{s=0}^{d-1} |s, s>_i`
     has **exact inter-site bond dimension `chi = 1` and `S_EE = 0`** across all `N - 1` bonds without
     requiring any `beta = 0` Bell-pair Clifford circuit (which would mix `H_phys` onto ancillas).

2. **Orthogonal Ancilla Unitary Gauges (`I_phys (x) W_anc`, Zero Hamiltonian / MPO Growth) &
   Bilateral Choi-Conjugate Physical Frames (`U_phys (x) U_anc^*`)**:
   - Because `[H_phys (x) I_anc, I_phys (x) W_anc] == 0` identically, **any** unitary `W_anc` acting
     solely on the ancilla leg preserves `rho_phys(beta) = Tr_anc |Psi(beta)><Psi(beta)|` and leaves
     `H_phys` and its MPO bond dimension `D_H` completely untouched (`M_eff == M_0`, zero pullback):
       * `"none"` / `"standard"`: `W_anc = I` (canonical `rho^{1/2}` purification; approaches
         `|E_0>_phys (x) |E_0^*>_anc` as `T -> 0` with doubled entropy `2 S_GS` and `chi ~ chi_GS^2`).
       * `"hauschild_u4"` (`"hauschild"`): Continuous 2-ancilla `U(d^2)` Rényi-2 entanglement
         minimization via monotone polar-factor SVD ascent (Hauschild et al., Phys. Rev. B 98, 235163
         (2018), arXiv:1711.01288), disentangling the ancilla copy `|E_0^*>_anc` toward a product state
         (`2 S_GS -> S_GS`, `chi_GS^2 -> chi_GS`).
       * `"hauschild_u1"`: `U(1)_{S^z}`-conserving continuous 2-ancilla `U(d^2)_{U(1)}` Rényi-2
         disentangler compatible with explicit `U(1)` charge-block-sparse SVD (`use_u1_symmetry=True`).
       * `"ancilla_clifford"`: Discrete 20-coset `Cl_2 / (Cl_1 x Cl_1)` ancilla-only Clifford search
         minimizing exact bipartite von Neumann entropy `S_1` (`d = 2` qubits).
       * `"ancilla_u1_clifford"`: Discrete 4-coset `U(1)`-conserving ancilla Clifford search (`d = 2`).
   - Optionally pairs with a bilateral Choi-conjugate physical `UnitaryFrame` `U_phys (x) U_anc^*`
     (e.g. `CliffordFrame.from_kitaev_flux_disentangler`): by `(U (x) U^*) |TFD(0)> == |TFD(0)>`,
     `beta = 0` remains strictly `chi = 1` while `(U^dag (x) U^T)(H (x) I)(U (x) U^*) = H_eff (x) I`
     never spreads `H` onto ancilla qubits!

3. **Imaginary-Time Evolvers Starting Cleanly From `chi = 1` & True Kubo Susceptibility `chi_{ab}(T)`**:
   - `"tebd"` / `"tebd4"`: Sequential center-tracking 2nd-order Strang and 4th-order Yoshida-Suzuki
     TEBD for nearest-neighbor 1D chains, supporting explicit `U(1)` charge-block-diagonal SVD
     (`Q_tot = sum_i (S_{p_i}^z - S_{a_i}^z) == 0`).
   - `"tdvp2"`: Symmetric 2-site imaginary-time TDVP on exact arbitrary-range / arbitrary-weight
     `LocalOperatorMPO`s for frustrated 2D cylinders (`kitaev_honeycomb`, `jkgamma_j3`, `J3 != 0`)
     without SWAP networks.
   - Evaluates `U(T)`, `F(T)`, derivative-free `S_mag(T) = R (ln Z + beta U) / N`, derivative-free
     `C_mag(T) = R beta^2 (<H^2>_T - <H>_T^2) / N`, and **`[H, M_a] != 0`-safe Kubo susceptibility**
     `chi_{ab}(T)` (using exact polynomial-time `[H, M_b] == 0` commutator detection to evaluate
     commuting axes at zero extra cost while automatically running centered finite-field linear
     response `[M_a(+dB_b) - M_a(-dB_b)] / (2 dB_b)` with 2-step linearity checks whenever
     `[H, M_b] != 0`, matching `equipoise.ftlm` units and Van Vleck `chi_VV` pullback).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .camps import (
    CL2_ENTANGLING_COSETS,
    CL2_U1_NUMBER_CONSERVING_COSETS,
    PauliSumTable,
    apply_clifford_gates_statevector,
)
from .frames import IdentityFrame, UnitaryFrame, resolve_named_frame
from .lab import SpinModelSpec, _spec_active_local_fields, build_pauli_hamiltonian
from .single_ion import spin_matrices
from .spin1 import LocalHilbertSpace, LocalOperatorMPO, safe_svd
from .stm import RunNode, scoped_solver_run, stm_check_stopped
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    MUB_MEV_PER_T,
    R_GAS_J_PER_MOL_K,
    coupling_unit,
    energy_to_mev,
    van_vleck_part,
)

try:
    import equipoise_cpp as _cpp  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - pure-Python fallback
    _cpp = None


# ============================================================================
# 1. Precomputed 2-Ancilla Clifford Unitary Tables & Polar Helpers
# ============================================================================


_CL2_20_UNITARIES: Tuple[np.ndarray, ...] = tuple(
    c.unitary_dag.copy() for c in CL2_ENTANGLING_COSETS
)
_CL2_U1_4_UNITARIES: Tuple[np.ndarray, ...] = tuple(
    c.unitary_dag.copy() for c in CL2_U1_NUMBER_CONSERVING_COSETS
)


def _polar_unitary(mat: np.ndarray) -> np.ndarray:
    u, _, vh = safe_svd(mat)
    return u @ vh


def _u1_block_sectors(u1_charges: Sequence[int]) -> List[np.ndarray]:
    """Partitions `d^2` 2-ancilla basis indices `(a_L, a_R)` by conserved sum `q(a_L) + q(a_R)`."""
    d = len(u1_charges)
    groups: Dict[int, List[int]] = {}
    for a_l in range(d):
        for a_r in range(d):
            q_sum = int(u1_charges[a_l]) + int(u1_charges[a_r])
            groups.setdefault(q_sum, []).append(a_l * d + a_r)
    return [np.asarray(idxs, dtype=np.int64) for _, idxs in sorted(groups.items())]


def _polar_unitary_u1(mat: np.ndarray, sectors: Sequence[np.ndarray]) -> np.ndarray:
    out = np.zeros_like(mat)
    for idx in sectors:
        if idx.size == 1:
            i0 = int(idx[0])
            v = mat[i0, i0]
            av = abs(v)
            out[i0, i0] = (v / av) if av > 1.0e-15 else 1.0 + 0.0j
        else:
            sub = mat[np.ix_(idx, idx)]
            out[np.ix_(idx, idx)] = _polar_unitary(sub)
    return out


# ============================================================================
# 2. Ancilla-Only Unitary Disentanglers (Hauschild U(d^2), U(1), & Clifford)
# ============================================================================


def _bipartite_renyi2_and_vn(mat_2d: np.ndarray) -> Tuple[float, float]:
    """Returns `(purity_P2 = Tr(rho^2), von_neumann_S1 = -Tr(rho ln rho))` for normalized `mat_2d`."""
    r, c = mat_2d.shape
    rho = (mat_2d @ mat_2d.conj().T) if r <= c else (mat_2d.conj().T @ mat_2d)
    rho = 0.5 * (rho + rho.conj().T)
    ew = np.linalg.eigvalsh(rho)
    ew = np.maximum(0.0, np.real(ew))
    s_tot = float(np.sum(ew))
    if s_tot > 0.0:
        ew = ew / s_tot
    p2 = float(np.sum(ew * ew))
    nz = ew[ew > 1.0e-16]
    s1 = float(-np.sum(nz * np.log(nz)))
    return p2, s1


def _find_hauschild_ancilla_unitary(
    theta_4: np.ndarray,
    *,
    u1_sectors: Sequence[np.ndarray] | None = None,
    n_iters: int = 10,
) -> Tuple[np.ndarray, bool]:
    """
    Finds `W_anc in U(d^2)` (or `U(d^2)_{U(1)}`) maximizing bipartite Rényi-2 purity
    `P_2(W) = Tr(rho_L(W)^2)` across `(I_L, a_L) | (a_R, I_R)` via Hauschild-Zaletel
    monotone polar-factor ascent (`theta_4` shape `(M_L, d, d, M_R)`, unit norm).
    """
    m_l, d, _, m_r = theta_4.shape
    d2 = d * d
    eye_d2 = np.eye(d2, dtype=np.complex128)
    # Reshape theta to (d^2, M_L * M_R) for fast (d^2, d^2) @ (d^2, M_L*M_R) trial contractions
    th_perm = np.ascontiguousarray(theta_4.transpose(1, 2, 0, 3))  # (d, d, M_L, M_R)
    th_flat = th_perm.reshape(d2, m_l * m_r)

    base_mat = theta_4.reshape(m_l * d, d * m_r)
    p2_id, s1_id = _bipartite_renyi2_and_vn(base_mat)
    if p2_id >= 1.0 - 1.0e-13:
        return eye_d2, False

    # Candidate initial seeds:
    #   1. Identity `I_{d^2}`
    #   2. Gentle U(1)-preserving imaginary-SWAP twist `exp(i * ang * SWAP)` (`sigma_x` in {|01>, |10>})
    #   3. Gentle U(1)-preserving real Givens rotation (`sigma_y` in {|01>, |10>}, breaks XX reflection saddle!)
    swap_d2 = np.eye(d2, dtype=np.complex128).reshape(d, d, d, d).transpose(1, 0, 2, 3).reshape(d2, d2)
    ang = 0.22
    u_twist = math.cos(ang) * eye_d2 + 1j * math.sin(ang) * swap_d2
    u_givens = eye_d2.copy()
    ca, sa = math.cos(ang), math.sin(ang)
    for a_p in range(d):
        for a_q in range(a_p + 1, d):
            i_pq = a_p * d + a_q
            i_qp = a_q * d + a_p
            u_givens[i_pq, i_pq] = ca
            u_givens[i_pq, i_qp] = -sa
            u_givens[i_qp, i_pq] = sa
            u_givens[i_qp, i_qp] = ca
    if u1_sectors is not None:
        u_twist = _polar_unitary_u1(u_twist, u1_sectors)

    seeds: List[np.ndarray] = [eye_d2, u_twist, u_givens]
    best_u = eye_d2
    best_p2 = p2_id

    for u_init in seeds:
        u_cur = u_init.copy()
        prev_p2 = -1.0
        for _ in range(max(1, int(n_iters))):
            # tilde_th: (d, d, M_L, M_R) -> tilde_M: (M_L * d, d * M_R)
            tilde_perm = (u_cur @ th_flat).reshape(d, d, m_l, m_r)
            tilde_m = tilde_perm.transpose(2, 0, 1, 3).reshape(m_l * d, d * m_r)
            if m_l <= m_r:
                rho_l = tilde_m @ tilde_m.conj().T
                p2_now = float(np.real(np.sum(rho_l * rho_l.conj())))
                gamma_m = rho_l @ tilde_m
            else:
                rho_r = tilde_m.conj().T @ tilde_m
                p2_now = float(np.real(np.sum(rho_r * rho_r.conj())))
                gamma_m = tilde_m @ rho_r

            # gamma_perm: (d, d, M_L, M_R) -> (d^2, M_L * M_R)
            gamma_flat = gamma_m.reshape(m_l, d, d, m_r).transpose(1, 2, 0, 3).reshape(d2, m_l * m_r)
            # E[(a_L, a_R), (a'_L, a'_R)] = sum_{I_L, I_R} Gamma_{I_L, a_L, a_R, I_R} Theta^*_{I_L, a'_L, a'_R, I_R}
            e_env = gamma_flat @ th_flat.conj().T
            u_nxt = (
                _polar_unitary_u1(e_env, u1_sectors)
                if u1_sectors is not None
                else _polar_unitary(e_env)
            )
            u_cur = u_nxt
            if abs(p2_now - prev_p2) <= 1.0e-11:
                break
            prev_p2 = p2_now

        final_m = (u_cur @ th_flat).reshape(d, d, m_l, m_r).transpose(2, 0, 1, 3).reshape(m_l * d, d * m_r)
        p2_fin, s1_fin = _bipartite_renyi2_and_vn(final_m)
        if p2_fin > best_p2 + 1.0e-10 and (s1_fin <= s1_id + 1.0e-7 or p2_fin > p2_id + 1.0e-6):
            best_p2 = p2_fin
            best_u = u_cur

    if best_u is eye_d2:
        return eye_d2, False
    return best_u, True


def _find_clifford_ancilla_unitary(
    theta_4: np.ndarray,
    *,
    u1_only: bool = False,
) -> Tuple[np.ndarray, bool]:
    """
    Discrete ancilla-only Clifford search over `CL2_ENTANGLING_COSETS` (20 cosets) or
    `CL2_U1_NUMBER_CONSERVING_COSETS` (4 cosets), minimizing exact bipartite von Neumann entropy `S_1`.
    """
    m_l, d, _, m_r = theta_4.shape
    if d != 2:
        raise ValueError(f"Qubit ancilla Clifford gauge requires d = 2 (got d = {d}).")
    u_pool = _CL2_U1_4_UNITARIES if u1_only else _CL2_20_UNITARIES
    th_flat = np.ascontiguousarray(theta_4.transpose(1, 2, 0, 3)).reshape(4, m_l * m_r)

    _, s1_best = _bipartite_renyi2_and_vn(theta_4.reshape(m_l * 2, 2 * m_r))
    u_best = u_pool[0]
    moved = False
    if s1_best <= 1.0e-12:
        return u_best, False

    for u_cand in u_pool[1:]:
        m_try = (u_cand @ th_flat).reshape(2, 2, m_l, m_r).transpose(2, 0, 1, 3).reshape(m_l * 2, 2 * m_r)
        _, s1_cand = _bipartite_renyi2_and_vn(m_try)
        if s1_cand < s1_best - 1.0e-9:
            s1_best = s1_cand
            u_best = u_cand
            moved = True
    return u_best, moved


def _apply_ancilla_disentangler_in_place(
    theta_6: np.ndarray,
    gauge: str,
    *,
    u1_sectors: Sequence[np.ndarray] | None,
    n_iters: int,
) -> Tuple[np.ndarray, bool]:
    """Applies the requested ancilla-only gauge `W_anc` to `(a_L, a_R)` of `theta_6` `(chi_L, d, d, d, d, chi_R)`."""
    if gauge in ("none", "standard", "identity"):
        return theta_6, False
    cl, d, _, _, _, cr = theta_6.shape
    # Permute (chi_L, p_L, a_L, p_R, a_R, chi_R) -> (chi_L, p_L, a_L, a_R, p_R, chi_R) -> (M_L, d, d, M_R)
    th_4 = theta_6.transpose(0, 1, 2, 4, 3, 5).reshape(cl * d, d, d, d * cr)
    nrm = float(np.linalg.norm(th_4))
    if nrm <= 1.0e-15:
        return theta_6, False
    th_4_unit = th_4 / nrm

    if gauge in ("hauschild", "hauschild_u4"):
        w_anc, moved = _find_hauschild_ancilla_unitary(th_4_unit, u1_sectors=None, n_iters=n_iters)
    elif gauge == "hauschild_u1":
        if u1_sectors is None:
            raise ValueError("hauschild_u1 requires a model with U(1) local charges.")
        w_anc, moved = _find_hauschild_ancilla_unitary(th_4_unit, u1_sectors=u1_sectors, n_iters=n_iters)
    elif gauge == "ancilla_clifford":
        w_anc, moved = _find_clifford_ancilla_unitary(th_4_unit, u1_only=False)
    elif gauge == "ancilla_u1_clifford":
        w_anc, moved = _find_clifford_ancilla_unitary(th_4_unit, u1_only=True)
    else:
        raise ValueError(
            f"Unknown ancilla_gauge {gauge!r}; expected 'none', 'hauschild_u4', 'hauschild_u1', "
            f"'ancilla_clifford', or 'ancilla_u1_clifford'."
        )

    if not moved:
        return theta_6, False
    d2 = d * d
    rot = np.einsum("ab,ibj->iaj", w_anc, th_4.reshape(cl * d, d2, d * cr))
    out = rot.reshape(cl, d, d, d, d, cr).transpose(0, 1, 2, 4, 3, 5)
    return out, True


# ============================================================================
# 3. Arbitrary-Weight Physical MPO & Exact `[H, M_a] == 0` Commutator Audit
# ============================================================================


@dataclass
class _ExtractedPhysicalHamiltonian:
    num_sites: int
    local_space: LocalHilbertSpace
    const_shift_meV: float
    onsite_ops_meV: Dict[int, np.ndarray]
    two_site_ops_meV: Dict[Tuple[int, int], np.ndarray]
    multi_site_flights_meV: List[Tuple[Tuple[int, ...], Tuple[np.ndarray, ...]]]
    mpo_meV: LocalOperatorMPO
    mag_site_ops_muB: Tuple[List[np.ndarray], ...]  # 3 lists of N (d x d) matrices (when 1-body)
    mag_mpos_muB: Tuple[LocalOperatorMPO | None, ...]  # 3 fallback MPOs when physical_frame makes M_a multi-site
    mag_commutes_with_h: Tuple[bool, bool, bool]
    is_nearest_neighbor_1d: bool
    conserves_u1_sz: bool
    energy_scale_typical_meV: float
    van_vleck_chi_emu_per_mol: np.ndarray
    mu_vv_per_site_muB: np.ndarray
    physical_frame: UnitaryFrame | None
    spin_frame: np.ndarray | None = None  # S = spin_frame S': the spin operators on the axes of the specification (t-J model)
    used_rcm_ordering: bool = False
    mps_to_orig: Tuple[int, ...] | None = None
    orig_to_mps: Tuple[int, ...] | None = None
    mpo_bond_dim_raw: int = 1
    mpo_bond_dim_compressed: int = 1
    init_tensors: List[np.ndarray] | None = None
    init_ln_z0: float | None = None
    super_site_dq: Tuple[int, ...] | None = None
    init_bond_charges: List[np.ndarray] | None = None
    # For a model whose terms are stated only in `mpo_meV` (t-J): the largest hopping or exchange, the couplings that decide the slowest
    # relaxation (`_slow_couplings`), and the largest distance between the levels of one electron spin in the field.
    largest_coupling_meV: float | None = None
    slow_couplings_meV: Tuple[float, float, Tuple[int, ...], int] = (0.0, 0.0, (), 1)
    site_levels_meV: float = 0.0


def _slow_couplings(num_sites: int, bonds: Iterable[Tuple[Sequence[int], float]]) -> Tuple[float, float, Tuple[int, ...], int]:
    """
    Two of the couplings `(sites, J)`, each 0 if there is none, the sites without any coupling, and the number of sites in the largest group
    that the couplings hold together: `(slow, between, free, largest)`.

    `slow` is the weakest of the couplings that decide how fast the spins relax. These are the strongest coupling of every spin, and the
    strongest coupling between a group of up to eight spins that stronger bonds hold together and the other spins: the levels of such a
    group are sharp, and its total spin changes only by the weaker coupling. `between` is the weakest one of those between larger groups.
    Chains or layers of that size relax mostly by themselves, so `slow` does not count it.
    """
    group, size = list(range(int(num_sites))), [1] * int(num_sites)

    def root(site: int) -> int:
        while group[site] != site:
            site = group[site]
        return site

    slow = between = math.inf
    touched: set[int] = set()
    for sites, strength in sorted(((s, float(j)) for s, j in bonds if float(j) > 0.0), key=lambda bond: -bond[1]):
        touched.update(int(site) for site in sites)
        joined = sorted({root(int(site)) for site in sites})
        if len(joined) > 1:
            if min(size[r] for r in joined) <= 8:
                slow = min(slow, strength)
            else:
                between = min(between, strength)
        for other in joined[1:]:
            group[other] = joined[0]
            size[joined[0]] += size[other]
    slow, between = (x if math.isfinite(x) else 0.0 for x in (slow, between))
    return slow, between, tuple(site for site in range(int(num_sites)) if site not in touched), max(size, default=0)


def _infinite_temperature_energy_meV(ext: "_ExtractedPhysicalHamiltonian") -> float:
    """
    `Tr(H) / d^N` [meV] of the extracted Hamiltonian, summed term by term (the `beta -> 0` limit of `<H>`).
    `const_shift_meV` alone is not this: traceful one-site terms such as `D (S^z)^2` contribute too.
    """
    d = float(ext.local_space.dim)
    tot = float(ext.const_shift_meV)
    for op in ext.onsite_ops_meV.values():
        tot += float(np.real(np.trace(op))) / d
    for op in ext.two_site_ops_meV.values():
        tot += float(np.real(np.trace(op))) / (d * d)
    for _supp, ops in ext.multi_site_flights_meV:
        prod = 1.0 + 0.0j
        for op in ops:
            prod *= np.trace(op) / d
        tot += float(np.real(prod))
    return tot


def _build_general_fsa_mpo(
    space: LocalHilbertSpace,
    num_sites: int,
    const_shift: float,
    onsite_ops: Mapping[int, np.ndarray],
    two_site_ops: Mapping[Tuple[int, int], np.ndarray],
    multi_flights: Sequence[Tuple[Tuple[int, ...], Tuple[np.ndarray, ...]]],
) -> LocalOperatorMPO:
    """Builds `LocalOperatorMPO`, using `LocalOperatorMPO.build` for 2-body models and extending to k-body Pauli strings."""
    spaces = [space] * num_sites
    if not multi_flights:
        pairs = [(i, j, mat) for (i, j), mat in sorted(two_site_ops.items())]
        return LocalOperatorMPO.build(
            spaces,
            onsite_ops,
            pairs,
            constant_shift=const_shift,
        )

    # General k-body + 2-body FSA MPO
    base_pairs = [(i, j, mat) for (i, j), mat in sorted(two_site_ops.items())]
    base_mpo = LocalOperatorMPO.build(spaces, onsite_ops, base_pairs, constant_shift=const_shift)
    # Append 1 dedicated virtual channel per multi-site product term `op_0 (x) op_1 (x) ... (x) op_{m-1}`
    d = space.dim
    id_d = np.eye(d, dtype=np.complex128)
    # Direct sum at the MPO level with multi-site rank-1 strings
    extra_onsite = {k: np.zeros((d, d), dtype=np.complex128) for k in range(num_sites)}
    active_at_cut: List[List[int]] = [[] for _ in range(num_sites + 1)]
    for f_id, (sites_tup, _) in enumerate(multi_flights):
        for b in range(sites_tup[0] + 1, sites_tup[-1] + 1):
            active_at_cut[b].append(f_id)

    new_tensors: List[np.ndarray] = []
    for k in range(num_sites):
        wb = base_mpo.tensors[k]
        dl_b, _, _, dr_b = wb.shape
        act_l = active_at_cut[k]
        act_r = active_at_cut[k + 1]
        map_l = {fid: (dl_b - 1 + idx) for idx, fid in enumerate(act_l)}
        map_r = {fid: (dr_b - 1 + idx) for idx, fid in enumerate(act_r)}
        dl_new = dl_b + len(act_l)
        dr_new = dr_b + len(act_r)
        start_l = 0 if k == 0 else (dl_new - 1)
        start_r = None if k == num_sites - 1 else (dr_new - 1)

        w = np.zeros((dl_new, d, d, dr_new), dtype=np.complex128)
        # Copy base internal channels (0 .. dl_b - 2) -> (0 .. dr_b - 2)
        in_l_end = 0 if k == 0 else (dl_b - 1)
        in_r_end = 1 if k == num_sites - 1 else (dr_b - 1)
        if in_l_end > 0 and in_r_end > 0:
            w[:in_l_end, :, :, :in_r_end] = wb[:in_l_end, :, :, :in_r_end]
        # Copy base start row -> base internal/completed columns
        b_start_l = 0 if k == 0 else (dl_b - 1)
        w[start_l, :, :, :in_r_end] = wb[b_start_l, :, :, :in_r_end]
        if start_r is not None:
            w[start_l, :, :, start_r] = id_d

        for f_id, (sites_tup, ops_tup) in enumerate(multi_flights):
            s_first, s_last = sites_tup[0], sites_tup[-1]
            if k < s_first or k > s_last:
                continue
            pos_map = {st: op_m for st, op_m in zip(sites_tup, ops_tup)}
            op_here = pos_map.get(k, id_d)
            if k == s_first:
                w[start_l, :, :, map_r[f_id]] += op_here
            elif k == s_last:
                w[map_l[f_id], :, :, 0] += op_here
            else:
                w[map_l[f_id], :, :, map_r[f_id]] += op_here
        new_tensors.append(w + 0.0 * extra_onsite[k][None, :, :, None])

    return LocalOperatorMPO(spaces=tuple(spaces), tensors=new_tensors)


def _check_one_body_sum_commutes(
    num_sites: int,
    d: int,
    onsite_ops: Mapping[int, np.ndarray],
    two_site_ops: Mapping[Tuple[int, int], np.ndarray],
    multi_flights: Sequence[Tuple[Tuple[int, ...], Tuple[np.ndarray, ...]]],
    one_body_ops: Sequence[np.ndarray],
    tol: float = 1.0e-11,
) -> bool:
    """
    Exact polynomial-time `O(N + #bonds)` test of `[H, sum_i M_i] == 0` via trace-orthogonal
    1-body and 2-body multipole decomposition (zero `d^N` matrix construction!).
    """
    if multi_flights:
        # Conservative exact check on each multi-site term support when support <= 6
        for sites_tup, ops_tup in multi_flights:
            k_len = len(sites_tup)
            if k_len > 6:
                return False
            term_mat = ops_tup[0]
            for op_m in ops_tup[1:]:
                term_mat = np.kron(term_mat, op_m)
            m_sum = np.zeros_like(term_mat)
            id_d = np.eye(d, dtype=np.complex128)
            for pos_idx, site_i in enumerate(sites_tup):
                factors = [one_body_ops[site_i] if p == pos_idx else id_d for p in range(k_len)]
                cur = factors[0]
                for fm in factors[1:]:
                    cur = np.kron(cur, fm)
                m_sum = m_sum + cur
            if float(np.linalg.norm(term_mat @ m_sum - m_sum @ term_mat, ord="fro")) > tol:
                return False

    id_d = np.eye(d, dtype=np.complex128)
    c1 = [np.zeros((d, d), dtype=np.complex128) for _ in range(num_sites)]
    for i, hi in onsite_ops.items():
        mi = one_body_ops[i]
        c1[i] = c1[i] + (hi @ mi - mi @ hi)

    for (i, j), hij in two_site_ops.items():
        m_ij = np.kron(one_body_ops[i], id_d) + np.kron(id_d, one_body_ops[j])
        comm = hij @ m_ij - m_ij @ hij  # (d^2, d^2)
        c4 = comm.reshape(d, d, d, d)
        # Partial traces: Tr_j(comm) / d and Tr_i(comm) / d
        tr_j = np.einsum("iaja->ij", c4) / float(d)
        tr_i = np.einsum("aiaj->ij", c4) / float(d)
        tr_ij = complex(np.trace(comm)) / float(d * d)
        c2_pure = comm - np.kron(tr_j, id_d) - np.kron(id_d, tr_i) + tr_ij * np.eye(d * d)
        if float(np.linalg.norm(c2_pure, ord="fro")) > tol:
            return False
        c1[i] = c1[i] + (tr_j - tr_ij * id_d)
        c1[j] = c1[j] + (tr_i - tr_ij * id_d)

    for i in range(num_sites):
        tr_1 = complex(np.trace(c1[i])) / float(d)
        if float(np.linalg.norm(c1[i] - tr_1 * id_d, ord="fro")) > tol:
            return False
    return True


def _permute_two_site_dict(
    d: int,
    two_site_ops: Mapping[Tuple[int, int], np.ndarray],
    orig_to_mps: Sequence[int],
) -> Dict[Tuple[int, int], np.ndarray]:
    out: Dict[Tuple[int, int], np.ndarray] = {}
    for (q0, q1), mat2 in two_site_ops.items():
        n0, n1 = int(orig_to_mps[int(q0)]), int(orig_to_mps[int(q1)])
        if n0 < n1:
            pair = (n0, n1)
            m_use = mat2
        else:
            pair = (n1, n0)
            m_use = mat2.reshape(d, d, d, d).transpose(1, 0, 3, 2).reshape(d * d, d * d)
        out[pair] = out.get(pair, np.zeros((d * d, d * d), dtype=np.complex128)) + m_use
    return out


def _permute_multi_flights_commuting(
    multi_flights: Sequence[Tuple[Tuple[int, ...], Tuple[np.ndarray, ...]]],
    orig_to_mps: Sequence[int],
) -> List[Tuple[Tuple[int, ...], Tuple[np.ndarray, ...]]]:
    out: List[Tuple[Tuple[int, ...], Tuple[np.ndarray, ...]]] = []
    for sites_tup, ops_tup in multi_flights:
        paired = sorted(
            [(int(orig_to_mps[int(q)]), op) for q, op in zip(sites_tup, ops_tup)],
            key=lambda x: x[0],
        )
        out.append((tuple(x[0] for x in paired), tuple(x[1] for x in paired)))
    return out


def _extract_purification_hamiltonian(
    spec: Any,
    *,
    energy_scale_meV: float,
    g_tensor_override: np.ndarray | None = None,
    van_vleck_chi_override: np.ndarray | None = None,
    include_metadata_van_vleck: bool = True,
    physical_frame: UnitaryFrame | str | None = None,
    extra_field_cubic_T: Sequence[float] | None = None,
    optimize_1d_ordering: bool | str = False,
    compress_mpo: bool = True,
    fixed_mps_to_orig: Sequence[int] | None = None,
) -> _ExtractedPhysicalHamiltonian:
    if hasattr(spec, "to_extracted_purification_hamiltonian"):
        import inspect

        fn = spec.to_extracted_purification_hamiltonian
        sig = inspect.signature(fn)
        kw: Dict[str, Any] = {
            "energy_scale_meV": energy_scale_meV,
            "g_tensor_override": g_tensor_override,
            "van_vleck_chi_override": van_vleck_chi_override,
            "include_metadata_van_vleck": include_metadata_van_vleck,
            "physical_frame": physical_frame,
            "extra_field_cubic_T": extra_field_cubic_T,
        }
        if "optimize_1d_ordering" in sig.parameters:
            kw["optimize_1d_ordering"] = optimize_1d_ordering
        if "compress_mpo" in sig.parameters:
            kw["compress_mpo"] = compress_mpo
        if "fixed_mps_to_orig" in sig.parameters:
            kw["fixed_mps_to_orig"] = fixed_mps_to_orig
        ext_custom = fn(**kw)
        if compress_mpo and ext_custom.mpo_bond_dim_raw <= 1 and ext_custom.mpo_meV.max_bond_dim > 2:
            d_raw = ext_custom.mpo_meV.max_bond_dim
            ext_custom.mpo_meV = ext_custom.mpo_meV.compress_fsa_internal()
            ext_custom.mpo_bond_dim_raw = d_raw
            ext_custom.mpo_bond_dim_compressed = ext_custom.mpo_meV.max_bond_dim
        return ext_custom
    db_vec = (
        np.asarray(extra_field_cubic_T, dtype=np.float64).reshape(3)
        if extra_field_cubic_T is not None
        else np.zeros(3, dtype=np.float64)
    )
    has_db = float(np.linalg.norm(db_vec)) > 0.0

    if spec.is_spin1:
        if physical_frame is not None and not isinstance(physical_frame, IdentityFrame):
            if not (isinstance(physical_frame, str) and physical_frame.strip().lower() in ("identity", "none", "id")):
                raise ValueError("Qubit physical UnitaryFrame is only supported on d = 2 spin-1/2 models.")
        s1_mod = spec.to_spin1_model()
        g_mat = np.asarray(g_tensor_override, dtype=np.float64).reshape(3, 3) if g_tensor_override is not None else spec.moment_g_tensor()
        vac = set(int(v) for v in spec.vacancy_sites)
        active_sites = [i for i in range(int(s1_mod.n_sites)) if i not in vac]
        n_act = len(active_sites)
        if n_act < 2:
            raise ValueError("Purification requires at least 2 active sites.")
        site_to_pos = {s: idx for idx, s in enumerate(active_sites)}
        sp_loc = LocalHilbertSpace.spin_1()
        sm = spin_matrices(1.0)
        sx, sy, sz = sm["Sx"], sm["Sy"], sm["Sz"]
        s_axes = (sx, sy, sz)

        mag_ops: Tuple[List[np.ndarray], ...] = ([], [], [])
        for alpha in range(3):
            m_loc = g_mat[alpha, 0] * sx + g_mat[alpha, 1] * sy + g_mat[alpha, 2] * sz
            mag_ops[alpha].extend([m_loc.copy() for _ in range(n_act)])

        j_val = energy_scale_meV * float(s1_mod.J)
        beta_bq = float(s1_mod.beta_bq)
        d_aniso = energy_scale_meV * float(s1_mod.D)
        hz_val = energy_scale_meV * float(s1_mod.hz)
        hx_val = energy_scale_meV * float(s1_mod.hx)
        hy_val = energy_scale_meV * float(getattr(s1_mod, "hy", 0.0))
        h1_base = d_aniso * (sz @ sz) - hz_val * sz - hx_val * sx - hy_val * sy
        if has_db:
            for alpha in range(3):
                if abs(db_vec[alpha]) > 0.0:
                    h1_base = h1_base - (MUB_MEV_PER_T * float(db_vec[alpha])) * mag_ops[alpha][0]

        onsite_ops: Dict[int, np.ndarray] = {}
        if float(np.linalg.norm(h1_base)) > 1.0e-15:
            for k in range(n_act):
                onsite_ops[k] = h1_base.copy()

        s1_dot_s2 = np.kron(sx, sx) + np.kron(sy, sy) + np.kron(sz, sz)
        h2_bond = j_val * (s1_dot_s2 + beta_bq * (s1_dot_s2 @ s1_dot_s2))
        two_site_ops: Dict[Tuple[int, int], np.ndarray] = {}
        if float(np.linalg.norm(h2_bond)) > 1.0e-15:
            for sa, sb in s1_mod.bonds():
                if sa in site_to_pos and sb in site_to_pos:
                    ia, ib = site_to_pos[sa], site_to_pos[sb]
                    pair = (ia, ib) if ia < ib else (ib, ia)
                    two_site_ops[pair] = two_site_ops.get(pair, np.zeros((9, 9), dtype=np.complex128)) + h2_bond

        multi_flights: List[Tuple[Tuple[int, ...], Tuple[np.ndarray, ...]]] = []
        u_frame_obj: UnitaryFrame | None = None
        mag_mpos: List[LocalOperatorMPO | None] = [None, None, None]

    elif getattr(spec, "is_tj_lattice", False):
        dm_raw = getattr(spec, "Dm", None)
        if dm_raw is not None:
            dm_arr = np.asarray(dm_raw, dtype=np.float64).reshape(-1)
            if dm_arr.size > 0 and float(np.max(np.abs(dm_arr))) > 1.0e-12:
                raise ValueError(
                    f"Non-zero Dzyaloshinskii-Moriya interaction Dm={tuple(float(x) for x in dm_arr)} "
                    "is not supported for t-J lattice models in purification/METTS thermodynamics."
                )
        return spec.to_tj_model().to_extracted_purification_hamiltonian(
            energy_scale_meV=energy_scale_meV,
            g_tensor_override=g_tensor_override,
            van_vleck_chi_override=van_vleck_chi_override,
            include_metadata_van_vleck=include_metadata_van_vleck,
            physical_frame=physical_frame,
            extra_field_cubic_T=extra_field_cubic_T,
            optimize_1d_ordering=optimize_1d_ordering,
            compress_mpo=compress_mpo,
            fixed_mps_to_orig=fixed_mps_to_orig,
        )
    elif (
        spec.is_bosonic
        or spec.is_fermionic
        or spec.is_multilayer_hubbard
        or spec.is_kondo_lattice
        or spec.is_periodic_anderson
        or spec.is_impurity
        or getattr(spec, "is_custom_fermion_lattice", False)
    ):
        raise ValueError(
            f"Purification magnetic thermodynamics currently targets spin-1/2 and spin-1 lattice "
            f"models (got family={spec.family!r})."
        )
    else:
        from .ftlm import _compact_vacancy_pauli_table, _site_g_tensors

        h_tab_raw, _, _ = build_pauli_hamiltonian(spec)
        h_tab_raw = _compact_vacancy_pauli_table(h_tab_raw, spec)
        p = int(h_tab_raw.num_qubits)
        g_sites = _site_g_tensors(spec, g_tensor_override, p)
        sp_loc = LocalHilbertSpace.spin_half()
        if (
            physical_frame is not None
            and str(physical_frame).strip().lower() not in ("", "none", "identity")
            and getattr(spec, "vacancy_sites", None)
        ):
            raise ValueError(
                f"physical_frame={physical_frame!r} is not supported on models with "
                f"vacancy_sites={tuple(int(v) for v in spec.vacancy_sites)}; "
                "use physical_frame=None (default) on vacancy-diluted lattices."
            )
        u_frame_obj = resolve_named_frame(spec, physical_frame)
        if (
            physical_frame is not None
            and str(physical_frame).strip().lower() not in ("", "none", "identity")
            and u_frame_obj is not None
            and hasattr(u_frame_obj, "num_qubits")
            and int(u_frame_obj.num_qubits) != p
        ):
            raise ValueError(
                f"physical_frame={physical_frame!r} has num_qubits={int(u_frame_obj.num_qubits)} "
                f"which does not match active spin count {p} (vacancy_sites={tuple(getattr(spec, 'vacancy_sites', ()) or ())})."
            )

        # Build physical Hamiltonian Pauli table in meV (+ optional centered finite-field Zeeman shift!)
        h_scaled = PauliSumTable(
            p,
            h_tab_raw.x_bits.copy(),
            h_tab_raw.z_bits.copy(),
            h_tab_raw.signs.copy(),
            float(energy_scale_meV) * h_tab_raw.weights.copy(),
        )
        axes_ch = ("x", "y", "z")
        m_tabs_raw: List[PauliSumTable] = []
        for alpha in range(3):
            m_terms: List[Tuple[float, List[Tuple[int, str]]]] = []
            for q in range(p):
                for b_idx, ch in enumerate(axes_ch):
                    c_val = 0.5 * float(g_sites[q, alpha, b_idx])
                    if abs(c_val) > 1.0e-15:
                        m_terms.append((c_val, [(q, ch)]))
            m_tabs_raw.append(PauliSumTable.from_terms(p, m_terms))

        if has_db:
            z_terms: List[Tuple[float, List[Tuple[int, str]]]] = []
            for alpha in range(3):
                if abs(db_vec[alpha]) <= 0.0:
                    continue
                b_mev = -MUB_MEV_PER_T * float(db_vec[alpha])
                for q in range(p):
                    for b_idx, ch in enumerate(axes_ch):
                        c_val = b_mev * 0.5 * float(g_sites[q, alpha, b_idx])
                        if abs(c_val) > 1.0e-15:
                            z_terms.append((c_val, [(q, ch)]))
            if z_terms:
                z_tab = PauliSumTable.from_terms(p, z_terms)
                h_scaled = PauliSumTable(
                    p,
                    np.vstack([h_scaled.x_bits, z_tab.x_bits]),
                    np.vstack([h_scaled.z_bits, z_tab.z_bits]),
                    np.concatenate([h_scaled.signs, z_tab.signs]),
                    np.concatenate([h_scaled.weights, z_tab.weights]),
                )

        c_shift, h_eff_tab = u_frame_obj.transform_pauli_table(h_scaled, const_shift=0.0)
        paulis_2x2 = {
            (0, 0): np.eye(2, dtype=np.complex128),
            (1, 0): np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
            (0, 1): np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
            (1, 1): np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        }
        n_act = p
        onsite_ops = {}
        two_site_ops = {}
        multi_flights = []
        sw = h_eff_tab.signed_weights()
        for r in range(h_eff_tab.num_terms):
            w_r = float(sw[r])
            if abs(w_r) <= 1.0e-14:
                continue
            supp = [
                q
                for q in range(p)
                if (int(h_eff_tab.x_bits[r, q]) != 0 or int(h_eff_tab.z_bits[r, q]) != 0)
            ]
            if len(supp) == 0:
                c_shift += w_r
            elif len(supp) == 1:
                q0 = supp[0]
                op0 = w_r * paulis_2x2[(int(h_eff_tab.x_bits[r, q0]), int(h_eff_tab.z_bits[r, q0]))]
                onsite_ops[q0] = onsite_ops.get(q0, np.zeros((2, 2), dtype=np.complex128)) + op0
            elif len(supp) == 2:
                q0, q1 = supp[0], supp[1]
                op0 = paulis_2x2[(int(h_eff_tab.x_bits[r, q0]), int(h_eff_tab.z_bits[r, q0]))]
                op1 = paulis_2x2[(int(h_eff_tab.x_bits[r, q1]), int(h_eff_tab.z_bits[r, q1]))]
                two_site_ops[(q0, q1)] = (
                    two_site_ops.get((q0, q1), np.zeros((4, 4), dtype=np.complex128))
                    + w_r * np.kron(op0, op1)
                )
            else:
                ops_list = []
                for idx_s, qs in enumerate(supp):
                    pm = paulis_2x2[(int(h_eff_tab.x_bits[r, qs]), int(h_eff_tab.z_bits[r, qs]))]
                    ops_list.append((w_r * pm) if idx_s == 0 else pm)
                multi_flights.append((tuple(supp), tuple(ops_list)))

        mag_ops = ([], [], [])
        mag_mpos = [None, None, None]
        if isinstance(u_frame_obj, IdentityFrame):
            sx2, sy2, sz2 = 0.5 * paulis_2x2[(1, 0)], 0.5 * paulis_2x2[(1, 1)], 0.5 * paulis_2x2[(0, 1)]
            for alpha in range(3):
                mag_ops[alpha].extend([g[alpha, 0] * sx2 + g[alpha, 1] * sy2 + g[alpha, 2] * sz2 for g in g_sites])
        else:
            for alpha in range(3):
                cm_0, mt_eff = u_frame_obj.pullback_observable_table(m_tabs_raw[alpha])
                is_1b = abs(cm_0) <= 1.0e-14 and all(
                    int(np.sum((mt_eff.x_bits[r] | mt_eff.z_bits[r]) != 0)) <= 1
                    for r in range(mt_eff.num_terms)
                )
                if is_1b:
                    per_q = [np.zeros((2, 2), dtype=np.complex128) for _ in range(p)]
                    sw_m = mt_eff.signed_weights()
                    for r in range(mt_eff.num_terms):
                        nz = np.flatnonzero((mt_eff.x_bits[r] | mt_eff.z_bits[r]) != 0)
                        if nz.size == 1:
                            q0 = int(nz[0])
                            per_q[q0] += float(sw_m[r]) * paulis_2x2[
                                (int(mt_eff.x_bits[r, q0]), int(mt_eff.z_bits[r, q0]))
                            ]
                    mag_ops[alpha].extend(per_q)
                else:
                    m_on: Dict[int, np.ndarray] = {}
                    m_two: Dict[Tuple[int, int], np.ndarray] = {}
                    m_fl: List[Tuple[Tuple[int, ...], Tuple[np.ndarray, ...]]] = []
                    sw_m = mt_eff.signed_weights()
                    c_m = float(cm_0)
                    for r in range(mt_eff.num_terms):
                        wr = float(sw_m[r])
                        if abs(wr) <= 1.0e-14:
                            continue
                        supp = [
                            q
                            for q in range(p)
                            if (int(mt_eff.x_bits[r, q]) != 0 or int(mt_eff.z_bits[r, q]) != 0)
                        ]
                        if len(supp) == 0:
                            c_m += wr
                        elif len(supp) == 1:
                            q0 = supp[0]
                            m_on[q0] = m_on.get(q0, np.zeros((2, 2), dtype=np.complex128)) + wr * paulis_2x2[
                                (int(mt_eff.x_bits[r, q0]), int(mt_eff.z_bits[r, q0]))
                            ]
                        elif len(supp) == 2:
                            q0, q1 = supp[0], supp[1]
                            op0 = paulis_2x2[(int(mt_eff.x_bits[r, q0]), int(mt_eff.z_bits[r, q0]))]
                            op1 = paulis_2x2[(int(mt_eff.x_bits[r, q1]), int(mt_eff.z_bits[r, q1]))]
                            m_two[(q0, q1)] = m_two.get((q0, q1), np.zeros((4, 4), dtype=np.complex128)) + wr * np.kron(op0, op1)
                        else:
                            ops_l = [
                                (wr * paulis_2x2[(int(mt_eff.x_bits[r, qs]), int(mt_eff.z_bits[r, qs]))])
                                if idx_s == 0
                                else paulis_2x2[(int(mt_eff.x_bits[r, qs]), int(mt_eff.z_bits[r, qs]))]
                                for idx_s, qs in enumerate(supp)
                            ]
                            m_fl.append((tuple(supp), tuple(ops_l)))
                    mag_mpos[alpha] = _build_general_fsa_mpo(sp_loc, p, c_m, m_on, m_two, m_fl)

        # Keep c_shift_meV
        const_shift_val = float(c_shift)

    if spec.is_spin1:
        const_shift_val = 0.0

    # Optional Reverse Cuthill-McKee (RCM) 1D bandwidth optimization for 2D/3D spin graphs
    used_rcm = False
    mps_to_orig_tup = tuple(range(n_act))
    orig_to_mps_tup = tuple(range(n_act))
    ord_mode = (
        optimize_1d_ordering.strip().lower()
        if isinstance(optimize_1d_ordering, str)
        else ("rcm" if bool(optimize_1d_ordering) else "none")
    )
    if fixed_mps_to_orig is not None:
        m2o = [int(x) for x in fixed_mps_to_orig]
        o2m = [0] * n_act
        for new_i, old_i in enumerate(m2o):
            o2m[old_i] = new_i
        mps_to_orig_tup = tuple(m2o)
        orig_to_mps_tup = tuple(o2m)
        used_rcm = any(m2o[i] != i for i in range(n_act))
    elif ord_mode in ("auto", "rcm", "true"):
        from .lattice_graph import reverse_cuthill_mckee_order

        graph_edges: List[Tuple[int, int]] = list(two_site_ops.keys())
        for sites_tup, _ in multi_flights:
            for idx_a in range(len(sites_tup)):
                for idx_b in range(idx_a + 1, len(sites_tup)):
                    graph_edges.append((int(sites_tup[idx_a]), int(sites_tup[idx_b])))
        m2o_arr, o2m_arr, rcm_stats = reverse_cuthill_mckee_order(
            n_act,
            graph_edges,
            only_if_improved=(ord_mode == "auto"),
        )
        mps_to_orig_tup = tuple(int(x) for x in m2o_arr.tolist())
        orig_to_mps_tup = tuple(int(x) for x in o2m_arr.tolist())
        used_rcm = bool(rcm_stats.get("reordered", 0.0) > 0.5) or any(
            mps_to_orig_tup[i] != i for i in range(n_act)
        )
    elif ord_mode not in ("none", "false", "identity", "lex"):
        raise ValueError(
            f"Unknown optimize_1d_ordering {optimize_1d_ordering!r}; expected 'auto', 'rcm', True, or False."
        )

    if any(mps_to_orig_tup[i] != i for i in range(n_act)):
        d_loc = sp_loc.dim
        onsite_ops = {int(orig_to_mps_tup[int(q)]): mat for q, mat in onsite_ops.items()}
        two_site_ops = _permute_two_site_dict(d_loc, two_site_ops, orig_to_mps_tup)
        multi_flights = _permute_multi_flights_commuting(multi_flights, orig_to_mps_tup)
        mag_ops = tuple(
            [mag_ops[a][int(mps_to_orig_tup[new_q])] for new_q in range(n_act)]
            if len(mag_ops[a]) == n_act
            else []
            for a in range(3)
        )
        # Rebuild any pulled-back multi-site magnetization MPOs in the new site ordering
        if any(m is not None for m in mag_mpos) and not spec.is_spin1:
            for alpha in range(3):
                if mag_mpos[alpha] is None:
                    continue
                cm_0, mt_eff = u_frame_obj.pullback_observable_table(m_tabs_raw[alpha])  # type: ignore[union-attr]
                m_on_p: Dict[int, np.ndarray] = {}
                m_two_p: Dict[Tuple[int, int], np.ndarray] = {}
                m_fl_p: List[Tuple[Tuple[int, ...], Tuple[np.ndarray, ...]]] = []
                sw_m = mt_eff.signed_weights()
                c_m = float(cm_0)
                for r in range(mt_eff.num_terms):
                    wr = float(sw_m[r])
                    if abs(wr) <= 1.0e-14:
                        continue
                    supp = [
                        q
                        for q in range(n_act)
                        if (int(mt_eff.x_bits[r, q]) != 0 or int(mt_eff.z_bits[r, q]) != 0)
                    ]
                    if len(supp) == 0:
                        c_m += wr
                    elif len(supp) == 1:
                        q0 = supp[0]
                        nq0 = int(orig_to_mps_tup[q0])
                        m_on_p[nq0] = m_on_p.get(nq0, np.zeros((2, 2), dtype=np.complex128)) + wr * paulis_2x2[
                            (int(mt_eff.x_bits[r, q0]), int(mt_eff.z_bits[r, q0]))
                        ]
                    elif len(supp) == 2:
                        q0, q1 = supp[0], supp[1]
                        op0 = paulis_2x2[(int(mt_eff.x_bits[r, q0]), int(mt_eff.z_bits[r, q0]))]
                        op1 = paulis_2x2[(int(mt_eff.x_bits[r, q1]), int(mt_eff.z_bits[r, q1]))]
                        m_two_p[(q0, q1)] = (
                            m_two_p.get((q0, q1), np.zeros((4, 4), dtype=np.complex128))
                            + wr * np.kron(op0, op1)
                        )
                    else:
                        ops_l = [
                            (wr * paulis_2x2[(int(mt_eff.x_bits[r, qs]), int(mt_eff.z_bits[r, qs]))])
                            if idx_s == 0
                            else paulis_2x2[(int(mt_eff.x_bits[r, qs]), int(mt_eff.z_bits[r, qs]))]
                            for idx_s, qs in enumerate(supp)
                        ]
                        m_fl_p.append((tuple(supp), tuple(ops_l)))
                m_two_p = _permute_two_site_dict(2, m_two_p, orig_to_mps_tup)
                m_fl_p = _permute_multi_flights_commuting(m_fl_p, orig_to_mps_tup)
                mm_raw = _build_general_fsa_mpo(sp_loc, n_act, c_m, m_on_p, m_two_p, m_fl_p)
                mag_mpos[alpha] = mm_raw.compress_fsa_internal() if compress_mpo else mm_raw
    elif compress_mpo:
        for alpha in range(3):
            if mag_mpos[alpha] is not None:
                mag_mpos[alpha] = mag_mpos[alpha].compress_fsa_internal()  # type: ignore[union-attr]

    mpo_raw = _build_general_fsa_mpo(
        sp_loc, n_act, const_shift_val, onsite_ops, two_site_ops, multi_flights
    )
    d_mpo_raw = mpo_raw.max_bond_dim
    mpo_mev = mpo_raw.compress_fsa_internal() if compress_mpo else mpo_raw
    d_mpo_comp = mpo_mev.max_bond_dim

    is_nn_1d = (not multi_flights) and all((j - i) == 1 for (i, j) in two_site_ops.keys())
    q_diag = np.diag(np.asarray(sp_loc.u1_charges, dtype=np.complex128))
    conserves_u1 = _check_one_body_sum_commutes(
        n_act, sp_loc.dim, onsite_ops, two_site_ops, multi_flights, [q_diag] * n_act
    )
    mag_comm = tuple(
        _check_one_body_sum_commutes(
            n_act, sp_loc.dim, onsite_ops, two_site_ops, multi_flights, mag_ops[a]
        )
        if len(mag_ops[a]) == n_act
        else False
        for a in range(3)
    )

    # Estimate typical local energy scale [meV] for adaptive imaginary-time step sizing
    norms = [float(np.linalg.norm(m, ord=2)) for m in two_site_ops.values()] + [
        float(np.linalg.norm(m, ord=2)) for m in onsite_ops.values()
    ]
    max_nrm = max(norms) if norms else 0.0
    e_typ = max(1.0e-12, max_nrm) if max_nrm > 0.0 else 1.0
    vv_molar, mu_vv_site = van_vleck_part(
        spec,
        energy_scale_meV=energy_scale_meV,
        g_tensors=g_mat if spec.is_spin1 else g_sites,
        chi_override=van_vleck_chi_override,
        use_metadata=include_metadata_van_vleck,
    )

    return _ExtractedPhysicalHamiltonian(
        num_sites=n_act,
        local_space=sp_loc,
        const_shift_meV=const_shift_val,
        onsite_ops_meV=onsite_ops,
        two_site_ops_meV=two_site_ops,
        multi_site_flights_meV=multi_flights,
        mpo_meV=mpo_mev,
        mag_site_ops_muB=mag_ops,  # type: ignore[arg-type]
        mag_mpos_muB=(mag_mpos[0], mag_mpos[1], mag_mpos[2]),
        mag_commutes_with_h=mag_comm,  # type: ignore[arg-type]
        is_nearest_neighbor_1d=is_nn_1d,
        conserves_u1_sz=conserves_u1,
        energy_scale_typical_meV=e_typ,
        van_vleck_chi_emu_per_mol=vv_molar,
        mu_vv_per_site_muB=mu_vv_site,
        physical_frame=u_frame_obj,
        used_rcm_ordering=used_rcm,
        mps_to_orig=mps_to_orig_tup,
        orig_to_mps=orig_to_mps_tup,
        mpo_bond_dim_raw=d_mpo_raw,
        mpo_bond_dim_compressed=d_mpo_comp,
    )


# ============================================================================
# 4. Super-Site MPS Contractions, U(1)-Block SVD, TEBD & 2-Site TDVP Kernels
# ============================================================================


def _init_tfd_super_mps(
    num_sites: int,
    space: LocalHilbertSpace,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Constructs the exact `beta = 0` thermofield-double super-MPS `[A_0, ..., A_{N-1}]`
    with `A_i` of shape `(1, d, d, 1)` (`chi = 1` everywhere!) and initial U(1) bond charges `[0]`.
    """
    d = space.dim
    inv_rt = 1.0 / math.sqrt(float(d))
    a0 = np.zeros((1, d, d, 1), dtype=np.complex128)
    for s in range(d):
        a0[0, s, s, 0] = inv_rt
    tensors = [a0.copy() for _ in range(num_sites)]
    bond_charges = [np.zeros(1, dtype=np.int64) for _ in range(num_sites + 1)]
    return tensors, bond_charges


def _svd_split_super_two_site(
    theta_6: np.ndarray,
    *,
    chi_max: int,
    direction: str,
    svd_cutoff: float = 1.0e-13,
    u1_charges_site: Sequence[int] | None = None,
    super_site_dq: Sequence[int] | None = None,
    q_left_bond: np.ndarray | None = None,
    q_right_bond: np.ndarray | None = None,
    disc_acc: List[float] | None = None,
) -> Tuple[np.ndarray, np.ndarray, float, float, np.ndarray | None]:
    """
    Splits `theta_6` `(chi_L, d, d, d, d, chi_R)` across `(chi_L, p_L, a_L) | (p_R, a_R, chi_R)`:
      - `direction == "right"`: `A_L` left-isometric `(chi_L, d, d, chi_new)`, `A_R = S Vh` normalized
      - `direction == "left"`: `A_L = U S` normalized, `A_R` right-isometric `(chi_new, d, d, chi_R)`
    Returns `(A_L, A_R, pre_trunc_norm, bond_vn_entropy, q_mid_bond)`.
    When `super_site_dq` (or `u1_charges_site`) and bond charges are supplied, executes an **explicit
    charge-block-diagonal SVD** so distinct conserved-charge sectors never mix under truncation.
    """
    cl, d, _, _, _, cr = theta_6.shape
    d2 = d * d
    mat = theta_6.reshape(cl * d2, d2 * cr)
    raw_norm = float(np.linalg.norm(mat))
    if raw_norm <= 1.0e-30:
        raise RuntimeError("Purification state collapsed to zero norm during imaginary-time evolution.")
    mat = mat / raw_norm

    has_dq = (super_site_dq is not None) or (u1_charges_site is not None)
    use_u1 = has_dq and (q_right_bond is not None) and (q_left_bond is not None or direction == "left")

    if not use_u1:
        u_m, sv, vh_m = safe_svd(mat)
        keep = min(int(chi_max), int(np.sum(sv > svd_cutoff * float(sv[0]))))
        keep = max(1, keep)
        if keep < int(sv.size):
            k_trim = keep
            min_trim = max(1, int(chi_max) // 2)
            while k_trim > min_trim and float(sv[k_trim]) > (1.0 - 1.0e-7) * float(sv[k_trim - 1]):
                k_trim -= 1
            if float(sv[k_trim]) <= (1.0 - 1.0e-7) * float(sv[k_trim - 1]):
                keep = k_trim
        u_k = u_m[:, :keep]
        s_k = sv[:keep]
        vh_k = vh_m[:keep, :]
        q_mid: np.ndarray | None = None
    else:
        assert q_right_bond is not None
        if super_site_dq is not None:
            dq = np.asarray(super_site_dq, dtype=np.int64).reshape(d2)
        else:
            assert u1_charges_site is not None
            dq = np.array(
                [int(u1_charges_site[p]) - int(u1_charges_site[a]) for p in range(d) for a in range(d)],
                dtype=np.int64,
            )
        col_q = (q_right_bond[None, :] - dq[:, None]).reshape(-1)
        if q_left_bond is not None:
            row_q = (q_left_bond[:, None] + dq[None, :]).reshape(-1)
            uniq_q = np.intersect1d(np.unique(row_q), np.unique(col_q))
        else:
            row_q = None
            r_all = np.arange(cl * d2, dtype=np.int64)
            uniq_q = np.unique(col_q)

        block_u_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
        all_sv: List[Tuple[float, int, int]] = []  # (sv_val, blk_idx, col_in_blk)

        for q_val in uniq_q:
            c_idx = np.flatnonzero(col_q == q_val)
            if row_q is not None:
                r_idx = np.flatnonzero(row_q == q_val)
                sub = mat[np.ix_(r_idx, c_idx)]
            else:
                r_idx = r_all
                sub = mat[:, c_idx]
            if float(np.linalg.norm(sub)) <= 1.0e-16:
                continue
            ub, sb, vhb = safe_svd(sub)
            b_slot = len(block_u_list)
            block_u_list.append((r_idx, c_idx, ub, vhb, int(q_val)))
            for k_i, sval in enumerate(sb):
                all_sv.append((float(sval), b_slot, k_i))

        if not all_sv:
            # Fallback to dense SVD if U(1) was unexpectedly broken
            return _svd_split_super_two_site(
                theta_6 * raw_norm,
                chi_max=chi_max,
                direction=direction,
                svd_cutoff=svd_cutoff,
                disc_acc=disc_acc,
            )

        all_sv.sort(key=lambda t: t[0], reverse=True)
        s0 = all_sv[0][0]
        selected = [t for t in all_sv[: int(chi_max)] if t[0] > svd_cutoff * s0]
        if not selected:
            selected = [all_sv[0]]
        keep = len(selected)
        if keep < len(all_sv):
            k_trim = keep
            min_trim = max(1, int(chi_max) // 2)
            while k_trim > min_trim and all_sv[k_trim][0] > (1.0 - 1.0e-7) * all_sv[k_trim - 1][0]:
                k_trim -= 1
            if all_sv[k_trim][0] <= (1.0 - 1.0e-7) * all_sv[k_trim - 1][0]:
                keep = k_trim
                selected = all_sv[:keep]

        # Group selected singular triplets by block
        u_k = np.zeros((cl * d2, keep), dtype=np.complex128)
        vh_k = np.zeros((keep, d2 * cr), dtype=np.complex128)
        s_k = np.empty(keep, dtype=np.float64)
        q_mid = np.empty(keep, dtype=np.int64)
        for out_col, (sval, b_slot, k_in) in enumerate(selected):
            r_idx, c_idx, ub, vhb, q_val = block_u_list[b_slot]
            u_k[r_idx, out_col] = ub[:, k_in]
            vh_k[out_col, c_idx] = vhb[k_in, :]
            s_k[out_col] = sval
            q_mid[out_col] = q_val

    s_norm = float(np.linalg.norm(s_k))
    if disc_acc is not None:
        disc_w = max(0.0, 1.0 - s_norm * s_norm)
        if disc_w > disc_acc[0]:
            disc_acc[0] = disc_w
        disc_acc[1] += disc_w
    s_unit = s_k / s_norm
    p_sch = s_unit * s_unit
    nz = p_sch[p_sch > 1.0e-16]
    s_vn = float(-np.sum(nz * np.log(nz)))

    if direction == "right":
        a_l = u_k.reshape(cl, d, d, keep)
        a_r = (s_unit[:, None] * vh_k).reshape(keep, d, d, cr)
    else:
        a_l = (u_k * s_unit[None, :]).reshape(cl, d, d, keep)
        a_r = vh_k.reshape(keep, d, d, cr)

    # Effective norm factor including truncated states is `raw_norm * s_norm` (preserving exact <Psi|Psi>=1)
    return a_l, a_r, raw_norm * s_norm, s_vn, q_mid


def _expectation_physical_mpo(
    super_mps: Sequence[np.ndarray],
    mpo: LocalOperatorMPO,
) -> float:
    """Evaluates `<Psi | H_phys (x) I_anc | Psi>` in `O(N * chi^3 * D_H * d^2)` time."""
    env = np.ones((1, 1, 1), dtype=np.complex128)
    for a, w in zip(super_mps, mpo.tensors):
        # env(bl, wl, kl), a*(bl, p, anc, br) -> t1(wl, kl, p, anc, br)
        t1 = np.tensordot(env, a.conj(), axes=([0], [0]))
        # t1(wl, kl, p, anc, br), w(wl, p, p', wr) -> t2(kl, anc, br, p', wr)
        t2 = np.tensordot(t1, w, axes=([0, 2], [0, 1]))
        # t2(kl, anc, br, p', wr), a(kl, p', anc, kr) -> env(br, wr, kr)
        env = np.tensordot(t2, a, axes=([0, 3, 1], [0, 1, 2]))
    return float(np.real(env[0, 0, 0]))


def _expectation_physical_mpo_squared(
    super_mps: Sequence[np.ndarray],
    mpo: LocalOperatorMPO,
) -> float:
    """Evaluates exact `<Psi | (H_phys^2 (x) I_anc) | Psi>` for derivative-free specific heat `C(T)`!"""
    env = np.ones((1, 1, 1, 1), dtype=np.complex128)
    for a, w in zip(super_mps, mpo.tensors):
        # env(bl, ul, vl, kl), a*(bl, p, anc, br) -> t1(ul, vl, kl, p, anc, br)
        t1 = np.tensordot(env, a.conj(), axes=([0], [0]))
        # t1, w1(ul, p, pm, ur) -> t2(vl, kl, anc, br, pm, ur)
        t2 = np.tensordot(t1, w, axes=([0, 3], [0, 1]))
        # t2, w2(vl, pm, p', vr) -> t3(kl, anc, br, ur, p', vr)
        t3 = np.tensordot(t2, w, axes=([0, 4], [0, 1]))
        # t3, a(kl, p', anc, kr) -> env(br, ur, vr, kr)
        env = np.tensordot(t3, a, axes=([0, 4, 1], [0, 1, 2]))
    return float(np.real(env[0, 0, 0, 0]))


def _expectation_one_body_sum_and_covariance(
    super_mps: Sequence[np.ndarray],
    ops_a: Sequence[np.ndarray],
    ops_b: Sequence[np.ndarray] | None = None,
) -> Tuple[float, float]:
    """
    Evaluates `(<M_a>, <M_a M_b>)` for 1-body physical sums `M_a = sum_i O_{a,i}` in ONE `O(N * chi^3)`
    3-channel transfer-matrix pass (`ch 0 = I`, `ch 1 = sum_{k<i} O_{a,k}`, `ch 2 = sum_{k<i} O_{b,k}`,
    `ch 3 = (sum O_a)(sum O_b)`), giving exact equal-time `<M_a M_b> - <M_a><M_b>` when `[H, M] == 0`!
    """
    b_list = ops_a if ops_b is None else ops_b
    # 4-channel FSA MPO:
    #   [ I,  O_a, O_b, O_a @ O_b ]
    #   [ 0,   I,   0,     O_b    ]
    #   [ 0,   0,   I,     O_a    ]
    #   [ 0,   0,   0,      I     ]
    n = len(super_mps)
    d = super_mps[0].shape[1]
    id_d = np.eye(d, dtype=np.complex128)
    mpo_tensors: List[np.ndarray] = []
    for k in range(n):
        oa = ops_a[k]
        ob = b_list[k]
        oab = oa @ ob
        if k == 0:
            w = np.zeros((1, d, d, 4), dtype=np.complex128)
            w[0, :, :, 0] = id_d
            w[0, :, :, 1] = oa
            w[0, :, :, 2] = ob
            w[0, :, :, 3] = oab
        elif k == n - 1:
            w = np.zeros((4, d, d, 2), dtype=np.complex128)
            # col 0 = M_a total; col 1 = M_a M_b total!
            w[0, :, :, 0] = oa
            w[1, :, :, 0] = id_d
            w[0, :, :, 1] = oab
            w[1, :, :, 1] = ob
            w[2, :, :, 1] = oa
            w[3, :, :, 1] = id_d
        else:
            w = np.zeros((4, d, d, 4), dtype=np.complex128)
            w[0, :, :, 0] = id_d
            w[0, :, :, 1] = oa
            w[0, :, :, 2] = ob
            w[0, :, :, 3] = oab
            w[1, :, :, 1] = id_d
            w[1, :, :, 3] = ob
            w[2, :, :, 2] = id_d
            w[2, :, :, 3] = oa
            w[3, :, :, 3] = id_d
        mpo_tensors.append(w)

    env = np.ones((1, 1, 1), dtype=np.complex128)
    for a, w in zip(super_mps, mpo_tensors):
        t1 = np.tensordot(env, a.conj(), axes=([0], [0]))
        t2 = np.tensordot(t1, w, axes=([0, 2], [0, 1]))
        env = np.tensordot(t2, a, axes=([0, 3, 1], [0, 1, 2]))
    ma_val = float(np.real(env[0, 0, 0]))
    mab_val = float(np.real(env[0, 1, 0]))
    return ma_val, mab_val


# --- Nearest-Neighbor TEBD Step (Strang 2nd-order & Yoshida 4th-order) ---


def _build_nn_bond_hamiltonians(ext: _ExtractedPhysicalHamiltonian) -> List[np.ndarray]:
    """Distributes 1-site terms onto nearest-neighbor `(i, i+1)` bond Hamiltonians `h_{0..N-2}`."""
    n = ext.num_sites
    d = ext.local_space.dim
    id_d = np.eye(d, dtype=np.complex128)
    bonds: List[np.ndarray] = []
    for i in range(n - 1):
        hij = ext.two_site_ops_meV.get((i, i + 1), np.zeros((d * d, d * d), dtype=np.complex128)).copy()
        w_l = 1.0 if i == 0 else 0.5
        w_r = 1.0 if (i + 1 == n - 1) else 0.5
        if i in ext.onsite_ops_meV:
            hij = hij + w_l * np.kron(ext.onsite_ops_meV[i], id_d)
        if (i + 1) in ext.onsite_ops_meV:
            hij = hij + w_r * np.kron(id_d, ext.onsite_ops_meV[i + 1])
        if i == 0 and abs(ext.const_shift_meV) > 0.0:
            hij = hij + ext.const_shift_meV * np.eye(d * d, dtype=np.complex128)
        hij = 0.5 * (hij + hij.conj().T)
        bonds.append(hij)
    return bonds


def _exp_hermitian_gate(h_mat: np.ndarray, tau: float) -> np.ndarray:
    """Computes `exp(-tau * h_mat)` for a Hermitian `d^2 x d^2` bond matrix (`tau` may be negative in 4th-order Yoshida)."""
    ew, vecs = np.linalg.eigh(h_mat)
    return (vecs * np.exp(-float(tau) * ew)[None, :]) @ vecs.conj().T


def _tebd_strang_sweep(
    tensors: List[np.ndarray],
    bond_charges: List[np.ndarray],
    bond_hs: Sequence[np.ndarray],
    *,
    dtau_total: float,
    chi_max: int,
    ancilla_gauge: str,
    use_u1_symmetry: bool,
    u1_charges_site: Sequence[int] | None,
    u1_anc_sectors: Sequence[np.ndarray] | None,
    n_disentangle_iters: int,
    disc_acc: List[float] | None = None,
) -> Tuple[float, np.ndarray, int]:
    """
    Advances `|Psi> -> exp(-dtau_total * H_phys) |Psi>` via one symmetric center-tracking Strang sweep:
      - `L -> R` (`i = 0 .. N - 2`) with `exp(-(dtau_total / 2) * h_{i, i+1})`
      - `R -> L` (`i = N - 2 .. 0`) with `exp(-(dtau_total / 2) * h_{i, i+1})` + ancilla disentangler!
    Returns `(delta_log_norm, bond_entropies, disentangle_moves)`.
    """
    n = len(tensors)
    d = tensors[0].shape[1]
    gates_half = [_exp_hermitian_gate(hb, 0.5 * dtau_total).reshape(d, d, d, d) for hb in bond_hs]
    log_norm = 0.0
    entropies = np.zeros(n - 1, dtype=np.float64)
    moves = 0

    # 1. Left-to-right half-step (keeps orthogonality center strictly at (i, i+1))
    for i in range(n - 1):
        theta = np.tensordot(tensors[i], tensors[i + 1], axes=([3], [0]))  # (cl, pL, aL, pR, aR, cr)
        # Apply physical gate g[pL', pR', pL, pR] to axes (1, 3)
        g = gates_half[i]
        th_g = np.einsum("pqrs,lrasbt->lpaqbt", g, theta)
        a_l, a_r, nrm_step, s_vn, q_mid = _svd_split_super_two_site(
            th_g,
            chi_max=chi_max,
            direction="right",
            u1_charges_site=(u1_charges_site if use_u1_symmetry else None),
            q_left_bond=(bond_charges[i] if use_u1_symmetry else None),
            q_right_bond=(bond_charges[i + 2] if use_u1_symmetry else None),
            disc_acc=disc_acc,
        )
        tensors[i] = a_l
        tensors[i + 1] = a_r
        if use_u1_symmetry and q_mid is not None:
            bond_charges[i + 1] = q_mid
        log_norm += math.log(nrm_step)
        entropies[i] = s_vn

    # 2. Right-to-left half-step + ancilla gauge optimization at true orthogonality center!
    for i in range(n - 2, -1, -1):
        theta = np.tensordot(tensors[i], tensors[i + 1], axes=([3], [0]))
        g = gates_half[i]
        th_g = np.einsum("pqrs,lrasbt->lpaqbt", g, theta)
        th_g, did_move = _apply_ancilla_disentangler_in_place(
            th_g,
            ancilla_gauge,
            u1_sectors=u1_anc_sectors,
            n_iters=n_disentangle_iters,
        )
        if did_move:
            moves += 1
        a_l, a_r, nrm_step, s_vn, q_mid = _svd_split_super_two_site(
            th_g,
            chi_max=chi_max,
            direction="left",
            u1_charges_site=(u1_charges_site if use_u1_symmetry else None),
            q_left_bond=(bond_charges[i] if use_u1_symmetry else None),
            q_right_bond=(bond_charges[i + 2] if use_u1_symmetry else None),
            disc_acc=disc_acc,
        )
        tensors[i] = a_l
        tensors[i + 1] = a_r
        if use_u1_symmetry and q_mid is not None:
            bond_charges[i + 1] = q_mid
        log_norm += math.log(nrm_step)
        entropies[i] = s_vn

    return log_norm, entropies, moves


# --- Arbitrary-Range 2-Site Imaginary-Time TDVP on Physical FSA-MPO ---


def _krylov_exp_hermitian(
    matvec_fn: Any,
    vec0: np.ndarray,
    dtau: float,
    *,
    max_krylov: int = 10,
    tol: float = 1.0e-11,
) -> Tuple[np.ndarray, float]:
    """
    Computes `(vec_out / ||vec_out||, ln ||vec_out||)` where `vec_out = exp(-dtau * H_eff) vec0`
    using overflow-safe shifted Lanczos iteration (`||vec0||` arbitrary > 0).
    """
    orig_shape = vec0.shape
    v = vec0.reshape(-1).astype(np.complex128)
    nrm0 = float(np.linalg.norm(v))
    if nrm0 <= 1.0e-30:
        raise RuntimeError("Zero vector encountered in TDVP Krylov exponential.")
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
    exponents = -float(dtau) * ew
    max_exp = float(np.max(exponents))
    weights = u_t @ (np.exp(exponents - max_exp) * u_t[0, :].conj())
    nrm_sub = float(np.linalg.norm(weights))
    weights_unit = weights / nrm_sub
    out_flat = np.column_stack(q_cols[:k_act]) @ weights_unit
    out_nrm = float(np.linalg.norm(out_flat))
    out_flat = out_flat / out_nrm
    log_nrm = math.log(nrm0) + max_exp + math.log(nrm_sub * out_nrm)
    return out_flat.reshape(orig_shape), log_nrm


def _update_left_mpo_env(l_env: np.ndarray, a_left: np.ndarray, w_mpo: np.ndarray) -> np.ndarray:
    # l_env(bl, wl, kl), a_left*(bl, p, anc, br) -> t1(wl, kl, p, anc, br)
    t1 = np.tensordot(l_env, a_left.conj(), axes=([0], [0]))
    t2 = np.tensordot(t1, w_mpo, axes=([0, 2], [0, 1]))  # (kl, anc, br, p', wr)
    return np.tensordot(t2, a_left, axes=([0, 3, 1], [0, 1, 2]))  # (br, wr, kr)


def _update_right_mpo_env(r_env: np.ndarray, a_right: np.ndarray, w_mpo: np.ndarray) -> np.ndarray:
    # r_env(br, wr, kr), a_right*(bl, p, anc, br) -> t1(wr, kr, bl, p, anc)
    t1 = np.tensordot(r_env, a_right.conj(), axes=([0], [3]))
    t2 = np.tensordot(t1, w_mpo, axes=([0, 3], [3, 1]))  # (kr, bl, anc, wl, p')
    return np.tensordot(t2, a_right, axes=([0, 4, 2], [3, 1, 2]))  # (bl, wl, kl)


def _apply_two_site_heff(
    l_env: np.ndarray,
    w_l: np.ndarray,
    w_r: np.ndarray,
    r_env: np.ndarray,
    theta_6: np.ndarray,
) -> np.ndarray:
    """Applies `(H_phys (x) I_anc)` to 2-site super-tensor `theta_6` `(cl, pL, aL, pR, aR, cr)`."""
    # l_env(bl, wl, kl), theta(kl, pL', aL, pR', aR, kr) -> t1(bl, wl, pL', aL, pR', aR, kr)
    t1 = np.tensordot(l_env, theta_6, axes=([2], [0]))
    # t1, w_l(wl, pL, pL', wm) -> t2(bl, aL, pR', aR, kr, pL, wm)
    t2 = np.tensordot(t1, w_l, axes=([1, 2], [0, 2]))
    # t2, w_r(wm, pR, pR', wr) -> t3(bl, aL, aR, kr, pL, pR, wr)
    t3 = np.tensordot(t2, w_r, axes=([6, 2], [0, 2]))
    # t3, r_env(br, wr, kr) -> t4(bl, aL, aR, pL, pR, br)
    t4 = np.tensordot(t3, r_env, axes=([6, 3], [1, 2]))
    return t4.transpose(0, 3, 1, 4, 2, 5)


def _apply_one_site_heff(
    l_env: np.ndarray,
    w_c: np.ndarray,
    r_env: np.ndarray,
    c_4: np.ndarray,
) -> np.ndarray:
    """Applies `(H_phys (x) I_anc)` to 1-site super-tensor `c_4` `(cl, p, a, cr)`."""
    t1 = np.tensordot(l_env, c_4, axes=([2], [0]))  # (bl, wl, p', a, kr)
    t2 = np.tensordot(t1, w_c, axes=([1, 2], [0, 2]))  # (bl, a, kr, p, wr)
    t3 = np.tensordot(t2, r_env, axes=([4, 2], [1, 2]))  # (bl, a, p, br)
    return t3.transpose(0, 2, 1, 3)


def _apply_zero_site_heff(
    l_env: np.ndarray,
    r_env: np.ndarray,
    c_2: np.ndarray,
) -> np.ndarray:
    """Applies 0-site bond effective Hamiltonian to center matrix `c_2` `(cl, cr)`."""
    t1 = np.tensordot(l_env, c_2, axes=([2], [0]))  # (bl, w, kr)
    return np.tensordot(t1, r_env, axes=([1, 2], [1, 2]))  # (bl, br)


def _build_zaletel_w1_propagator_mpo(
    mpo: LocalOperatorMPO,
    alpha: complex,
) -> List[np.ndarray]:
    """
    Constructs Zaletel et al.'s `W^I(-alpha)` MPO (`PRB 91, 165112 (2015)`, Eq. (7)) of bond
    dimension `D_H - 1` directly from an FSA `LocalOperatorMPO` (`W^I(alpha) = I - alpha H + alpha^2 Q`).
    Pairing `alpha_1 = ((1 + i)/2) dtau` and `alpha_2 = ((1 - i)/2) dtau` cancels `alpha_1^2 + alpha_2^2 == 0`
    and yields `exp(-dtau * H) + O(dtau^3)` with zero `chi = 1` long-range projection blindness!
    """
    n = mpo.num_sites
    rt_a = np.sqrt(complex(alpha))
    out: List[np.ndarray] = []
    for k in range(n):
        w = mpo.tensors[k]
        dl, d, _, dr = w.shape
        id_d = np.eye(d, dtype=np.complex128)
        if k == 0:
            tw = np.zeros((1, d, d, dr - 1), dtype=np.complex128)
            tw[0, :, :, 0] = id_d - alpha * w[0, :, :, 0]
            if dr > 2:
                tw[0, :, :, 1 : dr - 1] = rt_a * w[0, :, :, 1 : dr - 1]
        elif k == n - 1:
            tw = np.zeros((dl - 1, d, d, 1), dtype=np.complex128)
            tw[0, :, :, 0] = id_d - alpha * w[dl - 1, :, :, 0]
            if dl > 2:
                tw[1 : dl - 1, :, :, 0] = -rt_a * w[1 : dl - 1, :, :, 0]
        else:
            tw = np.zeros((dl - 1, d, d, dr - 1), dtype=np.complex128)
            tw[0, :, :, 0] = id_d - alpha * w[dl - 1, :, :, 0]
            if dr > 2:
                tw[0, :, :, 1 : dr - 1] = rt_a * w[dl - 1, :, :, 1 : dr - 1]
            if dl > 2:
                tw[1 : dl - 1, :, :, 0] = -rt_a * w[1 : dl - 1, :, :, 0]
            if dl > 2 and dr > 2:
                tw[1 : dl - 1, :, :, 1 : dr - 1] = w[1 : dl - 1, :, :, 1 : dr - 1]
        out.append(tw)
    return out


def _apply_mpo_zipup_and_compress(
    tensors: List[np.ndarray],
    w_prop: Sequence[np.ndarray],
    *,
    chi_max: int,
    ancilla_gauge: str,
    u1_anc_sectors: Sequence[np.ndarray] | None,
    n_disentangle_iters: int,
    chi_zip_override: int | None = None,
    disc_acc: List[float] | None = None,
    bond_charges: List[np.ndarray] | None = None,
    super_site_dq: Sequence[int] | None = None,
) -> Tuple[float, np.ndarray, int]:
    """
    Applies a physical propagator MPO `w_prop` `(wl, p_out, p_in, wr)` to `tensors` `(cl, p_in, anc, cr)`
    via left-to-right QR/SVD zip-up (`chi_zip = 2 * chi_max`) followed by right-to-left canonical
    SVD compression to `chi_max` + optional 2-site ancilla disentangling at every orthogonality center!
    """
    n = len(tensors)
    log_norm = 0.0
    chi_zip = int(chi_zip_override) if (chi_zip_override is not None and int(chi_zip_override) > 0) else max(8, 2 * int(chi_max))

    # 1. Stoudenmire-White Left-to-Right Zip-Up (`carry` contracted BEFORE `wk`, 20x smaller!)
    cur_list: List[np.ndarray] = []
    carry_3: np.ndarray = np.ones((1, 1, 1), dtype=np.complex128)  # (chi_zip_L, wl, cl)
    for k in range(n):
        ak = tensors[k]  # (cl, p_in, anc, cr)
        wk = w_prop[k]   # (wl, p_out, p_in, wr)
        cz, _, _ = carry_3.shape
        d = ak.shape[1]
        wr = wk.shape[3]
        cr = ak.shape[3]
        # carry_3(cz, wl, cl), ak(cl, p_in, anc, cr) -> t1(cz, wl, p_in, anc, cr)
        t1 = np.tensordot(carry_3, ak, axes=([2], [0]))
        # t1(cz, wl, p_in, anc, cr), wk(wl, p_out, p_in, wr) -> t2(cz, anc, cr, p_out, wr)
        t2 = np.tensordot(t1, wk, axes=([1, 2], [0, 2]))
        fused = t2.transpose(0, 3, 1, 4, 2).reshape(cz, d, d, wr * cr)
        if k < n - 1:
            mat = fused.reshape(cz * d * d, wr * cr)
            nrm = float(np.linalg.norm(mat))
            if nrm <= 1.0e-30:
                raise RuntimeError("Zero norm in W^I MPO zip-up.")
            mat = mat / nrm
            log_norm += math.log(nrm)
            if min(mat.shape) <= chi_zip:
                q_m, r_m = np.linalg.qr(mat, mode="reduced")
                kp = q_m.shape[1]
                cur_list.append(q_m.reshape(cz, d, d, kp))
                carry_3 = r_m.reshape(kp, wr, cr)
            else:
                u_m, sv, vh_m = safe_svd(mat)
                kp = min(chi_zip, sv.size)
                s_k = sv[:kp]
                sn = float(np.linalg.norm(s_k))
                if disc_acc is not None:
                    dw = max(0.0, 1.0 - sn * sn)
                    if dw > disc_acc[0]:
                        disc_acc[0] = dw
                    disc_acc[1] += dw
                log_norm += math.log(sn)
                cur_list.append(u_m[:, :kp].reshape(cz, d, d, kp))
                carry_3 = ((s_k / sn)[:, None] * vh_m[:kp, :]).reshape(kp, wr, cr)
        else:
            nrm = float(np.linalg.norm(fused))
            if nrm <= 1.0e-30:
                raise RuntimeError("Zero norm at end of W^I MPO zip-up.")
            log_norm += math.log(nrm)
            cur_list.append(fused / nrm)

    # 2. Right-to-left canonical 2-site SVD compression to `chi_max` + ancilla gauge optimization!
    entropies = np.zeros(n - 1, dtype=np.float64)
    moves = 0
    for i in range(n - 2, -1, -1):
        theta = np.tensordot(cur_list[i], cur_list[i + 1], axes=([3], [0]))
        theta, did_move = _apply_ancilla_disentangler_in_place(
            theta,
            ancilla_gauge,
            u1_sectors=u1_anc_sectors,
            n_iters=n_disentangle_iters,
        )
        if did_move:
            moves += 1
        a_l, a_r, nrm_svd, s_vn, q_mid = _svd_split_super_two_site(
            theta,
            chi_max=chi_max,
            direction="left",
            super_site_dq=super_site_dq,
            q_left_bond=(bond_charges[0] if (bond_charges is not None and i == 0) else None),
            q_right_bond=(bond_charges[i + 2] if bond_charges is not None else None),
            disc_acc=disc_acc,
        )
        if bond_charges is not None and q_mid is not None:
            bond_charges[i + 1] = q_mid
        log_norm += math.log(nrm_svd)
        entropies[i] = s_vn
        cur_list[i] = a_l
        cur_list[i + 1] = a_r

    for k in range(n):
        tensors[k] = cur_list[k]
    return log_norm, entropies, moves


def _w1_complex_2nd_order_sweep(
    tensors: List[np.ndarray],
    mpo: LocalOperatorMPO,
    *,
    dtau_total: float,
    chi_max: int,
    ancilla_gauge: str,
    u1_anc_sectors: Sequence[np.ndarray] | None,
    n_disentangle_iters: int,
    chi_inter_override: int | None = None,
    chi_zip_override: int | None = None,
    disc_acc: List[float] | None = None,
    bond_charges: List[np.ndarray] | None = None,
    super_site_dq: Sequence[int] | None = None,
) -> Tuple[float, np.ndarray, int]:
    """
    2nd-order complex-step Zaletel `W^I` step `W^I(((1+i)/2) dtau) * W^I(((1-i)/2) dtau) = exp(-dtau H) + O(dtau^3)`.
    """
    a1 = 0.5 * (1.0 + 1.0j) * float(dtau_total)
    a2 = 0.5 * (1.0 - 1.0j) * float(dtau_total)
    w_p1 = _build_zaletel_w1_propagator_mpo(mpo, a1)
    w_p2 = _build_zaletel_w1_propagator_mpo(mpo, a2)
    c1_inter = int(chi_inter_override) if chi_inter_override is not None else max(chi_max, min(2 * chi_max, chi_max + 8))
    dl1, _, mv1 = _apply_mpo_zipup_and_compress(
        tensors,
        w_p1,
        chi_max=c1_inter,
        ancilla_gauge="none",
        u1_anc_sectors=u1_anc_sectors,
        n_disentangle_iters=n_disentangle_iters,
        chi_zip_override=chi_zip_override,
        disc_acc=disc_acc,
        bond_charges=bond_charges,
        super_site_dq=super_site_dq,
    )
    dl2, ents2, mv2 = _apply_mpo_zipup_and_compress(
        tensors,
        w_p2,
        chi_max=chi_max,
        ancilla_gauge=ancilla_gauge,
        u1_anc_sectors=u1_anc_sectors,
        n_disentangle_iters=n_disentangle_iters,
        chi_zip_override=chi_zip_override,
        disc_acc=disc_acc,
        bond_charges=bond_charges,
        super_site_dq=super_site_dq,
    )
    return dl1 + dl2, ents2, mv1 + mv2


def _tdvp2_symmetric_sweep(
    tensors: List[np.ndarray],
    mpo: LocalOperatorMPO,
    *,
    dtau_total: float,
    chi_max: int,
    ancilla_gauge: str,
    u1_anc_sectors: Sequence[np.ndarray] | None,
    n_disentangle_iters: int,
    disc_acc: List[float] | None = None,
    bond_charges: List[np.ndarray] | None = None,
    super_site_dq: Sequence[int] | None = None,
) -> Tuple[float, np.ndarray, int]:
    """
    Advances `|Psi> -> exp(-dtau_total * H_phys) |Psi>` via one symmetric 2-site TDVP sweep
    (`L -> R` half-step `dtau = dtau_total / 2`, then `R -> L` half-step `dtau = dtau_total / 2`)
    starting cleanly even from `chi = 1` at `beta = 0`!
    """
    n = len(tensors)
    dt_half = 0.5 * float(dtau_total)
    log_norm = 0.0
    entropies = np.zeros(n - 1, dtype=np.float64)
    moves = 0

    # Build right environments R[1 .. N] (assuming right-canonical input from init or prior R->L sweep)
    r_envs: List[np.ndarray] = [np.ones((1, 1, 1), dtype=np.complex128) for _ in range(n + 1)]
    for k in range(n - 1, 0, -1):
        r_envs[k] = _update_right_mpo_env(r_envs[k + 1], tensors[k], mpo.tensors[k])
    l_envs: List[np.ndarray] = [np.ones((1, 1, 1), dtype=np.complex128) for _ in range(n + 1)]

    # 1. Left-to-right half-step
    for i in range(n - 1):
        theta = np.tensordot(tensors[i], tensors[i + 1], axes=([3], [0]))
        le, wl, wr, re = l_envs[i], mpo.tensors[i], mpo.tensors[i + 1], r_envs[i + 2]
        th_ev, dl_2 = _krylov_exp_hermitian(
            lambda x, le=le, wl=wl, wr=wr, re=re: _apply_two_site_heff(le, wl, wr, re, x),
            theta,
            dt_half,
        )
        log_norm += dl_2
        a_l, a_r, nrm_svd, s_vn, q_mid = _svd_split_super_two_site(
            th_ev,
            chi_max=chi_max,
            direction="right",
            super_site_dq=super_site_dq,
            q_left_bond=(bond_charges[i] if bond_charges is not None else None),
            q_right_bond=(bond_charges[i + 2] if bond_charges is not None else None),
            disc_acc=disc_acc,
        )
        if bond_charges is not None and q_mid is not None:
            bond_charges[i + 1] = q_mid
        log_norm += math.log(nrm_svd)
        entropies[i] = s_vn
        tensors[i] = a_l
        l_envs[i + 1] = _update_left_mpo_env(l_envs[i], a_l, mpo.tensors[i])

        if i < n - 2:
            le1, wc1, re1 = l_envs[i + 1], mpo.tensors[i + 1], r_envs[i + 2]
            a_r_back, dl_1 = _krylov_exp_hermitian(
                lambda x, le1=le1, wc1=wc1, re1=re1: _apply_one_site_heff(le1, wc1, re1, x),
                a_r,
                -dt_half,
            )
            log_norm += dl_1
            tensors[i + 1] = a_r_back
        else:
            tensors[i + 1] = a_r

    # 2. Right-to-left half-step + ancilla disentangler
    for i in range(n - 2, -1, -1):
        theta = np.tensordot(tensors[i], tensors[i + 1], axes=([3], [0]))
        le, wl, wr, re = l_envs[i], mpo.tensors[i], mpo.tensors[i + 1], r_envs[i + 2]
        th_ev, dl_2 = _krylov_exp_hermitian(
            lambda x, le=le, wl=wl, wr=wr, re=re: _apply_two_site_heff(le, wl, wr, re, x),
            theta,
            dt_half,
        )
        log_norm += dl_2
        th_ev, did_move = _apply_ancilla_disentangler_in_place(
            th_ev,
            ancilla_gauge,
            u1_sectors=u1_anc_sectors,
            n_iters=n_disentangle_iters,
        )
        if did_move:
            moves += 1
        a_l, a_r, nrm_svd, s_vn, q_mid = _svd_split_super_two_site(
            th_ev,
            chi_max=chi_max,
            direction="left",
            super_site_dq=super_site_dq,
            q_left_bond=(bond_charges[i] if bond_charges is not None else None),
            q_right_bond=(bond_charges[i + 2] if bond_charges is not None else None),
            disc_acc=disc_acc,
        )
        if bond_charges is not None and q_mid is not None:
            bond_charges[i + 1] = q_mid
        log_norm += math.log(nrm_svd)
        entropies[i] = s_vn
        tensors[i + 1] = a_r
        r_envs[i + 1] = _update_right_mpo_env(r_envs[i + 2], a_r, mpo.tensors[i + 1])

        if i > 0:
            le1, wc1, re1 = l_envs[i], mpo.tensors[i], r_envs[i + 1]
            a_l_back, dl_1 = _krylov_exp_hermitian(
                lambda x, le1=le1, wc1=wc1, re1=re1: _apply_one_site_heff(le1, wc1, re1, x),
                a_l,
                -dt_half,
            )
            log_norm += dl_1
            tensors[i] = a_l_back
        else:
            tensors[i] = a_l

    return log_norm, entropies, moves


def _tdvp1_symmetric_sweep(
    tensors: List[np.ndarray],
    mpo: LocalOperatorMPO,
    *,
    dtau_total: float,
    bond_charges: List[np.ndarray] | None = None,
    super_site_dq: Sequence[int] | None = None,
) -> Tuple[float, np.ndarray]:
    """
    Subspace-stabilized symmetric 1-site Dirac-Frenkel TDVP sweep (`L -> R` + `R -> L` half-steps
    with untruncated thin-SVD isometric split and backwards 0-site bond evolution).
    """
    n = len(tensors)
    dt_half = 0.5 * float(dtau_total)
    log_norm = 0.0
    entropies = np.zeros(max(0, n - 1), dtype=np.float64)
    use_q = bond_charges is not None and super_site_dq is not None
    dq_arr = np.asarray(super_site_dq, dtype=np.int64) if use_q else None

    r_envs: List[np.ndarray] = [np.ones((1, 1, 1), dtype=np.complex128) for _ in range(n + 1)]
    for k in range(n - 1, 0, -1):
        r_envs[k] = _update_right_mpo_env(r_envs[k + 1], tensors[k], mpo.tensors[k])
    l_envs: List[np.ndarray] = [np.ones((1, 1, 1), dtype=np.complex128) for _ in range(n + 1)]

    def _block_thin_svd(
        mat: np.ndarray, row_q: np.ndarray, col_q: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        uniq_q = np.intersect1d(np.unique(row_q), np.unique(col_q))
        blks: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
        tot_k = 0
        for qv in uniq_q:
            r_idx = np.flatnonzero(row_q == qv)
            c_idx = np.flatnonzero(col_q == qv)
            ub, sb, vhb = safe_svd(mat[np.ix_(r_idx, c_idx)])
            blks.append((r_idx, c_idx, ub, sb, vhb, int(qv)))
            tot_k += int(sb.size)
        if tot_k == 0:
            u_m, sv, vh_m = safe_svd(mat)
            return u_m, sv, vh_m, np.zeros(int(sv.size), dtype=np.int64)
        u_out = np.zeros((mat.shape[0], tot_k), dtype=np.complex128)
        vh_out = np.zeros((tot_k, mat.shape[1]), dtype=np.complex128)
        sv_out = np.empty(tot_k, dtype=np.float64)
        q_out = np.empty(tot_k, dtype=np.int64)
        off = 0
        for r_idx, c_idx, ub, sb, vhb, qv in blks:
            kb = int(sb.size)
            u_out[r_idx, off : off + kb] = ub
            vh_out[off : off + kb, c_idx] = vhb
            sv_out[off : off + kb] = sb
            q_out[off : off + kb] = qv
            off += kb
        return u_out, sv_out, vh_out, q_out

    # 1. Left-to-right half-sweep
    for i in range(n):
        le, wc, re = l_envs[i], mpo.tensors[i], r_envs[i + 1]
        a_ev, dl_1 = _krylov_exp_hermitian(
            lambda x, le=le, wc=wc, re=re: _apply_one_site_heff(le, wc, re, x),
            tensors[i],
            dt_half,
        )
        log_norm += dl_1
        if i < n - 1:
            cl, d, _, cr = a_ev.shape
            mat_lr = a_ev.reshape(cl * d * d, cr)
            if use_q:
                assert bond_charges is not None and dq_arr is not None
                row_q = (bond_charges[i][:, None] + dq_arr[None, :]).reshape(-1)
                col_q = bond_charges[i + 1]
                u_m, sv, vh_m, q_new = _block_thin_svd(mat_lr, row_q, col_q)
            else:
                u_m, sv, vh_m = safe_svd(mat_lr)
                q_new = None
            kp = int(sv.size)
            sn = float(np.linalg.norm(sv))
            if sn <= 1.0e-30:
                raise RuntimeError("Zero norm in Python TDVP1 L->R split.")
            log_norm += math.log(sn)
            s_k = sv / sn
            p_arr = s_k * s_k
            entropies[i] = float(-np.sum(p_arr[p_arr > 1.0e-16] * np.log(p_arr[p_arr > 1.0e-16])))
            a_l = u_m.reshape(cl, d, d, kp)
            tensors[i] = a_l
            l_envs[i + 1] = _update_left_mpo_env(l_envs[i], a_l, mpo.tensors[i])
            c_mat = s_k[:, None] * vh_m
            le0, re0 = l_envs[i + 1], r_envs[i + 1]
            c_back, dl_0 = _krylov_exp_hermitian(
                lambda x, le0=le0, re0=re0: _apply_zero_site_heff(le0, re0, x),
                c_mat,
                -dt_half,
            )
            if use_q and q_new is not None:
                assert bond_charges is not None
                c_back = np.where(q_new[:, None] == bond_charges[i + 1][None, :], c_back, 0.0)
                bond_charges[i + 1] = q_new
            log_norm += dl_0
            tensors[i + 1] = np.tensordot(c_back, tensors[i + 1], axes=([1], [0]))
        else:
            tensors[i] = a_ev

    # 2. Right-to-left half-sweep
    for i in range(n - 1, -1, -1):
        le, wc, re = l_envs[i], mpo.tensors[i], r_envs[i + 1]
        a_ev, dl_1 = _krylov_exp_hermitian(
            lambda x, le=le, wc=wc, re=re: _apply_one_site_heff(le, wc, re, x),
            tensors[i],
            dt_half,
        )
        log_norm += dl_1
        if i > 0:
            cl, d, _, cr = a_ev.shape
            mat_rl = a_ev.reshape(cl, d * d * cr)
            if use_q:
                assert bond_charges is not None and dq_arr is not None
                row_q = bond_charges[i]
                col_q = (bond_charges[i + 1][None, :] - dq_arr[:, None]).reshape(-1)
                u_m, sv, vh_m, q_new = _block_thin_svd(mat_rl, row_q, col_q)
            else:
                u_m, sv, vh_m = safe_svd(mat_rl)
                q_new = None
            kp = int(sv.size)
            sn = float(np.linalg.norm(sv))
            if sn <= 1.0e-30:
                raise RuntimeError("Zero norm in Python TDVP1 R->L split.")
            log_norm += math.log(sn)
            s_k = sv / sn
            p_arr = s_k * s_k
            entropies[i - 1] = float(-np.sum(p_arr[p_arr > 1.0e-16] * np.log(p_arr[p_arr > 1.0e-16])))
            a_r = vh_m.reshape(kp, d, d, cr)
            tensors[i] = a_r
            r_envs[i] = _update_right_mpo_env(r_envs[i + 1], a_r, mpo.tensors[i])
            c_mat = u_m * s_k[None, :]
            le0, re0 = l_envs[i], r_envs[i]
            c_back, dl_0 = _krylov_exp_hermitian(
                lambda x, le0=le0, re0=re0: _apply_zero_site_heff(le0, re0, x),
                c_mat,
                -dt_half,
            )
            if use_q and q_new is not None:
                assert bond_charges is not None
                c_back = np.where(bond_charges[i][:, None] == q_new[None, :], c_back, 0.0)
                bond_charges[i] = q_new
            log_norm += dl_0
            tensors[i - 1] = np.tensordot(tensors[i - 1], c_back, axes=([3], [0]))
        else:
            tensors[0] = a_ev

    return log_norm, entropies


def _tdvp1_target_bond_dims(n_sites: int, d: int, chi_max: int) -> List[int]:
    """Exact achievable bond dimensions `min(chi_max, d^{2(i+1)}, d^{2(n-1-i)})` for 1-site TDVP."""
    if n_sites <= 1:
        return []
    c_cap = max(1, int(chi_max))
    d2 = int(d) * int(d)
    nb = n_sites - 1
    l_cap = [1] * nb
    r_cap = [1] * nb
    cur = 1
    for i in range(nb):
        cur = min(c_cap, cur * d2)
        l_cap[i] = cur
    cur = 1
    for i in range(nb - 1, -1, -1):
        cur = min(c_cap, cur * d2)
        r_cap[i] = cur
    return [min(c_cap, l_cap[i], r_cap[i]) for i in range(nb)]


def _orthonormal_extend_columns(
    base_cols: np.ndarray,
    cand_cols: np.ndarray,
    target_k: int,
    tol: float = 1.0e-12,
) -> np.ndarray:
    """Extends orthonormal columns `base_cols` `(rows, k0)` to `(rows, target_k)` (`target_k <= rows`)."""
    rows, k0 = base_cols.shape
    t_k = min(rows, int(target_k))
    if k0 >= t_k:
        return base_cols[:, :t_k]
    q_out = np.zeros((rows, t_k), dtype=np.complex128)
    if k0 > 0:
        q_out[:, :k0] = base_cols
    cur = k0
    for c_idx in range(cand_cols.shape[1]):
        if cur >= t_k:
            break
        v = cand_cols[:, c_idx].astype(np.complex128, copy=True)
        n_in = float(np.linalg.norm(v))
        if n_in <= 1.0e-30:
            continue
        v /= n_in
        for _ in range(2):
            if cur > 0:
                proj = q_out[:, :cur].conj().T @ v
                v = v - (q_out[:, :cur] @ proj)
        n_res = float(np.linalg.norm(v))
        if n_res > tol:
            q_out[:, cur] = v / n_res
            cur += 1
    if cur < t_k:
        # Deterministic orthogonal completion over standard basis rows
        for r_idx in range(rows):
            if cur >= t_k:
                break
            v = np.zeros(rows, dtype=np.complex128)
            ang = 0.6180339887498949 * float(r_idx + 1)
            v[r_idx] = complex(math.cos(ang), math.sin(ang))
            for _ in range(2):
                if cur > 0:
                    proj = q_out[:, :cur].conj().T @ v
                    v = v - (q_out[:, :cur] @ proj)
            n_res = float(np.linalg.norm(v))
            if n_res > 1.0e-13:
                q_out[:, cur] = v / n_res
                cur += 1
    return q_out[:, :cur]


def _expand_super_mps_for_tdvp1(
    tensors: List[np.ndarray],
    mpo: LocalOperatorMPO,
    *,
    chi_max: int,
) -> None:
    """
    Zero-state-error (`|Psi>` invariant to machine precision) two-pass MPO-enriched isometric
    subspace expansion so 1-site TDVP (`evolver='tdvp1'`) utilizes the full `min(chi_max, cut_rank)`
    manifold on every bond and ends right-canonicalized.
    """
    n = len(tensors)
    if n <= 1 or int(chi_max) <= 1:
        return
    d = int(tensors[0].shape[1])
    d2 = d * d
    targets = _tdvp1_target_bond_dims(n, d, int(chi_max))
    if all(int(tensors[i].shape[3]) >= targets[i] for i in range(n - 1)):
        return

    # Pass 1 (L -> R): expand each bond i to target_chi[i] with left-isometric Q_ext and zero-padded R_ext
    l_env = np.ones((1, 1, 1), dtype=np.complex128)
    for i in range(n - 1):
        cl, _, _, cr = tensors[i].shape
        t_chi = targets[i]
        m_mat = tensors[i].reshape(cl * d2, cr)
        q_thin, r_thin = np.linalg.qr(m_mat, mode="reduced")
        k0 = int(q_thin.shape[1])
        if k0 < t_chi:
            # MPO tangent vectors: contract l_env(bl, ul, al), A_i(al, pi, anc, ar), W_i(ul, po, pi, ur)
            # -> (bl, po, anc; ur, ar) of shape (cl * d2, wr * cr)
            t1 = np.tensordot(l_env, tensors[i], axes=([2], [0]))  # (bl, ul, pi, anc, ar)
            t2 = np.tensordot(t1, mpo.tensors[i], axes=([1, 2], [0, 2]))  # (bl, anc, ar, po, ur)
            tang = t2.transpose(0, 3, 1, 4, 2).reshape(cl * d2, -1)
            q_ext = _orthonormal_extend_columns(q_thin, tang, t_chi)
            k_ext = int(q_ext.shape[1])
            r_ext = np.zeros((k_ext, cr), dtype=np.complex128)
            r_ext[:k0, :] = r_thin
        else:
            q_ext = q_thin
            k_ext = k0
            r_ext = r_thin
        tensors[i] = q_ext.reshape(cl, d, d, k_ext)
        l_env = _update_left_mpo_env(l_env, tensors[i], mpo.tensors[i])
        _, _, _, cr_nxt = tensors[i + 1].shape
        tensors[i + 1] = (r_ext @ tensors[i + 1].reshape(cr, d2 * cr_nxt)).reshape(k_ext, d, d, cr_nxt)

    # Pass 2 (R -> L): right-canonicalize while enriching any zero-padded rows with right MPO tangent vectors
    r_env = np.ones((1, 1, 1), dtype=np.complex128)
    for i in range(n - 1, 0, -1):
        cl, _, _, cr = tensors[i].shape
        t_chi = targets[i - 1]
        m_mat = tensors[i].reshape(cl, d2 * cr)  # rows = cl, cols = d2 * cr >= t_chi
        # Build orthonormal columns in C^{d2 * cr} starting with exact colspace(M^H)
        u_m, sv_m, vh_m = safe_svd(m_mat)
        sv_max = float(sv_m[0]) if sv_m.size > 0 else 0.0
        if sv_max > 0.0:
            keep_m = int(np.sum(sv_m > 1.0e-15 * sv_max))
            keep_m = max(1, min(keep_m, t_chi, int(vh_m.shape[0])))
            base_cols = vh_m[:keep_m, :].conj().T  # (d2 * cr, keep_m)
        else:
            base_cols = np.zeros((d2 * cr, 0), dtype=np.complex128)
        if base_cols.shape[1] < t_chi:
            # Right MPO tangent vectors: A_i(al, pi, anc, ar), r_env(br, ur, ar), W_i(ul, po, pi, ur)
            # -> (po, anc, br; ul, al) of shape (d2 * cr, wl * cl)
            t1 = np.tensordot(tensors[i], r_env, axes=([3], [2]))  # (al, pi, anc, br, ur)
            t2 = np.tensordot(t1, mpo.tensors[i], axes=([1, 4], [2, 3]))  # (al, anc, br, ul, po)
            tang_r = np.ascontiguousarray(t2.transpose(4, 1, 2, 3, 0).reshape(d2 * cr, -1)).conj()
            q_cols = _orthonormal_extend_columns(base_cols, tang_r, t_chi)
        else:
            q_cols = base_cols[:, :t_chi]
        q_rows = q_cols.conj().T  # (k_r, d2 * cr) right-isometric: q_rows @ q_rows^H = I
        k_r = int(q_rows.shape[0])
        r_left = m_mat @ q_cols   # (cl, k_r) satisfying r_left @ q_rows == m_mat identically
        tensors[i] = q_rows.reshape(k_r, d, d, cr)
        r_env = _update_right_mpo_env(r_env, tensors[i], mpo.tensors[i])
        cl_prv, _, _, _ = tensors[i - 1].shape
        tensors[i - 1] = (tensors[i - 1].reshape(cl_prv * d2, cl) @ r_left).reshape(cl_prv, d, d, k_r)


def evaluate_super_product_strings_batch(
    states: Sequence[Sequence[np.ndarray]],
    start_sites: Sequence[int],
    interval_ops: Sequence[Sequence[np.ndarray]],
    *,
    use_cpp: bool = True,
) -> np.ndarray:
    """
    Evaluates a batch of `K` physical operator interval strings
      `O_q = (bigotimes_{r = start_q}^{start_q + L_q - 1} M_r^{(q)}) (x) I_anc`
    across `M` saved super-site TFD states (`states[m][0 .. N-1]`), returning an
    `(M, K)` complex128 array `<Psi_m | O_q | Psi_m> / <Psi_m | Psi_m>`.
    """
    n_states = len(states)
    n_queries = len(start_sites)
    if len(interval_ops) != n_queries:
        raise ValueError("start_sites and interval_ops must have identical length.")
    if n_states == 0 or n_queries == 0:
        return np.zeros((n_states, n_queries), dtype=np.complex128)

    if use_cpp and _cpp is not None and hasattr(_cpp, "evaluate_super_product_strings_batch"):
        c_states = [
            [np.ascontiguousarray(t, dtype=np.complex128) for t in st]
            for st in states
        ]
        c_ops = [
            [np.ascontiguousarray(op, dtype=np.complex128) for op in ops_q]
            for ops_q in interval_ops
        ]
        return np.asarray(
            _cpp.evaluate_super_product_strings_batch(
                c_states, [int(s) for s in start_sites], c_ops
            ),
            dtype=np.complex128,
        )

    out = np.zeros((n_states, n_queries), dtype=np.complex128)
    for st_idx, psi in enumerate(states):
        n = len(psi)
        if n == 0:
            continue
        l_id: List[np.ndarray] = [np.ones((1, 1), dtype=np.complex128)]
        for r in range(n):
            ar = psi[r]  # (cl, d, d, cr)
            t1 = np.tensordot(l_id[r], ar.conj(), axes=([0], [0]))  # (kl, p, a, br)
            l_id.append(np.tensordot(t1, ar, axes=([0, 1, 2], [0, 1, 2])))  # (br, kr)
        r_id: List[np.ndarray] = [np.ones((1, 1), dtype=np.complex128) for _ in range(n + 1)]
        for r in range(n - 1, -1, -1):
            ar = psi[r]
            t1 = np.tensordot(ar.conj(), r_id[r + 1], axes=([3], [0]))  # (bl, p, a, kr)
            r_id[r] = np.tensordot(t1, ar, axes=([1, 2, 3], [1, 2, 3]))  # (bl, kl)
        norm_sq = float(np.real(l_id[n][0, 0]))
        inv_norm_sq = (1.0 / norm_sq) if norm_sq > 1.0e-30 else 1.0

        for q in range(n_queries):
            s0 = int(start_sites[q])
            ops_q = interval_ops[q]
            len_q = len(ops_q)
            if s0 < 0 or s0 + len_q > n:
                raise IndexError("Interval string out of range in evaluate_super_product_strings_batch.")
            env = l_id[s0]
            for off, op_m in enumerate(ops_q):
                ar = psi[s0 + off]
                t1 = np.tensordot(env, ar.conj(), axes=([0], [0]))  # (kl, pb, a, br)
                t2 = np.tensordot(t1, op_m, axes=([1], [0]))  # (kl, a, br, pk)
                env = np.tensordot(t2, ar, axes=([0, 3, 1], [0, 1, 2]))  # (br, kr)
            out[st_idx, q] = complex(np.sum(env * r_id[s0 + len_q])) * inv_norm_sq
    return out


# ============================================================================
# 5. Public `PurificationResult`, `run_purification_thermodynamics` & Analytical XX
# ============================================================================


@dataclass
class PurificationResult:
    """
    Finite-temperature MPS purification thermodynamics & Kubo magnetic susceptibility profiles
    in experimental units (`K`, `meV / site`, `J / (mol K)`, `mu_B / site`, `emu / mol`).
    """

    evolver_used: str
    ancilla_gauge: str
    physical_frame_name: str
    used_u1_symmetry: bool
    num_sites: int
    local_dim: int
    chi_max: int
    temperatures_K: np.ndarray
    free_energy_per_site_meV: np.ndarray
    internal_energy_per_site_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    entropy_J_per_mol_K: np.ndarray
    magnetization_per_site_muB: np.ndarray  # shape (n_T, 3)
    chi_kubo_tensor_emu_per_mol: np.ndarray  # shape (n_T, 3, 3)
    chi_iso_emu_per_mol: np.ndarray
    van_vleck_chi_added_emu_per_mol: np.ndarray  # shape (3, 3)
    half_cut_entropies: np.ndarray
    max_bond_entropies: np.ndarray
    max_bond_dims_used: np.ndarray
    disentangle_moves_total: int
    kubo_axes_methods: Tuple[str, str, str]
    kubo_linearity_max_rel_diff: float | None
    wall_time_s: float
    backend_used: str = "python"
    used_rcm_ordering: bool = False
    site_permutation: Tuple[int, ...] | None = None
    mpo_bond_dim_raw: int = 1
    mpo_bond_dim_compressed: int = 1
    ensemble: str = "canonical_spin"
    max_discarded_weight: float = 0.0
    cumulative_discarded_weight: float = 0.0
    converged: bool = True
    warnings: Tuple[str, ...] = ()

    @property
    def method_used(self) -> str:
        return "purification"

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method_used": "purification",
            "ensemble": self.ensemble,
            "backend_used": self.backend_used,
            "evolver_used": self.evolver_used,
            "ancilla_gauge": self.ancilla_gauge,
            "physical_frame_name": self.physical_frame_name,
            "used_u1_symmetry": self.used_u1_symmetry,
            "used_rcm_ordering": bool(self.used_rcm_ordering),
            "site_permutation": list(self.site_permutation) if self.site_permutation is not None else None,
            "mpo_bond_dim_raw": int(self.mpo_bond_dim_raw),
            "mpo_bond_dim_compressed": int(self.mpo_bond_dim_compressed),
            "num_sites": int(self.num_sites),
            "local_dim": int(self.local_dim),
            "chi_max": int(self.chi_max),
            "temperatures_K": self.temperatures_K.tolist(),
            "free_energy_per_site_meV": self.free_energy_per_site_meV.tolist(),
            "internal_energy_per_site_meV": self.internal_energy_per_site_meV.tolist(),
            "specific_heat_J_per_mol_K": self.specific_heat_J_per_mol_K.tolist(),
            "entropy_J_per_mol_K": self.entropy_J_per_mol_K.tolist(),
            "chi_iso_emu_per_mol": self.chi_iso_emu_per_mol.tolist(),
            "chi_xx_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 0, 0].tolist(),
            "chi_yy_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 1, 1].tolist(),
            "chi_zz_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 2, 2].tolist(),
            "magnetization_per_site_muB": self.magnetization_per_site_muB.tolist(),
            "van_vleck_chi_iso_added_emu_per_mol": float(
                np.trace(self.van_vleck_chi_added_emu_per_mol) / 3.0
            ),
            "half_cut_entropies": self.half_cut_entropies.tolist(),
            "max_bond_entropies": self.max_bond_entropies.tolist(),
            "max_bond_dims_used": self.max_bond_dims_used.tolist(),
            "disentangle_moves_total": int(self.disentangle_moves_total),
            "kubo_axes_methods": list(self.kubo_axes_methods),
            "kubo_linearity_max_rel_diff": self.kubo_linearity_max_rel_diff,
            "max_discarded_weight": float(self.max_discarded_weight),
            "cumulative_discarded_weight": float(self.cumulative_discarded_weight),
            "converged": bool(self.converged),
            "warnings": list(self.warnings),
            "wall_time_s": float(self.wall_time_s),
        }


def _ext_to_cpp_ham_dict(
    ext: _ExtractedPhysicalHamiltonian,
    *,
    include_bond_hs: bool,
) -> Dict[str, Any]:
    """Serializes `_ExtractedPhysicalHamiltonian` into C-contiguous arrays for `equipoise_cpp`."""
    d_out: Dict[str, Any] = {
        "num_sites": int(ext.num_sites),
        "d": int(ext.local_space.dim),
        "const_shift_meV": float(ext.const_shift_meV),
        "u_inf_meV": float(_infinite_temperature_energy_meV(ext)),
        "energy_scale_typical_meV": float(ext.energy_scale_typical_meV),
        "bond_hs": (_build_nn_bond_hamiltonians(ext) if include_bond_hs else None),
        "mpo_tensors": [np.ascontiguousarray(w, dtype=np.complex128) for w in ext.mpo_meV.tensors],
        "mag_site_ops": [
            [np.ascontiguousarray(m, dtype=np.complex128) for m in ext.mag_site_ops_muB[a]]
            for a in range(3)
        ],
        "mag_mpos": [
            (
                [np.ascontiguousarray(w, dtype=np.complex128) for w in ext.mag_mpos_muB[a].tensors]
                if ext.mag_mpos_muB[a] is not None
                else None
            )
            for a in range(3)
        ],
        "mag_commutes": [bool(x) for x in ext.mag_commutes_with_h],
    }
    if ext.init_tensors is not None:
        d_out["init_tensors"] = [np.ascontiguousarray(t, dtype=np.complex128) for t in ext.init_tensors]
    if ext.init_ln_z0 is not None:
        d_out["init_ln_z0"] = float(ext.init_ln_z0)
    if ext.super_site_dq is not None:
        d_out["super_site_dq"] = [int(q) for q in ext.super_site_dq]
    if ext.init_bond_charges is not None:
        d_out["init_bond_charges"] = [[int(q) for q in row] for row in ext.init_bond_charges]
    return d_out


def _cool_single_trajectory(
    ext: _ExtractedPhysicalHamiltonian,
    betas_asc: np.ndarray,
    *,
    chi_max: int,
    evolver: str,
    ancilla_gauge: str,
    use_u1_symmetry: bool,
    dbeta_max: float | None,
    n_disentangle_iters: int,
    measure_energy_and_c: bool = True,
    save_states: bool = False,
    stm_run_node: RunNode | None = None,
    asc_to_orig_idx: Sequence[int] | None = None,
    stm_offset: int = 0,
    stm_total: int = 0,
    stm_phase: str = "cooling_zero_field_tfd",
) -> Dict[str, Any]:
    """
    Cools `|TFD(0)>` along ascending `0 < beta_0 < beta_1 < ... < beta_{M-1}` [in `meV^-1`],
    measuring physical observables at each target `beta_m`.
    """
    n = ext.num_sites
    d = ext.local_space.dim
    if ext.init_tensors is not None:
        tensors = [np.array(t, dtype=np.complex128, copy=True) for t in ext.init_tensors]
        if ext.init_bond_charges is not None:
            bond_charges = [np.array(q, dtype=np.int64, copy=True) for q in ext.init_bond_charges]
        else:
            bond_charges = [np.zeros(t.shape[0], dtype=np.int64) for t in tensors] + [np.zeros(1, dtype=np.int64)]
        has_custom_init = True
    else:
        tensors, bond_charges = _init_tfd_super_mps(n, ext.local_space)
        has_custom_init = False
    super_site_dq = ext.super_site_dq
    use_charge_blocks = (super_site_dq is not None) and (ext.init_bond_charges is not None)
    ln_z_0 = float(ext.init_ln_z0) if ext.init_ln_z0 is not None else (float(n) * math.log(float(d)))
    u1_charges = ext.local_space.u1_charges
    u1_anc_sec = _u1_block_sectors(u1_charges) if u1_charges is not None else None

    use_tebd = evolver in ("tebd", "tebd2", "tebd4")
    if dbeta_max is not None:
        db_cap = float(dbeta_max)
    elif use_tebd or has_custom_init:
        db_cap = 0.06 / ext.energy_scale_typical_meV
    else:
        db_cap = 0.03 / ext.energy_scale_typical_meV
    use_w1_mpo = evolver == "w1_mpo"
    use_tdvp1_only = evolver == "tdvp1"
    use_hybrid_w1_tdvp2 = evolver == "hybrid_w1_tdvp2"
    use_hybrid_tdvp = evolver in ("hybrid_tdvp", "hybrid_w1_tdvp2_tdvp1")
    use_yoshida4 = evolver == "tebd4"
    bond_hs = _build_nn_bond_hamiltonians(ext) if use_tebd else []
    # Yoshida 4th-order composition weights: w1 = 1 / (2 - 2^{1/3}), w0 = 1 - 2*w1
    w1_y = 1.0 / (2.0 - (2.0 ** (1.0 / 3.0)))
    w0_y = 1.0 - 2.0 * w1_y

    beta_cur = 0.0
    log_psi_norm = 0.0
    int_u_dbeta = 0.0
    u_prev_step = (
        _expectation_physical_mpo(tensors, ext.mpo_meV)
        if (has_custom_init and measure_energy_and_c and not use_tebd)
        else float(_infinite_temperature_energy_meV(ext))
    )
    var_prev_step = (
        max(0.0, _expectation_physical_mpo_squared(tensors, ext.mpo_meV) - u_prev_step * u_prev_step)
        if (measure_energy_and_c and not use_tebd)
        else 0.0
    )
    last_du_dbeta = float("nan")
    disc_acc: List[float] = [0.0, 0.0]
    total_moves = 0
    tdvp_saturated_steps = 0
    m_pts = betas_asc.size

    ln_z_arr = np.zeros(m_pts, dtype=np.float64)
    u_tot_arr = np.zeros(m_pts, dtype=np.float64)
    var_h_arr = np.zeros(m_pts, dtype=np.float64)
    du_dbeta_arr = np.full(m_pts, np.nan, dtype=np.float64)
    mag_tot_arr = np.zeros((m_pts, 3), dtype=np.float64)
    cov_comm_arr = np.zeros((m_pts, 3, 3), dtype=np.float64)
    half_s_arr = np.zeros(m_pts, dtype=np.float64)
    max_s_arr = np.zeros(m_pts, dtype=np.float64)
    max_chi_arr = np.zeros(m_pts, dtype=np.int64)
    saved_states: List[List[np.ndarray]] = []
    last_ents = np.zeros(n - 1, dtype=np.float64)

    for idx, b_targ in enumerate(betas_asc):
        u_before_last_tebd = float("nan")
        db_last_tebd = 0.0
        while beta_cur < float(b_targ) - 1.0e-15:
            stm_check_stopped()
            # Fine step `db_cap` throughout high/intermediate T (`beta * E_typ <= 2.5`), transitioning
            # smoothly to a strictly Trotter-bounded step `<= 2.5 * db_cap` in the low-T tail so
            # O(dtau^2) BCH shift never pollutes `ln Z + beta * U` at large beta!
            if use_tebd:
                if beta_cur * ext.energy_scale_typical_meV <= 2.5:
                    geom_cap = db_cap
                else:
                    geom_cap = min(3.8 * db_cap, max(db_cap, 0.05 * beta_cur))
            elif has_custom_init:
                if beta_cur * ext.energy_scale_typical_meV <= 1.2:
                    geom_cap = db_cap
                else:
                    geom_cap = min(12.0 * db_cap, max(db_cap, 0.14 * beta_cur))
            else:
                # 2-site Krylov TDVP integrates the full MPO without Trotter bond-splitting error;
                # keep step size bounded <= 1.5 * db_cap for accurate cubic Hermite beta-quadrature.
                if beta_cur <= 1.0e-15 and int(chi_max) > 1:
                    geom_cap = min(db_cap, 0.005 / ext.energy_scale_typical_meV)
                elif beta_cur * ext.energy_scale_typical_meV <= 2.5:
                    geom_cap = 0.75 * db_cap
                else:
                    geom_cap = min(1.5 * db_cap, max(0.75 * db_cap, 0.03 * beta_cur))
            rem = float(b_targ) - beta_cur
            if rem <= 1.25 * geom_cap:
                db_step = rem
            else:
                n_rem = max(1, int(math.ceil(rem / geom_cap)))
                db_step = min(geom_cap, rem / float(n_rem))
            # Note: rho(beta) = e^{-beta H}, so |Psi(beta)> = e^{-(beta / 2) H} |TFD(0)> -> dtau = 0.5 * db_step!
            dtau = 0.5 * db_step
            active_gauge = ancilla_gauge if (beta_cur + db_step) * ext.energy_scale_typical_meV >= 0.08 else "none"
            cur_max_chi = max((int(t.shape[3]) for t in tensors[:-1]), default=1)
            if use_tebd:
                if measure_energy_and_c and (beta_cur + db_step >= float(b_targ) - 1.0e-12):
                    u_before_last_tebd = _expectation_physical_mpo(tensors, ext.mpo_meV)
                    db_last_tebd = db_step
                if use_yoshida4:
                    for wy in (w1_y, w0_y, w1_y):
                        dl, last_ents, mv = _tebd_strang_sweep(
                            tensors,
                            bond_charges,
                            bond_hs,
                            dtau_total=wy * dtau,
                            chi_max=chi_max,
                            ancilla_gauge=active_gauge,
                            use_u1_symmetry=use_u1_symmetry,
                            u1_charges_site=u1_charges,
                            u1_anc_sectors=u1_anc_sec,
                            n_disentangle_iters=n_disentangle_iters,
                            disc_acc=disc_acc,
                        )
                        log_psi_norm += dl
                        total_moves += mv
                else:
                    dl, last_ents, mv = _tebd_strang_sweep(
                        tensors,
                        bond_charges,
                        bond_hs,
                        dtau_total=dtau,
                        chi_max=chi_max,
                        ancilla_gauge=active_gauge,
                        use_u1_symmetry=use_u1_symmetry,
                        u1_charges_site=u1_charges,
                        u1_anc_sectors=u1_anc_sec,
                        n_disentangle_iters=n_disentangle_iters,
                        disc_acc=disc_acc,
                    )
                    log_psi_norm += dl
                    total_moves += mv
            elif (
                use_w1_mpo
                or (use_tdvp1_only and cur_max_chi == 1 and int(chi_max) > 1)
                or (
                    (use_hybrid_w1_tdvp2 or use_hybrid_tdvp)
                    and (
                        (beta_cur <= 1.0e-15 or cur_max_chi == 1)
                        if has_custom_init
                        else (
                            beta_cur * ext.energy_scale_typical_meV < 0.16
                            or cur_max_chi <= min(int(chi_max) - 1, 2)
                        )
                    )
                )
            ):
                # Cap step size for Taylor-type W^I MPO stability (`dtau * E_typ <= 0.025`)
                w1_sub = 1 if has_custom_init else max(1, int(math.ceil(dtau * ext.energy_scale_typical_meV / 0.025)))
                cz_ov = max(512, 8 * int(chi_max)) if has_custom_init else None
                c1_ov = max(int(chi_max), min(128, 3 * int(chi_max))) if has_custom_init else None
                for _ in range(w1_sub):
                    dl, last_ents, mv = _w1_complex_2nd_order_sweep(
                        tensors,
                        ext.mpo_meV,
                        dtau_total=dtau / float(w1_sub),
                        chi_max=chi_max,
                        ancilla_gauge=active_gauge,
                        u1_anc_sectors=u1_anc_sec,
                        n_disentangle_iters=n_disentangle_iters,
                        chi_inter_override=c1_ov,
                        chi_zip_override=cz_ov,
                        disc_acc=disc_acc,
                        bond_charges=(bond_charges if use_charge_blocks else None),
                        super_site_dq=(super_site_dq if use_charge_blocks else None),
                    )
                    log_psi_norm += dl
                    total_moves += mv
                if use_tdvp1_only and int(chi_max) > 1:
                    _expand_super_mps_for_tdvp1(tensors, ext.mpo_meV, chi_max=int(chi_max))
            elif use_tdvp1_only or (
                use_hybrid_tdvp
                and cur_max_chi >= int(chi_max)
                and (tdvp_saturated_steps % 4 != 3)
            ):
                if use_tdvp1_only and int(chi_max) > 1:
                    _expand_super_mps_for_tdvp1(tensors, ext.mpo_meV, chi_max=int(chi_max))
                dl, last_ents = _tdvp1_symmetric_sweep(
                    tensors,
                    ext.mpo_meV,
                    dtau_total=dtau,
                    bond_charges=(bond_charges if (use_charge_blocks and not use_tdvp1_only) else None),
                    super_site_dq=(super_site_dq if (use_charge_blocks and not use_tdvp1_only) else None),
                )
                log_psi_norm += dl
                tdvp_saturated_steps += 1
            else:
                dl, last_ents, mv = _tdvp2_symmetric_sweep(
                    tensors,
                    ext.mpo_meV,
                    dtau_total=dtau,
                    chi_max=chi_max,
                    ancilla_gauge=active_gauge,
                    u1_anc_sectors=u1_anc_sec,
                    n_disentangle_iters=n_disentangle_iters,
                    disc_acc=disc_acc,
                    bond_charges=(bond_charges if use_charge_blocks else None),
                    super_site_dq=(super_site_dq if use_charge_blocks else None),
                )
                log_psi_norm += dl
                total_moves += mv
                if cur_max_chi >= int(chi_max):
                    tdvp_saturated_steps += 1
            beta_cur += db_step
            if measure_energy_and_c and not use_tebd:
                u_now_step = _expectation_physical_mpo(tensors, ext.mpo_meV)
                e2_now_step = _expectation_physical_mpo_squared(tensors, ext.mpo_meV)
                var_now_step = max(0.0, e2_now_step - u_now_step * u_now_step)
                # Cubic Hermite quadrature using dU/dbeta = -Var(H) = -C / beta^2
                int_u_dbeta += (
                    0.5 * db_step * (u_prev_step + u_now_step)
                    + (db_step * db_step / 12.0) * (var_now_step - var_prev_step)
                )
                if db_step > 1.0e-15:
                    last_du_dbeta = (u_now_step - u_prev_step) / db_step
                u_prev_step = u_now_step
                var_prev_step = var_now_step

        if measure_energy_and_c and not use_tebd:
            # Thermodynamic beta-integration ln Z(beta) = ln Z_0 - int_0^beta U(b') db'
            # eliminates cumulative 2-site/1-site TDVP subspace mismatch and SVD norm drift at finite chi!
            ln_z_arr[idx] = ln_z_0 - int_u_dbeta
        else:
            ln_z_arr[idx] = ln_z_0 + 2.0 * log_psi_norm
        half_s_arr[idx] = float(last_ents[(n - 1) // 2])
        max_s_arr[idx] = float(np.max(last_ents))
        max_chi_arr[idx] = max(int(t.shape[3]) for t in tensors[:-1])

        if measure_energy_and_c:
            if not use_tebd and beta_cur > 0.0:
                u_tot_arr[idx] = u_prev_step
                var_h_arr[idx] = var_prev_step
                du_dbeta_arr[idx] = last_du_dbeta
            else:
                e_val = _expectation_physical_mpo(tensors, ext.mpo_meV)
                e2_val = _expectation_physical_mpo_squared(tensors, ext.mpo_meV)
                u_tot_arr[idx] = e_val
                var_h_arr[idx] = max(0.0, e2_val - e_val * e_val)
                if db_last_tebd > 1.0e-15 and math.isfinite(u_before_last_tebd):
                    du_dbeta_arr[idx] = (e_val - u_before_last_tebd) / db_last_tebd

        # Measure magnetizations (1-body fast pass, or pulled-back MPO when physical_frame is multi-site)
        for a in range(3):
            if len(ext.mag_site_ops_muB[a]) == n:
                ma, ma2 = _expectation_one_body_sum_and_covariance(tensors, ext.mag_site_ops_muB[a])
                mag_tot_arr[idx, a] = ma
                cov_comm_arr[idx, a, a] = max(0.0, ma2 - ma * ma)
            elif ext.mag_mpos_muB[a] is not None:
                mag_tot_arr[idx, a] = _expectation_physical_mpo(tensors, ext.mag_mpos_muB[a])
        for a in range(3):
            for b in range(a + 1, 3):
                if (
                    (ext.mag_commutes_with_h[a] or ext.mag_commutes_with_h[b])
                    and len(ext.mag_site_ops_muB[a]) == n
                    and len(ext.mag_site_ops_muB[b]) == n
                ):
                    _, mab = _expectation_one_body_sum_and_covariance(
                        tensors, ext.mag_site_ops_muB[a], ext.mag_site_ops_muB[b]
                    )
                    cov_ab = mab - mag_tot_arr[idx, a] * mag_tot_arr[idx, b]
                    cov_comm_arr[idx, a, b] = cov_ab
                    cov_comm_arr[idx, b, a] = cov_ab

        if save_states:
            saved_states.append([t.copy() for t in tensors])

        if stm_run_node is not None:
            orig_i = int(asc_to_orig_idx[idx]) if (asc_to_orig_idx is not None and idx < len(asc_to_orig_idx)) else None
            u_s_pt = (u_tot_arr[idx] / float(n)) if measure_energy_and_c else None
            c_m_pt = (
                ((R_GAS_J_PER_MOL_K / float(n)) * float(b_targ) * float(b_targ) * var_h_arr[idx])
                if measure_energy_and_c
                else None
            )
            s_m_pt = (
                ((R_GAS_J_PER_MOL_K / float(n)) * (ln_z_arr[idx] + float(b_targ) * u_tot_arr[idx]))
                if measure_energy_and_c
                else None
            )
            stm_run_node.publish_python_finite_temperature(
                phase=stm_phase,
                completed_units=stm_offset + idx + 1,
                total_units=(stm_total if stm_total > 0 else None),
                temp_index=(orig_i if measure_energy_and_c else None),
                state_label=("cooled" if measure_energy_and_c else None),
                u_per_site_meV=u_s_pt,
                c_J_mol_K=c_m_pt,
                s_J_mol_K=s_m_pt,
                half_cut_entropy=(float(half_s_arr[idx]) if measure_energy_and_c else None),
                max_bond_dim=(int(max_chi_arr[idx]) if measure_energy_and_c else None),
            )

    out_d: Dict[str, Any] = {
        "ln_z": ln_z_arr,
        "u_tot": u_tot_arr,
        "var_h": var_h_arr,
        "du_dbeta": du_dbeta_arr,
        "mag_tot": mag_tot_arr,
        "cov_comm": cov_comm_arr,
        "half_s": half_s_arr,
        "max_s": max_s_arr,
        "max_chi": max_chi_arr,
        "moves": total_moves,
        "max_discarded_weight": float(disc_acc[0]),
        "cumulative_discarded_weight": float(disc_acc[1]),
    }
    if save_states:
        out_d["saved_states"] = saved_states
    return out_d


def _spec_is_time_reversal_symmetric(spec: Any, ext: _ExtractedPhysicalHamiltonian | None = None) -> bool:
    """Returns `True` when `H_0` has zero external magnetic / chiral fields (`<M(-dB)> == -<M(+dB)>` identically)."""
    if hasattr(spec, "is_time_reversal_symmetric"):
        if not bool(spec.is_time_reversal_symmetric()):
            return False
    for fld in ("h111", "kappa", "hz", "hx", "hy", "hx_toric", "hz_toric", "pinning_field", "hz_imp"):
        val = getattr(spec, fld, None)
        if val is not None and abs(float(val)) > 1.0e-15:
            return False
    b_sph = getattr(spec, "B_spherical_cryst", None)
    if b_sph is not None and len(b_sph) >= 1 and abs(float(b_sph[0])) > 1.0e-15:
        return False
    if hasattr(spec, "resolved_b_cubic") and callable(getattr(spec, "resolved_b_cubic")):
        b_res = np.asarray(spec.resolved_b_cubic(), dtype=np.float64)
        if b_res.size > 0 and float(np.linalg.norm(b_res)) > 1.0e-15:
            return False
    for vec_fld in ("B_cubic", "B_cryst", "B_field", "layer_fields"):
        vec = getattr(spec, vec_fld, None)
        if vec is not None and any(abs(float(x)) > 1.0e-15 for x in np.asarray(vec, dtype=np.float64).reshape(-1)):
            return False

    def _has_nonzero_field_collection(lf_val: Any) -> bool:
        if lf_val is None:
            return False
        if isinstance(lf_val, Mapping):
            for v in lf_val.values():
                if float(np.linalg.norm(np.asarray(v, dtype=np.float64))) > 1.0e-15:
                    return True
            return False
        arr_lf = np.asarray(lf_val, dtype=np.float64)
        return bool(arr_lf.size > 0 and float(np.max(np.abs(arr_lf))) > 1.0e-15)

    for lf_attr in ("local_fields", "site_fields", "local_hz"):
        if _has_nonzero_field_collection(getattr(spec, lf_attr, None)):
            return False

    meta_sp = getattr(spec, "metadata", None)
    if isinstance(meta_sp, Mapping):
        if "B_cubic_T" in meta_sp:
            if float(np.linalg.norm(np.asarray(meta_sp["B_cubic_T"], dtype=np.float64))) > 1.0e-15:
                return False
        for lf_key in ("local_fields", "site_fields", "local_hz", "layer_fields"):
            if _has_nonzero_field_collection(meta_sp.get(lf_key)):
                return False

    if (
        ext is not None
        and ext.local_space.kind.startswith("spin")
        and (ext.physical_frame is None or isinstance(ext.physical_frame, IdentityFrame))
    ):
        d = int(ext.local_space.dim)
        u_trs = np.zeros((d, d), dtype=np.complex128)
        for j in range(d):
            u_trs[j, d - 1 - j] = -1.0 if (j & 1) else 1.0
        tol_trs = 1.0e-13 * max(1.0, float(ext.energy_scale_typical_meV))
        for h1 in ext.onsite_ops_meV.values():
            h1_t = u_trs @ np.conj(h1) @ u_trs.conj().T
            if float(np.linalg.norm(h1_t - h1, ord="fro")) > tol_trs:
                return False
    return True


def _warn_if_tj_grand_canonical_ignores_filling(sp: Any, caller_name: str) -> None:
    """Warn whenever a grand-canonical t-J solver is given a canonical filling (n_holes/n_elec/n_up/n_down)."""
    is_tj = bool(getattr(sp, "is_tj_lattice", False) or type(sp).__name__ == "TJLatticeModel")
    if not is_tj:
        return
    meta = getattr(sp, "metadata", None)
    meta_has_n = isinstance(meta, Mapping) and any(
        meta.get(k) is not None for k in ("n_holes", "n_elec", "n_up", "n_down")
    )
    has_fixed_n = (
        getattr(sp, "n_holes", None) is not None
        or getattr(sp, "n_elec", None) is not None
        or getattr(sp, "n_up", None) is not None
        or getattr(sp, "n_down", None) is not None
        or meta_has_n
    )
    if has_fixed_n:
        import warnings as _warnings

        _warnings.warn(
            f"{caller_name} on a t-J model evaluates the grand-canonical ensemble "
            f"(controlled by mu={float(getattr(sp, 'mu', 0.0) or 0.0):g}, ignoring fixed "
            f"n_holes/n_elec/n_up/n_down filling); use run_tj_thermodynamics(..., "
            f"ensemble='canonical_n') for fixed-electron-number canonical calculations.",
            UserWarning,
            stacklevel=3,
        )


def run_purification_thermodynamics(
    spec: Any,
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    chi_max: int = 24,
    ancilla_gauge: str = "hauschild_u4",
    physical_frame: UnitaryFrame | str | None = None,
    use_u1_symmetry: bool | str = "auto",
    evolver: str = "auto",
    dbeta_max: float | None = None,
    n_disentangle_iters: int = 5,
    energy_unit: str | None = None,
    g_tensor: np.ndarray | None = None,
    van_vleck_chi_emu_per_mol: np.ndarray | None = None,
    include_metadata_van_vleck: bool = True,
    compute_susceptibility: bool = True,
    kubo_mode: str = "auto",
    finite_field_delta_T: float | None = None,
    verify_kubo_linearity: bool = True,
    optimize_1d_ordering: bool | str = "auto",
    compress_mpo: bool = True,
    use_cpp: bool = True,
) -> PurificationResult:
    """
    Evaluates finite-temperature MPS purification thermodynamics (`F(T)`, `U(T)`, `C_mag(T)`,
    `S_mag(T)`, `<M(T)>`) and `[H, M_a] != 0`-safe Kubo susceptibility `chi_{ab}(T)` [in `emu / mol`].

    - `ancilla_gauge`: `"none"` (`"standard"`), `"hauschild_u4"` (`"hauschild"`), `"hauschild_u1"`,
      `"ancilla_clifford"`, or `"ancilla_u1_clifford"`.
    - `use_u1_symmetry`: `"auto"`, `True`, or `False`. Enables explicit `U(1)` charge-block-diagonal
      SVD in TEBD whenever `[H, S_tot^z] == 0` and the ancilla gauge preserves `U(1)` (`"none"`,
      `"hauschild_u1"`, or `"ancilla_u1_clifford"`).
    - `kubo_mode`: `"auto"` (uses exact zero-cost equal-time covariance ONLY on axes proven by
      `_check_one_body_sum_commutes` to satisfy `[H, M_b] == 0`, and centered finite-field linear
      response on all `[H, M_b] != 0` axes) or `"finite_field"` (forces centered finite-field
      differentiation on all 3 axes).
    """
    t0 = time.perf_counter()
    is_custom_lme = hasattr(spec, "to_extracted_purification_hamiltonian")
    sp = spec if is_custom_lme else SpinModelSpec.of(spec)
    fam_label = str(getattr(sp, "family", "multilevel_cef"))
    temps_in = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps_in.size == 0 or not np.all(np.isfinite(temps_in)) or np.any(temps_in <= 0.0):
        raise ValueError("temperatures_K must be a non-empty array of strictly positive temperatures [K].")

    is_tj_input = bool(getattr(sp, "is_tj_lattice", False) or type(sp).__name__ == "TJLatticeModel")
    ens_label = "grand_canonical" if is_tj_input else "canonical_spin"
    _warn_if_tj_grand_canonical_ignores_filling(sp, "run_purification_thermodynamics")

    e_unit = coupling_unit(sp, energy_unit)
    e_scale = energy_to_mev(1.0, e_unit)

    gauge_norm = str(ancilla_gauge).strip().lower()
    ext0 = _extract_purification_hamiltonian(
        sp,
        energy_scale_meV=e_scale,
        g_tensor_override=g_tensor,
        van_vleck_chi_override=van_vleck_chi_emu_per_mol,
        include_metadata_van_vleck=include_metadata_van_vleck,
        physical_frame=physical_frame,
        optimize_1d_ordering=optimize_1d_ordering,
        compress_mpo=compress_mpo,
    )

    ev_low = str(evolver).strip().lower()
    if ev_low == "auto":
        ev_used = "tebd" if ext0.is_nearest_neighbor_1d else "hybrid_w1_tdvp2"
    elif ev_low in (
        "tebd",
        "tebd2",
        "tebd4",
        "w1_mpo",
        "tdvp2",
        "tdvp1",
        "hybrid_w1_tdvp2",
        "hybrid_tdvp",
        "hybrid_w1_tdvp2_tdvp1",
    ):
        if ev_low.startswith("tebd") and not ext0.is_nearest_neighbor_1d:
            raise ValueError(
                f"TEBD requires nearest-neighbor 1D interactions; use evolver='hybrid_tdvp', "
                f"'hybrid_w1_tdvp2', 'w1_mpo', 'tdvp1', or 'auto' for {fam_label!r} / periodic / framed models."
            )
        if ev_low == "tdvp2" and not ext0.is_nearest_neighbor_1d:
            raise ValueError(
                f"Pure evolver='tdvp2' from chi=1 misses non-nearest-neighbor bonds; use evolver='hybrid_w1_tdvp2', "
                f"'hybrid_tdvp', 'w1_mpo', or 'auto' (or enable optimize_1d_ordering) for {fam_label!r}."
            )
        ev_used = ev_low
    else:
        raise ValueError(
            f"Unknown evolver {evolver!r}; expected 'auto', 'tebd', 'tebd4', 'w1_mpo', "
            f"'tdvp2', 'tdvp1', 'hybrid_w1_tdvp2', or 'hybrid_tdvp'."
        )

    gauge_preserves_u1 = gauge_norm in ("none", "standard", "identity", "hauschild_u1", "ancilla_u1_clifford")
    if isinstance(use_u1_symmetry, str) and use_u1_symmetry.strip().lower() == "auto":
        u1_active = bool(ev_used.startswith("tebd") and ext0.conserves_u1_sz and gauge_preserves_u1)
    else:
        u1_active = bool(use_u1_symmetry)
        if u1_active and (not ext0.conserves_u1_sz or not gauge_preserves_u1 or not ev_used.startswith("tebd")):
            raise ValueError(
                f"use_u1_symmetry=True requires nearest-neighbor TEBD, [H, S_tot^z] == 0 "
                f"(got {ext0.conserves_u1_sz}), and a U(1)-preserving ancilla_gauge (got {gauge_norm!r})."
            )

    # Sort temperatures descending (ascending beta = 1 / (k_B T)) for single-pass cooling
    betas_in = 1.0 / (KB_MEV_PER_K * temps_in)
    order_asc = np.argsort(betas_in, kind="stable")
    inv_order = np.argsort(order_asc)
    betas_asc = betas_in[order_asc]
    asc_to_orig = [int(x) for x in order_asc]

    n_sites = ext0.num_sites
    n_t = temps_in.size
    chi_ten_asc = np.zeros((n_t, 3, 3), dtype=np.float64)
    axes_methods: List[str] = ["skipped", "skipped", "skipped"]
    linearity_rel_diff: float | None = None

    km = str(kubo_mode).strip().lower()
    if compute_susceptibility and km not in ("auto", "finite_field"):
        raise ValueError(f"Unknown kubo_mode {kubo_mode!r}; expected 'auto' or 'finite_field'.")

    kt_min = 1.0 / float(betas_asc[-1])
    m_scale_muB = [1.0, 1.0, 1.0]
    for b_ax in range(3):
        if len(ext0.mag_site_ops_muB[b_ax]) > 0:
            ms = max(float(np.linalg.norm(m_op, ord=2)) for m_op in ext0.mag_site_ops_muB[b_ax])
            if ms > 1.0e-12:
                m_scale_muB[b_ax] = ms
    db_T_axes = [0.0, 0.0, 0.0]
    for b_ax in range(3):
        if finite_field_delta_T is not None:
            db_T_axes[b_ax] = float(finite_field_delta_T)
        else:
            e_ref = min(kt_min, ext0.energy_scale_typical_meV)
            db_T_axes[b_ax] = max(
                1.0e-7,
                min(0.055, 0.04 * e_ref / (max(1.0e-3, m_scale_muB[b_ax]) * MUB_MEV_PER_T)),
            )
    tr_sym = _spec_is_time_reversal_symmetric(sp, ext0)

    traj_plan: List[Tuple[str, int, _ExtractedPhysicalHamiltonian, str, str, bool]] = [
        ("base", -1, ext0, ev_used, gauge_norm, u1_active)
    ]
    linearity_axes: List[int] = []
    if compute_susceptibility:
        for b_ax in range(3):
            use_comm = (km == "auto") and ext0.mag_commutes_with_h[b_ax] and len(ext0.mag_site_ops_muB[b_ax]) == n_sites
            if use_comm:
                axes_methods[b_ax] = "commuting_exact_covariance"
            else:
                axes_methods[b_ax] = "trs_odd_finite_field_kubo" if tr_sym else "centered_finite_field_kubo"
                db_ax = db_T_axes[b_ax]
                b_plus = [0.0, 0.0, 0.0]
                b_plus[b_ax] = +db_ax
                ext_p = _extract_purification_hamiltonian(
                    sp,
                    energy_scale_meV=e_scale,
                    g_tensor_override=g_tensor,
                    van_vleck_chi_override=van_vleck_chi_emu_per_mol,
                    include_metadata_van_vleck=include_metadata_van_vleck,
                    physical_frame=physical_frame,
                    extra_field_cubic_T=b_plus,
                    optimize_1d_ordering=optimize_1d_ordering,
                    compress_mpo=compress_mpo,
                    fixed_mps_to_orig=ext0.mps_to_orig,
                )
                ev_pert = (
                    ("tebd4" if ev_used == "tebd4" else "tebd")
                    if (ev_used.startswith("tebd") and ext_p.is_nearest_neighbor_1d)
                    else (
                        ev_used
                        if ev_used in ("tdvp2", "tdvp1", "w1_mpo", "hybrid_w1_tdvp2", "hybrid_tdvp", "hybrid_w1_tdvp2_tdvp1")
                        else "hybrid_w1_tdvp2"
                    )
                )
                u1_pert = bool(u1_active and ext_p.conserves_u1_sz and ev_pert.startswith("tebd"))
                g_pert = (
                    "hauschild_u4"
                    if (gauge_norm == "hauschild_u1" and not ext_p.conserves_u1_sz)
                    else (
                        "ancilla_clifford"
                        if (gauge_norm == "ancilla_u1_clifford" and not ext_p.conserves_u1_sz)
                        else gauge_norm
                    )
                )
                traj_plan.append(("plus1", b_ax, ext_p, ev_pert, g_pert, u1_pert))
                if not tr_sym:
                    b_minus = [0.0, 0.0, 0.0]
                    b_minus[b_ax] = -db_ax
                    ext_m = _extract_purification_hamiltonian(
                        sp,
                        energy_scale_meV=e_scale,
                        g_tensor_override=g_tensor,
                        van_vleck_chi_override=van_vleck_chi_emu_per_mol,
                        include_metadata_van_vleck=include_metadata_van_vleck,
                        physical_frame=physical_frame,
                        extra_field_cubic_T=b_minus,
                        optimize_1d_ordering=optimize_1d_ordering,
                        compress_mpo=compress_mpo,
                        fixed_mps_to_orig=ext0.mps_to_orig,
                    )
                    traj_plan.append(("minus1", b_ax, ext_m, ev_pert, g_pert, u1_pert))

                if verify_kubo_linearity:
                    linearity_axes.append(b_ax)
                    b_p2 = [0.0, 0.0, 0.0]
                    b_p2[b_ax] = +2.0 * db_ax
                    ext_p2 = _extract_purification_hamiltonian(
                        sp,
                        energy_scale_meV=e_scale,
                        g_tensor_override=g_tensor,
                        physical_frame=physical_frame,
                        extra_field_cubic_T=b_p2,
                        optimize_1d_ordering=optimize_1d_ordering,
                        compress_mpo=compress_mpo,
                        fixed_mps_to_orig=ext0.mps_to_orig,
                    )
                    traj_plan.append(("plus2", b_ax, ext_p2, ev_pert, g_pert, u1_pert))
                    if not tr_sym:
                        b_m2 = [0.0, 0.0, 0.0]
                        b_m2[b_ax] = -2.0 * db_ax
                        ext_m2 = _extract_purification_hamiltonian(
                            sp,
                            energy_scale_meV=e_scale,
                            g_tensor_override=g_tensor,
                            physical_frame=physical_frame,
                            extra_field_cubic_T=b_m2,
                            optimize_1d_ordering=optimize_1d_ordering,
                            compress_mpo=compress_mpo,
                            fixed_mps_to_orig=ext0.mps_to_orig,
                        )
                        traj_plan.append(("minus2", b_ax, ext_m2, ev_pert, g_pert, u1_pert))

    cpp_supported_gauges = ("none", "standard", "identity", "hauschild_u4", "hauschild_u1")
    can_use_cpp = bool(
        use_cpp
        and _cpp is not None
        and hasattr(_cpp, "run_purification_trajectories_parallel")
        and all(entry[4] in cpp_supported_gauges for entry in traj_plan)
    )
    backend_str = "cpp20_kamestm" if can_use_cpp else "python"
    tot_stm_units = len(traj_plan) * n_t

    with scoped_solver_run(
        action="run_purification_thermodynamics",
        family=fam_label,
        solver="purification",
    ) as (run_node, is_top):
        if is_top:
            run_node.init_finite_temperature(
                temps_in,
                solver="purification",
                total_units=tot_stm_units,
                total_samples=0,
                phase="cooling_zero_field_tfd",
                backend=backend_str,
            )
            if can_use_cpp and run_node._cpp_handle is not None:
                run_node._cpp_handle.init_finite_temperature(
                    temps_in.tolist(), "cooling_zero_field_tfd", tot_stm_units, 0
                )

        dbeta_eff = (
            float(dbeta_max)
            if dbeta_max is not None
            else (
                0.06 / ext0.energy_scale_typical_meV
                if (ev_used.startswith("tebd") or ext0.init_tensors is not None)
                else 0.03 / ext0.energy_scale_typical_meV
            )
        )
        traj_outputs: Dict[Tuple[str, int], Dict[str, Any]] = {}
        if can_use_cpp:
            u1_ch_list = (
                [int(q) for q in ext0.local_space.u1_charges]
                if ext0.local_space.u1_charges is not None
                else []
            )
            ham_dicts = [
                _ext_to_cpp_ham_dict(entry[2], include_bond_hs=entry[3].startswith("tebd"))
                for entry in traj_plan
            ]
            raw_list = _cpp.run_purification_trajectories_parallel(
                ham_dicts,
                betas_asc.tolist(),
                int(chi_max),
                [entry[3] for entry in traj_plan],
                [entry[4] for entry in traj_plan],
                [bool(entry[5]) for entry in traj_plan],
                u1_ch_list,
                dbeta_eff,
                int(n_disentangle_iters),
                (asc_to_orig if is_top else []),
            )
            for entry, raw_d in zip(traj_plan, raw_list):
                traj_outputs[(entry[0], entry[1])] = {
                    "ln_z": np.asarray(raw_d["ln_z"], dtype=np.float64),
                    "u_tot": np.asarray(raw_d["u_tot"], dtype=np.float64),
                    "var_h": np.asarray(raw_d["var_h"], dtype=np.float64),
                    "du_dbeta": np.asarray(raw_d["du_dbeta"], dtype=np.float64) if "du_dbeta" in raw_d else np.full(n_t, np.nan, dtype=np.float64),
                    "mag_tot": np.asarray(raw_d["mag_tot"], dtype=np.float64),
                    "cov_comm": np.asarray(raw_d["cov_comm"], dtype=np.float64),
                    "half_s": np.asarray(raw_d["half_s"], dtype=np.float64),
                    "max_s": np.asarray(raw_d["max_s"], dtype=np.float64),
                    "max_chi": np.asarray(raw_d["max_chi"], dtype=np.int64),
                    "moves": int(raw_d["moves"]),
                    "max_discarded_weight": float(raw_d.get("max_discarded_weight", 0.0)),
                    "cumulative_discarded_weight": float(raw_d.get("cumulative_discarded_weight", 0.0)),
                }
        else:
            for t_i, (tag, b_ax, ext_obj, ev_s, g_s, u1_b) in enumerate(traj_plan):
                ph_lbl = "cooling_zero_field_tfd" if tag == "base" else f"kubo_{tag}_axis_{b_ax}"
                traj_outputs[(tag, b_ax)] = _cool_single_trajectory(
                    ext_obj,
                    betas_asc,
                    chi_max=int(chi_max),
                    evolver=ev_s,
                    ancilla_gauge=g_s,
                    use_u1_symmetry=u1_b,
                    dbeta_max=dbeta_max,
                    n_disentangle_iters=int(n_disentangle_iters),
                    measure_energy_and_c=(tag == "base"),
                    stm_run_node=(run_node if is_top else None),
                    asc_to_orig_idx=asc_to_orig,
                    stm_offset=t_i * n_t,
                    stm_total=tot_stm_units,
                    stm_phase=ph_lbl,
                )

        base_traj = traj_outputs[("base", -1)]
        if compute_susceptibility:
            for b_ax in range(3):
                if axes_methods[b_ax] == "commuting_exact_covariance":
                    for a_ax in range(3):
                        if len(ext0.mag_site_ops_muB[a_ax]) == n_sites:
                            chi_ion_col = (betas_asc * base_traj["cov_comm"][:, a_ax, b_ax]) / float(n_sites)
                            chi_ten_asc[:, a_ax, b_ax] = CHI_ION_MEV_TO_EMU_PER_MOL * chi_ion_col
                else:
                    db_ax = db_T_axes[b_ax]
                    tr_p = traj_outputs[("plus1", b_ax)]
                    if tr_sym:
                        denom_mev = MUB_MEV_PER_T * db_ax * float(n_sites)
                        chi_ion_col_3 = (tr_p["mag_tot"] - base_traj["mag_tot"]) / denom_mev
                    else:
                        tr_m = traj_outputs[("minus1", b_ax)]
                        denom_mev = 2.0 * MUB_MEV_PER_T * db_ax * float(n_sites)
                        chi_ion_col_3 = (tr_p["mag_tot"] - tr_m["mag_tot"]) / denom_mev
                    chi_ten_asc[:, :, b_ax] = CHI_ION_MEV_TO_EMU_PER_MOL * chi_ion_col_3

                    if b_ax in linearity_axes:
                        tr_p2 = traj_outputs[("plus2", b_ax)]
                        if tr_sym:
                            chi_2 = CHI_ION_MEV_TO_EMU_PER_MOL * (
                                (tr_p2["mag_tot"][:, b_ax] - base_traj["mag_tot"][:, b_ax])
                                / (2.0 * MUB_MEV_PER_T * db_ax * float(n_sites))
                            )
                        else:
                            tr_m2 = traj_outputs[("minus2", b_ax)]
                            chi_2 = CHI_ION_MEV_TO_EMU_PER_MOL * (
                                (tr_p2["mag_tot"][:, b_ax] - tr_m2["mag_tot"][:, b_ax])
                                / (4.0 * MUB_MEV_PER_T * db_ax * float(n_sites))
                            )
                        chi_1 = chi_ten_asc[:, b_ax, b_ax]
                        scale_c = np.maximum(1.0e-4, np.abs(chi_1))
                        diff_ax = float(np.max(np.abs(chi_1 - chi_2) / scale_c))
                        linearity_rel_diff = diff_ax if linearity_rel_diff is None else max(linearity_rel_diff, diff_ax)

            for idx in range(n_t):
                c_sym = 0.5 * (chi_ten_asc[idx] + chi_ten_asc[idx].T) + ext0.van_vleck_chi_emu_per_mol
                chi_ten_asc[idx] = c_sym

        ln_z = base_traj["ln_z"][inv_order]
        u_tot = base_traj["u_tot"][inv_order]
        var_h = base_traj["var_h"][inv_order]
        betas = betas_in
        f_site = (-ln_z / betas) / float(n_sites)
        u_site = u_tot / float(n_sites)
        c_mol = (R_GAS_J_PER_MOL_K / float(n_sites)) * (betas * betas * var_h)
        s_mol = (R_GAS_J_PER_MOL_K / float(n_sites)) * (ln_z + betas * u_tot)
        mag_site = (base_traj["mag_tot"][inv_order] / float(n_sites)) + ext0.mu_vv_per_site_muB[None, :]
        if compute_susceptibility:
            chi_ten = chi_ten_asc[inv_order]
            chi_iso = np.trace(chi_ten, axis1=1, axis2=2) / 3.0
        else:
            chi_ten = np.full((n_t, 3, 3), np.nan, dtype=np.float64)
            chi_iso = np.full(n_t, np.nan, dtype=np.float64)

        max_disc = float(base_traj.get("max_discarded_weight", 0.0))
        cum_disc = float(base_traj.get("cumulative_discarded_weight", 0.0))
        conv_warnings: List[str] = []
        is_converged = True
        max_chi_used_all = int(np.max(base_traj["max_chi"])) if base_traj["max_chi"].size > 0 else 1
        if max_disc > 4.0e-5 or cum_disc > 5.0e-3:  # tuned: per-step and cumulative SVD truncation thresholds for V16-20/V16-21 (<15% C_v drift)
            is_converged = False
            conv_warnings.append(
                f"SVD truncation exceeded threshold at chi_max={int(chi_max)} "
                f"(max_discarded_weight={max_disc:.3e}, cumulative_discarded_weight={cum_disc:.3e})."
            )
        if max_chi_used_all >= int(chi_max):
            du_db_orig = base_traj.get("du_dbeta")
            if du_db_orig is not None:
                du_db = np.asarray(du_db_orig, dtype=np.float64)[inv_order]
                c_fd = -(R_GAS_J_PER_MOL_K / float(n_sites)) * (betas * betas * du_db)
                valid_fd = np.isfinite(c_fd) & (np.maximum(np.abs(c_mol), np.abs(c_fd)) > 0.05)
                if np.any(valid_fd):
                    rel_c_diff = float(
                        np.max(
                            np.abs(c_mol[valid_fd] - c_fd[valid_fd])
                            / np.maximum(np.abs(c_fd[valid_fd]), 0.05)
                        )
                    )
                    if rel_c_diff > 0.10:  # tuned: >10% fluctuation-vs-dU/dT specific-heat mismatch at saturated bond dimension (avoids 2-point FD false positives in V16-21)
                        is_converged = False
                        conv_warnings.append(
                            f"Fluctuation specific heat C = beta^2 Var(H) disagrees with finite-difference dU/dT "
                            f"by {100.0 * rel_c_diff:.1f}% at saturated bond dimension chi_max={int(chi_max)}."
                        )
        if linearity_rel_diff is not None and linearity_rel_diff > 0.05:
            conv_warnings.append(
                f"Finite-field Kubo susceptibility linearity check deviated by {100.0 * linearity_rel_diff:.2f}%."
            )

        fr_name = ext0.physical_frame.name if ext0.physical_frame is not None else "identity"
        elapsed = time.perf_counter() - t0
        res = PurificationResult(
            evolver_used=ev_used,
            ancilla_gauge=gauge_norm,
            physical_frame_name=fr_name,
            used_u1_symmetry=u1_active,
            num_sites=n_sites,
            local_dim=ext0.local_space.dim,
            chi_max=int(chi_max),
            temperatures_K=temps_in.copy(),
            free_energy_per_site_meV=f_site,
            internal_energy_per_site_meV=u_site,
            specific_heat_J_per_mol_K=c_mol,
            entropy_J_per_mol_K=s_mol,
            magnetization_per_site_muB=mag_site,
            chi_kubo_tensor_emu_per_mol=chi_ten,
            chi_iso_emu_per_mol=chi_iso,
            van_vleck_chi_added_emu_per_mol=ext0.van_vleck_chi_emu_per_mol.copy(),
            half_cut_entropies=base_traj["half_s"][inv_order],
            max_bond_entropies=base_traj["max_s"][inv_order],
            max_bond_dims_used=base_traj["max_chi"][inv_order],
            disentangle_moves_total=int(base_traj["moves"]),
            kubo_axes_methods=(axes_methods[0], axes_methods[1], axes_methods[2]),
            kubo_linearity_max_rel_diff=linearity_rel_diff,
            wall_time_s=elapsed,
            backend_used=backend_str,
            used_rcm_ordering=bool(ext0.used_rcm_ordering),
            site_permutation=ext0.mps_to_orig,
            mpo_bond_dim_raw=int(ext0.mpo_bond_dim_raw),
            mpo_bond_dim_compressed=int(ext0.mpo_bond_dim_compressed),
            ensemble=ens_label,
            max_discarded_weight=max_disc,
            cumulative_discarded_weight=cum_disc,
            converged=is_converged,
            warnings=tuple(conv_warnings),
        )
        if is_top:
            run_node.publish_python_finite_temperature(
                phase="completed",
                completed_units=tot_stm_units,
                total_units=tot_stm_units,
                state_label="done",
                u_per_site_meV=u_site,
                c_J_mol_K=c_mol,
                s_J_mol_K=s_mol,
                chi_iso_emu_mol=chi_iso if compute_susceptibility else None,
                half_cut_entropy=res.half_cut_entropies,
                max_bond_dim=res.max_bond_dims_used,
                backend=backend_str,
            )
            if can_use_cpp and run_node._cpp_handle is not None:
                for k_i in range(n_t):
                    run_node._cpp_handle.publish_finite_temperature_point(
                        "completed",
                        tot_stm_units,
                        tot_stm_units,
                        k_i,
                        "done",
                        float(u_site[k_i]),
                        float(c_mol[k_i]),
                        float(s_mol[k_i]),
                        float(chi_iso[k_i]) if compute_susceptibility else float("nan"),
                        float(res.half_cut_entropies[k_i]),
                        int(res.max_bond_dims_used[k_i]),
                        -1,
                    )
            run_node.mark_completed(res.to_summary_dict(), certificate_issued=bool(res.converged))
        return res


def exact_xx_open_chain_thermodynamics(
    n_sites: int,
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    J_meV: float = 1.0,
    hz_meV: float = 0.0,
    g_zz: float = 2.0,
) -> Dict[str, np.ndarray]:
    """
    Machine-exact analytical Jordan-Wigner Fermi-Dirac thermodynamics (`F`, `U`, `C`, `S`, `chi_zz`)
    for the `L`-site open-boundary Spin-1/2 XX chain (`Jx = Jy = J, Jz = 0`, arbitrary `L = 32, 64, ...`)!
    """
    L = int(n_sites)
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    betas = 1.0 / (KB_MEV_PER_K * temps)
    k_idx = np.arange(1, L + 1, dtype=np.float64)
    eps_k = float(J_meV) * np.cos(math.pi * k_idx / float(L + 1)) - float(hz_meV)
    const_e = 0.5 * float(L) * float(hz_meV)

    # Shape: (n_T, L)
    be = betas[:, None] * eps_k[None, :]
    # Overflow-safe Fermi-Dirac occupation f = 1 / (1 + exp(be)) and ln(1 + exp(-be))
    f_occ = np.where(be >= 0.0, np.exp(-np.minimum(be, 500.0)) / (1.0 + np.exp(-np.minimum(be, 500.0))), 1.0 / (1.0 + np.exp(np.maximum(be, -500.0))))
    ln_1p_exp = np.maximum(0.0, -be) + np.log1p(np.exp(-np.abs(be)))

    ln_z = -betas * const_e + np.sum(ln_1p_exp, axis=1)
    u_tot = const_e + np.sum(f_occ * eps_k[None, :], axis=1)
    var_f = f_occ * (1.0 - f_occ)
    var_h = np.sum(var_f * (eps_k[None, :] ** 2), axis=1)
    var_sz = np.sum(var_f, axis=1)

    return {
        "temperatures_K": temps,
        "free_energy_per_site_meV": (-ln_z / betas) / float(L),
        "internal_energy_per_site_meV": u_tot / float(L),
        "specific_heat_J_per_mol_K": (R_GAS_J_PER_MOL_K / float(L)) * (betas * betas * var_h),
        "entropy_J_per_mol_K": (R_GAS_J_PER_MOL_K / float(L)) * (np.sum(ln_1p_exp + be * f_occ, axis=1)),
        "chi_zz_emu_per_mol": CHI_ION_MEV_TO_EMU_PER_MOL * (betas * (float(g_zz) ** 2) * var_sz / float(L)),
    }


# ============================================================================
# 6. Ancilla-Gauge Benchmark & Gatekeeper Verdict (`benchmark_purification_gauges`)
# ============================================================================


@dataclass(frozen=True)
class PurificationCandidateSpec:
    name: str
    ancilla_gauge: str
    use_u1_symmetry: bool | str = "auto"
    physical_frame: UnitaryFrame | str | None = None
    chi_max: int | None = None


def benchmark_purification_gauges(
    spec: SpinModelSpec | Mapping[str, Any],
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    candidates: Sequence[PurificationCandidateSpec] | None = None,
    chi_max: int = 16,
    reference_chi_max: int = 40,
    include_equal_time_standard: bool = True,
    evolver: str = "auto",
    dbeta_max: float | None = None,
    compute_susceptibility: bool = True,
) -> Dict[str, Any]:
    """
    Runs a controlled comparison at equal `chi` and at equal CPU time across Purification ancilla gauges
    (`standard` vs `standard_u1` vs `hauschild_u4` vs `hauschild_u1` vs `ancilla_clifford`),
    evaluating thermodynamic & Kubo susceptibility residuals against an exact reference
    (`exact_xx_open_chain_thermodynamics` for open 1D XX chains, `run_ftlm_thermodynamics(exact_full)`
    for small clusters, or a high-`chi` reference run for large interacting chains) and issuing
    an explicit `clifford_gatekeeper_verdict`.
    """
    from .ftlm import run_ftlm_thermodynamics

    sp = SpinModelSpec.of(spec)
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)

    ext_probe = _extract_purification_hamiltonian(sp, energy_scale_meV=1.0)
    if candidates is None:
        cands: List[PurificationCandidateSpec] = [
            PurificationCandidateSpec("standard_dense", "none", use_u1_symmetry=False),
        ]
        if ext_probe.is_nearest_neighbor_1d and ext_probe.conserves_u1_sz:
            cands.append(PurificationCandidateSpec("standard_u1_block", "none", use_u1_symmetry=True))
            cands.append(PurificationCandidateSpec("hauschild_u1_block", "hauschild_u1", use_u1_symmetry=True))
        cands.append(PurificationCandidateSpec("hauschild_u4", "hauschild_u4", use_u1_symmetry=False))
        if ext_probe.local_space.dim == 2:
            cands.append(PurificationCandidateSpec("ancilla_clifford", "ancilla_clifford", use_u1_symmetry=False))
    else:
        cands = list(candidates)

    # 1. Determine reference truth (`exact_xx_analytical`, `exact_full_ed`, or `high_chi_purification`)
    is_open_xx = (
        sp.family == "heisenberg_xyz_chain"
        and ext_probe.is_nearest_neighbor_1d
        and sp.Jx is not None
        and sp.Jy is not None
        and abs(float(sp.Jx) - float(sp.Jy)) <= 1.0e-14
        and abs(float(sp.Jz or 0.0)) <= 1.0e-14
        and (sp.Dm is None or all(abs(float(x)) <= 1.0e-14 for x in sp.Dm))
        # The closed form is the uniform chain in a uniform longitudinal field: no transverse field in any
        # notation (B_cubic, hx, h111), no vacancy, no site-dependent field.
        and bool(np.all(np.abs(np.asarray(sp.resolved_b_cubic(), dtype=np.float64)[:2]) <= 1.0e-14))
        and not sp.vacancy_sites
        and _spec_active_local_fields(sp) is None
        and not (compute_susceptibility and np.any(sp.moment_g_tensor()[2, :2]))  # it gives the response of S^z alone
    )
    dim_full = (3 ** sp.resolved_n_sites()) if sp.is_spin1 else (1 << min(30, sp.P))

    ref_info: Dict[str, Any]
    if is_open_xx:
        e_sc = energy_to_mev(1.0, coupling_unit(sp))
        hz_eff = float(sp.resolved_b_cubic()[2])
        g_mat_ref = sp.moment_g_tensor()
        if abs(hz_eff) <= 1.0e-15:
            ex = exact_xx_open_chain_thermodynamics(
                sp.resolved_n_sites(),
                temps,
                J_meV=e_sc * float(sp.Jx),
                g_zz=float(abs(g_mat_ref[2, 2])),
            )
            ref_info = {
                "kind": "exact_xx_analytical",
                "u_site": ex["internal_energy_per_site_meV"],
                "c_mol": ex["specific_heat_J_per_mol_K"],
                "s_mol": ex["entropy_J_per_mol_K"],
                "chi_zz": ex["chi_zz_emu_per_mol"],
            }
        else:
            ref_run = run_purification_thermodynamics(
                sp, temps, chi_max=int(reference_chi_max), ancilla_gauge="hauschild_u1", evolver=evolver, dbeta_max=dbeta_max, compute_susceptibility=compute_susceptibility, verify_kubo_linearity=False
            )
            ref_info = {
                "kind": f"high_chi_{reference_chi_max}",
                "u_site": ref_run.internal_energy_per_site_meV,
                "c_mol": ref_run.specific_heat_J_per_mol_K,
                "s_mol": ref_run.entropy_J_per_mol_K,
                "chi_zz": ref_run.chi_kubo_tensor_emu_per_mol[:, 2, 2],
                "chi_iso": ref_run.chi_iso_emu_per_mol,
            }
    elif sp.P <= 10 and dim_full <= 1024:
        ft_ex = run_ftlm_thermodynamics(sp, temps, method="exact_full", compute_susceptibility=compute_susceptibility)
        ref_info = {
            "kind": "exact_full_ed",
            "u_site": ft_ex.internal_energy_per_site_meV,
            "c_mol": ft_ex.specific_heat_J_per_mol_K,
            "s_mol": ft_ex.entropy_J_per_mol_K,
            "chi_zz": ft_ex.chi_kubo_tensor_emu_per_mol[:, 2, 2],
            "chi_iso": ft_ex.chi_iso_emu_per_mol,
        }
    else:
        ext_p = _extract_purification_hamiltonian(sp, energy_scale_meV=1.0)
        ref_gauge = "hauschild_u1" if (ext_p.is_nearest_neighbor_1d and ext_p.conserves_u1_sz) else "hauschild_u4"
        ref_run = run_purification_thermodynamics(
            sp,
            temps,
            chi_max=int(reference_chi_max),
            ancilla_gauge=ref_gauge,
            evolver=evolver,
            dbeta_max=dbeta_max,
            compute_susceptibility=compute_susceptibility,
            verify_kubo_linearity=False,
        )
        ref_info = {
            "kind": f"high_chi_{reference_chi_max}_{ref_gauge}",
            "u_site": ref_run.internal_energy_per_site_meV,
            "c_mol": ref_run.specific_heat_J_per_mol_K,
            "s_mol": ref_run.entropy_J_per_mol_K,
            "chi_zz": ref_run.chi_kubo_tensor_emu_per_mol[:, 2, 2],
            "chi_iso": ref_run.chi_iso_emu_per_mol,
        }

    records: List[Dict[str, Any]] = []
    for cs in cands:
        c_chi = int(cs.chi_max or chi_max)
        started = time.process_time()
        res = run_purification_thermodynamics(
            sp,
            temps,
            chi_max=c_chi,
            ancilla_gauge=cs.ancilla_gauge,
            physical_frame=cs.physical_frame,
            use_u1_symmetry=cs.use_u1_symmetry,
            evolver=evolver,
            dbeta_max=dbeta_max,
            compute_susceptibility=compute_susceptibility,
            verify_kubo_linearity=False,
        )
        cpu_time = time.process_time() - started
        u_err = float(np.max(np.abs(res.internal_energy_per_site_meV - ref_info["u_site"])))
        s_err = float(np.max(np.abs(res.entropy_J_per_mol_K - ref_info["s_mol"])))
        c_err = float(np.max(np.abs(res.specific_heat_J_per_mol_K - ref_info["c_mol"])))
        chi_err = (
            float(np.max(np.abs(res.chi_kubo_tensor_emu_per_mol[:, 2, 2] - ref_info["chi_zz"])))
            if compute_susceptibility
            else None
        )
        records.append(
            {
                "name": cs.name,
                "ancilla_gauge": res.ancilla_gauge,
                "physical_frame": res.physical_frame_name,
                "used_u1_symmetry": res.used_u1_symmetry,
                "chi_max": c_chi,
                "wall_time_s": float(res.wall_time_s),
                "cpu_time_s": cpu_time,
                "peak_half_cut_entropy": float(np.max(res.half_cut_entropies)),
                "low_T_half_cut_entropy": float(res.half_cut_entropies[int(np.argmin(temps))]),
                "disentangle_moves": int(res.disentangle_moves_total),
                "max_abs_energy_err_meV": u_err,
                "max_abs_entropy_err_J_mol_K": s_err,
                "max_abs_specific_heat_err_J_mol_K": c_err,
                "max_abs_chi_zz_err_emu_mol": chi_err,
                "result": res,
            }
        )

    # Optional standard Purification (U(1)-block or dense) of the same CPU time: wall times also depend on what else the machine does.
    non_std_times = [r["cpu_time_s"] for r in records if r["ancilla_gauge"] != "none"]
    cl_times = [
        r["cpu_time_s"]
        for r in records
        if r["ancilla_gauge"] in ("ancilla_clifford", "ancilla_u1_clifford")
    ]
    has_dense_nonstd = any((r["ancilla_gauge"] != "none") and (not r["used_u1_symmetry"]) for r in records)
    std_fastest = min(
        [r for r in records if r["ancilla_gauge"] == "none"],
        key=lambda r: r["cpu_time_s"],
        default=None,
    )
    if (
        include_equal_time_standard
        and std_fastest is not None
        and non_std_times
        and (
            max(non_std_times) > 1.35 * std_fastest["cpu_time_s"]
            or (bool(std_fastest["used_u1_symmetry"]) and has_dense_nonstd)
        )
    ):
        target_time = max(float(np.median(non_std_times)), max(cl_times, default=0.0))
        use_u1_eq = bool(std_fastest["used_u1_symmetry"])
        chi0 = int(std_fastest["chi_max"])
        # When U(1)-block symmetry is available against a U(1)-breaking gauge (e.g. ancilla_clifford),
        # U(1) block sparsity deterministically gives >= 4x lower flop count at equal chi, so start the
        # equal-budget sweep at 2.0 * chi0.
        mult_schedule = (2.0, 2.5) if (use_u1_eq and has_dense_nonstd) else (1.5, 2.0, 2.5)
        eq_rec: Dict[str, Any] | None = None
        for mult in mult_schedule:
            chi_try = min(int(reference_chi_max), max(chi0 + 4, int(round(mult * chi0))))
            if chi_try <= chi0:
                continue
            started = time.process_time()
            res_eq = run_purification_thermodynamics(
                sp,
                temps,
                chi_max=chi_try,
                ancilla_gauge="none",
                use_u1_symmetry=use_u1_eq,
                evolver=evolver,
                dbeta_max=dbeta_max,
                compute_susceptibility=compute_susceptibility,
                verify_kubo_linearity=False,
            )
            cpu_time = time.process_time() - started
            eq_rec = {
                "name": f"standard_{'u1' if use_u1_eq else 'dense'}_eqtime_chi{chi_try}",
                "ancilla_gauge": "none",
                "physical_frame": res_eq.physical_frame_name,
                "used_u1_symmetry": res_eq.used_u1_symmetry,
                "chi_max": chi_try,
                "wall_time_s": float(res_eq.wall_time_s),
                "cpu_time_s": cpu_time,
                "peak_half_cut_entropy": float(np.max(res_eq.half_cut_entropies)),
                "low_T_half_cut_entropy": float(res_eq.half_cut_entropies[int(np.argmin(temps))]),
                "disentangle_moves": 0,
                "max_abs_energy_err_meV": float(
                    np.max(np.abs(res_eq.internal_energy_per_site_meV - ref_info["u_site"]))
                ),
                "max_abs_entropy_err_J_mol_K": float(
                    np.max(np.abs(res_eq.entropy_J_per_mol_K - ref_info["s_mol"]))
                ),
                "max_abs_specific_heat_err_J_mol_K": float(
                    np.max(np.abs(res_eq.specific_heat_J_per_mol_K - ref_info["c_mol"]))
                ),
                "max_abs_chi_zz_err_emu_mol": (
                    float(np.max(np.abs(res_eq.chi_kubo_tensor_emu_per_mol[:, 2, 2] - ref_info["chi_zz"])))
                    if compute_susceptibility
                    else None
                ),
                "result": res_eq,
            }
            if cpu_time >= 0.85 * target_time or chi_try >= int(reference_chi_max):
                break
        if eq_rec is not None:
            records.append(eq_rec)

    by_gauge = {r["name"]: r for r in records}
    cl_rec = next((r for r in records if r["ancilla_gauge"] in ("ancilla_clifford", "ancilla_u1_clifford")), None)
    std_best = min(
        [r for r in records if r["ancilla_gauge"] == "none"],
        key=lambda r: (r["max_abs_energy_err_meV"], r["cpu_time_s"]),
        default=None,
    )
    haus_best = min(
        [r for r in records if r["ancilla_gauge"].startswith("hauschild")],
        key=lambda r: (r["max_abs_energy_err_meV"], r["cpu_time_s"]),
        default=None,
    )

    if cl_rec is None:
        gate_verdict = "not_tested"
        gate_reason = "No discrete ancilla-Clifford candidate included."
    else:
        beats_std = std_best is not None and (
            cl_rec["max_abs_energy_err_meV"] < 0.75 * std_best["max_abs_energy_err_meV"] - 1.0e-6
        )
        beats_haus = haus_best is not None and (
            cl_rec["max_abs_energy_err_meV"] <= 1.05 * haus_best["max_abs_energy_err_meV"] + 1.0e-6
            and cl_rec["cpu_time_s"] <= 1.10 * haus_best["cpu_time_s"]
        )
        if beats_std and (haus_best is None or beats_haus):
            gate_verdict = "retain_ancilla_clifford"
            gate_reason = (
                f"Discrete ancilla Clifford reduced energy error vs standard ({std_best['max_abs_energy_err_meV']:.2e} "
                f"-> {cl_rec['max_abs_energy_err_meV']:.2e} meV) competitively."
            )
        else:
            gate_verdict = "drop_discrete_ancilla_clifford_use_hauschild"
            h_note = (
                f"continuous Hauschild ({haus_best['name']}) reached {haus_best['max_abs_energy_err_meV']:.2e} meV "
                f"(S_EE {haus_best['low_T_half_cut_entropy']:.3f}, {haus_best['cpu_time_s']:.2f}s)"
                if haus_best is not None
                else "standard purification matched or beat it"
            )
            s_note = (
                f"standard ({std_best['name']}) reached {std_best['max_abs_energy_err_meV']:.2e} meV "
                f"(S_EE {std_best['low_T_half_cut_entropy']:.3f}, {std_best['cpu_time_s']:.2f}s)"
                if std_best is not None
                else ""
            )
            gate_reason = (
                f"Discrete ancilla Clifford gave {cl_rec['max_abs_energy_err_meV']:.2e} meV "
                f"(S_EE {cl_rec['low_T_half_cut_entropy']:.3f}, {cl_rec['cpu_time_s']:.2f}s, "
                f"moves={cl_rec['disentangle_moves']}), whereas {h_note}; {s_note}."
            )

    best_overall = min(records, key=lambda r: (r["max_abs_energy_err_meV"], r["cpu_time_s"]))
    _ = by_gauge
    return {
        "family": sp.family,
        "num_sites": sp.resolved_n_sites() if sp.is_spin1 else sp.P,
        "temperatures_K": temps.tolist(),
        "chi_max_equal": int(chi_max),
        "reference_kind": ref_info["kind"],
        "candidates": records,
        "recommended_gauge": best_overall["name"],
        "clifford_gatekeeper_verdict": gate_verdict,
        "clifford_gatekeeper_reason": gate_reason,
    }
