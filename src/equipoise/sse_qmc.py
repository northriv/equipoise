# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Sign-Problem-Free Directed-Loop Stochastic Series Expansion (`SSE`) Quantum Monte Carlo
(`equipoise.sse_qmc`).

Implements the Syljuåsen-Sandvik directed-loop `SSE` Quantum Monte Carlo algorithm
[O. F. Syljuåsen and A. W. Sandvik, *Phys. Rev. E* **66**, 046701 (2002); A. W. Sandvik,
*AIP Conf. Proc.* **1297**, 135 (2010)] for unfrustrated `S = 1/2` quantum spin systems in
1D, 2D, and 3D (`N ~ 10^1 - 2,000+` spins across arbitrary temperatures and longitudinal fields):

1. **Automatic Continuous `U(1)_n` Axis Alignment & Deterministic Sign-Problem Guardrail**:
   - Automatically detects any conserved continuous spin-rotation symmetry axis `\hat{n}` (including
     in-plane magnetic fields `H || a` on isotropic / uniaxial honeycomb magnets such as `YbCl_3`)
     and rotates the spin quantization basis onto `\hat{n}`.
   - Audits `\mathbb{Z}_2` bipartite sublattice gauge consistency across all XY exchange bonds
     (`\tau_u \tau_v = -\mathrm{sgn}(J_{xy}^{(b)})`), rendering every off-diagonal matrix element of
     `(-H)` strictly non-negative, and deterministically raises `SolverRefusalError` with an explicit
     odd-frustrated-cycle witness whenever geometric XY frustration causes a QMC negative-sign problem.

2. **Minimum-Bounce Syljuåsen-Sandvik Directed-Loop Linked-Vertex Updates**:
   - Precomputes exact `6 x 4 x 4` closed-triad directed-loop exit probabilities per bond satisfying
     machine-precision detailed balance `w(s) P(s, e -> s', x) == w(s') P(s', x -> s, e)` with zero
     bounce inside the triangle-inequality regime and analytically minimal bounce outside it.

3. **Exact Thermodynamics, Winding-Number Spin Stiffness `\rho_s(T, H)`, & Matsubara-MaxEnt Bridge**:
   - Evaluates internal energy `u(T)`, specific heat `C_v(T)`, longitudinal magnetization `m(T, H)`,
     exact conserved-axis Kubo susceptibility `\chi_\parallel(T)`, staggered longitudinal correlations,
     and **topological winding-number spin stiffness** `\rho_s(T, H) = \langle \mathbf{J}^2 \rangle / (\beta V_{\mathrm{eff}})`
     (enabling 2D BKT `\rho_s(T_{\mathrm{BKT}}^-) = \frac{2}{\pi} k_B T_{\mathrm{BKT}}` and `YbCl_3` BEC-QCP scaling).
   - Evaluates the exact Dirichlet static `\chi^{zz}(\mathbf{q}, 0)`, continuous-time order-statistic
     Matsubara susceptibility `\chi^{zz}(\mathbf{q}, i\Omega_m)`, and exact `f`-sum rule second spectral
     moment `C_2^{zz}(\mathbf{q})`, feeding directly into `equipoise.analytic_continuation` (`MaxEnt`,
     `Nevanlinna`, `Padé`) for real-frequency `S^{zz}(\mathbf{q}, \omega; T)` and Moriya NMR `1/T_1(T)`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple
import warnings

import numpy as np

from .analytic_continuation import continue_matsubara, continue_maxent
from .jkgamma import JKGammaJ3Honeycomb
from .lab import SolverRefusalError, SpinModelSpec, _spec_active_local_fields
from .lattice_graph import _three_components
from .plateaus import FrustratedSpin2DModel
from .resonance import get_nuclear_isotope, moriya_t1_form_factor_rate
from .stm import (
    scoped_solver_run,
    stm_check_stopped,
)
from .thermo_dynamics import _bonds_to_the_nearest_copies, _periods_in_space
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    MUB_MEV_PER_T,
    R_GAS_J_PER_MOL_K,
    coupling_unit,
    energy_to_mev,
    van_vleck_part,
)

__all__ = [
    "SSESignAudit",
    "SSECompiledLattice",
    "SSEQMCResult",
    "SSEDynamicalContinuationResult",
    "Quasi2DNeelTemperatureResult",
    "SSEThermodynamicCurveResult",
    "SSEThermodynamicMapResult",
    "audit_sse_sign_problem",
    "run_sse_thermodynamics",
    "reconstruct_sse_thermodynamic_curves",
    "scan_sse_thermodynamic_map",
    "continue_sse_dynamical_structure_factor",
    "build_stacked_honeycomb_3d_graph",
    "estimate_3d_sse_winding_crossing",
    "estimate_quasi2d_neel_temperature",
]

# 6-vertex bitmask table: bit l in {0,1,2,3} is 0 for spin -1/2 and 1 for spin +1/2.
# Leg ordering: 0 = bottom-u, 1 = bottom-v, 2 = top-u, 3 = top-v.
# States 0..3 are diagonal (`--,--`, `-+,-+`, `+-,+-`, `++,++`); states 4..5 are off-diagonal (`-+ -> +-`, `+- -> -+`).
_STATE_MASKS: Tuple[int, ...] = (0, 10, 5, 15, 6, 9)
_MASK_TO_STATE: Tuple[int, ...] = (
    0,   # 0:  0000 (-- -> --)
    -1,  # 1
    -1,  # 2
    -1,  # 3
    -1,  # 4
    2,   # 5:  0101 (+- -> +-)
    4,   # 6:  0110 (-+ -> +-)
    -1,  # 7
    -1,  # 8
    5,   # 9:  1001 (+- -> -+)
    1,   # 10: 1010 (-+ -> -+)
    -1,  # 11
    -1,  # 12
    -1,  # 13
    -1,  # 14
    3,   # 15: 1111 (++ -> ++)
)


def _build_next_vstate_table() -> np.ndarray:
    tab = np.full((6, 4, 4), -1, dtype=np.int32)
    for s in range(6):
        m0 = _STATE_MASKS[s]
        for e in range(4):
            for x in range(4):
                m1 = m0 ^ (1 << e) ^ (1 << x)
                tab[s, e, x] = _MASK_TO_STATE[m1]
    return tab


_NEXT_VSTATE_TABLE: np.ndarray = _build_next_vstate_table()


def _try_load_sse_cpp() -> Any:
    try:
        import equipoise_cpp as _cpp  # type: ignore[import-not-found]

        if hasattr(_cpp, "run_sse_qmc_cpp"):
            return _cpp
    except Exception:
        pass
    return None


def _expm1c_neg_pos_arg(x: float) -> float:
    """Overflow- and cancellation-free `(1 - exp(-x)) / x` for `x >= 0`."""
    if x <= 1.0e-6:
        return 1.0 - 0.5 * x + (x * x) / 6.0
    if x >= 700.0:
        return 1.0 / x
    return -math.expm1(-x) / x
def _dm_antisymmetric_matrix(dm_vec: Sequence[float]) -> np.ndarray:
    dx, dy, dz = float(dm_vec[0]), float(dm_vec[1]), float(dm_vec[2])
    return np.array(
        [
            [0.0, +dz, -dy],
            [-dz, 0.0, +dx],
            [+dy, -dx, 0.0],
        ],
        dtype=np.float64,
    )


def _orthonormal_frame_from_axis(n_hat: np.ndarray) -> np.ndarray:
    """Returns `R in SO(3)` whose 3rd row is `n_hat` (`S_rot = R @ S_lab`)."""
    n = np.asarray(n_hat, dtype=np.float64).reshape(3)
    n = n / float(np.linalg.norm(n))
    if abs(n[0]) <= 0.6 and abs(n[1]) <= 0.6:
        # Close to +z or -z
        if abs(n[2] - 1.0) <= 1.0e-14:
            return np.eye(3, dtype=np.float64)
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e1 = ref - float(np.dot(ref, n)) * n
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(n, e1)
    return np.vstack([e1, e2, n])


def _bonds_of_the_pairs(
    bonds: Sequence[Tuple[int, int, np.ndarray, np.ndarray]],
) -> Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray]]]:
    """
    The exchange matrices and steps of the bonds that join each pair of sites `(u, v)`, written from u to v. In a small cluster several bonds
    lead from a site to the same other one, in different ways around the cluster.
    """
    pairs: Dict[Tuple[int, int], Dict[Tuple[float, ...], Tuple[np.ndarray, np.ndarray]]] = {}
    longest = float(np.max([np.max(np.abs(step)) for *_, step in bonds], initial=0.0)) or 1.0
    for u, v, jm, step in bonds:
        if (v, u) in pairs:
            u, v, jm, step = v, u, jm.T, -step
        ways = pairs.setdefault((u, v), {})
        way = tuple((np.round(step / longest, 6) + 0.0).tolist())
        ways[way] = (ways[way][0] + jm if way in ways else jm, step)
    return {pair: list(ways.values()) for pair, ways in pairs.items()}


def _operators_of_the_pairs(
    bonds: Sequence[Tuple[int, int, np.ndarray, np.ndarray]], rot: np.ndarray
) -> Tuple[List[Tuple[int, int, float, float, np.ndarray]], bool]:
    """
    The operators `(u, v, |J_xy|, J_z, step)` of the bonds in the frame `rot`, and whether their steps give the current of the spins. Every
    bond is an operator of its own, except where the bonds of a pair move the spins with different signs (or phases: DM exchange): then only
    their sum has positive weights, and it has no step.
    """
    operators: List[Tuple[int, int, float, float, np.ndarray]] = []
    steps_known = True
    for (u, v), members in _bonds_of_the_pairs(bonds).items():
        turned = [(rot @ jm @ rot.T, step) for jm, step in members]
        total = sum(jr for jr, _ in turned)
        hops = np.array([0.5 * (jr[0, 0] + jr[1, 1]) for jr, _ in turned])
        others = [jr - np.diag([hop, hop, jr[2, 2]]) for hop, (jr, _) in zip(hops, turned)]
        small = 1.0e-10 * max(1.0, float(np.max(np.abs([jr for jr, _ in turned]))))
        if len(turned) > 1 and (float(np.min(hops)) < -small < small < float(np.max(hops)) or float(np.max(np.abs(others))) > small):
            turned, steps_known = [(total, np.zeros(3, dtype=np.float64))], False
        operators += [(int(u), int(v), abs(0.5 * float(jr[0, 0] + jr[1, 1])), float(jr[2, 2]), step.copy()) for jr, step in turned]
    return operators, steps_known


def _detect_u1_quantization_axis(
    bonds_j: Sequence[Tuple[int, int, np.ndarray, np.ndarray]],
    site_fields: np.ndarray,
    tol: float = 1.0e-10,
    preferred_axis: np.ndarray | None = None,
) -> Tuple[bool, np.ndarray, bool, str]:
    """
    Determines whether all `3 x 3` bond matrices `{J_{uv}}` and site Zeeman fields `{h_i}` share a
    continuous `U(1)_n` symmetry axis `n_hat` such that in `R = [e1; e2; n_hat]`:
      `R J_{uv} R^T == diag(J_xy, J_xy, J_z)` and `h_i || n_hat`.
    Returns `(ok, n_hat, is_su2_isotropic, failure_reason)`.
    """
    max_j = max((float(np.max(np.abs(jm))) for _, _, jm, _ in bonds_j), default=0.0)
    max_h = float(np.max(np.abs(site_fields))) if site_fields.size > 0 else 0.0
    scale = max(1.0, max_j, max_h)
    eps = tol * scale

    # Check antisymmetric DM part first: even longitudinal DM introduces complex bond hopping phases
    for u, v, jm, _ in bonds_j:
        asym = 0.5 * (jm - jm.T)
        if float(np.max(np.abs(asym))) > eps:
            return (
                False,
                np.array([0.0, 0.0, 1.0]),
                False,
                f"Bond ({u}, {v}) has non-zero antisymmetric Dzyaloshinskii-Moriya exchange (max |A| = {float(np.max(np.abs(asym))):.3e} meV), which introduces complex hopping phases in the S^z worldline basis.",
            )

    candidates: List[np.ndarray] = []
    f_norms = np.linalg.norm(site_fields, axis=1) if site_fields.size > 0 else np.zeros(0)
    if f_norms.size > 0 and float(np.max(f_norms)) > eps:
        i_max = int(np.argmax(f_norms))
        n_f = site_fields[i_max] / float(f_norms[i_max])
        # Verify all site fields are collinear with `n_f`
        cross_norms = np.linalg.norm(np.cross(site_fields, n_f[None, :]), axis=1)
        if float(np.max(cross_norms)) > eps:
            return (
                False,
                np.array([0.0, 0.0, 1.0]),
                False,
                "Non-collinear site magnetic fields break continuous U(1) spin conservation required by worldline SSE.",
            )
        candidates.append(n_f)
    else:
        if preferred_axis is not None:
            p_nrm = float(np.linalg.norm(preferred_axis))
            if p_nrm > 1.0e-14:
                candidates.append(np.asarray(preferred_axis, dtype=np.float64).reshape(3) / p_nrm)
        candidates.append(np.array([0.0, 0.0, 1.0], dtype=np.float64))
        candidates.append(np.array([1.0, 0.0, 0.0], dtype=np.float64))
        candidates.append(np.array([0.0, 1.0, 0.0], dtype=np.float64))
        # Also include eigenvectors of the first anisotropic bond matrix so tilted-axis XXZ is auto-detected!
        for _, _, jm, _ in bonds_j:
            sym = 0.5 * (jm + jm.T)
            ev, evec = np.linalg.eigh(sym)
            if abs(float(ev[2] - ev[0])) > eps:
                for col in range(3):
                    candidates.append(evec[:, col].copy())
                break

    for cand in candidates:
        rot = _orthonormal_frame_from_axis(cand)
        ok_axis = True
        is_iso = bool(max_h <= eps)
        for _, _, jm, _ in bonds_j:
            jr = rot @ jm @ rot.T
            off = max(
                abs(float(jr[0, 1])),
                abs(float(jr[0, 2])),
                abs(float(jr[1, 0])),
                abs(float(jr[1, 2])),
                abs(float(jr[2, 0])),
                abs(float(jr[2, 1])),
            )
            aniso_xy = abs(float(jr[0, 0] - jr[1, 1]))
            if off > eps or aniso_xy > eps:
                ok_axis = False
                break
            if abs(float(jr[0, 0] - jr[2, 2])) > eps:
                is_iso = False
        if ok_axis:
            return True, rot[2].copy(), is_iso, ""

    return (
        False,
        np.array([0.0, 0.0, 1.0]),
        False,
        "Hamiltonian lacks a conserved U(1) spin axis (anisotropic XYZ / Kitaev / Gamma or transverse magnetic field present).",
    )


def _solve_syljuasen_sandvik_triad(w0: float, w1: float, w2: float) -> np.ndarray:
    """
    Exact minimum-bounce symmetric 3x3 transition weight matrix `A` (`A_ij == A_ji >= 0`, `sum_j A_ij == w_i`)
    of Syljuåsen & Sandvik, Phys. Rev. E 66, 046701 (2002).
    """
    w = np.array([max(0.0, float(w0)), max(0.0, float(w1)), max(0.0, float(w2))], dtype=np.float64)
    a = np.zeros((3, 3), dtype=np.float64)
    s_tot = float(w[0] + w[1] + w[2])
    if s_tot <= 0.0:
        return a
    i_max = int(np.argmax(w))
    w_max = float(w[i_max])
    w_rest = s_tot - w_max
    if w_max <= w_rest + 1.0e-15 * s_tot:
        # Zero-bounce triangle-inequality regime!
        a[0, 1] = a[1, 0] = max(0.0, 0.5 * (w[0] + w[1] - w[2]))
        a[0, 2] = a[2, 0] = max(0.0, 0.5 * (w[0] + w[2] - w[1]))
        a[1, 2] = a[2, 1] = max(0.0, 0.5 * (w[1] + w[2] - w[0]))
    else:
        # Minimal-bounce regime (`a[i_max, i_max] = w_max - w_rest > 0`, zero bounce on the other two states!)
        a[i_max, i_max] = w_max - w_rest
        for j in range(3):
            if j != i_max:
                a[i_max, j] = w[j]
                a[j, i_max] = w[j]
    return a


def _build_bond_directed_loop_table(
    j_xy_abs: float,
    j_z: float,
    h_b_u: float,
    h_b_v: float,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """
    Builds `(c_b, weights_6, p_exit_6_4_4, bounce_diag_max)` for one bond `b = (u, v)`.
    Asserts machine-precision detailed balance across all 24 directed vertex legs.
    """
    # Diagonal energies `E(sigma_u, sigma_v)` for `(--), (-+), (+-), (++)`
    e_mm = +0.25 * j_z + 0.5 * (h_b_u + h_b_v)
    e_mp = -0.25 * j_z + 0.5 * (h_b_u - h_b_v)
    e_pm = -0.25 * j_z - 0.5 * (h_b_u - h_b_v)
    e_pp = +0.25 * j_z - 0.5 * (h_b_u + h_b_v)
    e_max = max(e_mm, e_mp, e_pm, e_pp)
    eps_b = max(0.25 * abs(j_xy_abs), 0.10 * max(abs(j_z), abs(h_b_u) + abs(h_b_v)))
    if eps_b <= 0.0:
        eps_b = 1.0e-12
    c_b = e_max + eps_b

    w6 = np.array(
        [
            c_b - e_mm,           # 0: -- -> --
            c_b - e_mp,           # 1: -+ -> -+
            c_b - e_pm,           # 2: +- -> +-
            c_b - e_pp,           # 3: ++ -> ++
            0.5 * abs(j_xy_abs),  # 4: -+ -> +-
            0.5 * abs(j_xy_abs),  # 5: +- -> -+
        ],
        dtype=np.float64,
    )

    p_exit = np.zeros((6, 4, 4), dtype=np.float64)
    visited = np.zeros((6, 4), dtype=bool)
    max_bounce = 0.0
    w_scale = max(1.0e-300, float(np.max(w6)))
    w_zero_tol = 1.0e-14 * w_scale

    for s in range(6):
        for e in range(4):
            if visited[s, e]:
                continue
            defect = _STATE_MASKS[s] ^ (1 << e)
            triad: List[Tuple[int, int]] = []
            for leg in range(4):
                st_k = _MASK_TO_STATE[defect ^ (1 << leg)]
                if st_k >= 0:
                    triad.append((st_k, leg))
            assert len(triad) == 3
            for st_k, leg_k in triad:
                visited[st_k, leg_k] = True
            a_mat = _solve_syljuasen_sandvik_triad(w6[triad[0][0]], w6[triad[1][0]], w6[triad[2][0]])
            for idx_i, (st_i, leg_i) in enumerate(triad):
                wi = float(w6[st_i])
                if wi > w_zero_tol:
                    row_sum = 0.0
                    for idx_j, (_st_j, leg_j) in enumerate(triad):
                        p_ij = max(0.0, float(a_mat[idx_i, idx_j]) / wi)
                        p_exit[st_i, leg_i, leg_j] = p_ij
                        row_sum += p_ij
                    if row_sum > 0.0:
                        for _idx_j, (_st_j, leg_j) in enumerate(triad):
                            p_exit[st_i, leg_i, leg_j] /= row_sum
                    else:
                        p_exit[st_i, leg_i, leg_i] = 1.0
                    p_diag = float(p_exit[st_i, leg_i, leg_i])
                    if p_diag > max_bounce:
                        max_bounce = p_diag
                else:
                    p_exit[st_i, leg_i, leg_i] = 1.0

    # Machine-precision detailed-balance assertion on positive-weight states
    for s in range(6):
        if w6[s] <= w_zero_tol:
            continue
        for e in range(4):
            if abs(float(np.sum(p_exit[s, e])) - 1.0) > 1.0e-12:
                raise RuntimeError("Directed-loop probability row sum violated.")
            for x in range(4):
                sp_nxt = int(_NEXT_VSTATE_TABLE[s, e, x])
                if sp_nxt < 0:
                    if p_exit[s, e, x] > 1.0e-15:
                        raise RuntimeError("Directed-loop assigned weight to invalid 6-vertex exit.")
                    continue
                lhs = float(w6[s] * p_exit[s, e, x])
                rhs = float(w6[sp_nxt] * p_exit[sp_nxt, x, e])
                if abs(lhs - rhs) > 1.0e-11 * w_scale:
                    raise RuntimeError("Directed-loop detailed balance violated.")

    return c_b, w6, p_exit, max_bounce


@dataclass
class SSESignAudit:
    """Pre-flight sign-problem and `U(1)` symmetry eligibility audit for Directed-Loop SSE QMC."""

    eligible: bool
    family: str
    num_sites: int
    num_bonds: int
    quantization_axis: np.ndarray
    is_su2_isotropic: bool
    sublattice_signs: np.ndarray  # (+1, -1) per site for unitary gauge `U_sub = prod_{tau=-1} (2 S^z)`
    frustrated_cycle_witness: List[int] | None
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "eligible": self.eligible,
            "family": self.family,
            "num_sites": self.num_sites,
            "num_bonds": self.num_bonds,
            "quantization_axis": self.quantization_axis.tolist(),
            "is_su2_isotropic": self.is_su2_isotropic,
            "sublattice_signs": self.sublattice_signs.tolist(),
            "frustrated_cycle_witness": self.frustrated_cycle_witness,
            "reason": self.reason,
        }


def _orthonormal_periodic_basis(
    periodic_vecs: Sequence[np.ndarray],
) -> Tuple[np.ndarray, int]:
    """Builds a 3x3 orthogonal matrix whose first `k_per` rows span `periodic_vecs`."""
    basis: List[np.ndarray] = []
    for v_raw in periodic_vecs:
        v = np.asarray(v_raw, dtype=np.float64).reshape(3).copy()
        for b in basis:
            v = v - float(np.dot(v, b)) * b
        nrm = float(np.linalg.norm(v))
        if nrm > 1.0e-12:
            basis.append(v / nrm)
            if len(basis) == 3:
                break
    k_per = len(basis)
    for e_cand in (
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ):
        if len(basis) == 3:
            break
        v = e_cand.copy()
        for b in basis:
            v = v - float(np.dot(v, b)) * b
        nrm = float(np.linalg.norm(v))
        if nrm > 1.0e-12:
            basis.append(v / nrm)
    return np.vstack(basis), k_per


def _extract_raw_spin_half_bonds_and_geometry(
    sp: SpinModelSpec,
    *,
    energy_unit: str | None = None,
    field_tesla: Sequence[float] | None = None,
    field_direction: Sequence[float] | None = None,
    g_tensor_override: np.ndarray | None = None,
) -> Tuple[
    int,
    List[Tuple[int, int, np.ndarray, np.ndarray]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    Tuple[bool, bool, bool],
    str,
    np.ndarray,
    int,
    np.ndarray | None,
    str,
]:
    """
    Like `_extract_raw_uniform_field_bonds_and_geometry`, plus the per-site fields of `metadata["local_fields"]`
    (`-sum_i h_i . S_i`, in the energy unit of the spec, indexed by original sites).
    """
    out = _extract_raw_uniform_field_bonds_and_geometry(
        sp,
        energy_unit=energy_unit,
        field_tesla=field_tesla,
        field_direction=field_direction,
        g_tensor_override=g_tensor_override,
    )
    lf = _spec_active_local_fields(sp)
    if lf is None or sp.family == "custom_spin_lattice":  # the graph of a custom lattice already carries its fields
        return out
    vac = {int(v) for v in (sp.vacancy_sites or ())}
    act = [i for i in range(lf.shape[0]) if i not in vac]
    site_h = np.array(np.broadcast_to(np.asarray(out[2], dtype=np.float64), (out[0], 3)))
    if len(act) != out[0]:
        raise SolverRefusalError(
            f"metadata['local_fields'] has {len(act)} active sites, the lattice has {out[0]}.",
            {"solver": "sse_qmc", "eligible": False, "family": sp.family, "reason": "local_fields shape"},
        )
    site_h += float(energy_to_mev(1.0, str(out[7]))) * lf[act]
    return out[:2] + (site_h,) + out[3:]


def _ways_around(bonds: Sequence[Tuple[int, int, np.ndarray, np.ndarray]], positions: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """
    Independent closed ways along the bonds `(u, v, J, step)` that end at another copy of their first site, each as its numbers of periods (one in each
    row). A single bond to another copy does not tell: a site can be written in any of its copies.
    """
    inverse, ways = np.linalg.pinv(periods) if len(periods) else np.zeros((3, 0)), np.zeros((0, len(periods)), dtype=np.int64)
    neighbours: List[List[Tuple[int, np.ndarray]]] = [[] for _ in positions]
    for u, v, jm, step in bonds:
        if float(np.max(np.abs(jm))) > 1.0e-15:
            turns = np.rint((step - (positions[v] - positions[u])) @ inverse).astype(np.int64)
            neighbours[u].append((v, turns))
            neighbours[v].append((u, -turns))
    at: Dict[int, np.ndarray] = {}
    for first in range(len(positions)):
        if first in at:
            continue
        at[first], open_ends = np.zeros(len(periods), dtype=np.int64), [first]
        while open_ends and len(ways) < len(periods):
            u = open_ends.pop()
            for v, turns in neighbours[u]:
                there = at[u] + turns
                if v not in at:
                    at[v] = there
                    open_ends.append(v)
                elif np.any(there != at[v]) and np.linalg.matrix_rank(np.vstack([ways, there - at[v]])) > len(ways):
                    ways = np.vstack([ways, there - at[v]])
    return ways


def _directions_of_the_windings(ways: np.ndarray, periods: np.ndarray) -> Tuple[np.ndarray, int]:
    """Three orthonormal axes, of which the first ones span the ways around the lattice: along the given periods, as far as these are such ways."""
    chosen = np.zeros((0, len(periods)), dtype=np.int64)
    for row in (*np.eye(len(periods), dtype=np.int64), *ways):
        if np.linalg.matrix_rank(np.vstack([ways, row])) == len(ways) and np.linalg.matrix_rank(np.vstack([chosen, row])) > len(chosen):
            chosen = np.vstack([chosen, row])
    return _orthonormal_periodic_basis(list(chosen @ periods))


def _area_of_a_layer(ways: np.ndarray, periods: np.ndarray) -> float:
    """Of a crystal whose bonds lead around it in two directions: the area between the shortest copies in their plane. In one direction: this length."""
    if len(ways) == 1:
        return float(np.linalg.norm(ways[0] // np.gcd.reduce(ways[0]) @ periods))
    if len(periods) == 2:
        return float(np.linalg.norm(np.cross(*periods)))
    plane = np.cross(*ways)
    return abs(float(np.linalg.det(periods))) * float(np.linalg.norm(np.linalg.inv(periods) @ (plane // np.gcd.reduce(plane))))


def _extract_raw_uniform_field_bonds_and_geometry(
    sp: SpinModelSpec,
    *,
    energy_unit: str | None = None,
    field_tesla: Sequence[float] | None = None,
    field_direction: Sequence[float] | None = None,
    g_tensor_override: np.ndarray | None = None,
) -> Tuple[
    int,
    List[Tuple[int, int, np.ndarray, np.ndarray]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    Tuple[bool, bool, bool],
    str,
    np.ndarray,
    int,
    np.ndarray | None,
    str,
]:
    """
    Extracts `(num_sites, bonds[(u, v, J_3x3_meV, dr_3d)], site_fields_meV[(N, 3)], site_pos_3d[(N, 3)],
    g_phys_3x3, area_or_volume_2d, periodic_axes_3, u_str)` without merging opposite-wrap multi-edges!
    """
    if (
        sp.is_fermionic
        or sp.is_multilayer_hubbard
        or sp.is_impurity
        or sp.is_kondo_lattice
        or sp.is_periodic_anderson
        or sp.is_bosonic
        or sp.is_spin1
        or sp.family == "toric_code_2d"
    ):
        msg = (
            f"Directed-Loop SSE QMC currently targets S = 1/2 bilinear lattice spin Hamiltonians "
            f"(got family={sp.family!r})."
        )
        raise SolverRefusalError(
            msg,
            {
                "solver": "sse_qmc",
                "eligible": False,
                "family": sp.family,
                "reason": msg,
                "recommended_alternatives": ["ed", "mps", "camps", "purification", "tpq"],
            },
        )
    if sp.family == "kitaev_honeycomb" and abs(float(sp.kappa or 0.0)) > 1.0e-15:
        msg = f"Refusing SSE QMC on 3-spin chiral kitaev_honeycomb (kappa={sp.kappa})."
        raise SolverRefusalError(
            msg,
            {"solver": "sse_qmc", "eligible": False, "family": sp.family, "reason": msg},
        )

    u_str = coupling_unit(sp, energy_unit)
    e_scale = float(energy_to_mev(1.0, u_str))

    if g_tensor_override is not None:
        g_phys = np.asarray(g_tensor_override, dtype=np.float64).reshape(3, 3)
    else:
        g_phys = sp.moment_g_tensor()

    b_hat: np.ndarray | None = None
    if field_tesla is not None:
        b_t = np.asarray(field_tesla, dtype=np.float64).reshape(3)
        bn = float(np.linalg.norm(b_t))
        if bn > 1.0e-15:
            b_hat = b_t / bn
        elif field_direction is not None:
            fd = np.asarray(field_direction, dtype=np.float64).reshape(3)
            fn = float(np.linalg.norm(fd))
            if fn > 1.0e-15:
                b_hat = fd / fn
        h_base = MUB_MEV_PER_T * (b_t @ g_phys)
    else:
        b_cub = np.asarray(sp.resolved_b_cubic(), dtype=np.float64)
        bn = float(np.linalg.norm(b_cub))
        if bn > 1.0e-15:
            b_hat = b_cub / bn
        elif field_direction is not None:
            fd = np.asarray(field_direction, dtype=np.float64).reshape(3)
            fn = float(np.linalg.norm(fd))
            if fn > 1.0e-15:
                b_hat = fd / fn
        h_base = e_scale * float(sp.mu_b) * (b_cub @ sp.resolved_g_tensor())

    bonds_out: List[Tuple[int, int, np.ndarray, np.ndarray]] = []

    if sp.family == "custom_spin_lattice":
        g_sp = sp.to_spin_graph()
        vac_set = set(g_sp.vacancy_sites)
        act = [i for i in range(g_sp.num_sites) if i not in vac_set]
        s_map = {orig: idx for idx, orig in enumerate(act)}
        n_sites = len(act)
        pos_all = _three_components(g_sp.site_positions)
        pos3 = pos_all[act]

        if field_tesla is not None:
            h_u = MUB_MEV_PER_T * (np.asarray(field_tesla, dtype=np.float64).reshape(3) @ g_phys)
        else:
            h_u = e_scale * g_sp.eff_field_uniform
        site_h = np.broadcast_to(h_u[None, :], (n_sites, 3)).copy()
        for idx_a, orig_i in enumerate(act):
            site_h[idx_a] += e_scale * g_sp.local_fields[orig_i]
            if abs(g_sp.pinning_field) > 1.0e-15 and int(g_sp.three_color_labels[orig_i]) == g_sp.pinning_sublattice:
                site_h[idx_a, 2] += e_scale * g_sp.pinning_field

        unit_cell, unknown, question = g_sp.unit_cell_info, False, ""
        if unit_cell is None:
            periods, unknown, question = _periods_in_space(sp)
            sides = periods
        else:
            sides = np.asarray(unit_cell["shape"], dtype=np.float64)[:, None] * _three_components(unit_cell["bravais_vectors"])
            periods = sides[[b == "periodic" for b in unit_cell["bc"]]]
        single = g_sp.single_bonds
        if single is None:
            single = _bonds_to_the_nearest_copies(g_sp.bonds, pos_all, periods)
        single = [(s_map[u], s_map[v], e_scale * jm, step) for u, v, jm, step in single if u != v and u in s_map and v in s_map]
        bonds_out.extend(single)
        # A direction in which no bonds lead around the lattice carries no winding (layers or chains that are not coupled along it).
        ways = _ways_around(single, pos3, periods)
        stiff_basis, k_per = _directions_of_the_windings(ways, periods)
        p_axes = (k_per > 0, k_per > 1, k_per > 2)
        if unknown or k_per == 3:
            area_2d = float("nan")  # the periods are not known, or a stiffness per layer does not exist: a crystal periodic in three directions
        elif len(sides) == 2:
            area_2d = float(np.linalg.norm(np.cross(*sides)))  # as for the families, also for a strip and for rows that are not coupled
        elif k_per:
            area_2d = _area_of_a_layer(ways, periods)
        else:
            area_2d = float(np.linalg.norm(sides[0])) if len(sides) == 1 else float(n_sites)

        return n_sites, bonds_out, site_h, pos3, g_phys, area_2d, p_axes, u_str, stiff_basis, k_per, b_hat, question

    if sp.is_frustrated_2d_spin:
        fm2: FrustratedSpin2DModel = sp.to_frustrated_2d_model()
        vac_set = set(fm2.vacancy_sites)
        act = [i for i in range(fm2.n_sites) if i not in vac_set]
        s_map = {orig: idx for idx, orig in enumerate(act)}
        n_sites = len(act)
        pos3 = np.zeros((n_sites, 3), dtype=np.float64)
        pos3[:, :2] = fm2.site_positions[act]
        site_h = np.broadcast_to(h_base[None, :], (n_sites, 3)).copy()
        if abs(fm2.pinning_field) > 1.0e-15:
            for idx_a, s_orig in enumerate(act):
                if int(fm2.three_color_labels[s_orig]) == int(fm2.pinning_sublattice):
                    site_h[idx_a, 2] += e_scale * fm2.pinning_field
        if fm2.family in ("triangular_2d", "kagome_2d"):
            a1_f = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            a2_f = np.array([0.5, 0.5 * math.sqrt(3.0), 0.0], dtype=np.float64)
        else:
            a1_f = np.array([2.0, 0.0, 0.0], dtype=np.float64)
            a2_f = np.array([0.0, 2.0, 0.0], dtype=np.float64)
        cp_f = fm2.cluster_preset
        if cp_f in ("bernu_12", "tilted_12", "kagome_36", "tilted_36", "leung_36", "pw_36"):
            l1_vec_f = 2.0 * a1_f + 2.0 * a2_f
            l2_vec_f = -2.0 * a1_f + 4.0 * a2_f
            p_x_f, p_y_f = True, True
        elif cp_f in ("bernu_21", "tilted_21"):
            l1_vec_f = 4.0 * a1_f + 1.0 * a2_f
            l2_vec_f = -1.0 * a1_f + 5.0 * a2_f
            p_x_f, p_y_f = True, True
        else:
            l1_vec_f = float(fm2.l1) * a1_f
            l2_vec_f = float(fm2.l2) * a2_f
            p_x_f = fm2.bc_x == "periodic"
            p_y_f = fm2.bc_y == "periodic"
        b_box_f = np.vstack([l1_vec_f[:2], l2_vec_f[:2]])
        b_inv_f = np.linalg.inv(b_box_f)
        area_2d_f = abs(float(np.linalg.det(b_box_f)))
        p_vecs_f = [v for v, flag in ((l1_vec_f, p_x_f), (l2_vec_f, p_y_f)) if flag]
        stiff_basis_f, k_per_f = _orthonormal_periodic_basis(p_vecs_f)
        for b, step in sorted(fm2.single_bonds, key=lambda bond: (bond[0].u, bond[0].v)):
            if b.u in s_map and b.v in s_map:
                j_mat = e_scale * (np.diag([b.j_xy, b.j_xy, b.j_z]) + _dm_antisymmetric_matrix(b.dm_vec))
                bonds_out.append((s_map[b.u], s_map[b.v], j_mat, np.append(step, 0.0)))
        return n_sites, bonds_out, site_h, pos3, g_phys, max(1.0e-12, area_2d_f), (p_x_f, p_y_f, False), u_str, stiff_basis_f, k_per_f, b_hat, ""

    if sp.family in ("jkgamma_j3", "kitaev_heisenberg", "kitaev_honeycomb"):
        kx, ky, kz = sp.resolved_kitaev_couplings()
        j_iso = 0.0 if sp.family == "kitaev_honeycomb" else float(sp.J)
        gam = float(sp.Gamma) if sp.family == "jkgamma_j3" else 0.0
        j3 = float(sp.J3) if sp.family == "jkgamma_j3" else 0.0
        hc = JKGammaJ3Honeycomb(
            sp.l1, sp.l2, J=j_iso, K=kx, Gamma=gam, J3=j3, bc_x=sp.bc_x, bc_y=sp.bc_y
        )
        vac_set = set(int(v) for v in (sp.vacancy_sites or ()))
        for v in vac_set:
            if not (0 <= v < hc.P):
                raise ValueError(f"vacancy site {v} out of range [0, {hc.P})")
        act = [i for i in range(hc.P) if i not in vac_set]
        s_map = {orig: idx for idx, orig in enumerate(act)}
        n_sites = len(act)
        # The positions of `JKGammaJ3Honeycomb`, as in all other solvers: neighbours at distance 1, x=(r1+1,r2), y=(r1,r2+1), z=(r1,r2)
        a1, a2, tau = (np.append(vec, 0.0) for vec in (hc.A1_VEC, hc.A2_VEC, hc.DELTA_Z_VEC))
        delta_map = {
            "z": tau,
            "x": a1 + tau,
            "y": a2 + tau,
        }
        pos3_full = np.zeros((hc.P, 3), dtype=np.float64)
        for r1 in range(sp.l1):
            for r2 in range(sp.l2):
                i0 = hc.site_index(r1, r2, 0)
                i1 = hc.site_index(r1, r2, 1)
                pos3_full[i0] = r1 * a1 + r2 * a2
                pos3_full[i1] = r1 * a1 + r2 * a2 + tau
        pos3 = pos3_full[act].copy()
        k_map = {"x": kx, "y": ky, "z": kz}
        off_map = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}
        ax_idx = {"x": 0, "y": 1, "z": 2}
        for u, v, ch in hc.nn_bonds:
            u_i, v_i = int(u), int(v)
            if u_i not in s_map or v_i not in s_map:
                continue
            jm = j_iso * np.eye(3, dtype=np.float64)
            jm[ax_idx[ch], ax_idx[ch]] += k_map[ch]
            ai, bi = off_map[ch]
            jm[ai, bi] += gam
            jm[bi, ai] += gam
            # `hc.nn_bonds` always orders `u` on sublattice A (`u % 2 == 0`) -> `v` on sublattice B
            dr_3 = delta_map[ch] if (u_i % 2 == 0) else -delta_map[ch]
            bonds_out.append((s_map[u_i], s_map[v_i], e_scale * jm, dr_3.copy()))
        if abs(j3) > 1.0e-15:
            p_vecs_j3 = [v for v, flag in ((sp.l1 * a1, sp.bc_x == "periodic"), (sp.l2 * a2, sp.bc_y == "periodic")) if flag]
            for u, v in hc.j3_bonds:
                u_i, v_i = int(u), int(v)
                if u_i not in s_map or v_i not in s_map:
                    continue
                dr_raw = pos3_full[v_i] - pos3_full[u_i]
                imgs_j3: List[np.ndarray] = []
                if p_vecs_j3:
                    v_mat_j3 = np.stack(p_vecs_j3, axis=0)
                    c_j3, _, _, _ = np.linalg.lstsq(v_mat_j3.T, dr_raw, rcond=None)
                    n0_j3 = np.rint(c_j3).astype(np.int64)
                    cands_j3: List[np.ndarray] = []
                    n2_j3: List[float] = []
                    if len(p_vecs_j3) == 1:
                        for d0 in (-2, -1, 0, 1, 2):
                            cv = dr_raw - float(n0_j3[0] + d0) * v_mat_j3[0]
                            cands_j3.append(cv)
                            n2_j3.append(float(np.dot(cv, cv)))
                    else:
                        for d0 in (-2, -1, 0, 1, 2):
                            for d1 in (-2, -1, 0, 1, 2):
                                cv = dr_raw - float(n0_j3[0] + d0) * v_mat_j3[0] - float(n0_j3[1] + d1) * v_mat_j3[1]
                                cands_j3.append(cv)
                                n2_j3.append(float(np.dot(cv, cv)))
                    min_n2_j3 = min(n2_j3)
                    thr_j3 = min_n2_j3 + 1.0e-9 * max(1.0, min_n2_j3)
                    for cv, nv in zip(cands_j3, n2_j3):
                        if nv <= thr_j3 and not any(float(np.linalg.norm(cv - pr)) <= 1.0e-9 for pr in imgs_j3):
                            imgs_j3.append(cv)
                if not imgs_j3:
                    imgs_j3 = [dr_raw]
                w_sp = 1.0 / float(len(imgs_j3))
                for dr_img in imgs_j3:
                    bonds_out.append((s_map[u_i], s_map[v_i], (w_sp * e_scale * j3) * np.eye(3, dtype=np.float64), dr_img.copy()))
        site_h = np.broadcast_to(h_base[None, :], (n_sites, 3)).copy()
        area_2d = float(sp.l1 * sp.l2) * float(np.linalg.norm(np.cross(a1, a2)))
        p_vecs_hc = [v for v, flag in ((a1, sp.bc_x == "periodic"), (a2, sp.bc_y == "periodic")) if flag]
        stiff_basis_hc, k_per_hc = _orthonormal_periodic_basis(p_vecs_hc)
        return n_sites, bonds_out, site_h, pos3, g_phys, area_2d, (sp.bc_x == "periodic", sp.bc_y == "periodic", False), u_str, stiff_basis_hc, k_per_hc, b_hat, ""

    if sp.family == "heisenberg_xyz_chain":
        vac_set = set(sp.vacancy_sites or ())
        p_full = sp.P
        act = [i for i in range(p_full) if i not in vac_set]
        s_map = {orig: idx for idx, orig in enumerate(act)}
        n_sites = len(act)
        pos3 = np.zeros((n_sites, 3), dtype=np.float64)
        pos3[:, 0] = np.asarray(act, dtype=np.float64)
        jx = float(sp.J if sp.Jx is None else sp.Jx)
        jy = float(sp.J if sp.Jy is None else sp.Jy)
        jz = float(sp.J if sp.Jz is None else sp.Jz)
        j_mat = e_scale * (np.diag([jx, jy, jz]) + _dm_antisymmetric_matrix(sp.Dm))
        is_p = bool(sp.bc_x == "periodic" and p_full > 2)
        n_raw = p_full if is_p else (p_full - 1)
        for i in range(n_raw):
            j = (i + 1) % p_full
            if i in s_map and j in s_map and s_map[i] != s_map[j]:
                bonds_out.append((s_map[i], s_map[j], j_mat.copy(), np.array([1.0, 0.0, 0.0], dtype=np.float64)))
        site_h = np.broadcast_to(h_base[None, :], (n_sites, 3)).copy()
        stiff_basis_ch, k_per_ch = _orthonormal_periodic_basis([np.array([1.0, 0.0, 0.0])] if is_p else [])
        return n_sites, bonds_out, site_h, pos3, g_phys, float(p_full), (is_p, False, False), u_str, stiff_basis_ch, k_per_ch, b_hat, ""

    msg = f"Family {sp.family!r} is not supported by Directed-Loop SSE QMC."
    raise SolverRefusalError(msg, {"solver": "sse_qmc", "eligible": False, "family": sp.family, "reason": msg})


def audit_sse_sign_problem(
    spec: SpinModelSpec | Mapping[str, Any],
    *,
    energy_unit: str | None = None,
    field_tesla: Sequence[float] | None = None,
    field_direction: Sequence[float] | None = None,
    g_tensor_override: np.ndarray | None = None,
) -> SSESignAudit:
    """
    Audits whether `spec` admits a sign-problem-free `U(1)_n` Directed-Loop SSE worldline representation.
    Never raises on sign-problem or symmetry failure; returns `SSESignAudit(eligible=...)` (use
    `SSECompiledLattice.from_spec` or `run_sse_thermodynamics` for deterministic `SolverRefusalError`).
    """
    sp = SpinModelSpec.of(spec)
    try:
        n_sites, bonds_raw, site_h, _pos, g_phys, _area, _p_ax, _u, _sb, _kp, b_hat, _ = _extract_raw_spin_half_bonds_and_geometry(
            sp,
            energy_unit=energy_unit,
            field_tesla=field_tesla,
            field_direction=field_direction,
            g_tensor_override=g_tensor_override,
        )
    except SolverRefusalError as exc:
        return SSESignAudit(
            eligible=False,
            family=sp.family,
            num_sites=0,
            num_bonds=0,
            quantization_axis=np.array([0.0, 0.0, 1.0]),
            is_su2_isotropic=False,
            sublattice_signs=np.zeros(0, dtype=np.int64),
            frustrated_cycle_witness=None,
            reason=str(exc),
        )

    n_pref = (b_hat @ g_phys) if b_hat is not None else None
    sums = [(u, v, sum(jm for jm, _ in members), members[0][1]) for (u, v), members in _bonds_of_the_pairs(bonds_raw).items()]
    ok_u1, n_hat, is_iso, reason_u1 = _detect_u1_quantization_axis(sums, site_h, preferred_axis=n_pref)
    if not ok_u1:
        return SSESignAudit(
            eligible=False,
            family=sp.family,
            num_sites=n_sites,
            num_bonds=len(bonds_raw),
            quantization_axis=n_hat,
            is_su2_isotropic=False,
            sublattice_signs=np.ones(n_sites, dtype=np.int64),
            frustrated_cycle_witness=None,
            reason=reason_u1,
        )

    rot = _orthonormal_frame_from_axis(n_hat)
    # Build signed XY adjacency graph: `J_xy > 0` requires `tau_u * tau_v == -1`, `J_xy < 0` requires `tau_u * tau_v == +1`
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(n_sites)]
    for u, v, jm, _ in sums:
        jr = rot @ jm @ rot.T
        j_xy = 0.5 * float(jr[0, 0] + jr[1, 1])
        if abs(j_xy) > 1.0e-13:
            req_prod = -1 if (j_xy > 0.0) else +1
            adj[u].append((v, req_prod))
            adj[v].append((u, req_prod))

    tau = np.zeros(n_sites, dtype=np.int64)
    parent = np.full(n_sites, -1, dtype=np.int64)
    depth = np.zeros(n_sites, dtype=np.int64)

    for root in range(n_sites):
        if tau[root] != 0:
            continue
        tau[root] = 1
        q: deque[int] = deque([root])
        while q:
            u = q.popleft()
            for v, req_prod in adj[u]:
                want_v = int(tau[u]) * int(req_prod)
                if tau[v] == 0:
                    tau[v] = want_v
                    parent[v] = u
                    depth[v] = depth[u] + 1
                    q.append(v)
                elif tau[v] != want_v:
                    # Reconstruct explicit odd-frustrated XY cycle witness between `u` and `v`!
                    path_u: List[int] = []
                    path_v: List[int] = []
                    cu, cv = u, v
                    while depth[cu] > depth[cv]:
                        path_u.append(int(cu))
                        cu = int(parent[cu])
                    while depth[cv] > depth[cu]:
                        path_v.append(int(cv))
                        cv = int(parent[cv])
                    while cu != cv and cu >= 0 and cv >= 0:
                        path_u.append(int(cu))
                        path_v.append(int(cv))
                        cu = int(parent[cu])
                        cv = int(parent[cv])
                    lca = [int(cu)] if cu >= 0 else []
                    witness = path_u + lca + list(reversed(path_v)) + ([path_u[0]] if path_u else [int(u)])
                    return SSESignAudit(
                        eligible=False,
                        family=sp.family,
                        num_sites=n_sites,
                        num_bonds=len(bonds_raw),
                        quantization_axis=n_hat,
                        is_su2_isotropic=is_iso,
                        sublattice_signs=np.where(tau != 0, tau, 1),
                        frustrated_cycle_witness=witness,
                        reason=(
                            f"Geometric XY frustration causes a QMC negative-sign problem on odd cycle {witness}; "
                            "use 'tpq', 'ftlm', 'purification', 'metts', or 'classical_spin_mc'."
                        ),
                    )

    return SSESignAudit(
        eligible=True,
        family=sp.family,
        num_sites=n_sites,
        num_bonds=len(bonds_raw),
        quantization_axis=n_hat,
        is_su2_isotropic=is_iso,
        sublattice_signs=tau,
        frustrated_cycle_witness=None,
        reason="Sign-problem-free U(1) worldline representation certified.",
    )


@dataclass
class SSECompiledLattice:
    """Compiled sign-problem-free `S = 1/2` bond table and Syljuåsen-Sandvik transition tables."""

    family: str
    energy_unit: str
    num_sites: int
    num_bonds: int
    bond_u: np.ndarray          # (N_b,) int32
    bond_v: np.ndarray          # (N_b,) int32
    bond_jxy_abs: np.ndarray    # (N_b,) float64
    bond_jz: np.ndarray         # (N_b,) float64
    bond_dr: np.ndarray         # (N_b, 3) float64
    bond_c_shift: np.ndarray    # (N_b,) float64
    total_c_shift_meV: float
    weights_6: np.ndarray       # (N_b, 6) float64
    p_exit: np.ndarray          # (N_b, 6, 4, 4) float64
    site_positions: np.ndarray  # (N, 3) float64
    site_fields_z_meV: np.ndarray  # (N,) float64 along `quantization_axis`
    quantization_axis: np.ndarray  # (3,) float64
    g_tensor: np.ndarray        # (3, 3) float64
    g_parallel: float           # signed `(meas_axis @ g) . quantization_axis`
    chi_vv_parallel_emu_per_mol: float
    van_vleck_moment_muB: float  # `meas_axis . chi_VV B` per site in the applied field `B`
    area_2d: float
    periodic_axes: Tuple[bool, bool, bool]
    sign_audit: SSESignAudit
    max_table_bounce_prob: float
    stiff_basis: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    num_periodic_axes: int = 0
    stagger_zz_signs: np.ndarray = field(default_factory=lambda: np.ones(0, dtype=np.int64))
    g_perp: float = 0.0
    steps_known: bool = True    # False: some operators are sums of bonds with different steps, so that the winding is not known
    question: str = ""          # to the user, if the given periods do not seem to fit the site positions

    @classmethod
    def from_spec(
        cls,
        spec: SpinModelSpec | Mapping[str, Any],
        *,
        energy_unit: str | None = None,
        field_tesla: Sequence[float] | None = None,
        field_direction: Sequence[float] | None = None,
        g_tensor_override: np.ndarray | None = None,
    ) -> "SSECompiledLattice":
        sp = SpinModelSpec.of(spec)
        audit = audit_sse_sign_problem(
            sp,
            energy_unit=energy_unit,
            field_tesla=field_tesla,
            field_direction=field_direction,
            g_tensor_override=g_tensor_override,
        )
        if not audit.eligible:
            raise SolverRefusalError(
                audit.reason,
                {
                    "solver": "sse_qmc",
                    "eligible": False,
                    "family": sp.family,
                    "frustrated_cycle_witness": audit.frustrated_cycle_witness,
                    "reason": audit.reason,
                    "recommended_alternatives": ["tpq", "ftlm", "purification", "metts", "classical_spin_mc"],
                },
            )

        n_sites, bonds_raw, site_h, pos3, g_phys, area_2d, p_axes, u_str, stiff_basis, k_per, b_hat, question = _extract_raw_spin_half_bonds_and_geometry(
            sp,
            energy_unit=energy_unit,
            field_tesla=field_tesla,
            field_direction=field_direction,
            g_tensor_override=g_tensor_override,
        )
        n_hat = audit.quantization_axis
        rot = _orthonormal_frame_from_axis(n_hat)
        hz_sites = site_h @ n_hat

        # Ensure every site has degree >= 1 when `n_sites >= 2` by pairing any isolated site with a zero-coupling bond
        bond_list, steps_known = _operators_of_the_pairs(bonds_raw, rot)
        deg = np.zeros(n_sites, dtype=np.int64)
        for u, v, *_ in bond_list:
            deg[u] += 1
            deg[v] += 1

        if n_sites >= 2:
            for i in range(n_sites):
                if deg[i] == 0:
                    j_partner = (i + 1) % n_sites
                    bond_list.append((i, j_partner, 0.0, 0.0, np.zeros(3, dtype=np.float64)))
                    deg[i] += 1
                    deg[j_partner] += 1

        n_b = len(bond_list)
        b_u = np.zeros(n_b, dtype=np.int32)
        b_v = np.zeros(n_b, dtype=np.int32)
        b_jxy = np.zeros(n_b, dtype=np.float64)
        b_jz = np.zeros(n_b, dtype=np.float64)
        b_dr = np.zeros((n_b, 3), dtype=np.float64)
        b_c = np.zeros(n_b, dtype=np.float64)
        w6_all = np.zeros((n_b, 6), dtype=np.float64)
        p_all = np.zeros((n_b, 6, 4, 4), dtype=np.float64)
        max_b_prob = 0.0

        for ib, (u, v, jxy_a, jz_v, dr_3) in enumerate(bond_list):
            b_u[ib] = u
            b_v[ib] = v
            b_jxy[ib] = jxy_a
            b_jz[ib] = jz_v
            b_dr[ib] = dr_3
            hu_b = float(hz_sites[u]) / float(max(1, int(deg[u])))
            hv_b = float(hz_sites[v]) / float(max(1, int(deg[v])))
            cb, w6, pex, mb = _build_bond_directed_loop_table(jxy_a, jz_v, hu_b, hv_b)
            b_c[ib] = cb
            w6_all[ib] = w6
            p_all[ib] = pex
            if mb > max_b_prob:
                max_b_prob = mb

        meas_axis = b_hat if b_hat is not None else n_hat
        v_g = meas_axis @ g_phys
        g_par = float(v_g @ n_hat)
        g_perp = float(np.linalg.norm(v_g - g_par * n_hat))

        # Classical diagonal/Ising staggered ordering signs minimizing `sum_b J_z[b] s_u s_v`
        # (distinct from the XY bipartite sign-problem gauge `audit.sublattice_signs`).
        max_jz = float(np.max(np.abs(b_jz))) if n_b > 0 else 0.0
        jz_tol = max(1.0e-12, 1.0e-12 * max_jz)
        adj_zz: List[List[Tuple[int, int]]] = [[] for _ in range(n_sites)]
        has_jz = False
        jz_of_the_pairs: Dict[Tuple[int, int], float] = {}
        for u_i, v_i, jv in zip(b_u.tolist(), b_v.tolist(), b_jz.tolist()):
            pair = (u_i, v_i) if (v_i, u_i) not in jz_of_the_pairs else (v_i, u_i)
            jz_of_the_pairs[pair] = jz_of_the_pairs.get(pair, 0.0) + jv
        for (u_i, v_i), jv in jz_of_the_pairs.items():
            if abs(jv) > jz_tol:
                has_jz = True
                rel = -1 if jv > 0.0 else 1
                adj_zz[u_i].append((v_i, rel))
                adj_zz[v_i].append((u_i, rel))
        stag_zz = np.zeros(n_sites, dtype=np.int64)
        bip_ok = has_jz
        if has_jz:
            for root_s in range(n_sites):
                if stag_zz[root_s] != 0:
                    continue
                stag_zz[root_s] = 1
                q_s: deque[int] = deque([root_s])
                while q_s and bip_ok:
                    u_i = q_s.popleft()
                    su_i = int(stag_zz[u_i])
                    for v_i, rel in adj_zz[u_i]:
                        want = su_i * rel
                        if stag_zz[v_i] == 0:
                            stag_zz[v_i] = want
                            q_s.append(v_i)
                        elif int(stag_zz[v_i]) != want:
                            bip_ok = False
                            break
        if not bip_ok:
            stag_zz = audit.sublattice_signs.copy()
            if has_jz:
                for _ in range(32):
                    improved = False
                    for u_i in range(n_sites):
                        h_loc = 0.0
                        for ib in range(n_b):
                            if int(b_u[ib]) == u_i:
                                h_loc += float(b_jz[ib]) * float(stag_zz[int(b_v[ib])])
                            elif int(b_v[ib]) == u_i:
                                h_loc += float(b_jz[ib]) * float(stag_zz[int(b_u[ib])])
                        if float(stag_zz[u_i]) * h_loc > jz_tol:
                            stag_zz[u_i] = -stag_zz[u_i]
                            improved = True
                    if not improved:
                        break

        chi_vv, moment_vv = van_vleck_part(
            sp, energy_scale_meV=float(energy_to_mev(1.0, u_str)), g_tensors=g_phys, applied_T=None if field_tesla is None else np.asarray(field_tesla)
        )

        return cls(
            family=sp.family,
            energy_unit=u_str,
            num_sites=n_sites,
            num_bonds=n_b,
            bond_u=b_u,
            bond_v=b_v,
            bond_jxy_abs=b_jxy,
            bond_jz=b_jz,
            bond_dr=b_dr,
            bond_c_shift=b_c,
            total_c_shift_meV=float(np.sum(b_c)),
            weights_6=w6_all,
            p_exit=p_all,
            site_positions=pos3,
            site_fields_z_meV=hz_sites,
            quantization_axis=n_hat,
            g_tensor=g_phys,
            g_parallel=g_par,
            chi_vv_parallel_emu_per_mol=float(meas_axis @ chi_vv @ meas_axis),
            van_vleck_moment_muB=float(meas_axis @ moment_vv),
            area_2d=area_2d,
            periodic_axes=p_axes,
            sign_audit=audit,
            max_table_bounce_prob=max_b_prob,
            stiff_basis=stiff_basis,
            num_periodic_axes=int(k_per),
            stagger_zz_signs=stag_zz,
            g_perp=g_perp,
            steps_known=steps_known,
            question=question,
        )


@dataclass
class SSEQMCResult:
    """Finite-temperature thermodynamics, spin stiffness, and Matsubara correlations from Directed-Loop SSE QMC."""

    temperatures_K: np.ndarray
    internal_energy_per_site_meV: np.ndarray
    internal_energy_err_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    specific_heat_err_J_per_mol_K: np.ndarray
    magnetization_per_site_muB: np.ndarray
    magnetization_err_muB: np.ndarray
    chi_parallel_emu_per_mol: np.ndarray
    chi_parallel_err_emu_per_mol: np.ndarray
    staggered_structure_factor_zz: np.ndarray
    staggered_structure_factor_err: np.ndarray
    staggered_susceptibility_zz_per_meV: np.ndarray
    staggered_susceptibility_err_per_meV: np.ndarray
    # The mean over the directions in which bonds lead around the lattice, per area of the lattice, also for a strip with two open sides and for rows
    # that are not coupled. Chains, ladders and other lattices with one period: per length. Layers of a crystal: their sum per area of one layer, and
    # NaN if the layers are coupled.
    spin_stiffness_2d_meV: np.ndarray
    spin_stiffness_2d_err_meV: np.ndarray
    spin_stiffness_over_bkt_threshold: np.ndarray  # `rho_s^{2D} / ((2 / pi) k_B T)` (`>= 1` in 2D superfluid/quasi-LRO)
    # (N_T, 3) `<J_alpha^2> / (beta * N)` along orthonormal axes: the first one along the first period, the next ones at right angles to it
    spin_stiffness_axes_per_site_meV: np.ndarray
    spin_stiffness_axes_err_meV: np.ndarray        # (N_T, 3)
    mean_expansion_order: np.ndarray
    cutoff_L: np.ndarray
    mean_bounce_rate: np.ndarray
    q_vectors: np.ndarray | None
    equal_time_sq_zz: np.ndarray | None
    equal_time_sq_zz_err: np.ndarray | None
    matsubara_omegas_meV: np.ndarray | None        # (N_T, N_Omega)
    chi_zz_matsubara: np.ndarray | None            # (N_T, N_q, N_Omega)
    chi_zz_matsubara_err: np.ndarray | None        # (N_T, N_q, N_Omega)
    f_sum_c2_zz: np.ndarray | None                 # (N_T, N_q)
    num_sites: int
    num_bonds: int
    quantization_axis: np.ndarray
    sign_audit: Dict[str, Any]
    backend_used: str
    elapsed_s: float
    transverse_staggered_susceptibility_per_meV: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    transverse_staggered_susceptibility_err_per_meV: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    transverse_uniform_susceptibility_per_meV: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    transverse_uniform_susceptibility_err_per_meV: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    chi_perp_static_q: np.ndarray | None = None
    chi_perp_static_q_err: np.ndarray | None = None
    _complete_mesh: bool | None = None  # whether the mean over `q_vectors` leaves only the correlations of a site with itself
    _sites_alike: bool | None = None  # whether translations lead from each site to every other one; None if it is not known


@dataclass
class SSEDynamicalContinuationResult:
    """Real-frequency `S^{zz}(q, omega; T)`, `chi''_{zz}(q, omega; T)` and NMR `1/T_1` continued from SSE Matsubara data."""

    temperature_K: float
    method_used: str
    q_vectors: np.ndarray              # (N_q, 3)
    omegas_meV: np.ndarray             # (N_w,)
    sqw_zz_per_meV: np.ndarray         # (N_q, N_w) `S^{zz}(q, w; T) = 2 chi''(q, w) / (1 - exp(-beta w))`
    chi_imag_zz_per_meV: np.ndarray    # (N_q, N_w) `chi''_{zz}(q, w) = pi * w * B(q, w)`
    relaxation_density: np.ndarray     # (N_q, N_w) `B(q, w) >= 0`
    static_chi_target: np.ndarray      # (N_q,)
    static_chi_measured: np.ndarray    # (N_q,)
    f_sum_c2_target: np.ndarray        # (N_q,)
    f_sum_c2_measured: np.ndarray      # (N_q,)
    nmr_isotope: str | None
    nmr_inv_t1_s_inv: float | None
    nmr_inv_t1_T_s_inv_K_inv: float | None
    audit: Dict[str, Any]
    elapsed_s: float


def _jackknife_mean_and_err(bin_vals: np.ndarray) -> Tuple[float, float]:
    n_b = int(bin_vals.size)
    mean_v = float(np.mean(bin_vals))
    if n_b <= 1:
        return mean_v, 0.0
    tot = float(np.sum(bin_vals))
    loo = (tot - bin_vals) / float(n_b - 1)
    loo_mean = float(np.mean(loo))
    var_jk = float(n_b - 1) / float(n_b) * float(np.sum((loo - loo_mean) ** 2))
    return mean_v, math.sqrt(max(0.0, var_jk))


def _jackknife_nonlinear_1d(
    bins_a: np.ndarray,
    bins_b: np.ndarray,
    bins_c: np.ndarray | None,
    fn: Any,
) -> Tuple[float, float]:
    n_b = int(bins_a.size)
    ma = float(np.mean(bins_a))
    mb = float(np.mean(bins_b))
    mc = 0.0 if bins_c is None else float(np.mean(bins_c))
    full_v = float(fn(ma, mb, mc))
    if n_b <= 1:
        return full_v, 0.0
    sa = float(np.sum(bins_a))
    sb = float(np.sum(bins_b))
    sc = 0.0 if bins_c is None else float(np.sum(bins_c))
    inv = 1.0 / float(n_b - 1)
    loo = np.empty(n_b, dtype=np.float64)
    for k in range(n_b):
        ak = (sa - float(bins_a[k])) * inv
        bk = (sb - float(bins_b[k])) * inv
        ck = 0.0 if bins_c is None else (sc - float(bins_c[k])) * inv
        loo[k] = float(fn(ak, bk, ck))
    lm = float(np.mean(loo))
    var_jk = float(n_b - 1) / float(n_b) * float(np.sum((loo - lm) ** 2))
    return full_v, math.sqrt(max(0.0, var_jk))


def _run_single_temp_sse_py(
    lat: SSECompiledLattice,
    beta: float,
    n_therm: int,
    n_sweeps: int,
    n_bins: int,
    q_exp_minus_iqr: np.ndarray | None,  # (N_q, N) complex128
    n_matsubara: int,
    tau_samples: int,
    seed: int,
) -> Dict[str, Any]:
    """Pure-Python reference Directed-Loop SSE QMC runner for one inverse temperature `beta`."""
    rng = np.random.default_rng(int(seed))
    n_s = lat.num_sites
    n_b = lat.num_bonds
    if n_s == 1:
        # Exact single-spin analytical fallback
        h0 = float(lat.site_fields_z_meV[0])
        x = 0.5 * beta * h0
        mz = 0.5 * math.tanh(x)
        u_val = -h0 * mz
        ch = 1.0 / math.cosh(x) if abs(x) < 300.0 else 0.0
        cv_dimless = (x * ch) ** 2
        chi_ion = 0.25 * beta * (ch * ch)
        chi_perp_1 = (0.25 * beta) if abs(h0) <= 1.0e-10 else (mz / h0)
        return {
            "bin_n": np.zeros(n_bins),
            "bin_n2": np.zeros(n_bins),
            "bin_mz": np.full(n_bins, mz * n_s),
            "bin_mz2": np.full(n_bins, 0.25),
            "bin_stag_eq": np.full(n_bins, 0.25),
            "bin_stag_chi": np.full(n_bins, chi_ion),
            "bin_perp_stag_chi": np.full(n_bins, chi_perp_1),
            "bin_perp_unif_chi": np.full(n_bins, chi_perp_1),
            "bin_j2": np.zeros((n_bins, 3)),
            "cutoff_L": 4,
            "bounce_rate": 0.0,
            "analytic_1site": (u_val, cv_dimless, mz, chi_ion, chi_perp_1),
        }

    # Spin state `sigma[i] in {0 (-1/2), 1 (+1/2)}`
    sigma = rng.integers(0, 2, size=n_s, dtype=np.int32)
    L_cut = max(16, int(2.0 * beta * max(0.0, lat.total_c_shift_meV) + 8))
    # Operator string: `0` = identity, `(b << 1) | 2` = diagonal on bond `b`, `(b << 1) | 3` = off-diagonal on bond `b`
    op_str = np.zeros(L_cut, dtype=np.int32)
    n_ops = 0

    bu = lat.bond_u
    bv = lat.bond_v
    b_dr = lat.bond_dr @ lat.stiff_basis.T
    w6 = lat.weights_6
    p_exit = lat.p_exit
    sub_sgn = lat.stagger_zz_signs.astype(np.float64) if lat.stagger_zz_signs.size == n_s else lat.sign_audit.sublattice_signs.astype(np.float64)
    marshall_sgn = lat.sign_audit.sublattice_signs.astype(np.float64)

    sweeps_per_bin = max(1, int(n_sweeps) // int(n_bins))
    total_meas = sweeps_per_bin * int(n_bins)

    bin_n = np.zeros(n_bins, dtype=np.float64)
    bin_n2 = np.zeros(n_bins, dtype=np.float64)
    bin_mz = np.zeros(n_bins, dtype=np.float64)
    bin_mz2 = np.zeros(n_bins, dtype=np.float64)
    bin_stag_eq = np.zeros(n_bins, dtype=np.float64)
    bin_stag_chi = np.zeros(n_bins, dtype=np.float64)
    bin_perp_stag_chi = np.zeros(n_bins, dtype=np.float64)
    bin_perp_unif_chi = np.zeros(n_bins, dtype=np.float64)
    bin_j2 = np.zeros((n_bins, 3), dtype=np.float64)

    has_q = q_exp_minus_iqr is not None and int(q_exp_minus_iqr.shape[0]) > 0
    n_q = int(q_exp_minus_iqr.shape[0]) if has_q else 0
    q_tilde = (q_exp_minus_iqr * marshall_sgn[None, :]) if has_q else None
    n_wm = max(0, int(n_matsubara))
    bin_sq_eq = np.zeros((n_bins, n_q), dtype=np.float64) if has_q else None
    bin_perp_chi_q = np.zeros((n_bins, n_q), dtype=np.float64) if has_q else None
    bin_mq_mean = np.zeros((n_bins, n_q), dtype=np.complex128) if (has_q and n_wm > 0) else None
    bin_chi_iw = np.zeros((n_bins, n_q, n_wm), dtype=np.float64) if (has_q and n_wm > 0) else None
    bin_noff_bond = np.zeros((n_bins, n_b), dtype=np.float64) if (has_q and n_wm > 0) else None

    wm_grid = (2.0 * math.pi / beta) * np.arange(n_wm, dtype=np.float64) if n_wm > 0 else np.zeros(0)

    total_leg_steps = 0
    total_bounces = 0
    n_loops_fixed = 4
    therm_worm_count = 0
    therm_worm_steps = 0
    therm_n_sum = 0
    therm_n_cnt = 0

    for sw in range(int(n_therm) + total_meas):
        if (sw & 63) == 0:
            stm_check_stopped()

        # 1. Diagonal update across `p = 0 .. L_cut - 1`
        for p in range(L_cut):
            code = int(op_str[p])
            if code == 0:
                b = int(rng.integers(0, n_b))
                su = int(sigma[bu[b]])
                sv = int(sigma[bv[b]])
                st_d = (su << 1) | sv  # 0=(--), 1=(-+), 2=(+-), 3=(++)
                w_d = float(w6[b, st_d])
                prob = (beta * float(n_b) * w_d) / float(L_cut - n_ops)
                if prob >= 1.0 or float(rng.random()) < prob:
                    op_str[p] = (b + 1) << 1
                    n_ops += 1
            elif (code & 1) == 0:
                b = (code >> 1) - 1
                su = int(sigma[bu[b]])
                sv = int(sigma[bv[b]])
                st_d = (su << 1) | sv
                w_d = float(w6[b, st_d])
                prob = float(L_cut - n_ops + 1) / (beta * float(n_b) * w_d)
                if prob >= 1.0 or float(rng.random()) < prob:
                    op_str[p] = 0
                    n_ops -= 1
            else:
                b = (code >> 1) - 1
                sigma[bu[b]] ^= 1
                sigma[bv[b]] ^= 1

        # 2. Build linked-vertex list for the `m = n_ops` non-identity vertices
        m = n_ops
        is_meas = sw >= int(n_therm)
        meas_perp_stag = 0.0
        meas_perp_unif = 0.0
        meas_perp_q = np.zeros(n_q, dtype=np.float64) if (is_meas and has_q) else None

        if m > 0:
            v_slot = np.empty(m, dtype=np.int32)
            v_bond = np.empty(m, dtype=np.int32)
            v_state = np.empty(m, dtype=np.int32)
            link = np.full(4 * m, -1, dtype=np.int32)
            first_leg = np.full(n_s, -1, dtype=np.int32)
            last_leg = np.full(n_s, -1, dtype=np.int32)

            vi = 0
            for p in range(L_cut):
                code = int(op_str[p])
                if code == 0:
                    continue
                b = (code >> 1) - 1
                is_off = code & 1
                u = int(bu[b])
                v = int(bv[b])
                su = int(sigma[u])
                sv = int(sigma[v])
                if is_off == 0:
                    v_state[vi] = (su << 1) | sv
                else:
                    # `su == 0, sv == 1` -> state 4 (`-+ -> +-`); `su == 1, sv == 0` -> state 5 (`+- -> -+`)
                    v_state[vi] = 4 if (su == 0) else 5
                    sigma[u] ^= 1
                    sigma[v] ^= 1
                v_slot[vi] = p
                v_bond[vi] = b

                l0 = 4 * vi
                l1 = l0 + 1
                l2 = l0 + 2
                l3 = l0 + 3
                if first_leg[u] < 0:
                    first_leg[u] = l0
                else:
                    lu = last_leg[u]
                    link[lu] = l0
                    link[l0] = lu
                last_leg[u] = l2

                if first_leg[v] < 0:
                    first_leg[v] = l1
                else:
                    lv = last_leg[v]
                    link[lv] = l1
                    link[l1] = lv
                last_leg[v] = l3
                vi += 1

            for i in range(n_s):
                fl = int(first_leg[i])
                if fl >= 0:
                    ll = int(last_leg[i])
                    link[ll] = fl
                    link[fl] = ll

            M_g = m + 1
            dirichlet_pref = beta / float((m + 1) * (m + 2))
            step_pref_xx = 0.5 * float(m) * dirichlet_pref

            def _link_gap_arc(lg: int) -> Tuple[int, int]:
                partner = int(link[lg])
                l_top = lg if (lg & 2) else partner
                l_bot = partner if (lg & 2) else lg
                va = l_top >> 2
                vb = l_bot >> 2
                return va + 1, (vb - va) if (vb > va) else (M_g + vb - va)

            if is_meas:
                same_seg_sum_xx = 0.0
                for i in range(n_s):
                    fl = int(first_leg[i])
                    if fl < 0:
                        c_ii_same = 0.5 * beta
                    else:
                        c_ii_same = 0.0
                        cur_bot = fl
                        while True:
                            l_top = cur_bot + 2
                            _, gl_i = _link_gap_arc(l_top)
                            c_ii_same += 0.5 * dirichlet_pref * float(gl_i * (gl_i + 1))
                            nxt_bot = int(link[l_top])
                            if nxt_bot == fl:
                                break
                            cur_bot = nxt_bot
                    same_seg_sum_xx += 0.5 * c_ii_same
                meas_perp_stag += same_seg_sum_xx
                meas_perp_unif += same_seg_sum_xx
                if meas_perp_q is not None:
                    meas_perp_q += same_seg_sum_xx

            # 3. Directed-loop worm updates: MUST run a FIXED configuration-independent integer `n_loops_fixed`
            # per sweep during measurements to preserve exact Markov-chain detailed balance
            # [A. W. Sandvik, AIP Conf. Proc. 1297, 135 (2010), Sec. 4.2]!
            max_single_worm = max(8192, 256 * 4 * m)
            worm_perp_stag = 0.0
            worm_perp_unif = 0.0
            worm_perp_q = np.zeros(n_q, dtype=np.float64) if (is_meas and has_q) else None
            closed_worms = 0

            for _ in range(n_loops_fixed):
                start_leg = int(rng.integers(0, 4 * m))
                cur_leg = start_leg
                saved_vstate = v_state.copy()
                steps_this = 0
                closed = False

                site_tail = 0
                sgn_tail = 1.0
                gs_tail = 0
                gl_tail = 0
                tmp_stag = 0.0
                tmp_unif = 0.0
                tmp_q = np.zeros(n_q, dtype=np.float64) if (is_meas and has_q) else None
                if is_meas:
                    b_tail = int(v_bond[start_leg >> 2])
                    site_tail = int(bv[b_tail] if (start_leg & 1) else bu[b_tail])
                    sgn_tail = float(marshall_sgn[site_tail])
                    # Transverse staggered order pattern is determined by in-plane J_xy (marshall_sgn),
                    # not by longitudinal Ising signs (sub_sgn).
                    stag_tail = sgn_tail * float(marshall_sgn[site_tail])
                    gs_tail, gl_tail = _link_gap_arc(start_leg)

                while steps_this < max_single_worm:
                    steps_this += 1
                    v_idx = cur_leg >> 2
                    e_leg = cur_leg & 3
                    b_id = int(v_bond[v_idx])
                    st_cur = int(v_state[v_idx])
                    probs = p_exit[b_id, st_cur, e_leg]
                    r_u = float(rng.random())
                    c0 = float(probs[0])
                    c1 = c0 + float(probs[1])
                    c2 = c1 + float(probs[2])
                    if r_u < c0:
                        x_leg = 0
                    elif r_u < c1:
                        x_leg = 1
                    elif r_u < c2:
                        x_leg = 2
                    else:
                        x_leg = 3
                    if x_leg == e_leg:
                        total_bounces += 1
                    v_state[v_idx] = int(_NEXT_VSTATE_TABLE[st_cur, e_leg, x_leg])
                    out_global_leg = 4 * v_idx + x_leg
                    if out_global_leg == start_leg:
                        closed = True
                        break
                    nxt_leg = int(link[out_global_leg])
                    if nxt_leg == start_leg:
                        closed = True
                        break
                    if is_meas:
                        site_head = int(bv[b_id] if (x_leg & 1) else bu[b_id])
                        gs_head, gl_head = _link_gap_arc(out_global_leg)
                        delta = gs_head - gs_tail
                        if delta < 0:
                            delta += M_g
                        ov = max(0, min(gl_tail, delta + gl_head) - delta) + max(0, min(gl_tail, delta + gl_head - M_g))
                        w_xx = step_pref_xx * float(gl_tail * gl_head + ov)
                        m_head = float(marshall_sgn[site_head])
                        tmp_stag += w_xx * (stag_tail * (m_head * float(marshall_sgn[site_head])))
                        tmp_unif += w_xx * (sgn_tail * m_head)
                        if tmp_q is not None and q_tilde is not None:
                            tmp_q += w_xx * np.real(np.conj(q_tilde[:, site_tail]) * q_tilde[:, site_head])
                    cur_leg = nxt_leg
                if not closed:
                    v_state[:] = saved_vstate
                else:
                    total_leg_steps += steps_this
                    if sw < int(n_therm):
                        therm_worm_count += 1
                        therm_worm_steps += steps_this
                    else:
                        closed_worms += 1
                        worm_perp_stag += tmp_stag
                        worm_perp_unif += tmp_unif
                        if worm_perp_q is not None and tmp_q is not None:
                            worm_perp_q += tmp_q

            if is_meas and closed_worms > 0:
                inv_cw = 1.0 / float(closed_worms)
                meas_perp_stag += worm_perp_stag * inv_cw
                meas_perp_unif += worm_perp_unif * inv_cw
                if meas_perp_q is not None and worm_perp_q is not None:
                    meas_perp_q += worm_perp_q * inv_cw

            # Write updated vertex types back to `op_str` and update slice-0 `sigma`
            for vi in range(m):
                b_id = int(v_bond[vi])
                is_off = 1 if int(v_state[vi]) >= 4 else 0
                op_str[v_slot[vi]] = ((b_id + 1) << 1) | is_off
            for i in range(n_s):
                fl = int(first_leg[i])
                if fl >= 0:
                    st_f = int(v_state[fl >> 2])
                    lg_f = fl & 3
                    sigma[i] = (_STATE_MASKS[st_f] >> lg_f) & 1
                else:
                    if float(rng.random()) < 0.5:
                        sigma[i] ^= 1
        else:
            # Zero operators in string: all spins are free!
            flips = rng.integers(0, 2, size=n_s, dtype=np.int32)
            sigma ^= flips
            if is_meas:
                w0 = 0.25 * beta * float(n_s)
                meas_perp_stag += w0
                meas_perp_unif += w0
                if meas_perp_q is not None:
                    meas_perp_q += w0

        # Exact global spin-inversion Metropolis update (eliminates Ising/easy-axis FM trapping)
        if n_ops > 0:
            sig_tmp = sigma.copy()
            log_w_ratio = 0.0
            possible = True
            for p_i in range(L_cut):
                code_i = int(op_str[p_i])
                if code_i == 0:
                    continue
                b_id = (code_i >> 1) - 1
                u_i = int(bu[b_id])
                v_i = int(bv[b_id])
                if (code_i & 1) != 0:
                    sig_tmp[u_i] ^= 1
                    sig_tmp[v_i] ^= 1
                else:
                    su_i = int(sig_tmp[u_i])
                    sv_i = int(sig_tmp[v_i])
                    w_old = float(w6[b_id, (su_i << 1) | sv_i])
                    w_new = float(w6[b_id, ((1 - su_i) << 1) | (1 - sv_i)])
                    if w_new <= 0.0 or w_old <= 0.0:
                        possible = False
                        break
                    log_w_ratio += math.log(w_new / w_old)
            if possible and (log_w_ratio >= 0.0 or float(rng.random()) < math.exp(log_w_ratio)):
                sigma ^= 1

        # Adaptive cutoff & fixed loop-count calibration during thermalization ONLY
        if sw < int(n_therm):
            needed = int((4 * n_ops) // 3) + 12
            if needed > L_cut:
                op_new = np.zeros(needed, dtype=np.int32)
                op_new[:L_cut] = op_str
                op_str = op_new
                L_cut = needed
            therm_n_sum += n_ops
            therm_n_cnt += 1
            if ((sw + 1) % 32 == 0 or sw == int(n_therm) - 1) and therm_worm_count > 0 and therm_n_cnt > 0:
                avg_n = max(0.5, float(therm_n_sum) / float(therm_n_cnt))
                avg_len = max(1.0, float(therm_worm_steps) / float(therm_worm_count))
                n_loops_fixed = max(2, min(512, int(round((2.0 * avg_n) / avg_len))))
                therm_worm_count = 0
                therm_worm_steps = 0
                therm_n_sum = 0
                therm_n_cnt = 0
            continue

        # 4. Measurement sweep!
        b_idx = (sw - int(n_therm)) // sweeps_per_bin
        if b_idx >= n_bins:
            break

        sz_0 = sigma.astype(np.float64) - 0.5  # (-0.5, +0.5)
        mz_tot = float(np.sum(sz_0))
        bin_n[b_idx] += float(n_ops)
        bin_n2[b_idx] += float(n_ops * n_ops)
        bin_mz[b_idx] += mz_tot
        bin_mz2[b_idx] += mz_tot * mz_tot
        bin_perp_stag_chi[b_idx] += meas_perp_stag / float(n_s)
        bin_perp_unif_chi[b_idx] += meas_perp_unif / float(n_s)
        if bin_perp_chi_q is not None and meas_perp_q is not None:
            bin_perp_chi_q[b_idx] += meas_perp_q / float(n_s)

        # Propagate through the `m = n_ops` non-identity vertices for winding current, staggered S^z, and Matsubara chi(q, i*Omega_m)
        j_cur = np.zeros(3, dtype=np.float64)
        stag_cur = float(np.dot(sub_sgn, sz_0))
        stag_sum = 0.0
        stag_sq_sum = 0.0

        mq_cur: np.ndarray | None = None
        mq_sum: np.ndarray | None = None
        mq_sq_sum: np.ndarray | None = None
        off_k_list: List[int] = []
        off_dmq_list: List[np.ndarray] = []

        if has_q:
            assert q_exp_minus_iqr is not None
            mq_cur = q_exp_minus_iqr @ sz_0  # (N_q,) complex128
            mq_sum = np.zeros(n_q, dtype=np.complex128)
            mq_sq_sum = np.zeros(n_q, dtype=np.float64)

        if n_ops == 0:
            bin_stag_eq[b_idx] += (stag_cur * stag_cur) / float(n_s)
            bin_stag_chi[b_idx] += beta * (stag_cur * stag_cur) / float(n_s)
            if has_q and mq_cur is not None and bin_sq_eq is not None:
                mq2 = np.abs(mq_cur) ** 2
                bin_sq_eq[b_idx] += mq2 / float(n_s)
                if n_wm > 0 and bin_chi_iw is not None and bin_mq_mean is not None:
                    bin_mq_mean[b_idx] += mq_cur
                    bin_chi_iw[b_idx, :, 0] += beta * mq2 / float(n_s)
        else:
            sz_run = sz_0.copy()
            k_nonid = 0
            for p in range(L_cut):
                code = int(op_str[p])
                if code == 0:
                    continue
                stag_sum += stag_cur
                stag_sq_sum += stag_cur * stag_cur
                if has_q and mq_cur is not None and mq_sum is not None and mq_sq_sum is not None:
                    mq_sum += mq_cur
                    mq_sq_sum += np.abs(mq_cur) ** 2

                if (code & 1) != 0:
                    b_id = (code >> 1) - 1
                    u = int(bu[b_id])
                    v = int(bv[b_id])
                    # Before flip: if `sz_run[u] > 0` (`+1/2` at u, `-1/2` at v), `+` hops `u -> v` (`+dr`)
                    # and `Delta S_u = -1`, `Delta S_v = +1`!
                    hop_sgn = 1.0 if (sz_run[u] > 0.0) else -1.0
                    j_cur += hop_sgn * b_dr[b_id]
                    sz_run[u] = -sz_run[u]
                    sz_run[v] = -sz_run[v]
                    stag_cur += hop_sgn * (sub_sgn[v] - sub_sgn[u])
                    if has_q and mq_cur is not None and q_exp_minus_iqr is not None:
                        dmq = hop_sgn * (q_exp_minus_iqr[:, v] - q_exp_minus_iqr[:, u])
                        mq_cur = mq_cur + dmq
                        if n_wm > 1:
                            off_k_list.append(k_nonid)
                            off_dmq_list.append(dmq)
                        if n_wm > 0 and bin_noff_bond is not None:
                            bin_noff_bond[b_idx, b_id] += 1.0
                k_nonid += 1

            inv_n = 1.0 / float(n_ops)
            inv_nn1 = 1.0 / float(n_ops * (n_ops + 1))
            bin_stag_eq[b_idx] += (stag_sq_sum * inv_n) / float(n_s)
            bin_stag_chi[b_idx] += beta * ((stag_sum * stag_sum + stag_sq_sum) * inv_nn1) / float(n_s)
            bin_j2[b_idx] += j_cur * j_cur

            if has_q and mq_sum is not None and mq_sq_sum is not None and bin_sq_eq is not None:
                bin_sq_eq[b_idx] += (mq_sq_sum * inv_n) / float(n_s)
                if n_wm > 0 and bin_chi_iw is not None and bin_mq_mean is not None:
                    bin_mq_mean[b_idx] += mq_sum * inv_n
                    bin_chi_iw[b_idx, :, 0] += beta * ((np.abs(mq_sum) ** 2 + mq_sq_sum) * inv_nn1) / float(n_s)
                    if n_wm > 1 and len(off_k_list) > 0:
                        dmq_mat = np.asarray(off_dmq_list, dtype=np.complex128)  # (N_off, N_q)
                        off_idx_arr = np.asarray(off_k_list, dtype=np.int64)
                        n_ts = max(1, int(tau_samples))
                        acc_m = np.zeros((n_q, n_wm - 1), dtype=np.float64)
                        wm_pos = wm_grid[1:]  # (N_wm - 1,)
                        inv_wm2 = 1.0 / (wm_pos * wm_pos)
                        for _ in range(n_ts):
                            taus_all = np.sort(rng.uniform(0.0, beta, size=n_ops))
                            taus_off = taus_all[off_idx_arr]  # (N_off,)
                            phases = np.exp(1j * np.outer(wm_pos, taus_off))  # (N_wm - 1, N_off)
                            # `(N_wm - 1, N_off) @ (N_off, N_q) -> (N_wm - 1, N_q)`
                            f_wq = phases @ dmq_mat
                            acc_m += (np.abs(f_wq.T) ** 2) * inv_wm2[None, :]
                        bin_chi_iw[b_idx, :, 1:] += (acc_m / float(n_ts)) / (beta * float(n_s))

    inv_sw = 1.0 / float(sweeps_per_bin)
    out: Dict[str, Any] = {
        "bin_n": bin_n * inv_sw,
        "bin_n2": bin_n2 * inv_sw,
        "bin_mz": bin_mz * inv_sw,
        "bin_mz2": bin_mz2 * inv_sw,
        "bin_stag_eq": bin_stag_eq * inv_sw,
        "bin_stag_chi": bin_stag_chi * inv_sw,
        "bin_perp_stag_chi": bin_perp_stag_chi * inv_sw,
        "bin_perp_unif_chi": bin_perp_unif_chi * inv_sw,
        "bin_j2": bin_j2 * inv_sw,
        "cutoff_L": int(L_cut),
        "bounce_rate": float(total_bounces) / float(max(1, total_leg_steps)),
    }
    if has_q and bin_sq_eq is not None and bin_perp_chi_q is not None:
        out["bin_sq_eq"] = bin_sq_eq * inv_sw
        out["bin_perp_chi_q"] = bin_perp_chi_q * inv_sw
    if has_q and n_wm > 0 and bin_chi_iw is not None and bin_mq_mean is not None and bin_noff_bond is not None:
        out["bin_chi_iw"] = bin_chi_iw * inv_sw
        out["bin_mq_mean"] = bin_mq_mean * inv_sw
        out["bin_noff_bond"] = bin_noff_bond * inv_sw
    return out


def run_sse_thermodynamics(
    spec: SpinModelSpec | Mapping[str, Any],
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    n_therm: int = 800,
    n_sweeps: int = 2400,
    n_bins: int = 10,
    q_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
    n_matsubara: int = 0,
    matsubara_tau_samples: int = 4,
    field_tesla: Sequence[float] | None = None,
    field_direction: Sequence[float] | None = None,
    energy_unit: str | None = None,
    g_tensor_override: np.ndarray | None = None,
    seed: int = 42,
    use_cpp: bool = True,
) -> SSEQMCResult:
    """
    Runs sign-problem-free Syljuåsen-Sandvik Directed-Loop Stochastic Series Expansion (`SSE`) QMC
    across `temperatures_K`, returning exact quantum thermodynamics, winding-number spin stiffness
    `rho_s(T, H)`, and optional momentum-resolved Matsubara susceptibilities `chi^{zz}(q, i*Omega_m)`.

    `q_vectors` are in the unit of the site positions, which are those of all other solvers (see `SpinModelSpec`).
    """
    t0 = time.perf_counter()
    sp = SpinModelSpec.of(spec)
    lat = SSECompiledLattice.from_spec(
        sp,
        energy_unit=energy_unit,
        field_tesla=field_tesla,
        field_direction=field_direction,
        g_tensor_override=g_tensor_override,
    )

    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or not np.all(np.isfinite(temps)) or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must be a non-empty array of positive temperatures [K].")
    n_t = int(temps.size)
    nb = max(2, int(n_bins))
    n_sw = max(nb, (int(n_sweeps) // nb) * nb)
    n_th = max(10, int(n_therm))
    n_wm = max(0, int(n_matsubara))

    q_3d: np.ndarray | None = None
    q_phases: np.ndarray | None = None
    complete_mesh: bool | None = None
    alike: bool | None = None
    if q_vectors is not None:
        from .thermo_dynamics import (
            _extract_lattice_geometry,
            _is_complete_reciprocal_mesh,
            _is_translation_invariant_cluster,
            _lattice_of,
            _read_q_vectors,
            _sites_are_alike,
        )

        places = _extract_lattice_geometry(sp, lat.num_sites)[0]
        q_3d = _read_q_vectors(q_vectors, places.shape[1], 3)
        complete_mesh = _is_complete_reciprocal_mesh(q_3d, lat.site_positions, lat.num_sites)
        alike = _sites_are_alike(places, _lattice_of(sp, lat.num_sites, places.shape[1], q_3d[:, : places.shape[1]]))
        if sp.vacancy_sites or not (sp.is_custom_spin_lattice or _is_translation_invariant_cluster(sp, lat.num_sites)):
            alike = False  # removed sites or fields of single sites
        q_phases = np.exp(-1j * (q_3d @ lat.site_positions.T))  # (N_q, N_sites)
    elif n_wm > 0:
        q_3d, complete_mesh = np.zeros((1, 3), dtype=np.float64), lat.num_sites == 1
        q_phases = np.ones((1, lat.num_sites), dtype=np.complex128)

    n_q = 0 if q_3d is None else int(q_3d.shape[0])
    betas = 1.0 / (KB_MEV_PER_K * temps)

    with scoped_solver_run(
        action="run_sse_thermodynamics",
        family=sp.family,
        solver="sse_qmc",
    ) as (run_node, is_top):
        cpp_mod = _try_load_sse_cpp() if (bool(use_cpp) and lat.num_sites >= 2) else None
        backend = "cpp20_kamestm" if cpp_mod is not None else "python_numpy"
        if is_top:
            run_node.init_finite_temperature(
                temps,
                solver="sse_qmc",
                total_units=n_t,
                total_samples=nb,
                phase="sse_directed_loop_sampling",
                backend=backend,
            )

        per_t_raw: List[Dict[str, Any]] = []
        if cpp_mod is not None:
            b_dr_stiff = np.ascontiguousarray(lat.bond_dr @ lat.stiff_basis.T, dtype=np.float64)
            sub_sgn_cpp = lat.sign_audit.sublattice_signs
            d_cpp = cpp_mod.run_sse_qmc_cpp(
                num_sites=int(lat.num_sites),
                bond_u=np.ascontiguousarray(lat.bond_u, dtype=np.int32),
                bond_v=np.ascontiguousarray(lat.bond_v, dtype=np.int32),
                bond_dr=b_dr_stiff,
                weights_6=np.ascontiguousarray(lat.weights_6, dtype=np.float64),
                p_exit=np.ascontiguousarray(lat.p_exit, dtype=np.float64),
                sublattice_signs=np.ascontiguousarray(sub_sgn_cpp, dtype=np.float64),
                total_c_shift=float(lat.total_c_shift_meV),
                betas=np.ascontiguousarray(betas, dtype=np.float64),
                n_therm=n_th,
                n_sweeps=n_sw,
                n_bins=nb,
                q_exp_minus_iqr=(
                    np.zeros((0, lat.num_sites), dtype=np.complex128)
                    if q_phases is None
                    else np.ascontiguousarray(q_phases, dtype=np.complex128)
                ),
                n_matsubara=n_wm,
                tau_samples=max(1, int(matsubara_tau_samples)),
                seed=int(seed),
            )
            for ti in range(n_t):
                item: Dict[str, Any] = {
                    "bin_n": np.asarray(d_cpp["bin_n"][ti], dtype=np.float64),
                    "bin_n2": np.asarray(d_cpp["bin_n2"][ti], dtype=np.float64),
                    "bin_mz": np.asarray(d_cpp["bin_mz"][ti], dtype=np.float64),
                    "bin_mz2": np.asarray(d_cpp["bin_mz2"][ti], dtype=np.float64),
                    "bin_stag_eq": np.asarray(d_cpp["bin_stag_eq"][ti], dtype=np.float64),
                    "bin_stag_chi": np.asarray(d_cpp["bin_stag_chi"][ti], dtype=np.float64),
                    "bin_perp_stag_chi": np.asarray(d_cpp["bin_perp_stag_chi"][ti], dtype=np.float64),
                    "bin_perp_unif_chi": np.asarray(d_cpp["bin_perp_unif_chi"][ti], dtype=np.float64),
                    "bin_j2": np.asarray(d_cpp["bin_j2"][ti], dtype=np.float64),
                    "cutoff_L": int(d_cpp["cutoff_L"][ti]),
                    "bounce_rate": float(d_cpp["bounce_rate"][ti]),
                }
                if n_q > 0:
                    item["bin_sq_eq"] = np.asarray(d_cpp["bin_sq_eq"][ti], dtype=np.float64)
                    item["bin_perp_chi_q"] = np.asarray(d_cpp["bin_perp_chi_q"][ti], dtype=np.float64)
                    if n_wm > 0:
                        item["bin_chi_iw"] = np.asarray(d_cpp["bin_chi_iw"][ti], dtype=np.float64)
                        item["bin_mq_mean"] = np.asarray(d_cpp["bin_mq_mean"][ti], dtype=np.complex128)
                        item["bin_noff_bond"] = np.asarray(d_cpp["bin_noff_bond"][ti], dtype=np.float64)
                per_t_raw.append(item)
        else:
            for ti in range(n_t):
                stm_check_stopped()
                per_t_raw.append(
                    _run_single_temp_sse_py(
                        lat,
                        float(betas[ti]),
                        n_th,
                        n_sw,
                        nb,
                        q_phases,
                        n_wm,
                        max(1, int(matsubara_tau_samples)),
                        int(seed) + 10007 * ti,
                    )
                )

        u_out = np.zeros(n_t, dtype=np.float64)
        u_err = np.zeros(n_t, dtype=np.float64)
        cv_out = np.zeros(n_t, dtype=np.float64)
        cv_err = np.zeros(n_t, dtype=np.float64)
        m_out = np.zeros(n_t, dtype=np.float64)
        m_err = np.zeros(n_t, dtype=np.float64)
        chi_out = np.zeros(n_t, dtype=np.float64)
        chi_err = np.zeros(n_t, dtype=np.float64)
        st_eq = np.zeros(n_t, dtype=np.float64)
        st_eq_err = np.zeros(n_t, dtype=np.float64)
        st_chi = np.zeros(n_t, dtype=np.float64)
        st_chi_err = np.zeros(n_t, dtype=np.float64)
        p_st_chi = np.zeros(n_t, dtype=np.float64)
        p_st_chi_err = np.zeros(n_t, dtype=np.float64)
        p_un_chi = np.zeros(n_t, dtype=np.float64)
        p_un_chi_err = np.zeros(n_t, dtype=np.float64)
        rho_2d = np.zeros(n_t, dtype=np.float64)
        rho_2d_err = np.zeros(n_t, dtype=np.float64)
        rho_axes = np.zeros((n_t, 3), dtype=np.float64)
        rho_axes_err = np.zeros((n_t, 3), dtype=np.float64)
        mean_n_out = np.zeros(n_t, dtype=np.float64)
        cut_out = np.zeros(n_t, dtype=np.int64)
        bounce_out = np.zeros(n_t, dtype=np.float64)

        sq_eq_out = np.zeros((n_t, n_q), dtype=np.float64) if n_q > 0 else None
        sq_eq_err = np.zeros((n_t, n_q), dtype=np.float64) if n_q > 0 else None
        chi_pq_out = np.zeros((n_t, n_q), dtype=np.float64) if n_q > 0 else None
        chi_pq_err = np.zeros((n_t, n_q), dtype=np.float64) if n_q > 0 else None
        wm_out = np.zeros((n_t, n_wm), dtype=np.float64) if (n_q > 0 and n_wm > 0) else None
        chi_iw_out = np.zeros((n_t, n_q, n_wm), dtype=np.float64) if (n_q > 0 and n_wm > 0) else None
        chi_iw_err = np.zeros((n_t, n_q, n_wm), dtype=np.float64) if (n_q > 0 and n_wm > 0) else None
        c2_out = np.zeros((n_t, n_q), dtype=np.float64) if (n_q > 0 and n_wm > 0) else None

        n_s_f = float(lat.num_sites)
        c_tot = float(lat.total_c_shift_meV)
        g_par = float(lat.g_parallel)
        g_perp = float(lat.g_perp)
        chi_pref = CHI_ION_MEV_TO_EMU_PER_MOL * (g_par * g_par)
        chi_perp_pref = CHI_ION_MEV_TO_EMU_PER_MOL * (g_perp * g_perp)
        active_p_axes = [ax for ax in range(3) if lat.periodic_axes[ax]]
        m_vv_muB = float(lat.van_vleck_moment_muB)

        for ti in range(n_t):
            raw = per_t_raw[ti]
            beta_v = float(betas[ti])
            cut_out[ti] = int(raw["cutoff_L"])
            bounce_out[ti] = float(raw["bounce_rate"])
            if "analytic_1site" in raw:
                uv, cv_d, mzv, chi_i, chi_p1 = raw["analytic_1site"]
                u_out[ti] = uv
                cv_out[ti] = R_GAS_J_PER_MOL_K * cv_d
                m_out[ti] = g_par * mzv + m_vv_muB
                chi_out[ti] = chi_pref * chi_i + chi_perp_pref * chi_p1 + lat.chi_vv_parallel_emu_per_mol
                st_eq[ti] = 0.25
                st_chi[ti] = chi_i
                p_st_chi[ti] = chi_p1
                p_un_chi[ti] = chi_p1
                if chi_pq_out is not None:
                    chi_pq_out[ti, :] = chi_p1
                continue

            bn = raw["bin_n"]
            bn2 = raw["bin_n2"]
            bmz = raw["bin_mz"]
            bmz2 = raw["bin_mz2"]
            mean_n_out[ti] = float(np.mean(bn))

            u_bins = (c_tot - bn / beta_v) / n_s_f
            u_out[ti], u_err[ti] = _jackknife_mean_and_err(u_bins)

            cv_v, cv_e = _jackknife_nonlinear_1d(
                bn, bn2, None, lambda mn, mn2, _: R_GAS_J_PER_MOL_K * (mn2 - mn * mn - mn) / n_s_f
            )
            cv_out[ti], cv_err[ti] = cv_v, cv_e

            m_bins = (g_par / n_s_f) * bmz + m_vv_muB
            m_out[ti], m_err[ti] = _jackknife_mean_and_err(m_bins)

            ch_v, ch_e = _jackknife_nonlinear_1d(
                bmz,
                bmz2,
                raw["bin_perp_unif_chi"] if chi_perp_pref > 0.0 else None,
                lambda mm, mm2, pun: (
                    chi_pref * (beta_v / n_s_f) * (mm2 - mm * mm)
                    + (chi_perp_pref * pun if chi_perp_pref > 0.0 else 0.0)
                    + lat.chi_vv_parallel_emu_per_mol
                ),
            )
            chi_out[ti], chi_err[ti] = max(0.0, ch_v), ch_e

            st_eq[ti], st_eq_err[ti] = _jackknife_mean_and_err(raw["bin_stag_eq"])
            st_chi[ti], st_chi_err[ti] = _jackknife_mean_and_err(raw["bin_stag_chi"])
            p_st_chi[ti], p_st_chi_err[ti] = _jackknife_mean_and_err(raw["bin_perp_stag_chi"])
            p_un_chi[ti], p_un_chi_err[ti] = _jackknife_mean_and_err(raw["bin_perp_unif_chi"])

            bj2 = raw["bin_j2"]  # (nb, 3)
            for ax in range(3):
                r_ax_bins = bj2[:, ax] / (beta_v * n_s_f)
                rho_axes[ti, ax], rho_axes_err[ti, ax] = _jackknife_mean_and_err(r_ax_bins)
            k_per_eff = int(lat.num_periodic_axes) if int(lat.num_periodic_axes) > 0 else len(active_p_axes)
            if k_per_eff > 0:
                j2_avg = np.mean(bj2[:, :k_per_eff], axis=1)
                r2d_bins = j2_avg / (beta_v * float(lat.area_2d))
                rho_2d[ti], rho_2d_err[ti] = _jackknife_mean_and_err(r2d_bins)

            if n_q > 0 and sq_eq_out is not None and sq_eq_err is not None and chi_pq_out is not None and chi_pq_err is not None:
                bsq = raw["bin_sq_eq"]
                bpq = raw["bin_perp_chi_q"]
                for iq in range(n_q):
                    sq_eq_out[ti, iq], sq_eq_err[ti, iq] = _jackknife_mean_and_err(bsq[:, iq])
                    chi_pq_out[ti, iq], chi_pq_err[ti, iq] = _jackknife_mean_and_err(bpq[:, iq])
                if n_wm > 0 and wm_out is not None and chi_iw_out is not None and chi_iw_err is not None and c2_out is not None:
                    assert q_3d is not None
                    wm_out[ti] = (2.0 * math.pi / beta_v) * np.arange(n_wm, dtype=np.float64)
                    b_chi = raw["bin_chi_iw"]      # (nb, n_q, n_wm)
                    b_mq = raw["bin_mq_mean"]      # (nb, n_q) complex128
                    b_noff = np.mean(raw["bin_noff_bond"], axis=0)  # (N_b,)
                    # of the same operators as chi_zz: those of the site positions, whatever way a bond leads around the cluster
                    cos_qdr = np.cos(q_3d @ (lat.site_positions[lat.bond_v] - lat.site_positions[lat.bond_u]).T)  # (N_q, N_b)
                    c2_out[ti] = (2.0 * (1.0 - cos_qdr) @ b_noff) / (beta_v * n_s_f)

                    for iq in range(n_q):
                        # Connected `m = 0` static susceptibility subtracts `(beta / N) |<M_q>|^2` via bias-free Jackknife!
                        mq_re = np.real(b_mq[:, iq])
                        mq_im = np.imag(b_mq[:, iq])
                        c0_v, c0_e = _jackknife_nonlinear_1d(
                            b_chi[:, iq, 0],
                            mq_re,
                            mq_im,
                            lambda raw0, mre, mim: max(0.0, raw0 - (beta_v / n_s_f) * (mre * mre + mim * mim)),
                        )
                        chi_iw_out[ti, iq, 0] = c0_v
                        chi_iw_err[ti, iq, 0] = c0_e
                        for iw in range(1, n_wm):
                            chi_iw_out[ti, iq, iw], chi_iw_err[ti, iq, iw] = _jackknife_mean_and_err(b_chi[:, iq, iw])

            if is_top:
                run_node.publish_python_finite_temperature(
                    phase="done" if (ti == n_t - 1) else "sse_directed_loop_sampling",
                    completed_units=ti + 1,
                    total_units=n_t,
                    temp_index=ti,
                    state_label="done",
                    u_per_site_meV=float(u_out[ti]),
                    c_J_mol_K=float(cv_out[ti]),
                    chi_iso_emu_mol=float(chi_out[ti]),
                    sample_count=nb,
                    backend=backend,
                )

    if lat.question:
        warnings.warn(lat.question, UserWarning, stacklevel=2)
    why = ""
    if lat.num_periodic_axes and not lat.steps_known:
        why = "bonds of different signs (or with a DM exchange) join the same two sites in different ways around this small cluster. Take a larger one."
    elif math.isnan(lat.area_2d) and not lat.num_periodic_axes:
        why = (
            "bonds seem to join its ends, and its periods are not known. Make the lattice with CrystalSpinGraph.from_unit_cell, or give its periods as "
            "metadata['periodic_vectors'] (an empty list: free ends)."
        )
    if why:
        for values in (rho_2d, rho_2d_err, rho_axes, rho_axes_err):
            values[:] = float("nan")
        warnings.warn(f"The spin stiffness of this lattice is not known (NaN): {why}", UserWarning, stacklevel=2)
    bkt_thresh = (2.0 / math.pi) * (KB_MEV_PER_K * temps)
    return SSEQMCResult(
        temperatures_K=temps.copy(),
        internal_energy_per_site_meV=u_out,
        internal_energy_err_meV=u_err,
        specific_heat_J_per_mol_K=cv_out,
        specific_heat_err_J_per_mol_K=cv_err,
        magnetization_per_site_muB=m_out,
        magnetization_err_muB=m_err,
        chi_parallel_emu_per_mol=chi_out,
        chi_parallel_err_emu_per_mol=chi_err,
        staggered_structure_factor_zz=st_eq,
        staggered_structure_factor_err=st_eq_err,
        staggered_susceptibility_zz_per_meV=st_chi,
        staggered_susceptibility_err_per_meV=st_chi_err,
        spin_stiffness_2d_meV=rho_2d,
        spin_stiffness_2d_err_meV=rho_2d_err,
        spin_stiffness_over_bkt_threshold=rho_2d / np.maximum(1.0e-15, bkt_thresh),
        spin_stiffness_axes_per_site_meV=rho_axes,
        spin_stiffness_axes_err_meV=rho_axes_err,
        mean_expansion_order=mean_n_out,
        cutoff_L=cut_out,
        mean_bounce_rate=bounce_out,
        q_vectors=q_3d,
        equal_time_sq_zz=sq_eq_out,
        equal_time_sq_zz_err=sq_eq_err,
        matsubara_omegas_meV=wm_out,
        chi_zz_matsubara=chi_iw_out,
        chi_zz_matsubara_err=chi_iw_err,
        f_sum_c2_zz=c2_out,
        num_sites=lat.num_sites,
        num_bonds=lat.num_bonds,
        quantization_axis=lat.quantization_axis.copy(),
        sign_audit=lat.sign_audit.to_dict(),
        backend_used=backend,
        elapsed_s=time.perf_counter() - t0,
        transverse_staggered_susceptibility_per_meV=p_st_chi,
        transverse_staggered_susceptibility_err_per_meV=p_st_chi_err,
        transverse_uniform_susceptibility_per_meV=p_un_chi,
        transverse_uniform_susceptibility_err_per_meV=p_un_chi_err,
        chi_perp_static_q=chi_pq_out,
        chi_perp_static_q_err=chi_pq_err,
        _complete_mesh=complete_mesh,
        _sites_alike=alike,
    )


def continue_sse_dynamical_structure_factor(
    sse_result: SSEQMCResult,
    *,
    temp_index: int = 0,
    omegas_meV: Sequence[float] | np.ndarray | None = None,
    method: str = "maxent",
    nmr_isotope: str | None = None,
    hyperfine_bonds: Sequence[Tuple[Sequence[float], np.ndarray | float]] | None = None,
    field_direction: Sequence[float] | None = None,
    sample_g_factor: float = 2.0,
) -> SSEDynamicalContinuationResult:
    """
    Analytically continues the SSE Matsubara susceptibility `chi^{zz}(q, i*Omega_m)` at `temp_index`
    via Bryan SVD `MaxEnt` (`method="maxent"`), 80-digit `Nevanlinna` (`method="nevanlinna"`), or
    80-digit Thiele `Padé` (`method="pade"`), reconstructing causal real-frequency `chi''_{zz}(q, w)`,
    KMS-exact `S^{zz}(q, w; T)`, and optional `q`-filtered Moriya NMR `1 / T_1(T)`.

    `1 / T_1` is a mean over the wave vectors of the run. It is the rate of a nucleus only if they are a complete mesh of the cluster (for a ring
    of N sites all of its N wave vectors, with both signs), and with `hyperfine_bonds` to several sites only if all sites of the cluster are
    alike (one in each unit cell). Where this is known not to be so a warning says it.
    """
    t0 = time.perf_counter()
    if (
        sse_result.chi_zz_matsubara is None
        or sse_result.matsubara_omegas_meV is None
        or sse_result.q_vectors is None
        or sse_result.f_sum_c2_zz is None
    ):
        raise ValueError(
            "sse_result has no Matsubara susceptibility data; run `run_sse_thermodynamics(..., q_vectors=..., n_matsubara=16)` first."
        )

    ti = int(temp_index)
    t_K = float(sse_result.temperatures_K[ti])
    beta = 1.0 / (KB_MEV_PER_K * t_K)
    wm = np.asarray(sse_result.matsubara_omegas_meV[ti], dtype=np.float64)
    chi_iw = np.asarray(sse_result.chi_zz_matsubara[ti], dtype=np.float64)
    chi_err = (
        None
        if sse_result.chi_zz_matsubara_err is None
        else np.asarray(sse_result.chi_zz_matsubara_err[ti], dtype=np.float64)
    )
    c2_tgt = np.asarray(sse_result.f_sum_c2_zz[ti], dtype=np.float64)
    q_vecs = np.asarray(sse_result.q_vectors, dtype=np.float64)
    n_q = int(q_vecs.shape[0])

    max_c2_scale = float(np.max(np.sqrt(np.maximum(0.0, c2_tgt) / np.maximum(1.0e-30, chi_iw[:, 0]))))
    w_lim_default = max(3.2 * max_c2_scale, 4.0 * KB_MEV_PER_K * t_K)
    if w_lim_default <= 0.0:
        w_lim_default = 1.0
    if omegas_meV is None:
        w_real = np.linspace(-w_lim_default, +w_lim_default, 241, dtype=np.float64)
    else:
        w_real = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
    n_w = int(w_real.size)
    w_max_abs = float(np.max(np.abs(w_real))) if n_w > 0 else w_lim_default
    w_calc_lim = max(w_lim_default, w_max_abs)
    is_sym_grid = (
        n_w >= 3
        and float(np.max(np.abs(w_real + w_real[::-1]))) <= 1.0e-9 * max(1.0e-30, w_max_abs)
        and w_max_abs >= 0.99 * w_lim_default
        and float(np.min(np.abs(w_real))) <= 1.0e-9 * max(1.0e-30, w_max_abs)
    )
    if is_sym_grid:
        w_calc = w_real
        use_interp = False
    else:
        dw_def = w_lim_default / 120.0
        n_half = int(np.clip(math.ceil(w_calc_lim / max(dw_def, 1.0e-15 * max(1.0, w_calc_lim))), 120, 480))
        w_calc = np.linspace(-w_calc_lim, +w_calc_lim, 2 * n_half + 1, dtype=np.float64)
        use_interp = True
    i0_calc = int(np.argmin(np.abs(w_calc)))

    sqw_out = np.zeros((n_q, n_w), dtype=np.float64)
    chi_im_out = np.zeros((n_q, n_w), dtype=np.float64)
    b_rel_out = np.zeros((n_q, n_w), dtype=np.float64)
    s_w0_internal = np.zeros(n_q, dtype=np.float64)
    st_tgt = chi_iw[:, 0].copy()
    st_meas = np.zeros(n_q, dtype=np.float64)
    c2_meas = np.zeros(n_q, dtype=np.float64)
    # Positivity is audited on the RAW continuation output, before the `max(0, B)` used in the FDT below.
    raw_min_rel = 0.0

    m_str = str(method).strip().lower()
    for iq in range(n_q):
        c0_q = float(chi_iw[iq, 0])
        if c0_q <= 1.0e-30 or float(c2_tgt[iq]) <= 1.0e-30:
            # Conserved q = 0 mode (`[H, S^z_{q=0}] == 0 => C_2(0) == 0`): purely elastic Curie delta peak `2*pi * (c0 / beta) * delta(w)`
            st_meas[iq] = max(0.0, c0_q)
            continue

        def_w = max(1.0e-12, math.sqrt(max(0.0, float(c2_tgt[iq])) / max(1.0e-30, c0_q)))
        sig_q: Any = None
        if chi_err is not None:
            sig_vec = np.maximum(1.0e-4 * c0_q, chi_err[iq])
            sig_q = sig_vec if m_str == "maxent" else float(np.median(sig_vec))

        if m_str == "maxent":
            res_q = continue_maxent(
                wm,
                chi_iw[iq].astype(np.complex128),
                w_calc,
                statistics="bosonic",
                sigma_err=sig_q,
                norm_m0=c0_q,
                default_width_meV=def_w,
            )
        else:
            res_q = continue_matsubara(
                wm,
                chi_iw[iq].astype(np.complex128),
                w_calc,
                method=m_str,
                statistics="bosonic",
                sigma_err=None if isinstance(sig_q, np.ndarray) else sig_q,
                norm_m0=c0_q,
            )

        assert res_q.bosonic_relaxation_density is not None
        b_q_full = np.asarray(res_q.bosonic_relaxation_density, dtype=np.float64)
        chi_im_full = np.asarray(res_q.spectral_density, dtype=np.float64)
        # Exact w -> 0 limit S(q, 0) = (2 * pi / beta) * B(q, 0) from internal full-width grid
        s_w0_internal[iq] = (2.0 * math.pi * max(0.0, float(b_q_full[i0_calc]))) / max(1.0e-30, beta)
        if use_interp:
            b_q = np.interp(w_real, w_calc, b_q_full)
            chi_im_out[iq] = np.interp(w_real, w_calc, chi_im_full)
        else:
            b_q = b_q_full
            chi_im_out[iq] = chi_im_full
        b_rel_out[iq] = b_q
        raw_min_q = float(res_q.causality_audit.get("spectral_min_value", float(np.min(b_q_full))))
        raw_min_rel = min(raw_min_rel, raw_min_q / max(1.0e-300, float(np.max(np.abs(b_q_full)))))
        st_meas[iq] = float(res_q.zero_moment_measured)
        c2_meas[iq] = float(res_q.second_moment_measured)

        # Overflow-free KMS Fluctuation-Dissipation transform `S^{zz}(q, w; T) = 2 * pi * w * B(q, w) / (1 - exp(-beta * w))`:
        for iw, wv in enumerate(w_real):
            bw = max(0.0, float(b_q[iw]))
            if wv >= 0.0:
                denom = max(1.0e-30, beta * _expm1c_neg_pos_arg(beta * float(wv)))
                sqw_out[iq, iw] = (2.0 * math.pi * bw) / denom
            else:
                aw = abs(float(wv))
                denom = max(1.0e-30, beta * _expm1c_neg_pos_arg(beta * aw))
                s_pos = (2.0 * math.pi * bw) / denom
                sqw_out[iq, iw] = math.exp(-min(700.0, beta * aw)) * s_pos

    inv_t1: float | None = None
    inv_t1_T: float | None = None
    inv_t1_note: str | None = None
    if nmr_isotope is not None:
        from .thermo_dynamics import _bonds_to_several_sites

        iso = get_nuclear_isotope(str(nmr_isotope))
        hf_b = [((0.0, 0.0, 0.0), 1.0)] if hyperfine_bonds is None else [
            (np.pad(end, (0, max(0, 3 - end.size))), a) for end, a in ((np.ravel(np.asarray(x, dtype=np.float64)), a) for x, a in hyperfine_bonds)
        ]
        f_dir = (0.0, 0.0, 1.0) if field_direction is None else field_direction
        f_vec = np.asarray(f_dir, dtype=np.float64).reshape(3)
        f_hat = f_vec / max(1.0e-15, float(np.linalg.norm(f_vec)))
        n_vec = np.asarray(sse_result.quantization_axis, dtype=np.float64).reshape(3)
        n_hat_q = n_vec / max(1.0e-15, float(np.linalg.norm(n_vec)))
        is_su2_flag = bool(sse_result.sign_audit.get("is_su2_isotropic", False))
        p_perp_f = np.eye(3, dtype=np.float64) - np.outer(f_hat, f_hat)
        p_perp_n = np.eye(3, dtype=np.float64) - np.outer(n_hat_q, n_hat_q)
        transverse_leak = 0.0
        if not is_su2_flag:
            for _r_hf, a_val in hf_b:
                a_mat = (
                    float(a_val) * np.eye(3, dtype=np.float64)
                    if np.ndim(a_val) == 0
                    else np.asarray(a_val, dtype=np.float64).reshape(3, 3)
                )
                a_nrm = float(np.linalg.norm(a_mat))
                if a_nrm > 1.0e-30:
                    transverse_leak = max(
                        transverse_leak,
                        float(np.linalg.norm(p_perp_f @ a_mat @ p_perp_n)) / a_nrm,
                    )
        if not is_su2_flag and transverse_leak > 1.0e-8:
            inv_t1_note = (
                "1/T1 not computed: the model is not SU(2) isotropic, and the hyperfine coupling mixes "
                "transverse electron spin fluctuations (unmeasured by longitudinal SSE S^{nn}(q, w))."
            )
        else:
            s_w0 = s_w0_internal  # `(N_q,)` bare spin structure factor `<S^n S^n>(q, w -> 0)` [meV^-1] from internal w=0 grid
            if is_su2_flag:
                s_ten = np.einsum("q,ab->qab", s_w0, np.eye(3, dtype=np.float64))
            else:
                s_ten = np.einsum("q,a,b->qab", s_w0, n_hat_q, n_hat_q)
            m_res = moriya_t1_form_factor_rate(
                q_vecs,
                s_ten,
                hf_b,
                gamma_MHz_per_T=float(iso.gamma_MHz_per_T),
                field_direction=f_dir,
                sqw_is_magnetic_moment_meV_inv=False,
                sample_g_factor=float(sample_g_factor),
            )
            inv_t1 = float(m_res["nmr_inv_t1_s_inv"])
            inv_t1_T = inv_t1 / t_K
            notes: List[str] = []
            if getattr(sse_result, "_complete_mesh", None) is False:
                notes.append(
                    f"1/T1 is the mean over the {n_q} wave vectors of this run, which are not a complete mesh of its {sse_result.num_sites} sites. "
                    "Correlations between different sites enter it, and it is not the rate of a nucleus. Repeat run_sse_thermodynamics with all wave "
                    "vectors that fit the cluster, both q and -q."
                )
            if getattr(sse_result, "_sites_alike", None) is False and _bonds_to_several_sites(hf_b):
                notes.append(
                    "1/T1 of a nucleus with hyperfine_bonds to several sites comes from S(q), a mean over all sites of this cluster. They are not all "
                    "alike (several in one unit cell, free ends, removed sites or fields of single sites), and it is not the rate of a nucleus."
                )
            for text in notes:
                warnings.warn(text, UserWarning, stacklevel=2)
            inv_t1_note = " ".join(notes) or None

    active_mask = c2_tgt > 1.0e-12
    sr_rel = (
        float(np.max(np.abs(st_meas[active_mask] - st_tgt[active_mask]) / np.maximum(1.0e-12, st_tgt[active_mask])))
        if np.any(active_mask)
        else 0.0
    )
    c2_rel = (
        float(np.max(np.abs(c2_meas[active_mask] - c2_tgt[active_mask]) / np.maximum(1.0e-12, c2_tgt[active_mask])))
        if np.any(active_mask)
        else 0.0
    )
    audit_d: Dict[str, Any] = {
        "num_q_points": n_q,
        "inelastic_q_points": int(np.sum(active_mask)),
        # The static chi(q, 0) is passed to the continuation as its normalisation, so this residual only
        # says the constraint was honoured; the f-sum second moment below is NOT imposed and is the check.
        "max_static_sum_rule_rel_error": sr_rel,
        "static_sum_rule_imposed_as_constraint": True,
        "max_f_sum_c2_rel_error": c2_rel,
        "raw_min_relaxation_density_rel": raw_min_rel,
        "strictly_nonnegative_sqw": bool(raw_min_rel >= -1.0e-12),
    }
    if inv_t1_note is not None:
        audit_d["nmr_inv_t1_note"] = inv_t1_note
    return SSEDynamicalContinuationResult(
        temperature_K=t_K,
        method_used=m_str,
        q_vectors=q_vecs.copy(),
        omegas_meV=w_real.copy(),
        sqw_zz_per_meV=sqw_out,
        chi_imag_zz_per_meV=chi_im_out,
        relaxation_density=b_rel_out,
        static_chi_target=st_tgt,
        static_chi_measured=st_meas,
        f_sum_c2_target=c2_tgt.copy(),
        f_sum_c2_measured=c2_meas,
        nmr_isotope=nmr_isotope,
        nmr_inv_t1_s_inv=inv_t1,
        nmr_inv_t1_T_s_inv_K_inv=inv_t1_T,
        audit=audit_d,
        elapsed_s=time.perf_counter() - t0,
    )


@dataclass
class Quasi2DNeelTemperatureResult:
    """3D Néel / magnon-BEC ordering temperature `T_N` from 2D SSE QMC worm `chi_perp^{2D}(T)` + interlayer RPA."""

    neel_temperature_K: float
    neel_temperature_err_K: float
    bkt_temperature_2d_K: float
    j_perp_meV: float
    z_perp: int
    alpha_rpa: float
    chi_perp_critical_per_meV: float
    regime: str
    is_su2_isotropic: bool
    anchor_temperature_K: float
    max_measured_chi_perp_per_meV: float
    audit: Dict[str, Any]


def build_stacked_honeycomb_3d_graph(
    l1: int,
    l2: int,
    lz: int,
    *,
    J_xy: float = 1.0,
    J_z: float | None = None,
    J_perp_xy: float = 0.05,
    J_perp_z: float | None = None,
    bc: Sequence[str] | str = "periodic",
    B_field: Sequence[float] = (0.0, 0.0, 0.0),
    g_tensor: np.ndarray | None = None,
    label: str | None = None,
) -> Any:
    """
    Constructs a 3D AA-stacked spin-1/2 honeycomb `CrystalSpinGraph` (`N = 2 * l1 * l2 * lz` sites)
    with intralayer XXZ coupling `(J_xy, J_z)` and vertical interlayer coupling `(J_perp_xy, J_perp_z)`
    (`z_perp = 2` vertical neighbors per spin). For antiferromagnetic `J_perp_xy > 0` with periodic
    `c`-axis boundary conditions, pass an even `lz` (`2, 4, 6, ...`) so the 3D bipartite lattice
    is unfrustrated and 100% sign-problem-free in Directed-Loop SSE QMC.
    """
    from .lattice_graph import CrystalSpinGraph

    jxy = float(J_xy)
    jz = float(jxy if J_z is None else J_z)
    jpxy = float(J_perp_xy)
    jpz = float(jpxy if J_perp_z is None else J_perp_z)
    s3 = math.sqrt(3.0)
    j_in = np.diag([jxy, jxy, jz])
    j_out = np.diag([jpxy, jpxy, jpz])
    return CrystalSpinGraph.from_unit_cell(
        bravais_vectors=[[1.0, 0.0, 0.0], [0.5, 0.5 * s3, 0.0], [0.0, 0.0, 1.0]],
        sublattice_positions=[[0.0, 0.0, 0.0], [0.0, 1.0 / s3, 0.0]],
        unit_cell_bonds=[
            (0, 1, (0, 0, 0), j_in),
            (0, 1, (0, -1, 0), j_in),
            (0, 1, (1, -1, 0), j_in),
            (0, 0, (0, 0, 1), j_out),
            (1, 1, (0, 0, 1), j_out),
        ],
        shape=(int(l1), int(l2), int(lz)),
        bc=bc,
        B_field=B_field,
        g_tensor=g_tensor,
        optimize_1d_ordering=False,
        label=label or f"stacked_honeycomb_{int(l1)}x{int(l2)}x{int(lz)}",
    )


def _refuse_an_unknown_stiffness(values: np.ndarray, temperature: str, instead: str = "") -> None:
    """A stiffness that is not known (NaN) gives no temperature; compared with a number it would look like none at all."""
    if np.any(np.isnan(values)):
        raise ValueError(
            f"{temperature} follows from the spin stiffness, which is not known for this lattice (NaN; the run has told why). Repeat the run with "
            f"its periods in metadata['periodic_vectors'], or with a larger cluster{instead}."
        )


def estimate_3d_sse_winding_crossing(
    sse_small: SSEQMCResult,
    L_small: float,
    sse_large: SSEQMCResult,
    L_large: float,
    *,
    L_z_small: float | None = None,
    L_z_large: float | None = None,
    channel: str = "xy",
) -> Dict[str, Any]:
    """
    Extracts the 3D continuous Néel / magnon-BEC transition temperature `T_N` directly from the
    scale-invariant dimensionless Pollock-Ceperley winding-number variance `<W^2>(T, L)` crossing
    between two aspect-ratio-matched 3D SSE QMC runs (`L_small < L_large`).
    """
    ord_s = np.argsort(sse_small.temperatures_K)
    ord_l = np.argsort(sse_large.temperatures_K)
    t_s = sse_small.temperatures_K[ord_s]
    t_l = sse_large.temperatures_K[ord_l]
    if t_s.size != t_l.size or float(np.max(np.abs(t_s - t_l))) > 1.0e-9:
        raise ValueError("sse_small and sse_large must share the same temperature grid.")

    betas = 1.0 / (KB_MEV_PER_K * t_s)
    lzs = float(L_small if L_z_small is None else L_z_small)
    lzl = float(L_large if L_z_large is None else L_z_large)
    rs = sse_small.spin_stiffness_axes_per_site_meV[ord_s]
    rl = sse_large.spin_stiffness_axes_per_site_meV[ord_l]
    _refuse_an_unknown_stiffness(np.concatenate([rs, rl]), "The crossing of the winding numbers")
    rs_e = sse_small.spin_stiffness_axes_err_meV[ord_s]
    rl_e = sse_large.spin_stiffness_axes_err_meV[ord_l]

    ch = str(channel).strip().lower()
    w2_z_l = (betas * float(sse_large.num_sites) / (lzl * lzl)) * rl[:, 2]
    if ch == "z":
        w2_s = (betas * float(sse_small.num_sites) / (lzs * lzs)) * rs[:, 2]
        w2_l = w2_z_l
        w2_s_err = (betas * float(sse_small.num_sites) / (lzs * lzs)) * rs_e[:, 2]
        w2_l_err = (betas * float(sse_large.num_sites) / (lzl * lzl)) * rl_e[:, 2]
    else:
        w2_s = (betas * float(sse_small.num_sites) / (float(L_small) ** 2)) * (rs[:, 0] + rs[:, 1])
        w2_l = (betas * float(sse_large.num_sites) / (float(L_large) ** 2)) * (rl[:, 0] + rl[:, 1])
        w2_s_err = (betas * float(sse_small.num_sites) / (float(L_small) ** 2)) * np.hypot(rs_e[:, 0], rs_e[:, 1])
        w2_l_err = (betas * float(sse_large.num_sites) / (float(L_large) ** 2)) * np.hypot(rl_e[:, 0], rl_e[:, 1])

    # Guard against decoupled 2D layers masquerading as a 3D transition: a genuine 3D ordering
    # transition requires statistically nonzero stiffness along ALL 3 periodic axes!
    if any(bool(np.all(rl[:, ax] <= np.maximum(1.0e-12, 2.0 * rl_e[:, ax]))) for ax in range(3)):
        import warnings as _warnings
        _warnings.warn(
            "At least one periodic axis has spin stiffness statistically indistinguishable from zero; "
            "decoupled lower-dimensional layers do not exhibit a true 3D ordering transition.",
            UserWarning,
            stacklevel=2,
        )
        return {
            "temperatures_K": t_s.copy(),
            "w2_small": w2_s,
            "w2_small_err": w2_s_err,
            "w2_large": w2_l,
            "w2_large_err": w2_l_err,
            "neel_temperature_K": float("nan"),
            "neel_temperature_err_K": float("nan"),
            "crossed": False,
            "channel": ch,
        }

    diff = w2_l - w2_s
    tn_K = float("nan")
    tn_err_K = float("nan")
    crossed = False
    for i in range(t_s.size - 1):
        if diff[i] >= 0.0 and diff[i + 1] < 0.0:
            denom = max(1.0e-12, float(diff[i] - diff[i + 1]))
            frac = float(diff[i]) / denom
            dt = float(t_s[i + 1] - t_s[i])
            tn_K = float(t_s[i]) + frac * dt
            d_err = math.sqrt(
                float(w2_l_err[i] ** 2 + w2_s_err[i] ** 2) * ((1.0 - frac) ** 2)
                + float(w2_l_err[i + 1] ** 2 + w2_s_err[i + 1] ** 2) * (frac ** 2)
            )
            tn_err_K = dt * (d_err / denom)
            crossed = True
            break

    if not crossed:
        import warnings as _warnings
        _warnings.warn(
            f"3D winding-number crossing was not found within the simulated temperature grid "
            f"[{float(t_s[0]):.4g}, {float(t_s[-1]):.4g}] K; widen temperatures_K to bracket T_N.",
            UserWarning,
            stacklevel=2,
        )

    return {
        "temperatures_K": t_s.copy(),
        "w2_small": w2_s,
        "w2_small_err": w2_s_err,
        "w2_large": w2_l,
        "w2_large_err": w2_l_err,
        "neel_temperature_K": tn_K,
        "neel_temperature_err_K": tn_err_K,
        "crossed": crossed,
        "channel": ch,
    }


def _extract_thermodynamic_2d_bkt_K(
    temps: np.ndarray,
    rho_over_bkt: np.ndarray,
    chi_L: np.ndarray,
    is_su2: bool,
) -> float:
    """
    Extracts the 2D BKT vortex-binding temperature `T_BKT` [K]:
      - Identically `0.0 K` when `is_su2 == True` (Mermin-Wagner theorem for 2D isotropic SU(2)),
      - Linear interpolation of `rho_s / ((2/pi) k_B T) == 1.0` when crossed on `temps`,
      - Sub-grid superfluid tail estimate `T_0 * rho_over_bkt[0]` near `H_s` when `0.15 <= rho_over_bkt[0] < 1.0`
        and `chi_L` is still growing at `T_0` (`H < H_s`).
    """
    if is_su2:
        return 0.0
    for i in range(temps.size - 1):
        r0, r1 = float(rho_over_bkt[i]), float(rho_over_bkt[i + 1])
        if r0 >= 1.0 and r1 < 1.0:
            frac = (r0 - 1.0) / max(1.0e-12, r0 - r1)
            return float(temps[i] + frac * (temps[i + 1] - temps[i]))
    r_low = float(rho_over_bkt[0])
    if r_low >= 1.0:
        return float(temps[-1])
    if temps.size >= 2 and r_low >= 0.15 and float(chi_L[0]) > 1.08 * float(chi_L[1]):
        return float(temps[0]) * r_low
    return 0.0


def estimate_quasi2d_neel_temperature(
    sse_2d_large: SSEQMCResult,
    J_perp_meV: float,
    *,
    sse_2d_small: SSEQMCResult | None = None,
    z_perp: int = 2,
    alpha_rpa: float = 0.80,
    t_bkt_K: float | None = None,
    max_fsize_ratio: float = 1.70,
) -> Quasi2DNeelTemperatureResult:
    r"""
    Determines the 3D Néel / magnon-BEC ordering temperature `T_N(H)` of a weakly coupled layered
    quantum antiferromagnet from 2D Directed-Loop SSE QMC transverse staggered Kubo susceptibility
    `\chi_\perp^{\mathrm{2D}}(\mathbf{Q}_{\mathrm{AF}}, T, H)` via the Yasuda-Scalapino quasi-2D
    instability condition [D. J. Scalapino, Y. Imry & P. Pincus, *Phys. Rev. B* **11**, 2042 (1975);
    C. Yasuda *et al.*, *Phys. Rev. Lett.* **94**, 217201 (2005)]:

        \alpha_{\mathrm{RPA}} \, z_\perp |J_\perp| \, \chi_\perp^{\mathrm{2D}}(\infty, T_N, H) = 1.

    - When `\chi_{\mathrm{crit}} = 1 / (\alpha_{\mathrm{RPA}} z_\perp |J_\perp|)` is crossed within the
      finite-size-converged 2D QMC window (`\chi_\perp(L_{\mathrm{large}}) / \chi_\perp(L_{\mathrm{small}}) <= max_fsize_ratio`),
      `T_N` is obtained directly by log-linear interpolation of the measured QMC curve (`regime="direct_qmc_crossing"`).
    - For ultra-weak quasi-2D couplings (`J_\perp / J \sim 10^{-5} - 10^{-3}`, as in `\mathrm{YbCl_3}` where
      `\xi_{\mathrm{2D}}(T_N) \gg L`), seamlessly continues `\chi_\perp^{\mathrm{2D}}(\infty, T)` below the
      converged anchor temperature `T_{\mathrm{anchor}}` using the exact 2D asymptotic RG laws:
        * **2D `SU(2)` Heisenberg (`H = 0`)**: Chakravarty-Halperin-Nelson law
          `\chi_\perp(\infty, T) = C T \exp(4\pi \rho_s^{\mathrm{eff}} / k_B T)` (`T_{\mathrm{BKT}}(0) = 0`, `T_N(0) > 0`),
        * **2D `U(1)` XY / field-induced BKT (`0 < H < H_s`)**: Kosterlitz-Hikami-Tsuneto law
          `\ln \chi_\perp(\infty, T) = A + \frac{7}{4} b / \sqrt{T / T_{\mathrm{BKT}} - 1}` (`T_N(H) > T_{\mathrm{BKT}}(H)`),
        * **Gapped polarized paramagnet (`H \ge H_s`)**: `T_N = 0.0 K` (`regime="disordered_gapped_paramagnet"`).

    Caveats (empirical, not derived): the RG continuations use fallback constants without a cited source
    (CHN slope `4 pi * 0.043 / k_B` or `6.5 T_anchor`, Kosterlitz `b` clipped to `[0.35, 2.20]` with fallback
    `1.15`, anchor offset `1.06 T_BKT`, and the caller's `alpha_rpa`). In the BKT regime
    `neel_temperature_err_K = 0.12 |T_N - T_BKT| + 0.008 T_BKT` is a heuristic width, not a statistical
    error bar; only the `direct_qmc_crossing` regime propagates the QMC errors.
    """
    if sse_2d_large.transverse_staggered_susceptibility_per_meV.size == 0:
        raise ValueError("sse_2d_large lacks worm transverse susceptibility data.")

    order = np.argsort(sse_2d_large.temperatures_K)
    temps = np.asarray(sse_2d_large.temperatures_K[order], dtype=np.float64)
    chi_L = np.maximum(1.0e-12, np.asarray(sse_2d_large.transverse_staggered_susceptibility_per_meV[order], dtype=np.float64))
    chi_err = np.asarray(sse_2d_large.transverse_staggered_susceptibility_err_per_meV[order], dtype=np.float64)
    rho_bkt = np.asarray(sse_2d_large.spin_stiffness_over_bkt_threshold[order], dtype=np.float64)
    is_su2 = bool(sse_2d_large.sign_audit.get("is_su2_isotropic", False))
    if t_bkt_K is None and not is_su2:
        _refuse_an_unknown_stiffness(rho_bkt, "T_BKT", ", or give t_bkt_K")

    tbkt = (
        max(0.0, float(t_bkt_K))
        if t_bkt_K is not None
        else _extract_thermodynamic_2d_bkt_K(temps, rho_bkt, chi_L, is_su2)
    )

    jp = abs(float(J_perp_meV))
    zp = max(1, int(z_perp))
    alpha = float(alpha_rpa)
    if alpha <= 0.0:
        raise ValueError("alpha_rpa must be positive.")

    if jp <= 1.0e-18:
        import warnings as _warnings

        bkt_bracketed = False
        tbkt_err = 0.0
        if not is_su2:
            rho_err_ord = np.asarray(sse_2d_large.spin_stiffness_2d_err_meV[order], dtype=np.float64)
            bkt_thresh = (2.0 / math.pi) * KB_MEV_PER_K * temps
            r_err_bkt = rho_err_ord / np.maximum(1.0e-15, bkt_thresh)
            for i in range(temps.size - 1):
                r0, r1 = float(rho_bkt[i]), float(rho_bkt[i + 1])
                if r0 >= 1.0 and r1 < 1.0:
                    bkt_bracketed = True
                    denom = max(1.0e-12, r0 - r1)
                    frac = (r0 - 1.0) / denom
                    dt = float(temps[i + 1] - temps[i])
                    tbkt_err = dt * math.hypot((1.0 - frac) * float(r_err_bkt[i]), frac * float(r_err_bkt[i + 1])) / denom
                    break
            if not bkt_bracketed and t_bkt_K is None:
                _warnings.warn(
                    f"2D BKT stiffness crossing rho_s / ((2/pi) k_B T) == 1 lies outside the simulated "
                    f"temperature grid [{float(temps[0]):.4g}, {float(temps[-1]):.4g}] K.",
                    UserWarning,
                    stacklevel=2,
                )
                tbkt_err = math.nan
        return Quasi2DNeelTemperatureResult(
            neel_temperature_K=tbkt,
            neel_temperature_err_K=tbkt_err,
            bkt_temperature_2d_K=tbkt,
            j_perp_meV=0.0,
            z_perp=zp,
            alpha_rpa=alpha,
            chi_perp_critical_per_meV=math.inf,
            regime="strict_2d_limit",
            is_su2_isotropic=is_su2,
            anchor_temperature_K=float(temps[0]),
            max_measured_chi_perp_per_meV=float(np.max(chi_L)),
            audit={
                "note": "J_perp == 0 reduces to strict 2D BKT temperature (0 for SU(2)).",
                "bkt_crossing_bracketed": bool(bkt_bracketed or is_su2),
            },
        )

    chi_crit = 1.0 / (alpha * float(zp) * jp)

    if sse_2d_small is not None and sse_2d_small.transverse_staggered_susceptibility_per_meV.size > 0:
        ord_s = np.argsort(sse_2d_small.temperatures_K)
        chi_S = np.interp(
            temps,
            sse_2d_small.temperatures_K[ord_s],
            np.maximum(1.0e-12, sse_2d_small.transverse_staggered_susceptibility_per_meV[ord_s]),
        )
        r_chi = chi_L / np.maximum(1.0e-12, chi_S)
    else:
        r_chi = np.ones_like(temps)

    # Identify finite-size-converged indices `i >= idx_anchor` where `L_large` is free of box saturation
    conv_mask = (r_chi <= float(max_fsize_ratio)) & (temps > (1.06 * tbkt if tbkt > 0.0 else 0.0))
    conv_indices = np.nonzero(conv_mask)[0]
    if conv_indices.size == 0:
        idx_anchor = max(0, temps.size - 2)
    else:
        idx_anchor = int(conv_indices[0])
    t_anchor = float(temps[idx_anchor])
    chi_anchor = float(chi_L[idx_anchor])

    # Case 0: Even highest T on grid already exceeds chi_crit
    if chi_crit <= float(chi_L[-1]):
        import warnings as _warnings
        if temps.size >= 2 and chi_L[-2] > chi_L[-1]:
            sl = math.log(float(chi_L[-2] / chi_L[-1])) / max(1.0e-9, math.log(float(temps[-1] / temps[-2])))
            tn_hi = float(temps[-1]) * ((float(chi_L[-1]) / chi_crit) ** (1.0 / max(0.5, sl)))
        else:
            tn_hi = float(temps[-1])
        _warnings.warn(
            f"Critical susceptibility chi_crit={chi_crit:.4g} is already exceeded at the highest simulated "
            f"temperature T_max={float(temps[-1]):.4g} K (T_N lies above the temperature grid; widen temperatures_K).",
            UserWarning,
            stacklevel=2,
        )
        return Quasi2DNeelTemperatureResult(
            neel_temperature_K=float("nan"),
            neel_temperature_err_K=float("nan"),
            bkt_temperature_2d_K=tbkt,
            j_perp_meV=jp,
            z_perp=zp,
            alpha_rpa=alpha,
            chi_perp_critical_per_meV=chi_crit,
            regime="above_grid_extrapolation",
            is_su2_isotropic=is_su2,
            anchor_temperature_K=t_anchor,
            max_measured_chi_perp_per_meV=float(np.max(chi_L)),
            audit={"max_r_chi_at_anchor": float(r_chi[idx_anchor]), "extrapolated_T_N_K": tn_hi},
        )

    # Case 1: Direct crossing inside the converged QMC window `[idx_anchor .. n_T - 1]`!
    for i in range(idx_anchor, temps.size - 1):
        c0, c1 = float(chi_L[i]), float(chi_L[i + 1])
        if c0 >= chi_crit >= c1 and c0 > c1:
            lc0, lc1, lcc = math.log(c0), math.log(c1), math.log(chi_crit)
            lt0, lt1 = math.log(float(temps[i])), math.log(float(temps[i + 1]))
            frac = (lc0 - lcc) / max(1.0e-12, lc0 - lc1)
            tn = math.exp(lt0 + frac * (lt1 - lt0))
            rel_c_err = math.hypot((1.0 - frac) * float(chi_err[i]) / c0, frac * float(chi_err[i + 1]) / c1)
            dlt_dlc = abs(lt1 - lt0) / max(1.0e-12, lc0 - lc1)
            tn_err = tn * dlt_dlc * rel_c_err
            return Quasi2DNeelTemperatureResult(
                neel_temperature_K=tn,
                neel_temperature_err_K=tn_err,
                bkt_temperature_2d_K=tbkt,
                j_perp_meV=jp,
                z_perp=zp,
                alpha_rpa=alpha,
                chi_perp_critical_per_meV=chi_crit,
                regime="direct_qmc_crossing",
                is_su2_isotropic=is_su2,
                anchor_temperature_K=t_anchor,
                max_measured_chi_perp_per_meV=float(np.max(chi_L)),
                audit={"fsize_ratio_at_crossing": float(0.5 * (r_chi[i] + r_chi[i + 1]))},
            )

    # Case 2: Gapped quantum paramagnet (`H >= H_s`, `not is_su2`, `tbkt == 0`, finite correlation length)
    # Guard against easy-axis Ising antiferromagnets where transverse chi_perp is small/finite
    # but longitudinal staggered correlations grow strongly on cooling!
    if (not is_su2) and tbkt <= 0.0:
        szz_L = np.asarray(sse_2d_large.staggered_structure_factor_zz[order], dtype=np.float64)
        chizz_L = np.asarray(sse_2d_large.staggered_susceptibility_zz_per_meV[order], dtype=np.float64)
        ising_growing = (
            temps.size >= 2
            and float(szz_L[0]) > 1.25 * max(1.0e-12, float(szz_L[-1]))
            and float(chizz_L[0]) > 1.50 * max(1.0e-12, float(chizz_L[-1]))
        )
        ising_dominant = (
            float(np.max(chizz_L)) >= chi_crit
            or (
                float(np.max(szz_L)) > 0.5
                and float(np.max(chizz_L)) > 2.0 * max(1.0e-12, float(np.max(chi_L)))
            )
        )
        if ising_growing or ising_dominant:
            import warnings as _warnings
            _warnings.warn(
                "Longitudinal staggered S^z correlations grow on cooling (easy-axis Ising-like regime); "
                "transverse-only quasi-2D RPA cannot resolve the Ising ordering temperature T_N (returning NaN).",
                UserWarning,
                stacklevel=2,
            )
            return Quasi2DNeelTemperatureResult(
                neel_temperature_K=float("nan"),
                neel_temperature_err_K=float("nan"),
                bkt_temperature_2d_K=0.0,
                j_perp_meV=jp,
                z_perp=zp,
                alpha_rpa=alpha,
                chi_perp_critical_per_meV=chi_crit,
                regime="easy_axis_ising_ordering_unresolved",
                is_su2_isotropic=False,
                anchor_temperature_K=t_anchor,
                max_measured_chi_perp_per_meV=float(np.max(chi_L)),
                audit={
                    "szz_low_over_high": float(szz_L[0] / max(1.0e-12, float(szz_L[-1]))),
                    "chizz_low_over_high": float(chizz_L[0] / max(1.0e-12, float(chizz_L[-1]))),
                },
            )
        # Check if even the lowest-T susceptibility fails to reach chi_crit without BKT divergence
        max_chi = float(np.max(chi_L))
        if max_chi < chi_crit and float(r_chi[0]) <= float(max_fsize_ratio):
            return Quasi2DNeelTemperatureResult(
                neel_temperature_K=0.0,
                neel_temperature_err_K=0.0,
                bkt_temperature_2d_K=0.0,
                j_perp_meV=jp,
                z_perp=zp,
                alpha_rpa=alpha,
                chi_perp_critical_per_meV=chi_crit,
                regime="disordered_gapped_paramagnet",
                is_su2_isotropic=False,
                anchor_temperature_K=t_anchor,
                max_measured_chi_perp_per_meV=max_chi,
                audit={"low_T_fsize_ratio": float(r_chi[0])},
            )
        # Borderline H ~ H_s where chi_L crossed below idx_anchor without BKT stiffness
        for i in range(0, idx_anchor):
            c0, c1 = float(chi_L[i]), float(chi_L[i + 1])
            if c0 >= chi_crit >= c1 and c0 > c1:
                frac = (c0 - chi_crit) / max(1.0e-12, c0 - c1)
                tn = float(temps[i] + frac * (temps[i + 1] - temps[i]))
                return Quasi2DNeelTemperatureResult(
                    neel_temperature_K=tn,
                    neel_temperature_err_K=abs(float(temps[i + 1] - temps[i])) * 0.25,
                    bkt_temperature_2d_K=0.0,
                    j_perp_meV=jp,
                    z_perp=zp,
                    alpha_rpa=alpha,
                    chi_perp_critical_per_meV=chi_crit,
                    regime="direct_qmc_crossing_near_qcp",
                    is_su2_isotropic=False,
                    anchor_temperature_K=t_anchor,
                    max_measured_chi_perp_per_meV=max_chi,
                    audit={"low_T_fsize_ratio": float(r_chi[i])},
                )
        return Quasi2DNeelTemperatureResult(
            neel_temperature_K=0.0,
            neel_temperature_err_K=0.0,
            bkt_temperature_2d_K=0.0,
            j_perp_meV=jp,
            z_perp=zp,
            alpha_rpa=alpha,
            chi_perp_critical_per_meV=chi_crit,
            regime="disordered_gapped_paramagnet",
            is_su2_isotropic=False,
            anchor_temperature_K=t_anchor,
            max_measured_chi_perp_per_meV=max_chi,
            audit={"low_T_fsize_ratio": float(r_chi[0])},
        )

    # Case 3: 2D SU(2) Isotropic Heisenberg (`H = 0`, `tbkt == 0`) -> Chakravarty-Halperin-Nelson RG continuation
    #   `chi_perp(inf, T) = chi_anchor * (T / T_anchor) * exp(B_CHN * (1/T - 1/T_anchor))`
    if is_su2:
        fit_end = min(temps.size, idx_anchor + 4)
        if fit_end - idx_anchor >= 2:
            inv_t = 1.0 / temps[idx_anchor:fit_end]
            y_chn = np.log(chi_L[idx_anchor:fit_end] / temps[idx_anchor:fit_end])
            dx = inv_t - inv_t[0]
            dy = y_chn - y_chn[0]
            denom_b = float(np.dot(dx, dx))
            b_chn = float(np.dot(dx, dy) / denom_b) if denom_b > 1.0e-12 else (4.0 * math.pi * 0.043 / KB_MEV_PER_K)
        else:
            b_chn = 6.5 * t_anchor
        b_chn = max(0.5 * t_anchor, b_chn)

        # Solve `f(T) = ln(chi_anchor) + ln(T / T_anchor) + b_chn * (1/T - 1/T_anchor) == ln(chi_crit)` on `(0, T_anchor]`
        target_ln = math.log(chi_crit)
        lo, hi = 1.0e-5 * t_anchor, t_anchor
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            val = math.log(chi_anchor) + math.log(mid / t_anchor) + b_chn * (1.0 / mid - 1.0 / t_anchor)
            if val > target_ln:
                lo = mid
            else:
                hi = mid
        tn = 0.5 * (lo + hi)
        rel_anchor_err = float(chi_err[idx_anchor]) / max(1.0e-12, chi_anchor)
        tn_err = (tn * tn / max(1.0e-6, b_chn)) * max(rel_anchor_err, 0.04 * math.log(max(1.0, chi_crit / chi_anchor)))
        return Quasi2DNeelTemperatureResult(
            neel_temperature_K=tn,
            neel_temperature_err_K=tn_err,
            bkt_temperature_2d_K=0.0,
            j_perp_meV=jp,
            z_perp=zp,
            alpha_rpa=alpha,
            chi_perp_critical_per_meV=chi_crit,
            regime="chn_su2_rg_continuation",
            is_su2_isotropic=True,
            anchor_temperature_K=t_anchor,
            max_measured_chi_perp_per_meV=float(np.max(chi_L)),
            audit={"b_chn_K": b_chn, "anchor_chi_perp_per_meV": chi_anchor},
        )

    # Case 4: 2D U(1) XY / Field-Induced BKT (`0 < H < H_s`, `tbkt > 0`) -> Kosterlitz-Hikami-Tsuneto RG continuation
    #   `ln chi_perp(inf, T) = ln(chi_anchor) + (7/4) * b * (1 / sqrt(T/T_BKT - 1) - 1 / sqrt(T_anchor/T_BKT - 1))`
    t_eff_anchor = max(t_anchor, 1.06 * tbkt)
    chi_eff_anchor = float(np.interp(t_eff_anchor, temps, chi_L))
    x_anc = 1.0 / math.sqrt(max(1.0e-6, t_eff_anchor / tbkt - 1.0))

    # Fit Kosterlitz non-universal scale `b` across converged points in `(T_eff_anchor, max(2.6 * T_BKT, T_{anchor+2})]`
    t_fit_max = max(2.6 * tbkt, float(temps[min(temps.size - 1, idx_anchor + 2)]))
    fit_idx = [i for i in range(idx_anchor, temps.size) if tbkt * 1.06 <= float(temps[i]) <= t_fit_max]
    if len(fit_idx) >= 2:
        xs_k = np.array([1.0 / math.sqrt(float(temps[i]) / tbkt - 1.0) - x_anc for i in fit_idx], dtype=np.float64)
        ys_k = np.log(chi_L[fit_idx]) - math.log(chi_eff_anchor)
        den_k = float(np.dot(xs_k, xs_k))
        slope_k = float(np.dot(xs_k, ys_k) / den_k) if den_k > 1.0e-12 else (1.75 * 1.15)
        b_kt = float(np.clip(slope_k / 1.75, 0.35, 2.20))
    else:
        b_kt = 1.15

    rhs = math.log(max(1.0, chi_crit / chi_eff_anchor)) + 1.75 * b_kt * x_anc
    x_tn = rhs / max(1.0e-12, 1.75 * b_kt)
    tn = tbkt * (1.0 + 1.0 / max(1.0e-12, x_tn * x_tn))
    tn_err = abs(tn - tbkt) * 0.12 + 0.008 * tbkt  # heuristic width (see docstring), not a statistical error
    return Quasi2DNeelTemperatureResult(
        neel_temperature_K=tn,
        neel_temperature_err_K=tn_err,
        bkt_temperature_2d_K=tbkt,
        j_perp_meV=jp,
        z_perp=zp,
        alpha_rpa=alpha,
        chi_perp_critical_per_meV=chi_crit,
        regime="kosterlitz_bkt_rg_continuation",
        is_su2_isotropic=False,
        anchor_temperature_K=t_eff_anchor,
        max_measured_chi_perp_per_meV=float(np.max(chi_L)),
        audit={
            "b_kosterlitz": b_kt,
            "anchor_chi_perp_per_meV": chi_eff_anchor,
            "neel_temperature_err_is_heuristic": True,
        },
    )


@dataclass
class SSEThermodynamicCurveResult:
    """
    Thermodynamically consistent specific heat `C_mag(T) >= 0`, `C_mag(T)/T`, entropy `S_mag(T)`,
    and magnetocaloric slope `(dM/dT)_H` reconstructed jointly from SSE internal energy `u(T)`
    and expansion-order variance `Var(n)`.
    """

    temperatures_K: np.ndarray
    internal_energy_fit_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    specific_heat_over_T_J_per_mol_K2: np.ndarray
    entropy_J_per_mol_K: np.ndarray
    magnetization_fit_muB: np.ndarray
    dMdT_muB_per_K: np.ndarray
    sro_peak_T_K: float
    energy_chi2_per_dof: float
    high_t_sum_rules_enforced: bool
    entropy_err_J_per_mol_K: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))


@dataclass
class SSEThermodynamicMapResult:
    """2D `(T, H)` thermodynamic phase-map grids from sign-problem-free Directed-Loop SSE QMC."""

    num_sites: int
    temperatures_K: np.ndarray            # (N_T,)
    fields_T: np.ndarray                  # (N_H,)
    specific_heat_over_T_J_per_mol_K2: np.ndarray  # (N_T, N_H)
    specific_heat_J_per_mol_K: np.ndarray          # (N_T, N_H)
    entropy_J_per_mol_K: np.ndarray                # (N_T, N_H)
    dMdT_muB_per_K: np.ndarray                     # (N_T, N_H)
    magnetization_muB_per_ion: np.ndarray          # (N_T, N_H)
    susceptibility_dMdH_muB_per_T: np.ndarray      # (N_T, N_H)
    sro_ridge_T_K: np.ndarray                      # (N_H,) peak of `C_mag(T, H) / T` vs `T`
    entropy_ridge_field_T: np.ndarray              # (N_T,) peak of `S_mag(T, H)` vs `H` (`(dM/dT)_H = 0`)
    maxwell_rms_residual_muB_per_K: float
    backend_used: str
    elapsed_s: float
    entropy_err_J_per_mol_K: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.float64)
    )  # (N_T, N_H)
    dSdH_maxwell_muB_per_K: np.ndarray | None = None  # (N_T, N_H) diagnostic `(N_A mu_B)^{-1} (dS/dH)_T`


def _nnls_lawson_hanson_partial_free(a_mat: np.ndarray, b_vec: np.ndarray, free_mask: np.ndarray) -> np.ndarray:
    """
    Exact Lawson-Hanson active-set solver for `min_x ||A x - b||_2^2` subject to `x[~free_mask] >= 0`
    (`x[free_mask]` unconstrained).
    """
    n = int(a_mat.shape[1])
    passive = np.asarray(free_mask, dtype=bool).copy()
    x = np.zeros(n, dtype=np.float64)
    ata = a_mat.T @ a_mat
    atb = a_mat.T @ b_vec
    reg_eye = 1.0e-13 * np.eye(n, dtype=np.float64)

    for _ in range(8 * n):
        s = np.zeros(n, dtype=np.float64)
        idx = np.where(passive)[0]
        if idx.size > 0:
            s[idx] = np.linalg.solve((ata + reg_eye)[np.ix_(idx, idx)], atb[idx])
        for _inner in range(4 * n):
            viol = (~free_mask) & passive & (s <= 0.0)
            if not np.any(viol):
                break
            denom = np.maximum(1.0e-30, x[viol] - s[viol])
            alpha = float(np.min(x[viol] / denom))
            alpha = max(0.0, min(1.0, alpha))
            x = x + alpha * (s - x)
            passive[(~free_mask) & (x <= 1.0e-13)] = False
            s = np.zeros(n, dtype=np.float64)
            idx = np.where(passive)[0]
            if idx.size > 0:
                s[idx] = np.linalg.solve((ata + reg_eye)[np.ix_(idx, idx)], atb[idx])
        x = s
        x[~free_mask] = np.maximum(0.0, x[~free_mask])
        w_dual = atb - ata @ x
        cand = (~passive) & (~free_mask)
        if not np.any(cand):
            break
        cand_idx = np.where(cand)[0]
        best_pos = int(np.argmax(w_dual[cand_idx]))
        if float(w_dual[cand_idx[best_pos]]) <= 1.0e-10:
            break
        passive[cand_idx[best_pos]] = True
    return x


def reconstruct_sse_thermodynamic_curves(
    sse_res: SSEQMCResult,
    *,
    n_sweeps_hint: int = 4800,
    reg_cot: float = 0.25,
    enforce_spin_half_sum_rules: bool = True,
    zero_field_time_reversal: bool = False,
    min_sum_rule_temperature_K: float | None = None,
) -> SSEThermodynamicCurveResult:
    r"""
    Jointly reconstructs thermodynamically consistent `C_{\mathrm{mag}}(T) / T \ge 0`,
    `C_{\mathrm{mag}}(T) = T \gamma(T)`, `S_{\mathrm{mag}}(T) = S(T_{\min}) + \int_{T_{\min}}^T \gamma(T')\,\mathrm{d}T'`,
    and `(\partial M / \partial T)_H` from an `SSEQMCResult`.

    Eliminates low-temperature SSE Poisson expansion-order variance noise (`\sigma_C \propto \sqrt{2\bar{n}^2 + \bar{n}} \propto T^{-1}`)
    by combining inverse-variance-weighted internal energy `u(T_i) \pm \sigma_{u,i}` and fluctuation
    `C_v(T_i) \pm \sigma_{C,i}` with exact piecewise-linear quadrature of `\gamma(T) = C(T)/T \ge 0`,
    an explicit non-negative low-temperature entropy offset `S(T_{\min}) \ge 0`, and, when high-temperature
    anchors reach `T_{\max} \ge 2.5 J / k_B`, the exact traceless spin-`1/2` sum rules `U(\infty) = 0`
    and `S(\infty) = R \ln 2`.
    """
    order = np.argsort(np.asarray(sse_res.temperatures_K, dtype=np.float64))
    t_arr = np.asarray(sse_res.temperatures_K, dtype=np.float64)[order]
    m_pts = int(t_arr.size)
    if m_pts < 3:
        raise ValueError("reconstruct_sse_thermodynamic_curves requires at least 3 temperatures.")

    mev_to_j_mol = R_GAS_J_PER_MOL_K / KB_MEV_PER_K
    u_j = np.asarray(sse_res.internal_energy_per_site_meV, dtype=np.float64)[order] * mev_to_j_mol
    u_scale_j = max(1.0e-6, float(np.max(np.abs(u_j))))
    su_j = np.maximum(
        1.0e-4 * u_scale_j,
        np.asarray(sse_res.internal_energy_err_meV, dtype=np.float64)[order] * mev_to_j_mol,
    )

    n_eff = max(1.0, float(n_sweeps_hint) / 8.0)
    n_mean = np.maximum(1.0, np.asarray(sse_res.mean_expansion_order, dtype=np.float64)[order])
    sc_pois = (
        R_GAS_J_PER_MOL_K
        * np.sqrt(2.0 * n_mean * n_mean + n_mean)
        / (max(1.0, float(sse_res.num_sites)) * math.sqrt(n_eff))
    )
    c_obs = np.asarray(sse_res.specific_heat_J_per_mol_K, dtype=np.float64)[order]
    sc_j = np.maximum(sc_pois, np.asarray(sse_res.specific_heat_err_J_per_mol_K, dtype=np.float64)[order])

    # Unknown vector: `x = [U(T_0), S(T_0) >= 0, gamma_0 >= 0, ..., gamma_{M-1} >= 0]` (length `M + 2`).
    # Quadrature matrices integrate strictly from `T_0` to `T_i` so missing low-T entropy `S(T_0)`
    # is never artificially dumped into `C(T_0)`.
    w_u = np.zeros((m_pts, m_pts), dtype=np.float64)
    w_s = np.zeros((m_pts, m_pts), dtype=np.float64)
    for i in range(m_pts):
        for k in range(1, i + 1):
            dt = float(t_arr[k] - t_arr[k - 1])
            w_u[i, k - 1] += (dt / 6.0) * (2.0 * float(t_arr[k - 1]) + float(t_arr[k]))
            w_u[i, k] += (dt / 6.0) * (float(t_arr[k - 1]) + 2.0 * float(t_arr[k]))
            w_s[i, k - 1] += 0.5 * dt
            w_s[i, k] += 0.5 * dt

    rows_a: List[np.ndarray] = []
    rows_b: List[float] = []
    for i in range(m_pts):
        r = np.zeros(m_pts + 2, dtype=np.float64)
        r[0] = 1.0 / float(su_j[i])
        r[2:] = w_u[i] / float(su_j[i])
        rows_a.append(r)
        rows_b.append(float(u_j[i] / su_j[i]))

    for i in range(m_pts):
        r = np.zeros(m_pts + 2, dtype=np.float64)
        r[2 + i] = float(t_arr[i] / sc_j[i])
        rows_a.append(r)
        rows_b.append(float(c_obs[i] / sc_j[i]))

    j_scale_meV = max(
        float(sse_res.sign_audit.get("exchange_scale_meV", 0.0)),
        2.0 * float(np.max(np.abs(sse_res.internal_energy_per_site_meV))),
    )
    t_j_K = max(1.0e-6, j_scale_meV / KB_MEV_PER_K)
    t_sum_rule_min = (
        2.5 * t_j_K
        if min_sum_rule_temperature_K is None
        else max(float(min_sum_rule_temperature_K), 2.5 * t_j_K)
    )
    use_sum_rules = bool(enforce_spin_half_sum_rules and float(t_arr[-1]) >= t_sum_rule_min)
    if use_sum_rules:
        # High-T asymptotic `C(T) = c_2 / T^2 => \gamma(T) = \gamma_{M-1} (T_{M-1} / T)^3`
        r_uinf = np.zeros(m_pts + 2, dtype=np.float64)
        r_uinf[0] = 1.0
        r_uinf[2:] = w_u[-1]
        r_uinf[-1] += float(t_arr[-1] ** 2)
        uinf_sig = max(0.02, 0.002 * u_scale_j)
        rows_a.append(r_uinf / uinf_sig)
        rows_b.append(0.0)

        r_sinf = np.zeros(m_pts + 2, dtype=np.float64)
        r_sinf[1] = 1.0
        r_sinf[2:] = w_s[-1]
        r_sinf[-1] += 0.5 * float(t_arr[-1])
        rows_a.append(r_sinf / 0.01)
        rows_b.append((R_GAS_J_PER_MOL_K * math.log(2.0)) / 0.01)
    else:
        # Weak prior pinning `S(T_0) ~ 0.5 * T_0 * gamma_0` when high-T sum rule is unavailable;
        # missing low-T entropy uncertainty is explicitly added to `entropy_err_J_per_mol_K` + warning below.
        r_s0 = np.zeros(m_pts + 2, dtype=np.float64)
        r_s0[1] = 1.0
        r_s0[2] = -0.5 * float(t_arr[0])
        rows_a.append(r_s0 / 0.1)
        rows_b.append(0.0)

    t_smooth_max = 1.5 * t_j_K
    rows_a_curv: List[np.ndarray] = []
    for i in range(1, m_pts - 1):
        dt1 = float(t_arr[i] - t_arr[i - 1])
        dt2 = float(t_arr[i + 1] - t_arr[i])
        if float(t_arr[i + 1]) <= t_smooth_max:
            dtm = 0.5 * (dt1 + dt2)
            # Scale curvature penalty with `t_j_K` so dimensionless smoothing is independent of `J`
            w_unit = math.sqrt(dtm) * (t_j_K ** 1.5)
            r = np.zeros(m_pts + 2, dtype=np.float64)
            r[2 + i - 1] = w_unit / (dt1 * dtm)
            r[2 + i] = -w_unit * (1.0 / dt1 + 1.0 / dt2) / dtm
            r[2 + i + 1] = w_unit / (dt2 * dtm)
            rows_a_curv.append(r)

    a_data = np.asarray(rows_a, dtype=np.float64)
    b_data = np.asarray(rows_b, dtype=np.float64)
    a_curv = np.asarray(rows_a_curv, dtype=np.float64) if rows_a_curv else np.zeros((0, m_pts + 2), dtype=np.float64)
    free_mask = np.zeros(m_pts + 2, dtype=bool)
    free_mask[0] = True
    w_s_full = np.hstack([np.ones((m_pts, 1), dtype=np.float64), w_s])

    def _solve_reg(reg_v: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        if reg_v > 0.0 and a_curv.shape[0] > 0:
            a_mat = np.vstack([a_data, float(reg_v) * a_curv])
            b_vec = np.concatenate([b_data, np.zeros(a_curv.shape[0], dtype=np.float64)])
        else:
            a_mat = a_data
            b_vec = b_data
        sol_v = _nnls_lawson_hanson_partial_free(a_mat, b_vec, free_mask)
        uf = float(sol_v[0]) + (w_u @ sol_v[2:])
        s_low = max(0.0, float(sol_v[1]))
        gf = np.maximum(0.0, sol_v[2:])
        sf = s_low + (w_s @ gf)
        c2 = float(np.mean(((uf - u_j) / su_j) ** 2))
        return sol_v, uf, gf, sf, c2, a_mat

    reg_req = max(0.0, float(reg_cot))
    reg_ref = min(1.0e-3, 0.05 * reg_req)
    _, _, _, s_ref, chi2_ref, _ = _solve_reg(reg_ref)

    reg_eff = reg_req
    sol, u_fit_j, gamma_fit, s_fit, chi2_u, a_eff = _solve_reg(reg_eff)
    while reg_eff > reg_ref * 1.5 and (
        chi2_u > max(1.0, chi2_ref + 0.25)
        or (chi2_ref < 0.05 and float(np.max(np.abs(s_fit - s_ref))) > 0.015)
    ):
        reg_eff *= 0.5
        sol, u_fit_j, gamma_fit, s_fit, chi2_u, a_eff = _solve_reg(reg_eff)

    c_fit = t_arr * gamma_fit
    # Propagate statistical covariance `(A^T A)^{-1}` (including `S(T_0)` offset) and regularization bias onto `S(T)`.
    # Symmetrically equilibrate columns to unit diagonal before `pinv` so mixed physical units (`u_0`, `S(T_0)`, `gamma_i`)
    # remain scale-invariant across arbitrary exchange energy scales `J`.
    ata_eff = a_eff.T @ a_eff
    diag_ata = np.diag(ata_eff)
    scale_inv = np.where(diag_ata > 0.0, 1.0 / np.sqrt(np.maximum(diag_ata, 1.0e-300)), 0.0)
    ata_scaled = (ata_eff * scale_inv[:, None]) * scale_inv[None, :]
    cov_scaled = np.linalg.pinv(ata_scaled, rcond=1.0e-10)
    cov_sol = (cov_scaled * scale_inv[:, None]) * scale_inv[None, :]
    cov_sg = cov_sol[1:, 1:]
    s_var_stat = np.maximum(0.0, np.einsum("ij,jk,ik->i", w_s_full, cov_sg, w_s_full)) * max(1.0, chi2_u)
    s_bias = np.abs(s_fit - s_ref)
    if not use_sum_rules:
        import warnings as _warnings
        s_inf_max = R_GAS_J_PER_MOL_K * math.log(2.0)
        s_miss_bound = max(0.5 * float(t_arr[0] * gamma_fit[0]), max(0.0, s_inf_max - float(s_fit[-1])))
        s_bias = np.hypot(s_bias, s_miss_bound)
        _warnings.warn(
            f"High-temperature sum-rule regime (T_max >= {t_sum_rule_min:.3g} K) was not reached "
            f"(T_max = {float(t_arr[-1]):.3g} K); low-T entropy offset S(T_min) is unconstrained "
            "and entropy_err_J_per_mol_K has been inflated accordingly.",
            UserWarning,
            stacklevel=2,
        )
    s_err = np.sqrt(s_var_stat + s_bias * s_bias)

    # Magnetization smoothing & `(dM/dT)_H`
    m_raw = np.asarray(sse_res.magnetization_per_site_muB, dtype=np.float64)[order]
    sm_raw = np.maximum(2.5e-4, np.asarray(sse_res.magnetization_err_muB, dtype=np.float64)[order])
    if zero_field_time_reversal:
        m_fit = np.zeros_like(t_arr)
        dmdt_fit = np.zeros_like(t_arr)
    else:
        d2 = np.zeros((max(0, m_pts - 2), m_pts), dtype=np.float64)
        for i in range(1, m_pts - 1):
            dt1 = float(t_arr[i] - t_arr[i - 1])
            dt2 = float(t_arr[i + 1] - t_arr[i])
            dtm = 0.5 * (dt1 + dt2)
            w_m = 0.0025 * math.sqrt(min(0.4, dtm))
            d2[i - 1, i - 1] = w_m / (dt1 * dtm)
            d2[i - 1, i] = -w_m * (1.0 / dt1 + 1.0 / dt2) / dtm
            d2[i - 1, i + 1] = w_m / (dt2 * dtm)
        w_inv = np.diag(1.0 / (sm_raw ** 2))
        m_fit = np.linalg.solve(w_inv + d2.T @ d2 + 1.0e-12 * np.eye(m_pts), w_inv @ m_raw)
        dmdt_fit = np.gradient(m_fit, t_arr)

    inv_order = np.argsort(order)
    low_mask = t_arr <= t_smooth_max
    t_sub = t_arr[low_mask] if np.any(low_mask) else t_arr
    g_sub = gamma_fit[low_mask] if np.any(low_mask) else gamma_fit
    sro_pk = float(t_sub[int(np.argmax(g_sub))])

    return SSEThermodynamicCurveResult(
        temperatures_K=t_arr[inv_order],
        internal_energy_fit_meV=(u_fit_j / mev_to_j_mol)[inv_order],
        specific_heat_J_per_mol_K=c_fit[inv_order],
        specific_heat_over_T_J_per_mol_K2=gamma_fit[inv_order],
        entropy_J_per_mol_K=s_fit[inv_order],
        magnetization_fit_muB=m_fit[inv_order],
        dMdT_muB_per_K=dmdt_fit[inv_order],
        sro_peak_T_K=sro_pk,
        energy_chi2_per_dof=chi2_u,
        high_t_sum_rules_enforced=use_sum_rules,
        entropy_err_J_per_mol_K=s_err[inv_order],
    )


def scan_sse_thermodynamic_map(
    spec: SpinModelSpec | Mapping[str, Any],
    temperatures_K: Sequence[float] | np.ndarray,
    fields_T: Sequence[float] | np.ndarray,
    *,
    field_direction: Sequence[float] = (1.0, 0.0, 0.0),
    energy_unit: str | None = None,
    g_tensor_override: np.ndarray | None = None,
    n_therm: int = 1200,
    n_sweeps: int = 4800,
    n_bins: int = 12,
    high_t_anchors_K: Sequence[float] = (
        1.65, 1.90, 2.20, 2.55, 3.00, 3.55, 4.25, 5.15, 6.30, 7.80, 9.80, 12.5, 16.5, 22.0, 32.0, 48.0
    ),
    reg_cot: float = 0.25,
    seed: int = 9100,
    use_cpp: bool = True,
) -> SSEThermodynamicMapResult:
    r"""
    Evaluates a sign-problem-free 2D `(T, H)` thermodynamic phase map (`C_{\mathrm{mag}}/T`,
    `S_{\mathrm{mag}}`, `(\partial M/\partial T)_H`, `M`, `\mathrm{d}M/\mathrm{d}H`) via
    Directed-Loop SSE QMC across `fields_T` and `temperatures_K`, automatically appending lightweight
    high-temperature anchors so exact `U(\infty) = 0` and `S(\infty) = R \ln 2` sum rules pin
    the entropy and specific heat across all fields.
    """
    t0 = time.perf_counter()
    t_disp = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    h_arr = np.asarray(fields_T, dtype=np.float64).reshape(-1)
    if t_disp.size < 3 or h_arr.size < 2:
        raise ValueError("scan_sse_thermodynamic_map requires >= 3 temperatures and >= 2 fields.")
    f_dir = np.asarray(field_direction, dtype=np.float64).reshape(3)
    f_norm = float(np.linalg.norm(f_dir))
    if f_norm <= 1.0e-14:
        raise ValueError("field_direction must be non-zero.")
    f_hat = f_dir / f_norm

    t_max_disp = float(np.max(t_disp))
    anchors = np.asarray([float(x) for x in high_t_anchors_K if float(x) > t_max_disp + 0.08], dtype=np.float64)
    t_full = np.concatenate([t_disp, anchors]) if anchors.size > 0 else t_disp.copy()
    n_disp = int(t_disp.size)
    n_h = int(h_arr.size)

    cot_map = np.zeros((n_disp, n_h), dtype=np.float64)
    c_map = np.zeros((n_disp, n_h), dtype=np.float64)
    s_map = np.zeros((n_disp, n_h), dtype=np.float64)
    s_err_map = np.zeros((n_disp, n_h), dtype=np.float64)
    dmdt_map = np.zeros((n_disp, n_h), dtype=np.float64)
    m_map = np.zeros((n_disp, n_h), dtype=np.float64)
    dmdh_map = np.zeros((n_disp, n_h), dtype=np.float64)
    sro_ridge = np.zeros(n_h, dtype=np.float64)

    emu_to_mub_per_t = float(MUB_MEV_PER_T / CHI_ION_MEV_TO_EMU_PER_MOL)
    backend_str = "python_numpy"
    n_sites_used = 0

    for ih, hv in enumerate(h_arr):
        h_vec = tuple(float(hv) * f_hat)
        res_h = run_sse_thermodynamics(
            spec,
            t_full,
            energy_unit=energy_unit,
            field_tesla=h_vec,
            field_direction=f_hat,
            g_tensor_override=g_tensor_override,
            n_therm=n_therm,
            n_sweeps=n_sweeps,
            n_bins=n_bins,
            seed=int(seed) + 79 * ih,
            use_cpp=use_cpp,
        )
        backend_str = res_h.backend_used
        n_sites_used = int(res_h.num_sites)
        rec = reconstruct_sse_thermodynamic_curves(
            res_h,
            n_sweeps_hint=n_sweeps,
            reg_cot=reg_cot,
            enforce_spin_half_sum_rules=True,
            zero_field_time_reversal=(abs(float(hv)) <= 1.0e-12),
        )
        cot_map[:, ih] = rec.specific_heat_over_T_J_per_mol_K2[:n_disp]
        c_map[:, ih] = rec.specific_heat_J_per_mol_K[:n_disp]
        s_map[:, ih] = rec.entropy_J_per_mol_K[:n_disp]
        s_err_map[:, ih] = rec.entropy_err_J_per_mol_K[:n_disp]
        dmdt_map[:, ih] = rec.dMdT_muB_per_K[:n_disp]
        m_map[:, ih] = rec.magnetization_fit_muB[:n_disp]
        dmdh_map[:, ih] = res_h.chi_parallel_emu_per_mol[:n_disp] * emu_to_mub_per_t
        sro_ridge[ih] = rec.sro_peak_T_K

    # Maxwell magnetocaloric diagnostic: compare direct `(dM/dT)_H` against `(N_A mu_B)^{-1} (dS/dH)_T`
    # without cross-field smoothing or overwriting direct point-by-point `(dM/dT)_H`!
    na_mub_j_per_mol_t = (R_GAS_J_PER_MOL_K / KB_MEV_PER_K) * MUB_MEV_PER_T
    dsdh_mub_per_k = np.gradient(s_map, h_arr, axis=1) / na_mub_j_per_mol_t
    dsdh_mub_per_k[:, np.abs(h_arr) <= 1.0e-12] = 0.0
    dmdt_map[:, np.abs(h_arr) <= 1.0e-12] = 0.0
    maxwell_rms = float(np.sqrt(np.mean((dmdt_map - dsdh_mub_per_k) ** 2)))

    # Entropy ridge `H_ridge(T) = argmax_H S_mag(T, H)` (with quadratic sub-grid interpolation)
    h_ridge = np.zeros(n_disp, dtype=np.float64)
    for it in range(n_disp):
        row_s = s_map[it]
        j_pk = int(np.argmax(row_s))
        if 0 < j_pk < n_h - 1:
            h_l, h_c, h_r = float(h_arr[j_pk - 1]), float(h_arr[j_pk]), float(h_arr[j_pk + 1])
            s_l, s_c, s_r = float(row_s[j_pk - 1]), float(row_s[j_pk]), float(row_s[j_pk + 1])
            # Fit quadratic through 3 non-uniform points
            d_l, d_r = h_l - h_c, h_r - h_c
            denom = d_l * d_r * (d_r - d_l)
            if abs(denom) > 1.0e-15:
                a_q = (d_r * (s_l - s_c) - d_l * (s_r - s_c)) / denom
                b_q = ((d_l * d_l) * (s_r - s_c) - (d_r * d_r) * (s_l - s_c)) / denom
                if a_q < -1.0e-12:
                    shift = float(np.clip(-0.5 * b_q / a_q, d_l, d_r))
                    h_ridge[it] = h_c + shift
                    continue
        h_ridge[it] = float(h_arr[j_pk])

    return SSEThermodynamicMapResult(
        num_sites=n_sites_used,
        temperatures_K=t_disp.copy(),
        fields_T=h_arr.copy(),
        specific_heat_over_T_J_per_mol_K2=cot_map,
        specific_heat_J_per_mol_K=c_map,
        entropy_J_per_mol_K=s_map,
        dMdT_muB_per_K=dmdt_map,
        magnetization_muB_per_ion=m_map,
        susceptibility_dMdH_muB_per_T=dmdh_map,
        sro_ridge_T_K=sro_ridge,
        entropy_ridge_field_T=h_ridge,
        maxwell_rms_residual_muB_per_K=maxwell_rms,
        backend_used=backend_str,
        elapsed_s=time.perf_counter() - t0,
        entropy_err_J_per_mol_K=s_err_map,
        dSdH_maxwell_muB_per_K=dsdh_mub_per_k,
    )
