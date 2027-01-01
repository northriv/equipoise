# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Effective-Model Asymptotic Limit Certificates & Inter-Cluster / Perturbative Residual Couplings
(`equipoise.effective_models`)
===============================================================================================

Completes the typed representation & downfolding hierarchy by strictly separating:
  - `StageKind.EXACT_UNITARY` (`UnitaryFrame` in `equipoise.frames`: isospectral unitary conjugation
    `H_eff = U^dag H U` with zero truncation error across the entire Hilbert space), from
  - `StageKind.SUBSPACE_PROJECTION` (`EffectiveModel`, `LimitCertificate`, and `ResidualCoupling`
    in this module: low-energy / strong-coupling subspace reductions `M_parent(lambda) -> M_eff`
    that carry an explicit **operator pullback dictionary** AND **measured small-cluster ED
    residuals** at both the physical operating point and across an asymptotic sequence `epsilon -> 0`).

Core Components:
----------------
1. **`EffectiveModel` & `LimitCertificate` (`LimitPointAudit`)**:
   - Certifies asymptotic convergence `M_parent(lambda) -> M_eff` as `epsilon(lambda) -> 0` with:
     * Exact analytical vacuum-shift subtraction (e.g., `-U_f / 2 - J_K^{SW} / 4` per unit cell
       for symmetric Periodic Anderson -> Kondo Lattice Schrieffer-Wolff reduction),
     * Measured small-cluster exact-diagonalization residuals on ground-state energy, low-energy
       excitation gap, pulled-back physical observables, and excluded-subspace leakage,
     * Log-log empirical power-law exponent verification against theoretical order `O(epsilon^p)`,
     * Three honest machine-checked verdicts:
       - `"certified_within_tol"`: asymptotic `O(epsilon^p)` convergence verified AND residuals at
         the operating point lie within `(energy_tol, observable_rel_tol, leakage_tol)`,
       - `"asymptotic_converging_but_large_finite_residual"`: `O(epsilon^p)` convergence verified
         as `epsilon -> 0`, **but** the requested finite operating point (e.g., `U_f = 12` or `48`
         under tight tolerance) still carries a non-negligible finite-parameter discrepancy,
       - `"breakdown_refused"`: subspace separation collapsed or asymptotic convergence failed
         (raises `ProjectionRefusalError` when `strict=True`).

2. **`ResidualCoupling` Engines**:
   - **`cluster_perturbation_susceptibility`** (Cluster Perturbation Theory / RPA Inter-Cluster
     Magnetic Dressing):
     Couples exact or MPS-solved cluster static (`chi_0(T)` in `emu/mol`) or dynamical
     (`chi_0(q, omega; T)` in `mu_B^2 / meV`) susceptibility tensors across inter-chain /
     inter-layer residual exchange bonds `{(delta_perp, J_perp [meV])}` via
         `chi_CPT(q, omega; T) = [I_3 + chi_0^{ion}(q, omega; T) J_tilde_inter(q)]^{-1} chi_0^{ion}(q, omega; T)`,
     where `J_tilde_inter(q) = (g^{-1})^T J_inter(q) g^{-1}` reproduces the exact Curie-Weiss
     scale `k_B Theta_CW = -(z_perp S(S+1) / 3) J_perp` (`J_perp > 0` antiferromagnetic) and audits
     the dimensionless Stoner/RPA ordering eigenvalue `lambda_max(T)` (refusing unphysical sub-`T_N`
     paramagnetic inversion in `strict=True` mode).
   - **`project_residual_perturbation`** (1st + 2nd-Order Takahashi / Schrieffer-Wolff Inter-Subspace
     Residual Perturbation + Dressed Observable Pullback):
     Given an unperturbed Hermitian reference `H_0` and residual coupling `V`, constructs `H_eff^{(1)}`,
     `H_eff^{(2)}`, and polar-orthonormalized 1st-order Schrieffer-Wolff dressed basis vectors `U_SW`
     for `O_eff^{(2)} = U_SW^dag O U_SW`, cross-checked against exact `(H_0 + V)` diagonalization.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .boson import BoseHubbardChain
from .downfolding import (
    build_octahedral_hopping_matrix,
    downfold_two_site_exchange,
)
from .kondo import KondoLatticeChain, PeriodicAndersonChain
from .multiplet_lattice import LocalMultipletExpansion
from .single_ion import (
    ProjectionRefusalError,
    SingleIonResult,
    StageKind,
    project_low_energy_multiplet,
    solve_single_ion,
)
from .thermo_dynamics import _project_hermitian_3x3_psd, _response_in_time
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    MEV_TO_K,
    read_observable,
)


# ============================================================================
# 1. Asymptotic Limit Audit Dataclasses (`LimitPointAudit`, `LimitCertificate`)
# ============================================================================


@dataclass(frozen=True)
class LimitPointAudit:
    """Measured parent-vs-effective exact-diagonalization residuals at a single control point."""

    control_value: float
    small_parameter_epsilon: float
    parent_energy_shifted: float
    effective_energy: float
    energy_abs_error: float
    energy_rel_error: float
    parent_gap: float
    effective_gap: float
    gap_abs_error: float
    observable_residuals: Dict[str, Dict[str, float]]
    max_observable_abs_error: float
    max_observable_rel_error: float
    subspace_leakage: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "control_value": float(self.control_value),
            "small_parameter_epsilon": float(self.small_parameter_epsilon),
            "parent_energy_shifted": float(self.parent_energy_shifted),
            "effective_energy": float(self.effective_energy),
            "energy_abs_error": float(self.energy_abs_error),
            "energy_rel_error": float(self.energy_rel_error),
            "parent_gap": float(self.parent_gap),
            "effective_gap": float(self.effective_gap),
            "gap_abs_error": float(self.gap_abs_error),
            "observable_residuals": {
                k: {sk: float(sv) for sk, sv in v.items()}
                for k, v in self.observable_residuals.items()
            },
            "max_observable_abs_error": float(self.max_observable_abs_error),
            "max_observable_rel_error": float(self.max_observable_rel_error),
            "subspace_leakage": float(self.subspace_leakage),
        }


@dataclass(frozen=True)
class LimitCertificate:
    """
    Machine-checked certificate for an asymptotic effective-model reduction
    `M_parent(lambda) -> M_eff` (`StageKind.SUBSPACE_PROJECTION`, `is_exact = False`).
    """

    stage_kind: StageKind
    is_exact: bool
    reduction_kind: str
    parent_description: str
    effective_description: str
    control_parameter_name: str
    small_parameter_formula: str
    theoretical_error_order: int
    empirical_energy_exponent: float
    empirical_observable_exponent: float
    monotone_residual_decay: bool
    operating_point: LimitPointAudit
    asymptotic_points: Tuple[LimitPointAudit, ...]
    operator_pullback_dictionary: Dict[str, Any]
    energy_tol: float
    observable_rel_tol: float
    leakage_tol: float
    verdict: str
    passed_asymptotic_convergence: bool
    passed_operating_tolerance: bool
    warnings: Tuple[str, ...]

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "stage_kind": self.stage_kind.value,
            "is_exact": bool(self.is_exact),
            "reduction_kind": self.reduction_kind,
            "parent_description": self.parent_description,
            "effective_description": self.effective_description,
            "control_parameter_name": self.control_parameter_name,
            "small_parameter_formula": self.small_parameter_formula,
            "theoretical_error_order": int(self.theoretical_error_order),
            "empirical_energy_exponent": (
                round(float(self.empirical_energy_exponent), 4)
                if math.isfinite(self.empirical_energy_exponent)
                else float(self.empirical_energy_exponent)
            ),
            "empirical_observable_exponent": (
                round(float(self.empirical_observable_exponent), 4)
                if math.isfinite(self.empirical_observable_exponent)
                else float(self.empirical_observable_exponent)
            ),
            "monotone_residual_decay": bool(self.monotone_residual_decay),
            "operating_point": self.operating_point.to_dict(),
            "asymptotic_points": [pt.to_dict() for pt in self.asymptotic_points],
            "operator_pullback_dictionary": dict(self.operator_pullback_dictionary),
            "energy_tol": float(self.energy_tol),
            "observable_rel_tol": float(self.observable_rel_tol),
            "leakage_tol": float(self.leakage_tol),
            "verdict": self.verdict,
            "passed_asymptotic_convergence": bool(self.passed_asymptotic_convergence),
            "passed_operating_tolerance": bool(self.passed_operating_tolerance),
            "warnings": list(self.warnings),
        }


def _estimate_power_law_exponent(
    eps_arr: np.ndarray,
    err_arr: np.ndarray,
    *,
    scale: float = 1.0,
) -> float:
    """Fits log(err) ~ p * log(eps) + c across the asymptotic tail, excluding floating-point roundoff floor."""
    order = np.argsort(eps_arr)  # ascending epsilon (deepest asymptotic points first!)
    ep_s = eps_arr[order]
    er_s = err_arr[order]
    floor = 1.0e-11 * max(float(scale), 1.0e-30)
    valid = (ep_s > 1.0e-14) & (er_s > floor)
    if int(np.sum(valid)) < 2:
        return float("inf")
    ep_v = ep_s[valid]
    er_v = er_s[valid]
    # Fit on the 3 smallest-epsilon valid points so non-asymptotic strong-coupling curvature doesn't bias p!
    k_use = min(3, ep_v.size)
    lx = np.log(ep_v[:k_use])
    ly = np.log(er_v[:k_use])
    var_x = float(np.sum((lx - np.mean(lx)) ** 2))
    if var_x <= 1.0e-15:
        return 0.0
    slope = float(np.sum((lx - np.mean(lx)) * (ly - np.mean(ly))) / var_x)
    return slope


def _build_observable_residual_map(
    obs_pairs: Mapping[str, Tuple[float, float]],
    *,
    rel_floor: float | Mapping[str, float] = 1.0e-2,
) -> Tuple[Dict[str, Dict[str, float]], float, float]:
    out: Dict[str, Dict[str, float]] = {}
    max_abs = 0.0
    max_rel = 0.0
    for name, (v_par, v_eff) in obs_pairs.items():
        ae = abs(float(v_par) - float(v_eff))
        fl = float(rel_floor.get(str(name), 1.0e-2)) if isinstance(rel_floor, Mapping) else float(rel_floor)
        denom = max(fl, abs(float(v_eff)), abs(float(v_par)))
        re = ae / denom
        out[str(name)] = {
            "parent": float(v_par),
            "effective": float(v_eff),
            "abs_error": ae,
            "rel_error": re,
        }
        max_abs = max(max_abs, ae)
        max_rel = max(max_rel, re)
    return out, max_abs, max_rel


def _hubbard_2d_exact_nn_spin_dot_and_gap(
    fh: Any,
    n_up: int,
    n_dn: int,
    *,
    compute_spin_gap: bool = True,
) -> Tuple[float, float | None]:
    """
    Exact all-nearest-neighbor `<S_i . S_j>` bond average (across both x and y bonds)
    and optional `Delta S_z = 1` spin gap for a small 2D spinful Hubbard cluster.
    """
    import itertools

    n_sites = int(fh.n_sites)
    nn_bonds = list(fh.nn_bonds())
    hop_bonds: List[Tuple[int, int, float]] = []
    if abs(float(fh.t)) > 1.0e-15:
        for i, j in fh.leg_bonds():
            hop_bonds.append((int(i), int(j), -float(fh.t)))
    if abs(float(fh.t_perp)) > 1.0e-15:
        for i, j in fh.rung_bonds():
            hop_bonds.append((int(i), int(j), -float(fh.t_perp)))
    if abs(float(fh.t_prime)) > 1.0e-15:
        for i, j in fh.nnn_bonds():
            hop_bonds.append((int(i), int(j), -float(fh.t_prime)))
    v_val = float(getattr(fh, "V", 0.0))
    u_val = float(fh.U)

    def _ann_ops(n_p: int) -> Tuple[np.ndarray, np.ndarray]:
        st = [sum(1 << i for i in c) for c in itertools.combinations(range(n_sites), n_p)]
        lo = (
            {sum(1 << i for i in c): k for k, c in enumerate(itertools.combinations(range(n_sites), n_p - 1))}
            if n_p > 0
            else {}
        )
        ann = np.zeros((n_sites, max(len(lo), 1), len(st)), dtype=np.float64)
        for k, s in enumerate(st):
            for i in range(n_sites):
                if (s >> i) & 1:
                    ann[i, lo[s ^ (1 << i)], k] = -1.0 if (bin(s & ((1 << i) - 1)).count("1") & 1) else 1.0
        occ = np.array([[((s >> i) & 1) for i in range(n_sites)] for s in st], dtype=np.float64).reshape(
            len(st), n_sites
        )
        return ann, occ

    def _solve_sector(nu_s: int, nd_s: int) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a_op, a_occ = _ann_ops(nu_s)
        b_op, b_occ = _ann_ops(nd_s)
        du, dd = len(a_occ), len(b_occ)
        tu = np.zeros((du, du), dtype=np.float64)
        td = np.zeros((dd, dd), dtype=np.float64)
        for i, j, val in hop_bonds:
            cu = a_op[i].T @ a_op[j]
            tu += val * (cu + cu.T)
            cd = b_op[i].T @ b_op[j]
            td += val * (cd + cd.T)
        diag = u_val * (a_occ @ b_occ.T)
        if abs(v_val) > 1.0e-15:
            n_tot = a_occ[:, None, :] + b_occ[None, :, :]
            for i, j in nn_bonds:
                diag += v_val * n_tot[:, :, i] * n_tot[:, :, j]

        def _matvec(x_mat: np.ndarray) -> np.ndarray:
            return tu @ x_mat + x_mat @ td.T + diag * x_mat

        rng = np.random.default_rng(42)
        q0 = rng.standard_normal(diag.shape)
        q0 /= max(1.0e-30, float(np.linalg.norm(q0)))
        q_list = [q0]
        al: List[float] = []
        be: List[float] = []
        n_steps = min(120, diag.size)
        for _ in range(n_steps):
            w = _matvec(q_list[-1])
            al.append(float(np.sum(w * q_list[-1])))
            for _re in range(2):
                for q in q_list:
                    w = w - float(np.sum(q * w)) * q
            wn = float(np.linalg.norm(w))
            if wn < 1.0e-11:
                break
            be.append(wn)
            q_list.append(w / wn)
        k_dim = len(al)
        tri = np.diag(al) + np.diag(be[: k_dim - 1], 1) + np.diag(be[: k_dim - 1], -1)
        ew, ev = np.linalg.eigh(tri)
        psi = sum(float(c) * q for c, q in zip(ev[:, 0], q_list[:k_dim]))
        return float(ew[0]), psi, a_op, a_occ, b_op, b_occ

    e0, psi, a_op, a_occ, b_op, b_occ = _solve_sector(n_up, n_dn)
    sz = 0.5 * (a_occ[:, None, :] - b_occ[None, :, :])
    psi2 = psi * psi
    ss_vals: List[float] = []
    for i, j in nn_bonds:
        zz = float(np.sum(sz[:, :, i] * sz[:, :, j] * psi2))
        flip_ij = -(a_op[i].T @ a_op[j]) @ psi @ (b_op[j].T @ b_op[i]).T
        flip_ji = -(a_op[j].T @ a_op[i]) @ psi @ (b_op[i].T @ b_op[j]).T
        xy = 0.5 * float(np.sum(psi * (flip_ij + flip_ji)))
        ss_vals.append(zz + xy)
    mean_ss = float(np.mean(ss_vals)) if ss_vals else 0.0

    spin_gap: float | None = None
    if compute_spin_gap and n_up + 1 <= n_sites and n_dn - 1 >= 0:
        e1, *_ = _solve_sector(n_up + 1, n_dn - 1)
        spin_gap = max(0.0, float(e1 - e0))
    return mean_ss, spin_gap


# ============================================================================
# 2. `EffectiveModel` (`StageKind.SUBSPACE_PROJECTION`)
# ============================================================================


class EffectiveModel:
    """
    Declarative effective-model reduction `M_parent(lambda) -> M_eff` (`StageKind.SUBSPACE_PROJECTION`)
    pairing an explicit operator pullback dictionary with an executable small-cluster ED residual
    evaluator across control parameter `lambda`.
    """

    stage_kind: StageKind = StageKind.SUBSPACE_PROJECTION

    def __init__(
        self,
        *,
        reduction_kind: str,
        parent_description: str,
        effective_description: str,
        control_parameter_name: str,
        small_parameter_formula: str,
        theoretical_error_order: int,
        operating_control_value: float,
        default_sequence: Sequence[float],
        operator_pullback_dictionary: Mapping[str, Any],
        point_evaluator: Callable[[float], LimitPointAudit],
        effective_model_object: Any = None,
        energy_scale_floor: float = 0.0,
    ) -> None:
        self.reduction_kind = str(reduction_kind)
        self.parent_description = str(parent_description)
        self.effective_description = str(effective_description)
        self.control_parameter_name = str(control_parameter_name)
        self.small_parameter_formula = str(small_parameter_formula)
        self.theoretical_error_order = int(theoretical_error_order)
        self.operating_control_value = float(operating_control_value)
        self.default_sequence = tuple(float(x) for x in default_sequence)
        self.operator_pullback_dictionary = dict(operator_pullback_dictionary)
        self._point_evaluator = point_evaluator
        self.effective_model_object = effective_model_object
        self.energy_scale_floor = float(energy_scale_floor)

    def evaluate_point(self, control_value: float | None = None) -> LimitPointAudit:
        val = self.operating_control_value if control_value is None else float(control_value)
        return self._point_evaluator(val)

    def certify_limit(
        self,
        control_sequence: Sequence[float] | None = None,
        *,
        operating_value: float | None = None,
        energy_tol: float = 0.05,
        observable_rel_tol: float = 0.12,
        leakage_tol: float = 0.08,
        strict: bool = False,
    ) -> LimitCertificate:
        """
        Evaluates exact small-cluster residuals at `operating_value` and across `control_sequence`,
        auditing monotone `epsilon -> 0` decay, empirical power-law exponent `p_emp`, and finite-point
        operating accuracy.
        """
        op_val = self.operating_control_value if operating_value is None else float(operating_value)
        raw_seq = self.default_sequence if control_sequence is None else [float(x) for x in control_sequence]
        user_seq_len = len(raw_seq)
        seq_vals = list(raw_seq)
        if all(abs(x - op_val) > 1.0e-12 for x in seq_vals):
            seq_vals.append(op_val)

        pts_raw: List[LimitPointAudit] = [self._point_evaluator(v) for v in seq_vals]
        # Order from largest epsilon (strongest perturbation) down to smallest epsilon (deepest limit)
        pts_sorted = tuple(sorted(pts_raw, key=lambda p: p.small_parameter_epsilon, reverse=True))
        op_pt = min(pts_sorted, key=lambda p: abs(p.control_value - op_val))

        eps_arr = np.array([p.small_parameter_epsilon for p in pts_sorted], dtype=np.float64)
        e_err_arr = np.array([p.energy_abs_error for p in pts_sorted], dtype=np.float64)
        o_err_arr = np.array([p.max_observable_rel_error for p in pts_sorted], dtype=np.float64)
        e_scale = max(
            1.0e-30,
            max(abs(p.effective_energy) for p in pts_sorted),
            max(abs(p.parent_energy_shifted) for p in pts_sorted),
        )
        e_roundoff_scale = max(e_scale, self.energy_scale_floor)
        e_floor = 1.0e-9 * e_roundoff_scale if self.energy_scale_floor > 0.0 else 1.0e-10 * e_scale

        p_emp_e = _estimate_power_law_exponent(eps_arr, e_err_arr, scale=e_roundoff_scale)
        p_emp_o = _estimate_power_law_exponent(eps_arr, o_err_arr, scale=1.0)

        # Require at least 2 control points to certify asymptotic convergence
        has_enough_pts = bool(len(pts_sorted) >= 2 and user_seq_len >= 2)
        richardson_ok = True
        if has_enough_pts:
            e_monotone = all(
                e_err_arr[k + 1] <= 1.05 * e_err_arr[k] + e_floor for k in range(len(pts_sorted) - 1)
            ) and (e_err_arr[-1] <= 0.55 * max(e_err_arr[0], e_floor) + e_floor)
            # Check observable monotonicity on the asymptotic tail (up to 3 smallest-epsilon points)
            o_tail = o_err_arr[-min(3, len(pts_sorted)) :]
            o_monotone = all(
                o_tail[k + 1] <= 1.08 * o_tail[k] + 1.0e-9 for k in range(len(o_tail) - 1)
            ) and (o_tail[-1] <= 0.65 * max(o_tail[0], 1.0e-12) + 1.0e-9)
            monotone_ok = bool(e_monotone and o_monotone)

            # Richardson extrapolation of signed energy residual as eps -> 0 to detect O(1) coupling bias.
            # When the residual is consistently super-convergent across the last two intervals
            # (p_1 >= p_th, p_2 >= p_th, and p_2 <= p_1 + 0.45 so an O(1)-biased zero-crossing is not
            # misclassified as super-convergence), use min(p_emp_e, p_1, p_2) in the Richardson
            # denominator and still enforce |de_extrap| <= 0.30 |de_last|.
            de_signed = np.array(
                [p.parent_energy_shifted - p.effective_energy for p in pts_sorted], dtype=np.float64
            )
            eps_prev, eps_last = float(eps_arr[-2]), float(eps_arr[-1])
            de_prev, de_last = float(de_signed[-2]), float(de_signed[-1])
            p_th = float(self.theoretical_error_order)
            p_rich = p_th
            if (
                len(pts_sorted) >= 3
                and math.isfinite(p_emp_e)
                and p_emp_e >= p_th
                and abs(de_signed[-3]) > e_floor
                and abs(de_prev) > e_floor
                and abs(de_last) > e_floor
                and (de_signed[-3] * de_prev > 0.0)
                and (de_prev * de_last > 0.0)
                and float(eps_arr[-3]) > eps_prev > eps_last > 0.0
            ):
                p_1 = math.log(abs(de_signed[-3] / de_prev)) / math.log(float(eps_arr[-3]) / eps_prev)
                p_2 = math.log(abs(de_prev / de_last)) / math.log(eps_prev / eps_last)
                if p_1 >= p_th and p_2 >= p_th and p_2 <= p_1 + 0.45:
                    p_rich = float(np.minimum(p_emp_e, np.minimum(p_1, p_2)))
            denom_r = (eps_prev ** p_rich) - (eps_last ** p_rich)
            if abs(denom_r) > 1.0e-30 and abs(de_last) > max(1.0e-11 * e_roundoff_scale, e_floor):
                de_extrap = ((eps_prev ** p_rich) * de_last - (eps_last ** p_rich) * de_prev) / denom_r
                richardson_ok = bool(abs(de_extrap) <= 0.30 * abs(de_last) + e_floor)
        else:
            monotone_ok = False

        # Energy must converge at O(eps^p_th); un-rotated parent observables converge at least at O(eps^min(1, p_th))
        min_exp_factor = 0.90 if int(self.theoretical_error_order) >= 2 else 0.68
        min_exp_e = min_exp_factor * float(self.theoretical_error_order)
        min_exp_o = 0.68 * float(min(1, self.theoretical_error_order))
        # Reject vacuous / symmetry-pinned observable sets (all identically zero when energy error is non-zero)
        obs_informative = bool(
            np.any(o_err_arr > 1.0e-12) or not np.any(e_err_arr > max(1.0e-11 * e_roundoff_scale, e_floor))
        )
        exp_ok = bool(
            has_enough_pts
            and (p_emp_e >= min_exp_e)
            and (p_emp_o >= min_exp_o)
            and obs_informative
            and richardson_ok
        )
        asym_ok = bool(has_enough_pts and monotone_ok and exp_ok)

        # Scale-relative energy tolerance so verdicts are invariant under energy unit rescaling (e.g. eV vs meV)
        e_tol_eff = float(energy_tol) * e_scale
        op_ok = bool(
            op_pt.energy_abs_error <= e_tol_eff
            and op_pt.max_observable_rel_error <= float(observable_rel_tol)
            and op_pt.subspace_leakage <= float(leakage_tol)
            and op_pt.small_parameter_epsilon < 0.85
        )

        warnings: List[str] = []
        if not asym_ok:
            warnings.append(
                f"Asymptotic convergence check failed for {self.reduction_kind}: "
                f"monotone={monotone_ok}, empirical exponents (p_E={p_emp_e:.2f}, p_obs={p_emp_o:.2f}) "
                f"vs theoretical O(epsilon^{self.theoretical_error_order})."
            )
        if op_pt.small_parameter_epsilon >= 0.85 or op_pt.subspace_leakage > max(0.35, 3.0 * float(leakage_tol)):
            verdict = "breakdown_refused"
            warnings.append(
                f"Effective-model breakdown at {self.control_parameter_name}={op_pt.control_value:g} "
                f"(epsilon={op_pt.small_parameter_epsilon:.3f}, leakage={op_pt.subspace_leakage:.3f})."
            )
        elif not asym_ok:
            verdict = "breakdown_refused"
        elif op_ok:
            verdict = "certified_within_tol"
        else:
            verdict = "asymptotic_converging_but_large_finite_residual"
            warnings.append(
                f"Asymptotic limit O(epsilon^{self.theoretical_error_order}) verified, but operating point "
                f"{self.control_parameter_name}={op_pt.control_value:g} (epsilon={op_pt.small_parameter_epsilon:.4f}) "
                f"retains measured residuals (|dE|={op_pt.energy_abs_error:.4g}, "
                f"max_obs_rel_err={op_pt.max_observable_rel_error:.2%}, leakage={op_pt.subspace_leakage:.2%}) "
                f"exceeding tolerances ({energy_tol:g}, {observable_rel_tol:.1%}, {leakage_tol:.1%})."
            )

        if strict and verdict == "breakdown_refused":
            raise ProjectionRefusalError("; ".join(warnings) or f"Limit breakdown in {self.reduction_kind}.")

        return LimitCertificate(
            stage_kind=StageKind.SUBSPACE_PROJECTION,
            is_exact=False,
            reduction_kind=self.reduction_kind,
            parent_description=self.parent_description,
            effective_description=self.effective_description,
            control_parameter_name=self.control_parameter_name,
            small_parameter_formula=self.small_parameter_formula,
            theoretical_error_order=self.theoretical_error_order,
            empirical_energy_exponent=float(p_emp_e),
            empirical_observable_exponent=float(p_emp_o),
            monotone_residual_decay=monotone_ok,
            operating_point=op_pt,
            asymptotic_points=pts_sorted,
            operator_pullback_dictionary=self.operator_pullback_dictionary,
            energy_tol=float(energy_tol),
            observable_rel_tol=float(observable_rel_tol),
            leakage_tol=float(leakage_tol),
            verdict=verdict,
            passed_asymptotic_convergence=asym_ok,
            passed_operating_tolerance=op_ok,
            warnings=tuple(warnings),
        )

    # ------------------------------------------------------------------------
    # Canonical Reduction 1: Symmetric Periodic Anderson -> Kondo Lattice
    # ------------------------------------------------------------------------

    @classmethod
    def pam_to_kondo_lattice(
        cls,
        n_sites: int = 4,
        *,
        bc: str = "open",
        t: float = 1.0,
        J_K_target: float = 1.6,
        J_H: float = 0.0,
        U_f_operating: float = 48.0,
        U_f_sequence: Sequence[float] = (6.0, 12.0, 24.0, 48.0, 96.0),
        n_elec_conduction: int | None = None,
    ) -> "EffectiveModel":
        """
        Schrieffer-Wolff strong-coupling reduction of the symmetric 1D Periodic Anderson Model
        (`eps_f = -U_f / 2`, `V_hyb(U_f) = sqrt(J_K * U_f / 8)`) onto `KondoLatticeChain(J_K = J_K_target)`
        as `U_f -> inf` (`epsilon = J_K_target / U_f -> 0`, theoretical order `O(epsilon^1)`).

        Subtracts the exact 2nd-order Schrieffer-Wolff scalar potential shift per unit cell:
            `E_vac / L = -U_f / 2 - J_K_target / 4`
        (valid across all conduction occupancies `n_{c,i} in {0, 1, 2}` at symmetric `eps_f = -U_f / 2`).
        """
        L = int(n_sites)
        nc = L if n_elec_conduction is None else int(n_elec_conduction)
        tot_e_pam = nc + L
        n_up = (tot_e_pam + (tot_e_pam % 2)) // 2
        n_dn = tot_e_pam - n_up
        two_sz_klm = n_up - n_dn

        if float(J_K_target) <= 0.0:
            raise ValueError("J_K_target must be > 0 for Schrieffer-Wolff PAM -> KLM reduction.")
        if abs(float(J_H)) > 1.0e-14:
            raise ValueError(
                "Bare PeriodicAndersonChain has t_f = 0 (J_H = 0 at O(V^2/U_f)); pass J_H = 0.0 for exact SW limit."
            )

        klm = KondoLatticeChain(
            L,
            bc=bc,
            t=float(t),
            J_K=float(J_K_target),
            J_H=0.0,
            n_elec=nc,
            two_sz=two_sz_klm,
        )
        klm_ed = klm.exact_sector_ed(compute_gap=True, compute_charge_gap=False, use_cpp=True)
        e_klm = float(klm_ed["energy_per_cell"])
        klm_spin_gap = klm_ed.get("spin_gap")
        klm_intra_gap = float(klm_ed.get("intra_sector_gap") or 0.0)
        kondo_klm = float(klm_ed["mean_local_kondo_singlet"])
        ff_nn_klm = float(klm_ed["mean_nn_f_spin_corr"])
        s_ff_pi_klm = float(klm_ed["s_ff_qpi"])

        def _eval_uf(uf_val: float) -> LimitPointAudit:
            uf = float(uf_val)
            if uf <= 0.0:
                raise ProjectionRefusalError(f"U_f must be > 0 (got {uf}).")
            v_hyb = math.sqrt(float(J_K_target) * uf / 8.0)
            eps = max(float(J_K_target), abs(float(t))) / uf
            pam = PeriodicAndersonChain(
                L,
                bc=bc,
                t=float(t),
                t_f=0.0,
                V_hyb=v_hyb,
                U=uf,
                eps_f=-0.5 * uf,
                n_up=n_up,
                n_down=n_dn,
            )
            pam_ed = pam.exact_sector_ed(compute_gap=True, compute_spectral=False, use_cpp=True)
            e_shift_cell = -0.5 * uf - 0.25 * float(J_K_target)
            e_pam_shifted = float(pam_ed["energy_per_cell"]) - e_shift_cell
            pam_spin_gap = pam_ed.get("spin_gap")
            if pam_spin_gap is not None and klm_spin_gap is not None:
                gap_pam = float(pam_spin_gap)
                gap_klm = float(klm_spin_gap)
            else:
                gap_pam = float(pam_ed.get("intra_sector_gap") or 0.0)
                gap_klm = klm_intra_gap
            # Local f-charge fluctuation probability P(n_f = 0) + P(n_f = 2) = 1 - (<n_f> - 2 <d_f>) (= 2 <d_f> at <n_f>=1)
            nf_mean = float(np.mean(pam_ed["f_density_profile"]))
            df_mean = float(np.mean(pam_ed["f_double_occupancy_profile"]))
            charge_leak = max(0.0, 1.0 - (nf_mean - 2.0 * df_mean))

            e_unit_scale = max(1.0e-12, abs(float(t)), abs(float(J_K_target)))
            obs_map, max_oa, max_or = _build_observable_residual_map(
                {
                    "mean_local_kondo_singlet": (float(pam_ed["mean_local_kondo_singlet"]), kondo_klm),
                    "mean_nn_f_spin_corr": (float(pam_ed["mean_nn_f_spin_corr"]), ff_nn_klm),
                    "s_ff_qpi": (float(pam_ed["s_ff_qpi"]), s_ff_pi_klm),
                    "spin_gap": (gap_pam, gap_klm),
                },
                rel_floor={
                    "mean_local_kondo_singlet": 0.02,
                    "mean_nn_f_spin_corr": 0.02,
                    "s_ff_qpi": 0.02,
                    "spin_gap": 0.02 * e_unit_scale,
                },
            )
            e_abs = abs(e_pam_shifted - e_klm)
            e_rel = e_abs / max(0.05 * e_unit_scale, abs(e_klm))
            return LimitPointAudit(
                control_value=uf,
                small_parameter_epsilon=eps,
                parent_energy_shifted=e_pam_shifted,
                effective_energy=e_klm,
                energy_abs_error=e_abs,
                energy_rel_error=e_rel,
                parent_gap=gap_pam,
                effective_gap=gap_klm,
                gap_abs_error=abs(gap_pam - gap_klm),
                observable_residuals=obs_map,
                max_observable_abs_error=max_oa,
                max_observable_rel_error=max_or,
                subspace_leakage=charge_leak,
            )

        pullback_dict = {
            "f_local_moment_S_f": "P_1 (1/2 c_f^dag sigma c_f) P_1 + O(V_hyb / U_f) charge-dressing",
            "kondo_exchange_J_K_SW": f"8 * V_hyb^2 / U_f = {float(J_K_target):.6g}",
            "scalar_vacuum_shift_per_cell": "-U_f / 2 - J_K_SW / 4",
            "f_local_s2_limit": 0.75,
        }
        return cls(
            reduction_kind="pam_to_kondo_lattice",
            parent_description=f"1D Symmetric Periodic Anderson Chain (L={L}, bc={bc!r}, t={t:g}, eps_f=-U_f/2)",
            effective_description=f"1D Kondo Lattice Chain (L={L}, bc={bc!r}, t={t:g}, J_K={J_K_target:g})",
            control_parameter_name="U_f",
            small_parameter_formula="max(J_K_SW, |t|) / U_f",
            theoretical_error_order=1,
            operating_control_value=float(U_f_operating),
            default_sequence=U_f_sequence,
            operator_pullback_dictionary=pullback_dict,
            point_evaluator=_eval_uf,
            effective_model_object=klm,
        )

    # ------------------------------------------------------------------------
    # Canonical Reduction 1b: Doped Hubbard / Bilayer Hubbard -> No-Double-Occupancy t-J (+ 3-site)
    # ------------------------------------------------------------------------

    @classmethod
    def hubbard_to_tj(
        cls,
        lx: int = 2,
        ly: int = 2,
        n_layers: int = 2,
        *,
        bc_x: str = "open",
        bc_y: str = "open",
        t: float = 1.0,
        t_prime: float = 0.0,
        t_perp: float = 0.8,
        J_perp_bare: float = 0.4,
        V_intra: float = 0.0,
        V_perp: float = 0.0,
        alpha_nn: float = 1.0,
        include_three_site: bool = True,
        n_holes: int = 2,
        U_operating: float = 48.0,
        U_sequence: Sequence[float] = (12.0, 24.0, 48.0, 96.0),
    ) -> "EffectiveModel":
        """
        Schrieffer-Wolff Gutzwiller projection of a doped 1D, 2D, or multilayer (`L_x x L_y x L_z`)
        Hubbard(-Heisenberg) model onto `TJLatticeModel` (`d = 3`, `n_i <= 1`) as `U -> inf`
        (`epsilon = max(|t|, |t'|, |t_perp|) / U -> 0`):

          - With `include_three_site = True`: includes the complete `O(t^2 / U)` 2nd-order
            Schrieffer-Wolff Hamiltonian (`J_ij = 4 t_ij^2 / U` plus 3-site correlated hopping
            `H_{3-site}`), certifying `O((t / U)^2)` (`theoretical_error_order = 2`) convergence
            of the ground-state energy per site, spin correlations, and superconducting pairing.
          - With `include_three_site = False`: omits `H_{3-site}` at finite doping (`n_holes > 0`),
            reducing the asymptotic accuracy to `O((t / U)^1)` (`theoretical_error_order = 1`).
        """
        from .fermion import FermionicLatticeModel
        from .multilayer_hubbard import MultilayerHubbardModel
        from .tj_model import TJLatticeModel

        nx, ny, nl = int(lx), int(ly), int(n_layers)
        n_sites = nx * ny * nl
        nh = int(n_holes)
        if not (0 <= nh <= n_sites):
            raise ValueError(f"n_holes={nh} must satisfy 0 <= n_holes <= {n_sites}")
        ne = n_sites - nh
        nu = (ne + (ne & 1)) // 2
        nd = ne - nu
        t_scale = max(
            1.0e-9,
            abs(float(t)),
            abs(float(t_prime)),
            abs(float(t_perp)) if nl >= 2 else 0.0,
        )
        err_order = 2 if (bool(include_three_site) or nh == 0) else 1

        def _make_tj(u_val: float) -> TJLatticeModel:
            uv = float(u_val)
            j_in = 4.0 * (float(t) ** 2) / uv
            jp_in = 4.0 * (float(t_prime) ** 2) / uv
            j_perp_tot = (float(J_perp_bare) + 4.0 * (float(t_perp) ** 2) / uv) if nl >= 2 else None
            # Bare J_perp_bare * S_i.S_j in MultilayerHubbardModel has no -(1/4) n_i n_j density shift;
            # add +0.25 * alpha_nn * J_perp_bare to V_perp so the bare rung exchange matches identically.
            v_perp_eff = (float(V_perp) + 0.25 * float(alpha_nn) * float(J_perp_bare)) if nl >= 2 else None
            return TJLatticeModel(
                lx=nx,
                ly=ny,
                n_layers=nl,
                bc_x=bc_x,
                bc_y=bc_y,
                t=float(t),
                t_prime=float(t_prime),
                t_perp=(float(t_perp) if nl >= 2 else None),
                J=j_in,
                J_prime=jp_in,
                J_perp=j_perp_tot,
                V_intra=float(V_intra),
                V_perp=v_perp_eff,
                alpha_nn=float(alpha_nn),
                include_three_site=bool(include_three_site),
                U_parent=uv,
                n_up=nu,
                n_down=nd,
            )

        def _eval_u(u_raw: float) -> LimitPointAudit:
            uv = float(u_raw)
            if uv <= 0.0:
                raise ProjectionRefusalError(f"Hubbard U must be > 0 (got {uv}).")
            eps = t_scale / uv
            tj_m = _make_tj(uv)
            rt = tj_m.exact_sector_ed(compute_gap=True, use_cpp=True)
            e_tj = float(rt["energy_per_site"])
            gap_tj = float(rt["spin_gap"] if rt.get("spin_gap") is not None else (rt.get("intra_sector_gap") or 0.0))

            if nl >= 2:
                mh = MultilayerHubbardModel(
                    lx=nx,
                    ly=ny,
                    n_layers=nl,
                    bc_x=bc_x,
                    bc_y=bc_y,
                    t=float(t),
                    t_prime=float(t_prime),
                    t_perp=float(t_perp),
                    U=uv,
                    J_perp=float(J_perp_bare),
                    V_intra=float(V_intra),
                    V_perp=float(V_perp),
                    n_up=nu,
                    n_down=nd,
                )
                rh = mh.exact_sector_ed(compute_gap=True, use_cpp=True)
                e_hub = float(rh["energy"]) / float(n_sites)
                gap_hub = float(rh["spin_gap"] if rh.get("spin_gap") is not None else (rh.get("intra_sector_gap") or 0.0))
                docc_mean = float(np.mean(rh["site_double_occupancy"]))
                obs_pairs: Dict[str, Tuple[float, float]] = {
                    "mean_intralayer_nn_spin_corr": (
                        float(rh["mean_intralayer_nn_spin_corr"]),
                        float(rt["mean_intralayer_nn_spin_corr"]),
                    ),
                    "mean_interlayer_rung_spin_corr": (
                        float(rh["mean_interlayer_rung_spin_corr"]),
                        float(rt["mean_interlayer_rung_spin_corr"]),
                    ),
                }
                if nh >= 2 and rh.get("pair_interband_BA_conn") is not None and rt.get("pair_interband_BA_conn") is not None:
                    obs_pairs["pair_interband_BA_conn"] = (
                        float(rh["pair_interband_BA_conn"]),
                        float(rt["pair_interband_BA_conn"]),
                    )
            else:
                if ny == 1:
                    fh = FermionicLatticeModel(
                        "hubbard_1d",
                        n_sites=nx,
                        bc=bc_x,
                        t=float(t),
                        t_prime=float(t_prime),
                        U=uv,
                        V=float(V_intra),
                        n_up=nu,
                        n_down=nd,
                    )
                else:
                    fh = FermionicLatticeModel(
                        "hubbard_2d",
                        n_sites=nx * ny,
                        l1=nx,
                        l2=ny,
                        bc_x=bc_x,
                        bc_y=bc_y,
                        t=float(t),
                        t_perp=float(t),
                        t_prime=float(t_prime),
                        U=uv,
                        V=float(V_intra),
                        n_up=nu,
                        n_down=nd,
                    )
                rh = fh.exact_sector_ed(compute_gap=True)
                e_hub = float(rh["energy"]) / float(n_sites)
                docc_mean = float(rh.get("double_occupancy", 0.0))
                obs_pairs = {}
                if ny > 1:
                    need_sg = rt.get("spin_gap") is not None
                    mean_ss_2d, sg_2d = _hubbard_2d_exact_nn_spin_dot_and_gap(
                        fh, nu, nd, compute_spin_gap=need_sg
                    )
                    gap_hub = float(sg_2d) if (need_sg and sg_2d is not None) else float(rh.get("gap") or 0.0)
                    obs_pairs["mean_nn_spin_corr"] = (
                        mean_ss_2d,
                        float(rt["mean_intralayer_nn_spin_corr"]),
                    )
                else:
                    gap_hub = float(rh.get("gap") or 0.0)
                    if "spin_dot_corr" in rh and len(rh["spin_dot_corr"]) > 1:
                        obs_pairs["mean_nn_spin_corr"] = (
                            float(rh["spin_dot_corr"][1]),
                            float(rt["mean_intralayer_nn_spin_corr"]),
                        )
                    elif "spin_zz_corr" in rh and len(rh["spin_zz_corr"]) > 1 and nu == nd:
                        obs_pairs["mean_nn_spin_corr"] = (
                            3.0 * float(rh["spin_zz_corr"][1]),
                            float(rt["mean_intralayer_nn_spin_corr"]),
                        )
                if "local_density" in rh and "site_density" in rt:
                    loc_d = np.asarray(rh["local_density"], dtype=np.float64)
                    # Only include max_site_density when density is not symmetry-pinned to a uniform constant
                    if float(np.ptp(loc_d)) > 1.0e-10 or not obs_pairs:
                        obs_pairs["max_site_density"] = (
                            float(np.max(loc_d)),
                            float(np.max(rt["site_density"])),
                        )

            obs_map, max_oa, max_or = _build_observable_residual_map(obs_pairs, rel_floor=0.05)
            e_abs = abs(e_hub - e_tj)
            e_rel = e_abs / max(0.05, abs(e_tj))
            return LimitPointAudit(
                control_value=uv,
                small_parameter_epsilon=eps,
                parent_energy_shifted=e_hub,
                effective_energy=e_tj,
                energy_abs_error=e_abs,
                energy_rel_error=e_rel,
                parent_gap=gap_hub,
                effective_gap=gap_tj,
                gap_abs_error=abs(gap_hub - gap_tj),
                observable_residuals=obs_map,
                max_observable_abs_error=max_oa,
                max_observable_rel_error=max_or,
                subspace_leakage=min(1.0, max(0.0, float(n_sites) * docc_mean)),
            )

        tj_op = _make_tj(float(U_operating))
        pullback_dict = {
            "gutzwiller_fermion": "tilde{c}_{i,sigma} = (1 - n_{i,-sigma}) c_{i,sigma} on d = 3 {|0>, |up>, |dn>}",
            "superexchange_J_ij": "4 * t_ij^2 / U",
            "three_site_hopping_included": bool(include_three_site),
            "three_site_coupling_g_ijk": ("t_ij * t_jk / U" if include_three_site else "0 (omitted -> O(t/U) error at x > 0)"),
            "double_occupancy_constraint": "n_i <= 1 (exact zero double occupancy in P_0)",
        }
        return cls(
            reduction_kind=("hubbard_to_tj_3site" if include_three_site else "hubbard_to_tj_2site_only"),
            parent_description=(
                f"Doped Hubbard(-Heisenberg) ({nx}x{ny}x{nl}, N_h={nh}, t={t:g}, "
                f"t_perp={t_perp if nl >= 2 else 0.0:g}, J_perp_bare={J_perp_bare if nl >= 2 else 0.0:g})"
            ),
            effective_description=(
                f"No-Double-Occupancy d=3 t-J ({nx}x{ny}x{nl}, N_h={nh}, "
                f"include_three_site={bool(include_three_site)}, alpha_nn={alpha_nn:g})"
            ),
            control_parameter_name="U",
            small_parameter_formula="max(|t|, |t'|, |t_perp|) / U",
            theoretical_error_order=err_order,
            operating_control_value=float(U_operating),
            default_sequence=U_sequence,
            operator_pullback_dictionary=pullback_dict,
            point_evaluator=_eval_u,
            effective_model_object=tj_op,
        )

    # ------------------------------------------------------------------------
    # Canonical Reduction 2: Multi-Level CEF + Exchange -> Ground Pseudospin + chi_VV
    # ------------------------------------------------------------------------

    @classmethod
    def multilevel_cef_to_pseudospin(
        cls,
        ion_spec: Mapping[str, Any],
        *,
        num_sites: int = 3,
        bonds: Sequence[Tuple[int, int, str]] | None = None,
        bond_j_tensors_meV: Mapping[str, Any] | None = None,
        generator: str = "J",
        temperature_K: float = 8.0,
        cef_scale_operating: float = 1.0,
        cef_scale_sequence: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0),
    ) -> "EffectiveModel":
        """
        Certifies the projection of a full `D_ion`-level CEF + angular-momentum exchange lattice
        (`LocalMultipletExpansion` with `d_keep = D_ion`, `is_exact = True`) onto its ground
        multiplet (`d_0` states) + single-ion residual Van Vleck tensor `chi_VV^{(0)}(lambda)`
        as the crystal-field splitting scale `lambda * H_CEF -> inf` (`epsilon = max(||H_ex||, k_B T) / Delta_CEF -> 0`,
        theoretical order `O(epsilon^1)`).
        """
        n_s = int(num_sites)
        b_list = list(bonds) if bonds is not None else [(i, i + 1, "nn") for i in range(n_s - 1)]
        j_map = dict(bond_j_tensors_meV) if bond_j_tensors_meV is not None else {"nn": 0.20}
        t_eval = float(temperature_K)
        base_spec = dict(ion_spec)
        base_cf = dict(base_spec.get("crystal_field", {}) or {})
        if not base_cf:
            raise ValueError("ion_spec must define non-empty 'crystal_field' parameters to scale Delta_CEF.")

        ion_base = solve_single_ion(base_spec)
        proj_base = project_low_energy_multiplet(ion_base, keep="lowest_multiplet")
        d0 = int(proj_base.certificate.target_dim)

        def _scale_ion_spec(lam: float) -> Dict[str, Any]:
            sp_scaled = dict(base_spec)
            cf_scaled: Dict[str, Any] = {}
            for k, v in base_cf.items():
                if isinstance(v, (int, float)):
                    cf_scaled[k] = float(lam) * float(v)
                else:
                    cf_scaled[k] = v
            sp_scaled["crystal_field"] = cf_scaled
            # For transition metals where SOC sets j_eff splitting alongside crystal_field, scale soc if requested
            if "soc" in sp_scaled and sp_scaled["soc"] is not None:
                sp_scaled["soc"] = float(lam) * float(sp_scaled["soc"])
            return sp_scaled

        def _eval_cef_scale(lam_val: float) -> LimitPointAudit:
            lam = float(lam_val)
            if lam <= 0.0:
                raise ProjectionRefusalError(f"cef_scale must be > 0 (got {lam}).")
            ion_lam = solve_single_ion(_scale_ion_spec(lam))
            lme_full = LocalMultipletExpansion.from_angular_momentum_exchange(
                ion_lam,
                keep="all",
                num_sites=n_s,
                bonds=b_list,
                bond_j_tensors_meV=j_map,
                generator=generator,
            )
            lme_proj = LocalMultipletExpansion.from_angular_momentum_exchange(
                ion_lam,
                keep=d0,
                num_sites=n_s,
                bonds=b_list,
                bond_j_tensors_meV=j_map,
                generator=generator,
            )
            t_arr = np.array([t_eval], dtype=np.float64)
            r_full = lme_full.solve(t_arr, method="exact_lehmann", include_residual_van_vleck=False)
            r_proj = lme_proj.solve(t_arr, method="exact_lehmann", include_residual_van_vleck=True)

            delta_cef = float(ion_lam.energies_meV[d0] - ion_lam.energies_meV[d0 - 1])
            kbt = KB_MEV_PER_K * t_eval
            eps = max(lme_proj.exchange_scale_per_site_meV, kbt) / max(delta_cef, 1.0e-12)
            # Leakage combines single-ion Boltzmann weight above d0 + virtual exchange mixing ratio^2
            p_therm = float(r_proj.cef_cutoff_audit.discarded_single_ion_population_at_tmax)
            mix_sq = float(r_proj.cef_cutoff_audit.offdiag_inter_subspace_mixing_ratio) ** 2
            leak = min(1.0, p_therm + mix_sq)

            f_full = float(r_full.free_energy_per_site_meV[0])
            f_proj = float(r_proj.free_energy_per_site_meV[0])
            u_full = float(r_full.internal_energy_per_site_meV[0])
            u_proj = float(r_proj.internal_energy_per_site_meV[0])
            c_full = float(r_full.specific_heat_J_per_mol_K[0])
            c_proj = float(r_proj.specific_heat_J_per_mol_K[0])
            chi_full = float(r_full.chi_iso_emu_per_mol[0])
            chi_proj = float(r_proj.chi_iso_emu_per_mol[0])

            obs_map, max_oa, max_or = _build_observable_residual_map(
                {
                    "chi_iso_emu_per_mol": (chi_full, chi_proj),
                    "internal_energy_per_site_meV": (u_full, u_proj),
                    "specific_heat_J_per_mol_K": (c_full, c_proj),
                },
                rel_floor=1.0e-3,
            )
            f_err = abs(f_full - f_proj)
            return LimitPointAudit(
                control_value=lam,
                small_parameter_epsilon=eps,
                parent_energy_shifted=f_full,
                effective_energy=f_proj,
                energy_abs_error=f_err,
                energy_rel_error=f_err / max(0.05, abs(f_proj)),
                parent_gap=delta_cef,
                effective_gap=delta_cef,
                gap_abs_error=0.0,
                observable_residuals=obs_map,
                max_observable_abs_error=max_oa,
                max_observable_rel_error=max_or,
                subspace_leakage=leak,
            )

        od = proj_base.operator_dictionary
        pullback_dict = {
            "retained_ground_dim": d0,
            "source_ion_dim": ion_base.dim,
            "operator_dictionary": od.to_summary_dict(),
            "temperature_K": t_eval,
        }
        return cls(
            reduction_kind="multilevel_cef_to_pseudospin",
            parent_description=f"Full {ion_base.dim}-level {ion_base.spec.shell} CEF + exchange lattice (N={n_s}, T={t_eval:g} K)",
            effective_description=f"Ground {d0}-state pseudospin lattice + unkept residual Van Vleck chi_VV(lambda)",
            control_parameter_name="cef_scale_lambda",
            small_parameter_formula="max(||H_ex||, k_B T) / Delta_CEF(lambda)",
            theoretical_error_order=1,
            operating_control_value=float(cef_scale_operating),
            default_sequence=cef_scale_sequence,
            operator_pullback_dictionary=pullback_dict,
            point_evaluator=_eval_cef_scale,
            effective_model_object=proj_base,
        )

    # ------------------------------------------------------------------------
    # Canonical Reduction 3: Soft-Core Extended Bose-Hubbard -> Hard-Core Bosons
    # ------------------------------------------------------------------------

    @classmethod
    def softcore_to_hardcore_boson(
        cls,
        n_sites: int = 6,
        *,
        n_bosons: int = 3,
        bc: str = "open",
        t: float = 1.0,
        V: float = 0.5,
        n_max_soft: int = 3,
        U_operating: float = 32.0,
        U_sequence: Sequence[float] = (4.0, 8.0, 16.0, 32.0, 64.0),
    ) -> "EffectiveModel":
        """
        Strong on-site repulsion reduction of the 1D soft-core Extended Bose-Hubbard chain
        (`n_max >= 2`) onto the `n_max = 1` hard-core boson (XXZ spin-1/2) chain at `n_bosons <= n_sites`
        as `U / |t| -> inf` (`epsilon = |t| / U -> 0`, theoretical order `O(epsilon^1)`).
        """
        L = int(n_sites)
        nb = int(n_bosons)
        if nb > L:
            raise ProjectionRefusalError(
                f"Hard-core boson limit (n_max = 1) does not exist for n_bosons = {nb} > n_sites = {L}."
            )
        if int(n_max_soft) < 2:
            raise ValueError("n_max_soft must be >= 2 for soft-core -> hard-core comparison.")

        hc = BoseHubbardChain(L, bc=bc, n_max=1, n_bosons=nb, t=float(t), U=0.0, V=float(V))
        hc_ed = hc.exact_sector_ed(compute_gap=True)
        e_hc = float(hc_ed["energy_per_site"])
        gap_hc = float(hc_ed["neutral_gap"] or 0.0)
        f_cond_hc = float(hc_ed["condensate_fraction"])
        k_est_hc = float(hc_ed["luttinger_K_est"])
        var_n_hc = float(hc_ed["onsite_number_variance"])

        def _eval_u(u_val: float) -> LimitPointAudit:
            u_f = float(u_val)
            if u_f <= 0.0:
                raise ProjectionRefusalError(f"Bosonic on-site U must be > 0 (got {u_f}).")
            eps = abs(float(t)) / u_f
            sc = BoseHubbardChain(
                L, bc=bc, n_max=int(n_max_soft), n_bosons=nb, t=float(t), U=u_f, V=float(V)
            )
            sc_ed = sc.exact_sector_ed(compute_gap=True)
            e_sc = float(sc_ed["energy_per_site"])
            gap_sc = float(sc_ed["neutral_gap"] or 0.0)
            var_n_sc = float(sc_ed["onsite_number_variance"])
            if "local_density" in sc_ed and len(sc_ed["local_density"]) == L:
                loc_n = np.asarray(sc_ed["local_density"], dtype=np.float64)
                # Exact site-average <n_i (n_i - 1) / 2> = 0.5 * mean_i(Var(n_i) + <n_i>^2 - <n_i>)
                multi_occ_leak = max(0.0, 0.5 * (var_n_sc + float(np.mean(loc_n * loc_n)) - float(np.mean(loc_n))))
            else:
                n_fill = float(nb) / float(L)
                multi_occ_leak = max(0.0, 0.5 * (var_n_sc + n_fill * n_fill - n_fill))

            obs_map, max_oa, max_or = _build_observable_residual_map(
                {
                    "condensate_fraction": (float(sc_ed["condensate_fraction"]), f_cond_hc),
                    "luttinger_K_est": (float(sc_ed["luttinger_K_est"]), k_est_hc),
                    "onsite_number_variance": (var_n_sc, var_n_hc),
                },
                rel_floor=0.02,
            )
            e_abs = abs(e_sc - e_hc)
            return LimitPointAudit(
                control_value=u_f,
                small_parameter_epsilon=eps,
                parent_energy_shifted=e_sc,
                effective_energy=e_hc,
                energy_abs_error=e_abs,
                energy_rel_error=e_abs / max(0.05, abs(e_hc)),
                parent_gap=gap_sc,
                effective_gap=gap_hc,
                gap_abs_error=abs(gap_sc - gap_hc),
                observable_residuals=obs_map,
                max_observable_abs_error=max_oa,
                max_observable_rel_error=max_or,
                subspace_leakage=multi_occ_leak,
            )

        pullback_dict = {
            "boson_annihilation_b_i": "P_{n<=1} b_i P_{n<=1} == S_i^- (Matsubara-Matsuda hard-core map)",
            "number_operator_n_i": "S_i^z + 1/2 (n_i^2 == n_i)",
            "superexchange_correction_order": "-O(t^2 / U) virtual n_i = 2 excursion",
        }
        return cls(
            reduction_kind="softcore_to_hardcore_boson",
            parent_description=f"1D Soft-Core Extended Bose-Hubbard Chain (L={L}, N={nb}, n_max={n_max_soft}, V={V:g})",
            effective_description=f"1D Hard-Core Boson / XXZ Chain (L={L}, N={nb}, n_max=1, V={V:g})",
            control_parameter_name="U",
            small_parameter_formula="|t| / U",
            theoretical_error_order=1,
            operating_control_value=float(U_operating),
            default_sequence=U_sequence,
            operator_pullback_dictionary=pullback_dict,
            point_evaluator=_eval_u,
            effective_model_object=hc,
        )

    # ------------------------------------------------------------------------
    # Canonical Reduction 4: 2-Ion Fock Cluster -> 2nd-Order SW Spin Exchange
    # ------------------------------------------------------------------------

    @classmethod
    def fock_cluster_to_spin_exchange(
        cls,
        ion_or_spec: SingleIonResult | Mapping[str, Any],
        *,
        bond_spec: Mapping[str, Any],
        axis: str = "z",
        hopping_scale_operating: float = 1.0,
        hopping_scale_sequence: Sequence[float] = (1.6, 1.0, 0.5, 0.25, 0.125),
    ) -> "EffectiveModel":
        """
        Certifies Stage-3 2nd-order Schrieffer-Wolff spin-exchange downfolding against exact
        non-perturbative 2-ion Fock-space Löwdin ED as hopping `alpha * t_0 -> 0`
        (`epsilon = ||alpha * t_0||_2 / U -> 0`).

        Normalizes energies and exchange couplings by `alpha^2` so the leading `O(t^2 / U)`
        superexchange stays fixed (`O(1)`) while 4th-order `O(t^4 / U^3)` deviations and
        charge-transfer subspace leakage both decay quadratically as `O(epsilon^2)` (`p_th = 2`)!
        """
        ion_res = ion_or_spec if isinstance(ion_or_spec, SingleIonResult) else solve_single_ion(ion_or_spec)
        proj = project_low_energy_multiplet(ion_res, keep="lowest_multiplet")
        u_coul = max(
            100.0,
            float(getattr(ion_res.model, "U_meV", getattr(ion_res.spec, "U_meV", 2500.0)) or 2500.0),
        )
        t_base_mev, geom_lbl = build_octahedral_hopping_matrix(
            bond_spec, n_orb=ion_res.model.n_orb, default_axis=axis, energy_unit="meV"
        )
        t_norm_base = max(1.0e-6, float(np.linalg.norm(t_base_mev, ord=2)))

        # Exact reference in the alpha -> 0 limit IS the exact alpha^2-scaled 2nd-order SW tensor!
        sw_ref = downfold_two_site_exchange(
            proj,
            {"matrix": t_base_mev, "axis": axis, "geometry": geom_lbl},
            bond_label=axis,
            method="second_order_sw",
            strict=False,
        )
        ew_sw = np.sort(np.linalg.eigvalsh(sw_ref.effective_hamiltonian_meV))
        e_mean_sw = float(np.mean(ew_sw))
        spread_sw = float(ew_sw[-1] - ew_sw[0])
        j_sw_ten = sw_ref.exchange_tensor_meV.copy()
        j_scale = max(1.0e-4, float(np.linalg.norm(j_sw_ten, ord="fro")), spread_sw)

        def _eval_hop_scale(alpha_val: float) -> LimitPointAudit:
            alpha = float(alpha_val)
            if alpha <= 0.0:
                raise ProjectionRefusalError(f"hopping_scale must be > 0 (got {alpha}).")
            t_cur = alpha * t_base_mev
            eps = (alpha * t_norm_base) / u_coul
            ex_low = downfold_two_site_exchange(
                proj,
                {"matrix": t_cur, "axis": axis, "geometry": geom_lbl},
                bond_label=axis,
                method="exact_lowdin",
                strict=False,
            )
            inv_a2 = 1.0 / (alpha * alpha)
            ew_ex = np.sort(np.linalg.eigvalsh(ex_low.effective_hamiltonian_meV)) * inv_a2
            e_mean_ex = float(np.mean(ew_ex))
            spread_ex = float(ew_ex[-1] - ew_ex[0])
            j_ex_ten = ex_low.exchange_tensor_meV * inv_a2
            leak = float(ex_low.certificate.leakage_weight)

            obs_map, max_oa, max_or = _build_observable_residual_map(
                {
                    "J_meV_normalized": (float(ex_low.J_meV * inv_a2), float(sw_ref.J_meV)),
                    "K_meV_normalized": (float(ex_low.K_meV * inv_a2), float(sw_ref.K_meV)),
                    "Gamma_meV_normalized": (float(ex_low.Gamma_meV * inv_a2), float(sw_ref.Gamma_meV)),
                    "multiplet_bandwidth_meV_normalized": (spread_ex, spread_sw),
                    "exchange_frobenius_norm_normalized": (
                        float(np.linalg.norm(j_ex_ten, ord="fro")),
                        float(np.linalg.norm(j_sw_ten, ord="fro")),
                    ),
                },
                rel_floor=0.05 * j_scale,
            )
            # Full 4-state multiplet spectral error max_m |E_m^{Fock}(alpha)/alpha^2 - E_m^{SW2}|
            e_abs = float(np.max(np.abs(ew_ex - ew_sw)))
            return LimitPointAudit(
                control_value=alpha,
                small_parameter_epsilon=eps,
                parent_energy_shifted=e_mean_ex,
                effective_energy=e_mean_sw,
                energy_abs_error=e_abs,
                energy_rel_error=e_abs / j_scale,
                parent_gap=spread_ex,
                effective_gap=spread_sw,
                gap_abs_error=abs(spread_ex - spread_sw),
                observable_residuals=obs_map,
                max_observable_abs_error=max_oa,
                max_observable_rel_error=max_or,
                subspace_leakage=leak,
            )

        pullback_dict = {
            "two_ion_vacuum_shift_meV": 2.0 * float(ion_res.ground_energy_raw_meV),
            "sw2_reference_JKGamma_meV": {
                "J": float(sw_ref.J_meV),
                "K": float(sw_ref.K_meV),
                "Gamma": float(sw_ref.Gamma_meV),
                "Gamma_prime": float(sw_ref.Gamma_prime_meV),
            },
            "operator_dictionary": proj.operator_dictionary.to_summary_dict(),
        }
        return cls(
            reduction_kind="fock_cluster_to_spin_exchange",
            parent_description=f"2-Ion {ion_res.spec.shell} Fock-Space Cluster Exact Löwdin (U={u_coul:g} meV, {axis}-bond)",
            effective_description=f"2nd-Order Schrieffer-Wolff Pseudospin S={proj.effective_spin:g} Exchange Dimer",
            control_parameter_name="hopping_scale_alpha",
            small_parameter_formula="||alpha * t_0||_2 / U_meV",
            theoretical_error_order=2,
            operating_control_value=float(hopping_scale_operating),
            default_sequence=hopping_scale_sequence,
            operator_pullback_dictionary=pullback_dict,
            point_evaluator=_eval_hop_scale,
            effective_model_object=sw_ref,
            energy_scale_floor=max(1.0e-4, u_coul),
        )


# ============================================================================
# 3. `ResidualCoupling` Engine A: Inter-Cluster CPT / RPA Susceptibility
# ============================================================================


@dataclass(frozen=True)
class ClusterPerturbationResult:
    """
    CPT / RPA inter-cluster magnetic dressing result (`StageKind.SUBSPACE_PROJECTION`, `is_exact=False`),
    auditing Stoner magnetic ordering instabilities `lambda_max(T) >= 1`.
    """

    stage_kind: StageKind
    is_exact: bool
    temperatures_K: np.ndarray
    q_vectors: np.ndarray
    chi_bare_emu_per_mol: np.ndarray  # (n_T, n_q, 3, 3) static bare cluster tensor
    chi_cpt_emu_per_mol: np.ndarray  # (n_T, n_q, 3, 3) dressed static tensor
    chi_cpt_q0_emu_per_mol: np.ndarray  # (n_T, 3, 3) uniform q = 0 bulk susceptibility
    chi_cpt_q0_iso_emu_per_mol: np.ndarray  # (n_T,)
    stoner_max_eigenvalue_vs_T: np.ndarray  # (n_T,) max_{q, alpha} eig(-chi_0^{1/2} J_tilde(q) chi_0^{1/2})
    ordering_q_index_vs_T: np.ndarray  # (n_T,) int64
    estimated_neel_temperature_K: float | None
    is_paramagnetic_stable: bool
    omegas_meV: np.ndarray | None = None
    chi_dyn_cpt_ion_muB2_per_meV: np.ndarray | None = None  # optional (n_T, 3, 3, n_q, n_omega) complex128
    sqw_cpt_tensor_muB2_per_meV: np.ndarray | None = None  # optional FDT-reconstructed S_{ab}^{CPT}(q, w; T)
    warnings: Tuple[str, ...] = ()

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "stage_kind": self.stage_kind.value,
            "is_exact": False,
            "temperatures_K": self.temperatures_K.tolist(),
            "q_vectors": self.q_vectors.tolist(),
            "chi_cpt_q0_iso_emu_per_mol": self.chi_cpt_q0_iso_emu_per_mol.tolist(),
            "stoner_max_eigenvalue_vs_T": self.stoner_max_eigenvalue_vs_T.tolist(),
            "estimated_neel_temperature_K": self.estimated_neel_temperature_K,
            "is_paramagnetic_stable": bool(self.is_paramagnetic_stable),
            "has_dynamical_cpt": self.chi_dyn_cpt_ion_muB2_per_meV is not None,
            "warnings": list(self.warnings),
        }


def _panels(start: float, end: float, size: float, largest: float) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [start, end], in panels whose size doubles from `size` up to `largest`."""
    edges = [start]
    while edges[-1] < end:
        edges.append(min(edges[-1] + min(size, largest), end))
        size *= 2.0
    x, w = np.polynomial.legendre.leggauss(10)
    middle, half = 0.5 * np.add(edges[1:], edges[:-1])[:, None], 0.5 * np.diff(edges)[:, None]
    return (middle + half * x).ravel(), (half * w).ravel()


# The sum over t = 0, dt, 2 dt, ... of exp(i x t / dt) is cot(x / 2) i / 2 + 1 / 2, the integral over dt is i / x. Values on both sides of t = 0 with
# these weights, sum_k c_k sin(k x) = cot(x / 2) / 4 - 1 / (2 x), take away the difference up to the order x^7.
_ON_BOTH_SIDES = np.array([-252769.0, 68119.0, -13221.0, 1248.5]) / 3628800.0


def _summands_of_the_times(values: np.ndarray, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    `(y, t)` with `int_0^t_max dt exp(i z t) f(t) = sum_j y_j exp(i z t_j)`, from the `values` of f at equidistant `times`, `(3, 3, ..., n_times)`.

    `f(-t) = -f(t)^dagger` holds for every response, a sum of `i R exp(-i E t)` with Hermitian matrices R. So the values on both sides of
    t = 0 are known, and the error for one line is 1e-7 of its contribution at `|z - E| dt = 0.5` and 1e-4 at 1.
    """
    step = float(times[1] - times[0]) if times.size > 1 else 1.0
    sums, sides = values * step, _ON_BOTH_SIDES.size
    sums[..., 0] *= 0.5
    if times.size <= sides + 3:
        sums[..., -1] *= 0.5
        return sums, times
    sums[..., 1 : sides + 1] -= step * _ON_BOTH_SIDES * values[..., 1 : sides + 1]
    sums[..., -3:] *= [23.0 / 24.0, 7.0 / 6.0, 3.0 / 8.0]  # Gregory
    before = -step * _ON_BOTH_SIDES * np.conj(np.swapaxes(values[..., 1 : sides + 1], 0, 1))
    return np.concatenate([before[..., ::-1], sums], axis=-1), np.concatenate([-times[sides:0:-1], times])


def _change_by_the_exchange(response: np.ndarray, times: np.ndarray, exchange: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    What the exchange `J(q)` `(n_q, 3, 3)` between clusters adds to their response `X(t)` `(3, 3, n_q, n_times)`, in the form of
    `_summands_of_the_times`.

    The response of the coupled clusters is `D(t) = X(t) - int_0^t ds X(t - s) J D(s)`. Up to the last time it does not depend on anything
    later: so nothing of the end of the times enters here, however far the exchange moves the lines. The equation is solved as
    `D(z) = [1 + X(z) J]^-1 X(z)` on the line `Im z = 15 / t_max`, for times three times as long, of which the first third counts.
    """
    sums, points = _summands_of_the_times(response, times)
    if times.size < 2:
        return np.zeros_like(sums), points
    step, height = float(times[1] - times[0]), 15.0 / float(times[-1])
    size = 1 << math.ceil(math.log2(3 * times.size + 64))
    padded = np.zeros((*sums.shape[:-1], size), dtype=np.complex128)
    padded[..., np.rint(points / step).astype(int)] = sums * np.exp(-height * points)  # negative times count from the end
    bare = np.moveaxis(np.fft.ifft(padded, axis=-1) * size, (0, 1), (2, 3))  # (n_q, size, 3, 3)
    change = np.linalg.solve(np.eye(3) + bare @ exchange[:, None], bare) - bare
    points = step * np.arange(-16, times.size)  # the corrections at t = 0 spread a little to negative times
    change = (np.fft.fft(np.moveaxis(change, (2, 3), (0, 1)), axis=-1) / size)[..., np.arange(-16, times.size)] * np.exp(height * points)
    change[..., -3:] *= [23.0 / 24.0, 7.0 / 6.0, 3.0 / 8.0]
    return change, points


def _dynamics_of_coupled_clusters(run: Any, exchange: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    `chi(q, w; T)` and `S(q, w; T)` of coupled clusters, both of shape `(n_T, 3, 3, n_q, n_omega)`, from a dynamics run of one cluster and
    `exchange`, `J(q)` of shape (n_q, 3, 3), and the doubt about `S` at each temperature, as a part of its largest value. Every value depends
    on its own frequency alone.

    The exchange moves the lines of the response without broadening (`_change_by_the_exchange`). Each of them then gets the Gaussian width
    `eta` of the run at its new place, and in `S = -i (D - D^dag) / (1 - exp(-w / T))` its own thermal factor. (With the broadened `chi_0` in
    `[1 + chi_0 J]^-1 chi_0`, a line that leaves its old width becomes arbitrarily narrow.) As `D` is analytic above the real axis, the
    integral over the frequencies of the lines is taken along `Im z = height`. `S` is the sum of `F = i [D(0) - D(z)] / (1 - exp(-z / T))`, of
    its Hermitian conjugate, and of the elastic line, whose weight is `T [D_static - D(0)]`. The integral of F passes the poles
    `z = 2 pi i n T` below the height. The change of `S` by the exchange is added to the spectrum of the run.

    At low temperature, poles lie so low that `chi_0(z)` needs what comes after the last time. It is known to the second order in `z`; twice
    the size of this second term in `S` is the doubt. On 1400 random coupled clusters that were not used to choose this (T = 1e-4 J to 3 J, up
    to 0.97 of the coupling that orders them, eta * t_max = 2.6 and 4) the error of `S` was below 7 % (in all but four below 5 %) where the
    doubt was below 3 %, and at most 1.3 times the doubt up to a doubt of 30 % (1.7 times for dimers at up to 0.999 of that coupling). Beyond
    30 % it can be many times larger than the doubt.
    """
    times, omegas, eta, one = run.times_meV_inv, run.omegas_meV, float(run.eta_broadening_meV), np.eye(3)
    last = float(times[-1])
    static, moving = (np.moveaxis(run._chi_static_tensor[k], 3, 1) for k in (0, 2))  # chi_static and chi(w -> 0), (n_T, n_q, 3, 3)
    static_change, moving_change = (np.linalg.solve(one + x @ exchange, x) - x for x in (static, moving))
    response = _response_in_time(run.wightman_tensor_qt, run._wightman_tensor_neg_qt)
    chi, spectrum = np.zeros((*static.shape[:2], omegas.size, 3, 3), dtype=np.complex128), run.sqw_tensor.transpose(0, 3, 4, 1, 2).copy()
    doubt = np.zeros(static.shape[0])
    order = np.argsort(omegas)
    for ti, t in enumerate(KB_MEV_PER_K * run.temperatures_K):
        bare, points = _summands_of_the_times(response[ti], times)
        change, later_points = _change_by_the_exchange(response[ti], times, exchange)

        def of_cluster(factors: np.ndarray) -> np.ndarray:  # the sum over the times, (n_q, n_factors, 3, 3) or (n_q, 3, 3)
            return np.moveaxis(bare @ factors, (0, 1), (-2, -1))

        # The times after the last one add exp(-y t_max) [B - y int_(t_max)^inf B dt + ...] at z = i y, with B(t) = int_t^inf X ds. The
        # integral of B over all times, int_0^inf t X dt, has no Hermitian part.
        behind = moving[ti] - of_cluster(np.ones(points.size))
        first_moment, smooth = (of_cluster(points * f) for f in (1.0, np.cos(0.5 * math.pi * points / last) ** 2))
        later = 0.5 * (smooth - np.swapaxes(smooth.conj(), -1, -2)) - last * behind - first_moment
        first = 2.0 * math.pi * float(t)
        best = eta * min(max(eta * last, 0.5), 3.0)
        n = int(best / first)
        height = min(max(best, (n + 0.25) * first if n else 0.0), (n + 0.75) * first)
        poles, residues = first * np.arange(1, min(n, 400) + 1), np.full(min(n, 400), first)
        if n > 400:  # the sum over the others as an integral
            far, sizes = _panels(400.5 * first, (n + 0.5) * first, 100.0 * first, 0.5 * eta)
            poles, residues = np.concatenate([poles, far]), np.concatenate([residues, sizes])
        at_poles = of_cluster(np.exp(-np.outer(points, poles))) + np.exp(-poles * last)[:, None, None] * behind[:, None]
        rough = np.linalg.solve(one + at_poles @ exchange[:, None], at_poles) - at_poles
        at_poles -= (poles * np.exp(-poles * last) / (1.0 + poles * last))[:, None, None] * later[:, None]
        at_poles = np.linalg.solve(one + at_poles @ exchange[:, None], at_poles) - at_poles
        nodes, weights = _panels(0.0, float(np.max(np.abs(omegas), initial=0.0)) + 9.0 * eta, float(t), 1.5 * eta)
        nodes, weights = np.concatenate([-nodes[::-1], nodes]), np.concatenate([weights[::-1], weights])
        empty = -nodes / t > 700.0
        weights = weights * np.where(empty, 0.0, -1.0j / np.expm1(np.where(empty, 1.0, -(nodes + 1.0j * height) / t)))
        together = max(200, 4_000_000 // max(later_points.size, 9 * static.shape[1]))  # nodes in one block, for the memory
        blocks = np.searchsorted(nodes, omegas[order]) // together
        for part in (order[blocks == block] for block in np.unique(blocks)):
            w = omegas[part]
            near = (nodes > w[0] - 9.0 * eta) & (nodes < w[-1] + 9.0 * eta)
            z = nodes[near] + 1.0j * height
            for sums, at in ((bare, points), (change, later_points)):
                window = np.exp(-0.5 * (eta * at) ** 2)[:, None] * np.exp(1.0j * np.outer(at, w))
                chi[ti][:, part] += np.moveaxis(sums @ window, (0, 1), (2, 3))
            moved = np.concatenate([np.moveaxis(change @ np.exp(1.0j * np.outer(later_points, z)), (0, 1), (2, 3)), at_poles], axis=1)
            line = np.exp(-0.5 * ((w[:, None] - np.concatenate([z, 1.0j * poles])) / eta) ** 2) / (math.sqrt(2.0 * math.pi) * eta)
            line *= np.concatenate([weights[near], -residues])
            half = np.moveaxis(np.tensordot(line, moving_change[ti][:, None] - moved, axes=(1, 1)), 0, 1)
            elastic = math.sqrt(2.0 * math.pi) / eta * np.exp(-0.5 * (w / eta) ** 2) * float(t)
            at_rest = elastic[:, None, None] * (static_change - moving_change)[ti][:, None]
            spectrum[ti][:, part] += half + np.swapaxes(half.conj(), -1, -2) + at_rest
            second = np.tensordot(line[:, z.size :], rough - at_poles, axes=(1, 1))
            doubt[ti] = max(doubt[ti], 4.0 * float(np.max(np.abs(second))))  # S holds it and its conjugate
    doubt /= np.maximum(np.max(np.abs(spectrum), axis=(1, 2, 3, 4), initial=0.0), 1.0e-300)
    return chi.transpose(0, 3, 4, 1, 2), _project_hermitian_3x3_psd(spectrum).transpose(0, 3, 4, 1, 2), doubt


def _per_cent(part: float) -> str:
    """A part of 1 as a percentage with two digits."""
    return f"{float(f'{100.0 * float(part):.2g}'):g} %"


def _same_points(given: Any, known: Any) -> bool:
    """Whether two lists of q points are the same; missing components count as zero."""
    a, b = (np.asarray(x, dtype=np.float64) for x in (given, known))
    a, b = (x[:, None] if x.ndim == 1 else x for x in (a, b))
    if a.shape[0] != b.shape[0]:
        return False
    width = max(a.shape[1], b.shape[1])
    a, b = (np.pad(x, ((0, 0), (0, width - x.shape[1]))) for x in (a, b))
    return bool(np.allclose(a, b, rtol=0.0, atol=1.0e-6))


def _sites_of_bond(
    bond: Tuple[Any, ...], delta: np.ndarray, positions: np.ndarray, scale: float, numbers: Tuple[int, ...]
) -> Tuple[int, int] | None:
    """
    The sites (a, b) that the bond `(delta, J)` or `(delta, J, a, b)` between two clusters joins: a in the first cluster, b in the one
    displaced by `delta`, as rows of `positions`. None if it couples every site with its image: a cluster of one site, or one that lies
    across `delta`. The bond names the sites by their `numbers` in the full lattice.
    """
    n = int(positions.shape[0])
    if len(bond) == 4:
        a, b = int(bond[2]), int(bond[3])
        if a not in numbers or b not in numbers:
            sites = f"0 to {n - 1}" if numbers == tuple(range(n)) else ", ".join(str(x) for x in numbers)
            raise ValueError(f"Bond between the sites {a} and {b}, but the cluster has the sites {sites}.")
        return numbers.index(a), numbers.index(b)
    if n == 1:
        return None
    length = float(np.linalg.norm(delta))
    direction = delta / max(length, 1.0e-30)
    along = positions @ direction
    across = float(np.max(np.linalg.norm(positions - np.outer(along, direction), axis=1)))
    if float(np.max(np.abs(along))) <= 1.0e-6 * scale:
        return None
    last, first = (np.flatnonzero(np.abs(along - x) <= 1.0e-6 * scale) for x in (np.max(along), np.min(along)))
    behind = length > float(np.ptp(along)) + 1.0e-6 * scale  # the next cluster begins behind the last site: coupled end to end
    if across > 1.0e-6 * scale or (behind and max(last.size, first.size) > 1):
        raise ValueError(
            "Ambiguous inter-cluster bond (delta, J) without explicit site indices on a multi-dimensional cluster: provide 4-element bond "
            "tuples (delta, J, site_a, site_b) specifying which cluster sites are coupled."
        )
    return (int(last[0]), int(first[0])) if behind else None


def _stoner_eigenvalue(chi: np.ndarray, j_tilde: np.ndarray) -> float:
    """Largest eigenvalue of `-chi^(1/2) J chi^(1/2)` for a static Hermitian 3 x 3 `chi` and the exchange `J(q)`: from 1 on, the coupled clusters order."""
    values, vectors = np.linalg.eigh(chi)
    root = (vectors * np.sqrt(np.maximum(0.0, values))[None, :]) @ vectors.conj().T
    stoner = -root @ j_tilde @ root
    return float(np.max(np.linalg.eigvalsh(0.5 * (stoner + stoner.conj().T))))


def _as_g_tensor(given: Any) -> np.ndarray:
    """A g tensor given as one number, as its diagonal, or in full."""
    g = np.asarray(given, dtype=np.float64)
    if g.ndim == 0:
        return float(g) * np.eye(3, dtype=np.float64)
    return np.diag(g) if g.shape == (3,) else g.reshape(3, 3)


def _in_magnetic_moments(run: Any, g: np.ndarray) -> Any:
    """The dynamics run of the spins as one of the moments `m = g S`, as far as the response of coupled clusters needs it."""

    def turned(x: np.ndarray, left: np.ndarray = g) -> np.ndarray:
        return np.einsum("ac,tcd...,bd->tab...", left, x, left)

    static, error, moving = run._chi_static_tensor
    return dataclasses.replace(
        run,
        observable="magnetic_moment",
        wightman_tensor_qt=turned(run.wightman_tensor_qt),
        _wightman_tensor_neg_qt=turned(run._wightman_tensor_neg_qt),
        sqw_tensor=turned(run.sqw_tensor),
        _chi_static_tensor=(turned(static), turned(error, np.abs(g)), turned(moving)),
    )


_ONLY_ISOTROPIC_PAIRS = (
    "This result has no site-resolved susceptibility. For a pair of spins 1/2 its gap gives the staggered part, but only if the exchange is "
    "isotropic and antiferromagnetic, no field acts and g_tensor is that of the result, which is not so here. "
    "Solve the pair with method='exact_sector_lehmann'."
)


def cluster_perturbation_susceptibility(
    cluster_chi_or_result: Any,
    inter_cluster_bonds: Sequence[Tuple[Any, ...]],
    *,
    cluster_num_sites: int | None = None,
    bonds_normalization: str = "per_cluster",
    temperatures_K: Sequence[float] | np.ndarray | None = None,
    q_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
    g_tensor: np.ndarray | Sequence[Sequence[float]] | float | None = None,
    exchange_acts_on: str = "spin",
    strict: bool = True,
) -> ClusterPerturbationResult:
    """
    Dresses exact or MPS cluster magnetic susceptibilities `chi_0` with residual inter-cluster
    exchange `V_inter = (1/2) sum_{R, delta} S_R^T J_delta S_{R + delta}` via CPT / RPA:

        `chi_CPT^{ion}(q, w; T) = [I_3 + chi_0^{ion}(q, w; T) J_tilde^{ion}(q)]^{-1} chi_0^{ion}(q, w; T)`,

    where `J_cluster(q) = sum_{delta} J_delta exp(+i q . delta)` sums the inter-cluster exchange
    linking cluster `R` to neighbor cluster `R + delta` (`J_delta > 0` = antiferromagnetic!), paired
    with the sublattice site projection `P_q = [exp(+i q . r_s) I_3]_s / sqrt(N_cluster)` so that
    `chi(q) = (1 / N_cluster) sum_{a,b} exp(-i q . r_a) chi_{a,b}(q) exp(+i q . r_b)` with
    `J_{a,b}(q) = sum_{delta} J_{delta,a,b} exp(+i q . delta)`.
    Each bond entry in `inter_cluster_bonds` may be given either as:
      - `(delta, J_delta, site_a, site_b)` (recommended for multi-site / 2D / 3D clusters): links
        site `site_a` in cluster `R` to site `site_b` in cluster `R + delta` with coupling `J_delta`, or
      - `(delta, J_delta)`: unambiguous for 1-site clusters, purely transverse bonds orthogonal to
        the cluster plane, or 1D collinear chains coupled end-to-end; refused for in-plane bonds on
        multi-dimensional clusters where site pairing is ambiguous. A transverse bond couples every site with its image, each pair with
        `J_delta / N_cluster`.
    The sites are named by their numbers in the lattice of the specification, in which removed sites count as well.
    Without a site-resolved `chi_{a,b}` the formula above has one mode at each q. The phase of a bond in it is that of the vector
    `delta + r_b - r_a` between the coupled sites, which is taken from the positions of a dynamics run; for an array `chi_0(q)`, give this
    vector as `delta`.
    For scalar (single-site or uniform) RPA, `J^{ion}(q) = J_cluster(q) / N_cluster` normalizes to
    per-ion coupling (`bonds_normalization="per_cluster"`, default) to match per-ion molar `chi_0^{ion}`
    (`emu / (mol ion)`):
      - `cluster_num_sites`: number of magnetic ions `N_cluster` inside the reference cluster.
        Automatically inferred from `cluster_chi_or_result.num_sites` when a solver result object
        (`SingleIon` `1`, dimer `2`, etc.) is supplied; defaults to `1` for raw `ndarray` inputs
        unless `cluster_num_sites` is passed explicitly. Pass `bonds_normalization="per_ion"` if
        `inter_cluster_bonds` has already been pre-divided by `N_cluster`.
      - `exchange_acts_on="spin"` (default): `mu = g S => J_tilde^{ion}(q) = (g^{-1})^T J^{ion}(q) g^{-1}`
        [`meV / mu_B^2`], reproducing exact Curie-Weiss `k_B Theta_CW = -(z_perp S(S+1) / 3) J_perp` at `q = 0`.
      - `exchange_acts_on="moment"`: `V_inter` is already written in `mu_B` dipole units (`J_tilde = J^{ion}`).
      - `g_tensor`: by default that of the result, for a dynamics run also one for each site. For a result without one, the default is 2.
      - A Van Vleck susceptibility of the result is a polarization beside the spins. An exchange between the spins does not reach it, so it
        is added to the dressed susceptibility; an exchange between the moments dresses it with the rest. Ions with crystal-field levels have
        no g tensor: every exchange couples their whole moments.

    Accepts:
      - Raw `(n_T, 3, 3)` or `(n_T, n_q, 3, 3)` static molar `chi_0` arrays [in `emu / mol`], complex ones too: `chi_0(q)` of a cluster
        without an inversion center (for instance with a Dzyaloshinskii-Moriya exchange) is Hermitian with an imaginary antisymmetric part,
      - `FTLMResult`, `PurificationResult`, `METTSResult`, `SectorThermalResult`, `MultiLevelCEFLatticeResult`,
      - `FiniteTDynamicsResult` (dressing **both** static `q`-resolved susceptibility AND full 3x3
        frequency-dependent dynamical `chi(q, omega; T)` + FDT `S_{ab}^{CPT}(q, omega; T)`!), of the moments or of the spins. The values of
        the result are those of the moments in both cases.
        `q_vectors` are those of the run. The static part comes from the levels or times of the run, so it does not depend on the broadening
        of the spectrum. For the dynamical part, the formula above is used without broadening; each line of the coupled clusters then has
        the width `eta_broadening_meV` of the run at its own energy, and in `S` its own thermal factor. The values at one frequency do not
        depend on the other frequencies of the run. At low temperature and close to the ordering, `S` next to `w = 0` needs a long
        `t_max_meV_inv`; a warning says so where it may be wrong by more than 5 %. The statistical error of a TPQ run goes on to the coupled
        clusters, close to the ordering several times larger.

    The susceptibilities of the result (`chi_bare_emu_per_mol`, `chi_cpt_emu_per_mol`) are the real symmetric parts; the imaginary
    antisymmetric part of `chi_0(q)` enters the dressed response, the largest eigenvalue and the ordering temperature.
    """
    # Resolve the bare static cluster susceptibility & cluster ion count N_cluster
    run: Any = None  # a dynamics run, which gives the dynamical chi_0(q, w; T) too
    inferred_n_sites = int(getattr(cluster_chi_or_result, "num_sites", 1) or 1)
    n_cluster = int(cluster_num_sites) if cluster_num_sites is not None else max(1, inferred_n_sites)
    if n_cluster < 1:
        raise ValueError(f"cluster_num_sites must be >= 1, got {n_cluster}.")
    norm_mode = str(bonds_normalization).strip().lower()
    if norm_mode == "per_cluster":
        bond_ion_div = float(n_cluster)
    elif norm_mode == "per_ion":
        bond_ion_div = 1.0
    else:
        raise ValueError(
            f"Unknown bonds_normalization {bonds_normalization!r}; expected 'per_cluster' or 'per_ion'."
        )

    ex_mode = str(exchange_acts_on).strip().lower()
    if ex_mode not in ("spin", "moment", "magnetic_moment", "mu_b"):
        raise ValueError(f"Unknown exchange_acts_on {exchange_acts_on!r}; expected 'spin' or 'moment'.")
    between_spins = ex_mode == "spin"

    warnings: List[str] = []
    dimer_staggered_delta_meV: float | None = None
    site_chi_raw = getattr(cluster_chi_or_result, "site_resolved_chi_tensor_ion_meV_inv", None)
    site_chi_arr: np.ndarray | None = (
        np.asarray(site_chi_raw, dtype=np.float64)
        if site_chi_raw is not None
        and np.asarray(site_chi_raw).ndim == 5
        and np.asarray(site_chi_raw).shape[1] == n_cluster
        and np.asarray(site_chi_raw).shape[2] == n_cluster
        else None
    )
    if hasattr(cluster_chi_or_result, "chi_kubo_tensor_emu_per_mol"):
        temps = np.asarray(cluster_chi_or_result.temperatures_K, dtype=np.float64).reshape(-1)
        chi_q0_mol = np.asarray(cluster_chi_or_result.chi_kubo_tensor_emu_per_mol, dtype=np.float64)
        chi_0 = chi_q0_mol[:, None, :, :] / CHI_ION_MEV_TO_EMU_PER_MOL  # q-independent single-cluster / q_par=0 tensor
        # Fallback for spin-1/2 dimer solved by SectorResolvedThermalSolver without site_resolved_chi_tensor
        if (
            site_chi_arr is None
            and n_cluster == 2
            and int(getattr(cluster_chi_or_result, "total_hilbert_dim", 0) or 0) == 4
            and hasattr(cluster_chi_or_result, "sector_labels")
            and hasattr(cluster_chi_or_result, "sector_ground_energies_meV")
        ):
            s_lbls = tuple(getattr(cluster_chi_or_result, "sector_labels"))
            s_e0 = np.asarray(getattr(cluster_chi_or_result, "sector_ground_energies_meV"), dtype=np.float64)
            e_sz0 = None
            e_sz_p2 = None
            e_sz_m2 = None
            for idx_s, lbl in enumerate(s_lbls):
                sl = str(lbl)
                if "2Sz=+0" in sl or "2Sz=0" in sl:
                    e_sz0 = float(s_e0[idx_s])
                elif "2Sz=+2" in sl or "2Sz=2" in sl:
                    e_sz_p2 = float(s_e0[idx_s])
                elif "2Sz=-2" in sl:
                    e_sz_m2 = float(s_e0[idx_s])
            if e_sz0 is not None and e_sz_p2 is not None and e_sz_m2 is not None:
                gap = e_sz_p2 - e_sz0
                # J S_1.S_2 has the levels -3 J / 4 and J / 4 (three times); their sum is not zero with another exchange or a staggered field.
                if gap <= 0.0 or max(abs(e_sz_p2 - e_sz_m2), abs(e_sz0 + 3.0 * e_sz_p2)) > 1.0e-6 * gap:
                    raise ValueError(_ONLY_ISOTROPIC_PAIRS)
                dimer_staggered_delta_meV = gap
    elif hasattr(cluster_chi_or_result, "chi_kubo_sum_rule_tensor_emu_per_mol"):
        run = cluster_chi_or_result
        if run._wightman_tensor_neg_qt is None:
            raise ValueError(f"chi_0(q) has all three spin components, but the dynamics run has only {', '.join(run.components)}. Repeat it with all.")
        temps = np.asarray(run.temperatures_K, dtype=np.float64).reshape(-1)
        if q_vectors is None:
            q_vectors = run.q_vectors
        elif not _same_points(q_vectors, run.q_vectors):
            raise ValueError(
                "q_vectors differ from those of the dynamics run, and chi_0(q) of its cluster is known only there. "
                "Leave q_vectors out, or repeat the run with these q_vectors."
            )
        if not run._is_ti_cluster and len(set(run._compact_source_sites or range(n_cluster))) < n_cluster:
            warnings.append(
                "The run has the correlations of chosen source sites only, and the sites of its cluster are not equivalent: the coupled clusters "
                "are wrong by the difference to the mean over all sites. Repeat the run with source_sites='all'."
            )
        chi_0 = np.moveaxis(run._chi_static_tensor[0], 3, 1)  # from the levels or times of the run, without the broadening of its spectrum
    else:
        if temperatures_K is None:
            raise ValueError("temperatures_K is required when passing a raw susceptibility ndarray.")
        temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        arr = np.asarray(cluster_chi_or_result, dtype=np.complex128)
        if arr.ndim == 3 and arr.shape[1:] == (3, 3):
            chi_0 = arr[:, None, :, :] / CHI_ION_MEV_TO_EMU_PER_MOL
        elif arr.ndim == 4 and arr.shape[2:] == (3, 3):
            chi_0 = arr / CHI_ION_MEV_TO_EMU_PER_MOL
        else:
            raise ValueError(
                f"Expected raw susceptibility shape (n_T, 3, 3) or (n_T, n_q, 3, 3), got {arr.shape}."
            )

    if not inter_cluster_bonds:
        raise ValueError("inter_cluster_bonds must contain at least one (delta_vec, J_matrix_meV) pair.")
    for bond in inter_cluster_bonds:
        if len(bond) not in (2, 4):
            raise ValueError(f"A bond is (delta, J) or (delta, J, site_a, site_b), got {len(bond)} entries: {bond!r}.")
    d0 = np.asarray(inter_cluster_bonds[0][0], dtype=np.float64).reshape(-1)
    sp_dim = int(d0.size)

    if q_vectors is None:
        if sp_dim == 1:
            qs = np.linspace(0.0, math.pi, 17, dtype=np.float64)[:, None]
        else:
            # Include Gamma (0) and standard commensurate ordering points (pi, 0), (0, pi), (pi, pi)
            pts = [[0.0] * sp_dim]
            for mask in range(1, 1 << min(sp_dim, 3)):
                pts.append([math.pi if ((mask >> d_i) & 1) else 0.0 for d_i in range(sp_dim)])
            qs = np.asarray(pts, dtype=np.float64)
    else:
        qs = np.asarray(q_vectors, dtype=np.float64)
        if qs.ndim == 1:
            qs = qs[:, None]

    n_t = int(temps.size)
    n_q = int(qs.shape[0])
    if chi_0.shape[1] == 1 and n_q > 1:
        chi_0 = np.broadcast_to(chi_0, (n_t, n_q, 3, 3)).copy()
    elif chi_0.shape[1] != n_q:
        raise ValueError(
            f"Cluster susceptibility q-count {chi_0.shape[1]} != q_vectors count {n_q}."
        )

    # The g tensor of every site: the given one, else that of the result
    known_g = getattr(cluster_chi_or_result, "g_tensor" if run is None else "_site_g_tensors", None)
    of_spins = run is None or known_g is not None  # an ion with crystal-field levels has no g tensor
    known_g = None if known_g is None else np.asarray(known_g, dtype=np.float64).reshape(-1, 3, 3)
    if known_g is not None and len(known_g) != n_cluster:
        if np.max(np.ptp(known_g, axis=0)) > 1.0e-12:
            raise ValueError(f"The g tensors of the {len(known_g)} sites of the cluster differ: leave cluster_num_sites out.")
        known_g = known_g[:1]
    g_sites = 2.0 * np.eye(3, dtype=np.float64)[None] if known_g is None else known_g
    spin_run = run is not None and read_observable(run.observable) == "spin"
    if g_tensor is not None:
        g_sites = _as_g_tensor(g_tensor)[None]
        if not (between_spins or spin_run or dimer_staggered_delta_meV is not None):
            warnings.append("g_tensor is not used: the exchange couples the magnetic moments, and chi_0 is that of the moments.")
        elif known_g is not None and not np.allclose(g_sites, known_g, rtol=1.0e-4, atol=1.0e-4):
            warnings.append("Supplied g_tensor differs from the g_tensor stored on the cluster solver result.")
    elif known_g is None and between_spins and (run is not None or hasattr(cluster_chi_or_result, "chi_kubo_tensor_emu_per_mol")):
        warnings.append(
            "Cluster result does not carry g_tensor and no g_tensor was supplied; "
            "assuming default isotropic g = 2.0 for spin-to-moment conversion."
        )
    g_sites = np.broadcast_to(g_sites, (n_cluster, 3, 3))
    to_moment = np.eye(3, dtype=np.float64)  # from the operators of chi_0 to the moments
    if spin_run:
        if between_spins:
            to_moment = g_sites[0]
        else:
            run = _in_magnetic_moments(run, g_sites[0])
            chi_0 = np.moveaxis(run._chi_static_tensor[0], 3, 1)
    # The exchange couples the operators of chi_0 as O_a . J_ab O_b, with S = g^-1 m where chi_0 is that of the moments
    to_spin = np.broadcast_to(np.eye(3, dtype=np.float64), (n_cluster, 3, 3))
    if between_spins and not spin_run:
        if np.min(np.linalg.svd(g_sites, compute_uv=False)) <= 1.0e-9 * np.max(np.abs(g_sites)):
            raise ValueError(
                "An exchange between the spins needs the response of all spin components. With a singular g tensor, the susceptibility of the "
                "magnetic moments does not contain it: use a dynamics run with observable='spin', or exchange_acts_on='moment'."
            )
        to_spin = np.linalg.inv(g_sites)

    # Van Vleck part (n_T, 3, 3): under an exchange between spins it stays beside them, under one between moments it is a part of chi_0. Of an
    # ion with crystal-field levels, the exchange couples the whole moment.
    van_vleck = np.zeros((n_t, 3, 3), dtype=np.float64)
    for name in ("_van_vleck_chi_emu_per_mol", "chi_vv_tensor_emu_per_mol", "van_vleck_chi_added_emu_per_mol"):
        if getattr(cluster_chi_or_result, name, None) is not None:
            van_vleck = van_vleck + np.asarray(getattr(cluster_chi_or_result, name), dtype=np.float64) / CHI_ION_MEV_TO_EMU_PER_MOL
    if run is None:
        chi_0 = chi_0 - van_vleck[:, None]
    beside = van_vleck if between_spins and of_spins else np.zeros_like(van_vleck)
    inside = van_vleck - beside
    chi_0 = chi_0 + inside[:, None]

    # Build Hermitian J_tilde(q) = (g^{-1})^T [sum_delta J_delta exp(+i q . delta)] g^{-1} [meV / mu_B^2, or meV for chi_0 of the spins]
    j_tilde_q = np.zeros((n_q, 3, 3), dtype=np.complex128)
    # Build intra-cluster N x N sublattice J_tilde_sub(q) [shape (n_q, 3N, 3N)] when site-resolved chi is available
    use_sublattice_rpa = (site_chi_arr is not None) or (dimer_staggered_delta_meV is not None)
    sub_dim = 3 * n_cluster
    j_tilde_sub_q = np.zeros((n_q, sub_dim, sub_dim), dtype=np.complex128) if use_sublattice_rpa else None

    # Resolve intra-cluster site positions (N_cluster, sp_dim) before processing inter-cluster bonds
    raw_pos = getattr(cluster_chi_or_result, "site_positions", None)
    if raw_pos is None and run is not None:
        raw_pos = getattr(cluster_chi_or_result, "_site_positions", None)  # those of chi_0(q) of the run
    if (
        site_chi_arr is not None
        and n_cluster >= 2
        and raw_pos is None
        and bool(np.any(np.linalg.norm(qs, axis=1) > 1.0e-12))
    ):
        raise ValueError(
            "Cannot evaluate cluster_perturbation_susceptibility at q != 0 without explicit site_positions "
            "on the cluster result."
        )
    pos_mat = np.zeros((n_cluster, sp_dim), dtype=np.float64)
    if raw_pos is not None:
        rp = np.asarray(raw_pos, dtype=np.float64)
        if rp.ndim == 2 and rp.shape[0] == n_cluster:
            nc_copy = min(sp_dim, rp.shape[1])
            pos_mat[:, :nc_copy] = rp[:, :nc_copy] - rp[0:1, :nc_copy]
        else:
            pos_mat[:, 0] = np.arange(n_cluster, dtype=np.float64)
    else:
        pos_mat[:, 0] = np.arange(n_cluster, dtype=np.float64)

    site_numbers = tuple(getattr(cluster_chi_or_result, "site_numbers", None) or ())
    if len(site_numbers) != n_cluster:
        site_numbers = tuple(range(n_cluster))
    pos_scale = max(float(np.max(np.linalg.norm(pos_mat, axis=1))), 1.0)
    knows_q = run is not None and not use_sublattice_rpa and np.shape(raw_pos)[:1] == (n_cluster,)  # chi_0(q) of a dynamics run
    if not (use_sublattice_rpa or knows_q) and any(len(b) == 4 and (n_cluster > 1 or b[2] != 0 or b[3] != 0) for b in inter_cluster_bonds):
        warnings.append(
            "The sites named in the bonds are not used: the cluster result has no site-resolved susceptibility. Each displacement is taken "
            "as the vector between the two coupled sites."
            + ("" if n_cluster > 1 else " The cluster counts as one site: give cluster_num_sites if it has more.")
        )
    for bond_item in inter_cluster_bonds:
        delta_raw, j_raw = bond_item[0], bond_item[1]
        dv = np.asarray(delta_raw, dtype=np.float64).reshape(-1)
        if dv.size != qs.shape[1]:
            raise ValueError(f"Bond displacement dim {dv.size} != q_vectors dim {qs.shape[1]}.")
        ja = np.asarray(j_raw, dtype=np.float64)
        jm_raw = (
            float(ja) * np.eye(3, dtype=np.float64)
            if ja.ndim == 0
            else (np.diag(ja) if ja.shape == (3,) else ja.reshape(3, 3))
        )
        ph = np.exp(1j * (qs @ dv))
        between = _sites_of_bond(bond_item, dv, pos_mat, pos_scale, site_numbers) if use_sublattice_rpa or knows_q else None
        if between is not None and knows_q:
            # chi_0(q) contains the phases of the sites, so J(q) has that of the vector between the two sites of the bond.
            jm_tilde = to_spin[between[0]].T @ jm_raw @ to_spin[between[1]] / bond_ion_div
            j_tilde_q += np.exp(1j * (qs @ (dv + pos_mat[between[1]] - pos_mat[between[0]])))[:, None, None] * jm_tilde[None, :, :]
        else:
            jm_tilde = np.mean(np.swapaxes(to_spin, 1, 2) @ jm_raw @ to_spin, axis=0) / bond_ion_div
            j_tilde_q += ph[:, None, None] * jm_tilde[None, :, :]
        if j_tilde_sub_q is not None:
            # For per_ion normalization, jm_raw was pre-divided by n_cluster; restore site-level bond strength
            jm_site = jm_raw * (float(n_cluster) if norm_mode == "per_ion" else 1.0)
            if between is not None:
                sa, sb = between
                jm_site_tilde = to_spin[sa].T @ jm_site @ to_spin[sb]
                j_tilde_sub_q[:, 3 * sa : 3 * sa + 3, 3 * sb : 3 * sb + 3] += (
                    ph[:, None, None] * jm_site_tilde[None, :, :]
                )
            else:
                # Transverse / cubic inter-cluster bond: couples every sublattice identically with J / N_cluster
                for s_i in range(n_cluster):
                    j_tilde_sub_q[:, 3 * s_i : 3 * s_i + 3, 3 * s_i : 3 * s_i + 3] += (
                        ph[:, None, None] * jm_tilde[None, :, :]
                    )
    j_tilde_q = 0.5 * (j_tilde_q + np.swapaxes(j_tilde_q.conj(), -1, -2))
    if j_tilde_sub_q is not None:
        j_tilde_sub_q = 0.5 * (j_tilde_sub_q + np.swapaxes(j_tilde_sub_q.conj(), -1, -2))

    def in_emu_per_mol(chi: np.ndarray, ti: int) -> np.ndarray:  # of the moments, with the Van Vleck part that the exchange does not reach
        return CHI_ION_MEV_TO_EMU_PER_MOL * (to_moment @ np.real(chi) @ to_moment.T + beside[ti])

    chi_bare_tq_mol = np.stack([in_emu_per_mol(chi_0[ti], ti) for ti in range(n_t)])
    chi_0 = np.asarray(chi_0, dtype=np.complex128)
    chi_0 = 0.5 * (chi_0 + np.swapaxes(chi_0.conj(), -1, -2))  # Hermitian: (n_T, n_q, 3, 3)

    eye3 = np.eye(3, dtype=np.complex128)
    eye_sub = np.eye(sub_dim, dtype=np.complex128)
    chi_cpt_tq_mol = np.zeros((n_t, n_q, 3, 3), dtype=np.float64)
    stoner_max = np.zeros(n_t, dtype=np.float64)
    ord_q_idx = np.zeros(n_t, dtype=np.int64)
    error_of_chi_0 = np.zeros(chi_0.shape) if run is None else np.moveaxis(run._chi_static_tensor[1], 3, 1)
    part = np.zeros(n_t, dtype=np.float64)  # the error of chi_0 at each temperature, as a part of its largest value

    if use_sublattice_rpa and j_tilde_sub_q is not None:
        g2_mat = g_sites[0] @ g_sites[0].T
        for ti in range(n_t):
            if site_chi_arr is not None:
                chi_sub = site_chi_arr[ti].transpose(0, 2, 1, 3).reshape(sub_dim, sub_dim)
            else:
                assert dimer_staggered_delta_meV is not None
                delta_d = float(dimer_staggered_delta_meV)
                kT_mev = KB_MEV_PER_K * float(temps[ti])
                e_min = min(0.0, delta_d)
                w0 = math.exp((e_min - 0.0) / kT_mev)
                wt = math.exp((e_min - delta_d) / kT_mev)
                z_d = w0 + 3.0 * wt
                if abs(delta_d) > 1.0e-9:
                    chi_minus_ion = g2_mat * ((w0 - wt) / (z_d * delta_d))
                else:
                    chi_minus_ion = g2_mat * (w0 / (z_d * kT_mev))
                chi_plus_ion = np.real(chi_0[ti, 0]) - inside[ti]
                # The uniform part is known twice, from the result and from the gap: another g tensor or a D vector makes the two differ.
                of_the_gap = g2_mat * (wt / (z_d * kT_mev))
                if np.max(np.abs(chi_plus_ion - of_the_gap)) > 1.0e-6 * np.max(np.abs(of_the_gap)) + 1.0e-9 * np.max(np.abs(chi_minus_ion)):
                    raise ValueError(_ONLY_ISOTROPIC_PAIRS)
                c_00 = 0.5 * (chi_plus_ion + chi_minus_ion)
                c_01 = 0.5 * (chi_plus_ion - chi_minus_ion)
                chi_sub = np.block([[c_00, c_01], [c_01, c_00]])

            chi_sub = chi_sub + np.kron(np.eye(n_cluster), inside[ti])
            ew_s, ev_s = np.linalg.eigh(0.5 * (chi_sub + chi_sub.T))
            c_sub_sqrt = (ev_s * np.sqrt(np.maximum(0.0, ew_s))[None, :]) @ ev_s.T

            best_lam = -1.0e30
            best_iq = 0
            for iq in range(n_q):
                # Projection matrix P_q (3N x 3): [exp(i q . r_s) I_3]_s / sqrt(N)
                p_q = np.vstack(
                    [np.exp(1j * float(np.dot(qs[iq], pos_mat[s_i]))) * eye3 for s_i in range(n_cluster)]
                ) / math.sqrt(float(n_cluster))
                c0_q = np.real(p_q.conj().T @ chi_sub @ p_q)
                chi_bare_tq_mol[ti, iq] = in_emu_per_mol(0.5 * (c0_q + c0_q.T), ti)

                m_stoner = -c_sub_sqrt @ j_tilde_sub_q[iq] @ c_sub_sqrt
                m_stoner = 0.5 * (m_stoner + m_stoner.conj().T)
                lam_q = float(np.max(np.linalg.eigvalsh(m_stoner)))
                if lam_q > best_lam:
                    best_lam = lam_q
                    best_iq = iq

                if lam_q < 0.999999:
                    denom_sub = eye_sub + chi_sub.astype(np.complex128) @ j_tilde_sub_q[iq]
                    c_dr_sub = np.linalg.solve(denom_sub, chi_sub.astype(np.complex128))
                    c_dr_q = p_q.conj().T @ c_dr_sub @ p_q
                    c_herm = 0.5 * (c_dr_q + c_dr_q.conj().T)
                    chi_cpt_tq_mol[ti, iq] = in_emu_per_mol(c_herm, ti)
                else:
                    chi_cpt_tq_mol[ti, iq] = np.full((3, 3), np.nan, dtype=np.float64)

            stoner_max[ti] = best_lam
            ord_q_idx[ti] = best_iq
    else:
        if n_cluster >= 2:
            warnings.append(
                f"Multi-site cluster (N_cluster={n_cluster}) lacks an intra-cluster site-resolved "
                "chi_ab tensor; scalar/uniform cluster RPA omits intra-cluster staggered modes."
                + (
                    " If the cluster conserves S^z, the result of SectorResolvedThermalSolver gives the static part with all of them."
                    if knows_q and run.local_dim == 2 and n_cluster <= 6
                    else ""
                )
            )
        dressed, grown = np.zeros_like(chi_0), np.zeros(chi_0.shape)
        for ti in range(n_t):
            best_lam = -1.0e30
            best_iq = 0
            for iq in range(n_q):
                c0_ion = chi_0[ti, iq]
                lam_q = _stoner_eigenvalue(c0_ion, j_tilde_q[iq])
                if lam_q > best_lam:
                    best_lam = lam_q
                    best_iq = iq

                denom_mat = eye3 + c0_ion @ j_tilde_q[iq]
                if lam_q < 0.999999:
                    c_dressed = np.linalg.solve(denom_mat, c0_ion)
                    dressed[ti, iq] = 0.5 * (c_dressed + c_dressed.conj().T)
                    chi_cpt_tq_mol[ti, iq] = in_emu_per_mol(dressed[ti, iq], ti)
                    growth = np.abs(np.linalg.inv(denom_mat))  # an error of chi_0 grows on both sides, without limit at the ordering
                    grown[ti, iq] = growth @ error_of_chi_0[ti, iq] @ growth.T
                else:
                    chi_cpt_tq_mol[ti, iq] = np.full((3, 3), np.nan, dtype=np.float64)

            stoner_max[ti] = best_lam
            ord_q_idx[ti] = best_iq
        part, part_dressed = (
            np.max(e, axis=(1, 2, 3)) / np.maximum(np.max(np.abs(x), axis=(1, 2, 3)), 1.0e-300) for x, e in ((chi_0, error_of_chi_0), (dressed, grown))
        )  # fmt: skip
        short = int(np.argmax(np.maximum(part, part_dressed)))
        if max(part[short], part_dressed[short]) > 0.03:
            coupled = f", that of the coupled clusters, and S(q, w) next to w = 0, by {_per_cent(part_dressed[short])}" if part_dressed[short] > 0.0 else ""
            warnings.append(
                f"The times of the dynamics run are short for the temperature {float(temps[short]):.4g} K: the static chi_0(q) may be wrong by "
                f"{_per_cent(part[short])}{coupled}. Use a longer t_max_meV_inv, or exact_lehmann_dynamical_spin_correlations."
            )

    # Estimate mean-field / CPT Néel ordering temperature T_N^{CPT} via linear interpolation in 1 / lambda_max(T)
    # (exact for Curie-Weiss 1/lambda(T) ~ T/T_N). Return None if T_N lies outside [T.min(), T.max()].
    t_neel: float | None = None
    t_order = np.argsort(temps)  # ascending T
    t_asc = temps[t_order]
    s_asc = stoner_max[t_order]
    for k in range(len(t_asc) - 1):
        s_lo, s_hi = float(s_asc[k]), float(s_asc[k + 1])
        if (s_lo >= 1.0 and s_hi < 1.0) or (s_lo < 1.0 and s_hi >= 1.0):
            if s_lo > 1.0e-15 and s_hi > 1.0e-15:
                inv_lo, inv_hi = 1.0 / s_lo, 1.0 / s_hi
                d_inv = inv_hi - inv_lo
                frac = (1.0 - inv_lo) / d_inv if abs(d_inv) > 1.0e-15 else 0.0
            else:
                ds = s_hi - s_lo
                frac = (1.0 - s_lo) / ds if abs(ds) > 1.0e-15 else 0.0
            t_neel = float(t_asc[k] + frac * (t_asc[k + 1] - t_asc[k]))
            break

    stable = bool(np.all(stoner_max < 1.0))
    if not stable:
        bad_i = int(np.argmax(stoner_max))
        q_ord = qs[int(ord_q_idx[bad_i])].tolist()
        tn_note = (
            f" (estimated T_N^CPT ~ {t_neel:.3f} K)"
            if t_neel is not None
            else (f" (T_N^CPT > {float(t_asc[-1]):g} K, above highest queried temperature)" if np.all(s_asc >= 1.0) else "")
        )
        msg = (
            f"CPT/RPA Stoner ordering instability lambda_max = {stoner_max[bad_i]:.4f} >= 1.0 "
            f"at T = {temps[bad_i]:g} K, q_ord = {q_ord}"
            + tn_note
            + "; paramagnetic RPA breaks down in the ordered phase."
        )
        if stoner_max[bad_i] * (1.0 - part[bad_i]) < 1.0:
            msg += (
                f" But the times of the dynamics run are short for this temperature: chi_0(q) may be wrong by {_per_cent(part[bad_i])}, and the "
                "clusters may not order at all. Use a longer t_max_meV_inv, or exact_lehmann_dynamical_spin_correlations."
            )
        warnings.append(msg)
        if strict:
            raise ProjectionRefusalError(msg)

    chi_dyn_cpt: np.ndarray | None = None
    sqw_cpt: np.ndarray | None = None
    if run is not None and stable:
        # With a polarization V inside, the other moments feel the exchange J (1 + V J)^-1, and the whole moment is (1 + V J)^-1 times theirs
        # plus V (1 + J V)^-1 times the field.
        constant = inside[0]
        screened = np.linalg.solve(np.eye(3) + j_tilde_q @ constant, j_tilde_q)
        outer = np.linalg.inv(np.eye(3) + constant @ j_tilde_q)
        chi_dyn_cpt, sqw_cpt, doubt = _dynamics_of_coupled_clusters(run, screened)
        outer = to_moment @ outer
        chi_dyn_cpt, sqw_cpt = (np.einsum("qac,tcdqw,qbd->tabqw", outer, x, outer.conj()) for x in (chi_dyn_cpt, sqw_cpt))
        chi_dyn_cpt += np.moveaxis(outer @ constant + beside[0], 0, 2)[None, ..., None]
        worst = int(np.argmax(doubt))
        if doubt[worst] > 0.03:
            warnings.append(
                f"The times of the dynamics run up to {float(run.times_meV_inv[-1]):.3g} meV^-1 are short for the temperature {float(temps[worst]):.4g} K: "
                f"next to w = 0, S(q, w) of the coupled clusters may be wrong by {_per_cent(doubt[worst])} of its largest value"
                f"{' or more' if doubt[worst] > 0.3 else ''}. Use a longer t_max_meV_inv."
            )

    q0_idx = int(np.argmin(np.linalg.norm(qs, axis=1)))
    chi_q0 = chi_cpt_tq_mol[:, q0_idx, :, :]
    chi_q0_iso = np.trace(chi_q0, axis1=1, axis2=2) / 3.0

    return ClusterPerturbationResult(
        stage_kind=StageKind.SUBSPACE_PROJECTION,
        is_exact=False,
        temperatures_K=temps,
        q_vectors=qs,
        chi_bare_emu_per_mol=chi_bare_tq_mol,
        chi_cpt_emu_per_mol=chi_cpt_tq_mol,
        chi_cpt_q0_emu_per_mol=chi_q0,
        chi_cpt_q0_iso_emu_per_mol=chi_q0_iso,
        stoner_max_eigenvalue_vs_T=stoner_max,
        ordering_q_index_vs_T=ord_q_idx,
        estimated_neel_temperature_K=t_neel,
        is_paramagnetic_stable=stable,
        omegas_meV=(None if run is None else run.omegas_meV),
        chi_dyn_cpt_ion_muB2_per_meV=chi_dyn_cpt,
        sqw_cpt_tensor_muB2_per_meV=sqw_cpt,
        warnings=tuple(warnings),
    )


# ============================================================================
# 4. `ResidualCoupling` Engine B: 1st + 2nd-Order SW Perturbative Projection
# ============================================================================


@dataclass(frozen=True)
class PerturbativeResidualResult:
    """
    1st- and 2nd-order Takahashi / Schrieffer-Wolff effective Hamiltonian and dressed operator
    pullback on the lowest `keep_dim` eigenstates of `H_0` under residual coupling `V`.
    """

    stage_kind: StageKind
    is_exact: bool
    full_dim: int
    keep_dim: int
    unperturbed_gap: float
    offdiag_coupling_norm: float
    perturbation_ratio_v_over_gap: float
    h_eff_1st_order: np.ndarray  # (keep_dim, keep_dim)
    h_eff_2nd_order: np.ndarray  # (keep_dim, keep_dim)
    dressed_subspace_isometry: np.ndarray  # (full_dim, keep_dim) U_SW with U_SW^dag U_SW == I
    pulled_back_observables_1st: Dict[str, np.ndarray]
    pulled_back_observables_2nd: Dict[str, np.ndarray]
    exact_low_eigenvalues: np.ndarray
    eff_1st_eigenvalues: np.ndarray
    eff_2nd_eigenvalues: np.ndarray
    spectrum_max_err_1st: float
    spectrum_max_err_2nd: float
    subspace_leakage_exact: float
    observable_ground_errors_1st: Dict[str, float]
    observable_ground_errors_2nd: Dict[str, float]
    warnings: Tuple[str, ...]

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "stage_kind": self.stage_kind.value,
            "is_exact": False,
            "full_dim": int(self.full_dim),
            "keep_dim": int(self.keep_dim),
            "unperturbed_gap": float(self.unperturbed_gap),
            "offdiag_coupling_norm": float(self.offdiag_coupling_norm),
            "perturbation_ratio_v_over_gap": float(self.perturbation_ratio_v_over_gap),
            "spectrum_max_err_1st": float(self.spectrum_max_err_1st),
            "spectrum_max_err_2nd": float(self.spectrum_max_err_2nd),
            "subspace_leakage_exact": float(self.subspace_leakage_exact),
            "observable_ground_errors_1st": dict(self.observable_ground_errors_1st),
            "observable_ground_errors_2nd": dict(self.observable_ground_errors_2nd),
            "warnings": list(self.warnings),
        }


def project_residual_perturbation(
    h0: np.ndarray,
    v_residual: np.ndarray,
    *,
    keep_dim: int,
    observables: Mapping[str, np.ndarray] | None = None,
    degeneracy_tol: float = 1.0e-7,
    max_perturbation_ratio: float = 0.45,
    strict: bool = True,
) -> PerturbativeResidualResult:
    """
    Projects `H = H_0 + V` onto the lowest `keep_dim` eigenstates `P_0` of `H_0` via 1st- and
    2nd-order Takahashi / Schrieffer-Wolff perturbation theory, constructing the polar-orthonormalized
    dressed basis `U_SW` for 2nd-order observable pullback `O_eff^{(2)} = U_SW^dag O U_SW` and
    measuring exact residuals against full `(H_0 + V)` diagonalization.
    """
    h0_m = np.asarray(h0, dtype=np.complex128)
    v_m = np.asarray(v_residual, dtype=np.complex128)
    if h0_m.ndim != 2 or h0_m.shape[0] != h0_m.shape[1] or v_m.shape != h0_m.shape:
        raise ValueError(f"h0 and v_residual must be matching square matrices (got {h0_m.shape}, {v_m.shape}).")
    d_full = int(h0_m.shape[0])
    dk = int(keep_dim)
    if dk < 1 or dk >= d_full:
        raise ValueError(f"keep_dim must satisfy 1 <= keep_dim < full_dim ({d_full}), got {dk}.")

    h0_h = 0.5 * (h0_m + h0_m.conj().T)
    v_h = 0.5 * (v_m + v_m.conj().T)
    ew0, ev0 = np.linalg.eigh(h0_h)
    e_p = np.asarray(ew0[:dk], dtype=np.float64)
    e_q = np.asarray(ew0[dk:], dtype=np.float64)
    p_vecs = ev0[:, :dk]
    q_vecs = ev0[:, dk:]

    gap0 = float(e_q[0] - e_p[-1])
    if gap0 <= float(degeneracy_tol):
        raise ProjectionRefusalError(
            f"keep_dim = {dk} cuts across a degenerate or gapless manifold of H_0 "
            f"(E_{dk} - E_{dk - 1} = {gap0:.3e} <= {degeneracy_tol:.1e})."
        )

    v_pp = p_vecs.conj().T @ v_h @ p_vecs
    v_qp = q_vecs.conj().T @ v_h @ p_vecs  # (d_full - dk, dk)
    off_norm = float(np.linalg.norm(v_qp, ord=2))
    ratio = off_norm / gap0
    warnings: List[str] = []
    if ratio > float(max_perturbation_ratio):
        msg = (
            f"Perturbation ratio ||Q V P||_2 / Delta E_0 = {ratio:.3f} exceeds "
            f"max_perturbation_ratio = {max_perturbation_ratio:.2f}."
        )
        warnings.append(msg)
        if strict:
            raise ProjectionRefusalError(msg)

    h_eff_1 = np.diag(e_p.astype(np.complex128)) + 0.5 * (v_pp + v_pp.conj().T)
    # Energy denominators D_{alpha, a} = E_alpha^{(0)} - E_a^{(0)} > 0
    denom_qa = e_q[:, None] - e_p[None, :]  # (d_q, dk)
    s_gen_qp = v_qp / denom_qa  # 1st-order SW generator block <alpha | S_1 | a> = -V_{alpha, a} / (E_alpha - E_a)
    sw2_corr = -0.5 * (v_qp.conj().T @ s_gen_qp + s_gen_qp.conj().T @ v_qp)
    h_eff_2 = 0.5 * ((h_eff_1 + sw2_corr) + (h_eff_1 + sw2_corr).conj().T)

    # 1st-order Schrieffer-Wolff dressed subspace vectors: |a_dress> = |a> - sum_alpha |alpha> V_{alpha,a} / (E_alpha - E_a)
    # Polar orthonormalization U_SW = U_raw (U_raw^dag U_raw)^{-1/2} preserves O(V^2 / Delta^2) norm normalization!
    u_raw = p_vecs - q_vecs @ s_gen_qp
    u_l, _, vh_r = np.linalg.svd(u_raw, full_matrices=False)
    u_sw = u_l @ vh_r

    obs_in = dict(observables or {})
    pb_1: Dict[str, np.ndarray] = {}
    pb_2: Dict[str, np.ndarray] = {}
    for name, op_raw in obs_in.items():
        op_m = np.asarray(op_raw, dtype=np.complex128).reshape(d_full, d_full)
        o1 = p_vecs.conj().T @ op_m @ p_vecs
        o2 = u_sw.conj().T @ op_m @ u_sw
        pb_1[str(name)] = o1
        pb_2[str(name)] = o2

    # Exact full-space audit against H_0 + V
    ew_full, ev_full = np.linalg.eigh(h0_h + v_h)
    # Match the dk eigenstates with maximum overlap onto P_0 (robust against level crossings far above P_0)
    ov_p = p_vecs.conj().T @ ev_full
    w_p = np.sum(np.abs(ov_p) ** 2, axis=0)
    sel = np.sort(np.argsort(w_p)[::-1][:dk])
    ew_ex = np.sort(np.asarray(ew_full[sel], dtype=np.float64))
    psi_ex = ev_full[:, sel]
    leak_ex = max(0.0, float(1.0 - np.sum(w_p[sel]) / float(dk)))

    ew1, u1_e = np.linalg.eigh(h_eff_1)
    ew2, u2_e = np.linalg.eigh(h_eff_2)
    err_sp_1 = float(np.max(np.abs(ew1 - ew_ex)))
    err_sp_2 = float(np.max(np.abs(ew2 - ew_ex)))

    # Ground-state (or degenerate ground-manifold trace-averaged) observable audit
    g_deg = int(np.sum((ew_ex - ew_ex[0]) <= max(1.0e-9, float(degeneracy_tol))))
    g_deg = max(1, min(dk, g_deg))
    psi_g_ex = ev_full[:, np.argsort(ew_full)[:g_deg]]
    u1_g = u1_e[:, :g_deg]
    u2_g = u2_e[:, :g_deg]

    obs_err_1: Dict[str, float] = {}
    obs_err_2: Dict[str, float] = {}
    for name, op_raw in obs_in.items():
        op_m = np.asarray(op_raw, dtype=np.complex128).reshape(d_full, d_full)
        val_ex = float(np.real(np.trace(psi_g_ex.conj().T @ op_m @ psi_g_ex))) / float(g_deg)
        val_1 = float(np.real(np.trace(u1_g.conj().T @ pb_1[str(name)] @ u1_g))) / float(g_deg)
        val_2 = float(np.real(np.trace(u2_g.conj().T @ pb_2[str(name)] @ u2_g))) / float(g_deg)
        obs_err_1[str(name)] = abs(val_1 - val_ex)
        obs_err_2[str(name)] = abs(val_2 - val_ex)

    return PerturbativeResidualResult(
        stage_kind=StageKind.SUBSPACE_PROJECTION,
        is_exact=False,
        full_dim=d_full,
        keep_dim=dk,
        unperturbed_gap=gap0,
        offdiag_coupling_norm=off_norm,
        perturbation_ratio_v_over_gap=ratio,
        h_eff_1st_order=h_eff_1,
        h_eff_2nd_order=h_eff_2,
        dressed_subspace_isometry=u_sw,
        pulled_back_observables_1st=pb_1,
        pulled_back_observables_2nd=pb_2,
        exact_low_eigenvalues=ew_ex,
        eff_1st_eigenvalues=np.asarray(ew1, dtype=np.float64),
        eff_2nd_eigenvalues=np.asarray(ew2, dtype=np.float64),
        spectrum_max_err_1st=err_sp_1,
        spectrum_max_err_2nd=err_sp_2,
        subspace_leakage_exact=leak_ex,
        observable_ground_errors_1st=obs_err_1,
        observable_ground_errors_2nd=obs_err_2,
        warnings=tuple(warnings),
    )


def _richardson_asymptotic_order_from_errors(
    u_values: Sequence[float],
    errors: Sequence[float],
) -> Tuple[float | None, float | None, List[float]]:
    """
    Estimates the asymptotic scaling exponent `p` in `err(U) ~ C / U^p` from local log-log slopes
    with one Richardson extrapolation step.
    """
    u_arr = [float(u) for u in u_values]
    e_arr = [float(e) for e in errors]
    if len(u_arr) < 2 or any(u <= 0.0 for u in u_arr) or any(e <= 0.0 for e in e_arr):
        return None, None, []
    loc: List[float] = []
    for i in range(len(u_arr) - 1):
        du = math.log(u_arr[i + 1] / u_arr[i])
        if abs(du) <= 1.0e-15:
            continue
        loc.append(-math.log(e_arr[i + 1] / e_arr[i]) / du)
    if not loc:
        return None, None, []
    if len(loc) == 1:
        return float(loc[0]), None, loc
    p_ext = 2.0 * loc[-1] - loc[-2]
    p_err = abs(loc[-1] - loc[-2])
    return float(p_ext), float(p_err), loc


def compare_hubbard_and_tj_strong_coupling(
    *,
    lx: int = 2,
    ly: int = 2,
    n_layers: int = 2,
    bc_x: str = "open",
    bc_y: str = "open",
    t: float = 1.0,
    t_prime: float = 0.0,
    t_perp: float = 0.8,
    J_perp_bare: float = 0.4,
    V_intra: float = 0.0,
    V_perp: float = 0.0,
    alpha_nn: float = 1.0,
    n_holes: int = 2,
    U_sequence: Sequence[float] = (32.0, 64.0, 128.0, 256.0),
    include_three_site: bool = True,
    compute_pair_binding: bool = True,
) -> Dict[str, Any]:
    """
    Quantitative head-to-head comparison of a parent doped Hubbard(-Heisenberg) model against its
    2nd-order Schrieffer-Wolff `t-J` (+ optional 3-site correlated hopping) model across a finite-`U`
    sequence `U_sequence`.

    Tracks:
      1. Ground-state energy per site `E_0 / N` (`O(t^3/U^2)` with 3-site terms vs `O(t^2/U)` without),
      2. 2-hole pair-binding energy `Delta_pair = E_0(N-2) + E_0(N) - 2 E_0(N-1)` (unitarily invariant
         eigenvalue combination -> `O(t^3/U^2)` with 3-site terms vs `O(t^2/U)` without),
      3. Connected superconducting pair correlations (`pair_interband_BA_conn`,
         `pair_interlayer_nonlocal_nn_mean`, `pair_intralayer_parallel_disjoint_mean`) and spin
         correlations, documenting the `O(t/U)` bare-operator Schrieffer-Wolff rotation residual
         `P_0 [i S, O] P_0` alongside monotonic `1/U -> 0` convergence.
    """
    from .fermion import FermionicLatticeModel
    from .multilayer_hubbard import MultilayerHubbardModel
    from .tj_model import TJLatticeModel, compute_tj_pair_binding

    nx, ny, nl = int(lx), int(ly), int(n_layers)
    n_sites = nx * ny * nl
    nh = int(n_holes)
    if not (0 <= nh <= n_sites):
        raise ValueError(f"n_holes={nh} must satisfy 0 <= n_holes <= {n_sites}")
    u_seq = sorted(float(u) for u in U_sequence)
    if not u_seq or any(u <= 0.0 for u in u_seq):
        raise ValueError("U_sequence must be non-empty with strictly positive values.")

    def _run_hubbard_ed(uv: float, holes: int) -> Dict[str, Any]:
        ne = n_sites - holes
        nu = (ne + (ne & 1)) // 2
        nd = ne - nu
        if nl >= 2:
            mh = MultilayerHubbardModel(
                lx=nx,
                ly=ny,
                n_layers=nl,
                bc_x=bc_x,
                bc_y=bc_y,
                t=float(t),
                t_prime=float(t_prime),
                t_perp=float(t_perp),
                U=uv,
                J_perp=float(J_perp_bare),
                V_intra=float(V_intra),
                V_perp=float(V_perp),
                n_up=nu,
                n_down=nd,
            )
            return dict(mh.exact_sector_ed(compute_gap=False, use_cpp=True))
        if ny == 1:
            fh = FermionicLatticeModel(
                "hubbard_1d",
                n_sites=nx,
                bc=bc_x,
                t=float(t),
                t_prime=float(t_prime),
                U=uv,
                V=float(V_intra),
                n_up=nu,
                n_down=nd,
            )
        else:
            fh = FermionicLatticeModel(
                "hubbard_2d",
                n_sites=n_sites,
                l1=nx,
                l2=ny,
                bc_x=bc_x,
                bc_y=bc_y,
                t=float(t),
                t_perp=float(t),
                t_prime=float(t_prime),
                U=uv,
                V=float(V_intra),
                n_up=nu,
                n_down=nd,
            )
        return dict(fh.exact_sector_ed(compute_gap=False))

    def _make_tj(uv: float, holes: int) -> TJLatticeModel:
        ne = n_sites - holes
        nu = (ne + (ne & 1)) // 2
        nd = ne - nu
        j_in = 4.0 * (float(t) ** 2) / uv
        jp_in = 4.0 * (float(t_prime) ** 2) / uv
        j_perp_tot = (float(J_perp_bare) + 4.0 * (float(t_perp) ** 2) / uv) if nl >= 2 else None
        v_perp_eff = (float(V_perp) + 0.25 * float(alpha_nn) * float(J_perp_bare)) if nl >= 2 else None
        return TJLatticeModel(
            lx=nx,
            ly=ny,
            n_layers=nl,
            bc_x=bc_x,
            bc_y=bc_y,
            t=float(t),
            t_prime=float(t_prime),
            t_perp=(float(t_perp) if nl >= 2 else None),
            J=j_in,
            J_prime=jp_in,
            J_perp=j_perp_tot,
            V_intra=float(V_intra),
            V_perp=v_perp_eff,
            alpha_nn=float(alpha_nn),
            include_three_site=bool(include_three_site),
            U_parent=uv,
            n_up=nu,
            n_down=nd,
        )

    records: List[Dict[str, Any]] = []
    for uv in u_seq:
        rh = _run_hubbard_ed(uv, nh)
        tj_m = _make_tj(uv, nh)
        rt = dict(tj_m.exact_sector_ed(compute_gap=False, compute_pairing=(nh >= 2), use_cpp=True))
        e_hub = float(rh["energy"]) / float(n_sites)
        e_tj = float(rt["energy_per_site"])
        rec: Dict[str, Any] = {
            "U": uv,
            "energy_per_site_hubbard": e_hub,
            "energy_per_site_tj": e_tj,
            "energy_per_site_abs_err": abs(e_hub - e_tj),
        }

        if compute_pair_binding and nh == 2:
            e0_h = float(_run_hubbard_ed(uv, 0)["energy"])
            e1_h = float(_run_hubbard_ed(uv, 1)["energy"])
            e2_h = float(rh["energy"])
            pb_hub = e2_h + e0_h - 2.0 * e1_h
            pb_tj = float(compute_tj_pair_binding(tj_m)["pair_binding_energy"])
            rec["pair_binding_hubbard"] = pb_hub
            rec["pair_binding_tj"] = pb_tj
            rec["pair_binding_abs_err"] = abs(pb_hub - pb_tj)

        if nl >= 2:
            rec["spin_rung_hubbard"] = float(rh["mean_interlayer_rung_spin_corr"])
            rec["spin_rung_tj"] = float(rt["mean_interlayer_rung_spin_corr"])
            rec["spin_rung_abs_err"] = abs(rec["spin_rung_hubbard"] - rec["spin_rung_tj"])
            rec["spin_inplane_hubbard"] = float(rh["mean_intralayer_nn_spin_corr"])
            rec["spin_inplane_tj"] = float(rt["mean_intralayer_nn_spin_corr"])
            rec["spin_inplane_abs_err"] = abs(rec["spin_inplane_hubbard"] - rec["spin_inplane_tj"])
            if nh >= 2:
                for key in (
                    "pair_interband_BA_conn",
                    "pair_interlayer_nonlocal_nn_mean",
                    "pair_intralayer_parallel_disjoint_mean",
                ):
                    if rh.get(key) is not None and rt.get(key) is not None:
                        vh, vt = float(rh[key]), float(rt[key])
                        rec[f"{key}_hubbard"] = vh
                        rec[f"{key}_tj"] = vt
                        rec[f"{key}_abs_err"] = abs(vh - vt)
        records.append(rec)

    e_ord, e_ord_err, e_loc = _richardson_asymptotic_order_from_errors(
        u_seq, [r["energy_per_site_abs_err"] for r in records]
    )
    out: Dict[str, Any] = {
        "cluster": [nx, ny, nl],
        "n_holes": nh,
        "include_three_site": bool(include_three_site),
        "U_sequence": u_seq,
        "points": records,
        "energy_order": e_ord,
        "energy_order_err": e_ord_err,
        "energy_local_orders": e_loc,
        "theoretical_energy_order": 2 if (include_three_site or nh == 0) else 1,
    }
    if compute_pair_binding and nh == 2:
        pb_ord, pb_ord_err, pb_loc = _richardson_asymptotic_order_from_errors(
            u_seq, [r["pair_binding_abs_err"] for r in records]
        )
        out["pair_binding_order"] = pb_ord
        out["pair_binding_order_err"] = pb_ord_err
        out["pair_binding_local_orders"] = pb_loc
        out["theoretical_pair_binding_order"] = 2 if include_three_site else 1
    if nl >= 2 and nh >= 2 and all("pair_interband_BA_conn_abs_err" in r for r in records):
        pc_ord, pc_ord_err, pc_loc = _richardson_asymptotic_order_from_errors(
            u_seq, [r["pair_interband_BA_conn_abs_err"] for r in records]
        )
        out["pair_correlation_order"] = pc_ord
        out["pair_correlation_order_err"] = pc_ord_err
        out["pair_correlation_local_orders"] = pc_loc
        out["operator_dressing_note"] = (
            "Undressed bare pair operators evaluated in the Schrieffer-Wolff basis carry an O(t/U) "
            "unitary-rotation correction P_0[iS, O]P_0 even when the 3-site Hamiltonian is O((t/U)^2) exact."
        )
    return out
