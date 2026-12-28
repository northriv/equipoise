# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Classical Nucleation Theory (3D homogeneous & heterogeneous wetting cap), Kolmogorov-Johnson-
Mehl-Avrami (JMAK) Time-Temperature-Transformation (TTT) diagrams, and Cahn-Scheil additivity
Continuous-Cooling-Transformation (CCT) critical quench cooling rate solver in pure Python + NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .phase_stability import KB_EV_PER_K


def _check_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return f


def _check_positive_finite(val: float, name: str) -> float:
    f = _check_finite(val, name)
    if f <= 0.0:
        raise ValueError(f"{name} must be strictly positive finite, got {val!r}.")
    return f


def heterogeneous_wetting_factor(contact_angle_deg: float) -> float:
    """
    Classical spherical-cap heterogeneous nucleation shape factor:
        f(theta) = (2 + cos(theta)) * (1 - cos(theta))^2 / 4,   theta in [0, 180] deg.
    """
    th = _check_finite(contact_angle_deg, "contact_angle_deg")
    if th < 0.0 or th > 180.0:
        raise ValueError(f"contact_angle_deg must lie in [0, 180], got {th}.")
    c = math.cos(math.radians(th))
    return float(0.25 * (2.0 + c) * ((1.0 - c) ** 2))


@dataclass(frozen=True)
class TTTPoint:
    """3D CNT nucleation, Wilson-Frenkel growth, and JMAK isothermal transformation times at one `T`."""

    temperature_K: float
    driving_force_eV_per_atom: float
    critical_radius_angstrom: float
    nucleation_barrier_eV: float
    nucleation_barrier_over_kBT: float
    zeldovich_factor: float
    nucleation_rate_per_m3_s: float
    growth_velocity_m_per_s: float
    avrami_exponent: float
    jmak_rate_k_per_s: float
    time_to_1pct_s: float
    time_to_50pct_s: float
    time_to_99pct_s: float
    log_jmak_rate_k: float = -math.inf


def evaluate_cnt_jmak_point(
    *,
    temperature_K: float,
    equilibrium_temperature_K: float,
    transformation_enthalpy_eV_per_atom: float,
    interfacial_energy_eV_per_angstrom2: float,
    atomic_volume_angstrom3: float,
    diffusion_activation_eV: float,
    attempt_frequency_Hz: float = 1.0e13,
    contact_angle_deg: float = 180.0,
    driving_force_eV_per_atom_fn: Optional[Callable[[float], float]] = None,
    preexisting_nuclei_per_m3: Optional[float] = None,
) -> TTTPoint:
    """
    Evaluate 3D Classical Nucleation Theory (Turnbull-Fisher) + Wilson-Frenkel growth + JMAK
    isothermal transformation times at `temperature_K < equilibrium_temperature_K`.
    """
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    t_eq = _check_positive_finite(equilibrium_temperature_K, "equilibrium_temperature_K")
    dh_at = _check_positive_finite(transformation_enthalpy_eV_per_atom, "transformation_enthalpy_eV_per_atom")
    gamma = _check_positive_finite(interfacial_energy_eV_per_angstrom2, "interfacial_energy_eV_per_angstrom2")
    omega_a3 = _check_positive_finite(atomic_volume_angstrom3, "atomic_volume_angstrom3")
    e_diff = _check_finite(diffusion_activation_eV, "diffusion_activation_eV")
    if e_diff < 0.0:
        raise ValueError("diffusion_activation_eV must be non-negative.")
    nu0 = _check_positive_finite(attempt_frequency_Hz, "attempt_frequency_Hz")
    f_het = heterogeneous_wetting_factor(contact_angle_deg)

    if driving_force_eV_per_atom_fn is not None:
        dg_at = _check_finite(driving_force_eV_per_atom_fn(t_k), "driving_force_eV_per_atom_fn")
    else:
        dg_at = dh_at * (t_eq - t_k) / t_eq

    if dg_at <= 0.0:
        return TTTPoint(
            temperature_K=t_k,
            driving_force_eV_per_atom=float(dg_at),
            critical_radius_angstrom=math.inf,
            nucleation_barrier_eV=math.inf,
            nucleation_barrier_over_kBT=math.inf,
            zeldovich_factor=0.0,
            nucleation_rate_per_m3_s=0.0,
            growth_velocity_m_per_s=0.0,
            avrami_exponent=(3.0 if preexisting_nuclei_per_m3 is not None else 4.0),
            jmak_rate_k_per_s=0.0,
            time_to_1pct_s=math.inf,
            time_to_50pct_s=math.inf,
            time_to_99pct_s=math.inf,
        )

    kbt = KB_EV_PER_K * t_k
    dg_vol = dg_at / omega_a3  # eV / A^3
    r_star = 2.0 * gamma / dg_vol
    dg_star = f_het * (16.0 * math.pi * (gamma ** 3)) / (3.0 * (dg_vol ** 2))
    n_star = max(1.0, f_het * (4.0 * math.pi * (r_star ** 3)) / (3.0 * omega_a3))
    z_zeld = math.sqrt(dg_star / (3.0 * math.pi * kbt * (n_star ** 2))) if dg_star > 0.0 else 1.0

    a0_A = omega_a3 ** (1.0 / 3.0)
    a0_m = a0_A * 1.0e-10
    n_sites_m3 = 1.0 / (omega_a3 * 1.0e-30)

    log_jump = -e_diff / kbt
    log_beta = math.log(4.0 * math.pi * ((r_star / a0_A) ** 2) * nu0) + log_jump
    log_i_nuc = math.log(n_sites_m3 * z_zeld) + log_beta - dg_star / kbt
    i_nuc = math.exp(log_i_nuc) if log_i_nuc > -745.0 else 0.0

    wf_drive = -math.expm1(-dg_at / kbt)
    log_u_grow = math.log(a0_m * nu0) + log_jump + math.log(wf_drive) if wf_drive > 0.0 else -math.inf
    u_grow = math.exp(log_u_grow) if log_u_grow > -745.0 else 0.0

    if preexisting_nuclei_per_m3 is not None:
        n0 = _check_positive_finite(preexisting_nuclei_per_m3, "preexisting_nuclei_per_m3")
        n_av = 3.0
        log_k_jmak = (math.log((4.0 * math.pi / 3.0) * n0) + 3.0 * log_u_grow) / 3.0 if math.isfinite(log_u_grow) else -math.inf
    else:
        n_av = 4.0
        log_k_jmak = (
            (math.log(math.pi / 3.0) + log_i_nuc + 3.0 * log_u_grow) / 4.0
            if (math.isfinite(log_i_nuc) and math.isfinite(log_u_grow))
            else -math.inf
        )
    k_jmak = math.exp(log_k_jmak) if log_k_jmak > -745.0 else 0.0

    def _tau(x_frac: float) -> float:
        if not math.isfinite(log_k_jmak):
            return math.inf
        log_tau = (math.log(-math.log1p(-x_frac)) / n_av) - log_k_jmak
        return float(math.exp(log_tau)) if log_tau < 709.0 else math.inf

    return TTTPoint(
        temperature_K=t_k,
        driving_force_eV_per_atom=float(dg_at),
        critical_radius_angstrom=float(r_star),
        nucleation_barrier_eV=float(dg_star),
        nucleation_barrier_over_kBT=float(dg_star / kbt),
        zeldovich_factor=float(z_zeld),
        nucleation_rate_per_m3_s=float(i_nuc),
        growth_velocity_m_per_s=float(u_grow),
        avrami_exponent=n_av,
        jmak_rate_k_per_s=float(k_jmak),
        time_to_1pct_s=_tau(0.01),
        time_to_50pct_s=_tau(0.50),
        time_to_99pct_s=_tau(0.99),
        log_jmak_rate_k=float(log_k_jmak),
    )


@dataclass(frozen=True)
class TTTDiagramResult:
    """Isothermal TTT curve and refined nose temperature/time."""

    points: Tuple[TTTPoint, ...]
    onset_fraction: float
    nose_temperature_K: float
    nose_time_s: float


def _tau_for_fraction(pt: TTTPoint, x_frac: float) -> float:
    if math.isfinite(pt.log_jmak_rate_k):
        log_tau = (math.log(-math.log1p(-x_frac)) / pt.avrami_exponent) - pt.log_jmak_rate_k
        return float(math.exp(log_tau)) if log_tau < 709.0 else math.inf
    if pt.jmak_rate_k_per_s <= 1.0e-300:
        return math.inf
    return float(((-math.log1p(-x_frac)) ** (1.0 / pt.avrami_exponent)) / pt.jmak_rate_k_per_s)


def compute_ttt_diagram(
    *,
    temperatures_K: Sequence[float],
    equilibrium_temperature_K: float,
    transformation_enthalpy_eV_per_atom: float,
    interfacial_energy_eV_per_angstrom2: float,
    atomic_volume_angstrom3: float,
    diffusion_activation_eV: float,
    onset_fraction: float = 0.01,
    attempt_frequency_Hz: float = 1.0e13,
    contact_angle_deg: float = 180.0,
    driving_force_eV_per_atom_fn: Optional[Callable[[float], float]] = None,
    preexisting_nuclei_per_m3: Optional[float] = None,
) -> TTTDiagramResult:
    """Compute an isothermal TTT curve across `temperatures_K` and refine the TTT nose `(T_nose, tau_nose)`."""
    if len(temperatures_K) == 0:
        raise ValueError("temperatures_K must be non-empty.")
    x_on = _check_finite(onset_fraction, "onset_fraction")
    if not (0.0 < x_on < 1.0):
        raise ValueError("onset_fraction must lie in (0, 1).")

    def _eval(tk: float) -> TTTPoint:
        return evaluate_cnt_jmak_point(
            temperature_K=tk,
            equilibrium_temperature_K=equilibrium_temperature_K,
            transformation_enthalpy_eV_per_atom=transformation_enthalpy_eV_per_atom,
            interfacial_energy_eV_per_angstrom2=interfacial_energy_eV_per_angstrom2,
            atomic_volume_angstrom3=atomic_volume_angstrom3,
            diffusion_activation_eV=diffusion_activation_eV,
            attempt_frequency_Hz=attempt_frequency_Hz,
            contact_angle_deg=contact_angle_deg,
            driving_force_eV_per_atom_fn=driving_force_eV_per_atom_fn,
            preexisting_nuclei_per_m3=preexisting_nuclei_per_m3,
        )

    pts = tuple(_eval(float(tk)) for tk in temperatures_K)
    # Sort & deduplicate by temperature for nose bracketing while preserving `pts` order
    unique_by_t: dict[float, TTTPoint] = {}
    for p in pts:
        if p.temperature_K not in unique_by_t:
            unique_by_t[p.temperature_K] = p
    pts_sorted = [unique_by_t[t] for t in sorted(unique_by_t.keys())]
    taus_sorted = [_tau_for_fraction(p, x_on) for p in pts_sorted]
    best_i = int(np.argmin(taus_sorted))
    t_nose = pts_sorted[best_i].temperature_K
    tau_nose = taus_sorted[best_i]

    # Golden-section refinement around the interior grid minimum
    if 0 < best_i < len(pts_sorted) - 1 and math.isfinite(tau_nose):
        a_t = pts_sorted[best_i - 1].temperature_K
        b_t = pts_sorted[best_i + 1].temperature_K
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        c_t = b_t - phi * (b_t - a_t)
        d_t = a_t + phi * (b_t - a_t)
        fc = _tau_for_fraction(_eval(c_t), x_on)
        fd = _tau_for_fraction(_eval(d_t), x_on)
        for _ in range(40):
            if b_t - a_t <= 1.0e-6 * max(1.0, t_nose):
                break
            if fc < fd:
                b_t, d_t, fd = d_t, c_t, fc
                c_t = b_t - phi * (b_t - a_t)
                fc = _tau_for_fraction(_eval(c_t), x_on)
            else:
                a_t, c_t, fc = c_t, d_t, fd
                d_t = a_t + phi * (b_t - a_t)
                fd = _tau_for_fraction(_eval(d_t), x_on)
        t_cand = 0.5 * (a_t + b_t)
        tau_cand = _tau_for_fraction(_eval(t_cand), x_on)
        if tau_cand < tau_nose:
            t_nose, tau_nose = t_cand, tau_cand

    return TTTDiagramResult(
        points=pts,
        onset_fraction=x_on,
        nose_temperature_K=float(t_nose),
        nose_time_s=float(tau_nose),
    )


@dataclass(frozen=True)
class CCTQuenchReport:
    """Cahn-Scheil continuous-cooling critical quench rate and optional trajectory transformed fraction."""

    onset_fraction: float
    critical_cooling_rate_K_per_s: float
    critical_cooling_rate_K_per_min: float
    nose_temperature_K: float
    nose_time_s: float
    trajectory_scheil_integral: Optional[float]
    trajectory_transformed_fraction: Optional[float]
    trajectory_survives_quench: Optional[bool]


def evaluate_cct_and_critical_cooling_rate(
    *,
    t_end_K: float,
    equilibrium_temperature_K: float,
    transformation_enthalpy_eV_per_atom: float,
    interfacial_energy_eV_per_angstrom2: float,
    atomic_volume_angstrom3: float,
    diffusion_activation_eV: float,
    onset_fraction: float = 0.01,
    attempt_frequency_Hz: float = 1.0e13,
    contact_angle_deg: float = 180.0,
    driving_force_eV_per_atom_fn: Optional[Callable[[float], float]] = None,
    preexisting_nuclei_per_m3: Optional[float] = None,
    n_quadrature_panels: int = 32,
    cooling_trajectory_t_s_T_K: Optional[Sequence[Tuple[float, float]]] = None,
) -> CCTQuenchReport:
    """
    Compute the exact Cahn-Scheil additivity critical linear cooling rate `R_c` [K/s] to bypass
    `onset_fraction` transformation when quenching from `equilibrium_temperature_K` to `t_end_K`:

        R_c = integral_{t_end}^{T_eq} dT / tau(T; X_onset).

    Optionally integrates an arbitrary non-linear cooling trajectory `cooling_trajectory_t_s_T_K`
    to report its Scheil additivity index `S` and final transformed fraction `X_final`.
    """
    t_end = _check_positive_finite(t_end_K, "t_end_K")
    t_eq = _check_positive_finite(equilibrium_temperature_K, "equilibrium_temperature_K")
    if t_end >= t_eq:
        raise ValueError(f"t_end_K ({t_end}) must be strictly below equilibrium_temperature_K ({t_eq}).")
    x_on = _check_finite(onset_fraction, "onset_fraction")
    if not (0.0 < x_on < 1.0):
        raise ValueError("onset_fraction must lie in (0, 1).")

    def _eval(tk: float) -> TTTPoint:
        return evaluate_cnt_jmak_point(
            temperature_K=tk,
            equilibrium_temperature_K=t_eq,
            transformation_enthalpy_eV_per_atom=transformation_enthalpy_eV_per_atom,
            interfacial_energy_eV_per_angstrom2=interfacial_energy_eV_per_angstrom2,
            atomic_volume_angstrom3=atomic_volume_angstrom3,
            diffusion_activation_eV=diffusion_activation_eV,
            attempt_frequency_Hz=attempt_frequency_Hz,
            contact_angle_deg=contact_angle_deg,
            driving_force_eV_per_atom_fn=driving_force_eV_per_atom_fn,
            preexisting_nuclei_per_m3=preexisting_nuclei_per_m3,
        )

    # Composite 8-point Gauss-Legendre integration of 1 / tau(T; x_on) over [t_end, t_eq]
    n_pan = max(8, int(n_quadrature_panels))
    edges = np.linspace(t_end, t_eq, n_pan + 1)
    gl_x, gl_w = np.polynomial.legendre.leggauss(8)
    u_n = 0.5 * (gl_x + 1.0)
    u_w = 0.5 * gl_w

    rc_int = 0.0
    t_sample: List[float] = []
    n_av = 3.0 if preexisting_nuclei_per_m3 is not None else 4.0
    for i in range(n_pan):
        a_t, b_t = float(edges[i]), float(edges[i + 1])
        dt_p = b_t - a_t
        t_sample.append(0.5 * (a_t + b_t))
        for un, uw in zip(u_n, u_w):
            tk = a_t + dt_p * float(un)
            tau = _tau_for_fraction(_eval(tk), x_on)
            if math.isfinite(tau) and tau > 0.0:
                rc_int += (dt_p * float(uw)) / tau

    ttt = compute_ttt_diagram(
        temperatures_K=t_sample,
        equilibrium_temperature_K=t_eq,
        transformation_enthalpy_eV_per_atom=transformation_enthalpy_eV_per_atom,
        interfacial_energy_eV_per_angstrom2=interfacial_energy_eV_per_angstrom2,
        atomic_volume_angstrom3=atomic_volume_angstrom3,
        diffusion_activation_eV=diffusion_activation_eV,
        onset_fraction=x_on,
        attempt_frequency_Hz=attempt_frequency_Hz,
        contact_angle_deg=contact_angle_deg,
        driving_force_eV_per_atom_fn=driving_force_eV_per_atom_fn,
        preexisting_nuclei_per_m3=preexisting_nuclei_per_m3,
    )

    traj_s: Optional[float] = None
    traj_x: Optional[float] = None
    traj_ok: Optional[bool] = None
    if cooling_trajectory_t_s_T_K is not None:
        pts_tr = list(cooling_trajectory_t_s_T_K)
        if len(pts_tr) < 2:
            raise ValueError("cooling_trajectory_t_s_T_K must have at least 2 (time_s, T_K) points.")
        s_acc = 0.0
        for k in range(1, len(pts_tr)):
            t0, tk0 = _check_finite(pts_tr[k - 1][0], "time_s"), _check_positive_finite(pts_tr[k - 1][1], "T_K")
            t1, tk1 = _check_finite(pts_tr[k][0], "time_s"), _check_positive_finite(pts_tr[k][1], "T_K")
            if t1 < t0:
                raise ValueError("cooling_trajectory_t_s_T_K times must be non-decreasing.")
            dt_seg = t1 - t0
            if dt_seg <= 0.0:
                continue
            n_sub = max(1, int(math.ceil(abs(tk1 - tk0) / max(1.0, (t_eq - t_end) / float(n_pan)))))
            dt_sub = dt_seg / float(n_sub)
            for j in range(n_sub):
                ta = tk0 + (tk1 - tk0) * (float(j) / float(n_sub))
                tb = tk0 + (tk1 - tk0) * (float(j + 1) / float(n_sub))
                for un, uw in zip(u_n, u_w):
                    tk = ta + (tb - ta) * float(un)
                    tau = _tau_for_fraction(_eval(tk), x_on)
                    if math.isfinite(tau) and tau > 0.0:
                        s_acc += (dt_sub * float(uw)) / tau
        traj_s = float(s_acc)
        # Isokinetic JMAK mapping: X = 1 - exp(ln(1 - X_onset) * S^n_av)
        x_ext = (-math.log1p(-x_on)) * (s_acc ** n_av)
        traj_x = float(-math.expm1(-x_ext)) if x_ext < 700.0 else 1.0
        traj_ok = bool(s_acc < 1.0)

    return CCTQuenchReport(
        onset_fraction=x_on,
        critical_cooling_rate_K_per_s=float(rc_int),
        critical_cooling_rate_K_per_min=float(rc_int * 60.0),
        nose_temperature_K=ttt.nose_temperature_K,
        nose_time_s=ttt.nose_time_s,
        trajectory_scheil_integral=traj_s,
        trajectory_transformed_fraction=traj_x,
        trajectory_survives_quench=traj_ok,
    )


__all__ = [
    "CCTQuenchReport",
    "TTTDiagramResult",
    "TTTPoint",
    "compute_ttt_diagram",
    "evaluate_cct_and_critical_cooling_rate",
    "evaluate_cnt_jmak_point",
    "heterogeneous_wetting_factor",
]
