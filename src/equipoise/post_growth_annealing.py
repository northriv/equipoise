# Copyright (c) 2026 Kentaro KITAGA
# SPDX-License-Identifier: MIT
"""
Post-growth oxygen / halogen annealing, redox gas buffers (O2, H2/H2O, CO/CO2, solid getters),
grand-canonical Kröger-Vink / Brouwer defect-chemistry diagrams with Darken thermodynamic factor,
and 1D unsteady Fickian diffusion (Crank-Nicolson finite volume & exact Carslaw-Jaeger series)
across slab, cylinder, and sphere geometries in pure Python + NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .phase_stability import KB_EV_PER_K, ideal_diatomic_gas_delta_mu_eV
from .units import R_GAS_J_PER_MOL_K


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


# ============================================================================
# 1. Gas Redox Buffers & Grand-Canonical Brouwer / Kröger-Vink Defect Chemistry
# ============================================================================


def evaluate_redox_buffer_oxygen_potential(
    temperature_K: float,
    *,
    p_o2_bar: Optional[float] = None,
    h2o_to_h2_ratio: Optional[float] = None,
    co2_to_co_ratio: Optional[float] = None,
    getter_dH_eV_per_O: Optional[float] = None,
    getter_dS_eV_per_O_K: Optional[float] = None,
) -> Dict[str, float]:
    """
    Convert an experimental annealing atmosphere (`p_o2_bar`, wet `H2O/H2`, `CO2/CO`, or a solid
    metal/oxide getter `(dH, dS)` per O atom) into `(effective_p_o2_bar, log10_p_o2_bar, delta_mu_O_eV)`.
    """
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    modes = [
        p_o2_bar is not None,
        h2o_to_h2_ratio is not None,
        co2_to_co_ratio is not None,
        (getter_dH_eV_per_O is not None or getter_dS_eV_per_O_K is not None),
    ]
    if sum(modes) != 1:
        raise ValueError(
            "Specify exactly one redox buffer: `p_o2_bar`, `h2o_to_h2_ratio`, `co2_to_co_ratio`, "
            "or (`getter_dH_eV_per_O`, `getter_dS_eV_per_O_K`)."
        )

    if p_o2_bar is not None:
        po2 = _check_positive_finite(p_o2_bar, "p_o2_bar")
        dmu_o = ideal_diatomic_gas_delta_mu_eV(t_k, po2, species="O2")
        return {
            "temperature_K": t_k,
            "effective_p_o2_bar": po2,
            "log10_p_o2_bar": float(math.log10(po2)),
            "delta_mu_O_eV": float(dmu_o),
        }

    if h2o_to_h2_ratio is not None:
        ratio = _check_positive_finite(h2o_to_h2_ratio, "h2o_to_h2_ratio")
        # H2(g) + 0.5 O2(g) <-> H2O(g): dG^0(T) = -246400 + 54.8 * T [J/mol] (Gaskell / NIST-JANAF)
        dg_j = -246400.0 + 54.8 * t_k
        ln_po2 = 2.0 * math.log(ratio) + (2.0 * dg_j) / (R_GAS_J_PER_MOL_K * t_k)
        po2 = math.exp(max(-700.0, min(700.0, ln_po2)))
        dmu_o = ideal_diatomic_gas_delta_mu_eV(t_k, 1.0, species="O2") + 0.5 * KB_EV_PER_K * t_k * ln_po2
        return {
            "temperature_K": t_k,
            "effective_p_o2_bar": float(po2),
            "log10_p_o2_bar": float(ln_po2 / math.log(10.0)),
            "delta_mu_O_eV": float(dmu_o),
        }

    if co2_to_co_ratio is not None:
        ratio = _check_positive_finite(co2_to_co_ratio, "co2_to_co_ratio")
        # CO(g) + 0.5 O2(g) <-> CO2(g): dG^0(T) = -282400 + 86.8 * T [J/mol] (Gaskell / Ellingham)
        dg_j = -282400.0 + 86.8 * t_k
        ln_po2 = 2.0 * math.log(ratio) + (2.0 * dg_j) / (R_GAS_J_PER_MOL_K * t_k)
        po2 = math.exp(max(-700.0, min(700.0, ln_po2)))
        dmu_o = ideal_diatomic_gas_delta_mu_eV(t_k, 1.0, species="O2") + 0.5 * KB_EV_PER_K * t_k * ln_po2
        return {
            "temperature_K": t_k,
            "effective_p_o2_bar": float(po2),
            "log10_p_o2_bar": float(ln_po2 / math.log(10.0)),
            "delta_mu_O_eV": float(dmu_o),
        }

    if getter_dH_eV_per_O is None or getter_dS_eV_per_O_K is None:
        raise ValueError("Provide both `getter_dH_eV_per_O` and `getter_dS_eV_per_O_K`.")
    dh = _check_finite(getter_dH_eV_per_O, "getter_dH_eV_per_O")
    ds = _check_finite(getter_dS_eV_per_O_K, "getter_dS_eV_per_O_K")
    dmu_o = dh - t_k * ds
    dmu_1bar = ideal_diatomic_gas_delta_mu_eV(t_k, 1.0, species="O2")
    ln_po2 = 2.0 * (dmu_o - dmu_1bar) / (KB_EV_PER_K * t_k)
    po2 = math.exp(max(-700.0, min(700.0, ln_po2)))
    return {
        "temperature_K": t_k,
        "effective_p_o2_bar": float(po2),
        "log10_p_o2_bar": float(ln_po2 / math.log(10.0)),
        "delta_mu_O_eV": float(dmu_o),
    }


@dataclass(frozen=True)
class BrouwerDefectSpec:
    """
    Open grand-canonical point-defect species in equilibrium with an external O2/X2 gas reservoir:

        E_eff(E_F, dmu_O) = formation_energy_vbm_eV + charge * E_F - oxygen_stoichiometry_change * dmu_O,
        c_d = site_multiplicity / (1 + (1 / degeneracy) * exp(E_eff / (k_B T))).
    """

    name: str
    charge: int
    site_multiplicity: float
    formation_energy_vbm_eV: float
    oxygen_stoichiometry_change: float  # -1.0 for V_O, +1.0 for O_i
    degeneracy: float = 1.0

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("BrouwerDefectSpec.name must be non-empty.")
        _check_positive_finite(self.site_multiplicity, f"site_multiplicity ({self.name})")
        _check_finite(self.formation_energy_vbm_eV, f"formation_energy_vbm_eV ({self.name})")
        _check_finite(self.oxygen_stoichiometry_change, f"oxygen_stoichiometry_change ({self.name})")
        _check_positive_finite(self.degeneracy, f"degeneracy ({self.name})")


@dataclass(frozen=True)
class BrouwerPointResult:
    """Self-consistent Fermi level, defect concentrations, stoichiometry delta & Darken factor."""

    temperature_K: float
    p_o2_bar: float
    delta_mu_O_eV: float
    fermi_level_eV: float
    electron_per_fu: float
    hole_per_fu: float
    defect_concentrations_per_fu: Dict[str, float]
    oxygen_nonstoichiometry_delta: float
    charge_neutrality_residual: float
    darken_thermodynamic_factor: Optional[float]


def solve_brouwer_defect_equilibrium(
    defects: Sequence[BrouwerDefectSpec],
    temperature_K: float,
    p_o2_bar: float,
    *,
    band_gap_eV: float = 2.0,
    nc_per_fu: float = 1.0,
    nv_per_fu: float = 1.0,
    fixed_dopant_charge_per_fu: float = 0.0,
    compute_darken_factor: bool = True,
    tol: float = 1.0e-13,
) -> BrouwerPointResult:
    """
    Solve open-gas grand-canonical Kröger-Vink / Brouwer defect equilibrium + electronic charge
    neutrality at `(temperature_K, p_o2_bar)`.
    """
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    po2 = _check_positive_finite(p_o2_bar, "p_o2_bar")
    eg = _check_positive_finite(band_gap_eV, "band_gap_eV")
    nc = _check_positive_finite(nc_per_fu, "nc_per_fu")
    nv = _check_positive_finite(nv_per_fu, "nv_per_fu")
    q_fix = _check_finite(fixed_dopant_charge_per_fu, "fixed_dopant_charge_per_fu")
    if not defects:
        raise ValueError("defects must be non-empty.")

    kbt = KB_EV_PER_K * t_k
    t_scale = (t_k / 300.0) ** 1.5
    dmu_o = ideal_diatomic_gas_delta_mu_eV(t_k, po2, species="O2")

    def _solve_for_dmu(dmu_val: float) -> Tuple[float, float, float, Dict[str, float], float, float]:
        def _state(ef: float) -> Tuple[float, float, Dict[str, float], float, float]:
            n_e = nc * t_scale * math.exp(max(-700.0, min(700.0, -(eg - ef) / kbt)))
            p_h = nv * t_scale * math.exp(max(-700.0, min(700.0, -ef / kbt)))
            q_tot = q_fix + p_h - n_e
            dq_def = -(p_h + n_e) / kbt
            c_map: Dict[str, float] = {}
            for d in defects:
                e_eff = d.formation_energy_vbm_eV + d.charge * ef - d.oxygen_stoichiometry_change * dmu_val
                x = e_eff / kbt - math.log(d.degeneracy)
                if x > 700.0:
                    cd = 0.0
                elif x < -700.0:
                    cd = d.site_multiplicity
                else:
                    cd = d.site_multiplicity / (1.0 + math.exp(x))
                c_map[d.name] = float(cd)
                q_tot += d.charge * cd
                dq_def -= (d.charge * d.charge / kbt) * cd * (1.0 - cd / d.site_multiplicity)
            return n_e, p_h, c_map, q_tot, dq_def

        # Bracket strictly decreasing Q(E_F)
        lo, hi = -2.0, eg + 2.0
        for _ in range(12):
            if _state(lo)[3] > 0.0:
                break
            lo -= 4.0
        for _ in range(12):
            if _state(hi)[3] < 0.0:
                break
            hi += 4.0

        ef = 0.5 * (lo + hi)
        for _ in range(100):
            n_e, p_h, c_map, q_v, dq_v = _state(ef)
            scale = max(1.0e-30, abs(q_fix) + p_h + n_e + sum(abs(d.charge) * c_map[d.name] for d in defects))
            if abs(q_v) <= float(tol) * scale or (hi - lo) <= 1.0e-14 * max(1.0, abs(ef)):
                break
            if q_v > 0.0:
                lo = ef
            else:
                hi = ef
            if dq_v < -1.0e-30:
                ef_new = ef - q_v / dq_v
                if lo < ef_new < hi:
                    ef = ef_new
                    continue
            ef = 0.5 * (lo + hi)
        n_e, p_h, c_map, q_v, _ = _state(ef)
        delta = sum(d.oxygen_stoichiometry_change * c_map[d.name] for d in defects)
        return ef, n_e, p_h, c_map, delta, abs(q_v)

    ef, n_e, p_h, c_map, delta, q_res = _solve_for_dmu(dmu_o)

    darken: Optional[float] = None
    if compute_darken_factor and abs(delta) > 1.0e-28:
        d_lnp = 1.0e-4
        ddmu = 0.5 * kbt * d_lnp
        _, _, _, _, d_plus, _ = _solve_for_dmu(dmu_o + ddmu)
        _, _, _, _, d_minus, _ = _solve_for_dmu(dmu_o - ddmu)
        if abs(d_plus) > 1.0e-30 and abs(d_minus) > 1.0e-30 and (d_plus * d_minus > 0.0):
            dln_delta_dlnp = (math.log(abs(d_plus)) - math.log(abs(d_minus))) / (2.0 * d_lnp)
            if abs(dln_delta_dlnp) > 1.0e-12:
                darken = float(0.5 / abs(dln_delta_dlnp))

    return BrouwerPointResult(
        temperature_K=t_k,
        p_o2_bar=po2,
        delta_mu_O_eV=float(dmu_o),
        fermi_level_eV=float(ef),
        electron_per_fu=float(n_e),
        hole_per_fu=float(p_h),
        defect_concentrations_per_fu=c_map,
        oxygen_nonstoichiometry_delta=float(delta),
        charge_neutrality_residual=float(q_res),
        darken_thermodynamic_factor=darken,
    )


def scan_brouwer_diagram(
    defects: Sequence[BrouwerDefectSpec],
    temperature_K: float,
    p_o2_bar_values: Sequence[float],
    **kwargs: object,
) -> Tuple[BrouwerPointResult, ...]:
    """Scan open-gas Brouwer defect equilibria across `p_o2_bar_values` at fixed `temperature_K`."""
    if not p_o2_bar_values:
        raise ValueError("p_o2_bar_values must be non-empty.")
    return tuple(
        solve_brouwer_defect_equilibrium(defects, temperature_K, float(p), **kwargs)  # type: ignore[arg-type]
        for p in p_o2_bar_values
    )


# ============================================================================
# 2. 1D Unsteady Fickian Annealing Diffusion (Exact Fourier & Crank-Nicolson)
# ============================================================================


def exact_isothermal_fick_fractional_uptake(
    fourier_number: float,
    *,
    geometry: str = "slab",
    n_terms: int = 200,
) -> float:
    """
    Exact analytical Carslaw-Jaeger / Crank isothermal Dirichlet fractional uptake `M_t / M_inf`
    as a function of dimensionless Fourier number `Fo = D * t / a^2`:
      - `"slab"` (plate of thickness `2a`): `1 - sum_{n=0}^inf 8 / ((2n+1)^2 pi^2) exp(-(2n+1)^2 pi^2 Fo / 4)`
      - `"sphere"` (radius `a`): `1 - (6 / pi^2) sum_{n=1}^inf (1 / n^2) exp(-n^2 pi^2 Fo)`
    """
    fo = _check_finite(fourier_number, "fourier_number")
    if fo < 0.0:
        raise ValueError(f"fourier_number must be non-negative, got {fo}.")
    if fo == 0.0:
        return 0.0
    geom = str(geometry).strip().lower()
    if geom == "slab":
        if fo < 1.0e-3:
            return float(min(1.0, (2.0 / math.sqrt(math.pi)) * math.sqrt(fo)))
        s = 0.0
        for n in range(max(20, int(n_terms))):
            k = 2 * n + 1
            term = (8.0 / ((k * math.pi) ** 2)) * math.exp(-0.25 * ((k * math.pi) ** 2) * fo)
            s += term
            if term < 1.0e-16:
                break
        return float(max(0.0, min(1.0, 1.0 - s)))
    if geom == "sphere":
        if fo < 1.0e-4:
            return float(min(1.0, (6.0 / math.sqrt(math.pi)) * math.sqrt(fo) - 3.0 * fo))
        s = 0.0
        for n in range(1, max(20, int(n_terms)) + 1):
            term = (6.0 / ((n * math.pi) ** 2)) * math.exp(-((n * math.pi) ** 2) * fo)
            s += term
            if term < 1.0e-16:
                break
        return float(max(0.0, min(1.0, 1.0 - s)))
    raise ValueError(f"Exact series supports geometry='slab' or 'sphere'; got {geometry!r}.")


def solve_isothermal_annealing_time(
    *,
    half_dimension_um: float,
    chemical_diffusivity_cm2_per_s: float,
    target_fractional_equilibration: float = 0.99,
    geometry: str = "slab",
) -> float:
    """Invert exact Fickian uptake for the isothermal annealing time [hours] to reach `target_fractional_equilibration`."""
    a_cm = _check_positive_finite(half_dimension_um, "half_dimension_um") * 1.0e-4
    d_cm2_s = _check_positive_finite(chemical_diffusivity_cm2_per_s, "chemical_diffusivity_cm2_per_s")
    f_tgt = _check_finite(target_fractional_equilibration, "target_fractional_equilibration")
    if not (0.0 < f_tgt < 1.0):
        raise ValueError("target_fractional_equilibration must lie in (0, 1).")

    lo, hi = 0.0, 1.0
    while exact_isothermal_fick_fractional_uptake(hi, geometry=geometry) < f_tgt:
        hi *= 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if exact_isothermal_fick_fractional_uptake(mid, geometry=geometry) < f_tgt:
            lo = mid
        else:
            hi = mid
    fo_sol = 0.5 * (lo + hi)
    return float((fo_sol * a_cm * a_cm / d_cm2_s) / 3600.0)


def _solve_tridiagonal(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Pure-NumPy O(N) Thomas algorithm for a diagonally dominant tridiagonal system."""
    n = int(b.size)
    cp = np.empty(n, dtype=np.float64)
    dp = np.empty(n, dtype=np.float64)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / denom if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = np.empty(n, dtype=np.float64)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


@dataclass(frozen=True)
class FickianAnnealingResult:
    """1D unsteady Crank-Nicolson finite-volume annealing concentration profile and equilibration."""

    geometry: str
    half_dimension_um: float
    radial_positions_um: np.ndarray
    final_concentration_profile: np.ndarray
    center_concentration: float
    surface_concentration: float
    volume_average_concentration: float
    fractional_equilibration: float
    surface_skin_depth_um: float


def simulate_fickian_annealing_profile(
    *,
    half_dimension_um: float,
    d0_cm2_per_s: float,
    activation_energy_eV: float,
    times_s: Sequence[float],
    temperatures_K: Sequence[float],
    equilibrium_surface_concentrations: Sequence[float],
    initial_concentration: float = 0.0,
    geometry: str = "slab",
    surface_exchange_k0_cm_per_s: Optional[float] = None,
    surface_activation_energy_eV: float = 0.0,
    n_radial_cells: int = 80,
    n_time_substeps_per_segment: int = 24,
) -> FickianAnnealingResult:
    """
    Solve 1D unsteady Fickian diffusion in a `"slab"` (`d=1`, plate thickness `2a`), `"cylinder"`
    (`d=2`, radius `a`), or `"sphere"` (`d=3`, radius `a`) along an arbitrary thermal/atmosphere
    schedule `(times_s, temperatures_K, equilibrium_surface_concentrations)` using conservative
    finite-volume Crank-Nicolson time stepping (with 4 Rannacher backward-Euler startup steps).
    """
    a_um = _check_positive_finite(half_dimension_um, "half_dimension_um")
    a_cm = a_um * 1.0e-4
    d0 = _check_positive_finite(d0_cm2_per_s, "d0_cm2_per_s")
    ea = _check_finite(activation_energy_eV, "activation_energy_eV")
    if ea < 0.0:
        raise ValueError("activation_energy_eV must be non-negative.")
    c0 = _check_finite(initial_concentration, "initial_concentration")
    geom = str(geometry).strip().lower()
    dim_map = {"slab": 1, "cylinder": 2, "sphere": 3}
    if geom not in dim_map:
        raise ValueError(f"geometry must be 'slab', 'cylinder', or 'sphere'; got {geometry!r}.")
    dim = dim_map[geom]

    ts = [_check_finite(t, "times_s") for t in times_s]
    temps = [_check_positive_finite(tk, "temperatures_K") for tk in temperatures_K]
    c_eqs = [_check_finite(v, "equilibrium_surface_concentrations") for v in equilibrium_surface_concentrations]
    if len(ts) < 2 or len(ts) != len(temps) or len(ts) != len(c_eqs):
        raise ValueError("times_s, temperatures_K, and equilibrium_surface_concentrations must match with length >= 2.")
    if any(ts[k + 1] < ts[k] for k in range(len(ts) - 1)):
        raise ValueError("times_s must be monotonically non-decreasing.")

    k0_surf = (
        _check_positive_finite(surface_exchange_k0_cm_per_s, "surface_exchange_k0_cm_per_s")
        if surface_exchange_k0_cm_per_s is not None
        else None
    )
    ea_surf = _check_finite(surface_activation_energy_eV, "surface_activation_energy_eV")

    n_r = max(12, int(n_radial_cells))
    dr = a_cm / float(n_r)
    r_edges = np.linspace(0.0, a_cm, n_r + 1, dtype=np.float64)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    vols = (r_edges[1:] ** dim - r_edges[:-1] ** dim) / float(dim)  # proportional to cell volume
    areas = r_edges ** (dim - 1)  # interface areas; areas[0] == 0 for cylinder/sphere, 1 for slab (zero flux at center)

    c_vec = np.full(n_r, c0, dtype=np.float64)
    n_sub = max(4, int(n_time_substeps_per_segment))
    step_counter = 0

    for seg in range(1, len(ts)):
        dt_seg = ts[seg] - ts[seg - 1]
        if dt_seg <= 0.0:
            continue
        dt = dt_seg / float(n_sub)
        for s_idx in range(n_sub):
            f0 = s_idx / float(n_sub)
            f1 = (s_idx + 1) / float(n_sub)
            f_mid = 0.5 * (f0 + f1)
            tk_mid = temps[seg - 1] + (temps[seg] - temps[seg - 1]) * f_mid
            c_eq_0 = c_eqs[seg - 1] + (c_eqs[seg] - c_eqs[seg - 1]) * f0
            c_eq_1 = c_eqs[seg - 1] + (c_eqs[seg] - c_eqs[seg - 1]) * f1

            d_mid = d0 * math.exp(-ea / (KB_EV_PER_K * tk_mid))
            # Rannacher damping on first 4 substeps eliminates Crank-Nicolson oscillations at step discontinuities
            theta = 1.0 if step_counter < 4 else 0.5
            step_counter += 1

            # Build cell-centered FV operator L c (dc/dt = L c + b_surf * c_eq)
            g_int = (d_mid / dr) * areas[1:-1]  # internal interfaces i+1/2 for i=0..n_r-2
            if k0_surf is None:
                g_ext = (d_mid / (0.5 * dr)) * areas[-1]
            else:
                k_s = k0_surf * math.exp(-ea_surf / (KB_EV_PER_K * tk_mid))
                g_ext = (1.0 / (0.5 * dr / max(1.0e-300, d_mid) + 1.0 / max(1.0e-300, k_s))) * areas[-1]

            # Rates (1/s)
            lower = np.zeros(n_r, dtype=np.float64)
            upper = np.zeros(n_r, dtype=np.float64)
            diag = np.zeros(n_r, dtype=np.float64)
            lower[1:] = g_int / vols[1:]
            upper[:-1] = g_int / vols[:-1]
            diag[:-1] -= upper[:-1]
            diag[1:] -= lower[1:]
            b_ext = g_ext / vols[-1]
            diag[-1] -= b_ext

            # (I - theta dt L) c^{n+1} = (I + (1-theta) dt L) c^n + dt * b_ext * ((1-theta) c_eq_0 + theta c_eq_1)
            rhs = c_vec.copy()
            if theta < 1.0:
                one_m = (1.0 - theta) * dt
                lc = diag * c_vec
                lc[1:] += lower[1:] * c_vec[:-1]
                lc[:-1] += upper[:-1] * c_vec[1:]
                rhs += one_m * lc
            rhs[-1] += dt * b_ext * ((1.0 - theta) * c_eq_0 + theta * c_eq_1)

            a_tri = -theta * dt * lower
            b_tri = 1.0 - theta * dt * diag
            c_tri = -theta * dt * upper
            c_vec = _solve_tridiagonal(a_tri, b_tri, c_tri, rhs)

    c_avg = float(np.sum(vols * c_vec) / np.sum(vols))
    c_end_eq = c_eqs[-1]
    denom_eq = c_end_eq - c0
    frac_eq = float((c_avg - c0) / denom_eq) if abs(denom_eq) > 1.0e-15 else 1.0

    # Estimate surface skin depth (distance from surface where |c(r) - c_center| drops to 1/e of |c_surf - c_center|)
    c_center = float(c_vec[0])
    c_surf = float(c_vec[-1])
    span = abs(c_surf - c_center)
    skin_um = 0.0
    if span > 1.0e-12:
        thresh = span / math.e
        for i in range(n_r - 1, -1, -1):
            if abs(float(c_vec[i]) - c_center) <= thresh:
                skin_um = float(a_um - r_centers[i] * 1.0e4)
                break
        else:
            skin_um = float(a_um)

    return FickianAnnealingResult(
        geometry=geom,
        half_dimension_um=a_um,
        radial_positions_um=r_centers * 1.0e4,
        final_concentration_profile=c_vec,
        center_concentration=c_center,
        surface_concentration=c_surf,
        volume_average_concentration=c_avg,
        fractional_equilibration=frac_eq,
        surface_skin_depth_um=skin_um,
    )


__all__ = [
    "BrouwerDefectSpec",
    "BrouwerPointResult",
    "FickianAnnealingResult",
    "evaluate_redox_buffer_oxygen_potential",
    "exact_isothermal_fick_fractional_uptake",
    "scan_brouwer_diagram",
    "simulate_fickian_annealing_profile",
    "solve_brouwer_defect_equilibrium",
    "solve_isothermal_annealing_time",
]
