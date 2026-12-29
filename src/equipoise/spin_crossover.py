# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
2D van der Waals Spin-Crossover (HS <-> LS) Thermodynamics, Cooperativity & Magnetic Dilution
=============================================================================================

Predicts pressure-, biaxial-strain-, temperature-, and magnetic-field-driven spin-state
transitions (`LS <-> HS`) in layered transition-metal compounds (`3d^4` .. `3d^7`, e.g.
thiophosphates and halides) in pure Python + NumPy:

1. **Single-Ion Electronic + Vibrational + Mechanical Free Energy (`SpinStateSpec`,
   `SpinCrossoverModel`)**:
   - Combines `P * Delta V` mechanical work (`1 GPa A^3 = 6.241509... meV`), biaxial in-plane
     strain coupling `alpha_eps * eps_ab + 1/2 K_eps * eps_ab^2`, multi-mode Einstein phonon
     free energy `k_B T sum_m ln(1 - exp(-hbar omega_m / (k_B T)))`, exact Zeeman & Van Vleck
     magnetic free energy, and optional SOC/crystal-field multiplet fine structure built via
     `equipoise.single_ion.solve_single_ion` (`build_3d_cef_spin_crossover_model`).
   - Propagates DFT+`U` enthalpy sensitivity `d Delta E_HL / dU` into critical-pressure
     uncertainty bands `[P_c_min, P_c_nominal, P_c_max]` (`compute_dft_u_sco_uncertainty`).

2. **Cooperative Slichter–Drickamer / Wajnflasz–Pick Mean-Field & Magnetic Dilution
   (`solve_sco_mean_field`, `compute_sco_coexistence_and_hysteresis`,
   `scan_sco_magnetic_phase_diagram`)**:
   - Uses exact analytical convexity/spinodal interval decomposition on `(0, 1)` to locate all
     local free-energy minima (`gamma_low_branch`, `gamma_high_branch`, equilibrium Maxwell
     coexistence `gamma_equilibrium`), spinodal hysteresis boundaries `[T_down, T_up]` or
     `[P_down, P_up]`, first-order jump `Delta gamma`, and Clausius–Clapeyron slope
     `dT_{1/2}/dP = Delta V / Delta S`.
   - Couples `gamma_HS(T, P)` self-consistently to 2D site-percolation magnetic dilution
     `T_mag(P)` to capture abrupt pressure-induced magnetic collapse.

3. **2D Microscopic Lattice Cooperative SCO + Magnetic Exchange (`LatticeSCOSpec`,
   `exact_enumerate_2d_sco_cluster`, `run_2d_spin_crossover_mc`)**:
   - 3-state Blume–Capel-like site variable `tau_i in {0, -1, +1}` (`0` = LS, `+/-1` = HS
     magnetic orientations) on periodic 2D square, triangular, or honeycomb lattices.
   - Vectorized exact `3^N` enumeration (`N <= 12`) and exact-detailed-balance vertex-colored
     heat-bath/Gibbs Monte Carlo with parallel tempering across temperatures.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Dict, List, Literal, Sequence, Tuple

import numpy as np

from .units import KB_MEV_PER_K, MEV_TO_J, MUB_MEV_PER_T

__all__ = [
    "GPA_A3_TO_MEV",
    "SpinStateSpec",
    "SpinCrossoverModel",
    "SCOMeanFieldResult",
    "SCOCoexistenceResult",
    "DFTUSensitivityResult",
    "LatticeSCOSpec",
    "LatticeSCOMCResult",
    "solve_sco_mean_field",
    "compute_sco_coexistence_and_hysteresis",
    "scan_sco_magnetic_phase_diagram",
    "build_3d_cef_spin_crossover_model",
    "compute_dft_u_sco_uncertainty",
    "exact_enumerate_2d_sco_cluster",
    "run_2d_spin_crossover_mc",
]

# Exact SI conversion: 1 GPa * 1 A^3 = 10^9 Pa * 10^-30 m^3 = 10^-21 J = (10^-21 / MEV_TO_J) meV
GPA_A3_TO_MEV: float = 1.0e-21 / MEV_TO_J


def _check_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return f


def _validate_half_integer_spin(spin_s: float) -> float:
    s = _check_finite(spin_s, "spin_s")
    if s < 0.0:
        raise ValueError(f"spin_s must be >= 0, got {s}.")
    two_s = 2.0 * s
    if abs(two_s - round(two_s)) > 1.0e-9:
        raise ValueError(f"2 * spin_s must be an integer, got spin_s={s}.")
    return 0.5 * float(round(two_s))


@dataclass(frozen=True)
class SpinStateSpec:
    """Thermodynamic and microscopic specification of a single spin state (e.g. LS or HS)."""

    label: str
    spin_s: float
    orbital_degeneracy: int = 1
    e0_meV: float = 0.0
    volume_A3: float = 50.0
    phonon_energies_meV: Tuple[float, ...] = ()
    g_factor: float = 2.0
    van_vleck_chi_muB2_per_meV: float = 0.0
    strain_slope_meV: float = 0.0
    strain_stiffness_meV: float = 0.0
    energy_levels_meV: Tuple[float, ...] | None = None
    # L_z + 2 S_z (in mu_B, along the field) in the basis of `energy_levels_meV`; `g_factor` is then not used.
    # When given, the field dependence is `Tr exp[-beta (E - mu_B B M_z)]` instead of a separate spin-S factor.
    moment_matrix_muB: Tuple[Tuple[complex, ...], ...] | None = None

    def __post_init__(self) -> None:
        s_clean = _validate_half_integer_spin(self.spin_s)
        object.__setattr__(self, "spin_s", s_clean)
        g_orb = int(self.orbital_degeneracy)
        if g_orb < 1:
            raise ValueError(f"orbital_degeneracy must be >= 1, got {g_orb}.")
        object.__setattr__(self, "orbital_degeneracy", g_orb)
        object.__setattr__(self, "e0_meV", _check_finite(self.e0_meV, "e0_meV"))
        vol = _check_finite(self.volume_A3, "volume_A3")
        if vol <= 0.0:
            raise ValueError(f"volume_A3 must be > 0, got {vol}.")
        object.__setattr__(self, "volume_A3", vol)
        ph = tuple(_check_finite(w, "phonon_energies_meV") for w in self.phonon_energies_meV)
        if any(w <= 0.0 for w in ph):
            raise ValueError(f"All phonon_energies_meV must be > 0, got {ph}.")
        object.__setattr__(self, "phonon_energies_meV", ph)
        object.__setattr__(self, "g_factor", _check_finite(self.g_factor, "g_factor"))
        chi_vv = _check_finite(self.van_vleck_chi_muB2_per_meV, "van_vleck_chi_muB2_per_meV")
        if chi_vv < 0.0:
            raise ValueError(f"van_vleck_chi_muB2_per_meV must be >= 0, got {chi_vv}.")
        object.__setattr__(self, "van_vleck_chi_muB2_per_meV", chi_vv)
        object.__setattr__(self, "strain_slope_meV", _check_finite(self.strain_slope_meV, "strain_slope_meV"))
        k_eps = _check_finite(self.strain_stiffness_meV, "strain_stiffness_meV")
        if k_eps < 0.0:
            raise ValueError(f"strain_stiffness_meV must be >= 0, got {k_eps}.")
        object.__setattr__(self, "strain_stiffness_meV", k_eps)
        if self.energy_levels_meV is not None:
            lv = tuple(_check_finite(e, "energy_levels_meV") for e in self.energy_levels_meV)
            if len(lv) == 0:
                raise ValueError("energy_levels_meV cannot be empty when provided.")
            e_min = min(lv)
            if e_min < -1.0e-12:
                raise ValueError(f"energy_levels_meV must be >= 0 relative to ground state, min={e_min}.")
            lv = tuple(max(0.0, e - e_min) for e in lv)
            object.__setattr__(self, "energy_levels_meV", lv)
        if self.moment_matrix_muB is not None:
            mz = np.asarray(self.moment_matrix_muB, dtype=np.complex128)
            n_lv = 0 if self.energy_levels_meV is None else len(self.energy_levels_meV)
            if mz.shape != (n_lv, n_lv) or not np.all(np.isfinite(mz)):
                raise ValueError(
                    f"moment_matrix_muB must be a finite ({n_lv}, {n_lv}) matrix in the basis of energy_levels_meV."
                )
            if float(np.max(np.abs(mz - mz.conj().T))) > 1.0e-9 * max(1.0, float(np.max(np.abs(mz)))):
                raise ValueError("moment_matrix_muB must be Hermitian.")
            object.__setattr__(self, "moment_matrix_muB", tuple(tuple(complex(x) for x in row) for row in mz))

    @property
    def zero_field_electronic_degeneracy(self) -> int:
        if self.energy_levels_meV is not None:
            return len(self.energy_levels_meV)
        return int(self.orbital_degeneracy) * int(round(2.0 * self.spin_s + 1.0))

    def enthalpy_meV(
        self,
        pressure_GPa: float = 0.0,
        strain_ab: float = 0.0,
        *,
        include_zpe: bool = False,
    ) -> float:
        p = _check_finite(pressure_GPa, "pressure_GPa")
        eps = _check_finite(strain_ab, "strain_ab")
        h = (
            self.e0_meV
            + p * self.volume_A3 * GPA_A3_TO_MEV
            + self.strain_slope_meV * eps
            + 0.5 * self.strain_stiffness_meV * eps * eps
        )
        if include_zpe and self.phonon_energies_meV:
            h += 0.5 * sum(self.phonon_energies_meV)
        return float(h)

    def _electronic_free_energy_and_entropy(
        self,
        temperature_K: float,
        field_T: float = 0.0,
    ) -> Tuple[float, float, float]:
        """Returns `(f_elec_meV, s_elec_meV_per_K, u_elec_meV)`."""
        t = _check_finite(temperature_K, "temperature_K")
        if t < 0.0:
            raise ValueError(f"temperature_K must be >= 0, got {t}.")
        b = _check_finite(field_T, "field_T")
        vv_shift = -0.5 * self.van_vleck_chi_muB2_per_meV * (MUB_MEV_PER_T * b) ** 2
        zeeman_scale = abs(self.g_factor * MUB_MEV_PER_T * b)

        if self.moment_matrix_muB is not None and b != 0.0:
            h_b = np.diag(np.asarray(self.energy_levels_meV, dtype=np.float64)).astype(np.complex128)
            h_b = h_b - MUB_MEV_PER_T * b * np.asarray(self.moment_matrix_muB, dtype=np.complex128)
            ev = np.linalg.eigvalsh(h_b)
            if t == 0.0:
                return float(ev[0]) + vv_shift, 0.0, float(ev[0]) + vv_shift
            kt = KB_MEV_PER_K * t
            w = np.exp(-(ev - ev[0]) / kt)
            z = float(np.sum(w))
            f_el = float(ev[0]) - kt * math.log(z) + vv_shift
            u_el = float(np.sum(w * ev) / z) + vv_shift
            return float(f_el), float((u_el - f_el) / t), float(u_el)

        if self.energy_levels_meV is not None:
            lv = np.asarray(self.energy_levels_meV, dtype=np.float64)
            # When fine-structure levels are given and B != 0, apply spin-S Zeeman splitting
            # around each level if spin_s > 0 only when the level count does not already include spin;
            # here energy_levels_meV holds the full spin-orbital multiplet levels at B = 0.
            if t == 0.0:
                f_el = -zeeman_scale * self.spin_s + vv_shift
                return float(f_el), 0.0, float(f_el)
            kt = KB_MEV_PER_K * t
            beta = 1.0 / kt
            if zeeman_scale == 0.0 or self.spin_s == 0.0:
                x = -beta * lv
                xmax = float(np.max(x))
                w = np.exp(x - xmax)
                z = float(np.sum(w))
                f_el = -kt * (xmax + math.log(z)) + vv_shift
                u_el = float(np.sum(w * lv) / z) + vv_shift
                s_el = (u_el - f_el) / t
                return float(f_el), float(s_el), float(u_el)
            # Combine multiplet partition function with normalized spin-Zeeman factor Z_Z(B)/Z_Z(0)
            x = -beta * lv
            xmax = float(np.max(x))
            w = np.exp(x - xmax)
            z_m = float(np.sum(w))
            u_m = float(np.sum(w * lv) / z_m)
            f_m = -kt * (xmax + math.log(z_m))
            ms = np.arange(-self.spin_s, self.spin_s + 0.5, 1.0, dtype=np.float64)
            e_z = -zeeman_scale * ms
            xz = -beta * e_z
            xz_max = float(np.max(xz))
            wz = np.exp(xz - xz_max)
            zz = float(np.sum(wz))
            f_z = -kt * (xz_max + math.log(zz) - math.log(float(ms.size)))
            u_z = float(np.sum(wz * e_z) / zz)
            f_el = f_m + f_z + vv_shift
            u_el = u_m + u_z + vv_shift
            s_el = (u_el - f_el) / t
            return float(f_el), float(s_el), float(u_el)

        if t == 0.0:
            f_el = -zeeman_scale * self.spin_s + vv_shift
            return float(f_el), 0.0, float(f_el)

        kt = KB_MEV_PER_K * t
        beta = 1.0 / kt
        if zeeman_scale == 0.0 or self.spin_s == 0.0:
            deg = float(self.orbital_degeneracy) * float(round(2.0 * self.spin_s + 1.0))
            ln_deg = math.log(deg)
            f_el = -kt * ln_deg + vv_shift
            s_el = KB_MEV_PER_K * ln_deg
            u_el = vv_shift
            return float(f_el), float(s_el), float(u_el)

        ms = np.arange(-self.spin_s, self.spin_s + 0.5, 1.0, dtype=np.float64)
        e_z = -zeeman_scale * ms
        xz = -beta * e_z
        xz_max = float(np.max(xz))
        wz = np.exp(xz - xz_max)
        zz = float(np.sum(wz))
        f_el = -kt * (math.log(float(self.orbital_degeneracy)) + xz_max + math.log(zz)) + vv_shift
        u_el = float(np.sum(wz * e_z) / zz) + vv_shift
        s_el = (u_el - f_el) / t
        return float(f_el), float(s_el), float(u_el)

    def _vibrational_free_energy_and_entropy(
        self,
        temperature_K: float,
    ) -> Tuple[float, float, float]:
        """Returns `(f_vib_meV, s_vib_meV_per_K, u_vib_thermal_meV)` excluding ZPE."""
        if not self.phonon_energies_meV or temperature_K <= 0.0:
            return 0.0, 0.0, 0.0
        kt = KB_MEV_PER_K * float(temperature_K)
        f_v = 0.0
        u_v = 0.0
        for hw in self.phonon_energies_meV:
            x = hw / kt
            if x > 700.0:
                continue
            ex = math.exp(-x)
            f_v += kt * math.log1p(-ex)
            u_v += hw * ex / (1.0 - ex)
        s_v = (u_v - f_v) / float(temperature_K)
        return float(f_v), float(s_v), float(u_v)

    def free_energy_meV(
        self,
        temperature_K: float,
        pressure_GPa: float = 0.0,
        field_T: float = 0.0,
        strain_ab: float = 0.0,
        *,
        include_zpe: bool = False,
    ) -> float:
        h = self.enthalpy_meV(pressure_GPa=pressure_GPa, strain_ab=strain_ab, include_zpe=include_zpe)
        f_el, _, _ = self._electronic_free_energy_and_entropy(temperature_K, field_T=field_T)
        f_vib, _, _ = self._vibrational_free_energy_and_entropy(temperature_K)
        return float(h + f_el + f_vib)

    def entropy_meV_per_K(
        self,
        temperature_K: float,
        field_T: float = 0.0,
    ) -> float:
        _, s_el, _ = self._electronic_free_energy_and_entropy(temperature_K, field_T=field_T)
        _, s_vib, _ = self._vibrational_free_energy_and_entropy(temperature_K)
        return float(s_el + s_vib)

    def internal_enthalpy_meV(
        self,
        temperature_K: float,
        pressure_GPa: float = 0.0,
        field_T: float = 0.0,
        strain_ab: float = 0.0,
        *,
        include_zpe: bool = False,
    ) -> float:
        h = self.enthalpy_meV(pressure_GPa=pressure_GPa, strain_ab=strain_ab, include_zpe=include_zpe)
        _, _, u_el = self._electronic_free_energy_and_entropy(temperature_K, field_T=field_T)
        _, _, u_vib = self._vibrational_free_energy_and_entropy(temperature_K)
        return float(h + u_el + u_vib)


@dataclass
class SpinCrossoverModel:
    """Two-state cooperative spin-crossover model with optional 2D magnetic dilution."""

    low_spin: SpinStateSpec
    high_spin: SpinStateSpec
    cooperativity_gamma_meV: float = 0.0
    hs_magnetic_tc0_K: float = 0.0
    percolation_threshold: float = 0.0
    dilution_exponent: float = 1.0
    include_phonon_zpe: bool = False

    def __post_init__(self) -> None:
        self.cooperativity_gamma_meV = _check_finite(self.cooperativity_gamma_meV, "cooperativity_gamma_meV")
        self.hs_magnetic_tc0_K = _check_finite(self.hs_magnetic_tc0_K, "hs_magnetic_tc0_K")
        if self.hs_magnetic_tc0_K < 0.0:
            raise ValueError(f"hs_magnetic_tc0_K must be >= 0, got {self.hs_magnetic_tc0_K}.")
        self.percolation_threshold = _check_finite(self.percolation_threshold, "percolation_threshold")
        if not (0.0 <= self.percolation_threshold < 1.0):
            raise ValueError(f"percolation_threshold must be in [0, 1), got {self.percolation_threshold}.")
        self.dilution_exponent = _check_finite(self.dilution_exponent, "dilution_exponent")
        if self.dilution_exponent <= 0.0:
            raise ValueError(f"dilution_exponent must be > 0, got {self.dilution_exponent}.")

    @property
    def delta_volume_A3(self) -> float:
        return float(self.high_spin.volume_A3 - self.low_spin.volume_A3)

    def delta_single_ion_free_energy_meV(
        self,
        temperature_K: float,
        pressure_GPa: float = 0.0,
        field_T: float = 0.0,
        strain_ab: float = 0.0,
    ) -> float:
        f_hs = self.high_spin.free_energy_meV(
            temperature_K,
            pressure_GPa=pressure_GPa,
            field_T=field_T,
            strain_ab=strain_ab,
            include_zpe=self.include_phonon_zpe,
        )
        f_ls = self.low_spin.free_energy_meV(
            temperature_K,
            pressure_GPa=pressure_GPa,
            field_T=field_T,
            strain_ab=strain_ab,
            include_zpe=self.include_phonon_zpe,
        )
        return float(f_hs - f_ls)

    def delta_entropy_meV_per_K(self, temperature_K: float, field_T: float = 0.0) -> float:
        return float(
            self.high_spin.entropy_meV_per_K(temperature_K, field_T=field_T)
            - self.low_spin.entropy_meV_per_K(temperature_K, field_T=field_T)
        )

    def delta_enthalpy_meV(
        self,
        temperature_K: float,
        pressure_GPa: float = 0.0,
        field_T: float = 0.0,
        strain_ab: float = 0.0,
    ) -> float:
        return float(
            self.high_spin.internal_enthalpy_meV(
                temperature_K,
                pressure_GPa=pressure_GPa,
                field_T=field_T,
                strain_ab=strain_ab,
                include_zpe=self.include_phonon_zpe,
            )
            - self.low_spin.internal_enthalpy_meV(
                temperature_K,
                pressure_GPa=pressure_GPa,
                field_T=field_T,
                strain_ab=strain_ab,
                include_zpe=self.include_phonon_zpe,
            )
        )


@dataclass(frozen=True)
class SCOMeanFieldResult:
    temperature_K: float
    pressure_GPa: float
    field_T: float
    strain_ab: float
    delta_f_single_ion_meV: float
    gamma_equilibrium: float
    gamma_low_branch: float
    gamma_high_branch: float
    bistable: bool
    free_energy_equilibrium_meV: float
    free_energy_low_branch_meV: float
    free_energy_high_branch_meV: float


@dataclass(frozen=True)
class SCOCoexistenceResult:
    sweep_axis: Literal["temperature", "pressure"]
    coexistence_exists: bool
    fixed_value: float
    t_half_K: float | None
    p_half_GPa: float | None
    t_down_K: float | None
    t_up_K: float | None
    p_down_GPa: float | None
    p_up_GPa: float | None
    hysteresis_width: float
    is_first_order: bool
    gamma_crit_meV: float | None
    delta_gamma_jump: float
    delta_H_meV: float | None
    delta_S_meV_per_K: float | None
    delta_V_A3: float
    clapeyron_dT_dP_K_per_GPa: float | None


@dataclass(frozen=True)
class DFTUSensitivityResult:
    u_nominal_eV: float
    sigma_u_eV: float
    temperature_K: float
    d_delta_e_d_u_meV_per_eV: float
    d_pc_d_u_GPa_per_eV: float
    pc_nominal_GPa: float | None
    pc_low_u_GPa: float | None
    pc_high_u_GPa: float | None
    pc_min_GPa: float | None
    pc_max_GPa: float | None
    fit_rms_residual_meV: float
    ambient_state_uncertain: bool


def _gibbs_sd(gamma: float, f_ls: float, df_hl: float, gamma_coop: float, kt: float) -> float:
    g = f_ls + gamma * df_hl + gamma_coop * gamma * (1.0 - gamma)
    if kt > 0.0:
        if gamma > 0.0:
            g += kt * gamma * math.log(gamma)
        if gamma < 1.0:
            g += kt * (1.0 - gamma) * math.log(1.0 - gamma)
    return float(g)


def _solve_monotone_sd_root(
    df_hl: float,
    gamma_coop: float,
    kt: float,
    lo: float,
    hi: float,
) -> float:
    """Finds the unique root of `dg/dgamma = df_hl + Gamma*(1 - 2*gamma) + kT*ln(gamma/(1-gamma)) = 0` on `(lo, hi)`."""

    def dg(x: float) -> float:
        xc = min(max(x, 1.0e-300), 1.0 - 1.0e-16)
        return df_hl + gamma_coop * (1.0 - 2.0 * xc) + kt * math.log(xc / (1.0 - xc))

    # Handle extreme exponential tails stably without underflow
    eps_lo = max(lo, 1.0e-300)
    eps_hi = min(hi, 1.0 - 1.0e-16)
    if lo == 0.0:
        # Asymptotic: gamma ~ exp(-(df_hl + Gamma)/kT)
        arg_lo = -(df_hl + gamma_coop) / kt
        if arg_lo < -650.0:
            return 0.0
        eps_lo = min(0.5 * eps_hi, max(1.0e-300, 0.25 * math.exp(min(arg_lo, 0.0))))
        while dg(eps_lo) > 0.0 and eps_lo > 1.0e-300:
            eps_lo *= 0.1
    if hi == 1.0:
        arg_hi = (df_hl - gamma_coop) / kt
        if arg_hi < -650.0:
            return 1.0
        one_minus = min(0.5 * (1.0 - eps_lo), max(1.0e-16, 0.25 * math.exp(min(arg_hi, 0.0))))
        eps_hi = 1.0 - one_minus
        while dg(eps_hi) < 0.0 and one_minus > 1.0e-16:
            one_minus *= 0.1
            eps_hi = 1.0 - one_minus

    a, b = eps_lo, eps_hi
    fa, fb = dg(a), dg(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if fa > 0.0 and fb > 0.0:
        return a
    if fa < 0.0 and fb < 0.0:
        return b

    x = 0.5 * (a + b)
    for _ in range(100):
        fx = dg(x)
        if abs(fx) <= 1.0e-14 * max(1.0, abs(df_hl), abs(gamma_coop), kt):
            return x
        if fx < 0.0:
            a = x
        else:
            b = x
        if b - a <= 1.0e-15 * max(1.0, abs(x)):
            return 0.5 * (a + b)
        # Safeguarded Newton step
        d2 = kt / max(x * (1.0 - x), 1.0e-300) - 2.0 * gamma_coop
        if d2 > 0.0:
            x_new = x - fx / d2
            if a < x_new < b:
                x = x_new
                continue
        x = 0.5 * (a + b)
    return 0.5 * (a + b)


def solve_sco_mean_field(
    model: SpinCrossoverModel,
    temperature_K: float,
    pressure_GPa: float = 0.0,
    field_T: float = 0.0,
    strain_ab: float = 0.0,
) -> SCOMeanFieldResult:
    """
    Solves the Slichter–Drickamer / Wajnflasz–Pick cooperative mean-field free energy for
    equilibrium and metastable spinodal HS fractions `gamma in [0, 1]`.
    """
    t = _check_finite(temperature_K, "temperature_K")
    if t < 0.0:
        raise ValueError(f"temperature_K must be >= 0, got {t}.")
    p = _check_finite(pressure_GPa, "pressure_GPa")
    b = _check_finite(field_T, "field_T")
    eps = _check_finite(strain_ab, "strain_ab")

    f_ls = model.low_spin.free_energy_meV(t, p, b, eps, include_zpe=model.include_phonon_zpe)
    f_hs = model.high_spin.free_energy_meV(t, p, b, eps, include_zpe=model.include_phonon_zpe)
    df_hl = float(f_hs - f_ls)
    gam_c = float(model.cooperativity_gamma_meV)
    kt = KB_MEV_PER_K * t

    if t == 0.0:
        low_stable = (df_hl + gam_c) >= 0.0
        high_stable = (df_hl - gam_c) <= 0.0
        if gam_c < 0.0:
            # Anticooperative convexity (-Gamma > 0) admits an interior mixed ground state gamma in (0, 1).
            g_low = g_high = min(1.0, max(0.0, (df_hl + gam_c) / (2.0 * gam_c)))
            bistable = False
        elif low_stable and high_stable and gam_c > 0.0:
            g_low, g_high = 0.0, 1.0
            bistable = True
        elif df_hl <= 0.0:
            g_low = g_high = 1.0
            bistable = False
        else:
            g_low = g_high = 0.0
            bistable = False
        e_low = _gibbs_sd(g_low, f_ls, df_hl, gam_c, 0.0)
        e_high = _gibbs_sd(g_high, f_ls, df_hl, gam_c, 0.0)
        if e_high < e_low:
            g_eq, e_eq = g_high, e_high
        else:
            g_eq, e_eq = g_low, e_low
        return SCOMeanFieldResult(
            temperature_K=t,
            pressure_GPa=p,
            field_T=b,
            strain_ab=eps,
            delta_f_single_ion_meV=df_hl,
            gamma_equilibrium=g_eq,
            gamma_low_branch=g_low,
            gamma_high_branch=g_high,
            bistable=bistable,
            free_energy_equilibrium_meV=e_eq,
            free_energy_low_branch_meV=e_low,
            free_energy_high_branch_meV=e_high,
        )

    if gam_c <= 2.0 * kt:
        if gam_c == 0.0:
            # Exact closed-form logistic solution for non-interacting SCO
            x = df_hl / kt
            if x >= 0.0:
                ex = math.exp(-min(x, 700.0))
                g_root = ex / (1.0 + ex)
            else:
                ex = math.exp(max(x, -700.0))
                g_root = 1.0 / (1.0 + ex)
        else:
            g_root = _solve_monotone_sd_root(df_hl, gam_c, kt, 0.0, 1.0)
        e_root = _gibbs_sd(g_root, f_ls, df_hl, gam_c, kt)
        return SCOMeanFieldResult(
            temperature_K=t,
            pressure_GPa=p,
            field_T=b,
            strain_ab=eps,
            delta_f_single_ion_meV=df_hl,
            gamma_equilibrium=g_root,
            gamma_low_branch=g_root,
            gamma_high_branch=g_root,
            bistable=False,
            free_energy_equilibrium_meV=e_root,
            free_energy_low_branch_meV=e_root,
            free_energy_high_branch_meV=e_root,
        )

    # Cooperative double-well regime: Gamma > 2 * k_B * T
    s_sp = math.sqrt(max(0.0, 1.0 - 2.0 * kt / gam_c))
    g_sp_m = 0.5 * (1.0 - s_sp)
    g_sp_p = 0.5 * (1.0 + s_sp)

    def dg(x: float) -> float:
        return df_hl + gam_c * (1.0 - 2.0 * x) + kt * math.log(x / (1.0 - x))

    has_low = dg(g_sp_m) > 0.0
    has_high = dg(g_sp_p) < 0.0

    g_low_val = _solve_monotone_sd_root(df_hl, gam_c, kt, 0.0, g_sp_m) if has_low else None
    g_high_val = _solve_monotone_sd_root(df_hl, gam_c, kt, g_sp_p, 1.0) if has_high else None

    if g_low_val is not None and g_high_val is not None:
        e_low = _gibbs_sd(g_low_val, f_ls, df_hl, gam_c, kt)
        e_high = _gibbs_sd(g_high_val, f_ls, df_hl, gam_c, kt)
        bistable = True
        if e_high < e_low:
            g_eq, e_eq = g_high_val, e_high
        else:
            g_eq, e_eq = g_low_val, e_low
        return SCOMeanFieldResult(
            temperature_K=t,
            pressure_GPa=p,
            field_T=b,
            strain_ab=eps,
            delta_f_single_ion_meV=df_hl,
            gamma_equilibrium=g_eq,
            gamma_low_branch=g_low_val,
            gamma_high_branch=g_high_val,
            bistable=bistable,
            free_energy_equilibrium_meV=e_eq,
            free_energy_low_branch_meV=e_low,
            free_energy_high_branch_meV=e_high,
        )

    g_only = g_low_val if g_low_val is not None else (g_high_val if g_high_val is not None else 0.5)
    e_only = _gibbs_sd(g_only, f_ls, df_hl, gam_c, kt)
    return SCOMeanFieldResult(
        temperature_K=t,
        pressure_GPa=p,
        field_T=b,
        strain_ab=eps,
        delta_f_single_ion_meV=df_hl,
        gamma_equilibrium=g_only,
        gamma_low_branch=g_only,
        gamma_high_branch=g_only,
        bistable=False,
        free_energy_equilibrium_meV=e_only,
        free_energy_low_branch_meV=e_only,
        free_energy_high_branch_meV=e_only,
    )


def _spinodal_df_halfwidth_meV(gamma_coop: float, kt: float) -> float:
    """Half-width `Delta f_sp >= 0` of the Slichter–Drickamer bistability window `|Delta f_HL| <= Delta f_sp`."""
    if gamma_coop <= 2.0 * kt:
        return 0.0
    if kt <= 0.0:
        return float(gamma_coop)
    s = math.sqrt(1.0 - 2.0 * kt / gamma_coop)
    return float(gamma_coop * s - kt * math.log((1.0 + s) / (1.0 - s)))


def _find_bracketed_root(
    fn,
    lo: float,
    hi: float,
    *,
    n_scan: int = 256,
    tol: float = 1.0e-12,
) -> float | None:
    xs = np.linspace(float(lo), float(hi), int(n_scan))
    vals = [float(fn(float(x))) for x in xs]
    for i in range(len(xs) - 1):
        a, b = float(xs[i]), float(xs[i + 1])
        fa, fb = vals[i], vals[i + 1]
        if fa == 0.0:
            return a
        if fa * fb <= 0.0:
            for _ in range(90):
                m = 0.5 * (a + b)
                fm = float(fn(m))
                if abs(fm) <= tol or abs(b - a) <= tol * max(1.0, abs(m)):
                    return m
                if fa * fm <= 0.0:
                    b, fb = m, fm
                else:
                    a, fa = m, fm
            return 0.5 * (a + b)
    return None


def compute_sco_coexistence_and_hysteresis(
    model: SpinCrossoverModel,
    *,
    temperature_K: float | None = None,
    pressure_GPa: float | None = None,
    field_T: float = 0.0,
    strain_ab: float = 0.0,
    t_bounds_K: Tuple[float, float] = (1.0e-2, 3000.0),
    p_bounds_GPa: Tuple[float, float] = (-20.0, 100.0),
) -> SCOCoexistenceResult:
    """
    Computes exact Maxwell thermodynamic coexistence (`Delta f_HL = 0`), Clausius–Clapeyron slope,
    first-order jump `Delta gamma`, and spinodal hysteresis boundaries along either temperature
    (at fixed `pressure_GPa`) or pressure (at fixed `temperature_K`).
    """
    if (temperature_K is None) == (pressure_GPa is None):
        raise ValueError("Specify exactly one of temperature_K (pressure sweep) or pressure_GPa (temperature sweep).")
    b = _check_finite(field_T, "field_T")
    eps = _check_finite(strain_ab, "strain_ab")
    dv = model.delta_volume_A3
    gam_c = model.cooperativity_gamma_meV

    if temperature_K is not None:
        t = _check_finite(temperature_K, "temperature_K")
        if t < 0.0:
            raise ValueError(f"temperature_K must be >= 0, got {t}.")
        kt = KB_MEV_PER_K * t
        # Linear in P: df_hl(T, P) = df_hl(T, 0) + P * dV * GPA_A3_TO_MEV
        df0 = model.delta_single_ion_free_energy_meV(t, 0.0, b, eps)
        slope_p = dv * GPA_A3_TO_MEV
        if abs(slope_p) <= 1.0e-15:
            p_half = None
        else:
            p_cand = -df0 / slope_p
            p_half = float(p_cand) if (p_bounds_GPa[0] <= p_cand <= p_bounds_GPa[1]) else None

        if p_half is None:
            return SCOCoexistenceResult(
                sweep_axis="pressure",
                coexistence_exists=False,
                fixed_value=t,
                t_half_K=t,
                p_half_GPa=None,
                t_down_K=None,
                t_up_K=None,
                p_down_GPa=None,
                p_up_GPa=None,
                hysteresis_width=0.0,
                is_first_order=False,
                gamma_crit_meV=2.0 * kt,
                delta_gamma_jump=0.0,
                delta_H_meV=None,
                delta_S_meV_per_K=None,
                delta_V_A3=dv,
                clapeyron_dT_dP_K_per_GPa=None,
            )

        df_sp = _spinodal_df_halfwidth_meV(gam_c, kt)
        dp_sp = abs(df_sp / slope_p)
        p_down = float(p_half - dp_sp)
        p_up = float(p_half + dp_sp)
        is_first = bool(gam_c > 2.0 * kt)
        if is_first:
            mf_coex = solve_sco_mean_field(model, t, p_half, b, eps)
            dgamma = float(mf_coex.gamma_high_branch - mf_coex.gamma_low_branch)
        else:
            dgamma = 0.0
        dh = model.delta_enthalpy_meV(t, p_half, b, eps)
        ds = model.delta_entropy_meV_per_K(t, b)
        clap = float(slope_p / ds) if abs(ds) > 1.0e-15 else None
        return SCOCoexistenceResult(
            sweep_axis="pressure",
            coexistence_exists=True,
            fixed_value=t,
            t_half_K=t,
            p_half_GPa=p_half,
            t_down_K=None,
            t_up_K=None,
            p_down_GPa=p_down,
            p_up_GPa=p_up,
            hysteresis_width=float(p_up - p_down),
            is_first_order=is_first,
            gamma_crit_meV=2.0 * kt,
            delta_gamma_jump=dgamma,
            delta_H_meV=dh,
            delta_S_meV_per_K=ds,
            delta_V_A3=dv,
            clapeyron_dT_dP_K_per_GPa=clap,
        )

    # Fixed pressure_GPa -> temperature sweep
    p = _check_finite(pressure_GPa, "pressure_GPa")
    t_half = _find_bracketed_root(
        lambda tt: model.delta_single_ion_free_energy_meV(tt, p, b, eps),
        t_bounds_K[0],
        t_bounds_K[1],
    )
    if t_half is None:
        return SCOCoexistenceResult(
            sweep_axis="temperature",
            coexistence_exists=False,
            fixed_value=p,
            t_half_K=None,
            p_half_GPa=p,
            t_down_K=None,
            t_up_K=None,
            p_down_GPa=None,
            p_up_GPa=None,
            hysteresis_width=0.0,
            is_first_order=False,
            gamma_crit_meV=None,
            delta_gamma_jump=0.0,
            delta_H_meV=None,
            delta_S_meV_per_K=None,
            delta_V_A3=dv,
            clapeyron_dT_dP_K_per_GPa=None,
        )

    kt_half = KB_MEV_PER_K * t_half
    is_first = bool(gam_c > 2.0 * kt_half)
    if is_first:
        mf_coex = solve_sco_mean_field(model, t_half, p, b, eps)
        dgamma = float(mf_coex.gamma_high_branch - mf_coex.gamma_low_branch)
        # Search outward from coexistence along both directions regardless of sign(Delta_S).
        def _edge(tt: float) -> float:
            return abs(model.delta_single_ion_free_energy_meV(tt, p, b, eps)) - _spinodal_df_halfwidth_meV(
                gam_c, KB_MEV_PER_K * tt
            )

        t_up = _find_bracketed_root(_edge, t_half, t_bounds_K[1])
        t_down = _find_bracketed_root(_edge, t_half, t_bounds_K[0])
        # NaN when one spinodal does not exist inside t_bounds_K (e.g. HS stays metastable down to T = 0)
        hyst = float((t_up - t_down) if (t_up is not None and t_down is not None) else math.nan)
    else:
        dgamma = 0.0
        t_down = t_half
        t_up = t_half
        hyst = 0.0

    dh = model.delta_enthalpy_meV(t_half, p, b, eps)
    ds = model.delta_entropy_meV_per_K(t_half, b)
    clap = float((dv * GPA_A3_TO_MEV) / ds) if abs(ds) > 1.0e-15 else None
    return SCOCoexistenceResult(
        sweep_axis="temperature",
        coexistence_exists=True,
        fixed_value=p,
        t_half_K=t_half,
        p_half_GPa=p,
        t_down_K=t_down,
        t_up_K=t_up,
        p_down_GPa=None,
        p_up_GPa=None,
        hysteresis_width=hyst,
        is_first_order=is_first,
        gamma_crit_meV=2.0 * kt_half,
        delta_gamma_jump=dgamma,
        delta_H_meV=dh,
        delta_S_meV_per_K=ds,
        delta_V_A3=dv,
        clapeyron_dT_dP_K_per_GPa=clap,
    )


def scan_sco_magnetic_phase_diagram(
    model: SpinCrossoverModel,
    pressures_GPa: Sequence[float],
    *,
    temperatures_K: Sequence[float] | None = None,
    field_T: float = 0.0,
    strain_ab: float = 0.0,
) -> Dict[str, Any]:
    """
    Scans `pressures_GPa` to compute SCO coexistence `T_{1/2}(P)`, spinodal bounds, and
    self-consistent percolation-diluted 2D magnetic ordering temperature `T_mag(P)`.
    """
    p_arr = np.asarray(pressures_GPa, dtype=np.float64).reshape(-1)
    if p_arr.size == 0 or not np.all(np.isfinite(p_arr)):
        raise ValueError("pressures_GPa must be a non-empty sequence of finite floats.")

    t_half_list: List[float | None] = []
    t_down_list: List[float | None] = []
    t_up_list: List[float | None] = []
    t_mag_arr = np.zeros(p_arr.size, dtype=np.float64)
    gamma_at_tmag = np.zeros(p_arr.size, dtype=np.float64)

    tc0 = float(model.hs_magnetic_tc0_K)
    pc = float(model.percolation_threshold)
    nu = float(model.dilution_exponent)

    def _t_mag_from_gamma(gam: float) -> float:
        if tc0 <= 0.0 or gam <= pc:
            return 0.0
        return float(tc0 * (((gam - pc) / (1.0 - pc)) ** nu))

    for i, p_val in enumerate(p_arr):
        coex = compute_sco_coexistence_and_hysteresis(
            model, pressure_GPa=float(p_val), field_T=field_T, strain_ab=strain_ab
        )
        t_half_list.append(coex.t_half_K)
        t_down_list.append(coex.t_down_K)
        t_up_list.append(coex.t_up_K)

        if tc0 <= 0.0:
            t_mag_arr[i] = 0.0
            gamma_at_tmag[i] = solve_sco_mean_field(model, 0.0, float(p_val), field_T, strain_ab).gamma_equilibrium
            continue

        # Self-consistent T = T_mag(gamma_eq(T, P)) on [0, tc0]
        g0 = solve_sco_mean_field(model, 0.0, float(p_val), field_T, strain_ab).gamma_equilibrium
        if _t_mag_from_gamma(g0) <= 0.0:
            # Resolve both regular crossings and narrow near-tangent re-entrant magnetic windows.
            def _excess(tt: float) -> float:
                gt = solve_sco_mean_field(model, tt, float(p_val), field_T, strain_ab).gamma_equilibrium
                return _t_mag_from_gamma(gt) - tt

            grid = np.linspace(0.0, tc0, 129).tolist()
            values = [_excess(t) for t in grid]
            t_sol = 0.0
            for j in range(len(grid) - 1, 0, -1):
                lo, hi = grid[j], grid[j]
                if values[j] >= 0.0:
                    hi = grid[min(j + 1, len(grid) - 1)]
                elif j < len(grid) - 1 and values[j - 1] < values[j] >= values[j + 1]:
                    left, right = grid[j - 1], grid[j + 1]
                    for _ in range(50):
                        u_pt = (2.0 * left + right) / 3.0
                        v_pt = (left + 2.0 * right) / 3.0
                        if _excess(u_pt) < _excess(v_pt):
                            left = u_pt
                        else:
                            right = v_pt
                    lo, hi = 0.5 * (left + right), grid[j + 1]
                    if _excess(lo) < 0.0:
                        continue
                else:
                    continue
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if _excess(mid) >= 0.0:
                        lo = mid
                    else:
                        hi = mid
                t_sol = lo
                break
            t_mag_arr[i] = t_sol
            gamma_at_tmag[i] = solve_sco_mean_field(model, t_sol, float(p_val), field_T, strain_ab).gamma_equilibrium
        else:
            # Find highest T in [0, tc0] where T_mag(gamma_eq(T, P)) >= T via bisection
            lo, hi = 0.0, tc0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                gm = solve_sco_mean_field(model, mid, float(p_val), field_T, strain_ab).gamma_equilibrium
                if _t_mag_from_gamma(gm) >= mid:
                    lo = mid
                else:
                    hi = mid
            t_sol = 0.5 * (lo + hi)
            t_mag_arr[i] = t_sol
            gamma_at_tmag[i] = solve_sco_mean_field(model, t_sol, float(p_val), field_T, strain_ab).gamma_equilibrium

    out: Dict[str, Any] = {
        "pressures_GPa": p_arr,
        "t_half_K": t_half_list,
        "t_down_K": t_down_list,
        "t_up_K": t_up_list,
        "t_mag_K": t_mag_arr,
        "gamma_hs_at_t_mag": gamma_at_tmag,
    }
    if temperatures_K is not None:
        t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        gam_grid = np.zeros((t_arr.size, p_arr.size), dtype=np.float64)
        bist_grid = np.zeros((t_arr.size, p_arr.size), dtype=bool)
        for it, tv in enumerate(t_arr):
            for ip, pv in enumerate(p_arr):
                r = solve_sco_mean_field(model, float(tv), float(pv), field_T, strain_ab)
                gam_grid[it, ip] = r.gamma_equilibrium
                bist_grid[it, ip] = r.bistable
        out["temperatures_K"] = t_arr
        out["gamma_hs_grid"] = gam_grid
        out["bistable_grid"] = bist_grid
    return out


def build_3d_cef_spin_crossover_model(
    shell: str,
    *,
    ten_Dq_ls_meV: float,
    ten_Dq_hs_meV: float,
    racah_B_meV: float,
    racah_C_meV: float,
    soc_meV: float = 0.0,
    volume_ls_A3: float,
    volume_hs_A3: float,
    delta_e0_hl_meV: float,
    phonon_energies_ls_meV: Sequence[float] = (),
    phonon_energies_hs_meV: Sequence[float] = (),
    multiplet_window_meV: float = 150.0,
    cooperativity_gamma_meV: float = 0.0,
    hs_magnetic_tc0_K: float = 0.0,
    percolation_threshold: float = 0.0,
) -> SpinCrossoverModel:
    """
    Constructs a `SpinCrossoverModel` whose LS and HS electronic multiplet fine-structure spectra
    are diagonalized from the exact `3d^n` Fock-space solver `equipoise.single_ion.solve_single_ion`
    at `ten_Dq_ls_meV` (LS regime) and `ten_Dq_hs_meV` (HS regime), calibrated to `delta_e0_hl_meV`.
    """
    from .single_ion import solve_single_ion

    sh = str(shell).strip().lower()
    if sh not in ("d4", "d5", "d6", "d7"):
        raise ValueError(f"Spin-crossover 3d shells must be one of d4, d5, d6, d7; got {shell!r}.")

    def _extract_state(ten_dq: float, label: str, e0: float, vol: float, ph: Sequence[float]) -> SpinStateSpec:
        res = solve_single_ion(
            {
                "shell": sh,
                "energy_unit": "meV",
                "crystal_field": {
                    "ten_Dq": float(ten_dq),
                    "racah_B": float(racah_B_meV),
                    "racah_C": float(racah_C_meV),
                },
                "soc": float(soc_meV),
            }
        )
        e_rel = np.asarray(res.energies_meV, dtype=np.float64)
        e_rel = e_rel - float(e_rel[0])
        keep = e_rel <= float(multiplet_window_meV)
        levels = tuple(float(x) for x in e_rel[keep])
        # Compute ground-state total spin S from <S^2> = S(S+1) on the lowest eigenstate
        v0 = res.eigenvectors[:, 0]
        mod = res.model
        s2_op = mod.Sx @ mod.Sx + mod.Sy @ mod.Sy + mod.Sz @ mod.Sz
        s2_val = float(np.real(np.vdot(v0, s2_op @ v0)))
        s_est = max(0.0, 0.5 * (-1.0 + math.sqrt(max(0.0, 1.0 + 4.0 * s2_val))))
        s_quant = 0.5 * float(round(2.0 * s_est))
        vk = np.asarray(res.eigenvectors)[:, keep]
        mz = vk.conj().T @ np.asarray(mod.Mz) @ vk
        mz = 0.5 * (mz + mz.conj().T)
        return SpinStateSpec(
            label=label,
            spin_s=s_quant,
            orbital_degeneracy=1,
            e0_meV=e0,
            volume_A3=vol,
            phonon_energies_meV=tuple(float(w) for w in ph),
            energy_levels_meV=levels,
            moment_matrix_muB=tuple(tuple(complex(x) for x in row) for row in mz),
        )

    ls_spec = _extract_state(ten_Dq_ls_meV, f"{sh}_LS", 0.0, volume_ls_A3, phonon_energies_ls_meV)
    hs_spec = _extract_state(ten_Dq_hs_meV, f"{sh}_HS", float(delta_e0_hl_meV), volume_hs_A3, phonon_energies_hs_meV)
    if not (ls_spec.spin_s < hs_spec.spin_s):
        raise ValueError(
            f"ten_Dq_ls_meV={ten_Dq_ls_meV} gives ground state S={ls_spec.spin_s} and "
            f"ten_Dq_hs_meV={ten_Dq_hs_meV} gives S={hs_spec.spin_s}; low-spin state must have smaller spin."
        )
    return SpinCrossoverModel(
        low_spin=ls_spec,
        high_spin=hs_spec,
        cooperativity_gamma_meV=cooperativity_gamma_meV,
        hs_magnetic_tc0_K=hs_magnetic_tc0_K,
        percolation_threshold=percolation_threshold,
    )


def compute_dft_u_sco_uncertainty(
    u_eff_eV: Sequence[float],
    delta_e_hl_meV: Sequence[float],
    *,
    base_model: SpinCrossoverModel,
    u_nominal_eV: float,
    sigma_u_eV: float,
    temperature_K: float = 300.0,
    field_T: float = 0.0,
    strain_ab: float = 0.0,
) -> DFTUSensitivityResult:
    """
    Fits DFT+`U` spin-state splitting `Delta E_HL(U)` vs `U_eff` and propagates `U_nominal +/- sigma_U`
    into critical pressure bounds `[P_c_min, P_c_max]` and ambient-state uncertainty diagnostics.
    """
    u_arr = np.asarray(u_eff_eV, dtype=np.float64).reshape(-1)
    de_arr = np.asarray(delta_e_hl_meV, dtype=np.float64).reshape(-1)
    if u_arr.size < 2 or u_arr.size != de_arr.size:
        raise ValueError("u_eff_eV and delta_e_hl_meV must have the same length >= 2.")
    if not (np.all(np.isfinite(u_arr)) and np.all(np.isfinite(de_arr))):
        raise ValueError("u_eff_eV and delta_e_hl_meV must be finite.")
    u_nom = _check_finite(u_nominal_eV, "u_nominal_eV")
    sig_u = _check_finite(sigma_u_eV, "sigma_u_eV")
    if sig_u < 0.0:
        raise ValueError(f"sigma_u_eV must be >= 0, got {sig_u}.")
    if float(np.ptp(u_arr)) <= 1.0e-12:
        raise ValueError("u_eff_eV must contain at least two distinct U values.")

    # Linear fit: de(U) = intercept + slope * U
    design = np.column_stack([np.ones_like(u_arr), u_arr])
    coeff, _, _, _ = np.linalg.lstsq(design, de_arr, rcond=None)
    intercept, slope = float(coeff[0]), float(coeff[1])
    rms = float(np.sqrt(np.mean((de_arr - (intercept + slope * u_arr)) ** 2)))

    dv = base_model.delta_volume_A3
    if abs(dv) <= 1.0e-15:
        raise ValueError("base_model.delta_volume_A3 must be non-zero to compute dP_c/dU.")
    dpc_du = -slope / (dv * GPA_A3_TO_MEV)

    def _pc_at_u(u_val: float) -> float | None:
        de_u = intercept + slope * u_val
        hs_u = replace(base_model.high_spin, e0_meV=base_model.low_spin.e0_meV + de_u)
        m_u = replace(base_model, high_spin=hs_u)
        coex = compute_sco_coexistence_and_hysteresis(
            m_u,
            temperature_K=temperature_K,
            field_T=field_T,
            strain_ab=strain_ab,
            p_bounds_GPa=(-1.0e4, 1.0e4),
        )
        return coex.p_half_GPa

    pc_nom = _pc_at_u(u_nom)
    pc_lo = _pc_at_u(u_nom - sig_u)
    pc_hi = _pc_at_u(u_nom + sig_u)
    valid = [x for x in (pc_lo, pc_nom, pc_hi) if x is not None]
    pc_min = min(valid) if valid else None
    pc_max = max(valid) if valid else None
    uncertain = bool(pc_min is not None and pc_max is not None and pc_min <= 0.0 <= pc_max)
    return DFTUSensitivityResult(
        u_nominal_eV=u_nom,
        sigma_u_eV=sig_u,
        temperature_K=float(temperature_K),
        d_delta_e_d_u_meV_per_eV=slope,
        d_pc_d_u_GPa_per_eV=float(dpc_du),
        pc_nominal_GPa=pc_nom,
        pc_low_u_GPa=pc_lo,
        pc_high_u_GPa=pc_hi,
        pc_min_GPa=pc_min,
        pc_max_GPa=pc_max,
        fit_rms_residual_meV=rms,
        ambient_state_uncertain=uncertain,
    )


# ============================================================================
# 2D Microscopic Lattice Cooperative SCO + Magnetic Exchange
# ============================================================================


@dataclass(frozen=True)
class LatticeSCOSpec:
    """2D periodic Blume–Capel-like cooperative SCO + Ising magnetic exchange specification."""

    model: SpinCrossoverModel
    lattice: Literal["square", "triangular", "honeycomb"] = "square"
    l1: int = 3
    l2: int = 3
    j_elastic_meV: float = 0.0
    j_magnetic_meV: float = 0.0  # < 0 ferromagnetic, > 0 antiferromagnetic

    def __post_init__(self) -> None:
        if self.lattice not in ("square", "triangular", "honeycomb"):
            raise ValueError(f"Unsupported lattice {self.lattice!r}; expected 'square', 'triangular', or 'honeycomb'.")
        if int(self.l1) < 2 or int(self.l2) < 2:
            raise ValueError(f"l1 and l2 must be >= 2, got ({self.l1}, {self.l2}).")
        object.__setattr__(self, "l1", int(self.l1))
        object.__setattr__(self, "l2", int(self.l2))
        object.__setattr__(self, "j_elastic_meV", _check_finite(self.j_elastic_meV, "j_elastic_meV"))
        object.__setattr__(self, "j_magnetic_meV", _check_finite(self.j_magnetic_meV, "j_magnetic_meV"))

    @property
    def num_sites(self) -> int:
        return (2 * self.l1 * self.l2) if self.lattice == "honeycomb" else (self.l1 * self.l2)

    def build_bonds_and_sublattice_signs(self) -> Tuple[np.ndarray, np.ndarray]:
        """Returns `(bonds [n_bonds, 2] undirected unique pairs, stagger_signs [N])`."""
        l1, l2 = self.l1, self.l2
        edge_set: set[Tuple[int, int]] = set()
        if self.lattice == "square":
            n = l1 * l2
            signs = np.ones(n, dtype=np.float64)
            for x in range(l1):
                for y in range(l2):
                    u = x * l2 + y
                    signs[u] = 1.0 if ((x + y) % 2 == 0) else -1.0
                    v1 = ((x + 1) % l1) * l2 + y
                    v2 = x * l2 + ((y + 1) % l2)
                    for v in (v1, v2):
                        if u != v:
                            edge_set.add((min(u, v), max(u, v)))
        elif self.lattice == "triangular":
            n = l1 * l2
            signs = np.ones(n, dtype=np.float64)
            for x in range(l1):
                for y in range(l2):
                    u = x * l2 + y
                    v1 = ((x + 1) % l1) * l2 + y
                    v2 = x * l2 + ((y + 1) % l2)
                    v3 = ((x + 1) % l1) * l2 + ((y + 1) % l2)
                    for v in (v1, v2, v3):
                        if u != v:
                            edge_set.add((min(u, v), max(u, v)))
        else:
            # Honeycomb: 2 sublattices A (even) and B (odd) per (x, y) cell
            n = 2 * l1 * l2
            signs = np.ones(n, dtype=np.float64)
            for x in range(l1):
                for y in range(l2):
                    u_a = 2 * (x * l2 + y)
                    u_b = u_a + 1
                    signs[u_a] = 1.0
                    signs[u_b] = -1.0
                    nbrs = (
                        u_b,
                        2 * (((x - 1) % l1) * l2 + y) + 1,
                        2 * (x * l2 + ((y - 1) % l2)) + 1,
                    )
                    for v in nbrs:
                        if u_a != v:
                            edge_set.add((min(u_a, v), max(u_a, v)))
        bonds = np.array(sorted(edge_set), dtype=np.int64).reshape(-1, 2)
        return bonds, signs


def _lattice_sco_effective_fields(
    spec: LatticeSCOSpec,
    temperature_K: float,
    pressure_GPa: float,
    field_T: float,
) -> Tuple[float, float]:
    """Returns `(delta_eff_meV, h_b_meV)` so non-interacting 3-state partition reproduces single-ion SCO."""
    t = _check_finite(temperature_K, "temperature_K")
    if t <= 0.0:
        raise ValueError(f"temperature_K must be > 0 for lattice SCO thermodynamics, got {t}.")
    if spec.model.cooperativity_gamma_meV != 0.0:
        raise ValueError(
            "The lattice model has its own cooperativity (j_elastic_meV); set cooperativity_gamma_meV = 0 in "
            "SpinCrossoverModel (mean-field equivalent: Gamma = 2 * z * j_elastic_meV)."
        )
    kt = KB_MEV_PER_K * t
    b = _check_finite(field_T, "field_T")
    hs = spec.model.high_spin
    # tau = +/-1 carries the thermal moment of the free ion: tanh(h_b / kT) = <S_z> / S (Brillouin function)
    x = abs(hs.g_factor * MUB_MEV_PER_T * b) / kt
    n_up = n_dn = 1.0
    if hs.spin_s > 0.0 and x > 0.0:
        k = np.arange(0.0, 2.0 * hs.spin_s + 0.5)
        w = np.exp(-np.minimum(k * x, 700.0))
        n_up = float(np.sum((2.0 * hs.spin_s - k) * w))
        n_dn = float(np.sum(k * w))
    h_b = math.copysign(0.5 * kt * math.log(n_up / n_dn), hs.g_factor * b) if n_up != n_dn else 0.0
    # Delta f_HL(T, P, B) contains the moments of both spin states so Z_HS / Z_LS equals that of the free ion
    df_b = spec.model.delta_single_ion_free_energy_meV(t, pressure_GPa=pressure_GPa, field_T=b)
    delta_eff = df_b + abs(h_b) + kt * math.log1p(math.exp(-2.0 * abs(h_b) / kt))
    return float(delta_eff), float(h_b)


def exact_enumerate_2d_sco_cluster(
    spec: LatticeSCOSpec,
    temperature_K: float,
    pressure_GPa: float = 0.0,
    field_T: float = 0.0,
) -> Dict[str, float]:
    """
    Exact `3^N` configurational partition-function enumeration of the 2D cooperative SCO +
    magnetic exchange Hamiltonian (`N <= 12`). Note: `energy_per_site_meV` is the thermal average
    of the temperature-dependent effective Hamiltonian (not raw internal energy `U`; do not
    differentiate it with respect to `T` for heat capacity).
    """
    n = spec.num_sites
    if n > 12:
        raise ValueError(f"exact_enumerate_2d_sco_cluster supports N <= 12 sites (got N={n}).")
    kt = KB_MEV_PER_K * _check_finite(temperature_K, "temperature_K")
    if kt <= 0.0:
        raise ValueError("temperature_K must be > 0.")
    beta = 1.0 / kt
    delta_eff, h_b = _lattice_sco_effective_fields(spec, temperature_K, pressure_GPa, field_T)
    bonds, signs = spec.build_bonds_and_sublattice_signs()
    u_idx = bonds[:, 0]
    v_idx = bonds[:, 1]
    j_el = float(spec.j_elastic_meV)
    j_mg = float(spec.j_magnetic_meV)

    n_states = 3 ** n
    powers = (3 ** np.arange(n, dtype=np.int64))[None, :]
    chunk = min(n_states, 65536)

    # First pass: global minimum energy for overflow-free Boltzmann weights
    e_min = float("inf")
    for start in range(0, n_states, chunk):
        stop = min(n_states, start + chunk)
        idx = np.arange(start, stop, dtype=np.int64)[:, None]
        digits = (idx // powers) % 3  # 0 -> 0 (LS), 1 -> +1 (HS+), 2 -> -1 (HS-)
        tau = np.where(digits == 2, -1, digits).astype(np.float64)
        gam = (digits != 0).astype(np.float64)
        sig = 2.0 * gam - 1.0
        e_chunk = delta_eff * np.sum(gam, axis=1) - h_b * np.sum(tau, axis=1)
        if bonds.shape[0] > 0:
            if j_el != 0.0:
                e_chunk = e_chunk - j_el * np.sum(sig[:, u_idx] * sig[:, v_idx], axis=1)
            if j_mg != 0.0:
                e_chunk = e_chunk + j_mg * np.sum(tau[:, u_idx] * tau[:, v_idx], axis=1)
        cm = float(np.min(e_chunk))
        if cm < e_min:
            e_min = cm

    # Second pass: accumulate exact partition sums
    z_sum = 0.0
    sum_g = 0.0
    sum_g2 = 0.0
    sum_m2 = 0.0
    sum_ms2 = 0.0
    sum_absm = 0.0
    sum_e = 0.0
    inv_n = 1.0 / float(n)
    for start in range(0, n_states, chunk):
        stop = min(n_states, start + chunk)
        idx = np.arange(start, stop, dtype=np.int64)[:, None]
        digits = (idx // powers) % 3
        tau = np.where(digits == 2, -1, digits).astype(np.float64)
        gam = (digits != 0).astype(np.float64)
        sig = 2.0 * gam - 1.0
        e_chunk = delta_eff * np.sum(gam, axis=1) - h_b * np.sum(tau, axis=1)
        if bonds.shape[0] > 0:
            if j_el != 0.0:
                e_chunk = e_chunk - j_el * np.sum(sig[:, u_idx] * sig[:, v_idx], axis=1)
            if j_mg != 0.0:
                e_chunk = e_chunk + j_mg * np.sum(tau[:, u_idx] * tau[:, v_idx], axis=1)
        w = np.exp(-beta * (e_chunk - e_min))
        g_bar = np.sum(gam, axis=1) * inv_n
        m_u = np.sum(tau, axis=1) * inv_n
        m_s = (tau @ signs) * inv_n
        z_sum += float(np.sum(w))
        sum_g += float(np.dot(w, g_bar))
        sum_g2 += float(np.dot(w, g_bar * g_bar))
        sum_m2 += float(np.dot(w, m_u * m_u))
        sum_ms2 += float(np.dot(w, m_s * m_s))
        sum_absm += float(np.dot(w, np.abs(m_u)))
        sum_e += float(np.dot(w, e_chunk * inv_n))

    g_mean = sum_g / z_sum
    g_var = max(0.0, sum_g2 / z_sum - g_mean * g_mean)
    return {
        "temperature_K": float(temperature_K),
        "pressure_GPa": float(pressure_GPa),
        "field_T": float(field_T),
        "gamma_hs": float(g_mean),
        "gamma_var": float(g_var),
        "m_uniform_sq": float(sum_m2 / z_sum),
        "m_staggered_sq": float(sum_ms2 / z_sum),
        "abs_m_uniform": float(sum_absm / z_sum),
        "energy_per_site_meV": float(sum_e / z_sum),
    }


def _greedy_vertex_coloring(num_sites: int, bonds: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Partitions `0..N-1` into independent color classes and pads neighbor lists for vectorized updates."""
    adj: List[List[int]] = [[] for _ in range(num_sites)]
    for u, v in bonds:
        adj[int(u)].append(int(v))
        adj[int(v)].append(int(u))
    colors = [-1] * num_sites
    for u in range(num_sites):
        used = {colors[v] for v in adj[u] if colors[v] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[u] = c
    n_colors = max(colors) + 1 if colors else 1
    classes = [np.array([u for u in range(num_sites) if colors[u] == c], dtype=np.int64) for c in range(n_colors)]
    max_deg = max((len(a) for a in adj), default=0)
    nbr_idx = np.zeros((num_sites, max_deg), dtype=np.int64)
    nbr_mask = np.zeros((num_sites, max_deg), dtype=np.float64)
    for u in range(num_sites):
        for k, v in enumerate(adj[u]):
            nbr_idx[u, k] = v
            nbr_mask[u, k] = 1.0
    return classes, nbr_idx, nbr_mask


@dataclass(frozen=True)
class LatticeSCOMCResult:
    temperatures_K: np.ndarray
    pressure_GPa: float
    field_T: float
    gamma_hs: np.ndarray
    gamma_hs_se: np.ndarray
    gamma_hs_bins: np.ndarray  # shape (n_bins, n_T)
    m_uniform_sq: np.ndarray
    m_uniform_sq_se: np.ndarray
    m_uniform_sq_bins: np.ndarray
    m_staggered_sq: np.ndarray
    m_staggered_sq_se: np.ndarray
    m_staggered_sq_bins: np.ndarray
    energy_per_site_meV: np.ndarray
    pt_swap_acceptance: float


def run_2d_spin_crossover_mc(
    spec: LatticeSCOSpec,
    temperatures_K: Sequence[float],
    pressure_GPa: float = 0.0,
    field_T: float = 0.0,
    *,
    n_therm: int = 1500,
    n_sweeps: int = 6000,
    n_bins: int = 12,
    use_parallel_tempering: bool = True,
    seed: int = 42,
) -> LatticeSCOMCResult:
    """
    Runs exact-detailed-balance vertex-colored heat-bath/Gibbs Monte Carlo (with optional
    parallel tempering) for the 2D cooperative SCO + magnetic exchange model.
    """
    t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if t_arr.size == 0 or np.any(t_arr <= 0.0) or not np.all(np.isfinite(t_arr)):
        raise ValueError("temperatures_K must be non-empty positive finite floats.")
    n_t = int(t_arr.size)
    n_b = int(n_bins)
    if n_b < 2:
        raise ValueError(f"n_bins must be >= 2 for batch standard errors, got {n_b}.")
    if int(n_sweeps) < n_b or int(n_therm) < 0:
        raise ValueError(f"n_sweeps must be >= n_bins ({n_b}) and n_therm >= 0, got {n_sweeps} and {n_therm}.")
    sweeps_per_bin = int(n_sweeps) // n_b

    n = spec.num_sites
    bonds, signs = spec.build_bonds_and_sublattice_signs()
    color_classes, nbr_idx, nbr_mask = _greedy_vertex_coloring(n, bonds)
    j_el = float(spec.j_elastic_meV)
    j_mg = float(spec.j_magnetic_meV)
    u_idx = bonds[:, 0]
    v_idx = bonds[:, 1]

    betas = 1.0 / (KB_MEV_PER_K * t_arr)
    delta_effs = np.empty(n_t, dtype=np.float64)
    h_bs = np.empty(n_t, dtype=np.float64)
    for it in range(n_t):
        delta_effs[it], h_bs[it] = _lattice_sco_effective_fields(spec, float(t_arr[it]), pressure_GPa, field_T)

    rng = np.random.default_rng(int(seed))
    # Replica states: shape (n_T, N), values in {-1, 0, +1}
    states = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(n_t, n))

    def _total_energies(st: np.ndarray) -> np.ndarray:
        tau = st.astype(np.float64)
        gam = (st != 0).astype(np.float64)
        sig = 2.0 * gam - 1.0
        e = delta_effs * np.sum(gam, axis=1) - h_bs * np.sum(tau, axis=1)
        if bonds.shape[0] > 0:
            if j_el != 0.0:
                e = e - j_el * np.sum(sig[:, u_idx] * sig[:, v_idx], axis=1)
            if j_mg != 0.0:
                e = e + j_mg * np.sum(tau[:, u_idx] * tau[:, v_idx], axis=1)
        return e

    def _heat_bath_sweep() -> None:
        for cls in color_classes:
            # Neighbor sums for all replicas and sites in this independent color class
            n_c = cls.size
            if nbr_idx.shape[1] > 0:
                nb_st = states[:, nbr_idx[cls]]  # (n_T, n_c, deg)
                mask = nbr_mask[cls][None, :, :]
                sum_sig = np.sum(((nb_st != 0).astype(np.float64) * 2.0 - 1.0) * mask, axis=2)
                sum_tau = np.sum(nb_st.astype(np.float64) * mask, axis=2)
            else:
                sum_sig = np.zeros((n_t, n_c), dtype=np.float64)
                sum_tau = np.zeros((n_t, n_c), dtype=np.float64)

            # Local energies for tau_i in {0 (LS), +1 (HS+), -1 (HS-)}:
            #   LS (sig=-1, gam=0, tau=0):  +j_el * sum_sig
            #   HS+ (sig=+1, gam=1, tau=+1): delta_eff - h_b - j_el * sum_sig + j_mg * sum_tau
            #   HS- (sig=+1, gam=1, tau=-1): delta_eff + h_b - j_el * sum_sig - j_mg * sum_tau
            e0 = j_el * sum_sig
            ep = delta_effs[:, None] - h_bs[:, None] - j_el * sum_sig + j_mg * sum_tau
            em = delta_effs[:, None] + h_bs[:, None] - j_el * sum_sig - j_mg * sum_tau

            e_min_loc = np.minimum(e0, np.minimum(ep, em))
            b_col = betas[:, None]
            w0 = np.exp(-b_col * (e0 - e_min_loc))
            wp = np.exp(-b_col * (ep - e_min_loc))
            wm = np.exp(-b_col * (em - e_min_loc))
            z_loc = w0 + wp + wm
            p0 = w0 / z_loc
            pp = wp / z_loc
            u_rand = rng.random((n_t, n_c))
            new_vals = np.where(u_rand < p0, 0, np.where(u_rand < p0 + pp, 1, -1)).astype(np.int8)
            states[:, cls] = new_vals

    pt_attempts = 0
    pt_accepts = 0

    def _pt_swap(parity: int) -> None:
        nonlocal pt_attempts, pt_accepts
        if not use_parallel_tempering or n_t < 2:
            return
        # Note: delta_eff(T) depends on T! Detailed balance for replica swap i <-> j requires:
        #   ln(P_acc) = -[beta_i * E_i(x_j) + beta_j * E_j(x_i) - beta_i * E_i(x_i) - beta_j * E_j(x_j)]
        for i in range(parity, n_t - 1, 2):
            j = i + 1
            pt_attempts += 1
            st_i = states[i]
            st_j = states[j]
            gam_i = float(np.sum(st_i != 0))
            gam_j = float(np.sum(st_j != 0))
            tau_i = st_i.astype(np.float64)
            tau_j = st_j.astype(np.float64)
            m_i = float(np.sum(tau_i))
            m_j = float(np.sum(tau_j))
            sig_i = 2.0 * (st_i != 0).astype(np.float64) - 1.0
            sig_j = 2.0 * (st_j != 0).astype(np.float64) - 1.0
            bond_i = 0.0
            bond_j = 0.0
            if bonds.shape[0] > 0:
                if j_el != 0.0:
                    bond_i -= j_el * float(np.sum(sig_i[u_idx] * sig_i[v_idx]))
                    bond_j -= j_el * float(np.sum(sig_j[u_idx] * sig_j[v_idx]))
                if j_mg != 0.0:
                    bond_i += j_mg * float(np.sum(tau_i[u_idx] * tau_i[v_idx]))
                    bond_j += j_mg * float(np.sum(tau_j[u_idx] * tau_j[v_idx]))
            e_ii = delta_effs[i] * gam_i - h_bs[i] * m_i + bond_i
            e_jj = delta_effs[j] * gam_j - h_bs[j] * m_j + bond_j
            e_ij = delta_effs[i] * gam_j - h_bs[i] * m_j + bond_j
            e_ji = delta_effs[j] * gam_i - h_bs[j] * m_i + bond_i
            d_act = betas[i] * (e_ij - e_ii) + betas[j] * (e_ji - e_jj)
            if d_act <= 0.0 or rng.random() < math.exp(-d_act):
                tmp = states[i].copy()
                states[i] = states[j]
                states[j] = tmp
                pt_accepts += 1

    for step in range(max(0, int(n_therm))):
        _heat_bath_sweep()
        if (step & 1) == 0:
            _pt_swap((step >> 1) & 1)

    gam_bins = np.zeros((n_b, n_t), dtype=np.float64)
    m2_bins = np.zeros((n_b, n_t), dtype=np.float64)
    ms2_bins = np.zeros((n_b, n_t), dtype=np.float64)
    e_bins = np.zeros((n_b, n_t), dtype=np.float64)
    inv_n = 1.0 / float(n)

    for ib in range(n_b):
        acc_g = np.zeros(n_t, dtype=np.float64)
        acc_m2 = np.zeros(n_t, dtype=np.float64)
        acc_ms2 = np.zeros(n_t, dtype=np.float64)
        acc_e = np.zeros(n_t, dtype=np.float64)
        for step in range(sweeps_per_bin):
            _heat_bath_sweep()
            if (step & 1) == 0:
                _pt_swap((step >> 1) & 1)
            gam_s = np.sum(states != 0, axis=1) * inv_n
            tau_f = states.astype(np.float64)
            m_u = np.sum(tau_f, axis=1) * inv_n
            m_s = (tau_f @ signs) * inv_n
            acc_g += gam_s
            acc_m2 += m_u * m_u
            acc_ms2 += m_s * m_s
            acc_e += _total_energies(states) * inv_n
        inv_sw = 1.0 / float(sweeps_per_bin)
        gam_bins[ib] = acc_g * inv_sw
        m2_bins[ib] = acc_m2 * inv_sw
        ms2_bins[ib] = acc_ms2 * inv_sw
        e_bins[ib] = acc_e * inv_sw

    def _mean_se(bins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return np.mean(bins, axis=0), np.std(bins, axis=0, ddof=1) / math.sqrt(float(n_b))

    g_m, g_se = _mean_se(gam_bins)
    m2_m, m2_se = _mean_se(m2_bins)
    ms2_m, ms2_se = _mean_se(ms2_bins)
    e_m, _ = _mean_se(e_bins)
    pt_acc = float(pt_accepts / pt_attempts) if pt_attempts > 0 else 0.0
    return LatticeSCOMCResult(
        temperatures_K=t_arr,
        pressure_GPa=float(pressure_GPa),
        field_T=float(field_T),
        gamma_hs=g_m,
        gamma_hs_se=g_se,
        gamma_hs_bins=gam_bins,
        m_uniform_sq=m2_m,
        m_uniform_sq_se=m2_se,
        m_uniform_sq_bins=m2_bins,
        m_staggered_sq=ms2_m,
        m_staggered_sq_se=ms2_se,
        m_staggered_sq_bins=ms2_bins,
        energy_per_site_meV=e_m,
        pt_swap_acceptance=pt_acc,
    )
