# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
General N-component thermodynamic convex-hull, decomposition reaction, and high-pressure
P*DeltaV / Birch-Murnaghan phase-stability engine in pure Python + NumPy (zero `scipy`,
`pymatgen`, or `ase` runtime dependencies).

Capabilities:
  1. `PhaseThermodynamicEntry`: stores composition, energy per formula unit, equilibrium or
     high-pressure volume, optional 3rd-order Birch-Murnaghan bulk modulus `(B0, B0')`, and
     evaluates linearized `H(P) = E + P*V` or exact compressible `H(P) = E(V(P)) + P*V(P)`
     enthalpies plus optional open-reservoir chemical-potential shifts `-sum_s dmu_s * nu_s`.
  2. SVD rank-reduced two-phase revised simplex LP (`_solve_nonnegative_lp_simplex`) with
     Bland's anti-cycling rule and explicit primal-dual optimality certificates, handling
     arbitrary affine composition subspaces (e.g. pseudo-binary homologous series embedded in
     ternary or quaternary chemical spaces) without singular-matrix failures.
  3. `compute_convex_hull_stability` and `scan_convex_hull_pressure`: computes energy above
     hull, signed inverse hull distance (disproportionation depth), exact stoichiometric
     decomposition coefficients, reaction volume change `Delta V_rxn`, `P*Delta V` enthalpy
     contribution, and pressure-induced stabilization/decomposition crossover pressures `P_c`.
  4. `phase_entry_from_qe_pw_output`: ingests converged Quantum ESPRESSO `pw.x` (`scf`,
     `relax`, or `vc-relax`) outputs directly into `PhaseThermodynamicEntry`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import pathlib
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .abinitio import CrystalSite, CrystalStructure
from .units import EV_TO_J, NA_PER_MOL, R_GAS_J_PER_MOL_K

# Exact SI definition: 1 GPa * 1 A^3 = 1e-21 J / (1.602176634e-19 J/eV)
EV_PER_GPA_ANGSTROM3: float = 1.0 / 160.2176634
RY_TO_EV: float = 13.605693122994
BOHR_TO_ANGSTROM: float = 0.529177210903
KB_EV_PER_K: float = 8.617333262145e-5

# Standard NIST-JANAF ideal diatomic gas reference data at T0 = 298.15 K, p0 = 1 bar:
#   species -> (S0 [J/(mol K)], Cp [J/(mol K)], H(298.15 K) - H(0 K) [J/mol])
_DIATOMIC_GAS_THERMO_REF: Dict[str, Tuple[float, float, float]] = {
    "O2": (205.152, 29.378, 8683.0),
    "F2": (202.791, 31.304, 8825.0),
    "N2": (191.609, 29.124, 8670.0),
    "Cl2": (223.081, 33.949, 9181.0),
    "H2": (130.680, 28.836, 8468.0),
}


def ideal_diatomic_gas_delta_mu_eV(
    temperature_K: float,
    pressure_bar: float = 1.0,
    *,
    species: str = "O2",
    reference_eV_per_atom: float = 0.0,
    s0_J_per_mol_K: Optional[float] = None,
    cp_J_per_mol_K: Optional[float] = None,
    h_ref_minus_h0_J_per_mol: Optional[float] = None,
    t_ref_K: float = 298.15,
    p_ref_bar: float = 1.0,
) -> float:
    """
    Compute the ideal-gas chemical potential shift `Delta mu_X(T, p)` [eV / atom]
    (or absolute `mu_X(T, p) = reference_eV_per_atom + Delta mu_X(T, p)`) for a
    homonuclear diatomic gas reservoir `X2` (default `"O2"`, also `"F2"`, `"N2"`,
    `"Cl2"`, `"H2"`, or custom thermodynamic parameters):

        Delta mu_X(T, p) = (1 / 2) * [H^0(T) - H^0(0) - T * S^0(T, p_ref) + R * T * ln(p / p_ref)]

    with constant-Cp integration from `t_ref_K = 298.15 K`:
        H^0(T) - H^0(0) = (H^0(T_ref) - H^0(0)) + Cp * (T - T_ref),
        S^0(T, p_ref)   = S^0(T_ref, p_ref) + Cp * ln(T / T_ref).
    """
    t_k = float(temperature_K)
    p_bar = float(pressure_bar)
    t0 = float(t_ref_K)
    p0 = float(p_ref_bar)
    if not math.isfinite(t_k) or t_k <= 0.0:
        raise ValueError(f"temperature_K must be positive finite, got {temperature_K!r}.")
    if not math.isfinite(p_bar) or p_bar <= 0.0:
        raise ValueError(f"pressure_bar must be positive finite, got {pressure_bar!r}.")
    if not math.isfinite(t0) or t0 <= 0.0:
        raise ValueError(f"t_ref_K must be positive finite, got {t_ref_K!r}.")
    if not math.isfinite(p0) or p0 <= 0.0:
        raise ValueError(f"p_ref_bar must be positive finite, got {p_ref_bar!r}.")

    sp_key = str(species).strip()
    if s0_J_per_mol_K is None or cp_J_per_mol_K is None or h_ref_minus_h0_J_per_mol is None:
        if sp_key not in _DIATOMIC_GAS_THERMO_REF:
            raise ValueError(
                f"Unknown diatomic gas species {species!r}; choose from "
                f"{sorted(_DIATOMIC_GAS_THERMO_REF)} or provide s0_J_per_mol_K, "
                "cp_J_per_mol_K, and h_ref_minus_h0_J_per_mol explicitly."
            )
        ref_s0, ref_cp, ref_dh0 = _DIATOMIC_GAS_THERMO_REF[sp_key]
    else:
        ref_s0, ref_cp, ref_dh0 = 0.0, 0.0, 0.0

    s0 = float(ref_s0 if s0_J_per_mol_K is None else s0_J_per_mol_K)
    cp = float(ref_cp if cp_J_per_mol_K is None else cp_J_per_mol_K)
    dh0 = float(ref_dh0 if h_ref_minus_h0_J_per_mol is None else h_ref_minus_h0_J_per_mol)

    dh_t = dh0 + cp * (t_k - t0)
    s_t = s0 + cp * math.log(t_k / t0)
    dg_mol_J = dh_t - t_k * s_t + R_GAS_J_PER_MOL_K * t_k * math.log(p_bar / p0)
    # 1 eV/molecule = NA_PER_MOL * EV_TO_J [J/mol]; divide by 2 for per-atom chemical potential
    dmu_atom_eV = 0.5 * dg_mol_J / (NA_PER_MOL * EV_TO_J)
    return float(float(reference_eV_per_atom) + dmu_atom_eV)


def birch_murnaghan_energy_and_pressure(
    volume_angstrom3: float,
    e0_eV: float,
    v0_angstrom3: float,
    b0_GPa: float,
    b0_prime: float = 4.0,
) -> Tuple[float, float]:
    """
    Evaluate 3rd-order Birch-Murnaghan energy `E(V)` [eV] and pressure `P(V) = -dE/dV` [GPa].
    """
    v = float(volume_angstrom3)
    v0 = float(v0_angstrom3)
    b0 = float(b0_GPa)
    bp = float(b0_prime)
    if v <= 0.0 or v0 <= 0.0 or b0 <= 0.0:
        raise ValueError(f"Expected positive V, V0, B0; got V={v}, V0={v0}, B0={b0}.")
    eta = (v0 / v) ** (2.0 / 3.0)
    f = eta - 1.0  # = 2 * Eulerian strain
    b0_eV_A3 = b0 * EV_PER_GPA_ANGSTROM3
    energy_eV = float(e0_eV) + (9.0 * v0 * b0_eV_A3 / 16.0) * (
        (f ** 3) * bp + (f ** 2) * (6.0 - 4.0 * eta)
    )
    pressure_GPa = 1.5 * b0 * ((v0 / v) ** (7.0 / 3.0) - (v0 / v) ** (5.0 / 3.0)) * (
        1.0 + 0.75 * (bp - 4.0) * f
    )
    return float(energy_eV), float(pressure_GPa)


def solve_birch_murnaghan_volume(
    pressure_GPa: float,
    v0_angstrom3: float,
    b0_GPa: float,
    b0_prime: float = 4.0,
    *,
    tol_GPa: float = 1.0e-12,
    max_iter: int = 80,
) -> float:
    """
    Invert 3rd-order Birch-Murnaghan `P_BM(V) = pressure_GPa` for `V(P)` [A^3] using
    bracketed Newton-bisection in pure Python.
    """
    p_target = float(pressure_GPa)
    v0 = float(v0_angstrom3)
    b0 = float(b0_GPa)
    bp = float(b0_prime)
    if v0 <= 0.0 or b0 <= 0.0:
        raise ValueError(f"Expected positive V0, B0; got V0={v0}, B0={b0}.")
    if abs(p_target) <= 1.0e-15:
        return v0

    def p_and_dpdv(v: float) -> Tuple[float, float]:
        r = v0 / v
        r13 = r ** (1.0 / 3.0)
        r23 = r13 * r13
        r53 = r * r23
        r73 = r53 * r23
        f = r23 - 1.0
        g = 1.0 + 0.75 * (bp - 4.0) * f
        p_val = 1.5 * b0 * (r73 - r53) * g
        # d/dV (v0/v)^alpha = -alpha * (v0/v)^alpha / v
        dp = (1.5 * b0 / v) * (
            -(7.0 / 3.0 * r73 - 5.0 / 3.0 * r53) * g
            + (r73 - r53) * (-0.5 * (bp - 4.0) * r23)
        )
        return p_val, dp

    # Bracket V so P(v_lo) >= p_target >= P(v_hi) (since dP/dV < 0)
    if p_target > 0.0:
        v_hi = v0
        v_lo = v0 * 0.95
        for _ in range(80):
            p_lo, _ = p_and_dpdv(v_lo)
            if p_lo >= p_target:
                break
            v_lo *= 0.85
        else:
            raise ValueError(f"Could not bracket Birch-Murnaghan volume for P={p_target} GPa.")
    else:
        v_lo = v0
        v_hi = v0 * 1.05
        for _ in range(60):
            p_hi, dp_hi = p_and_dpdv(v_hi)
            if p_hi <= p_target:
                break
            if dp_hi >= 0.0:
                raise ValueError(f"Pressure P={p_target} GPa lies past Birch-Murnaghan spinodal.")
            v_hi *= 1.05
        else:
            raise ValueError(f"Could not bracket Birch-Murnaghan volume for P={p_target} GPa.")

    v = 0.5 * (v_lo + v_hi)
    for _ in range(max_iter):
        pv, dpv = p_and_dpdv(v)
        err = pv - p_target
        if abs(err) <= tol_GPa * max(1.0, abs(p_target)):
            return float(v)
        if err > 0.0:
            v_lo = v
        else:
            v_hi = v
        if dpv < -1.0e-18:
            v_new = v - err / dpv
            if v_lo < v_new < v_hi:
                v = v_new
                continue
        v = 0.5 * (v_lo + v_hi)
    return float(v)


def fit_birch_murnaghan_from_pressure_points(
    e0_eV_per_fu: float,
    v0_angstrom3_per_fu: float,
    high_p_GPa: float,
    v_p_angstrom3_per_fu: float,
    *,
    b0_prime: float = 4.0,
) -> float:
    """
    Closed-form exact 3rd-order Birch-Murnaghan bulk modulus `B0` [GPa] from an equilibrium
    `(P=0, V0)` point and a finite-pressure `(P > 0, V(P))` point.
    Since `P_BM(V; V0, B0, B0')` is strictly linear in `B0`, no iterative search is required.
    """
    _ = float(e0_eV_per_fu)
    p = float(high_p_GPa)
    v0 = float(v0_angstrom3_per_fu)
    vp = float(v_p_angstrom3_per_fu)
    bp = float(b0_prime)
    if p <= 0.0 or v0 <= 0.0 or vp <= 0.0 or vp >= v0:
        raise ValueError(
            f"Expected P > 0 and 0 < V(P) < V0; got P={p}, V0={v0}, V(P)={vp}."
        )
    r = v0 / vp
    f = (r ** (2.0 / 3.0)) - 1.0
    dimless = 1.5 * ((r ** (7.0 / 3.0)) - (r ** (5.0 / 3.0))) * (1.0 + 0.75 * (bp - 4.0) * f)
    if dimless <= 0.0:
        raise ValueError("Non-positive dimensionless Birch-Murnaghan pressure factor.")
    return float(p / dimless)


def fit_birch_murnaghan_eos(
    volumes_angstrom3: Sequence[float],
    energies_eV: Sequence[float],
    *,
    b0_prime_fixed: Optional[float] = None,
) -> Dict[str, float]:
    """
    Fit 3rd-order Birch-Murnaghan EOS `(E0, V0, B0, B0')` to `(V, E)` data in pure NumPy
    via cubic polynomial regression in `u = V^(-2/3)` followed by damped Gauss-Newton refinement.
    """
    vs = np.asarray(volumes_angstrom3, dtype=np.float64).reshape(-1)
    es = np.asarray(energies_eV, dtype=np.float64).reshape(-1)
    if vs.size != es.size or vs.size < 4:
        raise ValueError("Need at least 4 (volume, energy) points to fit Birch-Murnaghan EOS.")
    if np.any(vs <= 0.0):
        raise ValueError("Volumes must be strictly positive.")

    # Initial guess from polynomial in u = V^(-2/3): E(u) = c0 + c1*u + c2*u^2 + c3*u^3
    u = vs ** (-2.0 / 3.0)
    deg = 2 if b0_prime_fixed is not None else 3
    coeffs = np.polyfit(u, es, deg)
    # Derivative dE/du = 0 gives u0
    dcoeffs = np.polyder(coeffs)
    roots = np.roots(dcoeffs)
    real_roots = [float(r.real) for r in roots if abs(r.imag) < 1.0e-8 and r.real > 0.0]
    u_min, u_max = float(np.min(u)), float(np.max(u))
    in_range = [r for r in real_roots if 0.5 * u_min <= r <= 1.5 * u_max]
    if in_range:
        # Pick root with positive second derivative
        ddcoeffs = np.polyder(dcoeffs)
        u0 = min(in_range, key=lambda r: abs(np.polyval(coeffs, r)) if np.polyval(ddcoeffs, r) > 0 else 1e30)
    else:
        u0 = float(u[int(np.argmin(es))])
    v0 = float(u0 ** (-1.5))
    e0 = float(np.polyval(coeffs, u0))
    d2e_du2 = float(np.polyval(np.polyder(dcoeffs), u0))
    # d2E/dV2 at V0 = (4/9) * u0^5 * d2E/du2  -> B0 = V0 * d2E/dV2
    b0_eV_A3 = max(0.05, (4.0 / 9.0) * (u0 ** 3.5) * d2e_du2)
    b0 = float(b0_eV_A3 / EV_PER_GPA_ANGSTROM3)
    bp = float(b0_prime_fixed) if b0_prime_fixed is not None else 4.0

    # Damped Gauss-Newton refinement
    def residual(params: np.ndarray) -> np.ndarray:
        pe0, pv0, pb0 = float(params[0]), float(params[1]), float(params[2])
        pbp = float(b0_prime_fixed) if b0_prime_fixed is not None else float(params[3])
        pred = np.array(
            [birch_murnaghan_energy_and_pressure(v, pe0, pv0, pb0, pbp)[0] for v in vs],
            dtype=np.float64,
        )
        return pred - es

    params = np.array([e0, v0, b0] if b0_prime_fixed is not None else [e0, v0, b0, bp], dtype=np.float64)
    lam = 1.0e-6
    for _ in range(60):
        r0 = residual(params)
        cost0 = float(np.dot(r0, r0))
        jac = np.zeros((vs.size, params.size), dtype=np.float64)
        for j in range(params.size):
            h = max(1.0e-6, 1.0e-6 * abs(float(params[j])))
            dp = np.zeros_like(params)
            dp[j] = h
            jac[:, j] = (residual(params + dp) - r0) / h
        jtj = jac.T @ jac
        g = jac.T @ r0
        try:
            step = -np.linalg.solve(jtj + lam * (np.diag(np.diag(jtj)) + 1.0e-12 * np.eye(params.size)), g)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue
        cand = params + step
        if cand[1] <= 0.0 or cand[2] <= 0.0:
            lam *= 10.0
            continue
        r1 = residual(cand)
        cost1 = float(np.dot(r1, r1))
        if cost1 < cost0:
            params = cand
            lam = max(1.0e-12, lam * 0.3)
            if abs(cost0 - cost1) <= 1.0e-22 * max(1.0, cost0) and float(np.linalg.norm(step)) < 1.0e-11:
                break
        else:
            lam *= 5.0

    r_fin = residual(params)
    return {
        "e0_eV": float(params[0]),
        "v0_angstrom3": float(params[1]),
        "b0_GPa": float(params[2]),
        "b0_prime": float(b0_prime_fixed) if b0_prime_fixed is not None else float(params[3]),
        "rms_residual_eV": float(np.sqrt(np.mean(r_fin * r_fin))),
    }


@dataclass(frozen=True)
class PhaseThermodynamicEntry:
    """Single crystalline or reference phase for N-component convex-hull & P*DeltaV analysis."""

    name: str
    composition: Dict[str, float]
    energy_eV_per_fu: float
    volume_angstrom3_per_fu: Optional[float] = None
    reference_pressure_GPa: float = 0.0
    bulk_modulus_GPa: Optional[float] = None
    bulk_modulus_prime: float = 4.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("PhaseThermodynamicEntry.name must be non-empty.")
        if not self.composition:
            raise ValueError(f"Phase {self.name!r} has empty composition.")
        clean_comp: Dict[str, float] = {}
        for el, cnt in self.composition.items():
            val = float(cnt)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Invalid stoichiometric count {cnt!r} for {el!r} in {self.name!r}.")
            if val > 0.0:
                clean_comp[str(el).strip()] = val
        if not clean_comp:
            raise ValueError(f"Phase {self.name!r} must have at least one positive element count.")
        object.__setattr__(self, "composition", clean_comp)
        if not math.isfinite(float(self.energy_eV_per_fu)):
            raise ValueError(f"Non-finite energy for {self.name!r}.")
        if not math.isfinite(float(self.reference_pressure_GPa)):
            raise ValueError(f"Non-finite reference_pressure_GPa for {self.name!r}.")
        if not math.isfinite(float(self.bulk_modulus_prime)):
            raise ValueError(f"Non-finite bulk_modulus_prime for {self.name!r}.")
        if self.volume_angstrom3_per_fu is not None and (
            not math.isfinite(float(self.volume_angstrom3_per_fu)) or float(self.volume_angstrom3_per_fu) <= 0.0
        ):
            raise ValueError(f"Volume must be positive finite for {self.name!r}.")
        if self.bulk_modulus_GPa is not None and (
            not math.isfinite(float(self.bulk_modulus_GPa)) or float(self.bulk_modulus_GPa) <= 0.0
        ):
            raise ValueError(f"Bulk modulus must be positive finite for {self.name!r}.")

    @property
    def atoms_per_fu(self) -> float:
        return float(sum(self.composition.values()))

    def atomic_fractions(self, elements: Sequence[str]) -> np.ndarray:
        n_at = self.atoms_per_fu
        return np.array([self.composition.get(el, 0.0) / n_at for el in elements], dtype=np.float64)

    def _resolve_bm_zero_pressure_ref(self) -> Tuple[float, float, float, float]:
        """Return `(v0, e0, b0, bp)` at P=0 consistent with `(energy, volume)` at `reference_pressure_GPa`."""
        assert self.bulk_modulus_GPa is not None
        if self.volume_angstrom3_per_fu is None:
            raise ValueError(f"Phase {self.name!r} requires volume_angstrom3_per_fu for Birch-Murnaghan EOS.")
        v_ref = float(self.volume_angstrom3_per_fu)
        e_ref = float(self.energy_eV_per_fu)
        b0 = float(self.bulk_modulus_GPa)
        bp = float(self.bulk_modulus_prime)
        p_ref = float(self.reference_pressure_GPa)
        if abs(p_ref) <= 1.0e-12:
            return v_ref, e_ref, b0, bp
        u_ref = solve_birch_murnaghan_volume(p_ref, 1.0, b0, bp)
        v0 = v_ref / u_ref
        de_ref, _ = birch_murnaghan_energy_and_pressure(v_ref, 0.0, v0, b0, bp)
        e0 = e_ref - de_ref
        return float(v0), float(e0), b0, bp

    def volume_at_pressure_angstrom3_per_fu(self, pressure_GPa: float = 0.0) -> Optional[float]:
        p = float(pressure_GPa)
        if not math.isfinite(p):
            raise ValueError(f"pressure_GPa must be finite, got {pressure_GPa!r}.")
        if self.volume_angstrom3_per_fu is None:
            if abs(p) > 1.0e-12:
                raise ValueError(
                    f"Phase {self.name!r} lacks volume_angstrom3_per_fu required at P={p} GPa."
                )
            return None
        if self.bulk_modulus_GPa is not None:
            v0, _e0, b0, bp = self._resolve_bm_zero_pressure_ref()
            return solve_birch_murnaghan_volume(p, v0, b0, bp)
        return float(self.volume_angstrom3_per_fu)

    def enthalpy_eV_per_fu(
        self,
        pressure_GPa: float = 0.0,
        chemical_potential_shifts_eV: Optional[Mapping[str, float]] = None,
    ) -> float:
        p = float(pressure_GPa)
        if not math.isfinite(p):
            raise ValueError(f"pressure_GPa must be finite, got {pressure_GPa!r}.")
        if self.bulk_modulus_GPa is not None:
            v0, e0, b0, bp = self._resolve_bm_zero_pressure_ref()
            v_p = solve_birch_murnaghan_volume(p, v0, b0, bp)
            e_p, _ = birch_murnaghan_energy_and_pressure(v_p, e0, v0, b0, bp)
            h_eV = e_p + p * v_p * EV_PER_GPA_ANGSTROM3
        elif abs(p) <= 1.0e-15 and abs(float(self.reference_pressure_GPa)) <= 1.0e-15:
            h_eV = float(self.energy_eV_per_fu)
        else:
            if self.volume_angstrom3_per_fu is None:
                raise ValueError(
                    f"Phase {self.name!r} lacks volume_angstrom3_per_fu required for H(P) at P={p} GPa."
                )
            # Linearized tangent / exact enthalpy at reference_pressure_GPa: H(P) = E(V_ref) + P * V_ref
            h_eV = float(self.energy_eV_per_fu) + p * float(self.volume_angstrom3_per_fu) * EV_PER_GPA_ANGSTROM3

        if chemical_potential_shifts_eV:
            for el, dmu in chemical_potential_shifts_eV.items():
                if el in self.composition:
                    h_eV -= float(dmu) * self.composition[el]
        return float(h_eV)

    def enthalpy_eV_per_atom(
        self,
        pressure_GPa: float = 0.0,
        chemical_potential_shifts_eV: Optional[Mapping[str, float]] = None,
    ) -> float:
        return self.enthalpy_eV_per_fu(pressure_GPa, chemical_potential_shifts_eV) / self.atoms_per_fu


def _simplex_phase(
    A: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    basis: List[int],
    *,
    tol: float = 1.0e-11,
    max_iter: int = 500,
) -> Tuple[str, np.ndarray, List[int], np.ndarray]:
    """
    Revised simplex minimizing `c^T x` s.t. `A x = b, x >= 0` from a feasible `basis`
    using Dantzig pricing with Bland's anti-cycling fallback in pure NumPy.
    Returns `(status, x, basis, y)` where `status` is `'optimal'`, `'unbounded'`, or `'singular'`.
    """
    m, n = A.shape
    B = list(basis)
    iter_limit = max(int(max_iter), 50 * n, 20 * m)
    c_scale = max(1.0, float(np.max(np.abs(c)))) if c.size else 1.0
    rc_tol = max(float(tol), 1.0e-13 * c_scale)
    bland_switch = 200 + 5 * m

    for _it in range(iter_limit):
        Ab = A[:, B]
        try:
            xb = np.linalg.solve(Ab, b)
            y = np.linalg.solve(Ab.T, c[B])
        except np.linalg.LinAlgError:
            return "singular", np.zeros(n, dtype=np.float64), B, np.zeros(m, dtype=np.float64)

        rc = c - A.T @ y
        rc[B] = 0.0
        entering = -1
        if _it < bland_switch:
            j = int(np.argmin(rc))
            if rc[j] < -rc_tol:
                entering = j
        else:
            for j in range(n):
                if rc[j] < -rc_tol:
                    entering = j
                    break
        if entering < 0:
            x = np.zeros(n, dtype=np.float64)
            x[B] = np.maximum(0.0, xb)
            return "optimal", x, B, y

        try:
            d = np.linalg.solve(Ab, A[:, entering])
        except np.linalg.LinAlgError:
            return "singular", np.zeros(n, dtype=np.float64), B, y

        d_max = float(np.max(np.abs(d))) if d.size else 0.0
        piv_tol = max(float(tol), 1.0e-9 * d_max)
        # Ratio test with Bland's tie-breaking on basic variable index
        leave_pos = -1
        min_ratio = math.inf
        for i in range(m):
            if d[i] > piv_tol:
                ratio = max(0.0, float(xb[i])) / float(d[i])
                if ratio < min_ratio - tol or (
                    abs(ratio - min_ratio) <= tol and (leave_pos < 0 or B[i] < B[leave_pos])
                ):
                    min_ratio = ratio
                    leave_pos = i
        if leave_pos < 0:
            return "unbounded", np.zeros(n, dtype=np.float64), B, y
        B[leave_pos] = entering

    raise RuntimeError(f"simplex iteration limit ({iter_limit}) reached before optimality")


def _solve_nonnegative_lp_simplex(
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    c: np.ndarray,
    *,
    tol: float = 1.0e-11,
) -> Dict[str, Any]:
    """
    Solve `min c^T w` s.t. `A_eq w = b_eq, w >= 0` in pure NumPy using rank reduction
    (skipping SVD rotation when full row rank) followed by Phase I + Phase II revised simplex.
    Distinguishes `'infeasible'` from `'numerical_failure'` and reports `min_reduced_cost`.
    """
    A_in = np.asarray(A_eq, dtype=np.float64)
    b_in = np.asarray(b_eq, dtype=np.float64).reshape(-1)
    c_in = np.asarray(c, dtype=np.float64).reshape(-1)
    if A_in.ndim != 2 or A_in.shape[0] != b_in.size or A_in.shape[1] != c_in.size:
        raise ValueError("Incompatible LP shapes.")
    n_vars = A_in.shape[1]
    if n_vars == 0:
        return {"feasible": False, "status": "infeasible"}

    b_scale = max(1.0, float(np.max(np.abs(b_in)))) if b_in.size else 1.0
    c_scale = max(1.0, float(np.max(np.abs(c_in)))) if c_in.size else 1.0

    # SVD row-space rank check; skip rotation when rows are linearly independent
    U, s, _ = np.linalg.svd(A_in, full_matrices=False)
    s_max = float(s[0]) if s.size else 0.0
    if s_max <= 1.0e-14:
        return {"feasible": False, "status": "infeasible"}
    rank = int(np.sum(s > 1.0e-12 * s_max))
    Ur = np.eye(rank, dtype=np.float64) if rank == A_in.shape[0] else U[:, :rank]
    if rank < A_in.shape[0]:
        b_proj = Ur @ (Ur.T @ b_in)
        if float(np.max(np.abs(b_in - b_proj))) > 1.0e-9 * b_scale:
            return {"feasible": False, "status": "infeasible"}

    Ar = Ur.T @ A_in
    br = Ur.T @ b_in
    # Ensure br >= 0 for Phase I identity basis
    flip = np.where(br < 0.0, -1.0, 1.0)
    Ar = Ar * flip[:, None]
    br = br * flip

    # Phase I: min sum(a_i) s.t. Ar w + I a = br, w, a >= 0
    A1 = np.hstack([Ar, np.eye(rank, dtype=np.float64)])
    c1 = np.concatenate([np.zeros(n_vars, dtype=np.float64), np.ones(rank, dtype=np.float64)])
    basis1 = list(range(n_vars, n_vars + rank))
    st1, x1, B1, _ = _simplex_phase(A1, br, c1, basis1, tol=tol)
    if st1 != "optimal":
        return {"feasible": False, "status": "numerical_failure"}
    br_scale = max(1.0, float(np.max(np.abs(br)))) if br.size else 1.0
    if float(np.sum(x1[n_vars:])) > 1.0e-8 * br_scale:
        return {"feasible": False, "status": "infeasible"}

    # Drive any zero-valued artificial variables out of the basis using scale-free pivot check
    B_clean = list(B1)
    active_rows = list(range(rank))
    for pos in range(rank):
        if B_clean[pos] >= n_vars:
            replaced = False
            try:
                v_inv = np.linalg.solve(A1[:, B_clean], A1[:, :n_vars])
                best_j = -1
                best_piv = 1.0e-9
                for j in range(n_vars):
                    if j in B_clean:
                        continue
                    piv = abs(float(v_inv[pos, j]))
                    if piv > best_piv:
                        best_piv = piv
                        best_j = j
                if best_j >= 0:
                    B_clean[pos] = best_j
                    replaced = True
            except np.linalg.LinAlgError:
                replaced = False
            if not replaced:
                active_rows[pos] = -1

    keep_pos = [p for p in range(rank) if active_rows[p] >= 0]
    if not keep_pos:
        return {"feasible": False, "status": "numerical_failure"}
    Ar2 = Ar[keep_pos, :]
    br2 = br[keep_pos]
    B2 = [B_clean[p] for p in keep_pos]
    Ur2 = Ur[:, keep_pos] * flip[keep_pos][None, :]

    # Phase II: min c^T w s.t. Ar2 w = br2, w >= 0
    st2, w, B_opt, y_opt = _simplex_phase(Ar2, br2, c_in, B2, tol=tol)
    if st2 != "optimal":
        return {"feasible": False, "status": "numerical_failure"}

    obj_primal = float(np.dot(c_in, w))
    obj_dual = float(np.dot(br2, y_opt))
    duality_gap = abs(obj_primal - obj_dual)
    eq_res = float(np.max(np.abs(A_in @ w - b_in)))
    if eq_res > 1.0e-7 * b_scale:
        return {"feasible": False, "status": "numerical_failure"}

    rc_opt = c_in - Ar2.T @ y_opt
    rc_opt[B_opt] = 0.0
    min_rc = float(np.min(rc_opt)) if rc_opt.size else 0.0
    if min_rc < -1.0e-6 * c_scale:
        return {"feasible": False, "status": "numerical_failure"}

    mu_elem = Ur2 @ y_opt
    return {
        "feasible": True,
        "status": "optimal",
        "weights": w,
        "basis": B_opt,
        "objective": obj_primal,
        "dual_multipliers": mu_elem,
        "duality_gap": duality_gap,
        "min_reduced_cost": min_rc,
        "equality_residual": eq_res,
    }


@dataclass(frozen=True)
class PhaseHullPoint:
    """Convex-hull stability and decomposition result for one phase at pressure P."""

    name: str
    composition: Dict[str, float]
    atoms_per_fu: float
    pressure_GPa: float
    enthalpy_eV_per_fu: float
    enthalpy_eV_per_atom: float
    volume_angstrom3_per_fu: Optional[float]
    energy_above_hull_eV_per_atom: float
    energy_above_hull_meV_per_atom: float
    inverse_hull_distance_meV_per_atom: Optional[float]
    is_stable: bool
    is_terminal_vertex: bool
    decomposition_weights_atom_frac: Dict[str, float]
    decomposition_formula_coefficients: Dict[str, float]
    reaction_delta_volume_angstrom3_per_fu: Optional[float]
    pv_contribution_meV_per_atom: Optional[float]
    duality_gap_eV_per_atom: float
    open_elements: Tuple[str, ...] = ()
    open_reservoir_delta_atoms_per_fu: Dict[str, float] = field(default_factory=dict)
    min_reduced_cost_eV_per_atom: float = 0.0


@dataclass(frozen=True)
class ConvexHullStabilityReport:
    """Complete N-component convex-hull stability report at a fixed pressure P."""

    pressure_GPa: float
    elements: Tuple[str, ...]
    points: Tuple[PhaseHullPoint, ...]
    stable_phases: Tuple[str, ...]
    max_duality_gap_eV_per_atom: float
    open_chemical_potentials_eV: Dict[str, float] = field(default_factory=dict)
    closed_elements: Tuple[str, ...] = ()
    min_reduced_cost_eV_per_atom: float = 0.0

    def point_by_name(self, name: str) -> PhaseHullPoint:
        for pt in self.points:
            if pt.name == name:
                return pt
        raise KeyError(f"Phase {name!r} not found in ConvexHullStabilityReport.")


def _merge_chemical_potentials(
    chemical_potential_shifts_eV: Optional[Mapping[str, float]],
    open_chemical_potentials_eV: Optional[Mapping[str, float]],
    *,
    project_shifted_elements_as_open: bool,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Validate and merge `chemical_potential_shifts_eV` and `open_chemical_potentials_eV`.
    Returns `(all_mu_eV, open_mu_eV)` where `all_mu_eV` is applied to the Legendre transform
    `Phi = H - sum_s mu_s N_s` and `open_mu_eV` lists the elements projected out as open reservoirs.
    """
    shifts = {str(k).strip(): float(v) for k, v in (chemical_potential_shifts_eV or {}).items()}
    opens = {str(k).strip(): float(v) for k, v in (open_chemical_potentials_eV or {}).items()}
    for el, val in shifts.items():
        if not math.isfinite(val):
            raise ValueError(f"chemical_potential_shifts_eV[{el!r}] must be finite, got {val!r}.")
    for el, val in opens.items():
        if not math.isfinite(val):
            raise ValueError(f"open_chemical_potentials_eV[{el!r}] must be finite, got {val!r}.")
    for el in set(shifts) & set(opens):
        if abs(shifts[el] - opens[el]) > 1.0e-12:
            raise ValueError(
                f"Conflicting chemical potentials for open element {el!r}: "
                f"chemical_potential_shifts_eV={shifts[el]} vs open_chemical_potentials_eV={opens[el]}."
            )
    all_mu = dict(shifts)
    all_mu.update(opens)
    if project_shifted_elements_as_open:
        open_mu = dict(all_mu)
    else:
        open_mu = dict(opens)
    return all_mu, open_mu


def compute_convex_hull_stability(
    entries: Sequence[PhaseThermodynamicEntry],
    *,
    pressure_GPa: float = 0.0,
    chemical_potential_shifts_eV: Optional[Mapping[str, float]] = None,
    open_chemical_potentials_eV: Optional[Mapping[str, float]] = None,
    project_shifted_elements_as_open: bool = True,
    stability_tol_meV_per_atom: float = 1.0e-4,
) -> ConvexHullStabilityReport:
    """
    Compute the exact N-component lower convex hull, energy above hull, signed inverse hull
    distance (disproportionation depth), stoichiometric decomposition reactions, and P*DeltaV
    contributions for `entries` at `pressure_GPa` using pure-NumPy two-phase simplex.

    When `open_chemical_potentials_eV` is supplied (or `chemical_potential_shifts_eV` with
    `project_shifted_elements_as_open=True`), computes the Ong-Wang-Kang-Ceder Legendre-
    transformed grand-potential convex hull `Phi = H(P) - sum_{e in O} mu_e N_e` projected
    onto the closed-element subspace `C = E \\ O`, and reports the open-reservoir exchange
    `open_reservoir_delta_atoms_per_fu` (> 0: absorption from reservoir; < 0: release).
    """
    if not entries:
        raise ValueError("entries must be non-empty.")
    names = [e.name for e in entries]
    if len(set(names)) != len(names):
        raise ValueError("PhaseThermodynamicEntry names must be unique.")

    elements = tuple(sorted({el for e in entries for el in e.composition}))
    all_mu, open_mu = _merge_chemical_potentials(
        chemical_potential_shifts_eV,
        open_chemical_potentials_eV,
        project_shifted_elements_as_open=bool(project_shifted_elements_as_open),
    )
    if open_chemical_potentials_eV is not None:
        unknown_open = sorted(el for el in open_chemical_potentials_eV if str(el).strip() not in elements)
        if unknown_open:
            raise ValueError(
                f"open_chemical_potentials_eV specifies element(s) {unknown_open} absent from entries ({elements})."
            )
    open_els = tuple(sorted(el for el in open_mu if el in elements))
    open_el_set = set(open_els)
    closed_els = tuple(el for el in elements if el not in open_el_set)

    n_el = len(elements)
    n_ph = len(entries)
    p = float(pressure_GPa)
    if not math.isfinite(p):
        raise ValueError(f"pressure_GPa must be finite, got {pressure_GPa!r}.")

    X_full = np.zeros((n_el, n_ph), dtype=np.float64)
    h_atom = np.zeros(n_ph, dtype=np.float64)
    h_fu = np.zeros(n_ph, dtype=np.float64)
    v_fu: List[Optional[float]] = []
    n_atoms = np.zeros(n_ph, dtype=np.float64)
    n_closed = np.zeros(n_ph, dtype=np.float64)

    for j, ent in enumerate(entries):
        X_full[:, j] = ent.atomic_fractions(elements)
        h_fu[j] = ent.enthalpy_eV_per_fu(p, all_mu if all_mu else None)
        if not math.isfinite(h_fu[j]):
            raise ValueError(f"Non-finite enthalpy for phase {ent.name!r} at P={p} GPa.")
        n_atoms[j] = ent.atoms_per_fu
        h_atom[j] = h_fu[j] / n_atoms[j]
        v_fu.append(ent.volume_at_pressure_angstrom3_per_fu(p))
        n_closed[j] = float(sum(ent.composition.get(el, 0.0) for el in closed_els))

    is_open_hull = len(open_els) > 0
    if is_open_hull:
        closed_pool_idx = [j for j in range(n_ph) if n_closed[j] > 1.0e-14]
        n_c_el = len(closed_els)
        X_c = np.zeros((n_c_el, n_ph), dtype=np.float64)
        phi_c = np.zeros(n_ph, dtype=np.float64)
        for j in closed_pool_idx:
            ent = entries[j]
            for row, el in enumerate(closed_els):
                X_c[row, j] = float(ent.composition.get(el, 0.0)) / float(n_closed[j])
            phi_c[j] = float(h_fu[j] / n_closed[j])
    else:
        closed_pool_idx = list(range(n_ph))
        X_c = X_full
        phi_c = h_atom

    points: List[PhaseHullPoint] = []
    max_gap = 0.0
    min_rc_all = 0.0

    for i, ent in enumerate(entries):
        # Pure open-element phase (contains no closed elements, e.g. O2 reservoir phase)
        if is_open_hull and n_closed[i] <= 1.0e-14:
            e_above_eV = max(0.0, float(h_atom[i]))
            e_above_meV = 1000.0 * e_above_eV
            is_stable = e_above_meV <= float(stability_tol_meV_per_atom)
            points.append(
                PhaseHullPoint(
                    name=ent.name,
                    composition=dict(ent.composition),
                    atoms_per_fu=float(n_atoms[i]),
                    pressure_GPa=p,
                    enthalpy_eV_per_fu=float(h_fu[i]),
                    enthalpy_eV_per_atom=float(h_atom[i]),
                    volume_angstrom3_per_fu=v_fu[i],
                    energy_above_hull_eV_per_atom=e_above_eV,
                    energy_above_hull_meV_per_atom=e_above_meV,
                    inverse_hull_distance_meV_per_atom=None,
                    is_stable=is_stable,
                    is_terminal_vertex=True,
                    decomposition_weights_atom_frac={},
                    decomposition_formula_coefficients={},
                    reaction_delta_volume_angstrom3_per_fu=None,
                    pv_contribution_meV_per_atom=None,
                    duality_gap_eV_per_atom=0.0,
                    open_elements=open_els,
                    open_reservoir_delta_atoms_per_fu={
                        el: float(-ent.composition.get(el, 0.0)) for el in open_els
                    },
                )
            )
            continue

        xi_c = X_c[:, i]
        norm_to_atom = float(n_closed[i] / n_atoms[i]) if is_open_hull else 1.0

        # 1. Full-pool LP: exact lower convex hull at closed composition xi_c
        X_pool = X_c[:, closed_pool_idx]
        c_pool = phi_c[closed_pool_idx]
        res_full = _solve_nonnegative_lp_simplex(X_pool, xi_c, c_pool)
        if not res_full["feasible"]:
            raise RuntimeError(f"Full-pool LP unexpectedly infeasible for phase {ent.name!r}.")
        phi_hull = float(res_full["objective"])
        gap_i = float(res_full["duality_gap"]) * norm_to_atom
        min_rc_i = float(res_full.get("min_reduced_cost", 0.0)) * norm_to_atom
        e_above_eV = max(0.0, float(phi_c[i] - phi_hull) * norm_to_atom)
        e_above_meV = 1000.0 * e_above_eV
        is_stable = e_above_meV <= float(stability_tol_meV_per_atom)

        # 2. Reduced-pool LP: exclude phase i (and any identical-full-composition polymorph with phi >= phi_i)
        other_idx: List[int] = []
        for j in closed_pool_idx:
            if j == i:
                continue
            same_full_comp = float(np.max(np.abs(X_full[:, j] - X_full[:, i]))) <= 1.0e-10
            if same_full_comp and phi_c[j] >= phi_c[i] - 1.0e-12:
                continue
            other_idx.append(j)

        inv_dist_meV: Optional[float] = None
        is_terminal = False
        decomp_atom: Dict[str, float] = {}
        decomp_fu: Dict[str, float] = {}
        delta_v_fu: Optional[float] = None
        pv_meV_atom: Optional[float] = None
        open_delta_fu: Dict[str, float] = {}

        if other_idx:
            res_other = _solve_nonnegative_lp_simplex(X_c[:, other_idx], xi_c, phi_c[other_idx])
            if res_other["feasible"]:
                gap_i = max(gap_i, float(res_other["duality_gap"]) * norm_to_atom)
                min_rc_i = min(min_rc_i, float(res_other.get("min_reduced_cost", 0.0)) * norm_to_atom)
                phi_other = float(res_other["objective"])
                inv_dist_meV = 1000.0 * float(phi_c[i] - phi_other) * norm_to_atom
                w_other = res_other["weights"]
                denom_i = float(n_closed[i]) if is_open_hull else float(n_atoms[i])
                for loc_k, w_val in enumerate(w_other):
                    if float(w_val) > 1.0e-9:
                        orig_j = other_idx[loc_k]
                        p_name = entries[orig_j].name
                        decomp_atom[p_name] = float(w_val)
                        denom_j = float(n_closed[orig_j]) if is_open_hull else float(n_atoms[orig_j])
                        decomp_fu[p_name] = float(w_val) * float(denom_i / denom_j)
            elif not is_stable:
                # Strictly above full-pool hull: optimal full-pool decomposition excludes i and higher polymorphs
                is_terminal = False
                inv_dist_meV = e_above_meV
            elif res_other.get("status") == "infeasible":
                is_terminal = True
            else:
                raise RuntimeError(
                    f"Reduced-pool LP numerical failure for stable phase {ent.name!r} "
                    f"(status={res_other.get('status')!r})."
                )
        else:
            is_terminal = True

        # If unstable, use the full-pool decomposition when it differs from self
        if not is_stable:
            w_full = res_full["weights"]
            decomp_atom = {}
            decomp_fu = {}
            denom_i = float(n_closed[i]) if is_open_hull else float(n_atoms[i])
            for loc_k, w_val in enumerate(w_full):
                if float(w_val) > 1.0e-9:
                    orig_j = closed_pool_idx[loc_k]
                    p_name = entries[orig_j].name
                    decomp_atom[p_name] = float(w_val)
                    denom_j = float(n_closed[orig_j]) if is_open_hull else float(n_atoms[orig_j])
                    decomp_fu[p_name] = float(w_val) * float(denom_i / denom_j)

        # Open-reservoir atom balance per 1 f.u. of phase i:
        #   phase_i + sum_{e in O} delta_e * e  ->  sum_j alpha_j * phase_j
        #   delta_e > 0 => absorption (oxidation); delta_e < 0 => release (reduction)
        if is_open_hull and decomp_fu:
            name_to_entry = {entries[k].name: entries[k] for k in range(n_ph)}
            for el in open_els:
                n_prod_el = sum(
                    alpha * float(name_to_entry[nm].composition.get(el, 0.0))
                    for nm, alpha in decomp_fu.items()
                )
                open_delta_fu[el] = float(n_prod_el - float(ent.composition.get(el, 0.0)))

        # Compute Delta V_rxn = V_i - sum_j alpha_j V_j (negative => pressure stabilizes phase i)
        if decomp_fu and v_fu[i] is not None:
            name_to_v = {entries[k].name: v_fu[k] for k in range(n_ph)}
            if all(name_to_v[k] is not None for k in decomp_fu):
                v_prod = sum(alpha * float(name_to_v[k]) for k, alpha in decomp_fu.items())
                delta_v_fu = float(v_fu[i]) - float(v_prod)
                pv_meV_atom = 1000.0 * p * EV_PER_GPA_ANGSTROM3 * delta_v_fu / float(n_atoms[i])

        max_gap = max(max_gap, gap_i)
        min_rc_all = min(min_rc_all, min_rc_i)
        points.append(
            PhaseHullPoint(
                name=ent.name,
                composition=dict(ent.composition),
                atoms_per_fu=float(n_atoms[i]),
                pressure_GPa=p,
                enthalpy_eV_per_fu=float(h_fu[i]),
                enthalpy_eV_per_atom=float(h_atom[i]),
                volume_angstrom3_per_fu=v_fu[i],
                energy_above_hull_eV_per_atom=e_above_eV,
                energy_above_hull_meV_per_atom=e_above_meV,
                inverse_hull_distance_meV_per_atom=inv_dist_meV,
                is_stable=is_stable,
                is_terminal_vertex=is_terminal,
                decomposition_weights_atom_frac=decomp_atom,
                decomposition_formula_coefficients=decomp_fu,
                reaction_delta_volume_angstrom3_per_fu=delta_v_fu,
                pv_contribution_meV_per_atom=pv_meV_atom,
                duality_gap_eV_per_atom=gap_i,
                open_elements=open_els,
                open_reservoir_delta_atoms_per_fu=open_delta_fu,
                min_reduced_cost_eV_per_atom=min_rc_i,
            )
        )

    stable = tuple(pt.name for pt in points if pt.is_stable)
    return ConvexHullStabilityReport(
        pressure_GPa=p,
        elements=elements,
        points=tuple(points),
        stable_phases=stable,
        max_duality_gap_eV_per_atom=max_gap,
        open_chemical_potentials_eV=dict(open_mu),
        closed_elements=closed_els,
        min_reduced_cost_eV_per_atom=min_rc_all,
    )


def compute_grand_potential_hull_stability(
    entries: Sequence[PhaseThermodynamicEntry],
    open_chemical_potentials_eV: Mapping[str, float],
    *,
    pressure_GPa: float = 0.0,
    stability_tol_meV_per_atom: float = 1.0e-4,
) -> ConvexHullStabilityReport:
    """
    Convenience wrapper for the Ong-Wang-Kang-Ceder open-element grand-potential convex hull
    at fixed reservoir chemical potentials `open_chemical_potentials_eV`.
    """
    if not open_chemical_potentials_eV:
        raise ValueError("open_chemical_potentials_eV must be non-empty.")
    return compute_convex_hull_stability(
        entries,
        pressure_GPa=pressure_GPa,
        open_chemical_potentials_eV=open_chemical_potentials_eV,
        stability_tol_meV_per_atom=stability_tol_meV_per_atom,
    )


@dataclass(frozen=True)
class PressureTransitionPoint:
    """Pressure at which a phase enters or exits the thermodynamic convex hull."""

    phase_name: str
    transition_pressure_GPa: float
    direction: str  # "stabilizes" (+ -> -) or "destabilizes" (- -> +)


@dataclass(frozen=True)
class PressureHullScanResult:
    """Pressure sweep of an N-component convex hull across `pressures_GPa`."""

    pressures_GPa: Tuple[float, ...]
    reports: Tuple[ConvexHullStabilityReport, ...]
    transitions: Tuple[PressureTransitionPoint, ...]

    def trajectory(self, phase_name: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for rep in self.reports:
            pt = rep.point_by_name(phase_name)
            out.append(
                {
                    "pressure_GPa": rep.pressure_GPa,
                    "energy_above_hull_meV_per_atom": pt.energy_above_hull_meV_per_atom,
                    "inverse_hull_distance_meV_per_atom": pt.inverse_hull_distance_meV_per_atom,
                    "is_stable": pt.is_stable,
                    "reaction_delta_volume_angstrom3_per_fu": pt.reaction_delta_volume_angstrom3_per_fu,
                    "pv_contribution_meV_per_atom": pt.pv_contribution_meV_per_atom,
                }
            )
        return out


def _signed_hull_margin_meV(rep: ConvexHullStabilityReport, nm: str) -> Optional[float]:
    """
    Continuous signed stability margin [meV/atom] of phase `nm` against ALL competing phases
    `j != i` (including same-composition polymorphs at terminal or interior compositions):
      - `< 0` when strictly stable on the hull,
      - `> 0` when unstable above the hull,
      - `None` only when `nm` is the sole entry at a terminal composition with no polymorph.
    """
    pt = rep.point_by_name(nm)
    if not pt.is_stable:
        return float(pt.energy_above_hull_meV_per_atom)

    d_other = pt.inverse_hull_distance_meV_per_atom
    els = rep.elements
    open_set = set(pt.open_elements)
    closed_els = rep.closed_elements if open_set else els
    n_cl_i = sum(float(pt.composition.get(el, 0.0)) for el in closed_els)
    if n_cl_i <= 1.0e-14:
        return d_other
    x_i = np.array([float(pt.composition.get(el, 0.0)) / n_cl_i for el in closed_els], dtype=np.float64)
    phi_i = float(pt.enthalpy_eV_per_fu) / n_cl_i
    norm_to_atom = n_cl_i / float(pt.atoms_per_fu) if open_set else 1.0

    d_poly: Optional[float] = None
    for other in rep.points:
        if other.name == nm:
            continue
        n_cl_j = sum(float(other.composition.get(el, 0.0)) for el in closed_els)
        if n_cl_j <= 1.0e-14:
            continue
        x_j = np.array([float(other.composition.get(el, 0.0)) / n_cl_j for el in closed_els], dtype=np.float64)
        if float(np.max(np.abs(x_j - x_i))) <= 1.0e-10:
            phi_j = float(other.enthalpy_eV_per_fu) / n_cl_j
            val = 1000.0 * (phi_i - phi_j) * norm_to_atom
            if d_poly is None or val > d_poly:
                d_poly = val

    if d_other is None:
        return d_poly
    if d_poly is None:
        return d_other
    return float(max(d_other, d_poly))


def scan_convex_hull_pressure(
    entries: Sequence[PhaseThermodynamicEntry],
    pressures_GPa: Sequence[float],
    *,
    chemical_potential_shifts_eV: Optional[Mapping[str, float]] = None,
    open_chemical_potentials_eV: Optional[Mapping[str, float]] = None,
    refine_transitions: bool = True,
) -> PressureHullScanResult:
    """
    Evaluate `compute_convex_hull_stability` across a strictly increasing pressure grid `pressures_GPa`
    and locate critical pressures `P_c` where phases stabilize onto or leave the hull (including
    terminal/endmember polymorph transitions and exact grid-node crossings).
    """
    ps = tuple(float(p) for p in pressures_GPa)
    if not ps:
        raise ValueError("pressures_GPa must be non-empty.")
    if any(not math.isfinite(p) for p in ps):
        raise ValueError("pressures_GPa values must be finite.")
    if any(ps[k + 1] <= ps[k] for k in range(len(ps) - 1)):
        raise ValueError("pressures_GPa must be strictly increasing.")

    reports = tuple(
        compute_convex_hull_stability(
            entries,
            pressure_GPa=p,
            chemical_potential_shifts_eV=chemical_potential_shifts_eV,
            open_chemical_potentials_eV=open_chemical_potentials_eV,
        )
        for p in ps
    )
    transitions: List[PressureTransitionPoint] = []
    zero_tol = 1.0e-6
    for ent in entries:
        nm = ent.name
        margins = [_signed_hull_margin_meV(rep, nm) for rep in reports]
        n_p = len(ps)
        k = 0
        while k < n_p - 1:
            m0 = margins[k]
            m1 = margins[k + 1]
            if m0 is None or m1 is None:
                k += 1
                continue
            # Case 1: strict sign change across interval (ps[k], ps[k+1])
            if (m0 > zero_tol and m1 < -zero_tol) or (m0 < -zero_tol and m1 > zero_tol):
                direction = "stabilizes" if m0 > 0.0 else "destabilizes"
                p_lo, p_hi = ps[k], ps[k + 1]
                f_lo, f_hi = m0, m1
                if refine_transitions:
                    for _ in range(36):
                        p_mid = 0.5 * (p_lo + p_hi)
                        rep_mid = compute_convex_hull_stability(
                            entries,
                            pressure_GPa=p_mid,
                            chemical_potential_shifts_eV=chemical_potential_shifts_eV,
                            open_chemical_potentials_eV=open_chemical_potentials_eV,
                        )
                        f_mid = _signed_hull_margin_meV(rep_mid, nm)
                        if f_mid is None or abs(f_mid) < 1.0e-7:
                            p_lo = p_hi = p_mid
                            break
                        if (f_lo > 0.0 and f_mid > 0.0) or (f_lo < 0.0 and f_mid < 0.0):
                            p_lo, f_lo = p_mid, f_mid
                        else:
                            p_hi, f_hi = p_mid, f_mid
                    p_c = 0.5 * (p_lo + p_hi)
                else:
                    p_c = p_lo + (p_hi - p_lo) * (-f_lo) / (f_hi - f_lo)
                transitions.append(
                    PressureTransitionPoint(
                        phase_name=nm,
                        transition_pressure_GPa=float(p_c),
                        direction=direction,
                    )
                )
                k += 1
            # Case 2: transition lands on an interior grid node (m1 ~ 0)
            elif abs(m0) > zero_tol and abs(m1) <= zero_tol:
                j = k + 2
                while j < n_p and margins[j] is not None and abs(float(margins[j])) <= zero_tol:
                    j += 1
                if j < n_p and margins[j] is not None:
                    mj = float(margins[j])
                    if (m0 > zero_tol and mj < -zero_tol) or (m0 < -zero_tol and mj > zero_tol):
                        direction = "stabilizes" if m0 > 0.0 else "destabilizes"
                        p_c = 0.5 * (ps[k + 1] + ps[j - 1])
                        transitions.append(
                            PressureTransitionPoint(
                                phase_name=nm,
                                transition_pressure_GPa=float(p_c),
                                direction=direction,
                            )
                        )
                k = j
            else:
                k += 1

    return PressureHullScanResult(
        pressures_GPa=ps,
        reports=reports,
        transitions=tuple(transitions),
    )


def _read_text_or_path(text_or_path: str | pathlib.Path) -> str:
    if isinstance(text_or_path, pathlib.Path):
        return text_or_path.read_text(encoding="utf-8", errors="replace")
    if "\n" not in text_or_path and len(text_or_path) < 512:
        p = pathlib.Path(text_or_path)
        if p.exists() and p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")
    return str(text_or_path)


_IUPAC_ELEMENTS: frozenset[str] = frozenset(
    {
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
        "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
        "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
        "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
        "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
        "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
        "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
        "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
        "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
        "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
        "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
    }
)


def _normalize_qe_species_element(tok: str) -> str:
    """Resolve a legal Quantum ESPRESSO species label (`Fe1`, `O_a`, `O-h`, `Feu`, `NI`) to IUPAC symbol."""
    raw = str(tok).strip()
    head = re.split(r"[_-]", raw, maxsplit=1)[0]
    m_alpha = re.match(r"^([A-Za-z]+)", head)
    if not m_alpha:
        raise ValueError(f"Unrecognized QE atomic species label {tok!r}.")
    alpha = m_alpha.group(1)
    if len(alpha) == 1:
        return alpha.upper()
    if len(alpha) == 2:
        sym2 = alpha.capitalize()
        if sym2 in _IUPAC_ELEMENTS:
            return sym2
        sym1 = alpha[0].upper()
        if sym1 in _IUPAC_ELEMENTS:
            return sym1
        return sym2
    if len(alpha) == 3:
        sym2 = alpha[:2].capitalize()
        if sym2 in _IUPAC_ELEMENTS:
            return sym2
        sym1 = alpha[0].upper()
        if sym1 in _IUPAC_ELEMENTS:
            return sym1
    raise ValueError(f"Unrecognized QE atomic species label {tok!r}.")


def phase_entry_from_qe_pw_output(
    name: str,
    pw_out_text_or_path: str | pathlib.Path,
    *,
    formula_units_Z: int = 1,
    composition: Optional[Mapping[str, float]] = None,
    reference_pressure_GPa: Optional[float] = None,
) -> PhaseThermodynamicEntry:
    """
    Parse a Quantum ESPRESSO `pw.x` (`scf`, `relax`, or `vc-relax`) output into a
    `PhaseThermodynamicEntry`:
      - Uses the final converged `!    total energy = ... Ry` (which in `vc-relax` is the
        Pulay-free final SCF at the relaxed cell geometry).
      - Extracts unit-cell volume [A^3] consistent with that final converged energy step.
      - Extracts final hydrostatic stress `P = ... kbar` (-> GPa) if `reference_pressure_GPa`
        is not explicitly given.
    """
    z_fu = int(formula_units_Z)
    if z_fu <= 0:
        raise ValueError(f"formula_units_Z must be positive, got {formula_units_Z}.")
    txt = _read_text_or_path(pw_out_text_or_path)

    energy_matches = list(re.finditer(r"!\s+total energy\s+=\s+([+-]?[0-9.Ee+-]+)\s+Ry", txt))
    if not energy_matches:
        raise ValueError(f"No converged '! total energy' found in QE output for {name!r}.")
    last_e_match = energy_matches[-1]
    e_total_eV = float(last_e_match.group(1)) * RY_TO_EV
    txt_before_e = txt[: last_e_match.end()]

    # Extract unit-cell volume in A^3 consistent with the final converged energy step
    vol_A3: Optional[float] = None
    cell_pat = re.compile(
        r"CELL_PARAMETERS\s*\(([^)]+)\)\s*\n((?:\s*[+-]?[0-9.Ee+-]+\s+[+-]?[0-9.Ee+-]+\s+[+-]?[0-9.Ee+-]+\s*\n){3})",
        flags=re.IGNORECASE,
    )
    cell_blocks = list(cell_pat.finditer(txt_before_e))
    if cell_blocks:
        unit_spec = cell_blocks[-1].group(1).strip().lower()
        mat = np.fromstring(cell_blocks[-1].group(2), sep=" ").reshape(3, 3)
        det_val = abs(float(np.linalg.det(mat)))
        if "angstrom" in unit_spec:
            vol_A3 = det_val
        elif "bohr" in unit_spec:
            vol_A3 = det_val * (BOHR_TO_ANGSTROM ** 3)
        elif "alat" in unit_spec:
            m_al = re.search(r"alat\s*=\s*([0-9.Ee+-]+)", unit_spec)
            if m_al:
                alat_bohr = float(m_al.group(1))
                vol_A3 = det_val * ((alat_bohr * BOHR_TO_ANGSTROM) ** 3)

    if vol_A3 is None:
        m_new_vols = re.findall(
            r"new unit-cell volume\s*=\s*[0-9.Ee+-]+\s*a\.u\.\^3\s*\(\s*([0-9.Ee+-]+)\s*Ang\^3\s*\)",
            txt_before_e,
            flags=re.IGNORECASE,
        )
        if m_new_vols:
            vol_A3 = float(m_new_vols[-1])
    if vol_A3 is None:
        m_init_vols = re.findall(r"unit-cell volume\s*=\s*([0-9.Ee+-]+)\s*\(a\.u\.\)\^3", txt, flags=re.IGNORECASE)
        if m_init_vols:
            vol_A3 = float(m_init_vols[-1]) * (BOHR_TO_ANGSTROM ** 3)

    # Extract final stress trace P (kbar -> GPa)
    p_kbar_matches = re.findall(r"total\s+stress\s*\(Ry/bohr\*\*3\)\s*\(kbar\)\s*P=\s*([+-]?[0-9.Ee+-]+)", txt)
    parsed_p_GPa = (float(p_kbar_matches[-1]) / 10.0) if p_kbar_matches else 0.0
    p_ref = float(reference_pressure_GPa) if reference_pressure_GPa is not None else parsed_p_GPa

    # Extract composition from ATOMIC_POSITIONS or first tau() site list if not provided
    comp_map: Dict[str, float]
    if composition is not None:
        comp_map = {str(k).strip(): float(v) for k, v in composition.items()}
    else:
        m_nat = re.search(r"number of atoms/cell\s*=\s*(\d+)", txt, flags=re.IGNORECASE)
        expected_nat = int(m_nat.group(1)) if m_nat else None

        counts: Counter[str] = Counter()
        pos_headers = list(re.finditer(r"ATOMIC_POSITIONS\s*\([^)]+\)\s*\n", txt, flags=re.IGNORECASE))
        if pos_headers:
            tail_lines = txt[pos_headers[-1].end() :].splitlines()
            coord_line_re = re.compile(
                r"^\s*(\S+)\s+[+-]?[0-9.Ee+-]+\s+[+-]?[0-9.Ee+-]+\s+[+-]?[0-9.Ee+-]+"
            )
            for ln in tail_lines:
                if not ln.strip():
                    if counts:
                        break
                    continue
                m_c = coord_line_re.match(ln)
                if not m_c:
                    break
                el = _normalize_qe_species_element(m_c.group(1))
                counts[el] += 1
        else:
            tau_re = re.compile(r"^\s*(\d+)\s+(\S+)\s+tau\(\s*(\d+)\)\s*=")
            in_block = False
            prev_idx = 0
            for ln in txt.splitlines():
                m_site = tau_re.match(ln)
                if m_site:
                    site_idx = int(m_site.group(1))
                    if in_block and site_idx <= prev_idx:
                        break
                    in_block = True
                    prev_idx = site_idx
                    el = _normalize_qe_species_element(m_site.group(2))
                    counts[el] += 1
                elif in_block:
                    break
        if not counts:
            raise ValueError(f"Could not infer atomic composition from QE output for {name!r}; pass composition=.")
        if expected_nat is not None and sum(counts.values()) != expected_nat:
            raise ValueError(
                f"Parsed {sum(counts.values())} atomic sites ({dict(counts)}) from QE output for {name!r}, "
                f"but 'number of atoms/cell' is {expected_nat}."
            )
        comp_map = {el: float(cnt) / float(z_fu) for el, cnt in sorted(counts.items())}

    bfgs_converged = re.search(r"bfgs converged in\s+\d+\s+scf cycles", txt) is not None
    job_done = "JOB DONE." in txt
    return PhaseThermodynamicEntry(
        name=name,
        composition=comp_map,
        energy_eV_per_fu=float(e_total_eV / z_fu),
        volume_angstrom3_per_fu=(float(vol_A3 / z_fu) if vol_A3 is not None else None),
        reference_pressure_GPa=p_ref,
        metadata={
            "source": "qe_pw_output",
            "formula_units_Z": z_fu,
            "parsed_stress_P_GPa": parsed_p_GPa,
            "bfgs_converged": bfgs_converged,
            "job_done": job_done,
        },
    )


def _normalize_entry_map(
    entries: Sequence[PhaseThermodynamicEntry] | Mapping[str, PhaseThermodynamicEntry],
) -> Dict[str, PhaseThermodynamicEntry]:
    if isinstance(entries, Mapping):
        return {str(k): v for k, v in entries.items()}
    out: Dict[str, PhaseThermodynamicEntry] = {}
    for ent in entries:
        if ent.name in out:
            raise ValueError(f"Duplicate phase entry name {ent.name!r}.")
        out[ent.name] = ent
    return out


def balance_reaction_stoichiometry(
    entries: Sequence[PhaseThermodynamicEntry] | Mapping[str, PhaseThermodynamicEntry],
    reactant_names: Sequence[str],
    product_names: Sequence[str],
    *,
    anchor_phase: Optional[str] = None,
    anchor_coeff: float = 1.0,
    open_elements: Optional[Sequence[str]] = None,
    tol: float = 1.0e-9,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Solve exact stoichiometric coefficients `(reactants, products)` for a chemical reaction
    from the null space of the signed element-conservation matrix via SVD (zero `scipy`).

    When `open_elements` is provided, those reservoir elements are excluded from conservation
    so open-system redox reactions can be balanced on the remaining closed elements.

    Raises `ValueError` if no non-trivial balance exists, if the reaction space is
    underdetermined (nullity > 1), or if any specified reactant/product requires a
    non-positive coefficient (indicating a zero or side-reversed phase).
    """
    entry_map = _normalize_entry_map(entries)
    r_list = [str(x) for x in reactant_names]
    p_list = [str(x) for x in product_names]
    if not r_list or not p_list:
        raise ValueError("reactant_names and product_names must both be non-empty.")
    if len(set(r_list)) != len(r_list) or len(set(p_list)) != len(p_list):
        raise ValueError("reactant_names and product_names must not contain duplicate names.")
    overlap = set(r_list) & set(p_list)
    if overlap:
        raise ValueError(f"Phases cannot appear on both sides of the reaction: {sorted(overlap)}.")
    if not math.isfinite(float(anchor_coeff)) or float(anchor_coeff) <= 0.0:
        raise ValueError(f"anchor_coeff must be positive finite, got {anchor_coeff!r}.")

    all_names = r_list + p_list
    for nm in all_names:
        if nm not in entry_map:
            raise ValueError(f"Phase {nm!r} not found in entries.")

    anchor = str(anchor_phase) if anchor_phase is not None else p_list[0]
    if anchor not in all_names:
        raise ValueError(f"anchor_phase {anchor!r} must be one of the reaction phases {all_names}.")

    open_set = {str(el).strip() for el in (open_elements or ())}
    elements = sorted(
        {
            el
            for nm in all_names
            for el in entry_map[nm].composition
            if el not in open_set
        }
    )
    if not elements:
        raise ValueError("No closed elements remain to balance reaction stoichiometry.")
    n_el = len(elements)
    n_r = len(r_list)
    n_tot = len(all_names)

    s_mat = np.zeros((n_el, n_tot), dtype=np.float64)
    for col, nm in enumerate(r_list):
        comp = entry_map[nm].composition
        for row, el in enumerate(elements):
            s_mat[row, col] = -float(comp.get(el, 0.0))
    for offset, nm in enumerate(p_list):
        col = n_r + offset
        comp = entry_map[nm].composition
        for row, el in enumerate(elements):
            s_mat[row, col] = float(comp.get(el, 0.0))

    _u, s_vals, vt = np.linalg.svd(s_mat, full_matrices=True)
    s_max = float(s_vals[0]) if s_vals.size else 1.0
    rank = int(np.sum(s_vals > float(tol) * max(1.0, s_max)))
    nullity = n_tot - rank
    if nullity == 0:
        raise ValueError(
            f"No non-trivial atom-balanced reaction exists between reactants={r_list} and products={p_list}."
        )
    if nullity > 1:
        raise ValueError(
            f"Reaction stoichiometry is underdetermined (nullity={nullity} > 1) for "
            f"reactants={r_list}, products={p_list}; supply explicit stoichiometric coefficients."
        )

    v = vt[-1].astype(np.float64, copy=True)
    anchor_idx = all_names.index(anchor)
    if abs(float(v[anchor_idx])) <= float(tol):
        raise ValueError(
            f"anchor_phase {anchor!r} has zero stoichiometric weight in the balanced reaction."
        )
    if v[anchor_idx] < 0.0:
        v = -v

    for idx, nm in enumerate(all_names):
        if float(v[idx]) <= float(tol):
            side = "reactant" if idx < n_r else "product"
            raise ValueError(
                f"Phase {nm!r} ({side}) requires non-positive coefficient {float(v[idx]):.6g}; "
                "it is either spectator (0) or belongs on the opposite side of the reaction."
            )

    v = v * (float(anchor_coeff) / float(v[anchor_idx]))
    residual = float(np.max(np.abs(s_mat @ v)))
    if residual > 1.0e-7 * max(1.0, float(anchor_coeff)):
        raise ValueError(f"Balanced reaction residual {residual:.3e} exceeds tolerance.")

    r_dict = {r_list[i]: float(v[i]) for i in range(n_r)}
    p_dict = {p_list[j]: float(v[n_r + j]) for j in range(len(p_list))}
    return r_dict, p_dict


@dataclass(frozen=True)
class ReactionThermodynamicsReport:
    """Thermodynamic summary for a balanced chemical reaction at pressure `pressure_GPa`."""

    pressure_GPa: float
    reactants: Dict[str, float]
    products: Dict[str, float]
    total_atoms: float
    delta_enthalpy_eV: float
    delta_enthalpy_meV_per_atom: float
    delta_internal_energy_eV: float
    delta_volume_angstrom3: Optional[float]
    pv_contribution_eV: Optional[float]
    pv_contribution_meV_per_atom: Optional[float]
    open_reservoir_delta_atoms: Dict[str, float] = field(default_factory=dict)


def evaluate_reaction_thermodynamics(
    entries: Sequence[PhaseThermodynamicEntry] | Mapping[str, PhaseThermodynamicEntry],
    reactants: Mapping[str, float] | Sequence[str],
    products: Mapping[str, float] | Sequence[str],
    *,
    pressure_GPa: float = 0.0,
    chemical_potential_shifts_eV: Optional[Mapping[str, float]] = None,
    open_chemical_potentials_eV: Optional[Mapping[str, float]] = None,
    anchor_phase: Optional[str] = None,
    anchor_coeff: float = 1.0,
    atom_balance_tol: float = 1.0e-7,
) -> ReactionThermodynamicsReport:
    """
    Evaluate `Delta H(P)` (or grand potential `Delta Phi(P, mu)` when open reservoirs are set),
    `Delta E(P)`, `Delta V(P)`, and `P * Delta V` for a balanced solid-state or open-reservoir
    reaction using `PhaseThermodynamicEntry` objects.

    Note: `PhaseThermodynamicEntry.energy_eV_per_fu` stores internal energy `E(V_ref)`,
    and `enthalpy_eV_per_fu(P)` adds `P * V` once without double-counting.
    """
    entry_map = _normalize_entry_map(entries)
    p_gpa = float(pressure_GPa)
    all_mu, open_mu = _merge_chemical_potentials(
        chemical_potential_shifts_eV,
        open_chemical_potentials_eV,
        project_shifted_elements_as_open=bool(open_chemical_potentials_eV is not None),
    )
    open_set = set(open_mu)

    if isinstance(reactants, Mapping) and isinstance(products, Mapping):
        r_dict = {str(k): float(v) for k, v in reactants.items()}
        p_dict = {str(k): float(v) for k, v in products.items()}
        if not r_dict or not p_dict:
            raise ValueError("reactants and products must both be non-empty.")
        for side_name, side in (("reactants", r_dict), ("products", p_dict)):
            for nm, coeff in side.items():
                if nm not in entry_map:
                    raise ValueError(f"Phase {nm!r} in {side_name} not found in entries.")
                if not math.isfinite(coeff) or coeff <= 0.0:
                    raise ValueError(f"Non-positive coefficient {coeff!r} for {nm!r} in {side_name}.")
        elements = sorted(
            {el for nm in (*r_dict.keys(), *p_dict.keys()) for el in entry_map[nm].composition}
        )
        for el in elements:
            if el in open_set:
                continue
            lhs = sum(c * entry_map[nm].composition.get(el, 0.0) for nm, c in r_dict.items())
            rhs = sum(c * entry_map[nm].composition.get(el, 0.0) for nm, c in p_dict.items())
            if abs(rhs - lhs) > float(atom_balance_tol):
                raise ValueError(
                    f"Element {el!r} is not conserved: reactants={lhs:.8g} vs products={rhs:.8g}."
                )
    elif (
        not isinstance(reactants, (Mapping, str, bytes))
        and not isinstance(products, (Mapping, str, bytes))
    ):
        r_dict, p_dict = balance_reaction_stoichiometry(
            entry_map,
            reactants,
            products,
            anchor_phase=anchor_phase,
            anchor_coeff=anchor_coeff,
            open_elements=sorted(open_set) if open_set else None,
        )
    else:
        raise ValueError(
            "reactants and products must either both be Mapping[str, float] or both be Sequence[str]."
        )

    open_delta: Dict[str, float] = {}
    for el in sorted(open_set):
        lhs = sum(c * entry_map[nm].composition.get(el, 0.0) for nm, c in r_dict.items())
        rhs = sum(c * entry_map[nm].composition.get(el, 0.0) for nm, c in p_dict.items())
        open_delta[el] = float(rhs - lhs)

    mu_arg = all_mu if all_mu else None
    total_atoms = float(sum(c * entry_map[nm].atoms_per_fu for nm, c in p_dict.items()))
    dh_eV = float(
        sum(c * entry_map[nm].enthalpy_eV_per_fu(p_gpa, mu_arg) for nm, c in p_dict.items())
        - sum(c * entry_map[nm].enthalpy_eV_per_fu(p_gpa, mu_arg) for nm, c in r_dict.items())
    )
    dh_no_mu_eV = float(
        sum(c * entry_map[nm].enthalpy_eV_per_fu(p_gpa, None) for nm, c in p_dict.items())
        - sum(c * entry_map[nm].enthalpy_eV_per_fu(p_gpa, None) for nm, c in r_dict.items())
    )

    vols_r = [entry_map[nm].volume_at_pressure_angstrom3_per_fu(p_gpa) for nm in r_dict]
    vols_p = [entry_map[nm].volume_at_pressure_angstrom3_per_fu(p_gpa) for nm in p_dict]
    if all(v is not None for v in vols_r) and all(v is not None for v in vols_p):
        dv_A3 = float(
            sum(c * float(entry_map[nm].volume_at_pressure_angstrom3_per_fu(p_gpa)) for nm, c in p_dict.items())
            - sum(c * float(entry_map[nm].volume_at_pressure_angstrom3_per_fu(p_gpa)) for nm, c in r_dict.items())
        )
        pv_eV = float(p_gpa * dv_A3 * EV_PER_GPA_ANGSTROM3)
        pv_meV_at = float(1000.0 * pv_eV / total_atoms)
        de_eV = float(dh_no_mu_eV - pv_eV)
    else:
        dv_A3 = None
        pv_eV = None
        pv_meV_at = None
        de_eV = float(
            sum(c * entry_map[nm].energy_eV_per_fu for nm, c in p_dict.items())
            - sum(c * entry_map[nm].energy_eV_per_fu for nm, c in r_dict.items())
        )

    return ReactionThermodynamicsReport(
        pressure_GPa=p_gpa,
        reactants=r_dict,
        products=p_dict,
        total_atoms=total_atoms,
        delta_enthalpy_eV=dh_eV,
        delta_enthalpy_meV_per_atom=float(1000.0 * dh_eV / total_atoms),
        delta_internal_energy_eV=de_eV,
        delta_volume_angstrom3=dv_A3,
        pv_contribution_eV=pv_eV,
        pv_contribution_meV_per_atom=pv_meV_at,
        open_reservoir_delta_atoms=open_delta,
    )


@dataclass(frozen=True)
class DiluteSolubilityReport:
    """Convex-hull marginal substitution enthalpy and lattice-gas equilibrium solubility limit."""

    host_name: str
    substituted_name: str
    pressure_GPa: float
    site_multiplicity_per_host_fu: float
    reference_substitution_per_host_fu: float
    host_energy_above_hull_meV_per_atom: float
    host_is_on_hull: bool
    marginal_enthalpy_eV_per_substituent: float
    endmember_energy_above_hull_meV_per_atom: float
    is_exothermic_incorporation: bool
    probe_decomposition_coefficients: Dict[str, float]
    competing_sink_phases: Dict[str, float]
    temperatures_K: Tuple[float, ...]
    max_solubility_per_host_fu: Dict[float, float]
    dilute_boltzmann_solubility_per_host_fu: Dict[float, float]


def estimate_dilute_substitution_solubility(
    hull_entries: Sequence[PhaseThermodynamicEntry],
    host_entry: PhaseThermodynamicEntry | str,
    substituted_entry: PhaseThermodynamicEntry,
    *,
    site_multiplicity_per_host_fu: float,
    temperatures_K: Sequence[float],
    substitutions_per_entry: float = 1.0,
    host_formula_units_per_entry: float = 1.0,
    pressure_GPa: float = 0.0,
    chemical_potential_shifts_eV: Optional[Mapping[str, float]] = None,
    open_chemical_potentials_eV: Optional[Mapping[str, float]] = None,
    probe_fraction: float = 1.0e-3,
) -> DiluteSolubilityReport:
    """
    Estimate the marginal substitutional enthalpy `Delta H_sub(P)` [eV / substituent]
    against competing convex-hull sink phases and the resulting non-interacting
    lattice-gas equilibrium solubility limit:

        y_max(T, P) = M / (1 + exp(Delta H_sub(P) / (k_B T))),

    where `M = site_multiplicity_per_host_fu` is the number of symmetry-equivalent
    crystallographic sites per host formula unit. Supports supercell `substituted_entry`
    via `host_formula_units_per_entry` and `substitutions_per_entry`, high pressure `P`,
    and open-reservoir `chemical_potential_shifts_eV`.
    """
    m_sites = float(site_multiplicity_per_host_fu)
    n_sub = float(substitutions_per_entry)
    z_host = float(host_formula_units_per_entry)
    eps = float(probe_fraction)
    p_gpa = float(pressure_GPa)

    if not math.isfinite(m_sites) or m_sites <= 0.0:
        raise ValueError(f"site_multiplicity_per_host_fu must be positive finite, got {m_sites!r}.")
    if not math.isfinite(n_sub) or n_sub <= 0.0:
        raise ValueError(f"substitutions_per_entry must be positive finite, got {n_sub!r}.")
    if not math.isfinite(z_host) or z_host <= 0.0:
        raise ValueError(f"host_formula_units_per_entry must be positive finite, got {z_host!r}.")
    if not math.isfinite(eps) or not (0.0 < eps < 0.5):
        raise ValueError(f"probe_fraction must lie in (0, 0.5), got {eps!r}.")
    temps = tuple(float(t) for t in temperatures_K)
    if not temps or any((not math.isfinite(t)) or t <= 0.0 for t in temps):
        raise ValueError(f"temperatures_K must be non-empty positive finite values, got {temperatures_K!r}.")

    entry_map = _normalize_entry_map(hull_entries)
    if isinstance(host_entry, str):
        if host_entry not in entry_map:
            raise ValueError(f"host_entry {host_entry!r} not found in hull_entries.")
        host_obj = entry_map[host_entry]
    else:
        host_obj = host_entry
        if host_obj.name in entry_map:
            existing = entry_map[host_obj.name]
            same_h = abs(
                float(existing.enthalpy_eV_per_fu(p_gpa, chemical_potential_shifts_eV))
                - float(host_obj.enthalpy_eV_per_fu(p_gpa, chemical_potential_shifts_eV))
            ) <= 1.0e-9
            eos_conflict = False
            if abs(float(p_gpa)) > 1.0e-12:
                same_bm = (
                    (existing.bulk_modulus_GPa is None) == (host_obj.bulk_modulus_GPa is None)
                    and (
                        existing.bulk_modulus_GPa is None
                        or abs(float(existing.bulk_modulus_GPa) - float(host_obj.bulk_modulus_GPa)) <= 1.0e-9
                    )
                )
                same_bp = abs(float(existing.bulk_modulus_prime) - float(host_obj.bulk_modulus_prime)) <= 1.0e-9
                same_refp = abs(float(existing.reference_pressure_GPa) - float(host_obj.reference_pressure_GPa)) <= 1.0e-9
                same_vol = (
                    (existing.volume_angstrom3_per_fu is None) == (host_obj.volume_angstrom3_per_fu is None)
                    and (
                        existing.volume_angstrom3_per_fu is None
                        or abs(float(existing.volume_angstrom3_per_fu) - float(host_obj.volume_angstrom3_per_fu)) <= 1.0e-9
                    )
                )
                eos_conflict = not (same_vol and same_bm and same_bp and same_refp)
            if (
                existing.composition != host_obj.composition
                or abs(float(existing.energy_eV_per_fu) - float(host_obj.energy_eV_per_fu)) > 1.0e-9
                or not same_h
                or eos_conflict
            ):
                raise ValueError(
                    f"host_entry {host_obj.name!r} conflicts with existing entry of the same name in hull_entries."
                )

    if substituted_entry.name == host_obj.name:
        raise ValueError("substituted_entry and host_entry must have distinct names.")

    # Background hull includes host_obj and excludes substituted_entry
    bg_entries: List[PhaseThermodynamicEntry] = [
        ent for ent in hull_entries if ent.name != substituted_entry.name
    ]
    if all(ent.name != host_obj.name for ent in bg_entries):
        bg_entries.append(host_obj)

    bg_elements = {el for ent in bg_entries for el in ent.composition}
    missing_els = sorted(set(substituted_entry.composition) - bg_elements)
    if missing_els:
        raise ValueError(
            f"hull_entries must include at least one reference/sink phase containing every element "
            f"in substituted_entry; missing {missing_els}."
        )

    y_ref = n_sub / z_host

    # 1. Background host hull offset
    rep_host = compute_convex_hull_stability(
        bg_entries,
        pressure_GPa=p_gpa,
        chemical_potential_shifts_eV=chemical_potential_shifts_eV,
        open_chemical_potentials_eV=open_chemical_potentials_eV,
    )
    host_pt = rep_host.point_by_name(host_obj.name)
    dh_host_fu = float(host_pt.energy_above_hull_meV_per_atom) * 1.0e-3 * host_obj.atoms_per_fu

    # 2. End-member hull distance against background hull
    rep_end = compute_convex_hull_stability(
        bg_entries + [substituted_entry],
        pressure_GPa=p_gpa,
        chemical_potential_shifts_eV=chemical_potential_shifts_eV,
        open_chemical_potentials_eV=open_chemical_potentials_eV,
    )
    end_pt = rep_end.point_by_name(substituted_entry.name)
    if end_pt.is_stable and end_pt.inverse_hull_distance_meV_per_atom is not None:
        endmember_hull_meV_at = float(end_pt.inverse_hull_distance_meV_per_atom)
    else:
        endmember_hull_meV_at = float(end_pt.energy_above_hull_meV_per_atom)

    # 3. Dilute probe along (1 - eps) * host + eps * (substituted / z_host)
    all_els = sorted(set(host_obj.composition) | set(substituted_entry.composition))
    probe_comp: Dict[str, float] = {}
    for el in all_els:
        c_val = (1.0 - eps) * host_obj.composition.get(el, 0.0) + eps * (
            substituted_entry.composition.get(el, 0.0) / z_host
        )
        if c_val > 1.0e-14:
            probe_comp[el] = float(c_val)

    # Exact enthalpy matching at pressure P (without chemical_potential_shifts_eV, which
    # enthalpy_eV_per_fu applies linearly on probe_comp automatically).
    h_host_no_mu = host_obj.enthalpy_eV_per_fu(p_gpa, None)
    h_sub_no_mu_per_host = substituted_entry.enthalpy_eV_per_fu(p_gpa, None) / z_host
    h_probe_no_mu = (1.0 - eps) * h_host_no_mu + eps * h_sub_no_mu_per_host

    v_host_p = host_obj.volume_at_pressure_angstrom3_per_fu(p_gpa)
    v_sub_p = substituted_entry.volume_at_pressure_angstrom3_per_fu(p_gpa)
    if v_host_p is not None and v_sub_p is not None:
        v_probe: Optional[float] = float((1.0 - eps) * v_host_p + eps * (v_sub_p / z_host))
        e_probe = float(h_probe_no_mu - p_gpa * v_probe * EV_PER_GPA_ANGSTROM3)
    elif abs(p_gpa) <= 1.0e-15:
        v_probe = None
        e_probe = float(h_probe_no_mu)
    else:
        raise ValueError(
            f"host_entry and substituted_entry require volumes at non-zero pressure P={p_gpa} GPa."
        )

    probe_name = f"__dilute_probe__{host_obj.name}__{substituted_entry.name}"
    probe_entry = PhaseThermodynamicEntry(
        name=probe_name,
        composition=probe_comp,
        energy_eV_per_fu=e_probe,
        volume_angstrom3_per_fu=v_probe,
        reference_pressure_GPa=p_gpa,
        bulk_modulus_GPa=None,
    )

    rep_probe = compute_convex_hull_stability(
        bg_entries + [probe_entry],
        pressure_GPa=p_gpa,
        chemical_potential_shifts_eV=chemical_potential_shifts_eV,
        open_chemical_potentials_eV=open_chemical_potentials_eV,
    )
    probe_pt = rep_probe.point_by_name(probe_name)
    if probe_pt.is_stable:
        if probe_pt.inverse_hull_distance_meV_per_atom is None:
            raise ValueError(
                "hull_entries must include at least one reference/sink phase containing every "
                "element in substituted_entry so the dilute probe is interior to the hull."
            )
        signed_probe_meV_at = float(probe_pt.inverse_hull_distance_meV_per_atom)
    else:
        signed_probe_meV_at = float(probe_pt.energy_above_hull_meV_per_atom)

    dh_probe_fu = signed_probe_meV_at * 1.0e-3 * probe_entry.atoms_per_fu
    marginal_dh = float((dh_probe_fu - dh_host_fu) / (eps * y_ref))

    probe_decomp = {str(k): float(v) for k, v in probe_pt.decomposition_formula_coefficients.items()}
    competing_sinks = {
        k: float(v / (eps * y_ref))
        for k, v in probe_decomp.items()
        if k != host_obj.name and abs(v) > 1.0e-12
    }

    max_sol: Dict[float, float] = {}
    boltz_sol: Dict[float, float] = {}
    for t_k in temps:
        x = marginal_dh / (KB_EV_PER_K * t_k)
        if x > 700.0:
            y_lg = 0.0
            y_bz = 0.0
        elif x < -700.0:
            y_lg = m_sites
            y_bz = m_sites
        else:
            y_lg = m_sites / (1.0 + math.exp(x))
            y_bz = m_sites if x <= 0.0 else min(m_sites, m_sites * math.exp(-x))
        max_sol[t_k] = float(y_lg)
        boltz_sol[t_k] = float(y_bz)

    return DiluteSolubilityReport(
        host_name=host_obj.name,
        substituted_name=substituted_entry.name,
        pressure_GPa=p_gpa,
        site_multiplicity_per_host_fu=m_sites,
        reference_substitution_per_host_fu=float(y_ref),
        host_energy_above_hull_meV_per_atom=float(host_pt.energy_above_hull_meV_per_atom),
        host_is_on_hull=bool(host_pt.is_stable),
        marginal_enthalpy_eV_per_substituent=marginal_dh,
        endmember_energy_above_hull_meV_per_atom=endmember_hull_meV_at,
        is_exothermic_incorporation=bool(marginal_dh <= 0.0),
        probe_decomposition_coefficients=probe_decomp,
        competing_sink_phases=competing_sinks,
        temperatures_K=temps,
        max_solubility_per_host_fu=max_sol,
        dilute_boltzmann_solubility_per_host_fu=boltz_sol,
    )


@dataclass(frozen=True)
class LandauDistortionMode:
    """
    Symmetry-decomposed displacive order-parameter mode between a high-symmetry reference
    structure (`Q = 0`) and a distorted low-symmetry structure (`Q = 1`).
    """

    reference_structure: CrystalStructure
    df_primary_odd: np.ndarray  # shape (N, 3) primary symmetry-breaking fractional displacement O(Q)
    df_secondary_even: np.ndarray  # shape (N, 3) secondary symmetry-preserving relaxation O(Q^2)
    cell_strain_matrix: np.ndarray  # shape (3, 3) F_def = C_0^{-1} C_1 - I_3 scaling as O(Q^2)
    rms_odd_angstrom: float
    rms_even_angstrom: float


@dataclass(frozen=True)
class LandauPressurePoint:
    """Fitted quartic Landau parameters `Delta H(P, Q) = 1/2 A(P) Q^2 + 1/4 B(P) Q^4` at one pressure."""

    pressure_GPa: float
    landau_A_meV_per_atom: float
    landau_B_meV_per_atom: float
    equilibrium_Q: float
    delta_enthalpy_min_meV_per_atom: float
    is_high_symmetry: bool
    method: str
    quartic_B_assumed: bool = False
    is_first_order: bool = False


@dataclass(frozen=True)
class LandauSoftModeReport:
    """Critical pressure `A(P_c) = 0` and pressure-resolved Landau curvature scan."""

    critical_pressure_GPa: Optional[float]
    extrapolated: bool
    points: List[LandauPressurePoint]
    warnings: Tuple[str, ...] = ()


def extract_landau_distortion_mode(
    high_sym_structure: CrystalStructure,
    distorted_structure: CrystalStructure,
    *,
    parity_frac_rotation: Sequence[Sequence[float]] | np.ndarray | None = None,
    parity_frac_translation: Sequence[float] | None = None,
    match_tol_angstrom: float = 0.95,
) -> LandauDistortionMode:
    r"""
    Extracts a clean Landau distortion mode `(df_primary_odd, df_secondary_even, cell_strain_matrix)`
    from a high-symmetry (`Q = 0`) and distorted (`Q = 1`) crystal structure pair.

    When a symmetry operation `(R, t)` of the high-symmetry phase under which the primary order
    parameter is odd (`f' = f R + t`) is provided, the COM-removed fractional displacement is
    decomposed exactly into `df_odd` (scaling as `Q`) and `df_even` (secondary symmetry-preserving
    relaxation scaling as `Q^2`).
    """
    n_sites = len(high_sym_structure.sites)
    if len(distorted_structure.sites) != n_sites:
        raise ValueError(
            f"Site count mismatch: high_sym_structure has {n_sites}, distorted_structure has {len(distorted_structure.sites)}."
        )
    c0 = np.asarray(high_sym_structure.lattice_vectors_angstrom, dtype=np.float64).reshape(3, 3)
    c1 = np.asarray(distorted_structure.lattice_vectors_angstrom, dtype=np.float64).reshape(3, 3)

    used: set[int] = set()
    df_list: List[np.ndarray] = []
    for i, s0 in enumerate(high_sym_structure.sites):
        f0 = np.asarray(s0.frac_coords, dtype=np.float64).reshape(3)
        best_j, best_d, best_df = -1, 1.0e9, None
        for j, s1 in enumerate(distorted_structure.sites):
            if j in used or s1.element != s0.element:
                continue
            df = np.asarray(s1.frac_coords, dtype=np.float64).reshape(3) - f0
            df -= np.round(df)
            d = float(np.linalg.norm(df @ c0))
            if d < best_d:
                best_j, best_d, best_df = j, d, df
        if best_j < 0 or best_df is None or best_d > float(match_tol_angstrom):
            raise ValueError(f"Failed to match site {i} ({s0.element}) within {match_tol_angstrom} A (best={best_d:.4f} A).")
        used.add(best_j)
        df_list.append(best_df)

    df_arr = np.array(df_list, dtype=np.float64)
    df_arr -= np.mean(df_arr, axis=0, keepdims=True)

    if parity_frac_rotation is not None or parity_frac_translation is not None:
        rot = np.eye(3, dtype=np.float64) if parity_frac_rotation is None else np.asarray(parity_frac_rotation, dtype=np.float64).reshape(3, 3)
        trans = np.zeros(3, dtype=np.float64) if parity_frac_translation is None else np.asarray(parity_frac_translation, dtype=np.float64).reshape(3)
        inv_rot = np.linalg.inv(rot)
        f_u = np.array([s.frac_coords for s in high_sym_structure.sites], dtype=np.float64)
        partner = [-1] * n_sites
        for i, s0 in enumerate(high_sym_structure.sites):
            f_img = f_u[i] @ rot + trans
            best_k, best_d = -1, 1.0e9
            for k, sk in enumerate(high_sym_structure.sites):
                if sk.element != s0.element:
                    continue
                dd = f_u[k] - f_img
                dd -= np.round(dd)
                dist = float(np.linalg.norm(dd @ c0))
                if dist < best_d:
                    best_k, best_d = k, dist
            if best_k < 0 or best_d > 0.15:
                raise ValueError(f"Parity symmetry partner not found for site {i} ({s0.element}); best_d={best_d:.4f} A.")
            partner[i] = best_k
        s_df = df_arr[partner] @ inv_rot
        df_odd = 0.5 * (df_arr - s_df)
        df_even = 0.5 * (df_arr + s_df)
    else:
        df_odd = df_arr.copy()
        df_even = np.zeros_like(df_arr)

    f_def = np.linalg.solve(c0, c1) - np.eye(3, dtype=np.float64)
    rms_odd = float(math.sqrt(np.mean(np.sum((df_odd @ c0) ** 2, axis=1))))
    rms_even = float(math.sqrt(np.mean(np.sum((df_even @ c0) ** 2, axis=1))))
    return LandauDistortionMode(
        reference_structure=high_sym_structure,
        df_primary_odd=df_odd,
        df_secondary_even=df_even,
        cell_strain_matrix=f_def,
        rms_odd_angstrom=rms_odd,
        rms_even_angstrom=rms_even,
    )


def build_landau_probe_structure(
    mode: LandauDistortionMode,
    q_amplitude: float,
    *,
    base_structure_at_pressure: CrystalStructure | None = None,
    wrap_fractional: bool = True,
) -> CrystalStructure:
    """
    Constructs a fixed-geometry probe structure along `mode` at dimensionless amplitude `q_amplitude`:
      `f(Q) = f_0 + Q * df_odd + Q^2 * df_even`,  `C(Q) = C_0 @ (I + Q^2 * F_def)`.
    """
    base = mode.reference_structure if base_structure_at_pressure is None else base_structure_at_pressure
    q = float(q_amplitude)
    c_base = np.asarray(base.lattice_vectors_angstrom, dtype=np.float64).reshape(3, 3)
    c_q = c_base @ (np.eye(3, dtype=np.float64) + (q * q) * mode.cell_strain_matrix)

    ref_sites = mode.reference_structure.sites
    if len(base.sites) != len(ref_sites):
        raise ValueError("base_structure_at_pressure site count does not match mode.reference_structure.")

    used: set[int] = set()
    new_sites: List[CrystalSite] = []
    for m, sb in enumerate(base.sites):
        fb = np.asarray(sb.frac_coords, dtype=np.float64).reshape(3)
        best_i, best_d = -1, 1.0e9
        for i, sr in enumerate(ref_sites):
            if i in used or sr.element != sb.element:
                continue
            dd = fb - np.asarray(sr.frac_coords, dtype=np.float64).reshape(3)
            dd -= np.round(dd)
            dist = float(np.linalg.norm(dd @ c_base))
            if dist < best_d:
                best_i, best_d = i, dist
        if best_i < 0 or best_d > 0.35:
            raise ValueError(f"Failed to match base site {m} ({sb.element}) to mode reference (best={best_d:.4f} A).")
        used.add(best_i)
        fq = fb + q * mode.df_primary_odd[best_i] + (q * q) * mode.df_secondary_even[best_i]
        if wrap_fractional:
            fq = fq % 1.0
        cart_q = fq @ c_q
        new_sites.append(
            CrystalSite(
                index=sb.index,
                label=sb.label,
                element=sb.element,
                frac_coords=(float(fq[0]), float(fq[1]), float(fq[2])),
                cart_coords_angstrom=(float(cart_q[0]), float(cart_q[1]), float(cart_q[2])),
                is_magnetic=sb.is_magnetic,
                spin_s=sb.spin_s,
                local_frame_so3=sb.local_frame_so3.copy(),
            )
        )
    return CrystalStructure(c_q, new_sites, formula=base.formula)


def fit_landau_soft_mode_pressure(
    pressure_probes_meV_per_atom: Mapping[float, Mapping[float, float]],
    *,
    relaxed_minimum_pressures: Sequence[float] = (),
    default_quartic_B_meV_per_atom: float | None = None,
    min_quartic_B_meV_per_atom: float = 1.0e-3,
) -> LandauSoftModeReport:
    r"""
    Fits quartic Landau soft-mode parameters `Delta H(P, Q) = 1/2 A(P) Q^2 + 1/4 B(P) Q^4`
    from fixed-geometry 1-shot SCF probes `{P_GPa: {Q: Delta_H_meV_per_atom}}` and determines
    the second-order critical pressure `P_c` where `A(P_c) = 0`.
    """
    if not pressure_probes_meV_per_atom:
        raise ValueError("pressure_probes_meV_per_atom must be non-empty.")

    relaxed_set = {round(float(p), 6) for p in relaxed_minimum_pressures}
    pressures = sorted(float(p) for p in pressure_probes_meV_per_atom.keys())
    ab_by_p: Dict[float, Tuple[float, float, str, bool, Optional[float]]] = {}
    b_known: Dict[float, float] = {}
    qmaps_by_p: Dict[float, Dict[float, float]] = {}
    warnings_list: List[str] = []

    # Pass 1: pressures with >= 2 positive Q probes or known Q=1 relaxed minimum
    for p in pressures:
        qmap = {float(q): float(v) for q, v in pressure_probes_meV_per_atom[p].items() if float(q) > 0.0}
        if not qmap:
            raise ValueError(f"Pressure P={p} GPa has no positive probe amplitudes Q > 0.")
        qmaps_by_p[p] = qmap
        if round(p, 6) in relaxed_set and len(qmap) == 1:
            q_ref, dh_ref = next(iter(qmap.items()))
            if dh_ref < 0.0:
                b_val = -4.0 * dh_ref / (q_ref ** 4)
                a_val = -b_val * (q_ref ** 2)
                ab_by_p[p] = (a_val, b_val, "relaxed_minimum", False, None)
                b_known[p] = b_val
            else:
                # Collapsed relaxation only indicates A >= 0; do not invent A=0 or spread B=4 to neighbors
                b_assumed = default_quartic_B_meV_per_atom is None
                b_val = float(default_quartic_B_meV_per_atom) if default_quartic_B_meV_per_atom is not None else 4.0
                ab_by_p[p] = (0.0, b_val, "collapsed_high_symmetry", b_assumed, None)
        elif len(qmap) >= 2:
            qs = sorted(qmap.keys())
            q_arr = np.array(qs, dtype=np.float64)
            dh_arr = np.array([qmap[q] for q in qs], dtype=np.float64)
            # Direct OLS on Delta H(Q) = 0.5*A*Q^2 + 0.25*B*Q^4 avoids 1/Q^2 noise amplification
            # and yields an unbiased standard error for B when len(qs) >= 3.
            x_mat = np.column_stack([0.5 * (q_arr ** 2), 0.25 * (q_arr ** 4)])
            coeffs, _res, _rank, _sv = np.linalg.lstsq(x_mat, dh_arr, rcond=None)
            a_val = float(coeffs[0])
            b_val = float(coeffs[1])
            se_b: Optional[float] = None
            if len(qs) >= 3:
                resid = dh_arr - x_mat @ coeffs
                rss = float(np.dot(resid, resid))
                dof = len(qs) - 2
                xtx = x_mat.T @ x_mat
                try:
                    cov_b = (rss / float(dof)) * float(np.linalg.inv(xtx)[1, 1])
                    se_b = math.sqrt(max(0.0, cov_b))
                except np.linalg.LinAlgError:
                    se_b = None
            ab_by_p[p] = (a_val, b_val, "landau_multi_probe", False, se_b)
            b_known[p] = b_val

    # Pass 2: single-probe pressures (borrows B from nearest fitted pressure or falls back to assumed B=4.0)
    assumed_b_pressures: List[float] = []
    for p in pressures:
        if p in ab_by_p:
            continue
        qmap = qmaps_by_p[p]
        q1, dh1 = next(iter(qmap.items()))
        b_assumed = False
        meth = "landau_single_probe"
        if default_quartic_B_meV_per_atom is not None:
            b_val = float(default_quartic_B_meV_per_atom)
        elif b_known:
            p_near = min(b_known.keys(), key=lambda pk: abs(pk - p))
            b_val = b_known[p_near]
        else:
            b_val = 4.0
            b_assumed = True
            meth = "landau_single_probe_assumed_B"
            assumed_b_pressures.append(p)
        a_val = float(2.0 * dh1 / (q1 * q1) - 0.5 * b_val * (q1 * q1))
        ab_by_p[p] = (a_val, b_val, meth, b_assumed, None)

    if assumed_b_pressures:
        warnings_list.append(
            f"Single-probe Landau fit assumed quartic B = 4.0 meV/atom at P={assumed_b_pressures} GPa; "
            "provide >= 2 Q probes or default_quartic_B_meV_per_atom for an unconstrained fit."
        )

    points: List[LandauPressurePoint] = []
    for p in pressures:
        a_val, b_val, meth, b_assumed, se_b = ab_by_p[p]
        qmap = qmaps_by_p[p]
        nonzero_probes = sorted((abs(float(q)), float(v)) for q, v in qmap.items() if abs(float(q)) > 1.0e-12)
        all_uphill_monotone = bool(
            a_val > 0.0
            and nonzero_probes
            and all(v >= -1.0e-9 for _, v in nonzero_probes)
            and all(nonzero_probes[i + 1][1] >= nonzero_probes[i][1] - 1.0e-9 for i in range(len(nonzero_probes) - 1))
        )
        # Require B to be negative beyond its fit uncertainty (2.5 sigma) before calling first-order
        # when >= 3 probes allow an uncertainty estimate; with <= 2 probes, warn that fit uncertainty
        # cannot be estimated whenever B <= 0.
        if se_b is not None:
            b_sig_neg = bool(b_val < -2.5 * se_b) if se_b > 0.0 else bool(b_val < 0.0)
        else:
            b_sig_neg = bool(b_val <= 0.0)
            if b_val <= 0.0 and len(nonzero_probes) <= 2:
                warnings_list.append(
                    f"Only {len(nonzero_probes)} probe amplitude(s) at P={p} GPa: fit uncertainty on "
                    f"quartic B = {b_val:.3f} meV/atom cannot be estimated (provide >= 3 probes to distinguish "
                    "a genuine first-order transition from noise)."
                )
        # Only flag first-order (B significantly < 0) when A <= 0 or probes actually show a non-monotonic / negative turnover;
        # small-Q DFT noise on a strictly uphill stable mode (A > 0) must keep Q_eq = 0.0.
        is_first_ord = bool(b_sig_neg and not all_uphill_monotone)
        if is_first_ord:
            warnings_list.append(
                f"Fitted quartic coefficient B = {b_val:.3f} <= 0 meV/atom at P={p} GPa indicates a "
                "first-order transition (quartic truncation is unbounded below without sextic C Q^6 > 0)."
            )
            q_eq = float("nan")
            dh_min = float("nan")
            is_hs = not (a_val < 0.0 or any(v < 0.0 for v in qmap.values()))
        elif a_val < 0.0:
            q_max_p = max(q for q, _ in nonzero_probes) if nonzero_probes else 0.0
            if b_val <= 0.0:
                warnings_list.append(
                    f"Fitted quartic coefficient B = {b_val:.3f} <= 0 meV/atom at P={p} GPa is not resolved "
                    "as positive; equilibrium amplitude Q_eq is undetermined (probe larger displacement amplitudes)."
                )
                q_eq = float("nan")
                dh_min = float("nan")
                is_hs = False
            else:
                q_eq = math.sqrt(-a_val / b_val)
                dh_min = 0.5 * a_val * (q_eq * q_eq) + 0.25 * b_val * (q_eq ** 4)
                is_hs = False
                if q_max_p > 0.0 and q_eq > 3.0 * q_max_p:
                    warnings_list.append(
                        f"Extrapolated equilibrium amplitude Q_eq = {q_eq:.3g} at P={p} GPa exceeds 3x the "
                        f"largest sampled amplitude Q_max = {q_max_p:.3g} (quartic coefficient B = {b_val:.3f} "
                        "meV/atom is poorly resolved; probe larger displacement amplitudes)."
                    )
        else:
            if b_sig_neg:
                q_max_p = max(q for q, _ in nonzero_probes) if nonzero_probes else 0.0
                warnings_list.append(
                    f"Fitted quartic coefficient B = {b_val:.3f} < 0 meV/atom at P={p} GPa makes the "
                    f"quartic Landau expansion unbounded below outside [0, Q_max={q_max_p:.3g}]; "
                    "a first-order transition may occur at larger amplitude Q (probe larger Q or include C Q^6)."
                )
            q_eq = 0.0
            dh_min = 0.0
            is_hs = True
        points.append(
            LandauPressurePoint(
                pressure_GPa=p,
                landau_A_meV_per_atom=a_val,
                landau_B_meV_per_atom=b_val,
                equilibrium_Q=q_eq,
                delta_enthalpy_min_meV_per_atom=dh_min,
                is_high_symmetry=is_hs,
                method=meth,
                quartic_B_assumed=b_assumed,
                is_first_order=is_first_ord,
            )
        )

    # Locate A(P_c) = 0 sign change in EITHER direction across fitted (non-collapsed) points
    fitted_pts = [pt for pt in points if pt.method != "collapsed_high_symmetry"]
    pc_est: Optional[float] = None
    extrapolated = False
    for r0, r1 in zip(fitted_pts[:-1], fitted_pts[1:]):
        a0, a1 = r0.landau_A_meV_per_atom, r1.landau_A_meV_per_atom
        if (a0 < 0.0 <= a1) or (a0 > 0.0 >= a1):
            frac = (-a0) / (a1 - a0) if abs(a1 - a0) > 1.0e-12 else 0.5
            pc_est = float(r0.pressure_GPa + max(0.0, min(1.0, frac)) * (r1.pressure_GPa - r0.pressure_GPa))
            break

    # If a collapsed relaxation borders two A < 0 points (either stiffening at high P or softening from low P),
    # extrapolate linearly into that bracket.
    if pc_est is None and len(fitted_pts) >= 2:
        collapsed_pts = [pt for pt in points if pt.method == "collapsed_high_symmetry"]
        if collapsed_pts and fitted_pts[-1].landau_A_meV_per_atom < 0.0:
            r0, r1 = fitted_pts[-2], fitted_pts[-1]
            dp = r1.pressure_GPa - r0.pressure_GPa
            slope_a = (r1.landau_A_meV_per_atom - r0.landau_A_meV_per_atom) / max(1.0e-12, dp)
            p_next_col = min((pt.pressure_GPa for pt in collapsed_pts if pt.pressure_GPa > r1.pressure_GPa), default=None)
            if slope_a > 1.0e-9 and p_next_col is not None:
                p_cand = float(r1.pressure_GPa - r1.landau_A_meV_per_atom / slope_a)
                if r1.pressure_GPa <= p_cand <= p_next_col:
                    pc_est = p_cand
                    extrapolated = True
        if pc_est is None and collapsed_pts and fitted_pts[0].landau_A_meV_per_atom < 0.0:
            r0, r1 = fitted_pts[0], fitted_pts[1]
            dp = r1.pressure_GPa - r0.pressure_GPa
            slope_a = (r1.landau_A_meV_per_atom - r0.landau_A_meV_per_atom) / max(1.0e-12, dp)
            p_prev_col = max((pt.pressure_GPa for pt in collapsed_pts if pt.pressure_GPa < r0.pressure_GPa), default=None)
            if slope_a < -1.0e-9 and p_prev_col is not None:
                p_cand = float(r0.pressure_GPa - r0.landau_A_meV_per_atom / slope_a)
                if p_prev_col <= p_cand <= r0.pressure_GPa:
                    pc_est = p_cand
                    extrapolated = True

    if pc_est is None:
        warnings_list.append(
            f"Landau quadratic coefficient A(P) did not change sign within the sampled pressure range "
            f"[{pressures[0]:g}, {pressures[-1]:g}] GPa; critical_pressure_GPa set to None (no unbracketed extrapolation)."
        )

    return LandauSoftModeReport(
        critical_pressure_GPa=pc_est,
        extrapolated=extrapolated,
        points=points,
        warnings=tuple(warnings_list),
    )


__all__ = [
    "EV_PER_GPA_ANGSTROM3",
    "RY_TO_EV",
    "BOHR_TO_ANGSTROM",
    "KB_EV_PER_K",
    "PhaseThermodynamicEntry",
    "PhaseHullPoint",
    "ConvexHullStabilityReport",
    "PressureTransitionPoint",
    "PressureHullScanResult",
    "ReactionThermodynamicsReport",
    "DiluteSolubilityReport",
    "LandauDistortionMode",
    "LandauPressurePoint",
    "LandauSoftModeReport",
    "birch_murnaghan_energy_and_pressure",
    "solve_birch_murnaghan_volume",
    "fit_birch_murnaghan_from_pressure_points",
    "fit_birch_murnaghan_eos",
    "compute_convex_hull_stability",
    "scan_convex_hull_pressure",
    "balance_reaction_stoichiometry",
    "evaluate_reaction_thermodynamics",
    "estimate_dilute_substitution_solubility",
    "phase_entry_from_qe_pw_output",
    "extract_landau_distortion_mode",
    "build_landau_probe_structure",
    "fit_landau_soft_mode_pressure",
]
