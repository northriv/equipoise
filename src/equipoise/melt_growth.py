# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
General CALPHAD solid-liquid / flux equilibrium, primary crystallization field,
peritectic decomposition, Scheil-Gulliver solidification path, 1D Markov layer-stacking
intergrowth, and Wulff / 2D step-nucleation morphology engine in pure Python + NumPy
(zero `scipy`, `pymatgen`, or `pycalphad` runtime dependencies).

Capabilities:
  1. `CalphadLiquidModel` (`LiquidEndmemberSpec`, `RedlichKisterBinaryTerm`,
     `OpenReservoirSpec`): evaluates exact subregular Redlich-Kister liquid free energies
     and analytical Euler partial molar chemical potentials satisfying the Gibbs-Duhem
     identity to machine precision, coupled to arbitrary open gas reservoirs.
  2. `compute_liquidus_and_primary_phase`, `map_primary_crystallization_field`, and
     `scan_peritectic_decomposition`: solves multi-phase liquidus temperatures, primary
     crystallization windows, pseudo-ternary primary phase fields, and gas-pressure-dependent
     peritectic / incongruent melting boundaries.
  3. `SublatticeSolidSolutionModel`, `solve_equilibrium_crystal_partitioning`,
     `solve_inverse_melt_feed_for_target_crystal`, and
     `simulate_scheil_gulliver_crystallization`: computes melt-crystal partition coefficients,
     inverts the flux / buffer feed required to nucleate a target solid-solution stoichiometry,
     and integrates Scheil-Gulliver composition drift along cooling.
  4. `LayerStackingMarkovModel`, `evaluate_stacking_intergrowth_markov`, and
     `evaluate_wulff_plate_and_2d_nucleation`: computes exact 1D transfer-matrix layer-stacking
     conditional probabilities, alternating-order fidelity, parasitic intergrowth fractions,
     Wulff crystal aspect ratios, and 2D terrace nucleation barriers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .phase_stability import KB_EV_PER_K


@dataclass(frozen=True)
class LiquidEndmemberSpec:
    """
    Pure liquid endmember anchored to its reference solid free energy at `melting_point_K`:

        G_liq^0(T) = G_solid_ref(T) + dH_fus * (1 - T / T_m)
                     + dCp * ((T - T_m) - T * ln(T / T_m)).
    """

    name: str
    composition: Dict[str, float]
    melting_point_K: float
    enthalpy_of_fusion_eV_per_fu: float
    reference_solid_energy_eV_per_fu: float = 0.0
    reference_solid_entropy_eV_per_fu_K: float = 0.0
    delta_cp_eV_per_fu_K: float = 0.0
    reference_solid_gibbs_fn: Optional[Callable[[float], float]] = None

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("LiquidEndmemberSpec.name must be non-empty.")
        if not self.composition or any(float(v) <= 0.0 for v in self.composition.values()):
            raise ValueError(f"LiquidEndmemberSpec {self.name!r} requires positive composition counts.")
        if not math.isfinite(float(self.melting_point_K)) or float(self.melting_point_K) <= 0.0:
            raise ValueError(f"melting_point_K must be positive finite for {self.name!r}.")
        if not math.isfinite(float(self.enthalpy_of_fusion_eV_per_fu)) or float(self.enthalpy_of_fusion_eV_per_fu) < 0.0:
            raise ValueError(f"enthalpy_of_fusion_eV_per_fu must be non-negative finite for {self.name!r}.")

    def reference_solid_gibbs_eV(self, temperature_K: float) -> float:
        t_k = float(temperature_K)
        if self.reference_solid_gibbs_fn is not None:
            return float(self.reference_solid_gibbs_fn(t_k))
        return float(self.reference_solid_energy_eV_per_fu) - t_k * float(self.reference_solid_entropy_eV_per_fu_K)

    def pure_liquid_gibbs_eV(self, temperature_K: float) -> float:
        t_k = float(temperature_K)
        if not math.isfinite(t_k) or t_k <= 0.0:
            raise ValueError(f"temperature_K must be positive finite, got {temperature_K!r}.")
        tm = float(self.melting_point_K)
        dh = float(self.enthalpy_of_fusion_eV_per_fu)
        dcp = float(self.delta_cp_eV_per_fu_K)
        g_ref = self.reference_solid_gibbs_eV(t_k)
        g_fus = dh * (1.0 - t_k / tm)
        g_cp = dcp * ((t_k - tm) - t_k * math.log(t_k / tm)) if abs(dcp) > 0.0 else 0.0
        return float(g_ref + g_fus + g_cp)


@dataclass(frozen=True)
class RedlichKisterBinaryTerm:
    """
    Subregular Redlich-Kister binary liquid interaction between `component_a` and `component_b`:

        g_ab^ex(X, T) = X_a * X_b * [(l0_eV + dl0_dT_eV_per_K * T) + l1_eV * (X_a - X_b)].
    """

    component_a: str
    component_b: str
    l0_eV: float
    l1_eV: float = 0.0
    dl0_dT_eV_per_K: float = 0.0

    def __post_init__(self) -> None:
        if self.component_a == self.component_b:
            raise ValueError(f"RedlichKisterBinaryTerm requires distinct components, got {self.component_a!r}.")
        for val in (self.l0_eV, self.l1_eV, self.dl0_dT_eV_per_K):
            if not math.isfinite(float(val)):
                raise ValueError("RedlichKisterBinaryTerm parameters must be finite.")


@dataclass(frozen=True)
class OpenReservoirSpec:
    """
    Open gas or chemical reservoir species with fixed or temperature-dependent chemical potential
    `mu_res(T)` [eV / reservoir formula unit], e.g. `O` (`{"O": 1.0}`) or `CO2` (`{"C": 1.0, "O": 2.0}`).
    """

    name: str
    composition: Dict[str, float]
    chemical_potential_eV: float = 0.0
    chemical_potential_fn: Optional[Callable[[float], float]] = None

    def mu_eV(self, temperature_K: float) -> float:
        if self.chemical_potential_fn is not None:
            return float(self.chemical_potential_fn(float(temperature_K)))
        return float(self.chemical_potential_eV)


@dataclass(frozen=True)
class SolidPhaseSpec:
    """Competing crystalline solid phase for solid-liquid equilibrium and liquidus calculations."""

    name: str
    composition: Dict[str, float]
    energy_eV_per_fu: float = 0.0
    entropy_eV_per_fu_K: float = 0.0
    gibbs_fn: Optional[Callable[[float], float]] = None
    is_target: bool = False

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("SolidPhaseSpec.name must be non-empty.")
        if not self.composition or any(float(v) <= 0.0 for v in self.composition.values()):
            raise ValueError(f"SolidPhaseSpec {self.name!r} requires positive composition counts.")

    @property
    def atoms_per_fu(self) -> float:
        return float(sum(float(v) for v in self.composition.values()))

    def gibbs_eV_per_fu(self, temperature_K: float) -> float:
        t_k = float(temperature_K)
        if self.gibbs_fn is not None:
            return float(self.gibbs_fn(t_k))
        return float(self.energy_eV_per_fu) - t_k * float(self.entropy_eV_per_fu_K)


class CalphadLiquidModel:
    """
    Multi-component subregular Redlich-Kister liquid solution model with exact Euler partial
    molar chemical potentials and automated element-balanced reaction projection onto liquid
    endmembers + open gas reservoirs.
    """

    def __init__(
        self,
        endmembers: Sequence[LiquidEndmemberSpec],
        binary_terms: Sequence[RedlichKisterBinaryTerm] = (),
        open_reservoirs: Sequence[OpenReservoirSpec] = (),
    ) -> None:
        if not endmembers:
            raise ValueError("CalphadLiquidModel requires at least one LiquidEndmemberSpec.")
        names = [e.name for e in endmembers]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate liquid endmember names: {names!r}.")
        res_names = [r.name for r in open_reservoirs]
        if len(set(res_names)) != len(res_names):
            raise ValueError(f"Duplicate open reservoir names: {res_names!r}.")

        self.endmembers: Tuple[LiquidEndmemberSpec, ...] = tuple(endmembers)
        self.component_names: Tuple[str, ...] = tuple(names)
        self._comp_idx: Dict[str, int] = {nm: i for i, nm in enumerate(self.component_names)}
        self.open_reservoirs: Tuple[OpenReservoirSpec, ...] = tuple(open_reservoirs)

        for term in binary_terms:
            if term.component_a not in self._comp_idx or term.component_b not in self._comp_idx:
                raise ValueError(
                    f"RedlichKisterBinaryTerm ({term.component_a!r}, {term.component_b!r}) references "
                    f"unknown liquid component; available: {self.component_names}."
                )
        self.binary_terms: Tuple[RedlichKisterBinaryTerm, ...] = tuple(binary_terms)

        all_els = sorted(
            {el for e in self.endmembers for el in e.composition}
            | {el for r in self.open_reservoirs for el in r.composition}
        )
        self.elements: Tuple[str, ...] = tuple(all_els)
        self._el_idx: Dict[str, int] = {el: i for i, el in enumerate(self.elements)}

        n_el = len(self.elements)
        n_m = len(self.endmembers)
        n_r = len(self.open_reservoirs)
        basis = np.zeros((n_el, n_m + n_r), dtype=np.float64)
        for j, em in enumerate(self.endmembers):
            for el, cnt in em.composition.items():
                basis[self._el_idx[el], j] = float(cnt)
        for k, rv in enumerate(self.open_reservoirs):
            for el, cnt in rv.composition.items():
                basis[self._el_idx[el], n_m + k] = float(cnt)
        self._basis_matrix = basis
        self._stoich_cache: Dict[Tuple[Tuple[str, float], ...], Tuple[np.ndarray, np.ndarray]] = {}

    def normalize_fractions(
        self,
        mole_fractions: Mapping[str, float] | Sequence[float],
        *,
        min_clip: float = 1.0e-15,
    ) -> np.ndarray:
        n_m = len(self.endmembers)
        if isinstance(mole_fractions, Mapping):
            x = np.array([float(mole_fractions.get(nm, 0.0)) for nm in self.component_names], dtype=np.float64)
        else:
            x = np.asarray(mole_fractions, dtype=np.float64).reshape(-1)
            if x.size != n_m:
                raise ValueError(f"Expected {n_m} liquid mole fractions, got {x.size}.")
        if np.any(~np.isfinite(x)) or np.any(x < -1.0e-12):
            raise ValueError(f"Liquid mole fractions must be non-negative finite, got {x.tolist()}.")
        x = np.maximum(0.0, x)
        s = float(np.sum(x))
        if s <= 0.0:
            raise ValueError("Sum of liquid mole fractions must be strictly positive.")
        x = x / s
        if min_clip > 0.0:
            x = np.maximum(float(min_clip), x)
            x = x / float(np.sum(x))
        return x

    def excess_gibbs_and_potentials_eV(
        self,
        x_vec: np.ndarray,
        temperature_K: float,
    ) -> Tuple[float, np.ndarray]:
        """
        Evaluate molar excess Gibbs free energy `G^ex(X, T)` and partial molar excess chemical
        potentials `mu_m^ex(X, T)` satisfying `sum_m X_m mu_m^ex == G^ex` identically.
        """
        n_m = len(self.endmembers)
        t_k = float(temperature_K)
        g_ex = 0.0
        dg_dx = np.zeros(n_m, dtype=np.float64)
        for term in self.binary_terms:
            ia = self._comp_idx[term.component_a]
            ib = self._comp_idx[term.component_b]
            xa = float(x_vec[ia])
            xb = float(x_vec[ib])
            l0 = float(term.l0_eV) + float(term.dl0_dT_eV_per_K) * t_k
            l1 = float(term.l1_eV)
            g_ex += xa * xb * (l0 + l1 * (xa - xb))
            dg_dx[ia] += xb * l0 + xb * l1 * (2.0 * xa - xb)
            dg_dx[ib] += xa * l0 + xa * l1 * (xa - 2.0 * xb)
        x_dot_dg = float(np.dot(x_vec, dg_dx))
        mu_ex = g_ex + dg_dx - x_dot_dg
        return float(g_ex), mu_ex

    def gibbs_eV_per_mol(
        self,
        mole_fractions: Mapping[str, float] | Sequence[float],
        temperature_K: float,
    ) -> float:
        t_k = float(temperature_K)
        x = self.normalize_fractions(mole_fractions, min_clip=0.0)
        g0 = np.array([em.pure_liquid_gibbs_eV(t_k) for em in self.endmembers], dtype=np.float64)
        kbt = KB_EV_PER_K * t_k
        s_id = 0.0
        for xi in x:
            if xi > 0.0:
                s_id += float(xi) * math.log(float(xi))
        g_ex, _ = self.excess_gibbs_and_potentials_eV(x, t_k)
        return float(np.dot(x, g0) + kbt * s_id + g_ex)

    def chemical_potentials_eV(
        self,
        mole_fractions: Mapping[str, float] | Sequence[float],
        temperature_K: float,
        *,
        min_clip: float = 1.0e-15,
    ) -> Dict[str, float]:
        t_k = float(temperature_K)
        x = self.normalize_fractions(mole_fractions, min_clip=min_clip)
        g0 = np.array([em.pure_liquid_gibbs_eV(t_k) for em in self.endmembers], dtype=np.float64)
        kbt = KB_EV_PER_K * t_k
        _, mu_ex = self.excess_gibbs_and_potentials_eV(x, t_k)
        mu = g0 + kbt * np.log(x) + mu_ex
        return {nm: float(mu[i]) for i, nm in enumerate(self.component_names)}

    def project_phase_stoichiometry(
        self,
        composition: Mapping[str, float],
        *,
        tol: float = 1.0e-8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solve exact stoichiometric coefficients `(nu_liquid, eta_open)` such that:
            sum_m nu_m * comp(endmember_m) + sum_r eta_r * comp(open_r) == composition.
        """
        key = tuple(sorted((str(k), round(float(v), 12)) for k, v in composition.items() if float(v) != 0.0))
        cached = self._stoich_cache.get(key)
        if cached is not None:
            return cached

        unknown_els = sorted(set(composition.keys()) - set(self._el_idx.keys()))
        if unknown_els:
            raise ValueError(
                f"Solid composition {dict(composition)} contains elements {unknown_els} absent from "
                f"liquid endmembers and open reservoirs ({self.elements})."
            )
        target = np.zeros(len(self.elements), dtype=np.float64)
        for el, cnt in composition.items():
            target[self._el_idx[el]] = float(cnt)

        # Restrict to active columns whose elements are subset of (target elements | open reservoir elements)
        coeff, _, rank, svals = np.linalg.lstsq(self._basis_matrix, target, rcond=1.0e-12)
        res = float(np.max(np.abs(self._basis_matrix @ coeff - target)))
        if res > float(tol):
            raise ValueError(
                f"Cannot balance solid composition {dict(composition)} from liquid components "
                f"{self.component_names} + open reservoirs {[r.name for r in self.open_reservoirs]} "
                f"(residual={res:.3e})."
            )
        if rank < self._basis_matrix.shape[1]:
            # Verify uniqueness of the solution by checking nullspace overlap with active support
            _u, s_full, vt = np.linalg.svd(self._basis_matrix, full_matrices=True)
            s_max = float(s_full[0]) if s_full.size else 1.0
            r_svd = int(np.sum(s_full > 1.0e-11 * max(1.0, s_max)))
            if r_svd < self._basis_matrix.shape[1]:
                raise ValueError(
                    "Liquid endmembers + open reservoirs are stoichiometrically redundant "
                    f"(rank={r_svd} < columns={self._basis_matrix.shape[1]}); remove redundant species."
                )

        n_m = len(self.endmembers)
        nu_liq = coeff[:n_m].copy()
        eta_open = coeff[n_m:].copy()
        self._stoich_cache[key] = (nu_liq, eta_open)
        return nu_liq, eta_open

    def precipitation_driving_force_eV_per_fu(
        self,
        solid: SolidPhaseSpec,
        mole_fractions: Mapping[str, float] | Sequence[float],
        temperature_K: float,
        *,
        open_potential_overrides_eV: Optional[Mapping[str, float]] = None,
    ) -> float:
        """
        Evaluate `Delta G_precip(solid) = G_solid(T) - sum_m nu_m mu_m^liq(X, T) - sum_r eta_r mu_r^open(T)`.
        Negative `Delta G_precip` means the solid is supersaturated and precipitates from the melt.
        """
        t_k = float(temperature_K)
        nu_liq, eta_open = self.project_phase_stoichiometry(solid.composition)
        # If any required liquid component (nu_m > 0) has strictly zero concentration in the melt,
        # mu_m -> -inf so solid cannot precipitate (`Delta G_precip = +inf`).
        x_raw = self.normalize_fractions(mole_fractions, min_clip=0.0)
        for m_idx, nu_m in enumerate(nu_liq):
            if nu_m > 1.0e-12 and x_raw[m_idx] <= 1.0e-15:
                return math.inf

        mu_map = self.chemical_potentials_eV(x_raw, t_k, min_clip=1.0e-15)
        mu_vec = np.array([mu_map[nm] for nm in self.component_names], dtype=np.float64)
        mu_open = np.array(
            [
                float(open_potential_overrides_eV[r.name])
                if (open_potential_overrides_eV is not None and r.name in open_potential_overrides_eV)
                else r.mu_eV(t_k)
                for r in self.open_reservoirs
            ],
            dtype=np.float64,
        )
        g_sol = solid.gibbs_eV_per_fu(t_k)
        dg = g_sol - float(np.dot(nu_liq, mu_vec)) - (float(np.dot(eta_open, mu_open)) if eta_open.size else 0.0)
        return float(dg)


@dataclass(frozen=True)
class LiquidusPointResult:
    """Liquidus and primary crystallization phase result for one melt composition."""

    liquid_mole_fractions: Dict[str, float]
    primary_phase: Optional[str]
    liquidus_temperature_K: Optional[float]
    secondary_phase: Optional[str]
    secondary_temperature_K: Optional[float]
    primary_window_K: float
    phase_liquidus_temperatures_K: Dict[str, Optional[float]]


def solve_phase_liquidus_temperature(
    liquid_model: CalphadLiquidModel,
    solid: SolidPhaseSpec,
    mole_fractions: Mapping[str, float] | Sequence[float],
    *,
    t_min_K: float = 500.0,
    t_max_K: float = 3000.0,
    n_scan: int = 80,
    auto_expand_t_max: bool = True,
    open_potential_fn: Optional[Callable[[float], Mapping[str, float]]] = None,
) -> Optional[float]:
    """
    Find the highest temperature `T_liq >= t_min_K` where `Delta G_precip(solid) == 0`
    (transitioning from undersaturated `> 0` at high T to supersaturated `<= 0` below `T_liq`).
    """
    t_lo = float(t_min_K)
    t_hi = float(t_max_K)
    if t_hi <= t_lo or t_lo <= 0.0:
        raise ValueError(f"Invalid temperature bracket [{t_lo}, {t_hi}] K.")

    def _f(tk: float) -> float:
        ov = open_potential_fn(tk) if open_potential_fn is not None else None
        return liquid_model.precipitation_driving_force_eV_per_fu(
            solid, mole_fractions, tk, open_potential_overrides_eV=ov
        )

    f_hi = _f(t_hi)
    if not math.isfinite(f_hi):
        return None
    if f_hi <= 0.0 and auto_expand_t_max:
        for _ in range(8):
            cand_hi = t_hi * 1.5
            f_cand = _f(cand_hi)
            if not math.isfinite(f_cand):
                break
            t_hi = cand_hi
            f_hi = f_cand
            if f_hi > 0.0:
                break

    grid = np.linspace(t_hi, t_lo, max(8, int(n_scan)))
    f_prev = _f(float(grid[0]))
    if not math.isfinite(f_prev):
        return None
    if f_prev <= 0.0:
        return float(grid[0])

    for k in range(1, grid.size):
        tk = float(grid[k])
        fk = _f(tk)
        if not math.isfinite(fk):
            return None
        if fk <= 0.0:
            a_t, b_t = tk, float(grid[k - 1])  # f(a_t) <= 0 < f(b_t)
            for _ in range(48):
                mid = 0.5 * (a_t + b_t)
                fm = _f(mid)
                if abs(fm) <= 1.0e-11:
                    return float(mid)
                if fm <= 0.0:
                    a_t = mid
                else:
                    b_t = mid
            return float(0.5 * (a_t + b_t))
    return None


def compute_liquidus_and_primary_phase(
    liquid_model: CalphadLiquidModel,
    solids: Sequence[SolidPhaseSpec],
    mole_fractions: Mapping[str, float] | Sequence[float],
    *,
    t_min_K: float = 500.0,
    t_max_K: float = 3000.0,
    n_scan: int = 80,
    open_potential_fn: Optional[Callable[[float], Mapping[str, float]]] = None,
) -> LiquidusPointResult:
    """
    Evaluate liquidus temperatures across all competing `solids` for a given melt composition,
    identifying the primary crystallizing phase, secondary competitor, and single-phase window `Delta T`.
    """
    if not solids:
        raise ValueError("solids must be non-empty.")
    x_norm = liquid_model.normalize_fractions(mole_fractions, min_clip=0.0)
    x_dict = {nm: float(x_norm[i]) for i, nm in enumerate(liquid_model.component_names)}

    t_map: Dict[str, Optional[float]] = {}
    valid: List[Tuple[float, str]] = []
    for sol in solids:
        tl = solve_phase_liquidus_temperature(
            liquid_model,
            sol,
            x_norm,
            t_min_K=t_min_K,
            t_max_K=t_max_K,
            n_scan=n_scan,
            open_potential_fn=open_potential_fn,
        )
        t_map[sol.name] = tl
        if tl is not None:
            valid.append((tl, sol.name))

    valid.sort(key=lambda item: item[0], reverse=True)
    if not valid:
        return LiquidusPointResult(
            liquid_mole_fractions=x_dict,
            primary_phase=None,
            liquidus_temperature_K=None,
            secondary_phase=None,
            secondary_temperature_K=None,
            primary_window_K=0.0,
            phase_liquidus_temperatures_K=t_map,
        )

    t_prim, nm_prim = valid[0]
    if len(valid) >= 2:
        t_sec, nm_sec = valid[1]
        win = float(t_prim - t_sec)
    else:
        t_sec, nm_sec = None, None
        win = float(t_prim - float(t_min_K))

    return LiquidusPointResult(
        liquid_mole_fractions=x_dict,
        primary_phase=nm_prim,
        liquidus_temperature_K=float(t_prim),
        secondary_phase=nm_sec,
        secondary_temperature_K=(float(t_sec) if t_sec is not None else None),
        primary_window_K=win,
        phase_liquidus_temperatures_K=t_map,
    )


@dataclass(frozen=True)
class PrimaryCrystallizationMapResult:
    """Grid evaluation of primary crystallization fields across melt compositions."""

    points: Tuple[LiquidusPointResult, ...]
    target_phase: Optional[str]
    target_primary_fraction: float
    max_target_window_K: float
    optimal_target_point: Optional[LiquidusPointResult]


def map_primary_crystallization_field(
    liquid_model: CalphadLiquidModel,
    solids: Sequence[SolidPhaseSpec],
    melt_compositions: Sequence[Mapping[str, float] | Sequence[float]],
    *,
    target_phase: Optional[str] = None,
    t_min_K: float = 500.0,
    t_max_K: float = 3000.0,
    n_scan: int = 80,
    open_potential_fn: Optional[Callable[[float], Mapping[str, float]]] = None,
) -> PrimaryCrystallizationMapResult:
    """
    Map primary crystallizing phases and liquidus temperatures across `melt_compositions`,
    reporting the primary-field coverage and widest single-phase window for `target_phase`.
    """
    if not melt_compositions:
        raise ValueError("melt_compositions must be non-empty.")
    tgt = target_phase
    if tgt is None:
        for s in solids:
            if s.is_target:
                tgt = s.name
                break

    pts: List[LiquidusPointResult] = []
    best_pt: Optional[LiquidusPointResult] = None
    max_win = 0.0
    n_hit = 0
    for comp in melt_compositions:
        pt = compute_liquidus_and_primary_phase(
            liquid_model,
            solids,
            comp,
            t_min_K=t_min_K,
            t_max_K=t_max_K,
            n_scan=n_scan,
            open_potential_fn=open_potential_fn,
        )
        pts.append(pt)
        if tgt is not None and pt.primary_phase == tgt:
            n_hit += 1
            if pt.primary_window_K > max_win or best_pt is None:
                max_win = pt.primary_window_K
                best_pt = pt

    frac = float(n_hit) / float(len(pts)) if tgt is not None else 0.0
    return PrimaryCrystallizationMapResult(
        points=tuple(pts),
        target_phase=tgt,
        target_primary_fraction=frac,
        max_target_window_K=max_win,
        optimal_target_point=best_pt,
    )


@dataclass(frozen=True)
class PeritecticPointResult:
    """Peritectic stability and self-flux primary growth window at one gas control parameter."""

    control_value: float
    peritectic_temperature_K: Optional[float]
    has_primary_liquidus_window: bool
    optimal_melt_fractions: Optional[Dict[str, float]]
    liquidus_temperature_K: Optional[float]
    max_primary_window_K: float
    limiting_competitor: Optional[str]


def scan_peritectic_liquidus_by_control(
    liquid_model: CalphadLiquidModel,
    solids: Sequence[SolidPhaseSpec],
    target_phase: str,
    melt_path_compositions: Sequence[Mapping[str, float] | Sequence[float]],
    control_values: Sequence[float],
    open_potential_for_control_fn: Callable[[float, float], Mapping[str, float]],
    *,
    t_min_K: float = 700.0,
    t_max_K: float = 2600.0,
    n_scan: int = 80,
) -> Tuple[PeritecticPointResult, ...]:
    """
    Scan an external control variable (such as `p_O2` [bar]) along a self-flux melt composition
    path (e.g. varying excess solvent fraction) to find:
      - whether `target_phase` opens a primary crystallization window on the liquidus,
      - the peritectic upper temperature `T_peritectic` (maximum temperature at which `target_phase`
        can crystallize as the primary solid before decomposing into a refractory competitor),
      - and the optimal traveling-solvent composition maximizing the single-phase growth window.
    """
    out: List[PeritecticPointResult] = []
    for c_val in control_values:
        cf = float(c_val)
        map_res = map_primary_crystallization_field(
            liquid_model,
            solids,
            melt_path_compositions,
            target_phase=target_phase,
            t_min_K=t_min_K,
            t_max_K=t_max_K,
            n_scan=n_scan,
            open_potential_fn=lambda tk, _c=cf: open_potential_for_control_fn(_c, tk),
        )
        t_peri: Optional[float] = None
        for pt in map_res.points:
            if pt.primary_phase == target_phase and pt.liquidus_temperature_K is not None:
                if t_peri is None or pt.liquidus_temperature_K > t_peri:
                    t_peri = pt.liquidus_temperature_K
        opt = map_res.optimal_target_point
        if opt is not None:
            out.append(
                PeritecticPointResult(
                    control_value=cf,
                    peritectic_temperature_K=t_peri,
                    has_primary_liquidus_window=True,
                    optimal_melt_fractions=dict(opt.liquid_mole_fractions),
                    liquidus_temperature_K=opt.liquidus_temperature_K,
                    max_primary_window_K=opt.primary_window_K,
                    limiting_competitor=opt.secondary_phase,
                )
            )
        else:
            # Identify dominant competitor blocking target_phase
            comp_counts: Dict[str, int] = {}
            for pt in map_res.points:
                if pt.primary_phase is not None:
                    comp_counts[pt.primary_phase] = comp_counts.get(pt.primary_phase, 0) + 1
            dom = max(comp_counts.items(), key=lambda kv: kv[1])[0] if comp_counts else None
            out.append(
                PeritecticPointResult(
                    control_value=cf,
                    peritectic_temperature_K=None,
                    has_primary_liquidus_window=False,
                    optimal_melt_fractions=None,
                    liquidus_temperature_K=None,
                    max_primary_window_K=0.0,
                    limiting_competitor=dom,
                )
            )
    return tuple(out)


# ============================================================================
# 2. Sublattice Solid-Melt Partitioning, Inverse Feed & Scheil-Gulliver Path
# ============================================================================


@dataclass(frozen=True)
class SublatticePartitionSpec:
    """
    Thermodynamic exchange model for a multi-species crystal site / sublattice of total
    stoichiometric capacity `site_multiplicity` per crystal formula unit:

        G_sub(y, T) = M * [sum_i y_i g_i^0(T) + k_B T sum_i y_i ln y_i + sum_{i<j} omega_{ij} y_i y_j],

    where each species `i` exchanges with `liquid_component_map[i]` in the melt (plus optional
    open-reservoir offset `reservoir_offset_fn(i, T)` for decarbonation / redox).
    """

    name: str
    site_multiplicity: float
    species: Tuple[str, ...]
    liquid_component_map: Dict[str, str]
    site_energies_eV: Dict[str, float]
    regular_interactions_eV: Dict[Tuple[str, str], float] = field(default_factory=dict)
    reservoir_offset_fn: Optional[Callable[[str, float], float]] = None

    def __post_init__(self) -> None:
        if float(self.site_multiplicity) <= 0.0:
            raise ValueError("site_multiplicity must be positive.")
        if len(self.species) < 1 or len(set(self.species)) != len(self.species):
            raise ValueError(f"Invalid species tuple on sublattice {self.name!r}: {self.species!r}.")
        for sp in self.species:
            if sp not in self.liquid_component_map:
                raise ValueError(f"Missing liquid_component_map entry for species {sp!r}.")
            if sp not in self.site_energies_eV:
                raise ValueError(f"Missing site_energies_eV entry for species {sp!r}.")

    def interaction_omega_eV(self, sp_a: str, sp_b: str) -> float:
        if sp_a == sp_b:
            return 0.0
        if (sp_a, sp_b) in self.regular_interactions_eV:
            return float(self.regular_interactions_eV[(sp_a, sp_b)])
        if (sp_b, sp_a) in self.regular_interactions_eV:
            return float(self.regular_interactions_eV[(sp_b, sp_a)])
        return 0.0

    def excess_chemical_potentials_eV(self, y_vec: np.ndarray) -> np.ndarray:
        n_s = len(self.species)
        g_ex = 0.0
        dg = np.zeros(n_s, dtype=np.float64)
        for i in range(n_s):
            for j in range(i + 1, n_s):
                w = self.interaction_omega_eV(self.species[i], self.species[j])
                if w != 0.0:
                    g_ex += w * float(y_vec[i] * y_vec[j])
                    dg[i] += w * float(y_vec[j])
                    dg[j] += w * float(y_vec[i])
        return g_ex + dg - float(np.dot(y_vec, dg))


def solve_equilibrium_crystal_partitioning(
    liquid_model: CalphadLiquidModel,
    sublattice: SublatticePartitionSpec,
    melt_mole_fractions: Mapping[str, float] | Sequence[float],
    temperature_K: float,
    *,
    max_iter: int = 200,
    tol: float = 1.0e-12,
) -> Dict[str, Any]:
    """
    Solve equal-exchange chemical-potential equilibrium between `sublattice` and `liquid_model`
    at `(melt_mole_fractions, temperature_K)`:

        g_i^0 + k_B T ln y_i + mu_i^{ex,crystal}(y) - (mu_{liq(i)}(X, T) + delta_res_i(T)) = lambda (const).

    Returns site fractions `y_i` (`sum_i y_i == 1`), formula-unit amounts `M * y_i`, and
    normalized solute partition coefficients `k_i = y_i / X_sub_melt_i`.
    """
    t_k = float(temperature_K)
    kbt = KB_EV_PER_K * t_k
    mu_liq = liquid_model.chemical_potentials_eV(melt_mole_fractions, t_k)
    x_norm = liquid_model.normalize_fractions(melt_mole_fractions, min_clip=1.0e-15)
    x_map = {nm: float(x_norm[i]) for i, nm in enumerate(liquid_model.component_names)}

    n_s = len(sublattice.species)
    eff_drive = np.zeros(n_s, dtype=np.float64)
    x_sub_raw = np.zeros(n_s, dtype=np.float64)
    for idx, sp in enumerate(sublattice.species):
        lc = sublattice.liquid_component_map[sp]
        res_off = sublattice.reservoir_offset_fn(sp, t_k) if sublattice.reservoir_offset_fn is not None else 0.0
        # Higher (mu_liq + res_off - site_energy) favors species `sp` entering the crystal
        eff_drive[idx] = float(mu_liq[lc] + res_off - float(sublattice.site_energies_eV[sp]))
        x_sub_raw[idx] = x_map[lc]

    # Self-consistent Boltzmann / mean-field fixed-point iteration with damping
    shift0 = float(np.max(eff_drive))
    y = np.exp(np.clip((eff_drive - shift0) / kbt, -500.0, 0.0))
    y = y / float(np.sum(y))

    for _ in range(max_iter):
        mu_ex = sublattice.excess_chemical_potentials_eV(y)
        arg = (eff_drive - mu_ex) / kbt
        arg -= float(np.max(arg))
        y_target = np.exp(np.clip(arg, -500.0, 0.0))
        y_target /= float(np.sum(y_target))
        diff = float(np.max(np.abs(y_target - y)))
        y = 0.5 * y + 0.5 * y_target
        y /= float(np.sum(y))
        if diff <= float(tol):
            break

    # Verify equal exchange chemical potential residual
    mu_ex_f = sublattice.excess_chemical_potentials_eV(y)
    active_mask = y > 1.0e-14
    lam_vals = float(sublattice.site_energies_eV[sublattice.species[0]]) + np.zeros(n_s)
    for idx, sp in enumerate(sublattice.species):
        lc = sublattice.liquid_component_map[sp]
        res_off = sublattice.reservoir_offset_fn(sp, t_k) if sublattice.reservoir_offset_fn is not None else 0.0
        lam_vals[idx] = (
            float(sublattice.site_energies_eV[sp])
            + kbt * math.log(max(1.0e-300, float(y[idx])))
            + float(mu_ex_f[idx])
            - float(mu_liq[lc] + res_off)
        )
    eq_res = float(np.max(lam_vals[active_mask]) - np.min(lam_vals[active_mask])) if np.any(active_mask) else 0.0

    x_sub_sum = max(1.0e-300, float(np.sum(x_sub_raw)))
    x_sub_norm = x_sub_raw / x_sub_sum
    m_mult = float(sublattice.site_multiplicity)
    return {
        "site_fractions": {sp: float(y[i]) for i, sp in enumerate(sublattice.species)},
        "formula_amounts": {sp: float(m_mult * y[i]) for i, sp in enumerate(sublattice.species)},
        "partition_coefficients": {
            sp: float(y[i] / max(1.0e-300, float(x_sub_norm[i]))) for i, sp in enumerate(sublattice.species)
        },
        "equilibrium_residual_eV": eq_res,
    }


def solve_inverse_melt_feed_for_target_crystal(
    liquid_model: CalphadLiquidModel,
    sublattice: SublatticePartitionSpec,
    target_site_fractions: Mapping[str, float],
    temperature_K: float,
    *,
    total_sublattice_solute_mole_fraction: float,
    fixed_other_melt_fractions: Mapping[str, float],
    max_iter: int = 300,
    tol: float = 1.0e-12,
) -> Dict[str, Any]:
    """
    Invert the solid-liquid partitioning equilibrium at `temperature_K` to determine the exact
    melt mole fractions `X_melt` whose equilibrium crystal composition matches `target_site_fractions`
    while keeping `sum_{i in sublattice} X_{liq(i)} == total_sublattice_solute_mole_fraction`
    and `fixed_other_melt_fractions` fixed.
    """
    s_tot = float(total_sublattice_solute_mole_fraction)
    if not (0.0 < s_tot <= 1.0):
        raise ValueError("total_sublattice_solute_mole_fraction must lie in (0, 1].")

    y_tgt = np.array([float(target_site_fractions.get(sp, 0.0)) for sp in sublattice.species], dtype=np.float64)
    if np.any(y_tgt <= 0.0) or abs(float(np.sum(y_tgt)) - 1.0) > 1.0e-8:
        raise ValueError(
            f"target_site_fractions must be strictly positive on {sublattice.species} and sum to 1, got {target_site_fractions}."
        )
    y_tgt /= float(np.sum(y_tgt))

    sub_liq_names = [sublattice.liquid_component_map[sp] for sp in sublattice.species]
    other_sum = sum(float(v) for k, v in fixed_other_melt_fractions.items() if k not in sub_liq_names)
    if abs((s_tot + other_sum) - 1.0) > 1.0e-7:
        raise ValueError(
            f"total_sublattice_solute_mole_fraction ({s_tot}) + fixed_other_melt_fractions ({other_sum}) must equal 1.0."
        )

    # Multiplicative ratio update on melt solute fractions X_i <- X_i * (y_tgt_i / y_cur_i)
    x_sub = s_tot * y_tgt.copy()
    max_err = math.inf
    for _ in range(max_iter):
        melt_dict: Dict[str, float] = {k: float(v) for k, v in fixed_other_melt_fractions.items() if k not in sub_liq_names}
        for i, lc in enumerate(sub_liq_names):
            melt_dict[lc] = float(x_sub[i])
        part = solve_equilibrium_crystal_partitioning(liquid_model, sublattice, melt_dict, temperature_K)
        y_cur = np.array([part["site_fractions"][sp] for sp in sublattice.species], dtype=np.float64)
        max_err = float(np.max(np.abs(y_cur - y_tgt)))
        if max_err <= float(tol):
            return {
                "melt_mole_fractions": liquid_model.normalize_fractions(melt_dict, min_clip=0.0),
                "melt_mole_fractions_dict": {
                    nm: float(liquid_model.normalize_fractions(melt_dict, min_clip=0.0)[idx])
                    for idx, nm in enumerate(liquid_model.component_names)
                },
                "achieved_site_fractions": part["site_fractions"],
                "partition_coefficients": part["partition_coefficients"],
                "max_site_fraction_error": max_err,
            }
        ratio = np.clip(y_tgt / np.maximum(1.0e-300, y_cur), 0.2, 5.0)
        x_sub = x_sub * (ratio ** 0.75)
        x_sub = s_tot * (x_sub / float(np.sum(x_sub)))

    raise RuntimeError(f"Inverse melt feed solver did not converge within {max_iter} iterations (err={max_err:.3e}).")


@dataclass(frozen=True)
class ScheilSolidificationStep:
    """One state along a Scheil-Gulliver flux-cooling solidification trajectory."""

    temperature_K: float
    solid_fraction_of_solute: float
    remaining_liquid_moles: float
    instantaneous_site_fractions: Dict[str, float]
    cumulative_site_fractions: Dict[str, float]
    melt_mole_fractions: Dict[str, float]
    max_drift_from_initial: float


@dataclass(frozen=True)
class ScheilSolidificationResult:
    """Complete Scheil-Gulliver flux-cooling trajectory and composition-drift diagnostics."""

    steps: Tuple[ScheilSolidificationStep, ...]
    initial_site_fractions: Dict[str, float]
    final_cumulative_site_fractions: Dict[str, float]
    max_instantaneous_drift: float
    decant_temperature_for_drift_limit_K: Optional[float]


def simulate_scheil_gulliver_crystallization(
    liquid_model: CalphadLiquidModel,
    sublattice: SublatticePartitionSpec,
    initial_melt_moles: Mapping[str, float],
    temperatures_K: Sequence[float],
    crystallized_formula_units_schedule: Sequence[float],
    *,
    companion_liquid_consumption_per_fu: Optional[Mapping[str, float]] = None,
    drift_tolerance_site_frac: float = 0.02,
    n_substeps: int = 8,
) -> ScheilSolidificationResult:
    """
    Integrate Scheil-Gulliver solidification (no back-diffusion in already grown crystal layers,
    instantaneous mixing in remaining melt) along a cooling temperature grid `temperatures_K` and
    cumulative crystallized solid formula units `crystallized_formula_units_schedule`.

    At each differential increment `dn_fu`, `M * y_i(T) * dn_fu` moles of `liquid_component_map[i]`
    plus `companion_liquid_consumption_per_fu[c] * dn_fu` moles of non-sublattice stoichiometric
    components are removed from the remaining liquid pool.
    """
    temps = [float(t) for t in temperatures_K]
    n_sched = [float(v) for v in crystallized_formula_units_schedule]
    if len(temps) < 2 or len(temps) != len(n_sched):
        raise ValueError("temperatures_K and crystallized_formula_units_schedule must have matching length >= 2.")
    if any(n_sched[k + 1] < n_sched[k] - 1.0e-15 for k in range(len(n_sched) - 1)) or n_sched[0] < 0.0:
        raise ValueError("crystallized_formula_units_schedule must be non-negative and monotonically non-decreasing.")

    n_liq = {nm: float(initial_melt_moles.get(nm, 0.0)) for nm in liquid_model.component_names}
    if any(v < 0.0 for v in n_liq.values()) or sum(n_liq.values()) <= 0.0:
        raise ValueError("initial_melt_moles must be non-negative with positive total moles.")

    sub_liq_names = [sublattice.liquid_component_map[sp] for sp in sublattice.species]
    init_sub_moles = sum(n_liq[lc] for lc in sub_liq_names)
    if init_sub_moles <= 0.0:
        raise ValueError("Initial melt contains zero moles of sublattice solute components.")

    comp_cons = {str(k): float(v) for k, v in (companion_liquid_consumption_per_fu or {}).items()}
    m_mult = float(sublattice.site_multiplicity)

    part0 = solve_equilibrium_crystal_partitioning(liquid_model, sublattice, n_liq, temps[0])
    y0 = dict(part0["site_fractions"])
    cum_sp_moles = {sp: 0.0 for sp in sublattice.species}
    cum_fu = 0.0

    steps: List[ScheilSolidificationStep] = [
        ScheilSolidificationStep(
            temperature_K=temps[0],
            solid_fraction_of_solute=0.0,
            remaining_liquid_moles=float(sum(n_liq.values())),
            instantaneous_site_fractions=dict(y0),
            cumulative_site_fractions=dict(y0),
            melt_mole_fractions={
                nm: float(n_liq[nm] / sum(n_liq.values())) for nm in liquid_model.component_names
            },
            max_drift_from_initial=0.0,
        )
    ]

    max_inst_drift = 0.0
    decant_t: Optional[float] = temps[-1]
    exceeded_drift = False
    sub_n = max(1, int(n_substeps))

    for k in range(1, len(temps)):
        t_a, t_b = temps[k - 1], temps[k]
        fu_a, fu_b = n_sched[k - 1], n_sched[k]
        dfu_tot = fu_b - fu_a
        dfu = dfu_tot / float(sub_n)

        y_inst = dict(y0)
        for s_idx in range(sub_n):
            t_mid = t_a + (t_b - t_a) * (s_idx + 0.5) / float(sub_n)
            part_m = solve_equilibrium_crystal_partitioning(liquid_model, sublattice, n_liq, t_mid)
            y_mid = part_m["site_fractions"]
            if dfu > 0.0:
                for sp in sublattice.species:
                    lc = sublattice.liquid_component_map[sp]
                    dm = m_mult * float(y_mid[sp]) * dfu
                    if dm > n_liq[lc] + 1.0e-12:
                        raise ValueError(
                            f"Scheil schedule exhausts liquid component {lc!r} at T={t_mid:.1f} K "
                            f"(needed {dm:.4e}, available {n_liq[lc]:.4e})."
                        )
                    n_liq[lc] = max(0.0, n_liq[lc] - dm)
                    cum_sp_moles[sp] += dm
                for lc_c, nu_c in comp_cons.items():
                    dm_c = nu_c * dfu
                    if dm_c > n_liq[lc_c] + 1.0e-12:
                        raise ValueError(
                            f"Scheil schedule exhausts companion component {lc_c!r} at T={t_mid:.1f} K."
                        )
                    n_liq[lc_c] = max(0.0, n_liq[lc_c] - dm_c)
                cum_fu += dfu

        part_end = solve_equilibrium_crystal_partitioning(liquid_model, sublattice, n_liq, t_b)
        y_inst = dict(part_end["site_fractions"])
        if cum_fu > 0.0:
            tot_sp = sum(cum_sp_moles.values())
            y_cum = {sp: float(cum_sp_moles[sp] / tot_sp) for sp in sublattice.species}
        else:
            y_cum = dict(y_inst)

        drift = max(abs(float(y_inst[sp]) - float(y0[sp])) for sp in sublattice.species)
        max_inst_drift = max(max_inst_drift, drift)
        if not exceeded_drift and drift > float(drift_tolerance_site_frac):
            exceeded_drift = True
            prev_d = steps[-1].max_drift_from_initial
            if drift > prev_d + 1.0e-15:
                frac_lin = (float(drift_tolerance_site_frac) - prev_d) / (drift - prev_d)
                decant_t = float(t_a + frac_lin * (t_b - t_a))
            else:
                decant_t = float(t_a)

        rem_sub = sum(n_liq[lc] for lc in sub_liq_names)
        f_sol = float(1.0 - rem_sub / init_sub_moles)
        tot_rem = max(1.0e-300, sum(n_liq.values()))
        steps.append(
            ScheilSolidificationStep(
                temperature_K=t_b,
                solid_fraction_of_solute=f_sol,
                remaining_liquid_moles=float(tot_rem),
                instantaneous_site_fractions=y_inst,
                cumulative_site_fractions=y_cum,
                melt_mole_fractions={nm: float(n_liq[nm] / tot_rem) for nm in liquid_model.component_names},
                max_drift_from_initial=float(drift),
            )
        )

    return ScheilSolidificationResult(
        steps=tuple(steps),
        initial_site_fractions=y0,
        final_cumulative_site_fractions=dict(steps[-1].cumulative_site_fractions),
        max_instantaneous_drift=float(max_inst_drift),
        decant_temperature_for_drift_limit_K=decant_t,
    )


# ============================================================================
# 3. 1D Transfer-Matrix Layer-Stacking Intergrowth & Wulff / 2D Step Growth
# ============================================================================


@dataclass(frozen=True)
class LayerStackingMarkovModel:
    """
    1D statistical-mechanical transfer-matrix model for c-axis polytype / intergrowth stacking
    across building blocks `block_names` (e.g. `("SL", "BL", "TL")`):

        E(b_1, ..., b_N) = N_patch * [sum_k g_bulk(b_k) + sum_k J_interface(b_k, b_{k+1})],

    where `block_free_energies_eV` (`g_bulk`) and `interface_energies_eV` (`J_interface`) are
    given per lateral unit cell (`1 x 1` cell area) and `N_patch` is the coherent 2D island /
    step-ledge correlation area in unit cells during layer-by-layer growth.
    """

    block_names: Tuple[str, ...]
    block_thickness_angstrom: Dict[str, float]
    block_free_energies_eV: Dict[str, float]
    interface_energies_eV: Dict[Tuple[str, str], float]

    def __post_init__(self) -> None:
        if len(self.block_names) < 2 or len(set(self.block_names)) != len(self.block_names):
            raise ValueError(f"block_names must contain >= 2 distinct labels, got {self.block_names!r}.")
        for b in self.block_names:
            if b not in self.block_thickness_angstrom or float(self.block_thickness_angstrom[b]) <= 0.0:
                raise ValueError(f"Missing or non-positive block_thickness_angstrom for {b!r}.")
            if b not in self.block_free_energies_eV:
                raise ValueError(f"Missing block_free_energies_eV for {b!r}.")


@dataclass(frozen=True)
class StackingIntergrowthReport:
    """Exact 1D transfer-matrix stationary block fractions, conditional transitions & coherence."""

    temperature_K: float
    coherent_patch_cells: float
    block_names: Tuple[str, ...]
    stationary_block_fractions: Dict[str, float]
    transition_probabilities: np.ndarray  # P(next=j | current=i), row sums == 1
    pair_frequencies: Dict[Tuple[str, str], float]
    alternating_pair: Tuple[str, str]
    alternating_order_fidelity: float
    parasitic_intergrowth_fraction: float
    mean_coherent_domain_angstrom: float
    raw_row_sum_max_error: float


def evaluate_stacking_intergrowth_markov(
    model: LayerStackingMarkovModel,
    temperature_K: float,
    *,
    coherent_patch_cells: float = 1.0,
    kinetic_undercooling_penalty_eV_per_cell: float = 0.0,
    target_alternating_pair: Optional[Tuple[str, str]] = None,
) -> StackingIntergrowthReport:
    """
    Solve the exact Perron-Frobenius 1D transfer matrix `W_{ij}` for `model` at `temperature_K`.

    When `kinetic_undercooling_penalty_eV_per_cell > 0`, rapid supersaturated growth weakens
    thermodynamic interface selectivity (`T_eff` enhancement / reduced relaxation barrier
    `J_eff = J / (1 + kinetic_undercooling_penalty / |J_scale|)` or direct additive chemical
    potential leveling). Here `kinetic_undercooling_penalty_eV_per_cell` adds an entropic
    rough-attachment energy `k_B T_kin` (`beta_eff = 1 / (k_B T + E_kin)`), smoothly bridging
    equilibrium selective growth (`E_kin = 0`) to random attachment (`E_kin -> inf`).
    """
    t_k = float(temperature_K)
    n_p = float(coherent_patch_cells)
    e_kin = float(kinetic_undercooling_penalty_eV_per_cell)
    if t_k <= 0.0 or not math.isfinite(t_k):
        raise ValueError(f"temperature_K must be positive finite, got {temperature_K!r}.")
    if n_p <= 0.0 or not math.isfinite(n_p):
        raise ValueError(f"coherent_patch_cells must be positive finite, got {coherent_patch_cells!r}.")
    if e_kin < 0.0 or not math.isfinite(e_kin):
        raise ValueError("kinetic_undercooling_penalty_eV_per_cell must be non-negative finite.")

    names = model.block_names
    m = len(names)
    beta_eff = 1.0 / (KB_EV_PER_K * t_k + e_kin)

    e_mat = np.zeros((m, m), dtype=np.float64)
    for i, bi in enumerate(names):
        gi = float(model.block_free_energies_eV[bi])
        for j, bj in enumerate(names):
            gj = float(model.block_free_energies_eV[bj])
            j_ij = float(
                model.interface_energies_eV.get(
                    (bi, bj),
                    model.interface_energies_eV.get((bj, bi), 0.0),
                )
            )
            e_mat[i, j] = n_p * (0.5 * gi + j_ij + 0.5 * gj)

    e_shift = float(np.min(e_mat))
    w_mat = np.exp(np.clip(-beta_eff * (e_mat - e_shift), -650.0, 0.0))

    # Symmetrized similarity or direct power / eigen-solve for positive Perron-Frobenius matrix
    # Check if W is symmetric (holds whenever J_{ij} == J_{ji})
    if float(np.max(np.abs(w_mat - w_mat.T))) <= 1.0e-13 * max(1.0, float(np.max(w_mat))):
        evals, evecs = np.linalg.eigh(0.5 * (w_mat + w_mat.T))
        lam0 = float(evals[-1])
        v0 = np.abs(evecs[:, -1])
        l0 = v0.copy()
        r0 = v0.copy()
    else:
        evals_r, evecs_r = np.linalg.eig(w_mat)
        idx_max = int(np.argmax(np.real(evals_r)))
        lam0 = float(np.real(evals_r[idx_max]))
        r0 = np.abs(np.real(evecs_r[:, idx_max]))
        evals_l, evecs_l = np.linalg.eig(w_mat.T)
        idx_l = int(np.argmax(np.real(evals_l)))
        l0 = np.abs(np.real(evecs_l[:, idx_l]))

    norm_lr = float(np.dot(l0, r0))
    stat_vec = (l0 * r0) / norm_lr
    # Exact Perron-Frobenius Markov transition kernel P_{ij} = W_{ij} r_j / (lam_0 r_i)
    p_trans = (w_mat * r0[None, :]) / np.maximum(1.0e-300, lam0 * r0[:, None])
    raw_row_err = float(np.max(np.abs(np.sum(p_trans, axis=1) - 1.0)))

    pair_freq: Dict[Tuple[str, str], float] = {}
    for i, bi in enumerate(names):
        for j, bj in enumerate(names):
            pair_freq[(bi, bj)] = float(stat_vec[i] * p_trans[i, j])

    alt_pair = target_alternating_pair if target_alternating_pair is not None else (names[0], names[1])
    ia = names.index(alt_pair[0])
    ib = names.index(alt_pair[1])
    fidelity = float(pair_freq[(alt_pair[0], alt_pair[1])] + pair_freq[(alt_pair[1], alt_pair[0])])
    parasitic = float(max(0.0, 1.0 - fidelity))

    p_ab = float(p_trans[ia, ib])
    p_ba = float(p_trans[ib, ia])
    p_cycle = math.sqrt(max(0.0, min(1.0, p_ab * p_ba)))
    d_pair = float(model.block_thickness_angstrom[alt_pair[0]]) + float(model.block_thickness_angstrom[alt_pair[1]])
    mean_domain = (0.5 * d_pair / max(1.0e-12, 1.0 - p_cycle)) if p_cycle < 1.0 - 1.0e-12 else 1.0e12

    return StackingIntergrowthReport(
        temperature_K=t_k,
        coherent_patch_cells=n_p,
        block_names=names,
        stationary_block_fractions={names[i]: float(stat_vec[i]) for i in range(m)},
        transition_probabilities=p_trans,
        pair_frequencies=pair_freq,
        alternating_pair=alt_pair,
        alternating_order_fidelity=fidelity,
        parasitic_intergrowth_fraction=parasitic,
        mean_coherent_domain_angstrom=float(mean_domain),
        raw_row_sum_max_error=raw_row_err,
    )


@dataclass(frozen=True)
class WulffAnd2DNucleationReport:
    """Equilibrium Wulff plate aspect ratio and 2D pillbox step-nucleation energetics."""

    gamma_basal_eV_per_angstrom2: float
    gamma_lateral_eV_per_angstrom2: float
    equilibrium_plate_aspect_ratio: float
    step_height_angstrom: float
    area_per_fu_angstrom2: float
    supersaturation_eV_per_fu: float
    critical_2d_radius_angstrom: float
    critical_2d_nucleation_barrier_eV: float
    critical_2d_barrier_over_kBT: float
    growth_regime: str


def evaluate_wulff_plate_and_2d_nucleation(
    *,
    gamma_basal_eV_per_angstrom2: float,
    gamma_lateral_eV_per_angstrom2: float,
    step_height_angstrom: float,
    area_per_fu_angstrom2: float,
    supersaturation_eV_per_fu: float,
    temperature_K: float,
) -> WulffAnd2DNucleationReport:
    """
    Evaluate equilibrium Wulff plate aspect ratio `L_inplane / L_c = gamma_lateral / gamma_basal`
    and 2D circular pillbox terrace nucleation radius & barrier on the basal facet:

        Delta G_2D(r) = 2 * pi * r * h * gamma_lateral - (pi * r^2 / A_fu) * Delta mu
        => r_c        = h * gamma_lateral * A_fu / Delta mu,
        => Delta G_2D^* = pi * (h * gamma_lateral)^2 * A_fu / Delta mu.
    """
    gb = float(gamma_basal_eV_per_angstrom2)
    gl = float(gamma_lateral_eV_per_angstrom2)
    h_s = float(step_height_angstrom)
    a_fu = float(area_per_fu_angstrom2)
    dmu = float(supersaturation_eV_per_fu)
    t_k = float(temperature_K)

    if gb <= 0.0 or gl <= 0.0 or h_s <= 0.0 or a_fu <= 0.0 or dmu <= 0.0 or t_k <= 0.0:
        raise ValueError("All Wulff and 2D nucleation inputs must be strictly positive.")

    aspect = gl / gb
    rc = h_s * gl * a_fu / dmu
    dg_star = math.pi * ((h_s * gl) ** 2) * a_fu / dmu
    beta_dg = dg_star / (KB_EV_PER_K * t_k)
    if beta_dg > 40.0:
        regime = "spiral_dislocation_controlled"
    elif beta_dg >= 3.0:
        regime = "birth_and_spread_2d_layer_by_layer"
    else:
        regime = "kinetic_rough_multilayer"

    return WulffAnd2DNucleationReport(
        gamma_basal_eV_per_angstrom2=gb,
        gamma_lateral_eV_per_angstrom2=gl,
        equilibrium_plate_aspect_ratio=float(aspect),
        step_height_angstrom=h_s,
        area_per_fu_angstrom2=a_fu,
        supersaturation_eV_per_fu=dmu,
        critical_2d_radius_angstrom=float(rc),
        critical_2d_nucleation_barrier_eV=float(dg_star),
        critical_2d_barrier_over_kBT=float(beta_dg),
        growth_regime=regime,
    )
